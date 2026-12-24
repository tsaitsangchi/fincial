//! 決策建議（不預測方向）：大盤風險狀態、分散程度、每檔建議權重、組合預估波動與建議持股比例。
//!
//! 只用已驗證的風險預測：波動加權（高風險股上限減半、不建議放空），組合波動用平均兩兩相關
//! （20 日與 60 日取較大者），並以持股最近 20 日的實際波動檢查預估是否偏低。
//!
//! 選股範圍以外的持股：
//! - 一般股票與 ETF（例如 0050）：沒有模型預測，改用最近 60 日的實際波動作為估計（驗證時的基準方法），
//!   組合波動改用持股之間實際的 60 日相關（不是平均相關）。這部分**未經驗證**，報告會標明。
//! - 反向／槓桿 ETF（代號 00…R／00…L，例如 00632R）：不放進波動加權（建議避險多少等於預測方向），
//!   另外列出它與股票部位的相關與 β，以及每日重設的提醒。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_features::decision::{self, HIGH_RISK_VOL, VOL_RATIO_MEDIAN, VOL_RATIO_Q25, VOL_RATIO_Q75};
use fincial_features::risk::{self, MarketRisk, RiskModels};
use fincial_features::stock::{StockInputs, adjust};
use fincial_storage::{RiskStorage, SqliteStorage, StockStorage, Storage};
use serde::Serialize;

/// 分散程度回測（ml/decision_backtest.py，2015–2022，隨機挑股持有 12 個月）。
/// (檔數, 比 100 檔等權重少賺超過 10% 的機率, 多賺超過 10% 的機率, 完全沒挑到漲最多那一成的機率, 完全沒挑到跌最多那一成的機率)；
/// 另一邊（多賺、跌最多）2026-12-24 用同一套抽法補算
pub const BREADTH: &[(usize, f64, f64, f64, f64)] = &[
    (5, 0.352, 0.249, 0.581, 0.584),
    (10, 0.270, 0.194, 0.331, 0.328),
    (20, 0.179, 0.128, 0.096, 0.097),
    (30, 0.130, 0.090, 0.022, 0.024),
    (50, 0.080, 0.046, 0.001, 0.001),
];
pub const MIN_RECOMMENDED: usize = 30;
/// 實際波動超過預估的這個倍數時，提醒波動正在急升。
pub const SPIKE_RATIO: f64 = 1.25;
/// 以實際波動估計時，60 日內至少要有這麼多天的報酬。
const MIN_RETURN_DAYS: usize = 40;

/// 風險數字的來源。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RiskSource {
    /// 選股範圍內：已驗證的模型預測
    Model,
    /// 選股範圍外：最近 60 日的實際波動（未經驗證的估計）
    Realized,
}

#[derive(Debug, Clone, Serialize)]
pub struct Position {
    pub stock_id: String,
    pub name: String,
    /// 股票部位內的權重（加總 = 1）
    pub weight: f64,
    pub pred_vol: f64,
    /// 只有模型預測才有
    pub p_extreme: Option<f64>,
    /// 預測波動 ≥ HIGH_RISK_VOL：上限減半、不建議放空
    pub high_risk: bool,
    pub source: RiskSource,
    /// 最後收盤價
    pub close: Option<crate::LastClose>,
}

/// 反向或槓桿 ETF。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum EtfKind {
    Inverse,
    Leveraged,
}

/// 台股反向（代號結尾 R）與槓桿（結尾 L）ETF，例如 00632R、00631L。
pub fn etf_kind(stock_id: &str) -> Option<EtfKind> {
    if !stock_id.starts_with("00") || stock_id.len() < 5 {
        return None;
    }
    match stock_id.chars().last()? {
        'R' => Some(EtfKind::Inverse),
        'L' => Some(EtfKind::Leveraged),
        _ => None,
    }
}

/// 反向／槓桿 ETF 的風險描述（不給建議比例）。
#[derive(Debug, Clone, Serialize)]
pub struct Hedge {
    pub stock_id: String,
    pub name: String,
    pub kind: EtfKind,
    /// 最近 60 日的實際年化波動
    pub vol_60: Option<f64>,
    /// 與股票部位（依建議權重）60 日日報酬的相關
    pub corr_to_stocks: Option<f64>,
    /// 對股票部位的 β：股票部位漲 1% 時它約變動 β%
    pub beta_to_stocks: Option<f64>,
    /// 最後收盤價
    pub close: Option<crate::LastClose>,
}

/// 組合波動的計算方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum VolMethod {
    /// 平均兩兩相關（已驗證；持股都在選股範圍內）
    Equicorr,
    /// 持股之間實際的 60 日相關（有選股範圍外的持股時；未經驗證）
    SampleCorr,
}

#[derive(Debug, Clone, Serialize)]
pub struct BreadthWarning {
    /// 最接近（不超過）持股檔數的回測列
    pub sample_size: usize,
    /// 比 100 檔等權重少賺、多賺超過 10% 的機率
    pub p_lag_10pct: f64,
    pub p_lead_10pct: f64,
    /// 完全沒挑到漲最多、跌最多那一成的機率
    pub p_miss_top10: f64,
    pub p_miss_bottom10: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct DecisionReport {
    pub model_version: String,
    pub market_date: NaiveDate,
    pub panel_date: NaiveDate,
    pub market: MarketRisk,
    /// false：未指定持股，以整個選股範圍示範
    pub holdings_given: bool,
    /// 依權重由大到小
    pub positions: Vec<Position>,
    /// 反向／槓桿 ETF（不放進權重）
    pub hedges: Vec<Hedge>,
    /// 指定了但沒有資料（不在證券清單或沒有日 K）
    pub missing: Vec<String>,
    /// 持股少於 MIN_RECOMMENDED 時的提醒
    pub breadth_warning: Option<BreadthWarning>,
    /// 單檔上限能否同時滿足（檔數太少時改為純波動倒數）
    pub caps_apply: bool,
    pub vol_method: VolMethod,
    pub rho_20: Option<f64>,
    pub rho_60: Option<f64>,
    pub rho: f64,
    pub target_vol: f64,
    /// 全額持有時的預估年化波動
    pub portfolio_vol: f64,
    /// 達到目標波動所需的股票部位
    pub exposure: f64,
    /// 持股組合最近 20 日的實際年化波動
    pub realized_vol: Option<f64>,
    /// 實際波動 > 預估 × SPIKE_RATIO 時，依實際波動的保守股票部位
    pub spike_exposure: Option<f64>,
    /// 回測中「實際 / 預估」組合波動的 25%、中位數、75%
    pub vol_ratio_q25: f64,
    pub vol_ratio_median: f64,
    pub vol_ratio_q75: f64,
}

/// 每檔在 `end`（含）以前 60 個交易日的含息日報酬。
type Returns = HashMap<String, Vec<Option<f64>>>;

fn recent_returns(store: &SqliteStorage, ids: &[&str], end: NaiveDate) -> Result<Returns> {
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let end_idx = calendar.iter().rposition(|d| *d <= end).context("交易日曆不足")?;
    let long = decision::CORR_WINDOWS.1;
    if end_idx + 1 < long {
        return Ok(Returns::new());
    }
    let start = end_idx + 1 - long;
    let mut by_id = Returns::new();
    for id in ids {
        if by_id.contains_key(*id) {
            continue;
        }
        // 只需要價格與公司行動，不載入財報等大量資料
        let inp = StockInputs {
            stock_id: id.to_string(),
            bars: store.daily_bars(id, Some(calendar[start.saturating_sub(5)]), Some(end))?,
            dividends: store.dividend_events(id)?,
            actions: store.corporate_actions(id)?,
            ..Default::default()
        };
        let r = adjust(&calendar[..=end_idx], &inp).daily_return[start..=end_idx].to_vec();
        by_id.insert(id.to_string(), r);
    }
    Ok(by_id)
}

/// 選股範圍 20 日、60 日的平均兩兩相關。
fn universe_rho(returns: &Returns, ids: &[&str]) -> (Option<f64>, Option<f64>) {
    let (short, long) = decision::CORR_WINDOWS;
    let series: Vec<Vec<Option<f64>>> = ids.iter().filter_map(|id| returns.get(*id).cloned()).collect();
    if series.is_empty() {
        return (None, None);
    }
    let last_short: Vec<Vec<Option<f64>>> = series.iter().map(|r| r[long - short..].to_vec()).collect();
    (decision::average_correlation(&last_short), decision::average_correlation(&series))
}

/// 兩邊都有值的配對。
fn pairs(a: &[Option<f64>], b: &[Option<f64>]) -> Vec<(f64, f64)> {
    a.iter().zip(b).filter_map(|(x, y)| Some(((*x)?, (*y)?))).collect()
}

fn corr_beta(xy: &[(f64, f64)]) -> Option<(f64, f64)> {
    if xy.len() < MIN_RETURN_DAYS {
        return None;
    }
    let n = xy.len() as f64;
    let (mx, my) = (xy.iter().map(|p| p.0).sum::<f64>() / n, xy.iter().map(|p| p.1).sum::<f64>() / n);
    let cov: f64 = xy.iter().map(|(x, y)| (x - mx) * (y - my)).sum();
    let vx: f64 = xy.iter().map(|(x, _)| (x - mx).powi(2)).sum();
    let vy: f64 = xy.iter().map(|(_, y)| (y - my).powi(2)).sum();
    (vx > 0.0 && vy > 0.0).then(|| (cov / (vx * vy).sqrt(), cov / vy))
}

/// 最近 60 日的實際年化波動（至少 MIN_RETURN_DAYS 天有報酬）。
fn realized_vol_60(r: &[Option<f64>]) -> Option<f64> {
    let v: Vec<f64> = r.iter().flatten().copied().collect();
    if v.len() < MIN_RETURN_DAYS {
        return None;
    }
    let m = v.iter().sum::<f64>() / v.len() as f64;
    Some((v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt() * 252f64.sqrt())
}

/// 以實際相關矩陣計算組合波動：σ² = Σ_i Σ_j w_i w_j σ_i σ_j ρ_ij；缺相關時用 `fallback_rho`。
fn sample_corr_vol(weights: &[f64], vols: &[f64], series: &[&[Option<f64>]], fallback_rho: f64) -> f64 {
    let n = weights.len();
    let mut var = 0.0;
    for i in 0..n {
        for j in 0..n {
            let rho = if i == j { 1.0 } else { corr_beta(&pairs(series[i], series[j])).map_or(fallback_rho, |c| c.0) };
            var += weights[i] * weights[j] * vols[i] * vols[j] * rho;
        }
    }
    var.max(0.0).sqrt()
}

/// 決策建議。`holdings` 為空時以整個選股範圍示範。
pub fn decision_report(store: &SqliteStorage, target_vol: f64, holdings: &[String]) -> Result<DecisionReport> {
    if !(0.01..=1.0).contains(&target_vol) {
        bail!("目標波動要介於 1%–100%（例如 0.15 代表 15%）");
    }
    let models = RiskModels::from_rows(&store.risk_models(None)?).map_err(anyhow::Error::msg)?;
    let market_date = crate::last_market_date(store)?.context("沒有加權指數資料")?;
    let features: HashMap<String, f64> = store
        .feature_values(fincial_features::FEATURE_SET, Some(market_date), Some(market_date))?
        .into_iter()
        .map(|v| (v.name, v.value))
        .collect();
    let market = risk::market_risk(&models, &features).map_err(anyhow::Error::msg)?;

    let panel_date = store.latest_panel_date()?.context("沒有個股面板，請先執行：fincial stock-features")?;
    let (columns, rows) = store.stock_panel_on(panel_date)?;
    let stocks = risk::stock_risk(&models, &columns, &rows).map_err(anyhow::Error::msg)?;
    let names: HashMap<String, String> = store.securities()?.into_iter().map(|s| (s.stock_id, s.name)).collect();
    let by_id: HashMap<&str, &risk::StockRisk> = stocks.iter().map(|s| (s.stock_id.as_str(), s)).collect();

    // 選股範圍與所有持股的近期日報酬（平均相關、實際相關、實際波動都用它）
    let universe_ids: Vec<&str> = rows.iter().map(|r| r.stock_id.as_str()).collect();
    let mut all_ids = universe_ids.clone();
    all_ids.extend(holdings.iter().map(String::as_str));
    let returns = recent_returns(store, &all_ids, panel_date)?;
    let (rho_20, rho_60) = universe_rho(&returns, &universe_ids);
    let rho = match (rho_20, rho_60) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).context("近期日報酬不足，無法估計股票之間的平均相關")?,
    };

    // 分類持股：(代號, 預測波動, 極端漲跌機率, 來源)
    let mut chosen: Vec<(String, f64, Option<f64>, RiskSource)> = Vec::new();
    let mut hedge_ids: Vec<(String, EtfKind)> = Vec::new();
    let mut missing = Vec::new();
    if holdings.is_empty() {
        chosen = stocks.iter().map(|s| (s.stock_id.clone(), s.pred_vol, Some(s.p_extreme), RiskSource::Model)).collect();
    } else {
        for h in holdings {
            if chosen.iter().any(|c| &c.0 == h) || hedge_ids.iter().any(|c| &c.0 == h) {
                continue;
            }
            if let Some(s) = by_id.get(h.as_str()) {
                chosen.push((h.clone(), s.pred_vol, Some(s.p_extreme), RiskSource::Model));
            } else if let Some(kind) = etf_kind(h) {
                hedge_ids.push((h.clone(), kind));
            } else if let Some(v) = returns.get(h).and_then(|r| realized_vol_60(r)) {
                chosen.push((h.clone(), v, None, RiskSource::Realized));
            } else {
                missing.push(h.clone());
            }
        }
    }
    if chosen.is_empty() {
        if hedge_ids.is_empty() {
            bail!("指定的股票都沒有資料：{}（選股範圍以外的請先 fincial watch add 代號，並同步日 K）", missing.join("、"));
        }
        bail!("請至少輸入一檔股票或一般 ETF；反向／槓桿 ETF（{}）會另外列出它與股票部位的關係", hedge_ids.iter().map(|h| h.0.as_str()).collect::<Vec<_>>().join("、"));
    }

    let vols: Vec<f64> = chosen.iter().map(|c| c.1).collect();
    let weights = decision::inverse_vol_weights(&vols);
    let all_model = chosen.iter().all(|c| c.3 == RiskSource::Model);
    let (vol_method, portfolio_vol) = if all_model {
        (VolMethod::Equicorr, decision::equicorr_vol(&weights, &vols, rho))
    } else {
        let empty: Vec<Option<f64>> = Vec::new();
        let series: Vec<&[Option<f64>]> = chosen.iter().map(|c| returns.get(&c.0).map_or(&empty[..], Vec::as_slice)).collect();
        (VolMethod::SampleCorr, sample_corr_vol(&weights, &vols, &series, rho))
    };
    let exposure = (target_vol / portfolio_vol).min(1.0);

    // 股票部位（依建議權重）的日報酬：檢查實際波動、計算反向／槓桿 ETF 的相關與 β
    let long = decision::CORR_WINDOWS.1;
    let portfolio_returns: Option<Vec<f64>> = (0..long)
        .map(|k| {
            chosen
                .iter()
                .zip(&weights)
                .map(|(c, w)| {
                    let r = returns.get(&c.0)?;
                    Some(w * r.get(k).copied().flatten().unwrap_or(0.0))
                })
                .sum::<Option<f64>>()
        })
        .collect();
    let short = decision::CORR_WINDOWS.0;
    let realized_vol: Option<f64> = portfolio_returns.as_ref().map(|p| {
        let series = &p[long - short..];
        let m = series.iter().sum::<f64>() / short as f64;
        (series.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (short - 1) as f64).sqrt() * 252f64.sqrt()
    });
    let spike_exposure = realized_vol.filter(|rv| *rv > portfolio_vol * SPIKE_RATIO).map(|rv| (target_vol / rv).min(1.0));

    let hedges = hedge_ids
        .into_iter()
        .map(|(id, kind)| -> Result<Hedge> {
            let r = returns.get(&id);
            let cb = match (r, &portfolio_returns) {
                (Some(r), Some(p)) => {
                    let p: Vec<Option<f64>> = p.iter().map(|x| Some(*x)).collect();
                    corr_beta(&pairs(r, &p))
                }
                _ => None,
            };
            Ok(Hedge {
                name: names.get(&id).cloned().unwrap_or_default(),
                vol_60: r.and_then(|r| realized_vol_60(r)),
                corr_to_stocks: cb.map(|c| c.0),
                beta_to_stocks: cb.map(|c| c.1),
                close: crate::last_close(store, &id, market_date)?,
                stock_id: id,
                kind,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let n = chosen.len();
    let breadth_warning = (n < MIN_RECOMMENDED).then(|| {
        let row = BREADTH.iter().rev().find(|r| r.0 <= n).unwrap_or(&BREADTH[0]);
        BreadthWarning { sample_size: row.0, p_lag_10pct: row.1, p_lead_10pct: row.2, p_miss_top10: row.3, p_miss_bottom10: row.4 }
    });

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
    let positions = order
        .into_iter()
        .map(|i| {
            let (id, vol, p_extreme, source) = &chosen[i];
            Ok(Position {
                stock_id: id.clone(),
                name: names.get(id).cloned().unwrap_or_default(),
                weight: weights[i],
                pred_vol: *vol,
                p_extreme: *p_extreme,
                high_risk: *vol >= HIGH_RISK_VOL,
                source: *source,
                close: crate::last_close(store, id, market_date)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    Ok(DecisionReport {
        model_version: models.version,
        market_date,
        panel_date,
        market,
        holdings_given: !holdings.is_empty(),
        positions,
        hedges,
        missing,
        breadth_warning,
        caps_apply: decision::caps_apply(&vols),
        vol_method,
        rho_20,
        rho_60,
        rho,
        target_vol,
        portfolio_vol,
        exposure,
        realized_vol,
        spike_exposure,
        vol_ratio_q25: VOL_RATIO_Q25,
        vol_ratio_median: VOL_RATIO_MEDIAN,
        vol_ratio_q75: VOL_RATIO_Q75,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn etf_kind_detection() {
        assert_eq!(etf_kind("00632R"), Some(EtfKind::Inverse));
        assert_eq!(etf_kind("00631L"), Some(EtfKind::Leveraged));
        assert_eq!(etf_kind("0050"), None);
        assert_eq!(etf_kind("00878"), None);
        assert_eq!(etf_kind("2330"), None);
    }

    #[test]
    fn sample_corr_vol_reflects_negative_correlation() {
        // 兩檔各半、波動都是 20%：完全負相關時組合波動接近 0，完全正相關時是 20%
        let up: Vec<Option<f64>> = (0..60).map(|i| Some(if i % 2 == 0 { 0.01 } else { -0.01 })).collect();
        let down: Vec<Option<f64>> = up.iter().map(|x| x.map(|v| -v)).collect();
        let w = [0.5, 0.5];
        let v = [0.2, 0.2];
        assert!(sample_corr_vol(&w, &v, &[&up, &down], 0.5) < 1e-9);
        assert!((sample_corr_vol(&w, &v, &[&up, &up], 0.5) - 0.2).abs() < 1e-9);
        // 資料不足時改用平均相關
        let short: Vec<Option<f64>> = vec![Some(0.01); 10];
        let expected = (2.0 * 0.25 * 0.04 + 2.0 * 0.25 * 0.04 * 0.5f64).sqrt();
        assert!((sample_corr_vol(&w, &v, &[&up, &short], 0.5) - expected).abs() < 1e-12);
    }
}

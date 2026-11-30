//! 決策建議（不預測方向）：大盤風險狀態、分散程度、每檔建議權重、組合預估波動與建議持股比例。
//!
//! 只用已驗證的風險預測：波動加權（高風險股上限減半、不建議放空），組合波動用平均兩兩相關
//! （20 日與 60 日取較大者），並以持股最近 20 日的實際波動檢查預估是否偏低。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_features::decision::{self, HIGH_RISK_VOL, VOL_RATIO_MEDIAN, VOL_RATIO_Q25, VOL_RATIO_Q75};
use fincial_features::risk::{self, MarketRisk, RiskModels};
use fincial_features::stock::{StockInputs, adjust};
use fincial_storage::{RiskStorage, SqliteStorage, StockStorage, Storage};
use serde::Serialize;

/// 分散程度回測（ml/decision_backtest.py，2015–2022，隨機挑股持有 12 個月）。
/// (檔數, 落後 100 檔等權重超過 10% 的機率, 完全錯過前 10% 大漲股的機率)
pub const BREADTH: &[(usize, f64, f64)] = &[(5, 0.352, 0.581), (10, 0.270, 0.331), (20, 0.179, 0.096), (30, 0.130, 0.022), (50, 0.080, 0.001)];
pub const MIN_RECOMMENDED: usize = 30;
/// 實際波動超過預估的這個倍數時，提醒波動正在急升。
pub const SPIKE_RATIO: f64 = 1.25;

#[derive(Debug, Clone, Serialize)]
pub struct Position {
    pub stock_id: String,
    pub name: String,
    /// 股票部位內的權重（加總 = 1）
    pub weight: f64,
    pub pred_vol: f64,
    pub p_extreme: f64,
    /// 預測波動 ≥ HIGH_RISK_VOL：上限減半、不建議放空
    pub high_risk: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct BreadthWarning {
    /// 最接近（不超過）持股檔數的回測列
    pub sample_size: usize,
    pub p_lag_10pct: f64,
    pub p_miss_top10: f64,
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
    /// 指定了但不在選股範圍（沒有風險預測）
    pub missing: Vec<String>,
    /// 持股少於 MIN_RECOMMENDED 時的提醒
    pub breadth_warning: Option<BreadthWarning>,
    /// 單檔上限能否同時滿足（檔數太少時改為純波動倒數）
    pub caps_apply: bool,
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

/// 選股範圍在 `end`（含）以前 20 日、60 日的平均兩兩相關（含息日報酬），以及每檔的日報酬。
type Returns = HashMap<String, Vec<Option<f64>>>;

fn universe_correlation(store: &SqliteStorage, ids: &[&str], end: NaiveDate) -> Result<(Option<f64>, Option<f64>, Returns)> {
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let end_idx = calendar.iter().rposition(|d| *d <= end).context("交易日曆不足")?;
    let (short, long) = decision::CORR_WINDOWS;
    if end_idx + 1 < long {
        return Ok((None, None, Returns::new()));
    }
    let start = end_idx + 1 - long;
    let mut returns = Vec::with_capacity(ids.len());
    let mut by_id = Returns::new();
    for id in ids {
        // 只需要價格與公司行動，不載入財報等大量資料
        let inp = StockInputs {
            stock_id: id.to_string(),
            bars: store.daily_bars(id, Some(calendar[start.saturating_sub(5)]), Some(end))?,
            dividends: store.dividend_events(id)?,
            actions: store.corporate_actions(id)?,
            ..Default::default()
        };
        let r = adjust(&calendar[..=end_idx], &inp).daily_return[start..=end_idx].to_vec();
        by_id.insert(id.to_string(), r.clone());
        returns.push(r);
    }
    let last_short: Vec<Vec<Option<f64>>> = returns.iter().map(|r| r[long - short..].to_vec()).collect();
    Ok((decision::average_correlation(&last_short), decision::average_correlation(&returns), by_id))
}

/// 決策建議。`holdings` 為空時以整個選股範圍示範。
pub fn decision_report(store: &SqliteStorage, target_vol: f64, holdings: &[String]) -> Result<DecisionReport> {
    if !(0.01..=1.0).contains(&target_vol) {
        bail!("目標波動要介於 1%–100%（例如 0.15 代表 15%）");
    }
    let models = RiskModels::from_rows(&store.risk_models(None)?).map_err(anyhow::Error::msg)?;
    let market_date = store.daily_bars("TAIEX", None, None)?.last().map(|b| b.date).context("沒有加權指數資料")?;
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

    let (chosen, missing): (Vec<&risk::StockRisk>, Vec<String>) = if holdings.is_empty() {
        (stocks.iter().collect(), Vec::new())
    } else {
        let by_id: HashMap<&str, &risk::StockRisk> = stocks.iter().map(|s| (s.stock_id.as_str(), s)).collect();
        let mut found = Vec::new();
        let mut missing = Vec::new();
        for h in holdings {
            match by_id.get(h.as_str()) {
                Some(s) => found.push(*s),
                None => missing.push(h.clone()),
            }
        }
        (found, missing)
    };
    if chosen.is_empty() {
        bail!("指定的股票都不在目前的選股範圍內：{}", missing.join("、"));
    }

    let vols: Vec<f64> = chosen.iter().map(|s| s.pred_vol).collect();
    let weights = decision::inverse_vol_weights(&vols);
    let universe_ids: Vec<&str> = rows.iter().map(|r| r.stock_id.as_str()).collect();
    let (rho_20, rho_60, recent) = universe_correlation(store, &universe_ids, panel_date)?;
    let rho = match (rho_20, rho_60) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).context("近期日報酬不足，無法估計股票之間的平均相關")?,
    };
    let portfolio_vol = decision::equicorr_vol(&weights, &vols, rho);
    let exposure = (target_vol / portfolio_vol).min(1.0);

    // 安全檢查：持股組合最近 20 日的實際波動
    let short = decision::CORR_WINDOWS.0;
    let realized_vol: Option<f64> = {
        let series: Vec<f64> = (0..short)
            .map(|k| {
                chosen
                    .iter()
                    .zip(&weights)
                    .map(|(s, w)| {
                        let r = recent.get(&s.stock_id)?;
                        Some(w * r.get(r.len() - short + k).copied().flatten().unwrap_or(0.0))
                    })
                    .sum::<Option<f64>>()
            })
            .collect::<Option<Vec<f64>>>()
            .unwrap_or_default();
        (series.len() == short).then(|| {
            let m = series.iter().sum::<f64>() / short as f64;
            (series.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (short - 1) as f64).sqrt() * 252f64.sqrt()
        })
    };
    let spike_exposure = realized_vol.filter(|rv| *rv > portfolio_vol * SPIKE_RATIO).map(|rv| (target_vol / rv).min(1.0));

    let n = chosen.len();
    let breadth_warning = (n < MIN_RECOMMENDED).then(|| {
        let row = BREADTH.iter().rev().find(|(k, _, _)| *k <= n).unwrap_or(&BREADTH[0]);
        BreadthWarning { sample_size: row.0, p_lag_10pct: row.1, p_miss_top10: row.2 }
    });

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
    let positions = order
        .into_iter()
        .map(|i| {
            let s = chosen[i];
            Position {
                stock_id: s.stock_id.clone(),
                name: names.get(&s.stock_id).cloned().unwrap_or_default(),
                weight: weights[i],
                pred_vol: s.pred_vol,
                p_extreme: s.p_extreme,
                high_risk: s.pred_vol >= HIGH_RISK_VOL,
            }
        })
        .collect();

    Ok(DecisionReport {
        model_version: models.version,
        market_date,
        panel_date,
        market,
        holdings_given: !holdings.is_empty(),
        positions,
        missing,
        breadth_warning,
        caps_apply: decision::caps_apply(&vols),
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

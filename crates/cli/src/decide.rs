//! `fincial decide`：決策建議（不預測方向）。
//!
//! 依已驗證的風險預測給出：大盤風險狀態、持股分散度提醒、每檔建議權重（波動加權、
//! 高風險股上限減半、不建議放空），以及組合的預估波動與達到目標波動所需的持股比例。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use fincial_features::decision::{self, HIGH_RISK_VOL, VOL_RATIO_MEDIAN, VOL_RATIO_Q25, VOL_RATIO_Q75};
use fincial_features::risk::{self, RiskModels};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};

/// 分散程度回測（ml/decision_backtest.py，2015–2022，隨機挑股持有 12 個月）。
const BREADTH: &[(usize, f64, f64)] = &[
    // (檔數, 落後 100 檔等權重超過 10% 的機率, 完全錯過前 10% 大漲股的機率)
    (5, 0.352, 0.581),
    (10, 0.270, 0.331),
    (20, 0.179, 0.096),
    (30, 0.130, 0.022),
    (50, 0.080, 0.001),
];
const MIN_RECOMMENDED: usize = 30;

/// 選股範圍在 `end`（含）以前 20 日、60 日的平均兩兩相關（含息日報酬）。
type Returns = std::collections::HashMap<String, Vec<Option<f64>>>;

fn universe_correlation(store: &SqliteStorage, ids: &[&str], end: chrono::NaiveDate) -> Result<(Option<f64>, Option<f64>, Returns)> {
    use fincial_features::stock::{StockInputs, adjust};
    use fincial_storage::StockStorage;
    let calendar: Vec<chrono::NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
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

pub fn report(store: &SqliteStorage, target_vol: f64, holdings: &[String]) -> Result<()> {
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

    // 未指定持股時，以整個選股範圍示範
    let (chosen, missing): (Vec<_>, Vec<_>) = if holdings.is_empty() {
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
    // 選股範圍 100 檔的平均兩兩相關（20 日與 60 日取較大者），與回測驗證的做法相同
    let universe_ids: Vec<&str> = rows.iter().map(|r| r.stock_id.as_str()).collect();
    let (rho20, rho60, recent) = universe_correlation(store, &universe_ids, panel_date)?;
    let rho = match (rho20, rho60) {
        (Some(a), Some(b)) => a.max(b),
        (a, b) => a.or(b).context("近期日報酬不足，無法估計股票之間的平均相關")?,
    };
    let sigma = decision::equicorr_vol(&weights, &vols, rho);
    let exposure = (target_vol / sigma).min(1.0);
    let pct = |x: f64| format!("{:.0}%", x * 100.0);

    println!("# 決策建議（大盤資料到 {market_date}，個股資料到 {panel_date}，模型 {}）", models.version);
    println!("本工具不預測漲跌；以下只依已驗證的風險預測決定「分散、權重、整體風險」。\n");
    println!("## 1. 大盤：{}（預測未來 20 日波動 {}）", market.state.label(), pct(market.pred_vol));

    let n = chosen.len();
    println!("\n## 2. 分散程度：{} 檔", n);
    if n < MIN_RECOMMENDED {
        let row = BREADTH.iter().rev().find(|(k, _, _)| *k <= n).unwrap_or(&BREADTH[0]);
        println!(
            "- 注意：少於 {MIN_RECOMMENDED} 檔。歷史上隨機持有約 {} 檔一年，有 {} 的機率落後 100 檔等權重超過 10%，{} 的機率完全錯過前 10% 的大漲股",
            row.0,
            pct(row.1),
            pct(row.2)
        );
        println!("- 報酬集中在少數股票（前 20% 貢獻 77% 的正報酬）；挑不出是哪些時，分散或以 ETF 為主較安全");
    } else {
        println!("- 檔數足夠：歷史上持有 {MIN_RECOMMENDED} 檔以上，完全錯過前 10% 大漲股的機率約 2% 以下");
    }
    if !decision::caps_apply(&vols) {
        println!("- 檔數太少，單檔上限（15%、高風險股減半）無法同時滿足；權重只依波動倒數分配");
    }

    println!("\n## 3. 每檔建議權重（股票部位內；波動越高權重越低，預測波動 ≥ {} 上限減半）", pct(HIGH_RISK_VOL));
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|a, b| weights[*b].total_cmp(&weights[*a]));
    let show: Vec<usize> = if holdings.is_empty() { order.iter().copied().take(15).collect() } else { order.clone() };
    for i in show {
        let s = chosen[i];
        let name = names.get(&s.stock_id).map_or("", String::as_str);
        let flag = if s.pred_vol >= HIGH_RISK_VOL { "  高風險：不建議放空" } else { "" };
        println!("  {:<6} {:<8} 權重 {:>6.2}%  預測波動 {:>4}  極端漲跌 {:>4}{flag}", s.stock_id, name, weights[i] * 100.0, pct(s.pred_vol), pct(s.p_extreme));
    }
    if holdings.is_empty() && n > 15 {
        println!("  …（以整個選股範圍 {n} 檔示範；用 --holdings 指定自己的持股）");
    }
    if !missing.is_empty() {
        println!("  不在選股範圍、沒有風險預測：{}", missing.join("、"));
    }

    println!("\n## 4. 整體風險（目標年化波動 {}）", pct(target_vol));
    println!(
        "- 股票之間的平均相關：{}（20 日 {}、60 日 {}，取較大者）",
        pct(rho),
        rho20.map_or("-".into(), pct),
        rho60.map_or("-".into(), pct)
    );
    println!(
        "- 這組股票全額持有時，預估年化波動約 {}（回測中實際約為預估的 {}–{} 倍，中位數 {:.2}）",
        pct(sigma),
        VOL_RATIO_Q25,
        VOL_RATIO_Q75,
        VOL_RATIO_MEDIAN
    );
    // 安全檢查：持股組合最近 20 日的實際波動
    let short = decision::CORR_WINDOWS.0;
    let realized: Option<f64> = {
        let series: Vec<f64> = (0..short)
            .map(|k| {
                chosen.iter().zip(&weights).map(|(s, w)| {
                    let r = recent.get(&s.stock_id)?;
                    Some(w * r.get(r.len() - short + k).copied().flatten().unwrap_or(0.0))
                }).sum::<Option<f64>>()
            })
            .collect::<Option<Vec<f64>>>()
            .unwrap_or_default();
        (series.len() == short).then(|| {
            let m = series.iter().sum::<f64>() / short as f64;
            (series.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (short - 1) as f64).sqrt() * 252f64.sqrt()
        })
    };
    println!("- 要接近目標波動，股票部位約 {}，其餘為現金（每月調整一次即可）", pct(exposure));
    if let Some(rv) = realized {
        if rv > sigma * 1.25 {
            println!(
                "- ⚠ 這組持股最近 20 日的實際波動是 {}，明顯高於預估的 {}：波動正在急升，預估可能偏低；保守做法是依實際波動，股票部位約 {}",
                pct(rv),
                pct(sigma),
                pct((target_vol / rv).min(1.0))
            );
        } else {
            println!("- 這組持股最近 20 日的實際波動是 {}，與預估相近", pct(rv));
        }
    }
    println!("- 驗證：每月依此調整，實際波動落在目標 ±25% 的年份為 2015–2022 年 7/8、2023–2026 年 3/4；仍不是保證");
    println!("- 換股原則：權重變動小於 2 個百分點、或持股比例變動小於 10 個百分點時不必調整（成本是確定的）");
    Ok(())
}

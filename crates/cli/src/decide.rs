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
    let beta_col = columns.iter().position(|c| c == "beta_60").context("面板缺少 beta_60")?;
    let betas: HashMap<&str, Option<f64>> = rows.iter().map(|r| (r.stock_id.as_str(), r.values[beta_col])).collect();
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
    let bvec: Vec<Option<f64>> = chosen.iter().map(|s| betas.get(s.stock_id.as_str()).copied().flatten()).collect();
    let sigma = decision::portfolio_vol(&weights, &vols, &bvec, market.pred_vol);
    let calibrated = sigma * VOL_RATIO_MEDIAN;
    let exposure = (target_vol / calibrated).min(1.0);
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
        "- 這組股票全額持有時，預估年化波動約 {}（回測校準後；實際通常落在 {}–{}）",
        pct(calibrated),
        pct(sigma * VOL_RATIO_Q25),
        pct(sigma * VOL_RATIO_Q75)
    );
    println!("- 要接近目標波動，股票部位約 {}，其餘為現金", pct(exposure));
    println!("- 回測中每月調整無法把波動鎖定在目標 ±25%（危機時相關性上升），請把這當作估計，不是保證");
    println!("- 換股原則：權重變動小於 2 個百分點、或持股比例變動小於 10 個百分點時不必調整（成本是確定的）");
    Ok(())
}

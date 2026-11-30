//! `fincial risk`：每日風險報告（Rust 推論，不需要 Python）。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_core::RiskPrediction;
use fincial_features::risk::{self, RiskModels, StockRisk};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};

/// 模型訓練資料距今超過這麼多天就提示重新訓練。
const STALE_DAYS: i64 = 35;
const TOP: usize = 10;

/// 每日風險報告。`date` 指定某個交易日（預設為最新）；`catch_up` 會先補上次預測之後
/// 漏掉的交易日（只寫入紀錄，不印出），最後印出最新一天的報告。
pub fn report(store: &mut SqliteStorage, version: Option<&str>, date: Option<NaiveDate>, catch_up: bool) -> Result<()> {
    let models = RiskModels::from_rows(&store.risk_models(version)?).map_err(anyhow::Error::msg)?;
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let latest_panel = store.latest_panel_date()?.context("沒有個股面板，請先執行：fincial stock-features")?;
    let target = match date {
        Some(d) if calendar.contains(&d) => d,
        Some(d) => bail!("{d} 不是交易日或沒有加權指數資料"),
        None => *calendar.last().context("沒有加權指數資料")?,
    };

    if catch_up {
        let last = store.last_prediction_date("market", "risk-v1-2")?;
        let missed: Vec<NaiveDate> = calendar
            .iter()
            .copied()
            .filter(|d| last.is_some_and(|l| *d > l) && *d < target && *d <= latest_panel)
            .collect();
        for d in &missed {
            run(store, &models, *d, *d, false)?;
        }
        if !missed.is_empty() {
            println!("補上漏掉的 {} 個交易日：{} ~ {}", missed.len(), missed[0], missed[missed.len() - 1]);
        }
    }
    run(store, &models, target, target.min(latest_panel), true)
}

fn run(store: &mut SqliteStorage, models: &RiskModels, market_date: NaiveDate, panel_date: NaiveDate, show: bool) -> Result<()> {
    let features: HashMap<String, f64> = store
        .feature_values(fincial_features::FEATURE_SET, Some(market_date), Some(market_date))?
        .into_iter()
        .map(|v| (v.name, v.value))
        .collect();
    if features.is_empty() {
        bail!("{market_date} 沒有大盤特徵，請先執行：fincial market-features");
    }
    let market = risk::market_risk(models, &features).map_err(anyhow::Error::msg)?;

    let (columns, rows) = store.stock_panel_on(panel_date)?;
    if rows.is_empty() {
        bail!("{panel_date} 沒有個股面板資料");
    }
    let stocks = risk::stock_risk(models, &columns, &rows).map_err(anyhow::Error::msg)?;

    save(store, &models.version, market_date, &market, panel_date, &stocks)?;
    if show {
        let names: HashMap<String, String> = store.securities()?.into_iter().map(|s| (s.stock_id, s.name)).collect();
        print(models, market_date, &market, panel_date, &stocks, &names);
    }
    Ok(())
}

fn save(
    store: &mut SqliteStorage,
    version: &str,
    market_date: NaiveDate,
    m: &risk::MarketRisk,
    panel_date: NaiveDate,
    stocks: &[StockRisk],
) -> Result<()> {
    let row = |date, scope: &str, id: &str, metric: &str, value: f64| RiskPrediction {
        date,
        scope: scope.into(),
        id: id.into(),
        metric: metric.into(),
        value,
        model_version: version.into(),
    };
    let mut rows = vec![
        row(market_date, "market", "TAIEX", "pred_vol_20", m.pred_vol),
        row(market_date, "market", "TAIEX", "p_down5_10", m.p_down),
        row(market_date, "market", "TAIEX", "p_up3_10", m.p_up),
        row(market_date, "market", "TAIEX", "exposure_vol_target", m.exposure),
    ];
    if let Some(v) = m.past_vol {
        rows.push(row(market_date, "market", "TAIEX", "past_vol_20", v));
    }
    for s in stocks {
        rows.push(row(panel_date, "stock", &s.stock_id, "pred_vol_20", s.pred_vol));
        rows.push(row(panel_date, "stock", &s.stock_id, "p_extreme_20", s.p_extreme));
        if let Some(v) = s.vol_60 {
            rows.push(row(panel_date, "stock", &s.stock_id, "vol_60", v));
        }
    }
    store.upsert_risk_predictions(&rows)?;
    Ok(())
}

fn print(
    models: &RiskModels,
    market_date: NaiveDate,
    m: &risk::MarketRisk,
    panel_date: NaiveDate,
    stocks: &[StockRisk],
    names: &HashMap<String, String>,
) {
    println!("# 風險報告（大盤資料到 {market_date}，個股資料到 {panel_date}，模型 {}）", models.version);
    let age = (market_date.max(panel_date) - models.trained_through).num_days();
    if age > STALE_DAYS {
        println!("提示：模型訓練資料只到 {}（{age} 天前），建議執行 ml/risk_train.py 重新訓練", models.trained_through);
    }
    let pct = |x: f64| format!("{:.0}%", x * 100.0);
    println!("\n## 大盤：{}", m.state.label());
    println!(
        "- 預測未來 20 日波動率：{}（過去 20 日 {}；平常約 15–20%）",
        pct(m.pred_vol),
        m.past_vol.map_or("-".into(), pct)
    );
    println!("- 未來 10 日大漲 > +3% 的機率：{}（歷史平均約 22%）", pct(m.p_up));
    println!("- 未來 10 日大跌 < −5% 的機率：{}（歷史平均約 5%；此項未通過驗證，只作參考）", pct(m.p_down));
    println!("- 維持 15% 波動所需持股比例：{}（風險控制用，回測中不會提高報酬）", pct(m.exposure));

    println!("\n## 個股（選股範圍 {} 檔；極端漲跌 = 未來 20 日超額報酬落在前後 10%，基準 10%）", stocks.len());
    let mut sorted: Vec<&StockRisk> = stocks.iter().collect();
    sorted.sort_by(|a, b| b.pred_vol.total_cmp(&a.pred_vol));
    let line = |s: &StockRisk| {
        let name = names.get(&s.stock_id).map_or("", String::as_str);
        println!("  {:<6} {:<8} {:<12} 預測波動 {:>4}  極端漲跌 {:>4}", s.stock_id, name, s.industry, pct(s.pred_vol), pct(s.p_extreme));
    };
    println!("高風險 {TOP} 檔（容易暴漲暴跌：部位要小、避免放空）：");
    sorted.iter().take(TOP).for_each(|s| line(s));
    println!("低風險 {TOP} 檔：");
    sorted.iter().rev().take(TOP).for_each(|s| line(s));
}

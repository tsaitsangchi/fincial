//! 每日風險報告：計算大盤與選股範圍內每檔的風險，並寫入 `risk_predictions`（紙上交易紀錄）。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_core::RiskPrediction;
use fincial_features::risk::{self, MarketRisk, RiskModels, StockRisk};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde::Serialize;

/// 模型訓練資料距今超過這麼多天就提示重新訓練。
pub const STALE_DAYS: i64 = 35;
/// 補上漏掉的交易日時，只比對這個版本前綴的紀錄。
const CATCH_UP_PREFIX: &str = "risk-v1-2";

/// RSI（Wilder，含息還原價；0–100）。**描述用，不是買賣訊號**：大盤 2003–2022 年超買／超賣之後
/// 5／20／40 日報酬沒有顯著差異；個股 2012–2022 年與未來超額報酬的 IC 都 < 0.035（ml/cycle_diagnostics.py）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Rsi {
    pub rsi_6: Option<f64>,
    pub rsi_12: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct NamedStockRisk {
    pub name: String,
    /// 個股面板日的 RSI（只在查詢個股時顯示）
    pub rsi: Option<Rsi>,
    /// 報告日期（含）以前的最後收盤價
    pub close: Option<crate::LastClose>,
    #[serde(flatten)]
    pub risk: StockRisk,
}

#[derive(Debug, Clone, Serialize)]
pub struct RiskReport {
    pub model_version: String,
    pub trained_through: NaiveDate,
    pub market_date: NaiveDate,
    pub panel_date: NaiveDate,
    pub market: MarketRisk,
    /// 選股範圍內每檔（面板順序）
    pub stocks: Vec<NamedStockRisk>,
    /// 這次補上的交易日（`catch_up` 時）
    pub caught_up: Vec<NaiveDate>,
    /// `market` 的波動是照選擇權價格修正過的（[`crate::marketvol`]）時，風險模型原本的數字
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model_vol: Option<f64>,
    /// 大盤一個月的範圍過去有多常對（落在裡面、漲超過、跌超過）
    #[serde(skip_serializing_if = "Option::is_none")]
    pub market_seen: Option<String>,
    /// 選擇權的價格認為會震多大、平常報得比實際大還是小
    #[serde(skip_serializing_if = "Option::is_none")]
    pub market_options: Option<String>,
}

impl RiskReport {
    /// 模型訓練資料距離報告日期的天數。
    pub fn model_age_days(&self) -> i64 {
        (self.market_date.max(self.panel_date) - self.trained_through).num_days()
    }

    pub fn model_is_stale(&self) -> bool {
        self.model_age_days() > STALE_DAYS
    }
}

/// 每日風險報告。`date` 指定某個交易日（預設為最新）；`catch_up` 會先補上次預測之後
/// 漏掉的交易日（只寫入紀錄）。回傳指定（或最新）那天的報告，並把預測寫入資料庫。
pub fn risk_report(store: &mut SqliteStorage, version: Option<&str>, date: Option<NaiveDate>, catch_up: bool) -> Result<RiskReport> {
    let models = RiskModels::from_rows(&store.risk_models(version)?).map_err(anyhow::Error::msg)?;
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let latest_panel = store.latest_panel_date()?.context("沒有個股面板，請先執行：fincial stock-features")?;
    let target = match date {
        Some(d) if calendar.contains(&d) => d,
        Some(d) => bail!("{d} 不是交易日或沒有加權指數資料"),
        None => *calendar.last().context("沒有加權指數資料")?,
    };
    // 模型看過訓練期的結果：用它預測更早的日期等於偷看未來，會污染紙上交易紀錄
    if target < models.trained_through {
        bail!(
            "模型 {} 的訓練資料到 {}，不能用來產生 {target} 的預測（會偷看未來）；請用 --model-version 指定當時的模型",
            models.version,
            models.trained_through
        );
    }

    let mut caught_up = Vec::new();
    if catch_up {
        let last = store.last_prediction_date("market", CATCH_UP_PREFIX)?;
        let missed: Vec<NaiveDate> = calendar
            .iter()
            .copied()
            .filter(|d| last.is_some_and(|l| *d > l) && *d >= models.trained_through && *d < target && *d <= latest_panel)
            .collect();
        for d in &missed {
            compute(store, &models, *d, *d)?;
        }
        caught_up = missed;
    }
    let panel_date = target.min(latest_panel);
    let (market, stocks, rsi) = compute(store, &models, target, panel_date)?;
    let stocks = named(store, stocks, &rsi, target)?;
    Ok(RiskReport {
        model_version: models.version.clone(),
        trained_through: models.trained_through,
        market_date: target,
        panel_date,
        market,
        stocks,
        caught_up,
        model_vol: None,
        market_seen: None,
        market_options: None,
    })
}

/// 最新一天的風險報告，**不寫入**資料庫（給介面檢視用；紙上交易紀錄由 `fincial daily` 寫入）。
/// 大盤之後 20 天的波動：那天有照選擇權價格修正過的、而且正在用，就用它（紀錄裡兩個都有）。
pub fn latest_risk(store: &SqliteStorage) -> Result<RiskReport> {
    let models = RiskModels::from_rows(&store.risk_models(None)?).map_err(anyhow::Error::msg)?;
    let market_date = crate::last_market_date(store)?.context("沒有加權指數資料")?;
    let latest_panel = store.latest_panel_date()?.context("沒有個股面板，請先執行：fincial stock-features")?;
    let panel_date = market_date.min(latest_panel);
    let (market, stocks, rsi) = assess(store, &models, market_date, panel_date)?;
    let better = crate::marketvol::on_day(store, market_date)?;
    let model_vol = better.map(|_| market.pred_vol);
    let market = match better {
        Some(v) => market.with_vol(&models, v),
        None => market,
    };
    Ok(RiskReport {
        model_version: models.version.clone(),
        trained_through: models.trained_through,
        market_date,
        panel_date,
        market,
        stocks: named(store, stocks, &rsi, market_date)?,
        caught_up: Vec::new(),
        model_vol,
        market_seen: store.dir().and_then(|dir| crate::marketvol::seen_on(&dir, market_date)).map(|s| s.text()),
        market_options: store.dir().and_then(|dir| crate::marketvol::options_on(&dir, market_date)),
    })
}

fn named(store: &SqliteStorage, stocks: Vec<StockRisk>, rsi: &HashMap<String, Rsi>, as_of: NaiveDate) -> Result<Vec<NamedStockRisk>> {
    let names: HashMap<String, String> = store.securities()?.into_iter().map(|s| (s.stock_id, s.name)).collect();
    stocks
        .into_iter()
        .map(|risk| {
            Ok(NamedStockRisk {
                name: names.get(&risk.stock_id).cloned().unwrap_or_default(),
                rsi: rsi.get(&risk.stock_id).copied(),
                close: crate::last_close(store, &risk.stock_id, as_of)?,
                risk,
            })
        })
        .collect()
}

type Assessed = (MarketRisk, Vec<StockRisk>, HashMap<String, Rsi>);

/// 計算某一天的風險（不寫入）；另外取出面板上的 RSI。
fn assess(store: &SqliteStorage, models: &RiskModels, market_date: NaiveDate, panel_date: NaiveDate) -> Result<Assessed> {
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
    let col = |name: &str| columns.iter().position(|c| c == name);
    let (i6, i12) = (col("ta_rsi_6"), col("ta_rsi_12"));
    let rsi = rows
        .iter()
        .map(|r| {
            let get = |i: Option<usize>| i.and_then(|i| r.values[i]);
            (r.stock_id.clone(), Rsi { rsi_6: get(i6), rsi_12: get(i12) })
        })
        .collect();
    Ok((market, stocks, rsi))
}

/// 計算某一天的風險並寫入 `risk_predictions`。
fn compute(store: &mut SqliteStorage, models: &RiskModels, market_date: NaiveDate, panel_date: NaiveDate) -> Result<Assessed> {
    let assessed = assess(store, models, market_date, panel_date)?;
    save(store, &models.version, market_date, &assessed.0, panel_date, &assessed.1)?;
    Ok(assessed)
}

fn save(store: &mut SqliteStorage, version: &str, market_date: NaiveDate, m: &MarketRisk, panel_date: NaiveDate, stocks: &[StockRisk]) -> Result<()> {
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

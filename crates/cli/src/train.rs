//! `fincial train`：訓練風險模型並寫入 `risk_models`（取代 `ml/risk_train.py`）。
//!
//! `--out` 另外寫出模型規格與最新一天的預測（JSON），供 `ml/train_parity.py` 與 scikit-learn 比對。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use fincial_core::RiskModelRow;
use fincial_features::risk::ModelSpec;
use fincial_features::train::{self, MarketData};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde_json::json;

fn market_data(store: &SqliteStorage) -> Result<MarketData> {
    let values = store.feature_values(fincial_features::FEATURE_SET, Some(train::MARKET_START), None)?;
    let mut by_date: BTreeMap<NaiveDate, Vec<(String, f64)>> = BTreeMap::new();
    for v in values {
        by_date.entry(v.date).or_default().push((v.name, v.value));
    }
    let dates: Vec<NaiveDate> = by_date.keys().copied().collect();
    let mut features: HashMap<String, Vec<Option<f64>>> = HashMap::new();
    for (i, vals) in by_date.into_values().enumerate() {
        for (name, value) in vals {
            features.entry(name).or_insert_with(|| vec![None; dates.len()])[i] = Some(value);
        }
    }
    let label = |h: u32| -> Result<Vec<Option<f64>>> {
        let map: HashMap<NaiveDate, f64> = store.labels(fincial_features::FEATURE_SET, h)?.into_iter().collect();
        anyhow::ensure!(!map.is_empty(), "沒有 {h} 日標籤，請先執行：fincial market-features");
        Ok(dates.iter().map(|d| map.get(d).copied()).collect())
    };
    let fwd_10 = label(10)?;
    let ret_next = label(1)?;
    Ok(MarketData { dates, features, fwd_10, ret_next })
}

pub fn run(store: &mut SqliteStorage, dry_run: bool, out: Option<&Path>) -> Result<()> {
    let started = std::time::Instant::now();
    let market = market_data(store)?;
    let market_date = *market.dates.last().context("沒有大盤特徵，請先執行：fincial market-features")?;
    let market_specs = train::market_models(&market).map_err(anyhow::Error::msg)?;

    let cols = train::stock_columns();
    let rows = store.stock_panel_columns(&cols, train::STOCK_START)?;
    let (stock_date, stock_specs) = train::stock_models(&rows).map_err(anyhow::Error::msg)?;

    let version = format!("{}-{}", train::FAMILY, market_date.min(stock_date).format("%Y%m%d"));
    let get = |specs: &[(String, ModelSpec)], name: &str| specs.iter().find(|(n, _)| n == name).map(|(_, s)| s.clone()).expect("固定名稱");

    // 最新一天的預測（與 fincial risk 相同的推論），供一致性比對
    let last = market.dates.len() - 1;
    let market_value = |f: &str| market.features.get(f).and_then(|c| c[last]);
    let predict = |spec: &ModelSpec, value: &dyn Fn(&str) -> Option<f64>| spec.predict(value).map_err(anyhow::Error::msg);
    let mut reference = serde_json::Map::new();
    for (name, key) in [("market_vol", "market_vol"), ("market_p_down", "market_p_down"), ("market_p_up", "market_p_up")] {
        reference.insert(key.into(), json!(predict(&get(&market_specs, name), &market_value)?));
    }
    let today: Vec<_> = rows.iter().filter(|r| r.date == stock_date).collect();
    for name in ["stock_vol", "stock_extreme"] {
        let spec = get(&stock_specs, name);
        let mut m = serde_json::Map::new();
        for r in &today {
            let value = |f: &str| cols.iter().position(|c| *c == f).and_then(|i| r.values[i]);
            m.insert(r.stock_id.clone(), json!(predict(&spec, &value)?));
        }
        reference.insert(name.into(), serde_json::Value::Object(m));
    }

    let all: Vec<(String, ModelSpec, NaiveDate)> = market_specs
        .iter()
        .map(|(n, s)| (n.clone(), s.clone(), market_date))
        .chain(stock_specs.iter().map(|(n, s)| (n.clone(), s.clone(), stock_date)))
        .collect();
    if let Some(path) = out {
        let specs: serde_json::Map<String, serde_json::Value> =
            all.iter().map(|(n, s, _)| Ok((n.clone(), serde_json::to_value(s)?))).collect::<Result<_>>()?;
        let doc = json!({
            "model_version": version,
            "market_date": market_date.to_string(),
            "date": stock_date.to_string(),
            "specs": specs,
            "reference": reference,
        });
        std::fs::write(path, serde_json::to_string_pretty(&doc)?).with_context(|| format!("無法寫入 {}", path.display()))?;
        println!("已寫出模型規格與參考預測：{}", path.display());
    }

    let summary = format!(
        "{} 個模型（大盤資料到 {market_date}、{} 天；個股面板到 {stock_date}、{} 列），{:.0} 秒",
        all.len(),
        market.dates.len(),
        rows.len(),
        started.elapsed().as_secs_f64()
    );
    if dry_run {
        println!("試算完成（未寫入資料庫）：{version}，{summary}");
        return Ok(());
    }
    let model_rows: Vec<RiskModelRow> = all
        .into_iter()
        .map(|(name, spec, trained_through)| Ok(RiskModelRow { model_version: version.clone(), name, trained_through, spec: serde_json::to_string(&spec)? }))
        .collect::<Result<_>>()?;
    store.replace_risk_models(&version, &model_rows)?;
    println!("已寫入 risk_models：{version}，{summary}");
    Ok(())
}

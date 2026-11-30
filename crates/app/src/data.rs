//! 從資料庫讀取訓練與評估共用的資料。

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use chrono::NaiveDate;
use fincial_features::train::{self, MarketData};
use fincial_storage::{SqliteStorage, Storage};

/// 大盤特徵（`MARKET_START` 以後）與 10 日、1 日報酬標籤。
pub fn market_data(store: &SqliteStorage) -> Result<MarketData> {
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

//! 大盤之後 5 個交易日：漲 ≥ +2%、盤整、跌 ≤ −2% 的機會（docs/preregistration/market_3way_5d.md，2026-12-08 通過）。
//!
//! 每晚由 `fincial market-next5`（`fincial daily` 的一步）計算：結果寫到資料庫旁的 [`NEXT5_FILE`]，
//! 頁面上的數字記進預測對帳，並對帳 5 個交易日前的預測。模型見 [`fincial_features::next5`]。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use fincial_core::decimal;
use fincial_features::next5::{self, FEATURES, HORIZON, Inputs, KIND_DOWN, KIND_UP, Next5};
use fincial_storage::{PredictionRow, SqliteStorage, Storage};

/// 寫在資料庫旁的結果檔
pub const NEXT5_FILE: &str = "market_next5.json";

/// 交易日曆：加權指數有成交量的日子（和研究版 `ml/turning_points.py` 的 load 相同）與收盤。
fn calendar(store: &SqliteStorage) -> Result<(Vec<NaiveDate>, Vec<f64>)> {
    let bars: Vec<_> = store.daily_bars("TAIEX", None, None)?.into_iter().filter(|b| b.volume > 0).collect();
    anyhow::ensure!(!bars.is_empty(), "沒有加權指數資料，請先執行：fincial sync market");
    Ok((bars.iter().map(|b| b.date).collect(), bars.iter().map(|b| decimal::to_f64(b.close)).collect()))
}

/// 用資料庫裡全部的資料算今天的三個機會、燈號，和過去 30 個交易日的燈號（每一天用那天以前的資料重新訓練）。
pub fn compute(store: &SqliteStorage) -> Result<Next5> {
    let inp = inputs(store)?;
    let mut r = next5::next5(&inp).map_err(anyhow::Error::msg)?;
    r.history = next5::history(&inp, next5::HISTORY_DAYS);
    // 兩週 ±3% 的平常比例（頁面和 AI 對話的「兩週」：漲跌用同一個門檻，跌超過 3% 的模型沒有通過驗證，只給平常的比例）
    r.two_week = next5::base_rates(&inp, next5::TEN);
    Ok(r)
}

/// 模型用的資料：交易日曆、加權指數收盤、15 個特徵（研究程式也用，例如逐年重新訓練的回測）。
pub fn inputs(store: &SqliteStorage) -> Result<Inputs> {
    let (dates, close) = calendar(store)?;
    let pos: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let col: HashMap<&str, usize> = FEATURES.iter().enumerate().map(|(j, f)| (*f, j)).collect();
    let mut features = vec![vec![None; dates.len()]; FEATURES.len()];
    for v in store.feature_values(fincial_features::FEATURE_SET, Some(fincial_features::train::MARKET_START), None)? {
        if let (Some(&i), Some(&j)) = (pos.get(&v.date), col.get(v.name.as_str())) {
            features[j][i] = Some(v.value);
        }
    }
    Ok(Inputs { dates, close, features })
}

/// 頁面上的兩個數字記進預測對帳（盤整由兩者推得，不另外記）。回傳新記的筆數。
pub fn record(store: &mut SqliteStorage, r: &Next5) -> Result<usize> {
    let raw = |page: f64, model: f64| (page != model).then_some(model);
    let row = |kind: &str, p: f64, base: f64, p_raw: Option<f64>| PredictionRow {
        date: r.as_of,
        kind: kind.into(),
        id: "TAIEX".into(),
        horizon: HORIZON as i64,
        p,
        base: Some(base),
        p_raw,
    };
    Ok(store.record_predictions(&[
        row(KIND_UP, r.up, r.base_up, raw(r.up, r.up_raw)),
        row(KIND_DOWN, r.down, r.base_down, raw(r.down, r.down_raw)),
    ])?)
}

/// 到期（5 個交易日後的收盤已經有了）的預測補上結果。回傳補上的筆數。
pub fn resolve(store: &mut SqliteStorage) -> Result<usize> {
    let (dates, close) = calendar(store)?;
    let pos: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let mut done = 0;
    for kind in [KIND_UP, KIND_DOWN] {
        for (date, id) in store.open_predictions(kind)? {
            // 預測日不在交易日曆裡（例如那天後來沒有成交量的資料）：留著，不猜
            let Some(&i) = pos.get(&date) else { continue };
            if i + HORIZON >= dates.len() {
                continue;
            }
            let hit = next5::outcome(kind, close[i], close[i + HORIZON]).expect("只有這兩種");
            store.resolve_prediction(date, kind, &id, hit, dates[i + HORIZON])?;
            done += 1;
        }
    }
    Ok(done)
}

/// 寫結果檔（先寫暫存檔再改名，頁面不會讀到寫一半的檔案）。
pub fn write(dir: &Path, r: &Next5) -> Result<()> {
    let path = dir.join(NEXT5_FILE);
    let tmp = dir.join(format!("{NEXT5_FILE}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(r)?).with_context(|| format!("無法寫入 {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("無法寫入 {}", path.display()))
}

/// 讀結果檔；不存在或格式不對時回傳 None。
pub fn read(dir: &Path) -> Option<Next5> {
    serde_json::from_slice(&std::fs::read(dir.join(NEXT5_FILE)).ok()?).ok()
}

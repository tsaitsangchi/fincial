//! 台指選擇權（TXO）與台指期（TX）的每日加總。
//!
//! 選擇權：買權、賣權的成交量與未平倉量。
//!
//! FinMind 的 TaiwanOptionDaily 每天每個履約價、每個到期月份一列（約數千列）。
//! 這裡只保留一般交易時段（`trading_session = position`），依日期把全部合約加總，
//! 寫成大盤序列：`opt:TXO:call_volume`、`put_volume`、`call_oi`、`put_oi`。
//! 每次請求一個月，以月為單位增量同步。

use std::collections::BTreeMap;

use chrono::{Datelike, Months, NaiveDate};
use fincial_core::SeriesPoint;
use fincial_storage::Storage;
use serde::Deserialize;

use crate::finmind::FinMindClient;
use crate::sync::{Result, SyncReport, next_range};

pub const DATASET: &str = "TaiwanOptionDaily";
pub const OPTION_ID: &str = "TXO";
const SYNC_KEY: &str = "TXO:aggregate";

#[derive(Debug, Deserialize)]
struct OptionRow {
    date: String,
    call_put: String,
    #[serde(default)]
    volume: f64,
    #[serde(default)]
    open_interest: f64,
    #[serde(default)]
    trading_session: Option<String>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct Totals {
    call_volume: f64,
    put_volume: f64,
    call_oi: f64,
    put_oi: f64,
}

/// 依日期加總（只含一般交易時段）。
fn aggregate(rows: &[OptionRow]) -> BTreeMap<NaiveDate, Totals> {
    let mut out: BTreeMap<NaiveDate, Totals> = BTreeMap::new();
    for r in rows {
        if r.trading_session.as_deref().is_some_and(|s| s != "position") {
            continue;
        }
        let Some(date) = r.date.get(..10).and_then(|d| fincial_core::parse_date(d).ok()) else { continue };
        let t = out.entry(date).or_default();
        match r.call_put.as_str() {
            "call" => {
                t.call_volume += r.volume;
                t.call_oi += r.open_interest;
            }
            "put" => {
                t.put_volume += r.volume;
                t.put_oi += r.open_interest;
            }
            _ => {}
        }
    }
    out
}

fn to_points(totals: &BTreeMap<NaiveDate, Totals>) -> Vec<SeriesPoint> {
    let mut out = Vec::with_capacity(totals.len() * 4);
    for (date, t) in totals {
        for (field, value) in [("call_volume", t.call_volume), ("put_volume", t.put_volume), ("call_oi", t.call_oi), ("put_oi", t.put_oi)] {
            out.push(SeriesPoint { series_id: format!("opt:{OPTION_ID}:{field}"), date: *date, value });
        }
    }
    out
}

/// 增量同步，一次一個月。`on_chunk` 在每個月完成後呼叫（顯示進度用）。
pub async fn sync_option_aggregates(
    client: &FinMindClient,
    store: &mut impl Storage,
    default_start: NaiveDate,
    today: NaiveDate,
    on_chunk: impl FnMut(NaiveDate, NaiveDate, usize),
) -> Result<SyncReport> {
    sync_monthly(client, store, DATASET, Some(OPTION_ID), SYNC_KEY, 1, default_start, today, |rows| {
        let rows: Vec<OptionRow> = rows.into_iter().filter_map(|r| serde_json::from_value(serde_json::Value::Object(r)).ok()).collect();
        let totals = aggregate(&rows);
        (to_points(&totals), totals.len())
    }, on_chunk)
    .await
}

/// 台指期（TX）每日：近月合約收盤價、全部月份合約的成交量與未平倉量（一般交易時段）。
pub async fn sync_futures_aggregates(
    client: &FinMindClient,
    store: &mut impl Storage,
    default_start: NaiveDate,
    today: NaiveDate,
    on_chunk: impl FnMut(NaiveDate, NaiveDate, usize),
) -> Result<SyncReport> {
    sync_monthly(client, store, FUTURES_DATASET, Some(FUTURES_ID), FUTURES_SYNC_KEY, 12, default_start, today, |rows| {
        let rows: Vec<FuturesRow> = rows.into_iter().filter_map(|r| serde_json::from_value(serde_json::Value::Object(r)).ok()).collect();
        let daily = aggregate_futures(&rows);
        (futures_points(&daily), daily.len())
    }, on_chunk)
    .await
}

pub const FUTURES_DATASET: &str = "TaiwanFuturesDaily";
pub const FUTURES_ID: &str = "TX";
const FUTURES_SYNC_KEY: &str = "TX:aggregate";

#[derive(Debug, Deserialize)]
struct FuturesRow {
    date: String,
    contract_date: String,
    #[serde(default)]
    close: f64,
    #[serde(default)]
    volume: f64,
    #[serde(default)]
    open_interest: f64,
    #[serde(default)]
    trading_session: Option<String>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct FuturesDay {
    near_close: f64,
    volume: f64,
    oi: f64,
}

/// 近月 = 當天最小的單一月份合約（排除價差合約 YYYYMM/YYYYMM 與週合約）。
fn aggregate_futures(rows: &[FuturesRow]) -> BTreeMap<NaiveDate, FuturesDay> {
    let mut near: BTreeMap<NaiveDate, (String, f64)> = BTreeMap::new();
    let mut out: BTreeMap<NaiveDate, FuturesDay> = BTreeMap::new();
    for r in rows {
        if r.trading_session.as_deref().is_some_and(|s| s != "position") {
            continue;
        }
        let c = r.contract_date.trim();
        if c.len() != 6 || !c.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Some(date) = r.date.get(..10).and_then(|d| fincial_core::parse_date(d).ok()) else { continue };
        let day = out.entry(date).or_default();
        day.volume += r.volume;
        day.oi += r.open_interest;
        if r.close > 0.0 {
            let e = near.entry(date).or_insert_with(|| (c.to_string(), r.close));
            if c < e.0.as_str() {
                *e = (c.to_string(), r.close);
            }
        }
    }
    for (date, (_, close)) in near {
        out.entry(date).or_default().near_close = close;
    }
    out.retain(|_, d| d.near_close > 0.0);
    out
}

fn futures_points(days: &BTreeMap<NaiveDate, FuturesDay>) -> Vec<SeriesPoint> {
    let mut out = Vec::with_capacity(days.len() * 3);
    for (date, d) in days {
        for (field, value) in [("near_close", d.near_close), ("volume", d.volume), ("oi", d.oi)] {
            out.push(SeriesPoint { series_id: format!("fut:{FUTURES_ID}:{field}"), date: *date, value });
        }
    }
    out
}

/// 黃金價格：資料為盤中報價，每天只保留最後一筆（`gold:Price`）。一次請求一年。
pub async fn sync_gold(
    client: &FinMindClient,
    store: &mut impl Storage,
    default_start: NaiveDate,
    today: NaiveDate,
    on_chunk: impl FnMut(NaiveDate, NaiveDate, usize),
) -> Result<SyncReport> {
    sync_monthly(client, store, "GoldPrice", None, "gold:daily", 12, default_start, today, |rows| {
        let mut last: BTreeMap<NaiveDate, (String, f64)> = BTreeMap::new();
        for r in rows {
            let (Some(stamp), Some(price)) = (r.get("date").and_then(|v| v.as_str()), r.get("Price").and_then(|v| v.as_f64())) else { continue };
            let Some(date) = stamp.get(..10).and_then(|d| fincial_core::parse_date(d).ok()) else { continue };
            let e = last.entry(date).or_insert_with(|| (stamp.to_string(), price));
            if stamp >= e.0.as_str() {
                *e = (stamp.to_string(), price);
            }
        }
        let n = last.len();
        (last.into_iter().map(|(date, (_, value))| SeriesPoint { series_id: "gold:Price".into(), date, value }).collect(), n)
    }, on_chunk)
    .await
}

/// 每次請求 `chunk_months` 個月、轉成序列點寫入，並記錄同步進度。
#[allow(clippy::too_many_arguments)]
async fn sync_monthly(
    client: &FinMindClient,
    store: &mut impl Storage,
    dataset: &'static str,
    data_id: Option<&str>,
    key: &str,
    chunk_months: u32,
    default_start: NaiveDate,
    today: NaiveDate,
    convert: impl Fn(Vec<serde_json::Map<String, serde_json::Value>>) -> (Vec<SeriesPoint>, usize),
    mut on_chunk: impl FnMut(NaiveDate, NaiveDate, usize),
) -> Result<SyncReport> {
    let last = store.last_synced(dataset, key)?;
    let Some((mut start, end)) = next_range(last, default_start, today) else {
        return Ok(SyncReport { dataset, key: key.into(), requested: None, written: 0, last_date: last });
    };
    let first = start;
    let (mut written, mut last_date) = (0, last);
    while start <= end {
        let month_end = NaiveDate::from_ymd_opt(start.year(), start.month(), 1)
            .and_then(|d| d.checked_add_months(Months::new(chunk_months)))
            .and_then(|d| d.pred_opt())
            .expect("合法日期")
            .min(end);
        let rows: Vec<serde_json::Map<String, serde_json::Value>> =
            client.fetch(dataset, data_id, Some(start), Some(month_end)).await?;
        let (points, days) = convert(rows);
        written += store.upsert_series(&points)?;
        if let Some(d) = points.iter().map(|p| p.date).max() {
            store.set_last_synced(dataset, key, d)?;
            last_date = Some(d);
        }
        on_chunk(start, month_end, days);
        start = month_end.succ_opt().expect("合法日期");
    }
    Ok(SyncReport { dataset, key: key.into(), requested: Some((first, end)), written, last_date })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregates_regular_session_only() {
        let rows: Vec<OptionRow> = serde_json::from_str(
            r#"[
            {"date": "2026-10-01", "call_put": "call", "volume": 10, "open_interest": 100, "trading_session": "position"},
            {"date": "2026-10-01", "call_put": "call", "volume": 5, "open_interest": 50, "trading_session": "position"},
            {"date": "2026-10-01", "call_put": "put", "volume": 7, "open_interest": 70, "trading_session": "position"},
            {"date": "2026-10-01", "call_put": "put", "volume": 99, "open_interest": 0, "trading_session": "after_market"},
            {"date": "2001-12-24", "call_put": "put", "volume": 3, "open_interest": 9}
        ]"#,
        )
        .unwrap();
        let t = aggregate(&rows);
        let d = fincial_core::parse_date("2026-10-01").unwrap();
        assert_eq!(t[&d], Totals { call_volume: 15.0, put_volume: 7.0, call_oi: 150.0, put_oi: 70.0 });
        assert_eq!(t.len(), 2, "沒有交易時段欄位的舊資料視為一般時段");
        let pts = to_points(&t);
        assert_eq!(pts.len(), 8);
        assert!(pts.iter().any(|p| p.series_id == "opt:TXO:put_oi" && p.value == 70.0));
    }

    #[test]
    fn futures_near_month_and_totals() {
        let rows: Vec<FuturesRow> = serde_json::from_str(
            r#"[
            {"date": "2026-11-25", "contract_date": "202612", "close": 38200, "volume": 100000, "open_interest": 80000, "trading_session": "position"},
            {"date": "2026-11-25", "contract_date": "202701", "close": 38150, "volume": 2000, "open_interest": 5000, "trading_session": "position"},
            {"date": "2026-11-25", "contract_date": "202612/202701", "close": 50, "volume": 300, "open_interest": 0, "trading_session": "position"},
            {"date": "2026-11-25", "contract_date": "202612", "close": 38300, "volume": 40000, "open_interest": 0, "trading_session": "after_market"}
        ]"#,
        )
        .unwrap();
        let d = aggregate_futures(&rows);
        let day = d[&fincial_core::parse_date("2026-11-25").unwrap()];
        assert_eq!(day, FuturesDay { near_close: 38200.0, volume: 102000.0, oi: 85000.0 });
        assert_eq!(futures_points(&d).len(), 3);
    }
}

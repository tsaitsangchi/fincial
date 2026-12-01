//! 每日更新的健康狀態：最近一次 `fincial daily` 各步驟是否成功（`daily_status.json`），以及各項資料的日期是否過期。

use std::path::Path;

use anyhow::Result;
use chrono::{Datelike, Duration, Local, NaiveDate, Timelike, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde::Serialize;

pub const STATUS_FILE: &str = "daily_status.json";
/// 每日更新大約在這個時間之後完成（cron 22:30 開始）
const DAILY_DONE_HOUR: u32 = 23;
/// 落後這麼多個平日以上才視為過期（容許一天假日）
const STALE_WEEKDAYS: i64 = 2;

#[derive(Debug, Clone, Serialize)]
pub struct DataAge {
    pub name: String,
    pub date: Option<NaiveDate>,
    /// 比預期的最新交易日落後幾個平日
    pub behind: Option<i64>,
    pub stale: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Health {
    /// 預期資料應該更新到的交易日（以平日估計，不含國定假日）
    pub expected: NaiveDate,
    /// 最近一次每日更新的紀錄（daily_status.json 原樣）
    pub daily: Option<serde_json::Value>,
    pub data: Vec<DataAge>,
    /// 有失敗的步驟或過期的資料
    pub warning: bool,
}

fn is_weekday(d: NaiveDate) -> bool {
    !matches!(d.weekday(), Weekday::Sat | Weekday::Sun)
}

/// 預期的最新交易日：每日更新完成後是今天，之前是上一個平日。
fn expected_date(now: chrono::NaiveDateTime) -> NaiveDate {
    let mut d = now.date();
    if now.hour() < DAILY_DONE_HOUR {
        d -= Duration::days(1);
    }
    while !is_weekday(d) {
        d -= Duration::days(1);
    }
    d
}

fn weekdays_between(a: NaiveDate, b: NaiveDate) -> i64 {
    let mut n = 0;
    let mut d = a;
    while d < b {
        d += Duration::days(1);
        if is_weekday(d) {
            n += 1;
        }
    }
    n
}

fn json_date(dir: &Path, file: &str, key: &str) -> Option<NaiveDate> {
    let text = std::fs::read_to_string(dir.join(file)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.get(key)?.as_str()?.parse().ok()
}

pub fn health(store: &SqliteStorage, dir: &Path) -> Result<Health> {
    let expected = expected_date(Local::now().naive_local());
    let daily = std::fs::read_to_string(dir.join(STATUS_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let items = [
        ("加權指數", store.daily_bars("TAIEX", None, None)?.last().map(|b| b.date)),
        ("個股面板", store.latest_panel_date()?),
        ("紙上交易與方向機率", json_date(dir, crate::ADVICE_FILE, "as_of")),
        ("權證報價", json_date(dir, crate::WARRANTS_FILE, "as_of")),
    ];
    let data: Vec<DataAge> = items
        .into_iter()
        .map(|(name, date)| {
            let behind = date.map(|d| weekdays_between(d, expected));
            DataAge { name: name.to_string(), date, behind, stale: behind.is_none_or(|b| b >= STALE_WEEKDAYS) }
        })
        .collect();
    let failed = daily.as_ref().and_then(|d| d.get("failed")).and_then(|f| f.as_array()).is_some_and(|f| !f.is_empty());
    let warning = failed || data.iter().any(|d| d.stale);
    Ok(Health { expected, daily, data, warning })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_date_before_and_after_daily_run() {
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        // 2026-12-01 是週二
        assert_eq!(expected_date(d("2026-12-01").and_hms_opt(10, 0, 0).unwrap()), d("2026-11-30"));
        assert_eq!(expected_date(d("2026-12-01").and_hms_opt(23, 30, 0).unwrap()), d("2026-12-01"));
        // 週一早上 → 上週五
        assert_eq!(expected_date(d("2026-11-30").and_hms_opt(9, 0, 0).unwrap()), d("2026-11-27"));
        assert_eq!(weekdays_between(d("2026-11-27"), d("2026-12-01")), 2);
    }
}

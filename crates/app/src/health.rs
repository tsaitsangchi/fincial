//! 每日更新的健康狀態：最近一次 `fincial daily` 各步驟是否成功（`daily_status.json`），以及各項資料的日期是否過期。

use std::path::Path;

use anyhow::Result;
use chrono::{Datelike, Duration, Local, NaiveDate, Timelike, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde::Serialize;

pub const STATUS_FILE: &str = "daily_status.json";
const MODEL_HISTORY_FILE: &str = "model_history.json";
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
pub struct ModelStatus {
    pub name: String,
    /// 最近一次訓練日期
    pub trained: Option<NaiveDate>,
    /// 最近一次驗證是否達到事先設定的條件（沒達到時頁面自動改用原本的做法）
    pub passed: Option<bool>,
    /// 超過 45 天沒有重訓，或最近一次驗證沒通過
    pub warning: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Health {
    /// 預期資料應該更新到的交易日（以平日估計，不含國定假日）
    pub expected: NaiveDate,
    /// 每月重訓的模型（data/model_history.json）
    pub models: Vec<ModelStatus>,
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
        ("實際結果檢討", json_date(dir, crate::LIVE_REVIEW_FILE, "as_of")),
    ];
    let data: Vec<DataAge> = items
        .into_iter()
        .map(|(name, date)| {
            let behind = date.map(|d| weekdays_between(d, expected));
            DataAge { name: name.to_string(), date, behind, stale: behind.is_none_or(|b| b >= STALE_WEEKDAYS) }
        })
        .collect();
    let failed = daily.as_ref().and_then(|d| d.get("failed")).and_then(|f| f.as_array()).is_some_and(|f| !f.is_empty());
    let models = model_status(dir);
    let warning = failed || data.iter().any(|d| d.stale) || models.iter().any(|m| m.warning);
    Ok(Health { expected, models, daily, data, warning })
}

/// 每個模型最近一次的訓練與驗證結果。
fn model_status(dir: &Path) -> Vec<ModelStatus> {
    let Some(h) = std::fs::read_to_string(dir.join(MODEL_HISTORY_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    else {
        return Vec::new();
    };
    let today = Local::now().date_naive();
    h.as_object()
        .map(|o| {
            o.iter()
                .map(|(name, runs)| {
                    let last = runs.as_array().and_then(|a| a.last());
                    let trained = last.and_then(|l| l.get("date")).and_then(|d| d.as_str()).and_then(|d| d.parse().ok());
                    let passed = last.and_then(|l| l.get("passed")).and_then(serde_json::Value::as_bool);
                    let old = trained.is_none_or(|t: NaiveDate| (today - t).num_days() > 45);
                    ModelStatus { name: name.clone(), trained, passed, warning: old || passed == Some(false) }
                })
                .collect()
        })
        .unwrap_or_default()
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

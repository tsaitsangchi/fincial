//! 每日更新的健康狀態：最近一次 `fincial daily` 各步驟是否成功（`daily_status.json`）、各項資料的日期是否過期、硬碟還剩多少。

use std::collections::HashSet;
use std::fs::OpenOptions;
use std::path::Path;

use anyhow::Result;
use chrono::{Datelike, Duration, Local, NaiveDate, NaiveDateTime, Timelike, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage};
use serde::Serialize;

use crate::stockthink::night;

pub const STATUS_FILE: &str = "daily_status.json";
const MODEL_HISTORY_FILE: &str = "model_history.json";
/// 一致性檢查（`ml/consistency_check.py` 每晚寫入）：同一件事在不同分頁的數字、連動的 ETF、資料日期、預測對帳
pub const CONSISTENCY_FILE: &str = "consistency.json";
/// 休市日（`ml/market_calendar.py` 每晚寫入：證交所公布的休市日＋過去實際沒有交易的平日）；沒有這個檔案時，平日都當作交易日
pub const HOLIDAYS_FILE: &str = "market_holidays.json";
/// 每日更新大約在這個時間之後完成（cron 22:30 開始）
const DAILY_DONE_HOUR: u32 = 23;
/// 落後這麼多個交易日以上才視為過期（容許颱風假等事先不知道的休市）
const STALE_DAYS: i64 = 2;
/// 硬碟剩不到這麼多就提醒（GB）：每晚編譯、備份大約要 8 GB，留兩倍
const LOW_GB: u64 = 15;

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
    /// 超過 45 天沒有重訓（要處理）。沒通過不算：規則就是自動不用它，不是系統有問題
    pub warning: bool,
    /// 一週內重新評估，本來通過、這次沒通過：頁面說一聲
    pub just_failed: bool,
}

/// 硬碟還剩多少。只留整數 GB：頁面沒變就不用重送
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Disk {
    pub name: &'static str,
    pub free_gb: u64,
    pub total_gb: u64,
    /// 剩不到 [`LOW_GB`]：寫滿了每晚的更新會失敗
    pub low: bool,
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
    /// 漏跑的每日更新（應在這一天 22:30 開始卻沒有開始、或中途中斷）；排程會在開機後或下一個整點自動補跑
    pub missed: Option<NaiveDate>,
    /// 一致性檢查的結果（data/consistency.json 原樣：counts、checks）
    pub consistency: Option<serde_json::Value>,
    /// 最快會滿的那一顆硬碟（量不到的系統沒有）
    pub disk: Option<Disk>,
    /// 有失敗的步驟、過期的資料、漏跑、硬碟快滿了，或一致性檢查有「不一致」
    pub warning: bool,
}

/// 每日更新的排程時間（與 scripts/install_cron.sh 相同：週一到週五 22:30）。
pub const SCHEDULE: (u32, u32) = (22, 30);

/// 漏跑檢查：E = 最近一個排程時間已過的交易日（休市日不算）。上次開始的時間早於 E 的排程時間（電腦沒開、睡眠），
/// 或上次中途中斷（`interrupted`），就回傳 E，代表需要補跑 E 的每日更新。
pub fn missed_run(now: NaiveDateTime, last_started: Option<NaiveDateTime>, interrupted: bool, holidays: &HashSet<NaiveDate>) -> Option<NaiveDate> {
    let at = |d: NaiveDate| d.and_hms_opt(SCHEDULE.0, SCHEDULE.1, 0).expect("固定時間");
    let mut e = now.date();
    while !is_trading(e, holidays) || at(e) > now {
        e -= Duration::days(1);
    }
    (interrupted || last_started.is_none_or(|s| s < at(e))).then_some(e)
}

/// 依資料目錄的 `daily_status.json` 與 `logs/daily.lock` 判斷是否漏跑（見 [`missed_run`]）。
pub fn missed_daily(dir: &Path) -> Option<NaiveDate> {
    let status = std::fs::read_to_string(dir.join(STATUS_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let field = |k: &str| status.as_ref().and_then(|s| s.get(k).cloned());
    let started = field("started").and_then(|v| v.as_str().and_then(|s| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S").ok()));
    // 狀態是「進行中」但鎖沒有被占用：上次在中途中斷（例如關機）
    let running = field("running").and_then(|v| v.as_bool()).unwrap_or(false);
    let interrupted = running && lock_free(&dir.join("logs").join("daily.lock"));
    missed_run(Local::now().naive_local(), started, interrupted, &holidays(dir))
}

/// 休市日（見 [`HOLIDAYS_FILE`]）；讀不到時是空的，所有平日都當作交易日。
fn holidays(dir: &Path) -> HashSet<NaiveDate> {
    std::fs::read_to_string(dir.join(HOLIDAYS_FILE))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| v.get("holidays")?.as_array().map(|a| a.iter().filter_map(|d| d.as_str()?.parse().ok()).collect()))
        .unwrap_or_default()
}

/// 這天股市有沒有開（照休市日的表）
pub fn opens(dir: &Path, day: NaiveDate) -> bool {
    is_trading(day, &holidays(dir))
}

fn is_trading(d: NaiveDate, holidays: &HashSet<NaiveDate>) -> bool {
    is_weekday(d) && !holidays.contains(&d)
}

/// `day` 的下一個交易日什麼時候開盤（早上 9 點）：照公布的休市日，放假不算。臨時休市（颱風）的日子當作有開盤
pub fn next_open(dir: &Path, day: NaiveDate) -> NaiveDateTime {
    opening(day, &holidays(dir))
}

/// `day` 以後第 `n` 個交易日（照公布的休市日；臨時休市算不到，所以給人看時要寫「左右」）
pub fn nth_open(dir: &Path, day: NaiveDate, n: usize) -> NaiveDate {
    let off = holidays(dir);
    day.iter_days().skip(1).filter(|d| is_trading(*d, &off)).nth(n.saturating_sub(1)).unwrap_or(day)
}

/// 今天不開盤（週末、放假）：下一個開盤日從什麼時候開始（那天的 0 點）；今天有開盤是 None
pub fn closed_until(dir: &Path, now: NaiveDateTime) -> Option<NaiveDateTime> {
    closed(now, &holidays(dir))
}

fn closed(now: NaiveDateTime, holidays: &HashSet<NaiveDate>) -> Option<NaiveDateTime> {
    (!is_trading(now.date(), holidays)).then(|| opening(now.date(), holidays).date().and_time(chrono::NaiveTime::MIN))
}

fn opening(day: NaiveDate, holidays: &HashSet<NaiveDate>) -> NaiveDateTime {
    let next = day.iter_days().skip(1).find(|d| is_trading(*d, holidays)).expect("以後總有交易日");
    next.and_hms_opt(9, 0, 0).expect("固定時間")
}

/// 每日更新的檔案鎖目前沒有人占用（`fincial daily` 執行中會一直持有）。
fn lock_free(path: &Path) -> bool {
    match OpenOptions::new().write(true).open(path) {
        Ok(f) => f.try_lock().is_ok(), // 拿到的鎖在 f 關閉時釋放
        Err(_) => true,
    }
}

fn is_weekday(d: NaiveDate) -> bool {
    !matches!(d.weekday(), Weekday::Sat | Weekday::Sun)
}

/// 預期的最新交易日：每日更新完成後是今天，之前是上一個交易日（休市日不算）。
fn expected_date(now: chrono::NaiveDateTime, holidays: &HashSet<NaiveDate>) -> NaiveDate {
    let mut d = now.date();
    if now.hour() < DAILY_DONE_HOUR {
        d -= Duration::days(1);
    }
    while !is_trading(d, holidays) {
        d -= Duration::days(1);
    }
    d
}

/// a 之後到 b（含）有幾個交易日。
fn trading_days_between(a: NaiveDate, b: NaiveDate, holidays: &HashSet<NaiveDate>) -> i64 {
    let mut n = 0;
    let mut d = a;
    while d < b {
        d += Duration::days(1);
        if is_trading(d, holidays) {
            n += 1;
        }
    }
    n
}

/// 每晚自己寫公式的那一層（出錯那晚日期不會往前，名單不受影響）；還沒開始用就不列
const THINK: &str = "核心 AI 自己再進化";
/// 照選擇權價格修正的大盤漲跌幅度（沒算出來的那天用風險模型原本的）；還沒開始用就不列
const VOL: &str = "大盤一個月的漲跌幅度";
/// 期交所的行情只留一天，漏掉就補不回來，所以也看有沒有收到
const OPTIONS: &str = "臺指選擇權的行情";
const FUTURES: &str = "個股期貨的行情（當天的隔天早上收）";
/// 估上市權證的價格用的；公開介面也只留一天
const SOLD: &str = "上市權證的成交（當天的隔天早上收）";

fn json_date(dir: &Path, file: &str, key: &str) -> Option<NaiveDate> {
    let text = std::fs::read_to_string(dir.join(file)).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    v.pointer(&format!("/{key}"))?.as_str()?.parse().ok()
}

/// 期交所的行情收到哪一天：選擇權、個股期貨（和大額交易人，看比較舊的那一份）
fn received(dir: &Path) -> Result<[Option<NaiveDate>; 2]> {
    let con = crate::extra::open_read(dir)?;
    let last = |s: &str| anyhow::Ok(crate::extra::span(&con, s)?.map(|x| x.1));
    Ok([crate::marketvol::latest(&con)?, last(crate::extra::FUTURES)?.min(last(crate::extra::LARGE)?)])
}

pub fn health(store: &SqliteStorage, dir: &Path) -> Result<Health> {
    let holidays = holidays(dir);
    let expected = expected_date(Local::now().naive_local(), &holidays);
    let daily = std::fs::read_to_string(dir.join(STATUS_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let [options, futures] = received(dir).unwrap_or_default();
    let items = [
        ("加權指數", crate::last_market_date(store)?),
        (OPTIONS, options),
        (FUTURES, futures),
        ("個股面板", store.latest_panel_date()?),
        (VOL, json_date(dir, crate::marketvol::OUT, "as_of")),
        ("紙上交易與方向機率", json_date(dir, crate::ADVICE_FILE, "as_of")),
        ("個股燈號", json_date(dir, crate::STOCK_TURNING_FILE, "as_of")),
        ("核心 AI 的名單", json_date(dir, crate::stockrank::live::OUT, "as_of")),
        (THINK, json_date(dir, night::OUT, "as_of")),
        ("權證價格", json_date(dir, crate::WARRANTS_FILE, "as_of")),
        (SOLD, json_date(dir, crate::WARRANTS_FILE, "estimate/traded_on")),
        ("實際結果檢討", json_date(dir, crate::LIVE_REVIEW_FILE, "as_of")),
        ("一致性檢查", json_date(dir, CONSISTENCY_FILE, "as_of")),
    ];
    let started = dir.join(crate::stockthink::store::DB_FILE).exists();
    let data: Vec<DataAge> = items
        .into_iter()
        .filter(|(name, date)| (*name != THINK || started) && (![VOL, OPTIONS, FUTURES, SOLD].contains(name) || date.is_some()))
        .map(|(name, date)| {
            let behind = date.map(|d| trading_days_between(d, expected, &holidays));
            DataAge { name: name.to_string(), date, behind, stale: behind.is_none_or(|b| b >= STALE_DAYS) }
        })
        .collect();
    let failed = daily.as_ref().and_then(|d| d.get("failed")).and_then(|f| f.as_array()).is_some_and(|f| !f.is_empty());
    let models = model_status(dir);
    let missed = missed_daily(dir);
    let consistency = std::fs::read_to_string(dir.join(CONSISTENCY_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
    let inconsistent = consistency.as_ref().is_some_and(has_inconsistency);
    let disk = tightest(dir);
    let warning = failed || missed.is_some() || data.iter().any(|d| d.stale) || models.iter().any(|m| m.warning) || inconsistent || disk.as_ref().is_some_and(|d| d.low);
    Ok(Health { expected, models, daily, data, missed, consistency, disk, warning })
}

/// 這個資料夾所在的硬碟（剩下, 全部）幾個位元組
#[cfg(unix)]
fn space(path: &Path) -> Option<(u64, u64)> {
    use std::os::unix::ffi::OsStrExt;
    let c = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut s = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `c` 是 0 結尾的路徑，`s` 夠大；回傳 0（成功）時整個 `s` 都填好了
    let s = unsafe { (libc::statvfs(c.as_ptr(), s.as_mut_ptr()) == 0).then(|| s.assume_init())? };
    let unit = s.f_frsize as u64;
    Some((s.f_bavail as u64 * unit, s.f_blocks as u64 * unit))
}

#[cfg(not(unix))]
fn space(_: &Path) -> Option<(u64, u64)> {
    None
}

/// 最快會滿的那一顆。WSL 的 Linux 硬碟其實是 Windows C 槽裡的一個大檔，寫多少長多大：Linux 裡看到的剩餘空間不算數，
/// C 槽滿了就寫不進去
fn tightest(dir: &Path) -> Option<Disk> {
    let wsl = std::fs::read_to_string("/proc/sys/kernel/osrelease").is_ok_and(|v| v.to_ascii_lowercase().contains("microsoft"));
    let windows = if wsl { space(Path::new("/mnt/c")) } else { None };
    pick([("資料所在的硬碟", space(dir)), ("Windows 的 C 槽", windows)])
}

fn pick(all: [(&'static str, Option<(u64, u64)>); 2]) -> Option<Disk> {
    let gb = |(name, s): (&'static str, Option<(u64, u64)>)| s.map(|(free, total)| Disk { name, free_gb: free >> 30, total_gb: total >> 30, low: free >> 30 < LOW_GB });
    all.into_iter().filter_map(gb).min_by_key(|d| d.free_gb)
}

/// 一致性檢查有「不一致」的項目（同一件事兩個數字，或資料出錯）；「提醒」不算。
fn has_inconsistency(c: &serde_json::Value) -> bool {
    c.pointer("/counts/不一致").and_then(serde_json::Value::as_u64).is_some_and(|n| n > 0)
}

/// 每個模型最近一次的訓練與驗證結果。
fn model_status(dir: &Path) -> Vec<ModelStatus> {
    let Some(h) = std::fs::read_to_string(dir.join(MODEL_HISTORY_FILE)).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
    else {
        return Vec::new();
    };
    status_of(&h, Local::now().date_naive())
}

fn status_of(h: &serde_json::Value, today: NaiveDate) -> Vec<ModelStatus> {
    h.as_object()
        .map(|o| {
            o.iter()
                .map(|(name, runs)| {
                    let runs = runs.as_array().map(Vec::as_slice).unwrap_or_default();
                    let last = runs.last();
                    let ok = |r: &serde_json::Value| r.get("passed").and_then(serde_json::Value::as_bool);
                    let trained = last.and_then(|l| l.get("date")).and_then(|d| d.as_str()).and_then(|d| d.parse().ok());
                    let passed = last.and_then(ok);
                    let days = trained.map(|t: NaiveDate| (today - t).num_days());
                    // 同一天可能重訓好幾次：和最近一次不同結果的那次比
                    let before = runs.iter().rev().find_map(|r| ok(r).filter(|p| Some(*p) != passed));
                    ModelStatus {
                        name: name.clone(),
                        trained,
                        passed,
                        warning: days.is_none_or(|n| n > 45),
                        just_failed: passed == Some(false) && before == Some(true) && days.is_some_and(|n| n <= 7),
                    }
                })
                .collect()
        })
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_model_that_did_not_pass_is_not_a_problem_to_fix() {
        let h = serde_json::json!({
            "舊的": [{"date": "2026-10-01", "passed": true}],
            "掉下來的": [{"date": "2026-12-07", "passed": true}, {"date": "2026-12-24", "passed": false}],
            "從來沒過": [{"date": "2026-12-24", "passed": false}],
            "好的": [{"date": "2026-12-24", "passed": true}],
        });
        let at = |d: &str| {
            let v = status_of(&h, d.parse().unwrap());
            move |n: &str| v.iter().find(|m| m.name == n).map(|m| (m.warning, m.just_failed)).unwrap()
        };
        let now = at("2026-12-25");
        assert_eq!([now("舊的"), now("掉下來的"), now("從來沒過"), now("好的")], [(true, false), (false, true), (false, false), (false, false)]);
        assert_eq!(at("2027-01-05")("掉下來的"), (false, false), "過一週就不再提");
    }

    #[test]
    fn expected_date_before_and_after_daily_run() {
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        let none = HashSet::new();
        // 2026-12-01 是週二
        assert_eq!(expected_date(d("2026-12-01").and_hms_opt(10, 0, 0).unwrap(), &none), d("2026-11-30"));
        assert_eq!(expected_date(d("2026-12-01").and_hms_opt(23, 30, 0).unwrap(), &none), d("2026-12-01"));
        // 週一早上 → 上週五
        assert_eq!(expected_date(d("2026-11-30").and_hms_opt(9, 0, 0).unwrap(), &none), d("2026-11-27"));
        assert_eq!(trading_days_between(d("2026-11-27"), d("2026-12-01"), &none), 2);
    }

    #[test]
    fn missed_run_detects_skipped_and_interrupted_runs() {
        let t = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S").unwrap();
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        let none = HashSet::new();
        // 週二 22:30 有跑：週三早上不用補跑
        assert_eq!(missed_run(t("2026-12-02 08:15:00"), Some(t("2026-12-01 22:30:04")), false, &none), None);
        // 週二 22:30 沒跑（上次是週一）：週三早上補跑週二
        assert_eq!(missed_run(t("2026-12-02 08:15:00"), Some(t("2026-11-30 22:30:04")), false, &none), Some(d("2026-12-01")));
        // 週三 22:00：當天的排程還沒到，看週二
        assert_eq!(missed_run(t("2026-12-02 22:00:00"), Some(t("2026-12-01 22:30:04")), false, &none), None);
        // 週三 23:15：當天 22:30 沒開始 → 補跑週三
        assert_eq!(missed_run(t("2026-12-02 23:15:00"), Some(t("2026-12-01 22:30:04")), false, &none), Some(d("2026-12-02")));
        // 週六早上：週五 22:30 沒跑 → 補跑週五；週一早上：週五有跑 → 不用
        assert_eq!(missed_run(t("2026-12-05 09:00:00"), Some(t("2026-12-03 22:30:00")), false, &none), Some(d("2026-12-04")));
        assert_eq!(missed_run(t("2026-12-07 09:00:00"), Some(t("2026-12-04 22:30:00")), false, &none), None);
        // 中途中斷（狀態仍是進行中、但鎖沒人占用）：補跑；從來沒跑過：補跑
        assert_eq!(missed_run(t("2026-12-02 08:15:00"), Some(t("2026-12-01 22:30:04")), true, &none), Some(d("2026-12-01")));
        assert_eq!(missed_run(t("2026-12-02 08:15:00"), None, false, &none), Some(d("2026-12-01")));
    }

    #[test]
    fn the_disk_that_fills_up_first_is_shown() {
        let gb = |free: u64, total: u64| Some((free << 30, total << 30));
        let d = pick([("甲", gb(500, 1000)), ("乙", gb(40, 900))]).unwrap();
        assert_eq!((d.name, d.free_gb, d.total_gb, d.low), ("乙", 40, 900, false));
        assert!(pick([("甲", gb(14, 1000)), ("乙", None)]).unwrap().low && !pick([("甲", gb(15, 1000)), ("乙", None)]).unwrap().low);
        assert_eq!(pick([("甲", None), ("乙", None)]), None, "量不到就不說");
        #[cfg(unix)]
        {
            let (free, total) = space(Path::new("/")).unwrap();
            assert!(free <= total && total > 0 && space(Path::new("/沒有這個地方")).is_none());
        }
    }

    #[test]
    fn only_inconsistent_checks_raise_a_warning() {
        let v = |s: &str| serde_json::from_str::<serde_json::Value>(s).unwrap();
        assert!(has_inconsistency(&v(r#"{"counts": {"一致": 5, "提醒": 1, "不一致": 3}}"#)));
        assert!(!has_inconsistency(&v(r#"{"counts": {"一致": 8, "提醒": 1, "不一致": 0}}"#)));
        assert!(!has_inconsistency(&v(r#"{"checks": []}"#)));
    }

    #[test]
    fn holidays_are_not_trading_days() {
        let t = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M:%S").unwrap();
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        // 2026-12-25（週五）休市：週一早上預期的最新交易日是 12/24；12/24 晚上有跑就不必補跑
        let h: HashSet<NaiveDate> = [d("2026-12-25")].into_iter().collect();
        assert_eq!(expected_date(t("2026-12-28 09:00:00"), &h), d("2026-12-24"));
        assert_eq!(missed_run(t("2026-12-26 09:00:00"), Some(t("2026-12-24 22:30:00")), false, &h), None);
        assert_eq!(missed_run(t("2026-12-26 09:00:00"), Some(t("2026-12-24 22:30:00")), false, &HashSet::new()), Some(d("2026-12-25")));
        // 12/24 到 12/28：中間只有 12/28 是交易日
        assert_eq!(trading_days_between(d("2026-12-24"), d("2026-12-28"), &h), 1);
        assert_eq!(opening(d("2026-12-24"), &h), t("2026-12-28 09:00:00"));
        assert_eq!(opening(d("2026-12-24"), &HashSet::new()), t("2026-12-25 09:00:00"), "不知道放假時當作有開盤");
        // 不開盤的日子：到下一個開盤日的 0 點
        assert_eq!(closed(t("2026-12-24 23:59:00"), &h), None);
        assert_eq!(closed(t("2026-12-25 00:00:00"), &h), Some(t("2026-12-28 00:00:00")));
        assert_eq!(closed(t("2026-12-27 23:00:00"), &h), Some(t("2026-12-28 00:00:00")));
        assert_eq!(closed(t("2026-12-28 00:00:00"), &h), None);
    }
}

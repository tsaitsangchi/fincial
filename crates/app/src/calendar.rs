//! 台股休市日（`ml/market_calendar.py` 的 Rust 版，2026-12-17）：證交所公布的開休市日期（今年與明年）＋
//! 過去實際沒有交易的平日（含颱風假等臨時休市）。寫資料庫旁的 `market_holidays.json`，每日更新的健康檢查、漏跑補跑、
//! 紙上交易的換股日與持有天數使用；沒有這個檔案時，各處退回「平日都是交易日」。
//!
//! - 證交所（免費、不用帳號）：名稱含「開始交易」「最後交易」的是照常交易的日子；其餘的平日
//!   （放假、市場無交易僅辦理結算交割）都算休市。還沒公布的年份會回傳別年的表，不採用；連不上時沿用上次的資料。
//! - 過去：加權指數日 K 從 2015-01-01 起的最早一天到最新一天之間，沒有資料的平日（颱風假事先不知道，只能事後補）。
//! - 寫出來的檔和 Python 版一個位元組都一樣：欄位順序、縮排一格、中文不跳脫。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, Days, NaiveDate, Weekday};
use serde::Serialize;
use serde_json::Value;

/// 資料庫旁的檔名
pub const FILE: &str = "market_holidays.json";

/// 過去沒有交易的平日從這天算起
pub fn past_from() -> NaiveDate {
    NaiveDate::from_ymd_opt(2015, 1, 1).expect("固定日期")
}

/// 寫出來的檔（欄位順序和 Python 版相同）
#[derive(Debug, Serialize)]
pub struct Holidays {
    pub updated: String,
    pub data_through: String,
    /// 休市的平日（過去沒有交易的＋之後證交所公布的），由小到大
    pub holidays: Vec<String>,
    /// 證交所公布的休市平日（日期 → 名稱）
    pub scheduled: BTreeMap<String, String>,
}

/// 算好的結果和要印的字
#[derive(Debug)]
pub struct Built {
    pub holidays: Holidays,
    /// 每一年抓到的情形（一年一行）
    pub lines: Vec<String>,
    /// 過去沒有交易的平日幾天
    pub past: usize,
    /// 最新資料以後的休市平日幾天
    pub future: usize,
    /// 接下來的休市日（最多 8 個，「日期 名稱」）
    pub upcoming: Vec<String>,
}

/// 證交所一年的表 → 休市的平日（日期 → 名稱）
pub fn parse_schedule(v: &Value, year: i32) -> Result<BTreeMap<String, String>, String> {
    let stat = match v.get("stat") {
        Some(Value::String(s)) => s.clone(),
        Some(x) => x.to_string(),
        None => "None".into(),
    };
    if stat != "ok" {
        return Err(format!("{year} 年休市日讀取失敗：{stat}"));
    }
    let mut out = BTreeMap::new();
    for row in v.get("data").and_then(Value::as_array).map_or(&[][..], Vec::as_slice) {
        let (Some(day), Some(name)) = (row.get(0).and_then(Value::as_str), row.get(1).and_then(Value::as_str)) else {
            return Err(format!("{year} 年休市日的格式看不懂：{row}"));
        };
        let d = NaiveDate::parse_from_str(day, "%Y-%m-%d").map_err(|e| format!("{year} 年休市日的日期看不懂：{day}（{e}）"))?;
        if matches!(d.weekday(), Weekday::Sat | Weekday::Sun) || name.contains("開始交易") || name.contains("最後交易") {
            continue;
        }
        out.insert(day.to_string(), name.to_string());
    }
    Ok(out)
}

/// 上次寫的檔裡證交所公布的休市日（沒有檔案時是空的）
pub fn read_prev_scheduled(path: &Path) -> Result<BTreeMap<String, String>> {
    if !path.exists() {
        return Ok(BTreeMap::new());
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("讀不了 {}", path.display()))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{} 不是 JSON", path.display()))?;
    Ok(v.get("scheduled")
        .and_then(Value::as_object)
        .map(|m| m.iter().filter_map(|(k, x)| x.as_str().map(|s| (k.clone(), s.to_string()))).collect())
        .unwrap_or_default())
}

/// 合併：fetched 是今年、明年各自抓到的結果；traded 是加權指數有日 K 的日子（YYYY-MM-DD，2015-01-01 起）
pub fn build(
    mut scheduled: BTreeMap<String, String>,
    fetched: &[(i32, Result<BTreeMap<String, String>, String>)],
    traded: &BTreeSet<String>,
    today: NaiveDate,
) -> Result<Built> {
    let mut lines = Vec::new();
    for (year, got) in fetched {
        match got {
            Err(e) => lines.push(format!("{year} 年：{e}（沿用上次的資料）")),
            // 還沒公布的年份會回傳別年的表，不採用
            Ok(got) if got.keys().next().is_some_and(|d| d.starts_with(&year.to_string())) => {
                let y = year.to_string();
                scheduled.retain(|k, _| !k.starts_with(&y));
                scheduled.extend(got.iter().map(|(k, v)| (k.clone(), v.clone())));
                lines.push(format!("{year} 年：{} 個休市的平日", got.len()));
            }
            Ok(_) => lines.push(format!("{year} 年：證交所還沒公布")),
        }
    }
    let (Some(first), Some(last)) = (traded.first(), traded.last()) else {
        bail!("加權指數在 {} 以後沒有日 K", past_from());
    };
    let parse = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").with_context(|| format!("日期看不懂：{s}"));
    let (mut d, end) = (parse(first)?, parse(last)?);
    let mut past = BTreeSet::new();
    while d <= end {
        let s = d.to_string();
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) && !traded.contains(&s) {
            past.insert(s);
        }
        d = d.checked_add_days(Days::new(1)).context("日期超出範圍")?;
    }
    let future: Vec<&String> = scheduled.keys().filter(|k| k.as_str() > last.as_str()).collect();
    let n_past = past.len();
    let mut days = past;
    days.extend(future.iter().map(|k| (*k).clone()));
    let upcoming = days.iter().filter(|d| d.as_str() > last.as_str()).take(8).map(|d| format!("{d} {}", scheduled.get(d).map_or("", String::as_str))).collect();
    let n_future = days.iter().filter(|d| d.as_str() > last.as_str()).count();
    Ok(Built {
        holidays: Holidays { updated: today.to_string(), data_through: last.clone(), holidays: days.into_iter().collect(), scheduled },
        lines,
        past: n_past,
        future: n_future,
        upcoming,
    })
}

/// 和 Python 的 json.dumps(ensure_ascii=False, indent=1) 一樣的寫法（最後沒有換行）
pub fn to_json(h: &Holidays) -> String {
    let mut buf = Vec::new();
    let mut ser = serde_json::Serializer::with_formatter(&mut buf, serde_json::ser::PrettyFormatter::with_indent(b" "));
    h.serialize(&mut ser).expect("休市日寫成 JSON");
    String::from_utf8(buf).expect("JSON 是 UTF-8")
}

/// 先寫暫存檔再改名：寫到一半斷掉也不會留下壞掉的檔
pub fn write(path: &Path, h: &Holidays) -> Result<()> {
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, to_json(h)).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("改不了名 {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap()
    }

    #[test]
    fn schedule_keeps_closed_weekdays_only() {
        let v = serde_json::json!({"stat": "ok", "data": [
            ["2027-01-01", "開國紀念日", ""], ["2027-01-02", "週六補假", ""], ["2027-01-04", "國曆新年開始交易日", ""],
            ["2027-02-03", "市場無交易，僅辦理結算交割作業", ""], ["2027-02-04", "春節最後交易日", ""],
        ]});
        let got = parse_schedule(&v, 2027).unwrap();
        assert_eq!(got.keys().collect::<Vec<_>>(), vec!["2027-01-01", "2027-02-03"]);
        assert_eq!(parse_schedule(&serde_json::json!({"stat": "很抱歉"}), 2027).unwrap_err(), "2027 年休市日讀取失敗：很抱歉");
        assert!(parse_schedule(&serde_json::json!({"stat": "ok", "data": [["2027-13-01", "x"]]}), 2027).is_err());
    }

    #[test]
    fn build_merges_years_past_gaps_and_writes_like_python() {
        let prev: BTreeMap<String, String> =
            [("2026-01-01", "舊的"), ("2027-01-01", "上次的")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        let y26: BTreeMap<String, String> = [("2026-12-25", "行憲紀念日")].into_iter().map(|(a, b)| (a.to_string(), b.to_string())).collect();
        // 2027 年還沒公布：回傳 2026 年的表，不採用（保留上次的 2027-01-01）
        let fetched = vec![(2026, Ok(y26.clone())), (2027, Ok(y26))];
        // 12-14（一）～12-18（五）有交易，12-16 沒有（颱風假）
        let traded: BTreeSet<String> = ["2026-12-14", "2026-12-15", "2026-12-17", "2026-12-18"].iter().map(|s| s.to_string()).collect();
        let b = build(prev, &fetched, &traded, d("2026-12-19")).unwrap();
        assert_eq!(b.lines, vec!["2026 年：1 個休市的平日", "2027 年：證交所還沒公布"]);
        assert_eq!(b.holidays.holidays, vec!["2026-12-16", "2026-12-25", "2027-01-01"]);
        assert_eq!(b.holidays.scheduled.keys().collect::<Vec<_>>(), vec!["2026-12-25", "2027-01-01"], "2026 年換成新抓的");
        assert_eq!((b.past, b.future), (1, 2));
        assert_eq!(b.upcoming, vec!["2026-12-25 行憲紀念日", "2027-01-01 上次的"]);
        assert_eq!(
            to_json(&b.holidays),
            "{\n \"updated\": \"2026-12-19\",\n \"data_through\": \"2026-12-18\",\n \"holidays\": [\n  \"2026-12-16\",\n  \"2026-12-25\",\n  \"2027-01-01\"\n ],\n \"scheduled\": {\n  \"2026-12-25\": \"行憲紀念日\",\n  \"2027-01-01\": \"上次的\"\n }\n}"
        );
        // 連不上：沿用上次的
        let b = build(BTreeMap::new(), &[(2026, Err("連不上".into()))], &traded, d("2026-12-19")).unwrap();
        assert_eq!(b.lines, vec!["2026 年：連不上（沿用上次的資料）"]);
        assert!(build(BTreeMap::new(), &[], &BTreeSet::new(), d("2026-12-19")).is_err());
    }
}

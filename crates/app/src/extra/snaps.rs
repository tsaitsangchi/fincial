//! 只公布最新一天的官方表（董監持股、內部人轉讓、可借券賣出股數、設質、選擇權 Delta……）：每晚收一份，存在 extra.db。
//!
//! 官方不給歷史，所以從 2026-12-24 起自己累積。記的是「哪一天看到的」，以後要拿來考預測時照這個日期切，不會偷看未來。
//! 沒過考試以前不拿來預測。

use std::collections::BTreeMap;

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use fincial_core::csv;
use rusqlite::{Connection, OptionalExtension, params};

use super::{date, day};

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS snaps (             -- 只公布最新一天的官方表：哪天看到的、壓縮過的原文（內容沒變不重存）
    name TEXT NOT NULL, day INTEGER NOT NULL, hash INTEGER NOT NULL, size INTEGER NOT NULL, body BLOB NOT NULL,
    PRIMARY KEY (name, day)
) WITHOUT ROWID;
";

/// FNV-1a
fn hash(b: &[u8]) -> i64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, x| (h ^ u64::from(*x)).wrapping_mul(0x100_0000_01b3)).cast_signed()
}

/// 存一份；和上一份一模一樣的、那天一筆都沒有的不存（回傳 false）。內容要是 JSON 表
pub fn save(con: &Connection, name: &str, on: NaiveDate, body: &[u8]) -> Result<bool> {
    let v: serde_json::Value = serde_json::from_slice(body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body)).context("看不懂回來的內容")?;
    if v.as_array().context("不是一張表")?.is_empty() {
        return Ok(false);
    }
    put(con, name, on, body)
}

/// 同上，內容是 CSV（集保結算所）：第一列是欄位名稱，要有代號
pub fn save_csv(con: &Connection, name: &str, on: NaiveDate, body: &[u8]) -> Result<bool> {
    let t = csv::rows(std::str::from_utf8(body).context("看不懂回來的內容")?);
    let head = t.first().context("是空的")?;
    let code = head.iter().position(|h| h.contains("代號")).context("不是一張表")?;
    ensure!(t.iter().all(|r| r.len() == head.len()), "有幾列的欄位數不對");
    if t[1..].iter().all(|r| r[code].trim().parse::<u32>().is_err()) {
        return Ok(false);
    }
    put(con, name, on, body)
}

fn put(con: &Connection, name: &str, on: NaiveDate, body: &[u8]) -> Result<bool> {
    let h = hash(body);
    let last: Option<i64> = con.query_row("SELECT hash FROM snaps WHERE name = ?1 AND day <= ?2 ORDER BY day DESC LIMIT 1", params![name, day(on)], |r| r.get(0)).optional()?;
    if last == Some(h) {
        return Ok(false);
    }
    let z = miniz_oxide::deflate::compress_to_vec(body, 6);
    con.execute("INSERT OR REPLACE INTO snaps VALUES (?1,?2,?3,?4,?5)", params![name, day(on), h, body.len() as i64, z])?;
    Ok(true)
}

/// `on` 那天（含）以前看到的最新一份：（哪天看到的, 內容）
pub fn as_of(con: &Connection, name: &str, on: NaiveDate) -> Result<Option<(NaiveDate, Vec<u8>)>> {
    let got: Option<(i64, Vec<u8>)> =
        con.query_row("SELECT day, body FROM snaps WHERE name = ?1 AND day <= ?2 ORDER BY day DESC LIMIT 1", params![name, day(on)], |r| Ok((r.get(0)?, r.get(1)?))).optional()?;
    got.map(|(d, z)| Ok((date(d), miniz_oxide::inflate::decompress_to_vec(&z).map_err(|e| anyhow::anyhow!("解不開：{e:?}"))?))).transpose()
}

/// 最近一份是哪天看到的
pub fn last_seen(con: &Connection, name: &str) -> Result<Option<NaiveDate>> {
    Ok(con.query_row("SELECT MAX(day) FROM snaps WHERE name = ?1", [name], |r| r.get::<_, Option<i64>>(0))?.map(date))
}

/// 這段日子看到的每一份，由早到晚讀成一列一列；同一天的行情收過兩次（更正），只用後來的。`date`：一列是哪一天的
pub fn days<T>(con: &Connection, name: &str, from: NaiveDate, to: NaiveDate, read: impl Fn(&[u8]) -> Vec<T>, date: impl Fn(&T) -> NaiveDate) -> Result<Vec<T>> {
    let mut q = con.prepare("SELECT body FROM snaps WHERE name = ?1 AND day BETWEEN ?2 AND ?3 ORDER BY day")?;
    let bodies: Vec<Vec<u8>> = q.query_map(params![name, day(from), day(to)], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    let mut all: BTreeMap<NaiveDate, Vec<T>> = BTreeMap::new();
    for z in bodies {
        let body = miniz_oxide::inflate::decompress_to_vec(&z).map_err(|e| anyhow::anyhow!("解不開：{e:?}"))?;
        let mut one: BTreeMap<NaiveDate, Vec<T>> = BTreeMap::new();
        for x in read(&body) {
            one.entry(date(&x)).or_default().push(x);
        }
        all.extend(one);
    }
    Ok(all.into_values().flatten().collect())
}

/// 每一種：第一天、最後一天、幾份、壓縮後多大
pub fn list(con: &Connection) -> Result<Vec<(String, NaiveDate, NaiveDate, i64, i64)>> {
    let mut q = con.prepare("SELECT name, min(day), max(day), count(*), sum(length(body)) FROM snaps GROUP BY name ORDER BY name")?;
    let v = q.query_map([], |r| Ok((r.get(0)?, date(r.get(1)?), date(r.get(2)?), r.get(3)?, r.get(4)?)))?.collect::<rusqlite::Result<_>>()?;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_table_is_kept_once_and_read_as_of_a_day() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(SCHEMA).unwrap();
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        let (a, b) = (r#"[{"股":"1101","持股":"1"}]"#.as_bytes(), r#"[{"股":"1101","持股":"2"}]"#.as_bytes());
        assert!(save(&con, "董監持股", d("2026-12-24"), a).unwrap());
        assert!(!save(&con, "董監持股", d("2026-12-25"), a).unwrap(), "沒變不重存");
        assert!(save(&con, "董監持股", d("2026-12-28"), b).unwrap());
        assert!(as_of(&con, "董監持股", d("2026-12-23")).unwrap().is_none(), "那天還沒看到");
        assert_eq!(as_of(&con, "董監持股", d("2026-12-27")).unwrap().unwrap(), (d("2026-12-24"), a.to_vec()));
        assert_eq!(as_of(&con, "董監持股", d("2027-01-05")).unwrap().unwrap().1, b);
        assert!(save(&con, "x", d("2026-12-24"), b"{}").is_err() && save(&con, "x", d("2026-12-24"), b"<html>").is_err());
        assert!(!save(&con, "x", d("2026-12-24"), b"[]").unwrap(), "那天一筆都沒有");
        assert_eq!(list(&con).unwrap()[0].3, 2);
        assert_eq!((last_seen(&con, "董監持股").unwrap(), last_seen(&con, "沒有這種").unwrap()), (Some(d("2026-12-28")), None));
        // 集保的是 CSV
        let t = "\u{feff}資料日期,股票代號,股票名稱,本週餘額\r\n1151218,2330,台積電,160041245\r\n";
        assert!(save_csv(&con, "設質", d("2026-12-24"), t.as_bytes()).unwrap() && !save_csv(&con, "設質", d("2026-12-25"), t.as_bytes()).unwrap());
        assert_eq!(as_of(&con, "設質", d("2026-12-28")).unwrap().unwrap(), (d("2026-12-24"), t.as_bytes().to_vec()));
        assert!(!save_csv(&con, "收購", d("2026-12-24"), "資料日期,證券代號,收購價格\n20261225,因目前無相關資訊故無資料,\n".as_bytes()).unwrap(), "那天一筆都沒有");
        for bad in ["", "<html><title>404</title></html>", "資料日期,股票代號\n1151218\n"] {
            assert!(save_csv(&con, "y", d("2026-12-24"), bad.as_bytes()).is_err(), "{bad}");
        }
        // 同一天的行情收過兩次：用後來的；範圍外的不算
        for (on, body) in [("2026-12-24", r#"["24甲","24乙"]"#), ("2026-12-25", r#"["24丙"]"#), ("2026-12-28", r#"["28丁"]"#), ("2026-12-29", r#"["29戊"]"#)] {
            assert!(save(&con, "行情", d(on), body.as_bytes()).unwrap());
        }
        let read = |b: &[u8]| serde_json::from_slice::<Vec<String>>(b).unwrap();
        assert_eq!(days(&con, "行情", d("2026-12-24"), d("2026-12-28"), read, |s| d(&format!("2026-12-{}", &s[..2]))).unwrap(), ["24丙", "28丁"]);
    }
}

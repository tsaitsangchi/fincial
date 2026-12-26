//! 盤中每 5 分鐘：大盤、各產業指數，和全市場的委託、成交（證交所官方，2005 年起，免費）。
//!
//! 收盤價只有一天一個數字；盤中的走法知道「今天其實晃了多少」「委買和委賣差多少」。原始檔一天約 1.3 MB
//! （每 5 秒一列），只留每 5 分鐘的（一天約 9 KB）。沒過考試以前不拿來預測。

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::{Connection, OptionalExtension, params};
use serde_json::Value;

/// 09:00、09:05 … 13:30：55 個；最後一個是收盤
pub const MARKS: usize = 55;
/// 大盤的名稱
pub const TAIEX: &str = "TAIEX";
/// 委託和成交的欄位（從開盤前累積到那個時候；成交金額是百萬元）
pub const ORDERS: [&str; 7] = ["累積委託買進筆數", "累積委託買進數量", "累積委託賣出筆數", "累積委託賣出數量", "累積成交筆數", "累積成交數量", "累積成交金額"];

pub const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS intraday (          -- 盤中每 5 分鐘（55 個 f32）：TAIEX、各產業指數、全市場的委託和成交
    name TEXT NOT NULL, day INTEGER NOT NULL, v BLOB NOT NULL,
    PRIMARY KEY (name, day)
) WITHOUT ROWID;
";

/// 一天的一張表：（欄位, 每 5 分鐘的數字）
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub date: NaiveDate,
    pub columns: Vec<(String, Vec<f32>)>,
}

/// 產業名稱改過幾次（2007、2011、2023 年），換成現在的；用不到的是 None
fn name(raw: &str) -> Option<String> {
    let n = raw.trim();
    let n = n.strip_suffix("指數").unwrap_or(n);
    Some(
        match n {
            "" | "綜合平均" | "工業平均" => return None,
            "加權股價" | "發行量加權股價" => TAIEX,
            "未含金融保險股" => "未含金融",
            "未含電子股" => "未含電子",
            "未含金融電子股" => "未含金融電子",
            "化學工業類" => "化學生技醫療類",
            "營造建材類" => "建材營造類",
            "運輸類" => "航運類",
            "觀光類" => "觀光餐旅類",
            "百貨貿易類" => "貿易百貨類",
            "其它類" => "其他類",
            n => n,
        }
        .to_string(),
    )
}

/// 「09:00」「09:00:05」→ 開盤後幾秒
fn seconds(t: &str) -> Option<i64> {
    let mut p = t.trim().split(':').map(|x| x.parse::<i64>());
    let (h, m) = (p.next()?.ok()?, p.next()?.ok()?);
    let s = p.next().and_then(Result::ok).unwrap_or(0);
    Some((h - 9) * 3600 + m * 60 + s)
}

/// 證交所回的 JSON；休市日是 `Ok(None)`
pub fn parse(v: &Value) -> Result<Option<Table>, String> {
    let stat = v["stat"].as_str().ok_or("網站回的不是資料（可能是錯誤頁）")?;
    if stat != "OK" {
        return Ok(None);
    }
    let date = v["date"].as_str().and_then(|d| NaiveDate::parse_from_str(d, "%Y%m%d").ok()).ok_or("沒有日期")?;
    let (fields, data) = (v["fields"].as_array().ok_or("沒有欄位")?, v["data"].as_array().ok_or("沒有內容")?);
    let rows: Vec<(i64, &Vec<Value>)> = data.iter().filter_map(|r| r.as_array()).filter_map(|r| Some((seconds(r.first()?.as_str()?)?, r))).collect();
    if rows.len() < 200 || rows.windows(2).any(|w| w[0].0 > w[1].0) {
        return Err(format!("只有 {} 列，或時間沒有照順序", rows.len()));
    }
    // 每個時間點用那時候以前的最後一列；最後一個點是收盤
    let at: Vec<usize> = (0..MARKS).map(|k| if k + 1 == MARKS { rows.len() - 1 } else { rows.partition_point(|r| r.0 <= 300 * k as i64).saturating_sub(1) }).collect();
    let mut columns = Vec::new();
    for (c, f) in fields.iter().enumerate().skip(1) {
        let Some(n) = f.as_str().and_then(name) else { continue };
        let v: Vec<f32> = at.iter().map(|&i| rows[i].1.get(c).and_then(Value::as_str).and_then(|s| s.replace(',', "").parse().ok()).unwrap_or(f32::NAN)).collect();
        if v.iter().any(|v| v.is_finite()) {
            columns.push((n, v));
        }
    }
    if columns.len() < 5 { Err("欄位太少".into()) } else { Ok(Some(Table { date, columns })) }
}

pub fn save(con: &mut Connection, t: &Table) -> Result<()> {
    let tx = con.transaction()?;
    for (n, v) in &t.columns {
        let b: Vec<u8> = v.iter().flat_map(|v| v.to_le_bytes()).collect();
        tx.execute("INSERT OR REPLACE INTO intraday VALUES (?1, ?2, ?3)", params![n, super::day(t.date), b])?;
    }
    Ok(tx.commit()?)
}

/// 這一天的指數（`orders`＝委託和成交）有沒有
pub fn has(con: &Connection, d: NaiveDate, orders: bool) -> Result<bool> {
    let n = if orders { ORDERS[0] } else { TAIEX };
    Ok(con.query_row("SELECT 1 FROM intraday WHERE name = ?1 AND day = ?2", params![n, super::day(d)], |_| Ok(())).optional()?.is_some())
}

/// 一個欄位的全部日子，照日期排
pub fn load(con: &Connection, name: &str) -> Result<Vec<(NaiveDate, Vec<f32>)>> {
    let mut q = con.prepare_cached("SELECT day, v FROM intraday WHERE name = ?1 ORDER BY day")?;
    let rows = q.query_map([name], |r| {
        let b: Vec<u8> = r.get(1)?;
        Ok((super::date(r.get(0)?), b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn table(step: i64) -> Value {
        // 每 step 秒一列；指數 = 1,000 ＋ 開盤後幾秒
        let rows: Vec<Value> = (0..=16_200 / step)
            .map(|k| {
                let s = k * step;
                json!([format!("{:02}:{:02}:{:02}", 9 + s / 3600, s / 60 % 60, s % 60), format!("{},{:03}.50", 1 + s / 1000, s % 1000), "7", "1", "2", "3", "4", "--"])
            })
            .collect();
        json!({ "stat": "OK", "date": "20261223", "fields": ["時間", "發行量加權股價指數", "運輸類指數", "綜合平均", "未含電子股指數", "半導體類指數", "電子類", "水泥類指數"], "data": rows })
    }

    #[test]
    fn keeps_the_last_value_before_every_mark() {
        for step in [5, 10, 15, 60] {
            let t = parse(&table(step)).unwrap().unwrap();
            assert_eq!(t.date.to_string(), "2026-12-23");
            let v = &t.columns[0];
            assert_eq!((v.0.as_str(), v.1.len()), (TAIEX, MARKS));
            assert!((0..MARKS).all(|k| v.1[k] == (1000 + 300 * k) as f32 + 0.5), "{step}");
        }
        let t = parse(&table(5)).unwrap().unwrap();
        let names: Vec<&str> = t.columns.iter().map(|c| c.0.as_str()).collect();
        assert_eq!(names, [TAIEX, "航運類", "未含電子", "半導體類", "電子類"], "舊名稱換成現在的，沒有數字的不收");
    }

    #[test]
    fn holidays_and_error_pages() {
        assert_eq!(parse(&json!({ "stat": "很抱歉，沒有符合條件的資料!" })), Ok(None));
        assert!(parse(&json!({ "error": 1 })).is_err());
        assert!(parse(&json!({ "stat": "OK", "date": "20261223", "fields": ["時間"], "data": [] })).is_err());
    }

    #[test]
    fn comes_back_the_same() {
        let mut con = Connection::open_in_memory().unwrap();
        con.execute_batch(SCHEMA).unwrap();
        let t = parse(&table(5)).unwrap().unwrap();
        save(&mut con, &t).unwrap();
        save(&mut con, &t).unwrap();
        assert_eq!(load(&con, TAIEX).unwrap(), [(t.date, t.columns[0].1.clone())]);
        assert!(has(&con, t.date, false).unwrap() && !has(&con, t.date, true).unwrap());
    }
}

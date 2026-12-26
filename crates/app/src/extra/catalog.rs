//! 官方開放資料的目錄：每週看一次，證交所、櫃買中心、期交所和 FinMind 有沒有開放新的資料
//! （2026-12-26 使用者：「持續找全球網站資料來優化核心ＡＩ與預測股票」）。
//!
//! 官方給程式用的表多半只有最新一天，晚一天開始收就少一天的歷史。所以新的表只要是「一檔股票一列」，當天就開始每晚收一份
//! （[`super::snaps`]），累積夠了再照固定考法考；沒過考試以前不拿來預測。第一次看的時候目錄裡已經有的都當作看過
//! （2026-12-24 人工挑過一遍，docs/DATA_CANDIDATES.md）。FinMind 的有歷史，只記下來，要用時再抓。

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use super::{date, day, mark, parse, span};

pub(super) const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS catalog (           -- 官方目錄裡有過哪些資料：哪天第一次看到（第一次看目錄時就有的是 0）、要不要每晚收
    site TEXT NOT NULL, url TEXT NOT NULL, name TEXT NOT NULL, first INTEGER NOT NULL, kept INTEGER NOT NULL,
    PRIMARY KEY (site, url)
) WITHOUT ROWID;
";

/// 看過目錄的日子記在 [`super::Extra::done`] 的名稱
pub const SOURCE: &str = "官方資料的目錄";
/// 幾天看一次；新的表剛開始可能是空的，幾天內再看看
const EVERY: i64 = 7;
const WAIT: i64 = 28;
/// 自己加的最多幾張、一張最大多少位元組、至少要有幾檔股票
const MOST: usize = 10;
pub const BIGGEST: usize = 8_000_000;
const STOCKS: usize = 20;

/// 目錄裡的一種資料
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Item {
    pub site: String,
    /// 網址；FinMind 的是資料名稱
    pub url: String,
    pub name: String,
}

/// 公開介面的說明檔（OpenAPI）→ 每一張表。`base`：表的網址開頭
pub fn tables(site: &str, base: &str, body: &[u8]) -> Result<Vec<Item>> {
    let v: Value = serde_json::from_slice(body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body)).context("看不懂目錄")?;
    let list: Vec<Item> = v["paths"]
        .as_object()
        .context("目錄裡沒有表")?
        .iter()
        // 要另外給條件的（網址裡有大括號）、沒有名字的不算
        .filter(|(p, _)| !p.contains('{'))
        .filter_map(|(p, x)| Some(Item { site: site.into(), url: format!("{base}{p}"), name: x["get"]["summary"].as_str()?.trim().to_string() }))
        .collect();
    ensure!(!list.is_empty(), "目錄是空的");
    Ok(list)
}

/// FinMind 的說明檔 → 每一種資料的名稱
pub fn datasets(site: &str, body: &[u8]) -> Result<Vec<Item>> {
    let v: Value = serde_json::from_slice(body).context("看不懂目錄")?;
    let schemas = v["components"]["schemas"].as_object().context("目錄裡沒有資料種類")?;
    let mut names: Vec<&str> = schemas.values().filter_map(|s| s["enum"].as_array()).flatten().filter_map(Value::as_str).filter(|n| n.len() > 4).collect();
    names.sort_unstable();
    names.dedup();
    ensure!(names.contains(&"TaiwanStockPrice"), "目錄裡沒有 TaiwanStockPrice，格式可能改了");
    Ok(names.into_iter().map(|n| Item { site: site.into(), url: n.into(), name: n.into() }).collect())
}

/// 該不該看了
pub fn due(con: &Connection, today: NaiveDate) -> Result<bool> {
    Ok(span(con, SOURCE)?.is_none_or(|(_, last)| (today - last).num_days() >= EVERY))
}

pub fn looked(con: &Connection, today: NaiveDate, at: &str) -> Result<()> {
    mark(con, SOURCE, today, today, at, "")
}

/// 記下這個網站的目錄，回傳新的；第一次看這個網站，全部當作看過
pub fn news(con: &mut Connection, items: &[Item], today: NaiveDate) -> Result<Vec<Item>> {
    let tx = con.transaction()?;
    let mut new = Vec::new();
    if let Some(first) = items.first() {
        let known: bool = tx.query_row("SELECT EXISTS (SELECT 1 FROM catalog WHERE site = ?1)", [&first.site], |r| r.get(0))?;
        let mut q = tx.prepare("INSERT OR IGNORE INTO catalog VALUES (?1, ?2, ?3, ?4, 0)")?;
        for i in items {
            if q.execute(params![i.site, i.url, i.name, if known { day(today) } else { 0 }])? == 1 && known {
                new.push(i.clone());
            }
        }
    }
    tx.commit()?;
    Ok(new)
}

fn read(con: &Connection, sql: &str, from: i64) -> Result<Vec<Item>> {
    let mut q = con.prepare(sql)?;
    Ok(q.query_map([from], |r| Ok(Item { site: r.get(0)?, url: r.get(1)?, name: r.get(2)? }))?.collect::<rusqlite::Result<_>>()?)
}

/// 最近才出現、還沒決定要不要每晚收的表（FinMind 的有歷史，不用每晚收）
pub fn undecided(con: &Connection, today: NaiveDate) -> Result<Vec<Item>> {
    let left = MOST.saturating_sub(kept(con)?.len());
    let mut v = read(con, "SELECT site, url, name FROM catalog WHERE kept = 0 AND first >= ?1 AND url LIKE 'https://%' ORDER BY first DESC, url", (day(today) - WAIT).max(1))?;
    v.truncate(left);
    Ok(v)
}

/// 每晚要收的新表
pub fn kept(con: &Connection) -> Result<Vec<Item>> {
    read(con, "SELECT site, url, name FROM catalog WHERE kept = 1 AND first >= ?1 ORDER BY site, url", 0)
}

pub fn keep(con: &Connection, i: &Item) -> Result<()> {
    con.execute("UPDATE catalog SET kept = 1 WHERE site = ?1 AND url = ?2", params![i.site, i.url])?;
    Ok(())
}

/// 一檔股票一列的表？至少 20 檔有四碼的股票代號，而且不會太大
pub fn per_stock(body: &[u8]) -> bool {
    if body.len() > BIGGEST {
        return false;
    }
    let Ok(Value::Array(rows)) = serde_json::from_slice::<Value>(body.strip_prefix(b"\xef\xbb\xbf").unwrap_or(body)) else { return false };
    let Some(Value::Object(first)) = rows.first() else { return false };
    let code = |k: &str| k.contains("代號") || k.to_ascii_lowercase().ends_with("code");
    first.keys().filter(|k| code(k)).any(|k| {
        let ids: std::collections::BTreeSet<&str> = rows.iter().filter_map(|r| r[k].as_str()).map(str::trim).filter(|s| parse::stock_id(s).is_some()).collect();
        ids.len() >= STOCKS
    })
}

/// 讀書頁：上次哪天看的、目錄裡有幾種、這半年新出現的（要不要每晚收）
pub fn page(con: &Connection, today: NaiveDate) -> Result<Value> {
    let total: i64 = con.query_row("SELECT count(*) FROM catalog", [], |r| r.get(0))?;
    let mut q = con.prepare("SELECT site, name, first, kept FROM catalog WHERE first >= ?1 ORDER BY first DESC, site, name LIMIT 40")?;
    let new: Vec<Value> = q
        .query_map([(day(today) - 183).max(1)], |r| {
            Ok(json!({"site": r.get::<_, String>(0)?, "name": r.get::<_, String>(1)?, "first": date(r.get(2)?).to_string(), "kept": r.get::<_, i64>(3)? == 1}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!({"last": span(con, SOURCE)?.map(|x| x.1.to_string()), "total": total, "new": new}))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BOOK: &str = r#"{"paths":{"/a":{"get":{"summary":"上市：甲表"}},"/b/{day}":{"get":{"summary":"要給日期"}},"/c":{"post":{}},"/d":{"get":{"summary":" 乙表 "}}}}"#;

    #[test]
    fn a_catalog_is_known_the_first_time_and_new_tables_stand_out_later() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        let mut con = Connection::open_in_memory().unwrap();
        con.execute_batch(super::super::SCHEMA).unwrap();
        con.execute_batch(SCHEMA).unwrap();
        let v = tables("證交所", "https://x/v1", BOOK.as_bytes()).unwrap();
        assert_eq!(v.iter().map(|i| (i.url.as_str(), i.name.as_str())).collect::<Vec<_>>(), [("https://x/v1/a", "上市：甲表"), ("https://x/v1/d", "乙表")]);
        assert!(tables("證交所", "https://x", b"<html>").is_err() && tables("證交所", "https://x", br#"{"paths":{}}"#).is_err());
        assert!(due(&con, d("2026-12-28")).unwrap());
        assert!(news(&mut con, &v, d("2026-12-28")).unwrap().is_empty(), "第一次看，全部當作看過");
        looked(&con, d("2026-12-28"), "2026-12-28 22:35").unwrap();
        assert!(!due(&con, d("2027-01-03")).unwrap() && due(&con, d("2027-01-04")).unwrap());
        assert!(undecided(&con, d("2027-01-04")).unwrap().is_empty());
        // 一週後多了一張表；另一個網站第一次看，不算新的
        let mut more = v.clone();
        more.push(Item { site: "證交所".into(), url: "https://x/v1/e".into(), name: "丙表".into() });
        assert_eq!(news(&mut con, &more, d("2027-01-04")).unwrap(), more[2..]);
        assert!(news(&mut con, &more, d("2027-01-11")).unwrap().is_empty(), "只報一次");
        assert!(news(&mut con, &tables("期交所", "https://y", BOOK.as_bytes()).unwrap(), d("2027-01-04")).unwrap().is_empty());
        assert_eq!(undecided(&con, d("2027-01-11")).unwrap(), more[2..], "還沒決定的，四週內再看看");
        assert!(undecided(&con, d("2027-02-15")).unwrap().is_empty());
        keep(&con, &more[2]).unwrap();
        assert_eq!(kept(&con).unwrap(), more[2..]);
        assert!(undecided(&con, d("2027-01-11")).unwrap().is_empty());
        let p = page(&con, d("2027-01-11")).unwrap();
        assert_eq!((p["total"].as_i64(), p["last"].as_str(), p["new"].as_array().unwrap().len()), (Some(5), Some("2026-12-28"), 1));
        assert_eq!(p["new"][0], json!({"site": "證交所", "name": "丙表", "first": "2027-01-04", "kept": true}));
    }

    #[test]
    fn finmind_names_come_from_any_list_of_choices() {
        let v = datasets("FinMind", br#"{"components":{"schemas":{"A":{"enum":["TaiwanStockPrice","TaiwanStockNew"]},"B":{"enum":["asc"]},"C":{"type":"object"}}}}"#).unwrap();
        assert_eq!(v.iter().map(|i| i.name.as_str()).collect::<Vec<_>>(), ["TaiwanStockNew", "TaiwanStockPrice"]);
        assert!(datasets("FinMind", br#"{"components":{"schemas":{"B":{"enum":["ascending"]}}}}"#).is_err());
    }

    #[test]
    fn only_tables_with_one_row_per_stock_are_collected() {
        let rows = |key: &str, n: usize| serde_json::to_vec(&(0..n).map(|k| json!({key: format!("{}", 1101 + k), "量": "1"})).collect::<Vec<_>>()).unwrap();
        assert!(per_stock(&rows("公司代號", 30)) && per_stock(&rows("Code", 30)) && per_stock(&rows("SecuritiesCompanyCode", 30)));
        assert!(!per_stock(&rows("公司代號", 5)), "太少檔");
        assert!(!per_stock(&rows("年度", 30)), "沒有代號");
        assert!(!per_stock(b"[]") && !per_stock(b"{}") && !per_stock(b"<html>"));
        let brokers = serde_json::to_vec(&(0..30).map(|k| json!({"券商代號": format!("{}A", 100 + k)})).collect::<Vec<_>>()).unwrap();
        assert!(!per_stock(&brokers), "券商的代號不是股票");
    }
}

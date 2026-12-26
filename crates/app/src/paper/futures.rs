//! 股票期貨流動性名單：哪些股票的期貨成交夠多（每月換股日更新一次）。ml/stock_futures_check.py 的 Rust 版（2026-12-24）。
//!
//! 算法相同：近月契約最近 35 天平均一天幾口 × 最後的收盤價 × 2,000 股。資料改用期交所官方的檔案
//! （每晚收進 extra.db 的期貨行情和大額交易人），算名單時不用再抓；以前一檔問一次 FinMind，約 80 個請求。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::{Connection, OpenFlags};

use super::{Cal, FEE, FUTURES_LISTS, Panel, SHARES, TAX, load_lists};
use crate::extra::parse::{Future, Large, owners, quarter};
use crate::stockturn::json::{J, jo};

pub const FILE: &str = "stock_futures_check.json";
/// 看最近幾天（日曆天）
pub const LOOK_BACK: u64 = 35;

/// 今天要不要更新名單：月換股日（到期後第一個交易日），而且還沒有以今天為生效日的名單
pub fn due(db: &Path, dir: &Path) -> Result<bool> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let panel = Panel::load(&con)?;
    let today = panel.today();
    Ok(Cal::load(dir).first_after_expiry(today, &panel.dates) && !load_lists(dir)?.has(&today.to_string()))
}

/// 現在的選股範圍（照成交金額的名次）
pub fn universe(db: &Path) -> Result<Vec<String>> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let mut st = con.prepare("SELECT stock_id FROM universe WHERE rebalance_date = (SELECT MAX(rebalance_date) FROM universe) AND rank IS NOT NULL ORDER BY rank")?;
    Ok(st.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
}

/// 升降單位（股票期貨）
fn tick(price: f64) -> f64 {
    match price {
        p if p < 10.0 => 0.01,
        p if p < 50.0 => 0.05,
        p if p < 100.0 => 0.1,
        p if p < 500.0 => 0.5,
        p if p < 1000.0 => 1.0,
        _ => 5.0,
    }
}

/// `close`：股票 → 日期 → 收盤價；`before`：之前認得的期貨代碼（前兩碼 → 股票）
pub fn check(futures: &[Future], large: &[Large], close: &HashMap<String, HashMap<NaiveDate, f64>>, before: &HashMap<String, String>, universe: &[String], run_at: NaiveDate) -> J {
    let owner = owners(futures, large, close, before);
    // 標準契約（代碼第三碼是 F，不是小型）：代碼 → 日期 → 那天最近月份的一列
    let mini: BTreeSet<&str> = large.iter().filter(|l| l.mini).map(|l| l.code.as_str()).collect();
    let mut near: BTreeMap<&str, BTreeMap<NaiveDate, &Future>> = BTreeMap::new();
    for f in futures.iter().filter(|f| f.code.ends_with('F') && !mini.contains(&f.code[..2])) {
        let e = near.entry(&f.code).or_default().entry(f.date).or_insert(f);
        if f.month < e.month {
            *e = f;
        }
    }
    let mut by: BTreeMap<String, (f64, J)> = BTreeMap::new();
    for (code, days) in &near {
        let Some((last, _)) = days.last_key_value() else { continue };
        let Some(id) = owner.get(&(code[..2].to_string(), quarter(*last))) else { continue };
        let n = days.len() as f64;
        let price = days.values().rev().find_map(|f| f.close).unwrap_or(f64::NAN);
        let volume = days.values().map(|f| f.volume).sum::<f64>() / n;
        let million = volume * price * SHARES / 1e6;
        let row = jo! {
            "stock_id" => id.as_str(), "code" => *code, "價格" => price, "近月日均口數" => volume, "日均成交金額(百萬)" => million,
            "未平倉口數" => days.values().map(|f| f.open_interest).sum::<f64>() / n,
            "一次來回成本" => 2.0 * TAX + 2.0 * FEE / (price * SHARES) + tick(price) / price,
        };
        if by.get(id).is_none_or(|b| million > b.0) {
            by.insert(id.clone(), (million, row));
        }
    }
    let all: Vec<String> = by.keys().cloned().collect();
    let mut rows: Vec<(f64, J)> = universe.iter().filter_map(|s| by.get(s).cloned()).collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    jo! {
        "run_at" => run_at.to_string(), "universe" => universe.len(), "with_futures" => rows.len(), "all_futures" => all,
        "rows" => rows.into_iter().map(|r| r.1).collect::<Vec<J>>(),
    }
}

/// 名單檔（生效日 → 股票）的檔名
pub const LISTS: &str = FUTURES_LISTS;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_month_average_volume_and_last_close() {
        let d = |k: u32| NaiveDate::from_ymd_opt(2026, 12, k).unwrap();
        let f = |k: u32, code: &str, month: u32, close: Option<f64>, volume: f64| Future { date: d(k), code: code.into(), month, close, settle: Some(100.0), volume, open_interest: 10.0 };
        let mut v = Vec::new();
        for k in 1..=8 {
            v.push(f(k, "DDF", 202_612, (k < 8).then_some(100.0 + f64::from(k)), 300.0));
            v.push(f(k, "DDF", 202_701, Some(50.0), 9_000.0)); // 下個月的不算
            v.push(f(k, "DD1", 202_612, Some(1.0), 9_000.0)); // 除權息後調整過的契約不算
        }
        let close: HashMap<String, HashMap<NaiveDate, f64>> = [("1101".to_string(), (1..=8).map(|k| (d(k), 100.0)).collect())].into();
        let j = check(&v, &[], &close, &HashMap::new(), &["2330".into(), "1101".into()], d(9));
        let r = &j.get("rows").arr()[0];
        assert_eq!((r.get("stock_id").str(), r.get("價格").f64(), r.get("近月日均口數").f64()), (Some("1101"), Some(107.0), Some(300.0)));
        assert_eq!(r.get("日均成交金額(百萬)").f64(), Some(300.0 * 107.0 * 2000.0 / 1e6));
        assert_eq!((j.get("universe").f64(), j.get("with_futures").f64()), (Some(2.0), Some(1.0)));
        assert_eq!([5.0, 49.9, 50.0, 100.0, 500.0, 1000.0].map(tick), [0.01, 0.05, 0.1, 0.5, 1.0, 5.0]);
    }
}

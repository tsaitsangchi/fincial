//! 時光機 B 的原料：財報的原始科目（docs/preregistration/stock_replay.md 的 B）。
//!
//! 不自己挑：六成以上股票有、現在還在公布的科目全部放進去，每一個機械式換成三個線索：占總資產、占市值、比去年同季多多少（占總資產）。
//! 損益和現金流量用最近四季合計（現金流量公布的是年初累計，先還原成單季）；都照公布日對齊。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockrank::data::{calendar, par};
use fincial_app::stockthink::books::{KINDS, columns};
use fincial_app::stockthink::formula::PACK;
use fincial_storage::{SqliteStorage, StockStorage};
use serde_json::json;

use super::fresh::{collect, percentiles, telling};
use super::{load, wide_rank};

/// 幾成以上的股票有、最後一次公布在這天以後（還在公布）才放
const SHARE: f64 = 0.6;
const ALIVE: &str = "2026-03-01";
pub const FILE: &str = "raw.bin";
pub const NAMES: &str = "raw.json";

/// 哪些科目六成以上的股票有、現在還在公布（每股盈餘是一股的，不能和資產比，不放）
fn items(db: &Path, sids: &[String], threads: usize) -> Result<Vec<String>> {
    let alive: NaiveDate = ALIVE.parse()?;
    let have = par(threads, sids, || Ok(SqliteStorage::open(db)?), |store, id| {
        let mut last: BTreeMap<String, NaiveDate> = BTreeMap::new();
        for p in store.stock_series(id, "")? {
            if ["fs:", "bs:", "cf:"].contains(&p.series.get(..3).unwrap_or("")) && !p.series.ends_with("_per") && p.series != "fs:EPS" {
                let e = last.entry(p.series).or_insert(p.date);
                *e = (*e).max(p.date);
            }
        }
        Ok(last)
    })?;
    let mut n: BTreeMap<&str, (usize, bool)> = BTreeMap::new();
    for (k, d) in have.iter().flatten() {
        let e = n.entry(k).or_default();
        *e = (e.0 + 1, e.1 || *d >= alive);
    }
    let still = have.iter().filter(|v| v.values().any(|d| *d >= alive)).count() as f64;
    let now: BTreeMap<&str, usize> = have.iter().flatten().filter(|x| *x.1 >= alive).fold(BTreeMap::new(), |mut m, (k, _)| {
        *m.entry(k.as_str()).or_default() += 1;
        m
    });
    Ok(n.into_iter().filter(|(k, (c, _))| *c as f64 >= SHARE * sids.len() as f64 && now.get(k).copied().unwrap_or(0) as f64 >= SHARE * still).map(|(k, _)| k.to_string()).collect())
}

/// 建好、檢查有沒有偷看、缺值會不會洩漏後來的事，存起來（不看漲跌）
pub fn build(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let store = SqliteStorage::open(db)?;
    let days = calendar(&store)?.0;
    let items = items(db, &data.sids, threads)?;
    let names: Vec<String> = items.iter().flat_map(|i| KINDS.map(|k| format!("{i}{k}"))).collect();
    println!("{} 個科目、{} 個線索：{}", items.len(), names.len(), items.join("、"));
    let short: Vec<&str> = names.iter().map(String::as_str).collect();
    let mut x = collect(db, &data, threads, &days, &short, |_, inp, _| columns(&days, &items, inp))?;
    let (early, late) = (wide_rank(&data, work, "early")?, wide_rank(&data, work, "final")?);
    let year = |i: usize| data.days[data.rows[i].day as usize].year();
    let rows: Vec<usize> = (0..data.rows.len()).filter(|&i| if year(i) < 2016 { year(i) >= 2013 && early[i] > 0 } else { late[i] > 0 }).collect();
    let n = names.len();
    let gone = telling(db, &data, &rows, &short, |i, c| x[i * n + c].is_nan())?;
    let off: BTreeSet<usize> = gone.iter().filter(|t| t.2.abs() >= 0.2).map(|t| short.iter().position(|s| *s == t.1).context("線索")).collect::<Result<_>>()?;
    println!("缺值會洩漏後來的事、不能用的 {} 個：{}", off.len(), off.iter().map(|c| short[*c]).collect::<Vec<_>>().join("、"));
    let have = rows.iter().map(|&i| (0..n).filter(|c| !x[i * n + c].is_nan()).count()).sum::<usize>() as f64 / (rows.len() * n) as f64;
    println!("比成績用的 {} 列、有數字的 {:.0}%", rows.len(), 100.0 * have);
    x.chunks_exact_mut(n).for_each(|r| off.iter().for_each(|c| r[*c] = f32::NAN));
    percentiles(&data, n, &mut x);
    ensure!(x.iter().all(|v| v.is_nan() || v.abs() <= 2.0), "百分位不對");
    // 壓成 16 位元（±1.73 的百分位，一格 1/8000）
    std::fs::write(work.join(FILE), x.iter().flat_map(|v| (if v.is_nan() { 0i16 } else { (v * PACK).round() as i16 }).to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(std::fs::write(work.join(NAMES), json!({ "names": names }).to_string())?)
}

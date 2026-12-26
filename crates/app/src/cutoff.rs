//! 沒有偷看未來的檢查（使用者 2026-12-24：「所有的資料都需要有日期，再用日期做切點，不偷看未來」）。
//!
//! 隨機挑一些過去的日子，把那天以後才知道的資料全部拿掉，重算那天的每一個線索，和用全部資料算的逐個比：
//! 一個數字都不能不一樣。不一樣就表示那個線索偷看了後來的資料。大盤的線索和核心 AI 的個股線索（含線圖形狀）都查。
//! 每次挑的日子不一樣（照日期換亂數），跑得越久查過的日子越多。

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::{MarketInputs, market_features};
use fincial_storage::{SqliteStorage, StockStorage};
use serde::Serialize;

use crate::shape;
use crate::stockdir_ai::Rng;
use crate::stockrank::data::{self, par};

pub const FILE: &str = "cutoff_check.json";
/// 大盤特徵表的答案是幾天後（這裡不看答案，隨便一個都可以）
const H: usize = 10;

#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Report {
    pub at: String,
    /// 查了幾個大盤日子、幾個線索；幾個個股例子
    pub market_days: usize,
    pub market_clues: usize,
    pub stock_examples: usize,
    pub stocks: usize,
    /// 一共比了幾個數字、不一樣的有哪些（最多列 50 個）
    pub numbers: usize,
    pub different: usize,
    pub examples: Vec<String>,
}

fn same(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()),
        (None, None) => true,
        _ => false,
    }
}

/// `days`：大盤挑幾天；`examples`：個股挑幾個（一檔一天算一個）
pub fn run(db: &Path, today: NaiveDate, days: usize, examples: usize, threads: usize) -> Result<Report> {
    let store = SqliteStorage::open(db)?;
    let mut rng = Rng(today.num_days_from_ce().unsigned_abs().into());
    let mut out = Report { at: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), ..Report::default() };
    let mut bad: Vec<String> = Vec::new();

    // 大盤：2006 年以後
    let inp = MarketInputs::load(&store)?;
    let full = market_features(&inp, H);
    let from = inp.calendar.partition_point(|d| *d < NaiveDate::from_ymd_opt(2006, 2, 8).expect("日期"));
    ensure!(inp.calendar.len() > from + 300, "大盤的資料太少");
    let pick: Vec<usize> = (0..days).map(|_| from + rng.below(inp.calendar.len() - from)).collect();
    let rows = par(threads, &pick, || Ok(()), |(), &i| {
        let day = inp.calendar[i];
        let past = market_features(&inp.as_of(day), H);
        ensure!(past.dates.last() == Some(&day) && past.features.len() == full.features.len(), "{day} 的大盤線索對不起來");
        let last = past.dates.len() - 1;
        Ok(full
            .features
            .iter()
            .zip(&past.features)
            .filter(|((_, a), (_, b))| !same(a[i], b[last]))
            .map(|((name, a), (_, b))| format!("{day} 大盤 {name}：{:?} 對 {:?}", a[i], b[last]))
            .collect::<Vec<_>>())
    })?;
    out.market_days = pick.len();
    out.market_clues = full.features.len();
    out.numbers += pick.len() * full.features.len();
    bad.extend(rows.into_iter().flatten());

    // 個股：核心 AI 用的線索，進過候選池的股票
    let (calendar, market) = data::calendar(&store)?;
    let ids: Vec<String> = store.universe()?.into_iter().map(|m| m.stock_id).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    ensure!(!ids.is_empty(), "沒有選股範圍");
    drop(store);
    let first = calendar.partition_point(|d| *d < NaiveDate::from_ymd_opt(2010, 1, 4).expect("日期"));
    let mut pick: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for _ in 0..examples {
        pick.entry(rng.below(ids.len())).or_default().push(first + rng.below(calendar.len() - first));
    }
    let pick: Vec<(usize, Vec<usize>)> = pick.into_iter().collect();
    let width = data::WIDTH + 1;
    let found = par(
        threads,
        &pick,
        || Ok((SqliteStorage::open(db)?, shape::open(db)?)),
        |(store, conn), (k, days)| {
            let id = &ids[*k];
            let inp = fincial_features::stock::StockInputs::load(store, id)?;
            let Some(full) = shape::frame_from(conn, id, data::START, None, shape::LOOK + 1)? else { return Ok((0, Vec::new())) };
            let (mut n, mut bad) = (0, Vec::new());
            for &c in days {
                // 那天還沒上市、沒有例子的跳過
                let Some(cut) = shape::frame_from(conn, id, data::START, Some(calendar[c]), shape::LOOK + 1)? else { continue };
                if let Some(v) = data::peeks(&calendar, &market, &inp, &full, &cut, c) {
                    n += 1;
                    bad.extend(v.into_iter().map(|s| format!("{} {id} {s}", calendar[c])));
                }
            }
            Ok((n, bad))
        },
    )
    .context("個股線索")?;
    out.stocks = found.iter().filter(|x| x.0 > 0).count();
    for (n, v) in found {
        out.stock_examples += n;
        out.numbers += n * width;
        bad.extend(v);
    }
    out.different = bad.len();
    bad.truncate(50);
    out.examples = bad;
    Ok(out)
}

/// 給人看的一句話
pub fn say(r: &Report) -> String {
    format!(
        "切日期重算：大盤 {} 天 × {} 個線索、個股 {} 檔 {} 個例子，一共 {} 個數字，{}",
        r.market_days,
        r.market_clues,
        r.stocks,
        r.stock_examples,
        r.numbers,
        if r.different == 0 { "全部一樣（沒有偷看未來）".to_string() } else { format!("有 {} 個不一樣", r.different) }
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_and_nan_are_told_apart() {
        assert!(same(None, None) && same(Some(1.5), Some(1.5)) && same(Some(f64::NAN), Some(f64::NAN)));
        assert!(!same(Some(1.5), None) && !same(Some(1.5), Some(1.5 + 1e-15 * 10.0)));
        let r = Report { market_days: 2, market_clues: 3, stock_examples: 4, stocks: 4, numbers: 398, ..Report::default() };
        assert!(say(&r).ends_with("398 個數字，全部一樣（沒有偷看未來）"));
        assert!(say(&Report { different: 7, ..r }).ends_with("有 7 個不一樣"));
    }
}

//! 一天的原料表：名單範圍裡每一檔的線索（今天、4 週前、13 週前）、現在核心 AI 的分數、平常的漲跌幅度、大盤狀態。
//!
//! 和考試（`stock_range_300 think`）用的是同一套算法：百分位只和當天候選池比、每一格只用當天以前公布的資料。
//! 建的時候每一檔都拿 4 週前和今天兩天，把那天以後的資料刪掉重算一次，一格不一樣就不給用（[`super::fresh::collect`]）。

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use fincial_features::stock::FEATURE_NAMES;
use fincial_storage::{SqliteStorage, Storage};
use serde::{Deserialize, Serialize};

use super::formula::PACK;
use super::{books, fresh, official, second};
use crate::extra::{self, Extra};
use crate::stockrank::data::{self, Dataset, MARKET, N_SHAPE, NEAR, WIDTH};
use crate::stockrank::live::Model;

/// 變化看幾個交易日以前：4 週、13 週
pub const BACK: [usize; 2] = [20, 65];

/// 線索從哪一批來
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Source {
    /// 上線的核心 AI 看的
    Core,
    Fresh,
    Second,
    Official,
    Books,
}

/// 一個可以拿來想的線索
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Clue {
    pub name: String,
    pub from: Source,
}

/// 核心 AI 每一欄的名字（照 [`WIDTH`] 的順序；和考試時存的名字一樣）
pub fn core_names() -> Vec<String> {
    let mut names: Vec<String> = FEATURE_NAMES.iter().map(ToString::to_string).collect();
    names.push("產業相對強弱".into());
    names.extend((1..=N_SHAPE).map(|k| format!("線圖形狀 {k}")));
    names.extend(NEAR.iter().map(|k| format!("最像的 {k} 張圖")));
    names.extend(["大盤波動", "大盤 60 天漲跌", "大盤離一年高點"].map(String::from));
    names
}

/// 財報科目：線索的名字拿掉後面的「占資產」「占市值」「比去年同季」
fn item_of(name: &str) -> Option<&str> {
    books::KINDS.iter().find_map(|k| name.strip_suffix(k))
}

/// 線索在自己那一批裡是第幾欄
struct Places {
    items: Vec<String>,
    at: Vec<(Source, usize)>,
}

impl Places {
    fn new(clues: &[Clue]) -> Result<Self> {
        let mut items: Vec<String> = Vec::new();
        for c in clues.iter().filter(|c| c.from == Source::Books) {
            let item = item_of(&c.name).with_context(|| format!("看不懂線索「{}」", c.name))?;
            if !items.iter().any(|i| i == item) {
                items.push(item.to_string());
            }
        }
        let core = core_names();
        let book: Vec<String> = items.iter().flat_map(|i| books::KINDS.map(|k| format!("{i}{k}"))).collect();
        let at = clues
            .iter()
            .map(|c| {
                let k = match c.from {
                    Source::Core => core.iter().position(|n| *n == c.name),
                    Source::Fresh => fresh::CLUES.iter().position(|n| n.0 == c.name),
                    Source::Second => second::CLUES.iter().position(|n| n.0 == c.name),
                    Source::Official => official::CLUES.iter().position(|n| n.0 == c.name),
                    Source::Books => book.iter().position(|n| *n == c.name),
                };
                Ok((c.from, k.with_context(|| format!("現在的程式沒有線索「{}」", c.name))?))
            })
            .collect::<Result<_>>()?;
        Ok(Self { items, at })
    }
}

/// 一天的原料
#[derive(Debug, Clone, PartialEq)]
pub struct Table {
    pub date: NaiveDate,
    pub sids: Vec<String>,
    /// 平常一個月的漲跌幅度
    pub m: Vec<f32>,
    /// 現在核心 AI 的分數（還沒扣掉平常幅度的大小）
    pub base: Vec<f64>,
    /// 大盤狀態：20 天波動、60 天漲跌、離一年高點
    pub state: [f32; 3],
    /// 線索的百分位（一格 1/[`PACK`]）：第幾個線索 × 現在、4 週前、13 週前 × 第幾檔。那時候沒有資料的放現在的（變化是 0）
    pub x: Vec<i16>,
}

impl Table {
    /// 今天全部的股票都沒有資料（都在正中間）的線索
    pub fn empty<'a>(&self, clues: &'a [Clue]) -> Vec<&'a str> {
        let n = self.sids.len();
        clues.iter().enumerate().filter(|(c, _)| self.x[c * 3 * n..][..n].iter().all(|v| *v == 0)).map(|(_, c)| c.name.as_str()).collect()
    }
}

fn pack(v: f32) -> i16 {
    if v.is_nan() { 0 } else { (v * PACK).round().clamp(-32000.0, 32000.0) as i16 }
}

/// 四批線索（不含核心 AI 自己的）：每一批一個表，一列一檔的一天，換成百分位；沒有資料是 NaN
fn four(db: &Path, data: &Dataset, items: &[String], threads: usize) -> Result<[(Vec<f32>, usize); 4]> {
    let store = SqliteStorage::open(db)?;
    let (calendar, market) = data::calendar(&store)?;
    let outside = second::Outside::load(&store, &calendar)?;
    let con = extra::open_read(db.parent().context("資料夾")?)?;
    let more: Vec<Extra> = data.sids.iter().map(|s| Extra::load(&con, s)).collect::<Result<_>>()?;
    let at = fresh::places(data, &calendar)?;
    let wanted = want(&at, calendar.len());
    let widths = [fresh::N, second::N, official::N, items.len() * books::KINDS.len()];
    let names: Vec<String> = [fresh::CLUES.iter().map(|c| c.0.to_string()).collect::<Vec<_>>(), second::CLUES.iter().map(|c| c.0.to_string()).collect(), official::CLUES.iter().map(|c| c.0.to_string()).collect(), items.iter().flat_map(|i| books::KINDS.map(|k| format!("{i}{k}"))).collect()].concat();
    let names: Vec<&str> = names.iter().map(String::as_str).collect();
    let daily: Vec<OnceLock<[Vec<f32>; 2]>> = (0..data.sids.len()).map(|_| OnceLock::new()).collect();
    let all = fresh::collect(db, data, threads, &calendar, &names, |s, inp, until| {
        let (seen, abroad, ex, want) = match until {
            None => (None, None, None, None),
            Some(t) => (Some(fresh::known(&market, t)), Some(outside.until(t)), Some(more[s].as_of(calendar[t])), Some((0..calendar.len()).map(|i| i == t).collect::<Vec<bool>>())),
        };
        let market = seen.as_ref().unwrap_or(&market);
        let mut v = fresh::columns(&calendar, market, inp);
        let (cols, own) = second::columns(&calendar, market, abroad.as_ref().unwrap_or(&outside), inp, want.as_ref().unwrap_or(&wanted));
        if until.is_none() {
            let _ = daily[s].set(own.map(|c| c.into_iter().map(|v| v.map_or(f32::NAN, |v| v as f32)).collect()));
        }
        v.extend(cols);
        v.extend(official::columns(&calendar, inp, ex.as_ref().unwrap_or(&more[s])));
        v.extend(books::columns(&calendar, items, inp));
        v
    })?;
    let width: usize = widths.iter().sum();
    let mut from = 0;
    let mut out = widths.map(|w| {
        let part: Vec<f32> = all.chunks_exact(width).flat_map(|r| r[from..from + w].iter().copied()).collect();
        from += w;
        (part, w)
    });
    fresh::industry(data, &fresh::industries(&store)?, &mut out[0].0);
    let daily: Vec<[Vec<f32>; 2]> = daily.into_iter().map(|d| d.into_inner().expect("每一檔都算過")).collect();
    for (x, p) in out[1].0.chunks_exact_mut(second::N).zip(second::peers(data, &at, &daily, threads)?) {
        x[second::PEERS..second::PEERS + 3].copy_from_slice(&p);
    }
    out.iter_mut().for_each(|(x, w)| fresh::percentiles(data, *w, x));
    Ok(out)
}

fn want(at: &[usize], n: usize) -> Vec<bool> {
    let mut v = vec![false; n];
    at.iter().for_each(|&t| v[t] = true);
    v
}

/// `day` 那天的原料。`model`：那時候在用的核心 AI；`tonight`：今晚的（當沖還沒同步到今天的股票，和每晚的名單一樣用最近一次的）
pub fn make(db: &Path, model: &Model, clues: &[Clue], day: NaiveDate, tonight: bool, threads: usize) -> Result<Table> {
    let places = Places::new(clues)?;
    let store = SqliteStorage::open(db)?;
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let t = calendar.binary_search(&day).ok().with_context(|| format!("{day} 不是交易日"))?;
    ensure!(t >= BACK[1], "{day} 以前的日子不夠");
    let listed: HashSet<String> = data::listed_on(&store, day)?;
    ensure!(!listed.is_empty(), "{day} 還沒有名單的範圍");
    let days = [calendar[t - BACK[1]], calendar[t - BACK[0]], day];
    let mut data = data::some_days(db, threads, &days, if tonight { &data::LAST_KNOWN } else { &data::SAME_DAY })?;
    model.look_back(&mut data);
    let rows = data.pick(|r| r.day == 2 && listed.contains(&data.sids[r.sid as usize]));
    ensure!(!rows.is_empty(), "{day} 沒有一檔算得出來");
    let base = model.plain(&data, &rows);
    let four = four(db, &data, &places.items, threads)?;
    let mut at: HashMap<(u32, u32), usize> = HashMap::new();
    data.rows.iter().enumerate().for_each(|(i, r)| {
        at.insert((r.day, r.sid), i);
    });
    // 每一檔：現在、4 週前、13 週前是哪一列
    let who: Vec<[usize; 3]> = rows
        .iter()
        .map(|&i| {
            let r = &data.rows[i as usize];
            [i as usize, at.get(&(1, r.sid)).copied().unwrap_or(i as usize), at.get(&(0, r.sid)).copied().unwrap_or(i as usize)]
        })
        .collect();
    let mut x = Vec::with_capacity(clues.len() * 3 * rows.len());
    for &(from, c) in &places.at {
        let (table, width) = match from {
            Source::Core => (&data.x, WIDTH),
            Source::Fresh => (&four[0].0, four[0].1),
            Source::Second => (&four[1].0, four[1].1),
            Source::Official => (&four[2].0, four[2].1),
            Source::Books => (&four[3].0, four[3].1),
        };
        for v in 0..3 {
            x.extend(who.iter().map(|w| pack(table[w[v] * width + c])));
        }
    }
    let mut state = [0.0; 3];
    state.copy_from_slice(&data.x[rows[0] as usize * WIDTH + MARKET..][..3]);
    Ok(Table {
        date: day,
        sids: rows.iter().map(|&i| data.sids[data.rows[i as usize].sid as usize].clone()).collect(),
        m: rows.iter().map(|&i| data.rows[i as usize].m).collect(),
        base,
        state,
        x,
    })
}

/// 答案：20 個交易日後的漲跌 ÷ 平常幅度、哪一天知道的。還不知道、或中間價格有說不通的跳動（不能用）的是 None
pub type Answer = Option<(f32, NaiveDate)>;

/// `asked`（日子, 股票）每一個的答案；算法和考試一樣（[`data::examples_of`]）
pub fn answers(db: &Path, asked: &[(NaiveDate, String)], threads: usize) -> Result<Vec<Answer>> {
    let store = SqliteStorage::open(db)?;
    let (calendar, market) = data::calendar(&store)?;
    let mut by: HashMap<&str, HashSet<usize>> = HashMap::new();
    for (d, id) in asked {
        by.entry(id).or_default().insert(calendar.binary_search(d).ok().with_context(|| format!("{d} 不是交易日"))?);
    }
    let ids: Vec<&str> = by.keys().copied().collect();
    let got = data::par(threads, &ids, || Ok((SqliteStorage::open(db)?, crate::shape::open(db)?)), |(store, con), id| {
        let Some(frame) = crate::shape::frame_from(con, id, data::START, None, crate::shape::LOOK + 1)? else { return Ok(Vec::new()) };
        let inp = fincial_features::stock::StockInputs::load(store, id)?;
        let v = data::examples_of(&calendar, &market, &inp, &frame, &by[id], &data::SAME_DAY).0;
        Ok(v.into_iter().filter_map(|r| Some(((calendar[r.cal], (*id).to_string()), ((r.ret / r.m) as f32, r.known?)))).collect::<Vec<_>>())
    })?;
    let got: HashMap<(NaiveDate, String), (f32, NaiveDate)> = got.into_iter().flatten().filter(|x| x.1.0.is_finite()).collect();
    Ok(asked.iter().map(|k| got.get(k).copied()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_clue_has_a_place_and_unknown_ones_are_refused() {
        let clue = |name: &str, from| Clue { name: name.into(), from };
        let v = [clue("ret_20", Source::Core), clue("去年下個月的基期", Source::Second), clue("bs:Inventories比去年同季", Source::Books), clue("bs:Inventories占資產", Source::Books), clue("fs:TAX占市值", Source::Books)];
        let p = Places::new(&v).unwrap();
        assert_eq!(p.items, ["bs:Inventories", "fs:TAX"]);
        assert_eq!(p.at[1], (Source::Second, 28));
        assert_eq!((p.at[2].1, p.at[3].1, p.at[4].1), (2, 0, 4), "一個科目三欄：占資產、占市值、比去年同季");
        assert!(Places::new(&[clue("沒有這個", Source::Fresh)]).is_err());
        assert_eq!(core_names().len(), WIDTH);
    }

    #[test]
    fn a_clue_without_any_data_today_is_named() {
        let clue = |name: &str| Clue { name: name.into(), from: Source::Fresh };
        // 兩檔、兩個線索：第一個今天都是 0（只有 4 週前有）
        let t = Table { date: "2026-12-28".parse().unwrap(), sids: vec!["1".into(), "2".into()], m: vec![0.1; 2], base: vec![0.0; 2], state: [0.0; 3], x: vec![0, 0, 5, 5, 0, 0, 7, -7, 0, 0, 0, 0] };
        assert_eq!(t.empty(&[clue("甲"), clue("乙")]), ["甲"]);
        assert_eq!((pack(f32::NAN), pack(1.0), pack(-9.0)), (0, 8000, -32000));
    }
}

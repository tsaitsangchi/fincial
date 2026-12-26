//! 多了一種新資料，能不能放進股票的排名：固定考法（docs/preregistration/stock_more_data.md）。零股、維基百科的瀏覽次數、美國公司的股價、盤後定價交易。
//!
//! 現在的分數＝核心 AI ＋ 它自己寫的公式（時光機 B 挑出來的做法照日期走出來的）。新線索只找「剩下的部分」。
//! 第一步只看 2019 年以前；沒有一個線索過門檻，2020 年以後就不看。過了才有第二步：每季寫 2,000 個
//! 至少用到一個新線索的公式，照日期走到今天，2020–2026 年只考一次。

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, Days, NaiveDate, Weekday};
use fincial_app::stockdir_ai::t_stat;
use fincial_app::stockrank::data::{Dataset, by_day, calendar, par};
use fincial_app::stockrank::model::standardize;
use fincial_app::stockthink::formula::{Formula, PACK};
use fincial_app::trials::{self, Trial, bar};
use fincial_features::ops::Col;
use fincial_features::stock::{self, StockInputs};
use fincial_storage::SqliteStorage;
use serde_json::{Value, json};

use super::fresh::{collect, percentiles, telling};
use super::links::{World, excess};
use super::think::{self, Arena, Asked, FAKES, Q, Route, Setup, Stuff, Walks, Way, asked, compare, gain, minds, or_zero, quarter, setup};
use super::{load, marks, mean, newdata, num, ones, quarters, queue, verdict, wide_rank, widen};

pub const N: usize = 8;

/// 一種新資料要考的 8 個線索、檔名和日期（每一種都在文件裡先寫好）
pub struct Topic {
    /// 檔名用
    key: &'static str,
    name: &'static str,
    clues: [&'static str; N],
    /// 考試結果的檔名（資料庫旁）
    result: &'static str,
    /// 第一步看哪一季到哪一季（年, 第幾季；不含最後一個）
    first: [(i32, u32); 2],
    /// 從這年起的日子拿來學、從這年起寫新公式、新考場從這年起
    since: i32,
    write: i32,
    beyond: i32,
    /// 檢查程式：刪掉這年以後才知道的答案重走
    cut: i32,
    /// 沒有資料的，第二步借另一檔的（有沒有資料本身會洩漏後來的事）；不然放中間
    borrow: bool,
}

pub const ODD: Topic = Topic {
    key: "odd",
    name: "零股",
    clues: ["零股占多少", "零股變多了嗎", "零股一筆買多大", "零股一筆變大了嗎", "盤後零股排隊要買的多不多（5 天）", "盤後零股排隊要買的多不多（20 天）", "盤後零股比收盤貴多少", "零股筆數變多了嗎"],
    result: "stock_odd_lots.json",
    first: [(2014, 1), (2020, 1)],
    since: 2012,
    write: 2014,
    beyond: 2016,
    cut: 2019,
    borrow: false,
};

pub const WIKI: Topic = Topic {
    key: "wiki",
    name: "維基瀏覽次數",
    clues: ["這週看的人變多了嗎", "這個月看的人變多了嗎", "看的人比去年這時候多嗎", "最近最熱的一天有多熱", "熱度退了嗎", "多少人看，和交易大小比", "看的人起伏大不大", "平日看還是假日看"],
    result: "stock_wiki_views.json",
    first: [(2016, 3), (2020, 1)],
    since: 2016,
    write: 2018,
    beyond: 2018,
    cut: 2021,
    borrow: true,
};

pub const US: Topic = Topic {
    key: "us",
    name: "美國公司股價",
    clues: ["連到的美國公司這週漲跌", "連到的美國公司這個月漲跌", "連到的美國公司這季漲跌", "連到的美國公司這一年漲跌", "這週還沒跟上多少", "這個月還沒跟上多少", "連到的美國公司最大的一跳", "和美國公司連得多緊"],
    result: "stock_us_links.json",
    first: [(2014, 1), (2020, 1)],
    since: 2012,
    write: 2014,
    beyond: 2016,
    cut: 2019,
    borrow: false,
};

pub const QUEUE: Topic = Topic {
    key: "queue",
    name: "盤後定價交易",
    clues: ["這週收盤後搶買還是搶賣", "這個月收盤後搶買還是搶賣", "這週買不到的比賣不掉的多多少", "這個月買不到的比賣不掉的多多少", "和自己平常比更搶買了嗎", "收盤後排隊的變多了嗎", "盤後成交占多少", "跌的時候搶買漲的時候搶賣嗎"],
    result: "stock_after_hours.json",
    first: [(2014, 1), (2020, 1)],
    since: 2012,
    write: 2014,
    beyond: 2016,
    cut: 2019,
    borrow: false,
};

impl Topic {
    /// 線索的檔：沒有資料的放中間（第一步用）
    fn file(&self) -> String {
        format!("{}_clues.bin", self.key)
    }

    /// 第二步用的
    fn second_file(&self) -> String {
        if self.borrow { format!("{}_borrowed.bin", self.key) } else { self.file() }
    }

    fn first_result(&self) -> String {
        self.result.replace(".json", "_first.json")
    }

    fn first_quarters(&self) -> std::ops::Range<usize> {
        let q = |(y, k): (i32, u32)| quarter(NaiveDate::from_ymd_opt(y, 3 * k - 2, 1).expect("日期"));
        q(self.first[0])..q(self.first[1])
    }

    fn first_years(&self) -> String {
        let [(a, k), (b, j)] = self.first;
        if (k, j) == (1, 1) { format!("{a}–{} 年", b - 1) } else { format!("{a} 年第 {k} 季到 {} 年第 {} 季", if j == 1 { b - 1 } else { b }, if j == 1 { 4 } else { j - 1 }) }
    }
}

/// 一檔一天的零股：盤後＋盤中的成交金額、筆數；盤後的成交價、最後揭示的買量、賣量
#[derive(Debug, Clone, Copy, PartialEq)]
struct Odd {
    amount: f64,
    trades: f64,
    price: Option<f64>,
    bid: f64,
    ask: f64,
}

/// 一個檔案的每一檔：代號 → 欄位名稱對應的數字
fn table(b: &[u8]) -> Result<Vec<(String, HashMap<String, f64>)>> {
    let mut s = Vec::new();
    flate2::read::GzDecoder::new(b).read_to_end(&mut s)?;
    let v: Value = serde_json::from_slice(&s)?;
    let names: Vec<&str> = v["fields"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let num = |x: &Value| x.as_str().and_then(|s| s.replace(',', "").trim().parse::<f64>().ok());
    Ok(v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let r = r.as_array()?;
            let id = r.first()?.as_str()?.trim().to_string();
            Some((id, names.iter().zip(r).filter_map(|(k, x)| Some((k.to_string(), num(x)?))).collect()))
        })
        .collect())
}

/// 每一檔對齊日曆的零股（檔案裡沒有這一檔＝不是上市的，或那天還沒抓）
fn odd(dir: &Path, days: &[NaiveDate], sids: &[String], threads: usize) -> Result<(Vec<Vec<Option<Odd>>>, usize)> {
    let at: HashMap<&str, usize> = sids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let got: Vec<Option<Vec<(usize, Odd)>>> = par(threads, days, || Ok(()), |(), d| {
        let file = |kind: &str| std::fs::read(dir.join(format!("{kind}_{}.gz", d.format("%Y%m%d")))).ok().map(|b| table(&b)).transpose();
        let Some(after) = file("odd")? else { return Ok(None) };
        let mut m: BTreeMap<usize, Odd> = BTreeMap::new();
        for (id, r) in after {
            let of = |k: &str| r.get(k).copied();
            if let Some(&i) = at.get(id.as_str()) {
                let one = Odd {
                    amount: of("成交金額").unwrap_or(0.0),
                    trades: of("成交筆數").unwrap_or(0.0),
                    price: of("成交價").filter(|p| *p > 0.0),
                    bid: of("最後揭示買量").unwrap_or(0.0),
                    ask: of("最後揭示賣量").unwrap_or(0.0),
                };
                m.insert(i, one);
            }
        }
        for (id, r) in file("intra")?.unwrap_or_default() {
            if let Some(o) = at.get(id.as_str()).and_then(|i| m.get_mut(i)) {
                o.amount += r.get("成交金額").copied().unwrap_or(0.0);
                o.trades += r.get("成交筆數").copied().unwrap_or(0.0);
            }
        }
        Ok(Some(m.into_iter().collect()))
    })?;
    let mut out = vec![vec![None; days.len()]; sids.len()];
    let files = got.iter().flatten().count();
    for (t, v) in got.into_iter().enumerate() {
        v.into_iter().flatten().for_each(|(i, o)| out[i][t] = Some(o));
    }
    Ok((out, files))
}

/// 一檔的 8 個線索。`turnover`、`close`：每天的全部成交金額、收盤價
fn columns(odd: &[Option<Odd>], turnover: &[Option<f64>], close: &[Option<f64>]) -> Vec<Col> {
    let n = odd.len();
    // 過去 w 天（八成以上的日子有資料才算）
    let past = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| -> Option<Vec<f64>> {
        let v: Vec<f64> = ((t + 1).checked_sub(w)?..=t).filter_map(f).collect();
        (v.len() * 5 >= w * 4).then_some(v)
    };
    let sum = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>()).filter(|x| *x > 0.0);
    let avg = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>() / v.len() as f64);
    let amount = |t: usize| odd[t].map(|o| o.amount);
    let trades = |t: usize| odd[t].map(|o| o.trades);
    let both = |t: usize| odd[t].and(turnover[t]);
    let share = |t: usize, w: usize| Some(sum(t, w, &amount)? / sum(t, w, &both)?);
    let size = |t: usize, w: usize| Some(sum(t, w, &amount)? / sum(t, w, &trades)?);
    let queue = |t: usize| odd[t].map(|o| ((o.bid + 1.0) / (o.ask + 1.0)).ln());
    let dear = |t: usize| Some(odd[t]?.price? / close[t].filter(|c| *c > 0.0)? - 1.0);
    let on = |f: &dyn Fn(usize) -> Option<f64>| -> Col { (0..n).map(|t| f(t).filter(|v| v.is_finite())).collect() };
    vec![
        on(&|t| share(t, 20)),
        on(&|t| Some((share(t, 5)? / share(t, 60)?).ln())),
        on(&|t| size(t, 20)),
        on(&|t| Some((size(t, 5)? / size(t, 60)?).ln())),
        on(&|t| avg(t, 5, &queue)),
        on(&|t| avg(t, 20, &queue)),
        on(&|t| avg(t, 5, &dear)),
        on(&|t| Some((avg(t, 5, &trades)? / avg(t, 60, &trades)?).ln())),
    ]
}

/// 一檔的維基條目每天被看幾次：從第一天起一天一格（沒列出來的是 0 次）
#[derive(Debug, Clone, PartialEq)]
struct Views {
    from: NaiveDate,
    n: Vec<f64>,
}

impl Views {
    fn read(b: &[u8]) -> Result<Option<Self>> {
        let v: Value = serde_json::from_slice(b)?;
        let mut days: Vec<(NaiveDate, f64)> = Vec::new();
        for (d, n) in v["views"].as_object().context("沒有 views")? {
            days.push((NaiveDate::parse_from_str(d, "%Y%m%d")?, n.as_f64().context("次數不是數字")?));
        }
        days.sort_by_key(|x| x.0);
        let (Some(a), Some(b)) = (days.first(), days.last()) else { return Ok(None) };
        let mut n = vec![0.0; (b.0 - a.0).num_days() as usize + 1];
        days.iter().for_each(|(d, x)| n[(*d - a.0).num_days() as usize] = *x);
        Ok(Some(Self { from: a.0, n }))
    }

    /// 只留到那天的
    fn until(&self, last: NaiveDate) -> Self {
        let k = ((last - self.from).num_days() + 1).clamp(0, self.n.len() as i64) as usize;
        Self { from: self.from, n: self.n[..k].to_vec() }
    }
}

/// 晚上看得到幾天以前的次數（維基媒體隔天才公布，多留一天）
const VIEWS_LATE: Days = Days::new(2);
/// 除數那一段平均一天至少被看幾次才算
const VIEWS_LEAST: f64 = 3.0;

/// 一檔的 8 個瀏覽線索。`turnover`：每個交易日的成交金額
fn view_columns(v: Option<&Views>, days: &[NaiveDate], turnover: &[Option<f64>]) -> Vec<Col> {
    let Some(v) = v else { return vec![vec![None; days.len()]; N] };
    let sums: Vec<f64> = std::iter::once(0.0).chain(v.n.iter().scan(0.0, |a, x| { *a += x; Some(*a) })).collect();
    // 到第 e 天為止的 w 天（八成以上有資料才算）
    let span = |e: usize, w: usize| ((e + 1) * 5 >= w * 4).then(|| (e + 1).saturating_sub(w)..e + 1);
    let mean = |e: usize, w: usize| span(e, w).map(|r| (sums[r.end] - sums[r.start]) / r.len() as f64);
    let busy = |x: f64| (x >= VIEWS_LEAST).then_some(x);
    let ratio = |a: f64, b: f64| ((a + 1.0) / (b + 1.0)).ln();
    let most = |e: usize| span(e, 28).map(|r| v.n[r].iter().copied().fold(0.0, f64::max));
    let median = |e: usize| {
        let mut x = v.n[span(e, 364)?].to_vec();
        let k = x.len() / 2;
        Some(*x.select_nth_unstable_by(k, f64::total_cmp).1)
    };
    let row = |t: usize| -> [Option<f64>; N] {
        let Some(e) = (days[t] - VIEWS_LATE).signed_duration_since(v.from).num_days().try_into().ok().filter(|e: &usize| *e < v.n.len()) else { return [None; N] };
        let year = mean(e, 364).and_then(busy);
        let quarter = mean(e, 91).and_then(busy);
        let traded = || {
            let x: Vec<f64> = turnover[(t + 1).checked_sub(60)?..=t].iter().flatten().copied().collect();
            (x.len() >= 48).then(|| x.iter().sum::<f64>() / x.len() as f64)
        };
        let week = |e: usize| (e >= 6).then(|| (sums[e + 1] - sums[e - 6]) / 7.0);
        let peak = || (0..=21).filter_map(|k| week(e.checked_sub(k)?)).fold(0.0, f64::max);
        let weeks = || -> Option<f64> {
            let w: Vec<f64> = (0..13).filter_map(|k| week(e.checked_sub(7 * k)?)).collect();
            let m = w.iter().sum::<f64>() / w.len() as f64;
            (w.len() >= 11).then(|| (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / w.len() as f64).sqrt() / m)
        };
        let split = || -> Option<f64> {
            let (mut a, mut b) = ((0.0, 0.0), (0.0, 0.0));
            for i in span(e, 91)? {
                let x = if matches!((v.from + Days::new(i as u64)).weekday(), Weekday::Sat | Weekday::Sun) { &mut b } else { &mut a };
                *x = (x.0 + v.n[i], x.1 + 1.0);
            }
            (a.1 > 0.0 && b.1 > 0.0).then(|| ratio(a.0 / a.1, b.0 / b.1))
        };
        [
            quarter.and_then(|q| Some(ratio(mean(e, 7)?, q))),
            year.and_then(|y| Some(ratio(mean(e, 28)?, y))),
            e.checked_sub(364).and_then(|p| Some(ratio(mean(e, 28)?, busy(mean(p, 28)?)?))),
            year.and_then(|_| Some(ratio(most(e)?, median(e)?))),
            mean(e, 28).and_then(busy).and_then(|_| Some(ratio(mean(e, 7)?, peak()))),
            quarter.and_then(|q| Some((q + 1.0).ln() - traded()?.ln())),
            quarter.and_then(|_| weeks()),
            quarter.and_then(|_| split()),
        ]
        .map(|x| x.filter(|x| x.is_finite()))
    };
    let rows: Vec<_> = (0..days.len()).map(row).collect();
    (0..N).map(|k| rows.iter().map(|r| r[k]).collect()).collect()
}

/// 建好 8 個線索、檢查有沒有偷看、缺值會不會洩漏後來的事，存起來（不看漲跌）
pub fn clues(topic: &Topic, db: &Path, work: &Path, raw: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let store = SqliteStorage::open(db)?;
    let (days, market) = calendar(&store)?;
    let traded = |inp: &StockInputs, f: fn(&(f64, f64)) -> f64| -> Vec<Option<f64>> {
        let bars: HashMap<NaiveDate, (f64, f64)> = inp.bars.iter().map(|b| (b.date, (b.turnover as f64, fincial_core::decimal::to_f64(b.close)))).collect();
        days.iter().map(|d| bars.get(d).map(f).filter(|v| *v > 0.0)).collect()
    };
    let mut x = if topic.key == ODD.key {
        let (all, files) = odd(raw, &days, &data.sids, threads)?;
        println!("零股 {files} 天、{} 檔有（全部 {} 檔）", all.iter().filter(|v| v.iter().any(Option::is_some)).count(), all.len());
        collect(db, &data, threads, &days, &topic.clues, |s, inp, t| {
            let mut one = all[s].clone();
            if let Some(t) = t {
                one[t + 1..].fill(None);
            }
            columns(&one, &traded(inp, |b| b.0), &traded(inp, |b| b.1))
        })?
    } else if topic.key == US.key {
        let world = World::load(raw, &days)?;
        println!("美國公司 {} 家有股價；每年能用的 {:?}", world.names.len(), world.count());
        let own = |inp: &StockInputs| excess(&stock::adjust(&days, inp).daily_return, &market);
        for id in ["2330", "2317", "9904", "2603", "1301", "2881"] {
            let t = days.partition_point(|d| d.year() < 2020) - 1;
            println!("  {id} 在 {} 連到：{}", days[t], world.who(&days, &own(&StockInputs::load(&store, id)?)[..=t]));
        }
        collect(db, &data, threads, &days, &topic.clues, |_, inp, t| world.columns(&days, &own(inp)[..t.map_or(days.len(), |t| t + 1)]))?
    } else if topic.key == QUEUE.key {
        let all: Vec<Vec<Option<queue::Queue>>> = data.sids.iter().map(|s| queue::read(raw, s, &days)).collect::<Result<_>>()?;
        let none: Vec<&str> = data.sids.iter().zip(&all).filter(|(_, v)| v.iter().all(Option::is_none)).map(|(s, _)| s.as_str()).collect();
        println!("{}：全部 {} 檔，整檔沒有的 {} 檔 {none:?}", topic.name, all.len(), none.len());
        collect(db, &data, threads, &days, &topic.clues, |s, inp, t| {
            let volume: HashMap<NaiveDate, f64> = inp.bars.iter().map(|b| (b.date, b.volume as f64)).collect();
            let volume: Vec<Option<f64>> = days.iter().map(|d| volume.get(d).copied().filter(|v| *v > 0.0)).collect();
            let mut one = all[s].clone();
            if let Some(t) = t {
                one[t + 1..].fill(None);
            }
            queue::columns(&one, &volume, &stock::adjust(&days, inp).daily_return)
        })?
    } else {
        let all: Vec<Option<Views>> = data.sids.iter().map(|s| std::fs::read(raw.join(format!("{s}.json"))).ok().map(|b| Views::read(&b)).transpose().map(Option::flatten)).collect::<Result<_>>()?;
        println!("{}：{} 檔有（全部 {} 檔）", topic.name, all.iter().flatten().count(), all.len());
        collect(db, &data, threads, &days, &topic.clues, |s, inp, t| {
            let seen = all[s].as_ref().map(|v| t.map_or_else(|| v.clone(), |t| v.until(days[t] - VIEWS_LATE)));
            view_columns(seen.as_ref(), &days, &traded(inp, |b| b.0))
        })?
    };
    let wide = [wide_rank(&data, work, "early")?, wide_rank(&data, work, "final")?];
    let year = |i: usize| data.days[data.rows[i].day as usize].year();
    let rows: Vec<usize> = (0..data.rows.len()).filter(|&i| year(i) >= topic.since && wide[usize::from(year(i) >= 2016)][i] > 0).collect();
    let mut have: BTreeMap<i32, (f64, [f64; N])> = BTreeMap::new();
    for &i in &rows {
        let e = have.entry(year(i)).or_insert((0.0, [0.0; N]));
        e.0 += 1.0;
        (0..N).filter(|&c| !x[i * N + c].is_nan()).for_each(|c| e.1[c] += 1.0);
    }
    for (y, (n, v)) in &have {
        println!("  {y}：有數字的比例 {}", v.map(|v| format!("{:.0}%", 100.0 * v / n)).join("、"));
    }
    // 整檔沒有資料的：零股是當時上櫃的，那天就知道；瀏覽次數會洩漏，第二步借別檔的。這裡看的是有資料的股票裡，哪些線索的缺值和後來的事有關
    let none = |i: usize| (0..N).all(|c| x[i * N + c].is_nan());
    for (what, name, gap, lost) in telling(db, &data, &rows, &topic.clues, |i, c| x[i * N + c].is_nan() && !none(i))? {
        if gap.abs() >= 0.05 {
            println!("  {name}：{what}的和其他的差 {:.1} 點（其他的缺 {lost} 列）", gap * 100.0);
        }
        ensure!(gap.abs() < 0.2, "{name} 缺不缺會洩漏後來的事");
    }
    percentiles(&data, N, &mut x);
    let save = |name: String, x: &[f32]| std::fs::write(work.join(name), x.iter().flat_map(|v| if v.is_nan() { 0.0f32 } else { *v }.to_le_bytes()).collect::<Vec<u8>>());
    save(topic.file(), &x)?;
    if topic.borrow {
        let n = borrow(&data, &mut x);
        println!("  沒有資料、借別檔的：{n} 列（全部 {} 列）", data.rows.len());
        save(topic.second_file(), &x)?;
    }
    Ok(())
}

/// 整列都沒有的，8 個一起借同一天另一檔的：每一檔照自己固定的亂數順序，借當天第一個有的。那天誰都沒有就不動。回傳借了幾列
fn borrow(data: &Dataset, x: &mut [f32]) -> usize {
    let turn = |a: u32, b: u32| fincial_nn::Rng::new((u64::from(a) << 32 | u64::from(b)) + 1).next_u64();
    let mut n = 0;
    for d in by_day(&data.rows) {
        let (have, none): (Vec<usize>, Vec<usize>) = d.partition(|&i| x[i * N..][..N].iter().any(|v| !v.is_nan()));
        for i in none {
            if let Some(&j) = have.iter().min_by_key(|&&j| turn(data.rows[i].sid, data.rows[j].sid)) {
                x.copy_within(j * N..(j + 1) * N, i * N);
                n += 1;
            }
        }
    }
    n
}

/// 時光機 B 挑出來、現在每晚在用的做法
const NOW: Way = Way { learns: false, round: 5000, many: true, yearly: true };

/// 第一步：每個線索單獨和「答案扣掉現在分數以後剩下的部分」的相關，只看 2019 年以前
pub fn first(topic: &Topic, work: &Path, dir: &Path, threads: usize) -> Result<()> {
    let out = dir.join(topic.first_result());
    ensure!(!out.exists(), "{} 已經有了：只算一次", out.display());
    let t0 = Instant::now();
    let Setup { data, stuff, dates, mut base, .. } = setup(work)?;
    let rel: Vec<f32> = data.rows.iter().map(|r| r.rel).collect();
    let look = topic.first_quarters();
    let until = look.end;
    let dates: Vec<_> = dates.into_iter().filter(|d| quarter(d.0) < until).collect();
    // 現在的分數：核心 AI ＋ 自己寫的公式，一季一季走出來的
    let a = Arena::new(&data, &stuff, &dates, &base, &rel, None);
    let walks = Walks::run(&a, &minds(&[NOW]), threads, until)?;
    println!("[{:>4.0}s] 走完現在的做法", t0.elapsed().as_secs_f64());
    base.fill(f64::NAN);
    for d in a.days.iter().filter(|d| look.contains(&quarter(d.date))) {
        let mut v = walks.before_flat(&a, d, NOW);
        standardize(&mut v, std::slice::from_ref(&(0..d.rows.len())));
        d.rows.iter().zip(v).for_each(|(&i, v)| base[i as usize] = v);
    }
    drop((a, walks));
    let stuff = stuff.only(&topic.clues, &std::fs::read(work.join(topic.file())).context("先算線索")?)?;
    let dates: Vec<_> = dates.into_iter().filter(|d| look.contains(&quarter(d.0))).collect();
    let a = Arena::new(&data, &stuff, &dates, &base, &rel, None);
    let need = bar(N);
    let mut buf = a.buffers();
    let mut rows = Vec::new();
    for (c, name) in topic.clues.iter().enumerate() {
        let g = a.grade(&Formula { a: (c as u16, 0), op: 0, b: (0, 0), cond: 0 }, &mut buf)[0];
        let q: Vec<f64> = (0..Q).filter(|&q| g[q].is_finite()).map(|q| f64::from(g[q])).collect();
        let t = t_stat(&q);
        println!("  {name}：{:+.4}（t {t:+.2}，{} 季）", mean(q.iter().copied()), q.len());
        rows.push(json!({ "clue": name, "mean": mean(q.iter().copied()), "t": t, "quarters": q.len() }));
    }
    let best = rows.iter().map(|r| r["t"].as_f64().unwrap_or(0.0).abs()).fold(0.0, f64::max);
    println!("最大的 t 是 {best:.2}（要 {need:.2}）→ {}", if best >= need { "可以正式考" } else { "到此為止，2020 年以後不看" });
    let v = json!({ "plan": "docs/preregistration/stock_more_data.md", "data": topic.name, "step": 1, "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "years": topic.first_years(), "clues": rows, "need": need, "passed": best >= need });
    Ok(std::fs::write(out, serde_json::to_string_pretty(&v)?)?)
}

/// 第二步的做法：和現在每晚用的一樣，只是一季想 2,000 個、每個至少用到一個新線索
const NEW: Way = Way { learns: false, round: 2000, many: true, yearly: true };

fn january(y: i32) -> usize {
    quarter(NaiveDate::from_ymd_opt(y, 1, 1).expect("日期"))
}

/// 考第二步要的東西：現在的分數（核心 AI ＋ 它自己寫的公式）、原本的 384 個線索加上 8 個新的
struct Ready {
    data: Dataset,
    stuff: Stuff,
    new: Vec<u16>,
    /// 每一列的新線索（沒有的是 0）
    fresh: Vec<i16>,
    write: i32,
    dates: Vec<(NaiveDate, Vec<u32>)>,
    base: Vec<f64>,
    beyond: Vec<(NaiveDate, Vec<u32>)>,
    beyond_base: Vec<f64>,
}

/// `now`：現在的分數怎麼來；`answers`：答案；`until`：走到哪一季；`known`：這天以後才知道的答案當作沒有
fn ready(topic: &Topic, work: &Path, threads: usize, now: Way, answers: impl Fn(&Dataset) -> Vec<f32>, until: usize, known: Option<NaiveDate>) -> Result<Ready> {
    let Setup { data, stuff, dates, base, beyond, beyond_base } = setup(work)?;
    let rel = answers(&data);
    let (mut main, mut far) = (vec![f64::NAN; data.rows.len()], vec![f64::NAN; data.rows.len()]);
    let last = {
        let a = Arena::new(&data, &stuff, &dates, &base, &rel, known);
        let w = Walks::run(&a, &minds(&[now]), threads, until)?;
        let fill = |out: &mut Vec<f64>, a: &Arena, days: &[Asked]| {
            for d in days.iter().filter(|d| d.date.year() >= topic.since && quarter(d.date) < until) {
                let mut v = w.before_flat(a, d, now);
                standardize(&mut v, std::slice::from_ref(&(0..d.rows.len())));
                d.rows.iter().zip(v).for_each(|(&i, v)| out[i as usize] = v);
            }
        };
        fill(&mut main, &a, &a.days);
        fill(&mut far, &Arena::bare(&data, &stuff), &asked(&data, &beyond, &beyond_base));
        w.last(now, &stuff.names)
    };
    // 現在的分數一定要就是時光機 B 考過的那一套
    if now == NOW && until == Q && known.is_none() && rel.iter().zip(&data.rows).all(|(a, r)| a.to_bits() == r.rel.to_bits()) {
        let exam: Value = serde_json::from_str(&std::fs::read_to_string(think::OUT)?)?;
        ensure!(serde_json::to_value(&last)? == exam["last"], "走出來的公式和時光機 B 記下的不一樣");
        println!("現在的分數：最後一季的 5 × 50 個公式和時光機 B 記下的一模一樣");
    }
    let raw = std::fs::read(work.join(topic.second_file())).context("先算線索")?;
    ensure!(raw.len() == 4 * N * data.rows.len(), "{} 和資料對不起來", topic.second_file());
    let fresh: Vec<i16> = raw.chunks_exact(4).map(|v| (f32::from_le_bytes(v.try_into().expect("4 個位元組")) * PACK).round().clamp(-32000.0, 32000.0) as i16).collect();
    let (mut stuff, new) = stuff.with(&topic.clues);
    stuff.put(&new, |i, k| fresh[i * N + k]);
    let keep = |v: Vec<(NaiveDate, Vec<u32>)>, from: i32| -> Vec<_> { v.into_iter().filter(|d| d.0.year() >= from && quarter(d.0) < until).collect() };
    Ok(Ready { dates: keep(dates, topic.since), beyond: keep(beyond, topic.beyond), data, stuff, new, fresh, write: topic.write, base: main, beyond_base: far })
}

/// 假的：每一檔的新線索從頭到尾換成另一檔的（那天沒有那一檔就放中間）
fn someone_else(data: &Dataset, fresh: &[i16], seed: u64) -> Vec<i16> {
    let mut rng = fincial_nn::Rng::new(seed);
    let mut to: Vec<u32> = (0..data.sids.len() as u32).collect();
    (1..to.len()).rev().for_each(|k| to.swap(k, Formula::pick(&mut rng, k + 1)));
    let mut out = vec![0i16; fresh.len()];
    for d in by_day(&data.rows) {
        let have: HashMap<u32, usize> = d.clone().map(|i| (data.rows[i].sid, i)).collect();
        for i in d {
            if let Some(&j) = have.get(&to[data.rows[i].sid as usize]) {
                out[i * N..][..N].copy_from_slice(&fresh[j * N..][..N]);
            }
        }
    }
    out
}

/// 寫新公式、照日期走一遍：每天新的分數、現在的分數（從開始寫的那年起），和走出來的公式
fn second_layer<'a>(r: &'a Ready, rel: &[f32], threads: usize, until: usize, known: Option<NaiveDate>) -> Result<(Arena<'a>, Walks, usize)> {
    let a = Arena::new(&r.data, &r.stuff, &r.dates, &r.base, rel, known);
    let w = Walks::along(&a, &minds(&[NEW]), threads, until, Route { start: january(r.write), must: &r.new })?;
    let k = a.days.partition_point(|d| d.date.year() < r.write);
    Ok((a, w, k))
}

/// 檢查第二步的程式（不看真的成績）：一、刪掉某年以後才知道的答案重走，以前的分數一個都不能變；二、假答案的進步在 0 附近
pub fn check(topic: &Topic, work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let cut = NaiveDate::from_ymd_opt(topic.cut, 1, 1).expect("日期");
    let until = january(topic.cut) + 1;
    let small = Way { round: 500, ..NOW };
    let real = |d: &Dataset| -> Vec<f32> { d.rows.iter().map(|r| r.rel).collect() };
    let run = |known: Option<NaiveDate>| -> Result<Vec<Vec<f64>>> {
        let r = ready(topic, work, threads, small, real, until, known)?;
        let (a, w, k) = second_layer(&r, &real(&r.data), threads, until, known)?;
        w.scores(&a, &a.days[k..], NEW, threads)
    };
    let (a, b) = (run(None)?, run(Some(cut))?);
    let (all, same) = (a.iter().flatten().count(), a.iter().flatten().zip(b.iter().flatten()).filter(|(x, y)| x.to_bits() == y.to_bits()).count());
    println!("[{:>4.0}s] 刪掉 {} 年以後才知道的答案重走：{all} 個分數，一模一樣的 {same} 個 → {}", t0.elapsed().as_secs_f64(), topic.cut, if same == all { "沒有偷看" } else { "偷看了" });
    ensure!(same == all && all > 0, "會偷看未來");
    let mut ts = Vec::new();
    for seed in 1..=6 {
        let fake = |d: &Dataset| newdata::swapped_often(d, 100 + seed);
        let r = ready(topic, work, threads, small, fake, Q, None)?;
        let rel = fake(&r.data);
        let (a, w, k) = second_layer(&r, &rel, threads, Q, None)?;
        let old: Vec<Vec<f64>> = a.days[k..].iter().map(|d| a.say(d, &[], &[])).collect();
        let q = quarters(&gain(&compare(&rel, &a.days[k..], &w.scores(&a, &a.days[k..], NEW, threads)?, &old), topic.write..2027));
        println!("[{:>4.0}s] 假答案第 {seed} 次：多 {:+.4}（t {:+.2}）", t0.elapsed().as_secs_f64(), mean(q.iter().copied()), or_zero(t_stat(&q)));
        ts.push(or_zero(t_stat(&q)));
    }
    let z = mean(ts.iter().copied()) * (ts.len() as f64).sqrt();
    println!("假答案：t 平均 {:+.2}，合起來 {z:+.2}（要在 ±2 以內）", mean(ts.iter().copied()));
    ensure!(z.abs() <= 2.0, "假答案也會進步，程式有問題");
    println!("檢查全部通過");
    Ok(())
}

/// 第二步：正式考試，只算一次。`dir`：帳本和結果放的資料夾
pub fn exam(topic: &Topic, work: &Path, dir: &Path, threads: usize) -> Result<()> {
    let out = dir.join(topic.result);
    ensure!(!out.exists(), "{} 已經有了：只算一次", out.display());
    let first: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(topic.first_result())).context("先做第一步")?)?;
    ensure!(first["passed"] == true, "第一步沒過，不能考第二步");
    let ledger = trials::load(dir);
    let nth = ledger.iter().filter(|t| t.core == trials::STOCK && t.kind == "檢驗").count() + 1;
    let need = bar(nth);
    let t0 = Instant::now();
    let mut r = ready(topic, work, threads, NOW, |d| d.rows.iter().map(|r| r.rel).collect(), Q, None)?;
    let rel: Vec<f32> = r.data.rows.iter().map(|r| r.rel).collect();
    println!("[{:>4.0}s] 現在的分數走完了；個股第 {nth} 次考試，t 要 {need:.2}", t0.elapsed().as_secs_f64());
    let (main, far, lists, last) = {
        let (a, w, k) = second_layer(&r, &rel, threads, Q, None)?;
        let days = &a.days[k..];
        let old: Vec<Vec<f64>> = days.iter().map(|d| a.say(d, &[], &[])).collect();
        let new = w.scores(&a, days, NEW, threads)?;
        let main = compare(&rel, days, &new, &old);
        println!("[{:>4.0}s] 新公式走完了", t0.elapsed().as_secs_f64());
        // 新考場：公式在主考場學的，拿去排沒考過的股票
        let b = Arena::bare(&r.data, &r.stuff);
        let others = asked(&r.data, &r.beyond, &r.beyond_base);
        let plain: Vec<Vec<f64>> = others.iter().map(|d| b.say(d, &[], &[])).collect();
        let far = compare(&rel, &others, &w.scores(&b, &others, NEW, threads)?, &plain);
        // 名單
        let mut full = [vec![f64::NAN; r.data.rows.len()], vec![f64::NAN; r.data.rows.len()]];
        for (d, (n, o)) in days.iter().zip(new.iter().zip(&old)) {
            d.rows.iter().zip(n.iter().zip(o)).for_each(|(&i, (n, o))| (full[0][i as usize], full[1][i as usize]) = (*o, *n));
        }
        let pairs: Vec<_> = days
            .iter()
            .filter(|d| d.date.year() >= 2020)
            .filter_map(|d| {
                let l = (d.date, d.rows.iter().map(|&i| i as usize).collect::<Vec<usize>>());
                Some((d.date, marks(&ones(&r.data, &l, &full[0]))?, marks(&ones(&r.data, &l, &full[1]))?))
            })
            .collect();
        (main, far, widen(&pairs), w.last(NEW, &r.stuff.names))
    };
    let (early, late, far) = (verdict(&gain(&main, topic.write..2020)), verdict(&gain(&main, 2020..2027)), verdict(&gain(&far, topic.beyond..2027)));
    let say = |name: &str, v: &Value| println!("{name}：{:+.4}（t {:+.2}）", num(v, "quarterly"), num(v, "t"));
    say(&format!("{}–2019 年（只是參考）", topic.write), &early);
    say("主考場 2020–2026 年", &late);
    say(&format!("新考場 {}–2026 年", topic.beyond), &far);
    let hit = (num(&lists["up_top"], "mean") + num(&lists["up_bottom"], "mean")) / 2.0;
    println!("名單兩邊平均 {:+.2} 個百分點", 100.0 * hit);
    // 假的：新線索從頭到尾換成另一檔的
    let mut fakes = Vec::new();
    for seed in 1..=FAKES {
        let fake = someone_else(&r.data, &r.fresh, seed);
        let new = r.new.clone();
        r.stuff.put(&new, |i, k| fake[i * N + k]);
        let (a, w, k) = second_layer(&r, &rel, threads, Q, None)?;
        let old: Vec<Vec<f64>> = a.days[k..].iter().map(|d| a.say(d, &[], &[])).collect();
        let v = verdict(&gain(&compare(&rel, &a.days[k..], &w.scores(&a, &a.days[k..], NEW, threads)?, &old), 2020..2027));
        println!("[{:>4.0}s] 假的第 {seed} 次：{:+.4}（t {:+.2}）", t0.elapsed().as_secs_f64(), num(&v, "quarterly"), num(&v, "t"));
        fakes.push(json!({ "quarterly": v["quarterly"], "t": or_zero(num(&v, "t")) }));
    }
    let t = num(&late, "t");
    let worst = fakes.iter().map(|f| num(f, "t")).fold(f64::NEG_INFINITY, f64::max);
    let gates = [num(&late, "quarterly") > 0.0 && t >= need, t > worst, num(&far, "quarterly") >= 0.0, hit >= -0.005];
    let passed = gates.iter().all(|g| *g);
    println!("四關 {gates:?} → {}", if passed { "過了" } else { "沒過" });
    let at = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
    let v = json!({
        "plan": "docs/preregistration/stock_more_data.md", "data": topic.name, "step": 2, "made": at, "nth": nth, "need": need, "before_2020": early, "main": late, "beyond": far, "lists": lists, "hit": hit,
        "fakes": fakes, "gates": gates, "passed": passed, "last": last, "seconds": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    trials::append(dir, &Trial {
        at,
        core: trials::STOCK.into(),
        exam: format!("多一種新資料：{}", topic.name),
        kind: "檢驗".into(),
        what: format!("在現在的分數上，每季寫 2,000 個至少用到一個{}線索的公式，最好的 50 個平均", topic.name),
        tried: 1,
        diff: Some(num(&late, "quarterly")),
        t: Some(t),
        bar: Some(need),
        fake_t: Some(worst),
        passed,
        note: format!("名單兩邊平均 {:+.2} 個百分點；新考場 {:+.4}", 100.0 * hit, num(&far, "quarterly")),
        late: false,
    })
}

#[cfg(test)]
mod tests {
    use fincial_app::stockrank::data::Row;

    use super::*;

    #[test]
    fn eight_clues_from_odd_lots() {
        let n = 80;
        let day = |amount: f64, trades: f64, bid: f64| Some(Odd { amount, trades, price: Some(50.5), bid, ask: 99.0 });
        // 前 75 天每天 1,000 元、10 筆；最後 5 天 3,000 元、15 筆，排隊要買的變多
        let odd: Vec<Option<Odd>> = (0..n).map(|t| if t < 75 { day(1000.0, 10.0, 99.0) } else { day(3000.0, 15.0, 399.0) }).collect();
        let c = columns(&odd, &vec![Some(100_000.0); n], &vec![Some(50.0); n]);
        assert_eq!(c.len(), N);
        let at = |k: usize| c[k][n - 1].unwrap();
        assert!((at(0) - 0.015).abs() < 1e-12, "20 天裡 15 天 1%、5 天 3%");
        let sixty: f64 = (55.0 * 1000.0 + 5.0 * 3000.0) / 60.0;
        assert!((at(1) - (3000.0 / sixty).ln()).abs() < 1e-12);
        assert!((at(2) - 30_000.0 / 225.0).abs() < 1e-9);
        assert!((at(4) - 4.0f64.ln()).abs() < 1e-12 && (at(5) - 4.0f64.ln() / 4.0).abs() < 1e-12);
        assert!((at(6) - 0.01).abs() < 1e-12);
        assert!((at(7) - (15.0 / ((55.0 * 10.0 + 5.0 * 15.0) / 60.0f64)).ln()).abs() < 1e-12);
        assert!(c[1][58].is_none() && c[1][59].is_some(), "60 天才夠");
        // 只用當天以前的，後面怎麼變都一樣
        let mut later = odd.clone();
        later[71..].fill(None);
        let d = columns(&later, &vec![Some(100_000.0); n], &vec![Some(50.0); n]);
        assert!((0..N).all(|k| c[k][70] == d[k][70]));
        // 缺太多天就不算
        let mut gaps = odd;
        gaps[70..75].fill(None);
        assert!(columns(&gaps, &vec![Some(100_000.0); n], &vec![Some(50.0); n])[0][n - 1].is_none());
    }

    #[test]
    fn eight_clues_from_page_views() {
        let from: NaiveDate = "2015-07-01".parse().unwrap();
        // 每天 10 次，最後一週（到第 899 天）每天 30 次
        let n: Vec<f64> = (0..900).map(|k| if k < 893 { 10.0 } else { 30.0 }).collect();
        let v = Views { from, n };
        // 交易日：平日，最後一天剛好看得到第 899 天的次數
        let last = from + Days::new(899) + VIEWS_LATE;
        let days: Vec<NaiveDate> = (0..700).rev().map(|k| last - Days::new(k)).filter(|d| *d == last || !matches!(d.weekday(), Weekday::Sat | Weekday::Sun)).collect();
        let money = vec![Some(1e6); days.len()];
        let c = view_columns(Some(&v), &days, &money);
        let at = |k: usize| c[k].last().unwrap().unwrap();
        let near = |a: f64, b: f64| (a - b).abs() < 1e-12;
        let (m28, m91, m364): (f64, f64, f64) = ((210.0 + 210.0) / 28.0, (840.0 + 210.0) / 91.0, (3570.0 + 210.0) / 364.0);
        assert!(near(at(0), (31.0f64 / (m91 + 1.0)).ln()));
        assert!(near(at(1), ((m28 + 1.0) / (m364 + 1.0)).ln()));
        assert!(near(at(2), ((m28 + 1.0) / 11.0).ln()), "去年那 28 天每天 10 次");
        assert!(near(at(3), (31.0f64 / 11.0).ln()), "中位數還是 10");
        assert!(near(at(4), 0.0), "現在就是最熱的一週");
        assert!(near(at(5), (m91 + 1.0).ln() - 1e6f64.ln()));
        assert!(at(6) > 0.4 && at(7).abs() < 0.2);
        // 晚兩天才看得到：前一個交易日還看不到最後那天
        assert!(c[0][days.len() - 2].unwrap() < at(0));
        // 只用到 T−2：後面怎麼變都一樣
        let t = days.len() - 40;
        let past = view_columns(Some(&v.until(days[t] - VIEWS_LATE)), &days, &money);
        assert!((0..N).all(|k| c[k][t].map(f64::to_bits) == past[k][t].map(f64::to_bits)));
        assert!((0..N).all(|k| past[k][t + 3].is_none()), "還沒公布的日子沒有數字");
        // 太少人看的、沒有條目的
        assert!(view_columns(Some(&Views { from, n: vec![1.0; 900] }), &days, &money).iter().all(|c| c.iter().all(Option::is_none)));
        assert!(view_columns(None, &days, &money).iter().all(|c| c.len() == days.len() && c.iter().all(Option::is_none)));
        let read = Views::read(br#"{"title":"x","views":{"20150703":7,"20150701":5}}"#).unwrap().unwrap();
        assert_eq!(read, Views { from, n: vec![5.0, 0.0, 7.0] });
        assert!(Views::read(br#"{"title":"x","views":{}}"#).unwrap().is_none());
    }

    #[test]
    fn stocks_without_data_borrow_all_eight_from_the_same_stock() {
        let row = |day: u32, sid: u32| Row { day, sid, liq: 1, panel: true, known: None, m: 0.1, ret: f32::NAN, rel: f32::NAN, open: f32::NAN };
        let date = |k: u32| NaiveDate::from_ymd_opt(2020, 1, 1 + k).unwrap();
        let rows: Vec<Row> = (0..3).flat_map(|d| (0..6).map(move |s| row(d, s))).collect();
        let data = Dataset { days: (0..3).map(date).collect(), sids: (0..6).map(|s| s.to_string()).collect(), entry: vec![date(0); 6], rows, shape: Vec::new(), x: Vec::new() };
        // 0、1、2 有；3 只有一半；4、5 沒有。第三天誰都沒有
        let mut x: Vec<f32> = data.rows.iter().flat_map(|r| (0..N).map(move |k| if r.day == 2 || r.sid > 3 || (r.sid == 3 && k > 3) { f32::NAN } else { (r.day * 100 + r.sid * 10) as f32 + k as f32 })).collect();
        let before = x.clone();
        assert_eq!(borrow(&data, &mut x), 4);
        let of = |x: &[f32], d: usize, s: usize| x[(d * 6 + s) * N..][..N].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for d in 0..2 {
            (0..4).for_each(|s| assert_eq!(of(&x, d, s), of(&before, d, s), "有的不動，缺一部分的也不借"));
        }
        for s in 4..6 {
            let from = |d: usize| (0..4).find(|&j| of(&x, d, s) == of(&before, d, j)).expect("8 個都是同一檔的");
            assert_eq!(from(0), from(1), "固定借同一檔");
        }
        assert!(x[12 * N..].iter().all(|v| v.is_nan()));
    }

    #[test]
    fn dates_of_the_two_steps() {
        assert_eq!((ODD.first_quarters().len(), WIKI.first_quarters().len()), (24, 14));
        assert_eq!((ODD.first_years().as_str(), WIKI.first_years().as_str()), ("2014–2019 年", "2016 年第 3 季到 2019 年第 4 季"));
        assert_eq!((ODD.file(), ODD.second_file(), ODD.first_result()), ("odd_clues.bin".into(), "odd_clues.bin".into(), "stock_odd_lots_first.json".into()));
        assert_eq!((WIKI.second_file().as_str(), WIKI.first_result().as_str()), ("wiki_borrowed.bin", "stock_wiki_views_first.json"));
    }

    #[test]
    fn a_fake_gives_every_stock_the_clues_of_one_other_stock_all_the_way() {
        let row = |day: u32, sid: u32| Row { day, sid, liq: 1, panel: true, known: None, m: 0.1, ret: f32::NAN, rel: f32::NAN, open: f32::NAN };
        let date = |k: u32| NaiveDate::from_ymd_opt(2020, 1, 1 + k).unwrap();
        // 三天、五檔；第二天少一檔
        let rows: Vec<Row> = (0..3).flat_map(|d| (0..5).filter(move |s| (d, *s) != (1, 3)).map(move |s| row(d, s))).collect();
        let data = Dataset { days: (0..3).map(date).collect(), sids: (0..5).map(|s| s.to_string()).collect(), entry: vec![date(0); 5], rows, shape: Vec::new(), x: Vec::new() };
        // 第 k 個線索：日子 × 100 ＋ 股票 × 10 ＋ k ＋ 1
        let odd: Vec<i16> = data.rows.iter().flat_map(|r| (0..N as i16).map(move |k| r.day as i16 * 100 + r.sid as i16 * 10 + k + 1)).collect();
        let fake = someone_else(&data, &odd, 7);
        assert_eq!(fake.len(), odd.len());
        let mut to = [None; 5];
        for (i, r) in data.rows.iter().enumerate() {
            let v = &fake[i * N..][..N];
            if v[0] == 0 {
                // 換到的那一檔那天不在：放中間
                assert!(v.iter().all(|x| *x == 0) && r.day == 1);
                continue;
            }
            let from = (v[0] - 1 - r.day as i16 * 100) / 10;
            assert!((0..N as i16).all(|k| v[k as usize] == r.day as i16 * 100 + from * 10 + k + 1), "同一天、同一檔的 8 個一起換");
            assert_eq!(*to[r.sid as usize].get_or_insert(from), from, "從頭到尾換成同一檔");
        }
        let mut all: Vec<i16> = to.iter().flatten().copied().collect();
        all.sort_unstable();
        assert_eq!(all, [0, 1, 2, 3, 4]);
        assert_ne!(fake, someone_else(&data, &odd, 8));
    }

    #[test]
    fn a_file_is_read_by_field_names() {
        let text = r#"{"stat":"OK","fields":["證券代號","證券名稱","成交股數","成交筆數","成交金額","成交價"],"data":[["2330","台積電","118,786","2,069","133,040,320","1,120.00"],["1234","沒成交","0","0","0","--"]]}"#;
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut z, text.as_bytes()).unwrap();
        let v = table(&z.finish().unwrap()).unwrap();
        assert_eq!((v[0].0.as_str(), v[0].1["成交金額"], v[0].1["成交價"]), ("2330", 133_040_320.0, 1120.0));
        assert!(v[1].1.get("成交價").is_none() && v[1].1["成交筆數"] == 0.0);
    }
}

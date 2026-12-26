//! 核心 AI 沒用過的 28 個線索（docs/preregistration/stock_range_300.md 的 B2）：公司多大、多久轉手一次、是開盤前漲還是盤中漲、
//! 一筆成交多大、營收是不是意外地好、法人買了股本的幾成、產業強弱。每一格只用當天（含）以前的資料。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, Months, NaiveDate};
use crate::stockrank::data::{Dataset, Pool, STEP, by_day, calendar, par, percentile};
use fincial_core::decimal;
use fincial_core::tw::limit_ratio;
use fincial_features::ops::{self, Col, mean, sum};
use fincial_features::stock::{self, StockInputs};
use fincial_storage::{SqliteStorage, StockStorage, Storage};

pub const GROUPS: [&str; 7] = ["大小、轉手", "一天之內", "成交的樣子", "漲跌的分布", "營收", "籌碼", "產業"];
pub const N: usize = 28;
/// 線索、屬於哪一組
pub const CLUES: [(&str, usize); N] = [
    ("市值", 0),
    ("周轉率 20 天", 0),
    ("周轉率 250 天", 0),
    ("周轉率 20 天比 250 天", 0),
    ("隔夜漲跌 20 天", 1),
    ("隔夜漲跌 60 天", 1),
    ("盤中漲跌 20 天", 1),
    ("盤中漲跌 60 天", 1),
    ("收盤在當天高低點的哪裡 20 天", 1),
    ("高低點距離 5 天比 60 天", 1),
    ("一筆多少錢 20 天", 2),
    ("一筆多少錢 20 天比 250 天", 2),
    ("上漲日的成交量 20 天", 2),
    ("漲跌 1% 要多少成交 60 天", 2),
    ("漲停減跌停 20 天", 3),
    ("漲跌的偏斜 60 天", 3),
    ("上漲日占幾成 60 天", 3),
    ("今天的漲跌", 3),
    ("三年前到一年前的漲跌", 3),
    ("過去五年同一個時節", 3),
    ("營收年增率的意外", 4),
    ("營收離兩年最高多遠", 4),
    ("營收公布以後比大盤", 4),
    ("外資買超占股本 60 天", 5),
    ("投信買超占股本 60 天", 5),
    ("法人成交占幾成 20 天", 5),
    ("產業 20 天漲跌", 6),
    ("產業 60 天漲跌", 6),
];
/// 最後兩個要和別檔一起算（先放自己的漲跌）
const INDUSTRY: usize = N - 2;
/// 發行股數、月營收最多往回找幾天；同產業至少幾檔
const SHARES_GAP: i64 = 10;
const REVENUE_GAP: i64 = 75;
const MIN_PEERS: usize = 3;
/// 判斷一列的資料齊不齊用的：股數（市值）、月營收（公布以後比大盤）
pub const NEEDED: [usize; 2] = [0, 22];

/// 往回 `n` 天（含當天）有數字的日子交給 `f`；有數字的不到 8 成是缺值
pub fn over(v: &[Option<f64>], n: usize, f: impl Fn(&[f64]) -> f64) -> Col {
    let mut buf = Vec::with_capacity(n);
    (0..v.len())
        .map(|t| {
            let from = (t + 1).checked_sub(n)?;
            buf.clear();
            buf.extend(v[from..=t].iter().flatten());
            (buf.len() * 5 >= n * 4).then(|| f(&buf)).filter(|x| x.is_finite())
        })
        .collect()
}

/// `n` 天的合計相除（兩欄都有數字的日子才算）
pub fn share(a: &[Option<f64>], b: &[Option<f64>], n: usize) -> Col {
    let both = |x: &[Option<f64>], y: &[Option<f64>]| -> Col { x.iter().zip(y).map(|(x, y)| y.and(*x)).collect() };
    ops::zip_with(&over(&both(a, b), n, sum), &over(&both(b, a), n, sum), |a, b| a / b)
}

fn skew(v: &[f64]) -> f64 {
    let m = mean(v);
    let of = |p: i32| v.iter().map(|x| (x - m).powi(p)).sum::<f64>() / v.len() as f64;
    of(3) / of(2).powf(1.5)
}

/// 一檔股票自己的線索（照 [`CLUES`] 的順序，對齊日曆）
pub fn columns(calendar: &[NaiveDate], market: &[Option<f64>], inp: &StockInputs) -> Vec<Col> {
    let adj = stock::adjust(calendar, inp);
    let tr = ops::ffill(&adj.total_return);
    let volume = ops::zero_fill_after_start(&adj.volume);
    let shares = {
        let v: Vec<(NaiveDate, f64)> = inp.shareholding.iter().filter(|s| s.shares_issued > 0).map(|s| (s.date, s.shares_issued as f64)).collect();
        ops::align_asof(calendar, &v, false, SHARES_GAP)
    };
    let per_share = |c: &Col| ops::zip_with(c, &shares, |v, s| v / s);
    let (turn20, turn250) = (per_share(&over(&volume, 20, mean)), per_share(&over(&volume, 250, mean)));

    let before: Col = std::iter::once(None).chain(tr.iter().copied()).take(tr.len()).collect();
    let night = ops::zip_with(&adj.adj_open, &before, |o, p| (o / p).ln());
    let inday = ops::zip_with(&adj.total_return, &adj.adj_open, |c, o| (c / o).ln());
    let spot: Col = (0..tr.len())
        .map(|t| {
            let (c, h, l) = (adj.total_return[t]?, adj.adj_high[t]?, adj.adj_low[t]?);
            Some(if h > l { (c - l) / (h - l) } else { 0.5 })
        })
        .collect();
    let wide = ops::zip_with(&adj.adj_high, &adj.adj_low, |h, l| (h / l).ln());

    let trades = {
        let v: Vec<(NaiveDate, f64)> = inp.bars.iter().filter(|b| b.trades > 0 && !b.is_untraded()).map(|b| (b.date, b.trades as f64)).collect();
        ops::align_exact(calendar, &v)
    };
    let (ticket20, ticket250) = (share(&adj.turnover, &trades, 20), share(&adj.turnover, &trades, 250));
    let r = &adj.daily_return;
    let on_up = ops::zip_with(&adj.volume, r, |v, r| if r > 0.0 { v } else { 0.0 });
    let size = ops::map(r, |r| 100.0 * r.abs());

    let limits: Col = calendar
        .iter()
        .zip(r)
        .map(|(d, r)| {
            // 漲跌停價照檔位取整，離幅度最多差 0.5 個百分點
            let near = decimal::to_f64(limit_ratio(*d)) - 0.005;
            r.map(|r| f64::from(i8::from(r >= near) - i8::from(r <= -near)))
        })
        .collect();
    let long: Col = (0..tr.len())
        .map(|t| {
            let (a, b) = (tr[t.checked_sub(750)?]?, tr[t - 250]?);
            Some(b / a - 1.0)
        })
        .collect();

    let (surprise, from_high, since) = revenue(calendar, market, &tr, inp);
    let mut flows: BTreeMap<NaiveDate, [f64; 3]> = BTreeMap::new();
    for i in &inp.institutional {
        let e = flows.entry(i.date).or_default();
        match i.investor.as_str() {
            "Foreign_Investor" | "Foreign_Dealer_Self" => e[0] += (i.buy - i.sell) as f64,
            "Investment_Trust" => e[1] += (i.buy - i.sell) as f64,
            _ => {}
        }
        e[2] += (i.buy + i.sell) as f64 / 2.0;
    }
    let flow = |k: usize| ops::align_exact(calendar, &flows.iter().map(|(d, v)| (*d, v[k])).collect::<Vec<_>>());

    vec![
        ops::map(&ops::zip_with(&ops::ffill(&adj.close), &shares, |c, s| c * s), f64::ln),
        turn20.clone(),
        turn250.clone(),
        ops::zip_with(&turn20, &turn250, |a, b| a / b),
        over(&night, 20, sum),
        over(&night, 60, sum),
        over(&inday, 20, sum),
        over(&inday, 60, sum),
        over(&spot, 20, mean),
        ops::zip_with(&over(&wide, 5, mean), &over(&wide, 60, mean), |a, b| a / b),
        ops::map(&ticket20, f64::ln),
        ops::zip_with(&ticket20, &ticket250, |a, b| a / b),
        share(&on_up, &adj.volume, 20),
        ops::map(&share(&adj.turnover, &size, 60), f64::ln),
        over(&limits, 20, sum),
        over(r, 60, skew),
        over(r, 60, |v| v.iter().filter(|x| **x > 0.0).count() as f64 / v.len() as f64),
        r.clone(),
        long,
        season(calendar, &tr),
        surprise,
        from_high,
        since,
        per_share(&over(&flow(0), 60, sum)),
        per_share(&over(&flow(1), 60, sum)),
        share(&flow(2), &adj.volume, 20),
        ops::pct_change(&tr, 20),
        ops::pct_change(&tr, 60),
    ]
}

/// 過去五年，同一個日期之後 20 個交易日的漲跌平均（至少三年有）
fn season(calendar: &[NaiveDate], tr: &[Option<f64>]) -> Col {
    calendar
        .iter()
        .map(|day| {
            let v: Vec<f64> = (1..=5)
                .filter_map(|k| {
                    let then = day.checked_sub_months(Months::new(12 * k))?;
                    let i = calendar.partition_point(|d| *d < then);
                    Some((tr.get(i + 20).copied().flatten()? / tr[i]?).ln())
                })
                .collect();
            (v.len() >= 3).then(|| mean(&v))
        })
        .collect()
}

/// 最新一次公布的月營收：年增率比過去 12 個月的平均多幾個標準差、離兩年最高多遠；公布以後比大盤多漲多少
fn revenue(calendar: &[NaiveDate], market: &[Option<f64>], tr: &[Option<f64>], inp: &StockInputs) -> (Col, Col, Col) {
    let id = |year: i32, month: u32| year * 12 + month as i32;
    let of: HashMap<i32, f64> = inp.revenue.iter().filter(|r| r.revenue > 0).map(|r| (id(r.year, r.month), r.revenue as f64)).collect();
    let yoy = |m: i32| Some(of.get(&m)? / of.get(&(m - 12))? - 1.0);
    // 公布日 → 那天公布的最新月份（照公布日排）
    let mut out: BTreeMap<NaiveDate, i32> = BTreeMap::new();
    for r in &inp.revenue {
        let e = out.entry(r.published).or_insert(i32::MIN);
        *e = (*e).max(id(r.year, r.month));
    }
    let col = |f: &dyn Fn(i32) -> Option<f64>| {
        let v: Vec<(NaiveDate, f64)> = out.iter().filter_map(|(d, m)| Some((*d, f(*m).filter(|x| x.is_finite())?))).collect();
        ops::align_asof(calendar, &v, false, REVENUE_GAP)
    };
    let surprise = col(&|m| {
        let past: Vec<f64> = (1..=12).filter_map(|k| yoy(m - k)).collect();
        (past.len() >= 8).then_some(())?;
        Some((yoy(m)? - mean(&past)) / ops::std(&past).max(0.05))
    });
    let from_high = col(&|m| {
        let past: Vec<f64> = (0..24).filter_map(|k| of.get(&(m - k)).copied()).collect();
        (past.len() >= 18).then_some(())?;
        Some(of.get(&m)? / ops::max(&past) - 1.0)
    });
    let index: Vec<f64> = market
        .iter()
        .scan(0.0, |s, r| {
            *s += r.unwrap_or(0.0).ln_1p();
            Some(*s)
        })
        .collect();
    let dates: Vec<NaiveDate> = out.into_keys().collect();
    let since = calendar
        .iter()
        .enumerate()
        .map(|(t, day)| {
            let p = dates[..dates.partition_point(|d| *d <= *day)].last()?;
            // 公布日（或之後第一個交易日）的前一天收盤算起
            let from = calendar.partition_point(|d| *d < *p).checked_sub(1)?;
            ((*day - *p).num_days() <= REVENUE_GAP).then_some(())?;
            Some((tr[t]? / tr[from]?).ln() - (index[t] - index[from]))
        })
        .collect();
    (surprise, from_high, since)
}

/// 每一檔的產業（和個股面板相同的挑法）
pub fn industries(store: &SqliteStorage) -> Result<HashMap<String, String>> {
    let pick = |v: &[String]| v.iter().find(|i| !["電子工業", "Index", "ETF"].contains(&i.as_str())).or(v.first()).cloned();
    Ok(store.securities()?.into_iter().filter_map(|s| Some((s.stock_id.clone(), pick(&s.industries)?))).collect())
}

fn median(mut v: Vec<f32>) -> f32 {
    v.sort_by(f32::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// 最後兩欄換成「同產業的中位數 − 全部的中位數」（都只看候選池裡的）
pub fn industry(data: &Dataset, of: &HashMap<String, String>, x: &mut [f32]) {
    for d in by_day(&data.rows) {
        for c in INDUSTRY..N {
            let mut peers: HashMap<&str, Vec<f32>> = HashMap::new();
            let mut all = Vec::new();
            let name = |i: usize| of.get(&data.sids[data.rows[i].sid as usize]).map(String::as_str);
            for i in d.clone().filter(|&i| data.rows[i].hot() && !x[i * N + c].is_nan()) {
                all.push(x[i * N + c]);
                if let Some(n) = name(i) {
                    peers.entry(n).or_default().push(x[i * N + c]);
                }
            }
            let middle = if all.is_empty() { f32::NAN } else { median(all) };
            let of: HashMap<&str, f32> = peers.into_iter().filter(|(_, v)| v.len() >= MIN_PEERS).map(|(k, v)| (k, median(v) - middle)).collect();
            for i in d.clone() {
                x[i * N + c] = name(i).and_then(|n| of.get(n)).copied().unwrap_or(f32::NAN);
            }
        }
    }
}

/// 每一列的 28 個線索，換成在當天候選池裡排第幾百分位（缺值是 NaN）；順便每檔挑兩天檢查有沒有用到之後的資料
pub fn build(db: &Path, data: &Dataset, threads: usize) -> Result<Vec<f32>> {
    let store = SqliteStorage::open(db)?;
    let (calendar, market) = calendar(&store)?;
    let names: Vec<&str> = CLUES.iter().map(|c| c.0).collect();
    let mut x = collect(db, data, threads, &calendar, &names, |_, inp, until| match until {
        None => columns(&calendar, &market, inp),
        Some(t) => columns(&calendar, &known(&market, t), inp),
    })?;
    industry(data, &industries(&store)?, &mut x);
    percentiles(data, N, &mut x);
    Ok(x)
}

/// 只留第 `t` 天（含）以前的
pub fn known(v: &[Option<f64>], t: usize) -> Col {
    v.iter().enumerate().map(|(i, v)| v.filter(|_| i <= t)).collect()
}

/// 每個例子是日曆的第幾天
pub fn places(data: &Dataset, calendar: &[NaiveDate]) -> Result<Vec<usize>> {
    data.days.iter().map(|d| calendar.binary_search(d).ok().with_context(|| format!("{d} 不是交易日"))).collect()
}

/// 一檔一檔算自己的線索，放到每一列（沒有的是 NaN）。`columns(第幾檔, 資料, None)` 用全部的資料算；
/// 每一檔再挑兩天，`columns(第幾檔, 只到第 t 天的資料, Some(t))` 重算那一天，要一模一樣
pub fn collect(db: &Path, data: &Dataset, threads: usize, calendar: &[NaiveDate], names: &[&str], columns: impl Fn(usize, &StockInputs, Option<usize>) -> Vec<Col> + Sync) -> Result<Vec<f32>> {
    let n = names.len();
    let at = places(data, calendar)?;
    let mut rows: Vec<Vec<u32>> = vec![Vec::new(); data.sids.len()];
    data.rows.iter().enumerate().for_each(|(i, r)| rows[r.sid as usize].push(i as u32));
    let who: Vec<usize> = (0..data.sids.len()).collect();
    let got: Vec<(Vec<f32>, usize, Vec<String>)> = par(threads, &who, || Ok(SqliteStorage::open(db)?), |store, &s| {
        let inp = StockInputs::load(store, &data.sids[s])?;
        let cols = columns(s, &inp, None);
        ensure!(cols.len() == n, "線索的數目不對");
        let value = |cols: &[Col], c: usize, t: usize| cols[c][t].map_or(f32::NAN, |v| v as f32);
        let x = rows[s].iter().flat_map(|&i| (0..n).map(|c| value(&cols, c, at[data.rows[i as usize].day as usize])).collect::<Vec<f32>>()).collect();
        // 每一檔挑兩天，只用那天以前的資料再算一次
        let (mut checked, mut bad) = (0, Vec::new());
        for k in [rows[s].len() / 3, rows[s].len() * 9 / 10] {
            let Some(&i) = rows[s].get(k) else { continue };
            let t = at[data.rows[i as usize].day as usize];
            let past = columns(s, &inp.as_of(calendar[t]), Some(t));
            for c in 0..n {
                let (a, b) = (value(&cols, c, t), value(&past, c, t));
                checked += 1;
                if a.to_bits() != b.to_bits() && !(a.is_nan() && b.is_nan()) {
                    bad.push(format!("{} {} {}：{a} 對 {b}", data.sids[s], calendar[t], names[c]));
                }
            }
        }
        Ok((x, checked, bad))
    })?;
    let bad: Vec<&String> = got.iter().flat_map(|g| &g.2).collect();
    println!("只用當天以前的資料重算 {} 格，不一樣的 {} 格 {:?}", got.iter().map(|g| g.1).sum::<usize>(), bad.len(), &bad[..bad.len().min(8)]);
    ensure!(bad.is_empty(), "有線索用到之後的資料");
    let mut x = vec![f32::NAN; data.rows.len() * n];
    for (s, (v, _, _)) in got.iter().enumerate() {
        for (&i, v) in rows[s].iter().zip(v.chunks_exact(n)) {
            x[i as usize * n..][..n].copy_from_slice(v);
        }
    }
    Ok(x)
}

/// 每一欄換成在當天候選池裡排第幾百分位（缺值照樣是 NaN）
pub fn percentiles(data: &Dataset, n: usize, x: &mut [f32]) {
    let mut pool: Vec<f32> = Vec::new();
    for d in by_day(&data.rows) {
        for c in 0..n {
            pool.clear();
            pool.extend(d.clone().filter(|&i| data.rows[i].hot()).map(|i| x[i * n + c]).filter(|v| !v.is_nan()));
            pool.sort_unstable_by(f32::total_cmp);
            for i in d.clone() {
                let v = &mut x[i * n + c];
                *v = if v.is_nan() { f32::NAN } else { percentile(&pool, *v) };
            }
        }
    }
}

/// 缺值會不會洩漏後來的事：`rows`（會拿來比成績的列）裡，後來還熱門（還在交易）的股票和同一年其他的股票，缺值的比例差多少。
/// `missing(列, 第幾個線索)`；回傳（哪一種後來、線索、差多少、後來不是的有幾列缺）
pub fn telling<'a>(db: &Path, data: &Dataset, rows: &[usize], names: &[&'a str], missing: impl Fn(usize, usize) -> bool) -> Result<Vec<(&'static str, &'a str, f64, usize)>> {
    let pool = Pool::new(&SqliteStorage::open(db)?.universe()?);
    let hot = pool.on(*data.days.last().context("沒有資料")?).context("沒有候選池")?;
    let still_hot: Vec<bool> = data.sids.iter().map(|s| hot.contains_key(s)).collect();
    let mut still_here = vec![false; data.sids.len()];
    data.rows.iter().filter(|r| r.day as usize + 60 / STEP >= data.days.len()).for_each(|r| still_here[r.sid as usize] = true);
    let mut out = Vec::new();
    for (what, later) in [("後來還熱門", &still_hot), ("後來沒有下市", &still_here)] {
        // 年 → 每一種（是、不是）幾列、每個線索缺幾列
        let mut years: BTreeMap<i32, [(f64, Vec<f64>); 2]> = BTreeMap::new();
        for &i in rows {
            let r = &data.rows[i];
            let e = years.entry(data.days[r.day as usize].year()).or_insert_with(|| [(0.0, vec![0.0; names.len()]), (0.0, vec![0.0; names.len()])]);
            let side = &mut e[usize::from(!later[r.sid as usize])];
            side.0 += 1.0;
            side.1.iter_mut().enumerate().for_each(|(c, m)| *m += f64::from(u8::from(missing(i, c))));
        }
        for (c, name) in names.iter().enumerate() {
            // 每一年各自比，照「不是」的列數加權
            let (mut gap, mut n, mut lost) = (0.0, 0.0, 0.0);
            for [yes, no] in years.values().filter(|y| y[0].0 > 0.0 && y[1].0 > 0.0) {
                gap += no.0 * (no.1[c] / no.0 - yes.1[c] / yes.0);
                n += no.0;
                lost += no.1[c];
            }
            out.push((what, *name, if n > 0.0 { gap / n } else { 0.0 }, lost as usize));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_core::{DailyBar, MonthlyRevenue, StockInstitutional, StockShareholding};

    fn weekdays(from: NaiveDate, n: usize) -> Vec<NaiveDate> {
        from.iter_days().filter(|d| d.weekday().number_from_monday() <= 5).take(n).collect()
    }

    /// 每天開盤比昨天收盤高 1%、收盤又回到開盤的價錢除以 1.005
    fn inputs(cal: &[NaiveDate]) -> StockInputs {
        let mut close = 100.0f64;
        let dec = |v: f64| format!("{v:.6}").parse().unwrap();
        let bars = cal
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let open = close * 1.01;
                close = open / 1.005;
                DailyBar { stock_id: "1234".into(), date: *d, open: dec(open), high: dec(open * 1.01), low: dec(close / 1.01), close: dec(close), volume: 1000 + i as i64, turnover: 50_000, trades: 10 }
            })
            .collect();
        let shareholding = cal.iter().map(|d| StockShareholding { stock_id: "1234".into(), date: *d, foreign_shares: 0, foreign_ratio: 0.0, shares_issued: 100_000, foreign_limit_ratio: 0.0 }).collect();
        let institutional = cal.iter().map(|d| StockInstitutional { stock_id: "1234".into(), date: *d, investor: "Foreign_Investor".into(), buy: 300, sell: 100 }).collect();
        let revenue = (0..60)
            .map(|k| {
                let (year, month) = (2010 + k / 12, k as u32 % 12 + 1);
                let published = NaiveDate::from_ymd_opt(year + i32::from(month == 12), month % 12 + 1, 10).unwrap();
                // 每年多一成，最後一個月多五成
                let revenue = (1000.0 * 1.1f64.powi(k / 12) * if k == 59 { 1.5 } else { 1.0 }) as i64;
                MonthlyRevenue { stock_id: "1234".into(), year, month, revenue, published }
            })
            .collect();
        StockInputs { stock_id: "1234".into(), bars, shareholding, institutional, revenue, ..Default::default() }
    }

    #[test]
    fn each_clue_is_what_its_name_says() {
        let cal = weekdays(NaiveDate::from_ymd_opt(2010, 1, 1).unwrap(), 1320);
        let market = vec![Some(0.0); cal.len()];
        let inp = inputs(&cal);
        let c = columns(&cal, &market, &inp);
        assert_eq!(c.len(), N);
        assert_eq!(NEEDED.map(|k| CLUES[k].0), ["市值", "營收公布以後比大盤"]);
        let t = cal.len() - 1;
        let v = |name: &str| c[CLUES.iter().position(|x| x.0 == name).unwrap()][t].unwrap();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3 * b.abs().max(1.0), "{a} 對 {b}");
        near(v("市值"), (fincial_core::decimal::to_f64(inp.bars[t].close) * 100_000.0).ln());
        near(v("周轉率 20 天") * 1e5, 1000.0 + (t as f64 - 9.5));
        near(v("隔夜漲跌 20 天"), 20.0 * 1.01f64.ln());
        near(v("盤中漲跌 60 天"), -60.0 * 1.005f64.ln());
        near(v("一筆多少錢 20 天"), 5000f64.ln());
        near(v("一筆多少錢 20 天比 250 天"), 1.0);
        near(v("高低點距離 5 天比 60 天"), 1.0);
        near(v("上漲日的成交量 20 天"), 1.0);
        near(v("漲跌 1% 要多少成交 60 天"), (50_000.0 / (100.0 * (1.01 / 1.005 - 1.0f64))).ln());
        assert_eq!((v("漲停減跌停 20 天"), v("上漲日占幾成 60 天")), (0.0, 1.0));
        near(v("今天的漲跌"), 1.01 / 1.005 - 1.0);
        near(v("三年前到一年前的漲跌"), (1.01f64 / 1.005).powi(500) - 1.0);
        near(v("過去五年同一個時節"), 20.0 * (1.01f64 / 1.005).ln());
        // 年增率一直是 10%，最後一個月是 65%：意外 =（0.65 − 0.10）÷ 0.05
        near(v("營收年增率的意外"), 11.0);
        assert_eq!(v("營收離兩年最高多遠"), 0.0);
        near(v("外資買超占股本 60 天"), 60.0 * 200.0 / 100_000.0);
        near(v("法人成交占幾成 20 天"), 200.0 / (1000.0 + (t as f64 - 9.5)));
        // 公布（2015-01-10 是週六）以後第一個交易日起，比不動的大盤多漲
        let from = cal.iter().position(|d| *d == NaiveDate::from_ymd_opt(2015, 1, 9).unwrap()).unwrap();
        assert!(t > from);
        near(v("營收公布以後比大盤"), (t - from) as f64 * (1.01f64 / 1.005).ln());
    }

    #[test]
    fn nothing_from_later_is_used() {
        let cal = weekdays(NaiveDate::from_ymd_opt(2010, 1, 1).unwrap(), 1310);
        let market: Vec<Option<f64>> = (0..cal.len()).map(|i| Some(0.001 * (i % 7) as f64)).collect();
        let inp = inputs(&cal);
        let all = columns(&cal, &market, &inp);
        for t in [400, 900, 1200] {
            let known: Col = market.iter().enumerate().map(|(i, v)| v.filter(|_| i <= t)).collect();
            let past = columns(&cal, &known, &inp.as_of(cal[t]));
            for c in 0..N {
                assert_eq!(all[c][t], past[c][t], "{} 第 {t} 天", CLUES[c].0);
            }
        }
    }

    #[test]
    fn short_histories_are_missing_not_wrong() {
        let v: Col = (0..10).map(|i| (i != 3).then_some(f64::from(i))).collect();
        let m = over(&v, 5, mean);
        assert_eq!((m[3], m[4], m[9]), (None, Some(7.0 / 4.0), Some(7.0)));
        assert_eq!(over(&[None, Some(1.0), None, Some(1.0)], 4, mean)[3], None, "不到 8 成");
        assert_eq!(share(&[Some(2.0), None, Some(4.0), Some(1.0), Some(1.0)], &[Some(1.0), Some(9.0), Some(1.0), Some(1.0), Some(1.0)], 5)[4], Some(2.0));
        assert!((skew(&[0.0, 0.0, 0.0, 1.0]) - 1.1547).abs() < 1e-3);
    }
}

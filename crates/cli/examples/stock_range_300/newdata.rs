//! 沒用過的官方資料（docs/preregistration/stock_new_data.md，2026-12-24）：借券賣出、當沖、個股期貨、注意股和處置股的 22 個線索，
//! 在現在的核心 AI 分數上面加一層很小的修正（一條往 0 縮的直線，每半年只用以前的資料重算）。

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::extra::{self, Extra};
use fincial_app::stockdir_ai::{Rng, t_stat};
use fincial_app::stockrank::data::{Dataset, by_day, calendar, par, rank_labels};
use fincial_app::stockrank::lists::MIN_STOCKS;
use fincial_app::stockrank::live::LAMBDA;
use fincial_app::stockrank::model::{Ask, neutralize, rank_corr, standardize};
use fincial_features::ops::{self, Col, mean, sum};
use fincial_features::stock::{self, StockInputs};
use serde_json::{Value, json};

use super::fresh::{collect, over, percentiles, share, telling};
use super::{Marks, Model, load, marks, num, ones, parts, scores, verdict, wide_rank, widen, years};

pub const GROUPS: [&str; 4] = ["借券賣出", "當沖", "個股期貨", "注意、處置"];
pub const N: usize = 22;
pub const CLUES: [(&str, usize); N] = [
    ("借券餘額占股本", 0),
    ("借券餘額 5 天變化", 0),
    ("借券餘額 20 天變化", 0),
    ("借券賣出占成交 20 天", 0),
    ("借券餘額要幾天買回", 0),
    ("當沖占成交 5 天", 1),
    ("當沖占成交 20 天", 1),
    ("當沖占成交 20 天減 250 天", 1),
    ("當沖的人 20 天賺賠", 1),
    ("期貨未平倉比均量", 2),
    ("期貨未平倉 5 天變化", 2),
    ("期貨未平倉 20 天變化", 2),
    ("期貨成交占現貨 20 天", 2),
    ("期貨比現貨貴多少", 2),
    ("前十大淨部位", 2),
    ("前十大淨部位 20 天變化", 2),
    ("特定法人淨部位", 2),
    ("特定法人淨部位 20 天變化", 2),
    ("20 天內被注意幾天", 3),
    ("因為漲被注意減因為跌", 3),
    ("正在處置", 3),
    ("處置剛結束", 3),
];
const OUT: &str = "data/stock_new_data.json";
const FILE: &str = "newdata.bin";
/// 期貨和現貨差這麼多的是契約調整，當作沒有
const FAR: f64 = 0.05;
/// 縮的力道：一個月的雜訊 0.1、一個線索事先相信最多值 0.01 → (0.1 ÷ 0.01)²
const SHRINK: f64 = 100.0;
/// 一個不重疊的 20 天有幾個例子的日子（每 5 天一個）
const PER_MONTH: f64 = 4.0;
const SPAN: Range<i32> = 2012..2027;
const DRAWS: u64 = 20;
const GAP_SHARES: i64 = 10;
const GAP_DAILY: i64 = 10;

/// 一檔股票的 22 個線索（對齊日曆）
fn columns(calendar: &[NaiveDate], inp: &StockInputs, ex: &Extra) -> Vec<Col> {
    let adj = stock::adjust(calendar, inp);
    let volume = ops::zero_fill_after_start(&adj.volume);
    let shares = {
        let v: Vec<(NaiveDate, f64)> = inp.shareholding.iter().filter(|s| s.shares_issued > 0).map(|s| (s.date, s.shares_issued as f64)).collect();
        ops::align_asof(calendar, &v, false, GAP_SHARES)
    };
    let usual = ops::map(&over(&volume, 20, mean), |v| if v > 0.0 { v } else { f64::NAN });
    let by = |a: &Col, b: &Col| -> Col { ops::zip_with(a, b, |a, b| a / b).into_iter().map(|v| v.filter(|v| v.is_finite())).collect() };
    let change = |a: &Col, n: usize| -> Col { (0..a.len()).map(|t| Some(a[t]? - a[t.checked_sub(n)?]?)).collect() };
    let points = |name: &str| -> Vec<(NaiveDate, f64)> { inp.series.iter().filter(|p| p.series == name).map(|p| (p.available, p.value)).collect() };

    let balance = ops::align_asof(calendar, &points("sbl:SBLShortSalesCurrentDayBalance"), false, GAP_DAILY);
    let sold = ops::align_exact(calendar, &points("sbl:SBLShortSalesShortSales"));
    let (day, buy, sell) = (ops::align_exact(calendar, &points("dt:Volume")), ops::align_exact(calendar, &points("dt:BuyAmount")), ops::align_exact(calendar, &points("dt:SellAmount")));
    let day20 = share(&day, &volume, 20);

    let fut = |f: &dyn Fn(&extra::FuturesDay) -> Option<f64>| ops::align_exact(calendar, &ex.futures.iter().filter_map(|(d, v)| Some((*d, f(v)?))).collect::<Vec<_>>());
    let open = fut(&|v| Some(v.open_interest));
    let net = |side: &dyn Fn(&extra::FuturesDay) -> Option<[f64; 4]>| fut(&|v| side(v).filter(|_| v.open_interest > 0.0).map(|h| (h[2] - h[3]) / v.open_interest));
    let (all, house) = (net(&|v| v.all), net(&|v| v.institution));
    let rich = ops::zip_with(&fut(&|v| v.near), &adj.close, |f, c| (f / c).ln()).into_iter().map(|v| v.filter(|v| v.abs() <= FAR)).collect::<Col>();

    // 注意、處置：2010 年以前沒有資料
    let start = NaiveDate::from_ymd_opt(2010, 2, 1).expect("日期");
    let at = |d: NaiveDate| calendar.partition_point(|c| *c < d);
    let mut told = vec![[0.0f64; 2]; calendar.len()];
    for (d, _, up, down) in &ex.notices {
        if let Ok(t) = calendar.binary_search(d) {
            told[t] = [1.0, f64::from(u8::from(*up)) - f64::from(u8::from(*down))];
        }
    }
    let lately = |k: usize, n: usize| -> Col { (0..calendar.len()).map(|t| (calendar[t] >= start).then(|| told[(t + 1).saturating_sub(n)..=t].iter().map(|v| v[k]).sum())).collect() };
    let (mut now, mut after) = (vec![0.0f64; calendar.len()], vec![0.0f64; calendar.len()]);
    for (known, _, to) in &ex.dispositions {
        // 公布以後到處置結束那天；結束以後的 20 個交易日
        let (a, b) = (at(*known), at(*to + chrono::Days::new(1)));
        now[a.min(b)..b].iter_mut().for_each(|v| *v = 1.0);
        let end = (b + 20).min(calendar.len());
        after[b.max(a).min(end)..end].iter_mut().for_each(|v| *v = 1.0);
    }
    now.iter().zip(&mut after).filter(|(n, _)| **n > 0.0).for_each(|(_, a)| *a = 0.0);
    let since = |v: Vec<f64>| -> Col { v.into_iter().zip(calendar).map(|(v, d)| (*d >= start).then_some(v)).collect() };

    vec![
        by(&balance, &shares),
        by(&change(&balance, 5), &shares),
        by(&change(&balance, 20), &shares),
        share(&sold, &volume, 20),
        by(&balance, &usual),
        share(&day, &volume, 5),
        day20.clone(),
        ops::zip_with(&day20, &share(&day, &volume, 250), |a, b| a - b),
        ops::zip_with(&over(&sell, 20, sum), &over(&buy, 20, sum), |s, b| s / b - 1.0).into_iter().map(|v| v.filter(|v| v.is_finite())).collect(),
        by(&open, &usual),
        by(&change(&open, 5), &usual),
        by(&change(&open, 20), &usual),
        share(&fut(&|v| Some(v.volume)), &volume, 20),
        over(&rich, 5, mean),
        all.clone(),
        change(&all, 20),
        house.clone(),
        change(&house, 20),
        lately(0, 20),
        lately(1, 10),
        since(now),
        since(after),
    ]
}

/// 建好 22 個線索、檢查有沒有偷看、缺值會不會洩漏後來的事，存起來（不看漲跌）
pub fn clues(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let store = fincial_storage::SqliteStorage::open(db)?;
    let days = calendar(&store)?.0;
    let con = extra::open_read(db.parent().context("資料夾")?)?;
    let more: Vec<Extra> = data.sids.iter().map(|s| Extra::load(&con, s)).collect::<Result<_>>()?;
    let names: Vec<&str> = CLUES.iter().map(|c| c.0).collect();
    let mut x = collect(db, &data, threads, &days, &names, |s, inp, t| match t {
        Some(t) => columns(&days, inp, &more[s].as_of(days[t])),
        None => columns(&days, inp, &more[s]),
    })?;
    // 會拿來比成績的列
    let (early, late) = (wide_rank(&data, work, "early")?, wide_rank(&data, work, "final")?);
    let year = |i: usize| data.days[data.rows[i].day as usize].year();
    let rows: Vec<usize> = (0..data.rows.len()).filter(|&i| if year(i) < 2016 { year(i) >= 2010 && early[i] > 0 } else { late[i] > 0 }).collect();
    println!("比成績用的 {} 列；每年有數字的比例：", rows.len());
    let mut have: BTreeMap<i32, (f64, [f64; N])> = BTreeMap::new();
    for &i in &rows {
        let e = have.entry(year(i)).or_insert((0.0, [0.0; N]));
        e.0 += 1.0;
        (0..N).filter(|&c| !x[i * N + c].is_nan()).for_each(|c| e.1[c] += 1.0);
    }
    for (y, (n, v)) in &have {
        println!("  {y}：{}", [0, 3, 6, 8, 9, 13, 14, 16, 18].map(|c| format!("{} {:.0}%", CLUES[c].0, 100.0 * v[c] / n)).join("、"));
    }
    // 當沖 2014 年、注意股 2010 年才有：那以前本來就沒有，只看有資料以後的列
    let from = |c: usize| if CLUES[c].1 == 1 { 2015 } else { 2010 };
    let gone = telling(db, &data, &rows, &names, |i, c| x[i * N + c].is_nan() && year(i) >= from(c))?;
    let mut off = Vec::new();
    for (what, name, gap, lost) in &gone {
        if gap.abs() >= 0.05 {
            println!("  {name}：{what}的和其他的差 {:.1} 點（其他的缺 {lost} 列）", gap * 100.0);
        }
        let c = names.iter().position(|n| n == name).context("線索")?;
        // 期貨的缺值是「當時沒有期貨」，本來就知道
        if gap.abs() >= 0.2 && CLUES[c].1 != 2 && !off.contains(&c) {
            off.push(c);
        }
    }
    println!("缺值會洩漏後來的事、不能用的：{:?}", off.iter().map(|c| names[*c]).collect::<Vec<_>>());
    x.chunks_exact_mut(N).for_each(|r| off.iter().for_each(|c| r[*c] = f32::NAN));
    percentiles(&data, N, &mut x);
    Ok(std::fs::write(work.join(FILE), x.iter().flat_map(|v| if v.is_nan() { 0.0f32 } else { *v }.to_le_bytes()).collect::<Vec<u8>>())?)
}

/// 一天的例子：哪些列；一列 1＋N 個數字（原本的分數、線索，都扣掉當天平均）
struct Session {
    date: NaiveDate,
    rows: Vec<u32>,
    x: Vec<f64>,
}

const W: usize = N + 1;

/// 一段訓練的加總：X'X、X'y（每天一樣重）
#[derive(Clone)]
struct Sums {
    xx: Vec<f64>,
    xy: Vec<f64>,
    days: f64,
}

impl Sums {
    fn new() -> Self {
        Self { xx: vec![0.0; W * W], xy: vec![0.0; W], days: 0.0 }
    }

    /// 加一天：`rel` 是每一列已經知道的「20 天後漲跌 ÷ 平常幅度」（還不知道的是 None），換成當天的名次
    fn add(&mut self, s: &Session, rel: impl Fn(u32) -> Option<f32>) {
        let (who, v): (Vec<usize>, Vec<f64>) = s.rows.iter().enumerate().filter_map(|(k, &i)| Some((k, f64::from(rel(i)?)))).unzip();
        if who.len() < MIN_STOCKS {
            return;
        }
        let n = who.len() as f64;
        for (k, y) in who.into_iter().zip(rank_labels(&v)) {
            let (x, y) = (&s.x[k * W..][..W], f64::from(y));
            for a in 0..W {
                self.xy[a] += x[a] * y / n;
                for b in 0..W {
                    self.xx[a * W + b] += x[a] * x[b] / n;
                }
            }
        }
        self.days += 1.0;
    }

    /// 往 0 縮的直線：原本的分數不縮；沒有用到的線索係數是 0
    fn solve(&self, used: &[bool; N]) -> Vec<f64> {
        let at: Vec<usize> = std::iter::once(0).chain((0..N).filter(|c| used[*c]).map(|c| c + 1)).collect();
        let k = at.len();
        let pull = SHRINK / (self.days / PER_MONTH);
        let mut m: Vec<Vec<f64>> = at
            .iter()
            .map(|&a| at.iter().map(|&b| self.xx[a * W + b] / self.days + if a == b && a > 0 { pull } else { 0.0 }).chain([self.xy[a] / self.days]).collect())
            .collect();
        for c in 0..k {
            let p = (c..k).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs())).expect("有列");
            m.swap(c, p);
            if m[c][c].abs() < 1e-12 {
                continue;
            }
            for r in (0..k).filter(|r| *r != c) {
                let f = m[r][c] / m[c][c];
                if f != 0.0 {
                    let (from, to) = if r < c { let (a, b) = m.split_at_mut(c); (&b[0], &mut a[r]) } else { let (a, b) = m.split_at_mut(r); (&a[c], &mut b[0]) };
                    to.iter_mut().zip(from).for_each(|(t, f0)| *t -= f * f0);
                }
            }
        }
        let mut out = vec![0.0; W];
        for (i, &a) in at.iter().enumerate() {
            out[a] = if m[i][i].abs() < 1e-12 { 0.0 } else { m[i][k] / m[i][i] };
        }
        out
    }
}

struct Table {
    sessions: Vec<Session>,
    /// 原本的分數（扣掉一半的平常波動以後），一列一個
    old: Vec<f64>,
    /// 那天適用的成交名次
    rank: Vec<u16>,
}

fn table(data: &Dataset, work: &Path) -> Result<Table> {
    let raw = std::fs::read(work.join(FILE)).context("先跑 newdata-clues")?;
    ensure!(raw.len() == 4 * N * data.rows.len(), "{FILE} 和資料對不起來");
    let clue = |i: usize, c: usize| f64::from(f32::from_le_bytes(raw[4 * (i * N + c)..][..4].try_into().expect("4 個位元組")));
    let (mut base, mut old, mut rank) = (vec![f64::NAN; data.rows.len()], vec![f64::NAN; data.rows.len()], vec![0u16; data.rows.len()]);
    for part in ["early", "final"] {
        let (wide, span, dir) = (wide_rank(data, work, part)?, years(part)?, work.join(format!("votes_{part}")));
        for (to, lambda) in [(&mut base, 0.0), (&mut old, LAMBDA)] {
            let v = scores(data, &wide, &dir, span.clone(), Model::Now, true, lambda)?;
            v.into_iter().enumerate().filter(|x| x.1.is_finite()).for_each(|(i, v)| to[i] = v);
        }
        for (i, r) in rank.iter_mut().enumerate().filter(|(i, _)| span.contains(&data.days[data.rows[*i].day as usize].year())) {
            *r = wide[i];
        }
    }
    let sessions = by_day(&data.rows)
        .into_iter()
        .filter_map(|d| {
            let rows: Vec<u32> = d.filter(|&i| base[i].is_finite()).map(|i| i as u32).collect();
            let date = data.days[data.rows[*rows.first()? as usize].day as usize];
            let n = rows.len();
            let mut s: Vec<f64> = rows.iter().map(|&i| base[i as usize]).collect();
            standardize(&mut s, std::slice::from_ref(&(0..n)));
            let mut x = vec![0.0; n * W];
            for c in 0..N {
                let mut v: Vec<f64> = rows.iter().map(|&i| clue(i as usize, c)).collect();
                let m = v.iter().sum::<f64>() / n as f64;
                v.iter_mut().enumerate().for_each(|(k, v)| x[k * W + c + 1] = *v - m);
            }
            s.iter().enumerate().for_each(|(k, v)| x[k * W] = *v);
            Some(Session { date, rows, x })
        })
        .collect();
    Ok(Table { sessions, old, rank })
}

impl Table {
    /// 每半年只用以前知道答案的日子算一次係數，算出那半年的新分數（一列一個；沒有的是 NaN）和每一段的係數
    fn walk(&self, data: &Dataset, rel: &[f32], used: &[bool; N], span: Range<i32>) -> (Vec<f64>, Vec<(NaiveDate, Vec<f64>)>) {
        let mut out = vec![f64::NAN; data.rows.len()];
        let mut betas = Vec::new();
        for year in span {
            for half in 0..2u32 {
                let at = |h: u32| NaiveDate::from_ymd_opt(year + i32::try_from(h / 2).expect("年"), 1 + 6 * (h % 2), 1).expect("日期");
                let (from, to) = (at(half), at(half + 1));
                let mut sums = Sums::new();
                let answer = |i: u32| Some(rel[i as usize]).filter(|r| r.is_finite() && data.rows[i as usize].known.is_some_and(|k| k < from));
                self.sessions.iter().filter(|s| s.date < from).for_each(|s| sums.add(s, answer));
                let ask: Vec<&Session> = self.sessions.iter().filter(|s| (from..to).contains(&s.date)).collect();
                if ask.is_empty() || sums.days < 50.0 {
                    continue;
                }
                let beta = sums.solve(used);
                for s in ask {
                    let mut v: Vec<f64> = s.x.chunks_exact(W).map(|x| x.iter().zip(&beta).map(|(a, b)| a * b).sum()).collect();
                    let days = [0..s.rows.len()];
                    standardize(&mut v, &days);
                    neutralize(data, &Ask { year, rows: s.rows.clone(), days: days.to_vec() }, &mut v, LAMBDA);
                    s.rows.iter().zip(v).for_each(|(&i, v)| out[i as usize] = v);
                }
                betas.push((from, beta));
            }
        }
        (out, betas)
    }

    /// 每天的排名相關：新的、原本的；`keep` 是哪些列
    fn corr(&self, rel: &[f32], new: &[f64], keep: impl Fn(usize) -> bool) -> Vec<(NaiveDate, f64, f64)> {
        self.sessions
            .iter()
            .filter_map(|s| {
                let who: Vec<usize> = s.rows.iter().map(|&i| i as usize).filter(|&i| new[i].is_finite() && rel[i].is_finite() && keep(i)).collect();
                let y: Vec<f64> = who.iter().map(|&i| f64::from(rel[i])).collect();
                let of = |v: &[f64]| rank_corr(&who.iter().map(|&i| v[i]).collect::<Vec<_>>(), &y);
                (who.len() >= MIN_STOCKS).then(|| (s.date, of(new), of(&self.old)))
            })
            .collect()
    }
}

fn gain(v: &[(NaiveDate, f64, f64)]) -> Vec<(NaiveDate, f64)> {
    v.iter().map(|x| (x.0, x.1 - x.2)).collect()
}

/// 每一檔的答案從頭到尾換成另一檔的
fn swapped(data: &Dataset, seed: u64) -> Vec<f32> {
    let mut rng = Rng(seed);
    let mut to: Vec<u32> = (0..data.sids.len() as u32).collect();
    (1..to.len()).rev().for_each(|k| to.swap(k, rng.below(k + 1)));
    let mut out = vec![f32::NAN; data.rows.len()];
    for d in by_day(&data.rows) {
        let have: HashMap<u32, f32> = d.clone().map(|i| (data.rows[i].sid, data.rows[i].rel)).collect();
        for i in d {
            out[i] = have.get(&to[data.rows[i].sid as usize]).copied().unwrap_or(f32::NAN);
        }
    }
    out
}

/// 檢查程式：答案換成別檔的，進步應該在 0 附近
pub fn placebo(work: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let seeds: Vec<u64> = (1..=DRAWS).collect();
    let t = table(&data, work)?;
    let got = par(threads, &seeds, || Ok(()), |(), &k| {
        let rel = swapped(&data, k);
        let (new, _) = t.walk(&data, &rel, &[true; N], SPAN);
        let c = t.corr(&rel, &new, |_| true);
        Ok((super::quarters(&gain(&c)), super::mean(c.iter().map(|x| x.1)), super::mean(c.iter().map(|x| x.2)), c.len()))
    })?;
    let t: Vec<f64> = got.iter().map(|g| t_stat(&g.0)).collect();
    for (k, g) in got.iter().enumerate() {
        println!("第 {:>2} 次：新 {:+.4}、原本 {:+.4}，多 {:+.4}（t {:+.2}），{} 天", k + 1, g.1, g.2, super::mean(g.0.iter().copied()), t[k], g.3);
    }
    let inside = t.iter().filter(|t| t.abs() <= 2.0).count();
    println!("t 在 ±2 以內的 {inside}／{DRAWS}（至少要 17）、t 的平均 {:+.2} → {}", super::mean(t.iter().copied()), if inside >= 17 { "程式沒有問題" } else { "程式有問題，不能考" });
    Ok(())
}

fn table_of(v: &[(NaiveDate, f64, f64)]) -> Value {
    json!({ "days": v.len(), "new": super::mean(v.iter().map(|x| x.1)), "old": super::mean(v.iter().map(|x| x.2)), "gain": verdict(&gain(v)) })
}

/// 正式考試：只算一次
pub fn exam(work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let data = load(work)?;
    let t = table(&data, work)?;
    let rel: Vec<f32> = data.rows.iter().map(|r| r.rel).collect();
    let (new, betas) = t.walk(&data, &rel, &[true; N], SPAN);
    let year = |i: usize| data.days[data.rows[i].day as usize].year();
    let all = table_of(&t.corr(&rel, &new, |_| true));
    let halves = [2012..2019, 2019..2027].map(|y| table_of(&t.corr(&rel, &new, |i| y.contains(&year(i)))));
    let cohorts = [1..151u16, 151..301].map(|r| table_of(&t.corr(&rel, &new, |i| r.contains(&t.rank[i]))));
    let pairs: Vec<(NaiveDate, Marks, Marks)> = t
        .sessions
        .iter()
        .filter_map(|s| {
            let l = (s.date, s.rows.iter().map(|&i| i as usize).filter(|&i| new[i].is_finite()).collect::<Vec<usize>>());
            if l.1.is_empty() { None } else { Some((s.date, marks(&ones(&data, &l, &t.old))?, marks(&ones(&data, &l, &new))?)) }
        })
        .collect();
    let lists = widen(&pairs);
    let q = |v: &Value| num(&v["gain"], "quarterly");
    let (top, bottom) = (num(&lists["up_top"], "mean"), num(&lists["up_bottom"], "mean"));
    let gates = [
        q(&all) > 0.0 && num(&all["gain"], "t") >= 2.58,
        halves.iter().all(|v| q(v) > 0.0),
        cohorts.iter().all(|v| q(v) > 0.0),
        (top + bottom) / 2.0 >= 0.0 && top >= -0.005 && bottom >= -0.005,
        lists["all"]["new"]["m_ratio"][0].as_f64().unwrap_or(0.0) >= 2.0 / 3.0,
    ];
    let t0 = num(&all["gain"], "t");
    let decision = if gates.iter().all(|g| *g) { "換上" } else if gates[1..].iter().all(|g| *g) && q(&all) > 0.0 && t0 >= 2.0 { "不換，每晚在旁邊記錄" } else { "不用" };
    // 決定以後才看的：每一種資料單獨加
    let alone: Vec<Value> = par(threads.min(4), &(0..GROUPS.len()).collect::<Vec<_>>(), || Ok(()), |(), &g| {
        let used: [bool; N] = std::array::from_fn(|c| CLUES[c].1 == g);
        Ok(json!({ "group": GROUPS[g], "result": table_of(&t.corr(&rel, &t.walk(&data, &rel, &used, SPAN).0, |_| true)) }))
    })?;
    let last = betas.last().map(|(d, b)| json!({ "from": d.to_string(), "score": b[0], "clues": CLUES.iter().zip(&b[1..]).map(|(c, b)| (c.0, b)).collect::<BTreeMap<_, _>>() }));
    let v = json!({
        "plan": "docs/preregistration/stock_new_data.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "all": all, "halves": halves, "cohorts": cohorts, "lists": lists, "gates": gates, "decision": decision, "alone": alone, "last_beta": last,
        "betas": betas.iter().map(|(d, b)| json!([d.to_string(), b])).collect::<Vec<_>>(),
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&v)?)?;
    let line = |name: &str, v: &Value| println!("{name}：新 {:.4}、原本 {:.4}，每季多 {:+.4}（t {:.2}、把握 {:.0}%）", num(v, "new"), num(v, "old"), q(v), num(&v["gain"], "t"), num(&v["gain"], "sure") * 100.0);
    line("全部", &all);
    line("2012–2018", &halves[0]);
    line("2019–2026", &halves[1]);
    line("成交 1–150 名", &cohorts[0]);
    line("成交 151–300 名", &cohorts[1]);
    super::report_range(&lists, "加上新資料");
    println!("五個條件 {gates:?} → {decision}");
    println!("只供參考（決定以後才看）：");
    for a in &alone {
        line(&format!("  只加{}", a["group"].as_str().unwrap_or("")), &a["result"]);
    }
    println!("每年多多少：{}", all["gain"]["by_year"]);
    Ok(())
}

/// 列出每一段有幾檔（不看漲跌）
pub fn sizes(work: &Path) -> Result<()> {
    let data = load(work)?;
    for part in ["early", "final"] {
        let wide = wide_rank(&data, work, part)?;
        let p = parts(&data, &wide, years(part)?);
        println!("{part}：{} 段、{} 列", p.len(), p.iter().map(|p| p.rows.len()).sum::<usize>());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 新線索真的有用時，直線會用它；沒有用時幾乎是 0
    #[test]
    fn the_line_uses_a_clue_that_works_and_ignores_noise() {
        let mut rng = Rng(7);
        let mut one = || (rng.below(2000) as f64 / 1000.0 - 1.0) * 3f64.sqrt();
        let mut s = Sums::new();
        for k in 0..400u32 {
            let n = 200;
            let x: Vec<f64> = (0..n * W).map(|_| one()).collect();
            let y: Vec<f32> = x.chunks_exact(W).map(|x| (0.1 * x[0] + 0.05 * x[3] + one()) as f32).collect();
            s.add(&Session { date: NaiveDate::from_ymd_opt(2012, 1, 1).unwrap() + chrono::Days::new(u64::from(k)), rows: (0..n as u32).collect(), x }, |i| Some(y[i as usize]));
        }
        let b = s.solve(&[true; N]);
        // 100 個月：縮的力道是 1，係數剩一半
        assert!((b[0] - 0.1).abs() < 0.01, "{}", b[0]);
        assert!((b[3] - 0.025).abs() < 0.006, "{}", b[3]);
        assert!(b.iter().enumerate().all(|(k, v)| k == 0 || k == 3 || v.abs() < 0.006), "{b:?}");
        let only: [bool; N] = std::array::from_fn(|c| c == 5);
        assert!(s.solve(&only).iter().enumerate().all(|(k, v)| k == 0 || k == 6 || *v == 0.0));
    }
}

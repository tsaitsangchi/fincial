//! 時光機 B：核心 AI 自己寫線索（docs/preregistration/stock_replay.md 的 B）。
//!
//! 語言：一個線索的 6 種看法、兩個看法的 6 種合法、大盤條件。每季想一輪新公式，只用那時候已經知道的答案打分數，
//! 從結果學往哪邊想；挑出來的公式和現在的分數一起算一條往 0 縮的直線。整段過程照日期切，一步一步走到今天。

use std::collections::HashSet;
use std::ops::Range;
use std::path::Path;
use std::time::Instant;

use anyhow::{Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::t_stat;
use fincial_app::stockrank::data::{Dataset, MARKET, WIDTH, by_day, par, rank_labels};
use fincial_app::stockrank::lists::MIN_STOCKS;
use fincial_app::stockrank::live::{LAMBDA, RECIPES};
use fincial_app::stockrank::model::{Ask, neutralize, rank_corr, standardize};
use fincial_app::stockthink::formula::{Formula, PACK, join, see, solve, z_of};
use fincial_app::stockthink::learn::Block;
use fincial_app::stockthink::store::{DB_FILE, Day, Store};
use fincial_app::stockthink::table::{Clue, Source};
use fincial_app::stockthink::{build, fresh, learn, second, table};
use fincial_app::trials::bar;
use fincial_nn::Rng;
use serde_json::{Value, json};

use super::replay::{self, Grounds};
use super::{Model, everything, load, marks, mean, newdata, num, ones, quarters, raw, read, scores, verdict, wide_rank, widen, years};

/// 第一季是 2010 年第一季；從第幾季開始想（2012 年第一季）；一共幾季
const FIRST: i32 = 2010;
const START: usize = 8;
pub const Q: usize = 68;
/// 變化看幾個格子日以前（一格 5 個交易日）：4 週、13 週
const LAGS: [u32; 2] = [4, 13];
/// 大盤條件和過去幾個格子日的中位數比
const YEARS2: usize = 104;
/// 從最好的幾個往下想、彼此的相關要低於多少、「門檻」最多用幾個、「很多個平均」用幾個
const BEST: usize = 100;
const ALIKE: f64 = 0.7;
const FEW: usize = 20;
const MANY: usize = 50;
/// 往 0 縮的力道和新資料考試一樣
const SHRINK: f64 = 100.0;
const PER_MONTH: f64 = 4.0;
const SEEDS: u64 = 5;
const SEED: u64 = 20_261_224;
const ROUNDS: [usize; 2] = [500, 5000];
pub const OUT: &str = "data/stock_replay_think.json";
/// 「真的要贏過假的」走幾次假的
pub const FAKES: u64 = 9;
/// 原料：每一列（資料的列）的線索（壓成 16 位元，一格 1/[`PACK`]），和 4 週、13 週前是哪一列
pub struct Stuff {
    x: Vec<i16>,
    width: usize,
    pub names: Vec<String>,
    /// 可以拿來想的欄
    cols: Vec<u16>,
    before: [Vec<u32>; 2],
    /// 資料的每個日子的大盤條件成不成立（第 0 個一律成立）
    cond: Vec<[bool; 7]>,
}

const NONE: u32 = u32::MAX;

impl Stuff {
    fn new(data: &Dataset, work: &Path) -> Result<Self> {
        let old = everything(data, work)?;
        let new = std::fs::read(work.join("newdata.bin"))?;
        ensure!(new.len() == 4 * newdata::N * data.rows.len(), "newdata.bin 和資料對不起來");
        let mut names = old.names;
        names.extend(newdata::CLUES.iter().map(|c| c.0.to_string()));
        let more: Vec<String> = serde_json::from_value(read(work, raw::NAMES)?["names"].clone())?;
        let books = std::fs::read(work.join(raw::FILE))?;
        ensure!(books.len() == 2 * more.len() * data.rows.len(), "{} 和資料對不起來", raw::FILE);
        let width = old.width + newdata::N + more.len();
        let pack = |v: f32| if v.is_nan() { 0 } else { (v * PACK).round().clamp(-32000.0, 32000.0) as i16 };
        let mut x = vec![0i16; data.rows.len() * width];
        for (i, o) in x.chunks_exact_mut(width).enumerate() {
            let (a, o) = o.split_at_mut(old.width);
            a.iter_mut().zip(&old.x[i * old.width..]).for_each(|(o, v)| *o = pack(*v));
            let (b, c) = o.split_at_mut(newdata::N);
            b.iter_mut().zip(new[4 * newdata::N * i..].chunks_exact(4)).for_each(|(o, v)| *o = pack(f32::from_le_bytes(v.try_into().expect("4 個位元組"))));
            c.iter_mut().zip(books[2 * more.len() * i..].chunks_exact(2)).for_each(|(o, v)| *o = i16::from_le_bytes([v[0], v[1]]));
        }
        names.extend(more);
        // 整欄都是 0 的（會偷看未來、已經拿掉的）和大盤狀態不當原料
        let mut any = vec![false; width];
        x.chunks_exact(width).for_each(|r| any.iter_mut().zip(r).for_each(|(a, v)| *a |= *v != 0));
        let cols = (0..width).filter(|c| any[*c] && !(MARKET..WIDTH).contains(c)).map(|c| c as u16).collect();
        let mut at: Vec<Vec<u32>> = vec![vec![NONE; data.sids.len()]; data.days.len()];
        data.rows.iter().enumerate().for_each(|(i, r)| at[r.day as usize][r.sid as usize] = i as u32);
        let before = LAGS.map(|n| data.rows.iter().map(|r| r.day.checked_sub(n).map_or(NONE, |d| at[d as usize][r.sid as usize])).collect());
        let mut state = vec![[0.0f32; 3]; data.days.len()];
        by_day(&data.rows).iter().for_each(|d| state[data.rows[d.start].day as usize].copy_from_slice(&data.x[d.start * WIDTH + MARKET..][..3]));
        let cond = (0..state.len())
            .map(|k| {
                let mut out = [true; 7];
                for c in 0..3 {
                    let mut v: Vec<f32> = state[(k + 1).saturating_sub(YEARS2)..=k].iter().map(|s| s[c]).collect();
                    v.sort_by(f32::total_cmp);
                    let high = state[k][c] > v[v.len() / 2];
                    out[1 + 2 * c] = high;
                    out[2 + 2 * c] = !high;
                }
                out
            })
            .collect();
        Ok(Self { x, width, names, cols, before, cond })
    }

    /// 同樣的日子和大盤條件，原料換成這幾個線索（每一列 4 位元組的小數；0 是當天的中間）
    pub fn only(self, names: &[&str], values: &[u8]) -> Result<Self> {
        ensure!(values.len() * self.width == 4 * names.len() * self.x.len(), "線索和資料對不起來");
        let x = values.chunks_exact(4).map(|v| (f32::from_le_bytes(v.try_into().expect("4 個位元組")) * PACK).round().clamp(-32000.0, 32000.0) as i16).collect();
        Ok(Self { x, width: names.len(), names: names.iter().map(|n| n.to_string()).collect(), cols: (0..names.len() as u16).collect(), ..self })
    }

    /// 再多這幾個線索，先放 0；回傳它們是第幾欄
    pub fn with(self, names: &[&str]) -> (Self, Vec<u16>) {
        let (n, wide) = (self.x.len() / self.width, self.width + names.len());
        let mut x = vec![0i16; n * wide];
        x.chunks_exact_mut(wide).zip(self.x.chunks_exact(self.width)).for_each(|(o, v)| o[..self.width].copy_from_slice(v));
        let new: Vec<u16> = (self.width as u16..wide as u16).collect();
        let (mut all, mut cols) = (self.names, self.cols);
        all.extend(names.iter().map(|n| n.to_string()));
        cols.extend(&new);
        (Self { x, width: wide, names: all, cols, ..self }, new)
    }

    /// 這幾欄換成 `of`（第幾列、第幾個新線索）
    pub fn put(&mut self, new: &[u16], of: impl Fn(usize, usize) -> i16) {
        for (i, r) in self.x.chunks_exact_mut(self.width).enumerate() {
            new.iter().enumerate().for_each(|(k, &c)| r[usize::from(c)] = of(i, k));
        }
    }

    fn value(&self, i: u32, p: (u16, u8)) -> f32 {
        let at = |i: u32| f32::from(self.x[i as usize * self.width + usize::from(p.0)]) / PACK;
        let d = if matches!(p.1, 1 | 2) {
            let b = self.before[usize::from(p.1) - 1][i as usize];
            if b == NONE { 0.0 } else { at(i) - at(b) }
        } else {
            0.0
        };
        see(p.1, at(i), [d, d])
    }

    /// 一天的公式值，當天標準化（全部一樣的是 0）
    fn day(&self, f: &Formula, day: usize, rows: &[u32]) -> Vec<f64> {
        if !self.cond[day][usize::from(f.cond)] {
            return vec![0.0; rows.len()];
        }
        let mut v: Vec<f64> = rows.iter().map(|&i| f64::from(join(f.op, self.value(i, f.a), if f.op == 0 { 0.0 } else { self.value(i, f.b) }))).collect();
        standardize(&mut v, std::slice::from_ref(&(0..rows.len())));
        v
    }
}

/// 學的時候用的一天：有答案的列
struct Session {
    /// 資料的第幾天、第幾季
    day: usize,
    quarter: usize,
    /// 答案在下一季開始以前就全部知道
    early: bool,
    at: Range<usize>,
    /// 1 ÷ 剩下的答案的長度
    size: f64,
}

/// 考場：主考場學的列（有答案的）和全部的列
pub struct Arena<'a> {
    data: &'a Dataset,
    stuff: &'a Stuff,
    sessions: Vec<Session>,
    rows: Vec<u32>,
    /// 照欄存：現在、比 4 週前、比 13 週前
    now: Vec<Vec<f32>>,
    change: [Vec<Vec<f32>>; 2],
    /// 現在的分數（當天標準化）、答案的名次、答案扣掉現在分數以後剩下的
    s: Vec<f32>,
    y: Vec<f32>,
    e: Vec<f32>,
    /// 全部的列（要給新分數的）：每一天的列、現在的分數
    pub days: Vec<Asked>,
}

pub struct Asked {
    pub date: NaiveDate,
    day: usize,
    quarter: usize,
    pub rows: Vec<u32>,
    s: Vec<f64>,
}

pub fn quarter(d: NaiveDate) -> usize {
    usize::try_from((d.year() - FIRST) * 4 + d.month0() as i32 / 3).expect("2010 年以後")
}

fn quarter_start(q: usize) -> NaiveDate {
    NaiveDate::from_ymd_opt(FIRST + q as i32 / 4, 1 + 3 * (q as u32 % 4), 1).expect("日期")
}

impl<'a> Arena<'a> {
    /// 只拿來算分數、不學的考場（300 名以外的股票）
    pub fn bare(data: &'a Dataset, stuff: &'a Stuff) -> Self {
        Self { data, stuff, sessions: Vec::new(), rows: Vec::new(), now: Vec::new(), change: [Vec::new(), Vec::new()], s: Vec::new(), y: Vec::new(), e: Vec::new(), days: Vec::new() }
    }

    /// `base`：每一列現在的分數（不在考場的是 NaN）；`rel`：答案；`until`：這天以後才知道的答案當作沒有
    pub fn new(data: &'a Dataset, stuff: &'a Stuff, dates: &[(NaiveDate, Vec<u32>)], base: &[f64], rel: &[f32], until: Option<NaiveDate>) -> Self {
        let mut out = Self::bare(data, stuff);
        for (date, rows) in dates {
            let (day, q) = (data.rows[rows[0] as usize].day as usize, quarter(*date));
            let mut s: Vec<f64> = rows.iter().map(|&i| base[i as usize]).collect();
            standardize(&mut s, std::slice::from_ref(&(0..rows.len())));
            out.days.push(Asked { date: *date, day, quarter: q, rows: rows.clone(), s });
            let known = |i: u32| rel[i as usize].is_finite() && data.rows[i as usize].known.is_some_and(|k| until.is_none_or(|u| k < u));
            let who: Vec<u32> = rows.iter().copied().filter(|&i| known(i)).collect();
            if who.len() < MIN_STOCKS {
                continue;
            }
            let mut s: Vec<f64> = who.iter().map(|&i| base[i as usize]).collect();
            standardize(&mut s, std::slice::from_ref(&(0..who.len())));
            let y = rank_labels(&who.iter().map(|&i| f64::from(rel[i as usize])).collect::<Vec<_>>());
            let n = who.len() as f64;
            let b = s.iter().zip(&y).map(|(s, y)| s * f64::from(*y)).sum::<f64>() / n;
            let e: Vec<f64> = s.iter().zip(&y).map(|(s, y)| f64::from(*y) - b * s).collect();
            let from = out.rows.len();
            let early = who.iter().all(|&i| data.rows[i as usize].known.is_some_and(|k| k < quarter_start(q + 1)));
            out.sessions.push(Session { day, quarter: q, early, at: from..from + who.len(), size: 1.0 / e.iter().map(|e| e * e).sum::<f64>().sqrt() });
            out.rows.extend(who);
            out.s.extend(s.iter().map(|v| *v as f32));
            out.y.extend(&y);
            out.e.extend(e.iter().map(|v| *v as f32));
        }
        let col = |c: usize, v: u8| -> Vec<f32> { out.rows.iter().map(|&i| stuff.value(i, (c as u16, v))).collect() };
        let all = |v: u8| -> Vec<Vec<f32>> { (0..stuff.width).map(|c| if stuff.cols.binary_search(&(c as u16)).is_ok() { col(c, v) } else { Vec::new() }).collect() };
        let (now, a, b) = (all(0), all(1), all(2));
        (out.now, out.change) = (now, [a, b]);
        out
    }

    /// 一個公式每季的成績：（整季平均, 只算下一季開始以前就知道答案的那幾天）。條件不成立的日子算 0
    pub fn grade(&self, f: &Formula, buf: &mut [Vec<f32>; 3]) -> [[f32; Q]; 2] {
        let mut sum = [[0.0f64; Q]; 2];
        let mut n = [[0u32; Q]; 2];
        for d in &self.sessions {
            let ic = if self.stuff.cond[d.day][usize::from(f.cond)] { self.day_ic(f, d, buf) } else { 0.0 };
            sum[0][d.quarter] += ic;
            n[0][d.quarter] += 1;
            if d.early {
                sum[1][d.quarter] += ic;
                n[1][d.quarter] += 1;
            }
        }
        std::array::from_fn(|k| std::array::from_fn(|q| if n[k][q] > 0 { (sum[k][q] / f64::from(n[k][q])) as f32 } else { f32::NAN }))
    }

    /// [`Self::grade`] 用的暫存
    pub fn buffers(&self) -> [Vec<f32>; 3] {
        let longest = self.sessions.iter().map(|d| d.at.len()).max().unwrap_or(0);
        std::array::from_fn(|_| vec![0.0; longest])
    }

    /// 一天：公式（扣掉平均和現在的分數）和剩下的答案的相關
    fn day_ic(&self, f: &Formula, d: &Session, buf: &mut [Vec<f32>; 3]) -> f64 {
        let n = d.at.len();
        let [a, b, v] = buf;
        self.fill(f.a, d, a);
        if f.op == 0 {
            v[..n].copy_from_slice(&a[..n]);
        } else {
            self.fill(f.b, d, b);
            let each = v[..n].iter_mut().zip(a[..n].iter().zip(&b[..n]));
            match f.op {
                1 => each.for_each(|(v, (a, b))| *v = a + b),
                2 => each.for_each(|(v, (a, b))| *v = a - b),
                3 => each.for_each(|(v, (a, b))| *v = a * b),
                4 => each.for_each(|(v, (a, b))| *v = a.max(*b)),
                5 => each.for_each(|(v, (a, b))| *v = a.min(*b)),
                _ => each.for_each(|(v, (a, b))| *v = if *b > 0.0 { *a } else { 0.0 }),
            }
        }
        let (s, e) = (&self.s[d.at.clone()], &self.e[d.at.clone()]);
        let (mut f1, mut f2, mut fs, mut fe) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..n {
            f1 += v[i];
            f2 += v[i] * v[i];
            fs += v[i] * s[i];
            fe += v[i] * e[i];
        }
        let (n, f1, f2, fs, fe) = (n as f64, f64::from(f1), f64::from(f2), f64::from(fs), f64::from(fe));
        let left = f2 - f1 * f1 / n - fs * fs / n;
        if left <= 1e-3 * n { 0.0 } else { fe * d.size / left.sqrt() }
    }

    fn fill(&self, p: (u16, u8), d: &Session, out: &mut [f32]) {
        let c = usize::from(p.0);
        let from = match p.1 {
            1 | 2 => &self.change[usize::from(p.1) - 1][c],
            _ => &self.now[c],
        };
        let (v, out) = (&from[d.at.clone()], &mut out[..d.at.len()]);
        match p.1 {
            3 => out.iter_mut().zip(v).for_each(|(o, v)| *o = v.abs()),
            4 => out.iter_mut().zip(v).for_each(|(o, v)| *o = v.max(0.0)),
            5 => out.iter_mut().zip(v).for_each(|(o, v)| *o = v.min(0.0)),
            _ => out.copy_from_slice(v),
        }
    }

    /// 用第 `q` 季開始以前就知道答案的日子，算現在的分數和這些公式的係數（第一個是現在的分數，不縮）
    fn fit(&self, q: usize, fs: &[Formula]) -> Vec<f64> {
        let w = fs.len() + 1;
        let (mut xx, mut xy, mut days) = (vec![0.0f64; w * w], vec![0.0f64; w], 0.0);
        for d in self.sessions.iter().filter(|d| d.quarter + 1 < q || (d.quarter + 1 == q && d.early)) {
            let rows = &self.rows[d.at.clone()];
            let n = rows.len() as f64;
            let mut x: Vec<Vec<f64>> = vec![self.s[d.at.clone()].iter().map(|v| f64::from(*v)).collect()];
            x.extend(fs.iter().map(|f| self.stuff.day(f, d.day, rows)));
            let y = &self.y[d.at.clone()];
            for a in 0..w {
                xy[a] += x[a].iter().zip(y).map(|(x, y)| x * f64::from(*y)).sum::<f64>() / n;
                for b in a..w {
                    let v = x[a].iter().zip(&x[b]).map(|(p, q)| p * q).sum::<f64>() / n;
                    xx[a * w + b] += v;
                    if a != b {
                        xx[b * w + a] += v;
                    }
                }
            }
            days += 1.0;
        }
        let pull = SHRINK / (days / PER_MONTH);
        let m: Vec<Vec<f64>> = (0..w).map(|a| (0..w).map(|b| xx[a * w + b] / days + if a == b && a > 0 { pull } else { 0.0 }).chain([xy[a] / days]).collect()).collect();
        solve(m)
    }

    /// 現在的分數加公式
    fn plus(&self, d: &Asked, fs: &[Formula], beta: &[f64]) -> Vec<f64> {
        let mut v: Vec<f64> = d.s.iter().map(|s| s * if fs.is_empty() { 1.0 } else { beta[0] }).collect();
        for (f, b) in fs.iter().zip(beta.get(1..).unwrap_or(&[])) {
            v.iter_mut().zip(self.stuff.day(f, d.day, &d.rows)).for_each(|(v, x)| *v += b * x);
        }
        v
    }

    /// 這一天的新分數：現在的分數加公式，標準化以後照現在的 λ 扣掉大小的影響
    pub fn say(&self, d: &Asked, fs: &[Formula], beta: &[f64]) -> Vec<f64> {
        let mut v = self.plus(d, fs, beta);
        let days = vec![0..d.rows.len()];
        standardize(&mut v, &days);
        neutralize(self.data, &Ask { year: 0, rows: d.rows.clone(), days }, &mut v, LAMBDA);
        v
    }

    /// 最近一年（知道答案的 52 個格子日）的公式值，用來看公式彼此像不像
    fn recent(&self, q: usize) -> Vec<&Session> {
        let v: Vec<&Session> = self.sessions.iter().filter(|d| d.quarter + 1 < q || (d.quarter + 1 == q && d.early)).collect();
        v[v.len().saturating_sub(52)..].to_vec()
    }
}

/// 試過的公式和它每季的成績（壓成 16 位元）
struct Tried {
    f: Formula,
    full: [i16; Q],
    early: [i16; Q],
}

impl Tried {
    fn new(f: Formula, g: [[f32; Q]; 2]) -> Self {
        let pack = |v: [f32; Q]| v.map(|x| if x.is_nan() { i16::MIN } else { (x * PACK).round().clamp(-32000.0, 32000.0) as i16 });
        Self { f, full: pack(g[0]), early: pack(g[1]) }
    }

    /// 第 `q` 季開始的時候看得到的成績
    fn z(&self, q: usize) -> f64 {
        let v = self.full[..q - 1].iter().chain(&self.early[q - 1..q]).filter(|x| **x != i16::MIN).map(|x| f64::from(*x));
        z_of(v)
    }
}

/// 一種設定：會不會想、每輪幾個
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Mind {
    learns: bool,
    round: usize,
    seed: u64,
}

/// 某一季開始時用的公式和係數
pub type Chosen = (Vec<Formula>, Vec<f64>);

/// 從第幾季開始想；每個公式至少要用到其中一個的線索（空的＝都可以）
#[derive(Debug, Clone, Copy)]
pub struct Route<'a> {
    pub start: usize,
    pub must: &'a [u16],
}

/// 時光機 B 的走法
const B: Route = Route { start: START, must: &[] };

/// 亂想一個公式。`must` 不是空的：其中一個位置換成它（只用一個線索的公式就是它；兩個線索的，哪一個位置用丟銅板決定）
fn dream(rng: &mut Rng, cols: &[u16], must: &[u16]) -> Formula {
    let mut f = Formula::random(rng, cols);
    if !must.is_empty() {
        let c = must[Formula::pick(rng, must.len())];
        if f.op == 0 || Formula::pick(rng, 2) == 0 { f.a.0 = c } else { f.b.0 = c }
        f = f.tidy();
    }
    f
}

/// 走一遍：每一季想一輪、挑公式。回傳兩種換法（門檻、很多個平均）在每一季開始時挑的
fn walk(a: &Arena, m: Mind, until: usize, p: Route) -> [Vec<Chosen>; 2] {
    let mut rng = Rng::new(SEED * 10 + m.seed + if m.learns { 1000 } else { 0 });
    let (mut tried, mut seen): (Vec<Tried>, HashSet<Formula>) = (Vec::new(), HashSet::new());
    let mut buf = a.buffers();
    let mut out = [Vec::new(), Vec::new()];
    for q in p.start..until {
        let mut order: Vec<(f64, usize)> = tried.iter().enumerate().map(|(k, t)| (t.z(q).abs(), k)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let best: Vec<Formula> = order.iter().take(BEST).map(|x| tried[x.1].f).collect();
        let mut new = Vec::with_capacity(m.round);
        while new.len() < m.round {
            let u = if m.learns && !best.is_empty() { rng.uniform() } else { 1.0 };
            let mut one = || best[Formula::pick(&mut rng, best.len())];
            let f = if u < 0.5 {
                let f = one();
                f.change(&mut rng, &a.stuff.cols)
            } else if u < 0.75 {
                let (f, g) = (one(), one());
                f.cross(g, &mut rng)
            } else {
                dream(&mut rng, &a.stuff.cols, p.must)
            };
            if seen.insert(f) {
                new.push(f);
            }
        }
        tried.extend(new.into_iter().map(|f| Tried::new(f, a.grade(&f, &mut buf))));
        // 這一輪想到的馬上可以用：它過去每一季的成績都是用那時候已經知道的答案算的
        let mut order: Vec<(f64, usize)> = tried.iter().enumerate().map(|(k, t)| (t.z(q).abs(), k)).collect();
        order.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let need = bar(tried.len());
        let recent = a.recent(q);
        let far = |have: &mut Vec<Vec<f64>>, f: &Formula| {
            let v: Vec<f64> = recent.iter().flat_map(|d| a.stuff.day(f, d.day, &a.rows[d.at.clone()])).collect();
            let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
            if size < 1e-9 {
                return false;
            }
            let v: Vec<f64> = v.into_iter().map(|x| x / size).collect();
            let ok = have.iter().all(|h| h.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>().abs() < ALIKE);
            if ok {
                have.push(v);
            }
            ok
        };
        for (k, (most, need)) in [(FEW, need), (MANY, 0.0)].into_iter().enumerate() {
            let (mut fs, mut have) = (Vec::new(), Vec::new());
            for (z, i) in order.iter().take(400) {
                if fs.len() == most || *z < need {
                    break;
                }
                if far(&mut have, &tried[*i].f) {
                    fs.push(tried[*i].f);
                }
            }
            let beta = if fs.is_empty() { Vec::new() } else { a.fit(q, &fs) };
            out[k].push((fs, beta));
        }
    }
    out
}

/// 第 `q` 季用哪一次挑的：每季換，或每年一月換
fn in_force(v: &[Chosen], q: usize, yearly: bool, start: usize) -> &Chosen {
    let k = q - start;
    &v[if yearly { k - k % 4 } else { k }]
}

/// 一種做法：會不會想、每輪幾個、門檻或很多個平均、每季或每年
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Way {
    pub learns: bool,
    pub round: usize,
    pub many: bool,
    pub yearly: bool,
}

impl Way {
    fn all() -> Vec<Self> {
        // 照「換得少、試得少、門檻、亂想」排：差不多的時候選前面的
        let mut v = Vec::new();
        for yearly in [true, false] {
            for round in ROUNDS {
                for many in [false, true] {
                    for learns in [false, true] {
                        v.push(Self { learns, round, many, yearly });
                    }
                }
            }
        }
        v
    }

    fn describe(&self) -> String {
        format!(
            "{}、每輪 {} 個、{}、{}",
            if self.learns { "會想" } else { "亂想" },
            self.round,
            if self.many { "最好的 50 個平均" } else { "過門檻才用" },
            if self.yearly { "每年換" } else { "每季換" }
        )
    }
}

/// 全部走一遍的結果：每種「想法」5 組亂數各自每季挑的公式
pub struct Walks {
    start: usize,
    all: Vec<(Mind, [Vec<Chosen>; 2])>,
}

impl Walks {
    pub fn run(a: &Arena, minds: &[Mind], threads: usize, until: usize) -> Result<Self> {
        Self::along(a, minds, threads, until, B)
    }

    pub fn along(a: &Arena, minds: &[Mind], threads: usize, until: usize, p: Route) -> Result<Self> {
        // 大的先做
        let mut jobs = minds.to_vec();
        jobs.sort_by_key(|m| std::cmp::Reverse(m.round));
        Ok(Self { start: p.start, all: jobs.iter().copied().zip(par(threads, &jobs, || Ok(()), |(), m| Ok(walk(a, *m, until, p)))?).collect() })
    }

    /// 一種做法的 5 組亂數各自每季挑的
    fn of(&self, w: Way) -> Vec<&Vec<Chosen>> {
        self.all.iter().filter(|(m, _)| (m.learns, m.round) == (w.learns, w.round)).map(|(_, v)| &v[usize::from(w.many)]).collect()
    }

    /// 最後一季用的公式（寫成字）
    pub fn last(&self, w: Way, names: &[String]) -> Vec<Vec<String>> {
        self.of(w).iter().map(|v| in_force(v, self.start + v.len() - 1, w.yearly, self.start).0.iter().map(|f| f.describe(names)).collect()).collect()
    }

    /// 一種做法這一天的分數，還沒有標準化、也還沒扣掉大小的影響：5 組亂數平均
    pub fn before_flat(&self, a: &Arena, d: &Asked, w: Way) -> Vec<f64> {
        let mine = self.of(w);
        let mut sum = vec![0.0; d.rows.len()];
        for v in &mine {
            let (fs, beta) = in_force(v, d.quarter, w.yearly, self.start);
            sum.iter_mut().zip(a.plus(d, fs, beta)).for_each(|(s, v)| *s += v / mine.len() as f64);
        }
        sum
    }

    /// 一種做法每一天的新分數：5 組亂數平均
    pub fn scores(&self, a: &Arena, days: &[Asked], w: Way, threads: usize) -> Result<Vec<Vec<f64>>> {
        let mine = self.of(w);
        par(threads, &days.iter().collect::<Vec<_>>(), || Ok(()), |(), d| {
            let mut sum = vec![0.0; d.rows.len()];
            for v in &mine {
                let (fs, beta) = in_force(v, d.quarter, w.yearly, self.start);
                sum.iter_mut().zip(a.say(d, fs, beta)).for_each(|(s, v)| *s += v / mine.len() as f64);
            }
            Ok(sum)
        })
    }
}

/// 每一天（新的, 原本的）排名相關
pub fn compare(rel: &[f32], days: &[Asked], new: &[Vec<f64>], old: &[Vec<f64>]) -> Vec<(NaiveDate, f64, f64)> {
    days.iter()
        .zip(new.iter().zip(old))
        .filter_map(|(d, (new, old))| {
            let who: Vec<usize> = (0..d.rows.len()).filter(|&k| rel[d.rows[k] as usize].is_finite()).collect();
            let y: Vec<f64> = who.iter().map(|&k| f64::from(rel[d.rows[k] as usize])).collect();
            let of = |v: &[f64]| rank_corr(&who.iter().map(|&k| v[k]).collect::<Vec<_>>(), &y);
            (who.len() >= MIN_STOCKS).then(|| (d.date, of(new), of(old)))
        })
        .collect()
}

pub fn gain(v: &[(NaiveDate, f64, f64)], years: Range<i32>) -> Vec<(NaiveDate, f64)> {
    v.iter().filter(|x| years.contains(&x.0.year())).map(|x| (x.0, x.1 - x.2)).collect()
}

pub struct Setup {
    pub data: Dataset,
    pub stuff: Stuff,
    pub dates: Vec<(NaiveDate, Vec<u32>)>,
    pub base: Vec<f64>,
    pub beyond: Vec<(NaiveDate, Vec<u32>)>,
    pub beyond_base: Vec<f64>,
}

/// 每一天要給分數的股票和現在的分數（當天標準化）
pub fn asked(data: &Dataset, dates: &[(NaiveDate, Vec<u32>)], base: &[f64]) -> Vec<Asked> {
    dates
        .iter()
        .map(|(date, rows)| {
            let mut s: Vec<f64> = rows.iter().map(|&i| base[i as usize]).collect();
            standardize(&mut s, std::slice::from_ref(&(0..rows.len())));
            Asked { date: *date, day: data.rows[rows[0] as usize].day as usize, quarter: quarter(*date), rows: rows.clone(), s }
        })
        .collect()
}

pub fn setup(work: &Path) -> Result<Setup> {
    let data = load(work)?;
    let stuff = Stuff::new(&data, work)?;
    let g = Grounds::new(&data, work)?;
    let mut base = vec![f64::NAN; data.rows.len()];
    for part in ["early", "final"] {
        let (wide, span) = (wide_rank(&data, work, part)?, years(part)?);
        let v = scores(&data, &wide, &work.join(format!("votes_{part}")), span, Model::Now, true, 0.0)?;
        v.into_iter().enumerate().filter(|x| x.1.is_finite()).for_each(|(i, v)| base[i] = v);
    }
    let take = |v: &[Range<usize>], ok: &dyn Fn(u32) -> bool| -> Vec<(NaiveDate, Vec<u32>)> {
        g.dates.iter().zip(v).map(|(d, r)| (*d, g.rows[r.clone()].iter().copied().filter(|&i| ok(i)).collect::<Vec<u32>>())).filter(|x| x.1.len() >= MIN_STOCKS).collect()
    };
    let dates = take(&g.main, &|i| base[i as usize].is_finite());
    // 新考場的現在分數：上線的三個配方（2 個亂數、只用網路）
    let mut beyond_base = vec![f64::NAN; data.rows.len()];
    let n = replay::everyone().len();
    let mut sum = vec![0.0f64; g.rows.len()];
    for k in n - RECIPES.len()..n {
        sum.iter_mut().zip(replay::read_scores(work, k, g.rows.len())?).for_each(|(s, v)| *s += f64::from(v));
    }
    g.rows.iter().zip(sum).for_each(|(&i, v)| beyond_base[i as usize] = v);
    let beyond = take(&g.beyond, &|_| true);
    Ok(Setup { data, stuff, dates, base, beyond, beyond_base })
}

pub fn minds(ways: &[Way]) -> Vec<Mind> {
    let mut v: Vec<Mind> = Vec::new();
    for w in ways {
        for seed in 0..SEEDS {
            let m = Mind { learns: w.learns, round: w.round, seed };
            if !v.contains(&m) {
                v.push(m);
            }
        }
    }
    v
}

/// 檢查：一、刪掉 2019 年以後才知道的答案重走，以前的決定和分數一個都不能變；二、假答案的進步在 0 附近
pub fn check(work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let t = setup(work)?;
    println!("[{:>4.0}s] 原料 {} 個線索、{} 天", t0.elapsed().as_secs_f64(), t.stuff.cols.len(), t.dates.len());
    let rel: Vec<f32> = t.data.rows.iter().map(|r| r.rel).collect();
    let cut = NaiveDate::from_ymd_opt(2019, 1, 1).expect("日期");
    let ways = [Way { learns: true, round: 500, many: true, yearly: false }, Way { learns: false, round: 500, many: false, yearly: false }];
    let until = quarter(cut) + 1;
    let run = |known: Option<NaiveDate>| -> Result<Vec<Vec<Vec<f64>>>> {
        let a = Arena::new(&t.data, &t.stuff, &t.dates, &t.base, &rel, known);
        let w = Walks::run(&a, &minds(&ways), threads, until)?;
        let k = (a.days.partition_point(|d| d.quarter < START), a.days.partition_point(|d| d.quarter < until));
        ways.iter().map(|way| w.scores(&a, &a.days[k.0..k.1], *way, threads)).collect()
    };
    let (a, b) = (run(None)?, run(Some(cut))?);
    let same = a.iter().flatten().flatten().zip(b.iter().flatten().flatten()).filter(|(x, y)| x.to_bits() == y.to_bits()).count();
    let all = a.iter().flatten().flatten().count();
    println!("[{:>4.0}s] 刪掉 2019 年以後才知道的答案重走：{all} 個分數，一模一樣的 {same} 個 → {}", t0.elapsed().as_secs_f64(), if same == all { "沒有偷看" } else { "偷看了" });
    ensure!(same == all, "會偷看未來");
    let mut ts = [Vec::new(), Vec::new()];
    for seed in 1..=6 {
        let fake = newdata::swapped_often(&t.data, seed);
        let a = Arena::new(&t.data, &t.stuff, &t.dates, &t.base, &fake, None);
        let w = Walks::run(&a, &minds(&ways), threads, Q)?;
        let k = a.days.partition_point(|d| d.quarter < START);
        let old: Vec<Vec<f64>> = a.days[k..].iter().map(|d| a.say(d, &[], &[])).collect();
        for (way, ts) in ways.into_iter().zip(&mut ts) {
            let q = quarters(&gain(&compare(&fake, &a.days[k..], &w.scores(&a, &a.days[k..], way, threads)?, &old), 2012..2027));
            println!("[{:>4.0}s] 假答案第 {seed} 次、{}：多 {:+.4}（t {:+.2}）", t0.elapsed().as_secs_f64(), way.describe(), mean(q.iter().copied()), or_zero(t_stat(&q)));
            ts.push(or_zero(t_stat(&q)));
        }
    }
    for (way, ts) in ways.iter().zip(&ts) {
        let z = mean(ts.iter().copied()) * (ts.len() as f64).sqrt();
        println!("假答案、{}：t 平均 {:+.2}，合起來 {z:+.2}（要在 ±2 以內）", way.describe(), mean(ts.iter().copied()));
        ensure!(z.abs() <= 2.0, "假答案也會進步，程式有問題");
    }
    println!("檢查全部通過");
    Ok(())
}

/// 考試挑出來、已經上線的那一種再走一次，只為了拿 2020 年起每一天的名單（由最看好排起）：[原本的, 新的]。
/// 不挑、不改設定；名單的平均漲跌要和考試存的一模一樣才給
pub fn lists(work: &Path, threads: usize) -> Result<[super::exits::Lists; 2]> {
    let pick = Way { learns: false, round: 5000, many: true, yearly: true };
    let saved: Value = serde_json::from_slice(&std::fs::read(OUT)?)?;
    ensure!(saved["pick"] == pick.describe(), "和考試挑的不是同一種");
    let t0 = Instant::now();
    let t = setup(work)?;
    let rel: Vec<f32> = t.data.rows.iter().map(|r| r.rel).collect();
    let a = Arena::new(&t.data, &t.stuff, &t.dates, &t.base, &rel, None);
    let w = Walks::run(&a, &minds(&[pick]), threads, Q)?;
    println!("[{:>4.0}s] 走完了", t0.elapsed().as_secs_f64());
    let days = &a.days[a.days.partition_point(|d| d.date.year() < 2020)..];
    let score = [days.iter().map(|d| a.say(d, &[], &[])).collect::<Vec<_>>(), w.scores(&a, days, pick, threads)?];
    let sid = |i: u32| t.data.sids[t.data.rows[i as usize].sid as usize].as_str();
    // 和考試存的名單成績對一次
    let full = score.each_ref().map(|s| {
        let mut v = vec![f64::NAN; t.data.rows.len()];
        days.iter().zip(s).for_each(|(d, s)| d.rows.iter().zip(s).for_each(|(&i, s)| v[i as usize] = *s));
        v
    });
    let pairs: Vec<_> = days
        .iter()
        .filter_map(|d| {
            let l = (d.date, d.rows.iter().map(|&i| i as usize).collect::<Vec<usize>>());
            Some((d.date, marks(&ones(&t.data, &l, &full[0]))?, marks(&ones(&t.data, &l, &full[1]))?))
        })
        .collect();
    ensure!(widen(&pairs)["all"] == saved["lists"]["all"], "名單的成績和考試存的不一樣");
    println!("名單的成績和考試存的一模一樣（{} 天）", pairs.len());
    Ok(score.map(|s| {
        days.iter()
            .zip(s)
            .map(|(d, s)| {
                let mut who: Vec<usize> = (0..d.rows.len()).filter(|&k| s[k].is_finite()).collect();
                who.sort_by(|&a, &b| s[b].total_cmp(&s[a]).then_with(|| sid(d.rows[a]).cmp(sid(d.rows[b]))));
                (d.date, who.into_iter().map(|k| sid(d.rows[k]).to_string()).collect())
            })
            .collect()
    }))
}

/// 每一季都一樣（例如一條公式都沒用上）時 t 算不出來：就是沒有差別
pub fn or_zero(t: f64) -> f64 {
    if t.is_nan() { 0.0 } else { t }
}

/// 正式走一遍：2013–2019 年挑設定，2020–2026 年驗證，新考場 2016–2026 年只看挑出來的那一種
pub fn exam(work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let t0 = Instant::now();
    let t = setup(work)?;
    let rel: Vec<f32> = t.data.rows.iter().map(|r| r.rel).collect();
    let a = Arena::new(&t.data, &t.stuff, &t.dates, &t.base, &rel, None);
    println!("[{:>4.0}s] 原料 {} 個線索、{} 天、學的列 {}", t0.elapsed().as_secs_f64(), t.stuff.cols.len(), t.dates.len(), a.rows.len());
    let ways = Way::all();
    let w = Walks::run(&a, &minds(&ways), threads, Q)?;
    println!("[{:>4.0}s] 走完了", t0.elapsed().as_secs_f64());
    let k = a.days.partition_point(|d| d.quarter < START);
    let days = &a.days[k..];
    let old: Vec<Vec<f64>> = days.iter().map(|d| a.say(d, &[], &[])).collect();
    let mut rows = Vec::new();
    for way in &ways {
        let c = compare(&rel, days, &w.scores(&a, days, *way, threads)?, &old);
        rows.push(c);
    }
    // 只用 2013–2019 年挑
    let early: Vec<Vec<f64>> = rows.iter().map(|c| quarters(&gain(c, 2013..2020))).collect();
    let best = (0..ways.len()).max_by(|&x, &y| mean(early[x].iter().copied()).total_cmp(&mean(early[y].iter().copied()))).expect("有設定");
    let close = |k: usize| {
        let d: Vec<f64> = early[best].iter().zip(&early[k]).map(|(a, b)| a - b).collect();
        k == best || or_zero(t_stat(&d)) < 1.0
    };
    let pick = (0..ways.len()).find(|&k| close(k)).expect("至少最好的自己");
    let table: Vec<Value> = ways
        .iter()
        .zip(&rows)
        .map(|(way, c)| json!({ "way": way.describe(), "2013-2019": verdict(&gain(c, 2013..2020)), "2020-2026": verdict(&gain(c, 2020..2027)) }))
        .collect();
    for (k, v) in table.iter().enumerate() {
        let of = |y: &str| (num(&v[y], "quarterly"), num(&v[y], "t"));
        println!("{} {}：2013–2019 {:+.4}（t {:+.2}）｜2020–2026 {:+.4}（t {:+.2}）", if k == pick { "→" } else if k == best { "＊" } else { "　" }, ways[k].describe(), of("2013-2019").0, of("2013-2019").1, of("2020-2026").0, of("2020-2026").1);
    }
    // 新考場：只算挑出來的
    let b = Arena::bare(&t.data, &t.stuff);
    let asked = asked(&t.data, &t.beyond.iter().filter(|d| d.0.year() >= 2016).cloned().collect::<Vec<_>>(), &t.beyond_base);
    let plain: Vec<Vec<f64>> = asked.iter().map(|d| b.say(d, &[], &[])).collect();
    let beyond = compare(&rel, &asked, &w.scores(&b, &asked, ways[pick], threads)?, &plain);
    // 名單
    let new = w.scores(&a, days, ways[pick], threads)?;
    let mut full = [vec![f64::NAN; t.data.rows.len()], vec![f64::NAN; t.data.rows.len()]];
    for (d, (n, o)) in days.iter().zip(new.iter().zip(&old)) {
        d.rows.iter().zip(n.iter().zip(o)).for_each(|(&i, (n, o))| (full[0][i as usize], full[1][i as usize]) = (*o, *n));
    }
    let pairs: Vec<_> = days
        .iter()
        .filter(|d| d.date.year() >= 2020)
        .filter_map(|d| {
            let l = (d.date, d.rows.iter().map(|&i| i as usize).collect::<Vec<usize>>());
            Some((d.date, marks(&ones(&t.data, &l, &full[0]))?, marks(&ones(&t.data, &l, &full[1]))?))
        })
        .collect();
    let lists = widen(&pairs);
    let main = verdict(&gain(&rows[pick], 2020..2027));
    let far = verdict(&gain(&beyond, 2016..2027));
    let hit = (num(&lists["up_top"], "mean") + num(&lists["up_bottom"], "mean")) / 2.0;
    let better = num(&main, "quarterly") > 0.0 && num(&main, "t") >= 2.0;
    // 真的要贏過假的：從頭到尾配同一檔的假答案，走同一種設定
    let mut fakes = Vec::new();
    for seed in 1..=if better { FAKES } else { 0 } {
        let fake = newdata::swapped(&t.data, seed);
        let f = Arena::new(&t.data, &t.stuff, &t.dates, &t.base, &fake, None);
        let walked = Walks::run(&f, &minds(&ways[pick..=pick]), threads, Q)?;
        let plain: Vec<Vec<f64>> = f.days[k..].iter().map(|d| f.say(d, &[], &[])).collect();
        let got = verdict(&gain(&compare(&fake, &f.days[k..], &walked.scores(&f, &f.days[k..], ways[pick], threads)?, &plain), 2020..2027));
        println!("[{:>4.0}s] 假的第 {seed} 次：2020–2026 {:+.4}（t {:+.2}）", t0.elapsed().as_secs_f64(), num(&got, "quarterly"), num(&got, "t"));
        fakes.push(or_zero(num(&got, "t")));
    }
    let cadence = better && fakes.iter().all(|f| num(&main, "t") > *f);
    let adopt = cadence && num(&main, "t") >= bar(6) && num(&far, "quarterly") >= 0.0 && hit >= -0.005;
    let last = w.last(ways[pick], &t.stuff.names);
    let used: Vec<usize> = w.all.iter().map(|(_, v)| v[0].iter().filter(|c| !c.0.is_empty()).count()).collect();
    println!("新考場 2016–2026：{:+.4}（t {:+.2}）；名單兩邊平均 {:+.2} 個百分點", num(&far, "quarterly"), num(&far, "t"), 100.0 * hit);
    println!("自己改進有沒有用（t ≥ 2、贏過每一次假的）：{}；放進現在的預測（t ≥ {:.2}）：{}", if cadence { "有" } else { "沒有" }, bar(6), if adopt { "過" } else { "沒過" });
    let v = json!({
        "plan": "docs/preregistration/stock_replay.md", "part": "B", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "clues": t.stuff.cols.len(),
        "ways": table, "best": ways[best].describe(), "pick": ways[pick].describe(), "main": main, "beyond": far, "lists": lists, "hit": hit, "fakes_t": fakes, "helps": cadence, "adopt": adopt,
        "last": last, "quarters_with_formulas_over_the_bar": used, "seconds": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&v)?)?;
    println!("[{:>4.0}s] 寫進 {OUT}", t0.elapsed().as_secs_f64());
    Ok(())
}

/// 把考試的每一個考試日（原料、現在的分數、答案）搬進每晚接著學用的資料庫（docs/preregistration/stock_think_live.md）
pub fn export(work: &Path, dir: &Path) -> Result<()> {
    let t0 = Instant::now();
    let Setup { data, stuff, dates, base, .. } = setup(work)?;
    let store = Store::open(dir)?;
    ensure!(store.dates()?.is_empty(), "{} 裡已經有考試日了", dir.join(DB_FILE).display());
    let ends = [(WIDTH, Source::Core), (fresh::N, Source::Fresh), (second::N, Source::Second), (newdata::N, Source::Official)];
    let from = |c: usize| {
        let mut end = 0;
        ends.iter().find(|(n, _)| {
            end += n;
            c < end
        }).map_or(Source::Books, |x| x.1)
    };
    let clues: Vec<Clue> = stuff.cols.iter().map(|&c| Clue { name: stuff.names[usize::from(c)].clone(), from: from(usize::from(c)) }).collect();
    store.set("clues", &clues)?;
    let made = format!("考試的資料（{}）", chrono::Local::now().format("%Y-%m-%d %H:%M"));
    // 答案 20 個交易日後知道；停牌的多等兩週，之後就不等了
    let late = data.days.len().saturating_sub(6);
    // 考試的資料建好時，最後幾天有一半的股票還沒補到（所以沒有進考試的成績）：那幾天不搬，每晚的程式用補齊的資料重算
    let mut sizes: Vec<usize> = dates.iter().map(|d| d.1.len()).collect();
    sizes.drain(..sizes.len().saturating_sub(52));
    sizes.sort_unstable();
    let whole = dates.iter().rposition(|d| d.1.len() * 10 >= sizes[sizes.len() / 2] * 9).expect("有齊全的日子") + 1;
    println!("資料不齊、不搬的：{:?}", dates[whole..].iter().map(|d| (d.0, d.1.len())).collect::<Vec<_>>());
    store.whole(|| {
        for (date, rows) in &dates[..whole] {
            let k = data.rows[rows[0] as usize].day as usize;
            let mut x = Vec::with_capacity(clues.len() * 3 * rows.len());
            for &c in &stuff.cols {
                for before in [None, Some(0), Some(1)] {
                    x.extend(rows.iter().map(|&i| {
                        let i = before.map_or(i, |b: usize| Some(stuff.before[b][i as usize]).filter(|b| *b != NONE).unwrap_or(i));
                        stuff.x[i as usize * stuff.width + usize::from(c)]
                    }));
                }
            }
            let mut state = [0.0; 3];
            state.copy_from_slice(&data.x[rows[0] as usize * WIDTH + MARKET..][..3]);
            let answers: Vec<_> = rows.iter().map(|&i| &data.rows[i as usize]).map(|r| r.known.filter(|_| r.rel.is_finite()).map(|k| (r.rel, k))).collect();
            let day = Day {
                date: *date,
                sids: rows.iter().map(|&i| data.sids[data.rows[i as usize].sid as usize].clone()).collect(),
                base: rows.iter().map(|&i| base[i as usize]).collect(),
                m: rows.iter().map(|&i| data.rows[i as usize].m).collect(),
                state,
                block: Block { n: rows.len(), x, cond: stuff.cond[k] },
                done: k < late || answers.iter().all(Option::is_some),
                answers,
            };
            store.put(&day, &made)?;
        }
        Ok(())
    })?;
    let v = store.dates()?;
    println!("[{:>4.0}s] 搬了 {} 個考試日（{}～{}，答案齊的 {} 個）、{} 個線索 → {}", t0.elapsed().as_secs_f64(), v.len(), v[0].0, v[v.len() - 1].0, v.iter().filter(|d| d.1).count(), clues.len(), dir.join(DB_FILE).display());
    Ok(())
}

/// 每晚用的程式重走一遍：站在 2026 年第一天，挑出來的 5 × 50 個公式要和考試時記下來的一模一樣
pub fn same(dir: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let store = Store::open(dir)?;
    let names: Vec<String> = store.clues()?.into_iter().map(|c| c.name).collect();
    let mut all = Vec::new();
    store.each(store.dates()?.into_iter().filter(|d| d.1).map(|d| d.0), |s| all.push(s))?;
    let at = quarter_start(quarter(NaiveDate::from_ymd_opt(2026, 1, 1).expect("日期")));
    let kept: Vec<_> = build::retrace(&all, names.len(), at, threads)?.into_iter().map(|k| k.0).collect();
    drop(all);
    println!("[{:>4.0}s] 重走到 {at}", t0.elapsed().as_secs_f64());
    let got: Vec<Vec<String>> = build::minds(&store, &kept, at)?.iter().map(|m| m.formulas.iter().map(|f| f.describe(&names)).collect()).collect();
    let exam: Vec<Vec<String>> = serde_json::from_value(serde_json::from_str::<Value>(&std::fs::read_to_string(OUT)?)?["last"].clone())?;
    let ok: Vec<usize> = got.iter().zip(&exam).map(|(a, b)| a.iter().zip(b).filter(|(a, b)| a == b).count()).collect();
    println!("[{:>4.0}s] 每一組 50 個裡，和考試時同一個位置、同一個公式的：{ok:?}", t0.elapsed().as_secs_f64());
    ensure!(got == exam, "和考試挑的不一樣，例如 {:?} 對 {:?}", got.iter().flatten().zip(exam.iter().flatten()).find(|(a, b)| a != b), exam.len());
    println!("一模一樣");
    Ok(())
}

/// 每晚用的程式重算最近幾個考試日（`part`：要幾個），每一格都要和考試的一樣
pub fn same_days(db: &Path, dir: &Path, part: usize, threads: usize) -> Result<()> {
    let store = Store::open(dir)?;
    let clues = store.clues()?;
    let model = fincial_app::stockrank::live::Model::load(&db.parent().unwrap_or(Path::new(".")).join(fincial_app::stockrank::live::MODEL_FILE))?;
    let days: Vec<NaiveDate> = store.dates()?.into_iter().map(|d| d.0).collect();
    for d in days.iter().rev().step_by(4).take(part) {
        let t0 = Instant::now();
        let old = store.day(*d)?.expect("有這一天");
        let new = table::make(db, &model, &clues, *d, false, threads)?;
        ensure!(old.sids == new.sids, "{d} 的股票不一樣：{} 檔對 {} 檔", old.sids.len(), new.sids.len());
        let n = old.sids.len();
        let mut off: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
        for (k, (a, b)) in old.block.x.iter().zip(&new.x).enumerate() {
            if a != b {
                *off.entry(format!("{}{}", clues[k / n / 3].name, ["", "（4 週前）", "（13 週前）"][k / n % 3])).or_default() += 1;
            }
        }
        let which: Vec<String> = (0..old.block.x.len()).filter(|&k| k / n % 3 == 0 && old.block.x[k] != new.x[k]).map(|k| format!("{}|{}|{}|{}", clues[k / n / 3].name, old.sids[k % n], old.block.x[k], new.x[k])).collect();
        std::fs::write(dir.join(format!("off_{d}.txt")), which.join("\n"))?;
        let far = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let size = old.m.iter().zip(&new.m).filter(|(a, b)| a != b).count();
        let cond = learn::conditions(&store.states(*d)?, new.state);
        let got = table::answers(db, &old.sids.iter().map(|s| (*d, s.clone())).collect::<Vec<_>>(), threads)?;
        let answers = old.answers.iter().zip(&got).filter(|(a, b)| a.is_some() && a != b).count();
        println!(
            "{d}：{n} 檔 × {} 個線索 × 3，不一樣的 {} 格 {:?}；分數最多差 {:.1e}；平常幅度不一樣的 {size} 檔；大盤條件{}；答案（考試時已經知道的 {} 個）不一樣的 {answers} 個；{:.0} 秒",
            clues.len(),
            off.values().sum::<usize>(),
            off.iter().take(12).collect::<Vec<_>>(),
            far(&old.base, &new.base),
            if cond == old.block.cond { "一樣" } else { "不一樣" },
            old.answers.iter().flatten().count(),
            t0.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_choice_only_uses_quarters_that_are_known() {
        let mut full = [[0.01f32; Q], [0.01; Q]];
        full[0][10] = 9.0; // 第 10 季整季的成績，第 11 季開始時還不知道
        full[0][3] = 0.02;
        let t = Tried::new(Formula { a: (0, 0), op: 0, b: (0, 0), cond: 0 }, full);
        let mut same = full;
        same[0][10] = -5.0;
        same[0][20] = 4.0;
        let u = Tried::new(t.f, same);
        assert_eq!(t.z(11).to_bits(), u.z(11).to_bits());
        assert!(t.z(12) != u.z(12));
        assert_eq!((quarter(quarter_start(11)), quarter_start(11).to_string()), (11, "2012-10-01".into()));
    }

    #[test]
    fn new_clues_can_be_required_without_changing_the_old_way() {
        let cols: Vec<u16> = (0..40).collect();
        let (mut a, mut b) = (Rng::new(5), Rng::new(5));
        // 沒有指定的時候，和原本亂想的一模一樣
        assert!((0..2000).all(|_| dream(&mut a, &cols, &[]) == Formula::random(&mut b, &cols)));
        let must = [38u16, 39];
        let v: Vec<Formula> = (0..4000).map(|_| dream(&mut a, &cols, &must)).collect();
        assert!(v.iter().all(|f| must.contains(&f.a.0) || (f.op > 0 && must.contains(&f.b.0))));
        // 只用一個線索的也有；兩個線索的，另一個大多是原本的
        assert!(v.iter().any(|f| f.op == 0));
        let two: Vec<&Formula> = v.iter().filter(|f| f.op > 0).collect();
        let old = two.iter().filter(|f| !must.contains(&f.a.0) || !must.contains(&f.b.0)).count();
        assert!(old * 10 > two.len() * 9, "{old} / {}", two.len());
        assert!(v.iter().all(|f| f.tidy() == *f), "同一個公式只有一種寫法");
    }

    #[test]
    fn clues_can_be_added_after_the_old_ones() {
        let stuff = Stuff { x: vec![1, 2, 3, 4], width: 2, names: vec!["甲".into(), "乙".into()], cols: vec![1], before: [vec![NONE, 0], vec![NONE, NONE]], cond: vec![[true; 7]] };
        let (mut s, new) = stuff.with(&["丙"]);
        assert_eq!((new.as_slice(), s.cols.as_slice(), s.names.len()), ([2u16].as_slice(), [1u16, 2].as_slice(), 3));
        s.put(&new, |i, _| 8000 * (i as i16 + 1));
        assert_eq!(s.x, [1, 2, 8000, 3, 4, 16000]);
        assert_eq!((s.value(1, (2, 0)), s.value(1, (2, 1)), s.value(0, (2, 1))), (2.0, 1.0, 0.0));
    }
}

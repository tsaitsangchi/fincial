//! 時光機 A：核心 AI 自己想「怎麼學」（docs/preregistration/stock_replay.md 的 A）。
//!
//! 點子是隨機產生的配方；每個點子每年只用以前的例子訓練，分數存成檔案。接著從 2012 年一天一天走到 2026 年，
//! 照寫死的規則想點子、試點子、換做法，每一步只看得到那天以前已經知道結果的成績。

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockrank::data::{Dataset, Fold, by_day, new_year, par};
use fincial_app::stockrank::lists::MIN_STOCKS;
use fincial_app::stockrank::live::RECIPES;
use fincial_app::stockrank::model::{COLD, EPOCHS, HIDDEN, LR, Recipe, WD, learn, rank_corr, standardize};
use fincial_app::trials::bar;
use fincial_nn::Rng;
use fincial_nn::batch::Table;
use serde_json::{Value, json};

use fincial_app::stockthink::formula::{solve, z_of};
use super::{load, mean, newdata, num, quarters, t_stat, verdict, wide_rank, years};

/// 隨機的點子有幾個（不算起點）、每個幾個亂數
pub const POOL: usize = 96;
pub const SEEDS: u64 = 2;
pub const SEED: u64 = 20_261_224;
pub const SPAN: std::ops::Range<i32> = 2010..2027;

/// 第 0 個是起點，後面是隨機改 1～4 個地方的點子；和上線的一樣的不要
pub fn ideas() -> Vec<Recipe> {
    let mut rng = Rng::new(SEED);
    let mut out = vec![Recipe::start()];
    while out.len() < 1 + POOL {
        let mut r = Recipe::start().mutate(&mut rng);
        if rng.uniform() < 0.5 {
            r = r.mutate(&mut rng);
        }
        if !out.contains(&r) && !RECIPES.contains(&r) {
            out.push(r);
        }
    }
    out
}

/// 點子後面接上線的三個配方（參考線）
pub fn everyone() -> Vec<Recipe> {
    ideas().into_iter().chain(RECIPES).collect()
}

/// 兩個考場：一天一段，先主考場、再新考場
pub struct Grounds {
    /// 照日子排的列；`main[k]`、`beyond[k]` 是第 k 天在 `rows` 裡的哪一段
    pub rows: Vec<u32>,
    pub dates: Vec<NaiveDate>,
    pub main: Vec<std::ops::Range<usize>>,
    pub beyond: Vec<std::ops::Range<usize>>,
}

impl Grounds {
    pub fn new(data: &Dataset, work: &Path) -> Result<Self> {
        let mut out = Self { rows: Vec::new(), dates: Vec::new(), main: Vec::new(), beyond: Vec::new() };
        for part in ["early", "final"] {
            let (wide, span) = (wide_rank(data, work, part)?, years(part)?);
            for d in by_day(&data.rows) {
                let date = data.days[data.rows[d.start].day as usize];
                if !span.contains(&date.year()) {
                    continue;
                }
                let a = out.rows.len();
                out.rows.extend(d.clone().filter(|&i| wide[i] > 0).map(|i| i as u32));
                let b = out.rows.len();
                out.rows.extend(d.filter(|&i| wide[i] == 0 && !data.rows[i].hot()).map(|i| i as u32));
                out.dates.push(date);
                out.main.push(a..b);
                out.beyond.push(b..out.rows.len());
            }
        }
        ensure!(out.dates.is_sorted(), "日子沒有照順序");
        Ok(out)
    }

    /// 某一年的列在 `rows` 裡的哪一段
    fn year(&self, y: i32) -> std::ops::Range<usize> {
        let k = |y: i32| self.dates.partition_point(|d| d.year() < y);
        let at = |k: usize| self.main.get(k).map_or(self.rows.len(), |r| r.start);
        at(k(y))..at(k(y + 1))
    }
}

pub fn score_file(work: &Path, k: usize) -> PathBuf {
    work.join("replay").join(format!("idea_{k:03}.bin"))
}

/// 每個點子每年訓練、把分數存起來（兩個考場各自當天標準化、兩個亂數平均）；存過的跳過
pub fn train(work: &Path, threads: usize, upto: usize) -> Result<()> {
    let t0 = Instant::now();
    let data = load(work)?;
    let g = Grounds::new(&data, work)?;
    let n = |v: &[std::ops::Range<usize>]| v.iter().map(ExactSizeIterator::len).sum::<usize>();
    println!("{} 天（{}～{}）、主考場 {} 列、新考場 {} 列", g.dates.len(), g.dates[0], g.dates[g.dates.len() - 1], n(&g.main), n(&g.beyond));
    std::fs::create_dir_all(work.join("replay"))?;
    let folds: Vec<Fold> = par(threads, &SPAN.collect::<Vec<_>>(), || Ok(()), |(), y| Ok(Fold::before(&data, *y, new_year(*y))))?;
    let all = everyone();
    // 參考線先做：B 的新考場要用
    let mut todo: Vec<usize> = (all.len() - RECIPES.len()..all.len()).chain(0..all.len() - RECIPES.len()).filter(|&k| !score_file(work, k).exists()).collect();
    todo.truncate(upto);
    println!("[{:>4.0}s] 要訓練 {} 個配方", t0.elapsed().as_secs_f64(), todo.len());
    let cost = |k: usize, y: usize| folds[y].rows.len() * EPOCHS[all[k].epochs] * (4 + HIDDEN[all[k].hidden].iter().sum::<usize>());
    for some in todo.chunks(8) {
        let mut jobs: Vec<(usize, usize, u64)> = some.iter().flat_map(|&k| (0..folds.len()).flat_map(move |y| (0..SEEDS).map(move |s| (k, y, s)))).collect();
        jobs.sort_by_key(|j| std::cmp::Reverse(cost(j.0, j.1)));
        let votes = par(threads, &jobs, || Ok(()), |(), &(k, y, s)| {
            let r = &all[k];
            let net = learn(&data, &folds[y], r, HIDDEN[r.hidden], WD[r.wd], s);
            let (span, cols) = (g.year(folds[y].year), r.cols());
            let mut v: Vec<f64> = net.predict(Table { x: &data.x, width: fincial_app::stockrank::data::WIDTH, cols: &cols }, &g.rows[span.clone()]).into_iter().map(f64::from).collect();
            let days: Vec<std::ops::Range<usize>> =
                g.main.iter().chain(&g.beyond).filter(|d| span.contains(&d.start) && !d.is_empty()).map(|d| d.start - span.start..d.end - span.start).collect();
            standardize(&mut v, &days);
            Ok(v)
        })?;
        for &k in some {
            let mut out = vec![0.0f32; g.rows.len()];
            for ((_, y, _), v) in jobs.iter().zip(&votes).filter(|(j, _)| j.0 == k) {
                let span = g.year(folds[*y].year);
                out[span].iter_mut().zip(v).for_each(|(o, v)| *o += (*v / SEEDS as f64) as f32);
            }
            let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
            let (file, tmp) = (score_file(work, k), work.join("replay").join(format!("idea_{k:03}.tmp")));
            std::fs::write(&tmp, bytes)?;
            std::fs::rename(tmp, file)?;
        }
        println!("[{:>4.0}s] {}", t0.elapsed().as_secs_f64(), some.iter().map(|&k| format!("{k}")).collect::<Vec<_>>().join("、"));
    }
    Ok(())
}

pub fn read_scores(work: &Path, k: usize, n: usize) -> Result<Vec<f32>> {
    let raw = std::fs::read(score_file(work, k)).with_context(|| format!("第 {k} 個點子還沒訓練"))?;
    ensure!(raw.len() == 4 * n, "第 {k} 個點子的分數和考場對不起來");
    Ok(raw.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 個位元組"))).collect())
}

/// 從哪一年開始走、每種設定走幾次（順序不同）、會想的前幾個隨機
const FROM: i32 = 2012;
const ORDERS: u64 = 40;
const WARM: usize = 4;
const OUT: &str = "data/stock_replay.json";
/// 「真的要贏過假的」走幾次假的
const FAKES: u64 = 19;

/// 每個點子每一天的成績，和走到哪一天時已經知道哪幾天的答案
struct Board {
    dates: Vec<NaiveDate>,
    /// 走到第 k 天的時候，前面幾天的答案已經全部知道
    seen: Vec<usize>,
    /// 每一季從第幾天開始（最後多一個結尾）
    starts: Vec<usize>,
    /// 點子 → 到第 k 天以前的成績加總
    sum: Vec<Vec<f64>>,
    ic: Vec<Vec<f64>>,
    /// 新考場的成績（當天檔數不夠的是 NaN）
    beyond: Vec<Vec<f64>>,
}

/// 一個考場一天的列：分數在哪一段、答案
type Session = (std::ops::Range<usize>, Vec<usize>, Vec<f64>);

struct Marks {
    scores: Vec<Vec<f32>>,
    main: Vec<Session>,
    far: Vec<Session>,
}

impl Marks {
    /// 幾個點子一起投票，某一天的成績
    fn vote(&self, who: &[usize], day: &Session) -> f64 {
        if day.1.len() < MIN_STOCKS {
            return f64::NAN;
        }
        let s: Vec<f64> = day.1.iter().map(|&k| who.iter().map(|&i| f64::from(self.scores[i][day.0.start + k])).sum()).collect();
        rank_corr(&s, &day.2)
    }
}

impl Board {
    fn new(data: &Dataset, g: &Grounds, scores: Vec<Vec<f32>>, rel: &[f32], threads: usize) -> Result<(Self, Marks)> {
        let day = |r: &std::ops::Range<usize>| -> Session {
            let who: Vec<usize> = r.clone().enumerate().filter(|(_, i)| rel[g.rows[*i] as usize].is_finite() && data.rows[g.rows[*i] as usize].known.is_some()).map(|x| x.0).collect();
            let y = who.iter().map(|&k| f64::from(rel[g.rows[r.start + k] as usize])).collect();
            (r.clone(), who, y)
        };
        let all: Vec<(NaiveDate, Session, Session)> = g.dates.iter().zip(g.main.iter().zip(&g.beyond)).map(|(d, (a, b))| (*d, day(a), day(b))).filter(|x| x.1.1.len() >= MIN_STOCKS).collect();
        let mut latest = NaiveDate::MIN;
        let known: Vec<NaiveDate> = all
            .iter()
            .map(|(_, a, _)| {
                latest = a.1.iter().filter_map(|&k| data.rows[g.rows[a.0.start + k] as usize].known).max().expect("有答案").max(latest);
                latest
            })
            .collect();
        let dates: Vec<NaiveDate> = all.iter().map(|x| x.0).collect();
        let seen = dates.iter().map(|d| known.partition_point(|k| k < d)).collect();
        let of = |d: &NaiveDate| (d.year(), d.month0() / 3);
        let mut starts: Vec<usize> = (0..dates.len()).filter(|&k| k == 0 || of(&dates[k]) != of(&dates[k - 1])).collect();
        starts.push(dates.len());
        let (main, far): (Vec<Session>, Vec<Session>) = all.into_iter().map(|x| (x.1, x.2)).unzip();
        let marks = Marks { scores, main, far };
        let ideas: Vec<usize> = (0..marks.scores.len()).collect();
        let both = par(threads, &ideas, || Ok(()), |(), &i| Ok([&marks.main, &marks.far].map(|v| v.iter().map(|d| marks.vote(&[i], d)).collect::<Vec<f64>>())))?;
        let (ic, beyond): (Vec<Vec<f64>>, Vec<Vec<f64>>) = both.into_iter().map(|[a, b]| (a, b)).unzip();
        let mut out = Self { dates, seen, starts, sum: Vec::new(), ic, beyond };
        out.total();
        Ok((out, marks))
    }

    fn total(&mut self) {
        self.sum = self
            .ic
            .iter()
            .map(|v| std::iter::once(0.0).chain(v.iter().scan(0.0, |s, x| { *s += x; Some(*s) })).collect())
            .collect();
    }

    /// 前 `k` 天的平均
    fn mean(&self, i: usize, k: usize) -> f64 {
        self.sum[i][k] / k.max(1) as f64
    }

    /// 前 `k` 天裡，`i` 比 `j` 每季平均多多少的 z
    fn better(&self, i: usize, j: usize, k: usize) -> f64 {
        z_of(self.starts.windows(2).take_while(|w| w[0] < k).map(|w| {
            let (a, b) = (w[0], w[1].min(k));
            let of = |i: usize| (self.sum[i][b] - self.sum[i][a]) / (b - a) as f64;
            of(i) - of(j)
        }))
    }

    /// 刪掉某天以後才知道的答案（換成亂七八糟的數字）：以前的決定不能變
    fn forget(&mut self, cut: NaiveDate) {
        let k = self.seen[self.dates.partition_point(|d| *d < cut)];
        let mut rng = Rng::new(1);
        self.ic.iter_mut().for_each(|v| v[k..].iter_mut().for_each(|x| *x = rng.uniform() - 0.5));
        self.total();
    }
}

/// 一個配方和起點不一樣的地方（每個地方每一種值一格）
fn genes(r: &Recipe) -> Vec<f64> {
    let s = Recipe::start();
    let one = |now: usize, start: usize, len: usize| (0..len).filter(move |k| *k != start).map(move |k| f64::from(u8::from(k == now)));
    let flip = |a: bool, b: bool| std::iter::once(f64::from(u8::from(a != b)));
    one(r.hidden, s.hidden, HIDDEN.len())
        .chain(flip(r.tanh, s.tanh))
        .chain(one(r.lr, s.lr, LR.len()))
        .chain(one(r.epochs, s.epochs, EPOCHS.len()))
        .chain(one(r.wd, s.wd, WD.len()))
        .chain(flip(r.label_r, s.label_r))
        .chain(one(r.cold, s.cold, COLD.len()))
        .chain((0..6).flat_map(|k| flip(r.groups[k], s.groups[k])))
        .collect()
}

/// 會想：從試過的估「改哪個地方有用」，挑「估得最好＋最沒把握」的（縮的力道 1、最沒把握的那一半乘試過的成績的標準差）
fn next_idea(b: &Board, x: &[Vec<f64>], tried: &[usize], left: &[usize], known: usize) -> usize {
    let w = x[0].len();
    let y: Vec<f64> = tried.iter().map(|&i| b.mean(i, known) - b.mean(0, known)).collect();
    let m = mean(y.iter().copied());
    let spread = (y.iter().map(|v| (v - m).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
    let mut a: Vec<Vec<f64>> = (0..w).map(|i| (0..w).map(|j| f64::from(u8::from(i == j))).collect()).collect();
    let mut t = vec![0.0; w];
    for (&k, y) in tried.iter().zip(&y) {
        for i in (0..w).filter(|&i| x[k][i] != 0.0) {
            t[i] += x[k][i] * y;
            a[i].iter_mut().zip(&x[k]).for_each(|(a, v)| *a += x[k][i] * v);
        }
    }
    let line = |t: &[f64]| solve(a.iter().zip(t).map(|(r, t)| r.iter().copied().chain([*t]).collect()).collect());
    let beta = line(&t);
    let worth = |k: usize| {
        let far = line(&x[k]);
        let dot = |v: &[f64]| x[k].iter().zip(v).map(|(a, b)| a * b).sum::<f64>();
        dot(&beta) + spread * dot(&far).sqrt()
    };
    left.iter().copied().map(|k| (worth(k), k)).max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1))).expect("還有沒試過的").1
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Pace {
    Quarter,
    Month,
    Week,
    AtOnce,
}

/// 照順序：（第幾天試的, 哪一個）
type Tries = Vec<(usize, usize)>;

fn tries(b: &Board, x: &[Vec<f64>], pace: Pace, learns: bool, order: u64) -> Tries {
    let from = b.dates.partition_point(|d| d.year() < FROM);
    let mut left: Vec<usize> = (1..=POOL).collect();
    let mut rng = Rng::new(SEED * 100 + order);
    rng.shuffle(&mut left);
    let mut out = vec![(from, 0)];
    if pace == Pace::AtOnce {
        out.extend(left.iter().map(|&k| (from, k)));
        return out;
    }
    for k in from..b.dates.len() {
        let new = |f: &dyn Fn(&NaiveDate) -> u32| k == from || f(&b.dates[k]) != f(&b.dates[k - 1]);
        let n = match pace {
            Pace::Quarter => usize::from(new(&|d| d.month0() / 3)),
            Pace::Month => usize::from(new(&|d| d.month0())),
            _ => 4 * usize::from(new(&|d| d.month0())),
        };
        for _ in 0..n.min(left.len()) {
            let i = if learns && out.len() > WARM {
                let tried: Vec<usize> = out.iter().map(|x| x.1).collect();
                let i = next_idea(b, x, &tried, &left, b.seen[k]);
                left.iter().position(|v| *v == i).expect("還沒試過的")
            } else {
                left.len() - 1
            };
            out.push((k, left.remove(i)));
        }
    }
    out
}

/// 多久可以換：每週（證據夠了就換）、每月、每季、每半年、每年
const CHANGES: [&str; 5] = ["每週看一次（證據夠了就換）", "每月", "每季", "每半年", "每年"];

fn changes(b: &Board, how: usize, from: usize, k: usize) -> bool {
    let block = |d: &NaiveDate| match how {
        0 => return u32::MAX,
        1 => d.month0(),
        2 => d.month0() / 3,
        3 => d.month0() / 6,
        _ => 0,
    } + 100 * d.year() as u32;
    how == 0 || k == from || block(&b.dates[k]) != block(&b.dates[k - 1])
}

const RULES: [&str; 3] = ["門檻", "貪心", "前三名一起投票"];

/// 每一天用哪些點子（一個或三個）
fn walk(b: &Board, tries: &Tries, how: usize, rule: usize) -> Vec<Vec<usize>> {
    let from = tries[0].0;
    let (mut now, mut n) = (vec![0usize], 0);
    (from..b.dates.len())
        .map(|k| {
            while n < tries.len() && tries[n].0 <= k {
                n += 1;
            }
            let known = b.seen[k];
            if known > 0 && changes(b, how, from, k) {
                let tried = || tries[..n].iter().map(|x| x.1);
                if rule == 0 {
                    let need = bar(n.saturating_sub(1));
                    let best = tried().filter(|&i| i != now[0]).map(|i| (b.better(i, now[0], known), i)).filter(|x| x.0 > need).max_by(|a, b| a.0.total_cmp(&b.0).then(b.1.cmp(&a.1)));
                    if let Some((_, i)) = best {
                        now = vec![i];
                    }
                } else {
                    let mut v: Vec<(f64, usize)> = tried().map(|i| (b.mean(i, known), i)).collect();
                    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                    now = v.iter().take(if rule == 1 { 1 } else { 3 }).map(|x| x.1).collect();
                }
            }
            now.clone()
        })
        .collect()
}

/// 一種設定
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Way {
    how: usize,
    pace: Pace,
    rule: usize,
    learns: bool,
}

impl Way {
    /// 照「換得少、試得少、門檻、亂試」排：差不多的時候選前面的
    fn all() -> Vec<Self> {
        let mut v = Vec::new();
        for how in (0..CHANGES.len()).rev() {
            for pace in [Pace::Quarter, Pace::Month, Pace::Week, Pace::AtOnce] {
                for rule in 0..RULES.len() {
                    for learns in [false, true] {
                        if pace != Pace::AtOnce || !learns {
                            v.push(Self { how, pace, rule, learns });
                        }
                    }
                }
            }
        }
        v
    }

    fn describe(&self) -> String {
        let pace = match self.pace {
            Pace::Quarter => "每季想 1 個",
            Pace::Month => "每月想 1 個",
            Pace::Week => "每月想 4 個",
            Pace::AtOnce => "一開始全部試完",
        };
        let how = if self.pace == Pace::AtOnce { "" } else if self.learns { "、會想" } else { "、亂試" };
        format!("{pace}{how}、{}、換的時間：{}", RULES[self.rule], CHANGES[self.how])
    }
}

/// 一種設定每一天的成績（40 種順序平均）：主考場、新考場；和平均換了幾次
struct Path1 {
    main: Vec<f64>,
    far: Vec<f64>,
    switches: f64,
}

/// 全部的設定各走一遍。`last`：只走到第幾天以前
fn run(b: &Board, marks: &Marks, ways: &[Way], threads: usize) -> Result<(Vec<Path1>, Vec<Vec<Vec<usize>>>)> {
    let x: Vec<Vec<f64>> = ideas().iter().map(genes).collect();
    let mut kinds: Vec<(Pace, bool, u64)> = Vec::new();
    for w in ways {
        (0..ORDERS).map(|o| (w.pace, w.learns, o)).filter(|k| !kinds.contains(k)).collect::<Vec<_>>().into_iter().for_each(|k| kinds.push(k));
    }
    let made: Vec<Tries> = par(threads, &kinds, || Ok(()), |(), k| Ok(tries(b, &x, k.0, k.1, k.2)))?;
    let jobs: Vec<(usize, usize)> = (0..ways.len()).flat_map(|w| kinds.iter().enumerate().filter(move |(_, k)| (k.0, k.1) == (ways[w].pace, ways[w].learns)).map(move |(k, _)| (w, k))).collect();
    let got = par(threads, &jobs, || Ok(()), |(), &(w, k)| {
        let picks = walk(b, &made[k], ways[w].how, ways[w].rule);
        let from = b.dates.len() - picks.len();
        let of = |one: &[Vec<f64>], days: &[Session]| -> Vec<f64> {
            picks.iter().enumerate().map(|(d, p)| if p.len() == 1 { one[p[0]][from + d] } else { marks.vote(p, &days[from + d]) }).collect()
        };
        let switches = picks.windows(2).filter(|w| w[0] != w[1]).count() as f64;
        Ok((of(&b.ic, &marks.main), of(&b.beyond, &marks.far), switches, if k % ORDERS as usize == 0 { picks } else { Vec::new() }))
    })?;
    let mut out = Vec::new();
    let mut first = Vec::new();
    for (w, _) in ways.iter().enumerate() {
        let mine: Vec<_> = jobs.iter().zip(&got).filter(|(j, _)| j.0 == w).map(|x| x.1).collect();
        let avg = |f: &dyn Fn(usize) -> Vec<f64>| -> Vec<f64> { (0..mine[0].0.len()).map(|d| mean(f(d).into_iter())).collect() };
        out.push(Path1 {
            main: avg(&|d| mine.iter().map(|m| m.0[d]).collect()),
            far: avg(&|d| mine.iter().map(|m| m.1[d]).collect()),
            switches: mean(mine.iter().map(|m| m.2)),
        });
        first.push(mine.iter().find(|m| !m.3.is_empty()).map(|m| m.3.clone()).unwrap_or_default());
    }
    Ok((out, first))
}

fn gain(dates: &[NaiveDate], a: &[f64], b: &[f64], years: std::ops::Range<i32>) -> Vec<(NaiveDate, f64)> {
    dates.iter().zip(a.iter().zip(b)).filter(|(d, (a, b))| years.contains(&d.year()) && a.is_finite() && b.is_finite()).map(|(d, (a, b))| (*d, a - b)).collect()
}

fn all_scores(work: &Path, n: usize) -> Result<Vec<Vec<f32>>> {
    (0..everyone().len()).map(|k| read_scores(work, k, n)).collect()
}

/// 檢查：一、2019 年以後才知道的成績換成亂數，以前的每一個決定都不能變；二、假答案的進步在 0 附近
pub fn check(work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let data = load(work)?;
    let g = Grounds::new(&data, work)?;
    let rel: Vec<f32> = data.rows.iter().map(|r| r.rel).collect();
    let ways = Way::all();
    let (mut b, marks) = Board::new(&data, &g, all_scores(work, g.rows.len())?, &rel, threads)?;
    println!("[{:>4.0}s] {} 天、{} 種設定", t0.elapsed().as_secs_f64(), b.dates.len(), ways.len());
    let cut = NaiveDate::from_ymd_opt(2019, 1, 1).expect("日期");
    let x: Vec<Vec<f64>> = ideas().iter().map(genes).collect();
    let decide = |b: &Board| {
        par(threads, &ways, || Ok(()), |(), w| {
            Ok((0..4).flat_map(|o| {
                let t = tries(b, &x, w.pace, w.learns, o);
                let from = t[0].0;
                walk(b, &t, w.how, w.rule).into_iter().enumerate().filter(|(k, _)| b.dates[from + k] < cut).map(|x| x.1).collect::<Vec<_>>()
            }).collect::<Vec<Vec<usize>>>())
        })
    };
    let a = decide(&b)?;
    b.forget(cut);
    let c = decide(&b)?;
    let (n, same) = (a.iter().map(Vec::len).sum::<usize>(), a.iter().flatten().zip(c.iter().flatten()).filter(|(x, y)| x == y).count());
    println!("[{:>4.0}s] 2019 年以後才知道的成績換成亂數：以前的 {n} 個決定，一樣的 {same} 個 → {}", t0.elapsed().as_secs_f64(), if n == same { "沒有偷看" } else { "偷看了" });
    ensure!(n == same, "會偷看未來");
    let mut scores = Some(marks.scores);
    let mut ts = Vec::new();
    for seed in 1..=6 {
        let fake = newdata::swapped_often(&data, seed);
        let (b, m) = Board::new(&data, &g, scores.take().expect("分數"), &fake, threads)?;
        let (paths, _) = run(&b, &m, &ways, threads)?;
        let from = b.dates.len() - paths[0].main.len();
        let t: Vec<f64> = paths.iter().map(|p| t_stat(&quarters(&gain(&b.dates[from..], &p.main, &b.ic[0][from..], 2013..2027)))).collect();
        println!("[{:>4.0}s] 假答案第 {seed} 次：{} 種設定的 t 平均 {:+.2}、最大 {:+.2}、最小 {:+.2}", t0.elapsed().as_secs_f64(), t.len(), mean(t.iter().copied()), t.iter().copied().fold(f64::MIN, f64::max), t.iter().copied().fold(f64::MAX, f64::min));
        scores = Some(m.scores);
        ts.push(mean(t.iter().copied()));
    }
    // 105 種設定走的是同一份假答案，彼此很像：每次先平均成一個數字
    let z = mean(ts.iter().copied()) * (ts.len() as f64).sqrt();
    println!("假答案的 t 合起來 {z:+.2}（要在 ±2 以內）");
    ensure!(z.abs() <= 2.0, "假答案也會進步，程式有問題");
    println!("檢查全部通過");
    Ok(())
}

/// 正式走一遍（只算一次）
pub fn exam(work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let t0 = Instant::now();
    let data = load(work)?;
    let g = Grounds::new(&data, work)?;
    let rel: Vec<f32> = data.rows.iter().map(|r| r.rel).collect();
    let ways = Way::all();
    let (b, marks) = Board::new(&data, &g, all_scores(work, g.rows.len())?, &rel, threads)?;
    let (paths, first) = run(&b, &marks, &ways, threads)?;
    let from = b.dates.len() - paths[0].main.len();
    let dates = &b.dates[from..];
    let live: Vec<usize> = (1 + POOL..1 + POOL + RECIPES.len()).collect();
    let line = |days: &[Session]| -> Vec<f64> { days[from..].iter().map(|d| marks.vote(&live, d)).collect() };
    let (live_main, live_far) = (line(&marks.main), line(&marks.far));
    let (start, start_far) = (&b.ic[0][from..], &b.beyond[0][from..]);
    let gains: Vec<[Vec<f64>; 2]> = paths.iter().map(|p| [2013..2020, 2020..2027].map(|y| quarters(&gain(dates, &p.main, start, y)))).collect();
    let avg = |v: &[f64]| mean(v.iter().copied());
    let best = (0..ways.len()).max_by(|&x, &y| avg(&gains[x][0]).total_cmp(&avg(&gains[y][0]))).expect("有設定");
    let close = |k: usize| k == best || t_stat(&gains[best][0].iter().zip(&gains[k][0]).map(|(a, b)| a - b).collect::<Vec<_>>()) < 1.0;
    let pick = (0..ways.len()).find(|&k| close(k)).expect("至少最好的自己");
    println!("[{:>4.0}s] {} 天；起點每天平均 {:.4}、上線的三個 {:.4}（2013–2019）", t0.elapsed().as_secs_f64(), dates.len(), mean(gain(dates, start, &vec![0.0; dates.len()], 2013..2020).iter().map(|x| x.1)), mean(gain(dates, &live_main, &vec![0.0; dates.len()], 2013..2020).iter().map(|x| x.1)));
    let mut table = Vec::new();
    for (k, w) in ways.iter().enumerate() {
        let [a, c] = &gains[k];
        table.push(json!({ "way": w.describe(), "2013-2019": avg(a), "t_2013": t_stat(a), "2020-2026": avg(c), "t_2020": t_stat(c), "switches": paths[k].switches }));
        if k == pick || k == best {
            println!("{} {}：2013–2019 {:+.4}（t {:+.2}）｜2020–2026 {:+.4}（t {:+.2}）｜換 {:.1} 次", if k == pick { "→ 挑的" } else { "＊最高的" }, w.describe(), avg(a), t_stat(a), avg(c), t_stat(c), paths[k].switches);
        }
    }
    // 每一種選擇平均下來差多少：同一個選擇的設定先平均，再和其他選擇的平均比
    let mut sides: BTreeMap<String, Value> = BTreeMap::new();
    let mut side = |name: &str, of: &dyn Fn(&Way) -> Option<String>| {
        let mut kinds: Vec<String> = ways.iter().filter_map(of).collect();
        kinds.dedup();
        kinds.sort();
        kinds.dedup();
        for kind in &kinds {
            let got = [0, 1].map(|p| {
                let mean_of = |want: bool| -> Vec<f64> {
                    let v: Vec<&Vec<f64>> = ways.iter().zip(&gains).filter(|(w, _)| of(w).is_some_and(|x| (x == *kind) == want)).map(|x| &x.1[p]).collect();
                    (0..v[0].len()).map(|q| mean(v.iter().map(|g| g[q]))).collect()
                };
                let (a, r) = (mean_of(true), mean_of(false));
                (avg(&a), t_stat(&a), t_stat(&a.iter().zip(&r).map(|(a, b)| a - b).collect::<Vec<_>>()))
            });
            println!("{name}｜{kind}：2013–2019 {:+.4}（t {:+.2}，和其他選擇比 t {:+.2}）｜2020–2026 {:+.4}（t {:+.2}，和其他選擇比 t {:+.2}）", got[0].0, got[0].1, got[0].2, got[1].0, got[1].1, got[1].2);
            sides.insert(format!("{name}｜{kind}"), json!({ "2013-2019": got[0].0, "t_2013": got[0].1, "vs_rest_2013": got[0].2, "2020-2026": got[1].0, "t_2020": got[1].1, "vs_rest_2020": got[1].2 }));
        }
    };
    side("多久可以換", &|w| Some(CHANGES[w.how].to_string()));
    side("怎麼想", &|w| (w.pace != Pace::AtOnce).then(|| if w.learns { "會想" } else { "亂試" }.to_string()));
    side("多久想一個", &|w| Some(format!("{:?}", w.pace)));
    side("怎麼換", &|w| Some(RULES[w.rule].to_string()));
    let p = &paths[pick];
    let main = verdict(&gain(dates, &p.main, start, 2020..2027));
    let far = verdict(&gain(dates, &p.far, start_far, 2016..2027));
    let (over, over_far) = (verdict(&gain(dates, &p.main, &live_main, 2020..2027)), verdict(&gain(dates, &p.far, &live_far, 2016..2027)));
    let live_gain = verdict(&gain(dates, &live_main, start, 2020..2027));
    let better = num(&main, "quarterly") > 0.0 && num(&main, "t") >= 2.0;
    // 真的要贏過假的：從頭到尾配同一檔的假答案，走同一種設定
    let mut fakes = Vec::new();
    let mut scores = Some(marks.scores);
    for seed in 1..=if better { FAKES } else { 0 } {
        let fake = newdata::swapped(&data, seed);
        let (fb, m) = Board::new(&data, &g, scores.take().expect("分數"), &fake, threads)?;
        let (fp, _) = run(&fb, &m, &ways[pick..=pick], threads)?;
        let from = fb.dates.len() - fp[0].main.len();
        fakes.push(num(&verdict(&gain(&fb.dates[from..], &fp[0].main, &fb.ic[0][from..], 2020..2027)), "t"));
        scores = Some(m.scores);
    }
    if better {
        println!("假的 {} 次，2020–2026 的 t 最大 {:+.2}、平均 {:+.2}", fakes.len(), fakes.iter().copied().fold(f64::MIN, f64::max), mean(fakes.iter().copied()));
    }
    let helps = better && fakes.iter().all(|f| num(&main, "t") > *f);
    let adopt = helps && num(&over, "t") >= bar(6) && num(&over_far, "quarterly") >= 0.0;
    println!("自己改進比「都不改」（主考場 2020–2026）：{:+.4}（t {:+.2}）→ {}", num(&main, "quarterly"), num(&main, "t"), if helps { "有用" } else { "沒有過（t ≥ 2、贏過每一次假的）" });
    println!("新考場 2016–2026：{:+.4}（t {:+.2}）；上線的三個比起點（2020–2026）：{:+.4}（t {:+.2}）", num(&far, "quarterly"), num(&far, "t"), num(&live_gain, "quarterly"), num(&live_gain, "t"));
    println!("比上線的三個：主考場 {:+.4}（t {:+.2}，要 {:.2}）、新考場 {:+.4}（t {:+.2}）→ {}", num(&over, "quarterly"), num(&over, "t"), bar(6), num(&over_far, "quarterly"), num(&over_far, "t"), if adopt { "過" } else { "沒過" });
    let last: Vec<String> = first[pick].last().into_iter().flatten().map(|&i| format!("{:?}", everyone()[i])).collect();
    let v = json!({
        "plan": "docs/preregistration/stock_replay.md", "part": "A", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "ways": table, "best": ways[best].describe(), "pick": ways[pick].describe(), "sides": sides, "main": main, "beyond": far,
        "over_live": over, "over_live_beyond": over_far, "live_over_start": live_gain, "fakes_t": fakes, "helps": helps, "adopt": adopt, "last_of_first_order": last, "seconds": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&v)?)?;
    println!("[{:>4.0}s] 寫進 {OUT}", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 97 個點子、100 週；第 5 個最好、第 9 個次之，其他的在 0 附近
    fn board() -> Board {
        let mut rng = Rng::new(3);
        let first = NaiveDate::from_ymd_opt(2011, 1, 3).unwrap();
        let dates: Vec<NaiveDate> = (0..300).map(|k| first + chrono::Days::new(7 * k)).collect();
        let ic: Vec<Vec<f64>> = (0..=POOL).map(|i| (0..300).map(|_| 0.1 * (rng.uniform() - 0.5) + match i { 5 => 0.05, 9 => 0.03, _ => 0.0 }).collect()).collect();
        let of = |d: &NaiveDate| (d.year(), d.month0() / 3);
        let mut starts: Vec<usize> = (0..300).filter(|&k| k == 0 || of(&dates[k]) != of(&dates[k - 1])).collect();
        starts.push(300);
        let mut b = Board { seen: (0..300usize).map(|k| k.saturating_sub(4)).collect(), dates, starts, sum: Vec::new(), beyond: ic.clone(), ic };
        b.total();
        b
    }

    #[test]
    fn the_walk_finds_the_better_idea_and_never_looks_ahead() {
        let b = board();
        let x: Vec<Vec<f64>> = ideas().iter().map(genes).collect();
        for (pace, learns) in [(Pace::AtOnce, false), (Pace::Week, false), (Pace::Week, true)] {
            let t = tries(&b, &x, pace, learns, 7);
            assert!(t.windows(2).all(|w| w[0].0 <= w[1].0) && t.len() == 1 + POOL, "{pace:?} {}", t.len());
            for rule in 0..3 {
                let v = walk(&b, &t, 0, rule);
                assert!(v.last().unwrap().contains(&5), "{pace:?} {learns} {rule} {:?}", v.last());
            }
        }
        let cut = NaiveDate::from_ymd_opt(2014, 1, 1).unwrap();
        let mut c = board();
        c.forget(cut);
        let (t, u) = (tries(&b, &x, Pace::Month, true, 1), tries(&c, &x, Pace::Month, true, 1));
        let same = |v: Vec<Vec<usize>>| v.into_iter().enumerate().filter(|(k, _)| b.dates[t[0].0 + k] < cut).map(|x| x.1).collect::<Vec<_>>();
        assert_eq!(same(walk(&b, &t, 1, 2)), same(walk(&c, &u, 1, 2)));
    }

    #[test]
    fn genes_only_mark_what_changed() {
        assert!(genes(&Recipe::start()).iter().all(|v| *v == 0.0));
        let v = ideas();
        assert!(v[1..].iter().all(|r| (1.0..=4.0).contains(&genes(r).iter().sum::<f64>())));
        assert_eq!(Way::all().len(), 105);
    }

    #[test]
    fn changing_follows_the_calendar() {
        let b = board();
        let from = b.dates.partition_point(|d| d.year() < FROM);
        let n = |how: usize| (from..300).filter(|&k| changes(&b, how, from, k)).count();
        assert_eq!(n(0), 300 - from);
        assert!(n(1) > n(2) && n(2) > n(3) && n(3) > n(4) && n(4) == b.dates.last().unwrap().year() as usize - FROM as usize + 1, "{:?}", [n(1), n(2), n(3), n(4)]);
    }

    #[test]
    fn ideas_are_different_and_leave_out_the_live_ones() {
        let v = ideas();
        assert_eq!((v.len(), v[0]), (1 + POOL, Recipe::start()));
        assert!(v.iter().enumerate().all(|(i, a)| !v[..i].contains(a) && !RECIPES.contains(a)));
        assert_eq!(v, ideas(), "每次都一樣");
    }
}

//! 核心 AI 遞迴再進化：線索和配方不動，重新組合「怎麼教」和「怎麼投票」（docs/preregistration/stock_rank_evolve.md，2026-12-23 看成績之前寫好）。
//!
//! - 六個地方：分數看幾週、上一次的模型也投票、票數加倍、答案在名單範圍裡一起排、另外一批學「比同產業強多少」、提升樹的比重，一共 216 種組合。
//! - 只看 2010–2015 年：各自換、全部交互、藏一年、藏兩年、精簡、換掉模型和股票 200 次；六個條件都過才算過。

use std::collections::{HashMap, HashSet};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockrank::data::{Dataset, Fold, N_SHAPE, WIDTH, by_day, new_year, par, rank_labels};
use fincial_app::stockrank::forest::{FORESTS, Grown, TREE_SEEDS, WEIGHT};
use fincial_app::stockrank::lists::{MIN_STOCKS, N};
use fincial_app::stockrank::live::{LAMBDA, RECIPES};
use fincial_app::stockrank::model::{BATCH, EPOCHS, FINAL_SEEDS, HIDDEN, LR, LR_END, Recipe, SEED as MODEL_SEED, WD, flatten, rank_corr, standardize};
use fincial_nn::Act;
use fincial_nn::batch::{Config, Net, Table};
use fincial_nn::trees::{self, Bins, Forest};
use fincial_storage::{SqliteStorage, Storage};
use serde::Serialize;
use serde_json::{Value, json};

use super::repair::some_of;
use super::{NETS, Part, SEED, TREES, bins, load, parts, read_votes, wide_rank, write_votes};

/// 一組至少幾檔才排名次、同產業至少幾檔才算（和上線的一樣）
const MIN_GROUP: usize = 20;
const MIN_PEERS: usize = 3;
/// 不算產業的分類
const GENERIC: [&str; 3] = ["電子工業", "Index", "ETF"];
/// 名單範圍外的例子算幾份
const OUTSIDE: f32 = 0.5;
const YEARS: usize = 6;

/// 答案怎麼教
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Teach {
    /// 現在的：熱門、冷門各自排名次
    Now,
    /// 名單範圍裡一起排
    Range,
    /// 比同產業強多少，在名單範圍裡一起排
    Industry,
}

/// 五批票：怎麼教、是不是第二組亂數
const BATCHES: [(Teach, bool); 5] = [(Teach::Now, false), (Teach::Now, true), (Teach::Range, false), (Teach::Range, true), (Teach::Industry, false)];
const INDUSTRY: usize = 4;

/// 只留 2016 年以前的（之後的完全不看）
fn early(work: &Path) -> Result<Dataset> {
    let mut data = load(work)?;
    let n = data.rows.partition_point(|r| data.days[r.day as usize] < new_year(2016));
    data.rows.truncate(n);
    data.x.truncate(n * WIDTH);
    data.x.shrink_to_fit();
    data.shape.truncate(n * N_SHAPE);
    data.shape.shrink_to_fit();
    Ok(data)
}

/// 每一檔的產業（和上線的挑法一樣）
fn industries(db: &Path, data: &Dataset) -> Result<Vec<Option<String>>> {
    let of: HashMap<String, String> = SqliteStorage::open(db)?
        .securities()?
        .into_iter()
        .filter_map(|s| Some((s.stock_id, s.industries.iter().find(|i| !GENERIC.contains(&i.as_str())).or(s.industries.first())?.clone())))
        .collect();
    Ok(data.sids.iter().map(|s| of.get(s).cloned()).collect())
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 }
}

/// `cut` 以前就知道的例子，答案在名單範圍裡（外）一起排名次；`industry`：先減掉同一天範圍裡同產業的中位數
fn range_fold(data: &Dataset, wide: &[u16], year: i32, cut: NaiveDate, industry: Option<&[Option<String>]>) -> Fold {
    let mut f = Fold { year, rows: Vec::new(), z: vec![f32::NAN; data.rows.len()], r: Vec::new() };
    for d in by_day(&data.rows) {
        if data.days[data.rows[d.start].day as usize] >= cut {
            break;
        }
        let usable = |i: &usize| {
            let r = &data.rows[*i];
            r.ret.is_finite() && r.known.is_some_and(|k| k < cut) && data.entry[r.sid as usize] < cut
        };
        let rel = |i: usize| f64::from(data.rows[i].rel);
        let [inside, outside] = [true, false].map(|side| d.clone().filter(usable).filter(|&i| (wide[i] > 0) == side).collect::<Vec<usize>>());
        let mut peers: HashMap<&str, Vec<f64>> = HashMap::new();
        let name = |i: usize| industry.and_then(|n| n[data.rows[i].sid as usize].as_deref());
        inside.iter().filter_map(|&i| Some((name(i)?, rel(i)))).for_each(|(n, v)| peers.entry(n).or_default().push(v));
        let middle = if inside.is_empty() { 0.0 } else { median(inside.iter().map(|&i| rel(i)).collect()) };
        let medians: HashMap<&str, f64> = peers.into_iter().filter(|(_, v)| v.len() >= MIN_PEERS).map(|(n, v)| (n, median(v))).collect();
        for who in [inside, outside] {
            if who.len() < MIN_GROUP {
                continue;
            }
            let v: Vec<f64> = who.iter().map(|&i| rel(i) - if industry.is_some() { name(i).and_then(|n| medians.get(n)).copied().unwrap_or(middle) } else { 0.0 }).collect();
            who.iter().zip(rank_labels(&v)).for_each(|(&i, z)| f.z[i] = z);
            f.rows.extend(who.iter().map(|&i| i as u32));
        }
    }
    f.rows.sort_unstable();
    f
}

/// 訓練一個網路；份量是「熱門、冷門」時和 `stockrank::model::learn` 一模一樣
fn teach_net(data: &Dataset, fold: &Fold, w: &[f32], r: &Recipe, k: u64) -> Net {
    let (cols, seed) = (r.cols(), (MODEL_SEED * 100 + k) * 10_000 + fold.year as u64);
    let mut net = Net::new(cols.len(), HIDDEN[r.hidden], if r.tanh { Act::Tanh } else { Act::Relu }, seed);
    let cfg = Config { batch: BATCH, epochs: EPOCHS[r.epochs], lr: LR[r.lr], lr_end: LR_END, wd: WD[r.wd], seed: seed + 1, mask: 0.0 };
    net.train(Table { x: &data.x, width: WIDTH, cols: &cols }, &fold.rows, &fold.z, w, cfg);
    net
}

/// 訓練一片森林；份量是「熱門、冷門」時和 `stockrank::forest::grow` 一模一樣
fn teach_forest(bins: &Bins, fold: &Fold, w: &[f32], g: &Grown, k: u64) -> Forest {
    let seed = (MODEL_SEED * 100 + 50 + k) * 10_000 + fold.year as u64;
    let cfg = trees::Config { trees: g.trees, depth: g.depth, lr: g.lr, min_leaf: g.min_leaf, cols: g.cols, rows: 0.5, l2: 1.0, seed };
    Forest::train(bins, &(0..WIDTH).collect::<Vec<_>>(), &fold.rows, &fold.z, w, cfg)
}

/// 一票的檔案；`next`：算的是下一段的列（那時候它是「上一次的模型」）
fn file(dir: &Path, p: &Part, batch: usize, tree: bool, n: usize, next: bool) -> PathBuf {
    dir.join(format!("{}h{}_{}_{}{n:02}_{}.f32", p.year, p.half + 1, ["a", "b", "c", "d", "e"][batch], if tree { "tree" } else { "net" }, if next { "next" } else { "own" }))
}

/// 2009 年下半年起每半年一段：五批票各 15 個網路、9 片森林，算自己那一段和下一段的列（只存分數、不算成績）
pub fn train(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let data = early(work)?;
    let wide = wide_rank(&data, work, "early")?;
    let industry = industries(db, &data)?;
    let ps: Vec<Part> = parts(&data, &wide, 2009..2016).into_iter().filter(|p| (p.year, p.half) >= (2009, 1)).collect();
    let dir = work.join("votes_renew");
    std::fs::create_dir_all(&dir)?;
    let teaches = [Teach::Now, Teach::Range, Teach::Industry];
    let which: Vec<(usize, usize)> = (0..ps.len()).flat_map(|p| (0..teaches.len()).map(move |t| (p, t))).collect();
    let folds: Vec<Fold> = par(threads, &which, || Ok(()), |(), &(p, t)| {
        let p = &ps[p];
        Ok(match teaches[t] {
            Teach::Now => Fold::before(&data, p.year, p.from),
            Teach::Range => range_fold(&data, &wide, p.year, p.from, None),
            Teach::Industry => range_fold(&data, &wide, p.year, p.from, Some(&industry)),
        })
    })?;
    let hot: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { OUTSIDE }).collect();
    let inside: Vec<f32> = wide.iter().map(|w| if *w > 0 { 1.0 } else { OUTSIDE }).collect();
    let bins = bins(&data, &data.x, WIDTH, threads);
    // （第幾段, 哪一批, 是不是森林, 第幾個）；久的先做
    let mut jobs: Vec<(usize, usize, bool, usize)> =
        (0..ps.len()).flat_map(|p| (0..BATCHES.len()).flat_map(move |b| (0..NETS).map(move |n| (p, b, false, n)).chain((0..TREES).map(move |n| (p, b, true, n))))).collect();
    jobs.retain(|&(p, b, tree, n)| [false, true].iter().any(|&next| !file(&dir, &ps[p], b, tree, n, next).exists()));
    let fold = |p: usize, b: usize| &folds[p * teaches.len() + teaches.iter().position(|t| *t == BATCHES[b].0).expect("有")];
    let cost = |&(p, b, tree, n): &(usize, usize, bool, usize)| {
        let g = &FORESTS[n / TREE_SEEDS as usize % FORESTS.len()];
        fold(p, b).rows.len() as f64 * if tree { 1e3 * g.depth as f64 * (0.3 + g.cols) } else { 1.0 }
    };
    jobs.sort_by(|a, b| cost(b).total_cmp(&cost(a)));
    let (all, done) = (jobs.len(), AtomicUsize::new(0));
    println!("[{:>4.0}s] {} 段、{} 列（到 {}），名單範圍裡的 {} 列；{all} 票還沒算", t0.elapsed().as_secs_f64(), ps.len(), data.rows.len(), data.days[data.rows[data.rows.len() - 1].day as usize], wide.iter().filter(|w| **w > 0).count());
    par(threads, &jobs, || Ok(()), |(), &(p, b, tree, n)| {
        let (fold, w) = (fold(p, b), if BATCHES[b].0 == Teach::Now { &hot } else { &inside });
        let second = u64::from(BATCHES[b].1);
        let rows = [Some(&ps[p]), ps.get(p + 1)];
        let save = |say: &dyn Fn(&[u32]) -> Vec<f32>| -> Result<()> {
            rows.iter().zip([false, true]).try_for_each(|(q, next)| write_votes(&file(&dir, &ps[p], b, tree, n, next), &q.map_or(Vec::new(), |q| say(&q.rows))))
        };
        if tree {
            let f = teach_forest(&bins, fold, w, &FORESTS[n / TREE_SEEDS as usize], (n as u64 % TREE_SEEDS) + TREE_SEEDS * second);
            save(&|rows| f.predict(&data.x, WIDTH, rows))?;
        } else {
            let r = &RECIPES[n / FINAL_SEEDS as usize];
            let (net, cols) = (teach_net(&data, fold, w, r, (n as u64 % FINAL_SEEDS) + FINAL_SEEDS * second), r.cols());
            save(&|rows| net.predict(Table { x: &data.x, width: WIDTH, cols: &cols }, rows))?;
        }
        let k = done.fetch_add(1, Ordering::Relaxed) + 1;
        if k % 60 == 0 || k == all {
            println!("[{:>4.0}s] {k}／{all}", t0.elapsed().as_secs_f64());
        }
        Ok(())
    })?;
    println!("[{:>4.0}s] 每一票都存好了（還沒算成績）", t0.elapsed().as_secs_f64());
    Ok(())
}

// ---------------------------------------------------------------- 組合

/// 一種組合：六個地方各選第幾個（0 是現在的）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Mix([usize; 6]);

const LEVELS: [usize; 6] = [3, 2, 2, 3, 3, 2];
const WEEKS: [usize; 3] = [1, 2, 4];
const SHARE: [f64; 3] = [0.0, 0.25, 0.5];
const TREE: [f64; 2] = [WEIGHT, 0.5];

impl Mix {
    const NOW: Self = Self([0; 6]);

    fn all() -> Vec<Self> {
        (0..LEVELS.iter().product()).map(|mut k| Self(std::array::from_fn(|i| { let v = k % LEVELS[i]; k /= LEVELS[i]; v }))).collect()
    }

    fn index(&self) -> usize {
        self.0.iter().zip(LEVELS).rev().fold(0, |k, (v, n)| k * n + v)
    }

    /// 只換一個地方的
    fn singles() -> Vec<Self> {
        (0..6).flat_map(|i| (1..LEVELS[i]).map(move |v| { let mut m = Self::NOW; m.0[i] = v; m })).collect()
    }

    /// 原本的答案要用的那幾批
    fn batches(&self) -> Vec<usize> {
        (0..INDUSTRY).filter(|&b| (self.0[2] == 1 || !BATCHES[b].1) && (self.0[3] == 2 || (BATCHES[b].0 == Teach::Range) == (self.0[3] == 1))).collect()
    }

    fn text(&self) -> String {
        let [s, p, v, g, i, t] = self.0;
        let words = [["", "分數看 2 週平均", "分數看 4 週平均"][s], ["", "上一次的模型也投票"][p], ["", "票數加倍"][v], ["", "名單範圍裡一起排", "兩種排法各一半"][g], ["", "同產業比佔 1／4", "同產業比佔一半"][i], ["", "提升樹一半"][t]];
        let on: Vec<&str> = words.into_iter().filter(|w| !w.is_empty()).collect();
        if on.is_empty() { "現在的做法".into() } else { on.join("、") }
    }
}

/// 一段（半年）名單範圍裡的列，和每一票：`[批][網路／森林][這次／上一次的模型][第幾票][第幾列]`
struct Half {
    rows: Vec<u32>,
    votes: Vec<[[Vec<Vec<f32>>; 2]; 2]>,
}

/// 一批股票、一批票：每一批的平均（已經在當天標準化過）
struct Sample {
    days: Vec<Range<usize>>,
    dates: Vec<NaiveDate>,
    sid: Vec<u32>,
    m: Vec<f64>,
    rel: Vec<f64>,
    ret: Vec<f64>,
    mean: Vec<[[Vec<f64>; 2]; 2]>,
    /// 同一檔前 1、2、3 個格子（一週一格）的列
    before: Vec<[Option<u32>; 3]>,
}

impl Sample {
    /// `pick(哪一批, 是不是森林)`：用第幾票；`gone`：不用的股票
    fn new(data: &Dataset, halves: &[Half], pick: impl Fn(usize, bool) -> Vec<usize>, gone: &HashSet<u32>) -> Self {
        let mut s = Self { days: Vec::new(), dates: Vec::new(), sid: Vec::new(), m: Vec::new(), rel: Vec::new(), ret: Vec::new(), mean: vec![Default::default(); BATCHES.len()], before: Vec::new() };
        let picks: Vec<[Vec<usize>; 2]> = (0..BATCHES.len()).map(|b| [pick(b, false), pick(b, true)]).collect();
        let mut day_no: Vec<u32> = Vec::new();
        for h in halves {
            let keep: Vec<usize> = (0..h.rows.len()).filter(|&k| !gone.contains(&data.rows[h.rows[k] as usize].sid)).collect();
            let from = s.sid.len();
            for &k in &keep {
                let r = &data.rows[h.rows[k] as usize];
                if day_no.last() != Some(&r.day) {
                    day_no.push(r.day);
                    s.dates.push(data.days[r.day as usize]);
                    s.days.push(s.sid.len()..s.sid.len());
                }
                s.sid.push(r.sid);
                s.m.push(f64::from(r.m));
                s.rel.push(f64::from(r.rel));
                s.ret.push(f64::from(r.ret));
                s.days.last_mut().expect("剛放的").end = s.sid.len();
            }
            let local: Vec<Range<usize>> = s.days.iter().filter(|d| d.start >= from).map(|d| d.start - from..d.end - from).collect();
            for (b, kinds) in h.votes.iter().enumerate() {
                for (tree, ages) in kinds.iter().enumerate() {
                    for (age, votes) in ages.iter().enumerate() {
                        let mut sum = vec![0.0; keep.len()];
                        for &n in &picks[b][tree] {
                            let mut v: Vec<f64> = keep.iter().map(|&k| f64::from(votes[n][k])).collect();
                            standardize(&mut v, &local);
                            sum.iter_mut().zip(v).for_each(|(s, v)| *s += v);
                        }
                        s.mean[b][tree][age].extend(sum.iter().map(|x| x / picks[b][tree].len() as f64));
                    }
                }
            }
        }
        let at: Vec<HashMap<u32, u32>> = s.days.iter().map(|d| d.clone().map(|i| (s.sid[i], i as u32)).collect()).collect();
        for (t, d) in s.days.iter().enumerate() {
            for i in d.clone() {
                s.before.push([1, 2, 3].map(|k| t.checked_sub(k).filter(|&u| day_no[t] - day_no[u] == k as u32).and_then(|u| at[u].get(&s.sid[i]).copied())));
            }
        }
        s
    }

    /// 網路（或森林）的平均：用到的那幾批，加上同產業比的，再標準化
    fn side(&self, c: &Mix, tree: usize) -> Vec<f64> {
        let ages = 1 + c.0[1];
        let mean = |batches: &[usize]| -> Vec<f64> {
            let v: Vec<&Vec<f64>> = batches.iter().flat_map(|&b| &self.mean[b][tree][..ages]).collect();
            (0..self.sid.len()).map(|i| v.iter().map(|x| x[i]).sum::<f64>() / v.len() as f64).collect()
        };
        let mut out = mean(&c.batches());
        let w = SHARE[c.0[4]];
        if w > 0.0 {
            out.iter_mut().zip(mean(&[INDUSTRY])).for_each(|(a, b)| *a = (1.0 - w) * *a + w * b);
        }
        standardize(&mut out, &self.days);
        out
    }

    /// 每一列最後的分數
    fn score(&self, c: &Mix) -> Vec<f64> {
        let t = TREE[c.0[5]];
        let z: Vec<f64> = self.side(c, 0).into_iter().zip(self.side(c, 1)).map(|(n, f)| (1.0 - t) * n + t * f).collect();
        let back = WEEKS[c.0[0]] - 1;
        let mut out: Vec<f64> = (0..z.len())
            .map(|i| {
                let past: Vec<f64> = self.before[i][..back].iter().flatten().map(|&j| z[j as usize]).collect();
                (z[i] + past.iter().sum::<f64>()) / (1 + past.len()) as f64
            })
            .collect();
        for d in &self.days {
            flatten(&mut out[d.clone()], &self.m[d.clone()], LAMBDA);
        }
        out
    }

    /// 每一年的平均（2010 年起）；`one(那天的列, 分數)`
    fn by_year(&self, score: &[f64], one: impl Fn(&[usize], &[f64]) -> Option<f64>) -> Vec<f64> {
        let mut sum = [(0.0, 0.0); YEARS];
        for (d, date) in self.days.iter().zip(&self.dates) {
            let known: Vec<usize> = d.clone().filter(|&i| self.rel[i].is_finite()).collect();
            if known.len() < MIN_STOCKS {
                continue;
            }
            if let Some(v) = one(&known, score) {
                let s = &mut sum[(date.year() - 2010) as usize];
                *s = (s.0 + v, s.1 + 1.0);
            }
        }
        sum.iter().map(|(s, n)| s / n).collect()
    }

    /// 排名相關
    fn corr(&self, c: &Mix) -> Vec<f64> {
        self.by_year(&self.score(c), |who, s| Some(rank_corr(&who.iter().map(|&i| s[i]).collect::<Vec<_>>(), &who.iter().map(|&i| self.rel[i]).collect::<Vec<_>>())))
    }

    /// 名單：（看好的上漲比例 − 不看好的）÷ 2、看好的平常幅度是全部的幾倍
    fn list(&self, c: &Mix) -> [Vec<f64>; 2] {
        let score = self.score(c);
        let order = |who: &[usize]| {
            let mut v = who.to_vec();
            v.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(self.sid[a].cmp(&self.sid[b])));
            v
        };
        let mean = |v: &[usize], f: &dyn Fn(usize) -> f64| v.iter().map(|&i| f(i)).sum::<f64>() / v.len() as f64;
        let up = |i: usize| f64::from(u8::from(self.ret[i] > 0.0));
        [
            self.by_year(&score, |who, _| { let v = order(who); Some((mean(&v[..N], &up) - mean(&v[v.len() - N..], &up)) / 2.0) }),
            self.by_year(&score, |who, _| { let v = order(who); Some(mean(&v[..N], &|i| self.m[i]) / mean(&v, &|i| self.m[i])) }),
        ]
    }
}

fn avg(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

// ---------------------------------------------------------------- 遞迴驗證（`table`：每一種組合每一年的成績）

/// 看得到的年份裡成績最好的組合
fn choose(table: &[Vec<f64>], hidden: &[usize]) -> usize {
    let see = |k: usize| avg(&table[k].iter().enumerate().filter(|(y, _)| !hidden.contains(y)).map(|x| *x.1).collect::<Vec<_>>());
    (0..table.len()).fold(0, |best, k| if see(k) > see(best) { k } else { best })
}

/// 藏起來的年份，挑到的比現在的好多少
fn hide(table: &[Vec<f64>], hidden: &[usize]) -> (usize, f64) {
    let k = choose(table, hidden);
    (k, avg(&hidden.iter().map(|&y| table[k][y] - table[Mix::NOW.index()][y]).collect::<Vec<_>>()))
}

/// 精簡：一個一個改回現在的做法；少不到 0.0005、或不到 4 年比較差的（用處最小的先）就改回去
fn simplify(table: &[Vec<f64>], mut c: Mix, mut log: impl FnMut(String)) -> Mix {
    loop {
        let mut weak: Option<(f64, usize, Mix)> = None;
        for i in (0..6).filter(|&i| c.0[i] > 0) {
            let mut less = c;
            less.0[i] = 0;
            let gain: Vec<f64> = table[c.index()].iter().zip(&table[less.index()]).map(|(a, b)| a - b).collect();
            let (use_, years) = (avg(&gain), gain.iter().filter(|g| **g > 0.0).count());
            let ok = use_ >= 0.0005 && years >= 4;
            log(format!("    {}：用處 {use_:+.4}、{years}／6 年有用{}", Mix(std::array::from_fn(|k| if k == i { c.0[k] } else { 0 })).text(), if ok { "" } else { " → 不夠" }));
            if !ok && weak.as_ref().is_none_or(|w| use_ < w.0) {
                weak = Some((use_, i, less));
            }
        }
        let Some((_, _, less)) = weak else { return c };
        c = less;
        log(format!("  拿掉一個，剩：{}", c.text()));
    }
}

fn four(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:+.4}")).collect::<Vec<_>>().join(" ")
}

/// 讀每一段的票
fn halves(data: &Dataset, wide: &[u16], work: &Path) -> Result<Vec<Half>> {
    let dir = work.join("votes_renew");
    let ps: Vec<Part> = parts(data, wide, 2009..2016).into_iter().filter(|p| (p.year, p.half) >= (2009, 1)).collect();
    ps.windows(2)
        .map(|w| {
            let (last, p) = (&w[0], &w[1]);
            let keep: Vec<usize> = (0..p.rows.len()).filter(|&k| wide[p.rows[k] as usize] > 0).collect();
            let all = |b: usize, tree: bool, from: &Part, next: bool| -> Result<Vec<Vec<f32>>> {
                (0..if tree { TREES } else { NETS }).map(|n| { let v = read_votes(&file(&dir, from, b, tree, n, next), p.rows.len())?; Ok(keep.iter().map(|&k| v[k] as f32).collect()) }).collect()
            };
            let votes = (0..BATCHES.len()).map(|b| Ok([[all(b, false, p, false)?, all(b, false, last, true)?], [all(b, true, p, false)?, all(b, true, last, true)?]])).collect::<Result<_>>()?;
            Ok(Half { rows: keep.iter().map(|&k| p.rows[k]).collect(), votes })
        })
        .collect()
}

/// 只看 2010–2015 年的六步驗證，結果存成 renew.json
pub fn design(work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let out = work.join("renew.json");
    ensure!(!out.exists(), "{} 已經有了：驗過就不再改", out.display());
    let data = early(work)?;
    let wide = wide_rank(&data, work, "early")?;
    let halves = halves(&data, &wide, work)?;
    let every = |_: usize, tree: bool| (0..if tree { TREES } else { NETS }).collect::<Vec<usize>>();
    let whole = Sample::new(&data, &halves, every, &HashSet::new());
    ensure!(whole.dates.iter().all(|d| (2010..2016).contains(&d.year())), "只能看 2010–2015");
    let all = Mix::all();
    let table: Vec<Vec<f64>> = par(threads, &all, || Ok(()), |(), c| Ok(whole.corr(c)))?;
    let now = &table[Mix::NOW.index()];
    let gain = |c: &Mix| -> Vec<f64> { table[c.index()].iter().zip(now).map(|(a, b)| a - b).collect() };
    let say = |s: String| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64());
    say(format!("{} 個日子、每天平均 {:.0} 檔。現在的做法 {:.4}（{}）", whole.days.len(), whole.sid.len() as f64 / whole.days.len() as f64, avg(now), four(now)));
    println!("1. 各自換一個（比現在多多少）：");
    for c in Mix::singles() {
        println!("  {:+.4}（{}）{}", avg(&gain(&c)), four(&gain(&c)), c.text());
    }
    let mut order: Vec<&Mix> = all.iter().collect();
    order.sort_by(|a, b| avg(&table[b.index()]).total_cmp(&avg(&table[a.index()])));
    println!("2. 216 種交互，最好的 8 種：");
    for c in &order[..8] {
        println!("  {:+.4}（{}）{}", avg(&gain(c)), four(&gain(c)), c.text());
    }
    println!("3. 藏一年、藏兩年：");
    let one: Vec<(usize, f64)> = (0..YEARS).map(|y| hide(&table, &[y])).collect();
    for (y, (k, g)) in one.iter().enumerate() {
        println!("  藏 {}：挑到「{}」，那一年 {g:+.4}", 2010 + y, all[*k].text());
    }
    let two: Vec<([usize; 2], usize, f64)> = (0..YEARS).flat_map(|a| (a + 1..YEARS).map(move |b| [a, b])).map(|h| { let (k, g) = hide(&table, &h); (h, k, g) }).collect();
    let one_gain: Vec<f64> = one.iter().map(|x| x.1).collect();
    let (one_years, two_good) = (one_gain.iter().filter(|g| **g > 0.0).count(), two.iter().filter(|t| t.2 > 0.0).count());
    println!("  藏一年：平均 {:+.4}、{one_years}／6 年比較好；藏兩年：{two_good}／15 種比較好、平均 {:+.4}", avg(&one_gain), avg(&two.iter().map(|t| t.2).collect::<Vec<_>>()));
    let best = all[choose(&table, &[])];
    println!("4. 精簡，從「{}」開始：", best.text());
    let last = simplify(&table, best, |s| println!("{s}"));
    let own = gain(&last);
    let own_years = own.iter().filter(|g| **g > 0.0).count();
    println!("  定案：「{}」，比現在多 {:+.4}（{}），{own_years}／6 年比較好", last.text(), avg(&own), four(&own));
    // 5. 換掉模型和股票
    let sids: Vec<u32> = whole.sid.iter().copied().collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    let draws: Vec<u64> = (0..200).map(|i| SEED + 50_000 + i).collect();
    let got: Vec<f64> = par(threads.min(6), &draws, || Ok(()), |(), &seed| {
        let mut x = seed;
        let picks: Vec<[Vec<usize>; 2]> = (0..BATCHES.len()).map(|_| [some_of(8, NETS, &mut x), some_of(5, TREES, &mut x)]).collect();
        let left: HashSet<usize> = some_of((sids.len() as f64 * 0.9).round() as usize, sids.len(), &mut x).into_iter().collect();
        let gone: HashSet<u32> = (0..sids.len()).filter(|i| !left.contains(i)).map(|i| sids[i]).collect();
        let s = Sample::new(&data, &halves, |b, tree| picks[b][usize::from(tree)].clone(), &gone);
        Ok(avg(&s.corr(&last)) - avg(&s.corr(&Mix::NOW)))
    })?;
    let share = got.iter().filter(|g| **g > 0.0).count() as f64 / got.len() as f64;
    println!("5. 換掉模型和股票 200 次：{:.0}% 比現在好、平均 {:+.4}、最低 {:+.4}", share * 100.0, avg(&got), got.iter().copied().fold(f64::INFINITY, f64::min));
    let (a, b) = (whole.list(&Mix::NOW), whole.list(&last));
    let (up, m) = (avg(&b[0]) - avg(&a[0]), avg(&b[1]) - avg(&a[1]));
    println!("6. 名單：上漲比例（兩邊平均）{:.4} → {:.4}（{:+.2} 點）；看好的平常幅度 {:.3} → {:.3} 倍", avg(&a[0]), avg(&b[0]), up * 100.0, avg(&a[1]), avg(&b[1]));
    let gates = [avg(&one_gain) >= 0.003 && one_years >= 5, two_good >= 12, own_years >= 5, share >= 0.9, up >= -0.005, m >= -0.02];
    let passed = last != Mix::NOW && gates.iter().all(|g| *g);
    println!("條件 {gates:?} → {}", if passed { "過" } else { "沒過，照舊" });
    let row = |c: &Mix| json!({ "mix": c, "text": c.text(), "by_year": table[c.index()] });
    let v: Value = json!({
        "plan": "docs/preregistration/stock_rank_evolve.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "days": whole.days.len(),
        "table": all.iter().map(row).collect::<Vec<_>>(), "hide_one": one.iter().enumerate().map(|(y, (k, g))| json!({ "hidden": 2010 + y, "chosen": all[*k].text(), "gain": g })).collect::<Vec<_>>(),
        "hide_two": two.iter().map(|(h, k, g)| json!({ "hidden": h.map(|y| 2010 + y), "chosen": all[*k].text(), "gain": g })).collect::<Vec<_>>(),
        "best": best.text(), "final": last, "final_text": last.text(), "gain": own, "draws_better": share, "draws": got, "list_now": a, "list_new": b, "gates": gates, "passed": passed,
    });
    Ok(std::fs::write(out, serde_json::to_string_pretty(&v)?)?)
}

/// 核對：第一批、這次的模型，和正式考試存下的 2010–2015 年的票一模一樣
pub fn same(work: &Path) -> Result<()> {
    let data = early(work)?;
    let wide = wide_rank(&data, work, "early")?;
    let (mine, before) = (work.join("votes_renew"), work.join("votes_early"));
    let mut n = 0;
    for p in parts(&data, &wide, 2010..2016) {
        for (tree, count, name) in [(false, NETS, "net"), (true, TREES, "tree")] {
            for k in 0..count {
                let old = std::fs::read(before.join(format!("{}h{}_{name}{k:02}_on_h{}.f32", p.year, p.half + 1, p.half + 1))).context("正式考試的票")?;
                ensure!(old == std::fs::read(file(&mine, &p, 0, tree, k, false))?, "{} 年第 {} 段的第 {k} 票不一樣", p.year, p.half + 1);
                n += 1;
            }
        }
    }
    println!("和正式考試存下的 {n} 票逐一核對，完全一樣");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::evolve::tests::data as example;
    use fincial_app::stockrank::forest::{self, Ground};
    use fincial_app::stockrank::model;

    #[test]
    fn with_todays_answers_the_nets_and_trees_are_the_same_as_live() {
        let d = example(60);
        let fold = Fold::before(&d, 2009, new_year(2009));
        let w: Vec<f32> = d.rows.iter().map(|r| if r.hot() { 1.0 } else { OUTSIDE }).collect();
        let r = Recipe { epochs: 0, ..RECIPES[0] };
        assert!(teach_net(&d, &fold, &w, &r, 3) == model::learn(&d, &fold, &r, HIDDEN[r.hidden], WD[r.wd], 3));
        let g = Grown { depth: 2, lr: 0.1, min_leaf: 50.0, cols: 0.3, trees: 5 };
        let rows: Vec<u32> = (0..80).collect();
        let (a, b) = (teach_forest(&bins(&d, &d.x, WIDTH, 2), &fold, &w, &g, 1), forest::grow(&Ground::new(&d, 2), &fold, &g, 1));
        assert_eq!(a.predict(&d.x, WIDTH, &rows), b.predict(&d.x, WIDTH, &rows));
    }

    #[test]
    fn answers_inside_the_range_are_ranked_together() {
        let d = example(30);
        // 每天前 45 檔在範圍裡（熱門 30、冷門 15）
        let wide: Vec<u16> = d.rows.iter().map(|r| if r.sid < 45 { r.sid as u16 + 1 } else { 0 }).collect();
        let cut = d.days[20];
        let f = range_fold(&d, &wide, 2008, cut, None);
        assert!(f.rows.iter().all(|&i| d.rows[i as usize].known.unwrap() < cut));
        // 範圍外的只有 15 檔（不到 20），不用
        assert!(f.rows.iter().all(|&i| wide[i as usize] > 0) && f.rows.len() % 45 == 0 && f.rows.windows(2).all(|w| w[0] < w[1]));
        let want = rank_labels(&(0..45).map(|i| f64::from(d.rows[i].rel)).collect::<Vec<_>>());
        assert_eq!(&f.z[..45], &want[..]);
        // 同產業比：每檔減掉同業（範圍裡）的中位數；一個人的產業減掉全部的中位數
        let industry: Vec<Option<String>> = (0..60).map(|s| match s { 0..=9 => Some("甲".into()), 10..=43 => Some("乙".into()), 44 => Some("丙".into()), _ => None }).collect();
        let g = range_fold(&d, &wide, 2008, cut, Some(&industry));
        let rel = |r: Range<usize>| r.map(|i| f64::from(d.rows[i].rel)).collect::<Vec<_>>();
        let (a, b, c) = (median(rel(0..10)), median(rel(10..44)), median(rel(0..45)));
        let want = rank_labels(&(0..45).map(|i| f64::from(d.rows[i].rel) - if i < 10 { a } else if i < 44 { b } else { c }).collect::<Vec<_>>());
        assert_eq!(&g.z[..45], &want[..]);
        assert!(g.rows == f.rows && g.z[..45] != f.z[..45]);
    }

    #[test]
    fn every_mix_has_its_own_place() {
        let all = Mix::all();
        assert_eq!((all.len(), all[0], Mix::singles().len()), (216, Mix::NOW, 9));
        assert!(all.iter().enumerate().all(|(i, c)| c.index() == i));
        let with = |v: usize, g: usize| Mix([0, 0, v, g, 0, 0]).batches();
        assert_eq!([with(0, 0), with(1, 0), with(0, 1), with(1, 1), with(0, 2), with(1, 2)], [vec![0], vec![0, 1], vec![2], vec![2, 3], vec![0, 2], vec![0, 1, 2, 3]]);
        assert_eq!(Mix::NOW.text(), "現在的做法");
        assert_eq!(Mix([1, 1, 1, 2, 2, 1]).text(), "分數看 2 週平均、上一次的模型也投票、票數加倍、兩種排法各一半、同產業比佔一半、提升樹一半");
    }

    /// 60 檔、5 個日子；每一批的每一票都是「那一批的方向 × 股票的號碼」
    fn sample() -> (Dataset, Vec<Half>) {
        let d = example(5);
        let votes = |sign: f32, n: usize, rows: &[u32]| vec![rows.iter().map(|&i| sign * d.rows[i as usize].sid as f32).collect::<Vec<f32>>(); n];
        let rows: Vec<u32> = (0..d.rows.len() as u32).collect();
        let half = Half { votes: (0..BATCHES.len()).map(|b| { let s = if b == INDUSTRY { -1.0 } else { 1.0 }; [[votes(s, NETS, &rows), votes(-s, NETS, &rows)], [votes(s, TREES, &rows), votes(s, TREES, &rows)]] }).collect(), rows };
        (d, vec![half])
    }

    #[test]
    fn votes_are_mixed_by_their_shares() {
        let (mut d, h) = sample();
        d.rows.iter_mut().for_each(|r| r.m = 0.1); // 平常幅度都一樣：不扣
        let every = |_: usize, tree: bool| (0..if tree { TREES } else { NETS }).collect::<Vec<usize>>();
        let s = Sample::new(&d, &h, every, &HashSet::new());
        assert_eq!((s.days.len(), s.sid.len(), s.before[0], s.before[60], s.before[4 * 60 + 7]), (5, 300, [None; 3], [Some(0), None, None], [Some(187), Some(127), Some(67)]));
        let mut z: Vec<f64> = (0..60).map(f64::from).collect();
        standardize(&mut z, std::slice::from_ref(&(0..60)));
        let near = |a: &[f64], k: f64| a[..60].iter().zip(&z).all(|(a, z)| (a - k * z).abs() < 1e-6);
        assert!(near(&s.score(&Mix::NOW), 1.0));
        // 同產業比的票方向相反：一半一半就抵銷，網路和森林都是 0；1／4 時標準化以後還是原本的
        assert!(near(&s.score(&Mix([0, 0, 0, 0, 2, 0])), 0.0) && near(&s.score(&Mix([0, 0, 0, 0, 1, 0])), 1.0));
        // 上一次的網路方向相反、森林一樣：只剩森林的比重
        assert!(near(&s.score(&Mix([0, 1, 0, 0, 0, 0])), 0.25) && near(&s.score(&Mix([0, 1, 0, 0, 0, 1])), 0.5));
        // 拿掉一檔以後照剩下的標準化
        let less = Sample::new(&d, &h, every, &HashSet::from([59]));
        assert_eq!(less.sid.len(), 295);
        assert!((less.score(&Mix::NOW)[..59].iter().sum::<f64>()).abs() < 1e-9);
    }

    #[test]
    fn a_months_scores_are_averaged() {
        let (mut d, mut h) = sample();
        d.rows.iter_mut().for_each(|r| r.m = 0.1);
        // 最後一天的順序整個倒過來
        for kinds in &mut h[0].votes {
            kinds.iter_mut().flatten().flatten().for_each(|v| v[240..].iter_mut().for_each(|x| *x = -*x));
        }
        let every = |_: usize, tree: bool| (0..if tree { TREES } else { NETS }).collect::<Vec<usize>>();
        let s = Sample::new(&d, &h, every, &HashSet::new());
        let now = s.score(&Mix::NOW);
        for (weeks, k) in [(1, 0.0), (2, -0.5)] {
            // 2 週：一半一半抵銷；4 週：三天正的、一天倒過來
            let v = s.score(&Mix([weeks, 0, 0, 0, 0, 0]));
            assert!((240..300).all(|i| (v[i] - k * now[i]).abs() < 1e-6), "{weeks}");
        }
    }

    #[test]
    fn the_choice_never_sees_the_hidden_year() {
        // 第 5 種在第 0 年特別好、別年都差；第 9 種每年好一點
        let mut t = vec![vec![0.1; 6]; 216];
        t[5] = vec![0.9, 0.05, 0.05, 0.05, 0.05, 0.05];
        t[9] = vec![0.11; 6];
        assert_eq!((choose(&t, &[]), choose(&t, &[0]), choose(&t, &[1, 2])), (5, 9, 5));
        let (k, g) = hide(&t, &[0]);
        assert!(k == 9 && (g - 0.01).abs() < 1e-12);
        assert!(hide(&t, &[1]).1 < 0.0, "靠一年的運氣，藏起來的年份就露出來");
    }

    #[test]
    fn only_what_helps_is_kept() {
        // S 每年多 0.01；T 平均多一點點（不到 0.0005）；P 只有一年有用
        let t: Vec<Vec<f64>> = Mix::all().iter().map(|c| (0..6).map(|y| 0.1 + 0.01 * f64::from(u8::from(c.0[0] == 2)) + 0.0003 * c.0[5] as f64 + if c.0[1] == 1 { if y == 0 { 0.03 } else { -0.002 } } else { 0.0 }).collect()).collect();
        let best = Mix::all()[choose(&t, &[])];
        assert_eq!(best, Mix([2, 1, 0, 0, 0, 1]));
        let mut n = 0;
        assert_eq!(simplify(&t, best, |_| n += 1), Mix([2, 0, 0, 0, 0, 0]));
        assert!(n > 4);
        let flat = vec![vec![0.1; 6]; 216];
        assert_eq!(simplify(&flat, Mix([1, 1, 1, 1, 1, 1]), |_| {}), Mix::NOW);
    }
}

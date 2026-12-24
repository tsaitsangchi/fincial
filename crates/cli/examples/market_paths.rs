//! 大盤的機會改成「照現在的波動，放大或縮小過去的走勢」：準不準（docs/preregistration/market_paths.md，2026-12-22 看結果之前寫好）。
//!
//! - `pick`：只看 2012–2018，從事先寫好的範圍裡挑一個配方，寫進 `data/market_paths_recipe.json`。
//! - `valid`：挑出來的那一個在 2019–2022 的成績（只跑一次）；`final`：通過驗證才跑 2023 起（只跑一次）。結果在 `data/market_paths.json`。
//!
//! - `up`：第二次嘗試，只換漲的機會，用 2023 起檢驗（docs/preregistration/market_paths_up.md；只跑一次，結果在 `data/market_paths_up.json`）。
//!
//! 用法：cargo run --release -p fincial-cli --example market_paths -- pick|valid|final|up

use anyhow::{Context, Result, bail};
use chrono::{Datelike, NaiveDate};
use fincial_core::decimal::to_f64;
use fincial_features::ahead;
use fincial_features::next5::{self, FEATURES, FIVE, Inputs, WalkDay};
use fincial_features::train::logistic_l2;
use fincial_storage::{SqliteStorage, Storage};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::sync::atomic::{AtomicUsize, Ordering};

const RECIPE: &str = "data/market_paths_recipe.json";
const OUT: &str = "data/market_paths.json";
const OUT_UP: &str = "data/market_paths_up.json";
const PICK: (i32, i32) = (2012, 2018);
const VALID: (i32, i32) = (2019, 2022);
const FINAL: (i32, i32) = (2023, 2100);
/// 0 是第 5 天收盤 ±2%；其他是到第 k 天為止曾經 ±θ(k)
const WHEN: [usize; 4] = [5, 10, 20, 30];
const BLOCK: usize = 30;
const B: usize = 2000;
const THREADS: usize = 10;

/// 怎麼和現在的模型合起來
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum Mix {
    Alone,
    /// 取 log odds 後平均，新的占多少
    Average(f64),
    /// 當成第 16 個線索；線索最多算到 ± 幾個標準差（0 是不限）
    Clue(f64),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Recipe {
    /// 猜波動的線索：0 只用過去波動；1 加 VIX；2 再加最近的跌幅
    vol: usize,
    /// 走勢的池子從哪一年起
    from: i32,
    /// 照「像不像現在」加權的寬度；0 是不加權
    near: f64,
    mix: Mix,
    /// 最近幾個有答案的日子說的比實際多多少；0 是不用（只有 `Clue` 用得到）
    miss: usize,
}

impl Recipe {
    /// 差不多一樣好時選簡單的
    fn complexity(&self) -> usize {
        self.vol
            + usize::from(self.from != 2000)
            + 2 * usize::from(self.near > 0.0)
            + match self.mix {
                Mix::Alone => 0,
                Mix::Average(_) => 1,
                Mix::Clue(c) => 3 + usize::from(c > 0.0),
            }
            + 2 * usize::from(self.miss > 0)
    }
}

struct World {
    inp: Inputs,
    /// 每天的實際波動（變異數）取對數：過去 1、5、20、60 天，VIX，最近 1、5、20 天的跌幅（÷ 波動，最多 −3）
    vol_x: Vec<Option<[f64; 8]>>,
    /// 每天的變異數
    rv: Vec<f64>,
    /// 像不像現在：過去 20 天波動、離一年高點、離 200 日均線
    state: Vec<Option<[f64; 3]>>,
}

fn load() -> Result<World> {
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let inp = fincial_app::next5::inputs(&store)?;
    let bars: Vec<_> = store.daily_bars("TAIEX", None, None)?.into_iter().filter(|b| b.volume > 0).collect();
    anyhow::ensure!(bars.iter().map(|b| b.date).eq(inp.dates.iter().copied()), "日期對不上");
    let n = bars.len();
    let vix: std::collections::HashMap<NaiveDate, f64> =
        store.feature_values(fincial_features::FEATURE_SET, None, None)?.into_iter().filter(|v| v.name == "vix").map(|v| (v.date, v.value)).collect();
    let c = &inp.close;
    let rv: Vec<f64> = (0..n)
        .map(|i| {
            let b = &bars[i];
            let (o, h, l, k) = (to_f64(b.open), to_f64(b.high), to_f64(b.low), to_f64(b.close));
            let gap = if i > 0 { (o / c[i - 1]).ln() } else { 0.0 };
            let range = 0.5 * (h / l).ln().powi(2) - (2.0 * 2f64.ln() - 1.0) * (k / o).ln().powi(2);
            (gap * gap + range.max(0.0)).max(1e-6)
        })
        .collect();
    let mean = |i: usize, m: usize| rv[i + 1 - m..=i].iter().sum::<f64>() / m as f64;
    let vol_x = (0..n)
        .map(|i| {
            if i < 60 {
                return None;
            }
            let day = mean(i, 20).sqrt();
            let fall = |m: usize| ((c[i] / c[i - m]).ln() / (day * (m as f64).sqrt())).clamp(-3.0, 0.0);
            Some([rv[i].ln(), mean(i, 5).ln(), mean(i, 20).ln(), mean(i, 60).ln(), vix.get(&bars[i].date)?.ln(), fall(1), fall(5), fall(20)])
        })
        .collect();
    let state = (0..n)
        .map(|i| {
            if i < 60 {
                return None;
            }
            let top = c[i.saturating_sub(249)..=i].iter().copied().fold(f64::MIN, f64::max);
            let w = &c[i.saturating_sub(199)..=i];
            Some([mean(i, 20).ln(), (c[i] / top).ln(), (c[i] / (w.iter().sum::<f64>() / w.len() as f64)).ln()])
        })
        .collect();
    Ok(World { inp, vol_x, rv, state })
}

/// 最小平方法（正規方程；第 0 個係數是截距）
fn ols(x: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let p = x[0].len();
    let mut a = vec![vec![0.0; p + 1]; p];
    for (r, t) in x.iter().zip(y) {
        for i in 0..p {
            for j in 0..p {
                a[i][j] += r[i] * r[j];
            }
            a[i][p] += r[i] * t;
        }
    }
    for i in 0..p {
        a[i][i] += 1e-9;
    }
    for i in 0..p {
        let m = (i..p).max_by(|&u, &v| a[u][i].abs().total_cmp(&a[v][i].abs())).unwrap();
        a.swap(i, m);
        for r in 0..p {
            if r != i {
                let f = a[r][i] / a[i][i];
                for q in i..=p {
                    let v = a[i][q];
                    a[r][q] -= f * v;
                }
            }
        }
    }
    (0..p).map(|i| a[i][p] / a[i][i]).collect()
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(0.005, 0.995);
    (p / (1.0 - p)).ln()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// 之後 k 天的（漲的極端, 跌的極端）對數報酬：第 5 天看收盤，其他看曾經到過的
fn walked(c: &[f64], i: usize, k: usize) -> (f64, f64) {
    if k == 5 {
        let r = (c[i + 5] / c[i]).ln();
        return (r, r);
    }
    c[i + 1..=i + k].iter().fold((f64::MIN, f64::MAX), |(h, l), x| { let r = (x / c[i]).ln(); (h.max(r), l.min(r)) })
}

fn limits(k: usize) -> (f64, f64) {
    let t = if k == 5 { 0.02 } else { ahead::threshold(k) };
    ((1.0 + t).ln(), (1.0 - t).ln())
}

fn outcome(c: &[f64], i: usize, k: usize) -> Option<(bool, bool)> {
    if k == 5 { c.get(i + 5).map(|x| (x / c[i] - 1.0 >= 0.02, x / c[i] - 1.0 <= -0.02)) } else { ahead::touched(c, i, k) }
}

/// 某一年、某一個 k 的走勢池子：年初時已經知道結果的日子
struct Pool {
    /// 每天猜的波動（標準差，差一個常數倍沒關係）；池子以外的日子也有
    sigma: Vec<Option<f64>>,
    days: Vec<usize>,
    /// 每一天之後的走勢 ÷ 那天猜的波動
    up: Vec<f64>,
    down: Vec<f64>,
    /// 排好的（不加權時用）
    up_sorted: Vec<f64>,
    down_sorted: Vec<f64>,
    /// 狀態的平均和標準差
    scale: [(f64, f64); 3],
}

fn pool(w: &World, first: usize, k: usize, vol: usize, from: i32) -> Pool {
    let c = &w.inp.close;
    let cols = [4, 5, 8][vol];
    let row = |i: usize| w.vol_x[i].map(|x| std::iter::once(1.0).chain(x[..cols].iter().copied()).collect::<Vec<f64>>());
    let days: Vec<usize> = (0..first.saturating_sub(k)).filter(|&i| w.inp.dates[i].year() >= from && w.vol_x[i].is_some() && w.state[i].is_some()).collect();
    let x: Vec<Vec<f64>> = days.iter().map(|&i| row(i).unwrap()).collect();
    let y: Vec<f64> = days.iter().map(|&i| (w.rv[i + 1..=i + k].iter().sum::<f64>() / k as f64).ln()).collect();
    let b = ols(&x, &y);
    let sigma: Vec<Option<f64>> = (0..c.len()).map(|i| row(i).map(|r| (0.5 * r.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>()).exp())).collect();
    let (up, down): (Vec<f64>, Vec<f64>) = days.iter().map(|&i| { let (h, l) = walked(c, i, k); let s = sigma[i].unwrap(); (h / s, l / s) }).unzip();
    let sorted = |v: &[f64]| { let mut v = v.to_vec(); v.sort_by(f64::total_cmp); v };
    let scale = std::array::from_fn(|j| {
        let v: Vec<f64> = days.iter().map(|&i| w.state[i].unwrap()[j]).collect();
        let m = v.iter().sum::<f64>() / v.len() as f64;
        (m, (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len() as f64).sqrt().max(1e-9))
    });
    Pool { sigma, up_sorted: sorted(&up), down_sorted: sorted(&down), days, up, down, scale }
}

impl Pool {
    /// 第 i 天的兩個機會
    fn chance(&self, w: &World, i: usize, k: usize, near: f64) -> Option<(f64, f64)> {
        let s = self.sigma[i]?;
        let (hi, lo) = limits(k);
        let (hi, lo) = (hi / s, lo / s);
        let n = self.days.len() as f64;
        if near == 0.0 {
            let up = n - self.up_sorted.partition_point(|x| *x < hi) as f64;
            let down = self.down_sorted.partition_point(|x| *x <= lo) as f64;
            return Some((up / n, down / n));
        }
        let now = w.state[i]?;
        let (mut all, mut up, mut down) = (1e-9, 0.0, 0.0);
        for (j, &d) in self.days.iter().enumerate() {
            let x = w.state[d].unwrap();
            let q: f64 = (0..3).map(|a| ((x[a] - now[a]) / (self.scale[a].1 * near)).powi(2)).sum();
            let g = (-0.5 * q).exp();
            all += g;
            up += if self.up[j] >= hi { g } else { 0.0 };
            down += if self.down[j] <= lo { g } else { 0.0 };
        }
        Some((up / all, down / all))
    }
}

/// 每一天、每一件事：對手的機會、平常的比例、實際有沒有發生。`ev` 是 2 × WHEN 的位置 + (0 漲、1 跌)
struct Rival {
    p: Vec<Vec<Option<(f64, f64)>>>,
    y: Vec<Vec<Option<bool>>>,
}

fn rival(w: &World) -> Rival {
    let n = w.inp.close.len();
    let days: Vec<Vec<Option<WalkDay>>> = std::thread::scope(|s| {
        let hs: Vec<_> = WHEN.iter().map(|&k| s.spawn(move || if k == 5 { next5::walk_forward_spec(&w.inp, 2012, FIVE) } else { ahead::walk_forward(&w.inp, 2012, k) })).collect();
        hs.into_iter().map(|h| h.join().expect("計算中斷")).collect()
    });
    let mut p = Vec::new();
    let mut y = Vec::new();
    for (t, &k) in WHEN.iter().enumerate() {
        p.push((0..n).map(|i| days[t][i].map(|d| (d.up, d.base_up))).collect());
        p.push((0..n).map(|i| days[t][i].map(|d| (d.down, d.base_down))).collect());
        y.push((0..n).map(|i| outcome(&w.inp.close, i, k).map(|o| o.0)).collect());
        y.push((0..n).map(|i| outcome(&w.inp.close, i, k).map(|o| o.1)).collect());
    }
    Rival { p, y }
}

/// 一個配方在 `years` 每一天、8 件事的機會
fn run(w: &World, rv: &Rival, base: (usize, i32, f64), mixes: &[(Mix, usize)], years: (i32, i32)) -> Vec<Vec<Vec<Option<f64>>>> {
    let (vol, from, near) = base;
    let (n, c) = (w.inp.close.len(), &w.inp.close);
    let mut out = vec![vec![vec![None; n]; WHEN.len() * 2]; mixes.len()];
    let value = |j: usize, i: usize| w.inp.features[j][i].filter(|v| v.is_finite());
    let full = |i: usize| (0..FEATURES.len()).all(|j| value(j, i).is_some());
    let last = w.inp.dates.last().map_or(0, |d| d.year());
    for year in years.0..=years.1.min(last) {
        let first = w.inp.dates.partition_point(|d| d.year() < year);
        let test: Vec<usize> = (first..n).take_while(|&i| w.inp.dates[i].year() == year).filter(|&i| full(i)).collect();
        for (t, &k) in WHEN.iter().enumerate() {
            let pl = pool(w, first, k, vol, from);
            let need_train = mixes.iter().any(|m| matches!(m.0, Mix::Clue(_)));
            let longest = mixes.iter().map(|m| m.1).max().unwrap_or(0);
            let rows: Vec<usize> = if need_train { (0..first - k).filter(|&i| full(i)).collect() } else { vec![] };
            // 新的機會：測試的日子、訓練的日子，和往前找「最近說的準不準」要用的日子
            let start = rows.first().map_or(test[0], |r| r.saturating_sub(longest + k));
            let mut fresh: Vec<Option<(f64, f64)>> = vec![None; n];
            for i in if need_train { start } else { test[0] }..=*test.last().unwrap() {
                fresh[i] = pl.chance(w, i, k, near);
            }
            // 最近 m 個已經有答案的日子：實際 − 說的（漲、跌）
            let miss = |i: usize, m: usize| -> Option<(f64, f64)> {
                let e = i.checked_sub(k)?;
                let (mut u, mut d, mut got) = (0.0, 0.0, 0);
                for s in (e + 1).checked_sub(m)?..=e {
                    let ((pu, pd), (a, b)) = (fresh[s]?, outcome(c, s, k)?);
                    u += f64::from(u8::from(a)) - pu;
                    d += f64::from(u8::from(b)) - pd;
                    got += 1;
                }
                (got == m).then_some((u / m as f64, d / m as f64))
            };
            for (mi, &(mix, m)) in mixes.iter().enumerate() {
                match mix {
                    Mix::Alone => {
                        for &i in &test {
                            if let Some((u, d)) = fresh[i] {
                                (out[mi][2 * t][i], out[mi][2 * t + 1][i]) = (Some(u), Some(d));
                            }
                        }
                    }
                    Mix::Average(a) => {
                        for &i in &test {
                            if let (Some((u, d)), Some(ru), Some(rd)) = (fresh[i], rv.p[2 * t][i], rv.p[2 * t + 1][i]) {
                                out[mi][2 * t][i] = Some(sigmoid(a * logit(u) + (1.0 - a) * logit(ru.0)));
                                out[mi][2 * t + 1][i] = Some(sigmoid(a * logit(d) + (1.0 - a) * logit(rd.0)));
                            }
                        }
                    }
                    Mix::Clue(clip) => {
                        let use_rows: Vec<usize> = rows.iter().copied().filter(|&i| fresh[i].is_some() && (m == 0 || miss(i, m).is_some())).collect();
                        let zs: Vec<(f64, f64)> = (0..FEATURES.len())
                            .map(|j| {
                                let v: Vec<f64> = use_rows.iter().map(|&i| value(j, i).unwrap()).collect();
                                let mean = v.iter().sum::<f64>() / v.len() as f64;
                                let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt();
                                (mean, if sd == 0.0 { 1.0 } else { sd })
                            })
                            .collect();
                        for side in 0..2 {
                            let clue = |i: usize| -> Option<Vec<f64>> {
                                let f = fresh[i]?;
                                let mut r: Vec<f64> = (0..FEATURES.len())
                                    .map(|j| {
                                        let z = (value(j, i).unwrap() - zs[j].0) / zs[j].1;
                                        if clip > 0.0 { z.clamp(-clip, clip) } else { z }
                                    })
                                    .collect();
                                r.push(logit(if side == 0 { f.0 } else { f.1 }));
                                if m > 0 {
                                    let (u, d) = miss(i, m)?;
                                    r.extend([5.0 * u, 5.0 * d]);
                                }
                                Some(r)
                            };
                            let x: Vec<Vec<f64>> = use_rows.iter().map(|&i| clue(i).unwrap()).collect();
                            let y: Vec<f64> = use_rows.iter().map(|&i| { let o = outcome(c, i, k).unwrap(); f64::from(u8::from(if side == 0 { o.0 } else { o.1 })) }).collect();
                            let cols: Vec<Vec<f64>> = (0..x[0].len()).map(|j| x.iter().map(|r| r[j]).collect()).collect();
                            let (b0, b) = logistic_l2(&cols, &y, 0.1);
                            for &i in &test {
                                if let Some(r) = clue(i) {
                                    out[mi][2 * t + side][i] = Some(sigmoid(b0 + r.iter().zip(&b).map(|(a, b)| a * b).sum::<f64>()));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// 期間內每天的 d（8 件事的平均、漲的 4 件、跌的 4 件），和每一件事的（Brier 比對手小多少 %、新的 BSS、對手的 BSS）
struct Score {
    d: Vec<f64>,
    side: [f64; 2],
    each: Vec<(f64, f64, f64)>,
}

fn score(w: &World, rv: &Rival, p: &[Vec<Option<f64>>], years: (i32, i32)) -> Score {
    let n = w.inp.close.len();
    let inside = |i: usize| (years.0..=years.1).contains(&w.inp.dates[i].year());
    let mut d = vec![(0.0, 0usize); n];
    let mut each = Vec::new();
    for ev in 0..p.len() {
        let rows: Vec<(usize, f64, f64, f64)> = (0..n)
            .filter(|&i| inside(i))
            .filter_map(|i| {
                let ((old, usual), new, y) = (rv.p[ev][i]?, p[ev][i]?, f64::from(u8::from(rv.y[ev][i]?)));
                Some((i, (old - y).powi(2), (new - y).powi(2), (usual - y).powi(2)))
            })
            .collect();
        let m = rows.len() as f64;
        let (a, b, u) = rows.iter().fold((0.0, 0.0, 0.0), |s, r| (s.0 + r.1 / m, s.1 + r.2 / m, s.2 + r.3 / m));
        for r in &rows {
            d[r.0].0 += (r.1 - r.2) / a;
            d[r.0].1 += 1;
        }
        each.push((1.0 - b / a, 1.0 - b / u, 1.0 - a / u));
    }
    let side = [0, 1].map(|s| (0..WHEN.len()).map(|t| each[2 * t + s].0).sum::<f64>() / WHEN.len() as f64);
    Score { d: d.into_iter().filter(|x| x.1 > 0).map(|x| x.0 / p.len() as f64).collect(), side, each }
}

/// 固定種子的亂數（splitmix64）
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// 重抽 B 次、一次抽連續 BLOCK 天：平均大於 0 的比例
fn boot(d: &[f64]) -> f64 {
    let mut rng = Rng(20_261_222);
    let wins = (0..B)
        .filter(|_| {
            let (mut sum, mut got) = (0.0, 0);
            while got < d.len() {
                let len = BLOCK.min(d.len() - got);
                let s = rng.below(d.len() - len + 1);
                sum += d[s..s + len].iter().sum::<f64>();
                got += len;
            }
            sum > 0.0
        })
        .count();
    wins as f64 / B as f64
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

fn report(s: &Score) -> Value {
    let each: Vec<Value> = s
        .each
        .iter()
        .enumerate()
        .map(|(ev, (gain, new, old))| {
            let k = WHEN[ev / 2];
            json!({"事件": format!("第 {k} 天{}{}", if k == 5 { "收盤" } else { "為止曾經" }, if ev % 2 == 0 { "漲" } else { "跌" }), "Brier 小了": gain, "BSS 新的": new, "BSS 現在的": old})
        })
        .collect();
    json!({"天數": s.d.len(), "平均 d": mean(&s.d), "可行機率": boot(&s.d), "漲的 4 件事": s.side[0], "跌的 4 件事": s.side[1], "每一件": each})
}

fn show(name: &str, v: &Value) {
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN) * 100.0;
    println!("{name}：{} 天，平均比現在的準 {:+.2}%、可行機率 {:.0}%；漲 {:+.2}%、跌 {:+.2}%", v["天數"], f(v, "平均 d"), f(v, "可行機率"), f(v, "漲的 4 件事"), f(v, "跌的 4 件事"));
    for e in v["每一件"].as_array().into_iter().flatten() {
        println!("   {}：{:+.2}%（BSS {:+.3}，現在的 {:+.3}）", e["事件"].as_str().unwrap_or(""), f(e, "Brier 小了"), f(e, "BSS 新的") / 100.0, f(e, "BSS 現在的") / 100.0);
    }
}

fn pick(w: &World, rv: &Rival) -> Result<()> {
    let mut mixes: Vec<(Mix, usize)> = vec![(Mix::Alone, 0), (Mix::Average(0.3), 0), (Mix::Average(0.5), 0), (Mix::Average(0.7), 0)];
    for clip in [0.0, 2.0, 3.0] {
        for miss in [0, 20, 60] {
            mixes.push((Mix::Clue(clip), miss));
        }
    }
    let mut bases = Vec::new();
    for vol in 0..3 {
        for from in [2000, 2006] {
            for near in [0.0, 0.5, 1.0, 2.0] {
                bases.push((vol, from, near));
            }
        }
    }
    let next = AtomicUsize::new(0);
    let mut all: Vec<(Recipe, Score)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..THREADS)
            .map(|_| {
                s.spawn(|| {
                    let mut got = Vec::new();
                    loop {
                        let b = next.fetch_add(1, Ordering::Relaxed);
                        if b >= bases.len() {
                            return got;
                        }
                        let p = run(w, rv, bases[b], &mixes, PICK);
                        for (m, p) in mixes.iter().zip(&p) {
                            got.push((Recipe { vol: bases[b].0, from: bases[b].1, near: bases[b].2, mix: m.0, miss: m.1 }, score(w, rv, p, PICK)));
                        }
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("計算中斷")).collect()
    });
    all.sort_by(|a, b| mean(&b.1.d).total_cmp(&mean(&a.1.d)));
    println!("試了 {} 個配方（只看 {}–{} 年）；前 15 名：", all.len(), PICK.0, PICK.1);
    for (r, s) in all.iter().take(15) {
        println!("  {:+.2}%　漲 {:+.2}%　跌 {:+.2}%　{r:?}", mean(&s.d) * 100.0, s.side[0] * 100.0, s.side[1] * 100.0);
    }
    println!("各種合法裡最好的：");
    for m in &mixes {
        let (r, s) = all.iter().find(|(r, _)| (r.mix, r.miss) == *m).unwrap();
        println!("  {:+.2}%　{r:?}", mean(&s.d) * 100.0);
    }
    let top = mean(&all[0].1.d);
    let (r, s) = all.iter().filter(|(_, s)| top - mean(&s.d) < 0.001).min_by_key(|(r, _)| r.complexity()).unwrap();
    println!("當選（和第一名差不到 0.1 個百分點裡最簡單的）：{r:?}");
    let v = report(s);
    show("選配方期", &v);
    let list: Vec<Value> = all.iter().map(|(r, s)| json!({"recipe": r, "d": mean(&s.d), "up": s.side[0], "down": s.side[1]})).collect();
    std::fs::write(RECIPE, serde_json::to_string_pretty(&json!({"rule": "docs/preregistration/market_paths.md", "recipe": r, "選配方期": v, "tried": all.len(), "all": list}))?)?;
    Ok(())
}

fn check(w: &World, rv: &Rival, last: bool) -> Result<()> {
    let r: Recipe = serde_json::from_value(serde_json::from_slice::<Value>(&std::fs::read(RECIPE).context("先跑 pick")?)?["recipe"].clone())?;
    let mut out: Value = std::fs::read(OUT).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"rule": "docs/preregistration/market_paths.md", "recipe": r}));
    let (key, years) = if last { ("保留 2023 起", FINAL) } else { ("驗證 2019–2022", VALID) };
    if !out[key].is_null() {
        bail!("{key} 已經跑過，只跑一次");
    }
    if last && out["通過驗證"] != json!(true) {
        bail!("沒有通過驗證，保留期不跑");
    }
    let p = run(w, rv, (r.vol, r.from, r.near), &[(r.mix, r.miss)], years).pop().unwrap();
    let s = score(w, rv, &p, years);
    let v = report(&s);
    show(key, &v);
    let need = if last { 0.8 } else { 0.9 };
    let mut ok = mean(&s.d) > 0.0 && v["可行機率"].as_f64().is_some_and(|p| p >= need) && s.side.iter().all(|x| *x >= 0.0);
    if last {
        ok &= s.each.iter().all(|e| e.1 > 0.0);
    }
    out[key] = v;
    out[if last { "通過" } else { "通過驗證" }] = json!(ok);
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    println!("{}", if ok { "通過" } else { "沒有通過" });
    Ok(())
}

/// 只換漲的 4 件事，2023 起（docs/preregistration/market_paths_up.md）
fn up_only(w: &World, rv: &Rival) -> Result<()> {
    if std::path::Path::new(OUT_UP).exists() {
        bail!("{OUT_UP} 已經存在：只跑一次");
    }
    let r: Recipe = serde_json::from_value(serde_json::from_slice::<Value>(&std::fs::read(RECIPE).context("先跑 pick")?)?["recipe"].clone())?;
    let p = run(w, rv, (r.vol, r.from, r.near), &[(r.mix, r.miss)], FINAL).pop().unwrap();
    // 只留漲的：跌的和對手一樣，不列入 d
    let n = w.inp.close.len();
    let days: Vec<usize> = (0..n).filter(|&i| w.inp.dates[i].year() >= FINAL.0).collect();
    let mut d = vec![(0.0, 0usize); n];
    let mut each = Vec::new();
    for (t, &k) in WHEN.iter().enumerate() {
        let ev = 2 * t;
        let rows: Vec<(usize, f64, f64, f64, f64, f64)> = days
            .iter()
            .filter_map(|&i| {
                let ((old, usual), new, y) = (rv.p[ev][i]?, p[ev][i]?, f64::from(u8::from(rv.y[ev][i]?)));
                Some((i, (old - y).powi(2), (new - y).powi(2), (usual - y).powi(2), old, new))
            })
            .collect();
        let m = rows.len() as f64;
        let sum = |f: &dyn Fn(&(usize, f64, f64, f64, f64, f64)) -> f64| rows.iter().map(f).sum::<f64>() / m;
        let (a, b, u) = (sum(&|r| r.1), sum(&|r| r.2), sum(&|r| r.3));
        for x in &rows {
            d[x.0].0 += (x.1 - x.2) / a;
            d[x.0].1 += 1;
        }
        let happened = rows.iter().filter(|x| rv.y[ev][x.0] == Some(true)).count() as f64 / m;
        each.push(json!({"事件": format!("第 {k} 天漲"), "天數": rows.len(), "Brier 小了": 1.0 - b / a, "BSS 新的": 1.0 - b / u, "BSS 現在的": 1.0 - a / u,
            "實際比例": happened, "現在的平均機會": sum(&|r| r.4), "新的平均機會": sum(&|r| r.5)}));
    }
    let d: Vec<f64> = d.into_iter().filter(|x| x.1 > 0).map(|x| x.0 / WHEN.len() as f64).collect();
    let (gain, sure) = (mean(&d), boot(&d));
    let f = |v: &Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN);
    let ok = gain > 0.0
        && sure >= 0.9
        && each.iter().all(|e| f(e, "BSS 新的") > 0.0 && f(e, "Brier 小了") >= -0.02)
        && f(&each[0], "Brier 小了") >= -0.01;
    println!("2023 起，漲的 4 件事：{} 天，平均比現在的準 {:+.2}%、可行機率 {:.0}%", d.len(), gain * 100.0, sure * 100.0);
    for e in &each {
        println!(
            "   {}：{:+.2}%（BSS {:+.3}，現在的 {:+.3}）；實際 {:.1}%，現在的平均說 {:.1}%、新的 {:.1}%",
            e["事件"].as_str().unwrap_or(""), f(e, "Brier 小了") * 100.0, f(e, "BSS 新的"), f(e, "BSS 現在的"), f(e, "實際比例") * 100.0, f(e, "現在的平均機會") * 100.0, f(e, "新的平均機會") * 100.0
        );
    }
    println!("{}", if ok { "通過" } else { "沒有通過" });
    let out = json!({"rule": "docs/preregistration/market_paths_up.md", "recipe": r, "天數": d.len(), "平均 d": gain, "可行機率": sure, "每一件": each, "通過": ok});
    std::fs::write(OUT_UP, serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

fn main() -> Result<()> {
    let step = std::env::args().nth(1).unwrap_or_default();
    let w = load()?;
    let rv = rival(&w);
    match step.as_str() {
        "pick" => pick(&w, &rv),
        "valid" => check(&w, &rv, false),
        "final" => check(&w, &rv, true),
        "up" => up_only(&w, &rv),
        _ => bail!("用法：market_paths pick|valid|final|up"),
    }
}

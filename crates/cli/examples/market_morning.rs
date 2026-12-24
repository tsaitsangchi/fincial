//! 大盤燈號補上「往哪邊」（docs/preregistration/market_morning.md，2026-12-23 看結果之前寫好）。
//!
//! - 問題一（`--question 1`）：晚上的機會，把「往哪邊偏」縮小，會不會比較準。
//! - 問題二（`--question 2`）：隔天早上用同一天的美股收盤更新。
//! - 第二次登記（`--question 3`）：只有一種做法，方向固定留一半。
//!
//! `check`：不算成績，只看美股的日期對得對不對；`now`：現在的模型各段年份的樣子（頁面要寫的數字）；`look`、`open`、`size`：設計用，只看 2018 年以前；
//! `rounds`：2009–2018 年三輪驗證；`first`：2019–2022；`last`：2023 年起（只有問題二）。
//! 每一步只跑一次，結果寫進 `data/market_morning.json`。
//!
//! 用法：cargo run --release -p fincial-cli --example market_morning -- check|rounds|first|last --question 1|2|3

use std::collections::BTreeMap;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::next5::{self, FEATURES, FIVE, Inputs, WalkDay};
use fincial_features::train::logistic_l2;
use fincial_storage::{SqliteStorage, Storage};
use serde_json::{Value, json};

const RULE: &str = "docs/preregistration/market_morning.md";
const OUT: &str = "data/market_morning.json";
const US: [&str; 3] = ["us:^GSPC:Close", "us:^SOX:Close", "us:TSM:Close"];
const US_NAME: [&str; 3] = ["標普", "費半", "台積電 ADR"];
const DESIGN: (i32, i32) = (2009, 2018);
const FIRST: (i32, i32) = (2019, 2022);
const LAST: (i32, i32) = (2023, 2100);
const C: f64 = 0.1;
const H: usize = FIVE.horizon;
const T: f64 = FIVE.threshold;
const SEED: u64 = 20_261_223;
/// 差不到這麼多就選簡單的
const TIE: f64 = 0.001;

// ---------------------------------------------------------------- 小工具

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// 標準常態的累積機率（Hart 的近似，誤差 1e-15 上下）
fn cdf(x: f64) -> f64 {
    let z = x.abs();
    let tail = if z > 37.0 {
        0.0
    } else {
        let e = (-z * z / 2.0).exp();
        if z < 7.071_067_811_865_475 {
            let a = [3.526_249_659_989_11e-2, 0.700_383_064_443_688, 6.373_962_203_531_65, 33.912_866_078_383, 112.079_291_497_871, 221.213_596_169_931, 220.206_867_912_376];
            let b = [8.838_834_764_831_84e-2, 1.755_667_163_182_64, 16.064_177_579_207, 86.780_732_202_946_1, 296.564_248_779_674, 637.333_633_378_831, 793.826_512_519_948, 440.413_735_824_752];
            e * a.iter().fold(0.0, |s, c| s * z + c) / b.iter().fold(0.0, |s, c| s * z + c)
        } else {
            e / ((z + 1.0 / (z + 2.0 / (z + 3.0 / (z + 4.0 / (z + 0.65))))) * 2.506_628_274_631)
        }
    };
    if x > 0.0 { 1.0 - tail } else { tail }
}

/// [`cdf`] 的反函數（二分法，夠用就好）
fn quantile(p: f64) -> f64 {
    let (mut lo, mut hi) = (-8.0, 8.0);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if cdf(mid) < p { lo = mid } else { hi = mid }
    }
    0.5 * (lo + hi)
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

    /// 一次抽連續 `len` 天，抽到 `n` 天為止
    fn blocks(&mut self, n: usize, len: usize) -> Vec<usize> {
        let mut out = Vec::with_capacity(n + len);
        while out.len() < n {
            let k = len.min(n - out.len());
            let s = self.below(n - k + 1);
            out.extend(s..s + k);
        }
        out
    }
}

// ---------------------------------------------------------------- 資料

struct Day {
    date: NaiveDate,
    /// 晚上的機會和平常的比例
    night: Option<WalkDay>,
    /// 15 個線索（都有值才有）
    clues: Option<Vec<f64>>,
    /// 美股從晚上用的那個收盤，到台股下一個交易日開盤以前最後一個收盤，漲跌多少（對數）
    us: [f64; 3],
    /// 之後 5 個交易日的漲跌；還沒滿的沒有
    ret: Option<f64>,
    /// 下一個交易日開盤比今天收盤漲跌多少（0050）
    gap: Option<f64>,
    /// 從下一個交易日開盤起算的（只描述）
    from_open: Option<f64>,
}

fn num(p: impl ToString) -> f64 {
    p.to_string().parse().unwrap_or(f64::NAN)
}

/// `d` 以前（不含）最後一個美股收盤
fn before(s: &[(NaiveDate, f64)], d: NaiveDate) -> Option<(NaiveDate, f64)> {
    s.partition_point(|x| x.0 < d).checked_sub(1).map(|k| s[k])
}

fn load(store: &SqliteStorage) -> Result<Vec<Day>> {
    let inp: Inputs = fincial_app::next5::inputs(store)?;
    let us: Vec<Vec<(NaiveDate, f64)>> = US.iter().map(|id| store.series(id, None, None)).collect::<Result<_, _>>()?;
    // 0050 的（開盤, 收盤）：開盤那一下漲跌多少，用真的成交得到的價格
    let etf: BTreeMap<NaiveDate, (f64, f64)> =
        store.daily_bars("0050", None, None)?.iter().map(|b| (b.date, (num(b.open), num(b.close)))).filter(|(_, (o, c))| *o > 0.0 && *c > 0.0).collect();
    let night = next5::walk_forward_spec(&inp, 2007, FIVE);
    let n = inp.dates.len();
    (0..n - 1)
        .map(|i| {
            let mut x = [0.0; 3];
            for (j, s) in us.iter().enumerate() {
                let (a, b) = (before(s, inp.dates[i]).context("沒有美股")?, before(s, inp.dates[i + 1]).context("沒有美股")?);
                x[j] = (b.1 / a.1).ln();
            }
            let later = inp.close.get(i + H);
            // 除息、分割那天的缺口不是真的漲跌：超過 11% 的不算（漲跌停 10%）
            let gap = etf.get(&inp.dates[i]).zip(etf.get(&inp.dates[i + 1])).map(|(a, b)| b.0 / a.1 - 1.0).filter(|g| g.abs() < 0.11);
            Ok(Day {
                date: inp.dates[i],
                night: night[i],
                clues: (0..FEATURES.len()).map(|j| inp.features[j][i].filter(|v| v.is_finite())).collect(),
                us: x,
                ret: later.map(|c| c / inp.close[i] - 1.0),
                gap,
                from_open: later.zip(gap).map(|(c, g)| c / inp.close[i] / (1.0 + g) - 1.0),
            })
        })
        .collect()
}

// ---------------------------------------------------------------- 配方

#[derive(Debug, Clone, Copy, PartialEq)]
enum How {
    /// 晚上的機會換成常態分布，中心照美股移動；晚上的方向留幾成
    Push(f64),
    /// 15 個線索加上美股重新學
    Again,
    /// 先學會不會大動，再只用美股學往哪邊
    Apart,
}

#[derive(Debug, Clone, PartialEq)]
struct Recipe {
    us: Vec<usize>,
    how: How,
}

impl Recipe {
    fn name(&self) -> String {
        let how = match self.how {
            How::Push(s) => format!("推一下（晚上的方向留 {:.0}%）", s * 100.0),
            How::Again => "重學".into(),
            How::Apart => "大小和方向分開".into(),
        };
        if self.us.is_empty() { how } else { format!("{}，{how}", self.us.iter().map(|&j| US_NAME[j]).collect::<Vec<_>>().join("＋")) }
    }
}

/// 簡單的在前
fn recipes(question: usize) -> Vec<Recipe> {
    if question == 3 {
        return vec![Recipe { us: vec![], how: How::Push(0.5) }];
    }
    if question == 1 {
        return [0.5, 0.0].into_iter().map(|s| Recipe { us: vec![], how: How::Push(s) }).collect();
    }
    let sets = [vec![0], vec![1], vec![2], vec![0, 1], vec![0, 2], vec![0, 1, 2]];
    sets.into_iter()
        .flat_map(|us| [How::Push(1.0), How::Push(0.5), How::Push(0.0), How::Again, How::Apart].map(|how| Recipe { us: us.clone(), how }))
        .collect()
}

/// 兩個機會 → 一條常態分布的（往哪邊偏 ÷ 會動多大, 會動多大）
fn bell(up: f64, down: f64) -> (f64, f64) {
    let total = (up + down).max(1e-9);
    let k = if total > 0.98 { 0.98 / total } else { 1.0 };
    let (up, down) = ((up * k).max(1e-4), (down * k).max(1e-4));
    let (a, b) = (quantile(1.0 - up), quantile(down));
    let sd = 2.0 * T / (a - b);
    (T / sd - a, sd)
}

/// 中心在 `m`（用 `sd` 當單位）、寬度乘 `k`：漲超過、跌超過門檻的機會
fn tails(m: f64, sd: f64, k: f64) -> (f64, f64) {
    (1.0 - cdf((T / sd - m) / k), cdf((-T / sd - m) / k))
}

/// 一天先算好的：晚上的分布、平常的分布
#[derive(Clone, Copy)]
struct Shape {
    m: f64,
    usual: f64,
    sd: f64,
}

fn shape(w: &WalkDay) -> Shape {
    let (m, sd) = bell(w.up, w.down);
    Shape { m, usual: bell(w.base_up, w.base_down).0, sd }
}

/// 「推一下」：學美股每一項推多少、寬度的倍數（最大概似；兩三個到四個數字，用數值微分的牛頓法）
fn push_fit(rows: &[(Shape, Vec<f64>, f64)], keep: f64) -> Vec<f64> {
    let n = rows[0].1.len();
    let loss = |p: &[f64]| -> f64 {
        rows.iter()
            .map(|(s, x, r)| {
                let m = s.usual + keep * (s.m - s.usual) + x.iter().zip(p).map(|(x, g)| x * g / s.sd).sum::<f64>();
                let (up, down) = tails(m, s.sd, p[n].exp());
                let q = if *r >= T { up } else if *r <= -T { down } else { 1.0 - up - down };
                -q.max(1e-9).ln()
            })
            .sum::<f64>()
            / rows.len() as f64
    };
    let mut p = vec![0.0; n + 1];
    let mut at = loss(&p);
    let e = 1e-4;
    for _ in 0..40 {
        let bump = |i: usize, a: f64, j: usize, b: f64| {
            let mut q = p.clone();
            q[i] += a;
            q[j] += b;
            loss(&q)
        };
        let g: Vec<f64> = (0..=n).map(|i| (bump(i, e, i, 0.0) - bump(i, -e, i, 0.0)) / (2.0 * e)).collect();
        let mut h = vec![vec![0.0; n + 1]; n + 1];
        for i in 0..=n {
            for j in 0..=i {
                let v = (bump(i, e, j, e) - bump(i, e, j, -e) - bump(i, -e, j, e) + bump(i, -e, j, -e)) / (4.0 * e * e);
                (h[i][j], h[j][i]) = (v, v);
            }
            h[i][i] += 1e-6;
        }
        let step = solve(h, g.clone());
        // 走太遠就減半
        let mut k = 1.0;
        let better = loop {
            let q: Vec<f64> = p.iter().zip(&step).map(|(p, s)| p - k * s).collect();
            let v = loss(&q);
            if v < at {
                break Some((q, v));
            }
            k *= 0.5;
            if k < 1e-6 {
                break None;
            }
        };
        let Some((q, v)) = better else { break };
        let small = at - v < 1e-10;
        (p, at) = (q, v);
        if small {
            break;
        }
    }
    p
}

/// 解 h·x = g（高斯消去、選主元）
fn solve(mut h: Vec<Vec<f64>>, mut g: Vec<f64>) -> Vec<f64> {
    let n = g.len();
    for c in 0..n {
        let best = (c..n).max_by(|a, b| h[*a][c].abs().total_cmp(&h[*b][c].abs())).expect("有");
        h.swap(c, best);
        g.swap(c, best);
        for r in c + 1..n {
            let f = h[r][c] / h[c][c];
            let (top, below) = h.split_at_mut(r);
            below[0][c..].iter_mut().zip(&top[c][c..]).for_each(|(a, b)| *a -= f * b);
            g[r] -= f * g[c];
        }
    }
    for c in (0..n).rev() {
        g[c] = (g[c] - (c + 1..n).map(|k| h[c][k] * g[k]).sum::<f64>()) / h[c][c];
    }
    g
}

/// 標準化後的 L2 邏輯迴歸（和大盤模型相同）
struct Fit {
    scale: Vec<(f64, f64)>,
    b0: f64,
    b: Vec<f64>,
}

impl Fit {
    fn new(rows: &[Vec<f64>], y: &[f64]) -> Self {
        let n = rows.len() as f64;
        let scale: Vec<(f64, f64)> = (0..rows[0].len())
            .map(|j| {
                let m = rows.iter().map(|r| r[j]).sum::<f64>() / n;
                let s = (rows.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
                (m, if s == 0.0 { 1.0 } else { s })
            })
            .collect();
        let z: Vec<Vec<f64>> = scale.iter().enumerate().map(|(j, (m, s))| rows.iter().map(|r| (r[j] - m) / s).collect()).collect();
        let (b0, b) = logistic_l2(&z, y, C);
        Self { scale, b0, b }
    }

    fn chance(&self, x: &[f64]) -> f64 {
        sigmoid(self.b0 + self.scale.iter().zip(&self.b).zip(x).map(|(((m, s), b), v)| b * (v - m) / s).sum::<f64>())
    }
}

/// 每一天新的（漲, 跌）機會：`years` 每年重新學，只用年初時已經知道結果的日子
fn chances(days: &[Day], r: &Recipe, years: (i32, i32)) -> Vec<Option<(f64, f64)>> {
    let mut out = vec![None; days.len()];
    let pick = |d: &Day| -> Vec<f64> { r.us.iter().map(|&j| d.us[j]).collect() };
    let last = days.last().map_or(0, |d| d.date.year()).min(years.1);
    for year in years.0..=last {
        let cut = days.partition_point(|d| d.date.year() < year);
        let test: Vec<usize> = (cut..days.len()).take_while(|&i| days[i].date.year() == year).filter(|&i| days[i].night.is_some()).collect();
        // 年初時已經知道結果的
        let known = &days[..cut.saturating_sub(H)];
        match r.how {
            How::Push(keep) => {
                let fit = if r.us.is_empty() {
                    vec![0.0]
                } else {
                    let rows: Vec<(Shape, Vec<f64>, f64)> = known.iter().filter_map(|d| Some((shape(d.night.as_ref()?), pick(d), d.ret?))).collect();
                    push_fit(&rows, keep)
                };
                for i in test {
                    let s = shape(days[i].night.as_ref().expect("已篩選"));
                    let m = s.usual + keep * (s.m - s.usual) + pick(&days[i]).iter().zip(&fit).map(|(x, g)| x * g / s.sd).sum::<f64>();
                    out[i] = Some(tails(m, s.sd, fit[r.us.len()].exp()));
                }
            }
            How::Again => {
                let row = |d: &Day| -> Option<Vec<f64>> { Some([d.clues.clone()?, pick(d)].concat()) };
                let (x, ret): (Vec<Vec<f64>>, Vec<f64>) = known.iter().filter_map(|d| Some((row(d)?, d.ret?))).unzip();
                let y = |f: &dyn Fn(f64) -> bool| ret.iter().map(|r| f64::from(u8::from(f(*r)))).collect::<Vec<f64>>();
                let (up, down) = (Fit::new(&x, &y(&|r| r >= T)), Fit::new(&x, &y(&|r| r <= -T)));
                for i in test {
                    out[i] = row(&days[i]).map(|x| (up.chance(&x), down.chance(&x)));
                }
            }
            How::Apart => {
                let (x, ret): (Vec<Vec<f64>>, Vec<f64>) = known.iter().filter_map(|d| Some((d.clues.clone()?, d.ret?))).unzip();
                let big = Fit::new(&x, &ret.iter().map(|r| f64::from(u8::from(r.abs() >= T))).collect::<Vec<_>>());
                // 美股的漲跌用台股那時候會動多大當單位
                let side = |d: &Day| -> Option<Vec<f64>> {
                    let sd = shape(d.night.as_ref()?).sd;
                    Some(pick(d).iter().map(|v| v / sd).collect())
                };
                let (x, y): (Vec<Vec<f64>>, Vec<f64>) =
                    known.iter().filter_map(|d| Some((side(d)?, d.ret.filter(|r| r.abs() >= T)?))).map(|(x, r)| (x, f64::from(u8::from(r > 0.0)))).unzip();
                let way = Fit::new(&x, &y);
                for i in test {
                    let d = &days[i];
                    out[i] = d.clues.as_ref().zip(side(d)).map(|(c, s)| {
                        let (b, w) = (big.chance(c), way.chance(&s));
                        (b * w, b * (1.0 - w))
                    });
                }
            }
        }
    }
    out
}

// ---------------------------------------------------------------- 計分

/// 有答案、對手和新的都有機會的一天
#[derive(Clone, Copy)]
struct Mark {
    year: i32,
    old: (f64, f64),
    new: (f64, f64),
    base: (f64, f64),
    ret: f64,
    from_open: Option<f64>,
}

fn marks(days: &[Day], p: &[Option<(f64, f64)>], years: (i32, i32)) -> Vec<Mark> {
    days.iter()
        .zip(p)
        .filter(|(d, _)| (years.0..=years.1).contains(&d.date.year()))
        .filter_map(|(d, p)| {
            let w = d.night?;
            Some(Mark { year: d.date.year(), old: (w.up, w.down), new: (*p)?, base: (w.base_up, w.base_down), ret: d.ret?, from_open: d.from_open })
        })
        .collect()
}

fn hit(m: &Mark) -> (f64, f64) {
    (f64::from(u8::from(m.ret >= T)), f64::from(u8::from(m.ret <= -T)))
}

/// 每天的 d：漲、跌兩件事（對手的 Brier − 新的 Brier）÷ 對手這段期間的平均 Brier，再平均
fn gains(v: &[Mark]) -> Vec<f64> {
    let b = |p: f64, y: f64| (p - y).powi(2);
    let n = v.len() as f64;
    let (a, c) = (v.iter().map(|m| b(m.old.0, hit(m).0)).sum::<f64>() / n, v.iter().map(|m| b(m.old.1, hit(m).1)).sum::<f64>() / n);
    v.iter()
        .map(|m| {
            let (u, d) = hit(m);
            0.5 * ((b(m.old.0, u) - b(m.new.0, u)) / a + (b(m.old.1, d) - b(m.new.1, d)) / c)
        })
        .collect()
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 燈號的 e
fn edge(p: (f64, f64), base: (f64, f64)) -> f64 {
    next5::market_edge(p.0, p.1, base.0, base.1)
}

/// 真的漲跌超過 2% 的日子裡，e 分得出漲還是跌的能力
fn auc(v: &[Mark], of: impl Fn(&Mark) -> f64) -> f64 {
    let mut x: Vec<(f64, bool)> = v.iter().filter(|m| m.ret.abs() >= T).map(|m| (of(m), m.ret > 0.0)).collect();
    x.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut below, mut sum, mut i) = (0.0, 0.0, 0);
    while i < x.len() {
        let j = i + x[i..].iter().take_while(|y| y.0 == x[i].0).count();
        let (ups, downs) = (x[i..j].iter().filter(|y| y.1).count() as f64, x[i..j].iter().filter(|y| !y.1).count() as f64);
        sum += ups * (below + 0.5 * downs);
        below += downs;
        i = j;
    }
    let ups = x.iter().filter(|y| y.1).count() as f64;
    sum / (ups * below).max(1.0)
}

/// 每 5 天一段（不重疊，五種起點都算）：有顏色的段落裡，同一邊、相反、持平各占幾成；平均幾段有顏色
fn blocks(v: &[Mark], of: impl Fn(&Mark) -> f64) -> [f64; 4] {
    let mut c = [0.0; 3];
    for m in v {
        let e = of(m);
        if e.abs() >= 0.05 {
            let k = if m.ret.abs() < T { 2 } else if (m.ret > 0.0) == (e > 0.0) { 0 } else { 1 };
            c[k] += 1.0;
        }
    }
    let n: f64 = c.iter().sum();
    [c[0] / n, c[1] / n, c[2] / n, n / v.len() as f64]
}

/// 美股的漲跌和之後漲跌的相關（只描述）
fn corr(v: &[(f64, f64)]) -> f64 {
    let n = v.len() as f64;
    let (a, b) = (v.iter().map(|x| x.0).sum::<f64>() / n, v.iter().map(|x| x.1).sum::<f64>() / n);
    let s = |f: &dyn Fn(&(f64, f64)) -> f64| v.iter().map(f).sum::<f64>();
    s(&|x| (x.0 - a) * (x.1 - b)) / (s(&|x| (x.0 - a).powi(2)) * s(&|x| (x.1 - b).powi(2))).sqrt()
}

/// 一段期間的成績
struct Grade {
    v: Value,
    better: f64,
    sure: f64,
    sides: [f64; 2],
    bss: [f64; 2],
    auc_sure: f64,
}

fn grade(v: &[Mark]) -> Grade {
    let g = gains(v);
    let b = |f: &dyn Fn(&Mark) -> f64| mean(&v.iter().map(f).collect::<Vec<_>>());
    let brier = |k: usize, p: fn(&Mark) -> (f64, f64)| {
        b(&|m| {
            let (p, y) = (p(m), hit(m));
            if k == 0 { (p.0 - y.0).powi(2) } else { (p.1 - y.1).powi(2) }
        })
    };
    let sides = [0, 1].map(|k| 1.0 - brier(k, |m| m.new) / brier(k, |m| m.old));
    let bss = [0, 1].map(|k| 1.0 - brier(k, |m| m.new) / brier(k, |m| m.base));
    let bss_old = [0, 1].map(|k| 1.0 - brier(k, |m| m.old) / brier(k, |m| m.base));
    let (old, new) = (|m: &Mark| edge(m.old, m.base), |m: &Mark| edge(m.new, m.base));
    let mut rng = Rng(SEED);
    let (mut wins, mut clearer) = (0, 0);
    for _ in 0..2000 {
        let pick = rng.blocks(v.len(), 30);
        wins += usize::from(pick.iter().map(|&i| g[i]).sum::<f64>() > 0.0);
        let s: Vec<Mark> = pick.iter().map(|&i| v[i]).collect();
        clearer += usize::from(auc(&s, new) > auc(&s, old));
    }
    let (sure, auc_sure) = (wins as f64 / 2000.0, clearer as f64 / 2000.0);
    let (bo, bn) = (blocks(v, old), blocks(v, new));
    let years: BTreeMap<String, f64> = {
        let mut y: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
        v.iter().zip(&g).for_each(|(m, g)| y.entry(m.year).or_default().push(*g));
        y.into_iter().map(|(y, g)| (y.to_string(), mean(&g))).collect()
    };
    println!(
        "  {} 天：比對手準 {:+.2}%、把握 {:.1}%；漲 {:+.2}%、跌 {:+.2}%；比只看平常準：漲 {:+.3}（對手 {:+.3}）、跌 {:+.3}（{:+.3}）",
        v.len(), mean(&g) * 100.0, sure * 100.0, sides[0] * 100.0, sides[1] * 100.0, bss[0], bss_old[0], bss[1], bss_old[1]
    );
    println!("  真的漲跌超過 2% 的日子，分漲跌的能力：對手 {:.3} → {:.3}（把握 {:.1}%）", auc(v, old), auc(v, new), auc_sure * 100.0);
    for (name, b) in [("對手", bo), ("新的", bn)] {
        println!("  {name}有顏色的日子 {:.0}%：之後 5 天同一邊 {:.0}%、相反 {:.0}%、持平 {:.0}%", b[3] * 100.0, b[0] * 100.0, b[1] * 100.0, b[2] * 100.0);
    }
    println!("  每一年：{}", years.iter().map(|(y, g)| format!("{y} {:+.1}%", g * 100.0)).collect::<Vec<_>>().join("、"));
    let v = json!({"天數": v.len(), "比對手準": mean(&g), "把握": sure, "漲": sides[0], "跌": sides[1], "BSS": bss, "BSS 對手": bss_old,
        "分漲跌的 AUC": {"對手": auc(v, old), "新的": auc(v, new), "把握": auc_sure},
        "有顏色的日子（同一邊、相反、持平、占幾成）": {"對手": bo, "新的": bn}, "每一年": years});
    Grade { v, better: mean(&g), sure, sides, bss, auc_sure }
}

// ---------------------------------------------------------------- 三輪驗證

/// `rows` 這些日子合起來最準的；差不到 [`TIE`] 選前面（簡單）的
fn best(all: &[Vec<f64>], rows: &[usize]) -> usize {
    let m: Vec<f64> = all.iter().map(|g| rows.iter().map(|&i| g[i]).sum::<f64>() / rows.len() as f64).collect();
    let top = m.iter().copied().fold(f64::MIN, f64::max);
    m.iter().position(|v| *v >= top - TIE).expect("有")
}

fn rounds(days: &[Day], question: usize) -> Result<Value> {
    let list = recipes(question);
    let all: Vec<Vec<Mark>> = list.iter().map(|r| marks(days, &chances(days, r, DESIGN), DESIGN)).collect();
    let n = all[0].len();
    ensure!(all.iter().all(|v| v.len() == n), "每個配方的天數不一樣");
    let g: Vec<Vec<f64>> = all.iter().map(|v| gains(v)).collect();
    let year: Vec<i32> = all[0].iter().map(|m| m.year).collect();
    let on = |k: usize, rows: &[usize]| rows.iter().map(|&i| g[k][i]).sum::<f64>() / rows.len().max(1) as f64;
    let rows = |f: &dyn Fn(i32) -> bool| (0..n).filter(|&i| f(year[i])).collect::<Vec<usize>>();
    println!("{n} 天，{} 種配方（2009–2018 年合起來）：", list.len());
    for (k, r) in list.iter().enumerate() {
        println!("  {:+.2}%  {}", mean(&g[k]) * 100.0, r.name());
    }
    // 一：藏兩年
    let years: Vec<i32> = (DESIGN.0..=DESIGN.1).collect();
    let mut one = Vec::new();
    for a in 0..years.len() {
        for b in a + 1..years.len() {
            let hide = |y: i32| y == years[a] || y == years[b];
            let k = best(&g, &rows(&|y| !hide(y)));
            one.push(on(k, &rows(&hide)));
        }
    }
    let one_ok = one.iter().filter(|v| **v > 0.0).count();
    // 二：換日子
    let mut rng = Rng(SEED);
    let mut two = Vec::new();
    for _ in 0..200 {
        let pick = rng.blocks(n, 60);
        let mut seen = vec![false; n];
        pick.iter().for_each(|&i| seen[i] = true);
        let k = best(&g, &pick);
        two.push(on(k, &(0..n).filter(|&i| !seen[i]).collect::<Vec<_>>()));
    }
    let two_ok = two.iter().filter(|v| **v > 0.0).count();
    // 三：照時間往前
    let three: Vec<(i32, f64, String)> = (2012..=DESIGN.1)
        .map(|y| {
            let k = best(&g, &rows(&|v| v < y));
            (y, on(k, &rows(&|v| v == y)), list[k].name())
        })
        .collect();
    let three_ok = three.iter().filter(|v| v.1 > 0.0).count();
    let passed = one_ok >= 41 && two_ok >= 190 && three_ok >= 6;
    let k = best(&g, &(0..n).collect::<Vec<_>>());
    let range = |v: &[f64]| (v.iter().copied().fold(f64::MAX, f64::min) * 100.0, mean(v) * 100.0, v.iter().copied().fold(f64::MIN, f64::max) * 100.0);
    let (a, b) = (range(&one), range(&two));
    println!("第一輪（藏兩年）：{one_ok}/45 種比對手準（要 41）；最低 {:+.2}%、平均 {:+.2}%、最高 {:+.2}%", a.0, a.1, a.2);
    println!("第二輪（換日子）：{two_ok}/200 次比對手準（要 190）；最低 {:+.2}%、平均 {:+.2}%、最高 {:+.2}%", b.0, b.1, b.2);
    println!("第三輪（照時間往前）：{three_ok}/7 年比對手準（要 6）");
    three.iter().for_each(|(y, v, name)| println!("  {y}：{:+.2}%  {name}", v * 100.0));
    println!("{}：{}", if passed { "三輪都過，最後的配方" } else { "沒有過；最好的是" }, list[k].name());
    println!("合起來的成績（參考，拿來挑配方的年份，會偏好）：");
    let g10 = grade(&all[k]);
    Ok(json!({"天數": n, "配方": list.iter().zip(&g).map(|(r, g)| json!({"名稱": r.name(), "比對手準": mean(g)})).collect::<Vec<_>>(),
        "第一輪": one_ok, "第二輪": two_ok, "第三輪": three_ok, "每一年": three.iter().map(|x| json!([x.0, x.1, x.2])).collect::<Vec<_>>(),
        "通過": passed, "選的": k, "名稱": list[k].name(), "成績": g10.v}))
}

/// 幾個配方的機會直接平均
fn blend(days: &[Day], list: &[Recipe], years: (i32, i32)) -> Vec<Option<(f64, f64)>> {
    let all: Vec<Vec<Option<(f64, f64)>>> = list.iter().map(|r| chances(days, r, years)).collect();
    let k = all.len() as f64;
    (0..days.len())
        .map(|i| all.iter().map(|p| p[i]).sum_pairs().map(|(a, b)| (a / k, b / k)))
        .collect()
}

trait SumPairs {
    fn sum_pairs(self) -> Option<(f64, f64)>;
}

impl<I: Iterator<Item = Option<(f64, f64)>>> SumPairs for I {
    fn sum_pairs(self) -> Option<(f64, f64)> {
        self.into_iter().try_fold((0.0, 0.0), |s, p| p.map(|p| (s.0 + p.0, s.1 + p.1)))
    }
}

/// 設計用（只看 2009–2018 年）：美股的漲跌，多少在開盤那一下就反映了、開盤以後還有沒有用
fn after_open(days: &[Day]) {
    let days = &days[..days.partition_point(|d| d.date.year() <= DESIGN.1)];
    for (from, to) in [(2009, 2012), (2013, 2018), (2009, 2018)] {
        let d: Vec<&Day> = days.iter().filter(|d| (from..=to).contains(&d.date.year()) && d.gap.is_some() && d.ret.is_some()).collect();
        println!("{from}–{to}（{} 天）", d.len());
        for j in 0..3 {
            let c = |f: &dyn Fn(&Day) -> f64| corr(&d.iter().map(|d| (d.us[j], f(d))).collect::<Vec<_>>());
            println!("  {:<8} 和開盤缺口 {:+.3}、和 5 天（收盤起算）{:+.3}、和 5 天（開盤起算）{:+.3}", US_NAME[j], c(&|d| d.gap.expect("有")), c(&|d| d.ret.expect("有")), c(&|d| d.from_open.expect("有")));
        }
    }
    let three = [How::Push(0.5), How::Push(0.0), How::Apart];
    let list: Vec<Recipe> = [0, 1, 2].iter().flat_map(|j| three.map(|how| Recipe { us: vec![*j], how })).collect();
    let v = marks(days, &blend(days, &list, DESIGN), DESIGN);
    let opened: Vec<Mark> = v.iter().filter_map(|m| Some(Mark { ret: m.from_open?, ..*m })).collect();
    for (name, v) in [("收盤起算", &v), ("開盤起算", &opened)] {
        let mut rng = Rng(SEED);
        let sure = (0..500).filter(|_| {
            let s: Vec<Mark> = rng.blocks(v.len(), 30).iter().map(|&i| v[i]).collect();
            auc(&s, |m| edge(m.new, m.base)) > auc(&s, |m| edge(m.old, m.base))
        }).count();
        println!("{name}，分漲跌的能力：晚上 {:.3} → 早上 {:.3}（把握 {:.0}%）", auc(v, |m| edge(m.old, m.base)), auc(v, |m| edge(m.new, m.base)), sure as f64 / 5.0);
    }
}

/// 現在的模型在各段年份的樣子（模型沒有改，是頁面和 AI 對話要寫的數字，不是在挑做法）：
/// 說比平常容易大動、比平常平靜的日子，後來真的大動的比例；真的大動的日子，照燈號的那一邊走的比例和不看燈號的比例
fn now(days: &[Day]) -> Value {
    let whole = marks(days, &days.iter().map(|d| d.night.map(|w| (w.up, w.down))).collect::<Vec<_>>(), (DESIGN.0, LAST.1));
    let mut out = Vec::new();
    for (from, to) in [DESIGN, FIRST, LAST] {
        let v: Vec<&Mark> = whole.iter().filter(|m| (from..=to).contains(&m.year)).collect();
        let n = v.len() as f64;
        let lean = |m: &Mark| m.old.0 + m.old.1 - m.base.0 - m.base.1;
        let level = |m: &Mark| next5::light_level(edge(m.old, m.base));
        let big = |m: &Mark| m.ret.abs() >= T;
        // （占幾成的日子, 後來符合的比例）
        let share = |of: &dyn Fn(&Mark) -> bool, yes: &dyn Fn(&Mark) -> bool| {
            let d: Vec<&&Mark> = v.iter().filter(|m| of(m)).collect();
            (d.len() as f64 / n, d.iter().filter(|m| yes(m)).count() as f64 / d.len().max(1) as f64)
        };
        let (a, b, all) = (share(&|m| lean(m) >= 0.05, &big), share(&|m| lean(m) <= -0.05, &big), share(&|_| true, &big));
        let up = |m: &Mark| m.ret > 0.0;
        let (red, green, any) = (share(&|m| big(m) && level(m) < 3, &up), share(&|m| big(m) && level(m) > 3, &|m| !up(m)), share(&big, &up));
        println!("{from}–{to}（{n:.0} 天，大動的 {:.1}%）", all.1 * 100.0);
        println!("  說比平常容易大動：{:.1}% 的日子 → {:.1}% 真的大動；說比平常平靜：{:.1}% → {:.1}%", a.0 * 100.0, a.1 * 100.0, b.0 * 100.0, b.1 * 100.0);
        println!(
            "  真的大動的日子：不看燈號 {:.1}% 是漲；紅色系的 {:.1}% 是漲（{:.0} 天）；綠色系的 {:.1}% 是跌（不看燈號 {:.1}%；{:.0} 天）",
            any.1 * 100.0, red.1 * 100.0, red.0 * n, green.1 * 100.0, (1.0 - any.1) * 100.0, green.0 * n
        );
        out.push(json!({"從": from, "到": to, "天數": n, "全部大動": all.1, "說容易大動": a, "說平靜": b, "大動裡漲的": any.1, "紅色系大動裡漲的": red, "綠色系大動裡跌的": green}));
    }
    json!(out)
}

/// 設計用（只看 2009–2018 年）：會不會大動、往哪邊，各看得出多少；方向說得多滿、實際多少。
fn size_or_side(days: &[Day]) {
    let days = &days[..days.partition_point(|d| d.date.year() <= DESIGN.1)];
    let v = marks(days, &chances(days, &Recipe { us: vec![], how: How::Push(0.5) }, DESIGN), DESIGN);
    // 會不會大動的 AUC：把「有沒有超過 2%」當成要分的兩邊
    let mut x: Vec<(f64, bool)> = v.iter().map(|m| (m.old.0 + m.old.1, m.ret.abs() >= T)).collect();
    x.sort_by(|a, b| a.0.total_cmp(&b.0));
    let (mut below, mut sum) = (0.0, 0.0);
    for (_, big) in &x {
        if *big { sum += below } else { below += 1.0 }
    }
    let ups = x.iter().filter(|x| x.1).count() as f64;
    println!("會不會大動，看得出來的能力 {:.3}；往哪邊 {:.3}（0.5 是丟銅板）", sum / (ups * below), auc(&v, |m| edge(m.old, m.base)));
    let k = x.len() / 5;
    for i in 0..5 {
        let part = &x[i * k..if i == 4 { x.len() } else { (i + 1) * k }];
        println!("  說會大動的機會 {:.0}%（第 {} 組）→ 實際 {:.0}%", part.iter().map(|p| p.0).sum::<f64>() / part.len() as f64 * 100.0, i + 1, part.iter().filter(|p| p.1).count() as f64 / part.len() as f64 * 100.0);
    }
    for (name, of) in [("現在", (|m: &Mark| (m.old, m.base)) as fn(&Mark) -> ((f64, f64), (f64, f64))), ("方向留一半", |m| (m.new, m.base))] {
        println!("{name}：");
        for (l, light) in next5::LIGHTS.iter().enumerate() {
            let d: Vec<&Mark> = v.iter().filter(|m| { let (p, b) = of(m); next5::light_level(edge(p, b)) == l }).collect();
            if d.is_empty() {
                continue;
            }
            let n = d.len() as f64;
            let avg = |f: &dyn Fn(&Mark) -> f64| d.iter().map(|m| f(m)).sum::<f64>() / n * 100.0;
            println!(
                "  {light}：{:.0}% 的日子；說漲 {:.0}%、跌 {:.0}% → 實際漲 {:.0}%、跌 {:.0}%",
                n / v.len() as f64 * 100.0, avg(&|m| of(m).0.0), avg(&|m| of(m).0.1), avg(&|m| hit(m).0), avg(&|m| hit(m).1)
            );
        }
    }
}

/// 設計用（只看 2009–2018 年，不算考試）：每個配方、每一年比對手準多少
fn look(days: &[Day]) {
    let days: &[Day] = &days[..days.partition_point(|d| d.date.year() <= DESIGN.1)];
    let one = |us: &[usize], how: How| Recipe { us: us.to_vec(), how };
    let sets: [&[usize]; 6] = [&[0], &[1], &[2], &[0, 1], &[0, 2], &[0, 1, 2]];
    let mut list: Vec<(String, Vec<Recipe>)> = [0.75, 0.5, 0.25, 0.0].map(|s| (format!("晚上：方向留 {:.0}%", s * 100.0), vec![one(&[], How::Push(s))])).to_vec();
    list.push(("晚上：0% 和 50% 平均".into(), vec![one(&[], How::Push(0.0)), one(&[], How::Push(0.5))]));
    for s in &sets[..4] {
        for how in [How::Push(0.5), How::Push(0.0), How::Apart] {
            let r = one(s, how);
            list.push((r.name(), vec![r]));
        }
    }
    let mix = |sets: &[&[usize]], hows: &[How]| sets.iter().flat_map(|s| hows.iter().map(|h| one(s, *h))).collect::<Vec<_>>();
    let three = [How::Push(0.5), How::Push(0.0), How::Apart];
    list.push(("平均：費半 × 三種做法".into(), mix(&sets[1..2], &three)));
    list.push(("平均：標普、費半、台積電 × 三種做法".into(), mix(&sets[..3], &three)));
    list.push(("平均：六組 × 三種做法".into(), mix(&sets, &three)));
    list.push(("平均：六組 × 五種做法".into(), mix(&sets, &[How::Push(1.0), How::Push(0.5), How::Push(0.0), How::Again, How::Apart])));
    println!("{:<30}{}   平均   好的年  藏兩年  最差的兩年  誤差  AUC", "", (DESIGN.0..=DESIGN.1).map(|y| format!("{y:>7}")).collect::<String>());
    for (name, r) in list {
        let v = marks(days, &blend(days, &r, DESIGN), DESIGN);
        let g = gains(&v);
        let mut y: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
        v.iter().zip(&g).for_each(|(m, g)| y.entry(m.year).or_default().push(*g));
        let y: Vec<&Vec<f64>> = y.values().collect();
        let mut pairs = Vec::new();
        for a in 0..y.len() {
            for b in a + 1..y.len() {
                pairs.push((y[a].iter().sum::<f64>() + y[b].iter().sum::<f64>()) / (y[a].len() + y[b].len()) as f64);
            }
        }
        let mut rng = Rng(SEED);
        let boot: Vec<f64> = (0..500).map(|_| mean(&rng.blocks(g.len(), 60).iter().map(|&i| g[i]).collect::<Vec<_>>())).collect();
        let sd = (boot.iter().map(|b| (b - mean(&boot)).powi(2)).sum::<f64>() / 499.0).sqrt();
        println!(
            "{name}\n{:<30}{}  {:+.2}%  {}/10  {}/45  {:+.2}%  ±{:.2}  {:.3}", "",
            y.iter().map(|g| format!("{:>+7.1}", mean(g) * 100.0)).collect::<String>(), mean(&g) * 100.0,
            y.iter().filter(|g| mean(g) > 0.0).count(), pairs.iter().filter(|p| **p > 0.0).count(),
            pairs.iter().copied().fold(f64::MAX, f64::min) * 100.0, sd * 100.0, auc(&v, |m| edge(m.new, m.base))
        );
    }
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step = args.first().cloned().unwrap_or_default();
    let question: usize = args.iter().position(|a| a == "--question").and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(0);
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let days = load(&store)?;
    if step == "check" {
        let us = store.series(US[0], None, None)?;
        println!("{} 個交易日（{}～{}），有晚上的機會的 {} 天", days.len(), days[0].date, days[days.len() - 1].date, days.iter().filter(|d| d.night.is_some()).count());
        for d in days.windows(2).filter(|w| w[0].date >= NaiveDate::from_ymd_opt(2018, 2, 5).expect("日期")).take(9) {
            let (a, b) = (before(&us, d[0].date), before(&us, d[1].date));
            println!("  台股 {}：晚上用美股 {}、下一個交易日 {} 早上看得到 {}，標普 {:+.2}%", d[0].date, a.map_or("—".into(), |x| x.0.to_string()), d[1].date, b.map_or("—".into(), |x| x.0.to_string()), d[0].us[0] * 100.0);
        }
        let same = days.iter().filter(|d| d.us[0] == 0.0).count();
        println!("  美股沒有新收盤的（放假）{same} 天");
        return Ok(());
    }
    if step == "now" {
        let mut out: Value = serde_json::from_slice(&std::fs::read(OUT)?)?;
        out["現在的模型，會不會大動和往哪邊"] = now(&days);
        std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
        return Ok(());
    }
    if step == "size" {
        size_or_side(&days);
        return Ok(());
    }
    if step == "open" {
        after_open(&days);
        return Ok(());
    }
    if step == "look" {
        look(&days);
        return Ok(());
    }
    ensure!((1..=3).contains(&question), "要加 --question 1、2 或 3");
    let q = ["問題一", "問題二", "第二次登記：方向固定留一半"][question - 1].to_string();
    let mut out: Value = std::fs::read(OUT).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"rule": RULE}));
    let (key, before_key, years) = match step.as_str() {
        "rounds" => ("三輪驗證", None, DESIGN),
        "first" => ("2019–2022", Some("三輪驗證"), FIRST),
        "last" => ("2023 年起", Some("2019–2022"), LAST),
        _ => bail!("用法：market_morning check|rounds|first|last --question 1|2|3"),
    };
    ensure!(out[&q][key].is_null(), "{q}的{key}已經跑過，只跑一次");
    if let Some(b) = before_key {
        ensure!(out[&q][b]["通過"] == json!(true), "{b}沒有通過，不往下跑");
    }
    ensure!(!(step == "last" && question != 2), "晚上的做法照規則不考 2023 年起");
    println!("== {q}，{key}");
    let v = if step == "rounds" {
        rounds(&days, question)?
    } else {
        let r = recipes(question).swap_remove(out[&q]["三輪驗證"]["選的"].as_u64().context("沒有選好的配方")? as usize);
        println!("  配方：{}", r.name());
        let m = marks(&days, &chances(&days, &r, years), years);
        let g = grade(&m);
        let mut ok = g.better > 0.0 && g.sure >= 0.95 && g.sides.iter().all(|s| *s >= 0.0);
        if step == "first" && question == 2 {
            ok &= g.auc_sure >= 0.9;
        }
        if step == "last" {
            ok &= g.bss.iter().all(|b| *b > 0.0);
        }
        // 只描述：開盤以後還有沒有用
        let in_years = |d: &&Day| (years.0..=years.1).contains(&d.date.year());
        let c: Vec<Value> = (0..3)
            .map(|j| {
                let whole = corr(&days.iter().filter(in_years).filter_map(|d| Some((d.us[j], d.ret?))).collect::<Vec<_>>());
                let open = corr(&days.iter().filter(in_years).filter_map(|d| Some((d.us[j], d.from_open?))).collect::<Vec<_>>());
                println!("  （只描述）{} 和之後 5 天的相關：從收盤起算 {whole:+.3}、從下一個交易日開盤起算 {open:+.3}", US_NAME[j]);
                json!({"線索": US_NAME[j], "從收盤": whole, "從開盤": open})
            })
            .collect();
        println!("  {}", if ok { "通過" } else { "沒有通過" });
        json!({"成績": g.v, "相關（只描述）": c, "通過": ok})
    };
    out[&q][key] = v;
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bell_and_tails_are_inverse() {
        for (up, down) in [(0.22, 0.16), (0.58, 0.23), (0.05, 0.4)] {
            let (m, sd) = bell(up, down);
            let (a, b) = tails(m, sd, 1.0);
            assert!((a - up).abs() < 1e-9 && (b - down).abs() < 1e-9, "{up} {down} → {a} {b}");
        }
        assert!((cdf(1.96) - 0.975_002_104_851_78).abs() < 1e-12 && (cdf(-1.0) - 0.158_655_253_931_457).abs() < 1e-12);
    }

    /// 美股只能用台股下一個交易日「以前」的收盤；晚上用的是當天以前的
    #[test]
    fn the_us_close_is_the_last_one_before_the_open() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        let us = [(d("2026-12-17"), 1.0), (d("2026-12-18"), 2.0), (d("2026-12-21"), 3.0)];
        // 週五晚上用週四的；週一早上看得到週五的；週二早上看得到週一的
        assert_eq!(before(&us, d("2026-12-18")).unwrap().1, 1.0);
        assert_eq!(before(&us, d("2026-12-21")).unwrap().1, 2.0);
        assert_eq!(before(&us, d("2026-12-22")).unwrap().1, 3.0);
        assert!(before(&us, d("2026-12-17")).is_none());
    }

    /// 真的有推的力量時學得回來
    #[test]
    fn push_learns_the_size_of_the_push() {
        let mut rng = Rng(1);
        let mut normal = || quantile((rng.below(999_999) as f64 + 0.5) / 1e6);
        let s = Shape { m: 0.1, usual: 0.05, sd: 0.03 };
        let rows: Vec<(Shape, Vec<f64>, f64)> = (0..20_000)
            .map(|_| {
                let x = 0.01 * normal();
                (s, vec![x], s.sd * (0.05 + 0.5 * 0.05) + 0.8 * x + 0.9 * s.sd * normal())
            })
            .collect();
        let p = push_fit(&rows, 0.5);
        assert!((p[0] - 0.8).abs() < 0.08 && (p[1].exp() - 0.9).abs() < 0.03, "{p:?}");
    }

    #[test]
    fn auc_counts_only_big_moves() {
        let m = |e: f64, ret: f64| Mark { year: 2010, old: (e, 0.0), new: (0.0, 0.0), base: (0.0, 0.0), ret, from_open: None };
        let v = [m(0.1, 0.03), m(0.2, -0.03), m(0.3, 0.05), m(0.9, 0.01), m(0.2, 0.02)];
        assert!((auc(&v, |m| edge(m.old, m.base)) - 0.5).abs() < 1e-12);
    }
}

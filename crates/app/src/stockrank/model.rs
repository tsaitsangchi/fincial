//! 核心 AI：配方、每年重新訓練、當天的分數、自我進化（docs/preregistration/stock_rank_ai_core.md）。

use std::ops::Range;

use anyhow::{Context, Result};
use chrono::Datelike;
use fincial_nn::batch::{Config, Net, Table};
use fincial_nn::{Act, Rng};
use serde::{Deserialize, Serialize};

use super::data::{by_day, group_of, par, rank_labels, Dataset, Fold, GROUPS, WIDTH};

pub const HIDDEN: [&[usize]; 5] = [&[], &[16], &[32], &[64], &[32, 16]];
pub const LR: [f64; 3] = [0.0003, 0.001, 0.003];
pub const EPOCHS: [usize; 4] = [3, 6, 12, 25];
pub const WD: [f64; 4] = [0.0, 0.0001, 0.001, 0.01];
pub const COLD: [f64; 3] = [0.0, 0.5, 1.0];
/// 每批幾個例子、最後的學習率是開頭的幾倍
pub const BATCH: usize = 512;
pub const LR_END: f64 = 0.1;
/// 亂數種子（起點、變異、訓練都從這裡來）
pub const SEED: u64 = 20_261_222;
/// 自我進化：看哪幾年、幾輪、每輪幾個新配方、每個配方幾個亂數
pub const EVOLVE_YEARS: Range<i32> = 2010..2016;
pub const ROUNDS: usize = 8;
pub const MUTANTS: usize = 6;
pub const EVOLVE_SEEDS: u64 = 2;
/// 最後用幾個配方、每個幾個亂數
pub const BEST: usize = 3;
pub const FINAL_SEEDS: u64 = 5;
/// 一天至少幾檔才算排名相關
pub const MIN_DAY: usize = 50;

/// 一個配方（數字的欄是在上面各表裡的第幾個）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recipe {
    pub hidden: usize,
    pub tanh: bool,
    pub lr: usize,
    pub epochs: usize,
    pub wd: usize,
    /// 答案用「漲跌的名次」（true）或「漲跌 ÷ m 的名次」（false）
    pub label_r: bool,
    pub cold: usize,
    pub groups: [bool; 6],
}

impl Recipe {
    /// 起點
    pub fn start() -> Self {
        Self { hidden: 2, tanh: false, lr: 1, epochs: 1, wd: 2, label_r: false, cold: 2, groups: [true; 6] }
    }

    /// 給網路的欄
    pub fn cols(&self) -> Vec<usize> {
        (0..WIDTH).filter(|&c| self.groups[group_of(c)]).collect()
    }

    /// 隱藏層各有幾個神經元
    pub fn layers(&self) -> Result<&'static [usize]> {
        HIDDEN.get(self.hidden).copied().context("配方的隱藏層不對")
    }

    /// 前五組線索至少一組（大盤狀態同一天每檔都一樣，自己分不出好壞）
    pub fn valid(&self) -> bool {
        self.groups[..5].contains(&true)
    }

    /// 改 1 個或 2 個地方（各一半機會）；不會變回原樣
    pub fn mutate(&self, rng: &mut Rng) -> Self {
        loop {
            let mut genes: Vec<usize> = (0..13).collect();
            rng.shuffle(&mut genes);
            let n = 1 + usize::from(rng.uniform() < 0.5);
            let mut out = *self;
            let mut other = |now: usize, len: usize| (now + 1 + ((rng.uniform() * (len - 1) as f64) as usize).min(len - 2)) % len;
            for g in &genes[..n] {
                match g {
                    0 => out.hidden = other(out.hidden, HIDDEN.len()),
                    1 => out.tanh = !out.tanh,
                    2 => out.lr = other(out.lr, LR.len()),
                    3 => out.epochs = other(out.epochs, EPOCHS.len()),
                    4 => out.wd = other(out.wd, WD.len()),
                    5 => out.label_r = !out.label_r,
                    6 => out.cold = other(out.cold, COLD.len()),
                    g => out.groups[g - 7] = !out.groups[g - 7],
                }
            }
            if out.valid() {
                return out;
            }
        }
    }

    pub fn describe(&self) -> String {
        let hidden = match HIDDEN[self.hidden] {
            [] => "沒有隱藏層".to_string(),
            h => format!("隱藏層 {}", h.iter().map(ToString::to_string).collect::<Vec<_>>().join("＋")),
        };
        let off: Vec<&str> = GROUPS.iter().zip(self.groups).filter(|x| !x.1).map(|x| *x.0).collect();
        format!(
            "{hidden}、{}、學習率 {}、{} 輪、權重衰減 {}、答案 {}、冷門 {}、{}",
            if self.tanh { "tanh" } else { "relu" },
            LR[self.lr],
            EPOCHS[self.epochs],
            WD[self.wd],
            if self.label_r { "r" } else { "z" },
            COLD[self.cold],
            if off.is_empty() { "線索全用".to_string() } else { format!("不用{}", off.join("、")) }
        )
    }
}

/// 要預測的列：某一年、當時在候選池裡的股票，一天一段
pub struct Ask {
    pub year: i32,
    pub rows: Vec<u32>,
    pub days: Vec<Range<usize>>,
}

impl Ask {
    pub fn new(data: &Dataset, year: i32) -> Self {
        let (mut rows, mut days) = (Vec::new(), Vec::new());
        for d in by_day(&data.rows) {
            if data.days[data.rows[d.start].day as usize].year() != year {
                continue;
            }
            let from = rows.len();
            rows.extend(d.filter(|&i| data.rows[i].hot()).map(|i| i as u32));
            if rows.len() > from {
                days.push(from..rows.len());
            }
        }
        Self { year, rows, days }
    }
}

/// 訓練一個網路（`k`：第幾個亂數），回傳 `ask` 每一列的分數（當天標準化以後）
pub fn fit(data: &Dataset, fold: &Fold, ask: &Ask, recipe: &Recipe, k: u64) -> Vec<f64> {
    fit_with(data, fold, ask, recipe, HIDDEN[recipe.hidden], WD[recipe.wd], k)
}

/// [`fit`]，隱藏層和權重衰減可以是表以外的
pub fn fit_with(data: &Dataset, fold: &Fold, ask: &Ask, recipe: &Recipe, hidden: &[usize], wd: f64, k: u64) -> Vec<f64> {
    score(&learn(data, fold, recipe, hidden, wd, k), recipe, data, ask)
}

/// `ask` 每一列的分數（當天標準化以後）
pub fn score(net: &Net, recipe: &Recipe, data: &Dataset, ask: &Ask) -> Vec<f64> {
    let cols = recipe.cols();
    let mut out: Vec<f64> = net.predict(Table { x: &data.x, width: WIDTH, cols: &cols }, &ask.rows).into_iter().map(f64::from).collect();
    standardize(&mut out, &ask.days);
    out
}

/// 用 `fold` 的例子訓練一個網路（`k`：第幾個亂數）
pub fn learn(data: &Dataset, fold: &Fold, recipe: &Recipe, hidden: &[usize], wd: f64, k: u64) -> Net {
    let cold = COLD[recipe.cold] as f32;
    let rows: Vec<u32> = fold.rows.iter().copied().filter(|&i| cold > 0.0 || data.rows[i as usize].hot()).collect();
    let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { cold }).collect();
    let y = if recipe.label_r { &fold.r } else { &fold.z };
    let cols = recipe.cols();
    let t = Table { x: &data.x, width: WIDTH, cols: &cols };
    let seed = (SEED * 100 + k) * 10_000 + fold.year as u64;
    let mut net = Net::new(cols.len(), hidden, if recipe.tanh { Act::Tanh } else { Act::Relu }, seed);
    net.train(t, &rows, y, &w, Config { batch: BATCH, epochs: EPOCHS[recipe.epochs], lr: LR[recipe.lr], lr_end: LR_END, wd, seed: seed + 1, mask: 0.0 });
    net
}

/// 一天一段，換成平均 0、標準差 1（全部一樣的那天是 0）
pub fn standardize(v: &mut [f64], days: &[Range<usize>]) {
    for d in days {
        let v = &mut v[d.clone()];
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n).sqrt();
        for x in v {
            *x = if sd > 1e-9 { (*x - mean) / sd } else { 0.0 };
        }
    }
}

/// 幾個網路的分數平均
pub fn average(parts: &[&Vec<f64>]) -> Vec<f64> {
    (0..parts[0].len()).map(|i| parts.iter().map(|p| p[i]).sum::<f64>() / parts.len() as f64).collect()
}

/// 兩串數字的排名相關（一樣大的取平均名次）；沒有變化的是 0
pub fn rank_corr(a: &[f64], b: &[f64]) -> f64 {
    let (a, b) = (rank_labels(a), rank_labels(b));
    let dot = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| f64::from(*p) * f64::from(*q)).sum::<f64>();
    let den = (dot(&a, &a) * dot(&b, &b)).sqrt();
    if den > 0.0 { dot(&a, &b) / den } else { 0.0 }
}

/// 每一天「分數和（漲跌 ÷ m）的排名相關」：（第幾個日子, 相關）
pub fn daily_corr(data: &Dataset, ask: &Ask, score: &[f64]) -> Vec<(u32, f64)> {
    ask.days
        .iter()
        .filter_map(|d| {
            let who: Vec<usize> = d.clone().filter(|&i| data.rows[ask.rows[i] as usize].rel.is_finite()).collect();
            if who.len() < MIN_DAY {
                return None;
            }
            let s: Vec<f64> = who.iter().map(|&i| score[i]).collect();
            let y: Vec<f64> = who.iter().map(|&i| f64::from(data.rows[ask.rows[i] as usize].rel)).collect();
            Some((data.rows[ask.rows[d.start] as usize].day, rank_corr(&s, &y)))
        })
        .collect()
}

/// 分數減掉 `lambda` ×（和 m 的名次有關的部分）：每天用一條直線算
pub fn neutralize(data: &Dataset, ask: &Ask, score: &mut [f64], lambda: f64) {
    for d in &ask.days {
        let m: Vec<f64> = ask.rows[d.clone()].iter().map(|&i| f64::from(data.rows[i as usize].m)).collect();
        flatten(&mut score[d.clone()], &m, lambda);
    }
}

/// 一天的：分數 `s` 減掉 `lambda` ×（和平常幅度 `m` 的名次有關的部分）
pub fn flatten(s: &mut [f64], m: &[f64], lambda: f64) {
    let t: Vec<f64> = rank_labels(m).into_iter().map(f64::from).collect();
    let mean = s.iter().sum::<f64>() / s.len() as f64;
    let var: f64 = t.iter().map(|x| x * x).sum();
    if var > 0.0 {
        let slope = t.iter().zip(s.iter()).map(|(x, y)| x * (y - mean)).sum::<f64>() / var;
        for (x, y) in t.iter().zip(s) {
            *y -= lambda * slope * x;
        }
    }
}

/// 幾個年份的訓練資料和要預測的列
pub struct Years {
    pub folds: Vec<Fold>,
    pub asks: Vec<Ask>,
}

impl Years {
    pub fn new(data: &Dataset, years: Range<i32>) -> Self {
        Self { folds: years.clone().map(|y| Fold::new(data, y)).collect(), asks: years.map(|y| Ask::new(data, y)).collect() }
    }

    /// 每個配方每年用 `seeds` 個亂數訓練：`[配方][年][亂數]` 的分數
    pub fn scores(&self, data: &Dataset, recipes: &[Recipe], seeds: u64, threads: usize) -> Result<Vec<Vec<Vec<Vec<f64>>>>> {
        // 例子多的年份先做，最後才不會只剩一個執行緒在忙
        let mut jobs: Vec<(usize, usize, u64)> =
            (0..recipes.len()).flat_map(|r| (0..self.folds.len()).flat_map(move |y| (0..seeds).map(move |k| (r, y, k)))).collect();
        let cost = |j: &(usize, usize, u64)| self.folds[j.1].rows.len() * EPOCHS[recipes[j.0].epochs] * (1 + HIDDEN[recipes[j.0].hidden].iter().sum::<usize>());
        jobs.sort_by_key(|j| std::cmp::Reverse(cost(j)));
        let done = par(threads, &jobs, || Ok(()), |(), (r, y, k)| Ok(fit(data, &self.folds[*y], &self.asks[*y], &recipes[*r], *k)))?;
        let mut out = vec![vec![vec![Vec::new(); seeds as usize]; self.folds.len()]; recipes.len()];
        for ((r, y, k), v) in jobs.into_iter().zip(done) {
            out[r][y][k as usize] = v;
        }
        Ok(out)
    }

    /// 每個配方的成績：每一天排名相關的平均（各年的亂數先平均分數）
    pub fn grade(&self, data: &Dataset, recipes: &[Recipe], seeds: u64, threads: usize) -> Result<Vec<f64>> {
        let all = self.scores(data, recipes, seeds, threads)?;
        Ok(all
            .iter()
            .map(|years| {
                let v: Vec<f64> = years
                    .iter()
                    .zip(&self.asks)
                    .flat_map(|(s, ask)| daily_corr(data, ask, &average(&s.iter().collect::<Vec<_>>())))
                    .map(|x| x.1)
                    .collect();
                v.iter().sum::<f64>() / v.len().max(1) as f64
            })
            .collect())
    }
}

/// 試過的一個配方
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tried {
    pub round: usize,
    pub recipe: Recipe,
    pub score: f64,
}

/// 自我進化：從 [`Recipe::start`] 開始，每輪變出 [`MUTANTS`] 個新配方，比現任好才換。回傳全部試過的（第一個是起點）
pub fn evolve(rounds: usize, mut grade: impl FnMut(&[Recipe]) -> Result<Vec<f64>>, mut log: impl FnMut(&str)) -> Result<Vec<Tried>> {
    let start = Recipe::start();
    let mut tried = vec![Tried { round: 0, recipe: start, score: grade(&[start])?[0] }];
    log(&format!("起點 {:.4}：{}", tried[0].score, start.describe()));
    let (mut now, mut rng) = (0, Rng::new(SEED));
    for round in 1..=rounds {
        let mut next: Vec<Recipe> = Vec::new();
        while next.len() < MUTANTS {
            let r = tried[now].recipe.mutate(&mut rng);
            if !next.contains(&r) && tried.iter().all(|t| t.recipe != r) {
                next.push(r);
            }
        }
        let scores = grade(&next)?;
        let from = tried.len();
        tried.extend(next.into_iter().zip(scores).map(|(recipe, score)| Tried { round, recipe, score }));
        let best = (from..tried.len()).max_by(|&a, &b| tried[a].score.total_cmp(&tried[b].score)).expect("有新配方");
        let better = tried[best].score > tried[now].score;
        log(&format!("第 {round} 輪：最好的新配方 {:.4}（{}）{}", tried[best].score, tried[best].recipe.describe(), if better { "→ 換" } else { "，現任留著" }));
        if better {
            now = best;
        }
    }
    Ok(tried)
}

/// 成績最好的幾個
pub fn best(tried: &[Tried], n: usize) -> Vec<Recipe> {
    let mut t: Vec<&Tried> = tried.iter().collect();
    t.sort_by(|a, b| b.score.total_cmp(&a.score));
    t.into_iter().take(n).map(|t| t.recipe).collect()
}

#[cfg(test)]
mod tests {
    use super::super::data::tests::dataset_with;
    use super::*;

    #[test]
    fn mutants_change_one_or_two_things() {
        let mut rng = Rng::new(3);
        let a = Recipe::start();
        let mut seen = [0usize; 13];
        for _ in 0..2000 {
            let b = a.mutate(&mut rng);
            assert!(b.valid() && b.hidden < HIDDEN.len() && b.lr < LR.len() && b.epochs < EPOCHS.len() && b.wd < WD.len() && b.cold < COLD.len());
            let mut diff = vec![b.hidden != a.hidden, b.tanh != a.tanh, b.lr != a.lr, b.epochs != a.epochs, b.wd != a.wd, b.label_r != a.label_r, b.cold != a.cold];
            diff.extend((0..6).map(|g| b.groups[g] != a.groups[g]));
            let n = diff.iter().filter(|d| **d).count();
            assert!(n == 1 || n == 2, "{n}");
            for (s, d) in seen.iter_mut().zip(diff) {
                *s += usize::from(d);
            }
        }
        assert!(seen.iter().all(|n| (150..320).contains(n)), "每個地方都有機會變：{seen:?}");
        let one = Recipe { groups: [false, false, false, true, false, true], ..a };
        assert!((0..200).all(|_| one.mutate(&mut rng).valid()));
        assert_eq!(a.cols().len(), WIDTH);
        assert_eq!(Recipe { groups: [true, true, true, true, true, false], ..a }.cols().len(), WIDTH - 3);
    }

    #[test]
    fn standardize_correlation_and_neutralize() {
        let mut v = vec![1.0, 2.0, 3.0, 5.0, 5.0];
        standardize(&mut v, &[0..3, 3..5]);
        assert!((v[0] + 1.224744871).abs() < 1e-6 && v[1].abs() < 1e-12 && v[3] == 0.0);
        assert!((rank_corr(&[1.0, 2.0, 3.0], &[9.0, 10.0, 99.0]) - 1.0).abs() < 1e-6);
        assert!((rank_corr(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-6);
        assert_eq!(rank_corr(&[1.0, 1.0], &[3.0, 2.0]), 0.0);
        // 分數完全跟著 m：λ = 1 以後就沒有了；λ = 0.5 剩一半
        let data = dataset_with(1, 60, |_, i| (0.01 * (i + 1) as f32, 0.1));
        let ask = Ask::new(&data, 2015);
        assert_eq!((ask.rows.len(), ask.days.len()), (60, 1));
        let score: Vec<f64> = ask.rows.iter().map(|&i| f64::from(data.rows[i as usize].m) * 3.0 + 1.0).collect();
        let spread = |lambda: f64| {
            let mut s = score.clone();
            neutralize(&data, &ask, &mut s, lambda);
            s[59] - s[0]
        };
        let full = score[59] - score[0];
        assert!((spread(0.0) - full).abs() < 1e-9 && spread(1.0).abs() < 1e-4 && (spread(0.5) - full / 2.0).abs() < 1e-4);
    }

    /// 藏一個真的關係（第 3 欄高的後來漲比較多）：學得到；換年份、同樣的種子結果一樣；答案打亂就學不到
    #[test]
    fn learns_who_goes_up_more_within_a_day() {
        let mut rng = Rng::new(5);
        let make = |rng: &mut Rng| {
            let mut data = dataset_with(200, 100, |_, _| (0.1, 0.0));
            for i in 0..data.rows.len() {
                let v = rng.uniform() - 0.5;
                data.x[i * WIDTH + 3] = (v * 3.46) as f32;
                // 每天的共同漲跌很大，個別的關係比較小
                let common = f64::from(data.rows[i].day % 7) * 0.05 - 0.15;
                let ret = common + 0.05 * v + 0.03 * rng.normal();
                (data.rows[i].ret, data.rows[i].rel) = (ret as f32, (ret / 0.1) as f32);
            }
            data
        };
        let mut data = make(&mut rng);
        let years = Years::new(&data, 2016..2017);
        assert!(years.folds[0].rows.len() > 1000 && years.asks[0].rows.len() > 5000);
        let recipe = Recipe { epochs: 3, ..Recipe::start() };
        let s = years.grade(&data, &[recipe], 1, 2).unwrap()[0];
        assert!(s > 0.35, "{s}");
        assert_eq!(years.grade(&data, &[recipe], 1, 1).unwrap()[0], s);
        data.shuffle_answers(8);
        let years = Years::new(&data, 2016..2017);
        let s = years.grade(&data, &[recipe], 1, 2).unwrap()[0];
        assert!(s.abs() < 0.05, "打亂以後 {s}");
    }

    #[test]
    fn evolution_keeps_the_better_one() {
        // 假的成績：越多輪、學習率越小越好
        let score = |r: &Recipe| r.epochs as f64 - r.lr as f64 + if r.groups[0] { 0.5 } else { 0.0 };
        let mut calls = 0;
        let tried = evolve(
            8,
            |rs| {
                calls += 1;
                Ok(rs.iter().map(score).collect())
            },
            |_| {},
        )
        .unwrap();
        assert_eq!((calls, tried.len()), (9, 1 + 8 * MUTANTS));
        assert!((0..tried.len()).all(|i| tried[..i].iter().all(|t| t.recipe != tried[i].recipe)), "不重複試");
        let top = best(&tried, 3);
        assert!(score(&top[0]) >= score(&top[1]) && score(&top[1]) >= score(&top[2]) && score(&top[0]) > score(&Recipe::start()));
    }
}

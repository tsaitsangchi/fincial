//! 核心 AI 再進化（docs/preregistration/stock_range_300.md 的 B）：原本 13 個可以變的地方，再加四種新本事，只用 2010–2015 年自己試、自己挑。
//!
//! - 線索的變化：現在的百分位減掉 20 個交易日前的；
//! - 答案的形狀：平均分布、常態分布、只看前後各兩成；
//! - 答案看多久：20 天、加上 40 天、再加上 60 天的名次；
//! - 以前的例子算輕一點：不分、每 8 年減半、每 4 年減半。

use std::ops::Range;

use fincial_app::stockrank::data::{Dataset, Fold, IND, UNIT, WIDTH, by_day, group_of, rank_labels};
use fincial_app::stockrank::model::{BATCH, COLD, EPOCHS, HIDDEN, LR, LR_END, Recipe, SEED, WD};
use fincial_nn::batch::{Config, Net, Table};
use fincial_nn::{Act, Rng};
use serde::{Deserialize, Serialize};

/// 20 個交易日＝格子上的幾天（每 5 個交易日一天）
const BACK: u32 = 4;
/// 一組至少幾檔才排名次（和 [`Fold`] 一樣）
const MIN_GROUP: usize = 20;
/// 例子的份量每幾年減半（0 是不分新舊）
const HALF_LIFE: [f64; 3] = [0.0, 8.0, 4.0];
/// 自我進化的亂數種子、幾輪、每輪幾個新配方、每個配方幾個亂數
pub const EVOLVE_SEED: u64 = 20_261_223;
pub const ROUNDS: usize = 10;
pub const MUTANTS: usize = 6;
pub const EVOLVE_SEEDS: u64 = 2;

/// 看變化的線索：個股的、產業強弱（近鄰的不看：一年換一次圖庫，跨年時上線做不到一模一樣）
fn changing() -> std::ops::RangeInclusive<usize> {
    0..=IND
}

/// 一個配方：原本的，加上四種新本事
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Genes {
    pub base: Recipe,
    /// 要不要「線索的變化」
    pub change: bool,
    /// 答案的形狀：0 平均分布、1 常態分布、2 只看前後各兩成
    pub shape: u8,
    /// 答案看多久：0 只看 20 天、1 加上 40 天、2 再加上 60 天
    pub long: u8,
    /// 以前的例子算輕一點：[`HALF_LIFE`] 的第幾個
    pub recent: u8,
}

impl Genes {
    pub fn plain(base: Recipe) -> Self {
        Self { base, change: false, shape: 0, long: 0, recent: 0 }
    }

    /// 只換一種新本事的 7 個
    pub fn first_steps(self) -> Vec<Self> {
        vec![Self { change: !self.change, ..self }, Self { shape: 1, ..self }, Self { shape: 2, ..self }, Self { long: 1, ..self }, Self { long: 2, ..self }, Self { recent: 1, ..self }, Self { recent: 2, ..self }]
    }

    /// 改 1 個或 2 個地方（各一半機會）；不會變回原樣
    pub fn mutate(&self, rng: &mut Rng) -> Self {
        loop {
            let mut genes: Vec<usize> = (0..17).collect();
            rng.shuffle(&mut genes);
            let n = 1 + usize::from(rng.uniform() < 0.5);
            let mut out = *self;
            let mut other = |now: usize, len: usize| (now + 1 + ((rng.uniform() * (len - 1) as f64) as usize).min(len - 2)) % len;
            for g in &genes[..n] {
                let b = &mut out.base;
                match g {
                    0 => b.hidden = other(b.hidden, HIDDEN.len()),
                    1 => b.tanh = !b.tanh,
                    2 => b.lr = other(b.lr, LR.len()),
                    3 => b.epochs = other(b.epochs, EPOCHS.len()),
                    4 => b.wd = other(b.wd, WD.len()),
                    5 => b.label_r = !b.label_r,
                    6 => b.cold = other(b.cold, COLD.len()),
                    7..=12 => b.groups[g - 7] = !b.groups[g - 7],
                    13 => out.change = !out.change,
                    14 => out.shape = other(usize::from(out.shape), 3) as u8,
                    15 => out.long = other(usize::from(out.long), 3) as u8,
                    _ => out.recent = other(usize::from(out.recent), HALF_LIFE.len()) as u8,
                }
            }
            if out.base.valid() {
                return out;
            }
        }
    }

    pub fn describe(&self) -> String {
        format!(
            "{}；{}；答案{}、{}；{}",
            self.base.describe(),
            if self.change { "加上線索的變化" } else { "沒有線索的變化" },
            ["平均分布", "常態分布", "只看前後各兩成"][usize::from(self.shape)],
            ["看 20 天", "看 20、40 天", "看 20、40、60 天"][usize::from(self.long)],
            ["不分新舊", "每 8 年減半", "每 4 年減半"][usize::from(self.recent)]
        )
    }

    /// 給網路的欄（[`Clues`] 裡的）：某一組不用的話，它的變化也不用
    pub fn cols(&self) -> Vec<usize> {
        let extra = changing().enumerate().filter(|(_, c)| self.change && self.base.groups[group_of(*c)]).map(|(k, _)| WIDTH + k);
        self.base.cols().into_iter().chain(extra).collect()
    }
}

/// 線索加上它們的變化，和以後兩段 20 天是哪一列
pub struct Clues {
    pub x: Vec<f32>,
    pub width: usize,
    later: Later,
}

/// 每一天、每一檔是哪一列
struct Places(Vec<Vec<Option<u32>>>);

impl Places {
    fn new(data: &Dataset) -> Self {
        let mut at: Vec<Vec<Option<u32>>> = vec![Vec::new(); data.days.len()];
        for d in by_day(&data.rows) {
            let row = &mut at[data.rows[d.start].day as usize];
            row.resize(data.sids.len(), None);
            for i in d {
                row[data.rows[i].sid as usize] = Some(i as u32);
            }
        }
        Self(at)
    }

    fn find(&self, day: Option<u32>, sid: u32) -> Option<u32> {
        day.and_then(|d| self.0.get(d as usize)?.get(sid as usize).copied().flatten())
    }
}

/// 同一檔 20、40 個交易日後的那一列（答案看得更久時用）
pub struct Later([Vec<Option<u32>>; 2]);

impl Clues {
    pub fn new(data: &Dataset) -> Self {
        let width = WIDTH + changing().count();
        let at = Places::new(data);
        let mut x = vec![0.0f32; data.rows.len() * width];
        for (i, (r, out)) in data.rows.iter().zip(x.chunks_exact_mut(width)).enumerate() {
            let now = &data.x[i * WIDTH..][..WIDTH];
            out[..WIDTH].copy_from_slice(now);
            if let Some(p) = at.find(r.day.checked_sub(BACK), r.sid) {
                let before = &data.x[p as usize * WIDTH..][..WIDTH];
                out[WIDTH..].iter_mut().zip(changing()).for_each(|(o, c)| *o = now[c] - before[c]);
            }
        }
        Self { x, width, later: Later::at(data, &at) }
    }
}

impl Later {
    pub fn new(data: &Dataset) -> Self {
        Self::at(data, &Places::new(data))
    }

    fn at(data: &Dataset, at: &Places) -> Self {
        Self([1, 2].map(|k| data.rows.iter().map(|r| at.find(Some(r.day + k * BACK), r.sid)).collect()))
    }

    /// 訓練用的答案（和 `fold.rows` 對應的列才有意義）：照配方的看多久、形狀
    pub fn labels(&self, data: &Dataset, fold: &Fold, cut: chrono::NaiveDate, g: &Genes) -> Vec<f32> {
        let base = if g.base.label_r { &fold.r } else { &fold.z };
        let mut y = base.clone();
        if g.long > 0 {
            // 同一天、同一組一段一段：fold.rows 照列的順序，同一天的連在一起，但熱門、冷門混在一起
            for day in fold.rows.chunk_by(|a, b| data.rows[*a as usize].day == data.rows[*b as usize].day) {
                for hot in [true, false] {
                    let who: Vec<u32> = day.iter().copied().filter(|&i| data.rows[i as usize].hot() == hot).collect();
                    if who.is_empty() {
                        continue;
                    }
                    let mut sum: Vec<(f64, f64)> = who.iter().map(|&i| (f64::from(base[i as usize]), 1.0)).collect();
                    for steps in 1..=usize::from(g.long) {
                        let far: Vec<Option<f64>> = who.iter().map(|&i| self.far(data, i, steps, cut, g.base.label_r)).collect();
                        let have: Vec<usize> = (0..who.len()).filter(|&k| far[k].is_some()).collect();
                        if have.len() < MIN_GROUP {
                            continue;
                        }
                        let z = rank_labels(&have.iter().map(|&k| far[k].expect("有")).collect::<Vec<_>>());
                        for (&k, z) in have.iter().zip(z) {
                            sum[k] = (sum[k].0 + f64::from(z), sum[k].1 + 1.0);
                        }
                    }
                    let z = rank_labels(&sum.iter().map(|(s, n)| s / n).collect::<Vec<_>>());
                    who.iter().zip(z).for_each(|(&i, z)| y[i as usize] = z);
                }
            }
        }
        if g.shape > 0 {
            for &i in &fold.rows {
                let v = &mut y[i as usize];
                *v = bend(*v, g.shape);
            }
        }
        y
    }

    /// 再往後 `steps` 段 20 天的漲跌（除以平常幅度，或就是漲跌）；中間缺了、`cut` 以前還不知道的沒有
    fn far(&self, data: &Dataset, i: u32, steps: usize, cut: chrono::NaiveDate, raw: bool) -> Option<f64> {
        let r = &data.rows[i as usize];
        let mut sum = f64::from(r.ret);
        for later in &self.0[..steps] {
            let next = &data.rows[later[i as usize]? as usize];
            if next.known.is_none_or(|k| k >= cut) || !next.ret.is_finite() {
                return None;
            }
            sum += f64::from(next.ret);
        }
        Some(if raw { sum } else { sum / (f64::from(r.m) * ((steps + 1) as f64).sqrt()) })
    }
}

/// 平均分布的名次（標準差 1）換一種形狀，標準差還是約 1
fn bend(v: f32, shape: u8) -> f32 {
    let p = f64::from(v) / UNIT + 0.5;
    match shape {
        1 => normal_quantile(p) as f32,
        2 => {
            let side = 2.5f64.sqrt();
            if p > 0.8 { side as f32 } else if p < 0.2 { -side as f32 } else { 0.0 }
        }
        _ => v,
    }
}

/// 常態分布的分位數（Acklam 的近似，誤差 1e-9 以內）
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969_683_028_665_376e1, 2.209_460_984_245_205e2, -2.759_285_104_469_687e2, 1.383_577_518_672_69e2, -3.066_479_806_614_716e1, 2.506_628_277_459_239];
    const B: [f64; 5] = [-5.447_609_879_822_406e1, 1.615_858_368_580_409e2, -1.556_989_798_598_866e2, 6.680_131_188_771_972e1, -1.328_068_155_288_572e1];
    const C: [f64; 6] = [-7.784_894_002_430_293e-3, -3.223_964_580_411_365e-1, -2.400_758_277_161_838, -2.549_732_539_343_734, 4.374_664_141_464_968, 2.938_163_982_698_783];
    const D: [f64; 4] = [7.784_695_709_041_462e-3, 3.224_671_290_700_398e-1, 2.445_134_137_142_996, 3.754_408_661_907_416];
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    let poly = |c: &[f64], x: f64| c.iter().fold(0.0, |a, c| a * x + c);
    let tail = |q: f64| poly(&C, q) / (poly(&D, q) * q + 1.0);
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        poly(&A, r) * q / (poly(&B, r) * r + 1.0)
    }
}

/// 訓練一個網路（`k`：第幾個亂數）；沒有新本事的時候，和 `stockrank::model::learn` 一模一樣
pub fn learn(data: &Dataset, clues: &Clues, fold: &Fold, cut: chrono::NaiveDate, g: &Genes, k: u64) -> Net {
    train(data, &clues.later, Table { x: &clues.x, width: clues.width, cols: &g.cols() }, fold, cut, g, 0.0, k)
}

/// [`learn`]，線索照 `t`（不管配方的哪幾組），訓練時隨機遮住 `mask` 成
#[allow(clippy::too_many_arguments)]
pub fn train(data: &Dataset, later: &Later, t: Table, fold: &Fold, cut: chrono::NaiveDate, g: &Genes, mask: f64, k: u64) -> Net {
    let r = &g.base;
    let cold = COLD[r.cold] as f32;
    let rows: Vec<u32> = fold.rows.iter().copied().filter(|&i| cold > 0.0 || data.rows[i as usize].hot()).collect();
    let mut w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { cold }).collect();
    if g.recent > 0 {
        fade(data, &rows, cut, HALF_LIFE[usize::from(g.recent)], &mut w);
    }
    let y = later.labels(data, fold, cut, g);
    let seed = (SEED * 100 + k) * 10_000 + fold.year as u64;
    let mut net = Net::new(t.cols.len(), HIDDEN[r.hidden], if r.tanh { Act::Tanh } else { Act::Relu }, seed);
    let cfg = Config { batch: BATCH, epochs: EPOCHS[r.epochs], lr: LR[r.lr], lr_end: LR_END, wd: WD[r.wd], seed: seed + 1, mask };
    net.train(t, &rows, &y, &w, cfg);
    net
}

/// 比較久以前的例子算輕一點：每 `half` 年減半，再乘回來讓平均的份量不變（權重衰減的比重才不會跟著變）
fn fade(data: &Dataset, rows: &[u32], cut: chrono::NaiveDate, half: f64, w: &mut [f32]) {
    let sum = |w: &[f32]| rows.iter().map(|&i| f64::from(w[i as usize])).sum::<f64>();
    let before = sum(w);
    for &i in rows {
        let age = (cut - data.days[data.rows[i as usize].day as usize]).num_days() as f64 / 365.25;
        w[i as usize] *= 0.5f64.powf(age / half) as f32;
    }
    let k = (before / sum(w)) as f32;
    rows.iter().for_each(|&i| w[i as usize] *= k);
}

/// 一個網路對 `rows` 的原始分數
pub fn say(net: &Net, clues: &Clues, g: &Genes, rows: &[u32]) -> Vec<f32> {
    net.predict(Table { x: &clues.x, width: clues.width, cols: &g.cols() }, rows)
}

/// 試過的一個配方
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Tried {
    pub round: usize,
    pub genes: Genes,
    pub score: f64,
}

/// 自我進化：第 0 輪是起點和只換一種新本事的，之後每輪從現任變 [`MUTANTS`] 個，比現任好才換。回傳全部試過的
pub fn evolve(start: Genes, rounds: usize, mut grade: impl FnMut(&[Genes]) -> anyhow::Result<Vec<f64>>, mut log: impl FnMut(&str)) -> anyhow::Result<Vec<Tried>> {
    let mut rng = Rng::new(EVOLVE_SEED);
    let mut tried: Vec<Tried> = Vec::new();
    let mut now = 0;
    for round in 0..=rounds {
        let mut next: Vec<Genes> = Vec::new();
        if round == 0 {
            next.push(start);
            next.extend(start.first_steps());
        }
        while round > 0 && next.len() < MUTANTS {
            let g = tried[now].genes.mutate(&mut rng);
            if !next.contains(&g) && tried.iter().all(|t| t.genes != g) {
                next.push(g);
            }
        }
        let scores = grade(&next)?;
        let from = tried.len();
        tried.extend(next.into_iter().zip(scores).map(|(genes, score)| Tried { round, genes, score }));
        let best = (from..tried.len()).max_by(|&a, &b| tried[a].score.total_cmp(&tried[b].score)).expect("有新配方");
        let better = tried[best].score > tried[now].score;
        for t in &tried[from..] {
            log(&format!("  {:.4} {}", t.score, t.genes.describe()));
        }
        log(&format!("第 {round} 輪：現任 {:.4}{}", tried[if better { best } else { now }].score, if better { "（換）" } else { "" }));
        if better {
            now = best;
        }
    }
    Ok(tried)
}

/// 成績最好的 `n` 個不同配方
pub fn best(tried: &[Tried], n: usize) -> Vec<Genes> {
    let mut t: Vec<&Tried> = tried.iter().collect();
    t.sort_by(|a, b| b.score.total_cmp(&a.score));
    t.into_iter().take(n).map(|t| t.genes).collect()
}

/// 2010–2015
pub const YEARS: Range<i32> = 2010..2016;

#[cfg(test)]
pub mod tests {
    use super::*;
    use chrono::{Days, NaiveDate};
    use fincial_app::stockrank::data::{N_SHAPE, Row, new_year};
    use fincial_app::stockrank::live::RECIPES;
    use fincial_app::stockrank::model;

    /// `n_days` 個格子、每天 60 檔；第 0 個線索決定之後的漲跌（有一點雜訊）
    pub fn data(n_days: usize) -> Dataset {
        let first = new_year(2008);
        let mut rng = Rng::new(5);
        let days: Vec<NaiveDate> = (0..n_days).map(|i| first + Days::new(7 * i as u64)).collect();
        let (mut rows, mut x) = (Vec::new(), Vec::new());
        for (day, date) in days.iter().enumerate() {
            for sid in 0..60u32 {
                let clue: Vec<f32> = (0..WIDTH).map(|_| rng.normal() as f32).collect();
                let ret = 0.05 * clue[0] + 0.05 * rng.normal() as f32;
                rows.push(Row { day: day as u32, sid, liq: if sid < 30 { sid as u16 + 1 } else { 0 }, panel: true, known: Some(*date + Days::new(28)), m: 0.1, ret, rel: ret / 0.1, open: ret });
                x.extend(clue);
            }
        }
        let n = rows.len();
        Dataset { days, sids: (0..60).map(|i| i.to_string()).collect(), entry: vec![new_year(2001); 60], rows, shape: vec![0.0; n * N_SHAPE], x }
    }

    #[test]
    fn without_new_genes_it_is_the_same_net() {
        let d = data(60);
        let (cut, clues) = (new_year(2009), Clues::new(&d));
        let fold = Fold::before(&d, 2009, cut);
        let mut r = RECIPES[0];
        r.epochs = 0;
        let a = model::learn(&d, &fold, &r, HIDDEN[r.hidden], WD[r.wd], 3);
        let b = learn(&d, &clues, &fold, cut, &Genes::plain(r), 3);
        assert!(a == b);
        let rows: Vec<u32> = (0..50).collect();
        assert_eq!(say(&b, &clues, &Genes::plain(r), &rows), a.predict(Table { x: &d.x, width: WIDTH, cols: &r.cols() }, &rows));
    }

    #[test]
    fn changes_compare_with_a_month_ago() {
        let d = data(6);
        let c = Clues::new(&d);
        let at = |day: usize, sid: usize| day * 60 + sid;
        // 第 5 天和第 1 天比；第 3 天沒有一個月前的
        let (i, p) = (at(5, 7), at(1, 7));
        assert_eq!(c.x[i * c.width + WIDTH], d.x[i * WIDTH] - d.x[p * WIDTH]);
        assert!(c.x[at(3, 7) * c.width + WIDTH..][..c.width - WIDTH].iter().all(|v| *v == 0.0));
        assert_eq!(c.x[i * c.width..][..WIDTH], d.x[i * WIDTH..][..WIDTH]);
        assert_eq!((c.later.0[0][at(1, 7)], c.later.0[0][at(2, 7)], c.later.0[1][at(1, 7)]), (Some(at(5, 7) as u32), None, None));
        let g = Genes { change: true, ..Genes::plain(RECIPES[0]) };
        assert_eq!(g.cols().len(), RECIPES[0].cols().len() + changing().count());
        assert!(g.cols().iter().all(|c| *c < WIDTH + changing().count()));
    }

    #[test]
    fn longer_answers_only_use_what_was_known() {
        let d = data(80);
        let c = Later::new(&d);
        let cut = new_year(2009);
        let fold = Fold::before(&d, 2009, cut);
        let g = Genes { long: 1, ..Genes::plain(RECIPES[0]) };
        for &i in &fold.rows {
            let r = &d.rows[i as usize];
            let far = c.far(&d, i, 1, cut, false);
            // 20 天後那一列的結果也要在訓練那天以前知道
            assert_eq!(far.is_some(), d.days[r.day as usize] + Days::new(56) < cut, "{}", d.days[r.day as usize]);
        }
        let y = c.labels(&d, &fold, cut, &g);
        let last = *fold.rows.last().unwrap() as usize;
        assert_eq!(y[last], fold.z[last], "更長的還不知道：和只看 20 天一樣");
        let early = fold.rows[..30].iter().map(|&i| i as usize).collect::<Vec<_>>();
        assert!(early.iter().any(|&i| y[i] != fold.z[i]));
        // 20 天和 40 天的名次平均，再排一次名次
        let who: Vec<usize> = early.into_iter().filter(|&i| d.rows[i].hot() && d.rows[i].day == 0).collect();
        let z40 = rank_labels(&who.iter().map(|&i| c.far(&d, i as u32, 1, cut, false).unwrap()).collect::<Vec<_>>());
        let want = rank_labels(&who.iter().zip(z40).map(|(&i, z)| (f64::from(fold.z[i]) + f64::from(z)) / 2.0).collect::<Vec<_>>());
        who.iter().zip(want).for_each(|(&i, w)| assert_eq!(y[i], w));
    }

    #[test]
    fn shapes_keep_the_scale_and_the_order() {
        let v: Vec<f32> = rank_labels(&(0..1000).map(f64::from).collect::<Vec<_>>());
        for shape in 0..3u8 {
            let b: Vec<f64> = v.iter().map(|x| f64::from(bend(*x, shape))).collect();
            let sd = (b.iter().map(|x| x * x).sum::<f64>() / b.len() as f64).sqrt();
            assert!((sd - 1.0).abs() < 0.01, "{shape}: {sd}");
            assert!(b.windows(2).all(|w| w[0] <= w[1]));
        }
        assert!((normal_quantile(0.975) - 1.959_964).abs() < 1e-5 && (normal_quantile(0.01) + 2.326_348).abs() < 1e-5 && normal_quantile(0.5).abs() < 1e-12);
    }

    #[test]
    fn older_examples_fade_but_the_total_stays() {
        let d = data(300);
        let (cut, rows) = (d.days[299], (0..d.rows.len() as u32).collect::<Vec<_>>());
        let mut w: Vec<f32> = d.rows.iter().map(|r| if r.hot() { 1.0 } else { 0.5 }).collect();
        let before: f32 = w.iter().sum();
        fade(&d, &rows, cut, 4.0, &mut w);
        assert!((w.iter().sum::<f32>() / before - 1.0).abs() < 1e-3);
        // 4 年（約 208.7 個禮拜）差一半；同一天熱門是冷門的兩倍
        let at = |day: usize, sid: usize| f64::from(w[day * 60 + sid]);
        assert!((at(0, 0) / at(209, 0) - 0.5).abs() < 0.001 && (at(5, 0) / at(5, 59) - 2.0).abs() < 1e-5);
    }

    #[test]
    fn evolution_only_moves_to_something_better() {
        // 成績：有「常態分布」多 1、有「40 天」多 2；其他每改一個地方少一點
        let start = Genes::plain(RECIPES[0]);
        let grade = |g: &[Genes]| Ok(g.iter().map(|g| f64::from(u8::from(g.shape == 1)) + 2.0 * f64::from(u8::from(g.long == 1)) - 0.1 * f64::from(u8::from(g.base != start.base))).collect());
        let t = evolve(start, 8, grade, |_| {}).unwrap();
        assert_eq!(t.len(), 8 + 8 * MUTANTS);
        assert_eq!(t[0].genes, start);
        let b = best(&t, 3);
        assert_eq!((b[0].long, b.len()), (1, 3));
        assert!(b[0] != b[1] && b[1] != b[2]);
        assert!(t.iter().enumerate().all(|(i, a)| t[..i].iter().all(|b| b.genes != a.genes)), "試過的不再試");
    }
}

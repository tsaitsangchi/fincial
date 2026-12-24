//! AI 核心挑戰大盤 5 天 ±2%（docs/preregistration/next5_ai_core.md，2026-12-10 事先設定）。
//!
//! 和每晚的邏輯迴歸（`fincial_features::next5`）同樣的日子、特徵、標準化；模型換成 `fincial_nn` 的小神經網路：
//! - 漲、跌各一個，輸出經過 sigmoid、損失是 log loss（和邏輯迴歸同一種）。
//! - 每個配方用 [`SEEDS`] 個固定的初始亂數各訓練一次，機率取平均。
//! - 配方由 `fincial_nn::evolve` 在選配方期找（[`search`]），每個配方都從頭訓練，所以同樣的配方結果完全一樣。

use std::collections::BTreeMap;
use std::ops::RangeInclusive;

use chrono::{Datelike, NaiveDate};
use fincial_features::next5::{Inputs, Spec, FEATURES};
pub use fincial_nn::evolve::{Genome, Op};
use fincial_nn::evolve::{self, OpStats};
use fincial_nn::{sigmoid, Act, Mlp, TrainConfig};
use serde::Serialize;

/// 每個配方用幾個初始亂數（配方的種子、種子 + 1 …）
pub const SEEDS: u64 = 5;
/// 自我進化幾輪、每輪幾個新配方、名人堂記幾個
pub const ROUNDS: usize = 10;
pub const MUTANTS: usize = 5;
pub const ELITE: usize = 6;
/// 起點配方的種子
pub const START_SEED: u64 = 20_261_210;
/// 這個工作不用的改法：錯題權重（固定 1）、候選段落數（書庫第 12 節加的；這個工作沒有候選清單）
pub const NEVER: [Op; 9] = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort, Op::Defs, Op::DBoost];

/// 起點配方：隱藏層 12（tanh）、學習率 0.01、300 輪、權重衰減 0.0001、15 個特徵全用
pub fn start_genome() -> Genome {
    Genome::new(FEATURES.len(), 12, Act::Tanh, 0.01, 300, 1e-4, 1.0, START_SEED)
}

/// 一年的訓練與預測資料：和 `next5::walk_forward_spec` 同樣的日子
pub struct Fold {
    pub year: i32,
    /// 預測的日子（`inp` 裡的位置）
    pub test: Vec<usize>,
    /// 標準化後的訓練資料（每天 15 個）與標籤（0／1）
    pub x: Vec<Vec<f64>>,
    pub y_up: Vec<f64>,
    pub y_down: Vec<f64>,
    /// 標準化後的預測日資料（和 `test` 一一對應）
    pub xt: Vec<Vec<f64>>,
    /// 訓練期間的平常比例
    pub base_up: f64,
    pub base_down: f64,
}

/// 第 j 個特徵在第 i 天的值（缺值、不是有限數時是 None）
fn value(inp: &Inputs, j: usize, i: usize) -> Option<f64> {
    inp.features[j][i].filter(|v| v.is_finite())
}

fn full(inp: &Inputs, i: usize) -> bool {
    (0..FEATURES.len()).all(|j| value(inp, j, i).is_some())
}

fn raw_row(inp: &Inputs, i: usize) -> Vec<f64> {
    (0..FEATURES.len()).map(|j| value(inp, j, i).expect("已篩選")).collect()
}

/// 訓練資料：標準化（訓練日子的平均與標準差，n − 1，0 時用 1；和 `next5` 的邏輯迴歸相同）與標籤
struct TrainSet {
    x: Vec<Vec<f64>>,
    y_up: Vec<f64>,
    y_down: Vec<f64>,
    mean: Vec<f64>,
    sd: Vec<f64>,
}

impl TrainSet {
    fn new(inp: &Inputs, rows: &[usize], spec: Spec) -> Self {
        let raw: Vec<Vec<f64>> = rows.iter().map(|&i| raw_row(inp, i)).collect();
        let m = rows.len() as f64;
        let mean: Vec<f64> = (0..FEATURES.len()).map(|j| raw.iter().map(|r| r[j]).sum::<f64>() / m).collect();
        let sd: Vec<f64> = (0..FEATURES.len())
            .map(|j| {
                let s = (raw.iter().map(|r| (r[j] - mean[j]).powi(2)).sum::<f64>() / (m - 1.0)).sqrt();
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let ret: Vec<f64> = rows.iter().map(|&i| inp.close[i + spec.horizon] / inp.close[i] - 1.0).collect();
        let y_up = ret.iter().map(|r| f64::from(u8::from(*r >= spec.threshold))).collect();
        let y_down = ret.iter().map(|r| f64::from(u8::from(*r <= -spec.threshold))).collect();
        let mut t = Self { x: Vec::new(), y_up, y_down, mean, sd };
        t.x = raw.iter().map(|r| t.z(r)).collect();
        t
    }

    fn z(&self, r: &[f64]) -> Vec<f64> {
        r.iter().enumerate().map(|(j, v)| (v - self.mean[j]) / self.sd[j]).collect()
    }

    fn base(y: &[f64]) -> f64 {
        y.iter().sum::<f64>() / y.len().max(1) as f64
    }
}

/// `years` 每一年的 [`Fold`]：只用年初以前、而且年初時已經知道 `spec.horizon` 天後結果的日子訓練（至少 200 天），
/// 預測那一年 15 個特徵都有值的日子。和 `walk_forward_spec` 相同
pub fn folds(inp: &Inputs, years: RangeInclusive<i32>, spec: Spec) -> Vec<Fold> {
    let n = inp.dates.len();
    let mut out = Vec::new();
    for year in years {
        let cut = NaiveDate::from_ymd_opt(year, 1, 1).expect("年初");
        let k = inp.dates.partition_point(|d| *d < cut);
        if k <= spec.horizon {
            continue;
        }
        let rows: Vec<usize> = (0..k - spec.horizon).filter(|&i| full(inp, i)).collect();
        let test: Vec<usize> = (k..n).take_while(|&i| inp.dates[i].year() == year).filter(|&i| full(inp, i)).collect();
        if rows.len() < 200 || test.is_empty() {
            continue;
        }
        let t = TrainSet::new(inp, &rows, spec);
        out.push(Fold {
            year,
            xt: test.iter().map(|&i| t.z(&raw_row(inp, i))).collect(),
            base_up: TrainSet::base(&t.y_up),
            base_down: TrainSet::base(&t.y_down),
            test,
            x: t.x,
            y_up: t.y_up,
            y_down: t.y_down,
        });
    }
    out
}

/// 用全部已知結果的日子訓練，算最後一天的（漲, 跌, 平常漲, 平常跌）。
/// 和每晚的邏輯迴歸相同：15 個特徵都有值、知道結果的日子訓練（至少 200 天）；今天缺值的特徵沿用最近一天
pub fn today(inp: &Inputs, g: &Genome, spec: Spec) -> Option<(f64, f64, f64, f64)> {
    let n = inp.dates.len();
    let rows: Vec<usize> = (0..n.checked_sub(spec.horizon)?).filter(|&i| full(inp, i)).collect();
    if rows.len() < 200 {
        return None;
    }
    let t = TrainSet::new(inp, &rows, spec);
    let row: Option<Vec<f64>> = (0..FEATURES.len()).map(|j| (0..n).rev().find_map(|i| value(inp, j, i))).collect();
    let z = t.z(&row?);
    let (up, down) = (Ensemble::fit(&t.x, &t.y_up, g), Ensemble::fit(&t.x, &t.y_down, g));
    Some((up.predict(&z), down.predict(&z), TrainSet::base(&t.y_up), TrainSet::base(&t.y_down)))
}

/// 一個事件（漲或跌）、一個配方：[`SEEDS`] 個初始亂數各訓練一個網路
pub struct Ensemble {
    pub genome: Genome,
    pub nets: Vec<Mlp>,
}

impl Ensemble {
    /// `x` 是標準化後的資料（15 個），只用配方選的特徵
    pub fn fit(x: &[Vec<f64>], y: &[f64], g: &Genome) -> Self {
        let xs: Vec<Vec<f64>> = x.iter().map(|r| g.pick(r)).collect();
        let nets = (0..SEEDS)
            .map(|k| {
                let mut net = Genome { seed: g.seed.wrapping_add(k), ..g.clone() }.new_net();
                fincial_nn::train_binary(&mut net, &xs, y, TrainConfig { epochs: g.epochs, lr: g.lr, wd: g.wd });
                net
            })
            .collect();
        Self { genome: g.clone(), nets }
    }

    /// 機率：每個網路的 sigmoid 取平均
    pub fn predict(&self, row: &[f64]) -> f64 {
        let x = self.genome.pick(row);
        self.nets.iter().map(|n| sigmoid(n.forward(&x)[0])).sum::<f64>() / self.nets.len().max(1) as f64
    }
}

/// 一天的樣本外機率（和 `next5::WalkDay` 相同的意思）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Day {
    /// `inp` 裡的位置
    pub i: usize,
    pub up: f64,
    pub down: f64,
    pub base_up: f64,
    pub base_down: f64,
}

/// 一個事件在一年裡每一天的機率
fn fold_event(f: &Fold, g: &Genome, up: bool) -> Vec<f64> {
    let e = Ensemble::fit(&f.x, if up { &f.y_up } else { &f.y_down }, g);
    f.xt.iter().map(|r| e.predict(r)).collect()
}

fn assemble(f: &Fold, up: &[f64], down: &[f64]) -> Vec<Day> {
    f.test.iter().enumerate().map(|(t, &i)| Day { i, up: up[t], down: down[t], base_up: f.base_up, base_down: f.base_down }).collect()
}

/// 一個配方在 `folds` 每一天的機率（每年分開訓練，幾個執行緒一起做，結果和一個一個做一樣）
pub fn walk(folds: &[Fold], g: &Genome) -> Vec<Day> {
    let jobs: Vec<(usize, bool)> = (0..folds.len()).flat_map(|k| [(k, true), (k, false)]).collect();
    let preds = evolve::par_map(&jobs, |&(k, up)| fold_event(&folds[k], g, up));
    (0..folds.len()).flat_map(|k| assemble(&folds[k], &preds[2 * k], &preds[2 * k + 1])).collect()
}

/// 5 天後的報酬（還不知道時是 None）
pub fn ret(inp: &Inputs, i: usize, spec: Spec) -> Option<f64> {
    (i + spec.horizon < inp.close.len()).then(|| inp.close[i + spec.horizon] / inp.close[i] - 1.0)
}

/// 一天的（漲的 Brier + 跌的 Brier）；`up`、`down` 是模型的機率，`r` 是 5 天後的報酬
pub fn brier2(up: f64, down: f64, r: f64, spec: Spec) -> f64 {
    let (yu, yd) = (f64::from(u8::from(r >= spec.threshold)), f64::from(u8::from(r <= -spec.threshold)));
    (up - yu).powi(2) + (down - yd).powi(2)
}

/// 選配方的成績：知道結果的每一天（漲的 Brier + 跌的 Brier）的平均，越低越好
pub fn score(inp: &Inputs, days: &[Day], spec: Spec) -> f64 {
    let v: Vec<f64> = days.iter().filter_map(|d| ret(inp, d.i, spec).map(|r| brier2(d.up, d.down, r, spec))).collect();
    if v.is_empty() { f64::INFINITY } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// 自我進化試過的一個配方
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Trial {
    /// 第幾輪（0 是起點配方）
    pub round: usize,
    pub genome: String,
    /// 存檔用的文字（`Genome::to_text`）
    pub text: String,
    /// 和那一輪的現任差在哪裡
    pub mutation: String,
    pub cross: bool,
    pub ops: Vec<String>,
    /// 一個網路的權重數
    pub weights: usize,
    /// 選配方期的成績
    pub score: f64,
    /// 比那一輪的現任好，換成現任
    pub won: bool,
}

/// 自我進化的結果
#[derive(Debug, Clone, Serialize)]
pub struct Search {
    #[serde(skip)]
    pub champion: Genome,
    pub champion_text: String,
    pub champion_describe: String,
    pub champion_score: f64,
    pub start_score: f64,
    pub trials: Vec<Trial>,
    /// 每種改法：[試過, 贏過那一輪的現任]
    pub ops: BTreeMap<String, [u32; 2]>,
}

/// 自我進化（docs/preregistration/next5_ai_core.md「自我進化」）：從 [`start_genome`] 開始 `rounds` 輪，
/// 每輪從現任變出 `mutants` 個新配方（名人堂有配方時最多 2 個交配），選配方期 `folds` 的 [`score`] 比現任低才換。
/// `log` 每試完一輪說一次（只有選配方期的成績）
pub fn search(inp: &Inputs, folds: &[Fold], spec: Spec, rounds: usize, mutants: usize, mut log: impl FnMut(&str)) -> Search {
    search_from(inp, folds, spec, start_genome(), rounds, mutants, &mut log)
}

/// [`search`]，但起點配方是 `start`（測試用小的配方）
pub fn search_from(inp: &Inputs, folds: &[Fold], spec: Spec, start: Genome, rounds: usize, mutants: usize, log: &mut dyn FnMut(&str)) -> Search {
    let weights = |g: &Genome| g.new_net().n_params();
    let mut champ = start.clone();
    let mut champ_score = score(inp, &walk(folds, &champ), spec);
    let start_score = champ_score;
    log(&format!("起點配方：{}（{} 個權重）；選配方期成績 {champ_score:.5}", champ.describe(), weights(&champ)));
    let mut trials = vec![Trial {
        round: 0,
        genome: champ.describe(),
        text: champ.to_text(),
        mutation: String::new(),
        cross: false,
        ops: Vec::new(),
        weights: weights(&champ),
        score: champ_score,
        won: false,
    }];
    let mut ops: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    let mut elite: Vec<Genome> = Vec::new();
    for round in 1..=rounds {
        let seed = START_SEED.wrapping_add(round as u64 * 1_000_003);
        let stats = |o: Op| {
            let v = ops.get(o.key()).copied().unwrap_or([0, 0]);
            OpStats { tried: v[0], wins: v[1], bonus: 0.0 }
        };
        let pop = evolve::population_without(&champ, mutants, seed, &stats, &elite, &NEVER);
        let cands: Vec<&evolve::Candidate> = pop.iter().skip(1).collect();
        // 每個（新配方, 年, 漲或跌）一個工作，幾個執行緒一起做
        let jobs: Vec<(usize, usize, bool)> = (0..cands.len()).flat_map(|c| (0..folds.len()).flat_map(move |k| [(c, k, true), (c, k, false)])).collect();
        let preds = evolve::par_map(&jobs, |&(c, k, up)| fold_event(&folds[k], &cands[c].genome, up));
        let per = 2 * folds.len();
        let scores: Vec<f64> = (0..cands.len())
            .map(|c| {
                let days: Vec<Day> = (0..folds.len()).flat_map(|k| assemble(&folds[k], &preds[c * per + 2 * k], &preds[c * per + 2 * k + 1])).collect();
                score(inp, &days, spec)
            })
            .collect();
        // 這一輪最好的：成績低、權重少、先出現
        let best = (0..cands.len()).min_by(|&a, &b| {
            scores[a].total_cmp(&scores[b]).then(weights(&cands[a].genome).cmp(&weights(&cands[b].genome))).then(a.cmp(&b))
        });
        for (c, cand) in cands.iter().enumerate() {
            let won = scores[c] < champ_score;
            let keys: Vec<String> = if cand.cross { vec!["cross".to_string()] } else { cand.ops.iter().map(|o| o.key().to_string()).collect() };
            for key in &keys {
                let e = ops.entry(key.clone()).or_insert([0, 0]);
                e[0] += 1;
                e[1] += u32::from(won);
            }
            trials.push(Trial {
                round,
                genome: cand.genome.describe(),
                text: cand.genome.to_text(),
                mutation: if cand.cross { format!("交配：{}", cand.genome.diff(&champ)) } else { cand.genome.diff(&champ) },
                cross: cand.cross,
                ops: keys,
                weights: weights(&cand.genome),
                score: scores[c],
                won: Some(c) == best && won,
            });
        }
        let Some(b) = best else { continue };
        // 名人堂：記這一輪的第一名（現任比較好時記現任），最多 ELITE 個
        let round_best = if scores[b] < champ_score { cands[b].genome.clone() } else { champ.clone() };
        if !elite.contains(&round_best) {
            elite.push(round_best);
            if elite.len() > ELITE {
                elite.remove(0);
            }
        }
        let note = if scores[b] < champ_score {
            let line = format!("第 {round} 輪：換成「{}」，成績 {champ_score:.5} → {:.5}", cands[b].genome.diff(&champ), scores[b]);
            champ = cands[b].genome.clone();
            champ_score = scores[b];
            line
        } else {
            format!("第 {round} 輪：{} 個新配方都沒有比較好（最好 {:.5}，現任 {champ_score:.5}）", cands.len(), scores[b])
        };
        log(&note);
    }
    Search {
        champion_text: champ.to_text(),
        champion_describe: champ.describe(),
        champion: champ,
        champion_score: champ_score,
        start_score,
        trials,
        ops,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_features::next5::{self, FIVE};

    /// 假的大盤：2006 起每個交易日（週一到週五），收盤是亂走，特徵是亂數；第 0 個特徵越大越容易大漲
    fn fake(days: usize) -> Inputs {
        let mut rng = fincial_nn::Rng::new(9);
        let mut dates = Vec::new();
        let mut d = NaiveDate::from_ymd_opt(2006, 2, 8).unwrap();
        while dates.len() < days {
            if d.weekday().number_from_monday() <= 5 {
                dates.push(d);
            }
            d = d.succ_opt().unwrap();
        }
        let feats: Vec<Vec<Option<f64>>> = (0..FEATURES.len()).map(|_| (0..days).map(|_| Some(rng.normal())).collect()).collect();
        let mut close = vec![100.0];
        for i in 1..days {
            let push = 0.004 * feats[0][i.saturating_sub(3)].unwrap_or(0.0);
            close.push(close[i - 1] * (1.0 + push + 0.012 * rng.normal()));
        }
        Inputs { dates, close, features: feats }
    }

    #[test]
    fn folds_use_the_same_days_as_the_logistic_model() {
        let inp = fake(1800);
        let last = inp.dates.last().unwrap().year();
        let f = folds(&inp, 2008..=last, FIVE);
        let wf = next5::walk_forward_spec(&inp, 2008, FIVE);
        let ours: Vec<usize> = f.iter().flat_map(|x| x.test.clone()).collect();
        let theirs: Vec<usize> = (0..inp.dates.len()).filter(|&i| wf[i].is_some()).collect();
        assert_eq!(ours, theirs, "預測的日子相同");
        for x in &f {
            let w = wf[x.test[0]].unwrap();
            assert!((x.base_up - w.base_up).abs() < 1e-12 && (x.base_down - w.base_down).abs() < 1e-12, "訓練的日子相同（平常比例一樣）");
            let m = x.x.len() as f64;
            for j in 0..FEATURES.len() {
                let mean = x.x.iter().map(|r| r[j]).sum::<f64>() / m;
                let var = x.x.iter().map(|r| (r[j] - mean).powi(2)).sum::<f64>() / (m - 1.0);
                assert!(mean.abs() < 1e-9 && (var - 1.0).abs() < 1e-9, "訓練資料標準化過");
            }
        }
    }

    #[test]
    fn ensemble_and_walk_are_deterministic() {
        let inp = fake(1300);
        let f = folds(&inp, 2009..=2010, FIVE);
        let g = Genome { epochs: 30, ..start_genome() };
        let a = walk(&f, &g);
        let b = walk(&f, &g);
        assert_eq!(a, b, "同樣的配方，結果完全一樣");
        assert!(a.iter().all(|d| d.up > 0.0 && d.up < 1.0 && d.down > 0.0 && d.down < 1.0));
        assert_eq!(a.len(), f.iter().map(|x| x.test.len()).sum::<usize>());
        let e = Ensemble::fit(&f[0].x, &f[0].y_up, &g);
        assert_eq!(e.nets.len(), SEEDS as usize);
        assert_ne!(e.nets[0], e.nets[1], "每個網路的初始亂數不同");
    }

    #[test]
    fn search_is_deterministic_and_never_touches_hard() {
        let inp = fake(1300);
        let f = folds(&inp, 2009..=2010, FIVE);
        let start = Genome { hidden: vec![4], epochs: 30, ..start_genome() };
        let run = || search_from(&inp, &f, FIVE, start.clone(), 2, 3, &mut |_| {});
        let (a, b) = (run(), run());
        assert_eq!(a.trials, b.trials, "同樣的資料、同樣的種子，結果一樣");
        assert_eq!(a.trials.len(), 1 + 2 * 3);
        assert!(a.trials.iter().all(|t| !t.ops.iter().any(|o| o == "hard") && t.text.contains("hard=1;")), "錯題權重不變");
        assert!(a.champion_score <= a.start_score, "現任只會換成比較好的");
        let won: Vec<&Trial> = a.trials.iter().filter(|t| t.won).collect();
        assert!(won.iter().all(|t| t.score < a.start_score));
        assert_eq!(score(&inp, &walk(&f, &a.champion), FIVE), a.champion_score, "現任的成績重算一樣");
    }

    #[test]
    fn today_uses_all_known_days_and_carries_missing_values() {
        let mut inp = fake(1300);
        let g = Genome { epochs: 30, ..start_genome() };
        let last = inp.dates.len() - 1;
        let (up, down, bu, bd) = today(&inp, &g, FIVE).unwrap();
        assert!(up > 0.0 && up < 1.0 && down > 0.0 && down < 1.0);
        let lr = next5::next5(&inp).unwrap();
        assert!((bu - lr.base_up).abs() < 1e-12 && (bd - lr.base_down).abs() < 1e-12, "和每晚的模型同樣的訓練日子");
        // 今天缺一個特徵：沿用前一天，結果和把前一天的值放進今天一樣
        let prev = inp.features[3][last - 1];
        inp.features[3][last] = None;
        let carried = today(&inp, &g, FIVE).unwrap();
        inp.features[3][last] = prev;
        assert_eq!(carried, today(&inp, &g, FIVE).unwrap());
    }

    #[test]
    fn brier2_adds_both_events() {
        assert_eq!(brier2(0.3, 0.1, 0.03, FIVE), 0.7f64.powi(2) + 0.1f64.powi(2));
        assert_eq!(brier2(0.3, 0.1, -0.03, FIVE), 0.3f64.powi(2) + 0.9f64.powi(2));
        assert_eq!(brier2(0.3, 0.1, 0.0, FIVE), 0.3f64.powi(2) + 0.1f64.powi(2));
    }
}

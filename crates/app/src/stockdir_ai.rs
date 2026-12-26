//! AI 核心挑戰個股一個月方向（docs/preregistration/stock_dir_ai_core.md，2026-12-14 事先設定）。
//!
//! 使用者 2026-12-14 問「AI 核心（神經網路）可以改為用在方向預測嗎?」。現在頁面上的「一個月後上漲的機會」是形狀比對
//! （ml/shape_analog.py：最像的 200 個過去例子一個月後上漲的比例，再用保序校準換成機會）。這裡用同樣的樣本，
//! 換成 `fincial_nn` 的小神經網路，看能不能比它準。
//!
//! - 資料：ml/stock_dir_export.py 寫的 CSV（每 5 個交易日一天、24 個特徵、20 個交易日後有沒有漲、現在方法的樣本外原始比例）。
//! - 每一年只用那年 1 月 1 日前 [`GAP_DAYS`] 天以前、結果已知的樣本訓練（和現在的方法相同）；標準化用訓練資料的平均、標準差，
//!   缺值（只有 v20 可能缺）標準化後當 0（訓練資料的平均）。
//! - 模型：輸出經過 sigmoid、損失是 log loss；每個配方用 [`SEEDS`] 個初始亂數各訓練一次，機率取平均。
//! - 配方由 `fincial_nn::evolve` 只看選配方期（每年的樣本外預測）的 Brier 找（[`search`]）。
//! - 校正：和現在的方法一樣，用選配方期的樣本外預測擬合保序校準（[`Iso`]），套到之後的年份。

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::{Datelike, Duration, NaiveDate};
pub use fincial_nn::evolve::{Genome, Op};
use fincial_nn::evolve::{self, OpStats};
use fincial_nn::{sigmoid, Act, Mlp, TrainConfig};
use serde::Serialize;

/// 每個配方用幾個初始亂數（配方的種子、種子 + 1 …）
pub const SEEDS: u64 = 3;
/// 自我進化幾輪、每輪幾個新配方、名人堂記幾個
pub const ROUNDS: usize = 6;
pub const MUTANTS: usize = 5;
pub const ELITE: usize = 6;
/// 起點配方的種子
pub const START_SEED: u64 = 20_261_214;
/// 訓練只用預測那一年 1 月 1 日前這麼多天以前的樣本（20 個交易日的結果都已知；和 ml/chart_up_down_check.py 相同）
pub const GAP_DAYS: i64 = 30;
/// 一年至少要有這麼多訓練樣本才預測
pub const MIN_TRAIN: usize = 1000;
/// 這個工作不用的改法：錯題權重（固定 1）、書庫的候選段落（這個工作沒有候選清單）
pub const NEVER: [Op; 9] = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort, Op::Defs, Op::DBoost];
/// 24 個特徵：形狀 20 點、趨勢、離確認價位多遠（和現在的方法相同），加上兩個波動的特徵
pub const FEATURES: [&str; 24] = [
    "x0", "x1", "x2", "x3", "x4", "x5", "x6", "x7", "x8", "x9", "x10", "x11", "x12", "x13", "x14", "x15", "x16", "x17", "x18", "x19",
    "trend", "gap", "logm", "v20",
];

/// 起點配方：隱藏層 12（tanh）、學習率 0.01、300 輪、權重衰減 0.0001、24 個特徵全用（和大盤那次的起點相同）
pub fn start_genome() -> Genome {
    Genome::new(FEATURES.len(), 12, Act::Tanh, 0.01, 300, 1e-4, 1.0, START_SEED)
}

/// 一個樣本：一檔股票的一天
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub date: NaiveDate,
    pub sid: String,
    /// 24 個特徵（缺值是 NaN）
    pub x: Vec<f64>,
    /// 20 個交易日後比當時高（1／0；還不知道的是 None）
    pub up: Option<f64>,
    /// 現在方法的樣本外原始比例（2016 年起才有）
    pub raw: Option<f64>,
}

/// 讀 ml/stock_dir_export.py 寫的 CSV
pub fn load(path: &Path) -> Result<Vec<Sample>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}（先跑 ml/stock_dir_export.py）", path.display()))?;
    parse(&text)
}

/// [`load`] 的內容部分（測試用）
pub fn parse(text: &str) -> Result<Vec<Sample>> {
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().context("CSV 是空的")?.split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).with_context(|| format!("CSV 少了 {name} 欄"));
    let (di, si, ui, ri) = (col("date")?, col("sid")?, col("up20")?, col("raw")?);
    let fi: Vec<usize> = FEATURES.iter().map(|&f| col(f)).collect::<Result<_>>()?;
    let num = |s: &str| if s.is_empty() { f64::NAN } else { s.parse::<f64>().unwrap_or(f64::NAN) };
    let opt = |s: &str| Some(num(s)).filter(|v| v.is_finite());
    let mut out = Vec::new();
    for (k, line) in lines.enumerate() {
        let c: Vec<&str> = line.split(',').collect();
        if c.len() != head.len() {
            bail!("CSV 第 {} 行的欄數不對", k + 2);
        }
        out.push(Sample {
            date: c[di].parse().with_context(|| format!("CSV 第 {} 行的日期", k + 2))?,
            sid: c[si].to_string(),
            x: fi.iter().map(|&i| num(c[i])).collect(),
            up: opt(c[ui]),
            raw: opt(c[ri]),
        });
    }
    Ok(out)
}

/// 一年的訓練與預測資料
pub struct Fold {
    pub year: i32,
    /// 預測的樣本（在樣本清單裡的位置）
    pub test: Vec<usize>,
    /// 標準化後的訓練資料與標籤
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// 標準化後的預測資料（和 `test` 一一對應）
    pub xt: Vec<Vec<f64>>,
}

/// `years` 每一年的 [`Fold`]：訓練用那年 1 月 1 日前 [`GAP_DAYS`] 天以前、結果已知的樣本（至少 [`MIN_TRAIN`] 個），
/// 預測那一年全部的樣本
pub fn folds(s: &[Sample], years: RangeInclusive<i32>) -> Vec<Fold> {
    let mut out = Vec::new();
    for year in years {
        let start = NaiveDate::from_ymd_opt(year, 1, 1).expect("年");
        let cut = start - Duration::days(GAP_DAYS);
        let train: Vec<usize> = (0..s.len()).filter(|&i| s[i].date < cut && s[i].up.is_some()).collect();
        let test: Vec<usize> = (0..s.len()).filter(|&i| s[i].date.year() == year).collect();
        if train.len() < MIN_TRAIN || test.is_empty() {
            continue;
        }
        let n = FEATURES.len();
        let (mut mean, mut sd) = (vec![0.0; n], vec![1.0; n]);
        for j in 0..n {
            let v: Vec<f64> = train.iter().map(|&i| s[i].x[j]).filter(|v| v.is_finite()).collect();
            if v.len() < 2 {
                continue;
            }
            mean[j] = v.iter().sum::<f64>() / v.len() as f64;
            let var = v.iter().map(|x| (x - mean[j]).powi(2)).sum::<f64>() / (v.len() - 1) as f64;
            sd[j] = if var > 0.0 { var.sqrt() } else { 1.0 };
        }
        let z = |i: usize| -> Vec<f64> {
            s[i].x.iter().enumerate().map(|(j, v)| if v.is_finite() { (v - mean[j]) / sd[j] } else { 0.0 }).collect()
        };
        out.push(Fold {
            year,
            x: train.iter().map(|&i| z(i)).collect(),
            y: train.iter().map(|&i| s[i].up.unwrap_or(0.0)).collect(),
            xt: test.iter().map(|&i| z(i)).collect(),
            test,
        });
    }
    out
}

/// 一個配方：[`SEEDS`] 個初始亂數各訓練一個網路
pub struct Ensemble {
    pub genome: Genome,
    pub nets: Vec<Mlp>,
}

impl Ensemble {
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

fn fold_preds(f: &Fold, g: &Genome) -> Vec<f64> {
    let e = Ensemble::fit(&f.x, &f.y, g);
    f.xt.iter().map(|r| e.predict(r)).collect()
}

/// 一個配方在 `folds` 每個樣本的樣本外機率：(樣本的位置, 機率)。每年分開訓練，幾個執行緒一起做，結果和一個一個做一樣
pub fn walk(folds: &[Fold], g: &Genome) -> Vec<(usize, f64)> {
    let ks: Vec<usize> = (0..folds.len()).collect();
    let preds = evolve::par_map(&ks, |&k| fold_preds(&folds[k], g));
    (0..folds.len()).flat_map(|k| folds[k].test.iter().copied().zip(preds[k].iter().copied()).collect::<Vec<_>>()).collect()
}

/// 選配方的成績：結果已知的樣本的平均 Brier，越低越好
pub fn score(s: &[Sample], preds: &[(usize, f64)]) -> f64 {
    let v: Vec<f64> = preds.iter().filter_map(|&(i, p)| s[i].up.map(|y| (p - y).powi(2))).collect();
    if v.is_empty() { f64::INFINITY } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// 自我進化試過的一個配方
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Trial {
    /// 第幾輪（0 是起點配方）
    pub round: usize,
    pub genome: String,
    pub text: String,
    /// 和那一輪的現任差在哪裡
    pub mutation: String,
    pub cross: bool,
    pub ops: Vec<String>,
    /// 一個網路的權重數
    pub weights: usize,
    /// 選配方期的平均 Brier
    pub score: f64,
    /// 這一輪的第一名而且比現任好，換成現任
    pub won: bool,
}

/// 自我進化的結果
#[derive(Debug, Clone, Serialize)]
pub struct Search {
    #[serde(skip)]
    pub champion: Genome,
    /// 現任在選配方期每個樣本的機率（校正用）
    #[serde(skip)]
    pub champion_preds: Vec<(usize, f64)>,
    pub champion_text: String,
    pub champion_describe: String,
    pub champion_score: f64,
    pub start_score: f64,
    pub trials: Vec<Trial>,
    /// 每種改法：[試過, 贏過那一輪的現任]
    pub ops: BTreeMap<String, [u32; 2]>,
}

/// 自我進化：從 `start` 開始 `rounds` 輪，每輪從現任變出 `mutants` 個新配方（名人堂有配方時最多 2 個交配），
/// 選配方期 `folds` 的 [`score`] 比現任低才換。和大盤那次（`next5_ai::search_from`）相同的做法
pub fn search(s: &[Sample], folds: &[Fold], start: Genome, rounds: usize, mutants: usize, log: &mut dyn FnMut(&str)) -> Search {
    let weights = |g: &Genome| g.new_net().n_params();
    let mut champ = start;
    let mut champ_preds = walk(folds, &champ);
    let mut champ_score = score(s, &champ_preds);
    let start_score = champ_score;
    log(&format!("起點配方：{}（{} 個權重）；選配方期 Brier {champ_score:.5}", champ.describe(), weights(&champ)));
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
        // 每個（新配方, 年）一個工作，幾個執行緒一起做
        let jobs: Vec<(usize, usize)> = (0..cands.len()).flat_map(|c| (0..folds.len()).map(move |k| (c, k))).collect();
        let preds = evolve::par_map(&jobs, |&(c, k)| fold_preds(&folds[k], &cands[c].genome));
        let per_cand: Vec<Vec<(usize, f64)>> = (0..cands.len())
            .map(|c| {
                (0..folds.len())
                    .flat_map(|k| folds[k].test.iter().copied().zip(preds[c * folds.len() + k].iter().copied()).collect::<Vec<_>>())
                    .collect()
            })
            .collect();
        let scores: Vec<f64> = per_cand.iter().map(|p| score(s, p)).collect();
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
        let round_best = if scores[b] < champ_score { cands[b].genome.clone() } else { champ.clone() };
        if !elite.contains(&round_best) {
            elite.push(round_best);
            if elite.len() > ELITE {
                elite.remove(0);
            }
        }
        if scores[b] < champ_score {
            log(&format!("第 {round} 輪：換成 {}（{}）；Brier {champ_score:.5} → {:.5}", cands[b].genome.describe(), cands[b].genome.diff(&champ), scores[b]));
            champ = cands[b].genome.clone();
            champ_score = scores[b];
            champ_preds = per_cand[b].clone();
        } else {
            log(&format!("第 {round} 輪：沒有比現任好的（這一輪最好 {:.5}，現任 {champ_score:.5}）", scores[b]));
        }
    }
    Search {
        champion_text: champ.to_text(),
        champion_describe: champ.describe(),
        champion: champ,
        champion_preds: champ_preds,
        champion_score: champ_score,
        start_score,
        trials,
        ops,
    }
}

/// 保序校準（和 sklearn 的 IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip") 相同：
/// 一樣的 x 先合併取平均，加權的 PAV，預測時在各點之間線性內插，超出範圍用兩端的值）
#[derive(Debug, Clone, PartialEq)]
pub struct Iso {
    pub x: Vec<f64>,
    pub y: Vec<f64>,
}

impl Iso {
    pub fn fit(x: &[f64], y: &[f64]) -> Self {
        let mut pts: Vec<(f64, f64)> = x.iter().copied().zip(y.iter().copied()).filter(|(a, b)| a.is_finite() && b.is_finite()).collect();
        pts.sort_by(|a, b| a.0.total_cmp(&b.0));
        // 一樣的 x 合併：(x, y 的平均, 個數)
        let mut uniq: Vec<(f64, f64, f64)> = Vec::new();
        for (a, b) in pts {
            match uniq.last_mut() {
                Some(u) if u.0 == a => {
                    u.1 = (u.1 * u.2 + b) / (u.2 + 1.0);
                    u.2 += 1.0;
                }
                _ => uniq.push((a, b, 1.0)),
            }
        }
        // PAV：一段一段合併，直到不再下降。(值, 權重, 幾個點)
        let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
        for &(_, b, w) in &uniq {
            blocks.push((b, w, 1));
            while blocks.len() >= 2 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
                let (v2, w2, n2) = blocks.pop().expect("有");
                let last = blocks.last_mut().expect("有");
                last.0 = (last.0 * last.1 + v2 * w2) / (last.1 + w2);
                last.1 += w2;
                last.2 += n2;
            }
        }
        let ys: Vec<f64> = blocks.iter().flat_map(|&(v, _, n)| std::iter::repeat_n(v.clamp(0.0, 1.0), n)).collect();
        Self { x: uniq.iter().map(|u| u.0).collect(), y: ys }
    }

    pub fn predict(&self, v: f64) -> f64 {
        let (x, y) = (&self.x, &self.y);
        if x.is_empty() {
            return f64::NAN;
        }
        if v <= x[0] {
            return y[0];
        }
        if v >= x[x.len() - 1] {
            return y[y.len() - 1];
        }
        let k = x.partition_point(|&a| a <= v); // x[k-1] <= v < x[k]
        let (x0, x1, y0, y1) = (x[k - 1], x[k], y[k - 1], y[k]);
        y0 + (y1 - y0) * (v - x0) / (x1 - x0)
    }
}

/// 依預測分 5 組（和 pandas 的 qcut(p, 5, duplicates="drop") 相同的切點）：每組 [預測的平均, 實際的比例, 個數]
pub fn calib(p: &[f64], y: &[f64]) -> Vec<[f64; 3]> {
    if p.is_empty() {
        return Vec::new();
    }
    let mut s = p.to_vec();
    s.sort_by(f64::total_cmp);
    let q = |f: f64| {
        let h = f * (s.len() - 1) as f64;
        let (lo, hi) = (h.floor() as usize, h.ceil() as usize);
        s[lo] + (s[hi] - s[lo]) * (h - lo as f64)
    };
    let mut edges: Vec<f64> = (0..=5).map(|k| q(k as f64 / 5.0)).collect();
    edges.dedup();
    let groups = edges.len().saturating_sub(1).max(1);
    let mut acc = vec![[0.0, 0.0, 0.0]; groups];
    for (&v, &t) in p.iter().zip(y) {
        // 第一組含最小值；其他組是 (左, 右]
        let g = (1..edges.len()).find(|&k| v <= edges[k]).map_or(groups - 1, |k| k - 1).min(groups - 1);
        acc[g][0] += v;
        acc[g][1] += t;
        acc[g][2] += 1.0;
    }
    acc.into_iter().filter(|a| a[2] > 0.0).map(|a| [a[0] / a[2], a[1] / a[2], a[2]]).collect()
}

/// 每個月的平均（照日期排）
pub fn monthly(dates: &[NaiveDate], v: &[f64]) -> Vec<f64> {
    let mut m: BTreeMap<(i32, u32), (f64, f64)> = BTreeMap::new();
    for (d, x) in dates.iter().zip(v) {
        let e = m.entry((d.year(), d.month())).or_insert((0.0, 0.0));
        e.0 += x;
        e.1 += 1.0;
    }
    m.values().map(|(s, n)| s / n).collect()
}

/// 平均 ÷ 標準誤（月平均的 t）
pub fn t_stat(v: &[f64]) -> f64 {
    let n = v.len() as f64;
    if n < 2.0 {
        return f64::NAN;
    }
    let mean = v.iter().sum::<f64>() / n;
    let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    if sd == 0.0 { f64::NAN } else { mean / (sd / n.sqrt()) }
}

/// 固定種子的亂數（splitmix64）
pub struct Rng(pub u64);

impl Rng {
    pub fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// 月平均重抽 `b` 次：平均大於 0 的比例（和 ml/turn_probability_check.py 的 month_boot 同樣的做法）
pub fn boot_p(m: &[f64], b: usize, seed: u64) -> f64 {
    if m.is_empty() {
        return f64::NAN;
    }
    let mut rng = Rng(seed);
    let n = m.len();
    let wins = (0..b).filter(|_| (0..n).map(|_| m[rng.below(n)]).sum::<f64>() / n as f64 > 0.0).count();
    wins as f64 / b as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn csv(rows: &[(&str, f64, Option<f64>, Option<f64>)]) -> String {
        let mut s = format!("date,sid,{},up20,raw\n", FEATURES.join(","));
        for (d, x0, up, raw) in rows {
            let feats: Vec<String> = (0..FEATURES.len()).map(|j| if j == 0 { x0.to_string() } else if j == 23 { String::new() } else { "0.5".into() }).collect();
            let o = |v: &Option<f64>| v.map(|x| x.to_string()).unwrap_or_default();
            s += &format!("{d},2330,{},{},{}\n", feats.join(","), o(up), o(raw));
        }
        s
    }

    #[test]
    fn parses_csv_with_missing_values() {
        let s = parse(&csv(&[("2020-03-02", 1.5, Some(1.0), None), ("2026-12-11", -0.5, None, Some(0.55))])).unwrap();
        assert_eq!(s.len(), 2);
        assert_eq!(s[0].date, NaiveDate::from_ymd_opt(2020, 3, 2).unwrap());
        assert_eq!((s[0].x[0], s[0].up, s[0].raw), (1.5, Some(1.0), None));
        assert!(s[0].x[23].is_nan(), "v20 缺值是 NaN");
        assert_eq!((s[1].up, s[1].raw), (None, Some(0.55)));
        assert!(parse("date,sid\n").is_err(), "少欄位要說");
    }

    #[test]
    fn folds_train_only_on_known_past_and_fill_missing_with_mean() {
        // 2014–2016 每天一個樣本：結果已知的只有 2016-11 以前
        let mut rows = Vec::new();
        let mut d = NaiveDate::from_ymd_opt(2012, 1, 1).unwrap();
        while d < NaiveDate::from_ymd_opt(2017, 1, 1).unwrap() {
            let up = if d < NaiveDate::from_ymd_opt(2016, 11, 1).unwrap() { Some(f64::from(u8::from(d.day().is_multiple_of(2)))) } else { None };
            rows.push((d.format("%Y-%m-%d").to_string(), f64::from(d.day()), up, None));
            d += Duration::days(1);
        }
        let refs: Vec<(&str, f64, Option<f64>, Option<f64>)> = rows.iter().map(|(a, b, c, e)| (a.as_str(), *b, *c, *e)).collect();
        let s = parse(&csv(&refs)).unwrap();
        let f = folds(&s, 2015..=2016);
        assert_eq!(f.iter().map(|f| f.year).collect::<Vec<_>>(), vec![2015, 2016]);
        let cut = NaiveDate::from_ymd_opt(2015, 12, 2).unwrap();
        assert_eq!(f[1].x.len(), s.iter().filter(|x| x.date < cut && x.up.is_some()).count(), "2016 年只用 2015-12-02 以前的");
        assert_eq!(f[1].test.len(), 366);
        assert!(f[1].test.iter().all(|&i| s[i].date.year() == 2016));
        // 標準化：訓練資料第 0 個特徵平均 0；缺值（v20）當 0；全部一樣的特徵不會除以 0
        let m0 = f[1].x.iter().map(|r| r[0]).sum::<f64>() / f[1].x.len() as f64;
        assert!(m0.abs() < 1e-9);
        assert!(f[1].x.iter().all(|r| r[23] == 0.0 && r[1] == 0.0));
    }

    #[test]
    fn isotonic_matches_sklearn_on_a_small_case() {
        // sklearn：IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit([1,2,2,3,4,5],[0,1,0,0,1,1])
        // → 1:0、2:1/3、3:1/3（x=2 的兩個先合併成 0.5、權重 2，再和 3 合併）、4:1、5:1
        let iso = Iso::fit(&[1.0, 2.0, 2.0, 3.0, 4.0, 5.0], &[0.0, 1.0, 0.0, 0.0, 1.0, 1.0]);
        assert_eq!(iso.x, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let want = [0.0, 1.0 / 3.0, 1.0 / 3.0, 1.0, 1.0];
        for (a, b) in iso.y.iter().zip(want) {
            assert!((a - b).abs() < 1e-12, "{:?}", iso.y);
        }
        assert_eq!(iso.predict(0.0), 0.0);
        assert!((iso.predict(1.5) - 1.0 / 6.0).abs() < 1e-12, "線性內插");
        assert!((iso.predict(3.5) - 2.0 / 3.0).abs() < 1e-12);
        assert_eq!(iso.predict(9.0), 1.0);
    }

    #[test]
    fn calibration_groups_monthly_t_and_bootstrap() {
        let p: Vec<f64> = (0..100).map(|k| k as f64 / 100.0).collect();
        let y: Vec<f64> = (0..100).map(|k| f64::from(u8::from(k >= 50))).collect();
        let c = calib(&p, &y);
        assert_eq!(c.len(), 5);
        assert_eq!(c.iter().map(|g| g[2]).sum::<f64>(), 100.0);
        assert_eq!((c[0][1], c[4][1]), (0.0, 1.0));
        // 一樣的預測合成一組（pandas 的 duplicates="drop"）
        assert_eq!(calib(&[0.5; 10], &[1.0; 10]).len(), 1);
        let d: Vec<NaiveDate> = [(2021, 1, 4), (2021, 1, 20), (2021, 2, 1)].iter().map(|&(a, b, c)| NaiveDate::from_ymd_opt(a, b, c).unwrap()).collect();
        assert_eq!(monthly(&d, &[1.0, 3.0, 5.0]), vec![2.0, 5.0]);
        assert!((t_stat(&[1.0, 2.0, 3.0]) - 2.0 / (1.0 / 3f64.sqrt())).abs() < 1e-12);
        assert_eq!(boot_p(&[1.0, 2.0], 100, 1), 1.0);
        assert_eq!(boot_p(&[-1.0, -2.0], 100, 1), 0.0);
        assert_eq!(boot_p(&[0.3, -0.1, 0.2], 500, 7), boot_p(&[0.3, -0.1, 0.2], 500, 7), "同樣的種子同樣的結果");
    }

    #[test]
    fn evolution_finds_a_learnable_pattern_and_is_repeatable() {
        // 小資料：漲的機會 = 0.5 + 0.35 × x0（最好的 Brier 約 0.209）。起點配方縮小，跑 2 輪
        let mut rng = Rng(42);
        let mut s = Vec::new();
        let mut d = NaiveDate::from_ymd_opt(2010, 1, 4).unwrap();
        while d < NaiveDate::from_ymd_opt(2018, 1, 1).unwrap() {
            let x0 = 2.0 * rng.below(1_000_000) as f64 / 1e6 - 1.0;
            let up = f64::from(u8::from((rng.below(1_000_000) as f64 / 1e6) < 0.5 + 0.35 * x0));
            let mut x = vec![0.0; FEATURES.len()];
            x[0] = x0;
            x[1] = rng.below(17) as f64;
            s.push(Sample { date: d, sid: "2330".into(), x, up: Some(up), raw: None });
            d += Duration::days(2);
        }
        let f = folds(&s, 2016..=2017);
        let start = Genome::new(FEATURES.len(), 4, Act::Tanh, 0.05, 60, 1e-4, 1.0, START_SEED);
        let mut lines = Vec::new();
        let r = search(&s, &f, start.clone(), 2, 3, &mut |l| lines.push(l.to_string()));
        assert_eq!(r.trials.len(), 1 + 2 * 3);
        assert!(r.champion_score <= r.start_score);
        assert!(r.start_score < 0.235, "學得到 x0 的訊號：{}", r.start_score);
        assert_eq!(r.champion_preds.len(), f.iter().map(|f| f.test.len()).sum::<usize>());
        assert!(r.trials.iter().all(|t| !t.ops.iter().any(|o| ["hard", "pool", "near", "title"].contains(&o.as_str()))));
        let again = search(&s, &f, start, 2, 3, &mut |_| {});
        assert_eq!(again.trials, r.trials, "同樣的資料同樣的結果");
        assert_eq!(lines.len(), 3);
    }
}

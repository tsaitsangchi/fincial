//! 大盤之後 5 個交易日：漲 ≥ +2%、跌 ≤ −2%、盤整（兩者之間）的機會。
//!
//! 事先設定與檢驗：docs/preregistration/market_3way_5d.md（2026-12-08 通過）。研究版是 `ml/market_3way_5d.py`
//! （逐年重新訓練）；這裡是每晚用的版本，和 `ml/turning_points.py` 的 `fit_live`／`apply_live` 相同：
//! - 用今天以前、已經知道 5 天後結果的所有日子訓練（大盤特徵 2006-02-08 起）。
//! - 15 個市場特徵（和 20 日預警相同），用平均與標準差（ddof = 1，和 pandas 相同）標準化。
//! - L2 邏輯迴歸（C = 0.1，截距不懲罰；和 scikit-learn 相同的目標函數，見 [`logistic_l2`]）。
//! - 今天的特徵缺值時，沿用最近一天的值。
//! - P(盤整) = 1 − P(漲) − P(跌)；兩個加起來超過 1 時等比例縮到 1，盤整為 0。

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use crate::train::{logistic_l2, sigmoid};

/// 和 `ml/turning_points.py` 的 `WARN_FEATS` 相同（順序也相同）。
pub const FEATURES: [&str; 15] = [
    "twii_vol_20",
    "twii_vol_ratio",
    "twii_drawdown_250",
    "twii_gap_ma200",
    "twii_gap_ma60",
    "twii_ret_20",
    "foreign_net_20",
    "margin_chg_20",
    "opt_pc_oi",
    "opt_pc_volume_5",
    "fut_basis",
    "vix",
    "vix_chg_5",
    "sox_ret_20",
    "usd_twd_chg_20",
];
/// 幾個交易日後
pub const HORIZON: usize = 5;
/// 漲跌的門檻
pub const THRESHOLD: f64 = 0.02;
const C: f64 = 0.1;
/// 保留期（2023 起）模型數字的 95% 分位（`data/market_3way_5d.json`）：比這高的數字很少出現，驗證的依據較少。
pub const UP_TOP: f64 = 0.549;
pub const DOWN_TOP: f64 = 0.312;

/// 依交易日排序的加權指數收盤與特徵；`features[j][i]` 是 [`FEATURES`] 第 j 個在第 i 天的值。
pub struct Inputs {
    pub dates: Vec<NaiveDate>,
    pub close: Vec<f64>,
    pub features: Vec<Vec<Option<f64>>>,
}

/// 今天的三個機會。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Next5 {
    /// 資料日期（加權指數最後一個有成交量的交易日）
    pub as_of: NaiveDate,
    pub horizon: usize,
    pub threshold: f64,
    /// 頁面上的機會（三個加起來是 1）
    pub up: f64,
    pub flat: f64,
    pub down: f64,
    /// 模型原本的數字（兩個加起來超過 1 時才和 `up`／`down` 不同）
    pub up_raw: f64,
    pub down_raw: f64,
    /// 平常的比例：訓練期間實際發生的比例
    pub base_up: f64,
    pub base_flat: f64,
    pub base_down: f64,
    /// 過去很少出現的高數字（保留期的 95% 分位）；超過時頁面加註
    pub up_top: f64,
    pub down_top: f64,
    /// 訓練用的日子
    pub train_rows: usize,
    pub train_from: NaiveDate,
    pub train_to: NaiveDate,
    /// 今天缺值、沿用前幾天數值的特徵
    pub carried: Vec<String>,
}

/// 一個事件（漲或跌）的模型。
struct Fit {
    mean: Vec<f64>,
    sd: Vec<f64>,
    intercept: f64,
    coef: Vec<f64>,
    base: f64,
}

impl Fit {
    /// `x[j]` 是第 j 個特徵（只含訓練的日子），`y` 為 0／1。
    fn new(x: &[Vec<f64>], y: &[f64]) -> Self {
        let n = y.len() as f64;
        let mean: Vec<f64> = x.iter().map(|c| c.iter().sum::<f64>() / n).collect();
        let sd: Vec<f64> = x
            .iter()
            .zip(&mean)
            .map(|(c, m)| {
                let s = (c.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let z: Vec<Vec<f64>> = x.iter().zip(&mean).zip(&sd).map(|((c, m), s)| c.iter().map(|v| (v - m) / s).collect()).collect();
        let (intercept, coef) = logistic_l2(&z, y, C);
        Self { mean, sd, intercept, coef, base: y.iter().sum::<f64>() / n }
    }

    fn predict(&self, row: &[f64]) -> f64 {
        let z: f64 = row.iter().enumerate().map(|(j, v)| self.coef[j] * (v - self.mean[j]) / self.sd[j]).sum();
        sigmoid(self.intercept + z)
    }
}

/// 用 `inp` 全部已知結果的日子訓練，算最後一天的三個機會。
pub fn next5(inp: &Inputs) -> Result<Next5, String> {
    let n = inp.dates.len();
    if inp.close.len() != n || inp.features.len() != FEATURES.len() || inp.features.iter().any(|c| c.len() != n) {
        return Err("加權指數收盤和特徵的天數不一致".into());
    }
    if n <= HORIZON {
        return Err("加權指數的資料太少".into());
    }
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    // 訓練：15 個特徵都有值、而且知道 5 天後結果的日子
    let rows: Vec<usize> = (0..n - HORIZON).filter(|&i| (0..FEATURES.len()).all(|j| value(j, i).is_some())).collect();
    if rows.len() < 200 {
        return Err(format!("可以訓練的日子只有 {} 天（至少要 200 天）", rows.len()));
    }
    let x: Vec<Vec<f64>> = (0..FEATURES.len()).map(|j| rows.iter().map(|&i| value(j, i).expect("已篩選")).collect()).collect();
    let (y_up, y_down) = labels(inp, &rows);
    let (fit_up, fit_down) = (Fit::new(&x, &y_up), Fit::new(&x, &y_down));

    // 今天：缺值的特徵沿用最近一天的值
    let last = n - 1;
    let mut row = Vec::with_capacity(FEATURES.len());
    let mut carried = Vec::new();
    for (j, name) in FEATURES.iter().enumerate() {
        let v = (0..=last).rev().find_map(|i| value(j, i)).ok_or_else(|| format!("特徵 {name} 沒有任何資料"))?;
        if value(j, last).is_none() {
            carried.push((*name).to_string());
        }
        row.push(v);
    }
    let (up_raw, down_raw) = (fit_up.predict(&row), fit_down.predict(&row));
    let (up, flat, down) = split(up_raw, down_raw);
    Ok(Next5 {
        as_of: inp.dates[last],
        horizon: HORIZON,
        threshold: THRESHOLD,
        up,
        flat,
        down,
        up_raw,
        down_raw,
        base_up: fit_up.base,
        base_flat: 1.0 - fit_up.base - fit_down.base,
        base_down: fit_down.base,
        up_top: UP_TOP,
        down_top: DOWN_TOP,
        train_rows: rows.len(),
        train_from: inp.dates[rows[0]],
        train_to: inp.dates[*rows.last().expect("至少 200 天")],
        carried,
    })
}

/// 逐年重新訓練的樣本外機率（和 `ml/turning_points.py` 的 `walk_forward(horizon = 5)` 相同）：
/// `first_year` 起每年只用年初以前、而且年初時已經知道 5 天後結果的日子訓練（至少 200 天），預測那一年 15 個特徵都有值的日子。
/// 回傳每天的 (P(漲), P(跌))；沒有模型的日子是 None。
pub fn walk_forward(inp: &Inputs, first_year: i32) -> Vec<Option<(f64, f64)>> {
    let n = inp.dates.len();
    let mut out = vec![None; n];
    let Some(last_year) = inp.dates.last().map(|d| d.year()) else { return out };
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    let full = |i: usize| (0..FEATURES.len()).all(|j| value(j, i).is_some());
    let row = |i: usize| -> Vec<f64> { (0..FEATURES.len()).map(|j| value(j, i).expect("已篩選")).collect() };
    for year in first_year..=last_year {
        let cut = NaiveDate::from_ymd_opt(year, 1, 1).expect("年初");
        let k = inp.dates.partition_point(|d| *d < cut);
        if k <= HORIZON {
            continue;
        }
        let rows: Vec<usize> = (0..k - HORIZON).filter(|&i| full(i)).collect();
        let test: Vec<usize> = (k..n).take_while(|&i| inp.dates[i].year() == year).filter(|&i| full(i)).collect();
        if rows.len() < 200 || test.is_empty() {
            continue;
        }
        let x: Vec<Vec<f64>> = (0..FEATURES.len()).map(|j| rows.iter().map(|&i| value(j, i).expect("已篩選")).collect()).collect();
        let (y_up, y_down) = labels(inp, &rows);
        let (fit_up, fit_down) = (Fit::new(&x, &y_up), Fit::new(&x, &y_down));
        for i in test {
            let r = row(i);
            out[i] = Some((fit_up.predict(&r), fit_down.predict(&r)));
        }
    }
    out
}

/// 訓練日子的標籤：5 個交易日後漲 ≥ 2%、跌 ≤ −2%（0／1）。
fn labels(inp: &Inputs, rows: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let ret: Vec<f64> = rows.iter().map(|&i| inp.close[i + HORIZON] / inp.close[i] - 1.0).collect();
    (
        ret.iter().map(|r| f64::from(u8::from(*r >= THRESHOLD))).collect(),
        ret.iter().map(|r| f64::from(u8::from(*r <= -THRESHOLD))).collect(),
    )
}

/// 兩個模型的數字 → (漲, 盤整, 跌)：加起來超過 1 時等比例縮到 1，盤整為 0。
pub fn split(up: f64, down: f64) -> (f64, f64, f64) {
    let total = up + down;
    if total > 1.0 { (up / total, 0.0, down / total) } else { (up, 1.0 - total, down) }
}

/// 預測對帳的種類名稱（`prediction_log.kind`）；結果由 [`outcome`] 判斷，和模型的標籤相同。
pub const KIND_UP: &str = "大盤 5 日漲 ≥ 2%";
pub const KIND_DOWN: &str = "大盤 5 日跌 ≤ −2%";

/// 預測日收盤 `from`、5 個交易日後收盤 `to`：事件有沒有發生。不是這兩種時回傳 None。
pub fn outcome(kind: &str, from: f64, to: f64) -> Option<bool> {
    let r = to / from - 1.0;
    match kind {
        KIND_UP => Some(r >= THRESHOLD),
        KIND_DOWN => Some(r <= -THRESHOLD),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(i: usize) -> NaiveDate {
        NaiveDate::from_ymd_opt(2010, 1, 1).unwrap() + chrono::Days::new(i as u64)
    }

    /// 人造資料：第一個特徵高的日子之後容易大漲、低的日子容易大跌，其餘特徵是雜訊。
    fn sample(n: usize) -> Inputs {
        let mut close = vec![100.0];
        let mut f0 = Vec::with_capacity(n);
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / f64::from(1u32 << 31) - 0.5
        };
        for i in 0..n {
            let signal = ((i / 7) % 3) as f64 - 1.0; // −1、0、+1 輪流，每段 7 天
            f0.push(Some(signal + 0.3 * rnd()));
            if i + 1 < n {
                let prev: f64 = *close.last().unwrap();
                close.push(prev * (1.0 + 0.006 * signal + 0.01 * rnd()));
            }
        }
        let mut features = vec![f0];
        for _ in 1..FEATURES.len() {
            features.push((0..n).map(|_| Some(rnd())).collect());
        }
        Inputs { dates: (0..n).map(day).collect(), close, features }
    }

    #[test]
    fn probabilities_add_up_and_follow_the_signal() {
        let mut inp = sample(600);
        let r = next5(&inp).unwrap();
        assert!((r.up + r.flat + r.down - 1.0).abs() < 1e-12);
        assert_eq!(r.train_rows, 600 - HORIZON);
        assert_eq!(r.as_of, day(599));
        assert!(r.carried.is_empty());
        // 最後一天的訊號改成很高 → 漲的機會應該比跌高
        inp.features[0][599] = Some(1.2);
        let hi = next5(&inp).unwrap();
        inp.features[0][599] = Some(-1.2);
        let lo = next5(&inp).unwrap();
        assert!(hi.up > hi.down && lo.down > lo.up, "{hi:?} {lo:?}");
        assert!(hi.up > r.base_up);
    }

    #[test]
    fn missing_today_uses_the_latest_value() {
        let mut inp = sample(400);
        let before = next5(&inp).unwrap();
        let v = inp.features[3][399];
        inp.features[3][399] = None;
        inp.features[3][398] = v;
        let after = next5(&inp).unwrap();
        assert_eq!(after.carried, vec![FEATURES[3].to_string()]);
        // 訓練的日子不變（最後 5 天本來就不能訓練），今天的值也一樣 → 數字相同
        assert_eq!(after.up, before.up);
        assert_eq!(after.train_rows, before.train_rows);
    }

    #[test]
    fn rows_without_all_features_are_not_trained() {
        let mut inp = sample(400);
        inp.features[5][10] = None;
        inp.features[6][20] = Some(f64::NAN);
        assert_eq!(next5(&inp).unwrap().train_rows, 400 - HORIZON - 2);
    }

    #[test]
    fn walk_forward_only_uses_the_past() {
        let inp = sample(900); // 2010-01-01 起每天一列，約 2.5 年
        let wf = walk_forward(&inp, 2011);
        let first = wf.iter().position(Option::is_some).unwrap();
        // 2011 年的模型只用 2010 年、而且年初時已知道結果的日子：至少 200 天 → 從 2011-01-01 開始有數字
        assert_eq!(inp.dates[first], NaiveDate::from_ymd_opt(2011, 1, 1).unwrap());
        assert!(wf[..first].iter().all(Option::is_none));
        // 改掉 2012 年以後的資料，不會影響 2011 年的數字
        let mut later = sample(900);
        let cut = later.dates.partition_point(|d| d.year() < 2012);
        for c in later.features.iter_mut() {
            for v in c.iter_mut().skip(cut) {
                *v = Some(0.0);
            }
        }
        let wf2 = walk_forward(&later, 2011);
        assert_eq!(wf[..cut], wf2[..cut]);
        let (u, d) = wf[first].unwrap();
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&d));
    }

    #[test]
    fn split_scales_down_when_the_two_add_past_one() {
        assert_eq!(split(0.25, 0.15), (0.25, 1.0 - 0.4, 0.15));
        let (u, f, d) = split(0.75, 0.5);
        assert!((u - 0.6).abs() < 1e-12 && f == 0.0 && (d - 0.4).abs() < 1e-12);
    }

    #[test]
    fn outcome_matches_the_label() {
        assert_eq!(outcome(KIND_UP, 100.0, 102.0), Some(true));
        assert_eq!(outcome(KIND_UP, 100.0, 101.9), Some(false));
        assert_eq!(outcome(KIND_DOWN, 100.0, 98.0), Some(true));
        assert_eq!(outcome(KIND_DOWN, 100.0, 98.1), Some(false));
        assert_eq!(outcome("大盤 10 日上漲", 100.0, 110.0), None);
    }

    #[test]
    fn too_little_data_is_an_error() {
        assert!(next5(&sample(100)).is_err());
    }
}

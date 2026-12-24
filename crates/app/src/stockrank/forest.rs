//! 核心 AI 裡的提升樹：和 15 個小神經網路一起投票（docs/preregistration/stock_rank_trees.md；2026-12-22 第二關四個條件都過，照規則換上）。
//!
//! 設定都是第一關只看 2010–2015 挑好的，不再改：3 種樹 × 3 個亂數，投票的比重 0.25，一年重新訓練兩次。

use chrono::{Datelike, NaiveDate};
use fincial_nn::trees::{Bins, Config, Forest};
use serde::{Deserialize, Serialize};

use super::data::{new_year, Dataset, Fold, WIDTH};
use super::model::SEED;

/// 森林的比重（其他是神經網路的）
pub const WEIGHT: f64 = 0.25;
/// 每種設定幾個亂數
pub const TREE_SEEDS: u64 = 3;
/// 冷門股票的例子算幾成
const COLD: f32 = 0.5;
/// 每一欄最多幾個分界（另外加上 0 的兩邊）；分界只用這一年以前的例子決定，之後不變
const N_CUTS: usize = 64;
const CUTS_BEFORE: i32 = 2010;

/// 一種樹
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Grown {
    /// 幾層、每棵加多少、一片葉子至少多少權重、每棵樹用幾成線索、幾棵
    pub depth: usize,
    pub lr: f64,
    pub min_leaf: f64,
    pub cols: f64,
    pub trees: usize,
}

const BASE: Grown = Grown { depth: 4, lr: 0.03, min_leaf: 2000.0, cols: 0.3, trees: 400 };
pub const FORESTS: [Grown; 3] = [BASE, Grown { depth: 6, cols: 1.0, ..BASE }, Grown { depth: 3, ..BASE }];

/// 那一天用的模型是從哪一天開始用的（1 月 1 日、7 月 1 日各換一次）：只學那天以前就知道的
pub fn half_start(day: NaiveDate) -> NaiveDate {
    let month = if day.month() <= 6 { 1 } else { 7 };
    NaiveDate::from_ymd_opt(day.year(), month, 1).expect("日期")
}

/// 整份資料分好格、每一列的權重：每棵樹共用
pub struct Ground {
    bins: Bins,
    w: Vec<f32>,
}

impl Ground {
    pub fn new(data: &Dataset, threads: usize) -> Self {
        Self { bins: Bins::new(&data.x, cuts(data), threads), w: data.rows.iter().map(|r| if r.hot() { 1.0 } else { COLD }).collect() }
    }
}

/// 分界：2010 年以前的例子排成 64 等份；剛好 0 的（多半是缺資料）自己一格
fn cuts(data: &Dataset) -> Vec<Vec<f32>> {
    let n = data.rows.partition_point(|r| data.days[r.day as usize] < new_year(CUTS_BEFORE));
    (0..WIDTH)
        .map(|c| {
            let mut v: Vec<f32> = (0..n).map(|i| data.x[i * WIDTH + c]).filter(|v| *v != 0.0).collect();
            v.sort_by(f32::total_cmp);
            let mut cut: Vec<f32> = if v.is_empty() { Vec::new() } else { (1..N_CUTS).map(|k| v[k * v.len() / N_CUTS]).collect() };
            cut.extend([-1e-6, 0.0]);
            cut.sort_by(f32::total_cmp);
            cut.dedup();
            cut
        })
        .collect()
}

/// 用 `fold` 的例子訓練一片森林（`k`：第幾個亂數）
pub fn grow(ground: &Ground, fold: &Fold, g: &Grown, k: u64) -> Forest {
    let seed = (SEED * 100 + 50 + k) * 10_000 + fold.year as u64;
    let cfg = Config { trees: g.trees, depth: g.depth, lr: g.lr, min_leaf: g.min_leaf, cols: g.cols, rows: 0.5, l2: 1.0, seed };
    Forest::train(&ground.bins, &(0..WIDTH).collect::<Vec<_>>(), &fold.rows, &fold.z, &ground.w, cfg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_models_a_year() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        assert_eq!(half_start(d("2026-12-21")), d("2026-07-01"));
        assert_eq!((half_start(d("2027-01-04")), half_start(d("2027-06-30")), half_start(d("2027-07-01"))), (d("2027-01-01"), d("2027-01-01"), d("2027-07-01")));
    }
}

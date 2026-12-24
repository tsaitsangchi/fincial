//! 特徵工程：從 `Storage` 載入資料，在記憶體中計算特徵與標籤，匯出給模型訓練。
//!
//! 特徵只在這裡計算一次；訓練（Python）和之後的推論（Rust）都使用同一份結果，
//! 避免兩邊各寫一次造成不一致。

use std::io::{self, Write};

use chrono::NaiveDate;
use fincial_core::{FeatureSetInfo, FeatureValue};

pub mod ahead;
pub mod backtest;
pub mod decision;
pub mod fundamentals;
pub mod indicators;
pub mod lookback;
pub mod market;
pub mod next5;
pub mod ops;
pub mod panel;
pub mod risk;
pub mod stock;
pub mod train;
pub mod universe;

pub use market::{
    DEFAULT_HORIZON, FEATURE_SET, FEATURE_VERSION, FeatureTable, MarketInputs, market_features,
    market_labels,
};

impl FeatureTable {
    /// 轉成寫入資料庫的長格式（缺值不寫）。
    pub fn to_feature_values(&self) -> Vec<FeatureValue> {
        let mut out = Vec::new();
        for (i, date) in self.dates.iter().enumerate() {
            for (name, col) in &self.features {
                if let Some(value) = col[i] {
                    out.push(FeatureValue { date: *date, name: name.to_string(), value });
                }
            }
        }
        out
    }

    pub fn info(&self, name: &str, version: u32) -> FeatureSetInfo {
        FeatureSetInfo {
            name: name.to_string(),
            version,
            columns: self.features.iter().map(|(n, _)| n.to_string()).collect(),
            computed_at: None,
        }
    }

    /// 匯出 CSV：`date, 特徵..., fwd_ret_{N}, label_up`；缺值為空字串。
    pub fn write_csv(&self, mut w: impl Write) -> io::Result<()> {
        let names: Vec<&str> = self.features.iter().map(|(n, _)| *n).collect();
        writeln!(w, "date,{},fwd_ret_{},label_up", names.join(","), self.horizon)?;
        let labels = self.label_up();
        for (i, date) in self.dates.iter().enumerate() {
            write!(w, "{date}")?;
            for (_, col) in &self.features {
                write!(w, ",{}", fmt(col[i]))?;
            }
            write!(w, ",{}", fmt(self.forward_return[i]))?;
            match labels[i] {
                Some(l) => writeln!(w, ",{l}")?,
                None => writeln!(w, ",")?,
            }
        }
        Ok(())
    }

    /// 各特徵的覆蓋情況與標籤基準率。
    pub fn summary(&self) -> Summary {
        let labels: Vec<u8> = self.label_up().into_iter().flatten().collect();
        let coverage = self
            .features
            .iter()
            .map(|(name, col)| {
                let first = col.iter().position(Option::is_some).map(|i| self.dates[i]);
                let present = col.iter().filter(|x| x.is_some()).count();
                let since_first = first.map_or(0, |f| self.dates.iter().filter(|d| **d >= f).count());
                FeatureCoverage { name, first, present, since_first }
            })
            .collect();
        Summary {
            rows: self.dates.len(),
            first: self.dates.first().copied(),
            last: self.dates.last().copied(),
            labeled: labels.len(),
            up_ratio: labels.iter().map(|&l| f64::from(l)).sum::<f64>() / labels.len().max(1) as f64,
            coverage,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Summary {
    pub rows: usize,
    pub first: Option<NaiveDate>,
    pub last: Option<NaiveDate>,
    /// 有標籤的列數
    pub labeled: usize,
    /// 標籤為「多」的比例
    pub up_ratio: f64,
    pub coverage: Vec<FeatureCoverage>,
}

#[derive(Debug, Clone)]
pub struct FeatureCoverage {
    pub name: &'static str,
    /// 第一個有值的日期
    pub first: Option<NaiveDate>,
    /// 有值的列數
    pub present: usize,
    /// 從第一個有值日期起算的列數（用來看中間是否有缺漏）
    pub since_first: usize,
}

fn fmt(x: Option<f64>) -> String {
    x.map(|v| v.to_string()).unwrap_or_default()
}

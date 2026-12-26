//! 選擇權：到期時指數在每個履約價以上的機會（docs/preregistration/options_expiry.md，2026-12-24）。
//!
//! 市場價格本身就藏著一個機會分布（`Smile`，在 fincial_app::marketvol::options）；
//! 核心 AI 學它平常偏在哪裡、歪多少（[`Tilt`]，只有 10 個數字）。

use std::collections::BTreeMap;

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

pub use fincial_app::marketvol::options::*;

// ---------------------------------------------------------------- 核心 AI

/// 兩個機會的對數勝算各半
pub fn half(a: f64, b: f64) -> f64 {
    let g = |p: f64| { let p = p.clamp(0.002, 0.998); (p / (1.0 - p)).ln() };
    1.0 / (1.0 + (-0.5 * (g(a) + g(b))).exp())
}

/// 看的四個數字：市場的波動比實際的高多少、離到期幾天、離一年高點多遠、曲線有多斜
pub const N: usize = 4;

/// 學「市場價格平常偏在哪裡、歪多少」：位置 m、寬度 s，各是「固定的一個＋4 個數字」
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tilt {
    pub mean: [f64; N],
    pub sd: [f64; N],
    pub shift: [f64; N + 1],
    pub scale: [f64; N + 1],
    pub trained_through: String,
    pub expiries: usize,
}

/// 考試的九格
pub const GRID: [f64; 9] = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];

/// 一天、一個到期日的一筆
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub date: NaiveDate,
    pub expiry: NaiveDate,
    /// 還有幾個交易日
    pub days: usize,
    pub x: [f64; N],
    /// 到期時落在哪裡（[`Smile::place`]）
    pub u: f64,
    /// 照過去的經驗，九格各自以上的機會
    pub past: [f64; 9],
    /// 九格的買權、賣權：付的錢、到期拿回的錢（÷ forward）
    pub pay: [[f64; 4]; 9],
}

impl Tilt {
    fn ms(&self, x: &[f64; N]) -> (f64, f64) {
        let mut m = self.shift[0];
        let mut s = self.scale[0];
        for i in 0..N {
            let z = ((x[i] - self.mean[i]) / self.sd[i]).clamp(-3.0, 3.0);
            m += self.shift[i + 1] * z;
            s += self.scale[i + 1] * z;
        }
        (m, s.exp())
    }

    /// 到期時在位置 `u` 以上的機會
    pub fn above(&self, x: &[f64; N], u: f64) -> f64 {
        let (m, s) = self.ms(x);
        cdf((m - u) / s)
    }

    /// 每個到期日的重量一樣；不固定的數字往 0 縮 `shrink`
    pub fn learn(cases: &[Case], shrink: f64) -> Self {
        let mut n: BTreeMap<NaiveDate, f64> = BTreeMap::new();
        cases.iter().for_each(|c| *n.entry(c.expiry).or_default() += 1.0);
        let total = n.len().max(1) as f64;
        let w: Vec<f64> = cases.iter().map(|c| 1.0 / n[&c.expiry] / total).collect();
        let mut t = Self { mean: [0.0; N], sd: [1.0; N], shift: [0.0; N + 1], scale: [0.0; N + 1], trained_through: cases.iter().map(|c| c.expiry).max().map_or(String::new(), |d| d.to_string()), expiries: n.len() };
        for i in 0..N {
            t.mean[i] = cases.iter().zip(&w).map(|(c, w)| c.x[i] * w).sum();
            t.sd[i] = cases.iter().zip(&w).map(|(c, w)| (c.x[i] - t.mean[i]).powi(2) * w).sum::<f64>().sqrt().max(1e-9);
        }
        let (mut v1, mut v2) = ([0.0f64; 2 * (N + 1)], [0.0f64; 2 * (N + 1)]);
        for step in 1..=600 {
            let mut g = [0.0f64; 2 * (N + 1)];
            for (c, w) in cases.iter().zip(&w) {
                let (m, s) = t.ms(&c.x);
                let (mut dm, mut ds) = (0.0, 0.0);
                for u in GRID {
                    let z = (m - u) / s;
                    let p = cdf(z).clamp(1e-9, 1.0 - 1e-9);
                    let d = (p - f64::from(u8::from(c.u > u))) / (p * (1.0 - p)) * phi(z);
                    dm += d / s;
                    ds -= d * z;
                }
                for i in 0..=N {
                    let z = if i == 0 { 1.0 } else { ((c.x[i - 1] - t.mean[i - 1]) / t.sd[i - 1]).clamp(-3.0, 3.0) };
                    g[i] += w * dm / 9.0 * z;
                    g[N + 1 + i] += w * ds / 9.0 * z;
                }
            }
            for i in 0..2 * (N + 1) {
                let th = if i <= N { &mut t.shift[i] } else { &mut t.scale[i - N - 1] };
                if i != 0 && i != N + 1 {
                    g[i] += 2.0 * shrink * *th;
                }
                v1[i] = 0.9 * v1[i] + 0.1 * g[i];
                v2[i] = 0.999 * v2[i] + 0.001 * g[i] * g[i];
                let k = f64::from(step);
                *th -= 0.01 * (v1[i] / (1.0 - 0.9f64.powf(k))) / ((v2[i] / (1.0 - 0.999f64.powf(k))).sqrt() + 1e-9);
            }
        }
        t
    }
}

/// 每天的波動：最近 5、20、60 天平均的變異數，再取平均開根號（一個交易日）
pub fn swing(ret: &[f64]) -> Option<f64> {
    let v = |n: usize| (ret.len() >= n).then(|| ret[ret.len() - n..].iter().map(|r| r * r).sum::<f64>() / n as f64);
    Some(((v(5)? + v(20)? + v(60)?) / 3.0).sqrt()).filter(|x| *x > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_a_known_tilt() {
        // 做一批「真的比價格窄兩成、高 0.2」的例子，學回來要差不多
        let mut r = fincial_nn::Rng::new(7);
        let day: NaiveDate = "2020-01-01".parse().unwrap();
        let cases: Vec<Case> = (0..3000).map(|i| Case { date: day, expiry: day + chrono::Days::new(i), days: 5, x: [r.normal(), r.normal(), r.normal(), r.normal()], u: 0.2 + 0.8 * r.normal(), past: [0.5; 9], pay: [[0.0; 4]; 9] }).collect();
        let t = Tilt::learn(&cases, 0.001);
        assert!((t.shift[0] - 0.2).abs() < 0.05 && (t.scale[0].exp() - 0.8).abs() < 0.05, "{t:?}");
        assert!(t.above(&[0.0; 4], -1.0) > t.above(&[0.0; 4], 0.0));
    }
}

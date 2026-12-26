//! 大盤一個月後會落在哪裡：照「過去說這個數字的時候，後來實際走了幾倍」換算成範圍，不假設漲跌對稱。
//! 規則：docs/preregistration/market_range.md

use serde::{Deserialize, Serialize};

use super::{DAYS, YEAR};

/// 第幾百分位：八成的範圍是頭尾兩個，一半的範圍是中間兩個
pub const PARTS: [f64; 4] = [0.10, 0.25, 0.75, 0.90];
/// 對稱的鐘形在這四個百分位的倍數（以前的做法，比較用）
pub const BELL: [f64; 4] = [-1.281_551_565_544_600_4, -0.674_489_750_196_081_7, 0.674_489_750_196_081_7, 1.281_551_565_544_600_4];
/// 最少要幾天的答案才換算
const FEWEST: usize = 500;

/// 一年的波動換成 20 個交易日的
pub fn month(vol: f64) -> f64 {
    vol * (DAYS as f64 / YEAR).sqrt()
}

/// 四個百分位各是「說的波動」的幾倍
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Times {
    pub times: [f64; 4],
    /// 用幾天的答案算的
    pub days: usize,
}

/// 由小到大的 `v` 的第 `p` 百分位（兩筆之間照比例）
fn at(v: &[f64], p: f64) -> f64 {
    let k = p * (v.len() - 1) as f64;
    let (a, b) = (v[k.floor() as usize], v[k.ceil() as usize]);
    a + (b - a) * k.fract()
}

impl Times {
    /// `past`：（那天說的一年波動，之後 20 天的漲跌取對數）
    pub fn learn(past: impl Iterator<Item = (f64, f64)>) -> Option<Self> {
        let mut z: Vec<f64> = past.map(|(vol, y)| y / month(vol)).collect();
        z.sort_by(f64::total_cmp);
        (z.len() >= FEWEST).then(|| Self { times: PARTS.map(|p| at(&z, p)), days: z.len() })
    }

    /// 說的波動是 `vol` 時，四個百分位的漲跌（取對數）
    pub fn at(&self, vol: f64) -> [f64; 4] {
        self.times.map(|k| k * month(vol))
    }
}

/// 分位數的標準損失，四個平均
pub fn loss(q: &[f64; 4], y: f64) -> f64 {
    q.iter().zip(PARTS).map(|(q, p)| if y >= *q { p * (y - q) } else { (1.0 - p) * (q - y) }).sum::<f64>() / 4.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn learns_the_multiples_and_covers_what_it_says() {
        let mut r = fincial_nn::Rng::new(5);
        // 真的走的是說的 1.4 倍、平均往上 0.3 倍：學得回來，八成就裝得到八成
        let mut one = |vol: f64| (vol, month(vol) * (0.3 + 1.4 * r.normal()));
        let past: Vec<(f64, f64)> = (0..4000).map(|i| one(0.1 + 0.05 * f64::from(i % 5))).collect();
        let t = Times::learn(past.into_iter()).unwrap();
        for (k, b) in t.times.iter().zip(BELL) {
            assert!((k - (0.3 + 1.4 * b)).abs() < 0.1, "{:?}", t.times);
        }
        let test: Vec<(f64, f64)> = (0..4000).map(|_| one(0.2)).collect();
        let cover = |a: usize, b: usize| test.iter().filter(|(v, y)| (t.at(*v)[a]..=t.at(*v)[b]).contains(y)).count() as f64 / 4000.0;
        assert!((cover(0, 3) - 0.8).abs() < 0.03 && (cover(1, 2) - 0.5).abs() < 0.03);
        let mean = |f: &dyn Fn(f64) -> [f64; 4]| test.iter().map(|(v, y)| loss(&f(*v), *y)).sum::<f64>() / 4000.0;
        assert!(mean(&|v| t.at(v)) < mean(&|v| BELL.map(|b| b * month(v))), "刻度對的誤差比較小");
        assert!(Times::learn((0..FEWEST - 1).map(|_| (0.2, 0.0))).is_none(), "太少不換算");
    }

    #[test]
    fn percentiles_between_two_points() {
        assert_eq!((at(&[1.0, 2.0, 3.0], 0.5), at(&[1.0, 2.0, 3.0], 0.75), at(&[1.0, 2.0], 1.0)), (2.0, 2.5, 2.0));
        // 說 0、實際 +1：第 90 百分位罰 0.9，第 10 罰 0.1
        assert!((loss(&[0.0; 4], 1.0) - 0.5).abs() < 1e-12 && (loss(&[1.0; 4], 0.0) - 0.5).abs() < 1e-12);
    }
}

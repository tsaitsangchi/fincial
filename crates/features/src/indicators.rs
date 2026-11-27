//! 技術指標（台股常用參數）。全部只用當天以前的資料。
//!
//! 遞迴型指標（EMA、RSI、KD）從第一個有效值開始累積；中間遇到缺值時保留狀態、
//! 該日輸出 `None`。

use crate::ops::{self, Col};

/// 指數移動平均，α = 2 / (n + 1)，以第一個有效值為起點。
pub fn ema(v: &[Option<f64>], n: usize) -> Col {
    let alpha = 2.0 / (n as f64 + 1.0);
    let mut state: Option<f64> = None;
    v.iter()
        .map(|x| {
            let x = (*x)?;
            let s = state.map_or(x, |s| s + alpha * (x - s));
            state = Some(s);
            Some(s)
        })
        .collect()
}

/// Wilder RSI：以前 n 期漲跌的平均為起點，之後以 1/n 平滑。範圍 0–100。
pub fn rsi(close: &[Option<f64>], n: usize) -> Col {
    let mut out = vec![None; close.len()];
    let (mut avg_gain, mut avg_loss) = (0.0, 0.0);
    let (mut count, mut prev) = (0usize, None::<f64>);
    for (i, c) in close.iter().enumerate() {
        let Some(c) = *c else { continue };
        if let Some(p) = prev {
            let ch = c - p;
            let (g, l) = (ch.max(0.0), (-ch).max(0.0));
            count += 1;
            if count <= n {
                avg_gain += g / n as f64;
                avg_loss += l / n as f64;
            } else {
                avg_gain = (avg_gain * (n as f64 - 1.0) + g) / n as f64;
                avg_loss = (avg_loss * (n as f64 - 1.0) + l) / n as f64;
            }
            if count >= n {
                let total = avg_gain + avg_loss;
                out[i] = Some(if total > 0.0 { 100.0 * avg_gain / total } else { 50.0 });
            }
        }
        prev = Some(c);
    }
    out
}

/// KD 隨機指標（台股慣例）：RSV = (C − n 日最低) / (n 日最高 − n 日最低) × 100，
/// K = 2/3 × 前日 K + 1/3 × RSV，D = 2/3 × 前日 D + 1/3 × K，K、D 起始值 50。
pub fn kd(high: &[Option<f64>], low: &[Option<f64>], close: &[Option<f64>], n: usize) -> (Col, Col) {
    let hh = ops::rolling(high, n, ops::max);
    let ll = ops::rolling(low, n, |xs| xs.iter().copied().fold(f64::INFINITY, f64::min));
    let (mut k, mut d) = (50.0, 50.0);
    let mut out_k = vec![None; close.len()];
    let mut out_d = vec![None; close.len()];
    for i in 0..close.len() {
        let (Some(h), Some(l), Some(c)) = (hh[i], ll[i], close[i]) else { continue };
        let rsv = if h > l { (c - l) / (h - l) * 100.0 } else { 50.0 };
        k = k * 2.0 / 3.0 + rsv / 3.0;
        d = d * 2.0 / 3.0 + k / 3.0;
        out_k[i] = Some(k);
        out_d[i] = Some(d);
    }
    (out_k, out_d)
}

/// MACD 柱狀體（DIF − 訊號線），除以收盤價後乘 100，讓不同價位的股票可以比較。
pub fn macd_hist(close: &[Option<f64>], fast: usize, slow: usize, signal: usize) -> Col {
    let dif = ops::zip_with(&ema(close, fast), &ema(close, slow), |a, b| a - b);
    let sig = ema(&dif, signal);
    let hist = ops::zip_with(&dif, &sig, |a, b| a - b);
    ops::zip_with(&hist, close, |h, c| h / c * 100.0)
}

/// 布林通道 %B：(C − 下軌) / (上軌 − 下軌)，上下軌 = n 日均線 ± k 倍標準差（母體）。
pub fn bollinger_b(close: &[Option<f64>], n: usize, k: f64) -> Col {
    let ma = ops::rolling(close, n, ops::mean);
    let sd = ops::rolling(close, n, |xs| {
        let m = ops::mean(xs);
        (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / xs.len() as f64).sqrt()
    });
    (0..close.len())
        .map(|i| {
            let (c, m, s) = (close[i]?, ma[i]?, sd[i]?);
            (s > 0.0).then(|| (c - (m - k * s)) / (2.0 * k * s))
        })
        .collect()
}

/// 威廉指標 %R：(n 日最高 − C) / (n 日最高 − n 日最低) × −100，範圍 −100–0。
pub fn williams_r(high: &[Option<f64>], low: &[Option<f64>], close: &[Option<f64>], n: usize) -> Col {
    let hh = ops::rolling(high, n, ops::max);
    let ll = ops::rolling(low, n, |xs| xs.iter().copied().fold(f64::INFINITY, f64::min));
    (0..close.len())
        .map(|i| {
            let (h, l, c) = (hh[i]?, ll[i]?, close[i]?);
            Some(if h > l { (h - c) / (h - l) * -100.0 } else { -50.0 })
        })
        .collect()
}

/// 一組多時間尺度的技術指標（欄位名稱以 `ta_` 開頭）。
pub fn indicator_set(high: &[Option<f64>], low: &[Option<f64>], close: &[Option<f64>]) -> Vec<(&'static str, Col)> {
    let (k9, d9) = kd(high, low, close, 9);
    let (k40, d40) = kd(high, low, close, 40);
    vec![
        ("ta_rsi_6", rsi(close, 6)),
        ("ta_rsi_12", rsi(close, 12)),
        ("ta_rsi_20", rsi(close, 20)),
        ("ta_rsi_40", rsi(close, 40)),
        ("ta_k_9", k9.clone()),
        ("ta_d_9", d9.clone()),
        ("ta_kd_diff_9", ops::zip_with(&k9, &d9, |k, d| k - d)),
        ("ta_k_40", k40.clone()),
        ("ta_kd_diff_40", ops::zip_with(&k40, &d40, |k, d| k - d)),
        ("ta_macd_hist", macd_hist(close, 12, 26, 9)),
        ("ta_boll_b_20", bollinger_b(close, 20, 2.0)),
        ("ta_boll_b_60", bollinger_b(close, 60, 2.0)),
        ("ta_willr_14", williams_r(high, low, close, 14)),
    ]
}

/// `indicator_set` 的欄位名稱（順序固定）。
pub const INDICATOR_NAMES: &[&str] = &[
    "ta_rsi_6", "ta_rsi_12", "ta_rsi_20", "ta_rsi_40", "ta_k_9", "ta_d_9", "ta_kd_diff_9", "ta_k_40",
    "ta_kd_diff_40", "ta_macd_hist", "ta_boll_b_20", "ta_boll_b_60", "ta_willr_14",
];

#[cfg(test)]
mod tests {
    use super::*;

    fn s(v: &[f64]) -> Col {
        v.iter().map(|x| Some(*x)).collect()
    }

    fn close_to(a: Option<f64>, b: f64) {
        let a = a.expect("應有值");
        assert!((a - b).abs() < 1e-9, "{a} vs {b}");
    }

    #[test]
    fn rsi_extremes_and_hand_value() {
        let up = s(&(0..20).map(f64::from).collect::<Vec<_>>());
        close_to(rsi(&up, 6)[19], 100.0);
        let down = s(&(0..20).map(|i| -f64::from(i)).collect::<Vec<_>>());
        close_to(rsi(&down, 6)[19], 0.0);
        // 漲跌交替 +1/−1：前 2 期平均漲 0.5、跌 0.5 → 50
        let alt = s(&[10.0, 11.0, 10.0, 11.0, 10.0]);
        let r = rsi(&alt, 2);
        assert_eq!(r[1], None);
        close_to(r[2], 50.0);
        // 下一期 +1：漲 (0.5·1 + 1)/2 = 0.75，跌 0.25 → 75
        close_to(r[3], 75.0);
    }

    #[test]
    fn kd_follows_taiwan_formula() {
        let h = s(&[10.0, 12.0, 11.0, 13.0]);
        let l = s(&[8.0, 9.0, 9.0, 10.0]);
        let c = s(&[9.0, 11.0, 10.0, 12.0]);
        let (k, d) = kd(&h, &l, &c, 3);
        assert_eq!(k[1], None, "視窗未滿");
        // 第 3 天：最高 12、最低 8，RSV = (10 − 8) / 4 × 100 = 50 → K = 50、D = 50
        close_to(k[2], 50.0);
        close_to(d[2], 50.0);
        // 第 4 天：最高 13、最低 9，RSV = 75 → K = 2/3·50 + 1/3·75，D = 2/3·50 + 1/3·K
        let k4 = 50.0 * 2.0 / 3.0 + 75.0 / 3.0;
        close_to(k[3], k4);
        close_to(d[3], 50.0 * 2.0 / 3.0 + k4 / 3.0);
    }

    #[test]
    fn bollinger_and_williams() {
        let c = s(&[1.0, 2.0, 3.0]);
        // 均線 2、母體標準差 √(2/3)；收在 3 → %B = (3 − (2 − 2σ)) / 4σ
        let sd = (2.0f64 / 3.0).sqrt();
        close_to(bollinger_b(&c, 3, 2.0)[2], (1.0 + 2.0 * sd) / (4.0 * sd));
        let h = s(&[5.0, 6.0, 7.0]);
        let l = s(&[1.0, 2.0, 3.0]);
        close_to(williams_r(&h, &l, &s(&[2.0, 4.0, 4.0]), 3)[2], (7.0 - 4.0) / 6.0 * -100.0);
    }

    #[test]
    fn ema_skips_gaps_without_resetting() {
        let v = vec![Some(10.0), None, Some(20.0)];
        let e = ema(&v, 3); // α = 0.5
        assert_eq!(e, vec![Some(10.0), None, Some(15.0)]);
    }
}

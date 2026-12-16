//! Black-Scholes、Delta、隱含波動率（ml/warrants.py 的 bs、bs_vec、delta、implied）。
//! 運算的順序和 Python 相同（norm.cdf 是 scipy 的 ndtr，stockturn::pd::ndtr 和它逐位相同），結果一模一樣。

use crate::stockturn::pd::ndtr;

/// 無風險利率
pub const R: f64 = 0.015;

/// Python 的 max(a, b)：b 比較大才回傳 b（NaN 時回傳 a）
fn py_max(a: f64, b: f64) -> f64 {
    if b > a { b } else { a }
}

/// 一股標的對應的權證價值（T 年、波動 s）
pub fn bs(s: f64, k: f64, t: f64, sig: f64, call: bool) -> f64 {
    if t <= 0.0 || sig <= 0.0 {
        return if call { py_max(s - k, 0.0) } else { py_max(k - s, 0.0) };
    }
    let v = sig * t.sqrt();
    let d1 = ((s / k).ln() + (R + sig * sig / 2.0) * t) / v;
    let d2 = d1 - v;
    if call {
        s * ndtr(d1) - k * (-R * t).exp() * ndtr(d2)
    } else {
        k * (-R * t).exp() * ndtr(-d2) - s * ndtr(-d1)
    }
}

/// bs_vec：每個股價各算一次（np.maximum：NaN 會留著）
pub fn bs_vec(s: &[f64], k: f64, t: f64, sig: f64, call: bool) -> Vec<f64> {
    if t <= 0.0 || sig <= 0.0 {
        return s
            .iter()
            .map(|&x| {
                let v = if call { x - k } else { k - x };
                if v.is_nan() { v } else { v.max(0.0) }
            })
            .collect();
    }
    let v = sig * t.sqrt();
    let drift = (R + sig * sig / 2.0) * t;
    let disc = k * (-R * t).exp();
    s.iter()
        .map(|&x| {
            let d1 = ((x / k).ln() + drift) / v;
            let d2 = d1 - v;
            if call { x * ndtr(d1) - disc * ndtr(d2) } else { disc * ndtr(-d2) - x * ndtr(-d1) }
        })
        .collect()
}

/// 股價漲 1 元時權證（每股）價值的變化
pub fn delta(s: f64, k: f64, t: f64, sig: f64, call: bool) -> f64 {
    if t <= 0.0 || sig <= 0.0 {
        return if call { f64::from(u8::from(s > k)) } else { -f64::from(u8::from(s < k)) };
    }
    let d1 = ((s / k).ln() + (R + sig * sig / 2.0) * t) / (sig * t.sqrt());
    if call { ndtr(d1) } else { ndtr(d1) - 1.0 }
}

/// 隱含波動率：在 0.01～6 之間找讓 bs 等於價格的波動（scipy brentq，預設的容許誤差）；找不到是 NaN
pub fn implied(price: f64, s: f64, k: f64, t: f64, call: bool) -> f64 {
    let f = |sig: f64| bs(s, k, t, sig, call) - price;
    if !(f(0.01) < 0.0 && 0.0 < f(6.0)) {
        return f64::NAN;
    }
    brentq(f, 0.01, 6.0, 2e-12, 4.0 * f64::EPSILON, 100)
}

/// scipy/optimize/Zeros/brentq.c（逐行照抄）。函數值是 NaN 時 scipy 報 ValueError（implied 當成 NaN）；
/// 100 次還沒收斂時 scipy 報 RuntimeError，這裡回傳 NaN
pub fn brentq(f: impl Fn(f64) -> f64, xa: f64, xb: f64, xtol: f64, rtol: f64, iter: usize) -> f64 {
    let (mut xpre, mut xcur) = (xa, xb);
    let (mut xblk, mut fblk, mut spre, mut scur) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let mut fpre = f(xpre);
    let mut fcur = f(xcur);
    if fpre.is_nan() || fcur.is_nan() {
        return f64::NAN;
    }
    if fpre == 0.0 {
        return xpre;
    }
    if fcur == 0.0 {
        return xcur;
    }
    if fpre.is_sign_negative() == fcur.is_sign_negative() {
        return f64::NAN;
    }
    for _ in 0..iter {
        if fpre != 0.0 && fcur != 0.0 && fpre.is_sign_negative() != fcur.is_sign_negative() {
            xblk = xpre;
            fblk = fpre;
            spre = xcur - xpre;
            scur = spre;
        }
        if fblk.abs() < fcur.abs() {
            xpre = xcur;
            xcur = xblk;
            xblk = xpre;
            fpre = fcur;
            fcur = fblk;
            fblk = fpre;
        }
        let delta = (xtol + rtol * xcur.abs()) / 2.0;
        let sbis = (xblk - xcur) / 2.0;
        if fcur == 0.0 || sbis.abs() < delta {
            return xcur;
        }
        if spre.abs() > delta && fcur.abs() < fpre.abs() {
            let stry = if xpre == xblk {
                -fcur * (xcur - xpre) / (fcur - fpre)
            } else {
                let dpre = (fpre - fcur) / (xpre - xcur);
                let dblk = (fblk - fcur) / (xblk - xcur);
                -fcur * (fblk * dblk - fpre * dpre) / (dblk * dpre * (fblk - fpre))
            };
            let lim = { let a = spre.abs(); let b = 3.0 * sbis.abs() - delta; if a < b { a } else { b } };
            if 2.0 * stry.abs() < lim {
                spre = scur;
                scur = stry;
            } else {
                spre = sbis;
                scur = sbis;
            }
        } else {
            spre = sbis;
            scur = sbis;
        }
        xpre = xcur;
        fpre = fcur;
        if scur.abs() > delta {
            xcur += scur;
        } else {
            xcur += if sbis > 0.0 { delta } else { -delta };
        }
        fcur = f(xcur);
        if fcur.is_nan() {
            return f64::NAN;
        }
    }
    f64::NAN
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn implied_vol_gives_back_the_price() {
        for &(s, k, t, call) in &[(100.0, 95.0, 0.4, true), (100.0, 110.0, 0.25, false), (52.3, 60.0, 1.2, true)] {
            for &sig in &[0.15, 0.4, 1.1] {
                let p = bs(s, k, t, sig, call);
                let iv = implied(p, s, k, t, call);
                assert!((iv - sig).abs() < 1e-9, "{s} {k} {t} {call} {sig} → {iv}");
            }
        }
        assert!(implied(1e9, 100.0, 100.0, 0.5, true).is_nan(), "比最高的波動還貴：NaN");
        assert!(implied(0.0, 100.0, 100.0, 0.5, true).is_nan(), "比最低的波動還便宜：NaN");
    }

    #[test]
    fn delta_signs() {
        assert!(delta(100.0, 100.0, 0.5, 0.3, true) > 0.5);
        assert!(delta(100.0, 100.0, 0.5, 0.3, false) < 0.0);
        assert_eq!(delta(120.0, 100.0, 0.0, 0.3, true), 1.0);
        assert_eq!(delta(80.0, 100.0, 0.0, 0.3, false), -1.0);
    }
}

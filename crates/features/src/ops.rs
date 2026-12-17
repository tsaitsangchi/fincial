//! 欄位運算：日期對齊與滾動計算。
//!
//! 欄位以 `Vec<Option<f64>>` 表示，`None` 代表資料不足或缺值。所有滾動運算
//! 只往回看；視窗內任一值缺漏時結果為 `None`，避免用不完整的資料產生特徵。

use chrono::NaiveDate;

pub type Col = Vec<Option<f64>>;
pub type Points = [(NaiveDate, f64)];

/// 只取日期完全相同的值（台股本身的序列）。
pub fn align_exact(calendar: &[NaiveDate], s: &Points) -> Col {
    calendar
        .iter()
        .map(|d| s.binary_search_by_key(d, |p| p.0).ok().map(|i| s[i].1))
        .collect()
}

/// 取「最近一筆」已知的值。`strict` 時只用日期早於當天的資料（美股：台股 t 日
/// 收盤時只知道美股 t−1 日以前的收盤）。距離超過 `max_gap_days` 視為缺值。
pub fn align_asof(calendar: &[NaiveDate], s: &Points, strict: bool, max_gap_days: i64) -> Col {
    let mut out = Vec::with_capacity(calendar.len());
    let mut j = 0; // s[..j] 為可用的點
    for d in calendar {
        while j < s.len() && (if strict { s[j].0 < *d } else { s[j].0 <= *d }) {
            j += 1;
        }
        out.push(match j.checked_sub(1).map(|k| s[k]) {
            Some((date, v)) if (*d - date).num_days() <= max_gap_days => Some(v),
            _ => None,
        });
    }
    out
}

/// 在序列自己的交易日上計算 n 期報酬（例如美股 5 日報酬要用美股的 5 個交易日）。
pub fn native_pct_change(s: &Points, n: usize) -> Vec<(NaiveDate, f64)> {
    (n..s.len()).filter_map(|i| ratio(s[i].1, s[i - n].1).map(|r| (s[i].0, r - 1.0))).collect()
}

fn ratio(a: f64, b: f64) -> Option<f64> {
    (b != 0.0 && a.is_finite() && b.is_finite()).then(|| a / b)
}

/// v[t] / v[t−n] − 1
pub fn pct_change(v: &[Option<f64>], n: usize) -> Col {
    (0..v.len())
        .map(|t| match (t.checked_sub(n).and_then(|k| v[k]), v[t]) {
            (Some(prev), Some(cur)) => ratio(cur, prev).map(|r| r - 1.0),
            _ => None,
        })
        .collect()
}

/// v[t] − v[t−n]
pub fn diff(v: &[Option<f64>], n: usize) -> Col {
    (0..v.len())
        .map(|t| match (t.checked_sub(n).and_then(|k| v[k]), v[t]) {
            (Some(prev), Some(cur)) => Some(cur - prev),
            _ => None,
        })
        .collect()
}

/// ln(v[t] / v[t−1])
pub fn log_returns(v: &[Option<f64>]) -> Col {
    pct_change(v, 1).into_iter().map(|r| r.filter(|r| *r > -1.0).map(f64::ln_1p)).collect()
}

/// 對包含 t 在內、往回 n 筆的視窗套用 `f`；視窗不滿或有缺值時為 `None`。
pub fn rolling(v: &[Option<f64>], n: usize, f: impl Fn(&[f64]) -> f64) -> Col {
    let mut buf = Vec::with_capacity(n);
    (0..v.len())
        .map(|t| {
            if n == 0 || t + 1 < n {
                return None;
            }
            buf.clear();
            for x in &v[t + 1 - n..=t] {
                buf.push((*x)?);
            }
            Some(f(&buf))
        })
        .collect()
}

pub fn mean(xs: &[f64]) -> f64 {
    xs.iter().sum::<f64>() / xs.len() as f64
}

pub fn sum(xs: &[f64]) -> f64 {
    xs.iter().sum()
}

pub fn max(xs: &[f64]) -> f64 {
    xs.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

/// 樣本標準差（n − 1）。
pub fn std(xs: &[f64]) -> f64 {
    if xs.len() < 2 {
        return f64::NAN;
    }
    let m = mean(xs);
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64).sqrt()
}

/// 逐列合併兩欄；任一為 `None` 或結果非有限值時為 `None`。
pub fn zip_with(a: &[Option<f64>], b: &[Option<f64>], f: impl Fn(f64, f64) -> f64) -> Col {
    a.iter()
        .zip(b)
        .map(|(x, y)| match (x, y) {
            (Some(x), Some(y)) => Some(f(*x, *y)).filter(|r| r.is_finite()),
            _ => None,
        })
        .collect()
}

pub fn map(a: &[Option<f64>], f: impl Fn(f64) -> f64) -> Col {
    a.iter().map(|x| x.map(&f).filter(|r| r.is_finite())).collect()
}

/// 往前填補：缺值沿用最近一個已知值（只用過去的值）。第一個值之前仍為 `None`。
pub fn ffill(v: &[Option<f64>]) -> Col {
    let mut last = None;
    v.iter().map(|x| {
        if x.is_some() {
            last = *x;
        }
        last
    }).collect()
}

/// 第一個值出現之後的缺值補 0（例如停牌日的成交量）。
pub fn zero_fill_after_start(v: &[Option<f64>]) -> Col {
    let mut started = false;
    v.iter().map(|x| {
        started |= x.is_some();
        if started { Some(x.unwrap_or(0.0)) } else { None }
    }).collect()
}

/// 和 [`zero_fill_after_start`] 一樣，但最後一筆資料以後不補 0（還沒抓的日子不知道；2026-12-17 當沖改成一週抓一次）
pub fn zero_fill_between(v: &[Option<f64>]) -> Col {
    let last = v.iter().rposition(Option::is_some);
    let mut out = zero_fill_after_start(v);
    if let Some(l) = last {
        for x in out.iter_mut().skip(l + 1) {
            *x = None;
        }
    }
    out
}

/// v / 移動平均(n) − 1
pub fn gap_to_ma(v: &[Option<f64>], n: usize) -> Col {
    zip_with(v, &rolling(v, n, mean), |x, m| x / m - 1.0)
}

/// 視窗加總的比值，例如 n 日外資淨買超 / n 日成交金額。
pub fn rolling_ratio(num: &[Option<f64>], den: &[Option<f64>], n: usize) -> Col {
    zip_with(&rolling(num, n, sum), &rolling(den, n, sum), |a, b| a / b)
}

#[cfg(test)]
mod tests {
    #[test]
    fn zero_fill_between_stops_after_the_last_value() {
        let v = [None, Some(2.0), None, Some(3.0), None, None];
        assert_eq!(zero_fill_after_start(&v), vec![None, Some(2.0), Some(0.0), Some(3.0), Some(0.0), Some(0.0)]);
        assert_eq!(zero_fill_between(&v), vec![None, Some(2.0), Some(0.0), Some(3.0), None, None]);
        assert_eq!(zero_fill_between(&[None, None]), vec![None, None]);
    }

    use super::*;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    fn close(a: &Col, b: &[Option<f64>]) {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b) {
            match (x, y) {
                (Some(x), Some(y)) => assert!((x - y).abs() < 1e-12, "{x} vs {y}"),
                _ => assert_eq!(x.is_some(), y.is_some(), "{a:?} vs {b:?}"),
            }
        }
    }

    #[test]
    fn asof_respects_strictness_and_gap() {
        let cal = [d("2026-11-23"), d("2026-11-24"), d("2026-12-10")];
        let s = [(d("2026-11-20"), 1.0), (d("2026-11-23"), 2.0), (d("2026-11-24"), 3.0)];
        // 台股當天可用
        assert_eq!(align_asof(&cal, &s, false, 7), vec![Some(2.0), Some(3.0), None]);
        // 美股只能用前一天以前的
        assert_eq!(align_asof(&cal, &s, true, 7), vec![Some(1.0), Some(2.0), None]);
        assert_eq!(align_exact(&cal, &s), vec![Some(2.0), Some(3.0), None]);
    }

    #[test]
    fn rolling_requires_full_window_without_gaps() {
        let v = vec![Some(1.0), Some(2.0), Some(3.0), None, Some(5.0), Some(6.0), Some(7.0)];
        close(&rolling(&v, 3, mean), &[None, None, Some(2.0), None, None, None, Some(6.0)]);
        close(&pct_change(&v, 2), &[None, None, Some(2.0), None, Some(5.0 / 3.0 - 1.0), None, Some(0.4)]);
        close(&diff(&v, 1), &[None, Some(1.0), Some(1.0), None, None, Some(1.0), Some(1.0)]);
    }

    #[test]
    fn std_and_gap() {
        assert!((std(&[2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]) - 2.138089935299395).abs() < 1e-12);
        let v = vec![Some(10.0), Some(20.0), Some(30.0)];
        close(&gap_to_ma(&v, 3), &[None, None, Some(0.5)]);
    }

    #[test]
    fn fills_only_use_past_values() {
        let v = vec![None, Some(1.0), None, Some(3.0), None];
        assert_eq!(ffill(&v), vec![None, Some(1.0), Some(1.0), Some(3.0), Some(3.0)]);
        assert_eq!(zero_fill_after_start(&v), vec![None, Some(1.0), Some(0.0), Some(3.0), Some(0.0)]);
    }

    #[test]
    fn native_change_uses_source_calendar() {
        let s = [(d("2026-11-20"), 100.0), (d("2026-11-23"), 110.0), (d("2026-11-24"), 99.0)];
        let r = native_pct_change(&s, 1);
        assert_eq!(r[0].0, d("2026-11-23"));
        assert!((r[0].1 - 0.1).abs() < 1e-12);
        assert!((r[1].1 + 0.1).abs() < 1e-12);
    }
}

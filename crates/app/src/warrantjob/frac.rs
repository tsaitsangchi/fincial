//! Python 的 Fraction(x).limit_denominator(n)（只給正的、有限的 x；權證組合的張數比用）

/// x 的分子、分母（float.as_integer_ratio：約到最簡；分母是 2 的次方）。太大或太小時是 None
fn as_integer_ratio(x: f64) -> Option<(u128, u128)> {
    if !(x.is_finite() && x > 0.0) {
        return None;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);
    let (m, e) = if exp == 0 { (frac, -1074) } else { (frac | (1u64 << 52), exp - 1075) };
    if e >= 0 {
        return if e > 70 { None } else { Some((u128::from(m) << e, 1)) };
    }
    let tz = m.trailing_zeros().min((-e) as u32);
    let (m, e) = (m >> tz, e + tz as i32);
    if -e > 126 {
        return None;
    }
    Some((u128::from(m), 1u128 << (-e)))
}

/// 最接近 x、分母不超過 max_den 的分數（分子, 分母）。x ≤ 0、太大或太小時是 None
pub fn limit_denominator(x: f64, max_den: u128) -> Option<(u128, u128)> {
    let (n0, d0) = as_integer_ratio(x)?;
    if d0 <= max_den {
        return Some((n0, d0));
    }
    let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
    let (mut n, mut d) = (n0, d0);
    loop {
        let a = n / d;
        let q2 = q0.checked_add(a.checked_mul(q1)?)?;
        if q2 > max_den {
            break;
        }
        let p2 = p0.checked_add(a.checked_mul(p1)?)?;
        (p0, q0, p1, q1) = (p1, q1, p2, q2);
        (n, d) = (d, n - a * d);
    }
    let k = (max_den - q0) / q1;
    // 2*d*(q0+k*q1) <= 原本的分母時取 p1/q1；乘起來超過 u128 一定比較大
    let lhs = d.checked_mul(2).and_then(|v| v.checked_mul(q0 + k * q1));
    if lhs.is_some_and(|v| v <= d0) { Some((p1, q1)) } else { Some((p0 + k * p1, q0 + k * q1)) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_as_python() {
        // Python：Fraction(x).limit_denominator(10)
        let cases = [
            (0.5, (1, 2)),
            (1.0 / 3.0, (1, 3)),
            (0.7142857142857143, (5, 7)),
            (std::f64::consts::PI, (22, 7)),
            (1.37, (11, 8)),
            (2.95, (3, 1)), // 2.95 的二進位比 2.95 大一點，離 3 比較近
            (0.04, (0, 1)),
            (0.051, (1, 10)),
            (7.0, (7, 1)),
            (123.456, (1111, 9)),
        ];
        for (x, want) in cases {
            assert_eq!(limit_denominator(x, 10), Some(want), "{x}");
        }
        assert_eq!(limit_denominator(0.0, 10), None);
    }
}

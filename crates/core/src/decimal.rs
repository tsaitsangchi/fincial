//! `f64` 與 `Decimal` 之間的精確轉換。
//!
//! 資料來源（JSON）與 SQLite 都以浮點數存價格。Rust 的 `f64` Display 會輸出
//! 「能還原成同一個 f64 的最短十進位字串」，所以經由字串轉換，`12.35` 會得到
//! 精確的 `Decimal` 12.35，而不是 12.3499999…。

use std::str::FromStr;

use rust_decimal::Decimal;

/// `f64` → `Decimal`。NaN、無限大或超出範圍時回傳 `None`。
pub fn from_f64(x: f64) -> Option<Decimal> {
    if !x.is_finite() {
        return None;
    }
    Decimal::from_str(&x.to_string()).ok().map(|d| d.normalize())
}

/// `Decimal` → `f64`（最接近的浮點數，可再由 [`from_f64`] 精確還原）。
pub fn to_f64(d: Decimal) -> f64 {
    f64::from_str(&d.to_string()).expect("Decimal 字串一定是合法的 f64")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dec(s: &str) -> Decimal {
        Decimal::from_str(s).unwrap()
    }

    #[test]
    fn exact_from_json_floats() {
        assert_eq!(from_f64(12.35), Some(dec("12.35")));
        assert_eq!(from_f64(47.57), Some(dec("47.57")));
        assert_eq!(from_f64(1085.0), Some(dec("1085")));
        assert_eq!(from_f64(3.00000123), Some(dec("3.00000123")));
        assert_eq!(from_f64(0.0000001), Some(dec("0.0000001")));
    }

    #[test]
    fn rejects_non_finite() {
        assert_eq!(from_f64(f64::NAN), None);
        assert_eq!(from_f64(f64::INFINITY), None);
    }

    #[test]
    fn roundtrip_through_f64() {
        for s in ["0.01", "12.35", "47.57", "999.5", "1085", "3.00000123", "0.1"] {
            let d = dec(s);
            assert_eq!(from_f64(to_f64(d)), Some(d.normalize()), "{s}");
        }
    }
}

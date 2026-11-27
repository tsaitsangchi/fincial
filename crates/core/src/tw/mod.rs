//! 台股交易規則：證券種類、升降單位、漲跌停價、手續費與證交稅。
//!
//! 規則以 2015-06-01 漲跌幅放寬為 10% 之後的制度為準；更早的資料只調整了
//! 漲跌幅（7%），升降單位沿用現制。

use chrono::NaiveDate;
use rust_decimal::Decimal;

pub mod cost;

pub use cost::{CostModel, Rounding};

/// 影響升降單位與證交稅的證券種類。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SecurityKind {
    /// 一般股票（含 TDR、特別股，證交稅 0.3%）
    Stock,
    /// 股票型 ETF（含槓桿、反向，證交稅 0.1%）
    Etf,
    /// 債券 ETF（代號以 B 結尾，目前停徵證交稅）
    BondEtf,
}

impl SecurityKind {
    /// 依代號推斷：`00` 開頭為 ETF，其中以 `B` 結尾為債券 ETF，其餘為股票。
    ///
    /// 這是常見慣例，不是官方定義；ETN、權證等其他商品不在此列。
    pub fn infer(stock_id: &str) -> Self {
        if stock_id.starts_with("00") {
            if stock_id.ends_with('B') { SecurityKind::BondEtf } else { SecurityKind::Etf }
        } else {
            SecurityKind::Stock
        }
    }

    pub fn is_etf(self) -> bool {
        matches!(self, SecurityKind::Etf | SecurityKind::BondEtf)
    }
}

/// 升降單位（tick size）。
///
/// | 價格 | 股票 | ETF |
/// |---|---|---|
/// | 未滿 10 元 | 0.01 | 0.01 |
/// | 10 至未滿 50 元 | 0.05 | 0.01 |
/// | 50 至未滿 100 元 | 0.1 | 0.05 |
/// | 100 至未滿 500 元 | 0.5 | 0.05 |
/// | 500 至未滿 1000 元 | 1 | 0.05 |
/// | 1000 元以上 | 5 | 0.05 |
pub fn tick_size(price: Decimal, kind: SecurityKind) -> Decimal {
    let p = price;
    if kind.is_etf() {
        return if p < Decimal::from(50) { Decimal::new(1, 2) } else { Decimal::new(5, 2) };
    }
    if p < Decimal::from(10) {
        Decimal::new(1, 2)
    } else if p < Decimal::from(50) {
        Decimal::new(5, 2)
    } else if p < Decimal::from(100) {
        Decimal::new(1, 1)
    } else if p < Decimal::from(500) {
        Decimal::new(5, 1)
    } else if p < Decimal::from(1000) {
        Decimal::ONE
    } else {
        Decimal::from(5)
    }
}

/// 價格是否落在升降單位上。
pub fn is_valid_price(price: Decimal, kind: SecurityKind) -> bool {
    price > Decimal::ZERO && (price % tick_size(price, kind)).is_zero()
}

/// 無條件捨去到合法價位。
pub fn floor_to_tick(price: Decimal, kind: SecurityKind) -> Decimal {
    let t = tick_size(price, kind);
    (price / t).floor() * t
}

/// 無條件進位到合法價位。
pub fn ceil_to_tick(price: Decimal, kind: SecurityKind) -> Decimal {
    let t = tick_size(price, kind);
    (price / t).ceil() * t
}

/// 漲跌幅開始為 10% 的日期。
pub fn ten_percent_limit_since() -> NaiveDate {
    NaiveDate::from_ymd_opt(2015, 6, 1).expect("固定日期")
}

/// 某交易日的漲跌幅比例。
pub fn limit_ratio(date: NaiveDate) -> Decimal {
    if date >= ten_percent_limit_since() { Decimal::new(10, 2) } else { Decimal::new(7, 2) }
}

/// 漲跌停價。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PriceLimits {
    pub down: Decimal,
    pub up: Decimal,
}

impl PriceLimits {
    pub fn contains(&self, price: Decimal) -> bool {
        self.down <= price && price <= self.up
    }
}

/// 依參考價（通常是前一日收盤價；除權息、分割日為公告的參考價）計算漲跌停價：
/// 漲停價不足一個升降單位的部分捨去，跌停價不足一個升降單位的部分進位。
///
/// 國外成分 ETF 等不設漲跌幅的商品不適用。
pub fn price_limits(reference: Decimal, kind: SecurityKind, date: NaiveDate) -> PriceLimits {
    let r = limit_ratio(date);
    PriceLimits {
        up: floor_to_tick(reference * (Decimal::ONE + r), kind),
        down: ceil_to_tick(reference * (Decimal::ONE - r), kind),
    }
}

#[cfg(test)]
mod tests {
    use rust_decimal_macros::dec;

    use super::*;

    fn day(s: &str) -> NaiveDate {
        crate::parse_date(s).unwrap()
    }

    #[test]
    fn infers_kind_from_stock_id() {
        assert_eq!(SecurityKind::infer("2330"), SecurityKind::Stock);
        assert_eq!(SecurityKind::infer("0050"), SecurityKind::Etf);
        assert_eq!(SecurityKind::infer("00878"), SecurityKind::Etf);
        assert_eq!(SecurityKind::infer("00631L"), SecurityKind::Etf);
        assert_eq!(SecurityKind::infer("00679B"), SecurityKind::BondEtf);
    }

    #[test]
    fn stock_tick_boundaries() {
        let s = SecurityKind::Stock;
        assert_eq!(tick_size(dec!(9.99), s), dec!(0.01));
        assert_eq!(tick_size(dec!(10), s), dec!(0.05));
        assert_eq!(tick_size(dec!(49.95), s), dec!(0.05));
        assert_eq!(tick_size(dec!(50), s), dec!(0.1));
        assert_eq!(tick_size(dec!(100), s), dec!(0.5));
        assert_eq!(tick_size(dec!(500), s), dec!(1));
        assert_eq!(tick_size(dec!(999), s), dec!(1));
        assert_eq!(tick_size(dec!(1000), s), dec!(5));
    }

    #[test]
    fn etf_tick_boundaries() {
        let e = SecurityKind::Etf;
        assert_eq!(tick_size(dec!(49.99), e), dec!(0.01));
        assert_eq!(tick_size(dec!(50), e), dec!(0.05));
        assert_eq!(tick_size(dec!(1200), e), dec!(0.05));
    }

    #[test]
    fn valid_prices() {
        assert!(is_valid_price(dec!(1085), SecurityKind::Stock));
        assert!(!is_valid_price(dec!(1086), SecurityKind::Stock));
        assert!(is_valid_price(dec!(47.57), SecurityKind::Etf));
        assert!(!is_valid_price(dec!(47.57), SecurityKind::Stock));
        assert!(!is_valid_price(Decimal::ZERO, SecurityKind::Stock));
    }

    #[test]
    fn real_limit_up_day_0050() {
        // 0050 在 2026-11-23 收 87，2026-11-24 全天鎖漲停 95.7
        let l = price_limits(dec!(87), SecurityKind::Etf, day("2026-11-24"));
        assert_eq!(l.up, dec!(95.7));
        assert_eq!(l.down, dec!(78.3));
    }

    #[test]
    fn limit_rounding_direction() {
        let d = day("2026-01-02");
        // 1085 × 1.1 = 1193.5 → 捨去到 5 元 → 1190；× 0.9 = 976.5 → 進位到 1 元 → 977
        let l = price_limits(dec!(1085), SecurityKind::Stock, d);
        assert_eq!((l.down, l.up), (dec!(977), dec!(1190)));
        // 跨越價格級距：46 × 1.1 = 50.6（0.1 檔）；46 × 0.9 = 41.4（0.05 檔）
        let l = price_limits(dec!(46), SecurityKind::Stock, d);
        assert_eq!((l.down, l.up), (dec!(41.4), dec!(50.6)));
        // 9.5 × 1.1 = 10.45（0.05 檔）；9.5 × 0.9 = 8.55
        let l = price_limits(dec!(9.5), SecurityKind::Stock, d);
        assert_eq!((l.down, l.up), (dec!(8.55), dec!(10.45)));
        // 92.3 × 1.1 = 101.53 → 101.5；92.3 × 0.9 = 83.07 → 83.1
        let l = price_limits(dec!(92.3), SecurityKind::Stock, d);
        assert_eq!((l.down, l.up), (dec!(83.1), dec!(101.5)));
    }

    #[test]
    fn matches_official_limits_on_capital_reduction_days() {
        // FinMind TaiwanStockCapitalReductionReferencePrice 公布的參考價與漲跌停價
        let cases = [
            ("2018-10-26", dec!(82.62), dec!(74.4), dec!(90.8)), // 2317 鴻海
            ("2022-09-19", dec!(187), dec!(168.5), dec!(205.5)), // 2603 長榮
            ("2022-10-11", dec!(15.87), dec!(14.3), dec!(17.45)), // 2409 友達
        ];
        for (date, reference, down, up) in cases {
            let l = price_limits(reference, SecurityKind::Stock, day(date));
            assert_eq!((l.down, l.up), (down, up), "{date} 參考價 {reference}");
        }
    }

    #[test]
    fn seven_percent_before_2015_06() {
        let l = price_limits(dec!(100), SecurityKind::Stock, day("2015-05-29"));
        assert_eq!((l.down, l.up), (dec!(93), dec!(107)));
        let l = price_limits(dec!(100), SecurityKind::Stock, day("2015-06-01"));
        assert_eq!((l.down, l.up), (dec!(90), dec!(110)));
    }
}

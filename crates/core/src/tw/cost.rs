//! 手續費與證券交易稅。

use rust_decimal::Decimal;

use super::SecurityKind;

/// 金額取整方式。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rounding {
    /// 無條件捨去到元（多數券商的手續費、證交稅）
    Floor,
    /// 四捨五入到元
    Round,
}

impl Rounding {
    pub fn apply(self, x: Decimal) -> Decimal {
        match self {
            Rounding::Floor => x.floor(),
            Rounding::Round => {
                x.round_dp_with_strategy(0, rust_decimal::RoundingStrategy::MidpointAwayFromZero)
            }
        }
    }
}

/// 交易成本設定。預設為法定上限、無折扣，回測結果偏保守。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CostModel {
    /// 手續費率，法定上限 0.1425%
    pub fee_rate: Decimal,
    /// 券商折扣，1 = 不打折，0.28 = 2.8 折
    pub fee_discount: Decimal,
    /// 每筆最低手續費（元），整股常見 20 元；零股依券商而定
    pub min_fee: Decimal,
    pub fee_rounding: Rounding,
}

impl Default for CostModel {
    fn default() -> Self {
        Self {
            fee_rate: Decimal::new(1425, 6),
            fee_discount: Decimal::ONE,
            min_fee: Decimal::from(20),
            fee_rounding: Rounding::Floor,
        }
    }
}

impl CostModel {
    /// 指定券商折扣，例如 `with_discount(dec!(0.6))` 為 6 折。
    pub fn with_discount(mut self, discount: Decimal) -> Self {
        self.fee_discount = discount;
        self
    }

    /// 手續費（買賣都收）。成交金額為 0 時不收。
    pub fn fee(&self, gross: Decimal) -> Decimal {
        if gross <= Decimal::ZERO {
            return Decimal::ZERO;
        }
        let fee = self.fee_rounding.apply(gross * self.fee_rate * self.fee_discount);
        fee.max(self.min_fee)
    }

    /// 證券交易稅（只有賣出收），無條件捨去到元。
    pub fn sell_tax(&self, gross: Decimal, kind: SecurityKind, day_trade: bool) -> Decimal {
        if gross <= Decimal::ZERO {
            return Decimal::ZERO;
        }
        (gross * sell_tax_rate(kind, day_trade)).floor()
    }
}

/// 賣出證交稅率：股票 0.3%、現股當沖 0.15%、ETF 0.1%、債券 ETF 停徵。
///
/// 當沖減半與債券 ETF 停徵都是有期限的優惠，延長與否以政府公告為準。
pub fn sell_tax_rate(kind: SecurityKind, day_trade: bool) -> Decimal {
    match kind {
        SecurityKind::Stock if day_trade => Decimal::new(15, 4),
        SecurityKind::Stock => Decimal::new(3, 3),
        SecurityKind::Etf => Decimal::new(1, 3),
        SecurityKind::BondEtf => Decimal::ZERO,
    }
}

#[cfg(test)]
mod tests {
    use rust_decimal_macros::dec;

    use super::*;

    #[test]
    fn fee_full_rate() {
        // 一張 1000 元：1,000,000 × 0.1425% = 1425
        assert_eq!(CostModel::default().fee(dec!(1_000_000)), dec!(1425));
        // 1,100,000 × 0.1425% = 1567.5 → 捨去 1567
        assert_eq!(CostModel::default().fee(dec!(1_100_000)), dec!(1567));
    }

    #[test]
    fn fee_rounding_mode() {
        let m = CostModel { fee_rounding: Rounding::Round, ..CostModel::default() };
        assert_eq!(m.fee(dec!(1_100_000)), dec!(1568));
    }

    #[test]
    fn fee_with_discount() {
        // 1,000,000 × 0.1425% × 0.28 = 399
        let m = CostModel::default().with_discount(dec!(0.28));
        assert_eq!(m.fee(dec!(1_000_000)), dec!(399));
    }

    #[test]
    fn fee_minimum() {
        // 10,000 × 0.1425% = 14.25 → 低於最低 20 元
        assert_eq!(CostModel::default().fee(dec!(10_000)), dec!(20));
        // 打折後低於下限也一樣收 20
        let m = CostModel::default().with_discount(dec!(0.28));
        assert_eq!(m.fee(dec!(50_000)), dec!(20));
        assert_eq!(CostModel::default().fee(Decimal::ZERO), Decimal::ZERO);
    }

    #[test]
    fn sell_tax_by_kind() {
        let m = CostModel::default();
        assert_eq!(m.sell_tax(dec!(1_100_000), SecurityKind::Stock, false), dec!(3300));
        assert_eq!(m.sell_tax(dec!(1_100_000), SecurityKind::Stock, true), dec!(1650));
        // 0050 一千股 90.3 元：90,300 × 0.1% = 90.3 → 90
        assert_eq!(m.sell_tax(dec!(90_300), SecurityKind::Etf, false), dec!(90));
        // ETF 當沖不再減半
        assert_eq!(m.sell_tax(dec!(90_300), SecurityKind::Etf, true), dec!(90));
        assert_eq!(m.sell_tax(dec!(1_000_000), SecurityKind::BondEtf, false), dec!(0));
        // 不足 1 元免徵
        assert_eq!(m.sell_tax(dec!(300), SecurityKind::Stock, false), dec!(0));
    }
}

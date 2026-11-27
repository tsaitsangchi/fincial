//! 帳務：現金、持股、成交紀錄與已實現損益。
//!
//! 持股成本含買進手續費；賣出時依平均成本計算已實現損益（扣除賣出手續費與證交稅）。
//! 恆等式：`cash + Σ持股成本 == initial_cash + realized_pnl + 股利收入`。

use std::collections::BTreeMap;

use chrono::NaiveDate;
use rust_decimal::Decimal;

use crate::tw::{CostModel, SecurityKind};

/// 持股成本保留的小數位數（元）。
const COST_DP: u32 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Buy,
    Sell,
}

/// 一筆成交。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fill {
    pub date: NaiveDate,
    pub stock_id: String,
    pub side: Side,
    pub shares: i64,
    pub price: Decimal,
    /// 成交金額 = 價格 × 股數
    pub gross: Decimal,
    pub fee: Decimal,
    pub tax: Decimal,
    /// 現金變動：買進為負（成交金額 + 手續費），賣出為正（成交金額 − 手續費 − 稅）
    pub cash_flow: Decimal,
    /// 賣出時的已實現損益；買進為 `None`
    pub realized_pnl: Option<Decimal>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Position {
    pub shares: i64,
    /// 持有成本（含買進手續費）
    pub cost: Decimal,
}

impl Position {
    /// 每股平均成本。
    pub fn avg_cost(&self) -> Decimal {
        if self.shares == 0 { Decimal::ZERO } else { self.cost / Decimal::from(self.shares) }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum PortfolioError {
    #[error("股數必須大於 0（收到 {0}）")]
    InvalidShares(i64),
    #[error("價格必須大於 0（收到 {0}）")]
    InvalidPrice(Decimal),
    #[error("現金不足：需要 {needed}，可用 {available}")]
    InsufficientCash { needed: Decimal, available: Decimal },
    #[error("{stock_id} 持股不足：持有 {held} 股，要賣 {requested} 股")]
    InsufficientShares { stock_id: String, held: i64, requested: i64 },
}

#[derive(Debug, Clone)]
pub struct Portfolio {
    initial_cash: Decimal,
    cash: Decimal,
    positions: BTreeMap<String, Position>,
    fills: Vec<Fill>,
    cost_model: CostModel,
    total_fees: Decimal,
    total_tax: Decimal,
    realized_pnl: Decimal,
    dividend_income: Decimal,
}

impl Portfolio {
    pub fn new(initial_cash: Decimal, cost_model: CostModel) -> Self {
        Self {
            initial_cash,
            cash: initial_cash,
            positions: BTreeMap::new(),
            fills: Vec::new(),
            cost_model,
            total_fees: Decimal::ZERO,
            total_tax: Decimal::ZERO,
            realized_pnl: Decimal::ZERO,
            dividend_income: Decimal::ZERO,
        }
    }

    pub fn initial_cash(&self) -> Decimal {
        self.initial_cash
    }
    pub fn cash(&self) -> Decimal {
        self.cash
    }
    pub fn cost_model(&self) -> &CostModel {
        &self.cost_model
    }
    pub fn position(&self, stock_id: &str) -> Option<&Position> {
        self.positions.get(stock_id)
    }
    pub fn positions(&self) -> impl Iterator<Item = (&str, &Position)> {
        self.positions.iter().map(|(k, v)| (k.as_str(), v))
    }
    pub fn shares(&self, stock_id: &str) -> i64 {
        self.positions.get(stock_id).map_or(0, |p| p.shares)
    }
    pub fn fills(&self) -> &[Fill] {
        &self.fills
    }
    pub fn total_fees(&self) -> Decimal {
        self.total_fees
    }
    pub fn total_tax(&self) -> Decimal {
        self.total_tax
    }
    pub fn realized_pnl(&self) -> Decimal {
        self.realized_pnl
    }
    pub fn dividend_income(&self) -> Decimal {
        self.dividend_income
    }

    /// 買進前試算總支出（成交金額 + 手續費），不改變狀態。
    pub fn buy_cost(&self, shares: i64, price: Decimal) -> Decimal {
        let gross = price * Decimal::from(shares);
        gross + self.cost_model.fee(gross)
    }

    pub fn buy(
        &mut self,
        date: NaiveDate,
        stock_id: &str,
        shares: i64,
        price: Decimal,
    ) -> Result<&Fill, PortfolioError> {
        validate(shares, price)?;
        let gross = price * Decimal::from(shares);
        let fee = self.cost_model.fee(gross);
        let total = gross + fee;
        if total > self.cash {
            return Err(PortfolioError::InsufficientCash { needed: total, available: self.cash });
        }

        self.cash -= total;
        self.total_fees += fee;
        let pos = self
            .positions
            .entry(stock_id.to_string())
            .or_insert(Position { shares: 0, cost: Decimal::ZERO });
        pos.shares += shares;
        pos.cost += total;

        Ok(self.record(Fill {
            date,
            stock_id: stock_id.to_string(),
            side: Side::Buy,
            shares,
            price,
            gross,
            fee,
            tax: Decimal::ZERO,
            cash_flow: -total,
            realized_pnl: None,
        }))
    }

    /// 賣出。`day_trade` 為現股當沖，股票證交稅減半。
    /// 證交稅率依代號推斷種類（見 [`SecurityKind::infer`]）。
    pub fn sell(
        &mut self,
        date: NaiveDate,
        stock_id: &str,
        shares: i64,
        price: Decimal,
        day_trade: bool,
    ) -> Result<&Fill, PortfolioError> {
        validate(shares, price)?;
        let held = self.shares(stock_id);
        if shares > held {
            return Err(PortfolioError::InsufficientShares {
                stock_id: stock_id.to_string(),
                held,
                requested: shares,
            });
        }

        let kind = SecurityKind::infer(stock_id);
        let gross = price * Decimal::from(shares);
        let fee = self.cost_model.fee(gross);
        let tax = self.cost_model.sell_tax(gross, kind, day_trade);
        let proceeds = gross - fee - tax;

        let pos = self.positions.get_mut(stock_id).expect("held > 0 代表有持股");
        // 全部賣出時直接取整筆成本。部分賣出時四捨五入到 0.0001 元：
        // 否則除法會產生 28 位小數，後續加減因精度上限捨入，帳就不再平衡。
        let cost_removed = if shares == pos.shares {
            pos.cost
        } else {
            (pos.cost * Decimal::from(shares) / Decimal::from(pos.shares)).round_dp(COST_DP)
        };
        pos.shares -= shares;
        pos.cost -= cost_removed;
        if pos.shares == 0 {
            self.positions.remove(stock_id);
        }

        let pnl = proceeds - cost_removed;
        self.cash += proceeds;
        self.total_fees += fee;
        self.total_tax += tax;
        self.realized_pnl += pnl;

        Ok(self.record(Fill {
            date,
            stock_id: stock_id.to_string(),
            side: Side::Sell,
            shares,
            price,
            gross,
            fee,
            tax,
            cash_flow: proceeds,
            realized_pnl: Some(pnl),
        }))
    }

    /// 持股市值。任一持股缺少價格時回傳 `None`。
    pub fn market_value(&self, price_of: impl Fn(&str) -> Option<Decimal>) -> Option<Decimal> {
        self.positions
            .iter()
            .map(|(id, p)| price_of(id).map(|px| px * Decimal::from(p.shares)))
            .sum()
    }

    /// 總權益 = 現金 + 持股市值。
    pub fn equity(&self, price_of: impl Fn(&str) -> Option<Decimal>) -> Option<Decimal> {
        self.market_value(price_of).map(|mv| self.cash + mv)
    }

    fn record(&mut self, fill: Fill) -> &Fill {
        self.fills.push(fill);
        self.fills.last().expect("剛加入")
    }
}

fn validate(shares: i64, price: Decimal) -> Result<(), PortfolioError> {
    if shares <= 0 {
        return Err(PortfolioError::InvalidShares(shares));
    }
    if price <= Decimal::ZERO {
        return Err(PortfolioError::InvalidPrice(price));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use rust_decimal_macros::dec;

    use super::*;

    fn day(s: &str) -> NaiveDate {
        crate::parse_date(s).unwrap()
    }

    fn book_value(p: &Portfolio) -> Decimal {
        p.cash() + p.positions().map(|(_, pos)| pos.cost).sum::<Decimal>()
    }

    #[test]
    fn buy_then_sell_one_lot_by_hand() {
        let mut p = Portfolio::new(dec!(2_000_000), CostModel::default());

        // 買 2330 一張 @1000：1,000,000 + 手續費 1,425 = 1,001,425
        let f = p.buy(day("2026-01-05"), "2330", 1000, dec!(1000)).unwrap();
        assert_eq!((f.gross, f.fee, f.cash_flow), (dec!(1_000_000), dec!(1425), dec!(-1_001_425)));
        assert_eq!(p.cash(), dec!(998_575));
        assert_eq!(p.position("2330").unwrap().avg_cost(), dec!(1001.425));

        // 賣 @1100：1,100,000 − 手續費 1,567 − 證交稅 3,300 = 1,095,133
        let f = p.sell(day("2026-02-05"), "2330", 1000, dec!(1100), false).unwrap();
        assert_eq!((f.fee, f.tax, f.cash_flow), (dec!(1567), dec!(3300), dec!(1_095_133)));
        // 已實現損益 = 1,095,133 − 1,001,425 = 93,708
        assert_eq!(f.realized_pnl, Some(dec!(93_708)));

        assert_eq!(p.cash(), dec!(2_093_708));
        assert_eq!(p.position("2330"), None);
        assert_eq!(p.total_fees(), dec!(2992));
        assert_eq!(p.total_tax(), dec!(3300));
        assert_eq!(p.realized_pnl(), dec!(93_708));
        assert_eq!(p.fills().len(), 2);
    }

    #[test]
    fn etf_odd_lot_with_minimum_fee() {
        // 0050 零股 10 股 @90.3：903 元，手續費 1.29 → 最低 20 元
        let mut p = Portfolio::new(dec!(10_000), CostModel::default());
        let f = p.buy(day("2026-11-25"), "0050", 10, dec!(90.3)).unwrap();
        assert_eq!((f.gross, f.fee), (dec!(903), dec!(20)));
        // 賣出 @95.7：957 − 20 − 稅 0.957→0 = 937；損益 937 − 923 = 14
        let f = p.sell(day("2026-11-26"), "0050", 10, dec!(95.7), false).unwrap();
        assert_eq!((f.fee, f.tax, f.cash_flow), (dec!(20), dec!(0), dec!(937)));
        assert_eq!(f.realized_pnl, Some(dec!(14)));
    }

    #[test]
    fn partial_sell_uses_average_cost() {
        let mut p = Portfolio::new(dec!(1_000_000), CostModel::default().with_discount(dec!(0.6)));
        // 兩次買進：100,000 + 85 手續費、120,000 + 102 手續費
        p.buy(day("2026-03-02"), "2603", 1000, dec!(100)).unwrap();
        p.buy(day("2026-03-03"), "2603", 1000, dec!(120)).unwrap();
        let pos = p.position("2603").unwrap();
        assert_eq!((pos.shares, pos.cost), (2000, dec!(220_187)));

        // 賣一半 @130：130,000 − 111 − 390 = 129,499；成本 110,093.5
        let f = p.sell(day("2026-03-04"), "2603", 1000, dec!(130), false).unwrap();
        assert_eq!(f.cash_flow, dec!(129_499));
        assert_eq!(f.realized_pnl, Some(dec!(19_405.5)));
        assert_eq!(p.position("2603").unwrap().cost, dec!(110_093.5));
        assert_eq!(book_value(&p), p.initial_cash() + p.realized_pnl());
    }

    #[test]
    fn day_trade_halves_stock_tax() {
        let mut p = Portfolio::new(dec!(1_000_000), CostModel::default());
        p.buy(day("2026-04-01"), "2330", 1000, dec!(900)).unwrap();
        let f = p.sell(day("2026-04-01"), "2330", 1000, dec!(910), true).unwrap();
        // 910,000 × 0.15% = 1,365
        assert_eq!(f.tax, dec!(1365));
    }

    #[test]
    fn rejects_invalid_orders_without_changing_state() {
        let mut p = Portfolio::new(dec!(100_000), CostModel::default());
        let needed = p.buy_cost(1000, dec!(100));
        assert_eq!(
            p.buy(day("2026-01-02"), "2330", 1000, dec!(100)).unwrap_err(),
            PortfolioError::InsufficientCash { needed, available: dec!(100_000) }
        );
        assert!(matches!(
            p.sell(day("2026-01-02"), "2330", 1, dec!(100), false),
            Err(PortfolioError::InsufficientShares { held: 0, .. })
        ));
        assert_eq!(
            p.buy(day("2026-01-02"), "2330", 0, dec!(100)).unwrap_err(),
            PortfolioError::InvalidShares(0)
        );
        assert_eq!(
            p.buy(day("2026-01-02"), "2330", 1, dec!(0)).unwrap_err(),
            PortfolioError::InvalidPrice(dec!(0))
        );
        assert_eq!(p.cash(), dec!(100_000));
        assert!(p.fills().is_empty());
    }

    #[test]
    fn equity_marks_to_market() {
        let mut p = Portfolio::new(dec!(200_000), CostModel::default());
        p.buy(day("2026-11-23"), "0050", 1000, dec!(87)).unwrap();
        // 現金 200,000 − 87,000 − 123 = 112,877；市值 95,700
        let eq = p.equity(|id| (id == "0050").then_some(dec!(95.7)));
        assert_eq!(eq, Some(dec!(208_577)));
        assert_eq!(p.equity(|_| None), None);
    }

    #[test]
    fn book_value_invariant_over_many_trades() {
        let mut p = Portfolio::new(dec!(5_000_000), CostModel::default().with_discount(dec!(0.28)));
        let prices = [dec!(101.5), dec!(98.3), dec!(103), dec!(97.7), dec!(110.5), dec!(99.9)];
        for (i, px) in prices.iter().enumerate() {
            let d = day("2026-05-01") + chrono::Days::new(i as u64);
            p.buy(d, "2317", 3000, *px).unwrap();
            p.sell(d, "2317", 1000 + 333 * i as i64, *px + dec!(1.5), false).unwrap();
            assert_eq!(book_value(&p), p.initial_cash() + p.realized_pnl(), "第 {i} 輪");
        }
    }
}

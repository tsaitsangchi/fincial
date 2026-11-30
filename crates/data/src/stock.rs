//! 個股資料集：法人、融資融券、估值、月營收、分割、減資。

use chrono::{Datelike, Days, NaiveDate};
use fincial_core::{
    CorporateAction, CorporateActionKind, MonthlyRevenue, StockInstitutional, StockMargin,
    StockShareholding, StockValuation, decimal,
};
use serde::Deserialize;

use crate::finmind::{FinMindClient, FinMindError, Result};

pub const DATASET_INSTITUTIONAL: &str = "TaiwanStockInstitutionalInvestorsBuySell";
pub const DATASET_MARGIN: &str = "TaiwanStockMarginPurchaseShortSale";
pub const DATASET_VALUATION: &str = "TaiwanStockPER";
pub const DATASET_REVENUE: &str = "TaiwanStockMonthRevenue";
pub const DATASET_SPLIT: &str = "TaiwanStockSplitPrice";
pub const DATASET_CAPITAL_REDUCTION: &str = "TaiwanStockCapitalReductionReferencePrice";
pub const DATASET_SHAREHOLDING: &str = "TaiwanStockShareholding";

/// 月營收的法定公布期限：次月 10 日。
const REVENUE_DEADLINE_DAY: u32 = 10;

impl FinMindClient {
    pub async fn stock_institutional(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<StockInstitutional>> {
        let rows: Vec<InstRow> = self.fetch(DATASET_INSTITUTIONAL, Some(id), Some(start), Some(end)).await?;
        rows.into_iter()
            .map(|r| Ok(StockInstitutional { date: date(&r.date)?, stock_id: r.stock_id, investor: r.name, buy: r.buy, sell: r.sell }))
            .collect()
    }

    pub async fn stock_margin(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<StockMargin>> {
        let rows: Vec<MarginRow> = self.fetch(DATASET_MARGIN, Some(id), Some(start), Some(end)).await?;
        rows.into_iter().map(TryInto::try_into).collect()
    }

    pub async fn stock_valuation(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<StockValuation>> {
        let rows: Vec<PerRow> = self.fetch(DATASET_VALUATION, Some(id), Some(start), Some(end)).await?;
        rows.into_iter()
            .map(|r| {
                Ok(StockValuation { date: date(&r.date)?, stock_id: r.stock_id, per: r.per, pbr: r.pbr, dividend_yield: r.dividend_yield })
            })
            .collect()
    }

    pub async fn monthly_revenue(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<MonthlyRevenue>> {
        let rows: Vec<RevenueRow> = self.fetch(DATASET_REVENUE, Some(id), Some(start), Some(end)).await?;
        rows.into_iter().map(TryInto::try_into).collect()
    }

    pub async fn stock_shareholding(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<StockShareholding>> {
        let rows: Vec<ShareholdingRow> = self.fetch(DATASET_SHAREHOLDING, Some(id), Some(start), Some(end)).await?;
        rows.into_iter()
            .map(|r| {
                Ok(StockShareholding {
                    date: date(&r.date)?,
                    stock_id: r.stock_id,
                    foreign_shares: r.foreign_shares,
                    foreign_ratio: r.foreign_ratio,
                    shares_issued: r.shares_issued,
                    foreign_limit_ratio: r.limit_ratio,
                })
            })
            .collect()
    }

    /// 全市場的分割、面額變更（資料量小，一次抓完）。
    pub async fn splits(&self) -> Result<Vec<CorporateAction>> {
        let rows: Vec<SplitRow> = self.fetch(DATASET_SPLIT, None, None, None).await?;
        rows.into_iter().map(TryInto::try_into).collect()
    }

    /// 全市場的變更面額（記為分割類的公司行動）。
    pub async fn par_value_changes(&self) -> Result<Vec<CorporateAction>> {
        let rows: Vec<ParValueRow> = self.fetch("TaiwanStockParValueChange", None, None, None).await?;
        rows.into_iter()
            .map(|r| {
                Ok(CorporateAction {
                    date: date(&r.date)?,
                    kind: CorporateActionKind::Split,
                    before_price: price(r.before_close, "before_close")?,
                    reference_price: price(r.after_ref_close, "after_ref_close")?,
                    note: "變更面額".into(),
                    stock_id: r.stock_id,
                })
            })
            .collect()
    }

    /// 單一股票的減資（免費版必須指定股票）。
    pub async fn capital_reductions(&self, id: &str, start: NaiveDate, end: NaiveDate) -> Result<Vec<CorporateAction>> {
        let rows: Vec<ReductionRow> = self.fetch(DATASET_CAPITAL_REDUCTION, Some(id), Some(start), Some(end)).await?;
        rows.into_iter().map(TryInto::try_into).collect()
    }
}

/// 月營收可以開始使用的日期：有實際公布時間就用它，否則用法定期限（次月 10 日）。
pub fn revenue_published(year: i32, month: u32, create_time: Option<&str>) -> Option<NaiveDate> {
    if let Some(d) = create_time.and_then(|s| s.get(..10)).and_then(|s| fincial_core::parse_date(s).ok()) {
        return Some(d);
    }
    let first_of_month = NaiveDate::from_ymd_opt(year, month, 1)?;
    let next = first_of_month.checked_add_months(chrono::Months::new(1))?;
    next.checked_add_days(Days::new(u64::from(REVENUE_DEADLINE_DAY - 1)))
}

#[derive(Debug, Deserialize)]
struct InstRow {
    date: String,
    stock_id: String,
    name: String,
    buy: i64,
    sell: i64,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "PascalCase")]
struct MarginRow {
    #[serde(rename = "date")]
    date: String,
    #[serde(rename = "stock_id")]
    stock_id: String,
    margin_purchase_buy: i64,
    margin_purchase_sell: i64,
    margin_purchase_cash_repayment: i64,
    margin_purchase_today_balance: i64,
    margin_purchase_limit: i64,
    short_sale_buy: i64,
    short_sale_sell: i64,
    short_sale_cash_repayment: i64,
    short_sale_today_balance: i64,
    short_sale_limit: i64,
    offset_loan_and_short: i64,
}

#[derive(Debug, Deserialize)]
struct PerRow {
    date: String,
    stock_id: String,
    #[serde(rename = "PER")]
    per: f64,
    #[serde(rename = "PBR")]
    pbr: f64,
    dividend_yield: f64,
}

#[derive(Debug, Deserialize)]
struct RevenueRow {
    stock_id: String,
    revenue: i64,
    revenue_year: i32,
    revenue_month: u32,
    #[serde(default)]
    create_time: Option<String>,
}

#[derive(Debug, Deserialize)]
struct ShareholdingRow {
    date: String,
    stock_id: String,
    #[serde(rename = "ForeignInvestmentShares")]
    foreign_shares: i64,
    #[serde(rename = "ForeignInvestmentSharesRatio")]
    foreign_ratio: f64,
    #[serde(rename = "NumberOfSharesIssued")]
    shares_issued: i64,
    #[serde(rename = "ForeignInvestmentUpperLimitRatio")]
    limit_ratio: f64,
}

#[derive(Debug, Deserialize)]
struct ParValueRow {
    date: String,
    stock_id: String,
    before_close: f64,
    after_ref_close: f64,
}

#[derive(Debug, Deserialize)]
struct SplitRow {
    date: String,
    stock_id: String,
    #[serde(rename = "type")]
    kind: String,
    before_price: f64,
    after_price: f64,
}

#[derive(Debug, Deserialize)]
#[allow(non_snake_case)]
struct ReductionRow {
    date: String,
    stock_id: String,
    ClosingPriceonTheLastTradingDay: f64,
    PostReductionReferencePrice: f64,
    #[serde(default)]
    ReasonforCapitalReduction: String,
}

fn date(s: &str) -> Result<NaiveDate> {
    fincial_core::parse_date(s.get(..10).unwrap_or(s)).map_err(|e| FinMindError::Decode(format!("日期 {s:?}：{e}")))
}

fn price(x: f64, field: &str) -> Result<rust_decimal::Decimal> {
    decimal::from_f64(x).ok_or_else(|| FinMindError::Decode(format!("{field} 不是有效數值：{x}")))
}

impl TryFrom<MarginRow> for StockMargin {
    type Error = FinMindError;
    fn try_from(r: MarginRow) -> Result<Self> {
        Ok(StockMargin {
            date: date(&r.date)?,
            stock_id: r.stock_id,
            margin_buy: r.margin_purchase_buy,
            margin_sell: r.margin_purchase_sell,
            margin_cash_repay: r.margin_purchase_cash_repayment,
            margin_balance: r.margin_purchase_today_balance,
            margin_limit: r.margin_purchase_limit,
            short_buy: r.short_sale_buy,
            short_sell: r.short_sale_sell,
            short_cash_repay: r.short_sale_cash_repayment,
            short_balance: r.short_sale_today_balance,
            short_limit: r.short_sale_limit,
            offset: r.offset_loan_and_short,
        })
    }
}

impl TryFrom<RevenueRow> for MonthlyRevenue {
    type Error = FinMindError;
    fn try_from(r: RevenueRow) -> Result<Self> {
        let published = revenue_published(r.revenue_year, r.revenue_month, r.create_time.as_deref())
            .ok_or_else(|| FinMindError::Decode(format!("營收年月不合法：{}-{}", r.revenue_year, r.revenue_month)))?;
        Ok(MonthlyRevenue { stock_id: r.stock_id, year: r.revenue_year, month: r.revenue_month, revenue: r.revenue, published })
    }
}

impl TryFrom<SplitRow> for CorporateAction {
    type Error = FinMindError;
    fn try_from(r: SplitRow) -> Result<Self> {
        Ok(CorporateAction {
            date: date(&r.date)?,
            kind: CorporateActionKind::Split,
            before_price: price(r.before_price, "before_price")?,
            reference_price: price(r.after_price, "after_price")?,
            note: r.kind,
            stock_id: r.stock_id,
        })
    }
}

impl TryFrom<ReductionRow> for CorporateAction {
    type Error = FinMindError;
    fn try_from(r: ReductionRow) -> Result<Self> {
        Ok(CorporateAction {
            date: date(&r.date)?,
            kind: CorporateActionKind::CapitalReduction,
            before_price: price(r.ClosingPriceonTheLastTradingDay, "ClosingPriceonTheLastTradingDay")?,
            reference_price: price(r.PostReductionReferencePrice, "PostReductionReferencePrice")?,
            note: r.ReasonforCapitalReduction,
            stock_id: r.stock_id,
        })
    }
}

/// 上市櫃普通股的代號：4 位數字、不以 0 開頭（排除 ETF 與特別股）。
pub fn is_common_stock_id(id: &str) -> bool {
    id.len() == 4 && id.bytes().all(|b| b.is_ascii_digit()) && !id.starts_with('0')
}

/// 某日期所在月份是否已經結束（`today` 已經在下個月或更晚）。
pub fn month_completed(date: NaiveDate, today: NaiveDate) -> bool {
    (today.year(), today.month()) > (date.year(), date.month())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    #[test]
    fn revenue_publish_date_prefers_actual_then_deadline() {
        assert_eq!(revenue_published(2026, 9, Some("2026-10-08 17:30:00")), Some(d("2026-10-08")));
        assert_eq!(revenue_published(2026, 9, None), Some(d("2026-10-10")));
        assert_eq!(revenue_published(2026, 12, Some("")), Some(d("2027-01-10")));
    }

    #[test]
    fn parses_margin_row() {
        let json = r#"[{"date": "2026-11-25", "stock_id": "2330", "MarginPurchaseBuy": 1224, "MarginPurchaseCashRepayment": 32, "MarginPurchaseLimit": 6483092, "MarginPurchaseSell": 3174, "MarginPurchaseTodayBalance": 29305, "MarginPurchaseYesterdayBalance": 31287, "Note": " ", "OffsetLoanAndShort": 0, "ShortSaleBuy": 6, "ShortSaleCashRepayment": 0, "ShortSaleLimit": 6483092, "ShortSaleSell": 0, "ShortSaleTodayBalance": 46, "ShortSaleYesterdayBalance": 52}]"#;
        let rows: Vec<MarginRow> = serde_json::from_str(json).unwrap();
        let m = StockMargin::try_from(rows.into_iter().next().unwrap()).unwrap();
        assert_eq!((m.margin_balance, m.short_balance, m.short_limit, m.margin_cash_repay), (29_305, 46, 6_483_092, 32));
    }

    #[test]
    fn parses_corporate_actions() {
        let s: Vec<SplitRow> = serde_json::from_str(r#"[{"date": "2025-06-18", "stock_id": "0050", "type": "分割", "before_price": 188.65, "after_price": 47.16, "max_price": 51.85, "min_price": 42.45, "open_price": 47.16}]"#).unwrap();
        let a = CorporateAction::try_from(s.into_iter().next().unwrap()).unwrap();
        assert_eq!((a.kind, a.reference_price.to_string()), (CorporateActionKind::Split, "47.16".into()));

        let r: Vec<ReductionRow> = serde_json::from_str(r#"[{"date": "2022-09-19", "stock_id": "2603", "ClosingPriceonTheLastTradingDay": 80.8, "PostReductionReferencePrice": 187.0, "LimitUp": 205.5, "LimitDown": 168.5, "ReasonforCapitalReduction": "Cash refund"}]"#).unwrap();
        let a = CorporateAction::try_from(r.into_iter().next().unwrap()).unwrap();
        assert_eq!((a.before_price.to_string(), a.reference_price.to_string(), a.note.as_str()), ("80.8".into(), "187".into(), "Cash refund"));
    }

    #[test]
    fn parses_shareholding_row() {
        let json = r#"[{"date": "2005-01-03", "stock_id": "2330", "stock_name": "台積電", "InternationalCode": "TW0002330008", "ForeignInvestmentRemainingShares": 9760030569, "ForeignInvestmentShares": 13491846436, "ForeignInvestmentRemainRatio": 41.97, "ForeignInvestmentSharesRatio": 58.02, "ForeignInvestmentUpperLimitRatio": 100.0, "ChineseInvestmentUpperLimitRatio": 0.0, "NumberOfSharesIssued": 23251877005, "RecentlyDeclareDate": "2004-09-07", "note": "4"}]"#;
        let rows: Vec<ShareholdingRow> = serde_json::from_str(json).unwrap();
        assert_eq!((rows[0].foreign_shares, rows[0].foreign_ratio, rows[0].shares_issued), (13_491_846_436, 58.02, 23_251_877_005));
    }

    #[test]
    fn common_stock_filter() {
        assert!(is_common_stock_id("2330") && is_common_stock_id("6669"));
        assert!(!is_common_stock_id("0050") && !is_common_stock_id("00878") && !is_common_stock_id("2881A") && !is_common_stock_id("TAIEX"));
    }

    #[test]
    fn completed_months() {
        assert!(month_completed(d("2026-10-30"), d("2026-11-26")));
        assert!(!month_completed(d("2026-11-26"), d("2026-11-26")));
    }
}

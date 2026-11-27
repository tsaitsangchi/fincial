//! 個股一般數值序列：財報三表、股利政策、當沖、借券成交、借券賣出餘額、暫停融券。
//!
//! 每個 [`StockSeriesSpec`] 描述一個 FinMind 資料集如何轉成 `stock_series` 的點：
//! - `Long`：每列一個項目（例如財報的 `type` + `value`），序列名稱 = 前綴:項目
//! - `Wide`：每列多個數值欄位，序列名稱 = 前綴:欄位
//! - `Custom`：需要彙總的資料（例如同一天多筆借券成交）
//!
//! `available`（可以開始使用的日期）：每日資料等於資料日期；季報依法定公布期限。

use std::collections::BTreeMap;

use chrono::{Datelike, NaiveDate};
use fincial_core::StockSeriesPoint;
use serde_json::{Map, Value};

use crate::finmind::{FinMindError, Result};

pub type Row = Map<String, Value>;
/// 自訂彙總函式：(日期欄位, 資料列) → (日期, 欄位, 數值)。
pub type CustomFn = fn(&str, &[Row]) -> Result<Vec<(NaiveDate, String, f64)>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Availability {
    /// 當天收盤後公布
    SameDay,
    /// 季報：Q1 5/15、Q2 8/14、Q3 11/14、年報隔年 3/31（再加一天保守處理）
    QuarterlyReport,
}

#[derive(Debug, Clone, Copy)]
pub enum Layout {
    Long { entity: &'static str, value: &'static str },
    Wide { fields: &'static [&'static str] },
    Custom(CustomFn),
}

#[derive(Debug, Clone, Copy)]
pub struct StockSeriesSpec {
    /// 命令列名稱，例如 `financials`
    pub key: &'static str,
    pub label: &'static str,
    pub dataset: &'static str,
    pub prefix: &'static str,
    pub date_field: &'static str,
    pub layout: Layout,
    pub availability: Availability,
    /// 上次資料日期距今少於這麼多天就不請求（低頻資料用來節省額度）
    pub min_gap_days: i64,
}

impl PartialEq for StockSeriesSpec {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}
impl Eq for StockSeriesSpec {}
impl std::hash::Hash for StockSeriesSpec {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.key.hash(state);
    }
}

/// 季報的法定公布期限（加一天保守處理）。
pub fn quarterly_available(period_end: NaiveDate) -> NaiveDate {
    let y = period_end.year();
    let deadline = match period_end.month() {
        1..=3 => NaiveDate::from_ymd_opt(y, 5, 15),
        4..=6 => NaiveDate::from_ymd_opt(y, 8, 14),
        7..=9 => NaiveDate::from_ymd_opt(y, 11, 14),
        _ => NaiveDate::from_ymd_opt(y + 1, 3, 31),
    };
    deadline.and_then(|d| d.succ_opt()).expect("合法日期")
}

fn number(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().replace(',', "").parse().ok(),
        _ => None,
    }
    .filter(|x: &f64| x.is_finite())
}

fn row_date(row: &Row, field: &str) -> Option<NaiveDate> {
    let s = row.get(field)?.as_str()?;
    fincial_core::parse_date(s.get(..10).unwrap_or(s)).ok()
}

impl StockSeriesSpec {
    pub fn to_points(&self, stock_id: &str, rows: &[Row]) -> Result<Vec<StockSeriesPoint>> {
        let raw: Vec<(NaiveDate, String, f64)> = match self.layout {
            Layout::Long { entity, value } => rows
                .iter()
                .filter_map(|r| {
                    let name = r.get(entity)?.as_str()?.trim();
                    Some((row_date(r, self.date_field)?, name.to_string(), number(r.get(value)?)?))
                })
                .collect(),
            Layout::Wide { fields } => rows
                .iter()
                .flat_map(|r| {
                    let date = row_date(r, self.date_field);
                    fields.iter().filter_map(move |f| Some((date?, f.to_string(), number(r.get(*f)?)?)))
                })
                .collect(),
            Layout::Custom(f) => f(self.date_field, rows)?,
        };
        if raw.is_empty() && !rows.is_empty() {
            let keys: Vec<&String> = rows[0].keys().collect();
            return Err(FinMindError::Decode(format!("{} 無法解析任何數值；欄位為 {keys:?}", self.dataset)));
        }
        Ok(raw
            .into_iter()
            .map(|(date, field, value)| StockSeriesPoint {
                stock_id: stock_id.to_string(),
                series: format!("{}:{field}", self.prefix),
                available: match self.availability {
                    Availability::SameDay => date,
                    Availability::QuarterlyReport => quarterly_available(date),
                },
                date,
                value,
            })
            .collect())
    }
}

/// 借券成交：同一天可能有多筆，彙總為總量與成交量加權的費率。
fn lending_daily(date_field: &str, rows: &[Row]) -> Result<Vec<(NaiveDate, String, f64)>> {
    let mut by: BTreeMap<NaiveDate, (f64, f64, f64)> = BTreeMap::new(); // 量、費率×量、筆數
    for r in rows {
        let (Some(d), Some(v)) = (row_date(r, date_field), r.get("volume").and_then(number)) else { continue };
        let fee = r.get("fee_rate").and_then(number).unwrap_or(0.0);
        let e = by.entry(d).or_default();
        e.0 += v;
        e.1 += fee * v;
        e.2 += 1.0;
    }
    Ok(by
        .into_iter()
        .flat_map(|(d, (v, fv, n))| {
            let mut out = vec![(d, "volume".to_string(), v), (d, "trades".to_string(), n)];
            if v > 0.0 {
                out.push((d, "fee_rate".to_string(), fv / v));
            }
            out
        })
        .collect())
}

/// 暫停融券賣出：每一段期間記為開始日的 1（之後可以展開成期間）。
fn suspension_events(date_field: &str, rows: &[Row]) -> Result<Vec<(NaiveDate, String, f64)>> {
    Ok(rows
        .iter()
        .filter_map(|r| {
            let start = row_date(r, date_field)?;
            let end = row_date(r, "end_date").unwrap_or(start);
            Some((start, "days".to_string(), (end - start).num_days().max(0) as f64 + 1.0))
        })
        .collect())
}

pub const FINANCIALS: StockSeriesSpec = StockSeriesSpec {
    key: "financials",
    label: "綜合損益表",
    dataset: "TaiwanStockFinancialStatements",
    prefix: "fs",
    date_field: "date",
    layout: Layout::Long { entity: "type", value: "value" },
    availability: Availability::QuarterlyReport,
    min_gap_days: 121,
};

pub const BALANCE_SHEET: StockSeriesSpec = StockSeriesSpec {
    key: "balance-sheet",
    label: "資產負債表",
    dataset: "TaiwanStockBalanceSheet",
    prefix: "bs",
    date_field: "date",
    layout: Layout::Long { entity: "type", value: "value" },
    availability: Availability::QuarterlyReport,
    min_gap_days: 121,
};

pub const CASH_FLOW: StockSeriesSpec = StockSeriesSpec {
    key: "cash-flow",
    label: "現金流量表",
    dataset: "TaiwanStockCashFlowsStatement",
    prefix: "cf",
    date_field: "date",
    layout: Layout::Long { entity: "type", value: "value" },
    availability: Availability::QuarterlyReport,
    min_gap_days: 121,
};

pub const DIVIDEND_POLICY: StockSeriesSpec = StockSeriesSpec {
    key: "dividend-policy",
    label: "股利政策",
    dataset: "TaiwanStockDividend",
    prefix: "div",
    date_field: "date",
    layout: Layout::Wide {
        fields: &[
            "CashEarningsDistribution",
            "CashStatutorySurplus",
            "StockEarningsDistribution",
            "StockStatutorySurplus",
            "TotalEmployeeCashDividend",
            "TotalEmployeeStockDividend",
            "ParticipateDistributionOfTotalShares",
        ],
    },
    availability: Availability::SameDay,
    min_gap_days: 25,
};

pub const DAY_TRADING: StockSeriesSpec = StockSeriesSpec {
    key: "day-trading",
    label: "當沖",
    dataset: "TaiwanStockDayTrading",
    prefix: "dt",
    date_field: "date",
    layout: Layout::Wide { fields: &["Volume", "BuyAmount", "SellAmount"] },
    availability: Availability::SameDay,
    min_gap_days: 0,
};

pub const LENDING: StockSeriesSpec = StockSeriesSpec {
    key: "lending",
    label: "借券成交",
    dataset: "TaiwanStockSecuritiesLending",
    prefix: "lend",
    date_field: "date",
    layout: Layout::Custom(lending_daily),
    availability: Availability::SameDay,
    min_gap_days: 0,
};

pub const SBL_BALANCE: StockSeriesSpec = StockSeriesSpec {
    key: "sbl-balance",
    label: "借券賣出餘額",
    dataset: "TaiwanDailyShortSaleBalances",
    prefix: "sbl",
    date_field: "date",
    layout: Layout::Wide {
        fields: &[
            "SBLShortSalesShortSales",
            "SBLShortSalesReturns",
            "SBLShortSalesCurrentDayBalance",
            "SBLShortSalesQuota",
        ],
    },
    availability: Availability::SameDay,
    min_gap_days: 0,
};

pub const SHORT_SUSPENSION: StockSeriesSpec = StockSeriesSpec {
    key: "short-suspension",
    label: "暫停融券",
    dataset: "TaiwanStockMarginShortSaleSuspension",
    prefix: "susp",
    date_field: "date",
    layout: Layout::Custom(suspension_events),
    availability: Availability::SameDay,
    min_gap_days: 25,
};

pub const ALL: &[&StockSeriesSpec] =
    &[&FINANCIALS, &BALANCE_SHEET, &CASH_FLOW, &DIVIDEND_POLICY, &DAY_TRADING, &LENDING, &SBL_BALANCE, &SHORT_SUSPENSION];

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    fn rows(json: &str) -> Vec<Row> {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn quarterly_deadlines() {
        assert_eq!(quarterly_available(d("2026-03-31")), d("2026-05-16"));
        assert_eq!(quarterly_available(d("2026-06-30")), d("2026-08-15"));
        assert_eq!(quarterly_available(d("2026-09-30")), d("2026-11-15"));
        assert_eq!(quarterly_available(d("2025-12-31")), d("2026-04-01"));
    }

    #[test]
    fn long_layout_uses_report_deadline() {
        let r = rows(r#"[{"date": "2026-06-30", "stock_id": "2330", "type": "EPS", "value": 15.36, "origin_name": "基本每股盈餘"},
                         {"date": "2026-06-30", "stock_id": "2330", "type": "Revenue", "value": "1,000"}]"#);
        let pts = FINANCIALS.to_points("2330", &r).unwrap();
        assert_eq!(pts.len(), 2);
        assert_eq!((pts[0].series.as_str(), pts[0].available, pts[0].value), ("fs:EPS", d("2026-08-15"), 15.36));
        assert_eq!(pts[1].value, 1000.0);
    }

    #[test]
    fn lending_is_aggregated_per_day() {
        let r = rows(r#"[{"date": "2026-11-25", "volume": 100, "fee_rate": 2.0}, {"date": "2026-11-25", "volume": 300, "fee_rate": 4.0}]"#);
        let pts = LENDING.to_points("2330", &r).unwrap();
        let get = |s: &str| pts.iter().find(|p| p.series == s).unwrap().value;
        assert_eq!((get("lend:volume"), get("lend:trades"), get("lend:fee_rate")), (400.0, 2.0, 3.5));
    }

    #[test]
    fn unparseable_rows_report_fields() {
        let r = rows(r#"[{"date": "2026-11-25", "Something": 1}]"#);
        let err = DAY_TRADING.to_points("2330", &r).unwrap_err().to_string();
        assert!(err.contains("Something"), "{err}");
    }
}

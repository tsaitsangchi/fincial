//! 大盤層級的資料集：把 FinMind 的表格資料轉成 `SeriesPoint`。
//!
//! 每個 [`SeriesSpec`] 描述一個「資料集 + data_id」：哪些欄位組成實體名稱、
//! 哪些欄位是數值。一列資料會展開成多個點，`series_id` 為
//! `前綴:實體:欄位`，例如 `fut_inst:TX:外資:long_open_interest_balance_volume`。

use chrono::NaiveDate;
use fincial_core::SeriesPoint;
use serde_json::{Map, Value};

use crate::finmind::{FinMindError, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SeriesSpec {
    /// `series_id` 的前綴
    pub prefix: &'static str,
    pub dataset: &'static str,
    pub data_id: Option<&'static str>,
    /// 組成實體名稱的欄位（以 `:` 串接）
    pub entity_fields: &'static [&'static str],
    pub value_fields: &'static [&'static str],
    /// 略過 0 與負值（資料來源用來代表缺值，例如匯率）
    pub positive_only: bool,
}

impl SeriesSpec {
    /// 寫入 `sync_log` 時用的鍵。
    pub fn sync_key(&self) -> &'static str {
        self.data_id.unwrap_or("*")
    }

    pub fn label(&self) -> String {
        match self.data_id {
            Some(id) => format!("{} {id}", self.dataset),
            None => self.dataset.to_string(),
        }
    }

    /// 把 FinMind 回傳的資料列展開成序列點。
    pub fn to_points(&self, rows: &[Map<String, Value>]) -> Result<Vec<SeriesPoint>> {
        let mut out = Vec::with_capacity(rows.len() * self.value_fields.len());
        for row in rows {
            let date = row_date(row)?;
            let mut entity = Vec::with_capacity(self.entity_fields.len());
            for f in self.entity_fields {
                entity.push(text(row, f)?);
            }
            let entity = entity.join(":");
            for field in self.value_fields {
                let Some(value) = row.get(*field).and_then(Value::as_f64) else { continue };
                if !value.is_finite() || (self.positive_only && value <= 0.0) {
                    continue;
                }
                out.push(SeriesPoint {
                    series_id: if entity.is_empty() { format!("{}:{field}", self.prefix) } else { format!("{}:{entity}:{field}", self.prefix) },
                    date,
                    value,
                });
            }
        }
        Ok(out)
    }
}

const US_FIELDS: &[&str] = &["Open", "High", "Low", "Close", "Adj_Close", "Volume"];

const fn us(ticker: &'static str) -> SeriesSpec {
    SeriesSpec {
        prefix: "us",
        dataset: "USStockPrice",
        data_id: Some(ticker),
        entity_fields: &["stock_id"],
        value_fields: US_FIELDS,
        positive_only: true,
    }
}

/// 判斷大盤多空用的所有序列。
pub const MARKET_SPECS: &[SeriesSpec] = &[
    // 含息報酬指數：計算未來 10 日報酬的標籤
    SeriesSpec {
        prefix: "tri",
        dataset: "TaiwanStockTotalReturnIndex",
        data_id: Some("TAIEX"),
        entity_fields: &["stock_id"],
        value_fields: &["price"],
        positive_only: true,
    },
    SeriesSpec {
        prefix: "tri",
        dataset: "TaiwanStockTotalReturnIndex",
        data_id: Some("TPEx"),
        entity_fields: &["stock_id"],
        value_fields: &["price"],
        positive_only: true,
    },
    // 整體三大法人買賣金額（元）
    SeriesSpec {
        prefix: "inst",
        dataset: "TaiwanStockTotalInstitutionalInvestors",
        data_id: None,
        entity_fields: &["name"],
        value_fields: &["buy", "sell"],
        positive_only: false,
    },
    // 整體融資融券（張數；MarginPurchaseMoney 為金額）
    SeriesSpec {
        prefix: "margin",
        dataset: "TaiwanStockTotalMarginPurchaseShortSale",
        data_id: None,
        entity_fields: &["name"],
        value_fields: &["TodayBalance", "YesBalance", "buy", "sell", "Return"],
        positive_only: false,
    },
    // 台指期三大法人（2018-06 起）
    fut_inst("TX"),
    // 小台、電子期、金融期三大法人
    fut_inst("MTX"),
    fut_inst("TE"),
    fut_inst("TF"),
    // 美國公債殖利率（%）
    bond("United States 3-Month"),
    bond("United States 2-Year"),
    bond("United States 10-Year"),
    bond("United States 30-Year"),
    // 主要央行利率（%）
    rate("FED"),
    rate("ECB"),
    rate("BOJ"),
    rate("PBOC"),
    // 原油（美元／桶）
    crude("WTI"),
    crude("Brent"),
    // 台指選擇權三大法人：買權／賣權的多空成交量與未平倉量
    SeriesSpec {
        prefix: "opt_inst",
        dataset: "TaiwanOptionInstitutionalInvestors",
        data_id: Some("TXO"),
        entity_fields: &["option_id", "call_put", "institutional_investors"],
        value_fields: &[
            "long_deal_volume",
            "short_deal_volume",
            "long_open_interest_balance_volume",
            "short_open_interest_balance_volume",
        ],
        positive_only: false,
    },
    // 美股（日期為美國交易日）
    us("^GSPC"),
    us("^IXIC"),
    us("^SOX"),
    us("^VIX"),
    us("TSM"),
    // 新台幣匯率（臺灣銀行牌告；0 或負值代表缺值）。韓元只有現金匯率，
    // 人民幣即期 2013 年才開始，所以亞洲貨幣的交叉匯率用現金買入價計算
    fx("USD"),
    fx("JPY"),
    fx("KRW"),
    fx("CNY"),
    fx("EUR"),
    fx("HKD"),
    fx("GBP"),
    fx("AUD"),
    fx("SGD"),
];

const FUT_INST_FIELDS: &[&str] = &[
    "long_deal_volume",
    "long_deal_amount",
    "short_deal_volume",
    "short_deal_amount",
    "long_open_interest_balance_volume",
    "long_open_interest_balance_amount",
    "short_open_interest_balance_volume",
    "short_open_interest_balance_amount",
];

const fn fut_inst(id: &'static str) -> SeriesSpec {
    SeriesSpec {
        prefix: "fut_inst",
        dataset: "TaiwanFuturesInstitutionalInvestors",
        data_id: Some(id),
        entity_fields: &["futures_id", "institutional_investors"],
        value_fields: FUT_INST_FIELDS,
        positive_only: false,
    }
}

const fn bond(name: &'static str) -> SeriesSpec {
    SeriesSpec { prefix: "bond", dataset: "GovernmentBondsYield", data_id: Some(name), entity_fields: &["name"], value_fields: &["value"], positive_only: false }
}

const fn rate(code: &'static str) -> SeriesSpec {
    SeriesSpec { prefix: "rate", dataset: "InterestRate", data_id: Some(code), entity_fields: &["country"], value_fields: &["interest_rate"], positive_only: false }
}

const fn crude(name: &'static str) -> SeriesSpec {
    SeriesSpec { prefix: "crude", dataset: "CrudeOilPrices", data_id: Some(name), entity_fields: &["name"], value_fields: &["price"], positive_only: true }
}

const fn fx(currency: &'static str) -> SeriesSpec {
    SeriesSpec {
        prefix: "fx",
        dataset: "TaiwanExchangeRate",
        data_id: Some(currency),
        entity_fields: &["currency"],
        value_fields: &["spot_buy", "spot_sell", "cash_buy", "cash_sell"],
        positive_only: true,
    }
}

/// 用一般日 K 表（`daily_bars`）儲存的大盤指數。
pub const MARKET_INDEX_IDS: &[&str] = &["TAIEX", "TPEx"];

fn row_date(row: &Map<String, Value>) -> Result<NaiveDate> {
    let s = text(row, "date")?;
    // 部分資料集的日期帶時間，只取前 10 個字元
    let day = s.get(..10).unwrap_or(&s);
    fincial_core::parse_date(day).map_err(|e| FinMindError::Decode(format!("日期 {s:?}：{e}")))
}

fn text(row: &Map<String, Value>, field: &str) -> Result<String> {
    match row.get(field) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(Value::Number(n)) => Ok(n.to_string()),
        _ => Err(FinMindError::Decode(format!("缺少欄位 {field}"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows(json: &str) -> Vec<Map<String, Value>> {
        serde_json::from_str(json).unwrap()
    }

    fn spec(prefix: &str) -> &'static SeriesSpec {
        MARKET_SPECS.iter().find(|s| s.prefix == prefix).unwrap()
    }

    #[test]
    fn institutional_rows_expand_by_name_and_field() {
        let r = rows(
            r#"[{"buy": 457832326822, "date": "2026-11-25", "name": "Foreign_Investor", "sell": 581487124975},
                {"buy": 0, "date": "2026-11-25", "name": "Foreign_Dealer_Self", "sell": 0}]"#,
        );
        let pts = spec("inst").to_points(&r).unwrap();
        assert_eq!(pts.len(), 4, "0 不是缺值，要保留");
        assert_eq!(pts[0].series_id, "inst:Foreign_Investor:buy");
        assert_eq!(pts[0].value, 457_832_326_822.0);
        assert_eq!(pts[1].series_id, "inst:Foreign_Investor:sell");
    }

    #[test]
    fn futures_entity_joins_two_fields() {
        let r = rows(
            r#"[{"futures_id": "TX", "date": "2026-11-25", "institutional_investors": "外資",
                 "long_deal_volume": 140910, "long_deal_amount": 1081806404,
                 "short_deal_volume": 143418, "short_deal_amount": 1103244795,
                 "long_open_interest_balance_volume": 11439, "long_open_interest_balance_amount": 87247894,
                 "short_open_interest_balance_volume": 117148, "short_open_interest_balance_amount": 893255233}]"#,
        );
        let pts = spec("fut_inst").to_points(&r).unwrap();
        assert_eq!(pts.len(), 8);
        let oi = pts
            .iter()
            .find(|p| p.series_id == "fut_inst:TX:外資:short_open_interest_balance_volume")
            .unwrap();
        assert_eq!(oi.value, 117_148.0);
    }

    #[test]
    fn fx_skips_missing_sentinels() {
        let r = rows(
            r#"[{"date": "2010-02-12", "currency": "USD", "cash_buy": -1, "cash_sell": -1, "spot_buy": 32.0, "spot_sell": 32.1}]"#,
        );
        let pts = spec("fx").to_points(&r).unwrap();
        let ids: Vec<_> = pts.iter().map(|p| p.series_id.as_str()).collect();
        assert_eq!(ids, ["fx:USD:spot_buy", "fx:USD:spot_sell"]);
    }

    #[test]
    fn rejects_rows_without_date() {
        let r = rows(r#"[{"name": "x", "buy": 1, "sell": 2}]"#);
        assert!(spec("inst").to_points(&r).is_err());
    }
}

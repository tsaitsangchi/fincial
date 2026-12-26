//! FinMind v4 API 客戶端。
//!
//! 文件：<https://finmind.github.io/>。未帶 token 也能使用，但額度較低；
//! 設定環境變數 `FINMIND_TOKEN` 可提高每小時請求上限。

use std::collections::BTreeMap;

use chrono::NaiveDate;
use fincial_core::{DailyBar, Delisting, DividendEvent, DividendKind, Market, Security, decimal};
use rust_decimal::Decimal;
use serde::Deserialize;
use serde::de::DeserializeOwned;

pub const DEFAULT_BASE_URL: &str = "https://api.finmindtrade.com/api/v4";

pub const DATASET_STOCK_INFO: &str = "TaiwanStockInfo";
pub const DATASET_DELISTING: &str = "TaiwanStockDelisting";
pub const DATASET_PRICE: &str = "TaiwanStockPrice";
pub const DATASET_DIVIDEND_RESULT: &str = "TaiwanStockDividendResult";
pub const DATASET_OPTION: &str = "TaiwanOptionDaily";

/// 補跑時同步只抓到這一天（YYYY-MM-DD）的環境變數：`fincial daily --catch-up` 設定給同步子程序，
/// 讓漏跑後隔天才補跑時，不會混入之後（甚至盤中）的資料。
pub const SYNC_UNTIL_ENV: &str = "FINCIAL_SYNC_UNTIL";
/// 那一天的交易在台股收盤後才開始的海外資料：正常 22:30 的更新還拿不到當天的，補跑時只抓到前一天。
const OVERSEAS: [&str; 5] = ["USStockPrice", "GovernmentBondsYield", "InterestRate", "CrudeOilPrices", "GoldPrice"];

/// 依補跑上限 `until` 調整請求的結束日；回傳 None 代表開始日已超過上限、不必送出請求。
/// 沒有日期的資料（基本資料、下市名單、分割等）不受影響。
fn capped_end(dataset: &str, start: Option<NaiveDate>, end: Option<NaiveDate>, until: Option<NaiveDate>) -> Option<Option<NaiveDate>> {
    let Some(until) = until.filter(|_| start.is_some() || end.is_some()) else {
        return Some(end);
    };
    let until = if OVERSEAS.contains(&dataset) { until.pred_opt().unwrap_or(until) } else { until };
    if start.is_some_and(|s| s > until) {
        return None;
    }
    Some(Some(end.map_or(until, |e| e.min(until))))
}

#[derive(Debug, thiserror::Error)]
pub enum FinMindError {
    #[error("網路請求失敗：{0}")]
    Http(#[from] reqwest::Error),
    #[error("FinMind 額度已用完（HTTP 402），請稍後再試或設定 FINMIND_TOKEN")]
    QuotaExceeded,
    #[error("FinMind 回傳錯誤（status {status}）：{msg}")]
    Api { status: i64, msg: String },
    #[error("FinMind 資料格式錯誤：{0}")]
    Decode(String),
}

pub type Result<T> = std::result::Result<T, FinMindError>;

pub struct FinMindClient {
    http: reqwest::Client,
    base_url: String,
    token: Option<String>,
}

impl FinMindClient {
    pub fn new(token: Option<String>) -> Result<Self> {
        Self::with_base_url(DEFAULT_BASE_URL, token)
    }

    /// 讀取環境變數 `FINMIND_TOKEN`（空字串視為未設定）。
    pub fn from_env() -> Result<Self> {
        let token = std::env::var("FINMIND_TOKEN").ok().filter(|t| !t.trim().is_empty());
        Self::new(token)
    }

    pub fn with_base_url(base_url: impl Into<String>, token: Option<String>) -> Result<Self> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("fincial/", env!("CARGO_PKG_VERSION")))
            .timeout(std::time::Duration::from_secs(60))
            .build()?;
        Ok(Self { http, base_url: base_url.into(), token })
    }

    pub fn has_token(&self) -> bool {
        self.token.is_some()
    }

    /// 呼叫 `GET /data`，回傳 `data` 陣列。
    pub async fn fetch<T: DeserializeOwned>(
        &self,
        dataset: &str,
        data_id: Option<&str>,
        start: Option<NaiveDate>,
        end: Option<NaiveDate>,
    ) -> Result<Vec<T>> {
        let until = std::env::var(SYNC_UNTIL_ENV).ok().and_then(|s| s.parse().ok());
        let Some(end) = capped_end(dataset, start, end, until) else {
            return Ok(Vec::new());
        };
        let mut query: Vec<(&str, String)> = vec![("dataset", dataset.to_string())];
        if let Some(id) = data_id {
            query.push(("data_id", id.to_string()));
        }
        if let Some(d) = start {
            query.push(("start_date", d.format("%Y-%m-%d").to_string()));
        }
        if let Some(d) = end {
            query.push(("end_date", d.format("%Y-%m-%d").to_string()));
        }

        let mut req = self.http.get(format!("{}/data", self.base_url)).query(&query);
        if let Some(token) = &self.token {
            req = req.bearer_auth(token);
        }
        let resp = req.send().await?;
        if resp.status() == reqwest::StatusCode::PAYMENT_REQUIRED {
            return Err(FinMindError::QuotaExceeded);
        }
        let body = resp.text().await?;
        parse_envelope(&body)
    }

    /// 全部證券基本資料（同一檔的多個產業分類會合併）。
    pub async fn securities(&self) -> Result<Vec<Security>> {
        let rows: Vec<StockInfoRow> = self.fetch(DATASET_STOCK_INFO, None, None, None).await?;
        merge_stock_info(rows)
    }

    pub async fn delistings(&self) -> Result<Vec<Delisting>> {
        let rows: Vec<DelistingRow> = self.fetch(DATASET_DELISTING, None, None, None).await?;
        rows.into_iter().map(TryInto::try_into).collect()
    }

    /// 一種選擇權（例如 TXO）一天的行情，一個請求；免費版一次一種。平日 16:30 更新
    /// （期交所自己的公開介面要到隔天早上才有）
    pub async fn options(&self, id: &str, day: NaiveDate) -> Result<Vec<OptionDaily>> {
        self.fetch(DATASET_OPTION, Some(id), Some(day), Some(day)).await
    }

    /// 日 K（原始價格），依日期遞增。
    pub async fn daily_bars(
        &self,
        stock_id: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<Vec<DailyBar>> {
        let rows: Vec<PriceRow> =
            self.fetch(DATASET_PRICE, Some(stock_id), Some(start), Some(end)).await?;
        let mut bars = rows.into_iter().map(TryInto::try_into).collect::<Result<Vec<DailyBar>>>()?;
        bars.sort_by_key(|b| b.date);
        Ok(bars)
    }

    /// 日 K（依日期遞增），加上「參考價和前一天的收盤對不上」的日子（除權息、減資那天）。
    /// 只能看回傳的日子之間，所以要多抓已經有的最後一天
    pub async fn daily_bars_and_events(
        &self,
        stock_id: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<(Vec<DailyBar>, Vec<NaiveDate>)> {
        let mut rows: Vec<PriceRow> =
            self.fetch(DATASET_PRICE, Some(stock_id), Some(start), Some(end)).await?;
        rows.sort_by(|a, b| a.date.cmp(&b.date));
        let mut events = Vec::new();
        for w in rows.windows(2) {
            if price_event(w[0].close, w[1].close, w[1].spread) {
                events.push(date(&w[1].date)?);
            }
        }
        let bars = rows.into_iter().map(TryInto::try_into).collect::<Result<Vec<DailyBar>>>()?;
        Ok((bars, events))
    }

    /// 除權息結果，依日期遞增。
    pub async fn dividend_events(
        &self,
        stock_id: &str,
        start: NaiveDate,
        end: NaiveDate,
    ) -> Result<Vec<DividendEvent>> {
        let rows: Vec<DividendResultRow> =
            self.fetch(DATASET_DIVIDEND_RESULT, Some(stock_id), Some(start), Some(end)).await?;
        let mut events =
            rows.into_iter().map(TryInto::try_into).collect::<Result<Vec<DividendEvent>>>()?;
        events.sort_by_key(|e| e.date);
        Ok(events)
    }
}

#[derive(Deserialize)]
struct Envelope<T> {
    #[serde(default = "Vec::new")]
    data: Vec<T>,
}

#[derive(Deserialize)]
struct StatusOnly {
    status: i64,
    #[serde(default)]
    msg: String,
}

fn parse_envelope<T: DeserializeOwned>(body: &str) -> Result<Vec<T>> {
    // 先只看 status：錯誤回應的 data 欄位格式不固定
    let head: StatusOnly = serde_json::from_str(body)
        .map_err(|e| FinMindError::Decode(format!("{e}；內容開頭：{}", preview(body))))?;
    if head.status != 200 {
        if head.status == 402 {
            return Err(FinMindError::QuotaExceeded);
        }
        return Err(FinMindError::Api { status: head.status, msg: head.msg });
    }
    let env: Envelope<T> =
        serde_json::from_str(body).map_err(|e| FinMindError::Decode(e.to_string()))?;
    Ok(env.data)
}

fn preview(s: &str) -> String {
    s.chars().take(200).collect()
}

// ---- 原始資料列（欄位名稱與 FinMind 相同）----

#[derive(Debug, Deserialize)]
struct StockInfoRow {
    industry_category: String,
    stock_id: String,
    stock_name: String,
    #[serde(rename = "type")]
    market: String,
    date: String,
}

#[derive(Debug, Deserialize)]
struct DelistingRow {
    date: String,
    stock_id: String,
    stock_name: String,
}

#[derive(Debug, Deserialize)]
struct PriceRow {
    date: String,
    stock_id: String,
    #[serde(rename = "Trading_Volume")]
    volume: i64,
    #[serde(rename = "Trading_money")]
    money: i64,
    open: f64,
    max: f64,
    min: f64,
    close: f64,
    /// 漲跌價差（收盤 − 參考價）。除權息、減資那天 FinMind 給 0，所以「收盤 − 漲跌」和前一天的收盤對不上
    #[serde(default)]
    spread: f64,
    #[serde(rename = "Trading_turnover")]
    turnover: i64,
}

#[derive(Debug, Deserialize)]
struct DividendResultRow {
    date: String,
    stock_id: String,
    before_price: f64,
    reference_price: f64,
    stock_and_cache_dividend: f64,
    stock_or_cache_dividend: String,
}

/// 參考價（收盤 − 漲跌）和前一天的收盤差超過 0.05%（至少 0.01 元）：除權息、減資那天。沒有成交（收盤 0）的不算
pub fn price_event(prev_close: f64, close: f64, spread: f64) -> bool {
    prev_close > 0.0 && close > 0.0 && (prev_close - (close - spread)).abs() > (prev_close * 0.0005).max(0.01)
}

fn date(s: &str) -> Result<NaiveDate> {
    fincial_core::parse_date(s).map_err(|e| FinMindError::Decode(format!("日期 {s:?}：{e}")))
}

fn num(x: f64, field: &str) -> Result<Decimal> {
    decimal::from_f64(x).ok_or_else(|| FinMindError::Decode(format!("{field} 不是有效數值：{x}")))
}

fn merge_stock_info(rows: Vec<StockInfoRow>) -> Result<Vec<Security>> {
    let mut by_id: BTreeMap<String, Security> = BTreeMap::new();
    for r in rows {
        // 類股指數的日期是字串 "None"，視為沒有日期
        let info_date = fincial_core::parse_date(&r.date).ok();
        let entry = by_id.entry(r.stock_id.clone()).or_insert_with(|| Security {
            stock_id: r.stock_id.clone(),
            name: r.stock_name.clone(),
            market: Market::from(r.market.as_str()),
            industries: Vec::new(),
            info_date,
        });
        // 同一代號若有多筆，以較新的名稱與市場為準
        if info_date > entry.info_date {
            entry.name = r.stock_name;
            entry.market = Market::from(r.market.as_str());
            entry.info_date = info_date;
        }
        let ind = r.industry_category.trim();
        if !ind.is_empty() && !entry.industries.iter().any(|i| i == ind) {
            entry.industries.push(ind.to_string());
        }
    }
    Ok(by_id
        .into_values()
        .map(|mut s| {
            s.industries.sort();
            s
        })
        .collect())
}

impl TryFrom<DelistingRow> for Delisting {
    type Error = FinMindError;
    fn try_from(r: DelistingRow) -> Result<Self> {
        Ok(Delisting { date: date(&r.date)?, stock_id: r.stock_id, name: r.stock_name })
    }
}

impl TryFrom<PriceRow> for DailyBar {
    type Error = FinMindError;
    fn try_from(r: PriceRow) -> Result<Self> {
        Ok(DailyBar {
            date: date(&r.date)?,
            open: num(r.open, "open")?,
            high: num(r.max, "max")?,
            low: num(r.min, "min")?,
            close: num(r.close, "close")?,
            stock_id: r.stock_id,
            volume: r.volume,
            turnover: r.money,
            trades: r.turnover,
        })
    }
}

impl TryFrom<DividendResultRow> for DividendEvent {
    type Error = FinMindError;
    fn try_from(r: DividendResultRow) -> Result<Self> {
        Ok(DividendEvent {
            date: date(&r.date)?,
            before_price: num(r.before_price, "before_price")?,
            reference_price: num(r.reference_price, "reference_price")?,
            amount: num(r.stock_and_cache_dividend, "stock_and_cache_dividend")?,
            kind: DividendKind::from(r.stock_or_cache_dividend.as_str()),
            stock_id: r.stock_id,
        })
    }
}

/// 選擇權一個契約、一個交易時段一天的行情；沒有成交、沒有結算價寫成 0
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct OptionDaily {
    pub date: NaiveDate,
    /// 到期年月（週別），例如 202612、202612W4
    pub contract_date: String,
    pub strike_price: f64,
    /// call、put
    pub call_put: String,
    pub close: f64,
    pub volume: f64,
    pub settlement_price: f64,
    /// position（一般交易時段）、after_market
    pub trading_session: String,
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    #[test]
    fn catch_up_caps_end_dates() {
        let d = |s: &str| NaiveDate::parse_from_str(s, "%Y-%m-%d").unwrap();
        let until = Some(d("2026-12-01"));
        // 沒有補跑：原樣
        assert_eq!(capped_end(DATASET_PRICE, Some(d("2026-11-01")), None, None), Some(None));
        // 台股：結束日最多到那一天；沒有結束日的也補上
        assert_eq!(capped_end(DATASET_PRICE, Some(d("2026-11-01")), Some(d("2026-12-02")), until), Some(Some(d("2026-12-01"))));
        assert_eq!(capped_end(DATASET_PRICE, Some(d("2026-11-01")), None, until), Some(Some(d("2026-12-01"))));
        assert_eq!(capped_end(DATASET_PRICE, Some(d("2026-11-01")), Some(d("2026-11-20")), until), Some(Some(d("2026-11-20"))));
        // 已經是最新的（開始日超過上限）：不送出請求
        assert_eq!(capped_end(DATASET_PRICE, Some(d("2026-12-02")), Some(d("2026-12-02")), until), None);
        // 海外資料：到前一天
        assert_eq!(capped_end("USStockPrice", Some(d("2026-11-01")), Some(d("2026-12-02")), until), Some(Some(d("2026-11-30"))));
        // 沒有日期的資料不受影響
        assert_eq!(capped_end(DATASET_STOCK_INFO, None, None, until), Some(None));
    }

    #[test]
    fn parses_option_rows() {
        let body = r#"{"msg":"success","status":200,"data":[{"date":"2026-12-24","option_id":"TXO","contract_date":"202612W5","strike_price":28000.0,"call_put":"put","open":10.0,"max":12.0,"min":9.0,"close":11.5,"volume":230,"settlement_price":11.4,"open_interest":51,"trading_session":"position"}]}"#;
        let rows: Vec<OptionDaily> = parse_envelope(body).unwrap();
        assert_eq!((rows[0].contract_date.as_str(), rows[0].strike_price, rows[0].settlement_price, rows[0].volume), ("202612W5", 28_000.0, 11.4, 230.0));
        assert_eq!((rows[0].call_put.as_str(), rows[0].trading_session.as_str(), rows[0].date.to_string().as_str()), ("put", "position", "2026-12-24"));
    }

    #[test]
    fn parses_price_rows() {
        let body = r#"{"msg":"success","status":200,"data":[{"date":"2025-06-18","stock_id":"0050","Trading_Volume":252639825,"Trading_money":12002805591,"open":47.5,"max":47.72,"min":47.14,"close":47.57,"spread":0.41,"Trading_turnover":197610}]}"#;
        let rows: Vec<PriceRow> = parse_envelope(body).unwrap();
        let bar = DailyBar::try_from(rows.into_iter().next().unwrap()).unwrap();
        assert_eq!(bar.close, Decimal::from_str("47.57").unwrap());
        assert_eq!(bar.high, Decimal::from_str("47.72").unwrap());
        assert_eq!(bar.turnover, 12_002_805_591);
        assert_eq!(bar.trades, 197_610);
    }

    #[test]
    fn api_errors_are_reported() {
        let body = r#"{"msg":"Your level is register. Please update your user level.","status":400}"#;
        match parse_envelope::<PriceRow>(body) {
            Err(FinMindError::Api { status: 400, msg }) => assert!(msg.contains("level")),
            other => panic!("unexpected: {other:?}"),
        }
        let quota = r#"{"msg":"Requests reach the upper limit.","status":402}"#;
        assert!(matches!(parse_envelope::<PriceRow>(quota), Err(FinMindError::QuotaExceeded)));
    }

    #[test]
    fn merges_duplicate_stock_info() {
        let body = r#"{"msg":"success","status":200,"data":[
            {"industry_category":"半導體業","stock_id":"2330","stock_name":"台積電","type":"twse","date":"2026-11-26"},
            {"industry_category":"電子工業","stock_id":"2330","stock_name":"台積電","type":"twse","date":"2026-11-26"},
            {"industry_category":"光電業","stock_id":"3629","stock_name":"地心引力","type":"tpex","date":"2020-06-03"},
            {"industry_category":"Index","stock_id":"IronSteel","stock_name":"鋼鐵類指數","type":"twse","date":"None"}]}"#;
        let rows: Vec<StockInfoRow> = parse_envelope(body).unwrap();
        let secs = merge_stock_info(rows).unwrap();
        assert_eq!(secs.len(), 3);
        assert_eq!(secs[0].stock_id, "2330");
        assert_eq!(secs[0].industries, vec!["半導體業", "電子工業"]);
        assert_eq!(secs[1].market, Market::Tpex);
        assert_eq!(secs[2].stock_id, "IronSteel");
        assert_eq!(secs[2].info_date, None);
    }

    #[test]
    fn parses_dividend_result() {
        let body = r#"{"msg":"success","status":200,"data":[{"date":"2024-01-17","stock_id":"0050","before_price":131.65,"after_price":128.65,"stock_and_cache_dividend":3.0,"stock_or_cache_dividend":"息","max_price":141.5,"min_price":115.8,"open_price":128.65,"reference_price":128.65}]}"#;
        let rows: Vec<DividendResultRow> = parse_envelope(body).unwrap();
        let ev = DividendEvent::try_from(rows.into_iter().next().unwrap()).unwrap();
        assert_eq!(ev.amount, Decimal::from(3));
        assert_eq!(ev.kind, DividendKind::Cash);
        assert_eq!(ev.reference_price, Decimal::from_str("128.65").unwrap());
    }
}

//! 核心資料型別：與平台、資料庫、資料來源無關。

use std::fmt;
use std::str::FromStr;

use chrono::NaiveDate;
use rust_decimal::Decimal;

pub mod csv;
pub mod decimal;
pub mod portfolio;
pub mod tw;

/// 掛牌市場。
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum Market {
    /// 上市（證交所）
    Twse,
    /// 上櫃（櫃買中心）
    Tpex,
    /// 興櫃
    Emerging,
    /// 資料來源出現的其他值，原樣保留
    Other(String),
}

impl Market {
    pub fn as_str(&self) -> &str {
        match self {
            Market::Twse => "twse",
            Market::Tpex => "tpex",
            Market::Emerging => "emerging",
            Market::Other(s) => s,
        }
    }
}

impl From<&str> for Market {
    fn from(s: &str) -> Self {
        match s {
            "twse" => Market::Twse,
            "tpex" => Market::Tpex,
            "emerging" => Market::Emerging,
            other => Market::Other(other.to_string()),
        }
    }
}

impl fmt::Display for Market {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// 證券基本資料。同一檔可能屬於多個產業分類。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Security {
    pub stock_id: String,
    pub name: String,
    pub market: Market,
    pub industries: Vec<String>,
    /// 資料來源更新這筆資料的日期（類股指數等資料可能沒有）
    pub info_date: Option<NaiveDate>,
}

/// 下市（櫃）紀錄，用來避免倖存者偏差。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Delisting {
    pub stock_id: String,
    pub name: String,
    pub date: NaiveDate,
}

/// 日 K（未還原的原始價格）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DailyBar {
    pub stock_id: String,
    pub date: NaiveDate,
    pub open: Decimal,
    pub high: Decimal,
    pub low: Decimal,
    pub close: Decimal,
    /// 成交股數
    pub volume: i64,
    /// 成交金額（元）
    pub turnover: i64,
    /// 成交筆數
    pub trades: i64,
}

impl DailyBar {
    /// 停牌或無成交日，資料來源可能以 0 價格表示。
    pub fn is_untraded(&self) -> bool {
        self.volume == 0 || self.close.is_zero()
    }
}

/// 除權息種類。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DividendKind {
    /// 除息（現金股利）
    Cash,
    /// 除權（股票股利）
    Stock,
    /// 同時除權除息
    Both,
    Other(String),
}

impl DividendKind {
    pub fn as_str(&self) -> &str {
        match self {
            DividendKind::Cash => "息",
            DividendKind::Stock => "權",
            DividendKind::Both => "權息",
            DividendKind::Other(s) => s,
        }
    }
}

impl From<&str> for DividendKind {
    fn from(s: &str) -> Self {
        match s {
            "息" => DividendKind::Cash,
            "權" => DividendKind::Stock,
            "權息" => DividendKind::Both,
            other => DividendKind::Other(other.to_string()),
        }
    }
}

/// 除權息結果（以除權息交易日為準）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DividendEvent {
    pub stock_id: String,
    /// 除權息交易日
    pub date: NaiveDate,
    /// 除權息前收盤價
    pub before_price: Decimal,
    /// 除權息參考價
    pub reference_price: Decimal,
    /// 權值 + 息值（元／股）
    pub amount: Decimal,
    pub kind: DividendKind,
}

/// 大盤層級的單一數值時間序列中的一個點（例如外資買進金額、S&P 500 收盤價）。
///
/// `series_id` 格式為 `來源:實體:欄位`，例如 `inst:Foreign_Investor:buy`、
/// `us:^GSPC:Close`。日期是資料來源市場的交易日；美股日期比台股晚一個時區，
/// 計算特徵時要自行對齊（台股 t 日收盤時只知道美股 t−1 日的收盤）。
#[derive(Debug, Clone, PartialEq)]
pub struct SeriesPoint {
    pub series_id: String,
    pub date: NaiveDate,
    pub value: f64,
}

/// 某條序列的概況。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeriesInfo {
    pub series_id: String,
    pub count: u64,
    pub first: NaiveDate,
    pub last: NaiveDate,
}

/// 一組特徵的定義（名稱、公式版本、欄位順序）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureSetInfo {
    pub name: String,
    /// 特徵公式版本；公式改變但名稱不變時，靠這個欄位區分新舊資料
    pub version: u32,
    pub columns: Vec<String>,
    /// 寫入資料庫的時間（UTC），讀取時才有值
    pub computed_at: Option<String>,
}

/// 某一天的一個特徵值（缺值不表示）。
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureValue {
    pub date: NaiveDate,
    pub name: String,
    pub value: f64,
}

/// 會讓股價不連續的公司行動（除權息以外）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CorporateActionKind {
    /// 股票分割、面額變更
    Split,
    /// 減資（退還現金或彌補虧損）
    CapitalReduction,
}

impl CorporateActionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            CorporateActionKind::Split => "split",
            CorporateActionKind::CapitalReduction => "capital_reduction",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "split" => Some(CorporateActionKind::Split),
            "capital_reduction" => Some(CorporateActionKind::CapitalReduction),
            _ => None,
        }
    }
}

/// 公司行動：恢復交易當天以 `reference_price` 為漲跌停基準，
/// 前一個交易日收盤價為 `before_price`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CorporateAction {
    pub stock_id: String,
    /// 恢復交易日
    pub date: NaiveDate,
    pub kind: CorporateActionKind,
    pub before_price: Decimal,
    pub reference_price: Decimal,
    /// 資料來源的原因說明（例如「面額變更」、「Cash refund」）
    pub note: String,
}

/// 個股某類法人某天的買賣股數。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StockInstitutional {
    pub stock_id: String,
    pub date: NaiveDate,
    /// Foreign_Investor、Investment_Trust、Dealer_self、Dealer_Hedging 等
    pub investor: String,
    pub buy: i64,
    pub sell: i64,
}

/// 個股融資融券（張）。
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct StockMargin {
    pub stock_id: String,
    pub date: NaiveDate,
    pub margin_buy: i64,
    pub margin_sell: i64,
    pub margin_cash_repay: i64,
    pub margin_balance: i64,
    pub margin_limit: i64,
    pub short_buy: i64,
    pub short_sell: i64,
    pub short_cash_repay: i64,
    pub short_balance: i64,
    /// 融券限額；0 代表當天不能融券
    pub short_limit: i64,
    /// 資券相抵（當沖）
    pub offset: i64,
}

/// 個股本益比、股價淨值比、殖利率（%）。
#[derive(Debug, Clone, PartialEq)]
pub struct StockValuation {
    pub stock_id: String,
    pub date: NaiveDate,
    pub per: f64,
    pub pbr: f64,
    pub dividend_yield: f64,
}

/// 月營收。`published` 是可以開始使用這筆資料的日期。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MonthlyRevenue {
    pub stock_id: String,
    pub year: i32,
    pub month: u32,
    /// 元
    pub revenue: i64,
    /// 實際公布日；資料來源沒有時，用法定期限（次月 10 日）
    pub published: NaiveDate,
}

/// 選股範圍的候選股：每月最後一個交易日依過去成交金額排名，適用到下個月。
///
/// 候選池比最終範圍大（例如前 150 名），資料完整的才依流動性取最終名次。
#[derive(Debug, Clone, PartialEq)]
pub struct UniverseMember {
    pub rebalance_date: NaiveDate,
    pub stock_id: String,
    /// 候選池中的流動性名次，1 = 成交金額最高
    pub liquidity_rank: u32,
    /// 平均每日成交金額（元）
    pub avg_turnover: f64,
    /// 調整日當時，預測所需的資料是否齊全
    pub complete: bool,
    /// 最終範圍的名次；`None` 代表沒有入選（資料不完整或名次在範圍外）
    pub rank: Option<u32>,
}

impl UniverseMember {
    pub fn selected(&self) -> bool {
        self.rank.is_some()
    }
}

/// 個股面板的一列：某交易日、某檔選股範圍內的股票的特徵與標籤。
/// `values` 依特徵組的欄位順序排列，`None` 代表缺值。
#[derive(Debug, Clone, PartialEq)]
pub struct StockPanelRow {
    pub date: NaiveDate,
    pub stock_id: String,
    pub industry: String,
    pub values: Vec<Option<f64>>,
}

/// 一筆風險預測（紙上交易紀錄）。
#[derive(Debug, Clone, PartialEq)]
pub struct RiskPrediction {
    /// 依據的資料日期（t 收盤）
    pub date: NaiveDate,
    /// `market` 或 `stock`
    pub scope: String,
    /// `TAIEX` 或股票代號
    pub id: String,
    pub metric: String,
    pub value: f64,
    pub model_version: String,
}

/// 一個已訓練的風險模型（係數以 JSON 描述）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RiskModelRow {
    pub model_version: String,
    pub name: String,
    pub trained_through: NaiveDate,
    pub spec: String,
}

/// 個股外資持股（證交所／櫃買中心每日公布）。
#[derive(Debug, Clone, PartialEq)]
pub struct StockShareholding {
    pub stock_id: String,
    pub date: NaiveDate,
    /// 外資持有股數
    pub foreign_shares: i64,
    /// 外資持股比例（%）
    pub foreign_ratio: f64,
    /// 發行股數
    pub shares_issued: i64,
    /// 外資投資上限比例（%）
    pub foreign_limit_ratio: f64,
}

/// 個股的一般數值序列（財報、借券、當沖、股利政策等）中的一個點。
///
/// `series` 格式為 `來源:欄位`（例如 `fs:EPS`、`sbl:balance`）。`available` 是可以開始
/// 使用的日期：每日資料等於 `date`；季報為法定公布期限。
#[derive(Debug, Clone, PartialEq)]
pub struct StockSeriesPoint {
    pub stock_id: String,
    pub series: String,
    pub date: NaiveDate,
    pub available: NaiveDate,
    pub value: f64,
}

/// 解析 `YYYY-MM-DD`。
pub fn parse_date(s: &str) -> Result<NaiveDate, chrono::ParseError> {
    NaiveDate::from_str(s)
}

//! 證交所、櫃買中心授權給「政府資料開放平臺」（data.gov.tw，政府資料開放授權條款第 1 版）的全市場個股資料：
//! 一個請求就有最新一個交易日全部上市（或上櫃）股票，免費、不用帳號。
//!
//! 2026-12-22 起每晚的每日資料先用官方的全市場表格補，不用向 FinMind 逐檔等額度。2026-12-26 改成只讀授權的網址：
//! 兩個網站的使用條款不准用程式下載網頁上的資料，授權給政府資料開放平臺的不受限。換之前和資料庫逐筆比對過（docs/DATA_SOURCES.md）。
//! 沒有授權表格的——上市的法人、外資持股、借券賣出餘額，兩個市場的當沖、借券成交——向 FinMind 逐檔拿，
//! 傍晚先分批拿好（`ahead.rs`），晚上不用等。
//!
//! 只補「接得上」的：這一檔的這種資料已經同步到前一個交易日，才寫當天的、把同步進度往後推。其他的（剛進候選池、停牌很久、
//! 官方當天沒有這一檔、網站抓不到、格式變了、還沒公布完）都不動，後面照舊向 FinMind 逐檔抓——官方網站出問題時只是變慢，不會少資料。
//! 授權的表格只有最新一天：電腦關著漏掉的日子也是 FinMind 逐檔補（一檔一個請求就有一整段）。
//!
//! 每個網站每次請求至少間隔 [`GAP`]（證交所限制 5 秒 3 次）；兩個網站輪流問。

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Bound::Excluded;
use std::time::Duration;

use chrono::{Days, NaiveDate};
use fincial_core::{DailyBar, StockInstitutional, StockMargin, StockSeriesPoint, StockShareholding, StockValuation, csv, decimal};
use fincial_storage::{StockStorage, Storage, StorageError};
use serde_json::json;

use crate::finmind::{FinMindClient, FinMindError, price_event};
use crate::stock_series;
use crate::sync::{PRICE_EVENT, StockDataset};
use crate::twse::Twse;

/// 同一個網站兩次請求至少隔這麼久
pub const GAP: Duration = Duration::from_secs(4);
const TIMEOUT_SECS: u64 = 60;
/// 至少這麼多檔需要，才用全市場資料（比這少的話 FinMind 逐檔抓更快）
const MIN_STOCKS: usize = 20;
/// 認交易日往回看幾天
const LOOK_BACK: u64 = 90;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Market {
    Twse,
    Tpex,
}

impl Market {
    pub const ALL: [Market; 2] = [Market::Twse, Market::Tpex];
    pub fn label(self) -> &'static str {
        match self {
            Market::Twse => "證交所",
            Market::Tpex => "櫃買中心",
        }
    }
}

/// 每天公布一次、一張表就有全市場的資料
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Price,
    Institutional,
    Margin,
    Valuation,
    Shareholding,
    SblBalance,
}

impl Kind {
    pub const ALL: [Kind; 6] = [Kind::Price, Kind::Institutional, Kind::Margin, Kind::Valuation, Kind::Shareholding, Kind::SblBalance];

    pub fn dataset(self) -> StockDataset {
        match self {
            Kind::Price => StockDataset::Price,
            Kind::Institutional => StockDataset::Institutional,
            Kind::Margin => StockDataset::Margin,
            Kind::Valuation => StockDataset::Valuation,
            Kind::Shareholding => StockDataset::Shareholding,
            Kind::SblBalance => StockDataset::Series(&stock_series::SBL_BALANCE),
        }
    }

    /// 至少要有這麼多檔 4 碼的股票，不然當作還沒公布完。定在 2024-08 到 2026-12 抽 50 天裡實際最少那天的三分之二左右：
    /// 法人的表只列當天有買賣的股票，全面跌停的 2025-04-07 最少（證交所 908、櫃買中心 519 檔），其他的表最少 994、702 檔
    fn min_stocks(self, m: Market) -> usize {
        match (self, m) {
            (_, Market::Twse) => 700,
            (Kind::Institutional, Market::Tpex) => 350,
            (_, Market::Tpex) => 480,
        }
    }
}

/// 授權的網址（data.gov.tw 列的）。沒有授權表格的是 `None`，向 FinMind 逐檔拿
pub fn url(k: Kind, m: Market) -> Option<&'static str> {
    Some(match (k, m) {
        (Kind::Price, Market::Twse) => "https://www.twse.com.tw/exchangeReport/STOCK_DAY_ALL?response=open_data",
        (Kind::Margin, Market::Twse) => "https://www.twse.com.tw/exchangeReport/MI_MARGN?response=open_data&selectType=ALL",
        (Kind::Valuation, Market::Twse) => "https://www.twse.com.tw/rwd/zh/afterTrading/BWIBBU_d?response=open_data",
        (_, Market::Twse) => return None,
        // 「上櫃股票收盤行情」那張的成交量沒有零股，要用「上櫃股票行情」這張
        (Kind::Price, Market::Tpex) => "https://www.tpex.org.tw/web/stock/aftertrading/DAILY_CLOSE_quotes/stk_quote_result.php?l=zh-tw&o=data",
        (Kind::Institutional, Market::Tpex) => "https://www.tpex.org.tw/web/stock/3insti/DAILY_TradE/3itrade_hedge_result.php?l=zh-tw&se=EW&t=D&o=data",
        (Kind::Margin, Market::Tpex) => "https://www.tpex.org.tw/web/stock/margin_trading/margin_balance/margin_bal_result.php?l=zh-tw&o=data",
        (Kind::Valuation, Market::Tpex) => "https://www.tpex.org.tw/web/stock/aftertrading/peratio_analysis/pera_result.php?l=zh-tw&o=data",
        (Kind::Shareholding, Market::Tpex) => "https://www.tpex.org.tw/web/stock/3insti/qfii/qfii_result.php?l=zh-tw&o=data",
        (Kind::SblBalance, Market::Tpex) => "https://www.tpex.org.tw/web/stock/margin_trading/margin_sbl/margin_sbl_result.php?l=zh-tw&o=data",
    })
}

/// 證交所「每日市場成交資訊」：這個月每一天
pub const MONTH: &str = "https://www.twse.com.tw/exchangeReport/FMTQIK?response=open_data";

// ---------------------------------------------------------------- 讀表格

/// 下載的一張表：檔名（上市融資融券的表裡沒有日期，日期寫在檔名）和 CSV 內容
#[derive(Debug, Clone, Default)]
pub struct Page {
    pub file: String,
    pub body: String,
}

/// 一檔股票一天的一種資料
#[derive(Debug, Clone, PartialEq)]
pub enum Row {
    /// `change`：漲跌價差（收盤 − 參考價）。櫃買中心在除權息、減資那天寫除息、除權、除權息，是 `None`；
    /// 證交所這張表那天寫 0（不比價），和前一天的收盤對不上就認得出來（[`mark_event`]）
    Price { bar: DailyBar, change: Option<f64> },
    Institutional(Vec<StockInstitutional>),
    Margin(StockMargin),
    Valuation(StockValuation),
    Shareholding(StockShareholding),
    Series(Vec<StockSeriesPoint>),
}

/// 股票代號 → 那天的資料
pub type Table = BTreeMap<String, Row>;
type Parsed<T> = std::result::Result<T, String>;

/// 有欄位名稱的一張表。欄位照名稱找，順序換了也讀得對；少了要的欄位就整張不用
struct Sheet {
    head: Vec<String>,
    rows: Vec<Vec<String>>,
}

impl Sheet {
    fn read(body: &str) -> Parsed<Sheet> {
        let mut rows = csv::rows(body);
        if rows.is_empty() {
            return Err("網站回了空的內容".into());
        }
        let head: Vec<String> = rows.remove(0).iter().map(|h| h.split_whitespace().collect()).collect();
        if rows.iter().any(|r| r.len() < head.len()) {
            return Err("有一列的欄數不對".into());
        }
        Ok(Sheet { head, rows })
    }

    fn at<const N: usize>(&self, names: [&str; N]) -> Parsed<[usize; N]> {
        let mut out = [0; N];
        for (o, name) in out.iter_mut().zip(names) {
            let mut found = self.head.iter().enumerate().filter(|(_, h)| h.as_str() == name).map(|(i, _)| i);
            *o = found.next().ok_or_else(|| format!("欄位變了：找不到「{name}」"))?;
            if found.next().is_some() {
                return Err(format!("欄位變了：有兩個「{name}」"));
            }
        }
        Ok(out)
    }

    /// 第一欄（日期或資料日期）寫的是哪一天；每一列都要一樣
    fn day(&self) -> Parsed<NaiveDate> {
        if !self.head.first().is_some_and(|h| h.ends_with("日期")) {
            return Err("欄位變了：第一欄不是日期".into());
        }
        let first = self.rows.first().map(|r| r[0].trim()).ok_or("沒有資料列")?;
        if self.rows.iter().any(|r| r[0].trim() != first) {
            return Err("一張表裡有不同的日期".into());
        }
        compact_date(first).ok_or_else(|| format!("看不懂的日期 {first}"))
    }
}

/// 「1151224」「20261224」→ 2026-12-24
fn compact_date(s: &str) -> Option<NaiveDate> {
    if !matches!(s.len(), 6..=8) || !s.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: i32 = s.parse().ok()?;
    let year = n / 10_000 + if s.len() == 8 { 0 } else { 1911 };
    NaiveDate::from_ymd_opt(year, (n / 100 % 100) as u32, (n % 100) as u32)
}

/// 檔名最後的日期（`MI_MARGN_ALL_20261224.csv`）
fn file_date(name: &str) -> Option<NaiveDate> {
    let stem = name.trim().trim_matches('"').strip_suffix(".csv")?;
    compact_date(stem.rsplit('_').next()?)
}

fn digits(s: &str) -> String {
    s.chars().filter(|c| !matches!(c, ',' | '%' | '+') && !c.is_whitespace()).collect()
}

/// 小數；空白、「-」「--」「N/A」這些沒有值的記 0（FinMind 也是 0，例如虧損公司的本益比）
fn number(s: &str) -> Parsed<f64> {
    let s = digits(s);
    if s.is_empty() || s.chars().all(|c| c == '-') || s.eq_ignore_ascii_case("n/a") {
        return Ok(0.0);
    }
    s.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("不是數字：{s:?}"))
}

fn integer(s: &str) -> Parsed<i64> {
    let s = digits(s);
    if s.is_empty() || s.chars().all(|c| c == '-') {
        return Ok(0);
    }
    s.parse::<i64>().map_err(|_| format!("不是整數：{s:?}"))
}

fn price(s: &str) -> Parsed<rust_decimal::Decimal> {
    let x = number(s)?;
    decimal::from_f64(x).ok_or_else(|| format!("不是價格：{x}"))
}

/// 漲跌價差：數字照算，沒有成交（`---`）是 0，不比價（除息、除權…）是 `None`
fn change(s: &str) -> Option<f64> {
    let s = digits(s);
    if s.chars().all(|c| c == '-') {
        return Some(0.0);
    }
    s.parse::<f64>().ok().filter(|x| x.is_finite())
}

/// 至少 95% 的列要符合「前日餘額加減當天的進出＝今日餘額」這類關係，不然就是欄位對錯了
fn mostly(what: &str, checks: &[bool]) -> Parsed<()> {
    let ok = checks.iter().filter(|x| **x).count();
    if checks.is_empty() || ok * 100 >= checks.len() * 95 { Ok(()) } else { Err(format!("{what}對不上（{}/{} 列）", checks.len() - ok, checks.len())) }
}

/// 讀一張表：（是哪一天的, 每一檔）。`keep`：要留哪些代號
pub fn parse(k: Kind, m: Market, page: &Page, keep: &dyn Fn(&str) -> bool) -> Parsed<(NaiveDate, Table)> {
    let t = Sheet::read(&page.body)?;
    if t.rows.is_empty() {
        return Err("沒有資料列".into());
    }
    let twse = m == Market::Twse;
    let code = t.at([match (k, m) {
        (Kind::Price | Kind::Valuation, Market::Twse) => "證券代號",
        (Kind::Margin, Market::Twse) | (Kind::Valuation | Kind::SblBalance, Market::Tpex) => "股票代號",
        (_, Market::Tpex) => "代號",
        _ => return Err("沒有這張表".into()),
    }])?[0];
    let date = if (k, m) == (Kind::Margin, Market::Twse) { file_date(&page.file).ok_or_else(|| format!("檔名裡沒有日期：{}", page.file))? } else { t.day()? };
    let mut out = Table::new();
    let mut checks = Vec::new();
    let mut common = 0;
    let mut add = |r: &[String], make: &mut dyn FnMut(&str) -> Parsed<Row>| -> Parsed<()> {
        let id = r[code].trim();
        common += usize::from(crate::stock::is_common_stock_id(id));
        if keep(id) {
            out.insert(id.to_string(), make(id).map_err(|e| format!("{id} {e}"))?);
        }
        Ok(())
    };
    match k {
        Kind::Price => {
            let at = t.at(if twse {
                ["開盤價", "最高價", "最低價", "收盤價", "成交股數", "成交金額", "成交筆數", "漲跌價差"]
            } else {
                ["開盤", "最高", "最低", "收盤", "成交股數", "成交金額", "成交筆數", "漲跌"]
            })?;
            for r in &t.rows {
                add(r, &mut |id| {
                    let x = |i: usize| r[at[i]].as_str();
                    let bar = DailyBar {
                        stock_id: id.into(),
                        date,
                        open: price(x(0))?,
                        high: price(x(1))?,
                        low: price(x(2))?,
                        close: price(x(3))?,
                        volume: integer(x(4))?,
                        turnover: integer(x(5))?,
                        trades: integer(x(6))?,
                    };
                    Ok(Row::Price { bar, change: change(x(7)) })
                })?;
            }
        }
        Kind::Institutional => {
            const WHO: [(&str, &str); 5] = [
                ("Foreign_Investor", "外資及陸資不含外資自營商"),
                ("Foreign_Dealer_Self", "外資自營商"),
                ("Investment_Trust", "投信"),
                ("Dealer_self", "自營商自行買賣"),
                ("Dealer_Hedging", "自營商避險"),
            ];
            let mut at = [[0; 2]; 5];
            for (a, (_, name)) in at.iter_mut().zip(WHO) {
                *a = t.at([&format!("{name}買進股數"), &format!("{name}賣出股數")])?;
            }
            let [total] = t.at(["三大法人買賣超股數合計"])?;
            for r in &t.rows {
                let mut x = [[0i64; 2]; 5];
                for (x, a) in x.iter_mut().zip(at) {
                    *x = [integer(&r[a[0]])?, integer(&r[a[1]])?];
                }
                checks.push(x.iter().map(|[b, s]| b - s).sum::<i64>() == integer(&r[total])?);
                add(r, &mut |id| {
                    let one = |((investor, _), [buy, sell]): (&(&str, &str), [i64; 2])| StockInstitutional { stock_id: id.into(), date, investor: (*investor).into(), buy, sell };
                    Ok(Row::Institutional(WHO.iter().zip(x).map(one).collect()))
                })?;
            }
            mostly("法人買賣的合計", &checks)?;
        }
        Kind::Margin => {
            // 資買、資賣、現償、資昨餘、資餘、資限、券買、券賣、券償、券昨餘、券餘、券限、資券互抵
            let at = t.at(if twse {
                ["融資買進", "融資賣出", "融資現金償還", "融資前日餘額", "融資今日餘額", "融資限額", "融券買進", "融券賣出", "融券現券償還", "融券前日餘額", "融券今日餘額", "融券限額", "資券互抵"]
            } else {
                ["資買", "資賣", "現償", "前資餘額", "資餘額", "資限額", "券買", "券賣", "券償", "前券餘額", "券餘額", "券限額", "資券相抵"]
            })?;
            for r in &t.rows {
                let mut x = [0i64; 13];
                for (v, i) in x.iter_mut().zip(at) {
                    *v = integer(&r[i])?;
                }
                checks.push(x[3] + x[0] - x[1] - x[2] == x[4] && x[9] + x[7] - x[6] - x[8] == x[10]);
                add(r, &mut |id| {
                    Ok(Row::Margin(StockMargin {
                        stock_id: id.into(),
                        date,
                        margin_buy: x[0],
                        margin_sell: x[1],
                        margin_cash_repay: x[2],
                        margin_balance: x[4],
                        margin_limit: x[5],
                        short_buy: x[6],
                        short_sell: x[7],
                        short_cash_repay: x[8],
                        short_balance: x[10],
                        short_limit: x[11],
                        offset: x[12],
                    }))
                })?;
            }
            mostly("融資融券的餘額", &checks)?;
        }
        Kind::Valuation => {
            let at = t.at(["本益比", "股價淨值比", if twse { "殖利率(%)" } else { "殖利率" }])?;
            for r in &t.rows {
                add(r, &mut |id| {
                    let x = |i: usize| number(&r[at[i]]);
                    Ok(Row::Valuation(StockValuation { stock_id: id.into(), date, per: x(0)?, pbr: x(1)?, dividend_yield: x(2)? }))
                })?;
            }
        }
        Kind::Shareholding => {
            let at = t.at(["僑外資及陸資持有股數", "僑外資及陸資持股比率", "發行股數", "法令投資上限比率"])?;
            for r in &t.rows {
                add(r, &mut |id| {
                    let x = |i: usize| r[at[i]].as_str();
                    Ok(Row::Shareholding(StockShareholding {
                        stock_id: id.into(),
                        date,
                        foreign_shares: integer(x(0))?,
                        foreign_ratio: number(x(1))?,
                        shares_issued: integer(x(2))?,
                        foreign_limit_ratio: number(x(3))?,
                    }))
                })?;
            }
        }
        Kind::SblBalance => {
            let at = t.at(["借券賣出前日餘額", "借券賣出當日賣出", "借券賣出當日還券", "借券賣出當日調整數額", "借券賣出當日餘額", "次一營業日可借券賣出限額"])?;
            for r in &t.rows {
                let mut x = [0i64; 6];
                for (v, i) in x.iter_mut().zip(at) {
                    *v = integer(&r[i])?;
                }
                checks.push(x[0] + x[1] - x[2] + x[3] == x[4]);
                add(r, &mut |id| {
                    let one = json!({
                        "date": date.to_string(),
                        "SBLShortSalesShortSales": x[1],
                        "SBLShortSalesReturns": x[2],
                        "SBLShortSalesCurrentDayBalance": x[4],
                        "SBLShortSalesQuota": x[5],
                    });
                    let one = one.as_object().cloned().expect("剛做的物件");
                    Ok(Row::Series(stock_series::SBL_BALANCE.to_points(id, &[one]).map_err(|e| e.to_string())?))
                })?;
            }
            mostly("借券賣出的餘額", &checks)?;
        }
    }
    let need = k.min_stocks(m);
    if common < need {
        return Err(format!("只有 {common} 檔股票（平常 {need} 檔以上），可能還沒公布完"));
    }
    Ok((date, out))
}

/// 整個股市一天的成交量（股）、成交金額（元）、成交筆數，和加權指數的收盤
#[derive(Debug, Clone, PartialEq)]
pub struct MarketDay {
    pub date: NaiveDate,
    pub volume: i64,
    pub turnover: i64,
    pub trades: i64,
    pub close: rust_decimal::Decimal,
}

pub fn parse_month(page: &Page) -> Parsed<Vec<MarketDay>> {
    let t = Sheet::read(&page.body)?;
    let at = t.at(["日期", "成交股數", "成交金額", "成交筆數", "發行量加權股價指數"])?;
    t.rows
        .iter()
        .map(|r| {
            let x = |i: usize| r[at[i]].as_str();
            let date = compact_date(x(0).trim()).ok_or_else(|| format!("看不懂的日期 {}", x(0)))?;
            Ok(MarketDay { date, volume: integer(x(1))?, turnover: integer(x(2))?, trades: integer(x(3))?, close: price(x(4))? })
        })
        .collect()
}

// ---------------------------------------------------------------- 抓

/// 拿一張表（測試用假的）
trait Source {
    async fn get(&self, m: Market, url: &str) -> Parsed<Page>;
}

/// 兩個網站的連線：同一個網站的請求至少間隔 [`GAP`]
pub struct Official {
    web: Twse,
    last: RefCell<HashMap<Market, tokio::time::Instant>>,
}

impl Official {
    pub fn new() -> Parsed<Self> {
        Ok(Self { web: Twse::new()?, last: RefCell::default() })
    }

    /// 抓一個網址（同一個網站上一次請求不到 [`GAP`] 就先等）
    pub async fn fetch(&self, m: Market, url: &str) -> Parsed<Page> {
        let next = self.last.borrow().get(&m).map(|t| *t + GAP);
        if let Some(t) = next {
            tokio::time::sleep_until(t).await;
        }
        let r = self.web.get_page(url, TIMEOUT_SECS).await;
        self.last.borrow_mut().insert(m, tokio::time::Instant::now());
        r
    }
}

impl Source for Official {
    async fn get(&self, m: Market, url: &str) -> Parsed<Page> {
        self.fetch(m, url).await
    }
}

/// 兩個網站各問一次（沒有授權表格的跳過）。回傳讀得懂的：（哪個市場, 是哪一天的, 每一檔）；讀不懂的原因記在 `rep`
async fn ask(web: &impl Source, k: Kind, keep: &dyn Fn(&str) -> bool, rep: &mut Report) -> Vec<(Market, NaiveDate, Table)> {
    let mut out = Vec::new();
    for m in Market::ALL {
        let Some(u) = url(k, m) else { continue };
        rep.requests += 1;
        match web.get(m, u).await.and_then(|p| parse(k, m, &p, keep)) {
            Ok((day, t)) => out.push((m, day, t)),
            Err(e) => rep.notes.push(format!("{}（{}）：{e}", k.dataset().label(), m.label())),
        }
    }
    out
}

// ---------------------------------------------------------------- 大盤的成交量

/// 一次最多向 FinMind 補幾天（一天一個請求）
const MAX_OLD_DAYS: usize = 60;
const DATASET_ORDER_BOOK: &str = "TaiwanStockStatisticsOfOrderBookAndTrade";

/// 大盤一天的合計：（股數, 金額, 筆數）
type Total = (i64, i64, i64);

trait Volumes {
    /// 證交所這個月的「每日市場成交資訊」
    async fn month(&self) -> Parsed<Page>;
    /// 那天收盤時的累計；沒有那天是 `None`
    async fn day(&self, d: NaiveDate) -> Parsed<Option<Total>>;
}

struct MarketSources<'a>(&'a Official, &'a FinMindClient);

impl Volumes for MarketSources<'_> {
    async fn month(&self) -> Parsed<Page> {
        self.0.fetch(Market::Twse, MONTH).await
    }

    async fn day(&self, d: NaiveDate) -> Parsed<Option<Total>> {
        #[derive(serde::Deserialize)]
        #[serde(rename_all = "PascalCase")]
        struct Tick {
            time: String,
            total_deal_volume: i64,
            total_deal_money: i64,
            total_deal_order: i64,
        }
        let rows: Vec<Tick> = self.1.fetch(DATASET_ORDER_BOOK, None, Some(d), Some(d)).await.map_err(|e| e.to_string())?;
        Ok(rows.into_iter().max_by(|a, b| a.time.cmp(&b.time)).map(|t| (t.total_deal_volume * 1000, t.total_deal_money * 1_000_000, t.total_deal_order)))
    }
}

/// 大盤日 K 有成交量是 0 的日子：FinMind 有時當天晚一點才補，有時整個月都沒有（2017-12、2018-09、2026-02）。
/// 大盤的模型只看有成交量的日子，少了的話「5 天後」會數錯。這個月的用證交所授權的「每日市場成交資訊」補（收盤指數一樣的才寫）；
/// 更早的用 FinMind 的盤中累計——沒有零股、盤後定價、鉅額，股數約少 1%、金額少 2～5%，只用來知道那天有開盤。
/// 回傳補了哪幾天、哪裡沒補到
pub async fn fill_market_volume(web: &Official, client: &FinMindClient, store: &mut impl Storage, index: &str) -> Result<(Vec<NaiveDate>, Vec<String>), StorageError> {
    fill_from(&MarketSources(web, client), store, index).await
}

async fn fill_from(web: &impl Volumes, store: &mut impl Storage, index: &str) -> Result<(Vec<NaiveDate>, Vec<String>), StorageError> {
    let mut empty: Vec<DailyBar> = store.daily_bars(index, None, None)?.into_iter().filter(|b| b.volume == 0).collect();
    let (mut fixed, mut notes) = (Vec::new(), Vec::new());
    if empty.is_empty() {
        return Ok((fixed, notes));
    }
    let month = match web.month().await.and_then(|p| parse_month(&p)) {
        Ok(v) => v,
        Err(e) => {
            notes.push(format!("證交所這個月的表沒拿到：{e}"));
            Vec::new()
        }
    };
    let mut set = |b: &DailyBar, (volume, turnover, trades): Total| -> Result<(), StorageError> {
        store.upsert_daily_bars(&[DailyBar { volume, turnover, trades, ..b.clone() }])?;
        fixed.push(b.date);
        Ok(())
    };
    for x in month.iter().filter(|x| x.volume > 0) {
        let Some(i) = empty.iter().position(|b| b.date == x.date) else { continue };
        let b = empty.remove(i);
        if x.close == b.close {
            set(&b, (x.volume, x.turnover, x.trades))?;
        } else {
            notes.push(format!("{} 的收盤和官方不一樣（{}、{}），先不補", b.date, b.close, x.close));
        }
    }
    for (asked, b) in empty.iter().rev().enumerate() {
        if asked == MAX_OLD_DAYS {
            notes.push(format!("還有更早的沒補，下次再補（一次最多 {MAX_OLD_DAYS} 天）"));
            break;
        }
        match web.day(b.date).await {
            Ok(Some(t)) if t.0 > 0 => set(b, t)?,
            Ok(_) => notes.push(format!("{} 還沒有", b.date)),
            Err(e) => {
                notes.push(format!("{} 沒補到：{e}；其他的下次再補", b.date));
                break;
            }
        }
    }
    fixed.sort_unstable();
    Ok((fixed, notes))
}

// ---------------------------------------------------------------- 寫進資料庫

/// 這一次用官方資料補了什麼
#[derive(Debug, Default)]
pub struct Report {
    /// 補了哪一天（交易日）
    pub day: Option<NaiveDate>,
    /// 每種資料寫了幾檔
    pub written: BTreeMap<&'static str, usize>,
    /// 哪一檔寫了哪幾種
    pub wrote: BTreeMap<String, Vec<Kind>>,
    /// 沒有用官方資料的原因；那些照舊向 FinMind 逐檔抓
    pub notes: Vec<String>,
    pub requests: usize,
    /// 要補的那天沒有交易（休市）時，最後一個交易日：每日資料同步到這天的就是最新，不用再向 FinMind 逐檔問
    pub closed_since: Option<NaiveDate>,
    /// 範圍以外的股票補了幾檔日 K
    pub others: usize,
    /// 範圍以外的股票，中間少了日子的有幾檔（電腦關著；公開的表格只有最新一天）
    pub holes: usize,
}

/// 用官方全市場資料把 `stocks` 的每日資料補到最新一個交易日（不晚於 `through`；那天的資料要已經公布完）。
/// 先同步過大盤（用加權指數的日子認交易日）。`others`：範圍以外的上市櫃股票，只補日 K（同一張表就有，不用多問）。
/// 每月換選股範圍時要用它們最近的成交金額，沒有的話範圍外的股票都會被當成停牌，永遠換不進來
pub async fn sync(web: &Official, store: &mut impl StockStorage, stocks: &[String], others: &[String], through: NaiveDate) -> Result<Report, StorageError> {
    sync_from(web, store, stocks, others, through).await
}

async fn sync_from(web: &impl Source, store: &mut impl StockStorage, stocks: &[String], others: &[String], through: NaiveDate) -> Result<Report, StorageError> {
    let mut rep = Report::default();
    let back = through.checked_sub_days(Days::new(LOOK_BACK)).unwrap_or(through);
    let mut open: BTreeSet<NaiveDate> = store.daily_bars("TAIEX", Some(back), Some(through))?.iter().map(|b| b.date).collect();
    if open.is_empty() {
        return Ok(rep);
    }
    let wanted: BTreeSet<&str> = stocks.iter().map(String::as_str).collect();
    let others: BTreeSet<&str> = others.iter().map(String::as_str).filter(|s| !wanted.contains(s)).collect();
    let keep = |id: &str| wanted.contains(id) || others.contains(id);

    let mut last: HashMap<(Kind, &str), NaiveDate> = HashMap::new();
    for k in Kind::ALL {
        for &s in wanted.iter().chain(others.iter().filter(|_| k == Kind::Price)) {
            if let Some(d) = store.last_synced(k.dataset().dataset(), s)? {
                last.insert((k, s), d);
            }
        }
    }
    let behind = |k: Kind, who: &BTreeSet<&str>, day: NaiveDate| who.iter().filter(|s| last.get(&(k, **s)).is_some_and(|l| *l < day)).count() >= MIN_STOCKS;
    if !Kind::ALL.into_iter().any(|k| behind(k, &wanted, through)) && !behind(Kind::Price, &others, through) {
        return Ok(rep);
    }

    // 日 K 最先問：它寫的日期就是最新一個交易日
    let mut prices = ask(web, Kind::Price, &keep, &mut rep).await;
    let Some(day) = prices.iter().map(|x| x.1).max() else { return Ok(rep) };
    if day > through {
        rep.notes.push(format!("公開的表格已經是 {day} 的，{through} 的改由 FinMind 逐檔抓"));
        return Ok(rep);
    }
    if day < through {
        if open.contains(&through) {
            rep.notes.push(format!("{through} 的日 K 還沒公布（表格是 {day} 的）"));
            return Ok(rep);
        }
        // 兩個網站的最新一天都比較早，加權指數也沒有這一天：休市。前一個交易日還沒補的照樣補
        rep.closed_since = Some(day);
    }
    open.insert(day);
    let missed = |l: NaiveDate| l < day && open.range((Excluded(l), Excluded(day))).next().is_some();
    // 接得上：已經同步到的那天和 `day` 之間沒有別的交易日
    let fits = |l: NaiveDate| l < day && !missed(l);
    for k in Kind::ALL {
        let tables = match k {
            Kind::Price => std::mem::take(&mut prices),
            _ if behind(k, &wanted, day) => ask(web, k, &keep, &mut rep).await,
            _ => continue,
        };
        let mut table = Table::new();
        let mut fresh = 0;
        for (m, d, t) in tables {
            if d == day {
                fresh += 1;
                table.extend(t);
            } else {
                rep.notes.push(format!("{day} {}（{}）：還沒有資料（表格是 {d} 的）", k.dataset().label(), m.label()));
            }
        }
        if k == Kind::Price && fresh == Market::ALL.len() {
            // 範圍以外的：中間少了日子也接下去（那幾天只能放棄），不然會一直接不上
            let due: Vec<(&str, NaiveDate)> = others.iter().filter_map(|s| Some((*s, *last.get(&(k, *s))?))).filter(|(_, l)| *l < day).collect();
            rep.holes = due.iter().filter(|(_, l)| missed(*l)).count();
            rep.others = other_prices(store, &due, &table, day, missed)?;
        }
        let mut n = 0;
        for (id, row) in &table {
            let Some(id) = wanted.get(id.as_str()).copied() else { continue };
            let Some(l) = last.get(&(k, id)).copied().filter(|l| fits(*l)) else { continue };
            match row {
                Row::Price { bar, change } => {
                    mark_event(store, bar, *change, Some(l))?;
                    store.upsert_daily_bars(std::slice::from_ref(bar))?;
                }
                Row::Institutional(v) => {
                    store.upsert_stock_institutional(v)?;
                }
                Row::Margin(x) => {
                    store.upsert_stock_margin(std::slice::from_ref(x))?;
                }
                Row::Valuation(x) => {
                    store.upsert_stock_valuation(std::slice::from_ref(x))?;
                }
                Row::Shareholding(x) => {
                    store.upsert_stock_shareholding(std::slice::from_ref(x))?;
                }
                Row::Series(v) => {
                    store.upsert_stock_series(v)?;
                }
            }
            store.set_last_synced(k.dataset().dataset(), id, day)?;
            rep.wrote.entry(id.to_string()).or_default().push(k);
            n += 1;
        }
        if n > 0 {
            rep.day = Some(day);
            rep.written.insert(k.dataset().label(), n);
        }
    }
    Ok(rep)
}

/// 範圍以外的股票 `due`（代號, 已經有到哪天）：寫 `day` 這天的日 K，進度推到 `day`。兩個市場的表都拿到了、卻沒有這一檔，
/// 就是當天沒有它（停牌、剛下市），進度照樣推過去——不然復牌以後會因為「接不上」再也補不到（範圍以外的不向 FinMind 補）。回傳寫了幾檔
fn other_prices(store: &mut impl StockStorage, due: &[(&str, NaiveDate)], table: &Table, day: NaiveDate, missed: impl Fn(NaiveDate) -> bool) -> Result<usize, StorageError> {
    let mut bars = Vec::new();
    for (s, l) in due {
        if let Some(Row::Price { bar, change }) = table.get(*s) {
            // 中間少了日子的，和很久以前的收盤比參考價沒有意義
            mark_event(store, bar, *change, Some(*l).filter(|l| !missed(*l)))?;
            bars.push(bar.clone());
        }
    }
    store.upsert_daily_bars(&bars)?;
    for (s, _) in due {
        store.set_last_synced(Kind::Price.dataset().dataset(), s, day)?;
    }
    Ok(bars.len())
}

/// 除權息、減資那天（官方不比價，或參考價和前一天 `prev` 的收盤對不上）：記下來，後面馬上向 FinMind 補查除權息結果，價格還原不會晚
fn mark_event(store: &mut impl StockStorage, bar: &DailyBar, change: Option<f64>, prev: Option<NaiveDate>) -> Result<(), StorageError> {
    let event = match change {
        None => true,
        Some(c) => {
            let before = prev.map(|l| store.daily_bars(&bar.stock_id, Some(l), Some(l))).transpose()?.and_then(|v| v.first().map(|b| decimal::to_f64(b.close)));
            before.is_some_and(|p| price_event(p, decimal::to_f64(bar.close), c))
        }
    };
    if event { store.set_last_synced(PRICE_EVENT, &bar.stock_id, bar.date) } else { Ok(()) }
}

// ---------------------------------------------------------------- 每晚抽查

/// 抽幾檔向 FinMind 抓同一天的資料，和剛寫進資料庫的官方資料逐欄比對的結果
#[derive(Debug, Default)]
pub struct Sample {
    pub same: usize,
    /// 不一樣的（哪一檔、哪一種）
    pub different: Vec<String>,
    /// FinMind 那天還沒有的
    pub missing: usize,
    /// 沒比完的原因（額度、網路）
    pub stopped: Option<String>,
}

/// 哪天網站的格式或內容變了，當晚就知道。`picks`：（哪一檔, 這一晚從官方寫了哪幾種）
pub async fn compare_with_finmind(client: &FinMindClient, store: &impl StockStorage, picks: &[(String, Vec<Kind>)], day: NaiveDate) -> Result<Sample, StorageError> {
    let mut out = Sample::default();
    for (id, kinds) in picks {
        for ds in kinds.iter().map(|k| k.dataset()) {
            // Some(一樣嗎)；None = FinMind 那天沒有
            let same = match one(client, store, ds, id, day).await? {
                Ok(x) => x,
                Err(e) => {
                    out.stopped = Some(e.to_string());
                    return Ok(out);
                }
            };
            match same {
                Some(true) => out.same += 1,
                Some(false) => out.different.push(format!("{id} {}", ds.label())),
                None => out.missing += 1,
            }
        }
    }
    Ok(out)
}

/// 一檔一種：FinMind 和資料庫那天的內容一樣嗎
async fn one(client: &FinMindClient, store: &impl StockStorage, ds: StockDataset, id: &str, day: NaiveDate) -> Result<Result<Option<bool>, FinMindError>, StorageError> {
    let (from, to) = (Some(day), Some(day));
    macro_rules! compare {
        ($web:expr, $db:expr) => {
            match $web {
                Ok(web) if web.is_empty() => Ok(None),
                Ok(web) => Ok(Some(web == $db)),
                Err(e) => Err(e),
            }
        };
    }
    Ok(match ds {
        StockDataset::Price => compare!(client.daily_bars(id, day, day).await, store.daily_bars(id, from, to)?),
        StockDataset::Institutional => {
            let sorted = |mut v: Vec<StockInstitutional>| {
                v.sort_by(|a, b| a.investor.cmp(&b.investor));
                v
            };
            compare!(client.stock_institutional(id, day, day).await.map(sorted), sorted(store.stock_institutional(id, from, to)?))
        }
        StockDataset::Margin => compare!(client.stock_margin(id, day, day).await, store.stock_margin(id, from, to)?),
        StockDataset::Valuation => compare!(client.stock_valuation(id, day, day).await, store.stock_valuation(id, from, to)?),
        StockDataset::Shareholding => compare!(client.stock_shareholding(id, day, day).await, store.stock_shareholding(id, from, to)?),
        StockDataset::Series(spec) => {
            let rows: Result<Vec<stock_series::Row>, FinMindError> = client.fetch(spec.dataset, Some(id), from, to).await;
            match rows.and_then(|r| spec.to_points(id, &r)) {
                Ok(web) => {
                    let map = |v: Vec<StockSeriesPoint>| v.into_iter().filter(|p| p.date == day).map(|p| (p.series, p.value)).collect::<BTreeMap<_, _>>();
                    let (web, db) = (map(web), map(store.stock_series(id, spec.prefix)?));
                    // 借券費率是加權平均，兩邊的列順序不同，最後一個位元可能差一點
                    let close = |a: &f64, b: &f64| (a - b).abs() <= 1e-9 * a.abs().max(1.0);
                    let same = web.len() == db.len() && web.iter().all(|(k, v)| db.get(k).is_some_and(|x| close(v, x)));
                    // 只有借券成交是「沒有就是當天沒有成交」；其他的每天都有一筆，FinMind 沒有是它還沒更新
                    let absent = web.is_empty() && (db.is_empty() || spec.key != stock_series::LENDING.key);
                    Ok(if absent { None } else { Some(same) })
                }
                Err(e) => Err(e),
            }
        }
        _ => Ok(None),
    })
}

#[cfg(test)]
mod tests {
    use chrono::Datelike;
    use fincial_storage::{SqliteStorage, Storage};
    use futures_util::FutureExt;
    use serde_json::Value;

    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    fn dec(x: f64) -> rust_decimal::Decimal {
        decimal::from_f64(x).unwrap()
    }

    /// 2026-12-24 的公開表格（資料來源：政府資料開放平臺，臺灣證券交易所、證券櫃檯買賣中心），每張各留幾檔：
    /// 2330、8299、除權的 6231、前一天沒有成交的 1439、當天沒有成交的 2073
    fn sample(name: &str) -> Page {
        let all: Value = serde_json::from_str(include_str!("official_sample.json")).unwrap();
        let x = |k: &str| all[name][k].as_str().unwrap_or_else(|| panic!("{name}")).to_string();
        Page { file: x("file"), body: x("body") }
    }

    fn name(k: Kind, m: Market) -> &'static str {
        match (k, m) {
            (Kind::Price, Market::Twse) => "tw_price",
            (Kind::Margin, Market::Twse) => "tw_margin",
            (Kind::Valuation, Market::Twse) => "tw_per",
            (Kind::Price, Market::Tpex) => "tp_price",
            (Kind::Institutional, Market::Tpex) => "tp_inst",
            (Kind::Margin, Market::Tpex) => "tp_margin",
            (Kind::Valuation, Market::Tpex) => "tp_per",
            (Kind::Shareholding, Market::Tpex) => "tp_qfii",
            (Kind::SblBalance, Market::Tpex) => "tp_sbl",
            _ => panic!("沒有授權表格"),
        }
    }

    fn tables() -> Vec<(Kind, Market)> {
        Kind::ALL.into_iter().flat_map(|k| Market::ALL.map(|m| (k, m))).filter(|(k, m)| url(*k, *m).is_some()).collect()
    }

    fn write(rows: &[Vec<String>]) -> String {
        let line = |r: &Vec<String>| r.iter().map(|c| format!("\"{}\"", c.replace('"', "\"\""))).collect::<Vec<_>>().join(",");
        rows.iter().map(|r| line(r) + "\r\n").collect()
    }

    /// 上市 1001–1900、上櫃 5001–5700
    fn ids(m: Market) -> Vec<String> {
        let r = if m == Market::Twse { 1001..1901 } else { 5001..5701 };
        r.map(|i: i32| i.to_string()).collect()
    }

    /// 那一天的一張表：每一檔都和樣本的第一檔（2330、8299）一樣，只有代號和日期不同；後面接樣本自己的幾檔
    fn page(k: Kind, m: Market, date: &str) -> Page {
        let p = sample(name(k, m));
        let mut rows = csv::rows(&p.body);
        let head = rows.remove(0);
        let code = head.iter().position(|h| h.ends_with("代號")).unwrap();
        let day = d(date);
        let dated = head[0].ends_with("日期");
        let first = rows[0].clone();
        let mut out = vec![head];
        out.extend(ids(m).into_iter().map(|id| {
            let mut r = first.clone();
            r[code] = id;
            r
        }));
        out.extend(rows);
        if dated {
            let text = if out[1][0].len() == 8 { day.format("%Y%m%d").to_string() } else { format!("{}{}", day.year() - 1911, day.format("%m%d")) };
            out[1..].iter_mut().for_each(|r| r[0] = text.clone());
        }
        Page { file: format!("MI_MARGN_ALL_{}.csv", day.format("%Y%m%d")), body: write(&out) }
    }

    /// 改一張表的內容
    fn edit(p: &Page, f: impl Fn(&mut Vec<Vec<String>>)) -> Page {
        let mut rows = csv::rows(&p.body);
        f(&mut rows);
        Page { file: p.file.clone(), body: write(&rows) }
    }

    #[test]
    fn dates_in_cells_and_file_names() {
        assert_eq!((compact_date("1151224"), compact_date("20261224")), (Some(d("2026-12-24")), Some(d("2026-12-24"))));
        assert_eq!((compact_date("115/12/24"), compact_date("1151324"), compact_date("")), (None, None, None));
        assert_eq!((file_date("MI_MARGN_ALL_20261224.csv"), file_date("MI_MARGN_ALL.csv"), file_date("")), (Some(d("2026-12-24")), None, None));
    }

    /// 標準答案是資料庫裡同一天、換來源以前存的（FinMind 和官方網頁都是這些數字）
    #[test]
    fn open_tables_read_the_same_as_before() {
        let day = "2026-12-24";
        let get = |k: Kind, m: Market| {
            let (date, t) = parse(k, m, &page(k, m, day), &|id| ["2330", "8299", "6231", "1439", "1538", "2073", "00625K"].contains(&id)).unwrap();
            assert_eq!(date, d(day), "{k:?} {m:?}");
            t
        };
        let t = get(Kind::Price, Market::Twse);
        let Row::Price { bar, change } = &t["2330"] else { panic!() };
        assert_eq!((bar.open, bar.high, bar.low, bar.close), (dec(2100.0), dec(2140.0), dec(2095.0), dec(2120.0)));
        assert_eq!((bar.volume, bar.turnover, bar.trades, *change), (14_879_244, 31_465_122_842, 48_587, Some(55.0)));
        let Row::Price { bar, change } = &t["1538"] else { panic!() };
        assert_eq!((bar.close, bar.volume, *change), (dec(0.0), 213, Some(0.0)), "只有零股成交：沒有開高低收");
        let Row::Price { bar, .. } = &t["00625K"] else { panic!() };
        assert_eq!((bar.close, bar.volume, bar.trades), (dec(0.0), 0, 0));
        let t = get(Kind::Price, Market::Tpex);
        let Row::Price { bar, change } = &t["8299"] else { panic!() };
        assert_eq!((bar.open, bar.close, bar.volume, bar.turnover, bar.trades, *change), (dec(1605.0), dec(1610.0), 2_061_371, 3_275_784_355, 6247, Some(50.0)));
        assert!(matches!(&t["6231"], Row::Price { change: None, .. }), "除權那天不比價");
        assert!(matches!(&t["2073"], Row::Price { change: Some(0.0), .. }));

        let Row::Institutional(v) = get(Kind::Institutional, Market::Tpex)["8299"].clone() else { panic!() };
        let row = |n: &str, b, s| (n.to_string(), b, s);
        assert_eq!(
            v.into_iter().map(|x| (x.investor, x.buy, x.sell)).collect::<Vec<_>>(),
            [row("Foreign_Investor", 974_536, 687_697), row("Foreign_Dealer_Self", 0, 0), row("Investment_Trust", 0, 2000), row("Dealer_self", 5000, 19_570), row("Dealer_Hedging", 41_684, 91_104)]
        );
        let margin = |m, id: &str| {
            let Row::Margin(x) = get(Kind::Margin, m)[id].clone() else { panic!() };
            [x.margin_buy, x.margin_sell, x.margin_cash_repay, x.margin_balance, x.margin_limit, x.short_buy, x.short_sell, x.short_cash_repay, x.short_balance, x.short_limit, x.offset]
        };
        assert_eq!(margin(Market::Twse, "2330"), [191, 603, 6, 27_570, 6_483_091, 1, 4, 0, 19, 6_483_091, 0]);
        assert_eq!(margin(Market::Tpex, "8299"), [38, 104, 2, 7025, 55_359, 3, 15, 0, 319, 55_359, 2]);
        let value = |m, id: &str| {
            let Row::Valuation(x) = get(Kind::Valuation, m)[id].clone() else { panic!() };
            [x.per, x.pbr, x.dividend_yield]
        };
        assert_eq!(value(Market::Twse, "2330"), [21.58, 7.86, 1.04]);
        assert_eq!(value(Market::Tpex, "8299"), [4.65, 2.98, 1.44]);
        let Row::Shareholding(x) = get(Kind::Shareholding, Market::Tpex)["8299"].clone() else { panic!() };
        assert_eq!((x.foreign_shares, x.foreign_ratio, x.shares_issued, x.foreign_limit_ratio), (99_628_950, 45.06, 221_085_747, 100.0));
        let Row::Series(v) = get(Kind::SblBalance, Market::Tpex)["8299"].clone() else { panic!() };
        let by: BTreeMap<String, f64> = v.into_iter().map(|p| (p.series, p.value)).collect();
        assert_eq!(["ShortSales", "Returns", "CurrentDayBalance", "Quota"].map(|x| by[&format!("sbl:SBLShortSales{x}")]), [52_000.0, 22_000.0, 20_887_216.0, 42_305.0]);
    }

    #[test]
    fn changed_or_partial_tables_are_refused() {
        let day = "2026-12-22";
        let read = |k, m, p: &Page| parse(k, m, p, &|_| true).map(|x| (x.0, x.1.len()));
        for (k, m) in tables() {
            let good = page(k, m, day);
            let (date, n) = read(k, m, &good).unwrap();
            assert!(date == d(day) && n >= ids(m).len(), "{k:?} {m:?}");
            // 欄位順序倒過來（日期留在第一欄）：照名稱找，一樣讀得對
            let turned = edit(&good, |rows| rows.iter_mut().for_each(|r| r[1..].reverse()));
            assert_eq!(parse(k, m, &turned, &|_| true).unwrap(), parse(k, m, &good, &|_| true).unwrap(), "{k:?} {m:?}");
            // 要的欄位改了名稱
            let code = csv::rows(&good.body)[0].iter().position(|h| h.ends_with("代號")).unwrap();
            assert!(read(k, m, &edit(&good, |rows| rows[0][code] = "代碼".into())).unwrap_err().contains("欄位變了"), "{k:?} {m:?}");
            let other = edit(&good, |rows| rows[2].truncate(3));
            assert!(read(k, m, &other).unwrap_err().contains("欄數"), "{k:?} {m:?}");
            // 只有三分之一的股票
            assert!(read(k, m, &edit(&good, |rows| rows.truncate(1 + ids(m).len() / 3))).unwrap_err().contains("還沒公布完"), "{k:?} {m:?}");
            // 網站掛了：回一頁說明、空的、只有欄位名稱
            for body in ["<html>系統維護中</html>".to_string(), String::new(), write(&csv::rows(&good.body)[..1])] {
                assert!(read(k, m, &Page { file: good.file.clone(), body }).is_err(), "{k:?} {m:?}");
            }
        }
        // 一張表裡混了兩天的
        let mixed = edit(&page(Kind::Price, Market::Tpex, day), |rows| rows[5][0] = "1151221".into());
        assert!(read(Kind::Price, Market::Tpex, &mixed).unwrap_err().contains("不同的日期"));
        // 融資融券的檔名沒有日期：不知道是哪一天的，不用
        let p = Page { file: "MI_MARGN.csv".into(), ..page(Kind::Margin, Market::Twse, day) };
        assert!(read(Kind::Margin, Market::Twse, &p).unwrap_err().contains("檔名裡沒有日期"));
        // 餘額、合計對不上
        let swap = |k, m, a: &str, b: &str| {
            let good = page(k, m, day);
            let at = |n: &str| csv::rows(&good.body)[0].iter().position(|h| h == n).unwrap();
            let (a, b) = (at(a), at(b));
            read(k, m, &edit(&good, |rows| rows[0].swap(a, b))).unwrap_err()
        };
        assert!(swap(Kind::Margin, Market::Twse, "融資買進", "融資賣出").contains("餘額"));
        assert!(swap(Kind::Institutional, Market::Tpex, "投信買進股數", "投信賣出股數").contains("合計"));
        assert!(swap(Kind::SblBalance, Market::Tpex, "借券賣出當日賣出", "借券賣出當日還券").contains("餘額"));
    }

    #[test]
    fn price_change_column() {
        for (s, want) in [("55.0000", Some(55.0)), ("-0.5000", Some(-0.5)), ("0.0000", Some(0.0)), ("+45.00 ", Some(45.0)), ("--- ", Some(0.0)), ("", Some(0.0)), ("1,017.60", Some(1017.6))] {
            assert_eq!(change(s), want, "{s}");
        }
        for x in ["除息 ", "除權 ", "除權息 ", "減資"] {
            assert_eq!(change(x), None, "{x}");
        }
    }

    /// 只讀授權給政府資料開放平臺的網址
    #[test]
    fn only_the_open_data_addresses_are_read() {
        assert_eq!(tables().len(), 9);
        for u in tables().into_iter().filter_map(|(k, m)| url(k, m)).chain([MONTH]) {
            let open = (u.starts_with("https://www.twse.com.tw/") && u.contains("response=open_data")) || (u.starts_with("https://www.tpex.org.tw/web/") && u.ends_with("&o=data"));
            assert!(open, "{u}");
        }
        assert!(url(Kind::Institutional, Market::Twse).is_none() && url(Kind::SblBalance, Market::Twse).is_none());
    }

    /// 假的網站：有準備的網址才有回應，其他的像網站掛掉
    #[derive(Default)]
    struct Fake {
        pages: HashMap<String, Page>,
        asked: RefCell<Vec<String>>,
    }

    impl Source for Fake {
        async fn get(&self, _: Market, url: &str) -> Parsed<Page> {
            self.asked.borrow_mut().push(url.to_string());
            self.pages.get(url).cloned().ok_or_else(|| "回應 503".to_string())
        }
    }

    impl Fake {
        fn day(date: &str) -> Self {
            tables().into_iter().fold(Self::default(), |w, (k, m)| w.put(k, m, page(k, m, date)))
        }
        fn put(mut self, k: Kind, m: Market, p: Page) -> Self {
            self.pages.insert(url(k, m).unwrap().into(), p);
            self
        }
        fn without(mut self, k: Kind, m: Market) -> Self {
            self.pages.remove(url(k, m).unwrap());
            self
        }
        fn run(&self, s: &mut SqliteStorage, stocks: &[String], others: &[String], through: &str) -> Report {
            sync_from(self, s, stocks, others, d(through)).now_or_never().expect("假網站不用等").unwrap()
        }
    }

    fn bar(id: &str, date: NaiveDate, close: f64) -> DailyBar {
        let c = dec(close);
        DailyBar { stock_id: id.into(), date, open: c, high: c, low: c, close: c, volume: 1000, turnover: 1_000_000, trades: 1 }
    }

    /// 大盤有到 `days` 的最後一天；上市 25 檔、上櫃 25 檔的每日資料都同步到 `synced`
    fn store(days: &[&str], synced: &str) -> (SqliteStorage, Vec<String>) {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        s.upsert_daily_bars(&days.iter().map(|x| bar("TAIEX", d(x), 30_000.0)).collect::<Vec<_>>()).unwrap();
        let stocks: Vec<String> = Market::ALL.into_iter().flat_map(|m| ids(m).into_iter().take(25)).collect();
        for id in &stocks {
            // 前一天的收盤照樣本的漲跌倒推，參考價才對得上（2330 漲 55、8299 漲 50）
            s.upsert_daily_bars(&[bar(id, d(synced), if id.starts_with('1') { 2065.0 } else { 1560.0 })]).unwrap();
            for ds in Kind::ALL.map(Kind::dataset) {
                s.set_last_synced(ds.dataset(), id, d(synced)).unwrap();
            }
        }
        (s, stocks)
    }

    fn last(s: &SqliteStorage, ds: StockDataset, id: &str) -> NaiveDate {
        s.last_synced(ds.dataset(), id).unwrap().unwrap()
    }

    #[test]
    fn a_normal_night_is_nine_requests() {
        let (mut s, mut stocks) = store(&["2026-12-18", "2026-12-21", "2026-12-22"], "2026-12-21");
        // 1002 停牌很久、1003 除息（證交所寫 0，和前一天的收盤對不上）、5003 除權、9999 官方沒有
        s.set_last_synced(Kind::Price.dataset().dataset(), "1002", d("2026-12-18")).unwrap();
        stocks.push("9999".into());
        s.set_last_synced(Kind::Price.dataset().dataset(), "9999", d("2026-12-21")).unwrap();
        let set = |m, id: &'static str, name: &'static str, v: &'static str| {
            edit(&page(Kind::Price, m, "2026-12-22"), move |rows| {
                let at = |n: &str| rows[0].iter().position(|h| h == n).unwrap();
                let (code, col) = (at(if m == Market::Twse { "證券代號" } else { "代號" }), at(name));
                rows.iter_mut().filter(|r| r[code] == id).for_each(|r| r[col] = v.into());
            })
        };
        let web = Fake::day("2026-12-22").put(Kind::Price, Market::Twse, set(Market::Twse, "1003", "漲跌價差", "0.0000")).put(Kind::Price, Market::Tpex, set(Market::Tpex, "5003", "漲跌", "除權 "));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert_eq!(rep.notes, Vec::<String>::new());
        assert_eq!((rep.requests, web.asked.borrow().len(), rep.day, rep.closed_since), (9, 9, Some(d("2026-12-22")), None));
        assert_eq!(rep.written["日 K"], 49, "接不上的 1002、官方沒有的 9999 不寫");
        assert_eq!((rep.written["融資融券"], rep.written["本益比"], rep.written["法人"], rep.written["外資持股"], rep.written["借券賣出餘額"]), (50, 50, 25, 25, 25), "上市的法人那幾種留給 FinMind");
        assert_eq!(rep.wrote["1001"], [Kind::Price, Kind::Margin, Kind::Valuation]);
        assert_eq!(rep.wrote["5001"], Kind::ALL);
        for k in Kind::ALL {
            let want = if url(k, Market::Twse).is_some() { "2026-12-22" } else { "2026-12-21" };
            assert_eq!((last(&s, k.dataset(), "1001"), last(&s, k.dataset(), "5025")), (d(want), d("2026-12-22")), "{k:?}");
        }
        assert_eq!(last(&s, StockDataset::Price, "1002"), d("2026-12-18"), "留給 FinMind 補中間的日子");
        assert_eq!(last(&s, StockDataset::Price, "9999"), d("2026-12-21"));
        assert_eq!(s.daily_bars("1001", Some(d("2026-12-22")), None).unwrap()[0].volume, 14_879_244);
        let events = ["1001", "1003", "5001", "5003"].map(|id| s.last_synced(PRICE_EVENT, id).unwrap());
        assert_eq!(events, [None, Some(d("2026-12-22")), None, Some(d("2026-12-22"))], "除權息的馬上補查");
        // 再跑一次：官方有的都是最新的；法人、外資持股、借券賣出餘額還有上市的沒到，但那是 FinMind 的事，只多問有授權表格的
        let again = Fake::day("2026-12-22");
        let rep = again.run(&mut s, &stocks[..50], &[], "2026-12-22");
        assert!(rep.day.is_none() && rep.written.is_empty(), "{rep:?}");
    }

    #[test]
    fn what_the_official_sites_cannot_give_is_left_for_finmind() {
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-21");
        // 上市的融資融券掛了；上櫃的借券賣出餘額還是前一天的
        let web = Fake::day("2026-12-22").without(Kind::Margin, Market::Twse).put(Kind::SblBalance, Market::Tpex, page(Kind::SblBalance, Market::Tpex, "2026-12-21"));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert_eq!(rep.notes.len(), 2, "{:?}", rep.notes);
        assert!(rep.notes[0].contains("融資融券（證交所）：回應 503"));
        assert!(rep.notes[1].contains("2026-12-22 借券賣出餘額（櫃買中心）：還沒有資料"), "{}", rep.notes[1]);
        assert_eq!((last(&s, StockDataset::Margin, "1001"), last(&s, StockDataset::Margin, "5001")), (d("2026-12-21"), d("2026-12-22")), "櫃買中心的照用");
        assert_eq!(last(&s, Kind::SblBalance.dataset(), "5001"), d("2026-12-21"));
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-22"));
        // 大盤已經有今天的，表格還是昨天的：還沒公布，不是休市
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-21");
        let rep = Fake::day("2026-12-21").run(&mut s, &stocks, &[], "2026-12-22");
        assert!(rep.closed_since.is_none() && rep.notes[0].contains("還沒公布"), "{rep:?}");
        assert_eq!(rep.requests, 2, "其他的不用問");
        // 白天補跑昨天的，表格已經換成今天的
        let rep = Fake::day("2026-12-23").run(&mut s, &stocks, &[], "2026-12-22");
        assert!(rep.day.is_none() && rep.notes[0].contains("已經是 2026-12-23 的"), "{rep:?}");
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-21"));
    }

    #[test]
    fn holidays_and_missed_days() {
        // 大盤沒有 12-23，表格最新一天是 12-22：休市
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-22");
        let rep = Fake::day("2026-12-22").run(&mut s, &stocks, &[], "2026-12-23");
        assert_eq!((rep.closed_since, rep.requests, rep.day), (Some(d("2026-12-22")), 2, None));
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        // 前一個交易日漏了、今天休市：照樣補前一個交易日
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-21");
        let rep = Fake::day("2026-12-22").run(&mut s, &stocks, &[], "2026-12-23");
        assert_eq!((rep.closed_since, rep.day, rep.written["日 K"]), (Some(d("2026-12-22")), Some(d("2026-12-22")), 50));
        // 漏了兩天：公開的表格只有最新一天，接不上的都留給 FinMind（一檔一個請求就能補一整段）
        let (mut s, stocks) = store(&["2026-12-18", "2026-12-21", "2026-12-22"], "2026-12-18");
        let rep = Fake::day("2026-12-22").run(&mut s, &stocks, &[], "2026-12-22");
        assert!(rep.day.is_none() && rep.notes.is_empty(), "{rep:?}");
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-18"));
    }

    #[test]
    fn other_stocks_only_get_prices() {
        let days = ["2026-12-18", "2026-12-21", "2026-12-22"];
        let (mut s, stocks) = store(&days, "2026-12-21");
        let price = StockDataset::Price.dataset();
        // 範圍以外：1100 起 30 檔接得上，1130 起 10 檔少了 12-21；1900 沒有同步過；9998 官方的表裡沒有（停牌）
        let mut others: Vec<String> = (1100..1140).map(|i| i.to_string()).collect();
        others.push("9998".into());
        for id in &others {
            s.set_last_synced(price, id, d(if id.as_str() >= "1130" && id != "9998" { "2026-12-18" } else { "2026-12-21" })).unwrap();
        }
        others.extend(["1900".to_string(), "1001".to_string()]); // 1001 也在範圍內：不算範圍以外
        // 有一個市場沒拿到：範圍以外的都不動（不然會把上市的當成停牌，漏掉那天）
        let rep = Fake::day("2026-12-22").without(Kind::Price, Market::Twse).run(&mut s, &stocks, &others, "2026-12-22");
        assert_eq!((rep.others, rep.closed_since, rep.written["日 K"]), (0, None, 25), "範圍內的櫃買股票照寫");
        assert_eq!(last(&s, StockDataset::Price, "1100"), d("2026-12-21"));
        let rep = Fake::day("2026-12-22").put(Kind::Price, Market::Twse, page(Kind::Price, Market::Twse, "2026-12-21")).run(&mut s, &stocks, &others, "2026-12-22");
        assert!(rep.others == 0 && rep.notes[0].contains("日 K（證交所）：還沒有資料"), "{:?}", rep.notes);
        let rep = Fake::day("2026-12-22").run(&mut s, &stocks, &others, "2026-12-22");
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        assert_eq!((rep.others, rep.holes), (40, 10));
        assert_eq!(s.daily_bars("1100", None, None).unwrap().len(), 1);
        assert_eq!(last(&s, StockDataset::Price, "1135"), d("2026-12-22"), "中間少了日子也接下去");
        assert_eq!(last(&s, StockDataset::Price, "9998"), d("2026-12-22"), "停牌的也推過去，復牌後才接得上");
        assert_eq!(s.last_synced(price, "1900").unwrap(), None);
        assert_eq!(s.last_synced(Kind::Margin.dataset().dataset(), "1100").unwrap(), None);
    }

    struct Days {
        month: Parsed<Page>,
        days: HashMap<NaiveDate, Total>,
        asked: RefCell<Vec<NaiveDate>>,
    }

    impl Volumes for Days {
        async fn month(&self) -> Parsed<Page> {
            self.month.clone()
        }
        async fn day(&self, d: NaiveDate) -> Parsed<Option<Total>> {
            self.asked.borrow_mut().push(d);
            Ok(self.days.get(&d).copied())
        }
    }

    #[test]
    fn a_market_day_without_volume_is_filled() {
        let fill = |web: &Days, store: &mut SqliteStorage| fill_from(web, store, "TAIEX").now_or_never().expect("假網站不用等").unwrap();
        let mut store = SqliteStorage::open_in_memory().unwrap();
        let bar = |date: &str, close: f64, volume: i64| DailyBar { volume, turnover: volume, trades: volume, ..bar("TAIEX", d(date), close) };
        store.upsert_daily_bars(&[bar("2026-02-02", 31624.03, 0), bar("2026-02-03", 32195.36, 0), bar("2026-11-30", 41119.55, 7), bar("2026-12-01", 41540.04, 0), bar("2026-12-02", 41252.0, 0)]).unwrap();
        // 樣本：12-01 收 41540.04、12-02 收 41252.01
        let web = Days { month: Ok(sample("tw_month")), days: HashMap::from([(d("2026-02-03"), (11_421_046_000, 794_990_000_000, 3_226_327))]), asked: RefCell::default() };
        let (fixed, notes) = fill(&web, &mut store);
        assert_eq!(fixed, [d("2026-02-03"), d("2026-12-01")], "收盤一樣的才補；更早的用 FinMind 的");
        assert!(notes.len() == 2 && notes[0].contains("2026-12-02") && notes[0].contains("不一樣") && notes[1].contains("2026-02-02 還沒有"), "{notes:?}");
        let got = store.daily_bars("TAIEX", None, None).unwrap();
        assert_eq!((got[3].volume, got[3].turnover, got[3].trades), (12_604_360_605, 1_042_833_122_430, 4_524_685));
        assert_eq!((got[1].volume, got[1].close, got[0].volume, got[2].volume, got[4].volume), (11_421_046_000, dec(32195.36), 0, 7, 0), "別的日子不動");
        assert_eq!(web.asked.borrow().as_slice(), [d("2026-02-03"), d("2026-02-02")], "官方有的不問 FinMind");
        // 官方的表壞了：寫明原因，更早的照樣補
        let web = Days { month: Ok(Page { file: String::new(), body: "日期\r\n1151201\r\n".into() }), days: HashMap::from([(d("2026-02-02"), (5, 6, 7))]), asked: RefCell::default() };
        let (fixed, notes) = fill(&web, &mut store);
        assert!(fixed == [d("2026-02-02")] && notes[0].contains("欄位變了"), "{fixed:?} {notes:?}");
        // 都有成交量：什麼都不問
        let mut full = SqliteStorage::open_in_memory().unwrap();
        full.upsert_daily_bars(&[bar("2026-01-30", 32063.75, 7)]).unwrap();
        let quiet = Days { month: Err("不該問".into()), days: HashMap::new(), asked: RefCell::default() };
        assert_eq!(fill(&quiet, &mut full), (Vec::new(), Vec::new()));
    }
}

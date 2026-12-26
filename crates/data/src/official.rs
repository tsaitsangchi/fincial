//! 證交所、櫃買中心每天公布的全市場個股資料（免費、不用帳號）：一個請求就有當天全部上市（或上櫃）股票。
//!
//! 2026-12-22 使用者同意換來源：每晚的 8 種每日資料（日 K、法人、融資融券、本益比、外資持股、借券賣出餘額、當沖、借券成交）
//! 改從這裡拿。原本向 FinMind 逐檔抓要 1,000 多次請求，免費版每小時 600 次，每晚要等約 60 分鐘的額度。
//! FinMind 的這些資料就是從這兩個網站來的；換之前逐筆比對過（crates/data/examples/official_check.rs、docs/DATA_SOURCES.md）。
//!
//! 只補「接得上」的：這一檔的這種資料已經同步到前一個交易日，才寫當天的、把同步進度往後推。其他的（剛進候選池、停牌很久、
//! 官方當天沒有這一檔、網站抓不到、格式變了、還沒公布完）都不動，後面照舊向 FinMind 逐檔抓——官方網站出問題時只是變慢，不會少資料。
//!
//! 每個網站每次請求至少間隔 [`GAP`]（證交所限制 5 秒 3 次）；兩個網站輪流問。

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

use chrono::{Datelike, Days, NaiveDate, Weekday};
use fincial_core::{DailyBar, StockInstitutional, StockMargin, StockSeriesPoint, StockShareholding, StockValuation, decimal};
use fincial_storage::{StockStorage, Storage, StorageError};
use serde_json::{Value, json};

use crate::finmind::{FinMindClient, FinMindError, price_event};
use crate::stock_series;
use crate::sync::{CHECKED_SUFFIX, PRICE_EVENT, StockDataset};
use crate::twse::Twse;

const TWSE: &str = "https://www.twse.com.tw/rwd/zh";
const TPEX: &str = "https://www.tpex.org.tw/www/zh-tw";
/// 同一個網站兩次請求至少隔這麼久
pub const GAP: Duration = Duration::from_secs(4);
const TIMEOUT_SECS: u64 = 60;
/// 至少這麼多檔需要，才用全市場資料（比這少的話 FinMind 逐檔抓更快）
const MIN_STOCKS: usize = 20;
/// 一次最多補幾個交易日；漏更多天時 FinMind 一檔一次請求就能補一整段
const MAX_DAYS: usize = 5;
/// 往回看幾天找漏掉的交易日
const LOOK_BACK: u64 = 14;
/// 範圍以外的股票只補日 K（一天 2 個請求），可以往回補這麼多天
const PRICE_LOOK_BACK: u64 = 45;
/// 借券成交一次可以拿一段日子：最多往回這麼多天
const LENDING_DAYS: u64 = 31;
/// 當沖公布後，券商到第 2 個交易日都還能更正（官方的說明）：這麼多個交易日前的才是定稿
const SETTLED: usize = 3;
/// 當沖改成定稿到哪一天（`sync_log` 的資料集名稱後面加這個，代號記 `ALL`）
pub const FINAL_SUFFIX: &str = "#final";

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

/// 每天公布一次、一張表就有全市場的資料（借券成交另外處理，見 [`parse_lending`]）
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Kind {
    Price,
    Institutional,
    Margin,
    Valuation,
    Shareholding,
    SblBalance,
    /// 當天公布的是初步的數字，大多只差一點，偶爾整天少一兩成；之後改成定稿（[`settle_day_trading`]）
    DayTrading,
}

impl Kind {
    pub const ALL: [Kind; 7] = [Kind::Price, Kind::Institutional, Kind::Margin, Kind::Valuation, Kind::Shareholding, Kind::SblBalance, Kind::DayTrading];

    pub fn dataset(self) -> StockDataset {
        match self {
            Kind::Price => StockDataset::Price,
            Kind::Institutional => StockDataset::Institutional,
            Kind::Margin => StockDataset::Margin,
            Kind::Valuation => StockDataset::Valuation,
            Kind::Shareholding => StockDataset::Shareholding,
            Kind::SblBalance => StockDataset::Series(&stock_series::SBL_BALANCE),
            Kind::DayTrading => StockDataset::Series(&stock_series::DAY_TRADING),
        }
    }

    /// 至少要有這麼多檔 4 碼的股票，不然當作還沒公布完。定在 2024-08 到 2026-12 抽 50 天裡實際最少那天的三分之二左右：
    /// 法人的表只列當天有買賣的股票，全面跌停的 2025-04-07 最少（證交所 908、櫃買中心 519 檔），其他的表最少 994、702 檔
    fn min_stocks(self, m: Market) -> usize {
        match (self, m) {
            (Kind::Institutional, Market::Twse) => 600,
            (_, Market::Twse) => 700,
            (Kind::Institutional, Market::Tpex) => 350,
            (_, Market::Tpex) => 480,
        }
    }
}

pub fn url(k: Kind, m: Market, date: NaiveDate) -> String {
    let (d, s) = (date.format("%Y%m%d"), date.format("%Y/%m/%d"));
    match (k, m) {
        (Kind::Price, Market::Twse) => format!("{TWSE}/afterTrading/MI_INDEX?date={d}&type=ALLBUT0999&response=json"),
        (Kind::Institutional, Market::Twse) => format!("{TWSE}/fund/T86?date={d}&selectType=ALLBUT0999&response=json"),
        (Kind::Margin, Market::Twse) => format!("{TWSE}/marginTrading/MI_MARGN?date={d}&selectType=ALL&response=json"),
        (Kind::Valuation, Market::Twse) => format!("{TWSE}/afterTrading/BWIBBU_d?date={d}&selectType=ALL&response=json"),
        (Kind::Shareholding, Market::Twse) => format!("{TWSE}/fund/MI_QFIIS?date={d}&selectType=ALLBUT0999&response=json"),
        (Kind::SblBalance, Market::Twse) => format!("{TWSE}/marginTrading/TWT93U?date={d}&response=json"),
        (Kind::DayTrading, Market::Twse) => format!("{TWSE}/dayTrading/TWTB4U?date={d}&selectType=All&response=json"),
        (Kind::Price, Market::Tpex) => format!("{TPEX}/afterTrading/dailyQuotes?date={s}&type=EW&response=json"),
        (Kind::Institutional, Market::Tpex) => format!("{TPEX}/insti/dailyTrade?type=Daily&sect=EW&date={s}&response=json"),
        (Kind::Margin, Market::Tpex) => format!("{TPEX}/margin/balance?date={s}&response=json"),
        (Kind::Valuation, Market::Tpex) => format!("{TPEX}/afterTrading/peQryDate?date={s}&cate=&response=json"),
        (Kind::Shareholding, Market::Tpex) => format!("{TPEX}/insti/qfii?date={s}&response=json"),
        (Kind::SblBalance, Market::Tpex) => format!("{TPEX}/margin/sbl?date={s}&response=json"),
        (Kind::DayTrading, Market::Tpex) => format!("{TPEX}/intraday/stat?date={s}&type=Daily&response=json"),
    }
}

/// 借券成交明細（證交所的借券系統，上市上櫃都在裡面）
pub fn lending_url(from: NaiveDate, to: NaiveDate) -> String {
    format!("{TWSE}/lending/t13sa710?startDate={}&endDate={}&stockNo=&tradeType=&response=json", from.format("%Y%m%d"), to.format("%Y%m%d"))
}

// ---------------------------------------------------------------- 讀表格

/// 一檔股票一天的一種資料
#[derive(Debug, Clone, PartialEq)]
pub enum Row {
    /// `change`：漲跌價差（收盤 − 參考價）。除權息、減資那天官方不比價（證交所寫 X，櫃買中心寫除息、除權、除權息），是 `None`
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

fn text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Null => String::new(),
        other => other.to_string(),
    }
}

/// 去掉 HTML 標籤
fn untag(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut inside = false;
    for c in s.chars() {
        match c {
            '<' => inside = true,
            '>' => inside = false,
            c if !inside => out.push(c),
            _ => {}
        }
    }
    out
}

fn digits(v: &Value) -> String {
    untag(&text(v)).chars().filter(|c| !matches!(c, ',' | '%' | '+') && !c.is_whitespace()).collect()
}

/// 小數；空白、「-」「--」「N/A」這些沒有值的記 0（FinMind 也是 0，例如虧損公司的本益比）
fn number(v: &Value) -> Parsed<f64> {
    let s = digits(v);
    if s.is_empty() || s.chars().all(|c| c == '-') || s.eq_ignore_ascii_case("n/a") {
        return Ok(0.0);
    }
    s.parse::<f64>().ok().filter(|x| x.is_finite()).ok_or_else(|| format!("不是數字：{s:?}"))
}

fn integer(v: &Value) -> Parsed<i64> {
    let s = digits(v);
    if s.is_empty() || s.chars().all(|c| c == '-') {
        return Ok(0);
    }
    s.parse::<i64>().map_err(|_| format!("不是整數：{s:?}"))
}

fn price(v: &Value) -> Parsed<rust_decimal::Decimal> {
    let x = number(v)?;
    decimal::from_f64(x).ok_or_else(|| format!("不是價格：{x}"))
}

/// 漲跌價差：有正負號的數字照算，沒有成交（`---`）是 0，不比價（X、除息、除權…）是 `None`
fn change(sign: &str, amount: &str) -> Option<f64> {
    let clean = |s: &str| untag(s).chars().filter(|c| !c.is_whitespace() && *c != ',').collect::<String>();
    let (sign, x) = (clean(sign), clean(amount));
    if sign == "X" {
        return None;
    }
    if x.chars().all(|c| c == '-') {
        return Some(0.0);
    }
    let x = x.trim_start_matches('+').parse::<f64>().ok().filter(|x| x.is_finite())?;
    Some(if sign == "-" { -x } else { x })
}

/// 找出要的那張表，確認欄位名稱和位置都沒變。`fields` 是（第幾欄, 名稱）；名稱可以用 `|` 給幾種寫法
fn rows<'a>(table: &'a Value, fields: &[(usize, &str)]) -> Parsed<Vec<&'a Vec<Value>>> {
    let empty = Vec::new();
    let head: Vec<String> = table["fields"].as_array().unwrap_or(&empty).iter().map(|f| untag(&text(f)).split_whitespace().collect()).collect();
    for (i, want) in fields {
        let got = head.get(*i).map_or("（沒有）", String::as_str);
        if !want.split('|').any(|w| w == got) {
            return Err(format!("欄位變了：第 {} 欄應該是「{want}」，現在是「{got}」", i + 1));
        }
    }
    let n = head.len();
    let data = table["data"].as_array().ok_or("沒有資料列")?;
    data.iter().map(|r| r.as_array().filter(|r| r.len() >= n).ok_or_else(|| "有一列的欄數不對".to_string())).collect()
}

/// 至少 95% 的列要符合「前日餘額加減當天的進出＝今日餘額」這類關係，不然就是欄位對錯了
fn mostly(what: &str, checks: &[bool]) -> Parsed<()> {
    let ok = checks.iter().filter(|x| **x).count();
    if checks.is_empty() || ok * 100 >= checks.len() * 95 { Ok(()) } else { Err(format!("{what}對不上（{}/{} 列）", checks.len() - ok, checks.len())) }
}

/// 讀一張表。`Ok(None)`：那天沒有資料（沒有開市或還沒公布）。`keep`：要留哪些代號
pub fn parse(k: Kind, m: Market, date: NaiveDate, v: &Value, keep: &dyn Fn(&str) -> bool) -> Parsed<Option<Table>> {
    let stat = text(&v["stat"]);
    if stat.contains("沒有符合條件") {
        return Ok(None);
    }
    if !stat.eq_ignore_ascii_case("ok") {
        return Err(format!("網站回應：{}", stat.chars().take(60).collect::<String>()));
    }
    let table = match (k, m) {
        (Kind::Price | Kind::Margin, Market::Twse) => {
            let name = if k == Kind::Price { "每日收盤行情" } else { "融資融券彙總" };
            let all = v["tables"].as_array().ok_or("沒有表格")?;
            all.iter().find(|t| text(&t["title"]).contains(name)).ok_or_else(|| format!("找不到「{name}」"))?
        }
        // 兩個市場都是第一張全市場合計、第二張一檔一列
        (Kind::DayTrading, _) => &v["tables"][1],
        (_, Market::Twse) => v,
        (_, Market::Tpex) => &v["tables"][0],
    };
    if table["data"].as_array().is_none_or(Vec::is_empty) {
        return Ok(None);
    }
    let day = date.format("%Y%m%d").to_string();
    if text(&v["date"]) != day {
        return Err(format!("要的是 {day}，網站給的是 {}", text(&v["date"])));
    }
    let mut out = Table::new();
    let mut checks = Vec::new();
    let mut common = 0;
    let mut add = |code: &Value, make: &mut dyn FnMut(&str) -> Parsed<Row>| -> Parsed<()> {
        let id = text(code).trim().to_string();
        common += usize::from(crate::stock::is_common_stock_id(&id));
        if keep(&id) {
            let row = make(&id).map_err(|e| format!("{id} {e}"))?;
            out.insert(id, row);
        }
        Ok(())
    };
    match k {
        Kind::Price => {
            // （代號, 開, 高, 低, 收, 股數, 金額, 筆數）
            let (fields, at): (&[(usize, &str)], [usize; 8]) = match m {
                Market::Twse => (
                    &[(0, "證券代號"), (2, "成交股數"), (3, "成交筆數"), (4, "成交金額"), (5, "開盤價"), (6, "最高價"), (7, "最低價"), (8, "收盤價"), (9, "漲跌(+/-)"), (10, "漲跌價差")],
                    [0, 5, 6, 7, 8, 2, 4, 3],
                ),
                Market::Tpex => (
                    &[(0, "代號"), (2, "收盤"), (3, "漲跌"), (4, "開盤"), (5, "最高"), (6, "最低"), (8, "成交股數"), (9, "成交金額(元)"), (10, "成交筆數")],
                    [0, 4, 5, 6, 2, 8, 9, 10],
                ),
            };
            for r in rows(table, fields)? {
                add(&r[at[0]], &mut |id| {
                    let bar = DailyBar {
                        stock_id: id.into(),
                        date,
                        open: price(&r[at[1]])?,
                        high: price(&r[at[2]])?,
                        low: price(&r[at[3]])?,
                        close: price(&r[at[4]])?,
                        volume: integer(&r[at[5]])?,
                        turnover: integer(&r[at[6]])?,
                        trades: integer(&r[at[7]])?,
                    };
                    let change = match m {
                        Market::Twse => change(&text(&r[9]), &text(&r[10])),
                        Market::Tpex => change("", &text(&r[3])),
                    };
                    Ok(Row::Price { bar, change })
                })?;
            }
        }
        Kind::Institutional => {
            const NAMES: [&str; 5] = ["Foreign_Investor", "Foreign_Dealer_Self", "Investment_Trust", "Dealer_self", "Dealer_Hedging"];
            let (fields, at): (&[(usize, &str)], [usize; 5]) = match m {
                Market::Twse => (
                    &[
                        (0, "證券代號"),
                        (2, "外陸資買進股數(不含外資自營商)"),
                        (3, "外陸資賣出股數(不含外資自營商)"),
                        (5, "外資自營商買進股數"),
                        (6, "外資自營商賣出股數"),
                        (8, "投信買進股數"),
                        (9, "投信賣出股數"),
                        (12, "自營商買進股數(自行買賣)"),
                        (13, "自營商賣出股數(自行買賣)"),
                        (15, "自營商買進股數(避險)"),
                        (16, "自營商賣出股數(避險)"),
                        (18, "三大法人買賣超股數"),
                    ],
                    [2, 5, 8, 12, 15],
                ),
                Market::Tpex => (
                    &[(0, "代號"), (2, "買進股數"), (3, "賣出股數"), (5, "買進股數"), (6, "賣出股數"), (8, "買進股數"), (11, "買進股數"), (14, "買進股數"), (17, "買進股數"), (20, "買進股數"), (23, "三大法人買賣超股數合計")],
                    [2, 5, 11, 14, 17],
                ),
            };
            for r in rows(table, fields)? {
                if m == Market::Tpex {
                    // 欄位名稱都一樣，用加總確認位置：外資合計＝外資＋外資自營商；自營商合計＝自行買賣＋避險
                    let n = |i: usize| integer(&r[i]).unwrap_or(i64::MIN / 8);
                    checks.push(n(2) + n(5) == n(8) && n(3) + n(6) == n(9) && n(14) + n(17) == n(20) && n(15) + n(18) == n(21));
                }
                add(&r[0], &mut |id| {
                    let one = |(investor, i): (&&str, usize)| Ok(StockInstitutional { stock_id: id.into(), date, investor: (*investor).into(), buy: integer(&r[i])?, sell: integer(&r[i + 1])? });
                    Ok(Row::Institutional(NAMES.iter().zip(at).map(one).collect::<Parsed<_>>()?))
                })?;
            }
            mostly("法人買賣的合計", &checks)?;
        }
        Kind::Margin => {
            // 資買、資賣、現償、資昨餘、資餘、資限、券買、券賣、券償、券昨餘、券餘、券限、資券互抵
            let (fields, at): (&[(usize, &str)], [usize; 13]) = match m {
                Market::Twse => (
                    &[
                        (0, "代號|股票代號"),
                        (2, "買進"),
                        (3, "賣出"),
                        (4, "現金償還"),
                        (5, "前日餘額"),
                        (6, "今日餘額"),
                        (7, "次一營業日限額|限額"),
                        (8, "買進"),
                        (9, "賣出"),
                        (10, "現券償還"),
                        (11, "前日餘額"),
                        (12, "今日餘額"),
                        (13, "次一營業日限額|限額"),
                        (14, "資券互抵"),
                    ],
                    [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
                ),
                Market::Tpex => (
                    &[
                        (0, "代號"),
                        (2, "前資餘額(張)"),
                        (3, "資買"),
                        (4, "資賣"),
                        (5, "現償"),
                        (6, "資餘額"),
                        (9, "資限額"),
                        (10, "前券餘額(張)"),
                        (11, "券賣"),
                        (12, "券買"),
                        (13, "券償"),
                        (14, "券餘額"),
                        (17, "券限額"),
                        (18, "資券相抵(張)"),
                    ],
                    [3, 4, 5, 2, 6, 9, 12, 11, 13, 10, 14, 17, 18],
                ),
            };
            for r in rows(table, fields)? {
                let mut x = [0i64; 13];
                for (v, i) in x.iter_mut().zip(at) {
                    *v = integer(&r[i])?;
                }
                checks.push(x[3] + x[0] - x[1] - x[2] == x[4] && x[9] + x[7] - x[6] - x[8] == x[10]);
                add(&r[0], &mut |id| {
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
            let (fields, at): (&[(usize, &str)], [usize; 3]) = match m {
                Market::Twse => (&[(0, "證券代號"), (3, "殖利率(%)"), (5, "本益比"), (6, "股價淨值比")], [5, 6, 3]),
                Market::Tpex => (&[(0, "股票代號"), (2, "本益比"), (5, "殖利率(%)"), (6, "股價淨值比")], [2, 6, 5]),
            };
            for r in rows(table, fields)? {
                add(&r[0], &mut |id| {
                    Ok(Row::Valuation(StockValuation { stock_id: id.into(), date, per: number(&r[at[0]])?, pbr: number(&r[at[1]])?, dividend_yield: number(&r[at[2]])? }))
                })?;
            }
        }
        Kind::Shareholding => {
            let (fields, code): (&[(usize, &str)], usize) = match m {
                Market::Twse => (&[(0, "證券代號"), (3, "發行股數"), (5, "全體外資及陸資持有股數"), (7, "全體外資及陸資持股比率"), (8, "外資及陸資共用法令投資上限比率")], 0),
                Market::Tpex => (&[(1, "代號"), (3, "發行股數(A)"), (5, "僑外資及陸資持有股數(C)"), (7, "僑外資及陸資持股比率(E=C/A)"), (8, "法令投資上限比率(F)")], 1),
            };
            for r in rows(table, fields)? {
                add(&r[code], &mut |id| {
                    Ok(Row::Shareholding(StockShareholding {
                        stock_id: id.into(),
                        date,
                        foreign_shares: integer(&r[5])?,
                        foreign_ratio: number(&r[7])?,
                        shares_issued: integer(&r[3])?,
                        foreign_limit_ratio: number(&r[8])?,
                    }))
                })?;
            }
        }
        Kind::SblBalance => {
            let fields: &[(usize, &str)] = match m {
                Market::Twse => &[(0, "代號"), (8, "前日餘額"), (9, "當日賣出"), (10, "當日還券"), (11, "當日調整"), (12, "當日餘額"), (13, "次一營業日可限額")],
                Market::Tpex => &[(0, "股票代號"), (8, "前日餘額"), (9, "當日賣出"), (10, "當日還券"), (11, "當日調整數額"), (12, "當日餘額"), (13, "次一營業日可借券賣出限額")],
            };
            for r in rows(table, fields)? {
                let mut x = [0i64; 6];
                for (v, i) in x.iter_mut().zip(8..14) {
                    *v = integer(&r[i])?;
                }
                checks.push(x[0] + x[1] - x[2] + x[3] == x[4]);
                add(&r[0], &mut |id| {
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
        Kind::DayTrading => {
            let mut sum = [0i64; 3]; // 股數、買進金額、賣出金額
            for r in rows(table, &[(0, "證券代號"), (3, "當日沖銷交易成交股數"), (4, "當日沖銷交易買進成交金額"), (5, "當日沖銷交易賣出成交金額")])? {
                let x = [integer(&r[3])?, integer(&r[4])?, integer(&r[5])?];
                sum.iter_mut().zip(x).for_each(|(s, x)| *s += x);
                add(&r[0], &mut |id| {
                    let one = json!({"date": date.to_string(), "Volume": x[0], "BuyAmount": x[1], "SellAmount": x[2]});
                    let one = one.as_object().cloned().expect("剛做的物件");
                    Ok(Row::Series(stock_series::DAY_TRADING.to_points(id, &[one]).map_err(|e| e.to_string())?))
                })?;
            }
            // 每一檔加起來要等於同一份回應裡的全市場合計，才是完整的表
            let total = rows(&v["tables"][0], &[(0, "當日沖銷交易總成交股數"), (2, "當日沖銷交易總買進成交金額"), (4, "當日沖銷交易總賣出成交金額")])?;
            let total = total.first().ok_or("沒有全市場合計")?;
            if sum != [integer(&total[0])?, integer(&total[2])?, integer(&total[4])?] {
                return Err("每一檔加起來和全市場合計對不上，可能還沒公布完".to_string());
            }
        }
    }
    let need = k.min_stocks(m);
    if common < need {
        return Err(format!("只有 {common} 檔股票（平常 {need} 檔以上），可能還沒公布完"));
    }
    Ok(Some(out))
}

/// 「115年12月21日」→ 2026-12-21
fn roc_date(s: &str) -> Option<NaiveDate> {
    let (y, rest) = s.trim().split_once('年')?;
    let (m, rest) = rest.split_once('月')?;
    let d = rest.strip_suffix('日')?;
    NaiveDate::from_ymd_opt(y.trim().parse::<i32>().ok()? + 1911, m.trim().parse().ok()?, d.trim().parse().ok()?)
}

/// 「115/02/26」→ 2026-02-26
fn roc_slash(s: &str) -> Option<NaiveDate> {
    let mut p = s.trim().split('/').map(|x| x.trim().parse::<u32>().ok());
    let (y, m, d) = (p.next()??, p.next()??, p.next()??);
    NaiveDate::from_ymd_opt(i32::try_from(y).ok()? + 1911, m, d)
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

/// 證交所「市場成交資訊」：一次一個月
pub fn month_url(day: NaiveDate) -> String {
    format!("{TWSE}/afterTrading/FMTQIK?date={}&response=json", day.format("%Y%m01"))
}

pub fn parse_month(v: &Value) -> Parsed<Vec<MarketDay>> {
    let stat = text(&v["stat"]);
    if !stat.eq_ignore_ascii_case("ok") {
        return Err(format!("網站回應：{}", stat.chars().take(60).collect::<String>()));
    }
    rows(v, &[(0, "日期"), (1, "成交股數"), (2, "成交金額"), (3, "成交筆數"), (4, "發行量加權股價指數")])?
        .into_iter()
        .map(|r| {
            let date = roc_slash(&text(&r[0])).ok_or_else(|| format!("看不懂的日期 {}", r[0]))?;
            Ok(MarketDay { date, volume: integer(&r[1])?, turnover: integer(&r[2])?, trades: integer(&r[3])?, close: price(&r[4])? })
        })
        .collect()
}

/// 借券成交明細：一段日子、全部股票，每檔每天彙總成一組（和 FinMind 逐檔抓的算法相同）
#[derive(Debug, Default)]
pub struct Lending {
    /// 股票 → 日期 → 那天的量、筆數、費率
    pub stocks: BTreeMap<String, BTreeMap<NaiveDate, Vec<StockSeriesPoint>>>,
    /// 有成交紀錄的日子。交易日全市場一定有幾百筆，所以在這裡的日子，沒出現的股票就是當天沒有借券成交
    pub days: BTreeSet<NaiveDate>,
}

pub fn parse_lending(v: &Value, keep: &dyn Fn(&str) -> bool) -> Parsed<Lending> {
    let stat = text(&v["stat"]);
    if stat.contains("沒有符合條件") {
        return Ok(Lending::default());
    }
    if !stat.eq_ignore_ascii_case("ok") {
        return Err(format!("網站回應：{}", stat.chars().take(60).collect::<String>()));
    }
    if v["data"].as_array().is_none_or(Vec::is_empty) {
        return Ok(Lending::default());
    }
    let list = rows(v, &[(0, "成交日期"), (1, "證券代號名稱"), (3, "成交數量(交易單位)"), (4, "成交費率")])?;
    // 註記裡的總筆數和拿到的一樣，才算拿齊了
    let total = v["notes"].as_array().into_iter().flatten().map(text).find_map(|n| n.strip_prefix("成交總筆數：")?.strip_suffix('筆')?.replace(',', "").parse::<usize>().ok());
    if total != Some(list.len()) {
        return Err(format!("總筆數 {total:?} 和拿到的 {} 筆不同", list.len()));
    }
    let mut by: BTreeMap<String, Vec<stock_series::Row>> = BTreeMap::new();
    let mut out = Lending::default();
    for r in list {
        let d = roc_date(&text(&r[0])).ok_or_else(|| format!("看不懂的日期 {}", r[0]))?;
        out.days.insert(d);
        let name = text(&r[1]);
        let id = name.split_whitespace().next().unwrap_or_default();
        if keep(id) {
            let one = json!({"date": d.to_string(), "volume": number(&r[3])?, "fee_rate": number(&r[4])?});
            by.entry(id.to_string()).or_default().push(one.as_object().cloned().expect("剛做的物件"));
        }
    }
    for (id, rows) in by {
        let mut days: BTreeMap<NaiveDate, Vec<StockSeriesPoint>> = BTreeMap::new();
        for p in stock_series::LENDING.to_points(&id, &rows).map_err(|e| e.to_string())? {
            days.entry(p.date).or_default().push(p);
        }
        out.stocks.insert(id, days);
    }
    Ok(out)
}

// ---------------------------------------------------------------- 抓

/// 拿一個網址的 JSON（測試用假的）
trait Source {
    async fn get(&self, m: Market, url: &str) -> Parsed<Value>;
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
    pub async fn fetch(&self, m: Market, url: &str) -> Parsed<Value> {
        let next = self.last.borrow().get(&m).map(|t| *t + GAP);
        if let Some(t) = next {
            tokio::time::sleep_until(t).await;
        }
        let r = self.web.get_json(url, TIMEOUT_SECS).await;
        self.last.borrow_mut().insert(m, tokio::time::Instant::now());
        r
    }
}

impl Source for Official {
    async fn get(&self, m: Market, url: &str) -> Parsed<Value> {
        self.fetch(m, url).await
    }
}

// ---------------------------------------------------------------- 寫進資料庫

/// 一次最多補幾個月（一個月一個請求）
const MAX_MONTHS: usize = 6;

/// 大盤日 K 有成交量是 0 的日子：FinMind 有時當天晚一點才補，有時整個月都沒有（2017-12、2018-09、2026-02）。
/// 大盤的模型只看有成交量的日子，少了的話「5 天後」會數錯。改用證交所的「市場成交資訊」補上：收盤指數一樣的才寫，
/// 官方也沒有的留著，下次再補。回傳補了哪幾天、哪裡沒補到。
pub async fn fill_market_volume(web: &Official, store: &mut impl Storage, index: &str) -> Result<(Vec<NaiveDate>, Vec<String>), StorageError> {
    fill_from(web, store, index).await
}

async fn fill_from(web: &impl Source, store: &mut impl Storage, index: &str) -> Result<(Vec<NaiveDate>, Vec<String>), StorageError> {
    let empty: Vec<DailyBar> = store.daily_bars(index, None, None)?.into_iter().filter(|b| b.volume == 0).collect();
    let months: BTreeSet<NaiveDate> = empty.iter().filter_map(|b| b.date.with_day(1)).collect();
    let (mut fixed, mut notes) = (Vec::new(), Vec::new());
    for m in months.into_iter().rev().take(MAX_MONTHS) {
        let month = match web.get(Market::Twse, &month_url(m)).await.and_then(|v| parse_month(&v)) {
            Ok(v) => v,
            Err(e) => {
                notes.push(format!("{} 沒補到：{e}", m.format("%Y-%m")));
                continue;
            }
        };
        for b in empty.iter().filter(|b| b.date.with_day(1) == Some(m)) {
            match month.iter().find(|x| x.date == b.date && x.volume > 0) {
                Some(x) if x.close == b.close => {
                    store.upsert_daily_bars(&[DailyBar { volume: x.volume, turnover: x.turnover, trades: x.trades, ..b.clone() }])?;
                    fixed.push(b.date);
                }
                Some(x) => notes.push(format!("{} 的收盤和官方不一樣（{}、{}），先不補", b.date, b.close, x.close)),
                None => notes.push(format!("{} 官方也還沒有", b.date)),
            }
        }
    }
    fixed.sort_unstable();
    Ok((fixed, notes))
}

/// 這一次用官方資料補了什麼
#[derive(Debug, Default)]
pub struct Report {
    /// 補了哪幾天（交易日）
    pub days: BTreeSet<NaiveDate>,
    /// 每種資料寫了幾檔（股票 × 天）
    pub written: BTreeMap<&'static str, usize>,
    /// 沒有用官方資料的原因；那些照舊向 FinMind 逐檔抓
    pub notes: Vec<String>,
    pub requests: usize,
    /// 要補的那天官方說沒有交易（休市）時，最後一個交易日：每日資料同步到這天的就是最新，不用再向 FinMind 逐檔問
    pub closed_since: Option<NaiveDate>,
    /// 範圍以外的股票補了幾筆日 K（檔 × 天）
    pub others: usize,
    /// 哪幾天的當沖改成定稿、幾檔的數字和當天公布的不同
    pub settled: Vec<(NaiveDate, usize)>,
    /// 當沖這次沒有改成定稿的原因（下次再試）
    pub unsettled: Option<String>,
}

/// 用官方全市場資料把 `stocks` 的每日資料補到 `through`（這一天的資料要已經公布完）。先同步過大盤（用加權指數的日子認交易日）。
/// `others`：範圍以外的上市櫃股票，只補日 K（同一張表就有，不用多問）。每月換選股範圍時要用它們最近的成交金額，
/// 沒有的話範圍外的股票都會被當成停牌，永遠換不進來
pub async fn sync(web: &Official, store: &mut impl StockStorage, stocks: &[String], others: &[String], through: NaiveDate) -> Result<Report, StorageError> {
    sync_from(web, store, stocks, others, through).await
}

async fn sync_from(web: &impl Source, store: &mut impl StockStorage, stocks: &[String], others: &[String], through: NaiveDate) -> Result<Report, StorageError> {
    let mut rep = Report::default();
    let back = |n: u64| through.checked_sub_days(Days::new(n)).unwrap_or(through);
    let mut open: BTreeSet<NaiveDate> = store.daily_bars("TAIEX", Some(back(90)), Some(through))?.iter().map(|b| b.date).collect();
    let Some(&known) = open.last() else { return Ok(rep) };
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
    let days: Vec<NaiveDate> = back(PRICE_LOOK_BACK)
        .iter_days()
        .take_while(|d| *d <= through)
        .filter(|d| open.contains(d) || (*d > known && !matches!(d.weekday(), Weekday::Sat | Weekday::Sun)))
        .collect();
    let mut full = BTreeSet::new(); // 範圍內的股票補了哪幾天
    for d in days {
        // 接得上：已經同步到的那天和 d 之間沒有別的交易日
        let fits = |l: Option<&NaiveDate>, open: &BTreeSet<NaiveDate>| l.is_some_and(|l| *l < d && open.range(*l..d).all(|x| x == l));
        let enough = |k: Kind, who: &BTreeSet<&str>, open: &BTreeSet<NaiveDate>| who.iter().filter(|s| fits(last.get(&(k, **s)), open)).count() >= MIN_STOCKS;
        let mut want: Vec<Kind> = if d >= back(LOOK_BACK) { Kind::ALL.into_iter().filter(|k| enough(*k, &wanted, &open)).collect() } else { Vec::new() };
        if !want.is_empty() && full.len() == MAX_DAYS {
            rep.notes.push(format!("要補的超過 {MAX_DAYS} 個交易日，{d} 起改由 FinMind 逐檔抓"));
            break;
        }
        if !want.is_empty() {
            full.insert(d);
        } else if enough(Kind::Price, &others, &open) {
            want.push(Kind::Price);
        }
        for k in want {
            let mut table = Table::new();
            let mut empty = Vec::new(); // 哪個市場說還沒有資料
            let mut failed = false;
            for m in Market::ALL {
                rep.requests += 1;
                let got = web.get(m, &url(k, m, d)).await.and_then(|v| parse(k, m, d, &v, &keep));
                match got {
                    Ok(Some(t)) => table.extend(t),
                    Ok(None) => empty.push(m.label()),
                    Err(e) => {
                        failed = true;
                        rep.notes.push(format!("{d} {}（{}）：{e}", k.dataset().label(), m.label()));
                    }
                }
            }
            if empty.len() == Market::ALL.len() && k == Kind::Price && !open.contains(&d) {
                // 兩個市場都說沒有行情，加權指數也沒有這一天：休市
                rep.closed_since = open.last().copied();
                break;
            }
            if !empty.is_empty() {
                rep.notes.push(format!("{d} {}（{}）：還沒有資料", k.dataset().label(), empty.join("、")));
            }
            if k == Kind::Price && !table.is_empty() {
                open.insert(d);
                rep.closed_since = None;
            }
            if k == Kind::Price && empty.is_empty() && !failed {
                rep.others += other_prices(store, &others, &table, d, |s| fits(last.get(&(k, s)), &open))?;
                for &s in &others {
                    if fits(last.get(&(k, s)), &open) {
                        last.insert((k, s), d);
                    }
                }
            }
            let mut n = 0;
            for (id, row) in &table {
                let Some(id) = wanted.get(id.as_str()).copied() else { continue };
                let l = last.get(&(k, id)).copied();
                if !fits(l.as_ref(), &open) {
                    continue;
                }
                match row {
                    Row::Price { bar, change } => {
                        mark_event(store, bar, *change, l)?;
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
                store.set_last_synced(k.dataset().dataset(), id, d)?;
                if k.dataset().weekly() {
                    // 今天已經有了：哪天官方抓不到，向 FinMind 補的仍然一天七分之一，不會全部一起問
                    store.set_last_synced(&format!("{}{CHECKED_SUFFIX}", k.dataset().dataset()), id, d)?;
                }
                last.insert((k, id), d);
                n += 1;
            }
            // 兩個市場的當沖表都拿到了，表裡沒有的是那天不能當沖的股票：進度照樣推過去，恢復以後才接得上
            if k == Kind::DayTrading && empty.is_empty() && !failed {
                for &s in &wanted {
                    if !table.contains_key(s) && fits(last.get(&(k, s)), &open) {
                        store.set_last_synced(k.dataset().dataset(), s, d)?;
                        last.insert((k, s), d);
                    }
                }
            }
            if n > 0 {
                rep.days.insert(d);
                *rep.written.entry(k.dataset().label()).or_default() += n;
            }
        }
    }
    settle_day_trading(web, store, &wanted, &open, &mut rep).await?;
    lending(web, store, &wanted, through, &mut rep).await?;
    Ok(rep)
}

/// 當沖當天公布的是初步的數字（2026-11-05、11-23 差到一成五）：[`SETTLED`] 個交易日前的已經定稿，把那天存過的再比一次、改成定稿
async fn settle_day_trading(web: &impl Source, store: &mut impl StockStorage, wanted: &BTreeSet<&str>, open: &BTreeSet<NaiveDate>, rep: &mut Report) -> Result<(), StorageError> {
    let mark = format!("{}{FINAL_SUFFIX}", Kind::DayTrading.dataset().dataset());
    let Some(&newest) = open.iter().rev().nth(SETTLED) else { return Ok(()) };
    let due: Vec<NaiveDate> = match store.last_synced(&mark, "ALL")? {
        Some(done) => open.iter().copied().filter(|d| *d > done && *d <= newest).take(MAX_DAYS).collect(),
        None => vec![newest],
    };
    let ids: Vec<String> = wanted.iter().map(ToString::to_string).collect();
    for d in due {
        rep.requests += Market::ALL.len();
        match final_numbers_from(web, store, &ids, d, &[Kind::DayTrading]).await {
            Ok(r) => {
                store.upsert_stock_series(&r.points)?;
                store.set_last_synced(&mark, "ALL", d)?;
                rep.settled.push((d, r.points.iter().map(|p| &p.stock_id).collect::<BTreeSet<_>>().len()));
            }
            Err(e) => {
                // 下次再試，當天公布的先留著用
                rep.unsettled = Some(e);
                break;
            }
        }
    }
    Ok(())
}

/// 範圍以外的股票：寫 `d` 這天的日 K，進度推到 `d`。兩個市場的表都拿到了、卻沒有這一檔，就是當天沒有它（停牌、剛下市），
/// 進度照樣推過去——不然復牌以後會因為「接不上」再也補不到（範圍以外的不向 FinMind 補）。回傳寫了幾檔
fn other_prices(store: &mut impl StockStorage, others: &BTreeSet<&str>, table: &Table, d: NaiveDate, fits: impl Fn(&str) -> bool) -> Result<usize, StorageError> {
    let dataset = Kind::Price.dataset().dataset();
    let due: Vec<&str> = others.iter().copied().filter(|s| fits(s)).collect();
    let mut bars = Vec::new();
    for s in &due {
        if let Some(Row::Price { bar, change }) = table.get(*s) {
            mark_event(store, bar, *change, store.last_synced(dataset, s)?)?;
            bars.push(bar.clone());
        }
    }
    store.upsert_daily_bars(&bars)?;
    for s in due {
        store.set_last_synced(dataset, s, d)?;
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

/// 借券成交：一個請求拿一段日子。有成交紀錄的日子就是公布了，沒出現的股票是當天沒有借券，也把進度推到那天
/// （FinMind 逐檔問的時候，沒有借券的股票每晚都會再問一次）
async fn lending(web: &impl Source, store: &mut impl StockStorage, wanted: &BTreeSet<&str>, through: NaiveDate, rep: &mut Report) -> Result<(), StorageError> {
    let ds = StockDataset::Series(&stock_series::LENDING);
    let oldest = through.checked_sub_days(Days::new(LENDING_DAYS)).unwrap_or(through);
    let mut behind: Vec<(&str, NaiveDate)> = Vec::new();
    for &s in wanted {
        if let Some(l) = store.last_synced(ds.dataset(), s)?
            && l < through
            && l >= oldest
        {
            behind.push((s, l));
        }
    }
    let Some(from) = behind.iter().map(|x| x.1).min().and_then(|d| d.succ_opt()) else { return Ok(()) };
    if behind.len() < MIN_STOCKS {
        return Ok(());
    }
    rep.requests += 1;
    let names: BTreeSet<&str> = behind.iter().map(|x| x.0).collect();
    let got = web.get(Market::Twse, &lending_url(from, through)).await.and_then(|v| parse_lending(&v, &|id| names.contains(id)));
    let list = match got {
        Ok(x) => x,
        Err(e) => {
            rep.notes.push(format!("{from}～{through} {}：{e}", ds.label()));
            return Ok(());
        }
    };
    let Some(&mark) = list.days.last() else { return Ok(()) };
    let mut n = 0;
    for (s, l) in behind {
        if l >= mark {
            continue;
        }
        let points: Vec<StockSeriesPoint> = list.stocks.get(s).into_iter().flat_map(|by| by.range(l..).filter(|(d, _)| **d > l).flat_map(|(_, p)| p.iter().cloned())).collect();
        store.upsert_stock_series(&points)?;
        store.set_last_synced(ds.dataset(), s, mark)?;
        n += 1;
    }
    if n > 0 {
        rep.days.insert(mark);
        *rep.written.entry(ds.label()).or_default() += n;
    }
    Ok(())
}

// ---------------------------------------------------------------- 每晚抽查

/// 抽幾檔向 FinMind 抓同一天、同樣 8 種資料，和剛寫進資料庫的官方資料逐欄比對的結果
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

/// 哪天網站的格式或內容變了，當晚就知道
pub async fn compare_with_finmind(client: &FinMindClient, store: &impl StockStorage, stocks: &[String], day: NaiveDate) -> Result<Sample, StorageError> {
    let mut out = Sample::default();
    for id in stocks {
        for ds in Kind::ALL.map(Kind::dataset).into_iter().chain([StockDataset::Series(&stock_series::LENDING)]) {
            // 當沖當天的數字還會更正，兩邊抓的時間不同就不一樣：比已經定稿的那天
            let day = if ds == Kind::DayTrading.dataset() {
                let Some(d) = store.last_synced(&format!("{}{FINAL_SUFFIX}", ds.dataset()), "ALL")? else { continue };
                d
            } else {
                day
            };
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

// ---------------------------------------------------------------- 改成定稿

/// 一個數字從多少改成多少（留底用，要改回來時看這個）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub stock_id: String,
    pub what: String,
    pub old: i64,
    pub new: i64,
}

/// [`final_numbers`] 找到的
#[derive(Debug, Default)]
pub struct FinalNumbers {
    /// 比了幾檔日 K、幾檔法人、幾檔當沖
    pub compared: (usize, usize, usize),
    /// 要寫回資料庫的日 K：只換了成交股數、金額、筆數
    pub bars: Vec<DailyBar>,
    pub flows: Vec<StockInstitutional>,
    /// 當沖要改的
    pub points: Vec<StockSeriesPoint>,
    pub changes: Vec<Change>,
    /// 開高低收也對不上的：不改，要人看
    pub refused: Vec<String>,
}

/// 可以改成定稿的資料
pub const FINAL_KINDS: [Kind; 3] = [Kind::Price, Kind::Institutional, Kind::DayTrading];

/// 某一天存過的成交股數、金額、筆數、法人買賣和當沖（`kinds`），和官方定稿的逐檔比，列出要改的；這裡不寫資料庫。
/// 同步過的日子不會重抓，太早抓存到的沒定稿數字要用這個改（2026-11-26、11-30，docs/DATA_SOURCES.md）。
/// 只看資料庫本來就有的列，不新增；要看的表有任何一張不能用，整天都不改
pub async fn final_numbers(web: &Official, store: &impl StockStorage, ids: &[String], day: NaiveDate, kinds: &[Kind]) -> Parsed<FinalNumbers> {
    final_numbers_from(web, store, ids, day, kinds).await
}

async fn final_numbers_from(web: &impl Source, store: &impl StockStorage, ids: &[String], day: NaiveDate, kinds: &[Kind]) -> Parsed<FinalNumbers> {
    let keep: BTreeSet<&str> = ids.iter().map(String::as_str).collect();
    let mut rows: Vec<(String, Row)> = Vec::new();
    for &k in kinds {
        for m in Market::ALL {
            let what = format!("{day} {}（{}）", k.dataset().label(), m.label());
            let table = web.get(m, &url(k, m, day)).await.and_then(|v| parse(k, m, day, &v, &|id| keep.contains(id)));
            rows.extend(table.map_err(|e| format!("{what}：{e}"))?.ok_or_else(|| format!("{what}：沒有資料"))?);
        }
    }
    let db = |e: StorageError| e.to_string();
    let mut out = FinalNumbers::default();
    let mut differ = |id: &str, what: &str, old: i64, new: i64| {
        if old != new {
            out.changes.push(Change { stock_id: id.into(), what: what.into(), old, new });
        }
        old != new
    };
    for (id, row) in rows {
        match row {
            Row::Price { bar, .. } => {
                let Some(old) = store.daily_bars(&id, Some(day), Some(day)).map_err(db)?.pop() else { continue };
                out.compared.0 += 1;
                if (old.open, old.high, old.low, old.close) != (bar.open, bar.high, bar.low, bar.close) {
                    out.refused.push(format!("{id} 收盤：資料庫 {}、官方 {}", old.close, bar.close));
                    continue;
                }
                let changed = [
                    differ(&id, "成交股數", old.volume, bar.volume),
                    differ(&id, "成交金額", old.turnover, bar.turnover),
                    differ(&id, "成交筆數", old.trades, bar.trades),
                ];
                if changed.contains(&true) {
                    out.bars.push(DailyBar { volume: bar.volume, turnover: bar.turnover, trades: bar.trades, ..old });
                }
            }
            Row::Institutional(new) => {
                let old = store.stock_institutional(&id, Some(day), Some(day)).map_err(db)?;
                out.compared.1 += usize::from(!old.is_empty());
                for n in new {
                    let Some(o) = old.iter().find(|o| o.investor == n.investor) else { continue };
                    let changed = [
                        differ(&id, &format!("{} 買", n.investor), o.buy, n.buy),
                        differ(&id, &format!("{} 賣", n.investor), o.sell, n.sell),
                    ];
                    if changed.contains(&true) {
                        out.flows.push(n);
                    }
                }
            }
            Row::Series(new) => {
                let prefix = new.first().and_then(|p| p.series.split(':').next()).unwrap_or_default().to_string();
                let old: BTreeMap<String, f64> = store.stock_series(&id, &prefix).map_err(db)?.into_iter().filter(|p| p.date == day).map(|p| (p.series, p.value)).collect();
                out.compared.2 += usize::from(!old.is_empty());
                for n in new {
                    let Some(o) = old.get(&n.series) else { continue };
                    if differ(&id, &n.series, *o as i64, n.value as i64) {
                        out.points.push(n);
                    }
                }
            }
            _ => {}
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use fincial_storage::{SqliteStorage, Storage};
    use futures_util::FutureExt;

    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    /// 2026-12-21 的官方回應，每張表各留幾檔：2330、8299、除權息的 1538、沒有成交的 1418 和 2073
    fn sample(name: &str) -> Value {
        let all: Value = serde_json::from_str(include_str!("official_sample.json")).unwrap();
        assert!(all[name].is_object(), "{name}");
        all[name].clone()
    }

    fn name(k: Kind, m: Market) -> &'static str {
        match (k, m) {
            (Kind::Price, Market::Twse) => "tw_price",
            (Kind::Institutional, Market::Twse) => "tw_inst",
            (Kind::Margin, Market::Twse) => "tw_margin",
            (Kind::Valuation, Market::Twse) => "tw_per",
            (Kind::Shareholding, Market::Twse) => "tw_qfii",
            (Kind::SblBalance, Market::Twse) => "tw_sbl",
            (Kind::DayTrading, Market::Twse) => "tw_dt",
            (Kind::Price, Market::Tpex) => "tp_price",
            (Kind::Institutional, Market::Tpex) => "tp_inst",
            (Kind::Margin, Market::Tpex) => "tp_margin",
            (Kind::Valuation, Market::Tpex) => "tp_per",
            (Kind::Shareholding, Market::Tpex) => "tp_qfii",
            (Kind::SblBalance, Market::Tpex) => "tp_sbl",
            (Kind::DayTrading, Market::Tpex) => "tp_dt",
        }
    }

    /// 資料那張表（證交所有的回應有好幾張，資料在最後一張；有的直接放在最外層）
    fn main_table(v: &mut Value) -> &mut Value {
        if v["tables"].is_array() { v["tables"].as_array_mut().unwrap().last_mut().unwrap() } else { v }
    }

    /// 上市 1001–1900、上櫃 5001–5700：每一檔都和樣本的第一檔（2330、8299）一樣，只有代號不同
    fn ids(m: Market) -> Vec<String> {
        let r = if m == Market::Twse { 1001..1901 } else { 5001..5701 };
        r.map(|i: i32| i.to_string()).collect()
    }

    fn page(k: Kind, m: Market, date: NaiveDate) -> Value {
        let mut v = sample(name(k, m));
        v["date"] = json!(date.format("%Y%m%d").to_string());
        let code = usize::from(k == Kind::Shareholding && m == Market::Tpex);
        let t = main_table(&mut v);
        let first = t["data"][0].clone();
        let rows = ids(m).into_iter().map(|id| {
            let mut r = first.clone();
            r[code] = json!(id);
            r
        });
        t["data"] = rows.collect();
        if k == Kind::DayTrading {
            total(&mut v);
        }
        v
    }

    /// 當沖：第一張表的全市場合計改成第二張表每一檔加起來
    fn total(v: &mut Value) {
        for (i, at) in [(3, 0), (4, 2), (5, 4)] {
            let sum: i64 = v["tables"][1]["data"].as_array().unwrap().iter().map(|r| integer(&r[i]).unwrap()).sum();
            v["tables"][0]["data"][0][at] = json!(sum.to_string());
        }
    }

    fn nothing(m: Market) -> Value {
        match m {
            Market::Twse => json!({"stat": "很抱歉，沒有符合條件的資料!"}),
            Market::Tpex => json!({"stat": "ok", "date": "20261223", "tables": [{"fields": [], "data": []}]}),
        }
    }

    #[test]
    fn real_tables_read_the_same_as_finmind() {
        let day = d("2026-12-21");
        // 樣本只有幾檔，先補到平常的檔數（代號 1001 起、5001 起，不和樣本的重複）
        let get = |k: Kind, m: Market| {
            let mut v = page(k, m, day);
            let mut real = sample(name(k, m));
            let real = main_table(&mut real)["data"].as_array().unwrap().clone();
            main_table(&mut v)["data"].as_array_mut().unwrap().extend(real);
            if k == Kind::DayTrading {
                total(&mut v);
            }
            parse(k, m, day, &v, &|id| ["2330", "8299", "1538", "1418", "2073"].contains(&id)).unwrap().unwrap()
        };
        let dec = |x: f64| decimal::from_f64(x).unwrap();
        // 標準答案是資料庫裡 FinMind 給的同一天資料
        let t = get(Kind::Price, Market::Twse);
        let Row::Price { bar, change } = &t["2330"] else { panic!() };
        assert_eq!((bar.open, bar.high, bar.low, bar.close), (dec(2160.0), dec(2200.0), dec(2145.0), dec(2195.0)));
        assert_eq!((bar.volume, bar.turnover, bar.trades, *change), (28_841_692, 62_875_317_915, 84_807, Some(70.0)));
        assert!(matches!(&t["1538"], Row::Price { change: None, .. }), "除權息那天不比價");
        let Row::Price { bar, change } = &t["1418"] else { panic!() };
        assert_eq!((bar.close, bar.volume, *change), (dec(0.0), 22, Some(0.0)), "只有零股成交：沒有開高低收");
        let t = get(Kind::Price, Market::Tpex);
        let Row::Price { bar, .. } = &t["8299"] else { panic!() };
        assert_eq!((bar.open, bar.close, bar.volume, bar.turnover, bar.trades), (dec(1500.0), dec(1530.0), 2_570_349, 3_881_220_785, 7689));
        assert!(matches!(&t["2073"], Row::Price { change: Some(0.0), .. }));

        let flows = |m, id: &str| {
            let Row::Institutional(v) = get(Kind::Institutional, m)[id].clone() else { panic!() };
            v.into_iter().map(|x| (x.investor, x.buy, x.sell)).collect::<Vec<_>>()
        };
        let row = |n: &str, b, s| (n.to_string(), b, s);
        assert_eq!(
            flows(Market::Twse, "2330"),
            [row("Foreign_Investor", 20_843_500, 14_454_754), row("Foreign_Dealer_Self", 0, 0), row("Investment_Trust", 586_025, 2660), row("Dealer_self", 1_142_500, 56_000), row("Dealer_Hedging", 902_610, 16_739)]
        );
        assert_eq!(
            flows(Market::Tpex, "8299"),
            [row("Foreign_Investor", 1_201_101, 675_107), row("Foreign_Dealer_Self", 0, 0), row("Investment_Trust", 141_731, 10_000), row("Dealer_self", 30_716, 173_490), row("Dealer_Hedging", 189_149, 82_937)]
        );
        let margin = |m, id: &str| {
            let Row::Margin(x) = get(Kind::Margin, m)[id].clone() else { panic!() };
            [x.margin_buy, x.margin_sell, x.margin_cash_repay, x.margin_balance, x.margin_limit, x.short_buy, x.short_sell, x.short_cash_repay, x.short_balance, x.short_limit, x.offset]
        };
        assert_eq!(margin(Market::Twse, "2330"), [659, 1202, 8, 27_413, 6_483_091, 4, 12, 0, 26, 6_483_091, 0]);
        assert_eq!(margin(Market::Tpex, "8299"), [61, 115, 1, 7199, 55_359, 20, 37, 0, 295, 55_359, 0]);
        let value = |m, id: &str| {
            let Row::Valuation(x) = get(Kind::Valuation, m)[id].clone() else { panic!() };
            [x.per, x.pbr, x.dividend_yield]
        };
        assert_eq!(value(Market::Twse, "2330"), [22.34, 8.13, 1.0]);
        assert_eq!(value(Market::Tpex, "8299"), [4.42, 2.84, 1.52]);
        let hold = |m, id: &str| {
            let Row::Shareholding(x) = get(Kind::Shareholding, m)[id].clone() else { panic!() };
            (x.foreign_shares, x.foreign_ratio, x.shares_issued, x.foreign_limit_ratio)
        };
        assert_eq!(hold(Market::Twse, "2330"), (17_483_988_248, 67.42, 25_932_364_970, 100.0));
        assert_eq!(hold(Market::Tpex, "8299"), (98_564_611, 44.58, 221_085_747, 100.0));
        let sbl = |m, id: &str| {
            let Row::Series(v) = get(Kind::SblBalance, m)[id].clone() else { panic!() };
            let by: BTreeMap<String, f64> = v.into_iter().map(|p| (p.series, p.value)).collect();
            ["ShortSales", "Returns", "CurrentDayBalance", "Quota"].map(|x| by[&format!("sbl:SBLShortSales{x}")])
        };
        assert_eq!(sbl(Market::Twse, "2330"), [62_000.0, 47_000.0, 12_678_514.0, 429_415.0]);
        assert_eq!(sbl(Market::Tpex, "8299"), [69_000.0, 0.0, 20_808_216.0, 44_242.0]);
        let day_trade = |m, id: &str| {
            let Row::Series(v) = get(Kind::DayTrading, m)[id].clone() else { panic!() };
            assert!(v.iter().all(|p| p.date == day && p.available == day));
            let by: BTreeMap<String, f64> = v.into_iter().map(|p| (p.series, p.value)).collect();
            ["Volume", "BuyAmount", "SellAmount"].map(|x| by[&format!("dt:{x}")])
        };
        assert_eq!(day_trade(Market::Twse, "2330"), [4_440_000.0, 9_625_530_000.0, 9_668_110_000.0]);
        assert_eq!(day_trade(Market::Tpex, "8299"), [1_247_000.0, 1_877_535_000.0, 1_884_575_000.0]);
    }

    #[test]
    fn changed_or_partial_tables_are_refused() {
        let day = d("2026-12-22");
        let read = |k, m, v: &Value| parse(k, m, day, v, &|_| true);
        for k in Kind::ALL {
            for m in Market::ALL {
                let good = page(k, m, day);
                assert_eq!(read(k, m, &good).unwrap().unwrap().len(), ids(m).len(), "{k:?} {m:?}");
                assert_eq!(read(k, m, &nothing(m)).unwrap(), None);
                assert!(parse(k, m, d("2026-12-21"), &good, &|_| true).is_err(), "日期不是要的那天");
                // 少一欄：後面的欄都移了位置
                let mut v = good.clone();
                let t = main_table(&mut v);
                t["fields"].as_array_mut().unwrap().remove(2);
                for r in t["data"].as_array_mut().unwrap() {
                    r.as_array_mut().unwrap().remove(2);
                }
                assert!(read(k, m, &v).is_err(), "{k:?} {m:?} 欄位變了");
                // 只有三分之一的股票
                let mut v = good.clone();
                let t = main_table(&mut v);
                t["data"].as_array_mut().unwrap().truncate(ids(m).len() / 3);
                assert!(read(k, m, &v).unwrap_err().contains("還沒公布完"), "{k:?} {m:?}");
            }
        }
        // 櫃買中心的法人買賣，欄位名稱都一樣：兩欄對調，加總就對不上
        let mut v = page(Kind::Institutional, Market::Tpex, day);
        for r in main_table(&mut v)["data"].as_array_mut().unwrap() {
            r.as_array_mut().unwrap().swap(2, 14);
        }
        assert!(read(Kind::Institutional, Market::Tpex, &v).unwrap_err().contains("合計"));
        // 餘額對不上前一天的餘額加減進出
        let mut v = page(Kind::Margin, Market::Twse, day);
        for r in main_table(&mut v)["data"].as_array_mut().unwrap() {
            r.as_array_mut().unwrap().swap(2, 3);
        }
        assert!(read(Kind::Margin, Market::Twse, &v).unwrap_err().contains("餘額"));
        // 當沖少一檔：檔數夠，但加起來和全市場合計對不上
        let mut v = page(Kind::DayTrading, Market::Twse, day);
        main_table(&mut v)["data"].as_array_mut().unwrap().pop();
        assert!(read(Kind::DayTrading, Market::Twse, &v).unwrap_err().contains("全市場合計對不上"));
    }

    #[test]
    fn price_change_column() {
        assert_eq!(change("<p style= color:green>-</p>", "1,017.60"), Some(-1017.6));
        assert_eq!(change("<p style= color:red>+</p>", "2.50"), Some(2.5));
        assert_eq!(change("<p>X</p>", "0.00"), None);
        assert_eq!(change("<p> </p>", "0.00"), Some(0.0));
        assert_eq!(change("", "+45.00 "), Some(45.0));
        assert_eq!(change("", "-0.55"), Some(-0.55));
        assert_eq!(change("", "--- "), Some(0.0));
        for x in ["除息 ", "除權 ", "除權息 ", "減資"] {
            assert_eq!(change("", x), None, "{x}");
        }
    }

    /// 假的網站：有準備的網址才有回應，其他的像網站掛掉
    #[derive(Default)]
    struct Fake {
        pages: HashMap<String, Value>,
        asked: RefCell<Vec<String>>,
    }

    impl Source for Fake {
        async fn get(&self, _: Market, url: &str) -> Parsed<Value> {
            self.asked.borrow_mut().push(url.to_string());
            self.pages.get(url).cloned().ok_or_else(|| "回應 503".to_string())
        }
    }

    #[test]
    fn a_market_day_without_volume_is_filled_from_the_official_month() {
        let fill = |web: &Fake, store: &mut SqliteStorage| fill_from(web, store, "TAIEX").now_or_never().expect("假網站不用等").unwrap();
        let mut store = SqliteStorage::open_in_memory().unwrap();
        let bar = |date: &str, close: f64, volume: i64| {
            let c = decimal::from_f64(close).unwrap();
            DailyBar { stock_id: "TAIEX".into(), date: d(date), open: c, high: c, low: c, close: c, volume, turnover: volume, trades: volume }
        };
        store.upsert_daily_bars(&[bar("2026-01-30", 32063.75, 7), bar("2026-02-02", 31624.03, 0), bar("2026-02-03", 32195.0, 0), bar("2026-02-04", 32289.81, 0)]).unwrap();
        let page = json!({"stat": "OK", "fields": ["日期", "成交股數", "成交金額", "成交筆數", "發行量加權股價指數", "漲跌點數"], "data": [
            ["115/02/02", "11,735,154,321", "771,419,543,919", "5,758,292", "31,624.03", "-439.72"],
            ["115/02/03", "11,518,844,202", "821,574,120,123", "4,708,431", "32,195.36", "571.33"]]});
        assert_eq!(month_url(d("2026-02-26")), "https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?date=20260201&response=json");
        let web = Fake { pages: HashMap::from([(month_url(d("2026-02-01")), page.clone())]), asked: RefCell::default() };
        let (fixed, notes) = fill(&web, &mut store);
        assert_eq!(fixed, [d("2026-02-02")], "收盤一樣的才補");
        assert!(notes.len() == 2 && notes[0].contains("不一樣") && notes[1].contains("還沒有"), "{notes:?}");
        let got = store.daily_bars("TAIEX", None, None).unwrap();
        assert_eq!((got[1].volume, got[1].turnover, got[1].trades), (11_735_154_321, 771_419_543_919, 5_758_292));
        assert_eq!((got[0].volume, got[2].volume, got[3].volume), (7, 0, 0), "別的日子不動");
        assert_eq!(web.asked.borrow().len(), 1, "一個月一個請求");
        // 網站出錯、欄位變了：不寫，寫明原因
        let broken = Fake { pages: HashMap::from([(month_url(d("2026-02-01")), json!({"stat": "OK", "fields": ["日期"], "data": []}))]), asked: RefCell::default() };
        let (fixed, notes) = fill(&broken, &mut store);
        assert!(fixed.is_empty() && notes[0].contains("欄位變了"), "{notes:?}");
        assert!(parse_month(&json!({"stat": "很抱歉，沒有符合條件的資料!"})).is_err());
        // 都有成交量：不問
        let mut full = SqliteStorage::open_in_memory().unwrap();
        full.upsert_daily_bars(&[bar("2026-01-30", 32063.75, 7)]).unwrap();
        let quiet = Fake { pages: HashMap::new(), asked: RefCell::default() };
        assert_eq!(fill(&quiet, &mut full), (Vec::new(), Vec::new()));
        assert!(quiet.asked.borrow().is_empty());
    }

    impl Fake {
        fn day(mut self, date: &str) -> Self {
            for k in Kind::ALL {
                for m in Market::ALL {
                    self.pages.insert(url(k, m, d(date)), page(k, m, d(date)));
                }
            }
            self
        }
        fn put(mut self, k: Kind, m: Market, date: &str, v: Value) -> Self {
            self.pages.insert(url(k, m, d(date)), v);
            self
        }
        fn lending(mut self, from: &str, to: &str, rows: &[(&str, &str, &str, &str)]) -> Self {
            let mut v = sample("tw_lend");
            v["data"] = rows.iter().map(|(day, id, volume, fee)| json!([day, format!("{id} 測試"), "議借", volume, fee, "10.00", "116年06月21日", 180, ""])).collect();
            v["notes"][0] = json!(format!("成交總筆數：{}筆", rows.len()));
            self.pages.insert(lending_url(d(from), d(to)), v);
            self
        }
        fn run(&self, s: &mut SqliteStorage, stocks: &[String], others: &[String], through: &str) -> Report {
            sync_from(self, s, stocks, others, d(through)).now_or_never().expect("假網站不用等").unwrap()
        }
    }

    fn bar(id: &str, date: NaiveDate, close: f64) -> DailyBar {
        let c = decimal::from_f64(close).unwrap();
        DailyBar { stock_id: id.into(), date, open: c, high: c, low: c, close: c, volume: 1000, turnover: 1_000_000, trades: 1 }
    }

    /// 大盤有到 `days` 的最後一天；上市 25 檔、上櫃 25 檔的每日資料都同步到 `synced`
    fn store(days: &[&str], synced: &str) -> (SqliteStorage, Vec<String>) {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        s.upsert_daily_bars(&days.iter().map(|x| bar("TAIEX", d(x), 30_000.0)).collect::<Vec<_>>()).unwrap();
        let stocks: Vec<String> = Market::ALL.into_iter().flat_map(|m| ids(m).into_iter().take(25)).collect();
        for id in &stocks {
            // 前一天的收盤照樣本的漲跌倒推，參考價才對得上（2330 漲 70、8299 漲 45）
            s.upsert_daily_bars(&[bar(id, d(synced), if id.starts_with('1') { 2125.0 } else { 1485.0 })]).unwrap();
            for ds in Kind::ALL.map(Kind::dataset).into_iter().chain([StockDataset::Series(&stock_series::LENDING)]) {
                s.set_last_synced(ds.dataset(), id, d(synced)).unwrap();
            }
        }
        (s, stocks)
    }

    fn last(s: &SqliteStorage, ds: StockDataset, id: &str) -> NaiveDate {
        s.last_synced(ds.dataset(), id).unwrap().unwrap()
    }

    const LENDING: StockDataset = StockDataset::Series(&stock_series::LENDING);

    /// 太早存的成交量、法人改成定稿：只改資料庫本來就有的列，開高低收對不上的不改，改過就沒有要改的
    #[test]
    fn preliminary_numbers_become_final() {
        let day = d("2026-12-21");
        let web = Fake::default().day("2026-12-21");
        let ids: Vec<String> = ["1001", "1002", "1003", "5001", "9999"].map(String::from).to_vec();
        let look = |web: &Fake, s: &SqliteStorage| final_numbers_from(web, s, &ids, day, &FINAL_KINDS).now_or_never().expect("假網站不用等");
        // 官方的那天：1001、1002、1003 和 2330 一樣，5001 和 8299 一樣
        let official = |k: Kind, m: Market, id: &str| parse(k, m, day, &page(k, m, day), &|x| x == id).unwrap().unwrap()[id].clone();
        let Row::Price { bar: real, .. } = official(Kind::Price, Market::Twse, "1001") else { panic!() };
        let Row::Institutional(flows) = official(Kind::Institutional, Market::Twse, "1001") else { panic!() };
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let as_id = |id: &str, b: &DailyBar| DailyBar { stock_id: id.into(), ..b.clone() };
        let early = DailyBar { volume: 28_000_000, turnover: 61_000_000_000, trades: 70_000, ..real.clone() };
        let wrong = DailyBar { close: early.low, ..early.clone() };
        // 1001 沒定稿、1002 已經是定稿、1003 連收盤都不對；5001、9999 資料庫沒有那天
        s.upsert_daily_bars(&[as_id("1001", &early), as_id("1002", &real), as_id("1003", &wrong)]).unwrap();
        let mut early_flows = flows.clone();
        early_flows[0].buy -= 1000;
        s.upsert_stock_institutional(&early_flows).unwrap();
        // 當沖：1001 存到的股數少了，買賣金額一樣
        let Row::Series(day_trade) = official(Kind::DayTrading, Market::Twse, "1001") else { panic!() };
        let mut early_trade = day_trade.clone();
        early_trade.iter_mut().filter(|p| p.series == "dt:Volume").for_each(|p| p.value -= 440_000.0);
        s.upsert_stock_series(&early_trade).unwrap();

        let r = look(&web, &s).unwrap();
        assert_eq!(r.compared, (3, 1, 1));
        assert_eq!(r.bars, [as_id("1001", &real)]);
        assert_eq!(r.flows, [flows[0].clone()]);
        let c = |what: &str, old, new| Change { stock_id: "1001".into(), what: what.into(), old, new };
        assert_eq!(
            r.changes,
            [
                c("成交股數", 28_000_000, 28_841_692),
                c("成交金額", 61_000_000_000, 62_875_317_915),
                c("成交筆數", 70_000, 84_807),
                c("Foreign_Investor 買", 20_842_500, 20_843_500),
                c("dt:Volume", 4_000_000, 4_440_000),
            ]
        );
        assert_eq!(r.points, day_trade.iter().filter(|p| p.series == "dt:Volume").cloned().collect::<Vec<_>>());
        assert!(r.refused.len() == 1 && r.refused[0].starts_with("1003 收盤"), "{:?}", r.refused);
        assert_eq!(s.daily_bars("1001", None, None).unwrap()[0].volume, 28_000_000, "只看，不寫");

        s.upsert_daily_bars(&r.bars).unwrap();
        s.upsert_stock_institutional(&r.flows).unwrap();
        s.upsert_stock_series(&r.points).unwrap();
        assert_eq!(s.stock_institutional("1001", None, None).unwrap().len(), flows.len(), "沒有多出列");
        let again = look(&web, &s).unwrap();
        assert!(again.changes.is_empty() && again.bars.is_empty() && again.flows.is_empty());

        // 有一張表不能用：整天都不改
        let mut broken = Fake::default().day("2026-12-21");
        broken.pages.remove(&url(Kind::Institutional, Market::Tpex, day));
        assert!(look(&broken, &s).unwrap_err().contains("法人（櫃買中心）：回應 503"));
        let closed = Fake::default().day("2026-12-21").put(Kind::Price, Market::Twse, "2026-12-21", nothing(Market::Twse));
        assert!(look(&closed, &s).unwrap_err().contains("日 K（證交所）：沒有資料"));
    }

    #[test]
    fn a_normal_night_is_fifteen_requests() {
        let (mut s, stocks) = store(&["2026-12-18", "2026-12-21", "2026-12-22"], "2026-12-21");
        // 1002 停牌很久、1003 除息、9999 官方沒有
        s.set_last_synced(Kind::Price.dataset().dataset(), "1002", d("2026-12-18")).unwrap();
        let mut stocks = stocks;
        stocks.push("9999".into());
        s.set_last_synced(Kind::Price.dataset().dataset(), "9999", d("2026-12-21")).unwrap();
        let mut price = page(Kind::Price, Market::Twse, d("2026-12-22"));
        main_table(&mut price)["data"][2][9] = json!("<p>X</p>");
        let web = Fake::default()
            .day("2026-12-22")
            .put(Kind::Price, Market::Twse, "2026-12-22", price)
            .lending("2026-12-22", "2026-12-22", &[("115年12月22日", "1001", "300", "1.00"), ("115年12月22日", "1001", "100", "3.00"), ("115年12月22日", "2888", "7", "0.50")]);
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert_eq!(rep.notes, Vec::<String>::new());
        assert_eq!((rep.requests, web.asked.borrow().len()), (15, 15));
        assert_eq!(rep.days.iter().copied().collect::<Vec<_>>(), [d("2026-12-22")]);
        assert_eq!(rep.closed_since, None);
        assert_eq!(rep.written["日 K"], 49, "接不上的 1002、官方沒有的 9999 不寫");
        assert_eq!(rep.written["法人"], 50);
        assert_eq!(rep.written["借券成交"], 50, "當天沒有借券的股票也推到那天");
        for id in ["1001", "5025"] {
            for ds in Kind::ALL.map(Kind::dataset) {
                assert_eq!(last(&s, ds, id), d("2026-12-22"), "{id} {}", ds.label());
            }
        }
        assert_eq!(last(&s, StockDataset::Price, "1002"), d("2026-12-18"), "留給 FinMind 補中間的日子");
        assert_eq!(last(&s, StockDataset::Price, "9999"), d("2026-12-21"));
        assert_eq!(s.daily_bars("1001", Some(d("2026-12-22")), None).unwrap()[0].volume, 28_841_692);
        assert_eq!(s.last_synced(PRICE_EVENT, "1003").unwrap(), Some(d("2026-12-22")), "官方寫 X 的馬上補查除權息");
        assert_eq!(s.last_synced(PRICE_EVENT, "1001").unwrap(), None);
        let lend: BTreeMap<String, f64> = s.stock_series("1001", "lend").unwrap().into_iter().map(|p| (p.series, p.value)).collect();
        assert_eq!((lend["lend:volume"], lend["lend:trades"], lend["lend:fee_rate"]), (400.0, 2.0, 1.5));
        assert!(s.stock_series("1004", "lend").unwrap().is_empty());
        // 再跑一次：都是最新的，一個請求都不用
        let again = Fake::default();
        let rep = again.run(&mut s, &stocks[..50], &[], "2026-12-22");
        assert!(rep.days.is_empty() && again.asked.borrow().is_empty());
    }

    #[test]
    fn what_the_official_sites_cannot_give_is_left_for_finmind() {
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-21");
        let mut web = Fake::default().day("2026-12-22").put(Kind::SblBalance, Market::Twse, "2026-12-22", nothing(Market::Twse)).put(Kind::SblBalance, Market::Tpex, "2026-12-22", nothing(Market::Tpex));
        web.pages.remove(&url(Kind::Margin, Market::Twse, d("2026-12-22")));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert_eq!(rep.notes.len(), 3, "{:?}", rep.notes);
        assert!(rep.notes[0].contains("融資融券（證交所）：回應 503"));
        assert!(rep.notes[1].contains("借券賣出餘額（證交所、櫃買中心）：還沒有資料"), "{}", rep.notes[1]);
        assert!(rep.notes[2].contains("借券成交"));
        assert_eq!(last(&s, StockDataset::Margin, "1001"), d("2026-12-21"), "證交所那邊沒拿到");
        assert_eq!(last(&s, StockDataset::Margin, "5001"), d("2026-12-22"), "櫃買中心的照用");
        assert_eq!(last(&s, Kind::SblBalance.dataset(), "5001"), d("2026-12-21"));
        assert_eq!(last(&s, LENDING, "1001"), d("2026-12-21"));
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-22"));
    }

    #[test]
    fn holidays_and_missed_days() {
        // 大盤還沒有 12-23 的資料，兩個市場也都沒有行情：休市
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22"], "2026-12-22");
        let web = Fake::default().put(Kind::Price, Market::Twse, "2026-12-23", nothing(Market::Twse)).put(Kind::Price, Market::Tpex, "2026-12-23", nothing(Market::Tpex)).lending("2026-12-23", "2026-12-23", &[]);
        let rep = web.run(&mut s, &stocks, &[], "2026-12-23");
        assert_eq!((rep.closed_since, rep.requests, rep.days.len()), (Some(d("2026-12-22")), 3, 0));
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-22"));

        // 漏了兩天：照順序補；12-22 大盤有資料、官方也有
        let (mut s, stocks) = store(&["2026-12-18", "2026-12-21", "2026-12-22"], "2026-12-18");
        let web = Fake::default().day("2026-12-21").day("2026-12-22").lending("2026-12-19", "2026-12-22", &[("115年12月21日", "1001", "300", "1.00"), ("115年12月22日", "5001", "100", "3.00")]);
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        assert_eq!((rep.requests, rep.written["日 K"], rep.closed_since), (29, 100, None));
        assert_eq!(s.daily_bars("1001", Some(d("2026-12-19")), None).unwrap().len(), 2);
        assert_eq!(last(&s, LENDING, "1001"), d("2026-12-22"));

        // 漏太多天：只補前 5 天，其他留給 FinMind（一檔一次請求就能補一整段）
        let days = ["2026-12-09", "2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18"];
        let (mut s, stocks) = store(&days, days[0]);
        let web = days.iter().fold(Fake::default(), |w, x| w.day(x));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-18");
        assert_eq!(rep.days.len(), MAX_DAYS);
        assert!(rep.notes.iter().any(|n| n.contains("2026-12-17 起改由 FinMind")), "{:?}", rep.notes);
        assert_eq!(last(&s, StockDataset::Price, "1001"), d("2026-12-16"));
    }

    #[test]
    fn other_stocks_only_get_prices() {
        let days = ["2026-12-14", "2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21", "2026-12-22"];
        let (mut s, stocks) = store(&days, "2026-12-21");
        let price = StockDataset::Price.dataset();
        // 範圍以外：1100 起 30 檔停在 12-14（補得到 6 天，不受 5 天限制）；1900 沒有同步過；9998 官方的表裡沒有（停牌）
        let mut others: Vec<String> = (1100..1130).map(|i| i.to_string()).collect();
        others.push("9998".into());
        for id in &others {
            s.set_last_synced(price, id, d("2026-12-14")).unwrap();
        }
        others.extend(["1900".to_string(), "1001".to_string()]); // 1001 也在範圍內：不算範圍以外
        let web = days[1..].iter().fold(Fake::default(), |w, x| w.day(x)).lending("2026-12-22", "2026-12-22", &[("115年12月22日", "1001", "300", "1.00")]);
        let rep = web.run(&mut s, &stocks, &others, "2026-12-22");
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        assert_eq!(rep.others, 30 * 6);
        assert_eq!(rep.requests, 5 * 2 + 15 + 2, "前 5 天只問日 K；最後 2 個是把 12-17 的當沖改成定稿");
        assert_eq!(rep.settled, [(d("2026-12-17"), 0)]);
        assert_eq!(rep.written["日 K"], 50, "範圍內的只補 12-22");
        assert_eq!(s.daily_bars("1100", None, None).unwrap().len(), 6);
        assert_eq!(last(&s, StockDataset::Price, "9998"), d("2026-12-22"), "停牌的也推過去，復牌後才接得上");
        assert_eq!(s.last_synced(price, "1900").unwrap(), None);
        assert_eq!(s.last_synced(Kind::Margin.dataset().dataset(), "1100").unwrap(), None);
        // 有一個市場沒拿到（掛掉，或還沒公布）：範圍以外的都不動（不然會把上市的當成停牌，漏掉那天）
        let mut web = Fake::default().day("2026-12-23");
        web.pages.remove(&url(Kind::Price, Market::Twse, d("2026-12-23")));
        s.upsert_daily_bars(&[bar("TAIEX", d("2026-12-23"), 30_000.0)]).unwrap();
        let rep = web.run(&mut s, &stocks, &others, "2026-12-23");
        assert_eq!(rep.others, 0);
        assert_eq!(last(&s, StockDataset::Price, "1100"), d("2026-12-22"));
        let web = Fake::default().day("2026-12-23").put(Kind::Price, Market::Twse, "2026-12-23", nothing(Market::Twse));
        let rep = web.run(&mut s, &stocks, &others, "2026-12-23");
        assert_eq!((rep.others, rep.closed_since), (0, None), "櫃買中心有行情就不是休市");
        assert!(rep.notes.iter().any(|n| n.contains("日 K（證交所）：還沒有資料")), "{:?}", rep.notes);
        assert_eq!(last(&s, StockDataset::Price, "1100"), d("2026-12-22"));
        assert_eq!(last(&s, StockDataset::Price, "5001"), d("2026-12-23"), "範圍內的櫃買股票照寫");
    }

    /// 當沖：表裡沒有的股票（那天不能當沖）進度也推過去，恢復以後接得上；有一個市場沒拿到就都不動
    #[test]
    fn stocks_that_cannot_be_day_traded_keep_up() {
        const DT: StockDataset = StockDataset::Series(&stock_series::DAY_TRADING);
        let checked = format!("{}{CHECKED_SUFFIX}", DT.dataset());
        let (mut s, stocks) = store(&["2026-12-21", "2026-12-22", "2026-12-23"], "2026-12-21");
        let mut table = page(Kind::DayTrading, Market::Twse, d("2026-12-22"));
        main_table(&mut table)["data"].as_array_mut().unwrap().retain(|r| r[0] != "1003");
        total(&mut table);
        let web = Fake::default().day("2026-12-22").put(Kind::DayTrading, Market::Twse, "2026-12-22", table).lending("2026-12-22", "2026-12-22", &[("115年12月22日", "1001", "300", "1.00")]);
        let rep = web.run(&mut s, &stocks, &[], "2026-12-22");
        assert!(rep.notes.is_empty(), "{:?}", rep.notes);
        assert_eq!(rep.written["當沖"], 49);
        assert_eq!((last(&s, DT, "1001"), last(&s, DT, "1003")), (d("2026-12-22"), d("2026-12-22")));
        assert!(s.stock_series("1003", "dt").unwrap().is_empty() && s.stock_series("1001", "dt").unwrap().len() == 3);
        assert_eq!(s.last_synced(&checked, "1001").unwrap(), Some(d("2026-12-22")), "向 FinMind 補的時候仍然一週分散");
        // 隔天上市的表掛了：上市的、沒有列在表裡的都留在原地
        let mut web = Fake::default().day("2026-12-23").lending("2026-12-23", "2026-12-23", &[("115年12月23日", "1001", "300", "1.00")]);
        web.pages.remove(&url(Kind::DayTrading, Market::Twse, d("2026-12-23")));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-23");
        assert!(rep.notes.len() == 1 && rep.notes[0].contains("當沖（證交所）：回應 503"), "{:?}", rep.notes);
        assert_eq!((last(&s, DT, "1003"), last(&s, DT, "5001")), (d("2026-12-22"), d("2026-12-23")));
    }

    /// 當沖：三個交易日前的改成定稿；那天的表拿不到就下次再試，做過的不再問
    #[test]
    fn day_trading_becomes_final_three_days_later() {
        const DT: StockDataset = StockDataset::Series(&stock_series::DAY_TRADING);
        let mark = format!("{}{FINAL_SUFFIX}", DT.dataset());
        let days = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", "2026-12-21"];
        let (mut s, stocks) = store(&days, "2026-12-18");
        let volume = |s: &SqliteStorage, id: &str, day: &str| s.stock_series(id, "dt:Volume").unwrap().into_iter().find(|p| p.date == d(day)).map(|p| p.value);
        let early = |id: &str, day: &str, value: f64| StockSeriesPoint { stock_id: id.into(), series: "dt:Volume".into(), date: d(day), available: d(day), value };
        // 12-16：1001 存到的是初步的、1002 已經是定稿、其他沒有那天的
        s.upsert_stock_series(&[early("1001", "2026-12-16", 4_000_000.0), early("1002", "2026-12-16", 4_440_000.0)]).unwrap();
        // 12-16 只有上市的拿得到：不改，也不記成做過；當天的照樣補
        let web = Fake::default()
            .day("2026-12-21")
            .put(Kind::DayTrading, Market::Twse, "2026-12-16", page(Kind::DayTrading, Market::Twse, d("2026-12-16")))
            .lending("2026-12-19", "2026-12-21", &[("115年12月21日", "1001", "300", "1.00")]);
        let rep = web.run(&mut s, &stocks, &[], "2026-12-21");
        assert!(rep.settled.is_empty() && rep.unsettled.as_deref().is_some_and(|e| e.contains("2026-12-16 當沖（櫃買中心）")), "{:?}", rep.unsettled);
        assert_eq!((volume(&s, "1001", "2026-12-16"), s.last_synced(&mark, "ALL").unwrap()), (Some(4_000_000.0), None));
        assert_eq!(volume(&s, "1001", "2026-12-21"), Some(4_440_000.0));
        // 下次只要再問那天的兩張表
        let web = Market::ALL.into_iter().fold(Fake::default(), |w, m| w.put(Kind::DayTrading, m, "2026-12-16", page(Kind::DayTrading, m, d("2026-12-16"))));
        let rep = web.run(&mut s, &stocks, &[], "2026-12-21");
        assert_eq!((rep.requests, rep.settled, rep.unsettled), (2, vec![(d("2026-12-16"), 1)], None));
        assert_eq!((volume(&s, "1001", "2026-12-16"), volume(&s, "1003", "2026-12-16")), (Some(4_440_000.0), None), "只改本來就有的");
        let again = Fake::default();
        again.run(&mut s, &stocks, &[], "2026-12-21");
        assert!(again.asked.borrow().is_empty(), "{:?}", again.asked.borrow());
    }

    #[test]
    fn lending_must_be_complete() {
        let day = "115年12月22日";
        let web = Fake::default().lending("2026-12-22", "2026-12-22", &[(day, "1001", "300", "1.00"), (day, "1002", "100", "3.00")]);
        let mut v = web.pages.values().next().unwrap().clone();
        let got = parse_lending(&v, &|id| id == "1001").unwrap();
        assert_eq!((got.stocks.len(), got.days.len()), (1, 1));
        v["data"].as_array_mut().unwrap().pop();
        assert!(parse_lending(&v, &|_| true).unwrap_err().contains("總筆數"));
        assert_eq!(roc_date("116年01月04日"), Some(d("2027-01-04")));
        assert_eq!(roc_date("2027-01-04"), None);
    }
}

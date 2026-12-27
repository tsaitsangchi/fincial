//! 對個股預測可能有用、免費公布的官方資料（2026-12-24 使用者：「預測更準的相關資料也要自動讀」）：
//! 期交所的個股期貨行情和大額交易人部位、證交所和櫃買中心的注意股與處置股、公開資訊觀測站的庫藏股。
//!
//! 這裡只負責認得內容（歷史檔和每晚抓的新資料用同一套）；抓網頁在 `fincial_data::extra`。
//! 期交所的歷史檔是 Big5 的 CSV：要用的欄位（日期、代碼、數字）都是英數字，直接照位元組讀；名稱只拿來認「小型」。
//! 每晚的是它公開介面的 JSON（[`Row`]）：欄位一樣，只是名字變英文。
//!
//! 期貨代碼的前兩碼（例如 CD）同一季只對到一檔股票，下市後代碼會給別檔用，所以每一季照結算價和現貨收盤價重新認（[`owners`]）。

use std::collections::{BTreeMap, HashMap, HashSet};

use chrono::{Datelike, Days, NaiveDate};
use serde_json::Value;

/// 一口標準的股票期貨是幾股；「小型」是 100 股
pub const LOT: f64 = 2000.0;
const MINI_LOT: f64 = 100.0;
/// 「小型」兩個字的 Big5
const MINI: &[u8] = &[0xA4, 0x70, 0xAB, 0xAC];
/// 認期貨是哪一檔股票：一季裡結算價和收盤價差多少的中位數最多 1.5%、第二像的至少再多 1 個百分點、至少有幾天可以比
const NEAR: f64 = 0.015;
const APART: f64 = 0.01;
const DAYS: usize = 5;
/// 已經認出來的，下一季差距在這以內就算還是同一檔（除息前期貨會比較低）
const KEEP: f64 = 0.03;

/// 一個契約月份一天的行情（一般交易時段）
#[derive(Debug, Clone, PartialEq)]
pub struct Future {
    pub date: NaiveDate,
    /// 代碼，例如 `CDF`
    pub code: String,
    /// 到期年月，例如 202612
    pub month: u32,
    pub close: Option<f64>,
    pub settle: Option<f64>,
    pub volume: f64,
    pub open_interest: f64,
}

/// 一檔股票期貨（全部月份合計）一天的大額交易人部位，單位是口
#[derive(Debug, Clone, PartialEq)]
pub struct Large {
    pub date: NaiveDate,
    /// 代碼前兩碼，例如 `CD`
    pub code: String,
    pub mini: bool,
    /// 標的是 ETF（不是股票）
    pub etf: bool,
    /// 只算特定法人（證券自營商、外資、投信）的
    pub institution: bool,
    /// 前五大買、前五大賣、前十大買、前十大賣
    pub held: [f64; 4],
    pub open_interest: f64,
}

fn text(b: &[u8]) -> &str {
    std::str::from_utf8(b).map_or("", |s| s.trim().trim_matches('"').trim())
}

fn number(b: &[u8]) -> Option<f64> {
    text(b).replace(',', "").parse().ok()
}

/// `2016/1/4`、`2016/01/04`
fn day(b: &[u8]) -> Option<NaiveDate> {
    let mut p = text(b).split('/').map(str::parse::<u32>);
    let (y, m, d) = (p.next()?.ok()?, p.next()?.ok()?, p.next()?.ok()?);
    NaiveDate::from_ymd_opt(i32::try_from(y).ok()?, m, d)
}

/// 一列的欄位。Big5 的第二個位元組最小是 0x40，不會是逗號或換行，所以可以直接照位元組切
fn rows(csv: &[u8]) -> impl Iterator<Item = Vec<&[u8]>> {
    csv.split(|b| *b == b'\n').map(|l| l.split(|b| *b == b',').collect())
}

/// 期貨每日行情（`futDataDown`）：只留代碼三碼、不是價差單、有未沖銷契約數（一般交易時段）的列
pub fn futures(csv: &[u8]) -> Vec<Future> {
    rows(csv)
        .filter_map(|r| {
            let (code, month) = (text(r.get(1)?), text(r.get(2)?));
            if r.len() < 12 || code.len() != 3 || month.len() != 6 {
                return None;
            }
            Some(Future {
                date: day(r[0])?,
                code: code.to_string(),
                month: month.parse().ok()?,
                close: number(r[6]).filter(|x| *x > 0.0),
                settle: number(r[10]).filter(|x| *x > 0.0),
                volume: number(r[9]).unwrap_or(0.0),
                open_interest: number(r[11])?,
            })
        })
        .collect()
}

/// 期貨大額交易人未沖銷部位（`dlLargeTraderFutDown`）：只留全部月份合計、代碼兩碼（股票期貨）的列
pub fn large_traders(csv: &[u8]) -> Vec<Large> {
    rows(csv)
        .filter_map(|r| {
            let code = text(r.get(1)?);
            if r.len() < 10 || code.len() != 2 || text(r[3]) != "999999" {
                return None;
            }
            Some(Large {
                date: day(r[0])?,
                code: code.to_string(),
                mini: r[2].windows(MINI.len()).any(|w| w == MINI),
                etf: r[2].windows(3).any(|w| w == b"ETF"),
                institution: text(r[4]) == "1",
                held: [number(r[5])?, number(r[6])?, number(r[7])?, number(r[8])?],
                open_interest: number(r[9])?,
            })
        })
        .collect()
}

/// 期交所公開介面的一列：值都是文字，沒有的寫 `-` 或 `NULL`
pub struct Row(serde_json::Map<String, Value>);

impl Row {
    /// 一張表的每一列；內容不是表的時候是空的
    pub fn all(json: &[u8]) -> Vec<Self> {
        serde_json::from_slice::<Vec<_>>(json.strip_prefix(b"\xef\xbb\xbf").unwrap_or(json)).unwrap_or_default().into_iter().map(Self).collect()
    }

    pub fn text(&self, key: &str) -> &str {
        self.0.get(key).and_then(Value::as_str).unwrap_or("").trim()
    }

    pub fn number(&self, key: &str) -> Option<f64> {
        number(self.text(key).as_bytes()).filter(|x| x.is_finite())
    }

    pub fn day(&self) -> Option<NaiveDate> {
        NaiveDate::parse_from_str(self.text("Date"), "%Y%m%d").ok()
    }
}

/// 公開介面的期貨行情是全部商品：只留股票期貨。大額交易人表裡股票期貨的代碼是兩碼，指數、黃金、原油是三碼
/// （沒有分開的話，價錢剛好像某檔股票的黃金期貨會被認成那一檔）
pub fn stocks_only(futures: &mut Vec<Future>, large: &[Large]) {
    let codes: HashSet<&str> = large.iter().map(|l| l.code.as_str()).collect();
    futures.retain(|f| codes.contains(&f.code[..2]));
}

/// 期貨每日行情（公開介面 `DailyMarketReportFut`）：留的列和 [`futures`] 相同
pub fn futures_day(json: &[u8]) -> Vec<Future> {
    Row::all(json)
        .iter()
        .filter_map(|r| {
            let (code, month) = (r.text("Contract"), r.text("ContractMonth(Week)"));
            if code.len() != 3 || month.len() != 6 {
                return None;
            }
            Some(Future {
                date: r.day()?,
                code: code.into(),
                month: month.parse().ok()?,
                close: r.number("Last").filter(|x| *x > 0.0),
                settle: r.number("SettlementPrice").filter(|x| *x > 0.0),
                volume: r.number("Volume").unwrap_or(0.0),
                open_interest: r.number("OpenInterest")?,
            })
        })
        .collect()
}

/// 期貨大額交易人（公開介面 `OpenInterestOfLargeTradersFutures`）：留的列和 [`large_traders`] 相同；全部月份合計在這裡寫 999912
pub fn large_day(json: &[u8]) -> Vec<Large> {
    Row::all(json)
        .iter()
        .filter_map(|r| {
            let (code, name) = (r.text("Contract"), r.text("ContractName"));
            if code.len() != 2 || !["999912", "999999"].contains(&r.text("SettlementMonth")) {
                return None;
            }
            Some(Large {
                date: r.day()?,
                code: code.into(),
                mini: name.contains("小型"),
                etf: name.contains("ETF"),
                institution: r.text("TypeOfTraders") == "1",
                held: [r.number("Top5Buy")?, r.number("Top5Sell")?, r.number("Top10Buy")?, r.number("Top10Sell")?],
                open_interest: r.number("OIOfMarket")?,
            })
        })
        .collect()
}

/// 一檔上市權證一天的成交（有成交的才有）
#[derive(Debug, Clone, PartialEq)]
pub struct WarrantDay {
    pub date: NaiveDate,
    pub code: String,
    pub name: String,
    /// 幾張（一張 1,000 單位）
    pub lots: f64,
    /// 成交均價（元，一單位）
    pub price: f64,
}

/// 上市權證每日成交的一列有沒有成交
fn traded(r: &Row) -> Option<(f64, f64)> {
    let units = r.number("成交張數").or_else(|| r.number("成交數量"))?;
    let money = r.number("成交金額")?;
    (units > 0.0 && money > 0.0).then_some((units, money))
}

/// 上市權證每日成交（公開介面 `t187ap42_L`，民國日期）。成交量的欄位在介面說明裡叫「成交張數」，同一種表的上櫃版寫的卻是單位數，
/// 所以看整張表的均價來分：一單位多半 0.2～5 元，中位數超過 100 就是照張數寫的
pub fn warrants_day(json: &[u8]) -> Vec<WarrantDay> {
    let mut v: Vec<WarrantDay> = Row::all(json)
        .iter()
        .filter_map(|r| {
            let (units, money) = traded(r)?;
            let n: u32 = r.text("交易日期").parse().ok()?;
            let date = NaiveDate::from_ymd_opt(i32::try_from(n / 10_000).ok()? + 1911, n / 100 % 100, n % 100)?;
            Some(WarrantDay { date, code: r.text("權證代號").into(), name: r.text("權證名稱").into(), lots: units / 1000.0, price: money / units })
        })
        .collect();
    let mut p: Vec<f64> = v.iter().map(|x| x.price).collect();
    p.sort_by(f64::total_cmp);
    if p.get(p.len() / 2).is_some_and(|m| *m > 100.0) {
        for x in &mut v {
            (x.lots, x.price) = (x.lots * 1000.0, x.price / 1000.0);
        }
    }
    v
}

/// 上市權證每日成交有四、五萬列，大多沒有成交：存檔前只留有成交的
pub fn traded_only(json: &[u8]) -> Result<Vec<u8>, String> {
    let v: Vec<serde_json::Map<String, Value>> = serde_json::from_slice(json.strip_prefix(b"\xef\xbb\xbf").unwrap_or(json)).map_err(|_| "看不懂回來的內容".to_string())?;
    let kept: Vec<Value> = v.into_iter().map(Row).filter(|r| traded(r).is_some()).map(|r| Value::Object(r.0)).collect();
    serde_json::to_vec(&kept).map_err(|e| e.to_string())
}

/// 第幾季（從西元 0 年數）
pub fn quarter(d: NaiveDate) -> i32 {
    d.year() * 4 + d.month0() as i32 / 3
}

/// 每一季、每個代碼前兩碼是哪一檔股票。`large`：拿來認出標的是 ETF 的（價錢可能碰巧和某檔股票差不多）；
/// `close`：股票 → 日期 → 收盤價；`before`：之前認得的（代碼 → 股票）
pub fn owners(futures: &[Future], large: &[Large], close: &HashMap<String, HashMap<NaiveDate, f64>>, before: &HashMap<String, String>) -> HashMap<(String, i32), String> {
    let etf: HashSet<(&str, i32)> = large.iter().filter(|l| l.etf).map(|l| (l.code.as_str(), quarter(l.date))).collect();
    // 代碼 → 季 → 日期 → 最近月份的結算價（標準契約優先，調整過的契約價錢會不一樣）
    let mut near: BTreeMap<&str, BTreeMap<i32, BTreeMap<NaiveDate, (u32, f64)>>> = BTreeMap::new();
    for f in futures.iter().filter(|f| f.code.ends_with('F') && !etf.contains(&(&f.code[..2], quarter(f.date)))) {
        let Some(s) = f.settle else { continue };
        let e = near.entry(&f.code[..2]).or_default().entry(quarter(f.date)).or_default().entry(f.date).or_insert((f.month, s));
        if f.month < e.0 {
            *e = (f.month, s);
        }
    }
    let gap = |days: &BTreeMap<NaiveDate, (u32, f64)>, c: &HashMap<NaiveDate, f64>| -> Option<f64> {
        let mut v: Vec<f64> = days.iter().filter_map(|(d, (_, s))| Some((s / c.get(d)?).ln().abs())).collect();
        (v.len() >= DAYS.min(days.len())).then_some(())?;
        v.sort_by(f64::total_cmp);
        v.get(v.len() / 2).copied()
    };
    let mut out = HashMap::new();
    for (code, quarters) in &near {
        let mut last: Option<&String> = before.get(*code);
        for (q, days) in quarters {
            let mut best: Vec<(f64, &String)> = close.iter().filter_map(|(id, c)| Some((gap(days, c)?, id))).collect();
            best.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
            let clear = best.first().filter(|b| b.0 <= NEAR && best.get(1).is_none_or(|n| n.0 >= b.0 + APART)).map(|b| b.1);
            // 認不清楚時，上一季的還對得上就沿用
            let kept = last.filter(|id| best.iter().any(|b| b.1 == *id && b.0 <= KEEP));
            last = clear.or(kept);
            if let Some(id) = last {
                out.insert(((*code).to_string(), *q), id.clone());
            }
        }
    }
    out
}

/// 一檔股票一天的個股期貨（全部月份、標準和小型合計，單位是股）
#[derive(Debug, Clone, PartialEq, Default)]
pub struct FuturesDay {
    pub open_interest: f64,
    pub volume: f64,
    /// 最近月份的結算價
    pub near: Option<f64>,
    /// 大額交易人（全部）：前五大買、前五大賣、前十大買、前十大賣
    pub all: Option<[f64; 4]>,
    /// 其中的特定法人
    pub institution: Option<[f64; 4]>,
}

/// 照代碼歸到股票，一檔一天一列
pub fn by_stock(futures: &[Future], large: &[Large], owners: &HashMap<(String, i32), String>) -> BTreeMap<(String, NaiveDate), FuturesDay> {
    let minis: HashSet<&str> = large.iter().filter(|l| l.mini).map(|l| l.code.as_str()).collect();
    let lot = |mini: bool| if mini { MINI_LOT } else { LOT };
    let mut out: BTreeMap<(String, NaiveDate), FuturesDay> = BTreeMap::new();
    let mut near: HashMap<(String, NaiveDate), u32> = HashMap::new();
    for f in futures {
        let Some(id) = owners.get(&(f.code[..2].to_string(), quarter(f.date))) else { continue };
        let key = (id.clone(), f.date);
        let e = out.entry(key.clone()).or_default();
        let mini = minis.contains(&f.code[..2]);
        e.open_interest += f.open_interest * lot(mini);
        e.volume += f.volume * lot(mini);
        // 最近月份的結算價：標準契約的（調整過的、小型的不看）
        if let Some(s) = f.settle.filter(|_| f.code.ends_with('F') && !mini && near.get(&key).is_none_or(|m| f.month < *m)) {
            e.near = Some(s);
            near.insert(key, f.month);
        }
    }
    for l in large {
        let Some(id) = owners.get(&(l.code.clone(), quarter(l.date))) else { continue };
        let Some(e) = out.get_mut(&(id.clone(), l.date)) else { continue };
        let side = if l.institution { &mut e.institution } else { &mut e.all };
        let v = side.get_or_insert([0.0; 4]);
        v.iter_mut().zip(l.held).for_each(|(a, b)| *a += b * lot(l.mini));
    }
    out
}

// ---------------------------------------------------------------- 注意股、處置股、庫藏股

/// 董事會決議以後兩天內要公告：保守一點，兩天後才算知道
const BUYBACK_DELAY: Days = Days::new(2);

/// 民國日期：`99/03/30`、`115.12.23`
fn roc(s: &str) -> Option<NaiveDate> {
    let s = s.trim();
    let (y, m, d) = if matches!(s.len(), 6 | 7) && s.bytes().all(|b| b.is_ascii_digit()) {
        let n: u32 = s.parse().ok()?;
        (n / 10_000, n / 100 % 100, n % 100)
    } else {
        let mut p = s.split(['/', '.']).map(str::parse::<u32>);
        (p.next()?.ok()?, p.next()?.ok()?, p.next()?.ok()?)
    };
    NaiveDate::from_ymd_opt(i32::try_from(y).ok()? + 1911, m, d)
}

/// `115/11/25～115/12/01`、`1151224~1151231`
fn period(s: &str) -> Option<(NaiveDate, NaiveDate)> {
    let mut p = s.split(|c: char| !(c.is_ascii_digit() || c == '/')).filter(|x| !x.is_empty()).map(roc);
    Some((p.next()??, p.next()??))
}

/// 一般股票的代號：4 碼數字（權證、可轉債、特別股都不要）
pub fn stock_id(s: &str) -> Option<&str> {
    let s = s.trim();
    (s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()) && !s.starts_with('0')).then_some(s)
}

/// 公告的表：證交所放在最外層，櫃買中心放在 `tables` 裡的第一張。欄位照名稱找；回傳每一列要的幾格
fn table(v: &Value, columns: &[&[&str]]) -> Result<Vec<Vec<String>>, String> {
    let t = if v.get("fields").is_some() { v } else { v.get("tables").and_then(|t| t.get(0)).ok_or("沒有表格")? };
    let fields: Vec<&str> = t.get("fields").and_then(Value::as_array).ok_or("沒有欄位名稱")?.iter().filter_map(Value::as_str).collect();
    let at: Vec<usize> = columns.iter().map(|names| fields.iter().position(|f| names.contains(f)).ok_or_else(|| format!("沒有「{}」", names[0]))).collect::<Result<_, _>>()?;
    let cell = |r: &Value, i: usize| match r.get(i) {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(x) => x.to_string(),
    };
    Ok(t.get("data").and_then(Value::as_array).map(|rows| rows.iter().map(|r| at.iter().map(|&i| cell(r, i)).collect()).collect()).unwrap_or_default())
}

/// 授權給政府資料開放平臺的 CSV：同樣的表，欄位照名稱找
fn table_csv(text: &str, columns: &[&[&str]]) -> Result<Vec<Vec<String>>, String> {
    let mut rows = fincial_core::csv::rows(text).into_iter();
    let head = rows.next().ok_or("網站回了空的內容")?;
    let at: Vec<usize> = columns.iter().map(|names| head.iter().position(|f| names.contains(&f.trim())).ok_or_else(|| format!("沒有「{}」", names[0]))).collect::<Result<_, _>>()?;
    Ok(rows.map(|r| at.iter().map(|&i| r.get(i).cloned().unwrap_or_default()).collect()).collect())
}

/// 一檔一天的注意股公告
#[derive(Debug, Clone, PartialEq)]
pub struct Notice {
    pub stock_id: String,
    pub date: NaiveDate,
    /// 幾則；有沒有因為漲太多、跌太多
    pub count: u32,
    pub up: bool,
    pub down: bool,
}

const NOTICE: &[&[&str]] = &[&["證券代號"], &["日期", "公告日期"], &["注意交易資訊"]];

/// 歷史檔（JSON）
pub fn attention(v: &Value) -> Result<Vec<Notice>, String> {
    Ok(notices(&table(v, NOTICE)?))
}

/// 每晚抓的（CSV）。當天沒有公布任何一檔時只有一列空的，結果是空的
pub fn attention_csv(text: &str) -> Result<Vec<Notice>, String> {
    Ok(notices(&table_csv(text, NOTICE)?))
}

fn notices(rows: &[Vec<String>]) -> Vec<Notice> {
    let mut by: BTreeMap<(String, NaiveDate), Notice> = BTreeMap::new();
    for r in rows {
        let (Some(id), Some(date)) = (stock_id(&r[0]), roc(&r[1])) else { continue };
        let e = by.entry((id.to_string(), date)).or_insert_with(|| Notice { stock_id: id.to_string(), date, count: 0, up: false, down: false });
        e.count += 1;
        e.up |= r[2].contains("漲幅");
        e.down |= r[2].contains("跌幅");
    }
    by.into_values().collect()
}

/// 處置股、庫藏股：公布那天（庫藏股是可以知道的那天）、從哪天到哪天；庫藏股另外有預定買回幾股
#[derive(Debug, Clone, PartialEq)]
pub struct Spell {
    pub stock_id: String,
    pub known: NaiveDate,
    pub from: NaiveDate,
    pub to: NaiveDate,
    pub shares: f64,
}

/// 同一檔同一天公布好幾則的合成一則
fn merge(v: impl Iterator<Item = Spell>) -> Vec<Spell> {
    let mut by: BTreeMap<(String, NaiveDate), Spell> = BTreeMap::new();
    for x in v {
        match by.get_mut(&(x.stock_id.clone(), x.known)) {
            Some(e) => *e = Spell { from: e.from.min(x.from), to: e.to.max(x.to), shares: e.shares + x.shares, ..x },
            None => {
                by.insert((x.stock_id.clone(), x.known), x);
            }
        }
    }
    by.into_values().collect()
}

const PUNISH: &[&[&str]] = &[&["證券代號"], &["公布日期"], &["處置起迄時間", "處置起訖時間"]];

/// 歷史檔（JSON）
pub fn disposition(v: &Value) -> Result<Vec<Spell>, String> {
    Ok(punished(&table(v, PUNISH)?))
}

/// 每晚抓的（CSV）
pub fn disposition_csv(text: &str) -> Result<Vec<Spell>, String> {
    Ok(punished(&table_csv(text, PUNISH)?))
}

fn punished(rows: &[Vec<String>]) -> Vec<Spell> {
    merge(rows.iter().filter_map(|r| {
        let (from, to) = period(&r[2])?;
        Some(Spell { stock_id: stock_id(&r[0])?.to_string(), known: roc(&r[1])?, from, to, shares: 0.0 })
    }))
}

/// 庫藏股（公開資訊觀測站的彙總表）：只收決議時就知道的（預定買回幾股、預定期間）；買了多少、有沒有買完是後來才知道的，不收
pub fn buyback(html: &str) -> Vec<Spell> {
    merge(html.split("<tr").skip(1).filter_map(|row| {
        let c: Vec<String> = row.split("<td").skip(1).map(inner).collect();
        (c.len() >= 12).then_some(())?;
        Some(Spell { stock_id: stock_id(&c[1])?.to_string(), known: roc(&c[3])? + BUYBACK_DELAY, from: roc(&c[9])?, to: roc(&c[10])?, shares: number(c[6].as_bytes())? })
    }))
}

/// `<td` 後面那一段裡的文字（去掉標籤、空白）
fn inner(cell: &str) -> String {
    let body = cell.split_once('>').map_or("", |x| x.1).split("</td").next().unwrap_or("");
    let (mut out, mut tag) = (String::new(), false);
    for ch in body.chars() {
        match ch {
            '<' => tag = true,
            '>' => tag = false,
            c if !tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&nbsp;", " ").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    /// 期交所兩個年代的格式：沒有交易時段的、有盤後和價差單的
    #[test]
    fn warrant_trades_read_the_same_in_lots_or_units() {
        let row = |code: &str, money: &str, n: &str, key: &str| format!(r#"{{"出表日期":"1151229","交易日期":"1151228","權證代號":"{code}","權證名稱":"甲元大61購01","成交金額":"{money}","{key}":"{n}"}}"#);
        let units = format!("[{},{},{}]", row("030285", "1257260.00", "1116000", "成交數量"), row("030286", "0.00", "0", "成交數量"), row("030287", "4310", "1000", "成交數量"));
        let lots = format!("[{},{},{}]", row("030285", "1,257,260", "1,116", "成交張數"), row("030286", "0", "0", "成交張數"), row("030287", "4310", "1", "成交張數"));
        let (a, b) = (warrants_day(units.as_bytes()), warrants_day(lots.as_bytes()));
        assert_eq!(a.iter().map(|x| (x.code.as_str(), x.lots)).collect::<Vec<_>>(), [("030285", 1116.0), ("030287", 1.0)]);
        assert!((a[0].price - 1.12658).abs() < 1e-4 && a[0].date == NaiveDate::from_ymd_opt(2026, 12, 28).unwrap());
        for (x, y) in a.iter().zip(&b) {
            assert!(x.code == y.code && (x.lots - y.lots).abs() < 1e-9 && (x.price - y.price).abs() < 1e-9, "{x:?} {y:?}");
        }
        // 存檔前只留有成交的，讀回來一樣；休市的第二天整張是空的
        let kept = traded_only(units.as_bytes()).unwrap();
        assert!(!String::from_utf8_lossy(&kept).contains("030286") && warrants_day(&kept) == a);
        assert_eq!((traded_only(b"[\n]").unwrap(), warrants_day(b"[]").len()), (b"[]".to_vec(), 0));
        assert!(traded_only(b"<html>").is_err());
    }

    #[test]
    fn futures_file() {
        let mut csv = b"\xa5\xe6\xa9\xf6\xa4\xe9\xb4\xc1,x\r\n2016/1/4,CDF,201601,142.5,143,139,139.5,-3.5,-2.45%,2505,139.5,3025,139.5,140,145,136.5\r\n".to_vec();
        csv.extend(b"2018/01/02,CDF,201803  ,1,1,1,1,0,0%,19,112.19,408,1,1,1,1,,\xa4\x40\xaf\xeb,,\r\n");
        csv.extend(b"2018/01/02,CDF,201803  ,1,1,1,1,0,0%,7,-,-,1,1,1,1,,\xbd\x4c\xab\xe1,,\r\n");
        csv.extend(b"2018/01/02,CDF,201803/201806,-,-,-,-,-,-,0,-,-,1,1,1,1,,\xbd\x4c\xab\xe1,,\r\n2018/01/02,TX,201803,1,1,1,1,0,0%,19,1,408,1,1,1,1\r\n");
        let v = futures(&csv);
        assert_eq!(v.len(), 2, "{v:?}");
        assert_eq!(v[0], Future { date: d("2016-01-04"), code: "CDF".into(), month: 201_601, close: Some(139.5), settle: Some(139.5), volume: 2505.0, open_interest: 3025.0 });
        assert_eq!((v[1].month, v[1].open_interest), (201_803, 408.0));
    }

    #[test]
    fn large_trader_file() {
        let mut csv = b"2016/01/04,CD     ,\xa5\x78\xbf\x6e\xb9\x71,201601  ,0,2540,1633,2710,2274,3025\n2016/01/04,CD,\xa5\x78\xbf\x6e\xb9\x71,999999,1,3326,742,3326,1829,8771\n".to_vec();
        csv.extend(b"2026/12/23,QF     ,\xa4\x70\xab\xac\xa5\x78\xbf\x6e\xb9\x71,999999  ,0,1,2,3,4,5\n2026/12/23,TX     ,x,999999  ,0,1,2,3,4,5\n2026/12/23,TJF,x,999999,0,1,2,3,4,5\n2026/12/23,NY,\xa4\xb8\xa4\x6aETF\xb4\xc1\xb3f,999999,0,1,2,3,4,5\n");
        let v = large_traders(&csv);
        assert_eq!(v.iter().map(|l| (l.code.as_str(), l.mini, l.institution)).collect::<Vec<_>>(), [("CD", false, true), ("QF", true, false), ("TX", false, false), ("NY", false, false)]);
        assert_eq!(v.iter().map(|l| l.etf).collect::<Vec<_>>(), [false, false, false, true]);
        assert_eq!((v[0].held, v[0].open_interest), ([3326.0, 742.0, 3326.0, 1829.0], 8771.0));
    }

    /// 公開介面的格式：留下的列、讀到的數字和歷史檔一樣
    #[test]
    fn the_open_interface_says_the_same_as_the_files() {
        let row = |code: &str, month: &str, oi: &str| serde_json::json!({"Date": "20180102", "Contract": code, "ContractMonth(Week)": month, "Last": "1", "Volume": "19", "SettlementPrice": "112.19", "OpenInterest": oi});
        let json = serde_json::to_vec(&[row("CDF", "201803", "408"), row("CDF", "201803", "-"), row("CDF", "201803/201806", "-"), row("TX", "201803", "408")]).unwrap();
        let v = futures_day(&json);
        assert_eq!(v, futures(b"2018/01/02,CDF,201803  ,1,1,1,1,0,0%,19,112.19,408,1,1,1,1,,\xa4\x40\xaf\xeb,,\r\n"));
        assert_eq!(v.len(), 1);
        let row = |code: &str, name: &str, month: &str, kind: &str| {
            serde_json::json!({"Date": "20261223", "Contract": code, "ContractName": name, "SettlementMonth": month, "TypeOfTraders": kind, "Top5Buy": "1", "Top5Sell": "2", "Top10Buy": "3", "Top10Sell": "4", "OIOfMarket": "5"})
        };
        let json = serde_json::to_vec(&[row("CD", "台積電期貨", "202701", "0"), row("CD", "台積電期貨", "999912", "1"), row("QF", "小型台積電期貨", "999912", "0"), row("TJF", "x", "999912", "0"), row("NY", "元大台灣50ETF期貨", "999912", "0")]).unwrap();
        let v = large_day(&json);
        assert_eq!(v.iter().map(|l| (l.code.as_str(), l.mini, l.etf, l.institution)).collect::<Vec<_>>(), [("CD", false, false, true), ("QF", true, false, false), ("NY", false, true, false)]);
        assert_eq!((v[1].date, v[1].held, v[1].open_interest), (d("2026-12-23"), [1.0, 2.0, 3.0, 4.0], 5.0));
        // 黃金期貨（大額交易人表裡是三碼）不是股票期貨
        let one = |code: &str| Future { date: d("2026-12-23"), code: code.into(), month: 202_701, close: None, settle: Some(1.0), volume: 0.0, open_interest: 0.0 };
        let mut all = vec![one("GDF"), one("CDF")];
        stocks_only(&mut all, &v);
        assert_eq!(all.iter().map(|f| f.code.as_str()).collect::<Vec<_>>(), ["CDF"]);
        assert!(futures_day(b"<html>").is_empty() && large_day(b"{}").is_empty(), "看不懂的當作沒有");
    }

    /// 代碼照價錢認股票；下市以後給別檔用，也認得出來；兩檔價錢差不多就不認
    #[test]
    fn a_code_belongs_to_the_stock_with_its_price() {
        let days: Vec<NaiveDate> = d("2026-01-05").iter_days().take(120).collect();
        let price = |base: f64, f: f64| -> HashMap<NaiveDate, f64> { days.iter().enumerate().map(|(i, d)| (*d, base * (1.0 + f * i as f64))).collect() };
        let close: HashMap<String, HashMap<NaiveDate, f64>> =
            [("1111", price(100.0, 0.001)), ("2222", price(50.0, 0.002)), ("3333", price(50.1, 0.002))].into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let f = |code: &str, id: &str, i: usize, month: u32| Future { date: days[i], code: code.into(), month, close: None, settle: Some(close[id][&days[i]] * 1.002), volume: 10.0, open_interest: 5.0 };
        let mut v: Vec<Future> = (0..60).flat_map(|i| [f("AAF", "1111", i, 202_601), f("AAF", "1111", i, 202_602), f("BBF", "2222", i, 202_601)]).collect();
        let who = owners(&v, &[], &close, &HashMap::new());
        assert_eq!(who.get(&("AA".into(), quarter(days[0]))).map(String::as_str), Some("1111"));
        assert_eq!(who.get(&("BB".into(), quarter(days[0]))), None, "兩檔價錢差不多");
        let again = owners(&v, &[], &close, &[("BB".to_string(), "2222".to_string())].into());
        assert_eq!(again.get(&("BB".into(), quarter(days[0]))).map(String::as_str), Some("2222"), "之前認得、現在還對得上");
        let fund = Large { date: days[0], code: "AA".into(), mini: false, etf: true, institution: false, held: [0.0; 4], open_interest: 0.0 };
        assert!(owners(&v, &[fund], &close, &HashMap::new()).is_empty(), "標的是 ETF 的不認成股票");
        v.push(Future { code: "AA1".into(), ..f("AAF", "1111", 0, 202_601) });
        let l = |code: &str, mini, inst| Large { date: days[0], code: code.into(), mini, etf: false, institution: inst, held: [4.0, 3.0, 5.0, 4.0], open_interest: 9.0 };
        let mut who = who;
        who.insert(("QQ".into(), quarter(days[0])), "1111".into());
        v.push(Future { code: "QQF".into(), settle: Some(1.0), month: 202_512, ..f("AAF", "1111", 0, 202_601) });
        let s = by_stock(&v, &[l("AA", false, false), l("AA", false, true), l("QQ", true, false), l("BB", false, false)], &who);
        let e = &s[&("1111".to_string(), days[0])];
        assert_eq!((e.open_interest, e.volume), (15.0 * LOT + 500.0, 30.0 * LOT + 1000.0), "兩個月份、調整過的契約、小型");
        assert!((e.near.unwrap() - 100.2).abs() < 1e-9, "最近月份不看小型的");
        assert_eq!((e.all, e.institution), (Some([8400.0, 6300.0, 10500.0, 8400.0]), Some([8000.0, 6000.0, 10000.0, 8000.0])));
        assert!(!s.keys().any(|k| k.0 != "1111"), "沒認出來的不算");
    }

    #[test]
    fn notices_dispositions_and_buybacks() {
        let twse: Value = serde_json::json!({"stat": "OK", "fields": ["編號", "證券代號", "證券名稱", "累計次數", "注意交易資訊", "日期", "收盤價", "本益比"], "data": [
            ["1", "2330", "甲", "2", "最近六個營業日累積收盤價漲幅達25.75%", "99.03.26", "12.35", "-"], ["1", "030493", "乙購03", "3", "跌幅", "99.03.26", "1", "-"], ["2", "2330", "甲", "2", "週轉率過高", "99.03.26", "1", "-"]]});
        let v = attention(&twse).unwrap();
        assert_eq!(v, [Notice { stock_id: "2330".into(), date: d("2010-03-26"), count: 2, up: true, down: false }]);
        let tpex: Value = serde_json::json!({"tables": [{"fields": ["編號", "公布日期", "證券代號", "證券名稱", "累計", "處置起訖時間", "處置原因"], "data": [[1, "115/12/23", "3259", "丙", 2, "115/12/24~115/12/31", "x"], ["1", "99/06/30", "", "", "", "", "本日無處置資料"]]}]});
        let v = disposition(&tpex).unwrap();
        assert_eq!(v, [Spell { stock_id: "3259".into(), known: d("2026-12-23"), from: d("2026-12-24"), to: d("2026-12-31"), shares: 0.0 }]);
        assert_eq!(period("115/11/25～115/12/01"), Some((d("2026-11-25"), d("2026-12-01"))));
        assert!(attention(&serde_json::json!({"tables": [{"fields": ["編號"], "data": []}]})).is_err(), "欄位變了要說");
        let html = "<table><tr><th>序號</th></tr><tr class='odd'><td>1</td><td>1432</td><td>丁</td><td>115/07/03</td><td>1</td><td align=right>296,364,564</td><td>&nbsp;2,000,000</td><td>10.64</td><td>24.85</td><td>115/07/06</td><td>115/09/02</td><td>Y</td></tr></table>";
        let v = buyback(html);
        assert_eq!(v, [Spell { stock_id: "1432".into(), known: d("2026-07-05"), from: d("2026-07-06"), to: d("2026-09-02"), shares: 2_000_000.0 }]);
    }

    /// 授權給政府資料開放平臺的檔（2026-12-24、12-26 的格式）
    #[test]
    fn open_data_notices_and_dispositions() {
        let otc = "\u{feff}公告日期,證券代號,證券名稱,注意交易資訊,收盤價,本益比\r\n\"1151224\",\"3259\",\"甲\",\"最近六個營業日(含當日)累積之最後成交價漲幅達59.32%(第一款)\",\"12.15\",\"N/A\"\r\n\"1151224\",\"70123U\",\"權證\",\"跌幅\",\"1\",\"\"\r\n";
        assert_eq!(attention_csv(otc).unwrap(), [Notice { stock_id: "3259".into(), date: d("2026-12-24"), count: 1, up: true, down: false }]);
        let none = "\u{feff}編號,證券代號,證券名稱,累計次數,注意交易資訊,日期,收盤價,本益比\r\n\"0\",\"\",\"\",\"0\",\"\",\"\",\"0\",\"0\"\r\n";
        assert_eq!(attention_csv(none).unwrap(), [], "當天沒有公布");
        let twse = "編號,公布日期,證券代號,證券名稱,累計,處置條件,處置起迄時間,處置措施,處置內容,備註\r\n\"2\",\"1151218\",\"6614\",\"乙\",\"1\",\"連續三次\",\"115/12/21～115/12/30\",\"第一次處置\",\"第一行\n第二行\",\"\"\r\n";
        let tpex = "公布日期,證券代號,證券名稱,處置起訖時間,處置原因,處置內容\r\n\"1151223\",\"3259\",\"甲\",\"1151224~1151231\",\"連續3個營業日\",\"說明\"\r\n";
        let spell = |id: &str, known: &str, from: &str, to: &str| Spell { stock_id: id.into(), known: d(known), from: d(from), to: d(to), shares: 0.0 };
        assert_eq!(disposition_csv(twse).unwrap(), [spell("6614", "2026-12-18", "2026-12-21", "2026-12-30")]);
        assert_eq!(disposition_csv(tpex).unwrap(), [spell("3259", "2026-12-23", "2026-12-24", "2026-12-31")]);
        assert!(attention_csv("<html>維護中</html>").is_err() && disposition_csv("").is_err());
    }
}

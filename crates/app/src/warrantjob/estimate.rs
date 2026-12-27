//! 上市權證的估計價（使用者 2026-12-26「改用估計價」；2026-12-28 起每晚用）。
//!
//! 上市權證的買價、賣價沒有授權給程式用的免費來源，所以照登記好、考過的辦法估（docs/preregistration/warrant_estimate.md）：
//! 1. 每檔權證每天看一次「價格裡的漲跌幅度」（隱含波動率）：存下來的真實買賣價（2026-12-01 到 12-24），之後是公開介面每天早上
//!    公布的前一天成交均價，對那天股票的成交均價；
//! 2. 用最近幾次的（[`level`]），照今天的收盤價算回中間價，加上平常的價差，就是估計的買價、賣價（[`Book::price`]）；
//! 3. 平常有沒有好好掛價（[`Book::steady`]）只能看 12 月真的看到的報價：自己的，和同一家券商的。
//!
//! 每天早上公布成交均價以後，回頭和前一晚的估計比（[`check`]），頁面寫差多少。

use std::collections::{BTreeMap, HashMap};

use anyhow::{Context, Result};
use chrono::{Days, NaiveDate};
use rusqlite::{Connection, OptionalExtension, params};
use serde::{Deserialize, Serialize};

use super::bs::{R, bs, delta, implied};
use super::paper::est_column;
use super::{MAX_SPREAD, MIN_VOLUME, Warrant};
use crate::extra::parse::WarrantDay;
use crate::stockturn::json::{J, jo};

/// 最後一天有真實報價的日子；之後上市權證都是估的
pub const LAST_REAL: &str = "2026-12-24";
/// 往前看幾個交易日；紙上交易買著的多看一倍（一直沒有人買賣也要有個價錢）
const WINDOW: usize = 20;
/// 平常的價差（12 月的中位數 1.1%）
const GAP: f64 = 0.01;
/// 估計的賣價至少多少（再低，差一個跳動單位就超過 5%）
pub const MIN_PRICE: f64 = 0.2;
/// 平常有好好掛價（價差 5% 以內）的日子至少這麼多
pub const MIN_STEADY: f64 = 0.6;
/// 券商的習慣當成幾天、自己至少要看過幾天才算
const HOUSE_DAYS: f64 = 2.0;
const OWN_DAYS: usize = 3;
/// 算券商的習慣時，太便宜的不算（差一個跳動單位就很多，看不出習慣）
const HOUSE_PRICE: f64 = 0.3;
/// 一天的成交表和前後差太多就不用（單位或欄位變了）：漲跌幅度的中位數最多差這麼多，至少要有幾檔可以比
const OFF: f64 = 0.05;
const COMPARE: usize = 30;

/// 一次看到的漲跌幅度，和它大概有多不準（真實報價是 0；成交均價的，那天股票震得愈大愈不準）
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub iv: f64,
    pub se: f64,
}

/// 股票那天的收盤、最高、最低、成交均價
#[derive(Clone, Copy, Debug)]
struct Bar {
    close: f64,
    high: f64,
    low: f64,
    mean: f64,
}

/// 跳動單位
pub fn tick(p: f64) -> f64 {
    match p {
        p if p < 5.0 => 0.01,
        p if p < 10.0 => 0.05,
        p if p < 50.0 => 0.1,
        p if p < 100.0 => 0.5,
        p if p < 500.0 => 1.0,
        _ => 5.0,
    }
}

/// 中間價 → 估計的買價、賣價：上下各半個平常的價差（最少半個跳動單位），照跳動單位四捨五入，至少差一個跳動單位
pub fn quote(mid: f64) -> (f64, f64) {
    let t = tick(mid);
    let half = (mid * GAP / 2.0).max(t / 2.0);
    let bid = ((mid - half) / t + 0.5 + 1e-9).floor() * t;
    let ask = ((mid + half) / t - 0.5 - 1e-9).ceil() * t;
    let round = |x: f64| (x * 1e4).round() / 1e4;
    (round(bid).max(0.0), round(ask.max(bid + t)))
}

/// 用最近幾次看到的：照 docs/preregistration/warrant_estimate.md 事先寫好的規則，在開發組挑出來的
const LAST: usize = 5;

/// 最近幾次看到的（由舊到新；`k`：第幾個交易日）→ 今天用的漲跌幅度：取中位數，一天成交得怪怪的不會拉走
fn level(seen: &[(usize, Seen)]) -> Option<f64> {
    let last = &seen[seen.len().saturating_sub(LAST)..];
    let mut v: Vec<f64> = last.iter().map(|x| x.1.iv).collect();
    v.sort_by(f64::total_cmp);
    let n = v.len();
    (n > 0).then(|| (v[(n - 1) / 2] + v[n / 2]) / 2.0)
}

/// 發行權證的券商，和 2026 年 12 月（到 [`LAST_REAL`]）收盤的報價裡價差 5% 以內的比例（買價或賣價 0.3 元以上的 103,214 筆；沒有看過的是 0）。
/// 之後看不到上市權證的報價，從資料庫算的話，12 月那批權證一到期（大多在 2027 年 4 到 7 月）就算不出來了，所以固定用這張表
#[rustfmt::skip]
const HOUSES: [(&str, f64); 24] = [
    ("元大", 0.594), ("凱基", 0.634), ("群益", 0.194), ("富邦", 0.692), ("統一", 0.637), ("國泰", 0.576), ("永豐", 0.657), ("中信", 0.686),
    ("元富", 0.397), ("台新", 0.709), ("兆豐", 0.573), ("國票", 0.790), ("華南", 0.0), ("第一", 0.0), ("玉山", 0.0), ("康和", 0.0),
    ("日盛", 0.0), ("新光", 0.0), ("合庫", 0.0), ("麥證", 0.0), ("亞東", 0.0), ("永昌", 0.0), ("福邦", 0.0), ("宏遠", 0.0),
];

/// 發行的券商（名稱裡股票名稱後面的兩個字）；認不出來的用名稱最後面的位置
fn house(name: &str) -> String {
    let c: Vec<char> = name.chars().collect();
    let rest: String = c.iter().skip(2).collect();
    // 股票名稱自己也可能有這兩個字（例如「統一」）：用最早出現的那一個，前兩個字不算
    HOUSES.iter().filter_map(|h| rest.find(h.0).map(|i| (i, h.0))).min().map_or_else(|| c[c.len().saturating_sub(7)..c.len().saturating_sub(4)].iter().collect(), |x| x.1.to_string())
}

/// 估價要用的資料：每檔上市權證最近看到的漲跌幅度、最近一個有資料的交易日成交幾張、平常有沒有好好掛價
#[derive(Default)]
pub struct Book {
    seen: HashMap<String, Vec<(usize, Seen)>>,
    /// 今天是第幾個交易日
    today: usize,
    /// 最近一天的成交：代號 →（幾張, 成交均價）
    traded: HashMap<String, (f64, Option<f64>)>,
    /// 那是哪一天
    pub traded_on: Option<NaiveDate>,
    /// 那天的成交是不是全部上市權證都有（官方的成交表是，自己記的報價不是）
    whole: bool,
    own: HashMap<String, (usize, f64)>,
    house: HashMap<String, f64>,
}

fn date(s: &str) -> Result<NaiveDate> {
    s.parse().with_context(|| format!("看不懂的日期：{s}"))
}

fn years(last_day: NaiveDate, on: NaiveDate) -> f64 {
    (last_day - on).num_days() as f64 / 365.0
}

/// 成交均價 → 看到的漲跌幅度
fn from_trade(price: f64, b: &Bar, k: f64, ratio: f64, t: f64, call: bool) -> Option<Seen> {
    let iv = implied(price / ratio, b.mean, k, t, call);
    if iv.is_nan() {
        return None;
    }
    // 不知道是盤中什麼時候成交的：股票可能差到當天高低差的四分之一，換成漲跌幅度的誤差
    let d1 = ((b.mean / k).ln() + (R + iv * iv / 2.0) * t) / (iv * t.sqrt());
    let vega = b.mean * t.sqrt() * (-d1 * d1 / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let se = delta(b.mean, k, t, iv, call).abs() * b.mean * ((b.high - b.low) / b.close) / 4.0 / vega;
    Some(Seen { iv, se: if se.is_finite() { se } else { 1.0 } })
}

impl Book {
    /// `on`：資料日期。只用這天以前的報價和成交（這天的成交要隔天早上才公布）。`trades`：公開介面每天的成交，由早到晚。
    /// `rows`：現在還有的上市權證；履約價、行使比例用那天記下的（除權息會調整），沒有記到的用現在的
    pub fn load(db: &Connection, on: NaiveDate, rows: &[&Warrant], trades: &[WarrantDay], say: &mut dyn FnMut(&str)) -> Result<Self> {
        let mut days: Vec<NaiveDate> = {
            let mut st = db.prepare("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' AND date < ?1 ORDER BY date DESC LIMIT ?2")?;
            let v: Vec<String> = st.query_map(params![on.to_string(), (2 * WINDOW) as i64], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
            v.iter().map(|d| date(d)).collect::<Result<_>>()?
        };
        days.reverse();
        let mut book = Book { today: days.len(), ..Book::default() };
        let Some(&first) = days.first() else { return Ok(book) };
        let at: HashMap<NaiveDate, usize> = days.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        let of: HashMap<&str, &Warrant> = rows.iter().map(|w| (w.code.as_str(), *w)).collect();

        // 記下來的報價（真的）和那天的條件
        let mut terms: HashMap<(usize, &str), (f64, f64)> = HashMap::new();
        let mut last_real: HashMap<String, (usize, f64)> = HashMap::new();
        {
            let sql = format!("SELECT date, code, strike, ratio, bid, ask, iv_bid, iv_ask, volume, {} FROM warrant_quotes WHERE date >= ?1 AND date < ?2 ORDER BY date", est_column(db)?);
            let mut st = db.prepare(&sql)?;
            let mut q = st.query(params![first.to_string(), on.to_string()])?;
            while let Some(r) = q.next()? {
                let code = r.get_ref(1)?.as_str()?;
                let (Some(w), Some(&k)) = (of.get(code), at.get(&date(r.get_ref(0)?.as_str()?)?)) else { continue };
                terms.insert((k, w.code.as_str()), (r.get(2)?, r.get(3)?));
                if r.get::<_, i64>(9)? != 0 {
                    continue;
                }
                if let Some(v) = r.get::<_, Option<f64>>(8)? {
                    last_real.insert(w.code.clone(), (k, v));
                }
                let [bid, ask, iv_bid, iv_ask] = [4, 5, 6, 7].map(|i| r.get::<_, Option<f64>>(i).ok().flatten().filter(|x| *x > 0.0));
                if let (Some(b), Some(a), Some(x), Some(y)) = (bid, ask, iv_bid, iv_ask)
                    && a / b - 1.0 <= MAX_SPREAD
                {
                    book.seen.entry(w.code.clone()).or_default().push((k, Seen { iv: (x + y) / 2.0, se: 0.0 }));
                }
            }
        }
        if let Some(k) = last_real.values().map(|x| x.0).max() {
            book.traded = last_real.into_iter().filter(|x| x.1.0 == k).map(|(c, (_, v))| (c, (v, None))).collect();
            book.traded_on = Some(days[k]);
        }

        // 每天的成交均價
        let mut by_day: BTreeMap<usize, Vec<&WarrantDay>> = BTreeMap::new();
        for t in trades {
            if let Some(&k) = at.get(&t.date) {
                by_day.entry(k).or_default().push(t);
            }
        }
        let mut bars = Bars::new(db)?;
        for (k, list) in by_day {
            let d = days[k];
            let mut got: Vec<(&str, Seen)> = Vec::new();
            for t in &list {
                let Some(w) = of.get(t.code.as_str()) else { continue };
                let Some(b) = w.stock_id.as_deref().map(|s| bars.of(s, d)).transpose()?.flatten() else { continue };
                let (strike, ratio) = terms.get(&(k, w.code.as_str())).copied().unwrap_or((w.k, w.ratio));
                if let Some(s) = from_trade(t.price, &b, strike, ratio, years(w.last_day, d), w.call) {
                    got.push((w.code.as_str(), s));
                }
            }
            // 和之前看到的比：整張表都偏了，多半是單位或欄位變了
            let mut gap: Vec<f64> = got.iter().filter_map(|(c, s)| Some(s.iv - level(book.seen.get(*c)?)?)).collect();
            gap.sort_by(f64::total_cmp);
            if gap.len() >= COMPARE && gap[gap.len() / 2].abs() > OFF {
                say(&format!("  {d} 的上市權證成交和之前差太多（漲跌幅度中位數差 {:+.1} 個百分點），這一天的不用", gap[gap.len() / 2] * 100.0));
                continue;
            }
            for (c, s) in got {
                // 那天有真實買賣價（價差 5% 以內）的不用成交均價
                let v = book.seen.entry(c.to_string()).or_default();
                if let Err(i) = v.binary_search_by_key(&k, |x| x.0) {
                    v.insert(i, (k, s));
                }
            }
            if book.traded_on.is_none_or(|x| x <= d) {
                book.traded = list.iter().map(|t| (t.code.clone(), (t.lots, Some(t.price)))).collect();
                (book.traded_on, book.whole) = (Some(d), true);
            }
        }

        // 平常有沒有好好掛價：12 月真的看到的報價
        let mut st = db.prepare(&format!("SELECT code, bid, ask, volume FROM warrant_quotes WHERE date <= ?1 AND {} = 0", est_column(db)?))?;
        let mut q = st.query([LAST_REAL])?;
        let (mut own, mut houses): (HashMap<&str, (usize, usize)>, HashMap<String, (usize, usize)>) = Default::default();
        while let Some(r) = q.next()? {
            let Some(w) = of.get(r.get_ref(0)?.as_str()?) else { continue };
            let [bid, ask, volume] = [1, 2, 3].map(|i| r.get::<_, Option<f64>>(i).ok().flatten());
            if bid.is_none() && ask.is_none() && volume.is_none() {
                continue;
            }
            let good = matches!((bid, ask), (Some(b), Some(a)) if b > 0.0 && a / b - 1.0 <= MAX_SPREAD);
            let add = |x: &mut (usize, usize)| *x = (x.0 + 1, x.1 + usize::from(good));
            add(own.entry(w.code.as_str()).or_default());
            if bid.into_iter().chain(ask).any(|p| p >= HOUSE_PRICE) {
                add(houses.entry(house(&w.name)).or_default());
            }
        }
        let share = |(n, good): (usize, usize)| good as f64 / n as f64;
        book.own = own.into_iter().map(|(c, x)| (c.to_string(), (x.0, share(x)))).collect();
        book.house = if on > date(LAST_REAL)? { HOUSES.iter().map(|h| (h.0.to_string(), h.1)).collect() } else { houses.into_iter().map(|(h, x)| (h, share(x))).collect() };
        Ok(book)
    }

    /// 今天用的漲跌幅度；最近都沒有看到的是 None。`held`：紙上交易買著的，往前多看一倍
    fn level(&self, code: &str, held: bool) -> Option<f64> {
        let v = self.seen.get(code)?;
        let from = self.today.saturating_sub(if held { 2 * WINDOW } else { WINDOW });
        level(&v[v.partition_point(|x| x.0 < from)..])
    }

    /// 估計的買價、賣價（`w.s` 今天的收盤價、`w.t` 離最後交易日幾年要先填好）
    pub fn price(&self, w: &Warrant, held: bool) -> Option<(f64, f64)> {
        let mid = bs(w.s, w.k, w.t, self.level(&w.code, held)?, w.call) * w.ratio;
        mid.is_finite().then(|| quote(mid))
    }

    /// 最近一個有資料的交易日（[`Self::traded_on`]）成交幾張；那天沒有人買賣是 0，沒有資料是 None
    pub fn lots(&self, code: &str) -> Option<f64> {
        self.traded.get(code).map(|x| x.0).or(self.whole.then_some(0.0))
    }

    /// 那天的成交均價
    pub fn mean(&self, code: &str) -> Option<f64> {
        self.traded.get(code)?.1
    }

    /// 平常有好好掛價（價差 5% 以內）的日子佔多少：自己看過的，加上同一家券商的（算 2 天）；沒有看過這家券商的是 0
    pub fn steady(&self, w: &Warrant) -> f64 {
        let house = self.house.get(&house(&w.name)).copied().unwrap_or(0.0);
        match self.own.get(&w.code) {
            Some(&(n, share)) if n >= OWN_DAYS => (share * n as f64 + house * HOUSE_DAYS) / (n as f64 + HOUSE_DAYS),
            _ => house,
        }
    }
}

/// 某一檔股票某一天的行情（查過的記著）
struct Bars<'a> {
    st: rusqlite::Statement<'a>,
    got: HashMap<(String, NaiveDate), Option<Bar>>,
}

impl<'a> Bars<'a> {
    fn new(db: &'a Connection) -> Result<Self> {
        Ok(Self { st: db.prepare("SELECT close, high, low, turnover, volume FROM daily_bars WHERE stock_id = ?1 AND date = ?2")?, got: HashMap::new() })
    }

    fn of(&mut self, id: &str, d: NaiveDate) -> Result<Option<Bar>> {
        let key = (id.to_string(), d);
        if let Some(b) = self.got.get(&key) {
            return Ok(*b);
        }
        let row = self.st.query_row(params![id, d.to_string()], |r| Ok([0, 1, 2, 3, 4].map(|i| r.get::<_, Option<f64>>(i).ok().flatten().unwrap_or(0.0)))).optional()?;
        let b = row.filter(|x| x.iter().all(|v| *v > 0.0)).map(|[close, high, low, turnover, volume]| Bar { close, high, low, mean: turnover / volume });
        self.got.insert(key, b);
        Ok(b)
    }
}

/// 頁面要寫的：成交張數是哪一天的、估計的和後來的成交差多少
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Info {
    pub traded_on: Option<NaiveDate>,
    pub checked: Option<Checked>,
}

/// 考試組（隨機抽的 40 檔標的的全部上市權證，2026-12-08 到 12-24；docs/preregistration/warrant_estimate.md）：照條件挑出來的那一檔，
/// 估計的賣價和真的賣價差多少（一半在多少以內、九成在多少以內）；收盤時真的買得到（買賣價差 5% 以內、比估計的貴不到一成）的比例：
/// 只看那一檔、買不到就換下一順位。2026-12-26 考一次：1.04%、3.59%、84.6%、90.9%；差多少的往上進位到 0.1%，頁面才能寫「差不到」
pub const EXAM: [f64; 4] = [0.011, 0.036, 0.846, 0.909];

/// 頁面要寫的（`warrants_top.json` 的 `estimate`）
pub fn page(i: &Info) -> J {
    jo! {
        "traded_on" => i.traded_on.map(|d| d.to_string()),
        "exam" => jo! { "half" => EXAM[0], "most" => EXAM[1], "real" => EXAM[2], "next" => EXAM[3] },
        "checked" => i.checked.as_ref().map_or(J::Null, |c| {
            jo! { "from" => c.from.to_string(), "to" => c.to.to_string(), "n" => c.n, "mean" => c.mean, "half" => c.half, "most" => c.most }
        }),
    }
}

/// 估計的和後來公布的成交均價比：幾天、幾檔、差多少
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Checked {
    pub from: NaiveDate,
    pub to: NaiveDate,
    pub n: usize,
    /// 誤差（估計 ÷ 實際 − 1）的平均、一半在多少以內、九成在多少以內
    pub mean: f64,
    pub half: f64,
    pub most: f64,
}

/// 最近 20 個交易日的估計，和隔天公布的成交均價比：同一天、股票在它的成交均價時，估計的漲跌幅度算出來的權證價格差多少。
/// 只比成交 10 張以上、估計賣價 0.2 元以上的。還沒有可以比的是 None
pub fn check(db: &Connection, on: NaiveDate, trades: &[WarrantDay]) -> Result<Option<Checked>> {
    if est_column(db)? == "0" {
        return Ok(None);
    }
    let from = on - Days::new(28);
    let mut st = db.prepare("SELECT stock_id, type, strike, ratio, last_day, iv_bid, iv_ask, ask FROM warrant_quotes WHERE date = ?1 AND code = ?2 AND est = 1")?;
    let mut bars = Bars::new(db)?;
    let mut err: Vec<f64> = Vec::new();
    let mut span: Option<(NaiveDate, NaiveDate)> = None;
    for t in trades.iter().filter(|t| t.date >= from && t.date < on && t.lots >= MIN_VOLUME) {
        type Row = (String, String, f64, f64, String, Option<f64>, Option<f64>, Option<f64>);
        let row: Option<Row> = st
            .query_row(params![t.date.to_string(), t.code], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)))
            .optional()?;
        let Some((stock, kind, k, ratio, last, Some(x), Some(y), Some(ask))) = row else { continue };
        let Some(b) = bars.of(&stock, t.date)?.filter(|_| ask >= MIN_PRICE) else { continue };
        let e = bs(b.mean, k, years(date(&last)?, t.date), (x + y) / 2.0, kind == "認購") * ratio / t.price - 1.0;
        if e.is_finite() {
            err.push(e);
            span = Some(span.map_or((t.date, t.date), |s| (s.0.min(t.date), s.1.max(t.date))));
        }
    }
    let Some((from, to)) = span else { return Ok(None) };
    let mean = err.iter().sum::<f64>() / err.len() as f64;
    let mut size: Vec<f64> = err.iter().map(|e| e.abs()).collect();
    size.sort_by(f64::total_cmp);
    let at = |q: f64| size[((size.len() - 1) as f64 * q).round() as usize];
    Ok(Some(Checked { from, to, n: err.len(), mean, half: at(0.5), most: at(0.9) }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn quotes_follow_the_ticks() {
        assert_eq!(quote(1.18), (1.17, 1.19), "平常差 1%，至少差一個跳動單位");
        assert_eq!((quote(0.21), quote(0.213)), ((0.21, 0.22), (0.21, 0.22)));
        assert_eq!((quote(3.0), quote(7.32)), ((2.99, 3.01), (7.3, 7.35)));
        assert_eq!((quote(12.34), quote(55.2)), ((12.3, 12.4), (55.0, 55.5)));
        assert_eq!(quote(0.004), (0.0, 0.01), "幾乎沒有價值的：買價 0");
    }

    #[test]
    fn issuers_are_read_from_the_name() {
        assert_eq!(house("友達台新6A購01"), "台新");
        assert_eq!(house("台積電元大61購05"), "元大");
        assert_eq!(house("統一凱基62售01"), "凱基", "股票自己就叫統一");
        assert_eq!(house("T50正2台新64售02"), "台新");
    }

    /// 一個小市場：股票 1101 收盤 100、三檔權證；25 個交易日，前 5 天有真的報價，之後只有成交均價
    fn market() -> (Connection, Vec<NaiveDate>, Vec<Warrant>) {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume INTEGER, turnover INTEGER)").unwrap();
        super::super::paper::ensure_schema(&db).unwrap();
        // 2026-12-21（週一）起的 25 個平日
        let days: Vec<NaiveDate> = d("2026-12-21").iter_days().filter(|x| chrono::Datelike::weekday(x).number_from_monday() <= 5).take(25).collect();
        for x in &days {
            for id in ["TAIEX", "1101"] {
                db.execute("INSERT INTO daily_bars VALUES (?1, ?2, 100, 102, 98, 100, 1000, 100000)", params![id, x.to_string()]).unwrap();
            }
        }
        let w = |code: &str, name: &str, k: f64| Warrant {
            code: code.into(),
            name: name.into(),
            kind: "認購".into(),
            call: true,
            ex: "tse".into(),
            stock_id: Some("1101".into()),
            k,
            ratio: 0.1,
            last_day: d("2027-06-30"),
            ..Warrant::default()
        };
        (db, days, vec![w("030001", "台泥元大71購01", 100.0), w("030002", "台泥元大71購02", 110.0), w("030003", "台泥群益71購01", 105.0)])
    }

    fn worth(w: &Warrant, on: NaiveDate, iv: f64) -> f64 {
        bs(100.0, w.k, years(w.last_day, on), iv, true) * w.ratio
    }

    fn real(db: &Connection, w: &Warrant, on: NaiveDate, iv: f64, spread: f64) {
        let mid = worth(w, on, iv);
        let mut r = w.clone();
        (r.s, r.bid, r.ask, r.iv_bid, r.iv_ask, r.volume) = (100.0, mid * (1.0 - spread / 2.0), mid * (1.0 + spread / 2.0), iv - 0.01, iv + 0.01, 30.0);
        super::super::paper::save_quotes(db, &on.to_string(), &[&r]).unwrap();
    }

    fn sold(w: &Warrant, on: NaiveDate, iv: f64, lots: f64) -> WarrantDay {
        WarrantDay { date: on, code: w.code.clone(), name: w.name.clone(), lots, price: worth(w, on, iv) }
    }

    fn load(db: &Connection, on: NaiveDate, rows: &[Warrant], trades: &[WarrantDay]) -> (Book, Vec<String>) {
        let mut said = Vec::new();
        let book = Book::load(db, on, &rows.iter().collect::<Vec<_>>(), trades, &mut |s: &str| said.push(s.to_string())).unwrap();
        (book, said)
    }

    #[test]
    fn only_what_was_known_that_evening_counts() {
        let (db, days, rows) = market();
        for x in &days[..3] {
            real(&db, &rows[0], *x, 0.50, 0.01);
            real(&db, &rows[2], *x, 0.40, 0.20); // 群益的價差太多：不能拿來估
        }
        let today = days[4];
        // 今天的成交要明天早上才知道，偷看到也不能用
        let trades = [sold(&rows[0], days[3], 0.50, 12.0), sold(&rows[0], today, 3.0, 99.0)];
        let (book, said) = load(&db, today, &rows, &trades);
        assert!(said.is_empty(), "{said:?}");
        assert!((book.level("030001", false).unwrap() - 0.50).abs() < 1e-6);
        assert_eq!((book.level("030002", false), book.level("030003", false)), (None, None));
        assert_eq!((book.traded_on, book.lots("030001"), book.lots("030002")), (Some(days[3]), Some(12.0), Some(0.0)));
        // 照今天的收盤價算回來，買賣價包住中間價
        let mut w = rows[0].clone();
        (w.s, w.t) = (100.0, years(w.last_day, today));
        let mid = worth(&w, today, 0.50);
        let (bid, ask) = book.price(&w, false).unwrap();
        assert!(bid < mid && mid < ask && ask / bid < 1.03, "{bid} {mid} {ask}");
        // 中間哪一天沒有合格的真報價、有成交：那天的補進去，照日期排
        real(&db, &rows[2], days[3], 0.46, 0.01);
        let (book, _) = load(&db, today, &rows, &[sold(&rows[2], days[1], 0.44, 5.0), sold(&rows[2], days[3], 0.9, 5.0)]);
        let seen: Vec<(usize, i64)> = book.seen["030003"].iter().map(|x| (x.0, (x.1.iv * 100.0).round() as i64)).collect();
        assert_eq!(seen, [(1, 44), (3, 46)], "有真報價的那天不用成交均價");
        // 還沒有成交表的第一天：張數用記下來的報價，沒有記的不知道
        let (book, _) = load(&db, days[3], &rows, &[]);
        assert_eq!((book.traded_on, book.lots("030001"), book.lots("030002")), (Some(days[2]), Some(30.0), None));
    }

    #[test]
    fn a_table_that_is_off_everywhere_is_not_used() {
        let (db, days, _) = market();
        let base = market().2.remove(0);
        let rows: Vec<Warrant> = (0..40).map(|i| Warrant { code: format!("{:06}", 30_000 + i), ..base.clone() }).collect();
        for w in &rows {
            real(&db, w, days[0], 0.50, 0.01);
        }
        let good: Vec<WarrantDay> = rows.iter().map(|w| sold(w, days[1], 0.52, 10.0)).collect();
        let bad: Vec<WarrantDay> = rows.iter().map(|w| sold(w, days[2], 0.90, 10.0)).collect();
        let (book, said) = load(&db, days[3], &rows, &[good, bad].concat());
        assert_eq!((said.len(), book.traded_on), (1, Some(days[1])), "{said:?}");
        assert_eq!(book.seen["030000"].len(), 2);
    }

    #[test]
    fn old_sightings_only_help_warrants_already_bought() {
        let (db, days, rows) = market();
        let trades = [sold(&rows[0], days[1], 0.45, 10.0)];
        let (book, _) = load(&db, days[23], &rows, &trades);
        assert_eq!(book.level("030001", false), None);
        assert!(book.level("030001", true).is_some());
    }

    #[test]
    fn habits_come_from_the_december_quotes() {
        let (db, days, rows) = market();
        // 元大的一檔 4 天都掛得很好；群益的 4 天只有 1 天好。12-24 以後記下的不算
        for (i, x) in days[..4].iter().enumerate() {
            assert!(x.to_string().as_str() <= LAST_REAL);
            real(&db, &rows[0], *x, 0.5, 0.01);
            real(&db, &rows[2], *x, 0.5, if i == 0 { 0.01 } else { 0.2 });
        }
        real(&db, &rows[2], days[4], 0.5, 0.01);
        let (book, _) = load(&db, days[3], &rows, &[]);
        assert_eq!(book.steady(&rows[0]), 1.0);
        assert_eq!(book.steady(&rows[1]), 1.0, "沒看過的：同一家券商的");
        assert_eq!(book.steady(&rows[2]), 0.25);
        let new = |name: &str| Warrant { name: name.into(), code: "030009".into(), ..rows[0].clone() };
        assert_eq!(book.steady(&new("台泥凱基71購01")), 0.0, "沒看過的券商");
        // 12-24 以後：自己的照舊，券商的用固定的那張表（12 月那批權證到期以後也算得出來）
        let (book, _) = load(&db, days[5], &rows, &[]);
        assert!((book.steady(&rows[0]) - (4.0 + 2.0 * 0.594) / 6.0).abs() < 1e-12);
        assert!((book.steady(&rows[2]) - (1.0 + 2.0 * 0.194) / 6.0).abs() < 1e-12);
        assert_eq!([book.steady(&new("台泥元大72購01")), book.steady(&new("台泥國票72購01")), book.steady(&new("台泥宏遠72購01"))], [0.594, 0.790, 0.0]);
    }

    #[test]
    fn estimates_are_checked_against_the_trades_published_later() {
        let (db, days, rows) = market();
        let on = days[6];
        let mut w = rows[0].clone();
        (w.s, w.bid, w.ask, w.iv_bid, w.iv_ask, w.est) = (100.0, 1.0, 1.02, 0.49, 0.51, true);
        super::super::paper::save_quotes(&db, &days[5].to_string(), &[&w]).unwrap();
        let t = sold(&rows[0], days[5], 0.50, 20.0);
        let same = check(&db, on, std::slice::from_ref(&t)).unwrap().unwrap();
        assert!(same.n == 1 && same.most < 1e-9 && same.to == days[5], "{same:?}");
        let dear = check(&db, on, &[WarrantDay { price: t.price / 1.1, ..t.clone() }]).unwrap().unwrap();
        assert!((dear.mean - 0.1).abs() < 1e-9 && dear.half == dear.most);
        // 只有幾張、真的報價、今天的都不比
        assert_eq!(check(&db, on, &[WarrantDay { lots: 9.0, ..t.clone() }]).unwrap(), None);
        assert_eq!(check(&db, days[5], &[t]).unwrap(), None);
        // 估計的不蓋掉真的，真的可以蓋掉估計的
        let ask = |x: &str| db.query_row("SELECT ask, est FROM warrant_quotes WHERE date = ?1 AND code = '030001'", [x], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, i64>(1)?))).unwrap();
        real(&db, &rows[0], days[5], 0.5, 0.01);
        assert_eq!(ask(&days[5].to_string()).1, 0);
        super::super::paper::save_quotes(&db, &days[5].to_string(), &[&w]).unwrap();
        assert_eq!(ask(&days[5].to_string()).1, 0);
    }
}

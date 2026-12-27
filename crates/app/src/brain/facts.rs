//! AI 對話答事實（使用者 2026-12-26「再優化」）：一檔股票現在多少錢、今天漲多少、本益比、營收、配息、外資買賣、是什麼公司；
//! 全部股票的排行（今天漲最多、成交最多、本益比最低、外資買最多）、幾元以下的、哪個產業的；大盤今天怎樣、美股昨天怎樣。
//! 以前問這些，會答成「一個月後上漲的機會」。
//!
//! 問到才讀 fincial.db（唯讀）。這裡說的都是已經發生的，日期一定寫出來；接下來的機會、照名單怎麼做另外放一段，不混在一起。
//! 問「會到幾元」「明天會漲嗎」的，照實說猜不準，只給一個月後的範圍和兩邊的機會。

use rusqlite::{Connection, OpenFlags, OptionalExtension, params};

use super::how::{ASK_TODAY, asks_trade, lines};
use super::*;
use crate::plan::{self, Plan};

/// 一檔股票問的是哪一件事
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum What {
    /// 會到幾元、目標價
    Reach,
    /// 明天
    Tomorrow,
    Risk,
    Per,
    Pbr,
    Yield,
    Revenue,
    Eps,
    Dividend,
    Foreign,
    Trust,
    Dealer,
    Big3,
    Margin,
    Volume,
    Change,
    Price,
    About,
    /// 新聞、公告、法說會
    News,
    /// 為什麼漲、為什麼跌
    Why,
}

/// 由上往下，第一個合的
const WHATS: &[(What, &[&str])] = &[
    (What::News, &["新聞", "消息", "公告", "重大訊息", "重訊", "法說", "法人說明會", "股東會", "股東常會", "出了什麼事", "發生什麼"]),
    (What::Reach, &["目標價", "到多少", "到幾元", "到幾塊", "漲到哪", "跌到哪", "價格範圍", "後的價格", "後的股價", "後多少錢", "後會多少", "後股價多少"]),
    (What::Per, &["本益比", "市盈率"]),
    (What::Pbr, &["淨值比", "市淨率"]),
    (What::Yield, &["殖利率"]),
    (What::Revenue, &["營收", "業績"]),
    (What::Eps, &["EPS", "每股盈餘", "每股賺", "獲利", "財報", "賺錢的公司", "公司賺錢"]),
    (What::Dividend, &["配息", "配股", "股利", "股息", "除息", "除權"]),
    (What::Foreign, &["外資"]),
    (What::Trust, &["投信"]),
    (What::Dealer, &["自營商"]),
    (What::Big3, &["法人", "籌碼", "主力", "大戶"]),
    (What::Margin, &["融資", "融券", "券資比"]),
    (What::Volume, &["成交量", "成交金額", "成交多少", "量多少", "幾張成交"]),
    (What::Risk, &["風險", "波動", "震得", "穩不穩", "穩嗎", "安全嗎", "危險嗎"]),
    (What::About, &["什麼公司", "做什麼的", "在做什麼", "什麼產業", "哪個產業", "哪一個產業", "什麼類股", "什麼行業", "上市還是上櫃", "上櫃還是上市", "主要產品", "公司簡介"]),
    (What::Change, &["漲多少", "跌多少", "漲跌", "漲幅", "跌幅", "今天漲", "今天跌", "昨天漲", "昨天跌", "最近漲", "最近跌", "漲了多少", "跌了多少", "表現"]),
    (What::Price, &["多少錢", "幾塊", "幾元", "股價", "收盤價", "現價", "收多少", "價格", "報價"]),
];

/// 在講以後的事：不拿已經發生的數字來答
const LATER: &[&str] = &["會漲", "會跌", "機會", "機率", "接下來", "以後", "之後", "未來", "天後", "週後", "月後", "年後", "明天", "後天", "下週", "下禮拜", "下個月", "下星期", "預測", "明年", "年底"];
const NEXT_DAY: &[&str] = &["明天", "明日", "後天", "下一個交易日"];

/// 拿掉「外資一直買」「投信有沒有賣」這種在說法人買賣的字，剩下的才看是不是在問自己要不要買賣
fn without_flows(q: &str) -> String {
    let mut c: Vec<char> = q.chars().collect();
    for who in ["外資", "投信", "自營商", "法人", "大戶", "主力"] {
        let w: Vec<char> = who.chars().collect();
        while let Some(i) = c.windows(w.len()).position(|x| x == w) {
            let end = (i + w.len()..c.len().min(i + w.len() + 7)).find(|k| "買賣".contains(c[*k])).map_or(i + w.len(), |k| k + 1);
            // 「買賣」「買超」一起拿掉
            let end = (end..c.len()).take_while(|k| "買賣超".contains(c[*k])).last().map_or(end, |k| k + 1);
            c.drain(i..end);
        }
    }
    c.into_iter().collect()
}

fn what(q: &str) -> Option<What> {
    let bare: String = q.split_whitespace().collect();
    // 問這些字的意思的歸名詞解釋；問要不要買賣的歸單子
    if has_any(&bare, &["什麼意思", "是什麼意思", "什麼叫"]) || asks_warrant(q) || asks_trade(&without_flows(&bare)) || bare.contains('燈') {
        return None;
    }
    if has_any(&bare, &["為什麼", "為何", "怎麼會", "怎麼一直", "原因"]) && has_any(&bare, &["漲", "跌"]) && !has_any(&bare, LATER) && !has_any(&bare, &["看好", "排", "名單", "轉", "推薦"]) {
        return Some(What::Why);
    }
    let w = WHATS.iter().find(|(_, words)| has_any(&bare, words)).map(|w| w.0);
    let next_day = has_any(&bare, NEXT_DAY) && has_any(&bare, &["漲", "跌", "怎樣", "如何", "走勢"]);
    match w {
        _ if next_day => Some(What::Tomorrow),
        // 「會漲多少」「一個月後的股價」：要的是以後的價格
        Some(What::Change | What::Price) if has_any(&bare, LATER) => has_any(&bare, &["多少", "幾元", "幾塊", "價"]).then_some(What::Reach),
        // 「會跌多少」沒有上面的字也算
        Some(What::Change) if has_any(&bare, &["會漲多少", "會跌多少"]) => Some(What::Reach),
        w => w,
    }
}

/// 一個交易日
#[derive(Debug, Clone, PartialEq)]
struct Day {
    date: String,
    close: f64,
    volume: f64,
    turnover: f64,
}

/// 資料庫（唯讀）；最新一天是加權指數的最後一天
struct Db {
    con: Connection,
    day: String,
}

type Get<T> = rusqlite::Result<T>;

impl Db {
    fn open(dir: &Path) -> Option<Self> {
        let con = Connection::open_with_flags(dir.join("fincial.db"), OpenFlags::SQLITE_OPEN_READ_ONLY).ok()?;
        con.busy_timeout(std::time::Duration::from_secs(5)).ok()?;
        let day: Option<String> = con.query_row("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'", [], |r| r.get(0)).ok()?;
        Some(Self { con, day: day? })
    }

    /// 最近 `n` 個有成交的交易日，新的在前
    fn days(&self, id: &str, n: usize) -> Get<Vec<Day>> {
        self.con
            .prepare_cached("SELECT date, close, volume, turnover FROM daily_bars WHERE stock_id = ?1 AND close > 0 ORDER BY date DESC LIMIT ?2")?
            .query_map(params![id, n as i64], |r| Ok(Day { date: r.get(0)?, close: r.get(1)?, volume: r.get(2)?, turnover: r.get(3)? }))?
            .collect()
    }

    /// `after`（不含）到 `to`（含）之間除權息、減資、分割，價格要乘的倍數
    fn factor(&self, id: &str, after: &str, to: &str) -> Get<f64> {
        let mut f = 1.0;
        for table in ["dividend_events", "corporate_actions"] {
            let sql = format!("SELECT before_price, reference_price FROM {table} WHERE stock_id = ?1 AND date > ?2 AND date <= ?3");
            let mut s = self.con.prepare_cached(&sql)?;
            let rows = s.query_map(params![id, after, to], |r| Ok((r.get::<_, f64>(0)?, r.get::<_, f64>(1)?)))?;
            for row in rows {
                let (before, reference) = row?;
                if before > 0.0 && reference > 0.0 {
                    f *= reference / before;
                }
            }
        }
        Ok(f)
    }

    /// 從 `old` 到 `new` 漲跌多少（除權息當天照參考價算，不把配出來的息當成跌）
    fn moved(&self, id: &str, new: &Day, old: &Day) -> Get<f64> {
        Ok(new.close / (old.close * self.factor(id, &old.date, &new.date)?) - 1.0)
    }

    /// 最近一年配過很多股票、分割或減資的：股價一次變了兩成以上，官方的殖利率（一年的股利除以現在的股價）就不對了
    fn reshaped(&self) -> Get<HashSet<String>> {
        let since = NaiveDate::parse_from_str(&self.day, "%Y-%m-%d").map_or_else(|_| String::new(), |d| (d - chrono::Duration::days(365)).to_string());
        self.con
            .prepare_cached(
                "SELECT stock_id FROM dividend_events WHERE date > ?1 AND date <= ?2 AND kind LIKE '%權%' AND before_price > 0 AND reference_price / before_price < 0.8
                 UNION SELECT stock_id FROM corporate_actions WHERE date > ?1 AND date <= ?2 AND before_price > 0 AND (reference_price / before_price < 0.8 OR reference_price / before_price > 1.25)",
            )?
            .query_map(params![since, self.day], |r| r.get(0))?
            .collect()
    }

    /// 最近一天和前 `n - 1` 天，`who` 買超幾張（負的是賣超）：（日期, 最近一天, `n` 天合計）
    fn flow(&self, id: &str, who: &[&str], n: usize) -> Get<Option<(String, f64, f64)>> {
        let list = who.iter().map(|w| format!("'{w}'")).collect::<Vec<_>>().join(",");
        let sql = format!("SELECT date, SUM(buy - sell) / 1000.0 FROM stock_institutional WHERE stock_id = ?1 AND investor IN ({list}) GROUP BY date ORDER BY date DESC LIMIT ?2");
        let v: Vec<(String, f64)> = self.con.prepare_cached(&sql)?.query_map(params![id, n as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Get<_>>()?;
        Ok(v.first().map(|x| (x.0.clone(), x.1, v.iter().map(|x| x.1).sum())))
    }
}

const FOREIGN: &[&str] = &["Foreign_Investor", "Foreign_Dealer_Self"];
const TRUST: &[&str] = &["Investment_Trust"];
const DEALER: &[&str] = &["Dealer", "Dealer_self", "Dealer_Hedging"];

/// 12/24
fn md_of(date: &str) -> String {
    NaiveDate::parse_from_str(date, "%Y-%m-%d").map_or_else(|_| date.to_string(), plan::md)
}

/// 漲 1.2%、跌 3.4%、沒有漲跌
fn said(r: f64) -> String {
    if r.abs() < 0.0005 { "沒有漲跌".into() } else { format!("{} {:.1}%", if r > 0.0 { "漲" } else { "跌" }, r.abs() * 100.0) }
}

/// 買超 5,123 張、賣超 1,200 張
fn net(lots: f64) -> String {
    match lots.round() as i64 {
        0 => "買賣差不多".into(),
        n if n > 0 => format!("買超 {} 張", thousands(n)),
        n => format!("賣超 {} 張", thousands(-n)),
    }
}

/// 678 億元、1.2 億元、3,400 萬元
fn big(yuan: f64) -> String {
    match yuan {
        v if v >= 1e10 => format!("{} 億元", thousands((v / 1e8).round() as i64)),
        v if v >= 1e8 => format!("{:.1} 億元", v / 1e8),
        v => format!("{} 萬元", thousands((v / 1e4).round() as i64)),
    }
}

fn more(r: f64) -> String {
    if r.abs() < 0.0005 { "一樣".into() } else { format!("{} {:.1}%", if r > 0.0 { "多" } else { "少" }, r.abs() * 100.0) }
}

/// 一檔股票的一件事：（名稱、寫法）。資料庫沒有的是 None
fn row(db: &Db, id: &str, w: What) -> Get<Option<(&'static str, String)>> {
    let con = &db.con;
    Ok(match w {
        What::Price | What::Change => {
            let d = db.days(id, 21)?;
            let Some(now) = d.first() else { return Ok(None) };
            let price = plan::price_text(now.close);
            let day = md_of(&now.date);
            let Some(prev) = d.get(1) else { return Ok(Some(("收盤價", format!("{day} 收盤 {price} 元")))) };
            let r = db.moved(id, now, prev)?;
            let gap = now.close - now.close / (1.0 + r);
            let one = if r.abs() < 0.0005 { said(r) } else { format!("{}（{} {} 元）", said(r), if r > 0.0 { "漲" } else { "跌" }, plan::price_text(gap.abs())) };
            if w == What::Price {
                Some(("收盤價", format!("{day} 收盤 {price} 元，比前一天{one}")))
            } else {
                let far = |n: usize| -> Get<Option<String>> { d.get(n).map(|o| Ok(format!("最近 {n} 個交易日{}", said(db.moved(id, now, o)?)))).transpose() };
                let more: Vec<String> = [far(5)?, far(20)?].into_iter().flatten().collect();
                Some(("漲跌", format!("{day} {one}，收 {price} 元{}", if more.is_empty() { String::new() } else { format!("；{}", more.join("，")) })))
            }
        }
        What::Volume => {
            let d = db.days(id, 21)?;
            let Some(now) = d.first() else { return Ok(None) };
            let past = &d[1..];
            let usual = (past.len() >= 10).then(|| past.iter().map(|x| x.volume).sum::<f64>() / past.len() as f64 / 1000.0);
            let usual = usual.map_or(String::new(), |u| format!("（前 {} 天平均 {} 張）", past.len(), thousands(u.round() as i64)));
            Some(("成交量", format!("{} 成交 {} 張、{}{usual}", md_of(&now.date), thousands((now.volume / 1000.0).round() as i64), big(now.turnover))))
        }
        What::Per | What::Pbr | What::Yield => {
            let col = match w {
                What::Per => "per",
                What::Pbr => "pbr",
                _ => "dividend_yield",
            };
            let sql = format!("SELECT date, {col} FROM stock_valuation WHERE stock_id = ?1 ORDER BY date DESC LIMIT 1");
            let Some((date, v)) = con.prepare_cached(&sql)?.query_row([id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))).optional()? else { return Ok(None) };
            let day = md_of(&date);
            Some(match w {
                What::Per if v <= 0.0 => ("本益比", format!("沒有本益比：最近四季是賠錢的（{day}）")),
                What::Per => ("本益比", format!("本益比 {v:.1} 倍（{day}）：照最近四季賺的錢，股價是一年賺的 {v:.1} 倍")),
                What::Pbr => ("股價淨值比", format!("股價淨值比 {v:.2} 倍（{day}）")),
                _ if db.reshaped()?.contains(id) => ("殖利率", format!("官方算的是 {v:.2}%（{day}），但這個數字不能看：最近一年配了很多股票，或分割、減資過，股價已經跟著變了")),
                _ => ("殖利率", format!("殖利率 {v:.2}%（{day}）：照最近一年配的股利算，以後不一定配一樣多")),
            })
        }
        What::Revenue => {
            let v: Vec<(i64, i64, f64, String)> = con
                .prepare_cached("SELECT year, month, revenue, published FROM monthly_revenue WHERE stock_id = ?1 ORDER BY year DESC, month DESC LIMIT 14")?
                .query_map([id], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, i64>(2)? as f64, r.get(3)?)))?
                .collect::<Get<_>>()?;
            let Some((y, m, now, _)) = v.first().cloned() else { return Ok(None) };
            let of = |y: i64, m: i64| v.iter().find(|x| (x.0, x.1) == (y, m)).map(|x| x.2).filter(|x| *x > 0.0);
            let year = of(y - 1, m).map(|o| format!("比去年同月{}", more(now / o - 1.0)));
            let last = of(if m == 1 { y - 1 } else { y }, if m == 1 { 12 } else { m - 1 }).map(|o| format!("比上個月{}", more(now / o - 1.0)));
            let than: Vec<String> = [year, last].into_iter().flatten().collect();
            Some(("營收", format!("{m} 月營收 {}{}", big(now), if than.is_empty() { String::new() } else { format!("，{}", than.join("、")) })))
        }
        What::Eps => {
            let v: Vec<(String, f64)> = con
                .prepare_cached("SELECT date, value FROM stock_series WHERE stock_id = ?1 AND series = 'fs:EPS' ORDER BY date DESC LIMIT 5")?
                .query_map([id], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Get<_>>()?;
            let Some((date, now)) = v.first().cloned() else { return Ok(None) };
            let word = |x: f64| if x < 0.0 { format!("賠 {:.2} 元", -x) } else { format!("賺 {x:.2} 元") };
            let season = date.get(5..7).and_then(|m| m.parse::<u32>().ok()).map_or(0, |m| m.div_ceil(3));
            let year = date.get(..4).unwrap_or("");
            let four = (v.len() >= 4).then(|| format!("；最近四季合計每股{}", word(v[..4].iter().map(|x| x.1).sum())));
            let ago = v.get(4).map(|x| format!("（去年同一季{}）", word(x.1)));
            Some(("每股盈餘", format!("{year} 年第 {season} 季每股{}{}{}", word(now), ago.unwrap_or_default(), four.unwrap_or_default())))
        }
        What::Dividend => {
            let v: Vec<(String, f64, String)> = con
                .prepare_cached("SELECT date, amount, kind FROM dividend_events WHERE stock_id = ?1 AND date <= ?2 ORDER BY date DESC LIMIT 8")?
                .query_map([id, db.day.as_str()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<Get<_>>()?;
            let Some((date, amount, kind)) = v.first().cloned() else { return Ok(None) };
            let since = NaiveDate::parse_from_str(&db.day, "%Y-%m-%d").ok().map(|d| (d - chrono::Duration::days(365)).to_string()).unwrap_or_default();
            let year: Vec<f64> = v.iter().filter(|x| x.0 > since).map(|x| x.1).collect();
            let when = NaiveDate::parse_from_str(&date, "%Y-%m-%d").map_or(date.clone(), |d| format!("{} 年 {}", d.year(), plan::md(d)));
            // 上市寫「權、息、權息」，上櫃寫「除權、除息、除權息」；有配股票的，這個數字是股價扣掉多少，不是拿到多少現金
            let paper = |k: &str| k.contains('權');
            let what = match (paper(&kind), kind.contains('息')) {
                (true, true) => format!("除權息（配現金和股票），股價一共扣掉 {} 元", plan::price_text(amount)),
                (true, false) => format!("除權（配股票，不是現金），股價扣掉 {} 元", plan::price_text(amount)),
                _ => format!("除息，每股 {} 元", plan::price_text(amount)),
            };
            let cash: Vec<f64> = v.iter().filter(|x| x.0 > since && !paper(&x.2)).map(|x| x.1).collect();
            let all = match (year.len(), cash.len()) {
                (n, c) if n > 1 && n == c => format!("；最近一年 {n} 次，合計每股 {} 元", plan::price_text(cash.iter().sum())),
                (n, _) if n > 1 => format!("；最近一年除權、除息一共 {n} 次"),
                _ => String::new(),
            };
            Some(("配息", format!("最近一次是 {when} {what}{all}")))
        }
        What::Foreign | What::Trust | What::Dealer => {
            let (name, who) = match w {
                What::Foreign => ("外資", FOREIGN),
                What::Trust => ("投信", TRUST),
                _ => ("自營商", DEALER),
            };
            db.flow(id, who, 5)?.map(|(date, one, five)| (name, format!("{name} {} {}；最近 5 個交易日合計{}", md_of(&date), net(one), net(five))))
        }
        What::Big3 => {
            let v = [What::Foreign, What::Trust, What::Dealer].map(|w| row(db, id, w));
            let mut out = Vec::new();
            for x in v {
                out.extend(x?.map(|x| x.1));
            }
            (!out.is_empty()).then(|| ("法人", out.join("。")))
        }
        What::Margin => {
            let v: Vec<(String, i64, i64)> = con
                .prepare_cached("SELECT date, margin_balance, short_balance FROM stock_margin WHERE stock_id = ?1 ORDER BY date DESC LIMIT 6")?
                .query_map([id], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?
                .collect::<Get<_>>()?;
            let Some((date, margin, short)) = v.first().cloned() else { return Ok(None) };
            let gap = |now: i64, old: i64| match now - old {
                0 => "一樣".to_string(),
                d => format!("{} {} 張", if d > 0 { "多" } else { "少" }, thousands(d.abs())),
            };
            let week = |now: i64, k: fn(&(String, i64, i64)) -> i64| v.get(5).map_or(String::new(), |o| format!("（比 5 個交易日前{}）", gap(now, k(o))));
            Some(("融資、融券", format!("{} 融資 {} 張{}、融券 {} 張{}", md_of(&date), thousands(margin), week(margin, |x| x.1), thousands(short), week(short, |x| x.2))))
        }
        What::Reach | What::Tomorrow | What::Risk | What::About | What::News | What::Why => None,
    })
}

/// 一檔股票的回答裡，問的那件事以外再列的
const REST: &[What] = &[What::Price, What::Change, What::Volume, What::Per, What::Pbr, What::Yield, What::Revenue, What::Eps, What::Dividend, What::Foreign, What::Trust, What::Dealer, What::Margin];

/// 排行照什麼排
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum By {
    Up,
    Down,
    Volume,
    Turnover,
    Dear,
    Cheap,
    HighPer,
    LowPer,
    LowPbr,
    HighYield,
    Sales,
    SalesDown,
    ForeignBuy,
    ForeignSell,
    TrustBuy,
    TrustSell,
    Calm,
    Wild,
}

/// 每一組都要有其中一個字；由上往下，第一個合的
const BOARDS: &[(By, &[&[&str]])] = &[
    (By::HighYield, &[&["殖利率", "股息", "股利", "配息", "高股息"], &["最高", "最多", "高的", "排行", "前", "高殖利率", "高股息", "哪些", "哪幾", "TOP"]]),
    (By::LowPbr, &[&["淨值比"], &["最低", "低的", "排行", "最小", "前", "便宜", "哪些"]]),
    (By::HighPer, &[&["本益比"], &["最高", "高的", "最大", "最貴"]]),
    (By::LowPer, &[&["本益比"], &["最低", "低的", "排行", "最小", "前", "便宜", "哪些", "倍以下", "以下"]]),
    (By::SalesDown, &[&["營收", "業績"], &["衰退", "最差", "減少", "掉最多", "下滑"]]),
    (By::Sales, &[&["營收", "業績"], &["成長", "最好", "最高", "最多", "創新高", "排行", "增加", "哪些"]]),
    (By::ForeignSell, &[&["外資"], &["賣"], &["什麼", "哪", "最多", "排行", "前", "股票", "誰"]]),
    (By::ForeignBuy, &[&["外資"], &["買", "喜歡", "加碼"], &["什麼", "哪", "最多", "排行", "前", "股票", "誰"]]),
    (By::TrustSell, &[&["投信"], &["賣"], &["什麼", "哪", "最多", "排行", "前", "股票", "誰"]]),
    (By::TrustBuy, &[&["投信"], &["買", "喜歡", "加碼"], &["什麼", "哪", "最多", "排行", "前", "股票", "誰"]]),
    (By::Calm, &[&["風險最低", "風險最小", "風險低的", "最穩", "比較穩的", "波動最小", "波動小的", "震得最小", "最安全", "最不會跌", "最抗跌", "最保守"]]),
    (By::Wild, &[&["風險最高", "風險最大", "風險高的", "波動最大", "波動大的", "震得最大", "最危險", "最刺激", "最會動"]]),
    (By::Turnover, &[&["成交金額", "成交值"], &["最大", "最多", "最高", "排行", "前", "哪些"]]),
    (By::Volume, &[&["成交量", "成交張數", "成交最", "爆量", "最熱門", "熱門股", "熱門的股票", "最多人買"], &["最", "排行", "前", "哪些", "哪幾", "什麼", "股票", "熱門"]]),
    (By::Up, &[&["漲最多", "漲最大", "漲幅最", "漲幅排行", "漲幅前", "漲停的", "哪些漲停", "漲停有", "漲停股", "誰漲停", "最強的股票", "最強勢", "強勢股", "漲得最"]]),
    (By::Down, &[&["跌最多", "跌最大", "跌最慘", "跌幅最", "跌幅排行", "跌幅前", "跌停的", "哪些跌停", "跌停有", "跌停股", "誰跌停", "最弱的股票", "弱勢股", "跌得最"]]),
    (By::Cheap, &[&["最便宜的股票", "股價最低", "最低價的股票", "便宜的股票", "低價股", "銅板股", "價格最低"]]),
    (By::Dear, &[&["最貴的股票", "股價最高", "最高價的股票", "高價股", "股王", "價格最高"]]),
];

fn board_of(q: &str) -> Option<By> {
    let bare: String = q.split_whitespace().collect();
    if asks_warrant(q) || bare.contains('燈') || has_any(&bare, &["什麼意思", "是什麼意思", "什麼叫", "虛線", "名單", "做多", "做空"]) {
        return None;
    }
    let by = BOARDS.iter().find(|(_, all)| all.iter().all(|any| has_any(&bare, any)))?.0;
    // 「會漲最多的」「之後跌最多的」問的是接下來，歸機會的排行；「可以買外資買的嗎」也不是
    (!(matches!(by, By::Up | By::Down) && has_any(&bare, LATER))).then_some(by)
}

/// 問幾天的：「今天」「昨天」1 天、「這週」「最近」5 天、「這個月」20 天、「10 天」
fn span_of(q: &str, usual: usize) -> usize {
    day_count(q).unwrap_or_else(|| {
        if has_any(q, &["今天", "昨天", "當天", "今日", "昨日"]) {
            1
        } else if has_any(q, &["這個月", "一個月", "本月", "最近一個月"]) {
            20
        } else if has_any(q, &["這週", "這禮拜", "這星期", "本週", "最近", "這幾天", "近期", "一週", "一個星期", "一個禮拜"]) {
            5
        } else {
            usual
        }
    })
    .clamp(1, 120)
}

/// （問法、交易所的產業分類）
const SECTORS: &[(&str, &[&str], &[&str])] = &[
    ("半導體", &["半導體", "晶圓", "IC設計", "IC 設計", "晶片", "封測"], &["半導體業"]),
    ("金融", &["金融", "銀行", "金控", "壽險", "保險股", "券商股", "證券股"], &["金融保險", "金融業"]),
    ("航運", &["航運", "貨櫃", "散裝", "航空", "海運"], &["航運業"]),
    ("生技醫療", &["生技", "醫療", "製藥", "藥廠"], &["生技醫療業", "化學生技醫療"]),
    ("電子零組件", &["零組件", "被動元件", "PCB", "電路板", "連接器"], &["電子零組件業"]),
    ("光電", &["光電", "面板", "LED"], &["光電業"]),
    ("網通", &["網通", "通信", "通訊", "電信"], &["通信網路業"]),
    ("電腦和週邊", &["電腦", "伺服器", "筆電"], &["電腦及週邊設備業"]),
    ("電子通路", &["電子通路"], &["電子通路業", "電子通路類"]),
    ("資訊服務", &["資訊服務", "軟體股"], &["資訊服務業"]),
    ("鋼鐵", &["鋼鐵"], &["鋼鐵工業"]),
    ("塑膠", &["塑膠", "塑化"], &["塑膠工業"]),
    ("化學", &["化學", "化工"], &["化學工業"]),
    ("水泥", &["水泥"], &["水泥工業"]),
    ("食品", &["食品"], &["食品工業"]),
    ("紡織", &["紡織", "成衣"], &["紡織纖維"]),
    ("營建", &["營建", "建設股", "建材", "營造", "房地產股"], &["建材營造"]),
    ("觀光", &["觀光", "餐飲", "飯店股", "旅遊股"], &["觀光事業", "觀光餐旅"]),
    ("汽車", &["汽車", "車用"], &["汽車工業"]),
    ("電機機械", &["電機", "機械", "重電", "工具機"], &["電機機械"]),
    ("綠能環保", &["綠能", "太陽能", "風電", "環保"], &["綠能環保", "綠能環保類"]),
    ("油電燃氣", &["油電", "燃氣", "天然氣"], &["油電燃氣業"]),
    ("造紙", &["造紙", "紙業"], &["造紙工業"]),
    ("橡膠", &["橡膠", "輪胎"], &["橡膠工業"]),
    ("貿易百貨", &["百貨", "零售股"], &["貿易百貨"]),
    ("電器電纜", &["電纜", "電線"], &["電器電纜"]),
    ("玻璃陶瓷", &["玻璃", "陶瓷"], &["玻璃陶瓷"]),
    ("文創", &["文創", "遊戲股"], &["文化創意業"]),
];

/// 問的是哪個產業的股票：（產業、是不是問概念股）
fn sector_of(q: &str) -> Option<usize> {
    let bare: String = q.split_whitespace().collect();
    if asks_warrant(q) || has_any(&bare, MEANING_WORDS) && !has_any(&bare, &["哪些", "哪幾"]) {
        return None;
    }
    let k = SECTORS.iter().position(|(_, words, _)| words.iter().any(|w| bare.contains(&w.replace(' ', ""))))?;
    let named = SECTORS[k].1.iter().any(|w| ["股", "類股", "族群", "業", "類"].iter().any(|t| bare.contains(&format!("{}{t}", w.replace(' ', "")))));
    (named || has_any(&bare, &["股票", "個股", "哪些", "哪幾", "有什麼", "看好", "可以買", "要買", "排名", "名單", "會漲", "會跌", "類股"])).then_some(k)
}

/// 「100 元以下」「20 到 50 元」「不到 100 塊」「500 元以上」的價格範圍（元）
fn price_range(q: &str) -> Option<(f64, f64)> {
    let c: Vec<char> = q.chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
    let mut at = Vec::new();
    let mut i = 0;
    while i < c.len() {
        if c[i].is_ascii_digit() {
            let from = i;
            while i < c.len() && (c[i].is_ascii_digit() || c[i] == '.') {
                i += 1;
            }
            at.push((from, i, c[from..i].iter().collect::<String>().parse::<f64>().ok()?));
        } else {
            i += 1;
        }
    }
    let text = |a: usize, b: usize| -> String { c[a.min(c.len())..b.min(c.len())].iter().collect() };
    let unit = |s: &str| ["元", "塊錢", "塊"].iter().find(|u| s.starts_with(**u)).map(|u| u.chars().count());
    for (k, &(from, to, v)) in at.iter().enumerate() {
        let after = text(to, to + 8);
        // 20 到 50 元
        if let Some(&(f2, t2, v2)) = at.get(k + 1)
            && ["到", "至", "~", "-", "～", "元到", "元至", "塊到"].contains(&text(to, f2).as_str())
            && unit(&text(t2, t2 + 4)).is_some()
        {
            return (v2 > v).then_some((v, v2));
        }
        let Some(u) = unit(&after) else { continue };
        let tail = text(to + u, to + u + 3);
        let before = text(from.saturating_sub(4), from);
        if ["以下", "以內", "之內", "內"].iter().any(|w| tail.starts_with(w)) || ["低於", "不到", "少於", "小於", "不超過"].iter().any(|w| before.ends_with(w)) {
            return Some((0.0, v));
        }
        if tail.starts_with("以上") || ["高於", "超過", "大於"].iter().any(|w| before.ends_with(w)) {
            return Some((v, f64::INFINITY));
        }
    }
    None
}

/// 大盤的事實、猜不準的問題
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Index {
    /// 今天漲多少、收幾點
    Now,
    /// 為什麼漲、為什麼跌
    Why,
    /// 之後會到幾點
    Reach,
    Tomorrow,
    /// 美股
    Us,
    /// 美股漲跌，台股會不會跟著
    UsLink,
}

const INDEX: &[&str] = &["大盤", "台股", "加權", "指數", "股市", "行情"];
const US: &[&str] = &["美股", "道瓊", "那斯達克", "納斯達克", "NASDAQ", "標普", "S&P", "費半", "費城半導體", "ADR", "VIX", "恐慌指數"];

fn index_of(q: &str) -> Option<Index> {
    let bare: String = q.split_whitespace().collect();
    let moved = has_any(&bare, &["漲", "跌"]);
    // 有日期的歸「那幾天大盤自己的漲跌」；問燈號、買賣、意思、準不準的各有各的回答
    if bare.contains('燈') || asks_warrant(q) || !month_days(q).is_empty() || asks_trade(&without_flows(&bare)) || has_any(&bare, &["意思", "什麼是", "準", "名單", "看好", "ETF", "期貨", "選擇權", "怎麼算", "過去"]) {
        return None;
    }
    if has_any(&bare, US) {
        let link = has_any(&bare, &["台股", "台灣", "大盤", "加權"]) && has_any(&bare, &["跟", "影響", "連動", "關係", "一起", "一樣"]);
        return Some(if link { Index::UsLink } else { Index::Us });
    }
    let market = has_any(&bare, INDEX);
    if !market && has_any(&bare, &["股票", "個股", "哪些", "哪幾", "檔"]) {
        return None;
    }
    if has_any(&bare, &["為什麼", "為何", "怎麼會", "原因"]) && moved && (market || has_any(&bare, &["今天", "昨天", "最近", "這幾天"])) && !has_any(&bare, LATER) {
        return Some(Index::Why);
    }
    if has_any(&bare, NEXT_DAY) && (moved || has_any(&bare, &["怎樣", "怎麼樣", "如何", "走勢", "開高", "開低"])) {
        return Some(Index::Tomorrow);
    }
    let level = has_any(&bare, &["幾點", "多少點", "哪一點"]);
    let reach = has_any(&bare, &["到幾點", "到多少", "到哪", "漲多少", "跌多少", "幾點"]);
    if reach && has_any(&bare, LATER) && (market || level) {
        return Some(Index::Reach);
    }
    if reach && has_any(&bare, &["會到", "會漲到", "會跌到", "漲到", "跌到"]) && (market || level) {
        return Some(Index::Reach);
    }
    let now = has_any(&bare, &["漲多少", "跌多少", "漲幾點", "跌幾點", "收幾點", "現在幾點", "收盤", "成交量", "成交金額", "漲還是跌", "漲了", "跌了", "今天漲", "今天跌", "昨天漲", "昨天跌"]);
    (market && now && !has_any(&bare, LATER)).then_some(Index::Now)
}

impl Brain {
    fn facts_db(&self) -> Option<Db> {
        Db::open(self.dir.as_ref()?)
    }

    /// 這檔的名稱
    fn called(&self, id: &str) -> String {
        format!("{id} {}", self.name_of(id)).trim().to_string()
    }

    /// 一檔股票的事實：問股價、漲跌、本益比、營收……。不是問這些，或還沒有資料庫是 None
    pub(super) fn fact(&self, id: &str, q: &str) -> Option<BrainReply> {
        let w = what(q)?;
        if !month_days(q).is_empty() {
            return None;
        }
        let db = self.facts_db()?;
        let name = self.called(id);
        let p = self.plan.as_ref();
        let s = p.and_then(|p| p.stocks.get(id));
        let mut rest: Vec<(&'static str, String)> = Vec::new();
        let mut asked = None;
        for x in std::iter::once(w).chain(REST.iter().copied().filter(|x| *x != w)) {
            let got = row(&db, id, x).unwrap_or_else(|e| {
                eprintln!("查 {id} 的資料失敗：{e}");
                None
            });
            match got {
                Some(r) if x == w => asked = Some(r.1),
                // 問漲跌、股價的時候，另一個只是換個說法
                Some(_) if matches!((w, x), (What::Change, What::Price) | (What::Price, What::Change)) && asked.is_some() => {}
                Some(r) if w == What::Big3 && matches!(x, What::Foreign | What::Trust | What::Dealer) => drop(r),
                Some(r) => rest.push(r),
                None => {}
            }
        }
        if asked.is_none() && rest.is_empty() {
            return None;
        }
        let info = self.k.stocks.iter().find(|s| s.id == id);
        let kind = info.map(|i| [Some(i.market.clone()), i.industry.clone()].into_iter().flatten().collect::<Vec<_>>().join("、"));
        // 接下來（一個月後）的範圍和兩邊的機會：來自單子，和頁面同一份
        let range = |p: &Plan, s: &plan::Stock| Some((plan::md(p.month), s.price?, s.low?, s.high?));
        let next = p.zip(s).and_then(|(p, s)| range(p, s).map(|(day, now, lo, hi)| (day, now, lo, hi, plan::chance(s), s.up)));
        let mut lead = Vec::new();
        let mut news = Section::new("");
        let head = match w {
            What::News | What::Why => {
                // 問法說會、股東會的，只列那一種公告
                let only: (&str, &[&str]) = if q.contains("法說") || q.contains("法人說明會") {
                    ("法說會公告", &["法人說明會", "法說"])
                } else if has_any(q, &["股東會", "股東常會"]) {
                    ("股東會公告", &["股東會", "股東常會", "股東臨時會"])
                } else {
                    ("新聞和公告", &[])
                };
                let v = crate::feeds::about_stock(self.dir.as_ref()?, id, only.1, 8).unwrap_or_else(|e| {
                    eprintln!("查 {id} 的新聞失敗：{e}");
                    Vec::new()
                });
                let when = |at: &str| format!("{}{}", md_of(at.get(..10).unwrap_or(at)), at.get(10..).unwrap_or(""));
                if !v.is_empty() {
                    news = v.iter().fold(Section::new(format!("最近的{}（只收標題）", only.0)), |s, x| s.fact(format!("{} {}", when(&x.0), x.1), x.2.clone(), ""));
                    if !only.1.is_empty() {
                        lead.push("這裡只收標題；哪一天開，要到公開資訊觀測站看那則公告。".to_string());
                    }
                    lead.push("新聞的說法不一定對，也不代表之後會漲或會跌；系統還沒有拿新聞來算機會（收的天數還不夠檢驗）。".to_string());
                }
                if w == What::Why {
                    let now = row(&db, id, What::Change).ok().flatten().map_or(String::new(), |r| format!("。{}", r.1));
                    format!("不知道原因，系統只看數字、不猜為什麼{now}")
                } else if let Some(x) = v.first() {
                    format!("最近收到的{}，最新的是 {}：{}", only.0, when(&x.0), x.2.trim_end_matches('。'))
                } else {
                    lead.push("系統從 2026 年 12/23 起，每天收公開的公告和新聞的標題，只留有寫到股票名稱或代號的。".to_string());
                    format!("沒有收到它的{}；要看公司網站，或公開資訊觀測站", only.0)
                }
            }
            What::Reach => match &next {
                Some((day, now, lo, hi, chance, up)) => {
                    lead.push("系統不猜會到哪一個價格，只算一個月後的範圍，和漲、跌各有多少機會。".to_string());
                    let odds = up.map_or(String::new(), |_| format!("；{chance}"));
                    format!("沒有目標價。{day} 左右，10 次約 8 次會在 {}～{} 元之間（現在 {} 元）{odds}", plan::price_text(*lo), plan::price_text(*hi), plan::price_text(*now))
                }
                None => "沒有目標價，也沒有算一個月後的範圍（只有每天排名的股票才算）".into(),
            },
            What::Tomorrow => {
                lead.push("一天的漲跌和丟銅板差不多，系統不算；最短只算 5 個交易日後的大盤、一個月後的股票。".to_string());
                match &next {
                    Some((day, .., chance, Some(_))) => format!("明天會漲還是會跌，猜不準。算得比較準的是一個月後（{day} 左右）：{chance}"),
                    _ => "明天會漲還是會跌，猜不準".into(),
                }
            }
            What::Risk => match (&next, p) {
                (Some((day, now, lo, hi, ..)), Some(p)) => {
                    let width = |s: &plan::Stock| Some((s.high? / s.low?).ln());
                    let mine = (hi / lo).ln();
                    let all: Vec<f64> = p.stocks.values().filter(|s| s.rank.is_some()).filter_map(width).collect();
                    let calmer = all.iter().filter(|v| **v < mine).count();
                    let share = calmer as f64 / all.len().max(1) as f64;
                    let word = if share < 0.33 { "震得比多數股票小" } else if share > 0.67 { "震得比多數股票大" } else { "震得和一般股票差不多" };
                    lead.push(format!("{} 檔裡，震得由小到大排第 {}。", all.len(), calmer + 1));
                    lead.push("不管震得大不大，單一檔都可能大跌，所以名單是 10 檔一樣多錢一起買。".into());
                    format!(
                        "{word}。{day} 左右，10 次約 1 次會跌超過 {:.0}%（{} 元以下）、1 次會漲超過 {:.0}%（{} 元以上）",
                        (1.0 - lo / now) * 100.0,
                        plan::price_text(*lo),
                        (hi / now - 1.0) * 100.0,
                        plan::price_text(*hi)
                    )
                }
                _ => "沒有算這檔會震多大（只有每天排名的股票才算）".into(),
            },
            What::About => {
                lead.push("公司做什麼產品、有哪些客戶，系統沒有這種資料，要看公司網站或年報。".to_string());
                kind.clone().map_or("系統沒有這檔的基本資料".into(), |k| format!("{k}的股票"))
            }
            _ => asked.unwrap_or_else(|| {
                let word = WHATS.iter().find(|x| x.0 == w).map_or("資料", |x| x.1[0]);
                format!("資料庫裡沒有它的{word}（法人、本益比、營收這些，只抓成交金額大的約 270 檔）")
            }),
        };
        let mut have = rest.into_iter().fold(Section::new("其他數字（已經發生的）"), |s, (k, v)| s.fact(k, v, ""));
        if let Some(k) = kind.filter(|_| w != What::About) {
            have = have.fact("上市或上櫃、產業", k, "");
        }
        let mut r = BrainReply::new("stock", format!("{name}：{head}。")).section(lines("", lead)).section(news).section(have);
        for x in self.how_to(id, None) {
            r = r.section(x);
        }
        r.as_of = Some(db.day.clone());
        r.note = Some(plan::NOTE.into());
        let nick = self.name_of(id);
        r = r.suggest(&[format!("{nick}可以買嗎"), format!("{nick}的權證"), format!("{nick}的全部數字")]).suggest(&["本益比最低的股票", "今天漲最多的股票"]);
        r.ctx.stock = Some(id.to_string());
        Some(r)
    }

    /// 一檔股票已經發生的數字（股價、成交量、本益比、配息……有的才列）；沒有資料庫是空的
    pub(super) fn numbers(&self, id: &str) -> Section {
        let s = Section::new("現在的數字（已經發生的）");
        let Some(db) = self.facts_db() else { return s };
        REST.iter().filter(|x| **x != What::Price).filter_map(|x| row(&db, id, *x).ok().flatten()).fold(s, |s, (k, v)| s.fact(k, v, ""))
    }

    /// 沒有講哪一檔的事實：排行、幾元以下、哪個產業、大盤今天、美股
    pub(super) fn facts(&self, q: &str) -> Option<BrainReply> {
        if let Some(r) = price_range(q) {
            return self.priced(q, r);
        }
        if let Some(k) = sector_of(q) {
            return self.sector(k);
        }
        let bare: String = q.split_whitespace().collect();
        if has_any(&bare, &["概念股", "題材股"]) {
            return Some(
                BrainReply::new("fact", "系統沒有概念股的分類，只有交易所的產業分類。")
                    .section(lines("", ["同一個題材的股票差很多，系統也沒有檢驗過照題材買。可以問產業，例如「半導體股」「電腦和伺服器的股票」。".to_string()]))
                    .suggest(&["半導體股有哪些", "伺服器的股票有哪些", ASK_TODAY]),
            );
        }
        if let Some(r) = self.list_by_price(&bare) {
            return Some(r);
        }
        if let Some(by) = board_of(q) {
            return self.board(by, q);
        }
        self.index(index_of(q)?)
    }

    /// 這幾檔裡，在看好、不看好名單上的；已經發生的排行不代表接下來
    fn on_lists(&self, ids: &[String]) -> Vec<String> {
        let Some(p) = &self.plan else { return Vec::new() };
        let on = |lists: [&Vec<String>; 2]| -> Vec<String> { ids.iter().filter(|id| lists.iter().any(|l| l.contains(id))).map(|id| self.called(id)).collect() };
        let (up, down) = (on([&p.up, &p.up_kept]), on([&p.down, &p.down_kept]));
        let word = |name: &str, v: Vec<String>| if v.is_empty() { format!("{name}：沒有") } else { format!("{name}：{}", v.join("、")) };
        vec![
            "這是已經發生的，不代表接下來會漲或會跌；要買照看好名單，不要照這張表買。".into(),
            format!("這裡面，{}；{}。", word("在看好名單上的", up), word("在不看好名單上的", down)),
        ]
    }

    fn board(&self, by: By, q: &str) -> Option<BrainReply> {
        let db = self.facts_db()?;
        let p = self.plan.as_ref()?;
        let n = top_n(q).unwrap_or(10).clamp(1, 30);
        let got = match by {
            By::Up | By::Down => db.movers(by == By::Up, span_of(q, 1)),
            By::Volume | By::Turnover => db.busiest(by == By::Turnover),
            By::ForeignBuy | By::ForeignSell => db.flows(FOREIGN, by == By::ForeignBuy, span_of(q, 1), "外資"),
            By::TrustBuy | By::TrustSell => db.flows(TRUST, by == By::TrustBuy, span_of(q, 1), "投信"),
            By::HighPer | By::LowPer | By::LowPbr | By::HighYield => db.valued(by, p),
            By::Sales | By::SalesDown => db.sales(by == By::Sales, p),
            By::Dear | By::Cheap | By::Calm | By::Wild => Ok(planned(by, p)),
        };
        let b = got.map_err(|e| eprintln!("查排行失敗：{e}")).ok()??;
        let ids: Vec<String> = b.rows.iter().take(n).map(|r| r.0.clone()).collect();
        let first = b.rows.iter().take(3).map(|r| format!("{}（{}）", self.called(&r.0), r.1)).collect::<Vec<_>>().join("、");
        let table = b.rows.iter().take(n).enumerate().fold(Section::new(format!("{}的前 {} 檔（{}）", b.what, ids.len(), b.pool)), |s, (k, r)| {
            s.fact(format!("{}. {}", k + 1, self.called(&r.0)), if r.2.is_empty() { r.1.clone() } else { format!("{}；{}", r.1, r.2) }, "")
        });
        let mut r = BrainReply::new("fact", format!("{}的：{first}。", b.what)).section(lines("", b.more)).section(table).section(lines("怎麼看", self.on_lists(&ids)));
        r = r.suggest(&ids.first().map(|id| format!("{id} 怎麼樣")).into_iter().collect::<Vec<_>>()).suggest(&["做多名單", "做空名單", ASK_TODAY]);
        r.as_of = Some(b.day);
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    /// 「看好的股票裡最便宜的是哪檔」：名單上的照股價排
    fn list_by_price(&self, q: &str) -> Option<BrainReply> {
        let (cheap, dear) = (has_any(q, &["最便宜", "股價最低", "最低價", "價格最低"]), has_any(q, &["最貴", "股價最高", "最高價", "價格最高"]));
        if cheap == dear || asks_warrant(q) || !has_any(q, &["看好", "名單", "做多", "做空"]) {
            return None;
        }
        let p = self.plan.as_ref()?;
        let (list, name) = if has_any(q, &["不看好", "做空"]) { (&p.down, "不看好") } else { (&p.up, "看好") };
        let mut v: Vec<(&String, f64)> = list.iter().filter_map(|id| Some((id, p.stocks.get(id)?.price?))).collect();
        v.sort_by(|a, b| if cheap { a.1.total_cmp(&b.1) } else { b.1.total_cmp(&a.1) });
        let (id, price) = v.first()?;
        let mut r = BrainReply::new("fact", format!("{name}名單上股價最{}的是 {}，{} 元。", if cheap { "低" } else { "高" }, self.called(id), plan::price_text(*price)))
            .section(lines("", ["不用照股價挑：可以買零股，1 股也能買；股價低不代表比較便宜，也不代表比較會漲。".to_string()]))
            .section(v.iter().enumerate().fold(Section::new(format!("{name}名單照股價排")), |s, (k, (id, price))| {
                s.fact(format!("{}. {}", k + 1, self.called(id)), format!("{} 元；一個月後 {}", plan::price_text(*price), plan::chance(&p.stocks[*id])), "")
            }))
            .suggest(&[ASK_TODAY, how::ASK_MONEY, "可以買零股嗎"]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    /// 「100 元以下可以買的」：看好、不看好名單上的，和排名在前面的
    fn priced(&self, q: &str, (lo, hi): (f64, f64)) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        if asks_warrant(q) {
            return None;
        }
        let fits = |id: &String| p.stocks.get(id).and_then(|s| s.price).is_some_and(|v| v >= lo && v <= hi);
        let word = match (lo > 0.0, hi.is_finite()) {
            (true, true) => format!("{} 到 {} 元", plan::price_text(lo), plan::price_text(hi)),
            (true, false) => format!("{} 元以上", plan::price_text(lo)),
            _ => format!("{} 元以下", plan::price_text(hi)),
        };
        let pick = |v: &[String]| -> Vec<String> { v.iter().filter(|id| fits(id)).cloned().collect() };
        let (up, down) = (pick(&p.up), pick(&p.down));
        let mut ranked: Vec<(&String, usize)> = p.stocks.iter().filter(|(id, _)| fits(id)).filter_map(|(id, s)| Some((id, s.rank?))).collect();
        ranked.sort_by_key(|x| x.1);
        let of = |id: &str| -> (String, String) {
            let s = &p.stocks[id];
            (format!("第 {} 名 {}", s.rank.unwrap_or(0), self.called(id)), format!("{} 元；一個月後 {}", s.price.map_or("—".into(), plan::price_text), plan::chance(s)))
        };
        let table = |title: String, v: Vec<&String>| v.into_iter().fold(Section::new(title), |s, id| {
            let (a, b) = of(id);
            s.fact(a, b, "")
        });
        let day = plan::weekday(p.day);
        let names = |v: &[String]| v.iter().map(|id| self.called(id)).collect::<Vec<_>>().join("、");
        let head = if up.is_empty() {
            format!("看好名單的 10 檔裡，沒有 {word}的。")
        } else {
            format!("看好名單上 {word}的有 {} 檔：{}。照名單是 {day}開盤買。", up.len(), names(&up))
        };
        let why = [
            if lo == 0.0 { "不用挑便宜的：可以買零股，1 股也能買，股價高的也買得起。股價低不代表比較便宜，也不代表比較安全。".to_string() } else { "股價高低和之後會不會漲沒有關係，不用照價格挑。".into() },
            if down.is_empty() { String::new() } else { format!("不看好名單上 {word}的：{}，照名單先不要買。", names(&down)) },
        ];
        let near: Vec<&String> = ranked.iter().map(|x| x.0).filter(|id| !up.contains(id)).take(5).collect();
        let more = if near.is_empty() { Section::new("") } else { table(format!("{word}的，排名在最前面的（不在名單前 10 名，沒有檢驗過這樣買，只當參考）"), near) };
        let mut r = BrainReply::new("fact", head)
            .section(lines("", why))
            .section(table(format!("看好名單上 {word}的"), up.iter().collect()))
            .section(more)
            .suggest(&[how::ASK_MONEY, "做多名單", "可以買零股嗎"]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    /// 「半導體股有哪些可以買」：這個產業裡，在名單上的、排最前面和最後面的
    fn sector(&self, k: usize) -> Option<BrainReply> {
        let (name, _, kinds) = SECTORS[k];
        let (db, p) = (self.facts_db()?, self.plan.as_ref()?);
        let list = kinds.iter().map(|w| format!("'{w}'")).collect::<Vec<_>>().join(",");
        let all: Vec<String> = db
            .con
            .prepare(&format!("SELECT DISTINCT stock_id FROM security_industries WHERE industry IN ({list})"))
            .and_then(|mut s| s.query_map([], |r| r.get(0))?.collect())
            .map_err(|e| eprintln!("查產業失敗：{e}"))
            .ok()?;
        let mut ranked: Vec<(String, usize)> = all.iter().filter_map(|id| Some((id.clone(), p.stocks.get(id)?.rank?))).collect();
        ranked.sort_by_key(|x| x.1);
        let names = |v: &[String]| v.iter().filter(|id| ranked.iter().any(|x| x.0 == **id)).map(|id| self.called(id)).collect::<Vec<_>>();
        let (up, down) = (names(&p.up), names(&p.down));
        let on = |list: &str, v: &[String]| if v.is_empty() { format!("{list}名單上沒有") } else { format!("{list}名單上有 {} 檔（{}）", v.len(), v.join("、")) };
        let head = if ranked.is_empty() {
            format!("{name}：系統每天排名的 {} 檔裡沒有這個產業的股票（只排成交金額大的）。", p.ranked)
        } else if up.is_empty() && down.is_empty() {
            format!("{name}股現在兩張名單上都沒有：照名單不用買，手上有的也不用動。")
        } else {
            format!("{name}股：{}，{}。", on("看好", &up), on("不看好", &down))
        };
        let table = |title: &str, v: &[(String, usize)]| {
            v.iter().fold(Section::new(title), |s, (id, rank)| {
                let x = &p.stocks[id];
                s.fact(format!("第 {rank} 名 {}", self.called(id)), format!("{} 元；一個月後 {}", x.price.map_or("—".into(), plan::price_text), plan::chance(x)), "")
            })
        };
        let half = ranked.len().min(5);
        let tail = &ranked[ranked.len().saturating_sub(5).max(half)..];
        let mean = ranked.iter().map(|x| x.1).sum::<usize>() as f64 / ranked.len().max(1) as f64;
        let about = if ranked.is_empty() { String::new() } else { format!("系統每天把 {} 檔股票一起排名，{name}有 {} 檔，平均第 {mean:.0} 名（正中間是第 {} 名）。", p.ranked, ranked.len(), p.ranked.div_ceil(2)) };
        let mut r = BrainReply::new("fact", head)
            .section(lines("", [about, format!("要買照看好名單，{} 開盤買；只挑一個產業，漲跌會比 10 檔分散開大。", plan::weekday(p.day))]))
            .section(table("這個產業裡排最前面的", &ranked[..half]))
            .section(table("排最後面的", tail))
            .suggest(&[ASK_TODAY, "做多名單", "做空名單"]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    fn index(&self, w: Index) -> Option<BrainReply> {
        let db = self.facts_db()?;
        let now = || -> Get<Option<(Section, String)>> {
            let d = db.days("TAIEX", 21)?;
            let (Some(a), Some(b)) = (d.first(), d.get(1)) else { return Ok(None) };
            let r = a.close / b.close - 1.0;
            let head = format!("加權指數 {} 收 {} 點，比前一天{}（{} {} 點）", md_of(&a.date), thousands(a.close.round() as i64), said(r), if r >= 0.0 { "漲" } else { "跌" }, thousands((a.close - b.close).abs().round() as i64));
            let mut s = Section::new("同一天");
            if let Some(m) = db.movers(true, 1)? {
                s = s.fact("個股", m.count, "");
            }
            let flow = |who: &str| -> Get<Option<f64>> {
                let v = |side: &str| db.con.query_row("SELECT value FROM market_series WHERE series_id = ?1 AND date = ?2", params![format!("inst:{who}:{side}"), a.date], |r| r.get::<_, f64>(0)).optional();
                Ok(v("buy")?.zip(v("sell")?).map(|(b, s)| (b - s) / 1e8))
            };
            let word = |v: f64| format!("{} {:.0} 億元", if v >= 0.0 { "買超" } else { "賣超" }, v.abs());
            if let (Some(f), Some(t)) = (flow("Foreign_Investor")?, flow("Investment_Trust")?) {
                s = s.fact("外資、投信", format!("外資{}、投信{}", word(f), word(t)), "");
            }
            s = s.fact("成交金額", big(a.turnover), "");
            for n in [5usize, 20] {
                if let Some(o) = d.get(n) {
                    s = s.fact(format!("最近 {n} 個交易日"), said(a.close / o.close - 1.0), "");
                }
            }
            Ok(Some((s, head)))
        };
        let fail = |e: rusqlite::Error| eprintln!("查大盤失敗：{e}");
        let act = self.market_act();
        let mut r = match w {
            Index::Now => {
                let (s, head) = now().map_err(fail).ok()??;
                BrainReply::new("market", format!("{head}。")).section(s).section(act)
            }
            Index::Why => {
                let (s, head) = now().map_err(fail).ok()??;
                let mut r = BrainReply::new("market", format!("原因我不知道：系統只看數字，不猜為什麼。{head}。")).section(s);
                if let Some((us, _)) = db.us().map_err(fail).ok().flatten() {
                    r = r.section(us);
                }
                r.section(lines("", ["新聞寫的原因多半是事後找的。前一晚的美股，開盤那一刻就反映完了；拿它猜開盤以後往哪邊走，檢驗過不準。".to_string()])).section(act)
            }
            Index::Tomorrow => {
                let mut v = vec!["一天的漲跌和丟銅板差不多，系統不算；最短只算 5 個交易日後。".to_string()];
                v.extend(direction_headline(&self.tp, &self.n5).map(|h| format!("大盤方向機率{h}")));
                BrainReply::new("market", "明天會漲還是會跌，猜不準。").section(lines("", v)).section(act)
            }
            Index::Reach => {
                let (d, mv) = (db.days("TAIEX", 1).map_err(fail).ok()?, self.k.market_vol.as_ref()?);
                let a = d.first()?;
                let m = mv.pred_vol * (20.0f64 / 252.0).sqrt();
                let at = |x: f64| thousands((x / 100.0).round() as i64 * 100);
                let mut s = Section::new("接下來一個月");
                s = s.fact("大約上下", format!("{}（約 {} 點）", pct(m), thousands((a.close * m).round() as i64)), VERIFIED);
                s = s.line(mv.seen.as_ref().map_or("超出這個範圍很常見：2019 年起，一個月後落在範圍裡的只有一半左右。".to_string(), |x| format!("過去有多常對：{x}。")));
                BrainReply::new(
                    "market",
                    format!(
                        "會到幾點猜不準。一個月後大約上下 {}，也就是 {}～{} 點（{} 收 {} 點）；超出去也很常見。",
                        pct(m),
                        at(a.close * (1.0 - m)),
                        at(a.close * (1.0 + m)),
                        md_of(&a.date),
                        thousands(a.close.round() as i64)
                    ),
                )
                .section(s)
                .section(act)
            }
            Index::UsLink => {
                let mut r = BrainReply::new("market", "台股開盤常常跟著美股跳上跳下，但一開盤就反映完了；開盤以後往哪邊走，還是猜不準。").section(lines("", [
                    "檢驗過（2009 年起）：前一晚美股漲跌多少，和台股隔天開盤跳多少，關係很明顯；從開盤算起的 5 天，就看不出關係了。".to_string(),
                    "所以看到美股大漲、大跌，等台股開盤再跟著買賣，已經來不及了。".into(),
                ]));
                if let Some((us, _)) = db.us().map_err(fail).ok().flatten() {
                    r = r.section(us);
                }
                r.section(act)
            }
            Index::Us => {
                let (s, head) = db.us().map_err(fail).ok()??;
                BrainReply::new("market", format!("{head}。")).section(s).section(lines("", ["系統只預測台股，沒有美股的預測；大盤的機會已經把美股最近的漲跌算進去了。".to_string()]))
            }
        };
        r.as_of = Some(db.day.clone());
        Some(r.suggest(&["大盤現在怎樣", ASK_TODAY, "今天漲最多的股票"]))
    }
}

/// 一張排行
struct Board {
    /// 「12/24 漲最多」
    what: String,
    /// 從哪些股票裡排
    pool: String,
    /// （代號、排的那個數字、其他的）
    rows: Vec<(String, String, String)>,
    more: Vec<String>,
    /// 上漲、下跌各幾檔（只有漲跌排行有）
    count: String,
    day: String,
}

impl Db {
    /// 第 `n` 個交易日以前（加權指數的日曆）
    fn back(&self, n: usize) -> Get<Option<String>> {
        self.con.query_row("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' AND date < ?1 ORDER BY date DESC LIMIT 1 OFFSET ?2", params![self.day, n as i64 - 1], |r| r.get(0)).optional()
    }

    fn movers(&self, up: bool, n: usize) -> Get<Option<Board>> {
        let Some(from) = self.back(n)? else { return Ok(None) };
        // 除權息、減資、分割的那天要用參考價比
        let mut factor: HashMap<String, f64> = HashMap::new();
        for table in ["dividend_events", "corporate_actions"] {
            let mut s = self.con.prepare(&format!("SELECT stock_id, before_price, reference_price FROM {table} WHERE date > ?1 AND date <= ?2"))?;
            for row in s.query_map(params![from, self.day], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)))? {
                let (id, before, reference) = row?;
                if before > 0.0 && reference > 0.0 {
                    *factor.entry(id).or_insert(1.0) *= reference / before;
                }
            }
        }
        let mut s = self.con.prepare(
            "SELECT b.stock_id, b.close, b.turnover, (SELECT p.close FROM daily_bars p WHERE p.stock_id = b.stock_id AND p.date <= ?2 AND p.close > 0 ORDER BY p.date DESC LIMIT 1)
             FROM daily_bars b WHERE b.date = ?1 AND b.close > 0 AND b.stock_id GLOB '[1-9]*'",
        )?;
        let mut v: Vec<(String, f64, f64, f64)> = Vec::new();
        for row in s.query_map(params![self.day, from], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?, r.get::<_, Option<f64>>(3)?)))? {
            let (id, close, turnover, old) = row?;
            if let Some(old) = old {
                let r = close / (old * factor.get(&id).copied().unwrap_or(1.0)) - 1.0;
                v.push((id, r, close, turnover));
            }
        }
        if v.is_empty() {
            return Ok(None);
        }
        let (ups, downs) = (v.iter().filter(|x| x.1 > 0.0005).count(), v.iter().filter(|x| x.1 < -0.0005).count());
        let count = format!("上漲 {} 檔、下跌 {} 檔（全部 {} 檔上市上櫃）", thousands(ups as i64), thousands(downs as i64), thousands(v.len() as i64));
        // 漲停、跌停的很多：漲跌一樣的，成交金額大的在前
        let key = |r: f64| (r * 1000.0).round() as i64;
        v.sort_by(|a, b| if up { key(b.1).cmp(&key(a.1)) } else { key(a.1).cmp(&key(b.1)) }.then(b.3.total_cmp(&a.3)));
        let limit = v.iter().filter(|x| if up { key(x.1) >= 95 } else { key(x.1) <= -95 }).count();
        let when = if n == 1 { format!("{} ", md_of(&self.day)) } else { format!("最近 {n} 個交易日") };
        let mut more = vec![format!("{count}。")];
        if n == 1 && limit > 10 {
            more.push(format!("{}停或接近{}停的有 {limit} 檔，這裡先列成交金額大的。", if up { "漲" } else { "跌" }, if up { "漲" } else { "跌" }));
        }
        Ok(Some(Board {
            what: format!("{when}{}最多", if up { "漲" } else { "跌" }),
            pool: format!("全部上市上櫃 {} 檔裡", thousands(v.len() as i64)),
            rows: v.into_iter().take(30).map(|(id, r, close, t)| (id, said(r), format!("收 {} 元，成交 {}", plan::price_text(close), big(t)))).collect(),
            more,
            count,
            day: self.day.clone(),
        }))
    }

    fn busiest(&self, money: bool) -> Get<Option<Board>> {
        let col = if money { "turnover" } else { "volume" };
        let v: Vec<(String, f64, f64, f64)> = self
            .con
            .prepare(&format!("SELECT stock_id, close, volume, turnover FROM daily_bars WHERE date = ?1 AND close > 0 AND stock_id GLOB '[1-9]*' ORDER BY {col} DESC LIMIT 30"))?
            .query_map([&self.day], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<Get<_>>()?;
        Ok((!v.is_empty()).then(|| Board {
            what: format!("{} 成交{}最多", md_of(&self.day), if money { "金額" } else { "張數" }),
            pool: "全部上市上櫃，不含 ETF".into(),
            rows: v
                .into_iter()
                .map(|(id, close, vol, t)| {
                    let (lots, yuan) = (format!("{} 張", thousands((vol / 1000.0).round() as i64)), big(t));
                    let (a, b) = if money { (yuan, lots) } else { (lots, yuan) };
                    (id, a, format!("{b}，收 {} 元", plan::price_text(close)))
                })
                .collect(),
            more: Vec::new(),
            count: String::new(),
            day: self.day.clone(),
        }))
    }

    /// 法人買超（賣超）最多：照金額排（張數乘收盤價），不然都是低價股
    fn flows(&self, who: &[&str], buy: bool, n: usize, name: &str) -> Get<Option<Board>> {
        let Some(from) = self.back(n)? else { return Ok(None) };
        let list = who.iter().map(|w| format!("'{w}'")).collect::<Vec<_>>().join(",");
        let last: Option<String> = self.con.query_row("SELECT MAX(date) FROM stock_institutional WHERE stock_id = '2330'", [], |r| r.get(0))?;
        let Some(last) = last else { return Ok(None) };
        let mut v: Vec<(String, f64, f64)> = self
            .con
            .prepare(&format!(
                "SELECT i.stock_id, SUM(i.buy - i.sell) / 1000.0, (SELECT b.close FROM daily_bars b WHERE b.stock_id = i.stock_id AND b.date <= ?2 AND b.close > 0 ORDER BY b.date DESC LIMIT 1)
                 FROM stock_institutional i WHERE i.date > ?1 AND i.date <= ?2 AND i.investor IN ({list}) GROUP BY i.stock_id"
            ))?
            .query_map(params![from, last], |r| Ok((r.get(0)?, r.get(1)?, r.get::<_, Option<f64>>(2)?.unwrap_or(0.0))))?
            .collect::<Get<_>>()?;
        let pool = v.len();
        v.retain(|x| if buy { x.1 > 0.0 } else { x.1 < 0.0 });
        v.sort_by(|a, b| (b.1 * b.2).abs().total_cmp(&(a.1 * a.2).abs()));
        let when = if n == 1 { md_of(&last) } else { format!("最近 {n} 個交易日") };
        Ok((!v.is_empty()).then(|| Board {
            what: format!("{when} {name}{}最多", if buy { "買" } else { "賣" }),
            pool: format!("成交金額大的 {pool} 檔裡，照金額排"),
            rows: v.into_iter().take(30).map(|(id, lots, close)| (id, format!("約 {}", big(lots.abs() * 1000.0 * close)), net(lots))).collect(),
            more: Vec::new(),
            count: String::new(),
            day: last,
        }))
    }

    fn valued(&self, by: By, p: &Plan) -> Get<Option<Board>> {
        let v: Vec<(String, f64, f64, f64)> = self
            .con
            .prepare("SELECT stock_id, per, pbr, dividend_yield FROM stock_valuation WHERE date = (SELECT MAX(date) FROM stock_valuation WHERE stock_id = '2330')")?
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
            .collect::<Get<_>>()?;
        let mut v: Vec<_> = v.into_iter().filter(|x| p.stocks.get(&x.0).is_some_and(|s| s.rank.is_some())).collect();
        let pool = v.len();
        let key = |x: &(String, f64, f64, f64)| match by {
            By::LowPer | By::HighPer => x.1,
            By::LowPbr => x.2,
            _ => x.3,
        };
        v.retain(|x| key(x) > 0.0);
        if by == By::HighYield {
            let odd = self.reshaped()?;
            v.retain(|x| !odd.contains(&x.0));
        }
        v.sort_by(|a, b| if matches!(by, By::HighPer | By::HighYield) { key(b).total_cmp(&key(a)) } else { key(a).total_cmp(&key(b)) });
        let (what, note) = match by {
            By::LowPer => ("本益比最低", "本益比低常常是大家認為以後會賺比較少，不一定是便宜。賠錢的公司沒有本益比，不列。"),
            By::HighPer => ("本益比最高", "本益比高有的是大家認為以後會賺很多，有的是最近賺得特別少。賠錢的公司沒有本益比，不列。"),
            By::LowPbr => ("股價淨值比最低", "股價比公司的帳面價值低的，常常是賺錢的能力比較差，不一定是便宜。"),
            _ => (
                "殖利率最高",
                "照最近一年配的股利算，以後不一定配一樣多；除息那天股價會先扣掉股息。配的如果有一部分是股票（銀行股常見），官方也算進去。最近一年配了很多股票、分割或減資過的，數字不對，不列。",
            ),
        };
        let text = |x: &(String, f64, f64, f64)| match by {
            By::LowPer | By::HighPer => (format!("{:.1} 倍", x.1), format!("殖利率 {:.2}%", x.3)),
            By::LowPbr => (format!("{:.2} 倍", x.2), if x.1 > 0.0 { format!("本益比 {:.1} 倍", x.1) } else { "最近四季是賠錢的".into() }),
            _ => (format!("{:.2}%", x.3), if x.1 > 0.0 { format!("本益比 {:.1} 倍", x.1) } else { "最近四季是賠錢的".into() }),
        };
        Ok((!v.is_empty()).then(|| Board {
            what: what.into(),
            pool: format!("系統每天排名的 {pool} 檔裡"),
            rows: v.iter().take(30).map(|x| { let (a, b) = text(x); (x.0.clone(), a, b) }).collect(),
            more: vec![note.into(), "只照一個數字挑，不等於之後會漲；核心 AI 排名的時候，已經把它和其他六十幾個線索一起算了。".into()],
            count: String::new(),
            day: self.day.clone(),
        }))
    }

    fn sales(&self, up: bool, p: &Plan) -> Get<Option<Board>> {
        // 多數公司都公布了的最近一個月
        let Some((y, m)) = self
            .con
            .query_row("SELECT year, month FROM monthly_revenue WHERE published <= ?1 GROUP BY year, month HAVING COUNT(*) >= 100 ORDER BY year DESC, month DESC LIMIT 1", [&self.day], |r| {
                Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))
            })
            .optional()?
        else {
            return Ok(None);
        };
        let v: Vec<(String, f64, f64)> = self
            .con
            .prepare("SELECT a.stock_id, a.revenue, b.revenue FROM monthly_revenue a JOIN monthly_revenue b ON b.stock_id = a.stock_id AND b.year = a.year - 1 AND b.month = a.month WHERE a.year = ?1 AND a.month = ?2 AND b.revenue > 0")?
            .query_map(params![y, m], |r| Ok((r.get(0)?, r.get::<_, i64>(1)? as f64, r.get::<_, i64>(2)? as f64)))?
            .collect::<Get<_>>()?;
        let mut v: Vec<(String, f64, f64)> = v.into_iter().filter(|x| p.stocks.get(&x.0).is_some_and(|s| s.rank.is_some())).map(|(id, a, b)| (id, a / b - 1.0, a)).collect();
        let pool = v.len();
        v.retain(|x| if up { x.1 > 0.0 } else { x.1 < 0.0 });
        v.sort_by(|a, b| if up { b.1.total_cmp(&a.1) } else { a.1.total_cmp(&b.1) });
        Ok((!v.is_empty()).then(|| Board {
            what: format!("{m} 月營收比去年同月{}最多", if up { "多" } else { "少" }),
            pool: format!("系統每天排名、已經公布的 {pool} 檔裡"),
            rows: v.into_iter().take(30).map(|(id, r, now)| (id, more(r), format!("營收 {}", big(now)))).collect(),
            more: vec!["去年同月特別少的，比起來會特別多。".into(), "只照營收挑，不等於之後會漲；核心 AI 排名的時候，已經把它和其他六十幾個線索一起算了。".into()],
            count: String::new(),
            day: self.day.clone(),
        }))
    }

    /// 美股最近一天：（各個指數，一句話）
    fn us(&self) -> Get<Option<(Section, String)>> {
        let mut s = Section::new("");
        let (mut head, mut day) = (Vec::new(), String::new());
        for (key, name) in [("^GSPC", "標普 500"), ("^IXIC", "那斯達克"), ("^SOX", "費城半導體"), ("TSM", "台積電 ADR"), ("^VIX", "恐慌指數 VIX")] {
            let v: Vec<(String, f64)> = self
                .con
                .prepare_cached("SELECT date, value FROM market_series WHERE series_id = ?1 ORDER BY date DESC LIMIT 6")?
                .query_map([format!("us:{key}:Close")], |r| Ok((r.get(0)?, r.get(1)?)))?
                .collect::<Get<_>>()?;
            let (Some(a), Some(b)) = (v.first(), v.get(1)) else { continue };
            let level = if a.1 >= 1000.0 { thousands(a.1.round() as i64) } else { format!("{:.1}", a.1) };
            if key == "^VIX" {
                s = s.fact(name, format!("{level}（前一天 {:.1}；平常 15～20，越高代表大家越怕）", b.1), "");
                continue;
            }
            let week = v.get(5).map_or(String::new(), |o| format!("；最近 5 個交易日{}", said(a.1 / o.1 - 1.0)));
            s = s.fact(name, format!("{level}，{}{week}", said(a.1 / b.1 - 1.0)), "");
            if key != "TSM" {
                head.push(format!("{name}{}{}", if name.ends_with('0') { " " } else { "" }, said(a.1 / b.1 - 1.0)));
            }
            day.clone_from(&a.0);
        }
        s.title = format!("美股（美國 {} 收盤）", md_of(&day));
        Ok((!head.is_empty()).then(|| (s, format!("美股 {}：{}", md_of(&day), head.join("、")))))
    }
}

/// 股價高低、震得大不大：單子裡就有
fn planned(by: By, p: &Plan) -> Option<Board> {
    let width = |s: &plan::Stock| Some((s.low? / s.price?, s.high? / s.price?));
    let mut v: Vec<(&String, f64, &plan::Stock)> = p
        .stocks
        .iter()
        .filter(|(_, s)| s.rank.is_some())
        .filter_map(|(id, s)| {
            let k = match by {
                By::Dear | By::Cheap => s.price?,
                _ => width(s).map(|(lo, hi)| (hi / lo).ln())?,
            };
            Some((id, k, s))
        })
        .collect();
    v.sort_by(|a, b| if matches!(by, By::Dear | By::Wild) { b.1.total_cmp(&a.1) } else { a.1.total_cmp(&b.1) }.then(a.0.cmp(b.0)));
    let pool = v.len();
    let (what, note) = match by {
        By::Dear => ("股價最高", "股價高不代表貴，也不代表比較會漲；可以買零股，1 股也能買。"),
        By::Cheap => ("股價最低", "股價低不代表便宜，也不代表比較安全；股價高的可以買零股，1 股也能買。"),
        By::Calm => ("接下來一個月震得最小", "震得小的，大跌的機會比較小，大漲的機會也比較小；不是一定不會跌。"),
        _ => ("接下來一個月震得最大", "震得大的，大漲和大跌的機會都比較大；最多會賠掉買的錢。"),
    };
    let text = |s: &plan::Stock| {
        let price = s.price.map_or("—".into(), plan::price_text);
        match (by, width(s)) {
            (By::Calm | By::Wild, Some((lo, hi))) => (format!("10 次約 8 次在跌 {:.0}% 到漲 {:.0}% 之間", (1.0 - lo) * 100.0, (hi - 1.0) * 100.0), format!("現在 {price} 元")),
            _ => (format!("{price} 元"), format!("一個月後 {}", plan::chance(s))),
        }
    };
    (!v.is_empty()).then(|| Board {
        what: what.into(),
        pool: format!("系統每天排名的 {pool} 檔裡"),
        rows: v.iter().take(30).map(|(id, _, s)| { let (a, b) = text(s); ((*id).clone(), a, b) }).collect(),
        more: vec![note.into()],
        count: String::new(),
        day: p.as_of.to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::super::how::tests::{brain, text};
    use super::*;

    #[test]
    fn knows_which_fact_is_asked() {
        for (q, want) in [
            ("2330 現在多少錢", Some(What::Price)),
            ("台積電昨天收盤價", Some(What::Price)),
            ("2330 今天漲多少", Some(What::Change)),
            ("愛普最近漲跌", Some(What::Change)),
            ("2330 本益比", Some(What::Per)),
            ("2330 的 EPS 多少", Some(What::Eps)),
            ("外資有買愛普嗎", Some(What::Foreign)),
            ("愛普投信一直買超嗎", Some(What::Trust)),
            ("2330 目標價多少", Some(What::Reach)),
            ("2330 一個月後的股價", Some(What::Reach)),
            ("2330 下個月會到多少", Some(What::Reach)),
            ("2330 會漲多少", Some(What::Reach)),
            ("2330 明天會漲嗎", Some(What::Tomorrow)),
            ("2330 風險大嗎", Some(What::Risk)),
            ("3189 是什麼公司", Some(What::About)),
            ("2330 融資增加嗎", Some(What::Margin)),
            ("台積電有什麼新聞", Some(What::News)),
            ("2330 法說會是什麼時候", Some(What::News)),
            ("愛普今天為什麼跌", Some(What::Why)),
            ("為什麼看好 2330", None),
            ("2330 為什麼會漲", None),
            // 要不要買賣歸單子；機會歸原本的回答
            ("外資一直賣，2330 要賣嗎", None),
            ("2330 本益比 23 可以買嗎", None),
            ("2330 會漲嗎", None),
            ("2330 上漲的機會", None),
            ("2330 怎麼樣", None),
            ("2330 的權證多少錢", None),
        ] {
            assert_eq!(what(&normalize(q)), want, "{q}");
        }
    }

    #[test]
    fn knows_which_board_sector_or_price_is_asked() {
        for (q, want) in [
            ("今天漲最多的股票", Some(By::Up)),
            ("今天有哪些漲停的股票", Some(By::Up)),
            ("今天跌最多的是哪一檔", Some(By::Down)),
            ("成交量最大的股票", Some(By::Volume)),
            ("本益比最低的股票", Some(By::LowPer)),
            ("殖利率最高的前 5 檔", Some(By::HighYield)),
            ("外資在買什麼股票", Some(By::ForeignBuy)),
            ("投信賣最多的股票", Some(By::TrustSell)),
            ("營收成長最多的公司", Some(By::Sales)),
            ("最穩的股票", Some(By::Calm)),
            ("波動最大的股票", Some(By::Wild)),
            ("最便宜的股票", Some(By::Cheap)),
            ("一個月後會漲最多的股票", None),
            ("最便宜的權證", None),
            ("本益比是什麼意思", None),
            ("上漲機會最高的股票", None),
        ] {
            assert_eq!(board_of(&normalize(q)), want, "{q}");
        }
        let sector = |q: &str| sector_of(&normalize(q)).map(|k| SECTORS[k].0);
        assert_eq!(sector("半導體股有哪些可以買"), Some("半導體"));
        assert_eq!(sector("看好的有哪些半導體"), Some("半導體"));
        assert_eq!(sector("金融股會漲嗎"), Some("金融"));
        assert_eq!(sector("IC 設計有哪些股票"), Some("半導體"));
        assert_eq!((sector("半導體是什麼"), sector("我的電腦很慢"), sector("今天可以怎麼做")), (None, None, None));
        for (q, want) in [
            ("100 元以下可以買的", Some((0.0, 100.0))),
            ("50塊以內看好的股票", Some((0.0, 50.0))),
            ("股價 20 到 50 元的股票", Some((20.0, 50.0))),
            ("不到 100 元的股票", Some((0.0, 100.0))),
            ("超過 1000 元的股票", Some((1000.0, f64::INFINITY))),
            ("我有 10 萬元怎麼買", None),
            ("拿 5000 元買權證", None),
            ("15 天下跌前 10 名", None),
        ] {
            assert_eq!(price_range(&normalize(q)), want, "{q}");
        }
    }

    #[test]
    fn knows_what_is_asked_about_the_index() {
        for (q, want) in [
            ("大盤今天漲多少", Some(Index::Now)),
            ("台股昨天收盤", Some(Index::Now)),
            ("今天為什麼漲", Some(Index::Why)),
            ("大盤最近為什麼一直跌", Some(Index::Why)),
            ("明天會漲嗎", Some(Index::Tomorrow)),
            ("大盤明天會怎樣", Some(Index::Tomorrow)),
            ("大盤一個月後到幾點", Some(Index::Reach)),
            ("台股會跌到幾點", Some(Index::Reach)),
            ("年底會到幾點", Some(Index::Reach)),
            ("美股昨天怎樣", Some(Index::Us)),
            // 原本就有的回答照舊
            ("大盤現在怎樣", None),
            ("大盤會漲還是會跌", None),
            ("12/17 不是漲嗎，為什麼是綠燈", None),
            ("會大跌嗎", None),
            ("為什麼都沒有綠燈", None),
            ("明天要買什麼股票", None),
            ("大盤跌了要賣嗎", None),
        ] {
            assert_eq!(index_of(&normalize(q)), want, "{q}");
        }
    }

    /// 一個小資料庫：2317 三天（第三天除息）、2330 兩天
    fn shop() -> (Brain, PathBuf) {
        let dir = std::env::temp_dir().join(format!("fincial-facts-{}-{:?}", std::process::id(), std::thread::current().id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let con = Connection::open(dir.join("fincial.db")).unwrap();
        con.execute_batch(
            "CREATE TABLE daily_bars (stock_id TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume INTEGER, turnover INTEGER, trades INTEGER, PRIMARY KEY (stock_id, date));
             CREATE TABLE dividend_events (stock_id TEXT, date TEXT, before_price REAL, reference_price REAL, amount REAL, kind TEXT);
             CREATE TABLE corporate_actions (stock_id TEXT, date TEXT, kind TEXT, before_price REAL, reference_price REAL, note TEXT);
             CREATE TABLE stock_valuation (stock_id TEXT, date TEXT, per REAL, pbr REAL, dividend_yield REAL);
             CREATE TABLE monthly_revenue (stock_id TEXT, year INTEGER, month INTEGER, revenue INTEGER, published TEXT);
             CREATE TABLE stock_institutional (stock_id TEXT, date TEXT, investor TEXT, buy INTEGER, sell INTEGER);
             CREATE TABLE stock_margin (stock_id TEXT, date TEXT, margin_balance INTEGER, short_balance INTEGER);
             CREATE TABLE stock_series (stock_id TEXT, series TEXT, date TEXT, available TEXT, value REAL);
             CREATE TABLE security_industries (stock_id TEXT, industry TEXT);
             CREATE TABLE market_series (series_id TEXT, date TEXT, value REAL);
             INSERT INTO daily_bars VALUES
               ('TAIEX','2026-12-22',0,0,0,20000,1,1,1),('TAIEX','2026-12-23',0,0,0,19000,1,1,1),('TAIEX','2026-12-24',0,0,0,19380,1,300000000000,1),
               ('2317','2026-12-22',0,0,0,100,1000000,100000000,1),('2317','2026-12-23',0,0,0,100,3000000,300000000,1),('2317','2026-12-24',0,0,0,95,2000000,190000000,1),
               ('2330','2026-12-23',0,0,0,1000,5000000,5000000000,1),('2330','2026-12-24',0,0,0,1100,6000000,6600000000,1),
               ('9999','2026-12-23',0,0,0,10,1000,10000,1),('9999','2026-12-24',0,0,0,0,0,0,0);
             INSERT INTO dividend_events VALUES ('2317','2026-12-24',100,90,10,'息');
             INSERT INTO stock_valuation VALUES ('2317','2026-12-24',12.34,3.2,4.5),('2330','2026-12-24',0,7.0,1.2);
             INSERT INTO monthly_revenue VALUES ('2317',2026,11,12000000000,'2026-12-10'),('2317',2026,10,10000000000,'2026-11-10'),('2317',2025,11,15000000000,'2025-12-10');
             INSERT INTO stock_institutional VALUES ('2317','2026-12-23','Foreign_Investor',5000000,1000000),('2317','2026-12-24','Foreign_Investor',1000000,3000000),('2317','2026-12-24','Foreign_Dealer_Self',0,0);
             INSERT INTO stock_series VALUES ('2317','fs:EPS','2026-09-30','2026-11-15',-1.5);
             INSERT INTO security_industries VALUES ('2317','半導體業'),('2330','半導體業');
             INSERT INTO market_series VALUES ('us:^GSPC:Close','2026-12-23',7000),('us:^GSPC:Close','2026-12-24',7070);",
        )
        .unwrap();
        let mut b = brain();
        b.dir = Some(dir.clone());
        (b, dir)
    }

    #[test]
    fn answers_a_fact_first_and_says_the_date() {
        let (b, dir) = shop();
        let say = |q: &str| b.ask(q, &BrainCtx::default());
        // 除息那天：從 90 元漲到 95 元，不是從 100 元跌下來
        let r = say("2317 今天漲多少");
        assert!(r.headline.contains("12/24 漲 5.6%（漲 5 元），收 95 元"), "{}", r.headline);
        assert!(say("2317 現在多少錢").headline.contains("12/24 收盤 95 元，比前一天漲 5.6%"), "{}", say("2317 現在多少錢").headline);
        assert!(say("2317 本益比").headline.contains("本益比 12.3 倍（12/24）"));
        assert!(say("2330 本益比").headline.contains("最近四季是賠錢的"));
        let v = say("2317 營收").headline;
        assert!(v.contains("11 月營收 120 億元，比去年同月少 20.0%、比上個月多 20.0%"), "{v}");
        let v = say("外資有買 2317 嗎").headline;
        assert!(v.contains("外資 12/24 賣超 2,000 張；最近 5 個交易日合計買超 2,000 張"), "{v}");
        assert!(say("2317 每股盈餘").headline.contains("2026 年第 3 季每股賠 1.50 元"));
        assert!(say("2317 最近配息").headline.contains("除息，每股 10 元"));
        // 問的那件事放第一句，已經發生的和接下來的分開
        let all = text(&r);
        assert!(all.contains("其他數字（已經發生的）") && !r.sections.iter().any(|s| s.title.contains("已經發生") && s.facts.iter().any(|f| f.value.contains("機會"))), "{all}");
        // 新聞：還沒有收過的說沒有，收過的列標題
        assert!(say("2317 有什麼新聞").headline.contains("沒有收到它的新聞和公告"), "{}", say("2317 有什麼新聞").headline);
        let r = say("2317 今天為什麼漲");
        assert!(r.headline.starts_with("2317 鴻海：不知道原因，系統只看數字、不猜為什麼。12/24 漲 5.6%"), "{}", r.headline);
        // 沒有的就說沒有
        assert!(say("2330 營收").headline.contains("資料庫裡沒有它的營收"), "{}", say("2330 營收").headline);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn ranks_what_already_happened() {
        let (b, dir) = shop();
        let r = b.ask("今天漲最多的股票", &BrainCtx::default());
        assert!(r.headline.starts_with("12/24 漲最多的：2330"), "{}", r.headline);
        let all = text(&r);
        assert!(all.contains("上漲 2 檔、下跌 0 檔（全部 2 檔上市上櫃）"), "沒有成交的不算：{all}");
        assert!(all.contains("不代表接下來會漲或會跌"));
        let r = b.ask("大盤今天漲多少", &BrainCtx::default());
        assert!(r.headline.contains("加權指數 12/24 收 19,380 點，比前一天漲 2.0%（漲 380 點）"), "{}", r.headline);
        let r = b.ask("美股昨天怎樣", &BrainCtx::default());
        assert!(r.headline.starts_with("美股 12/24：標普 500 漲 1.0%"), "{}", r.headline);
        let r = b.ask("今天為什麼漲", &BrainCtx::default());
        assert!(r.headline.starts_with("原因我不知道"), "{}", r.headline);
        let r = b.ask("美股大跌台股會跟著跌嗎", &BrainCtx::default());
        assert!(r.headline.starts_with("台股開盤常常跟著美股") && text(&r).contains("標普 500"), "{}", text(&r));
        std::fs::remove_dir_all(dir).unwrap();
        // 沒有資料庫：照原本的回答，不會出錯
        assert_ne!(brain().ask("今天漲最多的股票", &BrainCtx::default()).kind, "fact");
    }
}

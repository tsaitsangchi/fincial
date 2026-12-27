//! 權證組合（ml/warrants.py 的 Rust 版，2026-12-15 起；使用者要求「權證這一步改成 Rust」）：
//! - 跨式／勒式：同一標的的認購＋認售（張數比讓 Delta 中性），每檔標的取可行機率最高的一組，前 10 名做紙上交易；
//! - 方向型：操作建議的做多、做空就是這份名單。2026-12-22 起由核心 AI 挑（看好 10 檔買認購、不看好 10 檔買認售，
//!   crate::stockrank::live）；排名太舊或沒有時照以前的挑法（紅色系燈號買認購、綠色系燈號買認售）。另外有每檔股票自己的認購、認售前 5 名；
//! - 每個標的還在交易的全部權證和第一個不符合的條件（頁面的權證清單、查權證）。
//!
//! 寫資料庫旁的 warrants_top.json、warrants_by_stock.json。抓資料（證交所、櫃買中心）在 fincial-data 的 twse.rs，
//! 整個流程在 CLI 的 `fincial warrants`；這裡是解析和計算。上櫃權證的買賣價是真的收盤報價，上市的 2026-12-28 起是估的（estimate.rs）。和 Python 版的算法一模一樣（同樣的暫存算出同樣的名單和機率）：
//! 亂數、numpy 的加總順序、OpenBLAS 矩陣乘法的加總順序都照做；只有某一邊只有一檔權證時 numpy 改用另一種乘法（gemv），
//! 那些數字的最後幾位小數可能不同。

pub mod blas;
pub mod bs;
pub mod dist;
pub mod estimate;
pub mod frac;
pub mod job;
pub mod lists;
pub mod official;
pub mod paper;
pub mod score;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use crate::stockrank::live::{Ranking, MAX_AGE};
use crate::stockturn::json::{jo, J};

/// 持有交易日數（使用者 2026-12-04 要求從 20 改成 15）
pub const H: usize = 15;
/// 不計手續費（使用者決定）；扣賣出交易稅，並以賣價買進、買價賣出
pub const FEE: f64 = 0.0;
pub const TAX: f64 = 0.001;
pub const MIN_DAYS: i64 = 40;
pub const MAX_MONEY: f64 = 0.25;
pub const MAX_SPREAD: f64 = 0.05;
/// 最近一個交易日的成交張數至少這麼多（上櫃是當天；上市的隔天早上才公布，看前一個交易日）
pub const MIN_VOLUME: f64 = 10.0;
pub const VOL_BAND: f64 = 0.05;
pub const TOP: usize = 10;
pub const OK: &str = "ok";
/// 每檔權證記第一個不符合的條件（照這個順序檢查）；頁面也照這個順序分組
pub const REASON_KEYS: [&str; 14] =
    [OK, "listing", "kind", "days", "data", "money", "unknown", "quote", "spread", "volume", "cheap", "unsteady", "iv", "other"];

pub const OUT: &str = "warrants_top.json";
pub const LIST_OUT: &str = "warrants_by_stock.json";
/// 上次的候選和報價（--cached 沿用）
pub const CACHE: &str = "warrants_candidates.json";
/// 每檔權證最近一天的成交（上櫃的加上買賣價）
pub const OFF_CACHE: &str = "warrants_official.json";

pub fn reasons_json() -> J {
    jo! {
        OK => "符合條件",
        "listing" => "還沒開始交易（剛發行：資料日期那天的官方收盤資料還沒有它）",
        "kind" => "牛熊證等其他類型（有上下限價格，算法不同，不評估）",
        "days" => format!("快到期（離最後交易日不到 {MIN_DAYS} 天）"),
        "data" => "資料不完整（沒有股價或履約價）",
        "money" => "履約價離現在的股價太遠（超過 25%）",
        "unknown" => "最近沒有人買賣，估不出價格",
        "quote" => "沒有買價或賣價",
        "spread" => "買價和賣價差太多（超過 5%）",
        "volume" => "太少人買賣（最近一個交易日不到 10 張）",
        "cheap" => "太便宜（估計不到 0.2 元，差一個跳動單位就差很多）",
        "unsteady" => "這家券商收盤時常常沒有好好掛價（買賣價差太多，或只掛一邊）",
        "iv" => "算不出價格合不合理",
        "other" => "標的不在名單範圍（只列出成交資料，不算可行機率）",
    }
}

fn nan() -> f64 {
    f64::NAN
}

/// 暫存裡的小數：NaN 寫成 null，讀回 NaN
mod nan_null {
    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S: Serializer>(x: &f64, s: S) -> Result<S::Ok, S::Error> {
        if x.is_finite() { s.serialize_f64(*x) } else { s.serialize_none() }
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        Ok(Option::<f64>::deserialize(d)?.unwrap_or(f64::NAN))
    }
}

/// 一檔權證：官方基本資料（代號、名稱、類型、類別、備註、標的、履約價、行使比例、最後交易日），
/// 加上標的代號、股價、價內外、報價、離到期的年數、隱含波動率，和第一個不符合的條件。沒有的數字是 NaN
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Warrant {
    pub code: String,
    pub name: String,
    /// 認購／認售
    pub kind: String,
    pub call: bool,
    /// 類別（一般型、重設型…）
    pub category: String,
    /// 備註
    pub note: String,
    /// 標的證券/指數（官方寫的名稱）
    pub underlying: String,
    /// tse 上市／otc 上櫃
    pub ex: String,
    pub stock_id: Option<String>,
    #[serde(with = "nan_null", default = "nan")]
    pub k: f64,
    /// 每一單位權證換幾股
    #[serde(with = "nan_null", default = "nan")]
    pub ratio: f64,
    pub last_day: NaiveDate,
    #[serde(with = "nan_null", default = "nan")]
    pub s: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub money: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub bid: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub ask: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub last: f64,
    /// 買價、賣價是估的（上市權證，2026-12-28 起）
    #[serde(default)]
    pub est: bool,
    /// 最近一個交易日成交幾張
    #[serde(with = "nan_null", default = "nan")]
    pub volume: f64,
    /// 離最後交易日的年數（天數 ÷ 365）
    #[serde(with = "nan_null", default = "nan")]
    pub t: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub iv_bid: f64,
    #[serde(with = "nan_null", default = "nan")]
    pub iv_ask: f64,
    /// 最近的成交價：上櫃是收盤價，上市是最近一天的成交均價（只給清單用，不存暫存）
    #[serde(skip, default = "nan")]
    pub close: f64,
    #[serde(default)]
    pub in_model: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

impl Default for Warrant {
    fn default() -> Self {
        Warrant {
            code: String::new(),
            name: String::new(),
            kind: String::new(),
            call: false,
            category: String::new(),
            note: String::new(),
            underlying: String::new(),
            ex: String::new(),
            stock_id: None,
            k: f64::NAN,
            ratio: f64::NAN,
            last_day: NaiveDate::MIN,
            s: f64::NAN,
            money: f64::NAN,
            bid: f64::NAN,
            ask: f64::NAN,
            last: f64::NAN,
            est: false,
            volume: f64::NAN,
            t: f64::NAN,
            iv_bid: f64::NAN,
            iv_ask: f64::NAN,
            close: f64::NAN,
            in_model: false,
            reason: None,
        }
    }
}

/// 一檔權證最近一天的成交。上櫃：櫃買中心的權證收盤行情，和上櫃收盤行情的最後買賣價；上市：前一個交易日的張數和成交均價
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Off {
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub volume: Option<f64>,
    pub close: Option<f64>,
}

/// 上次的候選和報價
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Candidates {
    /// 報價日期（YYYYMMDD）
    pub quote_date: Option<String>,
    /// 標的的價格
    pub spot: BTreeMap<String, f64>,
    /// 風險模型的預測波動（照 Python dict 的順序：最會漲跌的分組遇到一樣的波動時照這個順序）
    pub vol: Vec<(String, f64)>,
    /// 名單範圍裡、不在選股範圍的（2026-12-23 起；crate::stockrank::live::RANGE_SCOPE）：只給看好、不看好名單和每檔股票的權證用，
    /// 權證組合照舊只從選股範圍挑
    #[serde(default)]
    pub range_vol: Vec<(String, f64)>,
    /// 上市權證的估計價：成交是哪一天的、和後來公布的成交差多少
    #[serde(default)]
    pub estimate: estimate::Info,
    pub allw: Vec<Warrant>,
}

/// 每檔權證最近一天的成交（暫存）
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Official {
    /// 報價日期（YYYYMMDD）
    pub date: String,
    pub off: BTreeMap<String, Off>,
    /// 上櫃權證這次有沒有抓到
    pub otc: Option<bool>,
}

pub fn read_candidates(dir: &Path) -> Result<Option<Candidates>> {
    let p = dir.join(CACHE);
    if !p.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&p).with_context(|| format!("讀不到 {}", p.display()))?;
    Ok(Some(serde_json::from_str(&text).with_context(|| format!("{} 讀不懂", p.display()))?))
}

pub fn write_candidates(dir: &Path, c: &Candidates) -> Result<()> {
    let p = dir.join(CACHE);
    std::fs::write(&p, serde_json::to_string(c)?).with_context(|| format!("寫不進 {}", p.display()))
}

/// 上次存的官方收盤資料（同一個報價日期才用）
pub fn read_official(dir: &Path, quote_date: &str) -> Result<Option<Official>> {
    let p = dir.join(OFF_CACHE);
    if !p.exists() {
        return Ok(None);
    }
    let text = std::fs::read_to_string(&p).with_context(|| format!("讀不到 {}", p.display()))?;
    let o: Official = serde_json::from_str(&text).with_context(|| format!("{} 讀不懂", p.display()))?;
    Ok((o.date == quote_date).then_some(o))
}

pub fn write_official(dir: &Path, o: &Official) -> Result<()> {
    let p = dir.join(OFF_CACHE);
    std::fs::write(&p, serde_json::to_string(o)?).with_context(|| format!("寫不進 {}", p.display()))
}

/// 代號 → 名稱（上市、上櫃；同名的新舊代號各自保留）
pub fn stock_names(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut st = conn.prepare("SELECT stock_id, name FROM securities WHERE market IN ('twse', 'tpex')")?;
    let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?;
    Ok(rows.collect::<Result<_, _>>()?)
}

/// YYYYMMDD → YYYY-MM-DD
pub fn dashed(quote_date: &str) -> String {
    if quote_date.len() == 8 {
        format!("{}-{}-{}", &quote_date[..4], &quote_date[4..6], &quote_date[6..])
    } else {
        quote_date.to_string()
    }
}

/// 算機率只用有預測波動、符合條件的權證：跨式從選股範圍挑，方向型、每檔股票的前 5 名加上名單範圍的；
/// 每檔股票的全部權證和原因另外整理（頁面的權證清單）。
/// `dir`：讀 stock_turning.json、寫 warrants_by_stock.json 的資料夾。回傳 warrants_top.json 的內容（還沒有紙上交易的摘要）
pub fn finish(
    conn: &Connection,
    dir: &Path,
    cand: &Candidates,
    names: &HashMap<String, String>,
    off: Option<&Official>,
    lines: &mut Vec<String>,
) -> Result<J> {
    let w: Vec<&Warrant> = cand.allw.iter().filter(|r| r.in_model && r.reason.as_deref() == Some(OK)).collect();
    let vol_of: HashMap<String, f64> = cand.range_vol.iter().chain(&cand.vol).cloned().collect();
    let mut today_vol: Vec<(String, f64)> = Vec::new();
    for r in &w {
        if let Some(s) = &r.stock_id
            && !today_vol.iter().any(|(x, _)| x == s)
        {
            let v = *vol_of.get(s).with_context(|| format!("{s} 沒有預測波動"))?;
            today_vol.push((s.clone(), v));
        }
    }
    let dists = dist::build(conn, &today_vol)?;
    let groups = score::by_stock(&w);
    let inside: Vec<&Warrant> = w.iter().copied().filter(|r| r.stock_id.as_ref().is_some_and(|s| cand.vol.iter().any(|(v, _)| v == s))).collect();
    let best = score::pairs(&score::by_stock(&inside), &dists, &vol_of);
    let ctx = score::ScoreCtx { dists: &dists, vol: &cand.vol, vol_of: &vol_of, spot: &cand.spot, names };
    let as_of = cand.quote_date.as_deref().map(dashed);
    let mut out = score::score_json(&ctx, &best, inside.len(), as_of, lines);
    // 全部權證和原因（還沒開始交易的另外標）：頁面的權證清單、名單上沒有符合條件權證的股票要說為什麼
    let list = match off {
        Some(o) if !o.off.is_empty() => {
            let mut v = cand.allw.clone();
            lists::fill_official(&mut v, &o.off);
            lists::mark_listing(&mut v, &o.off);
            v
        }
        _ => cand.allw.clone(),
    };
    let lights = score::read_lights(dir)?;
    let ranking = usable_ranking(conn, dir, lights.as_of.str().or(out.get("as_of").str()), lines);
    let mut directional = score::directional(&groups, &ctx, &lights, ranking.as_ref(), &list, lines);
    // 買不到認售權證的，寫出有沒有個股期貨；讀不到就不寫，名單不受影響
    let day = lights.as_of.str().or(out.get("as_of").str()).and_then(|d| d.parse().ok());
    match day.map(|d| crate::extra::open_read(dir).and_then(|c| crate::extra::traded_futures(&c, d))) {
        Some(Ok((day, traded))) if !traded.is_empty() => note_futures(&mut directional, day, &traded),
        Some(Err(e)) => lines.push(format!("  讀不到個股期貨（{e:#}），名單上不寫")),
        _ => {}
    }
    out.set("directional", directional);
    out.set("reasons", reasons_json());
    out.set("estimate", estimate::page(&cand.estimate));
    let as_of = out.get("as_of").clone();
    let (counts, done) = lists::stock_lists(&list, &as_of, names, &lights.chart, off.and_then(|o| o.otc), cand.estimate.traded_on, &dir.join(LIST_OUT))?;
    lines.push(done);
    out.set("by_stock", counts);
    Ok(out)
}

/// 不看好名單上沒有合用認售權證的：在原因後面寫有沒有個股期貨、最近一天成交多少（`futures`：幾張股票的量，沒有是 null）。
/// 只是資訊：2026-12-24 的 10 檔都沒有合用的認售權證，其中 4 檔有個股期貨（docs/SHORTCOMINGS.md）
fn note_futures(directional: &mut J, day: NaiveDate, traded: &HashMap<String, f64>) {
    for key in ["top", "kept"] {
        let Some(J::Arr(v)) = directional.get_mut(key) else { continue };
        for x in v.iter_mut().filter(|x| x.get("leg").is_null() && x.get("side").str() == Some("看空") && x.get("why").str().is_some()) {
            let lots = traded.get(x.get("stock_id").str().unwrap_or("")).map(|v| v.round());
            let more = match lots {
                Some(n) if n >= 1.0 => format!("有個股期貨，{}/{} 成交的量等於 {} 張股票", day.month(), day.day(), commas(n as usize)),
                Some(_) => format!("有個股期貨，但 {}/{} 沒有成交", day.month(), day.day()),
                None => "也沒有個股期貨".into(),
            };
            let why = format!("{}；{more}", x.get("why").str().unwrap_or(""));
            x.set("why", why);
            x.set("futures", lots);
        }
    }
}

/// 核心 AI 今天的排名；沒有、讀不懂或太舊時是 None（名單照以前的挑法，不要因為這一步讓整個權證步驟失敗）
fn usable_ranking(conn: &Connection, dir: &Path, day: Option<&str>, lines: &mut Vec<String>) -> Option<Ranking> {
    let got = Ranking::read(dir).and_then(|r| match (r, day.and_then(|d| d.parse().ok())) {
        (Some(r), Some(d)) => Ok(r.usable_on(conn, d)?.then_some(r).ok_or_else(|| format!("排名不是最近 {MAX_AGE} 個交易日的（燈號是 {d} 的）"))),
        (None, _) => Ok(Err("還沒有排名".to_string())),
        (_, None) => Ok(Err("不知道今天是哪一天的資料".to_string())),
    });
    let why = match got {
        Ok(Ok(r)) => return Some(r),
        Ok(Err(why)) => why,
        Err(e) => format!("{e:#}"),
    };
    lines.push(format!("  核心 AI 的名單這次不能用（{why}），先照以前的挑法（燈號和一個月的機會）"));
    None
}

/// --cached：沿用上次抓的報價重算機率（不連線、不更新紙上交易）
pub fn run_cached(db: &Path, dir: &Path, lines: &mut Vec<String>) -> Result<Option<J>> {
    let Some(cand) = read_candidates(dir)? else { return Ok(None) };
    let conn = Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let names = stock_names(&conn)?;
    let mut rng = crate::stockturn::nprng::Pcg64::new(0);
    let paper = paper::paper_summary(&conn, &mut rng)?;
    let dir_paper = paper::dir_paper_summary(&conn, &mut rng)?;
    let off = match &cand.quote_date {
        Some(q) => read_official(dir, q)?,
        None => None,
    };
    let mut out = finish(&conn, dir, &cand, &names, off.as_ref(), lines)?;
    out.set("paper", paper);
    out.set("directional_paper", dir_paper);
    write_out(dir, &out)?;
    Ok(Some(out))
}

pub fn write_out(dir: &Path, out: &J) -> Result<()> {
    let p = dir.join(OUT);
    std::fs::write(&p, out.pretty()).with_context(|| format!("寫不進 {}", p.display()))
}

/// 千分位（1234 → 1,234），和 Python 的 {:,} 相同
pub fn commas(n: usize) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reason_order_matches_the_page() {
        let r = reasons_json();
        let keys: Vec<&str> = r.entries().iter().map(|(k, _)| k.as_str()).collect();
        assert_eq!(keys, REASON_KEYS);
        assert_eq!(r.get("days").str(), Some("快到期（離最後交易日不到 40 天）"));
    }

    #[test]
    fn warrant_cache_keeps_nan() {
        let w = Warrant { code: "030001".into(), k: 85.0, last_day: NaiveDate::from_ymd_opt(2027, 3, 1).unwrap(), ..Warrant::default() };
        let back: Warrant = serde_json::from_str(&serde_json::to_string(&w).unwrap()).unwrap();
        assert_eq!(back.k, 85.0);
        assert!(back.bid.is_nan() && back.close.is_nan());
        assert_eq!(back.last_day, w.last_day);
    }

    #[test]
    fn stocks_without_puts_say_whether_futures_exist() {
        let one = |id: &str, side: &str, leg: J| jo! {"stock_id" => id, "side" => side, "leg" => leg, "why" => "市場上沒有這檔的權證"};
        let mut d = jo! {
            "top" => J::Arr(vec![one("3529", "看空", J::Null), one("8033", "看空", J::Null), one("2347", "看空", J::Null), one("3189", "看多", J::Null), one("1519", "看空", jo! {"code" => "03"})]),
            "kept" => J::Arr(vec![one("5269", "看空", J::Null)])
        };
        let traded: HashMap<String, f64> = [("3529", 1831.4), ("2347", 0.0), ("3189", 9.0), ("1519", 9.0), ("5269", 815.0)].map(|(k, v)| (k.to_string(), v)).into();
        note_futures(&mut d, NaiveDate::from_ymd_opt(2026, 12, 24).unwrap(), &traded);
        let why = |k: &str, i: usize| d.get(k).arr()[i].get("why").str().unwrap().to_string();
        assert_eq!(why("top", 0), "市場上沒有這檔的權證；有個股期貨，12/24 成交的量等於 1,831 張股票");
        assert_eq!(why("top", 1), "市場上沒有這檔的權證；也沒有個股期貨");
        assert_eq!(why("top", 2), "市場上沒有這檔的權證；有個股期貨，但 12/24 沒有成交");
        assert_eq!((why("top", 3), why("top", 4)), ("市場上沒有這檔的權證".into(), "市場上沒有這檔的權證".into()), "看好的、有權證的不寫");
        assert_eq!(why("kept", 0), "市場上沒有這檔的權證；有個股期貨，12/24 成交的量等於 815 張股票");
        assert_eq!((d.get("top").arr()[0].get("futures").f64(), d.get("top").arr()[1].get("futures").is_null()), (Some(1831.0), true));
    }

    #[test]
    fn thousands() {
        assert_eq!(commas(5), "5");
        assert_eq!(commas(1234), "1,234");
        assert_eq!(commas(54370), "54,370");
        assert_eq!(commas(1234567), "1,234,567");
    }
}

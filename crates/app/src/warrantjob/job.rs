//! 每天的流程（ml/warrants.py 的 main）：抓權證基本資料和上櫃權證的收盤報價，估上市權證的買賣價，篩選、算機率，
//! 記報價和紙上交易，寫 warrants_top.json、warrants_by_stock.json 和暫存。抓資料由 `Source` 提供（CLI 用 fincial-data 的 twse.rs）。
//!
//! 上市權證的買賣價 2026-12-28 起是估的（estimate.rs）：以前讀的證交所網站即時報價、每日收盤行情，沒有授權給程式用。
//! 另一種：沿用暫存重算（--cached，在 mod.rs）。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::{Days, NaiveDate};
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde_json::Value;

use super::bs::implied;
use super::estimate::{self, Book};
use super::lists::{self, data_reason, early_reason, liquidity_reason, list_only, moneyness};
use super::official;
use super::paper::{self, Quote};
use super::score::read_lights;
use super::{Candidates, MAX_MONEY, MAX_SPREAD, MIN_DAYS, MIN_VOLUME, OK, OUT, Off, Official, Warrant, commas, dashed, finish, read_candidates, stock_names, write_candidates, write_official, write_out};
use crate::extra::parse::{WarrantDay, warrants_day};
use crate::extra::{self, snaps};
use crate::stockrank::live::RANGE_SCOPE;
use crate::stockturn::nprng::Pcg64;

/// 證交所、櫃買中心的資料（失敗時回傳說明）。只有授權給程式用的表
#[allow(async_fn_in_trait)]
pub trait Source {
    /// 權證基本資料（ex：tse 上市、otc 上櫃）
    async fn basic(&self, ex: &str) -> Result<Vec<Value>, String>;
    /// 上櫃權證發行基本資料（標的代號）
    async fn tpex_issue(&self) -> Result<Vec<Value>, String>;
    /// 上櫃權證收盤行情日報表（張數、收盤價）
    async fn tpex_daily(&self) -> Result<Vec<Value>, String>;
    /// 上櫃收盤行情（最後買價、賣價）
    async fn tpex_close(&self) -> Result<Vec<Value>, String>;
    /// 上市股票、ETF 那天的收盤價（date：YYYY-MM-DD）
    async fn closes(&self, date: &str) -> Result<HashMap<String, f64>, String>;
}

/// 公開介面的上市權證每日成交，在 extra.db 的名字（fincial_data::extra::WARRANTS_DAY）
pub const TRADES: &str = "上市權證每日成交";
/// 往前讀幾天的成交表（估價最多用 40 個交易日）
const TRADE_DAYS: u64 = 75;
/// 官方的基本資料少於這麼多檔就是壞了（2026-12-26：上市五萬、上櫃一萬多）
const WHOLE: usize = 1000;
/// 抓不到時最多沿用幾天前存的（只差這幾天新發行的，和除權息調整的履約價）
const OLD_BASIC: i64 = 14;

pub struct Opts {
    /// 讀 stock_turning.json、extra.db，寫結果和暫存的資料夾（每天的流程用資料庫旁的 data/）
    pub dir: PathBuf,
    /// 不寫資料庫（報價、紙上交易只算不記）
    pub dry_run: bool,
    pub today: NaiveDate,
}

/// 上次存的權證基本資料（價格、原因那些都拿掉）和那是哪一天的；太舊的不用
fn saved_basic(dir: &Path, ex: &str, today: NaiveDate) -> Result<Option<(NaiveDate, Vec<Warrant>)>> {
    let Some(c) = read_candidates(dir)? else { return Ok(None) };
    let Some(day) = c.quote_date.as_deref().and_then(|d| dashed(d).parse::<NaiveDate>().ok()) else { return Ok(None) };
    let keep = |w: Warrant| Warrant {
        code: w.code,
        name: w.name,
        kind: w.kind,
        call: w.call,
        category: w.category,
        note: w.note,
        underlying: w.underlying,
        ex: w.ex,
        k: w.k,
        ratio: w.ratio,
        last_day: w.last_day,
        ..Warrant::default()
    };
    let rows: Vec<Warrant> = c.allw.into_iter().filter(|w| w.ex == ex).map(keep).collect();
    Ok(((today - day).num_days() <= OLD_BASIC && rows.len() >= WHOLE).then_some((day, rows)))
}

/// 上市、上櫃的權證基本資料，加上標的代號（上櫃的有官方代號，上市的用名稱對）。抓不到的那一邊沿用上次存的：
/// 看好、不看好名單是這一步寫的，不要因為一個網站連不上就整晚沒有新名單
async fn load_basic<S: Source>(src: &S, conn: &Connection, dir: &Path, today: NaiveDate, say: &mut dyn FnMut(&str)) -> Result<Vec<Warrant>> {
    let mut rows = Vec::new();
    for ex in ["tse", "otc"] {
        let got = src.basic(ex).await.and_then(|v| if v.len() < WHOLE { Err(format!("只有 {} 檔", v.len())) } else { Ok(v) });
        let got = got.and_then(|v| v.iter().map(|r| lists::from_basic(r, ex)).collect::<Result<Vec<_>>>().map_err(|e| format!("{e:#}")));
        match got {
            Ok(v) => rows.extend(v),
            Err(e) => {
                let (day, old) = saved_basic(dir, ex, today)?.with_context(|| format!("權證基本資料抓不到（{ex}）：{e}"))?;
                say(&format!("  權證基本資料抓不到（{ex}）：{e}；沿用 {day} 存的 {} 檔", commas(old.len())));
                rows.extend(old);
            }
        }
    }
    let issue = src.tpex_issue().await.unwrap_or_else(|e| {
        say(&format!("  上櫃權證的標的代號抓不到：{e}；這部分改用名稱對"));
        Vec::new()
    });
    lists::map_underlying(&mut rows, conn, &official::underlying_codes(&issue))?;
    let lost: BTreeSet<&str> = rows.iter().filter(|r| r.stock_id.is_none()).map(|r| lists::py_strip(&r.underlying)).collect();
    if !lost.is_empty() {
        say(&format!("  對不到標的代號的名稱 {} 種：{}", lost.len(), lost.into_iter().take(8).collect::<Vec<_>>().join("、")));
    }
    Ok(rows)
}

fn ro(db: &Path) -> Result<Connection> {
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_URI)
        .with_context(|| format!("無法開啟資料庫 {}", db.display()))
}

fn latest_vol(conn: &Connection, scope: &str) -> Result<Vec<(String, f64)>> {
    let pred_date: Option<String> = conn.query_row(
        "SELECT MAX(date) FROM risk_predictions WHERE scope = ?1 AND metric = 'pred_vol_20'",
        [scope],
        |r| r.get(0),
    )?;
    let Some(pd) = pred_date else { return Ok(Vec::new()) };
    let mut st = conn.prepare(
        "SELECT id, value FROM risk_predictions WHERE scope = ?1 AND metric = 'pred_vol_20' AND date = ?2 ORDER BY model_version, id",
    )?;
    // Python 的 dict：同一個代號後面的版本蓋過前面的，位置照第一次出現
    let mut vol: Vec<(String, f64)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for r in st.query_map([scope, &pd], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (id, v) = r?;
        let Some(v) = v else { continue };
        match at.get(&id) {
            Some(&i) => vol[i].1 = v,
            None => {
                at.insert(id.clone(), vol.len());
                vol.push((id, v));
            }
        }
    }
    Ok(vol)
}

fn opt(x: Option<f64>) -> f64 {
    x.unwrap_or(f64::NAN)
}

/// 公開介面每天早上公布的上市權證成交（`fincial extra late`、每晚的 `extra read` 存在 extra.db），由早到晚
fn trades(dir: &Path, on: NaiveDate, today: NaiveDate) -> Result<Vec<WarrantDay>> {
    let con = extra::open_read(dir)?;
    snaps::days(&con, TRADES, on - Days::new(TRADE_DAYS), today.max(on), warrants_day, |w| w.date)
}

/// 每天的流程（收盤後）
pub async fn run_live<S: Source>(src: &S, db: &Path, o: &Opts, say: &mut dyn FnMut(&str)) -> Result<()> {
    let conn = ro(db)?;
    let names = stock_names(&conn)?;
    let latest_uni: Option<String> = conn.query_row("SELECT MAX(rebalance_date) FROM universe", [], |r| r.get(0))?;
    let universe: HashSet<String> = {
        let mut st = conn.prepare("SELECT stock_id FROM universe WHERE rebalance_date = ?1 AND rank IS NOT NULL")?;
        st.query_map([&latest_uni], |r| r.get(0))?.collect::<Result<_, _>>()?
    };
    let vol = latest_vol(&conn, "stock")?;
    if vol.is_empty() {
        bail!("沒有風險模型的個股預測波動");
    }
    // 名單範圍裡、不在選股範圍的（每晚的 stock-rank 算好的）
    let range_vol: Vec<(String, f64)> = latest_vol(&conn, RANGE_SCOPE)?.into_iter().filter(|(s, _)| !universe.contains(s)).collect();
    // 全部照資料庫最新的那個交易日算；上櫃的報價要是同一天的
    let qd: String = conn
        .query_row("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'", [], |r| r.get::<_, Option<String>>(0))?
        .context("資料庫沒有加權指數")?;
    let on: NaiveDate = qd.parse().with_context(|| format!("看不懂的日期：{qd}"))?;

    let basic = load_basic(src, &conn, &o.dir, o.today, say).await?;
    let rw = if o.dry_run {
        None
    } else {
        let c = Connection::open(db).with_context(|| format!("無法開啟資料庫 {}", db.display()))?;
        c.busy_timeout(std::time::Duration::from_secs(120))?;
        paper::ensure_schema(&c)?;
        Some(c)
    };
    let read = rw.as_ref().unwrap_or(&conn);
    let open_codes = paper::open_codes(read)?;
    let held: Vec<Warrant> = basic.iter().filter(|r| open_codes.contains(&r.code)).cloned().collect();
    let today = o.today;
    let model_ids: HashSet<String> = vol.iter().filter(|(s, _)| universe.contains(s)).chain(&range_vol).map(|(s, _)| s.clone()).collect();
    let lights = read_lights(&o.dir)?;
    let chart: HashSet<String> = lights.chart.iter().cloned().collect();
    let in_scope = |r: &Warrant| r.stock_id.as_ref().is_some_and(|s| model_ids.contains(s) || chart.contains(s));
    let alive: Vec<&Warrant> = basic.iter().filter(|r| r.last_day >= today).collect();
    let mut allw: Vec<Warrant> = alive.iter().filter(|r| in_scope(r)).map(|r| (*r).clone()).collect();
    let mut others: Vec<Warrant> = alive.iter().filter(|r| !in_scope(r) && r.stock_id.is_some()).map(|r| (*r).clone()).collect();
    for r in &mut allw {
        r.in_model = r.stock_id.as_ref().is_some_and(|s| model_ids.contains(s));
        r.reason = early_reason(r, today).map(str::to_string);
    }
    // 標的的收盤價
    let mut spot: BTreeMap<String, f64> = BTreeMap::new();
    {
        let mut st = conn.prepare("SELECT close FROM daily_bars WHERE stock_id = ?1 ORDER BY date DESC LIMIT 1")?;
        for s in allw.iter().chain(&held).filter_map(|r| r.stock_id.as_ref()).collect::<BTreeSet<_>>() {
            if let Some(Some(c)) = st.query_row([s], |r| r.get::<_, Option<f64>>(0)).optional()? {
                spot.insert(s.clone(), c);
            }
        }
    }
    let price = |r: &Warrant| r.stock_id.as_ref().and_then(|s| spot.get(s)).copied().unwrap_or(f64::NAN);
    for r in &mut allw {
        r.s = price(r);
        r.money = moneyness(r);
        if r.reason.is_none() {
            r.reason = data_reason(r).map(str::to_string);
        }
    }
    let w_codes: HashSet<String> = allw.iter().filter(|r| r.reason.is_none()).map(|r| r.code.clone()).collect();
    say(&format!(
        "上市＋上櫃權證 {} 檔；標的在名單範圍內或比較圖上、還在交易的 {} 檔；一般型（含掛牌當天重設的重設型）、距到期 ≥ {MIN_DAYS} 天、價內外 ±{:.0}%：{} 檔",
        commas(basic.len()),
        commas(allw.len()),
        MAX_MONEY * 100.0,
        commas(w_codes.len())
    ));

    // 上櫃：那天收盤的真實報價。抓不到、不是那一天的：上櫃權證今天都沒有報價，紙上交易先不動
    let close = src.tpex_close().await;
    let otc = match (src.tpex_daily().await, &close) {
        (Ok(daily), Ok(close)) => official::otc_close(&qd, &daily, close),
        (Err(e), _) => Err(e),
        (_, Err(e)) => Err(e.clone()),
    };
    if let Err(e) = &otc {
        say(&format!("  上櫃權證今天沒有報價：{e}"));
    }
    // 上市：用以前的真實報價、每天公布的成交估
    let trades = trades(&o.dir, on, today).unwrap_or_else(|e| {
        say(&format!("  讀不到上市權證的每日成交：{e:#}"));
        Vec::new()
    });
    let want: Vec<&Warrant> = basic.iter().filter(|r| r.ex != "otc" && (w_codes.contains(&r.code) || open_codes.contains(&r.code))).collect();
    let book = Book::load(read, on, &want, &trades, say)?;
    let checked = estimate::check(read, on, &trades)?;
    if let Some(c) = &checked {
        say(&format!(
            "  上市權證的估計價，和隔天公布的成交均價比（{} 到 {}，{} 筆）：平均差 {:+.1}%，一半在 {:.1}% 以內，九成在 {:.1}% 以內",
            c.from,
            c.to,
            commas(c.n),
            c.mean * 100.0,
            c.half * 100.0,
            c.most * 100.0
        ));
    }

    // 今天有報價（真的或估的）的權證，含紙上交易持有中的：累積自己的歷史資料
    let mut allq: Vec<Warrant> = allw.iter().filter(|r| r.reason.is_none()).cloned().collect();
    allq.extend(held.iter().filter(|r| !w_codes.contains(&r.code)).cloned());
    for r in &mut allq {
        r.s = price(r);
        r.t = (r.last_day - on).num_days() as f64 / 365.0;
        if r.ex == "otc" {
            let x = otc.as_ref().ok().and_then(|m| m.get(&r.code)).cloned().unwrap_or_default();
            (r.bid, r.ask, r.last, r.volume) = (opt(x.bid), opt(x.ask), opt(x.close), opt(x.volume));
        } else {
            if let Some((bid, ask)) = book.price(r, open_codes.contains(&r.code)) {
                (r.bid, r.ask, r.est) = (bid, ask, true);
            }
            r.volume = opt(book.lots(&r.code));
        }
        let iv = |x: f64| if x > 0.0 && r.s > 0.0 && r.ratio > 0.0 { implied(x / r.ratio, r.s, r.k, r.t, r.call) } else { f64::NAN };
        (r.iv_bid, r.iv_ask) = (iv(r.bid), iv(r.ask));
    }
    say(&format!(
        "收盤的買賣價：上櫃 {} 檔是真的，上市 {} 檔是估的（張數是 {} 的）",
        commas(allq.iter().filter(|r| r.ex == "otc" && r.ask > 0.0).count()),
        commas(allq.iter().filter(|r| r.est).count()),
        book.traded_on.map_or("—".into(), |d| d.to_string())
    ));
    if let Some(c) = &rw {
        // 上櫃的表沒抓到：不要記成「沒有人掛價」
        let refs: Vec<&Warrant> = allq.iter().filter(|r| r.ex != "otc" || otc.is_ok()).collect();
        let n = paper::save_quotes(c, &qd, &refs)?;
        say(&format!("已保存 {qd} 權證價格 {} 筆（warrant_quotes）", commas(n)));
    }
    let mut lw: Vec<Warrant> = allq.iter().filter(|r| w_codes.contains(&r.code)).cloned().collect();
    for r in &mut lw {
        r.reason = Some(liquidity_reason(r, book.steady(r)).to_string());
    }
    let mut allw: Vec<Warrant> = allw.into_iter().filter(|r| r.reason.is_some()).collect();
    allw.extend(lw);
    say(&format!(
        "成交 ≥ {MIN_VOLUME} 張、上櫃的買賣價差 ≤ {:.0}%、上市的估計賣價 ≥ {} 元而且平常有好好掛價：{} 檔（名單範圍內，算機率用）",
        MAX_SPREAD * 100.0,
        estimate::MIN_PRICE,
        commas(allw.iter().filter(|r| r.in_model && r.reason.as_deref() == Some(OK)).count())
    ));
    // 清單用的最近一天成交：上櫃是當天的，上市是前一個交易日的
    let mut off: BTreeMap<String, Off> = otc.as_ref().ok().cloned().unwrap_or_default();
    off.extend(alive.iter().filter(|r| r.ex != "otc").filter_map(|r| {
        let volume = book.lots(&r.code)?;
        Some((r.code.clone(), Off { volume: Some(volume), close: book.mean(&r.code), ..Off::default() }))
    }));
    let quote_date = qd.replace('-', "");
    let official_cache = Official { date: quote_date.clone(), off, otc: Some(otc.is_ok()) };
    write_official(&o.dir, &official_cache)?;
    let listed = src.closes(&qd).await.unwrap_or_else(|e| {
        say(&format!("  上市股票的收盤行情抓不到：{e}；以上市股票為標的、只列出的權證算不出價內外"));
        HashMap::new()
    });
    let taiex: Option<f64> = conn.query_row("SELECT close FROM daily_bars WHERE stock_id = 'TAIEX' AND date = ?1", [&qd], |r| r.get(0))?;
    let under = official::under_close(&qd, listed, close.as_deref().unwrap_or(&[]), taiex);
    list_only(&mut others, &under, today, "other");
    let n_ids = others.iter().filter_map(|r| r.stock_id.as_ref()).collect::<HashSet<_>>().len();
    say(&format!("其他標的的權證 {} 檔（{n_ids} 個標的）：只列出成交資料，不算機率", commas(others.len())));
    allw.extend(others);
    let info = estimate::Info { traded_on: book.traded_on, checked };
    let cand = Candidates { quote_date: Some(quote_date), spot, vol, range_vol, estimate: info, allw };
    write_candidates(&o.dir, &cand)?;
    let mut lines = Vec::new();
    let mut out = finish(&conn, &o.dir, &cand, &names, Some(&official_cache), &mut lines)?;
    lines.drain(..).for_each(|l| say(&l));
    let mut rng = Pcg64::new(0);
    if let Some(c) = &rw {
        let quotes = open_quotes(&open_codes, &allq, otc.is_ok());
        say(&paper::paper_update(c, &qd, &quotes, out.get("top").arr())?);
        let rule = out.at(&["directional", "rule"]).str().unwrap_or_default().to_string();
        say(&paper::dir_paper_update(c, &qd, &quotes, &cand.spot, out.at(&["directional", "top"]).arr(), &rule)?);
    }
    out.set("paper", paper::paper_summary(read, &mut rng)?);
    out.set("directional_paper", paper::dir_paper_summary(read, &mut rng)?);
    write_out(&o.dir, &out)?;
    say(&format!("已寫入 {}", o.dir.join(OUT).display()));
    Ok(())
}

/// 紙上交易買著的、等著買的權證今天的報價。上櫃的表沒抓到時，上櫃的不放進去（明天再看）；已經不在官方資料裡的是空的
fn open_quotes(open: &BTreeSet<String>, rows: &[Warrant], otc: bool) -> HashMap<String, Quote> {
    let of: HashMap<&str, &Warrant> = rows.iter().map(|r| (r.code.as_str(), r)).collect();
    let some = |x: f64| Some(x).filter(|v| !v.is_nan());
    open.iter()
        .filter_map(|c| match of.get(c.as_str()) {
            Some(r) if r.ex == "otc" && !otc => None,
            Some(r) => Some((c.clone(), Quote { bid: some(r.bid), ask: some(r.ask), est: r.est })),
            None => Some((c.clone(), Quote::default())),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 假的網站：上市的基本資料回這個，上櫃的有一千檔
    struct Web(Result<Vec<Value>, String>);

    fn row(code: &str, k: &str) -> Value {
        serde_json::json!({"權證代號": code, "權證簡稱": "台積電元大71購01", "權證類型": "認購", "類別": "一般型", "備註": "", "標的證券/指數": "台積電",
            "最新履約價格(元)/履約指數": k, "最新標的履約配發數量(每仟單位權證)": "10", "最後交易日": "1160630"})
    }

    impl Source for Web {
        async fn basic(&self, ex: &str) -> Result<Vec<Value>, String> {
            if ex == "tse" { self.0.clone() } else { Ok((0..WHOLE).map(|i| row(&format!("7{i:05}"), "900")).collect()) }
        }
        async fn tpex_issue(&self) -> Result<Vec<Value>, String> {
            Err("連不上".into())
        }
        async fn tpex_daily(&self) -> Result<Vec<Value>, String> {
            Err("連不上".into())
        }
        async fn tpex_close(&self) -> Result<Vec<Value>, String> {
            Err("連不上".into())
        }
        async fn closes(&self, _: &str) -> Result<HashMap<String, f64>, String> {
            Err("連不上".into())
        }
    }

    fn now<T>(f: impl Future<Output = T>) -> T {
        match std::pin::pin!(f).poll(&mut std::task::Context::from_waker(std::task::Waker::noop())) {
            std::task::Poll::Ready(v) => v,
            std::task::Poll::Pending => panic!("假網站不用等"),
        }
    }

    #[test]
    fn one_site_down_does_not_stop_the_lists() {
        let dir = std::env::temp_dir().join(format!("fincial_basic_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE securities (stock_id TEXT, name TEXT, market TEXT); CREATE TABLE daily_bars (stock_id TEXT, date TEXT); INSERT INTO securities VALUES ('2330', '台積電', 'twse')").unwrap();
        let day = |s: &str| s.parse::<NaiveDate>().unwrap();
        let mut said = Vec::new();
        let mut go = |web: &Web, today: &str| {
            let mut say = |s: &str| said.push(s.to_string());
            now(load_basic(web, &db, &dir, day(today), &mut say)).map(|v| (v, std::mem::take(&mut said))).map_err(|e| format!("{e:#}"))
        };
        // 還沒有存過：照舊停下來，說是哪一邊
        let down = Web(Err("連不上".into()));
        assert_eq!(go(&down, "2026-12-29").unwrap_err(), "權證基本資料抓不到（tse）：連不上");
        // 昨天存過（價格、原因是昨天的，不能留著）
        let old: Vec<Warrant> = (0..WHOLE)
            .map(|i| Warrant { stock_id: Some("9999".into()), bid: 1.0, ask: 1.1, est: true, volume: 50.0, reason: Some("ok".into()), in_model: true, ..lists::from_basic(&row(&format!("0{i:05}"), "1000"), "tse").unwrap() })
            .collect();
        let c = Candidates { quote_date: Some("20261228".into()), spot: BTreeMap::new(), vol: vec![], range_vol: vec![], estimate: estimate::Info::default(), allw: old };
        write_candidates(&dir, &c).unwrap();
        let (v, said) = go(&down, "2026-12-29").unwrap();
        let w = &v[0];
        assert_eq!((v.len(), w.code.as_str(), w.k, w.ratio, w.stock_id.as_deref()), (2 * WHOLE, "000000", 1000.0, 0.01, Some("2330")));
        assert!(w.bid.is_nan() && w.ask.is_nan() && !w.est && w.volume.is_nan() && w.reason.is_none() && !w.in_model);
        assert!(said[0].ends_with("權證基本資料抓不到（tse）：連不上；沿用 2026-12-28 存的 1,000 檔"), "{said:?}");
        // 回來的只有幾檔也算壞了；連得上就用新的；太舊的不用
        assert!(go(&Web(Ok(vec![row("030001", "1000")])), "2026-12-29").unwrap().1[0].contains("只有 1 檔"));
        let fresh = Web(Ok((0..WHOLE + 5).map(|i| row(&format!("0{i:05}"), "1010")).collect()));
        let (v, _) = go(&fresh, "2026-12-29").unwrap();
        assert_eq!((v.len(), v[0].k), (2 * WHOLE + 5, 1010.0));
        assert!(go(&down, "2027-01-12").is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_otc_table_leaves_otc_paper_trades_alone() {
        let w = |code: &str, ex: &str, ask: f64, est: bool| Warrant { code: code.into(), ex: ex.into(), bid: ask - 0.01, ask, est, ..Warrant::default() };
        let rows = [w("030001", "tse", 1.2, true), w("70001P", "otc", 0.8, false), w("70002P", "otc", f64::NAN, false)];
        let open: BTreeSet<String> = ["030001", "030009", "70001P", "70002P"].map(String::from).into();
        let q = open_quotes(&open, &rows, true);
        assert_eq!((q["030001"].ask, q["030001"].est), (Some(1.2), true));
        assert_eq!((q["70001P"].ask, q["70001P"].est, q["70002P"].ask), (Some(0.8), false, None));
        assert_eq!((q["030009"].ask, q["030009"].bid), (None, None), "已經下市的");
        let q = open_quotes(&open, &rows, false);
        assert!(!q.contains_key("70001P") && !q.contains_key("70002P") && q.contains_key("030001"));
    }
}

//! 每天的流程（ml/warrants.py 的 main）：抓權證基本資料、標的和權證的報價、官方收盤資料，篩選、算機率，
//! 記報價和紙上交易，寫 warrants_top.json、warrants_by_stock.json 和暫存。抓資料由 `Source` 提供（CLI 用 fincial-data 的 twse.rs）。
//! 另外兩種：重新查詢全部權證（--relist，不連即時報價、不動資料庫）、沿用暫存重算（--cached，在 mod.rs）。

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{anyhow, bail, Context, Result};
use chrono::NaiveDate;
use rusqlite::{Connection, OpenFlags, OptionalExtension};
use serde_json::Value;

use super::bs::implied;
use super::lists::{self, early_reason, data_reason, liquidity_reason, list_only, moneyness};
use super::official::{self, tables};
use super::paper::{self, Quote};
use super::score::read_lights;
use crate::stockrank::live::RANGE_SCOPE;
use super::{commas, dashed, finish, stock_names, write_candidates, write_official, write_out, Candidates, Official, Off, Warrant, MAX_MONEY, MAX_SPREAD, MIN_DAYS, MIN_DEPTH, MIN_VOLUME, OK, OUT};
use crate::stockturn::json::J;
use crate::stockturn::nprng::Pcg64;

/// 證交所、櫃買中心的資料（失敗時回傳說明）
#[allow(async_fn_in_trait)]
pub trait Source {
    /// 權證基本資料（ex：tse 上市、otc 上櫃）
    async fn basic(&self, ex: &str) -> Result<Vec<Value>, String>;
    /// 證交所每日收盤行情（date：YYYY-MM-DD；kind：0999、0999P、ALLBUT0999）
    async fn mi_index(&self, date: &str, kind: &str, timeout_secs: u64) -> Result<Value, String>;
    /// 上櫃權證發行基本資料
    async fn tpex_issue(&self) -> Result<Vec<Value>, String>;
    /// 上櫃權證收盤行情日報表
    async fn tpex_daily(&self) -> Result<Vec<Value>, String>;
    /// 上櫃收盤行情
    async fn tpex_close(&self) -> Result<Vec<Value>, String>;
    /// 證交所即時報價（channels：tse_2330.tw 這樣，最多 50 個）
    async fn mis(&self, channels: &[String]) -> Result<Vec<Value>, String>;
    /// 等幾秒（官方網站要求不要連續查詢）
    async fn pause(&self, secs: u64);
}

pub struct Opts {
    /// 讀 stock_turning.json、寫結果和暫存的資料夾（每天的流程用資料庫旁的 data/）
    pub dir: PathBuf,
    /// 不寫資料庫（報價、紙上交易只算不記）
    pub dry_run: bool,
    /// 試跑時不管報價日期比資料新（檢查用：晚上資料庫更新前就能和 Python 版比對；只能和 dry_run 一起用）
    pub any_date: bool,
    pub today: NaiveDate,
}

/// 即時報價（照收到的順序；第一個有日期的就是報價日期）
#[derive(Default)]
pub struct Quotes {
    pub map: HashMap<String, Quote>,
    order: Vec<String>,
}

impl Quotes {
    fn insert(&mut self, c: String, q: Quote) {
        if !self.map.contains_key(&c) {
            self.order.push(c.clone());
        }
        self.map.insert(c, q);
    }

    pub fn date(&self) -> Option<String> {
        self.order.iter().filter_map(|c| self.map[c].date.clone()).find(|d| !d.is_empty())
    }
}

/// 最佳一檔買價、賣價與最近成交價（證交所即時報價；收盤後是當天最後的報價）：每次 50 檔、間隔 2 秒
pub async fn quotes<S: Source>(src: &S, codes: &[String], ex: &HashMap<String, String>, say: &mut dyn FnMut(&str)) -> Result<Quotes> {
    let mut out = Quotes::default();
    for (k, chunk) in codes.chunks(50).enumerate() {
        let ch: Vec<String> = chunk.iter().map(|c| format!("{}_{c}.tw", ex.get(c).map_or("tse", String::as_str))).collect();
        let msgs = src.mis(&ch).await.map_err(|e| anyhow!("即時報價抓不到：{e}"))?;
        for x in &msgs {
            if let Some((c, q)) = official::parse_mis(x) {
                out.insert(c, q);
            }
        }
        src.pause(2).await;
        if k % 20 == 19 {
            say(&format!("  報價 {}/{}", commas(k * 50 + chunk.len()), commas(codes.len())));
        }
    }
    Ok(out)
}

/// 證交所每日收盤行情裡的權證表（0999 認購、0999P 認售）。抓不到的那一類是空的
async fn mi_index_tables<S: Source>(src: &S, date: &str, say: &mut dyn FnMut(&str)) -> Vec<Value> {
    let mut out = Vec::new();
    for t in ["0999", "0999P"] {
        match src.mi_index(date, t, 60).await {
            Ok(v) => out.extend(tables(&v)),
            Err(e) => say(&format!("  上市權證的每日收盤行情抓不到（{t}）：{e}；標的代號改用名稱對，這一類的清單沒有收盤資料")),
        }
        src.pause(3).await;
    }
    out
}

/// 上市、上櫃的權證基本資料，加上標的代號（官方的代號，沒有的用名稱對）
async fn load_basic<S: Source>(src: &S, conn: &Connection, mi: &[Value], say: &mut dyn FnMut(&str)) -> Result<Vec<Warrant>> {
    let mut rows = Vec::new();
    for ex in ["tse", "otc"] {
        let list = src.basic(ex).await.map_err(|e| anyhow!("權證基本資料抓不到（{ex}）：{e}"))?;
        for r in &list {
            rows.push(lists::from_basic(r, ex)?);
        }
    }
    let issue = match src.tpex_issue().await {
        Ok(v) => Some(v),
        Err(e) => {
            say(&format!("  上櫃權證的標的代號抓不到：{e}；這部分改用名稱對"));
            None
        }
    };
    let codes = official::underlying_codes(mi, issue.as_deref());
    lists::map_underlying(&mut rows, conn, &codes)?;
    Ok(rows)
}

/// 上櫃收盤行情（同一次執行只抓一次；抓不到時是空的）
async fn tpex_close_rows<S: Source>(src: &S, cache: &mut Option<Vec<Value>>, say: &mut dyn FnMut(&str)) -> Vec<Value> {
    if cache.is_none() {
        *cache = Some(match src.tpex_close().await {
            Ok(v) => v,
            Err(e) => {
                say(&format!("  櫃買中心的上櫃收盤行情抓不到：{e}"));
                Vec::new()
            }
        });
    }
    cache.clone().unwrap_or_default()
}

/// 官方收盤資料（上市的每日收盤行情、上櫃的權證收盤行情和上櫃收盤行情）
async fn official_close<S: Source>(
    src: &S,
    qd: &str,
    mi: &[Value],
    tpex: &mut Option<Vec<Value>>,
    say: &mut dyn FnMut(&str),
) -> (BTreeMap<String, Off>, bool) {
    let daily = match src.tpex_daily().await {
        Ok(v) => Some(v),
        Err(e) => {
            say(&format!("  上櫃權證的收盤行情抓不到：{e}；上櫃權證的清單沒有收盤資料"));
            None
        }
    };
    let close = tpex_close_rows(src, tpex, say).await;
    let mut lines = Vec::new();
    let r = official::official_close(qd, mi, daily.as_deref(), &close, &mut lines);
    lines.iter().for_each(|l| say(l));
    r
}

/// 每個標的那天的收盤價（只給「只列出」的權證算價內外）
async fn under_close<S: Source>(
    src: &S,
    conn: &Connection,
    qd: &str,
    tpex: &mut Option<Vec<Value>>,
    say: &mut dyn FnMut(&str),
) -> Result<HashMap<String, f64>> {
    let all = match src.mi_index(qd, "ALLBUT0999", 90).await {
        Ok(v) => Some(tables(&v)),
        Err(e) => {
            say(&format!("  上市股票的每日收盤行情抓不到：{e}；以上市股票為標的、只列出的權證算不出價內外"));
            None
        }
    };
    src.pause(3).await;
    let close = tpex_close_rows(src, tpex, say).await;
    let taiex: Option<f64> = conn
        .query_row("SELECT close FROM daily_bars WHERE stock_id = 'TAIEX' AND date = ?1", [qd], |r| r.get::<_, Option<f64>>(0))
        .optional()?
        .flatten();
    Ok(official::under_close(qd, all.as_deref(), &close, taiex))
}

/// 證交所報價的日期（YYYYMMDD）比資料庫的資料日期新時，回傳略過的說明
fn newer_than_data(conn: &Connection, quote_date: Option<&str>) -> Result<Option<String>> {
    let data_date: Option<String> = conn.query_row("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'", [], |r| r.get(0))?;
    let (Some(q), Some(d)) = (quote_date.filter(|q| !q.is_empty()), data_date.filter(|d| !d.is_empty())) else { return Ok(None) };
    let qd = dashed(q);
    if qd.as_str() <= d.as_str() {
        return Ok(None);
    }
    Ok(Some(format!("報價日期 {qd} 比資料日期 {d} 新（盤中、開盤前試撮或漏跑後補跑），略過權證組合與紙上交易，等收盤後的每日更新")))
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

fn truthy(x: Option<f64>) -> Option<f64> {
    x.filter(|v| *v != 0.0)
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
    let data_date: String = conn
        .query_row("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'", [], |r| r.get::<_, Option<String>>(0))?
        .context("資料庫沒有加權指數")?;

    let mi = mi_index_tables(src, &data_date, say).await;
    let basic = load_basic(src, &conn, &mi, say).await?;
    let mut ex_of: HashMap<String, String> = basic.iter().map(|r| (r.code.clone(), r.ex.clone())).collect();
    {
        let mut st = conn.prepare("SELECT stock_id, market FROM securities")?;
        for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?)))? {
            let (s, m) = r?;
            ex_of.insert(s, if m.as_deref() == Some("tpex") { "otc" } else { "tse" }.to_string());
        }
    }
    let rw = if o.dry_run {
        None
    } else {
        let c = Connection::open(db).with_context(|| format!("無法開啟資料庫 {}", db.display()))?;
        c.busy_timeout(std::time::Duration::from_secs(120))?;
        paper::ensure_schema(&c)?;
        Some(c)
    };
    let open_codes = paper::open_codes(rw.as_ref().unwrap_or(&conn))?;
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
    let ids: Vec<String> = allw.iter().filter_map(|r| r.stock_id.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let mut spot: BTreeMap<String, f64> = BTreeMap::new();
    {
        let mut st = conn.prepare("SELECT close FROM daily_bars WHERE stock_id = ?1 ORDER BY date DESC LIMIT 1")?;
        for s in &ids {
            if let Some(Some(c)) = st.query_row([s], |r| r.get::<_, Option<f64>>(0)).optional()? {
                spot.insert(s.clone(), c);
            }
        }
    }
    // 標的今天的收盤（即時報價；資料庫要晚上才更新）。報價日期要和資料日期相同（盤中的報價會讓紙上交易以盤中價格進出）
    let live = quotes(src, &ids, &ex_of, say).await?;
    if let Some(msg) = newer_than_data(&conn, live.date().as_deref())? {
        say(&msg);
        if !(o.dry_run && o.any_date) {
            return Ok(());
        }
        say("（試跑，--any-date：照樣算下去，不寫資料庫）");
    }
    for s in &ids {
        let Some(q) = live.map.get(s) else { continue };
        if let Some(l) = truthy(q.last) {
            spot.insert(s.clone(), l);
        } else if let (Some(b), Some(a)) = (truthy(q.bid), truthy(q.ask)) {
            spot.insert(s.clone(), (b + a) / 2.0);
        }
    }
    for r in &mut allw {
        r.s = r.stock_id.as_ref().and_then(|s| spot.get(s)).copied().unwrap_or(f64::NAN);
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
        commas(allw.iter().filter(|r| r.reason.is_none()).count())
    ));

    let qcodes: Vec<String> = w_codes.iter().chain(open_codes.iter()).cloned().collect::<BTreeSet<_>>().into_iter().collect();
    let q = quotes(src, &qcodes, &ex_of, say).await?;
    let Some(quote_date) = q.date() else {
        say("沒有取得權證報價，略過");
        return Ok(());
    };
    let qd = dashed(&quote_date);
    if let Some(msg) = newer_than_data(&conn, Some(&quote_date))? {
        say(&msg);
        if !(o.dry_run && o.any_date) {
            return Ok(());
        }
        say("（試跑，--any-date：照樣算下去，不寫資料庫）");
    }
    // 當天所有報價過的權證（含紙上交易持有中的），累積自己的歷史資料
    let mut allq: Vec<Warrant> = allw.iter().filter(|r| r.reason.is_none()).cloned().collect();
    allq.extend(held.iter().filter(|r| !w_codes.contains(&r.code)).cloned());
    for r in &mut allq {
        r.s = r.stock_id.as_ref().and_then(|s| spot.get(s)).copied().unwrap_or(f64::NAN);
        let x = q.map.get(&r.code).cloned().unwrap_or_default();
        (r.bid, r.ask, r.last) = (opt(x.bid), opt(x.ask), opt(x.last));
        (r.volume, r.bid_size, r.ask_size) = (opt(x.volume), opt(x.bid_size), opt(x.ask_size));
        r.t = (r.last_day - today).num_days() as f64 / 365.0;
        let iv = |x: f64| {
            if x > 0.0 && r.s != 0.0 && !r.s.is_nan() && r.ratio > 0.0 { implied(x / r.ratio, r.s, r.k, r.t, r.call) } else { f64::NAN }
        };
        (r.iv_bid, r.iv_ask) = (iv(r.bid), iv(r.ask));
    }
    if let Some(c) = &rw {
        let refs: Vec<&Warrant> = allq.iter().collect();
        let n = paper::save_quotes(c, &qd, &refs)?;
        say(&format!("已保存 {qd} 權證報價 {} 筆（warrant_quotes）", commas(n)));
    }
    let mut lw: Vec<Warrant> = allq.iter().filter(|r| w_codes.contains(&r.code)).cloned().collect();
    for r in &mut lw {
        r.reason = Some(liquidity_reason(r).to_string());
    }
    let mut allw: Vec<Warrant> = allw.into_iter().filter(|r| r.reason.is_some()).collect();
    allw.extend(lw);
    say(&format!(
        "有買賣報價、價差 ≤ {:.0}%、當天成交 ≥ {MIN_VOLUME} 張、買賣各掛 ≥ {MIN_DEPTH} 張：{} 檔（名單範圍內，算機率用）",
        MAX_SPREAD * 100.0,
        commas(allw.iter().filter(|r| r.in_model && r.reason.as_deref() == Some(OK)).count())
    ));
    let mi_qd = if qd == data_date { mi.clone() } else { mi_index_tables(src, &qd, say).await };
    let mut tpex = None;
    let (mut off, mut otc) = official_close(src, &qd, &mi_qd, &mut tpex, say).await;
    if !otc {
        // 上櫃收盤行情沒有買賣價時，照舊另外查即時報價（只查名單範圍和比較圖上的上櫃權證）
        otc = otc_list_quotes(src, &allw, &q, &ex_of, &quote_date, &mut off, say).await;
    }
    let official_cache = Official { date: quote_date.clone(), off, otc: Some(otc) };
    write_official(&o.dir, &official_cache)?;
    let under = under_close(src, &conn, &qd, &mut tpex, say).await?;
    list_only(&mut others, &under, today, "other");
    let n_ids = others.iter().filter_map(|r| r.stock_id.as_ref()).collect::<HashSet<_>>().len();
    say(&format!("其他標的的權證 {} 檔（{n_ids} 個標的）：只列出收盤資料，不算機率", commas(others.len())));
    allw.extend(others);
    let cand = Candidates { quote_date: Some(quote_date.clone()), spot, vol, range_vol, allw };
    write_candidates(&o.dir, &cand)?;
    let mut lines = Vec::new();
    let mut out = finish(&conn, &o.dir, &cand, &names, Some(&official_cache), &mut lines)?;
    lines.drain(..).for_each(|l| say(&l));
    let mut rng = Pcg64::new(0);
    let summary_db = match &rw {
        Some(c) => {
            say(&paper::paper_update(c, &qd, &q.map, out.get("top").arr())?);
            let rule = out.at(&["directional", "rule"]).str().unwrap_or_default().to_string();
            say(&paper::dir_paper_update(c, &qd, &q.map, &cand.spot, out.at(&["directional", "top"]).arr(), &rule)?);
            c
        }
        None => &conn,
    };
    out.set("paper", paper::paper_summary(summary_db, &mut rng)?);
    out.set("directional_paper", paper::dir_paper_summary(summary_db, &mut rng)?);
    write_out(&o.dir, &out)?;
    say(&format!("已寫入 {}", o.dir.join(OUT).display()));
    Ok(())
}

/// 上櫃權證的官方收盤資料沒有買賣價：清單裡其他還在交易的上櫃權證也查一次即時報價（收盤後是當天最後的報價），
/// 只補進 off 的買價、賣價、委買委賣張數；日期不是 quote_date 的不用。只給清單用，不存資料庫
async fn otc_list_quotes<S: Source>(
    src: &S,
    allw: &[Warrant],
    q: &Quotes,
    ex_of: &HashMap<String, String>,
    quote_date: &str,
    off: &mut BTreeMap<String, Off>,
    say: &mut dyn FnMut(&str),
) -> bool {
    let rest: Vec<String> = allw
        .iter()
        .map(|r| r.code.clone())
        .filter(|c| ex_of.get(c).map(String::as_str) == Some("otc") && !q.map.contains_key(c))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let got = match quotes(src, &rest, ex_of, say).await {
        Ok(g) => g,
        Err(e) => {
            say(&format!("  上櫃權證清單的報價抓不到：{e}；這些權證的清單沒有買賣價"));
            return false;
        }
    };
    let mut n = 0;
    for c in &got.order {
        let v = &got.map[c];
        if v.date.as_deref() != Some(quote_date) {
            continue;
        }
        if v.bid.is_none() && v.ask.is_none() && v.bid_size.is_none() && v.ask_size.is_none() {
            continue;
        }
        let o = off.entry(c.clone()).or_default();
        for (dst, src_v) in [(&mut o.bid, v.bid), (&mut o.ask, v.ask), (&mut o.bid_size, v.bid_size), (&mut o.ask_size, v.ask_size)] {
            if src_v.is_some() {
                *dst = src_v;
            }
        }
        n += 1;
    }
    say(&format!("  上櫃權證清單：另外查了 {} 檔的報價，{} 檔有買價或賣價", commas(rest.len()), commas(n)));
    true
}

/// 重新查詢全部權證（--relist）：重抓權證基本資料和那天的官方收盤資料。選股範圍和比較圖上、上次評估過的沿用上次的條件和報價
/// （不改機率），已經不在官方資料的拿掉；其他標的的、上次還沒有的新權證只列出。不連即時報價、不動紙上交易和資料庫；
/// 重寫清單、warrants_top.json 的每檔檔數和暫存
pub async fn run_relist<S: Source>(src: &S, db: &Path, o: &Opts, say: &mut dyn FnMut(&str)) -> Result<()> {
    let Some(cand) = super::read_candidates(&o.dir)? else { bail!("沒有上次的暫存（{}），先跑一次每天的流程", super::CACHE) };
    let conn = ro(db)?;
    let names = stock_names(&conn)?;
    let quote_date = cand.quote_date.clone().context("暫存沒有報價日期")?;
    let qd = dashed(&quote_date);
    let mi = mi_index_tables(src, &qd, say).await;
    let basic = load_basic(src, &conn, &mi, say).await?;
    let mut tpex = None;
    let (mut off, otc_now) = official_close(src, &qd, &mi, &mut tpex, say).await;
    let old = super::read_official(&o.dir, &quote_date)?;
    if let Some(old) = &old {
        // 之前另外查的上櫃權證買賣價（上櫃收盤行情沒有的）留著
        for (c, v) in &old.off {
            for (get, set) in [
                ((|x: &Off| x.bid) as fn(&Off) -> Option<f64>, (|x: &mut Off, v| x.bid = v) as fn(&mut Off, Option<f64>)),
                (|x: &Off| x.ask, |x: &mut Off, v| x.ask = v),
                (|x: &Off| x.bid_size, |x: &mut Off, v| x.bid_size = v),
                (|x: &Off| x.ask_size, |x: &mut Off, v| x.ask_size = v),
            ] {
                if get(v).is_some() && off.get(c).and_then(get).is_none() {
                    set(off.entry(c.clone()).or_default(), get(v));
                }
            }
        }
    }
    let otc = otc_now || old.as_ref().and_then(|x| x.otc).unwrap_or(false);
    let today = o.today;
    let lights = read_lights(&o.dir)?;
    let chart: HashSet<String> = lights.chart.iter().cloned().collect();
    let alive: Vec<&Warrant> = basic.iter().filter(|r| r.last_day >= today).collect();
    let alive_codes: HashSet<&str> = alive.iter().map(|r| r.code.as_str()).collect();
    let known: Vec<Warrant> = cand
        .allw
        .iter()
        .filter(|r| (r.in_model || r.stock_id.as_ref().is_some_and(|s| chart.contains(s))) && alive_codes.contains(r.code.as_str()))
        .cloned()
        .collect();
    let known_codes: HashSet<&str> = known.iter().map(|r| r.code.as_str()).collect();
    let new: Vec<&Warrant> = alive.iter().copied().filter(|r| !known_codes.contains(r.code.as_str()) && r.stock_id.is_some()).collect();
    let scope_ids: HashSet<String> = known.iter().filter_map(|r| r.stock_id.clone()).chain(chart.iter().cloned()).collect();
    let under = under_close(src, &conn, &qd, &mut tpex, say).await?;
    let in_scope = |r: &Warrant| r.stock_id.as_ref().is_some_and(|s| scope_ids.contains(s));
    let mut late: Vec<Warrant> = new.iter().filter(|r| in_scope(r)).map(|r| (*r).clone()).collect();
    let mut rest: Vec<Warrant> = new.iter().filter(|r| !in_scope(r)).map(|r| (*r).clone()).collect();
    list_only(&mut late, &under, today, "late");
    list_only(&mut rest, &under, today, "other");
    let (n_known, n_late, n_rest) = (known.len(), late.len(), rest.len());
    let rest_ids = rest.iter().filter_map(|r| r.stock_id.as_ref()).collect::<HashSet<_>>().len();
    let mut full = known;
    full.extend(late);
    full.extend(rest);
    let official_cache = Official { date: quote_date.clone(), off, otc: Some(otc) };
    write_official(&o.dir, &official_cache)?;
    let cand = Candidates { allw: full, ..cand };
    write_candidates(&o.dir, &cand)?;
    let mut list = cand.allw.clone();
    lists::fill_official(&mut list, &official_cache.off);
    lists::mark_listing(&mut list, &official_cache.off);
    let mut lines = Vec::new();
    let counts = lists::stock_lists(&list, &J::Str(qd.clone()), &names, &lights.chart, Some(otc), &o.dir.join(super::LIST_OUT), &mut lines)?;
    lines.drain(..).for_each(|l| say(&l));
    let out_path = o.dir.join(OUT);
    if out_path.exists() {
        let mut out = J::read(&out_path)?;
        out.set("by_stock", counts);
        write_out(&o.dir, &out)?;
    }
    say(&format!(
        "重新查詢 {qd}：選股範圍和比較圖上的 {} 檔沿用上次的條件；新查到的 {} 檔；其他標的的 {} 檔（{rest_ids} 個標的）",
        commas(n_known),
        commas(n_late),
        commas(n_rest)
    ));
    Ok(())
}

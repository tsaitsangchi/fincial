//! `fincial extra`：每晚自動讀可能讓個股預測更準的官方資料，和把抓好的歷史檔放進來。

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Days, FixedOffset, NaiveDate, NaiveDateTime, Timelike, Utc};
use fincial_app::extra::{self as store, Connection, BUYBACKS, DISPOSITIONS, FUTURES, HOLDERS, LARGE, NOTICES, intraday, parse, snaps};
use fincial_app::marketvol::{self, options};
use fincial_data::extra::{self as web, Client, MAX_DAYS, Request};
use fincial_data::finmind::{FinMindClient, OptionDaily, SYNC_UNTIL_ENV};

#[derive(clap::Subcommand)]
pub enum ExtraCommand {
    /// 讀到今天（從上次讀到的地方往前多讀幾天，補更正和漏掉的）
    Read,
    /// 把抓好的歷史檔放進來：資料夾裡有 csv、taifex、twse、tpex、mops、tdcc
    Import {
        #[arg(long)]
        from: PathBuf,
    },
    /// 把期交所選擇權行情的歷史檔（資料夾裡檔名有 opt 的 CSV）算成每天「之後會震多大」放進來
    Options {
        #[arg(required = true)]
        from: Vec<PathBuf>,
    },
    /// 補盤中指數和委託的歷史：從最近的往回，一次一個請求，到時間就停（下次接著補）
    Intraday {
        /// 補到哪一天為止
        #[arg(long, default_value = "2005-01-03")]
        since: NaiveDate,
        #[arg(long, default_value_t = 30)]
        minutes: u64,
        /// 只補指數，不補委託
        #[arg(long)]
        index_only: bool,
    },
    /// 只公布最新一天的官方表（董監持股、可借券賣出的股數、選擇權 Delta……）現在就收一份
    Snaps,
    /// 當天的臺指選擇權先向 FinMind 拿一份（已經有了就馬上結束；每晚的 `read` 已經會做）
    Tonight,
    /// 期交所當天的行情隔天早上（約 6:36）才公布：還沒收到前一個交易日的就收一份，收到了馬上結束、不連網（每小時的排程會叫）
    Late,
    /// 把收好的期交所行情重新歸到每一檔股票、重算選擇權的波動（不連網；每晚的 `read` 已經會做）
    Market,
    /// 每種資料有哪一段日子、幾檔
    List,
}

/// 每次往前多讀幾天：更正、晚公布的，和認期貨代碼要比幾天的價錢
const AGAIN: u64 = 12;
/// 第一次讀（沒有匯入歷史）從幾天前開始
const FIRST: u64 = 27;
/// 選擇權行情往前多算幾天（行情公布以後不會改）
const OPTIONS_AGAIN: u64 = 4;
/// 名單至少要有幾個交易日的期貨行情才算
const FEWEST_DAYS: usize = 15;
/// 庫藏股照決議日查，往回查久一點（一次請求）
const BUYBACK_BACK: u64 = 70;

/// 期交所的公開介面早上幾點以後才會有前一個交易日的表；晚上幾點以後 FinMind 有當天的選擇權
const OUT_BY: u32 = 7;
const TONIGHT: u32 = 17;

fn clock() -> NaiveDateTime {
    Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區")).naive_local()
}

pub(crate) fn now() -> (NaiveDate, String) {
    let t = clock();
    (t.date(), t.format("%Y-%m-%d %H:%M").to_string())
}

/// `day`（含）以前最近的一個交易日
fn session(day: NaiveDate, closed: &HashSet<NaiveDate>) -> NaiveDate {
    let mut d = day;
    while d.weekday().number_from_monday() > 5 || closed.contains(&d) {
        d = d - Days::new(1);
    }
    d
}

/// 資料夾裡檔名這樣開頭的檔案（照檔名排）
fn files(dir: &Path, prefix: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| format!("沒有 {}", dir.display()))?.filter_map(|e| Some(e.ok()?.path())).collect();
    v.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && !n.ends_with(".part")));
    v.sort();
    Ok(v)
}

/// 選擇權行情的歷史檔 → extra.db 的 optvol（crates/app/src/marketvol）
fn import_options(dir: &Path, db: &Path, from: &[PathBuf]) -> Result<()> {
    let mut list: Vec<PathBuf> = from.iter().map(|d| files(d, "")).collect::<Result<Vec<_>>>()?.concat();
    list.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.contains("opt") && n.ends_with(".csv") && !n.starts_with("large")));
    list.sort();
    ensure!(!list.is_empty(), "這些資料夾裡沒有選擇權的 CSV");
    // 一個檔幾十 MB：同時讀，只留臺指選擇權、一般交易時段
    let quotes: Vec<options::Quote> = std::thread::scope(|s| {
        let read = |c: &[PathBuf]| -> Result<Vec<options::Quote>> {
            let mut v = Vec::new();
            for p in c {
                v.extend(options::parse(&std::fs::read(p).with_context(|| format!("讀不到 {}", p.display()))?, "TXO"));
            }
            Ok(v)
        };
        let h: Vec<_> = list.chunks(list.len().div_ceil(6)).map(|c| s.spawn(move || read(c))).collect();
        h.into_iter().map(|h| h.join().expect("讀檔")).collect::<Result<Vec<_>>>()
    })?
    .concat();
    let v = marketvol::implied(&quotes, &marketvol::sessions(db)?, &marketvol::closed_days(dir));
    let first = *v.keys().next().context("算不出波動")?;
    let mut con = store::open(dir)?;
    let (last, n) = marketvol::save(&mut con, &v)?;
    store::mark(&con, marketvol::SOURCE, first, last, &now().1, "匯入")?;
    println!("{}：{} 個檔、{} 列行情 → {n} 天（{first}～{last}）", marketvol::SOURCE, list.len(), quotes.len());
    Ok(())
}

fn import(dir: &Path, db: &Path, from: &Path) -> Result<()> {
    let mut con = store::open(dir)?;
    let at = now().1;
    let read = |p: &PathBuf| std::fs::read(p).with_context(|| format!("讀不到 {}", p.display()));
    let close = store::closes(db, "2009-12-01".parse()?)?;
    println!("收盤價 {} 檔", close.len());
    // 期貨：一年一年放（認代碼要接著前一年的）
    let large: Vec<parse::Large> = files(&from.join("taifex"), "large_2")?.iter().map(read).collect::<Result<Vec<_>>>()?.iter().flat_map(|b| parse::large_traders(b)).collect();
    let mut futures: Vec<parse::Future> = Vec::new();
    for p in files(&from.join("csv"), "fut_")?.iter().chain(&files(&from.join("taifex"), "fut_2026_")?) {
        futures.extend(parse::futures(&read(p)?));
    }
    ensure!(!futures.is_empty() && !large.is_empty(), "沒有期貨的檔案");
    let (first, last) = (futures.iter().map(|f| f.date).min().context("沒有期貨")?, futures.iter().map(|f| f.date).max().context("沒有期貨")?);
    let (stocks, rows) = store::save_futures(&mut con, &futures, &large, &close)?;
    println!("{FUTURES}：{} 列行情、{} 列大額交易人 → {stocks} 檔、{rows} 檔日（{first}～{last}）", futures.len(), large.len());
    store::mark(&con, FUTURES, first, last, &at, "匯入")?;
    store::mark(&con, LARGE, large.iter().map(|l| l.date).min().context("沒有大額交易人")?, large.iter().map(|l| l.date).max().context("沒有大額交易人")?, &at, "匯入")?;
    for (k, market) in ["twse", "tpex"].into_iter().enumerate() {
        let json = |p: &PathBuf| -> Result<serde_json::Value> { serde_json::from_slice(&read(p)?).with_context(|| format!("{} 不是 JSON", p.display())) };
        let mut n = Vec::new();
        for p in files(&from.join(market), "notice_")? {
            n.extend(parse::attention(&json(&p)?).map_err(|e| anyhow::anyhow!("{}：{e}", p.display()))?);
        }
        store::save_notices(&mut con, &n)?;
        let mut s = Vec::new();
        for p in files(&from.join(market), "punish_")? {
            s.extend(parse::disposition(&json(&p)?).map_err(|e| anyhow::anyhow!("{}：{e}", p.display()))?);
        }
        store::save_dispositions(&mut con, &s)?;
        println!("{}：{} 檔日；{}：{} 次", NOTICES[k], n.len(), DISPOSITIONS[k], s.len());
        for source in [NOTICES[k], DISPOSITIONS[k]] {
            store::mark(&con, source, "2010-01-01".parse()?, last, &at, "匯入")?;
        }
    }
    let mops = from.join("mops");
    for (k, t) in ["_sii.html", "_otc.html"].into_iter().enumerate() {
        let list: Vec<PathBuf> = files(&mops, "buyback_")?.into_iter().filter(|p| p.to_string_lossy().ends_with(t)).collect();
        let mut v = Vec::new();
        for p in &list {
            v.extend(parse::buyback(&String::from_utf8_lossy(&read(p)?)));
        }
        store::save_buybacks(&mut con, &v)?;
        println!("{}：{} 個檔案、{} 次", BUYBACKS[k], list.len(), v.len());
        if let Some(first) = v.iter().map(|s| s.known).min() {
            store::mark(&con, BUYBACKS[k], first, last, &at, "匯入")?;
        }
    }
    for p in files(&from.join("tdcc"), "holders_")? {
        let (d, n) = store::save_holders(&mut con, &String::from_utf8_lossy(&read(&p)?))?;
        store::mark(&con, HOLDERS, d, d, &at, &format!("{n} 檔"))?;
        println!("{HOLDERS}：{d}，{n} 檔");
    }
    con.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); VACUUM;")?;
    Ok(())
}

/// 每晚：每個來源各自從上次讀到的地方讀到今天；一個沒讀到不影響別的
async fn read(dir: &Path, db: &Path) -> Result<()> {
    let mut con = store::open(dir)?;
    let (today, at) = now();
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    let mut failed: Vec<String> = Vec::new();
    let mut ok = 0;
    // 從哪天開始：上次讀到的前幾天；漏太久的，一次最多讀四週（下一晚接著讀）
    let window = |con: &Connection, source: &str| -> Result<(NaiveDate, NaiveDate)> {
        let from = match store::span(con, source)? {
            Some((_, last)) => (last - Days::new(AGAIN)).min(today - Days::new(AGAIN)),
            None => today - Days::new(FIRST),
        };
        Ok((from, today.min(from + Days::new(MAX_DAYS - 1))))
    };
    let mut get = HashMap::new();
    for (site, list) in [
        ("證交所", sources(&con, 0, &window)?),
        ("櫃買中心", sources(&con, 1, &window)?),
        ("公開資訊觀測站", {
            let from = today - Days::new(BUYBACK_BACK);
            BUYBACKS.into_iter().zip(web::buybacks(from, today)).map(|(s, r)| (s, from, today, r)).collect()
        }),
        ("集保結算所", vec![(HOLDERS, today, today, web::holders())]),
    ] {
        for (k, (source, from, to, request)) in list.into_iter().enumerate() {
            if k > 0 {
                tokio::time::sleep(web::GAP).await;
            }
            match web.fetch(&request).await {
                Ok(b) => {
                    get.insert(source, (from, to, b));
                }
                Err(e) => failed.push(format!("{site}的{source}：{e}")),
            }
        }
    }
    for k in 0..2 {
        for (source, notice) in [(NOTICES[k], true), (DISPOSITIONS[k], false)] {
            let Some((from, to, b)) = get.get(source) else { continue };
            let v = serde_json::from_slice(b).map_err(|_| "看不懂回來的內容".to_string());
            let n = v.and_then(|v: serde_json::Value| if notice { parse::attention(&v).map(|n| (n, Vec::new())) } else { parse::disposition(&v).map(|s| (Vec::new(), s)) });
            match n {
                Ok((n, s)) => {
                    store::save_notices(&mut con, &n)?;
                    store::save_dispositions(&mut con, &s)?;
                    store::mark(&con, source, *from, *to, &at, "")?;
                    println!("{source}：{from}～{to}，{} 筆", n.len() + s.len());
                    ok += 1;
                }
                Err(e) => failed.push(format!("{source}：{e}")),
            }
        }
        if let Some((from, to, b)) = get.get(BUYBACKS[k]) {
            let v = parse::buyback(&String::from_utf8_lossy(b));
            // 兩個多月裡一定有公司買回；一筆都沒有多半是網頁改了
            if v.is_empty() {
                failed.push(format!("{}：{from}～{to} 一筆都沒有，網頁可能改了", BUYBACKS[k]));
            } else {
                store::save_buybacks(&mut con, &v)?;
                store::mark(&con, BUYBACKS[k], *from, *to, &at, "")?;
                println!("{}：{} 次", BUYBACKS[k], v.len());
                ok += 1;
            }
        }
    }
    if let Some((_, _, b)) = get.get(HOLDERS) {
        match store::save_holders(&mut con, &String::from_utf8_lossy(b)) {
            Ok((d, n)) => {
                // 一週一次：和上一週接得上才算沒有缺
                let from = store::span(&con, HOLDERS)?.map_or(d, |(_, last)| if d - last <= chrono::TimeDelta::days(9) { last } else { d });
                store::mark(&con, HOLDERS, from, d, &at, &format!("{n} 檔"))?;
                println!("{HOLDERS}：{d} 那一週，{n} 檔");
                ok += 1;
            }
            Err(e) => failed.push(format!("{HOLDERS}：{e}")),
        }
    }
    let (new, same, bad) = read_snaps(&con, &web, today).await;
    println!("只公布當天的官方表：新的 {new} 份、和上次一樣的 {same} 份");
    ok += usize::from(new + same > 0);
    failed.extend(bad);
    if let Err(e) = taifex(&mut con, dir, db, today, &at) {
        failed.push(format!("期交所的行情：{e:#}"));
    }
    if let Err(e) = options_tonight(&mut con, dir, db).await {
        failed.push(format!("當天的{}：{e:#}", marketvol::SOURCE));
    }
    // 盤中指數和委託：最近十二天還沒有的（休市的那幾天網站會說沒有資料）
    let days: Vec<NaiveDate> = (today - Days::new(AGAIN)).iter_days().take_while(|d| *d <= today).filter(|d| d.weekday().number_from_monday() <= 5).collect();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(300);
    let (n, bad) = intraday_days(&mut con, &web, &days, false, web::GAP, until).await?;
    println!("盤中指數和委託：新的 {n} 張");
    ok += usize::from(n > 0);
    failed.extend(bad.into_iter().map(|e| format!("盤中指數和委託：{e}")));
    for f in &failed {
        println!("這次沒讀到——{f}（下次會補）");
    }
    if ok == 0 {
        bail!("每一種都沒讀到（多半是網路不通）");
    }
    Ok(())
}

/// 期交所最近幾天的行情（[`read_snaps`] 收進來的）：期貨和大額交易人歸到每一檔股票，臺指選擇權算成「之後會震多大」
fn taifex(con: &mut Connection, dir: &Path, db: &Path, today: NaiveDate, at: &str) -> Result<()> {
    let from = today - Days::new(AGAIN);
    let mut futures = snaps::days(con, web::FUTURES_DAY, from, today, parse::futures_day, |f| f.date)?;
    let large = snaps::days(con, web::LARGE_DAY, from, today, parse::large_day, |l| l.date)?;
    ensure!(!large.is_empty(), "最近沒有收到期貨大額交易人的表，分不出哪些是股票期貨");
    parse::stocks_only(&mut futures, &large);
    let ends = |mut v: Vec<NaiveDate>| -> Option<(NaiveDate, NaiveDate)> {
        v.sort_unstable();
        Some((*v.first()?, *v.last()?))
    };
    let (a, b) = ends(futures.iter().map(|f| f.date).collect()).context("最近沒有收到期貨行情")?;
    let (stocks, rows) = store::save_futures(con, &futures, &large, &store::closes(db, a)?)?;
    store::mark(con, FUTURES, a, b, at, &format!("{stocks} 檔"))?;
    println!("{FUTURES}：到 {b}，{stocks} 檔、{rows} 檔日");
    if let Some((a, b)) = ends(large.iter().map(|l| l.date).collect()) {
        store::mark(con, LARGE, a, b, at, "")?;
        println!("{LARGE}：到 {b}");
    }
    let quotes = snaps::days(con, web::OPTIONS_DAY, today - Days::new(OPTIONS_AGAIN), today, |b| options::parse_day(b, "TXO"), |q| q.date)?;
    let (a, _) = ends(quotes.iter().map(|q| q.date).collect()).context("最近沒有收到選擇權行情")?;
    let v = marketvol::implied(&quotes, &marketvol::sessions(db)?, &marketvol::closed_days(dir));
    let gap = marketvol::differs(con, &v)?;
    let (b, n) = marketvol::save(con, &v)?;
    store::mark(con, marketvol::SOURCE, a, b, at, &format!("{} 列行情", quotes.len()))?;
    let gap = gap.map_or(String::new(), |(d, x)| format!("；{d} 和之前存的差 {:+.2} 個百分點，換成官方的", 100.0 * x));
    println!("{}：到 {b}，{n} 天、{} 列行情{gap}", marketvol::SOURCE, quotes.len());
    Ok(())
}

/// FinMind 的選擇權行情 → 和期交所的檔案一樣的一列一列（只留一般交易時段）
fn quotes(v: Vec<OptionDaily>) -> Vec<options::Quote> {
    let some = |x: f64| Some(x).filter(|x| *x > 0.0);
    v.into_iter()
        .filter(|r| r.trading_session == "position")
        .map(|r| options::Quote {
            date: r.date,
            call: r.call_put == "call",
            close: some(r.close),
            settle: some(r.settlement_price),
            month: r.contract_date,
            strike: r.strike_price,
            volume: r.volume,
            expiry: None,
        })
        .collect()
}

/// 當天的臺指選擇權：期交所的公開介面隔天早上才有，晚上先向 FinMind 拿（同樣是期交所的行情，1 個請求），官方的到了再換掉
async fn options_tonight(con: &mut Connection, dir: &Path, db: &Path) -> Result<()> {
    let (t, closed) = (clock(), marketvol::closed_days(dir));
    let last = if t.hour() >= TONIGHT { t.date() } else { t.date() - Days::new(1) };
    let until: Option<NaiveDate> = std::env::var(SYNC_UNTIL_ENV).ok().and_then(|s| s.parse().ok());
    let day = session(until.map_or(last, |u| u.min(last)), &closed);
    if marketvol::has(con, day)? {
        return Ok(());
    }
    let q = quotes(FinMindClient::from_env()?.options("TXO", day).await?);
    ensure!(!q.is_empty(), "FinMind 還沒有 {day} 的，先沿用前一天的");
    let (b, _) = marketvol::save(con, &marketvol::implied(&q, &marketvol::sessions(db)?, &closed))?;
    println!("{}：{b} 的先用 FinMind 的（{} 列行情），官方的明天早上到了再換掉", marketvol::SOURCE, q.len());
    Ok(())
}

/// 早上補收期交所前一個交易日的三張表（期貨、大額交易人、選擇權）
async fn late(dir: &Path, db: &Path) -> Result<()> {
    let t = clock();
    let want = session(t.date() - Days::new(1), &marketvol::closed_days(dir));
    let mut con = store::open(dir)?;
    let have = |s: &str| -> Result<bool> { Ok(store::span(&con, s)?.is_some_and(|x| x.1 >= want)) };
    if t.hour() < OUT_BY || (have(FUTURES)? && have(LARGE)?) {
        return Ok(());
    }
    let at = t.format("%Y-%m-%d %H:%M").to_string();
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    for (k, name) in [web::FUTURES_DAY, web::LARGE_DAY, web::OPTIONS_DAY].into_iter().enumerate() {
        if k > 0 {
            tokio::time::sleep(web::HISTORY_GAP).await;
        }
        let url = web::SNAPS.iter().find(|s| s.1 == name).context("沒有這張表")?.2;
        let body = web.small(&web::snap(url)).await.map_err(|e| anyhow::anyhow!("{at} {name}：{e}"))?;
        // 先看期貨那一張換了沒有；還是舊的就下一個小時再看
        if k == 0 && parse::futures_day(&body).iter().map(|f| f.date).max().is_none_or(|d| d < want) {
            println!("{at} 期交所還沒有 {want} 的行情");
            return Ok(());
        }
        snaps::save(&con, name, t.date(), &body)?;
    }
    println!("{at} 收到期交所 {want} 的行情");
    taifex(&mut con, dir, db, t.date(), &at)
}

/// 只公布最新一天的表各收一份：三個網站同時，同一個網站一個一個來。回傳（新的幾份、和上次一樣的幾份、沒讀到的）
async fn read_snaps(con: &Connection, web: &Client, today: NaiveDate) -> (usize, usize, Vec<String>) {
    let site = |name: &'static str| async move {
        let mut got = Vec::new();
        for (k, (_, table, url)) in web::SNAPS.iter().filter(|s| s.0 == name).enumerate() {
            if k > 0 {
                tokio::time::sleep(web::HISTORY_GAP).await;
            }
            got.push((*table, web.small(&web::snap(url)).await));
        }
        got
    };
    let (a, b, c) = tokio::join!(site("證交所"), site("櫃買中心"), site("期交所"));
    let (mut new, mut same, mut failed) = (0, 0, Vec::new());
    for (table, r) in a.into_iter().chain(b).chain(c) {
        match r.map_err(|e| anyhow::anyhow!(e)).and_then(|b| snaps::save(con, table, today, &b)) {
            Ok(true) => new += 1,
            Ok(false) => same += 1,
            Err(e) => failed.push(format!("{table}：{e}")),
        }
    }
    (new, same, failed)
}

/// 盤中指數和委託：這些日子裡還沒有的，照順序一個一個讀，兩個請求開始的時間至少隔 `gap`；
/// 回傳（讀到幾張表、沒讀到的原因）。連續四次沒讀到就停
async fn intraday_days(con: &mut Connection, web: &Client, days: &[NaiveDate], index_only: bool, gap: std::time::Duration, until: std::time::Instant) -> Result<(usize, Vec<String>)> {
    let (mut ok, mut bad, mut failed) = (0, 0, Vec::new());
    let mut next = tokio::time::Instant::now() + gap;
    for d in days {
        let requests = web::intraday(*d);
        for (k, r) in requests.iter().enumerate().take(if index_only { 1 } else { 2 }) {
            if intraday::has(con, *d, k == 1)? {
                continue;
            }
            if std::time::Instant::now() >= until || bad >= 4 {
                return Ok((ok, failed));
            }
            tokio::time::sleep_until(next).await;
            next = tokio::time::Instant::now() + gap;
            let t = web.fetch(r).await.and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).map_err(|_| "看不懂回來的內容".to_string())).and_then(|v| intraday::parse(&v));
            match t {
                Ok(Some(t)) if t.date == *d => {
                    intraday::save(con, &t)?;
                    (ok, bad) = (ok + 1, 0);
                }
                // 休市
                Ok(None) => break,
                Ok(Some(t)) => failed.push(format!("{d} 回的是 {} 的", t.date)),
                Err(e) => {
                    bad += 1;
                    failed.push(format!("{d}：{e}"));
                }
            }
        }
    }
    Ok((ok, failed))
}

/// 補歷史
async fn intraday_history(dir: &Path, db: &Path, since: NaiveDate, minutes: u64, index_only: bool) -> Result<()> {
    let mut days = store::trading_days(db, since)?;
    days.reverse();
    let mut con = store::open(dir)?;
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(60 * minutes);
    for part in days.chunks(100) {
        let (ok, failed) = intraday_days(&mut con, &web, part, index_only, web::HISTORY_GAP, until).await?;
        if ok > 0 || !failed.is_empty() {
            println!("{} 到 {}（{ok} 張）{}", now().1, part[part.len() - 1], if failed.is_empty() { String::new() } else { format!("；沒讀到：{}", failed.join("、")) });
        }
        if std::time::Instant::now() >= until || failed.len() >= 4 {
            break;
        }
    }
    Ok(())
}

/// 每月換股日的股票期貨流動性名單（fincial_app::paper::futures）
pub fn futures_list(dir: &Path, db: &Path, force: bool, as_of: Option<NaiveDate>, days: u64, out: Option<PathBuf>) -> Result<()> {
    use fincial_app::paper::futures;
    if !force && !futures::due(db, dir)? {
        println!("今天不是換股日，或名單已經有了");
        return Ok(());
    }
    let to = as_of.unwrap_or_else(crate::taiwan_today);
    let from = to - Days::new(days);
    // 每晚收的行情；晚幾天才看到的也算（補跑）
    let (con, seen) = (store::open_read(dir)?, to + Days::new(FIRST));
    let mut f = snaps::days(&con, web::FUTURES_DAY, from, seen, parse::futures_day, |f| f.date)?;
    f.retain(|f| (from..=to).contains(&f.date));
    let mut large = snaps::days(&con, web::LARGE_DAY, from, seen, parse::large_day, |l| l.date)?;
    large.retain(|l| (to - Days::new(13)..=to).contains(&l.date));
    ensure!(!large.is_empty(), "{to} 以前兩週沒有收到期貨大額交易人的表，分不出哪些是股票期貨");
    parse::stocks_only(&mut f, &large);
    let n = f.iter().map(|f| f.date).collect::<BTreeSet<_>>().len();
    ensure!(n >= FEWEST_DAYS, "{from}～{to} 只收到 {n} 天的期貨行情，不夠算名單");
    let j = futures::check(&f, &large, &store::closes(db, from)?, &store::codes(&con)?, &futures::universe(db)?, to);
    anyhow::ensure!(j.get("rows").arr().len() >= 30, "只認出 {} 檔有期貨，不完整", j.get("rows").arr().len());
    let path = out.unwrap_or_else(|| dir.join(futures::FILE));
    std::fs::write(&path, fincial_app::stockturn::json::py_dumps(&j, Some(1)))?;
    println!("選股範圍 {} 檔裡 {} 檔有股票期貨 → {}", j.get("universe").f64().unwrap_or(0.0), j.get("rows").arr().len(), path.display());
    Ok(())
}

type Job = (&'static str, NaiveDate, NaiveDate, Request);

/// 上市（0）或上櫃（1）的注意股、處置股
fn sources(con: &Connection, k: usize, window: &impl Fn(&Connection, &str) -> Result<(NaiveDate, NaiveDate)>) -> Result<Vec<Job>> {
    let (a, b) = window(con, NOTICES[k])?;
    let (c, d) = window(con, DISPOSITIONS[k])?;
    let [n, s] = [web::notices(a, b), web::dispositions(c, d)].map(|r| r[k].clone());
    Ok(vec![(NOTICES[k], a, b, n), (DISPOSITIONS[k], c, d, s)])
}

fn list(dir: &Path) -> Result<()> {
    let con = store::open_read(dir)?;
    for source in [FUTURES, LARGE].into_iter().chain(NOTICES).chain(DISPOSITIONS).chain(BUYBACKS).chain([HOLDERS, marketvol::SOURCE]) {
        match store::span(&con, source)? {
            Some((a, b)) => println!("{source}：{a}～{b}"),
            None => println!("{source}：還沒有"),
        }
    }
    for (what, sql) in [("個股期貨", "SELECT count(DISTINCT stock), count(*) FROM futures"), ("注意股", "SELECT count(DISTINCT stock), count(*) FROM notices"), ("盤中指數（日子）", "SELECT count(DISTINCT name), count(DISTINCT day) FROM intraday"), ("處置", "SELECT count(DISTINCT stock), count(*) FROM spells WHERE kind = 1"), ("庫藏股", "SELECT count(DISTINCT stock), count(*) FROM spells WHERE kind = 2")] {
        let (a, b): (i64, i64) = con.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
        println!("{what}：{a} 檔、{b} 筆");
    }
    for (name, first, last, n, size) in snaps::list(&con).unwrap_or_default() {
        println!("{name}：{first}～{last}，{n} 份、{} KB", size / 1024);
    }
    Ok(())
}

pub async fn run(cmd: ExtraCommand, dir: &Path, db: &Path) -> Result<()> {
    match cmd {
        ExtraCommand::Read => read(dir, db).await,
        ExtraCommand::Import { from } => import(dir, db, &from),
        ExtraCommand::Options { from } => import_options(dir, db, &from),
        ExtraCommand::Intraday { since, minutes, index_only } => intraday_history(dir, db, since, minutes, index_only).await,
        ExtraCommand::Snaps => {
            let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
            let (new, same, failed) = read_snaps(&store::open(dir)?, &web, now().0).await;
            println!("只公布當天的官方表：新的 {new} 份、和上次一樣的 {same} 份");
            failed.iter().for_each(|f| println!("這次沒讀到——{f}"));
            Ok(())
        }
        ExtraCommand::Tonight => options_tonight(&mut store::open(dir)?, dir, db).await,
        ExtraCommand::Late => late(dir, db).await,
        ExtraCommand::Market => taifex(&mut store::open(dir)?, dir, db, now().0, &now().1),
        ExtraCommand::List => list(dir),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_last_session_skips_weekends_and_holidays() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        let closed: HashSet<NaiveDate> = [d("2026-12-25")].into();
        assert_eq!(session(d("2026-12-27"), &closed), d("2026-12-24"));
        assert_eq!(session(d("2026-12-28"), &closed), d("2026-12-28"));
        assert_eq!(session(d("2026-12-25"), &HashSet::new()), d("2026-12-25"), "不知道放假就當作有開");
    }

    #[test]
    fn finmind_options_become_the_same_rows() {
        let row = |session: &str, call: &str, close: f64| OptionDaily {
            date: "2026-12-24".parse().unwrap(),
            contract_date: "202612W5".into(),
            strike_price: 28_000.0,
            call_put: call.into(),
            close,
            volume: 3.0,
            settlement_price: 12.5,
            trading_session: session.into(),
        };
        let v = quotes(vec![row("after_market", "call", 9.0), row("position", "call", 0.0), row("position", "put", 8.0)]);
        assert_eq!(v.len(), 2, "盤後的不要");
        assert_eq!((v[0].call, v[0].close, v[0].settle, v[0].month.as_str()), (true, None, Some(12.5), "202612W5"), "0 是沒有成交");
        assert_eq!((v[1].call, v[1].close, v[1].strike, v[1].expiry), (false, Some(8.0), 28_000.0, None));
    }
}

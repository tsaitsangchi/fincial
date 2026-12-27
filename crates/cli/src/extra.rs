//! `fincial extra`：每晚自動讀可能讓個股預測更準的官方資料，和把抓好的歷史檔放進來。

use std::collections::{BTreeSet, HashSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Days, FixedOffset, NaiveDate, NaiveDateTime, Timelike, Utc};
use fincial_app::extra::{self as store, Connection, BUYBACKS, DISPOSITIONS, FUTURES, HOLDERS, LARGE, NOTICES, catalog, parse, snaps};
use fincial_app::marketvol::{self, options};
use fincial_data::extra::{self as web, Client};
use fincial_data::finmind::{FinMindClient, OptionDaily, SYNC_UNTIL_ENV};

#[derive(clap::Subcommand)]
pub enum ExtraCommand {
    /// 收最新一天的（公開的檔都只有最新一天，所以每晚收一份）
    Read,
    /// 把抓好的歷史檔放進來：資料夾裡有 csv、taifex、twse、tpex、mops、tdcc
    Import {
        #[arg(long)]
        from: PathBuf,
    },
    /// 把存好的集保股權分散放進來（資料夾裡一週一個 `holders_日期.csv`，官方的原檔）
    Holders {
        #[arg(long)]
        from: PathBuf,
    },
    /// 把期交所選擇權行情的歷史檔（資料夾裡檔名有 opt 的 CSV）算成每天「之後會震多大」放進來
    Options {
        #[arg(required = true)]
        from: Vec<PathBuf>,
    },
    /// 只公布最新一天的官方表（董監持股、可借券賣出的股數、選擇權 Delta……）現在就收一份
    Snaps,
    /// 現在就看一次官方資料的目錄，有沒有新開放的（每晚的 `read` 每週會看一次）
    Catalog,
    /// 當天的臺指選擇權先向 FinMind 拿一份（已經有了就馬上結束；每晚的 `read` 已經會做）
    Tonight,
    /// 期交所當天的行情隔天早上（約 6:36）才公布：還沒收到前一個交易日的就收一份，收到了馬上結束、不連網（每小時的排程會叫）
    Late,
    /// 把收好的期交所行情重新歸到每一檔股票、重算選擇權的波動（不連網；每晚的 `read` 已經會做）
    Market,
    /// 每種資料有哪一段日子、幾檔
    List,
}

/// 認期貨代碼要比幾天的價錢
const AGAIN: u64 = 12;
/// 期貨行情晚幾天才收到的也算（補跑）
const FIRST: u64 = 27;
/// 選擇權行情往前多算幾天（行情公布以後不會改）
const OPTIONS_AGAIN: u64 = 4;
/// 名單至少要有幾個交易日的期貨行情才算
const FEWEST_DAYS: usize = 15;

/// 期交所的公開介面早上幾點以後才會有前一個交易日的表；晚上幾點以後 FinMind 有當天的選擇權
const OUT_BY: u32 = 7;
const TONIGHT: u32 = 17;
/// 當天的注意股晚上幾點以後才算公布完
const NOTICED: u32 = 20;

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

/// 股權分散的原檔 → `extra.db`；檔名的日期要和內容一樣
fn import_holders(con: &mut Connection, from: &Path, at: &str) -> Result<()> {
    let list = files(from, "holders_")?;
    for p in &list {
        let text = std::fs::read(p).with_context(|| format!("讀不到 {}", p.display()))?;
        let (d, n) = store::save_holders(con, &String::from_utf8_lossy(&text)).with_context(|| p.display().to_string())?;
        ensure!(p.to_string_lossy().contains(&d.format("%Y%m%d").to_string()), "{} 裡是 {d} 的資料", p.display());
        store::mark_weeks(con, at, &format!("{n} 檔"))?;
    }
    if let Some((a, b)) = store::span(con, HOLDERS)? {
        println!("{HOLDERS}：放進 {} 週，{a}～{b} 沒有缺", list.len());
    }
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
    import_holders(&mut con, &from.join("tdcc"), &at)?;
    con.execute_batch("PRAGMA wal_checkpoint(TRUNCATE); VACUUM;")?;
    Ok(())
}

/// 注意股、處置股：這一份是哪一天的。處置股的檔列出最近公布的，永遠算到最近一個交易日；注意股的檔只有當天的——
/// 上櫃的寫了日期（最近一個交易日），上市的是「今天」的，當天沒有開盤、或還沒公布完就是空的，不能當成「沒有人被注意」
fn covers(twse_notice: bool, now: NaiveDateTime, last: NaiveDate) -> Option<NaiveDate> {
    (!twse_notice || (now.date() == last && now.hour() >= NOTICED)).then_some(last)
}

/// 每晚：每個來源各收最新的一份；一個沒讀到不影響別的
async fn read(dir: &Path, db: &Path) -> Result<()> {
    let mut con = store::open(dir)?;
    let (today, at) = now();
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    let mut failed: Vec<String> = Vec::new();
    let mut ok = 0;
    let closed = marketvol::closed_days(dir);
    let last = session(today, &closed);
    let (n, p) = (web::notices(), web::dispositions());
    let texts = |b: Vec<u8>| String::from_utf8(b).map_err(|_| "不是 UTF-8".to_string());
    for k in 0..2 {
        for (source, request, notice) in [(NOTICES[k], &n[k], true), (DISPOSITIONS[k], &p[k], false)] {
            let got = web.small(request).await.and_then(texts).and_then(|t| if notice { parse::attention_csv(&t).map(|n| (n, Vec::new())) } else { parse::disposition_csv(&t).map(|s| (Vec::new(), s)) });
            tokio::time::sleep(web::GAP).await;
            let (n, s) = match got {
                Ok(x) => x,
                Err(e) => {
                    failed.push(format!("{source}：{e}"));
                    continue;
                }
            };
            store::save_notices(&mut con, &n)?;
            store::save_dispositions(&mut con, &s)?;
            // 上櫃注意股的檔寫了日期：照它的
            let day = n.iter().map(|x| x.date).max().or_else(|| covers(notice && k == 0, clock(), last));
            let Some(day) = day else {
                println!("{source}：今天沒有開盤或還沒公布完，不算");
                continue;
            };
            // 和前一個交易日接得上才算沒有缺
            let from = store::span(&con, source)?.map_or(day, |(_, l)| if l >= session(day - Days::new(1), &closed) { l.min(day) } else { day });
            store::mark(&con, source, from, day, &at, "")?;
            println!("{source}：到 {day}，{} 筆", n.len() + s.len());
            ok += 1;
        }
    }
    let holders = web.fetch(&web::holders()).await;
    match holders {
        Err(e) => failed.push(format!("集保結算所的{HOLDERS}：{e}")),
        Ok(b) => match store::save_holders(&mut con, &String::from_utf8_lossy(&b)) {
            Ok((d, n)) => {
                store::mark_weeks(&con, &at, &format!("{n} 檔"))?;
                println!("{HOLDERS}：{d} 那一週，{n} 檔");
                ok += 1;
            }
            Err(e) => failed.push(format!("{HOLDERS}：{e}")),
        },
    }
    let (new, same, bad) = read_snaps(&con, &web, today).await;
    println!("只公布當天的官方表：新的 {new} 份、和上次一樣的 {same} 份");
    ok += usize::from(new + same > 0);
    failed.extend(bad);
    if catalog::due(&con, today)? {
        failed.extend(look_for_new(&mut con, &web, today, &at).await?);
    }
    if let Err(e) = taifex(&mut con, dir, db, today, &at) {
        failed.push(format!("期交所的行情：{e:#}"));
    }
    if let Err(e) = options_tonight(&mut con, dir, db).await {
        failed.push(format!("當天的{}：{e:#}", marketvol::SOURCE));
    }
    for f in &failed {
        println!("這次沒讀到——{f}");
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

/// 早上補收前一天的行情：上市權證的成交、期交所的三張表（期貨、大額交易人、選擇權）
async fn late(dir: &Path, db: &Path) -> Result<()> {
    let t = clock();
    if t.hour() < OUT_BY {
        return Ok(());
    }
    let closed = marketvol::closed_days(dir);
    let mut con = store::open(dir)?;
    let warrants = warrants_late(&con, t, &closed).await;
    let want = session(t.date() - Days::new(1), &closed);
    let have = |s: &str| -> Result<bool> { Ok(store::span(&con, s)?.is_some_and(|x| x.1 >= want)) };
    if have(FUTURES)? && have(LARGE)? {
        return warrants;
    }
    let at = t.format("%Y-%m-%d %H:%M").to_string();
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    for (k, name) in [web::FUTURES_DAY, web::LARGE_DAY, web::OPTIONS_DAY].into_iter().enumerate() {
        if k > 0 {
            tokio::time::sleep(web::SNAP_GAP).await;
        }
        let url = web::SNAPS.iter().find(|s| s.1 == name).context("沒有這張表")?.2;
        let body = web.small(&web::snap(url)).await.map_err(|e| anyhow::anyhow!("{at} {name}：{e}"))?;
        // 先看期貨那一張換了沒有；還是舊的就下一個小時再看
        if k == 0 && parse::futures_day(&body).iter().map(|f| f.date).max().is_none_or(|d| d < want) {
            println!("{at} 期交所還沒有 {want} 的行情");
            return warrants;
        }
        snaps::save(&con, name, t.date(), &body)?;
    }
    println!("{at} 收到期交所 {want} 的行情");
    taifex(&mut con, dir, db, t.date(), &at)?;
    warrants
}

/// 上市權證的每日成交只留一天，而且隔天早上才有：昨天有開盤、今天還沒收過就收一份（星期六早上收星期五的）
async fn warrants_late(con: &Connection, t: NaiveDateTime, closed: &HashSet<NaiveDate>) -> Result<()> {
    let day = t.date() - Days::new(1);
    if session(day, closed) != day || snaps::last_seen(con, web::WARRANTS_DAY)? == Some(t.date()) {
        return Ok(());
    }
    let at = t.format("%Y-%m-%d %H:%M");
    let url = web::SNAPS.iter().find(|s| s.1 == web::WARRANTS_DAY).context("沒有這張表")?.2;
    let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
    let body = web.small(&web::snap(url)).await.map_err(|e| anyhow::anyhow!("{at} {}：{e}", web::WARRANTS_DAY))?;
    let body = parse::traded_only(&body).map_err(|e| anyhow::anyhow!("{at} {}：{e}", web::WARRANTS_DAY))?;
    let n = parse::warrants_day(&body).iter().filter(|w| w.date == day).count();
    if n == 0 {
        println!("{at} 還沒有 {day} 的{}", web::WARRANTS_DAY);
    } else {
        snaps::save(con, web::WARRANTS_DAY, t.date(), &body)?;
        println!("{at} 收到 {day} 的{}：{n} 檔有成交", web::WARRANTS_DAY);
    }
    Ok(())
}

/// 自己發現的新表存檔用的名字
fn found_name(i: &catalog::Item) -> String {
    format!("{}：{}", i.site, i.name)
}

/// 看一次官方資料的目錄（`fincial_app::extra::catalog`）：新開放的表是一檔股票一列的，從今天起每晚收一份。回傳沒讀到的
async fn look_for_new(con: &mut Connection, web: &Client, today: NaiveDate, at: &str) -> Result<Vec<String>> {
    let (mut failed, mut new, mut total) = (Vec::new(), Vec::new(), 0);
    for (site, url, base) in web::CATALOGS {
        let got = web.small(&web::snap(url)).await.map_err(|e| anyhow::anyhow!(e)).and_then(|b| if base.is_empty() { catalog::datasets(site, &b) } else { catalog::tables(site, base, &b) });
        match got {
            Ok(v) => {
                total += v.len();
                new.extend(catalog::news(con, &v, today)?);
            }
            Err(e) => failed.push(format!("{site}的目錄：{e}")),
        }
    }
    let names: Vec<String> = new.iter().map(found_name).collect();
    println!("官方資料的目錄：{total} 種，{}", if names.is_empty() { "沒有新開放的".into() } else { format!("新開放的 {} 種：{}", names.len(), names.join("、")) });
    for i in catalog::undecided(con, today)? {
        tokio::time::sleep(web::SNAP_GAP).await;
        match web.small(&web::snap(&i.url)).await {
            Ok(b) if catalog::per_stock(&b) => {
                snaps::save(con, &found_name(&i), today, &b)?;
                catalog::keep(con, &i)?;
                println!("  從今天起每晚收一份：{}", found_name(&i));
            }
            Ok(_) => println!("  不是一檔股票一列的（或今天是空的），先不收：{}", found_name(&i)),
            Err(e) => failed.push(format!("{}：{e}", found_name(&i))),
        }
    }
    if total > 0 {
        catalog::looked(con, today, at)?;
    }
    Ok(failed)
}

/// 只公布最新一天的表各收一份：四個網站同時，同一個網站一個一個來。回傳（新的幾份、和上次一樣的幾份、沒讀到的）
async fn read_snaps(con: &Connection, web: &Client, today: NaiveDate) -> (usize, usize, Vec<String>) {
    let mut failed = Vec::new();
    let found = catalog::kept(con).unwrap_or_else(|e| {
        failed.push(format!("自己發現的新表：{e}"));
        Vec::new()
    });
    // 上市權證的成交有好幾萬列：早上收過就不再抓
    let have = snaps::last_seen(con, web::WARRANTS_DAY).ok().flatten() == Some(today);
    let site = |name: &'static str| {
        let own = web::SNAPS.iter().filter(move |s| s.0 == name && !(have && s.1 == web::WARRANTS_DAY)).map(|s| (s.1.to_string(), s.2.to_string()));
        let list: Vec<(String, String)> = own.chain(found.iter().filter(|i| i.site == name).map(|i| (found_name(i), i.url.clone()))).collect();
        async move {
            let mut got = Vec::new();
            for (k, (table, url)) in list.into_iter().enumerate() {
                if k > 0 {
                    tokio::time::sleep(web::SNAP_GAP).await;
                }
                got.push((table, web.small(&web::snap(&url)).await));
            }
            got
        }
    };
    let (a, b, c, d) = tokio::join!(site("證交所"), site("櫃買中心"), site("期交所"), site(web::DEPOSITORY));
    let (mut new, mut same) = (0, 0);
    let json = a.into_iter().chain(b).chain(c).map(|x| (x, false));
    for ((table, r), csv) in json.chain(d.into_iter().map(|x| (x, true))) {
        let keep = if csv { snaps::save_csv } else { snaps::save };
        let r = r.and_then(|b| if table == web::WARRANTS_DAY { parse::traded_only(&b) } else { Ok(b) });
        match r.map_err(|e| anyhow::anyhow!(e)).and_then(|b| keep(con, &table, today, &b)) {
            Ok(true) => new += 1,
            Ok(false) => same += 1,
            Err(e) => failed.push(format!("{table}：{e}")),
        }
    }
    (new, same, failed)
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
        ExtraCommand::Holders { from } => import_holders(&mut store::open(dir)?, &from, &now().1),
        ExtraCommand::Options { from } => import_options(dir, db, &from),
        ExtraCommand::Snaps => {
            let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
            let (new, same, failed) = read_snaps(&store::open(dir)?, &web, now().0).await;
            println!("只公布當天的官方表：新的 {new} 份、和上次一樣的 {same} 份");
            failed.iter().for_each(|f| println!("這次沒讀到——{f}"));
            Ok(())
        }
        ExtraCommand::Catalog => {
            let web = Client::new().map_err(|e| anyhow::anyhow!(e))?;
            let (today, at) = now();
            look_for_new(&mut store::open(dir)?, &web, today, &at).await?.iter().for_each(|f| println!("這次沒讀到——{f}"));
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
    fn an_empty_notice_file_only_counts_on_a_trading_evening() {
        let (d, t) = (|s: &str| s.parse::<NaiveDate>().unwrap(), |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap());
        assert_eq!(covers(true, t("2026-12-24 22:31"), d("2026-12-24")), Some(d("2026-12-24")));
        assert_eq!(covers(true, t("2026-12-24 15:00"), d("2026-12-24")), None, "還沒公布完");
        assert_eq!(covers(true, t("2026-12-26 22:31"), d("2026-12-24")), None, "放假");
        assert_eq!(covers(false, t("2026-12-26 08:00"), d("2026-12-24")), Some(d("2026-12-24")));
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

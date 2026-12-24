//! `fincial extra`：每晚自動讀可能讓個股預測更準的官方資料，和把抓好的歷史檔放進來。

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Days, FixedOffset, NaiveDate, Utc};
use fincial_app::extra::{self as store, Connection, BUYBACKS, DISPOSITIONS, FUTURES, HOLDERS, LARGE, NOTICES, parse};
use fincial_data::extra::{self as web, Client, MAX_DAYS, Request};

#[derive(clap::Subcommand)]
pub enum ExtraCommand {
    /// 讀到今天（從上次讀到的地方往前多讀幾天，補更正和漏掉的）
    Read,
    /// 把抓好的歷史檔放進來：資料夾裡有 csv、taifex、twse、tpex、mops、tdcc
    Import {
        #[arg(long)]
        from: PathBuf,
    },
    /// 每種資料有哪一段日子、幾檔
    List,
}

/// 每次往前多讀幾天：更正、晚公布的，和認期貨代碼要比幾天的價錢
const AGAIN: u64 = 12;
/// 第一次讀（沒有匯入歷史）從幾天前開始
const FIRST: u64 = 27;
/// 庫藏股照決議日查，往回查久一點（一次請求）
const BUYBACK_BACK: u64 = 70;

fn now() -> (NaiveDate, String) {
    let t = Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區"));
    (t.date_naive(), t.format("%Y-%m-%d %H:%M").to_string())
}

/// 資料夾裡檔名這樣開頭的檔案（照檔名排）
fn files(dir: &Path, prefix: &str) -> Result<Vec<PathBuf>> {
    let mut v: Vec<PathBuf> = std::fs::read_dir(dir).with_context(|| format!("沒有 {}", dir.display()))?.filter_map(|e| Some(e.ok()?.path())).collect();
    v.retain(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && !n.ends_with(".part")));
    v.sort();
    Ok(v)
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
        ("期交所", {
            let ((a, b), (c, d)) = (window(&con, FUTURES)?, window(&con, LARGE)?);
            // 大額交易人要和行情同一段日子才歸得到股票
            let (from, to) = (a.min(c), b.min(d));
            vec![(FUTURES, from, to, web::futures(from, to)), (LARGE, from, to, web::large_traders(from, to))]
        }),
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
    // 期貨
    if let Some((from, to, f)) = get.get(FUTURES) {
        let futures = parse::futures(f);
        let large = get.get(LARGE).map(|l| parse::large_traders(&l.2)).unwrap_or_default();
        let last = |v: Vec<NaiveDate>| v.into_iter().max();
        match last(futures.iter().map(|f| f.date).collect()) {
            None => failed.push(format!("{FUTURES}：{from}～{to} 沒有內容")),
            Some(d) => {
                let (stocks, rows) = store::save_futures(&mut con, &futures, &large, &store::closes(db, *from)?)?;
                store::mark(&con, FUTURES, *from, d, &at, &format!("{stocks} 檔"))?;
                println!("{FUTURES}：到 {d}，{stocks} 檔、{rows} 檔日");
                ok += 1;
                if let Some(d) = last(large.iter().map(|l| l.date).collect()) {
                    store::mark(&con, LARGE, *from, d, &at, "")?;
                    println!("{LARGE}：到 {d}");
                    ok += 1;
                }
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
    for f in &failed {
        println!("這次沒讀到——{f}（下次會補）");
    }
    if ok == 0 {
        bail!("每一種都沒讀到（多半是網路不通）");
    }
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
    for source in [FUTURES, LARGE].into_iter().chain(NOTICES).chain(DISPOSITIONS).chain(BUYBACKS).chain([HOLDERS]) {
        match store::span(&con, source)? {
            Some((a, b)) => println!("{source}：{a}～{b}"),
            None => println!("{source}：還沒有"),
        }
    }
    for (what, sql) in [("個股期貨", "SELECT count(DISTINCT stock), count(*) FROM futures"), ("注意股", "SELECT count(DISTINCT stock), count(*) FROM notices"), ("處置", "SELECT count(DISTINCT stock), count(*) FROM spells WHERE kind = 1"), ("庫藏股", "SELECT count(DISTINCT stock), count(*) FROM spells WHERE kind = 2")] {
        let (a, b): (i64, i64) = con.query_row(sql, [], |r| Ok((r.get(0)?, r.get(1)?)))?;
        println!("{what}：{a} 檔、{b} 筆");
    }
    Ok(())
}

pub async fn run(cmd: ExtraCommand, dir: &Path, db: &Path) -> Result<()> {
    match cmd {
        ExtraCommand::Read => read(dir, db).await,
        ExtraCommand::Import { from } => import(dir, db, &from),
        ExtraCommand::List => list(dir),
    }
}

//! `fincial feeds`：讀書頁「每晚自動讀的 RSS」。抓取在 `fincial_data::feeds`，解析和存檔在 `fincial_app::feeds`。

use std::path::Path;

use anyhow::{Result, bail, ensure};
use chrono::{FixedOffset, Utc};
use fincial_app::feeds::scout::{self, Verdict};
use fincial_app::feeds::{self, Kind, Names, Source, cards};

fn now() -> String {
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    Utc::now().with_timezone(&tw).format("%Y-%m-%d %H:%M").to_string()
}

/// 同時最多讀幾個網站
const AT_ONCE: usize = 10;
/// 同一個網站兩次之間隔幾秒（arXiv 要求 3 秒最多一次）
const SAME_SITE: u64 = 4;

/// 同時最多跑 `most` 件，全部跑完才回來（順序是跑完的順序）
async fn at_most<T: Send + 'static, F: Future<Output = T> + Send + 'static>(jobs: impl IntoIterator<Item = F>, most: usize) -> Result<Vec<T>> {
    let mut left = jobs.into_iter();
    let mut set = tokio::task::JoinSet::new();
    for j in left.by_ref().take(most) {
        set.spawn(j);
    }
    let mut out = Vec::new();
    while let Some(r) = set.join_next().await {
        out.push(r?);
        if let Some(j) = left.next() {
            set.spawn(j);
        }
    }
    Ok(out)
}

/// 要一篇一篇抓的網頁
enum Page {
    /// 網站清單裡的文章
    Article(String),
    /// RSS 裡只有標題或簡介的文章
    Fill(feeds::Item),
    /// GitHub 專案、Hugging Face 模型的說明
    Card(cards::Card),
}

impl Page {
    /// 記在「看過了」裡的網址，和實際要抓的網址
    fn urls(&self) -> (&str, &str) {
        match self {
            Page::Article(u) => (u, u),
            Page::Fill(it) => (&it.link, &it.link),
            Page::Card(c) => (&c.page, &c.readme),
        }
    }

    /// 抓到的變成一則；`None`＝不是文章
    fn item(&self, bytes: &[u8]) -> Option<feeds::Item> {
        match self {
            Page::Article(u) => feeds::page_item(u, bytes),
            Page::Fill(it) => Some(feeds::fill(it, bytes)),
            Page::Card(c) => cards::card_item(c, bytes),
        }
    }
}

/// 一個網頁讀完：（看過的網址, 讀到的那一則, 連到哪些網站）
type Seen = (String, Option<feeds::Item>, std::collections::BTreeSet<String>);

/// 一個來源的網頁一篇一篇讀（隔 2 秒）。網頁不存在、不給看的記下來不再抓；其他原因沒抓到的留到下次
async fn read_pages(s: &'static Source, pages: Vec<Page>) -> Vec<Seen> {
    let mut out = Vec::new();
    for p in pages {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let (seen, url) = p.urls();
        let mut linked = Default::default();
        let it = match fincial_data::feeds::get(url, s.hosts).await {
            Ok(b) => {
                linked = scout::mentioned(&b);
                p.item(&b)
            }
            Err(e) if ["401", "403", "404", "410"].iter().any(|n| e.ends_with(n)) => match &p {
                Page::Fill(it) => Some(it.clone()),
                _ => None,
            },
            Err(_) => continue,
        };
        out.push((seen.to_string(), it, linked));
    }
    out
}

/// 讀一次：`hourly`＝只讀「只留最近半天」的公告和新聞，公告今天的讀過了就不再讀。一個來源沒讀到不影響其他來源；全部都沒讀到才算失敗
pub async fn read(dir: &Path, db: &Path, hourly: bool) -> Result<()> {
    let mut sources = {
        let con = feeds::open(dir)?;
        let (mut v, at) = (feeds::all(&con)?, now());
        v.retain(|s| !hourly || (s.hourly && !feeds::had_today(&con, s, &at).unwrap_or(false)));
        v
    };
    sources.shrink_to_fit();
    let names = Names::load(db)?;
    // 1. 每個來源的清單：不同網站同時讀，同一個網站的來源排隊。GitHub、Hugging Face 有好幾份清單（隔 7 秒，GitHub 一分鐘最多查 10 次）
    let mut sites: Vec<Vec<(usize, &'static Source)>> = Vec::new();
    for (i, s) in sources.iter().copied().enumerate() {
        match sites.iter_mut().find(|v| v[0].1.hosts[0] == s.hosts[0]) {
            Some(v) => v.push((i, s)),
            None => sites.push(vec![(i, s)]),
        }
    }
    let lists = at_most(
        sites.into_iter().map(|site| async move {
            let mut out = Vec::new();
            for (k, (i, s)) in site.into_iter().enumerate() {
                if k > 0 {
                    tokio::time::sleep(std::time::Duration::from_secs(SAME_SITE)).await;
                }
                let mut r = fincial_data::feeds::get(s.url, s.hosts).await.map(|b| vec![b]);
                if let (Ok(v), Some(urls)) = (&mut r, cards::lists_of(s)) {
                    for url in &urls[1..] {
                        tokio::time::sleep(std::time::Duration::from_secs(7)).await;
                        v.extend(fincial_data::feeds::get(url, s.hosts).await);
                    }
                }
                out.push((i, r));
            }
            out
        }),
        AT_ONCE,
    )
    .await?;
    let mut got: Vec<Option<Result<Vec<Vec<u8>>, String>>> = sources.iter().map(|_| None).collect();
    for (i, r) in lists.into_iter().flatten() {
        got[i] = Some(r);
    }

    // 2. 清單變成文章；只有標題、簡介的列出還沒讀過的網頁
    let mut con = feeds::open(dir)?;
    let mut items: Vec<Result<Vec<feeds::Item>, String>> = Vec::new();
    let mut todo: Vec<(usize, Vec<Page>)> = Vec::new();
    let mut linked: Vec<(&'static Source, std::collections::BTreeSet<String>)> = Vec::new();
    for (i, (s, r)) in sources.iter().zip(got).enumerate() {
        let r = r.unwrap_or_else(|| Err("沒有讀到".into()));
        items.push(match r {
            Err(e) => Err(e),
            Ok(v) => {
                linked.push((s, scout::mentioned(&v[0])));
                let mut pages: Vec<Page> = Vec::new();
                let r = if let Some((_, under)) = feeds::SITEMAPS.iter().find(|x| x.0 == s.key) {
                    match feeds::sitemap(&v[0], s.url) {
                        Ok(list) => {
                            pages = feeds::pages_due(&con, &list, under, feeds::pages_a_night(s))?.into_iter().map(Page::Article).collect();
                            Ok(Vec::new())
                        }
                        Err(e) => Err(e),
                    }
                } else if cards::lists_of(s).is_some() {
                    match cards::cards(&v[0]) {
                        Ok(first) => {
                            let lists: Vec<_> = std::iter::once(first).chain(v[1..].iter().filter_map(|b| cards::cards(b).ok())).collect();
                            pages = cards::cards_due(&con, &lists)?.into_iter().map(Page::Card).collect();
                            Ok(Vec::new())
                        }
                        Err(e) => Err(e),
                    }
                } else if s.kind == Kind::Notice {
                    feeds::notices(&v[0])
                } else if s.key == "hfpapers" {
                    cards::papers(&v[0])
                } else {
                    match feeds::parse(&v[0]) {
                        Ok(list) if feeds::full_pages(s) => {
                            pages = feeds::items_due(&con, s, list)?.into_iter().map(Page::Fill).collect();
                            Ok(Vec::new())
                        }
                        r => r,
                    }
                };
                if !pages.is_empty() {
                    todo.push((i, pages));
                }
                r
            }
        });
    }

    // 3. 網頁：不同來源同時讀，一個來源一篇一篇讀
    let at = now();
    let jobs = todo.into_iter().map(|(i, pages)| {
        let s = sources[i];
        async move { (i, read_pages(s, pages).await) }
    });
    for (i, seen) in at_most(jobs, AT_ONCE).await? {
        for (url, it, hosts) in seen {
            linked.push((sources[i], hosts));
            feeds::save_page(&con, sources[i], &url, &at, it.as_ref())?;
            if let Ok(v) = &mut items[i] {
                v.extend(it);
            }
        }
    }

    // 4. 記下文章裡提到哪些別的網站（每週自己找新網站用），存起來
    for (s, hosts) in &linked {
        scout::note(&con, s, hosts, &at)?;
    }
    let (mut added, mut failed) = (0, 0);
    for (s, r) in sources.iter().zip(items) {
        match r {
            Ok(items) => {
                let v = feeds::save(&mut con, s, &items, &names, &at)?;
                added += v.added;
                println!(
                    "{}：{} 則，新的 {} 則{}",
                    s.name,
                    v.items,
                    v.added,
                    if v.gap { "（上次讀到的已經不在清單上，中間可能漏了幾則）" } else { "" }
                );
            }
            Err(e) => {
                failed += 1;
                feeds::save_error(&con, s, &e, &at)?;
                println!("{}：這次沒讀到（{e}）", s.name);
            }
        }
    }
    if !hourly {
        let books = feeds::update_books(dir, &con, &at)?;
        println!("{}", if books.is_empty() { "教學文章沒有新的，書庫不動".into() } else { format!("放進書庫：{}", books.join("、")) });
    }
    println!("合計新的 {added} 則");
    if failed == sources.len() {
        bail!("{failed} 個來源都沒讀到（多半是網路不通）");
    }
    Ok(())
}

/// 看一個別人推薦的網站：准不准讀、有沒有 RSS、題目對不對、讀不讀得到正文。一個網站隔 2 秒問一次，最多 8 次
async fn look(host: &str, today: chrono::NaiveDate) -> Verdict {
    // 首頁、RSS、文章只能在這個網站和它的子網域
    let own = |url: &str| url.strip_prefix("https://").and_then(|u| u.split('/').next()).filter(|h| *h == host || h.ends_with(&format!(".{host}"))).map(str::to_string);
    let get = |url: String| async move {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let Some(h) = own(&url) else { return Err("在別的網站上".to_string()) };
        fincial_data::feeds::get(&url, &[&h, host, &format!("www.{host}")]).await
    };
    let gone = |e: &str| ["404", "410"].iter().any(|n| e.ends_with(n));
    let rules = match get(format!("https://{host}/robots.txt")).await {
        Ok(b) => String::from_utf8_lossy(&b).into_owned(),
        Err(e) if gone(&e) => String::new(),
        Err(e) if e.ends_with("401") || e.ends_with("403") => return Verdict::No("不讓程式看 robots.txt".into()),
        Err(e) => return Verdict::Later(e),
    };
    if let Err(e) = scout::robots(&rules, &["/"]) {
        return Verdict::No(e);
    }
    let feeds = match get(format!("https://{host}/")).await {
        Ok(b) => match scout::home(&b, host) {
            Ok(v) => v,
            Err(e) => return Verdict::No(e),
        },
        Err(e) if e.contains("回應 4") || e.contains("不在名單上") => return Verdict::No(format!("首頁讀不到（{e}）")),
        Err(e) => return Verdict::Later(e),
    };
    let mut why = "沒有 RSS".to_string();
    for url in feeds {
        let path = url.splitn(4, '/').nth(3).map_or_else(|| "/".to_string(), |p| format!("/{p}"));
        if let Err(e) = scout::robots(&rules, &[&path]) {
            why = e;
            continue;
        }
        let Ok(b) = get(url.clone()).await else { continue };
        let trial = match scout::judge(&b, host, today) {
            Ok(t) => t,
            Err(e) => {
                why = e;
                continue;
            }
        };
        if let Some(page) = &trial.page {
            let path = page.splitn(4, '/').nth(3).map_or_else(|| "/".to_string(), |p| format!("/{p}"));
            if let Err(e) = scout::robots(&rules, &[&path]) {
                return Verdict::No(e);
            }
            match get(page.clone()).await {
                Ok(b) if scout::readable(page, &b) => {}
                Ok(_) => return Verdict::No("RSS 沒有全文，網頁也讀不到正文".into()),
                Err(e) => return Verdict::No(format!("RSS 沒有全文，網頁讀不到（{e}）")),
            }
        }
        return Verdict::Read(url, trial);
    }
    Verdict::No(why)
}

/// 每週一次：從讀過的文章裡找大家推薦的網站，看過合格的加進每晚讀的清單（規則見 `fincial_app::feeds::scout`）。`force`＝還沒滿一週也找
pub async fn find_sites(dir: &Path, force: bool) -> Result<()> {
    let con = feeds::open(dir)?;
    let (at, today) = (now(), crate::taiwan_today());
    if !force && !scout::due(&con, today)? {
        return Ok(());
    }
    println!("===== 自己找新網站 {at}");
    scout::review(&con, today)?.iter().for_each(|l| println!("{l}"));
    let list = scout::candidates(&con, today)?;
    println!("別的來源推薦、還沒看過的網站 {} 個；這次最多看 {} 個，投資和 AI 最多各加 {} 個", list.len(), scout::LOOKS, scout::EACH);
    let (mut looked, mut added) = (0, Vec::new());
    for c in list {
        let enough = |k: Kind| added.iter().filter(|x| **x == k).count() >= scout::EACH;
        if looked == scout::LOOKS || scout::full(&con)? || (enough(Kind::Article) && enough(Kind::Ai)) {
            break;
        }
        if enough(c.kind) {
            continue;
        }
        let v = look(&c.host, today).await;
        looked += 1;
        if let Verdict::Read(_, t) = &v {
            // 推薦的是一種，自己寫的是另一種，而那一種這週已經加過了：不記，下週再看
            if enough(t.kind) {
                println!("下週再看 {}：這一種這週加過了", c.host);
                continue;
            }
            added.push(t.kind);
        }
        println!("{}", scout::save(&con, &c.host, &c.by, &v, &at)?);
    }
    scout::done(&con, looked, added.len(), &at)?;
    println!("看了 {looked} 個，加了 {} 個", added.len());
    Ok(())
}

/// 使用者不要讀的（只有核心 AI 自己找到的可以這樣拿掉）
pub fn drop_site(dir: &Path, key: &str) -> Result<()> {
    ensure!(scout::drop(&feeds::open(dir)?, key, crate::taiwan_today())?, "沒有自己找到、正在讀的 {key}");
    println!("不再讀 {key}，也不會再加回來");
    Ok(())
}

/// 列出每個來源最近讀的情形
pub fn list(dir: &Path, db: &Path) -> Result<()> {
    let v = feeds::page(dir, &Names::load(db)?, crate::taiwan_today())?;
    for s in v["sources"].as_array().into_iter().flatten() {
        let last = &s["last"];
        let state = match (last["at"].as_str(), last["error"].as_str()) {
            (None, _) => "還沒讀過".to_string(),
            (Some(at), Some(e)) if !e.is_empty() => format!("{at} 沒讀到（{e}）"),
            (Some(at), _) => format!("{at} 讀了 {} 則", last["items"]),
        };
        println!("[{}] {}（{}）：共存 {} 則，今天新的 {} 則；{state}", s["kind"].as_str().unwrap_or(""), s["name"].as_str().unwrap_or(""), s["about"].as_str().unwrap_or(""), s["total"], s["today"]);
    }
    let all = feeds::all(&feeds::open(dir)?)?;
    let n = |k: Kind| all.iter().filter(|s| s.kind == k).count();
    println!("其中 {} 個教學來源、{} 個 AI 研究來源的文章會放進書庫，問問題時找得到", n(Kind::Article), n(Kind::Ai));
    Ok(())
}

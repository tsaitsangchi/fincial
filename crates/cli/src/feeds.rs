//! `fincial feeds`：讀書頁「每晚自動讀的 RSS」。抓取在 `fincial_data::feeds`，解析和存檔在 `fincial_app::feeds`。

use std::path::Path;

use anyhow::{Result, bail};
use chrono::{FixedOffset, Utc};
use fincial_app::feeds::{self, Kind, Names, SOURCES, Source, cards};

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

/// 一個網頁讀完：（看過的網址, 讀到的那一則）
type Seen = (String, Option<feeds::Item>);

/// 一個來源的網頁一篇一篇讀（隔 2 秒）。網頁不存在、不給看的記下來不再抓；其他原因沒抓到的留到下次
async fn read_pages(s: &'static Source, pages: Vec<Page>) -> Vec<Seen> {
    let mut out = Vec::new();
    for p in pages {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let (seen, url) = p.urls();
        let it = match fincial_data::feeds::get(url, s.hosts).await {
            Ok(b) => p.item(&b),
            Err(e) if ["401", "403", "404", "410"].iter().any(|n| e.ends_with(n)) => match &p {
                Page::Fill(it) => Some(it.clone()),
                _ => None,
            },
            Err(_) => continue,
        };
        out.push((seen.to_string(), it));
    }
    out
}

/// 讀一次：`hourly`＝只讀「只留最近半天」的公告和新聞。一個來源沒讀到不影響其他來源；全部都沒讀到才算失敗
pub async fn read(dir: &Path, db: &Path, hourly: bool) -> Result<()> {
    let sources: Vec<&'static Source> = SOURCES.iter().filter(|s| s.hourly || !hourly).collect();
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
    for (i, (s, r)) in sources.iter().zip(got).enumerate() {
        let r = r.unwrap_or_else(|| Err("沒有讀到".into()));
        items.push(match r {
            Err(e) => Err(e),
            Ok(v) => {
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
                } else if s.key == "hfpapers" {
                    cards::papers(&v[0])
                } else {
                    match feeds::parse(&v[0]) {
                        Ok(list) if feeds::FULL_PAGES.contains(&s.key) => {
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
        for (url, it) in seen {
            feeds::save_page(&con, sources[i], &url, &at, it.as_ref())?;
            if let Ok(v) = &mut items[i] {
                v.extend(it);
            }
        }
    }

    // 4. 存起來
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
    let n = |k: Kind| SOURCES.iter().filter(|s| s.kind == k).count();
    println!("其中 {} 個教學來源、{} 個 AI 研究來源的文章會放進書庫，問問題時找得到", n(Kind::Article), n(Kind::Ai));
    Ok(())
}

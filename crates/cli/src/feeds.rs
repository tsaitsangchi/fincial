//! `fincial feeds`：讀書頁「每晚自動讀的 RSS」。抓取在 `fincial_data::feeds`，解析和存檔在 `fincial_app::feeds`。

use std::path::Path;

use anyhow::{Result, bail};
use chrono::{FixedOffset, Utc};
use fincial_app::feeds::{self, Kind, Names, SOURCES, Source, cards};

fn now() -> String {
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    Utc::now().with_timezone(&tw).format("%Y-%m-%d %H:%M").to_string()
}

/// 讀一次：`hourly`＝只讀「只留最近半天」的公告和新聞。一個來源沒讀到不影響其他來源；全部都沒讀到才算失敗
pub async fn read(dir: &Path, db: &Path, hourly: bool) -> Result<()> {
    let sources: Vec<&'static Source> = SOURCES.iter().filter(|s| s.hourly || !hourly).collect();
    let names = Names::load(db)?;
    // 不同網站同時抓，一個網站只有一個請求
    let mut jobs = tokio::task::JoinSet::new();
    for (i, s) in sources.iter().copied().enumerate() {
        // 同一個網站的第二個來源晚一點再抓（arXiv 要求 3 秒最多一次）
        let wait = 4 * sources[..i].iter().filter(|x| x.hosts[0] == s.hosts[0]).count() as u64;
        jobs.spawn(async move {
            tokio::time::sleep(std::time::Duration::from_secs(wait)).await;
            (i, fincial_data::feeds::get(s.url, s.hosts).await)
        });
    }
    let mut got: Vec<Option<Result<Vec<u8>, String>>> = sources.iter().map(|_| None).collect();
    while let Some(r) = jobs.join_next().await {
        let (i, r) = r?;
        got[i] = Some(r);
    }
    let mut con = feeds::open(dir)?;
    let at = now();
    let (mut added, mut failed) = (0, 0);
    for (s, r) in sources.iter().zip(got) {
        let r = r.unwrap_or_else(|| Err("沒有讀到".into()));
        let r = if let Some((_, under)) = feeds::SITEMAPS.iter().find(|x| x.0 == s.key) {
            match r.and_then(|b| feeds::sitemap(&b)) {
                Ok(list) => Ok(read_pages(&con, s, &list, under, &at).await?),
                Err(e) => Err(e),
            }
        } else if let Some(urls) = cards::lists_of(s) {
            match r.and_then(|b| cards::cards(&b)) {
                Ok(first) => Ok(read_cards(&con, s, first, &urls[1..], &at).await?),
                Err(e) => Err(e),
            }
        } else if s.key == "hfpapers" {
            r.and_then(|b| cards::papers(&b))
        } else {
            r.and_then(|b| feeds::parse(&b))
        };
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

/// 只有網站清單的來源：還沒看過的文章一篇一篇抓（隔 2 秒）；一篇沒抓到就留到下次
async fn read_pages(con: &feeds::Connection, s: &Source, list: &[(String, String)], under: &[&str], at: &str) -> Result<Vec<feeds::Item>> {
    let mut out = Vec::new();
    for url in feeds::pages_due(con, list, under)? {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let Ok(b) = fincial_data::feeds::get(&url, s.hosts).await else { continue };
        let it = feeds::page_item(&url, &b);
        feeds::save_page(con, s, &url, at, it.as_ref())?;
        out.extend(it);
    }
    Ok(out)
}

/// GitHub 專案、Hugging Face 模型：其他幾種題目的清單（隔 7 秒，GitHub 一分鐘最多查 10 次），再一個一個讀說明（隔 2 秒）。
/// 說明不存在的記下來不再抓；其他原因沒抓到的留到下次
async fn read_cards(con: &feeds::Connection, s: &Source, first: Vec<cards::Card>, more: &[&str], at: &str) -> Result<Vec<feeds::Item>> {
    let mut lists = vec![first];
    for url in more {
        tokio::time::sleep(std::time::Duration::from_secs(7)).await;
        if let Ok(v) = fincial_data::feeds::get(url, s.hosts).await.and_then(|b| cards::cards(&b)) {
            lists.push(v);
        }
    }
    let mut out = Vec::new();
    for c in cards::cards_due(con, &lists)? {
        tokio::time::sleep(std::time::Duration::from_secs(2)).await;
        let it = match fincial_data::feeds::get(&c.readme, s.hosts).await {
            Ok(b) => cards::card_item(&c, &b),
            Err(e) if ["401", "403", "404"].iter().any(|n| e.ends_with(n)) => None,
            Err(_) => continue,
        };
        feeds::save_page(con, s, &c.page, at, it.as_ref())?;
        out.extend(it);
    }
    Ok(out)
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

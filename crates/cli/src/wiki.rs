//! `fincial wiki`：把維基百科的投資、股市預測、AI 條目讀進書庫。網路在 `fincial_data::wiki`，挑選和合書在 `fincial_app::wiki`。

use std::path::Path;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::{FixedOffset, Utc};
use fincial_app::wiki::{self, Page};
use fincial_data::wiki::{INTROS, Lang, Wiki};

fn now() -> String {
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    Utc::now().with_timezone(&tw).format("%Y-%m-%d %H:%M").to_string()
}

/// 接著上次讀到的地方讀，最多 `minutes` 分鐘；沒有該讀的就馬上結束。只存檔，不動書庫（[`books`] 才放）
pub async fn read(dir: &Path, minutes: u64) -> Result<()> {
    let until = Instant::now() + Duration::from_secs(minutes * 60);
    let mut con = wiki::open(dir)?;
    let Some(_only) = wiki::only_reader(dir)? else {
        println!("已經有另一個程式在讀維基百科，這次不讀");
        return Ok(());
    };
    // 哪些不放的規則可能改過：先照現在的重新挑，才知道還有哪些全文要讀
    wiki::review(&mut con)?;
    let mut w = Wiki::new().map_err(anyhow::Error::msg)?;
    let left = || Instant::now() < until;
    let mut why = None;
    'read: {
        for lang in [Lang::Zh, Lang::En] {
            for (topic, cat, depth) in wiki::categories_due(&con, lang.code(), &now())? {
                if !left() {
                    break 'read;
                }
                match w.members(lang, cat, depth).await {
                    Ok(v) => wiki::save_members(&mut con, lang.code(), topic, cat, &v, &now())?,
                    Err(e) => {
                        why = Some(e);
                        break 'read;
                    }
                }
            }
        }
        for lang in [Lang::Zh, Lang::En] {
            for ids in wiki::intros_due(&con, lang.code(), &now())?.chunks(INTROS) {
                if !left() {
                    break 'read;
                }
                match w.intros(lang, ids).await {
                    Ok(v) => {
                        let pages: Vec<Page> = v
                            .into_iter()
                            .map(|p| Page { id: p.id, title: p.title, shown: p.shown, url: p.url, lead: p.lead, redirects: p.redirects, other: p.other })
                            .collect();
                        wiki::save_intros(&mut con, lang.code(), ids, &pages, &now())?;
                    }
                    Err(e) => {
                        why = Some(e);
                        break 'read;
                    }
                }
            }
        }
        for (code, id) in wiki::bodies_in_order(&con, &[Lang::Zh.code(), Lang::En.code()])? {
            if !left() {
                break 'read;
            }
            let lang = if code == Lang::Zh.code() { Lang::Zh } else { Lang::En };
            match w.full(lang, id).await {
                Ok(t) => wiki::save_body(&con, code, id, &t, &now())?,
                Err(e) => {
                    why = Some(e);
                    break 'read;
                }
            }
        }
    }
    println!("問了 {} 次", w.requests);
    if let Some(e) = &why {
        println!("這次先讀到這裡，下次接著讀：{e}");
    }
    list(dir)
}

/// 讀到的條目合成書放進書庫（沒有新的就不動）
pub fn books(dir: &Path) -> Result<()> {
    let mut con = wiki::open(dir)?;
    let changed = wiki::review(&mut con)?;
    if changed > 0 {
        println!("照現在的規則重新挑過：{changed} 個條目改了");
    }
    let made = wiki::update_books(dir, &con, &now())?;
    println!("{}", if made.is_empty() { "沒有新讀到的，書庫不動".into() } else { format!("放進書庫 {} 本：{}", made.len(), made.join("、")) });
    Ok(())
}

pub fn list(dir: &Path) -> Result<()> {
    let con = wiki::open(dir)?;
    for (lang, name) in [("zh", "中文"), ("en", "英文")] {
        let [all, lead, skip, body] = wiki::progress(&con, lang)?;
        println!("{name}：分類裡 {all} 個條目，讀了 {lead} 個的開頭（人物、公司等 {skip} 個不放），{body} 個讀了全文，還有 {} 個", wiki::bodies_due(&con, lang)?.len());
    }
    Ok(())
}

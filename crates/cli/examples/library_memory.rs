//! 書庫佔多少記憶體（量一次用，不改任何檔案）：書（段落文字）、索引（詞的段落表）各佔多少。
//! 用法：cargo run --release --example library_memory -p fincial-cli [-- 只量前幾本 [--check]]
use std::path::Path;
use std::sync::Arc;

use fincial_app::library::{self, index::Index};

/// malloc 的帳：用著多少、直接向系統要的大塊多少；RSS 再多出來的，就是空著卻沒還給系統的（零碎）。
/// malloc 自己的「空著」也算進已經還給系統的位置，不能直接當零碎看
fn malloc_line() -> String {
    // 放到檔案的書庫讀過的部分（檔案快取）也算在 RSS 裡，零碎要用程式自己佔的（RssAnon）算
    library::malloc_usage_mb().map_or(String::new(), |(used, _, big)| {
        format!("；malloc 用著 {used:.0} MB、大塊 {big:.0} MB，空著沒還約 {:.0} MB", (anon_mb() - used - big).max(0.0))
    })
}

fn anon_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with("RssAnon:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).unwrap_or(0.0) / 1e3
}

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0.0);
    pages * 4096.0 / 1e6
}

/// RSS 分兩種：程式自己佔的（RssAnon，系統收不回）、檔案快取（RssFile，放到檔案的書庫讀過的部分，記憶體不夠時系統可以收回）
fn rss_split() -> String {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).unwrap_or(0.0);
    format!("程式自己佔 {:.0} MB、檔案快取 {:.0} MB", kb("RssAnon:") / 1e3, kb("RssFile:") / 1e3)
}

fn main() {
    // 和網頁版、每日更新一樣的記憶體設定（FINCIAL_NO_TUNE=1 時不設，量預設的樣子）
    if std::env::var_os("FINCIAL_NO_TUNE").is_none() {
        fincial_app::library::tune_memory();
    }
    let dir = Path::new("data");
    let r0 = rss_mb();
    let t = std::time::Instant::now();
    let cat = library::load_catalog(dir);
    let mut books: Vec<Arc<library::Book>> = cat
        .books
        .iter()
        .filter(|m| m.status == library::Status::Read)
        .take(std::env::args().nth(1).and_then(|x| x.parse().ok()).unwrap_or(usize::MAX))
        .filter_map(|m| library::load_book(dir, &m.id))
        .map(|mut b| {
            // 和網頁版一樣：一本讀完就把段落文字放到檔案（FINCIAL_LIBRARY_SPILL=0 時不放）
            if library::spill::enabled() {
                library::spill_book_text(dir, &mut b);
            }
            Arc::new(b)
        })
        .collect();
    library::release_free_memory();
    let r1 = rss_mb();
    println!("書 {} 本：RSS {:.0} → {:.0} MB（+{:.0}），{:.0} 秒{}", books.len(), r0, r1, r1 - r0, t.elapsed().as_secs_f64(), malloc_line());
    let (mut n_p, mut text, mut text_cap, mut defs, mut rules, mut counts, mut chapters) = (0usize, 0usize, 0usize, 0usize, 0usize, 0usize, 0usize);
    for b in &books {
        n_p += b.passages.len();
        text += b.passages.iter().map(|p| p.text.get().len()).sum::<usize>();
        text_cap += b.passages.iter().map(|p| p.text.stored_len()).sum::<usize>();
        defs += b.definitions.len();
        rules += b.rules.len();
        counts += b.counts.len() + b.terms.len();
        chapters += b.chapters.len();
    }
    println!(
        "  段落 {n_p}（每段結構 {} 位元組）、文字 {:.0} MB（壓縮後放 {:.0} MB）、名詞解釋 {defs}、規則 {rules}、詞 {counts}、章 {chapters}",
        std::mem::size_of::<library::Passage>(),
        text as f64 / 1e6,
        text_cap as f64 / 1e6
    );
    let t = std::time::Instant::now();
    let mut ix = Index::build(&books);
    library::release_free_memory();
    let r2 = rss_mb();
    println!("索引：RSS {:.0} → {:.0} MB（+{:.0}），{:.0} 秒{}", r1, r2, r2 - r1, t.elapsed().as_secs_f64(), malloc_line());
    // 和網頁版一樣：段落文字、段落表放到檔案（FINCIAL_LIBRARY_SPILL=0 時不放，量原本的樣子）
    if library::spill::enabled() {
        let t = std::time::Instant::now();
        let sp = library::spill_library(dir, &mut books, &mut ix);
        library::release_free_memory();
        let r = rss_mb();
        println!(
            "放到檔案：文字 {:.0} MB、段落表 {:.0} MB、標題 {:.1} MB，{:.1} 秒；RSS {:.0} → {:.0} MB（{}）{}",
            sp.text as f64 / 1e6,
            sp.postings as f64 / 1e6,
            sp.titles as f64 / 1e6,
            t.elapsed().as_secs_f64(),
            r2,
            r,
            rss_split(),
            malloc_line()
        );
    }
    let terms = ix.postings.len();
    let entries = ix.postings.entries();
    let bt: usize = ix.book_terms.iter().map(|s| s.len()).sum();
    println!(
        "  詞 {terms}（字串 {:.0} MB）、段落表 {entries} 筆、詞表共約 {:.0} MB；標題詞 {}／{} 筆（{:.0} MB）、書 {}、docs {}、重點詞 {bt}",
        ix.postings.word_bytes() as f64 / 1e6,
        ix.postings.heap_bytes() as f64 / 1e6,
        ix.title_postings.len(),
        ix.title_postings.entries(),
        ix.title_postings.heap_bytes() as f64 / 1e6,
        ix.book_docs.len(),
        ix.docs.len()
    );
    let one = ix.postings.iter().filter(|(_, l)| l.len() == 1).count();
    println!("  只出現在一段的詞 {one}（{:.0}%）", one as f64 * 100.0 / terms.max(1) as f64);
    // 對照：照 2026-12-15 以前的作法（HashMap<String, Vec>）重建段落表，每個詞查到的要一模一樣
    if std::env::args().any(|a| a == "--check") {
        let mut plain: std::collections::HashMap<String, Vec<(u32, u16)>> = std::collections::HashMap::new();
        let mut d = 0u32;
        for b in &books {
            for p in &b.passages {
                for (t, n) in fincial_app::library::index::passage_terms(&p.text.get()).1 {
                    plain.entry(t).or_default().push((d, n));
                }
                d += 1;
            }
        }
        let same = plain.len() == ix.postings.len()
            && plain.iter().all(|(t, l)| ix.postings.get(t).is_some_and(|g| g.len() == l.len() && g.iter().zip(l).all(|(a, b)| a == *b)));
        println!("  和原本的作法對照：詞 {} 個，{}", plain.len(), if same { "每個詞的段落表都一模一樣" } else { "有不一樣" });
        let pass = books.iter().enumerate().all(|(bi, b)| {
            (0..b.passages.len() as u32).all(|pi| ix.doc_of(&b.id, pi).is_some_and(|d| ix.docs[d as usize] == (bi as u32, pi)))
                && ix.doc_of(&b.id, b.passages.len() as u32).is_none()
        });
        println!("  （書, 第幾段）→ 段落編號：{}", if pass { "全部對" } else { "有錯" });
    }
    drop(ix);
    library::release_free_memory();
    let r3 = rss_mb();
    println!("放掉索引：RSS {:.0} MB（−{:.0}；{}）{}", r3, r2 - r3, rss_split(), malloc_line());
    drop(books);
    library::release_free_memory();
    println!("放掉書：RSS {:.0} MB{}", rss_mb(), malloc_line());
}

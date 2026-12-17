//! 書庫的找法有沒有變（量一次用，不改任何檔案）：建好索引後用固定的 2,000 個問題找一次，印出結果的指紋、花的時間和記憶體。
//! 改索引的存法前後各跑一次，指紋要一模一樣（2026-12-16 壓縮段落表時用）。
//! 用法：cargo run --release --example library_search_check -p fincial-cli [-- 只用前幾本]
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use fincial_app::library::{
    self,
    index::{Index, Params, Scratch, passage_terms},
};

fn rss_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/statm").unwrap_or_default();
    let pages: f64 = s.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0.0);
    pages * 4096.0 / 1e6
}

/// 程式自己佔的（RssAnon）、檔案快取（RssFile）MB
fn rss_split() -> (f64, f64) {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = |k: &str| s.lines().find(|l| l.starts_with(k)).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).unwrap_or(0.0);
    (kb("RssAnon:") / 1e3, kb("RssFile:") / 1e3)
}

fn peak_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<f64>().ok()).unwrap_or(0.0) / 1e3
}

/// 結果的指紋（FNV-1a）：段落編號和分數的每一個位元都算進去
struct Fnv(u64);

impl Fnv {
    fn add(&mut self, x: u64) {
        for b in x.to_le_bytes() {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }
}

fn main() {
    // 和網頁版、每日更新一樣的記憶體設定（FINCIAL_NO_TUNE=1 時不設，量預設的樣子）
    if std::env::var_os("FINCIAL_NO_TUNE").is_none() {
        fincial_app::library::tune_memory();
    }
    let dir = Path::new("data");
    let t = Instant::now();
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
    println!("書 {} 本：RSS {r1:.0} MB，{:.0} 秒", books.len(), t.elapsed().as_secs_f64());
    let t = Instant::now();
    let mut ix = Index::build(&books);
    library::release_free_memory();
    let r2 = rss_mb();
    println!(
        "索引：{:.0} 秒，RSS {r1:.0} → {r2:.0} MB（+{:.0}），到這裡最多 {:.0} MB；段落表 {} 筆，詞表約 {:.0} MB",
        t.elapsed().as_secs_f64(),
        r2 - r1,
        peak_mb(),
        ix.postings.entries(),
        ix.postings.heap_bytes() as f64 / 1e6
    );
    // 和網頁版一樣：段落文字、段落表放到檔案（FINCIAL_LIBRARY_SPILL=0 時不放）。指紋要和不放時一模一樣
    if library::spill::enabled() {
        let t = Instant::now();
        let sp = library::spill_library(dir, &mut books, &mut ix);
        library::release_free_memory();
        let (anon, file) = rss_split();
        println!(
            "放到檔案：文字 {:.0} MB、段落表 {:.0} MB，{:.1} 秒；RSS {:.0} MB（程式自己佔 {anon:.0}、檔案快取 {file:.0}）",
            sp.text as f64 / 1e6,
            sp.postings as f64 / 1e6,
            t.elapsed().as_secs_f64(),
            rss_mb()
        );
    }

    // 固定的 2,000 個問題：照固定的亂數挑段落，從那一段的詞（照字排好）裡再照固定的亂數挑 6 個（常見、少見的都有）
    let all: Vec<(usize, usize)> = books.iter().enumerate().flat_map(|(b, bk)| (0..bk.passages.len()).map(move |i| (b, i))).collect();
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    let mut qs: Vec<Vec<(String, f64)>> = Vec::new();
    while qs.len() < 2000 {
        let (b, i) = all[(next() % all.len() as u64) as usize];
        let mut ts: Vec<String> = passage_terms(&books[b].passages[i].text.get()).1.into_keys().collect();
        if ts.is_empty() {
            continue;
        }
        ts.sort();
        let q: Vec<(String, f64)> = (0..6).map(|_| (ts[(next() % ts.len() as u64) as usize].clone(), 1.0)).collect();
        qs.push(q);
    }
    let fp = queries(&ix, &qs);
    let (anon, file) = rss_split();
    println!("指紋 {fp:016x}；最多用 {:.0} MB；最後 RSS {:.0} MB（程式自己佔 {anon:.0}、檔案快取 {file:.0}）", peak_mb(), rss_mb());

    // 2026-12-17 存好的索引：存到 FINCIAL_CHECK_SAVED 指的資料夾、放掉建好的、讀回來再找一次，指紋要一模一樣
    if let Some(sd) = std::env::var_os("FINCIAL_CHECK_SAVED") {
        let sd = std::path::PathBuf::from(sd);
        let key = library::saved::key(&[("check".to_string(), 1)]);
        let t = Instant::now();
        library::saved::save(&sd, &key, &ix).expect("存不了");
        let t_save = t.elapsed().as_secs_f64();
        drop(ix);
        library::release_free_memory();
        let (anon0, _) = rss_split();
        let t = Instant::now();
        let back = library::saved::load(&sd, &key, &books).expect("讀不回來");
        library::release_free_memory();
        let t_load = t.elapsed().as_secs_f64();
        let (anon, file) = rss_split();
        println!(
            "存好的索引：存 {t_save:.1} 秒、讀回來 {t_load:.1} 秒；程式自己佔 {anon0:.0} → {anon:.0} MB、檔案快取 {file:.0} MB"
        );
        let fp2 = queries(&back, &qs);
        println!("讀回來的指紋 {fp2:016x}：{}", if fp2 == fp { "和剛建好的一模一樣" } else { "不一樣！" });
        assert_eq!(fp, fp2, "讀回來的索引找到的不一樣");
    }
}

/// 用固定的問題找一次，回傳結果的指紋（印出花的時間）
fn queries(ix: &Index, qs: &[Vec<(String, f64)>]) -> u64 {
    let p = Params::default();
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    let mut sc = Scratch::default();

    let t = Instant::now();
    let mut hits: Vec<Vec<u32>> = Vec::with_capacity(qs.len());
    for q in qs {
        let r = ix.top(q, p, 20, &mut sc);
        for &(d, s) in &r {
            h.add(u64::from(d));
            h.add(s.to_bits());
        }
        hits.push(r.into_iter().map(|x| x.0).collect());
    }
    let t_top = t.elapsed().as_secs_f64();

    let t = Instant::now();
    for q in qs {
        for (d, s) in ix.top_titled_by(q, p, 0.5, true, 20, &mut sc) {
            h.add(u64::from(d));
            h.add(s.to_bits());
        }
    }
    let t_title = t.elapsed().as_secs_f64();

    // 一段一段算分數（查一個詞在某一段幾次；補鄰段用的那條路）：找到的段落和它的下一段
    let t = Instant::now();
    let mut n_parts = 0usize;
    for (q, hs) in qs.iter().zip(&hits) {
        for &d in hs {
            for e in [d, d + 1] {
                if (e as usize) < ix.docs.len() {
                    let (a, b, c) = ix.doc_parts3(q, p, e);
                    h.add(a.to_bits());
                    h.add(b.to_bits());
                    h.add(c.to_bits());
                    n_parts += 1;
                }
            }
        }
    }
    let t_parts = t.elapsed().as_secs_f64();

    // 每個詞都要有的找法（讀書頁「搜尋電子書」數每本書提到幾段）：每題前兩個詞
    let t = Instant::now();
    let mut n_all = 0usize;
    for q in qs {
        let terms: Vec<String> = q.iter().take(2).map(|x| x.0.clone()).collect();
        for (d, s) in ix.with_all(&terms, p) {
            h.add(u64::from(d));
            h.add(s.to_bits());
            n_all += 1;
        }
    }
    let t_all = t.elapsed().as_secs_f64();

    println!(
        "2000 題：前 20 段 {t_top:.2} 秒、加標題 {t_title:.2} 秒、一段一段算 {n_parts} 次 {t_parts:.2} 秒、每個詞都要有（{n_all} 段）{t_all:.2} 秒"
    );
    h.0
}

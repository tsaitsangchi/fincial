//! 建好的索引存在 data/library_index/<代號>/，書沒變就直接用（2026-12-17，使用者說「優化此系統記憶體」）。
//!
//! 原本每次載入書庫都重新斷詞、建索引：全書庫 1,158 本要 2–3 分鐘，最多佔約 2.4 GB 記憶體。網頁版重開、
//! 每晚的書庫閉環、閉環跑完後網頁版換新（AI 核心的設定改了也要整個重新載入）都會再建一次。
//! 存起來以後，書沒變就把存好的檔對應進來（用到才讀，見 [`super::spill`]），只重建「詞 → 第幾個詞」的雜湊表。
//!
//! 代號 = 影響索引內容的原始碼（斷詞、重點詞、建索引、存檔格式）＋ 每本書 book.json 的內容（照載入的順序）。
//! 程式或任何一本書改了，代號就不同：重新建、重新存，不會用到舊的。
//! 存的時候先寫進暫存資料夾、每個檔同步到磁碟、再一次改名成代號，所以只會看到完整的；讀的時候再檢查長度和檢查碼，
//! 不合就當作沒有（重建）。最多留最近用過的 [`KEEP`] 份。
//!
//! 只有 unix（和 [`super::spill`] 一樣）、而且書夠多（[`MIN_BOOKS`]）才存：只載入幾本書的（例如寫程式用的 Rust 文件）
//! 建一次很快，存了反而把全書庫的那份擠掉。

use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions, TryLockError};
use std::hash::{DefaultHasher, Hasher};
use std::io::{self, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime};

use serde::{Deserialize, Serialize};

use super::Book;
use super::index::Index;
use super::postings::Postings;

/// 放存好的索引的資料夾（在 data/ 底下）
pub const DIR: &str = "library_index";
/// 最多留幾份（最近用過的）
pub const KEEP: usize = 2;
/// 書至少這麼多本才存
pub const MIN_BOOKS: usize = 100;
/// 存檔格式的版本（格式改了就加一）
const FORMAT: u32 = 1;
const META: &str = "meta.json";
/// 正在建索引的鎖檔（[`build_lock`]）；名字以 `.` 開頭，清舊索引時不會碰到
const BUILD_LOCK: &str = ".build.lock";
/// 等別的程式建好最多等這麼久（建一次約 3 分鐘）
const BUILD_WAIT: Duration = Duration::from_secs(20 * 60);

/// 影響索引內容的原始碼：改了任何一個字，存好的索引就不用（重新建）
fn code_stamp() -> u64 {
    let mut h = DefaultHasher::new();
    for src in [include_str!("index.rs"), include_str!("postings.rs"), include_str!("text.rs"), include_str!("understand.rs"), include_str!("mod.rs"), include_str!("saved.rs")] {
        h.write(src.as_bytes());
        h.write_u8(0xff);
    }
    h.finish()
}

/// 一本書 book.json 的內容的檢查碼
pub fn content_hash(raw: &[u8]) -> u64 {
    let mut h = DefaultHasher::new();
    h.write(raw);
    h.finish()
}

/// 這一份書（照載入的順序：書的代號、book.json 的檢查碼）的索引代號
pub fn key(books: &[(String, u64)]) -> String {
    let mut h = DefaultHasher::new();
    h.write_u64(code_stamp());
    h.write_u32(FORMAT);
    h.write_usize(books.len());
    for (id, c) in books {
        h.write(id.as_bytes());
        h.write_u8(0);
        h.write_u64(*c);
    }
    format!("{:016x}", h.finish())
}

#[derive(Serialize, Deserialize)]
struct Meta {
    format: u32,
    key: String,
    n_docs: usize,
    n_chapters: usize,
    avg_len_bits: u64,
    title_avg_bits: u64,
    body_words: usize,
    body_entries: usize,
    title_words: usize,
    title_entries: usize,
    /// 書的代號、第一段的段落編號、段數（照第一段排）
    book_docs: Vec<(String, u32, u32)>,
    /// 每本書重點詞斷出來的詞（排好）
    book_terms: Vec<Vec<String>>,
    /// 每個檔的長度和檢查碼
    files: Vec<(String, u64, u64)>,
}

/// 寫一個檔（經過檢查碼），同步到磁碟；回傳（長度, 檢查碼）
fn write_file(path: &Path, body: &dyn Fn(&mut dyn Write) -> io::Result<()>) -> io::Result<(u64, u64)> {
    struct Hashing<W> {
        inner: W,
        h: DefaultHasher,
        n: u64,
    }
    impl<W: Write> Write for Hashing<W> {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            let k = self.inner.write(buf)?;
            self.h.write(&buf[..k]);
            self.n += k as u64;
            Ok(k)
        }
        fn flush(&mut self) -> io::Result<()> {
            self.inner.flush()
        }
    }
    let file = File::create(path)?;
    let mut w = Hashing { inner: BufWriter::with_capacity(1 << 20, &file), h: DefaultHasher::new(), n: 0 };
    body(&mut w)?;
    w.flush()?;
    let (n, sum) = (w.n, w.h.finish());
    drop(w);
    file.sync_all()?;
    Ok((n, sum))
}

fn write_u32s(path: &Path, xs: impl Iterator<Item = u32> + Clone) -> io::Result<(u64, u64)> {
    write_file(path, &|w| {
        let mut buf = Vec::with_capacity(1 << 16);
        for x in xs.clone() {
            buf.extend_from_slice(&x.to_le_bytes());
            if buf.len() >= 1 << 16 {
                w.write_all(&buf)?;
                buf.clear();
            }
        }
        w.write_all(&buf)
    })
}

fn read_u32s(path: &Path, n: usize) -> Option<Vec<u32>> {
    let raw = fs::read(path).ok()?;
    (raw.len() == 4 * n).then(|| raw.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect())
}

fn read_pairs(path: &Path, n: usize) -> Option<Vec<(u32, u32)>> {
    let xs = read_u32s(path, 2 * n)?;
    Some(xs.chunks_exact(2).map(|c| (c[0], c[1])).collect())
}

/// 檔案的檢查碼（讀整個檔）
fn file_sum(path: &Path) -> io::Result<(u64, u64)> {
    let mut f = File::open(path)?;
    let mut h = DefaultHasher::new();
    let mut buf = vec![0u8; 1 << 20];
    let mut n = 0u64;
    loop {
        let k = io::Read::read(&mut f, &mut buf)?;
        if k == 0 {
            break;
        }
        h.write(&buf[..k]);
        n += k as u64;
    }
    Ok((n, h.finish()))
}

/// 存好的這一份在哪裡（`data_dir` 是 data/）
pub fn path_of(data_dir: &Path, key: &str) -> PathBuf {
    data_dir.join(DIR).join(key)
}

/// 同時只有一個程式在建索引：拿到鎖才建，丟掉這個值（或程式結束）就放開。拿到以後要再看一次有沒有存好的，
/// 剛才等的那個程式多半已經建好、存好了。
/// 2026-12-22：每晚 AI 核心那一圈提早和同步同時跑以後，程式有更新的晚上會和剛重開的網頁版一起重建，各要約 3 分鐘、2.4 GB。
/// 等太久或這個檔案系統不能鎖就回傳 `None`，照舊自己建（結果一樣，只是多花時間）
pub fn build_lock(data_dir: &Path) -> Option<File> {
    let root = data_dir.join(DIR);
    fs::create_dir_all(&root).ok()?;
    let f = OpenOptions::new().create(true).truncate(false).write(true).open(root.join(BUILD_LOCK)).ok()?;
    let start = Instant::now();
    loop {
        match f.try_lock() {
            Ok(()) => return Some(f),
            Err(TryLockError::WouldBlock) if start.elapsed() < BUILD_WAIT => std::thread::sleep(Duration::from_millis(300)),
            Err(_) => return None,
        }
    }
}

/// 把建好的索引存起來（已經有人存好同一份就不再存）。回傳存好的資料夾
pub fn save(data_dir: &Path, key: &str, ix: &Index) -> io::Result<PathBuf> {
    let root = data_dir.join(DIR);
    fs::create_dir_all(&root)?;
    remove_stale_tmp(&root);
    let fin = root.join(key);
    if fin.join(META).exists() {
        return Ok(fin);
    }
    let nanos = SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let tmp = root.join(format!(".tmp-{}-{nanos}", std::process::id()));
    fs::create_dir_all(&tmp)?;
    let written = (|| -> io::Result<()> {
        let mut files: Vec<(String, u64, u64)> = Vec::new();
        let mut put = |name: &str, body: &dyn Fn(&mut dyn Write) -> io::Result<()>| -> io::Result<()> {
            let (n, sum) = write_file(&tmp.join(name), body)?;
            files.push((name.to_string(), n, sum));
            Ok(())
        };
        ix.postings.save_parts("body", &mut put)?;
        ix.title_postings.save_parts("title", &mut put)?;
        for (name, xs) in [("lens", &ix.lens), ("ch_of", &ix.ch_of), ("title_lens", &ix.title_lens)] {
            let (n, sum) = write_u32s(&tmp.join(name), xs.iter().copied())?;
            files.push((name.to_string(), n, sum));
        }
        for (name, xs) in [("docs", &ix.docs), ("ch_docs", &ix.ch_docs)] {
            let (n, sum) = write_u32s(&tmp.join(name), xs.iter().flat_map(|&(a, b)| [a, b]))?;
            files.push((name.to_string(), n, sum));
        }
        let mut book_docs: Vec<(String, u32, u32)> = ix.book_docs.iter().map(|(id, &(first, n))| (id.clone(), first, n)).collect();
        book_docs.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let book_terms: Vec<Vec<String>> = ix
            .book_terms
            .iter()
            .map(|s| {
                let mut v: Vec<String> = s.iter().cloned().collect();
                v.sort();
                v
            })
            .collect();
        let meta = Meta {
            format: FORMAT,
            key: key.to_string(),
            n_docs: ix.docs.len(),
            n_chapters: ix.ch_docs.len(),
            avg_len_bits: ix.avg_len.to_bits(),
            title_avg_bits: ix.title_avg.to_bits(),
            body_words: ix.postings.len(),
            body_entries: ix.postings.entries(),
            title_words: ix.title_postings.len(),
            title_entries: ix.title_postings.entries(),
            book_docs,
            book_terms,
            files,
        };
        let json = serde_json::to_vec(&meta).map_err(io::Error::other)?;
        write_file(&tmp.join(META), &|w| w.write_all(&json))?;
        File::open(&tmp)?.sync_all()
    })();
    if let Err(e) = written {
        let _ = fs::remove_dir_all(&tmp);
        return Err(e);
    }
    if let Err(e) = fs::rename(&tmp, &fin) {
        let _ = fs::remove_dir_all(&tmp);
        // 別的程式（網頁版、每晚的閉環）同時存好了同一份
        if !fin.join(META).exists() {
            return Err(e);
        }
    }
    let _ = File::open(&root).and_then(|d| d.sync_all());
    prune(&root, key);
    Ok(fin)
}

/// 讀存好的索引；沒有、不完整、和這些書對不上時是 None（呼叫的人重建）。`books` 要和存的時候同一份、同一個順序。
/// 有這一份但讀不了（例如磁碟出錯、檔案被改過）就刪掉：不然存的時候看到它已經在就不再存，每次都要重建
pub fn load(data_dir: &Path, key: &str, books: &[Arc<Book>]) -> Option<Index> {
    let d = path_of(data_dir, key);
    if !d.exists() {
        return None;
    }
    let ix = read_saved(&d, key, books);
    if ix.is_none() {
        let _ = fs::remove_dir_all(&d);
    }
    ix
}

fn read_saved(d: &Path, key: &str, books: &[Arc<Book>]) -> Option<Index> {
    let meta: Meta = serde_json::from_slice(&fs::read(d.join(META)).ok()?).ok()?;
    let n_docs: usize = books.iter().map(|b| b.passages.len()).sum();
    let n_chapters: usize = books.iter().map(|b| b.chapters.len()).sum();
    if meta.format != FORMAT
        || meta.key != key
        || meta.n_docs != n_docs
        || meta.n_chapters != n_chapters
        || meta.book_docs.len() != books.len()
        || meta.book_terms.len() != books.len()
    {
        return None;
    }
    for (name, n, sum) in &meta.files {
        if file_sum(&d.join(name)).ok()? != (*n, *sum) {
            return None;
        }
    }
    let postings = Postings::open_parts(&d, "body").ok()?;
    let title_postings = Postings::open_parts(&d, "title").ok()?;
    if (postings.len(), postings.entries(), title_postings.len(), title_postings.entries()) != (meta.body_words, meta.body_entries, meta.title_words, meta.title_entries) {
        return None;
    }
    let ix = Index {
        docs: read_pairs(&d.join("docs"), n_docs)?,
        lens: read_u32s(&d.join("lens"), n_docs)?,
        avg_len: f64::from_bits(meta.avg_len_bits),
        postings,
        book_docs: meta.book_docs.into_iter().map(|(id, first, n)| (id, (first, n))).collect::<HashMap<_, _>>(),
        book_terms: meta.book_terms.into_iter().map(|v| v.into_iter().collect::<HashSet<_>>()).collect(),
        ch_of: read_u32s(&d.join("ch_of"), n_docs)?,
        ch_docs: read_pairs(&d.join("ch_docs"), n_chapters)?,
        title_postings,
        title_lens: read_u32s(&d.join("title_lens"), n_chapters)?,
        title_avg: f64::from_bits(meta.title_avg_bits),
    };
    if books.iter().any(|b| !ix.book_docs.contains_key(&b.id)) {
        return None;
    }
    // 最近用過：留著的時候照這個時間排
    let _ = File::options().write(true).open(d.join(META)).and_then(|f| f.set_modified(SystemTime::now()));
    Some(ix)
}

/// 只留最近用過的 [`KEEP`] 份（`keep` 一定留）；刪掉還在別的程式裡對應著的也沒關係（unix 上照樣讀得到）
fn prune(root: &Path, keep: &str) {
    let mut dirs: Vec<(SystemTime, PathBuf, bool)> = fs::read_dir(root)
        .into_iter()
        .flatten()
        .flatten()
        .filter(|e| !e.file_name().to_string_lossy().starts_with('.'))
        .map(|e| {
            let p = e.path();
            let t = fs::metadata(p.join(META)).and_then(|m| m.modified()).unwrap_or(SystemTime::UNIX_EPOCH);
            let mine = e.file_name().to_string_lossy() == keep;
            (t, p, mine)
        })
        .collect();
    dirs.sort_by(|a, b| b.2.cmp(&a.2).then(b.0.cmp(&a.0)));
    for (_, p, _) in dirs.into_iter().skip(KEEP) {
        let _ = fs::remove_dir_all(p);
    }
}

/// 存到一半程式就結束留下的暫存資料夾：超過一小時的刪掉（別的程式正在寫的是新的，不會刪到）
fn remove_stale_tmp(root: &Path) {
    for e in fs::read_dir(root).into_iter().flatten().flatten() {
        let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a > Duration::from_secs(3600));
        if old && e.file_name().to_string_lossy().starts_with(".tmp-") {
            let _ = fs::remove_dir_all(e.path());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::index::{Params, Scratch};
    use crate::library::{Chapter, Passage};

    fn books() -> Vec<Arc<Book>> {
        let mk = |id: &str, n: usize, words: &str| {
            let chapters = vec![Chapter { title: "第一章 安全邊際".into(), first: 0 }, Chapter { title: "Chapter 2: Margin of Safety".into(), first: n / 2 }];
            let passages = (0..n).map(|i| Passage { ch: u32::from(i >= n / 2), page: 0, text: format!("{words} 第{i}段 本益比 margin of safety {i}").into() }).collect();
            Arc::new(Book { id: id.into(), title: id.into(), chapters, passages, ..Default::default() })
        };
        vec![mk("a", 30, "價值投資 安全邊際"), mk("b", 7, "動能投資 季線"), mk("c", 12, "現金流量表 自由現金流")]
    }

    fn tmp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("fincial-saved-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    fn same(a: &Index, b: &Index) {
        assert_eq!(a.docs, b.docs);
        assert_eq!(a.lens, b.lens);
        assert_eq!(a.avg_len.to_bits(), b.avg_len.to_bits());
        assert_eq!(a.book_docs, b.book_docs);
        assert_eq!(a.book_terms, b.book_terms);
        assert_eq!(a.ch_of, b.ch_of);
        assert_eq!(a.ch_docs, b.ch_docs);
        assert_eq!(a.title_lens, b.title_lens);
        assert_eq!(a.title_avg.to_bits(), b.title_avg.to_bits());
        for (x, y) in [(&a.postings, &b.postings), (&a.title_postings, &b.title_postings)] {
            assert_eq!((x.len(), x.entries(), x.word_bytes(), x.list_bytes()), (y.len(), y.entries(), y.word_bytes(), y.list_bytes()));
            let xs: Vec<(String, Vec<(u32, u16)>)> = x.iter().map(|(t, l)| (t.to_string(), l.iter().collect())).collect();
            let ys: Vec<(String, Vec<(u32, u16)>)> = y.iter().map(|(t, l)| (t.to_string(), l.iter().collect())).collect();
            assert_eq!(xs, ys);
            for (t, l) in &xs {
                assert_eq!(&y.get(t).expect("找得到").iter().collect::<Vec<_>>(), l, "{t}");
            }
            assert!(y.get("書庫裡沒有這個詞").is_none());
        }
        let mut sc = Scratch::default();
        for q in ["安全邊際", "margin safety", "自由現金流 本益比", "季線"] {
            let terms: Vec<(String, f64)> = crate::library::text::tokens(q).into_iter().map(|t| (t, 1.0)).collect();
            let (x, y) = (a.top(&terms, Params::default(), 5, &mut sc), b.top(&terms, Params::default(), 5, &mut sc));
            assert!(!x.is_empty(), "{q}");
            assert_eq!(x, y, "{q}");
        }
    }

    #[test]
    fn saved_index_reads_back_the_same() {
        let books = books();
        let ix = Index::build(&books);
        let d = tmp("same");
        let k = key(&[("a".into(), 1), ("b".into(), 2), ("c".into(), 3)]);
        let saved = save(&d, &k, &ix);
        if !cfg!(unix) {
            assert!(load(&d, &k, &books).is_none(), "不是 unix：對應不了，重建");
            let _ = fs::remove_dir_all(&d);
            return;
        }
        assert!(saved.is_ok(), "{saved:?}");
        let back = load(&d, &k, &books).expect("讀得回來");
        assert!(back.postings.is_spilled(), "段落表是對應進來的");
        same(&ix, &back);
        // 再存一次同一份：不用再寫，也不會壞
        assert!(save(&d, &k, &ix).is_ok());
        same(&ix, &load(&d, &k, &books).expect("還讀得回來"));
        assert_eq!(fs::read_dir(d.join(DIR)).unwrap().count(), 1, "沒有留下暫存資料夾");
        // 代號不同、書不一樣（少一本）都不用
        assert!(load(&d, "0000000000000000", &books).is_none());
        assert!(load(&d, &k, &books[..2]).is_none());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn broken_or_partial_files_are_not_used() {
        if !cfg!(unix) {
            return;
        }
        let books = books();
        let ix = Index::build(&books);
        let d = tmp("broken");
        let k = key(&[("x".into(), 9)]);
        let dir = save(&d, &k, &ix).unwrap();
        // 改掉一個位元組：檢查碼不合
        let p = dir.join("body.bytes");
        let mut raw = fs::read(&p).unwrap();
        raw[3] ^= 0x55;
        fs::write(&p, &raw).unwrap();
        assert!(load(&d, &k, &books).is_none());
        assert!(!dir.exists(), "壞掉的那份刪掉");
        // 刪掉以後再存一份新的，就讀得回來
        save(&d, &k, &ix).unwrap();
        same(&ix, &load(&d, &k, &books).expect("新存的讀得回來"));
        // 少了一個檔
        let k2 = key(&[("y".into(), 9)]);
        let dir2 = save(&d, &k2, &ix).unwrap();
        fs::remove_file(dir2.join("lens")).unwrap();
        assert!(load(&d, &k2, &books).is_none());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn keeps_only_the_most_recent_copies_and_cleans_old_temp_folders() {
        if !cfg!(unix) {
            return;
        }
        let books = books();
        let ix = Index::build(&books);
        let d = tmp("prune");
        let keys: Vec<String> = (0..4u64).map(|i| key(&[("k".into(), i)])).collect();
        for k in &keys {
            save(&d, k, &ix).unwrap();
            std::thread::sleep(Duration::from_millis(20));
        }
        let left: HashSet<String> = fs::read_dir(d.join(DIR)).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, keys[2..].iter().cloned().collect::<HashSet<_>>(), "留最近的 {KEEP} 份");
        // 舊的那份讀過（最近用過）以後，存新的時候留它
        assert!(load(&d, &keys[2], &books).is_some());
        std::thread::sleep(Duration::from_millis(20));
        let k5 = key(&[("k".into(), 5)]);
        save(&d, &k5, &ix).unwrap();
        let left: HashSet<String> = fs::read_dir(d.join(DIR)).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(left, [keys[2].clone(), k5].into_iter().collect::<HashSet<_>>());
        // 一小時以前留下的暫存資料夾刪掉，新的不動
        let old = d.join(DIR).join(".tmp-1-1");
        let new = d.join(DIR).join(".tmp-2-2");
        fs::create_dir_all(&old).unwrap();
        fs::create_dir_all(&new).unwrap();
        File::open(&old).unwrap().set_modified(SystemTime::now() - Duration::from_secs(7200)).unwrap();
        remove_stale_tmp(&d.join(DIR));
        assert!(!old.exists() && new.exists());
        let _ = fs::remove_dir_all(&d);
    }

    #[test]
    fn key_follows_every_book_and_the_order() {
        let a = key(&[("a".into(), 1), ("b".into(), 2)]);
        assert_eq!(a, key(&[("a".into(), 1), ("b".into(), 2)]));
        assert_ne!(a, key(&[("a".into(), 1), ("b".into(), 3)]), "一本書的內容改了");
        assert_ne!(a, key(&[("b".into(), 2), ("a".into(), 1)]), "順序不同");
        assert_ne!(a, key(&[("a".into(), 1)]), "少一本");
        assert_eq!(a.len(), 16);
        assert_ne!(content_hash(b"{\"id\":\"a\"}"), content_hash(b"{\"id\":\"b\"}"));
    }
}

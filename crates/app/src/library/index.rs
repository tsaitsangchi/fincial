//! 找段落（感知）和自我測驗（決策的依據）：
//!
//! - BM25：每個詞在幾個段落出現、在這段出現幾次、段落多長，算出每段和問題有多相關。
//! - 對照詞：問題裡有「本益比」也去找「P/E」「市盈率」（權重 0.7）。
//! - 自我測驗：從書裡抽句子、名詞解釋、中外文對照出題，看答案段落有沒有在前 3 名（recall@3）；
//!   題目分 A、B 兩半，A 用來挑設定，B 用來決定要不要採用（docs/preregistration/reading_loop.md 第 3 節）。
//!
//! [`Retriever`] 是找段落的介面：之後 Burn／Candle 的向量模型也實作它，一樣要在 B 半贏過 BM25 才會被採用。

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::Book;
use super::postings::{List, Postings, PostingsBuilder};
use super::text::{fold_str, is_dense, sentences, strip_numbering, tokens};

/// BM25 的兩個設定
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Params {
    pub k1: f64,
    pub b: f64,
}

impl Default for Params {
    fn default() -> Self {
        Self { k1: 1.2, b: 0.75 }
    }
}

/// 自我調整試的組合（事先登記：k1 五種 × b 四種）
pub const K1_GRID: [f64; 5] = [0.6, 0.9, 1.2, 1.5, 2.0];
pub const B_GRID: [f64; 4] = [0.3, 0.5, 0.75, 0.9];
/// 對照詞找到的詞的權重
pub const ALIAS_WEIGHT: f64 = 0.7;

/// 索引的詞用的快速雜湊（FxHash 的作法）。標準的雜湊防碰撞攻擊、比較慢；詞來自自己書庫的書，用不到。
/// 2026-12-09 量到：建索引大部分時間花在把幾百萬個（詞, 段落）放進表裡
#[derive(Default, Clone, Copy)]
pub struct FastHasher(u64);

impl FastHasher {
    fn add(&mut self, w: u64) {
        self.0 = (self.0.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

impl std::hash::Hasher for FastHasher {
    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            self.add(u64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]));
        }
        let mut last = [0u8; 8];
        let rest = chunks.remainder();
        last[..rest.len()].copy_from_slice(rest);
        self.add(u64::from_le_bytes(last) ^ (rest.len() as u64) << 56);
    }

    fn write_u8(&mut self, i: u8) {
        self.add(u64::from(i));
    }

    fn write_u32(&mut self, i: u32) {
        self.add(u64::from(i));
    }

    fn write_u64(&mut self, i: u64) {
        self.add(i);
    }

    fn write_usize(&mut self, i: usize) {
        self.add(i as u64);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

pub type FastHash = std::hash::BuildHasherDefault<FastHasher>;

/// 全部書的段落索引
#[derive(Debug, Default)]
pub struct Index {
    /// 每段是哪本書（books 的位置）的第幾段
    pub docs: Vec<(u32, u32)>,
    pub lens: Vec<u32>,
    pub avg_len: f64,
    /// 詞 →（段落編號, 次數）（2026-12-15 起放在幾個大陣列裡，見 [`Postings`]）
    pub postings: Postings,
    /// 書的代號 →（這本書第一段的段落編號, 段數）。2026-12-15 前是每一段一筆（書的代號, 第幾段）→ 段落編號，
    /// 77 萬段光是表就要幾十 MB；查 [`Index::doc_of`] 結果一樣
    pub book_docs: HashMap<String, (u32, u32)>,
    /// 每本書重點詞斷出來的詞（AI 核心第 15 個特徵用；建索引時算一次，不用每題重算）
    pub book_terms: Vec<HashSet<String>>,
    /// 第 13 節「標題加權」：每段在哪一章（全書庫的章節編號；不在任何一章是 [`NO_CHAPTER`]）
    pub ch_of: Vec<u32>,
    /// 每一章（全書庫編號）的段落編號範圍：第一段、最後一段的下一段（沒有段落的章是空的範圍）
    pub ch_docs: Vec<(u32, u32)>,
    /// 章節標題（去掉編號）的詞 →（章節編號, 次數），章節編號由小到大
    pub title_postings: Postings,
    /// 每一章標題有幾個詞、平均幾個詞
    pub title_lens: Vec<u32>,
    pub title_avg: f64,
}

/// 不在任何一章的段落（第 13 節）
pub const NO_CHAPTER: u32 = u32::MAX;

impl Index {
    pub fn build(books: &[Arc<Book>]) -> Self {
        // 斷詞最花時間（2026-12-09 量到 153 本、2.8 萬段要 4 秒）：一次拿一小批書，幾個執行緒同時斷詞，
        // 再照書的順序合併。合併的順序不變，索引和一本一本做完全一樣
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
        let mut ix = Index::default();
        let (mut body, mut titles) = (PostingsBuilder::default(), PostingsBuilder::default());
        let mut total = 0u64;
        let wave = threads * 4;
        for (w, chunk) in books.chunks(wave).enumerate() {
            let next = std::sync::atomic::AtomicUsize::new(0);
            let slots: Vec<std::sync::Mutex<Vec<(u32, HashMap<String, u16>)>>> = chunk.iter().map(|_| std::sync::Mutex::default()).collect();
            std::thread::scope(|s| {
                for _ in 0..threads.min(chunk.len()) {
                    s.spawn(|| {
                        loop {
                            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(b) = chunk.get(k) else { break };
                            let parts: Vec<(u32, HashMap<String, u16>)> = b.passages.iter().map(|p| passage_terms(&p.text.get())).collect();
                            *slots[k].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = parts;
                        }
                    });
                }
            });
            for (k, (b, slot)) in chunk.iter().zip(slots).enumerate() {
                let bi = w * wave + k;
                // 第 13 節：這本書的章節標題（去掉編號）也建一個小索引，每一章當一篇
                let ch_base = ix.ch_docs.len() as u32;
                for (ci, c) in b.chapters.iter().enumerate() {
                    let toks = tokens(&strip_numbering(&c.title));
                    let mut tf: HashMap<String, u16> = HashMap::new();
                    for t in &toks {
                        let e = tf.entry(t.clone()).or_default();
                        *e = e.saturating_add(1);
                    }
                    for (t, n) in tf {
                        titles.push(&t, ch_base + ci as u32, n);
                    }
                    ix.title_lens.push(toks.len() as u32);
                    ix.ch_docs.push((u32::MAX, 0));
                }
                let parts = slot.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner);
                ix.book_docs.insert(b.id.clone(), (ix.docs.len() as u32, parts.len() as u32));
                for (pi, (len, tf)) in parts.into_iter().enumerate() {
                    let d = ix.docs.len() as u32;
                    ix.docs.push((bi as u32, pi as u32));
                    ix.lens.push(len);
                    total += u64::from(len);
                    for (t, n) in tf {
                        body.push(&t, d, n);
                    }
                    let c = b.passages.get(pi).map_or(NO_CHAPTER, |p| p.ch);
                    if (c as usize) < b.chapters.len() {
                        let cid = ch_base + c;
                        ix.ch_of.push(cid);
                        let r = &mut ix.ch_docs[cid as usize];
                        r.0 = r.0.min(d);
                        r.1 = r.1.max(d + 1);
                    } else {
                        ix.ch_of.push(NO_CHAPTER);
                    }
                }
            }
        }
        ix.avg_len = if ix.docs.is_empty() { 1.0 } else { (total as f64 / ix.docs.len() as f64).max(1.0) };
        ix.book_terms = books.iter().map(|b| b.terms.iter().flat_map(|t| tokens(&t.term)).collect()).collect();
        ix.title_avg = if ix.title_lens.is_empty() { 1.0 } else { (ix.title_lens.iter().map(|x| f64::from(*x)).sum::<f64>() / ix.title_lens.len() as f64).max(1.0) };
        ix.title_postings = titles.finish();
        ix.postings = body.finish();
        ix.book_docs.shrink_to_fit();
        ix
    }

    /// 這本書第 `passage` 段的段落編號（沒有這本書或這一段是 None）
    pub fn doc_of(&self, book: &str, passage: u32) -> Option<u32> {
        let &(first, n) = self.book_docs.get(book)?;
        (passage < n).then_some(first + passage)
    }

    pub fn df(&self, t: &str) -> usize {
        self.postings.get(t).map_or(0, |l| l.len())
    }

    pub fn idf(&self, t: &str) -> f64 {
        let n = self.docs.len() as f64;
        let df = self.df(t) as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// 前 `k` 段（段落編號, 分數）
    /// 同時有 `terms` 每一個詞的段落（段落編號, 這些詞的 BM25 分數），段落編號由小到大。讀書頁「搜尋電子書」數每本書提到幾段用；
    /// 有一個詞書庫裡完全沒有、或 `terms` 是空的時候，沒有段落
    pub fn with_all(&self, terms: &[String], p: Params) -> Vec<(u32, f64)> {
        let mut lists: Vec<(f64, List<'_>)> = Vec::with_capacity(terms.len());
        for t in terms {
            match self.postings.get(t) {
                Some(l) => lists.push((self.idf(t), l)),
                None => return Vec::new(),
            }
        }
        if lists.is_empty() {
            return Vec::new();
        }
        lists.sort_by_key(|(_, l)| l.len());
        let part = |idf: f64, d: u32, tf: u16| {
            let tf = f64::from(tf);
            let len = f64::from(self.lens[d as usize]);
            idf * tf * (p.k1 + 1.0) / (tf + p.k1 * (1.0 - p.b + p.b * len / self.avg_len))
        };
        // 從最短的詞開始，每個詞都要有
        let (idf0, first) = lists[0];
        let mut acc: HashMap<u32, (f64, usize)> = first.iter().map(|(d, tf)| (d, (part(idf0, d, tf), 1))).collect();
        for (k, &(idf, l)) in lists.iter().enumerate().skip(1) {
            for (d, tf) in l.iter() {
                if let Some(e) = acc.get_mut(&d)
                    && e.1 == k
                {
                    e.0 += part(idf, d, tf);
                    e.1 += 1;
                }
            }
            acc.retain(|_, e| e.1 == k + 1);
        }
        let mut out: Vec<(u32, f64)> = acc.into_iter().map(|(d, (s, _))| (d, s)).collect();
        out.sort_by_key(|x| x.0);
        out
    }

    pub fn top(&self, q: &[(String, f64)], p: Params, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        self.add_body(q, p, scratch);
        self.collect(k, scratch)
    }

    /// 第 13 節：BM25 分數＋`title` ×（這一段所在章節標題的 BM25 分數），前 `k` 段。`title` 是 0 時和 [`Index::top`] 完全一樣
    pub fn top_titled(&self, q: &[(String, f64)], p: Params, title: f64, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        self.top_titled_by(q, p, title, false, k, scratch)
    }

    /// 和 [`Index::top_titled`] 相同；`cover`（第 14 節「覆蓋」）時章節標題的分數再乘上「問題詞對上幾成」（[`Index::chapter_scores`]）。
    /// `cover` 是 false 時和 [`Index::top_titled`] 完全一樣
    pub fn top_titled_by(&self, q: &[(String, f64)], p: Params, title: f64, cover: bool, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        if title == 0.0 {
            return self.top(q, p, k, scratch);
        }
        self.add_body(q, p, scratch);
        for (c, s) in self.chapter_scores(q, p, cover) {
            // 「覆蓋」的對上比例是 0 的章不加分（BM25 的標題分數一定大於 0，所以第 13 節的做法不變）
            if s == 0.0 {
                continue;
            }
            let (a, b) = self.ch_docs[c as usize];
            for d in a..b {
                if self.ch_of[d as usize] != c {
                    continue;
                }
                let slot = &mut scratch.scores[d as usize];
                if *slot == 0.0 {
                    scratch.touched.push(d);
                }
                *slot += title * s;
            }
        }
        self.collect(k, scratch)
    }

    /// 章節標題的 IDF（章節當一篇）
    fn title_idf(&self, t: &str) -> f64 {
        let n = self.title_lens.len() as f64;
        let df = self.title_postings.get(t).map_or(0, |l| l.len()) as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    fn title_part(&self, w: f64, idf: f64, tf: u16, len: u32, p: Params) -> f64 {
        let tf = f64::from(tf);
        let len = f64::from(len);
        w * idf * tf * (p.k1 + 1.0) / (tf + p.k1 * (1.0 - p.b + p.b * len / self.title_avg))
    }

    /// 每一章標題的 BM25 分數（只列有分數的章）；每章照問題詞的順序加總。
    /// `cover`（第 14 節）時再乘上這一章的「對上比例」：標題也有的問題詞的 IDF×權重 加總 ÷ [`Index::cover_total`]（是 0 就算 0）
    fn chapter_scores(&self, q: &[(String, f64)], p: Params, cover: bool) -> Vec<(u32, f64)> {
        let mut out: HashMap<u32, (f64, f64)> = HashMap::new();
        for (t, w) in q {
            let Some(post) = self.title_postings.get(t) else { continue };
            let idf = self.title_idf(t);
            let mass = self.cover_mass(t, *w);
            for (c, tf) in post.iter() {
                let e = out.entry(c).or_insert((0.0, 0.0));
                e.0 += self.title_part(*w, idf, tf, self.title_lens[c as usize], p);
                e.1 += mass;
            }
        }
        let total = if cover { self.cover_total(q) } else { 0.0 };
        let mut v: Vec<(u32, f64)> = out.into_iter().map(|(c, (s, m))| (c, if cover { covered(s, m, total) } else { s })).collect();
        v.sort_by_key(|x| x.0);
        v
    }

    /// 第 14 節：一個問題詞在「對上比例」裡的份量：段落的 IDF × 權重；書庫段落裡沒有的詞是 0
    fn cover_mass(&self, t: &str, w: f64) -> f64 {
        if self.df(t) > 0 { w * self.idf(t) } else { 0.0 }
    }

    /// 第 14 節：全部問題詞的份量加總（「對上比例」的分母）
    pub fn cover_total(&self, q: &[(String, f64)]) -> f64 {
        q.iter().map(|(t, w)| self.cover_mass(t, *w)).sum()
    }

    /// 第 13 節：一段自己的分數兩部分（BM25、所在章節標題的 BM25），補上的鄰段用；算法和 [`Index::top_titled`] 一樣
    pub fn doc_parts(&self, q: &[(String, f64)], p: Params, d: u32) -> (f64, f64) {
        let (body, ttl, _) = self.doc_parts3(q, p, d);
        (body, ttl)
    }

    /// 和 [`Index::doc_parts`] 相同，再加第三部分：「覆蓋」的章節標題分數（第 14 節；算法和 [`Index::top_titled_by`] 一樣）
    pub fn doc_parts3(&self, q: &[(String, f64)], p: Params, d: u32) -> (f64, f64, f64) {
        let mut body = 0.0;
        for (t, w) in q {
            let Some(post) = self.postings.get(t) else { continue };
            let Some(tf) = post.tf_of(d) else { continue };
            let idf = self.idf(t);
            let tf = f64::from(tf);
            let len = self.lens[d as usize] as f64;
            body += w * idf * tf * (p.k1 + 1.0) / (tf + p.k1 * (1.0 - p.b + p.b * len / self.avg_len));
        }
        let c = self.ch_of.get(d as usize).copied().unwrap_or(NO_CHAPTER);
        let (mut ttl, mut mass) = (0.0, 0.0);
        if c != NO_CHAPTER {
            for (t, w) in q {
                let Some(post) = self.title_postings.get(t) else { continue };
                let Some(tf) = post.tf_of(c) else { continue };
                ttl += self.title_part(*w, self.title_idf(t), tf, self.title_lens[c as usize], p);
                mass += self.cover_mass(t, *w);
            }
        }
        let cov = if ttl == 0.0 { 0.0 } else { covered(ttl, mass, self.cover_total(q)) };
        (body, ttl, cov)
    }

    /// 問題詞的 BM25 分數加進計分空間
    fn add_body(&self, q: &[(String, f64)], p: Params, scratch: &mut Scratch) {
        if scratch.scores.len() != self.docs.len() {
            scratch.scores = vec![0.0; self.docs.len()];
            scratch.touched.clear();
        }
        for (t, w) in q {
            let Some(post) = self.postings.get(t) else { continue };
            let idf = self.idf(t);
            for (d, tf) in post.iter() {
                let tf = tf as f64;
                let len = self.lens[d as usize] as f64;
                let s = w * idf * tf * (p.k1 + 1.0) / (tf + p.k1 * (1.0 - p.b + p.b * len / self.avg_len));
                let slot = &mut scratch.scores[d as usize];
                if *slot == 0.0 {
                    scratch.touched.push(d);
                }
                *slot += s;
            }
        }
    }

    /// 計分空間裡分數最高的 `k` 段（一樣高照段落編號），再把計分空間清乾淨。
    ///
    /// 2026-12-16 起：碰到的段落放進重複用的暫存（常見的詞一題就碰到幾十萬段，原本每題要一塊新的、最大約 10 MB），
    /// 只挑出前 `k` 段再排（原本全部排）。排法是全序（分數由高到低，一樣高照段落編號），前 `k` 段和原本一模一樣
    fn collect(&self, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        let Scratch { scores, touched, hits } = scratch;
        hits.clear();
        hits.extend(touched.iter().map(|&d| (d, scores[d as usize])));
        for &d in touched.iter() {
            scores[d as usize] = 0.0;
        }
        touched.clear();
        let order = |a: &(u32, f64), b: &(u32, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if k == 0 {
            return Vec::new();
        }
        if k < hits.len() {
            hits.select_nth_unstable_by(k - 1, order);
            hits.truncate(k);
        }
        hits.sort_by(order);
        hits.clone()
    }
}

/// 重複用的計分空間（自我測驗一次問上萬題）
#[derive(Debug, Default)]
pub struct Scratch {
    scores: Vec<f64>,
    touched: Vec<u32>,
    /// [`Index::collect`] 挑前幾段用的暫存（每題重用）
    hits: Vec<(u32, f64)>,
}

/// 問句裡的「是什麼」「書裡怎麼說」「what is」這類字不是要找的內容
const QUESTION_WORDS: &[&str] = &[
    // 2026-12-09 加（測試時「分散投資有什麼好處」被這些字拖低、找不到）：長的先換
    "有什麼好處", "有什麼壞處", "有什麼優點", "有什麼缺點", "有什麼影響", "有什麼差別", "有什麼不同", "有什麼用", "有什麼", "要注意什麼",
    "好處是", "的好處", "好處", "壞處", "優點", "缺點", "的意思", "的定義", "定義", "差在哪", "差別", "區別", "要怎麼做", "怎麼做", "應該怎麼", "該怎麼", "要怎麼",
    "介紹一下", "解釋一下", "說明一下", "是否", "為何", "benefits of", "advantages of", "the benefit of", "what's", "のメリット", "メリット", "デメリット", "について", "教えて",
    "장점", "단점", "이란", "알려줘",
    "請問", "請告訴我", "告訴我", "書裡怎麼說", "書上怎麼說", "書裡說", "書上說", "怎麼說", "說什麼", "說了什麼", "提到", "有沒有", "是什麼意思", "什麼意思", "是什麼",
    "這本書", "書裡", "書上", "書中",
    "什麼是", "為什麼", "怎麼樣", "怎麼", "如何", "哪些", "哪裡", "嗎", "呢", "吧", "？", "?", "what is", "what are", "what does", "what do", "how to", "how do",
    "how does", "why", "explain", "tell me about", "according to", "the book", "in the book", "とは何", "とは", "何ですか", "무엇",
];

/// 去掉問句的字，留下要找的內容
pub fn clean_query(q: &str) -> String {
    let mut f = format!(" {} ", fold_str(q));
    for w in QUESTION_WORDS {
        let w = fold_str(w);
        if w.chars().any(is_dense) || w.chars().all(|c| !c.is_alphanumeric()) {
            f = f.replace(&w, " ");
        } else {
            f = f.replace(&format!(" {w} "), " ");
        }
    }
    f.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 摺疊過的問題裡有沒有這個詞（拼音文字要整個字）
pub fn contains_term(hay: &str, term: &str) -> bool {
    if term.is_empty() {
        return false;
    }
    if term.chars().any(is_dense) {
        return hay.contains(term);
    }
    let mut from = 0;
    while let Some(i) = hay[from..].find(term) {
        let at = from + i;
        let before = hay[..at].chars().last();
        let after = hay[at + term.len()..].chars().next();
        let edge = |c: Option<char>| c.is_none_or(|c| !c.is_alphanumeric() || is_dense(c));
        if edge(before) && edge(after) {
            return true;
        }
        from = at + term.len();
    }
    false
}

/// 問題變成（詞, 權重）：問題本身的詞 1.0，對照詞找到的詞 0.7。
/// 對照詞比問題裡的詞長（切出比較多詞）時，0.7 平均分到每個詞：一個對照詞加起來最多算問題那個詞的 0.7 倍
/// （2026-12-09 改：測試時 5 個詞的韓文對照「주가수익비율」蓋過了只有 2 個詞的「市盈率」本身）。
pub fn query_tokens(q: &str, groups: &[Vec<String>]) -> Vec<(String, f64)> {
    let cleaned = clean_query(q);
    let mut seen: HashSet<String> = HashSet::new();
    let mut out: Vec<(String, f64)> = Vec::new();
    for t in tokens(&cleaned) {
        if seen.insert(t.clone()) {
            out.push((t, 1.0));
        }
    }
    let f = fold_str(&cleaned);
    for g in groups {
        let n_q = g.iter().filter(|m| contains_term(&f, m)).map(|m| tokens(m).len()).max();
        if let Some(n_q) = n_q {
            for m in g {
                let ts = tokens(m);
                let w = ALIAS_WEIGHT * (n_q.max(1) as f64 / ts.len().max(1) as f64).min(1.0);
                for t in ts {
                    if seen.insert(t.clone()) {
                        out.push((t, w));
                    }
                }
            }
        }
    }
    out
}

/// 回饋學到的加減分：和這題有一半以上的詞一樣的問題，那一段的分數 ×1.5（有幫助）或 ×0.5（不是要的）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Boost {
    pub q: Vec<String>,
    pub book: String,
    pub passage: u32,
    pub sign: i8,
}

pub fn similar(a: &[String], b: &[String]) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let sa: HashSet<&String> = a.iter().collect();
    let common = b.iter().filter(|t| sa.contains(t)).count();
    common * 2 >= a.len().max(b.len())
}

/// 找段落的方法（之後 Burn／Candle 的模型也實作這個介面）
/// 第 14 節：標題分數 × 對上比例（分母是 0 就算 0）。[`Index::chapter_scores`]、[`Index::doc_parts3`] 共用，所以兩邊算出來一模一樣
fn covered(score: f64, mass: f64, total: f64) -> f64 {
    if total > 0.0 { score * mass / total } else { 0.0 }
}

/// 找段落的方法。要能讓幾個執行緒同時用（考試時分給幾個執行緒一起考）
pub trait Retriever: Sync {
    fn name(&self) -> String;
    /// 前 `k` 段（段落編號, 分數）
    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)>;
}

/// 現在用的方法：BM25 ＋ 對照詞 ＋ 回饋加減分
#[derive(Clone, Copy)]
pub struct Bm25<'a> {
    pub index: &'a Index,
    pub params: Params,
    pub groups: &'a [Vec<String>],
    pub boosts: &'a [Boost],
    /// 書裡下定義的段落（第 17 節；只有 AI 核心找候選時用，BM25 自己不用）
    pub defs: Option<&'a Defs>,
}

/// 第 17 節：書裡下定義的段落，照「要問的詞」（摺疊過的寫法）找段落編號：
/// (a) 書裡給這個詞下的定義（讀書時找到的名詞解釋）；
/// (b) 同一本書寫了「中文（英文）」對照、另一邊在這本書有定義的段落
#[derive(Debug, Default)]
pub struct Defs {
    by_term: HashMap<String, Vec<u32>>,
}

impl Defs {
    pub fn build(ix: &Index, books: &[Arc<Book>]) -> Self {
        let mut by_term: HashMap<String, Vec<u32>> = HashMap::new();
        for b in books {
            let doc = |pi: usize| u32::try_from(pi).ok().and_then(|pi| ix.doc_of(&b.id, pi));
            for d in &b.definitions {
                if let Some(x) = doc(d.passage) {
                    by_term.entry(d.term.clone()).or_default().push(x);
                }
            }
            for (zh, lat) in &b.aliases {
                for (asked, defined) in [(zh, lat), (lat, zh)] {
                    for d in b.definitions.iter().filter(|d| &d.term == defined) {
                        if let Some(x) = doc(d.passage) {
                            by_term.entry(asked.clone()).or_default().push(x);
                        }
                    }
                }
            }
        }
        for v in by_term.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        Self { by_term }
    }

    /// 這個問題要問的詞（去掉問句用字以後剩下的整句）有定義的段落，再加上 (c) 對照詞裡同一組的其他寫法有定義的段落；排好、不重複
    pub fn docs_for(&self, q: &str, groups: &[Vec<String>]) -> Vec<u32> {
        let term = clean_query(q);
        if term.is_empty() || self.by_term.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::new();
        let mut add = |t: &str| {
            if let Some(v) = self.by_term.get(t) {
                out.extend_from_slice(v);
            }
        };
        add(&term);
        for g in groups.iter().filter(|g| g.contains(&term)) {
            for m in g.iter().filter(|m| **m != term) {
                add(m);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// 有幾個詞找得到定義段
    pub fn terms(&self) -> usize {
        self.by_term.len()
    }
}

impl Retriever for Bm25<'_> {
    fn name(&self) -> String {
        format!("BM25（k1 {}、b {}）", self.params.k1, self.params.b)
    }

    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        self.search_titled(q, k, 0.0, scratch)
    }
}

impl Bm25<'_> {
    /// 第 13 節：BM25（加上 `title` × 章節標題的分數）前 `k` 段，回饋的加減分照舊。`title` 是 0 時和 [`Retriever::search`] 完全一樣
    pub fn search_titled(&self, q: &str, k: usize, title: f64, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        self.search_titled_by(q, k, title, false, scratch)
    }

    /// 和 [`Bm25::search_titled`] 相同；`cover` 是第 14 節的「覆蓋」（[`Index::top_titled_by`]）
    pub fn search_titled_by(&self, q: &str, k: usize, title: f64, cover: bool, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        let qt = query_tokens(q, self.groups);
        let mut hits = self.index.top_titled_by(&qt, self.params, title, cover, if self.boosts.is_empty() { k } else { k.max(30) }, scratch);
        if !self.boosts.is_empty() {
            let base: Vec<String> = tokens(&clean_query(q));
            for b in self.boosts.iter().filter(|b| similar(&base, &b.q)) {
                if let Some(d) = self.index.doc_of(&b.book, b.passage)
                    && let Some(h) = hits.iter_mut().find(|h| h.0 == d)
                {
                    h.1 *= if b.sign > 0 { 1.5 } else { 0.5 };
                }
            }
            hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
            hits.truncate(k);
        }
        hits
    }
}

/// 第 13 節「鄰段」：`list` 的前 `near` 個依序補上同一本書的前一段、後一段（`list` 裡已經有的、補過的不重複）
pub fn neighbor_docs(ix: &Index, list: &[u32], near: usize) -> Vec<u32> {
    let mut seen: HashSet<u32> = list.iter().copied().collect();
    let mut out = Vec::new();
    for &d in list.iter().take(near) {
        let bi = ix.docs[d as usize].0;
        for x in [d.checked_sub(1), d.checked_add(1)].into_iter().flatten() {
            if (x as usize) < ix.docs.len() && ix.docs[x as usize].0 == bi && seen.insert(x) {
                out.push(x);
            }
        }
    }
    out
}

// ---------------------------------------------------------------- 自我測驗

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum QKind {
    /// 書裡的一句話，用最特別的 6 個詞問
    #[serde(rename = "句子題")]
    Sentence,
    /// 「X 是什麼」→ 名詞解釋那段
    #[serde(rename = "名詞題")]
    Term,
    /// 用另一種語言問名詞（「what is P/E」→ 本益比的解釋）
    #[serde(rename = "跨語言題")]
    Cross,
    /// 章節標題（去掉前面的編號）→ 這一章的第一段（第 12 節）
    #[serde(rename = "標題題")]
    Heading,
}

impl QKind {
    pub fn name(self) -> &'static str {
        match self {
            QKind::Sentence => "句子題",
            QKind::Term => "名詞題",
            QKind::Cross => "跨語言題",
            QKind::Heading => "標題題",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Question {
    pub q: String,
    pub kind: QKind,
    pub book: String,
    pub passage: u32,
    /// 0 = A 半（挑設定），1 = B 半（決定採不採用）
    pub half: u8,
    /// 其他也算對的段落（第 18 節；段落編號，排好、不重複、不含上面那一段）：同一句問題在別處的答案、
    /// 書裡給這個詞下定義的段落、有同一句話的別的段落
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub also: Vec<u32>,
}

impl Question {
    /// 答對的段落（段落編號，排好、不重複）；索引裡找不到這一題的段落時是空的，這一題不算
    pub fn answers(&self, ix: &Index) -> Vec<u32> {
        let Some(d) = ix.doc_of(&self.book, self.passage) else { return Vec::new() };
        let mut v = self.also.clone();
        if let Err(at) = v.binary_search(&d) {
            v.insert(at, d);
        }
        v
    }
}

/// 考題是第幾節的（第 18 節第 8 條）：每一圈記下來，不同考題的答對率不能直接比
pub const EXAM: u32 = 18;

/// 固定的雜湊（FNV-1a），抽題和分 A、B 用；同一題永遠在同一半
pub fn fnv(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

const SEED: &str = "20261209";
pub const PER_BOOK: usize = 30;
pub const TERMS_PER_BOOK: usize = 10;
/// 每本書最多幾題標題題（第 12 節）
pub const HEADINGS_PER_BOOK: usize = 10;

fn ask_term(term: &str) -> String {
    if term.chars().any(is_dense) { format!("{term}是什麼") } else { format!("what is {term}") }
}

/// 出題（第 18 節）：每本書各自出題（[`book_questions`]），再把同一句問題併成一題、補上其他也算對的段落（[`fair_quiz`]）。
/// `defs` 是書裡下定義的段落、`groups` 是採用中的對照詞（一圈裡用同一份）
pub fn make_quiz(index: &Index, books: &[Arc<Book>], defs: &Defs, groups: &[Vec<String>]) -> Vec<Question> {
    // RSS 合成的書不出題：每晚都可能多幾篇，考題會天天不一樣
    let asked: Vec<Arc<Book>> = books.iter().filter(|b| !super::is_feed(&b.id)).cloned().collect();
    let each = fincial_nn::evolve::par_map(&asked, |b| book_questions(index, books, b));
    fair_quiz(index, defs, groups, each.into_iter().flatten().collect())
}

/// 同一句問題的代號（第 18 節第 1 條）：摺疊（大小寫、全半形、繁簡）、整理空白
fn question_key(q: &str) -> String {
    fold_str(q).split_whitespace().collect::<Vec<_>>().join(" ")
}

/// 第 18 節第 1、2 條：同一句問題只留一題（題型先看名詞題、跨語言題、標題題、句子題，一樣就看書的順序；
/// 在 A 半還是 B 半照留下來的那一題），其他題的答案都算對；名詞題、跨語言題再加上書裡給這個詞下定義的段落
fn fair_quiz(index: &Index, defs: &Defs, groups: &[Vec<String>], raw: Vec<Question>) -> Vec<Question> {
    let order = |k: QKind| match k {
        QKind::Term => 0,
        QKind::Cross => 1,
        QKind::Heading => 2,
        QKind::Sentence => 3,
    };
    let mut at: HashMap<String, usize> = HashMap::with_capacity(raw.len());
    let mut out: Vec<Question> = Vec::with_capacity(raw.len());
    for mut q in raw {
        match at.entry(question_key(&q.q)) {
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(out.len());
                out.push(q);
            }
            std::collections::hash_map::Entry::Occupied(e) => {
                let kept = &mut out[*e.get()];
                if order(q.kind) < order(kept.kind) {
                    std::mem::swap(kept, &mut q);
                }
                // 沒留下的那一題的答案也算對
                kept.also.append(&mut q.also);
                kept.also.extend(index.doc_of(&q.book, q.passage));
            }
        }
    }
    for q in &mut out {
        if matches!(q.kind, QKind::Term | QKind::Cross) {
            q.also.extend(defs.docs_for(&q.q, groups));
        }
        let own = index.doc_of(&q.book, q.passage);
        q.also.sort_unstable();
        q.also.dedup();
        q.also.retain(|d| Some(*d) != own);
        q.also.shrink_to_fit();
    }
    out
}

/// 第 18 節第 2 條 (c)：有同一句話的段落（先找 `words` 每一個都有的段落，再看文字裡有沒有整句；摺疊、不看空白）
fn same_sentence(index: &Index, books: &[Arc<Book>], words: &[String], sentence: &str) -> Vec<u32> {
    let squeeze = |s: &str| fold_str(s).split_whitespace().collect::<String>();
    let want = squeeze(sentence);
    index
        .with_all(words, Params::default())
        .into_iter()
        .map(|(d, _)| d)
        .filter(|&d| {
            let (b, p) = index.docs[d as usize];
            squeeze(&books[b as usize].passages[p as usize].text.get()).contains(&want)
        })
        .collect()
}

/// 第 18 節第 3 條：標題拿掉編號以後有幾個不同的詞（每個至少 2 個字、不全是數字）。「chapter_3」「第三節」是 0
fn heading_words(title: &str) -> usize {
    const UNITS: &str = "章節回卷部篇講課集頁";
    const NUMBERS: &str = "〇零一二三四五六七八九十百兩";
    const EN: [&str; 10] = ["chapter", "part", "section", "lesson", "appendix", "unit", "volume", "book", "step", "page"];
    let number = |c: char| c.is_numeric() || NUMBERS.contains(c);
    let f: Vec<char> = fold_str(title).chars().collect();
    let mut rest = String::with_capacity(title.len());
    let mut i = 0;
    while i < f.len() {
        if f[i] == '第' {
            let end = (i + 1..f.len()).find(|&j| !number(f[j]) && !f[j].is_whitespace());
            if let Some(j) = end.filter(|&j| UNITS.contains(f[j]) && f[i + 1..j].iter().any(|c| number(*c))) {
                rest.push(' ');
                i = j + 1;
                continue;
            }
        }
        rest.push(f[i]);
        i += 1;
    }
    let toks = tokens(&rest);
    // 有數字的標題，chapter、part 這類字是編號的一部分（「The Cargo Book」沒有數字，照算）
    let numbered = toks.iter().any(|t| t.chars().all(number));
    let mut words: Vec<String> =
        toks.into_iter().filter(|t| t.chars().count() >= 2 && !t.chars().all(number) && !(numbered && EN.contains(&t.as_str()))).collect();
    words.sort_unstable();
    words.dedup();
    words.len()
}

/// 一本書的題目（最多 30 句子題、10 名詞題、10 跨語言題、10 標題題；抽題用固定的種子）
fn book_questions(index: &Index, books: &[Arc<Book>], b: &Book) -> Vec<Question> {
    let mut out = Vec::new();
    // 句子題
    let mut cands: Vec<(u64, u32, String)> = Vec::new();
    for (pi, p) in b.passages.iter().enumerate() {
        for (si, s) in sentences(&p.text.get()).into_iter().enumerate() {
            let n = s.chars().count();
            let ok = if s.chars().any(is_dense) { (15..=80).contains(&n) } else { (8..=40).contains(&s.split_whitespace().count()) };
            if ok {
                cands.push((fnv(&format!("{SEED}#{}#{pi}#{si}", b.id)), pi as u32, s));
            }
        }
    }
    cands.sort_by_key(|c| (c.0, c.1));
    let mut n_sent = 0;
    for (_, pi, s) in cands {
        if n_sent == PER_BOOK {
            break;
        }
        let mut toks: Vec<String> = tokens(&s);
        toks.sort();
        toks.dedup();
        toks.retain(|t| index.df(t) > 0);
        if toks.len() < 3 {
            continue;
        }
        toks.sort_by(|a, b| index.idf(b).total_cmp(&index.idf(a)).then(a.cmp(b)));
        toks.truncate(6);
        let also = same_sentence(index, books, &toks, &s);
        out.push(Question { q: toks.join(" "), kind: QKind::Sentence, book: b.id.clone(), passage: pi, half: 0, also });
        n_sent += 1;
    }
    // 名詞題
    let mut seen: HashSet<&str> = HashSet::new();
    for d in &b.definitions {
        if seen.len() == TERMS_PER_BOOK {
            break;
        }
        if seen.insert(d.term.as_str()) {
            out.push(Question { q: ask_term(&d.term), kind: QKind::Term, book: b.id.clone(), passage: d.passage as u32, half: 0, also: Vec::new() });
        }
    }
    // 跨語言題：書裡有「中文（English）」、而且其中一邊有名詞解釋
    let mut n_cross = 0;
    for (zh, lat) in &b.aliases {
        if n_cross == TERMS_PER_BOOK {
            break;
        }
        let (ask, def) = if let Some(d) = b.definitions.iter().find(|d| &d.term == zh) {
            (lat, d)
        } else if let Some(d) = b.definitions.iter().find(|d| &d.term == lat) {
            (zh, d)
        } else {
            continue;
        };
        out.push(Question { q: ask_term(ask), kind: QKind::Cross, book: b.id.clone(), passage: def.passage as u32, half: 0, also: Vec::new() });
        n_cross += 1;
    }
    // 標題題（第 12 節）：章節標題去掉編號當問題，答案是這一章的第一段。至少 2 個找得到的詞、
    // 同一本書裡只出現一次（頁首、重複的標題不算）、不等於書名、這一章至少一段；第 18 節起沒有內容的標題不出
    let names: Vec<String> = b.chapters.iter().map(|c| fold_str(&strip_numbering(&c.title))).collect();
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for n in &names {
        *counts.entry(n.as_str()).or_default() += 1;
    }
    let book_title = fold_str(b.title.trim());
    let mut heads: Vec<(u64, usize, String)> = Vec::new();
    for (ci, c) in b.chapters.iter().enumerate() {
        let next = b.chapters.get(ci + 1).map_or(b.passages.len(), |n| n.first);
        let name = names[ci].as_str();
        if c.first >= next || c.first >= b.passages.len() || name.is_empty() || name == book_title || counts[name] != 1 || heading_words(&c.title) < 2 {
            continue;
        }
        let q = strip_numbering(&c.title);
        let mut toks = tokens(&q);
        toks.sort();
        toks.dedup();
        toks.retain(|t| index.df(t) > 0);
        if toks.len() >= 2 {
            heads.push((fnv(&format!("{SEED}^{}^{ci}", b.id)), c.first, q));
        }
    }
    heads.sort_by_key(|h| (h.0, h.1));
    for (_, first, q) in heads.into_iter().take(HEADINGS_PER_BOOK) {
        out.push(Question { q, kind: QKind::Heading, book: b.id.clone(), passage: first as u32, half: 0, also: Vec::new() });
    }
    for q in &mut out {
        q.half = (fnv(&format!("{SEED}|{}|{}|{}", q.book, q.q, q.passage)) % 2) as u8;
    }
    out
}

/// 一段的長度（幾個詞）和詞頻
/// 一段的詞數和每個詞出現幾次（建索引用；crates/cli/examples/library_memory.rs 拿來對照）
pub fn passage_terms(text: &str) -> (u32, HashMap<String, u16>) {
    let toks = tokens(text);
    let len = toks.len() as u32;
    let mut tf: HashMap<String, u16> = HashMap::new();
    for t in toks {
        let e = tf.entry(t).or_default();
        *e = e.saturating_add(1);
    }
    (len, tf)
}

/// 一組題目的成績
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Score {
    pub n: usize,
    pub hit: usize,
}

impl Score {
    pub fn recall(&self) -> f64 {
        if self.n == 0 { 0.0 } else { self.hit as f64 / self.n as f64 }
    }
}

/// A 半、B 半、各題型的 recall@3
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QuizScore {
    pub a: Score,
    pub b: Score,
    pub by_kind: HashMap<String, Score>,
}

/// 考一組題目。題目多的時候分給幾個執行緒一起考：2026-12-09 量到 194 本、6,337 題，一圈閉環要 69 秒，
/// 大部分花在這裡（BM25 參數表 20 組，每組都要考全部的題目）。分開考再加總，成績和一題一題考完全一樣
pub fn score(r: &dyn Retriever, index: &Index, quiz: &[Question], scratch: &mut Scratch) -> QuizScore {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    if threads == 1 || quiz.len() < 400 {
        return score_part(r, index, quiz, scratch);
    }
    let parts: Vec<QuizScore> = std::thread::scope(|s| {
        let handles: Vec<_> =
            quiz.chunks(quiz.len().div_ceil(threads)).map(|chunk| s.spawn(move || score_part(r, index, chunk, &mut Scratch::default()))).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    let mut s = QuizScore::default();
    for p in parts {
        s.a.n += p.a.n;
        s.a.hit += p.a.hit;
        s.b.n += p.b.n;
        s.b.hit += p.b.hit;
        for (kind, k) in p.by_kind {
            let e = s.by_kind.entry(kind).or_default();
            e.n += k.n;
            e.hit += k.hit;
        }
    }
    s
}

/// 一題答案的名次（有好幾段都算對時看最前面的那一段）：題庫裡找不到答案的不算（None）；Some(None)＝不在前 k 段；Some(Some(0))＝第一名
pub type Rank = Option<Option<usize>>;

/// 每一題答案的名次（前 `k` 段裡）。題目多的時候分給幾個執行緒一起考，結果和一題一題考一樣
pub fn ranks(r: &dyn Retriever, index: &Index, quiz: &[Question], k: usize) -> Vec<Rank> {
    let one = |qs: &[Question], sc: &mut Scratch| -> Vec<Rank> {
        qs.iter()
            .map(|q| {
                let right = q.answers(index);
                if right.is_empty() {
                    return None;
                }
                Some(r.search(&q.q, k, sc).iter().position(|h| right.binary_search(&h.0).is_ok()))
            })
            .collect()
    };
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    if threads == 1 || quiz.len() < 400 {
        return one(quiz, &mut Scratch::default());
    }
    std::thread::scope(|s| {
        let handles: Vec<_> = quiz.chunks(quiz.len().div_ceil(threads)).map(|chunk| s.spawn(move || one(chunk, &mut Scratch::default()))).collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    })
}

/// 從名次算成績（答案在前 3 段算答對），和 [`score`] 一樣
pub fn score_from_ranks(quiz: &[Question], ranks: &[Rank]) -> QuizScore {
    let mut s = QuizScore::default();
    for (q, r) in quiz.iter().zip(ranks) {
        let Some(r) = r else { continue };
        let hit = r.is_some_and(|x| x < 3);
        let half = if q.half == 0 { &mut s.a } else { &mut s.b };
        half.n += 1;
        half.hit += hit as usize;
        let k = s.by_kind.entry(q.kind.name().to_string()).or_default();
        k.n += 1;
        k.hit += hit as usize;
    }
    s
}

/// B 半兩個方法一題一題比（第 10 節）：倒數名次（第 1 名 1 分、第 2 名 1/2…、不在前 k 段 0 分）
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Paired {
    /// 兩個方法的平均倒數名次（MRR）
    pub mrr_a: f64,
    pub mrr_b: f64,
    /// 每題「b 減 a」的平均和 t 值（平均 ÷ 標準誤）
    pub diff: f64,
    pub t: f64,
    pub n: usize,
}

pub fn paired_rr(quiz: &[Question], a: &[Rank], b: &[Rank]) -> Paired {
    let rr = |r: Option<usize>| r.map_or(0.0, |x| 1.0 / (x as f64 + 1.0));
    let pairs: Vec<(f64, f64)> = quiz
        .iter()
        .zip(a.iter().zip(b))
        .filter(|(q, _)| q.half == 1)
        .filter_map(|(_, (x, y))| Some((rr((*x)?), rr((*y)?))))
        .collect();
    let n = pairs.len();
    if n == 0 {
        return Paired::default();
    }
    let nf = n as f64;
    let (mrr_a, mrr_b) = (pairs.iter().map(|p| p.0).sum::<f64>() / nf, pairs.iter().map(|p| p.1).sum::<f64>() / nf);
    let diff = mrr_b - mrr_a;
    let var = if n > 1 { pairs.iter().map(|p| (p.1 - p.0 - diff).powi(2)).sum::<f64>() / (nf - 1.0) } else { 0.0 };
    let se = (var / nf).sqrt();
    // 每題差一樣（標準誤 0）：用很大的有限數，存檔的 JSON 才讀得回來（無限大會變成 null）
    let t = if se > 0.0 { diff / se } else if diff != 0.0 { diff.signum() * 1e6 } else { 0.0 };
    Paired { mrr_a, mrr_b, diff, t, n }
}

/// 第 14 節：B 半一種題型的一題一題比（倒數名次）和答對率（前 3 段）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct KindPair {
    pub kind: String,
    pub n: usize,
    /// 答案排進前 3 段的題數（a＝現任、b＝挑戰者）
    pub hit_a: usize,
    pub hit_b: usize,
    pub mrr_a: f64,
    pub mrr_b: f64,
    pub diff: f64,
    pub t: f64,
}

/// 第 14 節：B 半每種題型各自一題一題比（和 [`paired_rr`] 同樣的算法），照題型名稱排
pub fn paired_by_kind(quiz: &[Question], a: &[Rank], b: &[Rank]) -> Vec<KindPair> {
    let mut kinds: Vec<&'static str> = quiz.iter().filter(|q| q.half == 1).map(|q| q.kind.name()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    kinds
        .into_iter()
        .map(|k| {
            let keep: Vec<bool> = quiz.iter().map(|q| q.kind.name() == k).collect();
            let pick = |r: &[Rank]| -> Vec<Rank> { r.iter().zip(&keep).map(|(x, &y)| if y { *x } else { None }).collect() };
            let (ra, rb) = (pick(a), pick(b));
            let p = paired_rr(quiz, &ra, &rb);
            let hits = |r: &[Rank]| quiz.iter().zip(r).filter(|(q, x)| q.half == 1 && x.flatten().is_some_and(|i| i < 3)).count();
            KindPair { kind: k.to_string(), n: p.n, hit_a: hits(&ra), hit_b: hits(&rb), mrr_a: p.mrr_a, mrr_b: p.mrr_b, diff: p.diff, t: p.t }
        })
        .collect()
}

fn score_part(r: &dyn Retriever, index: &Index, quiz: &[Question], scratch: &mut Scratch) -> QuizScore {
    let mut s = QuizScore::default();
    for q in quiz {
        let right = q.answers(index);
        if right.is_empty() {
            continue;
        }
        let hit = r.search(&q.q, 3, scratch).iter().any(|h| right.binary_search(&h.0).is_ok());
        let half = if q.half == 0 { &mut s.a } else { &mut s.b };
        half.n += 1;
        half.hit += hit as usize;
        let k = s.by_kind.entry(q.kind.name().to_string()).or_default();
        k.n += 1;
        k.hit += hit as usize;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::{Book, Chapter, Passage};

    /// 2026-12-16 挑前幾段改成只挑不全排：和原本「全部排好再截」一模一樣（很多分數一樣高時照段落編號）
    #[test]
    fn collect_picks_the_same_top_k_as_a_full_sort() {
        let ix = Index::default();
        let mut rng = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng
        };
        let mut sc = Scratch::default();
        for n in [0usize, 1, 7, 64, 1000] {
            for k in [0usize, 1, 3, 20, n.saturating_sub(1), n, n + 5] {
                if sc.scores.len() != n + 10 {
                    sc.scores = vec![0.0; n + 10];
                }
                let mut docs: Vec<u32> = (0..n as u32).collect();
                for i in (1..docs.len()).rev() {
                    let j = (next() % (i as u64 + 1)) as usize;
                    docs.swap(i, j);
                }
                for &d in &docs {
                    sc.scores[d as usize] = 1.0 + (next() % 5) as f64;
                    sc.touched.push(d);
                }
                let mut want: Vec<(u32, f64)> = docs.iter().map(|&d| (d, sc.scores[d as usize])).collect();
                want.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
                want.truncate(k);
                assert_eq!(ix.collect(k, &mut sc), want, "n {n} k {k}");
                assert!(sc.touched.is_empty() && sc.scores.iter().all(|&x| x == 0.0), "計分空間要清乾淨");
            }
        }
    }

    #[test]
    fn heading_questions_strip_numbers_and_skip_repeats() {
        let ps = |n: usize, ch: u32, t: &str| (0..n).map(|i| Passage { ch, page: 0, text: format!("{t}第{i}段，談風險和報酬。").into() }).collect::<Vec<_>>();
        let titles = ["投資書", "第三章 安全邊際", "12.2 Reading a File", "342 投資書", "Summary", "342 投資書", "第四章 空的", "Chapter 4: Data Types"];
        let mut passages = Vec::new();
        let mut chapters = Vec::new();
        for (i, t) in titles.iter().enumerate() {
            chapters.push(Chapter { title: t.to_string(), first: passages.len() });
            // 「第四章 空的」沒有段落：下一章馬上開始
            if *t != "第四章 空的" {
                passages.extend(ps(2, i as u32, &format!("安全邊際 reading a file data types {i}")));
            }
        }
        let book = Arc::new(Book { id: "h".into(), title: "投資書".into(), chapters, passages, ..Default::default() });
        let books = vec![book];
        let ix = Index::build(&books);
        let quiz = make_quiz(&ix, &books, &Defs::build(&ix, &books), &[]);
        let mut heads: Vec<(String, u32)> = quiz.iter().filter(|q| q.kind == QKind::Heading).map(|q| (q.q.clone(), q.passage)).collect();
        heads.sort();
        // 書名、重複的頁首（「342 投資書」去掉編號是書名，也出現兩次）、只有一個詞的、沒有段落的都不算
        assert_eq!(heads, vec![("Data Types".to_string(), 12), ("Reading a File".to_string(), 4), ("安全邊際".to_string(), 2)], "{heads:?}");
        assert_eq!(make_quiz(&ix, &books, &Defs::build(&ix, &books), &[]), quiz, "固定的雜湊順序：每次一樣");
    }

    /// 第 18 節：同一句問題只問一次、別處的正確段落也算對
    #[test]
    fn the_same_question_is_asked_once_and_every_right_passage_counts() {
        use crate::library::Definition;
        let def = |term: &str, passage: usize| Definition { term: fold_str(term), text: format!("{term}是指一種方法"), passage };
        let make = |id: &str, texts: &[&str], defs: &[(&str, usize)], aliases: &[(&str, &str)], heads: &[(&str, usize)]| {
            Arc::new(Book {
                id: id.into(),
                title: format!("書{id}"),
                passages: texts.iter().map(|t| Passage { ch: 0, page: 0, text: t.to_string().into() }).collect(),
                definitions: defs.iter().map(|d| def(d.0, d.1)).collect(),
                aliases: aliases.iter().map(|a| (fold_str(a.0), fold_str(a.1))).collect(),
                chapters: heads.iter().map(|h| Chapter { title: h.0.into(), first: h.1 }).collect(),
                ..Default::default()
            })
        };
        let copy = "這一句話在兩本書裡一模一樣，講的是分散風險的重要。";
        let books = vec![
            make(
                "a",
                &["安全边际是指價格比價值低多少的差距。", copy, "第二章的第一段，講怎麼挑股票。", "圖表的第一段。"],
                &[("安全边际", 0)],
                &[("安全边际", "margin of safety")],
                &[("第一章 價格比價值低", 0), ("第二章 挑選股票", 2), ("第三節", 3)],
            ),
            make(
                "b",
                &["所謂安全邊際，是指買進時留的空間。", "Margin of safety is the room left when buying.", "這裡先說別的。這一句話在兩本書裡一模一樣， 講的是分散風險的重要。", "講怎麼挑選股票的另一段。"],
                &[("安全邊際", 0), ("margin of safety", 1)],
                &[],
                &[("chapter_3", 0), ("2.1 挑選股票", 3)],
            ),
        ];
        let ix = Index::build(&books);
        let defs = Defs::build(&ix, &books);
        let doc = |b: &str, p: u32| ix.doc_of(b, p).unwrap();
        let quiz = make_quiz(&ix, &books, &defs, &[]);
        let of = |kind: QKind| quiz.iter().filter(|q| q.kind == kind).collect::<Vec<_>>();
        // 名詞題：簡體、繁體是同一句，只問一次；兩本書的定義都算對。英文的那一題，答案還有第一本書（寫了中英對照）的定義
        let terms = of(QKind::Term);
        assert_eq!(terms.iter().map(|q| (q.book.as_str(), q.answers(&ix))).collect::<Vec<_>>(), vec![("a", vec![doc("a", 0), doc("b", 0)]), ("b", vec![doc("a", 0), doc("b", 1)])], "{terms:?}");
        // 跨語言題：第一本書的「margin of safety 是什麼」和第二本書的名詞題是同一句 → 併進名詞題，不另外問
        assert!(of(QKind::Cross).is_empty());
        // 標題題：兩本書都有「挑選股票」→ 一題、兩個答案；「第三節」「chapter_3」沒有內容，不問
        let heads = of(QKind::Heading);
        let mut seen: Vec<(&str, Vec<u32>)> = heads.iter().map(|q| (q.q.as_str(), q.answers(&ix))).collect();
        seen.sort_by_key(|h| h.1[0]);
        assert_eq!(seen, vec![("價格比價值低", vec![doc("a", 0)]), ("挑選股票", vec![doc("a", 2), doc("b", 3)])]);
        // 句子題：同一句話在另一本書也有（逗號後面多一個空白）→ 兩段都算對；其他句子只有自己那一段
        let copies: Vec<&Question> = quiz.iter().filter(|q| q.kind == QKind::Sentence && q.answers(&ix).contains(&doc("a", 1))).collect();
        assert_eq!(copies.len(), 1, "同一句只問一次");
        assert_eq!(copies[0].answers(&ix), vec![doc("a", 1), doc("b", 2)]);
        // 每一句問題都不一樣；答案排好、不重複、不含出題的那一段；A 半還是 B 半照留下來的那一題原本的算法
        let mut keys: Vec<String> = quiz.iter().map(|q| question_key(&q.q)).collect();
        keys.sort();
        let n = keys.len();
        keys.dedup();
        assert_eq!(keys.len(), n);
        for q in &quiz {
            assert!(q.also.windows(2).all(|w| w[0] < w[1]) && !q.also.contains(&doc(&q.book, q.passage)), "{q:?}");
            assert_eq!(q.half, (fnv(&format!("{SEED}|{}|{}|{}", q.book, q.q, q.passage)) % 2) as u8);
        }
        // 採用中的對照詞：同一組的其他寫法的定義也算對
        let groups = vec![vec![fold_str("安全邊際"), "safety cushion".to_string(), "margin of safety".to_string()]];
        let with = make_quiz(&ix, &books, &defs, &groups);
        assert!(with.iter().filter(|q| q.kind == QKind::Term).all(|q| q.answers(&ix) == vec![doc("a", 0), doc("b", 0), doc("b", 1)]), "{with:?}");
        // 算分：另一本書的正確解釋排第一就算答對，名次看最前面的那一段
        struct Fixed(Vec<u32>);
        impl Retriever for Fixed {
            fn name(&self) -> String {
                "固定".into()
            }
            fn search(&self, _q: &str, k: usize, _s: &mut Scratch) -> Vec<(u32, f64)> {
                self.0.iter().take(k).map(|&d| (d, 1.0)).collect()
            }
        }
        let one = [terms[0].clone()];
        assert_eq!(ranks(&Fixed(vec![doc("b", 3), doc("b", 0), doc("a", 0)]), &ix, &one, 20), vec![Some(Some(1))]);
        assert_eq!(ranks(&Fixed(vec![doc("b", 3), doc("b", 2)]), &ix, &one, 20), vec![Some(None)]);
        let s = score(&Fixed(vec![doc("b", 3), doc("b", 0)]), &ix, &one, &mut Scratch::default());
        assert_eq!((s.a.n + s.b.n, s.a.hit + s.b.hit), (1, 1));
        // 存檔讀得回來；以前存的（沒有 also）也讀得懂
        let text = serde_json::to_string(&quiz).unwrap();
        assert_eq!(serde_json::from_str::<Vec<Question>>(&text).unwrap(), quiz);
        let old: Question = serde_json::from_str(r#"{"q":"x","kind":"名詞題","book":"a","passage":0,"half":1}"#).unwrap();
        assert_eq!(old.answers(&ix), vec![doc("a", 0)]);
        assert!(Question { book: "沒有這本".into(), ..old }.answers(&ix).is_empty(), "找不到這一段：這一題不算");
    }

    /// 第 18 節第 3 條：標題拿掉編號以後還有幾個詞
    #[test]
    fn headings_without_content_are_not_asked() {
        for t in ["chapter_3", "第三節", "第三节", "第 12 章", "Chapter 4", "Part II 2", "12.2", "第一百二十回", "Section 3.1", "Appendix 1", "12", "第3課 第4頁", "結論"] {
            assert!(heading_words(t) < 2, "{t}：{}", heading_words(t));
        }
        for t in ["第三章 安全邊際", "Chapter 4: Data Types", "12.2 Reading a File", "The Cargo Book", "Book of Changes", "第一百二十回 甄士隱夢幻", "Error 404 Pages Found", "十字路口的選擇"] {
            assert!(heading_words(t) >= 2, "{t}：{}", heading_words(t));
        }
    }

    fn book(id: &str, texts: &[&str]) -> Arc<Book> {
        Arc::new(Book {
            id: id.into(),
            title: id.into(),
            passages: texts.iter().map(|t| Passage { ch: 0, page: 0, text: t.to_string().into() }).collect(),
            ..Default::default()
        })
    }

    #[test]
    fn bm25_finds_the_right_passage_in_any_language() {
        let books = vec![
            book("a", &["價值投資是用低於價值的價格買進股票的方法。", "動能投資是買進過去漲得多的股票。", "債券的利率和價格反向。"]),
            book("b", &["The margin of safety is the gap between price and value.", "Momentum investing buys recent winners."]),
        ];
        let ix = Index::build(&books);
        let groups = vec![vec!["安全邊際".to_string(), "margin of safety".to_string()]];
        let r = Bm25 { index: &ix, params: Params::default(), groups: &groups, boosts: &[], defs: None };
        let mut sc = Scratch::default();
        let top = r.search("价值投资是什么？", 1, &mut sc);
        assert_eq!(ix.docs[top[0].0 as usize], (0, 0), "簡體問、繁體答");
        let top = r.search("安全邊際是什麼", 1, &mut sc);
        assert_eq!(ix.docs[top[0].0 as usize], (1, 0), "中文問、英文書答（對照詞）");
        let top = r.search("what is momentum investing", 1, &mut sc);
        assert_eq!(ix.docs[top[0].0 as usize], (1, 1));
    }

    #[test]
    fn boosts_move_passages() {
        let books = vec![book("a", &["殖利率高的股票。", "殖利率低的股票。"])];
        let ix = Index::build(&books);
        let mut sc = Scratch::default();
        let plain = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None };
        let first = plain.search("殖利率", 2, &mut sc)[0].0;
        let other = 1 - first;
        let boosts = vec![Boost { q: tokens("殖利率"), book: "a".into(), passage: other, sign: 1 }];
        let boosted = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &boosts, defs: None };
        assert_eq!(boosted.search("殖利率", 2, &mut sc)[0].0, other);
    }

    #[test]
    fn quiz_halves_are_stable() {
        let books = vec![book("a", &["價值投資是用低於價值的價格買進股票的方法，這是葛拉漢說的。", "動能投資是買進過去十二個月漲得多的股票的方法。"])];
        let ix = Index::build(&books);
        let q1 = make_quiz(&ix, &books, &Defs::default(), &[]);
        let q2 = make_quiz(&ix, &books, &Defs::default(), &[]);
        assert_eq!(q1, q2);
        assert!(!q1.is_empty());
        let r = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None };
        let s = score(&r, &ix, &q1, &mut Scratch::default());
        assert_eq!(s.a.n + s.b.n, q1.len());
        assert_eq!(s.a.hit + s.b.hit, q1.len(), "書裡自己的句子一定找得到");
    }

    #[test]
    fn ranks_give_the_same_score_as_scoring() {
        let books = vec![
            book("a", &["價值投資是用低於價值的價格買進股票的方法，這是葛拉漢說的。", "動能投資是買進過去十二個月漲得多的股票的方法。", "債券的利率和價格反向，利率升價格跌。"]),
            book("b", &["The margin of safety is the gap between price and value.", "Momentum investing buys recent winners and sells losers."]),
        ];
        let ix = Index::build(&books);
        let quiz = make_quiz(&ix, &books, &Defs::default(), &[]);
        assert!(!quiz.is_empty());
        for p in [Params::default(), Params { k1: 0.6, b: 0.5 }] {
            let r = Bm25 { index: &ix, params: p, groups: &[], boosts: &[], defs: None };
            let rk = ranks(&r, &ix, &quiz, 20);
            assert_eq!(score_from_ranks(&quiz, &rk), score(&r, &ix, &quiz, &mut Scratch::default()), "名次算出來的成績和直接考的一樣");
        }
        assert_eq!(ix.book_terms.len(), books.len(), "每本書都有重點詞的詞（沒有重點詞就是空的）");
    }

    #[test]
    fn paired_compares_b_half_question_by_question() {
        let q = |half: u8| Question { q: "x".into(), kind: QKind::Sentence, book: "a".into(), passage: 0, half, also: Vec::new() };
        let quiz = vec![q(1), q(1), q(1), q(1), q(0), q(1)];
        // 倒數名次：現任 1/2、1/2、1/3、1/2，挑戰者 1、1、1/3、不在前 k 段→0…最後一題題庫找不到答案，不算；A 半那題也不算
        let a = vec![Some(Some(1)), Some(Some(1)), Some(Some(2)), Some(Some(1)), Some(None), None];
        let b = vec![Some(Some(0)), Some(Some(0)), Some(Some(2)), Some(None), Some(Some(0)), None];
        let p = paired_rr(&quiz, &a, &b);
        assert_eq!(p.n, 4);
        let d = [0.5, 0.5, 0.0, -0.5];
        let mean = d.iter().sum::<f64>() / 4.0;
        let sd = (d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 3.0).sqrt();
        assert!((p.diff - mean).abs() < 1e-12 && (p.t - mean / (sd / 2.0)).abs() < 1e-9, "{p:?}");
        assert!((p.mrr_a - (0.5 + 0.5 + 1.0 / 3.0 + 0.5) / 4.0).abs() < 1e-12);
        // 每題都一樣好：標準誤 0，t 用很大的有限數（JSON 存得下）
        let same = paired_rr(&quiz, &a, &a);
        assert_eq!((same.diff, same.t), (0.0, 0.0));
        let all_up = paired_rr(&quiz, &vec![Some(Some(1)); 6], &vec![Some(Some(0)); 6]);
        assert!(all_up.t.is_finite() && all_up.t > 2.0);
        assert!(serde_json::from_str::<Paired>(&serde_json::to_string(&all_up).unwrap()).is_ok(), "存檔讀得回來");
    }

    #[test]
    fn paired_by_kind_splits_the_b_half() {
        let q = |kind: QKind, half: u8| Question { q: "x".into(), kind, book: "a".into(), passage: 0, half, also: Vec::new() };
        let quiz = vec![q(QKind::Sentence, 1), q(QKind::Heading, 1), q(QKind::Sentence, 1), q(QKind::Heading, 1), q(QKind::Heading, 0), q(QKind::Sentence, 1)];
        // 句子題：現任 1、1、1/2 → 挑戰者 1/2、1/2、1/4（變差）；標題題：現任 0、1/2 → 挑戰者 1、1（變好）；A 半那題不算
        let a = vec![Some(Some(0)), Some(None), Some(Some(0)), Some(Some(1)), Some(Some(5)), Some(Some(1))];
        let b = vec![Some(Some(1)), Some(Some(0)), Some(Some(1)), Some(Some(0)), Some(Some(0)), Some(Some(3))];
        let k = paired_by_kind(&quiz, &a, &b);
        assert_eq!(k.iter().map(|x| x.kind.as_str()).collect::<Vec<_>>(), vec!["句子題", "標題題"]);
        let (sent, head) = (&k[0], &k[1]);
        assert_eq!((sent.n, sent.hit_a, sent.hit_b), (3, 3, 2), "前 3 段：第 4 名不算答對");
        assert!(sent.diff < 0.0 && (sent.mrr_a - 2.5 / 3.0).abs() < 1e-12 && (sent.mrr_b - 1.25 / 3.0).abs() < 1e-12, "{sent:?}");
        assert_eq!((head.n, head.hit_a, head.hit_b), (2, 1, 2));
        assert!(head.diff > 0.0, "{head:?}");
        // 每種題型的 t 和只拿那種題目算的一樣
        let only = |kind: QKind, r: &[Rank]| -> Vec<Rank> { quiz.iter().zip(r).map(|(qq, x)| if qq.kind == kind { *x } else { None }).collect() };
        let direct = paired_rr(&quiz, &only(QKind::Sentence, &a), &only(QKind::Sentence, &b));
        assert_eq!((sent.diff, sent.t, sent.n), (direct.diff, direct.t, direct.n));
        assert!(paired_by_kind(&[], &[], &[]).is_empty());
    }

    #[test]
    fn question_words_are_removed() {
        assert_eq!(clean_query("請問安全邊際是什麼？"), "安全邊際");
        assert_eq!(clean_query("What is the margin of safety?"), "the margin of safety");
        assert!(contains_term("buy low p/e stocks", "p/e"));
        assert!(!contains_term("superb", "per"));
    }
}

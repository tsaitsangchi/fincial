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
use super::text::{fold_str, is_dense, sentences, tokens};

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

/// 全部書的段落索引
#[derive(Debug, Default)]
pub struct Index {
    /// 每段是哪本書（books 的位置）的第幾段
    pub docs: Vec<(u32, u32)>,
    pub lens: Vec<u32>,
    pub avg_len: f64,
    pub postings: HashMap<String, Vec<(u32, u16)>>,
    /// （書的代號, 第幾段）→ 段落編號
    pub by_key: HashMap<(String, u32), u32>,
}

impl Index {
    pub fn build(books: &[Arc<Book>]) -> Self {
        let mut ix = Index::default();
        let mut total = 0u64;
        for (bi, b) in books.iter().enumerate() {
            for (pi, p) in b.passages.iter().enumerate() {
                let d = ix.docs.len() as u32;
                ix.docs.push((bi as u32, pi as u32));
                ix.by_key.insert((b.id.clone(), pi as u32), d);
                let toks = tokens(&p.text);
                ix.lens.push(toks.len() as u32);
                total += toks.len() as u64;
                let mut tf: HashMap<String, u16> = HashMap::new();
                for t in toks {
                    let e = tf.entry(t).or_default();
                    *e = e.saturating_add(1);
                }
                for (t, n) in tf {
                    ix.postings.entry(t).or_default().push((d, n));
                }
            }
        }
        ix.avg_len = if ix.docs.is_empty() { 1.0 } else { (total as f64 / ix.docs.len() as f64).max(1.0) };
        ix
    }

    pub fn df(&self, t: &str) -> usize {
        self.postings.get(t).map_or(0, Vec::len)
    }

    pub fn idf(&self, t: &str) -> f64 {
        let n = self.docs.len() as f64;
        let df = self.df(t) as f64;
        (1.0 + (n - df + 0.5) / (df + 0.5)).ln()
    }

    /// 前 `k` 段（段落編號, 分數）
    pub fn top(&self, q: &[(String, f64)], p: Params, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        if scratch.scores.len() != self.docs.len() {
            scratch.scores = vec![0.0; self.docs.len()];
            scratch.touched.clear();
        }
        for (t, w) in q {
            let Some(post) = self.postings.get(t) else { continue };
            let idf = self.idf(t);
            for &(d, tf) in post {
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
        let mut hits: Vec<(u32, f64)> = scratch.touched.iter().map(|&d| (d, scratch.scores[d as usize])).collect();
        for &d in &scratch.touched {
            scratch.scores[d as usize] = 0.0;
        }
        scratch.touched.clear();
        hits.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(k);
        hits
    }
}

/// 重複用的計分空間（自我測驗一次問上萬題）
#[derive(Debug, Default)]
pub struct Scratch {
    scores: Vec<f64>,
    touched: Vec<u32>,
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
pub trait Retriever {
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
}

impl Retriever for Bm25<'_> {
    fn name(&self) -> String {
        format!("BM25（k1 {}、b {}）", self.params.k1, self.params.b)
    }

    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        let qt = query_tokens(q, self.groups);
        let mut hits = self.index.top(&qt, self.params, if self.boosts.is_empty() { k } else { k.max(30) }, scratch);
        if !self.boosts.is_empty() {
            let base: Vec<String> = tokens(&clean_query(q));
            for b in self.boosts.iter().filter(|b| similar(&base, &b.q)) {
                if let Some(&d) = self.index.by_key.get(&(b.book.clone(), b.passage))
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
}

impl QKind {
    pub fn name(self) -> &'static str {
        match self {
            QKind::Sentence => "句子題",
            QKind::Term => "名詞題",
            QKind::Cross => "跨語言題",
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
}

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

fn ask_term(term: &str) -> String {
    if term.chars().any(is_dense) { format!("{term}是什麼") } else { format!("what is {term}") }
}

/// 出題（每本書最多 30 句子題、10 名詞題、10 跨語言題；抽題用固定的種子）
pub fn make_quiz(index: &Index, books: &[Arc<Book>]) -> Vec<Question> {
    let mut out = Vec::new();
    for b in books {
        // 句子題
        let mut cands: Vec<(u64, u32, String)> = Vec::new();
        for (pi, p) in b.passages.iter().enumerate() {
            for (si, s) in sentences(&p.text).into_iter().enumerate() {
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
            out.push(Question { q: toks.join(" "), kind: QKind::Sentence, book: b.id.clone(), passage: pi, half: 0 });
            n_sent += 1;
        }
        // 名詞題
        let mut seen: HashSet<&str> = HashSet::new();
        for d in &b.definitions {
            if seen.len() == TERMS_PER_BOOK {
                break;
            }
            if seen.insert(d.term.as_str()) {
                out.push(Question { q: ask_term(&d.term), kind: QKind::Term, book: b.id.clone(), passage: d.passage as u32, half: 0 });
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
            out.push(Question { q: ask_term(ask), kind: QKind::Cross, book: b.id.clone(), passage: def.passage as u32, half: 0 });
            n_cross += 1;
        }
    }
    for q in &mut out {
        q.half = (fnv(&format!("{SEED}|{}|{}|{}", q.book, q.q, q.passage)) % 2) as u8;
    }
    out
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

pub fn score(r: &dyn Retriever, index: &Index, quiz: &[Question], scratch: &mut Scratch) -> QuizScore {
    let mut s = QuizScore::default();
    for q in quiz {
        let Some(&want) = index.by_key.get(&(q.book.clone(), q.passage)) else { continue };
        let hit = r.search(&q.q, 3, scratch).iter().any(|h| h.0 == want);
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
    use crate::library::{Book, Passage};

    fn book(id: &str, texts: &[&str]) -> Arc<Book> {
        Arc::new(Book {
            id: id.into(),
            title: id.into(),
            passages: texts.iter().map(|t| Passage { ch: 0, page: 0, text: t.to_string() }).collect(),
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
        let r = Bm25 { index: &ix, params: Params::default(), groups: &groups, boosts: &[] };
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
        let plain = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] };
        let first = plain.search("殖利率", 2, &mut sc)[0].0;
        let other = 1 - first;
        let boosts = vec![Boost { q: tokens("殖利率"), book: "a".into(), passage: other, sign: 1 }];
        let boosted = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &boosts };
        assert_eq!(boosted.search("殖利率", 2, &mut sc)[0].0, other);
    }

    #[test]
    fn quiz_halves_are_stable() {
        let books = vec![book("a", &["價值投資是用低於價值的價格買進股票的方法，這是葛拉漢說的。", "動能投資是買進過去十二個月漲得多的股票的方法。"])];
        let ix = Index::build(&books);
        let q1 = make_quiz(&ix, &books);
        let q2 = make_quiz(&ix, &books);
        assert_eq!(q1, q2);
        assert!(!q1.is_empty());
        let r = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] };
        let s = score(&r, &ix, &q1, &mut Scratch::default());
        assert_eq!(s.a.n + s.b.n, q1.len());
        assert_eq!(s.a.hit + s.b.hit, q1.len(), "書裡自己的句子一定找得到");
    }

    #[test]
    fn question_words_are_removed() {
        assert_eq!(clean_query("請問安全邊際是什麼？"), "安全邊際");
        assert_eq!(clean_query("What is the margin of safety?"), "the margin of safety");
        assert!(contains_term("buy low p/e stocks", "p/e"));
        assert!(!contains_term("superb", "per"));
    }
}

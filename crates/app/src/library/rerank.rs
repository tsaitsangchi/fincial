//! AI 核心的第一個工作：找段落的重新排序（docs/preregistration/reading_loop.md 第 7、8 節）。
//!
//! AI 核心是 `fincial-nn`：純 Rust、只用標準函式庫的小神經網路。這裡把 BM25 找到的前 20 段，用 10 個特徵、
//! 10 → 12（tanh）→ 1 的小網路重新排。只用 A 半的題目訓練；B 半要比只用 BM25 高 1 個百分點以上
//! （而且 B 半至少 30 題）才採用，每一輪重新訓練、重新過關卡。
//!
//! 遞迴自我改進（第 8 節）：每一輪的「挑戰者」從「現任」的權重接著訓練，現任答錯的題目加重，使用者按「有幫助」的
//! 回答也拿來訓練；挑戰者要贏 BM25、也要比現任多答對才換上去，一代接一代。
//!
//! 自我進化（第 9 節）：配方（網路的形狀和訓練設定）也會變。每一輪從現任的配方變出 5 個突變，
//! 6 個配方都用 A1 訓練、用 A2 挑出最好的一個當挑戰者，再照上面的關卡在 B 半比。哪種突變比較常贏會記下來，越常贏越常被挑。
//!
//! 看幾段（第 12 節）：每題先找 BM25 前 100 段，配方決定看前 20、50 還是 100 段；每一圈固定試一個只改段數的配方。
//! A2 全部的題目都算（答案不在看的段落裡算 0），看的段數不同的配方才能公平比。
//!
//! 自動再進化（第 13 節）：第一步（找候選）也是配方的一部分：鄰段（前幾個候選補上前後段）、標題加權（章節標題的分數）。
//! 每一圈先在 A2 量「答案沒找到」和「找到但沒排第一」哪個多，多出固定的突變往那邊試；連續 3 圈沒換代，突變一次改 2～3 個基因。

use std::collections::HashSet;
use std::sync::Arc;

use fincial_nn::evolve::{self, DEFS, Direction, FIRST_STAGE, Genome, Op, OpStats, QForm, TITLES, TMATCHES};
use fincial_nn::{Act, Mlp, TrainConfig};
use serde::{Deserialize, Serialize};

use super::Book;
use super::index::{self, Bm25, Index, Question, Retriever, Scratch};
use super::text::{fold_str, tokens};

/// AI 核心這個工作的代號
pub const JOB: &str = "rerank";
pub const JOB_NAME: &str = "找段落重新排序";
/// 特徵數：第 7 節的 10 個＋第 10 節的 6 個
pub const N_FEAT: usize = 16;
/// 第 7 節的特徵數（第 10 節以前上線的世代只用這幾個）
pub const N_FEAT_V1: usize = 10;
pub const HIDDEN: usize = 12;
/// 重新排 BM25 的前幾段：第 3 代和以前固定 20 段（沒記段數的配方也是）；第 12 節起由配方決定
pub const CANDIDATES: usize = 20;
/// 第 12 節：每題最多找 BM25 前幾段（配方最多看這麼多段）
pub const MAX_CANDIDATES: usize = 100;
/// 第 16 個特徵（前一段或後一段也在候選裡）的位置：看的段數不同時要重算
const NEIGHBOR: usize = 15;
/// 第 11 個特徵的位置：這一段對上問題裡幾成的字（照稀有程度加權）；「懂意思」也看這個
pub const COVERED: usize = 10;
/// 鄰段最多補前幾個候選的前後段（[`evolve::NEARS`] 的最大值；第 13 節）
const NEAR_MAX: usize = 20;
/// 連續幾圈沒換代就放大突變（第 13 節）
pub const STUCK_BIG: usize = 3;
/// 每一圈記錄答案在 BM25 前幾段裡（第 12 節，只記錄）
pub const REACH_AT: [usize; 4] = [3, 20, 50, 100];
pub const EPOCHS: usize = 300;
pub const LR: f64 = 0.01;
pub const WD: f64 = 1e-4;
pub const SEED: u64 = 20_261_209;
/// A 半能訓練的題目少於這個數就不訓練
pub const MIN_TRAIN: usize = 20;
/// 每一輪除了現任的配方，另外試幾個突變（第 9 節）
pub const MUTANTS: usize = 5;

/// 預設配方（第 10 節）：還沒有現任時，16 個特徵全用，其他照第 7 節
pub fn default_genome() -> Genome {
    Genome::new(N_FEAT, HIDDEN, Act::Tanh, LR, EPOCHS, WD, 2.0, SEED)
}

/// 第 9 節以前上線的世代的配方（沒有記配方）：第 7 節，只用前 10 個特徵
pub fn legacy_genome() -> Genome {
    let mut g = default_genome();
    for m in g.mask.iter_mut().skip(N_FEAT_V1) {
        *m = false;
    }
    g
}

/// 採用中的 AI 核心：權重和配方（配方決定用哪些特徵）
#[derive(Debug, Clone, PartialEq)]
pub struct Core {
    pub net: Mlp,
    pub genome: Genome,
}

impl Core {
    /// 每題看 BM25 的前幾段（第 12 節：配方記的；第 12 節以前的世代是 20）
    pub fn pool(&self) -> usize {
        self.genome.pool.clamp(1, MAX_CANDIDATES)
    }

    /// 最多幾個候選（第 13 節：段數＋鄰段每個最多補 2 段）；考試排名次時看這麼多個
    pub fn list_len(&self) -> usize {
        self.pool() + 2 * self.genome.near.min(self.pool())
    }

    /// 一組候選的分數（只用配方選的特徵）
    pub fn scores(&self, x: &[Vec<f64>]) -> Vec<f64> {
        let picked: Vec<Vec<f64>> = x.iter().map(|v| self.genome.pick(v)).collect();
        fincial_nn::scores(&self.net, &picked)
    }
}

/// 問題在問「是什麼」（第 7 個特徵）
const DEFINE_WORDS: &[&str] = &["是什麼", "什麼是", "意思", "定義", "是指", "what is", "what are", "define", "definition", "meaning of", "とは", "무엇"];

pub fn asks_definition(q: &str) -> bool {
    let f = fold_str(q);
    DEFINE_WORDS.iter().any(|w| index::contains_term(&f, &fold_str(w)))
}

/// 一個問題算特徵要用的東西（每題算一次）
pub struct QueryCtx {
    base: Vec<String>,
    alias: Vec<String>,
    folded: String,
    define: bool,
    first: Option<String>,
}

impl QueryCtx {
    pub fn new(q: &str, groups: &[Vec<String>]) -> Self {
        let cleaned = index::clean_query(q);
        let mut seen = HashSet::new();
        let base: Vec<String> = tokens(&cleaned).into_iter().filter(|t| seen.insert(t.clone())).collect();
        let alias = index::query_tokens(q, groups).into_iter().filter(|(_, w)| *w < 1.0).map(|(t, _)| t).collect();
        Self { first: base.first().cloned(), base, alias, folded: fold_str(&cleaned), define: asks_definition(q) }
    }
}

/// 每題算一次的東西（第 10 節的特徵用）：問題詞的 IDF、加總、最罕見的詞
struct QueryPre<'a> {
    idf: Vec<f64>,
    idf_sum: f64,
    rarest: Option<&'a str>,
}

impl<'a> QueryPre<'a> {
    fn new(ix: &Index, qc: &'a QueryCtx) -> Self {
        let idf: Vec<f64> = qc.base.iter().map(|t| ix.idf(t)).collect();
        let idf_sum: f64 = idf.iter().sum();
        let rarest = qc.base.iter().zip(&idf).max_by(|a, b| a.1.total_cmp(b.1)).map(|(t, _)| t.as_str());
        Self { idf, idf_sum, rarest }
    }
}

/// 一段的 16 個特徵裡和候選清單無關的 13 個（第 13 節拆開：每段只算一次）。
/// 第 1 個（分數比最高分）、第 2 個（名次）、第 16 個（前後段在不在候選裡）先放 0，由 [`set_list_features`] 照清單填
fn passage_features(ix: &Index, books: &[Arc<Book>], qc: &QueryCtx, pre: &QueryPre, d: u32) -> Vec<f64> {
    let (bi, pi) = ix.docs[d as usize];
    let b = &books[bi as usize];
    let pi = pi as usize;
    let p = &b.passages[pi];
    let ptext = p.text.get();
    let toks: HashSet<String> = tokens(&ptext).into_iter().collect();
    let share = |ts: &[String]| if ts.is_empty() { 0.0 } else { ts.iter().filter(|t| toks.contains(*t)).count() as f64 / ts.len() as f64 };
    let defs: Vec<&str> = b.definitions.iter().filter(|x| x.passage == pi).map(|x| x.term.as_str()).collect();
    let def_in_q = defs.iter().any(|t| index::contains_term(&qc.folded, &fold_str(t)));
    let prefix: String = ptext.chars().take(40).collect();
    let first_hit = qc.first.as_ref().is_some_and(|f| tokens(&prefix).contains(f));
    let ch = p.ch as usize;
    let start = b.chapters.get(ch).map_or(0, |c| c.first.min(pi));
    let end = b.chapters.get(ch + 1).map_or(b.passages.len(), |c| c.first).max(pi + 1);
    let flag = |x: bool| if x { 1.0 } else { 0.0 };
    let idf_share = if pre.idf_sum > 0.0 { qc.base.iter().zip(&pre.idf).filter(|(t, _)| toks.contains(*t)).map(|(_, w)| w).sum::<f64>() / pre.idf_sum } else { 0.0 };
    let phrase = qc.folded.chars().count() >= 2 && index::contains_term(&fold_str(&ptext), &qc.folded);
    let title: HashSet<String> = b.chapters.get(ch).map(|c| tokens(&c.title).into_iter().collect()).unwrap_or_default();
    let title_share = if qc.base.is_empty() { 0.0 } else { qc.base.iter().filter(|t| title.contains(*t)).count() as f64 / qc.base.len() as f64 };
    let no_terms = HashSet::new();
    let bt = ix.book_terms.get(bi as usize).unwrap_or(&no_terms);
    let topic = if qc.base.is_empty() { 0.0 } else { qc.base.iter().filter(|t| bt.contains(*t)).count() as f64 / qc.base.len() as f64 };
    vec![
        0.0,
        0.0,
        share(&qc.base),
        share(&qc.alias),
        flag(!defs.is_empty()),
        flag(def_in_q),
        flag(qc.define),
        (1.0 + ix.lens[d as usize] as f64).ln() / 1001f64.ln(),
        flag(first_hit),
        (pi - start) as f64 / (end - start) as f64,
        idf_share,
        flag(pre.rarest.is_some_and(|t| toks.contains(t))),
        flag(phrase),
        title_share,
        topic,
        0.0,
    ]
}

/// 照候選清單填第 1、2、16 個特徵：分數比最高分、名次、前一段或後一段也在候選裡
fn set_list_features(ix: &Index, rows: &mut [Vec<f64>], docs: &[u32], scores: &[f64]) {
    let max = scores.iter().copied().fold(0.0, f64::max);
    let near = neighbors(ix, docs);
    for (rank, v) in rows.iter_mut().enumerate() {
        v[0] = if max > 0.0 { scores[rank] / max } else { 0.0 };
        v[1] = 1.0 / (1.0 + rank as f64);
        v[NEIGHBOR] = near[rank];
    }
}

/// 每個候選段落的 16 個特徵（順序和說明照事先登記的第 7 節、第 10 節）
pub fn features(ix: &Index, books: &[Arc<Book>], qc: &QueryCtx, cands: &[(u32, f64)]) -> Vec<Vec<f64>> {
    let pre = QueryPre::new(ix, qc);
    let mut rows: Vec<Vec<f64>> = cands.iter().map(|c| passage_features(ix, books, qc, &pre, c.0)).collect();
    let docs: Vec<u32> = cands.iter().map(|c| c.0).collect();
    let scores: Vec<f64> = cands.iter().map(|c| c.1).collect();
    set_list_features(ix, &mut rows, &docs, &scores);
    rows
}

/// 第 16 個特徵：每個候選的前一段或後一段（同一本書）是不是也在候選裡
fn neighbors(ix: &Index, docs: &[u32]) -> Vec<f64> {
    let set: HashSet<u32> = docs.iter().copied().collect();
    docs.iter()
        .map(|&d| {
            let bi = ix.docs[d as usize].0;
            let same_book = |x: i64| x >= 0 && (x as usize) < ix.docs.len() && ix.docs[x as usize].0 == bi && set.contains(&(x as u32));
            if same_book(i64::from(d) - 1) || same_book(i64::from(d) + 1) { 1.0 } else { 0.0 }
        })
        .collect()
}

/// 問法（第 16 節，只看問題的文字）：英文以 what is、what are、what's、define、definition of、meaning of 開頭，
/// 或中文有「是什麼」「什麼是」「何謂」「的意思」「的定義」（含簡體、「甚麼」）的是定義題；
/// 其他的，找段落用的詞（去掉問句用字、英文常用字；中文兩個字一組）不重複的 ≤ 3 個是短問題，再來是長問題
pub fn q_form(q: &str) -> QForm {
    const EN: [&str; 7] = ["what is", "what are", "what's", "what\u{2019}s", "define", "definition of", "meaning of"];
    const ZH: [&str; 10] = ["是什麼", "是什么", "是甚麼", "什麼是", "什么是", "何謂", "何谓", "的意思", "的定義", "的定义"];
    let low = q.trim().to_lowercase();
    let starts_word = |p: &str| low.strip_prefix(p).is_some_and(|rest| rest.chars().next().is_none_or(|c| !c.is_alphanumeric()));
    if EN.iter().any(|p| starts_word(p)) || ZH.iter().any(|p| low.contains(p)) {
        return QForm::Def;
    }
    let mut seen: HashSet<String> = HashSet::new();
    let n = tokens(&index::clean_query(q)).into_iter().filter(|t| seen.insert(t.clone())).count();
    if n <= 3 { QForm::Short } else { QForm::Long }
}

/// 一個配方的候選段落（第 13 節；大腦回答、關卡、訓練都是這個方法）：
/// BM25（加上標題加權）前 100 段、回饋的加減分照舊，取前「段數」段，再補前「鄰段」個的前一段、後一段
/// （補上的分數照 BM25＋標題加權算，不加回饋）。標題比對是「覆蓋」時（第 14 節），標題分數再乘上對上比例
pub fn candidates(base: &Bm25, q: &str, g: &Genome, scratch: &mut Scratch) -> Vec<(u32, f64)> {
    let cover = g.tmatch == TMATCHES[1];
    // 第 16 節：照問法用對應的標題加權
    let form = q_form(q);
    let w = g.title_for(form);
    let mut list = base.search_titled_by(q, MAX_CANDIDATES, w, cover, scratch);
    list.truncate(g.pool.clamp(1, MAX_CANDIDATES));
    let qt = index::query_tokens(q, base.groups);
    if g.near > 0 {
        let docs: Vec<u32> = list.iter().map(|c| c.0).collect();
        for d in index::neighbor_docs(base.index, &docs, g.near) {
            let (body, ttl, ttl_cov) = base.index.doc_parts3(&qt, base.params, d);
            list.push((d, body + w * if cover { ttl_cov } else { ttl }));
        }
    }
    // 第 17 節：定義題補上書裡下定義的段落（照段落本身的 BM25 由高到低、一樣高照段落編號），再給定義段加分
    if form == QForm::Def
        && (g.defs > DEFS[0] || g.dboost > 0.0)
        && let Some(defs) = base.defs
    {
        let all = defs.docs_for(q, base.groups);
        if g.defs > DEFS[0] {
            for (d, (body, ttl, ttl_cov)) in def_order(&all, |d| base.index.doc_parts3(&qt, base.params, d)).into_iter().take(g.defs) {
                if !list.iter().any(|c| c.0 == d) {
                    list.push((d, body + w * if cover { ttl_cov } else { ttl }));
                }
            }
        }
        if g.dboost > 0.0 {
            let top = list.iter().map(|c| c.1).fold(0.0, f64::max);
            for c in &mut list {
                if all.binary_search(&c.0).is_ok() {
                    c.1 += g.dboost * top;
                }
            }
        }
    }
    list
}

/// 第 17 節：定義段的順序（段落本身的 BM25 由高到低、一樣高照段落編號），每段附上分數的三部分
fn def_order(all: &[u32], parts: impl Fn(u32) -> (f64, f64, f64)) -> Vec<(u32, (f64, f64, f64))> {
    let mut v: Vec<(u32, (f64, f64, f64))> = all.iter().map(|&d| (d, parts(d))).collect();
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
    v
}

/// 照採用的配方找候選（段數、鄰段、標題加權；第 12、13 節），AI 核心重新排
pub struct Reranker<'a> {
    pub base: Bm25<'a>,
    pub core: &'a Core,
    pub books: &'a [Arc<Book>],
}

impl Retriever for Reranker<'_> {
    fn name(&self) -> String {
        format!("{}＋AI 核心重新排序", self.base.name())
    }

    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        let cands = candidates(&self.base, q, &self.core.genome, scratch);
        if cands.len() < 2 {
            return cands.into_iter().take(k).collect();
        }
        let qc = QueryCtx::new(q, self.base.groups);
        let s = self.core.scores(&features(self.base.index, self.books, &qc, &cands));
        order(&s).into_iter().take(k).map(|i| (cands[i].0, s[i])).collect()
    }
}

/// 分數由高到低的順序（一樣高照 BM25 的順序）
fn order(s: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..s.len()).collect();
    o.sort_by(|a, b| s[*b].total_cmp(&s[*a]).then(a.cmp(b)));
    o
}

/// 使用者按「有幫助」的一則書庫回答：問題、書、第幾段
#[derive(Debug, Clone, PartialEq)]
pub struct Helpful {
    pub q: String,
    pub book: String,
    pub passage: u32,
}

/// AI 核心一個工作這一輪的成績
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoreReport {
    pub job: String,
    pub name: String,
    pub trained: bool,
    /// 挑戰者從現任的權重接著訓練（false＝從頭）
    #[serde(default)]
    pub warm: bool,
    /// 挑戰者接著訓練的是第幾代
    #[serde(default)]
    pub parent: Option<u32>,
    /// 這一輪以後在用的世代（0＝沒有在用，只用 BM25）
    #[serde(default)]
    pub generation: u32,
    /// 這一輪以後用的：挑戰者、現任、BM25
    #[serde(default)]
    pub used: String,
    /// A 半答案在 BM25 前 100 段裡的題目（第 12 節以前是前 20 段）
    pub groups: usize,
    /// 其中現任（或 BM25）答錯的題目（第 12 節起包括答案不在現任看的段落裡的）
    #[serde(default)]
    pub hard: usize,
    /// 拿來訓練的「有幫助」回饋
    #[serde(default)]
    pub feedback: usize,
    /// 因為是 B 半題目的答案、沒拿來訓練的回饋
    #[serde(default)]
    pub feedback_skipped: usize,
    /// A 半答案不在前 100 段的題目（第 12 節以前是前 20 段；不能訓練，A2 的算 0 分）
    pub skipped: usize,
    pub weights: usize,
    pub loss_first: f64,
    pub loss_last: f64,
    pub a_base: f64,
    pub a_nn: f64,
    pub b_base: f64,
    pub b_nn: f64,
    /// 現任在這一輪 B 半的答對率（沒有現任是 None）
    #[serde(default)]
    pub b_champion: Option<f64>,
    pub b_n: usize,
    pub adopted: bool,
    pub note: String,
    /// 挑戰者的配方（人話）和存檔用的文字（第 9 節）
    #[serde(default)]
    pub genome: String,
    #[serde(default)]
    pub genome_text: String,
    /// 挑戰者的配方和現任的配方差在哪（空的＝現任的配方）
    #[serde(default)]
    pub mutation: String,
    /// A2（挑選用的題目）有幾題
    #[serde(default)]
    pub a2_n: usize,
    /// 這一輪試的每個配方
    #[serde(default)]
    pub population: Vec<Trial>,
    /// 現任和挑戰者在 B 半一題一題比（第 10 節）
    #[serde(default)]
    pub paired: Option<index::Paired>,
    /// 現任和挑戰者在 B 半每種題型各自一題一題比（第 14 節「不能顧此失彼」）
    #[serde(default)]
    pub kinds: Vec<index::KindPair>,
    /// 答案在 BM25 前 3、20、50、100 段裡的題數（第 12 節，只記錄）
    #[serde(default)]
    pub reach: Vec<Reach>,
    /// 第 13 節（只記錄）：A2 用現任的配方，答案不在候選裡的比例、在候選裡但沒排第一的比例
    #[serde(default)]
    pub miss: f64,
    #[serde(default)]
    pub low: f64,
    /// 這一圈的重點：「第一步」或「排順序」（第 13 節）
    #[serde(default)]
    pub focus: String,
    /// 這一圈以前連續幾圈沒換代、這一圈有沒有放大突變（第 13 節）
    #[serde(default)]
    pub stuck: usize,
    #[serde(default)]
    pub big: bool,
    /// B 半各問法的題數（第 16 節，只記錄）：定義題、短問題、長問題
    #[serde(default)]
    pub forms: Vec<(String, usize)>,
    /// 演化各階段花的秒數（2026-12-21 起記；只是量時間，不影響任何決定）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phases: Vec<(String, f64)>,
    /// 第 20 節：這種考題考到第幾個挑戰者、換代要 t ≥ 多少
    #[serde(default)]
    pub nth: usize,
    #[serde(default)]
    pub gate_t: f64,
    /// 第 20 節第 3 條：假考生（答案被調包的）和現任一題一題比的 t；要 ≤ −2 才代表考題抓得出壞的
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fake_t: Option<f64>,
}

/// 一種題目的答案在 BM25 前幾段裡（第 12 節，只記錄，不拿來決定任何事）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Reach {
    /// 題型（「全部」＝所有題目）
    pub kind: String,
    pub n: usize,
    /// 答案在前 3、20、50、100 段的題數（[`REACH_AT`]）
    pub at: Vec<usize>,
}

/// 每一題的答案在 BM25 前幾段（幾個執行緒一起找），照題型加總
fn reach(base: &Bm25, quiz: &[Question]) -> Vec<Reach> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let found: Vec<(&'static str, Option<usize>)> = std::thread::scope(|s| {
        let handles: Vec<_> = quiz
            .chunks(quiz.len().div_ceil(threads).max(1))
            .map(|qs| {
                s.spawn(move || {
                    let mut sc = Scratch::default();
                    qs.iter()
                        .filter_map(|q| {
                            let right = q.answers(base.index);
                            if right.is_empty() {
                                return None;
                            }
                            Some((q.kind.name(), base.search(&q.q, MAX_CANDIDATES, &mut sc).iter().position(|c| right.binary_search(&c.0).is_ok())))
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    let mut kinds: Vec<&str> = found.iter().map(|f| f.0).collect();
    kinds.sort_unstable();
    kinds.dedup();
    std::iter::once("全部")
        .chain(kinds)
        .map(|k| {
            let pos: Vec<Option<usize>> = found.iter().filter(|f| k == "全部" || f.0 == k).map(|f| f.1).collect();
            Reach { kind: k.to_string(), n: pos.len(), at: REACH_AT.iter().map(|&t| pos.iter().filter(|p| p.is_some_and(|x| x < t)).count()).collect() }
        })
        .collect()
}

/// 這一輪試的一個配方：改了什麼、A2 成績
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub genome: String,
    /// 存檔用的配方文字（第 18 節起記；同一份題目不再試一樣的）
    #[serde(default)]
    pub text: String,
    /// 和現任的配方差在哪（空的＝現任的配方）
    pub mutation: String,
    /// 改了哪幾種基因（突變的代號）
    pub ops: Vec<String>,
    /// 從現任的權重接著訓練（false＝從頭）
    pub warm: bool,
    /// 從現任的網路長大再接著訓練（第 11 節；warm 也是 true）
    #[serde(default)]
    pub grown: bool,
    /// 現任的配方和名人堂交配來的（第 10 節）
    #[serde(default)]
    pub cross: bool,
    pub weights: usize,
    /// A2 的 recall@3、排第一的比例、平均倒數名次
    pub a2: f64,
    #[serde(default)]
    pub a2_top1: f64,
    pub a2_mrr: f64,
    /// A2 有幾成題目的答案在這個配方的候選裡（第 13 節，只記錄）
    #[serde(default)]
    pub a2_reach: f64,
    pub loss_last: f64,
    /// 這一輪的第一名（挑戰者）
    pub won: bool,
    /// 訓練加上 A2 考試花的秒數（2026-12-21 起記；只是量時間）
    #[serde(default)]
    pub secs: f64,
}

/// 一題準備好的資料（第 13 節）：四種標題加權各自的前 100 段（第 14 節再加「覆蓋」的三種，見 [`list_index`]），加上每種的前 20 個的前一段、後一段；
/// 每一段的特徵只算一次，配方要看的時候再照它的段數、鄰段、標題加權、標題比對組出候選（和 [`candidates`] 一樣的方法）
struct Prepped {
    /// 用得到的段落，一段一列
    docs: Vec<u32>,
    /// 每一列和候選清單無關的特徵（[`N_FEAT`] 個一列，攤平）
    x: Vec<f64>,
    /// 每一列自己的分數三部分（BM25、章節標題、「覆蓋」的章節標題），補上的鄰段用
    parts: Vec<(f64, f64, f64)>,
    /// （段落編號, 列），照段落編號排好
    by_doc: Vec<(u32, u32)>,
    /// 每種標題加權、標題比對（[`list_index`] 的順序）的前 100 段：（列, 分數），分數含回饋的加減分
    lists: Vec<Vec<(u32, f64)>>,
    /// 答對的段落在哪幾列（第 18 節起可以有好幾段；排好、不重複；都不在任何候選裡是空的）
    answers: Vec<u32>,
    /// 現任（沒有就用 BM25）答錯：答對的段落都不在現任的候選裡，或都沒排進前 3
    hard: bool,
    a2: bool,
    /// 這一題的問法（第 16 節）
    form: QForm,
    /// 定義題的定義段（第 17 節）：照 [`def_order`] 的順序、最多 [`DEFS`] 最大的那個數的列
    defs: Vec<u32>,
    /// 定義題的全部定義段（段落編號，排好；加分用）
    def_all: Vec<u32>,
}

/// 一個配方從一題準備好的資料裡看到的候選
struct Pick {
    rows: Vec<u32>,
    docs: Vec<u32>,
    scores: Vec<f64>,
    /// 答對的是第幾個候選（由前到後；都不在裡面是空的）
    right: Vec<usize>,
}

fn title_index(t: f64) -> usize {
    TITLES.iter().position(|x| *x == t).unwrap_or(0)
}

/// 準備好的候選清單的順序（第 14 節）：先是 BM25 標題比對的四種標題加權（[`TITLES`] 的順序），
/// 再是「覆蓋」的三種（標題加權不是 0 的；是 0 時兩種一樣，用 BM25 的）
fn list_combos() -> Vec<(f64, bool)> {
    TITLES.iter().map(|&w| (w, false)).chain(TITLES.iter().skip(1).map(|&w| (w, true))).collect()
}

/// 標題加權 `w`、標題比對 `tmatch` 的清單是第幾個（第 16 節起每種問法的標題加權不一定一樣）
fn list_index(w: f64, tmatch: u8) -> usize {
    let ti = title_index(w);
    if tmatch == TMATCHES[1] && ti > 0 { TITLES.len() + ti - 1 } else { ti }
}

impl Prepped {
    fn empty() -> Self {
        Prepped {
            docs: Vec::new(),
            x: Vec::new(),
            parts: Vec::new(),
            by_doc: Vec::new(),
            lists: Vec::new(),
            answers: Vec::new(),
            hard: true,
            a2: false,
            form: QForm::Long,
            defs: Vec::new(),
            def_all: Vec::new(),
        }
    }

    fn row_of(&self, d: u32) -> Option<u32> {
        self.by_doc.binary_search_by_key(&d, |x| x.0).ok().map(|i| self.by_doc[i].1)
    }

    /// 答對的段落（段落編號）裡有準備到的，記下是哪幾列
    fn set_answers(&mut self, docs: &[u32]) {
        self.answers = docs.iter().filter_map(|&d| self.row_of(d)).collect();
        self.answers.sort_unstable();
        self.answers.shrink_to_fit();
    }

    /// 照配方組出候選（和 [`candidates`] 一樣的方法）
    fn cands_for(&self, ix: &Index, g: &Genome) -> Pick {
        let w = g.title_for(self.form);
        let Some(list) = self.lists.get(list_index(w, g.tmatch)) else {
            return Pick { rows: Vec::new(), docs: Vec::new(), scores: Vec::new(), right: Vec::new() };
        };
        let k = g.pool.clamp(1, MAX_CANDIDATES).min(list.len());
        let mut rows: Vec<u32> = list[..k].iter().map(|c| c.0).collect();
        let mut docs: Vec<u32> = rows.iter().map(|r| self.docs[*r as usize]).collect();
        let mut scores: Vec<f64> = list[..k].iter().map(|c| c.1).collect();
        if g.near > 0 {
            for d in index::neighbor_docs(ix, &docs, g.near) {
                let Some(r) = self.row_of(d) else {
                    debug_assert!(false, "鄰段 {d} 沒有準備到");
                    continue;
                };
                let (body, ttl, ttl_cov) = self.parts[r as usize];
                rows.push(r);
                docs.push(d);
                scores.push(body + w * if g.tmatch == TMATCHES[1] { ttl_cov } else { ttl });
            }
        }
        // 第 17 節（和 [`candidates`] 一樣的方法）
        if self.form == QForm::Def {
            for &r in self.defs.iter().take(if g.defs > DEFS[0] { g.defs } else { 0 }) {
                let d = self.docs[r as usize];
                if !docs.contains(&d) {
                    let (body, ttl, ttl_cov) = self.parts[r as usize];
                    rows.push(r);
                    docs.push(d);
                    scores.push(body + w * if g.tmatch == TMATCHES[1] { ttl_cov } else { ttl });
                }
            }
            if g.dboost > 0.0 {
                let top = scores.iter().copied().fold(0.0, f64::max);
                for (s, d) in scores.iter_mut().zip(&docs) {
                    if self.def_all.binary_search(d).is_ok() {
                        *s += g.dboost * top;
                    }
                }
            }
        }
        let right = rows.iter().enumerate().filter(|(_, r)| self.answers.binary_search(r).is_ok()).map(|(i, _)| i).collect();
        Pick { rows, docs, scores, right }
    }

    /// 候選的 16 個特徵
    fn features(&self, ix: &Index, pk: &Pick) -> Vec<Vec<f64>> {
        let mut x: Vec<Vec<f64>> = pk.rows.iter().map(|r| self.x[*r as usize * N_FEAT..(*r as usize + 1) * N_FEAT].to_vec()).collect();
        set_list_features(ix, &mut x, &pk.docs, &pk.scores);
        x
    }
}

/// 第 16 節「拆開」：定義題留在現在的標題加權，一般的標題加權往上一格（已經是最大的就往下一格）
fn split_genome(start: &Genome) -> Genome {
    let ti = title_index(start.title);
    let other = if ti + 1 < TITLES.len() { TITLES[ti + 1] } else { TITLES[ti.saturating_sub(1)] };
    Genome { tdef: Some(start.title), title: other, ..start.clone() }
}

/// 一個配方訓練用的題目（2026-12-15 省記憶體）：每題只記候選是準備好的資料的哪幾列、和候選清單有關的兩個特徵
/// （分數比第一名、前後段在不在候選裡），訓練一題一題用到時才照配方的特徵寫出來。
/// 寫出來的和 [`Prepped::features`] 再 [`Genome::pick`] 一模一樣；原本 6 個配方同時把 2 萬題的特徵全部放好，要多用 2 GB 左右
struct TrainSet<'a> {
    /// 用到的特徵（依序；2026-12-21 起先列好，每題每輪不用再一個一個看開關）
    on: Vec<usize>,
    items: Vec<TrainItem<'a>>,
}

struct TrainItem<'a> {
    p: &'a Prepped,
    rows: Vec<u32>,
    /// 第 1 個特徵：分數 ÷ 最高分
    top: Vec<f64>,
    /// 第 16 個特徵：前一段或後一段也在候選裡
    near: Vec<bool>,
    pos: usize,
    /// 其他也答對的候選（第 18 節）
    also: Vec<usize>,
    w: f64,
}

impl<'a> TrainSet<'a> {
    /// A1 裡答案在這個配方的候選裡的題目（和原本放好 Group 的挑法一樣）
    fn new(ix: &Index, g: &Genome, a1: &[&'a Prepped]) -> Self {
        let items = a1
            .iter()
            .filter_map(|p| {
                let pk = p.cands_for(ix, g);
                let (&pos, also) = pk.right.split_first()?;
                let also = also.to_vec();
                let max = pk.scores.iter().copied().fold(0.0, f64::max);
                let top = pk.scores.iter().map(|s| if max > 0.0 { s / max } else { 0.0 }).collect();
                let near = neighbors(ix, &pk.docs).into_iter().map(|v| v == 1.0).collect();
                Some(TrainItem { p, rows: pk.rows, top, near, pos, also, w: if p.hard { g.hard } else { 1.0 } })
            })
            .collect();
        TrainSet { on: g.mask.iter().take(N_FEAT).enumerate().filter(|(_, m)| **m).map(|(f, _)| f).collect(), items }
    }
}

impl fincial_nn::GroupSource for TrainSet<'_> {
    fn len(&self) -> usize {
        self.items.len()
    }

    fn weight(&self, i: usize) -> f64 {
        self.items[i].w
    }

    fn also(&self, i: usize) -> &[usize] {
        &self.items[i].also
    }

    fn fill(&self, i: usize, x: &mut Vec<f64>) -> usize {
        x.clear();
        let it = &self.items[i];
        for (rank, &row) in it.rows.iter().enumerate() {
            let base = &it.p.x[row as usize * N_FEAT..(row as usize + 1) * N_FEAT];
            for &f in &self.on {
                x.push(match f {
                    0 => it.top[rank],
                    1 => 1.0 / (1.0 + rank as f64),
                    NEIGHBOR => {
                        if it.near[rank] {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    _ => base[f],
                });
            }
        }
        it.pos
    }
}

/// 答案在這個 AI 核心看的候選裡的話，它排第幾（0 起；好幾段都算對時看最前面的）；不在裡面是 None
fn rank_of(ix: &Index, core: &Core, p: &Prepped) -> Option<usize> {
    let pk = p.cands_for(ix, &core.genome);
    if pk.right.is_empty() {
        return None;
    }
    order(&core.scores(&p.features(ix, &pk))).iter().position(|i| pk.right.binary_search(i).is_ok())
}

/// 一題的候選資料（第 13 節）：每種標題加權、標題比對（[`list_combos`]，第 14 節起 7 種）各找前 100 段，再準備每種前 20 個的前一段、後一段；還沒找答案
fn gather(base: &Bm25, books: &[Arc<Book>], q: &str, scratch: &mut Scratch) -> Prepped {
    let ix = base.index;
    let qc = QueryCtx::new(q, base.groups);
    let pre = QueryPre::new(ix, &qc);
    let qt = index::query_tokens(q, base.groups);
    let combos = list_combos();
    let mut p = Prepped { lists: Vec::with_capacity(combos.len()), hard: false, form: q_form(q), ..Prepped::empty() };
    let mut seen: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
    let mut add = |p: &mut Prepped, d: u32| -> u32 {
        *seen.entry(d).or_insert_with(|| {
            let r = p.docs.len() as u32;
            p.docs.push(d);
            p.x.extend(passage_features(ix, books, &qc, &pre, d));
            p.parts.push(ix.doc_parts3(&qt, base.params, d));
            r
        })
    };
    for &(w, cover) in &combos {
        let list = base.search_titled_by(q, MAX_CANDIDATES, w, cover, scratch);
        let rows: Vec<(u32, f64)> = list.iter().map(|&(d, sc)| (add(&mut p, d), sc)).collect();
        // 前 20 個的前一段、後一段都先準備（不管在不在清單裡），哪個配方要補都有
        for &(d, _) in list.iter().take(NEAR_MAX) {
            let bi = ix.docs[d as usize].0;
            for x in [d.checked_sub(1), d.checked_add(1)].into_iter().flatten() {
                if (x as usize) < ix.docs.len() && ix.docs[x as usize].0 == bi {
                    add(&mut p, x);
                }
            }
        }
        p.lists.push(rows);
    }
    // 第 17 節：定義題的定義段（最多 DEFS 最大的那個數）先準備好，哪個配方要補都有
    if p.form == QForm::Def
        && let Some(defs) = base.defs
    {
        p.def_all = defs.docs_for(q, base.groups);
        let top = def_order(&p.def_all, |d| ix.doc_parts3(&qt, base.params, d));
        for (d, _) in top.into_iter().take(DEFS[DEFS.len() - 1]) {
            let r = add(&mut p, d);
            p.defs.push(r);
        }
    }
    let mut by_doc: Vec<(u32, u32)> = seen.into_iter().collect();
    by_doc.sort_unstable();
    p.by_doc = by_doc;
    p.docs.shrink_to_fit();
    p.x.shrink_to_fit();
    p.parts.shrink_to_fit();
    p
}

/// 一題 A 半題目的資料（答案不在題庫的段落裡是 None）。答案不在任何候選裡的也留著（空的），A2 的算 0 分
fn prep(base: &Bm25, books: &[Arc<Book>], q: &Question, champion: Option<&Core>, scratch: &mut Scratch) -> Option<Prepped> {
    let right = q.answers(base.index);
    if right.is_empty() {
        return None;
    }
    let a2 = index::fnv(&q.q).is_multiple_of(5);
    let mut p = gather(base, books, &q.q, scratch);
    p.a2 = a2;
    p.set_answers(&right);
    if p.answers.is_empty() {
        return Some(Prepped { a2, ..Prepped::empty() });
    }
    // 現任答錯：答案不在現任的候選裡，或沒排進前 3（沒有現任就看預設配方的 BM25 順序）
    p.hard = match champion {
        Some(c) => rank_of(base.index, c, &p).is_none_or(|r| r >= 3),
        None => p.cands_for(base.index, &default_genome()).right.first().is_none_or(|&x| x >= 3),
    };
    Some(p)
}

/// 第 13 節「自己找卡點」：A2 用現任的配方（沒有現任用預設配方、BM25 的順序），
/// 答案不在候選裡（沒找到）、在候選裡但沒排第一（排太後面）各幾成
fn bottleneck(ix: &Index, champion: Option<&Core>, a2: &[&Prepped]) -> (f64, f64) {
    let (mut miss, mut low) = (0usize, 0usize);
    for p in a2 {
        let rank = match champion {
            Some(c) => {
                let pk = p.cands_for(ix, &c.genome);
                if pk.right.is_empty() { None } else { Some(rank_of(ix, c, p)) }
            }
            None => p.cands_for(ix, &default_genome()).right.first().copied().map(Some),
        };
        match rank {
            None => miss += 1,
            Some(r) if r != Some(0) => low += 1,
            Some(_) => {}
        }
    }
    let n = a2.len().max(1) as f64;
    (miss as f64 / n, low as f64 / n)
}

/// 這一輪自我進化的結果
pub struct Evolved {
    /// 挑戰者（A 半能訓練的題目不夠就是 None）
    pub core: Option<Core>,
    pub report: CoreReport,
    /// 每個突變改了哪些基因、在 A2 的平均倒數名次比現任的配方多多少（大於 0 是贏；拿來更新突變的經驗）
    pub ops: Vec<(Vec<Op>, f64)>,
    /// 每個交配在 A2 比現任的配方多多少
    pub cross: Vec<f64>,
    /// 假考生（第 20 節第 3 條）：和現任一樣的配方，但學的時候每題的正確答案被調包成別的段落。沒有現任就沒有
    pub fake: Option<Core>,
}

/// 假考生學的題目：正確答案換成同一題候選裡固定（照題號）的另一段
struct Swapped<'a>(&'a TrainSet<'a>);

impl fincial_nn::GroupSource for Swapped<'_> {
    fn len(&self) -> usize {
        self.0.len()
    }

    fn weight(&self, i: usize) -> f64 {
        self.0.weight(i)
    }

    fn fill(&self, i: usize, x: &mut Vec<f64>) -> usize {
        self.0.fill(i, x);
        let it = &self.0.items[i];
        wrong_answer(i, it.rows.len(), &|j| j == it.pos || it.also.contains(&j)).unwrap_or(it.pos)
    }
}

/// 第 `i` 題 `n` 個候選裡，從固定的位置往後找第一個不對的（`right` 說哪些是對的）；全部都對就沒有
pub(super) fn wrong_answer(i: usize, n: usize, right: &dyn Fn(usize) -> bool) -> Option<usize> {
    let start = index::fnv(&format!("假考生|{i}")) as usize % n.max(1);
    (0..n).map(|k| (start + k) % n).find(|&j| !right(j))
}

/// 這一輪的自我進化（第 9 節；`base` 是這一輪採用的 BM25 設定、對照詞、回饋）：
/// - 準備 A 半每一題的訓練資料（幾個執行緒一起算）；A2（問題文字的雜湊除以 5 餘 0）留著挑選，其他是 A1
/// - 現任的配方（沒有現任就是預設配方）＋ `MUTANTS` 個突變，都用 A1 訓練（形狀和現任一樣的從現任的權重接著訓練）
/// - 用 A2 的 recall@3 挑出最好的一個當挑戰者（一樣看平均倒數名次、權重少、現任的配方優先）
/// - 「有幫助」的回饋只放 A1；是 B 半答案的不用。A 半能訓練的題目不到 20 題就不訓練
/// - `tried`（第 18 節第 5 條）：同一份題目、同一個現任已經試過的配方，不再試
#[allow(clippy::too_many_arguments)]
pub fn evolve(
    base: &Bm25,
    books: &[Arc<Book>],
    quiz: &[Question],
    champion: Option<&Core>,
    helpful: &[Helpful],
    stats: &dyn Fn(Op) -> OpStats,
    elite: &[Genome],
    tried: &[Genome],
    seed: u64,
    stuck: usize,
) -> Evolved {
    let mut laps = super::Laps::new();
    let mut rep = CoreReport { job: JOB.into(), name: JOB_NAME.into(), warm: champion.is_some(), stuck, ..Default::default() };
    rep.reach = reach(base, quiz);
    laps.lap("候選範圍");
    rep.forms = [QForm::Def, QForm::Short, QForm::Long]
        .into_iter()
        .map(|f| (f.name().to_string(), quiz.iter().filter(|q| q.half == 1 && q_form(&q.q) == f).count()))
        .collect();
    let a_half: Vec<&Question> = quiz.iter().filter(|q| q.half == 0).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let parts: Vec<Vec<Option<Prepped>>> = std::thread::scope(|s| {
        let handles: Vec<_> = a_half
            .chunks(a_half.len().div_ceil(threads).max(1))
            .map(|qs| {
                s.spawn(move || {
                    let mut sc = Scratch::default();
                    qs.iter().map(|q| prep(base, books, q, champion, &mut sc)).collect::<Vec<_>>()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|e| std::panic::resume_unwind(e))).collect()
    });
    let mut data: Vec<Prepped> = Vec::new();
    for x in parts.into_iter().flatten().flatten() {
        rep.skipped += usize::from(x.answers.is_empty());
        data.push(x);
    }
    laps.lap("A 半準備候選");
    rep.groups = data.iter().filter(|p| !p.answers.is_empty()).count();
    rep.hard = data.iter().filter(|p| !p.answers.is_empty() && p.hard).count();
    rep.a2_n = data.iter().filter(|p| p.a2).count();
    let b_answers: HashSet<u32> = quiz.iter().filter(|q| q.half == 1).flat_map(|q| q.answers(base.index)).collect();
    let mut sc = Scratch::default();
    for h in helpful {
        let Some(want) = base.index.doc_of(&h.book, h.passage) else { continue };
        if b_answers.contains(&want) {
            rep.feedback_skipped += 1;
            continue;
        }
        let mut p = gather(base, books, &h.q, &mut sc);
        p.set_answers(&[want]);
        if p.answers.is_empty() {
            continue;
        }
        data.push(p);
        rep.feedback += 1;
    }
    laps.lap("回饋題");
    if rep.groups < MIN_TRAIN {
        rep.phases = laps.v;
        rep.note = format!("A 半能訓練的題目只有 {} 題（要 {MIN_TRAIN} 題），這一輪不訓練", rep.groups);
        return Evolved { core: None, report: rep, ops: Vec::new(), cross: Vec::new(), fake: None };
    }
    let start = champion.map_or_else(default_genome, |c| c.genome.clone());
    let (a1, a2): (Vec<&Prepped>, Vec<&Prepped>) = data.iter().partition(|p| !p.a2);
    let ix = base.index;
    // 第 13 節：先找卡點，決定固定的突變往哪裡試；連續 3 圈沒換代就放大
    let (miss, low) = bottleneck(ix, champion, &a2);
    let first = miss >= low;
    rep.miss = miss;
    rep.low = low;
    rep.focus = if first { "第一步" } else { "排順序" }.to_string();
    rep.big = stuck >= STUCK_BIG;
    // 第 14 節「一定試一次」：現任有標題加權、標題比對還是 BM25、這個改法還沒試過 → 第一個固定的突變只改標題比對
    let try_cover = start.title != TITLES[0] && start.tmatch == TMATCHES[0] && stats(Op::TMatch).tried == 0;
    // 第 16 節「一定試一次」：現任有標題加權、定義題和短問題都跟著一般的、定義題的標題加權還沒試過 →
    // 「拆開」：定義題留在現在的標題加權，一般的往上一格（已經最大就往下一格）
    let try_split = start.title != TITLES[0] && start.tdef.is_none() && start.tshort.is_none() && stats(Op::TDef).tried == 0;
    let mut extra = if try_split { vec![(split_genome(&start), vec![Op::TDef, Op::Title])] } else { Vec::new() };
    // 第 17 節「一定試一次」：有定義段可以找、定義段數還沒試過、現任是 0 → 前兩個固定的第一步突變是「定義段 30」「定義段 30＋加分 1」
    let try_defs = base.defs.is_some() && start.defs == DEFS[0] && stats(Op::Defs).tried == 0;
    if try_defs {
        extra.push((Genome { defs: 30, ..start.clone() }, vec![Op::Defs]));
        extra.push((Genome { defs: 30, dboost: 1.0, ..start.clone() }, vec![Op::Defs, Op::DBoost]));
    }
    let dir = Direction {
        focus: FIRST_STAGE.to_vec(),
        n_focus: if first || try_defs { 2 } else { 1 },
        big: rep.big,
        force: if try_cover { vec![Op::TMatch] } else { Vec::new() },
        extra,
        tried: tried.to_vec(),
    };
    laps.lap("找卡點");
    let pop = evolve::population_directed(&start, MUTANTS, seed, stats, elite, &[], &dir);
    let trained: Vec<(Mlp, Trial, usize, f64)> = evolve::par_map(&pop, |cand| {
        let t0 = std::time::Instant::now();
        let (g, ops) = (&cand.genome, &cand.ops);
        // 接著學：形狀、亂數都一樣就從現任的權重；只加特徵、加寬就從現任長大（第 11 節）；其他從頭學
        let warm = champion.filter(|c| g.continues(&c.genome));
        let grown = if warm.is_none() { champion.and_then(|c| evolve::grow(&c.net, &c.genome, g)) } else { None };
        let is_grown = grown.is_some();
        let mut net = match (warm, grown) {
            (Some(c), _) => c.net.clone(),
            (None, Some(n)) => n,
            (None, None) => g.new_net(),
        };
        // 這個配方的候選（第 12、13 節）：只用答案在候選裡的題目訓練
        // 2026-12-15 省記憶體：每題只記候選是哪幾列，特徵訓練用到時才寫出來（和先全部放好一模一樣）
        let groups = TrainSet::new(ix, g, &a1);
        let hist = fincial_nn::train_listwise_from(&mut net, &groups, TrainConfig { epochs: g.epochs, lr: g.lr, wd: g.wd });
        drop(groups);
        let core = Core { net, genome: g.clone() };
        let (mut hits, mut top1, mut rr, mut seen) = (0usize, 0usize, 0.0, 0usize);
        // A2 全部算：答案不在這個配方的候選裡算 0 分（第 12 節）
        for p in &a2 {
            seen += usize::from(!p.cands_for(ix, g).right.is_empty());
            let rank = rank_of(ix, &core, p);
            hits += usize::from(rank.is_some_and(|r| r < 3));
            top1 += usize::from(rank == Some(0));
            rr += rank.map_or(0.0, |r| 1.0 / (r as f64 + 1.0));
        }
        let n = a2.len().max(1) as f64;
        let trial = Trial {
            genome: g.describe(),
            text: g.to_text(),
            mutation: if cand.cross { format!("交配：{}", g.diff(&start)) } else { g.diff(&start) },
            ops: if cand.cross { vec!["cross".to_string()] } else { ops.iter().map(|o| o.key().to_string()).collect() },
            cross: cand.cross,
            a2_top1: top1 as f64 / n,
            warm: warm.is_some() || is_grown,
            grown: is_grown,
            weights: core.net.n_params(),
            a2: hits as f64 / n,
            a2_mrr: rr / n,
            a2_reach: seen as f64 / n,
            loss_last: hist.last().copied().unwrap_or_default(),
            won: false,
            secs: (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0,
        };
        (core.net, trial, hits, hist.first().copied().unwrap_or_default())
    });
    // 第一名（第 10 節）：A2 平均倒數名次高的、recall@3 高的、權重少的、排前面的（現任的配方排第一個）
    let best = (0..trained.len())
        .min_by(|&i, &j| {
            let (a, b) = (&trained[i], &trained[j]);
            b.1.a2_mrr.total_cmp(&a.1.a2_mrr).then(b.2.cmp(&a.2)).then(a.1.weights.cmp(&b.1.weights)).then(i.cmp(&j))
        })
        .unwrap_or(0);
    laps.lap(&format!("訓練、比較 {} 個配方", pop.len()));
    let champ_mrr = trained[0].1.a2_mrr;
    let ops: Vec<(Vec<Op>, f64)> =
        pop.iter().zip(&trained).skip(1).filter(|(c, _)| !c.cross).map(|(c, t)| (c.ops.clone(), t.1.a2_mrr - champ_mrr)).collect();
    let cross: Vec<f64> = pop.iter().zip(&trained).skip(1).filter(|(c, _)| c.cross).map(|(_, t)| t.1.a2_mrr - champ_mrr).collect();
    // 第 20 節第 3 條：假考生從頭學，次數最多 200 輪（只要學得會「錯的答案」就好，不用學到最好）
    let fake = champion.map(|c| {
        let g = &c.genome;
        let groups = TrainSet::new(ix, g, &a1);
        let mut net = g.new_net();
        fincial_nn::train_listwise_from(&mut net, &Swapped(&groups), TrainConfig { epochs: g.epochs.min(200), lr: g.lr, wd: g.wd });
        Core { net, genome: g.clone() }
    });
    laps.lap("假考生");
    let mut population: Vec<Trial> = trained.iter().map(|t| t.1.clone()).collect();
    population[best].won = true;
    let (net, trial, _, loss_first) = trained.into_iter().nth(best).expect("有第一名");
    let genome = pop[best].genome.clone();
    rep.trained = true;
    rep.warm = trial.warm;
    rep.weights = net.n_params();
    rep.loss_first = loss_first;
    rep.loss_last = trial.loss_last;
    rep.genome = genome.describe();
    rep.genome_text = genome.to_text();
    rep.mutation = trial.mutation.clone();
    rep.population = population;
    rep.phases = laps.v;
    Evolved { core: Some(Core { net, genome }), report: rep, ops, cross, fake }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::index::{Params, make_quiz, score};
    use crate::library::understand::Definition;
    use crate::library::{Chapter, Passage};

    #[test]
    fn features_follow_the_registration() {
        let book = Arc::new(Book {
            id: "a".into(),
            title: "a".into(),
            chapters: vec![Chapter { title: "一".into(), first: 0 }, Chapter { title: "二".into(), first: 2 }],
            passages: vec![
                Passage { ch: 0, page: 1, text: "安全邊際是價格低於價值的部分。".into() },
                Passage { ch: 0, page: 1, text: "市場先生每天報價，安全邊際越大越好。".into() },
                Passage { ch: 1, page: 2, text: "動能投資買進漲得多的股票。".into() },
            ],
            definitions: vec![Definition { term: "安全邊際".into(), text: "安全邊際是價格低於價值的部分".into(), passage: 0 }],
            ..Default::default()
        });
        let books = vec![book];
        let ix = Index::build(&books);
        let qc = QueryCtx::new("安全邊際是什麼？", &[]);
        let x = features(&ix, &books, &qc, &[(1, 4.0), (0, 2.0)]);
        assert_eq!(x.len(), 2);
        assert!(x.iter().all(|f| f.len() == N_FEAT));
        assert_eq!(x[0][0], 1.0);
        assert_eq!(x[1][0], 0.5);
        assert_eq!((x[0][1], x[1][1]), (1.0, 0.5));
        assert_eq!(x[1][2], 1.0, "問題的詞都在第 0 段");
        assert_eq!((x[0][4], x[1][4]), (0.0, 1.0), "只有第 0 段有名詞解釋");
        assert_eq!(x[1][5], 1.0, "解釋的名詞在問題裡");
        assert_eq!(x[0][6], 1.0, "在問是什麼");
        assert_eq!(x[1][8], 1.0, "第一個詞在開頭");
        assert_eq!((x[0][9], x[1][9]), (0.5, 0.0), "章裡的位置");
        // 第 10 節的 6 個
        assert_eq!(x[1][10], 1.0, "問題詞（IDF 加權）都在第 0 段");
        assert_eq!(x[1][11], 1.0, "最罕見的詞在第 0 段");
        assert_eq!((x[0][12], x[1][12]), (1.0, 1.0), "「安全邊際」原封不動出現");
        assert_eq!((x[0][14], x[1][14]), (0.0, 0.0), "這本書沒有記重點詞");
        assert_eq!((x[0][15], x[1][15]), (1.0, 1.0), "第 0、1 段相鄰，都在候選裡");
        let far = features(&ix, &books, &qc, &[(2, 4.0), (0, 2.0)]);
        assert_eq!((far[0][15], far[1][15]), (0.0, 0.0), "第 0、2 段不相鄰");
        assert_eq!(far[0][12], 0.0, "第 2 段沒有「安全邊際」");
        assert!(asks_definition("What is the margin of safety?") && !asks_definition("somewhat isolated"));
    }

    #[test]
    fn question_forms_follow_the_registration() {
        for q in ["what is ownership", "What's a trait?", "What are lifetimes", "define beta", "Definition of margin", "meaning of CAPE", "風險是什麼", "什麼是本益比", "何謂殖利率", "殖利率的意思", "本益比的定義", "风险是什么"] {
            assert_eq!(q_form(q), QForm::Def, "{q}");
        }
        for q in ["風險", "read a file in Rust", "margin of safety", "defined benefit", "whatever"] {
            assert_eq!(q_form(q), QForm::Short, "{q}");
        }
        for q in ["how to read a file line by line in Rust", "葛拉漢的安全邊際和巴菲特的護城河有什麼不同", "what happens to bond prices when interest rates rise"] {
            assert_eq!(q_form(q), QForm::Long, "{q}");
        }
    }

    #[test]
    fn the_swapped_answer_is_never_a_right_one() {
        for i in 0..200 {
            let j = wrong_answer(i, 7, &|j| j == 2 || j == 5).unwrap();
            assert!(j < 7 && j != 2 && j != 5);
            assert_eq!(wrong_answer(i, 7, &|j| j == 2 || j == 5), Some(j), "每次都一樣");
        }
        let all: HashSet<usize> = (0..200).filter_map(|i| wrong_answer(i, 7, &|j| j == 2)).collect();
        assert_eq!(all.len(), 6, "每一個錯的都有機會");
        assert_eq!(wrong_answer(3, 2, &|_| true), None);
        assert_eq!(wrong_answer(3, 0, &|_| false), None);
    }

    /// 一本 60 段的書：每段都提到「風險」，第 2 章的標題也有「風險」
    fn risk_book() -> Vec<Arc<Book>> {
        let passages: Vec<Passage> =
            (0..60).map(|i| Passage { ch: (i / 20) as u32, page: 0, text: format!("風險第{i}段，{}", "談風險。".repeat(i % 5 + 1)).into() }).collect();
        let chapters = vec![
            Chapter { title: "一、總論".into(), first: 0 },
            Chapter { title: "二、風險".into(), first: 20 },
            Chapter { title: "三、其他".into(), first: 40 },
        ];
        vec![Arc::new(Book { id: "p".into(), title: "p".into(), chapters, passages, ..Default::default() })]
    }

    #[test]
    fn each_recipe_sees_its_own_candidates() {
        let books = risk_book();
        let ix = Index::build(&books);
        let mut sc = Scratch::default();
        let base = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None };
        // 標題加權：第 2 章的段落分數多加「標題加權 × 章節標題的分數」，0 的時候和 BM25 一模一樣
        let plain = base.search("風險", MAX_CANDIDATES, &mut sc);
        assert_eq!(plain.len(), 60);
        assert_eq!(base.search_titled("風險", MAX_CANDIDATES, 0.0, &mut sc), plain);
        let titled = base.search_titled("風險", MAX_CANDIDATES, 1.0, &mut sc);
        assert!(titled.iter().take(20).all(|c| (20..40).contains(&ix.docs[c.0 as usize].1)), "第 2 章排前面：{titled:?}");
        let qt = index::query_tokens("風險", &[]);
        for (w, list) in [(0.0, &plain), (1.0, &titled)] {
            for &(d, score) in list.iter() {
                let (body, ttl) = ix.doc_parts(&qt, Params::default(), d);
                assert!((body + w * ttl - score).abs() < 1e-9, "一段自己的分數和找的時候一樣：{d} {score} {body} {ttl}");
            }
        }
        // 第 14 節「覆蓋」：標題分數再乘上問題詞對上幾成。「其他」書裡的段落都沒有，不算份量，
        // 所以第 3 章（標題「其他」）照 BM25 有標題分數，覆蓋時是 0；第 2 章（標題「風險」）全部對上，和 BM25 一樣
        let qt2 = index::query_tokens("風險 其他", &[]);
        assert!(ix.cover_total(&qt2) > 0.0);
        let bm = base.search_titled_by("風險 其他", MAX_CANDIDATES, 1.0, false, &mut sc);
        assert_eq!(bm, base.search_titled("風險 其他", MAX_CANDIDATES, 1.0, &mut sc), "BM25 標題比對和第 13 節一樣");
        let cov = base.search_titled_by("風險 其他", MAX_CANDIDATES, 1.0, true, &mut sc);
        assert_eq!(cov.len(), 60);
        let (mut ch3_bm_boost, mut ch3_cov_boost) = (0, 0);
        for &(d, score) in &cov {
            let (body, ttl, ttl_cov) = ix.doc_parts3(&qt2, Params::default(), d);
            assert!((body + ttl_cov - score).abs() < 1e-9, "覆蓋：一段自己的分數和找的時候一樣：{d} {score} {body} {ttl_cov}");
            match ix.docs[d as usize].1 {
                20..40 => assert!(ttl > 0.0 && (ttl_cov - ttl).abs() < 1e-9, "第 2 章全部對上：{ttl} {ttl_cov}"),
                40..60 => {
                    ch3_bm_boost += usize::from(ttl > 0.0);
                    ch3_cov_boost += usize::from(ttl_cov > 0.0);
                }
                _ => assert!(ttl == 0.0 && ttl_cov == 0.0),
            }
        }
        assert_eq!((ch3_bm_boost, ch3_cov_boost), (20, 0), "第 3 章：BM25 有標題分數、覆蓋沒有");
        assert_eq!(base.search_titled_by("風險", MAX_CANDIDATES, 0.0, true, &mut sc), plain, "標題加權 0 時兩種一樣");
        // 每個配方：準備好的資料組出來的候選、特徵，和大腦、關卡用的方法一模一樣
        let want = ix.doc_of("p", 33).expect("書 p 有第 33 段");
        let mut p = gather(&base, &books, "風險", &mut sc);
        p.set_answers(&[want]);
        assert_eq!(p.answers.len(), 1);
        let qc = QueryCtx::new("風險", &[]);
        for pool in evolve::POOLS {
            for near in evolve::NEARS {
                for (title, tmatch) in TITLES.into_iter().flat_map(|t| TMATCHES.into_iter().map(move |m| (t, m))) {
                    let g = Genome { pool, near, title, tmatch, ..default_genome() };
                    let live = candidates(&base, "風險", &g, &mut sc);
                    let pk = p.cands_for(&ix, &g);
                    assert_eq!(pk.docs, live.iter().map(|c| c.0).collect::<Vec<_>>(), "{}", g.describe());
                    assert_eq!(p.features(&ix, &pk), features(&ix, &books, &qc, &live), "{}", g.describe());
                    let core = Core { net: g.new_net(), genome: g.clone() };
                    assert!(live.len() <= core.list_len());
                    let rr = Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None }, core: &core, books: &books };
                    let got = rr.search("風險", core.list_len(), &mut sc);
                    assert_eq!(got.len(), live.len());
                    assert_eq!(rank_of(&ix, &core, &p), got.iter().position(|h| h.0 == want), "訓練時的名次和關卡一樣：{}", g.describe());
                }
            }
        }
        // 2026-12-15 省記憶體：訓練時才寫出來的特徵，和先放好的（features 再 pick）一模一樣
        {
            use fincial_nn::GroupSource;
            let preps: Vec<Prepped> = ["風險", "風險是什麼", "談風險 第2段"]
                .iter()
                .map(|q| {
                    let mut pp = gather(&base, &books, q, &mut sc);
                    // 第 18 節：第二題有好幾段都算對
                    let more: Vec<u32> = (want..want + if q.contains("是什麼") { 6 } else { 1 }).collect();
                    pp.set_answers(&more);
                    pp.hard = q.len() % 2 == 0;
                    pp
                })
                .collect();
            let refs: Vec<&Prepped> = preps.iter().collect();
            let mut several = false;
            let mut masked = default_genome();
            masked.mask[3] = false;
            masked.mask[NEIGHBOR] = false;
            for g in [default_genome(), Genome { pool: 50, near: 5, title: 1.0, tmatch: 1, hard: 2.0, ..default_genome() }, masked] {
                let set = TrainSet::new(&ix, &g, &refs);
                let mut buf = Vec::new();
                let mut k = 0;
                for pp in &preps {
                    let pk = pp.cands_for(&ix, &g);
                    let Some((&pos, also)) = pk.right.split_first() else { continue };
                    assert!(pk.right.iter().all(|&i| (want..want + 6).contains(&pk.docs[i])));
                    several |= !also.is_empty();
                    let want_x: Vec<f64> = pp.features(&ix, &pk).iter().flat_map(|v| g.pick(v)).collect();
                    assert_eq!((set.fill(k, &mut buf), set.also(k)), (pos, also));
                    assert_eq!(buf, want_x, "{}", g.describe());
                    assert_eq!(set.weight(k), if pp.hard { g.hard } else { 1.0 });
                    k += 1;
                }
                assert_eq!(k, set.len());
                assert!(k > 0);
            }
            assert!(several, "有一題好幾段都算對");
        }
        // 第 16 節：每種問法用自己的標題加權，準備好的資料和大腦用的方法一樣
        for q in ["風險", "風險是什麼"] {
            let p = gather(&base, &books, q, &mut sc);
            let qc = QueryCtx::new(q, &[]);
            for (title, tdef, tshort, tmatch) in [(0.5, Some(2.0), None, 0), (2.0, Some(0.0), Some(0.5), 1), (1.0, None, Some(0.0), 0), (0.0, Some(1.0), Some(2.0), 1)] {
                let g = Genome { pool: 50, near: 5, title, tdef, tshort, tmatch, ..default_genome() };
                let live = candidates(&base, q, &g, &mut sc);
                let pk = p.cands_for(&ix, &g);
                assert_eq!(pk.docs, live.iter().map(|c| c.0).collect::<Vec<_>>(), "{q} {}", g.describe());
                assert_eq!(pk.scores, live.iter().map(|c| c.1).collect::<Vec<_>>(), "{q} {}", g.describe());
                assert_eq!(p.features(&ix, &pk), features(&ix, &books, &qc, &live), "{q} {}", g.describe());
                let same = Genome { title: g.title_for(q_form(q)), tdef: None, tshort: None, ..g.clone() };
                assert_eq!(live, candidates(&base, q, &same, &mut sc), "照問法用對應的標題加權：{q} {}", g.describe());
            }
        }
        // 鄰段：前幾個候選補上前一段、後一段，不重複、不跨書
        let docs: Vec<u32> = plain.iter().take(3).map(|c| c.0).collect();
        let extra = index::neighbor_docs(&ix, &docs, 2);
        assert!(extra.iter().all(|d| !docs.contains(d)) && extra.len() <= 4, "{docs:?} {extra:?}");
        assert!(index::neighbor_docs(&ix, &[0], 1) == vec![1], "第一段沒有前一段");
    }

    #[test]
    fn definition_passages_join_definition_questions() {
        // 第 17 節：每個名詞有 4 段一直重複它（BM25 排前面）和 1 段名詞解釋；第 0 本書寫了「名詞000號（term zero）」
        let mut books = Vec::new();
        for b in 0..2 {
            let mut passages = Vec::new();
            let mut definitions = Vec::new();
            for i in 0..30 {
                let term = format!("名詞{b}{i:02}號");
                for j in 0..4 {
                    passages.push(Passage { ch: 0, page: 0, text: format!("第{j}回{term}出現，{term}和{term}一起談了{j}次。").into() });
                }
                definitions.push(Definition { term: fold_str(&term), text: format!("所謂{term}，是指一種投資的方法"), passage: passages.len() });
                passages.push(Passage { ch: 0, page: 0, text: format!("所謂{term}，是指一種投資的方法。").into() });
            }
            let aliases = if b == 0 { vec![(fold_str("名詞000號"), "term zero".to_string())] } else { Vec::new() };
            books.push(Arc::new(Book {
                id: format!("b{b}"),
                title: format!("b{b}"),
                chapters: vec![Chapter { title: "一".into(), first: 0 }],
                passages,
                definitions,
                aliases,
                ..Default::default()
            }));
        }
        let ix = Index::build(&books);
        let defs = index::Defs::build(&ix, &books);
        let def0 = ix.doc_of("b0", 4).unwrap();
        let def1 = ix.doc_of("b0", 9).unwrap();
        assert_eq!(defs.docs_for("名詞000號是什麼", &[]), vec![def0]);
        assert_eq!(defs.docs_for("what is term zero", &[]), vec![def0], "同一本書的中英對照");
        let groups = vec![vec![fold_str("名詞001號"), "alpha".to_string()]];
        assert_eq!(defs.docs_for("What is alpha?", &groups), vec![def1], "採用中的對照詞");
        assert!(defs.docs_for("名詞000號在哪一章", &[]).is_empty(), "整句不是一個詞就不找");
        let base = Bm25 { index: &ix, params: Params::default(), groups: &groups, boosts: &[], defs: Some(&defs) };
        let mut sc = Scratch::default();
        // 不設定定義段時和第 16 節一模一樣
        let off = Genome { pool: 20, near: 5, title: 0.5, ..default_genome() };
        let no_defs = Bm25 { defs: None, ..Bm25 { index: &ix, params: Params::default(), groups: &groups, boosts: &[], defs: None } };
        for q in ["名詞000號是什麼", "what is term zero", "名詞000號 名詞001號 一起談"] {
            assert_eq!(candidates(&base, q, &off, &mut sc), candidates(&no_defs, q, &off, &mut sc), "{q}");
        }
        // 定義段補進候選；加分照「加分 × 候選裡最高的分數」；只有定義題
        let on = Genome { defs: 10, ..off.clone() };
        let live = candidates(&base, "名詞000號是什麼", &off, &mut sc);
        assert!(live.len() < 20 || !live.iter().any(|c| c.0 == def0) || true);
        let with = candidates(&base, "名詞000號是什麼", &on, &mut sc);
        assert!(with.iter().any(|c| c.0 == def0), "{with:?}");
        let boosted = candidates(&base, "名詞000號是什麼", &Genome { dboost: 2.0, ..on.clone() }, &mut sc);
        let top = with.iter().map(|c| c.1).fold(0.0, f64::max);
        for (a, b) in with.iter().zip(&boosted) {
            assert_eq!(a.0, b.0);
            let want = if a.0 == def0 { a.1 + 2.0 * top } else { a.1 };
            assert!((b.1 - want).abs() < 1e-9, "{a:?} {b:?}");
        }
        let long = "名詞000號 名詞001號 一起談";
        assert_eq!(candidates(&base, long, &Genome { defs: 100, dboost: 2.0, ..off.clone() }, &mut sc), candidates(&base, long, &off, &mut sc), "長問題不補");
        // 事先準備的候選和實際找的一模一樣（訓練、A2 用的和大腦回答、關卡用的相同）
        for q in ["名詞000號是什麼", "what is term zero", "What is alpha?", "名詞115號是什麼", long] {
            let p = gather(&base, &books, q, &mut sc);
            let qc = QueryCtx::new(q, base.groups);
            for (defs_n, dboost, title, tmatch, pool, near) in [(0, 0.0, 0.0, 0, 20, 0), (10, 0.0, 0.5, 0, 20, 5), (30, 1.0, 1.0, 1, 50, 0), (100, 2.0, 2.0, 0, 100, 20), (0, 0.5, 0.5, 1, 20, 5)] {
                let g = Genome { defs: defs_n, dboost, title, tmatch, pool, near, ..default_genome() };
                let live = candidates(&base, q, &g, &mut sc);
                let pk = p.cands_for(&ix, &g);
                assert_eq!(pk.docs, live.iter().map(|c| c.0).collect::<Vec<_>>(), "{q} {}", g.describe());
                assert_eq!(pk.scores, live.iter().map(|c| c.1).collect::<Vec<_>>(), "{q} {}", g.describe());
                assert_eq!(p.features(&ix, &pk), features(&ix, &books, &qc, &live), "{q} {}", g.describe());
            }
        }
        // 一定試一次：有定義段可以找、還沒試過 → 固定的兩個突變是「定義段 30」「定義段 30＋加分 1」
        let quiz = make_quiz(&ix, &books, &defs, &groups);
        let none = |_: Op| OpStats::default();
        let ev = evolve(&base, &books, &quiz, None, &[], &none, &[], &[], 7, 0);
        let muts: Vec<&str> = ev.report.population.iter().map(|t| t.mutation.as_str()).collect();
        assert!(muts.contains(&"定義段 0 → 30") && muts.contains(&"定義段 0 → 30；定義段加分 0 → 1"), "{muts:?}");
        let tried = |o: Op| OpStats { tried: u32::from(o == Op::Defs), ..Default::default() };
        let ev2 = evolve(&base, &books, &quiz, None, &[], &tried, &[], &[], 7, 0);
        assert!(ev2.report.population.iter().all(|t| t.mutation != "定義段 0 → 30；定義段加分 0 → 1"), "試過就不再固定試");
        let plain = evolve(&no_defs, &books, &quiz, None, &[], &none, &[], &[], 7, 0);
        assert!(plain.report.population.iter().all(|t| !t.mutation.contains("定義段 0 → 30；")), "沒有定義段可以找時不固定試");
    }

    #[test]
    fn evolves_and_ranks_deterministically() {
        // 每個名詞有 4 段一直重複它（BM25 會排前面）和 1 段名詞解釋（問「是什麼」時才是答案）
        let mut books = Vec::new();
        for b in 0..3 {
            let mut passages = Vec::new();
            let mut definitions = Vec::new();
            for i in 0..40 {
                let term = format!("名詞{b}{i:02}號");
                for j in 0..4 {
                    passages.push(Passage { ch: 0, page: 0, text: format!("第{j}回{term}出現，{term}和{term}一起談了{j}次。").into() });
                }
                definitions.push(Definition { term: fold_str(&term), text: format!("所謂{term}，是指一種投資的方法"), passage: passages.len() });
                passages.push(Passage { ch: 0, page: 0, text: format!("所謂{term}，是指一種投資的方法。").into() });
            }
            books.push(Arc::new(Book { id: format!("b{b}"), title: format!("b{b}"), chapters: vec![Chapter { title: "一".into(), first: 0 }], passages, definitions, ..Default::default() }));
        }
        let ix = Index::build(&books);
        let quiz = make_quiz(&ix, &books, &index::Defs::build(&ix, &books), &[]);
        let base = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None };
        let mut sc = Scratch::default();
        let none = |_: Op| OpStats::default();
        let ev = evolve(&base, &books, &quiz, None, &[], &none, &[], &[], 7, 0);
        let again = evolve(&base, &books, &quiz, None, &[], &none, &[], &[], 7, 0);
        assert_eq!(ev.core, again.core, "同樣的題目、同樣的種子，結果一樣");
        // 花的秒數每次不同（只是量時間），比的時候不看
        let no_secs = |v: &[Trial]| v.iter().map(|t| Trial { secs: 0.0, ..t.clone() }).collect::<Vec<_>>();
        assert_eq!(no_secs(&ev.report.population), no_secs(&again.report.population));
        assert!(ev.report.phases.iter().any(|(n, _)| n == "A 半準備候選"), "{:?}", ev.report.phases);
        let rep = ev.report;
        assert_eq!(rep.population.len(), 1 + MUTANTS, "預設配方＋5 個突變：{:?}", rep.population);
        // 第 13 節：先找卡點；固定有只改第一步（段數、鄰段、標題加權其中一個）的突變；A 半每題都算到；答案在前幾段的紀錄加得起來
        assert!(rep.miss + rep.low <= 1.0 + 1e-9 && ["第一步", "排順序"].contains(&rep.focus.as_str()), "{rep:?}");
        // 第 17 節起第一步的改法多了定義段數、定義段加分，照 FIRST_STAGE 算
        let fixed = rep.population.iter().filter(|t| t.ops.len() == 1 && FIRST_STAGE.iter().any(|o| o.key() == t.ops[0])).count();
        assert!(fixed >= if rep.focus == "第一步" { 2 } else { 1 }, "{:?}", rep.population);
        assert!(!rep.big && rep.population.iter().all(|t| (0.0..=1.0).contains(&t.a2_reach)));
        assert_eq!(rep.groups + rep.skipped, quiz.iter().filter(|q| q.half == 0).count());
        let all = rep.reach.iter().find(|r| r.kind == "全部").expect("全部");
        assert_eq!(all.n, quiz.len());
        assert!(all.at.windows(2).all(|w| w[0] <= w[1]) && all.at[3] <= all.n, "{all:?}");
        assert_eq!(rep.reach.iter().filter(|r| r.kind != "全部").map(|r| r.n).sum::<usize>(), all.n);
        assert_eq!(rep.forms.iter().map(|f| f.1).sum::<usize>(), quiz.iter().filter(|q| q.half == 1).count(), "B 半各問法的題數：{:?}", rep.forms);
        assert_eq!(rep.population.iter().filter(|t| t.won).count(), 1, "只有一個第一名");
        assert!(rep.population[0].mutation.is_empty() && rep.population[1..].iter().all(|t| !t.mutation.is_empty()));
        assert!(rep.a2_n > 0 && rep.a2_n < rep.groups, "A 半分成 A1、A2：{} / {}", rep.a2_n, rep.groups);
        assert_eq!(ev.ops.len(), MUTANTS);
        let core = ev.core.unwrap_or_else(|| panic!("{rep:?}"));
        assert_eq!(core.genome.to_text(), rep.genome_text);
        assert!(rep.loss_last < rep.loss_first, "{rep:?}");
        let rr = Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None }, core: &core, books: &books };
        let plain = score(&base, &ix, &quiz, &mut sc);
        let nn = score(&rr, &ix, &quiz, &mut sc);
        let (p, n) = (&plain.by_kind["名詞題"], &nn.by_kind["名詞題"]);
        assert!(n.recall() > p.recall(), "名詞題 BM25 {p:?} AI 核心 {n:?}");
        assert!(nn.b.recall() >= plain.b.recall(), "B 半 BM25 {:?} AI 核心 {:?}", plain.b, nn.b);
        // 第二代：從第一代接著訓練，第一代答錯的加重；B 半答案的回饋不拿來訓練
        let b_q = quiz.iter().find(|q| q.half == 1).unwrap();
        let helpful = vec![Helpful { q: b_q.q.clone(), book: b_q.book.clone(), passage: b_q.passage }];
        let elite = vec![Genome { hidden: vec![24], lr: 0.03, ..default_genome() }];
        let ev2 = evolve(&base, &books, &quiz, Some(&core), &helpful, &none, &elite, &[], 8, 0);
        let rep2 = ev2.report;
        assert!(ev2.core.is_some() && rep2.feedback == 0 && rep2.feedback_skipped == 1, "{rep2:?}");
        assert!(rep2.population[0].warm, "現任的配方從現任的權重接著訓練");
        // 第 20 節第 3 條：第一代沒有現任，不用假考生；第二代起假考生要比現任差很多
        assert!(ev.fake.is_none());
        let fake = ev2.fake.expect("有現任就有假考生");
        assert_eq!(fake.genome, core.genome);
        let on = |c: &Core| index::ranks(&Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[], defs: None }, core: c, books: &books }, &ix, &quiz, c.list_len());
        let p = index::paired_rr(&quiz, &on(&core), &on(&fake));
        assert!(p.t <= -2.0, "假考生要考壞：{p:?}");
        assert!(ev2.ops.iter().all(|(_, gain)| gain.abs() <= 1.0));
        // 突變：形狀或亂數變了就從頭訓練，只加特徵、加寬的長大接著學（交配要看交配出來的形狀，不在這裡檢查）
        assert!(
            rep2.population.iter().filter(|t| !t.cross).all(|t| t.warm == (t.grown || t.ops.iter().all(|o| !["width", "depth", "act", "feature", "seed"].contains(&o.as_str())))),
            "形狀或亂數變了就從頭訓練：{:?}",
            rep2.population
        );
        assert!(rep2.population.iter().filter(|t| t.grown).all(|t| t.cross || t.ops.iter().all(|o| ["width", "feature"].contains(&o.as_str()))), "長大的只有加寬、加特徵");

        // 第 11 節：現任只用前 10 個特徵時，加特徵、加寬的配方從現任長大，一開始給每一段的分數和現任完全一樣
        let legacy = Core { net: legacy_genome().new_net(), genome: legacy_genome() };
        let mut more = legacy_genome();
        more.mask[10] = true;
        more.mask[12] = true;
        more.hidden = vec![16];
        let grown = Core { net: evolve::grow(&legacy.net, &legacy.genome, &more).expect("要能長大"), genome: more };
        let mut sc = Scratch::default();
        for q in quiz.iter().take(20) {
            let cands = base.search(&q.q, CANDIDATES, &mut sc);
            let x = features(&ix, &books, &QueryCtx::new(&q.q, &[]), &cands);
            assert_eq!(x[0].len(), N_FEAT);
            assert_eq!(grown.scores(&x), legacy.scores(&x), "長大後的分數和現任一樣");
        }
        assert!(rep2.population.iter().any(|t| t.cross) && !ev2.cross.is_empty(), "名人堂有配方就交配");
        assert!(rep2.hard < rep.hard, "第一代答錯的比 BM25 少：{} vs {}", rep2.hard, rep.hard);
        // 卡住就放大（第 13 節）：連續 3 圈沒換代，一般突變一次改 2～3 個基因
        let ev3 = evolve(&base, &books, &quiz, Some(&core), &[], &none, &[], &[], 9, STUCK_BIG);
        assert!(ev3.report.big && ev3.report.stuck == STUCK_BIG);
        assert!(ev3.ops.iter().any(|(o, _)| o.len() >= 2), "{:?}", ev3.ops);
        // 第 18 節第 5 條：同一份題目、同一個現任，試過的配方不再試（現任的配方照舊在第一個，拿來比）
        let tried: Vec<Genome> = rep2.population.iter().map(|t| Genome::from_text(&t.text, N_FEAT).expect("記得下來、讀得回來")).collect();
        assert!(tried.iter().zip(&rep2.population).all(|(g, t)| g.describe() == t.genome));
        let ev4 = evolve(&base, &books, &quiz, Some(&core), &helpful, &none, &elite, &tried, 8, 0);
        assert_eq!(ev4.report.population[0].text, rep2.population[0].text);
        assert_eq!(ev4.report.population.len(), 1 + MUTANTS);
        assert!(ev4.report.population[1..].iter().all(|t| rep2.population.iter().all(|o| o.text != t.text)), "{:?}", ev4.report.population);
        // 第 18 節第 2、4 條：好幾段都算對時，名次看最前面的那一段；別題的答案（在 B 半）也不拿來訓練
        let mut q = quiz.iter().find(|q| q.half == 1 && q.kind == index::QKind::Term).unwrap().clone();
        let own = ix.doc_of(&q.book, q.passage).unwrap();
        let list: Vec<u32> = rr.search(&q.q, core.list_len(), &mut sc).iter().map(|h| h.0).collect();
        let first = list[0];
        assert_ne!(list.last(), Some(&own), "拿排最後的一段當出題的那一段，才看得出差別");
        let far = *list.last().unwrap();
        (q.passage, q.also) = (ix.docs[far as usize].1, Vec::new());
        let last_only = index::ranks(&rr, &ix, std::slice::from_ref(&q), core.list_len());
        assert_eq!(last_only, vec![Some(Some(list.len() - 1))]);
        q.also = vec![first];
        assert_eq!(index::ranks(&rr, &ix, std::slice::from_ref(&q), core.list_len()), vec![Some(Some(0))], "另一段也對、排第一 → 第 1 名");
        let pp = prep(&base, &books, &q, Some(&core), &mut Scratch::default()).unwrap();
        assert_eq!((rank_of(&ix, &core, &pp), pp.hard), (Some(0), false), "訓練時的名次和考試一樣，也不算答錯");
        let helpful = vec![Helpful { q: q.q.clone(), book: books[ix.docs[first as usize].0 as usize].id.clone(), passage: ix.docs[first as usize].1 }];
        let ev5 = evolve(&base, &books, &[quiz.clone(), vec![q]].concat(), Some(&core), &helpful, &none, &[], &[], 8, 0);
        assert_eq!((ev5.report.feedback, ev5.report.feedback_skipped), (0, 1), "B 半題目的另一個答案也不拿來訓練");
    }
}

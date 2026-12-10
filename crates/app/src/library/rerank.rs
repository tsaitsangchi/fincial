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

use std::collections::HashSet;
use std::sync::Arc;

use fincial_nn::evolve::{self, Candidate, Genome, Op, OpStats, POOLS};
use fincial_nn::{Act, Group, Mlp, Rng, TrainConfig};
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
/// 「只改候選段落數」的突變用的亂數（第 12 節；和配方的亂數分開，不影響其他突變）
const POOL_SEED: u64 = 0x5EED_0012;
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

/// 每個候選段落的 16 個特徵（順序和說明照事先登記的第 7 節、第 10 節）
pub fn features(ix: &Index, books: &[Arc<Book>], qc: &QueryCtx, cands: &[(u32, f64)]) -> Vec<Vec<f64>> {
    let max = cands.iter().map(|c| c.1).fold(0.0, f64::max);
    // 第 10 節的特徵要用的：問題詞的 IDF、最罕見的詞、候選段落的編號
    let idf: Vec<f64> = qc.base.iter().map(|t| ix.idf(t)).collect();
    let idf_sum: f64 = idf.iter().sum();
    let rarest = qc.base.iter().zip(&idf).max_by(|a, b| a.1.total_cmp(b.1)).map(|(t, _)| t.as_str());
    let docs: Vec<u32> = cands.iter().map(|c| c.0).collect();
    let near = neighbors(ix, &docs);
    let no_terms = HashSet::new();
    cands
        .iter()
        .enumerate()
        .map(|(rank, &(d, score))| {
            let (bi, pi) = ix.docs[d as usize];
            let b = &books[bi as usize];
            let pi = pi as usize;
            let p = &b.passages[pi];
            let toks: HashSet<String> = tokens(&p.text).into_iter().collect();
            let share = |ts: &[String]| if ts.is_empty() { 0.0 } else { ts.iter().filter(|t| toks.contains(*t)).count() as f64 / ts.len() as f64 };
            let defs: Vec<&str> = b.definitions.iter().filter(|x| x.passage == pi).map(|x| x.term.as_str()).collect();
            let def_in_q = defs.iter().any(|t| index::contains_term(&qc.folded, &fold_str(t)));
            let prefix: String = p.text.chars().take(40).collect();
            let first_hit = qc.first.as_ref().is_some_and(|f| tokens(&prefix).contains(f));
            let ch = p.ch as usize;
            let start = b.chapters.get(ch).map_or(0, |c| c.first.min(pi));
            let end = b.chapters.get(ch + 1).map_or(b.passages.len(), |c| c.first).max(pi + 1);
            let flag = |x: bool| if x { 1.0 } else { 0.0 };
            let idf_share = if idf_sum > 0.0 { qc.base.iter().zip(&idf).filter(|(t, _)| toks.contains(*t)).map(|(_, w)| w).sum::<f64>() / idf_sum } else { 0.0 };
            let phrase = qc.folded.chars().count() >= 2 && index::contains_term(&fold_str(&p.text), &qc.folded);
            let title: HashSet<String> = b.chapters.get(ch).map(|c| tokens(&c.title).into_iter().collect()).unwrap_or_default();
            let title_share = if qc.base.is_empty() { 0.0 } else { qc.base.iter().filter(|t| title.contains(*t)).count() as f64 / qc.base.len() as f64 };
            let bt = ix.book_terms.get(bi as usize).unwrap_or(&no_terms);
            let topic = if qc.base.is_empty() { 0.0 } else { qc.base.iter().filter(|t| bt.contains(*t)).count() as f64 / qc.base.len() as f64 };
            vec![
                if max > 0.0 { score / max } else { 0.0 },
                1.0 / (1.0 + rank as f64),
                share(&qc.base),
                share(&qc.alias),
                flag(!defs.is_empty()),
                flag(def_in_q),
                flag(qc.define),
                (1.0 + ix.lens[d as usize] as f64).ln() / 1001f64.ln(),
                flag(first_hit),
                (pi - start) as f64 / (end - start) as f64,
                idf_share,
                flag(rarest.is_some_and(|t| toks.contains(t))),
                flag(phrase),
                title_share,
                topic,
                near[rank],
            ]
        })
        .collect()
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

/// BM25 找前面幾段（段數照採用的配方，第 12 節），AI 核心重新排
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
        let cands = self.base.search(q, self.core.pool(), scratch);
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
    /// 答案在 BM25 前 3、20、50、100 段裡的題數（第 12 節，只記錄）
    #[serde(default)]
    pub reach: Vec<Reach>,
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
                            let want = *base.index.by_key.get(&(q.book.clone(), q.passage))?;
                            Some((q.kind.name(), base.search(&q.q, MAX_CANDIDATES, &mut sc).iter().position(|c| c.0 == want)))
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
    pub loss_last: f64,
    /// 這一輪的第一名（挑戰者）
    pub won: bool,
}

/// 一題準備好的資料（第 12 節）：BM25 前 100 段的特徵和編號、答案是第幾個、現任（沒有就用 BM25）有沒有答錯、是不是 A2
struct Prepped {
    /// 每個候選的 16 個特徵（第 16 個照 100 段算；答案不在前 100 段的是空的）
    x: Vec<Vec<f64>>,
    docs: Vec<u32>,
    /// 答案是第幾個候選（不在前 100 段是 None）
    pos: Option<usize>,
    hard: bool,
    a2: bool,
}

/// 只看前 `k` 段時的特徵：前 k 個候選，第 16 個特徵照 k 段重算（其他 15 個和段數無關）
fn view(ix: &Index, p: &Prepped, k: usize) -> Vec<Vec<f64>> {
    let k = k.min(p.x.len());
    let near = neighbors(ix, &p.docs[..k]);
    p.x[..k]
        .iter()
        .zip(near)
        .map(|(v, n)| {
            let mut v = v.clone();
            v[NEIGHBOR] = n;
            v
        })
        .collect()
}

/// 答案在這個 AI 核心看的段落裡的話，它排第幾（0 起）；不在裡面是 None
fn rank_of(ix: &Index, core: &Core, p: &Prepped) -> Option<usize> {
    let pos = p.pos.filter(|x| *x < core.pool())?;
    order(&core.scores(&view(ix, p, core.pool()))).iter().position(|i| *i == pos)
}

/// 第 12 節：6 個配方裡固定 1 個「只改候選段落數」的突變（從現任的值隨機挑另一個值）。
/// 已經有一樣的配方就不用換；沒有就換掉最後一個一般的突變，總數不變
fn with_pool_mutant(mut pop: Vec<Candidate>, start: &Genome, seed: u64) -> Vec<Candidate> {
    let others: Vec<usize> = POOLS.iter().copied().filter(|v| *v != start.pool).collect();
    if others.is_empty() {
        return pop;
    }
    let mut rng = Rng::new(seed ^ POOL_SEED);
    let g = Genome { pool: others[(rng.next_u64() % others.len() as u64) as usize], ..start.clone() };
    if pop.iter().any(|c| c.genome == g) {
        return pop;
    }
    let c = Candidate { genome: g, ops: vec![Op::Pool], cross: false };
    match (1..pop.len()).rev().find(|i| !pop[*i].cross) {
        Some(i) => pop[i] = c,
        None => pop.push(c),
    }
    pop
}

enum Prep {
    /// 答案不在題庫的段落裡（不算）
    Missing,
    Ok(Prepped),
}

/// 一題 A 半題目的資料（第 12 節：找 BM25 前 100 段；答案不在裡面的也留著，A2 的算 0 分）
fn prep(base: &Bm25, books: &[Arc<Book>], q: &Question, champion: Option<&Core>, scratch: &mut Scratch) -> Prep {
    let Some(&want) = base.index.by_key.get(&(q.book.clone(), q.passage)) else { return Prep::Missing };
    let a2 = index::fnv(&q.q) % 5 == 0;
    let cands = base.search(&q.q, MAX_CANDIDATES, scratch);
    let Some(pos) = cands.iter().position(|c| c.0 == want) else {
        return Prep::Ok(Prepped { x: Vec::new(), docs: Vec::new(), pos: None, hard: true, a2 });
    };
    let qc = QueryCtx::new(&q.q, base.groups);
    let x = features(base.index, books, &qc, &cands);
    let mut p = Prepped { x, docs: cands.iter().map(|c| c.0).collect(), pos: Some(pos), hard: false, a2 };
    // 現任答錯：答案不在現任看的段落裡，或不在它排的前 3 名（沒有現任就看 BM25 的前 3 名）
    p.hard = match champion {
        Some(c) => rank_of(base.index, c, &p).is_none_or(|r| r >= 3),
        None => pos >= 3,
    };
    Prep::Ok(p)
}

/// 這一輪自我進化的結果
pub struct Evolved {
    /// 挑戰者（A 半能訓練的題目不夠就是 None）
    pub core: Option<Core>,
    pub report: CoreReport,
    /// 每個突變改了哪些基因、在 A2 有沒有贏過現任的配方（拿來更新突變的經驗）
    pub ops: Vec<(Vec<Op>, bool)>,
    /// 每個交配在 A2 有沒有贏過現任的配方
    pub cross: Vec<bool>,
}

/// 這一輪的自我進化（第 9 節；`base` 是這一輪採用的 BM25 設定、對照詞、回饋）：
/// - 準備 A 半每一題的訓練資料（幾個執行緒一起算）；A2（問題文字的雜湊除以 5 餘 0）留著挑選，其他是 A1
/// - 現任的配方（沒有現任就是預設配方）＋ `MUTANTS` 個突變，都用 A1 訓練（形狀和現任一樣的從現任的權重接著訓練）
/// - 用 A2 的 recall@3 挑出最好的一個當挑戰者（一樣看平均倒數名次、權重少、現任的配方優先）
/// - 「有幫助」的回饋只放 A1；是 B 半答案的不用。A 半能訓練的題目不到 20 題就不訓練
#[allow(clippy::too_many_arguments)]
pub fn evolve(
    base: &Bm25,
    books: &[Arc<Book>],
    quiz: &[Question],
    champion: Option<&Core>,
    helpful: &[Helpful],
    stats: &dyn Fn(Op) -> OpStats,
    elite: &[Genome],
    seed: u64,
) -> Evolved {
    let mut rep = CoreReport { job: JOB.into(), name: JOB_NAME.into(), warm: champion.is_some(), ..Default::default() };
    rep.reach = reach(base, quiz);
    let a_half: Vec<&Question> = quiz.iter().filter(|q| q.half == 0).collect();
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8);
    let parts: Vec<Vec<Prep>> = std::thread::scope(|s| {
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
    for p in parts.into_iter().flatten() {
        if let Prep::Ok(x) = p {
            rep.skipped += usize::from(x.pos.is_none());
            data.push(x);
        }
    }
    rep.groups = data.iter().filter(|p| p.pos.is_some()).count();
    rep.hard = data.iter().filter(|p| p.pos.is_some() && p.hard).count();
    rep.a2_n = data.iter().filter(|p| p.a2).count();
    let b_answers: HashSet<(&str, u32)> = quiz.iter().filter(|q| q.half == 1).map(|q| (q.book.as_str(), q.passage)).collect();
    let mut sc = Scratch::default();
    for h in helpful {
        if b_answers.contains(&(h.book.as_str(), h.passage)) {
            rep.feedback_skipped += 1;
            continue;
        }
        let Some(&want) = base.index.by_key.get(&(h.book.clone(), h.passage)) else { continue };
        let cands = base.search(&h.q, MAX_CANDIDATES, &mut sc);
        let Some(pos) = cands.iter().position(|c| c.0 == want) else { continue };
        let qc = QueryCtx::new(&h.q, base.groups);
        let docs = cands.iter().map(|c| c.0).collect();
        data.push(Prepped { x: features(base.index, books, &qc, &cands), docs, pos: Some(pos), hard: false, a2: false });
        rep.feedback += 1;
    }
    if rep.groups < MIN_TRAIN {
        rep.note = format!("A 半能訓練的題目只有 {} 題（要 {MIN_TRAIN} 題），這一輪不訓練", rep.groups);
        return Evolved { core: None, report: rep, ops: Vec::new(), cross: Vec::new() };
    }
    let start = champion.map_or_else(default_genome, |c| c.genome.clone());
    let pop = with_pool_mutant(evolve::population(&start, MUTANTS, seed, stats, elite), &start, seed);
    let (a1, a2): (Vec<&Prepped>, Vec<&Prepped>) = data.iter().partition(|p| !p.a2);
    let ix = base.index;
    let trained: Vec<(Mlp, Trial, usize, f64)> = evolve::par_map(&pop, |cand| {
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
        // 這個配方看幾段（第 12 節）：只用答案在這幾段裡的題目訓練
        let k = g.pool.clamp(1, MAX_CANDIDATES);
        let groups: Vec<Group> = a1
            .iter()
            .filter_map(|p| {
                let pos = p.pos.filter(|x| *x < k)?;
                Some(Group { x: view(ix, p, k).iter().map(|v| g.pick(v)).collect(), pos, w: if p.hard { g.hard } else { 1.0 } })
            })
            .collect();
        let hist = fincial_nn::train_listwise(&mut net, &groups, TrainConfig { epochs: g.epochs, lr: g.lr, wd: g.wd });
        drop(groups);
        let core = Core { net, genome: g.clone() };
        let (mut hits, mut top1, mut rr) = (0usize, 0usize, 0.0);
        // A2 全部算：答案不在這個配方看的段落裡算 0 分（第 12 節）
        for p in &a2 {
            let rank = rank_of(ix, &core, p);
            hits += usize::from(rank.is_some_and(|r| r < 3));
            top1 += usize::from(rank == Some(0));
            rr += rank.map_or(0.0, |r| 1.0 / (r as f64 + 1.0));
        }
        let n = a2.len().max(1) as f64;
        let trial = Trial {
            genome: g.describe(),
            mutation: if cand.cross { format!("交配：{}", g.diff(&start)) } else { g.diff(&start) },
            ops: if cand.cross { vec!["cross".to_string()] } else { ops.iter().map(|o| o.key().to_string()).collect() },
            cross: cand.cross,
            a2_top1: top1 as f64 / n,
            warm: warm.is_some() || is_grown,
            grown: is_grown,
            weights: core.net.n_params(),
            a2: hits as f64 / n,
            a2_mrr: rr / n,
            loss_last: hist.last().copied().unwrap_or_default(),
            won: false,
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
    let champ_mrr = trained[0].1.a2_mrr;
    let ops: Vec<(Vec<Op>, bool)> =
        pop.iter().zip(&trained).skip(1).filter(|(c, _)| !c.cross).map(|(c, t)| (c.ops.clone(), t.1.a2_mrr > champ_mrr)).collect();
    let cross: Vec<bool> = pop.iter().zip(&trained).skip(1).filter(|(c, _)| c.cross).map(|(_, t)| t.1.a2_mrr > champ_mrr).collect();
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
    Evolved { core: Some(Core { net, genome }), report: rep, ops, cross }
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
    fn each_recipe_sees_its_own_number_of_passages() {
        // 一本書 60 段都提到同一個詞：BM25 的候選夠多
        let passages: Vec<Passage> = (0..60).map(|i| Passage { ch: 0, page: 0, text: format!("風險第{i}段，{}", "談風險。".repeat(i % 5 + 1)) }).collect();
        let books = vec![Arc::new(Book { id: "p".into(), title: "p".into(), chapters: vec![Chapter { title: "一".into(), first: 0 }], passages, ..Default::default() })];
        let ix = Index::build(&books);
        let base = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] };
        let mut sc = Scratch::default();
        let cands = base.search("風險", MAX_CANDIDATES, &mut sc);
        assert_eq!(cands.len(), 60);
        let qc = QueryCtx::new("風險", &[]);
        let p = Prepped { x: features(&ix, &books, &qc, &cands), docs: cands.iter().map(|c| c.0).collect(), pos: Some(0), hard: false, a2: false };
        for k in [1, 2, 20, 50, 60] {
            assert_eq!(view(&ix, &p, k), features(&ix, &books, &qc, &cands[..k]), "只看前 {k} 段：和直接算一樣");
        }
        // 大腦、搜尋照配方看幾段
        for pool in POOLS {
            let core = Core { net: default_genome().new_net(), genome: Genome { pool, ..default_genome() } };
            let rr = Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] }, core: &core, books: &books };
            assert_eq!(rr.search("風險", MAX_CANDIDATES, &mut sc).len(), pool.min(60));
            // 答案排在第 30 個候選：看 20 段的看不到（算 0 分），看 50、100 段的看得到
            let far = Prepped { pos: Some(30), ..Prepped { x: p.x.clone(), docs: p.docs.clone(), pos: None, hard: false, a2: false } };
            assert_eq!(rank_of(&ix, &core, &far).is_some(), pool > 30);
        }
        assert_eq!(*POOLS.last().unwrap(), MAX_CANDIDATES);
        // 每一圈固定 1 個只改段數的突變，總數不變
        let none = |_: Op| OpStats::default();
        for seed in 0..20 {
            for start in [default_genome(), Genome { pool: 100, ..default_genome() }] {
                let pop = with_pool_mutant(evolve::population(&start, MUTANTS, seed, &none, &[]), &start, seed);
                assert_eq!(pop.len(), 1 + MUTANTS);
                assert_eq!(pop[0].genome, start, "第一個還是現任的配方");
                assert!(pop.iter().any(|c| c.genome.pool != start.pool && Genome { pool: start.pool, ..c.genome.clone() } == start), "{pop:?}");
            }
        }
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
                    passages.push(Passage { ch: 0, page: 0, text: format!("第{j}回{term}出現，{term}和{term}一起談了{j}次。") });
                }
                definitions.push(Definition { term: fold_str(&term), text: format!("所謂{term}，是指一種投資的方法"), passage: passages.len() });
                passages.push(Passage { ch: 0, page: 0, text: format!("所謂{term}，是指一種投資的方法。") });
            }
            books.push(Arc::new(Book { id: format!("b{b}"), title: format!("b{b}"), chapters: vec![Chapter { title: "一".into(), first: 0 }], passages, definitions, ..Default::default() }));
        }
        let ix = Index::build(&books);
        let quiz = make_quiz(&ix, &books);
        let base = Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] };
        let mut sc = Scratch::default();
        let none = |_: Op| OpStats::default();
        let ev = evolve(&base, &books, &quiz, None, &[], &none, &[], 7);
        let again = evolve(&base, &books, &quiz, None, &[], &none, &[], 7);
        assert_eq!(ev.core, again.core, "同樣的題目、同樣的種子，結果一樣");
        assert_eq!(ev.report.population, again.report.population);
        let rep = ev.report;
        assert_eq!(rep.population.len(), 1 + MUTANTS, "預設配方＋5 個突變：{:?}", rep.population);
        // 第 12 節：固定有只改段數的突變；A 半每題都算到；答案在前幾段的紀錄加得起來
        assert!(rep.population.iter().any(|t| t.ops == ["pool"]), "{:?}", rep.population);
        assert_eq!(rep.groups + rep.skipped, quiz.iter().filter(|q| q.half == 0).count());
        let all = rep.reach.iter().find(|r| r.kind == "全部").expect("全部");
        assert_eq!(all.n, quiz.len());
        assert!(all.at.windows(2).all(|w| w[0] <= w[1]) && all.at[3] <= all.n, "{all:?}");
        assert_eq!(rep.reach.iter().filter(|r| r.kind != "全部").map(|r| r.n).sum::<usize>(), all.n);
        assert_eq!(rep.population.iter().filter(|t| t.won).count(), 1, "只有一個第一名");
        assert!(rep.population[0].mutation.is_empty() && rep.population[1..].iter().all(|t| !t.mutation.is_empty()));
        assert!(rep.a2_n > 0 && rep.a2_n < rep.groups, "A 半分成 A1、A2：{} / {}", rep.a2_n, rep.groups);
        assert_eq!(ev.ops.len(), MUTANTS);
        let core = ev.core.unwrap_or_else(|| panic!("{rep:?}"));
        assert_eq!(core.genome.to_text(), rep.genome_text);
        assert!(rep.loss_last < rep.loss_first, "{rep:?}");
        let rr = Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] }, core: &core, books: &books };
        let plain = score(&base, &ix, &quiz, &mut sc);
        let nn = score(&rr, &ix, &quiz, &mut sc);
        let (p, n) = (&plain.by_kind["名詞題"], &nn.by_kind["名詞題"]);
        assert!(n.recall() > p.recall(), "名詞題 BM25 {p:?} AI 核心 {n:?}");
        assert!(nn.b.recall() >= plain.b.recall(), "B 半 BM25 {:?} AI 核心 {:?}", plain.b, nn.b);
        // 第二代：從第一代接著訓練，第一代答錯的加重；B 半答案的回饋不拿來訓練
        let b_q = quiz.iter().find(|q| q.half == 1).unwrap();
        let helpful = vec![Helpful { q: b_q.q.clone(), book: b_q.book.clone(), passage: b_q.passage }];
        let elite = vec![Genome { hidden: vec![24], lr: 0.03, ..default_genome() }];
        let ev2 = evolve(&base, &books, &quiz, Some(&core), &helpful, &none, &elite, 8);
        let rep2 = ev2.report;
        assert!(ev2.core.is_some() && rep2.feedback == 0 && rep2.feedback_skipped == 1, "{rep2:?}");
        assert!(rep2.population[0].warm, "現任的配方從現任的權重接著訓練");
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
    }
}

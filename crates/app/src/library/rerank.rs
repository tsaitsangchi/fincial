//! AI 核心的第一個工作：找段落的重新排序（docs/preregistration/reading_loop.md 第 7、8 節）。
//!
//! AI 核心是 `fincial-nn`：純 Rust、只用標準函式庫的小神經網路。這裡把 BM25 找到的前 20 段，用 10 個特徵、
//! 10 → 12（tanh）→ 1 的小網路重新排。只用 A 半的題目訓練；B 半要比只用 BM25 高 1 個百分點以上
//! （而且 B 半至少 30 題）才採用，每一輪重新訓練、重新過關卡。
//!
//! 遞迴自我改進（第 8 節）：每一輪的「挑戰者」從「現任」的權重接著訓練，現任答錯的題目加重，使用者按「有幫助」的
//! 回答也拿來訓練；挑戰者要贏 BM25、也要比現任多答對才換上去，一代接一代。

use std::collections::HashSet;
use std::sync::Arc;

use fincial_nn::{Act, Group, Mlp, TrainConfig};
use serde::{Deserialize, Serialize};

use super::Book;
use super::index::{self, Bm25, Index, Question, Retriever, Scratch};
use super::text::{fold_str, tokens};

/// AI 核心這個工作的代號
pub const JOB: &str = "rerank";
pub const JOB_NAME: &str = "找段落重新排序";
pub const N_FEAT: usize = 10;
pub const HIDDEN: usize = 12;
/// 重新排 BM25 的前幾段
pub const CANDIDATES: usize = 20;
pub const EPOCHS: usize = 300;
pub const LR: f64 = 0.01;
pub const WD: f64 = 1e-4;
pub const SEED: u64 = 20_261_209;
/// A 半能訓練的題目少於這個數就不訓練
pub const MIN_TRAIN: usize = 20;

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

/// 每個候選段落的 10 個特徵（順序和說明照事先登記的第 7 節）
pub fn features(ix: &Index, books: &[Arc<Book>], qc: &QueryCtx, cands: &[(u32, f64)]) -> Vec<Vec<f64>> {
    let max = cands.iter().map(|c| c.1).fold(0.0, f64::max);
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
            ]
        })
        .collect()
}

/// BM25 找前 20 段，AI 核心重新排
pub struct Reranker<'a> {
    pub base: Bm25<'a>,
    pub net: &'a Mlp,
    pub books: &'a [Arc<Book>],
}

impl Retriever for Reranker<'_> {
    fn name(&self) -> String {
        format!("{}＋AI 核心重新排序", self.base.name())
    }

    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        let cands = self.base.search(q, CANDIDATES, scratch);
        if cands.len() < 2 {
            return cands.into_iter().take(k).collect();
        }
        let qc = QueryCtx::new(q, self.base.groups);
        let s = fincial_nn::scores(self.net, &features(self.base.index, self.books, &qc, &cands));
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
    /// A 半能訓練的題目（答案在 BM25 前 20 段）
    pub groups: usize,
    /// 其中現任（或 BM25）答錯、權重 2 的題目
    #[serde(default)]
    pub hard: usize,
    /// 拿來訓練的「有幫助」回饋
    #[serde(default)]
    pub feedback: usize,
    /// 因為是 B 半題目的答案、沒拿來訓練的回饋
    #[serde(default)]
    pub feedback_skipped: usize,
    /// A 半答案不在前 20 段的題目（不用）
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
}

/// 訓練這一輪的挑戰者（`base` 是這一輪採用的 BM25 設定、對照詞、回饋）：
/// - 有現任就從現任的權重接著訓練，沒有就從頭（固定種子）
/// - A 半的題目，現任（沒有就用 BM25）答錯的權重 2；加上「有幫助」的回饋（是 B 半答案的不用）
/// - A 半能訓練的題目不到 20 題就不訓練
pub fn train(base: &Bm25, books: &[Arc<Book>], quiz: &[Question], champion: Option<&Mlp>, helpful: &[Helpful], scratch: &mut Scratch) -> (Option<Mlp>, CoreReport) {
    let mut rep = CoreReport { job: JOB.into(), name: JOB_NAME.into(), warm: champion.is_some(), ..Default::default() };
    let mut data = Vec::new();
    for q in quiz.iter().filter(|q| q.half == 0) {
        let Some(&want) = base.index.by_key.get(&(q.book.clone(), q.passage)) else { continue };
        let cands = base.search(&q.q, CANDIDATES, scratch);
        let Some(pos) = cands.iter().position(|c| c.0 == want) else {
            rep.skipped += 1;
            continue;
        };
        let qc = QueryCtx::new(&q.q, base.groups);
        let x = features(base.index, books, &qc, &cands);
        let top3: Vec<usize> = match champion {
            Some(net) => order(&fincial_nn::scores(net, &x)).into_iter().take(3).collect(),
            None => (0..cands.len().min(3)).collect(),
        };
        let hard = !top3.contains(&pos);
        rep.hard += usize::from(hard);
        data.push(Group { x, pos, w: if hard { 2.0 } else { 1.0 } });
    }
    rep.groups = data.len();
    let b_answers: HashSet<(&str, u32)> = quiz.iter().filter(|q| q.half == 1).map(|q| (q.book.as_str(), q.passage)).collect();
    for h in helpful {
        if b_answers.contains(&(h.book.as_str(), h.passage)) {
            rep.feedback_skipped += 1;
            continue;
        }
        let Some(&want) = base.index.by_key.get(&(h.book.clone(), h.passage)) else { continue };
        let cands = base.search(&h.q, CANDIDATES, scratch);
        let Some(pos) = cands.iter().position(|c| c.0 == want) else { continue };
        let qc = QueryCtx::new(&h.q, base.groups);
        data.push(Group::new(features(base.index, books, &qc, &cands), pos));
        rep.feedback += 1;
    }
    if rep.groups < MIN_TRAIN {
        rep.note = format!("A 半能訓練的題目只有 {} 題（要 {MIN_TRAIN} 題），這一輪不訓練", rep.groups);
        return (None, rep);
    }
    let mut net = champion.cloned().unwrap_or_else(|| Mlp::new(&[N_FEAT, HIDDEN, 1], &[Act::Tanh, Act::Linear], SEED));
    let hist = fincial_nn::train_listwise(&mut net, &data, TrainConfig { epochs: EPOCHS, lr: LR, wd: WD });
    rep.trained = true;
    rep.weights = net.n_params();
    rep.loss_first = hist.first().copied().unwrap_or_default();
    rep.loss_last = hist.last().copied().unwrap_or_default();
    (Some(net), rep)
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
        assert!(asks_definition("What is the margin of safety?") && !asks_definition("somewhat isolated"));
    }

    #[test]
    fn trains_and_ranks_deterministically() {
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
        let (net, rep) = train(&base, &books, &quiz, None, &[], &mut sc);
        let (net2, _) = train(&base, &books, &quiz, None, &[], &mut sc);
        assert_eq!(net, net2, "同樣的題目、同樣的種子，結果一樣");
        let net = net.unwrap_or_else(|| panic!("{rep:?}"));
        assert!(rep.loss_last < rep.loss_first, "{rep:?}");
        let rr = Reranker { base: Bm25 { index: &ix, params: Params::default(), groups: &[], boosts: &[] }, net: &net, books: &books };
        let plain = score(&base, &ix, &quiz, &mut sc);
        let nn = score(&rr, &ix, &quiz, &mut sc);
        let (p, n) = (&plain.by_kind["名詞題"], &nn.by_kind["名詞題"]);
        assert!(n.recall() > p.recall(), "名詞題 BM25 {p:?} AI 核心 {n:?}");
        assert!(nn.b.recall() >= plain.b.recall(), "B 半 BM25 {:?} AI 核心 {:?}", plain.b, nn.b);
        // 第二代：從第一代接著訓練，第一代答錯的加重；B 半答案的回饋不拿來訓練
        let b_q = quiz.iter().find(|q| q.half == 1).unwrap();
        let helpful = vec![Helpful { q: b_q.q.clone(), book: b_q.book.clone(), passage: b_q.passage }];
        let (gen2, rep2) = train(&base, &books, &quiz, Some(&net), &helpful, &mut sc);
        assert!(rep2.warm && gen2.is_some() && rep2.feedback == 0 && rep2.feedback_skipped == 1, "{rep2:?}");
        assert!(rep2.hard < rep.hard, "第一代答錯的比 BM25 少：{} vs {}", rep2.hard, rep.hard);
    }
}

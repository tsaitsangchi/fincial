//! AI 核心一圈裡最花時間的幾步：量時間，並印出結果的指紋（改快之前、之後各跑一次，指紋要一模一樣）。
//! 只讀書庫、不改任何檔案。用法：cargo run --release --example core_speed -p fincial-app [-- 每幾題取一題（預設 10）]
use std::path::Path;
use std::time::Instant;

use fincial_app::library::{self, index, rerank};
use fincial_nn::evolve::{Op, OpStats};

/// FNV-1a 64 位元（指紋用）
fn fp(s: &str) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in s.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn main() {
    library::tune_memory();
    let every: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(10).max(1);
    let t = Instant::now();
    let lib = library::Library::load(Path::new("data"));
    println!("載入書庫 {:.1} 秒：{} 本、{} 段", t.elapsed().as_secs_f64(), lib.books.len(), lib.index.docs.len());
    let t = Instant::now();
    let all = index::make_quiz(&lib.index, &lib.books, &lib.defs, &lib.groups);
    let quiz: Vec<index::Question> = all.iter().step_by(every).cloned().collect();
    println!("出題 {:.1} 秒：{} 題，每 {every} 題取 1 題 = {} 題", t.elapsed().as_secs_f64(), all.len(), quiz.len());
    let core = lib.core.as_ref().expect("有採用中的 AI 核心");

    let t = Instant::now();
    let s = index::score(lib.retriever().as_ref(), &lib.index, &quiz, &mut index::Scratch::default());
    println!("現在的方法考一次 {:.1} 秒：A {}/{}、B {}/{}", t.elapsed().as_secs_f64(), s.a.hit, s.a.n, s.b.hit, s.b.n);

    let t = Instant::now();
    let rk = index::ranks(&rerank::Reranker { base: lib.bm25(), core, books: &lib.books }, &lib.index, &quiz, core.list_len());
    println!("現任每題的名次 {:.1} 秒：指紋 {:016x}", t.elapsed().as_secs_f64(), fp(&format!("{rk:?}")));

    let quiz_a: Vec<index::Question> = quiz.iter().filter(|q| q.half == 0).cloned().collect();
    let t = Instant::now();
    let b = index::score(&lib.bm25(), &lib.index, &quiz_a, &mut index::Scratch::default());
    println!("BM25 一組設定（A 半）{:.1} 秒：{}/{}", t.elapsed().as_secs_f64(), b.a.hit, b.a.n);

    let t = Instant::now();
    let none = |_: Op| OpStats::default();
    let base = lib.bm25();
    let ev = rerank::evolve(&base, &lib.books, &quiz, Some(core), &[], &none, &[], &[], 42, 0);
    let secs = t.elapsed().as_secs_f64();
    let r = &ev.report;
    let trials: Vec<String> = r
        .population
        .iter()
        .map(|p| {
            format!(
                "{}|{}|{:?}|{}|{}|{}|{}|{:?}|{:?}|{:?}|{:?}|{:?}|{}",
                p.genome, p.mutation, p.ops, p.warm, p.grown, p.cross, p.weights, p.a2, p.a2_top1, p.a2_mrr, p.a2_reach, p.loss_last, p.won
            )
        })
        .collect();
    let head = format!(
        "{}|{}|{}|{}|{:?}|{:?}|{}|{}|{:?}|{:?}|{:?}|{:?}",
        r.groups, r.hard, r.skipped, r.a2_n, r.miss, r.low, r.focus, r.big, r.reach, r.forms, r.loss_first, r.loss_last
    );
    let model = ev.core.as_ref().map(|c| format!("{}\n{}", c.net.to_text(), c.genome.to_text())).unwrap_or_default();
    println!("演化 {secs:.1} 秒：{} 個配方；報告指紋 {:016x}、配方指紋 {:016x}、模型指紋 {:016x}", trials.len(), fp(&head), fp(&trials.join("\n")), fp(&model));
    for t in &trials {
        println!("  {t}");
    }
}

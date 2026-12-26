//! 「懂意思」的學習和考試（docs/preregistration/reading_loop.md 第 19 節），都在放資料的副本上跑。
//!
//! 用法：
//!   mind_exam import <data> <先讀好的檔案>
//!   mind_exam people <data> <我寫的題目.jsonl>…
//!   mind_exam fit <data> [--dims 768,256,128] [--wd 0.0001,0.01] [--gate 2,0.9] [--weight 0.5,0.8] [--mask 0,1,2/…] [--old 題數] [--share 用幾成的書] [--save]
//!   mind_exam exam <data> [--ledger 帳本的資料夾]        （只跑一次）
//!   mind_exam adopt <data> <考試用的資料夾> <老師讀好的檔案>   （考過才換得上）
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use fincial_app::library::Library;
use fincial_app::library::index::{Retriever, Scratch, fnv};
use fincial_app::library::mind::{self, Deep, Mind, N_MIX};
use fincial_app::library::mindfit::{self, ALWAYS, Ask, Kind, Recipe, Row, SEEDS, paired, place, share, train};
use fincial_app::library::people;
use fincial_app::library::rerank::Reranker;
use fincial_app::trials::{self, Trial};
use fincial_nn::Mlp;
use fincial_nn::evolve::par_map;
use serde_json::json;

/// 原本的考題，B 半固定抽幾題
const OLD_B: usize = 4000;

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned()
}

fn base(lib: &Library) -> Reranker<'_> {
    Reranker { base: lib.bm25(), core: lib.core.as_ref().expect("核心 AI"), books: &lib.books }
}

type Rank = Option<usize>;

fn line(name: &str, rows: &[&Row], mix: &[Rank]) {
    if rows.is_empty() {
        return;
    }
    let of = |v: &[Rank]| format!("{:5.1}/{:5.1}/{:5.1}", 100.0 * share(v, 1), 100.0 * share(v, 3), 100.0 * share(v, 10));
    let found = 100.0 * rows.iter().filter(|r| !r.pos.is_empty()).count() as f64 / rows.len() as f64;
    let (word, core): (Vec<Rank>, Vec<Rank>) = rows.iter().map(|r| (r.word, r.core)).unzip();
    println!("  {name} {} 題｜只看字 {}｜核心 AI {}｜加上懂意思 {}｜候選裡有答案 {found:.1}%", rows.len(), of(&word), of(&core), of(mix));
}

fn table(rows: &[Row], mix: &[Rank]) {
    for (name, want) in [("我寫的", Kind::Mine), ("小模型出的", Kind::People), ("原本的考題", Kind::Old)] {
        for (sub, only) in [("", false), ("（答案已讀過的書）", true)] {
            let v: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].kind == want && (!only || rows[i].read)).collect();
            line(&format!("{name}{sub}"), &v.iter().map(|i| &rows[*i]).collect::<Vec<_>>(), &v.iter().map(|i| mix[*i]).collect::<Vec<_>>());
        }
    }
}

/// 五份交叉比：每一題都用沒看過那本書的第二層來答
fn cross(rows: &[Row], r: &Recipe) -> Vec<Vec<Rank>> {
    let jobs: Vec<(u64, u64)> = (1..=SEEDS).flat_map(|s| (0..5).map(move |f| (s, f))).collect();
    let nets: Vec<Mlp> = par_map(&jobs, |(s, f)| train(&rows.iter().filter(|r| r.fold != *f).collect::<Vec<_>>(), r, *s, false).0);
    (0..SEEDS as usize).map(|s| rows.iter().map(|w| place(w, &nets[s * 5 + w.fold as usize], r)).collect()).collect()
}

fn saved(dir: &Path) -> PathBuf {
    dir.join(mind::DIR).join("net.json")
}

fn exam(dir: &Path, lib: &Library, ledger: Option<PathBuf>) -> Result<()> {
    let out = dir.join(mind::DIR).join("exam.json");
    ensure!(!out.exists(), "{} 已經有了：B 半只看一次", out.display());
    let v: serde_json::Value = serde_json::from_slice(&std::fs::read(saved(dir)).context("先用 fit --save 學好")?)?;
    let recipe: Recipe = serde_json::from_value(v["recipe"].clone())?;
    let text = v["net"].as_str().unwrap_or("");
    let net = Mlp::from_text(text).context("第二層")?;
    let m = Mind::open_with(dir, &lib.index, &lib.books, recipe.dims).context("讀過的書")?;
    let mut asks = mindfit::people_asks(lib, &people::load(dir), 1);
    asks.extend(mindfit::old_asks(lib, 1, OLD_B));
    mindfit::ask_teacher(dir, &mut asks, |s| println!("{s}"))?;
    let investing = |a: &Ask| lib.book(&a.book).is_some_and(|b| b.passages.iter().filter(|p| mind::about_investing(&p.text.get())).count() * 10 >= b.passages.len());
    let inv: Vec<bool> = par_map(&asks, |a| a.kind != Kind::Old && investing(a));
    let rows = mindfit::rows(&base(lib), &m, &asks);
    let mix: Vec<Rank> = par_map(&rows, |w| place(w, &net, &recipe));
    println!("老師讀過 {} 段；考 {} 題", m.len(), rows.len());
    table(&rows, &mix);
    let of = |keep: &dyn Fn(usize) -> bool| -> (Vec<Rank>, Vec<Rank>, Vec<Rank>) {
        let at: Vec<usize> = (0..rows.len()).filter(|&i| keep(i)).collect();
        (at.iter().map(|&i| rows[i].word).collect(), at.iter().map(|&i| rows[i].core).collect(), at.iter().map(|&i| mix[i]).collect())
    };
    let compare = |name: &str, keep: &dyn Fn(usize) -> bool| {
        let (word, core, new) = of(keep);
        let (c, w) = (paired(&core, &new), paired(&word, &new));
        println!(
            "{name} {} 題：前 3 名 只看字 {:.1}%、核心 AI {:.1}%、加上懂意思 {:.1}%；比核心 AI 多 {:+.1} 點（t {:.2}）、比只看字多 {:+.1} 點（t {:.2}）",
            new.len(), 100.0 * share(&word, 3), 100.0 * share(&core, 3), 100.0 * share(&new, 3), 100.0 * c.0, c.1, 100.0 * w.0, w.1
        );
        json!({"n": new.len(), "word": share(&word, 3), "core": share(&core, 3), "new": share(&new, 3), "vs_core": [c.0, c.1], "vs_word": [w.0, w.1],
            "top1": [share(&word, 1), share(&core, 1), share(&new, 1)], "top10": [share(&word, 10), share(&core, 10), share(&new, 10)]})
    };
    let investing = compare("講投資的白話題", &|i| inv[i]);
    let people = compare("全部的白話題", &|i| rows[i].kind != Kind::Old);
    let old = compare("原本的考題", &|i| rows[i].kind == Kind::Old);
    let num = |v: &serde_json::Value, k: &str, i: usize| v[k][i].as_f64().unwrap_or(f64::NAN);
    // 第 4 條（省資源）：記憶體在網站上量；這裡先量一題要多久（老師已經開著）
    let deep = Deep { base: base(lib), mind: &m, net: &net, recipe: &recipe };
    let (mut sc, some) = (Scratch::default(), asks.iter().filter(|a| a.kind != Kind::Old).take(20));
    let took: Vec<f64> = some.map(|a| { let t = Instant::now(); let _ = deep.search(&a.q, 20, &mut sc); t.elapsed().as_secs_f64() }).collect();
    let slow = took.iter().copied().fold(0.0, f64::max);
    println!("一題要 {:.2} 秒（最慢 {slow:.2} 秒）", took.iter().sum::<f64>() / took.len().max(1) as f64);
    let gates = [
        num(&investing, "vs_core", 0) > 0.0 && num(&investing, "vs_core", 1) >= 2.0 && num(&investing, "vs_word", 0) > 0.0 && num(&investing, "vs_word", 1) >= 2.0,
        num(&people, "vs_core", 0) >= 0.0,
        num(&old, "vs_core", 0) >= -0.005,
        slow <= 3.0,
    ];
    println!("四個條件（第 4 條的記憶體另外在網站上量）{gates:?} → {}", if gates.iter().all(|g| *g) { "過了" } else { "沒過" });
    let passed = gates.iter().all(|g| *g);
    let p = |v: &serde_json::Value, k: &str| format!("{:.1}%", 100.0 * v[k].as_f64().unwrap_or(f64::NAN));
    let say = format!(
        "講投資的白話題（{} 題）前 3 名：只看字 {}、原本 {}、加上懂意思 {}（t = {:.1}）；全部白話題 {} → {}；原本的考題 {} → {}",
        investing["n"], p(&investing, "word"), p(&investing, "core"), p(&investing, "new"), num(&investing, "vs_core", 1), p(&people, "core"), p(&people, "new"), p(&old, "core"), p(&old, "new")
    );
    println!("{say}");
    let v = json!({"plan": "docs/preregistration/reading_loop.md 第 19 節", "made": fincial_app::library::now_text(), "read": m.len(), "recipe": recipe, "net_id": mindfit::net_id(text),
        "investing": investing, "people": people, "old": old, "seconds": slow, "gates": gates, "passed": passed, "say": say});
    std::fs::write(out, serde_json::to_string_pretty(&v)?)?;
    // 帳本：沒過的也記
    let Some(ledger) = ledger else { return Ok(()) };
    trials::append(&ledger, &Trial {
        at: fincial_app::library::now_text(),
        core: trials::READING.into(),
        exam: mindfit::EXAM.into(),
        kind: "換代".into(),
        what: format!("第 19 節：老師先把書讀過、第二層連意思一起看（每段 {} 個數字、{} 個線索、把握 {}、重量 {}、力道 {}）", recipe.dims, recipe.mask.len(), recipe.gate, recipe.old, recipe.wd),
        tried: 26,
        diff: Some(num(&investing, "vs_core", 0)),
        t: Some(num(&investing, "vs_core", 1)),
        bar: Some(2.0),
        passed,
        note: say,
        ..Trial::default()
    })
}

fn main() -> Result<()> {
    fincial_app::library::tune_memory();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dir = PathBuf::from(args.get(1).context("資料夾")?);
    let t = Instant::now();
    let lib = Library::load(&dir);
    println!("載入書庫 {:.0} 秒：{} 本、{} 段", t.elapsed().as_secs_f64(), lib.books.len(), lib.index.docs.len());
    let files: Vec<PathBuf> = args.iter().skip(2).take_while(|a| !a.starts_with("--")).map(PathBuf::from).collect();
    let nums = |name: &str, d: &str| -> Vec<f64> { flag(&args, name).unwrap_or_else(|| d.into()).split(',').map(|x| x.parse().expect("數字")).collect() };
    match args[0].as_str() {
        "import" => println!("放進 {} 段", mind::import(&dir, &lib.books, &files[0])?),
        "people" => {
            for f in &files {
                println!("{}：放進 {} 題", f.display(), people::add_mine(&dir, &lib.books, &std::fs::read_to_string(f)?)?);
            }
        }
        "fit" => {
            let mut asks = mindfit::people_asks(&lib, &people::load(&dir), 0);
            asks.extend(mindfit::old_asks(&lib, 0, nums("--old", "4000")[0] as usize));
            mindfit::ask_teacher(&dir, &mut asks, |s| println!("{s}"))?;
            println!("題目 {}（{:.0} 秒）", asks.len(), t.elapsed().as_secs_f64());
            let masks: Vec<Vec<usize>> = flag(&args, "--mask")
                .map_or_else(|| vec![(0..N_MIX).collect()], |s| s.split('/').map(|m| m.split(',').map(|x| x.parse().expect("第幾個")).collect()).collect());
            let part = nums("--share", "1")[0];
            for d in nums("--dims", "768,256,128") {
                let m = Mind::open_with(&dir, &lib.index, &lib.books, d as usize).context("讀過的書")?;
                let mut rows = mindfit::rows(&base(&lib), &m, &asks);
                // 「多讀書有沒有用」：只用一部分的書學，考的題目不變
                let some = |a: &Ask| (fnv(&format!("一部分|{}", a.book)) % 1000) as f64 >= part * 1000.0;
                rows.iter_mut().zip(&asks).filter(|(_, a)| some(a)).for_each(|(r, _)| r.skip = true);
                println!("\n== 每段 {d} 個數字（讀過 {} 段；{:.0} 秒）", m.len(), t.elapsed().as_secs_f64());
                let now = |old: bool| {
                    let v: Vec<Rank> = rows.iter().filter(|x| (x.kind == Kind::Old) == old && (old || x.read)).map(|x| x.core).collect();
                    (v.len(), 100.0 * share(&v, 3))
                };
                // 進步的空間：只照意思排會對幾成、答案在不在第二層挑得到的前 25 名裡
                let some: Vec<&Row> = rows.iter().filter(|x| x.kind != Kind::Old && x.read).collect();
                let alone: Vec<Rank> = some.iter().map(|w| {
                    let of = |i: usize| w.p.x[i][0];
                    let best = w.pos.iter().map(|i| of(*i)).fold(f64::NEG_INFINITY, f64::max);
                    (!w.pos.is_empty()).then(|| (0..w.p.x.len()).filter(|i| of(*i) > best).count())
                }).collect();
                let part = |f: &dyn Fn(&Row) -> bool| 100.0 * some.iter().filter(|w| f(w)).count() as f64 / some.len().max(1) as f64;
                println!(
                    "白話題（讀過的書）：只照意思排 {:.1}%；答案在候選裡 {:.1}%、在挑得到的前 25 名裡 {:.1}%",
                    100.0 * share(&alone, 3), part(&|w| !w.pos.is_empty()), part(&|w| w.pos.iter().any(|i| mind::near(&w.p.x[*i])))
                );
                println!("現在的核心 AI：白話題（讀過的書，{} 題）前 3 名 {:.1}%，原本的考題（{} 題）{:.2}%", now(false).0, now(false).1, now(true).0, now(true).1);
                for mask in &masks {
                    let mut ways = Vec::new();
                    for wd in nums("--wd", "0.0001,0.01") {
                        for old in nums("--weight", "0.5") {
                            nums("--gate", &ALWAYS.to_string()).into_iter().for_each(|gate| ways.push((wd, old, gate)));
                        }
                    }
                    for (wd, old, gate) in ways {
                        let r = Recipe { dims: d as usize, mask: mask.clone(), wd, gate, old };
                        let runs = cross(&rows, &r);
                        let of = |v: &[Rank], old: bool| {
                            let x: Vec<Rank> = rows.iter().zip(v).filter(|(x, _)| (x.kind == Kind::Old) == old && (old || x.read)).map(|(_, p)| *p).collect();
                            100.0 * share(&x, 3)
                        };
                        let mean = |old: bool| runs.iter().map(|r| of(r, old)).sum::<f64>() / SEEDS as f64;
                        let left = 100.0 * rows.iter().filter(|w| w.kind == Kind::Old && w.p.sure >= gate).count() as f64 / rows.iter().filter(|w| w.kind == Kind::Old).count().max(1) as f64;
                        println!(
                            "線索 {mask:?} 力道 {wd} 重量 {old} 把握 {gate}：白話題（讀過的書）前 3 名 {:.1}%，原本的考題 {:.2}%（{left:.0}% 沒動；五個種子平均；{:.0} 秒）",
                            mean(false), mean(true), t.elapsed().as_secs_f64()
                        );
                        if !args.iter().any(|a| a == "--short") {
                            table(&rows, &runs[0]);
                        }
                        if args.iter().any(|a| a == "--save") {
                            let (net, loss) = mindfit::best_of_seeds(&rows.iter().collect::<Vec<_>>(), &r);
                            std::fs::write(saved(&dir), serde_json::to_string(&json!({"recipe": r, "net": net.to_text()}))?)?;
                            println!("存好第二層：{} 個數字，損失 {loss:.4}", net.n_params());
                        }
                    }
                }
            }
        }
        "exam" => exam(&dir, &lib, flag(&args, "--ledger").map(PathBuf::from))?,
        "adopt" => println!("{}", mindfit::adopt(&dir, &lib.books, files.first().context("考試用的資料夾")?, files.get(1).context("老師讀好的檔案")?)?),
        _ => anyhow::bail!("import、people、fit、exam、adopt"),
    }
    println!("共 {:.0} 秒", t.elapsed().as_secs_f64());
    Ok(())
}

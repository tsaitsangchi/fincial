//! 「懂意思」的第二層怎麼學、怎麼考、怎麼一代一代進化（docs/preregistration/reading_loop.md 第 19、20 節）。
//!
//! 第二層是一個很小的網路（一百多個數字）：看每個候選段落「意思有多像」和「原本的核心 AI 給幾分」，決定排第幾。
//! 只用 A 半的題目學，B 半只拿來決定換不換。

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;

use anyhow::{Context, Result, ensure};
use fincial_nn::{Act, Group, Mlp, TrainConfig, train_listwise_from};
use serde::{Deserialize, Serialize};

use super::index::{Retriever, Scratch, fnv, make_quiz};
use super::mind::{self, Mind, N_MIX, Prepared};
use super::rerank::{Reranker, wrong_answer};
use super::{Book, Library, now_text, people};
use crate::trials;

/// 題目是哪一種
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    /// 白話題：我寫的、小模型出的
    Mine,
    People,
    /// 原本的考題（書上原句）
    Old,
}

pub struct Ask {
    pub q: String,
    /// 算對的段落（書庫的編號，排好）
    pub right: Vec<u32>,
    pub book: String,
    pub kind: Kind,
    pub v: Vec<i8>,
}

/// 第二層的配方：每段用幾個數字、看哪幾個線索、往 0 縮的力道、核心 AI 多有把握就不動、原本的考題占多少重量
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    pub dims: usize,
    pub mask: Vec<usize>,
    pub wd: f64,
    /// 核心 AI 給第一名的機率到這麼高，就照核心 AI 的順序；[`ALWAYS`]＝每一題都重排
    #[serde(default = "always")]
    pub gate: f64,
    /// 學的時候原本的考題占多少重量，其他是白話題的
    #[serde(default = "half")]
    pub old: f64,
}

/// 機率不會超過 1，所以每一題都重排
pub const ALWAYS: f64 = 2.0;

fn always() -> f64 {
    ALWAYS
}

fn half() -> f64 {
    0.5
}

impl Default for Recipe {
    fn default() -> Self {
        Self { dims: mind::DIM, mask: (0..N_MIX).collect(), wd: 1e-4, gate: ALWAYS, old: half() }
    }
}

/// 一題算好的：每個候選的數字、答對的是哪幾個、原本兩種方法排第幾
pub struct Row {
    pub p: Prepared,
    pub pos: Vec<usize>,
    pub core: Option<usize>,
    pub word: Option<usize>,
    pub kind: Kind,
    /// 照書分五份（同一本書的題目在同一份）
    pub fold: u64,
    /// 老師讀過答案那一段
    pub read: bool,
    /// 學的時候不用這一題（只拿來考）
    pub skip: bool,
}

/// 書庫裡文字一樣的段落（白話題的答案在別本書也有一樣的一段，都算對）
fn twins(lib: &Library, docs: &[u32]) -> HashMap<u32, Vec<u32>> {
    let key = |d: u32| {
        let (b, p) = lib.index.docs[d as usize];
        let t: String = lib.books[b as usize].passages[p as usize].text.get().chars().filter(|c| !c.is_whitespace()).collect();
        fnv(&t)
    };
    let want: HashMap<u64, Vec<u32>> = docs.iter().fold(HashMap::new(), |mut m, d| {
        m.entry(key(*d)).or_insert_with(Vec::new).push(*d);
        m
    });
    let ids: Vec<u32> = (0..lib.index.docs.len() as u32).collect();
    let found: Vec<Vec<(u64, u32)>> = fincial_nn::evolve::par_map(&ids.chunks(8192).collect::<Vec<_>>(), |c| c.iter().map(|d| (key(*d), *d)).filter(|x| want.contains_key(&x.0)).collect());
    let mut same: HashMap<u64, Vec<u32>> = HashMap::new();
    found.into_iter().flatten().for_each(|(k, d)| same.entry(k).or_default().push(d));
    docs.iter().map(|d| (*d, same.get(&key(*d)).cloned().unwrap_or_else(|| vec![*d]))).collect()
}

/// `half` 那一半的白話題（段落變了的不用）
pub fn people_asks(lib: &Library, all: &people::People, half: u8) -> Vec<Ask> {
    let items: Vec<(&people::PeopleQ, u32)> = people::usable(all, &lib.index, &lib.books).into_iter().filter(|(q, _)| q.half == half).collect();
    let same = twins(lib, &items.iter().map(|x| x.1).collect::<Vec<_>>());
    items
        .into_iter()
        .map(|(q, d)| Ask { q: q.q.clone(), right: same[&d].clone(), book: q.book.clone(), kind: if q.mine { Kind::Mine } else { Kind::People }, v: Vec::new() })
        .collect()
}

/// 原本的考題，照題目代號固定抽 `n` 題（0＝全部）
pub fn old_asks(lib: &Library, half: u8, n: usize) -> Vec<Ask> {
    let mut v: Vec<_> = make_quiz(&lib.index, &lib.books, &lib.defs, &lib.groups).into_iter().filter(|q| q.half == half).collect();
    if n > 0 && v.len() > n {
        v.sort_by_key(|q| fnv(&format!("第 19 節|{}", q.q)));
        v.truncate(n);
    }
    v.into_iter().map(|q| Ask { right: q.answers(&lib.index), q: q.q, book: q.book, kind: Kind::Old, v: Vec::new() }).filter(|a| !a.right.is_empty()).collect()
}

/// 請老師看每一題的意思；看過的記在檔案裡，不用再問
pub fn ask_teacher(dir: &Path, asks: &mut [Ask], mut say: impl FnMut(&str)) -> Result<()> {
    let path = dir.join(mind::DIR).join("asked.bin");
    let rec = 8 + mind::DIM;
    let mut have: HashMap<u64, Vec<i8>> = fs::read(&path)
        .unwrap_or_default()
        .chunks_exact(rec)
        .map(|r| (u64::from_le_bytes(r[..8].try_into().expect("8 個位元組")), r[8..].iter().map(|b| b.cast_signed()).collect()))
        .collect();
    let mut todo: Vec<String> = asks.iter().filter(|a| !have.contains_key(&fnv(&a.q))).map(|a| a.q.clone()).collect();
    todo.sort();
    todo.dedup();
    if !todo.is_empty() {
        say(&format!("請老師看 {} 題的意思", todo.len()));
        let mut f = fs::OpenOptions::new().create(true).append(true).open(&path).with_context(|| format!("打不開 {}", path.display()))?;
        for part in todo.chunks(256) {
            for (q, v) in part.iter().zip(mind::ask_many(part)?) {
                let mut r = fnv(q).to_le_bytes().to_vec();
                r.extend(v.iter().map(|x| x.cast_unsigned()));
                f.write_all(&r)?;
                have.insert(fnv(q), v);
            }
        }
    }
    for a in asks {
        a.v = have.get(&fnv(&a.q)).cloned().context("老師漏看一題")?;
    }
    Ok(())
}

/// 每一題的候選、線索、原本排第幾
pub fn rows(base: &Reranker, m: &Mind, asks: &[Ask]) -> Vec<Row> {
    fincial_nn::evolve::par_map(&asks.chunks(16).collect::<Vec<_>>(), |c| {
        let mut sc = Scratch::default();
        c.iter()
            .map(|a| {
                let at = |l: &[(u32, f64)]| l.iter().position(|h| a.right.binary_search(&h.0).is_ok());
                let (word, core) = (at(&base.base.search(&a.q, 100, &mut sc)), at(&base.search(&a.q, 200, &mut sc)));
                let p = mind::prepare(base, m, &a.q, &a.v, &mut sc);
                let pos = (0..p.docs.len()).filter(|i| a.right.binary_search(&p.docs[*i]).is_ok()).collect();
                Row { pos, p, core, word, kind: a.kind, fold: fnv(&a.book) % 5, read: a.right.iter().any(|d| m.like(&a.v, *d).is_some()), skip: false }
            })
            .collect::<Vec<_>>()
    })
    .into_iter()
    .flatten()
    .collect()
}

pub fn pick(x: &[f64], mask: &[usize]) -> Vec<f64> {
    mask.iter().map(|i| x[*i]).collect()
}

/// 學一個第二層：白話題和原本的考題的重量照配方分（答案不在前 25 名裡的學不到，不用；見 [`mind::near`]；
/// 核心 AI 很有把握、輪不到它的題目也不用）。
/// `fake` 是假考生：每題的正確答案換成別的候選（第 20 節第 3 條）
pub fn train(rows: &[&Row], r: &Recipe, seed: u64, fake: bool) -> (Mlp, f64) {
    let can: Vec<&&Row> = rows.iter().filter(|w| !w.skip && w.p.sure < r.gate && w.pos.iter().any(|i| mind::near(&w.p.x[*i]))).collect();
    let n = |old: bool| can.iter().filter(|r| (r.kind == Kind::Old) == old).count().max(1) as f64;
    let (a, b) = (n(false), n(true));
    let g: Vec<Group> = can
        .iter()
        .enumerate()
        .map(|(k, w)| {
            // 和找的時候一樣，只看前 25 名的候選
            let keep: Vec<usize> = (0..w.p.x.len()).filter(|i| mind::near(&w.p.x[*i])).collect();
            let right: Vec<usize> = (0..keep.len()).filter(|k| w.pos.contains(&keep[*k])).collect();
            let x = keep.iter().map(|i| pick(&w.p.x[*i], &r.mask)).collect();
            let wrong = if fake { wrong_answer(k, keep.len(), &|j| w.pos.contains(&keep[j])) } else { None };
            let mut g = Group::new(x, wrong.unwrap_or(right[0]));
            g.also = if wrong.is_some() { Vec::new() } else { right[1..].to_vec() };
            g.w = if w.kind == Kind::Old { r.old / b } else { (1.0 - r.old) / a } * (a + b);
            g
        })
        .collect();
    let mut net = Mlp::new(&[r.mask.len(), 8, 1], &[Act::Tanh, Act::Linear], seed);
    let h = train_listwise_from(&mut net, g.as_slice(), TrainConfig { epochs: EPOCHS, lr: 0.03, wd: r.wd });
    (net, h.last().copied().unwrap_or(f64::NAN))
}

/// 學幾輪
const EPOCHS: usize = 300;
/// 幾個種子，挑學得最好的
pub const SEEDS: u64 = 5;

/// 五個種子各學一次，挑學得最好的那一個
pub fn best_of_seeds(rows: &[&Row], r: &Recipe) -> (Mlp, f64) {
    let seeds: Vec<u64> = (1..=SEEDS).collect();
    fincial_nn::evolve::par_map(&seeds, |s| train(rows, r, *s, false)).into_iter().min_by(|a, b| a.1.total_cmp(&b.1)).expect("有種子")
}

/// 答對的裡面最前面的排第幾
pub fn place(w: &Row, net: &Mlp, r: &Recipe) -> Option<usize> {
    w.p.order(net, r).iter().position(|i| w.pos.contains(i))
}

/// 前 `k` 名的比例
pub fn share(v: &[Option<usize>], k: usize) -> f64 {
    v.iter().filter(|x| x.is_some_and(|x| x < k)).count() as f64 / v.len().max(1) as f64
}

/// 一題一題比：前 3 名多幾成、t
pub fn paired(a: &[Option<usize>], b: &[Option<usize>]) -> (f64, f64) {
    let hit = |x: &Option<usize>| f64::from(u8::from(x.is_some_and(|x| x < 3)));
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| hit(y) - hit(x)).collect();
    let n = d.len() as f64;
    if n < 2.0 {
        return (0.0, 0.0);
    }
    let m = d.iter().sum::<f64>() / n;
    let se = (d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0) / n).sqrt();
    // 每題差一樣（標準誤 0）：用很大的數，和 index::paired_rr 一樣
    (m, if se > 0.0 { m / se } else if m != 0.0 { m.signum() * 1e6 } else { 0.0 })
}

/// 帳本裡這種考題的名字；原本的考題每半固定抽幾題；每半至少要幾題白話題才比；原本的考題最多能低多少
pub const EXAM: &str = "懂意思（白話題）";
const OLD_N: usize = 4000;
const MIN_PEOPLE: usize = 100;
const MAY_LOSE: f64 = 0.005;
/// 核心 AI 多有把握就不動：可以試的
pub const GATES: [f64; 4] = [ALWAYS, 0.9, 0.7, 0.5];
/// 原本的考題占多少重量：可以試的
pub const OLDS: [f64; 3] = [0.5, 0.8, 0.95];

/// 現在的配方改一處：每段幾個數字、縮的力道、核心 AI 多有把握就不動、原本的考題的重量、多看或少看一個線索
fn mutant(r: &Recipe, seed: u64) -> Recipe {
    let roll = |salt: &str, n: usize| (fnv(&format!("{seed}|{salt}")) % n as u64) as usize;
    let mut m = r.clone();
    match roll("哪一處", 5) {
        0 => {
            let some: Vec<usize> = [768, 256, 128].into_iter().filter(|d| *d != r.dims).collect();
            m.dims = some[roll("數字", some.len())];
        }
        1 => {
            let some: Vec<f64> = [1e-4, 1e-3, 1e-2].into_iter().filter(|w| (*w - r.wd).abs() > 1e-12).collect();
            m.wd = some[roll("力道", some.len())];
        }
        2 => {
            let some: Vec<f64> = GATES.into_iter().filter(|g| (*g - r.gate).abs() > 1e-12).collect();
            m.gate = some[roll("把握", some.len())];
        }
        3 => {
            let some: Vec<f64> = OLDS.into_iter().filter(|o| (*o - r.old).abs() > 1e-12).collect();
            m.old = some[roll("重量", some.len())];
        }
        _ => {
            let c = roll("線索", N_MIX);
            if r.mask.contains(&c) && r.mask.len() > 3 {
                m.mask.retain(|x| *x != c);
            } else if !r.mask.contains(&c) {
                m.mask.push(c);
                m.mask.sort_unstable();
            }
        }
    }
    m
}

/// 白話題（或原本的考題）前 3 名的比例
fn hit(rows: &[Row], mix: &[Option<usize>], old: bool, keep: impl Fn(&Row) -> bool) -> f64 {
    share(&rows.iter().zip(mix).filter(|(r, _)| (r.kind == Kind::Old) == old && keep(r)).map(|x| *x.1).collect::<Vec<_>>(), 3)
}

/// 第 20 節第 6 條：第二層也一圈一圈進化。用全部 A 半重學，另外試兩個只改一處的，A2 挑一個，
/// B 半一題一題比：白話題要變好（門檻越試越高）、原本的考題不能低超過 0.5 個百分點、假考生要考壞，才換。
/// 還沒有過第 19 節考試的第二層、或白話題不夠，就什麼都不做（None）
pub fn round(dir: &Path, lib: &Library, base: &Reranker, seed: u64) -> Result<Option<String>> {
    let st = mind::state(dir);
    let (Some(now), Some(m)) = (Mlp::from_text(&st.net), lib.mind.as_ref()) else { return Ok(None) };
    let all = people::load(dir);
    let half = |h: u8| -> Result<Vec<Ask>> {
        let mut v = people_asks(lib, &all, h);
        if v.len() >= MIN_PEOPLE {
            v.extend(old_asks(lib, h, OLD_N));
            ask_teacher(dir, &mut v, |_| {})?;
        } else {
            v.clear();
        }
        Ok(v)
    };
    let (a, b) = (half(0)?, half(1)?);
    if a.is_empty() || b.is_empty() {
        return Ok(None);
    }
    // A 半分兩份：A1 學、A2 挑
    let tries = [st.recipe.clone(), mutant(&st.recipe, seed), mutant(&st.recipe, seed ^ 0x5bd1_e995)];
    let open = |d: usize| Mind::open_with(dir, &lib.index, &lib.books, d).context("讀過的書");
    let mut seen: HashMap<usize, Vec<Row>> = HashMap::new();
    for r in &tries {
        if let std::collections::hash_map::Entry::Vacant(e) = seen.entry(r.dims) {
            e.insert(rows(base, &open(r.dims)?, &a));
        }
    }
    let a2 = seed % 5;
    let got: Vec<(f64, f64)> = tries
        .iter()
        .map(|r| {
            let w = &seen[&r.dims];
            let (net, _) = best_of_seeds(&w.iter().filter(|x| x.fold != a2).collect::<Vec<_>>(), r);
            let mix: Vec<Option<usize>> = fincial_nn::evolve::par_map(w, |x| if x.fold == a2 { place(x, &net, r) } else { None });
            (hit(w, &mix, false, |x| x.fold == a2), hit(w, &mix, true, |x| x.fold == a2))
        })
        .collect();
    // 白話題最好的；原本的考題掉太多的不要；一樣好留現在的
    let best = (1..tries.len()).filter(|&i| got[i].1 >= got[0].1 - MAY_LOSE).fold(0, |b, i| if got[i].0 > got[b].0 { i } else { b });
    let r = &tries[best];
    let every: Vec<&Row> = seen[&r.dims].iter().collect();
    let (net, _) = best_of_seeds(&every, r);
    let (bad, _) = train(&every, r, 1, true);
    // B 半
    let old_rows = rows(base, m, &b);
    let new_rows = if r.dims == st.recipe.dims { None } else { Some(rows(base, &open(r.dims)?, &b)) };
    let with = |w: &[Row], n: &Mlp, r: &Recipe| -> Vec<Option<usize>> { fincial_nn::evolve::par_map(w, |x| place(x, n, r)) };
    let fresh = new_rows.as_ref().unwrap_or(&old_rows);
    let (x, y, z) = (with(&old_rows, &now, &st.recipe), with(fresh, &net, r), with(fresh, &bad, r));
    let part = |v: &[Option<usize>], old: bool| -> Vec<Option<usize>> { old_rows.iter().zip(v).filter(|(r, _)| (r.kind == Kind::Old) == old).map(|p| *p.1).collect() };
    let (diff, t) = paired(&part(&x, false), &part(&y, false));
    let (lose, _) = paired(&part(&x, true), &part(&y, true));
    let (_, fake_t) = paired(&part(&x, false), &part(&z, false));
    let nth = trials::count(&trials::load(dir), trials::READING, EXAM) + 1;
    let bar = trials::bar(nth);
    let passed = diff > 0.0 && t >= bar && lose >= -MAY_LOSE && fake_t <= -2.0;
    let what = if best == 0 { "同樣的配方，用新讀的書重學".to_string() } else { describe(&st.recipe, r) };
    let p = |v: f64| format!("{:.1}%", 100.0 * v);
    let word: Vec<Option<usize>> = old_rows.iter().map(|r| r.word).collect();
    let score = format!(
        "白話題前 3 名：只看字 {}、現在 {}、新的 {}（t = {t:.2}，第 {nth} 個要 ≥ {bar:.2}）；原本的考題 {} → {}；假考生 t = {fake_t:.1}",
        p(share(&part(&word, false), 3)), p(share(&part(&x, false), 3)), p(share(&part(&y, false), 3)), p(share(&part(&x, true), 3)), p(share(&part(&y, true), 3))
    );
    let mut new = mind::state(dir);
    if passed {
        (new.net, new.recipe, new.generation, new.adopted_at) = (net.to_text(), r.clone(), st.generation + 1, now_text());
    }
    let exam = plain(&[("用一般人的說法問", &part(&x, false), &part(&y, false)), ("用書上的原句問", &part(&x, true), &part(&y, true))]);
    new.last = format!("{}，{what}：{}第 {} 代；{exam}", now_text(), if passed { "換成" } else { "沒有好到可以換，留下" }, new.generation);
    if passed {
        new.exam = exam;
    }
    mind::save_state(dir, &new)?;
    trials::append(
        dir,
        &trials::Trial {
            at: now_text(),
            core: trials::READING.into(),
            exam: EXAM.into(),
            kind: "換代".into(),
            what: what.clone(),
            tried: tries.len(),
            diff: Some(diff),
            t: Some(t),
            bar: Some(bar),
            fake_t: Some(fake_t),
            passed,
            note: format!("{}第 {} 代", if passed { "換成" } else { "留下" }, new.generation),
            late: false,
        },
    )?;
    Ok(Some(format!("懂意思（第二層）：{}第 {} 代（{what}）；{score}", if passed { "換成" } else { "留下" }, new.generation)))
}

/// 頁面寫的成績：每一種問法，正確的段落排在前 3 名的從幾成變成幾成
pub fn plain(parts: &[(&str, &[Option<usize>], &[Option<usize>])]) -> String {
    said(&parts.iter().map(|(name, old, new)| (*name, new.len(), share(old, 3), share(new, 3))).collect::<Vec<_>>())
}

fn said(parts: &[(&str, usize, f64, f64)]) -> String {
    let each: Vec<String> = parts.iter().map(|(name, n, old, new)| format!("{name}（{n} 題）{:.1}% → {:.1}%", 100.0 * old, 100.0 * new)).collect();
    format!("用沒看過的問題考，正確的段落排在前 3 名的：{}", each.join("、"))
}

/// 第 19 節考過以後換上，只做一次：學好的第二層、老師讀好的段落、白話題放進正式的資料夾。`from` 是考試用的資料夾，
/// `read` 是老師讀好的檔案。沒考過、學好的不是考過的那一個、已經有第二層、老師正在讀，都不換
pub fn adopt(dir: &Path, books: &[Arc<Book>], from: &Path, read: &Path) -> Result<String> {
    let json = |name: &str| -> Result<serde_json::Value> {
        let p = from.join(mind::DIR).join(name);
        Ok(serde_json::from_slice(&fs::read(&p).with_context(|| format!("讀不到 {}", p.display()))?)?)
    };
    let (exam, learned) = (json("exam.json")?, json("net.json")?);
    let net = learned["net"].as_str().unwrap_or("");
    ensure!(exam["passed"] == true, "考試沒過，不換");
    ensure!(exam["net_id"] == net_id(net) && exam["recipe"] == learned["recipe"], "學好的不是考過的那一個，不換");
    let recipe: Recipe = serde_json::from_value(learned["recipe"].clone())?;
    let sizes = Mlp::from_text(net).context("第二層讀不出來")?;
    ensure!(sizes.n_in() == recipe.mask.len(), "第二層和配方對不上");
    let _door = mind::hold(dir)?.context("老師正在讀，等一下再換")?;
    ensure!(mind::state(dir).net.is_empty(), "已經有第二層了，之後照第 20 節自己換代");
    let passages = mind::import(dir, books, read)?;
    let asks = people::merge(dir, people::load(from))?;
    let mut new = mind::state(dir);
    (new.net, new.recipe, new.generation, new.adopted_at) = (net.into(), recipe, 1, now_text());
    let part = |name: &'static str, k: &str| {
        let v = |f: &str| exam[k][f].as_f64().with_context(|| format!("成績裡沒有 {k} 的 {f}"));
        Ok::<_, anyhow::Error>((name, v("n")? as usize, v("core")?, v("new")?))
    };
    new.exam = said(&[part("用一般人的說法問投資", "investing")?, part("用一般人的說法問各種書", "people")?, part("用書上的原句問", "old")?]);
    mind::save_state(dir, &new)?;
    Ok(format!("換上第 1 代：放進 {passages} 段讀過的、{asks} 題白話題；{}", new.exam))
}

/// 第二層的代號：確定換上的就是考過的那一個
pub fn net_id(text: &str) -> String {
    format!("{:016x}", fnv(text))
}

/// 配方改了哪裡
fn describe(a: &Recipe, b: &Recipe) -> String {
    let mut v = Vec::new();
    if a.dims != b.dims {
        v.push(format!("每段 {} → {} 個數字", a.dims, b.dims));
    }
    if (a.wd - b.wd).abs() > 1e-12 {
        v.push(format!("縮的力道 {} → {}", a.wd, b.wd));
    }
    if (a.gate - b.gate).abs() > 1e-12 {
        let say = |g: f64| if g > 1.0 { "每一題都重排".to_string() } else { format!("核心 AI 有 {:.0}% 把握就不動", 100.0 * g) };
        v.push(format!("{} → {}", say(a.gate), say(b.gate)));
    }
    if (a.old - b.old).abs() > 1e-12 {
        v.push(format!("原本的考題占的重量 {:.0}% → {:.0}%", 100.0 * a.old, 100.0 * b.old));
    }
    let names = |x: &[usize], y: &[usize]| x.iter().filter(|c| !y.contains(c)).map(|c| mind::CLUES[*c]).collect::<Vec<_>>().join("、");
    let (more, less) = (names(&b.mask, &a.mask), names(&a.mask, &b.mask));
    if !more.is_empty() {
        v.push(format!("多看「{more}」"));
    }
    if !less.is_empty() {
        v.push(format!("少看「{less}」"));
    }
    if v.is_empty() { "同樣的配方".into() } else { v.join("；") }
}

#[cfg(test)]
mod tests {
    use super::super::ptext::PText;
    use super::super::{Chapter, Passage};
    use super::*;

    /// 換上：沒考過、學好的不是考過的那一個，都不換；換上以後不能再換一次
    #[test]
    fn only_the_one_that_passed_is_put_in() {
        let root = std::env::temp_dir().join(format!("fincial-adopt-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let (dir, from) = (root.join("live"), root.join("exam"));
        fs::create_dir_all(from.join(mind::DIR)).unwrap();
        fs::create_dir_all(&dir).unwrap();
        let text = "股票的本益比低，投資人喜歡";
        let book = Arc::new(Book {
            id: "b1".into(),
            title: "測試用的書".into(),
            chapters: vec![Chapter { title: "第一章".into(), first: 0 }],
            passages: vec![Passage { ch: 0, page: 0, text: PText::new(text) }],
            ..Default::default()
        });
        let books = vec![book.clone()];
        // 老師讀好的一段：內容的代號＋768 個數字
        let mut raw = fnv(&mind::passage_prompt(&book, 0)).to_le_bytes().to_vec();
        raw.extend([7u8; 768]);
        fs::write(root.join("read.bin"), raw).unwrap();
        people::add_mine(&from, &books, r#"{"q":"便宜的股票怎麼看","book":"b1","passage":0}"#).unwrap();
        let recipe = Recipe { dims: 256, gate: 0.9, ..Recipe::default() };
        let net = Mlp::new(&[N_MIX, 8, 1], &[Act::Tanh, Act::Linear], 1).to_text();
        let put = |name: &str, v: serde_json::Value| fs::write(from.join(mind::DIR).join(name), v.to_string()).unwrap();
        let go = || adopt(&dir, &books, &from, &root.join("read.bin"));
        put("net.json", serde_json::json!({"recipe": recipe, "net": net}));
        put("exam.json", serde_json::json!({"passed": false, "recipe": recipe, "net_id": net_id(&net), "say": "成績"}));
        assert!(go().unwrap_err().to_string().contains("沒過"));
        put("exam.json", serde_json::json!({"passed": true, "recipe": recipe, "net_id": "別的", "say": "成績"}));
        assert!(go().unwrap_err().to_string().contains("不是考過的"));
        assert!(mind::state(&dir).net.is_empty() && people::load(&dir).items.is_empty());
        let part = |n: usize, core: f64, new: f64| serde_json::json!({"n": n, "core": core, "new": new});
        put("exam.json", serde_json::json!({"passed": true, "recipe": recipe, "net_id": net_id(&net),
            "investing": part(191, 0.183, 0.45), "people": part(744, 0.208, 0.358), "old": part(4000, 0.99, 0.99)}));
        let say = "用沒看過的問題考，正確的段落排在前 3 名的：用一般人的說法問投資（191 題）18.3% → 45.0%、用一般人的說法問各種書（744 題）20.8% → 35.8%、用書上的原句問（4000 題）99.0% → 99.0%";
        assert_eq!(go().unwrap(), format!("換上第 1 代：放進 1 段讀過的、1 題白話題；{say}"));
        let st = mind::state(&dir);
        assert_eq!((st.net.as_str(), st.generation, st.recipe.dims, st.recipe.gate, st.exam.as_str()), (net.as_str(), 1, 256, 0.9, say));
        assert_eq!(plain(&[("甲", &[Some(0), None], &[Some(1), Some(2)])]), "用沒看過的問題考，正確的段落排在前 3 名的：甲（2 題）50.0% → 100.0%");
        assert!(go().unwrap_err().to_string().contains("已經有第二層"));
        // 再合一次題目：一題也不多
        assert_eq!(people::merge(&dir, people::load(&from)).unwrap(), 0);
        fs::remove_dir_all(root).unwrap();
    }

    fn row(kind: Kind, right: usize, fold: u64) -> Row {
        // 10 個候選：第 0 個線索是意思（答案最像），第 5 個是核心 AI 的分數（都不對）
        let x = (0..10)
            .map(|i| {
                let mut v = vec![0.0; N_MIX];
                v[0] = if i == right { 1.6 } else { 0.8 + 0.01 * i as f64 };
                v[2] = if i == right { 1.0 } else { 1.0 / (2.0 + i as f64) };
                v[5] = if i == right { -1.0 } else { 0.2 * i as f64 };
                v[6] = 1.0 / (1.0 + i as f64);
                v
            })
            .collect();
        Row { p: Prepared { docs: (0..10).collect(), x, core: vec![0.0; 10], own: (0..10).collect(), sure: 0.0 }, pos: vec![right], core: Some(9), word: Some(5), kind, fold, read: true, skip: false }
    }

    #[test]
    fn learns_to_trust_the_meaning_and_the_fake_one_does_not() {
        let rows: Vec<Row> = (0..60).map(|i| row(if i % 2 == 0 { Kind::Old } else { Kind::People }, (i * 7) % 10, i as u64 % 5)).collect();
        let r = Recipe::default();
        let (good, bad) = (best_of_seeds(&rows.iter().collect::<Vec<_>>(), &r).0, train(&rows.iter().collect::<Vec<_>>(), &r, 1, true).0);
        let at = |n: &Mlp| rows.iter().map(|w| place(w, n, &r)).collect::<Vec<_>>();
        assert_eq!(share(&at(&good), 1), 1.0);
        let (diff, t) = paired(&at(&good), &at(&bad));
        assert!(diff < 0.0 && t <= -2.0, "假考生要考壞：{diff} {t}");
        // 只拿來考的題目不學
        let mut some = rows;
        some.iter_mut().for_each(|r| r.skip = true);
        some[0].skip = false;
        assert!(train(&some.iter().collect::<Vec<_>>(), &r, 1, false).1.is_finite());
    }

    #[test]
    fn far_answers_do_not_teach_that_unlike_means_right() {
        // 40 個候選，核心 AI 都排對；一半的題目答案排在 25 名以外（學不到，要跳過）
        let rows: Vec<Row> = (0..80)
            .map(|q| {
                let right = if q % 2 == 0 { 0 } else { 30 + q % 10 };
                let x = (0..40)
                    .map(|i| {
                        let mut v = vec![0.0; N_MIX];
                        (v[5], v[6]) = (1.0 - 0.05 * i as f64, 1.0 / (1.0 + i as f64));
                        v
                    })
                    .collect();
                Row { p: Prepared { docs: (0..40).collect(), x, core: (0..40).map(|i| -f64::from(i)).collect(), own: (0..40).collect(), sure: 0.0 }, pos: vec![right], core: Some(right), word: None, kind: Kind::Old, fold: 0, read: true, skip: false }
            })
            .collect();
        let r = Recipe::default();
        let net = best_of_seeds(&rows.iter().collect::<Vec<_>>(), &r).0;
        assert!(rows.iter().step_by(2).all(|w| place(w, &net, &r) == Some(0)), "核心 AI 排第一的還是第一");
        assert!(rows.iter().skip(1).step_by(2).all(|w| place(w, &net, &r) == w.core), "25 名以外的照核心 AI 排");
    }

    #[test]
    fn a_sure_core_is_left_alone() {
        // 意思指向第 3 個；核心 AI 自己只找到前 6 個，覺得是第 0 個
        let with = |sure: f64| {
            let mut w = row(Kind::People, 3, 0);
            (w.p.sure, w.p.own) = (sure, vec![0, 5, 4, 3, 2, 1]);
            w
        };
        let teach: Vec<Row> = (0..40).map(|i| row(Kind::People, i % 10, 0)).collect();
        let r = Recipe { gate: 0.7, ..Recipe::default() };
        let net = best_of_seeds(&teach.iter().collect::<Vec<_>>(), &r).0;
        assert_eq!(place(&with(0.2), &net, &r), Some(0), "沒把握：看意思");
        assert_eq!(place(&with(0.7), &net, &r), Some(3), "有把握：照核心 AI 的順序");
        assert_eq!(with(0.7).p.order(&net, &r), [0, 5, 4, 3, 2, 1, 6, 7, 8, 9], "照意思加進來的放最後");
        assert_eq!(place(&with(0.7), &net, &Recipe::default()), Some(0), "沒有設門檻就每一題都重排");
        // 輪不到第二層的題目不拿來學
        let sure: Vec<Row> = (0..20).map(|_| with(0.9)).collect();
        let few: Vec<&Row> = teach.iter().chain(&sure).collect();
        assert_eq!(train(&few, &r, 1, false).0.to_text(), train(&teach.iter().collect::<Vec<_>>(), &r, 1, false).0.to_text());
    }

    #[test]
    fn a_mutant_changes_one_place_only() {
        let r = Recipe::default();
        for s in 0..60 {
            let m = mutant(&r, s);
            let changed = [m.dims != r.dims, m.wd != r.wd, m.mask != r.mask, m.gate != r.gate, m.old != r.old];
            assert_eq!(changed.iter().filter(|c| **c).count(), 1, "{m:?}");
            assert!(m.mask.len() >= 3 && m.mask.iter().all(|c| *c < N_MIX));
            assert!(!describe(&r, &m).is_empty() && describe(&r, &m) != "同樣的配方");
        }
        assert_eq!(describe(&r, &r), "同樣的配方");
        assert_eq!(serde_json::from_str::<Recipe>(&serde_json::to_string(&r).unwrap()).unwrap(), r);
        let before: Recipe = serde_json::from_str(r#"{"dims":256,"mask":[0,5,6],"wd":0.01}"#).unwrap();
        assert_eq!((before.gate, before.old), (ALWAYS, 0.5), "以前存的沒有這兩格");
    }

    #[test]
    fn paired_compares_question_by_question() {
        let (a, b) = ([Some(0), Some(5), None, Some(9)], [Some(0), Some(1), Some(2), None]);
        let (d, t) = paired(&a, &b);
        assert!((d - 0.5).abs() < 1e-12 && t > 1.0);
        assert_eq!(paired(&a, &a), (0.0, 0.0));
        assert_eq!(share(&a, 6), 0.5);
    }
}

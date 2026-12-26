//! 白話題（docs/preregistration/reading_loop.md 第 19 節）：請本機的小模型讀書裡的一段，照一般人的說法出兩題，
//! 一題是一整句、一題像在搜尋框打字。書上原句出的題（[`super::index`]）只考得出「記得原文」，考不出「懂意思」。
//!
//! 哪幾段、什麼順序都是固定的（照書的代號和段落編號算），所以停下來再接著出，結果一樣；
//! 同一本書的題目永遠在同一半（A 挑設定、B 決定採不採用）。

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::index::{Index, clean_query, fnv};
use super::text::{fold_str, is_dense, tokens};
use super::{Book, now_text, read_json, write_json};
use crate::coder;

pub const FILE: &str = "library_people.json";
const SEED: &str = "20261224|people";
/// 給模型看的段落最多幾個字
const SHOW: usize = 320;
/// 一段至少幾個字才出題
const MIN_CHARS: usize = 160;
/// 和段落一樣的連續字，中文最多幾個字、英文最多幾個詞（超過就是照抄，不是自己的說法）
const COPY_ZH: usize = 6;
const COPY_EN: usize = 4;
/// 一本書至少有多少比例的段落有知識可以問，才從它出題（小說多半不到一成）
const BOOK_SHARE: f64 = 0.3;
const BOOK_MIN: usize = 20;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PeopleQ {
    pub q: String,
    pub book: String,
    pub passage: u32,
    /// 段落文字的代號：書重讀、段落變了，這一題就不用
    pub text: String,
    /// 0 = A 半，1 = B 半（照書分）
    pub half: u8,
    /// true = 像在搜尋框打字
    pub short: bool,
    /// 第 19 節開始時我（Claude）照一般人的說法寫的；其他是本機小模型出的
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub mine: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct People {
    pub model: String,
    pub updated: String,
    pub items: Vec<PeopleQ>,
    /// 看過的段落（書的代號#第幾段），有沒有留下題目都算
    pub seen: Vec<String>,
}

pub fn load(dir: &Path) -> People {
    read_json(&dir.join(FILE))
}

pub fn half_of(book: &str) -> u8 {
    (fnv(&format!("{SEED}|half|{book}")) % 2) as u8
}

fn text_id(t: &str) -> String {
    format!("{:016x}", fnv(t))
}

/// 這一段像不像「有知識可以問」的內容：不是小說的對話和情節、不是亂碼、不是表格和目錄
pub fn askable(t: &str) -> bool {
    let chars: Vec<char> = t.chars().filter(|c| !c.is_whitespace()).collect();
    let n = chars.len();
    if n < MIN_CHARS {
        return false;
    }
    let share = |f: &dyn Fn(char) -> bool| chars.iter().filter(|c| f(**c)).count() as f64 / n as f64;
    if share(&|c| "“”「」『』\"？！?!".contains(c)) > 0.012 || share(&|c| !c.is_alphabetic()) > 0.25 {
        return false;
    }
    let zh = share(&|c| ('\u{4e00}'..='\u{9fff}').contains(&c));
    let words: Vec<&str> = t.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| !w.is_empty()).collect();
    if zh >= 0.3 {
        // 掃描辨識失敗的亂碼：常用字太少，或夾著很多大寫碎字
        let common = "的一是在不了有和人这中大为上个国我以要他时来用们生到作地于出就分对成会可主发年动同工也能下过子说产种面而方后多定行学法所民得经";
        let z: Vec<char> = fold_str(t).chars().filter(|c| ('\u{4e00}'..='\u{9fff}').contains(c)).collect();
        let folded: HashSet<char> = fold_str(common).chars().collect();
        let usual = z.iter().filter(|c| folded.contains(c)).count() as f64 / z.len().max(1) as f64;
        let caps = words.iter().filter(|w| w.len() > 1 && w.chars().all(|c| c.is_ascii_uppercase())).count();
        return usual >= 0.12 && caps <= 3 && share(&|c| "他她我你妳您俺咱".contains(c)) <= 0.02;
    }
    if zh < 0.05 && words.len() * 3 > n / 3 {
        const TALK: [&str; 12] = ["i", "you", "he", "she", "my", "his", "her", "him", "me", "your", "said", "mr"];
        let talk = words.iter().filter(|w| TALK.contains(&w.to_ascii_lowercase().as_str())).count() as f64 / words.len() as f64;
        let caps = words.iter().filter(|w| w.len() > 1 && w.chars().all(|c| c.is_ascii_uppercase())).count() as f64 / words.len() as f64;
        return talk <= 0.03 && caps <= 0.15;
    }
    // 韓文、日文等
    chars.iter().filter(|c| is_dense(**c)).count() * 2 > n
}

/// 出題的段落，照固定的順序：每本書先一段、再第二段……；A、B 半交錯。整本書多半是小說情節、表格的不出
pub fn plan(books: &[Arc<Book>], per_book: usize) -> Vec<(usize, u32)> {
    let each: Vec<Vec<u32>> = fincial_nn::evolve::par_map(books, |b| {
        let n = b.passages.len();
        let good: Vec<u32> = (0..n as u32).filter(|&p| askable(&b.passages[p as usize].text.get())).collect();
        if n < BOOK_MIN || (good.len() as f64) < BOOK_SHARE * n as f64 {
            return Vec::new();
        }
        let mut ps: Vec<(u64, u32)> = good.into_iter().map(|p| (fnv(&format!("{SEED}|{}|{p}", b.id)), p)).collect();
        ps.sort_unstable();
        ps.into_iter().map(|x| x.1).take(per_book).collect()
    });
    let mut order: Vec<(u64, usize)> = books.iter().enumerate().map(|(i, b)| (fnv(&format!("{SEED}|order|{}", b.id)), i)).collect();
    order.sort_unstable();
    let halves: [Vec<usize>; 2] = [0, 1].map(|h| order.iter().map(|o| o.1).filter(|&i| half_of(&books[i].id) == h).collect());
    let mut out = Vec::new();
    for k in 0..per_book {
        for i in 0..halves[0].len().max(halves[1].len()) {
            for h in &halves {
                if let Some(&b) = h.get(i)
                    && let Some(&p) = each[b].get(k)
                {
                    out.push((b, p));
                }
            }
        }
    }
    out
}

const SYSTEM: &str = "你幫忙替書裡的內容出考題。每次給你一段文字，你要想像一個沒讀過這本書的普通人，他想知道的事答案正好在這段文字裡。\
寫兩行：第一行是他會用平常講話的方式問的一整句；第二行是他會在搜尋框打的幾個字。\
盡量用自己的說法，不要照抄文字裡的詞；問題要單獨看得懂，不可以出現「這段文字」「作者」「文中」「本書」；用這段文字的語言。只寫兩行，不要編號、不要解釋。";

const SHOTS: [(&str, &str); 4] = [
    (
        "皮脂腺受雄性激素的影響，在青春期分泌特別旺盛。過多的皮脂和老廢角質堵塞毛孔，細菌大量繁殖，就會形成粉刺和丘疹。清潔時不宜用力搓揉，以免刺激皮膚。",
        "為什麼國中生臉上特別會長痘痘\n長痘痘 洗臉",
    ),
    (
        "The vector stores its elements contiguously. When the length exceeds the capacity, a larger buffer is allocated and all existing elements are copied into it, so reserving space in advance avoids repeated reallocation.",
        "why does adding lots of items to a list sometimes get slow\navoid copying when a list grows",
    ),
    (
        "唐代實行均田制，按人口授予農民土地，租庸調制以此為基礎。安史之亂以後土地兼併嚴重，國家掌握的人口大減，舊的稅制難以維持，楊炎於是改行兩稅法，按田產和財產徵稅。",
        "唐朝後來為什麼要換一種方式收稅\n楊炎 改革 稅",
    ),
    (
        "投资者在买入之前应当先设定能够承受的最大亏损，一旦价格跌破该水平便立即卖出。这样即使判断错误，损失也被限制在可控范围之内，不至于影响后续的操作。",
        "買股票之前為什麼要先想好跌到多少就賣掉\n股票 賠多少要賣",
    ),
];

fn messages(t: &str) -> Vec<serde_json::Value> {
    let mut m = vec![json!({"role": "system", "content": SYSTEM})];
    for (a, b) in SHOTS {
        m.push(json!({"role": "user", "content": a}));
        m.push(json!({"role": "assistant", "content": b}));
    }
    m.push(json!({"role": "user", "content": t}));
    m
}

/// 最長的一段連續相同（中文算字、英文算詞）
fn copied(q: &str, t: &str) -> usize {
    let zh = q.chars().filter(|c| is_dense(*c)).count() * 2 > q.chars().filter(|c| !c.is_whitespace()).count();
    let cut = |s: &str| -> Vec<String> {
        let f = fold_str(s);
        if zh { f.chars().filter(|c| c.is_alphanumeric()).map(String::from).collect() } else { f.split(|c: char| !c.is_alphanumeric()).filter(|w| !w.is_empty()).map(String::from).collect() }
    };
    let (a, b) = (cut(q), cut(t));
    let mut best = 0;
    let mut row = vec![0usize; b.len() + 1];
    for x in &a {
        for j in (0..b.len()).rev() {
            row[j + 1] = if *x == b[j] { row[j] + 1 } else { 0 };
            best = best.max(row[j + 1]);
        }
    }
    if zh { best } else { best * COPY_ZH / COPY_EN }
}

/// 模型的回答整理成題目；不合格的（照抄、看不懂、太短太長）不要
pub fn clean(reply: &str, t: &str) -> Vec<(String, bool)> {
    const BAD: [&str; 22] = [
        "文字", "作者", "文中", "本書", "本书", "這段", "这段", "本文", "上述", "以上", "该", "該", "这个", "這個", "这本", "這本", "passage", "author", "the text", "this book", "略", "問題",
    ];
    let mut out: Vec<(String, bool)> = Vec::new();
    for (i, l) in reply.lines().map(str::trim).filter(|l| !l.is_empty()).take(2).enumerate() {
        let l = l.trim_start_matches(|c: char| c.is_numeric() || ".、)）:：-・* ".contains(c)).trim_end_matches(['?', '？', '。', ' ']).trim();
        let n = l.chars().count();
        let low = l.to_lowercase();
        if !(4..=90).contains(&n) || BAD.iter().any(|b| low.contains(b)) || copied(l, t) > COPY_ZH || out.iter().any(|o| o.0 == l) {
            continue;
        }
        let toks: HashSet<String> = tokens(&clean_query(l)).into_iter().collect();
        if toks.len() < 2 {
            continue;
        }
        out.push((l.to_string(), i == 1));
    }
    out
}

/// 加進我照一般人說法寫的題目（一行一題：q、book、passage）；已經有的、段落找不到的不加。回傳加了幾題
pub fn add_mine(dir: &Path, books: &[Arc<Book>], lines: &str) -> Result<usize> {
    let mut p = load(dir);
    let at: HashMap<&str, &Arc<Book>> = books.iter().map(|b| (b.id.as_str(), b)).collect();
    let mut n = 0;
    for l in lines.lines().filter(|l| !l.trim().is_empty()) {
        let v: serde_json::Value = serde_json::from_str(l)?;
        let (q, book, passage) = (v["q"].as_str().unwrap_or(""), v["book"].as_str().unwrap_or(""), v["passage"].as_u64().unwrap_or(0) as u32);
        let Some(t) = at.get(book).and_then(|b| b.passages.get(passage as usize)) else { continue };
        if q.is_empty() || p.items.iter().any(|x| x.q == q && x.book == book && x.passage == passage) {
            continue;
        }
        let short = !clean_query(q).contains(char::is_whitespace) && q.chars().count() <= 8;
        p.items.push(PeopleQ { q: q.into(), book: book.into(), passage, text: text_id(&t.text.get()), half: half_of(book), short, mine: true });
        n += 1;
    }
    write_json(&dir.join(FILE), &p, false)?;
    Ok(n)
}

/// 把另一份題目合進來：同一句、同一段的不重複加；看過的段落也合起來。回傳加了幾題
pub fn merge(dir: &Path, other: People) -> Result<usize> {
    let mut p = load(dir);
    let key = |x: &PeopleQ| (x.q.clone(), x.book.clone(), x.passage);
    let mut have: HashSet<(String, String, u32)> = p.items.iter().map(key).collect();
    let before = p.items.len();
    p.items.extend(other.items.into_iter().filter(|x| have.insert(key(x))));
    let mut seen: HashSet<String> = p.seen.iter().cloned().collect();
    p.seen.extend(other.seen.into_iter().filter(|x| seen.insert(x.clone())));
    if p.model.is_empty() {
        p.model = other.model;
    }
    p.updated = now_text();
    write_json(&dir.join(FILE), &p, false)?;
    Ok(p.items.len() - before)
}

/// 段落沒有變的題目：（題目、書庫的哪一段）
pub fn usable<'a>(p: &'a People, ix: &Index, books: &[Arc<Book>]) -> Vec<(&'a PeopleQ, u32)> {
    let at: HashMap<&str, &Arc<Book>> = books.iter().map(|b| (b.id.as_str(), b)).collect();
    p.items
        .iter()
        .filter_map(|q| {
            let text = at.get(q.book.as_str())?.passages.get(q.passage as usize)?.text.get();
            (text_id(&text) == q.text).then_some((q, ix.doc_of(&q.book, q.passage)?))
        })
        .collect()
}

/// 接著出題，最多花 `budget`；每 20 段存一次。傳回（看了幾段, 留下幾題）
pub fn generate(dir: &Path, books: &[Arc<Book>], model: &str, per_book: usize, budget: Duration, mut say: impl FnMut(&str)) -> Result<(usize, usize)> {
    let t0 = std::time::Instant::now();
    let mut p = load(dir);
    p.model = model.to_string();
    let seen: HashSet<String> = p.seen.iter().cloned().collect();
    let todo: Vec<(usize, u32)> = plan(books, per_book).into_iter().filter(|(b, i)| !seen.contains(&format!("{}#{i}", books[*b].id))).collect();
    say(&format!("還有 {} 段要出題", todo.len()));
    let (mut looked, mut kept) = (0, 0);
    for (b, i) in todo {
        if t0.elapsed() >= budget {
            break;
        }
        let book = &books[b];
        let full = book.passages[i as usize].text.get();
        let show: String = full.split_whitespace().collect::<Vec<_>>().join(" ").chars().take(SHOW).collect();
        let r = coder::chat(model, &messages(&show), Duration::from_secs(120))?;
        for (q, short) in clean(&r.text, &full) {
            p.items.push(PeopleQ { q, book: book.id.clone(), passage: i, text: text_id(&full), half: half_of(&book.id), short, mine: false });
            kept += 1;
        }
        p.seen.push(format!("{}#{i}", book.id));
        looked += 1;
        if looked % 20 == 0 {
            p.updated = now_text();
            write_json(&dir.join(FILE), &p, false)?;
            say(&format!("看了 {looked} 段、留下 {kept} 題，{:.0} 秒", t0.elapsed().as_secs_f64()));
        }
    }
    p.updated = now_text();
    write_json(&dir.join(FILE), &p, false)?;
    Ok((looked, kept))
}

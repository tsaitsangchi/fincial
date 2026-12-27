//! 懂意思（docs/preregistration/reading_loop.md 第 19 節，2026-12-24）：請一個讀過很多書的小模型（老師）先把書讀過一遍，
//! 每一段的意思留成 768 個小整數放在硬碟；問問題時，老師只看問題那一句話，就找得到「用字不同、意思一樣」的段落。
//!
//! 省資源的地方（2026-12-24 使用者：「用最少的資源變得更 smart」）：
//! - 一段只讀一次，之後不用再算；書沒變就不重讀。檔案用到才讀進來，平常不佔記憶體。
//! - 老師（[`MODEL`]，338 MB，在本機、免費）只有在讀新書、或有人問問題時才開，用完就關。
//! - 老師開不起來、還沒讀過的書，照原本的核心 AI 找，不會變差。

use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail, ensure};
use fincial_nn::Mlp;
use fincial_nn::evolve::QForm;
use serde::{Deserialize, Serialize};

use super::index::{Index, Retriever, Scratch, clean_query, fnv, query_tokens};
use super::mindfit::{Recipe, pick};
use super::rerank::{COVERED, QueryCtx, Reranker, candidates, features, q_form};
use super::spill::Mapped;
use super::{Book, read_json, spill, write_json};
use crate::coder::{self, Ollama};

/// 放在 data 底下的資料夾、檔名
pub const DIR: &str = "library_mind";
const VECTORS: &str = "vectors.bin";
pub(super) const STATE: &str = "mind.json";
/// 老師：Google 的 EmbeddingGemma（3 億個數字，壓成 8 位元），看得懂一百多種語言
pub const MODEL: &str = "embeddinggemma:300m-qat-q8_0";
/// 一段幾個小整數
pub const DIM: usize = 768;
/// 一筆：書的代號（8）、第幾段（4）、讀的內容的代號（8）、意思
const HEAD: usize = 20;
const REC: usize = HEAD + DIM;
/// 附在前面的書名、章節最多幾個字；內文最多幾個字
const TITLE_CHARS: usize = 60;
const TEXT_CHARS: usize = 1000;
/// 一次給老師幾段：網站問的問題要等這一批讀完。4 段只多等 1 秒，32 段要等 16 秒，讀書的速度只差一成
/// （2026-12-26 量：2 / 4 / 8 / 32 段每秒讀 1.50 / 1.69 / 1.85 / 1.88 段，問一題等 0.6 / 1.1 / 3.0 / 15.7 秒）
const BATCH: usize = 4;
/// 老師最多用幾個執行緒（電腦還有別的事要做）：在 6 核心的 i5-10500 上，4 個比 6 個每段少用兩成 CPU，只慢兩成
/// （2026-12-26 量：3 / 4 / 6 / 8 / 12 個每秒 1.60 / 1.85 / 2.26 / 2.55 / 1.27 段，每段 1.80 / 2.01 / 2.49 / 2.88 / 9.05 秒 CPU）
const HANDS: usize = 4;
/// 用意思多找幾段進來當候選
pub const EXTRA: usize = 60;
/// 開老師至少要剩多少記憶體；閒置多久就關
const NEED_MB: u64 = 1200;
const IDLE: Duration = Duration::from_secs(180);
/// 第二層網路看幾個數字、各是什麼
pub const N_MIX: usize = 15;
pub const CLUES: [&str; N_MIX] = [
    "意思有多像", "和最像的差多少", "在意思裡排第幾", "讀過沒有", "最像的有多像", "核心 AI 給幾分", "核心 AI 排第幾", "字對上多少", "旁邊的段落像不像",
    "在問「X 是什麼」", "核心 AI 覺得是它的機會", "核心 AI 有多確定", "問題很短", "對上問題裡幾成的字", "對上最多的那一段有幾成",
];

fn cut(s: &str, n: usize) -> &str {
    s.char_indices().nth(n).map_or(s, |(i, _)| &s[..i])
}

/// 給老師讀的內容：書名、章節也附上（同一段話在不同的書裡意思不一樣）
pub fn passage_prompt(b: &Book, passage: usize) -> String {
    let p = &b.passages[passage];
    let ch = b.chapters.get(p.ch as usize).map_or("", |c| cut(&c.title, TITLE_CHARS));
    format!("title: {}{}{ch} | text: {}", cut(&b.title, TITLE_CHARS), if ch.is_empty() { "" } else { "：" }, cut(&p.text.get(), TEXT_CHARS))
}

fn query_prompt(q: &str) -> String {
    format!("task: search result | query: {q}")
}

/// 縮成小整數：最大的那個是 127
fn small(v: &[f32]) -> Vec<i8> {
    let m = v.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    v.iter().map(|x| if m > 0.0 { (x / m * 127.0).round() as i8 } else { 0 }).collect()
}

fn bytes_of(v: &[i8]) -> Vec<u8> {
    v.iter().map(|x| x.cast_unsigned()).collect()
}

fn dot(a: &[u8], b: &[i8]) -> i32 {
    a.iter().zip(b).map(|(x, y)| i32::from(x.cast_signed()) * i32::from(*y)).sum()
}

fn long(a: &[u8]) -> f32 {
    (a.iter().map(|x| i32::from(x.cast_signed()).pow(2)).sum::<i32>() as f32).sqrt()
}

// ---------------------------------------------------------------- 哪些書先讀

/// 這一段是不是在講投資（至少三個相關的詞）
pub fn about_investing(t: &str) -> bool {
    const ZH: [&str; 60] = [
        "股票", "股市", "股價", "股价", "投資", "投资", "交易", "基金", "期貨", "期货", "期權", "期权", "選擇權", "证券", "證券", "融資", "融资", "市盈", "本益", "估值", "財報", "财报", "均線", "均线", "K線", "K线", "套利",
        "對沖", "对冲", "波動率", "波动率", "利率", "通膨", "通胀", "債券", "债券", "經濟", "经济", "市場", "市场", "資產", "资产", "報酬", "收益", "風險", "风险", "主力", "散戶", "散户", "止損", "止损", "停損", "大盤", "大盘",
        "牛市", "熊市", "股利", "殖利率", "技術分析", "技术分析",
    ];
    const EN: [&str; 22] = [
        "stock", "equity", "equities", "option", "futures", "volatility", "portfolio", "invest", "trading", "trader", "market", "hedge", "dividend", "earnings", "bond", "interest rate", "inflation", "valuation", "arbitrage", "broker",
        "price", "candlestick",
    ];
    let low = t.to_lowercase();
    let mut n = 0;
    for w in ZH.iter().chain(&EN) {
        n += low.matches(&w.to_lowercase()).take(3 - n).count();
        if n >= 3 {
            return true;
        }
    }
    false
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct State {
    pub model: String,
    pub updated: String,
    /// 每一本：（段數、講投資的段數）；決定先讀哪一本
    pub books: HashMap<String, (usize, usize)>,
    /// 第二層網路（過了考試才有）和考試的成績
    #[serde(default)]
    pub net: String,
    #[serde(default)]
    pub exam: String,
    /// 第二層的配方、第幾代、什麼時候換上的
    #[serde(default)]
    pub recipe: Recipe,
    #[serde(default)]
    pub generation: u32,
    #[serde(default)]
    pub adopted_at: String,
    /// 最近一次挑戰的結果（換或不換；頁面用）
    #[serde(default)]
    pub last: String,
}

fn folder(dir: &Path) -> PathBuf {
    dir.join(DIR)
}

pub fn state(dir: &Path) -> State {
    read_json(&folder(dir).join(STATE))
}

/// 給頁面看的：老師讀過幾段、第二層上線了沒有
pub fn page(dir: &Path) -> serde_json::Value {
    let st = state(dir);
    let read = fs::metadata(folder(dir).join(VECTORS)).map_or(0, |m| m.len() as usize / REC);
    serde_json::json!({"read": read, "on": !st.net.is_empty(), "generation": st.generation, "exam": st.exam, "updated": st.updated, "adopted_at": st.adopted_at, "last": st.last, "teacher": MODEL})
}

pub fn save_state(dir: &Path, s: &State) -> Result<()> {
    fs::create_dir_all(folder(dir))?;
    write_json(&folder(dir).join(STATE), s, false)
}

/// 讀的順序：講投資的比例高的先（一成以下的最後）
fn order(books: &[Arc<Book>], share: &HashMap<String, (usize, usize)>) -> Vec<usize> {
    let of = |b: &Book| share.get(&b.id).map_or(0.0, |(n, f)| *f as f64 / (*n).max(1) as f64);
    let mut v: Vec<usize> = (0..books.len()).filter(|&i| !books[i].passages.is_empty()).collect();
    v.sort_by(|&a, &b| of(&books[b]).total_cmp(&of(&books[a])).then_with(|| books[a].id.cmp(&books[b].id)));
    v
}

// ---------------------------------------------------------------- 老師

struct Running {
    server: Ollama,
    last: Instant,
}

static TEACHER: Mutex<Option<Running>> = Mutex::new(None);
/// 開不起來的時候，這麼久以內不再試
static RESTING: Mutex<Option<Instant>> = Mutex::new(None);
const REST: Duration = Duration::from_secs(600);

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// 開著就用；沒開就自己開，閒置 [`IDLE`] 就關（別人開的不關）
fn wake() -> Result<()> {
    if Ollama::up() {
        if let Some(r) = lock(&TEACHER).as_mut() {
            r.last = Instant::now();
        }
        return Ok(());
    }
    let mut t = lock(&TEACHER);
    let server = Ollama::ensure(NEED_MB)?;
    let mine = server.started_here();
    *t = mine.then(|| Running { server, last: Instant::now() });
    drop(t);
    if mine {
        std::thread::spawn(|| {
            loop {
                std::thread::sleep(Duration::from_secs(20));
                let mut t = lock(&TEACHER);
                match t.as_mut() {
                    Some(r) if r.last.elapsed() >= IDLE => {
                        r.server.stop();
                        *t = None;
                        return;
                    }
                    Some(_) => {}
                    None => return,
                }
            }
        });
    }
    Ok(())
}

/// 現在就關掉自己開的老師（每晚讀完書用）
pub fn dismiss() {
    if let Some(mut r) = lock(&TEACHER).take() {
        r.server.stop();
    }
}

fn embed(texts: &[String], timeout: Duration) -> Result<Vec<Vec<f32>>> {
    // 讀書和回答問題要用一樣多，不然模型會重新載入
    let threads = HANDS.min(std::thread::available_parallelism().map_or(1, usize::from).div_ceil(2));
    let v = coder::embed(MODEL, texts, "3m", threads, timeout)?;
    ensure!(v.len() == texts.len() && v.iter().all(|v| v.len() == DIM), "老師回答的格式不對");
    Ok(v)
}

/// 剛問過的那一題：找段落算一次，看「這一段和問題有沒有關係」再用同一份
static LAST: Mutex<Option<(String, Vec<i8>)>> = Mutex::new(None);

/// 問題的意思；老師開不起來就是 None（照原本的找法）
pub fn ask(q: &str) -> Option<Vec<i8>> {
    if let Some((_, v)) = lock(&LAST).as_ref().filter(|x| x.0 == q) {
        return Some(v.clone());
    }
    if lock(&RESTING).is_some_and(|t| t.elapsed() < REST) {
        return None;
    }
    let one = || -> Result<Vec<i8>> {
        wake()?;
        if !coder::has_model(MODEL)? {
            bail!("沒有安裝 {MODEL}");
        }
        Ok(small(&embed(&[query_prompt(cut(q, TEXT_CHARS))], Duration::from_secs(20))?[0]))
    };
    match one() {
        Ok(v) => {
            *lock(&LAST) = Some((q.to_string(), v.clone()));
            Some(v)
        }
        Err(_) => {
            *lock(&RESTING) = Some(Instant::now());
            None
        }
    }
}

/// 很多題一次問（考試用），照問題的順序
pub fn ask_many(qs: &[String]) -> Result<Vec<Vec<i8>>> {
    wake()?;
    let mut out = Vec::with_capacity(qs.len());
    for part in qs.chunks(64) {
        out.extend(embed(&part.iter().map(|q| query_prompt(cut(q, TEXT_CHARS))).collect::<Vec<_>>(), Duration::from_secs(600))?.iter().map(|v| small(v)));
    }
    Ok(out)
}

// ---------------------------------------------------------------- 讀書

/// 讀過的：（書、第幾段）→ 內容的代號
fn already(path: &Path) -> Result<HashMap<(u64, u32), u64>> {
    let mut out = HashMap::new();
    let Ok(mut f) = File::open(path) else { return Ok(out) };
    let mut rec = [0u8; REC];
    let mut r = std::io::BufReader::with_capacity(1 << 20, &mut f);
    while r.read_exact(&mut rec).is_ok() {
        let (b, p, t) = head(&rec);
        out.insert((b, p), t);
    }
    Ok(out)
}

fn head(rec: &[u8]) -> (u64, u32, u64) {
    let u = |a: usize| u64::from_le_bytes(rec[a..a + 8].try_into().expect("8 個位元組"));
    (u(0), u32::from_le_bytes(rec[8..12].try_into().expect("4 個位元組")), u(12))
}

/// 接在檔案後面寫（上次寫到一半的那一筆先去掉）
struct Ink(File);

impl Ink {
    fn open(path: &Path) -> Result<Self> {
        fs::create_dir_all(path.parent().context("資料夾")?)?;
        let f = OpenOptions::new().create(true).append(true).open(path)?;
        let len = f.metadata()?.len();
        f.set_len(len - len % REC as u64)?;
        Ok(Self(f))
    }

    fn put(&mut self, book: u64, passage: u32, text: u64, v: &[u8]) -> Result<()> {
        ensure!(v.len() == DIM, "長度不對");
        let mut rec = Vec::with_capacity(REC);
        rec.extend_from_slice(&book.to_le_bytes());
        rec.extend_from_slice(&passage.to_le_bytes());
        rec.extend_from_slice(&text.to_le_bytes());
        rec.extend_from_slice(v);
        Ok(self.0.write_all(&rec)?)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Progress {
    /// 這次讀了幾段、一共讀好幾段、和投資有關的書（一成以上）總共幾段、其中讀好幾段
    pub now: usize,
    pub all: usize,
    pub need: usize,
    pub ready: usize,
}

/// 讀書：照順序讀還沒讀過的，到 `until` 就停（下次接著讀）；`share` 以上的書才讀
pub fn read(dir: &Path, books: &[Arc<Book>], share: f64, until: Instant, now: &str, mut say: impl FnMut(&str)) -> Result<Progress> {
    let path = folder(dir).join(VECTORS);
    let mut st = state(dir);
    st.books.retain(|id, _| books.iter().any(|b| b.id == *id));
    for b in books {
        if st.books.get(&b.id).is_none_or(|x| x.0 != b.passages.len()) {
            st.books.insert(b.id.clone(), (b.passages.len(), b.passages.iter().filter(|p| about_investing(&p.text.get())).count()));
        }
    }
    let mut have = already(&path)?;
    let mut ink = Ink::open(&path)?;
    let mut got = Progress::default();
    let rate = |b: &Book| st.books.get(&b.id).map_or(0.0, |(n, f)| *f as f64 / (*n).max(1) as f64);
    for i in order(books, &st.books) {
        let b = &books[i];
        if rate(b) < share || Instant::now() >= until {
            break;
        }
        let id = fnv(&b.id);
        let mut todo: Vec<(u32, u64, String)> = (0..b.passages.len())
            .filter_map(|p| {
                let t = passage_prompt(b, p);
                let h = fnv(&t);
                let p = u32::try_from(p).ok()?;
                (have.get(&(id, p)) != Some(&h)).then_some((p, h, t))
            })
            .collect();
        // 差不多長的一起讀比較快
        todo.sort_by_key(|x| x.2.len());
        for part in todo.chunks(BATCH) {
            if Instant::now() >= until {
                break;
            }
            let texts: Vec<String> = part.iter().map(|x| x.2.clone()).collect();
            let one = || wake().and_then(|()| embed(&texts, Duration::from_secs(900)));
            // 網站開的老師閒置三分鐘會被網站關掉：再開一次接著讀
            let v = one().or_else(|_| one())?;
            for ((p, h, _), v) in part.iter().zip(&v) {
                ink.put(id, *p, *h, &bytes_of(&small(v)))?;
                have.insert((id, *p), *h);
                got.now += 1;
            }
            if got.now % 1280 == 0 {
                say(&format!("讀了 {} 段", got.now));
            }
        }
    }
    let count = |b: &Book| (0..b.passages.len()).filter(|p| have.contains_key(&(fnv(&b.id), u32::try_from(*p).unwrap_or(u32::MAX)))).count();
    got.all = books.iter().map(|b| count(b)).sum();
    for b in books.iter().filter(|b| rate(b) >= 0.1) {
        got.need += b.passages.len();
        got.ready += count(b);
    }
    // 讀完才存一次：網站看到這個檔變了，就用新讀的
    if got.now > 0 || st.updated.is_empty() {
        let mut new = state(dir);
        (new.model, new.updated, new.books) = (MODEL.into(), now.into(), st.books);
        save_state(dir, &new)?;
    }
    Ok(got)
}

/// 讀書、換上第二層都要先拿到的鎖（同一時間只有一個在寫）；別人拿著就是 None
pub fn hold(dir: &Path) -> Result<Option<File>> {
    fs::create_dir_all(folder(dir))?;
    let door = File::create(folder(dir).join("reading.lock"))?;
    Ok(door.try_lock().is_ok().then_some(door))
}

/// 每晚更新以後（`fincial library mind`）：老師接著讀還沒讀過的段落，再從讀過的投資書出幾題白話題（第 20 節第 7 條），
/// 做完就把自己開的關掉。沒裝老師、記憶體不夠、別人在讀，都只是今晚不讀。回傳這次讀了幾段、一句話
pub fn night(dir: &Path, books: &[Arc<Book>], reading: Duration, asking: Duration, now: &str, mut say: impl FnMut(&str)) -> Result<(usize, String)> {
    let Some(_door) = hold(dir)? else { return Ok((0, "老師正在讀，這次不用再開".into())) };
    if let Err(e) = wake() {
        return Ok((0, format!("老師開不起來，今晚不讀（{e:#}）")));
    }
    if !coder::has_model(MODEL)? {
        dismiss();
        return Ok((0, format!("沒有安裝老師（{MODEL}），不讀")));
    }
    let got = read(dir, books, 0.0, Instant::now() + reading, now, &mut say);
    let mut text = match &got {
        Ok(p) => format!("老師讀了 {} 段；講投資的 {} 段讀好 {} 段（{:.0}%），全部讀好 {} 段", p.now, p.need, p.ready, 100.0 * p.ready as f64 / p.need.max(1) as f64, p.all),
        Err(e) => format!("老師讀到一半停了（{e:#}）"),
    };
    if !asking.is_zero() && coder::has_model(ASKER).unwrap_or(false) {
        let share = state(dir).books;
        let some: Vec<Arc<Book>> = books.iter().filter(|b| share.get(&b.id).is_some_and(|(n, f)| f * 10 >= *n)).cloned().collect();
        match super::people::generate(dir, &some, ASKER, PER_BOOK, asking, &mut say) {
            Ok((seen, kept)) => text.push_str(&format!("；看了 {seen} 段、出了 {kept} 題白話題")),
            Err(e) => text.push_str(&format!("；出題沒做完（{e:#}）")),
        }
    }
    dismiss();
    got.map(|p| (p.now, text))
}

/// 出白話題的小模型；一本書最多出幾段
const ASKER: &str = "qwen2.5:3b";
const PER_BOOK: usize = 60;

/// 開發時先讀好的檔案（一筆：內容的代號 8 個位元組、意思）放進來；回傳放了幾段
pub fn import(dir: &Path, books: &[Arc<Book>], from: &Path) -> Result<usize> {
    let raw = fs::read(from).with_context(|| format!("讀不到 {}", from.display()))?;
    let at: HashMap<u64, &[u8]> = raw.chunks_exact(8 + DIM).map(|r| (u64::from_le_bytes(r[..8].try_into().expect("8 個位元組")), &r[8..])).collect();
    let path = folder(dir).join(VECTORS);
    let have = already(&path)?;
    let mut ink = Ink::open(&path)?;
    let mut n = 0;
    for b in books {
        let id = fnv(&b.id);
        for p in 0..b.passages.len() {
            let (h, k) = (fnv(&passage_prompt(b, p)), u32::try_from(p)?);
            if let (true, Some(v)) = (have.get(&(id, k)) != Some(&h), at.get(&h)) {
                ink.put(id, k, h, v)?;
                n += 1;
            }
        }
    }
    Ok(n)
}

// ---------------------------------------------------------------- 找

/// 讀過的每一段的意思（在檔案裡，用到才讀）
pub struct Mind {
    map: Mapped,
    /// 找的時候用前面幾個數字
    dims: usize,
    /// 第幾筆是書庫的哪一段；和它的長度
    rows: Vec<(u32, u32)>,
    norm: Vec<f32>,
    /// 書庫的哪一段 → `rows` 的第幾個
    at: HashMap<u32, u32>,
    /// 過了考試的第二層網路、它的配方
    pub net: Option<Mlp>,
    pub recipe: Recipe,
}

impl Mind {
    /// 沒讀過任何書是 None
    pub fn open(dir: &Path, ix: &Index, books: &[Arc<Book>]) -> Option<Self> {
        let r = state(dir).recipe;
        Self::open_with(dir, ix, books, if (1..=DIM).contains(&r.dims) { r.dims } else { DIM })
    }

    /// 只用前面 `dims` 個數字（開發時比較用）
    pub fn open_with(dir: &Path, ix: &Index, books: &[Arc<Book>], dims: usize) -> Option<Self> {
        let map = spill::map_path(&folder(dir).join(VECTORS)).ok()?;
        let of: HashMap<u64, usize> = books.iter().enumerate().map(|(i, b)| (fnv(&b.id), i)).collect();
        // 書重讀過、段落變了的不用：每本看頭尾兩段的內容代號對不對
        let mut same: HashMap<u64, bool> = HashMap::new();
        let mut rows: HashMap<u32, u32> = HashMap::new();
        for (r, rec) in map.chunks_exact(REC).enumerate() {
            let (b, p, h) = head(rec);
            let Some(&bi) = of.get(&b) else { continue };
            let book = &books[bi];
            if p as usize >= book.passages.len() {
                continue;
            }
            if p == 0 || p as usize + 1 == book.passages.len() {
                let ok = fnv(&passage_prompt(book, p as usize)) == h;
                let e = same.entry(b).or_insert(true);
                // 後面的那一筆比較新：對得上就算數
                *e = if p == 0 { ok } else { *e && ok };
            }
            if let Some(d) = ix.doc_of(&book.id, p) {
                rows.insert(d, u32::try_from(r).ok()?);
            }
        }
        let mut rows: Vec<(u32, u32)> = rows.into_iter().filter(|(_, r)| same.get(&head(&map[*r as usize * REC..]).0).copied().unwrap_or(true)).map(|(d, r)| (r, d)).collect();
        rows.sort_unstable();
        if rows.is_empty() {
            return None;
        }
        let norm = rows.iter().map(|(r, _)| long(&map[*r as usize * REC + HEAD..][..dims])).collect();
        let at = rows.iter().enumerate().map(|(k, (_, d))| (*d, k as u32)).collect();
        let st = state(dir);
        let recipe = st.recipe;
        let ok = recipe.mask.iter().all(|i| *i < N_MIX);
        let net = Some(st.net).filter(|t| !t.is_empty() && ok).and_then(|t| Mlp::from_text(&t)).filter(|n| n.n_in() == recipe.mask.len() && n.n_out() == 1);
        Some(Self { map, dims, rows, norm, at, net, recipe })
    }

    fn slice(&self, row: u32) -> &[u8] {
        &self.map[row as usize * REC + HEAD..][..self.dims]
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    /// 這一段和問題的意思有多像（沒讀過是 None）
    pub fn like(&self, q: &[i8], d: u32) -> Option<f64> {
        let k = *self.at.get(&d)? as usize;
        let q = &q[..self.dims];
        let n = self.norm[k] * long(&bytes_of(q));
        Some(if n > 0.0 { f64::from(dot(self.slice(self.rows[k].0), q) as f32 / n) } else { 0.0 })
    }

    /// 意思最像的 `k` 段
    pub fn top(&self, q: &[i8], k: usize) -> Vec<(u32, f64)> {
        let q = &q[..self.dims];
        let len = long(&bytes_of(q)).max(1.0);
        let mut v: Vec<(f32, u32)> = self.rows.iter().zip(&self.norm).map(|((r, d), n)| (dot(self.slice(*r), q) as f32 / (n.max(1.0) * len), *d)).collect();
        let k = k.min(v.len());
        if k == 0 {
            return Vec::new();
        }
        let by = |a: &(f32, u32), b: &(f32, u32)| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1));
        v.select_nth_unstable_by(k - 1, by);
        v.truncate(k);
        v.sort_by(by);
        v.into_iter().map(|(s, d)| (d, f64::from(s))).collect()
    }
}

/// 一題的候選和每個候選的 [`N_MIX`] 個數字
#[derive(Default)]
pub struct Prepared {
    pub docs: Vec<u32>,
    pub x: Vec<Vec<f64>>,
    /// 原本核心 AI 的分數（沒有意思可以用的時候照它排）
    pub core: Vec<f64>,
    /// 核心 AI 自己找到的（照它自己的順序）；其他的是照意思加進來的
    pub own: Vec<usize>,
    /// 核心 AI 有多確定：只看它自己找到的，給第一名的機率
    pub sure: f64,
}

/// 核心 AI 自己找到的候選和分數
fn alone(base: &Reranker, q: &str, scratch: &mut Scratch) -> (Vec<(u32, f64)>, Vec<f64>) {
    let cands = candidates(&base.base, q, &base.core.genome, scratch);
    let core = match cands.len() {
        0 => Vec::new(),
        _ => base.core.scores(&features(base.base.index, base.books, &QueryCtx::new(q, base.base.groups), &cands)),
    };
    (cands, core)
}

/// 分數換成機率以後，第一名分到多少（沒有候選是 0）
fn certain(core: &[f64]) -> f64 {
    let top = core.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if core.is_empty() { 0.0 } else { 1.0 / core.iter().map(|c| (c - top).exp()).sum::<f64>() }
}

/// 分數由高到低的順序（一樣高照原本的順序）
fn best_first(s: &[f64]) -> Vec<usize> {
    let mut o: Vec<usize> = (0..s.len()).collect();
    o.sort_by(|a, b| s[*b].total_cmp(&s[*a]).then(a.cmp(b)));
    o
}

/// 第二層只挑「意思」或「核心 AI」排在前 25 名的候選（第 3、第 7 個線索是 1 ÷ 名次）；其他的照核心 AI 排在後面。
/// 學的時候也只看這些：不然「排很後面的那一個」一定是答案，會學成「越不像越對」（2026-12-24 就是這樣學壞的）
const NEAR: f64 = 1.0 / 25.0;

pub fn near(x: &[f64]) -> bool {
    x[2] >= NEAR || x[6] >= NEAR
}

impl Prepared {
    /// 照第二層的分數排好：第幾個候選。核心 AI 很有把握的（配方的 `gate`）和沒有第二層時一樣，照意思加進來的放最後
    pub fn order(&self, net: &Mlp, r: &Recipe) -> Vec<usize> {
        if self.sure >= r.gate {
            // 照意思加進來的都接在自己找到的後面
            return self.own.iter().copied().chain(self.own.len()..self.x.len()).collect();
        }
        let (mut front, mut back): (Vec<usize>, Vec<usize>) = (0..self.x.len()).partition(|i| near(&self.x[*i]));
        let s = fincial_nn::scores(net, &front.iter().map(|i| pick(&self.x[*i], &r.mask)).collect::<Vec<_>>());
        let of: HashMap<usize, f64> = front.iter().copied().zip(s).collect();
        front.sort_by(|a, b| of[b].total_cmp(&of[a]).then(a.cmp(b)));
        back.sort_by(|a, b| self.core[*b].total_cmp(&self.core[*a]).then(a.cmp(b)));
        front.extend(back);
        front
    }
}

/// 候選＝原本找到的 ∪ 意思最像的 [`EXTRA`] 段；第二層看：意思像不像、在意思裡排第幾、原本的核心 AI 給幾分、排第幾、字對上多少
pub fn prepare(base: &Reranker, mind: &Mind, q: &str, v: &[i8], scratch: &mut Scratch) -> Prepared {
    let ix = base.base.index;
    let (mut cands, mine) = alone(base, q, scratch);
    let (own, certainty) = (best_first(&mine), certain(&mine));
    let near = mind.top(v, EXTRA);
    let qt = query_tokens(q, base.base.groups);
    for (d, _) in &near {
        if !cands.iter().any(|c| c.0 == *d) {
            cands.push((*d, ix.doc_parts3(&qt, base.base.params, *d).0));
        }
    }
    let docs: Vec<u32> = cands.iter().map(|c| c.0).collect();
    if docs.is_empty() {
        return Prepared::default();
    }
    let all = features(ix, base.books, &QueryCtx::new(q, base.base.groups), &cands);
    let core = base.core.scores(&all);
    // 問題裡的字對得上幾成：對得上的該信字，對不上的該信意思
    let covered: Vec<f64> = all.iter().map(|v| v[COVERED]).collect();
    let most = covered.iter().copied().fold(0.0, f64::max);
    let place = |s: &[f64]| -> Vec<usize> {
        let mut p = vec![0; s.len()];
        best_first(s).into_iter().enumerate().for_each(|(k, i)| p[i] = k);
        p
    };
    let n = docs.len() as f64;
    let mean = core.iter().sum::<f64>() / n;
    let sd = (core.iter().map(|c| (c - mean).powi(2)).sum::<f64>() / n).sqrt().max(1e-9);
    let rank = place(&core);
    let word = cands.iter().map(|c| c.1).fold(0.0, f64::max).max(1e-9);
    let sense: HashMap<u32, usize> = near.iter().enumerate().map(|(k, x)| (x.0, k)).collect();
    let best = near.first().map_or(0.0, |x| x.1);
    let def = f64::from(u8::from(q_form(q) == QForm::Def));
    // 核心 AI 覺得每一個是答案的機會、它有多確定（連照意思加進來的一起算）
    let top = core.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = core.iter().map(|c| (c - top).exp()).sum();
    let sure = 1.0 / sum;
    let short = f64::from(u8::from(q_form(q) == QForm::Short));
    let x = (0..docs.len())
        .map(|i| {
            let like = mind.like(v, docs[i]);
            let beside = [docs[i].wrapping_sub(1), docs[i] + 1].iter().any(|d| sense.get(d).is_some_and(|k| *k < 10));
            vec![
                like.unwrap_or(0.0) * 2.0,
                like.map_or(-1.0, |l| ((l - best) * 5.0).max(-1.0)),
                sense.get(&docs[i]).map_or(0.0, |k| 1.0 / (1.0 + *k as f64)),
                f64::from(u8::from(like.is_some())),
                best * 2.0,
                ((core[i] - mean) / sd / 2.0).clamp(-3.0, 3.0),
                1.0 / (1.0 + rank[i] as f64),
                cands[i].1 / word,
                f64::from(u8::from(beside)),
                def,
                (core[i] - top).exp() / sum,
                sure,
                short,
                covered[i],
                most,
            ]
        })
        .collect();
    Prepared { docs, x, core, own, sure: certainty }
}

/// 核心 AI 加上「懂意思」
pub struct Deep<'a> {
    pub base: Reranker<'a>,
    pub mind: &'a Mind,
    pub net: &'a Mlp,
    pub recipe: &'a Recipe,
}

impl Retriever for Deep<'_> {
    fn name(&self) -> String {
        format!("{}＋懂意思", self.base.name())
    }

    fn search(&self, q: &str, k: usize, scratch: &mut Scratch) -> Vec<(u32, f64)> {
        if clean_query(q).is_empty() {
            return self.base.search(q, k, scratch);
        }
        // 核心 AI 很有把握的不動，也就不用叫醒老師
        if self.recipe.gate <= 1.0 {
            let (cands, core) = alone(&self.base, q, scratch);
            if certain(&core) >= self.recipe.gate {
                return best_first(&core).into_iter().take(k).map(|i| (cands[i].0, core[i])).collect();
            }
        }
        let Some(v) = ask(q) else { return self.base.search(q, k, scratch) };
        let p = prepare(&self.base, self.mind, q, &v, scratch);
        // 分數只拿來比前後：第一名 0 分，往後一個一個少
        p.order(self.net, self.recipe).into_iter().take(k).enumerate().map(|(n, i)| (p.docs[i], -(n as f64))).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::super::ptext::PText;
    use super::super::{Chapter, Passage};
    use super::*;

    fn book(id: &str, texts: &[&str]) -> Arc<Book> {
        Arc::new(Book {
            id: id.into(),
            title: "測試用的書".into(),
            chapters: vec![Chapter { title: "第一章".into(), first: 0 }],
            passages: texts.iter().map(|t| Passage { ch: 0, page: 0, text: PText::new(t) }).collect(),
            ..Default::default()
        })
    }

    fn folder_for(name: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("fincial-mind-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    #[test]
    fn prompts_carry_the_title_and_a_fixed_length() {
        let b = book("b1", &[&"漲".repeat(1500)]);
        let p = passage_prompt(&b, 0);
        assert!(p.starts_with("title: 測試用的書：第一章 | text: 漲"));
        assert_eq!(p.chars().filter(|c| *c == '漲').count(), 1000);
        // 和開發時先讀的那份用同樣的代號（FNV-1a）
        assert_eq!(fnv("a"), 0xaf63_dc4c_8601_ec8c);
    }

    #[test]
    fn what_was_read_is_found_again_and_changed_books_are_dropped() {
        let dir = folder_for("find");
        let books = vec![book("b1", &["甲", "乙", "丙"]), book("b2", &["丁", "戊"])];
        let ix = Index::build(&books);
        let unit = |k: usize| -> Vec<f32> { (0..DIM).map(|i| if i % 5 == k { 0.05 } else { 0.001 * k as f32 }).collect() };
        let mut ink = Ink::open(&folder(&dir).join(VECTORS)).unwrap();
        for (bi, b) in books.iter().enumerate() {
            for p in 0..b.passages.len() {
                ink.put(fnv(&b.id), p as u32, fnv(&passage_prompt(b, p)), &bytes_of(&small(&unit(bi * 3 + p)))).unwrap();
            }
        }
        let m = Mind::open(&dir, &ix, &books).unwrap();
        assert_eq!((m.len(), m.net.is_none()), (5, true));
        let q = small(&unit(4));
        let top = m.top(&q, 3);
        assert_eq!(top[0].0, ix.doc_of("b2", 1).unwrap());
        assert!((top[0].1 - 1.0).abs() < 1e-4 && top[1].1 < 0.5);
        assert!((m.like(&q, top[0].0).unwrap() - top[0].1).abs() < 1e-6);
        // 書重讀、段落變了：整本不用，等老師重讀
        let changed = vec![books[0].clone(), book("b2", &["丁", "己"])];
        let m = Mind::open(&dir, &Index::build(&changed), &changed).unwrap();
        assert_eq!(m.len(), 3);
        assert_eq!(already(&folder(&dir).join(VECTORS)).unwrap().len(), 5);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn books_about_investing_come_first() {
        assert!(about_investing("股票的本益比低，投資人喜歡"));
        assert!(about_investing("The option price depends on volatility"));
        assert!(!about_investing("他走進房間，把窗戶關上，沒有說話"));
        let books = vec![book("b1", &["他走進房間"]), book("b2", &["股票的本益比低，投資人喜歡", "天氣很好"]), book("b3", &["股票市場的投資"])];
        let share: HashMap<String, (usize, usize)> = [("b1".into(), (1, 0)), ("b2".into(), (2, 1)), ("b3".into(), (1, 1))].into();
        assert_eq!(order(&books, &share), [2, 1, 0]);
    }
}

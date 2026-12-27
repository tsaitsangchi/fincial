//! 書庫：上傳的資料（任何語言、任何格式）讀進來、理解、自我測驗、規則檢驗，讓大腦變好的閉環。
//!
//! 感知 → 決策 → 行動（事先登記的規則：docs/preregistration/reading_loop.md；說明：docs/LIBRARY.md）：
//! - 感知：上傳 → 讀出文字（[`extract`]）→ 切章節、段落（[`text`]）→ 理解（[`understand`]：重點詞、名詞解釋、
//!   中外文對照、規則句）
//! - 決策：自我測驗（[`index`]：A 半挑設定、B 半決定採不採用）；規則先登記再檢驗一次（[`rules`]）
//! - 行動：採用通過關卡的設定、對照詞、回饋加減分；大腦用書庫回答；每晚重來一次（[`learn`]）
//!
//! 狀態機：每本書 排隊中 → 讀取中 → 已讀／讀不到文字／失敗（[`Status::can`]）；每一輪 量現況 → 提出改變 →
//! B 半關卡 → 採用或不採用 → 記錄（[`Round`]）。全部是規則和數字，不用 AI 模型；之後要加 Burn／Candle 的模型，
//! 從 [`index::Retriever`] 接進來，一樣要過 B 半的關卡。
//!
//! AI 核心（[`rerank`]）：`fincial-nn`，純 Rust、只用標準函式庫的小神經網路。第一個工作是把 BM25 找到的段落重新排序；
//! 每一輪用 A 半重新訓練，B 半要贏 BM25 1 個百分點以上才用（docs/preregistration/reading_loop.md 第 7 節）。

pub mod extract;
pub mod index;
pub mod mind;
pub mod mindfit;
pub mod people;
pub mod postings;
pub mod ptext;
pub mod rules;
pub mod text;
pub mod rerank;
pub mod saved;
pub mod spill;
pub mod understand;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant, SystemTime};

use anyhow::{Context, Result, anyhow, bail};
use chrono::{Local, NaiveDate, NaiveDateTime, Timelike};
use fincial_nn::Mlp;
use fincial_nn::evolve::{self, Genome};
use fincial_storage::SqliteStorage;

use crate::trials;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use index::{Bm25, Boost, Index, Params, Question, QuizScore, Retriever, Scratch};
use rerank::CoreReport;
use understand::{Definition, RuleFound, Term};
pub use ptext::PText;

pub const LIB_DIR: &str = "library";
pub const CATALOG_FILE: &str = "library.json";
pub const LOOP_FILE: &str = "library_loop.json";
pub const RULES_FILE: &str = "library_rules.json";
pub const FEEDBACK_FILE: &str = "brain_feedback.jsonl";
pub const LOG_FILE: &str = "brain_log.jsonl";
pub const PREREG: &str = "docs/preregistration/reading_loop.md";
/// 一個檔最大 16 GB，等於不設限（2026-12-09 使用者「檔案太大也讀」，原本 300 MB）。
/// 網頁版上傳直接寫到磁碟、PDF 交給外部程式一頁一頁讀，都不會把整個檔放進記憶體。
pub const MAX_BYTES: u64 = 16 * 1024 * 1024 * 1024;

/// 檔案大小的說法（300 MB、16 GB）
pub fn size_text(bytes: u64) -> String {
    let mb = bytes / 1024 / 1024;
    if mb >= 1024 && mb.is_multiple_of(1024) { format!("{} GB", mb / 1024) } else { format!("{mb} MB") }
}
/// 少於這麼多字（不算空白）當成讀不到文字（2026-12-09 從 200 改成 30：一頁的筆記、圖片常常不到 200 字）
pub const MIN_CHARS: usize = 30;
/// 關卡（事先登記）：設定要讓 B 半進步 1 個百分點以上、B 半至少 30 題；新的對照詞、回饋加減分讓 B 半退步不到 0.5 個百分點
pub const GATE_SWITCH: f64 = 0.01;
pub const GATE_MIN_B: usize = 30;
pub const GATE_KEEP: f64 = 0.005;
/// 第 10 節：挑戰者換掉現任，B 半一題一題比的 t 值至少要多少
pub const GATE_T: f64 = 2.0;
/// 第 15 節：題目和上一圈一樣（書數、題數都沒變）時，同一份 B 半已經比過，換代要 t ≥ 3
pub const GATE_T_SAME: f64 = 3.0;
/// 第 20 節：假考生最多考幾題 B 半（夠看出它很差就好）；上一代複查至少要幾題新題目；
/// 挑 BM25 設定最多用幾題 A 半（只是挑出來去考 B 半，不用全部）
pub const FAKE_MAX: usize = 4000;
pub const RECHECK_MIN: usize = 300;
pub const GRID_MAX: usize = 5000;
/// 第 18 節第 6 條「到頂」：用現在的考題連續幾圈沒換代、B 半答對率多少以上，自動的一圈就一週最多一次
pub const TOP_ROUNDS: usize = 5;
pub const TOP_B: f64 = 0.97;
/// 第 14 節「不能顧此失彼」：B 半題數至少這麼多的題型，各自一題一題比；挑戰者比現任差、而且 t ≤ −[`GATE_T`] 就不換
pub const GATE_KIND_MIN: usize = 300;

// ---------------------------------------------------------------- 狀態機

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Status {
    #[default]
    #[serde(rename = "排隊中")]
    Queued,
    #[serde(rename = "讀取中")]
    Reading,
    #[serde(rename = "已讀")]
    Read,
    #[serde(rename = "讀不到文字")]
    NoText,
    #[serde(rename = "失敗")]
    Failed,
}

impl Status {
    pub fn name(self) -> &'static str {
        match self {
            Status::Queued => "排隊中",
            Status::Reading => "讀取中",
            Status::Read => "已讀",
            Status::NoText => "讀不到文字",
            Status::Failed => "失敗",
        }
    }

    /// 狀態只能這樣走：排隊中 → 讀取中 → 已讀／讀不到文字／失敗；讀取中斷（重開機）回到排隊中；讀完的可以重讀
    pub fn can(self, to: Status) -> bool {
        use Status::*;
        matches!((self, to), (Queued, Reading) | (Reading, Read | NoText | Failed | Queued) | (Read | NoText | Failed, Queued))
    }
}

/// 書庫裡一本書（或一份資料）的基本資料
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BookMeta {
    pub id: String,
    /// 上傳時的檔名
    pub name: String,
    pub ext: String,
    pub bytes: u64,
    /// 內容的雜湊（同一個檔不會讀兩次）
    pub hash: String,
    pub uploaded_at: String,
    pub status: Status,
    /// 目前在做什麼（人話）
    #[serde(default)]
    pub step: String,
    /// 讀到哪裡，0 到 1（排隊中 0、讀完 1）：讀書頁每本書的進度條。讀出文字佔 0–0.9（掃描檔照 OCR 的頁數），理解內容 0.9–1
    #[serde(default)]
    pub progress: f64,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub pages: usize,
    #[serde(default)]
    pub chars: usize,
    #[serde(default)]
    pub chapters: usize,
    #[serde(default)]
    pub passages: usize,
    #[serde(default)]
    pub definitions: usize,
    #[serde(default)]
    pub aliases: usize,
    #[serde(default)]
    pub rules: usize,
    #[serde(default)]
    pub error: String,
    #[serde(default)]
    pub read_at: String,
    #[serde(default)]
    pub seconds: f64,
    #[serde(default)]
    pub notes: Vec<String>,
    /// 掃描檔（要 OCR）：排隊時先讀其他可以直接讀的書，掃描檔排到最後再 OCR（2026-12-09）
    #[serde(default)]
    pub needs_ocr: bool,
    /// 讀完（含讀不到文字、失敗）的時間：讀書頁的讀完記錄照這個排，新的在上面
    #[serde(default)]
    pub finished_at: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Catalog {
    pub books: Vec<BookMeta>,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Chapter {
    pub title: String,
    /// 這章的第一段
    pub first: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Passage {
    pub ch: u32,
    /// 第幾頁（1 起；0＝沒有頁碼）
    pub page: u32,
    /// 這一段的文字（壓縮放，2026-12-16 起；`text.get()` 讀出原文，book.json 裡還是原文）
    pub text: PText,
}

/// 讀完、理解過的一本書（data/library/<id>/book.json）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Book {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub lang: String,
    #[serde(default)]
    pub method: String,
    #[serde(default)]
    pub paged: bool,
    pub chapters: Vec<Chapter>,
    pub passages: Vec<Passage>,
    /// 重點詞（讀進書庫時用全書庫重算）
    #[serde(default)]
    pub terms: Vec<Term>,
    /// 出現最多的 400 個候選詞（算「幾本書有這個詞」用）
    #[serde(default)]
    pub counts: Vec<Term>,
    #[serde(default)]
    pub definitions: Vec<Definition>,
    #[serde(default)]
    pub aliases: Vec<(String, String)>,
    #[serde(default)]
    pub rules: Vec<RuleFound>,
    #[serde(default)]
    pub highlights: Vec<(usize, String)>,
    #[serde(default)]
    pub notes: Vec<String>,
}

/// 重寫的說法：問不到的問題，三分鐘內換個說法問到了（docs/preregistration/reading_loop.md 第 5 節）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Rephrase {
    pub from: String,
    pub to: String,
    pub learned_at: String,
}

/// 一輪閉環的紀錄
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Round {
    pub at: String,
    pub trigger: String,
    // 感知
    pub books: usize,
    pub passages: usize,
    pub questions: usize,
    // 決策
    pub before: QuizScore,
    pub grid_best: Option<Params>,
    pub decisions: Vec<String>,
    // 行動
    pub after: QuizScore,
    pub params: Params,
    pub aliases: usize,
    pub boosts: usize,
    pub rules_registered: usize,
    pub rules_tested: usize,
    /// AI 核心各個工作這一輪的成績
    #[serde(default)]
    pub core: Vec<CoreReport>,
    /// 這一圈各階段花的秒數（2026-12-21 起記；只是量時間，不影響任何決定）
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub phases: Vec<(String, f64)>,
    /// 這一圈的輸入（第 17 節第 5 條）：程式、讀完的書、回饋、採用中的設定算出來的代號；一樣就是沒有新東西
    #[serde(default)]
    pub inputs: String,
    /// 用的是第幾節的考題（第 18 節第 8 條；0＝第 18 節以前）。不同考題的答對率不能直接比
    #[serde(default)]
    pub exam: u32,
}

/// 大腦的固定考題成績（每晚）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SelfTest {
    pub at: String,
    pub total: usize,
    pub passed: usize,
    pub failed: Vec<String>,
}

/// 以前問不到的問題，現在問得到幾題（每晚重問）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Recheck {
    pub at: String,
    pub total: usize,
    pub answered: usize,
    pub examples: Vec<String>,
}

/// 閉環學到、採用中的東西（data/library_loop.json）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct LoopState {
    #[serde(default)]
    pub params: Params,
    #[serde(default)]
    pub aliases: Vec<(String, String)>,
    #[serde(default)]
    pub boosts: Vec<Boost>,
    #[serde(default)]
    pub rephrases: Vec<Rephrase>,
    #[serde(default)]
    pub rounds: Vec<Round>,
    #[serde(default)]
    pub selftest: Option<SelfTest>,
    #[serde(default)]
    pub recheck: Option<Recheck>,
    /// AI 核心採用中的模型（工作代號 → 模型）；沒過關卡的工作不在這裡
    #[serde(default)]
    pub core: BTreeMap<String, CoreModel>,
    /// AI 核心發過的最後一個世代號碼（拿掉以後再上線，號碼也接著往下）
    #[serde(default)]
    pub core_gen: u32,
    /// 自我進化的經驗（第 9 節）：每種突變（代號）試過幾次、在 A2 贏過現任的配方幾次
    #[serde(default)]
    pub evo_ops: BTreeMap<String, [u32; 2]>,
    /// AI 核心的家譜：每次換代記一筆（最多留 100 筆）
    #[serde(default)]
    pub lineage: Vec<Lineage>,
    /// 名人堂（第 10 節）：最近 6 圈 A2 第一名的配方（存檔用的文字），拿來和現任的配方交配
    #[serde(default)]
    pub elite: Vec<String>,
    /// 第 20 節第 5 條：每種突變從這一節開始試過幾次、一共進步多少（A2 平均倒數名次；沒進步的算 0）
    #[serde(default)]
    pub evo_gain: BTreeMap<String, (u32, f64)>,
    /// 第 20 節第 4 條：上一代（換代時留著，複查比較好就換回去）、複查過的是第幾代
    #[serde(default)]
    pub core_prev: BTreeMap<String, CoreModel>,
    #[serde(default)]
    pub rechecked: u32,
}

/// 家譜的一筆：第幾代、上一代、配方、改了什麼、B 半成績
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Lineage {
    pub generation: u32,
    pub parent: Option<u32>,
    pub genome: String,
    pub mutation: String,
    pub adopted_at: String,
    pub b_base: f64,
    pub b_nn: f64,
    pub b_champion: Option<f64>,
    /// 換代那一圈用的是第幾節的考題（0＝第 18 節以前）
    #[serde(default)]
    pub exam: u32,
}

/// AI 核心採用中的一個模型（權重存成純文字，見 [`Mlp::to_text`]）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct CoreModel {
    pub model: String,
    #[serde(default)]
    pub generation: u32,
    pub adopted_at: String,
    pub report: CoreReport,
    /// 配方（第 9 節）；空的＝第 9 節以前上線的，用預設配方
    #[serde(default)]
    pub genome: String,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Registry {
    pub rule: String,
    pub tests: Vec<rules::Registered>,
}

// ---------------------------------------------------------------- 檔案

pub fn lib_dir(dir: &Path) -> PathBuf {
    dir.join(LIB_DIR)
}

pub fn incoming_dir(dir: &Path) -> PathBuf {
    lib_dir(dir).join("incoming")
}

fn read_json<T: for<'de> Deserialize<'de> + Default>(path: &Path) -> T {
    fs::read(path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

/// 先寫到暫存檔再換名字（讀的人不會讀到寫一半的檔）
fn write_json<T: Serialize>(path: &Path, v: &T, pretty: bool) -> Result<()> {
    if let Some(d) = path.parent() {
        fs::create_dir_all(d)?;
    }
    let tmp = path.with_extension(format!("tmp{}", std::process::id()));
    let bytes = if pretty { serde_json::to_vec_pretty(v)? } else { serde_json::to_vec(v)? };
    fs::write(&tmp, bytes)?;
    fs::rename(&tmp, path)?;
    Ok(())
}

static LOCAL: Mutex<()> = Mutex::new(());

/// 改書庫目錄時上鎖（同一個程式用 Mutex，不同程式——網頁伺服器、桌面程式、每晚的工作——用鎖檔）
fn with_lock<T>(dir: &Path, f: impl FnOnce() -> Result<T>) -> Result<T> {
    let _g = LOCAL.lock().unwrap_or_else(PoisonError::into_inner);
    fs::create_dir_all(lib_dir(dir))?;
    let lock = lib_dir(dir).join(".catalog.lock");
    let start = Instant::now();
    loop {
        match OpenOptions::new().write(true).create_new(true).open(&lock) {
            Ok(_) => break,
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let age = fs::metadata(&lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
                if age.is_some_and(|a| a > Duration::from_secs(30)) {
                    let _ = fs::remove_file(&lock);
                    continue;
                }
                if start.elapsed() > Duration::from_secs(20) {
                    bail!("書庫正在忙，請稍後再試");
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(e.into()),
        }
    }
    let r = f();
    let _ = fs::remove_file(&lock);
    r
}

pub fn load_catalog(dir: &Path) -> Catalog {
    read_json(&dir.join(CATALOG_FILE))
}

pub fn load_state(dir: &Path) -> LoopState {
    read_json(&dir.join(LOOP_FILE))
}

pub fn load_registry(dir: &Path) -> Registry {
    let mut r: Registry = read_json(&dir.join(RULES_FILE));
    r.rule = PREREG.into();
    r
}

fn update_meta(dir: &Path, id: &str, f: impl FnOnce(&mut BookMeta)) -> Result<()> {
    with_lock(dir, || {
        let mut c = load_catalog(dir);
        if let Some(m) = c.books.iter_mut().find(|m| m.id == id) {
            f(m);
            write_json(&dir.join(CATALOG_FILE), &c, true)?;
        }
        Ok(())
    })
}

/// 照狀態機改狀態；不能走的路會回錯誤
fn set_status(dir: &Path, id: &str, to: Status, step: &str) -> Result<()> {
    let mut bad = None;
    update_meta(dir, id, |m| {
        if m.status == to || m.status.can(to) {
            m.status = to;
            m.step = step.to_string();
            m.progress = match to {
                Status::Queued => 0.0,
                Status::Reading => 0.02,
                Status::Read | Status::NoText | Status::Failed => 1.0,
            };
            m.finished_at = match to {
                Status::Read | Status::NoText | Status::Failed => now_text(),
                Status::Queued | Status::Reading => String::new(),
            };
        } else {
            bad = Some(m.status);
        }
    })?;
    match bad {
        Some(from) => bail!("書的狀態不能從「{}」直接變成「{}」", from.name(), to.name()),
        None => Ok(()),
    }
}

pub fn now_text() -> String {
    Local::now().format("%Y-%m-%d %H:%M").to_string()
}

fn file_hash(path: &Path) -> Result<String> {
    let mut f = fs::File::open(path)?;
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        for b in &buf[..n] {
            h ^= *b as u64;
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    Ok(format!("{h:016x}"))
}

/// 檔名看起來像帳號密碼、金鑰：不讀（docs/preregistration/reading_loop.md 第 1 節）
pub fn looks_secret(name: &str) -> bool {
    let f = text::fold_str(name);
    [
        "id_pw", "idpw", "id&pw", "id-pw", "password", "passwd", "密碼", "帳號", "credential", "secret", "token", "金鑰", "私鑰", "api key", "apikey", "api_key", ".env",
        "id_rsa", ".pem", ".key", "wallet", "助記詞", "seed phrase", "mnemonic",
    ]
    .iter()
    .any(|w| f.contains(&text::fold_str(w)))
}

/// 只留檔名本身（去掉路徑、控制字元），最多 200 個字
pub fn clean_name(name: &str) -> String {
    let base = name.rsplit(['/', '\\']).next().unwrap_or(name);
    let s: String = base.chars().filter(|c| !c.is_control()).take(200).collect();
    let s = s.trim().trim_start_matches('.').to_string();
    if s.is_empty() { "未命名".into() } else { s }
}

/// 沒有副檔名的檔看內容猜格式
fn sniff(path: &Path) -> String {
    let mut head = [0u8; 8];
    let n = fs::File::open(path).and_then(|mut f| f.read(&mut head)).unwrap_or(0);
    let head = &head[..n];
    if head.starts_with(b"%PDF") {
        return "pdf".into();
    }
    if head.starts_with(b"PK\x03\x04") {
        let data = fs::read(path).unwrap_or_default();
        let names = String::from_utf8_lossy(&data[..data.len().min(4096)]).to_string();
        if names.contains("application/epub+zip") {
            return "epub".into();
        }
        let all = String::from_utf8_lossy(&data);
        if all.contains("word/document.xml") {
            return "docx".into();
        }
        if all.contains("ppt/slides/") {
            return "pptx".into();
        }
        return "zip".into();
    }
    if head.starts_with(&[0x89, b'P', b'N', b'G']) {
        return "png".into();
    }
    if head.starts_with(&[0xFF, 0xD8]) {
        return "jpg".into();
    }
    "txt".into()
}

fn new_id(dir: &Path) -> String {
    let base = Local::now().format("%Y%m%d%H%M%S").to_string();
    (0..1000).map(|k| format!("b{base}{k:03}")).find(|id| !lib_dir(dir).join(id).exists()).unwrap_or_else(|| format!("b{base}x"))
}

// ---------------------------------------------------------------- 上傳、刪除

/// 上傳完的檔（已經存在 incoming/）放進書庫、排隊等著讀
pub fn add_upload(dir: &Path, tmp: &Path, name: &str) -> Result<BookMeta> {
    let name = clean_name(name);
    let discard = |msg: String| -> Result<BookMeta> {
        let _ = fs::remove_file(tmp);
        Err(anyhow!(msg))
    };
    if looks_secret(&name) {
        return discard(format!("「{name}」的檔名看起來像帳號密碼或金鑰，為了安全不讀"));
    }
    let bytes = fs::metadata(tmp).map(|m| m.len()).unwrap_or(0);
    if bytes == 0 {
        return discard("檔案是空的".into());
    }
    if bytes > MAX_BYTES {
        return discard(format!("檔案超過 {}", size_text(MAX_BYTES)));
    }
    let ext = match name.rsplit_once('.') {
        Some((_, e)) if !e.is_empty() && e.len() <= 8 && e.chars().all(|c| c.is_ascii_alphanumeric()) => e.to_ascii_lowercase(),
        _ => sniff(tmp),
    };
    if let Some(why) = extract::unsupported_reason(&ext) {
        return discard(why);
    }
    let hash = file_hash(tmp)?;
    let meta = with_lock(dir, || {
        let mut c = load_catalog(dir);
        if let Some(same) = c.books.iter().find(|m| m.hash == hash) {
            let t = if same.title.is_empty() { same.name.clone() } else { same.title.clone() };
            bail!("這個檔已經在書庫裡了（{t}）");
        }
        let id = new_id(dir);
        let bdir = lib_dir(dir).join(&id);
        fs::create_dir_all(&bdir)?;
        fs::rename(tmp, bdir.join(format!("original.{ext}"))).context("無法把上傳的檔放進書庫")?;
        let meta = BookMeta { id, name: name.clone(), ext, bytes, hash, uploaded_at: now_text(), status: Status::Queued, step: "排隊等著讀".into(), ..Default::default() };
        c.books.push(meta.clone());
        write_json(&dir.join(CATALOG_FILE), &c, true)?;
        Ok(meta)
    });
    if meta.is_err() {
        let _ = fs::remove_file(tmp);
    }
    let meta = meta?;
    wake();
    Ok(meta)
}

/// RSS 合成的書的代號開頭（[`crate::feeds`]）。這些書找得到、讀得到，但不出考題、也不算「有新書」：
/// 每晚都可能多幾篇，算的話 AI 核心每晚都要重考一圈（約 40 分鐘），考題也會天天不一樣
pub const FEED_PREFIX: &str = "rss";

pub fn is_feed(id: &str) -> bool {
    id.starts_with(FEED_PREFIX)
}

/// 出考題的書有幾本（讀完的，不含 RSS 合成的）
fn exam_books(cat: &Catalog) -> usize {
    cat.books.iter().filter(|m| m.status == Status::Read && !is_feed(&m.id)).count()
}

pub fn in_catalog(dir: &Path, id: &str) -> bool {
    load_catalog(dir).books.iter().any(|m| m.id == id)
}

/// 程式自己合成的一本書（RSS 的教學文章、維基百科）
#[derive(Debug, Clone, Default)]
pub struct TextBook {
    /// 書的代號：只能用英文字母和數字
    pub id: String,
    pub name: String,
    pub method: String,
    /// 「# 」開頭的一行是章名，段落之間空一行
    pub text: String,
    /// 不用猜就知道的名詞解釋和對照（維基百科的條目）
    pub facts: Vec<Fact>,
}

/// 一章在解釋哪個名詞：`terms` 第一個是主要名稱，後面是別名；`text` 是解釋的那一句；`pair` 是（中文, 英文）
#[derive(Debug, Clone, Default)]
pub struct Fact {
    pub chapter: String,
    pub terms: Vec<String>,
    pub text: String,
    pub pair: Option<(String, String)>,
}

/// 把知道的名詞解釋、別名、中英對照放進書裡（排在自己抽出來的前面；主要名稱先，別名後）
fn apply_facts(book: &mut Book, facts: &[Fact]) {
    if facts.is_empty() {
        return;
    }
    let first: HashMap<&str, usize> = book.chapters.iter().rev().map(|c| (c.title.as_str(), c.first)).collect();
    let mut main: Vec<Definition> = Vec::new();
    let mut also: Vec<Definition> = Vec::new();
    let mut pairs: Vec<(String, String)> = Vec::new();
    for f in facts {
        let Some(&at) = first.get(f.chapter.as_str()) else { continue };
        if at >= book.passages.len() || f.text.is_empty() {
            continue;
        }
        for (k, t) in f.terms.iter().enumerate() {
            let d = Definition { term: text::fold_str(t.trim()), text: text::clip(&f.text, 200), passage: at };
            if d.term.is_empty() {
                continue;
            }
            if k == 0 { main.push(d) } else { also.push(d) }
        }
        if let Some((zh, en)) = &f.pair {
            let zh = text::fold_str(zh.trim());
            if let Some(en) = understand::latin_term(en)
                && (2..=12).contains(&zh.chars().count())
            {
                pairs.push((zh, en));
            }
        }
    }
    let mut seen: HashSet<String> = HashSet::new();
    let mut defs: Vec<Definition> = main.into_iter().chain(also).filter(|d| seen.insert(d.term.clone())).collect();
    defs.extend(std::mem::take(&mut book.definitions).into_iter().filter(|d| !seen.contains(&d.term)));
    book.definitions = defs;
    book.aliases.extend(pairs);
    book.aliases.sort();
    book.aliases.dedup();
}

/// 把合成的書放進書庫（已經有的換成新的內容）。直接在這裡讀完、理解完才一次改目錄檔，不走排隊：
/// 排隊的話，讀到一半時書庫會先少這一本、再多這一本，索引要重建兩次。回傳放進去的書名
pub fn put_texts<'a>(dir: &Path, books: impl Iterator<Item = &'a TextBook>) -> Result<Vec<String>> {
    let mut metas: Vec<BookMeta> = Vec::new();
    for b in books {
        if b.id.is_empty() || !b.id.chars().all(|c| c.is_ascii_alphanumeric()) {
            bail!("書的代號不對：{}", b.id);
        }
        let t0 = Instant::now();
        let chars = b.text.chars().filter(|c| !c.is_whitespace()).count();
        if chars < MIN_CHARS {
            continue;
        }
        let x = extract::Extracted { pages: vec![b.text.clone()], paged: false, method: b.method.clone(), title: Some(b.name.clone()), ..Default::default() };
        let mut book = understand_book(&b.id, &b.name, &x, &[]);
        apply_facts(&mut book, &b.facts);
        let bdir = lib_dir(dir).join(&b.id);
        fs::create_dir_all(&bdir)?;
        fs::write(bdir.join("original.txt"), &b.text)?;
        fs::write(bdir.join("text.txt"), &b.text)?;
        write_json(&book_path(dir, &b.id), &book, false)?;
        let now = now_text();
        metas.push(BookMeta {
            id: b.id.clone(),
            name: format!("{}.txt", b.name),
            ext: "txt".into(),
            bytes: b.text.len() as u64,
            hash: format!("{:016x}", index::fnv(&b.text)),
            uploaded_at: now.clone(),
            status: Status::Read,
            step: "讀完了".into(),
            progress: 1.0,
            method: book.method.clone(),
            title: book.title.clone(),
            lang: book.lang.clone(),
            chars,
            chapters: book.chapters.len(),
            passages: book.passages.len(),
            definitions: book.definitions.len(),
            aliases: book.aliases.len(),
            rules: book.rules.iter().filter(|r| r.spec.is_some()).count(),
            read_at: now.clone(),
            finished_at: now,
            seconds: t0.elapsed().as_secs_f64(),
            ..Default::default()
        });
    }
    if metas.is_empty() {
        return Ok(Vec::new());
    }
    let names = metas.iter().map(|m| m.title.clone()).collect();
    with_lock(dir, || {
        let mut c = load_catalog(dir);
        for mut m in metas {
            match c.books.iter_mut().find(|x| x.id == m.id) {
                Some(old) => {
                    m.uploaded_at = old.uploaded_at.clone();
                    *old = m;
                }
                None => c.books.push(m),
            }
        }
        write_json(&dir.join(CATALOG_FILE), &c, true)
    })?;
    Ok(names)
}

/// 從書庫拿掉（檔案移到 data/library/.trash/，不直接刪掉）；登記過的規則和成績照舊保留
pub fn delete(dir: &Path, id: &str) -> Result<BookMeta> {
    with_lock(dir, || {
        let mut c = load_catalog(dir);
        let pos = c.books.iter().position(|m| m.id == id).ok_or_else(|| anyhow!("書庫裡沒有這本"))?;
        let meta = c.books.remove(pos);
        write_json(&dir.join(CATALOG_FILE), &c, true)?;
        let from = lib_dir(dir).join(id);
        if from.exists() {
            let trash = lib_dir(dir).join(".trash");
            fs::create_dir_all(&trash)?;
            fs::rename(&from, trash.join(format!("{id}-{}", Local::now().format("%Y%m%d%H%M%S"))))?;
        }
        Ok(meta)
    })
}

/// 重讀一本（例如讀取方法改進以後）
pub fn requeue(dir: &Path, id: &str) -> Result<()> {
    set_status(dir, id, Status::Queued, "排隊等著重讀")?;
    wake();
    Ok(())
}

// ---------------------------------------------------------------- 讀書（感知）

fn units(s: &str) -> usize {
    let dense = s.chars().filter(|c| text::is_dense(*c)).count();
    let words = s.split(|c: char| c.is_whitespace() || text::is_dense(c)).filter(|w| w.chars().any(char::is_alphanumeric)).count();
    dense + 2 * words
}

const TARGET: usize = 300;
const MAX_UNITS: usize = 600;

/// 切的時候還沒壓縮的一段（最後才換成 [`Passage`]）
struct Draft {
    ch: u32,
    page: u32,
    text: String,
}

/// 段落切成搜尋用的段（每段約 300 個中文字或 150 個英文字），分好章節
fn split_book(paras: &[text::Para], paged: bool) -> (Vec<Chapter>, Vec<Passage>) {
    let headings = paras.iter().filter(|p| p.heading).count();
    let use_headings = headings >= 2;
    let mut chapters: Vec<Chapter> = Vec::new();
    let mut passages: Vec<Draft> = Vec::new();
    let mut cur = String::new();
    let mut cur_page = 0u32;
    let flush = |cur: &mut String, page: u32, chapters: &Vec<Chapter>, passages: &mut Vec<Draft>| {
        let t = cur.trim();
        if !t.is_empty() {
            let ch = chapters.len().saturating_sub(1) as u32;
            // 太短的尾巴併到同一章的上一段
            if units(t) < 100
                && let Some(last) = passages.last_mut()
                && last.ch == ch
                && units(&last.text) + units(t) <= MAX_UNITS
            {
                last.text.push('\n');
                last.text.push_str(t);
            } else {
                passages.push(Draft { ch, page: if paged { page } else { 0 }, text: t.to_string() });
            }
        }
        cur.clear();
    };
    for p in paras {
        if p.heading && use_headings {
            flush(&mut cur, cur_page, &chapters, &mut passages);
            chapters.push(Chapter { title: text::clip(&p.text, 60), first: passages.len() });
            continue;
        }
        if use_headings && chapters.is_empty() {
            chapters.push(Chapter { title: "開頭".into(), first: 0 });
        }
        let pieces: Vec<String> = if units(&p.text) > MAX_UNITS {
            // 一段太長：照句子切
            let mut v = Vec::new();
            let mut buf = String::new();
            for s in text::sentences(&p.text) {
                if !buf.is_empty() && units(&buf) + units(&s) > TARGET {
                    v.push(std::mem::take(&mut buf));
                }
                if !buf.is_empty() && !text::is_dense(s.chars().next().unwrap_or(' ')) {
                    buf.push(' ');
                }
                buf.push_str(&s);
            }
            if !buf.is_empty() {
                v.push(buf);
            }
            v
        } else {
            vec![p.text.clone()]
        };
        for piece in pieces {
            if !cur.is_empty() && units(&cur) + units(&piece) > MAX_UNITS {
                flush(&mut cur, cur_page, &chapters, &mut passages);
            }
            if cur.is_empty() {
                cur_page = p.page as u32;
            } else {
                cur.push('\n');
            }
            cur.push_str(&piece);
            if units(&cur) >= TARGET {
                flush(&mut cur, cur_page, &chapters, &mut passages);
            }
        }
    }
    flush(&mut cur, cur_page, &chapters, &mut passages);
    if !use_headings {
        // 沒有章節標題：每 20 段算一部分
        chapters = (0..passages.len()).step_by(20).map(|i| Chapter { title: format!("第 {} 部分", i / 20 + 1), first: i }).collect();
        for (i, p) in passages.iter_mut().enumerate() {
            p.ch = (i / 20) as u32;
        }
    }
    (chapters, passages.into_iter().map(|d| Passage { ch: d.ch, page: d.page, text: PText::new(&d.text) }).collect())
}

fn good_title(t: &str) -> bool {
    let t = t.trim();
    let n = t.chars().count();
    let lower = t.to_lowercase();
    (2..=120).contains(&n) && !["untitled", "microsoft word", "document", "目錄", "目录", "contents", "unknown"].iter().any(|g| lower.starts_with(g))
}

/// 每個詞在幾本書出現（用各書出現最多的 400 個候選詞）
fn doc_freq<'a>(counts: impl Iterator<Item = &'a [Term]>) -> (HashMap<String, usize>, usize) {
    let mut df: HashMap<String, usize> = HashMap::new();
    let mut n = 0;
    for c in counts {
        n += 1;
        for t in c {
            *df.entry(t.term.clone()).or_default() += 1;
        }
    }
    (df, n)
}

/// 理解一本書：切章節段落、重點詞、名詞解釋、中外文對照、規則句、重點句
pub fn understand_book(id: &str, file_name: &str, x: &extract::Extracted, others: &[Arc<Book>]) -> Book {
    let paras = text::paragraphs(&x.pages);
    let (chapters, passages) = split_book(&paras, x.paged);
    let texts: Vec<String> = passages.iter().map(|p| p.text.get().into_owned()).collect();
    let counts = understand::candidate_counts(&texts);
    let top = understand::top_counts(&counts, 400);
    let (df, n) = doc_freq(others.iter().filter(|b| b.id != id).map(|b| b.counts.as_slice()).chain(std::iter::once(top.as_slice())));
    let terms = understand::top_terms(&top, &df, n, 40);
    let chapter_of: Vec<usize> = passages.iter().map(|p| p.ch as usize).collect();
    let sample: String = texts.iter().flat_map(|t| t.chars()).take(300_000).collect();
    let title = x.title.clone().filter(|t| good_title(t)).unwrap_or_else(|| {
        let stem = file_name.rsplit_once('.').map_or(file_name, |(s, _)| s);
        stem.replace('_', " ")
    });
    Book {
        id: id.to_string(),
        title,
        lang: text::language(&sample),
        method: x.method.clone(),
        paged: x.paged,
        highlights: understand::highlights(&texts, &chapter_of, &terms, 12),
        definitions: understand::definitions(&texts, &counts),
        aliases: understand::aliases(&texts, &counts),
        rules: understand::rules(&texts),
        terms,
        counts: top,
        chapters,
        passages,
        notes: x.notes.clone(),
    }
}

fn book_path(dir: &Path, id: &str) -> PathBuf {
    lib_dir(dir).join(id).join("book.json")
}

pub fn load_book(dir: &Path, id: &str) -> Option<Book> {
    fs::read(book_path(dir, id)).ok().and_then(|b| serde_json::from_slice(&b).ok())
}

/// 讀一本書（背景工作呼叫）：讀出文字 → 理解 → 存起來；狀態照狀態機走
pub fn process_book(dir: &Path, id: &str) -> Result<()> {
    let t0 = Instant::now();
    let meta = load_catalog(dir).books.into_iter().find(|m| m.id == id).ok_or_else(|| anyhow!("書庫裡沒有 {id}"))?;
    set_status(dir, id, Status::Reading, "讀出文字")?;
    let bdir = lib_dir(dir).join(id);
    let path = bdir.join(format!("original.{}", meta.ext));
    let work = bdir.join("work");
    // 進度條：讀出文字佔 2–90%（掃描檔照 OCR 讀完的頁數；其他格式一次讀完），理解內容 90–100%
    let progress = |s: String, done: Option<f64>| {
        let _ = update_meta(dir, id, |m| {
            m.step = s;
            if let Some(f) = done {
                m.progress = 0.02 + 0.88 * f.clamp(0.0, 1.0);
            }
        });
    };
    let x = match extract::extract(&path, &meta.ext, &work, &progress, meta.needs_ocr) {
        Ok(x) => x,
        // 掃描檔：先放回去排隊（排到其他書後面），等可以直接讀的書都讀完再回來 OCR
        Err(e) if e.downcast_ref::<extract::NeedsOcr>().is_some() => {
            let _ = fs::remove_dir_all(&work);
            let pages = e.downcast_ref::<extract::NeedsOcr>().map_or(0, |n| n.pages);
            update_meta(dir, id, |m| {
                m.needs_ocr = true;
                m.pages = pages;
            })?;
            return set_status(dir, id, Status::Queued, &format!("掃描檔（{pages} 頁）：先讀其他可以直接讀的書，再回來 OCR"));
        }
        Err(e) => {
            let _ = fs::remove_dir_all(&work);
            let msg = e.to_string();
            update_meta(dir, id, |m| {
                m.error = msg.clone();
                m.seconds = t0.elapsed().as_secs_f64();
            })?;
            return set_status(dir, id, Status::Failed, "讀不出來");
        }
    };
    let _ = fs::remove_dir_all(&work);
    let chars: usize = x.pages.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum();
    if chars < MIN_CHARS {
        update_meta(dir, id, |m| {
            m.method = x.method.clone();
            m.chars = chars;
            m.error = "讀不到文字（可能是圖片、空白頁，或掃描的語言這台電腦還不會 OCR）".into();
            m.seconds = t0.elapsed().as_secs_f64();
        })?;
        return set_status(dir, id, Status::NoText, "讀不到文字");
    }
    progress("理解內容：章節、重點詞、名詞解釋、中外文對照、規則句".into(), Some(1.0));
    let lib = library_for_reading(dir);
    let book = understand_book(id, &meta.name, &x, &lib.books);
    write_json(&book_path(dir, id), &book, false)?;
    let _ = fs::write(bdir.join("text.txt"), x.pages.join("\n\n"));
    let secs = t0.elapsed().as_secs_f64();
    update_meta(dir, id, |m| {
        m.method = book.method.clone();
        m.title = book.title.clone();
        m.lang = book.lang.clone();
        m.pages = if x.paged { x.pages.len() } else { 0 };
        m.chars = chars;
        m.chapters = book.chapters.len();
        m.passages = book.passages.len();
        m.definitions = book.definitions.len();
        m.aliases = book.aliases.len();
        m.rules = book.rules.iter().filter(|r| r.spec.is_some()).count();
        m.notes = book.notes.clone();
        m.error.clear();
        m.read_at = now_text();
        m.seconds = secs;
    })?;
    set_status(dir, id, Status::Read, "讀完了")
}

// ---------------------------------------------------------------- 背景工作

static WAKE: LazyLock<(Mutex<bool>, Condvar)> = LazyLock::new(|| (Mutex::new(false), Condvar::new()));
static WORKER: OnceLock<()> = OnceLock::new();

fn wake() {
    let (m, cv) = &*WAKE;
    *m.lock().unwrap_or_else(PoisonError::into_inner) = true;
    cv.notify_all();
}

/// 每本書讀的時候放一個鎖檔，避免兩個程式（網頁伺服器、桌面程式、每晚的工作）同時讀同一本；超過 6 小時當成中斷
fn claim(dir: &Path, id: &str) -> bool {
    let lock = lib_dir(dir).join(id).join(".reading");
    let take = |lock: &Path| -> bool {
        if let Ok(mut f) = OpenOptions::new().write(true).create_new(true).open(lock) {
            let _ = writeln!(f, "{}", std::process::id());
            return true;
        }
        false
    };
    if take(&lock) {
        return true;
    }
    // 寫鎖檔的程式已經不在（例如網頁版重新啟動、讀到一半被停掉）：馬上接手；
    // 看不出來的系統（沒有 /proc）照舊：超過 6 小時才當成中斷
    let gone = file_pid(&lock).is_some_and(|p| p != std::process::id() && pid_alive(p) == Some(false));
    let age = fs::metadata(&lock).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok());
    if gone || age.is_some_and(|a| a > Duration::from_secs(6 * 3600)) {
        let _ = fs::remove_file(&lock);
        return take(&lock);
    }
    false
}

/// 檔案第一行寫的程式編號（鎖檔、背景工作檔）
fn file_pid(path: &Path) -> Option<u32> {
    fs::read_to_string(path).ok()?.lines().next()?.trim().parse().ok()
}

/// 這個程式編號還在不在：Linux、Android 看 /proc；其他系統看不出來（None）
fn pid_alive(pid: u32) -> Option<bool> {
    let proc = Path::new("/proc");
    if !proc.join("self").exists() {
        return None;
    }
    Some(proc.join(pid.to_string()).exists())
}

/// 背景讀書工作的程式編號放在這裡（網頁伺服器、桌面程式啟動時寫）
const WORKER_FILE: &str = ".worker";

/// 網頁版或桌面程式的背景讀書工作還在跑嗎（每晚的工作看到它在跑，就把排隊的書交給它讀）
pub fn worker_alive(dir: &Path) -> bool {
    file_pid(&lib_dir(dir).join(WORKER_FILE)).is_some_and(|p| p == std::process::id() || pid_alive(p) == Some(true))
}

/// 每晚的工作自己讀書時，最多讀這麼久（讀完手上那本才停），剩下的下次再讀，不拖住每晚的其他步驟
pub const LEARN_READ_BUDGET: Duration = Duration::from_secs(30 * 60);

fn release(dir: &Path, id: &str) {
    let _ = fs::remove_file(lib_dir(dir).join(id).join(".reading"));
}

/// 下一本要讀的（排隊中，或讀取中但沒有人在讀——例如重開機）
/// 排隊的順序（背景工作照這個順序讀）：讀到一半中斷的先讀；再來是一下子就讀完的（EPUB、純文字、網頁、Word），
/// 要轉檔或只有一張圖的（Office、圖片），最後是 PDF，小的先讀（小的多半有文字層，大的多半是要 OCR 的掃描檔）。
/// 一樣的話照上傳的順序。2026-12-09 使用者問「可以優化讀書速度嗎」：快的先讀，大部分的書幾分鐘內就能問；
/// 同一天再問「可以再優化讀取速度嗎」：已經知道是掃描檔（要 OCR，一本幾分鐘到十幾分鐘）的排到最後、頁數少的先讀，
/// 不再擋住後面一秒就讀完的書。
fn queue_order(c: &Catalog) -> Vec<&BookMeta> {
    let class = |m: &BookMeta| -> u8 {
        let e = m.ext.as_str();
        if m.status == Status::Reading {
            0
        } else if m.needs_ocr {
            4
        } else if e == "pdf" {
            3
        } else if extract::OFFICE_EXT.contains(&e) || extract::IMAGE_EXT.contains(&e) {
            2
        } else {
            1
        }
    };
    let size = |m: &BookMeta| if m.needs_ocr && m.pages > 0 { m.pages as u64 } else { m.bytes };
    let mut v: Vec<&BookMeta> = c.books.iter().filter(|m| matches!(m.status, Status::Queued | Status::Reading)).collect();
    v.sort_by_key(|m| (class(m), size(m)));
    v
}

fn next_job(dir: &Path) -> Option<String> {
    let c = load_catalog(dir);
    for m in queue_order(&c) {
        if claim(dir, &m.id) {
            if m.status == Status::Reading {
                let _ = set_status(dir, &m.id, Status::Queued, "上次讀到一半中斷，重新讀");
            }
            return Some(m.id.clone());
        }
    }
    None
}

/// 讀完一本以後：自我測驗、調整、規則登記和檢驗（一輪閉環）
/// 讀一本排隊的書；讀好了回傳書名
fn read_one(dir: &Path, id: &str) -> Option<String> {
    let r = process_book(dir, id);
    release(dir, id);
    if let Err(e) = r {
        eprintln!("書庫：讀 {id} 失敗：{e:#}");
        return None;
    }
    load_catalog(dir).books.into_iter().find(|m| m.id == id && m.status == Status::Read).map(|m| if m.title.is_empty() { m.name } else { m.title })
}

/// 一批新書讀完以後那一圈的名字
fn batch_trigger(titles: &[String]) -> String {
    match titles {
        [] => "新書".to_string(),
        [one] => format!("新書：{}", text::clip(one, 30)),
        [first, ..] => format!("新書 {} 本：{} 等", titles.len(), text::clip(first, 30)),
    }
}

/// 讀完排隊的書，這一批全部讀完（沒有可以讀的書了）才跑一圈閉環，不是每本都跑。
/// 2026-12-09 使用者選「改成整批跑」：一次上傳 134 本時每本都跑一圈，書越多每圈越久。新讀好的書照樣馬上找得到。
/// 回傳這一批讀好的書名。
/// 一大批書要讀很久時（2026-12-09 使用者一次上傳 880 本，掃描檔 OCR 要好幾個小時），中途每讀完這麼多本就先跑一圈閉環：
/// AI 核心不用等全部讀完才有機會進化（使用者問「可以讓系統AI再進化嗎」）。關卡不變，見 docs/preregistration/reading_loop.md
pub const ROUND_EVERY: usize = 100;

pub fn run_queue(dir: &Path) -> Vec<String> {
    let mut read = Vec::new();
    let mut since_round: Vec<String> = Vec::new();
    // 上一圈以後、這一批開始以前就讀完的（例如伺服器重開前讀的）也算進「每 100 本」，重開不會從 0 重算
    let mut carried = read_since_round(dir);
    while let Some(id) = next_job(dir) {
        if let Some(title) = read_one(dir, &id) {
            read.push(title.clone());
            if !is_feed(&id) {
                since_round.push(title);
            }
        }
        if !since_round.is_empty() && carried + since_round.len() >= ROUND_EVERY {
            run_round(dir, &since_round, carried);
            since_round.clear();
            carried = 0;
        }
    }
    if !since_round.is_empty() {
        run_round(dir, &since_round, carried);
    }
    read
}

/// 上一圈以後又讀完幾本：書庫裡讀完的書，減掉上一圈考試時的書數（還沒跑過就是 0）
fn read_since_round(dir: &Path) -> usize {
    load_state(dir).rounds.last().map_or(0, |r| exam_books(&load_catalog(dir)).saturating_sub(r.books))
}

fn run_round(dir: &Path, titles: &[String], earlier: usize) {
    // 第 17 節第 7 條：少於 20 本、最近 2 天有跑過「每晚」的一圈 → 等當晚一起跑（新書照樣馬上找得到）
    let n = titles.len() + earlier;
    if n < BATCH_MIN && nightly_recent(&load_state(dir).rounds, Local::now().naive_local()) {
        eprintln!("書庫：新書 {n} 本，等今晚的一圈一起跑（第 17 節第 7 條）");
        return;
    }
    let trigger = if earlier == 0 { batch_trigger(titles) } else { format!("{}（加上之前讀完的 {earlier} 本）", batch_trigger(titles)) };
    if let Some(why) = idle_reason(dir, &trigger) {
        eprintln!("書庫：{trigger}：{why}");
        return;
    }
    let store = SqliteStorage::open(dir.join("fincial.db")).ok();
    if let Err(e) = round(dir, store.as_ref(), &trigger) {
        eprintln!("書庫：{trigger} 以後的自我測驗失敗：{e:#}");
    }
}

/// 第 13 節：每天自動跑一圈的時段（本地時間 02:00–05:59）和原因
const DAILY_HOURS: std::ops::Range<u32> = 2..6;
pub const DAILY_TRIGGER: &str = "自動：每天一圈";

/// 第 17 節第 6 條：上一圈不到這麼多天、輸入又一樣時，自動的一圈不跑
pub const IDLE_DAYS: i64 = 7;
/// 第 17 節第 7 條：新書少於這麼多本、最近 [`NIGHTLY_RECENT_HOURS`] 小時內跑過「每晚」的一圈時，等當晚一起跑
pub const BATCH_MIN: usize = 20;
pub const NIGHTLY_RECENT_HOURS: i64 = 48;
/// 每晚那一圈的原因（`learn`）
pub const NIGHTLY_TRIGGER: &str = "每晚";

/// 第 17 節第 5 條：AI 核心的程式（找段落、出題、讀書、自我進化的那幾個檔案）
const CORE_CODE: [&str; 7] = [
    include_str!("mod.rs"),
    include_str!("index.rs"),
    include_str!("rerank.rs"),
    include_str!("understand.rs"),
    include_str!("text.rs"),
    include_str!("../../../nn/src/evolve.rs"),
    include_str!("../../../nn/src/lib.rs"),
];

/// 第 17 節第 5 條：一圈的輸入算出來的代號（程式、讀完的書和讀完的時間、「有幫助」的回饋、採用中的設定）。
/// 只讀目錄檔、回饋檔、設定檔，不用載入書庫
fn round_inputs(dir: &Path, state: &LoopState) -> String {
    round_inputs_from(&load_catalog(dir), dir, state)
}

/// 和 [`round_inputs`] 一樣，讀完的書照 `cat` 算。一圈記的是載入書庫那一刻的目錄檔（`Library::catalog`）：
/// 載入可能要幾分鐘，這中間才讀完的書這一圈沒有用到，不能算進去，不然下一圈會以為它們已經跑過
/// （2026-12-17 13:45 那一圈就有 2 本是這樣）
fn round_inputs_from(cat: &Catalog, dir: &Path, state: &LoopState) -> String {
    let mut s = String::new();
    for c in CORE_CODE {
        s.push_str(&format!("{:x};", index::fnv(c)));
    }
    let mut read: Vec<String> = cat.books.iter().filter(|m| m.status == Status::Read && !is_feed(&m.id)).map(|m| format!("{}@{}", m.id, m.read_at)).collect();
    read.sort();
    s.push_str(&read.join(","));
    for h in feedback_helpful(dir) {
        s.push_str(&format!("|{}#{}#{}", h.q, h.book, h.passage));
    }
    let core = state.core.get(rerank::JOB).map(|m| format!("{}#{}", m.generation, m.genome)).unwrap_or_default();
    s.push_str(&format!("|{:?}|{:?}|{:?}|{core}", state.params, state.aliases, state.boosts));
    format!("{:016x}", index::fnv(&s))
}

/// 手動的一圈（原因以「手動」開頭）一定跑
fn manual_trigger(trigger: &str) -> bool {
    trigger.starts_with("手動")
}

/// 第 17 節第 6 條、第 18 節第 6 條：自動的一圈不該跑時回傳原因（人話）；該跑就是 None
fn idle_reason(dir: &Path, trigger: &str) -> Option<String> {
    if manual_trigger(trigger) {
        return None;
    }
    let state = load_state(dir);
    let last = state.rounds.last()?;
    let at = NaiveDateTime::parse_from_str(&last.at, "%Y-%m-%d %H:%M").ok()?;
    if (Local::now().naive_local() - at).num_days() >= IDLE_DAYS {
        return None;
    }
    if !last.inputs.is_empty() && last.inputs == round_inputs(dir, &state) {
        return Some(format!("上一圈（{}）以後沒有新書、新回饋，程式和設定也沒變，這一圈不跑（第 17 節；滿 {IDLE_DAYS} 天會再跑）", last.at));
    }
    at_the_top(&state.rounds).map(|n| {
        format!(
            "已經到頂（連續 {n} 圈沒換代、B 半答對率 {}），自動的一圈改成一週最多一次，這一圈不跑（第 18 節；上一圈 {}，新書照樣找得到）",
            pct(last.after.b.recall()),
            last.at
        )
    })
}

/// 最近 [`NIGHTLY_RECENT_HOURS`] 小時內有沒有跑過「每晚」的一圈
fn nightly_recent(rounds: &[Round], now: NaiveDateTime) -> bool {
    rounds.iter().rev().filter(|r| r.trigger == NIGHTLY_TRIGGER).any(|r| {
        NaiveDateTime::parse_from_str(&r.at, "%Y-%m-%d %H:%M").is_ok_and(|at| (now - at).num_hours() < NIGHTLY_RECENT_HOURS)
    })
}

/// 第 17 節第 8 條：背景讀書、跑一圈用比較低的優先順序。Linux 的 nice 是每個執行緒自己的，這個執行緒之後開的執行緒也一樣低
pub fn lower_priority() {
    #[cfg(target_os = "linux")]
    // SAFETY: setpriority 只改呼叫的這個執行緒的 nice 值，沒有傳指標
    unsafe {
        let _ = libc::setpriority(libc::PRIO_PROCESS, 0, 10);
    }
}

/// 該不該自動跑每天一圈：在時段裡、排隊的書都讀完、今天還沒有開始過任何一圈（每晚的工作、每 100 本、手動的都算）
fn daily_due(hour: u32, today: &str, queue_empty: bool, rounds: &[Round]) -> bool {
    DAILY_HOURS.contains(&hour) && queue_empty && !rounds.iter().rev().any(|r| r.at.starts_with(today))
}

/// 背景工作每分鐘看一次：到了就跑每天一圈。別的程式正在跑一圈就等下一分鐘再看；一天只試一次
fn daily_round(dir: &Path) {
    static TRIED: Mutex<String> = Mutex::new(String::new());
    let now = Local::now();
    if !DAILY_HOURS.contains(&now.hour()) {
        return;
    }
    let today = now.format("%Y-%m-%d").to_string();
    if *TRIED.lock().unwrap_or_else(PoisonError::into_inner) == today {
        return;
    }
    let queue_empty = !load_catalog(dir).books.iter().any(|m| matches!(m.status, Status::Queued | Status::Reading));
    if !daily_due(now.hour(), &today, queue_empty, &load_state(dir).rounds) {
        return;
    }
    // 第 17 節第 6 條：沒有新東西就不跑，今天也不再看
    if let Some(why) = idle_reason(dir, DAILY_TRIGGER) {
        eprintln!("書庫：每天一圈：{why}");
        *TRIED.lock().unwrap_or_else(PoisonError::into_inner) = today;
        return;
    }
    let Some(mark) = mark_round(dir, false) else { return };
    // 拿到記號以後再看一次：別的程式可能剛跑完、剛存好
    if !daily_due(Local::now().hour(), &today, queue_empty, &load_state(dir).rounds) {
        return;
    }
    *TRIED.lock().unwrap_or_else(PoisonError::into_inner) = today;
    let store = SqliteStorage::open(dir.join("fincial.db")).ok();
    if let Err(e) = round_marked(dir, store.as_ref(), DAILY_TRIGGER, mark) {
        eprintln!("書庫：每天一圈失敗：{e:#}");
    }
}

/// 正在跑的一圈：記號檔寫程式編號和開始時間。同時只跑一圈（網頁版、桌面程式、每晚的工作是不同的程式），
/// 不然兩圈各自存檔，後存的會蓋掉先存的（例如蓋掉剛換上的新一代）
const ROUND_FILE: &str = ".round";
/// 等別的程式跑完最多等這麼久；記號檔超過這麼久算是當掉留下的
const ROUND_WAIT: Duration = Duration::from_secs(4 * 3600);
const ROUND_STALE: Duration = Duration::from_secs(6 * 3600);

struct RoundMark(PathBuf);

impl Drop for RoundMark {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

/// 拿「正在跑一圈」的記號；`wait` 是 false 時別人在跑就直接放棄
fn mark_round(dir: &Path, wait: bool) -> Option<RoundMark> {
    let path = lib_dir(dir).join(ROUND_FILE);
    let _ = fs::create_dir_all(lib_dir(dir));
    let start = Instant::now();
    loop {
        if let Ok(mut f) = OpenOptions::new().write(true).create_new(true).open(&path) {
            let _ = write!(f, "{}\n{}\n", std::process::id(), now_text());
            return Some(RoundMark(path));
        }
        let dead = file_pid(&path).is_some_and(|p| p != std::process::id() && pid_alive(p) == Some(false));
        let old = fs::metadata(&path).and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a > ROUND_STALE);
        if dead || old {
            let _ = fs::remove_file(&path);
            continue;
        }
        if !wait || start.elapsed() > ROUND_WAIT {
            return None;
        }
        std::thread::sleep(Duration::from_secs(20));
    }
}

/// 第 15 節：這一圈的亂數種子。第 9 節的「代、題數、書數」再加上前一圈的時間和記錄的圈數，
/// 沒有新書時每一圈也試不同的配方（同樣的紀錄算出同樣的種子，可以重算）
fn round_seed(core_gen: u32, n_quiz: usize, n_books: usize, rounds: &[Round]) -> u64 {
    let prev = rounds.last().map_or("", |r| r.at.as_str());
    index::fnv(&format!("{core_gen}|{n_quiz}|{n_books}|{prev}|{}", rounds.len()))
}

/// 那一圈考的是不是同一份題目（同一種考題，書數、題數都沒變）
fn same_quiz(r: &Round, n_quiz: usize, n_books: usize) -> bool {
    r.exam == index::EXAM && r.books == n_books && r.questions == n_quiz
}

/// 第 15 節：這一圈換代要 t ≥ 幾；題目和上一圈一樣（書數、題數都沒變）時要 [`GATE_T_SAME`]。回傳（門檻、是不是一樣）
fn round_gate(n_quiz: usize, n_books: usize, rounds: &[Round]) -> (f64, bool) {
    let same = rounds.last().is_some_and(|r| same_quiz(r, n_quiz, n_books));
    (if same { GATE_T_SAME } else { GATE_T }, same)
}

/// 試驗帳本裡這種考題的名字（第 20 節）
fn exam_name() -> String {
    format!("第 {} 節", index::EXAM)
}

/// 第 20 節第 5 條：一種突變的經驗加上平均進步（和進步最多的那一種比）和新鮮度
fn op_stats(state: &LoopState, key: &str) -> evolve::OpStats {
    let avg = |k: &str| state.evo_gain.get(k).map_or(0.0, |(n, sum)| sum / f64::from((*n).max(1)));
    let top = state.evo_gain.keys().map(|k| avg(k)).fold(0.0, f64::max);
    let rel = if top > 0.0 { avg(key) / top } else { 0.0 };
    let v = state.evo_ops.get(key).copied().unwrap_or([0, 0]);
    evolve::OpStats { tried: v[0], wins: v[1], bonus: 0.0 }.with_gain(rel)
}

/// 第 20 節第 5 條：記下一種突變這次進步多少
fn learn_op(state: &mut LoopState, key: &str, gain: f64) {
    let e = state.evo_ops.entry(key.to_string()).or_insert([0, 0]);
    e[0] += 1;
    e[1] += u32::from(gain > 0.0);
    let g = state.evo_gain.entry(key.to_string()).or_insert((0, 0.0));
    g.0 += 1;
    g.1 += gain.max(0.0);
}

/// 第 20 節第 4 條：`since` 以後才放進來的書，在 B 半出的題目（換代時的兩代都沒看過）
fn fresh_questions(quiz: &[Question], catalog: &Catalog, since: &str) -> Vec<Question> {
    let new: HashSet<&str> = catalog.books.iter().filter(|b| b.uploaded_at.as_str() > since).map(|b| b.id.as_str()).collect();
    quiz.iter().filter(|q| q.half == 1 && new.contains(q.book.as_str())).cloned().collect()
}

/// 最多抽 `n` 題，照題目的雜湊抽，每次都一樣
fn sample(quiz: impl Iterator<Item = Question>, n: usize, salt: &str) -> Vec<Question> {
    let mut v: Vec<(u64, Question)> = quiz.map(|q| (index::fnv(&format!("{salt}|{}|{}|{}", q.q, q.book, q.passage)), q)).collect();
    if v.len() > n {
        v.sort_by_key(|x| x.0);
        v.truncate(n);
    }
    v.into_iter().map(|x| x.1).collect()
}

/// 第 18 節第 5 條：最近連續幾圈，題目一樣、開始時的現任也是第 `champion` 代的，試過的配方。
/// 題目和現任都一樣，同一個配方再訓練一次、再考一次，結果一定一樣，不用再試
fn tried_recipes(n_quiz: usize, n_books: usize, champion: Option<u32>, rounds: &[Round]) -> Vec<Genome> {
    let mut out: Vec<Genome> = Vec::new();
    for r in rounds.iter().rev().take_while(|r| same_quiz(r, n_quiz, n_books)) {
        let Some(c) = r.core.iter().find(|c| c.job == rerank::JOB && c.trained) else { continue };
        if c.parent != champion {
            break;
        }
        for g in c.population.iter().filter_map(|t| Genome::from_text(&t.text, rerank::N_FEAT)) {
            if !out.contains(&g) {
                out.push(g);
            }
        }
    }
    out
}

/// 第 18 節第 6 條：是不是到頂了（只看用現在這種考題的圈）：連續 [`TOP_ROUNDS`] 圈以上沒換代、最近一圈 B 半答對率 [`TOP_B`] 以上。
/// 到頂時回傳連續幾圈沒換代
fn at_the_top(rounds: &[Round]) -> Option<usize> {
    let n = rounds.iter().rev().take_while(|r| r.exam == index::EXAM).count();
    let same_exam = &rounds[rounds.len() - n..];
    let stuck = stuck_rounds(same_exam);
    same_exam.last().filter(|r| stuck >= TOP_ROUNDS && r.after.b.recall() >= TOP_B).map(|_| stuck)
}

/// 第 13 節「卡住就放大」：之前連續幾圈訓練了挑戰者卻沒換代（沒訓練的圈不算、也不打斷）
fn stuck_rounds(rounds: &[Round]) -> usize {
    let mut n = 0;
    for r in rounds.iter().rev() {
        let Some(c) = r.core.iter().find(|c| c.job == rerank::JOB) else { continue };
        if !c.trained {
            continue;
        }
        if c.adopted {
            break;
        }
        n += 1;
    }
    n
}

/// 背景讀書的工作（網頁伺服器和桌面程式啟動時呼叫；只會啟動一次）
pub fn start_worker(dir: PathBuf) {
    if WORKER.set(()).is_err() {
        return;
    }
    let _ = fs::create_dir_all(incoming_dir(&dir));
    // 上傳到一半中斷留下的暫存檔：超過一天就清掉
    for e in fs::read_dir(incoming_dir(&dir)).into_iter().flatten().flatten() {
        let old = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a > Duration::from_secs(86_400));
        if old {
            let _ = fs::remove_file(e.path());
        }
    }
    let _ = fs::write(lib_dir(&dir).join(WORKER_FILE), format!("{}\n", std::process::id()));
    std::thread::Builder::new()
        .name("library-worker".into())
        .spawn(move || {
            lower_priority();
            loop {
                run_queue(&dir);
                // 第 13 節：每天自動跑一圈（本地時間 02:00–05:59、排隊的書都讀完、今天還沒開始過任何一圈）
                daily_round(&dir);
                // 排隊的書都讀完了：書庫的檔案改過的話（剛讀完書、跑完一圈、每晚的閉環），記憶體裡的那份在背景先換新
                refresh_if_loaded(&dir);
                let (m, cv) = &*WAKE;
                let mut woke = m.lock().unwrap_or_else(PoisonError::into_inner);
                if !*woke {
                    woke = cv.wait_timeout(woke, Duration::from_secs(60)).unwrap_or_else(PoisonError::into_inner).0;
                }
                *woke = false;
            }
        })
        .expect("啟動書庫背景工作");
}

// ---------------------------------------------------------------- 書庫（記憶體裡的樣子）

/// 讀好的書、索引、採用中的設定
pub struct Library {
    pub catalog: Catalog,
    pub books: Vec<Arc<Book>>,
    pub index: Index,
    pub state: LoopState,
    /// 內建對照＋採用的書裡對照
    pub groups: Vec<Vec<String>>,
    /// AI 核心的重新排序（沒過關卡是 None，只用 BM25）
    pub core: Option<rerank::Core>,
    /// 書裡下定義的段落（第 17 節；AI 核心的配方有「定義段」時找候選用）
    pub defs: index::Defs,
    /// 老師讀過的每一段的意思（第 19 節；沒讀過是 None）
    pub mind: Option<mind::Mind>,
}

/// 採用中的 AI 核心重新排序模型（形狀不對就不用）
/// 採用中的 AI 核心（權重＋配方）和它是第幾代
fn core_model(state: &LoopState) -> Option<(rerank::Core, u32)> {
    let m = state.core.get(rerank::JOB)?;
    Some((to_core(m)?, m.generation))
}

/// 存起來的模型變回可以用的 AI 核心
fn to_core(m: &CoreModel) -> Option<rerank::Core> {
    let genome = if m.genome.is_empty() { rerank::legacy_genome() } else { Genome::from_text(&m.genome, rerank::N_FEAT)? };
    let net = Mlp::from_text(&m.model).filter(|n| n.n_in() == genome.n_used() && n.n_out() == 1)?;
    Some(rerank::Core { net, genome })
}

impl Library {
    pub fn load(dir: &Path) -> Self {
        Self::load_only(dir, |_| true)
    }

    /// 只載入 `keep` 選的書，其他和 [`Library::load`] 一樣（寫程式時只找 Rust 官方文件，不用把整個書庫放進記憶體）
    pub fn load_only(dir: &Path, keep: impl Fn(&BookMeta) -> bool) -> Self {
        Self::load_with(dir, keep, saved::MIN_BOOKS)
    }

    /// 和 [`Library::load_only`] 一樣；書至少 `save_min` 本才存、才用存好的索引（[`saved`]；測試用小的數）
    pub fn load_with(dir: &Path, keep: impl Fn(&BookMeta) -> bool, save_min: usize) -> Self {
        let catalog = load_catalog(dir);
        let state = load_state(dir);
        // 段落文字一本讀完就放到檔案（2026-12-17）：放掉的記憶體下一本接著用。全部讀完才一起放的話，
        // 62 萬小塊放掉後夾在其他資料中間，約 240 MB 還不回系統（2026-12-17 量）
        let spill_to = spill::enabled();
        // 每本書 book.json 的檢查碼：書沒變才用存好的索引。
        // 幾本同時讀、結果照目錄的順序（2026-12-26：1,475 本一本一本讀要 24 秒，網站重開後第一次查書都在等這個）
        let wanted: Vec<&BookMeta> = catalog.books.iter().filter(|m| m.status == Status::Read && keep(m)).collect();
        let read = fincial_nn::evolve::par_map(&wanted, |m| {
            let raw = fs::read(book_path(dir, &m.id)).ok()?;
            let mut b: Book = serde_json::from_slice(&raw).ok()?;
            let sum = saved::content_hash(&raw);
            drop(raw);
            if spill_to {
                spill_book_text(dir, &mut b);
            }
            Some(((m.id.clone(), sum), Arc::new(b)))
        });
        let (sums, mut books): (Vec<(String, u64)>, Vec<Arc<Book>>) = read.into_iter().flatten().unzip();
        // 重點詞用整個書庫重算（新書進來，舊書的重點詞也會跟著調整）
        let (df, n) = doc_freq(books.iter().map(|b| b.counts.as_slice()));
        for b in &mut books {
            let terms = understand::top_terms(&b.counts, &df, n, 40);
            Arc::make_mut(b).terms = terms;
        }
        // 書沒變（代號一樣）就用存好的索引，不重新建（2026-12-17：建一次 2–3 分鐘、最多約 2.4 GB）
        let save_to = spill_to && books.len() >= save_min;
        let key = saved::key(&sums);
        let saved_one = || save_to.then(|| saved::load(dir, &key, &books)).flatten();
        let mut index = match saved_one() {
            Some(ix) => ix,
            None => {
                // 同時只有一個程式在建（2026-12-22）：別人正在建就等他存好，直接用那一份
                let _building = save_to.then(|| saved::build_lock(dir)).flatten();
                saved_one().unwrap_or_else(|| {
                    let ix = Index::build(&books);
                    // 存起來給下次用，這次也改用存好的那份（對應進來、用到才讀）
                    match save_to.then(|| saved::save(dir, &key, &ix).ok().and_then(|_| saved::load(dir, &key, &books))).flatten() {
                        Some(back) => back,
                        None => ix,
                    }
                })
            }
        };
        if spill_to {
            // 還在記憶體裡的（沒存、存不了的索引；沒放成的段落文字）放到暫存檔；已經在檔案裡的不動
            spill_library(dir, &mut books, &mut index);
            release_free_memory();
        }
        let groups = groups_with(&state.aliases);
        let core = core_model(&state).map(|(c, _)| c);
        let defs = index::Defs::build(&index, &books);
        let mind = mind::Mind::open(dir, &index, &books);
        Self { catalog, books, index, state, groups, core, defs, mind }
    }

    pub fn bm25(&self) -> Bm25<'_> {
        Bm25 { index: &self.index, params: self.state.params, groups: &self.groups, boosts: &self.state.boosts, defs: Some(&self.defs) }
    }

    /// 現在採用的找段落方法：BM25；AI 核心過了關卡的話，再重新排序；「懂意思」也過了的話，連意思一起看（第 19 節）
    pub fn retriever(&self) -> Box<dyn Retriever + '_> {
        let Some(core) = &self.core else { return Box::new(self.bm25()) };
        let base = rerank::Reranker { base: self.bm25(), core, books: &self.books };
        match self.mind.as_ref().and_then(|m| Some((m, m.net.as_ref()?))) {
            Some((mind, net)) => Box::new(mind::Deep { base, mind, net, recipe: &mind.recipe }),
            None => Box::new(base),
        }
    }

    pub fn book(&self, id: &str) -> Option<&Arc<Book>> {
        self.books.iter().find(|b| b.id == id)
    }
}

/// 放到檔案的大小（位元組）：段落文字、詞的段落表、章節標題的段落表
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Spilled {
    pub text: u64,
    pub postings: u64,
    pub titles: u64,
}

/// 一本書還放在記憶體裡的段落文字，放到 `dir`/library_spill 的檔案、用到才讀（[`ptext::spill_all`]）；讀出來的字一模一樣。
/// 回傳放了幾個位元組（放不了時照舊放在記憶體裡，回傳 0）
pub fn spill_book_text(dir: &Path, b: &mut Book) -> u64 {
    let mut texts: Vec<&mut PText> = b.passages.iter_mut().map(|p| &mut p.text).filter(|t| !t.is_spilled() && !t.is_empty()).collect();
    if texts.is_empty() {
        return 0;
    }
    ptext::spill_all(&mut texts, &dir.join(spill::DIR)).unwrap_or(0)
}

/// 書庫建好以後，索引的段落表（和還放在記憶體裡的段落文字）放到 `dir`/library_spill 的檔案、用到才讀
/// （2026-12-17 省記憶體，見 [`spill`]）。讀到的一模一樣，找到的段落、分數不變。放不了的部分（不是 unix、寫不了檔案）照舊放在記憶體裡。
/// 段落文字最好在讀書時就一本一本放（[`spill_book_text`]），這裡只補還沒放的；只放沒有別人共用的書（共用的書要改得先複製一份，反而多佔記憶體）
pub fn spill_library(dir: &Path, books: &mut [Arc<Book>], index: &mut Index) -> Spilled {
    let sd = dir.join(spill::DIR);
    let mut text = 0;
    for b in books.iter_mut() {
        if let Some(b) = Arc::get_mut(b) {
            text += spill_book_text(dir, b);
        }
    }
    Spilled { text, postings: index.postings.spill(&sd), titles: index.title_postings.spill(&sd) }
}

fn groups_with(aliases: &[(String, String)]) -> Vec<Vec<String>> {
    let mut g: Vec<Vec<String>> = understand::seed_groups().to_vec();
    g.extend(aliases.iter().map(|(a, b)| vec![a.clone(), b.clone()]));
    g
}

type Stamp = (Option<SystemTime>, u64, u64);

/// 書庫的版本：閉環設定檔的時間、讀完的書（代號和讀完的時間）。讀書進度改目錄檔時不算（不用每次重建索引）。
fn stamp(dir: &Path) -> Stamp {
    let lp = fs::metadata(dir.join(LOOP_FILE)).ok();
    let read: String = load_catalog(dir).books.iter().filter(|m| m.status == Status::Read).map(|m| format!("{}@{};", m.id, m.read_at)).collect();
    // 老師讀完新的一批（第 19 節）也要換
    let mind = fs::metadata(dir.join(mind::DIR).join(mind::STATE)).and_then(|m| m.modified()).ok();
    (lp.as_ref().and_then(|x| x.modified().ok()), lp.map_or(0, |x| x.len()), index::fnv(&format!("{read}|{mind:?}")))
}

static CACHE: LazyLock<Mutex<HashMap<PathBuf, (Stamp, Arc<Library>)>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// 讀新書時算重點詞用的書庫：記憶體裡現成的就好（少了最近讀完的幾本，其他書的詞頻幾乎一樣），
/// 讀完的書比它多四分之一（至少 5 本）才重新載入。原本每讀完一本就整個重新載入、所有段落重新斷詞：
/// 2026-12-09 量到 153 本要 3.5 秒，一本一秒就讀完的書大部分時間花在這裡，書越多越慢。
fn library_for_reading(dir: &Path) -> Arc<Library> {
    let read = load_catalog(dir).books.iter().filter(|m| m.status == Status::Read).count();
    let cached = CACHE.lock().unwrap_or_else(PoisonError::into_inner).get(dir).map(|(_, lib)| lib.clone());
    match cached {
        Some(lib) if read <= lib.books.len() + (lib.books.len() / 4).max(5) => lib,
        _ => library(dir),
    }
}

/// 同時只載入一份書庫：第二個要用的人等第一個載完，直接用它的。2026-12-10 網頁版重開後，
/// 搜尋電子書和另一個請求同時載入，一個程式佔到 8 GB（另外 2.3 GB 換到 swap），這台電腦只有 12 GB
static LOADING: Mutex<()> = Mutex::new(());

fn cached(dir: &Path, s: &Stamp) -> Option<Arc<Library>> {
    match CACHE.lock().unwrap_or_else(PoisonError::into_inner).get(dir) {
        Some((st, lib)) if st == s => Some(lib.clone()),
        _ => None,
    }
}

/// 記憶體裡的書庫是最新的（不用重新載入）
pub fn is_loaded(dir: &Path) -> bool {
    cached(dir, &stamp(dir)).is_some()
}

/// 書庫（同一個程式共用；目錄或設定改了才重讀；同時只載入一份）
pub fn library(dir: &Path) -> Arc<Library> {
    if let Some(lib) = cached(dir, &stamp(dir)) {
        return lib;
    }
    let _one = LOADING.lock().unwrap_or_else(PoisonError::into_inner);
    let s = stamp(dir);
    if let Some(lib) = cached(dir, &s) {
        return lib;
    }
    // 舊的那份先放掉，新舊兩份不同時佔記憶體（還在用舊的那份的人用完才真的放掉）
    CACHE.lock().unwrap_or_else(PoisonError::into_inner).remove(dir);
    let lib = Arc::new(Library::load(dir));
    release_free_memory();
    CACHE.lock().unwrap_or_else(PoisonError::into_inner).insert(dir.to_path_buf(), (s, lib.clone()));
    lib
}

/// 記憶體裡有書庫、但檔案改過了：在背景先換成新的，下一次搜尋、問答不用等。2026-12-10 讀完 13 本書
/// （和讀完以後的那一圈自我測驗）以後，第一個問題等了 106 秒，因為整個書庫要重新載入。
/// 沒有人用過書庫（記憶體裡沒有）就不載入，不平白佔記憶體
fn refresh_if_loaded(dir: &Path) {
    let had = CACHE.lock().unwrap_or_else(PoisonError::into_inner).contains_key(dir);
    if had && !is_loaded(dir) {
        drop(library(dir));
    }
}

/// 這個程式到現在最多用過多少記憶體（GB；Linux 才量得到）。書庫閉環的結果會寫出來，看省記憶體的改動有沒有用（2026-12-15）
pub fn peak_memory_gb() -> Option<f64> {
    let s = fs::read_to_string("/proc/self/status").ok()?;
    let kb: f64 = s.lines().find(|l| l.starts_with("VmHWM:"))?.split_whitespace().nth(1)?.parse().ok()?;
    Some(kb / 1e6)
}

/// 把用完的記憶體還給系統：載入書庫、自我測驗時的暫存很大，Linux 的 glibc 用完不會自己還，程式一直佔著
pub fn release_free_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            // glibc 的 malloc_trim：只整理 malloc 自己沒在用的記憶體，什麼時候呼叫都安全
            safe fn malloc_trim(pad: usize) -> i32;
        }
        malloc_trim(0);
    }
}

/// 讓 glibc 把空出來的記憶體還給系統（2026-12-16）。程式一開始叫一次。
///
/// glibc 預設會「越留越多」：放掉一塊大的以後，把「直接向系統要」的門檻調高（最多 32 MB），「空著超過多少才還」的門檻
/// 跟著變成兩倍（最多 64 MB）。建索引的 8 個執行緒各有自己的一區，最後每區空著幾十 MB 不還，網頁版平常就多佔約 264 MB
/// （malloc_trim 也還不掉每區最後那一段）。這裡把兩個門檻固定：4 MB 以上直接向系統要，空出超過 1 MB 就還。
/// 只在 Linux（glibc）有作用；量的結果見 docs/LIBRARY.md「記憶體（2026-12-16）」。
pub fn tune_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            // glibc 的 mallopt：只改 malloc 的門檻，什麼時候呼叫都安全
            safe fn mallopt(param: i32, value: i32) -> i32;
        }
        const M_TRIM_THRESHOLD: i32 = -1;
        const M_MMAP_THRESHOLD: i32 = -3;
        mallopt(M_MMAP_THRESHOLD, 4 << 20);
        mallopt(M_TRIM_THRESHOLD, 1 << 20);
    }
}

/// glibc malloc 現在：（用著的, 空著的, 直接向系統要的大塊）MB。Linux 才量得到。「空著的」也算進已經還給系統的位置；
/// 空著卻沒還的（零碎）要用 RSS − 用著的 − 大塊 算
pub fn malloc_usage_mb() -> Option<(f64, f64, f64)> {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        #[repr(C)]
        struct MallInfo2 {
            arena: usize,
            ordblks: usize,
            smblks: usize,
            hblks: usize,
            hblkhd: usize,
            usmblks: usize,
            fsmblks: usize,
            uordblks: usize,
            fordblks: usize,
            keepcost: usize,
        }
        unsafe extern "C" {
            // glibc 2.33 起有；只讀統計數字
            safe fn mallinfo2() -> MallInfo2;
        }
        let m = mallinfo2();
        let mb = |x: usize| x as f64 / 1e6;
        Some((mb(m.uordblks), mb(m.fordblks), mb(m.hblkhd)))
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    {
        None
    }
}

// ---------------------------------------------------------------- 一輪閉環（決策、行動）

fn feedback_boosts(dir: &Path) -> Vec<Boost> {
    let Ok(f) = fs::File::open(dir.join(FEEDBACK_FILE)) else { return Vec::new() };
    let mut out: Vec<Boost> = Vec::new();
    for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
        let sign: i8 = match v["vote"].as_i64() {
            Some(x) if x > 0 => 1,
            Some(x) if x < 0 => -1,
            _ => continue,
        };
        let q = text::tokens(&index::clean_query(v["q"].as_str().unwrap_or("")));
        if q.is_empty() {
            continue;
        }
        for r in v["refs"].as_array().into_iter().flatten() {
            let (Some(book), Some(p)) = (r["book"].as_str(), r["passage"].as_u64()) else { continue };
            let b = Boost { q: q.clone(), book: book.to_string(), passage: p as u32, sign };
            // 同一題同一段，以最後一次的回饋為準
            out.retain(|x| !(x.q == b.q && x.book == b.book && x.passage == b.passage));
            out.push(b);
        }
    }
    out
}

/// 「有幫助」的書庫回答（同一題同一段以最後一次為準；之後按了「不是我要的」就不算）
fn feedback_helpful(dir: &Path) -> Vec<rerank::Helpful> {
    let Ok(f) = fs::File::open(dir.join(FEEDBACK_FILE)) else { return Vec::new() };
    let mut out: Vec<(rerank::Helpful, bool)> = Vec::new();
    for line in std::io::BufReader::new(f).lines().map_while(Result::ok) {
        let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
        let good = match v["vote"].as_i64() {
            Some(x) if x > 0 => true,
            Some(x) if x < 0 => false,
            _ => continue,
        };
        let q = v["q"].as_str().unwrap_or("").to_string();
        if q.trim().is_empty() {
            continue;
        }
        for r in v["refs"].as_array().into_iter().flatten() {
            let (Some(book), Some(p)) = (r["book"].as_str(), r["passage"].as_u64()) else { continue };
            let h = rerank::Helpful { q: q.clone(), book: book.to_string(), passage: p as u32 };
            out.retain(|(x, _)| x != &h);
            out.push((h, good));
        }
    }
    out.into_iter().filter(|(_, good)| *good).map(|(h, _)| h).collect()
}

fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

/// 一輪閉環：感知（出題）→ 決策（A 半挑設定、B 半關卡；新對照詞、回饋加減分）→ 行動（採用、記錄）→ 規則登記和檢驗
pub fn round(dir: &Path, store: Option<&SqliteStorage>, trigger: &str) -> Result<Round> {
    let Some(mark) = mark_round(dir, true) else {
        bail!("另一圈還在跑（等了 {} 小時），這一圈不跑", ROUND_WAIT.as_secs() / 3600)
    };
    round_marked(dir, store, trigger, mark)
}

fn round_marked(dir: &Path, store: Option<&SqliteStorage>, trigger: &str, _mark: RoundMark) -> Result<Round> {
    let r = round_inner(dir, store, trigger);
    release_free_memory();
    r
}

/// 量一圈各階段花的時間（只記下來看，不影響任何決定）
pub(crate) struct Laps {
    last: Instant,
    pub(crate) v: Vec<(String, f64)>,
}

impl Laps {
    pub(crate) fn new() -> Self {
        Laps { last: Instant::now(), v: Vec::new() }
    }

    /// 從上一次記到現在的秒數（四捨五入到 0.1 秒）記成 `name`
    pub(crate) fn lap(&mut self, name: &str) {
        let now = Instant::now();
        self.v.push((name.to_string(), ((now - self.last).as_secs_f64() * 10.0).round() / 10.0));
        self.last = now;
    }
}

/// 各階段花的時間印成一行（不到 0.5 秒的不印）
fn phases_text(v: &[(String, f64)]) -> String {
    v.iter().filter(|(_, s)| *s >= 0.5).map(|(n, s)| format!("{n} {s:.0} 秒")).collect::<Vec<_>>().join("、")
}

fn round_inner(dir: &Path, store: Option<&SqliteStorage>, trigger: &str) -> Result<Round> {
    let mut laps = Laps::new();
    let lib = Library::load(dir);
    laps.lap("載入書庫");
    let mut state = lib.state.clone();
    // 第 18 節：答案照這一圈開始時採用中的對照詞，一圈裡不換
    let quiz = index::make_quiz(&lib.index, &lib.books, &lib.defs, &lib.groups);
    laps.lap("出題");
    let mut sc = Scratch::default();
    let mut r = Round {
        at: now_text(),
        trigger: trigger.to_string(),
        books: exam_books(&lib.catalog),
        passages: lib.index.docs.len(),
        questions: quiz.len(),
        // 第 17 節第 5 條：這一圈開始時的輸入（讀完的書照載入時的目錄檔）
        inputs: round_inputs_from(&lib.catalog, dir, &lib.state),
        exam: index::EXAM,
        ..Default::default()
    };
    if state.rounds.last().is_some_and(|r| r.exam != index::EXAM) {
        r.decisions.push(
            "這一圈起考題改公平（第 18 節）：同一句問題只問一次、別本書的正確解釋也算對、沒有內容的標題不考；答對率和以前的不能直接比".into(),
        );
    }
    let measure_on = |qs: &[Question], p: Params, aliases: &[(String, String)], boosts: &[Boost], sc: &mut Scratch| {
        let groups = groups_with(aliases);
        let rt = Bm25 { index: &lib.index, params: p, groups: &groups, boosts, defs: Some(&lib.defs) };
        index::score(&rt as &dyn Retriever, &lib.index, qs, sc)
    };
    let measure = |p: Params, aliases: &[(String, String)], boosts: &[Boost], sc: &mut Scratch| measure_on(&quiz, p, aliases, boosts, sc);
    // BM25 設定的 20 組只看 A 半的成績來挑（第 10 節）；第 20 節起固定抽 5,000 題，省 6 分鐘，換不換一樣看全部 B 半
    let quiz_a: Vec<Question> = sample(quiz.iter().filter(|q| q.half == 0).cloned(), GRID_MAX, "挑設定");
    // 這一輪開始時在用的方法（AI 核心有採用的話也算進去）；決策 1–3 從只用 BM25 開始比
    // 2026-12-21：有現任時記下每題的名次，成績從名次算（和直接考一樣，index 的測試 ranks_give_the_same_score_as_scoring）；
    // 決策 1–3 都沒有改設定時，後面「現任考一次」直接用這份名次（一模一樣，省一次全部題目的重新排序）
    let start_ranks: Option<Vec<index::Rank>> =
        lib.core.as_ref().map(|c| index::ranks(&rerank::Reranker { base: lib.bm25(), core: c, books: &lib.books }, &lib.index, &quiz, c.list_len()));
    r.before = match &start_ranks {
        Some(rk) => index::score_from_ranks(&quiz, rk),
        None => index::score(lib.retriever().as_ref(), &lib.index, &quiz, &mut sc),
    };
    laps.lap("現在的方法考一次");
    let mut now = measure(state.params, &state.aliases, &state.boosts, &mut sc);
    laps.lap("只用 BM25 考一次");
    if !quiz.is_empty() {
        // 決策 1：BM25 設定（A 半挑最好的，B 半要進步 1 個百分點以上、B 半至少 30 題才換）
        let mut best = (state.params, measure_on(&quiz_a, state.params, &state.aliases, &state.boosts, &mut sc).a.recall());
        for k1 in index::K1_GRID {
            for b in index::B_GRID {
                let p = Params { k1, b };
                if p == state.params {
                    continue;
                }
                let s = measure_on(&quiz_a, p, &state.aliases, &state.boosts, &mut sc);
                if s.a.recall() > best.1 + 1e-12 {
                    best = (p, s.a.recall());
                }
            }
        }
        r.grid_best = Some(best.0);
        laps.lap("BM25 的 20 組設定（A 半）");
        if best.0 != state.params {
            let s = measure(best.0, &state.aliases, &state.boosts, &mut sc);
            if s.b.n >= GATE_MIN_B && s.b.recall() - now.b.recall() >= GATE_SWITCH - 1e-12 {
                r.decisions.push(format!(
                    "找段落的設定換成 k1 {}、b {}：B 半答對率 {} → {}（進步 1 個百分點以上才換）",
                    best.0.k1,
                    best.0.b,
                    pct(now.b.recall()),
                    pct(s.b.recall())
                ));
                state.params = best.0;
                now = s;
            } else if s.b.n < GATE_MIN_B {
                r.decisions.push(format!("A 半覺得 k1 {}、b {} 比較好，但 B 半只有 {} 題（要 30 題），先不換", best.0.k1, best.0.b, s.b.n));
            } else {
                r.decisions.push(format!(
                    "A 半覺得 k1 {}、b {} 比較好，但 B 半答對率 {} → {}，沒有進步 1 個百分點，不換",
                    best.0.k1,
                    best.0.b,
                    pct(now.b.recall()),
                    pct(s.b.recall())
                ));
            }
        } else {
            r.decisions.push(format!("找段落的設定維持 k1 {}、b {}（試過 20 種，現在的最好）", state.params.k1, state.params.b));
        }
        laps.lap("BM25 設定換不換");
        // 決策 2：書裡新學到的中外文對照（B 半退步不到 0.5 個百分點才採用）
        let have: HashSet<(String, String)> = state.aliases.iter().cloned().collect();
        let mut cands: Vec<(String, String)> = lib.books.iter().flat_map(|b| b.aliases.iter().cloned()).filter(|a| !have.contains(a)).collect();
        cands.sort();
        cands.dedup();
        if !cands.is_empty() {
            let mut with = state.aliases.clone();
            with.extend(cands.iter().cloned());
            let s = measure(state.params, &with, &state.boosts, &mut sc);
            if s.b.recall() >= now.b.recall() - GATE_KEEP {
                r.decisions.push(format!("採用書裡學到的 {} 組中外文對照（B 半答對率 {} → {}）", cands.len(), pct(now.b.recall()), pct(s.b.recall())));
                state.aliases = with;
                now = s;
            } else {
                r.decisions.push(format!("書裡學到的 {} 組中外文對照讓 B 半退步（{} → {}），不採用", cands.len(), pct(now.b.recall()), pct(s.b.recall())));
            }
        }
        laps.lap("中外文對照");
        // 決策 3：回饋（有幫助／不是我要的）變成加減分
        let fb: Vec<Boost> = feedback_boosts(dir).into_iter().filter(|b| !state.boosts.contains(b)).collect();
        if !fb.is_empty() {
            let mut with: Vec<Boost> = state.boosts.clone();
            for b in &fb {
                with.retain(|x| !(x.q == b.q && x.book == b.book && x.passage == b.passage));
                with.push(b.clone());
            }
            let s = measure(state.params, &state.aliases, &with, &mut sc);
            if s.b.recall() >= now.b.recall() - GATE_KEEP {
                r.decisions.push(format!("採用 {} 則回饋的加減分（B 半答對率 {} → {}）", fb.len(), pct(now.b.recall()), pct(s.b.recall())));
                state.boosts = with;
                now = s;
            } else {
                r.decisions.push(format!("{} 則回饋的加減分讓 B 半退步，不採用", fb.len()));
            }
        }
        laps.lap("回饋加減分");
        // 決策 4：AI 核心（純 Rust 小神經網路）重新排序，一代接一代（第 7、8 節）：
        // 挑戰者從現任接著訓練；挑戰者、現任都要比只用 BM25 高 1 個百分點以上（B 半至少 30 題）才能用；
        // 兩個都過，挑戰者要在 B 半比現任多答對至少 1 題才換
        let groups = groups_with(&state.aliases);
        let boosts = state.boosts.clone();
        let base = Bm25 { index: &lib.index, params: state.params, groups: &groups, boosts: &boosts, defs: Some(&lib.defs) };
        // 第 20 節第 4 條：現任上線以後才讀進來的書，出的題目夠多了，就和上一代再比一次；上一代比較好就換回去
        if let Some(text) = recheck_core(dir, &mut state, &quiz, &lib, base, RECHECK_MIN)? {
            r.decisions.push(text);
            laps.lap("複查上一代");
        }
        let champion = core_model(&state);
        let helpful = feedback_helpful(dir);
        // 第 9 節以前上線的世代：從每一輪的紀錄補進家譜（那時的配方都是第 7 節的配方，一次就好）
        if state.lineage.is_empty() {
            for r in &state.rounds {
                for c in r.core.iter().filter(|c| c.adopted) {
                    state.lineage.push(Lineage {
                        generation: c.generation,
                        parent: c.parent,
                        genome: rerank::legacy_genome().describe(),
                        mutation: String::new(),
                        adopted_at: r.at.clone(),
                        b_base: c.b_base,
                        b_nn: c.b_nn,
                        b_champion: c.b_champion,
                        exam: r.exam,
                    });
                }
            }
        }
        // 自我進化（第 9 節）：現任的配方＋5 個突變，A1 訓練、A2 挑出挑戰者；突變的經驗越常贏越常被挑
        // 第 20 節第 5 條：再看平均進步多少和新鮮度
        let state_now = state.clone();
        let stats = |o: evolve::Op| op_stats(&state_now, o.key());
        // 第 15 節：種子再加上前一圈的時間和記錄的圈數；題目和上一圈一樣時，換代要 t ≥ 3
        let seed = round_seed(state.core_gen, quiz.len(), r.books, &state.rounds);
        let (gate_t, same) = round_gate(quiz.len(), r.books, &state.rounds);
        // 第 20 節第 2 條：同一種考題考到第幾個挑戰者，門檻跟著變高
        let nth = trials::count(&trials::load(dir), trials::READING, &exam_name()) + 1;
        let gate_t = gate_t.max(trials::bar(nth));
        let elite: Vec<Genome> = state.elite.iter().filter_map(|t| Genome::from_text(t, rerank::N_FEAT)).collect();
        // 第 13 節：之前連續幾圈沒換代（3 圈以上就放大突變）
        let stuck = stuck_rounds(&state.rounds);
        // 第 18 節第 5 條：同一份題目、同一個現任已經試過的配方，不再試
        let tried = tried_recipes(quiz.len(), r.books, champion.as_ref().map(|c| c.1), &state.rounds);
        let ev = rerank::evolve(&base, &lib.books, &quiz, champion.as_ref().map(|c| &c.0), &helpful, &stats, &elite, &tried, seed, stuck);
        laps.lap("AI 核心演化");
        for (ops, gain) in &ev.ops {
            for o in ops {
                learn_op(&mut state, o.key(), *gain);
            }
        }
        for gain in &ev.cross {
            learn_op(&mut state, "cross", *gain);
        }
        let (net, mut rep) = (ev.core, ev.report);
        (rep.nth, rep.gate_t) = (nth, gate_t);
        // 名人堂：記下這一圈 A2 的第一名（最多 6 個，舊的先拿掉）
        if !rep.genome_text.is_empty() && !state.elite.contains(&rep.genome_text) {
            state.elite.push(rep.genome_text.clone());
            let n = state.elite.len();
            if n > 6 {
                state.elite.drain(..n - 6);
            }
        }
        rep.parent = champion.as_ref().filter(|_| rep.trained).map(|c| c.1);
        // 現任、挑戰者各考一次（每題記名次：算 recall@3，也拿來一題一題比）
        // 各用自己的候選（第 12、13 節：段數＋補上的鄰段）；答案不在裡面的算 0
        let unchanged = state.params == lib.state.params && state.aliases == lib.state.aliases && state.boosts == lib.state.boosts;
        let champ_r = champion.as_ref().map(|(c, _)| match start_ranks {
            Some(rk) if unchanged && lib.core.as_ref().is_some_and(|lc| lc.net == c.net && lc.genome == c.genome) => rk,
            _ => index::ranks(&rerank::Reranker { base, core: c, books: &lib.books }, &lib.index, &quiz, c.list_len()),
        });
        let chall_r = net.as_ref().map(|c| index::ranks(&rerank::Reranker { base, core: c, books: &lib.books }, &lib.index, &quiz, c.list_len()));
        let champ_s = champ_r.as_ref().map(|r| index::score_from_ranks(&quiz, r));
        let chall_s = chall_r.as_ref().map(|r| index::score_from_ranks(&quiz, r));
        let paired = match (&champ_r, &chall_r) {
            (Some(a), Some(b)) => Some(index::paired_rr(&quiz, a, b)),
            _ => None,
        };
        rep.paired = paired;
        laps.lap("現任和挑戰者各考一次");
        // 第 20 節第 3 條：假考生也考 B 半（固定抽一些題目）；它沒有明顯比現任差，就是考題或程式有漏洞，這一圈誰都不換
        rep.fake_t = ev.fake.as_ref().zip(champion.as_ref()).map(|(fake, (champ, _))| {
            let some = sample(quiz.iter().filter(|q| q.half == 1).cloned(), FAKE_MAX, "假考生");
            let on = |c: &rerank::Core| index::ranks(&rerank::Reranker { base, core: c, books: &lib.books }, &lib.index, &some, c.list_len());
            index::paired_rr(&some, &on(champ), &on(fake)).t
        });
        let fooled = rep.fake_t.is_some_and(|t| t > -GATE_T);
        laps.lap("假考生考一次");
        // 第 14 節：B 半每種題型各自一題一題比
        rep.kinds = match (&champ_r, &chall_r) {
            (Some(a), Some(b)) => index::paired_by_kind(&quiz, a, b),
            _ => Vec::new(),
        };
        let worse: Vec<String> =
            rep.kinds.iter().filter(|k| k.n >= GATE_KIND_MIN && k.diff < 0.0 && k.t <= -GATE_T).map(|k| format!("{}（t = {:.2}）", k.kind, k.t)).collect();
        let worse_text = worse.join("、");
        (rep.a_base, rep.b_base, rep.b_n) = (now.a.recall(), now.b.recall(), now.b.n);
        if let Some(s) = &chall_s {
            (rep.a_nn, rep.b_nn) = (s.a.recall(), s.b.recall());
        }
        rep.b_champion = champ_s.as_ref().map(|s| s.b.recall());
        let pass = |s: &QuizScore| s.b.n >= GATE_MIN_B && s.b.recall() - now.b.recall() >= GATE_SWITCH - 1e-12;
        let champ_ok = champ_s.as_ref().is_some_and(pass);
        let chall_ok = chall_s.as_ref().is_some_and(pass);
        // 第 10 節：兩個都過 BM25 關卡時，挑戰者要一題一題比、統計上站得住地比現任好（倒數名次平均 > 0、t ≥ 2）才換
        // 第 14 節：而且每種題型（B 半 ≥ 300 題）都不能明顯變差
        // 第 15 節：題目和上一圈一樣時 t ≥ 3
        let better = paired.is_some_and(|p| p.diff > 0.0 && p.t >= gate_t) && worse.is_empty();
        let b = |s: &Option<QuizScore>| s.as_ref().map_or("—".to_string(), |s| pct(s.b.recall()));
        let mut scores = format!("B 半答對率：BM25 {}、現任 {}、挑戰者 {}", pct(now.b.recall()), b(&champ_s), b(&chall_s));
        if let Some(p) = paired {
            let same = if same { "；題目和上一圈一樣" } else { "" };
            scores.push_str(&format!(
                "；B 半平均倒數名次：現任 {:.4}、挑戰者 {:.4}（t = {:.2}，第 {nth} 個挑戰者要 ≥ {gate_t:.2}{same}）",
                p.mrr_a, p.mrr_b, p.t
            ));
        }
        if let Some(t) = rep.fake_t {
            scores.push_str(&format!("；答案被調包的假考生 t = {t:.1}（{}）", if fooled { "沒有考壞，考題有漏洞" } else { "考壞了，考題沒問題" }));
        }
        if !rep.kinds.is_empty() {
            let rate = |hit: usize, n: usize| if n == 0 { "—".to_string() } else { pct(hit as f64 / n as f64) };
            let each: Vec<String> = rep.kinds.iter().map(|k| format!("{} {} → {}（t = {:.2}）", k.kind, rate(k.hit_a, k.n), rate(k.hit_b, k.n), k.t)).collect();
            scores.push_str(&format!("；各題型（B 半答對率，現任 → 挑戰者）：{}", each.join("、")));
        }
        if chall_ok && (!champ_ok || better) && !fooled {
            state.core_gen += 1;
            rep.generation = state.core_gen;
            rep.used = "挑戰者".into();
            rep.adopted = true;
            rep.note = match &champion {
                Some((_, g)) if champ_ok => format!("第 {} 代上線（從第 {g} 代來，B 半一題一題比統計上比較好，也比 BM25 高 1 個百分點以上）；{scores}", state.core_gen),
                Some((_, g)) => format!("第 {} 代上線（第 {g} 代已經沒有比 BM25 好）；{scores}", state.core_gen),
                None => format!("第 {} 代上線（比 BM25 高 1 個百分點以上）；{scores}", state.core_gen),
            };
            let s = chall_s.clone().unwrap_or_default();
            let model = net.as_ref().map(|c| c.net.to_text()).unwrap_or_default();
            let genome = net.as_ref().map(|c| c.genome.to_text()).unwrap_or_default();
            let at = now_text();
            state.lineage.push(Lineage {
                generation: state.core_gen,
                parent: rep.parent,
                genome: rep.genome.clone(),
                mutation: rep.mutation.clone(),
                adopted_at: at.clone(),
                b_base: rep.b_base,
                b_nn: rep.b_nn,
                b_champion: rep.b_champion,
                exam: index::EXAM,
            });
            let n = state.lineage.len();
            if n > 100 {
                state.lineage.drain(..n - 100);
            }
            // 第 20 節第 4 條：留著上一代，之後用新讀的書複查
            let old = state.core.insert(rerank::JOB.into(), CoreModel { model, generation: state.core_gen, adopted_at: at, report: rep.clone(), genome });
            match old {
                Some(old) if champ_ok => state.core_prev.insert(rerank::JOB.into(), old),
                _ => state.core_prev.remove(rerank::JOB),
            };
            now = s;
        } else if champ_ok {
            let g = champion.as_ref().map_or(0, |c| c.1);
            rep.generation = g;
            rep.used = "現任".into();
            rep.note = if fooled {
                format!("留下第 {g} 代（答案被調包的假考生沒有考壞，考題或程式有漏洞，這一圈誰都不換）；{scores}")
            } else if rep.trained && !worse.is_empty() && paired.is_some_and(|p| p.diff > 0.0 && p.t >= gate_t) {
                format!("留下第 {g} 代（挑戰者整體比較好，但 {worse_text} 明顯變差，不能顧此失彼）；{scores}")
            } else if rep.trained {
                format!("留下第 {g} 代（挑戰者在 B 半沒有統計上站得住的進步）；{scores}")
            } else {
                format!("留下第 {g} 代（{}）；{scores}", rep.note)
            };
            now = champ_s.clone().unwrap_or_default();
        } else {
            rep.generation = 0;
            rep.used = "BM25".into();
            rep.note = if rep.trained || champion.is_some() {
                format!("只用 BM25（AI 核心沒有比 BM25 高 1 個百分點，或 B 半不到 {GATE_MIN_B} 題）；{scores}")
            } else {
                format!("只用 BM25（{}）", rep.note)
            };
            state.core.remove(rerank::JOB);
        }
        r.decisions.push(format!("AI 核心（{}）：{}", rerank::JOB_NAME, rep.note));
        // 第 20 節第 1 條：每一個上考場的挑戰者都記一筆，沒過的也記
        if rep.trained {
            let what = if rep.mutation.is_empty() { "現任的配方接著學" } else { &rep.mutation };
            trials::append(
                dir,
                &trials::Trial {
                    at: now_text(),
                    core: trials::READING.into(),
                    exam: exam_name(),
                    kind: "換代".into(),
                    what: what.into(),
                    tried: rep.population.len(),
                    diff: paired.map(|p| p.diff),
                    t: paired.map(|p| p.t),
                    bar: Some(gate_t),
                    fake_t: rep.fake_t,
                    passed: rep.adopted,
                    note: format!("{}第 {} 代", if rep.adopted { "換成" } else { "留下" }, rep.generation),
                    late: false,
                },
            )?;
        }
        r.core.push(rep);
    } else {
        r.decisions.push("書庫還沒有讀好的書，沒有題目可以考".into());
        state.core.remove(rerank::JOB);
    }
    r.after = now;
    r.params = state.params;
    r.aliases = state.aliases.len();
    r.boosts = state.boosts.len();
    // 規則：先登記、再檢驗一次；之後每晚更新上線成績
    if let Some(store) = store {
        let (reg, tested) = rule_tests(dir, store, &lib.books)?;
        r.rules_registered = reg;
        r.rules_tested = tested;
    }
    laps.lap("規則");
    // 第 20 節第 6 條：懂意思的第二層也進化一圈（過了第 19 節的考試才有）。做不成只記下來，不影響這一圈的其他結果
    if let Some(core) = &lib.core
        && lib.mind.as_ref().is_some_and(|m| m.net.is_some())
    {
        let base = rerank::Reranker { base: lib.bm25(), core, books: &lib.books };
        match mindfit::round(dir, &lib, &base, round_seed(state.core_gen, quiz.len(), r.books, &state.rounds)) {
            Ok(Some(text)) => r.decisions.push(text),
            Ok(None) => {}
            Err(e) => r.decisions.push(format!("懂意思（第二層）：這一圈沒做成（{e:#}），照舊")),
        }
        mind::dismiss();
        laps.lap("懂意思");
    }
    r.phases = laps.v;
    // 行動：存下採用的設定和這一輪的紀錄（最多留 200 輪）
    let mut fresh = load_state(dir);
    fresh.params = state.params;
    fresh.aliases = state.aliases;
    fresh.boosts = state.boosts;
    fresh.core = state.core;
    fresh.core_gen = state.core_gen;
    fresh.evo_ops = state.evo_ops;
    fresh.lineage = state.lineage;
    fresh.elite = state.elite;
    fresh.evo_gain = state.evo_gain;
    fresh.core_prev = state.core_prev;
    fresh.rechecked = state.rechecked;
    fresh.rounds.push(r.clone());
    let n = fresh.rounds.len();
    if n > 200 {
        fresh.rounds.drain(..n - 200);
    }
    with_lock(dir, || write_json(&dir.join(LOOP_FILE), &fresh, true))?;
    Ok(r)
}

/// 第 20 節第 4 條「複查」：留著的上一代和現任，用現任上線以後才讀進來的書出的 B 半題目再比一次。
/// 題目不到 `min` 題先不查；每一代只查一次。上一代明顯比較好（t ≥ 2）就換回去。有查才回傳說明
fn recheck_core(dir: &Path, state: &mut LoopState, quiz: &[Question], lib: &Library, base: Bm25, min: usize) -> Result<Option<String>> {
    let (Some(now), Some(prev)) = (state.core.get(rerank::JOB).cloned(), state.core_prev.get(rerank::JOB).cloned()) else { return Ok(None) };
    if state.rechecked == now.generation {
        return Ok(None);
    }
    let some = fresh_questions(quiz, &lib.catalog, &now.adopted_at);
    if some.len() < min {
        return Ok(None);
    }
    let (Some(a), Some(b)) = (to_core(&now), to_core(&prev)) else { return Ok(None) };
    let on = |c: &rerank::Core| index::ranks(&rerank::Reranker { base, core: c, books: &lib.books }, &lib.index, &some, c.list_len());
    let p = index::paired_rr(&some, &on(&a), &on(&b));
    let back = p.diff > 0.0 && p.t >= GATE_T;
    state.rechecked = now.generation;
    state.core_prev.remove(rerank::JOB);
    trials::append(
        dir,
        &trials::Trial {
            at: now_text(),
            core: trials::READING.into(),
            exam: exam_name(),
            kind: "複查".into(),
            what: format!("第 {} 代和第 {} 代，用之後才讀進來的書的 {} 題", now.generation, prev.generation, p.n),
            diff: Some(-p.diff),
            t: Some(-p.t),
            bar: Some(-GATE_T),
            passed: !back,
            note: if back { format!("換回第 {} 代", prev.generation) } else { format!("留下第 {} 代", now.generation) },
            ..Default::default()
        },
    )?;
    let text = format!(
        "複查：用第 {} 代上線以後才讀進來的書出的 {} 題，和第 {} 代再比一次（平均倒數名次 {:.4} 對 {:.4}，t = {:.2}）：{}",
        now.generation,
        p.n,
        prev.generation,
        p.mrr_a,
        p.mrr_b,
        -p.t,
        if back { format!("上一代比較好，換回第 {} 代", prev.generation) } else { "沒有變差，照舊".to_string() }
    );
    if back {
        state.lineage.push(Lineage {
            generation: prev.generation,
            parent: Some(now.generation),
            genome: prev.report.genome.clone(),
            mutation: "複查後換回".into(),
            adopted_at: now_text(),
            b_base: prev.report.b_base,
            b_nn: prev.report.b_nn,
            b_champion: None,
            exam: index::EXAM,
        });
        state.core.insert(rerank::JOB.into(), prev);
    }
    Ok(Some(text))
}

/// 分兩段跑時（[`learn_held`]）後段補做的規則檢驗，條數和時間補進這一圈的紀錄。
/// 用 [`library`] 載入的那份書，後面重問、大腦考題也用同一份，不會多載入一次
fn late_rules(dir: &Path, store: &SqliteStorage, r: &mut Round) -> Result<()> {
    let mut laps = Laps::new();
    let lib = library(dir);
    laps.lap("後段載入書庫");
    (r.rules_registered, r.rules_tested) = rule_tests(dir, store, &lib.books)?;
    laps.lap("規則");
    r.phases.retain(|(n, _)| n != "規則"); // 前段沒有做規則，記的是 0 秒
    r.phases.extend(laps.v);
    with_lock(dir, || {
        let mut state = load_state(dir);
        if let Some(x) = state.rounds.iter_mut().rev().find(|x| x.at == r.at && x.trigger == r.trigger) {
            *x = r.clone();
        }
        write_json(&dir.join(LOOP_FILE), &state, true)
    })
}

/// 書裡的規則登記、檢驗；回傳（這次新登記幾條, 這次檢驗幾條）
fn rule_tests(dir: &Path, store: &SqliteStorage, books: &[Arc<Book>]) -> Result<(usize, usize)> {
    let today = Local::now().date_naive();
    let mut reg = load_registry(dir);
    let mut registered = 0;
    for b in books {
        for f in &b.rules {
            let Some(spec) = &f.spec else { continue };
            let key = spec.key();
            let src = rules::Source { book: b.id.clone(), title: b.title.clone(), sentence: f.text.clone() };
            if let Some(t) = reg.tests.iter_mut().find(|t| t.key == key) {
                if !t.sources.iter().any(|s| s.book == src.book && s.sentence == src.sentence) && t.sources.len() < 20 {
                    t.sources.push(src);
                }
                continue;
            }
            reg.tests.push(rules::Registered {
                key,
                spec: spec.clone(),
                text: spec.describe(),
                registered_on: today,
                sources: vec![src],
                ran_on: None,
                valid: None,
                later: None,
                passed: None,
                live: None,
            });
            registered += 1;
        }
    }
    // 先存登記（還沒有結果），再檢驗
    with_lock(dir, || write_json(&dir.join(RULES_FILE), &reg, true))?;
    if reg.tests.is_empty() {
        return Ok((registered, 0));
    }
    let specs: Vec<&understand::RuleSpec> = reg.tests.iter().map(|t| &t.spec).collect();
    let cols = rules::needed_cols(&specs);
    let frame = rules::Frame::load(store, &cols, NaiveDate::from_ymd_opt(2015, 1, 1).expect("固定的日期"))?;
    if frame.rows.is_empty() {
        return Ok((registered, 0));
    }
    let mut tested = 0;
    for t in reg.tests.iter_mut() {
        if t.ran_on.is_none() {
            rules::run_once(t, &frame, today);
            tested += 1;
        }
        rules::update_live(t, &frame);
    }
    with_lock(dir, || write_json(&dir.join(RULES_FILE), &reg, true))?;
    Ok((registered, tested))
}

// ---------------------------------------------------------------- 回饋、紀錄

fn append_line(path: &Path, v: &Value, cap: usize) -> Result<()> {
    let _g = LOCAL.lock().unwrap_or_else(PoisonError::into_inner);
    let mut f = OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{}", serde_json::to_string(v)?)?;
    drop(f);
    // 太長就留最後 cap 行
    if cap > 0
        && let Ok(text) = fs::read_to_string(path)
    {
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() > cap + cap / 10 {
            let keep = lines[lines.len() - cap..].join("\n") + "\n";
            let tmp = path.with_extension("tmp");
            fs::write(&tmp, keep)?;
            fs::rename(&tmp, path)?;
        }
    }
    Ok(())
}

/// 大腦每次回答都記一行（換個說法學習用；最多留 2000 行）
pub fn log_ask(dir: &Path, q: &str, kind: &str, answered: bool, refs: &[(String, u32)]) {
    let v = json!({
        "at": Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "q": q.chars().take(300).collect::<String>(),
        "kind": kind,
        "answered": answered,
        "refs": refs.iter().map(|(b, p)| json!({"book": b, "passage": p})).collect::<Vec<_>>(),
    });
    let _ = append_line(&dir.join(LOG_FILE), &v, 2000);
}

/// 「有幫助」／「不是我要的」
pub fn record_feedback(dir: &Path, v: &Value) -> Result<Value> {
    let q: String = v["q"].as_str().unwrap_or("").chars().take(300).collect();
    let vote = match v["vote"].as_i64() {
        Some(x) if x > 0 => 1,
        Some(x) if x < 0 => -1,
        _ => bail!("vote 要是 1 或 -1"),
    };
    if q.trim().is_empty() {
        bail!("沒有問題");
    }
    let refs: Vec<Value> = v["refs"]
        .as_array()
        .into_iter()
        .flatten()
        .take(10)
        .filter_map(|r| {
            let book = r["book"].as_str()?;
            let p = r["passage"].as_u64()?;
            (book.len() <= 40 && book.chars().all(|c| c.is_ascii_alphanumeric())).then(|| json!({"book": book, "passage": p}))
        })
        .collect();
    let line = json!({
        "at": Local::now().format("%Y-%m-%dT%H:%M:%S").to_string(),
        "q": q,
        "kind": v["kind"].as_str().unwrap_or("").chars().take(40).collect::<String>(),
        "headline": v["headline"].as_str().unwrap_or("").chars().take(200).collect::<String>(),
        "vote": vote,
        "refs": refs,
    });
    append_line(&dir.join(FEEDBACK_FILE), &line, 5000)?;
    Ok(json!({"ok": true, "note": "收到，今晚的自我測驗會試著用這個回饋調整；讓答對率變差就不採用"}))
}

/// 問題裡的股票代號、數字、燈號（換個說法學習時，兩題要一樣）
fn entities(q: &str) -> (Vec<String>, Vec<String>) {
    let f = text::fold_str(q);
    let mut nums = Vec::new();
    let mut cur = String::new();
    for c in f.chars().chain(std::iter::once(' ')) {
        if c.is_ascii_digit() || (c == '.' && !cur.is_empty()) {
            cur.push(c);
        } else if !cur.is_empty() {
            nums.push(std::mem::take(&mut cur));
        }
    }
    let lights: Vec<String> = ["深紅", "淺紅", "深綠", "淺綠", "紅", "綠", "灰"]
        .iter()
        .filter(|l| f.contains(**l))
        .map(|l| l.to_string())
        .collect::<Vec<_>>();
    // 「深紅」裡有「紅」：只留最長的
    let lights: Vec<String> = lights.iter().filter(|l| !lights.iter().any(|o| o.len() > l.len() && o.contains(l.as_str()))).cloned().collect();
    nums.sort();
    (nums, lights)
}

#[derive(Debug, Deserialize)]
struct LogLine {
    at: String,
    q: String,
    #[serde(default)]
    answered: bool,
}

/// 從大腦紀錄學「換個說法」：問不到（或按了「不是我要的」）的問題，3 分鐘內換個說法問到了，
/// 而且兩題的股票代號、數字、燈號一樣（docs/preregistration/reading_loop.md 第 5 節）
pub fn mine_rephrases(dir: &Path) -> Vec<Rephrase> {
    let Ok(text) = fs::read_to_string(dir.join(LOG_FILE)) else { return Vec::new() };
    let lines: Vec<LogLine> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
    let bad: HashSet<String> = fs::read_to_string(dir.join(FEEDBACK_FILE))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|v| v["vote"].as_i64() == Some(-1))
        .filter_map(|v| v["q"].as_str().map(str::to_string))
        .collect();
    let t = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%H:%M:%S").ok();
    let mut out: Vec<Rephrase> = Vec::new();
    for w in lines.windows(2) {
        let (a, b) = (&w[0], &w[1]);
        let missed = !a.answered || bad.contains(&a.q);
        let (Some(ta), Some(tb)) = (t(&a.at), t(&b.at)) else { continue };
        let secs = (tb - ta).num_seconds();
        if missed && b.answered && (0..=180).contains(&secs) && a.q.trim() != b.q.trim() && entities(&a.q) == entities(&b.q) {
            let from = index::clean_query(&a.q);
            if from.is_empty() || out.iter().any(|r| r.from == from) {
                continue;
            }
            out.push(Rephrase { from, to: b.q.clone(), learned_at: now_text() });
        }
    }
    out
}

// ---------------------------------------------------------------- 每晚

/// 大腦的固定考題：（問題, 回答的種類要以這個開頭）
pub const SELF_TEST: &[(&str, &str)] = &[
    ("大盤燈號", "market"),
    ("2330", "stock"),
    ("台積電", "stock"),
    ("讀了多少書", "books"),
    ("書庫", "library"),
    ("系統健康", "health"),
    ("做多名單", "list"),
    ("權證", "list"),
    ("你會什麼", "help"),
];

/// 每晚：讀完排隊的書 → 一輪閉環 → 學換個說法 → 重問以前問不到的 → 大腦固定考題。回傳要印的幾行人話。
pub fn learn(dir: &Path, store: &SqliteStorage) -> Result<Vec<String>> {
    learn_as(dir, store, NIGHTLY_TRIGGER)
}

/// 和 [`learn`] 一樣，但這一圈的原因（記在紀錄裡）由呼叫的人給，例如手動跑的「手動：第 12 節第一次」
pub fn learn_as(dir: &Path, store: &SqliteStorage, trigger: &str) -> Result<Vec<String>> {
    learn_held(dir, store, trigger, None)
}

/// 和 [`learn_as`] 一樣，但可以分成前後兩段（2026-12-22 起每晚這樣跑，前段和同步同時跑）：
/// - 前段：讀排隊的書、一輪閉環（出題、考試、AI 核心演化）。只讀書庫的檔案、不讀股市資料，提早跑結果一樣。
/// - 後段：書裡的規則檢驗（讀當天的個股面板）、換個說法、重問以前問不到的、大腦固定考題（讀當天的頁面資料）。
///
/// 前段做完、存好以後叫 `hold` 等著：它回 true（當天的資料都寫好了）才做後段；回 false（每日更新中途停了，資料不完整）
/// 就到這裡為止，前段的結果已經存好。給 `None` 就一路做完
pub fn learn_held(dir: &Path, store: &SqliteStorage, trigger: &str, hold: Option<&dyn Fn() -> bool>) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    // 感知：排隊的書。網頁版（或桌面程式）開著就交給它的背景工作讀，這裡不搶；
    // 沒開的時候這裡讀，最多讀 LEARN_READ_BUDGET（讀完手上那本才停），剩下的下次再讀
    let waiting = |dir: &Path| load_catalog(dir).books.iter().filter(|m| matches!(m.status, Status::Queued | Status::Reading)).count();
    if worker_alive(dir) {
        let n = waiting(dir);
        if n > 0 {
            lines.push(format!("網頁版正在讀排隊的書（還有 {n} 本），交給它讀；它讀完這一批會自己跑一圈"));
        }
    } else {
        let start = Instant::now();
        while start.elapsed() < LEARN_READ_BUDGET {
            let Some(id) = next_job(dir) else { break };
            match read_one(dir, &id) {
                Some(title) => lines.push(format!("讀了《{title}》")),
                None => lines.push(format!("{id} 沒有讀成（原因寫在書庫頁面）")),
            }
        }
        let n = waiting(dir);
        if n > 0 {
            lines.push(format!("還有 {n} 本排隊，下次再讀（每晚最多讀 {} 分鐘；開著網頁版會一直讀）", LEARN_READ_BUDGET.as_secs() / 60));
        }
    }
    // 第 17 節第 6 條：自動的一圈沒有新東西就不跑（手動的一定跑）
    let idle = idle_reason(dir, trigger);
    let mut done = match idle {
        Some(_) => None,
        // 分兩段跑時，規則檢驗留到後段
        None => Some(round(dir, hold.is_none().then_some(store), trigger)?),
    };
    let go = hold.is_none_or(|wait| wait());
    if go
        && hold.is_some()
        && let Some(r) = &mut done
    {
        late_rules(dir, store, r)?;
    }
    if let Some(why) = idle {
        lines.push(format!("自我測驗：{why}"));
    }
    if let Some(r) = done {
        lines.push(format!(
            "自我測驗：{} 本書、{} 段、{} 題；B 半答對率 {} → {}",
            r.books,
            r.passages,
            r.questions,
            pct(r.before.b.recall()),
            pct(r.after.b.recall())
        ));
        lines.extend(r.decisions.iter().cloned());
        lines.push(format!("規則：這次新登記 {} 條、檢驗 {} 條", r.rules_registered, r.rules_tested));
        if !r.phases.is_empty() {
            lines.push(format!("各階段：{}", phases_text(&r.phases)));
        }
        for c in r.core.iter().filter(|c| !c.phases.is_empty()) {
            lines.push(format!("AI 核心演化裡面：{}", phases_text(&c.phases)));
        }
    }
    if !go {
        lines.push("每日更新中途停了：規則檢驗、重問以前問不到的、大腦固定考題這次不做（前面的結果已經存好）".into());
        return Ok(lines);
    }
    // 換個說法
    let mut state = load_state(dir);
    let mined = mine_rephrases(dir);
    let mut added = 0;
    for m in mined {
        if !state.rephrases.iter().any(|x| x.from == m.from) {
            state.rephrases.push(m);
            added += 1;
        }
    }
    if added > 0 {
        lines.push(format!("學到 {added} 個換個說法（問不到的問題，換句話問到了）"));
    }
    with_lock(dir, || write_json(&dir.join(LOOP_FILE), &state, true))?;
    // 重問以前問不到的、大腦固定考題
    let brain = crate::brain::Brain::load(dir);
    let ctx = crate::brain::BrainCtx::default();
    let unknown: Vec<String> = fs::read_to_string(dir.join(crate::brain::UNKNOWN_FILE))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter_map(|v| v["q"].as_str().map(str::to_string))
        .collect();
    let mut rc = Recheck { at: now_text(), total: unknown.len(), ..Default::default() };
    for q in &unknown {
        let a = brain.ask(q, &ctx);
        if a.kind != "unknown" {
            rc.answered += 1;
            if rc.examples.len() < 5 {
                rc.examples.push(format!("{q} → {}", a.headline));
            }
        }
    }
    if rc.total > 0 {
        lines.push(format!("以前問不到的 {} 題，現在問得到 {} 題", rc.total, rc.answered));
    }
    let mut st = SelfTest { at: now_text(), total: SELF_TEST.len(), ..Default::default() };
    for (q, want) in SELF_TEST {
        let a = brain.ask(q, &ctx);
        if a.kind.starts_with(want) {
            st.passed += 1;
        } else {
            st.failed.push(format!("{q}（答成 {}）", a.kind));
        }
    }
    lines.push(format!("大腦固定考題：{}/{} 題答對種類", st.passed, st.total));
    let mut state = load_state(dir);
    state.selftest = Some(st);
    state.recheck = Some(rc);
    with_lock(dir, || write_json(&dir.join(LOOP_FILE), &state, true))?;
    Ok(lines)
}

// ---------------------------------------------------------------- 給頁面和大腦

/// 書裡找到的一段
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Hit {
    pub book: String,
    pub title: String,
    pub chapter: String,
    pub page: u32,
    pub passage: u32,
    pub score: f64,
    /// 問題的詞有幾成出現在這段（0–1）
    pub coverage: f64,
    pub text: String,
}

/// 在書庫裡找（最多 `k` 段）
pub fn search(dir: &Path, q: &str, k: usize) -> Vec<Hit> {
    let lib = library(dir);
    search_in(&lib, q, k)
}

pub fn search_in(lib: &Library, q: &str, k: usize) -> Vec<Hit> {
    if lib.books.is_empty() {
        return Vec::new();
    }
    let base: Vec<String> = {
        let mut t = text::tokens(&index::clean_query(q));
        t.sort();
        t.dedup();
        t
    };
    let qt = index::query_tokens(q, &lib.groups);
    let mut sc = Scratch::default();
    lib.retriever()
        .search(q, k, &mut sc)
        .into_iter()
        .map(|(d, score)| {
            let (bi, pi) = lib.index.docs[d as usize];
            let b = &lib.books[bi as usize];
            let p = &b.passages[pi as usize];
            let ptext = p.text.get();
            let toks: HashSet<String> = text::tokens(&ptext).into_iter().collect();
            // 對照詞找到的也算（例如問「本益比」、書裡寫「P/E」）
            let hit_base = base.iter().filter(|t| toks.contains(*t)).count();
            let hit_alias = qt.iter().filter(|(t, w)| *w < 1.0 && toks.contains(t)).count();
            let coverage = if base.is_empty() { 0.0 } else { ((hit_base as f64 + 0.7 * hit_alias.min(base.len()) as f64) / base.len() as f64).min(1.0) };
            Hit {
                book: b.id.clone(),
                title: b.title.clone(),
                chapter: b.chapters.get(p.ch as usize).map(|c| c.title.clone()).unwrap_or_default(),
                page: p.page,
                passage: pi,
                score,
                coverage,
                text: ptext.into_owned(),
            }
        })
        .collect()
}

/// 這一段和問題的意思有多像（0～1）。老師還沒讀過這一段、或老師開不起來是 None
pub fn like(lib: &Library, q: &str, h: &Hit) -> Option<f64> {
    let d = lib.index.doc_of(&h.book, h.passage)?;
    lib.mind.as_ref()?.like(&mind::ask(q)?, d)
}

/// 書庫裡的名詞解釋（問「X 是什麼」時）
pub fn definitions_of(lib: &Library, term: &str) -> Vec<(Arc<Book>, Definition)> {
    let t = index::clean_query(term);
    if t.is_empty() {
        return Vec::new();
    }
    let mut names: Vec<String> = vec![t.clone()];
    for g in &lib.groups {
        if g.contains(&t) {
            names.extend(g.iter().cloned());
        }
    }
    let mut out = Vec::new();
    for b in &lib.books {
        for d in &b.definitions {
            if names.contains(&d.term) && !out.iter().any(|(ob, od): &(Arc<Book>, Definition)| ob.id == b.id && od.term == d.term) {
                out.push((b.clone(), d.clone()));
            }
        }
    }
    out
}

/// 書庫的數字（大腦和頁面用）
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Summary {
    pub total: usize,
    pub read: usize,
    pub waiting: usize,
    pub failed: usize,
    pub no_text: usize,
    pub chars: usize,
    pub passages: usize,
    pub definitions: usize,
    pub langs: Vec<(String, usize)>,
    pub titles: Vec<String>,
    pub rounds: usize,
    pub last_round: Option<Round>,
    pub rules_registered: usize,
    pub rules_tested: usize,
    pub rules_passed: usize,
    pub rules_live_ok: usize,
    pub rephrases: usize,
    pub aliases: usize,
    pub boosts: usize,
    pub selftest: Option<SelfTest>,
    pub recheck: Option<Recheck>,
    /// AI 核心：採用中的工作、最近一輪各工作的成績
    pub core_on: Vec<String>,
    pub core_last: Vec<CoreReport>,
    /// 採用中的 AI 核心的配方（人話；沒有在用是空的）、家譜有幾代
    pub core_genome: String,
    pub lineage: usize,
}

pub fn summary(dir: &Path) -> Summary {
    let c = load_catalog(dir);
    let st = load_state(dir);
    let reg = load_registry(dir);
    let mut s = Summary { total: c.books.len(), ..Default::default() };
    let mut langs: HashMap<String, usize> = HashMap::new();
    for m in &c.books {
        match m.status {
            Status::Read => {
                s.read += 1;
                s.chars += m.chars;
                s.passages += m.passages;
                s.definitions += m.definitions;
                *langs.entry(m.lang.clone()).or_default() += 1;
                s.titles.push(if m.title.is_empty() { m.name.clone() } else { m.title.clone() });
            }
            Status::Queued | Status::Reading => s.waiting += 1,
            Status::Failed => s.failed += 1,
            Status::NoText => s.no_text += 1,
        }
    }
    let mut lv: Vec<(String, usize)> = langs.into_iter().collect();
    lv.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    s.langs = lv;
    s.rounds = st.rounds.len();
    s.last_round = st.rounds.last().cloned();
    s.rules_registered = reg.tests.len();
    s.rules_tested = reg.tests.iter().filter(|t| t.passed.is_some()).count();
    s.rules_passed = reg.tests.iter().filter(|t| t.passed == Some(true)).count();
    s.rules_live_ok = reg.tests.iter().filter(|t| t.passed == Some(true) && t.live_ok() == Some(true)).count();
    s.rephrases = st.rephrases.len();
    s.aliases = st.aliases.len();
    s.boosts = st.boosts.len();
    s.selftest = st.selftest.clone();
    s.recheck = st.recheck.clone();
    s.core_on = st.core.values().map(|m| m.report.name.clone()).collect();
    s.core_last = st.rounds.last().map(|r| r.core.clone()).unwrap_or_default();
    s.core_genome = core_model(&st).map(|(c, _)| c.genome.describe()).unwrap_or_default();
    s.lineage = st.lineage.len();
    s
}

fn window_value(w: &Option<rules::Window>) -> Value {
    match w {
        None => Value::Null,
        Some(w) => json!({
            "from": w.from, "to": w.to, "days": w.days, "annual": w.annual, "sharpe": w.sharpe,
            "pos_years": w.pos_years, "n_years": w.n_years, "max_dd": w.max_dd, "years": w.years,
            "avg_picks": w.avg_picks, "months": w.months, "fallback_months": w.fallback_months,
        }),
    }
}

fn rule_value(t: &rules::Registered) -> Value {
    json!({
        "key": t.key, "text": t.text, "registered_on": t.registered_on, "ran_on": t.ran_on,
        "passed": t.passed, "live_ok": t.live_ok(), "verdict": t.verdict(),
        "valid": window_value(&t.valid), "later": window_value(&t.later), "live": window_value(&t.live),
        "sources": t.sources,
    })
}

/// 書庫頁面的資料
pub fn catalog_value(dir: &Path) -> Value {
    let mut c = load_catalog(dir);
    // 排隊中的書前面還有幾本排隊的（背景工作讀的順序，不是頁面上列的順序）
    let ahead: HashMap<String, usize> =
        queue_order(&c).into_iter().filter(|m| m.status == Status::Queued).enumerate().map(|(i, m)| (m.id.clone(), i)).collect();
    c.books.reverse();
    let mut books = serde_json::to_value(&c.books).unwrap_or_else(|_| json!([]));
    if let Value::Array(list) = &mut books {
        for v in list {
            if let Some(i) = v["id"].as_str().and_then(|id| ahead.get(id)) {
                v["queue"] = json!(i);
            }
        }
    }
    let st = load_state(dir);
    let reg = load_registry(dir);
    let s = summary(dir);
    let rounds: Vec<&Round> = st.rounds.iter().rev().take(30).collect();
    let ledger = trials::load(dir);
    let mut tests: Vec<&rules::Registered> = reg.tests.iter().collect();
    tests.sort_by(|a, b| b.registered_on.cmp(&a.registered_on).then(a.key.cmp(&b.key)));
    json!({
        "books": books,
        "summary": s,
        "params": st.params,
        "rounds": rounds,
        "rephrases": st.rephrases.iter().rev().take(30).collect::<Vec<_>>(),
        "rules": tests.iter().map(|t| rule_value(t)).collect::<Vec<_>>(),
        "rule_doc": PREREG,
        "tools": extract::tools().into_iter().map(|(t, ok)| json!({"tool": t, "ok": ok})).collect::<Vec<_>>(),
        "max_mb": MAX_BYTES / 1024 / 1024,
        "exts": extract::supported_exts(),
        "formats": "PDF（含掃描檔 OCR）、EPUB、Word（docx、doc）、PowerPoint、Excel、OpenDocument、RTF、網頁、純文字（各種編碼）、圖片（OCR）",
        "gates": {"switch_points": GATE_SWITCH * 100.0, "min_b": GATE_MIN_B, "keep_points": GATE_KEEP * 100.0},
        "core": {
            "engine": "fincial-nn：純 Rust、只用標準函式庫、沒有任何外部套件的小神經網路",
            "shape": match core_model(&st) {
                Some((c, g)) => format!("第 {g} 代的配方：{}（{} 個權重）", c.genome.describe(), c.net.n_params()),
                None => format!("預設配方：{}", rerank::default_genome().describe()),
            },
            // 每題看 BM25 的前幾段（第 12 節；還沒上線是預設的 20）
            "pool": core_model(&st).map_or(rerank::CANDIDATES, |(c, _)| c.pool()),
            // 第 13 節：第一步的鄰段、標題加權（還沒上線是 0）；連續幾圈沒換代、幾圈就放大突變
            "near": core_model(&st).map_or(0, |(c, _)| c.genome.near),
            "title": core_model(&st).map_or(0.0, |(c, _)| c.genome.title),
            "tmatch": core_model(&st).map_or(0, |(c, _)| c.genome.tmatch),
            // 第 16 節：定義題、短問題自己的標題加權（null＝跟著一般的）
            "tdef": core_model(&st).and_then(|(c, _)| c.genome.tdef),
            "tshort": core_model(&st).and_then(|(c, _)| c.genome.tshort),
            "stuck": stuck_rounds(&st.rounds),
            "stuck_big": rerank::STUCK_BIG,
            "daily": DAILY_TRIGGER,
            "jobs": [{"job": rerank::JOB, "name": rerank::JOB_NAME, "on": st.core.contains_key(rerank::JOB)}],
            // 自我進化（第 9 節）：每一輪試幾個突變、家譜（新的在前）、每種突變的經驗
            "mutants": rerank::MUTANTS,
            "lineage": st.lineage.iter().rev().take(12).collect::<Vec<_>>(),
            "ops": evolve::OPS.iter().map(|o| (o.key(), o.name())).chain([("cross", "交配")]).map(|(key, name)| {
                let v = op_stats(&st, key);
                json!({"key": key, "name": name, "tried": v.tried, "wins": v.wins, "weight": v.weight()})
            }).collect::<Vec<_>>(),
            // 第 20 節：試驗帳本（每個核心考過幾次、最近幾次）、下一個挑戰者的門檻
            "trials": trials::summary(&ledger, 12),
            "mind": mind::page(dir),
            "next_t": GATE_T.max(trials::bar(trials::count(&ledger, trials::READING, &exam_name()) + 1)),
            "elite": st.elite.iter().filter_map(|t| Genome::from_text(t, rerank::N_FEAT)).map(|g| g.describe()).collect::<Vec<_>>(),
        },
    })
}

/// 一本書的詳細資料
pub fn book_value(dir: &Path, id: &str) -> Result<Value> {
    let c = load_catalog(dir);
    let meta = c.books.into_iter().find(|m| m.id == id).ok_or_else(|| anyhow!("書庫裡沒有這本"))?;
    let lib = library(dir);
    let book = lib.book(id).cloned().or_else(|| load_book(dir, id).map(Arc::new));
    let reg = load_registry(dir);
    let Some(b) = book else {
        return Ok(json!({"meta": meta}));
    };
    let rules: Vec<Value> = b
        .rules
        .iter()
        .take(100)
        .map(|r| {
            let key = r.spec.as_ref().map(understand::RuleSpec::key);
            let test = key.as_ref().and_then(|k| reg.tests.iter().find(|t| &t.key == k));
            json!({
                "text": r.text,
                "rule": r.spec.as_ref().map(understand::RuleSpec::describe),
                "note": r.note,
                "verdict": test.map(rules::Registered::verdict),
                "valid": test.map_or(Value::Null, |t| window_value(&t.valid)),
                "chapter": b.chapters.get(b.passages.get(r.passage).map_or(0, |p| p.ch as usize)).map(|c| c.title.clone()),
            })
        })
        .collect();
    Ok(json!({
        "meta": meta,
        "title": b.title,
        "lang": b.lang,
        "method": b.method,
        "chapters": b.chapters.iter().map(|c| &c.title).take(200).collect::<Vec<_>>(),
        "terms": b.terms.iter().take(40).collect::<Vec<_>>(),
        "definitions": b.definitions.iter().take(60).map(|d| json!({"term": d.term, "text": d.text})).collect::<Vec<_>>(),
        "aliases": b.aliases.iter().take(80).collect::<Vec<_>>(),
        "rules": rules,
        "highlights": b.highlights.iter().map(|(p, s)| json!({"chapter": b.chapters.get(b.passages.get(*p).map_or(0, |x| x.ch as usize)).map(|c| c.title.clone()), "text": s})).collect::<Vec<_>>(),
        "notes": b.notes,
        "passages": b.passages.len(),
    }))
}

/// 書庫搜尋（頁面用）
/// 讀書頁「搜尋電子書」：書名符合的書（目錄裡每一本，排隊中、讀不到文字的也算）、內容提到的書
/// （同時有每一個詞的段落，照段落數排；一段都沒有時改列有部分詞的書），和 AI 核心排出最相關的段落
pub fn search_value(dir: &Path, q: &str) -> Value {
    let cat = load_catalog(dir);
    let titles = title_matches(&cat, q);
    let lib = library(dir);
    let hits = search_in(&lib, q, 8);
    let needles = needles(q);
    json!({
        "q": q,
        "titles": {"n": titles.len(), "books": titles.iter().take(SEARCH_BOOKS).collect::<Vec<_>>()},
        "content": content_matches(&lib, q, &needles, &cat),
        "hits": hits.iter().map(|h| {
            let (text, marks) = snippet(&h.text, &needles, 220);
            json!({"book": h.book, "title": h.title, "chapter": h.chapter, "page": h.page, "passage": h.passage,
                   "coverage": h.coverage, "text": text, "marks": marks, "url": crate::feeds::article_link(dir, &h.book, &h.chapter).or_else(|| crate::wiki::page_link(dir, &h.book, &h.chapter))})
        }).collect::<Vec<_>>(),
    })
}

/// 搜尋電子書的第一步：只找書名（只讀目錄，不用載入書庫，馬上回來）；`loaded` 說內容搜尋要不要等書庫載入
pub fn title_value(dir: &Path, q: &str) -> Value {
    let cat = load_catalog(dir);
    let titles = title_matches(&cat, q);
    json!({
        "q": q,
        "titles": {"n": titles.len(), "books": titles.iter().take(SEARCH_BOOKS).collect::<Vec<_>>()},
        "loaded": is_loaded(dir),
        "read": cat.books.iter().filter(|m| m.status == Status::Read).count(),
    })
}

/// 一本書上傳時的原檔：讀書頁「打開」「下載」用。只認目錄裡有的代號，路徑由目錄的資料組成（不用請求裡的路徑）
pub struct Original {
    pub path: PathBuf,
    /// 上傳時的檔名（不含資料夾）
    pub name: String,
    pub ext: String,
    pub bytes: u64,
}

pub fn original_file(dir: &Path, id: &str) -> Option<Original> {
    let m = load_catalog(dir).books.into_iter().find(|m| m.id == id)?;
    let path = lib_dir(dir).join(&m.id).join(format!("original.{}", m.ext));
    let bytes = fs::metadata(&path).ok().filter(|x| x.is_file())?.len();
    let name = m.name.rsplit(['/', '\\']).next().unwrap_or(&m.name).trim().to_string();
    let name = if name.is_empty() { format!("{}.{}", m.id, m.ext) } else { name };
    Some(Original { path, name, ext: m.ext, bytes })
}

/// 搜尋電子書一次最多列幾本書（書名、內容各自）、每本書列幾段
const SEARCH_BOOKS: usize = 100;
const SEARCH_PASSAGES: usize = 3;

/// 書名、檔名符合 `q` 的書：不分大小寫、簡繁、全形半形，空白分開的每個詞都要有。
/// 書名完全一樣的在前，再來書名開頭是、書名裡有、只有檔名有；一樣時書名短的在前
pub fn title_matches<'a>(cat: &'a Catalog, q: &str) -> Vec<&'a BookMeta> {
    let words: Vec<String> = q.split_whitespace().map(text::fold_str).collect();
    if words.is_empty() {
        return Vec::new();
    }
    let whole = words.join(" ");
    let mut hits: Vec<(u8, usize, &BookMeta)> = cat
        .books
        .iter()
        .filter_map(|m| {
            let title = text::fold_str(if m.title.is_empty() { &m.name } else { &m.title });
            let name = text::fold_str(&m.name);
            let in_title = words.iter().all(|w| title.contains(w.as_str()));
            if !in_title && !words.iter().all(|w| title.contains(w.as_str()) || name.contains(w.as_str())) {
                return None;
            }
            let rank = if title == whole {
                0
            } else if title.starts_with(&whole) {
                1
            } else if in_title {
                2
            } else {
                3
            };
            Some((rank, title.chars().count(), m))
        })
        .collect();
    hits.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)).then(a.2.id.cmp(&b.2.id)));
    hits.into_iter().map(|x| x.2).collect()
}

/// 要在段落裡標出來的字：空白分開的每個詞（比對用寫法）；拼音文字只有 1 個字母的、英文的 of、the 這類字不標
fn needles(q: &str) -> Vec<Vec<char>> {
    let mut v: Vec<Vec<char>> = q
        .split_whitespace()
        .map(text::fold_str)
        .filter(|w| !text::is_en_stop(w))
        .map(|w| w.chars().collect::<Vec<char>>())
        .filter(|w| w.len() >= 2 || w.iter().any(|c| text::is_dense(*c)))
        .collect();
    v.sort_by_key(|w| std::cmp::Reverse(w.len()));
    v.dedup();
    v
}

/// 一段的摘錄：從第一個找到的字前面一點開始，最多 `width` 個字；`marks` 是摘錄裡找到的字的位置（第幾個字起、到第幾個字前，Unicode 字元算）。
/// 簡體書用繁體找也標得出來（比對用寫法一個字換一個字，位置不變）
pub fn snippet(text: &str, needles: &[Vec<char>], width: usize) -> (String, Vec<(usize, usize)>) {
    let chars: Vec<char> = text.trim().chars().map(|c| if c.is_whitespace() { ' ' } else { c }).collect();
    let folded: Vec<char> = chars.iter().map(|&c| text::fold(c)).collect();
    let mut found: Vec<(usize, usize)> = Vec::new();
    for n in needles.iter().filter(|n| !n.is_empty()) {
        let mut i = 0;
        while i + n.len() <= folded.len() {
            if folded[i..i + n.len()] == n[..] {
                found.push((i, i + n.len()));
                i += n.len();
            } else {
                i += 1;
            }
        }
    }
    found.sort();
    let mut merged: Vec<(usize, usize)> = Vec::new();
    for (a, b) in found {
        match merged.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => merged.push((a, b)),
        }
    }
    let start = match merged.first() {
        Some(&(a, _)) if chars.len() > width => a.saturating_sub(width / 4).min(chars.len() - width),
        _ => 0,
    };
    let end = (start + width).min(chars.len());
    let lead = usize::from(start > 0);
    let mut out: String = if start > 0 { "…".into() } else { String::new() };
    out.extend(&chars[start..end]);
    if end < chars.len() {
        out.push('…');
    }
    let marks = merged
        .into_iter()
        .filter(|&(a, b)| b > start && a < end)
        .map(|(a, b)| (a.max(start) - start + lead, b.min(end) - start + lead))
        .collect();
    (out, marks)
}

/// 內容提到 `q` 的書：同時有每一個詞的段落，一本書幾段（段落多的在前，一樣時看最相關的一段），每本列最相關的幾段。
/// 沒有一段同時有全部的詞時，改列 BM25 找到的前 300 段（有部分詞）在哪些書
fn content_matches(lib: &Library, q: &str, needles: &[Vec<char>], cat: &Catalog) -> Value {
    let ext: HashMap<&str, &str> = cat.books.iter().map(|m| (m.id.as_str(), m.ext.as_str())).collect();
    let mut terms = text::tokens(&index::clean_query(q));
    terms.sort();
    terms.dedup();
    let all = lib.index.with_all(&terms, lib.state.params);
    let partial = all.is_empty();
    let docs = if partial { lib.bm25().search(q, 300, &mut Scratch::default()) } else { all };
    let mut per: HashMap<u32, Vec<(u32, f64)>> = HashMap::new();
    for (d, s) in docs {
        let (bi, pi) = lib.index.docs[d as usize];
        per.entry(bi).or_default().push((pi, s));
    }
    let mut books: Vec<(u32, Vec<(u32, f64)>)> = per.into_iter().collect();
    for (_, v) in &mut books {
        v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }
    books.sort_by(|a, b| b.1.len().cmp(&a.1.len()).then(b.1[0].1.total_cmp(&a.1[0].1)).then(a.0.cmp(&b.0)));
    let n_passages: usize = books.iter().map(|(_, v)| v.len()).sum();
    json!({
        "partial": partial,
        "n_books": books.len(),
        "n_passages": n_passages,
        "books": books.iter().take(SEARCH_BOOKS).map(|(bi, v)| {
            let b = &lib.books[*bi as usize];
            json!({
                "book": b.id, "title": b.title, "n": v.len(), "of": b.passages.len(), "ext": ext.get(b.id.as_str()).copied().unwrap_or(""),
                "passages": v.iter().take(SEARCH_PASSAGES).map(|&(pi, _)| {
                    let p = &b.passages[pi as usize];
                    let (text, marks) = snippet(&p.text.get(), needles, 160);
                    json!({"passage": pi, "chapter": b.chapters.get(p.ch as usize).map(|c| c.title.as_str()).unwrap_or(""),
                           "page": p.page, "text": text, "marks": marks})
                }).collect::<Vec<_>>(),
            })
        }).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_machine() {
        use Status::*;
        assert!(Queued.can(Reading));
        assert!(Reading.can(Read) && Reading.can(Failed) && Reading.can(NoText));
        assert!(!Queued.can(Read), "不能沒讀就變成已讀");
        assert!(!Read.can(Reading), "要重讀先回到排隊");
        assert!(Read.can(Queued));
    }

    #[test]
    fn secret_names_are_refused() {
        assert!(looks_secret("U+zone ID_PW.txt"));
        assert!(looks_secret("我的密碼.docx"));
        assert!(looks_secret("api_key.txt"));
        assert!(!looks_secret("智慧型股票投資人.pdf"));
        assert_eq!(clean_name("../../etc/passwd"), "passwd");
        assert_eq!(clean_name("C:\\書\\投資.pdf"), "投資.pdf");
    }

    #[test]
    fn splits_into_chapters_and_passages() {
        let mut pages = vec![String::from("第一章 價值\n")];
        for i in 0..12 {
            pages[0].push_str(&format!("這是第{i}段，價值投資是用低於價值的價格買進股票的方法，要有安全邊際，也要有耐心等待市場先生報出好價格。\n\n"));
        }
        pages[0].push_str("第二章 成長\n成長股的營收年增率很高。\n");
        let paras = text::paragraphs(&pages);
        let (ch, ps) = split_book(&paras, true);
        assert_eq!(ch.iter().map(|c| c.title.as_str()).collect::<Vec<_>>(), vec!["第一章 價值", "第二章 成長"]);
        assert!(ps.len() >= 3, "{}", ps.len());
        assert!(ps.iter().all(|p| units(&p.text.get()) <= MAX_UNITS));
        assert_eq!(ps.last().unwrap().ch, 1);
        assert_eq!(ps[0].page, 1);
    }

    #[test]
    fn rephrase_entities_must_match() {
        assert_eq!(entities("2330 深紅嗎"), entities("台積電 2330 是深紅？"));
        assert_ne!(entities("2330 深紅"), entities("2317 深紅"));
        assert_ne!(entities("深紅"), entities("紅"));
    }

    /// 2026-12-17 存好的索引：第二次載入直接用存好的，找到的一模一樣；有一本書改了就重建、存新的一份
    #[test]
    fn saved_index_is_reused_until_a_book_changes() {
        let dir = std::env::temp_dir().join(format!("fincial-saved-load-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cat = Catalog::default();
        let write_book = |id: &str, extra: &str| {
            let passages = (0..20).map(|i| Passage { ch: 0, page: 0, text: format!("{id} 第{i}段：安全邊際、本益比、自由現金流。{extra}").into() }).collect();
            let book = Book { id: id.into(), title: id.into(), chapters: vec![Chapter { title: "第一章 價值".into(), first: 0 }], passages, ..Default::default() };
            write_json(&book_path(&dir, id), &book, false).unwrap();
        };
        for id in ["s0", "s1", "s2"] {
            write_book(id, "");
            cat.books.push(BookMeta { id: id.into(), name: format!("{id}.txt"), status: Status::Read, read_at: "2026-12-17 10:00".into(), ..Default::default() });
        }
        write_json(&dir.join(CATALOG_FILE), &cat, true).unwrap();
        let ask = |lib: &Library| {
            let mut sc = index::Scratch::default();
            ["安全邊際", "自由現金流 本益比", "動能"]
                .iter()
                .map(|q| {
                    let terms: Vec<(String, f64)> = text::tokens(q).into_iter().map(|t| (t, 1.0)).collect();
                    lib.index.top(&terms, index::Params::default(), 10, &mut sc)
                })
                .collect::<Vec<_>>()
        };
        let saved_dirs = || fs::read_dir(dir.join(saved::DIR)).map(|r| r.flatten().filter(|e| !e.file_name().to_string_lossy().starts_with('.')).count()).unwrap_or(0);
        let first = Library::load_with(&dir, |_| true, 1);
        let want = ask(&first);
        assert!(!want[0].is_empty());
        if !spill::enabled() {
            assert_eq!(saved_dirs(), 0, "不是 unix：不存");
            let _ = fs::remove_dir_all(&dir);
            return;
        }
        assert_eq!(saved_dirs(), 1, "第一次載入建好就存起來");
        assert!(first.index.postings.is_spilled());
        // 第二次：用存好的。用過的那份會記「最近用過」的時間，先把它改成很久以前，載入後要變成剛剛
        let meta = fs::read_dir(dir.join(saved::DIR)).unwrap().flatten().find(|e| !e.file_name().to_string_lossy().starts_with('.')).unwrap().path().join("meta.json");
        let long_ago = std::time::SystemTime::UNIX_EPOCH + Duration::from_secs(946_684_800);
        fs::File::options().write(true).open(&meta).unwrap().set_modified(long_ago).unwrap();
        let second = Library::load_with(&dir, |_| true, 1);
        assert!(fs::metadata(&meta).unwrap().modified().unwrap() > long_ago, "第二次載入讀了存好的那份");
        assert_eq!(ask(&second), want, "用存好的索引，找到的一模一樣");
        assert_eq!(saved_dirs(), 1);
        // 書太少（save_min 比書多）：不存也不用存好的，照樣找得到一樣的
        assert_eq!(ask(&Library::load_with(&dir, |_| true, 10)), want);
        // 一本書改了：代號不同，重建、再存一份（最多留兩份）
        write_book("s1", "動能投資是買進過去漲得多的股票。");
        let third = Library::load_with(&dir, |_| true, 1);
        assert_eq!(saved_dirs(), 2);
        assert!(!ask(&third)[2].is_empty(), "改過的書找得到新加的字");
        let _ = fs::remove_dir_all(&dir);
    }

    /// 遞迴自我改進（第 8 節）：第一輪 AI 核心贏 BM25 → 第 1 代上線；第二輪挑戰者從第 1 代接著學，留下或換成第 2 代
    #[test]
    fn ai_core_improves_generation_by_generation() {
        let dir = std::env::temp_dir().join(format!("fincial-core-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mut cat = Catalog::default();
        for b in 0..3 {
            let id = format!("b{b}");
            let mut passages = Vec::new();
            let mut definitions = Vec::new();
            for i in 0..40 {
                // 4 段和名詞解釋一樣長、問題的詞一樣多（BM25 怎麼調都分不出來），排在解釋前面；只有解釋那段說了它是什麼
                let term = format!("名詞{b}{i:02}號");
                let lead = ["提到", "談到", "說到", "看到"];
                let tail = ["常見一種交易的說法", "常說一種操作的方式", "聽過一種買賣的看法", "看到一種配置的做法"];
                for j in 0..4 {
                    passages.push(Passage { ch: 0, page: 0, text: format!("{}{term}，{}。", lead[j], tail[j]).into() });
                }
                definitions.push(Definition { term: text::fold_str(&term), text: format!("所謂{term}，是指一種投資的方法"), passage: passages.len() });
                passages.push(Passage { ch: 0, page: 0, text: format!("所謂{term}，是指一種投資的方法。").into() });
            }
            let book = Book { id: id.clone(), title: id.clone(), chapters: vec![Chapter { title: "一".into(), first: 0 }], passages, definitions, ..Default::default() };
            write_json(&book_path(&dir, &id), &book, false).unwrap();
            cat.books.push(BookMeta { id: id.clone(), name: format!("{id}.txt"), status: Status::Read, uploaded_at: "2026-12-09 10:00".into(), read_at: "2026-12-09 10:00".into(), ..Default::default() });
        }
        write_json(&dir.join(CATALOG_FILE), &cat, true).unwrap();
        let r1 = round(&dir, None, "第一輪").unwrap();
        let c1 = &r1.core[0];
        assert!(c1.trained && !c1.warm && c1.adopted && c1.generation == 1 && c1.used == "挑戰者", "{c1:?}");
        assert!(c1.b_nn - c1.b_base >= GATE_SWITCH, "{c1:?}");
        let lib = library(&dir);
        assert!(lib.core.is_some(), "第 1 代要被載入來找段落");
        assert!(lib.retriever().name().contains("AI 核心"));
        // 第二輪：有現任，挑戰者從第 1 代接著學；現任答錯的題目加重
        let r2 = round(&dir, None, "第二輪").unwrap();
        let c2 = &r2.core[0];
        eprintln!("第一輪：{}\n第二輪：{}", r1.decisions.join("；"), r2.decisions.join("；"));
        // 現任的配方從第 1 代的權重接著學（第一名是哪個配方看 A2；這裡每個配方都全對，權重少的贏，不一定是接著學的）
        assert!(c2.population[0].warm && c2.parent == Some(1) && c2.b_champion.is_some(), "{c2:?}");
        assert!(c2.hard < c1.hard, "第 1 代答錯的比 BM25 少：{} vs {}", c2.hard, c1.hard);
        assert!(c2.generation >= 1 && (c2.used == "現任" || (c2.used == "挑戰者" && c2.generation == 2)), "{c2:?}");
        assert_eq!(load_state(&dir).core_gen, c2.generation.max(1));
        assert!(r2.before.b.recall() >= r1.before.b.recall(), "第二輪開始時已經在用 AI 核心");

        // 第 20 節：每一個上考場的都記帳；有現任以後放假考生，它要考壞；第二個挑戰者的門檻比第一個高
        let all = trials::load(&dir);
        assert_eq!(trials::count(&all, trials::READING, &exam_name()), 2, "{all:?}");
        assert!(all[0].passed && all[0].fake_t.is_none() && all[0].tried == rerank::MUTANTS + 1);
        assert!(all[1].fake_t.is_some_and(|t| t <= -GATE_T) && all[1].passed == c2.adopted, "{:?}", all[1]);
        assert_eq!((c1.nth, c2.nth), (1, 2));
        assert!(c2.gate_t >= trials::bar(2) && c1.gate_t < trials::bar(2));

        // 第 20 節第 4 條：複查。上一代比較好 → 換回去；沒有比較好 → 照舊；新題目不夠 → 先不查
        let lib = library(&dir);
        let quiz = index::make_quiz(&lib.index, &lib.books, &lib.defs, &lib.groups);
        let base = lib.bm25();
        let mut st = load_state(&dir);
        let good = CoreModel { generation: 1, adopted_at: "2026-12-09 09:00".into(), ..st.core[rerank::JOB].clone() };
        let blank = to_core(&good).unwrap().genome.new_net().to_text();
        let bad = CoreModel { generation: 2, model: blank, ..good.clone() };
        let both = |st: &mut LoopState, now: &CoreModel, prev: &CoreModel| {
            st.core.insert(rerank::JOB.into(), now.clone());
            st.core_prev.insert(rerank::JOB.into(), prev.clone());
        };
        both(&mut st, &bad, &good);
        assert_eq!(recheck_core(&dir, &mut st, &quiz, &lib, base, quiz.len()).unwrap(), None, "新題目不夠");
        assert_eq!((st.rechecked, st.core_prev.len()), (0, 1));
        let text = recheck_core(&dir, &mut st, &quiz, &lib, base, 10).unwrap().expect("要複查");
        assert!(text.contains("換回第 1 代"), "{text}");
        assert_eq!((&st.core[rerank::JOB], st.rechecked, st.core_prev.len()), (&good, 2, 0));
        assert_eq!(st.lineage.last().map(|l| (l.generation, l.parent)), Some((1, Some(2))));
        both(&mut st, &CoreModel { generation: 3, ..good.clone() }, &bad);
        let text = recheck_core(&dir, &mut st, &quiz, &lib, base, 10).unwrap().expect("要複查");
        assert!(text.contains("照舊") && st.core[rerank::JOB].generation == 3 && st.rechecked == 3, "{text}");
        st.core_prev.insert(rerank::JOB.into(), bad.clone());
        assert_eq!(recheck_core(&dir, &mut st, &quiz, &lib, base, 10).unwrap(), None, "每一代只查一次");
        both(&mut st, &CoreModel { generation: 4, adopted_at: "2026-12-09 11:00".into(), ..good }, &bad);
        assert_eq!(recheck_core(&dir, &mut st, &quiz, &lib, base, 1).unwrap(), None, "上線以後沒有新的書");
        let all = trials::load(&dir);
        assert_eq!(all.iter().filter(|t| t.kind == "複查").map(|t| t.passed).collect::<Vec<_>>(), vec![false, true]);
        assert_eq!(trials::count(&all, trials::READING, &exam_name()), 2, "複查不讓門檻變高");
        let _ = fs::remove_dir_all(&dir);
    }

    /// 第 20 節第 5 條：平均進步多的、試得少的，比較常被挑
    #[test]
    fn operators_with_bigger_gains_get_picked_more() {
        let mut st = LoopState::default();
        for _ in 0..8 {
            learn_op(&mut st, "title", 0.02);
            learn_op(&mut st, "lr", 0.0001);
            learn_op(&mut st, "seed", -0.01);
        }
        let w = |k: &str| op_stats(&st, k).weight();
        assert_eq!(st.evo_ops["seed"], [8, 0]);
        assert_eq!(st.evo_gain["seed"], (8, 0.0), "退步不扣分");
        assert!(w("title") > w("lr") + 0.5, "一樣常贏，進步多的比較常挑：{} {}", w("title"), w("lr"));
        assert!(w("lr") > w("seed"));
        assert!((w("width") - 0.8).abs() < 1e-12, "沒試過的：0.5＋新鮮 0.3");
        // 以前的紀錄（只有次數、沒有進步多少）也讀得進來
        let old: LoopState = serde_json::from_str(r#"{"evo_ops":{"title":[15,6]}}"#).unwrap();
        assert!((op_stats(&old, "title").weight() - (7.0 / 17.0 + 0.3 / 4.0)).abs() < 1e-12);
    }

    /// 快的先讀：讀到一半中斷的、EPUB 和純文字、Office 和圖片、PDF（小的先）
    #[test]
    fn quick_formats_are_read_first() {
        let book = |id: &str, ext: &str, mb: u64, status: Status| BookMeta { id: id.into(), ext: ext.into(), bytes: mb << 20, status, ..Default::default() };
        let c = Catalog {
            books: vec![
                book("big-pdf", "pdf", 90, Status::Queued),
                book("small-pdf", "pdf", 2, Status::Queued),
                book("doc", "doc", 1, Status::Queued),
                book("epub", "epub", 50, Status::Queued),
                book("done", "txt", 1, Status::Read),
                book("txt", "txt", 1, Status::Queued),
                book("half", "pdf", 30, Status::Reading),
                BookMeta { needs_ocr: true, pages: 300, ..book("scan-300", "pdf", 1, Status::Queued) },
                BookMeta { needs_ocr: true, pages: 40, ..book("scan-40", "pdf", 80, Status::Queued) },
            ],
        };
        let ids: Vec<&str> = queue_order(&c).iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids, ["half", "txt", "epub", "doc", "small-pdf", "big-pdf", "scan-40", "scan-300"], "掃描檔排最後，頁數少的先");
    }

    /// 最小的 PDF：一頁，`text` 是空的就是沒有文字層（像掃描檔）
    fn tiny_pdf(text: &str) -> Vec<u8> {
        let body = if text.is_empty() {
            String::new()
        } else {
            let lines: Vec<String> = text.split(". ").filter(|l| !l.trim().is_empty()).map(|l| format!("({}) Tj T*", l.trim())).collect();
            format!("BT /F1 10 Tf 14 TL 40 740 Td {} ET", lines.join(" "))
        };
        let objs = [
            "<< /Type /Catalog /Pages 2 0 R >>".to_string(),
            "<< /Type /Pages /Kids [3 0 R] /Count 1 >>".to_string(),
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>".to_string(),
            format!("<< /Length {} >>\nstream\n{body}\nendstream", body.len()),
            "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_string(),
        ];
        let mut out = b"%PDF-1.4\n".to_vec();
        let mut offsets = Vec::new();
        for (i, o) in objs.iter().enumerate() {
            offsets.push(out.len());
            out.extend(format!("{} 0 obj\n{o}\nendobj\n", i + 1).bytes());
        }
        let xref = out.len();
        out.extend(format!("xref\n0 {}\n0000000000 65535 f \n", objs.len() + 1).bytes());
        for off in offsets {
            out.extend(format!("{off:010} 00000 n \n").bytes());
        }
        out.extend(format!("trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n", objs.len() + 1).bytes());
        out
    }

    /// 掃描檔先放回去排隊，可以直接讀的書先讀；最後再回來 OCR。讀完的時間記在 finished_at（讀完記錄照這個排）
    #[test]
    fn scans_wait_until_quick_books_are_read() {
        if extract::find_tool("pdftotext").is_none() {
            return;
        }
        let dir = std::env::temp_dir().join(format!("fincial-scan-order-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let scan = dir.join("scan.pdf");
        fs::write(&scan, tiny_pdf("")).unwrap();
        let words = "Value investing buys a stock for less than its value; the margin of safety is the gap between them. ".repeat(3);
        let text = dir.join("text.pdf");
        fs::write(&text, tiny_pdf(&words)).unwrap();
        assert!(fs::metadata(&scan).unwrap().len() < fs::metadata(&text).unwrap().len(), "掃描檔比較小：照大小排會先讀到它");
        add_upload(&dir, &scan, "掃描.pdf").unwrap();
        add_upload(&dir, &text, "文字.pdf").unwrap();
        let read = run_queue(&dir);
        let c = load_catalog(&dir);
        let get = |name: &str| c.books.iter().find(|m| m.name == name).unwrap().clone();
        let (s, t) = (get("掃描.pdf"), get("文字.pdf"));
        assert_eq!(t.status, Status::Read, "{t:?}");
        assert_eq!(read.len(), 1, "空白的掃描檔讀不到字：{read:?}");
        assert!(s.needs_ocr, "第一次碰到就知道是掃描檔");
        assert!(matches!(s.status, Status::NoText | Status::Failed), "最後還是會回來 OCR：{s:?}");
        assert!(!t.finished_at.is_empty() && !s.finished_at.is_empty());
        assert!(t.finished_at <= s.finished_at, "文字檔先讀完");
        let _ = fs::remove_dir_all(&dir);
    }

    /// 一次上傳好幾本：全部讀完才跑一圈（不是每本一圈）
    #[test]
    fn a_batch_of_books_gets_one_round() {
        let dir = std::env::temp_dir().join(format!("fincial-batch-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        for (i, name) in ["甲.txt", "乙.txt", "丙.txt"].iter().enumerate() {
            let src = dir.join(format!("src{i}.txt"));
            let body: String = (0..12).map(|j| format!("第{j}段：所謂測試名詞{i}{j}，是指第{i}本書裡第{j}個用來檢查整批讀書的說法。\n\n")).collect();
            fs::write(&src, body).unwrap();
            add_upload(&dir, &src, name).unwrap();
        }
        assert!(load_catalog(&dir).books.iter().all(|m| m.status == Status::Queued && m.progress == 0.0), "排隊中的進度是 0");
        let read = run_queue(&dir);
        assert_eq!(read.len(), 3, "{read:?}");
        assert!(load_catalog(&dir).books.iter().all(|m| m.progress == 1.0), "讀完的進度是 1");
        let state = load_state(&dir);
        assert_eq!(state.rounds.len(), 1, "三本書只跑一圈");
        assert!(state.rounds[0].trigger.starts_with("新書 3 本："), "{}", state.rounds[0].trigger);
        assert!(load_catalog(&dir).books.iter().all(|m| m.status == Status::Read));
        // 沒有排隊的書：不再跑
        assert!(run_queue(&dir).is_empty());
        assert_eq!(load_state(&dir).rounds.len(), 1);
        assert_eq!(batch_trigger(&["一本書".to_string()]), "新書：一本書");
        // 「每 100 本」照紀錄算：上一圈考了 3 本，現在讀完 3 本 → 0；上一圈的紀錄少算 2 本 → 2（伺服器重開也接得上）
        assert_eq!(read_since_round(&dir), 0);
        let mut st = load_state(&dir);
        st.rounds.last_mut().unwrap().books = 1;
        write_json(&dir.join(LOOP_FILE), &st, true).unwrap();
        assert_eq!(read_since_round(&dir), 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn idle_rounds_are_skipped_and_small_batches_wait_for_the_night() {
        // 第 17 節第 5–7 條
        let dir = std::env::temp_dir().join(format!("fincial-idle-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let upload = |i: usize| {
            let src = dir.join(format!("src{i}.txt"));
            let body: String = (0..12).map(|j| format!("第{j}段：所謂閒置名詞{i}{j}，是指第{i}本書裡第{j}個用來檢查要不要跑一圈的說法。\n\n")).collect();
            fs::write(&src, body).unwrap();
            add_upload(&dir, &src, &format!("書{i}.txt")).unwrap();
        };
        upload(0);
        upload(1);
        assert_eq!(run_queue(&dir).len(), 2);
        let state = load_state(&dir);
        assert_eq!(state.rounds.len(), 1, "最近沒有每晚的一圈：照舊跑");
        assert_eq!(state.rounds[0].inputs.len(), 16, "記下輸入的代號");
        // 什麼都沒變：自動的不跑，手動的一定跑
        for t in [NIGHTLY_TRIGGER, DAILY_TRIGGER, "新書：書9"] {
            assert!(idle_reason(&dir, t).is_some_and(|w| w.contains("這一圈不跑")), "{t}");
        }
        assert!(idle_reason(&dir, "手動：第 17 節第一次").is_none());
        // 載入書庫以後才讀完的書：這一圈沒用到，記的輸入不算它，下一圈照樣要跑
        let lib = Library::load(&dir);
        let mut later = load_catalog(&dir);
        later.books.push(BookMeta { id: "later".into(), name: "later.txt".into(), status: Status::Read, read_at: "2026-12-17 13:50".into(), ..Default::default() });
        assert_eq!(round_inputs_from(&lib.catalog, &dir, &lib.state), round_inputs(&dir, &lib.state), "目錄檔沒變時兩個一樣");
        assert_ne!(round_inputs_from(&later, &dir, &lib.state), round_inputs_from(&lib.catalog, &dir, &lib.state), "多讀完一本，輸入就不一樣");
        drop(lib);
        // 有新的回饋就跑
        let id = load_catalog(&dir).books[0].id.clone();
        fs::write(dir.join(FEEDBACK_FILE), format!("{{\"q\":\"閒置名詞00是什麼\",\"vote\":1,\"refs\":[{{\"book\":\"{id}\",\"passage\":0}}]}}\n")).unwrap();
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_none(), "新回饋");
        fs::remove_file(dir.join(FEEDBACK_FILE)).unwrap();
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_some());
        // 上一圈滿 7 天就跑；紀錄沒有輸入（第 17 節以前的）也跑
        let mut st = load_state(&dir);
        let at = st.rounds[0].at.clone();
        st.rounds[0].at = (Local::now() - chrono::Duration::days(IDLE_DAYS)).format("%Y-%m-%d %H:%M").to_string();
        write_json(&dir.join(LOOP_FILE), &st, true).unwrap();
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_none(), "滿 7 天");
        st.rounds[0].at = at;
        st.rounds[0].inputs = String::new();
        write_json(&dir.join(LOOP_FILE), &st, true).unwrap();
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_none(), "舊紀錄");
        // 最近跑過每晚的一圈：一本新書不另外跑，等當晚；新書讓每晚那一圈會跑
        st.rounds[0].trigger = NIGHTLY_TRIGGER.into();
        st.rounds[0].inputs = round_inputs(&dir, &st);
        write_json(&dir.join(LOOP_FILE), &st, true).unwrap();
        upload(2);
        assert_eq!(run_queue(&dir).len(), 1);
        assert_eq!(load_state(&dir).rounds.len(), 1, "小批新書等晚上");
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_none(), "有新書，晚上要跑");
        // 「最近 48 小時」照每晚那一圈算，其他原因的不算
        let r = |at: &str, t: &str| Round { at: at.into(), trigger: t.into(), ..Default::default() };
        let now = NaiveDateTime::parse_from_str("2026-12-17 14:00", "%Y-%m-%d %H:%M").unwrap();
        assert!(nightly_recent(&[r("2026-12-16 00:43", NIGHTLY_TRIGGER), r("2026-12-17 11:56", "新書 5 本")], now));
        assert!(!nightly_recent(&[r("2026-12-15 13:59", NIGHTLY_TRIGGER), r("2026-12-17 11:56", "新書 5 本")], now), "超過 48 小時");
        assert!(!nightly_recent(&[r("2026-12-17 11:56", DAILY_TRIGGER)], now), "不是每晚的");
        let _ = fs::remove_dir_all(&dir);
    }

    /// 讀到一半的程式不在了（例如網頁版重新啟動）：鎖檔馬上可以接手；還在的程式的鎖不搶
    #[cfg(target_os = "linux")]
    #[test]
    fn a_lock_from_a_stopped_program_is_taken_over() {
        let dir = std::env::temp_dir().join(format!("fincial-lock-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(lib_dir(&dir).join("b1")).unwrap();
        let lock = lib_dir(&dir).join("b1").join(".reading");
        // 不存在的程式編號（Linux 的上限是 4194304）
        fs::write(&lock, "4294967000\n").unwrap();
        assert!(claim(&dir, "b1"), "寫鎖檔的程式已經不在，要能接手");
        assert_eq!(file_pid(&lock), Some(std::process::id()));
        // 還在跑的程式（這個測試自己的父程式）的鎖不搶
        let parent = fs::read_to_string("/proc/self/stat").unwrap().split_whitespace().nth(3).unwrap().parse::<u32>().unwrap();
        fs::write(&lock, format!("{parent}\n")).unwrap();
        assert!(!claim(&dir, "b1"));
        // 背景工作檔：自己的編號算在跑，不存在的編號不算
        fs::write(lib_dir(&dir).join(WORKER_FILE), format!("{}\n", std::process::id())).unwrap();
        assert!(worker_alive(&dir));
        fs::write(lib_dir(&dir).join(WORKER_FILE), "4294967000\n").unwrap();
        assert!(!worker_alive(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn library_in_memory_is_refreshed_after_new_books_only_if_it_was_loaded() {
        let dir = std::env::temp_dir().join(format!("fincial-refresh-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(incoming_dir(&dir)).unwrap();
        let add = |name: &str, body: &str| {
            let tmp = incoming_dir(&dir).join(format!("t-{}", index::fnv(name)));
            fs::write(&tmp, body.as_bytes()).unwrap();
            let m = add_upload(&dir, &tmp, name).unwrap();
            assert!(claim(&dir, &m.id));
            process_book(&dir, &m.id).unwrap();
            release(&dir, &m.id);
        };
        add("一.txt", "第一章 風險\n分散持股可以降低風險，不要把全部的錢放在同一家公司，也不要只買同一個產業的股票。\n");
        // 讀書時算重點詞會載入書庫；拿掉它，當成沒有人用過：不載入
        CACHE.lock().unwrap().remove(&dir);
        refresh_if_loaded(&dir);
        assert!(!CACHE.lock().unwrap().contains_key(&dir));
        assert_eq!(library(&dir).books.len(), 1);
        add("二.txt", "第一章 價值\n價值投資看本益比和股價淨值比，買進價格要比估出來的價值低，留下安全邊際。\n");
        assert!(!is_loaded(&dir), "讀了新書，記憶體裡的是舊的");
        refresh_if_loaded(&dir);
        assert!(is_loaded(&dir));
        assert_eq!(library(&dir).books.len(), 2);
        CACHE.lock().unwrap().remove(&dir);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_finds_books_by_title_and_content_in_either_script() {
        let dir = std::env::temp_dir().join(format!("fincial-find-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(incoming_dir(&dir)).unwrap();
        let add = |name: &str, body: &str| {
            let tmp = incoming_dir(&dir).join(format!("t-{}", index::fnv(name)));
            fs::write(&tmp, body.as_bytes()).unwrap();
            let m = add_upload(&dir, &tmp, name).unwrap();
            assert!(claim(&dir, &m.id));
            process_book(&dir, &m.id).unwrap();
            release(&dir, &m.id);
            m.id
        };
        let mut simp = String::from("第一章 量化投资\n");
        for i in 0..40 {
            simp.push_str(&format!("第{i}节。量化投资是用数学模型挑选股票的方法，很多基金用量化投资赚钱。\n\n"));
        }
        simp.push_str("第二章 风险\n分散持股可以降低风险。\n");
        let mut trad = String::from("第一章 價值\n");
        for i in 0..40 {
            let also = if i == 0 { "偶爾也用量化投資的方法檢查。" } else { "" };
            trad.push_str(&format!("第{i}節。價值投資看本益比，{also}安全邊際很重要。\n\n"));
        }
        let a = add("量化投资入门.txt", &simp);
        let b = add("價值投資筆記.txt", &trad);
        // 還沒讀的書也找得到書名
        let tmp = incoming_dir(&dir).join("t-q");
        fs::write(&tmp, "第一章 動能\n動能投資。\n".as_bytes()).unwrap();
        let c = add_upload(&dir, &tmp, "動能投資入門.txt").unwrap().id;

        // 書名：繁體找簡體書名；空白分開的詞都要有
        let v = search_value(&dir, "量化投資");
        assert_eq!(v["titles"]["n"], 1);
        assert_eq!(v["titles"]["books"][0]["id"], a.as_str());
        let v2 = search_value(&dir, "投資 筆記");
        assert_eq!(v2["titles"]["books"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect::<Vec<_>>(), vec![b.as_str()]);
        let v3 = search_value(&dir, "投资");
        let ids: Vec<&str> = v3["titles"]["books"].as_array().unwrap().iter().map(|x| x["id"].as_str().unwrap()).collect();
        assert_eq!(ids.len(), 3, "排隊中的書也算：{ids:?}");
        assert!(ids.contains(&c.as_str()));
        assert_eq!(v3["titles"]["books"].as_array().unwrap().iter().find(|x| x["id"] == c.as_str()).unwrap()["status"], "排隊中");

        // 內容：兩本都提到量化投資，簡體書提到的段落多，排前面；摘錄標出找到的字
        let content = &v["content"];
        assert_eq!(content["partial"], false);
        assert_eq!(content["n_books"], 2, "{content}");
        assert_eq!(content["books"][0]["book"], a.as_str());
        assert!(content["books"][0]["n"].as_u64().unwrap() > content["books"][1]["n"].as_u64().unwrap());
        let p = &content["books"][0]["passages"][0];
        let text: Vec<char> = p["text"].as_str().unwrap().chars().collect();
        let (s0, e0) = (p["marks"][0][0].as_u64().unwrap() as usize, p["marks"][0][1].as_u64().unwrap() as usize);
        assert_eq!(text[s0..e0].iter().collect::<String>(), "量化投资", "繁體找、簡體書標得出來");
        // 沒有一段同時有全部的詞：改列有部分詞的書
        let v4 = search_value(&dir, "數學模型 安全邊際");
        assert_eq!(v4["content"]["partial"], true);
        assert_eq!(v4["content"]["n_books"], 2);
        // AI 核心的段落照舊在
        assert!(!v["hits"].as_array().unwrap().is_empty());
        assert_eq!(v["content"]["books"][0]["ext"], "txt");
        // 只找書名：不用載入書庫
        let t = title_value(&dir, "量化投資");
        assert_eq!(t["titles"]["n"], 1);
        assert_eq!(t["loaded"], true, "上面搜尋過，書庫已經在記憶體裡");
        assert_eq!(t["read"], 2);
        // 原檔：只認目錄裡的代號
        let o = original_file(&dir, &a).unwrap();
        assert_eq!((o.name.as_str(), o.ext.as_str()), ("量化投资入门.txt", "txt"));
        assert!(fs::read_to_string(&o.path).unwrap().contains("量化投资") && o.bytes > 0);
        assert!(original_file(&dir, "../library.json").is_none() && original_file(&dir, "").is_none());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn snippet_starts_near_the_first_match_and_marks_it() {
        let text = format!("{}安全邊際{}", "甲".repeat(100), "乙".repeat(100));
        let (s, marks) = snippet(&text, &needles("安全邊際"), 40);
        let chars: Vec<char> = s.chars().collect();
        assert_eq!(chars.len(), 42, "前後各一個 …");
        assert_eq!(marks.len(), 1);
        assert_eq!(chars[marks[0].0..marks[0].1].iter().collect::<String>(), "安全邊際");
        let (short, m2) = snippet("價值投資和 Margin of Safety", &needles("margin safety of"), 100);
        assert_eq!(short, "價值投資和 Margin of Safety");
        let c: Vec<char> = short.chars().collect();
        let got: Vec<String> = m2.iter().map(|&(a, b)| c[a..b].iter().collect()).collect();
        assert_eq!(got, vec!["Margin", "Safety"], "of 這類字不標");
        assert_eq!(snippet("沒有", &needles("安全"), 10), ("沒有".to_string(), vec![]));
    }

    #[test]
    fn upload_read_and_loop_end_to_end() {
        let dir = std::env::temp_dir().join(format!("fincial-lib-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(incoming_dir(&dir)).unwrap();
        let tmp = incoming_dir(&dir).join("t1");
        let mut body = String::from("第一章 價值投資\n");
        for i in 0..40 {
            body.push_str(&format!(
                "第{i}節。所謂安全邊際，是指價格低於價值的部分。本益比（PER）低於15倍的股票，長期報酬比較好，可以買進。安全邊際越大越好。市場先生每天報價。\n\n"
            ));
        }
        body.push_str("第二章 動能\n動能投資是買進過去漲得多的股票。跌破季線就要賣出。\n");
        fs::write(&tmp, body.as_bytes()).unwrap();
        // 檔名像密碼：不讀
        let secret = incoming_dir(&dir).join("t0");
        fs::write(&secret, b"x").unwrap();
        assert!(add_upload(&dir, &secret, "ID_PW.txt").is_err());
        assert!(!secret.exists());
        let meta = add_upload(&dir, &tmp, "價值投資筆記.txt").unwrap();
        assert_eq!(meta.status, Status::Queued);
        // 同一個檔不讀兩次
        let dup = incoming_dir(&dir).join("t2");
        fs::write(&dup, body.as_bytes()).unwrap();
        assert!(add_upload(&dir, &dup, "again.txt").unwrap_err().to_string().contains("已經在書庫"));
        assert!(claim(&dir, &meta.id));
        process_book(&dir, &meta.id).unwrap();
        release(&dir, &meta.id);
        let m = load_catalog(&dir).books.remove(0);
        assert_eq!(m.status, Status::Read, "{m:?}");
        assert_eq!(m.title, "價值投資筆記");
        assert!(m.definitions > 0 && m.rules > 0, "{m:?}");
        let r = round(&dir, None, "測試").unwrap();
        assert!(r.questions > 0 && r.after.a.n + r.after.b.n == r.questions, "{r:?}");
        let hits = search(&dir, "安全邊際是什麼", 3);
        assert!(!hits.is_empty() && hits[0].text.contains("安全邊際"));
        let lib = library(&dir);
        assert!(!definitions_of(&lib, "安全邊際是什麼").is_empty());
        let v = catalog_value(&dir);
        assert_eq!(v["summary"]["read"], 1);
        delete(&dir, &meta.id).unwrap();
        assert!(load_catalog(&dir).books.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn each_round_gets_a_new_seed_and_a_repeat_quiz_needs_t3() {
        let r = |at: &str, books: usize, questions: usize| Round { at: at.into(), books, questions, exam: index::EXAM, ..Default::default() };
        let one = vec![r("2026-12-14 20:12", 1158, 49451)];
        let two = vec![r("2026-12-14 20:12", 1158, 49451), r("2026-12-15 00:49", 1158, 49451)];
        // 第 15 節：代、題數、書數都一樣，前一圈不同 → 種子不同；同樣的紀錄 → 同樣的種子（可以重算）
        assert_ne!(round_seed(6, 49451, 1158, &one), round_seed(6, 49451, 1158, &two));
        assert_eq!(round_seed(6, 49451, 1158, &two), round_seed(6, 49451, 1158, &two));
        assert_ne!(round_seed(6, 49451, 1158, &[]), round_seed(6, 49451, 1158, &one));
        // 題目和上一圈一樣：要 t ≥ 3；有新書或新題目、或沒有上一圈：t ≥ 2
        assert_eq!(round_gate(49451, 1158, &two), (GATE_T_SAME, true));
        assert_eq!(round_gate(49500, 1160, &two), (GATE_T, false));
        assert_eq!(round_gate(49451, 1160, &two), (GATE_T, false));
        assert_eq!(round_gate(49451, 1158, &[]), (GATE_T, false));
        // 第 18 節：上一圈用的是舊考題，就算書數、題數碰巧一樣也不是同一份
        let old = vec![Round { exam: 0, ..one[0].clone() }];
        assert_eq!(round_gate(49451, 1158, &old), (GATE_T, false));
    }

    /// 第 18 節第 5 條：同一份題目、同一個現任試過的配方才算試過
    #[test]
    fn tried_recipes_need_the_same_quiz_and_the_same_champion() {
        let g = |lr: f64| Genome { lr, ..rerank::default_genome() };
        let r = |questions: usize, exam: u32, parent: u32, lrs: &[f64]| Round {
            books: 5,
            questions,
            exam,
            core: vec![CoreReport {
                job: rerank::JOB.into(),
                trained: true,
                parent: Some(parent),
                population: lrs.iter().map(|&x| rerank::Trial { text: g(x).to_text(), ..Default::default() }).collect(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let e = index::EXAM;
        let rounds = vec![r(100, e, 9, &[0.001]), r(100, e, 8, &[0.002]), r(100, e, 9, &[0.003, 0.005]), r(100, e, 9, &[0.005, 0.01])];
        assert_eq!(tried_recipes(100, 5, Some(9), &rounds), vec![g(0.005), g(0.01), g(0.003)], "碰到別代的現任就停，重複的只記一次");
        assert!(tried_recipes(100, 5, Some(10), &rounds).is_empty(), "剛換代：全部重新試");
        assert!(tried_recipes(101, 5, Some(9), &rounds).is_empty(), "題目變了：全部重新試");
        assert!(tried_recipes(100, 5, Some(9), &[r(100, 0, 9, &[0.003])]).is_empty(), "舊考題試過的不算");
        // 以前的紀錄沒有配方文字：讀得回來，就是沒有試過的
        let old: rerank::Trial = serde_json::from_str(r#"{"genome":"x","mutation":"","ops":[],"warm":false,"weights":1,"loss_last":0.5,"a2":0.5,"a2_mrr":0.5,"won":false}"#).unwrap();
        assert_eq!(old.text, "");
    }

    /// 第 18 節第 6 條：到頂（用現在的考題連續 5 圈以上沒換代、B 半 97% 以上）以後自動的一圈一週最多一次
    #[test]
    fn at_the_top_automatic_rounds_run_once_a_week() {
        let r = |exam: u32, adopted: bool, hit: usize| Round {
            exam,
            at: Local::now().format("%Y-%m-%d %H:%M").to_string(),
            after: QuizScore { b: index::Score { n: 100, hit }, ..Default::default() },
            core: vec![CoreReport { job: rerank::JOB.into(), trained: true, adopted, ..Default::default() }],
            ..Default::default()
        };
        let e = index::EXAM;
        let mut rounds: Vec<Round> = (0..9).map(|_| r(0, false, 99)).collect();
        rounds.push(r(e, true, 98));
        rounds.extend((0..4).map(|_| r(e, false, 98)));
        assert_eq!(at_the_top(&rounds), None, "用新考題才 4 圈沒換代，舊考題的不算");
        rounds.push(r(e, false, 98));
        assert_eq!(at_the_top(&rounds), Some(5));
        assert_eq!(at_the_top(&[rounds.clone(), vec![r(e, false, 96)]].concat()), None, "答對率不到 97%");
        assert_eq!(at_the_top(&[rounds.clone(), vec![r(e, true, 98)]].concat()), None, "剛換代");
        assert_eq!(at_the_top(&[]), None);
        // 有新東西（輸入不一樣）也等滿一週；手動的一定跑
        let dir = std::env::temp_dir().join(format!("fincial-top-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut st = LoopState { rounds, ..Default::default() };
        let save = |st: &LoopState| write_json(&dir.join(LOOP_FILE), st, true).unwrap();
        save(&st);
        for t in [NIGHTLY_TRIGGER, DAILY_TRIGGER, "新書 30 本：甲 等"] {
            assert!(idle_reason(&dir, t).is_some_and(|w| w.contains("已經到頂") && w.contains("一週最多一次")), "{t}");
        }
        assert!(idle_reason(&dir, "手動：第 18 節第一次").is_none());
        let week = (Local::now() - chrono::Duration::days(IDLE_DAYS)).format("%Y-%m-%d %H:%M").to_string();
        st.rounds.last_mut().unwrap().at = week;
        save(&st);
        assert!(idle_reason(&dir, NIGHTLY_TRIGGER).is_none(), "滿 7 天");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn daily_round_runs_once_in_the_night_and_one_round_at_a_time() {
        let at = |s: &str| Round { at: s.into(), ..Default::default() };
        let rounds = vec![at("2026-12-12 00:48")];
        assert!(daily_due(2, "2026-12-13", true, &rounds), "星期天 02:00：今天還沒跑過");
        assert!(daily_due(5, "2026-12-13", true, &rounds));
        assert!(!daily_due(1, "2026-12-13", true, &rounds) && !daily_due(6, "2026-12-13", true, &rounds), "時段以外不跑");
        assert!(!daily_due(2, "2026-12-13", false, &rounds), "還有書在排隊");
        assert!(!daily_due(3, "2026-12-12", true, &rounds), "每晚的工作 00:48 已經跑過");
        // 連續沒換代的圈數：沒訓練的圈不算也不打斷，換代就停
        let core = |trained: bool, adopted: bool| CoreReport { job: rerank::JOB.into(), trained, adopted, ..Default::default() };
        let r = |c: CoreReport| Round { core: vec![c], ..Default::default() };
        let rs = vec![r(core(true, false)), r(core(true, true)), r(core(true, false)), r(core(false, false)), r(core(true, false))];
        assert_eq!(stuck_rounds(&rs), 2);
        assert_eq!(stuck_rounds(&rs[..2]), 0);
        assert_eq!(stuck_rounds(&[]), 0);
        // 同時只跑一圈：有人在跑，不等的直接放棄；跑完（記號放掉）就可以
        let dir = std::env::temp_dir().join(format!("fincial-round-mark-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let first = mark_round(&dir, false).expect("第一個拿得到");
        assert!(mark_round(&dir, false).is_none(), "別人在跑");
        drop(first);
        assert!(mark_round(&dir, false).is_some(), "跑完就可以");
        // 當掉留下的記號（程式已經不在了）不算
        fs::write(lib_dir(&dir).join(ROUND_FILE), "999999999\n2026-12-13 02:00\n").unwrap();
        assert!(mark_round(&dir, false).is_some());
        let _ = fs::remove_dir_all(&dir);
    }

}

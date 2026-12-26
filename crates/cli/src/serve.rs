//! `fincial serve`：網頁版（給 iPhone／任何瀏覽器）。
//!
//! 與桌面版共用同一套畫面（`ui/`，編進執行檔）與同一個應用層（`fincial_app`）。
//! - **唯讀**：只提供今日風險、持股建議、紙上交易評估；不寫入紙上交易紀錄。
//!   例外是書庫（上傳書、拿掉、重讀）和大腦的回饋：要密碼，也要帶 `X-Fincial-Write` 標頭
//!   （別的網站帶不了自訂標頭，擋掉偷偷送出的請求）；上傳的檔直接寫到 data/library/incoming/，最大 300 MB。
//! - **密碼**：綁定在本機以外的位址時必須設定 `FINCIAL_WEB_PASSWORD`（HTTP Basic 驗證，Safari 會記住）。
//!   家用網路以 HTTP 傳輸，密碼只是基本保護；不要把這個埠開放到網際網路。
//! - **快取**：不用參數的資料也能用 GET 取得，瀏覽器記住版本標記，資料沒變只回 304；
//!   每晚才更新的資料檔與壓縮結果留在記憶體裡，檔案沒變就沿用。

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::SystemTime;

use anyhow::{Context, Result, bail};
use fincial_app::plan;
use fincial_storage::SqliteStorage;
use serde::Deserialize;
use tiny_http::{Header, Method, Request, Response, Server};

/// 編進執行檔的網頁檔案：(路徑, Content-Type, 內容)。
const ASSETS: &[(&str, &str, &[u8])] = &[
    ("/", "text/html; charset=utf-8", include_bytes!("../../../ui/index.html")),
    ("/index.html", "text/html; charset=utf-8", include_bytes!("../../../ui/index.html")),
    ("/boot.js", "text/javascript; charset=utf-8", include_bytes!("../../../ui/boot.js")),
    ("/app.js", "text/javascript; charset=utf-8", include_bytes!("../../../ui/app.js")),
    ("/style.css", "text/css; charset=utf-8", include_bytes!("../../../ui/style.css")),
    ("/icon.png", "image/png", include_bytes!("../../../ui/icon.png")),
    ("/apple-touch-icon.png", "image/png", include_bytes!("../../../ui/apple-touch-icon.png")),
    ("/manifest.webmanifest", "application/manifest+json", include_bytes!("../../../ui/manifest.webmanifest")),
];
const MAX_BODY: u64 = 64 * 1024;
const CSP: &str = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'";

pub struct Config {
    pub db: PathBuf,
    pub password: Option<String>,
}

/// 一個回應（與 HTTP 函式庫無關，方便測試）。
#[derive(Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    pub cache: bool,
}

impl Reply {
    fn text(status: u16, msg: impl Into<String>) -> Self {
        Self { status, content_type: "text/plain; charset=utf-8", body: msg.into().into_bytes(), cache: false }
    }
    fn json(value: &impl serde::Serialize) -> Self {
        match serde_json::to_vec(value) {
            Ok(body) => Self::json_bytes(body),
            Err(e) => Self::text(500, format!("無法輸出 JSON：{e}")),
        }
    }
    fn json_bytes(body: Vec<u8>) -> Self {
        Self { status: 200, content_type: "application/json; charset=utf-8", body, cache: false }
    }
}

/// 今天要做的事：使用者填的金額、檔數、手上有的
#[derive(Deserialize)]
struct TodoArgs {
    #[serde(default)]
    ask: plan::Ask,
}

/// 一檔股票的代號（權證清單）。
#[derive(Deserialize)]
struct IdArgs {
    id: String,
}

/// 找 RSS：股票代號、名稱或關鍵字；哪一種（公告、新聞、政策、文章；空的＝全部）
#[derive(Deserialize)]
struct FeedArgs {
    #[serde(default)]
    q: String,
    #[serde(default)]
    kind: String,
}

/// 網路上的電子書：在哪個網站找什麼
#[derive(Deserialize)]
struct WebArgs {
    #[serde(default)]
    q: String,
    #[serde(default)]
    source: String,
}

/// 把網路上的電子書加入書庫：下載網址、書名、作者（當檔名）
#[derive(Deserialize)]
struct FetchArgs {
    url: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    author: String,
}

/// 從網路加入書庫的檔最大多大
const WEB_MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// 找網路上的電子書、下載時用的非同步執行環境（整個網頁版共用一個）
fn rt() -> &'static tokio::runtime::Runtime {
    static RT: OnceLock<tokio::runtime::Runtime> = OnceLock::new();
    RT.get_or_init(|| {
        tokio::runtime::Builder::new_multi_thread().worker_threads(2).thread_name("web-books").enable_all().build().expect("無法建立非同步執行環境")
    })
}

/// 從網路加入書庫時的檔名：「書名 - 作者.副檔名」，拿掉檔名不能用的字
fn web_name(title: &str, author: &str, ext: &str) -> String {
    let clean = |s: &str, n: usize| -> String {
        s.chars().map(|c| if c.is_control() || "/\\:*?\"<>|".contains(c) { ' ' } else { c }).collect::<String>().split_whitespace().collect::<Vec<_>>().join(" ").chars().take(n).collect()
    };
    let (t, a) = (clean(title, 100), clean(author, 40));
    let base = match (t.is_empty(), a.is_empty()) {
        (true, _) => "網路上的電子書".to_string(),
        (false, true) => t,
        (false, false) => format!("{t} - {a}"),
    };
    format!("{base}.{ext}")
}

/// 書庫搜尋
#[derive(Deserialize)]
struct QArgs {
    #[serde(default)]
    q: String,
    /// "titles"：只找書名（搜尋電子書先列書名，不用等書庫載入）
    #[serde(default)]
    only: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct BrainArgs {
    #[serde(default)]
    q: String,
    #[serde(default)]
    ctx: fincial_app::BrainCtx,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DecisionArgs {
    #[serde(default)]
    holdings: Vec<String>,
    target_vol: f64,
}

/// 長度不同也逐位元比較完，避免以回應時間推測密碼。
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let s = s.trim().trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for chunk in s.chunks(4) {
        let mut n = 0u32;
        for (i, c) in chunk.iter().enumerate() {
            n |= val(*c)? << (18 - 6 * i);
        }
        let bytes = n.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Some(out)
}

/// `Authorization: Basic …` 的密碼是否正確（使用者名稱不限）。
fn authorized(header: Option<&str>, password: &str) -> bool {
    let Some(encoded) = header.and_then(|h| h.strip_prefix("Basic ")) else { return false };
    let Some(decoded) = base64_decode(encoded) else { return false };
    let given = decoded.iter().position(|b| *b == b':').map_or(&[][..], |i| &decoded[i + 1..]);
    constant_time_eq(given, password.as_bytes())
}

/// 不用參數、只讀取的資料：也可以用 GET 取得，瀏覽器會記住內容和版本標記，下次資料沒變只回「沒變」（304），不重傳。
const GET_API: &[&str] = &["info", "risk", "evaluation", "advice", "health", "turning", "stock_turning", "live_review", "chart_compare", "warrants", "next5", "library", "feeds", "wiki", "model", "think", "plan"];
/// 要帶參數（或會記錄）的功能只能用 POST。
const POST_API: &[&str] = &["decision", "todo", "stock_plan", "warrant_list", "ui_log", "brain", "library_book", "library_search", "feeds_find", "feeds_drop", "library_delete", "library_requeue", "brain_feedback", "web_books", "library_fetch", "coder", "code_check"];
/// 會改資料的功能：要帶這個標頭（值是 1）。跨網站的請求帶自訂標頭要先問伺服器，這裡不答應，所以別的網頁送不出來。
const WRITE_HEADER: &str = "X-Fincial-Write";
/// 寫程式（coder）也要：會開本機模型、用很多 CPU
const WRITE_API: &[&str] = &["library_upload", "library_delete", "feeds_drop", "library_requeue", "brain_feedback", "library_fetch", "coder", "code_check"];

/// 處理一個請求（不含網路傳輸）。
pub fn route(cfg: &Config, method: &str, path: &str, auth: Option<&str>, body: &[u8]) -> Reply {
    if let Some(pw) = &cfg.password
        && !authorized(auth, pw)
    {
        return Reply::text(401, "需要密碼");
    }
    let path = path.split('?').next().unwrap_or("/");
    match (method, path) {
        ("GET", p) if p.starts_with("/api/") => match &p[5..] {
            name if GET_API.contains(&name) => {
                let mut reply = api(cfg, name, b"");
                reply.cache = reply.status == 200;
                reply
            }
            name if POST_API.contains(&name) => Reply::text(405, "這個功能要用 POST"),
            _ => Reply::text(404, "找不到這個功能"),
        },
        ("GET", _) => match ASSETS.iter().find(|(p, _, _)| *p == path) {
            Some((_, ct, bytes)) => Reply { status: 200, content_type: ct, body: bytes.to_vec(), cache: true },
            None => Reply::text(404, "找不到"),
        },
        ("POST", p) if p.starts_with("/api/") => api(cfg, &p[5..], body),
        _ => Reply::text(405, "不支援的方法"),
    }
}

/// 每晚算好的「今天要做的事」
fn plan_of(dir: &Path) -> Result<plan::Plan, String> {
    plan::Plan::read(dir).map_err(|e| format!("{e:#}"))?.ok_or_else(|| "今天要做的事還沒有算好：要等每日更新跑過一次".into())
}

fn api(cfg: &Config, name: &str, body: &[u8]) -> Reply {
    let open = || SqliteStorage::open(&cfg.db).map_err(|e| format!("無法開啟資料庫 {}：{e}", cfg.db.display()));
    let dir = cfg.db.parent().unwrap_or(Path::new("."));
    let result: Result<Reply, String> = (|| match name {
        "info" => Ok(Reply::json(&serde_json::json!({ "db": cfg.db.display().to_string(), "version": env!("CARGO_PKG_VERSION") }))),
        "risk" => fincial_app::latest_risk(&open()?).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "decision" => {
            let args: DecisionArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let holdings: Vec<String> = args.holdings.into_iter().map(|h| h.trim().to_string()).filter(|h| !h.is_empty()).collect();
            fincial_app::decision_report(&open()?, args.target_vol, &holdings).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        // 今天要做的事：使用者填的金額和持股只拿來算，不存、不記錄（crates/app/src/plan.rs）
        "todo" => {
            let args: TodoArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            Ok(Reply::json(&plan::todo(&plan_of(dir)?, &args.ask, plan::now())))
        }
        "plan" => Ok(Reply::json(&plan::board(&plan_of(dir)?, plan::now()))),
        "stock_plan" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            Ok(Reply::json(&plan::view(&plan_of(dir)?, args.id.trim(), plan::now())))
        }
        "evaluation" => fincial_app::evaluate_db(&cfg.db).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "advice" => fincial_app::advice(&open()?, &dir.join(fincial_app::ADVICE_FILE)).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "health" => fincial_app::health(&open()?, dir).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "turning" => file_reply(&dir.join(fincial_app::TURNING_FILE), fincial_app::turning),
        // 大盤之後 5 個交易日的三個機會（Rust 每晚算；沒有檔案時是 {}）
        "next5" => file_reply(&dir.join(fincial_app::next5::NEXT5_FILE), fincial_app::turning),
        "stock_turning" => file_reply(&dir.join(fincial_app::STOCK_TURNING_FILE), fincial_app::turning),
        "live_review" => file_reply(&dir.join(fincial_app::LIVE_REVIEW_FILE), fincial_app::turning),
        "chart_compare" => file_reply(&dir.join(fincial_app::CHART_COMPARE_FILE), fincial_app::turning),
        "warrants" => file_reply(&dir.join(fincial_app::WARRANTS_FILE), fincial_app::warrants),
        "warrant_list" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let file = dir.join(fincial_app::WARRANT_LIST_FILE);
            match cached_value(&file)? {
                Some(v) => Ok(Reply::json(&fincial_app::warrant_list_in(&v, args.id.trim()))),
                None => fincial_app::warrant_list(&file, args.id.trim()).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
            }
        }
        // 大腦（AI 對話分頁）：用資料庫旁的 brain.json 和頁面檔案回答；不用付費 AI
        "brain" => {
            let args: BrainArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let reply = fincial_app::Brain::load(dir).ask(&args.q, &args.ctx);
            // 還不會回答、或有條件沒用上的問題記下來（data/brain_unknown.jsonl），之後用來加新的問法；記不下來也照常回答
            if (reply.kind == "unknown" || !reply.missed.is_empty())
                && let Err(e) = fincial_app::record_unknown(dir, &args.q, &reply.missed)
            {
                eprintln!("無法記下大腦不會回答的問題：{e}");
            }
            // 每題都記一行（data/brain_log.jsonl，最多 2000 行）：閉環用來學「換個說法」
            if !args.q.trim().is_empty() {
                let refs: Vec<(String, u32)> = reply.refs.iter().map(|r| (r.book.clone(), r.passage)).collect();
                fincial_app::library::log_ask(dir, &args.q, &reply.kind, reply.kind != "unknown", &refs);
            }
            Ok(Reply::json(&reply))
        }
        // 每晚自動讀的 RSS（data/feeds.db）
        "feeds" => {
            let names = fincial_app::feeds::Names::load(&cfg.db).map_err(|e| format!("{e:#}"))?;
            fincial_app::feeds::page(dir, &names, crate::taiwan_today()).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}"))
        }
        // 讀過的維基百科條目（data/wiki.db）
        "think" => file_reply(&dir.join(fincial_app::stockthink::night::OUT), fincial_app::turning),
        "wiki" => fincial_app::wiki::page(dir).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}")),
        // 股市預測模型檔的說明（下載在 respond() 處理：直接從硬碟送）
        "model" => fincial_app::modelfile::card(&dir.join(fincial_app::modelfile::FILE)).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}")),
        "feeds_find" => {
            let args: FeedArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let names = fincial_app::feeds::Names::load(&cfg.db).map_err(|e| format!("{e:#}"))?;
            fincial_app::feeds::find(dir, &names, &args.q, args.kind.trim()).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}"))
        }
        // 不要讀核心 AI 自己找到的某個網站
        "feeds_drop" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::feeds::drop_found(dir, args.id.trim(), crate::taiwan_today()).map(|ok| Reply::json(&serde_json::json!({"ok": ok}))).map_err(|e| format!("{e:#}"))
        }
        // 書庫（上傳在 respond() 處理：檔案太大，不能先讀進記憶體）
        "library" => Ok(Reply::json(&fincial_app::library::catalog_value(dir))),
        "library_book" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::library::book_value(dir, args.id.trim()).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}"))
        }
        "library_search" => {
            let args: QArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            Ok(Reply::json(&if args.only == "titles" {
                fincial_app::library::title_value(dir, args.q.trim())
            } else {
                fincial_app::library::search_value(dir, args.q.trim())
            }))
        }
        // 大腦寫 Rust 程式：本機模型寫、沙盒裡編譯（不執行）；大約 1–2 分鐘，一次只寫一段（docs/preregistration/rust_writer.md）
        "coder" => {
            let args: QArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::coder::answer(dir, &args.q).map(|a| Reply::json(&a)).map_err(|e| format!("{e:#}"))
        }
        // 大腦檢查貼上的 Rust 程式：沙盒裡用 Clippy 編譯、執行、檢查測試資料（docs/preregistration/rust_check.md）；5–30 秒，一次一個
        "code_check" => {
            let args: QArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::coder::check::check_answer(dir, &args.q).map(|a| Reply::json(&a)).map_err(|e| format!("{e:#}"))
        }
        // 網路上的免費電子書（一次一個網站，快的先列出來）
        "web_books" => {
            let args: WebArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let src = fincial_data::ebooks::Source::parse(args.source.trim()).ok_or("沒有這個網站")?;
            let t0 = std::time::Instant::now();
            let found = rt().block_on(fincial_data::ebooks::search(src, args.q.trim()));
            Ok(Reply::json(&match found {
                Ok(books) => serde_json::json!({"key": src.key(), "source": src.name(), "books": books, "seconds": t0.elapsed().as_secs_f64()}),
                Err(e) => serde_json::json!({"key": src.key(), "source": src.name(), "error": e}),
            }))
        }
        // 把網路上的電子書下載到書庫，排隊等著讀
        "library_fetch" => {
            let args: FetchArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let incoming = fincial_app::library::incoming_dir(dir);
            std::fs::create_dir_all(&incoming).map_err(|e| format!("無法建立暫存資料夾：{e}"))?;
            let tmp = incoming.join(format!("web-{}-{}", std::process::id(), SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
            let got = rt().block_on(fincial_data::ebooks::fetch(args.url.trim(), &tmp, WEB_MAX_BYTES))?;
            let added = fincial_app::library::add_upload(dir, &tmp, &web_name(&args.title, &args.author, &got.ext));
            let _ = std::fs::remove_file(&tmp);
            added.map(|m| Reply::json(&m)).map_err(|e| format!("{e:#}"))
        }
        "library_delete" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::library::delete(dir, args.id.trim()).map(|m| Reply::json(&m)).map_err(|e| format!("{e:#}"))
        }
        "library_requeue" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::library::requeue(dir, args.id.trim()).map(|()| Reply::json(&serde_json::json!({"ok": true}))).map_err(|e| format!("{e:#}"))
        }
        "brain_feedback" => {
            let v: serde_json::Value = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            fincial_app::library::record_feedback(dir, &v).map(|v| Reply::json(&v)).map_err(|e| format!("{e:#}"))
        }
        "ui_log" => Ok(Reply { status: 204, content_type: "text/plain", body: Vec::new(), cache: false }),
        _ => Ok(Reply::text(404, "找不到這個功能")),
    })();
    result.unwrap_or_else(|e| Reply::text(500, e))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// 檔案的版本：修改時間和大小。取不到（檔案不存在、系統沒有修改時間）就不快取。
fn file_stamp(path: &Path) -> Option<(SystemTime, u64)> {
    let meta = std::fs::metadata(path).ok()?;
    Some((meta.modified().ok()?, meta.len()))
}

/// 每晚才更新的資料檔：檔案沒變（修改時間、大小相同）就沿用上次轉好的回應，不用每次重讀、重解析（線圖資料一次約 0.05 秒）。
/// 讀檔前後版本相同才記下來，不會記到寫到一半的檔案。
fn file_reply(path: &Path, load: fn(&Path) -> anyhow::Result<serde_json::Value>) -> Result<Reply, String> {
    type Cache = Mutex<HashMap<PathBuf, ((SystemTime, u64), Arc<Vec<u8>>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let stamp = file_stamp(path);
    let hit = stamp.and_then(|s| lock(cache).get(path).filter(|(cs, _)| *cs == s).map(|(_, body)| Arc::clone(body)));
    if let Some(body) = hit {
        return Ok(Reply::json_bytes(body.to_vec()));
    }
    let value = load(path).map_err(|e| format!("{e:#}"))?;
    let body = serde_json::to_vec(&value).map_err(|e| format!("無法輸出 JSON：{e}"))?;
    if let Some(s) = stamp
        && file_stamp(path) == Some(s)
    {
        lock(cache).insert(path.to_path_buf(), (s, Arc::new(body.clone())));
    }
    Ok(Reply::json_bytes(body))
}

/// 整份權證清單（約 2MB）解析一次留在記憶體裡，檔案沒變就沿用；檔案不存在時回傳 None。
fn cached_value(path: &Path) -> Result<Option<Arc<serde_json::Value>>, String> {
    type Cache = Mutex<HashMap<PathBuf, ((SystemTime, u64), Arc<serde_json::Value>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    let Some(stamp) = file_stamp(path) else { return Ok(None) };
    if let Some(v) = lock(cache).get(path).filter(|(cs, _)| *cs == stamp).map(|(_, v)| Arc::clone(v)) {
        return Ok(Some(v));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("無法讀取 {}：{e}", path.display()))?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|e| format!("{} 格式錯誤：{e}", path.display()))?;
    let value = Arc::new(value);
    if file_stamp(path) == Some(stamp) {
        lock(cache).insert(path.to_path_buf(), (stamp, Arc::clone(&value)));
    }
    Ok(Some(value))
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("固定的標頭")
}

/// 至少這麼大才壓縮（太小的回應壓了反而浪費時間）。
const GZIP_MIN: usize = 1024;

/// 真正送出的回應：狀態、標頭、內容（與 HTTP 函式庫無關，方便測試）。
#[derive(Debug)]
struct Wire {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
}

/// 瀏覽器是否接受 gzip（`Accept-Encoding`；`q=0` 代表不要）。
fn accepts_gzip(accept: Option<&str>) -> bool {
    let mut star = false;
    for item in accept.unwrap_or("").split(',') {
        let mut parts = item.split(';').map(str::trim);
        let coding = parts.next().unwrap_or("");
        let q = parts.find_map(|p| p.strip_prefix("q=")).map_or(1.0, |q| q.trim().parse::<f32>().unwrap_or(0.0));
        if coding.eq_ignore_ascii_case("gzip") {
            return q > 0.0;
        }
        if coding == "*" {
            star = q > 0.0;
        }
    }
    star
}

/// 文字類（網頁、程式、樣式、JSON）才壓縮；圖片本身已經壓過。
fn compressible(content_type: &str) -> bool {
    content_type.starts_with("text/") || content_type.contains("json") || content_type.contains("javascript")
}

fn gzip(body: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    let mut enc = flate2::write::GzEncoder::new(Vec::with_capacity(body.len() / 3), flate2::Compression::default());
    enc.write_all(body).ok()?;
    enc.finish().ok()
}

/// 同樣的內容（雜湊和長度相同）只壓縮一次，記住最近用到的 32 份（線圖資料壓一次約 0.01 秒）。
fn gzip_cached(body: &[u8], hash: u64) -> Option<Vec<u8>> {
    type Cache = Mutex<VecDeque<(u64, usize, Arc<Vec<u8>>)>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let cache = CACHE.get_or_init(Default::default);
    {
        let mut c = lock(cache);
        if let Some(i) = c.iter().position(|(h, n, _)| *h == hash && *n == body.len()) {
            let hit = c.remove(i).expect("剛找到的位置");
            let z = hit.2.to_vec();
            c.push_back(hit);
            return Some(z);
        }
    }
    let z = gzip(body)?;
    let mut c = lock(cache);
    c.push_back((hash, body.len(), Arc::new(z.clone())));
    if c.len() > 32 {
        c.pop_front();
    }
    Some(z)
}

/// 內容的雜湊：當版本標記（瀏覽器下次帶來比對，沒變就回 304、不重傳），也用來找壓縮過的內容。
fn content_hash(body: &[u8]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    body.hash(&mut h);
    h.finish()
}

fn etag_matches(if_none_match: Option<&str>, tag: &str) -> bool {
    let bare = |t: &str| t.trim().trim_start_matches("W/").to_string();
    if_none_match.is_some_and(|v| v.split(',').any(|t| t.trim() == "*" || bare(t) == bare(tag)))
}

/// 送出前的最後一步：加安全標頭；靜態檔和 GET 的資料加版本標記（沒變回 304）；文字類用 gzip 壓縮。
fn encode(reply: Reply, accept_encoding: Option<&str>, if_none_match: Option<&str>) -> Wire {
    let mut headers = vec![
        ("Content-Type", reply.content_type.to_string()),
        ("X-Content-Type-Options", "nosniff".to_string()),
        ("Referrer-Policy", "no-referrer".to_string()),
        ("Content-Security-Policy", CSP.to_string()),
        ("Cache-Control", if reply.cache { "no-cache" } else { "no-store" }.to_string()),
    ];
    if reply.status == 401 {
        headers.push(("WWW-Authenticate", "Basic realm=\"fincial\", charset=\"UTF-8\"".to_string()));
    }
    let (mut status, mut body) = (reply.status, reply.body);
    // 會被瀏覽器記住的內容（靜態檔、GET 的資料）才算雜湊：當版本標記，壓縮結果也記下來重用
    let hash = (reply.cache && status == 200).then(|| content_hash(&body));
    if let Some(hash) = hash {
        let tag = format!("W/\"{hash:016x}\"");
        if etag_matches(if_none_match, &tag) {
            (status, body) = (304, Vec::new());
        }
        headers.push(("ETag", tag));
    }
    if compressible(reply.content_type) {
        headers.push(("Vary", "Accept-Encoding".to_string()));
        if body.len() >= GZIP_MIN
            && accepts_gzip(accept_encoding)
            && let Some(z) = hash.map_or_else(|| gzip(&body), |h| gzip_cached(&body, h))
        {
            body = z;
            headers.push(("Content-Encoding", "gzip".to_string()));
        }
    }
    Wire { status, headers, body }
}

fn respond(mut req: Request, cfg: &Config) {
    let method = match req.method() {
        Method::Get => "GET",
        Method::Post => "POST",
        _ => "OTHER",
    }
    .to_string();
    let path = req.url().to_string();
    let find = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.to_string());
    let (auth, accept, if_none_match) = (find("Authorization"), find("Accept-Encoding"), find("If-None-Match"));
    let name = path.split('?').next().unwrap_or("").strip_prefix("/api/").unwrap_or("").to_string();
    // 會改資料的功能：先檢查密碼和寫入標頭（上傳的檔還沒讀）
    let gate = if method == "POST" && WRITE_API.contains(&name.as_str()) {
        write_gate(cfg, auth.as_deref(), find(WRITE_HEADER).as_deref())
    } else {
        None
    };
    let reply = if let Some(denied) = gate {
        denied
    } else if method == "POST" && name == "library_upload" {
        upload(&mut req, cfg, &path)
    } else if method == "GET" && ["library_file", "model_file"].contains(&name.as_str()) {
        // 書的原檔、模型檔：直接從硬碟送（檔可能很大，不整個讀進記憶體）
        let file = if name == "model_file" { model_file(cfg, auth.as_deref()) } else { library_file(cfg, &path, auth.as_deref()) };
        match file {
            Ok((file, headers)) => {
                let mut res = Response::from_file(file).with_status_code(200);
                for (name, value) in &headers {
                    res = res.with_header(header(name, value));
                }
                let _ = req.respond(res);
                return;
            }
            Err(reply) => reply,
        }
    } else {
        let mut body = Vec::new();
        let too_large = req.body_length().is_some_and(|n| n as u64 > MAX_BODY)
            || req.as_reader().take(MAX_BODY + 1).read_to_end(&mut body).map_or(true, |n| n as u64 > MAX_BODY);
        if too_large { Reply::text(413, "請求太大") } else { route(cfg, &method, &path, auth.as_deref(), &body) }
    };

    let wire = encode(reply, accept.as_deref(), if_none_match.as_deref());
    let mut res = Response::from_data(wire.body).with_status_code(wire.status);
    for (name, value) in &wire.headers {
        res = res.with_header(header(name, value));
    }
    let _ = req.respond(res);
}

/// 讀書頁「打開」「下載」：書庫裡一本書的原檔和回應標頭。PDF、圖片可以在瀏覽器裡直接打開（`dl=1` 時也下載），
/// 其他的一律下載：網頁、SVG 這類檔不在這個網站裡打開，裡面的程式不會執行
fn library_file(cfg: &Config, path: &str, auth: Option<&str>) -> Result<(std::fs::File, Vec<(&'static str, String)>), Reply> {
    if let Some(pw) = &cfg.password
        && !authorized(auth, pw)
    {
        return Err(Reply::text(401, "需要密碼"));
    }
    let dir = cfg.db.parent().unwrap_or(Path::new("."));
    let id = query_param(path, "id").unwrap_or_default();
    let Some(o) = fincial_app::library::original_file(dir, id.trim()) else { return Err(Reply::text(404, "書庫裡沒有這本書的原檔")) };
    let file = std::fs::File::open(&o.path).map_err(|e| Reply::text(404, format!("打不開原檔：{e}")))?;
    let ext = o.ext.to_ascii_lowercase();
    let inline = query_param(path, "dl").is_none() && INLINE_EXTS.contains(&ext.as_str());
    Ok((file, vec![
        ("Content-Type", file_type(&ext).to_string()),
        ("Content-Disposition", content_disposition(&o.name, inline)),
        ("X-Content-Type-Options", "nosniff".to_string()),
        ("Cache-Control", "private, max-age=3600".to_string()),
    ]))
}

/// 下載股市預測模型檔：檔名加上資料到哪一天，和別天下載的分得開
fn model_file(cfg: &Config, auth: Option<&str>) -> Result<(std::fs::File, Vec<(&'static str, String)>), Reply> {
    use fincial_app::modelfile;
    if let Some(pw) = &cfg.password
        && !authorized(auth, pw)
    {
        return Err(Reply::text(401, "需要密碼"));
    }
    let path = cfg.db.parent().unwrap_or(Path::new(".")).join(modelfile::FILE);
    let card = modelfile::card(&path).map_err(|e| Reply::text(500, format!("{e:#}")))?.ok_or_else(|| Reply::text(404, "還沒有模型檔，今晚更新後才有"))?;
    let file = std::fs::File::open(&path).map_err(|e| Reply::text(404, format!("打不開模型檔：{e}")))?;
    Ok((file, vec![
        ("Content-Type", "application/octet-stream".to_string()),
        ("Content-Disposition", content_disposition(&modelfile::download_name(&card), false)),
        ("X-Content-Type-Options", "nosniff".to_string()),
        ("Cache-Control", "private, no-cache".to_string()),
    ]))
}

/// 可以在瀏覽器裡直接打開的原檔（其他的一律下載）
const INLINE_EXTS: &[&str] = &["pdf", "png", "jpg", "jpeg", "gif", "webp", "bmp"];

fn file_type(ext: &str) -> &'static str {
    match ext {
        "pdf" => "application/pdf",
        "epub" => "application/epub+zip",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "gif" => "image/gif",
        "webp" => "image/webp",
        "bmp" => "image/bmp",
        "txt" | "md" => "text/plain",
        "docx" => "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "doc" => "application/msword",
        _ => "application/octet-stream",
    }
}

/// 下載時的檔名：中文檔名用 RFC 5987（filename*），舊瀏覽器看 filename（非英數字換成 _）
fn content_disposition(name: &str, inline: bool) -> String {
    let ascii: String = name.chars().map(|c| if c.is_ascii_alphanumeric() || " .-_()[]".contains(c) { c } else { '_' }).collect();
    let mut enc = String::new();
    for b in name.bytes() {
        if b.is_ascii_alphanumeric() || b"-._~".contains(&b) {
            enc.push(b as char);
        } else {
            enc.push_str(&format!("%{b:02X}"));
        }
    }
    format!("{}; filename=\"{ascii}\"; filename*=UTF-8''{enc}", if inline { "inline" } else { "attachment" })
}

/// 會改資料的請求：密碼對、而且有寫入標頭才放行（回傳 None）
fn write_gate(cfg: &Config, auth: Option<&str>, write: Option<&str>) -> Option<Reply> {
    if let Some(pw) = &cfg.password
        && !authorized(auth, pw)
    {
        return Some(Reply::text(401, "需要密碼"));
    }
    (write.map(str::trim) != Some("1")).then(|| Reply::text(403, "這個功能要從 fincial 的頁面送出"))
}

/// 網址參數（`?name=...`，百分比編碼）
fn query_param(path: &str, key: &str) -> Option<String> {
    let query = path.split_once('?')?.1;
    query.split('&').filter_map(|kv| kv.split_once('=')).find(|(k, _)| *k == key).map(|(_, v)| percent_decode(v))
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%'
            && let Some(h) = b.get(i + 1..i + 3).and_then(|h| std::str::from_utf8(h).ok()).and_then(|h| u8::from_str_radix(h, 16).ok())
        {
            out.push(h);
            i += 3;
        } else {
            out.push(b[i]);
            i += 1;
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// 上傳一個檔到書庫：內容直接寫到 data/library/incoming/（不讀進記憶體），最大 16 GB（等於不設限）；檔名在網址的 `name` 參數
fn upload(req: &mut Request, cfg: &Config, path: &str) -> Reply {
    use fincial_app::library;
    let dir = cfg.db.parent().unwrap_or(Path::new("."));
    let name = query_param(path, "name").unwrap_or_default();
    if name.trim().is_empty() {
        return Reply::text(400, "缺少檔名");
    }
    // 檔名像帳號密碼、或不是文件：內容一個位元組都不讀
    if library::looks_secret(&name) {
        return Reply::text(400, format!("「{}」的檔名看起來像帳號密碼或金鑰，為了安全不讀", library::clean_name(&name)));
    }
    if let Some((_, ext)) = library::clean_name(&name).rsplit_once('.')
        && let Some(why) = library::extract::unsupported_reason(ext)
    {
        return Reply::text(400, why);
    }
    if req.body_length().is_some_and(|n| n as u64 > library::MAX_BYTES) {
        return Reply::text(413, format!("檔案超過 {}", library::size_text(library::MAX_BYTES)));
    }
    static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let incoming = library::incoming_dir(dir);
    if let Err(e) = std::fs::create_dir_all(&incoming) {
        return Reply::text(500, format!("無法建立上傳資料夾：{e}"));
    }
    let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let tmp = incoming.join(format!("up-{}-{seq}-{}", std::process::id(), SystemTime::now().duration_since(SystemTime::UNIX_EPOCH).map_or(0, |d| d.as_nanos())));
    let copied = std::fs::File::create(&tmp).and_then(|mut f| std::io::copy(&mut req.as_reader().take(library::MAX_BYTES + 1), &mut f));
    match copied {
        Ok(n) if n > library::MAX_BYTES => {
            let _ = std::fs::remove_file(&tmp);
            Reply::text(413, format!("檔案超過 {}", library::size_text(library::MAX_BYTES)))
        }
        Ok(_) => match library::add_upload(dir, &tmp, &name) {
            Ok(meta) => Reply::json(&meta),
            Err(e) => Reply::text(400, format!("{e:#}")),
        },
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Reply::text(500, format!("上傳中斷：{e}"))
        }
    }
}

pub fn run(cfg: Config, bind: &str) -> Result<()> {
    let addr: SocketAddr = bind.parse().with_context(|| format!("位址格式錯誤：{bind}（例如 0.0.0.0:8787）"))?;
    if !addr.ip().is_loopback() && cfg.password.as_deref().is_none_or(str::is_empty) {
        bail!("綁定在 {addr} 會讓區域網路上的其他裝置連線：請先設定環境變數 FINCIAL_WEB_PASSWORD");
    }
    anyhow::ensure!(cfg.db.exists(), "找不到資料庫 {}", cfg.db.display());
    let server = Server::http(addr).map_err(|e| anyhow::anyhow!("無法監聽 {addr}：{e}"))?;
    println!("fincial 網頁版：http://{addr}/（資料庫 {}；{}）", cfg.db.display(), if cfg.password.is_some() { "需要密碼" } else { "僅限本機" });
    println!("iPhone：在同一個 Wi-Fi 用 Safari 開啟 http://<這台電腦的 IP>:{}/，再按「分享 → 加入主畫面」", addr.port());
    // 書庫的背景工作：讀上傳的書、讀完一本做一輪自我測驗
    let dir = cfg.db.parent().unwrap_or(Path::new(".")).to_path_buf();
    fincial_app::library::start_worker(dir.clone());
    // 先把書庫載入記憶體：搜尋電子書、大腦回答書的問題時不用等（883 本書要一兩分鐘）
    std::thread::Builder::new().name("library-warm".into()).spawn(move || drop(fincial_app::library::library(&dir)))?;
    let cfg = Arc::new(cfg);
    for req in server.incoming_requests() {
        let cfg = Arc::clone(&cfg);
        std::thread::spawn(move || respond(req, &cfg));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(password: Option<&str>) -> Config {
        Config { db: PathBuf::from("/不存在/fincial.db"), password: password.map(String::from) }
    }

    #[test]
    fn basic_auth_and_base64() {
        // "user:秘密" 的 base64
        assert_eq!(base64_decode("dXNlcjrnp5jlr4Y=").unwrap(), "user:秘密".as_bytes());
        assert!(authorized(Some("Basic dXNlcjrnp5jlr4Y="), "秘密"));
        assert!(!authorized(Some("Basic dXNlcjrnp5jlr4Y="), "秘"));
        assert!(!authorized(Some("Bearer x"), "秘密"));
        assert!(!authorized(None, "秘密"));
        assert!(constant_time_eq(b"abc", b"abc") && !constant_time_eq(b"abc", b"abcd") && !constant_time_eq(b"", b"a"));
    }

    #[test]
    fn routes_assets_auth_and_errors() {
        let open = cfg(None);
        let page = route(&open, "GET", "/", None, b"");
        assert_eq!((page.status, page.content_type), (200, "text/html; charset=utf-8"));
        assert!(String::from_utf8_lossy(&page.body).contains("fincial 風險工具"));
        assert_eq!(route(&open, "GET", "/app.js?v=1", None, b"").status, 200);
        // 開頁先抓資料的小程式：要在 app.js 之前載入
        let boot = route(&open, "GET", "/boot.js", None, b"");
        assert_eq!((boot.status, boot.content_type), (200, "text/javascript; charset=utf-8"));
        let html = String::from_utf8_lossy(&page.body);
        assert!(html.find("boot.js").unwrap() < html.find("app.js").unwrap());
        assert_eq!(route(&open, "GET", "/../Cargo.toml", None, b"").status, 404);
        assert_eq!(route(&open, "DELETE", "/", None, b"").status, 405);
        assert_eq!(route(&open, "POST", "/api/nope", None, b"").status, 404);
        // 資料庫不存在：回 500 與說明，而不是讓程式當掉
        let r = route(&open, "POST", "/api/risk", None, b"");
        assert_eq!(r.status, 500);
        assert_eq!(route(&open, "POST", "/api/decision", None, b"{bad json").status, 500);

        let locked = cfg(Some("秘密"));
        assert_eq!(route(&locked, "GET", "/", None, b"").status, 401);
        assert_eq!(route(&locked, "POST", "/api/risk", Some("Basic dXNlcjp4"), b"").status, 401);
        assert_eq!(route(&locked, "GET", "/", Some("Basic dXNlcjrnp5jlr4Y="), b"").status, 200);
    }

    #[test]
    fn chart_compare_reads_file_next_to_db() {
        // 檔案不存在：回空物件（頁面顯示「還沒有資料」），不是錯誤
        let missing = route(&cfg(None), "POST", "/api/chart_compare", None, b"");
        assert_eq!((missing.status, missing.body.as_slice()), (200, b"{}".as_slice()));
        let dir = std::env::temp_dir().join(format!("fincial-chart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(fincial_app::CHART_COMPARE_FILE), r#"{"as_of":"2026-12-02","stocks":{}}"#).unwrap();
        let open = Config { db: dir.join("fincial.db"), password: None };
        let r = route(&open, "POST", "/api/chart_compare", None, b"");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r.status, 200);
        assert!(String::from_utf8_lossy(&r.body).contains("2026-12-02"));
    }

    #[test]
    fn gzip_and_etag() {
        let get = |w: &Wire, name: &str| w.headers.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone());
        let js = || route(&cfg(None), "GET", "/app.js", None, b"");
        let size = js().body.len();

        let w = encode(js(), Some("gzip, deflate, br, zstd"), None);
        assert_eq!((w.status, get(&w, "Content-Encoding").as_deref()), (200, Some("gzip")));
        assert_eq!(get(&w, "Vary").as_deref(), Some("Accept-Encoding"));
        assert!(w.body.len() < size / 2, "{} → {}", size, w.body.len());
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(&w.body[..]).read_to_end(&mut plain).unwrap();
        assert_eq!(plain, js().body);

        // 版本標記沒變：304、沒有內容；變了就照常送
        let tag = get(&w, "ETag").unwrap();
        let same = encode(js(), Some("gzip"), Some(&tag));
        assert_eq!((same.status, same.body.len(), get(&same, "Content-Encoding")), (304, 0, None));
        assert_eq!(encode(js(), Some("gzip"), Some("W/\"0\"")).status, 200);
        assert_eq!(encode(js(), None, Some(tag.trim_start_matches("W/"))).status, 304);

        // 不接受 gzip、圖片、太小：原樣送出
        assert_eq!(encode(js(), None, None).body.len(), size);
        assert_eq!(encode(js(), Some("gzip;q=0, br"), None).body.len(), size);
        let png = encode(route(&cfg(None), "GET", "/icon.png", None, b""), Some("gzip"), None);
        assert_eq!((get(&png, "Content-Encoding"), get(&png, "Vary")), (None, None));
        assert_eq!(get(&encode(Reply::text(404, "找不到"), Some("gzip"), None), "Content-Encoding"), None);

        // 資料（API）：壓縮、不加版本標記、不留快取；要密碼時附上驗證標頭
        let big = Reply::json(&vec!["一段重複的資料"; 500]);
        let api = encode(big, Some("gzip"), None);
        assert_eq!((get(&api, "Content-Encoding").as_deref(), get(&api, "ETag")), (Some("gzip"), None));
        assert_eq!(get(&api, "Cache-Control").as_deref(), Some("no-store"));
        let locked = encode(route(&cfg(Some("秘密")), "GET", "/", None, b""), Some("gzip"), None);
        assert_eq!((locked.status, get(&locked, "ETag")), (401, None));
        assert!(get(&locked, "WWW-Authenticate").is_some());

        assert!(accepts_gzip(Some("*")) && accepts_gzip(Some("GZIP")) && accepts_gzip(Some("br, gzip;q=0.5")));
        assert!(!accepts_gzip(None) && !accepts_gzip(Some("br")) && !accepts_gzip(Some("gzip;q=0, *")) && !accepts_gzip(Some("*;q=0")));
    }

    #[test]
    fn data_by_get_with_version_and_file_cache() {
        let dir = std::env::temp_dir().join(format!("fincial-get-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(fincial_app::CHART_COMPARE_FILE);
        std::fs::write(&file, r#"{"as_of":"2026-12-01","stocks":{}}"#).unwrap();
        let open = Config { db: dir.join("fincial.db"), password: None };
        let get = |w: &Wire, name: &str| w.headers.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone());
        let fetch = || route(&open, "GET", "/api/chart_compare", None, b"");

        let first = fetch();
        assert_eq!((first.status, first.cache), (200, true));
        assert!(String::from_utf8_lossy(&first.body).contains("2026-12-01"));
        // 版本標記沒變：304、沒有內容；POST 照舊回完整內容、不留快取
        let tag = get(&encode(fetch(), Some("gzip"), None), "ETag").unwrap();
        assert_eq!(encode(fetch(), Some("gzip"), Some(&tag)).status, 304);
        let post = route(&open, "POST", "/api/chart_compare", None, b"");
        assert_eq!((post.status, post.cache, &post.body), (200, false, &first.body));

        // 檔案更新後拿到新內容（不是記住的舊內容），版本標記也跟著變
        std::fs::write(&file, r#"{"as_of":"2026-12-02","stocks":{},"note":"新的"}"#).unwrap();
        let second = encode(fetch(), Some("gzip"), Some(&tag));
        assert_eq!(second.status, 200);
        assert_ne!(get(&second, "ETag").unwrap(), tag);
        assert!(String::from_utf8_lossy(&fetch().body).contains("2026-12-02"));

        // 要參數的功能不能用 GET；不存在的回 404
        assert_eq!(route(&open, "GET", "/api/decision", None, b"").status, 405);
        assert_eq!(route(&open, "GET", "/api/nope", None, b"").status, 404);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn brain_answers_from_files_next_to_db() {
        let dir = std::env::temp_dir().join(format!("fincial-brain-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(fincial_app::STOCK_TURNING_FILE),
            r#"{"as_of":"2026-12-03","stocks":[{"stock_id":"2330","name":"台積電","light":"紅","prob":{"up":0.64}}]}"#,
        )
        .unwrap();
        let open = Config { db: dir.join("fincial.db"), password: None };
        let r = route(&open, "POST", "/api/brain", None, r#"{"q":"台積電","ctx":{}}"#.as_bytes());
        assert_eq!(r.status, 200);
        let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!((v["kind"].as_str(), v["ctx"]["stock"].as_str()), (Some("stock"), Some("2330")));
        // 接著問「它」：帶上一題的股票
        let r = route(&open, "POST", "/api/brain", None, r#"{"q":"它呢","ctx":{"stock":"2330"}}"#.as_bytes());
        assert!(String::from_utf8_lossy(&r.body).contains("台積電"));
        // 沒有資料也能回答（說明）；格式錯誤回 500；不能用 GET
        let empty = route(&cfg(None), "POST", "/api/brain", None, br#"{"q":""}"#);
        assert_eq!(empty.status, 200);
        assert_eq!(route(&open, "POST", "/api/brain", None, b"{bad").status, 500);
        assert_eq!(route(&open, "GET", "/api/brain", None, b"").status, 405);
        // 還不會回答的問題記在資料目錄
        assert_eq!(route(&open, "POST", "/api/brain", None, r#"{"q":"今天天氣好嗎","ctx":{}}"#.as_bytes()).status, 200);
        assert!(std::fs::read_to_string(dir.join(fincial_app::UNKNOWN_FILE)).unwrap().contains("今天天氣好嗎"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn library_writes_need_password_and_header() {
        let locked = cfg(Some("pw"));
        assert_eq!(write_gate(&locked, None, Some("1")).map(|r| r.status), Some(401));
        let auth = format!("Basic {}", "dTpwdw==");
        assert_eq!(write_gate(&locked, Some(&auth), None).map(|r| r.status), Some(403), "沒有寫入標頭（別的網站送的）");
        assert_eq!(write_gate(&locked, Some(&auth), Some("1")), None);
        assert_eq!(write_gate(&cfg(None), None, Some("1")), None);
        assert_eq!(query_param("/api/library_upload?x=1&name=%E6%9B%B8%20a%2Bb.pdf", "name").as_deref(), Some("書 a+b.pdf"));
        assert_eq!(percent_decode("%zz%41"), "%zzA");
        // 書庫的資料：還沒有書也回得出來；搜尋、拿掉不存在的書
        let dir = std::env::temp_dir().join(format!("fincial-lib-api-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let open = Config { db: dir.join("fincial.db"), password: None };
        let r = route(&open, "GET", "/api/library", None, b"");
        assert_eq!(r.status, 200);
        let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["summary"]["total"], 0);
        assert_eq!(route(&open, "POST", "/api/library_search", None, r#"{"q":"安全邊際"}"#.as_bytes()).status, 200);
        assert_eq!(route(&open, "POST", "/api/library_delete", None, br#"{"id":"b1"}"#).status, 500);
        let fb = route(&open, "POST", "/api/brain_feedback", None, r#"{"q":"安全邊際是什麼","vote":1,"refs":[{"book":"b1","passage":3}]}"#.as_bytes());
        assert_eq!(fb.status, 200);
        assert!(std::fs::read_to_string(dir.join(fincial_app::library::FEEDBACK_FILE)).unwrap().contains("安全邊際"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn web_books_names_and_gates() {
        assert_eq!(web_name("Reminiscences of a Stock Operator", "Edwin Lefevre", "epub"), "Reminiscences of a Stock Operator - Edwin Lefevre.epub");
        assert_eq!(web_name("a/b:c*?\"<>|", "", "pdf"), "a b c.pdf");
        assert_eq!(web_name("  ", "x", "txt"), "網路上的電子書.txt");
        assert!(WRITE_API.contains(&"library_fetch") && POST_API.contains(&"library_fetch") && POST_API.contains(&"web_books"));
        assert!(WRITE_API.contains(&"coder") && POST_API.contains(&"coder"), "寫程式要 POST、要寫入標頭");
        assert!(WRITE_API.contains(&"code_check") && POST_API.contains(&"code_check"), "檢查程式要 POST、要寫入標頭（會在沙盒裡執行、寫紀錄）");
        let open = Config { db: std::env::temp_dir().join("fincial-web-none.db"), password: None };
        let r = route(&open, "POST", "/api/web_books", None, br#"{"q":"x","source":"nope"}"#);
        assert_eq!(r.status, 500, "沒有這個網站");
        let r = route(&open, "POST", "/api/library_fetch", None, br#"{"url":"https://evil.example.com/a.pdf","title":"a"}"#);
        assert_eq!(r.status, 500);
        assert!(String::from_utf8_lossy(&r.body).contains("只能從"), "不在名單上的網站不下載");
    }

    #[test]
    fn model_file_needs_the_password_and_carries_the_day() {
        use fincial_app::modelfile::FILE;
        use fincial_nn::gguf::{self, Data, Tensor, Value};
        let dir = std::env::temp_dir().join(format!("fincial-model-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cfg = Config { db: dir.join("fincial.db"), password: Some("pw".into()) };
        let ok = Some("Basic ZmluY2lhbDpwdw==");
        assert_eq!(model_file(&cfg, None).err().unwrap().status, 401);
        assert_eq!(model_file(&cfg, ok).err().unwrap().status, 404);
        assert_eq!(route(&cfg, "GET", "/api/model", ok, b"").body, b"null");
        let meta = [("general.architecture", "fincialstock"), ("fincialstock.data_through", "2026-12-23")].map(|(k, v)| (k.to_string(), Value::Text(v.into())));
        let one = [Tensor { name: "stock.library.answer".into(), dims: vec![1], data: Data::F32(vec![0.5].into()) }];
        gguf::write(&mut std::fs::File::create(dir.join(FILE)).unwrap(), &meta, &one, "fincialstock.check").unwrap();
        let (_, h) = model_file(&cfg, ok).unwrap();
        assert!(h[1].1.starts_with("attachment; filename=\"fincial-stock-2026-12-23.gguf\""), "{}", h[1].1);
        let card = route(&cfg, "GET", "/api/model", ok, b"");
        assert!(card.cache && String::from_utf8_lossy(&card.body).contains("\"library\":1"));
        // 不是我們的模型檔：說明是錯誤，下載不給
        std::fs::write(dir.join(FILE), b"GGUF").unwrap();
        assert_eq!(model_file(&cfg, ok).err().unwrap().status, 500);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn library_file_sends_only_catalog_books_with_safe_headers() {
        let dir = std::env::temp_dir().join(format!("fincial-file-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("library/b1")).unwrap();
        std::fs::write(dir.join("library/b1/original.pdf"), b"%PDF-1.4").unwrap();
        std::fs::create_dir_all(dir.join("library/b2")).unwrap();
        std::fs::write(dir.join("library/b2/original.html"), b"<script>alert(1)</script>").unwrap();
        let book = |id: &str, name: &str, ext: &str| serde_json::json!({"id": id, "name": name, "ext": ext, "bytes": 8, "hash": id, "uploaded_at": "", "status": "已讀"});
        std::fs::write(dir.join("library.json"), serde_json::json!({"books": [book("b1", "書/價值 筆記.pdf", "pdf"), book("b2", "page.html", "html")]}).to_string()).unwrap();
        let cfg = Config { db: dir.join("fincial.db"), password: Some("pw".into()) };
        let ok = Some("Basic ZmluY2lhbDpwdw==");
        assert_eq!(library_file(&cfg, "/api/library_file?id=b1", None).err().unwrap().status, 401);
        assert_eq!(library_file(&cfg, "/api/library_file?id=nope", ok).err().unwrap().status, 404);
        assert_eq!(library_file(&cfg, "/api/library_file?id=..%2Flibrary.json", ok).err().unwrap().status, 404);
        let (_, h) = library_file(&cfg, "/api/library_file?id=b1", ok).unwrap();
        let get = |h: &[(&str, String)], k: &str| h.iter().find(|x| x.0 == k).unwrap().1.clone();
        assert_eq!(get(&h, "Content-Type"), "application/pdf");
        assert_eq!(get(&h, "Content-Disposition"), "inline; filename=\"__ __.pdf\"; filename*=UTF-8''%E5%83%B9%E5%80%BC%20%E7%AD%86%E8%A8%98.pdf");
        let (_, h) = library_file(&cfg, "/api/library_file?id=b1&dl=1", ok).unwrap();
        assert!(get(&h, "Content-Disposition").starts_with("attachment;"));
        let (_, h) = library_file(&cfg, "/api/library_file?id=b2", ok).unwrap();
        assert!(get(&h, "Content-Disposition").starts_with("attachment;"), "網頁檔一律下載，不在網站裡打開");
        assert_eq!(get(&h, "Content-Type"), "application/octet-stream");
        assert_eq!(get(&h, "X-Content-Type-Options"), "nosniff");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn warrant_list_reads_file_once_but_sees_updates() {
        let dir = std::env::temp_dir().join(format!("fincial-wl-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(fincial_app::WARRANT_LIST_FILE);
        let open = Config { db: dir.join("fincial.db"), password: None };
        let list = |id: &str| {
            let r = route(&open, "POST", "/api/warrant_list", None, format!(r#"{{"id":"{id}"}}"#).as_bytes());
            serde_json::from_slice::<serde_json::Value>(&r.body).unwrap()
        };
        assert!(list("3017")["rows"].is_null(), "檔案還不存在");
        std::fs::write(&file, r#"{"as_of":"2026-12-02","reasons":{},"stocks":{"3017":[["043363"]]}}"#).unwrap();
        assert_eq!(list("3017")["rows"][0][0], "043363");
        assert_eq!(list("9999")["rows"].as_array().map(Vec::len), Some(0));
        std::fs::write(&file, r#"{"as_of":"2026-12-03","reasons":{},"stocks":{"3017":[["065161"],["043363"]]}}"#).unwrap();
        let v = list("3017");
        assert_eq!((v["as_of"].as_str(), v["rows"][0][0].as_str()), (Some("2026-12-03"), Some("065161")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn gzip_cache_gives_the_same_bytes() {
        let body = serde_json::to_vec(&vec!["重複的資料"; 400]).unwrap();
        let hash = content_hash(&body);
        let first = gzip_cached(&body, hash).unwrap();
        assert_eq!(gzip_cached(&body, hash).unwrap(), first);
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(&first[..]).read_to_end(&mut plain).unwrap();
        assert_eq!(plain, body);
    }

    #[test]
    fn refuses_lan_without_password() {
        let err = run(cfg(None), "0.0.0.0:0").unwrap_err().to_string();
        assert!(err.contains("FINCIAL_WEB_PASSWORD"), "{err}");
        assert!(run(cfg(Some("")), "0.0.0.0:0").is_err(), "空密碼也不行");
    }

    /// 每晚自動讀的 RSS：還沒讀過時也列得出 12 個來源；找東西要用 POST
    #[test]
    fn feeds_page_lists_the_sources_before_the_first_read() {
        let dir = std::env::temp_dir().join(format!("fincial-serve-feeds-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("fincial.db");
        drop(SqliteStorage::open(&db).unwrap());
        let open = Config { db, password: None };
        let r = route(&open, "GET", "/api/feeds", None, b"");
        assert_eq!((r.status, r.cache), (200, true));
        let v: serde_json::Value = serde_json::from_slice(&r.body).unwrap();
        assert_eq!(v["sources"].as_array().unwrap().len(), fincial_app::feeds::SOURCES.len());
        assert!(v["sources"][0]["last"].is_null() && v["items"].as_array().unwrap().is_empty());
        assert_eq!(route(&open, "GET", "/api/feeds_find", None, b"").status, 405);
        let r = route(&open, "GET", "/api/wiki", None, b"");
        assert_eq!((r.status, String::from_utf8(r.body).unwrap()), (200, r#"{"books":0,"topics":[]}"#.to_string()));
        let r = route(&open, "POST", "/api/feeds_find", None, r#"{"q":"2330","kind":"公告"}"#.as_bytes());
        assert_eq!((r.status, String::from_utf8(r.body).unwrap()), (200, r#"{"items":[]}"#.to_string()));
        let r = route(&open, "POST", "/api/feeds_drop", None, br#"{"id":"xgood"}"#);
        assert_eq!((r.status, String::from_utf8(r.body).unwrap()), (200, r#"{"ok":false}"#.to_string()), "沒有這個網站");
        assert!(!dir.join(fincial_app::feeds::DB_FILE).exists(), "只看不讀的時候不會建立檔案");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

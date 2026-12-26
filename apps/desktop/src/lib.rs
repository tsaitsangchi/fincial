//! fincial 桌面版：以 Tauri 顯示風險報告與持股建議。
//!
//! 計算全部在 `fincial_app`（與 CLI 相同）；這裡只負責找到資料庫、把結果交給畫面。
//! 檢視報告**不寫入**紙上交易紀錄（那由 `fincial daily` 負責）。
//! 書庫（上傳的書、讀書和自我改進的閉環，docs/LIBRARY.md）和大腦的回饋會寫在資料庫旁的資料目錄。
//!
//! 資料庫位置（依序）：環境變數 `FINCIAL_DB`；從目前目錄與執行檔目錄往上找 `data/fincial.db`；
//! App 的資料目錄（手機上只有這個位置可用）下的 `fincial.db`。

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use fincial_app::plan;
use fincial_app::{AdviceReport, DecisionReport, RiskReport, VersionEvaluation};
use fincial_storage::SqliteStorage;
use serde::Serialize;

fn find_db() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("FINCIAL_DB") {
        let p = PathBuf::from(p);
        return if p.exists() { Ok(p) } else { Err(format!("FINCIAL_DB 指定的資料庫不存在：{}", p.display())) };
    }
    let starts: Vec<PathBuf> = [std::env::current_dir().ok(), std::env::current_exe().ok().and_then(|e| e.parent().map(Path::to_path_buf))]
        .into_iter()
        .flatten()
        .collect();
    for start in &starts {
        for dir in start.ancestors() {
            let candidate = dir.join("data").join("fincial.db");
            if candidate.exists() {
                return Ok(candidate);
            }
        }
    }
    match APP_DATA_DB.get() {
        Some(p) if p.exists() => Ok(p.clone()),
        Some(p) => Err(format!("找不到資料庫：請把 fincial.db 放到 {}，或設定環境變數 FINCIAL_DB", p.display())),
        None => Err("找不到資料庫 data/fincial.db：請設定環境變數 FINCIAL_DB，或從專案目錄啟動".into()),
    }
}

/// App 資料目錄下的資料庫位置（啟動時設定）。
static APP_DATA_DB: OnceLock<PathBuf> = OnceLock::new();

fn open() -> Result<SqliteStorage, String> {
    let path = find_db()?;
    SqliteStorage::open(&path).map_err(|e| format!("無法開啟資料庫 {}：{e}", path.display()))
}

/// 在背景執行緒執行資料庫工作，避免畫面卡住。
async fn blocking<T: Send + 'static>(f: impl FnOnce() -> Result<T, String> + Send + 'static) -> Result<T, String> {
    tauri::async_runtime::spawn_blocking(f).await.map_err(|e| format!("背景工作失敗：{e}"))?
}

#[derive(Serialize)]
struct Info {
    db: String,
    version: String,
}

#[tauri::command]
async fn info() -> Result<Info, String> {
    blocking(|| Ok(Info { db: find_db()?.display().to_string(), version: env!("CARGO_PKG_VERSION").into() })).await
}

#[tauri::command]
async fn risk() -> Result<RiskReport, String> {
    blocking(|| fincial_app::latest_risk(&open()?).map_err(|e| format!("{e:#}"))).await
}

#[tauri::command]
async fn decision(holdings: Vec<String>, target_vol: f64) -> Result<DecisionReport, String> {
    blocking(move || {
        let holdings: Vec<String> = holdings.into_iter().map(|h| h.trim().to_string()).filter(|h| !h.is_empty()).collect();
        fincial_app::decision_report(&open()?, target_vol, &holdings).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 每晚算好的「今天要做的事」（crates/app/src/plan.rs）
fn todays() -> Result<plan::Plan, String> {
    plan::Plan::read(&data_dir()?).map_err(|e| format!("{e:#}"))?.ok_or_else(|| "今天要做的事還沒有算好：要等每日更新跑過一次".into())
}

/// 今天要做的事：使用者填的金額和持股只拿來算，不存、不記錄
#[tauri::command]
async fn todo(ask: plan::Ask) -> Result<plan::Todo, String> {
    blocking(move || Ok(plan::todo(&todays()?, &ask, plan::now()))).await
}

/// 名單上的每一檔和合用的權證
#[tauri::command]
async fn plan() -> Result<plan::Board, String> {
    blocking(|| Ok(plan::board(&todays()?, plan::now()))).await
}

/// 一檔股票照名單怎麼做
#[tauri::command]
async fn stock_plan(id: String) -> Result<Option<plan::View>, String> {
    blocking(move || Ok(plan::view(&todays()?, id.trim(), plan::now()))).await
}

#[tauri::command]
async fn evaluation() -> Result<Vec<VersionEvaluation>, String> {
    blocking(|| fincial_app::evaluate_db(&find_db()?).map_err(|e| format!("{e:#}"))).await
}

/// 操作建議：讀取資料庫旁的 `paper_trading.json`（由 `fincial daily` 的紙上交易步驟產生）。
#[tauri::command]
async fn advice() -> Result<AdviceReport, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::ADVICE_FILE);
        fincial_app::advice(&open()?, &file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 權證組合：讀取資料庫旁的 `warrants_top.json`（由 `fincial daily` 的權證步驟產生）。
#[tauri::command]
async fn warrants() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::WARRANTS_FILE);
        fincial_app::warrants(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 一檔股票的全部權證和不符合條件的原因：讀取資料庫旁的 `warrants_by_stock.json`（由 `fincial daily` 的權證步驟產生）。
#[tauri::command]
async fn warrant_list(id: String) -> Result<serde_json::Value, String> {
    blocking(move || {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::WARRANT_LIST_FILE);
        fincial_app::warrant_list(&file, id.trim()).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 大腦（AI 對話分頁）：用資料庫旁的 brain.json 和頁面檔案回答問題；不用付費 AI、不編數字。
#[tauri::command]
async fn brain(q: String, ctx: Option<fincial_app::BrainCtx>) -> Result<fincial_app::BrainReply, String> {
    blocking(move || {
        let db = find_db()?;
        let dir = db.parent().unwrap_or(Path::new("."));
        let reply = fincial_app::Brain::load(dir).ask(&q, &ctx.unwrap_or_default());
        // 還不會回答、或有條件沒用上的問題記下來，之後用來加新的問法；記不下來也照常回答
        if (reply.kind == "unknown" || !reply.missed.is_empty())
            && let Err(e) = fincial_app::record_unknown(dir, &q, &reply.missed)
        {
            eprintln!("無法記下大腦不會回答的問題：{e}");
        }
        // 每題都記一行（閉環用來學「換個說法」）
        if !q.trim().is_empty() {
            let refs: Vec<(String, u32)> = reply.refs.iter().map(|r| (r.book.clone(), r.passage)).collect();
            fincial_app::library::log_ask(dir, &q, &reply.kind, reply.kind != "unknown", &refs);
        }
        Ok(reply)
    })
    .await
}

/// 資料目錄（資料庫旁）；第一次用到書庫時啟動背景讀書的工作
fn data_dir() -> Result<PathBuf, String> {
    let db = find_db()?;
    let dir = db.parent().unwrap_or(Path::new(".")).to_path_buf();
    fincial_app::library::start_worker(dir.clone());
    Ok(dir)
}

/// 書庫：目錄、閉環的紀錄、AI 核心、規則檢驗
#[tauri::command]
async fn library() -> Result<serde_json::Value, String> {
    blocking(|| {
        let mut v = fincial_app::library::catalog_value(&data_dir()?);
        // 桌面版上傳要先把整個檔放進記憶體：頁面照桌面版的上限先擋
        v["max_mb"] = serde_json::json!(DESKTOP_MAX_BYTES / 1024 / 1024);
        Ok(v)
    })
    .await
}

/// 桌面版上傳要先把整個檔放進記憶體，一次最多 1 GB；更大的檔用網頁版上傳（直接寫到磁碟），或 `fincial library add`
const DESKTOP_MAX_BYTES: u64 = 1024 * 1024 * 1024;

/// 書庫裡一本書：章節、重點詞、名詞解釋、規則句
#[tauri::command]
async fn library_book(id: String) -> Result<serde_json::Value, String> {
    blocking(move || fincial_app::library::book_value(&data_dir()?, id.trim()).map_err(|e| format!("{e:#}"))).await
}

/// 每晚自動讀的 RSS（讀取由 `fincial feeds read` 做，這裡只看）
#[tauri::command]
async fn feeds() -> Result<serde_json::Value, String> {
    blocking(|| {
        let names = fincial_app::feeds::Names::load(&find_db()?).map_err(|e| format!("{e:#}"))?;
        fincial_app::feeds::page(&data_dir()?, &names, fincial_app::feeds::today()).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 讀過的維基百科條目
#[tauri::command]
async fn wiki() -> Result<serde_json::Value, String> {
    blocking(|| fincial_app::wiki::page(&data_dir()?).map_err(|e| format!("{e:#}"))).await
}

/// 核心 AI 每晚自己再進化：昨晚學了什麼、第幾代、比原來準不準
#[tauri::command]
async fn think() -> Result<serde_json::Value, String> {
    blocking(|| fincial_app::turning(&data_dir()?.join(fincial_app::stockthink::night::OUT)).map_err(|e| format!("{e:#}"))).await
}

/// 不要讀核心 AI 自己找到的某個網站
#[tauri::command]
async fn feeds_drop(id: String) -> Result<serde_json::Value, String> {
    blocking(move || fincial_app::feeds::drop_found(&data_dir()?, id.trim(), fincial_app::feeds::today()).map(|ok| serde_json::json!({ "ok": ok })).map_err(|e| format!("{e:#}"))).await
}

/// 找公告、新聞、文章：股票代號、名稱或關鍵字
#[tauri::command]
async fn feeds_find(q: String, kind: String) -> Result<serde_json::Value, String> {
    blocking(move || {
        let names = fincial_app::feeds::Names::load(&find_db()?).map_err(|e| format!("{e:#}"))?;
        fincial_app::feeds::find(&data_dir()?, &names, &q, kind.trim()).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 在書庫的書裡找
#[tauri::command]
async fn library_search(q: String, only: Option<String>) -> Result<serde_json::Value, String> {
    blocking(move || {
        let dir = data_dir()?;
        Ok(if only.as_deref() == Some("titles") {
            fincial_app::library::title_value(&dir, q.trim())
        } else {
            fincial_app::library::search_value(&dir, q.trim())
        })
    })
    .await
}

/// 複製到這台電腦的「下載」資料夾（同名的檔已經在就加上 (2)、(3)…），回傳存到哪裡
fn copy_to_downloads(downloads: &Path, from: &Path, name: &str) -> Result<String, String> {
    let (stem, ext) = name.rsplit_once('.').map_or((name.to_string(), String::new()), |(a, b)| (a.to_string(), format!(".{b}")));
    let mut to = downloads.join(name);
    for k in 2.. {
        if !to.exists() {
            break;
        }
        to = downloads.join(format!("{stem} ({k}){ext}"));
    }
    std::fs::copy(from, &to).map_err(|e| format!("無法存到 {}：{e}", to.display()))?;
    Ok(to.display().to_string())
}

fn downloads(app: &tauri::AppHandle) -> Result<PathBuf, String> {
    use tauri::Manager;
    app.path().download_dir().map_err(|e| format!("找不到下載資料夾：{e}"))
}

/// 下載書庫裡一本書的原檔
#[tauri::command]
async fn library_download(app: tauri::AppHandle, id: String) -> Result<String, String> {
    let to = downloads(&app)?;
    blocking(move || {
        let o = fincial_app::library::original_file(&data_dir()?, id.trim()).ok_or("書庫裡沒有這本書的原檔")?;
        copy_to_downloads(&to, &o.path, &o.name)
    })
    .await
}

/// 股市預測模型檔的說明；還沒有是 null
#[tauri::command]
async fn model() -> Result<Option<serde_json::Value>, String> {
    blocking(|| fincial_app::modelfile::card(&data_dir()?.join(fincial_app::modelfile::FILE)).map_err(|e| format!("{e:#}"))).await
}

/// 下載股市預測模型檔
#[tauri::command]
async fn model_download(app: tauri::AppHandle) -> Result<String, String> {
    use fincial_app::modelfile;
    let to = downloads(&app)?;
    blocking(move || {
        let from = data_dir()?.join(modelfile::FILE);
        let card = modelfile::card(&from).map_err(|e| format!("{e:#}"))?.ok_or("還沒有模型檔，今晚更新後才有")?;
        copy_to_downloads(&to, &from, &modelfile::download_name(&card))
    })
    .await
}

/// 從書庫拿掉（檔案移到 data/library/.trash/）
#[tauri::command]
async fn library_delete(id: String) -> Result<serde_json::Value, String> {
    blocking(move || {
        let m = fincial_app::library::delete(&data_dir()?, id.trim()).map_err(|e| format!("{e:#}"))?;
        serde_json::to_value(m).map_err(|e| e.to_string())
    })
    .await
}

/// 重讀一本
#[tauri::command]
async fn library_requeue(id: String) -> Result<serde_json::Value, String> {
    blocking(move || {
        fincial_app::library::requeue(&data_dir()?, id.trim()).map_err(|e| format!("{e:#}"))?;
        Ok(serde_json::json!({"ok": true}))
    })
    .await
}

/// 上傳一個檔到書庫：畫面直接送檔案的位元組（不轉成 JSON），檔名放在 `x-name` 標頭（百分比編碼）
#[tauri::command]
fn library_upload(request: tauri::ipc::Request<'_>) -> Result<serde_json::Value, String> {
    use fincial_app::library as lib;
    let tauri::ipc::InvokeBody::Raw(bytes) = request.body() else {
        return Err("要送檔案的內容".into());
    };
    let name = request.headers().get("x-name").and_then(|v| v.to_str().ok()).map(percent_decode).unwrap_or_default();
    if name.trim().is_empty() {
        return Err("缺少檔名".into());
    }
    if lib::looks_secret(&name) {
        return Err(format!("「{}」的檔名看起來像帳號密碼或金鑰，為了安全不讀", lib::clean_name(&name)));
    }
    if bytes.len() as u64 > lib::MAX_BYTES.min(DESKTOP_MAX_BYTES) {
        return Err(format!(
            "桌面版一次最多 {}（整個檔要先放進記憶體）；更大的檔請用網頁版上傳，或執行 fincial library add",
            lib::size_text(DESKTOP_MAX_BYTES)
        ));
    }
    let dir = data_dir()?;
    let incoming = lib::incoming_dir(&dir);
    std::fs::create_dir_all(&incoming).map_err(|e| e.to_string())?;
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let tmp = incoming.join(format!("app-{}-{nanos}", std::process::id()));
    std::fs::write(&tmp, bytes).map_err(|e| format!("無法寫入：{e}"))?;
    let meta = lib::add_upload(&dir, &tmp, &name).map_err(|e| format!("{e:#}"))?;
    serde_json::to_value(meta).map_err(|e| e.to_string())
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

/// 大腦回答下面的「有幫助／不是我要的」：記下來，今晚的閉環拿來調整（讓答對率變差就不採用）
#[tauri::command]
async fn brain_feedback(q: String, vote: i64, kind: Option<String>, headline: Option<String>, refs: Option<serde_json::Value>) -> Result<serde_json::Value, String> {
    blocking(move || {
        let v = serde_json::json!({"q": q, "vote": vote, "kind": kind, "headline": headline, "refs": refs});
        fincial_app::library::record_feedback(&data_dir()?, &v).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 拐點燈號：讀取資料庫旁的 `turning_points.json`（由 `fincial daily` 的拐點燈號步驟產生）。
#[tauri::command]
async fn turning() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::TURNING_FILE);
        fincial_app::turning(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 個股拐點燈號：讀取資料庫旁的 `stock_turning.json`（由 `fincial daily` 的個股燈號步驟產生）。
#[tauri::command]
async fn stock_turning() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::STOCK_TURNING_FILE);
        fincial_app::turning(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 比較圖：讀取資料庫旁的 `chart_compare.json`（由 `fincial daily` 的個股燈號步驟產生）。
#[tauri::command]
async fn chart_compare() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::CHART_COMPARE_FILE);
        fincial_app::turning(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 實際結果檢討：讀取資料庫旁的 `live_review.json`（由 `fincial daily` 的實際結果檢討步驟產生）。
#[tauri::command]
async fn live_review() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::LIVE_REVIEW_FILE);
        fincial_app::turning(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 大盤之後 5 個交易日的三個機會：讀取資料庫旁的 `market_next5.json`（由 `fincial daily` 的「5 天漲跌機會」步驟產生）。
#[tauri::command]
async fn next5() -> Result<serde_json::Value, String> {
    blocking(|| {
        let db = find_db()?;
        let file = db.parent().unwrap_or(Path::new(".")).join(fincial_app::next5::NEXT5_FILE);
        fincial_app::turning(&file).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 每日更新的健康狀態（各步驟是否成功、資料是否過期）。
#[tauri::command]
async fn health() -> Result<fincial_app::Health, String> {
    blocking(|| {
        let db = find_db()?;
        fincial_app::health(&open()?, db.parent().unwrap_or(Path::new("."))).map_err(|e| format!("{e:#}"))
    })
    .await
}

/// 前端的診斷訊息（錯誤、頁面載入）。
#[tauri::command]
fn ui_log(message: String) {
    eprintln!("[ui] {message}");
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    use tauri::Manager;
    // 書庫載入後空出來的記憶體要還給系統（Linux 才有作用，2026-12-16）
    fincial_app::library::tune_memory();
    tauri::Builder::default()
        .setup(|app| {
            if let Ok(dir) = app.path().app_data_dir() {
                let _ = APP_DATA_DB.set(dir.join("fincial.db"));
            }
            // 書庫的背景工作：讀上傳的書、讀完一本做一輪自我測驗（找不到資料庫就等第一次用到書庫再啟動）
            let _ = data_dir();
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![info, risk, decision, todo, plan, stock_plan, evaluation, advice, warrants, warrant_list, health, turning, stock_turning, chart_compare, live_review, next5, brain, ui_log, library, library_book, library_search, library_download, library_delete, library_requeue, library_upload, brain_feedback, feeds, feeds_find, feeds_drop, wiki, model, model_download, think])
        .run(tauri::generate_context!())
        .expect("無法啟動 fincial");
}

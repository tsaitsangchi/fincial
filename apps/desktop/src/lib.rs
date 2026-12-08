//! fincial 桌面版：以 Tauri 顯示風險報告與持股建議。
//!
//! 計算全部在 `fincial_app`（與 CLI 相同）；這裡只負責找到資料庫、把結果交給畫面。
//! 檢視報告**不寫入**紙上交易紀錄（那由 `fincial daily` 負責）。
//!
//! 資料庫位置（依序）：環境變數 `FINCIAL_DB`；從目前目錄與執行檔目錄往上找 `data/fincial.db`；
//! App 的資料目錄（手機上只有這個位置可用）下的 `fincial.db`。

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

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
        Ok(reply)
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
    tauri::Builder::default()
        .setup(|app| {
            if let Ok(dir) = app.path().app_data_dir() {
                let _ = APP_DATA_DB.set(dir.join("fincial.db"));
            }
            Ok(())
        })
        .invoke_handler(tauri::generate_handler![info, risk, decision, evaluation, advice, warrants, warrant_list, health, turning, stock_turning, chart_compare, live_review, next5, brain, ui_log])
        .run(tauri::generate_context!())
        .expect("無法啟動 fincial");
}

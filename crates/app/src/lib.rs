//! 應用層：CLI 與之後的 GUI／手機 app 共用的查詢與計算。
//!
//! 每個函式回傳結構化的結果（可序列化成 JSON），不輸出文字；排版由呼叫端（例如 `fincial` CLI）負責。

pub mod advice;
pub mod brain;
pub mod health;
pub mod turning;
pub mod next5;
pub mod next5_ai;
pub mod modelfile;
pub mod shape;
pub mod stockdir_ai;
pub mod stockvol_ai;
pub mod stockturn;
pub mod stockpath;
pub mod stockrank;
pub mod stockthink;
pub mod warrants;
pub mod warrantjob;
pub mod data;
pub mod decision;
pub mod evaluate;
pub mod gbdt;
pub mod bigmove;
pub mod dirtoday;
pub mod paper;
pub mod plan;
pub mod risk;
pub mod library;
pub mod extra;
pub mod feeds;
pub mod wiki;
pub mod trials;
pub mod coder;
pub mod consistency;
pub mod cutoff;
pub mod calendar;
pub mod liverecord;
pub mod livecal;
pub mod livereview;
pub mod marketturn;
pub mod marketvol;

use chrono::NaiveDate;
use serde::Serialize;

/// 最後收盤價（未還原）與其日期；日期早於報告日期時代表那天以後沒有成交或資料尚未同步。
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct LastClose {
    pub date: NaiveDate,
    pub price: f64,
}

/// 加權指數最後一個交易日。只查一列（讀進全部歷史再取最後一天要多花約 8 毫秒）。
pub(crate) fn last_market_date(store: &fincial_storage::SqliteStorage) -> anyhow::Result<Option<NaiveDate>> {
    let far = NaiveDate::from_ymd_opt(9999, 12, 31).expect("固定的日期");
    Ok(store.last_close("TAIEX", far)?.map(|(date, _)| date))
}

/// `on_or_before`（含）以前的最後收盤價。
pub fn last_close(store: &fincial_storage::SqliteStorage, stock_id: &str, on_or_before: NaiveDate) -> anyhow::Result<Option<LastClose>> {
    Ok(store.last_close(stock_id, on_or_before)?.map(|(date, price)| LastClose { date, price }))
}

pub use advice::{ADVICE_FILE, AdviceReport, advice};
pub use brain::{BRAIN_FILE, Brain, BrainCtx, BrainReply, Knowledge, UNKNOWN_FILE, learn, record_unknown};
pub use health::{Health, STATUS_FILE, health, missed_daily};
pub use turning::{CHART_COMPARE_FILE, LIVE_REVIEW_FILE, STOCK_TURNING_FILE, TURNING_FILE, turning};
pub use warrants::{WARRANT_LIST_FILE, WARRANTS_FILE, warrant_list, warrant_list_in, warrants};
pub use decision::{DecisionReport, decision_report};
pub use evaluate::{VersionEvaluation, evaluate, evaluate_db};
pub use risk::{RiskReport, latest_risk, risk_report};

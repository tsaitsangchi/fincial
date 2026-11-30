//! 應用層：CLI 與之後的 GUI／手機 app 共用的查詢與計算。
//!
//! 每個函式回傳結構化的結果（可序列化成 JSON），不輸出文字；排版由呼叫端（例如 `fincial` CLI）負責。

pub mod data;
pub mod decision;
pub mod evaluate;
pub mod risk;

pub use decision::{DecisionReport, decision_report};
pub use evaluate::{VersionEvaluation, evaluate};
pub use risk::{RiskReport, latest_risk, risk_report};

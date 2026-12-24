//! 核心 AI 學「同一天裡誰比較會漲、誰比較會跌」（docs/preregistration/stock_rank_ai_core.md，2026-12-22 事先設定）。
//!
//! 使用者 2026-12-22：「用這 84 萬個例子，加上營收、外資等資料，讓核心 AI 學「同一天裡誰比較會漲、誰比較會跌」」。
//! - [`data`]：例子、線索、答案；[`knn`]：找最像的過去例子。
//! - [`model`]：配方、每年重新訓練、自我進化（只看 2010–2015）。
//! - [`current`]：以前名單的做法；[`lists`]：每天的名單和以前的比、事先設定的門檻。
//! - [`live`]：每晚的名單（檢驗通過後使用者 2026-12-22 決定「換成核心 AI」；`fincial stock-rank`）。
//! - [`forest`]：一起投票的提升樹，一年訓練兩次（docs/preregistration/stock_rank_trees.md，2026-12-22 檢驗通過後換上）。
//!
//! 檢驗：`crates/cli/examples/stock_rank_ai_core.rs`。

pub mod current;
pub mod data;
pub mod forest;
pub mod keep;
pub mod knn;
pub mod lists;
pub mod live;
pub mod model;
pub mod why;

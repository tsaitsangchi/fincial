//! 股市預測每晚自己依最新資料再進化（docs/preregistration/stock_think_live.md；使用者 2026-12-25「需要能自主遞迴依最新資料再進化模型」）。
//!
//! 現在的核心 AI 上面加一層它自己寫的公式。整套「自己想、自己挑、自己換」用時光機考過（docs/preregistration/stock_replay.md 的 B）：
//! 2020–2026 年每天的排名相關多 +0.0129（t 3.68），看好名單一個月後上漲的比例 60.1% → 62.6%。

pub mod books;
pub mod build;
pub mod evolve;
pub mod formula;
pub mod fresh;
pub mod judge;
pub mod learn;
pub mod night;
pub mod official;
pub mod second;
pub mod store;
pub mod table;
pub mod words;

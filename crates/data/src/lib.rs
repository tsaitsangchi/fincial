//! 資料來源：FinMind API 客戶端，以及寫入 `Storage` 的增量同步。

pub mod ebooks;
pub mod extra;
pub mod feeds;
pub mod finmind;
pub mod market;
pub mod official;
pub mod options;
pub mod stock;
pub mod stock_series;
pub mod sync;
pub mod twse;
pub mod wiki;

pub use finmind::{FinMindClient, FinMindError};
pub use sync::{StockDataset, SyncError, SyncReport};

//! 儲存層：`Storage` trait 與 SQLite 實作。
//!
//! 回測引擎只依賴 `Storage` trait；之後要換成其他資料庫（例如 SaaS 用的
//! PostgreSQL），只需新增一個實作。

use chrono::NaiveDate;
use fincial_core::{
    CorporateAction, DailyBar, Delisting, DividendEvent, FeatureSetInfo, FeatureValue,
    MonthlyRevenue, RiskModelRow, RiskPrediction, Security, SeriesInfo, SeriesPoint, StockInstitutional, StockMargin, StockPanelRow,
    StockSeriesPoint, StockShareholding, StockValuation, UniverseMember,
};

mod sqlite;

pub use sqlite::{LightCell, PanelFrame, PanelRow, PredictionKind, PredictionRow, SqliteStorage, TableOverview};

#[derive(Debug, thiserror::Error)]
pub enum StorageError {
    #[error("資料庫錯誤：{0}")]
    Backend(Box<dyn std::error::Error + Send + Sync>),
    #[error("資料格式錯誤：{0}")]
    Decode(String),
}

pub type Result<T> = std::result::Result<T, StorageError>;

/// 個股層級的資料（法人、融資融券、估值、月營收、公司行動、選股範圍）。
/// 所有 upsert 以主鍵覆蓋，重複寫入結果相同；讀取依日期遞增。
pub trait StockStorage: Storage {
    fn upsert_corporate_actions(&mut self, items: &[CorporateAction]) -> Result<usize>;
    fn corporate_actions(&self, stock_id: &str) -> Result<Vec<CorporateAction>>;

    fn upsert_stock_institutional(&mut self, items: &[StockInstitutional]) -> Result<usize>;
    fn stock_institutional(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockInstitutional>>;

    fn upsert_stock_margin(&mut self, items: &[StockMargin]) -> Result<usize>;
    fn stock_margin(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockMargin>>;

    fn upsert_stock_valuation(&mut self, items: &[StockValuation]) -> Result<usize>;
    fn stock_valuation(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockValuation>>;

    fn upsert_monthly_revenue(&mut self, items: &[MonthlyRevenue]) -> Result<usize>;
    /// 依年月遞增。
    fn monthly_revenue(&self, stock_id: &str) -> Result<Vec<MonthlyRevenue>>;

    /// 整組取代選股範圍。
    fn replace_universe(&mut self, members: &[UniverseMember]) -> Result<usize>;
    /// 依調整日、名次排序。
    fn universe(&self) -> Result<Vec<UniverseMember>>;

    fn upsert_stock_shareholding(&mut self, items: &[StockShareholding]) -> Result<usize>;
    fn stock_shareholding(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockShareholding>>;

    fn upsert_stock_series(&mut self, items: &[StockSeriesPoint]) -> Result<usize>;
    /// 某檔股票、`series` 以 `prefix` 開頭的全部點，依序列名稱、日期排序。
    fn stock_series(&self, stock_id: &str, prefix: &str) -> Result<Vec<StockSeriesPoint>>;

    /// 整組取代個股面板（`stock_panel` 資料表依 `info.columns` 重建）。
    /// 欄位名稱只能包含小寫英文、數字與底線。
    fn replace_stock_panel(&mut self, info: &FeatureSetInfo, rows: &[StockPanelRow]) -> Result<usize>;
}

/// 風險工具：模型係數、每日預測，以及讀取個股面板。
pub trait RiskStorage: Storage {
    /// 某版本（`None` = 最新建立的版本）的全部模型。
    fn risk_models(&self, version: Option<&str>) -> Result<Vec<RiskModelRow>>;
    fn upsert_risk_predictions(&mut self, rows: &[RiskPrediction]) -> Result<usize>;
    /// 某個範圍（market／stock）、版本名稱以 `version_prefix` 開頭的最近預測日期。
    fn last_prediction_date(&self, scope: &str, version_prefix: &str) -> Result<Option<NaiveDate>>;
    /// 個股面板最新的日期。
    fn latest_panel_date(&self) -> Result<Option<NaiveDate>>;
    /// 某一天的個股面板：欄位名稱（不含 date、stock_id、industry）與各列。
    fn stock_panel_on(&self, date: NaiveDate) -> Result<(Vec<String>, Vec<StockPanelRow>)>;
    /// 以一組新模型取代某版本（同一個交易內先刪後寫；寫入後成為最新版本）。
    fn replace_risk_models(&mut self, version: &str, rows: &[RiskModelRow]) -> Result<usize>;
    /// 個股面板 `from`（含）以後的全部列，只讀取指定欄位（依日期、代號排序；`values` 與 `columns` 同序）。
    fn stock_panel_columns(&self, columns: &[&str], from: NaiveDate) -> Result<Vec<StockPanelRow>>;
    /// 預測紀錄中的每個模型版本與日期範圍（依版本名稱排序）。
    fn risk_prediction_versions(&self) -> Result<Vec<(String, NaiveDate, NaiveDate)>>;
    /// 逐筆讀取某版本、某範圍的預測（不一次載入全部）：`f(date, id, metric, value)`。
    fn for_each_risk_prediction(&self, version: &str, scope: &str, f: &mut dyn FnMut(NaiveDate, &str, &str, f64)) -> Result<()>;
}

/// 各資料表的筆數，用於檢視資料庫狀態。
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StorageStats {
    pub securities: u64,
    pub delistings: u64,
    pub daily_bars: u64,
    pub dividend_events: u64,
    pub series_points: u64,
    pub feature_values: u64,
    pub labels: u64,
}

/// 所有寫入都是 upsert（以主鍵覆蓋），重複寫入同一批資料結果相同。
pub trait Storage {
    fn upsert_securities(&mut self, items: &[Security]) -> Result<usize>;
    fn upsert_delistings(&mut self, items: &[Delisting]) -> Result<usize>;
    fn upsert_daily_bars(&mut self, items: &[DailyBar]) -> Result<usize>;
    fn upsert_dividend_events(&mut self, items: &[DividendEvent]) -> Result<usize>;

    fn security(&self, stock_id: &str) -> Result<Option<Security>>;
    fn securities(&self) -> Result<Vec<Security>>;
    fn delistings(&self) -> Result<Vec<Delisting>>;
    /// 依日期遞增排序；`from`、`to` 皆為包含。
    fn daily_bars(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<DailyBar>>;
    /// 依日期遞增排序。
    fn dividend_events(&self, stock_id: &str) -> Result<Vec<DividendEvent>>;

    /// 某資料集（`dataset`）在某個鍵（通常是股票代號）已同步到的最後資料日期。
    fn upsert_series(&mut self, items: &[SeriesPoint]) -> Result<usize>;
    /// 依日期遞增排序；`from`、`to` 皆為包含。
    fn series(
        &self,
        series_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<(NaiveDate, f64)>>;
    /// 所有序列的筆數與日期範圍，依 `series_id` 排序。
    fn series_catalog(&self) -> Result<Vec<SeriesInfo>>;

    /// 整組取代某個特徵組（同一個交易內先刪後寫，不會留下新舊混合的資料）。
    fn replace_feature_set(&mut self, info: &FeatureSetInfo, values: &[FeatureValue]) -> Result<usize>;
    fn feature_set_info(&self, name: &str) -> Result<Option<FeatureSetInfo>>;
    /// 依日期、特徵名稱排序；`from`、`to` 皆為包含。
    fn feature_values(
        &self,
        name: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<FeatureValue>>;
    /// 整組取代某個標籤組在某個預測天數的未來報酬。
    fn replace_labels(&mut self, label_set: &str, horizon: u32, values: &[(NaiveDate, f64)]) -> Result<usize>;
    /// 依日期排序。
    fn labels(&self, label_set: &str, horizon: u32) -> Result<Vec<(NaiveDate, f64)>>;

    fn last_synced(&self, dataset: &str, key: &str) -> Result<Option<NaiveDate>>;
    fn set_last_synced(&mut self, dataset: &str, key: &str, date: NaiveDate) -> Result<()>;

    fn stats(&self) -> Result<StorageStats>;
}

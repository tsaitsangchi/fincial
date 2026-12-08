//! 增量同步：從 FinMind 抓取資料寫入 `Storage`。
//!
//! 每個（資料集, 股票）在 `sync_log` 記錄「已同步到的最後資料日期」。下次只抓
//! 該日期之後的資料；寫入是 upsert，所以中途失敗重跑也不會產生重複資料。
//! 記錄的是實際拿到的最後一筆資料日期，而不是請求的結束日，避免在當天收盤資料
//! 尚未公布時就把今天標記為已同步。

use chrono::{Days, NaiveDate};
use fincial_storage::{StockStorage, Storage, StorageError};

use crate::finmind::{self, FinMindClient, FinMindError};
use crate::market::SeriesSpec;
use crate::stock;
use crate::stock_series::{self, StockSeriesSpec};

#[derive(Debug, thiserror::Error)]
pub enum SyncError {
    #[error(transparent)]
    Source(#[from] FinMindError),
    #[error(transparent)]
    Storage(#[from] StorageError),
}

pub type Result<T> = std::result::Result<T, SyncError>;

/// 單次同步的結果。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SyncReport {
    pub dataset: &'static str,
    pub key: String,
    /// 本次請求的區間；`None` 表示已是最新，沒有發出請求。
    pub requested: Option<(NaiveDate, NaiveDate)>,
    /// 寫入的筆數
    pub written: usize,
    /// 同步後已涵蓋到的最後資料日期
    pub last_date: Option<NaiveDate>,
}

/// 證券基本資料與下市名單（全量覆蓋）。回傳（證券數, 下市筆數）。
pub async fn sync_securities(
    client: &FinMindClient,
    store: &mut impl Storage,
) -> Result<(usize, usize)> {
    let securities = client.securities().await?;
    let delistings = client.delistings().await?;
    let n = store.upsert_securities(&securities)?;
    let m = store.upsert_delistings(&delistings)?;
    Ok((n, m))
}

/// 決定增量請求的起始日：已同步過就從下一天開始，否則從 `default_start`。
/// 回傳 `None` 表示已同步到 `today`，不需要請求。
pub fn next_range(
    last_synced: Option<NaiveDate>,
    default_start: NaiveDate,
    today: NaiveDate,
) -> Option<(NaiveDate, NaiveDate)> {
    let start = match last_synced {
        Some(d) => d.checked_add_days(Days::new(1))?,
        None => default_start,
    };
    (start <= today).then_some((start, today))
}

/// 指數日 K 的成交量偶爾在第一次同步時還是 0，FinMind 之後才補上（例如 2026-11-26 的加權指數）。
/// 增量同步不會再抓已同步過的日子，所以 `zero_days`（最近一段期間成交量 0 的日子）不是空的時候，
/// 把同步進度退回最早那天的前一天，讓下一次同步重新抓。不需要退回時回傳 None。
pub fn refetch_from(last_synced: Option<NaiveDate>, zero_days: &[NaiveDate]) -> Option<NaiveDate> {
    let back = zero_days.iter().min()?.pred_opt()?;
    (last_synced? > back).then_some(back)
}

/// 最近 `days` 天內有成交量 0 的日 K 時，退回同步進度（見 [`refetch_from`]）。回傳退回到的日期。
/// FinMind 一直沒補的日子（例如 2026-02 的幾天）每次都會重抓，直到超過 `days` 天。
pub fn recheck_zero_volume(store: &mut impl Storage, stock_id: &str, today: NaiveDate, days: u64) -> Result<Option<NaiveDate>> {
    let dataset = finmind::DATASET_PRICE;
    let from = today.checked_sub_days(Days::new(days)).unwrap_or(today);
    let zero: Vec<NaiveDate> = store.daily_bars(stock_id, Some(from), None)?.iter().filter(|b| b.volume == 0).map(|b| b.date).collect();
    let Some(back) = refetch_from(store.last_synced(dataset, stock_id)?, &zero) else { return Ok(None) };
    store.set_last_synced(dataset, stock_id, back)?;
    Ok(Some(back))
}

/// 同步單一股票的日 K。
pub async fn sync_daily_bars(
    client: &FinMindClient,
    store: &mut impl Storage,
    stock_id: &str,
    default_start: NaiveDate,
    today: NaiveDate,
) -> Result<SyncReport> {
    let dataset = finmind::DATASET_PRICE;
    let last = store.last_synced(dataset, stock_id)?;
    let Some((start, end)) = next_range(last, default_start, today) else {
        return Ok(SyncReport::up_to_date(dataset, stock_id, last));
    };
    let bars = client.daily_bars(stock_id, start, end).await?;
    let written = store.upsert_daily_bars(&bars)?;
    let last_date = bars.iter().map(|b| b.date).max();
    if let Some(d) = last_date {
        store.set_last_synced(dataset, stock_id, d)?;
    }
    Ok(SyncReport {
        dataset,
        key: stock_id.to_string(),
        requested: Some((start, end)),
        written,
        last_date: last_date.or(last),
    })
}

/// 同步單一股票的除權息結果。
pub async fn sync_dividend_events(
    client: &FinMindClient,
    store: &mut impl Storage,
    stock_id: &str,
    default_start: NaiveDate,
    today: NaiveDate,
) -> Result<SyncReport> {
    let dataset = finmind::DATASET_DIVIDEND_RESULT;
    let last = store.last_synced(dataset, stock_id)?;
    let Some((start, end)) = next_range(last, default_start, today) else {
        return Ok(SyncReport::up_to_date(dataset, stock_id, last));
    };
    let events = client.dividend_events(stock_id, start, end).await?;
    let written = store.upsert_dividend_events(&events)?;
    let last_date = events.iter().map(|e| e.date).max();
    if let Some(d) = last_date {
        store.set_last_synced(dataset, stock_id, d)?;
    }
    Ok(SyncReport {
        dataset,
        key: stock_id.to_string(),
        requested: Some((start, end)),
        written,
        last_date: last_date.or(last),
    })
}

/// 同步一個大盤層級的序列資料集。
pub async fn sync_series(
    client: &FinMindClient,
    store: &mut impl Storage,
    spec: &SeriesSpec,
    default_start: NaiveDate,
    today: NaiveDate,
) -> Result<SyncReport> {
    let key = spec.sync_key();
    let last = store.last_synced(spec.dataset, key)?;
    let Some((start, end)) = next_range(last, default_start, today) else {
        return Ok(SyncReport::up_to_date(spec.dataset, key, last));
    };
    let rows: Vec<serde_json::Map<String, serde_json::Value>> =
        client.fetch(spec.dataset, spec.data_id, Some(start), Some(end)).await?;
    let points = spec.to_points(&rows)?;
    let written = store.upsert_series(&points)?;
    let last_date = points.iter().map(|p| p.date).max();
    if let Some(d) = last_date {
        store.set_last_synced(spec.dataset, key, d)?;
    }
    Ok(SyncReport {
        dataset: spec.dataset,
        key: key.to_string(),
        requested: Some((start, end)),
        written,
        last_date: last_date.or(last),
    })
}

/// 個股資料集。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StockDataset {
    Price,
    Dividend,
    Institutional,
    Margin,
    Valuation,
    Revenue,
    CapitalReduction,
    Shareholding,
    /// 存在 `stock_series` 的一般數值序列（財報、借券、當沖…）
    Series(&'static StockSeriesSpec),
}

impl StockDataset {
    /// 選股範圍內的股票需要的全部資料集（日 K 另外處理）。
    pub const DETAIL: [StockDataset; 15] = [
        StockDataset::Dividend,
        StockDataset::Institutional,
        StockDataset::Margin,
        StockDataset::Valuation,
        StockDataset::Revenue,
        StockDataset::CapitalReduction,
        StockDataset::Shareholding,
        StockDataset::Series(&stock_series::FINANCIALS),
        StockDataset::Series(&stock_series::BALANCE_SHEET),
        StockDataset::Series(&stock_series::CASH_FLOW),
        StockDataset::Series(&stock_series::DIVIDEND_POLICY),
        StockDataset::Series(&stock_series::DAY_TRADING),
        StockDataset::Series(&stock_series::LENDING),
        StockDataset::Series(&stock_series::SBL_BALANCE),
        StockDataset::Series(&stock_series::SHORT_SUSPENSION),
    ];

    /// 命令列用的名稱。
    pub fn key(self) -> &'static str {
        match self {
            StockDataset::Price => "price",
            StockDataset::Dividend => "dividend",
            StockDataset::Institutional => "institutional",
            StockDataset::Margin => "margin",
            StockDataset::Valuation => "valuation",
            StockDataset::Revenue => "revenue",
            StockDataset::CapitalReduction => "capital-reduction",
            StockDataset::Shareholding => "shareholding",
            StockDataset::Series(spec) => spec.key,
        }
    }

    /// 上次資料日期距今少於這麼多天就不請求（低頻資料節省額度）。
    ///
    /// - 月營收：同步紀錄是「營收月份的次月 1 日」，下一筆在 30 天後才可能出現
    /// - 減資：很少發生，每週檢查一次
    /// - 一般序列：依各自設定（季報 121 天、股利政策與暫停融券 25 天）
    pub fn min_gap_days(self) -> i64 {
        match self {
            StockDataset::Revenue => 30,
            StockDataset::CapitalReduction => 7,
            StockDataset::Series(spec) => spec.min_gap_days,
            _ => 0,
        }
    }

    pub fn from_key(key: &str) -> Option<Self> {
        [StockDataset::Price].into_iter().chain(Self::DETAIL).find(|d| d.key() == key)
    }

    pub fn dataset(self) -> &'static str {
        match self {
            StockDataset::Price => finmind::DATASET_PRICE,
            StockDataset::Dividend => finmind::DATASET_DIVIDEND_RESULT,
            StockDataset::Institutional => stock::DATASET_INSTITUTIONAL,
            StockDataset::Margin => stock::DATASET_MARGIN,
            StockDataset::Valuation => stock::DATASET_VALUATION,
            StockDataset::Revenue => stock::DATASET_REVENUE,
            StockDataset::CapitalReduction => stock::DATASET_CAPITAL_REDUCTION,
            StockDataset::Shareholding => stock::DATASET_SHAREHOLDING,
            StockDataset::Series(spec) => spec.dataset,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            StockDataset::Price => "日 K",
            StockDataset::Dividend => "除權息",
            StockDataset::Institutional => "法人",
            StockDataset::Margin => "融資融券",
            StockDataset::Valuation => "本益比",
            StockDataset::Revenue => "月營收",
            StockDataset::CapitalReduction => "減資",
            StockDataset::Shareholding => "外資持股",
            StockDataset::Series(spec) => spec.label,
        }
    }
}

/// 同步單一股票的一個資料集（增量）。
///
/// `delisted_on`：已下市股票的下市日。下市股票不會再有新資料，同步過一次後
/// 就把同步紀錄設為下市日，之後直接略過，不再浪費請求額度。
pub async fn sync_stock_dataset(
    client: &FinMindClient,
    store: &mut impl StockStorage,
    ds: StockDataset,
    stock_id: &str,
    default_start: NaiveDate,
    today: NaiveDate,
    delisted_on: Option<NaiveDate>,
) -> Result<SyncReport> {
    let dataset = ds.dataset();
    let last = store.last_synced(dataset, stock_id)?;
    if let (Some(delisted), Some(last)) = (delisted_on, last)
        && last >= delisted
    {
        return Ok(SyncReport::up_to_date(dataset, stock_id, Some(last)));
    }
    // 低頻資料（月營收、減資、季報、股利政策）：距上次資料日期太近時不請求
    if let Some(last) = last
        && ds.min_gap_days() > 0
        && (today - last).num_days() < ds.min_gap_days()
    {
        return Ok(SyncReport::up_to_date(dataset, stock_id, Some(last)));
    }
    let end = delisted_on.map_or(today, |d| d.min(today));
    let Some((start, end)) = next_range(last, default_start, end) else {
        return Ok(SyncReport::up_to_date(dataset, stock_id, last));
    };

    let (written, last_date) = match ds {
        StockDataset::Price => {
            let v = client.daily_bars(stock_id, start, end).await?;
            (store.upsert_daily_bars(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::Dividend => {
            let v = client.dividend_events(stock_id, start, end).await?;
            (store.upsert_dividend_events(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::Institutional => {
            let v = client.stock_institutional(stock_id, start, end).await?;
            (store.upsert_stock_institutional(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::Margin => {
            let v = client.stock_margin(stock_id, start, end).await?;
            (store.upsert_stock_margin(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::Valuation => {
            let v = client.stock_valuation(stock_id, start, end).await?;
            (store.upsert_stock_valuation(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::Revenue => {
            let v = client.monthly_revenue(stock_id, start, end).await?;
            // FinMind 以「營收月份的次月 1 日」為日期；同步進度用這個日期記錄
            let marks = v.iter().filter_map(|r| {
                NaiveDate::from_ymd_opt(r.year, r.month, 1)?.checked_add_months(chrono::Months::new(1))
            });
            (store.upsert_monthly_revenue(&v)?, marks.max())
        }
        StockDataset::Series(spec) => {
            let rows: Vec<stock_series::Row> = client.fetch(spec.dataset, Some(stock_id), Some(start), Some(end)).await?;
            let points = spec.to_points(stock_id, &rows)?;
            (store.upsert_stock_series(&points)?, points.iter().map(|p| p.date).max())
        }
        StockDataset::Shareholding => {
            let v = client.stock_shareholding(stock_id, start, end).await?;
            (store.upsert_stock_shareholding(&v)?, v.iter().map(|x| x.date).max())
        }
        StockDataset::CapitalReduction => {
            let v = client.capital_reductions(stock_id, start, end).await?;
            // 減資很少發生：沒有資料時仍記錄已檢查到哪一天，避免每次從頭重抓
            (store.upsert_corporate_actions(&v)?, v.iter().map(|x| x.date).max().or(Some(end)))
        }
    };

    // 下市股票：記錄到下市日為止，之後不再請求
    let mark = match (last_date, delisted_on) {
        (_, Some(d)) => Some(last_date.map_or(d, |x| x.max(d))),
        (Some(x), None) => Some(x),
        (None, None) => None,
    };
    if let Some(m) = mark {
        store.set_last_synced(dataset, stock_id, m)?;
    }
    Ok(SyncReport {
        dataset,
        key: stock_id.to_string(),
        requested: Some((start, end)),
        written,
        last_date: last_date.or(last),
    })
}

/// 全市場分割與變更面額（各一次抓完，全量覆蓋）。
pub async fn sync_splits(client: &FinMindClient, store: &mut impl StockStorage) -> Result<usize> {
    let mut v = client.splits().await?;
    v.extend(client.par_value_changes().await?);
    Ok(store.upsert_corporate_actions(&v)?)
}

impl SyncReport {
    fn up_to_date(dataset: &'static str, key: &str, last: Option<NaiveDate>) -> Self {
        Self { dataset, key: key.to_string(), requested: None, written: 0, last_date: last }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::from_str(s).unwrap()
    }

    #[test]
    fn first_sync_starts_from_default() {
        assert_eq!(
            next_range(None, d("2000-01-01"), d("2026-11-26")),
            Some((d("2000-01-01"), d("2026-11-26")))
        );
    }

    #[test]
    fn incremental_sync_starts_after_last_date() {
        assert_eq!(
            next_range(Some(d("2026-11-20")), d("2000-01-01"), d("2026-11-26")),
            Some((d("2026-11-21"), d("2026-11-26")))
        );
    }

    #[test]
    fn already_up_to_date_makes_no_request() {
        assert_eq!(next_range(Some(d("2026-11-26")), d("2000-01-01"), d("2026-11-26")), None);
    }

    #[test]
    fn zero_volume_days_are_fetched_again() {
        let last = Some(d("2026-12-07"));
        assert_eq!(refetch_from(last, &[]), None);
        assert_eq!(refetch_from(last, &[d("2026-12-01"), d("2026-11-26")]), Some(d("2026-11-25")));
        // 已經退回過（或還沒同步到那天）就不再動
        assert_eq!(refetch_from(Some(d("2026-11-25")), &[d("2026-11-26")]), None);
        assert_eq!(refetch_from(None, &[d("2026-11-26")]), None);
    }

    #[test]
    fn low_frequency_gaps() {
        assert_eq!(StockDataset::Revenue.min_gap_days(), 30);
        assert_eq!(StockDataset::CapitalReduction.min_gap_days(), 7);
        assert_eq!(StockDataset::Price.min_gap_days(), 0);
        assert_eq!(StockDataset::Series(&stock_series::FINANCIALS).min_gap_days(), 121);
        assert_eq!(StockDataset::Series(&stock_series::LENDING).min_gap_days(), 0);
    }
}

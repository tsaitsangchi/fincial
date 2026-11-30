//! 個股資料同步與選股範圍。
//!
//! 免費版每小時 600 次請求、每次只能抓一檔，所以同步設計成：
//! - 每個（資料集, 股票）各自記錄進度，中斷後重跑會接續；
//! - 額度用完時，`--wait` 會每 10 分鐘重試，否則停止並提示稍後再執行；
//! - 暫時性的網路錯誤重試幾次，單一股票失敗不影響其他股票。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_data::stock::is_common_stock_id;
use fincial_data::sync::{self, StockDataset};
use fincial_data::{FinMindClient, FinMindError, SyncError, SyncReport};
use fincial_features::universe::{self, UniverseBuilder};
use fincial_storage::{SqliteStorage, StockStorage, Storage};

/// 個股資料預設起始日：2005 年起，讓 walk-forward 能從 2010 年開始評估。
pub const DEFAULT_START: &str = "2005-01-01";

const QUOTA_WAIT: Duration = Duration::from_secs(600);
const NETWORK_RETRIES: u32 = 3;
const NETWORK_WAIT: Duration = Duration::from_secs(30);
/// 連續這麼多次 API 錯誤（例如權限不足）就停止，避免浪費整批請求。
const MAX_CONSECUTIVE_API_ERRORS: u32 = 5;

/// 一檔待同步的股票。
struct Target {
    stock_id: String,
    delisted_on: Option<NaiveDate>,
}

/// 候選股票：目前上市櫃的 4 碼普通股，加上已下市的 4 碼股票。
fn candidates(store: &SqliteStorage) -> Result<Vec<Target>> {
    let listed: BTreeSet<String> = store
        .securities()?
        .into_iter()
        .filter(|s| matches!(s.market.as_str(), "twse" | "tpex") && is_common_stock_id(&s.stock_id))
        .map(|s| s.stock_id)
        .collect();
    if listed.is_empty() {
        bail!("沒有證券基本資料，請先執行：fincial sync securities");
    }
    let delisted = delisting_dates(store)?;
    let mut out: Vec<Target> = listed.iter().map(|id| Target { stock_id: id.clone(), delisted_on: None }).collect();
    out.extend(
        delisted
            .into_iter()
            .filter(|(id, _)| is_common_stock_id(id) && !listed.contains(id))
            .map(|(stock_id, d)| Target { stock_id, delisted_on: Some(d) }),
    );
    Ok(out)
}

/// 每檔股票最近一次的下市日。
fn delisting_dates(store: &SqliteStorage) -> Result<BTreeMap<String, NaiveDate>> {
    let mut out = BTreeMap::new();
    for d in store.delistings()? {
        let e = out.entry(d.stock_id).or_insert(d.date);
        *e = (*e).max(d.date);
    }
    Ok(out)
}

/// 同步一個（資料集, 股票），處理額度與網路錯誤。
async fn sync_one(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    ds: StockDataset,
    t: &Target,
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
) -> Result<std::result::Result<SyncReport, SyncError>> {
    let mut network_tries = 0;
    loop {
        match sync::sync_stock_dataset(client, store, ds, &t.stock_id, start, today, t.delisted_on).await {
            Err(SyncError::Source(FinMindError::QuotaExceeded)) => {
                if !wait {
                    bail!("FinMind 額度已用完。稍後再執行同一個指令會從中斷處接續（或加上 --wait 自動等待）");
                }
                eprintln!("  額度已用完，{} 分鐘後重試…", QUOTA_WAIT.as_secs() / 60);
                tokio::time::sleep(QUOTA_WAIT).await;
            }
            Err(SyncError::Source(FinMindError::Http(e))) if network_tries < NETWORK_RETRIES => {
                network_tries += 1;
                eprintln!("  {} {} 網路錯誤（第 {network_tries} 次重試）：{e}", t.stock_id, ds.label());
                tokio::time::sleep(NETWORK_WAIT).await;
            }
            other => return Ok(other),
        }
    }
}

/// 依序同步多檔股票的多個資料集，回傳實際發出的請求數。
async fn run(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    targets: &[Target],
    datasets: &[StockDataset],
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
) -> Result<usize> {
    let mut requests = 0;
    let mut failures: Vec<String> = Vec::new();
    let mut consecutive_api_errors = 0;
    for (i, t) in targets.iter().enumerate() {
        for &ds in datasets {
            match sync_one(client, store, ds, t, start, today, wait).await? {
                Ok(r) => {
                    consecutive_api_errors = 0;
                    if r.requested.is_some() {
                        requests += 1;
                    }
                    if r.written > 0 {
                        println!("[{}/{}] {} {}：寫入 {} 筆", i + 1, targets.len(), t.stock_id, ds.label(), r.written);
                    }
                }
                Err(e) => {
                    requests += 1;
                    eprintln!("[{}/{}] {} {} 失敗：{e}", i + 1, targets.len(), t.stock_id, ds.label());
                    failures.push(format!("{} {}", t.stock_id, ds.label()));
                    if matches!(e, SyncError::Source(FinMindError::Api { .. })) {
                        consecutive_api_errors += 1;
                        if consecutive_api_errors >= MAX_CONSECUTIVE_API_ERRORS {
                            bail!("連續 {consecutive_api_errors} 次 API 錯誤，停止同步：{e}");
                        }
                    }
                }
            }
        }
        if (i + 1) % 100 == 0 {
            println!("— 進度 {}/{}，本次已發出 {requests} 次請求", i + 1, targets.len());
        }
    }
    if !failures.is_empty() {
        eprintln!("{} 個項目失敗（重跑會再試）：{}", failures.len(), failures.join("、"));
    }
    Ok(requests)
}

pub async fn sync_all_prices(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
) -> Result<()> {
    let targets = candidates(store)?;
    let delisted = targets.iter().filter(|t| t.delisted_on.is_some()).count();
    println!("候選股票 {} 檔（上市櫃 {}、已下市 {delisted}），從 {start} 起同步日 K", targets.len(), targets.len() - delisted);
    let n = run(client, store, &targets, &[StockDataset::Price], start, today, wait).await?;
    println!("完成，本次發出 {n} 次請求。下一步：fincial universe");
    Ok(())
}

/// 自選清單（選股範圍以外，例如 0050、00632R）的日 K、除權息、法人、融資融券、減資。
pub async fn sync_watchlist(client: &FinMindClient, store: &mut SqliteStorage, start: NaiveDate, today: NaiveDate, wait: bool) -> Result<()> {
    let ids = store.watchlist()?;
    if ids.is_empty() {
        println!("自選清單是空的（fincial watch add 00632R 加入）");
        return Ok(());
    }
    let delisted = delisting_dates(store)?;
    let listed: BTreeSet<String> = store.securities()?.into_iter().map(|s| s.stock_id).collect();
    let targets: Vec<Target> = ids
        .into_iter()
        .map(|id| {
            let delisted_on = if listed.contains(&id) { None } else { delisted.get(&id).copied() };
            Target { stock_id: id, delisted_on }
        })
        .collect();
    let datasets = [StockDataset::Price, StockDataset::Dividend, StockDataset::Institutional, StockDataset::Margin, StockDataset::CapitalReduction];
    println!("自選清單 {} 檔 × {} 個資料集", targets.len(), datasets.len());
    let n = run(client, store, &targets, &datasets, start, today, wait).await?;
    println!("完成，共發出 {n} 次請求");
    Ok(())
}

pub async fn sync_universe(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    current: bool,
    only: Option<&str>,
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
) -> Result<()> {
    let universe = store.universe()?;
    let Some(latest) = universe.last().map(|m| m.rebalance_date) else {
        bail!("還沒有選股範圍，請先執行：fincial sync all-prices，再執行 fincial universe");
    };
    // 依「最後一次進入候選池的日期」由新到舊排序：中途停下時，近年的資料已經齊全
    let mut last_seen: HashMap<String, (NaiveDate, u32)> = HashMap::new();
    for m in universe.iter().filter(|m| !current || m.rebalance_date == latest) {
        let e = last_seen.entry(m.stock_id.clone()).or_insert((m.rebalance_date, m.liquidity_rank));
        if m.rebalance_date > e.0 {
            *e = (m.rebalance_date, m.liquidity_rank);
        }
    }
    let mut ordered: Vec<(String, (NaiveDate, u32))> = last_seen.into_iter().collect();
    ordered.sort_by(|a, b| b.1.0.cmp(&a.1.0).then(a.1.1.cmp(&b.1.1)));
    let ids: Vec<String> = ordered.into_iter().map(|(id, _)| id).collect();
    let listed: BTreeSet<String> = store.securities()?.into_iter().map(|s| s.stock_id).collect();
    let delisted = delisting_dates(store)?;
    let targets: Vec<Target> = ids
        .into_iter()
        .map(|id| {
            let delisted_on = if listed.contains(&id) { None } else { delisted.get(&id).copied() };
            Target { stock_id: id, delisted_on }
        })
        .collect();

    let datasets = match only {
        Some(key) => vec![StockDataset::from_key(key).with_context(|| format!("未知的資料種類 {key}"))?],
        None if current => std::iter::once(StockDataset::Price).chain(StockDataset::DETAIL).collect(),
        None => StockDataset::DETAIL.to_vec(),
    };
    let scope = if current { format!("最新一期（{latest}）候選池") } else { "歷史上曾進入候選池".into() };
    println!("{scope}的股票 {} 檔 × {} 個資料集", targets.len(), datasets.len());

    let splits = loop {
        match sync::sync_splits(client, store).await {
            Err(SyncError::Source(FinMindError::QuotaExceeded)) if wait => tokio::time::sleep(QUOTA_WAIT).await,
            other => break other?,
        }
    };
    println!("全市場分割資料 {splits} 筆");
    let n = run(client, store, &targets, &datasets, start, today, wait).await?;
    println!("完成，本次發出 {} 次請求", n + 1);
    Ok(())
}

/// 調整日前這麼多天內必須有每日資料（本益比、法人、融資融券），涵蓋春節長假。
const RECENT_DAILY_DAYS: i64 = 10;
/// 調整日前這麼多天內必須有公布的月營收。
const RECENT_REVENUE_DAYS: i64 = 75;

/// 每檔股票各類資料的日期，用來檢查某個調整日當時資料是否齊全。
struct DataDates {
    valuation: Vec<NaiveDate>,
    margin: Vec<NaiveDate>,
    institutional: Vec<NaiveDate>,
    revenue_published: Vec<NaiveDate>,
}

impl DataDates {
    fn load(store: &SqliteStorage, id: &str) -> Result<Self> {
        let mut institutional: Vec<NaiveDate> = store.stock_institutional(id, None, None)?.into_iter().map(|x| x.date).collect();
        institutional.dedup();
        let mut revenue_published: Vec<NaiveDate> = store.monthly_revenue(id)?.into_iter().map(|x| x.published).collect();
        revenue_published.sort();
        Ok(Self {
            valuation: store.stock_valuation(id, None, None)?.into_iter().map(|x| x.date).collect(),
            margin: store.stock_margin(id, None, None)?.into_iter().map(|x| x.date).collect(),
            institutional,
            revenue_published,
        })
    }

    /// 只看調整日當天以前的資料。
    fn complete_on(&self, date: NaiveDate) -> bool {
        let recent = |dates: &[NaiveDate], days: i64| {
            let from = date - chrono::Days::new(days as u64);
            let i = dates.partition_point(|d| *d < from);
            dates.get(i).is_some_and(|d| *d <= date)
        };
        recent(&self.valuation, RECENT_DAILY_DAYS)
            && recent(&self.margin, RECENT_DAILY_DAYS)
            && recent(&self.institutional, RECENT_DAILY_DAYS)
            && recent(&self.revenue_published, RECENT_REVENUE_DAYS)
    }
}

/// 台指選擇權每日加總，額度用完時可等待後繼續。
pub async fn sync_options(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
) -> Result<()> {
    for (k, label) in ["台指選擇權加總", "台指期加總", "黃金"].into_iter().enumerate() {
        loop {
            let progress = |from: NaiveDate, to: NaiveDate, days: usize| println!("  {label} {from} ~ {to}：{days} 個交易日");
            let result = match k {
                0 => fincial_data::options::sync_option_aggregates(client, store, start, today, progress).await,
                1 => fincial_data::options::sync_futures_aggregates(client, store, start, today, progress).await,
                _ => fincial_data::options::sync_gold(client, store, start, today, progress).await,
            };
            match result {
                Err(SyncError::Source(FinMindError::QuotaExceeded)) if wait => {
                    eprintln!("  額度已用完，{} 分鐘後從中斷處繼續…", QUOTA_WAIT.as_secs() / 60);
                    tokio::time::sleep(QUOTA_WAIT).await;
                }
                Err(SyncError::Source(FinMindError::QuotaExceeded)) => {
                    bail!("FinMind 額度已用完。稍後再執行會從中斷處接續（或加上 --wait 自動等待）")
                }
                other => {
                    let r = other?;
                    println!("{label}：寫入 {} 筆，資料到 {}", r.written, r.last_date.map_or("無".into(), |d| d.to_string()));
                    break;
                }
            }
        }
    }
    Ok(())
}

pub fn build_universe(store: &mut SqliteStorage, size: usize, pool: usize, window: usize) -> Result<()> {
    if pool < size {
        bail!("候選池（{pool}）不能小於最終範圍（{size}）");
    }
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    if calendar.is_empty() {
        bail!("沒有加權指數資料，請先執行：fincial sync market");
    }
    let targets = candidates(store)?;
    let mut builder = UniverseBuilder::new(&calendar, window, universe::MIN_LISTED_DAYS);
    let (mut with_data, mut listed_missing) = (0, 0);
    for t in &targets {
        let bars = store.daily_bars(&t.stock_id, None, None)?;
        with_data += usize::from(!bars.is_empty());
        listed_missing += usize::from(bars.is_empty() && t.delisted_on.is_none());
        builder.add_stock(&t.stock_id, &bars);
    }
    let mut members = builder.build(pool);

    // 資料完整性：每檔只載入一次
    let ids: BTreeSet<&str> = members.iter().map(|m| m.stock_id.as_str()).collect();
    let mut dates: HashMap<String, DataDates> = HashMap::new();
    for id in ids {
        dates.insert(id.to_string(), DataDates::load(store, id)?);
    }
    universe::select(&mut members, size, |id, date| dates.get(id).is_some_and(|d| d.complete_on(date)));
    store.replace_universe(&members)?;

    println!("候選 {} 檔，其中 {with_data} 檔有日 K", targets.len());
    // 很早就下市的股票本來就沒有資料；只有「目前上市櫃卻沒有日 K」才代表同步沒跑完
    let listed = targets.iter().filter(|t| t.delisted_on.is_none()).count();
    if listed_missing * 10 > listed {
        println!("提示：{listed_missing}/{listed} 檔上市櫃股票沒有日 K，sync all-prices 可能還沒跑完，選股範圍會不準");
    }
    let mut per_month: BTreeMap<NaiveDate, (usize, usize)> = BTreeMap::new();
    for m in &members {
        let e = per_month.entry(m.rebalance_date).or_default();
        e.0 += 1;
        e.1 += usize::from(m.selected());
    }
    let (Some((first, _)), Some((last, _))) = (per_month.first_key_value(), per_month.last_key_value()) else {
        println!("沒有任何調整日（日 K 不足 {} 個交易日？）", universe::MIN_LISTED_DAYS);
        return Ok(());
    };
    let ever_pool: BTreeSet<&str> = members.iter().map(|m| m.stock_id.as_str()).collect();
    let ever_selected: BTreeSet<&str> = members.iter().filter(|m| m.selected()).map(|m| m.stock_id.as_str()).collect();
    let full_months = per_month.values().filter(|(_, sel)| *sel == size).count();
    println!("調整日 {} 個（{first} ~ {last}）；候選池每月前 {pool} 名，歷史上共 {} 檔", per_month.len(), ever_pool.len());
    println!("資料完整而入選（每月前 {size} 名）：{} 個月湊滿 {size} 檔，歷史上共 {} 檔曾入選", full_months, ever_selected.len());
    if ever_selected.is_empty() {
        println!("目前沒有股票有完整的明細資料。下一步：fincial sync universe --wait，完成後再執行 fincial universe");
    } else if let Some((_, (_, sel))) = per_month.last_key_value() {
        let top: Vec<String> = members
            .iter()
            .filter(|m| m.rebalance_date == *last && m.selected())
            .take(10)
            .map(|m| format!("{}({:.0} 億)", m.stock_id, m.avg_turnover / 1e8))
            .collect();
        println!("最新一期入選 {sel} 檔，前 10 名（日均成交金額）：{}", top.join(" "));
    }
    Ok(())
}

/// 產業分類太籠統、不適合比較同業的類別。
const GENERIC_INDUSTRIES: &[&str] = &["電子工業", "Index", "ETF"];

/// 建立個股面板（選股範圍內每檔、每日的特徵與標籤），寫入 `stock_panel` 資料表。
pub fn build_stock_panel(store: &mut SqliteStorage) -> Result<()> {
    use fincial_features::{ops, panel, stock::StockInputs};

    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    if calendar.is_empty() {
        bail!("沒有加權指數資料，請先執行：fincial sync market");
    }
    let tri = ops::align_exact(&calendar, &store.series("tri:TAIEX:price", None, None)?);
    let market_return = ops::pct_change(&tri, 1);
    let universe = store.universe()?;
    if !universe.iter().any(|m| m.selected()) {
        bail!("選股範圍沒有入選的股票，請先完成 sync universe，再執行 fincial universe");
    }
    let industries: HashMap<String, String> = store
        .securities()?
        .into_iter()
        .map(|s| {
            let pick = s.industries.iter().find(|i| !GENERIC_INDUSTRIES.contains(&i.as_str())).or(s.industries.first());
            (s.stock_id, pick.cloned().unwrap_or_else(|| "未分類".into()))
        })
        .collect();

    let started = std::time::Instant::now();
    let rows = {
        let store_ref = &*store;
        panel::build(
            &calendar,
            &market_return,
            &universe,
            |id| industries.get(id).cloned().unwrap_or_else(|| "未分類".into()),
            |id| StockInputs::load(store_ref, id),
        )?
    };
    let info = panel::info();
    store.replace_stock_panel(&info, &rows)?;

    let dates: BTreeSet<NaiveDate> = rows.iter().map(|r| r.date).collect();
    let stocks: BTreeSet<&str> = rows.iter().map(|r| r.stock_id.as_str()).collect();
    println!(
        "個股面板 v{}：{} 列（{} 個交易日 × 平均 {:.0} 檔，共 {} 檔），{} 欄，耗時 {:.1} 秒",
        info.version,
        rows.len(),
        dates.len(),
        rows.len() as f64 / dates.len().max(1) as f64,
        stocks.len(),
        info.columns.len(),
        started.elapsed().as_secs_f64()
    );
    let col = |name: &str| info.columns.iter().position(|c| c == name).expect("欄位");
    for h in panel::LABEL_HORIZONS {
        let (fwd, exc) = (col(&format!("fwd_ret_{h}")), col(&format!("excess_{h}")));
        let labeled: Vec<f64> = rows.iter().filter_map(|r| r.values[exc]).collect();
        let raw_up = rows.iter().filter_map(|r| r.values[fwd]).filter(|v| *v > 0.0).count();
        let beat = labeled.iter().filter(|v| **v > 0.0).count();
        println!(
            "  {h:>2} 日標籤：{} 列；上漲 {:.1}%、跑贏平均 {:.1}%，超額平均 {:+.5}（應接近 0）",
            labeled.len(),
            raw_up as f64 / labeled.len().max(1) as f64 * 100.0,
            beat as f64 / labeled.len().max(1) as f64 * 100.0,
            labeled.iter().sum::<f64>() / labeled.len().max(1) as f64
        );
    }
    let blocked = rows.iter().filter(|r| r.values[col("entry_blocked_long")] == Some(1.0)).count();
    println!("  隔日開盤鎖漲停（做多買不到）：{} 列（{:.2}%）", blocked, blocked as f64 / rows.len().max(1) as f64 * 100.0);

    let mut coverage: Vec<(&str, f64)> = fincial_features::stock::FEATURE_NAMES
        .iter()
        .chain(std::iter::once(&"ind_rel_20"))
        .map(|name| {
            let i = col(name);
            (*name, rows.iter().filter(|r| r.values[i].is_some()).count() as f64 / rows.len().max(1) as f64)
        })
        .collect();
    coverage.sort_by(|a, b| a.1.total_cmp(&b.1));
    let low: Vec<String> = coverage.iter().take(8).map(|(n, c)| format!("{n} {:.0}%", c * 100.0)).collect();
    println!("  覆蓋率最低的特徵：{}", low.join("、"));
    Ok(())
}

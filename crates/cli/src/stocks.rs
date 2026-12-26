//! 個股資料同步與選股範圍。
//!
//! 每晚的每日資料先用證交所、櫃買中心授權的全市場表格補（一天 9 個請求，`official_first`），
//! 其他的和沒補到的才向 FinMind 逐檔抓：沒有授權表格的五種傍晚一公布就先分批拿好（`sync_evening`），晚上不用等額度。
//! FinMind 免費版每小時 600 次請求、每次只能抓一檔，所以同步設計成：
//! - 每個（資料集, 股票）各自記錄進度，中斷後重跑會接續；
//! - 額度用完時，`--wait` 會每 10 分鐘重試，否則停止並提示稍後再執行；
//! - 暫時性的網路錯誤重試幾次，單一股票失敗不影響其他股票。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, FixedOffset, NaiveDate, NaiveDateTime, NaiveTime, Utc};
use fincial_data::official;
use fincial_data::stock::is_common_stock_id;
use fincial_data::sync::{self, StockDataset};
use fincial_data::{FinMindClient, FinMindError, SyncError, SyncReport, stock_series};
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

/// 官方當天的資料這個時間以後才算公布完：信用交易、借券大約晚上 9 點，借券成交盤中就開始有、收盤後才齊
const OFFICIAL_READY: NaiveTime = NaiveTime::from_hms_opt(21, 30, 0).expect("固定的時間");
/// 每晚抽幾檔向 FinMind 比對
const SAMPLE: usize = 3;
/// 範圍以外的股票少了日子（電腦關著一整天以上）時，成交最多的這麼多檔向 FinMind 補：每月換範圍看最近 60 天的成交金額
const MAX_HOLES: usize = 200;
/// 沒有日 K 的上市櫃股票在這個數以內，當作新上市櫃、順便補；更多代表還沒跑過 sync all-prices
const MAX_FRESH: usize = 30;
/// 官方來源這次補了什麼、抽查的結果（資料庫旁的檔名；一致性檢查和「系統健康」用）
pub const OFFICIAL_FILE: &str = fincial_app::consistency::OFFICIAL_FILE;

/// 現在的台灣時間
fn taipei_now() -> NaiveDateTime {
    Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區")).naive_local()
}

/// 每日資料現在可以抓到哪一天（官方和 FinMind 都照這個）。太早抓會存到還沒定稿的數字，而且之後不會重抓：
/// 2026-11-26、11-30 下午手動同步，存到的成交量就少了零股和盤後交易
fn daily_through(today: NaiveDate) -> NaiveDate {
    let until = std::env::var(fincial_data::finmind::SYNC_UNTIL_ENV).ok().and_then(|s| s.parse().ok());
    official_through(today, until, taipei_now())
}

/// 每日資料可以補到哪一天：補跑時只到補跑的那天，今天的要過了 [`OFFICIAL_READY`]
fn official_through(today: NaiveDate, until: Option<NaiveDate>, now: NaiveDateTime) -> NaiveDate {
    let day = until.map_or(today, |u| u.min(today));
    if day >= now.date() && now.time() < OFFICIAL_READY { now.date().pred_opt().unwrap_or(day).min(day) } else { day }
}

/// 這天抽哪幾檔和 FinMind 比對：照工作日一天換 [`SAMPLE`] 檔，153 檔大約 51 個交易日輪一次（遇到休市漏掉的，下一輪會輪到）
fn sample_of(stocks: &[String], day: NaiveDate) -> Vec<String> {
    let weekdays = (day.num_days_from_ce() - 1).div_euclid(7) * 5 + day.weekday().num_days_from_monday().min(4) as i32;
    let at = weekdays as usize * SAMPLE;
    let ids: BTreeSet<&String> = (0..SAMPLE.min(stocks.len())).map(|i| &stocks[(at + i) % stocks.len()]).collect();
    ids.into_iter().cloned().collect()
}

/// 先用證交所、櫃買中心授權的全市場表格補每日資料（crates/data/src/official.rs）。抓不到、還沒公布、接不上的不動，後面照舊向 FinMind 抓。
/// `others`：範圍以外的上市櫃股票，順便存日 K（每月換選股範圍要看它們最近的成交金額；離開範圍的股票，之前記下的預測到期時要看股價）。
/// 回傳：今天休市時，最後一個交易日（每日資料已經到這天的不用再問 FinMind）
async fn official_first(client: &FinMindClient, store: &mut SqliteStorage, stocks: &[String], others: &[String], today: NaiveDate, dir: &Path) -> Result<Option<NaiveDate>> {
    let through = daily_through(today);
    let web = match official::Official::new() {
        Ok(w) => w,
        Err(e) => {
            println!("官方全市場資料：{e}，全部改由 FinMind 逐檔抓");
            return Ok(None);
        }
    };
    let rep = official::sync(&web, store, stocks, others, through).await?;
    let written = rep.written.iter().map(|(k, n)| format!("{k} {n}")).collect::<Vec<_>>().join("、");
    if let Some(open) = &rep.closed_since {
        println!("官方全市場資料（證交所、櫃買中心）：{through} 沒有交易，最後一個交易日是 {open}");
    }
    match rep.day {
        None if rep.closed_since.is_none() => println!("官方全市場資料（證交所、櫃買中心）：沒有要補的"),
        None => {}
        Some(day) => println!("官方全市場資料（證交所、櫃買中心，{} 個請求）：{day} 寫入 {written}（檔）", rep.requests),
    }
    if rep.others > 0 {
        let holes = if rep.holes > 0 { format!("；{} 檔中間少了日子", rep.holes) } else { String::new() };
        println!("  選股範圍以外的上市櫃股票也存了日 K：{} 檔（每月換範圍時用）{holes}", rep.others);
    }
    for n in &rep.notes {
        println!("  沒有用官方資料，改由 FinMind 逐檔抓：{n}");
    }
    // 每晚抽 3 檔和 FinMind 比對（只比這一晚從官方寫的），照日期輪流
    let mut sample = None;
    if let Some(day) = rep.day {
        let wrote: Vec<String> = stocks.iter().filter(|s| rep.wrote.contains_key(*s)).cloned().collect();
        let ids = sample_of(&wrote, day);
        let picks: Vec<_> = ids.iter().map(|s| (s.clone(), rep.wrote[s].clone())).collect();
        let s = official::compare_with_finmind(client, store, &picks, day).await?;
        let missing = if s.missing > 0 { format!("、FinMind 沒有 {} 項", s.missing) } else { String::new() };
        let stopped = s.stopped.as_ref().map(|e| format!("；沒比完：{e}")).unwrap_or_default();
        println!("  抽 {} 檔和 FinMind 比對（{}）：一樣 {} 項、不一樣 {} 項{missing}{stopped}", ids.len(), ids.join("、"), s.same, s.different.len());
        if !s.different.is_empty() {
            println!("  !!! 官方和 FinMind 不一樣：{}", s.different.join("、"));
        }
        sample = Some(serde_json::json!({"day": day.to_string(), "stocks": ids, "same": s.same, "different": s.different, "missing": s.missing, "stopped": s.stopped}));
    }
    let v = serde_json::json!({
        "run_at": taipei_now().format("%F %T").to_string(),
        "through": through.to_string(),
        "closed_since": rep.closed_since.map(|d| d.to_string()),
        "day": rep.day.map(|d| d.to_string()),
        "requests": rep.requests,
        "written": rep.written,
        "others": rep.others,
        "notes": rep.notes,
        "evening": Evening::read(dir, through).done,
        "sample": sample,
    });
    std::fs::write(dir.join(OFFICIAL_FILE), serde_json::to_vec_pretty(&v)?)?;
    Ok(rep.closed_since)
}

/// 傍晚先拿的五種：官方沒有授權的全市場表格，只能向 FinMind 一檔一檔拿（哪一種、哪個市場的、幾點以後 FinMind 才有當天的）。
/// 上櫃的法人、外資持股、借券賣出餘額有授權的表格，晚上一起補
const EVENING: [(StockDataset, bool, NaiveTime); 5] = [
    (StockDataset::Series(&stock_series::LENDING), true, at(17, 0)),
    (StockDataset::Institutional, false, at(20, 10)),
    (StockDataset::Shareholding, false, at(21, 10)),
    (StockDataset::Series(&stock_series::SBL_BALANCE), false, at(21, 10)),
    (StockDataset::Series(&stock_series::DAY_TRADING), true, at(21, 35)),
];
/// 晚上的更新 22:30 開始：這個時間以前要做完
const EVENING_END: NaiveTime = at(22, 25);
/// 下一種還要等超過這麼久才有，這一次就先結束（每小時會再來）
const EVENING_WAIT: chrono::TimeDelta = chrono::TimeDelta::minutes(35);
/// 先問成交最大的這麼多檔：都沒有當天的，就是 FinMind 還沒有；隔多久再問
const EVENING_PROBE: usize = 3;
const EVENING_AGAIN: Duration = Duration::from_secs(300);
/// 額度用到上限時，這麼久以內就會空出來的才等
const EVENING_FREE: chrono::TimeDelta = chrono::TimeDelta::minutes(8);
/// 一小時（往回算 60 分鐘）最多問幾次：額度 600 次，留一點給別的
const EVENING_HOUR: usize = 560;
/// 21:30 以後問的，22:30 還算在額度裡：最多這麼多，剩下的留給晚上的更新開頭要用的
const EVENING_LATE: (NaiveTime, usize) = (at(21, 30), 450);
/// 傍晚拿到哪裡了（資料庫旁的檔名）
const EVENING_FILE: &str = "evening_sync.json";

const fn at(h: u32, m: u32) -> NaiveTime {
    NaiveTime::from_hms_opt(h, m, 0).expect("固定的時間")
}

/// 傍晚先拿的進度：當天哪幾種拿完了、什麼時候問了幾次
#[derive(Debug, Default, serde::Serialize, serde::Deserialize)]
struct Evening {
    day: Option<NaiveDate>,
    done: Vec<String>,
    asked: Vec<(NaiveDateTime, usize)>,
}

impl Evening {
    /// `day` 那天的進度（別天的不算）
    fn read(dir: &Path, day: NaiveDate) -> Self {
        let old: Option<Self> = std::fs::read(dir.join(EVENING_FILE)).ok().and_then(|b| serde_json::from_slice(&b).ok());
        old.filter(|e| e.day == Some(day)).unwrap_or(Self { day: Some(day), ..Self::default() })
    }

    fn write(&self, dir: &Path) -> Result<()> {
        Ok(std::fs::write(dir.join(EVENING_FILE), serde_json::to_vec_pretty(self)?)?)
    }

    /// 最早什麼時候會空出一些額度（一小時前問的不算了）
    fn frees_at(&self, now: NaiveDateTime) -> Option<NaiveDateTime> {
        let hour = chrono::TimeDelta::minutes(60);
        self.asked.iter().map(|x| x.0 + hour + chrono::TimeDelta::seconds(5)).filter(|t| *t > now).min()
    }

    /// 現在還可以問幾次
    fn left(&self, now: NaiveDateTime) -> usize {
        let since = |from: NaiveDateTime| self.asked.iter().filter(|(t, _)| *t >= from).map(|x| x.1).sum::<usize>();
        let hour = EVENING_HOUR.saturating_sub(since(now - chrono::TimeDelta::minutes(60)));
        let (from, most) = EVENING_LATE;
        if now.time() < from { hour } else { hour.min(most.saturating_sub(since(now.date().and_time(from)))) }
    }
}

/// 傍晚先向 FinMind 拿 [`EVENING`] 這五種（每小時的排程叫，交易日 17:00 以後才做）：一公布就拿，直接存進資料庫，
/// 晚上的更新看到已經是最新的就不用再抓。沒拿完（額度、還沒公布、電腦沒開）的，晚上照舊逐檔補，只是要等額度
pub async fn sync_evening(client: &FinMindClient, store: &mut SqliteStorage, start: NaiveDate, dir: &Path) -> Result<()> {
    let today = taipei_now().date();
    if !fincial_app::health::opens(dir, today) || taipei_now().time() < EVENING[0].2 {
        return Ok(());
    }
    let mut state = Evening::read(dir, today);
    let left: Vec<_> = EVENING.into_iter().filter(|(ds, ..)| !state.done.iter().any(|d| d == ds.key())).collect();
    if left.is_empty() {
        return Ok(());
    }
    // 上一個小時的還沒做完（在等 FinMind 公布）：這次不用再開一個
    let door = std::fs::File::create(dir.join(".evening.lock"))?;
    if door.try_lock().is_err() {
        return Ok(());
    }
    let (_, pool, wider) = members(store, true)?;
    let listed: BTreeSet<String> = store.securities()?.into_iter().filter(|s| s.market.as_str() == "twse").map(|s| s.stock_id).collect();
    let say = |s: String| println!("{} {s}", taipei_now().format("%F %T"));
    let began = tokio::time::Instant::now();
    for (ds, both, ready) in left {
        let (now, ready) = (taipei_now(), today.and_time(ready));
        if ready - now > EVENING_WAIT || now.time() >= EVENING_END {
            break;
        }
        if let Ok(wait) = (ready - now).to_std() {
            tokio::time::sleep(wait).await;
        }
        // 照成交金額排。已經有別檔拿到今天的，就是公布了（上一次沒拿完）
        let (mut todo, mut out) = (Vec::new(), false);
        for t in pool.iter().chain(&wider).filter(|t| t.delisted_on.is_none() && (both || listed.contains(&t.stock_id))) {
            if store.last_synced(ds.dataset(), &t.stock_id)?.is_some_and(|l| l >= today) {
                out = true;
            } else {
                todo.push(t);
            }
        }
        let (mut i, mut got, mut none, mut asked, mut failed) = (0, 0, Vec::new(), 0, 0);
        let stop = loop {
            let Some(t) = todo.get(i) else { break None };
            let now = taipei_now();
            if now.time() >= EVENING_END {
                break Some("時間到了".to_string());
            }
            if asked >= state.left(now) {
                match state.frees_at(now).filter(|t| *t - now <= EVENING_FREE).and_then(|t| (t - now).to_std().ok()) {
                    Some(wait) => {
                        tokio::time::sleep(wait).await;
                        continue;
                    }
                    None => break Some("這個小時的額度先用到這裡".to_string()),
                }
            }
            asked += 1;
            match sync::sync_stock_dataset(client, store, ds, &t.stock_id, start, today, None).await {
                Ok(r) if r.last_date == Some(today) => got += 1,
                Ok(_) => none.push(*t),
                Err(SyncError::Source(FinMindError::QuotaExceeded)) => break Some("額度用完了".to_string()),
                Err(SyncError::Storage(e)) => return Err(e.into()),
                Err(e) => {
                    failed += 1;
                    if failed >= MAX_CONSECUTIVE_API_ERRORS {
                        break Some(format!("失敗太多次：{e}"));
                    }
                }
            }
            i += 1;
            if !out && got == 0 && i == EVENING_PROBE {
                if began.elapsed() + EVENING_AGAIN > EVENING_WAIT.to_std()? {
                    break Some("FinMind 還沒有今天的".to_string());
                }
                tokio::time::sleep(EVENING_AGAIN).await;
                (i, none) = (0, Vec::new());
            }
        };
        state.asked.push((taipei_now(), asked));
        // 借券成交不是每檔每天都有：別檔有今天的，這幾檔就是今天沒有，晚上不用再問
        if (out || got > 0) && ds == StockDataset::Series(&stock_series::LENDING) {
            for t in &none {
                sync::mark_checked(store, ds, &t.stock_id, today)?;
            }
        }
        if stop.is_none() {
            state.done.push(ds.key().to_string());
        }
        state.write(dir)?;
        let rest = stop.as_ref().map_or(String::new(), |s| format!("；{s}，剩下的下個小時或晚上再補"));
        say(format!("{}：{} 檔要拿，拿到今天的 {got} 檔、今天沒有的 {} 檔、失敗 {failed} 檔，問了 {asked} 次{rest}", ds.label(), todo.len(), none.len()));
        if stop.is_some() {
            break;
        }
    }
    Ok(())
}

/// 依序同步多檔股票的多個資料集，回傳實際發出的請求數。`closed_since`：今天休市時的最後一個交易日，
/// 每日資料已經到這天的跳過
#[allow(clippy::too_many_arguments)]
async fn run(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    targets: &[Target],
    datasets: &[StockDataset],
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
    closed_since: Option<NaiveDate>,
) -> Result<usize> {
    let mut requests = 0;
    let mut failures: Vec<String> = Vec::new();
    let mut consecutive_api_errors = 0;
    let through = daily_through(today);
    if through < today && datasets.iter().any(|d| d.daily()) {
        println!("今天的每日資料晚上 9 點半以後才齊，這次只抓到 {through}");
    }
    for (i, t) in targets.iter().enumerate() {
        for &ds in datasets {
            if let Some(open) = closed_since
                && ds.daily()
                && store.last_synced(ds.dataset(), &t.stock_id)?.is_some_and(|l| l >= open)
            {
                continue;
            }
            let end = if ds.daily() { through } else { today };
            match sync_one(client, store, ds, t, start, end, wait).await? {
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
    let n = run(client, store, &targets, &[StockDataset::Price], start, today, wait, None).await?;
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
    let n = run(client, store, &targets, &datasets, start, today, wait, None).await?;
    println!("完成，共發出 {n} 次請求");
    Ok(())
}

/// 候選池的股票（`current` 只要最新一期，不然是歷史上進過的全部）和名單範圍裡、候選池以外的股票，都照成交金額排。
/// 回傳（最新一期是哪一天, 候選池, 其他）
fn members(store: &SqliteStorage, current: bool) -> Result<(NaiveDate, Vec<Target>, Vec<Target>)> {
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
    let target = |id: String| {
        let delisted_on = if listed.contains(&id) { None } else { delisted.get(&id).copied() };
        Target { stock_id: id, delisted_on }
    };
    // 名單的範圍裡、候選池以外的：核心 AI 要用的資料也要每天補（2026-12-23 起，名單從這個範圍挑）
    let wider: Vec<Target> = if current { list_only(store, &ids)?.into_iter().map(&target).collect() } else { Vec::new() };
    let targets: Vec<Target> = ids.into_iter().map(target).collect();
    Ok((latest, targets, wider))
}

/// `official`：最新一期（`current`）的每日資料先用證交所、櫃買中心的全市場資料補；結果寫到 `dir`
#[allow(clippy::too_many_arguments)]
pub async fn sync_universe(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    current: bool,
    only: Option<&str>,
    start: NaiveDate,
    today: NaiveDate,
    wait: bool,
    official: bool,
    dir: &Path,
) -> Result<()> {
    let (latest, targets, wider) = members(store, current)?;
    let datasets = match only {
        Some(key) => vec![StockDataset::from_key(key).with_context(|| format!("未知的資料種類 {key}"))?],
        None if current => std::iter::once(StockDataset::Price).chain(StockDataset::DETAIL).collect(),
        None => StockDataset::DETAIL.to_vec(),
    };
    let wider_sets: Vec<StockDataset> = [StockDataset::Price].into_iter().chain(StockDataset::LIST).filter(|d| datasets.contains(d)).collect();
    let scope = if current { format!("最新一期（{latest}）候選池") } else { "歷史上曾進入候選池".into() };
    println!("{scope}的股票 {} 檔 × {} 個資料集", targets.len(), datasets.len());
    if !wider.is_empty() {
        println!("名單範圍裡、候選池以外的股票 {} 檔 × {} 個資料集", wider.len(), wider_sets.len());
    }

    // 官方資料放在最前面：FinMind 的額度用完或連不上時，當天的每日資料照樣寫得進去
    let mut closed_since = None;
    let mut around: Option<(Vec<String>, Vec<String>)> = None;
    if official && current && only.is_none() {
        // 自選清單（ETF）也一起補：後面的「同步自選清單」看到已經是最新就不用再抓
        let mut stocks: Vec<String> = targets.iter().chain(&wider).filter(|t| t.delisted_on.is_none()).map(|t| t.stock_id.clone()).collect();
        for id in store.watchlist()? {
            if !stocks.contains(&id) {
                stocks.push(id);
            }
        }
        let others: Vec<String> = candidates(store)?.into_iter().filter(|t| t.delisted_on.is_none()).map(|t| t.stock_id).collect();
        fill_holes(client, store, &others, &stocks, start, today, wait).await?;
        closed_since = official_first(client, store, &stocks, &others, today, dir).await?;
        around = Some((others, stocks));
    }
    let splits = loop {
        match sync::sync_splits(client, store).await {
            Err(SyncError::Source(FinMindError::QuotaExceeded)) if wait => tokio::time::sleep(QUOTA_WAIT).await,
            other => break other?,
        }
    };
    println!("全市場分割資料 {splits} 筆");
    let mut n = 1;
    if let Some((others, stocks)) = &around {
        n += outside(client, store, others, stocks, start, today, wait).await?;
    }
    n += run(client, store, &targets, &datasets, start, today, wait, closed_since).await?;
    if !wider.is_empty() {
        n += run(client, store, &wider, &wider_sets, start, today, wait, closed_since).await?;
    }
    println!("完成，本次發出 {n} 次請求");
    Ok(())
}

/// 最新一期名單的範圍裡、不在 `pool` 的股票，照成交金額排（還沒算過範圍是空的）
fn list_only(store: &SqliteStorage, pool: &[String]) -> Result<Vec<String>> {
    let range = store.list_range()?;
    let latest = range.last().map(|m| m.rebalance_date);
    Ok(range.into_iter().filter(|m| Some(m.rebalance_date) == latest && !pool.contains(&m.stock_id)).map(|m| m.stock_id).collect())
}

/// 範圍以外的股票少了日子的（電腦關著一整天以上；官方的表格只有最新一天）：成交最多的 [`MAX_HOLES`] 檔向 FinMind 補日 K，
/// 一檔一個請求就有一整段。要在官方資料之前做——官方的寫了最新一天、進度往後推，就看不出中間少了哪幾天
async fn fill_holes(client: &FinMindClient, store: &mut SqliteStorage, others: &[String], stocks: &[String], start: NaiveDate, today: NaiveDate, wait: bool) -> Result<()> {
    let through = daily_through(today);
    let from = through - chrono::Days::new(90);
    let open: Vec<NaiveDate> = store.daily_bars("TAIEX", Some(from), Some(through))?.iter().map(|b| b.date).collect();
    let Some(&before) = open.len().checked_sub(2).and_then(|i| open.get(i)) else { return Ok(()) };
    let mut behind: Vec<(i64, Target)> = Vec::new();
    for id in others.iter().filter(|id| !stocks.contains(id)) {
        // 停在很久以前的是早就下市的，再問也沒有
        if store.last_synced(StockDataset::Price.dataset(), id)?.is_some_and(|l| l >= from && l < before) {
            let traded = store.daily_bars(id, Some(from), None)?.iter().map(|b| b.turnover).sum();
            behind.push((traded, Target { stock_id: id.clone(), delisted_on: None }));
        }
    }
    if behind.is_empty() {
        return Ok(());
    }
    behind.sort_by_key(|x| std::cmp::Reverse(x.0));
    println!("選股範圍以外有 {} 檔少了日子的日 K，成交最多的 {} 檔向 FinMind 補", behind.len(), behind.len().min(MAX_HOLES));
    let list: Vec<Target> = behind.into_iter().take(MAX_HOLES).map(|x| x.1).collect();
    run(client, store, &list, &[StockDataset::Price], start, today, wait, None).await?;
    Ok(())
}

/// 選股範圍以外、還要向 FinMind 補的一點點：
/// - 曾經在候選池、現在不在的股票剛除權息或減資：補除權息結果。它們的股價還在用（形狀比對的例子、記下的預測到期），沒有還原會變成假的大跌
/// - 新上市櫃、還沒有日 K 的股票：第一次抓全部的日 K，之後就能用官方資料接下去
async fn outside(client: &FinMindClient, store: &mut SqliteStorage, others: &[String], stocks: &[String], start: NaiveDate, today: NaiveDate, wait: bool) -> Result<usize> {
    let target = |id: &String| Target { stock_id: id.clone(), delisted_on: None };
    let ever: BTreeSet<String> = store.universe()?.into_iter().map(|m| m.stock_id).collect();
    let (mut events, mut fresh) = (Vec::new(), Vec::new());
    for id in others.iter().filter(|id| !stocks.contains(id)) {
        if store.last_synced(StockDataset::Price.dataset(), id)?.is_none() {
            fresh.push(target(id));
        } else if ever.contains(id)
            && let Some(event) = store.last_synced(sync::PRICE_EVENT, id)?
        {
            // 最近一週的照候選池的規則查（當晚、隔天、滿一週各一次，見 weekly_due）；更早的只有還沒查過才補
            let checked = store.last_synced(&format!("{}{}", StockDataset::Dividend.dataset(), sync::CHECKED_SUFFIX), id)?;
            if (today - event).num_days() <= sync::WEEK_DAYS || checked.is_none_or(|c| c <= event) {
                events.push(target(id));
            }
        }
    }
    let mut n = run(client, store, &events, &[StockDataset::Dividend, StockDataset::CapitalReduction], start, today, wait, None).await?;
    if fresh.len() <= MAX_FRESH {
        n += run(client, store, &fresh, &[StockDataset::Price], start, today, wait, None).await?;
    } else {
        println!("有 {} 檔上市櫃股票沒有日 K：請先執行 fincial sync all-prices --wait", fresh.len());
    }
    if n > 0 {
        println!("選股範圍以外：補查 {} 檔剛除權息的、{} 檔新上市櫃的，{n} 次請求", events.len(), if fresh.len() <= MAX_FRESH { fresh.len() } else { 0 });
    }
    Ok(n)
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

/// 每月的候選池和入選的股票，順便決定名單的範圍（[`universe::list_range`]）。
///
/// `keep_current`（每晚用）：最近一期的候選池已經決定過就沿用，不因為後來補到的資料在月中換人；
/// 只重看資料齊不齊、更新入選名次。更早的月份照舊全部重算（訓練用，資料越完整越好）
pub fn build_universe(store: &mut SqliteStorage, size: usize, pool: usize, window: usize, keep_current: bool) -> Result<()> {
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
    let ranked = builder.build(pool.max(universe::LIST_SIZE));
    let mut members: Vec<fincial_core::UniverseMember> = ranked.iter().filter(|m| m.liquidity_rank as usize <= pool).cloned().collect();
    if keep_current && universe::keep_decided(&mut members, &store.universe()?, pool) {
        println!("這一期的候選池已經決定過，沿用（要用現在的資料重新決定：fincial universe）");
    }

    // 資料完整性：每檔只載入一次
    let ids: BTreeSet<&str> = members.iter().map(|m| m.stock_id.as_str()).collect();
    let mut dates: HashMap<String, DataDates> = HashMap::new();
    for id in ids {
        dates.insert(id.to_string(), DataDates::load(store, id)?);
    }
    let complete = |id: &str, date: NaiveDate| dates.get(id).is_some_and(|d| d.complete_on(date));
    universe::select(&mut members, size, complete);
    store.replace_universe(&members)?;
    // 名單的範圍：同一天的前 300 名裡，進過候選池的（所以上面都載入過了）
    let ranked = ranked.into_iter().filter(|m| m.liquidity_rank as usize <= universe::LIST_SIZE).collect();
    let decided = if keep_current { store.list_range()? } else { Vec::new() };
    let range = universe::list_range(ranked, &members, &decided, complete);
    store.replace_list_range(&range)?;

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
    let now: Vec<_> = range.iter().filter(|m| m.rebalance_date == *last).collect();
    println!("名單的範圍（{last}，成交金額前 {} 名裡進過候選池的）：{} 檔，資料齊全的 {} 檔", universe::LIST_SIZE, now.len(), now.iter().filter(|m| m.complete).count());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_evening_leaves_enough_quota_for_the_night() {
        let t = |s: &str| NaiveDateTime::parse_from_str(&format!("2026-12-28 {s}"), "%Y-%m-%d %H:%M").unwrap();
        let mut e = Evening { day: Some(t("20:15").date()), ..Evening::default() };
        assert_eq!((e.left(t("20:15")), e.frees_at(t("20:15"))), (EVENING_HOUR, None));
        e.asked = vec![(t("20:18"), 206), (t("21:17"), 203), (t("21:19"), 203)];
        assert_eq!(e.left(t("21:19")), EVENING_HOUR - 406, "20:18 的滿一小時了");
        assert_eq!(e.left(t("21:36")), EVENING_HOUR - 406);
        e.asked.push((t("21:38"), 154));
        assert_eq!(e.left(t("22:16")), 0);
        let free = e.frees_at(t("22:16")).unwrap();
        assert!(free > t("22:17") && free - t("22:16") < EVENING_FREE);
        assert_eq!(e.left(t("22:18")), 203, "空出 203 次");
        e.asked = vec![(t("21:40"), 440)];
        assert_eq!(e.left(t("22:20")), 10, "晚上的更新開頭要留 150 次");
        // 五種資料照 FinMind 公布的時間排，晚上的更新開始前都輪得到
        assert!(EVENING.windows(2).all(|w| w[0].2 <= w[1].2) && EVENING.iter().all(|x| x.2 < EVENING_END && x.0.daily()));
    }

    #[test]
    fn evening_progress_only_counts_for_its_day() {
        let dir = std::env::temp_dir().join(format!("fincial_evening_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let day: NaiveDate = "2026-12-28".parse().unwrap();
        assert!(Evening::read(&dir, day).done.is_empty());
        let mut e = Evening::read(&dir, day);
        e.done.push("lending".into());
        e.write(&dir).unwrap();
        assert_eq!(Evening::read(&dir, day).done, ["lending"]);
        assert!(Evening::read(&dir, day.succ_opt().unwrap()).done.is_empty(), "隔天重新開始");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn todays_official_tables_only_count_in_the_evening() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        let at = |s: &str| s.parse::<NaiveDateTime>().unwrap();
        let today = d("2026-12-22");
        assert_eq!(official_through(today, None, at("2026-12-22T22:31:00")), today, "每晚 22:30");
        assert_eq!(official_through(today, None, at("2026-12-22T14:00:00")), d("2026-12-21"), "盤後還沒公布完");
        // 隔天早上補跑前一晚的：那天的早就公布完了；補跑到今天的照樣要等晚上
        assert_eq!(official_through(today, Some(d("2026-12-21")), at("2026-12-22T09:00:00")), d("2026-12-21"));
        assert_eq!(official_through(today, Some(today), at("2026-12-22T09:00:00")), d("2026-12-21"));
        // 過了午夜還在跑：前一天是昨天，已經公布完
        assert_eq!(official_through(today, None, at("2026-12-23T00:10:00")), today);
    }

    /// 153 檔、一天 3 檔：連續 51 個工作日每一檔剛好輪到一次
    #[test]
    fn the_nightly_sample_goes_round_every_stock() {
        let stocks: Vec<String> = (0..153).map(|i| format!("{:04}", 1000 + i)).collect();
        let mut day: NaiveDate = "2026-12-22".parse().unwrap();
        let mut seen = Vec::new();
        while seen.len() < 153 {
            if day.weekday().num_days_from_monday() < 5 {
                seen.extend(sample_of(&stocks, day));
            }
            day = day.succ_opt().unwrap();
        }
        seen.sort();
        assert_eq!(seen, stocks);
        assert_eq!(sample_of(&stocks[..2], day).len(), 2, "比 3 檔少也可以");
    }
}

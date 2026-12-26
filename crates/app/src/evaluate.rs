//! 紙上交易評估：`risk_predictions` 裡的預測對照已實現的結果（取代 `ml/risk_evaluate.py` 的評估部分）。
//!
//! 每個模型版本分開計算，只用「結果已經實現」的預測（大盤 10 日、個股 20 日後）：
//! - 大盤波動：log 波動誤差（RMSE），與「過去 20 日波動」比較
//! - 大盤大漲／大跌機率：BSS（與歷史頻率比較）
//! - 個股波動：每日橫斷面 Spearman(預測, 實際) 的平均，與「過去 60 日波動」比較
//! - 個股極端漲跌機率：BSS（基準 10%）

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::SystemTime;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate};
use fincial_features::train;
use fincial_storage::{RiskStorage, SqliteStorage};
use serde::{Deserialize, Serialize};

/// 大漲 > +3%、大跌 < −5% 的歷史頻率（2010 起），作為 BSS 的基準。
pub const UP_BASE: f64 = 0.215;
pub const DOWN_BASE: f64 = 0.05;
pub const EXTREME_BASE: f64 = 0.1;
/// 至少要有這麼多已實現的天數才計算大盤指標。
const MIN_MARKET_DAYS: usize = 20;
/// 至少要有這麼多已實現的日期才計算個股指標。
const MIN_STOCK_DATES: usize = 5;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarketEvaluation {
    pub days: usize,
    pub vol_realized_days: usize,
    pub tail_realized_days: usize,
    /// (模型, 過去 20 日波動) 的 log 波動 RMSE
    pub vol_rmse: Option<(f64, f64)>,
    /// (大漲 > +3%, 大跌 < −5%) 機率的 BSS
    pub tail_bss: Option<(f64, f64)>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StockEvaluation {
    pub rows: usize,
    pub realized_rows: usize,
    /// 每日 Spearman 的平均：(模型, 過去 60 日波動)
    pub rank_corr: Option<(f64, f64)>,
    /// 各年的 (年, 模型, 過去 60 日波動)
    pub rank_corr_by_year: Vec<(i32, f64, f64)>,
    pub extreme_bss: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VersionEvaluation {
    pub model_version: String,
    pub first: NaiveDate,
    pub last: NaiveDate,
    pub market: Option<MarketEvaluation>,
    pub stock: Option<StockEvaluation>,
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0usize), |(s, n), x| (s + x, n + 1));
    if n == 0 { f64::NAN } else { s / n as f64 }
}

/// 略過 NaN 的平均（pandas 的 mean）。
fn nanmean(v: impl Iterator<Item = f64>) -> f64 {
    mean(v.filter(|x| !x.is_nan()))
}

/// 平均名次（同值取平均，與 pandas 的 rank 相同）。
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|a, b| v[*a].total_cmp(&v[*b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for k in &idx[i..=j] {
            r[*k] = avg;
        }
        i = j + 1;
    }
    r
}

fn pearson(a: &[f64], b: &[f64]) -> f64 {
    let (ma, mb) = (mean(a.iter().copied()), mean(b.iter().copied()));
    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
    if va == 0.0 || vb == 0.0 { f64::NAN } else { cov / (va * vb).sqrt() }
}

/// Spearman 相關：只用兩邊都有值的配對；少於 2 對時為 NaN。
pub fn spearman(pairs: &[(Option<f64>, Option<f64>)]) -> f64 {
    let (a, b): (Vec<f64>, Vec<f64>) = pairs.iter().filter_map(|(x, y)| Some(((*x)?, (*y)?))).unzip();
    if a.len() < 2 { f64::NAN } else { pearson(&ranks(&a), &ranks(&b)) }
}

/// BSS：分子只用有預測的列，分母用全部列（與 pandas 略過 NaN 的平均相同）。
fn bss(rows: &[(Option<f64>, f64)], base: f64) -> f64 {
    let model = nanmean(rows.iter().map(|(p, y)| p.map_or(f64::NAN, |p| (p - y).powi(2))));
    let clim = mean(rows.iter().map(|(_, y)| (base - y).powi(2)));
    1.0 - model / clim
}

/// 已實現的 (未來 20 日波動, 10 日報酬或極端漲跌)。
type Outcome = (Option<f64>, Option<f64>);

#[derive(Default, Clone, Copy)]
struct MarketPred {
    pred_vol: Option<f64>,
    past_vol: Option<f64>,
    p_down: Option<f64>,
    p_up: Option<f64>,
}

#[derive(Default, Clone, Copy)]
struct StockPred {
    pred_vol: Option<f64>,
    p_extreme: Option<f64>,
    vol_60: Option<f64>,
}

/// 評估所有模型版本（依版本名稱排序）。
/// 資料庫檔案的版本：主檔和 WAL 檔的大小、修改時間（WAL 模式下新寫入的資料先進 WAL 檔）。
fn db_stamp(db: &Path) -> [Option<(SystemTime, u64)>; 2] {
    let stamp = |p: &Path| std::fs::metadata(p).ok().and_then(|m| Some((m.modified().ok()?, m.len())));
    let mut wal = db.as_os_str().to_owned();
    wal.push("-wal");
    [stamp(db), stamp(Path::new(&wal))]
}

/// 每晚算好的成績單（`fincial evaluate` 寫的）
pub const EVALUATION_FILE: &str = "evaluation.json";

#[derive(Serialize, Deserialize)]
struct Saved {
    /// 算的時候的資料（[`SqliteStorage::evaluation_stamp`]）
    data: Vec<String>,
    result: Vec<VersionEvaluation>,
}

/// 把算好的成績單存起來，網頁打開就有（2026-12-26 量到每天第一次開要等 16 秒、多佔約 200 MB 記憶體）
pub fn save(dir: &Path, store: &SqliteStorage, result: &[VersionEvaluation]) -> Result<()> {
    let file = dir.join(EVALUATION_FILE);
    let new = file.with_extension("json.new");
    std::fs::write(&new, serde_json::to_string(&Saved { data: store.evaluation_stamp(), result: result.to_vec() })?)?;
    std::fs::rename(&new, &file).with_context(|| format!("寫不進 {}", file.display()))
}

/// 存好的成績單；資料變了（例如每晚更新跑到一半）就不用
fn saved(db: &Path, store: &SqliteStorage) -> Option<Vec<VersionEvaluation>> {
    let s: Saved = serde_json::from_str(&std::fs::read_to_string(db.parent()?.join(EVALUATION_FILE)).ok()?).ok()?;
    (s.data == store.evaluation_stamp()).then_some(s.result)
}

/// 開啟資料庫檔案做評估（網頁版、桌面版用）。評估要讀 2012 年起的整個個股面板，一次約 2～4 秒
/// （資料庫不在記憶體裡時十幾秒），資料卻一天才更新一次：先用每晚存好的，沒有才算；資料庫檔案沒變就沿用上次的結果。
pub fn evaluate_db(db: &Path) -> Result<Vec<VersionEvaluation>> {
    type Last = Option<(PathBuf, [Option<(SystemTime, u64)>; 2], Vec<VersionEvaluation>)>;
    static LAST: Mutex<Last> = Mutex::new(None);
    let before = db_stamp(db);
    if before[0].is_some()
        && let Some((path, stamp, result)) = &*LAST.lock().unwrap_or_else(PoisonError::into_inner)
        && path == db
        && *stamp == before
    {
        return Ok(result.clone());
    }
    let store = SqliteStorage::open(db).with_context(|| format!("無法開啟資料庫 {}", db.display()))?;
    let result = match saved(db, &store) {
        Some(r) => r,
        None => {
            let r = evaluate(&store)?;
            crate::library::release_free_memory();
            r
        }
    };
    // 算的時候資料庫被改了（例如每晚更新正在寫入）就不記，下次重算
    if before[0].is_some() && db_stamp(db) == before {
        *LAST.lock().unwrap_or_else(PoisonError::into_inner) = Some((db.to_path_buf(), before, result.clone()));
    }
    Ok(result)
}

pub fn evaluate(store: &SqliteStorage) -> Result<Vec<VersionEvaluation>> {
    let versions = store.risk_prediction_versions()?;
    anyhow::ensure!(!versions.is_empty(), "risk_predictions 沒有資料：先執行 fincial risk");

    // 已實現的結果
    let market = crate::data::market_data(store)?;
    let future_vol = market.future_vol();
    let market_outcome: HashMap<NaiveDate, Outcome> =
        market.dates.iter().enumerate().map(|(i, d)| (*d, (future_vol[i], market.fwd_10[i]))).collect();
    let rows = store.stock_panel_columns(&train::stock_columns(), train::STOCK_START)?;
    let outcomes = train::stock_outcomes(&rows);
    let stock_outcome: HashMap<(NaiveDate, &str), Outcome> = rows
        .iter()
        .enumerate()
        .map(|(i, r)| ((r.date, r.stock_id.as_str()), (outcomes.future_vol[i], outcomes.extreme[i])))
        .collect();

    // 大盤「過去 20 天的波動」只有風險模型記（同一天每個版本都一樣）：照選擇權價格修正的那個版本拿同一天的來比
    let mut market_past: HashMap<NaiveDate, f64> = HashMap::new();
    for (version, _, _) in &versions {
        store.for_each_risk_prediction(version, "market", &mut |date, _, metric, value| {
            if metric == "past_vol_20" {
                market_past.insert(date, value);
            }
        })?;
    }

    let mut out = Vec::new();
    for (version, first, last) in versions {
        let mut m: BTreeMap<NaiveDate, MarketPred> = BTreeMap::new();
        store.for_each_risk_prediction(&version, "market", &mut |date, _, metric, value| {
            let e = m.entry(date).or_default();
            match metric {
                crate::marketvol::METRIC => {
                    e.pred_vol = Some(value);
                    e.past_vol = market_past.get(&date).copied();
                }
                "pred_vol_20" => e.pred_vol = Some(value),
                "past_vol_20" => e.past_vol = Some(value),
                "p_down5_10" => e.p_down = Some(value),
                "p_up3_10" => e.p_up = Some(value),
                _ => {}
            }
        })?;
        let market_eval = (!m.is_empty()).then(|| {
            let joined: Vec<(MarketPred, Option<f64>, Option<f64>)> =
                m.iter().map(|(d, p)| (*p, market_outcome.get(d).and_then(|o| o.0), market_outcome.get(d).and_then(|o| o.1))).collect();
            let vol_done: Vec<_> = joined.iter().filter_map(|(p, fv, _)| Some((p.pred_vol?, p.past_vol, (*fv)?))).collect();
            let tail_done: Vec<_> = joined.iter().filter_map(|(p, _, f10)| Some((*p, (*f10)?))).collect();
            let vol_rmse = (vol_done.len() >= MIN_MARKET_DAYS).then(|| {
                let model = mean(vol_done.iter().map(|(p, _, fv)| (p.ln() - fv.ln()).powi(2))).sqrt();
                let naive = mean(vol_done.iter().filter_map(|(_, past, fv)| Some(((*past)?.ln() - fv.ln()).powi(2)))).sqrt();
                (model, naive)
            });
            let tail_bss = (tail_done.len() >= MIN_MARKET_DAYS).then(|| {
                let up: Vec<_> = tail_done.iter().map(|(p, r)| (p.p_up, if *r > 0.03 { 1.0 } else { 0.0 })).collect();
                let down: Vec<_> = tail_done.iter().map(|(p, r)| (p.p_down, if *r < -0.05 { 1.0 } else { 0.0 })).collect();
                (bss(&up, UP_BASE), bss(&down, DOWN_BASE))
            });
            MarketEvaluation { days: m.len(), vol_realized_days: vol_done.len(), tail_realized_days: tail_done.len(), vol_rmse, tail_bss }
        });

        // 依日期、代號排序：加總的順序固定，每次算出完全相同的數字（網頁才能用「沒變」省下重傳）
        let mut s: BTreeMap<(NaiveDate, String), StockPred> = BTreeMap::new();
        let mut has_vol_60 = false;
        store.for_each_risk_prediction(&version, "stock", &mut |date, id, metric, value| {
            let e = s.entry((date, id.to_string())).or_default();
            match metric {
                // AI 核心的波動（ai-vol-v1，2026-12-15 起）和風險模型的 pred_vol_20 同一種東西，一起評估
                "pred_vol_20" | "ai_vol_20" => e.pred_vol = Some(value),
                "p_extreme_20" => e.p_extreme = Some(value),
                "vol_60" => {
                    e.vol_60 = Some(value);
                    has_vol_60 = true;
                }
                _ => {}
            }
        })?;
        let stock_eval = (!s.is_empty()).then(|| {
            // 已實現：未來 20 日波動有值
            let mut by_date: BTreeMap<NaiveDate, Vec<(StockPred, f64, Option<f64>)>> = BTreeMap::new();
            for ((date, id), p) in &s {
                if let Some(&(Some(fv), ext)) = stock_outcome.get(&(*date, id.as_str())) {
                    by_date.entry(*date).or_default().push((*p, fv, ext));
                }
            }
            let realized_rows: usize = by_date.values().map(Vec::len).sum();
            let (mut rank_corr, mut rank_corr_by_year, mut extreme_bss) = (None, Vec::new(), None);
            if by_date.len() >= MIN_STOCK_DATES {
                let daily: Vec<(NaiveDate, f64, f64)> = by_date
                    .iter()
                    .map(|(d, xs)| {
                        let model = spearman(&xs.iter().map(|(p, fv, _)| (p.pred_vol, Some(*fv))).collect::<Vec<_>>());
                        let naive = if has_vol_60 { spearman(&xs.iter().map(|(p, fv, _)| (p.vol_60, Some(*fv))).collect::<Vec<_>>()) } else { f64::NAN };
                        (*d, model, naive)
                    })
                    .collect();
                rank_corr = Some((nanmean(daily.iter().map(|x| x.1)), nanmean(daily.iter().map(|x| x.2))));
                let mut years: BTreeMap<i32, Vec<(f64, f64)>> = BTreeMap::new();
                for (d, a, b) in &daily {
                    years.entry(d.year()).or_default().push((*a, *b));
                }
                rank_corr_by_year = years
                    .into_iter()
                    .map(|(y, v)| (y, nanmean(v.iter().map(|x| x.0)), nanmean(v.iter().map(|x| x.1))))
                    .collect();
                let e: Vec<(Option<f64>, f64)> =
                    by_date.values().flatten().filter_map(|(p, _, ext)| Some((Some(p.p_extreme?), (*ext)?))).collect();
                // AI 核心（ai-vol-v1）只有波動，沒有暴漲暴跌的機會：沒有可評估的就不算
                extreme_bss = (!e.is_empty()).then(|| bss(&e, EXTREME_BASE));
            }
            StockEvaluation { rows: s.len(), realized_rows, rank_corr, rank_corr_by_year, extreme_bss }
        });

        out.push(VersionEvaluation { model_version: version, first, last, market: market_eval, stock: stock_eval });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_stamp_sees_wal_changes() {
        let dir = std::env::temp_dir().join(format!("fincial_eval_stamp_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("x.db");
        assert_eq!(db_stamp(&db), [None, None]);
        assert!(evaluate_db(&dir.join("沒有這個資料夾").join("x.db")).is_err());
        std::fs::write(&db, b"main").unwrap();
        let only_main = db_stamp(&db);
        assert!(only_main[0].is_some() && only_main[1].is_none());
        std::fs::write(dir.join("x.db-wal"), b"new rows").unwrap();
        let with_wal = db_stamp(&db);
        assert_ne!(with_wal, only_main);
        std::fs::write(dir.join("x.db-wal"), b"more new rows").unwrap();
        assert_ne!(db_stamp(&db), with_wal);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn saved_result_is_used_until_the_data_changes() {
        let dir = std::env::temp_dir().join(format!("fincial_eval_saved_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("x.db");
        let mut store = SqliteStorage::open(&db).unwrap();
        assert!(evaluate_db(&db).is_err(), "還沒有預測");
        let day = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let one = VersionEvaluation { model_version: "測試".into(), first: day, last: day, market: None, stock: None };
        save(&dir, &store, std::slice::from_ref(&one)).unwrap();
        assert_eq!(evaluate_db(&db).unwrap(), [one], "打開就有，不用重算");
        store.upsert_risk_predictions(&[fincial_core::RiskPrediction { date: day, scope: "market".into(), id: "TAIEX".into(), metric: "pred_vol_20".into(), value: 0.2, model_version: "新的".into() }]).unwrap();
        assert!(saved(&db, &store).is_none(), "資料變了");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn spearman_with_ties_and_missing() {
        // pandas：Series([1, 2, 2, 4]).corr(Series([10, 20, 30, 40]), method="spearman") = 0.9486832980505138
        let pairs = [(Some(1.0), Some(10.0)), (Some(2.0), Some(20.0)), (Some(2.0), Some(30.0)), (Some(4.0), Some(40.0)), (None, Some(5.0))];
        assert!((spearman(&pairs) - 0.948_683_298_050_513_8).abs() < 1e-12);
        assert!(spearman(&[(Some(1.0), Some(2.0))]).is_nan());
    }

    #[test]
    fn bss_skips_missing_predictions_in_numerator_only() {
        let rows = [(Some(1.0), 1.0), (None, 0.0), (Some(0.0), 0.0)];
        // 分子：(0 + 0) / 2 = 0；分母：((0.5−1)² + 0.5² + 0.5²) / 3 = 0.25 → BSS 1
        assert!((bss(&rows, 0.5) - 1.0).abs() < 1e-12);
    }
}

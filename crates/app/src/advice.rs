//! 操作建議：紙上交易各策略最新一次的名單（`fincial paper-trade`（crates/app/src/paper，原 `ml/paper_trade.py`）每天寫入資料庫旁的 `paper_trading.json`），
//! 加上股票名稱、最後收盤價與每口名目金額。
//!
//! 這裡只讀取與整理，不產生新的訊號；訊號的規則與歷史可行機率都在 Python 端（版本建立後不再修改）。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use fincial_storage::{SqliteStorage, Storage};
use serde::{Deserialize, Serialize};

use crate::{LastClose, last_close};

/// 股票期貨每口股數。
pub const SHARES_PER_LOT: f64 = 2000.0;
/// 紙上交易結果檔（與資料庫同一個目錄）。
pub const ADVICE_FILE: &str = "paper_trading.json";

#[derive(Debug, Clone, Serialize)]
pub struct Pick {
    pub stock_id: String,
    pub name: String,
    pub close: Option<LastClose>,
    /// 一口股票期貨的名目金額（收盤價 × 2,000）
    pub lot_value: Option<f64>,
    /// 口數（依資金計算的策略才有，例如 C3）
    pub lots: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PaperRecord {
    #[serde(rename = "已完成期數")]
    pub completed: u32,
    #[serde(rename = "持有中")]
    pub open: u32,
    #[serde(rename = "累計淨報酬")]
    pub cumulative: f64,
    #[serde(rename = "每期平均")]
    pub mean: Option<f64>,
    #[serde(rename = "可行機率")]
    pub feasibility: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StrategyAdvice {
    pub strategy: String,
    pub version: String,
    pub description: String,
    /// 建立前的歷史可行機率（只供參考）
    pub history_feasibility: Option<f64>,
    pub history_note: Option<String>,
    /// 同條件可行機率（2023 起、只用有股票期貨的股票、價差 1 跳動；ml/same_basis.py），各策略可直接比較
    pub same_basis_feasibility: Option<f64>,
    pub signal_date: NaiveDate,
    /// 預計出場（換股）日的開盤；以平日估計，遇假日會順延
    pub exit_date: NaiveDate,
    /// 部位是否仍在持有期間（出場日晚於資料日期）
    pub active: bool,
    pub long: Vec<Pick>,
    pub short: Vec<Pick>,
    /// 台指期部位（股票部位名目金額的倍數，正 = 做多）
    pub taifex: Option<f64>,
    /// 總名目金額（多空合計）：有口數時依口數，否則每檔各 1 口
    pub notional: f64,
    /// 每邊名目金額（依資金計算的策略才有）
    pub capital: Option<f64>,
    pub paper: Option<PaperRecord>,
    /// 紙上交易自動汰換（docs/preregistration/retirement_rule.md）
    pub retired: bool,
    pub retired_reason: Option<String>,
    /// 本期至今損益（尚未進場時沒有）
    pub open_pnl: Option<OpenPnl>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MarketDirection {
    pub date: Option<NaiveDate>,
    /// 使用的模型（回測中最好的一個）
    #[serde(default)]
    pub model: Option<String>,
    /// 上漲機率
    pub up: f64,
    /// 歷史上漲比例
    pub base: Option<f64>,
    /// 依預測進出場的歷史可行機率（全期與 2023 起的最小、最大）
    pub feasibility: (f64, f64),
}

/// 大盤兩週後大漲或大跌的機率（通過檢驗的才有：比歷史頻率準）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BigMove {
    pub date: NaiveDate,
    pub p: f64,
    /// 歷史頻率
    pub base: f64,
    /// 預測比歷史頻率準的可行機率
    pub feasibility: Option<f64>,
    /// 另一個比較基準下的可行機率（例如大跌：比固定 5% 準）
    #[serde(default)]
    pub feasibility_alt: Option<f64>,
    /// 歷史校準中最高一組的平均預測；預測超過它時表示超出驗證過的範圍
    #[serde(default)]
    pub calib_max: Option<f64>,
    /// 最高一組的實際發生比例
    #[serde(default)]
    pub calib_max_actual: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct StockDirection {
    pub stock_id: String,
    pub name: String,
    /// 做多：跑贏大盤的機率；做空：跑輸大盤的機率
    pub p: f64,
    /// 上漲的機率（絕對方向）
    pub p_up: Option<f64>,
    /// 預期一個月超額報酬（2023 起同機率組的平均；方向型名單才有）
    pub excess: Option<f64>,
    /// 5／10 個交易日的相對機率（通過檢驗才有；做空那邊為跑輸的機率）
    pub p5: Option<f64>,
    pub p10: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Direction {
    pub date: NaiveDate,
    /// 期間（交易日數，例如 "10"、"20"）→ 大盤方向
    pub market: BTreeMap<String, MarketDirection>,
    /// 兩週後漲超過 3%；漲超過 5%（大漲預警）；跌超過 5%（大跌預警）
    pub big_up: Option<BigMove>,
    pub big_up5: Option<BigMove>,
    pub big_down: Option<BigMove>,
    /// 個股名單用的策略（例如 C4）
    pub stock_strategy: Option<String>,
    /// 個股機率的期間（交易日數）
    pub stock_horizon: Option<u32>,
    /// 整組個股多空的可行機率（範圍：依模型版本而不同）
    pub stock_feasibility: Option<(f64, f64)>,
    /// 單檔機率的算法："model"（每檔各自的模型）或 "rank"（歷史同名次的命中率）
    pub stock_method: Option<String>,
    /// 平常（訓練期）跑贏大盤、上漲的比例；上漲模型的 AUC
    pub stock_base_beat: Option<f64>,
    pub stock_base_up: Option<f64>,
    pub stock_up_auc: Option<f64>,
    /// 上漲機率的校準（2023 起，依預測分 5 組：預測、實際）
    pub stock_up_calibration: Vec<(f64, f64)>,
    pub long: Vec<StockDirection>,
    pub short: Vec<StockDirection>,
    /// 方向型名單：整個選股範圍中跑贏大盤機率最高／最低的 10 檔
    pub model_long: Vec<StockDirection>,
    pub model_short: Vec<StockDirection>,
    pub model_pool: Option<u32>,
    /// 相對機率的比較基準名稱（例如「跑贏加權指數」）
    pub stock_relative_name: Option<String>,
    /// 5／10 日相對機率的平常比例（通過檢驗的期間才有）
    pub stock_short_base: BTreeMap<String, f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AdviceReport {
    pub as_of: Option<NaiveDate>,
    pub direction: Option<Direction>,
    pub strategies: Vec<StrategyAdvice>,
    /// 預測對帳（ml/prediction_ledger.py 的摘要，原樣交給前端）
    pub ledger: Option<serde_json::Value>,
}

#[derive(Deserialize)]
struct Meta {
    version: String,
    description: String,
    history_feasibility: Option<f64>,
    history_note: Option<String>,
    same_basis_feasibility: Option<f64>,
    #[serde(default)]
    retired: bool,
    #[serde(default)]
    retired_reason: Option<String>,
}

#[derive(Deserialize)]
struct Latest {
    signal_date: NaiveDate,
    exit_date: NaiveDate,
    long: Vec<String>,
    short: Vec<String>,
    taifex: Option<f64>,
    capital: Option<f64>,
    lots: Option<BTreeMap<String, u32>>,
    #[serde(default)]
    open_pnl: Option<OpenPnl>,
}

/// 目前這一期的至今損益（進場日開盤 → 最新收盤；價格報酬，不含股利與成本）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpenPnl {
    pub entry_date: NaiveDate,
    pub as_of: NaiveDate,
    pub days: u32,
    pub long: Option<f64>,
    pub short: Option<f64>,
    pub net: f64,
}

#[derive(Deserialize)]
struct StockProb {
    stock_id: String,
    p: f64,
    #[serde(default)]
    p_up: Option<f64>,
    #[serde(default)]
    excess: Option<f64>,
    #[serde(default)]
    p5: Option<f64>,
    #[serde(default)]
    p10: Option<f64>,
}

#[derive(Deserialize)]
struct StockSet {
    strategy: Option<String>,
    horizon: Option<u32>,
    feasibility: Option<(f64, f64)>,
    #[serde(default)]
    method: Option<String>,
    #[serde(default)]
    base_beat: Option<f64>,
    #[serde(default)]
    base_up: Option<f64>,
    #[serde(default)]
    up_auc: Option<f64>,
    #[serde(default)]
    up_calibration: Vec<(f64, f64)>,
    long: Vec<StockProb>,
    short: Vec<StockProb>,
    #[serde(default)]
    model_long: Vec<StockProb>,
    #[serde(default)]
    model_short: Vec<StockProb>,
    #[serde(default)]
    model_pool: Option<u32>,
    #[serde(default)]
    relative_name: Option<String>,
    #[serde(default)]
    short_base: BTreeMap<String, f64>,
}

#[derive(Deserialize)]
struct DirectionFile {
    date: NaiveDate,
    #[serde(default)]
    market: BTreeMap<String, MarketDirection>,
    big_up: Option<BigMove>,
    #[serde(default)]
    big_up5: Option<BigMove>,
    #[serde(default)]
    big_down: Option<BigMove>,
    stocks: Option<StockSet>,
}

#[derive(Deserialize)]
struct PaperFile {
    as_of: Option<NaiveDate>,
    direction: Option<DirectionFile>,
    #[serde(default)]
    strategies: BTreeMap<String, Meta>,
    #[serde(default)]
    latest: BTreeMap<String, Latest>,
    #[serde(default)]
    results: BTreeMap<String, PaperRecord>,
    #[serde(default)]
    ledger: Option<serde_json::Value>,
}

/// 讀取 `path`（`paper_trading.json`）整理成操作建議；檔案不存在時回傳空的報告。
/// 排序：歷史可行機率高的在前（相同時依策略名稱）。
pub fn advice(store: &SqliteStorage, path: &Path) -> Result<AdviceReport> {
    if !path.exists() {
        return Ok(AdviceReport { as_of: None, direction: None, strategies: Vec::new(), ledger: None });
    }
    let text =
        std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    let file: PaperFile =
        serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))?;
    let names: HashMap<String, String> = store
        .securities()?
        .into_iter()
        .map(|s| (s.stock_id, s.name))
        .collect();
    let as_of = file.as_of;
    let direction = file.direction.map(|d| {
        let named = |v: Vec<StockProb>| -> Vec<StockDirection> {
            v.into_iter()
                .map(|x| StockDirection { name: names.get(&x.stock_id).cloned().unwrap_or_default(), stock_id: x.stock_id, p: x.p, p_up: x.p_up, excess: x.excess, p5: x.p5, p10: x.p10 })
                .collect()
        };
        let mut dir = Direction {
            date: d.date,
            market: d.market,
            big_up: d.big_up,
            big_up5: d.big_up5,
            big_down: d.big_down,
            stock_strategy: None,
            stock_horizon: None,
            stock_feasibility: None,
            stock_method: None,
            stock_base_beat: None,
            stock_base_up: None,
            stock_up_auc: None,
            stock_up_calibration: Vec::new(),
            long: Vec::new(),
            short: Vec::new(),
            model_long: Vec::new(),
            model_short: Vec::new(),
            model_pool: None,
            stock_relative_name: None,
            stock_short_base: BTreeMap::new(),
        };
        if let Some(s) = d.stocks {
            dir.stock_strategy = s.strategy;
            dir.stock_horizon = s.horizon;
            dir.stock_feasibility = s.feasibility;
            dir.stock_method = s.method;
            dir.stock_base_beat = s.base_beat;
            dir.stock_base_up = s.base_up;
            dir.stock_up_auc = s.up_auc;
            dir.stock_up_calibration = s.up_calibration;
            dir.long = named(s.long);
            dir.short = named(s.short);
            dir.model_long = named(s.model_long);
            dir.model_short = named(s.model_short);
            dir.model_pool = s.model_pool;
            dir.stock_relative_name = s.relative_name;
            dir.stock_short_base = s.short_base;
        }
        dir
    });
    let mut out = Vec::new();
    for (strategy, latest) in file.latest {
        let Some(meta) = file.strategies.get(&strategy) else {
            continue;
        };
        let on = as_of.unwrap_or(latest.signal_date).max(latest.signal_date);
        let picks = |ids: &[String]| -> Result<Vec<Pick>> {
            ids.iter()
                .map(|id| {
                    let close = last_close(store, id, on)?;
                    Ok(Pick {
                        stock_id: id.clone(),
                        name: names.get(id).cloned().unwrap_or_default(),
                        lot_value: close.map(|c| c.price * SHARES_PER_LOT),
                        lots: latest.lots.as_ref().and_then(|l| l.get(id).copied()),
                        close,
                    })
                })
                .collect()
        };
        let long = picks(&latest.long)?;
        let short = picks(&latest.short)?;
        let notional = long.iter().chain(&short).filter_map(|p| p.lot_value.map(|v| v * f64::from(p.lots.unwrap_or(1)))).sum();
        out.push(StrategyAdvice {
            version: meta.version.clone(),
            description: meta.description.clone(),
            history_feasibility: meta.history_feasibility,
            history_note: meta.history_note.clone(),
            same_basis_feasibility: meta.same_basis_feasibility,
            retired: meta.retired,
            retired_reason: meta.retired_reason.clone(),
            signal_date: latest.signal_date,
            exit_date: latest.exit_date,
            active: as_of.is_none_or(|d| latest.exit_date > d),
            long,
            short,
            taifex: latest.taifex,
            notional,
            capital: latest.capital,
            paper: file.results.get(&strategy).cloned(),
            open_pnl: latest.open_pnl.clone(),
            strategy,
        });
    }
    // 同條件可行機率高的在前（沒有時用歷史可行機率），相同時依策略名稱
    let key = |s: &StrategyAdvice| s.same_basis_feasibility.or(s.history_feasibility).unwrap_or(0.0);
    out.sort_by(|a, b| key(b).total_cmp(&key(a)).then_with(|| a.strategy.cmp(&b.strategy)));
    Ok(AdviceReport { as_of, direction, strategies: out, ledger: file.ledger })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_empty_and_sorted_by_history() {
        let store = SqliteStorage::open_in_memory().unwrap();
        let none = advice(&store, Path::new("/不存在/paper_trading.json")).unwrap();
        assert!(none.strategies.is_empty() && none.as_of.is_none());

        let path = std::env::temp_dir().join(format!("fincial_advice_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"as_of": "2026-11-30",
                "strategies": {"A": {"version": "規則版", "description": "a", "history_feasibility": 0.62},
                               "C2": {"version": "v2", "description": "c", "history_feasibility": 0.98},
                               "B": {"version": "規則版", "description": "b"}},
                "latest": {"A": {"signal_date": "2026-11-27", "hold_days": 10, "exit_date": "2026-12-14", "long": ["2330"], "short": ["2317"], "taifex": null},
                           "B": {"signal_date": "2026-11-20", "hold_days": 5, "exit_date": "2026-11-28", "long": ["2330"], "short": [], "taifex": -1.0},
                           "C2": {"signal_date": "2026-11-30", "hold_days": 13, "exit_date": "2026-12-18", "long": [], "short": [], "taifex": 0.3},
                           "X": {"signal_date": "2026-11-30", "hold_days": 1, "exit_date": "2026-12-02", "long": [], "short": [], "taifex": null}},
                "results": {"A": {"已完成期數": 0, "持有中": 1, "累計淨報酬": 0.0, "每期平均": null, "可行機率": null}}}"#,
        )
        .unwrap();
        let r = advice(&store, &path).unwrap();
        assert!(r.direction.is_none());
        std::fs::remove_file(&path).ok();
        // 沒有說明的策略（X）略過；依歷史可行機率排序，沒有的排最後
        let order: Vec<&str> = r.strategies.iter().map(|s| s.strategy.as_str()).collect();
        assert_eq!(order, ["C2", "A", "B"]);
        assert!(r.strategies[0].active && r.strategies[1].active && !r.strategies[2].active);
        assert_eq!(r.strategies[0].taifex, Some(0.3));
        assert_eq!(r.strategies[1].paper.as_ref().map(|p| p.open), Some(1));
        assert!(r.strategies[1].long[0].close.is_none() && r.strategies[1].notional == 0.0);
        assert!(r.strategies[1].long[0].lots.is_none() && r.strategies[1].capital.is_none());
    }

    #[test]
    fn direction_section() {
        let store = SqliteStorage::open_in_memory().unwrap();
        let path = std::env::temp_dir().join(format!("fincial_direction_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"as_of": "2026-11-30",
                "direction": {"date": "2026-11-30",
                              "market": {"10": {"date": "2026-11-30", "model": "m", "up": 0.395, "base": 0.605, "feasibility": [0.0015, 0.151]}},
                              "big_up": {"date": "2026-11-30", "p": 0.62, "base": 0.215, "feasibility": 0.9755},
                              "stocks": {"strategy": "C4", "horizon": 10, "feasibility": [0.79, 0.98],
                                         "long": [{"stock_id": "2609", "p": 0.63}], "short": [{"stock_id": "2344", "p": 0.63}]}}}"#,
        )
        .unwrap();
        let r = advice(&store, &path).unwrap();
        std::fs::remove_file(&path).ok();
        let d = r.direction.unwrap();
        assert_eq!(d.market["10"].feasibility, (0.0015, 0.151));
        assert_eq!(d.market["10"].model.as_deref(), Some("m"));
        assert_eq!(d.big_up.as_ref().map(|b| (b.p, b.feasibility)), Some((0.62, Some(0.9755))));
        assert_eq!((d.stock_horizon, d.stock_feasibility), (Some(10), Some((0.79, 0.98))));
        assert_eq!(d.stock_strategy.as_deref(), Some("C4"));
        assert_eq!((d.long[0].stock_id.as_str(), d.short.len()), ("2609", 1));
        assert!(r.strategies.is_empty());
    }
}

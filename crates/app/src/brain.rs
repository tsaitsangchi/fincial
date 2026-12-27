//! 大腦（第一階段）：重讀系統所有的資料、整理成知識，再照問題的種類，用系統自己的數字回答。
//!
//! - 不用付費 AI、不編數字：每個數字都來自資料庫或頁面用的檔案，並標明有沒有歷史驗證（和頁面相同）。
//! - [`learn`]「重讀資料並學習」：掃過資料庫每個資料表、資料目錄裡每個 JSON 檔、實驗紀錄（docs/EXPERIMENTS.md），
//!   學會所有證券的名稱、每個實驗的結果、每個模型的訓練狀態和上線對帳，存進 [`BRAIN_FILE`]。
//!   每晚 `fincial daily` 最後執行；也可以手動 `fincial brain learn`。
//! - 預測模型的訓練不在這裡：風險模型、個股方向、大漲大跌、短期反彈和漲多拉回模型照原本驗證過的規則，每 30 天用全部歷史重訓
//!   （`fincial daily`）。大腦記下它們什麼時候訓練、資料到哪天、檢查有沒有通過；沒有驗證過的模型不能放上頁面，
//!   所以大腦不自己另外訓練預測模型。
//! - [`Brain::load`]＋[`Brain::ask`]：回答問題（網頁 POST /api/brain、桌面版 `brain` 指令、`fincial brain ask`）。
//!   問題的數字每次直接讀頁面用的檔案，所以和頁面一致。

mod about;
mod facts;
mod faq;
mod how;
mod legs;
mod review;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::{Datelike, Duration, NaiveDate, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::health::CONSISTENCY_FILE;
use crate::next5::NEXT5_FILE;
use crate::stockrank::live::RULE;
use crate::stockturn::airank;
use crate::{ADVICE_FILE, CHART_COMPARE_FILE, STATUS_FILE, STOCK_TURNING_FILE, TURNING_FILE, WARRANT_LIST_FILE, WARRANTS_FILE};

/// 大腦學到的知識（資料庫旁）。
pub const BRAIN_FILE: &str = "brain.json";
const LIVE_CALIBRATION_FILE: &str = "live_calibration.json";
const MODEL_HISTORY_FILE: &str = "model_history.json";
/// 個人設定（備份資料夾的路徑），不讀。
const SKIP_FILES: &[&str] = &[BRAIN_FILE, "live_backup.json"];
/// 大腦還不會回答、或有條件沒用上的問題（網頁版、桌面版記下的），見 [`record_unknown`]
pub const UNKNOWN_FILE: &str = "brain_unknown.jsonl";
const UNKNOWN_KEEP: usize = 500;
/// 風險模型：訓練資料超過 30 天就重訓（`fincial daily`）；Python 的模型：訓練日起 30 天（ml/model_history.py）。
const RETRAIN_DAYS: i64 = 30;
const VERIFIED: &str = "有歷史驗證";
const REFERENCE: &str = "僅供參考";
/// 一週內確認轉向的名單：機會 50% 以上（和「今日重點」相同）
const TURN_P: f64 = 0.5;
const ADVICE_NOTE: &str = "這是系統數字的整理，不是個人化的投資建議；要不要買賣、買多少，請自己決定。";
/// 燈號（2026-12-08 起只說接下來的機會；使用者要求「燈號不要表示過去的狀況，要說明未來發生的可能機率」，
/// docs/preregistration/future_lights.md）：七種，由紅到綠，資料裡就是畫面上的名稱（和頁面的 LIGHTS 相同）。
/// 紅色系＝上漲的機會比平常高、綠色系＝下跌的機會比平常高、灰＝差不多，深淺是差多少。大盤看之後 5 個交易日漲、跌超過 2% 的機會；
/// 個股看一個月（20 個交易日）後比現在高的機會；跟著大盤的 ETF 照大盤燈號（00632R 反過來）。
const LIGHTS: &[&str] = &["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
/// 和平常差多少（和頁面的 LIGHT_DEGREE 相同）
const LIGHT_DEGREE: &[(&str, &str)] = &[("深紅", "高很多"), ("紅", "高不少"), ("淺紅", "高一些"), ("淺綠", "高一些"), ("綠", "高不少"), ("深綠", "高很多")];
const CHANCE_NOTE: &str = "這是機會，不是買賣建議";
/// 問到虛線時先說一聲。2026-12-14 起的虛線是接下來的方向（使用者要求「股市預測改為使用虛線來表示個股未來的方向走勢」；
/// 頁面 app.js futureDash）：粗細就是一個月後上漲、下跌的機會，所以照虛線排就是照機會排。
/// 2026-12-15 起照最像的 200 張線圖之後 30 天的走勢畫（使用者「改直接拿最像的 200 張之後 30 天的走勢」「虛線也要照最像的走勢畫」）。
/// 2026-12-09 以前的虛線是這檔自己過去最像的一段（過去的走勢），使用者要求「不要再有未來資訊裡面包含過去資訊」後不用了
const DASH_NOW: &str = "虛線是接下來 30 個交易日的走勢（2026-12-15 起照最像的 200 張線圖之後的走勢畫）：紅色上漲虛線、綠色下跌虛線，\
                        線越粗，往那個方向的機會越高（一個月後上漲、下跌的機會，有歷史驗證），所以照虛線排就是照接下來的機會排；\
                        虛線的位置只當參考，不是目標價。";
/// 虛線畫到第幾個交易日（和頁面 app.js 的 DASH_DAY 相同）
const DASH_DAY: usize = 30;
/// 虛線的位置檢驗過的結果（docs/preregistration/stock_path_daily.md 的「不重新比對」）
const DASH_CHECK: &str = "2021 年起檢驗，實際有 48.8% 落在兩條虛線中間（應該是一半），但沒有比灰色範圍準";
/// 問題裡聽得懂的燈號說法；「紅燈」「紅、綠燈」「灰燈」另外看「燈」字前面的字（[`light_words`]）。
/// 不收「灰色」（「灰色範圍」是比較圖的風險範圍）
const LIGHT_WORDS: &[(&str, &str)] = &[("深紅", "深紅"), ("淺紅", "淺紅"), ("淡紅", "淺紅"), ("深綠", "深綠"), ("淺綠", "淺綠"), ("淡綠", "淺綠"), ("灰的", "灰")];
/// 2026-12-07 以前的燈號（說的是過去的趨勢，已經不用了）；問「紅燈」「綠燈」當成現在的「紅」「綠」
const OLD_LIGHTS: &[&str] = &["綠燈", "黃燈", "紅燈", "藍燈"];

// ---------------------------------------------------------------- 知識（brain.json）

/// 大腦從全部資料學到的知識。
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Knowledge {
    pub learned_at: String,
    pub seconds: f64,
    /// 最新交易日（加權指數最後一筆日 K）
    pub latest_day: Option<String>,
    pub tables: Vec<TableFact>,
    pub files: Vec<FileFact>,
    /// 所有證券（含 ETF、下市的不在內）
    pub stocks: Vec<StockName>,
    pub models: Vec<ModelFact>,
    pub ledger: Vec<LedgerFact>,
    pub experiments: Vec<Experiment>,
    /// 這次學到的事（白話）
    pub report: Vec<String>,
    /// 最近還不會回答的問題（新的在前、不重複）：用來加新的問法
    #[serde(default)]
    pub unknown: Vec<String>,
    /// 開發時讀的書（docs/BOOKS.md；只有自己的整理，沒有原文）
    #[serde(default)]
    pub books: Books,
    /// 風險模型預估的大盤漲跌幅度（一年；和「今日風險」分頁相同，有歷史驗證）：大盤的回答說「接下來一個月正常的漲跌幅度」用
    /// （2026-12-09 起不再照最近三個月算，使用者要求未來的資訊不放過去的資訊）
    #[serde(default)]
    pub market_vol: Option<MarketVol>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MarketVol {
    /// 加權指數的資料日期
    pub date: String,
    /// 預估的一年漲跌幅度（年化波動）
    pub pred_vol: f64,
    /// 照選擇權的價格修正過時，風險模型原本的數字
    #[serde(default)]
    pub model: Option<f64>,
    /// 這個範圍過去有多常對
    #[serde(default)]
    pub seen: Option<String>,
    /// 選擇權的價格（和頁面同一句）
    #[serde(default)]
    pub options: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Books {
    /// 讀書的日子（筆記標題括號裡的日期）
    pub date: Option<String>,
    /// 「一句話」
    pub summary: Vec<String>,
    /// 「怎麼讀的」第一點：讀了多少
    pub scope: String,
    /// 每本（或每組）書在這個系統的結果
    pub items: Vec<BookItem>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BookItem {
    pub title: String,
    pub results: Vec<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TableFact {
    pub name: String,
    pub label: String,
    pub rows: i64,
    pub first: Option<String>,
    pub last: Option<String>,
    pub stocks: Option<i64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FileFact {
    pub name: String,
    pub as_of: Option<String>,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct StockName {
    pub id: String,
    pub name: String,
    pub market: String,
    pub industry: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ModelFact {
    pub name: String,
    /// 訓練日（沒有紀錄時為 None）
    pub trained: Option<String>,
    /// 訓練資料的最後一天（風險模型）
    #[serde(default)]
    pub data_through: Option<String>,
    /// 檢查有沒有通過（沒有檢查紀錄時為 None）
    pub passed: Option<bool>,
    pub detail: String,
    /// 下次重訓的日子（約）
    pub next: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LedgerFact {
    pub kind: String,
    pub horizon: i64,
    pub total: i64,
    pub resolved: i64,
    pub resolved_p: Option<f64>,
    pub resolved_hit: Option<f64>,
    pub base: Option<f64>,
    pub first: String,
    /// 自動校正的狀態（data/live_calibration.json）
    pub calibration: Option<String>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Experiment {
    pub section: String,
    pub name: String,
    pub rule: String,
    pub result: String,
    /// 通過／沒通過／還沒做／描述
    pub verdict: String,
}

/// 重讀資料並學習：資料庫每個資料表、`dir` 裡每個 JSON 檔、`docs` 的實驗紀錄；結果寫入 `dir/brain.json`。
/// 資料庫只讀；大的資料表要掃整個表，全部約 1 分鐘。
pub fn learn(store: &SqliteStorage, dir: &Path, docs: Option<&Path>) -> Result<Knowledge> {
    let t0 = Instant::now();
    let mut k = Knowledge { learned_at: chrono::Local::now().format("%F %T").to_string(), ..Default::default() };

    // 1. 資料庫：每個資料表的筆數、日期範圍、股票檔數
    for t in store.table_overview()? {
        k.tables.push(TableFact { label: table_label(&t.name).to_string(), name: t.name, rows: t.rows, first: t.first, last: t.last, stocks: t.stocks });
    }
    let today = chrono::Local::now().date_naive();
    k.latest_day = store.last_close("TAIEX", today)?.map(|(d, _)| d.to_string());

    // 2. 所有證券的名稱（認得問題裡的股票）
    for s in store.securities()? {
        let market = match s.market.as_str() {
            "twse" => "上市",
            "tpex" => "上櫃",
            "emerging" => "興櫃",
            other => other,
        }
        .to_string();
        k.stocks.push(StockName { id: s.stock_id, name: s.name, market, industry: s.industries.into_iter().next() });
    }

    // 3. 資料目錄裡的每個 JSON 檔：資料日期
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("無法讀取 {}", dir.display()))? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if !name.ends_with(".json") || SKIP_FILES.contains(&name.as_str()) {
            continue;
        }
        let bytes = entry.metadata().map(|m| m.len()).unwrap_or(0);
        let as_of = read_json(&entry.path()).and_then(|v| {
            ["as_of", "date", "run_on", "trained_on", "run_at", "finished"]
                .iter()
                .find_map(|key| v.get(*key).and_then(Value::as_str).filter(|s| looks_like_date(s)).map(|s| s[..10].to_string()))
        });
        files.push(FileFact { name, as_of, bytes });
    }
    files.sort_by(|a, b| a.name.cmp(&b.name));
    k.files = files;

    // 4. 模型的訓練狀態
    k.models = models(store, dir)?;

    // 5. 預測對帳
    let cal = read_json(&dir.join(LIVE_CALIBRATION_FILE));
    for p in store.prediction_overview()? {
        let calibration = cal.as_ref().and_then(|c| c["kinds"][&p.kind]["text"].as_str()).map(String::from);
        k.ledger.push(LedgerFact {
            kind: p.kind,
            horizon: p.horizon,
            total: p.total,
            resolved: p.resolved,
            resolved_p: p.resolved_p,
            resolved_hit: p.resolved_hit,
            base: p.base,
            first: p.first,
            calibration,
        });
    }

    // 6. 實驗紀錄
    if let Some(text) = docs.and_then(|d| std::fs::read_to_string(d.join("EXPERIMENTS.md")).ok()) {
        k.experiments = parse_experiments(&text);
    }

    // 6b. 風險模型預估的大盤漲跌幅度（沒有模型或資料時略過）
    k.market_vol = crate::risk::latest_risk(store).ok().map(|r| MarketVol { date: r.market_date.to_string(), pred_vol: r.market.pred_vol, model: r.model_vol, seen: r.market_seen, options: r.market_options });

    // 7. 讀書筆記
    if let Some(text) = docs.and_then(|d| std::fs::read_to_string(d.join("BOOKS.md")).ok()) {
        k.books = parse_books(&text);
    }

    // 8. 還不會回答的問題（網頁版、桌面版記下的）
    k.unknown = recent_unknown(dir, 10);

    k.report = report(&k);
    k.seconds = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    let path = dir.join(BRAIN_FILE);
    std::fs::write(&path, serde_json::to_vec(&k)?).with_context(|| format!("無法寫入 {}", path.display()))?;
    Ok(k)
}

fn models(store: &SqliteStorage, dir: &Path) -> Result<Vec<ModelFact>> {
    let mut out = Vec::new();
    let rows = store.risk_models(None)?;
    if let Some(latest) = rows.iter().max_by(|a, b| (a.trained_through, &a.model_version).cmp(&(b.trained_through, &b.model_version))) {
        let n = rows.iter().filter(|m| m.model_version == latest.model_version).count();
        out.push(ModelFact {
            name: "風險模型（大盤波動、極端行情、個股波動、極端漲跌）".into(),
            trained: None,
            data_through: Some(latest.trained_through.to_string()),
            passed: None,
            detail: format!("版本 {}，共 {n} 個模型，訓練資料到 {}", latest.model_version, latest.trained_through),
            next: Some((latest.trained_through + Duration::days(RETRAIN_DAYS + 1)).to_string()),
        });
    }
    if let Some(h) = read_json(&dir.join(MODEL_HISTORY_FILE)) {
        for (name, list) in h.as_object().into_iter().flatten() {
            let Some(last) = list.as_array().and_then(|a| a.last()) else { continue };
            let date = last["date"].as_str().filter(|s| looks_like_date(s)).map(|s| s[..10].to_string());
            let mut detail = Vec::new();
            if let Some(f) = num(&last["可行機率"]) {
                detail.push(format!("可行機率 {}", pct(f)));
            }
            if let Some(a) = num(&last["AUC"]) {
                detail.push(format!("AUC {a:.3}"));
            }
            if let Some(n) = last["期數"].as_i64().or_else(|| last["檢驗筆數"].as_i64()) {
                detail.push(format!("檢驗 {n} 期"));
            }
            let next = date
                .as_deref()
                .and_then(|d| NaiveDate::parse_from_str(d, "%Y-%m-%d").ok())
                .map(|d| (d + Duration::days(RETRAIN_DAYS)).to_string());
            out.push(ModelFact { name: name.clone(), trained: date, data_through: None, passed: last["passed"].as_bool(), detail: detail.join("、"), next });
        }
    }
    Ok(out)
}

/// 「2026-12-02 訓練」或「訓練資料到 2026-11-26」
fn trained_text(m: &ModelFact) -> String {
    match (&m.trained, &m.data_through) {
        (Some(d), _) => format!("{d} 訓練"),
        (None, Some(d)) => format!("訓練資料到 {d}"),
        _ => "沒有訓練紀錄".into(),
    }
}

fn report(k: &Knowledge) -> Vec<String> {
    let mut out = Vec::new();
    let rows: i64 = k.tables.iter().map(|t| t.rows).sum();
    let bars = k.tables.iter().find(|t| t.name == "daily_bars");
    out.push(format!(
        "重讀資料庫：{} 個資料表、共 {} 筆{}。",
        k.tables.len(),
        thousands(rows),
        match (bars.and_then(|b| b.first.as_deref()), k.latest_day.as_deref()) {
            (Some(f), Some(l)) => format!("；股價從 {} 年到 {l}", &f[..4.min(f.len())]),
            _ => String::new(),
        }
    ));
    let page_dates: BTreeMap<&str, &str> =
        k.files.iter().filter(|f| PAGE_FILES.contains(&f.name.as_str())).filter_map(|f| Some((f.name.as_str(), f.as_of.as_deref()?))).collect();
    let newest = page_dates.values().max().copied();
    let stale: Vec<&str> = page_dates.iter().filter(|(_, d)| Some(**d) != newest).map(|(n, _)| page_name(n)).collect();
    out.push(format!(
        "讀了資料目錄裡 {} 個檔案{}{}。",
        k.files.len(),
        newest.map(|d| format!("；頁面用的資料是 {d} 的")).unwrap_or_default(),
        if stale.is_empty() { String::new() } else { format!("（不是最新的：{}）", stale.join("、")) }
    ));
    let count = |m: &str| k.stocks.iter().filter(|s| s.market == m).count();
    out.push(format!(
        "認得 {} 檔證券的名稱和代號（上市 {}、上櫃 {}、興櫃 {}）。",
        thousands(k.stocks.len() as i64),
        count("上市"),
        count("上櫃"),
        count("興櫃")
    ));
    if !k.experiments.is_empty() {
        let n = |v: &str| k.experiments.iter().filter(|e| e.verdict == v).count();
        out.push(format!(
            "記下實驗紀錄 {} 項：通過 {}、沒通過 {}、還沒做 {}、其他 {}。",
            k.experiments.len(),
            n("通過"),
            n("沒通過"),
            n("還沒做"),
            n("描述")
        ));
    }
    for m in &k.models {
        out.push(format!(
            "模型「{}」：{}{}{}。",
            m.name,
            trained_text(m),
            match m.passed {
                Some(true) => "，檢查通過",
                Some(false) => "，檢查沒有通過，頁面不用它",
                None => "",
            },
            m.next.as_deref().map(|d| format!("；約 {d} 再用全部資料重訓")).unwrap_or_default()
        ));
    }
    let total: i64 = k.ledger.iter().map(|l| l.total).sum();
    let resolved: i64 = k.ledger.iter().map(|l| l.resolved).sum();
    if total > 0 {
        out.push(format!("預測對帳：{} 種預測、記了 {} 筆，已到期 {} 筆。", k.ledger.len(), thousands(total), thousands(resolved)));
    }
    if let Some(first) = k.unknown.first() {
        out.push(format!("最近有 {} 個問題還不會回答或只答了一部分（最新的是「{first}」），會拿來加新的問法。", k.unknown.len()));
    }
    out
}

/// 頁面直接用的檔案（看資料是不是最新的）
const PAGE_FILES: &[&str] = &[STOCK_TURNING_FILE, CHART_COMPARE_FILE, TURNING_FILE, NEXT5_FILE, ADVICE_FILE, WARRANTS_FILE, CONSISTENCY_FILE];

fn page_name(file: &str) -> &'static str {
    match file {
        STOCK_TURNING_FILE => "個股燈號",
        CHART_COMPARE_FILE => "比較圖",
        TURNING_FILE => "大盤燈號",
        NEXT5_FILE => "大盤 5 天機會",
        ADVICE_FILE => "操作建議",
        WARRANTS_FILE => "權證",
        CONSISTENCY_FILE => "一致性檢查",
        _ => "其他",
    }
}

fn table_label(name: &str) -> &'static str {
    match name {
        "daily_bars" => "日 K（股價）",
        "dividend_events" => "除權息",
        "corporate_actions" => "減資、分割",
        "delistings" => "下市",
        "securities" => "證券基本資料",
        "security_industries" => "產業分類",
        "market_series" => "大盤與國際資料",
        "feature_values" => "大盤特徵",
        "feature_sets" => "特徵組合",
        "labels" => "大盤標籤",
        "stock_panel" => "個股面板",
        "stock_institutional" => "法人買賣",
        "stock_margin" => "融資融券",
        "stock_shareholding" => "外資持股",
        "stock_valuation" => "本益比、股價淨值比",
        "stock_series" => "財報、借券等",
        "monthly_revenue" => "月營收",
        "universe" => "選股範圍",
        "risk_models" => "風險模型",
        "risk_predictions" => "風險預測",
        "prediction_log" => "預測對帳",
        "light_log" => "燈號紀錄",
        "stock_rank_log" => "核心 AI 的名單紀錄",
        "stock_rank_shadow_log" => "以前的名單（約 100 檔裡挑）的紀錄",
        "stock_rank_think_log" => "加上核心 AI 自己寫的公式的名次紀錄",
        "stock_rank_core_log" => "只用原本的核心 AI 的名次紀錄",
        "list_range" => "名單範圍（成交金額前 300 名）",
        "market_light_log" => "大盤燈號 30 天的紀錄",
        "live_review_snapshots" => "實際結果檢討",
        "paper_lots" | "paper_signals" | "paper_status" | "paper_strategies" => "紙上交易",
        "warrant_paper" | "warrant_dir_paper" => "權證紙上交易",
        "warrant_quotes" => "權證價格",
        "watchlist" => "自選清單",
        "sync_log" => "同步紀錄",
        _ => "其他",
    }
}

/// 讀 docs/EXPERIMENTS.md 的表格：有「結果」欄的每一列是一個實驗。
pub fn parse_experiments(md: &str) -> Vec<Experiment> {
    let mut out = Vec::new();
    let mut section = String::new();
    let mut header: Vec<String> = Vec::new();
    for line in md.lines() {
        let line = line.trim();
        if let Some(h) = line.strip_prefix("## ") {
            section = clean(h);
            header.clear();
            continue;
        }
        if !line.starts_with('|') {
            header.clear();
            continue;
        }
        let cells = split_row(line);
        if cells.iter().all(|c| !c.is_empty() && c.chars().all(|ch| matches!(ch, '-' | ':' | ' '))) {
            continue;
        }
        if header.is_empty() {
            header = cells.iter().map(|c| clean(c)).collect();
            continue;
        }
        let Some(ri) = header.iter().position(|h| h == "結果") else { continue };
        let rule_i = header.iter().position(|h| matches!(h.as_str(), "規則" | "假設" | "做法"));
        let cell = |i: usize| cells.get(i).map(|c| clean(c)).unwrap_or_default();
        let result = cell(ri);
        let name = cell(0);
        if name.is_empty() || result.is_empty() {
            continue;
        }
        out.push(Experiment { section: section.clone(), name, rule: rule_i.map(cell).unwrap_or_default(), verdict: verdict(&result).into(), result });
    }
    out
}

/// 讀 docs/BOOKS.md：標題的日期、「一句話」、「怎麼讀的」第一點、「每本書」各段的「結果」。
/// 子項目接在上一點後面；「（見…）」這類指向筆記其他段落的話拿掉。
pub fn parse_books(md: &str) -> Books {
    let mut b = Books::default();
    let mut part = "";
    let (mut scope_done, mut in_results) = (false, false);
    for line in md.lines().map(str::trim_end) {
        let t = line.trim_start();
        if let Some(h) = line.strip_prefix("# ") {
            b.date = h.rsplit_once('（').and_then(|(_, r)| r.strip_suffix('）')).filter(|s| looks_like_date(s)).map(String::from);
            continue;
        }
        if line.starts_with("## ") {
            part = if line.contains("怎麼讀") {
                "scope"
            } else if line.contains("每本書") {
                "items"
            } else {
                ""
            };
            in_results = false;
            continue;
        }
        if line == "**一句話**" {
            part = "summary";
            continue;
        }
        let top = line.strip_prefix("- ").map(|x| drop_see(&clean(x)));
        let sub = (top.is_none() && line.starts_with(' ')).then(|| t.strip_prefix("- ").unwrap_or(t)).map(|x| drop_see(&clean(x)));
        match part {
            "summary" => match (top, sub) {
                (Some(x), _) => b.summary.push(x),
                (None, Some(x)) => b.summary.last_mut().into_iter().for_each(|s| s.push_str(&x)),
                _ => {}
            },
            "scope" if !scope_done => match (top, sub) {
                (Some(x), _) if b.scope.is_empty() => b.scope = x,
                (Some(_), _) => scope_done = true,
                (None, Some(x)) if !b.scope.is_empty() => b.scope.push_str(&x),
                _ => {}
            },
            "items" => {
                if t.starts_with("**《") {
                    b.items.push(BookItem { title: clean(t.trim_matches('*')), results: Vec::new() });
                    in_results = false;
                } else if t.starts_with('#') {
                    in_results = false;
                } else if let Some(x) = top {
                    in_results = x.starts_with("結果");
                    let first = x.split_once('：').map(|(_, rest)| rest.to_string()).filter(|r| in_results && !r.is_empty());
                    b.items.last_mut().zip(first).into_iter().for_each(|(it, r)| it.results.push(r));
                } else if let Some(x) = sub.filter(|_| in_results && t.starts_with("- ")) {
                    b.items.last_mut().into_iter().for_each(|it| it.results.push(x.clone()));
                }
            }
            _ => {}
        }
    }
    b
}

/// 拿掉「（見「書的規則檢驗」）」「（今天的檢驗，見下面）」這類指向筆記其他段落的括號。
fn drop_see(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('（') {
        let Some(end) = rest[i..].find('）').map(|j| i + j + '）'.len_utf8()) else { break };
        out.push_str(&rest[..i]);
        if !rest[i..end].contains('見') {
            out.push_str(&rest[i..end]);
        }
        rest = &rest[end..];
    }
    out.push_str(rest);
    out
}

fn verdict(result: &str) -> &'static str {
    if result.contains('❌') {
        "沒通過"
    } else if result.contains('✅') {
        "通過"
    } else if result.starts_with("待") {
        "還沒做"
    } else {
        "描述"
    }
}

/// 表格的一列切成格子（`\|` 不算分隔）。
fn split_row(line: &str) -> Vec<String> {
    let inner = line.trim().trim_start_matches('|');
    let inner = inner.strip_suffix('|').unwrap_or(inner);
    let mut cells = vec![String::new()];
    let mut chars = inner.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '\\' if chars.peek() == Some(&'|') => {
                cells.last_mut().unwrap().push('|');
                chars.next();
            }
            '|' => cells.push(String::new()),
            c => cells.last_mut().unwrap().push(c),
        }
    }
    cells.into_iter().map(|c| c.trim().to_string()).collect()
}

/// 去掉 Markdown 記號：**粗體**、`程式`、[文字](連結) → 文字。
fn clean(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('[') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        match after.find("](").and_then(|j| after[j..].find(')').map(|k| (j, j + k))) {
            Some((j, end)) => {
                out.push_str(&after[..j]);
                rest = &after[end + 1..];
            }
            None => {
                out.push('[');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out.replace("**", "").replace('`', "").replace("<br>", " ").trim().to_string()
}

// ---------------------------------------------------------------- 回答

/// 問題的上下文：上一題講到的股票（「它」「這檔」指的是它）。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BrainCtx {
    #[serde(default)]
    pub stock: Option<String>,
}

/// 大腦的回答：一句話＋幾段事實；每個數字標明「有歷史驗證」或「僅供參考」（空白表示是資料，不是預測）。
#[derive(Debug, Clone, Serialize)]
pub struct BrainReply {
    /// 問題的種類：stock、compare、market、lights、list、rank、turn、todo（今天要做的事）、accuracy、health、learned、experiments、glossary、help、unknown
    pub kind: String,
    pub headline: String,
    pub sections: Vec<Section>,
    /// 可以接著問的問題
    pub suggestions: Vec<String>,
    pub ctx: BrainCtx,
    /// 數字的資料日期
    pub as_of: Option<String>,
    pub note: Option<String>,
    /// 問題裡有、但這個回答沒有用上的條件（例如「紅燈」）；網頁版、桌面版會把這題記下來，之後加新的問法
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub missed: Vec<String>,
    /// 這個回答用上的條件（[`SLOT_LIGHT`] 等），用來算 `missed`
    #[serde(skip)]
    used: Vec<&'static str>,
    /// 書庫回答用到的段落（網頁版、桌面版的「有幫助／不是我要的」回饋用）
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub refs: Vec<BookRef>,
}

/// 書庫裡的一段：哪本書（書庫代號）的第幾段
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BookRef {
    pub book: String,
    pub passage: u32,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Section {
    pub title: String,
    pub facts: Vec<Fact>,
    pub lines: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Fact {
    pub label: String,
    pub value: String,
    /// 有歷史驗證／僅供參考／空白
    pub check: String,
}

impl BrainReply {
    fn new(kind: &str, headline: impl Into<String>) -> Self {
        Self {
            kind: kind.into(),
            headline: headline.into(),
            sections: Vec::new(),
            suggestions: Vec::new(),
            ctx: BrainCtx::default(),
            as_of: None,
            note: None,
            missed: Vec::new(),
            used: Vec::new(),
            refs: Vec::new(),
        }
    }
    /// 記下這個回答用上了哪種條件（`yes` 是 false 時不記）
    fn uses(mut self, slot: &'static str, yes: bool) -> Self {
        if yes && !self.used.contains(&slot) {
            self.used.push(slot);
        }
        self
    }
    fn section(mut self, s: Section) -> Self {
        if !s.facts.is_empty() || !s.lines.is_empty() {
            self.sections.push(s);
        }
        self
    }
    fn suggest<S: AsRef<str>>(mut self, items: &[S]) -> Self {
        for s in items {
            if !self.suggestions.iter().any(|x| x == s.as_ref()) {
                self.suggestions.push(s.as_ref().to_string());
            }
        }
        self
    }
}

impl Section {
    fn new(title: impl Into<String>) -> Self {
        Self { title: title.into(), ..Default::default() }
    }
    fn fact(mut self, label: impl Into<String>, value: impl Into<String>, check: &str) -> Self {
        self.facts.push(Fact { label: label.into(), value: value.into(), check: check.into() });
        self
    }
    fn line(mut self, l: impl Into<String>) -> Self {
        self.lines.push(l.into());
        self
    }
}

/// 回答問題用的資料：學到的知識＋頁面用的檔案（每次重新讀，和頁面一致）。
pub struct Brain {
    k: Knowledge,
    st: Value,
    cc: Value,
    tp: Value,
    pt: Value,
    wt: Value,
    cs: Value,
    ds: Value,
    lc: Value,
    /// 大盤之後 5 個交易日的三個機會（Rust 每晚算的 market_next5.json）
    n5: Value,
    /// 今天要做的事（每晚算的 plan.json）
    plan: Option<crate::plan::Plan>,
    /// (名稱, 代號, 是否在頁面上)，長的名稱在前
    names: Vec<(String, String, bool)>,
    ids: HashSet<String>,
    /// 資料目錄（書庫、閉環學到的換個說法）；測試用的大腦沒有
    dir: Option<PathBuf>,
}

impl Brain {
    /// 讀 `dir` 裡的知識和頁面檔案；缺少或格式錯誤的檔案當成沒有。
    pub fn load(dir: &Path) -> Self {
        let read = |f: &str| read_json(&dir.join(f)).unwrap_or(Value::Null);
        let k: Knowledge = read_json(&dir.join(BRAIN_FILE)).and_then(|v| serde_json::from_value(v).ok()).unwrap_or_default();
        let mut b = Self::from_parts(
            k,
            read(STOCK_TURNING_FILE),
            read(CHART_COMPARE_FILE),
            read(TURNING_FILE),
            read(ADVICE_FILE),
            read(WARRANTS_FILE),
            read(CONSISTENCY_FILE),
            read(STATUS_FILE),
            read(LIVE_CALIBRATION_FILE),
            read(NEXT5_FILE),
        );
        b.dir = Some(dir.to_path_buf());
        b.plan = crate::plan::Plan::read(dir).unwrap_or_else(|e| {
            eprintln!("今天要做的事讀不到，照沒有清單回答：{e:#}");
            None
        });
        b
    }

    #[allow(clippy::too_many_arguments)]
    fn from_parts(k: Knowledge, st: Value, cc: Value, tp: Value, pt: Value, wt: Value, cs: Value, ds: Value, lc: Value, n5: Value) -> Self {
        let mut names = Vec::new();
        let mut ids = HashSet::new();
        for x in page_stocks(&st) {
            if let (Some(id), Some(name)) = (x["stock_id"].as_str(), x["name"].as_str()) {
                ids.insert(id.to_string());
                for n in name_variants(name) {
                    names.push((n, id.to_string(), true));
                }
            }
        }
        for s in &k.stocks {
            ids.insert(s.id.clone());
            for n in name_variants(&s.name) {
                names.push((n, s.id.clone(), false));
            }
        }
        names.sort_by(|a, b| b.0.chars().count().cmp(&a.0.chars().count()).then(b.2.cmp(&a.2)));
        Self { k, st, cc, tp, pt, wt, cs, ds, lc, n5, plan: None, names, ids, dir: None }
    }

    pub fn knowledge(&self) -> &Knowledge {
        &self.k
    }

    /// 回答一個問題。
    pub fn ask(&self, question: &str, ctx: &BrainCtx) -> BrainReply {
        // 貼了 Rust 程式：網頁版接著在沙盒裡檢查（用原樣的問題判斷：正規化會把英文字母改成大寫）。貼程式又要改寫時也先檢查
        if crate::coder::check::has_rust_code(question) {
            return self.code_check_request(question);
        }
        // 以前問不到、換個說法問到了的：照那時改問的說法回答（書庫的閉環學到的，docs/preregistration/reading_loop.md 第 5 節）
        let rephrased = self.rephrase(question);
        let question = rephrased.as_deref().unwrap_or(question);
        let (q, old_dash) = dash_words(&normalize(question));
        let mut r = self.route(&q, ctx);
        if let Some(to) = &rephrased {
            r.sections.insert(0, Section::new("").line(format!("這個問法之前問不到，你那時改問「{to}」；這次照那個問法回答。")));
        }
        // 排行、名單問到的燈號、權證、天數沒有用上：說清楚，不假裝回答了（網頁版、桌面版會把這題記下來）
        if CHECKED_KINDS.contains(&r.kind.as_str()) && !r.sections.is_empty() {
            r.missed = conditions(&q).into_iter().filter(|(slot, _)| !r.used.contains(slot)).map(|(_, text)| text).collect();
            if !r.missed.is_empty() {
                let parts: String = r.missed.iter().map(|m| format!("「{m}」")).collect();
                let it = if r.missed.len() > 1 { "這些條件" } else { "這個條件" };
                r.sections.insert(0, Section::new("").line(format!("這題的{parts}我還不會一起用，下面的回答沒有照{it}挑。這個問法會記下來，之後拿來加新的問法。")));
            }
        }
        // 用以前的燈號（紅燈、黃燈）問的：先說一聲（名詞解釋自己會說）
        let old = light_words(&q).1;
        if !old.is_empty() && r.kind != "glossary" {
            r.sections.insert(0, Section::new("").line(old_name_note(&old)));
        }
        if !old_dash.is_empty() && r.kind != "glossary" {
            r.sections.insert(0, Section::new("").line(old_dash_note(&old_dash)));
        }
        if has_any(&q, ADVICE_WORDS) && r.note.is_none() {
            r.note = Some(ADVICE_NOTE.into());
        }
        if r.as_of.is_none() {
            r.as_of = self.st["as_of"].as_str().or_else(|| self.tp["as_of"].as_str()).map(String::from);
        }
        r
    }

    fn route(&self, q: &str, ctx: &BrainCtx) -> BrainReply {
        if q.trim().is_empty() {
            return self.help();
        }
        // 「用 Rust 寫…」「寫一個函式…」：交給本機模型寫（要在找股票之前：「寫一個算 2330 移動平均的函式」是要程式）
        if is_code_request(q) {
            return self.code_request(q);
        }
        // 「047194 可以買嗎」「愛普凱基66購05 買不到」：單子上寫的權證代號、名稱（要在找股票之前：名稱裡有股票名稱）
        if let Some(r) = self.one_leg(q) {
            return r;
        }
        // 「名單贏得過 0050 嗎」「買 0050 就好嗎」：0050 本身也是一檔，要在找股票之前
        if let Some(r) = self.versus_fund(q) {
            return r;
        }
        let ids = self.find_stocks(q);
        match ids.len() {
            0 => {}
            1 => return self.stock(&ids[0], q),
            _ => return self.holdings(&ids, q).unwrap_or_else(|| self.compare(&ids)),
        }
        if has_any(q, PRONOUNS)
            && let Some(s) = &ctx.stock
        {
            return self.stock(s, q);
        }
        // 「比特幣會漲嗎」：不是台股的照實說沒有算；「明天有開盤嗎」「過年休到什麼時候」
        if let Some(r) = self.other_market(q).or_else(|| self.open_days(q, crate::plan::now())) {
            return r;
        }
        // 「今天漲最多的股票」「本益比最低的」「半導體股有哪些」「100 元以下的」「大盤今天漲多少」「美股昨天怎樣」：已經發生的事實
        if let Some(r) = self.facts(q) {
            return r;
        }
        // 「名單是怎麼挑的」「紅燈可以買嗎」「去年照這樣做會賺多少」「當沖可以做嗎」「資料從哪裡來」（要在核心 AI、書庫、更新之前）
        if let Some(r) = self.about(q) {
            return r;
        }
        // 「股市預測怎麼自己進化」「核心 AI 自己寫的公式」：股市預測那一邊每晚自己再進化（要在書庫之前）
        if has_any(q, THINK_WORDS) || (has_any(q, THINK_SUBJECTS) && has_any(q, THINK_ASKS)) {
            return self.think_status();
        }
        // 「書庫」「AI 核心」「閉環」：書庫和閉環的狀態（要在「書」之前）；「核心 AI 的名單」「核心 AI 看好哪些」問的是股票名單
        if has_any(q, LIBRARY_WORDS) && !has_any(q, &["名單", "排名", "看好", "做多", "做空"]) {
            return self.library_status();
        }
        // 「你有讀理財書嗎」「讀了多少書」：先講數字（開發時讀的、書庫裡系統自己讀的）；問書的內容的，從書庫找
        // （要在「學了什麼」「你會什麼」之前）
        if has_any(q, BOOK_WORDS) {
            if !has_any(q, BOOK_META_WORDS)
                && let Some(r) = self.library_reply(q)
            {
                return r;
            }
            return self.books();
        }
        // 「什麼時候賣」「要不要停損」「可以只買一檔嗎」：操作的常見問題（要在「更新」「準不準」和書庫之前）
        if let Some(r) = self.faq(q) {
            return r;
        }
        if has_any(q, HELP_WORDS) {
            return self.help();
        }
        if has_any(q, LEARN_WORDS) {
            return self.learned();
        }
        if has_any(q, HEALTH_WORDS) {
            return self.health();
        }
        // 「12/17 不是漲嗎，為什麼是綠燈」：大盤那一天自己的漲跌、當晚說的、5 天後的答案（使用者 2026-12-22 連問了四天）
        if let Some(r) = self.market_days(q) {
            return r;
        }
        if has_any(q, ACCURACY_WORDS) {
            return self.accuracy();
        }
        // 「為什麼都沒有綠燈」「今天有幾檔紅燈」：各燈號的檔數和怎麼定的（使用者 2026-12-22 問過）
        if q.contains('燈') && has_any(q, LIGHT_COUNT_WORDS) && !asks_warrant(q) && !has_any(q, &["名單", "做多", "做空", "看好"]) {
            return self.light_counts();
        }
        let term = glossary_term(q);
        if let Some(t) = term
            && has_any(q, MEANING_WORDS)
        {
            return glossary(t);
        }
        if has_any(q, EXPERIMENT_WORDS) {
            let hits = self.search_experiments(q);
            if !hits.is_empty() {
                return self.experiments(&hits);
            }
        }
        // 「權證買不到怎麼辦」，和「今天可以怎麼做」「我有 10 萬元怎麼買」：今天要做的事（和「操作建議」分頁同一張清單）
        if let Some(r) = self.cannot_buy(q).or_else(|| self.today(q)) {
            return r;
        }
        let warrant = asks_warrant(q);
        let list_words = ["名單", "做多", "做空", "看好", "看空", "操作建議", "推薦"];
        // 「15 天下跌前 10 名」「哪些股票會跌」：一群股票照接下來的機會排（2026-12-09 起不照以前的虛線：那是過去的例子，
        // 使用者要求未來的資訊不放過去的資訊；2026-12-14 起的虛線粗細就是接下來的機會）；可以加燈號條件、附上每檔的權證
        // （「15天內下跌top 10個股 又是紅燈對應的權證」）。問名單、做多做空、權證組合的照舊；
        // 只問「下跌的認售權證前 10 名」（沒有天數、機會、虛線）的回名單。
        if let Some(up) = trend_of(q)
            && is_listish(q)
            && !has_any(q, TURN_WORDS)
            && !has_any(q, &list_words)
            && !has_any(q, PAIR_WORDS)
            && (!warrant || day_count(q).is_some() || has_any(q, &["機會", "虛線"]))
        {
            let mut r = self.chance_rank(up, q, day_count(q));
            if q.contains("虛線") {
                r.sections.insert(0, Section::new("").line(DASH_NOW));
            }
            return r;
        }
        // 「深綠的股票有哪些」：那幾種燈的股票，照一個月後的機會排（綠色系看下跌，紅色系和灰看上漲）
        if !warrant && is_listish(q) && !has_any(q, TURN_WORDS) && !has_any(q, &list_words) && !lights_of(q).is_empty() {
            return self.chance_rank(light_side(&lights_of(q)) != Some("看空"), q, None);
        }
        if warrant {
            return self.warrants(q);
        }
        // 「哪些股票由下轉上」：問的是轉向，不是做多做空名單（問到名單、做多做空的照舊）
        if has_any(q, TURN_WORDS) && !has_any(q, &list_words) {
            return self.turn_list(q);
        }
        if has_any(q, LIST_WORDS) || contains_word(q, "TOP") {
            return self.lists(side_of(q).or_else(|| has_any(q, AVOID_WORDS).then_some("看空")), q);
        }
        if has_any(q, TURN_WORDS) {
            return self.turn_list(q);
        }
        if has_any(q, MARKET_WORDS) {
            return self.market(q);
        }
        if let Some(t) = term {
            return glossary(t);
        }
        let hits = self.search_experiments(q);
        if hits.first().is_some_and(|h| h.1 >= 4) {
            return self.experiments(&hits);
        }
        if let Some(code) = codes(q).into_iter().map(|(_, c)| c).find(|c| looks_like_stock_code(c)) {
            return BrainReply::new("unknown", format!("找不到代號 {code}：資料庫的證券清單裡沒有它。"))
                .section(Section::new("").line("請確認代號；也可以直接打股票名稱，例如「台積電」。"))
                .suggest(&["2330", "大盤現在怎樣", "你會回答什麼"]);
        }
        // 上面都不是：從書庫的書裡找（找不到夠相關的段落就照實說不會）
        if let Some(r) = self.library_reply(q) {
            return r;
        }
        self.unknown(q)
    }

    /// 問題裡有日期，而且都在大盤過去 60 個交易日裡：那幾天大盤自己的漲跌、收盤以後說的燈號、它講的是哪 5 天、那 5 天實際怎樣，
    /// 還有那一天有沒有事先說中（看前 5 個晚上說的）。使用者 2026-12-23：「11/20日實際下跌但系統說深紅燈號，但5天後的答案卻是和燈號同一邊」
    fn market_days(&self, q: &str) -> Option<BrainReply> {
        let n = &self.n5;
        let as_of = n["as_of"].as_str()?;
        let asked = month_days(q);
        if asked.is_empty() || !(q.contains('燈') || q.contains('漲') || q.contains('跌') || has_any(q, MARKET_WORDS)) {
            return None;
        }
        let past = n["history"].as_array()?;
        let days: Vec<usize> = (0..past.len()).filter(|&i| past[i]["date"].as_str().and_then(date_md).is_some_and(|md| asked.contains(&md))).collect();
        if days.len() != asked.len() {
            return None;
        }
        let name = |d: &Value| short_date(d["date"].as_str().unwrap_or(""), as_of);
        let own: Vec<String> = days.iter().map(|&i| num(&past[i]["moved"]).map(up_down)).collect::<Option<_>>()?;
        let mut told = Section::new("那天收盤以後說的，和它講的那 5 天實際怎樣");
        let mut before = Section::new("那一天的漲跌，之前有沒有說中");
        let mut first = String::new();
        for (&i, own) in days.iter().zip(&own) {
            let d = &past[i];
            let p = |f: &str| num(&d[f]).map_or("—".into(), pct);
            let light = d["light"].as_str().unwrap_or("");
            let span = five_days(n, i).map_or("之後 5 個交易日".into(), |s| format!("接下來 5 個交易日（{s}）"));
            let after = num(&d["ret"]).map_or("還沒到".into(), |r| format!("那 5 天實際{}（{}）", up_down(r), answer(light, r)));
            told = told.fact(format!("{} 晚上", name(d)), format!("說{light}，講的是{span}：漲超過 2% 的機會 {}、跌超過 2% {}；{after}", p("up"), p("down")), "");
            if first.is_empty() {
                first = format!("{} 大盤當天{own}；收盤以後系統說{light}，講的是{span}，{after}。", name(d));
            }
            if i >= 5 {
                let said: Vec<String> = past[i - 5..i].iter().map(|x| format!("{} {}", name(x), x["light"].as_str().unwrap_or("—"))).collect();
                let side = |s: i8| past[i - 5..i].iter().any(|x| family(x["light"].as_str().unwrap_or("")) == Some(s));
                let missed = match num(&d["moved"]) {
                    Some(m) if m <= -0.02 && !side(-1) => "；沒有一次是綠色系，5 天的燈號沒有看出這次下跌",
                    Some(m) if m >= 0.02 && !side(1) => "；沒有一次是紅色系，5 天的燈號沒有看出這次上漲",
                    _ => "",
                };
                before = before.fact(format!("{}（{own}）：前 5 個晚上說的 5 天燈號", name(d)), format!("{}{missed}", said.join("、")), "");
            }
            // 30 天的燈號說的是「這段期間會不會大漲、大跌」：單日漲跌超過 4% 的日子才列，小漲小跌的那天列出來會看成在講那一天
            if num(&d["moved"]).is_some_and(|m| m.abs() >= 0.04)
                && let Some((label, value)) = month_said_about(n, d["date"].as_str().unwrap_or(""))
            {
                before = before.fact(label, value, "");
            }
        }
        let head = if days.len() == 1 {
            first
        } else {
            let each: Vec<String> = days.iter().zip(&own).map(|(&i, m)| format!("{} {m}", name(&past[i]))).collect();
            format!("大盤當天自己的漲跌：{}。燈號是收盤以後才說的，講的是接下來 5 個交易日。", each.join("、"))
        };
        let mut r = BrainReply::new("market", head).section(told);
        if !before.facts.is_empty() {
            r = r.section(before);
        }
        Some(r.suggest(&["大盤現在怎樣", "燈號是什麼意思"]))
    }

    /// 今天各燈號有幾檔、為什麼是這樣
    fn light_counts(&self) -> BrainReply {
        let (st, day) = (&self.st, self.st["as_of"].as_str().unwrap_or(""));
        let count = |l: &str| st["counts"][l].as_u64().unwrap_or(0);
        let side = |ls: &[&str]| ls.iter().map(|l| count(l)).sum::<u64>();
        let all = side(LIGHTS);
        if all == 0 {
            return BrainReply::new("lights", "還沒有個股燈號的資料（每晚的每日更新會產生）。");
        }
        let has: Vec<String> = LIGHTS.iter().filter(|l| count(l) > 0).map(|l| format!("{l} {} 檔", count(l))).collect();
        let none: Vec<&str> = LIGHTS.iter().copied().filter(|l| count(l) == 0).collect();
        let none = if none.is_empty() { String::new() } else { format!("；{}今天沒有", none.join("、")) };
        let mut s = Section::new(format!("個股燈號（{day}，一個月後上漲、下跌的機會和平常比）"))
            .fact("紅色系（上漲的機會比平常高）", format!("{} 檔", side(&LIGHTS[..3])), VERIFIED)
            .fact("灰（差不多）", format!("{} 檔", count(LIGHTS[3])), VERIFIED)
            .fact("綠色系（下跌的機會比平常高）", format!("{} 檔", side(&LIGHTS[4..])), VERIFIED);
        let ups: Vec<f64> = st["stocks"].as_array().into_iter().flatten().filter_map(|x| num(&x["prob"]["up"])).collect();
        if let (Some(base), Some(hi), Some(lo)) = (num(&st["light_base"]), ups.iter().copied().reduce(f64::max), ups.iter().copied().reduce(f64::min)) {
            s = s.line(format!(
                "今天上漲的機會在 {}～{} 之間（平常 {}），也就是下跌的機會在 {}～{} 之間（平常 {}）。差 2.5 個百分點以上才是淺紅、淺綠，7.5 以上才是紅、綠，12.5 以上才是深紅、深綠。",
                pct(lo),
                pct(hi),
                pct(base),
                pct_rest(hi),
                pct_rest(lo),
                pct_rest(base)
            ));
        }
        s = s.line(if st["light_rule"].as_str() == Some(airank::LIGHT_RULE) {
            "個股燈號照核心 AI 的排名（和看好、不看好名單同一把尺）：排前面的是紅色系、中間的是灰、後面的是綠色系，每天各色的檔數差不多。綠色系是比其他股票弱，不是一定會跌；大盤會漲還是會跌看大盤燈號。"
        } else {
            "這次照線圖比對算（排名沒有接上）：每檔的機會都很接近平常，所以常常只有一種顏色，不代表全部都會漲或都會跌。"
        });
        BrainReply::new("lights", format!("今天個股 {all} 檔：{}{none}。大盤：{}。", has.join("、"), market_light_line(&self.tp, &self.n5)))
            .section(s)
            .suggest(&["做多名單", "做空名單", "大盤現在怎樣"])
    }

    /// 書庫的閉環學到的「換個說法」：這題以前問不到，後來改問成功的說法
    fn rephrase(&self, question: &str) -> Option<String> {
        let dir = self.dir.as_ref()?;
        let from = crate::library::index::clean_query(question);
        if from.is_empty() {
            return None;
        }
        crate::library::load_state(dir).rephrases.into_iter().rev().find(|r| r.from == from).map(|r| r.to)
    }

    // ---------------------------------------------------------------- 找股票

    /// 問題裡提到的股票（代號或名稱），依出現的順序，最多 5 檔。
    fn find_stocks(&self, q: &str) -> Vec<String> {
        let mut found: Vec<(usize, String)> = Vec::new();
        let mut taken: Vec<(usize, usize)> = Vec::new();
        for (pos, code) in codes(q) {
            if self.ids.contains(&code) {
                taken.push((pos, pos + code.len()));
                found.push((pos, code));
            }
        }
        let bare = strip_filler(q);
        for (name, id, on_page) in &self.names {
            // 只在證券清單裡、兩個字的名稱（例如「大同」「全新」）容易和一般用語混淆：整句只有這個名稱時才算；
            // 2026-12-15 起名稱後面只接權證的字（「宜鼎權證」「中鋼的認購權證」）也算：選股範圍以外的股票也查得到權證
            if !on_page && name.chars().count() < 3 && bare != *name && !only_warrant_words(&bare.replacen(name.as_str(), "", 1)) {
                continue;
            }
            let mut start = 0;
            while let Some(i) = q[start..].find(name.as_str()) {
                let (b, e) = (start + i, start + i + name.len());
                if !taken.iter().any(|&(tb, te)| b < te && tb < e) {
                    taken.push((b, e));
                    found.push((b, id.clone()));
                }
                start = e;
            }
        }
        // 一般人的叫法：「正2」「反1」「台灣50」
        for (nick, id) in [("正2", "00631L"), ("正二", "00631L"), ("反1", "00632R"), ("反一", "00632R"), ("台灣50", "0050"), ("臺灣50", "0050")] {
            if let Some(b) = q.find(nick)
                && !taken.iter().any(|&(tb, te)| b < te && tb < b + nick.len())
                && self.ids.iter().any(|x| x == id)
            {
                taken.push((b, b + nick.len()));
                found.push((b, id.to_string()));
            }
        }
        found.sort_by_key(|f| f.0);
        let mut seen = HashSet::new();
        found.into_iter().filter(|(_, id)| seen.insert(id.clone())).map(|(_, id)| id).take(5).collect()
    }

    fn entry(&self, id: &str) -> Option<&Value> {
        page_stocks(&self.st).find(|x| x["stock_id"].as_str() == Some(id))
    }

    fn name_of(&self, id: &str) -> String {
        self.entry(id)
            .and_then(|x| x["name"].as_str().map(String::from))
            .or_else(|| self.k.stocks.iter().find(|s| s.id == id).map(|s| s.name.clone()))
            .unwrap_or_default()
    }

    // ---------------------------------------------------------------- 個股

    /// 個股的回答；問題只問某一部分（例如「它的四種走勢呢」）時只回那幾段，見 [`STOCK_FOCUS`]。
    /// 要大腦寫程式：考完試才開（docs/preregistration/rust_writer.md）。開了的話，網頁版接著呼叫 `coder` 寫、在沙盒裡編譯
    fn code_request(&self, q: &str) -> BrainReply {
        let l = q.to_lowercase();
        const OTHER: [&str; 11] = ["python", "javascript", "java", "c++", "c#", "golang", "php", "ruby", "swift", "kotlin", "typescript"];
        if !l.contains("rust") && OTHER.iter().any(|w| l.contains(w)) {
            return BrainReply::new("code_off", "我只會寫 Rust")
                .section(Section::new("").line("寫程式用的是電腦裡的本機模型，考試只考了 Rust；其他語言沒有考過，所以不寫。"))
                .suggest(&["用 Rust 寫一個函式，把字串反轉"]);
        }
        let status = self.dir.as_deref().and_then(crate::coder::status);
        match status {
            Some((r, rate, n)) => {
                let model = if self.dir.as_deref().and_then(crate::coder::big_passed).is_some() { crate::coder::BIG_MODEL } else { crate::coder::MODEL };
                let mut reply = BrainReply::new("code", format!("我用電腦裡的本機模型（{model}）寫 Rust，大約 1–2 分鐘，最多 5 分鐘"))
                    .section(
                        Section::new("怎麼寫")
                            .line(format!("{}。參考資料是書庫裡的 Rust 官方文件。", r.describe()))
                            .line("寫好以後在沙盒裡編譯檢查（沒有網路、看不到你的檔案）：只編譯、不執行。")
                            .fact("考試的 B 半通過", format!("{:.0}%（{n} 題）", rate * 100.0), "有實測"),
                    )
                    .suggest(&["Rust 的 ownership 是什麼", "用 Rust 寫一個函式，算 N 日移動平均"]);
                reply.note = Some(if rate < 0.5 { "常寫錯，只當參考；用之前請自己看過、測過。" } else { "本機模型寫的；用之前請自己看過、測過。" }.into());
                reply
            }
            None => {
                let running = self.dir.as_deref().and_then(crate::coder::load_bench).is_some_and(|b| b.finished.is_empty());
                BrainReply::new("code_off", if running { "寫程式的功能還在考試，考完才開" } else { "寫程式的功能還沒開" })
                    .section(Section::new("").line("要先照事先登記考過試（48 題，A 半挑做法、B 半過關卡），知道它寫得多準才開。現在可以問 Rust 書裡怎麼說，例如「Rust 的 ownership 是什麼」。"))
                    .suggest(&["Rust 的 ownership 是什麼"])
            }
        }
    }

    /// 貼了 Rust 程式：網頁版接著呼叫 `code_check`，在沙盒裡用 Clippy 編譯、執行、檢查測試資料（docs/preregistration/rust_check.md）
    fn code_check_request(&self, q: &str) -> BrainReply {
        use crate::coder::check::{EDITION, MAX_BLOCKS, exam_brief, extract_blocks};
        let n = extract_blocks(q).len();
        let mut how = Section::new("怎麼檢查")
            .line(format!("用 Clippy（Rust {EDITION} 版，加上比較嚴格的 pedantic 建議）編譯；有 main 就執行一次（最多 10 秒），有 #[test] 就跑測試。"))
            .line("再看測試資料測不測得出：把回傳 true／false 的函式、filter／retain 的條件換掉，輸出還是一樣的話，就是這組資料測不出來，接著試著找一組測得出的資料。")
            .line("沙盒沒有網路、看不到你的檔案，只能用標準函式庫。不用模型改寫：說的都是編譯器、Clippy 和實際執行的結果，加上固定的中文說明。");
        if n > MAX_BLOCKS {
            how = how.line(format!("貼了 {n} 段，只檢查前 {MAX_BLOCKS} 段。"));
        }
        how = match self.dir.as_deref().and_then(exam_brief) {
            Some(e) if e.passed => how.fact("考試", format!("過關，會檢查 Rust 程式（{}）", e.summary), "有實測"),
            Some(e) => how.fact("考試", format!("還在試：{}沒過（{}）", e.failed.join("、"), e.summary), "有實測"),
            None => how.line("檢查的考試還沒考，考完才知道檢查得準不準。"),
        };
        BrainReply::new("code_check", "我在沙盒裡編譯、執行這段程式，大約 5–30 秒").section(how).suggest(&["Rust 的 ownership 是什麼"])
    }

    /// 「為什麼看好 3189」「聯發科為什麼不看好」：先說在不在名單上、第幾名，再說加分（扣分）最多的線索。不是問這個是 None
    fn why_ranked(&self, id: &str, x: &Value, q: &str) -> Option<String> {
        if !has_any(q, &["為什麼", "為何", "憑什麼", "原因", "理由"]) || !by_rank(x) || has_any(q, &["燈", "轉上", "轉下", "轉折", "漲跌"]) {
            return None;
        }
        let bad = has_any(q, &["不看好", "不推薦", "扣分", "會跌", "賣", "不買", "不要買", "不能買", "後面"]);
        if !bad && !has_any(q, &["看好", "推薦", "加分", "會漲", "買", "前面", "名單", "名"]) {
            return None;
        }
        let (p, k, n) = (self.plan.as_ref()?, x["prob"]["up_rank"].as_u64()?, x["prob"]["up_n"].as_u64()?);
        let on = |lists: [&Vec<String>; 2]| lists.iter().any(|l| l.iter().any(|v| v == id));
        let (place, up) = match bad {
            false if on([&p.up, &p.up_kept]) => (format!("在看好名單，核心 AI 排第 {k} 名（共 {n} 檔）"), true),
            false => (format!("不在看好名單上（前 10 名才是），核心 AI 排第 {k} 名（共 {n} 檔）"), false),
            true if on([&p.down, &p.down_kept]) => (format!("在不看好名單，核心 AI 排倒數第 {} 名（共 {n} 檔）", (n + 1).saturating_sub(k)), false),
            true => (format!("不在不看好名單上（最後 10 名才是），核心 AI 排第 {k} 名（共 {n} 檔）"), false),
        };
        Some(format!("{place}。{}", rank_why(x, up, false)?))
    }

    fn stock(&self, id: &str, q: &str) -> BrainReply {
        // 「2330 現在多少錢」「本益比多少」「外資有買嗎」：先答問的那件事（選股範圍以外的股票也查得到股價）
        if let Some(r) = self.fact(id, q) {
            return r;
        }
        // 「0050 可以買嗎」：核心 AI 沒有排的，沒有名單可以照
        if how::asks_trade(q)
            && !asks_warrant(q)
            && month_days(q).is_empty()
            && let Some(r) = self.no_rank(id, q)
        {
            return r;
        }
        let Some(x) = self.entry(id) else { return self.not_covered(id, q) };
        let name = x["name"].as_str().unwrap_or("");
        let light = x["light"].as_str().unwrap_or("—");
        let p = &x["prob"];
        let pos = &x["position"];
        let from_high = pos["from_high"].as_bool();
        let dir = match from_high {
            Some(true) => "由跌轉漲",
            Some(false) => "由漲轉跌",
            None => "轉向",
        };
        let as_of = self.st["as_of"].as_str().unwrap_or("");
        // 燈號只說接下來的機會（2026-12-08 起），放在「接下來」這一段
        let mut next = Section::new(format!("接下來（{as_of} 收盤後的資料）")).line(format!("燈號：{}。", light_line(x)));
        if let Some(up) = num(&p["up"]) {
            let c = label(&p["up_label"], VERIFIED);
            next = next.fact("一個月（20 個交易日）後上漲的機會", pct(up), c).fact("一個月後下跌的機會", pct_rest(up), c);
        }
        if let Some(place) = rank_place(x) {
            next = next.line(format!("{place}；上漲、下跌的機會和燈號都照這個名次換算。"));
            if let Some(why) = rank_why(x, x["light"].as_str().and_then(family) != Some(-1), true) {
                next = next.line(format!("{why}。{WHY_NOTE}"));
            }
        }
        // 虛線走勢（2026-12-15 起，和頁面 app.js futureDash 相同）：照最像的 200 張線圖之後 30 個交易日的走勢畫，
        // 上漲虛線是每天的 75%、下跌虛線是 25%（chart_compare.json 的 dash）；粗細是上面的機會。位置只當參考
        let cd = &self.cc["stocks"][id];
        if let (Some(now), Some(hi), Some(lo)) = (
            cd["close"].as_array().and_then(|a| a.last()).and_then(num).filter(|v| *v > 0.0),
            num(&cd["dash"]["q75"][DASH_DAY]),
            num(&cd["dash"]["q25"][DASH_DAY]),
        ) {
            next = next
                .fact("上漲虛線：30 個交易日後到", format!("{}（{}）", price(hi), signed_pct1(hi / now - 1.0)), REFERENCE)
                .fact("下跌虛線：30 個交易日後到", format!("{}（{}）", price(lo), signed_pct1(lo / now - 1.0)), REFERENCE)
                .line(format!(
                    "虛線照最像的 200 張線圖之後 30 天的走勢畫：上漲虛線上面、下跌虛線下面各有四分之一的例子，中間是一半。\
                     {DASH_CHECK}，所以位置只當參考，不是目標價；線越粗，往那個方向的機會越高。"
                ));
        }
        if let Some(v) = num(&p["up30"]) {
            let c = label(&p["up30_label"], VERIFIED);
            next = next.fact("30 個交易日後比現在高的機會", pct(v), c).fact("30 個交易日後比現在低的機會", pct_rest(v), c);
        }
        if let Some(v) = num(&p["beat"]) {
            next = next.fact("一個月跑贏加權指數的機會", pct(v), VERIFIED).fact("一個月跑輸加權指數的機會", pct_rest(v), VERIFIED);
        }
        if let Some(v) = num(&p["turn5"]) {
            next = next.fact(format!("一週內（5 個交易日）確認{dir}的機會"), pct(v), label(&p["turn5_label"], REFERENCE));
        }
        if let Some(v) = num(&p["turn"]) {
            next = next.fact(format!("一個月內確認{dir}的機會"), pct(v), label(&p["turn_label"], REFERENCE));
        }
        if let Some(v) = num(&p["turn30"]) {
            next = next.fact(format!("30 個交易日內確認{dir}的機會"), pct(v), label(&p["turn30_label"], REFERENCE));
        }
        let in_universe = self.st["stocks"].as_array().is_some_and(|a| a.iter().any(|s| s["stock_id"].as_str() == Some(id)));
        if in_universe {
            let n = self.st["stocks"].as_array().map_or(0, Vec::len);
            let rank = |key: &str| -> Option<usize> {
                let mine = num(&p[key])?;
                Some(1 + self.st["stocks"].as_array()?.iter().filter(|s| num(&s["prob"][key]).is_some_and(|v| v > mine)).count())
            };
            // 照核心 AI 排名的，名次上面已經說了
            let parts: Vec<String> = [("up", "一個月上漲機會"), ("turn5", "一週內轉向機會")]
                .iter()
                .filter(|(key, _)| *key != "up" || !by_rank(x))
                .filter_map(|(key, what)| rank(key).map(|r| format!("{what}排第 {r} 高")))
                .collect();
            if !parts.is_empty() {
                next = next.line(format!("和有燈號的 {n} 檔比：{}。", parts.join("、")));
            }
        }

        let mut now = Section::new("現在");
        if let Some(path) = path_line(pos, as_of) {
            now = now.line(path);
        }
        if let (Some(fh), Some(latest), Some(confirm)) = (from_high, num(&pos["latest"]), num(&pos["confirm"])) {
            let gap = (confirm / latest - 1.0).abs();
            now = now.line(format!(
                "{}；{}到 {} 就確認{}（現在 {}，差 {}）。",
                if fh { "現在是下跌趨勢（從高點下來）" } else { "現在是上漲趨勢（從低點上來）" },
                if fh { "漲" } else { "跌" },
                price(confirm),
                if fh { "轉成上漲" } else { "轉成下跌" },
                price(latest),
                pct1(gap)
            ));
        }
        // 跟著大盤（或標的）的 ETF：現在的趨勢和確認價位也跟著它；燈號的說法在「接下來」那一段
        if let Some(src) = x["light_from"].as_str() {
            let inverse = src != "TAIEX" || x["light_k"].as_i64().is_some_and(|k| k < 0);
            let whom = if src == "TAIEX" { "大盤" } else { src };
            now = now.line(format!("這檔 ETF 現在的趨勢和確認價位跟著{whom}{}。", if inverse { "（反過來）" } else { "" }));
        }

        let mut scen = Section::new("接下來 30 個交易日的四種走勢");
        let c = &self.cc["stocks"][id];
        let sc_label = label(c.get("scenario_label").unwrap_or(&self.cc["scenario_label"]), REFERENCE);
        for s in c["scenarios"].as_array().into_iter().flatten() {
            if let (Some(n), Some(v)) = (s["name"].as_str(), num(&s["p"])) {
                scen = scen.fact(n, pct(v), sc_label);
            }
        }
        if !scen.facts.is_empty() {
            scen = scen.line("四種走勢各自校正過，每檔差別不大，不要加起來看漲跌；漲跌要看一個月後上漲、下跌的機會。");
        }

        let mut lists = Section::new("名單");
        let d = &self.wt["directional"];
        let on = |k: &str| d[k].as_array().and_then(|a| a.iter().find(|c| c["stock_id"].as_str() == Some(id)));
        match on("top").or_else(|| on("kept")) {
            Some(c) => {
                let bad = c["side"].as_str() == Some("看空");
                let (side, kind) = if bad { ("不看好（買認售）", "認售") } else { ("看好（買認購）", "認購") };
                let rank = self.ai_rank(id).map_or(String::new(), |(k, n)| format!("（核心 AI 排第 {k} 名，共 {n} 檔，第 1 名最看好）"));
                // 續看：進過名單、還在前 20 名（crate::stockrank::keep）
                let stay = if c["kept"].as_bool() == Some(true) { "的「續看」裡" } else { "" };
                lists = lists.fact(
                    "操作建議（權證，放 15 個交易日）",
                    match c["leg"]["name"].as_str() {
                        Some(w) => format!("在{side}名單{stay}{rank}；權證 {w}，可行機率 {}", num(&c["feasibility"]).map_or("—".into(), pct)),
                        None => format!("在{side}名單{stay}{rank}；沒有符合條件的{kind}權證（{}）", c["why"].as_str().unwrap_or("今天的資料裡沒有")),
                    },
                    REFERENCE,
                );
                if !stay.is_empty() {
                    lists = lists.line(format!(
                        "續看：{} 進名單，今天不在{}，但還在{}，所以先不用換；掉出去才離開名單。",
                        self.list_day(c),
                        if bad { "最後 10 名" } else { "前 10 名" },
                        if bad { "最後 20 名" } else { "前 20 名" }
                    ));
                }
                if d["rule"].as_str() == Some(RULE) {
                    lists = lists.line(if by_rank(x) {
                        "名單、機會和燈號都照核心 AI 的排名（同一把尺）：看好的是紅色系、不看好的是綠色系。"
                    } else {
                        "名單是核心 AI 排的；機會和燈號這次照線圖比對（排名沒有接上），兩種算法可能不同邊。"
                    });
                }
            }
            None if d.is_object() => {
                if let Some(g) = on("gone") {
                    lists = lists.line(self.gone_text(g));
                }
                lists = lists.line(self.why_not_listed(id, light));
            }
            None => {}
        }
        if let Some(all) = self.wt["all"].as_array()
            && let Some((k, c)) = all.iter().enumerate().find(|(_, c)| c["stock_id"].as_str() == Some(id))
        {
            let f = num(&c["feasibility"]);
            lists = lists.fact(
                "權證組合（認購＋認售，不押方向）",
                format!("{} 檔裡第 {} 名，可行機率 {}{}", all.len(), k + 1, f.map_or("—".into(), pct), low_note(f)),
                REFERENCE,
            );
        }
        if num(&p["turn5"]).is_some_and(|v| v >= TURN_P) && in_universe {
            lists = lists.line("在「一週內可能確認轉向」的名單（機會 50% 以上）。");
        }

        let parts = [next, now, scen, lists];
        let mut want: Vec<bool> = STOCK_FOCUS.iter().map(|w| has_any(q, w)).collect();
        // 問到權證（「2454 認售權證」，不是問「在不在名單」）：另外列出這檔自己的權證，名單那段也一起回
        let show_warrants = asks_warrant(q) && !q.contains("名單");
        want[3] |= show_warrants;
        // 問到的段落都沒有資料時（例如這檔沒有四種走勢）就回全部
        let focused = show_warrants || parts.iter().zip(&want).any(|(s, &w)| w && !(s.facts.is_empty() && s.lines.is_empty()));
        let (warrants, summary) = if show_warrants { self.stock_warrants(id, side_of(q)) } else { (Vec::new(), Vec::new()) };
        let that_day = if show_warrants { None } else { self.stock_days(x, id, q) };
        // 照名單怎麼做、合用的權證（和網頁同一份，crate::plan）：放在最前面
        let how = self.how_to(id, show_warrants.then(|| side_of(q)));
        // 問要不要買賣：只回照名單怎麼做，其他數字要看再問
        let why = if show_warrants || that_day.is_some() { None } else { self.why_ranked(id, x, q) };
        if !show_warrants && that_day.is_none() && why.is_none() && how::asks_trade(q)
            && let Some(mut r) = self.trade(id, name, q)
        {
            r.ctx.stock = Some(id.to_string());
            return r;
        }
        let headline = if show_warrants {
            format!("{id} {name}的權證（{} 的資料）：{}；燈號 {}。", self.wt["as_of"].as_str().unwrap_or(""), summary.join("；"), light_of(x))
        } else if let Some(why) = why {
            format!("{id} {name}：{why}。")
        } else {
            let now = stock_direction_line(x).unwrap_or_else(|| light_line(x));
            that_day.as_ref().map_or_else(|| format!("{id} {name}：{now}。"), |(own, _)| format!("{id} {name}當天自己的漲跌：{own}。現在是{light}。"))
        };
        let mut r = BrainReply::new("stock", headline);
        if let Some((_, s)) = that_day {
            r = r.section(s);
        }
        if !focused || show_warrants {
            for s in how {
                r = r.section(s);
            }
        }
        for (s, &w) in parts.into_iter().zip(&want) {
            if !focused || w {
                r = r.section(s);
            }
        }
        for s in warrants {
            r = r.section(s);
        }
        if show_warrants {
            r.note = Some(ADVICE_NOTE.into());
        }
        if focused {
            r = r.suggest(&[format!("{name}的全部數字")]);
        }
        let mut r = r.suggest(&["四種走勢是什麼意思", "大盤現在怎樣", "做多名單", "做空名單", "系統準不準"]);
        r.ctx.stock = Some(id.to_string());
        r
    }

    /// 問題裡有日期，而且都在這檔有燈號記錄的日子（過去 30 個交易日）裡：這檔那幾天自己的漲跌、系統當晚說的燈號（和頁面「過去 30 個交易日」相同）
    fn stock_days(&self, x: &Value, id: &str, q: &str) -> Option<(String, Section)> {
        let lh = &self.st["light_history"];
        let as_of = self.st["as_of"].as_str()?;
        let asked = month_days(q);
        let moves = lh["moves"][id].as_array()?;
        let codes: Vec<char> = lh["stocks"][id].as_str().or_else(|| lh["watch"][id].as_str())?.chars().collect();
        let days: Vec<(usize, &str)> = lh["days"].as_array()?.iter().enumerate().filter_map(|(i, d)| Some((i, d.as_str()?))).collect();
        let days: Vec<(usize, &str)> = days.into_iter().filter(|(_, d)| date_md(d).is_some_and(|md| asked.contains(&md))).collect();
        if asked.is_empty() || days.len() != asked.len() {
            return None;
        }
        let own = |i: usize| moves.get(i).and_then(num).map_or("沒有交易".to_string(), up_down);
        let ahead = if x["light_from"].as_str() == Some("TAIEX") { "的 5 個交易日" } else { "一個月（20 個交易日）" };
        let mut s = Section::new("那天的漲跌，和收盤以後說的燈號");
        for (i, d) in &days {
            let said = codes.get(*i).and_then(|c| c.to_digit(10)).and_then(|k| LIGHTS.get((k as usize).checked_sub(1)?));
            let said = said.map_or("當晚的燈號還沒有記錄".into(), |l| format!("收盤以後說{l}，講的是那天以後{ahead}"));
            s = s.fact(short_date(d, as_of), format!("當天{}；{said}", own(*i)), "");
        }
        s = s.line("當天的漲跌是說之前就發生的，所以漲的那天也可能是綠色系；要看說得準不準，等它講的那段日子過完再比。");
        let own = days.iter().map(|(i, d)| format!("{} {}", short_date(d, as_of), own(*i))).collect::<Vec<_>>().join("、");
        Some((format!("{own}。燈號說的是那天以後{ahead}，不是那一天"), s))
    }

    /// 核心 AI 把這檔排第幾、一共排了幾檔（1 = 最看好）；沒有排、或名單不是核心 AI 挑的是 None
    fn ai_rank(&self, id: &str) -> Option<(u64, u64)> {
        let d = &self.wt["directional"];
        (d["rule"].as_str() == Some(RULE)).then(|| Some((d["ranks"][id].as_u64()?, d["rank_n"].as_u64()?))).flatten()
    }

    /// 哪一天進名單的（「12/22」）
    fn list_day(&self, c: &Value) -> String {
        c["since"].as_str().map_or(String::new(), |d| short_date(d, self.wt["as_of"].as_str().unwrap_or("")))
    }

    /// 今天離開名單的一檔：哪一邊、哪一天進的、今天第幾名
    fn gone_text(&self, g: &Value) -> String {
        let (side, edge) = if g["side"].as_str() == Some("看空") { ("不看好", "最後 20 名") } else { ("看好", "前 20 名") };
        format!(
            "今天離開{side}名單：{} 進名單，今天{}。",
            self.list_day(g),
            g["rank"].as_u64().map_or("沒有排名".into(), |k| format!("第 {k} 名，掉出{edge}"))
        )
    }

    /// 不在操作建議（權證）名單的原因。核心 AI 挑的：排在中間，或沒有排；
    /// 以前的挑法：燈號那一邊沒有符合條件的權證，或方向機率排不進前 10，灰的兩邊都不挑
    fn why_not_listed(&self, id: &str, light: &str) -> String {
        let d = &self.wt["directional"];
        if d["rule"].as_str() == Some(RULE) {
            return match (self.ai_rank(id), d["left_out"][id].as_str()) {
                (Some((k, n)), _) => format!(
                    "不在今天的操作建議（權證）名單：核心 AI 把{} {n} 檔由最看好排到最不看好，這檔第 {k} 名；前 10 名看好、最後 10 名不看好，中間的兩邊都不挑{}。{}",
                    range_text(d),
                    if d["keep"].is_u64() { "（進過名單、還在前 20 名或最後 20 名的才續看）" } else { "" },
                    if d["reference"]["看空"].as_array().into_iter().flatten().any(|c| c["stock_id"].as_str() == Some(id)) {
                        "它列在不看好名單旁邊的參考裡：燈號是綠色系，又買得到認售權證。"
                    } else {
                        ""
                    }
                ),
                (None, Some(why)) => format!("不在今天的操作建議（權證）名單：這檔{why}，核心 AI 沒有排。"),
                (None, None) => format!("不在今天的操作建議（權證）名單：核心 AI 只排{}股票，這檔不在裡面。", range_text(d)),
            };
        }
        let Some(side) = light_side(&[light]) else {
            return if light == "灰" {
                "不在今天的操作建議（權證）名單：燈號是灰（上漲、下跌的機會都和平常差不多），做多、做空都不挑。".into()
            } else {
                "不在今天的操作建議（權證）名單。".into()
            };
        };
        let (who, kind, word) = if side == "看多" { ("看好", "認購", "上漲") } else { ("不看好", "認售", "下跌") };
        let base = format!("不在今天的操作建議（權證）名單：{light}算{who}（買{kind}）那一邊");
        // 權證貴不貴不影響名單（使用者 2026-12-07 要求「不考慮權證偏貴，只要方向對就是好的」）
        let best = d["each"][id][if side == "看多" { "calls" } else { "puts" }].as_array().and_then(|a| a.first()).and_then(|w| num(&w["feasibility"]));
        // ETF（自選清單的）沒有風險模型、不在選股範圍：名單只挑選股範圍的股票，不是因為沒有權證
        if best.is_none() && self.wt["by_stock"][id]["model"].as_bool() == Some(false) {
            return format!("{base}，但名單只挑選股範圍的股票（這檔沒有風險模型，ETF 沒有），所以不放進名單。");
        }
        match best {
            None if d["each"].is_object() => format!("{base}，但沒有符合條件的{kind}權證。"),
            None => format!("{base}。"),
            Some(f) => format!("{base}，最好的{kind}權證可行機率 {}，但名單照一個月後{word}的機會排、最多 10 檔，這檔沒排進去。", pct(f)),
        }
    }

    /// 這檔自己的權證：認售、認購各列可行機率最高的幾檔（`warrants_top.json` 每檔的前 5 名，和名單同樣的算法）；
    /// `side` 是 None 時兩邊都列。也回傳標題用的一句話（每邊符合條件幾檔、最高可行機率）。
    fn stock_warrants(&self, id: &str, side: Option<&str>) -> (Vec<Section>, Vec<String>) {
        let d = &self.wt["directional"];
        if !d["each"].is_object() {
            return (vec![Section::new("權證").line("還沒有今天的權證資料（每晚的每日更新會產生）。")], vec!["還沒有資料".into()]);
        }
        let e = &d["each"][id];
        // 沒有算可行機率的（ETF 沒有風險模型）：從全部權證的清單列出，不要說成「沒有符合條件的權證」
        if e.is_null()
            && self.wt["by_stock"][id]["model"].as_bool() == Some(false)
            && let Some(x) = self.listed_warrants(id, side, "這檔沒有風險模型（ETF 沒有），不算可行機率")
        {
            return x;
        }
        let as_of = self.wt["as_of"].as_str().unwrap_or("");
        let (mut secs, mut summary) = (Vec::new(), Vec::new());
        for (s, key, n_key, kind) in [("看空", "puts", "n_puts", "認售"), ("看多", "calls", "n_calls", "認購")] {
            if side.is_some_and(|x| x != s) {
                continue;
            }
            let list: &[Value] = e[key].as_array().map_or(&[], Vec::as_slice);
            let n = e[n_key].as_u64().unwrap_or(list.len() as u64);
            let Some(best) = list.first().and_then(|w| num(&w["feasibility"])) else {
                secs.push(Section::new(format!("{kind}權證（{as_of} 的資料）")).line(format!(
                    "沒有符合條件的{kind}權證：這檔的{kind}權證都到期太近、履約價離現價太遠、太少人買賣，或買賣價差太大。"
                )));
                summary.push(format!("沒有符合條件的{kind}權證"));
                continue;
            };
            let mut sec = Section::new(format!("{kind}權證：符合條件的 {n} 檔裡，可行機率最高的 {} 檔（{as_of} 的資料）", list.len()));
            for w in list {
                let f = num(&w["feasibility"]);
                let about: Vec<String> = [
                    w["code"].as_str().map(|v| format!("代號 {v}")),
                    num(&w["strike"]).map(|v| format!("履約價 {}", price(v))),
                    w["last_day"].as_str().map(|v| format!("到期 {v}")),
                    ask_text(w),
                ]
                .into_iter()
                .flatten()
                .collect();
                sec = sec.fact(w["name"].as_str().unwrap_or("—"), format!("可行機率 {}；{}", f.map_or("—".into(), pct), about.join("、")), REFERENCE);
            }
            secs.push(sec);
            summary.push(format!("符合條件的{kind}權證 {n} 檔，可行機率最高 {}", pct(best)));
        }
        if let Some(last) = secs.last_mut() {
            last.lines.push(format!(
                "可行機率只看權證本身貴不貴，不押方向，只供參考；權證貴不貴不影響名單（你要求的：只看方向）。賣價是收盤時買進要付的價格{}。下單前看券商 App 上真的賣價。",
                if self.wt["estimate"].is_object() { "，寫「約」的是估計的（上市權證，代號 0 開頭）" } else { "" }
            ));
        }
        (secs, summary)
    }

    /// 沒有算可行機率的標的（ETF、選股範圍以外的股票）：從全部權證的清單（`warrants_by_stock.json`；2026-12-15 起所有標的都有，
    /// 使用者要求「重新查詢完整的權証資料」）列出還在交易的檔數，和每一邊成交最多的 5 檔。讀不到清單或這檔沒有權證時是 None。
    fn listed_warrants(&self, id: &str, side: Option<&str>, why: &str) -> Option<(Vec<Section>, Vec<String>)> {
        let dir = self.dir.as_ref()?;
        let v = crate::warrants::warrant_list(&dir.join(WARRANT_LIST_FILE), id).ok()?;
        // 每列：代號、名稱、認購（1）／認售（0）、履約價、最後交易日、價內外、買價、賣價、成交張數、原因、成交價、估計（`crate::warrantjob::lists` 的 LIST_FIELDS）
        let rows: Vec<&Value> = v["rows"].as_array()?.iter().collect();
        if rows.is_empty() || v["stock_id"].as_str() != Some(id) {
            return None;
        }
        let as_of = v["as_of"].as_str().unwrap_or("");
        let (mut secs, mut summary) = (Vec::new(), Vec::new());
        for (s, call, kind) in [("看空", 0, "認售"), ("看多", 1, "認購")] {
            if side.is_some_and(|x| x != s) {
                continue;
            }
            let mine: Vec<&Value> = rows.iter().copied().filter(|r| r[2].as_i64() == Some(call)).collect();
            let waiting = mine.iter().filter(|r| r[9].as_str() == Some("listing")).count();
            let mut trading: Vec<&Value> = mine.iter().copied().filter(|r| r[9].as_str() != Some("listing")).collect();
            // 價內外 25% 以內、離到期 40 天以上的先列（符合條件的、只列出的那一組），再照成交張數：成交最多的常是快歸零的 0.01 元權證
            let rank = |r: &Value| match r[9].as_str() {
                Some("ok" | "other") => 0,
                _ => 1,
            };
            trading.sort_by(|a, b| {
                rank(a).cmp(&rank(b)).then(num(&b[8]).unwrap_or(0.0).total_cmp(&num(&a[8]).unwrap_or(0.0))).then(a[0].as_str().cmp(&b[0].as_str()))
            });
            if mine.is_empty() {
                secs.push(Section::new(format!("{kind}權證（{as_of} 的資料）")).line(format!("目前沒有以這檔為標的、還在交易的{kind}權證。")));
                summary.push(format!("沒有還在交易的{kind}權證"));
                continue;
            }
            let top: Vec<&Value> = trading.into_iter().take(5).collect();
            let mut sec = Section::new(format!(
                "{kind}權證：還在交易的 {} 檔裡，成交最多的 {} 檔（價內外 25% 以內、離到期 40 天以上的先列；{as_of} 的資料；{why}）",
                mine.len(),
                top.len()
            ));
            for r in &top {
                let about: Vec<String> = [
                    r[0].as_str().map(|c| format!("代號 {c}")),
                    num(&r[3]).map(|k| format!("履約價 {}", price(k))),
                    r[4].as_str().map(|d| format!("到期 {d}")),
                    num(&r[7]).map(|a| ask_words(a, num(&r[11]) == Some(1.0))),
                    num(&r[10]).map(|c| format!("成交價 {c:.2} 元")),
                    Some(format!("成交 {} 張", num(&r[8]).map_or("—".into(), |n| format!("{n:.0}")))),
                ]
                .into_iter()
                .flatten()
                .collect();
                sec = sec.fact(r[1].as_str().unwrap_or("—"), about.join("、"), "");
            }
            if waiting > 0 {
                sec = sec.line(format!("另外 {waiting} 檔剛發行、資料那天還沒開始交易。"));
            }
            secs.push(sec);
            summary.push(format!("還在交易的{kind}權證 {} 檔", mine.len()));
        }
        if let Some(last) = secs.last_mut() {
            last.lines.push("全部的清單在「權證」分頁的「查權證」：輸入股票代號、名稱或權證代號就查得到。上櫃權證（代號 7 開頭）是那天收盤的；上市權證（代號 0 開頭）的成交價、張數是前一個交易日的，賣價是估計的，沒有估的不寫。".into());
        }
        Some((secs, summary))
    }

    fn not_covered(&self, id: &str, q: &str) -> BrainReply {
        let mut s = Section::new("");
        let headline = match self.k.stocks.iter().find(|s| s.id == id) {
            Some(info) => {
                s = s.fact("名稱", info.name.clone(), "").fact("市場", info.market.clone(), "");
                if let Some(ind) = &info.industry {
                    s = s.fact("產業", ind.clone(), "");
                }
                // `inside`：2026-12-23 起，有燈號的比選股範圍（約 100 檔）多
                let seen = if self.st["inside"].is_u64() { "成交金額前 300 名裡、資料齊全的" } else { "成交金額前 100 檔" };
                format!("{id} {}：不在系統每天看的股票（{seen}）裡，所以沒有它的燈號和機率。", info.name)
            }
            None => format!("找不到代號 {id}。"),
        };
        let mut r = BrainReply::new("stock", headline.clone()).section(s).section(self.numbers(id)).suggest(&["選股範圍是什麼意思", "大盤現在怎樣"]);
        // 問到權證：選股範圍以外的股票也查得到全部的權證（2026-12-15 起），只是沒有算可行機率
        if asks_warrant(q) {
            match self.listed_warrants(id, side_of(q), "不是系統每天看的股票，不算可行機率") {
                Some((secs, summary)) => {
                    r.headline = format!("{headline} 權證（{}）：{}。", self.wt["as_of"].as_str().unwrap_or(""), summary.join("；"));
                    for sec in secs {
                        r = r.section(sec);
                    }
                }
                None => r = r.section(Section::new("權證").line("目前沒有以這檔為標的、還在交易的權證，或今天的權證清單還沒產生。")),
            }
        }
        r.ctx.stock = Some(id.to_string());
        r
    }

    /// 「鴻海和廣達哪個比較好」：核心 AI 比較看好哪一檔、在不在名單上；還沒有單子、有一檔沒有排名是 None
    fn better(&self, ids: &[String]) -> Option<String> {
        let p = self.plan.as_ref()?;
        let mut v: Vec<(usize, &String)> = ids.iter().filter_map(|id| Some((p.stocks.get(id)?.rank?, id))).collect();
        v.sort();
        let order: Vec<String> = v.iter().map(|(k, id)| format!("{id} {}（第 {k} 名）", self.name_of(id))).collect();
        if v.len() < ids.len() {
            // ETF、成交金額不夠大的沒有排名
            let none: Vec<String> = ids.iter().filter(|id| v.iter().all(|x| x.1 != *id)).map(|id| format!("{id} {}", self.name_of(id))).collect();
            let why = if ids.iter().any(|id| self.etf(id).is_some()) { "核心 AI 只排個股，不排 ETF" } else { "核心 AI 只排成交金額大、資料齊的" };
            let rest = if order.is_empty() { String::new() } else { format!("有排名的是 {}，共 {} 檔。", order.join("、"), p.ranked) };
            return Some(format!("不能直接比：{} 沒有排名（{why}）。{rest}", none.join("、")));
        }
        let on: Vec<String> = v.iter().filter(|x| p.up.contains(x.1)).map(|x| self.name_of(x.1)).collect();
        let list = if on.is_empty() { "都不在看好名單（前 10 名）上，照名單不用買".to_string() } else { format!("在看好名單（前 10 名）上的：{}", on.join("、")) };
        Some(format!("核心 AI 比較看好 {}，再來是 {}；{list}。", order[0], order[1..].join("、")))
    }

    fn compare(&self, ids: &[String]) -> BrainReply {
        let as_of = self.st["as_of"].as_str().unwrap_or("");
        let mut r = BrainReply::new("compare", self.better(ids).unwrap_or_else(|| format!("比較 {} 檔（{as_of} 收盤後的資料）", ids.len())));
        for id in ids {
            let name = self.name_of(id);
            let Some(x) = self.entry(id) else {
                r = r.section(Section::new(format!("{id} {name}")).line("不在系統每天看的股票裡，沒有燈號和機率。"));
                continue;
            };
            let p = &x["prob"];
            let mut s = Section::new(format!("{id} {name}：{}", light_of(x)));
            if let Some(up) = num(&p["up"]) {
                let c = label(&p["up_label"], VERIFIED);
                s = s.fact("一個月後上漲的機會", pct(up), c).fact("一個月後下跌的機會", pct_rest(up), c);
            }
            if let Some(v) = num(&p["beat"]) {
                s = s.fact("一個月跑贏加權指數的機會", pct(v), VERIFIED).fact("一個月跑輸加權指數的機會", pct_rest(v), VERIFIED);
            }
            if let Some(v) = num(&p["turn5"]) {
                let dir = if x["position"]["from_high"].as_bool() == Some(true) { "由跌轉漲" } else { "由漲轉跌" };
                s = s.fact(format!("一週內確認{dir}的機會"), pct(v), label(&p["turn5_label"], REFERENCE));
            }
            r = r.section(s);
        }
        let more: Vec<String> = ids.iter().map(|id| format!("{id} {}", self.name_of(id))).collect();
        r.ctx.stock = ids.first().cloned();
        r.suggest(&more)
    }

    // ---------------------------------------------------------------- 大盤

    /// 「會崩盤嗎」「現在是多頭還是空頭」：第一句先答問的那件事。問別的是 None
    fn market_lead(&self, q: &str) -> Option<String> {
        let t = &self.tp;
        let of = |k: &str| num(&t["today"][k]).zip(num(&t["bases"][k]));
        if has_any(q, &["崩盤", "股災", "崩跌", "崩嗎"]) {
            let ((d, bd), (u, bu)) = (of("轉空預警")?, of("轉多預警")?);
            let than = if d - bd >= 0.05 { "機會比平常高" } else if d - bd <= -0.05 { "機會比平常低" } else { "機會和平常差不多" };
            return Some(format!("會不會崩盤沒有人知道，{than}：一個月內跌超過 8% 的機會 {}（平常 {}）；漲超過 8% 的也有 {}（平常 {}）。", pct(d), pct(bd), pct(u), pct(bu)));
        }
        if has_any(q, &["多頭", "空頭", "牛市", "熊市"]) && !has_any(q, &["意思", "是什麼", "什麼是"]) {
            let turn = &t["swing"]["上一個 20% 轉折"];
            let high = turn["型別"].as_str()? == "高點";
            let day = short_date(turn["日期"].as_str()?, t["as_of"].as_str().unwrap_or(""));
            let (now, end, back) = if high { ("空頭（往下的走勢）", "高", "漲") } else { ("多頭（往上的走勢）", "低", "跌") };
            return Some(format!("照已經發生的看，現在算{now}：{day} 的{end}點以後，還沒有{back}回 20% 以上。接下來會漲還是會跌，看不準。"));
        }
        None
    }

    fn market(&self, q: &str) -> BrainReply {
        let t = &self.tp;
        if !t.is_object() {
            return BrainReply::new("market", "還沒有大盤燈號的資料（每晚的每日更新會產生）。");
        }
        let verified = |k: &str| t["warnings"][k]["通過"].as_bool() == Some(true);
        // 第一句就是方向機率（使用者 2026-12-08：「為什麼到現在就方向機率都不能清楚，請重新建構大腦」）：
        // 先講一個月（使用者 2026-12-07：先講接下來一個月），再講 5 個交易日；燈號、現在的位置放在後面
        let headline = match direction_headline(t, &self.n5) {
            Some(h) => format!("大盤方向機率{h}"),
            None => format!("大盤：{}。", market_light_line(t, &self.n5)),
        };
        let headline = self.market_lead(q).unwrap_or(headline);
        let chance = |k: &str| match (num(&t["today"][k]), num(&t["bases"][k])) {
            (Some(v), Some(b)) => format!("{}（平常 {}）", pct(v), pct(b)),
            (Some(v), None) => pct(v),
            _ => "—".into(),
        };

        // 方向機率：每段期間漲、跌用同一個門檻，和平常比（使用者 2026-12-08：「應該都以 3% 來比較，這樣的基礎才一致」）
        let as_of = self.n5["as_of"].as_str().or_else(|| t["as_of"].as_str()).unwrap_or("");
        let mut dir = Section::new(format!("方向機率（{as_of} 收盤後；每段期間漲、跌用同一個門檻）"));
        let mut notes = Vec::new();
        // 5 個交易日後 ±2%：漲、盤整、跌（有歷史驗證；docs/preregistration/market_3way_5d.md），燈號用這個
        if let Some((facts, lines)) = next5_parts(&self.n5) {
            for (label, value) in facts {
                // 大動看的是中間每一天，其他的只看第 5 天收盤
                let when = if label.starts_with("大動") { "5 個交易日內" } else { "5 個交易日後" };
                dir = dir.fact(format!("{when}{}", label.trim_end_matches("的機會").trim_end()), value, VERIFIED);
            }
            notes.extend(lines);
        } else if let Some(line) = next5_line(t) {
            // 還沒有 market_next5.json（例如舊的資料夾）：只講平常的上漲比例
            dir = dir.fact("5 個交易日後會漲、會跌", line, VERIFIED);
            notes.push("系統檢驗過：大盤漲或跌，沒有方法比「歷史上漲的比例」準；比較有把握的是大漲、大跌的機會。".into());
        }
        // 兩週後 ±3%：漲用風險模型（有歷史驗證）；跌的模型沒有通過驗證（docs/preregistration/market_3way_10d.md），只寫平常的比例
        let d = &self.pt["direction"];
        if let Some(p) = num(&d["big_up"]["p"]) {
            dir = dir.fact("兩週（10 個交易日）後漲超過 3%", format!("{}（平常 {}）", pct(p), num(&d["big_up"]["base"]).map_or("—".into(), pct)), VERIFIED);
        }
        let two_down = num(&self.n5["two_week"]["down"]);
        dir = dir.fact(
            "兩週（10 個交易日）後跌超過 3%",
            format!("算不準{}", two_down.map_or(String::new(), |b| format!("（平常 {}）", pct(b)))),
            REFERENCE,
        );
        // 一個月內 ±8%（轉多、轉空預警）
        dir = dir
            .fact("一個月（20 個交易日）內漲超過 8%", chance("轉多預警"), if verified(MONTH_UP) { VERIFIED } else { REFERENCE })
            .fact("一個月（20 個交易日）內跌超過 8%", chance("轉空預警"), if verified(MONTH_DOWN) { VERIFIED } else { REFERENCE });
        dir = dir.line("怎麼看：每段期間漲、跌用同一個門檻，和平常比。漲的機會比平常多出得比跌的多，就是往上的機會變大；反過來就是往下。");
        for l in notes {
            dir = dir.line(l);
        }
        dir = dir
            .line("兩週跌超過 3% 的模型 2026-12-08 檢驗沒有通過（2023 年起沒有比只看平常的比例準），所以只寫平常的比例，現在的機會算不準。")
            .line("5 個交易日、兩週看的是那一天的收盤和今天比；一個月看的是這段期間內有沒有漲、跌超過 8%。");

        // 大漲、大跌預警：兩週後漲、跌超過 5%（同一種算法的兩個模型，都有歷史驗證；使用者 2026-12-24
        // 「有大跌預警，就要有大漲預警」）。門檻和上面不同，所以不放在方向機率裡（使用者 2026-12-08）
        let mut alarm = Section::new("大漲、大跌預警（兩週後漲、跌超過 5%）");
        for (key, word) in [("big_up5", "漲"), ("big_down", "跌")] {
            let b = &d[key];
            alarm = match num(&b["p"]) {
                Some(p) => {
                    let out = num(&b["calib_max"]).is_some_and(|m| p > m);
                    alarm.fact(
                        format!("大{word}預警：兩週（10 個交易日）後{word}超過 5% 的機會"),
                        format!("{}（平常 {}）{}", pct(p), num(&b["base"]).map_or("—".into(), pct), if out { "，比驗證過的都高" } else { "" }),
                        VERIFIED,
                    )
                }
                None => alarm.fact(format!("大{word}預警：兩週（10 個交易日）後{word}超過 5% 的機會"), "今天沒有算出來", REFERENCE),
            };
        }
        alarm = alarm
            .line("這是比「漲、跌超過 3%」更少見的大漲、大跌，兩邊用同一種算法、同樣的線索，各訓練一個模型。兩邊一起變高的時候，說的是「會大動」，不是哪一邊。")
            // 美股 1900 年以來的檢查（docs/preregistration/dow_crash_check.md，2026-12-15）
            .line("大跌這一邊用美股 1900 年以來的資料、只看價格的同一種算法檢查過：整體比平常準；慢慢跌的空頭（1937、1974、2008）跌最兇之前，機會已經是平常的 2～3 倍；但像 1987、2020 那樣從平靜突然崩的，事前不會升高。大漲這一邊還沒有用美股檢查過。");

        // 接下來一個月正常的漲跌幅度：風險模型（和頁面相同；2026-12-09 起不照最近三個月算）
        let mut normal = Section::new("接下來一個月正常的漲跌幅度");
        if let Some(mv) = &self.k.market_vol {
            let m = mv.pred_vol * (20.0f64 / 252.0).sqrt();
            let points = num(&t["swing"]["最新"]).map(|l| format!("（約 {} 點）", thousands((l * m).round() as i64))).unwrap_or_default();
            normal = normal.fact("一個月上下約", format!("{}{points}", pct(m)), VERIFIED).line(
                if mv.model.is_some() {
                    "風險模型算的，再照選擇權的價格修正（和「今日風險」分頁相同）。在這個範圍內的漲跌都算正常，不代表轉向；這是幅度，不是方向。"
                } else {
                    "風險模型算的（和「今日風險」分頁相同）。在這個範圍內的漲跌都算正常，不代表轉向；這是幅度，不是方向。"
                },
            )
            // 美股 1900 年以來的檢查（docs/preregistration/dow_crash_check.md，2026-12-15）
            .line("美股 1900 年以來用只看價格的同一種算法檢查：該有一半落在 25%～75% 的範圍，實際只有 43%，大跌時 39%；所以實際漲跌超出範圍的時候比算的多。");
            if let Some(s) = &mv.seen {
                normal = normal.line(format!("過去有多常對：{s}。"));
            }
            if let Some(s) = &mv.options {
                normal = normal.line(format!("{s}。"));
            }
        }
        // 燈號（2026-12-08 起只說接下來的機會，和頁面的 marketLight 相同）；0050、00631L 的燈號跟著它，00632R 反過來
        let light = Section::new("燈號")
            .line(format!("{}。", market_light_line(t, &self.n5)))
            .line("紅色系是漲的機會比平常多出的比跌的多，綠色系相反，灰是差不多；深淺是差多少。")
            .line("燈號說的是第 5 個交易日收盤和今天比的機會，不是說這 5 天每天都漲或每天都跌，也不是說燈號會一直是這個顏色（每晚重算）。")
            .line(format!("{CHANCE_NOTE}：照燈號加減碼的做法檢驗過，沒有比一直持有 0050 好。"))
            .line("0050、00631L 的燈號跟著它，00632R 反過來。");
        // 現在的位置（和頁面相同，20% 的大波段）：已經發生的，不是預測；燈號不看它
        let mut pos = Section::new("現在的位置（已經發生的，不是預測）");
        if let Some(line) = swing_line(t) {
            pos = pos.line(line).line("燈號不看現在的走勢（2026-12-08 起）。");
        }
        // 燈號的過去 60 天（系統預測和實際比對；使用者 2026-12-24 從 30 天改成 60 天）、未來 30 天（和頁面的 marketMonths 相同）。
        // 問題裡提到燈號、過去、未來、預測、實際、幾天時放在最前面
        let months = month_lights(&self.n5);
        let first = has_any(q, &["燈號", "過去", "未來", "接下來", "預測", "實際", "比對", "30", "60"]);
        let mut reply = BrainReply::new("market", headline);
        if !has_any(q, &["過去", "實際", "比對"]) {
            reply = reply.section(self.market_act());
        }
        let (before, after) = if first { (months, Vec::new()) } else { (Vec::new(), months) };
        before
            .into_iter()
            .chain([dir, alarm, light])
            .chain(after)
            .fold(reply, BrainReply::section)
            .section(pos)
            .section(normal)
            .suggest(&["大盤燈號過去 60 天預測和實際比對", "大漲、大跌是什麼意思", "做多名單", "做空名單"])
    }

    // ---------------------------------------------------------------- 名單

    /// 操作建議的做多、做空名單（和權證的方向型名單相同）。`side` 是「看多」或「看空」時只回那一邊；
    /// 問題裡有「前 3 名」「TOP 5」時只列那幾檔。
    fn lists(&self, side: Option<&str>, q: &str) -> BrainReply {
        let d = &self.wt["directional"];
        let Some(top) = d["top"].as_array() else {
            return BrainReply::new("list", "還沒有今天的做多、做空名單（每晚的每日更新會產生）。");
        };
        if d["rule"].as_str() == Some(RULE) {
            return self.listed(side.or_else(|| trend_of(q).map(|up| if up { "看多" } else { "看空" })), q).unwrap_or_else(|| self.rank_lists(top, side, q));
        }
        let lights = lights_of(q);
        let lt = show_all(&lights);
        // 沒說哪一邊：照問到的燈號（綠色系在不看好那一邊）或漲跌（「下跌的權證」）
        let side = side.or_else(|| light_side(&lights)).or_else(|| trend_of(q).map(|up| if up { "看多" } else { "看空" }));
        let hold = self.wt["horizon"].as_i64().unwrap_or(15);
        let limit = top_n(q).unwrap_or(10);
        let kind = |s: &str| if s == "看多" { "認購" } else { "認售" };
        let picked = |s: &str| top.iter().filter(|c| c["side"].as_str() == Some(s)).collect::<Vec<_>>();
        // 問到燈號：只留那幾種燈的股票
        let shown = |s: &str| picked(s).into_iter().filter(|c| self.light_ok(c["stock_id"].as_str().unwrap_or(""), &lights)).collect::<Vec<_>>();
        let section = |s: &str| {
            let title = if s == "看多" { "看好：買認購" } else { "不看好：買認售" };
            let mut sec = Section::new(format!("{title}，放 {hold} 個交易日"));
            let (all, rows) = (picked(s), shown(s));
            // 方向機率（有歷史驗證）：一個月後比現在高（看好）或低（不看好）的機會，和個股燈號分頁同一個數字
            // （使用者 2026-12-07：「此系統最重要的是方向機率」）
            let word = if s == "看多" { "比現在高" } else { "比現在低" };
            let mut chances = Vec::new();
            for c in rows.iter().take(limit) {
                let id = c["stock_id"].as_str().unwrap_or("");
                let leg = &c["leg"];
                let about: Vec<String> = [leg["code"].as_str().map(|v| format!("代號 {v}")), leg["last_day"].as_str().map(|v| format!("到期 {v}"))]
                    .into_iter()
                    .flatten()
                    .collect();
                // 名單上寫的機會（照方向機率挑起）；舊的檔案沒有時用個股燈號的
                let right = num(&c["chance"])
                    .or_else(|| self.entry(id).and_then(|x| num(&x["prob"]["up"])).map(|u| if s == "看多" { u } else { 1.0 - u }));
                chances.extend(right);
                sec = sec.fact(
                    format!("{id} {}", c["stock_name"].as_str().unwrap_or("")),
                    format!(
                        "一個月後{word}的機會 {}（有歷史驗證）；燈號 {}；權證 {}{}，可行機率 {}",
                        right.map_or("—".into(), pct),
                        self.entry(id).map_or_else(|| "—".to_string(), light_of),
                        leg["name"].as_str().unwrap_or("—"),
                        if about.is_empty() { String::new() } else { format!("（{}）", about.join("、")) },
                        num(&c["feasibility"]).map_or("—".into(), pct)
                    ),
                    REFERENCE,
                );
            }
            let fam = if s == "看多" { 1 } else { -1 };
            if !lights.is_empty() {
                // 名單只有那一色系的股票（灰的兩邊都不挑）：問的燈號都不是這一色系時直接說
                sec = sec.line(if rows.is_empty() && lights.iter().all(|l| family(l) != Some(fam)) {
                    format!("這份名單只有{}的股票，沒有{lt}的。", if s == "看多" { "紅色系（深紅、紅、淺紅）" } else { "綠色系（淺綠、綠、深綠）" })
                } else {
                    format!("名單共 {} 檔，{lt}的有 {} 檔。", all.len(), rows.len())
                });
            }
            // 不到 10 檔只會是有符合條件權證的股票不夠（權證貴不貴不影響，2026-12-07 起）
            let rule = d["light_rule"].as_bool().unwrap_or(true);
            let trend = match (rule, s == "看多") {
                (false, _) => "",
                (true, true) => "紅色系燈號（上漲的機會比平常高）的",
                (true, false) => "綠色系燈號（下跌的機會比平常高）的",
            };
            // 2026-12-08 起個股的燈號看一個月後比現在高的機會（最低約 52%、平常約 54%），幾乎不會是綠色系，不看好那邊常常是空的；
            // 自選清單跟著大盤燈號的 ETF（00632R 反過來）可能是綠色系，另外說
            let lit = |key: &str| -> Vec<String> {
                self.st[key]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|x| x["light"].as_str().and_then(family) == Some(fam))
                    .map(|x| format!("{} {}", x["stock_id"].as_str().unwrap_or(""), x["name"].as_str().unwrap_or("")))
                    .collect()
            };
            let (stocks_lit, watch_lit) = (lit("stocks"), lit("watch"));
            let color = if s == "看多" { "紅色系燈號" } else { "綠色系燈號" };
            // 參考（2026-12-15，使用者問「為什麼没有對應的認售權証?請修正」）：這一邊的色系一檔都沒有時，權證步驟另外列灰燈的股票裡
            // 往這個方向的機會最高的 10 檔和它們的權證（directional.reference；不是名單、不做紙上交易，和頁面相同）
            let refs: Vec<&Value> = if all.is_empty() { d["reference"][s].as_array().map(|a| a.iter().collect()).unwrap_or_default() } else { Vec::new() };
            let more = if refs.is_empty() {
                String::new()
            } else {
                format!("下面另外列灰燈的股票裡，一個月後{word}的機會最高的 {} 檔和它們的{}權證，只供參考。", refs.len(), kind(s))
            };
            if all.is_empty() && rule && stocks_lit.is_empty() {
                sec = sec.line(if watch_lit.is_empty() {
                    format!("今天沒有：沒有一檔股票是{color}（一個月後{word}的機會都沒有比平常高）。{more}")
                } else if refs.is_empty() {
                    format!(
                        "今天沒有：個股沒有一檔是{color}（一個月後{word}的機會都沒有比平常高）；{color}只有自選清單的 {}（跟著大盤燈號），沒有符合條件的{}權證。",
                        watch_lit.join("、"),
                        kind(s)
                    )
                } else {
                    format!(
                        "今天沒有：個股沒有一檔是{color}（一個月後{word}的機會都沒有比平常高）；{color}只有自選清單的 {}（跟著大盤燈號），ETF 不放進名單。{more}",
                        watch_lit.join("、")
                    )
                });
            } else if all.is_empty() {
                sec = sec.line(format!("今天沒有：{trend}股票都沒有符合條件的{}權證。{more}", kind(s)));
            }
            if !refs.is_empty() {
                let mut ch = Vec::new();
                for c in refs.iter().take(limit) {
                    let id = c["stock_id"].as_str().unwrap_or("");
                    let leg = &c["leg"];
                    let p = num(&c["chance"]);
                    ch.extend(p);
                    sec = sec.fact(
                        format!("參考 {id} {}", c["stock_name"].as_str().unwrap_or("")),
                        format!(
                            "一個月後{word}的機會 {}；燈號 {}；{}權證 {}（代號 {}、履約價 {}、到期 {}、{}），可行機率 {}",
                            p.map_or("—".into(), pct),
                            self.entry(id).map_or_else(|| "—".to_string(), light_of),
                            kind(s),
                            leg["name"].as_str().unwrap_or("—"),
                            leg["code"].as_str().unwrap_or("—"),
                            num(&leg["strike"]).map_or("—".into(), price),
                            leg["last_day"].as_str().unwrap_or("—"),
                            ask_text(leg).unwrap_or("沒有賣價".into()),
                            num(&c["feasibility"]).map_or("—".into(), pct)
                        ),
                        REFERENCE,
                    );
                }
                if let (Some(lo), Some(hi)) = (ch.iter().copied().reduce(f64::min), ch.iter().copied().reduce(f64::max)) {
                    let range = if pct(lo) == pct(hi) { pct(lo) } else { format!("{}–{}", pct(lo), pct(hi)) };
                    let usual = num(&d["base"]).map_or(String::new(), |b| format!("，平常約 {}", pct(if s == "看多" { b } else { 1.0 - b })));
                    sec = sec.line(format!(
                        "參考的這幾檔是灰燈：一個月後{word}的機會 {range}{usual}，和平常差不多，沒有驗證過的優勢，所以不放進名單、也不做紙上交易。每檔列{}權證裡可行機率最高的一檔；可行機率只看權證本身貴不貴，不押方向。",
                        kind(s)
                    ));
                }
            }
            if !all.is_empty() {
                if rows.len() > limit {
                    sec = sec.line(format!("只列前 {limit} 檔；共 {} 檔。", rows.len()));
                }
                if all.len() < 10 {
                    sec = sec.line(format!(
                        "名單最多 10 檔，今天只有 {} 檔：{trend}股票裡，有符合條件{k}權證的只有這幾檔（其他的{k}權證都到期太近、履約價離現價太遠、太少人買賣，或買賣價差太大）。",
                        all.len(),
                        k = kind(s)
                    ));
                }
            }
            if let (Some(lo), Some(hi)) = (chances.iter().copied().reduce(f64::min), chances.iter().copied().reduce(f64::max)) {
                let range = if pct(lo) == pct(hi) { pct(lo) } else { format!("{}–{}", pct(lo), pct(hi)) };
                let over = chances.iter().filter(|&&p| p > 0.5).count();
                let how_many = match over {
                    0 => "沒有一檔超過一半".to_string(),
                    n if n == chances.len() => "都超過一半".to_string(),
                    n => format!("{n} 檔超過一半"),
                };
                sec = sec.line(format!("方向機率（有歷史驗證）：這幾檔一個月後{word}的機會 {range}，{how_many}。"));
            }
            sec
        };
        let as_of = self.wt["as_of"].as_str().unwrap_or("");
        let pre = if lights.is_empty() { String::new() } else { format!("裡{lt}的股票") };
        let headline = match side {
            Some(s) => format!(
                "{}（買{}權證）名單{pre}：今天 {} 檔（{as_of} 的資料）。",
                if s == "看多" { "看好" } else { "不看好" },
                kind(s),
                shown(s).len()
            ),
            None => format!(
                "操作建議的做多、做空名單{pre}（和權證名單相同；{as_of} 的資料）：看好 {} 檔、不看好 {} 檔。",
                shown("看多").len(),
                shown("看空").len()
            ),
        };
        let mut r = BrainReply::new("list", headline);
        if side != Some("看空") {
            r = r.section(section("看多"));
        }
        if side != Some("看多") {
            r = r.section(section("看空"));
        }
        let first: Vec<String> = top.iter().take(2).filter_map(|c| c["stock_id"].as_str().map(|id| format!("{id} 怎麼樣"))).collect();
        let other = match side {
            Some("看多") => "不看好的認售權證",
            Some(_) => "看好的認購權證",
            None => "權證組合",
        };
        let mut r = r
            .section(
                Section::new("怎麼挑的")
                    .line(if d["rule"].as_str() == Some("方向機率") {
                        "照方向機率挑（2026-12-09 起，你要求的）：紅色系燈號（上漲的機會比平常高）的股票裡，一個月後上漲的機會最高的；綠色系燈號（下跌的機會比平常高）的股票裡，一個月後下跌的機會最高的；各最多 10 檔，灰的兩邊都不挑。"
                    } else {
                        "這份名單還是舊的挑法（照虛線，過去的例子），今晚的每日更新會換成照方向機率挑：紅色系燈號的股票裡一個月後上漲的機會最高的、綠色系燈號的股票裡下跌的機會最高的。"
                    })
                    .line("機會一樣的（校正後最高約 65%，常常很多檔一樣）照校正前的原始比例排，這個排法沒有驗證過，把它們當成機會差不多。")
                    .line("你要的是一週內的紅色系、綠色系；一週的機會 2026-12-09 檢驗沒有通過（沒有比只看平常的比例準），所以用一個月的。")
                    .line("每檔列那一邊可行機率最高的權證；權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）。可行機率不押方向，只看權證本身貴不貴，只供參考。"),
            )
            .suggest(&first)
            .suggest(&[other, "方向機率是什麼", "可行機率是什麼意思"])
            .uses(SLOT_LIGHT, true)
            .uses(SLOT_WARRANT, true)
            .uses(SLOT_DAYS, day_count(q).is_none_or(|n| n as i64 == hold));
        r.note = Some(ADVICE_NOTE.into());
        r
    }

    /// 核心 AI 挑的做多、做空名單（2026-12-22 起，使用者決定「換成核心 AI」；crate::stockrank::live）：
    /// 和同一天其他股票比，最看好、最不看好各 10 檔（燈號照同一個排名亮）；沒有符合條件權證的股票照樣列出來
    fn rank_lists(&self, top: &[Value], side: Option<&str>, q: &str) -> BrainReply {
        let d = &self.wt["directional"];
        let lights = lights_of(q);
        let lt = show_all(&lights);
        // 問「綠燈的做多名單」時照問的那一邊，只問燈號時兩邊都列
        let side = side.or_else(|| trend_of(q).map(|up| if up { "看多" } else { "看空" }));
        let hold = self.wt["horizon"].as_i64().unwrap_or(15);
        let limit = top_n(q).unwrap_or(10);
        let n = d["rank_n"].as_u64().unwrap_or(0);
        let kind = |s: &str| if s == "看多" { "認購" } else { "認售" };
        let picked = |s: &str| top.iter().filter(|c| c["side"].as_str() == Some(s)).collect::<Vec<_>>();
        let shown = |s: &str| picked(s).into_iter().filter(|c| self.light_ok(c["stock_id"].as_str().unwrap_or(""), &lights)).collect::<Vec<_>>();
        // 續看（2026-12-23 起，使用者「名單加緩衝」；crate::stockrank::keep）：進過名單、還在前 20 名的，掉出去才離開
        let also = |k: &str, s: &str| -> Vec<&Value> {
            d[k].as_array().into_iter().flatten().filter(|c| c["side"].as_str() == Some(s) && self.light_ok(c["stock_id"].as_str().unwrap_or(""), &lights)).collect()
        };
        // 檢驗的數字（權證步驟從核心 AI 的排名檔抄過來的）
        let (all_years, recent) = (&d["tested"], &d["tested_recent"]);
        let share = |t: &Value, k: &str| num(&t[k]).map_or("—".into(), pct);
        let fell = |t: &Value, k: &str| num(&t[k]).map_or("—".into(), pct_rest);
        let gain = |t: &Value, k: &str| num(&t[k]).map_or("—".into(), |v| format!("{:+.1}%", v * 100.0));
        let year = |t: &Value, k: &str| t[k].as_i64().map_or("—".into(), |y| y.to_string());
        let section = |s: &str| {
            let up = s == "看多";
            let (title, word, key) = if up { ("看好：買認購", "比現在高", "top_up") } else { ("不看好：買認售", "比現在低", "bottom_up") };
            let mut sec = Section::new(format!("{title}，放 {hold} 個交易日"));
            let (all, rows) = (picked(s), shown(s));
            let kept = if limit >= 10 { also("kept", s) } else { Vec::new() };
            for (k, c) in rows.iter().take(limit).chain(&kept).enumerate() {
                let id = c["stock_id"].as_str().unwrap_or("");
                let warrant = list_warrant(c, kind(s));
                let x = self.entry(id);
                let when = if k >= rows.len().min(limit) {
                    format!("（續看，{} 進名單）", self.list_day(c))
                } else if c["new"].as_bool() == Some(true) {
                    "（今天新進）".into()
                } else {
                    String::new()
                };
                sec = sec.fact(
                    format!("第 {} 名　{id} {}{when}", c["rank"].as_u64().unwrap_or(0), c["stock_name"].as_str().unwrap_or("")),
                    format!(
                        "{warrant}；一個月後{word}的機會 {}；燈號 {}{}",
                        num(&c["chance"]).map_or("—".into(), pct),
                        x.and_then(|x| x["light"].as_str()).unwrap_or("—"),
                        x.and_then(|x| rank_why(x, up, false)).map_or(String::new(), |w| format!("；{w}"))
                    ),
                    REFERENCE,
                );
            }
            if !lights.is_empty() {
                sec = sec.line(format!("名單照核心 AI 的名次挑；這 {} 檔裡{lt}的有 {} 檔。", all.len(), rows.len()));
            }
            if rows.iter().take(limit).chain(&kept).any(|c| c["futures"].as_f64().is_some()) {
                sec = sec.line(FUTURES_NOTE);
            }
            // 名單上只寫接下來一個月的燈號；頁面上畫成轉折燈（箭頭）的另外說明，免得「不看好」和「由下轉上」看起來互相矛盾
            if !kept.is_empty() {
                sec = sec.line(format!("續看的 {} 檔：進過名單，今天不在{}，但還在{}，所以先不用換；掉出去才離開名單。", kept.len(),
                    if up { "前 10 名" } else { "最後 10 名" }, if up { "前 20 名" } else { "最後 20 名" }));
            }
            let gone: Vec<String> = d["gone"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|g| g["side"].as_str() == Some(s))
                .map(|g| format!("{} {}（{}）", g["stock_id"].as_str().unwrap_or(""), g["stock_name"].as_str().unwrap_or(""),
                    g["rank"].as_u64().map_or("今天沒有排名".into(), |k| format!("第 {k} 名"))))
                .collect();
            if !gone.is_empty() && lights.is_empty() {
                sec = sec.line(format!("今天離開名單的：{}。", gone.join("、")));
            }
            for x in rows.iter().take(limit).chain(&kept).filter_map(|c| self.entry(c["stock_id"].as_str()?)) {
                if let Some(why) = arrow_why(x, self.st["as_of"].as_str().unwrap_or("")) {
                    sec = sec.line(format!("{} {}在頁面上是 {}：{why}", x["stock_id"].as_str().unwrap_or(""), x["name"].as_str().unwrap_or(""), light_of(x)));
                }
            }
            if rows.len() > limit {
                sec = sec.line(format!("只列前 {limit} 檔；共 {} 檔。", rows.len()));
            }
            let none = all.iter().filter(|c| c["leg"]["name"].as_str().is_none()).count();
            if none > 0 {
                sec = sec.line(format!("{none} 檔沒有符合條件的{}權證，照樣留在名單上（名單是挑股票，權證另外看）。", kind(s)));
            }
            sec = sec.line(format!(
                "檢驗（{}–{} 年，有歷史驗證）：{} 10 檔一個月後有 {} 上漲、{} 下跌，同一天全部股票是 {}、{}；{} 年以後是 {} 上漲、{} 下跌，全部股票是 {}、{}，差距比較小。",
                year(all_years, "from"),
                year(all_years, "to"),
                if up { "看好的" } else { "不看好的" },
                share(all_years, key),
                fell(all_years, key),
                share(all_years, "all_up"),
                fell(all_years, "all_up"),
                year(recent, "from"),
                share(recent, key),
                fell(recent, key),
                share(recent, "all_up"),
                fell(recent, "all_up"),
            ));
            if up {
                sec = sec.line(format!(
                    "看好是比其他股票強，不是一定會漲：檢驗裡這 10 檔一個月後平均 {}（全部股票平均 {}）。單買認購要股價真的漲才會賺。",
                    gain(all_years, "top_ret"),
                    gain(all_years, "all_ret")
                ));
            }
            if !up {
                sec = sec.line(format!(
                    "不看好是比其他股票弱，不是一定會跌：檢驗裡這 10 檔一個月後平均 {}（全部股票平均 {}）。單買認售要股價真的跌才會賺。",
                    gain(all_years, "bottom_ret"),
                    gain(all_years, "all_ret")
                ));
            }
            sec
        };
        let as_of = self.wt["as_of"].as_str().unwrap_or("");
        let pre = if lights.is_empty() { String::new() } else { format!("裡{lt}的股票") };
        let count = |s: &str| {
            let k = also("kept", s).len();
            format!("{} 檔{}", shown(s).len(), if k > 0 { format!("，另外續看 {k} 檔") } else { String::new() })
        };
        let headline = match side {
            Some(s) => format!(
                "{}（買{}權證）名單{pre}：今天 {}（核心 AI 挑的；{as_of} 的資料）。",
                if s == "看多" { "看好" } else { "不看好" },
                kind(s),
                count(s)
            ),
            None => format!(
                "操作建議的做多、做空名單{pre}（核心 AI 挑的，和權證名單相同；{as_of} 的資料）：看好 {}{}不看好 {}。",
                count("看多"),
                if also("kept", "看多").is_empty() { "、" } else { "；" },
                count("看空")
            ),
        };
        let mut r = BrainReply::new("list", headline);
        if side != Some("看空") {
            r = r.section(section("看多"));
        }
        if side != Some("看多") {
            // 不看好名單旁邊的參考（2026-12-24 起，使用者「附上當參考」）：問不看好那一邊時列出來，兩邊一起問時只說有
            let refs = also_reference(d, |id| self.light_ok(id, &lights));
            let short = section("看空");
            r = if refs.is_empty() {
                r.section(short)
            } else if side.is_some() && limit >= 10 {
                r.section(short).section(self.put_reference(&refs))
            } else {
                r.section(short.line(format!("另外有 {} 檔名次也在後面、買得到認售權證的（不在名單上），問「不看好的認售權證」會列出來當參考。", refs.len())))
            };
        }
        let mut how = Section::new("怎麼挑的").line(format!(
            "核心 AI（學過去例子的神經網路和決策樹，一起投票）每天把{} {n} 檔互相比（看股價走勢、營收、外資、融資等），由最看好排到最不看好；\
             前 10 名看好、最後 10 名不看好（2026-12-22 起，你決定換成核心 AI 挑的）。{}",
            range_text(d),
            d["range_from"].as_str().map_or(String::new(), |v| format!("{} 起從成交金額前 300 名裡挑（你決定的），以前從約 100 檔裡挑。", short_date(v, as_of)))
        ));
        if d["rank_as_of"].as_str().is_some_and(|v| v != as_of) {
            how = how.line(format!("這次用的是 {} 的排名（今天的沒有算出來）。", d["rank_as_of"].as_str().unwrap_or("")));
        }
        if let Some(t) = keep_text(&d["keep_tested"]) {
            how = how.line(t);
        }
        let same = self.st["light_rule"].as_str() == Some(airank::LIGHT_RULE);
        let how = how
            .line(if same {
                format!("旁邊的機會和燈號也是照這個排名換算的（同一把尺）：看好的是紅色系、不看好的是綠色系。{WHY_NOTE}")
            } else {
                "燈號和旁邊的機會這次照線圖比對（排名沒有接上），和名單是兩種算法，所以顏色可能不同。".to_string()
            })
            .line("每檔列那一邊可行機率最高的權證；權證貴不貴不影響挑哪幾檔（你要求的：只看方向）。可行機率不押方向，只看權證本身貴不貴，只供參考。");
        // 建議的問題：這次列出來的第一檔
        let first = shown(side.unwrap_or("看多")).first().and_then(|c| c["stock_id"].as_str()).map(|id| format!("{id} 怎麼樣"));
        let other = match side {
            Some("看多") => "不看好的認售權證",
            Some(_) => "看好的認購權證",
            None => "權證組合",
        };
        let mut r = r
            .section(how)
            .suggest(&first.into_iter().collect::<Vec<_>>())
            .suggest(&[other, "方向機率是什麼", "可行機率是什麼意思"])
            .uses(SLOT_LIGHT, true)
            .uses(SLOT_WARRANT, true)
            .uses(SLOT_DAYS, day_count(q).is_none_or(|n| n as i64 == hold));
        r.note = Some(ADVICE_NOTE.into());
        r
    }

    /// 不看好名單旁邊的參考：名次也在後面、燈號是綠色系、買得到認售權證的（權證步驟挑好的，和頁面同一份）
    fn put_reference(&self, refs: &[&Value]) -> Section {
        let mut sec = Section::new(format!("參考：名次也在後面、買得到認售權證的 {} 檔（不在不看好名單上）", refs.len()));
        for c in refs {
            let id = c["stock_id"].as_str().unwrap_or("");
            sec = sec.fact(
                format!("第 {} 名　{id} {}", c["rank"].as_u64().unwrap_or(0), c["stock_name"].as_str().unwrap_or("")),
                format!(
                    "{}；一個月後比現在低的機會 {}；燈號 {}",
                    list_warrant(c, "認售"),
                    num(&c["chance"]).map_or("—".into(), pct),
                    self.entry(id).and_then(|x| x["light"].as_str()).unwrap_or("—")
                ),
                REFERENCE,
            );
        }
        sec.line("名單上的股票常常沒有認售權證，所以另外列這幾檔（2026-12-24 起，你要求的）；名單和名次都沒有變。")
            .line("照名次由最後面往前找，燈號要是綠色系、有符合條件的認售權證，最多 10 檔；權證貴不貴不影響。機會和燈號有歷史驗證，「只挑買得到認售權證的」沒有另外驗證過，所以只當參考。")
    }

    /// 權證的問題：賣權（認售）、買權（認購）的名單，或認購＋認售一起買的權證組合。
    fn warrants(&self, q: &str) -> BrainReply {
        let side = side_of(q);
        if side.is_none() && has_any(q, PAIR_WORDS) {
            return self.warrant_pairs(q);
        }
        let mut r = self.lists(side, q);
        if has_any(q, &["賣權", "買權", "選擇權"]) || contains_word(q, "PUT") || contains_word(q, "CALL") {
            let mut sec = Section::new("").line(OPTION_NOTE);
            if let Some(s) = self.k.market_vol.as_ref().and_then(|m| m.options.as_ref()) {
                sec = sec.line(format!("臺指選擇權現在的價格：{s}。"));
            }
            r.sections.insert(0, sec);
        }
        r
    }

    /// 權證組合：同一檔股票的認購和認售一起買、張數配好（不押方向），可行機率高的在前。
    fn warrant_pairs(&self, q: &str) -> BrainReply {
        let Some(top) = self.wt["top"].as_array().filter(|a| !a.is_empty()) else {
            return BrainReply::new("list", "還沒有今天的權證組合（每晚的每日更新會產生）。").suggest(&["做多名單", "做空名單"]);
        };
        self.pairs(top, q)
    }

    /// 「下跌機會最高的股票」「15 天下跌前 10 名」：照一個月（或 30 個交易日）後上漲、下跌的機會排（有歷史驗證），
    /// 和個股燈號頁的「依上漲／下跌機會」排序相同。`asked` 是問到的天數：26 天以上看 30 個交易日後的機會，其他看一個月的，
    /// 不是 20、30 天的說清楚用的是哪一個期間（系統沒有驗證過的天數不另外算；一週的 2026-12-09 檢驗沒有通過）。
    /// 2026-12-08 以前「15／30 天前 10 名」照虛線（過去的例子）排，12-09 起不用。
    /// 可以加燈號條件（「深綠的股票有哪些」）；問到權證，另一段列出每檔那一邊可行機率最高的權證（僅供參考）。
    fn chance_rank(&self, up: bool, q: &str, asked: Option<usize>) -> BrainReply {
        let (word, verb) = if up { ("上漲", "漲") } else { ("下跌", "跌") };
        let h30 = asked.is_some_and(|d| d >= 26);
        let (key, label_key, span) = if h30 { ("up30", "up30_label", "30 個交易日") } else { ("up", "up_label", "一個月（20 個交易日）") };
        let kind = if up { "認購" } else { "認售" };
        let (lights, warrant) = (lights_of(q), asks_warrant(q));
        let lt = show_all(&lights);
        let ids: Vec<String> = match self.cc["stocks"].as_object() {
            Some(m) if !m.is_empty() => m.keys().cloned().collect(),
            _ => page_stocks(&self.st).filter_map(|x| x["stock_id"].as_str().map(String::from)).collect(),
        };
        let mut rows: Vec<(String, f64, &Value)> = ids
            .iter()
            .filter(|id| self.light_ok(id, &lights))
            .filter_map(|id| {
                let x = self.entry(id)?;
                let u = num(&x["prob"][key])?;
                Some((id.clone(), if up { u } else { 1.0 - u }, x))
            })
            .collect();
        let as_of = self.st["as_of"].as_str().unwrap_or("");
        if rows.is_empty() {
            return BrainReply::new(
                "rank",
                if lights.is_empty() { "還沒有今天的上漲、下跌機會（每晚的每日更新會產生）。".to_string() } else { format!("今天沒有{lt}的股票（{as_of} 的資料）。") },
            );
        }
        // 機會一樣時照核心 AI 的名次（往下跌排時從最後一名起），再照股票代號
        let place = |x: &Value| num(&x["prob"]["up_rank"]).map_or(0.0, |r| if up { r } else { -r });
        rows.sort_by(|a, b| {
            b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal).then(place(a.2).total_cmp(&place(b.2))).then(a.0.cmp(&b.0))
        });
        // 有歷史驗證的最高值（反向 ETF 這類「僅供參考」的另外說）
        let best = rows.iter().filter(|r| label(&r.2["prob"][label_key], VERIFIED) == VERIFIED).map(|r| r.1).reduce(f64::max);
        let (top_id, top_p, top_x) = (rows[0].0.clone(), rows[0].1, rows[0].2);
        let total = rows.len();
        rows.truncate(top_n(q).unwrap_or(10));
        let mut list = Section::new(format!("{span}後{word}的機會"));
        let mut warrants = Section::new(format!("對應的{kind}權證（每檔可行機率最高的一檔）"));
        let mut no_warrant = false;
        for (id, p, x) in &rows {
            let name = format!("{id} {}", x["name"].as_str().unwrap_or(""));
            list = list.fact(name.clone(), format!("{}；燈號 {}", pct(*p), light_of(x)), label(&x["prob"][label_key], VERIFIED));
            if warrant {
                let w = self.best_warrant(id, up);
                no_warrant |= w.is_none();
                warrants = warrants.fact(name, w.unwrap_or_else(|| format!("沒有符合條件的{kind}權證")), REFERENCE);
            }
        }
        let first: Vec<String> = rows.iter().take(3).map(|r| format!("{} {}", r.0, r.2["name"].as_str().unwrap_or("")).trim().to_string()).collect();
        let first = if rows.len() > 3 { format!("前 3 名 {}；", first.join("、")) } else { String::new() };
        let verified = |b: f64| format!("最高 {}{}", pct(b), if b <= 0.5 { format!("，沒有一檔{word}的機會超過一半") } else { String::new() });
        let pre = if lights.is_empty() { String::new() } else { format!("{lt}的股票有 {total} 檔；") };
        let when = if h30 { "30 個交易日" } else { "一個月" };
        let headline = match best {
            Some(b) if b >= top_p => format!("{pre}{when}後{word}機會最高的 {} 檔（{as_of} 的資料）：{first}{}。", rows.len(), verified(b)),
            _ => format!(
                "{pre}{when}後{word}機會最高的 {} 檔（{as_of} 的資料）：第一名 {top_id} {} {}（僅供參考）{}。",
                rows.len(),
                top_x["name"].as_str().unwrap_or(""),
                pct(top_p),
                best.map(|b| format!("；有歷史驗證的{}", verified(b))).unwrap_or_default()
            ),
        };
        let same = self.st["light_rule"].as_str() == Some(airank::LIGHT_RULE);
        let mut how = Section::new("怎麼看").line(format!(
            "{}機會只分幾個等級，很多檔一樣，一樣的照{}排（和個股燈號頁「依{when}後{word}的機會」排序相同）。",
            if same { "機會照核心 AI 的名次換算（2026-12-22 起，和燈號、名單同一把尺）；" } else { "" },
            if same { "核心 AI 的名次" } else { "股票代號" }
        ));
        if let Some(d) = asked.filter(|d| *d != 20 && *d != 30) {
            how = how.line(format!(
                "你問的是 {d} 天；系統只有一個月（20 個交易日）和 30 個交易日後的機會有歷史驗證（一週的 2026-12-09 檢驗沒有通過），所以這裡照{span}後的機會排。"
            ));
        }
        how = how.line("只放接下來的機會；以前「15／30 天前 10 名」照虛線（過去最像的一段）排，那是過去的例子，2026-12-09 起不用。");
        let how = if warrant {
            self.warrant_lines(how, up, no_warrant)
        } else {
            let list = if up { "做多名單" } else { "做空名單" };
            how.line(if self.wt["directional"]["rule"].as_str() == Some(RULE) && same {
                format!("「{list}」就是同一個排名的{} 10 名，另外列出每檔對應的權證。", if up { "前" } else { "最後" })
            } else if self.wt["directional"]["rule"].as_str() == Some(RULE) {
                format!("「{list}」是另一種排法：核心 AI 和同一天其他股票比，不照這裡的機會排。")
            } else {
                format!("想買賣權證的，看「{list}」：那份名單還要權證划算。")
            })
        };
        let mut r = BrainReply::new("rank", headline)
            .section(list)
            .section(warrants)
            .section(how)
            .suggest(&[
                if h30 { format!("{word}機會最高的股票") } else { format!("30 天{word}前 10 名") },
                (if up { "做多名單" } else { "做空名單" }).to_string(),
                format!("會{verb}的機會準不準"),
            ])
            .uses(SLOT_LIGHT, true)
            .uses(SLOT_WARRANT, true)
            // 問到別的天數時，上面已經說了用的是哪一個期間
            .uses(SLOT_DAYS, true);
        if warrant {
            r.note = Some(ADVICE_NOTE.into());
        }
        r
    }

    /// 燈號條件：沒問燈號都算；問了只留那幾種燈的股票
    fn light_ok(&self, id: &str, lights: &[&str]) -> bool {
        lights.is_empty() || self.entry(id).and_then(|x| x["light"].as_str()).is_some_and(|l| lights.contains(&l))
    }

    /// 這檔股票那一邊可行機率最高的權證（`warrants_top.json` 每檔的前 5 名，第一名就是名單會用的那一檔）；沒有符合條件的是 None
    fn best_warrant(&self, id: &str, up: bool) -> Option<String> {
        let w = self.wt["directional"]["each"][id][if up { "calls" } else { "puts" }].as_array()?.first()?;
        let f = num(&w["feasibility"]);
        let about: Vec<String> =
            [w["code"].as_str().map(|v| format!("代號 {v}")), w["last_day"].as_str().map(|v| format!("到期 {v}"))].into_iter().flatten().collect();
        Some(format!(
            "{}{}，可行機率 {}",
            w["name"].as_str().unwrap_or("—"),
            if about.is_empty() { String::new() } else { format!("（{}）", about.join("、")) },
            f.map_or("—".into(), pct)
        ))
    }

    /// 排行附上權證時的說明：權證怎麼挑、沒有權證的原因、照名單的規則今天有哪幾檔
    fn warrant_lines(&self, how: Section, up: bool, no_warrant: bool) -> Section {
        let d = &self.wt["directional"];
        let (side, list, trend) = if up { ("看多", "做多名單", "紅色系燈號") } else { ("看空", "做空名單", "綠色系燈號") };
        let mut how = how.line(format!(
            "權證是每檔可行機率最高的一檔（和{list}同樣的挑法）；可行機率只看權證本身貴不貴，不押方向，只供參考，不影響{list}（你要求的：只看方向）。"
        ));
        if !d["each"].is_object() {
            return how.line("還沒有今天的權證資料（每晚的每日更新會產生）。");
        }
        if no_warrant {
            how = how.line("「沒有符合條件的權證」：這檔的權證都到期太近、履約價離現價太遠、太少人買賣，或買賣價差太大。");
        }
        let names: Vec<String> = d["top"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|c| c["side"].as_str() == Some(side))
            .map(|c| format!("{} {}", c["stock_id"].as_str().unwrap_or(""), c["stock_name"].as_str().unwrap_or("")))
            .collect();
        if d["rule"].as_str() == Some(RULE) {
            return how.line(format!(
                "{list}是另一種排法：核心 AI 和同一天其他股票比，不照這裡的機會排；今天是這 {} 檔：{}。",
                names.len(),
                names.join("、")
            ));
        }
        how.line(if names.is_empty() {
            format!("照{list}的規則（{trend}、有符合條件的權證、一個月的方向機率排前 10），今天沒有股票。")
        } else {
            format!("照{list}的規則（{trend}、有符合條件的權證、一個月的方向機率排前 10），今天有 {} 檔：{}。", names.len(), names.join("、"))
        })
    }

    fn turn_list(&self, q: &str) -> BrainReply {
        let mut near: Vec<&Value> =
            self.st["stocks"].as_array().into_iter().flatten().filter(|x| num(&x["prob"]["turn5"]).is_some() && x["position"].is_object()).collect();
        near.sort_by(|a, b| num(&b["prob"]["turn5"]).partial_cmp(&num(&a["prob"]["turn5"])).unwrap_or(std::cmp::Ordering::Equal));
        let top = near.first().copied();
        let hits: Vec<&Value> = near.iter().copied().filter(|x| num(&x["prob"]["turn5"]).is_some_and(|v| v >= TURN_P)).collect();
        let mut s = Section::new(format!("一週內（5 個交易日）確認轉向的機會 {} 以上", pct(TURN_P)));
        for x in &hits {
            let p = &x["prob"];
            let dir = if x["position"]["from_high"].as_bool() == Some(true) { "由跌轉漲 ↑" } else { "由漲轉跌 ↓" };
            s = s.fact(
                format!("{} {}", x["stock_id"].as_str().unwrap_or(""), x["name"].as_str().unwrap_or("")),
                format!("{dir}：一週內 {}、一個月內 {}", pct(num(&p["turn5"]).unwrap_or(f64::NAN)), num(&p["turn"]).map_or("—".into(), pct)),
                label(&p["turn5_label"], REFERENCE),
            );
        }
        let headline = if hits.is_empty() {
            format!("今天沒有一週內確認轉向機會 {} 以上的股票。", pct(TURN_P))
        } else {
            let up = hits.iter().filter(|x| x["position"]["from_high"].as_bool() == Some(true)).count();
            format!("一週內可能確認轉向的股票有 {} 檔：由跌轉漲 {up} 檔、由漲轉跌 {} 檔。", hits.len(), hits.len() - up)
        };
        if hits.is_empty()
            && let Some(x) = top
        {
            s = s.line(format!(
                "機會最高的是 {} {}（{}）。",
                x["stock_id"].as_str().unwrap_or(""),
                x["name"].as_str().unwrap_or(""),
                pct(num(&x["prob"]["turn5"]).unwrap_or(f64::NAN))
            ));
        }
        s = s.line("確認轉向：漲跌超過這檔股票正常的波動，才算從上漲變下跌（或反過來）。");
        // 有歷史驗證的就是頁面上的轉折燈（和 turning 相同的門檻）
        let lit = hits.iter().filter(|x| turning(x).is_some()).count();
        if lit > 0 {
            s = s.line(if lit == hits.len() {
                "這幾檔在頁面上的燈號是半紅半綠加箭頭的轉折燈：↓由上轉下、↑由下轉上。".to_string()
            } else {
                format!("其中 {lit} 檔有歷史驗證，在頁面上的燈號是半紅半綠加箭頭的轉折燈：↓由上轉下、↑由下轉上。")
            });
        }
        let first: Vec<String> = hits.iter().take(2).filter_map(|x| x["stock_id"].as_str().map(|id| format!("{id} 怎麼樣"))).collect();
        BrainReply::new("turn", headline)
            .section(s)
            .suggest(&first)
            .suggest(&["轉折是什麼意思", "大盤現在怎樣"])
            .uses(SLOT_DAYS, day_count(q).is_none_or(|n| n == 5 || n == 7))
    }

    // ---------------------------------------------------------------- 準不準、健康、學了什麼

    fn accuracy(&self) -> BrainReply {
        let ledger = &self.k.ledger;
        let total: i64 = ledger.iter().map(|l| l.total).sum();
        let resolved: i64 = ledger.iter().map(|l| l.resolved).sum();
        let since = ledger.iter().map(|l| l.first.as_str()).min().or_else(|| self.pt["ledger"]["since"].as_str());
        let count = match (total, resolved) {
            (0, _) => "還沒有上線對帳的紀錄（大腦還沒重讀資料，或對帳還沒開始）。".to_string(),
            (_, 0) => format!("上線對帳從 {} 開始，記了 {} 筆，還沒有到期的。", since.unwrap_or("—"), thousands(total)),
            _ => format!("上線對帳從 {} 開始，記了 {} 筆，已到期 {} 筆。", since.unwrap_or("—"), thousands(total), thousands(resolved)),
        };
        // 第一句先說哪些準、哪些不準；筆數放後面
        let mut say = Section::new("一樣一樣說");
        let mut headline = count.clone();
        if let Some(p) = self.plan.as_ref().filter(|p| !p.sure.is_empty()) {
            let wait = if p.sure.contains(crate::plan::WAITING) { "上線以後的成績還在等答案。" } else { "" };
            headline = format!("挑股票：以前的檢驗比隨便挑準。大盤會漲還是會跌：猜不準。{wait}");
            say = say.fact("挑股票（看好、不看好的名單）", p.sure.clone(), VERIFIED);
        }
        if let Some(t) = tally_line(&self.n5) {
            say = say.fact("大盤的燈號", t, "");
        }
        if let Some(p) = self.plan.as_ref().filter(|p| !p.legs_sure.is_empty()) {
            say = say.fact("權證", p.legs_sure.clone(), "");
        }
        let mut done = Section::new("已到期的：頁面說的機會 → 實際發生的比例");
        if headline != count {
            done = done.line(count);
        }
        for l in ledger.iter().filter(|l| l.resolved > 0) {
            done = done.fact(
                l.kind.clone(),
                format!(
                    "說 {} → 實際 {}（{} 筆{}）",
                    l.resolved_p.map_or("—".into(), pct),
                    l.resolved_hit.map_or("—".into(), pct),
                    l.resolved,
                    l.base.map(|b| format!("；平常 {}", pct(b))).unwrap_or_default()
                ),
                "",
            );
        }
        if !done.facts.is_empty() {
            done = done.line("筆數少的時候差很多也正常；要累積夠多才看得出準不準。");
        }
        let mut when = Section::new("什麼時候有結果");
        if let Some((date, kind)) = ledger
            .iter()
            .filter(|l| l.resolved < l.total)
            .filter_map(|l| Some((add_trading_days(NaiveDate::parse_from_str(&l.first, "%Y-%m-%d").ok()?, l.horizon), l.kind.as_str())))
            .min()
        {
            when = when.line(format!("最早一批約 {date} 前後到期（{kind}）。"));
        }
        if let Some(ready) = self.lc["kinds"].as_object().and_then(|m| m.values().filter_map(|v| v["ready_by"].as_str()).min()) {
            when = when.line(format!(
                "自動校正要累積 10 段才判斷要不要調整，最早約 {} 前後；在那之前頁面上的數字不調整。",
                &ready[..7.min(ready.len())]
            ));
        }
        let mut hist = Section::new("上線前的歷史驗證").line(
            "頁面上標「有歷史驗證」的數字，算法都事先寫好規則、用過去的資料檢驗過（例如說 60% 的時候，實際也約 60%）；標「僅供參考」的沒有通過或還沒驗證。",
        );
        for e in self.k.experiments.iter().filter(|e| e.section == "結論摘要") {
            hist = hist.fact(e.name.clone(), e.result.clone(), "");
        }
        BrainReply::new("accuracy", headline)
            .section(say)
            .section(done)
            .section(when)
            .section(hist)
            .suggest(&["自動校正是什麼意思", "你學了什麼", "系統健康嗎"])
    }

    fn health(&self) -> BrainReply {
        let ds = &self.ds;
        let daily = if ds["running"].as_bool() == Some(true) {
            "正在執行".to_string()
        } else if ds["ok"].as_bool() == Some(true) {
            format!("全部成功（{} 完成）", ds["finished"].as_str().unwrap_or("—"))
        } else if let Some(f) = ds["failed"].as_array().filter(|f| !f.is_empty()) {
            format!("有失敗的步驟：{}", f.iter().filter_map(Value::as_str).collect::<Vec<_>>().join("、"))
        } else {
            "沒有紀錄".to_string()
        };
        let c = &self.cs["counts"];
        let counts = format!(
            "一致 {}、提醒 {}、不一致 {}",
            c["一致"].as_i64().unwrap_or(0),
            c["提醒"].as_i64().unwrap_or(0),
            c["不一致"].as_i64().unwrap_or(0)
        );
        let mut s = Section::new("系統狀態")
            .fact("每晚的每日更新", daily.clone(), "")
            .fact(format!("一致性檢查（{} 的資料）", self.cs["as_of"].as_str().unwrap_or("—")), counts, "");
        if let Some(d) = &self.k.latest_day {
            s = s.fact("最新交易日", d.clone(), "");
        }
        s = s.fact(
            "大腦上次重讀資料",
            if self.k.learned_at.is_empty() { "還沒有".to_string() } else { self.k.learned_at.clone() },
            "",
        );
        let mut notes = Section::new("要注意的");
        for x in self.cs["checks"].as_array().into_iter().flatten().filter(|x| x["status"].as_str() != Some("一致")) {
            notes = notes.line(format!(
                "{}：{}：{}",
                x["status"].as_str().unwrap_or(""),
                x["name"].as_str().unwrap_or(""),
                x["detail"].as_str().unwrap_or("")
            ));
        }
        let ok = ds["ok"].as_bool() == Some(true) && c["不一致"].as_i64().unwrap_or(0) == 0;
        BrainReply::new(
            "health",
            if ok { "系統正常：每日更新全部成功，各分頁的數字沒有不一致。" } else { "系統有要注意的地方，見下面。" },
        )
        .section(s)
        .section(notes)
        .suggest(&["你學了什麼", "系統準不準"])
    }

    fn learned(&self) -> BrainReply {
        let k = &self.k;
        if k.learned_at.is_empty() {
            return BrainReply::new("learned", "我還沒有重讀過資料。")
                .section(Section::new("").line("每晚的每日更新最後會重讀一次；也可以手動執行 fincial brain learn。"))
                .suggest(&["你會回答什麼"]);
        }
        let mut db = Section::new("資料庫（重讀的時候掃過每個資料表）");
        let mut main: Vec<&TableFact> = k.tables.iter().filter(|t| t.rows >= 100_000).collect();
        main.sort_by_key(|t| std::cmp::Reverse(t.rows));
        for t in &main {
            let range = match (&t.first, &t.last) {
                (Some(f), Some(l)) => format!("，{}～{}", &f[..10.min(f.len())], &l[..10.min(l.len())]),
                _ => String::new(),
            };
            let stocks = t.stocks.map(|n| format!("，{} 檔", thousands(n))).unwrap_or_default();
            db = db.fact(t.label.clone(), format!("{} 筆{range}{stocks}", thousands(t.rows)), "");
        }
        if k.tables.len() > main.len() {
            db = db.line(format!("另外還有 {} 個比較小的資料表。", k.tables.len() - main.len()));
        }
        let mut models = Section::new("模型（怎麼訓練）");
        for m in &k.models {
            models = models.fact(
                m.name.clone(),
                format!(
                    "{}{}{}",
                    trained_text(m),
                    match m.passed {
                        Some(true) => "，檢查通過",
                        Some(false) => "，檢查沒通過，頁面不用它",
                        None => "",
                    },
                    m.next.as_deref().map(|d| format!("；約 {d} 重訓")).unwrap_or_default()
                ),
                "",
            );
        }
        models = models
            .line("預測模型照驗證過的規則，每 30 天用全部歷史資料重新訓練一次（每晚的每日更新會檢查到期了沒）。")
            .line("大腦不另外訓練新的預測模型：沒有事先寫好規則、用過去資料驗證過的模型，不能放上頁面。");
        BrainReply::new("learned", format!("我在 {} 重讀了全部資料（花了 {:.0} 秒）。", k.learned_at, k.seconds))
            .section(Section { title: "這次學到的".into(), facts: Vec::new(), lines: k.report.clone() })
            .section(db)
            .section(models)
            .suggest(&["系統健康嗎", "系統準不準", "技術指標有用嗎"])
    }

    // ---------------------------------------------------------------- 實驗紀錄

    /// 問題和實驗紀錄比對：名稱裡有問題的詞 3 分；規則或段落裡有，英文詞（例如 RSI）2 分、中文的兩個字 1 分。
    /// 回傳 (第幾項, 分數)，高的在前，最多 4 項。
    fn search_experiments(&self, q: &str) -> Vec<(usize, i32)> {
        let terms = query_terms(q);
        if terms.is_empty() {
            return Vec::new();
        }
        let mut hits: Vec<(usize, i32)> = self
            .k
            .experiments
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let (name, rest) = (normalize(&e.name), normalize(&format!("{} {}", e.rule, e.section)));
                let score = |t: &String| match (name.contains(t.as_str()), rest.contains(t.as_str())) {
                    (true, _) => 3,
                    (false, true) if t.is_ascii() => 2,
                    (false, true) => 1,
                    _ => 0,
                };
                (i, terms.iter().map(score).sum())
            })
            .filter(|&(_, s)| s >= 2)
            .collect();
        hits.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        hits.truncate(4);
        hits
    }

    fn experiments(&self, hits: &[(usize, i32)]) -> BrainReply {
        let first = &self.k.experiments[hits[0].0];
        let mut r = BrainReply::new(
            "experiments",
            format!("實驗紀錄裡最接近的是「{}」：{}。", first.name, verdict_text(&first.verdict)),
        );
        for &(i, _) in hits {
            let e = &self.k.experiments[i];
            let mut s = Section::new(format!("{}（{}）", e.name, e.section)).fact("結果", shorten(&e.result, 220), "");
            if !e.rule.is_empty() {
                s = s.line(format!("規則：{}", shorten(&e.rule, 220)));
            }
            r = r.section(s);
        }
        r.sections.push(Section::new("").line("每個實驗都在執行前寫好規則和門檻，完整紀錄在 docs/EXPERIMENTS.md。"));
        r.suggest(&["系統準不準", "你學了什麼"])
    }

    // ---------------------------------------------------------------- 說明

    fn books(&self) -> BrainReply {
        let b = &self.k.books;
        let lib = self.dir.as_ref().map(|d| crate::library::summary(d)).unwrap_or_default();
        let dev = dev_book_count(&b.scope).map_or("開發時讀過一些書".to_string(), |n| format!("開發時讀過和投資有關的約 {n} 本"));
        let mine = if lib.total == 0 {
            "書庫裡還沒有書（可以到「讀書」分頁上傳）".to_string()
        } else {
            let wait = if lib.waiting > 0 { format!("，還有 {} 份排隊或讀取中", lib.waiting) } else { String::new() };
            format!("書庫裡系統自己讀完了 {} 份{wait}", lib.read)
        };
        let count = format!("{dev}（讀書筆記）；{mine}。");
        if b.summary.is_empty() && b.items.is_empty() {
            return BrainReply::new("books", count)
                .section(Section::new("").line("開發時的讀書筆記（docs/BOOKS.md）這裡找不到；每晚重讀資料時會一起讀，也可以手動執行 fincial brain learn。"))
                .suggest(&["書庫", "你學了什麼"]);
        }
        let mut how = Section::new("");
        if !b.scope.is_empty() {
            how = how.line(b.scope.clone());
        }
        how = how
            .line(match b.date.as_deref() {
                Some(d) => format!("開發時（{d}）讀書的是幫忙寫程式的 Claude，回答用的是讀完寫下的筆記和檢驗紀錄。"),
                None => "開發時讀書的是幫忙寫程式的 Claude，回答用的是讀完寫下的筆記和檢驗紀錄。".to_string(),
            })
            .line("書庫是系統自己讀：上傳的檔讀出文字、理解、自己出題考自己，答對率變好才採用；書裡的規則先登記再用台股資料檢驗。")
            .line("書裡的方法要先變成可以算的數字，在台股過去的資料上事先設定規則再檢驗，通過的才放進系統。");
        let mut r = BrainReply::new("books", count).section(how);
        if !b.summary.is_empty() {
            r = r.section(b.summary.iter().fold(Section::new("一句話"), |s, l| s.line(l.clone())));
        }
        if !b.items.is_empty() {
            let items = b.items.iter().fold(Section::new("每本書在這個系統的結果（✅ 有用或和書一致，❌ 沒用）"), |s, it| {
                let res: Vec<&str> = it.results.iter().map(|r| r.trim_end_matches('。')).collect();
                let res = if res.is_empty() { "沒有檢驗".to_string() } else { res.join("；") };
                s.line(format!("{}：{res}。", it.title))
            });
            r = r.section(items);
        }
        r.suggest(&["書庫", "Graham 有用嗎", "技術指標有用嗎"])
    }

    // ---------------------------------------------------------------- 書庫

    /// 書庫和閉環的狀態（「書庫」「AI 核心」「閉環」「自我改進」）
    /// 股市預測每晚自己再進化：昨晚做了什麼、第幾代、主要在看什麼、比原來準不準（docs/preregistration/stock_think_live.md）
    fn think_status(&self) -> BrainReply {
        use crate::stockthink::{evolve, judge, night};
        let v = self.dir.as_ref().and_then(|d| read_json(&d.join(night::OUT))).unwrap_or_default();
        if v["generation"].is_null() {
            return BrainReply::new("think", "股市預測自己再進化：還沒開始，下一個交易日晚上的更新會第一次跑。");
        }
        let head = match (v["use"]["on"] == true, v["on"] == true) {
            (true, true) => "名單已經加上核心 AI 自己寫的公式；它每晚看最新的資料繼續想、繼續對答案，變差會自己換回原來的。",
            (true, false) => "核心 AI 自己寫的公式，從下一個交易日晚上的名單開始用；它每晚看最新的資料繼續想、繼續對答案，變差會自己換回原來的。",
            _ => "核心 AI 每晚看最新的資料、自己寫新公式、自己對答案；現在先在旁邊一起排名，名單還是原來的，不比原來差才會自己換上。",
        };
        let two = |k: &str| {
            let (a, b) = (v["exam"][k][0].as_f64().unwrap_or(f64::NAN), v["exam"][k][1].as_f64().unwrap_or(f64::NAN));
            format!("上漲 {} → {}、下跌 {} → {}", pct1(a), pct1(b), pct1(1.0 - a), pct1(1.0 - b))
        };
        let years: Vec<(i64, f64)> = v["exam"]["by_year"].as_array().into_iter().flatten().filter_map(|y| Some((y[0].as_i64()?, y[1].as_f64()?))).collect();
        let worse: Vec<String> = years.iter().filter(|y| y.1 < 0.0).map(|y| y.0.to_string()).collect();
        let mut r = BrainReply::new("think", head)
            .section(night::summary(&v).into_iter().fold(Section::new("現在"), Section::line))
            .section(
                Section::new("怎麼自己進化（每晚自動，不用下指令）")
                    .line(format!("讀最新的資料 → 用現任的公式排名 → 對到期的答案 → 想 {} 個新公式，和以前想過的一起比 → 用最新的答案重寫一代。", v["a_night"]))
                    .line(format!("換下一代看答案，不看日曆：每 {} 個考試日推出一個挑戰者；比現任準、現任變差、或做滿一年才換。", evolve::EVERY))
                    .line(format!(
                        "換上名單：對過 {} 天的答案、平均不比原來差。換上以後兩邊照記：滿 {} 天平均差 {:.0} 個百分點以上，或滿 {} 天平均比原來差，就自己換回來。",
                        judge::TO_START,
                        judge::FAR_WORSE.0,
                        -100.0 * judge::FAR_WORSE.1,
                        judge::WORSE
                    )),
            )
            .section(
                Section::new(format!("回頭考試（{} 年以後 {} 個考試日，照日期切、不偷看；一個月後）", v["exam"]["from"], v["exam"]["days"]))
                    .fact("看好的 10 檔", two("good_up"), "")
                    .fact("不看好的 10 檔", two("bad_up"), "")
                    .line(format!("{} 年裡 {} 年排得比原來準、{} 年比較差（{}）。", years.len(), years.len() - worse.len(), worse.len(), worse.join("、"))),
            );
        let made: Vec<String> = v["decisions"].as_array().into_iter().flatten().take(5).filter_map(|d| Some(format!("{} {}", d[0].as_str()?, d[1].as_str()?))).collect();
        if !made.is_empty() {
            r = r.section(made.into_iter().fold(Section::new("它做過的決定"), Section::line));
        }
        r.as_of = v["as_of"].as_str().map(String::from);
        r.note = Some("公式只說明它看到什麼，不是漲跌的原因。這是機會，不是買賣建議。".into());
        r
    }

    fn library_status(&self) -> BrainReply {
        let Some(dir) = &self.dir else {
            return BrainReply::new("library", "這裡沒有書庫（只有網頁版、桌面版有）。");
        };
        let s = crate::library::summary(dir);
        let core = s.core_last.first();
        let core_text = match core {
            Some(c) if c.generation > 0 => format!("找書的 AI 核心是第 {} 代", c.generation),
            _ => "找書的 AI 核心還沒上線（只照字找段落）".to_string(),
        };
        let head = if s.total == 0 {
            format!("書庫還沒有書；{core_text}。到「讀書」分頁上傳任何語言的 PDF、EPUB、Word、網頁或圖片（也可以一次選整個資料夾），讀完就會開始自我改進。")
        } else {
            let wait = if s.waiting > 0 { format!("，還有 {} 份在排隊或正在讀", s.waiting) } else { String::new() };
            format!("書庫有 {} 份資料，讀完 {} 份{wait}；{core_text}。", s.total, s.read)
        };
        let mut r = BrainReply::new("library", head).section(
            Section::new("閉環：感知 → 決策 → 行動")
                .line("感知：上傳的檔讀出文字（PDF、掃描檔 OCR、EPUB、Word、網頁、各種語言），切章節段落，找出重點詞、名詞解釋、中外文對照、像選股規則的句子。")
                .line("決策：自己出題考自己（A 半用來挑設定、B 半決定採不採用）；AI 核心每一輪從上一代接著學，上一代答錯的題目加重，B 半贏了才換上去；書裡的規則先登記，再用台股資料檢驗一次。")
                .line("怎麼自我進化（自動的，不用下指令）：每一圈用現在的配方和 5 個改過的配方各學一次，先用 A 半的一部分題目（A2）挑出最好的，再用 B 半決定換不換。哪種改法比較常贏會記下來，下次多試；連續 3 圈沒換代，就一次多改 2～3 個地方。")
                .line("什麼時候跑：平日和每晚更新一起跑，另外每天凌晨（02:00–05:59）看一次；沒有新書、新回饋，設定也沒換就不跑。到頂以後（連續 5 圈沒換代、B 半答對率 97% 以上）一週最多一次。新書照樣馬上讀、馬上找得到。")
                .line("考題（2026-12-23 改公平）：同一句問題只問一次、別的段落也答得對的算對、沒有內容的標題不考；以前的答對率是舊考題的，不能和現在的直接比。")
                .line("行動：採用過關的設定，用書庫回答問題；你按的「有幫助／不是我要的」和改問的說法，變成下一輪的資料，一輪接一輪。")
                .line("這裡說的是找書的 AI 核心；股市預測那一邊每晚也會自己再進化，問「股市預測怎麼自己進化」。"),
        );
        if let Some(last) = &s.last_round {
            let mut sec = Section::new(format!("最近一輪（{}，{}）", last.at, last.trigger))
                .fact("考了幾題", format!("{} 題（{} 本、{} 段）", last.questions, last.books, last.passages), "")
                .fact("B 半答對率（答案在前 3 段）", format!("{:.1}% → {:.1}%", last.before.b.recall() * 100.0, last.after.b.recall() * 100.0), "")
                .fact("規則", format!("登記 {} 條、檢驗過 {} 條、通過歷史檢驗 {} 條", s.rules_registered, s.rules_tested, s.rules_passed), "");
            for d in last.decisions.iter().take(6) {
                sec = sec.line(d.clone());
            }
            r = r.section(sec);
        }
        let mut me = Section::new("大腦自己檢查");
        if let Some(t) = &s.selftest {
            me = me.fact("固定考題", format!("{}/{} 題答對種類（{}）", t.passed, t.total, t.at), "");
        }
        if let Some(c) = &s.recheck {
            me = me.fact("以前問不到的問題", format!("{} 題裡現在會 {} 題（{}）", c.total, c.answered, c.at), "");
        }
        me = me.fact("學到的換個說法", format!("{} 個", s.rephrases), "").fact("採用的對照詞、回饋加減分", format!("{} 組、{} 則", s.aliases, s.boosts), "");
        r = r.section(me);
        if !s.core_genome.is_empty() {
            r = r.section(Section::new("現在用的配方").line(s.core_genome.clone()));
        }
        r.note = Some("這些都是規則和一個純 Rust 寫的小神經網路（fincial-nn，沒有外部套件），不是 Claude；書的內容是書的說法，僅供參考。".into());
        r.suggest(&["讀了多少書", "你會回答什麼"])
    }

    /// 從書庫的書找答案：「X 是什麼」先找名詞解釋；再找最相關的段落。問題的詞在段落裡不到 6 成就回 None（不硬湊）。
    fn library_reply(&self, q: &str) -> Option<BrainReply> {
        use crate::library::{self, text::clip};
        let dir = self.dir.as_ref()?;
        let lib = library::library(dir);
        if lib.books.is_empty() {
            return None;
        }
        let reg = library::load_registry(dir);
        let tested = |book: &str, text: &str| -> Option<String> {
            reg.tests.iter().find(|t| t.passed.is_some() && t.sources.iter().any(|s| s.book == book && text.contains(s.sentence.trim_end_matches('。')))).map(|t| t.verdict())
        };
        if library::rerank::asks_definition(q) {
            let defs = library::definitions_of(&lib, q);
            if let Some((b, d)) = defs.first() {
                let mut r = BrainReply::new("library_definition", format!("《{}》這樣解釋「{}」：{}", b.title, d.term, clip(&d.text, 120)));
                let mut sec = Section::new("書裡的解釋（僅供參考）");
                for (b2, d2) in defs.iter().take(3) {
                    sec = sec.line(format!("《{}》{}：{}", b2.title, place(b2, d2.passage), clip(&d2.text, 120)));
                    r.refs.push(BookRef { book: b2.id.clone(), passage: d2.passage as u32 });
                }
                r = r.section(sec);
                r.note = Some(LIBRARY_NOTE.into());
                return Some(r.suggest(&["書庫", "讀了多少書"]));
            }
        }
        let hits = library::search_in(&lib, q, 5);
        // 沒有說要找書的：那一段要真的和問題有關，沒有就說不會（docs/preregistration/library_unsure.md）；說了「書裡」的照字找
        let named = has_any(q, BOOK_WORDS);
        let related = |h: &library::Hit| {
            if named {
                return h.coverage >= LIBRARY_MIN_COVERAGE;
            }
            let field = library::mind::about_investing(&h.text) || ["維基百科", "RSS"].iter().any(|w| h.title.starts_with(w));
            (h.coverage >= SURE_WORDS && field) || library::like(&lib, q, h).is_some_and(|v| v >= SURE_LIKE)
        };
        // 問的是買賣（「現在可以進場嗎」），書裡那一段也要在講投資：書庫什麼書都有，曾經拿講感情的書來回答
        let trade = has_any(q, ADVICE_WORDS) && !has_any(q, BOOK_WORDS);
        let good: Vec<&library::Hit> = hits.iter().filter(|h| related(h) && (!trade || about_investing(&h.text))).take(3).collect();
        let top = good.first()?;
        let book = lib.book(&top.book)?;
        let mut r = BrainReply::new(
            "library_answer",
            format!("書庫裡《{}》{}有談到：{}", top.title, place(book, top.passage as usize), best_quote(&top.text, q, &lib.groups)),
        );
        let mut sec = Section::new("書裡的說法（僅供參考）");
        for h in &good {
            let Some(b) = lib.book(&h.book) else { continue };
            sec = sec.line(format!("《{}》{}：{}", h.title, place(b, h.passage as usize), best_quote(&h.text, q, &lib.groups)));
            if let Some(v) = tested(&h.book, &h.text) {
                sec = sec.line(format!("　這段的規則用台股資料檢驗過：{v}"));
            }
            r.refs.push(BookRef { book: h.book.clone(), passage: h.passage });
        }
        r = r.section(sec);
        r.note = Some(LIBRARY_NOTE.into());
        let more: Vec<String> = book.terms.iter().take(3).map(|t| format!("{}是什麼", t.term)).collect();
        Some(r.suggest(&more).suggest(&["書庫"]))
    }

    fn help(&self) -> BrainReply {
        BrainReply::new("help", "我是 fincial 的大腦：用系統自己的數字回答，不用付費 AI，不編數字。")
            .section(
                Section::new("可以這樣問")
                    .line("個股：「2330」「台積電怎麼樣」「台積電和聯發科比較」；接著問「它的燈號呢」「它在名單嗎」只回那一部分")
                    .line("大盤：「大盤現在怎樣」「大盤方向機率」「會大漲嗎」「會大跌嗎」（第一句就是方向機率：漲、跌用同一個門檻和平常比）")
                    .line("操作：「今天可以怎麼做」「我有 10 萬元怎麼買」「拿 5000 元買權證」「我有台積電和鴻海，要賣嗎」")
                    .line("系統：「系統有什麼優點」「系統有什麼缺點」「改善計畫」「照名單做可行嗎」「名單和 0050 哪個好」")
                    .line("名單：「做多名單」「做空名單」「一週內可能轉向的股票」")
                    .line("權證：「認售權證前 10 名」「認購權證」「權證組合」「權證買不到怎麼辦」；看到一檔權證，直接打代號或名稱")
                    .line("排行：「15 天上漲前 10 名」「15 天下跌前 10 名」「上漲機會最高的股票」「下跌機會最高的股票」；可以加燈號、權證，例如「紅色系 15 天上漲前 10 名的權證」")
                    .line("系統：「系統準不準」「系統健康嗎」「你學了什麼」")
                    .line("方法：「技術指標有用嗎」「Graham 有用嗎」（查實驗紀錄）")
                    .line("讀書：「你讀過哪些書」「讀了多少書」（開發時讀的書和檢驗結果、書庫裡系統自己讀的）")
                    .line("書庫：「書庫」「AI 核心」；在「讀書」分頁上傳的書讀完以後可以問書的內容，例如「安全邊際是什麼」「書裡怎麼說本益比」")
                    .line("名詞：「燈號是什麼意思」「轉折燈是什麼意思」「可行機率是什麼」"),
            )
            .section(
                Section::new("不會做的")
                    .line("不會預測沒有驗證過的事，也不會給個人化的買賣建議。")
                    .line("不會像 Claude 那樣自由聊天：我只懂上面這幾類問題。"),
            )
            .suggest(&[how::ASK_TODAY, how::ASK_MONEY, "2330", "大盤現在怎樣", "做多名單", "做空名單", "你學了什麼"])
    }

    fn unknown(&self, q: &str) -> BrainReply {
        BrainReply::new("unknown", "這個問題我還不會回答。")
            .section(
                Section::new("")
                    .line(
                        "我懂的是：個股（代號或名稱）、大盤（方向機率）、做多做空名單、權證（認購、認售、組合，也可以直接打權證代號）、漲跌排行、一週內可能轉向的股票、系統準不準、系統健康、我學了什麼、讀過的書、名詞解釋、某個方法有沒有用；書庫裡的書讀完以後，也會從書裡找答案（這題在書庫裡找不到夠相關的段落）。",
                    )
                    .line("問不懂的問題會記下來，之後拿來加新的問法。"),
            )
            .suggest(&closest(q))
            // 從書裡找到的可能不相關，所以要自己按
            .suggest(&if q.chars().count() <= 24 && self.dir.is_some() && !has_any(q, BOOK_WORDS) { vec![format!("書裡怎麼說{q}")] } else { Vec::new() })
            .suggest(&["你會回答什麼", "2330", "大盤現在怎樣", "做多名單", "做空名單"])
    }
}

// ---------------------------------------------------------------- 名詞解釋

const GLOSSARY: &[(&[&str], &str, &str)] = &[
    // 燈號（2026-12-08 起只說接下來的機會）：比對最長的詞，「深綠燈」對到深綠、不會對到「綠燈」
    (
        &["深紅燈", "深紅"],
        "深紅",
        "上漲的機會比平常高很多，也就是下跌的機會比平常低很多（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。",
    ),
    (
        &["紅燈"],
        "紅",
        "上漲的機會比平常高不少，也就是下跌的機會比平常低不少（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。2026-12-07 以前的「紅燈」說的是下跌趨勢，已經不用了。",
    ),
    (
        &["淺紅燈", "淺紅", "淡紅"],
        "淺紅",
        "上漲的機會比平常高一些，也就是下跌的機會比平常低一些（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。",
    ),
    (
        &["灰燈", "灰"],
        "灰",
        "漲跌的機會和平常差不多，方向沒有把握（大盤看之後 5 個交易日，個股看一個月後）。個股的燈號 2026-12-22 起照核心 AI 的排名：灰是排在中間的，不在看好、不看好的名單上。",
    ),
    (
        &["淺綠燈", "淺綠", "淡綠"],
        "淺綠",
        "下跌的機會比平常高一些，也就是上漲的機會比平常低一些（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。",
    ),
    (
        &["綠燈"],
        "綠",
        "下跌的機會比平常高不少，也就是上漲的機會比平常低不少（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。2026-12-07 以前的「綠燈」說的是上漲趨勢，已經不用了。",
    ),
    (
        &["深綠燈", "深綠"],
        "深綠",
        "下跌的機會比平常高很多，也就是上漲的機會比平常低很多（大盤看之後 5 個交易日，個股看一個月後）。有歷史驗證；這是機會，不是買賣建議。",
    ),
    (
        &["黃燈", "藍燈", "舊燈號", "舊的燈號", "以前的燈號"],
        "以前的燈號（已經不用了）",
        "2026-12-07 以前的燈號說的是過去的趨勢：綠燈是上漲趨勢、紅燈是下跌趨勢、黃燈是上漲趨勢但一個月內要小心大跌、藍燈是下跌趨勢但一個月內可能大漲；12-07 那天改叫深紅、淺紅、深綠、淺綠。2026-12-08 起燈號只說接下來的機會（和平常比），不說過去的走勢；問「紅燈」「綠燈」會當成現在的「紅」「綠」。",
    ),
    (
        &["轉折燈", "半紅半綠", "由上轉下", "由下轉上"],
        "轉折燈（半紅半綠加箭頭）",
        "個股一週內（5 個交易日）確認轉向的機會 50% 以上（有歷史驗證）時，燈號畫成上半淺紅、下半淺綠：↓由上轉下是現在上漲、可能轉跌；↑由下轉上是現在下跌、可能轉漲。大盤和跟著大盤燈號的 ETF 沒有轉折燈。",
    ),
    (
        &["燈號", "紅色系", "綠色系"],
        "燈號",
        "燈號只說接下來的機會和平常比，不說過去的走勢（2026-12-08 起）：紅色系（深紅、紅、淺紅）是上漲的機會比平常高，綠色系（淺綠、綠、深綠）是下跌的機會比平常高，灰是差不多；深淺是差多少。大盤看之後 5 個交易日漲、跌超過 2% 的機會：漲的機會比平常多出的、減掉跌的機會比平常多出的，25 個百分點以上深紅、15 以上紅、5 以上淺紅，正負 5 以內灰，綠色系反過來。個股看一個月（20 個交易日）後比現在高的機會：比平常（約 52%）高 12.5 個百分點以上深紅、7.5 以上紅、2.5 以上淺紅，正負 2.5 以內灰，低 2.5 以上淺綠、7.5 以上綠、12.5 以上深綠；2026-12-22 起這個機會照核心 AI 的排名換算，和看好、不看好的名單同一把尺：排前面的是紅色系、中間的是灰、後面的是綠色系，每天各色的檔數差不多。個股的紅色系是比其他股票強，不是一定會漲；綠色系是比其他股票弱，不是一定會跌；大盤會漲還是會跌看大盤燈號。都有歷史驗證；這是機會，不是買賣建議。個股半紅半綠加箭頭的是轉折燈。2026-12-07 以前的燈號（綠燈、黃燈、紅燈、藍燈）說的是過去的趨勢，已經不用了。",
    ),
    (
        &["看好名單", "不看好名單", "核心 AI 的名單", "核心 AI 名單", "核心AI的名單", "核心AI名單", "核心 AI 的排名", "核心 AI 排名"],
        "看好、不看好名單（核心 AI 挑的）",
        "核心 AI 每天把成交金額前 300 名裡、資料齊全的約 270 檔互相比（2026-12-23 起；以前從約 100 檔裡挑），由最看好排到最不看好：前 10 名看好、最後 10 名不看好（2026-12-22 起）。\
         檢驗 2016–2026 年：看好的 10 檔一個月後 62% 上漲、38% 下跌，全部股票 52%、48%，不看好的 43%、57%；2021 年以後上漲的是 60%、50%、42%，下跌的是 40%、50%、58%。\
         進過名單的，掉出前 20 名（不看好是最後 20 名）才離開，叫「續看」（2026-12-23 起）。\
         看好是比其他股票強，不是一定會漲（檢驗裡平均漲 2.4%，全部股票平均漲 1.4%）；不看好是比其他股票弱，不是一定會跌（檢驗裡平均跌 0.7%）。旁邊的機會和燈號也照這個排名換算：看好的是紅色系、不看好的是綠色系。",
    ),
    (
        &["續看", "名單緩衝", "名單的緩衝", "緩衝"],
        "續看（名單的緩衝）",
        "看好名單每天是核心 AI 的前 10 名。進過名單、今天掉到第 11～20 名的不馬上拿掉，叫「續看」；掉出前 20 名才離開。不看好那邊從最後面數，規則一樣（2026-12-23 起，你要求的）。\
         這樣比較不會天天換股：檢驗裡換股次數剩六成左右。續看的還是有優勢（有歷史驗證，2016–2026 年）：看好的續看一個月後 61% 上漲、39% 下跌，同一天全部股票 52%、48%，不看好的續看 45%、55%。\
         扣掉換股的手續費和稅，一週平均比一直換成前 10 名多 0.08%。這是機會，不是買賣建議。",
    ),
    (
        &["方向機率", "方向的機會"],
        "方向機率",
        "之後一段時間，漲超過、跌超過同一個幅度的機會（漲跌用同一個門檻），和平常的比例比：漲的機會比平常多出得比跌的多，就是往上的機會變大。\
         大盤：5 個交易日後 ±2%（漲、跌都有歷史驗證，燈號用這個）；兩週後 ±3%（漲有歷史驗證，跌的模型 2026-12-08 檢驗沒有通過，只寫平常的比例）；\
         一個月內 ±8%（都有歷史驗證）。個股：一個月（20 個交易日）後比現在高、比現在低的機會（有歷史驗證）。\
         這些數字最會看的是會不會大動；只問會漲還是會跌，過去只比丟銅板好一點。",
    ),
    (
        &["轉空預警", "轉多預警", "大跌", "大漲", "大跌預警", "大漲預警"],
        "大漲、大跌",
        "大盤：兩週（10 個交易日）後漲超過 5% 是大漲預警、跌超過 5% 是大跌預警，兩邊用同一種算法、同樣的線索各訓練一個模型，都有歷史驗證。\
         兩週後漲超過 3% 的機會有歷史驗證；跌超過 3% 的模型沒有通過驗證，只寫平常的比例。一個月（20 個交易日）內漲或跌超過 8% 是轉多、轉空預警，也有歷史驗證。",
    ),
    (
        &["確認轉向", "轉折", "轉向", "拐點"],
        "轉折（確認轉向）",
        "股價從上漲變下跌（或反過來），而且漲跌超過這檔股票正常的波動，才算確認轉向。頁面寫的是「接下來幾個交易日內確認轉向的機會」。",
    ),
    (
        &["可行機率", "可靠度"],
        "可行機率",
        "照這個方法在過去做，結果比只看平常的比例好（或賺錢）的機率。50% 以下等於沒有把握；95% 以上才算可靠。",
    ),
    (
        &["有歷史驗證"],
        "有歷史驗證",
        "這個數字的算法事先寫好規則，用過去的資料檢驗過：例如說 60% 的時候，實際也約 60% 發生。",
    ),
    (&["僅供參考"], "僅供參考", "沒有通過歷史驗證，或還沒驗證；只能參考，不要當成預測。"),
    (
        &["上漲虛線", "下跌虛線", "虛線"],
        "虛線（上漲虛線、下跌虛線）",
        "比較圖、個股燈號表和做多、做空名單上，從今天的價格出發的兩條虛線，表示接下來的方向。2026-12-15 起照最像的 200 張線圖之後 30 個交易日的走勢畫：每一天，紅色上漲虛線上面、綠色下跌虛線下面各有四分之一的例子，中間是一半（2021 年起檢驗，實際 48.8% 落在中間，但沒有比灰色範圍準，位置只當參考）；線越粗，往那個方向的機會越高（一個月後上漲、下跌的機會，有歷史驗證）。終點不是目標價。2026-12-14 那一天的虛線是直線，畫到第 20 天、終點是風險模型範圍的 75%、25%；2026-12-09 以前的虛線是這檔自己過去最像的一段，那是過去的走勢，已經不用。",
    ),
    (
        &["灰色範圍"],
        "灰色範圍",
        "比較圖上未來股價可能的範圍，以現在價格為中心、上下對稱，不猜漲跌；深色是一半的機會，淺色是八成。\
         2026-12-15 起一般股票用 AI 核心（風險模型加上神經網路的修正）預測的漲跌幅度：2021 年起比風險模型準（差距少 5.6%），\
         第 20 天約一半落在深色範圍內（有歷史驗證）；大跌又大波動的時候常常偏窄（事後看的，像這樣的日子約 43%）。\
         AI 核心當天沒有算出來就用風險模型的；自選清單的 ETF 用最像的 200 張之後的漲跌換算（僅供參考）。",
    ),
    (
        &["四種走勢"],
        "四種走勢",
        "接下來 30 個交易日一路漲、先漲後跌、先跌後漲、一路跌的機會，各自校正過；每檔差別不大，不要加起來看漲跌。",
    ),
    (
        &["跑贏加權指數", "跑輸加權指數", "跑贏大盤", "跑輸大盤"],
        "跑贏、跑輸加權指數",
        "跑贏是這檔股票接下來一個月的報酬（含股利）比加權指數高，跑輸是比加權指數低，兩個機會加起來是 100%。平常一檔股票跑贏的機會不到一半，跑輸的超過一半。",
    ),
    (
        &["選股範圍", "名單範圍"],
        "選股範圍",
        "系統每天看的股票分兩層，都照過去 60 個交易日的成交金額、每月換一次。外層約 270 檔：成交金額前 300 名裡、曾經進過前 150 名、資料齊全的，每天由核心 AI 排名，\
         看好、不看好名單和燈號都從這裡來（2026-12-23 起）。裡層約 100 檔：成交金額最大、資料齊全的前 100 檔，風險、跑贏或跑輸大盤的機會、一週內轉向的機會、權證組合這些模型只在它們身上檢驗過，\
         外層的其他股票沒有這幾項，或只供參考。另外加上自選清單的 ETF。",
    ),
    (
        &["自動校正", "校正"],
        "自動校正",
        "照上線後實際的結果，把某一種機率整體調高或調低。要累積夠多、確定有偏差、調了真的變準才會調，最多 ±10 個百分點；現在還在累積。",
    ),
    (&["預測對帳", "對帳"], "預測對帳", "每天把頁面上的機率記下來，到期後對答案，看說 60% 的事情是不是真的約 60% 發生。"),
    (
        &["賣權", "買權", "PUT", "CALL"],
        "賣權、買權",
        "這裡指權證：買權＝認購權證（股價漲才賺）、賣權＝認售權證（股價跌才賺）。系統沒有做選擇權（台指選）的名單。",
    ),
    (
        &["權證組合", "跨式", "勒式"],
        "權證組合",
        "同一檔股票的認購和認售一起買、張數配好：股價小漲小跌時兩邊盈虧互抵，不押方向；漲跌夠大才賺。可行機率只看權證本身貴不貴。",
    ),
    (
        &["權證", "認購", "認售"],
        "權證",
        "跟著一檔股票漲跌的小商品，一張幾百到幾千元：認購是股價漲才會賺，認售是股價跌才會賺。漲跌比股票大很多，放越久越不值錢，有最後一天，最多賠光買的錢。系統替名單上的股票各挑一檔：看好的買認購、不看好的買認售，放三個星期。",
    ),
    (&["漲停", "跌停", "漲跌停"], "漲停、跌停", "一檔股票一天最多漲 10%、跌 10%。漲到最高叫漲停：想買的人多，常常買不到；跌到最低叫跌停：想賣的人多，常常賣不掉，隔天再賣。剛上市的前 5 天沒有這個限制。"),
    (&["大動"], "大動", "大盤接下來 5 個交易日，總共漲或跌 2% 以上，或中間漲過、跌過 3%。只說會不會震得大，不說往哪一邊；這個算得比漲跌準。"),
    (
        &["隱含波動率", "隱含的漲跌幅度"],
        "隱含波動率",
        "從權證（或選擇權）現在的價格倒推回去：這個價格等於認為股票一年會震多大。數字越高，權證越貴；股票沒動，這個數字掉下來，權證也會跌。",
    ),
    (&["行使比例"], "行使比例", "一張權證抵幾張股票。例如 0.05：20 張權證才抵 1 張股票，所以股價漲 1 元，權證最多約漲 0.05 元。比例小的，一張比較便宜，漲跌的比例還是一樣大。"),
    (&["價內", "價外", "價平"], "價內、價外", "股價過了履約價沒有。認購：股價高過履約價是價內、還沒到是價外；認售相反。價外的比較便宜，但到最後一天還是價外，就變成 0 元。"),
    (&["履約價"], "履約價", "權證最後一天拿來比的價格：認購要股價高過它、認售要股價低過它，才拿得到錢；差越多拿越多。"),
    (&["月線", "季線", "年線", "均線", "移動平均線"], "均線（月線、季線、年線）", "最近一段日子收盤價的平均：月線是 20 天、季線是 60 天、年線約 240 天。股價在上面，就是比這段日子買的人平均付的貴。核心 AI 排名的時候已經看過股價離均線多遠，不用自己看；單獨拿它來買賣，檢驗過沒有用。"),
    (&["本益比"], "本益比", "股價是公司每股一年賺的錢的幾倍：20 倍，就是照現在賺錢的速度要 20 年才賺回股價。低不一定是便宜，常常是大家認為以後會賺比較少；賠錢的公司沒有本益比。想看書上怎麼說，問「書裡怎麼說本益比」。"),
    (&["殖利率"], "殖利率", "一年配的股息除以股價：100 元的股票一年配 5 元，就是 5%。除息那天股價會先扣掉股息，所以高不等於多賺；而且是照去年配的算，今年不一定配一樣多。"),
    (&["股價淨值比", "淨值比"], "股價淨值比", "股價是公司帳面價值（東西賣掉、債還掉剩下的錢）的幾倍。低於 1 倍看起來便宜，但常常是公司賺錢的能力比較差。"),
    (&["每股盈餘", "EPS"], "每股盈餘（EPS）", "公司賺的錢分到每一股是多少元。比去年多，表示公司賺得比較多；但股價常常在公布以前就先反映了。"),
    (&["融資", "融券"], "融資、融券", "融資是向券商借錢買股票，要付利息，跌太多會被強制賣掉；融券是向券商借股票先賣，等跌了再買回來還，漲多少就賠多少。這裡的單子都不用借。"),
    (&["外資", "投信", "自營商", "三大法人", "法人"], "外資、投信、自營商（三大法人）", "外資是外國的投資機構，投信是國內的基金公司，自營商是券商拿自己的錢買賣。核心 AI 排名的時候會看外資、投信最近有沒有在買；單獨跟著他們買，檢驗過沒有明顯的好處。"),
    (&["除權息", "除息", "除權"], "除權息", "公司配股息（除息）或配股票（除權）的那天，股價會先扣掉配出去的：100 元的股票配 5 元，那天從 95 元開始算。所以那天看起來跌，不是真的跌。"),
    (&["零股"], "零股", "不到 1 張（1,000 股）的股票，1 股也能買。在券商的 App 選「零股」，早上 9:00 可以下單、9:10 開始成交，到下午 1:30。"),
    (&["夏普"], "夏普值", "每承擔一份波動，賺到多少報酬；0.5 以上算不錯。"),
    (&["IC"], "IC", "預測的排名和實際結果排名的相關程度；股票裡 0.05 就算好，但扣掉成本後不一定賺錢。"),
];

fn glossary_term(q: &str) -> Option<usize> {
    let mut best: Option<(usize, usize)> = None;
    for (i, (terms, _, _)) in GLOSSARY.iter().enumerate() {
        for t in *terms {
            let hit = if t.is_ascii() { contains_word(q, t) } else { q.contains(t) };
            if hit && best.is_none_or(|(_, len)| t.chars().count() > len) {
                best = Some((i, t.chars().count()));
            }
        }
    }
    best.map(|(i, _)| i)
}

fn glossary(i: usize) -> BrainReply {
    let (_, title, text) = GLOSSARY[i];
    BrainReply::new("glossary", format!("{title}：{text}")).suggest(&["大盤現在怎樣", "你會回答什麼"])
}

// ---------------------------------------------------------------- 問題的字詞

const PRONOUNS: &[&str] = &["它", "牠", "這檔", "那檔", "這支", "那支", "這隻", "那隻", "該股", "這家", "那家", "這個股票", "這間"];
const HELP_WORDS: &[&str] = &["你是誰", "你會", "能問", "可以問", "怎麼用", "怎麼問", "HELP", "幫助", "功能", "介紹你", "會回答"];
const LEARN_WORDS: &[&str] = &["學了", "學到", "學什麼", "學習", "訓練", "重讀", "讀了", "知道什麼", "知道哪些", "哪些資料", "什麼資料", "資料庫", "大腦"];
/// 問開發時讀的書（「理財書」「讀了哪些書」「有讀 PDF 嗎」）
const BOOK_WORDS: &[&str] = &["書", "PDF", "電子檔"];
/// 問的是讀了哪些、多少書（不是書的內容）
const BOOK_META_WORDS: &[&str] = &["多少", "幾本", "哪些書", "什麼書", "讀過", "讀了", "有讀", "書單", "理財書", "電子書", "PDF", "電子檔"];
/// 要大腦寫程式的問題：「用 Rust 寫…」「寫一個函式…」「write a Rust function…」。「程式交易」不算
pub fn is_code_request(q: &str) -> bool {
    let l = q.to_lowercase();
    if l.contains("程式交易") {
        return false;
    }
    let write = ["寫", "write", "implement", "實作", "產生", "generate"].iter().any(|w| l.contains(w));
    let code = ["rust", "程式", "函式", "函數", "code", "function", "struct", "trait", "fn "].iter().any(|w| l.contains(w));
    write && code
}

/// 問股市預測自己怎麼進化：直接說到自己寫的公式，或股市、選股加上進化
const THINK_WORDS: &[&str] = &["自己寫的公式", "自己寫公式", "自己想的公式", "自己找的線索", "自己找線索", "自己想線索", "自己再進化"];
const THINK_SUBJECTS: &[&str] = &["股市", "股票", "個股", "選股", "名單", "預測"];
const THINK_ASKS: &[&str] = &["進化", "自我改進", "自己改進", "自己學", "遞迴", "越來越準", "愈來愈準", "第幾代", "幾代"];
/// 問書庫、閉環、AI 核心的狀態
const LIBRARY_WORDS: &[&str] =
    &["書庫", "讀書頁", "讀書分頁", "上傳", "閉環", "自我改進", "自我測驗", "AI核心", "AI 核心", "核心AI", "核心 AI", "神經網路", "遞迴", "自我進化", "AI進化", "AI 進化", "家譜"];
/// 書庫回答：問題的詞在段落裡至少要有幾成
const LIBRARY_MIN_COVERAGE: f64 = 0.6;
/// 沒有說要找書的問題，翻到的段落要多有關係才拿來回答：意思像到這個程度（0～1，「懂意思」那一層算的），
/// 或問的字有九成在裡面、而且是講投資的（或維基百科、訂閱的文章）。docs/preregistration/library_unsure.md
const SURE_LIKE: f64 = 0.5;
const SURE_WORDS: f64 = 0.9;

/// 這一段是不是在講投資：至少有兩個投資的詞
fn about_investing(text: &str) -> bool {
    const ZH: &[&str] = &["股票", "股價", "股市", "投資", "買進", "賣出", "交易", "券商", "證券", "基金", "期貨", "選擇權", "停損", "持股", "報酬率", "大盤", "指數", "成交量", "多頭", "空頭"];
    const EN: &[&str] = &["stock", "invest", "trade", "trading", "market", "portfolio", "shares", "broker", "bond", "futures", "option"];
    let low = text.to_lowercase();
    ZH.iter().chain(EN).filter(|w| low.contains(*w)).take(2).count() == 2
}

const LIBRARY_NOTE: &str = "這是書的說法，不是這個系統驗證過的預測（僅供參考）；書裡的規則有用台股資料檢驗過的會另外標出。答得不好可以按「不是我要的」，今晚的閉環會試著改進。";

/// 開發時讀書筆記「怎麼讀的」裡的「約 N 本」
fn dev_book_count(scope: &str) -> Option<u32> {
    let i = scope.find('約')? + '約'.len_utf8();
    let rest = scope[i..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    if rest[digits.len()..].trim_start().starts_with('本') { digits.parse().ok() } else { None }
}

/// 段落在書裡的位置：「（章節，第 N 頁）」
fn place(book: &crate::library::Book, passage: usize) -> String {
    let Some(p) = book.passages.get(passage) else { return String::new() };
    let ch = book.chapters.get(p.ch as usize).map(|c| c.title.as_str()).unwrap_or("");
    match (ch.is_empty(), p.page) {
        (true, 0) => String::new(),
        (true, n) => format!("（第 {n} 頁）"),
        (false, 0) => format!("（{ch}）"),
        (false, n) => format!("（{ch}，第 {n} 頁）"),
    }
}

/// 段落裡和問題最有關的一兩句（最多約 120 個字，不整段照抄）
/// 段落裡和問題最有關的一句：問題的詞 1 分、對照詞照權重（中文問、英文書也找得到那一句）
fn best_quote(text: &str, q: &str, groups: &[Vec<String>]) -> String {
    use crate::library::text::{clip, sentences, tokens};
    let want: HashMap<String, f64> = crate::library::index::query_tokens(q, groups).into_iter().collect();
    let ss = sentences(text);
    let score = |s: &str| -> f64 { tokens(s).into_iter().collect::<HashSet<_>>().iter().filter_map(|t| want.get(t)).sum() };
    let Some((i, _)) = ss.iter().enumerate().max_by(|a, b| score(a.1).total_cmp(&score(b.1)).then(b.0.cmp(&a.0))) else { return clip(text, 120) };
    let mut out = ss[i].clone();
    if out.chars().count() < 40
        && let Some(next) = ss.get(i + 1)
    {
        out.push_str(next);
    }
    format!("「{}」", clip(&out, 120))
}
const HEALTH_WORDS: &[&str] = &["健康", "更新", "每日", "正常嗎", "一致", "有沒有跑", "跑完", "失敗", "壞了", "出錯", "資料日期", "最新資料"];
const ACCURACY_WORDS: &[&str] = &["準不準", "準嗎", "準確", "準度", "對帳", "命中", "成績", "戰績", "實際結果", "猜對", "猜錯", "可信", "可靠嗎", "信得過"];
const MEANING_WORDS: &[&str] = &["意思", "是什麼", "什麼是", "解釋", "定義", "說明", "代表", "怎麼看", "看不懂", "差別", "什麼叫"];
const EXPERIMENT_WORDS: &[&str] = &[
    "有用", "有效", "沒用", "驗證過", "試過", "測過", "檢驗", "回測", "實驗", "研究", "可以預測", "能預測", "賺錢嗎", "策略", "方法",
];
const LIST_WORDS: &[&str] = &[
    "做多", "做空", "看好", "不看好", "名單", "推薦", "買什麼", "買哪", "賣什麼", "權證", "認購", "認售", "操作建議", "選股", "清單", "哪些股票", "哪幾檔",
    "哪一檔", "什麼股票", "最佳", "前十", "排行",
];
const TURN_WORDS: &[&str] = &["轉折", "轉向", "轉多", "轉空", "反轉", "拐點", "快要轉", "由上轉下", "由下轉上"];
/// 個股回答的四段（接下來、現在、四種走勢、名單）各自的關鍵字：問題提到哪段就只回哪段。
/// 「走勢」「現在」太籠統（「它現在怎樣」是問全部），不算。
const STOCK_FOCUS: [&[&str]; 4] = [
    &[
        "機會", "機率", "會漲", "會跌", "漲嗎", "跌嗎", "上漲", "下跌", "跑贏", "排名", "轉向", "轉折", "反彈", "轉多", "轉空", "燈號", "燈", "深紅", "淺紅",
        "深綠", "淺綠", "紅色系", "綠色系",
    ],
    &["趨勢", "確認價", "差多少", "位置"],
    &["四種走勢", "情境", "一路漲", "一路跌", "先漲後跌", "先跌後漲"],
    &["名單", "權證", "操作建議", "做多", "做空", "認購", "認售", "賣權", "買權"],
];
/// 權證：賣權＝認售、買權＝認購；「權證組合」是認購＋認售一起買、不押方向（另外比對英文 PUT、CALL）
const WARRANT_WORDS: &[&str] = &["權證", "賣權", "買權", "認售", "認購", "選擇權", "跨式", "勒式"];
const PAIR_WORDS: &[&str] = &["組合", "配對", "兩邊", "不押方向", "雙買", "跨式", "勒式"];
/// 名單的哪一邊（「不看好」先拿掉，免得被當成「看好」）
/// 「哪些股票不要碰」「要小心哪幾檔」：先說不看好的那張
const AVOID_WORDS: &[&str] = &["不要碰", "別碰", "小心", "避開", "不能買", "不該買", "不要買", "別買", "危險"];
const PUT_WORDS: &[&str] = &["賣權", "認售", "售權", "做空", "看空", "放空", "看跌", "會跌的", "賣什麼", "不看好"];
const CALL_WORDS: &[&str] = &["買權", "認購", "購權", "做多", "看多", "看好", "看漲", "會漲的", "買什麼", "買哪"];
const OPTION_NOTE: &str = "「賣權」「買權」在這裡指認售、認購權證；系統沒有做選擇權（台指選）的名單。";
/// 問題裡可以當條件的三種東西：燈號（「紅燈」）、權證、天數（「15 天」）；回答用上哪幾種見 [`BrainReply::uses`]
const SLOT_LIGHT: &str = "燈號";
const SLOT_WARRANT: &str = "權證";
const SLOT_DAYS: &str = "天數";
/// 要檢查條件有沒有用上的回答（其他種類是問一檔股票、大盤或名詞，問題裡的燈號就是在問它）
const CHECKED_KINDS: &[&str] = &["rank", "list", "turn"];
/// 和「燈」一起問，就是問各燈號有幾檔
const LIGHT_COUNT_WORDS: &[&str] = &["沒有", "怎麼沒", "幾檔", "多少檔", "幾支", "多少支", "幾隻", "都是", "全部", "全都"];
/// 不懂的問題用來找「你可能想問」的例句
const EXAMPLES: &[&str] = &[
    "怎麼操作", how::ASK_MONEY, "台積電怎麼樣", "大盤現在怎樣", "會大漲嗎", "會大跌嗎", "做多名單", "做空名單", "認售權證前 10 名", "認購權證", "權證組合", legs::ASK_CANNOT, "一週內可能轉向的股票",
    "15 天下跌前 10 名", "有幾檔綠燈", "15 天上漲前 10 名", "下跌機會最高的股票", "上漲機會最高的股票", "紅色系 15 天上漲前 10 名的權證", "淺紅的股票有哪些", "淺綠的股票有哪些",
    "系統準不準", "系統健康嗎", "你學了什麼", "技術指標有用嗎", "Graham 有用嗎", "燈號是什麼意思", "轉折燈是什麼意思", "可行機率是什麼",
    "你讀過哪些書", "大盤方向機率", "方向機率是什麼",
];
const MARKET_WORDS: &[&str] = &[
    "大盤", "加權", "台股", "指數", "TAIEX", "市場", "行情", "大跌", "大漲", "崩盤", "股災", "會跌", "會漲", "漲嗎", "跌嗎", "多空", "明天", "下週",
    "下禮拜", "這週", "下個月", "趨勢", "燈號", "方向", "漲跌機率", "漲還是跌", "漲或跌",
];
const ADVICE_WORDS: &[&str] = &[
    "該買", "要買", "可以買", "能買", "買嗎", "該賣", "要賣", "賣嗎", "進場", "出場", "抄底", "加碼", "停損", "停利", "ALL IN", "梭哈", "推薦", "會賺",
    "賺錢",
];
/// 比對實驗紀錄時不算的詞（問句本身的用語）
const STOP_TERMS: &[&str] = &[
    "有用", "有效", "沒用", "驗證", "試過", "測過", "檢驗", "回測", "實驗", "研究", "可以", "能不", "不能", "預測", "賺錢", "策略", "方法", "什麼", "怎麼",
    "這個", "那個", "系統", "是不", "不是", "有沒", "沒有", "一下", "如何", "怎樣", "請問", "知道", "告訴", "我們", "你們", "用嗎", "效嗎", "錢嗎",
];
/// 常見的別名 → 實驗紀錄裡的寫法
const SYNONYMS: &[(&str, &str)] = &[
    ("葛拉漢", "GRAHAM"),
    ("葛拉罕", "GRAHAM"),
    ("費雪", "FISHER"),
    ("技術分析", "技術指標"),
    ("均線", "技術指標"),
    ("週期", "週期"),
    ("季節", "日曆"),
    ("基本面", "財報"),
];

fn has_any(q: &str, words: &[&str]) -> bool {
    words.iter().any(|w| q.contains(w))
}

/// 問題指的是名單的哪一邊：「看多」（認購、做多）或「看空」（認售、做空）；兩邊都有或都沒有就是 None。
fn side_of(q: &str) -> Option<&'static str> {
    let put = has_any(q, PUT_WORDS) || contains_word(q, "PUT");
    let call = has_any(&q.replace("不看好", ""), CALL_WORDS) || contains_word(q, "CALL");
    match (call, put) {
        (true, false) => Some("看多"),
        (false, true) => Some("看空"),
        _ => None,
    }
}

/// 「TOP 5」「前 3 名」「前十大」要的檔數；「目前一週」「前一天」這類不算。
fn top_n(q: &str) -> Option<usize> {
    const CN: &str = "一二三四五六七八九十";
    for key in ["TOP", "前"] {
        for (i, _) in q.match_indices(key) {
            if key == "TOP" && i > 0 && q.as_bytes()[i - 1].is_ascii_alphabetic() {
                continue;
            }
            let rest = q[i + key.len()..].trim_start();
            let digits: String = rest.chars().take_while(char::is_ascii_digit).collect();
            let (n, after) = if !digits.is_empty() {
                (digits.parse::<usize>().ok(), &rest[digits.len()..])
            } else if let Some(c) = rest.chars().next().filter(|c| CN.contains(*c)) {
                (CN.chars().position(|d| d == c).map(|p| p + 1), &rest[c.len_utf8()..])
            } else {
                continue;
            };
            let after = after.trim_start();
            let unit = key == "TOP" || after.is_empty() || ["名", "檔", "支", "大", "強", "個股", "的"].iter().any(|u| after.starts_with(u));
            if let Some(n) = n.filter(|&n| n > 0 && unit) {
                return Some(n);
            }
        }
    }
    None
}

/// 問題問的是漲（true）還是跌（false）；兩個都有（例如「漲跌」）或都沒有就是 None。
fn trend_of(q: &str) -> Option<bool> {
    match (q.contains('漲'), q.contains('跌')) {
        (true, false) => Some(true),
        (false, true) => Some(false),
        _ => None,
    }
}

/// 問的是一群股票（排行、前幾名），不是大盤或一檔股票
fn is_listish(q: &str) -> bool {
    has_any(q, &["個股", "股票", "哪些", "哪幾", "排行", "排序", "排名", "幾檔", "前十"]) || contains_word(q, "TOP") || top_n(q).is_some()
}

/// 問題裡的天數：「15 天」「十五日」「30 個交易日」「第 15 天」；「12月15日」是日期，「前一天」「每一天」不算。
fn day_count(q: &str) -> Option<usize> {
    let chars: Vec<char> = q.chars().filter(|c| !c.is_whitespace()).collect();
    for (i, &c) in chars.iter().enumerate() {
        if c != '天' && c != '日' {
            continue;
        }
        let mut end = i;
        if c == '日' {
            for unit in [&['個', '交', '易'][..], &['交', '易'][..]] {
                if chars[..i].ends_with(unit) {
                    end = i - unit.len();
                    break;
                }
            }
        }
        let mut start = end;
        while start > 0 && (chars[start - 1].is_ascii_digit() || "一二兩三四五六七八九十".contains(chars[start - 1])) {
            start -= 1;
        }
        let before = start.checked_sub(1).map(|b| chars[b]);
        if start == end || before == Some('月') {
            continue;
        }
        let Some(n) = parse_count(&chars[start..end].iter().collect::<String>()) else { continue };
        if n == 1 && before.is_some_and(|b| "前後隔同當這那每".contains(b)) {
            continue;
        }
        return Some(n);
    }
    None
}

/// 「15」「十五」「三十」「兩」→ 數字（中文到 99）
fn parse_count(s: &str) -> Option<usize> {
    if !s.is_empty() && s.chars().all(|c| c.is_ascii_digit()) {
        return s.parse().ok().filter(|&n| n > 0);
    }
    let d = |c: char| "一二三四五六七八九".chars().position(|x| x == c).map(|p| p + 1).or((c == '兩').then_some(2));
    match s.chars().collect::<Vec<_>>().as_slice() {
        ['十'] => Some(10),
        ['十', b] => Some(10 + d(*b)?),
        [a, '十'] => Some(d(*a)? * 10),
        [a, '十', b] => Some(d(*a)? * 10 + d(*b)?),
        [a] => d(*a),
        _ => None,
    }
}

/// 問題裡當條件的燈號；見 [`light_words`]。
fn lights_of(q: &str) -> Vec<&'static str> {
    light_words(q).0
}

fn push_new(v: &mut Vec<&'static str>, l: &'static str) {
    if !v.contains(&l) {
        v.push(l);
    }
}

/// 問題裡當條件的燈號，和其中用以前的燈號（[`OLD_LIGHTS`]）問的：「深綠」「深紅、淺紅燈」「淡綠」「紅色系」，
/// 「燈」字前面的字「紅燈」「紅、綠燈」「灰燈」「紅色燈號」（紅燈、綠燈當成現在的紅、綠，黃燈、藍燈只記下來）；
/// 只有「燈號」兩個字不算，「上漲趨勢」也不算（2026-12-08 起燈號不說趨勢）。
fn light_words(q: &str) -> (Vec<&'static str>, Vec<&'static str>) {
    let (mut out, mut old): (Vec<&'static str>, Vec<&'static str>) = (Vec::new(), Vec::new());
    // 先找色系和兩個字的名稱，找到的換掉，免得「深紅燈」裡的「紅燈」再算一次
    let mut rest = q.to_string();
    for (word, ls) in [("紅色系", &LIGHTS[..3]), ("綠色系", &LIGHTS[4..])] {
        if rest.contains(word) {
            rest = rest.replace(word, "■");
            for l in ls {
                push_new(&mut out, l);
            }
        }
    }
    for &(word, light) in LIGHT_WORDS {
        if rest.contains(word) {
            rest = rest.replace(word, "■");
            push_new(&mut out, light);
        }
    }
    let chars: Vec<char> = rest.chars().collect();
    for i in chars.iter().enumerate().filter(|(_, c)| **c == '燈').map(|(i, _)| i) {
        for &p in chars[..i].iter().rev() {
            match p {
                '紅' => {
                    push_new(&mut out, "紅");
                    push_new(&mut old, "紅燈");
                }
                '綠' => {
                    push_new(&mut out, "綠");
                    push_new(&mut old, "綠燈");
                }
                '灰' => push_new(&mut out, "灰"),
                '黃' => push_new(&mut old, "黃燈"),
                '藍' => push_new(&mut old, "藍燈"),
                c if "、，,和或跟與及/ 色".contains(c) => {}
                _ => break,
            }
        }
    }
    out.sort_by_key(|l| LIGHTS.iter().position(|x| x == l));
    old.sort_by_key(|l| OLD_LIGHTS.iter().position(|x| x == l));
    (out, old)
}

/// 燈號是哪一色系（和頁面的 LIGHT_SIDE 相同）：紅色系 1（上漲的機會比平常高）、灰 0、綠色系 −1；不是燈號是 None
fn family(light: &str) -> Option<i8> {
    match LIGHTS.iter().position(|l| *l == light)? {
        0..=2 => Some(1),
        3 => Some(0),
        _ => Some(-1),
    }
}

/// 燈號對應名單的哪一邊：紅色系是看好，綠色系是不看好；灰、兩邊都有或沒問燈號是 None。
fn light_side(lights: &[&str]) -> Option<&'static str> {
    let fams: Vec<i8> = lights.iter().filter_map(|l| family(l)).collect();
    match (fams.contains(&1), fams.contains(&-1), fams.contains(&0)) {
        (true, false, false) => Some("看多"),
        (false, true, false) => Some("看空"),
        _ => None,
    }
}

fn asks_warrant(q: &str) -> bool {
    has_any(q, WARRANT_WORDS) || contains_word(q, "PUT") || contains_word(q, "CALL")
}

/// 不看好名單上有寫個股期貨時附的一句（頁面 ui/app.js 的 FUTURES_NOTE 相同）
const FUTURES_NOTE: &str = "寫著有個股期貨的只是告訴你有這種商品，不是建議：放空期貨，股價漲多少就賠多少，賠的沒有上限，而且要準備保證金；買權證最多賠掉買權證的錢。";

/// 權證的賣價：上市權證 2026-12-28 起是估計的（`crate::warrantjob::estimate`），寫「約」
fn ask_words(ask: f64, est: bool) -> String {
    if est { format!("賣價約 {ask:.2} 元（估計的）") } else { format!("賣價 {ask:.2} 元") }
}

fn ask_text(leg: &Value) -> Option<String> {
    num(&leg["ask"]).map(|v| ask_words(v, leg["est"].as_bool() == Some(true)))
}

/// 名單上一檔的權證：名稱、代號、履約價、到期、賣價、可行機率；沒有符合條件的寫為什麼
fn list_warrant(c: &Value, kind: &str) -> String {
    let leg = &c["leg"];
    let Some(name) = leg["name"].as_str() else {
        return format!("沒有符合條件的{kind}權證（{}）", c["why"].as_str().unwrap_or("今天的資料裡沒有"));
    };
    let about: Vec<String> = [
        leg["code"].as_str().map(|v| format!("代號 {v}")),
        num(&leg["strike"]).map(|v| format!("履約價 {}", price(v))),
        leg["last_day"].as_str().map(|v| format!("到期 {v}")),
        ask_text(leg),
    ]
    .into_iter()
    .flatten()
    .collect();
    let about = if about.is_empty() { String::new() } else { format!("（{}）", about.join("、")) };
    format!("{kind}權證 {name}{about}，可行機率 {}", num(&c["feasibility"]).map_or("—".into(), pct))
}

/// 權證步驟挑好的「不看好名單旁邊的參考」（`directional.reference` 的看空）；問到燈號時只留那幾種燈的
fn also_reference(d: &Value, ok: impl Fn(&str) -> bool) -> Vec<&Value> {
    d["reference"]["看空"].as_array().into_iter().flatten().filter(|c| ok(c["stock_id"].as_str().unwrap_or(""))).collect()
}

/// 去掉股票名稱以後只剩問權證的字（「權證」「認購權證」「的認售權證有哪些」）：短的股票名稱這時也當成股票
fn only_warrant_words(rest: &str) -> bool {
    if !asks_warrant(rest) {
        return false;
    }
    let mut s = rest.to_string();
    for w in ["權證", "認購", "認售", "買權", "賣權", "PUT", "CALL", "有哪些", "有什麼", "全部", "列出", "查詢", "查"] {
        s = s.replace(w, "");
    }
    s.is_empty()
}

/// 問題裡當條件的部分（燈號、權證、天數）：(種類, 問題裡的寫法)；回答沒用上的要說，並記下來
fn conditions(q: &str) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    let lights = lights_of(q);
    if !lights.is_empty() {
        out.push((SLOT_LIGHT, show_all(&lights)));
    }
    let warrant = WARRANT_WORDS.iter().copied().find(|w| q.contains(w)).or_else(|| ["PUT", "CALL"].into_iter().find(|w| contains_word(q, w)));
    if let Some(w) = warrant {
        out.push((SLOT_WARRANT, w.to_string()));
    }
    if let Some(d) = day_count(q) {
        out.push((SLOT_DAYS, format!("{d} 天")));
    }
    out
}

/// 不懂的問題：和例句共有的兩個字越多越像，最多 3 句。
fn closest(q: &str) -> Vec<&'static str> {
    let pairs = |s: &str| -> HashSet<(char, char)> {
        let c: Vec<char> = s.to_uppercase().chars().filter(|c| !c.is_whitespace()).collect();
        c.windows(2).map(|w| (w[0], w[1])).collect()
    };
    let mine = pairs(q);
    let mut scored: Vec<(usize, &'static str)> = EXAMPLES.iter().map(|e| (pairs(e).intersection(&mine).count(), *e)).filter(|(n, _)| *n > 0).collect();
    scored.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    scored.into_iter().take(3).map(|(_, e)| e).collect()
}

/// 可行機率不到 50% 的權證加註「不建議」，避免看起來像推薦（和頁面相同）
fn low_note(f: Option<f64>) -> &'static str {
    if f.is_some_and(|v| v < 0.5) { "（可行機率低，不建議）" } else { "" }
}

/// 記下大腦還不會回答的問題（`dir` 裡的 [`UNKNOWN_FILE`]，每行一筆 JSON；只留最近 500 筆），之後用來加新的問法。
/// `missed` 是回答了、但有條件沒用上的（例如「紅燈」），一起記下來。
pub fn record_unknown(dir: &Path, question: &str, missed: &[String]) -> std::io::Result<()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    let _guard = LOCK.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let path = dir.join(UNKNOWN_FILE);
    let mut lines: Vec<String> = std::fs::read_to_string(&path).map(|s| s.lines().map(String::from).collect()).unwrap_or_default();
    let mut row = serde_json::json!({ "time": chrono::Local::now().format("%F %T").to_string(), "q": question.trim() });
    if !missed.is_empty() {
        row["missed"] = serde_json::json!(missed);
    }
    lines.push(row.to_string());
    let start = lines.len().saturating_sub(UNKNOWN_KEEP);
    std::fs::write(&path, lines[start..].join("\n") + "\n")
}

/// 最近 `n` 個還不會回答的問題（新的在前、不重複）。
fn recent_unknown(dir: &Path, n: usize) -> Vec<String> {
    let text = std::fs::read_to_string(dir.join(UNKNOWN_FILE)).unwrap_or_default();
    let mut out: Vec<String> = Vec::new();
    for line in text.lines().rev() {
        let q = serde_json::from_str::<Value>(line).ok().and_then(|v| v["q"].as_str().map(String::from)).unwrap_or_default();
        if !q.is_empty() && !out.contains(&q) {
            out.push(q);
        }
        if out.len() == n {
            break;
        }
    }
    out
}

/// 簡體字、異體字（「権証」「权证」「红灯」）→ 大腦關鍵字用的繁體字；兩個字串一個字對一個字。
/// 只收問題裡常用、換了不會變意思的字；「只」「台」「干」「里」「划」這類繁體也常用的字不換。
pub(crate) const VARIANT_FROM: &str = "証证権权认购涨灯红绿蓝黄号单机会个买卖线綫虚势趋转选择组历验检盘么几学习训练读资库统吗准确绩际结说説释义样实试测预报财术标价钱赚场进损码东风险们这时间后档张数据级变动对帐账賬赢输现战发观点种类别关为爲还没应该当规则条筛产业电积联华鸿湾国广达兴强稳极内问题请周礼坏错败与绍帮谁贵长头图亏赔优筹两边双随万亿笔臺浅书";
pub(crate) const VARIANT_TO: &str = "證證權權認購漲燈紅綠藍黃號單機會個買賣線線虛勢趨轉選擇組歷驗檢盤麼幾學習訓練讀資庫統嗎準確績際結說說釋義樣實試測預報財術標價錢賺場進損碼東風險們這時間後檔張數據級變動對帳帳帳贏輸現戰發觀點種類別關為為還沒應該當規則條篩產業電積聯華鴻灣國廣達興強穩極內問題請週禮壞錯敗與紹幫誰貴長頭圖虧賠優籌兩邊雙隨萬億筆台淺書";
static VARIANTS: LazyLock<HashMap<char, char>> = LazyLock::new(|| VARIANT_FROM.chars().zip(VARIANT_TO.chars()).collect());

/// 全形英數字和標點轉半形、英文字母轉大寫、簡體字和異體字轉繁體（[`VARIANT_FROM`]）。
fn normalize(q: &str) -> String {
    q.chars()
        .map(|c| match c {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
            '\u{3000}' => ' ',
            c => VARIANTS.get(&c).copied().unwrap_or(c),
        })
        .collect::<String>()
        .to_ascii_uppercase()
}

/// 問題裡像股票代號的字（4–6 個英數字、數字開頭），和它在問題裡的位置；後面接「年、月、日、%、點…」的是數量，不算。
fn codes(q: &str) -> Vec<(usize, String)> {
    let b = q.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < b.len() {
        if !b[i].is_ascii_alphanumeric() {
            i += 1;
            continue;
        }
        let start = i;
        while i < b.len() && b[i].is_ascii_alphanumeric() {
            i += 1;
        }
        let run = &q[start..i];
        let unit = q[i..].trim_start().chars().next().is_some_and(|c| "年月日天%點元檔筆個倍張股萬億".contains(c));
        let prev_dot = start > 0 && matches!(b[start - 1], b'.' | b',');
        if (4..=6).contains(&run.len()) && run.as_bytes()[0].is_ascii_digit() && !unit && !prev_dot {
            out.push((start, run.to_string()));
        }
    }
    out
}

/// 找不到時要回「找不到代號」的樣子：4 位數字，或 00 開頭的 ETF 代號，或數字後面接英文字母（例如 00632R）。
fn looks_like_stock_code(c: &str) -> bool {
    (c.len() == 4 && c.bytes().all(|b| b.is_ascii_digit()))
        || (c.starts_with("00") && c.len() <= 6)
        || (c.len() >= 5 && c.as_bytes()[..4].iter().all(u8::is_ascii_digit) && c.as_bytes()[c.len() - 1].is_ascii_alphabetic())
}

/// 名稱的幾種寫法：原本的、去掉「*」、去掉「-KY」。
fn name_variants(name: &str) -> Vec<String> {
    let n = normalize(name.trim());
    let mut out = vec![n.clone()];
    for v in [n.trim_end_matches('*').to_string(), n.replace("-KY", "").trim_end_matches('*').to_string()] {
        if v.chars().count() >= 2 && !out.contains(&v) {
            out.push(v);
        }
    }
    out.retain(|v| v.chars().count() >= 2);
    out
}

/// 去掉空白、標點和「呢、嗎、怎樣」等，用來判斷整句是不是只有一個名稱。
fn strip_filler(q: &str) -> String {
    let mut s: String = q.chars().filter(|c| !c.is_whitespace() && !c.is_ascii_punctuation() && !"，。？！、：；「」".contains(*c)).collect();
    for w in ["怎麼樣", "怎樣", "如何", "呢", "嗎", "啊", "的"] {
        s = s.replace(w, "");
    }
    s
}

/// 比對實驗紀錄用的詞：英文單字（2 個字母以上）和中文的每兩個字。
fn query_terms(q: &str) -> Vec<String> {
    let mut q = q.to_string();
    for (from, to) in SYNONYMS {
        if q.contains(from) {
            q.push(' ');
            q.push_str(to);
        }
    }
    let mut out: Vec<String> = Vec::new();
    let mut word = String::new();
    let mut cjk: Vec<char> = Vec::new();
    let flush_cjk = |cjk: &mut Vec<char>, out: &mut Vec<String>| {
        for w in cjk.windows(2) {
            let t: String = w.iter().collect();
            if !STOP_TERMS.contains(&t.as_str()) && !out.contains(&t) {
                out.push(t);
            }
        }
        cjk.clear();
    };
    for c in q.chars() {
        if c.is_ascii_alphanumeric() {
            flush_cjk(&mut cjk, &mut out);
            word.push(c);
        } else {
            if word.chars().count() >= 2 && word.chars().any(|c| c.is_ascii_alphabetic()) && !out.contains(&word) {
                out.push(word.clone());
            }
            word.clear();
            if is_cjk(c) {
                cjk.push(c);
            } else {
                flush_cjk(&mut cjk, &mut out);
            }
        }
    }
    if word.chars().count() >= 2 && word.chars().any(|c| c.is_ascii_alphabetic()) && !out.contains(&word) {
        out.push(word);
    }
    flush_cjk(&mut cjk, &mut out);
    out
}

fn is_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF)
}

/// 英文詞：前後不是英文字母才算（避免「MAGIC」裡的「IC」）。
fn contains_word(q: &str, w: &str) -> bool {
    let b = q.as_bytes();
    q.match_indices(w).any(|(i, _)| {
        let before = i == 0 || !b[i - 1].is_ascii_alphabetic();
        let after = i + w.len() >= b.len() || !b[i + w.len()].is_ascii_alphabetic();
        before && after
    })
}

// ---------------------------------------------------------------- 小工具

fn page_stocks(st: &Value) -> impl Iterator<Item = &Value> {
    st["stocks"].as_array().into_iter().flatten().chain(st["watch"].as_array().into_iter().flatten())
}

fn read_json(path: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64().filter(|x| x.is_finite())
}

/// 頁面的標示：「有歷史驗證…」開頭的算有驗證；沒有標示時用 `default`。
fn label<'a>(v: &Value, default: &'a str) -> &'a str {
    match v.as_str() {
        Some(s) if s.starts_with(VERIFIED) => VERIFIED,
        Some(_) => REFERENCE,
        None => default,
    }
}

/// 和平常差多少（「高很多」）；灰是空的
fn degree(light: &str) -> &'static str {
    LIGHT_DEGREE.iter().find(|(l, _)| *l == light).map_or("", |(_, d)| d)
}

/// 問到的燈號寫成一句：整個色系寫「紅色系」「綠色系」，其他照順序用頓號接起來
fn show_all(lights: &[&str]) -> String {
    let whole = |r: std::ops::Range<usize>| LIGHTS[r].iter().all(|l| lights.contains(l));
    let (red, green) = (whole(0..3), whole(4..7));
    let mut out: Vec<&str> = Vec::new();
    for &l in lights {
        let w = match family(l) {
            Some(1) if red => "紅色系",
            Some(-1) if green => "綠色系",
            _ => l,
        };
        if !out.contains(&w) {
            out.push(w);
        }
    }
    out.join("、")
}

/// 大盤燈號的說法（和頁面的 marketLight 相同）：之後 5 個交易日漲、跌超過 2% 的機會和平常比（有歷史驗證）。
/// 機會用 turning_points.json 的 light_chances（燈號那天的），沒有時用 market_next5.json。
fn market_light_line(t: &Value, n5: &Value) -> String {
    let Some(l) = t["light"].as_str().filter(|l| family(l).is_some()) else {
        return "今天沒有燈號：之後 5 個交易日的機會沒有算出來（要等每日更新）".into();
    };
    let c = if t["light_chances"].is_object() { &t["light_chances"] } else { n5 };
    let both = |p: &str, b: &str| match (num(&c[p]), num(&c[b])) {
        (Some(v), Some(b)) => format!("{}（平常 {}）", pct(v), pct(b)),
        (Some(v), None) => pct(v),
        _ => "—".into(),
    };
    let lead = match family(l) {
        Some(1) => format!("往上的機會比平常{}", degree(l)),
        Some(-1) => format!("往下的機會比平常{}", degree(l)),
        _ => {
            let same = match (num(&c["up"]), num(&c["down"]), num(&c["base_up"]), num(&c["base_down"])) {
                (Some(u), Some(d), Some(bu), Some(bd)) => even(u, d, bu, bd),
                _ => "漲跌的機會和平常差不多",
            };
            format!("{same}，方向沒有把握")
        }
    };
    let when = match (t["light_as_of"].as_str(), t["as_of"].as_str()) {
        (Some(a), Some(b)) if a != b => format!("（{a} 收盤後的機會）"),
        _ => String::new(),
    };
    format!("{l}：之後 5 個交易日{lead}{when}——漲超過 2% 的機會 {}、跌超過 2% {}（有歷史驗證）", both("up", "base_up"), both("down", "base_down"))
}

/// 說的和實際差多少（market_next5.json 的 tally；每天晚上說一次）；和頁面的 tallyText 相同。
fn tally_line(n: &Value) -> Option<String> {
    let t = &n["tally"];
    let days = t["days"].as_u64().filter(|d| *d > 0)?;
    let (said_up, said_down) = (num(&t["said_up"])?, num(&t["said_down"])?);
    let (up, down) = (t["up"].as_u64()?, t["down"].as_u64()?);
    let gap = (up as f64 - down as f64) - (said_up - said_down);
    let rare = num(&t["rare"]);
    let usual = rare.is_none_or(|r| r >= 0.5);
    let sided = |k: &str, name: &str, same: &str, against: &str| {
        let f = |f: &str| t[k][f].as_u64().unwrap_or(0);
        if f("days") == 0 { String::new() } else { format!("{name} {} 次：之後 5 天真的{same}超過 2% 的 {} 次、反而{against}超過 2% 的 {} 次。", f("days"), f("same"), f("against")) }
    };
    let stirred = |k: &str, name: &str| {
        let f = |f: &str| t[k][f].as_u64().unwrap_or(0);
        if f("days") == 0 { String::new() } else { format!("說{name}的 {} 次，真的大動 {} 次。", f("days"), f("moved")) }
    };
    let mut out = format!(
        "已經有答案的 {days} 次裡，{}{}{}{}照系統說的機會加起來，漲超過 2% 應該約 {said_up:.0} 次、跌超過 2% 約 {said_down:.0} 次；實際是 {up} 次和 {down} 次，{}。",
        stirred("big", "比平常容易大動"),
        stirred("calm", "比平常平靜"),
        sided("red", "紅色系", "漲", "跌"),
        sided("green", "綠色系", "跌", "漲"),
        if usual {
            "和說的差不多"
        } else if gap < 0.0 {
            "系統說得太樂觀"
        } else {
            "系統說得太悲觀"
        }
    );
    if let Some(r) = rare {
        out += &format!("{} 年起每 {days} 次都這樣比，差這麼多的占 {}{}。", t["since"], pct(r), if r < 0.05 { "，很少見" } else { "" });
        if !usual && gap < 0.0 && r < 0.2 && n["bear_2008"]["days"].as_u64().is_some_and(|d| d > 0) {
            out += "大跌的時候，這個模型本來就會高估漲的機會（2008 年那樣的長空頭檢查過，僅供參考）。";
        }
    }
    Some(out)
}

/// 第 `i` 天晚上說的燈號講的是哪 5 個交易日（例如「11/23–11/27」）；最近幾天要用到未來的日期，沒有就是 None
fn five_days(n: &Value, i: usize) -> Option<String> {
    let as_of = n["as_of"].as_str()?;
    let past = n["history"].as_array()?;
    let on = |k: usize| past.get(k).map(|d| &d["date"]).or_else(|| n["ahead_dates"].get(k - past.len())).and_then(Value::as_str);
    Some(format!("{}–{}", short_date(on(i + 1)?, as_of), short_date(on(i + 5)?, as_of)))
}

/// 30 個交易日前說的 30 天燈號，對 `day` 那一天（第 6 天以後）怎麼說，和那一天實際比說的那天高低多少；不在那 30 天裡就是 None
fn month_said_about(n: &Value, day: &str) -> Option<(String, String)> {
    let look = &n["look"];
    let as_of = n["as_of"].as_str()?;
    let k = look["actual"].as_array()?.iter().position(|w| w["date"].as_str() == Some(day))? + 1;
    let d = look["ahead"].as_array()?.iter().find(|d| d["day"].as_u64() == Some(k as u64))?;
    let from = short_date(look["from"]["date"].as_str()?, as_of);
    let p = |f: &str| num(&d[f]).map_or("—".into(), pct);
    let ret = num(&look["actual"][k - 1]["ret"])?;
    let th = format!("{:.1}%", num(&d["threshold"])? * 100.0);
    Some((
        format!("{from} 說的 30 天燈號{}", if look["logged"].as_bool() == Some(true) { "" } else { "（重算）" }),
        format!(
            "到 {} 為止說{}：曾經跌超過 {th} 的機會 {}（平常 {}）、漲超過 {th} {}（平常 {}）；{} 收盤實際比 {from} {} {:.1}%",
            short_date(day, as_of),
            d["light"].as_str()?,
            p("down"),
            p("base_down"),
            p("up"),
            p("base_up"),
            short_date(day, as_of),
            if ret < 0.0 { "低" } else { "高" },
            ret.abs() * 100.0
        ),
    ))
}

/// 系統事先說的和實際比對：過去每 5 個交易日一段（由舊到新，最後一段到今天），前一晚說的燈號講的就是這 5 天，`ret` 是這 5 天實際漲跌多少。
/// 第一段的前一晚是 `before`（以前的檔是 30 個交易日前的 `look` 的 `from`）。回傳（哪 5 天、前一晚說的那一筆）；和頁面的 saidBlocks 相同
fn said_blocks(n: &Value) -> Vec<(String, &Value)> {
    let Some(past) = n["history"].as_array() else { return Vec::new() };
    let as_of = n["as_of"].as_str().unwrap_or("");
    let on = |k: usize| short_date(past[k]["date"].as_str().unwrap_or(""), as_of);
    let first = &n["look"]["from"];
    let mut out: Vec<(String, &Value)> = (1..=past.len() / 5)
        .filter_map(|k| {
            let at = past.len() - 5 * k;
            let said = match at.checked_sub(1) {
                Some(i) => &past[i],
                None if n["before"].is_object() => &n["before"],
                None if n["look"]["actual"][0]["date"] == past[0]["date"] => first,
                None => return None,
            };
            Some((format!("{}–{}", on(at), on(at + 4)), said))
        })
        .collect();
    out.reverse();
    out
}

/// 大動是什麼（[`fincial_features::next5::big_move`]，使用者 2026-12-24 指定）；和頁面的 BIG_WHAT 相同
const BIG_WHAT: &str = "大動是 5 天合起來漲跌超過 2%，或中間有一段漲、跌超過 3%（先漲後跌、最後走回來也算）。";

/// 前一晚說的會不會大動：機會、平常的機會、算哪一種；沒有平常的比例時是 None。
/// 2026-12-24 以前的檔沒有 `big`，用漲、跌超過 2% 的機會加起來（大動至少有這麼多）。和頁面的 sizeOf 相同
fn size_of(d: &Value) -> Option<(f64, f64, i32)> {
    let (p, base) = match (num(&d["big"]["p"]), num(&d["big"]["base"])) {
        (Some(p), Some(b)) => (p, b),
        _ => (num(&d["up"])? + num(&d["down"])?, num(&d["base_up"])? + num(&d["base_down"])?),
    };
    Some((p, base, fincial_features::lookback::size_says(p, base)))
}

/// 後來這 5 天中間最多漲過、跌過多少（各要 3% 以上才算一段）；和頁面的 swungOf 相同。
fn swung_of(d: &Value) -> (Option<f64>, Option<f64>) {
    let one = |k: usize| num(&d["swung"][k]).filter(|v| *v >= fincial_features::next5::SWING);
    (one(0), one(1))
}

/// 後來有沒有大動；和頁面的 movedBig 相同。
fn moved_big(d: &Value, ret: f64) -> bool {
    ret.abs() >= 0.02 || swung_of(d) != (None, None)
}

/// 合計不到 2%、中間卻漲、跌過 3% 以上：把那一段寫出來，不然看不出為什麼算大動。和頁面的 midText 相同。
fn mid_text(d: &Value, ret: f64) -> String {
    let (up, down) = swung_of(d);
    let parts: Vec<String> = [(up, "漲"), (down, "跌")].iter().filter_map(|(v, w)| v.map(|v| format!("{w} {}", pct(v)))).collect();
    if ret.abs() >= 0.02 || parts.is_empty() { String::new() } else { format!("中間曾{}", parts.join("、")) }
}

/// 會不會大動說對了嗎；和頁面的 sizeAnswer 相同。
fn size_answer(says: i32, moved: bool) -> String {
    let fact = if moved { "有大動" } else { "沒有大動" };
    match says {
        0 => fact.into(),
        s => format!("{fact}，{}", if (s > 0) == moved { "說對了" } else { "說錯了" }),
    }
}

/// 沒看過的年份裡，會不會大動、往哪邊各看得多準（market_next5.json 的 size_seen）；和頁面的 sizeSeenText 相同。
fn size_seen_line(n: &Value) -> Option<String> {
    let rows = n["size_seen"].as_array().filter(|r| !r.is_empty())?;
    let years: Vec<String> = rows
        .iter()
        .map(|r| match r["to"].as_i64() {
            Some(to) => format!("{}–{to} 年", r["from"]),
            None => format!("{} 年起", r["from"]),
        })
        .collect();
    let each = |f: &dyn Fn(&Value) -> Option<String>| rows.iter().map(f).collect::<Option<Vec<_>>>().map(|v| v.join("、"));
    let all = |k: &str| each(&|r| num(&r[k]).map(pct));
    let mut out = format!(
        "看得準的是會不會大動（有歷史驗證，{}）：說比平常容易大動的日子，後來有 {} 真的大動，說比平常平靜的只有 {}。往哪邊看不太準：5 天合計真的漲跌超過 2% 的時候，紅色系的日子有 {} 是漲，不看燈號本來就有 {}",
        years.join("、"),
        all("big")?,
        all("calm")?,
        all("red_up")?,
        all("up")?
    );
    if let (Some(down), Some(days), Some(usual)) =
        (all("green_down"), each(&|r| r["green_days"].as_i64().map(|d| format!("{d} 天"))), each(&|r| num(&r["up"]).map(pct_rest)))
    {
        out += &format!("；綠色系的日子有 {down} 是跌（只有 {days}），不看燈號本來就有 {usual}");
    }
    Some(out + "。")
}

/// 燈號講的那 5 天實際的漲跌和燈號比；和頁面的 answerOf 相同。
fn answer(light: &str, ret: f64) -> &'static str {
    match family(light) {
        Some(0) | None => "灰燈沒有說哪一邊",
        Some(side) if f64::from(side) * ret >= 0.02 => "和燈號同一邊",
        Some(side) if f64::from(side) * ret <= -0.02 => "和燈號相反",
        _ => "漲跌不到 2%",
    }
}

/// 「漲 1.2%」「跌 3.4%」「平盤」；和頁面的 upDown 相同。
fn up_down(x: f64) -> String {
    match x {
        x if x.abs() < 0.0005 => "平盤".into(),
        x if x > 0.0 => format!("漲 {:.1}%", x * 100.0),
        x => format!("跌 {:.1}%", -x * 100.0),
    }
}

/// 這幾段加起來說對幾段：會不會大動、往哪邊；和頁面標題下面那一句相同
fn block_score(blocks: &[(String, &Value)]) -> String {
    let done: Vec<(&Value, f64)> = blocks.iter().filter_map(|(_, d)| Some((*d, num(&d["ret"])?))).collect();
    let told: Vec<bool> = done.iter().filter_map(|(d, r)| size_of(d).filter(|s| s.2 != 0).map(|s| (s.2 > 0) == moved_big(d, *r))).collect();
    let side: Vec<f64> = done
        .iter()
        .filter_map(|(d, r)| family(d["light"].as_str().unwrap_or("")).filter(|s| *s != 0).map(|s| f64::from(s) * r))
        .collect();
    let mut parts = Vec::new();
    if !told.is_empty() {
        parts.push(format!("會不會大動，有說的 {} 段對 {} 段", told.len(), told.iter().filter(|ok| **ok).count()));
    }
    if !side.is_empty() {
        let n = |ok: fn(f64) -> bool| side.iter().filter(|x| ok(**x)).count();
        parts.push(format!(
            "往哪邊，有說的 {} 段，同一邊 {} 段、相反 {} 段、持平 {} 段",
            side.len(),
            n(|x| x >= 0.02),
            n(|x| x <= -0.02),
            n(|x| x.abs() < 0.02)
        ));
    }
    if parts.is_empty() { "這幾段都還沒有答案。".into() } else { format!("合計：{}。", parts.join("；")) }
}

/// 大盤燈號的過去 60 天（系統預測和實際比對；使用者 2026-12-22：「過去 30 天是指系統預測與實際比對」，2026-12-24 改成 60 天）和未來 30 天
/// （docs/preregistration/market_light_30d.md），都在 market_next5.json；和頁面的 marketMonths 相同。沒有資料時是空的。
fn month_lights(n: &Value) -> Vec<Section> {
    let as_of = n["as_of"].as_str().unwrap_or("");
    let none = Vec::new();
    let list = |v: &Value| v.as_array().cloned().unwrap_or_default();
    let date = |v: &Value| short_date(v.as_str().unwrap_or(""), as_of);
    let light = |d: &Value| d["light"].as_str().unwrap_or("").to_string();
    let p = |d: &Value, f: &str| num(&d[f]).map_or("—".into(), pct);
    let moves = |d: &Value, th: &str| format!("漲超過 {th} 的機會 {}（平常 {}）、跌超過 {th} {}（平常 {}）", p(d, "up"), p(d, "base_up"), p(d, "down"), p(d, "base_down"));
    let limit = |d: &Value| num(&d["threshold"]).unwrap_or(f64::NAN);
    let checks = |days: &[Value]| -> Vec<(usize, Value)> {
        [10usize, 20, 30].iter().filter_map(|k| Some((*k, days.iter().find(|d| d["day"].as_u64() == Some(*k as u64))?.clone()))).collect()
    };
    let mut out = Vec::new();

    // 過去：每 5 天一段，前一晚說的燈號和同樣那 5 天的實際（同一段只講同一段日子；使用者 2026-12-23 問 11/20）
    let told = n["history"].as_array().unwrap_or(&none);
    let blocks = said_blocks(n);
    if !blocks.is_empty() {
        let mut s = Section::new(format!("燈號：過去 {} 個交易日，系統事先說的和實際比對（每 5 天一段）", told.len()));
        for (days, d) in blocks.iter().rev() {
            let size = size_of(d);
            let said = size.map_or(String::new(), |(p, usual, _)| format!("會大動的機會 {}（平常 {}）、往哪邊：", pct(p), pct(usual)));
            let ret = num(&d["ret"]).map_or("—".into(), |r| {
                let moved = size.map_or(String::new(), |(_, _, says)| format!("{}；", size_answer(says, moved_big(d, r))));
                let mid = Some(mid_text(d, r)).filter(|m| !m.is_empty()).map_or(String::new(), |m| format!("，{m}"));
                format!("{}{mid}（{moved}{}）", up_down(r), answer(&light(d), r))
            });
            s = s.fact(days.clone(), format!("前一晚（{}）說{said}{}；這 5 天實際{ret}", date(&d["date"]), light(d)), "");
        }
        s = s.line(BIG_WHAT);
        if let Some(l) = size_seen_line(n) {
            s = s.line(l);
        }
        if let Some(l) = tally_line(n) {
            s = s.line(format!("其實每天晚上都會說一次，講的都是之後 5 個交易日。{l}次數不多、時間又重疊，不能單靠這段判斷準不準。"));
        }
        out.push(s.line(block_score(&blocks)).line("想看某一天，直接問「11/20 的大盤燈號」這樣的問題；每一次的都在今日重點的大盤那張卡片。"));
    }

    // 過去：30 個交易日前說的接下來 30 天，和後來實際走的
    let look = &n["look"];
    let walk: Vec<f64> = list(&look["actual"]).iter().filter_map(|w| num(&w["ret"])).collect();
    if walk.len() == 30 {
        let from = date(&look["from"]["date"]);
        let on = |k: usize| date(&look["actual"][k - 1]["date"]);
        let mut s = Section::new(format!("燈號：30 個交易日前（{from}）說的接下來 30 天，和後來實際走的"));
        let mark = |up: bool, down: bool| match (up, down) {
            (true, true) => "漲、跌都超過了",
            (true, false) => "漲超過了",
            (false, true) => "跌超過了",
            _ => "都沒有超過",
        };
        let at = |better: fn(f64, f64) -> bool| (0..30).fold(0, |m, i| if better(walk[i], walk[m]) { i } else { m });
        let spot = |i: usize| format!("{} 比 {from} {} {:.1}%", on(i + 1), if walk[i] < 0.0 { "低" } else { "高" }, walk[i].abs() * 100.0);
        s = s.line(format!(
            "後來最低是 {}，最高是 {}，最後 {}。「曾經跌超過」從 {from} 算起，跌過就算，後來有幾天漲回來也不會變；不是說那幾天大盤跌。",
            spot(at(|a, b| a < b)),
            spot(at(|a, b| a > b)),
            spot(29)
        ));
        s = s.fact(
            format!("第 5 天（{}）收盤", on(5)),
            format!("說{}，{}；實際{}（{}）", light(&look["from"]), moves(&look["from"], "2%"), up_down(walk[4]), mark(walk[4] >= 0.02, walk[4] <= -0.02)),
            VERIFIED,
        );
        for (k, d) in checks(&list(&look["ahead"])) {
            let (hi, lo) = walk[..k].iter().fold((f64::MIN, f64::MAX), |(h, l), &r| (h.max(r), l.min(r)));
            s = s.fact(
                format!("到第 {k} 天（{}）為止", on(k)),
                format!(
                    "說{}，曾經{}；實際最高 {:+.1}%、最低 {:+.1}%（{}）",
                    light(&d),
                    moves(&d, &format!("{:.1}%", limit(&d) * 100.0)),
                    hi * 100.0,
                    lo * 100.0,
                    mark(hi >= limit(&d), lo <= -limit(&d))
                ),
                VERIFIED,
            );
        }
        out.push(s.line(if look["logged"].as_bool() == Some(true) {
            format!("這是 {from} 晚上真的說過的。一次的結果只是一個例子。")
        } else {
            format!("只用 {from} 以前的資料重算的（那時還沒有這個功能；2026-12-22 起每晚存下來，之後就直接拿當天說的來比）。一次的結果只是一個例子。")
        }));
    }

    // 未來：到那一天為止的機會
    let days = n["ahead"].as_array().unwrap_or(&none);
    if !days.is_empty() {
        let on = |k: usize| n["ahead_dates"][k - 1].as_str().map_or(String::new(), |d| format!("（{}）", short_date(d, as_of)));
        let mut s = Section::new("燈號：接下來 30 個交易日（還沒發生）").fact(
            format!("第 1–5 天{}", on(5)),
            format!("{}（今天的燈號），第 5 天收盤{}", light(n), moves(n, "2%")),
            VERIFIED,
        );
        for (k, d) in checks(days) {
            s = s.fact(format!("到第 {k} 天{}為止", on(k)), format!("{}，曾經{}", light(&d), moves(&d, &format!("{:.1}%", limit(&d) * 100.0))), VERIFIED);
        }
        let count: Vec<String> = [(1, "紅色系"), (0, "灰"), (-1, "綠色系")]
            .iter()
            .map(|(side, name)| (name, days.iter().filter(|d| family(&light(d)) == Some(*side)).count()))
            .filter(|(_, k)| *k > 0)
            .map(|(name, k)| format!("{name} {k} 天"))
            .collect();
        s = s.line(format!(
            "每一格說的是「從今天到那天為止」大漲、大跌的機會，不是那一天會漲還是跌。第 6–30 天裡，{}；第 10、20、30 天檢驗過，中間的日子沒有單獨檢驗，差一級是正常的誤差。",
            count.join("、")
        ));
        // 檢驗時算出綠色系、紅色系的日子，20 個交易日後真的漲了嗎（僅供參考）
        let later: Vec<String> = [(-1, "green", "綠色系"), (1, "red", "紅色系")]
            .iter()
            .filter(|(side, _, _)| days.iter().any(|d| family(&light(d)) == Some(*side)))
            .filter_map(|(_, key, name)| {
                let parts: Vec<String> = n["ahead_later"]
                    .as_array()?
                    .iter()
                    .map(|x| {
                        let years = x["to"].as_i64().map_or_else(|| format!("{} 年起", x["from"]), |to| format!("{}–{to} 年", x["from"]));
                        format!("{years} {}（全部的日子 {}）", p(x, key), p(x, "all"))
                    })
                    .collect();
                (!parts.is_empty()).then(|| format!("算出{name}的日子，20 個交易日後收盤比那天高的比例，{}", parts.join("、")))
            })
            .collect();
        out.push(s.line(format!(
            "燈號說的是大漲、大跌的機會比平常高多少，不是那天一定會漲或跌{}。",
            if later.is_empty() { String::new() } else { format!("：{}", later.join("；")) }
        )));
    }
    out
}

/// 一檔股票的燈號說的是什麼（和頁面的 lightWhy 相同）：個股是一個月後比現在高的機會和平常比，跟著大盤的 ETF 照大盤燈號
fn light_why(x: &Value) -> String {
    let Some(l) = x["light"].as_str().filter(|l| family(l).is_some()) else {
        return "沒有燈號：這檔一個月後比現在高的機會沒有歷史驗證（僅供參考），所以不給燈號".into();
    };
    if x["light_from"].as_str() == Some("TAIEX") {
        let inverse = x["light_k"].as_i64().is_some_and(|k| k < 0);
        return format!(
            "{l}：跟著大盤燈號{}（大盤之後 5 個交易日漲、跌超過 2% 的機會和平常比，有歷史驗證）；{CHANCE_NOTE}",
            if inverse { "反過來" } else { "" }
        );
    }
    let lead = match family(l) {
        Some(1) => format!("上漲的機會比平常{}", degree(l)),
        Some(-1) => format!("下跌的機會比平常{}", degree(l)),
        _ => "上漲、下跌的機會都和平常差不多".into(),
    };
    let up = num(&x["prob"]["up"]).map_or("—".into(), |u| format!("{}、比現在低 {}", pct(u), pct_rest(u)));
    let base = num(&x["light_base"]).map_or(String::new(), |b| format!("（平常 {}、{}）", pct(b), pct_rest(b)));
    let place = rank_place(x).map_or(String::new(), |p| format!("{p}；過去排在這裡的，"));
    let weak = match family(l) {
        Some(1) if !place.is_empty() => "；紅色系是比其他股票強，不是一定會漲",
        Some(-1) if !place.is_empty() => "；綠色系是比其他股票弱，不是一定會跌",
        _ => "",
    };
    format!("{l}：{place}一個月後{lead}——比現在高的機會 {up}{base}，有歷史驗證{weak}；{CHANCE_NOTE}")
}

const WHY_NOTE: &str = "「加分、扣分」是核心 AI 排名次的時候影響最大的幾個線索（和同一天其他股票比），不是漲跌的原因。";

/// 這檔的機會和燈號是不是照核心 AI 的排名（2026-12-22 起；crate::stockturn::airank）
fn by_rank(x: &Value) -> bool {
    x["prob"]["up_by"].as_str() == Some(airank::BY)
}

/// 核心 AI 排第幾；沒有排的是 None
fn rank_place(x: &Value) -> Option<String> {
    let (k, n) = (x["prob"]["up_rank"].as_u64()?, x["prob"]["up_n"].as_u64()?);
    by_rank(x).then(|| format!("核心 AI 和同一天其他股票比，這檔排第 {k} 名（共 {n} 檔，第 1 名最看好）"))
}

/// 為什麼排在這裡：加分、扣分的線索（和頁面的 rankWhy 相同）；`first` 先寫加分的，`both` 兩邊都寫
fn rank_why(x: &Value, first: bool, both: bool) -> Option<String> {
    let part = |up: bool| {
        let v: Vec<&str> = x["rank_why"][if up { "up" } else { "down" }].as_array()?.iter().filter_map(Value::as_str).collect();
        (!v.is_empty()).then(|| format!("{}：{}", if up { "加分" } else { "扣分" }, v.join("、")))
    };
    let parts: Vec<String> = [Some(first), both.then_some(!first)].into_iter().flatten().filter_map(part).collect();
    (!parts.is_empty()).then(|| parts.join("；"))
}

/// 核心 AI 從哪一批股票裡挑（後面接檔數）：2026-12-23 起成交金額前 300 名裡，以前的檔沒有 `range`（選股範圍約 100 檔）
fn range_text(d: &Value) -> String {
    d["range"].as_u64().map_or("選股範圍的".into(), |n| format!("成交金額前 {n} 名裡的"))
}

/// 名單的緩衝是什麼、檢驗的結果（權證步驟從核心 AI 的排名檔抄過來的 `keep_tested`；沒有的是 None，以前的檔）
fn keep_text(t: &Value) -> Option<String> {
    let p = |k: &str| num(&t[k]).map(|v| format!("{} 上漲、{} 下跌", pct(v), pct_rest(v)));
    let week = |k: &str| num(&t[k]).map(|v| format!("{:.2}%", v * 100.0));
    Some(format!(
        "進過名單、今天掉到第 11～20 名的叫「續看」，掉出前 20 名（不看好是最後 20 名）才離開（2026-12-23 起，你要求的），比較不會天天換股。\
         檢驗（{}–{} 年，有歷史驗證）：看好的續看一個月後 {}，不看好的續看 {}，同一天全部股票是 {}；\
         扣掉換股的手續費和稅，一週平均比一直換成前 10 名多 {}（{} 年以後 {}）。",
        t["from"].as_i64()?, t["to"].as_i64()?, p("good_up")?, p("bad_up")?, p("all_up")?, week("week_gain")?, t["recent"].as_i64()?, week("week_gain_recent")?
    ))
}

/// 轉折燈（和頁面的 lightTurn 相同）：個股一週內確認轉向的機會 50% 以上、有歷史驗證，而且燈號不是跟著別的（ETF）。
/// 回傳現在是不是上漲趨勢：true 畫成 ↓由上轉下、false 畫成 ↑由下轉上；不是轉折燈是 None。
fn turning(x: &Value) -> Option<bool> {
    let p = &x["prob"];
    let ok = x["light_from"].as_str().is_none_or(str::is_empty)
        && label(&p["turn5_label"], REFERENCE) == VERIFIED
        && num(&p["turn5"]).is_some_and(|v| v >= TURN_P);
    ok.then(|| num(&x["state"]).map(|s| s > 0.0).or_else(|| x["position"]["from_high"].as_bool().map(|h| !h)).unwrap_or(false))
}

/// 一檔股票畫面上的燈號（排行、比較用的短說法）：轉折燈是「↓由上轉下（淺紅）」，括號是原本的燈號；其他是燈號
fn light_of(x: &Value) -> String {
    let color = x["light"].as_str().unwrap_or("—");
    match turning(x) {
        Some(true) => format!("↓由上轉下（{color}）"),
        Some(false) => format!("↑由下轉上（{color}）"),
        None => color.to_string(),
    }
}

/// 轉折燈在說什麼：已經走了一段、快到確認轉向的價位，不是接下來會漲或跌（使用者 2026-12-22 問「為什麼不看好卻是由下轉上」）；
/// 和頁面的 arrowWhy 相同。不是轉折燈是 None
fn arrow_why(x: &Value, as_of: &str) -> Option<String> {
    let (way, end) = if turning(x)? { ("跌", "高") } else { ("漲", "低") };
    let o = &x["position"];
    let ratio = |a: &str, b: &str| Some((num(&o[a])? / num(&o[b]).filter(|v| *v > 0.0)? - 1.0).abs());
    let place = match (ratio("latest", "ext_price"), ratio("confirm", "latest")) {
        (Some(moved), Some(left)) => format!(
            "：它從 {} 的{end}點已經{way}了 {}，再{way} {:.1}% 就算確認轉{way}。",
            short_date(o["ext_date"].as_str().unwrap_or(""), as_of),
            pct(moved),
            left * 100.0
        ),
        _ => "。".into(),
    };
    Some(format!(
        "一週內確認轉{way}的機會 {}（有歷史驗證）{place}說的是已經{way}的這一段，不是接下來會繼續{way}。",
        pct(num(&x["prob"]["turn5"]).unwrap_or(f64::NAN))
    ))
}

/// 一檔股票的燈號一句話：轉折燈先講一週內確認轉向的機會，再講燈號；其他是燈號和它說的機會
fn light_line(x: &Value) -> String {
    match turning(x) {
        Some(down) => format!(
            "{}（轉折燈，半紅半綠），一週內確認轉{}的機會 {}（有歷史驗證）；燈號{}",
            if down { "↓由上轉下" } else { "↑由下轉上" },
            if down { "跌" } else { "漲" },
            pct(num(&x["prob"]["turn5"]).unwrap_or(f64::NAN)),
            light_why(x)
        ),
        None => light_why(x),
    }
}

/// 用以前的燈號問的，說一聲：「紅燈」「綠燈」當成現在的「紅」「綠」；「黃燈」「藍燈」已經不用了
fn old_name_note(old: &[&str]) -> String {
    let mut parts = Vec::new();
    let now: Vec<String> = old
        .iter()
        .filter_map(|l| l.strip_suffix('燈').filter(|c| matches!(*c, "紅" | "綠")).map(|c| format!("「{l}」現在指「{c}」")))
        .collect();
    if !now.is_empty() {
        parts.push(now.join("、"));
    }
    let gone: String = old.iter().filter(|l| matches!(**l, "黃燈" | "藍燈")).map(|l| format!("「{l}」")).collect();
    if !gone.is_empty() {
        parts.push(format!("{gone}是以前的燈號，已經不用了，下面的回答沒有照它挑"));
    }
    format!("{}：2026-12-08 起燈號只說接下來的機會（和平常比），不說過去的走勢；以前的綠燈、黃燈、紅燈、藍燈說的是過去的趨勢。", parts.join("；"))
}

/// 用顏色說的虛線（上漲虛線畫紅色、下跌虛線畫綠色，問「紅色虛線」就是上漲虛線）；長的在前
const DASH_OLD: &[(&str, &str)] = &[
    ("紅色的虛線", "上漲虛線"),
    ("綠色的虛線", "下跌虛線"),
    ("紅色虛線", "上漲虛線"),
    ("綠色虛線", "下跌虛線"),
    ("紅虛線", "上漲虛線"),
    ("綠虛線", "下跌虛線"),
];

/// 問題裡用顏色說的虛線換成名稱（「紅色虛線第 15 天」＝「上漲虛線第 15 天」），也回傳用到的說法，回答時說一聲
fn dash_words(q: &str) -> (String, Vec<(&'static str, &'static str)>) {
    let mut q = q.to_string();
    let mut old = Vec::new();
    for &(was, now) in DASH_OLD {
        if q.contains(was) {
            q = q.replace(was, now);
            old.push((was, now));
        }
    }
    (q, old)
}

/// 用顏色問的虛線，說一聲是哪一條：「綠色虛線」就是「下跌虛線」
fn old_dash_note(old: &[(&str, &str)]) -> String {
    let names: Vec<String> = old.iter().map(|(was, now)| format!("「{was}」就是「{now}」")).collect();
    format!("{}。", names.join("、"))
}

/// 一個月內漲、跌超過 8% 的預警（turning_points.json 的 warnings 名稱）。大盤的第一句是方向機率，
/// 和頁面大盤燈號卡的「一句話」相同（app.js directionHeadline）。
const MONTH_DOWN: &str = "轉空預警（20 日內跌 ≥ 8%）";
const MONTH_UP: &str = "轉多預警（20 日內漲 ≥ 8%）";

/// 一段期間往哪邊：漲的機會比平常多出的 − 跌的機會比平常多出的（和燈號同樣的算法，±5 個百分點以內算差不多）
fn tilt(up: f64, down: f64, base_up: f64, base_down: f64) -> &'static str {
    let e = (up - base_up) - (down - base_down);
    if e >= 0.05 {
        "漲的機會比平常多出得比較多"
    } else if e <= -0.05 {
        "跌的機會比平常多出得比較多"
    } else {
        even(up, down, base_up, base_down)
    }
}

/// 兩邊多出的差不多時怎麼說：漲、跌一起變高是「會震很大，看不出往哪邊」，不能說成和平常差不多（和頁面的 evenText 相同）
fn even(up: f64, down: f64, base_up: f64, base_down: f64) -> &'static str {
    let (a, b) = (up - base_up, down - base_down);
    if a >= 0.05 && b >= 0.05 {
        BOTH_UP
    } else if a <= -0.05 && b <= -0.05 {
        BOTH_DOWN
    } else {
        "漲跌的機會和平常差不多"
    }
}

/// 大盤回答的第一句（「大盤方向機率」後面接的部分）：一個月內 ±8%、5 個交易日後 ±2% 的機會和平常比，再說兩段各往哪邊。
/// 兩週跌超過 3% 的模型沒有通過驗證，不放在第一句。兩段都沒有資料時是 None。
fn direction_headline(t: &Value, n5: &Value) -> Option<String> {
    let mut parts = Vec::new();
    let mut tilts: Vec<(&str, &str)> = Vec::new();
    let ok = |k: &str| t["warnings"][k]["通過"].as_bool() == Some(true);
    // 5 個交易日的一定有歷史驗證；一個月的要兩個預警都通過，第一句才標「有歷史驗證」
    let mut all_verified = true;
    if let (Some(d), Some(u)) = (num(&t["today"]["轉空預警"]), num(&t["today"]["轉多預警"])) {
        let (bd, bu) = (num(&t["bases"]["轉空預警"]), num(&t["bases"]["轉多預警"]));
        let usual = match (bu.map(pct), bd.map(pct)) {
            (Some(a), Some(b)) if a == b => format!("（平常都約 {a}）"),
            (Some(a), Some(b)) => format!("（平常 {a}、{b}）"),
            _ => String::new(),
        };
        all_verified = ok(MONTH_DOWN) && ok(MONTH_UP);
        let check = if all_verified { "" } else { "（僅供參考：沒有通過歷史驗證）" };
        parts.push(format!("一個月內漲超過 8% 的機會 {}、跌超過 8% {}{usual}{check}", pct(u), pct(d)));
        if let (Some(bu), Some(bd)) = (bu, bd) {
            tilts.push(("一個月", tilt(u, d, bu, bd)));
        }
    }
    if let (Some(up), Some(down)) = (num(&n5["up"]), num(&n5["down"])) {
        let (bu, bd) = (num(&n5["base_up"]), num(&n5["base_down"]));
        let usual = match (bu, bd) {
            (Some(a), Some(b)) => format!("（平常 {}、{}）", pct(a), pct(b)),
            _ => String::new(),
        };
        parts.push(format!("5 個交易日後漲超過 2% {}、跌超過 2% {}{usual}", pct(up), pct(down)));
        if let (Some(bu), Some(bd)) = (bu, bd) {
            tilts.push(("5 個交易日", tilt(up, down, bu, bd)));
        }
    }
    if parts.is_empty() {
        return None;
    }
    // 先說結論，再給數字
    let conclusion = match tilts.as_slice() {
        [] => String::new(),
        [(_, a)] => format!("{}。", so(a)),
        [(_, a), (_, b)] if a == b => format!("{}。", so(a)),
        many => format!("{}（兩段不一樣）。", many.iter().map(|(name, w)| format!("{name}{w}")).collect::<Vec<_>>().join("，")),
    };
    Some(format!("{}：{conclusion}{}。", if all_verified { "（有歷史驗證）" } else { "" }, parts.join("；")))
}

/// 兩邊的機會一起變高、變低時，先說是什麼意思（和頁面的 soText 相同）
fn so(tilt: &str) -> String {
    match tilt {
        BOTH_UP => format!("會震得比平常大，往哪邊走看不準（{BOTH_UP}）"),
        BOTH_DOWN => format!("會比平常平靜，往哪邊走看不準（{BOTH_DOWN}）"),
        t => t.to_string(),
    }
}
const BOTH_UP: &str = "漲、跌的機會都比平常高，兩邊差不多";
const BOTH_DOWN: &str = "漲、跌的機會都比平常低，兩邊差不多";

/// 個股回答的第一句：方向機率——一個月後比現在高、比現在低的機會和平常比，再說燈號（使用者 2026-12-08「方向機率都不能清楚」）。
/// 跟著大盤燈號的 ETF、上漲機會沒有驗證過的，照舊用燈號的說法（None）。兩邊先四捨五入再互補，加起來剛好 100%。
fn stock_direction_line(x: &Value) -> Option<String> {
    if x["light_from"].as_str().is_some_and(|s| !s.is_empty()) {
        return None;
    }
    let p = &x["prob"];
    if label(&p["up_label"], VERIFIED) != VERIFIED {
        return None;
    }
    let up = (num(&p["up"])? * 100.0).round();
    let usual = num(&x["light_base"]).map_or(String::new(), |b| {
        let b = (b * 100.0).round();
        format!("平常 {b:.0}%、{:.0}%；", 100.0 - b)
    });
    let light = match x["light"].as_str().filter(|l| family(l).is_some()) {
        Some(l) => {
            let what = match family(l) {
                Some(1) => format!("上漲的機會比平常{}", degree(l)),
                Some(-1) => format!("下跌的機會比平常{}", degree(l)),
                _ => "和平常差不多".into(),
            };
            format!("；燈號{l}（{what}）")
        }
        None => String::new(),
    };
    let turn = turning(x).map_or(String::new(), |down| {
        format!(
            "；{}（轉折燈，半紅半綠），一週內確認轉{}的機會 {}（有歷史驗證）",
            if down { "↓由上轉下" } else { "↑由下轉上" },
            if down { "跌" } else { "漲" },
            pct(num(&p["turn5"]).unwrap_or(f64::NAN))
        )
    });
    Some(format!("一個月後 {up:.0}% 會漲、{:.0}% 會跌（{usual}有歷史驗證）{turn}{light}；{CHANCE_NOTE}", 100.0 - up))
}

/// 之後 5 個交易日：平常的上漲比例（ml/turning_points.py 的 next5）。測過 7 種方法都沒有比這個比例準
/// （docs/preregistration/market_direction_5d.md、market_rebound_5d.md），所以只講平常的比例；和頁面的 next5Line 相同
fn next5_line(t: &Value) -> Option<String> {
    let r = num(&t["next5"]["up_rate"])?;
    let since = t["next5"]["since"].as_str().and_then(|s| s.get(..4)).map_or(String::new(), |y| format!("{y} 年起 "));
    Some(format!(
        "平常約 {} 成會漲、{} 成會跌（{since}5 個交易日後比當天高的比例 {}、比當天低 {}）。測過 7 種方法都沒有比這個比例準，這次會漲還是會跌，看不出和平常有什麼不同",
        (r * 10.0).round() as i64,
        10 - (r * 10.0).round() as i64,
        pct(r),
        pct_rest(r)
    ))
}

/// (標籤, 數字) 的事實清單與補充說明
type FactsAndLines = (Vec<(String, String)>, Vec<String>);

/// 之後 5 個交易日的三個機會（market_next5.json）→ (事實, 補充說明)；和頁面的 next5Line 相同。
/// 三個數字先四捨五入到整數百分比，盤整 = 100 − 漲 − 跌，加起來剛好 100%。
/// 像 2008 年那樣的長空頭裡，漲的機會超過 `top` 的日子實際怎麼走（docs/preregistration/crisis_check_5d.md；
/// 使用者 2026-12-08 同意加上）。和頁面的 next5Line 相同。
fn bear_line(b: &Value, top: f64) -> Option<String> {
    let days = b["days"].as_u64().filter(|d| *d > 0)?;
    let share = |key: &str| b[key].as_u64().map(|k| pct(k as f64 / days as f64));
    Some(format!(
        "像 2008 年那樣的長空頭裡，模型說漲的機會 {} 以上的 {days} 天，實際漲超過 2% 只有 {}、跌超過 2% 有 {}（僅供參考）。",
        pct(top),
        share("up_days")?,
        share("down_days")?
    ))
}

fn next5_parts(n: &Value) -> Option<FactsAndLines> {
    let (up, down) = (num(&n["up"])?, num(&n["down"])?);
    let (u, d) = ((up * 100.0).round(), (down * 100.0).round());
    let f = (100.0 - u - d).max(0.0);
    let base = |k: &str| num(&n[k]).map_or(String::new(), |b| format!("（平常 {}）", pct(b)));
    // 大動包含漲、跌超過 2%：不會比兩邊加起來小；舊的檔案沒有 `big` 時就是兩邊加起來
    let big = num(&n["big"]["p"]).map_or(u + d, |p| (p * 100.0).round().max(u + d));
    let usual = num(&n["big"]["base"])
        .or_else(|| num(&n["base_up"]).zip(num(&n["base_down"])).map(|(a, b)| a + b))
        .map_or(String::new(), |b| format!("（平常 {}）", pct(b)));
    let facts = vec![
        ("大動的機會".to_string(), format!("{big:.0}%{usual}")),
        ("漲超過 2% 的機會".to_string(), format!("{u:.0}%{}", base("base_up"))),
        ("在 ±2% 以內（盤整）的機會".to_string(), format!("{f:.0}%{}", base("base_flat"))),
        ("跌超過 2% 的機會".to_string(), format!("{d:.0}%{}", base("base_down"))),
    ];
    let mut lines = vec!["做多看漲的機會，做空看跌的機會，空手看盤整的機會。".to_string(), BIG_WHAT.to_string()];
    for (v, top, name) in [(up, num(&n["up_top"]), "漲"), (down, num(&n["down_top"]), "跌")] {
        if top.is_some_and(|t| v > t) {
            lines.push(format!("{name}的機會比 2023 年起 95% 的日子都高，這麼高的數字很少見，驗證的依據比較少。"));
            if name == "漲" {
                lines.extend(top.and_then(|t| bear_line(&n["bear_2008"], t)));
            }
        }
    }
    if let Some(c) = n["carried"].as_array().filter(|c| !c.is_empty()) {
        lines.push(format!("今天有 {} 項資料還沒更新，用最近一天的值算。", c.len()));
    }
    lines.push("看得準的是「會不會大動」；往哪邊看不太準，只問 5 天後比今天高還是低，過去只比丟銅板好一點。".into());
    Some((facts, lines))
}

fn verdict_text(v: &str) -> &'static str {
    match v {
        "通過" => "✅ 通過",
        "沒通過" => "❌ 沒通過",
        "還沒做" => "還沒做",
        _ => "只有描述，沒有通過或不通過",
    }
}

fn looks_like_date(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() >= 10 && b[..4].iter().all(u8::is_ascii_digit) && b[4] == b'-' && b[7] == b'-'
}

/// 和頁面相同：四捨五入到整數百分比（.5 進位，和瀏覽器的 toFixed 一樣）。
fn pct(p: f64) -> String {
    if p.is_finite() { format!("{}%", (p * 100.0).round()) } else { "—".into() }
}

/// 另一邊的機會：漲跌（或跑贏、跑輸）兩邊都寫時，先四捨五入一邊、另一邊是 100 減它，加起來剛好 100%
fn pct_rest(p: f64) -> String {
    if p.is_finite() { format!("{}%", 100.0 - (p * 100.0).round()) } else { "—".into() }
}

fn pct1(p: f64) -> String {
    format!("{:.1}%", (p * 1000.0).round() / 10.0)
}

fn signed_pct1(p: f64) -> String {
    format!("{}{}", if p >= 0.0 { "+" } else { "" }, pct1(p))
}

fn price(p: f64) -> String {
    if p >= 100.0 { format!("{p:.0}") } else { format!("{p:.2}") }
}

/// 日期：和資料同一年只寫「月/日」，否則加上年份（和頁面的 dateShort 相同）。
fn short_date(d: &str, as_of: &str) -> String {
    let parts: Vec<&str> = d.split('-').collect();
    let [y, m, day] = parts[..] else { return d.to_string() };
    let (Ok(m), Ok(day)) = (m.parse::<u32>(), day.parse::<u32>()) else { return d.to_string() };
    if as_of.starts_with(y) { format!("{m}/{day}") } else { format!("{y}/{m}/{day}") }
}

/// 「2026-12-17」→（12, 17）
fn date_md(d: &str) -> Option<(u32, u32)> {
    let mut parts = d.split('-').skip(1);
    Some((parts.next()?.parse().ok()?, parts.next()?.parse().ok()?))
}

/// 問題裡的日期（月、日），照出現的順序、不重複：「12/17」「12 月 17 日」「2026-12-17」
fn month_days(q: &str) -> Vec<(u32, u32)> {
    // 數字，和它後面緊接的那個字
    let mut runs: Vec<(u32, char)> = Vec::new();
    // 空白不算字，但「2330 12/21」的空白隔開兩個數字
    let mut text = String::new();
    for w in q.split_whitespace() {
        if text.ends_with(|c: char| c.is_ascii_digit()) && w.starts_with(|c: char| c.is_ascii_digit()) {
            text.push('、');
        }
        text.push_str(w);
    }
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let Some(mut n) = c.to_digit(10) else {
            // 隔著別的字的兩個數字不是同一個日期
            runs.push((0, c));
            continue;
        };
        while let Some(d) = chars.peek().and_then(|c| c.to_digit(10)) {
            n = n.saturating_mul(10).saturating_add(d);
            chars.next();
        }
        let after = chars.peek().copied().unwrap_or(' ');
        if matches!(after, '/' | '-' | '月') {
            chars.next();
        }
        runs.push((n, after));
    }
    let mut out = Vec::new();
    for w in runs.windows(2) {
        let ((m, sep), (d, _)) = (w[0], w[1]);
        if matches!(sep, '/' | '-' | '月') && (1..=12).contains(&m) && (1..=31).contains(&d) && !out.contains(&(m, d)) {
            out.push((m, d));
        }
    }
    out
}

/// 極值之後先反彈（拉回）又回頭 1% 以上時，說明現在的價格是怎麼來的（和頁面「現在的位置」相同，使用者 2026-12-08 要求）。
fn path_line(pos: &Value, as_of: &str) -> Option<String> {
    let fh = pos["from_high"].as_bool()?;
    let (ext, ret, latest) = (num(&pos["ext_price"])?, num(&pos["ret_price"])?, num(&pos["latest"])?);
    let (ext_d, ret_d) = (pos["ext_date"].as_str()?, pos["ret_date"].as_str()?);
    let back = (latest / ret - 1.0).abs();
    if back < 0.01 {
        return None;
    }
    let days = pos["ret_days"].as_u64().filter(|n| *n > 0).map(|n| format!(" {n} 個交易日")).unwrap_or_default();
    Some(if fh {
        format!("{} 最低 {} 之後反彈到 {} 的 {}（漲了 {}），接著{days}又跌了 {}。",
                short_date(ext_d, as_of), price(ext), short_date(ret_d, as_of), price(ret), pct(ret / ext - 1.0), pct(back))
    } else {
        format!("{} 最高 {} 之後拉回到 {} 的 {}（跌了 {}），接著{days}又漲了 {}。",
                short_date(ext_d, as_of), price(ext), short_date(ret_d, as_of), price(ret), pct(1.0 - ret / ext), pct(back))
    })
}

/// 大盤現在的位置（和頁面「現在的位置」的 swingSentence 相同，20% 的大波段）：已經發生的，不是預測，燈號不看它。
/// 反彈到高點又跌回來時說明現在的價格是怎麼來的（使用者 2026-12-08 要求）。
fn swing_line(t: &Value) -> Option<String> {
    let sw = &t["swing"];
    let (prev, ext, rev) = (&sw["上一個 20% 轉折"], &sw["之後極值"], &sw["反向極值"]);
    let as_of = t["as_of"].as_str().unwrap_or("");
    let from_high = prev["型別"].as_str()? == "高點";
    let (pivot, ext_p, latest, confirm) = (num(&prev["指數"])?, num(&ext["指數"])?, num(&sw["最新"])?, num(&sw["確認反轉的價位（20%）"])?);
    let (pivot_d, ext_d) = (prev["日期"].as_str()?, ext["日期"].as_str()?);
    let d = |x: &str| short_date(x, as_of);
    let p = |x: f64| if x >= 1000.0 { thousands(x.round() as i64) } else { price(x) };
    let back = (latest / ext_p - 1.0).abs();
    let gap = (confirm / latest - 1.0).abs();
    let need = if gap < 0.01 { pct1(gap) } else { pct(gap) };
    let days = rev["之後交易日數"].as_u64().filter(|n| *n > 0).map(|n| format!(" {n} 個交易日")).unwrap_or_default();
    let ret = num(&rev["指數"]).filter(|r| *r > 0.0).zip(rev["日期"].as_str()).filter(|(r, _)| (latest / r - 1.0).abs() >= 0.01);
    let (hi_lo, lo_hi) = if from_high { ("最高", "最低") } else { ("最低", "最高") };
    let near = |x: &str| if back < 0.005 { format!("{x}{lo_hi}點附近") } else { String::new() };
    let now = match ret {
        Some((r, rd)) => {
            let (turn, again, first) = if from_high { ("反彈", "跌", r / ext_p - 1.0) } else { ("拉回", "漲", 1.0 - r / ext_p) };
            let rel = if back < 0.005 { near("回到") } else { format!("比{lo_hi}點{} {}", if from_high { "高" } else { "低" }, pct(back)) };
            format!(
                "之後{turn}到 {} 的 {}（從{lo_hi}點{} {}），接著{days}又{again}了 {}，所以現在是 {}，{rel}。",
                d(rd),
                p(r),
                if from_high { "漲了" } else { "跌了" },
                pct(first),
                pct((latest / r - 1.0).abs()),
                p(latest)
            )
        }
        None => {
            let rel = if back < 0.005 { near("就在") } else { format!("已從{lo_hi}點{} {}", if from_high { "反彈" } else { "拉回" }, pct(back)) };
            format!("現在 {}，{rel}。", p(latest))
        }
    };
    let chance = num(&sw["一個月內確認反轉的機率"]).map_or(String::new(), |v| {
        let check = if sw["機率的驗證"].as_str().is_some_and(|s| s.starts_with(VERIFIED)) {
            "（有歷史驗證）。"
        } else {
            "（僅供參考：這個算法用在大盤，過去沒有通過驗證）。"
        };
        format!("一個月內確認{}的機會約 {}{check}", if from_high { "轉成上漲" } else { "轉成下跌" }, pct(v))
    });
    Some(format!(
        "{} {hi_lo} {}，{}到 {} {lo_hi} {}，{}了 {}；{now}要{}到 {}（還差 {need}），才算確認轉成{}的大波段。{chance}",
        d(pivot_d),
        p(pivot),
        if from_high { "跌" } else { "漲" },
        d(ext_d),
        p(ext_p),
        if from_high { "跌" } else { "漲" },
        pct((ext_p / pivot - 1.0).abs()),
        if from_high { "漲" } else { "跌" },
        p(confirm),
        if from_high { "上漲" } else { "下跌" }
    ))
}

fn thousands(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

fn shorten(s: &str, max: usize) -> String {
    if s.chars().count() <= max { s.to_string() } else { format!("{}…", s.chars().take(max).collect::<String>()) }
}

/// 加 n 個平日（不扣國定假日，所以是「約」）。
fn add_trading_days(mut d: NaiveDate, n: i64) -> NaiveDate {
    let mut left = n;
    while left > 0 {
        d += Duration::days(1);
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
            left -= 1;
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn brain() -> Brain {
        let st = json!({
            "as_of": "2026-12-03",
            "stocks": [
                {"stock_id": "2330", "name": "台積電", "light": "深綠", "light_base": 0.54,
                 "position": {"from_high": true, "latest": 2315.0, "confirm": 2432.6, "ext_date": "2026-11-20", "ext_price": 2100.0,
                              "ret_date": "2026-12-01", "ret_price": 2450.0, "ret_days": 2},
                 "prob": {"up": 0.36, "up_label": "有歷史驗證", "turn5": 0.23, "turn5_label": "有歷史驗證", "turn": 0.59,
                          "turn_label": "有歷史驗證", "beat": 0.51, "up30": 0.6, "up30_label": "有歷史驗證"}},
                {"stock_id": "2454", "name": "聯發科", "light": "淺紅", "light_base": 0.54,
                 "position": {"from_high": false, "latest": 1400.0, "confirm": 1300.0},
                 "prob": {"up": 0.57, "turn5": 0.62, "turn5_label": "有歷史驗證", "turn": 0.7, "turn_label": "有歷史驗證"}},
                {"stock_id": "3661", "name": "世芯-KY", "light": "淺綠", "light_base": 0.54, "prob": {"up": 0.5}}
            ],
            "watch": [{"stock_id": "00632R", "name": "元大台灣50反1", "light": "深綠", "light_from": "TAIEX", "light_k": -1,
                       "prob": {"up": 0.31, "up_label": "僅供參考"}}]
        });
        let tp = json!({"as_of": "2026-12-03", "light": "深紅", "light_as_of": "2026-12-03",
            "light_chances": {"up": 0.5917, "down": 0.1931, "base_up": 0.2196, "base_down": 0.1589},
            "today": {"轉空預警": 0.42, "轉多預警": 0.31}, "bases": {"轉空預警": 0.09, "轉多預警": 0.08},
            "warnings": {"轉空預警（20 日內跌 ≥ 8%）": {"通過": true}, "轉多預警（20 日內漲 ≥ 8%）": {"通過": true}},
            "reasonable_move": {"1 日": 300.0, "20 日": 1800.0},
            "swing": {"上一個 20% 轉折": {"型別": "高點", "日期": "2026-10-06", "指數": 49822.55}, "之後極值": {"日期": "2026-11-20", "指數": 36033.29},
                      "最新": 38886.28, "反向極值": {"日期": "2026-12-01", "指數": 42043.09, "之後交易日數": 2},
                      "確認反轉的價位（20%）": 43239.948, "一個月內確認反轉的機率": 0.5366, "機率的驗證": "僅供參考"},
            "next5": {"up_rate": 0.5754, "since": "2010-01-04", "days": 4089}});
        let pt = json!({"direction": {"market": {"10": {"up": 0.66, "base": 0.61, "feasibility": [0.15, 0.28]}},
            "big_down": {"p": 0.14, "base": 0.047, "calib_max": 0.12}, "big_up5": {"p": 0.16, "base": 0.079, "calib_max": 0.157}, "big_up": {"p": 0.58, "base": 0.21}}});
        let wt = json!({"as_of": "2026-12-03", "horizon": 15, "directional": {"rule": "方向機率", "light_rule": true,
            "each": {"2330": {"puts": [{"code": "07001P", "name": "台積電售01", "last_day": "2027-02-01", "feasibility": 0.12, "strike": 2200.0, "ask": 1.5}],
                              "calls": [], "n_puts": 3, "n_calls": 0},
                     "2454": {"calls": [{"code": "070001", "name": "聯發科購01", "last_day": "2027-03-01", "feasibility": 0.66}], "puts": []}},
            "top": [{"stock_id": "2454", "stock_name": "聯發科", "side": "看多", "chance": 0.57, "feasibility": 0.66,
                     "leg": {"name": "聯發科購01", "code": "070001", "last_day": "2027-03-01"}}]},
            "note": "權證的機率是模型推算的。",
            "top": [{"stock_id": "2317", "stock_name": "鴻海", "feasibility": 0.92, "p_win": 0.29, "mean": 0.011, "lot_ratio": [11, 8],
                     "legs": [{"name": "鴻海購01"}, {"name": "鴻海售05"}]},
                    {"stock_id": "2454", "stock_name": "聯發科", "feasibility": 0.002, "p_win": 0.26, "mean": -0.018, "lot_ratio": [4, 9],
                     "legs": [{"name": "聯發科購03"}, {"name": "聯發科售03"}]}]});
        let mut wt = wt;
        wt["all"] = wt["top"].clone();
        let k = Knowledge {
            learned_at: "2026-12-04 23:00:00".into(),
            stocks: vec![
                StockName { id: "2002".into(), name: "中鋼".into(), market: "上市".into(), industry: Some("鋼鐵工業".into()) },
                StockName { id: "2371".into(), name: "大同".into(), market: "上市".into(), industry: None },
            ],
            experiments: parse_experiments(
                "## 大盤方向\n\n| 實驗 | 規則 | 結果 | 程式 |\n|---|---|---|---|\n| 技術指標 | RSI、KD、MACD 15 種訊號 | ❌ 無一 \\|t\\| > 2 | `x.py` |\n\
                 | 乖離率 > +5% | 驗證期 t = 3.19 | ❌ 保留期 −1.10% | — |\n",
            ),
            ..Default::default()
        };
        let line = |close: f64| json!({"close": [close]});
        let mut cc = json!({"as_of": "2026-12-03",
            "stocks": {"2330": line(100.0), "2454": line(200.0), "3661": line(50.0), "00632R": line(20.0)}});
        for (id, name) in [("2330", "台積電"), ("2454", "聯發科"), ("3661", "世芯-KY"), ("00632R", "元大台灣50反1")] {
            cc["stocks"][id]["name"] = json!(name);
        }
        let n5 = json!({"as_of": "2026-12-03", "up": 0.5917, "flat": 0.2152, "down": 0.1931, "base_up": 0.2196, "base_flat": 0.6215,
            "base_down": 0.1589, "up_top": 0.549, "down_top": 0.312, "carried": [],
            "bear_2008": {"days": 179, "up_days": 73, "down_days": 55}});
        Brain::from_parts(k, st, cc, tp, pt, wt, json!({}), json!({}), json!({}), n5)
    }

    fn ask(q: &str) -> BrainReply {
        brain().ask(q, &BrainCtx::default())
    }

    #[test]
    fn normalizes_full_width_and_case() {
        assert_eq!(normalize("２３３０ 和 00632r？"), "2330 和 00632R?");
    }

    #[test]
    fn finds_codes_but_not_quantities() {
        assert_eq!(codes("2330 和 00632R"), vec![(0, "2330".to_string()), (9, "00632R".to_string())]);
        assert!(codes("2027年會漲嗎").is_empty());
        assert!(codes("跌到 9000 點").is_empty());
        assert!(codes("20261204").is_empty());
    }

    #[test]
    fn stock_by_code_name_and_pronoun() {
        let r = ask("2330 怎麼樣");
        assert_eq!(r.kind, "stock");
        assert!(
            r.headline.starts_with("2330 台積電：一個月後 36% 會漲、64% 會跌（平常 54%、46%；有歷史驗證）；燈號深綠"),
            "{}",
            r.headline
        );
        assert_eq!(r.ctx.stock.as_deref(), Some("2330"));
        let facts: Vec<&Fact> = r.sections.iter().flat_map(|s| &s.facts).collect();
        assert!(facts.iter().any(|f| f.label.contains("上漲的機會") && f.value == "36%" && f.check == VERIFIED));
        assert!(facts.iter().any(|f| f.label.contains("下跌的機會") && f.value == "64%"));
        assert!(facts.iter().any(|f| f.label.contains("確認由跌轉漲")));
        assert_eq!(ask("台積電呢").ctx.stock.as_deref(), Some("2330"));
        assert_eq!(ask("世芯怎樣").ctx.stock.as_deref(), Some("3661"));
        let b = brain();
        let r = b.ask("它怎麼樣", &BrainCtx { stock: Some("2454".into()) });
        assert_eq!((r.kind.as_str(), r.ctx.stock.as_deref()), ("stock", Some("2454")));
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("在「一週內可能確認轉向」的名單")));
        assert!(r.sections.iter().flat_map(|s| &s.facts).any(|f| f.value.contains("在看好（買認購）名單")));
    }

    #[test]
    fn stock_follow_up_answers_only_the_part_asked() {
        let b = brain();
        let ctx = BrainCtx { stock: Some("2454".into()) };
        let titles = |r: &BrainReply| r.sections.iter().map(|s| s.title.clone()).collect::<Vec<_>>();
        let r = b.ask("它在權證名單嗎", &ctx);
        assert_eq!(titles(&r), vec!["名單"]);
        assert_eq!(r.suggestions.first().map(String::as_str), Some("聯發科的全部數字"));
        // 「全部數字」不是任何一段的關鍵字：回全部
        assert!(b.ask("聯發科的全部數字", &BrainCtx::default()).sections.len() > 2);
        let r = b.ask("它會漲嗎", &ctx);
        assert_eq!(r.sections.len(), 1);
        assert!(r.sections[0].title.starts_with("接下來"), "{:?}", titles(&r));
        // 燈號說的是接下來的機會，在「接下來」那一段；現在的位置在「現在」
        let r = b.ask("它的燈號和名單", &ctx);
        assert_eq!(titles(&r), vec!["接下來（2026-12-03 收盤後的資料）", "名單"]);
        assert!(r.sections[0].lines[0].starts_with("燈號：↓由上轉下（轉折燈，半紅半綠）"), "{:?}", r.sections[0].lines);
        assert_eq!(titles(&b.ask("它現在的位置", &ctx)), vec!["現在"]);
        // 測試資料沒有四種走勢：問了也回全部
        assert!(ask("2330 的四種走勢").sections.len() > 2);
        assert!(ask("台積電現在怎樣").sections.len() > 2);
    }

    #[test]
    fn compare_and_not_covered() {
        let r = ask("台積電和聯發科比較");
        assert_eq!(r.kind, "compare");
        assert_eq!(r.sections.len(), 2);
        let r = ask("2002");
        assert!(r.headline.contains("不在系統每天看的股票（成交金額前 100 檔）裡"), "{}", r.headline);
        // 只在證券清單裡的兩個字名稱：整句只有名稱才算
        assert_eq!(ask("大同").ctx.stock.as_deref(), Some("2371"));
        assert_ne!(ask("大同小異的方法有用嗎").kind, "stock");
        assert!(ask("9999 怎麼樣").headline.contains("找不到代號 9999"));
    }

    #[test]
    fn etf_light_follows_market() {
        let r = ask("00632R");
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("跟著大盤燈號反過來")));
    }

    #[test]
    fn market_light_says_future_chances() {
        let t = brain().tp.clone();
        assert_eq!(
            market_light_line(&t, &Value::Null),
            "深紅：之後 5 個交易日往上的機會比平常高很多——漲超過 2% 的機會 59%（平常 22%）、跌超過 2% 19%（平常 16%）（有歷史驗證）"
        );
        // 沒有 light_chances 時用 market_next5.json；燈號是別天算的要說
        let other = json!({"as_of": "2026-12-04", "light": "灰", "light_as_of": "2026-12-03"});
        assert_eq!(
            market_light_line(&other, &json!({"up": 0.25, "down": 0.18, "base_up": 0.22, "base_down": 0.16})),
            "灰：之後 5 個交易日漲跌的機會和平常差不多，方向沒有把握（2026-12-03 收盤後的機會）——漲超過 2% 的機會 25%（平常 22%）、跌超過 2% 18%（平常 16%）（有歷史驗證）"
        );
        assert!(market_light_line(&json!({"light": "淺綠"}), &json!({"up": 0.1, "down": 0.3})).starts_with("淺綠：之後 5 個交易日往下的機會比平常高一些——"));
        // 以前的燈號名稱不算
        assert!(market_light_line(&json!({"light": "綠燈"}), &Value::Null).starts_with("今天沒有燈號"));
        // 現在的位置：和頁面相同的句子（反彈到高點又跌回來要說）
        assert_eq!(
            swing_line(&t).unwrap(),
            "10/6 最高 49,823，跌到 11/20 最低 36,033，跌了 28%；之後反彈到 12/1 的 42,043（從最低點漲了 17%），接著 2 個交易日又跌了 8%，\
             所以現在是 38,886，比最低點高 8%。要漲到 43,240（還差 11%），才算確認轉成上漲的大波段。\
             一個月內確認轉成上漲的機會約 54%（僅供參考：這個算法用在大盤，過去沒有通過驗證）。"
        );
        let up = json!({"as_of": "2026-12-03", "swing": {"上一個 20% 轉折": {"型別": "低點", "日期": "2026-04-09", "指數": 18000.0},
            "之後極值": {"日期": "2026-12-01", "指數": 24000.0}, "最新": 23990.0, "確認反轉的價位（20%）": 19200.0}});
        assert_eq!(
            swing_line(&up).unwrap(),
            "4/9 最低 18,000，漲到 12/1 最高 24,000，漲了 33%；現在 23,990，就在最高點附近。要跌到 19,200（還差 20%），才算確認轉成下跌的大波段。"
        );
        assert_eq!(swing_line(&json!({})), None);
    }

    #[test]
    fn market_answer_starts_with_direction_chances() {
        let ok = json!({"通過": true});
        let t = json!({
            "today": {"轉空預警": 0.411, "轉多預警": 0.266},
            "bases": {"轉空預警": 0.104, "轉多預警": 0.102},
            "warnings": {"轉空預警（20 日內跌 ≥ 8%）": ok, "轉多預警（20 日內漲 ≥ 8%）": ok}
        });
        let n5 = json!({"up": 0.59, "down": 0.19, "base_up": 0.22, "base_down": 0.16});
        // 第一句：一個月內 ±8%、5 個交易日後 ±2%，漲跌同一個門檻和平常比，再說兩段各往哪邊（使用者 2026-12-08）
        assert_eq!(
            direction_headline(&t, &n5).unwrap(),
            "（有歷史驗證）：一個月跌的機會比平常多出得比較多，5 個交易日漲的機會比平常多出得比較多（兩段不一樣）。\
             一個月內漲超過 8% 的機會 27%、跌超過 8% 41%（平常都約 10%）；5 個交易日後漲超過 2% 59%、跌超過 2% 19%（平常 22%、16%）。"
        );
        // 一個月的預警沒有通過驗證：不標有歷史驗證；只有一段時只說那一段
        let calm = json!({"today": {"轉空預警": 0.12, "轉多預警": 0.1}, "bases": {"轉空預警": 0.1, "轉多預警": 0.12}});
        assert_eq!(
            direction_headline(&calm, &Value::Null).unwrap(),
            "：漲跌的機會和平常差不多。一個月內漲超過 8% 的機會 10%、跌超過 8% 12%（平常 12%、10%）（僅供參考：沒有通過歷史驗證）。"
        );
        let up = json!({"today": {"轉空預警": 0.1, "轉多預警": 0.3}, "bases": {"轉空預警": 0.1, "轉多預警": 0.1},
            "warnings": {"轉空預警（20 日內跌 ≥ 8%）": ok, "轉多預警（20 日內漲 ≥ 8%）": ok}});
        assert!(direction_headline(&up, &n5).unwrap().starts_with("（有歷史驗證）：漲的機會比平常多出得比較多。一個月內"));
        // 漲、跌一起變高：不能說和平常差不多（2026-12-24 的數字：27%、26% 對平常 10%）
        let wild = json!({"today": {"轉空預警": 0.263, "轉多預警": 0.266}, "bases": {"轉空預警": 0.104, "轉多預警": 0.102}});
        let gray = json!({"up": 0.33, "down": 0.30, "base_up": 0.22, "base_down": 0.16});
        assert!(direction_headline(&wild, &gray).unwrap().starts_with("：會震得比平常大，往哪邊走看不準（漲、跌的機會都比平常高，兩邊差不多）。"));
        let line = market_light_line(&json!({"light": "灰"}), &gray);
        assert!(line.starts_with("灰：之後 5 個交易日漲、跌的機會都比平常高，兩邊差不多，方向沒有把握"), "{line}");
        assert_eq!(direction_headline(&Value::Null, &Value::Null), None);

        // 大盤的回答：第一句就是方向機率；方向機率一段放全部的漲跌機會，大跌預警另一段，再來是燈號、現在的位置
        let m = ask("大盤現在怎樣");
        assert!(m.headline.starts_with("大盤方向機率（有歷史驗證）：一個月") && m.headline.contains("一個月內漲超過 8% 的機會 "), "{}", m.headline);
        assert!(m.headline.contains("5 個交易日後漲超過 2% 59%、跌超過 2% 19%（平常 22%、16%）"), "{}", m.headline);
        assert!(!m.headline.contains("沒有把握"), "{}", m.headline);
        assert_eq!(ask("方向機率").headline, m.headline, "「方向機率」問的是大盤");
        let titles: Vec<&str> = m.sections.iter().map(|s| s.title.as_str()).collect();
        let at = |name: &str| titles.iter().position(|s| s.starts_with(name));
        let (Some(dir_at), Some(alarm), Some(light)) = (at("方向機率（"), at("大漲、大跌預警"), titles.iter().position(|s| *s == "燈號")) else {
            panic!("{titles:?}");
        };
        assert!(dir_at < alarm && alarm < light, "{titles:?}");
        assert!(at("接下來兩週").is_none() && at("接下來一個月").is_none(), "舊的段落合進方向機率：{titles:?}");
        assert!(m.sections[light].lines[0].starts_with("深紅：之後 5 個交易日往上的機會比平常高很多——漲超過 2% 的機會 59%"), "{:?}", m.sections[light].lines);
        assert!(m.sections[light].lines.iter().any(|l| l.starts_with("這是機會，不是買賣建議")), "{:?}", m.sections[light].lines);
        let pos = titles.iter().position(|s| s.starts_with("現在的位置")).expect("現在的位置");
        assert!(pos > light, "{titles:?}");
        assert!(m.sections[pos].lines[0].contains("之後反彈到 12/1 的 42,043"), "{:?}", m.sections[pos].lines);
        assert!(!m.sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("燈號才會轉成")), "燈號不看趨勢");
        // 方向機率：5 天 ±2%、兩週 ±3%、一個月 ±8%，每段漲跌同一個門檻；兩週跌超過 3% 的模型沒有通過驗證，只寫算不準
        let dir = &m.sections[dir_at];
        assert_eq!(dir.title, "方向機率（2026-12-03 收盤後；每段期間漲、跌用同一個門檻）");
        let facts: Vec<(&str, &str, &str)> = dir.facts.iter().map(|f| (f.label.as_str(), f.value.as_str(), f.check.as_str())).collect();
        // 先說會不會大動（看得準的那一件），再說往哪邊（使用者 2026-12-23「結果預測差太多」；market_morning.md）
        assert_eq!(&facts[..4], &[
            ("5 個交易日內大動", "78%（平常 38%）", VERIFIED),
            ("5 個交易日後漲超過 2%", "59%（平常 22%）", VERIFIED),
            ("5 個交易日後在 ±2% 以內（盤整）", "22%（平常 62%）", VERIFIED),
            ("5 個交易日後跌超過 2%", "19%（平常 16%）", VERIFIED),
        ]);
        assert_eq!(facts[5], ("兩週（10 個交易日）後跌超過 3%", "算不準", REFERENCE), "{facts:?}");
        assert!(facts[4].0 == "兩週（10 個交易日）後漲超過 3%" && facts[4].2 == VERIFIED, "{facts:?}");
        assert!(facts[6].0 == "一個月（20 個交易日）內漲超過 8%" && facts[7].0 == "一個月（20 個交易日）內跌超過 8%", "{facts:?}");
        assert!(!facts.iter().any(|f| f.0.contains("5%")), "跌超過 5% 不在方向機率裡：{facts:?}");
        assert!(dir.lines[0].starts_with("怎麼看：每段期間漲、跌用同一個門檻"), "{:?}", dir.lines);
        assert_eq!(dir.lines[1], "做多看漲的機會，做空看跌的機會，空手看盤整的機會。");
        assert!(dir.lines[2].starts_with("大動是 5 天合起來漲跌超過 2%，或中間有一段漲、跌超過 3%"), "{:?}", dir.lines);
        assert!(dir.lines[3].starts_with("漲的機會比 2023 年起 95% 的日子都高"), "{:?}", dir.lines);
        // 很少見的高數字：接著說像 2008 年的長空頭裡實際怎麼走（crisis_check_5d.md）
        assert_eq!(
            dir.lines[4],
            "像 2008 年那樣的長空頭裡，模型說漲的機會 55% 以上的 179 天，實際漲超過 2% 只有 41%、跌超過 2% 有 31%（僅供參考）。"
        );
        assert!(dir.lines.iter().any(|l| l.contains("只比丟銅板好一點")), "{:?}", dir.lines);
        assert!(dir.lines.iter().any(|l| l.starts_with("兩週跌超過 3% 的模型 2026-12-08 檢驗沒有通過")), "{:?}", dir.lines);
        let alarm = &m.sections[alarm];
        // 有大跌預警就有大漲預警（使用者 2026-12-24）
        assert_eq!(alarm.title, "大漲、大跌預警（兩週後漲、跌超過 5%）");
        let both: Vec<(&str, &str, &str)> = alarm.facts.iter().map(|f| (f.label.as_str(), f.value.as_str(), f.check.as_str())).collect();
        assert_eq!(both, [
            ("大漲預警：兩週（10 個交易日）後漲超過 5% 的機會", "16%（平常 8%），比驗證過的都高", VERIFIED),
            ("大跌預警：兩週（10 個交易日）後跌超過 5% 的機會", "14%（平常 5%），比驗證過的都高", VERIFIED),
        ]);
        let mut one = brain();
        one.pt["direction"]["big_up5"] = Value::Null;
        let a = one.ask("大盤現在怎樣", &BrainCtx::default());
        assert!(a.sections.iter().flat_map(|s| &s.facts).any(|f| f.label.starts_with("大漲預警") && f.value == "今天沒有算出來"), "少一邊要說");
        // 有兩週的平常比例時寫出來
        let mut b = brain();
        b.n5["two_week"] = json!({"horizon": 10, "threshold": 0.03, "up": 0.22, "down": 0.152, "days": 4900});
        let m2 = b.ask("大盤現在怎樣", &BrainCtx::default());
        let two = m2.sections[0].facts.iter().find(|f| f.label == "兩週（10 個交易日）後跌超過 3%").unwrap();
        assert_eq!(two.value, "算不準（平常 15%）");
        assert!(!m.sections.iter().flat_map(|s| &s.facts).any(|f| f.label.contains("10 個交易日後會漲")), "方向模型不列");
        let calm = json!({"up": 0.2, "down": 0.1, "up_top": 0.549, "down_top": 0.312, "carried": ["foreign_net_20"],
            "bear_2008": {"days": 179, "up_days": 73, "down_days": 55}});
        let (f, l) = next5_parts(&calm).unwrap();
        // 大動、漲、盤整、跌；沒有平常的比例時不寫
        assert_eq!(f.iter().map(|x| x.1.as_str()).collect::<Vec<_>>(), ["30%", "20%", "70%", "10%"]);
        assert_eq!(l[2], "今天有 1 項資料還沒更新，用最近一天的值算。");
        // 新的檔案：大動的機會另外算（中間漲、跌過 3% 也算），不會比漲、跌加起來小
        let with = |p: f64| next5_parts(&json!({"up": 0.32, "down": 0.4, "big": {"p": p, "base": 0.45, "raw": p}})).unwrap().0.remove(0);
        assert_eq!((with(0.783).1.as_str(), with(0.72).1.as_str()), ("78%（平常 45%）", "72%（平常 45%）"));
        assert!(!l.iter().any(|x| x.contains("2008")), "數字不高時不提 2008 年：{l:?}");
        assert_eq!(next5_parts(&json!({})), None);
        // 沒有 market_next5.json：退回平常的上漲比例
        assert!(next5_line(&json!({"next5": {"up_rate": 0.5754, "since": "2010-01-04"}})).unwrap().starts_with("平常約 6 成會漲、4 成會跌（2010 年起 5 個交易日後比當天高的比例 58%、比當天低 42%）"));
        assert_eq!(next5_line(&json!({})), None);
        // 個股的第一句：方向機率（一個月後比現在高、比現在低，和平常比），再說燈號；跟著大盤的 ETF 用大盤的說法；沒有驗證過的不給燈號
        let h = ask("3661").headline;
        assert!(
            h.starts_with("3661 世芯-KY：一個月後 50% 會漲、50% 會跌（平常 54%、46%；有歷史驗證）；燈號淺綠（下跌的機會比平常高一些）"),
            "{h}"
        );
        assert!(ask("2330").headline.contains("；燈號深綠（下跌的機會比平常高很多）；這是機會，不是買賣建議。"), "{}", ask("2330").headline);
        assert!(ask("00632R").headline.contains("深綠：跟著大盤燈號反過來（大盤之後 5 個交易日"), "{}", ask("00632R").headline);
        assert_eq!(stock_direction_line(&json!({"prob": {"up": 0.6, "up_label": "僅供參考"}})), None);
        assert!(light_why(&json!({"prob": {"up": 0.6}})).starts_with("沒有燈號"));
        assert!(light_why(&json!({"light": "灰", "light_base": 0.54, "prob": {"up": 0.55}})).starts_with("灰：一個月後上漲、下跌的機會都和平常差不多——比現在高的機會 55%、比現在低 45%（平常 54%、46%）"));
        // 反彈到高點又跌回來：和頁面「現在的位置」相同的說明
        let lines: Vec<String> = ask("2330").sections.iter().flat_map(|s| s.lines.clone()).collect();
        assert!(lines.contains(&"11/20 最低 2100 之後反彈到 12/1 的 2450（漲了 17%），接著 2 個交易日又跌了 6%。".to_string()), "{lines:?}");
        // 離反彈高點不到 1%、或沒有資料時不寫
        assert_eq!(path_line(&json!({"from_high": true, "ext_date": "2026-11-20", "ext_price": 100.0, "ret_date": "2026-12-01",
                                     "ret_price": 110.0, "ret_days": 1, "latest": 109.5}), "2026-12-03"), None);
        assert_eq!(path_line(&json!({"from_high": false, "latest": 1400.0}), "2026-12-03"), None);
        let up = path_line(&json!({"from_high": false, "ext_date": "2025-12-30", "ext_price": 200.0, "ret_date": "2026-01-05",
                                   "ret_price": 180.0, "ret_days": 3, "latest": 190.0}), "2026-01-08").unwrap();
        assert_eq!(up, "2025/12/30 最高 200 之後拉回到 1/5 的 180（跌了 10%），接著 3 個交易日又漲了 6%。");
    }

    #[test]
    fn pasted_rust_code_goes_to_the_checker() {
        let q = format!("這段有錯嗎？\n```rust\n{}```", crate::coder::check_cases::USER_EXAMPLE);
        let r = ask(&q);
        assert_eq!(r.kind, "code_check", "{}", r.headline);
        assert!(r.headline.starts_with("我在沙盒裡編譯、執行"));
        // 貼程式又要改寫：先檢查
        assert_eq!(ask("幫我改寫這段 fn add(a: i32, b: i32) -> i32 { a + b }").kind, "code_check");
        // 沒有程式本體的不算
        for q in ["fn main 是什麼", "Rust 的 impl 怎麼用", "用 Rust 寫一個函式，把字串反轉"] {
            assert_ne!(ask(q).kind, "code_check", "{q}");
        }
    }

    #[test]
    fn code_requests_go_to_the_writer() {
        for q in ["用 Rust 寫一個函式，把字串反轉", "寫一個函式算 2330 的移動平均", "write a Rust function that reverses a string", "幫我寫程式", "實作一個 trait"] {
            assert!(is_code_request(q), "{q}");
        }
        for q in ["Rust 的 ownership 是什麼", "how do I read a file in Rust", "書裡寫了什麼", "安全邊際是誰寫的", "書裡怎麼寫程式交易", "台積電怎麼樣"] {
            assert!(!is_code_request(q), "{q}");
        }
        // 測試用的大腦沒有資料目錄：沒有考試結果，不開
        let r = ask("寫一個函式算 2330 的移動平均");
        assert_eq!(r.kind, "code_off", "{}", r.headline);
        assert_eq!(ask("寫一個 Python 程式").headline, "我只會寫 Rust");
    }

    /// 名詞解釋裡寫的成績，和檢驗的常數是同樣的數字（重考以後常數換了，文字沒跟著改就會失敗）
    #[test]
    fn glossary_quotes_the_tested_numbers() {
        use crate::stockrank::live::{KEEP_TESTED as K, TESTED as T, TESTED_RECENT as R};
        let has = |title: &str, wants: &[String]| {
            let text = GLOSSARY.iter().find(|g| g.1.starts_with(title)).unwrap().2;
            for w in wants {
                assert!(text.contains(w.as_str()), "「{title}」裡沒有「{w}」：\n{text}");
            }
        };
        let (a, b) = ([T.top_up, T.all_up, T.bottom_up].map(pct), [R.top_up, R.all_up, R.bottom_up].map(pct));
        let (c, e) = ([T.top_up, T.all_up, T.bottom_up].map(pct_rest), [R.top_up, R.all_up, R.bottom_up].map(pct_rest));
        has("看好、不看好名單", &[
            format!(
                "檢驗 {}–{} 年：看好的 10 檔一個月後 {} 上漲、{} 下跌，全部股票 {}、{}，不看好的 {}、{}；{} 年以後上漲的是 {}、{}、{}，下跌的是 {}、{}、{}。",
                T.from, T.to, a[0], c[0], a[1], c[1], a[2], c[2], R.from, b[0], b[1], b[2], e[0], e[1], e[2]
            ),
            format!("不是一定會漲（檢驗裡平均漲 {}，全部股票平均漲 {}）", pct1(T.top_ret), pct1(T.all_ret)),
            format!("不是一定會跌（檢驗裡平均跌 {}）", pct1(-T.bottom_ret)),
        ]);
        has("續看", &[
            format!("看好的續看一個月後 {} 上漲、{} 下跌，同一天全部股票 {}、{}，不看好的續看 {}、{}。",
                pct(K.good_up), pct_rest(K.good_up), pct(K.all_up), pct_rest(K.all_up), pct(K.bad_up), pct_rest(K.bad_up)),
            format!("一週平均比一直換成前 10 名多 {:.2}%。", K.week_gain * 100.0),
        ]);
    }

    /// 核心 AI 挑的名單：名次、權證、沒有權證的、檢驗的數字；不在名單的說排第幾
    #[test]
    fn ai_lists_say_rank_and_tested_numbers() {
        let mut b = brain();
        let tested = |from: i32, all: f64, top: f64, bottom: f64| {
            json!({"from": from, "to": 2026, "all_up": all, "top_up": top, "bottom_up": bottom, "all_ret": 0.0179, "top_ret": 0.0262, "bottom_ret": 0.0076})
        };
        b.wt["directional"] = json!({"rule": RULE, "light_rule": false, "rank_n": 99, "rank_as_of": "2026-12-03", "base": 0.54,
            "ranks": {"2454": 1, "2330": 41, "2317": 99}, "left_out": {"3661": "上市不到 750 個交易日，或那天沒有成交"},
            "tested": tested(2016, 0.525, 0.591, 0.489), "tested_recent": tested(2021, 0.511, 0.563, 0.485), "each": b.wt["directional"]["each"].clone(),
            "top": [{"stock_id": "2454", "stock_name": "聯發科", "side": "看多", "rank": 1, "chance": 0.57, "feasibility": 0.66,
                     "leg": {"name": "聯發科購01", "code": "070001", "last_day": "2027-03-01", "strike": 1500.0, "ask": 1.2}},
                    {"stock_id": "2317", "stock_name": "鴻海", "side": "看空", "rank": 99, "chance": null, "leg": null,
                     "why": "市場上沒有這檔的認售權證"}]});
        let ask = |q: &str| b.ask(q, &BrainCtx::default());
        let text = |r: &BrainReply| {
            let s = r.sections.iter().flat_map(|s| std::iter::once(s.title.clone()).chain(s.facts.iter().map(|f| format!("{}：{}", f.label, f.value))).chain(s.lines.clone()));
            std::iter::once(r.headline.clone()).chain(s).collect::<Vec<_>>().join("\n")
        };
        let r = ask("今天的做多做空名單");
        let t = text(&r);
        assert_eq!(r.headline, "操作建議的做多、做空名單（核心 AI 挑的，和權證名單相同；2026-12-03 的資料）：看好 1 檔、不看好 1 檔。");
        for want in [
            "第 1 名　2454 聯發科：認購權證 聯發科購01（代號 070001、履約價 1500、到期 2027-03-01、賣價 1.20 元），可行機率 66%；一個月後比現在高的機會 57%",
            "第 99 名　2317 鴻海：沒有符合條件的認售權證（市場上沒有這檔的認售權證）；一個月後比現在低的機會 —",
            "看好的 10 檔一個月後有 59% 上漲、41% 下跌，同一天全部股票是 53%、47%；2021 年以後是 56% 上漲、44% 下跌，全部股票是 51%、49%",
            "不看好的 10 檔一個月後有 49% 上漲、51% 下跌",
            "不是一定會漲：檢驗裡這 10 檔一個月後平均 +2.6%（全部股票平均 +1.8%）",
            "不是一定會跌：檢驗裡這 10 檔一個月後平均 +0.8%（全部股票平均 +1.8%）",
            "1 檔沒有符合條件的認售權證",
            "燈號和旁邊的機會這次照線圖比對（排名沒有接上）",
        ] {
            assert!(t.contains(want), "沒有「{want}」：\n{t}");
        }
        assert!(!t.contains("這次用的是"), "排名就是今天的");
        assert!(!t.contains("續看"), "以前的檔沒有續看的");
        // 名單加緩衝：續看的也列權證和哪一天進名單，寫出今天新進的、離開的
        let mut k = brain();
        k.wt["directional"] = b.wt["directional"].clone();
        k.wt["directional"]["keep"] = json!(20);
        k.wt["directional"]["keep_tested"] = serde_json::to_value(crate::stockrank::live::KEEP_TESTED).unwrap();
        k.wt["directional"]["top"][0]["new"] = json!(true);
        k.wt["directional"]["ranks"]["2330"] = json!(13);
        k.wt["directional"]["kept"] = json!([{"stock_id": "2330", "stock_name": "台積電", "side": "看多", "rank": 13, "chance": 0.58, "feasibility": 0.4, "kept": true,
            "since": "2026-12-01", "leg": {"name": "台積購09", "code": "070009", "last_day": "2027-04-01", "strike": 1600.0, "ask": 0.9}}]);
        k.wt["directional"]["gone"] = json!([{"stock_id": "3661", "stock_name": "世芯-KY", "side": "看空", "since": "2026-12-02", "rank": 70}]);
        let r = k.ask("今天的做多做空名單", &BrainCtx::default());
        let t = text(&r);
        assert_eq!(r.headline, "操作建議的做多、做空名單（核心 AI 挑的，和權證名單相同；2026-12-03 的資料）：看好 1 檔，另外續看 1 檔；不看好 1 檔。");
        for want in [
            "第 1 名　2454 聯發科（今天新進）：認購權證 聯發科購01",
            "第 13 名　2330 台積電（續看，12/1 進名單）：認購權證 台積購09",
            "續看的 1 檔：進過名單，今天不在前 10 名，但還在前 20 名，所以先不用換；掉出去才離開名單。",
            "今天離開名單的：3661 世芯-KY（第 70 名）。",
            "看好的續看一個月後 61% 上漲、39% 下跌，不看好的續看 45% 上漲、55% 下跌，同一天全部股票是 52% 上漲、48% 下跌",
        ] {
            assert!(t.contains(want), "沒有「{want}」：\n{t}");
        }
        let one = text(&k.ask("2330 在名單嗎", &BrainCtx::default()));
        assert!(one.contains("在看好（買認購）名單的「續看」裡（核心 AI 排第 13 名，共 99 檔，第 1 名最看好）；權證 台積購09") && one.contains("續看：12/1 進名單，今天不在前 10 名"), "{one}");
        let one = text(&k.ask("3661 在名單嗎", &BrainCtx::default()));
        assert!(one.contains("今天離開不看好名單：12/2 進名單，今天第 70 名，掉出最後 20 名。"), "{one}");
        assert_eq!(k.ask("續看是什麼", &BrainCtx::default()).kind, "glossary");
        // 不看好名單旁邊的參考：問不看好那一邊時列出來；兩邊一起問只說有幾檔；名單的檔數不變
        k.wt["directional"]["reference"] = json!({"看空": [{"stock_id": "2330", "stock_name": "台積電", "side": "看空", "rank": 88, "chance": 0.52, "feasibility": 0.03,
            "reference": true, "leg": {"name": "台積電售01", "code": "07001P", "last_day": "2027-02-01", "strike": 2200.0, "ask": 1.5}}]});
        for q in ["不看好的認售權證", "做空名單"] {
            let r = k.ask(q, &BrainCtx::default());
            let t = text(&r);
            assert!(r.headline.starts_with("不看好（買認售權證）名單：今天 1 檔（核心 AI 挑的"), "{}", r.headline);
            for want in [
                "參考：名次也在後面、買得到認售權證的 1 檔（不在不看好名單上）",
                "第 88 名　2330 台積電：認售權證 台積電售01（代號 07001P、履約價 2200、到期 2027-02-01、賣價 1.50 元），可行機率 3%；一個月後比現在低的機會 52%；燈號 ",
                "「只挑買得到認售權證的」沒有另外驗證過，所以只當參考。",
            ] {
                assert!(t.contains(want), "{q} 沒有「{want}」：\n{t}");
            }
        }
        let t = text(&k.ask("今天的做多做空名單", &BrainCtx::default()));
        assert!(t.contains("另外有 1 檔名次也在後面、買得到認售權證的（不在名單上），問「不看好的認售權證」會列出來當參考。") && !t.contains("第 88 名"), "{t}");
        assert!(!text(&k.ask("看好的認購權證", &BrainCtx::default())).contains("買得到認售權證"));
        k.wt["directional"]["kept"] = json!([]);
        k.wt["directional"]["ranks"]["2330"] = json!(88);
        let one = text(&k.ask("2330 在名單嗎", &BrainCtx::default()));
        assert!(one.contains("這檔第 88 名") && one.contains("它列在不看好名單旁邊的參考裡：燈號是綠色系，又買得到認售權證。"), "{one}");
        k.wt["directional"]["reference"] = json!({});
        assert!(ask("做空名單").headline.starts_with("不看好（買認售權證）名單：今天 1 檔（核心 AI 挑的"));
        assert_eq!(ask("做空名單").sections.iter().filter(|s| s.title.starts_with("看好")).count(), 0);
        assert!(text(&ask("紅燈的做多名單")).contains("名單照核心 AI 的名次挑；這 1 檔裡"));
        assert_eq!(ask("不看好的認售權證").kind, "list");
        // 個股：在名單上（有權證、沒有權證）、排在中間、沒有排
        let list = |id: &str| text(&ask(&format!("{id} 在名單嗎")));
        assert!(list("2454").contains("在看好（買認購）名單（核心 AI 排第 1 名，共 99 檔，第 1 名最看好）；權證 聯發科購01，可行機率 66%"), "{}", list("2454"));
        assert!(list("2330").contains("核心 AI 把選股範圍的 99 檔由最看好排到最不看好，這檔第 41 名"), "{}", list("2330"));
        // 名單範圍放大以後（2026-12-23 起）
        k.wt["directional"]["range"] = json!(300);
        k.wt["directional"]["range_from"] = json!("2026-12-23");
        k.wt["directional"]["ranks"]["2330"] = json!(41);
        k.wt["directional"]["kept"] = json!([]);
        let t = text(&k.ask("今天的做多做空名單", &BrainCtx::default())) + &text(&k.ask("2330 在名單嗎", &BrainCtx::default()));
        for want in ["把成交金額前 300 名裡的 99 檔互相比", "12/23 起從成交金額前 300 名裡挑（你決定的），以前從約 100 檔裡挑。", "核心 AI 把成交金額前 300 名裡的 99 檔由最看好排到最不看好，這檔第 41 名"] {
            assert!(t.contains(want), "沒有「{want}」：\n{t}");
        }
        assert!(list("3661").contains("這檔上市不到 750 個交易日，或那天沒有成交，核心 AI 沒有排"), "{}", list("3661"));
        // 排行：說清楚是另一種排法
        assert!(text(&ask("15 天下跌前 10 名")).contains("「做空名單」是另一種排法：核心 AI 和同一天其他股票比"));
        assert_eq!(ask("核心 AI 的名單是什麼意思").kind, "glossary");
        assert!(text(&ask("核心 AI 的名單是什麼意思")).contains("由最看好排到最不看好"));
        assert_eq!((ask("核心 AI 看好哪幾檔").kind.as_str(), ask("核心 AI 的名單").kind.as_str(), ask("AI 核心").kind.as_str()), ("list", "list", "library"));
        // 股市預測自己再進化：問的是那一邊的才回那一邊
        for q in ["股市預測怎麼自己進化", "核心 AI 自己寫的公式是什麼", "選股的核心 AI 進化到第幾代"] {
            let r = ask(q);
            assert!(r.kind == "think" && r.headline.contains("還沒開始"), "{q}：{} {}", r.kind, r.headline);
        }
        assert_eq!(ask("核心 AI 進化到幾代").kind, "library");
        // 用的是前一天的排名時要說
        b.wt["directional"]["rank_as_of"] = json!("2026-12-02");
        assert!(text(&b.ask("做多名單", &BrainCtx::default())).contains("這次用的是 2026-12-02 的排名（今天的沒有算出來）"));
    }

    /// 燈號照核心 AI 的排名（2026-12-22 起，使用者問「為什麼不看好不是綠燈」「華星光為什麼是不看好」）：
    /// 名單、機會、燈號說同一件事，每一檔寫出加分、扣分的線索
    #[test]
    fn ranked_lights_agree_with_the_lists_and_say_why() {
        let mut b = brain();
        let stock = |id: &str, name: &str, light: &str, up: f64, rank: u64, why: Value| {
            json!({"stock_id": id, "name": name, "light": light, "light_base": 0.525, "state": 1, "rank_why": why,
                   "prob": {"up": up, "up_label": VERIFIED, "up_by": airank::BY, "up_rank": rank, "up_n": 99}})
        };
        b.st["light_rule"] = json!(airank::LIGHT_RULE);
        b.st["stocks"] = json!([
            stock("2454", "聯發科", "淺紅", 0.5956, 1, json!({"up": ["月營收的年增率比 90% 的股票高"], "down": ["融資用掉的額度比 80% 的股票高"]})),
            stock("3661", "世芯-KY", "淺綠", 0.4756, 99, json!({"up": [], "down": ["最近一個月的漲幅比 95% 的股票高", "殖利率比 88% 的股票低"]})),
            stock("2330", "台積電", "灰", 0.518, 41, json!({"up": [], "down": []}))
        ]);
        b.cc = json!({});
        b.wt["directional"] = json!({"rule": RULE, "rank_n": 99, "rank_as_of": "2026-12-03", "base": 0.525, "ranks": {"2454": 1, "2330": 41, "3661": 99},
            "each": {}, "tested": {}, "tested_recent": {},
            "top": [{"stock_id": "2454", "stock_name": "聯發科", "side": "看多", "rank": 1, "chance": 0.5956, "leg": null},
                    {"stock_id": "3661", "stock_name": "世芯-KY", "side": "看空", "rank": 99, "chance": 0.5244, "leg": null}]});
        let text = |q: &str| {
            let r = b.ask(q, &BrainCtx::default());
            let s = r.sections.iter().flat_map(|s| std::iter::once(s.title.clone()).chain(s.facts.iter().map(|f| format!("{}：{}", f.label, f.value))).chain(s.lines.clone()));
            std::iter::once(r.headline.clone()).chain(s).collect::<Vec<_>>().join("\n")
        };
        let lists = text("今天的做多做空名單");
        for want in [
            "一個月後比現在高的機會 60%；燈號 淺紅；加分：月營收的年增率比 90% 的股票高",
            "一個月後比現在低的機會 52%；燈號 淺綠；扣分：最近一個月的漲幅比 95% 的股票高、殖利率比 88% 的股票低",
            "看好的是紅色系、不看好的是綠色系",
        ] {
            assert!(lists.contains(want), "沒有「{want}」：\n{lists}");
        }
        assert!(!lists.contains("不看燈號") && !lists.contains("可能不同"), "{lists}");
        let one = text("3661 怎麼樣");
        assert!(one.contains("比現在高的機會 48%、比現在低 52%（平常 53%、47%）") && one.contains("燈號淺綠"), "{one}");
        assert!(one.contains("這檔排第 99 名（共 99 檔，第 1 名最看好）；上漲、下跌的機會和燈號都照這個名次換算。"), "{one}");
        assert!(one.contains("扣分：最近一個月的漲幅比 95% 的股票高、殖利率比 88% 的股票低。"), "{one}");
        assert!(light_why(&b.st["stocks"][1]).contains("綠色系是比其他股票弱，不是一定會跌"));
        let down = text("下跌機會最高的股票");
        assert!(down.contains("機會照核心 AI 的名次換算") && down.contains("「做空名單」就是同一個排名的最後 10 名"), "{down}");
        assert!(text("綠燈是什麼意思").contains("綠"));
    }

    #[test]
    fn empty_short_side_lists_gray_reference_puts() {
        let mut b = brain();
        b.wt["directional"]["top"] = json!([]);
        b.wt["directional"]["base"] = json!(0.54);
        b.wt["directional"]["reference"] = json!({"看空": [
            {"stock_id": "2317", "stock_name": "鴻海", "side": "看空", "chance": 0.485, "feasibility": 0.04,
             "leg": {"code": "04864T", "name": "鴻海台新64售06", "strike": 200.0, "last_day": "2027-04-20", "ask": 2.84}}]});
        let r = b.ask("不看好的認售權證", &BrainCtx::default());
        let lines: Vec<&String> = r.sections.iter().flat_map(|s| &s.lines).collect();
        assert!(lines.iter().any(|l| l.contains("下面另外列灰燈的股票裡，一個月後比現在低的機會最高的 1 檔和它們的認售權證，只供參考。")), "{lines:?}");
        let f = r.sections.iter().flat_map(|s| &s.facts).find(|f| f.label == "參考 2317 鴻海").expect("參考的那一檔");
        assert!(f.value.starts_with("一個月後比現在低的機會 49%") && f.value.contains("認售權證 鴻海台新64售06（代號 04864T、履約價 200、到期 2027-04-20、賣價 2.84 元），可行機率 4%"), "{}", f.value);
        assert!(lines.iter().any(|l| l.starts_with("參考的這幾檔是灰燈：一個月後比現在低的機會 49%，平常約 46%，和平常差不多")), "{lines:?}");
    }

    #[test]
    fn routes_other_questions() {
        assert_eq!(ask("").kind, "help");
        assert_eq!(ask("你會回答什麼").kind, "help");
        let m = ask("大盤現在怎樣");
        assert_eq!(m.kind, "market");
        assert!(m.headline.starts_with("大盤方向機率"), "{}", m.headline);
        let lines: Vec<&String> = m.sections.iter().flat_map(|s| &s.lines).collect();
        assert!(lines.iter().any(|l| l.contains("只比丟銅板好一點")));
        assert!(m.sections.iter().flat_map(|s| &s.facts).any(|f| f.value.contains("比驗證過的都高")));
        let l = ask("今天的做多做空名單");
        assert_eq!(l.kind, "list");
        assert!(l.note.is_some());
        assert!(l.sections.iter().flat_map(|s| &s.lines).any(|x| x == "今天沒有：綠色系燈號（下跌的機會比平常高）的股票都沒有符合條件的認售權證。"));
        assert_eq!(ask("一週內可能轉向的股票").kind, "turn");
        assert_eq!(ask("黃燈是什麼意思").kind, "glossary");
        assert!(ask("藍燈是什麼意思").headline.starts_with("以前的燈號（已經不用了）："));
        // 「深綠燈」不能被當成「綠燈」
        assert!(ask("深綠燈是什麼意思").headline.starts_with("深綠：下跌的機會比平常高很多"), "{}", ask("深綠燈是什麼意思").headline);
        assert!(ask("淺紅燈是什麼意思").headline.starts_with("淺紅：上漲的機會比平常高一些"));
        assert!(ask("浅绿是什么意思").headline.starts_with("淺綠："));
        assert!(ask("紅燈是什麼意思").headline.starts_with("紅：上漲的機會比平常高不少"));
        assert!(ask("灰是什麼意思").headline.starts_with("灰："));
        assert!(ask("灰色範圍是什麼意思").headline.starts_with("灰色範圍："));
        assert!(ask("灰色範圍是什麼意思").headline.contains("AI 核心"), "灰色範圍 2026-12-15 起用 AI 核心");
        assert!(ask("燈號是什麼意思").headline.contains("不說過去的走勢"));
        assert!(ask("轉折燈是什麼意思").headline.starts_with("轉折燈（半紅半綠加箭頭）："));
        assert!(ask("由下轉上是什麼意思").headline.starts_with("轉折燈"));
        assert_eq!(ask("可行機率").kind, "glossary");
        assert_eq!(ask("系統準不準").kind, "accuracy");
        assert_eq!(ask("系統健康嗎").kind, "health");
        assert_eq!(ask("你學了什麼").kind, "learned");
        assert_eq!(ask("今天天氣好嗎").kind, "unknown");
    }

    #[test]
    fn searches_experiments() {
        let r = ask("RSI 有用嗎");
        assert_eq!(r.kind, "experiments");
        assert!(r.headline.contains("技術指標") && r.headline.contains("沒通過"), "{}", r.headline);
        assert!(r.sections[0].facts[0].value.contains("|t| > 2"));
        assert_eq!(ask("技術分析可以預測嗎").kind, "experiments");
        assert_eq!(ask("乖離率").kind, "experiments");
    }

    #[test]
    fn warrant_questions() {
        let titles = |r: &BrainReply| r.sections.iter().map(|s| s.title.clone()).collect::<Vec<_>>();
        // 使用者問過、原本回答不了的問題
        let r = ask("最佳賣權top 10");
        assert_eq!(r.kind, "list");
        assert!(r.headline.starts_with("不看好（買認售權證）名單：今天 0 檔"), "{}", r.headline);
        assert!(!titles(&r).iter().any(|t| t.starts_with("看好")), "{:?}", titles(&r));
        assert!(r.sections[0].lines[0].contains("賣權"));
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l == "今天沒有：綠色系燈號（下跌的機會比平常高）的股票都沒有符合條件的認售權證。"));
        assert!(r.note.is_some());
        let r = ask("看好的認購權證前 1 名");
        assert!(r.headline.starts_with("看好（買認購權證）名單：今天 1 檔"), "{}", r.headline);
        let f: Vec<&Fact> = r.sections.iter().flat_map(|s| &s.facts).collect();
        assert_eq!(f.len(), 1);
        assert!(f[0].value.starts_with("一個月後比現在高的機會 57%（有歷史驗證）；燈號 "), "{}", f[0].value);
        assert!(f[0].value.ends_with("；權證 聯發科購01（代號 070001、到期 2027-03-01），可行機率 66%"), "{}", f[0].value);
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("今天只有 1 檔：紅色系燈號（上漲的機會比平常高）的股票裡，有符合條件認購權證的只有這幾檔")));
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l == "方向機率（有歷史驗證）：這幾檔一個月後比現在高的機會 57%，都超過一半。"));
        assert_eq!(ask("做空名單").sections.iter().filter(|s| s.title.starts_with("看好")).count(), 0);
        assert_eq!(ask("不看好的股票").headline.chars().take(3).collect::<String>(), "不看好");
        assert!(ask("PUT").headline.starts_with("不看好"));
        let r = ask("權證組合 top 1");
        assert!(r.headline.starts_with("權證組合"), "{}", r.headline);
        let f: Vec<&Fact> = r.sections.iter().flat_map(|s| &s.facts).collect();
        assert_eq!(f.len(), 1);
        assert!(f[0].value.starts_with("認購 ") && f[0].value.contains("鴻海購01 11 張＋認售 ") && f[0].value.contains("鴻海售05 8 張"), "{}", f[0].value);
        assert!(ask("權證組合").sections.iter().flat_map(|s| &s.facts).any(|f| f.value.ends_with("，不建議")));
        let r = brain().ask("它的權證", &BrainCtx { stock: Some("2454".into()) });
        assert!(r.sections.iter().flat_map(|s| &s.facts).any(|f| f.value.starts_with("2 檔裡第 2 名")));
        assert_eq!(ask("賣權是什麼意思").kind, "glossary");
        assert!(ask("權證組合是什麼").headline.starts_with("權證組合：同一檔股票的認購和認售一起買"));
        assert_eq!((top_n("前十大"), top_n("TOP 3"), top_n("前 5 名")), (Some(10), Some(3), Some(5)));
        assert_eq!((top_n("目前一週內"), top_n("前一天"), top_n("STOP 5")), (None, None, None));
    }

    #[test]
    fn warrants_of_stocks_outside_the_universe_come_from_the_full_list() {
        let dir = std::env::temp_dir().join(format!("fincial_brain_wlist_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join(WARRANT_LIST_FILE),
            r#"{"as_of": "2026-12-14", "names": {"2002": "中鋼"}, "stocks": {"2002": [
                ["070101", "中鋼凱基63購01", 1, 30.0, "2027-03-10", -0.05, 0.5, 0.51, 12, "other", 0.5, 1],
                ["070102", "中鋼元大64購02", 1, 28.0, "2027-04-10", 0.02, 0.8, 0.82, 40, "other", 0.81, 0],
                ["070103", "中鋼中信6C購01", 1, 32.0, "2027-12-10", null, null, null, null, "listing", null, 0],
                ["070104", "中鋼凱基63購09", 1, 60.0, "2027-03-10", -0.5, 0.01, 0.01, 900, "money", 0.01]]}}"#,
        )
        .unwrap();
        let mut b = brain();
        b.dir = Some(dir.clone());
        let r = b.ask("中鋼的認購權證", &BrainCtx::default());
        assert!(r.headline.contains("不在系統每天看的股票") && r.headline.contains("還在交易的認購權證 4 檔"), "{}", r.headline);
        let sec = r.sections.iter().find(|s| s.title.starts_with("認購權證：還在交易的 4 檔裡，成交最多的 3 檔（價內外 25% 以內")).expect("認購的段落");
        // 價內外 25% 以內、離到期 40 天以上的先列，再照成交：成交 900 張的價外 50% 排最後；還沒開始交易的不列，另外說
        let order: Vec<&str> = sec.facts.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(order, ["中鋼元大64購02", "中鋼凱基63購01", "中鋼凱基63購09"]);
        assert!(sec.facts[0].value.starts_with("代號 070102、履約價 28.00、到期 2027-04-10、賣價 0.82 元、成交價 0.81 元、成交 40 張"), "{}", sec.facts[0].value);
        assert!(sec.facts[1].value.contains("賣價約 0.51 元（估計的）、成交價 0.50 元"), "{}", sec.facts[1].value);
        assert!(sec.lines.iter().any(|l| l == "另外 1 檔剛發行、資料那天還沒開始交易。"));
        assert!(sec.lines.iter().any(|l| l.contains("「查權證」")));
        // 沒問權證時照舊只說不在每天看的股票裡
        assert_eq!(b.ask("中鋼", &BrainCtx::default()).sections.len(), 1);
        // 用代號問也一樣
        assert!(b.ask("2002 認購權證", &BrainCtx::default()).headline.contains("還在交易的認購權證 4 檔"));
        // 兩個字的名稱後面接的不是權證的字：照舊不當成股票
        assert!(!only_warrant_words("名單") && !only_warrant_words("") && only_warrant_words("認售權證有哪些"));
        // 清單裡沒有的股票：說沒有
        let r = b.ask("大同的權證", &BrainCtx::default());
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.starts_with("目前沒有以這檔為標的、還在交易的權證")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn short_list_is_empty_when_no_stock_is_green() {
        let mut b = brain();
        for x in b.st["stocks"].as_array_mut().unwrap() {
            x["light"] = json!("紅");
        }
        b.st["watch"][0]["light"] = json!("灰");
        let lines = |b: &Brain| -> Vec<String> { b.ask("做空名單", &BrainCtx::default()).sections.iter().flat_map(|s| s.lines.clone()).collect() };
        assert!(lines(&b).iter().any(|l| l == "今天沒有：沒有一檔股票是綠色系燈號（一個月後比現在低的機會都沒有比平常高）。"), "{:?}", lines(&b));
        // 綠色系只有跟著大盤反過來的 ETF（2026-12-08 的情形）：另外說
        b.st["watch"][0]["light"] = json!("深綠");
        assert!(
            lines(&b).iter().any(|l| l
                == "今天沒有：個股沒有一檔是綠色系燈號（一個月後比現在低的機會都沒有比平常高）；綠色系燈號只有自選清單的 00632R 元大台灣50反1（跟著大盤燈號），沒有符合條件的認售權證。"),
            "{:?}",
            lines(&b)
        );
        // 灰的不在名單：說兩邊都不挑
        assert!(b.why_not_listed("3661", "灰").contains("做多、做空都不挑"));
    }

    #[test]
    fn market_range_comes_from_the_risk_model() {
        // 2026-12-09 起「正常的漲跌幅度」用風險模型（有歷史驗證），不照最近三個月算；沒有模型的資料就不說
        assert!(!ask("大盤現在怎樣").sections.iter().any(|s| s.title.contains("正常的漲跌幅度")));
        let mut b = brain();
        b.k.market_vol = Some(MarketVol { date: "2026-12-03".into(), pred_vol: 0.2, ..Default::default() });
        let r = b.ask("大盤現在怎樣", &BrainCtx::default());
        let sec = r.sections.iter().find(|s| s.title == "接下來一個月正常的漲跌幅度").expect("正常的漲跌幅度");
        // 0.2 × √(20/252) ≈ 5.6%；38,886 點 × 5.63% ≈ 2,191 點
        assert_eq!((sec.facts[0].value.as_str(), sec.facts[0].check.as_str()), ("6%（約 2,191 點）", VERIFIED));
        assert!(!sec.lines.iter().any(|l| l.contains("過去有多常對")));
        // 有「過去有多常對」時照寫（和頁面同一句）
        let seen = crate::marketvol::Seen { from: 2019, days: 1918, inside: 0.544, above: 0.313, below: 0.143 }.text();
        b.k.market_vol = Some(MarketVol { date: "2026-12-03".into(), pred_vol: 0.2, seen: Some(seen), ..Default::default() });
        let r = b.ask("大盤現在怎樣", &BrainCtx::default());
        let sec = r.sections.iter().find(|s| s.title == "接下來一個月正常的漲跌幅度").expect("正常的漲跌幅度");
        assert!(sec.lines.iter().any(|l| l.contains("落在範圍裡 55%、漲超過範圍 31%、跌超過範圍 14%")), "{:?}", sec.lines);
        // 選擇權的價格：大盤、選擇權的問題都寫同一句，兩邊的比例加起來 100%
        assert!(!sec.lines.iter().any(|l| l.contains("選擇權的價格認為")));
        let options = crate::marketvol::Premium { from: 2010, days: 4001, smaller: 0.716 }.text(0.43, 0.39);
        b.k.market_vol = Some(MarketVol { date: "2026-12-03".into(), pred_vol: 0.39, options: Some(options), ..Default::default() });
        for q in ["大盤現在怎樣", "選擇權現在貴不貴"] {
            let said: Vec<String> = b.ask(q, &BrainCtx::default()).sections.into_iter().flat_map(|s| s.lines).collect();
            let line = said.iter().find(|l| l.contains("選擇權的價格認為")).unwrap_or_else(|| panic!("{q}：{said:?}"));
            assert!(line.contains("上下約 12%（系統說 11%）") && line.contains("比價格小的 72%") && line.contains("比價格大的 28%"), "{line}");
        }
    }

    #[test]
    fn ranking_questions() {
        // 使用者問過的：「15 天內下跌」以前照下跌虛線（過去的例子）排；2026-12-09 起照接下來的機會排，說清楚用的是一個月的
        let r = ask("15天內下跌top 10個股");
        assert_eq!(r.kind, "rank");
        assert!(r.missed.is_empty(), "{:?}", r.missed);
        assert!(r.headline.starts_with("一個月後下跌機會最高的 4 檔（2026-12-03 的資料）：第一名 00632R 元大台灣50反1 69%（僅供參考）"), "{}", r.headline);
        let f: Vec<&Fact> = r.sections.iter().flat_map(|s| &s.facts).collect();
        assert_eq!(f.iter().map(|x| x.label.as_str()).collect::<Vec<_>>(), vec!["00632R 元大台灣50反1", "2330 台積電", "3661 世芯-KY", "2454 聯發科"]);
        assert!(f[1].value.starts_with("64%；燈號 深綠") && f[1].check == VERIFIED, "{}", f[1].value);
        let lines: Vec<&String> = r.sections.iter().flat_map(|s| &s.lines).collect();
        assert!(lines.iter().any(|l| l.starts_with("你問的是 15 天；系統只有一個月（20 個交易日）和 30 個交易日後的機會有歷史驗證")), "{lines:?}");
        assert!(lines.iter().any(|l| l.contains("2026-12-09 起不用")), "{lines:?}");
        assert!(!r.sections.iter().flat_map(|s| &s.facts).any(|f| f.value.contains('+') || f.value.contains('−')), "不放虛線的漲跌幅");
        // 30 天：照 30 個交易日後的機會（測試資料只有 2330 有）
        let r = ask("30 天上漲前 2 名");
        assert_eq!(r.sections[0].facts.len(), 1);
        assert!(r.sections[0].facts[0].value.starts_with("60%"), "{}", r.sections[0].facts[0].value);
        assert!(r.headline.starts_with("30 個交易日後上漲機會最高的 1 檔"), "{}", r.headline);
        // 反向 ETF 排第一但只是僅供參考：標題另外說有歷史驗證的最高值
        let r = ask("下跌機會最高的股票");
        assert!(r.headline.contains("第一名 00632R 元大台灣50反1 69%（僅供參考）；有歷史驗證的最高 64%。"), "{}", r.headline);
        assert_eq!((r.sections[0].facts[1].label.as_str(), r.sections[0].facts[1].check.as_str()), ("2330 台積電", VERIFIED));
        assert!(ask("上漲機會最高的前 2 檔").headline.contains("：最高 57%。"));
        assert_eq!(ask("哪些股票會跌").kind, "rank");
        assert_eq!(ask("做空名單").kind, "list");
        assert_eq!(ask("大盤會跌嗎").kind, "market");
        assert_eq!(ask("一週內可能轉向的股票").kind, "turn");
        // 名單說明怎麼挑：照方向機率
        assert!(ask("做多名單").sections.iter().flat_map(|s| &s.lines).any(|l| l.starts_with("照方向機率挑（2026-12-09 起，你要求的）")));
        // 用顏色問虛線也聽得懂：說是哪一條，再照接下來的機會排（2026-12-14 起虛線的粗細就是機會）
        let r = ask("綠色虛線第15天前10名");
        assert_eq!(r.kind, "rank");
        assert!(r.headline.starts_with("一個月後下跌機會最高的 4 檔"), "{}", r.headline);
        assert_eq!(r.sections[0].lines[0], "「綠色虛線」就是「下跌虛線」。");
        assert_eq!(r.sections[1].lines[0], DASH_NOW);
        let r = ask("上漲虛線第 30 天前 2 名");
        assert_eq!(r.sections.iter().map(|s| s.facts.len()).sum::<usize>(), 1);
        assert_eq!(dash_words("红色的虚线和綠虛線").0, "红色的虚线和下跌虛線");
        assert_eq!(dash_words(&normalize("红色的虚线")).0, "上漲虛線");
        let g = ask("紅色虛線是什麼意思");
        assert_eq!(g.kind, "glossary");
        assert!(g.headline.contains("2026-12-15 起"), "{}", g.headline);
        // 個股的回答：虛線畫到哪裡（照最像的 200 張之後的走勢，第 30 天；位置只當參考；沒有虛線的資料就不說）
        let mut b = brain();
        let q = |a: f64| json!(vec![a; 31]);
        b.cc["stocks"]["2330"]["dash"] = json!({"q25": q(92.0), "q75": q(107.0)});
        b.cc["stocks"]["2330"]["band"] = json!({"q25": q(95.0), "q75": q(105.0)});
        b.cc["stocks"]["2330"]["band_source"] = json!("風險模型");
        let r = b.ask("2330", &BrainCtx::default());
        let facts: Vec<&Fact> = r.sections.iter().flat_map(|s| &s.facts).collect();
        let up = facts.iter().find(|f| f.label == "上漲虛線：30 個交易日後到").expect("上漲虛線");
        assert_eq!((up.value.as_str(), up.check.as_str()), ("107（+7.0%）", REFERENCE));
        let down = facts.iter().find(|f| f.label == "下跌虛線：30 個交易日後到").expect("下跌虛線");
        assert_eq!(down.value, "92.00（-8.0%）");
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("48.8%")), "要說位置只當參考");
        assert!(!ask("2330").sections.iter().flat_map(|s| &s.facts).any(|f| f.label.contains("虛線")), "沒有虛線的資料就不說");
    }

    #[test]
    fn normalizes_simplified_and_variant_characters() {
        assert_eq!(normalize("15天内下跌top 10个股 又是红灯对应的权証"), "15天內下跌TOP 10個股 又是紅燈對應的權證");
        assert_eq!(VARIANT_FROM.chars().count(), VARIANT_TO.chars().count());
        // 關鍵字、例句、名詞本身不會被換掉
        let focus = STOCK_FOCUS.concat();
        let lists: [&[&str]; 20] = [
            PRONOUNS, HELP_WORDS, LEARN_WORDS, HEALTH_WORDS, ACCURACY_WORDS, MEANING_WORDS, EXPERIMENT_WORDS, LIST_WORDS, TURN_WORDS, WARRANT_WORDS,
            PAIR_WORDS, PUT_WORDS, CALL_WORDS, EXAMPLES, MARKET_WORDS, ADVICE_WORDS, STOP_TERMS, LIGHTS, &focus, BOOK_WORDS,
        ];
        for w in lists.into_iter().flatten().chain(GLOSSARY.iter().flat_map(|g| g.0.iter())) {
            assert!(!w.chars().any(|c| VARIANTS.contains_key(&c)), "{w}");
        }
    }

    const BOOKS_MD: &str = "# 讀書筆記：書裡的方法在台股有沒有用（2026-12-04）\n\n使用者要求讀三個資料夾。\n\n**一句話**\n\
        - 有名的方法大多不賺（見「書的規則檢驗」）。\n- 幫助在「怎麼做」：\n  - 用波動決定部位；\n  - 不去猜短期大盤。\n\n\
        ## 怎麼讀的\n\n- 三個資料夾共 166 個檔案，和投資有關的約 30 本。\n  其他和預測股價無關。\n- 讀到哪裡：\n  - 重點章節。\n\n\
        ## 每本書的重點和這個系統的狀況\n\n### 選股\n\n**《聪明的投资者》（Graham）**\n- 重點：7 條。\n- 結果：\n  - ❌ 扣成本後都不賺。\n  - ❌ 每年 −4.45%（今天的檢驗，見下面）。\n\n\
        **《学会估值》（Damodaran）**\n- 重點：故事加數字。\n- 結果：不適用，不檢驗。\n\n\
        ### 其他\n\n- 小說。\n\n## 今天的檢驗\n\n- 結果：不算。\n";

    #[test]
    fn parses_the_book_notes() {
        let b = parse_books(BOOKS_MD);
        assert_eq!(b.date.as_deref(), Some("2026-12-04"));
        assert_eq!(b.summary, vec!["有名的方法大多不賺。", "幫助在「怎麼做」：用波動決定部位；不去猜短期大盤。"]);
        assert_eq!(b.scope, "三個資料夾共 166 個檔案，和投資有關的約 30 本。其他和預測股價無關。");
        assert_eq!(b.items.len(), 2);
        assert_eq!(b.items[0].title, "《聪明的投资者》（Graham）");
        assert_eq!(b.items[0].results, vec!["❌ 扣成本後都不賺。", "❌ 每年 −4.45%。"]);
        assert_eq!(b.items[1].results, vec!["不適用，不檢驗。"]);
    }

    #[test]
    fn book_questions_answer_from_the_notes() {
        let mut b = brain();
        let none = b.ask("你有讀到理財書嗎?", &BrainCtx::default());
        assert_eq!(none.kind, "books");
        // 先講數字（docs/preregistration/reading_loop.md 第 6 節）：開發時讀的、書庫裡系統自己讀的
        assert!(none.headline.contains("書庫裡還沒有書"), "{}", none.headline);
        assert!(none.sections.iter().flat_map(|s| s.lines.iter()).any(|l| l.contains("找不到")), "{:?}", none.sections);
        b.k.books = parse_books(BOOKS_MD);
        for q in ["你有讀到理財書嗎?", "你读过哪些书", "你讀了什麼書", "有讀 pdf 嗎", "你會讀書嗎"] {
            let r = b.ask(q, &BrainCtx::default());
            assert_eq!(r.kind, "books", "{q}");
            assert!(r.headline.starts_with("開發時讀過和投資有關的約 30 本（讀書筆記）；書庫裡還沒有書"), "{}", r.headline);
        }
        let r = b.ask("你讀過哪些書", &BrainCtx::default());
        let lines: Vec<String> = r.sections.iter().flat_map(|s| s.lines.clone()).collect();
        assert!(lines.contains(&"《聪明的投资者》（Graham）：❌ 扣成本後都不賺；❌ 每年 −4.45%。".to_string()), "{lines:?}");
        assert!(lines.contains(&"《学会估值》（Damodaran）：不適用，不檢驗。".to_string()), "{lines:?}");
        assert!(lines.iter().any(|l| l.starts_with("開發時（2026-12-04）讀書的是幫忙寫程式的 Claude")), "{lines:?}");
        assert_eq!(dev_book_count("三個資料夾共 166 個檔案，和投資有關的約 30 本。"), Some(30));
        assert_eq!(dev_book_count("約 3 成"), None);
        // 沒有「書」字的照舊
        assert_eq!(b.ask("你學了什麼", &BrainCtx::default()).kind, "learned");
        assert_eq!(b.ask("Graham 有用嗎", &BrainCtx::default()).kind, ask("Graham 有用嗎").kind);
    }

    #[test]
    fn compound_questions() {
        let facts = |r: &BrainReply| r.sections.iter().flat_map(|s| s.facts.clone()).collect::<Vec<_>>();
        let lines = |r: &BrainReply| r.sections.iter().flat_map(|s| s.lines.clone()).collect::<Vec<_>>();
        // 使用者問過的問題：「権証」是異體字；燈號、權證要和排行一起用（2026-12-09 起照接下來的機會排，不照虛線）
        let r = ask("15天內下跌top 10個股 又是深綠對應的権証?");
        assert_eq!(r.kind, "rank");
        assert!(r.missed.is_empty(), "{:?}", r.missed);
        assert!(r.headline.starts_with("深綠的股票有 2 檔；一個月後下跌機會最高的 2 檔"), "{}", r.headline);
        let f = facts(&r);
        assert_eq!(
            f.iter().map(|x| x.label.as_str()).collect::<Vec<_>>(),
            vec!["00632R 元大台灣50反1", "2330 台積電", "00632R 元大台灣50反1", "2330 台積電"]
        );
        assert_eq!(f[1].value, "64%；燈號 深綠");
        assert!(f[2].value.ends_with("沒有符合條件的認售權證"), "{}", f[2].value);
        assert_eq!(f[3].value, "台積電售01（代號 07001P、到期 2027-02-01），可行機率 12%");
        let l = lines(&r);
        assert!(l.iter().any(|x| x == "照做空名單的規則（綠色系燈號、有符合條件的權證、一個月的方向機率排前 10），今天沒有股票。"), "{l:?}");
        assert!(l.iter().any(|x| x.starts_with("「沒有符合條件的權證」")));
        assert!(!l.iter().any(|x| x.contains("以前的燈號")), "{l:?}");
        assert!(r.note.is_some());
        // 簡體字也一樣
        assert_eq!(ask("15天内下跌前10名 深绿 权证").headline, r.headline);
        // 用以前的燈號問的：第一段先說一聲；「紅燈」當成現在的「紅」
        let r = ask("15天內下跌top 10個股 又是紅燈對應的権証?");
        assert!(r.sections[0].lines[0].starts_with("「紅燈」現在指「紅」：2026-12-08 起燈號只說接下來的機會"), "{}", r.sections[0].lines[0]);
        assert!(r.headline.starts_with("今天沒有紅的股票"), "{}", r.headline);
        // 下跌機會排行加燈號、附權證：權證另一段、標僅供參考
        let r = ask("深綠裡下跌機會最高的股票和權證");
        assert!(r.headline.starts_with("深綠的股票有 2 檔；一個月後下跌機會最高的 2 檔"), "{}", r.headline);
        let w = r.sections.iter().find(|s| s.title.starts_with("對應的認售權證")).expect("權證那一段");
        assert_eq!((w.facts[1].label.as_str(), w.facts[1].check.as_str()), ("2330 台積電", REFERENCE));
        // 「深綠的股票有哪些」：那幾種燈的股票照下跌機會排；整個色系寫「綠色系」
        for q in ["深綠的股票有哪些", "深綠燈的股票有哪些"] {
            let n = ask(q);
            assert_eq!(n.kind, "rank", "{q}");
            assert!(n.headline.starts_with("深綠的股票有 2 檔"), "{q}: {}", n.headline);
            assert!(!lines(&n).iter().any(|x| x.contains("以前的燈號")), "{q}");
        }
        assert!(ask("綠色系的股票有哪些").headline.starts_with("綠色系的股票有 3 檔"), "{}", ask("綠色系的股票有哪些").headline);
        assert!(ask("灰燈的股票有哪些").headline.starts_with("今天沒有灰的股票"), "{}", ask("灰燈的股票有哪些").headline);
        // 「紅燈的股票有哪些」：當成「紅」，先說一聲
        let r = ask("紅燈的股票有哪些");
        assert_eq!(r.kind, "rank");
        assert!(r.headline.starts_with("今天沒有紅的股票"), "{}", r.headline);
        assert!(r.sections[0].lines[0].starts_with("「紅燈」現在指「紅」"), "{:?}", r.sections);
        assert_eq!(ask("紅燈是什麼意思").kind, "glossary");
        // 名單也能加燈號；沒說哪一邊時照燈號（色系）、漲跌猜
        assert!(ask("淺紅的權證").headline.starts_with("看好（買認購權證）名單裡淺紅的股票：今天 1 檔"), "{}", ask("淺紅的權證").headline);
        assert!(ask("紅色系的權證").headline.starts_with("看好（買認購權證）名單裡紅色系的股票：今天 1 檔"));
        assert!(ask("綠燈的權證").headline.starts_with("不看好（買認售權證）名單裡綠的股票：今天 0 檔"), "{}", ask("綠燈的權證").headline);
        let r = ask("黃燈的認購權證");
        assert!(r.headline.starts_with("看好（買認購權證）名單：今天 1 檔"), "{}", r.headline);
        assert!(r.sections[0].lines[0].starts_with("「黃燈」是以前的燈號，已經不用了，下面的回答沒有照它挑"), "{}", r.sections[0].lines[0]);
        assert!(lines(&ask("綠燈的做多名單")).iter().any(|x| x == "這份名單只有紅色系（深紅、紅、淺紅）的股票，沒有綠的。"));
        assert!(lines(&ask("灰的做多名單")).iter().any(|x| x == "這份名單只有紅色系（深紅、紅、淺紅）的股票，沒有灰的。"));
        assert!(ask("下跌的權證").headline.starts_with("不看好"));
        assert!(ask("認售權證前 10 名").headline.starts_with("不看好"));
        // 用不上的條件要說出來，並讓網頁版記下來
        let r = ask("一週內可能轉向的紅燈股票");
        assert_eq!((r.kind.as_str(), r.missed.clone()), ("turn", vec!["紅".to_string()]));
        assert!(r.sections[0].lines[0].starts_with("「紅燈」現在指「紅」"), "{}", r.sections[0].lines[0]);
        assert!(r.sections[1].lines[0].starts_with("這題的「紅」我還不會一起用，下面的回答沒有照這個條件挑"), "{}", r.sections[1].lines[0]);
        // 問到沒有驗證過的天數：說清楚用的是一個月的機會（不算沒用上的條件）
        let r = ask("10 天內下跌機會最高的股票");
        assert!(r.missed.is_empty(), "{:?}", r.missed);
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.starts_with("你問的是 10 天")));
        for q in ["下跌機會最高的股票", "2330 是紅燈嗎", "大盤會跌嗎", "做空名單", "15 天下跌前 10 名"] {
            assert!(ask(q).missed.is_empty(), "{q}");
        }
        assert!(serde_json::to_string(&ask("做空名單")).unwrap().find("missed").is_none());
    }

    #[test]
    fn stock_warrant_questions() {
        // 使用者問過的：「2454認售權証」只回了在不在名單，沒有這檔自己的權證
        let r = ask("2330認售權証");
        assert_eq!(r.kind, "stock");
        assert_eq!(r.headline, "2330 台積電的權證（2026-12-03 的資料）：符合條件的認售權證 3 檔，可行機率最高 12%；燈號 深綠。");
        let titles: Vec<&str> = r.sections.iter().map(|s| s.title.as_str()).collect();
        assert_eq!(titles, vec!["名單", "認售權證：符合條件的 3 檔裡，可行機率最高的 1 檔（2026-12-03 的資料）"]);
        assert!(r.sections[0].lines.contains(
            &"不在今天的操作建議（權證）名單：深綠算不看好（買認售）那一邊，最好的認售權證可行機率 12%，但名單照一個月後下跌的機會排、最多 10 檔，這檔沒排進去。".to_string()
        ));
        let f = &r.sections[1].facts[0];
        assert_eq!((f.label.as_str(), f.check.as_str()), ("台積電售01", REFERENCE));
        assert_eq!(f.value, "可行機率 12%；代號 07001P、履約價 2200、到期 2027-02-01、賣價 1.50 元");
        assert!(r.note.is_some());
        // 沒說哪一邊：兩邊都列；沒有符合條件的要說
        let r = ask("台積電的權證");
        assert!(r.headline.contains("；沒有符合條件的認購權證；"), "{}", r.headline);
        assert!(r.sections.iter().flat_map(|s| &s.lines).any(|l| l.starts_with("沒有符合條件的認購權證")));
        // 問「在不在名單」只回名單
        let b = brain();
        let r = b.ask("它在權證名單嗎", &BrainCtx { stock: Some("2330".into()) });
        assert_eq!(r.sections.iter().map(|s| s.title.as_str()).collect::<Vec<_>>(), vec!["名單"]);
        // 不問權證時，名單那段也說為什麼不在名單
        assert!(ask("2330").sections.iter().flat_map(|s| &s.lines).any(|l| l.contains("最好的認售權證可行機率 12%，但名單照一個月後下跌的機會排")));
    }

    #[test]
    fn parses_days_and_lights() {
        let days = ["15天內", "三十 個交易日", "十五日", "第 15 天", "二十個交易日", "兩天"].map(day_count);
        assert_eq!(days, [Some(15), Some(30), Some(15), Some(15), Some(20), Some(2)]);
        assert_eq!(["12月15日", "今天", "前一天", "每天", "一週內"].map(day_count), [None; 5]);
        assert_eq!(lights_of("紅、綠燈"), vec!["紅", "綠"]);
        assert_eq!(lights_of("綠燈或紅燈"), vec!["紅", "綠"]);
        assert_eq!(lights_of("紅色燈號"), vec!["紅"]);
        assert!(lights_of("下跌趨勢").is_empty());
        assert!(lights_of("燈號和綠色虛線").is_empty());
        assert!(lights_of("灰色範圍最寬的股票").is_empty());
        // 「深紅燈」裡的「紅燈」不再算一次
        assert_eq!(lights_of("深綠"), vec!["深綠"]);
        assert_eq!(lights_of("深紅、淺紅燈"), vec!["深紅", "淺紅"]);
        assert_eq!(lights_of("深綠燈或淺綠燈"), vec!["淺綠", "深綠"]);
        assert_eq!((lights_of("淡綠"), lights_of("綠色系")), (vec!["淺綠"], vec!["淺綠", "綠", "深綠"]));
        assert_eq!(lights_of("紅色系和灰燈"), vec!["深紅", "紅", "淺紅", "灰"]);
        assert!(light_words("深紅燈和淺綠").1.is_empty());
        assert_eq!(light_words("紅燈和深紅"), (vec!["深紅", "紅"], vec!["紅燈"]));
        assert_eq!(light_words("黃燈或藍燈"), (vec![], vec!["黃燈", "藍燈"]));
        assert_eq!((show_all(&["深紅", "紅", "淺紅"]), show_all(&["紅", "灰"]), show_all(&["淺紅", "淺綠", "綠", "深綠"])), (
            "紅色系".to_string(),
            "紅、灰".to_string(),
            "淺紅、綠色系".to_string()
        ));
        assert_eq!((light_side(&["紅"]), light_side(&["淺綠", "深綠"]), light_side(&["紅", "綠"]), light_side(&["灰"])), (Some("看多"), Some("看空"), None, None));
        assert_eq!((family("深紅"), family("灰"), family("深綠"), family("綠燈")), (Some(1), Some(0), Some(-1), None));
        assert_eq!(
            old_name_note(&["紅燈", "黃燈"]),
            "「紅燈」現在指「紅」；「黃燈」是以前的燈號，已經不用了，下面的回答沒有照它挑：\
             2026-12-08 起燈號只說接下來的機會（和平常比），不說過去的走勢；以前的綠燈、黃燈、紅燈、藍燈說的是過去的趨勢。"
        );
    }

    #[test]
    fn past_month_compares_what_was_said_with_what_happened() {
        let day = |date: &str, light: &str, ret: Value| json!({"date": date, "light": light, "ret": ret, "moved": 0.021, "up": 0.5, "down": 0.2, "base_up": 0.22, "base_down": 0.16});
        let ahead: Vec<Value> =
            (6..=30).map(|k| json!({"day": k, "threshold": 0.08, "up": 0.2, "down": 0.6, "base_up": 0.1, "base_down": 0.1, "light": "深綠"})).collect();
        let walked: Vec<Value> = (1..=30).map(|k| json!({"date": format!("2026-12-{k:02}"), "ret": -0.003 * k as f64})).collect();
        let mut n = json!({
            "as_of": "2026-12-30", "bear_2008": {"days": 100}, "light": "灰", "up": 0.38, "down": 0.36, "base_up": 0.22, "base_down": 0.16,
            "tally": {"days": 25, "said_up": 13.3, "said_down": 7.1, "up": 8, "down": 14, "since": 2012, "windows": 3450, "rare": 0.03,
                      "red": {"days": 23, "same": 8, "against": 12}, "green": {"days": 0, "same": 0, "against": 0},
                      "big": {"days": 25, "moved": 22}, "calm": {"days": 0, "moved": 0}},
            "size_seen": [{"from": 2019, "to": 2022, "big": 0.502, "calm": 0.217, "up": 0.59, "red_up": 0.642},
                          {"from": 2023, "to": null, "big": 0.634, "calm": 0.304, "up": 0.669, "red_up": 0.712}],
            "history": (1..=30).map(|k| match k {
                20 => day("2026-12-20", "紅", json!(-0.031)),
                k if k > 25 => day(&format!("2026-12-{k}"), "灰", Value::Null),
                k => day(&format!("2026-12-{k:02}"), "深紅", json!(0.05)),
            }).collect::<Vec<_>>(),
            "look": {"from": day("2026-11-30", "灰", json!(-0.015)), "ahead": ahead, "actual": walked, "logged": false},
            "ahead": ahead
        });
        let text = |n: &Value| month_lights(n).iter().map(|s| serde_json::to_string(s).unwrap()).collect::<Vec<_>>();
        let t = text(&n);
        assert_eq!(t.len(), 3, "過去每 5 天、30 天前說的、接下來：{t:?}");
        // 每一段只講同樣那 5 天：前一晚說的燈號，和這 5 天合起來實際的漲跌（使用者 2026-12-23 問 11/20）；最前面一段用 30 個交易日前說的
        for want in [
            "漲超過 2% 應該約 13 次、跌超過 2% 約 7 次；實際是 8 次和 14 次，系統說得太樂觀",
            "占 3%，很少見",
            "紅色系 23 次：之後 5 天真的漲超過 2% 的 8 次、反而跌超過 2% 的 12 次。照系統",
            r#""label":"12/21–12/25","value":"前一晚（12/20）說會大動的機會 70%（平常 38%）、往哪邊：紅；這 5 天實際跌 3.1%（有大動，說對了；和燈號相反）""#,
            r#""label":"12/26–12/30","value":"前一晚（12/25）說會大動的機會 70%（平常 38%）、往哪邊：深紅；這 5 天實際漲 5.0%（有大動，說對了；和燈號同一邊）""#,
            r#""label":"12/1–12/5","value":"前一晚（11/30）說會大動的機會 70%（平常 38%）、往哪邊：灰；這 5 天實際跌 1.5%（沒有大動，說錯了；灰燈沒有說哪一邊）""#,
            "說比平常容易大動的 25 次，真的大動 22 次。紅色系 23 次",
            "看得準的是會不會大動（有歷史驗證，2019–2022 年、2023 年起）：說比平常容易大動的日子，後來有 50%、63% 真的大動，說比平常平靜的只有 22%、30%。",
            "5 天合計真的漲跌超過 2% 的時候，紅色系的日子有 64%、71% 是漲，不看燈號本來就有 59%、67%。",
            "大動是 5 天合起來漲跌超過 2%，或中間有一段漲、跌超過 3%（先漲後跌、最後走回來也算）。",
        ] {
            assert!(t[0].contains(want), "{want}：{}", t[0]);
        }
        assert_eq!(t[0].matches("前一晚（").count(), 6, "30 天是 6 段：{}", t[0]);
        assert!(t[0].contains("合計：會不會大動，有說的 6 段對 5 段；往哪邊，有說的 5 段，同一邊 4 段、相反 1 段、持平 0 段。"), "{}", t[0]);
        // 60 個交易日（使用者 2026-12-24）是 12 段，第一段的前一晚另外存在 before
        let mut long = n.clone();
        let mut days: Vec<Value> = (1..=30).map(|k| day(&format!("2026-11-{k:02}"), "灰", json!(0.001))).collect();
        days.extend(n["history"].as_array().unwrap().iter().cloned());
        long["history"] = json!(days);
        assert_eq!(said_blocks(&long).len(), 11, "沒有 before、look 又對不上：第一段不列");
        long["before"] = day("2026-10-30", "淺綠", json!(0.03));
        let l = text(&long).swap_remove(0);
        assert!(l.contains("過去 60 個交易日") && l.matches("前一晚（").count() == 12, "{l}");
        assert!(l.contains(r#""label":"11/1–11/5","value":"前一晚（10/30）說會大動的機會 70%（平常 38%）、往哪邊：淺綠；這 5 天實際漲 3.0%（有大動，說對了；和燈號相反）""#), "{l}");
        assert!(!t[0].contains("綠色系 0 次") && !t[0].contains("平靜的 0 次") && !t[0].contains("當天"), "{}", t[0]);
        // 舊的資料檔沒有平常的比例、也沒有歷史數字：只比往哪邊
        let mut old = n.clone();
        old["history"].as_array_mut().unwrap().iter_mut().for_each(|d| d["base_up"] = Value::Null);
        old["size_seen"] = Value::Null;
        let o = text(&old).swap_remove(0);
        assert!(o.contains("前一晚（12/20）說紅；這 5 天實際跌 3.1%（和燈號相反）") && !o.contains("看得準的是"), "{o}");
        // 先漲 7%、再跌 6%，合計只漲 1.1%：算大動，並寫出中間那一段（使用者 2026-12-24 問 12/17–12/23）
        let mut back = n.clone();
        back["history"][24] = json!({"date": "2026-12-25", "light": "紅", "ret": 0.011, "up": 0.53, "down": 0.27, "base_up": 0.22, "base_down": 0.16,
            "big": {"p": 0.84, "base": 0.45, "raw": 0.84}, "swung": [0.072, 0.0569]});
        back["size_seen"][0]["green_down"] = json!(0.375);
        back["size_seen"][0]["green_days"] = json!(16);
        back["size_seen"][1]["green_down"] = json!(0.5);
        back["size_seen"][1]["green_days"] = json!(70);
        let b = text(&back).swap_remove(0);
        assert!(b.contains("前一晚（12/25）說會大動的機會 84%（平常 45%）、往哪邊：紅；這 5 天實際漲 1.1%，中間曾漲 7%、跌 6%（有大動，說對了；漲跌不到 2%）"), "{b}");
        assert!(b.contains("；綠色系的日子有 38%、50% 是跌（只有 16 天、70 天），不看燈號本來就有 41%、33%。"), "{b}");
        assert_eq!(mid_text(&json!({"swung": [0.072, 0.02]}), 0.05), "", "合計就超過 2% 的不用多寫");
        assert_eq!([(1, true), (1, false), (-1, false), (-1, true), (0, true)].map(|(s, r)| size_answer(s, r)),
            ["有大動，說對了", "沒有大動，說錯了", "沒有大動，說對了", "有大動，說錯了", "有大動"]);
        // 30 個交易日前說的不是第一天的前一晚（資料對不上）：那一段不列；不到 5 天的舊檔案整段不列
        let mut odd = n.clone();
        odd["look"]["actual"][0]["date"] = json!("2026-12-02");
        assert_eq!(said_blocks(&odd).len(), 5);
        odd["history"] = json!([day("2026-12-29", "灰", Value::Null)]);
        assert!(said_blocks(&odd).is_empty());
        assert_eq!(["紅", "淺綠", "深紅", "灰"].map(|l| answer(l, -0.02)), ["和燈號相反", "和燈號同一邊", "和燈號相反", "灰燈沒有說哪一邊"]);
        assert_eq!(answer("綠", 0.01), "漲跌不到 2%");
        assert!(t[1].contains("後來最低是 12/30 比 11/30 低 9.0%，最高是 12/1 比 11/30 低 0.3%") && t[1].contains("不是說那幾天大盤跌"), "{}", t[1]);
        assert!(t[2].contains("不是那一天會漲還是跌"), "{}", t[2]);
        // 第 20 天為止最低 −6.0%：沒有跌超過 8%；第 30 天為止 −9.0%：跌超過了
        assert!(t[1].contains("說深綠") && t[1].contains("最低 -6.0%（都沒有超過）") && t[1].contains("最低 -9.0%（跌超過了）"), "{}", t[1]);
        assert!(t[1].contains("重算的") && !t[1].contains("真的說過"));
        n["look"]["logged"] = json!(true);
        assert!(text(&n)[1].contains("晚上真的說過的"));
        // 說的和實際差不多時不寫「太樂觀」；還沒算過的舊檔案什麼都不寫
        n["tally"] = json!({"days": 25, "said_up": 8.0, "said_down": 6.0, "up": 8, "down": 7, "since": 2012, "windows": 3450, "rare": 0.9});
        assert!(tally_line(&n).unwrap().contains("和說的差不多") && !tally_line(&n).unwrap().contains("很少見"));
        assert!(month_lights(&json!({"as_of": "2026-12-30", "light": "灰"})).is_empty());
    }

    /// 使用者 2026-12-22：「12/17與12/18實際不是漲的嗎?為什麼是綠燈?」
    #[test]
    fn a_dated_question_gets_that_days_own_move() {
        assert_eq!(month_days("12/17與12/18實際不是漲的嗎"), vec![(12, 17), (12, 18)]);
        assert_eq!(month_days("12 月 17 日的燈號、2026-12-21"), vec![(12, 17), (12, 21)]);
        assert_eq!(month_days("2330 12/17 12/18"), vec![(12, 17), (12, 18)]);
        assert!(month_days("5 個交易日漲 2%、2330 的 1/2").iter().all(|d| *d == (1, 2)));
        assert!(month_days("15 天下跌前 10 名").is_empty());
        let mut b = brain();
        let day = |date: &str, light: &str, moved: f64, ret: Value| json!({"date": date, "light": light, "moved": moved, "ret": ret, "up": 0.5, "down": 0.32});
        b.n5["as_of"] = json!("2026-12-21");
        b.n5["ahead_dates"] = json!(["2026-12-21", "2026-12-22", "2026-12-23", "2026-12-24", "2026-12-25"]);
        b.n5["history"] = json!([day("2026-12-11", "深紅", -0.053, json!(0.044)), day("2026-12-17", "淺紅", 0.038, Value::Null), day("2026-12-18", "灰", 0.0044, Value::Null)]);
        let ask = |q: &str| b.ask(q, &BrainCtx::default());
        let r = ask("12/17與12/18實際不是漲的嗎?為什麼是綠燈?");
        assert_eq!(
            (r.kind.as_str(), r.headline.as_str()),
            ("market", "大盤當天自己的漲跌：12/17 漲 3.8%、12/18 漲 0.4%。燈號是收盤以後才說的，講的是接下來 5 個交易日。")
        );
        assert_eq!(
            r.sections.last().unwrap().facts[0].value,
            "說淺紅，講的是接下來 5 個交易日（12/18–12/24）：漲超過 2% 的機會 50%、跌超過 2% 32%；還沒到",
            "後面幾天用未來的日期補"
        );
        // 使用者 2026-12-23：當天跌、當晚說深紅、5 天後和燈號同一邊——講的是不同日子；那次下跌有沒有事先看出來，看前 5 個晚上說的
        let past = [("2026-11-13", "灰", 0.013), ("2026-11-16", "淺紅", -0.06), ("2026-11-17", "紅", -0.023), ("2026-11-18", "紅", 0.003), ("2026-11-19", "紅", -0.044)];
        let mut h: Vec<Value> = past.iter().map(|(d, l, m)| day(d, l, *m, json!(-0.05))).collect();
        h.push(day("2026-11-20", "深紅", -0.0623, json!(0.0909)));
        h.extend((23..=27).map(|k| day(&format!("2026-11-{k}"), "紅", 0.01, Value::Null)));
        b.n5["as_of"] = json!("2026-11-27");
        b.n5["history"] = json!(h);
        let r = b.ask("11/20日實際下跌但系統說深紅燈號，但5天後的答案卻是和燈號同一邊", &BrainCtx::default());
        assert_eq!(r.headline, "11/20 大盤當天跌 6.2%；收盤以後系統說深紅，講的是接下來 5 個交易日（11/23–11/27），那 5 天實際漲 9.1%（和燈號同一邊）。");
        assert_eq!(
            (r.sections[1].facts[0].label.as_str(), r.sections[1].facts[0].value.as_str()),
            ("11/20（跌 6.2%）：前 5 個晚上說的 5 天燈號", "11/13 灰、11/16 淺紅、11/17 紅、11/18 紅、11/19 紅；沒有一次是綠色系，5 天的燈號沒有看出這次下跌")
        );
        assert_eq!(r.sections[1].facts.len(), 1, "沒有 30 天前說的資料就不寫");
        // 30 天的燈號當時怎麼說：第 8 天就是 11/20；第 5 天以前是 5 天的燈號，不重複寫
        let walked: Vec<Value> = (11..=20).filter(|k| ![14, 15].contains(k)).map(|k| json!({"date": format!("2026-11-{k}"), "ret": -0.156})).collect();
        b.n5["look"] = json!({
            "from": {"date": "2026-11-10"}, "logged": false, "actual": walked,
            "ahead": [{"day": 8, "threshold": 0.051, "light": "深綠", "up": 0.17, "base_up": 0.08, "down": 0.46, "base_down": 0.09}]
        });
        let r = b.ask("11/20 的大盤燈號", &BrainCtx::default());
        assert_eq!(
            (r.sections[1].facts[1].label.as_str(), r.sections[1].facts[1].value.as_str()),
            ("11/10 說的 30 天燈號（重算）", "到 11/20 為止說深綠：曾經跌超過 5.1% 的機會 46%（平常 9%）、漲超過 5.1% 17%（平常 8%）；11/20 收盤實際比 11/10 低 15.6%")
        );
        assert!(month_said_about(&b.n5, "2026-11-13").is_none() && month_said_about(&b.n5, "2026-11-23").is_none());
        b.n5["history"][5]["moved"] = json!(0.03);
        assert_eq!(b.ask("11/20 的大盤燈號", &BrainCtx::default()).sections[1].facts.len(), 1, "單日漲跌不到 4%：不列 30 天的燈號");
        b.n5["history"][5]["moved"] = json!(-0.0623);
        let ask = |q: &str| b.ask(q, &BrainCtx::default());
        // 不在 30 天裡的日子：照原本的回答，不裝懂
        assert!(!ask("1/5 大盤漲還是跌").headline.starts_with("大盤當天自己的漲跌"));
    }

    /// 同一個問題問個股（「華星光 12/21 實際是漲的，為什麼是綠燈?」）
    #[test]
    fn a_dated_stock_question_gets_that_stocks_own_move() {
        let mut b = brain();
        b.st["as_of"] = json!("2026-12-21");
        b.st["light_history"] = json!({"days": ["2026-12-17", "2026-12-18", "2026-12-21"], "stocks": {"2330": "-45"}, "watch": {}, "moves": {"2330": [-0.02, null, 0.1]}});
        let ask = |q: &str| b.ask(q, &BrainCtx::default());
        let r = ask("2330 12/21實際是漲的，為什麼是綠燈?");
        assert_eq!(r.kind, "stock");
        assert_eq!(r.headline, "2330 台積電當天自己的漲跌：12/21 漲 10.0%。燈號說的是那天以後一個月（20 個交易日），不是那一天。現在是深綠。");
        let s = r.sections.iter().find(|s| s.title.starts_with("那天的漲跌")).unwrap();
        assert_eq!((s.facts[0].label.as_str(), s.facts[0].value.as_str()), ("12/21", "當天漲 10.0%；收盤以後說淺綠，講的是那天以後一個月（20 個交易日）"));
        assert!(s.lines[0].contains("漲的那天也可能是綠色系"));
        let r = ask("2330 12/17、12/18 的燈號");
        let values: Vec<&str> = r.sections.iter().find(|s| s.title.starts_with("那天的漲跌")).unwrap().facts.iter().map(|f| f.value.as_str()).collect();
        assert_eq!(values, ["當天跌 2.0%；當晚的燈號還沒有記錄", "當天沒有交易；收盤以後說灰，講的是那天以後一個月（20 個交易日）"]);
        // 沒有日期、或日期不在 30 天裡：照原本的回答
        assert!(["2330", "2330 1/5 的燈號"].iter().all(|q| !ask(q).headline.contains("當天自己的漲跌")));
    }

    /// 使用者 2026-12-22：「到目前為止都没有綠燈，是指全部都看多嗎?」
    #[test]
    fn asking_why_there_is_no_green_gets_todays_counts() {
        let mut b = brain();
        b.st["as_of"] = json!("2026-12-21");
        b.st["light_rule"] = json!(airank::LIGHT_RULE);
        b.st["light_base"] = json!(0.5254);
        b.st["counts"] = json!({"深紅": 0, "紅": 0, "淺紅": 24, "灰": 42, "淺綠": 33, "綠": 0, "深綠": 0});
        for q in ["為什麼都沒有綠燈", "到目前為止都没有綠燈，是指全部都看多嗎", "今天有幾檔紅燈"] {
            let r = b.ask(q, &BrainCtx::default());
            assert_eq!(r.kind, "lights", "{q}");
            assert!(r.headline.starts_with("今天個股 99 檔：淺紅 24 檔、灰 42 檔、淺綠 33 檔；深紅、紅、綠、深綠今天沒有。"), "{}", r.headline);
            let lines: Vec<&String> = r.sections.iter().flat_map(|s| &s.lines).collect();
            assert!(lines.iter().any(|l| l.contains("不是一定會跌")), "{lines:?}");
        }
        assert_eq!(b.ask("綠燈是什麼意思", &BrainCtx::default()).kind, "glossary");
        assert_eq!(b.ask("沒有綠燈的做空名單", &BrainCtx::default()).kind, "list");
        // 排名沒有接上時不說「同一把尺」
        b.st["light_rule"] = Value::Null;
        let r = b.ask("為什麼都沒有綠燈", &BrainCtx::default());
        assert!(serde_json::to_string(&r).unwrap().contains("不代表全部都會漲或都會跌"));
    }

    #[test]
    fn the_arrow_is_explained_as_the_past_move() {
        let x = json!({"stock_id": "9999", "light": "灰", "state": -1, "prob": {"turn5": 0.75, "turn5_label": "有歷史驗證"},
            "position": {"latest": 180.0, "confirm": 181.8, "ext_price": 120.0, "ext_date": "2026-11-20"}});
        let why = arrow_why(&x, "2026-12-21").unwrap();
        assert_eq!(why, "一週內確認轉漲的機會 75%（有歷史驗證）：它從 11/20 的低點已經漲了 50%，再漲 1.0% 就算確認轉漲。說的是已經漲的這一段，不是接下來會繼續漲。");
        let mut plain = x.clone();
        plain["prob"]["turn5"] = json!(0.2);
        assert!(arrow_why(&plain, "2026-12-21").is_none(), "不是轉折燈就不用說明");
    }

    #[test]
    fn turning_lights() {
        // 轉折燈（和頁面相同）：一週內確認轉向的機會 50% 以上、有歷史驗證、燈號不是跟著別的
        let x = |extra: Value| {
            let mut v = json!({"light": "深綠", "state": -1, "prob": {"turn5": 0.51, "turn5_label": "有歷史驗證"}});
            for (k, val) in extra.as_object().unwrap() {
                v[k] = val.clone();
            }
            v
        };
        assert_eq!(light_of(&x(json!({}))), "↑由下轉上（深綠）");
        assert_eq!(light_of(&x(json!({"light": "淺紅", "state": 1}))), "↓由上轉下（淺紅）");
        assert_eq!(light_of(&x(json!({"light_from": "TAIEX"}))), "深綠");
        assert_eq!(light_of(&x(json!({"prob": {"turn5": 0.51, "turn5_label": "僅供參考"}}))), "深綠");
        assert_eq!(light_of(&x(json!({"prob": {"turn5": 0.49, "turn5_label": "有歷史驗證"}}))), "深綠");
        // 測試資料的聯發科：現在是上漲趨勢、一週內確認轉跌 62%；燈號淺紅（一個月後上漲的機會比平常高一些）
        assert_eq!(
            ask("2454").headline,
            "2454 聯發科：一個月後 57% 會漲、43% 會跌（平常 54%、46%；有歷史驗證）；\
             ↓由上轉下（轉折燈，半紅半綠），一週內確認轉跌的機會 62%（有歷史驗證）；燈號淺紅（上漲的機會比平常高一些）；這是機會，不是買賣建議。"
        );
        let titles: Vec<String> = ask("台積電和聯發科比較").sections.iter().map(|s| s.title.clone()).collect();
        assert_eq!(titles, vec!["2330 台積電：深綠", "2454 聯發科：↓由上轉下（淺紅）"]);
        let t = ask("一週內可能轉向的股票");
        assert!(t.sections[0].lines.iter().any(|l| l.starts_with("這幾檔在頁面上的燈號是半紅半綠加箭頭的轉折燈")), "{:?}", t.sections[0].lines);
        assert_eq!(ask("哪些股票由上轉下").kind, "turn");
    }

    #[test]
    fn unknown_questions_are_recorded_and_suggest_close_ones() {
        assert_eq!(closest("大盤會不會崩")[0], "大盤現在怎樣");
        assert!(closest("今天天氣好嗎").is_empty());
        let r = ask("今天天氣好嗎");
        assert_eq!(r.suggestions.iter().filter(|s| s.as_str() == "做多名單").count(), 1);
        let dir = std::env::temp_dir().join(format!("fincial-brain-unknown-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for q in ["甲", "乙", "甲", " "] {
            record_unknown(&dir, q, &[]).unwrap();
        }
        assert_eq!(recent_unknown(&dir, 10), vec!["甲", "乙"]);
        assert_eq!(recent_unknown(&dir, 1), vec!["甲"]);
        // 回答了、但有條件沒用上的，連條件一起記
        record_unknown(&dir, "丙", &["紅燈".to_string()]).unwrap();
        assert!(std::fs::read_to_string(dir.join(UNKNOWN_FILE)).unwrap().lines().last().unwrap().contains(r#""missed":["紅燈"]"#));
        assert_eq!(recent_unknown(&dir, 1), vec!["丙"]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn advice_questions_get_a_note() {
        assert!(ask("2330 該買嗎").note.is_some());
        assert!(ask("2330").note.is_none());
    }

    #[test]
    fn parses_experiment_tables() {
        let md = "## 結論摘要\n\n| 方向 | 結果 |\n|---|---|\n| 大盤方向 | ❌ 沒有 |\n| **風險** | ✅ 成立 |\n\n\
                  ## 個股\n\n| 實驗 | 規則 | 結果 | 程式 |\n|---|---|---|---|\n| A | 看 [事先設定](x.md) | 待執行 | — |\n";
        let e = parse_experiments(md);
        assert_eq!(e.len(), 3);
        assert_eq!((e[0].section.as_str(), e[0].verdict.as_str()), ("結論摘要", "沒通過"));
        assert_eq!((e[1].name.as_str(), e[1].verdict.as_str()), ("風險", "通過"));
        assert_eq!((e[2].rule.as_str(), e[2].verdict.as_str()), ("看 事先設定", "還沒做"));
    }

    #[test]
    fn formats() {
        assert_eq!(pct(0.645), "65%");
        assert_eq!(thousands(8_879_544), "8,879,544");
        assert_eq!(add_trading_days(NaiveDate::from_ymd_opt(2026, 12, 4).unwrap(), 5), NaiveDate::from_ymd_opt(2026, 12, 11).unwrap());
        assert_eq!(clean("**粗體** 和 [連結](a.md) `x`"), "粗體 和 連結 x");
        assert_eq!(split_row("| a \\| b | c |"), vec!["a | b", "c"]);
    }

    #[test]
    fn learns_from_database_and_files() {
        let dir = std::env::temp_dir().join(format!("fincial_brain_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(STOCK_TURNING_FILE), r#"{"as_of": "2026-12-03", "stocks": []}"#).unwrap();
        std::fs::write(dir.join("live_backup.json"), r#"{"folder": "secret"}"#).unwrap();
        let docs = dir.join("docs");
        std::fs::create_dir_all(&docs).unwrap();
        std::fs::write(docs.join("EXPERIMENTS.md"), "## 大盤\n\n| 實驗 | 結果 |\n|---|---|\n| X | ❌ |\n").unwrap();
        let store = SqliteStorage::open_in_memory().unwrap();
        let k = learn(&store, &dir, Some(&docs)).unwrap();
        assert!(k.tables.iter().any(|t| t.name == "daily_bars"));
        assert_eq!(k.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), vec![STOCK_TURNING_FILE]);
        assert_eq!(k.files[0].as_of.as_deref(), Some("2026-12-03"));
        assert_eq!(k.experiments.len(), 1);
        assert!(!k.report.is_empty());
        let b = Brain::load(&dir);
        assert_eq!(b.knowledge().learned_at, k.learned_at);
        assert_eq!(b.ask("你學了什麼", &BrainCtx::default()).kind, "learned");
        // 股市預測自己再進化：漲跌、看好不看好兩邊都說
        let v = json!({
            "as_of": "2026-12-28", "a_night": 400, "tried": 1_500_400, "groups": 5, "each": 50, "answers_in": 20,
            "generation": {"number": 1, "from": "2026-12-24", "through": "2026-11-24"},
            "use": {"on": false, "why": "先在旁邊排", "judged": 0, "gain": null}, "lists": {"same_good": 7, "same_bad": 8},
            "found": [{"clue": "去年下個月的基期", "share": 0.6, "lean": -0.9}],
            "exam": {"by_year": [[2025, 0.01], [2026, -0.01]], "good_up": [0.601, 0.626], "bad_up": [0.428, 0.424], "from": 2020, "days": 334},
            "decisions": [["2026-12-28", "第 1 代上任"]],
        });
        std::fs::write(dir.join(crate::stockthink::night::OUT), v.to_string()).unwrap();
        let r = b.ask("股市預測怎麼自己進化", &BrainCtx::default());
        let t = r.sections.iter().flat_map(|s| s.lines.iter().cloned().chain(s.facts.iter().map(|f| f.value.clone()))).collect::<Vec<_>>().join("\n");
        assert_eq!((r.kind.as_str(), r.as_of.as_deref()), ("think", Some("2026-12-28")));
        for want in ["第 1 代", "去年下個月的基期（占 60%；低的比較看好、高的比較不看好）", "上漲 60.1% → 62.6%、下跌 39.9% → 37.4%", "上漲 42.8% → 42.4%、下跌 57.2% → 57.6%", "2 年裡 1 年排得比原來準、1 年比較差（2026）", "第一個答案還要等 20 個交易日", "2026-12-28 第 1 代上任"] {
            assert!(t.contains(want), "沒有「{want}」：\n{t}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

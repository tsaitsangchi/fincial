//! 紙上交易：`ml/paper_trade.py` 的 Rust 版（2026-12-21，使用者「把全部 python 程式改為 rust」）。
//!
//! 每天依各策略版本的規則產生股票期貨名單（paper_signals／paper_lots，寫入後不修改），評估已完成的部位、自動汰換，
//! 算操作建議頁的方向機率，預測對帳（到期的補結果、記下今天的機率），寫 data/paper_trading.json、
//! data/stock_direction_today.json 和當週的週報。規則和 Python 版相同；策略說明在 paper_strategies.json
//! （由 Python 的 STRATEGIES／HISTORY 匯出）。
//!
//! 和 Python 逐位元組相同的做法（docs/RUST_MIGRATION.md）：
//! - GBDT 分數：每月第一次跑的時候訓練（[`crate::gbdt`]，2026-12-24 起用 Rust），存成 data/paper_gbdt.json；
//! - 排名、平均、加總照 pandas／numpy／Python 3.12 的算法（同分平均名次、Kahan、兩兩相加、Neumaier 補償加總）；
//! - 個股方向模型的矩陣乘法照 OpenBLAS（Haswell dgemv_t）的加法順序；
//! - 拔靴的亂數照 numpy 的 default_rng(0)（各策略照名稱順序共用同一個）。
//!
//! 同分的排序兩邊都是穩定排序（同分照代號順序；2026-12-21 起 Python 也改成這樣，numpy 的 quicksort 同分時順序不固定）。
//! 月換股日的股票期貨流動性名單讀 [`futures`] 剛做好的檔（`fincial futures-list`）；沒做成時沿用上一份。

mod direction;
pub mod dirtrain;
mod eval;
pub mod futures;
pub(crate) mod ledger;
mod rules;

pub use rules::industries;

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;
use std::time::Duration as StdDuration;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Duration, NaiveDate};
use fincial_nn::hgb::Params;
use rusqlite::Connection;
use serde_json::json;

use crate::gbdt::Gbdt;
use crate::stockturn::json::{J, jo, py_dumps, py_pct};
use crate::stockturn::nprng::Pcg64;
use crate::stockturn::pattern::kahan_mean;
use crate::stockturn::probs::Calibration;

pub const OUT: &str = "paper_trading.json";
pub const STOCK_DIR_TODAY: &str = "stock_direction_today.json";
const GBDT_JSON: &str = "paper_gbdt.json";
const START: &str = "2012-07-01";
const LABEL_COLS: [&str; 8] = ["fwd_ret_1", "excess_1", "fwd_ret_10", "excess_10", "fwd_ret_20", "excess_20", "fwd_ret_40", "excess_40"];
const META_COLS: [&str; 2] = ["entry_blocked_long", "entry_blocked_short"];
/// 最後一天要帶著的原始欄位（scores_today）
const EXTRA: [&str; 20] = [
    "foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm", "rev_yoy_3m", "rev_accel", "ret_20", "mom_12_1", "vol_60",
    "sbl_ratio", "lend_fee_20", "ret_5", "max_ret_20", "volume_ratio_5_60", "ta_rsi_6", "gap_ma20", "ind_rel_20", "foreign_net_20",
    "eps_yoy", "gross_margin_chg_yoy",
];
pub(crate) const N_SIDE: usize = 10;
pub(crate) const SHARES: f64 = 2000.0;
const TAX: f64 = 0.00002;
const FEE: f64 = 50.0;
pub(crate) const HEDGE: f64 = 0.0001;

/// 執行選項
pub struct Opts {
    /// 只評估（`--report`）：不產生名單、不記錄今天的機率
    pub report: bool,
}

// ---------------------------------------------------------------- Python／pandas／numpy 的算法

/// Python 3.12 內建 sum() 加 float：從整數 0 開始，Neumaier 補償加總（最後補上補償值）
pub(crate) fn py_sum(xs: impl IntoIterator<Item = f64>) -> f64 {
    let mut it = xs.into_iter();
    let Some(first) = it.next() else { return 0.0 };
    let (mut f, mut c) = (0.0 + first, 0.0f64);
    for x in it {
        let t = f + x;
        if f.abs() >= x.abs() {
            c += (f - t) + x;
        } else {
            c += (x - t) + f;
        }
        f = t;
    }
    if c != 0.0 && c.is_finite() {
        f += c;
    }
    f
}

/// pandas 的 rank(pct=True)：同分取平均名次（名次加總 ÷ 同分個數），再除以有值的個數；NaN 還是 NaN
pub(crate) fn rank_pct(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).filter(|&i| !v[i].is_nan()).collect();
    idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).expect("沒有 NaN"));
    let n = idx.len();
    let mut out = vec![f64::NAN; v.len()];
    let mut i = 0;
    while i < n {
        let mut j = i;
        while j + 1 < n && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let mut sum = 0.0f64;
        for k in i..=j {
            sum += (k + 1) as f64;
        }
        let r = sum / (j - i + 1) as f64 / n as f64;
        for &k in &idx[i..=j] {
            out[k] = r;
        }
        i = j + 1;
    }
    out
}

/// 在各組內算 rank_pct（groupby(...).rank(pct=True)）
pub(crate) fn rank_pct_by(v: &[f64], group: &[String]) -> Vec<f64> {
    let mut members: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, g) in group.iter().enumerate() {
        members.entry(g.as_str()).or_default().push(i);
    }
    let mut out = vec![f64::NAN; v.len()];
    for rows in members.values() {
        let r = rank_pct(&rows.iter().map(|&i| v[i]).collect::<Vec<_>>());
        for (k, &i) in rows.iter().enumerate() {
            out[i] = r[k];
        }
    }
    out
}

/// pandas sort_values(kind="stable") 的順序：ascending=false 時由大到小，同分照原本順序；NaN 放最後
pub(crate) fn order(v: &[f64], ascending: bool) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..v.len()).filter(|&i| !v[i].is_nan()).collect();
    if ascending {
        idx.sort_by(|&a, &b| v[a].partial_cmp(&v[b]).expect("沒有 NaN"));
    } else {
        idx.sort_by(|&a, &b| v[b].partial_cmp(&v[a]).expect("沒有 NaN"));
    }
    idx.extend((0..v.len()).filter(|&i| v[i].is_nan()));
    idx
}

fn nan_to_zero_or(v: f64, fill: f64) -> f64 {
    if v.is_nan() { fill } else { v }
}

/// pandas 的 fillna
pub(crate) fn fill(v: &[f64], fill: f64) -> Vec<f64> {
    v.iter().map(|x| nan_to_zero_or(*x, fill)).collect()
}

/// 先寫暫存檔再改名（寫到一半當掉時不會留下壞掉的檔）
pub(crate) fn write_text(path: &Path, text: &str) -> Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text).with_context(|| format!("寫不了 {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("寫不了 {}", path.display()))?;
    Ok(())
}

/// f"{x:,.0f}"
pub(crate) fn py_commas0(x: f64) -> String {
    let s = format!("{x:.0}");
    let (neg, digits) = s.strip_prefix('-').map_or((false, s.as_str()), |d| (true, d));
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    if neg { format!("-{out}") } else { out }
}

// ---------------------------------------------------------------- 小表格

/// pandas DataFrame 的替身：每列一檔股票，欄位照放進去的順序
#[derive(Clone, Default)]
pub(crate) struct Table {
    pub ids: Vec<String>,
    cols: Vec<(String, Vec<f64>)>,
}

impl Table {
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    pub fn has(&self, k: &str) -> bool {
        self.cols.iter().any(|(n, _)| n == k)
    }

    pub fn col(&self, k: &str) -> &[f64] {
        &self.cols.iter().find(|(n, _)| n == k).unwrap_or_else(|| panic!("沒有欄位 {k}")).1
    }

    /// 沒有這一欄時是全部 NaN（`x[f] if f in x else NaN`）
    pub fn get(&self, k: &str) -> Vec<f64> {
        self.cols.iter().find(|(n, _)| n == k).map_or_else(|| vec![f64::NAN; self.len()], |c| c.1.clone())
    }

    pub fn set(&mut self, k: &str, v: Vec<f64>) {
        assert_eq!(v.len(), self.len(), "欄位長度");
        match self.cols.iter_mut().find(|(n, _)| n == k) {
            Some(c) => c.1 = v,
            None => self.cols.push((k.to_string(), v)),
        }
    }

    pub fn take(&self, rows: &[usize]) -> Table {
        Table {
            ids: rows.iter().map(|&i| self.ids[i].clone()).collect(),
            cols: self.cols.iter().map(|(n, c)| (n.clone(), rows.iter().map(|&i| c[i]).collect())).collect(),
        }
    }

    pub fn filter_ids(&self, keep: &HashSet<String>) -> Table {
        let rows: Vec<usize> = (0..self.len()).filter(|&i| keep.contains(&self.ids[i])).collect();
        self.take(&rows)
    }

    pub fn map_of(&self, k: &str) -> HashMap<String, f64> {
        self.ids.iter().cloned().zip(self.col(k).iter().copied()).collect()
    }
}

// ---------------------------------------------------------------- 交易日與到期日

/// 休市日（data/market_holidays.json；Rust 的 `fincial market-calendar` 每晚更新）與股票期貨到期日
pub(crate) struct Cal {
    holidays: HashSet<NaiveDate>,
    expiries: Vec<NaiveDate>,
}

impl Cal {
    pub fn load(dir: &Path) -> Cal {
        let holidays = std::fs::read_to_string(dir.join(crate::calendar::FILE))
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
            .and_then(|v| v.get("holidays")?.as_array().map(|a| a.iter().filter_map(|d| d.as_str()?.parse().ok()).collect()))
            .unwrap_or_default();
        // 每月第三個星期三（2012–2027；futures_strategies.EXPIRIES）
        let expiries = (2012..=2027)
            .flat_map(|y| {
                (1..=12).map(move |m| {
                    let d = NaiveDate::from_ymd_opt(y, m, 1).expect("日期");
                    d + Duration::days((2 - i64::from(d.weekday().num_days_from_monday())).rem_euclid(7) + 14)
                })
            })
            .collect();
        Cal { holidays, expiries }
    }

    pub fn is_busday(&self, d: NaiveDate) -> bool {
        d.weekday().num_days_from_monday() < 5 && !self.holidays.contains(&d)
    }

    /// np.busday_offset(d, n, roll="forward")（n ≥ 0）
    pub fn offset(&self, mut d: NaiveDate, n: i64) -> NaiveDate {
        while !self.is_busday(d) {
            d = d.succ_opt().expect("日期");
        }
        let mut k = 0;
        while k < n {
            d = d.succ_opt().expect("日期");
            if self.is_busday(d) {
                k += 1;
            }
        }
        d
    }

    /// np.busday_count(a, b)：[a, b) 的交易日數（b < a 時是負的）
    pub fn count(&self, a: NaiveDate, b: NaiveDate) -> i64 {
        let (lo, hi, sign) = if a <= b { (a, b, 1) } else { (b, a, -1) };
        let mut n = 0;
        let mut d = lo;
        while d < hi {
            if self.is_busday(d) {
                n += 1;
            }
            d = d.succ_opt().expect("日期");
        }
        sign * n
    }

    /// 實際的到期日：第三個星期三遇到休市時順延到下一個交易日
    pub fn expiry_day(&self, e: NaiveDate) -> NaiveDate {
        self.offset(e, 0)
    }

    /// 到期後的第一個交易日（月換股日）
    pub fn first_after_expiry(&self, today: NaiveDate, dates: &[NaiveDate]) -> bool {
        let last = self.expiries.iter().map(|e| self.expiry_day(*e)).rfind(|e| *e < today);
        let prev = if dates.len() > 1 { dates[dates.len() - 2] } else { today };
        last.is_some_and(|e| prev <= e && e < today)
    }

    /// 持有到下次到期（交易日數 + 1）
    pub fn hold_to_next_expiry(&self, today: NaiveDate) -> i64 {
        match self.expiries.iter().map(|e| self.expiry_day(*e)).find(|e| *e >= today) {
            Some(nxt) => self.count(today, nxt) + 1,
            None => 20,
        }
    }

    /// 持有期間遇到的到期日數（futures_strategies.Market.rolls：用沒有順延的第三個星期三）
    pub fn rolls(&self, dates: &[NaiveDate], i: usize, length: usize) -> usize {
        let (a, b) = (dates[i + 1], dates[(i + length).min(dates.len() - 1)]);
        self.expiries.iter().filter(|e| a < **e && **e <= b).count()
    }
}

// ---------------------------------------------------------------- 資料

/// 個股面板（stock_panel，2012-07-01 起）：交易日與每天的股票
pub(crate) struct Panel {
    pub dates: Vec<NaiveDate>,
    pub day_ids: Vec<Vec<String>>,
    pub ids: Vec<String>,
    pub columns: HashSet<String>,
    pub feats: Vec<String>,
}

impl Panel {
    fn load(conn: &Connection) -> Result<Panel> {
        let columns: String = conn
            .query_row("SELECT columns FROM feature_sets WHERE name = 'stock'", [], |r| r.get(0))
            .context("沒有個股面板，請先執行：fincial stock-features")?;
        let feats = columns.split(',').filter(|c| !LABEL_COLS.contains(c) && !META_COLS.contains(c)).map(str::to_string).collect();
        let mut st = conn.prepare("PRAGMA table_info(stock_panel)")?;
        let all: HashSet<String> = st.query_map([], |r| r.get::<_, String>(1))?.collect::<rusqlite::Result<_>>()?;
        let mut st = conn.prepare("SELECT date, stock_id FROM stock_panel WHERE date >= ?1 ORDER BY date, stock_id")?;
        let (mut dates, mut day_ids) = (Vec::<NaiveDate>::new(), Vec::<Vec<String>>::new());
        let mut ids = BTreeSet::new();
        for row in st.query_map([START], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (d, s) = row?;
            let d: NaiveDate = d.parse()?;
            if dates.last() != Some(&d) {
                dates.push(d);
                day_ids.push(Vec::new());
            }
            ids.insert(s.clone());
            day_ids.last_mut().expect("有日期").push(s);
        }
        if dates.is_empty() {
            bail!("個股面板沒有資料");
        }
        Ok(Panel { dates, day_ids, ids: ids.into_iter().collect(), columns: all, feats })
    }

    pub fn today(&self) -> NaiveDate {
        *self.dates.last().expect("有日期")
    }

    /// 那一天的股票（面板順序；沒有那一天時是空的）
    pub fn universe(&self, d: NaiveDate) -> &[String] {
        match self.dates.binary_search(&d) {
            Ok(i) => &self.day_ids[i],
            Err(_) => &[],
        }
    }

    /// 那一天每檔的這些欄位（代號順序）
    fn day_rows(&self, conn: &Connection, d: NaiveDate, cols: &[String]) -> Result<Vec<(String, Vec<f64>)>> {
        let sel: Vec<String> = cols.iter().map(|c| format!("\"{c}\"")).collect();
        let sql = format!("SELECT stock_id, {} FROM stock_panel WHERE date = ?1 ORDER BY stock_id", sel.join(", "));
        let mut st = conn.prepare(&sql)?;
        let rows = st.query_map([d.to_string()], |r| {
            let mut v = Vec::with_capacity(cols.len());
            for j in 0..cols.len() {
                v.push(r.get::<_, Option<f64>>(j + 1)?.unwrap_or(f64::NAN));
            }
            Ok((r.get::<_, String>(0)?, v))
        })?;
        Ok(rows.collect::<rusqlite::Result<_>>()?)
    }
}

/// 收盤價（2025 起；面板股票）：查表與每檔的時間序列（hedge_ratio 用）
pub(crate) struct Prices {
    map: HashMap<(NaiveDate, String), f64>,
    pub dates: Vec<NaiveDate>,
    pub col: HashMap<String, usize>,
    /// [股票][日期]
    pub close: Vec<Vec<f64>>,
}

impl Prices {
    fn load(conn: &Connection, ids: &[String]) -> Result<Prices> {
        let want: HashSet<&str> = ids.iter().map(String::as_str).collect();
        let mut st = conn.prepare("SELECT date, stock_id, close FROM daily_bars WHERE date >= '2025-01-01'")?;
        let mut rows = Vec::new();
        for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?)))? {
            let (d, s, c) = row?;
            if want.contains(s.as_str()) {
                rows.push((d.parse::<NaiveDate>()?, s, c.unwrap_or(f64::NAN)));
            }
        }
        let dates: Vec<NaiveDate> = rows.iter().map(|r| r.0).collect::<BTreeSet<_>>().into_iter().collect();
        let names: Vec<String> = rows.iter().map(|r| r.1.clone()).collect::<BTreeSet<_>>().into_iter().collect();
        let col: HashMap<String, usize> = names.iter().enumerate().map(|(j, s)| (s.clone(), j)).collect();
        let pos: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        let mut close = vec![vec![f64::NAN; dates.len()]; names.len()];
        let mut map = HashMap::with_capacity(rows.len());
        for (d, s, c) in rows {
            close[col[&s]][pos[&d]] = c;
            map.insert((d, s), c);
        }
        Ok(Prices { map, dates, col, close })
    }

    /// prices.get((date, stock))：沒有這筆是 None，收盤價是 NULL 時是 NaN
    pub fn get(&self, d: NaiveDate, s: &str) -> Option<f64> {
        self.map.get(&(d, s.to_string())).copied()
    }
}

/// 執行時共用的東西
pub(crate) struct Ctx<'a> {
    pub conn: Connection,
    pub dir: &'a Path,
    pub panel: Panel,
    pub prices: Prices,
    pub cal: Cal,
    revenue: std::cell::OnceCell<HashMap<String, Vec<(NaiveDate, f64)>>>,
}

impl Ctx<'_> {
    /// 每檔每次公布的 rev_high_12（c6.revenue_high；第一次用時才讀）
    pub fn revenue_high(&self) -> Result<&HashMap<String, Vec<(NaiveDate, f64)>>> {
        if let Some(r) = self.revenue.get() {
            return Ok(r);
        }
        let r = rules::revenue_high(&self.conn)?;
        Ok(self.revenue.get_or_init(|| r))
    }

    /// 生效日 ≤ 這天的最新一份股票期貨流動性名單；沒有名單時是 None
    pub fn allowed_ids(&self, ds: &str) -> Result<Option<HashSet<String>>> {
        let lists = load_lists(self.dir)?;
        Ok(lists.entries().iter().filter(|(k, _)| k.as_str() <= ds).map(|(k, v)| (k, v)).max_by(|a, b| a.0.cmp(b.0)).map(|(_, v)| {
            v.arr().iter().filter_map(|s| s.str().map(str::to_string)).collect()
        }))
    }

    /// 那一天的預測波動（risk_predictions；同一天有多個模型版本時用最新的）
    pub fn pred_vol(&self, ds: &str) -> Result<HashMap<String, f64>> {
        let mut st = self.conn.prepare(
            "SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date = ? \
             AND substr(model_version, 1, 9) = 'risk-v1-2' ORDER BY model_version",
        )?;
        let mut out = HashMap::new();
        for row in st.query_map([ds], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
            let (s, v) = row?;
            out.insert(s, v.unwrap_or(f64::NAN));
        }
        Ok(out)
    }
}

pub(crate) const FUTURES_LISTS: &str = "paper_futures_lists.json";

pub(crate) fn load_lists(dir: &Path) -> Result<J> {
    let p = dir.join(FUTURES_LISTS);
    if !p.exists() {
        return Ok(J::obj());
    }
    Ok(J::read(&p)?.get("lists").clone())
}

/// 種樹的設定（和逐年檢驗時相同，不改）；訓練資料和最後一天隔這麼多個交易日
const TREES: Params = Params { max_iter: 300, max_depth: 4, learning_rate: 0.05, min_samples_leaf: 500, l2: 1.0, seed: 0 };
const PURGE_DAYS: usize = 15;

/// 這個月的樹：檔案的 key（資料最新的月份、特徵數）對就直接用，不然重新訓練並存檔。
/// 每個線索是當天在選股範圍內的百分位（缺值補 0.5），答案是之後 10 天比當天的中位數好
fn trees_this_month(conn: &Connection, panel: &Panel, path: &Path) -> Result<Gbdt> {
    let key = json!([panel.today().format("%Y-%m").to_string(), panel.feats.len()]);
    if let Ok(g) = Gbdt::load(path)
        && g.info.get("key") == Some(&key)
    {
        return Ok(g);
    }
    let k = panel.feats.len();
    let sel: Vec<String> = panel.feats.iter().map(|c| format!("\"{c}\"")).collect();
    let mut st = conn.prepare(&format!("SELECT fwd_ret_10, {} FROM stock_panel WHERE date = ?1 ORDER BY stock_id", sel.join(", ")))?;
    let days = &panel.dates[..panel.dates.len().saturating_sub(PURGE_DAYS + 1)];
    let (mut cols, mut y) = (vec![Vec::<f64>::new(); k], Vec::new());
    for d in days {
        let rows: Vec<Vec<f64>> = st.query_map([d.to_string()], |r| (0..=k).map(|j| Ok(r.get::<_, Option<f64>>(j)?.unwrap_or(f64::NAN))).collect())?.collect::<rusqlite::Result<_>>()?;
        let mut known: Vec<f64> = rows.iter().map(|r| r[0]).filter(|v| !v.is_nan()).collect();
        if known.is_empty() {
            continue;
        }
        known.sort_by(f64::total_cmp);
        let n = known.len();
        let median = if n % 2 == 1 { known[n / 2] } else { (known[n / 2 - 1] + known[n / 2]) / 2.0 };
        for (j, c) in cols.iter_mut().enumerate() {
            let rank = fill(&rank_pct(&rows.iter().map(|r| r[j + 1]).collect::<Vec<_>>()), 0.5);
            c.extend(rows.iter().zip(rank).filter(|(r, _)| !r[0].is_nan()).map(|(_, v)| v));
        }
        y.extend(rows.iter().filter(|r| !r[0].is_nan()).map(|r| f64::from(u8::from(r[0] > median))));
    }
    ensure!(y.len() > 100_000, "紙上交易的訓練資料只有 {} 筆", y.len());
    let info = json!({ "key": key, "train_rows": y.len() });
    let g = Gbdt::train(panel.feats.iter().map(|f| format!("r_{f}")).collect(), &cols, &y, TREES, info.as_object().cloned().unwrap_or_default());
    g.save(path)?;
    Ok(g)
}

/// 最近 5 個交易日的 GBDT 分數平均（paper_trade.scores_today）和最後一天的原始欄位；分數算不出來的股票不列
fn scores_today(conn: &Connection, panel: &Panel, model: &Gbdt) -> Result<Table> {
    let idx: Vec<usize> = model
        .features
        .iter()
        .map(|f| {
            let name = f.strip_prefix("r_").unwrap_or(f);
            panel.feats.iter().position(|x| x == name).with_context(|| format!("樹模型的特徵 {f} 不在面板裡"))
        })
        .collect::<Result<_>>()?;
    let n = panel.dates.len();
    let mut per: HashMap<String, Vec<f64>> = HashMap::new();
    for &d in &panel.dates[n.saturating_sub(5)..] {
        let rows = panel.day_rows(conn, d, &panel.feats)?;
        let ranks: Vec<Vec<f64>> = (0..panel.feats.len())
            .map(|j| fill(&rank_pct(&rows.iter().map(|r| r.1[j]).collect::<Vec<_>>()), 0.5))
            .collect();
        for (i, (s, _)) in rows.iter().enumerate() {
            let x: Vec<f64> = idx.iter().map(|&j| ranks[j][i]).collect();
            per.entry(s.clone()).or_default().push(model.proba(&x));
        }
    }
    let today = panel.today();
    let extra: Vec<String> = EXTRA.iter().filter(|f| panel.columns.contains(**f)).map(|f| (*f).to_string()).collect();
    let last = panel.day_rows(conn, today, &extra)?;
    let mut t = Table::default();
    let mut score = Vec::new();
    let mut vals: Vec<Vec<f64>> = vec![Vec::new(); extra.len()];
    for (s, v) in last {
        let Some(sc) = per.get(&s).map(|v| kahan_mean(v)).filter(|x| !x.is_nan()) else { continue };
        t.ids.push(s);
        score.push(sc);
        for (j, x) in v.into_iter().enumerate() {
            vals[j].push(x);
        }
    }
    t.set("score", score);
    for (f, v) in extra.iter().zip(vals) {
        t.set(f, v);
    }
    Ok(t)
}

fn strategies() -> J {
    serde_json::from_str(include_str!("../paper_strategies.json")).expect("paper_strategies.json")
}

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS paper_lots (
    strategy    TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    stock_id    TEXT NOT NULL,
    side        TEXT NOT NULL,
    lots        INTEGER NOT NULL,
    PRIMARY KEY (strategy, signal_date, stock_id, side)
);
CREATE TABLE IF NOT EXISTS paper_signals (
    strategy    TEXT NOT NULL,      -- A／A2／B
    signal_date TEXT NOT NULL,      -- t 日（t+1 開盤進場）
    stock_id    TEXT NOT NULL,
    side        TEXT NOT NULL,      -- long／short
    rank        INTEGER NOT NULL,
    score       REAL,
    ref_price   REAL,               -- t 日收盤（估成本用）
    hold_days   INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (strategy, signal_date, stock_id, side)
);
CREATE TABLE IF NOT EXISTS paper_strategies (
    strategy    TEXT PRIMARY KEY,
    version     TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
";

/// 跑一次紙上交易；回傳要印出的文字（和 Python 版相同）
pub fn run(db: &Path, dir: &Path, opts: &Opts) -> Result<Vec<String>> {
    let conn = Connection::open(db).with_context(|| format!("開不了資料庫 {}", db.display()))?;
    conn.busy_timeout(StdDuration::from_secs(120))?;
    conn.execute_batch(SCHEMA)?;
    let strat = strategies();
    {
        let mut st = conn.prepare("INSERT OR IGNORE INTO paper_strategies (strategy, version, description) VALUES (?, ?, ?)")?;
        for (k, v) in strat.entries() {
            st.execute((k, v.get("version").str().unwrap_or(""), v.get("description").str().unwrap_or("")))?;
        }
    }
    let panel = Panel::load(&conn)?;
    let model = trees_this_month(&conn, &panel, &dir.join(GBDT_JSON))?;
    let prices = Prices::load(&conn, &panel.ids)?;
    let cx = Ctx {
        conn,
        dir,
        panel,
        prices,
        cal: Cal::load(dir),
        revenue: std::cell::OnceCell::new(),
    };
    let today = cx.panel.today();
    let ds = today.to_string();
    let sc = scores_today(&cx.conn, &cx.panel, &model)?;
    let msgs = if opts.report { Vec::new() } else { rules::generate(&cx, &sc)? };
    let mut rng = Pcg64::new(0);
    let ev = eval::evaluate(&cx, &mut rng)?;
    let mut latest = eval::latest_positions(&cx, &strat)?;
    eval::open_pnl(&cx, &mut latest)?;
    let cal = Calibration::load(&dir.join(crate::livecal::FILE));
    let direction = direction::direction_today(&cx, &sc, &ds, &cal)?;
    ledger::resolve(&cx)?;
    if !opts.report {
        ledger::record(&cx.conn, &direction)?;
    }
    let ledger_summary = ledger::summary(&cx.conn, dir)?;
    let same = match dir.join("same_basis.json") {
        p if p.exists() => J::read(&p)?.get("策略").clone(),
        _ => J::obj(),
    };
    let status = eval::retirement(&cx.conn, &ev, &strat)?;
    let mut meta = J::obj();
    for (k, v) in strat.entries() {
        let mut m = v.clone();
        if same.has(k) {
            m.set("same_basis_feasibility", same.get(k).get("可行機率").clone());
        }
        let (retired, reason) = &status[k];
        m.set("retired", *retired);
        m.set("retired_reason", reason.clone().map_or(J::Null, J::from));
        meta.set(k, m);
    }
    let weekly = eval::weekly_report(&cx, &ds, &meta, &latest, &ev, &direction)?;
    let results = J::Obj(ev.iter().map(|(k, r)| (k.clone(), r.to_j())).collect());
    let out = jo! {
        "as_of" => ds.as_str(), "today" => msgs.clone(), "strategies" => meta, "direction" => direction, "latest" => latest,
        "results" => results, "ledger" => ledger_summary,
    };
    write_text(&dir.join(OUT), &py_dumps(&out, Some(1)))?;
    let mut lines = vec![format!("# 紙上交易（資料到 {ds}；股票期貨成本：價差 1 跳動、轉倉價差單）")];
    lines.extend(msgs.iter().map(|m| format!("- {m}")));
    for (k, r) in &ev {
        let p = r.feas.map_or("累積不足 10 期".to_string(), |f| py_pct(f, 0, false));
        let avg = r.mean.map_or("-".to_string(), |m| py_pct(m, 2, true));
        lines.push(format!(
            "- {k}：已完成 {} 期、持有中 {} 期，累計 {}，每期平均 {avg}，可行機率 {p}",
            r.done,
            r.holding,
            py_pct(r.cum, 2, true)
        ));
    }
    lines.push(format!("週報：{}", weekly.display()));
    Ok(lines)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_like_python_312() {
        // Python 3.12：sum([0.1, 0.2, 0.3, 1e16, -1e16, 0.7]) == 1.2999999999999998；sum([0.5, 0.2, 0.1, 0.1, 0.1]) == 1.0
        assert_eq!(py_sum([0.1, 0.2, 0.3, 1e16, -1e16, 0.7]), 1.2999999999999998);
        assert_eq!(py_sum([0.5, 0.2, 0.1, 0.1, 0.1]), 1.0);
        assert_eq!(py_sum(std::iter::empty()), 0.0);
    }

    #[test]
    fn ranks_like_pandas() {
        // pd.Series([3, 1, nan, 1, 2]).rank(pct=True) == [1.0, 0.375, nan, 0.375, 0.75]
        let r = rank_pct(&[3.0, 1.0, f64::NAN, 1.0, 2.0]);
        assert_eq!(r[0], 1.0);
        assert_eq!(r[1], 0.375);
        assert!(r[2].is_nan());
        assert_eq!(r[3], 0.375);
        assert_eq!(r[4], 0.75);
    }

    #[test]
    fn stable_order_like_pandas() {
        // x.sort_values(ascending=False, kind="stable") 的 [11, 12, 15, 10, 13, 14]（Python 實測）
        let v = [1.0, 2.0, 2.0, 1.0, f64::NAN, 2.0];
        assert_eq!(order(&v, false), vec![1, 2, 5, 0, 3, 4]);
        assert_eq!(order(&v, true), vec![0, 3, 1, 2, 5, 4]);
    }

    #[test]
    fn commas() {
        assert_eq!(py_commas0(1234567.5), "1,234,568");
        assert_eq!(py_commas0(300.5), "300");
        assert_eq!(py_commas0(0.0), "0");
    }

    #[test]
    fn expiries_and_business_days() {
        let cal = Cal { holidays: HashSet::new(), expiries: Cal::load(Path::new("/沒有這個資料夾")).expiries };
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        assert!(cal.expiries.contains(&d("2026-12-16")));
        let dates = [d("2026-12-16"), d("2026-12-17")];
        assert!(cal.first_after_expiry(d("2026-12-17"), &dates));
        assert!(!cal.first_after_expiry(d("2026-12-18"), &[d("2026-12-17"), d("2026-12-18")]));
        // 12-18（五）→ 下次到期 2027-01-20（三）：np.busday_count + 1
        assert_eq!(cal.hold_to_next_expiry(d("2026-12-18")), 24);
        assert_eq!(cal.offset(d("2026-12-19"), 0), d("2026-12-21"));
        assert_eq!(cal.offset(d("2026-12-18"), 2), d("2026-12-22"));
    }
}

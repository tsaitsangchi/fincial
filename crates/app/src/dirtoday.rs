//! 今天的大盤方向預測（10 日、20 日上漲機率）：`ml/direction_today.py` 的 Rust 版（2026-12-21）。
//!
//! 三個模型都用全部已實現的資料訓練（和 walk-forward 相同的設定），預測最新一天：
//! - 趨勢邏輯迴歸（twii_gap_ma200、twii_ret_60；C = 1）、邏輯迴歸（全部特徵；C = 0.05）：Rust 訓練。
//!   中位數補缺值 → 標準化（母體標準差，同 StandardScaler）→ L2 邏輯迴歸。`logistic_l2` 解到最佳解，
//!   scikit-learn 的 lbfgs 會提早停，所以機率差一點點（和個股、大盤拐點燈號一樣，docs/RUST_MIGRATION.md）。
//! - GBDT（全部特徵）：每晚用全部已實現的資料重新訓練（[`crate::gbdt`]，2026-12-24 起用 Rust；和 scikit-learn 種的樹
//!   一個節點一個節點比對過），存成 data/direction_gbdt_{10,20}.json；同一天的已經有了就直接用。
//!
//! 可行機率取自 data/feasibility.json（ml/feasibility.py：依預測進出場，相對一直持有的超額 > 0 的機率）。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use rusqlite::{Connection, OpenFlags};

use fincial_nn::hgb::Params;
use serde_json::json;

use crate::gbdt::Gbdt;
use crate::stockturn::json::{J, py_dumps, py_pct};
use crate::stockturn::pd;

pub const FILE: &str = "direction_today.json";
const START: &str = "2006-02-08";
const FUTURES: [&str; 2] = ["fut_foreign_net_oi", "fut_foreign_net_oi_chg_5"];
const TREND: [&str; 2] = ["twii_gap_ma200", "twii_ret_60"];
const TREND_NAME: &str = "趨勢邏輯迴歸";
const LR_NAME: &str = "邏輯迴歸（全部特徵）";
const GBDT_NAME: &str = "GBDT（全部特徵）";
const TRADE: &str = "持有／空手｜台指期";

/// 大盤特徵（寬表）：每列一天（日期由小到大，2006-02-08 起），每欄一個特徵
pub(crate) struct Frame {
    pub dates: Vec<String>,
    pub names: Vec<String>,
    pub cols: Vec<Vec<f64>>,
}

/// market_model.load 的特徵寬表（紙上交易的高波動判斷、大跌模型也用）
pub(crate) fn load(con: &Connection) -> Result<Frame> {
    let columns: String = con
        .query_row("SELECT columns FROM feature_sets WHERE name = 'market'", [], |r| r.get(0))
        .context("資料庫沒有特徵組 market，請先執行：fincial market-features")?;
    let names: Vec<String> = columns.split(',').map(str::to_string).collect();
    let at: HashMap<&str, usize> = names.iter().enumerate().map(|(j, n)| (n.as_str(), j)).collect();
    let mut by_date: std::collections::BTreeMap<String, Vec<f64>> = Default::default();
    let mut st = con.prepare("SELECT date, name, value FROM feature_values WHERE feature_set = 'market'")?;
    let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?)))?;
    for row in rows {
        let (d, name, v) = row?;
        // pivot 的列是所有出現過的日期（就算這一天只有不在清單上的特徵）
        let vals = by_date.entry(d).or_insert_with(|| vec![f64::NAN; names.len()]);
        if let Some(&j) = at.get(name.as_str()) {
            vals[j] = v.unwrap_or(f64::NAN);
        }
    }
    let mut dates = Vec::new();
    let mut cols = vec![Vec::new(); names.len()];
    for (d, vals) in by_date.into_iter().filter(|(d, _)| d.as_str() >= START) {
        dates.push(d);
        for (j, v) in vals.into_iter().enumerate() {
            cols[j].push(v);
        }
    }
    if dates.is_empty() {
        bail!("沒有大盤特徵");
    }
    Ok(Frame { dates, names, cols })
}

/// h 日標籤：上漲為 1、沒漲為 0、還不知道為 NaN（照 frame 的日期）
fn labels(con: &Connection, f: &Frame, h: usize) -> Result<Vec<f64>> {
    let mut st = con.prepare("SELECT date, fwd_return FROM labels WHERE label_set = 'market' AND horizon = ?1")?;
    let map: HashMap<String, Option<f64>> = st
        .query_map([h as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    if map.is_empty() {
        bail!("沒有 {h} 日標籤，請執行：fincial market-features --horizons {h}");
    }
    Ok(f.dates
        .iter()
        .map(|d| match map.get(d).copied().flatten() {
            Some(r) if !r.is_nan() => {
                if r > 0.0 { 1.0 } else { 0.0 }
            }
            _ => f64::NAN,
        })
        .collect())
}

/// numpy.ma.median：排序後中間兩個相加除以 2（單數個時是同一個）
fn ma_median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let (lo, hi) = if n % 2 == 1 { (n / 2, n / 2) } else { (n / 2 - 1, n / 2) };
    (v[lo] + v[hi]) / 2.0
}

/// 中位數補缺值 → StandardScaler → L2 邏輯迴歸，回傳最新一天的機率
fn logistic_today(f: &Frame, feats: &[usize], train: &[usize], y: &[f64], last: usize, c: f64) -> f64 {
    let n = train.len() as f64;
    let (mut z, mut row) = (Vec::with_capacity(feats.len()), Vec::with_capacity(feats.len()));
    for &j in feats {
        let col = &f.cols[j];
        let med = ma_median(train.iter().map(|&i| col[i]).filter(|v| !v.is_nan()).collect());
        let x: Vec<f64> = train.iter().map(|&i| if col[i].is_nan() { med } else { col[i] }).collect();
        // sklearn 的 _incremental_mean_and_var（第一批）：沿著列照順序加
        let sum = x.iter().fold(0.0, |a, v| a + v);
        let mean = sum / n;
        let temp: Vec<f64> = x.iter().map(|v| v - mean).collect();
        let corr = temp.iter().fold(0.0, |a, v| a + v);
        let sq = temp.iter().fold(0.0, |a, v| a + v * v);
        let var = (sq - corr * corr / n) / n;
        // 常數特徵（_is_constant_feature）的尺度當成 1
        let eps = f64::EPSILON;
        let constant = var <= n * eps * var + (n * mean * eps).powi(2);
        let scale = if constant { 1.0 } else { var.sqrt() };
        z.push(x.iter().map(|v| (v - mean) / scale).collect::<Vec<f64>>());
        let v = col[last];
        row.push(((if v.is_nan() { med } else { v }) - mean) / scale);
    }
    let yy: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let (b, w) = fincial_features::train::logistic_l2(&z, &yy, c);
    let dot: f64 = row.iter().zip(&w).map(|(a, b)| a * b).sum();
    crate::gbdt::expit(dot + b)
}

/// 種樹的設定（和逐年檢驗時相同，不改）
const TREES: Params = Params { max_iter: 150, max_depth: 3, learning_rate: 0.03, min_samples_leaf: 150, l2: 1.0, seed: 0 };

/// 今天的樹：檔案是今天的、特徵和天數都一樣就直接用，不然重新訓練並存檔
fn trees_today(path: &Path, f: &Frame, h: usize, feats: &[usize], train: &[usize], y: &[f64], last: usize) -> Result<Gbdt> {
    let names: Vec<String> = feats.iter().map(|&j| f.names[j].clone()).collect();
    if let Ok(g) = Gbdt::load(path) {
        let i = &g.info;
        if i.get("data_date") == Some(&json!(f.dates[last])) && i.get("horizon") == Some(&json!(h)) && i.get("train_rows") == Some(&json!(train.len())) && g.features == names {
            return Ok(g);
        }
    }
    let cols: Vec<Vec<f64>> = feats.iter().map(|&j| train.iter().map(|&i| f.cols[j][i]).collect()).collect();
    let info = json!({ "horizon": h, "data_date": f.dates[last], "train_rows": train.len() });
    let g = Gbdt::train(names, &cols, &train.iter().map(|&i| y[i]).collect::<Vec<_>>(), TREES, info.as_object().cloned().unwrap_or_default());
    g.save(path)?;
    Ok(g)
}

pub fn run(db: &Path, data_dir: &Path, out: &Path) -> Result<(J, Vec<String>)> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let f = load(&con)?;
    let feas_path = data_dir.join("feasibility.json");
    let feas = if feas_path.exists() { J::read(&feas_path)?.get("market").clone() } else { J::obj() };
    let idx = |names: &[&str]| -> Vec<usize> { names.iter().filter_map(|n| f.names.iter().position(|x| x == n)).collect() };
    let core: Vec<usize> = (0..f.names.len()).filter(|&j| !FUTURES.contains(&f.names[j].as_str())).collect();
    let trend = idx(&TREND);
    let mut res_all = J::obj();
    let mut lines = Vec::new();
    for h in [10usize, 20] {
        let y = labels(&con, &f, h)?;
        let n = f.dates.len();
        let last = n - 1;
        let train: Vec<usize> = (0..n.saturating_sub(h)).filter(|&i| !y[i].is_nan()).collect();
        if train.is_empty() {
            bail!("{h} 日沒有可以訓練的資料");
        }
        let clim = pd::np_mean(&train.iter().map(|&i| y[i]).collect::<Vec<f64>>());
        let usable = |feats: &[usize]| -> Vec<usize> { feats.iter().copied().filter(|&j| train.iter().any(|&i| !f.cols[j][i].is_nan())).collect() };
        let mut res = J::obj();
        res.set("資料日期", f.dates[last].as_str());
        res.set("歷史上漲比例", clim);
        let mut probs = Vec::new();
        probs.push((TREND_NAME, logistic_today(&f, &usable(&trend), &train, &y, last, 1.0)));
        probs.push((LR_NAME, logistic_today(&f, &usable(&core), &train, &y, last, 0.05)));
        let feats = usable(&core);
        let g = trees_today(&data_dir.join(format!("direction_gbdt_{h}.json")), &f, h, &feats, &train, &y, last)?;
        let x: Vec<f64> = feats.iter().map(|&j| f.cols[j][last]).collect();
        probs.push((GBDT_NAME, g.proba(&x)));
        let hs = h.to_string();
        for &(name, p) in &probs {
            let t = feas.at(&[hs.as_str(), name, "合計"]);
            let trade = t.at(&["交易", TRADE]);
            let mut m = J::obj();
            m.set("上漲機率", p);
            m.set("看法", if p > clim { "上漲的機會比平常高" } else { "下跌的機會比平常高" });
            m.set("預測準確度 P(AUC>0.5)", t.get("P(AUC>0.5)").clone());
            m.set("依預測進出場的可行機率", trade.get("可行機率").clone());
            m.set("依預測進出場的年化超額", trade.get("年化超額").clone());
            res.set(name, m);
        }
        lines.push(String::new());
        lines.push(format!("== 大盤 {h} 日（資料到 {}；歷史上漲比例 {}）", f.dates[last], py_pct(clim, 0, false)));
        for &(name, _) in &probs {
            let r = res.get(name);
            let fp = r.get("依預測進出場的可行機率").f64();
            let ex = r.get("依預測進出場的年化超額").f64();
            lines.push(format!(
                "  {name}：上漲 {}、下跌 {}（{}）｜歷史上依它進出場的可行機率 {}、年化超額 {}",
                py_pct(r.get("上漲機率").f64().unwrap_or(f64::NAN), 0, false),
                py_pct(1.0 - r.get("上漲機率").f64().unwrap_or(f64::NAN), 0, false),
                r.get("看法").str().unwrap_or(""),
                fp.map_or("-".to_string(), |v| py_pct(v, 0, false)),
                ex.map_or("-".to_string(), |v| py_pct(v, 1, true)),
            ));
        }
        res_all.set(&hs, res);
    }
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, py_dumps(&res_all, Some(1))).with_context(|| format!("寫不了 {}", tmp.display()))?;
    std::fs::rename(&tmp, out)?;
    Ok((res_all, lines))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_like_numpy_ma() {
        assert_eq!(ma_median(vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(ma_median(vec![4.0, 1.0, 2.0, 3.0]), 2.5);
        assert_eq!(ma_median(vec![0.1, 0.2]), (0.1 + 0.2) / 2.0);
    }
}

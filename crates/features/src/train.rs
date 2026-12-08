//! 風險模型訓練（取代 `ml/risk_train.py`，日常使用不再需要 Python）。
//!
//! 與 Python 版完全相同的資料準備與模型：
//! - 大盤波動：log(未來 20 日波動) 對 log 20／60 日波動、log VIX、20 日振幅的最小平方法。
//! - 大盤極端行情（P(10 日 < −5%)、P(10 日 > +3%)）：中位數補值 → 標準化 → L2 邏輯迴歸（C = 0.1）。
//!   風險狀態門檻：逐年 walk-forward（2010 起、間隔 25 個交易日）的大跌機率 70%、90% 分位。
//! - 個股波動：log(未來 20 日波動) 對 3 個 log 波動與 7 個原始特徵的最小平方法。
//! - 個股極端漲跌：同樣的設計矩陣（不標準化）的 L2 邏輯迴歸（C = 0.1）。
//!
//! 一致性：`ml/train_parity.py` 以 scikit-learn 重新擬合並比對係數與預測。
//! 最小平方法為精確解；邏輯迴歸以牛頓法解到收斂，scikit-learn（lbfgs、tol 1e-4）會有很小的差距。

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};
use fincial_core::StockPanelRow;

use crate::risk::{ModelSpec, Term};

/// 大盤資料的起始日（與 `ml/market_model.py` 的 START 相同）。
pub const MARKET_START: NaiveDate = NaiveDate::from_ymd_opt(2006, 2, 8).unwrap();
/// 個股面板的起始日（與 `ml/stock_model.py` 的 START 相同）。
pub const STOCK_START: NaiveDate = NaiveDate::from_ymd_opt(2012, 7, 1).unwrap();
pub const FAMILY: &str = "risk-v1";

pub const VOL_FEATURES: [&str; 5] = ["twii_vol_20", "twii_vol_60", "twii_range_20", "vix", "twii_drawdown_250"];
const MARKET_VOL_TERMS: [(&str, bool); 4] = [("twii_vol_20", true), ("twii_vol_60", true), ("vix", true), ("twii_range_20", false)];
pub const STOCK_LOG: [&str; 3] = ["vol_20", "vol_60", "idio_vol_60"];
pub const STOCK_RAW: [&str; 7] = ["max_ret_20", "margin_util", "short_margin_ratio", "log_turnover_60", "beta_60", "is_loss", "high_250_gap"];
/// 個股面板需要讀取的欄位：特徵 + 1 日報酬 + 20 日超額報酬。
pub fn stock_columns() -> Vec<&'static str> {
    STOCK_LOG.iter().chain(STOCK_RAW.iter()).copied().chain(["fwd_ret_1", "excess_20"]).collect()
}

const TARGET_VOL: f64 = 0.15;
const MAX_EXPOSURE: f64 = 1.0;
const C: f64 = 0.1;
const WINDOW: usize = 20;
const MARKET_GAP: usize = 25;
const STOCK_PURGE: i64 = 25;
const FIRST_STATE_YEAR: i32 = 2010;
const EXTREME_Q: f64 = 0.9;
const LOG_CLIP: f64 = 1e-4;

// ---------------------------------------------------------------- 統計

/// 中位數（略過缺值；偶數個取中間兩個的平均，與 pandas 相同）。
pub fn median(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let mut v: Vec<f64> = values.flatten().filter(|x| x.is_finite()).collect();
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

/// 線性內插的分位數（pandas／numpy 預設），`v` 不可有缺值。
pub fn quantile(v: &[f64], q: f64) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let pos = q * (s.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(s.len() - 1);
    s[lo] + (pos - lo as f64) * (s[hi] - s[lo])
}

fn std_ddof1(v: &[f64]) -> f64 {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

// ---------------------------------------------------------------- 線性代數

/// 有截距的最小平方法：先中心化，再以 Householder QR 求解（與 scikit-learn LinearRegression 相同的解）。
/// `x[j]` 是第 j 個特徵（欄），回傳 (截距, 係數)。
#[allow(clippy::needless_range_loop)] // 矩陣運算以索引表示較清楚
pub fn ols(x: &[Vec<f64>], y: &[f64]) -> (f64, Vec<f64>) {
    let n = y.len();
    let p = x.len();
    assert!(x.iter().all(|c| c.len() == n) && n > p);
    let means: Vec<f64> = x.iter().map(|c| c.iter().sum::<f64>() / n as f64).collect();
    let ym = y.iter().sum::<f64>() / n as f64;
    let mut a: Vec<Vec<f64>> = x.iter().zip(&means).map(|(c, m)| c.iter().map(|v| v - m).collect()).collect();
    let mut b: Vec<f64> = y.iter().map(|v| v - ym).collect();
    // Householder：逐欄把對角線以下消成 0，同時套用到 b
    for k in 0..p {
        let norm = a[k][k..].iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm == 0.0 {
            continue;
        }
        let alpha = if a[k][k] > 0.0 { -norm } else { norm };
        let mut v: Vec<f64> = a[k][k..].to_vec();
        v[0] -= alpha;
        let vnorm2: f64 = v.iter().map(|t| t * t).sum();
        if vnorm2 == 0.0 {
            continue;
        }
        let apply = |col: &mut [f64]| {
            let dot: f64 = col.iter().zip(&v).map(|(c, t)| c * t).sum();
            let f = 2.0 * dot / vnorm2;
            for (c, t) in col.iter_mut().zip(&v) {
                *c -= f * t;
            }
        };
        for col in a.iter_mut().skip(k) {
            apply(&mut col[k..]);
        }
        apply(&mut b[k..]);
    }
    // 回代：R w = Qᵀb
    let mut w = vec![0.0; p];
    for i in (0..p).rev() {
        let s: f64 = (i + 1..p).map(|j| a[j][i] * w[j]).sum();
        w[i] = (b[i] - s) / a[i][i];
    }
    let intercept = ym - means.iter().zip(&w).map(|(m, c)| m * c).sum::<f64>();
    (intercept, w)
}

/// 對稱正定矩陣的 Cholesky 解 A z = r。
#[allow(clippy::needless_range_loop)] // 矩陣運算以索引表示較清楚
fn cholesky_solve(a: &[Vec<f64>], r: &[f64]) -> Option<Vec<f64>> {
    let n = r.len();
    let mut l = vec![vec![0.0; n]; n];
    for i in 0..n {
        for j in 0..=i {
            let s: f64 = (0..j).map(|k| l[i][k] * l[j][k]).sum();
            if i == j {
                let d = a[i][i] - s;
                if d <= 0.0 {
                    return None;
                }
                l[i][i] = d.sqrt();
            } else {
                l[i][j] = (a[i][j] - s) / l[j][j];
            }
        }
    }
    let mut z = vec![0.0; n];
    for i in 0..n {
        z[i] = (r[i] - (0..i).map(|k| l[i][k] * z[k]).sum::<f64>()) / l[i][i];
    }
    for i in (0..n).rev() {
        z[i] = (z[i] - (i + 1..n).map(|k| l[k][i] * z[k]).sum::<f64>()) / l[i][i];
    }
    Some(z)
}

fn log1p_exp(z: f64) -> f64 {
    if z > 0.0 { z + (-z).exp().ln_1p() } else { z.exp().ln_1p() }
}

pub(crate) fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { let e = z.exp(); e / (1.0 + e) }
}

/// L2 邏輯迴歸：最小化 C Σ logloss + ½‖w‖²（截距不懲罰；與 scikit-learn 的目標函數相同）。
/// 以牛頓法加回溯線搜尋求解。`x[j]` 是第 j 個特徵（欄），`y` 為 0／1。
#[allow(clippy::needless_range_loop)] // 矩陣運算以索引表示較清楚
pub fn logistic_l2(x: &[Vec<f64>], y: &[f64], c: f64) -> (f64, Vec<f64>) {
    let n = y.len();
    let p = x.len();
    assert!(x.iter().all(|col| col.len() == n));
    let objective = |b: f64, w: &[f64]| -> f64 {
        let loss: f64 = (0..n)
            .map(|i| {
                let z = b + (0..p).map(|j| w[j] * x[j][i]).sum::<f64>();
                log1p_exp(z) - y[i] * z
            })
            .sum();
        c * loss + 0.5 * w.iter().map(|v| v * v).sum::<f64>()
    };
    // 參數順序：[截距, w_1 … w_p]
    let mut beta = vec![0.0; p + 1];
    let mut f = objective(0.0, &beta[1..]);
    for _ in 0..100 {
        let mut grad = vec![0.0; p + 1];
        let mut hess = vec![vec![0.0; p + 1]; p + 1];
        for i in 0..n {
            let z = beta[0] + (0..p).map(|j| beta[j + 1] * x[j][i]).sum::<f64>();
            let pr = sigmoid(z);
            let r = pr - y[i];
            let wgt = pr * (1.0 - pr);
            let xi = |j: usize| if j == 0 { 1.0 } else { x[j - 1][i] };
            for a in 0..=p {
                let xa = xi(a);
                grad[a] += c * r * xa;
                for bb in 0..=a {
                    hess[a][bb] += c * wgt * xa * xi(bb);
                }
            }
        }
        for a in 1..=p {
            grad[a] += beta[a];
            hess[a][a] += 1.0;
        }
        for a in 0..=p {
            for bb in a + 1..=p {
                hess[a][bb] = hess[bb][a];
            }
        }
        let step = cholesky_solve(&hess, &grad).expect("邏輯迴歸的 Hessian 不是正定");
        // 回溯線搜尋：確保目標函數下降
        let mut t = 1.0;
        let (mut next, mut fnext);
        loop {
            next = beta.iter().zip(&step).map(|(b, s)| b - t * s).collect::<Vec<_>>();
            fnext = objective(next[0], &next[1..]);
            if fnext <= f || t < 1e-10 {
                break;
            }
            t *= 0.5;
        }
        let change = step.iter().map(|s| (t * s).abs()).fold(0.0, f64::max);
        beta = next;
        let converged = (f - fnext).abs() <= 1e-15 * f.abs().max(1.0) || change < 1e-12;
        f = fnext;
        if converged {
            break;
        }
    }
    (beta[0], beta[1..].to_vec())
}

// ---------------------------------------------------------------- 規格

fn term(feature: &str, coef: f64, impute: f64, log: bool, clip_min: Option<f64>, standardize: Option<(f64, f64)>) -> Term {
    Term {
        feature: feature.into(),
        coef,
        impute,
        transform: if log { "log" } else { "raw" }.into(),
        clip_min,
        mean: standardize.map(|s| s.0),
        scale: standardize.map(|s| s.1),
    }
}

fn spec(kind: &str, intercept: f64, terms: Vec<Term>, extra: &[(&str, f64)]) -> ModelSpec {
    ModelSpec { kind: kind.into(), intercept, terms, extra: extra.iter().map(|(k, v)| (k.to_string(), *v)).collect() }
}

// ---------------------------------------------------------------- 大盤

/// 大盤訓練資料：每列一個交易日（`MARKET_START` 以後、有特徵的日期，依日期排序）。
#[derive(Debug, Clone, Default)]
pub struct MarketData {
    pub dates: Vec<NaiveDate>,
    /// 特徵名稱 → 每日的值
    pub features: HashMap<String, Vec<Option<f64>>>,
    /// 未來 10 日報酬
    pub fwd_10: Vec<Option<f64>>,
    /// t 收盤到 t+1 收盤的報酬
    pub ret_next: Vec<Option<f64>>,
}

impl MarketData {
    fn col(&self, name: &str) -> &[Option<f64>] {
        self.features.get(name).map_or(&[], Vec::as_slice)
    }

    /// 未來 20 日已實現波動（年化）：t+1 … t+20 的日報酬都要有值。
    pub fn future_vol(&self) -> Vec<Option<f64>> {
        (0..self.dates.len())
            .map(|i| {
                let w: Option<Vec<f64>> = self.ret_next.get(i..i + WINDOW)?.iter().copied().collect();
                w.map(|w| std_ddof1(&w) * 252f64.sqrt())
            })
            .collect()
    }
}

/// 極端行情的補值 → 標準化 → 邏輯迴歸，在 `rows` 上擬合。回傳 (補值, 平均, 標準差, 截距, 係數)。
struct TailFit {
    impute: Vec<f64>,
    mean: Vec<f64>,
    scale: Vec<f64>,
    intercept: f64,
    coef: Vec<f64>,
}

impl TailFit {
    fn fit(m: &MarketData, rows: &[usize], event: impl Fn(f64) -> bool) -> Self {
        let rows: Vec<usize> = rows.iter().copied().filter(|&i| m.fwd_10[i].is_some()).collect();
        let impute: Vec<f64> = VOL_FEATURES.iter().map(|f| median(rows.iter().map(|&i| m.col(f)[i])).unwrap_or(0.0)).collect();
        let raw: Vec<Vec<f64>> = VOL_FEATURES
            .iter()
            .zip(&impute)
            .map(|(f, imp)| rows.iter().map(|&i| m.col(f)[i].filter(|v| v.is_finite()).unwrap_or(*imp)).collect())
            .collect();
        let mean: Vec<f64> = raw.iter().map(|c| c.iter().sum::<f64>() / c.len() as f64).collect();
        let scale: Vec<f64> = raw
            .iter()
            .zip(&mean)
            .map(|(c, mu)| {
                let s = (c.iter().map(|v| (v - mu).powi(2)).sum::<f64>() / c.len() as f64).sqrt();
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let x: Vec<Vec<f64>> = raw.iter().zip(&mean).zip(&scale).map(|((c, mu), s)| c.iter().map(|v| (v - mu) / s).collect()).collect();
        let y: Vec<f64> = rows.iter().map(|&i| if event(m.fwd_10[i].expect("已篩選")) { 1.0 } else { 0.0 }).collect();
        let (intercept, coef) = logistic_l2(&x, &y, C);
        Self { impute, mean, scale, intercept, coef }
    }

    fn spec(&self, extra: &[(&str, f64)]) -> ModelSpec {
        let terms = VOL_FEATURES
            .iter()
            .enumerate()
            .map(|(j, f)| term(f, self.coef[j], self.impute[j], false, None, Some((self.mean[j], self.scale[j]))))
            .collect();
        spec("logistic", self.intercept, terms, extra)
    }

    fn predict(&self, m: &MarketData, i: usize) -> f64 {
        let z: f64 = VOL_FEATURES
            .iter()
            .enumerate()
            .map(|(j, f)| self.coef[j] * (m.col(f)[i].filter(|v| v.is_finite()).unwrap_or(self.impute[j]) - self.mean[j]) / self.scale[j])
            .sum();
        sigmoid(self.intercept + z)
    }
}

fn is_down(r: f64) -> bool {
    r < -0.05
}
fn is_up(r: f64) -> bool {
    r > 0.03
}

/// 大盤的三個模型（market_vol、market_p_down、market_p_up）。
pub fn market_models(m: &MarketData) -> Result<Vec<(String, ModelSpec)>, String> {
    let n = m.dates.len();
    if n < 500 {
        return Err(format!("大盤資料只有 {n} 天，不足以訓練"));
    }
    for f in VOL_FEATURES {
        if !m.features.contains_key(f) {
            return Err(format!("缺少大盤特徵 {f}，請先執行 fincial market-features"));
        }
    }

    // 波動：補值用全部資料的中位數；訓練列需要未來波動與 5 個特徵都有值
    let fv = m.future_vol();
    let med: HashMap<&str, f64> = VOL_FEATURES.iter().map(|f| (*f, median(m.col(f).iter().copied()).unwrap_or(0.0))).collect();
    let rows: Vec<usize> = (0..n).filter(|&i| fv[i].is_some() && VOL_FEATURES.iter().all(|f| m.col(f)[i].is_some_and(f64::is_finite))).collect();
    let x: Vec<Vec<f64>> = MARKET_VOL_TERMS
        .iter()
        .map(|(f, log)| rows.iter().map(|&i| m.col(f)[i].expect("已篩選")).map(|v| if *log { v.ln() } else { v }).collect())
        .collect();
    let y: Vec<f64> = rows.iter().map(|&i| fv[i].expect("已篩選").ln()).collect();
    let (b, w) = ols(&x, &y);
    let vol_terms = MARKET_VOL_TERMS.iter().zip(&w).map(|((f, log), c)| term(f, *c, med[f], *log, None, None)).collect();
    let market_vol = spec("linear_log", b, vol_terms, &[("target_vol", TARGET_VOL), ("max_exposure", MAX_EXPOSURE)]);

    let all: Vec<usize> = (0..n).collect();
    let down = TailFit::fit(m, &all, is_down);
    let up = TailFit::fit(m, &all, is_up);

    // 風險狀態門檻：逐年 walk-forward 的大跌機率分位
    let mut history = Vec::new();
    let mut years: Vec<i32> = m.dates.iter().map(|d| d.year()).filter(|y| *y >= FIRST_STATE_YEAR).collect();
    years.dedup();
    for y in years {
        let test: Vec<usize> = (0..n).filter(|&i| m.dates[i].year() == y).collect();
        let train: Vec<usize> = (0..test[0].saturating_sub(MARKET_GAP)).collect();
        let fit = TailFit::fit(m, &train, is_down);
        history.extend(test.iter().map(|&i| fit.predict(m, i)));
    }
    let q70 = quantile(&history, 0.7);
    let q90 = quantile(&history, 0.9);

    Ok(vec![
        ("market_vol".into(), market_vol),
        ("market_p_down".into(), down.spec(&[("state_q70", q70), ("state_q90", q90)])),
        ("market_p_up".into(), up.spec(&[])),
    ])
}

// ---------------------------------------------------------------- 個股

/// 個股的已實現結果（與面板列一一對應）。
#[derive(Debug, Clone)]
pub struct StockOutcomes {
    /// 交易日序號（面板日期的 dense rank）
    pub day: Vec<i64>,
    /// 未來 20 日已實現波動：同一檔、連續 20 個成員交易日的 1 日報酬
    pub future_vol: Vec<Option<f64>>,
    /// |20 日超額報酬| 是否落在當天前 10%（1／0）
    pub extreme: Vec<Option<f64>>,
}

/// 由個股面板（依日期、代號排序；欄位依 `stock_columns()`）計算每列的已實現結果。
pub fn stock_outcomes(rows: &[StockPanelRow]) -> StockOutcomes {
    let cols = stock_columns();
    let idx = |name: &str| cols.iter().position(|c| *c == name).expect("固定欄位");
    let (i_ret1, i_exc) = (idx("fwd_ret_1"), idx("excess_20"));
    let n = rows.len();
    let mut day = vec![0i64; n];
    for i in 1..n {
        day[i] = day[i - 1] + i64::from(rows[i].date != rows[i - 1].date);
    }

    let mut by_stock: HashMap<&str, Vec<usize>> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_stock.entry(r.stock_id.as_str()).or_default().push(i);
    }
    let mut future_vol: Vec<Option<f64>> = vec![None; n];
    for list in by_stock.values() {
        for j in 0..list.len() {
            let Some(end) = list.get(j + WINDOW - 1) else { break };
            if day[*end] - day[list[j]] != (WINDOW - 1) as i64 {
                continue;
            }
            let w: Option<Vec<f64>> = list[j..j + WINDOW].iter().map(|&k| rows[k].values[i_ret1]).collect();
            future_vol[list[j]] = w.map(|w| std_ddof1(&w) * 252f64.sqrt());
        }
    }

    let mut extreme: Vec<Option<f64>> = vec![None; n];
    let mut start = 0;
    while start < n {
        let mut end = start;
        while end < n && rows[end].date == rows[start].date {
            end += 1;
        }
        let abs: Vec<f64> = (start..end).filter_map(|i| rows[i].values[i_exc]).map(f64::abs).collect();
        if !abs.is_empty() {
            let cut = quantile(&abs, EXTREME_Q);
            for i in start..end {
                extreme[i] = rows[i].values[i_exc].map(|v| if v.abs() >= cut { 1.0 } else { 0.0 });
            }
        }
        start = end;
    }
    StockOutcomes { day, future_vol, extreme }
}

/// 個股的兩個模型（stock_vol、stock_extreme）。`rows` 依日期、代號排序，欄位依 `stock_columns()`。
/// 回傳 (最新日期, 模型)。
pub fn stock_models(rows: &[StockPanelRow]) -> Result<(NaiveDate, Vec<(String, ModelSpec)>), String> {
    let cols = stock_columns();
    let idx = |name: &str| cols.iter().position(|c| *c == name).expect("固定欄位");
    let n = rows.len();
    if n == 0 {
        return Err("沒有個股面板".into());
    }
    let StockOutcomes { day, future_vol, extreme } = stock_outcomes(rows);

    let last = rows[n - 1].date;
    let today_day = day[n - 1];
    let train: Vec<usize> = (0..n).filter(|&i| day[i] < today_day - STOCK_PURGE).collect();
    let feats: Vec<(&str, bool)> = STOCK_LOG.iter().map(|f| (*f, true)).chain(STOCK_RAW.iter().map(|f| (*f, false))).collect();
    let med: Vec<f64> = feats.iter().map(|(f, _)| median(train.iter().map(|&i| rows[i].values[idx(f)])).unwrap_or(0.0)).collect();
    let design = |rows_used: &[usize]| -> Vec<Vec<f64>> {
        feats
            .iter()
            .enumerate()
            .map(|(j, (f, log))| {
                let k = idx(f);
                rows_used
                    .iter()
                    .map(|&i| {
                        let v = rows[i].values[k].filter(|v| v.is_finite()).unwrap_or(med[j]);
                        if *log { v.max(LOG_CLIP).ln() } else { v }
                    })
                    .collect()
            })
            .collect()
    };
    let make_terms = |coef: &[f64]| -> Vec<Term> {
        feats.iter().enumerate().map(|(j, (f, log))| term(f, coef[j], med[j], *log, log.then_some(LOG_CLIP), None)).collect()
    };

    let tv: Vec<usize> = train.iter().copied().filter(|&i| future_vol[i].is_some()).collect();
    let y: Vec<f64> = tv.iter().map(|&i| future_vol[i].expect("已篩選").ln()).collect();
    let (b, w) = ols(&design(&tv), &y);
    let stock_vol = spec("linear_log", b, make_terms(&w), &[]);

    let te: Vec<usize> = train.iter().copied().filter(|&i| extreme[i].is_some()).collect();
    let y: Vec<f64> = te.iter().map(|&i| extreme[i].expect("已篩選")).collect();
    let (b, w) = logistic_l2(&design(&te), &y, C);
    let stock_extreme = spec("logistic", b, make_terms(&w), &[]);

    Ok((last, vec![("stock_vol".into(), stock_vol), ("stock_extreme".into(), stock_extreme)]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ols_recovers_exact_coefficients() {
        let x1: Vec<f64> = (0..50).map(|i| i as f64).collect();
        let x2: Vec<f64> = (0..50).map(|i| ((i * 7) % 11) as f64).collect();
        let y: Vec<f64> = x1.iter().zip(&x2).map(|(a, b)| 1.5 + 2.0 * a - 0.5 * b).collect();
        let (b, w) = ols(&[x1, x2], &y);
        assert!((b - 1.5).abs() < 1e-10 && (w[0] - 2.0).abs() < 1e-12 && (w[1] + 0.5).abs() < 1e-12, "{b} {w:?}");
    }

    #[test]
    fn logistic_gradient_is_zero_at_solution() {
        // 可分但有 L2 懲罰：解存在；在解上梯度應為 0
        let x: Vec<f64> = (0..200).map(|i| (i as f64 - 100.0) / 30.0).collect();
        let y: Vec<f64> = x.iter().enumerate().map(|(i, v)| if *v + if i % 7 == 0 { 2.0 } else { 0.0 } > 0.3 { 1.0 } else { 0.0 }).collect();
        let (b, w) = logistic_l2(std::slice::from_ref(&x), &y, 0.1);
        let (mut gb, mut gw) = (0.0, w[0]);
        for i in 0..x.len() {
            let r = sigmoid(b + w[0] * x[i]) - y[i];
            gb += 0.1 * r;
            gw += 0.1 * r * x[i];
        }
        assert!(gb.abs() < 1e-10 && gw.abs() < 1e-10, "{gb} {gw}");
    }

    #[test]
    fn median_and_quantile_match_pandas() {
        assert_eq!(median([Some(3.0), None, Some(1.0), Some(2.0), Some(10.0)].into_iter()), Some(2.5));
        assert_eq!(median([None, None].into_iter()), None);
        // pandas：Series([1, 2, 3, 4]).quantile(0.9) = 3.7
        assert!((quantile(&[4.0, 1.0, 3.0, 2.0], 0.9) - 3.7).abs() < 1e-12);
    }

    #[test]
    fn market_future_vol_needs_full_window() {
        let mut m = MarketData { dates: vec![NaiveDate::from_ymd_opt(2020, 1, 1).unwrap(); 25], ..Default::default() };
        m.ret_next = (0..25).map(|i| if i == 22 { None } else { Some(((i % 3) as f64 - 1.0) / 100.0) }).collect();
        let fv = m.future_vol();
        assert!(fv[0].is_some() && fv[2].is_some());
        assert!(fv[3].is_none(), "視窗包含缺值");
        assert!(fv[6].is_none(), "視窗超出資料範圍");
    }
}

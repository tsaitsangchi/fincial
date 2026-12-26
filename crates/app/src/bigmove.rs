//! 大盤兩週（10 個交易日）後「跌超過 5%」「漲超過 5%」的機會：大跌預警、大漲預警。
//!
//! 大跌：docs/preregistration/big_down_model.md（2026-12-01，原本是 `ml/big_down.py`）。
//! 大漲：docs/preregistration/big_up5_model.md（2026-12-24 使用者：「有大跌預警，就要有大漲預警」），同樣的線索、同樣的算法、
//! 同樣的考法，只把要猜的事反過來。每月重訓一次；每晚的機會由 `paper/direction.rs` 拿存下來的係數算。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use rusqlite::{Connection, OpenFlags};

use crate::dirtoday::{self, Frame};
use crate::stockturn::json::{J, jo, py_dumps, py_pct};
use crate::stockturn::nprng::{Pcg64, boot_p};
use crate::stockturn::pd;

const FEATS: [&str; 12] = [
    "twii_vol_20", "twii_vol_ratio", "twii_drawdown_250", "twii_gap_ma200", "foreign_net_20", "opt_pc_oi", "opt_pc_volume_5", "fut_basis", "vix",
    "vix_chg_5", "sox_ret_20", "usd_twd_chg_20",
];
/// 幾個交易日後、漲跌多少、邏輯迴歸的 C、第一個考的年份、幾天重訓一次、可行機率要多少才寫出機會
const H: usize = 10;
const MOVE: f64 = 0.05;
const C: f64 = 0.1;
const FIRST_YEAR: i32 = 2012;
const RETRAIN_DAYS: i64 = 30;
const PASS: f64 = 0.8;
const HISTORY: &str = "model_history.json";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    Down,
    Up,
}

impl Side {
    /// 存模型的檔名
    pub fn file(self) -> &'static str {
        match self {
            Side::Down => "big_down_model.json",
            Side::Up => "big_up_model.json",
        }
    }

    pub fn word(self) -> &'static str {
        match self {
            Side::Down => "大跌",
            Side::Up => "大漲",
        }
    }

    /// 預測對帳的種類
    pub fn kind(self) -> &'static str {
        match self {
            Side::Down => "大盤 10 日大跌 < −5%",
            Side::Up => "大盤 10 日大漲 > 5%",
        }
    }

    /// 兩週後的漲跌算不算（剛好 5% 不算）
    pub fn hit(self, r: f64) -> bool {
        match self {
            Side::Down => r < -MOVE,
            Side::Up => r > MOVE,
        }
    }
}

/// 一次訓練：平均、標準差、係數、截距
struct Fit {
    mean: Vec<f64>,
    std: Vec<f64>,
    coef: Vec<f64>,
    b: f64,
}

/// 沿用前一天（`ffill`），前面沒有的用 `fill`
fn filled(col: &[f64], rows: &[usize], fill: f64) -> Vec<f64> {
    let mut last = f64::NAN;
    rows.iter()
        .map(|&i| {
            if !col[i].is_nan() {
                last = col[i];
            }
            if last.is_nan() { fill } else { last }
        })
        .collect()
}

fn fit(cols: &[&[f64]], train: &[usize], y: &[f64]) -> Fit {
    let n = train.len() as f64;
    let (mut mean, mut std, mut z) = (Vec::new(), Vec::new(), Vec::new());
    for col in cols {
        let mut known: Vec<f64> = train.iter().map(|&i| col[i]).filter(|v| !v.is_nan()).collect();
        let x = filled(col, train, pd::np_median(&mut known));
        let m = pd::np_mean(&x);
        let sd = (x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
        let sd = if sd == 0.0 { 1.0 } else { sd };
        z.push(x.iter().map(|v| (v - m) / sd).collect::<Vec<f64>>());
        mean.push(m);
        std.push(sd);
    }
    let yy: Vec<f64> = train.iter().map(|&i| y[i]).collect();
    let (b, coef) = fincial_features::train::logistic_l2(&z, &yy, C);
    Fit { mean, std, coef, b }
}

impl Fit {
    fn predict(&self, cols: &[&[f64]], rows: &[usize]) -> Vec<f64> {
        let x: Vec<Vec<f64>> = cols.iter().zip(&self.mean).map(|(c, m)| filled(c, rows, *m)).collect();
        (0..rows.len())
            .map(|k| {
                let dot: f64 = (0..cols.len()).map(|j| (x[j][k] - self.mean[j]) / self.std[j] * self.coef[j]).sum();
                1.0 / (1.0 + (-(dot + self.b)).exp())
            })
            .collect()
    }
}

/// 檢驗用的一天：預測、訓練期間的比例、有沒有發生、以前風險模型的機會
struct Day {
    p: f64,
    base: f64,
    y: f64,
    old: Option<f64>,
}

fn brier(d: &[&Day], p: impl Fn(&Day) -> f64) -> f64 {
    pd::np_mean(&d.iter().map(|x| (p(x) - x.y).powi(2)).collect::<Vec<_>>())
}

/// 和 `reference` 比：兩邊的 Brier、模型比較準的可行機率（拔靴 2,000 次）
fn versus(d: &[&Day], name: &str, reference: impl Fn(&Day) -> f64, rng: &mut Pcg64) -> J {
    let diff: Vec<f64> = d.iter().map(|x| (reference(x) - x.y).powi(2) - (x.p - x.y).powi(2)).collect();
    let mut out = jo! {"Brier 模型" => brier(d, |x| x.p)};
    out.set(name, brier(d, &reference));
    out.set("可行機率", boot_p(&diff, rng));
    out
}

/// 照預測分五組（pandas 的 qcut）：每組平均預測、實際發生的比例、幾期
fn calibration(d: &[&Day]) -> J {
    let mut p: Vec<f64> = d.iter().map(|x| x.p).collect();
    let mut edges: Vec<f64> = (0..=5).map(|k| pd::np_quantile(&mut p, f64::from(k) / 5.0)).collect();
    edges.dedup();
    let bin = |v: f64| edges.iter().filter(|e| **e < v).count().saturating_sub(1);
    let rows: Vec<J> = (0..edges.len().saturating_sub(1))
        .filter_map(|k| {
            let g: Vec<&&Day> = d.iter().filter(|x| bin(x.p) == k).collect();
            let mean = |f: &dyn Fn(&Day) -> f64| pd::np_mean(&g.iter().map(|x| f(x)).collect::<Vec<_>>());
            (!g.is_empty()).then(|| J::Arr(vec![mean(&|x| x.p).into(), mean(&|x| x.y).into(), (g.len() as i64).into()]))
        })
        .collect();
    J::Arr(rows)
}

fn labels(con: &Connection, f: &Frame, side: Side) -> Result<Vec<f64>> {
    let mut st = con.prepare("SELECT date, fwd_return FROM labels WHERE label_set = 'market' AND horizon = ?1")?;
    let map: HashMap<String, Option<f64>> =
        st.query_map([H as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))?.collect::<rusqlite::Result<_>>()?;
    ensure!(!map.is_empty(), "沒有 {H} 日標籤，請執行：fincial market-features --horizons {H}");
    Ok(f.dates.iter().map(|d| map.get(d).copied().flatten().filter(|r| !r.is_nan()).map_or(f64::NAN, |r| f64::from(u8::from(side.hit(r))))).collect())
}

/// 逐年考試裡的一天：說的機會、平常的比例、後來有沒有發生
pub struct Said {
    pub date: NaiveDate,
    pub p: f64,
    pub base: f64,
    pub y: f64,
}

/// `from` 年起，每年只用以前的資料重新訓練，那一年每天說的機會（考新線索時當起點用）
pub fn walk_forward(db: &Path, side: Side, from: i32) -> Result<Vec<Said>> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let f = dirtoday::load(&con)?;
    let cols = columns(&f)?;
    let y = labels(&con, &f, side)?;
    let year = |i: usize| f.dates[i][..4].parse::<i32>().unwrap_or(0);
    let mut out = Vec::new();
    for t in from..=year(f.dates.len() - 1) {
        let test: Vec<usize> = (0..f.dates.len()).filter(|&i| year(i) == t).collect();
        let (m, base) = before(&f, &cols, &y, t)?;
        for (&i, p) in test.iter().zip(m.predict(&cols, &test)) {
            if !y[i].is_nan() {
                out.push(Said { date: f.dates[i].parse()?, p, base, y: y[i] });
            }
        }
    }
    Ok(out)
}

fn columns(f: &Frame) -> Result<Vec<&[f64]>> {
    FEATS.iter().map(|n| f.names.iter().position(|x| x == n).map(|j| f.cols[j].as_slice()).with_context(|| format!("大盤特徵沒有 {n}"))).collect()
}

/// 只用 `t` 年以前、結果在那年以前就知道的日子訓練；回傳模型和平常的比例
fn before(f: &Frame, cols: &[&[f64]], y: &[f64], t: i32) -> Result<(Fit, f64)> {
    let mut train: Vec<usize> = (0..y.len()).filter(|&i| !y[i].is_nan() && f.dates[i][..4].parse::<i32>().unwrap_or(0) < t).collect();
    // 扣掉最後 10 天：它們的答案會用到要考的那一年
    train.truncate(train.len().saturating_sub(H));
    ensure!(train.len() > 250, "{t} 年的資料不夠");
    let base = pd::np_mean(&train.iter().map(|&i| y[i]).collect::<Vec<_>>());
    Ok((fit(cols, &train, y), base))
}

/// 逐年檢驗、用全部資料訓練上線的模型
fn build(con: &Connection, side: Side, today: NaiveDate) -> Result<J> {
    let f = dirtoday::load(con)?;
    let cols = columns(&f)?;
    let y = labels(con, &f, side)?;
    let known: Vec<usize> = (0..y.len()).filter(|&i| !y[i].is_nan()).collect();
    let mut old: HashMap<String, f64> = HashMap::new();
    if side == Side::Down {
        let mut st = con.prepare("SELECT date, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'market' AND metric = 'p_down5_10'")?;
        old = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    }
    let year = |i: usize| f.dates[i][..4].parse::<i32>().unwrap_or(0);
    let last = year(f.dates.len() - 1);
    let mut days: Vec<Day> = Vec::new();
    for t in FIRST_YEAR..=last {
        let test: Vec<usize> = (0..f.dates.len()).filter(|&i| year(i) == t).collect();
        ensure!(!test.is_empty(), "{t} 年沒有資料");
        let (m, base) = before(&f, &cols, &y, t)?;
        for (&i, p) in test.iter().zip(m.predict(&cols, &test)) {
            if !y[i].is_nan() {
                days.push(Day { p, base, y: y[i], old: old.get(&f.dates[i]).copied() });
            }
        }
    }
    let t: Vec<&Day> = days.iter().step_by(H).collect();
    let word = side.word();
    let mut rng = Pcg64::new(0);
    let hits = t.iter().map(|d| d.y).sum::<f64>();
    let mut out = jo! {"期數" => t.len() as i64};
    out.set(&format!("{word}次數"), hits as i64);
    out.set(&format!("{word}比例"), pd::np_mean(&t.iter().map(|d| d.y).collect::<Vec<_>>()));
    let main = versus(&t, "Brier 比較", |d| d.base, &mut rng);
    let feasible = main.get("可行機率").f64().context("可行機率")?;
    out.set("vs 歷史頻率", main);
    out.set("vs 固定 5%", versus(&t, "Brier 比較", |_| 0.05, &mut rng));
    if side == Side::Down {
        let o: Vec<&Day> = t.iter().copied().filter(|d| d.old.is_some()).collect();
        let mut v = jo! {"期數" => o.len() as i64};
        v.update(versus(&o, "Brier 現有", |d| d.old.unwrap_or(f64::NAN), &mut rng));
        out.set("vs 現有風險模型（2015 起）", v);
    }
    out.set("校準", calibration(&t));
    let passed = feasible >= PASS;
    out.set("放上頁面", J::Bool(passed));
    // 上線的模型：全部已經知道結果的日子（扣掉最後 10 天）
    let mut train = known.clone();
    if train.len() > H {
        train.truncate(train.len() - H);
    }
    let m = fit(&cols, &train, &y);
    let all = pd::np_mean(&known.iter().map(|&i| y[i]).collect::<Vec<_>>());
    out.set(
        "上線模型",
        jo! {"features" => FEATS.iter().map(|s| J::from(*s)).collect::<Vec<J>>(), "coef" => m.coef.clone(), "intercept" => m.b,
             "mean" => m.mean.clone(), "std" => m.std.clone(), "base" => all},
    );
    let rows: Vec<usize> = (0..f.dates.len()).collect();
    let p = *m.predict(&cols, &rows).last().context("沒有資料")?;
    out.set("最新", jo! {"date" => f.dates.last().cloned().unwrap_or_default(), "p" => p});
    out.set("trained_on", today.to_string());
    Ok(out)
}

/// 模型檔不存在、沒有訓練日期，或已經超過 30 天
fn stale(path: &Path, today: NaiveDate) -> bool {
    let trained = J::read(path).ok().and_then(|j| j.get("trained_on").str().and_then(|d| d.parse::<NaiveDate>().ok()));
    trained.is_none_or(|d| (today - d).num_days() >= RETRAIN_DAYS)
}

/// 每次重訓記一筆（data/model_history.json，留最近 24 次；和 ml/model_history.py 同一個檔）
pub(crate) fn record_model(dir: &Path, name: &str, passed: bool, metrics: &[(&str, J)], today: NaiveDate) -> Result<()> {
    let path = dir.join(HISTORY);
    let mut h = if path.exists() { J::read(&path)? } else { J::obj() };
    let mut list: Vec<J> = h.get(name).arr().to_vec();
    let mut row = jo! {"date" => today.to_string(), "passed" => passed};
    metrics.iter().for_each(|(k, v)| row.set(k, v.clone()));
    list.push(row);
    let skip = list.len().saturating_sub(24);
    h.set(name, J::Arr(list.split_off(skip)));
    std::fs::write(&path, py_dumps(&h, Some(1)))?;
    Ok(())
}

fn record(dir: &Path, side: Side, m: &J, today: NaiveDate) -> Result<()> {
    let metrics = [("可行機率", m.at(&["vs 歷史頻率", "可行機率"]).clone()), ("期數", m.get("期數").clone()), ("最新", m.at(&["最新", "p"]).clone())];
    record_model(dir, &format!("大盤{}模型", side.word()), m.get("放上頁面").truthy(), &metrics, today)
}

/// 訓練並存檔（`if_stale`：30 天內訓練過的跳過）。回傳給人看的幾行
pub fn run(db: &Path, dir: &Path, sides: &[Side], today: NaiveDate, if_stale: bool) -> Result<Vec<String>> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let mut out = Vec::new();
    for &side in sides {
        let path = dir.join(side.file());
        if if_stale && !stale(&path, today) {
            out.push(format!("大盤{}模型在 {RETRAIN_DAYS} 天內訓練過，略過", side.word()));
            continue;
        }
        let m = build(&con, side, today)?;
        std::fs::write(&path, py_dumps(&m, Some(1)))?;
        record(dir, side, &m, today)?;
        let pct = |v: &J, n: usize| v.f64().map_or("—".into(), |x| py_pct(x, n, false));
        out.push(format!(
            "大盤{0}模型：{1} 年起不重疊 {2} 期，{0} {3} 次（{4}）；比歷史頻率準的可行機率 {5}（{6}），比固定 5% 準的 {7}",
            side.word(),
            FIRST_YEAR,
            m.get("期數").f64().unwrap_or(0.0),
            m.get(&format!("{}次數", side.word())).f64().unwrap_or(0.0),
            pct(m.get(&format!("{}比例", side.word())), 1),
            pct(m.at(&["vs 歷史頻率", "可行機率"]), 0),
            if m.get("放上頁面").truthy() { "通過，寫出機會" } else { "沒過，只寫平常的比例" },
            pct(m.at(&["vs 固定 5%", "可行機率"]), 0),
        ));
        let groups: Vec<String> = m.get("校準").arr().iter().map(|g| format!("{}→{}（{}）", pct(&g.arr()[0], 1), pct(&g.arr()[1], 1), g.arr()[2].f64().unwrap_or(0.0))).collect();
        out.push(format!("  校準（預測→實際，期數）：{}", groups.join("、")));
        out.push(format!("  最新 {}：{}", m.at(&["最新", "date"]).str().unwrap_or(""), pct(m.at(&["最新", "p"]), 1)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fills_with_the_day_before() {
        let c = [f64::NAN, 1.0, f64::NAN, 3.0, f64::NAN];
        assert_eq!(filled(&c, &[0, 1, 2, 3, 4], 9.0), [9.0, 1.0, 1.0, 3.0, 3.0]);
        assert_eq!(filled(&c, &[2, 3], 9.0), [9.0, 3.0], "只看傳進來的那幾天");
    }

    #[test]
    fn both_sides_mirror_each_other() {
        assert!(Side::Up.hit(0.051) && !Side::Up.hit(0.05) && !Side::Up.hit(-0.06));
        assert!(Side::Down.hit(-0.051) && !Side::Down.hit(-0.05) && !Side::Down.hit(0.06));
        // 線索和答案一起反過來，機會應該一樣
        let x: Vec<f64> = (0..400).map(|i| f64::from(i % 17) - 8.0).collect();
        let neg: Vec<f64> = x.iter().map(|v| -v).collect();
        let y: Vec<f64> = x.iter().enumerate().map(|(i, v)| f64::from(u8::from(v + f64::from(i as u32 % 5) > 5.0))).collect();
        let train: Vec<usize> = (0..300).collect();
        let (a, b) = (fit(&[&x], &train, &y), fit(&[&neg], &train, &y));
        let (p, q) = (a.predict(&[&x], &[350, 351]), b.predict(&[&neg], &[350, 351]));
        assert!((p[0] - q[0]).abs() < 1e-9 && (p[1] - q[1]).abs() < 1e-9);
    }

    #[test]
    fn groups_like_pandas_qcut() {
        let days: Vec<Day> = (0..10).map(|i| Day { p: f64::from(i) / 10.0, base: 0.1, y: f64::from(u8::from(i >= 8)), old: None }).collect();
        let g = calibration(&days.iter().collect::<Vec<_>>());
        assert_eq!(g.arr().len(), 5);
        let near = |k: usize, want: [f64; 3]| g.arr()[k].f64s().iter().zip(want).all(|(a, b)| (a - b).abs() < 1e-12);
        assert!(near(4, [0.85, 1.0, 2.0]) && near(0, [0.05, 0.0, 2.0]));
        assert_eq!(days[0].base, 0.1);
    }

    #[test]
    fn retrains_after_a_month() {
        let p = std::env::temp_dir().join(format!("fincial-bigmove-{}.json", std::process::id()));
        std::fs::write(&p, r#"{"trained_on": "2026-12-07"}"#).unwrap();
        let day = |m, d| NaiveDate::from_ymd_opt(2026, m, d).unwrap();
        assert!(!stale(&p, day(12, 24)) && stale(&p, NaiveDate::from_ymd_opt(2027, 1, 6).unwrap()));
        std::fs::remove_file(&p).unwrap();
        assert!(stale(&p, day(12, 24)));
    }
}

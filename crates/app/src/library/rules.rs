//! 規則檢驗（決策的關卡；docs/preregistration/reading_loop.md 第 4 節）：書裡找到的選股規則，
//! 先登記（寫下日期和條件）再用台股過去的資料檢驗一次，之後每晚只更新「上線以後」的成績。
//!
//! 方法和 2026-12-04 的書本規則檢驗一樣（ml/book_rules.py、stock_slow.simulate_monthly）：每月第一個交易日換股、
//! 挑到的股票等權重（少於 5 檔就持有全部 100 檔）、期間權重隨漲跌變動、買賣手續費 0.1425%、賣出證交稅 0.3%、
//! 開盤鎖漲停不能買、鎖跌停不能賣；和 100 檔等權重比，算淨超額。
//! 門檻：2015–2022 年化淨超額 ≥ 3%、8 年裡 ≥ 6 年是正的、夏普 ≥ 0.5；2023 年到登記前只描述；
//! 登記以後滿 63 個交易日、年化淨超額 ≥ 0 才算「上線也不差」。

use std::collections::{BTreeMap, HashMap};

use anyhow::Result;
use chrono::{Datelike, NaiveDate};
use fincial_storage::{PanelRow, SqliteStorage};
use serde::{Deserialize, Serialize};

use super::understand::{Op, RuleSpec, Unit, metric};

pub const FEE: f64 = 0.001425;
pub const TAX: f64 = 0.003;
pub const GATE_ANNUAL: f64 = 0.03;
pub const GATE_YEARS: usize = 6;
pub const GATE_SHARPE: f64 = 0.5;
pub const MIN_PICKS: usize = 5;
pub const LIVE_DAYS: usize = 63;
pub const VALID_FROM: (i32, u32, u32) = (2015, 1, 1);
pub const VALID_TO: (i32, u32, u32) = (2022, 12, 31);
pub const LATER_FROM: (i32, u32, u32) = (2023, 1, 1);

fn ymd(t: (i32, u32, u32)) -> NaiveDate {
    NaiveDate::from_ymd_opt(t.0, t.1, t.2).expect("固定的日期")
}

/// 一段期間的成績（相對 100 檔等權重的淨超額）
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Window {
    pub from: Option<NaiveDate>,
    pub to: Option<NaiveDate>,
    pub days: usize,
    /// 年化淨超額
    pub annual: f64,
    pub sharpe: f64,
    pub pos_years: usize,
    pub n_years: usize,
    pub max_dd: f64,
    pub years: BTreeMap<i32, f64>,
    /// 換股日平均挑到幾檔、幾個月挑不到 5 檔（改成持有全部）
    pub avg_picks: f64,
    pub months: usize,
    pub fallback_months: usize,
}

impl Window {
    pub fn passed(&self) -> bool {
        self.annual >= GATE_ANNUAL && self.pos_years >= GATE_YEARS && self.sharpe >= GATE_SHARPE
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Source {
    pub book: String,
    pub title: String,
    pub sentence: String,
}

/// 登記過的一條規則
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Registered {
    pub key: String,
    pub spec: RuleSpec,
    pub text: String,
    pub registered_on: NaiveDate,
    pub sources: Vec<Source>,
    /// 只跑一次（驗證期＋2023 到登記前）
    #[serde(default)]
    pub ran_on: Option<NaiveDate>,
    #[serde(default)]
    pub valid: Option<Window>,
    #[serde(default)]
    pub later: Option<Window>,
    #[serde(default)]
    pub passed: Option<bool>,
    /// 登記以後（每晚更新）
    #[serde(default)]
    pub live: Option<Window>,
}

impl Registered {
    /// 「上線也不差」：驗證期通過、登記以後滿 63 個交易日、年化淨超額 ≥ 0
    pub fn live_ok(&self) -> Option<bool> {
        let l = self.live.as_ref()?;
        (l.days >= LIVE_DAYS).then_some(l.annual >= 0.0)
    }

    /// 人話的結論
    pub fn verdict(&self) -> String {
        match (self.passed, self.live_ok()) {
            (None, _) => "已登記，還沒檢驗".into(),
            (Some(false), _) => "在台股過去的資料沒有通過".into(),
            (Some(true), None) => "過去的資料通過了，上線還不滿 63 個交易日，先不說有用".into(),
            (Some(true), Some(true)) => "過去的資料通過、上線也不差：在台股有用（仍是過去的結果，不保證以後）".into(),
            (Some(true), Some(false)) => "過去的資料通過，但上線以後變差了".into(),
        }
    }
}

/// 面板上要用的欄位（規則的指標＋報酬、鎖漲跌停）
pub fn needed_cols(specs: &[&RuleSpec]) -> Vec<&'static str> {
    let mut cols: Vec<&'static str> = vec!["fwd_ret_1", "entry_blocked_long", "entry_blocked_short"];
    for s in specs {
        for c in &s.conds {
            if let Some(m) = metric(&c.metric)
                && !cols.contains(&m.col)
            {
                cols.push(m.col);
            }
        }
    }
    cols
}

/// 讀進來的面板，依日期分好
pub struct Frame {
    pub cols: Vec<String>,
    pub rows: Vec<PanelRow>,
    /// 每天的（日期, 開始, 結束）
    pub days: Vec<(NaiveDate, usize, usize)>,
}

impl Frame {
    pub fn load(store: &SqliteStorage, cols: &[&str], from: NaiveDate) -> Result<Self> {
        let f = store.panel_frame(cols, from)?;
        Ok(Self::from_rows(f.cols, f.rows))
    }

    pub fn from_rows(cols: Vec<String>, rows: Vec<PanelRow>) -> Self {
        let mut days = Vec::new();
        let mut i = 0;
        while i < rows.len() {
            let d = rows[i].date;
            let mut j = i;
            while j < rows.len() && rows[j].date == d {
                j += 1;
            }
            days.push((d, i, j));
            i = j;
        }
        Self { cols, rows, days }
    }

    fn col(&self, name: &str) -> Option<usize> {
        self.cols.iter().position(|c| c == name)
    }

    pub fn last_date(&self) -> Option<NaiveDate> {
        self.days.last().map(|d| d.0)
    }
}

/// 百分位排名（和 pandas rank(pct=True) 一樣：同分取平均名次，除以有值的個數）；沒有值的是 NaN
fn pct_rank(x: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..x.len()).filter(|&i| x[i].is_finite()).collect();
    idx.sort_by(|&a, &b| x[a].total_cmp(&x[b]));
    let n = idx.len() as f64;
    let mut out = vec![f64::NAN; x.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && x[idx[j + 1]] == x[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            out[k] = avg / n;
        }
        i = j + 1;
    }
    out
}

/// 這天每檔股票符不符合規則（做多：符合的；避開：不符合的）
pub fn picks(spec: &RuleSpec, frame: &Frame, rows: &[PanelRow]) -> Vec<bool> {
    let mut ok = vec![true; rows.len()];
    for c in &spec.conds {
        let Some(m) = metric(&c.metric) else {
            ok.iter_mut().for_each(|v| *v = false);
            continue;
        };
        let Some(ci) = frame.col(m.col) else {
            ok.iter_mut().for_each(|v| *v = false);
            continue;
        };
        let v: Vec<f64> = rows.iter().map(|r| r.values[ci]).collect();
        let hit: Vec<bool> = match (m.unit, c.op) {
            (Unit::Inverse, Op::Lt) => v.iter().map(|&x| x > 0.0 && x > 1.0 / c.a).collect(),
            (Unit::Inverse, Op::Gt) => v.iter().map(|&x| x > 0.0 && x < 1.0 / c.a).collect(),
            (Unit::Inverse, Op::Between) => v.iter().map(|&x| x > 0.0 && 1.0 / x > c.a && 1.0 / x < c.b).collect(),
            (Unit::Inverse, Op::Low | Op::High) => {
                // 低本益比＝ep 高（只看賺錢的公司）
                let sign = if c.op == Op::Low { 1.0 } else { -1.0 };
                let y: Vec<f64> = v.iter().map(|&x| if x > 0.0 { sign * x } else { f64::NAN }).collect();
                pct_rank(&y).iter().map(|&p| p > 0.8).collect()
            }
            (_, Op::Low | Op::High) => {
                let sign = if c.op == Op::High { 1.0 } else { -1.0 };
                let y: Vec<f64> = v.iter().map(|&x| sign * x).collect();
                pct_rank(&y).iter().map(|&p| p > 0.8).collect()
            }
            (u, Op::Lt | Op::Gt | Op::Between) => {
                let scale = if u == Unit::Percent { 0.01 } else { 1.0 };
                let (a, b) = (c.a * scale, c.b * scale);
                v.iter()
                    .map(|&x| match c.op {
                        Op::Lt => x < a,
                        Op::Gt => x > a,
                        _ => x > a && x < b,
                    })
                    .collect()
            }
            (_, Op::Above) => v.iter().map(|&x| x > 0.0).collect(),
            (_, Op::Below) => v.iter().map(|&x| x < 0.0).collect(),
            (_, Op::NearHigh) => v.iter().map(|&x| x >= -0.02).collect(),
        };
        for (o, h) in ok.iter_mut().zip(hit) {
            *o = *o && h;
        }
    }
    if spec.avoid {
        ok.iter_mut().for_each(|v| *v = !*v);
    }
    ok
}

/// 照 2026-12-04 的方法模擬 `from`–`to`（含），回傳每天（日期, 淨超額）和換股日挑到的檔數
fn simulate(spec: &RuleSpec, frame: &Frame, from: NaiveDate, to: NaiveDate) -> (Vec<(NaiveDate, f64)>, Vec<usize>) {
    let (Some(fi), Some(bl), Some(bs)) = (frame.col("fwd_ret_1"), frame.col("entry_blocked_long"), frame.col("entry_blocked_short")) else {
        return (Vec::new(), Vec::new());
    };
    let mut nav = 1.0;
    // 照代號排（BTreeMap）：加總的順序固定，同樣的資料每次算出來一個位元都不差（2026-12-22；原本小數第 15 位以後每次不同）
    let mut pos: BTreeMap<String, f64> = BTreeMap::new();
    let mut month = None;
    let mut out = Vec::new();
    let mut n_picks = Vec::new();
    for &(date, a, b) in frame.days.iter().filter(|d| d.0 >= from && d.0 <= to) {
        let rows = &frame.rows[a..b];
        let at: HashMap<&str, usize> = rows.iter().enumerate().map(|(i, r)| (r.stock_id.as_str(), i)).collect();
        let mut cost = 0.0;
        if month != Some((date.year(), date.month())) {
            month = Some((date.year(), date.month()));
            let pk = picks(spec, frame, rows);
            let n = pk.iter().filter(|x| **x).count();
            n_picks.push(n);
            let chosen: Vec<usize> = if n >= MIN_PICKS { (0..rows.len()).filter(|&i| pk[i]).collect() } else { (0..rows.len()).collect() };
            let w = if chosen.is_empty() { 0.0 } else { nav / chosen.len() as f64 };
            let target: BTreeMap<&str, f64> = chosen.iter().map(|&i| (rows[i].stock_id.as_str(), w)).collect();
            let mut names: Vec<String> = pos.keys().cloned().collect();
            for k in target.keys() {
                if !pos.contains_key(*k) {
                    names.push((*k).to_string());
                }
            }
            let (mut buys, mut sells) = (0.0, 0.0);
            let mut next: BTreeMap<String, f64> = BTreeMap::new();
            for name in names {
                let prev = pos.get(&name).copied().unwrap_or(0.0);
                let mut new = target.get(name.as_str()).copied().unwrap_or(0.0);
                if let Some(&i) = at.get(name.as_str()) {
                    let up = rows[i].values[bl] == 1.0;
                    let down = rows[i].values[bs] == 1.0;
                    if (up && new > prev) || (down && new < prev) {
                        new = prev;
                    }
                }
                let d = new - prev;
                if d > 0.0 {
                    buys += d;
                } else {
                    sells -= d;
                }
                if new.abs() > 1e-12 {
                    next.insert(name, new);
                }
            }
            cost = buys * FEE + sells * (FEE + TAX);
            pos = next;
        }
        let mut pnl = 0.0;
        for (name, amt) in pos.iter_mut() {
            let r = at.get(name.as_str()).map(|&i| rows[i].values[fi]).filter(|r| r.is_finite()).unwrap_or(0.0);
            pnl += *amt * r;
            *amt *= 1.0 + r;
        }
        let net = (pnl - cost) / nav;
        let rets: Vec<f64> = rows.iter().map(|r| r.values[fi]).filter(|r| r.is_finite()).collect();
        if !rets.is_empty() {
            let bench = rets.iter().sum::<f64>() / rets.len() as f64;
            out.push((date, net - bench));
        }
        nav *= 1.0 + net;
    }
    (out, n_picks)
}

fn stats(ex: &[(NaiveDate, f64)], n_picks: &[usize]) -> Window {
    let n = ex.len();
    let mut w = Window {
        from: ex.first().map(|e| e.0),
        to: ex.last().map(|e| e.0),
        days: n,
        months: n_picks.len(),
        fallback_months: n_picks.iter().filter(|&&k| k < MIN_PICKS).count(),
        avg_picks: if n_picks.is_empty() { 0.0 } else { n_picks.iter().sum::<usize>() as f64 / n_picks.len() as f64 },
        ..Default::default()
    };
    if n == 0 {
        return w;
    }
    let mean = ex.iter().map(|e| e.1).sum::<f64>() / n as f64;
    let var = if n > 1 { ex.iter().map(|e| (e.1 - mean).powi(2)).sum::<f64>() / (n - 1) as f64 } else { 0.0 };
    w.annual = mean * 252.0;
    w.sharpe = if var > 0.0 { w.annual / (var.sqrt() * 252f64.sqrt()) } else { 0.0 };
    for (d, e) in ex {
        *w.years.entry(d.year()).or_default() += e;
    }
    w.n_years = w.years.len();
    w.pos_years = w.years.values().filter(|v| **v > 0.0).count();
    let (mut wealth, mut peak, mut dd) = (1.0f64, 1.0f64, 0.0f64);
    for (_, e) in ex {
        wealth *= 1.0 + e;
        peak = peak.max(wealth);
        dd = dd.min(wealth / peak - 1.0);
    }
    w.max_dd = dd;
    w
}

/// 一段期間的成績
pub fn window(spec: &RuleSpec, frame: &Frame, from: NaiveDate, to: NaiveDate) -> Window {
    let (ex, np) = simulate(spec, frame, from, to);
    stats(&ex, &np)
}

/// 檢驗一條登記過、還沒跑過的規則（驗證期＋2023 到登記前一天）；只跑一次
pub fn run_once(r: &mut Registered, frame: &Frame, today: NaiveDate) {
    if r.ran_on.is_some() {
        return;
    }
    let valid = window(&r.spec, frame, ymd(VALID_FROM), ymd(VALID_TO));
    let before = r.registered_on.pred_opt().unwrap_or(r.registered_on);
    let later = window(&r.spec, frame, ymd(LATER_FROM), before);
    r.passed = Some(valid.passed());
    r.valid = Some(valid);
    r.later = Some(later);
    r.ran_on = Some(today);
}

/// 登記以後的成績（每晚更新）
pub fn update_live(r: &mut Registered, frame: &Frame) {
    let Some(last) = frame.last_date() else { return };
    let from = r.registered_on.succ_opt().unwrap_or(r.registered_on);
    if last < from {
        r.live = None;
        return;
    }
    r.live = Some(window(&r.spec, frame, from, last));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::library::understand::{Cond, specs_in};

    fn frame(days: &[(&str, &[(&str, f64, f64)])]) -> Frame {
        // 欄位：fwd_ret_1、鎖漲停、鎖跌停、ep
        let cols = vec!["fwd_ret_1".to_string(), "entry_blocked_long".into(), "entry_blocked_short".into(), "ep".into()];
        let mut rows = Vec::new();
        for (d, stocks) in days {
            for (id, ret, ep) in stocks.iter() {
                rows.push(PanelRow { date: d.parse().unwrap(), stock_id: id.to_string(), values: vec![*ret, 0.0, 0.0, *ep] });
            }
        }
        Frame::from_rows(cols, rows)
    }

    #[test]
    fn ranks_match_pandas() {
        let r = pct_rank(&[3.0, 1.0, f64::NAN, 3.0, 2.0]);
        assert_eq!(r[0], 3.5 / 4.0);
        assert_eq!(r[1], 0.25);
        assert!(r[2].is_nan());
        assert_eq!(r[4], 0.5);
    }

    #[test]
    fn picks_follow_the_units() {
        let f = frame(&[("2020-01-02", &[("A", 0.0, 0.10), ("B", 0.0, 0.05), ("C", 0.0, -0.02)])]);
        let spec = specs_in("本益比低於15倍的股票").remove(0);
        // 本益比 = 1/ep：A 10 倍、B 20 倍、C 虧損
        assert_eq!(picks(&spec, &f, &f.rows), vec![true, false, false]);
        let avoid = RuleSpec { conds: spec.conds.clone(), avoid: true };
        assert_eq!(picks(&avoid, &f, &f.rows), vec![false, true, true]);
        let low = RuleSpec { conds: vec![Cond { metric: "per".into(), op: Op::Low, a: 0.0, b: 0.0 }], avoid: false };
        assert_eq!(picks(&low, &f, &f.rows), vec![true, false, false], "低本益比＝賺錢的公司裡 ep 最高的兩成");
    }

    #[test]
    fn monthly_rebalance_with_costs() {
        // 6 檔：A–E 本益比 10 倍（符合）、F 不符合；第一天換股，第二天 A–E 都漲 1%、F 跌 1%
        let s: Vec<(&str, f64, f64)> = vec![("A", 0.01, 0.1), ("B", 0.01, 0.1), ("C", 0.01, 0.1), ("D", 0.01, 0.1), ("E", 0.01, 0.1), ("F", -0.01, 0.01)];
        let f = frame(&[("2020-01-02", &s), ("2020-01-03", &s)]);
        let spec = specs_in("本益比低於15倍的股票").remove(0);
        let (ex, np) = simulate(&spec, &f, "2020-01-01".parse().unwrap(), "2020-12-31".parse().unwrap());
        assert_eq!(np, vec![5]);
        let bench = (5.0 * 0.01 - 0.01) / 6.0;
        // 第一天：買進成本 0.1425%，報酬 1%
        assert!((ex[0].1 - ((0.01 - FEE) - bench)).abs() < 1e-12, "{ex:?}");
        // 第二天不換股、沒有成本；持股跟著漲過，淨值扣過成本（和 Python 版一樣）
        let nav2 = 1.0 + (0.01 - FEE);
        assert!((ex[1].1 - (1.01 * 0.01 / nav2 - bench)).abs() < 1e-12, "{ex:?}");
        // 少於 5 檔：持有全部（第一天和基準只差成本）
        let strict = specs_in("本益比低於5倍的股票").remove(0);
        let (ex, np) = simulate(&strict, &f, "2020-01-01".parse().unwrap(), "2020-12-31".parse().unwrap());
        assert_eq!(np, vec![0]);
        assert!((ex[0].1 + FEE).abs() < 1e-12, "{ex:?}");
        let pnl2 = (5.0 * 1.01 * 0.01 + 0.99 * -0.01) / 6.0;
        assert!((ex[1].1 - (pnl2 / (1.0 + bench - FEE) - bench)).abs() < 1e-12, "{ex:?}");
    }

    #[test]
    fn stats_and_verdicts() {
        let ex: Vec<(NaiveDate, f64)> = (0..10).map(|i| (NaiveDate::from_ymd_opt(2015 + i / 2, 3, 1 + (i % 2) as u32).unwrap(), 0.001 + 0.0001 * i as f64)).collect();
        let w = stats(&ex, &[10, 3]);
        assert_eq!((w.n_years, w.pos_years, w.months, w.fallback_months), (5, 5, 2, 1));
        assert!(w.annual > 0.0 && w.max_dd == 0.0);
        let mut r = Registered {
            key: "k".into(),
            spec: specs_in("本益比低於15倍的股票").remove(0),
            text: String::new(),
            registered_on: "2026-12-09".parse().unwrap(),
            sources: Vec::new(),
            ran_on: None,
            valid: None,
            later: None,
            passed: None,
            live: None,
        };
        assert_eq!(r.verdict(), "已登記，還沒檢驗");
        r.passed = Some(true);
        r.live = Some(Window { days: 10, annual: 0.1, ..Default::default() });
        assert!(r.verdict().contains("還不滿 63"));
        r.live = Some(Window { days: 63, annual: 0.1, ..Default::default() });
        assert!(r.verdict().contains("在台股有用"));
    }
}

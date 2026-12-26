//! 價量型態模型（ml/stock_turning.py 的 fit、predict、lists、檢驗、短期反彈名單）與持有期報酬（ml/returns.py）。
//! 邏輯迴歸用 fincial_features::train::logistic_l2（和 scikit-learn 同一個目標函數，求到真正的最佳解；
//! scikit-learn 預設 tol=1e-4 會提早停，機率差一點點，名單偶爾差一兩檔）。

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::frames::{self, Row, PATTERN};
use super::json::{jo, J};
use super::nprng::{boot_p, Pcg64};
use super::pd;
use super::rebound::Side;

pub const TOP: usize = 10;
pub const COST: f64 = 0.003;
const C: f64 = 0.1;

pub fn split() -> NaiveDate {
    NaiveDate::from_ymd_opt(2021, 1, 1).expect("日期")
}

/// 一個邏輯迴歸（低檔區或高檔區）
#[derive(Clone, Debug)]
pub struct Logit {
    pub intercept: f64,
    pub coef: Vec<f64>,
    /// 訓練期機率的第 90 百分位（名單門檻）
    pub q90: f64,
}

/// 低檔區、高檔區兩個模型與標準化的平均、標準差
#[derive(Clone, Debug)]
pub struct Models {
    pub mu: Vec<f64>,
    pub sd: Vec<f64>,
    pub low: Logit,
    pub high: Logit,
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

impl Logit {
    fn p(&self, z: &[f64]) -> f64 {
        sigmoid(self.intercept + z.iter().zip(&self.coef).map(|(a, b)| a * b).sum::<f64>())
    }
}

impl Models {
    fn z(&self, x: &[f64; 22]) -> Vec<f64> {
        x.iter().zip(&self.mu).zip(&self.sd).map(|((v, m), s)| (v - m) / s).collect()
    }

    /// (p_low, p_high)
    pub fn predict(&self, x: &[f64; 22]) -> (f64, f64) {
        let z = self.z(x);
        (self.low.p(&z), self.high.p(&z))
    }

    pub fn to_j(&self) -> J {
        let l = |m: &Logit| jo! {"intercept" => m.intercept, "coef" => m.coef.clone(), "q90" => m.q90};
        jo! {"mu" => self.mu.clone(), "sd" => self.sd.clone(), "low" => l(&self.low), "high" => l(&self.high)}
    }
}

/// 兩個模型（Python 的 fit）：標準化（平均、標準差，標準差 0 換成 1）後各訓練一個邏輯迴歸
pub fn fit(rows: &[&Row]) -> Models {
    let n = rows.len();
    let cols: Vec<Vec<f64>> = (0..PATTERN.len()).map(|j| rows.iter().map(|r| r.x[j]).collect()).collect();
    let mu: Vec<f64> = cols.iter().map(|c| pd::np_mean(c)).collect();
    let sd: Vec<f64> = cols
        .iter()
        .zip(&mu)
        .map(|(c, m)| {
            let sq: Vec<f64> = c.iter().map(|v| (m - v) * (m - v)).collect();
            let s = (pd::np_sum(&sq) / (n as f64 - 1.0)).sqrt();
            if s == 0.0 { 1.0 } else { s }
        })
        .collect();
    let z: Vec<Vec<f64>> = cols.iter().zip(mu.iter().zip(&sd)).map(|(c, (m, s))| c.iter().map(|v| (v - m) / s).collect()).collect();
    let one = |y: Vec<f64>| -> Logit {
        let (b, w) = fincial_features::train::logistic_l2(&z, &y, C);
        let mut p: Vec<f64> = (0..n).map(|i| sigmoid(b + (0..w.len()).map(|j| w[j] * z[j][i]).sum::<f64>())).collect();
        let q90 = pd::np_quantile(&mut p, 0.9);
        Logit { intercept: b, coef: w, q90 }
    };
    let low = one(rows.iter().map(|r| f64::from(u8::from(r.pos <= 0.2))).collect());
    let high = one(rows.iter().map(|r| f64::from(u8::from(r.pos >= 0.8))).collect());
    Models { mu, sd, low, high }
}

/// 當天的名單：機率 ≥ 門檻的前 10 名（一樣大的照原本的順序）
pub fn lists(day: &[(String, f64, f64)], m: &Models) -> (Vec<String>, Vec<String>) {
    let pick = |k: usize, q: f64| -> Vec<String> {
        let mut c: Vec<(&String, f64)> = day.iter().map(|x| (&x.0, if k == 0 { x.1 } else { x.2 })).filter(|x| x.1 >= q).collect();
        c.sort_by(|a, b| pd::cmp_nan_last(b.1, a.1));
        c.into_iter().take(TOP).map(|x| x.0.clone()).collect()
    };
    (pick(0, m.low.q90), pick(1, m.high.q90))
}

// ---------------------------------------------------------------- 持有期報酬（ml/returns.py）

/// 由全部日 K 重建含息還原開盤價；t 收盤後決定，t+1 開盤進、t+1+h 開盤出
pub struct Returns {
    n: usize,
    col: HashMap<String, usize>,
    adj_open: Vec<Vec<f64>>,
    disc_cum: Vec<Vec<u32>>,
}

const LIMIT_TOLERANCE: f64 = 0.0005;
const NO_LIMIT_FIRST_DAYS: usize = 5;

impl Returns {
    pub fn new(conn: &Connection, ids: &[String], calendar: &[NaiveDate]) -> Result<Returns> {
        Self::new_from(conn, ids, calendar, "2012-01-01")
    }

    /// 從 `start` 那天開始連乘（ml/returns.py 的 start；權證組合用 2014-12-01）
    pub fn new_from(conn: &Connection, ids: &[String], calendar: &[NaiveDate], start: &str) -> Result<Returns> {
        let since = NaiveDate::from_ymd_opt(2015, 6, 1).expect("日期");
        let pos: HashMap<NaiveDate, usize> = calendar.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        let n = calendar.len();
        let mut factor: HashMap<NaiveDate, f64> = HashMap::new();
        let (mut adj_open, mut disc_cum) = (Vec::with_capacity(ids.len()), Vec::with_capacity(ids.len()));
        let mut ev_div = conn.prepare("SELECT date, before_price, reference_price FROM dividend_events WHERE stock_id = ?1 AND date >= ?2")?;
        let mut ev_cap = conn.prepare("SELECT date, before_price, reference_price FROM corporate_actions WHERE stock_id = ?1 AND date >= ?2")?;
        let mut bars = conn.prepare("SELECT date, open, close, volume FROM daily_bars WHERE stock_id = ?1 AND date >= ?2")?;
        for s in ids {
            factor.clear();
            for st in [&mut ev_div, &mut ev_cap] {
                let rows = st.query_map((s, start), |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?, r.get::<_, Option<f64>>(2)?)))?;
                for row in rows {
                    let (d, before, reference) = row?;
                    let (Some(b), Some(rf)) = (before, reference) else { continue };
                    if b > 0.0 && rf > 0.0 {
                        let e = factor.entry(d.parse()?).or_insert(1.0);
                        *e *= rf / b;
                    }
                }
            }
            let mut g: Vec<(NaiveDate, f64, f64)> = Vec::new();
            let rows = bars.query_map((s, start), |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?, r.get::<_, Option<f64>>(2)?, r.get::<_, Option<f64>>(3)?))
            })?;
            for row in rows {
                let (d, o, c, v) = row?;
                let (c, v) = (c.unwrap_or(f64::NAN), v.unwrap_or(f64::NAN));
                if v > 0.0 && c > 0.0 {
                    g.push((d.parse()?, o.unwrap_or(f64::NAN), c));
                }
            }
            g.sort_by_key(|x| x.0);
            let mut ao = vec![f64::NAN; n];
            let mut disc = vec![false; n];
            let (mut prev, mut tr, mut traded) = (None::<f64>, 1.0f64, 0usize);
            for (d, o, c) in g {
                if let Some(pc) = prev {
                    let rf = pc * factor.get(&d).copied().unwrap_or(1.0);
                    let r = c / rf - 1.0;
                    let limit = (if d >= since { 0.10 } else { 0.07 }) + LIMIT_TOLERANCE;
                    if traded >= NO_LIMIT_FIRST_DAYS && r.abs() > limit {
                        if let Some(&i) = pos.get(&d) {
                            disc[i] = true;
                        }
                    } else {
                        tr *= 1.0 + r;
                    }
                }
                if let Some(&i) = pos.get(&d) {
                    ao[i] = o * tr / c;
                }
                prev = Some(c);
                traded += 1;
            }
            let mut cum = vec![0u32; n + 1];
            for i in 0..n {
                cum[i + 1] = cum[i] + u32::from(disc[i]);
            }
            adj_open.push(ao);
            disc_cum.push(cum);
        }
        Ok(Returns { n, col: ids.iter().enumerate().map(|(j, s)| (s.clone(), j)).collect(), adj_open, disc_cum })
    }

    /// 無法計算時是 NaN
    pub fn hold(&self, s: &str, i: usize, h: usize) -> f64 {
        let Some(&j) = self.col.get(s) else { return f64::NAN };
        let (e, x) = (i + 1, i + 1 + h);
        if x >= self.n {
            return f64::NAN;
        }
        let (a, b) = (self.adj_open[j][e], self.adj_open[j][x]);
        if a.is_nan() || b.is_nan() || a <= 0.0 || self.disc_cum[j][x + 1] - self.disc_cum[j][e + 1] > 0 {
            return f64::NAN;
        }
        b / a - 1.0
    }

    /// futures_strategies.Market.hold：無法計算時視為 0
    pub fn hold0(&self, s: &str, i: usize, h: usize) -> f64 {
        let r = self.hold(s, i, h);
        if r.is_nan() { 0.0 } else { r }
    }
}

/// 加權指數含息報酬指數換到開盤（tri × 開盤 ÷ 收盤）
pub fn taiex_open_tr(conn: &Connection) -> Result<BTreeMap<NaiveDate, f64>> {
    let mut tri: HashMap<String, Option<f64>> = HashMap::new();
    let mut st = conn.prepare("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'")?;
    for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (d, v) = r?;
        tri.insert(d, v);
    }
    let mut out = BTreeMap::new();
    let mut st = conn.prepare("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX'")?;
    for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?, r.get::<_, Option<f64>>(2)?)))? {
        let (d, o, c) = r?;
        let (Some(Some(t)), Some(o), Some(c)) = (tri.get(&d), o, c) else { continue };
        let v = t * o / c;
        if !v.is_nan() {
            out.insert(d.parse()?, v);
        }
    }
    Ok(out)
}

/// pandas 的 groupby(...).mean()（Kahan 補償加總）
pub fn kahan_mean(v: &[f64]) -> f64 {
    let (mut sum, mut comp, mut n) = (0.0f64, 0.0f64, 0usize);
    for &x in v {
        if x.is_nan() {
            continue;
        }
        n += 1;
        let y = x - comp;
        let t = sum + y;
        comp = t - sum - y;
        if comp.is_nan() {
            comp = 0.0;
        }
        sum = t;
    }
    if n == 0 { f64::NAN } else { sum / n as f64 }
}

/// pandas Series.mean()（跳過 NaN：NaN 先補 0 再照 numpy 的方式加總，除以不是 NaN 的個數）
pub fn nanmean(v: &[f64]) -> f64 {
    let n = v.iter().filter(|x| !x.is_nan()).count();
    if n == 0 {
        return f64::NAN;
    }
    let filled: Vec<f64> = v.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect();
    pd::np_sum(&filled) / n as f64
}

fn share(v: impl Iterator<Item = bool>) -> f64 {
    let (mut k, mut n) = (0usize, 0usize);
    for b in v {
        k += usize::from(b);
        n += 1;
    }
    k as f64 / n as f64
}

/// 2026-12-07 以前的燈號（趨勢＋高低檔）：只給「趨勢（舊燈號）的檢驗」用
fn color(state: f64, low: bool, high: bool) -> &'static str {
    if state > 0.0 {
        if high { "黃燈" } else { "綠燈" }
    } else if low {
        "藍燈"
    } else {
        "紅燈"
    }
}

/// 選股範圍（個股面板）：每天的成員與所有交易日
pub struct Panel {
    pub dates: Vec<NaiveDate>,
    pub members: BTreeMap<NaiveDate, BTreeSet<String>>,
    pub ids: Vec<String>,
}

impl Panel {
    pub fn load(conn: &Connection) -> Result<Panel> {
        let mut members: BTreeMap<NaiveDate, BTreeSet<String>> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        let mut st = conn.prepare("SELECT date, stock_id FROM stock_panel WHERE date >= '2012-07-01'")?;
        for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (d, s) = r?;
            ids.insert(s.clone());
            members.entry(d.parse()?).or_default().insert(s);
        }
        Ok(Panel { dates: members.keys().copied().collect(), members, ids: ids.into_iter().collect() })
    }
}

/// 檢驗：2016–2020 訓練，2021 起每月第一個交易日產生名單，持有 20 個交易日，和加權指數含息報酬比較；
/// 以及舊燈號的檢驗。回傳 (validation, light_validation, base_beat)
pub fn validate(
    models: &Models,
    test: &[(&String, &Row)],
    panel: &Panel,
    ret: &Returns,
    tro: &BTreeMap<NaiveDate, f64>,
    rng: &mut Pcg64,
) -> (J, J, f64) {
    let h = super::probs::H;
    let dates = &panel.dates;
    let idx: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let mut by_day: BTreeMap<NaiveDate, Vec<(&String, &Row)>> = BTreeMap::new();
    for (s, r) in test {
        by_day.entry(r.date).or_default().push((s, r));
    }
    let mut firsts: Vec<NaiveDate> = Vec::new();
    for d in dates.iter().filter(|d| **d >= split()) {
        if firsts.last().is_none_or(|f| (f.year_month()) != d.year_month()) {
            firsts.push(*d);
        }
    }
    // rec：(日期, 邊, 報酬, 超額, 相對選股範圍)；all：(日期, 跑贏的比例)
    let mut rec: Vec<(NaiveDate, u8, f64, f64)> = Vec::new();
    let mut all: Vec<(NaiveDate, f64)> = Vec::new();
    let mut lights: Vec<(NaiveDate, &'static str, f64)> = Vec::new();
    let mut months = BTreeSet::new();
    for a in firsts {
        let i = idx[&a];
        let Some(mem) = panel.members.get(&a) else { continue };
        if i + 1 + h >= dates.len() {
            continue;
        }
        let (Some(t0), Some(t1)) = (tro.get(&dates[i + 1]), tro.get(&dates[i + 1 + h])) else { continue };
        let bench = t1 / t0 - 1.0;
        let day: Vec<(String, f64, f64, f64)> = by_day
            .get(&a)
            .map(|v| {
                v.iter()
                    .filter(|(s, _)| mem.contains(*s))
                    .map(|(s, r)| {
                        let (pl, ph) = models.predict(&r.x);
                        ((*s).clone(), pl, ph, r.state)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if day.is_empty() {
            continue;
        }
        let ps: Vec<(String, f64, f64)> = day.iter().map(|x| (x.0.clone(), x.1, x.2)).collect();
        let (low, high) = lists(&ps, models);
        let pool: Vec<f64> = mem.iter().map(|s| ret.hold0(s, i, h)).collect();
        let pool_mean = pd::np_mean(&pool);
        for (s, pl, ph, state) in &day {
            lights.push((a, color(*state, *pl >= models.low.q90, *ph >= models.high.q90), ret.hold0(s, i, h) - bench));
        }
        let all_ex: Vec<f64> = pool.iter().map(|r| r - bench).collect();
        for (side, ids) in [(0u8, &low), (1u8, &high)] {
            for s in ids {
                let r = ret.hold0(s, i, h);
                rec.push((a, side, r - bench, r - pool_mean));
            }
        }
        all.push((a, share(all_ex.iter().map(|x| *x > 0.0))));
        months.insert(a);
    }
    let base_beat = nanmean(&all.iter().map(|x| x.1).collect::<Vec<_>>());
    let mut val = jo! {
        "期間" => vec![J::from(months.first().map(|d| d.to_string())), J::from(months.last().map(|d| d.to_string()))],
        "月數" => months.len(), "選股範圍跑贏加權指數的平均比例" => base_beat,
        "門檻" => jo! {"低檔" => models.low.q90, "高檔" => models.high.q90},
    };
    for (side, sign, nm) in [(0u8, 1.0, "低檔區名單"), (1u8, -1.0, "高檔區名單")] {
        let g: Vec<&(NaiveDate, u8, f64, f64)> = rec.iter().filter(|r| r.1 == side).collect();
        let mut per: BTreeMap<NaiveDate, Vec<f64>> = BTreeMap::new();
        for r in &g {
            per.entry(r.0).or_default().push(r.2);
        }
        let monthly: Vec<f64> = per.values().map(|v| kahan_mean(v)).collect();
        let mm = nanmean(&monthly);
        let p = boot_p(&monthly.iter().map(|v| sign * v).collect::<Vec<_>>(), rng);
        let ex: Vec<f64> = g.iter().map(|r| r.2).collect();
        let hit = if side == 0 { share(ex.iter().map(|x| *x > 0.0)) } else { share(ex.iter().map(|x| *x < 0.0)) };
        let sizes: Vec<f64> = per.values().map(|v| v.len() as f64).collect();
        val.set(
            nm,
            jo! {
                "筆數" => g.len(), "月數" => monthly.len(), "平均每月檔數" => nanmean(&sizes),
                "平均 20 日超額（月平均）" => mm, "平均 20 日超額（每筆平均）" => nanmean(&ex),
                "相對選股範圍" => nanmean(&g.iter().map(|r| r.3).collect::<Vec<_>>()),
                "扣成本 0.3% 後（月平均）" => if side == 0 { mm - COST } else { -mm - COST },
                "命中率" => hit, "可行機率" => p, "成立" => sign * mm > 0.0 && p >= 0.8,
            },
        );
    }
    (val, light_validation(&lights, rng), base_beat)
}

fn light_validation(lights: &[(NaiveDate, &'static str, f64)], rng: &mut Pcg64) -> J {
    let days: BTreeSet<NaiveDate> = lights.iter().map(|x| x.0).collect();
    let group = |pick: &dyn Fn(&str) -> bool| -> BTreeMap<NaiveDate, f64> {
        let mut m: BTreeMap<NaiveDate, Vec<f64>> = BTreeMap::new();
        for (d, c, e) in lights {
            if pick(c) {
                m.entry(*d).or_default().push(*e);
            }
        }
        m.into_iter().map(|(d, v)| (d, kahan_mean(&v))).collect()
    };
    let by: BTreeMap<&str, BTreeMap<NaiveDate, f64>> =
        ["綠燈", "黃燈", "紅燈", "藍燈"].iter().map(|k| (*k, group(&|c| c == *k))).filter(|(_, m)| !m.is_empty()).collect();
    // unstack：每一天一列，沒有這個燈號的日子是 NaN
    let col = |k: &str| -> Vec<f64> { days.iter().map(|d| by[k].get(d).copied().unwrap_or(f64::NAN)).collect() };
    let mut each = J::obj();
    for k in ["綠燈", "黃燈", "紅燈", "藍燈"] {
        if !by.contains_key(k) {
            continue;
        }
        let mut sizes: BTreeMap<NaiveDate, usize> = BTreeMap::new();
        for (d, c, _) in lights {
            if *c == k {
                *sizes.entry(*d).or_default() += 1;
            }
        }
        let sz: Vec<f64> = sizes.values().map(|v| *v as f64).collect();
        each.set(k, jo! {"股數（每月平均）" => nanmean(&sz), "平均 20 日超額（月平均）" => nanmean(&col(k))});
    }
    let mut lv = jo! {"各燈號" => each};
    let diff = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(x, y)| x - y).filter(|v| !v.is_nan()).collect() };
    if by.contains_key("黃燈") && by.contains_key("綠燈") {
        let dy = diff(&col("黃燈"), &col("綠燈"));
        let p = boot_p(&dy.iter().map(|v| -v).collect::<Vec<_>>(), rng);
        lv.set("黃燈比綠燈", jo! {"月數" => dy.len(), "平均差" => nanmean(&dy), "P(黃燈較差)" => p});
        lv.set("黃燈轉空提醒成立", p >= 0.8);
    }
    if by.contains_key("藍燈") && by.contains_key("紅燈") {
        let db = diff(&col("藍燈"), &col("紅燈"));
        let p = boot_p(&db, rng);
        lv.set("藍燈比紅燈", jo! {"月數" => db.len(), "平均差" => nanmean(&db), "P(藍燈較好)" => p});
        lv.set("藍燈轉多提醒成立", p >= 0.8);
    }
    let bull = group(&|c| c == "綠燈" || c == "黃燈");
    let bear = group(&|c| c == "紅燈" || c == "藍燈");
    let union: BTreeSet<NaiveDate> = bull.keys().chain(bear.keys()).copied().collect();
    let dd: Vec<f64> = union
        .iter()
        .map(|d| bull.get(d).copied().unwrap_or(f64::NAN) - bear.get(d).copied().unwrap_or(f64::NAN))
        .filter(|v| !v.is_nan())
        .collect();
    let p = boot_p(&dd, rng);
    lv.set("多頭比空頭", jo! {"月數" => dd.len(), "平均差" => nanmean(&dd), "P(多頭較好)" => p});
    lv
}

trait YearMonth {
    fn year_month(&self) -> (i32, u32);
}

impl YearMonth for NaiveDate {
    fn year_month(&self) -> (i32, u32) {
        use chrono::Datelike;
        (self.year(), self.month())
    }
}

// ---------------------------------------------------------------- 短期反彈、漲多拉回名單（free_turning_v1.md 第 4 項、pullback_5d.md）

/// 今天 5 日跌（漲）幅 ≥ 2 個合理波動的股票，用 [`super::rebound`] 存下的模型排序
pub fn short_list(
    conn: &Connection,
    dir: &std::path::Path,
    shorts: &[(String, Vec<(&'static str, f64)>)],
    names: &HashMap<String, String>,
    last: NaiveDate,
    side: Side,
) -> Result<J> {
    let free = J::read(&dir.join(super::rebound::FILE))?;
    if free.is_null() {
        return Ok(J::obj());
    }
    let rep = free.get(side.key());
    let spec = rep.get("上線模型");
    if !spec.truthy() {
        return Ok(J::obj());
    }
    let mut st = conn.prepare("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date")?;
    let (mut c, mut v) = (Vec::new(), Vec::new());
    for r in st.query_map([], |r| Ok((r.get::<_, Option<f64>>(1)?, r.get::<_, Option<f64>>(2)?)))? {
        let (a, b) = r?;
        c.push(a.unwrap_or(f64::NAN));
        v.push(b.unwrap_or(f64::NAN));
    }
    let ti = frames::indicators(&c, &v);
    let vol20 = pd::rolling_std(&pd::pct_change(&c, 1), 20);
    let n = vol20.len();
    let lastv = vol20[n - 1];
    let lo = n.saturating_sub(1250);
    let hv = if share(vol20[lo..n - 1].iter().map(|x| *x < lastv)) >= 0.8 { 1.0 } else { 0.0 };
    let get = |s: &[(&'static str, f64)], k: &str| s.iter().find(|x| x.0 == k).map_or(f64::NAN, |x| x.1);
    let b20 = share(shorts.iter().map(|(_, s)| get(s, "gap20") > 0.0));
    let bnl = share(shorts.iter().map(|(_, s)| get(s, "newlow") > 0.0));
    let mkt = [("m_z5", *ti.col("z5").last().expect("指標")), ("m_volreg", *ti.col("volreg").last().expect("指標")), ("m_hv", hv),
               ("b20", b20), ("bnl", bnl)];
    let feats: Vec<&str> = spec.get("features").arr().iter().filter_map(J::str).collect();
    let (mean, sd, coef) = (spec.get("mean").f64s(), spec.get("std").f64s(), spec.get("coef").f64s());
    let icpt = spec.get("intercept").f64().unwrap_or(0.0);
    let mut items: Vec<(String, f64, f64)> = Vec::new();
    for (sid, s) in shorts {
        let z5 = get(s, "z5");
        if !side.is_candidate(z5) {
            continue;
        }
        let row = |k: &str| mkt.iter().find(|x| x.0 == k).map_or_else(|| get(s, k), |x| x.1);
        let dot: f64 = feats
            .iter()
            .enumerate()
            .map(|(j, f)| {
                let z = (row(f) - mean[j]) / sd[j];
                let z = if z.is_nan() { 0.0 } else { z.clamp(f64::MIN, f64::MAX) };
                z * coef[j]
            })
            .sum();
        items.push((sid.clone(), 1.0 / (1.0 + (-(dot + icpt)).exp()), z5));
    }
    items.sort_by(|a, b| pd::cmp_nan_last(-a.1, -b.1));
    let lst = rep.get(side.list_key());
    let dm = J::read(&dir.join("stock_direction_model.json"))?;
    let base5 = if dm.is_null() { J::Num(0.466) } else if dm.at(&["horizons", "5"]).has("base") { dm.at(&["horizons", "5", "base"]).clone() } else { J::Num(0.466) };
    // 平常跑贏大盤的機會；拉回那一邊看跑輸
    let base5 = if side == Side::Pullback { J::from(1.0 - base5.f64().unwrap_or(f64::NAN)) } else { base5 };
    let keep = ["期數", "平均超額", "樣本其他平均", "命中率", "可行機率", "扣成本 0.3%"];
    Ok(jo! {
        "as_of" => last.to_string(), "candidates" => items.len(),
        "list" => items.iter().take(TOP).map(|(s, p, z5)| jo! {"stock_id" => s.as_str(), "name" => names.get(s).cloned().unwrap_or_default(),
                                                               "p" => *p, "z5" => *z5}).collect::<Vec<_>>(),
        "adopted" => rep.get("採用").truthy(), "hit_rate" => lst.get("命中率"), "base" => base5, "candidate_base" => spec.get("base"),
        "validation" => J::Obj(keep.iter().map(|k| ((*k).to_string(), lst.get(k).clone())).collect()),
        "all_candidates_excess" => rep.get("大跌後 5 日平均超額（全部）"), "auc" => rep.get("AUC"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const KAHAN_EXPECT: f64 = 0.19999999999999998;

    #[test]
    fn kahan_and_nan_means_match_pandas_rules() {
        // pandas：DataFrame({'g': [1, 1, 1, 1], 'v': [0.1, 0.2, nan, 0.3]}).groupby('g')['v'].mean()
        assert_eq!(kahan_mean(&[0.1, 0.2, f64::NAN, 0.3]), KAHAN_EXPECT);
        assert!(kahan_mean(&[f64::NAN]).is_nan());
        assert_eq!(nanmean(&[1.0, f64::NAN, 3.0]), 2.0);
        // pandas：Series([0.1, 0.2, 0.3]).mean()（numpy 的加總，和 groupby 的不同）
        assert_eq!(nanmean(&[0.1, 0.2, 0.3]), 0.20000000000000004);
    }

    #[test]
    fn lists_take_the_top_ten_above_the_threshold() {
        let lg = Logit { intercept: 0.0, coef: vec![], q90: 0.5 };
        let m = Models { mu: vec![], sd: vec![], low: lg.clone(), high: Logit { q90: 0.9, ..lg } };
        let day: Vec<(String, f64, f64)> = (0..15).map(|i| (format!("{i:04}"), 0.4 + 0.03 * f64::from(i), 0.95)).collect();
        let (low, high) = lists(&day, &m);
        assert_eq!(low.len(), 10);
        assert_eq!(low[0], "0014");
        assert_eq!(high[..2], ["0000".to_string(), "0001".to_string()], "一樣大的照原本的順序");
    }
}

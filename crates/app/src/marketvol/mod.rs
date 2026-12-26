//! 大盤之後 20 個交易日的漲跌幅度（「未來一個月約上下多少」）：風險模型的數字，再照選擇權價格修正。
//!
//! 考過（docs/preregistration/market_intraday_vol.md 問題 B，2026-12-26）：誤差 2019–2022 年少 17%、2023 年起少 24%。
//! - 選擇權的價格認為之後 5 天、20 天會震多大（[`implied`]）：每晚讀期交所公開介面的臺指選擇權行情，存在 extra.db 的 `optvol`；
//! - 修正（[`fix::Fix`]）每年重新學一次，只用那年以前就知道結果的日子，和考試時一樣（[`Book::learn`]）；
//! - 風險模型原本的數字照樣每晚算、照樣記，兩個都對答案。滿 [`ENOUGH`] 個有結果的交易日以後，新的平均誤差比較大就換回來。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate, Weekday};
use fincial_core::RiskPrediction;
use fincial_storage::{RiskStorage, SqliteStorage};
use rusqlite::{Connection, OptionalExtension};
use serde::{Deserialize, Serialize};

use fix::{Fix, Kind};
use options::{Quote, Smile};

pub mod fix;
pub mod options;
pub mod range;

pub const YEAR: f64 = 252.0;
/// 選擇權缺的日子最多沿用幾天；再久那天就用風險模型原本的數字
pub const CARRY: usize = 5;
/// 看之後幾個交易日
pub const DAYS: usize = 20;
/// 考試挑定的力道：係數往 0 縮多少
const SHRINK: f64 = 300.0;
/// 少於這麼多天的例子就不修正
const FEWEST: usize = 500;
/// 上線滿幾個有結果的交易日，開始看要不要換回來
pub const ENOUGH: usize = 120;

/// 記進 risk_predictions 的版本：正在用的；換回來以後在旁邊照樣記的
pub const VERSION: &str = "opt-vol-v1";
pub const BESIDE: &str = "opt-vol-v1-beside";
pub const METRIC: &str = "opt_vol_20";
/// 風險模型原本的
const MODEL: &str = "pred_vol_20";
/// 風險模型逐年考試時的預測（2010 年起），之後接每晚實際記下的
const PAST: &str = "risk-v1-walkforward";
/// 每晚的結果（資料庫旁）
pub const OUT: &str = "market_vol.json";

/// extra.db 裡這個來源的名字（表是 `optvol`）
pub const SOURCE: &str = "臺指選擇權";

// ---------------------------------------------------------------- 選擇權的價格

/// 到期前總變異、斜度，內插到 `h` 天。`by`：（離到期幾個交易日，總共的波動，斜度），由近到遠
pub fn at_days(by: &[(usize, f64, f64)], h: usize) -> Option<(f64, f64)> {
    let far = by.iter().find(|x| x.0 >= h);
    let near = by.iter().rfind(|x| x.0 <= h);
    let var = |x: &(usize, f64, f64)| x.1 * x.1;
    Some(match (near, far) {
        (Some(a), Some(b)) if a.0 == b.0 => (var(a), a.2),
        (Some(a), Some(b)) => {
            let w = (h - a.0) as f64 / (b.0 - a.0) as f64;
            (var(a) + (var(b) - var(a)) * w, a.2 + (b.2 - a.2) * w)
        }
        (Some(a), None) => (var(a) * h as f64 / a.0 as f64, a.2),
        (None, Some(b)) => (var(b) * h as f64 / b.0 as f64, b.2),
        (None, None) => return None,
    })
}

/// 到期日的規則：月選擇權是當月第三個星期三，週選擇權 W 是第幾個星期三、F 是第幾個星期五，休市就順延到下一個交易日。
/// 2010–2026 年 846 個到期日核對過，只有 2 個和檔案寫的不同，都是颱風臨時休市（檔案寫的是原本的日子）
fn settles(month: &str, open: impl Fn(&NaiveDate) -> bool) -> Option<NaiveDate> {
    let (weekday, n) = match month.get(6..)? {
        "" => (Weekday::Wed, 3),
        w => (if w.starts_with('W') { Weekday::Wed } else { w.starts_with('F').then_some(Weekday::Fri)? }, w.get(1..)?.parse().ok()?),
    };
    NaiveDate::from_weekday_of_month_opt(month.get(..4)?.parse().ok()?, month.get(4..6)?.parse().ok()?, weekday, n)?.iter_days().take(30).find(open)
}

/// 每天的行情 → 那天的價格認為之後 5 天、20 天的波動（年化、取對數）和 20 天的斜度。
/// `sessions`：加權指數的交易日（由早到晚；晚上先讀選擇權、後讀日 K，所以比它晚的行情日期也算交易日）；
/// `closed`：休市日（還沒到的到期日照它數還有幾個交易日）
pub fn implied(quotes: &[Quote], sessions: &[NaiveDate], closed: &HashSet<NaiveDate>) -> BTreeMap<NaiveDate, [f64; 3]> {
    let known = sessions.last().copied();
    let mut later: Vec<NaiveDate> = quotes.iter().map(|q| q.date).filter(|d| known.is_none_or(|k| *d > k)).collect();
    later.sort_unstable();
    later.dedup();
    let sessions = &[sessions, &later].concat()[..];
    let Some(&last) = sessions.last() else { return BTreeMap::new() };
    let end = quotes.iter().map(|q| q.date).max().unwrap_or(last);
    let open = |d: &NaiveDate| d.weekday().num_days_from_monday() < 5 && !closed.contains(d);
    // 到期日：檔案有寫就用；沒有的，到期了的是最後一個有行情的日子，還在交易的照規則算（算不出來的不用）
    let mut expiry: HashMap<&str, (NaiveDate, bool)> = HashMap::new();
    for q in quotes {
        let e = expiry.entry(&q.month).or_insert((q.date, false));
        *e = (e.0.max(q.expiry.unwrap_or(q.date)), e.1 || q.expiry.is_some());
    }
    for (m, e) in expiry.iter_mut().filter(|(_, e)| !e.1 && e.0 >= end) {
        if let Some(d) = settles(m, open) {
            *e = (d.max(e.0), true);
        }
    }
    expiry.retain(|_, e| e.1 || e.0 < end);
    let mut by: BTreeMap<NaiveDate, BTreeMap<&str, Vec<&Quote>>> = BTreeMap::new();
    for q in quotes.iter().filter(|q| expiry.contains_key(q.month.as_str())) {
        by.entry(q.date).or_default().entry(&q.month).or_default().push(q);
    }
    let days_to = |i: usize, e: NaiveDate| -> usize {
        match sessions.binary_search(&e) {
            Ok(k) => k.saturating_sub(i),
            Err(k) if e <= last => k.saturating_sub(i + 1),
            Err(_) => sessions.len() - 1 - i + last.iter_days().skip(1).take_while(|d| *d <= e).filter(open).count(),
        }
    };
    let days: Vec<_> = by.iter().collect();
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).max(1);
    std::thread::scope(|s| {
        let work: Vec<_> = days
            .chunks(days.len().div_ceil(threads).max(1))
            .map(|c| {
                let (expiry, days_to) = (&expiry, &days_to);
                s.spawn(move || {
                    let one = |d: NaiveDate, months: &BTreeMap<&str, Vec<&Quote>>| {
                        let i = sessions.binary_search(&d).ok()?;
                        let mut v: Vec<(usize, f64, f64)> = months
                            .iter()
                            .filter_map(|(m, q)| {
                                let n = days_to(i, expiry[m].0);
                                (2..=70).contains(&n).then(|| Smile::fit(q)).flatten().map(|s| (n, s.a, s.b / s.a))
                            })
                            .collect();
                        v.sort_by_key(|x| x.0);
                        v.dedup_by_key(|x| x.0);
                        let year = |v: f64, h: usize| 0.5 * (v * YEAR / h as f64).ln();
                        let (five, twenty) = (at_days(&v, 5)?, at_days(&v, DAYS)?);
                        Some((d, [year(five.0, 5), year(twenty.0, DAYS), twenty.1]))
                    };
                    c.iter().filter_map(|(d, m)| one(**d, m)).collect::<Vec<_>>()
                })
            })
            .collect();
        work.into_iter().flat_map(|h| h.join().expect("算曲線")).collect()
    })
}

/// 存進 extra.db（同一天再讀到就換成新的）。回傳（最後一天，幾天）
pub fn save(con: &mut Connection, v: &BTreeMap<NaiveDate, [f64; 3]>) -> Result<(NaiveDate, usize)> {
    let last = *v.keys().last().context("選擇權的行情算不出波動")?;
    let tx = con.transaction()?;
    for (d, [a, b, s]) in v {
        tx.execute("INSERT OR REPLACE INTO optvol VALUES (?1, ?2, ?3, ?4)", rusqlite::params![d.to_string(), a, b, s])?;
    }
    tx.commit()?;
    Ok((last, v.len()))
}

/// 有沒有那一天的
pub fn has(con: &Connection, day: NaiveDate) -> Result<bool> {
    Ok(con.query_row("SELECT 1 FROM optvol WHERE date = ?1", [day.to_string()], |_| Ok(())).optional()?.is_some())
}

/// 最新的是哪一天的
pub fn latest(con: &Connection) -> Result<Option<NaiveDate>> {
    let d: Option<String> = con.query_row("SELECT max(date) FROM optvol", [], |r| r.get(0))?;
    Ok(d.map(|d| d.parse()).transpose()?)
}

/// 要存的和已經存的差最多的是哪一天、之後 20 天的年化波動差多少（當晚先用的和官方的對照用）；
/// 不到 0.005 個百分點就是一樣，回傳 None
pub fn differs(con: &Connection, v: &BTreeMap<NaiveDate, [f64; 3]>) -> Result<Option<(NaiveDate, f64)>> {
    let mut most: Option<(NaiveDate, f64)> = None;
    for (d, x) in v {
        let old: Option<f64> = con.query_row("SELECT iv20 FROM optvol WHERE date = ?1", [d.to_string()], |r| r.get(0)).optional()?;
        let gap = old.map_or(0.0, |o| x[1].exp() - o.exp());
        if gap.abs() >= 5e-5 && most.is_none_or(|m| gap.abs() > m.1.abs()) {
            most = Some((*d, gap));
        }
    }
    Ok(most)
}

fn saved(dir: &Path) -> Result<HashMap<NaiveDate, [f64; 2]>> {
    let con = crate::extra::open_read(dir)?;
    let mut st = con.prepare("SELECT date, iv5, iv20 FROM optvol")?;
    let v = st.query_map([], |r| Ok((r.get::<_, String>(0)?, [r.get(1)?, r.get(2)?])))?;
    v.map(|r| r.map_err(anyhow::Error::from).and_then(|(d, x)| Ok((d.parse()?, x)))).collect()
}

/// 加權指數的交易日（2009 年起，由早到晚）
pub fn sessions(db: &Path) -> Result<Vec<NaiveDate>> {
    let con = crate::shape::open(db)?;
    let mut st = con.prepare("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 AND date >= '2009-01-01' ORDER BY date")?;
    let v = st.query_map([], |r| r.get::<_, String>(0))?;
    v.map(|d| Ok(d?.parse()?)).collect()
}

/// 休市日（`fincial market-calendar` 每晚更新）
pub fn closed_days(dir: &Path) -> HashSet<NaiveDate> {
    std::fs::read_to_string(dir.join(crate::calendar::FILE))
        .ok()
        .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok())
        .and_then(|v| Some(v.get("holidays")?.as_array()?.iter().filter_map(|d| d.as_str()?.parse().ok()).collect()))
        .unwrap_or_default()
}

// ---------------------------------------------------------------- 學、說、對答案

/// 每個交易日：風險模型說的、選擇權的價格、實際（之後 20 天才知道）
pub struct Book {
    pub dates: Vec<NaiveDate>,
    old: Vec<Option<f64>>,
    x: Vec<Option<[f64; 2]>>,
    real: Vec<Option<f64>>,
    /// 之後 20 天的漲跌（還不知道的是 None）
    moved: Vec<Option<f64>>,
}

/// 之後 20 天實際的年化波動
fn swing(close: &[f64]) -> f64 {
    let r: Vec<f64> = close.windows(2).map(|w| w[1] / w[0] - 1.0).collect();
    let n = r.len() as f64;
    let m = r.iter().sum::<f64>() / n;
    (r.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0) * YEAR).sqrt()
}

/// 缺的日子沿用前面的，最多 [`CARRY`] 天
fn carried(v: impl Iterator<Item = Option<[f64; 2]>>) -> Vec<Option<[f64; 2]>> {
    let (mut keep, mut age) = (None, 0);
    v.map(|x| {
        (keep, age) = if x.is_some() { (x, 0) } else { (keep, age + 1) };
        keep.filter(|_| age <= CARRY)
    })
    .collect()
}

/// `dates`（由早到晚）每一天選擇權認為之後 5 天、20 天會震多大（取對數）；缺的沿用前面的，最多 [`CARRY`] 天
pub fn on_days(dir: &Path, dates: &[NaiveDate]) -> Result<Vec<Option<[f64; 2]>>> {
    let iv = saved(dir)?;
    Ok(carried(dates.iter().map(|d| iv.get(d).copied())))
}

impl Book {
    pub fn load(db: &Path, dir: &Path) -> Result<Self> {
        let store = SqliteStorage::open(db)?;
        let inp = crate::next5::inputs(&store)?;
        let mut old: BTreeMap<NaiveDate, f64> = BTreeMap::new();
        store.for_each_risk_prediction(PAST, "market", &mut |d, id, metric, v| {
            if id == "TAIEX" && metric == MODEL && v > 0.0 {
                old.insert(d, v);
            }
        })?;
        // 之後的用每晚實際記下的：同一天有兩個版本時用先有的那個
        let from = old.keys().last().copied();
        let con = crate::shape::open(db)?;
        let mut st = con.prepare("SELECT date, value FROM risk_predictions WHERE scope = 'market' AND id = 'TAIEX' AND metric = ?1 AND model_version != ?2 ORDER BY date, model_version")?;
        for r in st.query_map([MODEL, PAST], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))? {
            let (d, v) = r?;
            let d: NaiveDate = d.parse()?;
            if from.is_none_or(|f| d > f) && v > 0.0 {
                old.entry(d).or_insert(v);
            }
        }
        let iv = saved(dir)?;
        Ok(Self::new(inp.dates, &inp.close, &old, &iv))
    }

    fn new(dates: Vec<NaiveDate>, close: &[f64], old: &BTreeMap<NaiveDate, f64>, iv: &HashMap<NaiveDate, [f64; 2]>) -> Self {
        Self {
            old: dates.iter().map(|d| old.get(d).copied()).collect(),
            x: carried(dates.iter().map(|d| iv.get(d).copied())),
            real: (0..dates.len()).map(|i| (i + DAYS < close.len()).then(|| swing(&close[i..=i + DAYS])).filter(|v| *v > 0.0)).collect(),
            moved: (0..dates.len()).map(|i| close.get(i + DAYS).map(|c| c / close[i] - 1.0)).collect(),
            dates,
        }
    }

    /// `year` 年用的修正：只學結果在那年第一個交易日以前就知道的日子。回傳（修正，幾天，學到哪一天）
    pub fn learn(&self, year: i32) -> Option<(Fix, usize, NaiveDate)> {
        let first = self.dates.partition_point(|d| d.year() < year);
        let rows: Vec<(usize, f64, [f64; 2], f64)> =
            (0..first.saturating_sub(DAYS)).filter_map(|i| Some((i, self.old[i]?, self.x[i]?, self.real[i]?))).collect();
        let last = rows.last()?.0;
        (rows.len() >= FEWEST).then(|| {
            let v: Vec<(f64, &[f64], f64)> = rows.iter().map(|(_, o, x, y)| (*o, &x[..], *y)).collect();
            (Fix::learn(Kind::Width, &v, SHRINK), rows.len(), self.dates[last])
        })
    }

    /// 每一天頁面當時會說的波動：那年的修正只用以前的資料學；沒有修正就是風險模型原本的
    pub fn shown(&self) -> Vec<Option<f64>> {
        let mut v = Vec::with_capacity(self.dates.len());
        while let Some(year) = self.dates.get(v.len()).map(|d| d.year()) {
            let fix = self.learn(year).map(|f| f.0);
            let end = self.dates.partition_point(|d| d.year() <= year);
            v.extend((v.len()..end).map(|i| fix.as_ref().map_or(self.old[i], |f| self.say(i, f))));
        }
        v
    }

    /// 選擇權的價格認為之後 20 天的年化波動（取對數）；沒有資料是 None
    pub fn price(&self, i: usize) -> Option<f64> {
        self.x[i].map(|x| x[1])
    }

    /// 之後 20 天實際的年化波動；還不知道的是 None
    pub fn real(&self, i: usize) -> Option<f64> {
        self.real[i]
    }

    /// 之後 20 天的漲跌（取對數）；還不知道的是 None
    pub fn moved(&self, i: usize) -> Option<f64> {
        self.moved[i].map(f64::ln_1p)
    }

    /// `year` 年把波動換成範圍用的倍數：只用那年第一個交易日以前就知道答案的日子
    pub fn times(&self, shown: &[Option<f64>], year: i32) -> Option<range::Times> {
        let first = self.dates.partition_point(|d| d.year() < year);
        range::Times::learn((0..first.saturating_sub(DAYS)).filter_map(|i| Some((shown[i]?, self.moved(i)?))))
    }

    /// 第 `i` 天新的數字；沒有選擇權的資料就是風險模型原本的
    fn say(&self, i: usize, fix: &Fix) -> Option<f64> {
        let old = self.old[i]?;
        Some(self.x[i].map_or(old, |x| fix.apply(old, &x)))
    }

    /// 照考試的做法從 `from` 年走到 `to` 年：（幾天，原本的平均誤差，新的平均誤差）。核對用
    pub fn walk(&self, from: i32, to: i32) -> (usize, f64, f64) {
        let (mut n, mut a, mut b) = (0, 0.0, 0.0);
        for year in from..=to {
            let fix = self.learn(year).map(|f| f.0);
            for i in (0..self.dates.len()).filter(|&i| self.dates[i].year() == year) {
                let (Some(old), Some(y)) = (self.old[i], self.real[i]) else { continue };
                let new = fix.as_ref().and_then(|f| self.say(i, f)).unwrap_or(old);
                n += 1;
                a += Kind::Width.error(old, y);
                b += Kind::Width.error(new, y);
            }
        }
        (n, a / n as f64, b / n as f64)
    }
}

/// 頁面寫的「一個月上下約幾 %」過去有多常對：之後 20 天的漲跌落在裡面、漲超過、跌超過的各幾成（加起來是 1）
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Seen {
    pub from: i32,
    pub days: usize,
    pub inside: f64,
    pub above: f64,
    pub below: f64,
}

impl Seen {
    /// 三邊的百分比（裡面、漲超過、跌超過），加起來剛好 100%：先捨去小數，少的從小數最大的補起
    pub fn parts(&self) -> [i64; 3] {
        let v = [self.inside, self.above, self.below].map(|x| 100.0 * x);
        let mut n = v.map(|x| x.floor() as i64);
        let mut order = [0, 1, 2];
        order.sort_by(|&a, &b| v[b].fract().total_cmp(&v[a].fract()));
        for k in order.into_iter().take((100 - n.iter().sum::<i64>()).max(0) as usize) {
            n[k] += 1;
        }
        n
    }

    /// 頁面和 AI 對話寫的同一句話
    pub fn text(&self) -> String {
        let [inside, up, down] = self.parts();
        format!("{} 年起 {} 個交易日，一個月後落在範圍裡 {inside}%、漲超過範圍 {up}%、跌超過範圍 {down}%", self.from, self.days)
    }
}

impl Book {
    /// 從 `from` 年起，每天都只用當時的資料說（`fixed`：照選擇權的價格修正；不然是風險模型原本的）
    pub fn seen(&self, from: i32, fixed: bool) -> Seen {
        let shown = if fixed { self.shown() } else { self.old.clone() };
        let mut n = [0usize; 3];
        for i in self.dates.partition_point(|d| d.year() < from)..self.dates.len() {
            let (Some(v), Some(moved)) = (shown[i], self.moved[i]) else { continue };
            let wide = range::month(v);
            n[if moved > wide { 1 } else if moved < -wide { 2 } else { 0 }] += 1;
        }
        let days = n.iter().sum::<usize>();
        let part = |k: usize| n[k] as f64 / days.max(1) as f64;
        Seen { from, days, inside: part(0), above: part(1), below: part(2) }
    }
}

/// 選擇權的價格平常報得比後來實際大還是小（過去的比例，不是今天的預測；今天特別貴還是便宜，系統看不出來：
/// docs/preregistration/options_price.md）
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct Premium {
    pub from: i32,
    pub days: usize,
    /// 後來實際震得比價格認為的小的占幾成（其他的都比較大）
    pub smaller: f64,
}

impl Premium {
    /// 頁面和 AI 對話寫的同一句話。`price`、`said`：選擇權的價格、系統說的一年波動
    pub fn text(&self, price: f64, said: f64) -> String {
        let small = (100.0 * self.smaller).round();
        format!(
            "選擇權的價格認為一個月上下約 {:.0}%（系統說 {:.0}%）。{} 年起 {} 個交易日，後來實際震得比價格小的 {small}%（買選擇權的人多付了）、比價格大的 {}%（買的人划算）；這是過去的比例。今天特別貴還是特別便宜，系統檢查過、看不出來，所以不說",
            100.0 * range::month(price),
            100.0 * range::month(said),
            self.from,
            self.days,
            100.0 - small
        )
    }
}

impl Book {
    /// 有選擇權的價格、也知道後來實際怎樣的每一天，價格報得比實際大的占幾成
    pub fn premium(&self) -> Option<Premium> {
        let v: Vec<(i32, bool)> = (0..self.dates.len()).filter_map(|i| Some((self.dates[i].year(), self.real(i)?.ln() < self.price(i)?))).collect();
        (v.len() >= FEWEST).then(|| Premium { from: v[0].0, days: v.len(), smaller: v.iter().filter(|x| x.1).count() as f64 / v.len() as f64 })
    }
}

/// 上線以後對過的答案
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct Judged {
    pub days: usize,
    /// 平均誤差（對數差的平方）：新的、原本的
    pub new: f64,
    pub old: f64,
    /// 哪一天的答案出來以後換回來的
    pub returned: Option<NaiveDate>,
}

/// `said`：每晚記下的新數字；照日期一天一天對，滿 [`ENOUGH`] 天以後新的平均誤差比較大就是換回來了（之後不會自己再換上）
fn judge(book: &Book, said: &BTreeMap<NaiveDate, f64>) -> Judged {
    let (mut j, mut a, mut b) = (Judged::default(), 0.0, 0.0);
    for i in 0..book.dates.len() {
        let (Some(new), Some(old), Some(y)) = (said.get(&book.dates[i]), book.old[i], book.real[i]) else { continue };
        j.days += 1;
        a += Kind::Width.error(*new, y);
        b += Kind::Width.error(old, y);
        if j.returned.is_none() && j.days >= ENOUGH && a > b {
            j.returned = Some(book.dates[i + DAYS]);
        }
    }
    if j.days > 0 {
        (j.new, j.old) = (a / j.days as f64, b / j.days as f64);
    }
    j
}

/// 每晚記下的新數字（正在用的、在旁邊記的都算）
fn said(con: &Connection) -> Result<BTreeMap<NaiveDate, f64>> {
    let mut st = con.prepare("SELECT date, value FROM risk_predictions WHERE scope = 'market' AND id = 'TAIEX' AND metric = ?1 ORDER BY date")?;
    let v = st.query_map([METRIC], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))?;
    v.map(|r| r.map_err(anyhow::Error::from).and_then(|(d, x)| Ok((d.parse()?, x)))).collect()
}

/// 每晚記下的每一天，對完答案的（新的、原本的）誤差；還不知道的是 None（檢討用）
pub fn answers(db: &Path, dir: &Path) -> Result<BTreeMap<NaiveDate, Option<(f64, f64)>>> {
    let said = said(&crate::shape::open(db)?)?;
    if said.is_empty() {
        return Ok(BTreeMap::new());
    }
    let book = Book::load(db, dir)?;
    let one = |(d, new): (&NaiveDate, &f64)| {
        let i = book.dates.binary_search(d).ok()?;
        Some((Kind::Width.error(*new, book.real[i]?), Kind::Width.error(book.old[i]?, book.real[i]?)))
    };
    Ok(said.iter().map(|x| (*x.0, one(x))).collect())
}

/// 一晚的結果
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Tonight {
    pub as_of: NaiveDate,
    pub made_at: String,
    /// 頁面用新的（換回來以後是 false，新的在旁邊照樣記）
    pub on: bool,
    /// 之後 20 天的年化波動：新的、風險模型原本的
    pub new: f64,
    pub old: f64,
    /// 選擇權的價格認為之後 5 天、20 天的年化波動；沒有資料是 None
    pub market: Option<[f64; 2]>,
    /// 那天自己有選擇權的行情（false：沿用前幾天的）
    pub fresh: bool,
    pub year: i32,
    pub learned: usize,
    pub through: NaiveDate,
    pub coef: Vec<f64>,
    pub judged: Judged,
    pub enough: usize,
    pub exam: Exam,
    /// 頁面用的那個數字，過去有多常對
    pub seen: Seen,
    /// 選擇權的價格平常報得比後來實際大還是小
    pub premium: Option<Premium>,
}

/// 考試的成績（誤差少了幾成）
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct Exam {
    pub first: (i32, i32, f64),
    pub second: (i32, i32, f64),
}

pub const EXAM: Exam = Exam { first: (2019, 2022, 0.1748), second: (2023, 2026, 0.2350) };

/// 考試時一天平均少多少誤差（對數差的平方）：兩段裡比較小的那一段
pub const EXAM_GAIN: f64 = 0.0238;

/// 每晚的一步（風險報告之後）：算最新一天、記下來、寫 [`OUT`]
pub fn run(db: &Path, dir: &Path, made_at: &str, dry_run: bool) -> Result<Tonight> {
    let book = Book::load(db, dir)?;
    let i = book.dates.len().checked_sub(1).context("沒有加權指數的日 K")?;
    let day = book.dates[i];
    let old = book.old[i].with_context(|| format!("{day} 還沒有風險模型的數字，請先執行：fincial risk"))?;
    let (fix, learned, through) = book.learn(day.year()).context("學的例子不夠")?;
    let judged = judge(&book, &said(&crate::shape::open(db)?)?);
    let new = book.say(i, &fix).context("算不出來")?;
    ensure!(new.is_finite() && (0.02..3.0).contains(&new), "算出來的波動不合理：{new}");
    let on = judged.returned.is_none();
    let t = Tonight {
        as_of: day,
        made_at: made_at.into(),
        on,
        new,
        old,
        market: book.x[i].map(|x| x.map(f64::exp)),
        fresh: saved(dir)?.contains_key(&day),
        year: day.year(),
        learned,
        through,
        coef: fix.coef,
        judged,
        enough: ENOUGH,
        exam: EXAM,
        seen: book.seen(EXAM.first.0, on),
        premium: book.premium(),
    };
    if !dry_run {
        SqliteStorage::open(db)?.upsert_risk_predictions(&[RiskPrediction {
            date: day,
            scope: "market".into(),
            id: "TAIEX".into(),
            metric: METRIC.into(),
            value: new,
            model_version: if on { VERSION } else { BESIDE }.into(),
        }])?;
        let part = dir.join(format!("{OUT}.part"));
        std::fs::write(&part, serde_json::to_vec_pretty(&t)?)?;
        std::fs::rename(&part, dir.join(OUT))?;
    }
    Ok(t)
}

/// 每晚寫的檔裡「過去有多常對」；不是那一天的、還沒有寫過的是 None
pub fn seen_on(dir: &Path, day: NaiveDate) -> Option<Seen> {
    #[derive(Deserialize)]
    struct Night {
        as_of: NaiveDate,
        seen: Seen,
    }
    let night: Night = serde_json::from_slice(&std::fs::read(dir.join(OUT)).ok()?).ok()?;
    (night.as_of == day && night.seen.days >= ENOUGH).then_some(night.seen)
}

/// 每晚寫的檔裡「選擇權的價格」那句話；不是那一天的、那天沒有行情、還沒有寫過的是 None
pub fn options_on(dir: &Path, day: NaiveDate) -> Option<String> {
    #[derive(Deserialize)]
    struct Night {
        as_of: NaiveDate,
        on: bool,
        new: f64,
        old: f64,
        market: Option<[f64; 2]>,
        premium: Option<Premium>,
    }
    let night: Night = serde_json::from_slice(&std::fs::read(dir.join(OUT)).ok()?).ok()?;
    let (price, premium) = (night.market?[1], night.premium?);
    (night.as_of == day).then(|| premium.text(price, if night.on { night.new } else { night.old }))
}

/// 頁面、AI 對話用的數字：那天有修正過的、而且正在用，就用它；沒有是 None（用風險模型原本的）
pub fn on_day(store: &SqliteStorage, day: NaiveDate) -> Result<Option<f64>> {
    let mut v = None;
    store.for_each_risk_prediction(VERSION, "market", &mut |d, _, metric, x| {
        if d == day && metric == METRIC {
            v = Some(x);
        }
    })?;
    Ok(v)
}

/// 同 [`on_day`]，給直接讀資料庫的地方用
pub fn in_use(con: &Connection, day: &str) -> rusqlite::Result<Option<f64>> {
    con.query_row(
        "SELECT value FROM risk_predictions WHERE date = ?1 AND scope = 'market' AND id = 'TAIEX' AND metric = ?2 AND model_version = ?3",
        [day, METRIC, VERSION],
        |r| r.get(0),
    )
    .optional()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn interpolates_total_variance() {
        let v = [(3, 0.03, -0.1), (8, 0.05, -0.2), (28, 0.10, -0.3)];
        let (a, s) = at_days(&v, 5).unwrap();
        assert!((a - (0.0009 + (0.0025 - 0.0009) * 0.4)).abs() < 1e-12 && (s + 0.14).abs() < 1e-12);
        assert_eq!(at_days(&v, 8).unwrap().0, 0.05 * 0.05);
        assert!((at_days(&v[1..], 5).unwrap().0 - 0.0025 * 5.0 / 8.0).abs() < 1e-12, "只有遠的：照天數等比例");
        assert!((at_days(&v[..2], 20).unwrap().0 - 0.0025 * 20.0 / 8.0).abs() < 1e-12, "只有近的");
        assert!(at_days(&[], 5).is_none());
    }

    #[test]
    fn missing_days_use_the_last_known_for_five_days() {
        let v = [Some([1.0, 2.0]), None, None, None, None, None, None, Some([3.0, 4.0])];
        let c = carried(v.into_iter());
        assert_eq!((c[5], c[6], c[7]), (Some([1.0, 2.0]), None, Some([3.0, 4.0])));
        assert_eq!(carried([None, Some([1.0, 1.0])].into_iter())[0], None);
    }

    fn day(i: u64) -> NaiveDate {
        NaiveDate::from_ymd_opt(2015, 1, 5).unwrap() + chrono::Days::new(i / 5 * 7 + i % 5)
    }

    /// 選擇權看得到、風險模型看不到的部分：真的波動＝選擇權說的
    fn book(n: usize) -> (Book, BTreeMap<NaiveDate, f64>) {
        let mut r = fincial_nn::Rng::new(3);
        let dates: Vec<NaiveDate> = (0..n as u64).map(day).collect();
        let level: Vec<f64> = (0..n).map(|i| 0.15 * (0.5 * (i as f64 / 60.0).sin()).exp()).collect();
        let mut close = vec![100.0];
        for l in &level[1..] {
            close.push(close[close.len() - 1] * (l / YEAR.sqrt() * r.normal()).exp());
        }
        let old: BTreeMap<NaiveDate, f64> = dates.iter().map(|d| (*d, 0.15)).collect();
        let iv: HashMap<NaiveDate, [f64; 2]> = dates.iter().zip(&level).map(|(d, l)| (*d, [l.ln(), l.ln()])).collect();
        (Book::new(dates, &close, &old, &iv), old)
    }

    #[test]
    fn learns_from_option_prices_and_never_from_the_future() {
        let (b, _) = book(1600);
        let (n, old, new) = b.walk(2018, 2020);
        assert!(n > 500 && new < 0.7 * old, "{n} {old} {new}");
        // 那年第一個交易日以前就知道結果的日子才學
        let (_, k, through) = b.learn(2018).unwrap();
        let first = b.dates.iter().position(|d| d.year() == 2018).unwrap();
        assert_eq!((k, through), (first - DAYS, b.dates[first - DAYS - 1]));
        // 把 2018 年以後的價格全改掉，2018 年的係數不變
        let mut close: Vec<f64> = (0..1600).map(|i| 100.0 + (i % 7) as f64).collect();
        close[..first].copy_from_slice(&vec![100.0; first]);
        let a = Book::new(b.dates.clone(), &close, &b.dates.iter().map(|d| (*d, 0.15)).collect(), &HashMap::new());
        assert!(a.learn(2018).is_none(), "沒有選擇權的資料就不修正");
    }

    /// 當晚先用的 → 隔天早上官方的到了換掉，說得出差多少
    #[test]
    fn the_official_prices_replace_the_ones_used_that_night() {
        let dir = std::env::temp_dir().join(format!("fincial-optvol-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut con = crate::extra::open(&dir).unwrap();
        let (a, b) = (day(3), day(4));
        assert_eq!((has(&con, a).unwrap(), latest(&con).unwrap()), (false, None));
        save(&mut con, &[(a, [-1.0, 0.3f64.ln(), 0.0])].into()).unwrap();
        assert_eq!((has(&con, a).unwrap(), has(&con, b).unwrap(), latest(&con).unwrap()), (true, false, Some(a)));
        let near = |x: f64| [-1.0, x.ln(), 0.0];
        assert_eq!(differs(&con, &[(a, near(0.300_01)), (b, near(0.9))].into()).unwrap(), None, "差太少、還沒存過的都不算");
        let official: BTreeMap<_, _> = [(a, near(0.31)), (b, near(0.5))].into();
        let (d, gap) = differs(&con, &official).unwrap().unwrap();
        assert!(d == a && (gap - 0.01).abs() < 1e-12);
        save(&mut con, &official).unwrap();
        assert!(differs(&con, &official).unwrap().is_none() && (saved(&dir).unwrap()[&a][1] - 0.31f64.ln()).abs() < 1e-12);
        drop(con);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn goes_back_when_worse_after_enough_days() {
        let (b, old) = book(400);
        // 記下的和原本的一樣：平手不換
        let same = judge(&b, &old);
        assert_eq!((same.days, same.returned), (400 - DAYS, None));
        assert_eq!(same.new, same.old);
        // 記下的差很多：滿 120 天那一天的答案出來就換回來
        let bad: BTreeMap<NaiveDate, f64> = old.keys().map(|d| (*d, 0.9)).collect();
        assert_eq!(judge(&b, &bad).returned, Some(b.dates[ENOUGH - 1 + DAYS]));
        let few: BTreeMap<NaiveDate, f64> = bad.into_iter().take(ENOUGH - 1).collect();
        assert_eq!(judge(&b, &few).returned, None);
    }

    /// 一個月後落在範圍裡、漲超過、跌超過的比例：還不知道結果的不算、三邊加起來 100%、不是同一天的檔不顯示
    #[test]
    fn says_how_often_the_range_was_right() {
        let dates: Vec<NaiveDate> = (0..300).map(day).collect();
        // 一直漲（一個月約 +22%）、範圍只有上下 2.8%：每一天都漲超過；反過來就都跌超過
        let wide = |up: f64, vol: f64| {
            let close: Vec<f64> = (0..300).map(|i| 100.0 * (1.0 + up).powi(i)).collect();
            Book::new(dates.clone(), &close, &dates.iter().map(|d| (*d, vol)).collect(), &HashMap::new()).seen(2015, false)
        };
        assert_eq!(wide(0.01, 0.1), Seen { from: 2015, days: 300 - DAYS, inside: 0.0, above: 1.0, below: 0.0 });
        assert_eq!(wide(-0.01, 0.1), Seen { from: 2015, days: 300 - DAYS, inside: 0.0, above: 0.0, below: 1.0 });
        assert_eq!(wide(0.001, 0.4).inside, 1.0);
        // 修正過的範圍比較對：選擇權看得到、風險模型看不到的那一份
        let (b, _) = book(1600);
        let (old, new) = (b.seen(2018, false), b.seen(2018, true));
        assert_eq!((old.days, new.days), (new.days, b.dates.iter().filter(|d| d.year() >= 2018).count() - DAYS));
        assert!((new.inside - 0.68).abs() < 0.12 && (new.inside + new.above + new.below - 1.0).abs() < 1e-12, "{new:?}");

        let seen = Seen { from: 2019, days: 1918, inside: 0.544, above: 0.313, below: 0.143 };
        assert_eq!(seen.parts(), [55, 31, 14]);
        assert_eq!(Seen { inside: 0.540, above: 0.3149, below: 0.1451, ..seen }.parts(), [54, 31, 15]);
        assert_eq!(Seen { inside: 1.0, above: 0.0, below: 0.0, ..seen }.parts(), [100, 0, 0]);
        assert_eq!(seen.text(), "2019 年起 1918 個交易日，一個月後落在範圍裡 55%、漲超過範圍 31%、跌超過範圍 14%");
        let dir = std::env::temp_dir().join(format!("fincial-seen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(seen_on(&dir, day(3)), None, "還沒有寫過");
        std::fs::write(dir.join(OUT), serde_json::json!({ "as_of": day(3), "new": 0.3, "seen": seen }).to_string()).unwrap();
        assert_eq!((seen_on(&dir, day(3)), seen_on(&dir, day(4))), (Some(seen), None));
        std::fs::write(dir.join(OUT), serde_json::json!({ "as_of": day(3), "new": 0.3 }).to_string()).unwrap();
        assert_eq!(seen_on(&dir, day(3)), None, "舊的檔沒有這一項");
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// 選擇權的價格平常報得比實際大還是小：還不知道結果的、沒有行情的不算；頁面寫的那句兩邊加起來 100%
    #[test]
    fn says_how_often_option_prices_were_too_high() {
        let (b, old) = book(700);
        let close: Vec<f64> = (0..700).map(|i| 100.0 + f64::from(i % 2)).collect();  // 每天上下 1%：一年約 16%
        let with = |iv: f64, days: usize| {
            let iv: HashMap<NaiveDate, [f64; 2]> = b.dates[..days].iter().map(|d| (*d, [iv.ln(), iv.ln()])).collect();
            Book::new(b.dates.clone(), &close, &old, &iv).premium()
        };
        assert_eq!(with(0.30, 700), Some(Premium { from: 2015, days: 700 - DAYS, smaller: 1.0 }));
        assert_eq!(with(0.05, 600), Some(Premium { from: 2015, days: 600 + CARRY, smaller: 0.0 }), "沒有行情的沿用幾天，再久就不算");
        assert_eq!(with(0.30, 300), None, "太少不說");
        let dir = std::env::temp_dir().join(format!("fincial-premium-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(options_on(&dir, day(3)), None, "還沒有寫過");
        let p = Premium { from: 2010, days: 4001, smaller: 0.716 };
        let write = |market: Option<[f64; 2]>, on: bool| {
            let v = serde_json::json!({ "as_of": day(3), "on": on, "new": 0.39, "old": 0.5, "market": market, "premium": p });
            std::fs::write(dir.join(OUT), v.to_string()).unwrap();
        };
        write(Some([0.2, 0.43]), true);
        assert_eq!((options_on(&dir, day(3)), options_on(&dir, day(4))), (Some(p.text(0.43, 0.39)), None));
        write(Some([0.2, 0.43]), false);
        assert_eq!(options_on(&dir, day(3)), Some(p.text(0.43, 0.5)), "換回原本的就寫原本的");
        write(None, true);
        assert_eq!(options_on(&dir, day(3)), None);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn counts_sessions_to_expiry_with_holidays() {
        // 兩個到期日、價格都是平的波動：離到期的天數要扣掉休市日
        let start = NaiveDate::from_ymd_opt(2026, 12, 21).unwrap();
        let sessions: Vec<NaiveDate> = (0..4).map(|i| start + chrono::Days::new(i)).collect();
        let day = sessions[3];
        let quote = |e: NaiveDate, w: f64| {
            (0..21).flat_map(move |i| {
                [true, false].map(|call| {
                    let k: f64 = 18_000.0 + 200.0 * f64::from(i);
                    let p = options::fair(call, (k / 20_000.0).ln(), w) * 20_000.0;
                    Quote { date: day, month: e.to_string(), strike: k, call, close: Some(p), settle: Some(p), volume: 10.0, expiry: Some(e) }
                })
            })
        };
        let (near, far) = (NaiveDate::from_ymd_opt(2026, 12, 30).unwrap(), NaiveDate::from_ymd_opt(2027, 1, 20).unwrap());
        // 12-25 休市：到 12-30 是 3 個交易日（28、29、30）；12-25、1-1 休市：到 1-20 是 17 個
        let closed: HashSet<NaiveDate> = ["2026-12-25", "2027-01-01"].iter().map(|d| d.parse().unwrap()).collect();
        let one: f64 = 0.012;
        let q: Vec<Quote> = quote(near, one * 3f64.sqrt()).chain(quote(far, one * 17f64.sqrt())).collect();
        let v = implied(&q, &sessions, &closed);
        let year = (one * YEAR.sqrt()).ln();
        assert_eq!(v.len(), 1);
        assert!(v[&day][..2].iter().all(|x| (x - year).abs() < 2e-3), "{v:?} {year}");
        // 晚上先讀到選擇權、日 K 還沒有那一天：行情的日期就是交易日，算出來一樣
        assert_eq!(implied(&q, &sessions[..3], &closed), v);
        // 檔案沒寫到期日、又還在交易：照月份的規則算；認不得的月份不用
        let plain = |code: fn(&str) -> &str| -> Vec<Quote> { q.iter().map(|q| Quote { expiry: None, month: code(&q.month).into(), ..q.clone() }).collect() };
        assert!(implied(&plain(|m| m), &sessions, &closed).is_empty());
        assert_eq!(implied(&plain(|m| if m.starts_with("2026") { "202612W5" } else { "202701" }), &sessions, &closed), v);
    }

    #[test]
    fn expiry_rules() {
        let closed: HashSet<NaiveDate> = ["2026-12-25", "2027-01-01"].iter().map(|d| d.parse().unwrap()).collect();
        let open = |d: &NaiveDate| d.weekday().num_days_from_monday() < 5 && !closed.contains(d);
        // 期交所 2026-12-24 公布的結算日
        for (m, d) in [("202612F4", "2026-12-28"), ("202612W5", "2026-12-30"), ("202701F1", "2027-01-04"), ("202701W1", "2027-01-06"), ("202701", "2027-01-20"), ("202703", "2027-03-17")] {
            assert_eq!(settles(m, open), Some(d.parse().unwrap()), "{m}");
        }
        assert!(["", "2026", "202612X1", "202612W", "202702W5", "2026-12-30"].iter().all(|m| settles(m, open).is_none()));
    }
}

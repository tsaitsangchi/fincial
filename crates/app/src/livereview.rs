//! 實際結果檢討（`ml/live_review.py` 的 Rust 版，2026-12-17；事先設定 docs/preregistration/live_review.md）。
//!
//! 每天收盤後，用上線後的實際結果（預測對帳 prediction_log、燈號 light_log、紙上交易、權證）和模型說的比較，
//! 寫入資料庫旁的 `live_review.json`（操作建議頁的「實際結果檢討」）。正式檢討日（滿 1、3 個月，之後每 3 個月）
//! 當天或之後第一次執行的結果存進資料庫 live_review_snapshots，之後不再改動。
//!
//! 和 Python 版寫出的檔一個位元組都一樣：numpy 的亂數（default_rng(20261202)）、兩兩加總、pandas 的平均
//! （空值當 0 加總再除以個數）、numpy 的工作日推算、Python 的小數寫法都照抄。
//! 2026-12-22 加的核心 AI 名單兩項（`rank_items`）只有這裡有。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::{Datelike, Months, NaiveDate, Weekday};
use rusqlite::Connection;

use crate::paper::ledger::SELF_RESOLVED;
use crate::marketvol;
use crate::stockrank::live::{self, KEEP_TESTED, Outcome, TESTED_RECENT};
use crate::stockrank::{keep, lists};
use crate::stockthink::night;
use crate::stockturn::json::{J, py_dumps, py_fixed as fixed, py_pct as pct, py_text as pystr};
use crate::stockturn::nprng::Pcg64;
use crate::stockturn::pattern::Returns;
use crate::stockturn::pd::{np_mean, np_sum};
use crate::warrantjob::paper;

/// 資料庫旁的檔名
pub const FILE: &str = "live_review.json";
const PAPER_FILE: &str = "paper_trading.json";
const STOCK_TURNING_FILE: &str = "stock_turning.json";
const HOLIDAYS_FILE: &str = "market_holidays.json";
pub const DOC: &str = "docs/preregistration/live_review.md";
pub const START: &str = "2026-11-30";
/// 滿 5 期顯示實際可行機率；滿 10 期才判定
const MIN_SHOW: usize = 5;
const MIN_JUDGE: usize = 10;
/// 到期超過幾個交易日還沒對帳就列出
const OVERDUE: i64 = 3;
const LIGHT_H: usize = 20;
const B: usize = 10000;

/// 正式檢討日（名稱、日期）
pub const MILESTONES: [(&str, &str); 5] = [
    ("滿 1 個月", "2027-01-04"),
    ("滿 3 個月", "2027-03-02"),
    ("滿 6 個月", "2027-06-01"),
    ("滿 9 個月", "2027-09-01"),
    ("滿 12 個月", "2027-12-01"),
];
/// 和 Python 版建表的語法相同（ml/prediction_ledger.py 的 SCHEMA、LIGHT_SCHEMA，ml/live_review.py 的 SNAP_SCHEMA）
const PL_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS prediction_log (
    date     TEXT    NOT NULL,   -- 預測日（資料日期）
    kind     TEXT    NOT NULL,
    id       TEXT    NOT NULL,   -- 大盤為 TAIEX，個股為代號
    horizon  INTEGER NOT NULL,   -- 交易日數
    p        REAL    NOT NULL,   -- 事件發生的機率
    base     REAL,               -- 平常的比例（比較用）
    outcome  REAL,               -- 1 = 發生、0 = 沒發生；未到期為 NULL
    resolved TEXT,               -- 對帳日
    p_raw    REAL,               -- 模型原本的數字（自動校正之前；NULL = 和 p 相同）
    PRIMARY KEY (date, kind, id)
) WITHOUT ROWID;
"#;
const LIGHT_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS light_log (
    date    TEXT    NOT NULL,   -- 資料日期（燈號依這天收盤後的資料）
    id      TEXT    NOT NULL,   -- TAIEX（大盤拐點燈號）或個股代號（個股燈號）
    light   TEXT    NOT NULL,   -- 2026-12-08 起：深紅／紅／淺紅／灰／淺綠／綠／深綠（接下來的機會）；之前：綠燈／黃燈／紅燈／藍燈（趨勢）
    state   INTEGER NOT NULL,   -- 1 多頭、−1 空頭、0 空手（大盤乖離模組等待中）
    holding TEXT,               -- 大盤：0050／00632R／空手
    PRIMARY KEY (date, id)
) WITHOUT ROWID;
"#;
const SNAP_SCHEMA: &str = r#"
CREATE TABLE IF NOT EXISTS live_review_snapshots (
    milestone  TEXT PRIMARY KEY,   -- 正式檢討日
    name       TEXT NOT NULL,
    taken_on   TEXT NOT NULL,      -- 實際存檔的日期
    data_as_of TEXT NOT NULL,
    review     TEXT NOT NULL       -- 當時的 data/live_review.json（不含存檔紀錄）
)
"#;

// ---------------------------------------------------------------- 小工具（照 Python 的寫法）

/// pandas 的平均（空值當 0、照原本的位置兩兩加總，再除以不是空值的個數；全是空值時是 NaN）
fn nanmean(v: &[f64]) -> f64 {
    let n = v.iter().filter(|x| !x.is_nan()).count();
    if n == 0 {
        return f64::NAN;
    }
    let filled: Vec<f64> = v.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect();
    np_sum(&filled) / n as f64
}

/// 空的時候是 NaN 的 numpy 平均
fn mean_or_nan(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { np_mean(v) }
}

fn get_or(s: &J, k: &str, default: J) -> J {
    if s.has(k) { s.get(k).clone() } else { default }
}

/// Python 的 int(x)（小數往 0 取整數；沒有時用 default）
fn py_int(v: &J, default: i64) -> i64 {
    match v {
        J::Int(i) => *i,
        J::Num(x) => x.trunc() as i64,
        J::Bool(b) => i64::from(*b),
        _ => default,
    }
}

/// 台北的今天（台灣沒有日光節約時間，固定 +8）
fn taipei_today() -> NaiveDate {
    let tz = chrono::FixedOffset::east_opt(8 * 3600).expect("時區");
    chrono::Utc::now().with_timezone(&tz).date_naive()
}

// ---------------------------------------------------------------- 交易日曆

struct Ctx {
    cal: Vec<String>,
    pos: HashMap<String, usize>,
    last: usize,
    holidays: HashSet<NaiveDate>,
}

impl Ctx {
    /// 從 first 起第 tdays 個交易日的日期（np.busday_offset(first, ceil(tdays), roll="forward", holidays=休市日)；
    /// 扣掉休市日，颱風假等臨時休市無法預知）
    fn eta(&self, first: &str, tdays: i64) -> String {
        let open = |d: NaiveDate| !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) && !self.holidays.contains(&d);
        let mut d: NaiveDate = first.get(..10).unwrap_or(first).parse().expect("日期");
        while !open(d) {
            d = d.succ_opt().expect("日期");
        }
        let mut k = tdays;
        while k > 0 {
            d = d.succ_opt().expect("日期");
            if open(d) {
                k -= 1;
            }
        }
        d.to_string()
    }
}

/// 持有期間重疊的預測日算同一期：從一期的第一天起，持有天數內的預測日都屬於這一期
fn periods<'a>(days: &[&'a str], hz: &BTreeMap<&str, i64>, pos: &HashMap<String, usize>) -> Vec<Vec<&'a str>> {
    let (mut out, mut cur, mut end) = (Vec::new(), Vec::new(), -1i64);
    for &d in days {
        let p = pos[d] as i64;
        if p >= end {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
            cur.push(d);
            end = p + hz[d];
        } else {
            cur.push(d);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// 以期為單位 bootstrap：實際可行機率 P(平均 > 0)、P(實際平均 ≥ 模型說的)，再依事先設定判定
fn judge(x: &[f64], e: f64) -> J {
    let n = x.len();
    let mut r = J::obj();
    r.set("periods", n);
    r.set("actual", if n > 0 { J::Num(np_mean(x)) } else { J::Null });
    r.set("expected", if n > 0 { J::Num(e) } else { J::Null });
    r.set("p_feasible", J::Null);
    r.set("p_vs_expected", J::Null);
    r.set("status", "累積中");
    if n < MIN_SHOW {
        return r;
    }
    // x[rng.integers(0, n, (B, n))].mean(axis=1)：一列一列抽，每列的平均
    let mut rng = Pcg64::new(20261202);
    let mut row = vec![0.0; n];
    let (mut above, mut reach) = (0usize, 0usize);
    for _ in 0..B {
        for v in row.iter_mut() {
            *v = x[rng.below(n as u64) as usize];
        }
        let m = np_mean(&row);
        above += usize::from(m > 0.0);
        reach += usize::from(m >= e);
    }
    let (pf, pv) = (above as f64 / B as f64, reach as f64 / B as f64);
    r.set("p_feasible", pf);
    r.set("p_vs_expected", pv);
    let status = if pv < 0.01 {
        "明顯低於預期"
    } else if n < MIN_JUDGE {
        "累積中（可參考）"
    } else if pv < 0.10 {
        "低於預期"
    } else if pf >= 0.80 {
        "實際確認有效"
    } else {
        "符合預期"
    };
    r.set("status", status);
    r
}

// ---------------------------------------------------------------- 預測對帳

struct Rec {
    date: String,
    id: String,
    horizon: i64,
    p: f64,
    /// 空值是 NaN
    base: f64,
    /// 還沒對帳是 NaN
    outcome: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Typ {
    Market,
    Spread,
    One,
}

/// 當天的結果與模型說的（事先設定的表）。g 只含已對帳的列
fn day_stat(g: &[&Rec], typ: Typ) -> Option<(f64, f64)> {
    let p: Vec<f64> = g.iter().map(|r| r.p).collect();
    let y: Vec<f64> = g.iter().map(|r| r.outcome).collect();
    let b: Vec<f64> = g.iter().map(|r| r.base).collect();
    match typ {
        Typ::Market => {
            if b.iter().any(|v| v.is_nan()) {
                return None;
            }
            let gain: Vec<f64> = (0..p.len()).map(|i| (b[i] - y[i]) * (b[i] - y[i]) - (p[i] - y[i]) * (p[i] - y[i])).collect();
            let said: Vec<f64> = (0..p.len()).map(|i| (p[i] - b[i]) * (p[i] - b[i])).collect();
            Some((np_mean(&gain), np_mean(&said)))
        }
        Typ::Spread => {
            // np.argsort(p, kind="stable")：一樣大時照原本的順序
            let mut o: Vec<usize> = (0..p.len()).collect();
            o.sort_by(|&i, &j| p[i].partial_cmp(&p[j]).unwrap_or(std::cmp::Ordering::Equal));
            let (lo, hi) = o.split_at(o.len() / 2);
            let pick = |idx: &[usize], v: &[f64]| mean_or_nan(&idx.iter().map(|&i| v[i]).collect::<Vec<_>>());
            Some((pick(hi, &y) - pick(lo, &y), pick(hi, &p) - pick(lo, &p)))
        }
        Typ::One => {
            if b.iter().any(|v| v.is_nan()) {
                return None;
            }
            let (mp, my, mb) = (np_mean(&p), np_mean(&y), np_mean(&b));
            let s = if mp >= mb { 1.0 } else { -1.0 };
            Some((s * (my - mb), (mp - mb).abs()))
        }
    }
}

/// 一天內不同的數字有幾個（pandas 的 nunique：0.0 和 -0.0 算同一個）
fn nunique(v: impl Iterator<Item = f64>) -> usize {
    let mut v: Vec<f64> = v.filter(|x| !x.is_nan()).collect();
    v.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    v.dedup_by(|a, b| a == b);
    v.len()
}

fn ledger_items(con: &Connection, ctx: &Ctx) -> Result<Vec<J>> {
    // SELECT * FROM prediction_log：這張表照主鍵（date、kind、id）存，Python 讀出來就是這個順序
    let mut st = con.prepare("SELECT date, kind, id, horizon, p, base, outcome FROM prediction_log ORDER BY date, kind, id")?;
    let rows = st.query_map([], |r| {
        Ok((
            r.get::<_, String>(1)?,
            Rec {
                date: r.get(0)?,
                id: r.get(2)?,
                horizon: r.get(3)?,
                p: r.get(4)?,
                base: r.get::<_, Option<f64>>(5)?.unwrap_or(f64::NAN),
                outcome: r.get::<_, Option<f64>>(6)?.unwrap_or(f64::NAN),
            },
        ))
    })?;
    let mut order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<Rec>> = HashMap::new();
    for row in rows {
        let (kind, rec) = row?;
        if !ctx.pos.contains_key(&rec.date) {
            continue;
        }
        if !groups.contains_key(&kind) {
            order.push(kind.clone());
        }
        groups.entry(kind).or_default().push(rec);
    }
    let last = ctx.last;
    let latest = groups.values().flatten().map(|r| ctx.pos[&r.date]).max().unwrap_or(last);
    let mut items = Vec::new();
    // groupby("kind", sort=False)：照第一次出現的順序
    for kind in &order {
        let g = &groups[kind];
        let market = g.iter().all(|r| r.id == "TAIEX");
        let mut per_day: BTreeMap<&str, Vec<&Rec>> = BTreeMap::new();
        for r in g {
            per_day.entry(r.date.as_str()).or_default().push(r);
        }
        let varies = per_day.values().any(|v| nunique(v.iter().map(|r| r.p)) > 1)
            && per_day.values().map(Vec::len).max().unwrap_or(0) >= 4;
        let typ = if market {
            Typ::Market
        } else if varies {
            Typ::Spread
        } else {
            Typ::One
        };
        let hz: BTreeMap<&str, i64> =
            per_day.iter().map(|(d, v)| (*d, v.iter().map(|r| r.horizon).max().expect("有紀錄"))).collect();
        let days: Vec<&str> = hz.keys().copied().collect();
        let res: Vec<&Rec> = g.iter().filter(|r| !r.outcome.is_nan()).collect();
        let mut res_day: BTreeMap<&str, Vec<&Rec>> = BTreeMap::new();
        for r in &res {
            res_day.entry(r.date.as_str()).or_default().push(r);
        }
        let stats: BTreeMap<&str, (f64, f64)> =
            res_day.iter().filter_map(|(d, gd)| day_stat(gd, typ).map(|s| (*d, s))).collect();
        // 大盤 t+h 收盤對答案；個股 t+1+h 開盤（prediction_ledger.due_index）
        let due_index = |i: usize, h: i64| i as i64 + h + if market { 0 } else { 1 };
        let done: Vec<Vec<&str>> = periods(&days, &hz, &ctx.pos)
            .into_iter()
            .filter(|q| {
                let l = q[q.len() - 1];
                due_index(ctx.pos[l], hz[l]) <= last as i64 && q.iter().any(|d| stats.contains_key(d))
            })
            .collect();
        let part = |q: &[&str], k: usize| -> f64 {
            np_mean(&q.iter().filter_map(|d| stats.get(d).map(|s| if k == 0 { s.0 } else { s.1 })).collect::<Vec<_>>())
        };
        let x: Vec<f64> = done.iter().map(|q| part(q, 0)).collect();
        let e = if done.is_empty() { 0.0 } else { np_mean(&done.iter().map(|q| part(q, 1)).collect::<Vec<_>>()) };
        let overdue: Vec<&Rec> = g
            .iter()
            .filter(|r| r.outcome.is_nan() && ctx.pos[&r.date] as i64 + r.horizon + if market { 0 } else { 1 } + OVERDUE <= last as i64)
            .collect();
        let horizon = *hz.values().max().expect("有紀錄");
        let mut item = J::obj();
        item.set("group", if market { "大盤機率" } else { "個股名單" });
        item.set("name", kind.as_str());
        item.set("type", match typ {
            Typ::Market => "market",
            Typ::Spread => "spread",
            Typ::One => "one",
        });
        item.set("horizon", horizon);
        item.set("first", days[0]);
        item.set("resolved", res.len());
        item.set("pending", g.iter().filter(|r| r.outcome.is_nan()).count());
        item.set("overdue", overdue.len());
        item.set("overdue_examples", overdue.iter().take(5).map(|r| format!("{} {}", r.date, r.id)).collect::<Vec<String>>());
        item.update(judge(&x, e));
        if !res.is_empty() {
            let mp = np_mean(&res.iter().map(|r| r.p).collect::<Vec<_>>());
            let ar = np_mean(&res.iter().map(|r| r.outcome).collect::<Vec<_>>());
            let mb = nanmean(&res.iter().map(|r| r.base).collect::<Vec<_>>());
            item.set("mean_p", mp);
            item.set("actual_rate", ar);
            item.set("base", if mb.is_nan() { J::Null } else { J::Num(mb) });
            let actual = item.get("actual").f64();
            match typ {
                Typ::Market => {
                    let usual = if mb.is_nan() { String::new() } else { format!("（平常 {}）", pct(mb, 0, false)) };
                    item.set("compare", format!("平均說 {}，實際發生 {}{usual}", pct(mp, 0, false), pct(ar, 0, false)));
                }
                Typ::Spread if !item.get("actual").is_null() => {
                    let a = actual.unwrap_or(f64::NAN);
                    let ex = item.get("expected").f64().unwrap_or(f64::NAN);
                    item.set(
                        "compare",
                        format!(
                            "看好的一半，實際發生的比例比另一半{} {} 個百分點（模型說高 {} 個百分點）",
                            if a >= 0.0 { "高" } else { "低" },
                            fixed(a.abs() * 100.0, 0, false),
                            fixed(ex * 100.0, 0, false)
                        ),
                    );
                }
                Typ::One if !mb.is_nan() => {
                    item.set(
                        "compare",
                        format!("實際發生 {}（平常 {}，模型說 {}）", pct(ar, 0, false), pct(mb, 0, false), pct(mp, 0, false)),
                    );
                }
                _ => {}
            }
        }
        let idle = latest as i64 - ctx.pos[days[days.len() - 1]] as i64;
        item.set("idle_days", idle);
        let periods_n = py_int(item.get("periods"), 0) as usize;
        if idle > 5 && item.get("status").str().unwrap_or("").starts_with("累積中") {
            // 名單或模型更換（例如「跑贏大盤」改成「跑贏加權指數」）、或只在特定情況才有的預測（例如高波動時期的反彈名單）
            item.set("status", format!("累積中（最近 {idle} 個交易日沒有新的預測）"));
        } else if periods_n < MIN_JUDGE {
            // 持有到下次到期的名單（每天的持有天數不同）：第一期到第一個到期日，之後一期約是一個到期週期（21 個交易日）
            // 每天固定天數的機會（轉折、線圖比對等）：一期就是那個天數，例如四種走勢 30 個交易日
            let fixed_days = SELF_RESOLVED.iter().any(|k| kind.contains(k));
            let varies_h = nunique(g.iter().map(|r| r.horizon as f64)) > 1;
            let length = if fixed_days {
                horizon
            } else if varies_h || horizon > 20 {
                21
            } else {
                horizon
            };
            item.set("ready_by", ctx.eta(days[0], hz[days[0]] + (MIN_JUDGE as i64 - 1) * length + 1));
        }
        items.push(item);
    }
    Ok(items)
}

// ---------------------------------------------------------------- 燈號

fn cal_dates(ctx: &Ctx) -> Result<Vec<NaiveDate>> {
    ctx.cal.iter().map(|d| d.parse::<NaiveDate>().with_context(|| format!("日期 {d}"))).collect()
}

/// 個股趨勢（2026-12-07 以前的燈號）：上漲趨勢比下跌趨勢之後 20 個交易日的報酬差（含息還原、t+1 開盤進出；基準相同所以相減後抵銷）。
/// light_log 的 state 一直是趨勢（1 上漲、−1 下跌）；2026-12-08 起燈號改成只說未來的機會（docs/preregistration/future_lights.md），
/// 新燈號的好壞看換算用的機會的對帳（個股 20 日後上漲），這一項照原本的方法繼續量趨勢
fn stock_light_item(con: &Connection, ctx: &Ctx, data_dir: &Path) -> Result<J> {
    let tj = J::read(&data_dir.join(STOCK_TURNING_FILE))?;
    let expected = tj.get("light_validation").get("多頭比空頭").get("平均差").clone();
    let mut item = J::obj();
    item.set("group", "燈號");
    item.set("name", "個股趨勢（12-07 以前的燈號）：上漲趨勢比下跌趨勢（之後一個月）");
    item.set("type", "light");
    item.set("horizon", LIGHT_H);
    item.set("expected_backtest", expected.clone());
    item.update(judge(&[], 0.0));
    // 名單範圍放大以後（2026-12-23 起）多記的股票不算：過去平均多少是用選股範圍的股票算的
    let inside = if table_exists(con, "stock_panel")? {
        format!("AND (date < '{}' OR EXISTS (SELECT 1 FROM stock_panel p WHERE p.date = light_log.date AND p.stock_id = light_log.id))", live::RANGE_FROM)
    } else {
        String::new()
    };
    let mut st = con.prepare(&format!("SELECT date, id, state FROM light_log WHERE id != 'TAIEX' {inside} ORDER BY date, id"))?;
    let mut lg: Vec<(String, String, i64)> = Vec::new();
    for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, i64>(2)?)))? {
        let row = row?;
        if ctx.pos.contains_key(&row.0) {
            lg.push(row);
        }
    }
    if lg.is_empty() {
        item.set("compare", "從下一次每日更新開始記錄");
        return Ok(item);
    }
    let mut ids: Vec<String> = lg.iter().map(|r| r.1.clone()).collect();
    ids.sort();
    ids.dedup();
    let start = format!("{}-01-01", START[..4].parse::<i32>()? - 1);
    let rt = Returns::new_from(con, &ids, &cal_dates(ctx)?, &start)?;
    let last = ctx.last;
    let mut by_day: BTreeMap<&str, Vec<&(String, String, i64)>> = BTreeMap::new();
    for r in &lg {
        by_day.entry(r.0.as_str()).or_default().push(r);
    }
    let mut stats: BTreeMap<&str, f64> = BTreeMap::new();
    for (d, g) in &by_day {
        let i = ctx.pos[*d];
        if i + 1 + LIGHT_H > last {
            continue;
        }
        let r: Vec<f64> = g.iter().map(|x| rt.hold(&x.1, i, LIGHT_H)).collect();
        let side = |s: i64| -> Vec<f64> { g.iter().zip(&r).filter(|(x, _)| x.2 == s).map(|(_, v)| *v).collect() };
        let (bull, bear) = (side(1), side(-1));
        if bull.iter().any(|v| v.is_finite()) && bear.iter().any(|v| v.is_finite()) {
            stats.insert(d, nanmean(&bull) - nanmean(&bear));
        }
    }
    let days: Vec<&str> = by_day.keys().copied().collect();
    // 相隔 20 個交易日的兩天，持有期間只共用一個開盤價，不重疊
    let hz: BTreeMap<&str, i64> = days.iter().map(|d| (*d, LIGHT_H as i64)).collect();
    let done: Vec<Vec<&str>> = periods(&days, &hz, &ctx.pos)
        .into_iter()
        .filter(|q| ctx.pos[q[q.len() - 1]] + LIGHT_H < last && q.iter().any(|d| stats.contains_key(d)))
        .collect();
    let x: Vec<f64> =
        done.iter().map(|q| np_mean(&q.iter().filter_map(|d| stats.get(d).copied()).collect::<Vec<_>>())).collect();
    let e = expected.f64().unwrap_or(0.0);
    item.set("first", days[0]);
    item.set("resolved", stats.len());
    item.set("pending", days.len() - stats.len());
    item.set("overdue", 0);
    item.update(judge(&x, e));
    let compare = match item.get("actual").f64() {
        Some(a) if !item.get("actual").is_null() => format!(
            "上漲趨勢的股票比下跌趨勢的{}賺 {}（過去平均多 {}）",
            if a >= 0.0 { "多" } else { "少" },
            pct(a.abs(), 2, false),
            pct(e, 2, false)
        ),
        _ => format!("已記錄 {} 天，第一批 {LIGHT_H} 個交易日後對答案（過去平均多 {}）", days.len(), pct(e, 2, false)),
    };
    item.set("compare", compare);
    if (py_int(item.get("periods"), 0) as usize) < MIN_JUDGE {
        item.set("ready_by", ctx.eta(days[0], (MIN_JUDGE * LIGHT_H + 1) as i64));
    }
    Ok(item)
}

/// 大盤趨勢規則（2026-12-07 以前的大盤燈號，R3 漲跌 10% 轉折）：依規則持有 0050／00632R／空手（t 日收盤後決定、t+1 開盤換），
/// 和一直持有 0050 比較。只描述。light_log 的 holding 一直是這個規則的持有；燈號 2026-12-08 起改成只說未來 5 天的機會
fn market_light(con: &Connection, ctx: &Ctx) -> Result<J> {
    let mut st = con.prepare("SELECT date, light, state, holding FROM light_log WHERE id = 'TAIEX' ORDER BY date")?;
    let mut lg: Vec<(String, String, i64, Option<String>)> = Vec::new();
    for row in st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))? {
        let row = row?;
        if ctx.pos.contains_key(&row.0) {
            lg.push(row);
        }
    }
    let mut out = J::obj();
    if lg.is_empty() {
        out.set("days", 0);
        out.set("note", "從下一次每日更新開始記錄");
        return Ok(out);
    }
    let start = format!("{}-01-01", START[..4].parse::<i32>()? - 1);
    let rt = Returns::new_from(con, &["0050".to_string(), "00632R".to_string()], &cal_dates(ctx)?, &start)?;
    // 持有：None = Python 的 None（還沒有）；Some(None) = 資料庫是空值（pandas 讀成 NaN）
    let held: HashMap<&str, Option<&str>> = lg.iter().map(|r| (r.0.as_str(), r.3.as_deref())).collect();
    let (first, last) = (ctx.pos[&lg[0].0], ctx.last);
    let mut cur: Option<Option<&str>> = None;
    let (mut follow, mut bench, mut hist) = (Vec::new(), Vec::new(), Vec::new());
    for k in first..last.saturating_sub(1).max(first) {
        // 沒有記錄的日子（每日更新失敗）沿用前一天的持有
        if let Some(h) = held.get(ctx.cal[k].as_str()) {
            cur = Some(*h);
        }
        hist.push(cur);
        let b = rt.hold("0050", k, 1);
        let f = match cur {
            Some(Some(s)) if s == "0050" || s == "00632R" => rt.hold(s, k, 1),
            _ => 0.0,
        };
        if b.is_finite() && f.is_finite() {
            follow.push(f);
            bench.push(b);
        }
    }
    // Python 的 a != b：NaN 和任何值都不相等
    let differ = |a: &Option<Option<&str>>, b: &Option<Option<&str>>| match (a, b) {
        (None, None) => false,
        (Some(Some(x)), Some(Some(y))) => x != y,
        _ => true,
    };
    let switches = hist.windows(2).filter(|w| differ(&w[0], &w[1])).count();
    let today = &lg[lg.len() - 1];
    out.set("days", follow.len());
    out.set("first", lg[0].0.as_str());
    out.set("light_today", today.1.as_str());
    out.set("holding_today", match &today.3 {
        Some(s) => J::Str(s.clone()),
        None => J::Num(f64::NAN),
    });
    out.set("trend_today", match today.2 {
        1 => "上漲趨勢",
        -1 => "下跌趨勢",
        _ => "空手",
    });
    out.set("switches", switches);
    out.set("note", "這個規則一年只換幾次，要好幾年才看得出好壞，這裡只記錄。");
    if !follow.is_empty() {
        // np.prod：從頭依序相乘
        let prod = |v: &[f64]| v.iter().fold(1.0f64, |acc, x| acc * (1.0 + x)) - 1.0;
        out.set("follow", prod(&follow));
        out.set("hold_0050", prod(&bench));
    }
    Ok(out)
}

// ---------------------------------------------------------------- 紙上交易、權證

fn table_exists(con: &Connection, t: &str) -> Result<bool> {
    Ok(con.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1", [t], |r| r.get::<_, i64>(0))? > 0)
}

/// 紙上交易各策略：沿用原規則（滿 12 期、可行機率 < 30% 淘汰），只顯示進度
fn paper_items(con: &Connection, ctx: &Ctx, data_dir: &Path) -> Result<Vec<J>> {
    let path = data_dir.join(PAPER_FILE);
    if !path.exists() {
        return Ok(Vec::new());
    }
    let d = J::read(&path)?;
    let (mut first, mut hold) = (HashMap::new(), HashMap::new());
    if table_exists(con, "paper_signals")? {
        let mut st = con.prepare("SELECT strategy, MIN(signal_date), MAX(hold_days) FROM paper_signals GROUP BY strategy")?;
        for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?, r.get::<_, Option<i64>>(2)?)))? {
            let (k, f, h) = row?;
            if let Some(f) = f {
                first.insert(k.clone(), f);
            }
            hold.insert(k, h);
        }
    }
    let mut out = Vec::new();
    for (k, meta) in d.get("strategies").entries() {
        let r = d.get("results").get(k);
        let n = py_int(&get_or(r, "已完成期數", J::Int(0)), 0);
        let mut item = J::obj();
        item.set("name", k.as_str());
        item.set("version", meta.get("version"));
        item.set("periods", n);
        item.set("holding", py_int(&get_or(r, "持有中", J::Int(0)), 0));
        item.set("mean", r.get("每期平均"));
        item.set("cum", r.get("累計淨報酬"));
        item.set("p_feasible", r.get("可行機率"));
        item.set("history_feasibility", meta.get("history_feasibility"));
        item.set("retired", meta.get("retired").truthy());
        let h = hold.get(k).copied().flatten();
        if k == "B" {
            item.set("note", "只在大盤特別會漲跌的時期才有名單");
        } else if let (true, Some(f), Some(h)) = (n < 12, first.get(k), h.filter(|h| *h != 0)) {
            // 每月換股的策略一期約 21 個交易日
            item.set("ready_by", ctx.eta(f, 12 * if h >= 12 { 21 } else { h }));
        }
        out.push(item);
    }
    Ok(out)
}

const VOL_ITEM: &str = "大盤一個月的漲跌幅度：照選擇權價格修正，比原本的算法準";

/// 大盤一個月的漲跌幅度（docs/preregistration/market_intraday_vol.md 問題 B）：照選擇權價格修正以後，誤差比風險模型原本的少多少。
/// `said`：每晚記下的那一天 →（新的、原本的）誤差，還不知道答案的是 None；還沒開始記就沒有這一項
fn vol_item(said: &BTreeMap<NaiveDate, Option<(f64, f64)>>, ctx: &Ctx) -> Option<J> {
    let said: BTreeMap<String, Option<(f64, f64)>> = said.iter().map(|(d, v)| (d.to_string(), *v)).filter(|(d, _)| ctx.pos.contains_key(d)).collect();
    let days: Vec<&str> = said.keys().map(String::as_str).collect();
    let first = *days.first()?;
    let hz: BTreeMap<&str, i64> = days.iter().map(|d| (*d, marketvol::DAYS as i64)).collect();
    let mean = |v: &[f64]| np_mean(v);
    let x: Vec<f64> = periods(&days, &hz, &ctx.pos)
        .into_iter()
        .filter_map(|q| q.iter().map(|d| said[*d].map(|(new, old)| old - new)).collect::<Option<Vec<f64>>>())
        .map(|v| mean(&v))
        .collect();
    let known: Vec<(f64, f64)> = said.values().flatten().copied().collect();
    // 兩段考試裡進步比較小的那一段
    let mut item = J::obj();
    item.set("group", "大盤");
    item.set("name", VOL_ITEM);
    item.set("type", "vol");
    item.set("horizon", marketvol::DAYS);
    item.set("expected_backtest", marketvol::EXAM_GAIN);
    item.update(judge(&x, marketvol::EXAM_GAIN));
    item.set("first", first);
    item.set("resolved", known.len());
    item.set("pending", days.len() - known.len());
    item.set("overdue", 0);
    let exam = format!("考試時少 {:.0}～{:.0}%", 100.0 * marketvol::EXAM.first.2, 100.0 * marketvol::EXAM.second.2);
    let (new, old) = known.iter().fold((0.0, 0.0), |s, v| (s.0 + v.0, s.1 + v.1));
    item.set("compare", if known.is_empty() {
        format!("已記錄 {} 天，第一批 {} 個交易日後對答案（{exam}）", days.len(), marketvol::DAYS)
    } else {
        format!(
            "{} 天的平均誤差比原本{} {:.0}%（{exam}）；滿 {} 天時比較大就換回原本的",
            known.len(),
            if new <= old { "少" } else { "多" },
            100.0 * (new / old - 1.0).abs(),
            marketvol::ENOUGH
        )
    });
    if (py_int(item.get("periods"), 0) as usize) < MIN_JUDGE {
        item.set("ready_by", ctx.eta(first, (MIN_JUDGE * marketvol::DAYS) as i64));
    }
    Some(item)
}

/// 新名單比以前的名單準多少：檢驗裡全部年份的（比 2021 年以後的小，取小的）
fn better() -> f64 {
    live::TESTED.half() - live::OLD_TESTED.half()
}

/// 要不要換回以前的名單（docs/preregistration/stock_range_300.md 的「換回來的條件」，2026-12-23 還沒有任何結果時寫好）：
/// `days` 天兩張名單都有答案、新的平均多準 `gain`
fn switch_back(days: usize, gain: f64) -> &'static str {
    if (days >= 100 && gain < 0.0) || (days >= 50 && gain < -0.08) {
        "照事先寫好的條件，該換回以前的名單"
    } else if days >= 100 {
        "照事先寫好的條件，留著新的"
    } else {
        "還不能判斷要不要換回來（至少要 50 天）"
    }
}

/// 核心 AI 的名單（`from` 起，從成交金額前 300 名裡挑；docs/preregistration/stock_range_300.md）：看好、不看好 10 檔一個月後上漲的比例和同一天全部股票的比。
/// 預期用檢驗裡 2021 年以後的（比全部年份小）。上漲的算法和檢驗時一樣：20 個交易日後還原除權息的收盤價比較高。
/// 續看的（docs/preregistration/stock_list_buffer.md）另外一項，兩邊一起算：看好的多漲、不看好的少漲，平均多好。
/// 再來和在旁邊繼續記的以前的名單（約 100 檔裡挑，[`live::SHADOW`]）比：兩張都有答案的日子，新的準多少。
/// 最後一項是核心 AI 自己寫的公式（docs/preregistration/stock_think_live.md）：加上去的名次比只用原本的核心 AI 準多少
fn rank_items(con: &Connection, ctx: &Ctx, from: NaiveDate) -> Result<Vec<J>> {
    let since = from.to_string();
    let mut all = live::outcomes(con, live::LOG)?;
    all.retain(|d, _| *d >= since);
    let old = live::outcomes(con, live::SHADOW)?;
    let (think, core) = (live::outcomes(con, night::THINK_LOG)?, live::outcomes(con, night::CORE_LOG)?);
    // 換範圍好不好，用只有核心 AI 的名次比：名單加上自己寫的公式以後，兩件事才不會混在一起
    let mut range = all.clone();
    range.extend(core.iter().filter(|(d, _)| **d >= since).map(|(d, o)| (d.clone(), *o)));
    let none = BTreeMap::new();
    // 哪些日子有續看的（第一天沒有）
    let kept: HashSet<String> = keep::history(con, None)?
        .into_iter()
        .filter(|(_, s)| s.iter().any(|h| h.len() > lists::N))
        .map(|(d, _)| d.to_string())
        .collect();
    let due = |d: &str| ctx.pos[d] + LIGHT_H <= ctx.last;
    let t = &TESTED_RECENT;
    let mut out = Vec::new();
    type Gain = fn(&Outcome, Option<&Outcome>) -> Option<f64>;
    let over: Gain = |o, other| Some(o.half() - other?.half());
    for (name, word, expected, mine, other, gain) in [
        ("核心 AI 看好的 10 檔：比同一天全部股票容易漲（一個月後）", "多", t.top_up - t.all_up, &all, &none, (|o, _| Some(o.top - o.all)) as Gain),
        ("核心 AI 不看好的 10 檔：比同一天全部股票不容易漲（一個月後）", "少", t.all_up - t.bottom_up, &all, &none, |o, _| Some(o.all - o.bottom)),
        (KEPT_ITEM, "好", KEEP_TESTED.gain_recent, &all, &none, |o, _| o.kept),
        (SHADOW_ITEM, "準", better(), &range, &old, over),
        (THINK_ITEM, "準", night::EXAM_GAIN, &think, &core, over),
    ] {
        let two = [SHADOW_ITEM, THINK_ITEM].contains(&name);
        let days: Vec<&str> = mine
            .keys()
            .map(String::as_str)
            .filter(|d| ctx.pos.contains_key(*d) && (name != KEPT_ITEM || kept.contains(*d)) && (!two || other.contains_key(*d)))
            .collect();
        let hz: BTreeMap<&str, i64> = days.iter().map(|d| (*d, LIGHT_H as i64)).collect();
        let stats: BTreeMap<&str, f64> = days
            .iter()
            .filter_map(|d| Some((*d, gain(mine[*d].as_ref()?, other.get(*d).and_then(Option::as_ref))?)))
            .collect();
        let x: Vec<f64> = periods(&days, &hz, &ctx.pos)
            .into_iter()
            .filter(|q| due(q[q.len() - 1]) && q.iter().any(|d| stats.contains_key(d)))
            .map(|q| np_mean(&q.iter().filter_map(|d| stats.get(d).copied()).collect::<Vec<_>>()))
            .collect();
        let mut item = J::obj();
        item.set("group", "名單");
        item.set("name", name);
        item.set("type", "rank");
        item.set("horizon", LIGHT_H);
        item.set("expected_backtest", expected);
        item.update(judge(&x, expected));
        if days.is_empty() {
            item.set("compare", "從下一次每日更新開始記錄");
            out.push(item);
            continue;
        }
        item.set("first", days[0]);
        item.set("resolved", stats.len());
        item.set("pending", days.len() - stats.len());
        item.set("overdue", 0);
        let points = |v: f64| format!("{:.1} 個百分點", v * 100.0);
        let compare = match item.get("actual").f64() {
            Some(a) if name == KEPT_ITEM => format!(
                "照看好、不看好的方向，比同一天全部股票{} {}（檢驗時 2021 年以後好 {}）",
                if a >= 0.0 { "好" } else { "差" },
                points(a.abs()),
                points(expected)
            ),
            Some(a) if name == SHADOW_ITEM => {
                // 條件看的是每一天平均（不是每一期），和事先寫的一樣
                let every = np_mean(&stats.values().copied().collect::<Vec<_>>());
                format!(
                    "看好和不看好分得比以前的名單{} {}（檢驗時準 {}）；{}",
                    if a >= 0.0 { "準" } else { "不準" },
                    points(a.abs()),
                    points(expected),
                    switch_back(stats.len(), every)
                )
            }
            Some(a) if name == THINK_ITEM => format!(
                "看好和不看好分得比只用原本的核心 AI {} {}（考試時準 {}）；滿 {} 天、平均不比原來差就換上名單，換上以後變差會換回來",
                if a >= 0.0 { "準" } else { "不準" },
                points(a.abs()),
                points(expected),
                crate::stockthink::judge::TO_START
            ),
            Some(a) => format!(
                "上漲的比例比同一天全部股票{} {}，下跌的比例剛好反過來（檢驗時 2021 年以後{word} {}）",
                match (a >= 0.0, word) {
                    (true, w) => w,
                    (false, "多") => "少",
                    (false, _) => "多",
                },
                points(a.abs()),
                points(expected)
            ),
            None => format!(
                "已記錄 {} 天，第一批 {LIGHT_H} 個交易日後對答案（檢驗時{}{word} {}）",
                days.len(),
                if two { "" } else { " 2021 年以後" },
                points(expected)
            ),
        };
        item.set("compare", compare);
        if (py_int(item.get("periods"), 0) as usize) < MIN_JUDGE {
            item.set("ready_by", ctx.eta(days[0], (MIN_JUDGE * LIGHT_H) as i64));
        }
        out.push(item);
    }
    Ok(out)
}

/// 名單走到哪了：不用等一個月，每晚用收盤價算（只給人看，不拿來下結論、不拿來改模型）
fn soon(con: &Connection) -> Result<J> {
    let v = live::so_far(con, live::LOG)?;
    let mut out = J::obj();
    out.set("text", live::so_far_text(&v).as_deref().unwrap_or("名單從下一個交易日收盤開始，看得到走到哪。"));
    // 滿一個月的（2027-01-22 起）：和同一段時間放 0050 比
    out.set("done", live::done_text(&v).as_deref().unwrap_or(""));
    let row = |s: &live::Soon| {
        let mut x = J::obj();
        x.set("date", s.date.to_string().as_str());
        x.set("days", s.days);
        for (k, v) in [("top", Some(s.top)), ("bottom", Some(s.bottom)), ("all", Some(s.all)), ("etf", s.etf)] {
            x.set(k, v);
        }
        x
    };
    out.set("lists", J::Arr(v.iter().rev().filter(|s| s.days < crate::stockrank::data::H).map(row).collect()));
    Ok(out)
}

/// 續看的那一項（[`rank_items`]）
const KEPT_ITEM: &str = "核心 AI 續看的（進過名單、還在前 20 名）：照看好、不看好的方向，比同一天全部股票好（一個月後）";
/// 自己寫的公式那一層（[`rank_items`]）
const THINK_ITEM: &str = "名單加上核心 AI 自己寫的公式，比只用原本的核心 AI 準（一個月後）";
/// 和以前的名單比的那一項（[`rank_items`]）
const SHADOW_ITEM: &str = "新名單（成交金額前 300 名裡挑）比以前的名單（約 100 檔裡挑）準（一個月後）";

/// 權證組合與方向型權證：沿用原規則（滿 6 個月才算可行機率），顯示實際 vs 預估
fn warrant_items(con: &Connection) -> Result<Vec<J>> {
    // Python 版共用一個 default_rng(0)，先算方向型、再算權證組合
    let mut rng = Pcg64::new(0);
    let d = paper::dir_paper_summary(con, &mut rng)?;
    let combo = paper::paper_summary(con, &mut rng)?;
    // 方向型 2026-12-22 起由核心 AI 挑、放 15 天；之前的挑法（12-21 以前照方向機率挑、放 15 天，12-04 到 12-08 照虛線挑、放 15 天，
    // 12-03 以前照方向模型挑、放 20 天）各自另外列（照舊結算，不混在一起）
    let when = |rule: &str| match rule {
        "照方向機率挑" => "12-21 以前",
        "照虛線挑" => "12-04 到 12-08 ",
        "照方向模型挑" => "12-03 以前",
        _ => "",
    };
    let now = J::Obj(d.entries().iter().filter(|(k, _)| k != "olds").cloned().collect());
    let mut list: Vec<(String, J)> =
        vec![("權證組合（跨式）".into(), combo), ("方向型權證（核心 AI 挑、放 15 天）".into(), now)];
    for o in d.get("olds").arr() {
        let rule = pystr(o.get("rule"));
        let hold = if o.has("hold_days") { pystr(o.get("hold_days")) } else { "—".into() };
        list.push((format!("方向型權證（{}{rule}、放 {hold} 天）", when(&rule)), o.clone()));
    }
    let mut out = Vec::new();
    for (name, s) in list {
        if !s.truthy() || s.entries().is_empty() {
            continue;
        }
        let mut item = J::obj();
        item.set("name", name);
        item.set("settled", get_or(&s, "settled", J::Int(0)));
        item.set("holding", get_or(&s, "holding", J::Int(0)));
        item.set("pending", get_or(&s, "pending", J::Int(0)));
        item.set("failed", get_or(&s, "failed", J::Int(0)));
        for k in ["mean", "pred_mean", "win", "pred_p_win", "dir_ok", "pred_p_dir"] {
            item.set(k, s.get(k));
        }
        // 上市權證 2026-12-28 起沒有真的報價：用估計的價格結算的有幾筆
        item.set("estimated", get_or(&s, "estimated", J::Int(0)));
        item.set("months", get_or(&s, "months", J::Int(0)));
        item.set("p_feasible", s.get("feasibility"));
        if s.get("feasibility").is_null() && s.get("first_signal").truthy() {
            let f = pystr(s.get("first_signal"));
            let d: NaiveDate = f.get(..10).unwrap_or(&f).parse().with_context(|| format!("日期 {f}"))?;
            let ready = d.checked_add_months(Months::new(6)).context("日期")?;
            item.set("ready_by", ready.to_string());
        }
        out.push(item);
    }
    Ok(out)
}

// ---------------------------------------------------------------- 正式檢討日存檔

/// 正式檢討日當天（或之後第一次執行）存檔；已存的不再改動
fn milestones(con: &Connection, review: &J) -> Result<J> {
    con.execute_batch(SNAP_SCHEMA)?;
    let today = taipei_today().to_string();
    let mut have: HashMap<String, (String, String, J)> = HashMap::new();
    let mut st = con.prepare("SELECT milestone, taken_on, data_as_of, review FROM live_review_snapshots")?;
    for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?)))? {
        let (m, t, a, text) = row?;
        let snap: J = serde_json::from_str(&text).with_context(|| format!("{m} 的存檔讀不懂"))?;
        have.insert(m, (t, a, snap));
    }
    let as_of = pystr(review.get("as_of"));
    let mut out = Vec::new();
    for (name, date) in MILESTONES {
        if !have.contains_key(date) && today.as_str() >= date {
            con.execute(
                "INSERT INTO live_review_snapshots VALUES (?1, ?2, ?3, ?4, ?5)",
                (date, name, &today, &as_of, py_dumps(review, None)),
            )?;
            have.insert(date.to_string(), (today.clone(), as_of.clone(), review.clone()));
        }
        let mut m = J::obj();
        m.set("name", name);
        m.set("date", date);
        m.set("done", have.contains_key(date));
        if let Some((taken, data_as_of, snap)) = have.get(date) {
            m.set("taken_on", taken.as_str());
            m.set("data_as_of", data_as_of.as_str());
            // value_counts()：多的在前，一樣多時照第一次出現的順序
            let mut counts: Vec<(String, i64)> = Vec::new();
            for i in snap.get("items").arr() {
                let s = pystr(i.get("status"));
                match counts.iter_mut().find(|(k, _)| *k == s) {
                    Some(c) => c.1 += 1,
                    None => counts.push((s, 1)),
                }
            }
            counts.sort_by_key(|x| std::cmp::Reverse(x.1));
            m.set("status_counts", J::Obj(counts.into_iter().map(|(k, v)| (k, J::Int(v))).collect()));
            let flagged: Vec<String> = snap
                .get("items")
                .arr()
                .iter()
                .filter(|i| matches!(i.get("status").str(), Some("低於預期" | "明顯低於預期")) || i.get("overdue").truthy())
                .map(|i| pystr(i.get("name")))
                .collect();
            m.set("flagged", flagged);
        }
        out.push(m);
    }
    Ok(J::Arr(out))
}

// ---------------------------------------------------------------- 主程式

/// 算一次檢討，寫到 out（預設資料庫旁的 live_review.json），回傳寫出的內容
pub fn run(db: &Path, data_dir: &Path, out: &Path) -> Result<J> {
    let con = Connection::open(db).with_context(|| format!("開不了 {}", db.display()))?;
    con.busy_timeout(Duration::from_secs(120))?;
    con.execute_batch(PL_SCHEMA)?;
    con.execute_batch(LIGHT_SCHEMA)?;
    let cal: Vec<String> = con
        .prepare("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    anyhow::ensure!(!cal.is_empty(), "沒有加權指數的日 K");
    let hj = J::read(&data_dir.join(HOLIDAYS_FILE))?;
    let holidays = hj.get("holidays").arr().iter().filter_map(|d| d.str().and_then(|s| s.parse().ok())).collect();
    let ctx = Ctx {
        pos: cal.iter().enumerate().map(|(i, d)| (d.clone(), i)).collect(),
        last: cal.len() - 1,
        cal,
        holidays,
    };
    let mut items = ledger_items(&con, &ctx)?;
    items.push(stock_light_item(&con, &ctx, data_dir)?);
    items.extend(rank_items(&con, &ctx, live::RANGE_FROM)?);
    items.extend(vol_item(&marketvol::answers(db, data_dir)?, &ctx));
    let mut review = J::obj();
    review.set("as_of", ctx.cal[ctx.last].as_str());
    review.set("since", START);
    review.set("doc", DOC);
    review.set("items", J::Arr(items));
    review.set("soon", soon(&con)?);
    review.set("market_light", market_light(&con, &ctx)?);
    review.set("paper", J::Arr(paper_items(&con, &ctx, data_dir)?));
    review.set("warrants", J::Arr(warrant_items(&con)?));
    let ms = milestones(&con, &review)?;
    review.set("milestones", ms);
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, py_dumps(&review, Some(1))).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, out).with_context(|| format!("改不了名 {}", out.display()))?;
    Ok(review)
}

/// 印出來的摘要（和 Python 版一樣）
pub fn report(review: &J) -> Vec<String> {
    let mut lines = vec![format!("# 實際結果檢討（資料到 {}；{START} 起；事先設定 {DOC}）", pystr(review.get("as_of")))];
    let ms: Vec<String> = review
        .get("milestones")
        .arr()
        .iter()
        .map(|m| {
            format!(
                "{}（{}，{}）",
                pystr(m.get("date")),
                pystr(m.get("name")),
                if m.get("done").truthy() { "已存檔" } else { "未到" }
            )
        })
        .collect();
    lines.push(format!("正式檢討：{}", ms.join("、")));
    lines.push(format!("名單走到哪了：{}{}", pystr(review.get("soon").get("text")), pystr(review.get("soon").get("done"))));
    let pc = |v: &J| if v.is_null() { "—".to_string() } else { pct(v.f64().unwrap_or(f64::NAN), 0, false) };
    for i in review.get("items").arr() {
        let extra = if i.get("overdue").truthy() {
            let ex: Vec<String> = i.get("overdue_examples").arr().iter().map(pystr).collect();
            format!("｜到期未對帳 {} 筆：{}", pystr(i.get("overdue")), ex.join("、"))
        } else {
            String::new()
        };
        let ready = if i.get("ready_by").truthy() { format!("，約 {} 滿 10 期", pystr(i.get("ready_by"))) } else { String::new() };
        lines.push(format!(
            "- {}：{} 期（已對帳 {}、未到期 {}）｜{}｜實際可行機率 {}、P(實際 ≥ 模型說的) {}｜{}{ready}{extra}",
            pystr(i.get("name")),
            pystr(i.get("periods")),
            pystr(&get_or(i, "resolved", J::Int(0))),
            pystr(&get_or(i, "pending", J::Int(0))),
            if i.has("compare") { pystr(i.get("compare")) } else { "—".into() },
            pc(i.get("p_feasible")),
            pc(i.get("p_vs_expected")),
            pystr(i.get("status")),
        ));
    }
    let ml = review.get("market_light");
    if ml.get("days").truthy() {
        lines.push(format!(
            "- 大盤燈號：{} 天、切換 {} 次，依燈號 {}、一直持有 0050 {}（今天 {}、持有 {}）",
            pystr(ml.get("days")),
            pystr(ml.get("switches")),
            pct(ml.get("follow").f64().unwrap_or(f64::NAN), 2, true),
            pct(ml.get("hold_0050").f64().unwrap_or(f64::NAN), 2, true),
            pystr(ml.get("light_today")),
            pystr(ml.get("holding_today")),
        ));
    } else {
        lines.push(format!("- 大盤燈號：{}", if ml.has("note") { pystr(ml.get("note")) } else { String::new() }));
    }
    for p in review.get("paper").arr() {
        let ready = if p.get("ready_by").truthy() { format!("，約 {} 滿 12 期", pystr(p.get("ready_by"))) } else { String::new() };
        let note = if p.get("note").truthy() { format!("（{}）", pystr(p.get("note"))) } else { String::new() };
        lines.push(format!(
            "- 紙上交易 {}：已完成 {} 期、持有中 {}，可行機率 {}{ready}{note}",
            pystr(p.get("name")),
            pystr(p.get("periods")),
            pystr(p.get("holding")),
            pc(p.get("p_feasible")),
        ));
    }
    for w in review.get("warrants").arr() {
        let mean = if w.get("mean").is_null() {
            String::new()
        } else {
            format!(
                "，平均 {}（預估 {}）",
                pct(w.get("mean").f64().unwrap_or(f64::NAN), 1, true),
                pct(w.get("pred_mean").f64().unwrap_or(f64::NAN), 1, true)
            )
        };
        let ready = if w.get("ready_by").truthy() { format!("，約 {} 滿 6 個月", pystr(w.get("ready_by"))) } else { String::new() };
        let est = if w.get("estimated").truthy() { format!("（{} 筆用到估計的價格）", pystr(w.get("estimated"))) } else { String::new() };
        lines.push(format!(
            "- {}：已結算 {} 筆{est}、持有中 {}、待進場 {}{mean}{ready}",
            pystr(w.get("name")),
            pystr(w.get("settled")),
            pystr(w.get("holding")),
            pystr(w.get("pending")),
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn periods_group_overlapping_days() {
        let pos: HashMap<String, usize> = (0..10).map(|i| (format!("d{i}"), i)).collect();
        let days = ["d0", "d1", "d3", "d4", "d8"];
        let hz: BTreeMap<&str, i64> = days.iter().map(|d| (*d, 3)).collect();
        assert_eq!(periods(&days, &hz, &pos), vec![vec!["d0", "d1"], vec!["d3", "d4"], vec!["d8"]]);
    }

    mod expected {
        include!("livereview_expected.rs");
    }

    /// 拔靴法的判定、工作日推算、JSON 的兩種寫法：和 Python 版算出的答案（livereview_expected.rs）一模一樣
    #[test]
    fn judge_eta_and_json_match_python() {
        for (x, e, want) in expected::JUDGE {
            assert_eq!(py_dumps(&judge(x, *e), None), *want);
        }
        let ctx = Ctx {
            cal: Vec::new(),
            pos: HashMap::new(),
            last: 0,
            holidays: expected::HOLIDAYS.iter().map(|d| d.parse().unwrap()).collect(),
        };
        for (first, t, want) in expected::ETA {
            assert_eq!(ctx.eta(first, *t), *want, "{first} + {t}");
        }
        let mut v = J::obj();
        v.set("a", 1);
        v.set("b", J::Arr(vec![J::Num(1.5), J::Num(-0.0), J::Num(1e-5), J::Num(f64::NAN), J::Null, J::Bool(true)]));
        v.set("c", J::obj());
        v.set("d", J::Arr(Vec::new()));
        v.set("e", "引號\"斜線\\換行\n跳格\t\u{1}");
        let mut h = J::obj();
        h.set("h", 2);
        let mut f = J::obj();
        f.set("g", J::Arr(vec![h]));
        v.set("f", f);
        assert_eq!(py_dumps(&v, None), expected::DUMPS_COMPACT);
        assert_eq!(py_dumps(&v, Some(1)), expected::DUMPS_INDENT);
    }

    /// 大盤的漲跌幅度：每 20 個交易日算一期，少多少誤差是正的；還沒記就沒有這一項
    #[test]
    fn market_range_item() {
        use crate::stockrank::live::tests::date;
        let cal: Vec<String> = (0..60).map(date).collect();
        let ctx = Ctx { pos: cal.iter().enumerate().map(|(i, d)| (d.clone(), i)).collect(), last: cal.len() - 1, cal, holidays: HashSet::new() };
        assert!(vol_item(&BTreeMap::new(), &ctx).is_none());
        let day = |i: i64| date(i).parse::<NaiveDate>().unwrap();
        let mut said: BTreeMap<NaiveDate, Option<(f64, f64)>> = (45..50).map(|i| (day(i), None)).collect();
        let i = vol_item(&said, &ctx).unwrap();
        assert_eq!((i.get("resolved").f64(), i.get("pending").f64(), i.get("periods").f64()), (Some(0.0), Some(5.0), Some(0.0)));
        assert_eq!(i.get("compare").str(), Some("已記錄 5 天，第一批 20 個交易日後對答案（考試時少 17～24%）"));
        said.extend((5..35).map(|i| (day(i), Some((0.15, 0.20)))));
        let i = vol_item(&said, &ctx).unwrap();
        // 第 5～24 天一期、第 25～44 天的只到 34（都知道答案）又一期；45 起還不知道
        assert_eq!((i.get("resolved").f64(), i.get("pending").f64()), (Some(30.0), Some(5.0)));
        assert!((i.get("actual").f64().unwrap() - 0.05).abs() < 1e-12);
        assert_eq!(i.get("compare").str(), Some("30 天的平均誤差比原本少 25%（考試時少 17～24%）；滿 120 天時比較大就換回原本的"));
    }

    /// 核心 AI 名單的對帳：每 20 個交易日算一期，看好多漲、不看好少漲都是正的
    #[test]
    fn ai_list_items() {
        use crate::stockrank::live::tests::{date, sample};
        let ctx = |n: i64| {
            let cal: Vec<String> = (0..n).map(date).collect();
            Ctx { pos: cal.iter().enumerate().map(|(i, d)| (d.clone(), i)).collect(), last: cal.len() - 1, cal, holidays: HashSet::new() }
        };
        let from: NaiveDate = date(0).parse().unwrap();
        let rank_items = |con: &Connection, ctx: &Ctx| super::rank_items(con, ctx, from);
        let empty = rank_items(&Connection::open_in_memory().unwrap(), &ctx(5)).unwrap();
        assert!(empty.len() == 5 && empty.iter().all(|i| i.get("compare").str() == Some("從下一次每日更新開始記錄") && i.get("status").str() == Some("累積中")));
        // 第 0、5 天同一期（到第 25 天才算完）；第 21 天是下一期，還沒到期
        let items = rank_items(&sample(30, &[0, 5, 21]), &ctx(30)).unwrap();
        let get = |i: usize, k: &str| items[i].get(k).f64();
        assert_eq!((get(0, "periods"), get(0, "resolved"), get(0, "pending"), get(0, "actual")), (Some(1.0), Some(2.0), Some(1.0), Some(0.5)));
        assert_eq!(get(1, "actual"), Some(0.5));
        assert_eq!(items[0].get("compare").str(), Some("上漲的比例比同一天全部股票多 50.0 個百分點，下跌的比例剛好反過來（檢驗時 2021 年以後多 10.0 個百分點）"));
        assert_eq!(items[1].get("compare").str(), Some("上漲的比例比同一天全部股票少 50.0 個百分點，下跌的比例剛好反過來（檢驗時 2021 年以後少 7.6 個百分點）"));
        // 還沒到期：只說記了幾天、什麼時候有第一批
        let items = rank_items(&sample(10, &[0]), &ctx(10)).unwrap();
        assert!(items[0].get("compare").str().unwrap().starts_with("已記錄 1 天，第一批 20 個交易日後對答案"), "{:?}", items[0].get("compare"));
        assert!(items[0].get("ready_by").str().is_some());
        assert_eq!(items[2].get("compare").str(), Some("從下一次每日更新開始記錄"), "第一天沒有續看的");
        // 第 5 天：第 1 名（漲）換到第 11 名、最後一名（跌）換到倒數第 11 名，變成續看的
        let con = sample(30, &[0, 5]);
        for (a, b) in [(1, 11), (60, 50)] {
            for (x, y) in [(a, 999), (b, a), (999, b)] {
                con.execute("UPDATE stock_rank_log SET rank = ?2 WHERE date = ?3 AND rank = ?1", rusqlite::params![x, y, date(5)]).unwrap();
            }
        }
        let items = rank_items(&con, &ctx(30)).unwrap();
        assert_eq!((items[2].get("resolved").f64(), items[2].get("actual").f64(), items[0].get("resolved").f64()), (Some(1.0), Some(0.5), Some(2.0)));
        assert_eq!(items[3].get("compare").str(), Some("從下一次每日更新開始記錄"), "還沒有以前的名單可以比");
        assert_eq!(items[2].get("compare").str(), Some("照看好、不看好的方向，比同一天全部股票好 50.0 個百分點（檢驗時 2021 年以後好 7.6 個百分點）"));
        // 自己寫的公式那一層：兩種名次都記了才比；換範圍好不好改看只用核心 AI 的名次
        let con = sample(30, &[0, 5]);
        for (log, wrong) in [(night::THINK_LOG, false), (night::CORE_LOG, true), (live::SHADOW, true)] {
            con.execute_batch(&format!("CREATE TABLE {log} AS SELECT * FROM {};", live::LOG)).unwrap();
            if wrong {
                // 名次整個倒過來：看好的都跌、不看好的都漲
                con.execute(&format!("UPDATE {log} SET rank = 61 - rank"), []).unwrap();
            }
        }
        let items = rank_items(&con, &ctx(30)).unwrap();
        let of = |i: usize| (items[i].get("resolved").f64(), items[i].get("actual").f64());
        assert_eq!((of(3), of(4)), ((Some(2.0), Some(0.0)), (Some(2.0), Some(1.0))));
        let text = items[4].get("compare").str().unwrap();
        assert!(text.starts_with("看好和不看好分得比只用原本的核心 AI 準 100.0 個百分點（考試時準 1.4 個百分點）；滿 20 天"), "{text}");
    }

    #[test]
    fn formats_like_python() {
        assert_eq!(pct(0.125, 0, false), "12%");
        assert_eq!(pct(-0.0724328743545617, 2, true), "-7.24%");
        assert_eq!(pct(0.0198, 1, true), "+2.0%");
        assert_eq!(fixed(f64::NAN, 0, false), "nan");
        assert_eq!(pystr(&J::Num(15.0)), "15.0");
        assert_eq!(pystr(&J::Null), "None");
    }
}

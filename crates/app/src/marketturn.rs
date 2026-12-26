//! 大盤拐點燈號（`ml/turning_points.py` 的 Rust 版，2026-12-17；事先設定 docs/preregistration/turning_point_light.md，含修改 1–3）。
//!
//! 三個模組各自看市場，再一起決定拐點：價量（心法一）、乖離（心法二）、波動（心法三）。
//! 評分：使用者的及格標準（每個波段在谷底往上 20% 以內進場、山頂 80% 以上出場）；主要檢驗 2012–2022（模型為樣本外），參考 2023 起。
//! 燈號本身由 `fincial market-next5` 算好（market_next5.json），這裡只讀。結果寫入資料庫旁的 turning_points.json，
//! 兩個預警機率記進預測對帳，當天的燈號記進 light_log。
//!
//! 和 Python 版的差別：每年重新訓練的邏輯迴歸用 Rust 的牛頓法解到最佳解（scikit-learn 的 lbfgs 在收斂前就停，
//! 見 ml/train_parity.py 的說明），所以用到邏輯迴歸的數字（預警、乖離、型態 R5、會議 R6）和 Python 版差一點；
//! 其他（指標、轉折、規則 R1–R4v、回測、及格率、確認價位、轉向的機會）照 Python 的算法和順序。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, NaiveDate};
use rusqlite::{Connection, OpenFlags};

use crate::shape::adj_returns;
use crate::stockturn::frames::{self, Pivot};
use crate::stockturn::json::{J, py_dumps, py_fixed, py_pct, py_repr, py_text};
use crate::stockturn::ledger::{LedgerRow, record_lights_holding, record_rows};
use crate::stockturn::nprng::{Pcg64, boot_p};
use crate::stockturn::pd;
use crate::stockturn::probs::Calibration;

/// 資料庫旁的檔名
pub const FILE: &str = "turning_points.json";
/// 大盤燈號：Rust 每晚算的 5 天機會和燈號（fincial market-next5，在這一步之前跑）
const NEXT5_FILE: &str = "market_next5.json";
const CAL_FILE: &str = "live_calibration.json";
const TURN_CHECK: &str = "turn_probability_check.json";
/// 之後 5 個交易日：平常的上漲比例從這天算起（大盤燈號卡片，使用者 2026-12-07 要求）
const NEXT5_FROM: (i32, u32, u32) = (2010, 1, 1);
const OOS: i32 = 2012;
const PERIODS: [(&str, &str, &str); 2] = [("2012–2022（主要檢驗）", "2012-01-01", "2022-12-31"), ("2023 起（參考）", "2023-01-01", "2100-01-01")];
const KEY: &str = "2012–2022（主要檢驗）";
/// 部位每變動 1 個單位的成本（0050 → 00632R 為 2 個單位 = 0.2%）
const COST_UNIT: f64 = 0.001;
/// 00632R 上市前（2014-10）的模擬：0050 每日報酬的反向，每年扣 1%
const INV_FEE: f64 = 0.01;
/// 邏輯迴歸的 C（scikit-learn 的寫法）
const C_REG: f64 = 0.1;
/// ml/market_model.py 的 START：特徵從這天起
const FEATURE_START: (i32, u32, u32) = (2006, 2, 8);
const WARN_FEATS: [&str; 15] = [
    "twii_vol_20",
    "twii_vol_ratio",
    "twii_drawdown_250",
    "twii_gap_ma200",
    "twii_gap_ma60",
    "twii_ret_20",
    "foreign_net_20",
    "margin_chg_20",
    "opt_pc_oi",
    "opt_pc_volume_5",
    "fut_basis",
    "vix",
    "vix_chg_5",
    "sox_ret_20",
    "usd_twd_chg_20",
];
const PATTERN: [&str; 22] = [
    "ret5", "ret20", "ret60", "gap20", "gap60", "gap200", "dd60", "ru60", "pos60", "vr5_20", "vr20_60", "vol20", "nd5", "newlow", "newhigh",
    "dsl20", "dsh20", "f_upvol", "f_hold", "f_downvol", "f_nohigh", "f_shrinkbreak",
];
const BIAS: [&str; 14] = ["z20", "z60", "gap20", "gap60", "vr5_20", "vr20_60", "vmom", "ret5", "ret20", "vol20", "f_upvol", "f_nohigh", "f_downvol", "f_hold"];
const VOLM: [&str; 6] = ["z5", "z20m", "dd60s", "ru60s", "volreg", "sig"];
const FLAG_NAMES: [(&str, &str); 6] = [
    ("f_upvol", "價漲量增"),
    ("f_hold", "量縮不跌（之前有量縮價跌）"),
    ("f_downvol", "價跌量增"),
    ("f_nohigh", "量增不漲"),
    ("f_shrinkbreak", "量縮破底"),
    ("shrink_fall", "量縮價跌"),
];
/// 大盤的趨勢規則：2026-12-01 照事先登記選好（不加乖離模組），2026-12-02 起的實際紀錄跟著它，選好就不再換。
/// 前幾名幾乎打平（Calmar 0.166 和 0.167），照每晚的分數重選，資料補幾天就會在紀錄中途換規則
const R3: &str = "R3 漲跌 10% 轉折";
const WARN_DN: &str = "轉空預警（20 日內跌 ≥ 8%）";
const WARN_UP: &str = "轉多預警（20 日內漲 ≥ 8%）";
pub const KIND_DN: &str = "大盤 20 日內跌 ≥ 8%";
pub const KIND_UP: &str = "大盤 20 日內漲 ≥ 8%";

fn ymd(t: (i32, u32, u32)) -> NaiveDate {
    NaiveDate::from_ymd_opt(t.0, t.1, t.2).expect("日期")
}

fn day(s: &str) -> Option<NaiveDate> {
    NaiveDate::parse_from_str(s.get(..10).unwrap_or(s), "%Y-%m-%d").ok()
}

fn ds(d: NaiveDate) -> String {
    d.format("%Y-%m-%d").to_string()
}

fn fill0(v: &[f64]) -> Vec<f64> {
    v.iter().map(|x| if x.is_nan() { 0.0 } else { *x }).collect()
}

// ---------------------------------------------------------------- 資料與指標

/// 加權指數（成交量 > 0 的日子）、0050 與 00632R 的含息報酬（對齊加權指數的日子）
struct Data {
    dates: Vec<NaiveDate>,
    c: Vec<f64>,
    v: Vec<f64>,
    r50: Vec<f64>,
    r632: Vec<f64>,
}

fn load(con: &Connection) -> Result<Data> {
    let mut st = con.prepare("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date")?;
    let (mut dates, mut c, mut v) = (Vec::new(), Vec::new(), Vec::new());
    for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)))? {
        let (d, cl, vo) = row?;
        let Some(d) = day(&d) else { bail!("加權指數有看不懂的日期：{d}") };
        dates.push(d);
        c.push(cl);
        v.push(vo);
    }
    if dates.len() < 300 {
        bail!("加權指數的資料不夠（{} 天）", dates.len());
    }
    let a50 = adj_returns(con, "0050")?;
    let a632 = adj_returns(con, "00632R")?;
    let r50: Vec<f64> = dates.iter().map(|d| a50.get(&ds(*d)).copied().filter(|x| !x.is_nan()).unwrap_or(0.0)).collect();
    // 00632R 上市前用 0050 反過來、每年扣 1% 模擬
    let first632 = a632.keys().filter_map(|k| day(k)).min();
    let r632 = dates
        .iter()
        .zip(&r50)
        .map(|(d, r)| {
            if first632.is_some_and(|f| *d >= f) {
                a632.get(&ds(*d)).copied().filter(|x| !x.is_nan()).unwrap_or(0.0)
            } else {
                -r - INV_FEE / 252.0
            }
        })
        .collect();
    Ok(Data { dates, c, v, r50, r632 })
}

/// ml/turning_points.py 的 indicators()（個股燈號共用的那些在 frames::indicators，這裡補上大盤另外用的欄）
fn indicators(c: &[f64], v: &[f64]) -> HashMap<&'static str, Vec<f64>> {
    let n = c.len();
    let ind = frames::indicators(c, v);
    let mut d: HashMap<&'static str, Vec<f64>> = HashMap::new();
    for k in [
        "sig", "ret5", "ret20", "ret60", "gap20", "gap60", "gap200", "dd60", "ru60", "pos60", "vr5_20", "vr20_60", "vol20", "nd5", "newlow",
        "newhigh", "dsl20", "dsh20", "f_upvol", "f_hold", "f_downvol", "f_nohigh", "f_shrinkbreak", "shrink_fall", "z20", "z5", "dd60s",
        "volreg",
    ] {
        d.insert(k, ind.col(k).to_vec());
    }
    let sig = d["sig"].clone();
    let (s30, s20) = (30f64.sqrt(), 20f64.sqrt());
    let z60: Vec<f64> = (0..n).map(|i| d["gap60"][i] / (sig[i] * s30)).collect();
    let z20m: Vec<f64> = (0..n).map(|i| d["ret20"][i] / (sig[i] * s20)).collect();
    let ru60s: Vec<f64> = (0..n).map(|i| d["ru60"][i] / (sig[i] * s20)).collect();
    let v5 = pd::rolling_mean(v, 5);
    let v5s = pd::shift(&v5, 5);
    let vmom: Vec<f64> = (0..n).map(|i| v5[i] / v5s[i]).collect();
    d.insert("close", c.to_vec());
    d.insert("ma120", pd::rolling_mean(c, 120));
    d.insert("ma200", pd::rolling_mean(c, 200));
    d.insert("z60", z60);
    d.insert("z20m", z20m);
    d.insert("ru60s", ru60s);
    d.insert("vmom", vmom);
    d
}

/// 預警用的市場特徵（ml/market_model.py 的 load：資料庫裡 feature_values 的特徵組 market，2006-02-08 起），對齊加權指數的日子
fn warn_features(con: &Connection, dates: &[NaiveDate]) -> Result<Vec<Vec<f64>>> {
    let cols: String = con
        .query_row("SELECT columns FROM feature_sets WHERE name = 'market'", [], |r| r.get(0))
        .context("資料庫沒有特徵組 market，請先執行：fincial market-features")?;
    let known: Vec<&str> = cols.split(',').collect();
    let at: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let start = ymd(FEATURE_START);
    let mut out = vec![vec![f64::NAN; dates.len()]; WARN_FEATS.len()];
    let mut st = con.prepare("SELECT date, name, value FROM feature_values WHERE feature_set = 'market'")?;
    for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?)))? {
        let (d, name, v) = row?;
        let Some(j) = WARN_FEATS.iter().position(|f| *f == name) else { continue };
        if !known.contains(&name.as_str()) {
            continue;
        }
        let Some(d) = day(&d) else { continue };
        if d < start {
            continue;
        }
        if let Some(&i) = at.get(&d) {
            out[j][i] = v.unwrap_or(f64::NAN);
        }
    }
    Ok(out)
}

/// 轉折點：從低點漲 ≥ th 記低點、從高點跌 ≥ th 記高點
fn zigzag(c: &[f64], th: f64) -> Vec<Pivot> {
    frames::zigzag_var(c, &vec![th; c.len()]).1
}

/// 每天在所屬波段的位置（0 = 波段低點、1 = 高點）與該波段的確認日（訓練時只用已確認的波段）
fn swing_labels(c: &[f64], pts: &[Pivot]) -> (Vec<f64>, Vec<Option<usize>>) {
    let mut pos = vec![f64::NAN; c.len()];
    let mut conf = vec![None; c.len()];
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let (lo, hi) = if a.high { (b.price, a.price) } else { (a.price, b.price) };
        for k in a.at..=b.at {
            pos[k] = (c[k] - lo) / (hi - lo);
            conf[k] = Some(b.confirmed);
        }
    }
    (pos, conf)
}

/// 之後 h 天內（第 1–h 天）的最低或最高收盤，相對今天的漲跌；還沒滿 h 天的是 NaN。
/// 2026-12-22 以前最後幾天只看已經有的日子，還沒碰到門檻就算「沒發生」拿去訓練，今天的機會因此偏低
/// （12-21 漲超過 8% 算成 23%，應該是 31%；docs/preregistration/market_light_30d.md）。檢驗本來就只用滿天數的日子
fn fwd_ext(c: &[f64], h: usize, max: bool) -> Vec<f64> {
    let n = c.len();
    (0..n)
        .map(|i| {
            if i + h >= n {
                return f64::NAN;
            }
            let w = &c[i + 1..=i + h];
            let e = if max { w.iter().copied().fold(f64::NEG_INFINITY, f64::max) } else { w.iter().copied().fold(f64::INFINITY, f64::min) };
            e / c[i] - 1.0
        })
        .collect()
}

fn label(x: &[f64], f: impl Fn(f64) -> bool) -> Vec<f64> {
    x.iter().map(|&v| if v.is_nan() { f64::NAN } else { f64::from(u8::from(f(v))) }).collect()
}

// ---------------------------------------------------------------- 模型（每年 walk-forward）

/// 平均與標準差（pandas 的 mean、std：成對加總、ddof 1；標準差 0 換成 1）
fn standardize(x: &[&[f64]], rows: &[usize]) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len() as f64;
    x.iter()
        .map(|col| {
            let v: Vec<f64> = rows.iter().map(|&i| col[i]).collect();
            let m = pd::np_mean(&v);
            let sq: Vec<f64> = v.iter().map(|x| (m - x) * (m - x)).collect();
            let s = (pd::np_sum(&sq) / (n - 1.0)).sqrt();
            (m, if s == 0.0 { 1.0 } else { s })
        })
        .unzip()
}

struct Fit {
    mu: Vec<f64>,
    sd: Vec<f64>,
    b: f64,
    w: Vec<f64>,
    base: f64,
}

impl Fit {
    fn new(x: &[&[f64]], y: &[f64], rows: &[usize]) -> Fit {
        let (mu, sd) = standardize(x, rows);
        let z: Vec<Vec<f64>> = x.iter().enumerate().map(|(j, col)| rows.iter().map(|&i| (col[i] - mu[j]) / sd[j]).collect()).collect();
        let yy: Vec<f64> = rows.iter().map(|&i| y[i]).collect();
        let (b, w) = fincial_features::train::logistic_l2(&z, &yy, C_REG);
        Fit { mu, sd, b, w, base: pd::np_mean(&yy) }
    }

    /// 一列的機率（apply_live：1 / (1 + e^−(z·w + b))）
    fn p(&self, row: &[f64]) -> f64 {
        let dot: f64 = row.iter().zip(&self.mu).zip(&self.sd).zip(&self.w).map(|(((v, m), s), w)| (v - m) / s * w).sum();
        1.0 / (1.0 + (-(dot + self.b)).exp())
    }
}

/// 2012 起每年用之前的資料訓練、預測這一年（樣本外機率）與當時的歷史頻率。
/// usable：該列標籤在哪一天以後才知道（波段確認日）；horizon：標籤用到未來幾天
fn walk_forward(dates: &[NaiveDate], x: &[&[f64]], y: &[f64], usable: Option<&[Option<usize>]>, horizon: usize) -> (Vec<f64>, Vec<f64>) {
    let n = dates.len();
    let full = |i: usize| x.iter().all(|col| !col[i].is_nan());
    let ok: Vec<bool> = (0..n).map(|i| full(i) && !y[i].is_nan()).collect();
    let (mut p, mut base) = (vec![f64::NAN; n], vec![f64::NAN; n]);
    let last_year = dates.iter().map(|d| d.year()).max().unwrap_or(OOS);
    for year in OOS..=last_year {
        let cut = ymd((year, 1, 1));
        let next = ymd((year + 1, 1, 1));
        let k = dates.partition_point(|d| *d < cut);
        if k == 0 {
            continue;
        }
        let limit = (horizon > 0).then(|| if k > horizon { dates[k - 1 - horizon] } else { dates[0] });
        let tr: Vec<usize> = (0..k)
            .filter(|&i| ok[i])
            .filter(|&i| usable.is_none_or(|u| u[i].is_some_and(|ci| dates[ci] < cut)))
            .filter(|&i| limit.is_none_or(|l| dates[i] <= l))
            .collect();
        let te: Vec<usize> = (k..n).take_while(|&i| dates[i] < next).filter(|&i| full(i)).collect();
        if tr.len() < 200 || te.is_empty() {
            continue;
        }
        let fit = Fit::new(x, y, &tr);
        for &i in &te {
            let row: Vec<f64> = x.iter().map(|col| col[i]).collect();
            p[i] = fit.p(&row);
            base[i] = fit.base;
        }
    }
    (p, base)
}

/// 上線用：全部資料（mask 允許的列）訓練一次
fn fit_live(x: &[&[f64]], y: &[f64], mask: impl Fn(usize) -> bool) -> Fit {
    let rows: Vec<usize> = (0..y.len()).filter(|&i| mask(i) && x.iter().all(|c| !c[i].is_nan()) && !y[i].is_nan()).collect();
    Fit::new(x, y, &rows)
}

/// 每欄最後一個有值的（pandas 的 ffill().iloc[-1]）
fn last_row(x: &[&[f64]]) -> Vec<f64> {
    x.iter().map(|col| col.iter().rev().find(|v| !v.is_nan()).copied().unwrap_or(f64::NAN)).collect()
}

// ---------------------------------------------------------------- 規則

fn hold_state(bull: &[bool], bear: &[bool]) -> Vec<f64> {
    let mut cur = 1.0;
    bull.iter()
        .zip(bear)
        .map(|(&u, &d)| {
            if u && !d {
                cur = 1.0;
            } else if d && !u {
                cur = -1.0;
            }
            cur
        })
        .collect()
}

fn zigzag_state(n: usize, pts: &[Pivot]) -> Vec<f64> {
    let mut s = vec![f64::NAN; n];
    s[0] = 1.0;
    for p in pts {
        s[p.confirmed] = if p.high { -1.0 } else { 1.0 };
    }
    let mut last = 1.0;
    for v in s.iter_mut() {
        if v.is_nan() {
            *v = last;
        } else {
            last = *v;
        }
    }
    s
}

/// 乖離模組：確認層轉向時，若追價壓力 ≥ 2 倍歷史頻率，先空手，壓力降下來或等滿 10 日再進場
fn bias_module(state: &[f64], p_pb: &[f64], b_pb: &[f64], p_rb: &[f64], b_rb: &[f64]) -> Vec<f64> {
    const WAIT: usize = 10;
    let n = state.len();
    let mut pos = vec![0.0; n];
    let mut waited = 0;
    pos[0] = state[0];
    for i in 1..n {
        let want = state[i];
        if want != state[i - 1] {
            waited = 0;
        }
        if pos[i - 1] == want {
            pos[i] = want;
            continue;
        }
        let press = if want == 1.0 { p_pb[i] >= 2.0 * b_pb[i] } else { p_rb[i] >= 2.0 * b_rb[i] };
        if press && waited < WAIT && !p_pb[i].is_nan() {
            pos[i] = 0.0;
            waited += 1;
        } else {
            pos[i] = want;
            waited = 0;
        }
    }
    pos
}

// ---------------------------------------------------------------- 評分

struct Ctx<'a> {
    dates: &'a [NaiveDate],
    c: &'a [f64],
    r50: &'a [f64],
    r632: &'a [f64],
    pts10: &'a [Pivot],
    pts20: &'a [Pivot],
}

/// 起點落在期間內的波段 (起點, 終點, 下一個轉折)
fn legs(dates: &[NaiveDate], pts: &[Pivot], lo: NaiveDate, hi: NaiveDate) -> Vec<(Pivot, Pivot, Option<Pivot>)> {
    (0..pts.len().saturating_sub(1))
        .filter(|&i| lo <= dates[pts[i].at] && dates[pts[i].at] <= hi)
        .map(|i| (pts[i], pts[i + 1], pts.get(i + 2).copied()))
        .collect()
}

/// 使用者的及格標準：上漲段在低檔 20% 內進場、80% 以上出場；下跌段在高檔 80% 以上轉空、20% 以內回補
fn grade(cx: &Ctx, pos: &[f64], legs: &[(Pivot, Pivot, Option<Pivot>)]) -> J {
    let (dates, c, n) = (cx.dates, cx.c, pos.len());
    // 檢驗從 2012 年第一個交易日開始（之前模型沒有預測）
    let first = dates.partition_point(|d| *d < ymd((OOS, 1, 1)));
    let mut rows = Vec::new();
    let (mut ok_n, mut ok_e_n, mut ok_x_n) = (0usize, 0usize, 0usize);
    for (a, b, nxt) in legs {
        let up = !a.high;
        let (lo, hi) = if up { (a.price, b.price) } else { (b.price, a.price) };
        let want = if up { 1.0 } else { -1.0 };
        let (start, end) = (a.at, b.at);
        let dir = if up { "上漲" } else { "下跌" };
        let entry = if pos[start] == want {
            // 起點前就已經在這一邊：用最近一次轉進來的價位
            let e = (0..=start).rev().find(|&i| pos[i] != want).map_or(0, |i| i + 1);
            Some(e.max(first))
        } else {
            (start + 1..=end).find(|&i| pos[i] == want)
        };
        let Some(entry) = entry else {
            let mut r = J::obj();
            r.set("start", ds(dates[start]));
            r.set("end", ds(dates[end]));
            r.set("方向", dir);
            r.set("進場位置", J::Null);
            r.set("出場位置", J::Null);
            r.set("及格", false);
            rows.push(r);
            continue;
        };
        let exit = (entry + 1..n).find(|&i| pos[i] != want);
        // 沒在下一段結束前出場：整段反向都吃到了，出場不及格
        let exit_late = matches!((exit, nxt), (Some(x), Some(nx)) if dates[x] > dates[nx.at]);
        let pe = (c[entry] - lo) / (hi - lo);
        let px = exit.map(|x| (c[x] - lo) / (hi - lo));
        let ok_e = if up { pe <= 0.2 } else { pe >= 0.8 };
        let ok_x = px.is_some_and(|px| !exit_late && if up { px >= 0.8 } else { px <= 0.2 });
        ok_n += usize::from(ok_e && ok_x);
        ok_e_n += usize::from(ok_e);
        ok_x_n += usize::from(ok_x);
        let mut r = J::obj();
        r.set("start", ds(dates[start]));
        r.set("end", ds(dates[end]));
        r.set("方向", dir);
        r.set("進場日", ds(dates[entry]));
        r.set("進場位置", pe);
        r.set("出場日", exit.map(|x| ds(dates[x])));
        r.set("出場位置", px);
        r.set("進場及格", ok_e);
        r.set("出場及格", ok_x);
        r.set("及格", ok_e && ok_x);
        rows.push(r);
    }
    let k = rows.len();
    let rate = |m: usize| (k > 0).then(|| m as f64 / k as f64);
    let mut g = J::obj();
    g.set("段數", k);
    g.set("及格率", rate(ok_n));
    g.set("進場及格率", rate(ok_e_n));
    g.set("出場及格率", rate(ok_x_n));
    g.set("各段", J::Arr(rows));
    g
}

/// 部位 +1 = 0050、−1 = 00632R、0 = 空手；今天收盤判斷、明天收盤成交
fn backtest(cx: &Ctx, pos: &[f64], lo: NaiveDate, hi: NaiveDate, rng: &mut Pcg64) -> J {
    let n = pos.len();
    let p: Vec<f64> = (0..n).map(|i| if i == 0 { pos[0] } else { pos[i - 1] }).collect();
    let net: Vec<f64> = (0..n)
        .map(|i| {
            let ret = if p[i] > 0.0 {
                cx.r50[i] * p[i]
            } else if p[i] < 0.0 {
                cx.r632[i] * (-p[i])
            } else {
                0.0
            };
            let cost = if i >= 2 { (pos[i - 1] - pos[i - 2]).abs() } else { 0.0 } * COST_UNIT;
            ret - cost
        })
        .collect();
    let sel: Vec<usize> = (0..n).filter(|&i| cx.dates[i] >= lo && cx.dates[i] <= hi).collect();
    let (Some(&f), Some(&l)) = (sel.first(), sel.last()) else {
        return J::Null;
    };
    let mut eq = Vec::with_capacity(sel.len());
    let mut acc = 1.0;
    for (k, &i) in sel.iter().enumerate() {
        acc = if k == 0 { 1.0 + net[i] } else { acc * (1.0 + net[i]) };
        eq.push(acc);
    }
    let yrs = (cx.dates[l] - cx.dates[f]).num_days() as f64 / 365.25;
    let ann = eq[eq.len() - 1].powf(1.0 / yrs) - 1.0;
    let mut peak = f64::NEG_INFINITY;
    let mut mdd = f64::INFINITY;
    for &e in &eq {
        peak = peak.max(e);
        mdd = mdd.min(e / peak - 1.0);
    }
    let expo = pd::np_mean(&sel.iter().map(|&i| p[i]).collect::<Vec<_>>());
    // 每月的報酬（月內照順序連乘）
    let (mut m, mut mb) = (Vec::new(), Vec::new());
    let mut cur: Option<(i32, u32)> = None;
    for &i in &sel {
        let key = (cx.dates[i].year(), cx.dates[i].month());
        if cur != Some(key) {
            cur = Some(key);
            m.push(1.0);
            mb.push(1.0);
        }
        let k = m.len() - 1;
        m[k] *= 1.0 + net[i];
        mb[k] *= 1.0 + cx.r50[i];
    }
    let excess: Vec<f64> = m.iter().zip(&mb).map(|(a, b)| (a - 1.0) - expo * (b - 1.0)).collect();
    let switches = sel.windows(2).filter(|w| pos[w[1]] - pos[w[0]] != 0.0).count();
    let mut r = J::obj();
    r.set("年化", ann);
    r.set("最大回撤", mdd);
    r.set("Calmar", (mdd < 0.0).then(|| ann / mdd.abs()));
    r.set("平均淨部位", expo);
    r.set("每年切換", switches as f64 / yrs);
    r.set("擇時可行機率", boot_p(&excess, rng));
    r
}

fn evaluate(cx: &Ctx, pos: &[f64], rng: &mut Pcg64) -> J {
    let clipped: Vec<f64> = pos.iter().map(|v| v.max(0.0)).collect();
    let mut out = J::obj();
    for (pname, lo, hi) in PERIODS {
        let (lo, hi) = (day(lo).expect("日期"), day(hi).expect("日期"));
        let mut r = J::obj();
        r.set("及格（20% 波段）", grade(cx, pos, &legs(cx.dates, cx.pts20, lo, hi)));
        r.set("及格（10% 波段）", grade(cx, pos, &legs(cx.dates, cx.pts10, lo, hi)));
        r.set("0050／00632R", backtest(cx, pos, lo, hi, rng));
        r.set("空方空手", backtest(cx, &clipped, lo, hi, rng));
        out.set(pname, r);
    }
    out
}

/// 選規則的分數：(主要檢驗 20% 波段的及格率 or 0, Calmar or −9)
fn score(ev: &J) -> (f64, f64) {
    let r = ev.get(KEY);
    let or = |v: &J, d: f64| v.f64().filter(|x| *x != 0.0).unwrap_or(d);
    (or(r.get("及格（20% 波段）").get("及格率"), 0.0), or(r.get("0050／00632R").get("Calmar"), -9.0))
}

/// Python 的 tuple 比大小（a > b）
fn tuple_gt(a: (f64, f64), b: (f64, f64)) -> bool {
    if a.0 != b.0 { a.0 > b.0 } else { a.1 > b.1 }
}

// ---------------------------------------------------------------- 主程式

/// 跑一次：寫到 out（預設資料庫旁的 turning_points.json）；record 時預警機率記進預測對帳、燈號記進 light_log。
/// 回傳寫出的內容和要印出的摘要
pub fn run(db: &Path, data_dir: &Path, out: &Path, record: bool) -> Result<(J, Vec<String>)> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let data = load(&con)?;
    let (dates, c) = (&data.dates[..], &data.c[..]);
    let n = c.len();
    let d = indicators(c, &data.v);
    let col = |k: &str| -> &[f64] { &d[k] };
    let pts10 = zigzag(c, 0.10);
    let pts20 = zigzag(c, 0.20);
    let (lab_pos, conf) = swing_labels(c, &pts10);
    let y_low = label(&lab_pos, |p| p <= 0.2);
    let y_high = label(&lab_pos, |p| p >= 0.8);

    // 預警（第 2 層）：市場特徵
    let wf = warn_features(&con, dates)?;
    let w_cols: Vec<&[f64]> = wf.iter().map(Vec::as_slice).collect();
    let y_dn = label(&fwd_ext(c, 20, false), |x| x <= -0.08);
    let y_up = label(&fwd_ext(c, 20, true), |x| x >= 0.08);
    // ml/futures_strategies.py 的 RNG：模組共用的 default_rng(0)，照呼叫的順序用下去
    let mut rng = Pcg64::new(0);
    let mut warn: Vec<(&str, J)> = Vec::new();
    for (name, y) in [(WARN_DN, &y_dn), (WARN_UP, &y_up)] {
        let (p, base) = walk_forward(dates, &w_cols, y, None, 20);
        let rows: Vec<usize> = (0..n).filter(|&i| !p[i].is_nan() && !base[i].is_nan() && !y[i].is_nan()).step_by(20).collect();
        let diff: Vec<f64> = rows
            .iter()
            .map(|&i| {
                let (a, b) = (base[i] - y[i], p[i] - y[i]);
                a * a - b * b
            })
            .collect();
        let kp = boot_p(&diff, &mut rng);
        let real = pd::np_mean(&rows.iter().map(|&i| y[i]).collect::<Vec<_>>());
        let mut w = J::obj();
        w.set("可行機率", kp);
        w.set("期數", rows.len());
        w.set("實際比例", real);
        w.set("通過", kp >= 0.8);
        warn.push((name, w));
    }

    // 乖離模組（心法二）：回檔／反彈壓力
    let y_pb = label(&fwd_ext(c, 10, false), |x| x <= -0.03);
    let y_rb = label(&fwd_ext(c, 10, true), |x| x >= 0.03);
    let bias_cols: Vec<&[f64]> = BIAS.iter().map(|k| col(k)).collect();
    let (p_pb, b_pb) = walk_forward(dates, &bias_cols, &y_pb, None, 10);
    let (p_rb, b_rb) = walk_forward(dates, &bias_cols, &y_rb, None, 10);

    // 型態模型（R5）與三模組會議（R6）
    let mut feats6: Vec<&str> = Vec::new();
    for f in PATTERN.iter().chain(&BIAS).chain(&VOLM) {
        if !feats6.contains(f) {
            feats6.push(f);
        }
    }
    let pat_cols: Vec<&[f64]> = PATTERN.iter().map(|k| col(k)).collect();
    let f6_cols: Vec<&[f64]> = feats6.iter().map(|k| col(k)).collect();
    let (p5l, _) = walk_forward(dates, &pat_cols, &y_low, Some(&conf), 0);
    let (p5h, _) = walk_forward(dates, &pat_cols, &y_high, Some(&conf), 0);
    let (p6l, _) = walk_forward(dates, &f6_cols, &y_low, Some(&conf), 0);
    let (p6h, _) = walk_forward(dates, &f6_cols, &y_high, Some(&conf), 0);
    let model_state = |pl: &[f64], ph: &[f64]| -> Vec<f64> {
        let (pl, ph) = (fill0(pl), fill0(ph));
        let bull: Vec<bool> = (0..n).map(|i| pl[i] >= 0.5 && pl[i] > ph[i]).collect();
        let bear: Vec<bool> = (0..n).map(|i| ph[i] >= 0.5 && ph[i] > pl[i]).collect();
        hold_state(&bull, &bear)
    };
    let (z5, dd60s, ru60s) = (fill0(col("z5")), fill0(col("dd60s")), fill0(col("ru60s")));
    let flag = |k: &str| -> Vec<bool> { col(k).iter().map(|x| (if x.is_nan() { 0.0 } else { *x }) > 0.0).collect() };
    let (f_up, f_hold, f_down, f_nohigh) = (flag("f_upvol"), flag("f_hold"), flag("f_downvol"), flag("f_nohigh"));
    let above = |ma: &[f64]| -> Vec<f64> { (0..n).map(|i| if c[i] > if ma[i].is_nan() { f64::NEG_INFINITY } else { ma[i] } { 1.0 } else { -1.0 }).collect() };
    let rules: Vec<(&str, Vec<f64>)> = vec![
        ("R1 200 日均線", above(col("ma200"))),
        ("R2 120 日均線", above(col("ma120"))),
        (R3, zigzag_state(n, &pts10)),
        (
            "R4 價量結構",
            hold_state(&(0..n).map(|i| f_up[i] || f_hold[i]).collect::<Vec<_>>(), &(0..n).map(|i| f_down[i] || f_nohigh[i]).collect::<Vec<_>>()),
        ),
        (
            "R4v 價量＋合理波動",
            hold_state(
                &(0..n).map(|i| (f_up[i] && z5[i] >= 1.0) || (f_hold[i] && dd60s[i] <= -1.0)).collect::<Vec<_>>(),
                &(0..n).map(|i| (f_down[i] && z5[i] <= -1.0) || (f_nohigh[i] && ru60s[i] >= 1.0)).collect::<Vec<_>>(),
            ),
        ),
        ("R5 價量型態模型", model_state(&p5l, &p5h)),
        ("R6 三模組會議", model_state(&p6l, &p6h)),
    ];
    let cx = Ctx { dates, c, r50: &data.r50, r632: &data.r632, pts10: &pts10, pts20: &pts20 };

    let mut hold = J::obj();
    let ones = vec![1.0; n];
    for (pname, lo, hi) in PERIODS {
        hold.set(pname, backtest(&cx, &ones, day(lo).expect("日期"), day(hi).expect("日期"), &mut rng));
    }
    let ev: Vec<J> = rules.iter().map(|(_, v)| evaluate(&cx, v, &mut rng)).collect();
    // 用的是 2026-12-01 選好的那一個；照最新資料重排第一的只給人看
    let best = (1..rules.len()).fold(0, |b, k| if tuple_gt(score(&ev[k]), score(&ev[b])) { k } else { b });
    let ci = rules.iter().position(|r| r.0 == R3).context("找不到選好的趨勢規則")?;
    let chosen = rules[ci].0;
    let with_bias = bias_module(&rules[ci].1, &p_pb, &b_pb, &p_rb, &b_rb);
    let ev_bias = evaluate(&cx, &with_bias, &mut rng);
    let first = if tuple_gt(score(&ev_bias), score(&ev[best])) { format!("{chosen}＋乖離模組") } else { rules[best].0.to_string() };
    let (fin, ev_final): (&[f64], &J) = (&rules[ci].1, &ev[ci]);
    let bh = hold.get(KEY);
    let fb = ev_final.get(KEY).get("0050／00632R");
    let num = |v: &J| v.f64().unwrap_or(f64::NAN);
    let show = num(fb.get("最大回撤")) >= 0.7 * num(bh.get("最大回撤")) && num(fb.get("擇時可行機率")) >= 0.6;

    // 燈號（最後一天）
    let warn_ok: Vec<bool> = warn.iter().map(|(_, w)| w.get("通過").bool().unwrap_or(false)).collect();
    let last = dates[n - 1];
    let all = |_: usize| true;
    let fin_conf = |i: usize| conf[i].is_some_and(|ci| dates[ci] <= last);
    let live: Vec<(&str, Fit, &[&[f64]])> = vec![
        ("轉空預警", fit_live(&w_cols, &y_dn, all), &w_cols),
        ("轉多預警", fit_live(&w_cols, &y_up, all), &w_cols),
        ("回檔壓力", fit_live(&bias_cols, &y_pb, all), &bias_cols),
        ("反彈壓力", fit_live(&bias_cols, &y_rb, all), &bias_cols),
        ("型態低檔", fit_live(&pat_cols, &y_low, fin_conf), &pat_cols),
        ("型態高檔", fit_live(&pat_cols, &y_high, fin_conf), &pat_cols),
        ("會議低檔", fit_live(&f6_cols, &y_low, fin_conf), &f6_cols),
        ("會議高檔", fit_live(&f6_cols, &y_high, fin_conf), &f6_cols),
    ];
    let mut today: Vec<(&str, f64)> = live.iter().map(|(k, f, x)| (*k, f.p(&last_row(x)))).collect();
    let state_today = fin[n - 1] as i64;
    let rule_states: Vec<(&str, i64)> = rules.iter().map(|(k, v)| (*k, v[n - 1] as i64)).collect();
    let base_of = |k: &str| live.iter().find(|x| x.0 == k).map_or(f64::NAN, |x| x.1.base);
    let dn = warn_ok[0] && today[0].1 >= 2.0 * base_of("轉空預警");
    let upw = warn_ok[1] && today[1].1 >= 2.0 * base_of("轉多預警");
    let base_state = rules[ci].1[n - 1] as i64;
    // 原本的燈號（趨勢＋預警）：2026-12-08 起不當燈號顯示，只留給實際結果檢討（照趨勢規則持有）參考
    let trend_light = if base_state == 1 {
        if dn { "黃燈" } else { "綠燈" }
    } else if upw {
        "藍燈"
    } else {
        "紅燈"
    };
    // 燈號只說未來的機會（使用者 2026-12-08 要求）：Rust 的 market-next5 算好，這裡只讀；算不出來時沒有燈號
    let n5 = J::read(&data_dir.join(NEXT5_FILE))?;
    let light: Option<String> = n5.get("light").str().filter(|s| !s.is_empty()).map(String::from);
    let light_as_of = n5.get("as_of").clone();
    // 上線後自動校正：預警門檻照原本的數字判斷（上面的 dn、upw）；頁面和預測對帳的兩個機會用調整後的
    let cal = Calibration::load(&data_dir.join(CAL_FILE));
    let warn_raw = [today[0].1, today[1].1];
    today[0].1 = cal.adjust(KIND_DN, &J::Num(today[0].1)).f64().unwrap_or(f64::NAN);
    today[1].1 = cal.adjust(KIND_UP, &J::Num(today[1].1)).f64().unwrap_or(f64::NAN);
    let mut switches: Vec<J> = (1..n)
        .filter(|&i| fin[i] - fin[i - 1] != 0.0)
        .map(|i| {
            let mut s = J::obj();
            s.set("date", ds(dates[i]));
            s.set("to", fin[i] as i64);
            s.set("close", c[i]);
            s
        })
        .collect();
    switches = switches.split_off(switches.len().saturating_sub(8));

    // 上一個 20% 轉折與之後的極值
    let Some(&last20) = pts20.last() else { bail!("加權指數沒有 20% 的轉折") };
    let from_high = last20.high;
    let after20: Vec<usize> = (0..n).filter(|&i| dates[i] > dates[last20.at]).collect();
    let pick = |idx: &[usize], hi: bool| -> Option<usize> {
        let mut best: Option<usize> = None;
        for &i in idx {
            if best.is_none_or(|b| if hi { c[i] > c[b] } else { c[i] < c[b] }) {
                best = Some(i);
            }
        }
        best
    };
    let mut swing = J::obj();
    let mut p20 = J::obj();
    p20.set("型別", if from_high { "高點" } else { "低點" });
    p20.set("日期", ds(dates[last20.at]));
    p20.set("指數", last20.price);
    p20.set("確認日", ds(dates[last20.confirmed]));
    swing.set("上一個 20% 轉折", p20);
    let ext_i = pick(&after20, !from_high);
    swing.set(
        "之後極值",
        ext_i.map(|e| {
            let mut x = J::obj();
            x.set("日期", ds(dates[e]));
            x.set("指數", c[e]);
            x
        }),
    );
    swing.set("最新", c[n - 1]);
    // 極值之後的反向極值（頁面「現在的位置」用，使用者 2026-12-08 要求）
    if let Some(e) = ext_i {
        let after_ext: Vec<usize> = after20.iter().copied().filter(|&i| i > e).collect();
        if let Some(r) = pick(&after_ext, from_high) {
            let mut x = J::obj();
            x.set("日期", ds(dates[r]));
            x.set("指數", c[r]);
            x.set("之後交易日數", after_ext.iter().filter(|&&i| i > r).count());
            swing.set("反向極值", x);
        }
    }
    // 未來 h 個交易日內碰到確認價位的機會（docs/preregistration/turn_probability.md；隨機漫步，用大盤漲跌幅度的預測，
    // 和「今日風險」分頁同一個數字：有照選擇權價格修正過的就用它，沒有就是風險模型原本的）
    let mv: Option<f64> = con
        .query_row(
            "SELECT date, value FROM risk_predictions WHERE scope = 'market' AND metric = 'pred_vol_20' ORDER BY date DESC, model_version LIMIT 1",
            [],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)),
        )
        .ok()
        .and_then(|(day, v)| crate::marketvol::in_use(&con, &day).ok().flatten().or(v))
        .filter(|v| *v != 0.0);
    let latest = c[n - 1];
    let hit = |confirm: f64, h: f64| -> Option<f64> {
        let mv = mv?;
        let g = (confirm / latest).ln().abs();
        Some(pd::clip(2.0 * (1.0 - pd::ndtr(g / (mv * (h / 252.0).sqrt()))), 0.0, 1.0))
    };
    if let Some(e) = ext_i {
        let target = if from_high { c[e] * 1.2 } else { c[e] * 0.8 };
        swing.set("確認反轉的價位（20%）", target);
        let judged = J::read(&data_dir.join(TURN_CHECK))?.get("market").get("turn").clone();
        if let Some(p) = hit(target, 20.0) {
            swing.set("一個月內確認反轉的機率", p);
            swing.set("機率的驗證", if judged.has("判定") { judged.get("判定").clone() } else { J::from("僅供參考") });
        }
    }
    // 燈號（漲跌 10% 轉折）現在的位置、轉向的價位與一個月內轉向的機會（沒有驗證過，僅供參考）
    let mut light_pos = J::Null;
    if let Some(&lp) = pts10.last() {
        let after: Vec<usize> = (0..n).filter(|&i| dates[i] > dates[lp.at]).collect();
        if let Some(e) = pick(&after, !lp.high) {
            let ext_v = c[e];
            let mut x = J::obj();
            x.set("from_high", lp.high);
            x.set("threshold", 0.10);
            x.set("pivot_date", ds(dates[lp.at]));
            x.set("pivot", lp.price);
            x.set("confirmed_date", ds(dates[lp.confirmed]));
            x.set("confirmed", c[lp.confirmed]);
            x.set("ext_date", ds(dates[e]));
            x.set("ext", ext_v);
            x.set("latest", latest);
            let confirm = ext_v * if lp.high { 1.1 } else { 0.9 };
            x.set("confirm", confirm);
            let after_e: Vec<usize> = after.iter().copied().filter(|&i| i > e).collect();
            if let Some(r) = pick(&after_e, lp.high) {
                x.set("ret_date", ds(dates[r]));
                x.set("ret", c[r]);
                x.set("ret_days", after_e.iter().filter(|&&i| i > r).count());
            }
            x.set("turn", hit(confirm, 20.0));
            x.set("turn5", hit(confirm, 5.0));
            x.set("turn_label", "僅供參考");
            light_pos = x;
        }
    }
    let mut flags = J::obj();
    for (k, name) in FLAG_NAMES {
        flags.set(name, col(k)[n - 1] > 0.0);
    }
    // 之後 5 個交易日比當天高的平常比例
    let from = ymd(NEXT5_FROM);
    let up5: Vec<bool> = (0..n.saturating_sub(5)).filter(|&i| dates[i] >= from).map(|i| c[i + 5] > c[i]).collect();
    let first5 = (0..n.saturating_sub(5)).find(|&i| dates[i] >= from);
    let mut next5 = J::obj();
    next5.set("up_rate", up5.iter().filter(|x| **x).count() as f64 / up5.len() as f64);
    next5.set("since", first5.map(|i| ds(dates[i])));
    next5.set("days", up5.len());

    let sig = col("sig")[n - 1];
    let holding = match state_today {
        1 => "0050",
        -1 => "00632R",
        _ => "空手",
    };
    let mut res = J::obj();
    res.set("as_of", ds(last));
    res.set("light", light.clone());
    res.set("light_as_of", light_as_of.clone());
    res.set("light_rule", "future_5d");
    let mut chances = J::obj();
    for k in ["up", "down", "base_up", "base_down"] {
        if n5.has(k) {
            chances.set(k, n5.get(k).clone());
        }
    }
    res.set("light_chances", if chances.truthy() { chances } else { J::Null });
    res.set("trend_light", trend_light);
    res.set("state", state_today);
    res.set("base_state", base_state);
    res.set("rule", chosen);
    res.set("bias_module", false);
    res.set("holding", holding);
    let mut tj = J::obj();
    for (k, v) in &today {
        tj.set(k, *v);
    }
    res.set("today", tj);
    if cal.active() {
        let mut raw = J::obj();
        raw.set("轉空預警", warn_raw[0]);
        raw.set("轉多預警", warn_raw[1]);
        res.set("today_raw", raw);
    }
    let mut bases = J::obj();
    for (k, f, _) in &live {
        bases.set(k, f.base);
    }
    res.set("bases", bases);
    let mut wo = J::obj();
    for ((k, _), ok) in warn.iter().zip(&warn_ok) {
        wo.set(k, *ok);
    }
    res.set("warn_ok", wo);
    let mut rs = J::obj();
    for (k, v) in &rule_states {
        rs.set(k, *v);
    }
    res.set("rule_states", rs.clone());
    res.set("flags", flags.clone());
    res.set("z20", col("z20")[n - 1]);
    res.set("sig_daily", sig);
    let mut mv_j = J::obj();
    mv_j.set("1 日", sig * latest);
    mv_j.set("5 日", sig * 5f64.sqrt() * latest);
    mv_j.set("20 日", sig * 20f64.sqrt() * latest);
    res.set("reasonable_move", mv_j);
    res.set("swing", swing.clone());
    res.set("switches", J::Arr(switches));
    res.set("light_position", light_pos);
    res.set("next5", next5);
    let mut wj = J::obj();
    for (k, w) in &warn {
        wj.set(k, w.clone());
    }
    res.set("warnings", wj);
    let mut evaluation = J::obj();
    evaluation.set("一直持有 0050", hold.clone());
    for ((k, _), e) in rules.iter().zip(&ev) {
        evaluation.set(k, e.clone());
    }
    evaluation.set(&format!("{chosen}＋乖離模組"), ev_bias.clone());
    res.set("evaluation", evaluation);
    res.set("show_history", show);
    let tp20: Vec<J> = pts20[pts20.len().saturating_sub(12)..]
        .iter()
        .map(|p| {
            let mut x = J::obj();
            x.set("型別", if p.high { "高點" } else { "低點" });
            x.set("日期", ds(dates[p.at]));
            x.set("指數", p.price);
            x
        })
        .collect();
    res.set("turning_points_20", J::Arr(tp20));
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, py_dumps(&res, Some(1))).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, out).with_context(|| format!("改不了名 {}", out.display()))?;

    if record {
        let w = Connection::open(db).with_context(|| format!("開不了 {}", db.display()))?;
        w.busy_timeout(std::time::Duration::from_secs(120))?;
        let raw_of = |k: usize| cal.active().then_some(warn_raw[k]);
        let day_s = ds(last);
        record_rows(
            &w,
            &[
                LedgerRow {
                    date: day_s.clone(),
                    kind: KIND_DN.into(),
                    id: "TAIEX".into(),
                    horizon: 20,
                    p: today[0].1,
                    base: Some(base_of("轉空預警")),
                    p_raw: raw_of(0),
                },
                LedgerRow {
                    date: day_s.clone(),
                    kind: KIND_UP.into(),
                    id: "TAIEX".into(),
                    horizon: 20,
                    p: today[1].1,
                    base: Some(base_of("轉多預警")),
                    p_raw: raw_of(1),
                },
            ],
        )?;
        // 實際結果檢討：記下今天的燈號與持有；燈號是別天的（5 天機會那一步失敗）就不記
        if let Some(l) = &light
            && light_as_of.str() == Some(day_s.as_str())
        {
            record_lights_holding(&w, &[(day_s.clone(), "TAIEX".into(), l.clone(), state_today, Some(holding.into()))])?;
        }
    }

    // 摘要（和 Python 版印的一樣）
    let mut lines = Vec::new();
    let pc0 = |v: &J| py_pct(num(v), 0, false);
    lines.push(format!(
        "預警：{}",
        warn.iter()
            .map(|(k, v)| format!(
                "{k} 可行 {}（{} 期，實際 {}）{}",
                pc0(v.get("可行機率")),
                py_text(v.get("期數")),
                pc0(v.get("實際比例")),
                if v.get("通過").bool() == Some(true) { "通過" } else { "未通過" }
            ))
            .collect::<Vec<_>>()
            .join("；")
    ));
    let pr = |g: &J| -> String {
        if g.get("及格率").is_null() {
            "—".into()
        } else {
            format!("{}（{} 段；進 {}、出 {}）", pc0(g.get("及格率")), py_text(g.get("段數")), pc0(g.get("進場及格率")), pc0(g.get("出場及格率")))
        }
    };
    let bias_name = format!("{chosen}＋乖離模組");
    for (pname, _, _) in PERIODS {
        let b = hold.get(pname);
        lines.push(format!("== {pname}｜一直持有 0050：年化 {}、最大回撤 {}", py_pct(num(b.get("年化")), 1, true), pc0(b.get("最大回撤"))));
        let names: Vec<&str> = rules.iter().map(|(k, _)| *k).chain([bias_name.as_str()]).collect();
        for (i, k) in names.iter().enumerate() {
            let r = if i < rules.len() { ev[i].get(pname) } else { ev_bias.get(pname) };
            let (g20, g10, bt, bc) = (r.get("及格（20% 波段）"), r.get("及格（10% 波段）"), r.get("0050／00632R"), r.get("空方空手"));
            lines.push(format!(
                "  {k:<16} 及格 20%：{}｜10%：{}｜0050/00632R 年化 {}、回撤 {}、擇時 {}、切換 {}｜空方空手 年化 {}、回撤 {}",
                pr(g20),
                pr(g10),
                py_pct(num(bt.get("年化")), 1, true),
                pc0(bt.get("最大回撤")),
                pc0(bt.get("擇時可行機率")),
                py_fixed(num(bt.get("每年切換")), 1, false),
                py_pct(num(bc.get("年化")), 1, true),
                pc0(bc.get("最大回撤"))
            ));
        }
    }
    lines.push(format!(
        "選擇：{chosen}（2026-12-01 選好就不再換；照現在的資料重排，第一名是 {first}）；歷史結果條件：{}",
        if show { "通過" } else { "未通過" }
    ));
    lines.push(format!(
        "今天（{}）：燈號 {}（{}）｜趨勢規則 {trend_light}｜持有 {holding}｜各規則 {}｜今日機率 {}",
        ds(last),
        light.as_deref().unwrap_or("None"),
        py_text(&light_as_of),
        py_repr(&rs),
        today.iter().map(|(k, v)| format!("{k} {}", py_pct(*v, 0, false))).collect::<Vec<_>>().join("、")
    ));
    let on: Vec<J> = flags.entries().iter().filter(|(_, v)| v.bool() == Some(true)).map(|(k, _)| J::from(k.as_str())).collect();
    lines.push(format!(
        "型態旗標：{}；z20 {}；合理波動 1 日 {} 點、5 日 {} 點；{}",
        py_repr(&J::Arr(on)),
        py_fixed(col("z20")[n - 1], 2, true),
        py_fixed(sig * latest, 0, false),
        py_fixed(sig * 5f64.sqrt() * latest, 0, false),
        py_repr(&swing)
    ));
    Ok((res, lines))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piv(high: bool, at: usize, price: f64, confirmed: usize) -> Pivot {
        Pivot { high, at, price, confirmed }
    }

    #[test]
    fn states_follow_python() {
        assert_eq!(hold_state(&[false, true, false, true], &[false, false, true, true]), [1.0, 1.0, -1.0, -1.0]);
        let pts = [piv(true, 1, 10.0, 3), piv(false, 4, 8.0, 6)];
        assert_eq!(zigzag_state(8, &pts), [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0]);
        // 確認層轉多時追價壓力高：先空手，壓力不見了才進場
        let st = [-1.0, 1.0, 1.0, 1.0];
        let (pp, bp) = ([0.1, 0.5, 0.5, 0.1], [0.2; 4]);
        assert_eq!(bias_module(&st, &pp, &bp, &[0.0; 4], &[1.0; 4]), [-1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn forward_extremes_wait_for_the_last_day() {
        let c = [10.0, 9.0, 12.0, 11.0];
        let lo = fwd_ext(&c, 2, false);
        assert_eq!(lo[..2], [9.0 / 10.0 - 1.0, 11.0 / 9.0 - 1.0]);
        assert!(lo[2].is_nan() && lo[3].is_nan(), "還沒滿 2 天的不知道結果，不能當成沒發生");
        assert_eq!(fwd_ext(&c, 2, true)[1], 12.0 / 9.0 - 1.0);
    }

    #[test]
    fn python_tuple_order() {
        assert!(tuple_gt((0.5, 1.0), (0.4, 9.0)));
        assert!(!tuple_gt((0.5, f64::NAN), (0.5, 1.0)));
        assert!(tuple_gt((0.5, 2.0), (0.5, 1.0)));
        assert!(!tuple_gt((0.5, 1.0), (0.5, 1.0)));
    }
}

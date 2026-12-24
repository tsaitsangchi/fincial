//! 每檔股票的指標、轉折、現在的位置、今天的形狀與自己過去最像的兩段（ml/stock_turning.py 的 frames()，
//! 加上 ml/turning_points.py 的 indicators／zigzag／swing_labels、ml/shape_analog.py 的 shape_of／own_segments）。

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::json::{jo, J};
use super::pd;
use crate::shape::{self, Frame, FWD, LOOK, STEP};

/// 型態模型的 22 個特徵（ml/turning_points.py 的 PATTERN，順序相同）
pub const PATTERN: [&str; 22] = [
    "ret5", "ret20", "ret60", "gap20", "gap60", "gap200", "dd60", "ru60", "pos60", "vr5_20", "vr20_60", "vol20", "nd5", "newlow",
    "newhigh", "dsl20", "dsh20", "f_upvol", "f_hold", "f_downvol", "f_nohigh", "f_shrinkbreak",
];
/// 價量訊號的名稱（FLAG_NAMES，順序相同）
pub const FLAG_NAMES: [(&str, &str); 6] = [
    ("f_upvol", "價漲量增"),
    ("f_hold", "量縮不跌（之前有量縮價跌）"),
    ("f_downvol", "價跌量增"),
    ("f_nohigh", "量增不漲"),
    ("f_shrinkbreak", "量縮破底"),
    ("shrink_fall", "量縮價跌"),
];
/// 頁面上「短期反彈名單」用的今天的指標（順序和 Python 的 short 相同，z1 另外算）
const SHORT: [&str; 8] = ["z5", "volreg", "vr5_20", "f_hold", "f_shrinkbreak", "dd60s", "gap20", "newlow"];
/// 形狀比對：最像的幾個、離確認價位那一格的權重、形狀的格數
pub const K: usize = 200;
pub const GAP_W: f64 = 10.0;
pub const DIM: usize = 22;
/// 四種走勢（前 15、後 15 個交易日各自的漲跌；ml/shape_analog.py 的 SCEN）
pub const SCEN: [&str; 4] = ["一路漲", "先漲後跌", "先跌後漲", "一路跌"];
pub const HALF: usize = 15;
/// 自己過去的兩段至少相隔幾個交易日
const APART: usize = 20;
/// 型態模型的波段（固定 20%）
const SWING_TH: f64 = 0.20;

pub fn train_from() -> NaiveDate {
    NaiveDate::from_ymd_opt(2016, 1, 1).expect("日期")
}

/// 一檔股票每天的指標（ml/turning_points.py 的 indicators()）
pub struct Ind {
    cols: BTreeMap<&'static str, Vec<f64>>,
}

impl Ind {
    pub fn col(&self, name: &str) -> &[f64] {
        &self.cols[name]
    }
}

fn b(x: bool) -> f64 {
    if x { 1.0 } else { 0.0 }
}

pub fn indicators(c: &[f64], v: &[f64]) -> Ind {
    let n = c.len();
    let r1 = pd::pct_change(c, 1);
    let sig = pd::rolling_std(&r1, 60);
    let ma20 = pd::rolling_mean(c, 20);
    let ma60 = pd::rolling_mean(c, 60);
    let ma200 = pd::rolling_mean(c, 200);
    let ma20s = pd::shift(&ma20, 5);
    let (v5, v20, v60) = (pd::rolling_mean(v, 5), pd::rolling_mean(v, 20), pd::rolling_mean(v, 60));
    let shrink: Vec<bool> = (0..n).map(|i| v5[i] < 0.8 * v20[i]).collect();
    let expand: Vec<bool> = (0..n).map(|i| v5[i] > 1.2 * v20[i]).collect();
    let c1 = pd::shift(c, 1);
    let (pmin20, pmax20) = (pd::rolling_min(&c1, 20), pd::rolling_max(&c1, 20));
    let newlow: Vec<f64> = (0..n).map(|i| b(c[i] < pmin20[i])).collect();
    let newhigh: Vec<f64> = (0..n).map(|i| b(c[i] > pmax20[i])).collect();
    let c5 = pd::shift(c, 5);
    let (min5, minp15) = (pd::rolling_min(c, 5), pd::rolling_min(&c5, 15));
    let (max5, maxp15) = (pd::rolling_max(c, 5), pd::rolling_max(&c5, 15));
    let nd5 = pd::rolling_count(&r1.iter().map(|&r| b(r < 0.0)).collect::<Vec<_>>(), 5);
    let nu5 = pd::rolling_count(&r1.iter().map(|&r| b(r > 0.0)).collect::<Vec<_>>(), 5);
    let shrink_fall: Vec<f64> = (0..n).map(|i| b(shrink[i] && newlow[i] > 0.0)).collect();
    let pf = pd::rolling_max(&pd::shift(&shrink_fall, 5), 15);
    let prior_fall: Vec<bool> = pf.iter().map(|&x| (if x.is_nan() { 0.0 } else { x }) > 0.0).collect();
    let nl5 = pd::rolling_max(&newlow, 5);
    let ret5 = pd::pct_change(c, 5);
    let ret20 = pd::pct_change(c, 20);
    let ret60 = pd::pct_change(c, 60);
    let gap = |ma: &[f64]| -> Vec<f64> { (0..n).map(|i| c[i] / ma[i] - 1.0).collect() };
    let (gap20, gap60, gap200) = (gap(&ma20), gap(&ma60), gap(&ma200));
    let (hi60, lo60) = (pd::rolling_max(c, 60), pd::rolling_min(c, 60));
    let dd60: Vec<f64> = (0..n).map(|i| c[i] / hi60[i] - 1.0).collect();
    let ru60: Vec<f64> = (0..n).map(|i| c[i] / lo60[i] - 1.0).collect();
    let pos60: Vec<f64> = (0..n).map(|i| (c[i] - lo60[i]) / (hi60[i] - lo60[i])).collect();
    let vr5_20: Vec<f64> = (0..n).map(|i| v5[i] / v20[i]).collect();
    let vr20_60: Vec<f64> = (0..n).map(|i| v20[i] / v60[i]).collect();
    let vol20 = pd::rolling_std(&r1, 20);
    let (s10, s5, s20) = (10f64.sqrt(), 5f64.sqrt(), 20f64.sqrt());
    let z20: Vec<f64> = (0..n).map(|i| gap20[i] / (sig[i] * s10)).collect();
    let z5: Vec<f64> = (0..n).map(|i| ret5[i] / (sig[i] * s5)).collect();
    let dd60s: Vec<f64> = (0..n).map(|i| dd60[i] / (sig[i] * s20)).collect();
    let volreg: Vec<f64> = (0..n).map(|i| vol20[i] / sig[i]).collect();
    let flag = |f: &dyn Fn(usize) -> bool| -> Vec<f64> { (0..n).map(|i| b(f(i))).collect() };
    let f_upvol = flag(&|i| c[i] > ma20[i] && (ma20[i] - ma20s[i]) > 0.0 && expand[i]);
    let f_downvol = flag(&|i| c[i] < ma20[i] && (ma20[i] - ma20s[i]) < 0.0 && expand[i]);
    let f_hold = flag(&|i| c[i] < ma60[i] && shrink[i] && nd5[i] >= 2.0 && min5[i] > minp15[i] && prior_fall[i]);
    let f_nohigh = flag(&|i| c[i] > ma60[i] && expand[i] && nu5[i] >= 2.0 && max5[i] <= maxp15[i]);
    let f_shrinkbreak = flag(&|i| nl5[i] > 0.0 && shrink[i]);
    let dsl20 = pd::rolling_days_since_ext(c, 20, false);
    let dsh20 = pd::rolling_days_since_ext(c, 20, true);
    let mut cols = BTreeMap::new();
    for (k, v) in [
        ("sig", sig),
        ("ret5", ret5),
        ("ret20", ret20),
        ("ret60", ret60),
        ("gap20", gap20),
        ("gap60", gap60),
        ("gap200", gap200),
        ("dd60", dd60),
        ("ru60", ru60),
        ("pos60", pos60),
        ("vr5_20", vr5_20),
        ("vr20_60", vr20_60),
        ("vol20", vol20),
        ("nd5", nd5),
        ("newlow", newlow),
        ("newhigh", newhigh),
        ("dsl20", dsl20),
        ("dsh20", dsh20),
        ("f_upvol", f_upvol),
        ("f_hold", f_hold),
        ("f_downvol", f_downvol),
        ("f_nohigh", f_nohigh),
        ("f_shrinkbreak", f_shrinkbreak),
        ("shrink_fall", shrink_fall),
        ("z20", z20),
        ("z5", z5),
        ("dd60s", dd60s),
        ("volreg", volreg),
    ] {
        cols.insert(k, v);
    }
    Ind { cols }
}

/// 轉折門檻 = max(10%, 2 × 20 日合理波動)
pub fn thresholds(sig: &[f64]) -> Vec<f64> {
    shape::thresholds(sig)
}

/// 轉折點：高點（high）或低點、在第幾天、價格、第幾天確認
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pivot {
    pub high: bool,
    pub at: usize,
    pub price: f64,
    pub confirmed: usize,
}

/// 門檻隨時間變動的轉折（ml/stock_turning.py 的 zigzag_var）：每天的趨勢（1／−1）與轉折點
pub fn zigzag_var(c: &[f64], th: &[f64]) -> (Vec<f64>, Vec<Pivot>) {
    let (mut state, mut pts) = (Vec::with_capacity(c.len()), Vec::new());
    if c.is_empty() {
        return (state, pts);
    }
    let (mut up, mut ext, mut ext_i) = (true, c[0], 0);
    for (k, (&v, &t)) in c.iter().zip(th).enumerate() {
        if up {
            if v > ext {
                (ext, ext_i) = (v, k);
            } else if v <= ext * (1.0 - t) {
                pts.push(Pivot { high: true, at: ext_i, price: ext, confirmed: k });
                (up, ext, ext_i) = (false, v, k);
            }
        } else if v < ext {
            (ext, ext_i) = (v, k);
        } else if v >= ext * (1.0 + t) {
            pts.push(Pivot { high: false, at: ext_i, price: ext, confirmed: k });
            (up, ext, ext_i) = (true, v, k);
        }
        state.push(if up { 1.0 } else { -1.0 });
    }
    (state, pts)
}

/// 每天在所屬 20% 波段的位置（0 = 低點、1 = 高點）與那個波段的確認日（ml/turning_points.py 的 swing_labels）
pub fn swing_labels(c: &[f64]) -> (Vec<f64>, Vec<Option<usize>>) {
    let (_, pts) = zigzag_var(c, &vec![SWING_TH; c.len()]);
    let mut pos = vec![f64::NAN; c.len()];
    let mut conf = vec![None; c.len()];
    for w in pts.windows(2) {
        let (a, b2) = (w[0], w[1]);
        let (lo, hi) = if a.high { (b2.price, a.price) } else { (a.price, b2.price) };
        for k in a.at..=b2.at {
            pos[k] = (c[k] - lo) / (hi - lo);
            conf[k] = Some(b2.confirmed);
        }
    }
    (pos, conf)
}

/// 今天的形狀（ml/shape_analog.py 的 shape_of；和圖庫相同的算法）：c 是還原價格，confirm 是確認轉向的價位（同單位）
pub fn shape_of(c: &[f64], sig: f64, state: f64, confirm: f64) -> Option<[f64; DIM]> {
    if c.len() <= LOOK || !sig.is_finite() || sig <= 0.0 || confirm == 0.0 {
        return None;
    }
    let m = sig * 20f64.sqrt();
    let k = c.len() - 1;
    let lk = c[k].ln();
    let mut x = [0.0; DIM];
    for (i, xi) in x.iter_mut().take(LOOK / STEP).enumerate() {
        *xi = (c[k - LOOK + STEP * i].ln() - lk) / m;
    }
    x[20] = 3.0 * state;
    x[21] = (confirm / c[k]).ln() / m;
    Some(x)
}

/// 形狀之間的距離（離確認價位那一格 ×GAP_W；和 numpy 的加總順序相同）
pub fn distance(a: &[f64], b: &[f64]) -> f64 {
    let sq: Vec<f64> = a
        .iter()
        .zip(b)
        .enumerate()
        .map(|(j, (x, y))| {
            let d = (x - y) * if j == DIM - 1 { GAP_W } else { 1.0 };
            d * d
        })
        .collect();
    pd::np_sum(&sq).sqrt()
}

/// 自己過去最像現在的一段（比較圖的虛線）
#[derive(Clone, Debug)]
pub struct OwnSeg {
    pub date: NaiveDate,
    pub up: bool,
    pub ret: f64,
    pub scenario: &'static str,
    /// 第 −60、−57…−3、0 天（÷ 當時平常的漲跌幅度）
    pub back: Vec<f64>,
    /// 第 1–30 天
    pub fwd: Vec<f64>,
    pub dist: f64,
}

/// 這檔股票自己過去最像現在的兩段（ml/shape_analog.py 的 own_segments）
pub fn own_segments(c: &[f64], sig: &[f64], th: &[f64], dates: &[NaiveDate], today: Option<&[f64; DIM]>) -> Vec<OwnSeg> {
    let n = c.len();
    let Some(today) = today else { return Vec::new() };
    if n < 2 * LOOK + 1 {
        return Vec::new();
    }
    let (state, confirm) = shape::track(c, th);
    let lc: Vec<f64> = c.iter().map(|v| v.ln()).collect();
    let s20 = 20f64.sqrt();
    let ks: Vec<(usize, f64)> =
        (LOOK..n - LOOK).map(|k| (k, sig[k] * s20)).filter(|&(_, m)| m.is_finite() && m > 0.0).collect();
    if ks.is_empty() {
        return Vec::new();
    }
    let rows: Vec<([f64; DIM], f64, bool)> = ks
        .iter()
        .map(|&(k, m)| {
            let mut x = [0.0; DIM];
            for i in 0..LOOK / STEP {
                x[i] = (lc[k - LOOK + STEP * i] - lc[k]) / m;
            }
            x[20] = 3.0 * state[k];
            x[21] = (confirm[k] / c[k]).ln() / m;
            (x, distance(&x, today), c[k + FWD] > c[k])
        })
        .collect();
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b2| pd::cmp_nan_last(rows[a].1, rows[b2].1).then(a.cmp(&b2)));
    let first = order[0];
    let second = order.iter().copied().find(|&i| rows[i].2 != rows[first].2 && ks[i].0.abs_diff(ks[first].0) >= APART);
    let mut out: Vec<OwnSeg> = std::iter::once(first)
        .chain(second)
        .map(|i| {
            let (k, m) = ks[i];
            let f: Vec<f64> = (1..=FWD).map(|j| (lc[k + j] - lc[k]) / m).collect();
            let code = (if f[HALF - 1] > 0.0 { 0 } else { 2 }) + (if f[FWD - 1] - f[HALF - 1] > 0.0 { 0 } else { 1 });
            let mut back = rows[i].0[..LOOK / STEP].to_vec();
            back.push(0.0);
            OwnSeg { date: dates[k], up: rows[i].2, ret: c[k + FWD] / c[k] - 1.0, scenario: SCEN[code], back, fwd: f, dist: rows[i].1 }
        })
        .collect();
    out.sort_by_key(|s| !s.up); // 漲的在前（穩定排序）
    out
}

/// 現在的位置（頁面「現在的位置」，價格是實際的價格）
#[derive(Clone, Debug)]
pub struct Position {
    pub from_high: bool,
    pub pivot_date: NaiveDate,
    pub pivot_price: f64,
    pub confirmed_date: NaiveDate,
    pub confirmed_price: f64,
    pub ext_date: NaiveDate,
    pub ext_price: f64,
    pub latest: f64,
    pub confirm: f64,
    /// 極值之後的反向極值：(日期, 價格, 之後幾個交易日)
    pub ret: Option<(NaiveDate, f64, usize)>,
}

/// 從哪一個轉折點以來（類型、日期、確認日、漲跌）
#[derive(Clone, Debug)]
pub struct Since {
    pub high: bool,
    pub date: NaiveDate,
    pub confirmed: NaiveDate,
    pub change: f64,
}

/// 每檔最新一天的細節（Python 的 latest[sid]）
#[derive(Clone, Debug)]
pub struct Latest {
    pub short: Vec<(&'static str, f64)>,
    pub state: i32,
    pub threshold: f64,
    pub z20: f64,
    pub move20: f64,
    pub flags: Vec<&'static str>,
    pub since: Option<Since>,
    pub position: Option<Position>,
    /// 今天的形狀（confirm 是還原價格的單位）
    pub shape: Option<[f64; DIM]>,
    pub own: Vec<OwnSeg>,
    pub chart_close: Option<Vec<f64>>,
    pub chart_start: Option<NaiveDate>,
    /// 最近 [`MOVE_DAYS`] 個交易日，每一天自己的漲跌（還原除權息，和前一個交易日比）
    pub moves: Vec<(NaiveDate, f64)>,
}

/// 「過去 30 個交易日」要用的，多留幾天
const MOVE_DAYS: usize = 40;

/// 型態模型的一列（2016 起每一天）
#[derive(Clone, Debug)]
pub struct Row {
    pub date: NaiveDate,
    pub x: [f64; 22],
    pub pos: f64,
    pub conf: Option<NaiveDate>,
    pub state: f64,
}

/// 每檔股票價格、指標、轉折都算好的樣子（mirror_light／follow_market 也要用）
pub struct Stock {
    pub frame: Frame,
    pub ind: Ind,
    pub th: Vec<f64>,
    pub state: Vec<f64>,
    pub pts: Vec<Pivot>,
}

pub fn load_stock(conn: &Connection, sid: &str) -> Result<Option<Stock>> {
    let Some(frame) = shape::stock_frame(conn, sid, None)? else { return Ok(None) };
    let ind = indicators(&frame.close, &frame.volume);
    let th = thresholds(ind.col("sig"));
    let (state, pts) = zigzag_var(&frame.close, &th);
    Ok(Some(Stock { frame, ind, th, state, pts }))
}

/// 一檔股票：型態模型的列（2016 起）與最新一天的細節（ml/stock_turning.py 的 frames() 裡每一檔做的事）
pub fn frame_stock(conn: &Connection, sid: &str) -> Result<Option<(Vec<Row>, Latest)>> {
    let Some(st) = load_stock(conn, sid)? else { return Ok(None) };
    let (c, dates) = (&st.frame.close, &st.frame.dates);
    let n = c.len();
    let (pos, conf) = swing_labels(c);
    let from = train_from();
    let pat: Vec<&[f64]> = PATTERN.iter().map(|k| st.ind.col(k)).collect();
    let rows: Vec<Row> = (0..n)
        .filter(|&k| dates[k] >= from)
        .map(|k| {
            let mut x = [0.0; 22];
            for (j, col) in pat.iter().enumerate() {
                x[j] = col[k];
            }
            Row { date: dates[k], x, pos: pos[k], conf: conf[k].map(|i| dates[i]), state: st.state[k] }
        })
        .collect();
    let last = n - 1;
    let sig = st.ind.col("sig");
    let th_last = st.th[last];
    let scale = st.frame.raw[last] / c[last];
    let lastp = st.pts.last().copied();
    let mut position = None;
    let mut confirm_adj = None;
    if let Some(p) = lastp {
        let after = p.at + 1..n;
        let pick = |range: std::ops::Range<usize>, max: bool| -> usize {
            range.clone().fold(range.start, |best, k| if (max && c[k] > c[best]) || (!max && c[k] < c[best]) { k } else { best })
        };
        let ext_i = pick(after.clone(), !p.high);
        let ext_v = c[ext_i];
        let confirm = if p.high { ext_v * (1.0 + th_last) } else { ext_v * (1.0 - th_last) };
        confirm_adj = Some(confirm);
        let ret = (ext_i + 1 < n).then(|| {
            let rd = pick(ext_i + 1..n, p.high);
            (dates[rd], c[rd] * scale, n - 1 - rd)
        });
        position = Some(Position {
            from_high: p.high,
            pivot_date: dates[p.at],
            pivot_price: p.price * scale,
            confirmed_date: dates[p.confirmed],
            confirmed_price: c[p.confirmed] * scale,
            ext_date: dates[ext_i],
            ext_price: ext_v * scale,
            latest: st.frame.raw[last],
            confirm: confirm * scale,
            ret,
        });
    }
    let shape = confirm_adj.and_then(|cf| shape_of(c, sig[last], st.state[last], cf));
    let own = if position.is_some() { own_segments(c, sig, &st.th, dates, shape.as_ref()) } else { Vec::new() };
    let chart = position.is_some() && n > 61;
    let mut short: Vec<(&'static str, f64)> = SHORT.iter().map(|k| (*k, st.ind.col(k)[last])).collect();
    let r1 = c[last] / c[last - 1] - 1.0;
    short.push(("z1", if sig[last] > 0.0 { r1 / sig[last] } else { 0.0 }));
    let latest = Latest {
        short,
        state: st.state[last] as i32,
        threshold: th_last,
        z20: st.ind.col("z20")[last],
        move20: sig[last] * 20f64.sqrt(),
        flags: FLAG_NAMES.iter().filter(|(k, _)| st.ind.col(k)[last] > 0.0).map(|(_, v)| *v).collect(),
        since: lastp.map(|p| Since { high: p.high, date: dates[p.at], confirmed: dates[p.confirmed], change: c[last] / p.price - 1.0 }),
        position,
        shape,
        own,
        chart_close: chart.then(|| c[n - 61..].iter().map(|v| v * scale).collect()),
        chart_start: chart.then(|| dates[n - 61]),
        moves: (n.saturating_sub(MOVE_DAYS).max(1)..n).map(|k| (dates[k], c[k] / c[k - 1] - 1.0)).collect(),
    };
    Ok(Some((rows, latest)))
}

/// 很多檔一起算（照 ids 的順序；算不出來的略過）
pub fn frames(db: &Path, ids: &[String]) -> Result<(Vec<(String, Row)>, BTreeMap<String, Latest>)> {
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2).max(1));
    let chunk = ids.len().div_ceil(threads).max(1);
    let parts: Vec<Result<Vec<(String, Option<(Vec<Row>, Latest)>)>>> = std::thread::scope(|s| {
        let hs: Vec<_> = ids
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || -> Result<Vec<(String, Option<(Vec<Row>, Latest)>)>> {
                    let conn = shape::open(db)?;
                    part.iter().map(|sid| Ok((sid.clone(), frame_stock(&conn, sid)?))).collect()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("執行緒")).collect()
    });
    let (mut rows, mut latest) = (Vec::new(), BTreeMap::new());
    for part in parts {
        for (sid, got) in part? {
            if let Some((r, l)) = got {
                rows.extend(r.into_iter().map(|x| (sid.clone(), x)));
                latest.insert(sid, l);
            }
        }
    }
    Ok((rows, latest))
}

fn d(x: NaiveDate) -> String {
    x.to_string()
}

impl Position {
    /// 和 Python 的 position 同樣的欄位與順序
    pub fn to_j(&self) -> J {
        let mut v = jo! {
            "from_high" => self.from_high, "pivot_date" => d(self.pivot_date), "pivot_price" => self.pivot_price,
            "confirmed_date" => d(self.confirmed_date), "confirmed_price" => self.confirmed_price,
            "ext_date" => d(self.ext_date), "ext_price" => self.ext_price, "latest" => self.latest, "confirm" => self.confirm,
        };
        if let Some((rd, rp, rn)) = self.ret {
            v.set("ret_date", d(rd));
            v.set("ret_price", rp);
            v.set("ret_days", rn);
        }
        v
    }
}

impl Since {
    pub fn to_j(&self) -> J {
        jo! {"type" => if self.high { "高點" } else { "低點" }, "date" => d(self.date), "confirmed" => d(self.confirmed), "change" => self.change}
    }
}

impl OwnSeg {
    pub fn to_j(&self) -> J {
        jo! {"date" => d(self.date), "up" => self.up, "ret" => self.ret, "scenario" => self.scenario, "back" => self.back.clone(),
             "fwd" => self.fwd.clone(), "dist" => self.dist}
    }
}

impl Latest {
    /// 和 Python 的 latest[sid] 同樣的欄位與順序。`full` = false 時不含 shape、own、chart_close、chart_start
    /// （這四個只在計算時用，Python 最後也會拿掉；另外放在 probs::Item 裡）
    pub fn to_j(&self, full: bool) -> J {
        let mut v = jo! {
            "short" => J::Obj(self.short.iter().map(|(k, x)| ((*k).to_string(), J::Num(*x))).collect()),
            "state" => self.state, "threshold" => self.threshold, "z20" => self.z20, "move20" => self.move20,
            "flags" => J::Arr(self.flags.iter().map(|f| J::from(*f)).collect()),
            "since" => self.since.as_ref().map(Since::to_j), "position" => self.position.as_ref().map(Position::to_j),
        };
        if full {
            v.set("shape", self.shape.map(|s| s.to_vec()));
            v.set("own", J::Arr(self.own.iter().map(OwnSeg::to_j).collect()));
            v.set("chart_close", self.chart_close.clone());
            v.set("chart_start", self.chart_start.map(d));
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zigzag_marks_pivots_and_swing_positions() {
        let c = [100.0, 110.0, 120.0, 100.0, 90.0, 95.0, 110.0, 130.0];
        let (state, pts) = zigzag_var(&c, &[0.15; 8]);
        assert_eq!(state, [1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0]);
        assert_eq!(pts, [Pivot { high: true, at: 2, price: 120.0, confirmed: 3 }, Pivot { high: false, at: 4, price: 90.0, confirmed: 6 }]);
        let (pos, conf) = swing_labels(&[100.0, 130.0, 100.0, 130.0, 100.0]);
        assert!(pos[0].is_nan());
        assert_eq!(pos[1..4], [1.0, 0.0, 1.0]);
        assert_eq!(conf[1..4], [Some(3), Some(4), Some(4)]);
    }

    #[test]
    fn shape_uses_every_third_day_and_the_confirm_gap() {
        let c: Vec<f64> = (0..80).map(|i| 100.0 * (1.001f64).powi(i)).collect();
        let s = shape_of(&c, 0.01, 1.0, c[79] * 0.9).unwrap();
        let m = 0.01 * 20f64.sqrt();
        assert!((s[0] - (c[19].ln() - c[79].ln()) / m).abs() < 1e-12);
        assert!((s[19] - (c[76].ln() - c[79].ln()) / m).abs() < 1e-12);
        assert_eq!(s[20], 3.0);
        assert!((s[21] - 0.9f64.ln() / m).abs() < 1e-12);
        assert!(shape_of(&c[..60], 0.01, 1.0, 1.0).is_none());
    }
}

//! 每檔的機會與比較圖（ml/stock_turning.py 的 future_probs、risk_band、mirror、pair_gap、follow_market、mirror_light、
//! stock_light、live_calibrate）。每檔是一個照 Python 順序的 dict（[`Item::j`]），算的時候用的形狀、自己過去的兩段、
//! 最近 61 個收盤另外放（Python 最後也會從 dict 拿掉）。

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::analog::Library;
use super::frames::{self, Latest, OwnSeg, DIM};
use super::json::{jo, py_round, J};
use super::pd;
use crate::shape;

pub const H: usize = 20;
pub const H5: usize = 5;
pub const H30: usize = 30;
pub const CURVE_DAYS: usize = 30;
pub const SCEN_H: usize = 30;
pub const LIGHTS: [&str; 7] = ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
/// 反向 ETF → 標的
pub const INVERSE: [(&str, &str); 1] = [("00632R", "0050")];
/// 跟著大盤燈號走的自選清單 ETF → 每天大約是加權指數的幾倍
pub const MARKET_LINKED: [(&str, i32); 3] = [("0050", 1), ("00631L", 2), ("00632R", -1)];
const UNVERIFIED: &str = "僅供參考";
const RISK: &str = "風險模型";
/// 灰色範圍用 AI 核心的波動（docs/preregistration/stock_vol_ai_core.md，2026-12-15 通過、使用者選擇上線）
const AI: &str = "AI 核心";
/// scipy 的 norm.ppf(0.10)、(0.25)、(0.50)、(0.75)、(0.90)
const Z: [(u32, f64); 5] =
    [(10, -1.2815515655446004), (25, -0.6744897501960817), (50, 0.0), (75, 0.6744897501960817), (90, 1.2815515655446004)];

/// 反向 ETF：深紅↔深綠、紅↔綠、淺紅↔淺綠、灰不變
pub fn flip(light: &str) -> Option<&'static str> {
    LIGHTS.iter().position(|l| *l == light).map(|i| LIGHTS[6 - i])
}

/// 一檔股票（或自選清單的 ETF）
#[derive(Clone, Debug)]
pub struct Item {
    /// 頁面上的欄位（照 Python 的順序）
    pub j: J,
    pub shape: Option<[f64; DIM]>,
    pub own: Vec<OwnSeg>,
    pub chart_close: Option<Vec<f64>>,
    pub chart_start: Option<NaiveDate>,
}

impl Item {
    /// frames 算好的最新一天（Python 的 latest[sid]）
    pub fn from_latest(l: &Latest) -> Item {
        Item { j: l.to_j(false), shape: l.shape, own: l.own.clone(), chart_close: l.chart_close.clone(), chart_start: l.chart_start }
    }

    pub fn sid(&self) -> &str {
        self.j.get("stock_id").str().unwrap_or("")
    }

    pub(super) fn prob(&mut self) -> &mut J {
        self.j.get_mut("prob").expect("prob")
    }
}

/// 個股的燈號（future_lights.md）：e = 2 ×（一個月後比現在高的機會 − 平常的比例），分界和大盤相同
pub fn stock_light(up: Option<f64>, base: Option<f64>) -> Option<&'static str> {
    let (up, base) = (up?, base?);
    let e = 2.0 * (up - base);
    for (cut, k) in [(0.25, 0), (0.15, 1), (0.05, 2)] {
        if e >= cut {
            return Some(LIGHTS[k]);
        }
    }
    for (cut, k) in [(-0.05, 3), (-0.15, 4), (-0.25, 5)] {
        if e > cut {
            return Some(LIGHTS[k]);
        }
    }
    Some(LIGHTS[6])
}

// ---------------------------------------------------------------- 上線後自動校正（ml/live_calibration.py 的 Calibration）

pub const TURN5: &str = "個股 5 日內確認轉向（全部股票）";
pub const TURN20: &str = "個股 20 日內確認轉向（全部股票）";
pub const TURN30: &str = "個股 30 日內確認轉向（全部股票）";
pub const UP20: &str = "個股 20 日後上漲（線圖比對，全部股票）";
pub const UP30: &str = "個股 30 日後上漲（線圖比對，全部股票）";

pub fn kind_scen(name: &str) -> String {
    format!("個股 30 日走勢：{name}（線圖比對，全部股票）")
}

#[derive(Clone, Debug, Default)]
pub struct Calibration {
    shifts: Vec<(String, f64)>,
}

fn odds_shift(p: f64, a: f64) -> f64 {
    let k = a.exp();
    p * k / (p * k + (1.0 - p))
}

impl Calibration {
    /// 讀今天的校正結果；檔案不存在、格式不對時不調整
    pub fn load(path: &Path) -> Calibration {
        let Ok(d) = J::read(path) else {
            eprintln!("（自動校正的結果讀不到，這次不調整）");
            return Calibration::default();
        };
        let shifts = d
            .get("kinds")
            .entries()
            .iter()
            .filter(|(_, v)| v.get("applied").truthy())
            .map(|(k, v)| (k.clone(), v.get("a_used").f64().unwrap_or(0.0)))
            .filter(|(_, a)| *a != 0.0)
            .collect();
        Calibration { shifts }
    }

    pub fn active(&self) -> bool {
        !self.shifts.is_empty()
    }

    fn a(&self, kind: &str) -> f64 {
        self.shifts.iter().find(|(k, _)| k == kind).map_or(0.0, |x| x.1)
    }

    pub fn adjust(&self, kind: &str, p: &J) -> J {
        let a = self.a(kind);
        match p.f64() {
            Some(v) if a != 0.0 => J::Num(odds_shift(v, a)),
            _ => p.clone(),
        }
    }

    /// 整條（第 1–30 天）：knots 的天數各用自己那一種的 a，之間線性內插，調完越後面不會越小
    fn curve(&self, values: &[f64], knots: &[(usize, &str)]) -> Option<Vec<f64>> {
        let a: Vec<(f64, f64)> = knots.iter().map(|(d, k)| (*d as f64, self.a(k))).collect();
        if a.iter().all(|x| x.1 == 0.0) {
            return None;
        }
        let (xs, ys): (Vec<f64>, Vec<f64>) = a.into_iter().unzip();
        let q: Vec<f64> = values.iter().enumerate().map(|(i, v)| odds_shift(*v, pd::np_interp((i + 1) as f64, &xs, &ys))).collect();
        Some(pd::max_accumulate(&q))
    }

    /// 四種走勢：各自調整後重新加總成 100%
    fn renorm(&self, ps: &[f64], kinds: &[String]) -> Option<Vec<f64>> {
        let a: Vec<f64> = kinds.iter().map(|k| self.a(k)).collect();
        if a.iter().all(|x| *x == 0.0) {
            return None;
        }
        let q: Vec<f64> = ps.iter().zip(&a).map(|(p, a)| odds_shift(*p, *a)).collect();
        let s = pd::np_sum(&q);
        Some(q.iter().map(|v| v / s).collect())
    }
}

/// 照上線結果自動校正（live_calibration.md）：有形狀比對、不是「僅供參考」的股票
fn live_calibrate(cal: &Calibration, x: &mut Item, chart: Option<&mut J>) {
    let p = x.prob();
    if !cal.active() || p.get("turn_shape").is_null() || p.get("turn_label").str() == Some(UNVERIFIED) {
        return;
    }
    let raw = J::Obj(["turn", "turn5", "turn10", "turn30", "up", "up30"].iter().map(|k| ((*k).to_string(), p.get(k).clone())).collect());
    p.set("live_raw", raw);
    let curve = p.get("turn_curve").f64s();
    let new = if p.get("turn_curve").truthy() { cal.curve(&curve, &[(5, TURN5), (20, TURN20), (30, TURN30)]) } else { None };
    if let Some(new) = new {
        p.set("turn_curve", new.iter().map(|v| py_round(*v, 4)).collect::<Vec<_>>());
        p.update(jo! {"turn" => new[19], "turn10" => new[9], "turn30" => new[29]});
        if !p.get("turn5").is_null() {
            p.set("turn5", new[4]);
        }
    } else {
        let t = cal.adjust(TURN20, p.get("turn"));
        p.set("turn", t);
        let t5 = cal.adjust(TURN5, p.get("turn5"));
        p.set("turn5", t5);
    }
    let up = cal.adjust(UP20, p.get("up"));
    p.set("up", up);
    let up30 = cal.adjust(UP30, p.get("up30"));
    p.set("up30", up30);
    if let Some(chart) = chart {
        let Some(J::Arr(sc)) = chart.get_mut("scenarios") else { return };
        if sc.is_empty() {
            return;
        }
        let ps: Vec<f64> = sc.iter().map(|s| s.get("p").f64().unwrap_or(f64::NAN)).collect();
        let kinds: Vec<String> = sc.iter().map(|s| kind_scen(s.get("name").str().unwrap_or(""))).collect();
        if let Some(new) = cal.renorm(&ps, &kinds) {
            for (s, v) in sc.iter_mut().zip(new) {
                // p_raw 是比較圖校正之前的比例，不是「照上線結果調整之前」：另外記，對帳才不會記錯
                let old = s.get("p").clone();
                s.set("live_raw", old);
                s.set("p", v);
            }
        }
    }
}

// ---------------------------------------------------------------- 跟著大盤燈號、反向 ETF

/// 這檔在那天（或之前最後一個交易日）的還原價格
fn close_at(b: &shape::Frame, day: &str) -> f64 {
    let d: NaiveDate = day.parse().expect("日期");
    let i = b.dates.partition_point(|x| *x <= d);
    assert!(i > 0, "{day} 以前沒有價格");
    b.close[i - 1]
}

/// 自選清單的 ETF 跟著大盤燈號走（使用者 2026-12-03 選擇）。算不出來時回傳 false
pub fn follow_market(conn: &Connection, sid: &str, x: &mut Item, k: i32, mk: &J) -> Result<bool> {
    let lp = mk.get("light_position");
    let b = shape::stock_frame(conn, sid, None)?;
    let (true, Some(b)) = (lp.truthy(), b) else { return Ok(false) };
    let latest = *b.raw.last().expect("價格");
    let scale = latest / *b.close.last().expect("價格");
    let at = |day: &J| close_at(&b, day.str().expect("日期")) * scale;
    let lpf = |key: &str| lp.get(key).f64().unwrap_or(f64::NAN);
    let lp_high = lp.get("from_high").truthy();
    let from_high = if k > 0 { lp_high } else { !lp_high };
    let mut pos = jo! {
        "from_high" => from_high, "pivot_date" => lp.get("pivot_date"), "pivot_price" => at(lp.get("pivot_date")),
        "confirmed_date" => lp.get("confirmed_date"), "confirmed_price" => at(lp.get("confirmed_date")),
        "ext_date" => lp.get("ext_date"), "ext_price" => at(lp.get("ext_date")), "latest" => latest,
        "confirm" => at(mk.get("as_of")) * (lpf("confirm") / lpf("latest")).powf(f64::from(k)),
    };
    if lp.get("ret_date").truthy() {
        pos.update(jo! {"ret_date" => lp.get("ret_date"), "ret_price" => at(lp.get("ret_date")), "ret_days" => lp.get("ret_days")});
    }
    let ml = mk.get("light").str().filter(|l| flip(l).is_some());
    let light: J = match ml {
        Some(l) if k > 0 => l.into(),
        Some(l) => flip(l).into(),
        None => J::Null,
    };
    let base_state = mk.get("base_state").f64().unwrap_or(0.0) as i64;
    let sign = if lp_high { 1.0 } else { -1.0 };
    let change = b.close.last().expect("價格") / close_at(&b, lp.get("pivot_date").str().expect("日期")) - 1.0;
    x.j.update(jo! {
        "state" => i64::from(k.signum()) * base_state, "light" => light, "position" => pos, "light_from" => "TAIEX",
        "light_k" => k, "turn_market" => lp.get("turn"), "turn5_market" => lp.get("turn5"),
        "threshold" => ((1.0 + lpf("threshold") * sign).powf(f64::from(k)) - 1.0).abs(),
        "since" => jo! {"type" => if from_high { "高點" } else { "低點" }, "date" => lp.get("pivot_date"),
                        "confirmed" => lp.get("confirmed_date"), "change" => change},
    });
    Ok(true)
}

/// 反向 ETF 的趨勢、現在的位置與確認價位改用標的的反過來（備案：沒跟著大盤燈號時）
pub fn mirror_light(conn: &Connection, sid: &str, x: &mut Item, base: &str, u: &J) -> Result<()> {
    let pu = u.get("position");
    let Some(b) = shape::stock_frame(conn, sid, None)?.filter(|_| pu.truthy()) else { return Ok(()) };
    let latest = *b.raw.last().expect("價格");
    let scale = latest / *b.close.last().expect("價格");
    let at = |day: &J| close_at(&b, day.str().expect("日期")) * scale;
    let puf = |key: &str| pu.get(key).f64().unwrap_or(f64::NAN);
    let mut pos = jo! {
        "from_high" => !pu.get("from_high").truthy(), "pivot_date" => pu.get("pivot_date"), "pivot_price" => at(pu.get("pivot_date")),
        "confirmed_date" => pu.get("confirmed_date"), "confirmed_price" => at(pu.get("confirmed_date")),
        "ext_date" => pu.get("ext_date"), "ext_price" => at(pu.get("ext_date")), "latest" => latest,
        "confirm" => latest * puf("latest") / puf("confirm"),
    };
    if pu.get("ret_date").truthy() {
        pos.update(jo! {"ret_date" => pu.get("ret_date"), "ret_price" => at(pu.get("ret_date")), "ret_days" => pu.get("ret_days")});
    }
    let state = -(u.get("state").f64().unwrap_or(0.0) as i64);
    let ind = frames::indicators(&b.close, &b.volume);
    let sig = ind.col("sig");
    let th = frames::thresholds(sig);
    let confirm = pos.get("confirm").f64().unwrap_or(f64::NAN) / scale;
    let shape = frames::shape_of(&b.close, *sig.last().expect("指標"), state as f64, confirm);
    x.own = frames::own_segments(&b.close, sig, &th, &b.dates, shape.as_ref());
    x.shape = shape;
    x.j.update(jo! {"state" => state, "position" => pos, "light_from" => base});
    let s = u.get("since");
    if s.truthy() {
        let change = b.close.last().expect("價格") / close_at(&b, s.get("date").str().expect("日期")) - 1.0;
        x.j.set("since", jo! {"type" => if s.get("type").str() == Some("低點") { "高點" } else { "低點" }, "date" => s.get("date"),
                              "confirmed" => s.get("confirmed"), "change" => change});
    }
    Ok(())
}

/// 2016 年起，標的和反向 ETF 在 h 個交易日後「一起跌」的比例減「一起漲」的比例（還原股價）
pub fn pair_gap(conn: &Connection, sid: &str, base: &str, h: usize) -> Result<f64> {
    let (Some(fs), Some(fb)) = (shape::stock_frame(conn, sid, None)?, shape::stock_frame(conn, base, None)?) else { return Ok(0.0) };
    let mut w: Vec<(NaiveDate, f64, f64)> = Vec::new();
    let (mut i, mut j) = (0, 0);
    while i < fs.dates.len() && j < fb.dates.len() {
        match fs.dates[i].cmp(&fb.dates[j]) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                w.push((fs.dates[i], fs.close[i], fb.close[j]));
                i += 1;
                j += 1;
            }
        }
    }
    let from = frames::train_from();
    let (mut n, mut down, mut up) = (0usize, 0usize, 0usize);
    for t in 0..w.len().saturating_sub(h) {
        if w[t].0 < from {
            continue;
        }
        let a = w[t + h].2 / w[t].2 - 1.0 > 0.0;
        let b = w[t + h].1 / w[t].1 - 1.0 > 0.0;
        n += 1;
        down += usize::from(!a && !b);
        up += usize::from(a && b);
    }
    if n < 250 {
        return Ok(0.0);
    }
    Ok(down as f64 / n as f64 - up as f64 / n as f64)
}

/// 反向 ETF x 的上漲機會、四種走勢與比較圖的未來走勢，改用標的 u 的結果反過來算
fn mirror(x: &mut Item, u: &Item, charts: &mut J, gap: f64, gap30: f64) {
    let (sid, base) = (x.sid().to_string(), u.sid().to_string());
    let uup = u.j.at(&["prob", "up"]).f64().unwrap_or(f64::NAN);
    x.prob().update(jo! {"up" => pd::clip(1.0 - uup - gap, 0.01, 0.99), "up_raw" => J::Null, "up_label" => UNVERIFIED, "up_from" => base.as_str()});
    let u30 = u.j.at(&["prob", "up30"]).f64();
    x.prob().update(jo! {"up30" => u30.map(|v| pd::clip(1.0 - v - gap30, 0.01, 0.99)), "up30_raw" => J::Null, "up30_label" => UNVERIFIED});
    let cu = charts.get(&base).clone();
    let cx = charts.get_mut(&sid).expect("比較圖");
    let r0 = cx.get("close").arr().last().and_then(J::f64).unwrap_or(f64::NAN);
    let u0 = cu.get("close").arr().last().and_then(J::f64).unwrap_or(f64::NAN);
    let flip_path = |v: &J| -> J { J::from(v.f64s().iter().map(|t| pd::sig5(r0 * u0 / t)).collect::<Vec<_>>()) };
    let band = J::Obj(
        cu.get("band").entries().iter().map(|(k, v)| (format!("q{}", 100 - k[1..].parse::<i64>().unwrap_or(0)), flip_path(v))).collect(),
    );
    cx.set("band", band);
    cx.set("band_source", if cu.has("band_source") { cu.get("band_source").clone() } else { "模擬走法".into() });
    // 虛線也反過來（標的的 25% 是反向 ETF 的 75%）
    let dash = J::Obj(
        cu.get("dash").entries().iter().map(|(k, v)| (format!("q{}", 100 - k[1..].parse::<i64>().unwrap_or(0)), flip_path(v))).collect(),
    );
    cx.set("dash", dash);
    let sc: Vec<J> = cu
        .get("scenarios")
        .arr()
        .iter()
        .rev()
        .enumerate()
        .map(|(j, s)| {
            let mut s = s.clone();
            s.set("name", frames::SCEN[j]);
            let path = if s.get("path").truthy() { flip_path(s.get("path")) } else { J::Null };
            s.set("path", path);
            s
        })
        .collect();
    cx.set("scenarios", sc);
    let uname = if u.j.has("name") { u.j.get("name").clone() } else { "".into() };
    cx.set("mirror_of", jo! {"stock_id" => base.as_str(), "name" => uname, "gap" => gap});
    cx.set("own_in_examples", J::Null);
}

/// 風險模型的灰色範圍：以現在價格為中心上下對稱，第 t 個交易日（0–30）的百分位
pub fn risk_band(latest: f64, vol: f64) -> J {
    let s: Vec<f64> = (0..=SCEN_H).map(|t| vol * (t as f64 / 252.0).sqrt()).collect();
    J::Obj(Z.iter().map(|(q, z)| (format!("q{q}"), J::from(s.iter().map(|v| pd::sig5(latest * (z * v).exp())).collect::<Vec<_>>()))).collect())
}

// ---------------------------------------------------------------- 未來一個月的機會

/// 每晚跑的時候讀進來的檔案和資料庫的數字（ml/stock_turning.py 讀的那些）
pub struct Checks {
    pub turn: J,
    pub ud: J,
    pub ud30: J,
    pub chart: J,
    pub week: J,
    pub turn30: J,
    pub band: J,
    pub dir_today: J,
}

impl Checks {
    pub fn read(dir: &Path) -> Result<Checks> {
        let r = |f: &str| J::read(&dir.join(f));
        Ok(Checks {
            turn: r("turn_probability_check.json")?,
            ud: r("chart_up_down_check.json")?,
            ud30: r("chart_up_down_check_30.json")?,
            chart: r("chart_compare_check.json")?,
            week: r("turn_week_check.json")?,
            turn30: r("turn_30_check.json")?,
            band: r("chart_band_check.json")?,
            dir_today: r("stock_direction_today.json")?,
        })
    }
}

/// 風險模型最新一天每檔的 20 日波動與暴漲暴跌機會（資料庫裡是空值的是 None，和 Python 相同）
pub type Risk = HashMap<String, Option<f64>>;

/// AI 核心最新一天每檔的波動（`fincial ai-vol` 寫的 ai_vol_20），只用和風險模型同一天的；當天沒有就是空的（灰色範圍改用風險模型）
pub fn ai_vol_today(conn: &Connection) -> Result<HashMap<String, f64>> {
    let mut st = conn.prepare(
        "SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'ai_vol_20' AND date = \
         (SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20') ORDER BY model_version",
    )?;
    let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))?;
    let mut out = HashMap::new();
    for row in rows {
        let (sid, v) = row?;
        if let Some(v) = v.filter(|v| v.is_finite() && *v > 0.0) {
            out.insert(sid, v);
        }
    }
    Ok(out)
}

pub fn risk_today(conn: &Connection) -> Result<(Risk, Risk)> {
    let last: Option<String> =
        conn.query_row("SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20'", [], |r| r.get(0))?;
    let (mut vol, mut ext) = (HashMap::new(), HashMap::new());
    let mut st = conn.prepare(
        "SELECT id, metric, value FROM risk_predictions WHERE scope = 'stock' AND date = ? AND metric IN ('pred_vol_20', 'p_extreme_20') \
         ORDER BY model_version",
    )?;
    let rows = st.query_map([last], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?)))?;
    for row in rows {
        let (sid, m, v) = row?;
        if m == "pred_vol_20" { vol.insert(sid, v) } else { ext.insert(sid, v) };
    }
    Ok((vol, ext))
}

fn ne_unverified(v: &J) -> bool {
    v.str() != Some(UNVERIFIED)
}

fn label_or(v: &J, key: &str) -> J {
    if v.has(key) { v.get(key).clone() } else { UNVERIFIED.into() }
}

/// 每檔加上 prob（轉折、一週、30 天每一天、上漲、30 天上漲…），回傳每檔的比較圖（Python 的 future_probs）
#[allow(clippy::too_many_arguments)]
pub fn future_probs(
    conn: &Connection,
    lib: &Library,
    ck: &Checks,
    cal: &Calibration,
    items: &mut [Item],
    names: &HashMap<String, String>,
) -> Result<J> {
    let check = ck.turn.at(&["stock", "turn"]);
    let label = label_or(check, "判定");
    let curve = check.get("curve");
    let (vol, ext) = risk_today(conn)?;
    let ai_vol = ai_vol_today(conn)?;
    let dirs = ck.dir_today.get("stocks");
    for x in items.iter_mut() {
        let sid = x.sid().to_string();
        let p = x.j.get("position").clone();
        let mut v = vol.get(&sid).copied().flatten();
        let mut own = false;
        let move20 = x.j.get("move20");
        if v.is_none() && move20.truthy() {
            v = Some(move20.f64().unwrap_or(f64::NAN) * (252.0f64 / 20.0).sqrt());
            own = true;
        }
        let (mut turn, mut walk5) = (J::Null, J::Null);
        if let Some(v) = v.filter(|v| p.truthy() && *v != 0.0) {
            let g = (p.get("confirm").f64().unwrap_or(f64::NAN) / p.get("latest").f64().unwrap_or(f64::NAN)).ln().abs();
            let mut t = pd::clip(2.0 * (1.0 - pd::ndtr(g / (v * (20.0f64 / 252.0).sqrt()))), 0.0, 1.0);
            walk5 = pd::clip(2.0 * (1.0 - pd::ndtr(g / (v * (H5 as f64 / 252.0).sqrt()))), 0.0, 1.0).into();
            if curve.truthy() && !own {
                t = pd::np_interp(t, &curve.get("x").f64s(), &curve.get("y").f64s());
            }
            turn = t.into();
        }
        let d = dirs.get(&sid);
        x.j.set(
            "prob",
            jo! {
                "turn" => turn, "turn_label" => if own { UNVERIFIED.into() } else { label.clone() }, "turn5_walk" => walk5,
                "beat" => d.get("p_rel"), "up" => d.get("p_up"), "extreme" => ext.get(&sid).copied().flatten(),
                "vol_source" => if own { "最近三個月的漲跌" } else { RISK },
            },
        );
    }
    let curve = ck.ud.get("curve");
    let curve30 = ck.ud30.get("curve");
    let scen_curves = ck.chart.at(&["四種走勢", "curves"]);
    let wb = if ck.week.get("採用").str() == Some("B") { ck.week.at(&["候選", "B"]).clone() } else { J::Null };
    let t30c = ck.turn30.get("天數");
    let curve_label = if wb.truthy() && ["10", "30"].iter().all(|h| t30c.at(&[h, "採用"]).str() == Some("B")) {
        t30c.at(&["30", "候選", "B", "判定"]).clone()
    } else {
        J::Null
    };
    let mut charts = J::obj();
    let shaped: Vec<usize> = (0..items.len()).filter(|&i| items[i].shape.is_some() && !items[i].j.at(&["prob", "turn"]).is_null()).collect();
    for &i in &shaped {
        let x = &mut items[i];
        let sid = x.sid().to_string();
        let shape = x.shape.expect("形狀");
        let near = lib.nearest(&shape, None);
        let (q, u) = lib.shares(&near);
        let pos = x.j.get("position").clone();
        let move20 = x.j.get("move20").clone();
        if x.chart_close.as_ref().is_some_and(|c| !c.is_empty()) && move20.truthy() {
            let mut ch = jo! {"name" => if x.j.has("name") { x.j.get("name").clone() } else { "".into() },
                              "confirm" => pos.get("confirm"), "from_high" => pos.get("from_high")};
            let body = lib.chart(
                pos.get("latest").f64().unwrap_or(f64::NAN),
                move20.f64().unwrap_or(f64::NAN),
                x.chart_close.as_deref().unwrap_or(&[]),
                &x.chart_start.map(|d| d.to_string()).unwrap_or_default(),
                &near,
                names,
                scen_curves,
                &sid,
                &x.own,
                &shape,
            );
            ch.update(body);
            charts.set(&sid, ch);
        }
        let prob = x.prob();
        let t0 = prob.get("turn").f64().unwrap_or(f64::NAN);
        prob.set("turn_walk", t0);
        prob.set("turn_shape", q);
        prob.set("turn", (t0 + q) / 2.0);
        let turn_label = prob.get("turn_label").clone();
        let vol_risk = prob.get("vol_source").str() == Some(RISK);
        if wb.truthy() && !prob.get("turn5_walk").is_null() {
            let y5: Vec<f64> = near.iter().map(|&k| lib.y5[k]).collect();
            let q5 = pd::np_mean(&y5);
            let mut t5 = (prob.get("turn5_walk").f64().unwrap_or(f64::NAN) + q5) / 2.0;
            if wb.get("curve").truthy() && vol_risk {
                t5 = pd::np_interp(t5, &wb.at(&["curve", "x"]).f64s(), &wb.at(&["curve", "y"]).f64s());
            }
            let lab = if ne_unverified(&turn_label) { label_or(&wb, "判定") } else { UNVERIFIED.into() };
            prob.update(jo! {"turn5" => t5, "turn5_shape" => q5, "turn5_label" => lab});
        }
        if curve_label.truthy() && vol_risk && ne_unverified(&turn_label) {
            let g = (pos.get("confirm").f64().unwrap_or(f64::NAN) / pos.get("latest").f64().unwrap_or(f64::NAN)).ln().abs();
            let v = vol[&sid].expect("風險模型的波動");
            let wk: Vec<f64> = (1..=CURVE_DAYS)
                .map(|k| pd::clip(2.0 * (1.0 - pd::ndtr(g / (v * (k as f64 / 252.0).sqrt()))), 0.0, 1.0))
                .collect();
            let cur = lib.turn_curve(&near, &wk);
            prob.update(jo! {"turn_curve" => cur.iter().map(|v| py_round(*v, 4)).collect::<Vec<_>>(), "turn10" => cur[9],
                             "turn30" => cur[29], "turn30_label" => curve_label.clone()});
        }
        let up_model = prob.get("up").clone();
        prob.set("up_model", up_model);
        if curve.truthy() {
            prob.set("up", pd::np_interp(u, &curve.get("x").f64s(), &curve.get("y").f64s()));
            prob.set("up_label", if ne_unverified(&turn_label) { label_or(&ck.ud, "判定") } else { UNVERIFIED.into() });
            prob.set("up_raw", u);
        }
        let f30: Vec<f64> = near.iter().map(|&k| lib.fwd[k][H30 - 1]).filter(|v| !v.is_nan()).collect();
        if curve30.truthy() && !f30.is_empty() {
            let raw30 = f30.iter().filter(|v| **v > 0.0).count() as f64 / f30.len() as f64;
            let lab = if ne_unverified(&turn_label) { label_or(&ck.ud30, "判定") } else { UNVERIFIED.into() };
            prob.update(jo! {"up30" => pd::np_interp(raw30, &curve30.get("x").f64s(), &curve30.get("y").f64s()), "up30_raw" => raw30,
                             "up30_label" => lab});
        }
        live_calibrate(cal, x, charts.get_mut(&sid));
    }
    // 灰色範圍：用風險模型預測波動的股票，2026-12-15 起用 AI 核心的波動（風險模型加上神經網路的修正）；
    // 當天沒有 AI 核心的波動時，風險模型的範圍檢驗通過就用風險模型的；ETF 維持模擬走法
    let band_ok = ck.band.get("判定").str() == Some("有歷史驗證");
    for &i in &shaped {
        let x = &items[i];
        let sid = x.sid();
        let Some(ch) = charts.get_mut(sid) else { continue };
        let v = vol.get(sid).copied().flatten().filter(|v| *v != 0.0);
        let stock = x.j.at(&["prob", "vol_source"]).str() == Some(RISK) && v.is_some();
        let latest = x.j.at(&["position", "latest"]).f64().unwrap_or(f64::NAN);
        let source = match ai_vol.get(sid) {
            Some(a) if stock => {
                ch.set("band", risk_band(latest, *a));
                AI
            }
            _ if stock && band_ok => {
                ch.set("band", risk_band(latest, v.expect("波動")));
                RISK
            }
            _ => "模擬走法",
        };
        ch.set("band_source", source);
    }
    // 跟著大盤燈號走的 ETF：轉向的機會用大盤的
    for x in items.iter_mut() {
        if x.j.get("light_from").str() == Some("TAIEX") {
            let mt = x.j.get("turn_market").clone();
            let m5 = if wb.truthy() { x.j.get("turn5_market").clone() } else { J::Null };
            x.prob().update(jo! {
                "turn" => mt.clone(), "turn_walk" => mt, "turn_shape" => J::Null, "turn_label" => UNVERIFIED, "turn_from" => "TAIEX",
                "turn5" => m5.clone(), "turn5_walk" => m5, "turn5_shape" => J::Null, "turn5_label" => UNVERIFIED,
            });
        }
    }
    // 反向 ETF：改用標的的結果反過來算；沒有標的可以對照的就不顯示
    for i in 0..items.len() {
        let sid = items[i].sid().to_string();
        let base = INVERSE.iter().find(|(s, _)| *s == sid).map(|x| x.1);
        let name_inverse = sid.ends_with('R') && items[i].j.get("name").str().is_some_and(|n| n.contains('反'));
        if base.is_none() && !name_inverse {
            continue;
        }
        let u = base.and_then(|b| items.iter().rposition(|y| y.sid() == b)).map(|k| items[k].clone());
        if let Some(u) = &u
            && items[i].j.get("light_from").str() == Some(u.sid())
        {
            let keys = ["turn", "turn_walk", "turn_shape", "turn_label", "turn5", "turn5_walk", "turn5_shape", "turn5_label"];
            let mut up = J::Obj(keys.iter().map(|k| ((*k).to_string(), u.j.at(&["prob", k]).clone())).collect());
            up.set("turn_from", u.sid());
            items[i].prob().update(up);
        }
        let ok = u.as_ref().is_some_and(|u| !u.j.at(&["prob", "up_raw"]).is_null() && charts.has(u.sid())) && charts.has(&sid);
        if !ok {
            items[i].prob().update(jo! {"up" => J::Null, "up_raw" => J::Null, "up30" => J::Null, "up30_raw" => J::Null});
            charts.remove(&sid);
            continue;
        }
        let u = u.expect("標的");
        let gap = pair_gap(conn, &sid, u.sid(), H)?;
        let gap30 = pair_gap(conn, &sid, u.sid(), H30)?;
        mirror(&mut items[i], &u, &mut charts, gap, gap30);
    }
    for x in items.iter_mut() {
        for k in ["turn_market", "turn5_market"] {
            x.j.remove(k);
        }
    }
    Ok(charts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lights_follow_the_cut_points() {
        let base = Some(0.54);
        let at = |up: f64| stock_light(Some(up), base);
        assert_eq!(at(0.54 + 0.125), Some("深紅"));
        assert_eq!(at(0.54 + 0.10), Some("紅"));
        assert_eq!(at(0.54), Some("灰"));
        assert_eq!(at(0.54 - 0.10), Some("綠"));
        assert_eq!(at(0.20), Some("深綠"));
        assert_eq!(stock_light(None, base), None);
        assert_eq!(flip("深紅"), Some("深綠"));
        assert_eq!(flip("灰"), Some("灰"));
    }

    #[test]
    fn calibration_shift_keeps_zero_and_one() {
        assert_eq!(odds_shift(0.0, 0.7), 0.0);
        assert_eq!(odds_shift(1.0, -0.7), 1.0);
        assert!((odds_shift(0.5, 0.0) - 0.5).abs() < 1e-15);
    }

    #[test]
    fn risk_band_is_symmetric_around_today() {
        let b = risk_band(100.0, 0.3);
        assert_eq!(b.get("q50").f64s()[30], 100.0);
        assert_eq!(b.get("q10").f64s()[0], 100.0);
        assert!(b.get("q90").f64s()[30] > 100.0 && b.get("q10").f64s()[30] < 100.0);
    }
}

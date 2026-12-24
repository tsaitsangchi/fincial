//! 過去 30 個交易日每檔的燈號與「預測與實際對照」（ml/stock_turning.py 的 light_history、origin_forecast、forecast_at）。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::analog::Library;
use super::frames::{self, Latest, Row};
use super::json::{jo, py_round, J};
use super::pd;
use super::probs::{flip, stock_light, Item, CURVE_DAYS, LIGHTS, UP20};
use crate::shape;

const LIGHT_DAYS: usize = 30;
pub const CURVE_BACKFILL: &str = "turn_curve_backfill.json";
const CURVE_RULE: &str =
    "turn_30.md 的 B：第 k 天 =（k 天的隨機漫步，最像的 200 個例子 k 天內確認轉向的比例）的平均；圖庫只用那天以前 60 天的例子";

fn code(light: Option<&str>) -> String {
    light.and_then(|l| LIGHTS.iter().position(|x| *x == l)).map_or_else(|| "-".to_string(), |i| (i + 1).to_string())
}

fn tables(conn: &Connection) -> Result<BTreeSet<String>> {
    let mut st = conn.prepare("SELECT name FROM sqlite_master WHERE type = 'table'")?;
    let v = st.query_map([], |r| r.get::<_, String>(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(v)
}

/// 過去 30 個交易日每檔的燈號（每一天是那一天說的機會換成的燈號）、每天的趨勢、預測與實際對照
#[allow(clippy::too_many_arguments)]
pub fn light_history(
    conn: &Connection,
    db: &Path,
    out_dir: &Path,
    data_dir: &Path,
    lib: &Library,
    allx: &[(&String, &Row)],
    stocks: &[Item],
    watch: &[Item],
    last: NaiveDate,
) -> Result<J> {
    let all_days: BTreeSet<NaiveDate> = allx.iter().map(|(_, r)| r.date).filter(|d| *d <= last).collect();
    let window: Vec<NaiveDate> = all_days.iter().rev().take(LIGHT_DAYS + 1).rev().copied().collect();
    let (origin, days) = (window[0], &window[1..]);
    let dstr: Vec<String> = days.iter().map(|d| d.to_string()).collect();
    let today = last.to_string();
    let tbl = tables(conn)?;
    let q = vec!["?"; dstr.len()].join(",");
    let mut log: HashMap<(String, String), String> = HashMap::new();
    if tbl.contains("light_log") {
        let mut st = conn.prepare(&format!("SELECT date, id, light FROM light_log WHERE date IN ({q})"))?;
        let rows = st.query_map(rusqlite::params_from_iter(dstr.iter()), |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
        for row in rows {
            let (d, i, v) = row?;
            if LIGHTS.contains(&v.as_str()) {
                log.insert((d, i), v);
            }
        }
    }
    let mut told: HashMap<(String, String), Option<&'static str>> = HashMap::new();
    if tbl.contains("prediction_log") {
        let mut st = conn.prepare(&format!("SELECT date, id, p, base FROM prediction_log WHERE kind = ? AND date IN ({q})"))?;
        let params: Vec<&str> = std::iter::once(UP20).chain(dstr.iter().map(String::as_str)).collect();
        let rows = st.query_map(rusqlite::params_from_iter(params), |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<f64>>(2)?, r.get::<_, Option<f64>>(3)?))
        })?;
        for row in rows {
            let (d, i, p, b) = row?;
            told.insert((d, i), stock_light(p, b));
        }
    }
    let logged: BTreeSet<&String> = log.keys().filter(|(_, i)| i != "TAIEX").map(|(d, _)| d).collect();
    let mut now: HashMap<&str, String> = HashMap::new();
    for x in stocks.iter().chain(watch) {
        now.insert(x.sid(), code(x.j.get("light").str()));
    }
    let dash = "-".to_string();
    let code_at = |ds: &String, sid: &str| -> String {
        if *ds == today {
            return now.get(sid).cloned().unwrap_or_else(|| dash.clone());
        }
        if logged.contains(ds) {
            return code(log.get(&(ds.clone(), sid.to_string())).map(String::as_str));
        }
        code(told.get(&(ds.clone(), sid.to_string())).copied().flatten())
    };
    let ids: Vec<&str> = stocks.iter().map(Item::sid).collect();
    let logged_from = logged.iter().map(|s| s.as_str()).chain([today.as_str()]).min().expect("今天").to_string();
    let mut out = jo! {
        "days" => dstr.clone(), "recon" => dstr.iter().map(|ds| J::from(*ds != today && !logged.contains(ds))).collect::<Vec<_>>(),
        "logged_from" => logged_from,
        "stocks" => J::Obj(ids.iter().map(|sid| ((*sid).to_string(), J::from(dstr.iter().map(|ds| code_at(ds, sid)).collect::<String>()))).collect()),
        "watch" => J::obj(),
    };
    let n5 = J::read(&data_dir.join("market_next5.json"))?;
    let market: HashMap<&str, &J> =
        n5.get("history").arr().iter().filter_map(|d| d.get("date").str().map(|ds| (ds, d.get("light")))).collect();
    let mut wj = J::obj();
    for x in watch {
        if x.j.get("light_from").str() != Some("TAIEX") {
            continue;
        }
        let inv = x.j.get("light_k").f64().unwrap_or(1.0) < 0.0;
        let seq: String = dstr
            .iter()
            .map(|ds| {
                if *ds == today {
                    return now.get(x.sid()).cloned().unwrap_or_else(|| dash.clone());
                }
                let v: Option<&str> = log.get(&(ds.clone(), "TAIEX".to_string())).map(String::as_str).or_else(|| market.get(ds.as_str()).and_then(|v| v.str()));
                code(if inv { v.and_then(flip) } else { v })
            })
            .collect();
        wj.set(x.sid(), seq);
    }
    out.set("watch", wj);
    out.set(
        "watch_recon",
        dstr.iter().map(|ds| J::from(*ds != today && !log.contains_key(&(ds.clone(), "TAIEX".to_string())))).collect::<Vec<_>>(),
    );
    let dayset: BTreeSet<NaiveDate> = days.iter().copied().collect();
    let mut tmap: HashMap<(String, &str), char> = HashMap::new();
    for (s, r) in allx {
        if dayset.contains(&r.date) && !r.state.is_nan() {
            tmap.insert((r.date.to_string(), s.as_str()), if r.state > 0.0 { 'U' } else { 'D' });
        }
    }
    out.set(
        "trend",
        J::Obj(
            ids.iter()
                .map(|sid| ((*sid).to_string(), J::from(dstr.iter().map(|ds| tmap.get(&(ds.clone(), *sid)).copied().unwrap_or('-')).collect::<String>())))
                .collect(),
        ),
    );
    let mut fc = origin_forecast(conn, db, out_dir, lib, origin, &ids)?;
    let t30 = J::read(&data_dir.join("turn_30_check.json"))?;
    if !t30.is_null() {
        fc.set("weekly", t30.get("每週全部股票一起看 30 天（描述）"));
    }
    out.set("forecast", fc);
    Ok(out)
}

/// 每檔在 `days` 每一天自己的漲跌（那天沒有交易是空的）：頁面畫成「實際：這檔每天」。寫著日期的格子，
/// 實際的紅、綠只能是那一天自己的漲跌（使用者 2026-12-22 問「12/21 實際也是漲，為什麼也是綠燈?」）
pub fn own_moves(days: &J, ids: &[&str], latest: &[&BTreeMap<String, Latest>]) -> J {
    let one = |sid: &str| -> Option<J> {
        let moves: BTreeMap<String, f64> = latest.iter().find_map(|l| l.get(sid))?.moves.iter().map(|(d, m)| (d.to_string(), *m)).collect();
        Some(J::Arr(days.arr().iter().map(|d| J::from(d.str().and_then(|d| moves.get(d)).map(|m| py_round(*m, 5)))).collect()))
    };
    J::Obj(ids.iter().filter_map(|sid| Some(((*sid).to_string(), one(sid)?))).collect())
}

/// 30 個交易日前那天（origin）算的接下來 30 天每一天的機會：有記錄用記錄，沒有的用 forecast_at 重算（存在 CURVE_BACKFILL）
fn origin_forecast(conn: &Connection, db: &Path, out_dir: &Path, lib: &Library, origin: NaiveDate, ids: &[&str]) -> Result<J> {
    let ostr = origin.to_string();
    let tbl = tables(conn)?;
    let mut logged: BTreeMap<String, J> = BTreeMap::new();
    if tbl.contains("turn_curve_log") && tbl.contains("light_log") {
        let mut st = conn.prepare("SELECT id, state FROM light_log WHERE date = ?")?;
        let states: HashMap<String, i64> =
            st.query_map([&ostr], |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut st = conn.prepare("SELECT id, curve FROM turn_curve_log WHERE date = ?")?;
        for row in st.query_map([&ostr], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (i, cv) = row?;
            if let Some(s) = states.get(&i) {
                logged.insert(i, jo! {"trend" => *s, "curve" => serde_json::from_str::<J>(&cv)?});
            }
        }
    }
    if !logged.is_empty() {
        let stocks = J::Obj(ids.iter().filter_map(|s| logged.get(*s).map(|v| ((*s).to_string(), v.clone()))).collect());
        return Ok(jo! {"origin" => ostr, "recon" => false, "stocks" => stocks});
    }
    let path = out_dir.join(CURVE_BACKFILL);
    let mut cache = J::read(&path).unwrap_or(J::Null);
    if cache.get("rule").str() != Some(CURVE_RULE) {
        cache = jo! {"rule" => CURVE_RULE, "days" => J::obj()};
    }
    let mut got = cache.at(&["days", &ostr]).clone();
    if got.is_null() {
        got = J::obj();
    }
    let need: Vec<&str> = ids.iter().copied().filter(|s| !got.has(s)).collect();
    if !need.is_empty() {
        got.update(forecast_at(conn, db, lib, origin, &need)?);
        for s in &need {
            if !got.has(s) {
                got.set(s, J::Null);
            }
        }
        let mut sorted = got.entries().to_vec();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        got = J::Obj(sorted);
        let mut days = cache.get("days").entries().to_vec();
        match days.iter_mut().find(|(d, _)| *d == ostr) {
            Some(e) => e.1 = got.clone(),
            None => days.push((ostr.clone(), got.clone())),
        }
        days.sort_by(|a, b| a.0.cmp(&b.0));
        let keep = days[days.len().saturating_sub(3)..].to_vec();
        std::fs::write(&path, jo! {"rule" => CURVE_RULE, "days" => J::Obj(keep)}.compact())?;
        println!("  預測與實際對照：重算 {ostr}（{} 檔）", need.len());
    }
    let stocks = J::Obj(ids.iter().filter(|s| got.get(s).truthy()).map(|s| ((*s).to_string(), got.get(s).clone())).collect());
    Ok(jo! {"origin" => ostr, "recon" => true, "stocks" => stocks})
}

/// 那一天收盤後、只用當天已經知道的資料重算的「接下來第 1–30 個交易日以前確認轉向的機會」與當天的趨勢
fn forecast_at(conn: &Connection, _db: &Path, lib: &Library, day: NaiveDate, ids: &[&str]) -> Result<J> {
    let ds = day.to_string();
    let vd: Option<String> = conn.query_row(
        "SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date <= ?",
        [&ds],
        |r| r.get(0),
    )?;
    let mut vol: HashMap<String, Option<f64>> = HashMap::new();
    let mut st = conn
        .prepare("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date = ? ORDER BY model_version")?;
    for row in st.query_map([vd], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (i, v) = row?;
        vol.insert(i, v);
    }
    let mut rows: Vec<(&str, i64, f64, f64, [f64; frames::DIM])> = Vec::new();
    for sid in ids {
        let Some(v) = vol.get(*sid).copied().flatten().filter(|v| *v != 0.0) else { continue };
        let Some(b) = shape::stock_frame(conn, sid, Some(day))? else { continue };
        if b.close.len() <= shape::LOOK {
            continue;
        }
        let c = &b.close;
        let ind = frames::indicators(c, &b.volume);
        let sig = ind.col("sig");
        let th = frames::thresholds(sig);
        let (state, pts) = frames::zigzag_var(c, &th);
        let Some(p) = pts.last() else { continue };
        let after = &c[p.at + 1..];
        let t = *th.last().expect("門檻");
        let confirm = if p.high {
            after.iter().copied().fold(f64::INFINITY, f64::min) * (1.0 + t)
        } else {
            after.iter().copied().fold(f64::NEG_INFINITY, f64::max) * (1.0 - t)
        };
        let st_last = *state.last().expect("趨勢");
        let last_c = *c.last().expect("價格");
        if let Some(shape) = frames::shape_of(c, *sig.last().expect("指標"), st_last, confirm) {
            rows.push((sid, st_last as i64, (confirm / last_c).ln().abs(), v, shape));
        }
    }
    if rows.is_empty() {
        return Ok(J::obj());
    }
    let cutoff = day - chrono::Duration::days(60);
    let ok: Vec<usize> = (0..lib.len()).filter(|&i| lib.date[i] < cutoff && !lib.t30[i].is_nan()).collect();
    let mut out = J::obj();
    for (sid, st, g, v, shape) in rows {
        let near = lib.nearest(&shape, Some(&ok));
        let wk: Vec<f64> = (1..=CURVE_DAYS).map(|k| pd::clip(2.0 * (1.0 - pd::ndtr(g / (v * (k as f64 / 252.0).sqrt()))), 0.0, 1.0)).collect();
        let cur = lib.turn_curve(&near, &wk);
        out.set(sid, jo! {"trend" => st, "curve" => cur.iter().map(|x| py_round(*x, 4)).collect::<Vec<_>>()});
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dated_cell_shows_that_days_own_move() {
        let day = |d: &str| d.parse::<NaiveDate>().unwrap();
        let latest = |moves: Vec<(NaiveDate, f64)>| Latest {
            short: Vec::new(),
            state: 1,
            threshold: 0.1,
            z20: 0.0,
            move20: 0.1,
            flags: Vec::new(),
            since: None,
            position: None,
            shape: None,
            own: Vec::new(),
            chart_close: None,
            chart_start: None,
            moves,
        };
        // 4979：12/21 漲 10%（燈號是淺綠也一樣是漲）；1234 在 12/18 停牌
        let a = BTreeMap::from([("4979".to_string(), latest(vec![(day("2026-12-17"), 0.02), (day("2026-12-18"), 0.0208), (day("2026-12-21"), 0.1)]))]);
        let b = BTreeMap::from([("1234".to_string(), latest(vec![(day("2026-12-17"), -0.01), (day("2026-12-21"), -0.03)]))]);
        let days = J::from(vec!["2026-12-18".to_string(), "2026-12-21".to_string()]);
        let got = own_moves(&days, &["4979", "1234", "沒有"], &[&a, &b]);
        let row = |sid: &str| got.get(sid).arr().iter().map(J::f64).collect::<Vec<_>>();
        assert_eq!((row("4979"), row("1234")), (vec![Some(0.0208), Some(0.1)], vec![None, Some(-0.03)]));
        assert!(got.get("沒有").is_null());
    }
}

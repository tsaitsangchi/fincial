//! 預測對帳（ml/stock_turning.py 的 chart_rows、resolve_chart，ml/prediction_ledger.py 的 record_rows、record_lights、
//! record_curves）。只新增（INSERT OR IGNORE）與到期後填答案，不改已經記下的機會。

use std::collections::BTreeMap;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::json::{py_float, J};
use super::{airank, frames};
use super::probs::{kind_scen, Item, CURVE_DAYS, H, H30, H5, SCEN_H, TURN20, TURN30, TURN5, UP20, UP30};
use crate::shape;

const TURN5_FROM: &str = "2026-12-03";
pub const TURN30_FROM: &str = "2026-12-04";
pub const KIND_LOW: &str = "個股 20 日跑贏加權指數（拐點低檔名單）";
pub const KIND_HIGH: &str = "個股 20 日跑贏加權指數（拐點高檔名單）";
pub const KIND_REBOUND: &str = "個股 5 日跑贏加權指數（短期反彈名單）";
pub const KIND_PULLBACK: &str = "個股 5 日跑贏加權指數（漲多拉回名單）";
const HALF: usize = 15;

/// 預測對帳的一列 (date, kind, id, horizon, p, base, p_raw)
#[derive(Clone, Debug, PartialEq)]
pub struct LedgerRow {
    pub date: String,
    pub kind: String,
    pub id: String,
    pub horizon: i64,
    pub p: f64,
    pub base: Option<f64>,
    pub p_raw: Option<f64>,
}

impl LedgerRow {
    pub fn new(date: &str, kind: &str, id: &str, horizon: usize, p: f64, base: &J, p_raw: &J) -> LedgerRow {
        LedgerRow { date: date.into(), kind: kind.into(), id: id.into(), horizon: horizon as i64, p, base: base.f64(), p_raw: p_raw.f64() }
    }
}

fn starts_verified(v: &J) -> bool {
    v.str().unwrap_or("").starts_with("有歷史驗證")
}

/// 頁面上每檔股票的轉折、上漲與四種走勢的機會（只記選股範圍裡、用風險模型預測漲跌幅度的股票）
pub fn chart_rows(day: &str, stocks: &[Item], charts: &J, ck: &super::probs::Checks) -> Vec<LedgerRow> {
    let tc = ck.turn.at(&["stock", "turn"]);
    let wc = ck.week.at(&["候選", "B"]);
    let base30 = ck.turn30.at(&["天數", "30", "候選", "B", "平常比例（2012–2015）"]);
    let sb = ck.chart.at(&["四種走勢", "平常比例（2016–2020）"]);
    let mut rows = Vec::new();
    for x in stocks {
        let p = x.j.get("prob");
        let sid = x.sid();
        let lr = p.get("live_raw");
        let f = |k: &str| p.get(k).f64().unwrap_or(f64::NAN);
        // 頁面上的機會（照核心 AI 的排名；2026-12-22 的資料起）；線圖比對的照舊記在下面，以後可以比哪一種準
        let by_ai = airank::ranked(p);
        if by_ai && day >= airank::LOGGED_FROM {
            rows.push(LedgerRow::new(day, airank::UP20, sid, H, f("up"), p.get("up_base"), lr.get("up_ai")));
            rows.push(LedgerRow::new(day, airank::UP30, sid, H30, f("up30"), p.get("up30_base"), lr.get("up30_ai")));
        }
        if p.get("turn_shape").is_null() || p.get("turn_label").str() == Some("僅供參考") {
            continue;
        }
        rows.push(LedgerRow::new(day, TURN20, sid, H, f("turn"), tc.get("平常比例（2012–2015）"), lr.get("turn")));
        if !p.get("turn5").is_null() && starts_verified(p.get("turn5_label")) && day >= TURN5_FROM {
            rows.push(LedgerRow::new(day, TURN5, sid, H5, f("turn5"), wc.get("平常比例（2012–2015）"), lr.get("turn5")));
        }
        if !p.get("turn30").is_null() && starts_verified(p.get("turn30_label")) && day >= TURN30_FROM {
            rows.push(LedgerRow::new(day, TURN30, sid, CURVE_DAYS, f("turn30"), base30, lr.get("turn30")));
        }
        let (up, raw, up30, raw30) =
            if by_ai { ("up_chart", "up_chart_raw", "up30_chart", "up30_chart_raw") } else { ("up", "up_raw", "up30", "up30_raw") };
        if !p.get(raw).is_null() {
            rows.push(LedgerRow::new(day, UP20, sid, H, f(up), ck.ud.get("平常上漲比例（2016–2020）"), lr.get("up")));
        }
        if !p.get(raw30).is_null() {
            rows.push(LedgerRow::new(day, UP30, sid, H30, f(up30), ck.ud30.get("平常上漲比例（2016–2020）"), lr.get("up30")));
        }
        for s in charts.get(sid).get("scenarios").arr() {
            let name = s.get("name").str().unwrap_or("");
            rows.push(LedgerRow::new(day, &kind_scen(name), sid, SCEN_H, s.get("p").f64().unwrap_or(f64::NAN), sb.get(name), s.get("live_raw")));
        }
    }
    rows
}

const SCHEMA: &str = "CREATE TABLE IF NOT EXISTS prediction_log (
    date     TEXT    NOT NULL,
    kind     TEXT    NOT NULL,
    id       TEXT    NOT NULL,
    horizon  INTEGER NOT NULL,
    p        REAL    NOT NULL,
    base     REAL,
    outcome  REAL,
    resolved TEXT,
    p_raw    REAL,
    PRIMARY KEY (date, kind, id)
) WITHOUT ROWID;";

pub fn record_rows(w: &Connection, rows: &[LedgerRow]) -> Result<usize> {
    w.execute_batch(SCHEMA)?;
    let has_raw: bool = w.prepare("PRAGMA table_info(prediction_log)")?.query_map([], |r| r.get::<_, String>(1))?.any(|c| c.is_ok_and(|c| c == "p_raw"));
    if !has_raw {
        w.execute("ALTER TABLE prediction_log ADD COLUMN p_raw REAL", [])?;
    }
    let tx = w.unchecked_transaction()?;
    {
        let mut st = tx.prepare("INSERT OR IGNORE INTO prediction_log (date, kind, id, horizon, p, base, p_raw) VALUES (?,?,?,?,?,?,?)")?;
        for r in rows {
            st.execute((&r.date, &r.kind, &r.id, r.horizon, r.p, r.base, r.p_raw))?;
        }
    }
    tx.commit()?;
    Ok(rows.len())
}

/// 到期後的答案 (date, kind, id, outcome, resolved)
pub type Resolved = (String, String, String, f64, String);

fn chart_kinds() -> Vec<String> {
    [TURN20, TURN5, TURN30, UP20, UP30, airank::UP20, airank::UP30].iter().map(|s| (*s).to_string()).chain(frames::SCEN.iter().map(|n| kind_scen(n))).collect()
}

/// chart_rows 記下的機會到期後對答案（各股票自己的交易日、還原收盤價；和各自檢驗的標籤相同）。
/// `w` 是 None 時只算不寫（比對用）
pub fn resolve_chart(conn: &Connection, w: Option<&Connection>) -> Result<Vec<Resolved>> {
    let out = answers(conn, false)?;
    if let Some(w) = w {
        let tx = w.unchecked_transaction()?;
        {
            let mut st = tx.prepare("UPDATE prediction_log SET outcome = ?, resolved = ? WHERE date = ? AND kind = ? AND id = ?")?;
            for (d, k, i, y, r) in &out {
                st.execute((y, r, d, k, i))?;
            }
        }
        tx.commit()?;
    }
    Ok(out)
}

/// 已經對過答案的列用現在的程式再算一次，和資料庫裡的答案比（換成 Rust 時檢查用）：(算了幾筆, 不一樣的列與資料庫的答案)
pub fn recheck_answers(conn: &Connection) -> Result<(usize, Vec<(Resolved, f64, String)>)> {
    let got = answers(conn, true)?;
    let mut st = conn.prepare("SELECT outcome, resolved FROM prediction_log WHERE date = ? AND kind = ? AND id = ?")?;
    let mut bad = Vec::new();
    for r in &got {
        let (y, at): (f64, String) = st.query_row((&r.0, &r.1, &r.2), |x| Ok((x.get(0)?, x.get(1)?)))?;
        if y != r.3 || at != r.4 {
            bad.push((r.clone(), y, at));
        }
    }
    Ok((got.len(), bad))
}

/// 到期的列的答案：`done` 是 false 時算還沒對答案的列，true 時算已經對過的列
fn answers(conn: &Connection, done: bool) -> Result<Vec<Resolved>> {
    let kinds = chart_kinds();
    let q = vec!["?"; kinds.len()].join(",");
    let cond = if done { "outcome IS NOT NULL" } else { "outcome IS NULL" };
    let mut st = conn.prepare(&format!("SELECT date, kind, id, horizon FROM prediction_log WHERE {cond} AND kind IN ({q})"))?;
    let mut by: BTreeMap<String, Vec<(String, String, i64)>> = BTreeMap::new();
    for row in st.query_map(rusqlite::params_from_iter(kinds.iter()), |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, i64>(3)?))
    })? {
        let (d, k, i, h) = row?;
        by.entry(i).or_default().push((d, k, h));
    }
    let mut out = Vec::new();
    for (sid, g) in by {
        let Some(b) = shape::stock_frame(conn, &sid, None)? else { continue };
        let c = &b.close;
        let ind = frames::indicators(c, &b.volume);
        let th = frames::thresholds(ind.col("sig"));
        let (state, _) = shape::track(c, &th);
        for (d, kind, h) in g {
            let day: NaiveDate = d.parse()?;
            let k = b.dates.partition_point(|x| *x <= day) as i64 - 1;
            let h = h as usize;
            if k < 0 || k as usize + h >= c.len() {
                continue;
            }
            let k = k as usize;
            let y = if kind == TURN20 || kind == TURN5 || kind == TURN30 {
                state[k + 1..k + 1 + h].iter().any(|s| *s != state[k])
            } else if [UP20, UP30, airank::UP20, airank::UP30].contains(&kind.as_str()) {
                c[k + h] > c[k]
            } else {
                let first = c[k + HALF] > c[k];
                let second = c[k + SCEN_H] > c[k + HALF];
                kind == kind_scen(frames::SCEN[(if first { 0 } else { 2 }) + (if second { 0 } else { 1 })])
            };
            out.push((d, kind, sid.clone(), if y { 1.0 } else { 0.0 }, b.dates[k + h].to_string()));
        }
    }
    Ok(out)
}

const LIGHT_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS light_log (
    date    TEXT    NOT NULL,
    id      TEXT    NOT NULL,
    light   TEXT    NOT NULL,
    state   INTEGER NOT NULL,
    holding TEXT,
    PRIMARY KEY (date, id)
) WITHOUT ROWID;";

/// 當天頁面上的燈號 (date, id, light, state)；同一天只留第一次
pub fn record_lights(w: &Connection, rows: &[(String, String, String, i64)]) -> Result<usize> {
    w.execute_batch(LIGHT_SCHEMA)?;
    let tx = w.unchecked_transaction()?;
    {
        let mut st = tx.prepare("INSERT OR IGNORE INTO light_log (date, id, light, state, holding) VALUES (?,?,?,?,NULL)")?;
        for r in rows {
            st.execute((&r.0, &r.1, &r.2, r.3))?;
        }
    }
    tx.commit()?;
    Ok(rows.len())
}

/// 當天頁面上的燈號，連持有一起記 (date, id, light, state, holding)；同一天只留第一次（大盤燈號用，ml/prediction_ledger.py 的 record_lights）
pub fn record_lights_holding(w: &Connection, rows: &[(String, String, String, i64, Option<String>)]) -> Result<usize> {
    w.execute_batch(LIGHT_SCHEMA)?;
    let tx = w.unchecked_transaction()?;
    {
        let mut st = tx.prepare("INSERT OR IGNORE INTO light_log (date, id, light, state, holding) VALUES (?,?,?,?,?)")?;
        for r in rows {
            st.execute((&r.0, &r.1, &r.2, r.3, &r.4))?;
        }
    }
    tx.commit()?;
    Ok(rows.len())
}

const CURVE_SCHEMA: &str = "CREATE TABLE IF NOT EXISTS turn_curve_log (
    date    TEXT    NOT NULL,
    id      TEXT    NOT NULL,
    curve   TEXT    NOT NULL,
    PRIMARY KEY (date, id)
) WITHOUT ROWID;";

/// 和 Python 的 json.dumps(list) 相同的文字（例如 [0.1234, 0.2]）
pub fn curve_text(v: &[f64]) -> String {
    format!("[{}]", v.iter().map(|x| py_float(*x)).collect::<Vec<_>>().join(", "))
}

/// 當天頁面上每檔「接下來 30 天每一天的機會」(date, id, curve)；同一天只留第一次
pub fn record_curves(w: &Connection, rows: &[(String, String, String)]) -> Result<usize> {
    w.execute_batch(CURVE_SCHEMA)?;
    let tx = w.unchecked_transaction()?;
    {
        let mut st = tx.prepare("INSERT OR IGNORE INTO turn_curve_log (date, id, curve) VALUES (?,?,?)")?;
        for r in rows {
            st.execute((&r.0, &r.1, &r.2))?;
        }
    }
    tx.commit()?;
    Ok(rows.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_text_matches_python_json_dumps() {
        // Python：json.dumps([0.1234, 0.2, 1.0, 0.0])
        assert_eq!(curve_text(&[0.1234, 0.2, 1.0, 0.0]), "[0.1234, 0.2, 1.0, 0.0]");
    }

    #[test]
    fn lights_with_holding_keep_the_first_row_of_the_day() {
        // ml/prediction_ledger.py 的 record_lights：(date, id, light, state, holding)，同一天只留第一次
        let w = Connection::open_in_memory().unwrap();
        let row = |light: &str, holding: &str| ("2026-12-18".to_string(), "TAIEX".to_string(), light.to_string(), -1, Some(holding.to_string()));
        record_lights_holding(&w, &[row("灰", "00632R")]).unwrap();
        record_lights_holding(&w, &[row("紅", "0050")]).unwrap();
        let got: (String, i64, Option<String>) =
            w.query_row("SELECT light, state, holding FROM light_log WHERE date = '2026-12-18' AND id = 'TAIEX'", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?))).unwrap();
        assert_eq!(got, ("灰".to_string(), -1, Some("00632R".to_string())));
    }

    /// 2026-12-22 的資料起，頁面上的機會照核心 AI 的排名：新的種類記頁面的數字，線圖比對的照舊記進原本的種類，兩種不混在一起
    #[test]
    fn ranked_chances_get_their_own_kinds_from_the_first_night() {
        use super::super::{json::jo, probs::Checks};
        let up_base = |v: f64| jo! {"平常上漲比例（2016–2020）" => v};
        let ck = Checks {
            turn: jo! {"stock" => jo! {"turn" => jo! {"平常比例（2012–2015）" => 0.3}}},
            ud: up_base(0.53),
            ud30: up_base(0.54),
            chart: jo! {},
            week: jo! {},
            turn30: jo! {},
            band: jo! {},
            dir_today: jo! {},
        };
        let item = |prob: J| Item { j: jo! {"stock_id" => "4979", "prob" => prob}, shape: None, own: Vec::new(), chart_close: None, chart_start: None };
        let ranked = item(jo! {
            "up" => 0.476, "up_base" => 0.525, "up30" => 0.467, "up30_base" => 0.53, "up_by" => airank::BY,
            "up_chart" => 0.59, "up_chart_raw" => 0.6, "up30_chart" => 0.552, "up30_chart_raw" => 0.56,
            "turn" => 0.328, "turn_shape" => 0.3, "turn_label" => "有歷史驗證"
        });
        let get = |rows: &[LedgerRow], kind: &str| rows.iter().find(|r| r.kind == kind).map(|r| (r.p, r.base, r.horizon));
        let rows = chart_rows("2026-12-22", &[ranked], &jo! {}, &ck);
        assert_eq!(get(&rows, airank::UP20), Some((0.476, Some(0.525), 20)));
        assert_eq!(get(&rows, airank::UP30), Some((0.467, Some(0.53), 30)));
        assert_eq!((get(&rows, UP20), get(&rows, UP30)), (Some((0.59, Some(0.53), 20)), Some((0.552, Some(0.54), 30))));
        assert_eq!(rows.len(), 5, "還有一個月內轉向的那一筆");
        assert!(chart_kinds().iter().any(|k| k == airank::UP20) && chart_kinds().iter().any(|k| k == airank::UP30), "到期要會對答案");
        // 四種走勢：比較圖校正之前的比例（p_raw）不是「照上線結果調整之前」，有調整過（live_raw）才記
        let chart = |live: J| jo! {"4979" => jo! {"scenarios" => J::Arr(vec![jo! {"name" => "一路漲", "p" => 0.3, "p_raw" => 0.2, "live_raw" => live}])}};
        let kept = |live: J| {
            let x = item(jo! {"up" => 0.5, "turn" => 0.3, "turn_shape" => 0.3, "turn_label" => "有歷史驗證"});
            chart_rows("2026-12-28", &[x], &chart(live), &ck).into_iter().find(|r| r.kind == kind_scen("一路漲")).map(|r| (r.p, r.p_raw))
        };
        assert_eq!((kept(J::Null), kept(J::Num(0.28))), (Some((0.3, None)), Some((0.3, Some(0.28)))));
        // 換燈號以前的日子重跑：只有線圖比對的
        let ranked = item(jo! {"up" => 0.476, "up30" => 0.467, "up_by" => airank::BY, "up_chart" => 0.59, "up_chart_raw" => 0.6, "up30_chart" => 0.552, "up30_chart_raw" => 0.56, "turn_shape" => 0.3});
        let rows = chart_rows("2026-12-21", &[ranked], &jo! {}, &ck);
        assert!(get(&rows, airank::UP20).is_none() && get(&rows, UP20).is_some_and(|r| r.0 == 0.59));
        // 排名沒有接上：頁面的數字就是線圖比對的
        let plain = item(jo! {"up" => 0.55, "up_raw" => 0.56, "up30" => 0.56, "up30_raw" => 0.57, "turn_shape" => 0.3});
        let rows = chart_rows("2026-12-22", &[plain], &jo! {}, &ck);
        assert!(get(&rows, airank::UP20).is_none() && get(&rows, UP20).is_some_and(|r| r.0 == 0.55));
    }

    #[test]
    fn ledger_writes_and_resolve_skips_unfinished_rows() {
        let w = Connection::open_in_memory().unwrap();
        let r = LedgerRow::new("2026-12-11", UP20, "2330", 20, 0.55, &J::Num(0.53), &J::Null);
        assert_eq!(record_rows(&w, &[r.clone(), r]).unwrap(), 2);
        let n: i64 = w.query_row("SELECT COUNT(*) FROM prediction_log", [], |x| x.get(0)).unwrap();
        assert_eq!(n, 1, "同一天同一種只留第一次");
        record_lights(&w, &[("2026-12-11".into(), "2330".into(), "灰".into(), 1)]).unwrap();
        record_curves(&w, &[("2026-12-11".into(), "2330".into(), curve_text(&[0.1, 0.2]))]).unwrap();
        let cv: String = w.query_row("SELECT curve FROM turn_curve_log", [], |x| x.get(0)).unwrap();
        assert_eq!(cv, "[0.1, 0.2]");
    }
}

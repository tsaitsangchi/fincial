//! 預測對帳（ml/prediction_ledger.py 的 record／resolve／summary）：記下操作建議頁的機率，到期後比對實際結果。

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use anyhow::Result;
use chrono::{Duration, NaiveDate};
use rusqlite::Connection;

use super::Ctx;
use crate::bigmove::Side;
use crate::stockturn::json::{J, jo};
use crate::stockturn::ledger::{LedgerRow, record_rows};
use crate::stockturn::pattern::Returns;
use crate::stockturn::pd::{np_mean, np_quantile};

/// 每天固定天數、由產生它的那一步自己對答案的機會：拐點燈號、線圖比對、5 日漲跌和大動、大盤 10／30 日內、核心 AI 的排名
pub(crate) const SELF_RESOLVED: [&str; 8] =
    ["確認轉向", "線圖比對", "5 日漲 ≥ 2%", "5 日跌 ≤ −2%", "5 日大動", "大盤 10 日內", "大盤 30 日內", "核心 AI 的排名"];

fn row(ds: &str, kind: String, id: &str, horizon: i64, p: f64, base: &J, p_raw: &J) -> LedgerRow {
    LedgerRow { date: ds.into(), kind, id: id.into(), horizon, p, base: base.f64(), p_raw: p_raw.f64() }
}

/// 當天方向機率（paper_trading.json 的 direction）要記的列（prediction_ledger.rows_for）
pub(crate) fn rows_for(d: &J) -> Vec<LedgerRow> {
    let mut rows = Vec::new();
    if !d.truthy() {
        return rows;
    }
    let ds = d.get("date").str().unwrap_or_default();
    let num = |v: &J| v.f64().unwrap_or(f64::NAN);
    for (h, m) in d.get("market").entries() {
        rows.push(row(ds, format!("大盤 {h} 日上漲"), "TAIEX", h.parse().unwrap_or(0), num(m.get("up")), m.get("base"), m.get("up_raw")));
    }
    let bu = d.get("big_up");
    if bu.truthy() {
        rows.push(row(ds, "大盤 10 日大漲 > 3%".into(), "TAIEX", 10, num(bu.get("p")), bu.get("base"), bu.get("p_raw")));
    }
    for (key, side) in [("big_up5", Side::Up), ("big_down", Side::Down)] {
        let b = d.get(key);
        if b.truthy() {
            rows.push(row(ds, side.kind().into(), "TAIEX", 10, num(b.get("p")), b.get("base"), b.get("p_raw")));
        }
    }
    let st = d.get("stocks");
    let h = st.get("horizon").f64().unwrap_or(0.0) as i64;
    let rel = if st.get("relative_name").str().unwrap_or("跑贏大盤").contains("加權指數") { "跑贏加權指數" } else { "跑贏大盤" };
    if h <= 0 {
        return rows;
    }
    let sid = |it: &J| it.get("stock_id").str().unwrap_or_default().to_string();
    let short_base = st.get("short_base").entries();
    for side in ["model_long", "model_short"] {
        let long = side == "model_long";
        for it in st.get(side).arr() {
            let p = num(it.get("p"));
            rows.push(row(ds, format!("個股{rel}（方向型名單）"), &sid(it), h, if long { p } else { 1.0 - p }, st.get("base_beat"), &J::Null));
            for (hh, base) in short_base {
                let v = it.get(&format!("p{hh}"));
                if !v.is_null() {
                    let b = if long { num(v) } else { 1.0 - num(v) };
                    rows.push(row(ds, format!("個股 {hh} 日跑贏加權指數（方向型名單）"), &sid(it), hh.parse().unwrap_or(0), b, base, &J::Null));
                }
            }
        }
    }
    for it in st.get("model_all").arr() {
        rows.push(row(ds, format!("個股{rel}（全部股票）"), &sid(it), h, num(it.get("p")), st.get("base_beat"), it.get("p_raw")));
        for (hh, base) in short_base {
            let v = it.get(&format!("p{hh}"));
            if !v.is_null() {
                let kind = format!("個股 {hh} 日跑贏加權指數（全部股票）");
                rows.push(row(ds, kind, &sid(it), hh.parse().unwrap_or(0), num(v), base, it.get(&format!("p{hh}_raw"))));
            }
        }
    }
    for side in ["long", "short"] {
        for it in st.get(side).arr() {
            let p = num(it.get("p"));
            rows.push(row(ds, format!("個股{rel}"), &sid(it), h, if side == "long" { p } else { 1.0 - p }, st.get("base_beat"), &J::Null));
            if !it.get("p_up").is_null() {
                rows.push(row(ds, "個股上漲".into(), &sid(it), h, num(it.get("p_up")), st.get("base_up"), &J::Null));
            }
        }
    }
    rows
}

/// 記下今天的機率（已經有的不覆蓋）
pub(crate) fn record(conn: &Connection, d: &J) -> Result<usize> {
    let rows = rows_for(d);
    if rows.is_empty() {
        return Ok(0);
    }
    record_rows(conn, &rows)
}

/// 建表、補 p_raw 欄（不寫任何一列）
fn ensure(conn: &Connection) -> Result<()> {
    record_rows(conn, &[])?;
    Ok(())
}

/// 對答案需要的最後一個交易日：大盤是 t+h 的收盤；個股是 t+1+h 的開盤
fn due_index(id: &str, i: usize, horizon: usize) -> usize {
    if id == "TAIEX" { i + horizon } else { i + 1 + horizon }
}

/// Python 的 min()／max()：從第一個開始，只有「比較成立」才換（NaN 的行為和 Python 一樣）
fn py_min(v: &[f64]) -> f64 {
    v.iter().skip(1).fold(v[0], |m, &x| if x < m { x } else { m })
}

fn py_max(v: &[f64]) -> f64 {
    v.iter().skip(1).fold(v[0], |m, &x| if x > m { x } else { m })
}

/// 到期的預測補上結果（定義見 ml/prediction_ledger.py 開頭）；交易日曆用加權指數的日 K。回傳補了幾筆
pub(crate) fn resolve(cx: &Ctx) -> Result<usize> {
    let conn = &cx.conn;
    ensure(conn)?;
    let mut st = conn.prepare("SELECT date, kind, id, horizon FROM prediction_log WHERE outcome IS NULL")?;
    let all: Vec<(String, String, String, i64)> =
        st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<rusqlite::Result<_>>()?;
    let open: Vec<(String, String, String, i64)> =
        all.into_iter().filter(|(_, kind, _, _)| !SELF_RESOLVED.iter().any(|s| kind.contains(s))).collect();
    if open.is_empty() {
        return Ok(0);
    }
    // 加權指數：日期、開盤、收盤（NULL 讀成 NaN，和 pandas 一樣）
    let mut st = conn.prepare("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")?;
    let tx: Vec<(String, f64, f64)> = st
        .query_map([], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?.unwrap_or(f64::NAN), r.get::<_, Option<f64>>(2)?.unwrap_or(f64::NAN)))
        })?
        .collect::<rusqlite::Result<_>>()?;
    let cal: Vec<&str> = tx.iter().map(|r| r.0.as_str()).collect();
    let pos: HashMap<&str, usize> = cal.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let last = cal.len().saturating_sub(1);
    let tclose: HashMap<&str, f64> = tx.iter().map(|r| (r.0.as_str(), r.2)).collect();
    let mut st = conn.prepare("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'")?;
    let tri: HashMap<String, f64> =
        st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))?.collect::<rusqlite::Result<_>>()?;
    // 含息報酬指數的開盤值（`if d in tri and o and c`：0 是假，NaN 是真）
    let tro: HashMap<&str, f64> = tx
        .iter()
        .filter_map(|(d, o, c)| tri.get(d).filter(|_| *o != 0.0 && *c != 0.0).map(|t| (d.as_str(), t * o / c)))
        .collect();
    let due: Vec<(&str, &str, &str, usize, usize)> = open
        .iter()
        .filter_map(|(d, kind, id, h)| {
            let i = *pos.get(d.as_str())?;
            let h = (*h).max(0) as usize;
            (due_index(id, i, h) <= last && !cal.is_empty()).then_some((d.as_str(), kind.as_str(), id.as_str(), i, h))
        })
        .collect();
    let stocks: Vec<&(&str, &str, &str, usize, usize)> = due.iter().filter(|r| r.2 != "TAIEX").collect();
    let rt = if stocks.is_empty() {
        None
    } else {
        let pool_days: BTreeSet<&str> = stocks.iter().filter(|r| r.1.contains("跑贏大盤")).map(|r| r.0).collect();
        let mut ids: BTreeSet<String> = stocks.iter().map(|r| r.2.to_string()).collect();
        for d in &pool_days {
            if let Ok(t) = d.parse::<NaiveDate>() {
                ids.extend(cx.panel.universe(t).iter().cloned());
            }
        }
        let first: NaiveDate = stocks.iter().map(|r| r.0).min().expect("有個股").parse()?;
        let start = (first - Duration::days(120)).to_string();
        let calendar: Vec<NaiveDate> = cal.iter().map(|d| d.parse()).collect::<Result<_, _>>()?;
        Some(Returns::new_from(conn, &ids.into_iter().collect::<Vec<_>>(), &calendar, &start)?)
    };
    let hold = |sid: &str, i: usize, h: usize| rt.as_ref().map_or(0.0, |rt| rt.hold0(sid, i, h));
    let mut pool_mean: HashMap<(&str, usize), f64> = HashMap::new();
    let mut done = 0;
    let txn = conn.unchecked_transaction()?;
    {
        let mut upd = txn.prepare("UPDATE prediction_log SET outcome = ?, resolved = ? WHERE date = ? AND kind = ? AND id = ?")?;
        for &(d, kind, id, i, h) in &due {
            let end = cal[due_index(id, i, h)];
            let y = if id == "TAIEX" && kind.contains("日內") {
                // 拐點燈號的預警：期間內任何一天的收盤（路徑）
                let path: Vec<f64> = (i + 1..=i + h).map(|k| tclose[cal[k]] / tclose[d] - 1.0).collect();
                if kind.contains('跌') { py_min(&path) <= -0.08 } else { py_max(&path) >= 0.08 }
            } else if id == "TAIEX" {
                let ret = tclose[end] / tclose[d] - 1.0;
                if let Some(side) = [Side::Up, Side::Down].into_iter().find(|s| s.kind() == kind) {
                    side.hit(ret)
                } else {
                    ret > (if kind.contains("大漲") { 0.03 } else { 0.0 })
                }
            } else {
                let ret = hold(id, i, h);
                if kind == "個股上漲" {
                    ret > 0.0
                } else if kind.contains("加權指數") {
                    let e0 = cal[i + 1];
                    let (Some(a), Some(b)) = (tro.get(e0), tro.get(end)) else { continue };
                    ret > b / a - 1.0
                } else {
                    // 跑贏大盤：選股範圍等權重平均
                    let m = *pool_mean.entry((d, h)).or_insert_with(|| {
                        let members = d.parse::<NaiveDate>().map(|t| cx.panel.universe(t)).unwrap_or(&[]);
                        if members.is_empty() { f64::NAN } else { np_mean(&members.iter().map(|s| hold(s, i, h)).collect::<Vec<_>>()) }
                    });
                    if m.is_nan() {
                        continue;
                    }
                    ret > m
                }
            };
            upd.execute((if y { 1.0 } else { 0.0 }, end, d, kind, id))?;
            done += 1;
        }
    }
    txn.commit()?;
    Ok(done)
}

/// pd.qcut(p, 5, labels=False, duplicates="drop") 的組別（0 起）
fn qcut5(p: &[f64]) -> Vec<usize> {
    let mut sorted = p.to_vec();
    let mut edges: Vec<f64> = Vec::new();
    for k in 0..=5 {
        // np.linspace(0, 1, 6)，pandas 再乘 100 交給 np.percentile（它除回 100）
        let q = if k == 5 { 1.0 } else { k as f64 * 0.2 };
        let q = q * 100.0 / 100.0;
        let e = np_quantile(&mut sorted, q);
        if !edges.contains(&e) {
            edges.push(e);
        }
    }
    p.iter()
        .map(|x| {
            if *x == edges[0] {
                return 0;
            }
            edges.partition_point(|e| e < x) - 1
        })
        .collect()
}

/// 每種預測：已對帳筆數、平均預測、實際比例、Brier（模型 vs 平常比例）、5 組校準（滿 50 筆），和自動校正的狀態
pub(crate) fn summary(conn: &Connection, dir: &Path) -> Result<J> {
    ensure(conn)?;
    let mut st = conn.prepare("SELECT date, kind, p, base, outcome FROM prediction_log ORDER BY date, kind, id")?;
    type Row = (String, String, f64, Option<f64>, Option<f64>);
    let t: Vec<Row> = st.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?.collect::<rusqlite::Result<_>>()?;
    if t.is_empty() {
        return Ok(J::obj());
    }
    let cal = J::read(&dir.join(crate::livecal::FILE)).unwrap_or_default();
    let ck = cal.get("kinds");
    let calibration = if cal.truthy() {
        let applied = cal.get("applied");
        jo! {
            "as_of" => cal.get("as_of"), "rule" => cal.get("rule"), "min_blocks" => cal.get("min_blocks"), "cap_points" => cal.get("cap_points"),
            "applied" => if applied.truthy() { applied.clone() } else { J::Arr(Vec::new()) },
        }
    } else {
        J::Null
    };
    let since = t.iter().map(|r| r.0.as_str()).min().expect("有資料");
    // groupby("kind", sort=False)：照第一次出現的順序
    let mut order: Vec<&str> = Vec::new();
    let mut groups: HashMap<&str, Vec<&Row>> = HashMap::new();
    for r in &t {
        let g = groups.entry(r.1.as_str()).or_default();
        if g.is_empty() {
            order.push(r.1.as_str());
        }
        g.push(r);
    }
    let keep = ["status", "text", "applied", "shift_points", "capped", "blocks", "need_blocks", "ready_by"];
    let mut kinds = Vec::new();
    for kind in order {
        let g = &groups[kind];
        let d: Vec<&&Row> = g.iter().filter(|r| r.4.is_some()).collect();
        let mut item = jo! {"kind" => kind, "pending" => g.len() - d.len(), "resolved" => d.len()};
        if ck.has(kind) {
            let c = ck.get(kind);
            item.set("calibration", J::Obj(keep.iter().filter(|k| c.has(k)).map(|k| (k.to_string(), c.get(k).clone())).collect()));
        }
        if !d.is_empty() {
            let p: Vec<f64> = d.iter().map(|r| r.2).collect();
            let y: Vec<f64> = d.iter().map(|r| r.4.expect("已對帳")).collect();
            item.set("mean_p", np_mean(&p));
            item.set("actual", np_mean(&y));
            item.set("brier", np_mean(&p.iter().zip(&y).map(|(a, b)| (a - b) * (a - b)).collect::<Vec<_>>()));
            if d.iter().all(|r| r.3.is_some()) {
                let sq: Vec<f64> = d.iter().zip(&y).map(|(r, b)| (r.3.expect("有平常比例") - b) * (r.3.expect("有平常比例") - b)).collect();
                item.set("brier_base", np_mean(&sq));
            }
            if d.len() >= 50 {
                let q = qcut5(&p);
                let labels: BTreeSet<usize> = q.iter().copied().collect();
                let bins: Vec<J> = labels
                    .into_iter()
                    .map(|k| {
                        let pk: Vec<f64> = (0..p.len()).filter(|&i| q[i] == k).map(|i| p[i]).collect();
                        let yk: Vec<f64> = (0..y.len()).filter(|&i| q[i] == k).map(|i| y[i]).collect();
                        J::Arr(vec![J::Num(np_mean(&pk)), J::Num(np_mean(&yk)), J::from(pk.len())])
                    })
                    .collect();
                item.set("bins", bins);
            }
        }
        kinds.push(item);
    }
    Ok(jo! {"since" => since, "kinds" => kinds, "calibration" => calibration})
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qcut_like_pandas() {
        // pd.qcut([0.1, 0.2, ..., 1.0], 5, labels=False) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
        let p: Vec<f64> = (1..=10).map(|k| k as f64 / 10.0).collect();
        assert_eq!(qcut5(&p), vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
        // 同值很多時合併重複的切點：pd.qcut([0, 0, 0, 0, 1], 5, labels=False, duplicates="drop") == [0, 0, 0, 0, 1]
        assert_eq!(qcut5(&[0.0, 0.0, 0.0, 0.0, 1.0]), vec![0, 0, 0, 0, 1]);
    }

    #[test]
    fn python_min_max_with_nan() {
        assert!(py_min(&[f64::NAN, -0.2, 0.1]).is_nan());
        assert_eq!(py_min(&[0.1, f64::NAN, -0.2]), -0.2);
        assert_eq!(py_max(&[0.1, f64::NAN, 0.3]), 0.3);
    }
}

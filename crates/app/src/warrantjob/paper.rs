//! 權證的紀錄（資料庫）：當天報價（warrant_quotes）、跨式／勒式和方向型名單的紙上交易（warrant_paper、warrant_dir_paper），
//! 以及紙上交易的結果摘要。ml/warrants.py 的 SCHEMA、add_columns、save_quotes、paper_update、dir_paper_update、
//! paper_summary、dir_paper_summary。紙上交易只新增（INSERT OR IGNORE）和照規則改狀態，不重寫。

use std::collections::{BTreeMap, BTreeSet, HashMap};

use anyhow::Result;
use rusqlite::{params, Connection, OptionalExtension};

use super::{Warrant, FEE, H, TAX};
use crate::stockrank::live::RULE;
use crate::stockturn::json::{jo, J};
use crate::stockturn::nprng::{boot_p, Pcg64};
use crate::stockturn::pd::np_sum;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS warrant_quotes (
    date     TEXT NOT NULL,   -- 報價日期（收盤）
    code     TEXT NOT NULL,
    stock_id TEXT NOT NULL,
    type     TEXT NOT NULL,   -- 認購 / 認售
    strike   REAL NOT NULL,
    ratio    REAL NOT NULL,   -- 每單位權證對應的股數
    last_day TEXT NOT NULL,   -- 最後交易日
    spot     REAL,
    bid      REAL,
    ask      REAL,
    last     REAL,
    iv_bid   REAL,
    iv_ask   REAL,
    volume   REAL,            -- 當天成交張數（估計的那一列沒有：隔天早上才公布，在 extra.db 的 snaps）
    bid_size REAL,            -- 最佳買價的委買張數（2026-12-28 起沒有）
    ask_size REAL,            -- 最佳賣價的委賣張數（2026-12-28 起沒有）
    est      INTEGER NOT NULL DEFAULT 0,  -- 1：買價、賣價是估的（上市權證，2026-12-28 起；estimate.rs）
    PRIMARY KEY (date, code)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS warrant_paper (
    signal_date   TEXT    NOT NULL,  -- 名單產生日（收盤後）
    rank          INTEGER NOT NULL,
    stock_id      TEXT    NOT NULL,
    call_code     TEXT    NOT NULL,
    put_code      TEXT    NOT NULL,
    call_lots     INTEGER NOT NULL,
    put_lots      INTEGER NOT NULL,
    pred_feasibility REAL,
    pred_mean     REAL,
    pred_p_win    REAL,
    status        TEXT    NOT NULL,  -- 待進場 / 持有中 / 已結算 / 無法進場
    entry_date    TEXT,              -- 下一個交易日收盤，以賣價買進
    call_entry    REAL,
    put_entry     REAL,
    exit_date     TEXT,              -- 持有 H 個交易日後收盤，以買價賣出
    call_exit     REAL,
    put_exit      REAL,
    net           REAL,              -- 扣交易稅（不計手續費）
    PRIMARY KEY (signal_date, rank)
) WITHOUT ROWID;
";

const DIR_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS warrant_dir_paper (
    signal_date TEXT    NOT NULL,
    rank        INTEGER NOT NULL,
    stock_id    TEXT    NOT NULL,
    code        TEXT    NOT NULL,
    side        TEXT    NOT NULL,   -- 看多（認購）／看空（認售）
    pred_feasibility REAL,
    pred_mean   REAL,
    pred_p_win  REAL,
    pred_p_dir  REAL,               -- 方向對的機率：2026-12-09 起是一個月後往這個方向的機會（之前是跑贏／跑輸大盤；照虛線挑的沒有）
    status      TEXT    NOT NULL,   -- 待進場 / 持有中 / 已結算 / 無法進場
    entry_date  TEXT,
    entry       REAL,               -- 權證賣價
    entry_spot  REAL,
    exit_date   TEXT,
    exit        REAL,               -- 權證買價
    exit_spot   REAL,
    net         REAL,               -- 扣交易稅（不計手續費）
    PRIMARY KEY (signal_date, rank)
) WITHOUT ROWID;
";

/// 到期時沒有買價：最多延後 5 個交易日，之後沒有買價的一邊以 0 計
pub const SETTLE_GRACE: i64 = 5;

/// 收盤時的買價、賣價。上櫃是真的，上市是估的（`est`）；兩個都沒有：知道沒有人掛價，或估不出來、已經下市
#[derive(Clone, Debug, Default)]
pub struct Quote {
    pub bid: Option<f64>,
    pub ask: Option<f64>,
    pub est: bool,
}

fn columns(db: &Connection, table: &str) -> Result<BTreeSet<String>> {
    let mut st = db.prepare(&format!("PRAGMA table_info({table})"))?;
    let cols = st.query_map([], |r| r.get::<_, String>(1))?.collect::<Result<_, _>>()?;
    Ok(cols)
}

/// 2026-12-04 起每筆紙上交易記下持有天數，方向型另外記挑法；之前的那些是 20 天、方向模型挑的。
/// 2026-12-28 起記下買或賣有沒有用到估計價（est）
fn add_columns(db: &Connection) -> Result<()> {
    const EST: (&str, &str) = ("est", "INTEGER NOT NULL DEFAULT 0");
    for (table, cols) in [
        ("warrant_paper", vec![("hold_days", "INTEGER NOT NULL DEFAULT 20"), EST]),
        ("warrant_dir_paper", vec![("hold_days", "INTEGER NOT NULL DEFAULT 20"), ("rule", "TEXT NOT NULL DEFAULT '方向模型'"), EST]),
        ("warrant_quotes", vec![("volume", "REAL"), ("bid_size", "REAL"), ("ask_size", "REAL"), EST]),
    ] {
        let have = columns(db, table)?;
        for (col, decl) in cols {
            if !have.is_empty() && !have.contains(col) {
                db.execute(&format!("ALTER TABLE {table} ADD COLUMN {col} {decl}"), [])?;
            }
        }
    }
    Ok(())
}

/// 建表、補欄位（每天的流程一開始做）
pub fn ensure_schema(db: &Connection) -> Result<()> {
    db.execute_batch(SCHEMA)?;
    add_columns(db)
}

/// 報價是不是估的那一欄；還沒有這一欄的資料庫（2026-12-28 以前）全部是真的
pub fn est_column(db: &Connection) -> Result<&'static str> {
    Ok(if columns(db, "warrant_quotes")?.contains("est") { "est" } else { "0" })
}

/// 紙上交易持有中、待進場的權證代號（即使不再符合篩選也要報價）
pub fn open_codes(db: &Connection) -> Result<BTreeSet<String>> {
    let mut out = BTreeSet::new();
    if table_exists(db, "warrant_paper")? {
        let mut st = db.prepare("SELECT call_code, put_code FROM warrant_paper WHERE status IN ('待進場', '持有中')")?;
        for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
            let (a, b) = r?;
            out.insert(a);
            out.insert(b);
        }
    }
    // 方向型紙上交易待進場、持有中的也要報價（2026-12-15 起；之前漏了：不再符合篩選的權證拿不到報價，
    // 待進場的會記成無法進場，持有中的到期後會以 0 結算）
    if table_exists(db, "warrant_dir_paper")? {
        let mut st = db.prepare("SELECT code FROM warrant_dir_paper WHERE status IN ('待進場', '持有中')")?;
        for r in st.query_map([], |r| r.get::<_, String>(0))? {
            out.insert(r?);
        }
    }
    Ok(out)
}

fn opt(x: f64) -> Option<f64> {
    if x.is_nan() { None } else { Some(x) }
}

/// 當天所有有報價的權證（含紙上交易持有中的）；要有標的、履約價、行使比例。
/// 估計的那一列不記張數和成交價（是前一天的），也不蓋掉真的報價
pub fn save_quotes(db: &Connection, qd: &str, rows: &[&Warrant]) -> Result<usize> {
    let tx = db.unchecked_transaction()?;
    let mut n = 0;
    {
        let mut st = tx.prepare(
            "INSERT INTO warrant_quotes (date, code, stock_id, type, strike, ratio, last_day, spot, bid, ask, last, iv_bid, iv_ask, volume, est) \
             VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15) ON CONFLICT (date, code) DO UPDATE SET \
             stock_id = excluded.stock_id, type = excluded.type, strike = excluded.strike, ratio = excluded.ratio, last_day = excluded.last_day, \
             spot = excluded.spot, bid = excluded.bid, ask = excluded.ask, last = excluded.last, iv_bid = excluded.iv_bid, iv_ask = excluded.iv_ask, \
             volume = excluded.volume, est = excluded.est WHERE excluded.est <= est",
        )?;
        for r in rows {
            let Some(sid) = &r.stock_id else { continue };
            if r.k.is_nan() || r.ratio.is_nan() {
                continue;
            }
            st.execute(params![
                qd,
                r.code,
                sid,
                r.kind,
                r.k,
                r.ratio,
                r.last_day.format("%Y-%m-%d").to_string(),
                opt(r.s),
                opt(r.bid),
                opt(r.ask),
                opt(r.last).filter(|_| !r.est),
                opt(r.iv_bid),
                opt(r.iv_ask),
                opt(r.volume).filter(|_| !r.est),
                r.est
            ])?;
            n += 1;
        }
    }
    tx.commit()?;
    Ok(n)
}

fn calendar(db: &Connection) -> Result<HashMap<String, i64>> {
    let mut st = db.prepare("SELECT DISTINCT date FROM warrant_quotes ORDER BY date")?;
    let days: Vec<String> = st.query_map([], |r| r.get(0))?.collect::<Result<_, _>>()?;
    Ok(days.into_iter().enumerate().map(|(i, d)| (d, i as i64)).collect())
}

fn truthy(x: Option<f64>) -> Option<f64> {
    x.filter(|v| *v != 0.0 && !v.is_nan())
}

/// 跨式／勒式的紙上交易：前一天的名單在今天收盤以賣價進場；持有滿天數後在收盤以買價賣出；再記下今天的前 10 名。
/// `q` 裡沒有的（那個市場的報價今天沒抓到）先不動，明天再看
pub fn paper_update(db: &Connection, qd: &str, q: &HashMap<String, Quote>, top: &[J]) -> Result<String> {
    let pos = calendar(db)?;
    let n = pos.len() as i64;
    let at = |d: &str| pos.get(d).copied().unwrap_or(n);
    let tx = db.unchecked_transaction()?;
    let waiting: Vec<(String, i64, String, String)> = tx
        .prepare("SELECT signal_date, rank, call_code, put_code FROM warrant_paper WHERE status = '待進場' AND signal_date < ?1")?
        .query_map([qd], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<Result<_, _>>()?;
    for (sd, rank, cc, pc) in waiting {
        let (Some(c), Some(p)) = (q.get(&cc), q.get(&pc)) else { continue };
        if let (Some(ca), Some(pa)) = (truthy(c.ask), truthy(p.ask)) {
            tx.execute(
                "UPDATE warrant_paper SET status = '持有中', entry_date = ?1, call_entry = ?2, put_entry = ?3, est = MAX(est, ?6) WHERE signal_date = ?4 AND rank = ?5",
                params![qd, ca, pa, sd, rank, c.est || p.est],
            )?;
        } else {
            tx.execute("UPDATE warrant_paper SET status = '無法進場' WHERE signal_date = ?1 AND rank = ?2", params![sd, rank])?;
        }
    }
    type Holding = (String, i64, String, String, i64, i64, String, f64, f64, i64);
    let holding: Vec<Holding> = tx
        .prepare(
            "SELECT signal_date, rank, call_code, put_code, call_lots, put_lots, entry_date, call_entry, put_entry, hold_days \
             FROM warrant_paper WHERE status = '持有中'",
        )?
        .query_map([], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?, r.get(8)?, r.get(9)?))
        })?
        .collect::<Result<_, _>>()?;
    let mut settled = 0;
    for (sd, rank, cc, pc, cl, pl, ed, ce, pe, hd) in holding {
        let held = at(qd) - at(&ed);
        if held < hd {
            continue;
        }
        let (Some(c), Some(p)) = (q.get(&cc), q.get(&pc)) else { continue };
        let (cb, pb) = (c.bid, p.bid);
        if (cb.is_none() || pb.is_none()) && held < hd + SETTLE_GRACE {
            continue;
        }
        let (cb, pb) = (truthy(cb).unwrap_or(0.0), truthy(pb).unwrap_or(0.0));
        let cost = (cl as f64 * ce + pl as f64 * pe) * 1000.0 * (1.0 + FEE);
        let value = (cl as f64 * cb + pl as f64 * pb) * 1000.0 * (1.0 - FEE - TAX);
        tx.execute(
            "UPDATE warrant_paper SET status = '已結算', exit_date = ?1, call_exit = ?2, put_exit = ?3, net = ?4, est = MAX(est, ?7) WHERE signal_date = ?5 AND rank = ?6",
            params![qd, cb, pb, value / cost - 1.0, sd, rank, c.est || p.est],
        )?;
        settled += 1;
    }
    {
        let mut st = tx.prepare(
            "INSERT OR IGNORE INTO warrant_paper (signal_date, rank, stock_id, call_code, put_code, call_lots, put_lots, \
             pred_feasibility, pred_mean, pred_p_win, hold_days, status) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11, '待進場')",
        )?;
        for (k, c) in top.iter().enumerate() {
            let legs = c.get("legs").arr();
            let lots = c.get("lots").arr();
            st.execute(params![
                qd,
                (k + 1) as i64,
                c.get("stock_id").str(),
                legs.first().and_then(|l| l.get("code").str()),
                legs.get(1).and_then(|l| l.get("code").str()),
                lots.first().and_then(J::f64).map(|v| v as i64),
                lots.get(1).and_then(J::f64).map(|v| v as i64),
                c.get("feasibility").f64(),
                c.get("mean").f64(),
                c.get("p_win").f64(),
                H as i64
            ])?;
        }
    }
    tx.commit()?;
    Ok(format!("紙上交易：今天結算 {settled} 筆，新增名單 {} 組（{qd} 收盤後）", top.len()))
}

/// 方向型名單的紙上交易：下一個交易日收盤以賣價進場，持有滿天數後收盤以買價賣出；同時記錄標的價格。`q` 裡沒有的先不動
pub fn dir_paper_update(db: &Connection, qd: &str, q: &HashMap<String, Quote>, spot: &BTreeMap<String, f64>, top: &[J], rule: &str) -> Result<String> {
    db.execute_batch(DIR_SCHEMA)?;
    add_columns(db)?;
    let pos = calendar(db)?;
    let n = pos.len() as i64;
    let at = |d: &str| pos.get(d).copied().unwrap_or(n);
    let tx = db.unchecked_transaction()?;
    let waiting: Vec<(String, i64, String, String)> = tx
        .prepare("SELECT signal_date, rank, code, stock_id FROM warrant_dir_paper WHERE status = '待進場' AND signal_date < ?1")?
        .query_map([qd], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<Result<_, _>>()?;
    for (sd, rank, code, sid) in waiting {
        let Some(x) = q.get(&code) else { continue };
        if let Some(a) = truthy(x.ask) {
            tx.execute(
                "UPDATE warrant_dir_paper SET status = '持有中', entry_date = ?1, entry = ?2, entry_spot = ?3, est = MAX(est, ?6) WHERE signal_date = ?4 AND rank = ?5",
                params![qd, a, spot.get(&sid), sd, rank, x.est],
            )?;
        } else {
            tx.execute("UPDATE warrant_dir_paper SET status = '無法進場' WHERE signal_date = ?1 AND rank = ?2", params![sd, rank])?;
        }
    }
    let holding: Vec<(String, i64, String, String, String, f64, i64)> = tx
        .prepare("SELECT signal_date, rank, code, stock_id, entry_date, entry, hold_days FROM warrant_dir_paper WHERE status = '持有中'")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?)))?
        .collect::<Result<_, _>>()?;
    let mut settled = 0;
    for (sd, rank, code, sid, ed, e, hd) in holding {
        let held = at(qd) - at(&ed);
        let Some(x) = q.get(&code) else { continue };
        let b = x.bid;
        if held < hd || (b.is_none() && held < hd + SETTLE_GRACE) {
            continue;
        }
        let b = truthy(b).unwrap_or(0.0);
        tx.execute(
            "UPDATE warrant_dir_paper SET status = '已結算', exit_date = ?1, exit = ?2, exit_spot = ?3, net = ?4, est = MAX(est, ?7) WHERE signal_date = ?5 AND rank = ?6",
            params![qd, b, spot.get(&sid), b * (1.0 - TAX) / e - 1.0, sd, rank, x.est],
        )?;
        settled += 1;
    }
    // 名單上沒有符合條件權證的股票沒有東西可以買，不記（名次照樣留著）
    let mut added = 0;
    {
        let mut st = tx.prepare(
            "INSERT OR IGNORE INTO warrant_dir_paper (signal_date, rank, stock_id, code, side, pred_feasibility, pred_mean, pred_p_win, \
             pred_p_dir, hold_days, rule, status) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11, '待進場')",
        )?;
        for (k, c) in top.iter().enumerate().filter(|(_, c)| c.at(&["leg", "code"]).str().is_some()) {
            added += 1;
            st.execute(params![
                qd,
                (k + 1) as i64,
                c.get("stock_id").str(),
                c.at(&["leg", "code"]).str(),
                c.get("side").str(),
                c.get("feasibility").f64(),
                c.get("mean").f64(),
                c.get("p_win").f64(),
                c.get("chance").f64(),
                H as i64,
                rule
            ])?;
        }
    }
    tx.commit()?;
    Ok(format!("方向型紙上交易：今天結算 {settled} 筆，新增名單 {added} 檔"))
}

/// pandas 的 Series.mean()：NaN 當 0 加（numpy 的兩兩加總），除以不是 NaN 的筆數
fn pd_mean(x: &[f64]) -> f64 {
    let n = x.iter().filter(|v| !v.is_nan()).count();
    if n == 0 {
        return f64::NAN;
    }
    let z: Vec<f64> = x.iter().map(|v| if v.is_nan() { 0.0 } else { *v }).collect();
    np_sum(&z) / n as f64
}

/// 布林值的平均（True 的比例；分母是全部筆數）
fn share(x: impl Iterator<Item = bool>) -> f64 {
    let (mut t, mut n) = (0usize, 0usize);
    for b in x {
        t += usize::from(b);
        n += 1;
    }
    t as f64 / n as f64
}

/// 每月的平均（pandas 的 groupby(月份).mean()，月份由小到大）
fn by_month(rows: &[(String, f64)]) -> Vec<f64> {
    let keys: Vec<&str> = rows.iter().map(|(d, _)| &d[..7.min(d.len())]).collect();
    let mut uniq: Vec<&str> = keys.clone();
    uniq.sort_unstable();
    uniq.dedup();
    let pos: std::collections::HashMap<&str, usize> = uniq.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let labels: Vec<usize> = keys.iter().map(|k| pos[k]).collect();
    let vals: Vec<f64> = rows.iter().map(|(_, v)| *v).collect();
    super::score::group_mean(&vals, &labels, uniq.len())
}

fn f(x: f64) -> J {
    if x.is_nan() { J::Null } else { J::Num(x) }
}

fn opt_f(r: &rusqlite::Row, i: usize) -> rusqlite::Result<f64> {
    Ok(r.get::<_, Option<f64>>(i)?.unwrap_or(f64::NAN))
}

fn table_exists(db: &Connection, t: &str) -> Result<bool> {
    Ok(db.query_row("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?1", [t], |_| Ok(())).optional()?.is_some())
}

fn settled_on_estimates(db: &Connection) -> Result<i64> {
    if !columns(db, "warrant_paper")?.contains("est") {
        return Ok(0);
    }
    Ok(db.query_row("SELECT COUNT(*) FROM warrant_paper WHERE status = '已結算' AND est = 1", [], |r| r.get(0))?)
}

/// 跨式／勒式紙上交易的結果：實際 vs 模型預估；可行機率以月份分組 bootstrap，滿 6 個月才算
pub fn paper_summary(db: &Connection, rng: &mut Pcg64) -> Result<J> {
    if !table_exists(db, "warrant_paper")? {
        return Ok(J::obj());
    }
    let has_hold = columns(db, "warrant_paper")?.contains("hold_days");
    let sql = format!(
        "SELECT signal_date, rank, stock_id, call_code, put_code, status, exit_date, net, pred_mean, pred_p_win, pred_feasibility, {} FROM warrant_paper",
        if has_hold { "hold_days" } else { "20" }
    );
    type Row = (String, i64, String, String, String, String, Option<String>, f64, f64, f64, f64, Option<i64>);
    let t: Vec<Row> = db
        .prepare(&sql)?
        .query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                opt_f(r, 7)?,
                opt_f(r, 8)?,
                opt_f(r, 9)?,
                opt_f(r, 10)?,
                r.get(11)?,
            ))
        })?
        .collect::<Result<_, _>>()?;
    if t.is_empty() {
        return Ok(J::obj());
    }
    let count = |s: &str| t.iter().filter(|r| r.5 == s).count();
    let done: Vec<&Row> = t.iter().filter(|r| r.5 == "已結算").collect();
    let hold: BTreeSet<i64> = t.iter().filter_map(|r| r.11).collect();
    let mut out = jo! {
        "first_signal" => t.iter().map(|r| r.0.clone()).min(),
        "pending" => count("待進場"),
        "holding" => count("持有中"),
        "failed" => count("無法進場"),
        "settled" => done.len(),
        // 已結算的裡面，買或賣用到估計價的
        "estimated" => settled_on_estimates(db)?,
        "signal_days" => done.iter().map(|r| r.0.as_str()).collect::<BTreeSet<_>>().len(),
        "hold_days" => J::Arr(hold.into_iter().map(J::Int).collect()),
    };
    if !done.is_empty() {
        let bm = by_month(&done.iter().map(|r| (r.0.clone(), r.7)).collect::<Vec<_>>());
        let mut recent: Vec<&&Row> = done.iter().collect();
        recent.sort_by(|a, b| a.6.cmp(&b.6).then(a.1.cmp(&b.1)));
        let recent: Vec<J> = recent[recent.len().saturating_sub(10)..]
            .iter()
            .map(|r| {
                jo! {
                    "signal_date" => &r.0, "rank" => r.1, "stock_id" => &r.2, "call_code" => &r.3, "put_code" => &r.4,
                    "net" => f(r.7), "pred_mean" => f(r.8),
                }
            })
            .collect();
        let feas = if bm.len() >= 6 { f(boot_p(&bm, rng)) } else { J::Null };
        for (k, v) in [
            ("mean", J::Num(pd_mean(&done.iter().map(|r| r.7).collect::<Vec<_>>()))),
            ("win", J::Num(share(done.iter().map(|r| r.7 > 0.0)))),
            ("pred_mean", J::Num(pd_mean(&done.iter().map(|r| r.8).collect::<Vec<_>>()))),
            ("pred_p_win", J::Num(pd_mean(&done.iter().map(|r| r.9).collect::<Vec<_>>()))),
            ("pred_feasibility", J::Num(pd_mean(&done.iter().map(|r| r.10).collect::<Vec<_>>()))),
            ("months", J::Int(bm.len() as i64)),
            ("feasibility", feas),
            ("recent", J::Arr(recent)),
        ] {
            out.set(k, v);
        }
    }
    Ok(out)
}

struct DirRow {
    signal_date: String,
    side: String,
    status: String,
    entry_spot: f64,
    exit_spot: f64,
    net: f64,
    pred_mean: f64,
    pred_p_win: f64,
    pred_p_dir: f64,
    hold_days: i64,
    rule: String,
    /// 買或賣用到估計價
    est: bool,
}

fn dir_stats(t: &[&DirRow], rng: &mut Pcg64) -> J {
    let count = |s: &str| t.iter().filter(|r| r.status == s).count();
    let done: Vec<&&DirRow> = t.iter().filter(|r| r.status == "已結算").collect();
    let mut out = jo! {
        "first_signal" => t.iter().map(|r| r.signal_date.clone()).min(),
        "last_signal" => t.iter().map(|r| r.signal_date.clone()).max(),
        "pending" => count("待進場"),
        "holding" => count("持有中"),
        "failed" => count("無法進場"),
        "settled" => done.len(),
        "estimated" => done.iter().filter(|r| r.est).count(),
        "hold_days" => t.iter().map(|r| r.hold_days).max().unwrap_or(0),
    };
    if !done.is_empty() {
        let ok = done.iter().map(|r| {
            let mv = r.exit_spot / r.entry_spot - 1.0;
            if r.side == "看多" { mv > 0.0 } else { mv < 0.0 }
        });
        let bm = by_month(&done.iter().map(|r| (r.signal_date.clone(), r.net)).collect::<Vec<_>>());
        let feas = if bm.len() >= 6 { f(boot_p(&bm, rng)) } else { J::Null };
        for (k, v) in [
            ("mean", f(pd_mean(&done.iter().map(|r| r.net).collect::<Vec<_>>()))),
            ("win", f(share(done.iter().map(|r| r.net > 0.0)))),
            ("dir_ok", f(share(ok))),
            ("pred_mean", f(pd_mean(&done.iter().map(|r| r.pred_mean).collect::<Vec<_>>()))),
            ("pred_p_win", f(pd_mean(&done.iter().map(|r| r.pred_p_win).collect::<Vec<_>>()))),
            ("pred_p_dir", f(pd_mean(&done.iter().map(|r| r.pred_p_dir).collect::<Vec<_>>()))),
            ("months", J::Int(bm.len() as i64)),
            ("feasibility", feas),
        ] {
            out.set(k, v);
        }
    }
    out
}

/// 方向型名單紙上交易的結果：只算現在的挑法（核心 AI，2026-12-22 起）；之前的挑法各自放在 olds（新的在前）
pub fn dir_paper_summary(db: &Connection, rng: &mut Pcg64) -> Result<J> {
    if !table_exists(db, "warrant_dir_paper")? {
        return Ok(J::obj());
    }
    let cols = columns(db, "warrant_dir_paper")?;
    let (rule, hold) = if cols.contains("rule") { ("rule", "hold_days") } else { ("'方向模型'", "20") };
    let est = if cols.contains("est") { "est" } else { "0" };
    let sql = format!(
        "SELECT signal_date, side, status, entry_spot, exit_spot, net, pred_mean, pred_p_win, pred_p_dir, {hold}, {rule}, {est} FROM warrant_dir_paper"
    );
    let t: Vec<DirRow> = db
        .prepare(&sql)?
        .query_map([], |r| {
            Ok(DirRow {
                signal_date: r.get(0)?,
                side: r.get(1)?,
                status: r.get(2)?,
                entry_spot: opt_f(r, 3)?,
                exit_spot: opt_f(r, 4)?,
                net: opt_f(r, 5)?,
                pred_mean: opt_f(r, 6)?,
                pred_p_win: opt_f(r, 7)?,
                pred_p_dir: opt_f(r, 8)?,
                hold_days: r.get(9)?,
                rule: r.get(10)?,
                est: r.get(11)?,
            })
        })?
        .collect::<Result<_, _>>()?;
    if t.is_empty() {
        return Ok(J::obj());
    }
    let cur: Vec<&DirRow> = t.iter().filter(|r| r.rule == RULE).collect();
    let mut out = if cur.is_empty() { J::obj() } else { dir_stats(&cur, rng) };
    if !cur.is_empty() {
        out.set("rule", RULE);
    }
    let mut rules: Vec<&str> = Vec::new();
    for r in &t {
        if r.rule != RULE && !rules.contains(&r.rule.as_str()) {
            rules.push(&r.rule);
        }
    }
    let mut olds: Vec<J> = rules
        .iter()
        .map(|rule| {
            let g: Vec<&DirRow> = t.iter().filter(|r| r.rule == *rule).collect();
            let name = match *rule {
                "方向機率" => "照方向機率挑",
                "虛線" => "照虛線挑",
                "方向模型" => "照方向模型挑",
                other => other,
            };
            let mut o = jo! { "rule" => name };
            if let J::Obj(m) = dir_stats(&g, rng) {
                for (k, v) in m {
                    o.set(&k, v);
                }
            }
            o
        })
        .collect();
    if !olds.is_empty() {
        olds.sort_by(|a, b| b.get("first_signal").str().cmp(&a.get("first_signal").str()));
        out.set("olds", J::Arr(olds));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 名單上沒有權證的股票不記，其他的照名單的位置記，挑法記的是當天用的那一種
    #[test]
    fn stocks_without_a_warrant_are_not_bought() {
        let db = Connection::open_in_memory().unwrap();
        db.execute_batch("CREATE TABLE warrant_quotes (date TEXT, code TEXT); INSERT INTO warrant_quotes VALUES ('2026-12-18', '070002'), ('2026-12-22', '070001');").unwrap();
        let item = |id: &str, side: &str, leg: J| jo! { "stock_id" => id, "side" => side, "feasibility" => 0.3, "mean" => 0.0, "p_win" => 0.4, "chance" => 0.55, "leg" => leg };
        let top = [
            item("2603", "看多", jo! { "code" => "070001" }),
            item("2337", "看多", J::Null),
            item("3533", "看空", jo! { "code" => "07001P" }),
        ];
        let line = dir_paper_update(&db, "2026-12-22", &HashMap::new(), &BTreeMap::new(), &top, RULE).unwrap();
        assert!(line.ends_with("新增名單 2 檔"), "{line}");
        let rows: Vec<(i64, String, String)> = db
            .prepare("SELECT rank, code, rule FROM warrant_dir_paper ORDER BY rank")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))
            .unwrap()
            .collect::<Result<_, _>>()
            .unwrap();
        assert_eq!(rows, [(1, "070001".into(), RULE.into()), (3, "07001P".into(), RULE.into())]);
        // 現在的挑法自己算，以前的挑法放在 olds
        db.execute("INSERT INTO warrant_dir_paper (signal_date, rank, stock_id, code, side, hold_days, rule, status) VALUES ('2026-12-18', 1, '2376', '070002', '看多', 15, '方向機率', '持有中')", []).unwrap();
        let s = dir_paper_summary(&db, &mut Pcg64::new(0)).unwrap();
        assert_eq!((s.get("rule").str(), s.get("pending").f64(), s.get("first_signal").str()), (Some(RULE), Some(2.0), Some("2026-12-22")));
        let olds = s.get("olds").arr();
        assert_eq!((olds.len(), olds[0].get("rule").str(), olds[0].get("holding").f64()), (1, Some("照方向機率挑"), Some(1.0)));
    }

    #[test]
    fn open_codes_include_directional_holdings() {
        let db = Connection::open_in_memory().unwrap();
        assert!(open_codes(&db).unwrap().is_empty());
        db.execute_batch(
            "CREATE TABLE warrant_paper (call_code TEXT, put_code TEXT, status TEXT);
             INSERT INTO warrant_paper VALUES ('C1', 'P1', '持有中'), ('C2', 'P2', '已結算');
             CREATE TABLE warrant_dir_paper (code TEXT, status TEXT);
             INSERT INTO warrant_dir_paper VALUES ('D1', '待進場'), ('D2', '持有中'), ('D3', '無法進場'), ('C1', '持有中');",
        )
        .unwrap();
        let got: Vec<String> = open_codes(&db).unwrap().into_iter().collect();
        assert_eq!(got, ["C1", "D1", "D2", "P1"]);
    }
}

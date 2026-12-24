//! 評估已完成的部位、自動汰換、各策略最新名單與至今損益、週報（paper_trade.evaluate 之後的部分）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;

use anyhow::Result;
use chrono::{Datelike, Duration, NaiveDate};
use rusqlite::Connection;

use super::rules::{hedge_ratio, lot_capital, roll_cost, trade_cost};
use super::{Ctx, HEDGE, N_SIDE, SHARES, py_sum, write_text};
use crate::stockturn::json::{J, jo, py_pct, py_text};
use crate::stockturn::nprng::{Pcg64, boot_p};
use crate::stockturn::pattern::{Returns, nanmean};
use crate::stockturn::pd::np_mean;

const NO_ROLL: [&str; 7] = ["A2", "C1", "C2", "C4", "C6", "C7", "C8"];
const RETIRE_MIN_PERIODS: usize = 12;
const RETIRE_BELOW: f64 = 0.30;
const RESTORE_AT: f64 = 0.50;
const LOW_FEASIBILITY: f64 = 0.6;

/// 一個策略的紙上交易結果
pub(crate) struct Ev {
    pub done: usize,
    pub holding: usize,
    pub cum: f64,
    pub mean: Option<f64>,
    pub feas: Option<f64>,
    periods: Vec<J>,
}

impl Ev {
    pub fn to_j(&self) -> J {
        let tail = &self.periods[self.periods.len().saturating_sub(24)..];
        jo! {
            "已完成期數" => self.done, "持有中" => self.holding, "累計淨報酬" => self.cum,
            "每期平均" => self.mean.map_or(J::Null, J::from), "可行機率" => self.feas.map_or(J::Null, J::from), "各期" => tail.to_vec(),
        }
    }
}

struct Sig {
    strategy: String,
    date: String,
    stock: String,
    side: String,
    rank: i64,
    ref_price: Option<f64>,
    hold: i64,
}

/// 這一期每檔的口數：(股票, 方向) → 口數
fn lots_of(conn: &Connection, strategy: &str, d: &str) -> Result<HashMap<(String, String), i64>> {
    let mut st = conn.prepare("SELECT stock_id, side, lots FROM paper_lots WHERE strategy = ? AND signal_date = ?")?;
    let rows = st.query_map((strategy, d), |r| Ok(((r.get::<_, String>(0)?, r.get::<_, String>(1)?), r.get::<_, i64>(2)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// futures_strategies.side（資金不限、價差 1 跳動、轉倉用價差單）：(股價報酬加權和, 成本, 實際投入比例, 持有的股票)
fn fut_side(cx: &Ctx, rt: &Returns, picks: &[String], i: usize, length: usize, prev: &HashSet<String>, rolls: usize) -> (f64, f64, f64, HashSet<String>) {
    let d = cx.panel.dates[i];
    let mut rows = Vec::new();
    for s in picks {
        let p = cx.prices.get(d, s);
        let r = rt.hold0(s, i, length);
        if let Some(p) = p
            && p > 0.0
            && !r.is_nan()
        {
            rows.push((s, p, r));
        }
    }
    if rows.is_empty() {
        return (f64::NAN, f64::NAN, 0.0, HashSet::new());
    }
    let w = 1.0 / N_SIDE as f64;
    let gross = py_sum(rows.iter().map(|(_, _, r)| w * r));
    let cost = py_sum(rows.iter().map(|(s, p, _)| w * ((if prev.contains(*s) { 0.0 } else { trade_cost(*p) }) + rolls as f64 * roll_cost(*p))));
    let invested = py_sum(rows.iter().map(|_| w));
    (gross, cost, invested, rows.iter().map(|(s, _, _)| (*s).clone()).collect())
}

/// 每個策略：已完成的各期淨報酬、持有中期數、累計、平均、可行機率（拔靴；滿 10 期才算）
pub(crate) fn evaluate(cx: &Ctx, rng: &mut Pcg64) -> Result<BTreeMap<String, Ev>> {
    let conn = &cx.conn;
    let mut st = conn.prepare("SELECT strategy, signal_date, stock_id, side, rank, ref_price, hold_days FROM paper_signals ORDER BY rowid")?;
    let sigs: Vec<Sig> = st
        .query_map([], |r| {
            Ok(Sig {
                strategy: r.get(0)?,
                date: r.get(1)?,
                stock: r.get(2)?,
                side: r.get(3)?,
                rank: r.get(4)?,
                ref_price: r.get(5)?,
                hold: r.get(6)?,
            })
        })?
        .collect::<rusqlite::Result<_>>()?;
    if sigs.is_empty() {
        return Ok(BTreeMap::new());
    }
    let dates = &cx.panel.dates;
    let rt = Returns::new(conn, &cx.panel.ids, dates)?;
    let idx: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let mut bench_cache: HashMap<usize, f64> = HashMap::new();
    let mut bench = |i: usize, t: NaiveDate, hold: usize| -> f64 {
        *bench_cache.entry(i).or_insert_with(|| {
            let b: Vec<f64> = cx.panel.universe(t).iter().map(|s| rt.hold0(s, i, hold)).collect();
            if b.is_empty() { 0.0 } else { nanmean(&b) }
        })
    };
    let mut groups: BTreeMap<&str, BTreeMap<&str, Vec<&Sig>>> = BTreeMap::new();
    for s in &sigs {
        groups.entry(&s.strategy).or_default().entry(&s.date).or_default().push(s);
    }
    let mut out = BTreeMap::new();
    for (strategy, by_date) in groups {
        let mut periods: Vec<J> = Vec::new();
        let mut done: Vec<f64> = Vec::new();
        let mut holding = 0;
        let mut prev: HashMap<&str, HashSet<String>> = [("long", HashSet::new()), ("short", HashSet::new())].into();
        for (d, batch) in by_date {
            let Some(&i) = d.parse::<NaiveDate>().ok().and_then(|t| idx.get(&t)) else { continue };
            let t = dates[i];
            let hold = batch[0].hold.max(0) as usize;
            if i + hold >= dates.len() {
                periods.push(jo! {"date" => d, "status" => "持有中"});
                holding += 1;
                continue;
            }
            let mut net = 0.0f64;
            if let Some(cap) = lot_capital(strategy) {
                let lots = lots_of(conn, strategy, d)?;
                for (side, sign) in [("long", 1.0), ("short", -1.0)] {
                    let mut held = HashSet::new();
                    for row in batch.iter().filter(|r| r.side == side) {
                        let n = lots.get(&(row.stock.clone(), side.to_string())).copied().unwrap_or(0);
                        // Python：`if not n or not p`（NULL 讀成 NaN，NaN 不會被跳過）
                        let p = row.ref_price.unwrap_or(f64::NAN);
                        if n == 0 || p == 0.0 {
                            continue;
                        }
                        let w = n as f64 * p * SHARES / cap;
                        let cost = if prev[side].contains(&row.stock) { 0.0 } else { trade_cost(p) };
                        net += w * (sign * rt.hold0(&row.stock, i, hold) - cost);
                        held.insert(row.stock.clone());
                    }
                    prev.insert(side, held);
                }
            } else {
                let rolls = if NO_ROLL.contains(&strategy) { 0 } else { cx.cal.rolls(dates, i, hold) };
                for (side, sign) in [("long", 1.0), ("short", -1.0)] {
                    let mut rows: Vec<&&Sig> = batch.iter().filter(|r| r.side == side).collect();
                    if rows.is_empty() {
                        continue;
                    }
                    rows.sort_by_key(|r| r.rank);
                    let ids: Vec<String> = rows.iter().map(|r| r.stock.clone()).collect();
                    let empty = HashSet::new();
                    let p = if strategy == "B" { &empty } else { &prev[side] };
                    let (gr, c, inv, held) = fut_side(cx, &rt, &ids, i, hold, p, rolls);
                    prev.insert(side, held);
                    if gr.is_nan() {
                        continue;
                    }
                    net += sign * gr - c;
                    if strategy == "B" {
                        net -= inv * (bench(i, t, hold) + HEDGE);
                    }
                }
                if strategy == "C2" {
                    let l: Vec<String> = batch.iter().filter(|r| r.side == "long").map(|r| r.stock.clone()).collect();
                    let s: Vec<String> = batch.iter().filter(|r| r.side == "short").map(|r| r.stock.clone()).collect();
                    let h = hedge_ratio(cx, cx.panel.universe(t), t, &l, &s);
                    net -= h * bench(i, t, hold) + h.abs() * HEDGE;
                }
            }
            periods.push(jo! {"date" => d, "status" => "已完成", "net" => net});
            done.push(net);
        }
        let n = done.len();
        let cum = if n > 0 { done.iter().map(|x| 1.0 + x).reduce(|a, b| a * b).expect("有值") - 1.0 } else { 0.0 };
        let feas = if n >= 10 { Some(boot_p(&done, rng)) } else { None };
        out.insert(strategy.to_string(), Ev { done: n, holding, cum, mean: (n > 0).then(|| np_mean(&done)), feas, periods });
    }
    Ok(out)
}

/// 自動汰換：紙上交易滿 12 期且可行機率 < 30% → 已淘汰；之後 ≥ 50% 才恢復。回傳 策略 → (已淘汰, 說明)
pub(crate) fn retirement(conn: &Connection, ev: &BTreeMap<String, Ev>, strat: &J) -> Result<HashMap<String, (bool, Option<String>)>> {
    conn.execute("CREATE TABLE IF NOT EXISTS paper_status (strategy TEXT PRIMARY KEY, retired INTEGER NOT NULL, since TEXT NOT NULL)", [])?;
    let mut st = conn.prepare("SELECT strategy, retired, since FROM paper_status")?;
    let prev: HashMap<String, (bool, String)> = st
        .query_map([], |r| Ok((r.get::<_, String>(0)?, (r.get::<_, i64>(1)? != 0, r.get::<_, String>(2)?))))?
        .collect::<rusqlite::Result<_>>()?;
    let today = chrono::Local::now().date_naive().to_string();
    let mut out = HashMap::new();
    let tx = conn.unchecked_transaction()?;
    for (k, _) in strat.entries() {
        let (n, f) = ev.get(k).map_or((0, None), |r| (r.done, r.feas));
        let (mut retired, mut since) = prev.get(k).cloned().unwrap_or((false, today.clone()));
        if n >= RETIRE_MIN_PERIODS
            && let Some(f) = f
        {
            if f < RETIRE_BELOW && !retired {
                (retired, since) = (true, today.clone());
            } else if f >= RESTORE_AT && retired {
                (retired, since) = (false, today.clone());
            }
        }
        tx.execute("INSERT OR REPLACE INTO paper_status VALUES (?, ?, ?)", (k, i64::from(retired), &since))?;
        let reason = match f {
            Some(f) if retired => Some(format!("紙上交易 {n} 次、可行機率 {}（低於 30% 淘汰，回到 50% 以上才恢復）", py_pct(f, 0, false))),
            _ => None,
        };
        out.insert(k.clone(), (retired, reason));
    }
    tx.commit()?;
    Ok(out)
}

/// 各策略最新一次名單（依名次）、預計出場日與台指期部位（名目金額倍數，正 = 做多）
pub(crate) fn latest_positions(cx: &Ctx, strat: &J) -> Result<J> {
    let conn = &cx.conn;
    let mut out = J::obj();
    for (strategy, _) in strat.entries() {
        let d: Option<String> = conn.query_row("SELECT MAX(signal_date) FROM paper_signals WHERE strategy = ?", [strategy], |r| r.get(0))?;
        let Some(d) = d else { continue };
        let mut st = conn.prepare("SELECT stock_id, side, hold_days FROM paper_signals WHERE strategy = ? AND signal_date = ? ORDER BY side, rank")?;
        let rows: Vec<(String, String, i64)> =
            st.query_map((strategy, &d), |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?;
        let l: Vec<String> = rows.iter().filter(|r| r.1 == "long").map(|r| r.0.clone()).collect();
        let s: Vec<String> = rows.iter().filter(|r| r.1 == "short").map(|r| r.0.clone()).collect();
        let hold = rows[0].2;
        // t 日收盤後產生 → t+1 開盤進場 → 持有 hold 個交易日後的開盤出場
        let t: NaiveDate = d.parse()?;
        let exit = cx.cal.offset(t, hold + 1);
        let taifex = match strategy.as_str() {
            "B" => J::Num(-1.0),
            "C2" => J::Num(-hedge_ratio(cx, cx.panel.universe(t), t, &l, &s)),
            _ => J::Null,
        };
        let mut x = jo! {"signal_date" => d.as_str(), "hold_days" => hold, "exit_date" => exit.to_string(), "long" => l, "short" => s, "taifex" => taifex};
        if let Some(cap) = lot_capital(strategy) {
            x.set("capital", cap);
            let mut lots = J::obj();
            // 和 Python 同一句 SQL（不排序：SQLite 照主鍵索引的順序），dict 的順序才會一樣
            let mut st = conn.prepare("SELECT stock_id, lots FROM paper_lots WHERE strategy = ? AND signal_date = ?")?;
            for row in st.query_map((strategy, &d), |r| Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?)))? {
                let (sid, n) = row?;
                lots.set(&sid, n);
            }
            x.set("lots", lots);
        }
        out.set(strategy, x);
    }
    Ok(out)
}

fn bars_on(conn: &Connection, col: &str, d: NaiveDate, ids: &[String]) -> Result<HashMap<String, Option<f64>>> {
    let q = vec!["?"; ids.len()].join(",");
    let sql = format!("SELECT stock_id, {col} FROM daily_bars WHERE date = ? AND stock_id IN ({q})");
    let mut st = conn.prepare(&sql)?;
    let mut args: Vec<&dyn rusqlite::ToSql> = Vec::with_capacity(ids.len() + 1);
    let ds = d.to_string();
    args.push(&ds);
    for s in ids {
        args.push(s);
    }
    let rows = st.query_map(args.as_slice(), |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// 各策略目前這一期的至今損益（進場日開盤 → 最新收盤；價格報酬，不含股利與交易成本；B、C2 含台指期對沖）
pub(crate) fn open_pnl(cx: &Ctx, latest: &mut J) -> Result<()> {
    let dates = &cx.panel.dates;
    let last = cx.panel.today();
    let J::Obj(items) = latest else { return Ok(()) };
    for (_, x) in items.iter_mut() {
        let t: NaiveDate = x.get("signal_date").str().unwrap_or_default().parse()?;
        let Some(&entry) = dates.iter().find(|d| **d > t) else { continue };
        let uni = cx.panel.universe(t);
        let taifex = x.get("taifex").f64().filter(|v| *v != 0.0);
        let strs = |k: &str| -> Vec<String> { x.get(k).arr().iter().filter_map(|v| v.str().map(str::to_string)).collect() };
        let (longs, shorts) = (strs("long"), strs("short"));
        let mut ids: std::collections::BTreeSet<String> = longs.iter().chain(&shorts).cloned().collect();
        if taifex.is_some() {
            ids.extend(uni.iter().cloned());
        }
        let ids: Vec<String> = ids.into_iter().collect();
        let o = bars_on(&cx.conn, "open", entry, &ids)?;
        let c = bars_on(&cx.conn, "close", last, &ids)?;
        let mut ret: HashMap<&str, f64> = HashMap::new();
        for s in &ids {
            if let (Some(Some(op)), Some(Some(cl))) = (o.get(s), c.get(s))
                && *op != 0.0
                && *cl != 0.0
                && *op > 0.0
            {
                ret.insert(s.as_str(), cl / op - 1.0);
            }
        }
        let lots = x.get("lots").clone();
        let cap = x.get("capital").f64().filter(|v| *v != 0.0);
        let leg = |names: &[String]| -> Option<f64> {
            let names: Vec<&String> = names.iter().filter(|s| ret.contains_key(s.as_str())).collect();
            if names.is_empty() {
                return None;
            }
            match cap {
                Some(cap) if lots.truthy() => Some(py_sum(names.iter().map(|s| {
                    let n = lots.get(s).f64().unwrap_or(0.0);
                    n * o[*s].expect("有開盤價") * SHARES / cap * ret[s.as_str()]
                }))),
                _ => Some(np_mean(&names.iter().map(|s| ret[s.as_str()]).collect::<Vec<_>>())),
            }
        };
        let (l, s) = (leg(&longs), leg(&shorts));
        // `(L or 0.0) - (S or 0.0)`：0.0 和 −0.0 都當成沒有
        let mut net = l.filter(|v| *v != 0.0).unwrap_or(0.0) - s.filter(|v| *v != 0.0).unwrap_or(0.0);
        if let Some(tf) = taifex {
            let u: Vec<f64> = uni.iter().filter_map(|s| ret.get(s.as_str()).copied()).collect();
            net += tf * if u.is_empty() { f64::NAN } else { np_mean(&u) };
        }
        let days = dates.iter().filter(|d| **d > t).count();
        x.set(
            "open_pnl",
            jo! {
                "entry_date" => entry.to_string(), "as_of" => last.to_string(), "days" => days,
                "long" => l.map_or(J::Null, J::from), "short" => s.map_or(J::Null, J::from), "net" => net,
            },
        );
    }
    Ok(())
}

/// 每週報告（Markdown）：每次執行都覆寫當週的檔案，所以每週最後一個交易日的版本就是該週的完整報告
pub(crate) fn weekly_report(cx: &Ctx, as_of: &str, meta: &J, latest: &J, ev: &BTreeMap<String, Ev>, direction: &J) -> Result<PathBuf> {
    let d: NaiveDate = as_of.parse()?;
    let (year, week) = (d.iso_week().year(), d.iso_week().week());
    let monday = d - Duration::days(i64::from(d.weekday().num_days_from_monday()));
    let pct = |v: Option<f64>| v.map_or("—".to_string(), |v| py_pct(v, 2, true));
    let p0 = |v: &J| py_pct(v.f64().unwrap_or(f64::NAN), 0, false);
    let mut lines = vec![
        format!("# 週報 {year} 年第 {week} 週（資料到 {as_of}）"),
        String::new(),
        "模型算出的機率與紙上交易結果，不是投資建議。至今損益為價格報酬，不含股利與交易成本。".into(),
        String::new(),
    ];
    let mk = direction.get("market");
    if mk.truthy() || direction.get("big_up").truthy() {
        lines.extend(["## 大盤".to_string(), String::new()]);
        let mut items: Vec<&(String, J)> = mk.entries().iter().collect();
        items.sort_by_key(|(h, _)| h.parse::<i64>().unwrap_or(0));
        for (h, v) in items {
            let f = v.get("feasibility").arr();
            let down = J::from(1.0 - v.get("up").f64().unwrap_or(f64::NAN));
            lines.push(format!("- 未來 {h} 日上漲機率 {}、下跌機率 {}（可行機率 {}–{}）", p0(v.get("up")), p0(&down), p0(&f[0]), p0(&f[1])));
        }
        for (key, what) in [("big_up", "漲超過 3%"), ("big_up5", "大漲（漲超過 5%）"), ("big_down", "大跌（跌超過 5%）")] {
            let b = direction.get(key);
            if b.truthy() {
                lines.push(format!("- 未來 10 日{what}機率 {}（平常 {}；可行機率 {}）", p0(b.get("p")), p0(b.get("base")), p0(b.get("feasibility"))));
            }
        }
        lines.push(String::new());
    }
    let feas = |k: &str| -> Option<f64> {
        let m = meta.get(k);
        if m.has("same_basis_feasibility") { m.get("same_basis_feasibility").f64() } else { m.get("history_feasibility").f64() }
    };
    let mut keys: Vec<&String> = latest.entries().iter().map(|(k, _)| k).collect();
    // sorted(latest, key=lambda k: -(feas(k) or 0))：穩定排序，同分照原本順序
    keys.sort_by(|a, b| (-feas(a).unwrap_or(0.0)).partial_cmp(&-feas(b).unwrap_or(0.0)).expect("數字"));
    let main: Vec<&String> =
        keys.iter().copied().filter(|k| feas(k).unwrap_or(0.0) >= LOW_FEASIBILITY && !meta.get(k).get("retired").truthy()).collect();
    lines.extend([
        "## 策略（可行機率 ≥ 60%）".to_string(),
        String::new(),
        "| 策略 | 同條件可行機率 | 本期至今（多／空／淨） | 進場日 | 預計換股 | 紙上交易 |".into(),
        "|---|---|---|---|---|---|".into(),
    ]);
    for k in &main {
        let x = latest.get(k);
        let op = x.get("open_pnl");
        let now = if op.truthy() {
            format!(
                "{}／{}／**{}**（{} 日）",
                pct(op.get("long").f64()),
                pct(op.get("short").f64()),
                pct(op.get("net").f64()),
                py_text(op.get("days"))
            )
        } else {
            "尚未進場".into()
        };
        let r = ev.get(k.as_str());
        let mut paper = format!("{} 期完成，累計 {}", r.map_or(0, |r| r.done), pct(r.map(|r| r.cum)));
        if let Some(f) = r.and_then(|r| r.feas) {
            paper.push_str(&format!("，可行 {}", py_pct(f, 0, false)));
        }
        let entry = if op.truthy() { op.get("entry_date").str().unwrap_or("").to_string() } else { "—".into() };
        lines.push(format!(
            "| {k} | {} | {now} | {entry} | {} | {paper} |",
            py_pct(feas(k).unwrap_or(f64::NAN), 0, false),
            x.get("exit_date").str().unwrap_or("")
        ));
    }
    let low: Vec<&String> = keys.iter().copied().filter(|k| !main.contains(k)).collect();
    if !low.is_empty() {
        let text: Vec<String> = low.iter().map(|k| format!("{k} {}", py_pct(feas(k).unwrap_or(f64::NAN), 0, false))).collect();
        lines.extend([String::new(), format!("收起的策略（同條件可行機率 < 60% 或紙上交易已淘汰，照常記錄）：{}", text.join("、"))]);
    }
    let mut st = cx.conn.prepare(
        "SELECT strategy, MIN(signal_date) FROM paper_signals WHERE signal_date >= ? AND signal_date <= ? GROUP BY strategy",
    )?;
    let mut new: Vec<(String, String)> =
        st.query_map((monday.to_string(), as_of), |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    new.sort();
    lines.extend(["".to_string(), "## 本週新名單".into(), String::new()]);
    if new.is_empty() {
        lines.push("- 本週沒有換股".into());
    } else {
        lines.extend(new.iter().map(|(k, dd)| format!("- {k}：{dd} 收盤後產生")));
    }
    let dir = cx.dir.join("weekly");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(format!("週報_{year}-W{week:02}.md"));
    write_text(&path, &(lines.join("\n") + "\n"))?;
    Ok(path)
}

//! 選股規則與產生名單（paper_trade.generate、c6.py、futures_strategies 的成本）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::process::Command;

use anyhow::Result;
use chrono::{Duration, NaiveDate};
use rusqlite::Connection;

use super::{Ctx, N_SIDE, SHARES, Table, fill, load_lists, order, py_commas0, py_sum, rank_pct, rank_pct_by};
use crate::stockturn::json::{J, jo, py_dumps, py_fixed};
use crate::stockturn::pattern::nanmean;
use crate::stockturn::pd::{np_mean, np_sum};

pub(crate) const HOLD_A: usize = 10;
const B_HOLD: usize = 5;
const B_TOP_N: usize = 10;
const VOL_WINDOW: usize = 1250;
const VOL_MIN_HISTORY: usize = 250;
const VOL_PCT: f64 = 0.80;
pub(crate) const C1_WEIGHTS: [(&str, f64); 5] =
    [("score", 0.5), ("foreign_ratio_chg_60", 0.2), ("foreign_ratio", 0.1), ("rev_yoy", 0.1), ("accruals_ttm", -0.1)];
pub(crate) const C4_WEIGHTS: [(&str, f64); 2] = [("rev_yoy", 0.5), ("foreign_ratio_chg_60", 0.5)];
const C8_SBL: [&str; 2] = ["sbl_ratio", "lend_fee_20"];
/// 整數口數的策略：代號 → 每邊名目金額（C3 用 C1 的分數、C5 用 C4 的分數）
pub(crate) const LOT_CAPITALS: [(&str, f64); 5] =
    [("C3-100", 1e6), ("C3-300", 3e6), ("C3-1000", 1e7), ("C5-300", 3e6), ("C5-1000", 1e7)];
const C3_BUFFER: usize = 30;
const C3_MAX_OVER: f64 = 1.5;
const HIGH_RISK_VOL: f64 = 0.80;
const BETA_WINDOW: usize = 120;
const BETA_MIN: usize = 60;
const RET_CLIP: f64 = 0.10;
const LIQUID_MIN_MILLION: f64 = 50.0;
const REV_MAX_GAP_DAYS: i64 = 75;
const MIN_GROUP: usize = 5;

pub(crate) fn lot_capital(strategy: &str) -> Option<f64> {
    LOT_CAPITALS.iter().find(|(k, _)| *k == strategy).map(|x| x.1)
}

fn tick(p: f64) -> f64 {
    if p < 10.0 {
        0.01
    } else if p < 50.0 {
        0.05
    } else if p < 100.0 {
        0.1
    } else if p < 500.0 {
        0.5
    } else if p < 1000.0 {
        1.0
    } else {
        5.0
    }
}

/// 一次來回（價差 1 跳動）：兩筆交易的稅費 + 1 個跳動
pub(crate) fn trade_cost(p: f64) -> f64 {
    2.0 * super::TAX + 2.0 * super::FEE / (p * SHARES) + 1.0 * tick(p) / p
}

/// 轉倉（價差單）：兩筆交易的稅費
pub(crate) fn roll_cost(p: f64) -> f64 {
    2.0 * super::TAX + 2.0 * super::FEE / (p * SHARES) + 0.0
}

/// 先保留仍在前 `buffer` 名的持股，再依名次補滿 `n` 檔（回傳列號）
pub(crate) fn pick(x: &Table, held: &HashSet<String>, n: usize, buffer: usize, ascending: bool) -> Vec<usize> {
    let ord = order(x.col("score"), ascending);
    let keep: Vec<usize> = ord.iter().take(buffer).filter(|&&i| held.contains(&x.ids[i])).copied().collect();
    let kept: HashSet<&str> = keep.iter().map(|&i| x.ids[i].as_str()).collect();
    let fill: Vec<usize> = ord.iter().filter(|&&i| !kept.contains(x.ids[i].as_str())).take(n.saturating_sub(keep.len())).copied().collect();
    keep.into_iter().chain(fill).take(n).collect()
}

fn ids_of(x: &Table, rows: &[usize]) -> Vec<String> {
    rows.iter().map(|&i| x.ids[i].clone()).collect()
}

/// C3／C5：在前 30 名內（上一期持股優先）依序挑出口數合理的股票，最多 10 檔
fn lot_pick(x: &Table, prev: &HashSet<String>, capital: f64, price: &HashMap<String, Option<f64>>, ascending: bool) -> Vec<(String, i64)> {
    let cand: Vec<&String> = order(x.col("score"), ascending).iter().take(C3_BUFFER).map(|&i| &x.ids[i]).collect();
    let target = capital / N_SIDE as f64;
    let mut out = Vec::new();
    for s in cand.iter().filter(|s| prev.contains(**s)).chain(cand.iter().filter(|s| !prev.contains(**s))) {
        // Python：`if not p or p <= 0`（收盤價是 NULL 時 Python 會當掉；這裡跳過）
        let Some(p) = price.get(*s).copied().flatten().filter(|p| *p > 0.0) else { continue };
        let lot = p * SHARES;
        let n = (target / lot + 0.5).floor() as i64;
        if n == 0 || n as f64 * lot > C3_MAX_OVER * target {
            continue;
        }
        out.push(((*s).clone(), n));
        if out.len() == N_SIDE {
            break;
        }
    }
    out
}

/// 排名加權分數（C1 或 C4 的權重；排除預測波動 ≥ 80%，缺預測值的保留）
pub(crate) fn c1_composite(sc: &Table, pred_vol: &HashMap<String, f64>, weights: &[(&str, f64)]) -> Table {
    let mut x = sc.clone();
    if !x.has("gbdt") {
        x.set("gbdt", x.get("score"));
    }
    let pv: Vec<f64> = x.ids.iter().map(|s| pred_vol.get(s).copied().unwrap_or(f64::NAN)).collect();
    x.set("pred_vol", pv.clone());
    let keep: Vec<usize> = (0..x.len()).filter(|&i| !(pv[i] >= HIGH_RISK_VOL)).collect();
    let mut x = x.take(&keep);
    let n = x.len();
    let mut composite = vec![0.0f64; n];
    for (f, w) in weights {
        let r = if x.has(f) { fill(&rank_pct(x.col(f)), 0.5) } else { vec![0.5; n] };
        for i in 0..n {
            composite[i] += w * (if *w > 0.0 { r[i] } else { (1.0 - r[i]) * -1.0 });
        }
    }
    let total = py_sum(weights.iter().map(|(_, w)| w.abs()));
    x.set("score", composite.iter().map(|c| c / total).collect());
    x
}

// ---------------------------------------------------------------- C6／C7（ml/c6.py）

const DROP: [&str; 14] = [
    "電子工業", "其他", "所有證券", "創新板股票", "創新版股票", "ETF", "上櫃ETF", "上櫃指數股票型基金(ETF)", "ETN", "指數投資證券(ETN)",
    "存託憑證", "受益證券", "Index", "大盤",
];
const SAME: [(&str, &str); 10] = [
    ("數位雲端類", "數位雲端"),
    ("居家生活類", "居家生活"),
    ("綠能環保類", "綠能環保"),
    ("運動休閒類", "運動休閒"),
    ("電子通路類", "電子通路業"),
    ("其他電子類", "其他電子業"),
    ("金融業", "金融保險"),
    ("農業科技業", "農業科技"),
    ("化學生技醫療", "生技醫療業"),
    ("觀光事業", "觀光餐旅"),
];

/// 股票 → 產業（去掉籠統標籤、合併同義標籤；多個產業時取全市場家數最少的，同數取名稱小的）
pub(crate) fn industries(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut st = conn.prepare("SELECT stock_id, industry FROM security_industries")?;
    let mut pairs = std::collections::BTreeSet::new();
    for row in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (s, ind) = row?;
        let ind = SAME.iter().find(|(a, _)| *a == ind).map_or(ind.clone(), |x| x.1.to_string());
        if DROP.contains(&ind.as_str()) {
            continue;
        }
        pairs.insert((s, ind));
    }
    let mut size: HashMap<&str, usize> = HashMap::new();
    for (_, ind) in &pairs {
        *size.entry(ind.as_str()).or_default() += 1;
    }
    let mut out: HashMap<String, (usize, String)> = HashMap::new();
    for (s, ind) in &pairs {
        let cand = (size[ind.as_str()], ind.clone());
        match out.get(s) {
            Some(cur) if *cur <= cand => {}
            _ => {
                out.insert(s.clone(), cand);
            }
        }
    }
    Ok(out.into_iter().map(|(s, (_, ind))| (s, ind)).collect())
}

/// 每檔每次公布的 rev_high_12 = 當月營收 ÷ 前 11 個月最大值（公布日排序；同一天公布多個月份時取最新月份）
pub(crate) fn revenue_high(conn: &Connection) -> Result<HashMap<String, Vec<(NaiveDate, f64)>>> {
    let mut st = conn.prepare("SELECT stock_id, year, month, revenue, published FROM monthly_revenue WHERE revenue > 0")?;
    let mut by: BTreeMap<String, BTreeMap<i64, (f64, Option<String>)>> = BTreeMap::new();
    for row in st.query_map([], |r| {
        Ok((r.get::<_, String>(0)?, r.get::<_, i64>(1)?, r.get::<_, i64>(2)?, r.get::<_, f64>(3)?, r.get::<_, Option<String>>(4)?))
    })? {
        let (s, y, m, rev, publ) = row?;
        by.entry(s).or_default().insert(y * 12 + m - 1, (rev, publ));
    }
    let mut out = HashMap::new();
    for (s, g) in by {
        let (lo, hi) = (*g.keys().next().expect("有資料"), *g.keys().last().expect("有資料"));
        let full: Vec<f64> = (lo..=hi).map(|m| g.get(&m).map_or(f64::NAN, |x| x.0)).collect();
        // (公布日, 月份, 值)：去掉算不出來的，照公布日排（同一天照月份），同一天只留最新月份
        let mut rows: Vec<(NaiveDate, i64, f64)> = Vec::new();
        for (m, (_, publ)) in &g {
            let k = (m - lo) as usize;
            if k < 11 {
                continue;
            }
            let window = &full[k - 11..k];
            if window.iter().any(|v| v.is_nan()) {
                continue;
            }
            let prior = window.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let v = full[k] / prior;
            let Some(d) = publ.as_deref().and_then(|p| p.get(..10)).and_then(|p| p.parse::<NaiveDate>().ok()) else { continue };
            if !v.is_nan() {
                rows.push((d, *m, v));
            }
        }
        rows.sort_by_key(|r| (r.0, r.1));
        let mut dedup: Vec<(NaiveDate, f64)> = Vec::new();
        for (d, _, v) in rows {
            match dedup.last_mut() {
                Some(last) if last.0 == d => last.1 = v,
                _ => dedup.push((d, v)),
            }
        }
        out.insert(s, dedup);
    }
    Ok(out)
}

/// 這一天看得到的最近一次 rev_high_12（75 天內公布的；c6.high_asof）
pub(crate) fn high_asof(high: &HashMap<String, Vec<(NaiveDate, f64)>>, date: NaiveDate, ids: &[String]) -> Vec<f64> {
    let from = date - Duration::days(REV_MAX_GAP_DAYS);
    ids.iter()
        .map(|s| {
            high.get(s)
                .and_then(|rows| rows.iter().rev().find(|(d, _)| *d <= date && *d > from))
                .map_or(f64::NAN, |x| x.1)
        })
        .collect()
}

fn c6_rank(x: &Table, f: &str, group: Option<&[String]>) -> Vec<f64> {
    let v = x.get(f);
    let r = match group {
        Some(g) => rank_pct_by(&v, g),
        None => rank_pct(&v),
    };
    fill(&r, 0.5)
}

/// C6（產業內排名）／C7（整個範圍排名）的分數：營收三項排名平均 50% ＋ 外資持股 60 日變化 50%
fn c6_score(x: &Table, ind: Option<&HashMap<String, String>>) -> Vec<f64> {
    let g: Option<Vec<String>> = ind.map(|ind| {
        let g: Vec<String> = x.ids.iter().map(|s| ind.get(s).cloned().unwrap_or_else(|| "其他".into())).collect();
        let mut n: HashMap<&str, usize> = HashMap::new();
        for v in &g {
            *n.entry(v.as_str()).or_default() += 1;
        }
        g.iter().map(|v| if n[v.as_str()] >= MIN_GROUP { v.clone() } else { "小產業".into() }).collect()
    });
    let g = g.as_deref();
    let parts: Vec<Vec<f64>> = ["rev_yoy_3m", "rev_high_12", "rev_accel"].iter().map(|f| c6_rank(x, f, g)).collect();
    let foreign = c6_rank(x, "foreign_ratio_chg_60", g);
    (0..x.len()).map(|i| 0.5 * ((parts[0][i] + parts[1][i] + parts[2][i]) / 3.0) + 0.5 * foreign[i]).collect()
}

// ---------------------------------------------------------------- 貝他對沖（C2）

/// 多方平均貝他 − 空方平均貝他（只用 t 日以前的資料），截在 ±1
pub(crate) fn hedge_ratio(cx: &Ctx, universe: &[String], t: NaiveDate, longs: &[String], shorts: &[String]) -> f64 {
    let p = &cx.prices;
    let end = p.dates.partition_point(|d| *d <= t);
    let start = end.saturating_sub(BETA_WINDOW + 1);
    let rows = (end - start).saturating_sub(1);
    let cols: Vec<usize> = universe.iter().filter_map(|s| p.col.get(s).copied()).collect();
    if rows < BETA_MIN || cols.is_empty() {
        return 0.0;
    }
    let ret = |j: usize, k: usize| -> f64 {
        let r = p.close[j][k] / p.close[j][k - 1] - 1.0;
        if r.is_nan() { r } else { r.clamp(-RET_CLIP, RET_CLIP) }
    };
    // DataFrame.mean(axis=1)：每列照欄位順序一個一個加（缺值當 0），除以有值的個數
    let mkt: Vec<f64> = (start + 1..end)
        .map(|k| {
            let (mut s, mut n) = (0.0f64, 0usize);
            for (c, &j) in cols.iter().enumerate() {
                let r = ret(j, k);
                let v = if r.is_nan() { 0.0 } else { r };
                s = if c == 0 { v } else { s + v };
                n += usize::from(!r.is_nan());
            }
            s / n as f64
        })
        .collect();
    let mean_all = nanmean(&mkt);
    let mc: Vec<f64> = mkt.iter().map(|v| v - mean_all).collect();
    let beta = |ids: &[String]| -> f64 {
        let mut b = Vec::new();
        for s in ids {
            let Some(&j) = p.col.get(s) else { continue };
            let x: Vec<f64> = (start + 1..end).map(|k| ret(j, k)).collect();
            let ok: Vec<usize> = (0..rows).filter(|&k| !x[k].is_nan() && !mc[k].is_nan()).collect();
            if ok.len() < BETA_MIN {
                continue;
            }
            let mk: Vec<f64> = ok.iter().map(|&k| mkt[k]).collect();
            let mm = np_mean(&mk);
            let m: Vec<f64> = mk.iter().map(|v| v - mm).collect();
            let xs: Vec<f64> = ok.iter().map(|&k| x[k]).collect();
            let xm = np_mean(&xs);
            let num: Vec<f64> = xs.iter().zip(&m).map(|(a, b)| (a - xm) * b).collect();
            let den: Vec<f64> = m.iter().map(|v| v * v).collect();
            b.push(np_sum(&num) / np_sum(&den));
        }
        if b.is_empty() { f64::NAN } else { np_mean(&b) }
    };
    let h = beta(longs) - beta(shorts);
    if h.is_nan() { 0.0 } else { h.clamp(-1.0, 1.0) }
}

// ---------------------------------------------------------------- 產生名單

/// 最近一次名單的日期與做多／做空的股票
pub(crate) fn last_signal(conn: &Connection, strategy: &str) -> Result<(Option<String>, HashSet<String>, HashSet<String>)> {
    let d: Option<String> = conn.query_row("SELECT MAX(signal_date) FROM paper_signals WHERE strategy = ?", [strategy], |r| r.get(0))?;
    let Some(d) = d else { return Ok((None, HashSet::new(), HashSet::new())) };
    let mut st = conn.prepare("SELECT stock_id, side FROM paper_signals WHERE strategy = ? AND signal_date = ?")?;
    let (mut l, mut s) = (HashSet::new(), HashSet::new());
    for row in st.query_map((strategy, &d), |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (id, side) = row?;
        if side == "long" {
            l.insert(id);
        } else if side == "short" {
            s.insert(id);
        }
    }
    Ok((Some(d), l, s))
}

/// 月換股日（到期後第一個交易日）重新檢查股票期貨流動性，存成以當天為生效日的新名單；失敗時沿用上一份
fn refresh_futures_list(cx: &Ctx, today: NaiveDate) -> Result<Option<String>> {
    let ds = today.to_string();
    let path = cx.dir.join(super::FUTURES_LISTS);
    let mut lists = load_lists(cx.dir)?;
    if lists.has(&ds) || !cx.cal.first_after_expiry(today, &cx.panel.dates) {
        return Ok(None);
    }
    let check = cx.dir.join("stock_futures_check.json");
    let ran = match &cx.python {
        Some(py) => Command::new(py).arg("ml/stock_futures_check.py").env("FINCIAL_DB", cx.db).output().map_err(|e| e.to_string()),
        None => Err("沒有 Python 可以執行 ml/stock_futures_check.py".into()),
    };
    let wall = chrono::Local::now().date_naive().to_string();
    let fresh = J::read(&check).ok().is_some_and(|c| c.get("run_at").str() == Some(wall.as_str()));
    let failed = match &ran {
        Ok(o) if o.status.success() && fresh => None,
        Ok(o) => {
            let text = if o.stderr.is_empty() { &o.stdout } else { &o.stderr };
            let text = String::from_utf8_lossy(text);
            Some(text.trim().lines().last().map_or("沒有輸出".to_string(), str::to_string))
        }
        Err(e) => Some(e.clone()),
    };
    if let Some(tail) = failed {
        return Ok(Some(format!("股票期貨流動性名單更新失敗，沿用上一份：{tail}")));
    }
    let rows = J::read(&check)?;
    let mut ids: Vec<String> = rows
        .get("rows")
        .arr()
        .iter()
        .filter(|x| x.get("日均成交金額(百萬)").f64().unwrap_or(0.0) >= LIQUID_MIN_MILLION)
        .filter_map(|x| x.get("stock_id").str().map(str::to_string))
        .collect();
    ids.sort();
    let n = ids.len();
    lists.set(&ds, ids);
    let mut sorted: Vec<(String, J)> = lists.entries().to_vec();
    sorted.sort_by(|a, b| a.0.cmp(&b.0));
    let doc = jo! {"說明" => "生效日 → 股票期貨流動性名單（日均成交 ≥ 5,000 萬）；每月換股日更新", "lists" => J::Obj(sorted)};
    super::write_text(&path, &py_dumps(&doc, Some(1)))?;
    Ok(Some(format!("股票期貨流動性名單已更新（生效日 {ds}）：{n} 檔")))
}

/// 大盤高波動時期：t 日 20 日波動 ≥ 前 1,250 日（不含 t）的 80 百分位；歷史不足 250 日時不是
fn high_vol_today(cx: &Ctx, today: NaiveDate) -> Result<bool> {
    let f = crate::dirtoday::load(&cx.conn)?;
    let Some(j) = f.names.iter().position(|n| n == "twii_vol_20") else { return Ok(false) };
    let ds = today.to_string();
    let Some(i) = f.dates.iter().position(|d| *d == ds) else { return Ok(false) };
    let vals = &f.cols[j];
    let mut hist: Vec<f64> = vals[i.saturating_sub(VOL_WINDOW)..i].iter().copied().filter(|v| !v.is_nan()).collect();
    if hist.len() < VOL_MIN_HISTORY || vals[i].is_nan() {
        return Ok(false);
    }
    Ok(vals[i] >= crate::stockturn::pd::np_quantile(&mut hist, VOL_PCT))
}

/// 依各策略的規則產生今天的名單（寫入後不修改），回傳說明
pub(crate) fn generate(cx: &Ctx, sc_all: &Table) -> Result<Vec<String>> {
    let conn = &cx.conn;
    let dates = &cx.panel.dates;
    let today = cx.panel.today();
    let ds = today.to_string();
    let mut msgs = Vec::new();
    if let Some(note) = refresh_futures_list(cx, today)? {
        msgs.push(note);
    }
    let allowed = cx.allowed_ids(&ds)?;
    let sc = match &allowed {
        Some(a) => sc_all.filter_ids(a),
        None => sc_all.clone(),
    };
    let idx: HashMap<NaiveDate, i64> = dates.iter().enumerate().map(|(i, d)| (*d, i as i64)).collect();
    let since = |last: &str| -> i64 { idx[&today] - last.parse::<NaiveDate>().ok().and_then(|d| idx.get(&d).copied()).unwrap_or(-1_000_000_000) };
    let pred_vol = cx.pred_vol(&ds)?;
    let tx = conn.unchecked_transaction()?;
    let insert = |strategy: &str, side: &str, ids: &[String], scores: &HashMap<String, f64>, hold: i64| -> Result<()> {
        let mut st = tx.prepare(
            "INSERT OR IGNORE INTO paper_signals (strategy, signal_date, stock_id, side, rank, score, ref_price, hold_days) VALUES (?,?,?,?,?,?,?,?)",
        )?;
        for (k, s) in ids.iter().enumerate() {
            let score = scores.get(s).copied().filter(|v| !v.is_nan());
            let price = cx.prices.get(today, s).filter(|v| !v.is_nan());
            st.execute((strategy, &ds, s, side, (k + 1) as i64, score, price, hold))?;
        }
        Ok(())
    };
    let join = |v: &[String]| v.join("、");

    // A／A2
    let score_map = sc.map_of("score");
    for strategy in ["A", "A2"] {
        let (last, prev_l, prev_s) = last_signal(conn, strategy)?;
        if last.as_deref() == Some(ds.as_str()) {
            continue;
        }
        let (due, hold) = if strategy == "A" {
            (last.as_deref().is_none_or(|l| since(l) >= HOLD_A as i64), HOLD_A as i64)
        } else {
            (last.is_none() || cx.cal.first_after_expiry(today, dates), cx.cal.hold_to_next_expiry(today))
        };
        if !due {
            continue;
        }
        let longs = ids_of(&sc, &pick(&sc, &prev_l, N_SIDE, 30, false));
        let shorts = ids_of(&sc, &pick(&sc, &prev_s, N_SIDE, 30, true));
        insert(strategy, "long", &longs, &score_map, hold)?;
        insert(strategy, "short", &shorts, &score_map, hold)?;
        msgs.push(format!("{strategy}：做多 {}｜做空 {}（持有 {hold} 日）", join(&longs), join(&shorts)));
    }

    // C1、C2（C1 選股 ＋ 台指期貝他對沖）、C4、C6、C7、C8
    for strategy in ["C1", "C2", "C4", "C6", "C7", "C8"] {
        let (last, prev_l, prev_s) = last_signal(conn, strategy)?;
        if last.as_deref() == Some(ds.as_str()) || !(last.is_none() || cx.cal.first_after_expiry(today, dates)) {
            continue;
        }
        let weights: &[(&str, f64)] = if matches!(strategy, "C1" | "C2") { &C1_WEIGHTS } else { &C4_WEIGHTS };
        let mut x = c1_composite(&sc, &pred_vol, weights);
        if matches!(strategy, "C6" | "C7") {
            let high = high_asof(cx.revenue_high()?, today, &x.ids);
            x.set("rev_high_12", high);
            let ind = if strategy == "C6" { Some(industries(conn)?) } else { None };
            let s = c6_score(&x, ind.as_ref());
            x.set("score", s);
        }
        let hold = cx.cal.hold_to_next_expiry(today);
        let longs = ids_of(&x, &pick(&x, &prev_l, N_SIDE, 30, false));
        let shorts = if strategy == "C8" {
            // 做空：C4 反向 50% ＋ 借券看空 50%（分數越低越先放空）
            let n = x.len();
            let sbl: Vec<f64> = if C8_SBL.iter().all(|f| x.has(f)) {
                let r: Vec<Vec<f64>> = C8_SBL.iter().map(|f| fill(&rank_pct(x.col(f)), 0.5)).collect();
                (0..n).map(|i| 0.5 * r[0][i] + 0.5 * r[1][i]).collect()
            } else {
                vec![0.5; n]
            };
            let rs = rank_pct(x.col("score"));
            let mut xs = x.clone();
            xs.set("score", (0..n).map(|i| -(0.5 * (1.0 - rs[i]) + 0.5 * sbl[i])).collect());
            ids_of(&xs, &pick(&xs, &prev_s, N_SIDE, 30, true))
        } else {
            ids_of(&x, &pick(&x, &prev_s, N_SIDE, 30, true))
        };
        let cmap = x.map_of("score");
        insert(strategy, "long", &longs, &cmap, hold)?;
        insert(strategy, "short", &shorts, &cmap, hold)?;
        let extra = if strategy == "C2" {
            let h = hedge_ratio(cx, cx.panel.universe(today), today, &longs, &shorts);
            format!("，台指期對沖 {} 倍（多方貝他 − 空方貝他 = {}）", py_fixed(-h, 2, true), py_fixed(h, 2, true))
        } else {
            String::new()
        };
        msgs.push(format!("{strategy}：做多 {}｜做空 {}（持有 {hold} 日，排除預測波動 ≥ 80%{extra}）", join(&longs), join(&shorts)));
    }

    // C3／C5：整數口數；沒有股票期貨名單時不產生
    for (strategy, capital) in LOT_CAPITALS {
        let (last, prev_l, prev_s) = last_signal(conn, strategy)?;
        if last.as_deref() == Some(ds.as_str()) || !(last.is_none() || cx.cal.first_after_expiry(today, dates)) {
            continue;
        }
        if allowed.is_none() {
            msgs.push(format!("{strategy}：還沒有股票期貨流動性名單，暫不產生"));
            continue;
        }
        let weights: &[(&str, f64)] = if strategy.starts_with("C5") { &C4_WEIGHTS } else { &C1_WEIGHTS };
        let x = c1_composite(&sc, &pred_vol, weights);
        let price: HashMap<String, Option<f64>> = x.ids.iter().map(|s| (s.clone(), cx.prices.get(today, s))).collect();
        let hold = cx.cal.hold_to_next_expiry(today);
        let legs = [("long", lot_pick(&x, &prev_l, capital, &price, false)), ("short", lot_pick(&x, &prev_s, capital, &price, true))];
        let cmap = x.map_of("score");
        let mut used = Vec::new();
        for (side, picked) in &legs {
            let ids: Vec<String> = picked.iter().map(|(s, _)| s.clone()).collect();
            insert(strategy, side, &ids, &cmap, hold)?;
            let mut st = tx.prepare("INSERT OR IGNORE INTO paper_lots (strategy, signal_date, stock_id, side, lots) VALUES (?,?,?,?,?)")?;
            for (s, n) in picked {
                st.execute((strategy, &ds, s, side, n))?;
            }
            used.push(py_sum(picked.iter().map(|(s, n)| *n as f64 * price[s].expect("挑到的有價格") * SHARES)));
        }
        msgs.push(format!(
            "{strategy}：做多 {} 檔（名目 {} 萬）｜做空 {} 檔（名目 {} 萬）（持有 {hold} 日）",
            legs[0].1.len(),
            py_commas0(used[0] / 1e4),
            legs[1].1.len(),
            py_commas0(used[1] / 1e4)
        ));
    }

    // B：大盤高波動時期買進過去 5 日跌最多 10 檔
    let regime = high_vol_today(cx, today)?;
    let (last, _, _) = last_signal(conn, "B")?;
    let open_b = last.as_deref().is_some_and(|l| since(l) < B_HOLD as i64);
    if regime && !open_b {
        let rows = cx.panel.day_rows(conn, today, &["ret_5".to_string()])?;
        let day: Vec<(String, f64)> = rows
            .into_iter()
            .map(|(s, v)| (s, v[0]))
            .filter(|(s, r)| allowed.as_ref().is_none_or(|a| a.contains(s)) && !r.is_nan())
            .collect();
        let rets: Vec<f64> = day.iter().map(|x| x.1).collect();
        let losers: Vec<(String, f64)> = order(&rets, true).into_iter().take(B_TOP_N).map(|i| day[i].clone()).collect();
        let ids: Vec<String> = losers.iter().map(|x| x.0.clone()).collect();
        insert("B", "long", &ids, &losers.iter().cloned().collect::<HashMap<String, f64>>(), B_HOLD as i64)?;
        msgs.push(format!("B（高波動）：做多 {}，台指期對沖（持有 {B_HOLD} 日）", join(&ids)));
    } else if !regime {
        msgs.push("B：目前不是高波動時期，不交易".into());
    }
    tx.commit()?;
    Ok(msgs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_keep_held_then_fill() {
        let mut x = Table { ids: ["a", "b", "c", "d", "e"].iter().map(|s| s.to_string()).collect(), ..Default::default() };
        x.set("score", vec![0.9, 0.1, 0.5, 0.7, 0.3]);
        let held: HashSet<String> = ["e".to_string()].into();
        // 由大到小：a d c e b；e 在前 4 名內所以保留，再補 a、d
        assert_eq!(ids_of(&x, &pick(&x, &held, 3, 4, false)), vec!["e", "a", "d"]);
        // e 不在前 3 名就不保留
        assert_eq!(ids_of(&x, &pick(&x, &held, 3, 3, false)), vec!["a", "d", "c"]);
    }

    #[test]
    fn costs_like_python() {
        // futures_strategies.trade_cost(100.0, 1) == 0.0055399999999999998；roll_cost(100.0, 1, False) == 0.00054
        assert_eq!(trade_cost(100.0), 2.0 * 0.00002 + 2.0 * 50.0 / (100.0 * 2000.0) + 0.5 / 100.0);
        assert_eq!(roll_cost(100.0), 2.0 * 0.00002 + 2.0 * 50.0 / (100.0 * 2000.0));
    }
}

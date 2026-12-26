//! 權證清單：官方基本資料轉成一列、對到標的股票、每檔記第一個不符合的條件、補官方收盤資料、
//! 每個標的的全部權證（warrants_by_stock.json）。ml/warrants.py 的 load_basic、map_underlying、kind_ok、list_only、
//! liquidity_reason、mark_listing、fill_official、stock_lists。

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

use anyhow::{anyhow, Context, Result};
use chrono::NaiveDate;
use rusqlite::Connection;
use serde_json::Value;

use super::{reasons_json, Off, Warrant, MAX_MONEY, MAX_SPREAD, MIN_DAYS, MIN_DEPTH, MIN_VOLUME, OK, REASON_KEYS};
use crate::stockturn::json::{jo, py_round, J};

/// Python 的 str.isspace()（多算 0x1C–0x1F 四個分隔字元）
fn py_space(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// Python 的 str.strip()
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_space)
}

/// pandas 的 astype(str)：字串原樣、null 是 "None"、數字照 Python 的寫法
fn as_text(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(other) => other.to_string(),
    }
}

/// pd.to_numeric(errors="coerce")：讀不懂的是 NaN
fn to_numeric(v: Option<&Value>) -> f64 {
    match v {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(s)) => {
            let t = s.trim_matches(|c: char| c.is_ascii_whitespace());
            let ok = !t.is_empty() && t.chars().all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E'));
            if ok { t.parse().unwrap_or(f64::NAN) } else { f64::NAN }
        }
        _ => f64::NAN,
    }
}

/// 民國日期（1151231）→ 日期
pub fn roc(s: &str) -> Result<NaiveDate> {
    let s: Vec<char> = py_strip(s).chars().collect();
    let n = s.len();
    if n < 5 {
        return Err(anyhow!("最後交易日看不懂：{}", s.iter().collect::<String>()));
    }
    let part = |a: usize, b: usize| -> Result<i32> {
        let t: String = s[a..b].iter().collect();
        t.trim().parse::<i32>().with_context(|| format!("最後交易日看不懂：{}", s.iter().collect::<String>()))
    };
    let (y, m, d) = (part(0, n - 4)? + 1911, part(n - 4, n - 2)?, part(n - 2, n)?);
    NaiveDate::from_ymd_opt(y, m as u32, d as u32).ok_or_else(|| anyhow!("最後交易日不是日期：{y}-{m}-{d}"))
}

/// 官方權證基本資料的一列（上市 tse、上櫃 otc）；標的代號之後由 map_underlying 填
pub fn from_basic(row: &Value, ex: &str) -> Result<Warrant> {
    let g = |k: &str| row.get(k);
    let text = |k: &str| as_text(g(k));
    let kind = text("權證類型");
    Ok(Warrant {
        code: text("權證代號"),
        name: text("權證簡稱"),
        call: kind == "認購",
        kind,
        category: text("類別"),
        note: text("備註"),
        underlying: text("標的證券/指數"),
        ex: ex.to_string(),
        stock_id: None,
        k: to_numeric(g("最新履約價格(元)/履約指數")),
        ratio: to_numeric(g("最新標的履約配發數量(每仟單位權證)")) / 1000.0,
        last_day: roc(&text("最後交易日"))?,
        ..Warrant::default()
    })
}

/// 一般型，以及掛牌當天就重設履約價的重設型（備註寫明）；牛熊證等不評估
pub fn kind_ok(r: &Warrant) -> bool {
    const RESET_AT_LISTING: [&str; 7] =
        ["掛牌日生效", "上市當日生效", "上櫃當日生效", "上市買賣日生效", "上櫃買賣日生效", "上市日生效", "上櫃日生效"];
    let cat = py_strip(&r.category);
    let note: String = r.note.chars().filter(|c| !py_space(*c)).collect();
    let at_listing = RESET_AT_LISTING.iter().any(|k| note.contains(k));
    cat == "一般型" || (matches!(cat, "一般型；重設型-單一單價" | "重設型-單一單價") && at_listing)
}

/// 每檔權證的標的股票代號：先用官方的代號；沒有的再用名稱（同一個名稱在代號對照裡出現過就用那個代號，
/// 否則用股票名稱，名稱後的 * 去掉、同名的新舊代號取最近還有交易的）；還是對不到的取名稱開頭最長的股票簡稱（至少兩個字）
pub fn map_underlying(rows: &mut [Warrant], conn: &Connection, codes: &HashMap<String, String>) -> Result<()> {
    let u: Vec<String> = rows.iter().map(|r| py_strip(&r.underlying).to_string()).collect();
    let by_code: Vec<Option<String>> = rows.iter().map(|r| codes.get(&r.code).cloned()).collect();
    // 名稱 → 官方代號裡最常見的那個（一樣多時取先出現的）
    let mut seen: HashMap<&str, Vec<(String, usize)>> = HashMap::new();
    for (name, c) in u.iter().zip(&by_code) {
        if let Some(c) = c {
            let v = seen.entry(name.as_str()).or_default();
            match v.iter_mut().find(|(x, _)| x == c) {
                Some(e) => e.1 += 1,
                None => v.push((c.clone(), 1)),
            }
        }
    }
    let learned: HashMap<&str, String> = seen
        .into_iter()
        .map(|(name, v)| {
            let mut best = 0;
            for i in 1..v.len() {
                if v[i].1 > v[best].1 {
                    best = i;
                }
            }
            (name, v[best].0.clone())
        })
        .collect();
    let mut st = conn.prepare("SELECT stock_id, name FROM securities WHERE market IN ('twse', 'tpex')")?;
    let sec: Vec<(String, String)> =
        st.query_map([], |r| Ok((r.get(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?.collect::<Result<_, _>>()?;
    let key = |n: &str| py_strip(n).trim_end_matches('*').to_string();
    let mut count: HashMap<String, usize> = HashMap::new();
    for (_, n) in &sec {
        *count.entry(key(n)).or_default() += 1;
    }
    let mut last: HashMap<&str, String> = HashMap::new();
    let mut lq = conn.prepare("SELECT MAX(date) FROM daily_bars WHERE stock_id = ?1")?;
    for (sid, n) in &sec {
        if count[&key(n)] > 1 {
            let d: Option<String> = lq.query_row([sid], |r| r.get(0))?;
            last.insert(sid.as_str(), d.unwrap_or_default());
        }
    }
    let mut order: Vec<&(String, String)> = sec.iter().collect();
    order.sort_by(|a, b| {
        let (x, y) = (last.get(a.0.as_str()).map_or("", |s| s.as_str()), last.get(b.0.as_str()).map_or("", |s| s.as_str()));
        x.cmp(y)
    });
    // 名稱 → 代號（後面的蓋過前面的；名稱的順序是第一次出現的順序）
    let mut names: Vec<(String, String)> = Vec::new();
    let mut at: HashMap<String, usize> = HashMap::new();
    for (sid, n) in order {
        let k = key(n);
        match at.get(&k) {
            Some(&i) => names[i].1 = sid.clone(),
            None => {
                at.insert(k.clone(), names.len());
                names.push((k, sid.clone()));
            }
        }
    }
    let mut by_len: Vec<&(String, String)> = names.iter().filter(|(k, _)| k.chars().count() >= 2).collect();
    by_len.sort_by_key(|(k, _)| std::cmp::Reverse(k.chars().count()));
    let prefix = |x: &str| -> Option<String> {
        let hits: Vec<&&(String, String)> = by_len.iter().filter(|(k, _)| x.starts_with(k.as_str())).collect();
        let first = hits.first()?;
        if hits.len() == 1 || hits[1].0.chars().count() < first.0.chars().count() { Some(first.1.clone()) } else { None }
    };
    for (i, r) in rows.iter_mut().enumerate() {
        r.stock_id = by_code[i]
            .clone()
            .or_else(|| learned.get(u[i].as_str()).cloned())
            .or_else(|| at.get(u[i].trim_end_matches('*')).map(|&j| names[j].1.clone()))
            .or_else(|| prefix(&u[i]));
    }
    Ok(())
}

fn days_left(r: &Warrant, today: NaiveDate) -> i64 {
    (r.last_day - today).num_days()
}

/// 價內外：認購 S/K − 1，認售 K/S − 1
pub fn moneyness(r: &Warrant) -> f64 {
    if r.call { r.s / r.k - 1.0 } else { r.k / r.s - 1.0 }
}

/// 只列出的權證：不抓即時報價、不算機率；每檔記第一個不符合的（類型、快到期、沒有股價或履約價、價內外），其他的記 rest
pub fn list_only(rows: &mut [Warrant], under: &HashMap<String, f64>, today: NaiveDate, rest: &str) {
    for r in rows.iter_mut() {
        r.in_model = false;
        r.s = r.stock_id.as_ref().and_then(|s| under.get(s)).copied().unwrap_or(f64::NAN);
        r.money = moneyness(r);
        let data_bad = r.s.is_nan() || !(r.k > 0.0) || !(r.ratio > 0.0);
        r.reason = Some(
            if !kind_ok(r) {
                "kind"
            } else if days_left(r, today) < MIN_DAYS {
                "days"
            } else if data_bad {
                "data"
            } else if r.money.abs() > MAX_MONEY {
                "money"
            } else {
                rest
            }
            .to_string(),
        );
    }
}

/// 前面的條件：類型、快到期；再來（有股價之後）沒有股價或履約價、價內外。都符合時是 None
pub fn early_reason(r: &Warrant, today: NaiveDate) -> Option<&'static str> {
    if !kind_ok(r) {
        Some("kind")
    } else if days_left(r, today) < MIN_DAYS {
        Some("days")
    } else {
        None
    }
}

pub fn data_reason(r: &Warrant) -> Option<&'static str> {
    if r.s.is_nan() || !(r.k > 0.0) || !(r.ratio > 0.0) {
        Some("data")
    } else if r.money.abs() > MAX_MONEY {
        Some("money")
    } else {
        None
    }
}

/// 報價和成交的條件，依序檢查：有買價也有賣價、價差 ≤ 5%、當天成交 ≥ 10 張、買賣各掛 ≥ 10 張、算得出隱含波動率
pub fn liquidity_reason(r: &Warrant) -> &'static str {
    let z = |v: f64| if v.is_nan() { 0.0 } else { v };
    if r.bid.is_nan() || r.ask.is_nan() || !(r.bid > 0.0) {
        "quote"
    } else if !(r.ask / r.bid - 1.0 <= MAX_SPREAD) {
        "spread"
    } else if z(r.volume) < MIN_VOLUME {
        "volume"
    } else if z(r.bid_size) < MIN_DEPTH || z(r.ask_size) < MIN_DEPTH {
        "depth"
    } else if r.iv_ask.is_nan() || r.iv_bid.is_nan() {
        "iv"
    } else {
        OK
    }
}

/// 官方收盤資料裡沒有的權證（剛發行、還沒開始交易）改記 listing；只改不符合條件的。
/// 某個市場的權證查得到的不到一半（那個市場的官方資料沒抓到）時，那個市場不改
pub fn mark_listing(rows: &mut [Warrant], off: &BTreeMap<String, Off>) {
    if off.is_empty() {
        return;
    }
    let mut by_ex: HashMap<&str, (usize, usize)> = HashMap::new();
    for r in rows.iter() {
        let e = by_ex.entry(r.ex.as_str()).or_default();
        e.0 += usize::from(off.contains_key(&r.code));
        e.1 += 1;
    }
    let ok_ex: BTreeSet<String> =
        by_ex.into_iter().filter(|(_, (f, n))| *f as f64 / *n as f64 >= 0.5).map(|(ex, _)| ex.to_string()).collect();
    for r in rows.iter_mut() {
        if !off.contains_key(&r.code) && ok_ex.contains(&r.ex) && r.reason.as_deref() != Some(OK) {
            r.reason = Some("listing".into());
        }
    }
}

/// 即時報價沒有的用官方收盤資料補，再加上收盤價（只給清單用）
pub fn fill_official(rows: &mut [Warrant], off: &BTreeMap<String, Off>) {
    for r in rows.iter_mut() {
        let o = off.get(&r.code);
        let get = |f: fn(&Off) -> Option<f64>| o.and_then(f).unwrap_or(f64::NAN);
        for (v, f) in [
            (&mut r.bid, (|o: &Off| o.bid) as fn(&Off) -> Option<f64>),
            (&mut r.ask, |o: &Off| o.ask),
            (&mut r.volume, |o: &Off| o.volume),
            (&mut r.bid_size, |o: &Off| o.bid_size),
            (&mut r.ask_size, |o: &Off| o.ask_size),
            (&mut r.close, |o: &Off| o.close),
        ] {
            if v.is_nan() {
                *v = get(f);
            }
        }
    }
}

fn num(x: f64, d: usize) -> J {
    if x.is_nan() { J::Null } else { J::Num(py_round(x, d)) }
}

pub const LIST_FIELDS: [&str; 11] = ["代號", "名稱", "認購", "履約價", "最後交易日", "價內外", "買價", "賣價", "成交張數", "原因", "收盤價"];

/// 每個標的還在交易的全部權證：檔數和各原因的檔數（回傳，放進 warrants_top.json）；逐檔清單另存 list_out
pub fn stock_lists(
    rows: &[Warrant],
    as_of: &J,
    names: &HashMap<String, String>,
    chart: &[String],
    otc_quotes: Option<bool>,
    list_out: &Path,
    lines: &mut Vec<String>,
) -> Result<J> {
    let order: HashMap<&str, usize> = REASON_KEYS.iter().enumerate().map(|(i, k)| (*k, i)).collect();
    let mut groups: BTreeMap<&str, Vec<&Warrant>> = BTreeMap::new();
    let mut labels: HashMap<&str, String> = HashMap::new();
    for r in rows {
        if let Some(s) = r.stock_id.as_deref() {
            groups.entry(s).or_default().push(r);
            labels.entry(s).or_insert_with(|| py_strip(&r.underlying).to_string());
        }
    }
    let ids: BTreeSet<&str> = groups.keys().copied().chain(chart.iter().map(String::as_str)).collect();
    let (mut counts, mut out_rows, mut out_names) = (Vec::new(), Vec::new(), Vec::new());
    let mut total = 0usize;
    for sid in ids {
        let mut g: Vec<&Warrant> = groups.get(sid).cloned().unwrap_or_default();
        let rank = |r: &Warrant| r.reason.as_deref().and_then(|x| order.get(x).copied()).unwrap_or(usize::MAX);
        g.sort_by(|a, b| rank(a).cmp(&rank(b)).then(a.code.cmp(&b.code)));
        let name = names.get(sid).filter(|n| !n.is_empty()).cloned().unwrap_or_else(|| labels.get(sid).cloned().unwrap_or_default());
        let calls = g.iter().filter(|r| r.call).count();
        // value_counts：多的在前，一樣多時照第一次出現的順序（g 已照原因的順序排）；沒有原因的不算（pandas 略過空值）
        let mut vc: Vec<(String, usize)> = Vec::new();
        for r in &g {
            let Some(k) = r.reason.clone() else { continue };
            match vc.iter_mut().find(|(x, _)| *x == k) {
                Some(e) => e.1 += 1,
                None => vc.push((k, 1)),
            }
        }
        vc.sort_by_key(|x| std::cmp::Reverse(x.1));
        counts.push((
            sid.to_string(),
            jo! {
                "name" => name.clone(),
                "total" => g.len(),
                "calls" => calls,
                "puts" => g.len() - calls,
                "model" => g.iter().any(|r| r.in_model),
                "counts" => J::Obj(vc.into_iter().map(|(k, n)| (k, J::Int(n as i64))).collect()),
            },
        ));
        total += g.len();
        out_rows.push((
            sid.to_string(),
            J::Arr(
                g.iter()
                    .map(|r| {
                        J::Arr(vec![
                            J::Str(r.code.clone()),
                            J::Str(r.name.clone()),
                            J::Int(i64::from(r.call)),
                            num(r.k, 2),
                            J::Str(r.last_day.format("%Y-%m-%d").to_string()),
                            num(r.money, 4),
                            num(r.bid, 2),
                            num(r.ask, 2),
                            num(r.volume, 0),
                            r.reason.clone().map_or(J::Null, J::Str),
                            num(r.close, 2),
                        ])
                    })
                    .collect(),
            ),
        ));
        out_names.push((sid.to_string(), J::Str(name)));
    }
    let n_stocks = out_rows.len();
    let file = jo! {
        "as_of" => as_of.clone(),
        "reasons" => reasons_json(),
        "fields" => J::Arr(LIST_FIELDS.iter().map(|f| J::Str((*f).into())).collect()),
        "otc_quotes" => otc_quotes,
        "names" => J::Obj(out_names),
        "stocks" => J::Obj(out_rows),
    };
    std::fs::write(list_out, file.compact()).with_context(|| format!("寫不進 {}", list_out.display()))?;
    lines.push(format!("已寫入 {}：{n_stocks} 個標的、{total} 檔權證", list_out.display()));
    Ok(J::Obj(counts))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(category: &str, note: &str) -> Warrant {
        Warrant { category: category.into(), note: note.into(), ..Warrant::default() }
    }

    #[test]
    fn kinds() {
        assert!(kind_ok(&w(" 一般型 ", "")));
        assert!(kind_ok(&w("重設型-單一單價", "履約價於 上市 當日生效")));
        assert!(!kind_ok(&w("重設型-單一單價", "到期前重設")));
        assert!(!kind_ok(&w("上限型", "")));
    }

    #[test]
    fn roc_dates() {
        assert_eq!(roc(" 1151231").unwrap(), NaiveDate::from_ymd_opt(2026, 12, 31).unwrap());
        assert_eq!(roc("990105").unwrap(), NaiveDate::from_ymd_opt(2010, 1, 5).unwrap());
        assert!(roc("abc").is_err());
    }

    #[test]
    fn liquidity_order() {
        let mut r = Warrant { bid: 1.0, ask: 1.04, volume: 20.0, bid_size: 20.0, ask_size: 20.0, iv_bid: 0.3, iv_ask: 0.32, ..Warrant::default() };
        assert_eq!(liquidity_reason(&r), OK);
        r.ask = 1.2;
        assert_eq!(liquidity_reason(&r), "spread");
        r.bid = f64::NAN;
        assert_eq!(liquidity_reason(&r), "quote");
    }
}

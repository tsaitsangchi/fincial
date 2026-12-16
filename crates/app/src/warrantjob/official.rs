//! 官方資料（證交所、櫃買中心）的解析：權證的標的代號、每檔權證的收盤資料、標的的收盤價、即時報價。
//! 抓資料在 fincial-data 的 twse.rs。ml/warrants.py 的 underlying_codes、_price、roc_str、official_close、under_close、quotes。

use std::collections::{BTreeMap, HashMap, HashSet};

use serde_json::Value;

use super::lists::py_strip;
use super::paper::Quote;
use super::Off;

/// Python 的 str(v)：字串原樣、null 是 "None"、沒有這個欄位用 default
fn py_str(v: Option<&Value>, default: &str) -> String {
    match v {
        None => default.to_string(),
        Some(Value::Null) => "None".into(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Bool(b)) => if *b { "True" } else { "False" }.into(),
        Some(other) => other.to_string(),
    }
}

/// 官方表格裡的數字（「1,234.5」）；空的、「--」、0 都當成沒有
pub fn price(v: Option<&Value>) -> Option<f64> {
    let s = py_str(v, "None").replace(',', "");
    let x: f64 = py_strip(&s).parse().ok()?;
    (x > 0.0).then_some(x)
}

/// 2026-12-14 → 1151214（官方資料的民國日期）
pub fn roc_str(date: &str) -> String {
    let y: i32 = date[..4].parse().unwrap_or(1911);
    format!("{}{}{}", y - 1911, &date[5..7], &date[8..10])
}

/// 證交所每日收盤行情（MI_INDEX）裡的表
pub fn tables(mi: &Value) -> Vec<Value> {
    mi.get("tables").and_then(Value::as_array).cloned().unwrap_or_default()
}

fn fields(tb: &Value) -> Vec<String> {
    tb.get("fields").and_then(Value::as_array).map(|f| f.iter().map(|x| py_str(Some(x), "")).collect()).unwrap_or_default()
}

fn data(tb: &Value) -> &[Value] {
    tb.get("data").and_then(Value::as_array).map_or(&[], |v| v.as_slice())
}

/// 權證代號 → 標的代號。上市：證交所每日收盤行情（認購、認售權證）；上櫃：櫃買中心的權證發行基本資料。
/// 抓不到的部分就是空的，那些權證改用名稱對
pub fn underlying_codes(mi_tables: &[Value], tpex_issue: Option<&[Value]>) -> HashMap<String, String> {
    let mut out = HashMap::new();
    for tb in mi_tables {
        let f = fields(tb);
        let (Some(i), Some(k)) = (f.iter().position(|x| x == "證券代號"), f.iter().position(|x| x == "標的代號")) else { continue };
        for r in data(tb) {
            let Some(r) = r.as_array() else { continue };
            if r.len() > i.max(k) {
                out.insert(py_strip(&py_str(Some(&r[i]), "")).to_string(), py_strip(&py_str(Some(&r[k]), "")).to_string());
            }
        }
    }
    for x in tpex_issue.unwrap_or(&[]) {
        if let (Some(c), Some(u)) = (x.get("Code").and_then(Value::as_str), x.get("UnderlyingStockCode").and_then(Value::as_str)) {
            out.insert(py_strip(c).to_string(), py_strip(u).to_string());
        }
    }
    out
}

/// 每檔權證當天的官方收盤資料：
/// - 上市：證交所每日收盤行情：最後揭示的買價、賣價、掛單張數，成交張數、收盤價；
/// - 上櫃：櫃買中心權證收盤行情日報表：成交張數、收盤價；買價、賣價用上櫃收盤行情（最後買價、賣價；沒有掛單張數）。
///
/// 日期不是 date 的不用。`tpex_daily` 是 None 表示沒抓到。回傳（每檔的資料, 上櫃權證有沒有買賣價）
pub fn official_close(
    date: &str,
    mi_tables: &[Value],
    tpex_daily: Option<&[Value]>,
    tpex_close: &[Value],
    lines: &mut Vec<String>,
) -> (BTreeMap<String, Off>, bool) {
    let mut out: BTreeMap<String, Off> = BTreeMap::new();
    for tb in mi_tables {
        let f = fields(tb);
        if !["證券代號", "最後揭示買價", "最後揭示賣價", "成交股數"].iter().all(|k| f.iter().any(|x| x == k)) {
            continue;
        }
        // 同名的欄位取最後一個（和 Python 的 {k: i} 相同）
        let ix: HashMap<&str, usize> = f.iter().enumerate().map(|(i, k)| (k.as_str(), i)).collect();
        for r in data(tb) {
            let row = r.as_array().map_or(&[][..], |v| v.as_slice());
            let get = |k: &str| ix.get(k).and_then(|&i| row.get(i));
            let vol = price(get("成交股數"));
            out.insert(
                py_strip(&py_str(get("證券代號"), "None")).to_string(),
                Off {
                    bid: price(get("最後揭示買價")),
                    ask: price(get("最後揭示賣價")),
                    bid_size: price(get("最後揭示買量")),
                    ask_size: price(get("最後揭示賣量")),
                    volume: Some(vol.map_or(0.0, |v| v / 1000.0)),
                    close: price(get("收盤價")),
                },
            );
        }
    }
    let roc = roc_str(date);
    let mut otc: HashSet<String> = HashSet::new();
    match tpex_daily {
        Some(rows) => {
            for x in rows {
                if py_strip(&py_str(x.get("Date"), "")) != roc {
                    continue;
                }
                let vol = price(x.get("TradeVol."));
                let code = py_strip(&py_str(x.get("Code"), "")).to_string();
                let o = out.entry(code.clone()).or_default();
                o.volume = Some(vol.map_or(0.0, |v| v / 1000.0));
                o.close = price(x.get("Close"));
                otc.insert(code);
            }
            if otc.is_empty() {
                lines.push(format!("  櫃買中心的權證收盤行情不是 {date} 的，上櫃權證的清單沒有收盤資料"));
            }
        }
        // 抓不到的說明由抓的地方寫（有錯誤訊息）
        None => {}
    }
    let mut n = 0;
    for x in tpex_close {
        let code = py_strip(&py_str(x.get("SecuritiesCompanyCode"), "")).to_string();
        if py_strip(&py_str(x.get("Date"), "")) != roc || !otc.contains(&code) {
            continue;
        }
        let ask = if x.get("LatesAskPrice").is_some() { x.get("LatesAskPrice") } else { x.get("LatestAskPrice") };
        if let Some(o) = out.get_mut(&code) {
            o.bid = price(x.get("LatestBidPrice"));
            o.ask = price(ask);
        }
        n += 1;
    }
    if !otc.is_empty() && n == 0 {
        lines.push(format!("  上櫃收盤行情沒有 {date} 的上櫃權證買賣價"));
    }
    (out, n > 0)
}

/// 每個標的那天的收盤價（只給「只列出」的權證算價內外）：上市股票、ETF 用證交所每日收盤行情（ALLBUT0999，抓不到是 None），
/// 上櫃股票用櫃買中心的上櫃收盤行情，臺股指數（IX0001）用資料庫的加權指數
pub fn under_close(date: &str, all_tables: Option<&[Value]>, tpex_close: &[Value], taiex: Option<f64>) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    for tb in all_tables.unwrap_or(&[]) {
        let f = fields(tb);
        let (Some(i), Some(k)) = (f.iter().position(|x| x == "證券代號"), f.iter().position(|x| x == "收盤價")) else { continue };
        for r in data(tb) {
            let Some(r) = r.as_array() else { continue };
            if r.len() > i.max(k) {
                if let Some(p) = price(Some(&r[k])) {
                    out.insert(py_strip(&py_str(Some(&r[i]), "")).to_string(), p);
                }
            }
        }
    }
    let roc = roc_str(date);
    for x in tpex_close {
        if py_strip(&py_str(x.get("Date"), "")) == roc {
            if let Some(p) = price(x.get("Close")) {
                out.entry(py_strip(&py_str(x.get("SecuritiesCompanyCode"), "")).to_string()).or_insert(p);
            }
        }
    }
    if let Some(p) = taiex.filter(|p| *p != 0.0 && !p.is_nan()) {
        out.insert("IX0001".into(), p);
    }
    out
}

/// 即時報價的一個數字（「12.35_12.30_」取第一個；「-」、空的是沒有）
fn first(v: Option<&Value>) -> Option<f64> {
    let s = v?.as_str()?;
    if s.is_empty() || s == "-" {
        return None;
    }
    let head = s.split('_').next().unwrap_or("");
    if head.is_empty() || head == "-" {
        return None;
    }
    py_strip(head).parse().ok()
}

/// 證交所即時報價（mis.twse.com.tw）的一檔：最佳一檔買價、賣價、最近成交價、日期、成交張數、最佳一檔的委買、委賣張數
pub fn parse_mis(x: &Value) -> Option<(String, Quote)> {
    let code = x.get("c")?.as_str()?.to_string();
    let volume = match x.get("v") {
        Some(Value::String(s)) if !s.is_empty() && s != "-" => py_strip(s).parse().ok(),
        Some(Value::Number(n)) => n.as_f64(),
        _ => None,
    };
    Some((
        code,
        Quote {
            bid: first(x.get("b")),
            ask: first(x.get("a")),
            last: first(x.get("z")),
            date: x.get("d").and_then(Value::as_str).map(str::to_string),
            volume,
            bid_size: first(x.get("g")),
            ask_size: first(x.get("f")),
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prices() {
        assert_eq!(price(Some(&json!("1,234.5"))), Some(1234.5));
        assert_eq!(price(Some(&json!("--"))), None);
        assert_eq!(price(Some(&json!("0.00"))), None);
        assert_eq!(price(Some(&json!(12.5))), Some(12.5));
        assert_eq!(price(None), None);
        assert_eq!(roc_str("2026-12-14"), "1151214");
    }

    #[test]
    fn mis_quote() {
        let x = json!({"c": "030001", "b": "1.25_1.20_", "a": "1.30_1.35_", "z": "-", "d": "20261214", "v": "120", "g": "50_", "f": "-"});
        let (c, q) = parse_mis(&x).unwrap();
        assert_eq!(c, "030001");
        assert_eq!((q.bid, q.ask, q.last), (Some(1.25), Some(1.3), None));
        assert_eq!((q.volume, q.bid_size, q.ask_size), (Some(120.0), Some(50.0), None));
        assert_eq!(q.date.as_deref(), Some("20261214"));
    }

    #[test]
    fn otc_close_fills_bid_and_ask() {
        let daily = vec![json!({"Date": "1151214", "Code": "70001P", "TradeVol.": "12,000", "Close": "0.85"})];
        let close = vec![json!({"Date": "1151214", "SecuritiesCompanyCode": "70001P", "LatestBidPrice": "0.84", "LatesAskPrice": "0.86"})];
        let mut lines = Vec::new();
        let (off, otc) = official_close("2026-12-14", &[], Some(&daily), &close, &mut lines);
        assert!(otc);
        let o = &off["70001P"];
        assert_eq!((o.volume, o.close, o.bid, o.ask), (Some(12.0), Some(0.85), Some(0.84), Some(0.86)));
    }
}

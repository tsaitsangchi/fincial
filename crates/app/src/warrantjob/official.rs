//! 官方資料（櫃買中心）的解析：上櫃權證的標的代號、每檔的收盤資料、標的的收盤價。抓資料在 fincial-data 的 twse.rs。
//! 上市權證的買賣價沒有授權給程式用的免費來源，用估的（estimate.rs）。

use std::collections::{BTreeMap, HashMap};

use serde_json::Value;

use super::Off;
use super::lists::py_strip;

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

/// 上櫃權證代號 → 標的代號（櫃買中心的權證發行基本資料）
pub fn underlying_codes(tpex_issue: &[Value]) -> HashMap<String, String> {
    let text = |x: &Value, k: &str| x.get(k).and_then(Value::as_str).map(|s| py_strip(s).to_string());
    tpex_issue.iter().filter_map(|x| Some((text(x, "Code")?, text(x, "UnderlyingStockCode")?))).collect()
}

/// 上櫃權證 `date` 那天的收盤資料：成交張數、收盤價（權證收盤行情日報表 `daily`），最後買價、賣價（上櫃收盤行情 `close`）。
/// 兩張表都要是那一天的；不是就說是哪一張
pub fn otc_close(date: &str, daily: &[Value], close: &[Value]) -> Result<BTreeMap<String, Off>, String> {
    let roc = roc_str(date);
    let of = |x: &Value, k: &str| py_strip(&py_str(x.get(k), "")).to_string();
    let mut out: BTreeMap<String, Off> = BTreeMap::new();
    for x in daily.iter().filter(|x| of(x, "Date") == roc) {
        let volume = price(x.get("TradeVol.")).map_or(0.0, |v| v / 1000.0);
        out.insert(of(x, "Code"), Off { volume: Some(volume), close: price(x.get("Close")), ..Off::default() });
    }
    if out.is_empty() {
        return Err(format!("櫃買中心的權證收盤行情不是 {date} 的"));
    }
    let mut n = 0;
    for x in close.iter().filter(|x| of(x, "Date") == roc) {
        let Some(o) = out.get_mut(&of(x, "SecuritiesCompanyCode")) else { continue };
        o.bid = price(x.get("LatestBidPrice"));
        // 公開介面的欄位名字就是這樣拼的
        o.ask = price(x.get("LatesAskPrice").or(x.get("LatestAskPrice")));
        n += 1;
    }
    if n == 0 {
        return Err(format!("上櫃收盤行情沒有 {date} 的權證買賣價"));
    }
    Ok(out)
}

/// 每個標的那天的收盤價（只給「只列出」的權證算價內外）：上市股票、ETF（`listed`），上櫃股票用上櫃收盤行情，
/// 臺股指數（IX0001）用資料庫的加權指數
pub fn under_close(date: &str, listed: HashMap<String, f64>, tpex_close: &[Value], taiex: Option<f64>) -> HashMap<String, f64> {
    let mut out = listed;
    let roc = roc_str(date);
    for x in tpex_close {
        if py_strip(&py_str(x.get("Date"), "")) == roc
            && let Some(p) = price(x.get("Close"))
        {
            out.entry(py_strip(&py_str(x.get("SecuritiesCompanyCode"), "")).to_string()).or_insert(p);
        }
    }
    if let Some(p) = taiex.filter(|p| *p != 0.0 && !p.is_nan()) {
        out.insert("IX0001".into(), p);
    }
    out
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
    fn otc_close_fills_bid_and_ask() {
        let daily = vec![json!({"Date": "1151214", "Code": "70001P", "TradeVol.": "12,000", "Close": "0.85"}), json!({"Date": "1151214", "Code": "70002P", "TradeVol.": "0", "Close": ""})];
        let close = vec![json!({"Date": "1151214", "SecuritiesCompanyCode": "70001P", "LatestBidPrice": "0.84", "LatesAskPrice": "0.86"})];
        let off = otc_close("2026-12-14", &daily, &close).unwrap();
        let o = &off["70001P"];
        assert_eq!((o.volume, o.close, o.bid, o.ask), (Some(12.0), Some(0.85), Some(0.84), Some(0.86)));
        assert_eq!((off["70002P"].volume, off["70002P"].bid), (Some(0.0), None));
        // 不是那一天的整張不用
        assert!(otc_close("2026-12-15", &daily, &close).unwrap_err().contains("權證收盤行情不是"));
        assert!(otc_close("2026-12-14", &daily, &[]).unwrap_err().contains("買賣價"));
    }
}

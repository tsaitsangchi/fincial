//! 權證組合：讀取資料庫旁的 `warrants_top.json`（由 `fincial warrants` 產生，crates/app/src/warrantjob），原樣交給前端顯示。

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::Deserialize;
use serde_json::{Value, json, value::RawValue};

pub const WARRANTS_FILE: &str = "warrants_top.json";
/// 每個標的的全部權證（還在交易的）和不符合條件的原因（`crate::warrantjob::lists` 產生；2026-12-03 起；
/// 2026-12-15 起所有標的都有，選股範圍以外的只列出，`names` 是每個標的的名稱）。
pub const WARRANT_LIST_FILE: &str = "warrants_by_stock.json";

/// 檔案不存在時回傳 `{"top": []}`。
pub fn warrants(path: &Path) -> Result<Value> {
    if !path.exists() {
        return Ok(json!({ "top": [] }));
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))
}

/// 一個標的的全部權證：`{"as_of", "reasons", "rows", "stock_id", "name", "match", "candidates"}`（見 [`WarrantList::find`]）。
/// 檔案還不存在時 `rows` 是 null，找不到時是空陣列。整個檔案有好幾萬檔權證，頁面一次只要一檔，所以只回傳那一檔。
pub fn warrant_list(path: &Path, id: &str) -> Result<Value> {
    Ok(WarrantList::read(path)?.map_or_else(|| json!({ "rows": null }), |l| l.find(id)))
}

/// 讀好的整份權證清單。每個標的的列留著原文，要看哪一檔才展開那一檔：五萬多檔全部展開要 32 MB 記憶體，
/// 留原文只要檔案的大小（約 5 MB；網頁版伺服器把它留著，檔案沒變就不用重讀）。
#[derive(Deserialize)]
pub struct WarrantList {
    #[serde(default)]
    as_of: Value,
    #[serde(default)]
    reasons: Value,
    /// 上櫃權證有沒有買賣價
    #[serde(default)]
    otc_quotes: Value,
    /// 上市權證的成交價、張數是哪一天的（隔天早上才公布）
    #[serde(default)]
    traded_on: Value,
    #[serde(default)]
    names: BTreeMap<String, Value>,
    #[serde(default)]
    stocks: BTreeMap<String, Box<RawValue>>,
}

impl WarrantList {
    /// 檔案不存在時是 None
    pub fn read(path: &Path) -> Result<Option<Self>> {
        if !path.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
        serde_json::from_str(&text).map(Some).with_context(|| format!("{} 格式錯誤", path.display()))
    }

    /// 取出一個標的。
    ///
    /// `q` 可以是標的代號（2330、IX0001）、權證代號（043363，大小寫不拘）、權證名稱，或標的名稱（台積電、宜鼎）：
    /// 權證分頁的「查權證」用這個找（使用者 2026-12-15 要求「重新查詢完整的權証資料」）。找到權證時 `match` 是那檔權證的代號。
    /// 標的名稱先找完全一樣的，再找開頭一樣的、最後找包含的；同一層有好幾個時不猜，`candidates` 列出來（最多 10 個，[代號, 名稱]）。
    pub fn find(&self, q: &str) -> Value {
        let (sid, matched, candidates) = self.underlying(q.trim());
        let rows = sid.as_deref().and_then(|id| self.stocks.get(id)).map_or_else(Vec::new, |r| rows(r));
        let name = sid.as_deref().and_then(|id| self.names.get(id)?.as_str());
        json!({ "as_of": self.as_of, "reasons": self.reasons, "otc_quotes": self.otc_quotes, "traded_on": self.traded_on,
            "rows": rows, "stock_id": sid, "name": name, "match": matched, "candidates": candidates })
    }

    /// 名稱合 `hit` 的權證（和 [`Self::find`] 一樣回答，`match` 是它的代號）；`part` 是名稱裡連在一起的幾個字，先挑出有這幾個字的標的才展開
    pub fn named(&self, part: &str, hit: impl Fn(&str) -> bool) -> Option<Value> {
        let code = self.stocks.values().filter(|r| r.get().contains(part)).find_map(|raw| {
            rows(raw).iter().find(|r| r[1].as_str().is_some_and(&hit)).and_then(|r| Some(r[0].as_str()?.to_string()))
        })?;
        Some(self.find(&code))
    }

    /// (標的代號, 找到的權證代號, 名稱對到好幾個時的候選)
    fn underlying(&self, q: &str) -> (Option<String>, Option<String>, Vec<[String; 2]>) {
        let none = (None, None, Vec::new());
        if q.is_empty() || self.stocks.is_empty() {
            return none;
        }
        let upper = q.to_uppercase();
        for key in [q, upper.as_str()] {
            if self.stocks.contains_key(key) {
                return (Some(key.to_string()), None, Vec::new());
            }
        }
        // 權證代號、權證名稱（每列的第 0、1 欄）：原文裡有這幾個字的標的才展開來看
        let marks = [json!(q).to_string(), json!(upper).to_string()];
        for (sid, raw) in self.stocks.iter().filter(|(_, r)| marks.iter().any(|m| r.get().contains(m.as_str()))) {
            for r in rows(raw) {
                let code = r[0].as_str().unwrap_or("");
                if code.eq_ignore_ascii_case(q) || r[1].as_str() == Some(q) {
                    return (Some(sid.clone()), Some(code.to_string()), Vec::new());
                }
            }
        }
        let key = |n: &str| n.trim().trim_end_matches('*').to_uppercase();
        let want = key(q);
        let tiers: [&dyn Fn(&str) -> bool; 3] = [&|n| n == want, &|n| n.starts_with(&want), &|n| n.contains(&want)];
        for hit in tiers {
            let found: Vec<[String; 2]> = self
                .names
                .iter()
                .filter_map(|(sid, n)| n.as_str().filter(|n| hit(&key(n))).map(|n| [sid.clone(), n.to_string()]))
                .collect();
            match found.len() {
                0 => continue,
                1 => return (Some(found[0][0].clone()), None, Vec::new()),
                _ => return (None, None, found.into_iter().take(10).collect()),
            }
        }
        none
    }
}

/// 展開一個標的的列
fn rows(raw: &RawValue) -> Vec<Value> {
    serde_json::from_str(raw.get()).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_empty() {
        let v = warrants(Path::new("/nonexistent/warrants_top.json")).unwrap();
        assert_eq!(v["top"].as_array().map(Vec::len), Some(0));
    }

    #[test]
    fn list_returns_one_stock() {
        let dir = std::env::temp_dir().join(format!("fincial_warrant_list_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(WARRANT_LIST_FILE);
        std::fs::write(&file, r#"{"as_of": "2026-12-02", "reasons": {"ok": "符合條件"}, "otc_quotes": false, "traded_on": "2026-12-01", "stocks": {"3017": [["043363", "x", 1]], "2330": []}}"#).unwrap();
        let v = warrant_list(&file, "3017").unwrap();
        assert_eq!(v["as_of"], "2026-12-02");
        assert_eq!((&v["otc_quotes"], &v["traded_on"]), (&json!(false), &json!("2026-12-01")));
        assert_eq!(v["rows"][0][0], "043363");
        assert_eq!(v["stock_id"], "3017");
        assert!(v["match"].is_null());
        assert_eq!(warrant_list(&file, "9999").unwrap()["rows"].as_array().map(Vec::len), Some(0));
        assert!(warrant_list(&dir.join("none.json"), "3017").unwrap()["rows"].is_null());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn list_finds_by_warrant_code_or_name() {
        let v = json!({
            "as_of": "2026-12-14",
            "names": {"2330": "台積電", "5289": "宜鼎", "IX0001": "臺股指數", "3661": "世芯-KY", "3665": "貿聯-KY"},
            "stocks": {
                "2330": [["047080", "台積電中信6C購02", 1]],
                "5289": [["73290U", "宜鼎群益62售01", 0]],
                "IX0001": [["03001P", "臺指凱基63售01", 0]],
                "3661": [], "3665": []
            }
        });
        let v: WarrantList = serde_json::from_str(&v.to_string()).unwrap();
        // 標的代號（大小寫不拘）
        assert_eq!(v.find("ix0001")["stock_id"], "IX0001");
        // 權證代號：大小寫不拘，回傳那檔權證的標的
        let r = v.find("73290u");
        assert_eq!((r["stock_id"].as_str(), r["match"].as_str()), (Some("5289"), Some("73290U")));
        assert_eq!(r["name"], "宜鼎");
        // 權證名稱
        assert_eq!(v.find("台積電中信6C購02")["match"], "047080");
        assert_eq!(v.named("信6C購02", |n| "台積電中信6C購02 可以買嗎".contains(n)).unwrap()["match"], "047080");
        assert!(v.named("信6C購02", |n| n == "別檔中信6C購02").is_none());
        // 標的名稱：完全一樣、開頭一樣（世芯 → 世芯-KY）
        assert_eq!(v.find("台積電")["stock_id"], "2330");
        assert_eq!(v.find("世芯")["stock_id"], "3661");
        // 好幾個都對得到（-KY）時不猜，列出候選
        let r = v.find("-KY");
        assert!(r["stock_id"].is_null());
        assert_eq!(r["candidates"].as_array().map(Vec::len), Some(2));
        // 找不到
        let r = v.find("不存在的");
        assert!(r["stock_id"].is_null() && r["rows"].as_array().is_some_and(Vec::is_empty));
        assert!(v.find(" ")["stock_id"].is_null());
    }
}

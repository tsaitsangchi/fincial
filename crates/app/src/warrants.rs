//! 權證組合：讀取資料庫旁的 `warrants_top.json`（由 `ml/warrants.py` 產生），原樣交給前端顯示。

use std::path::Path;

use anyhow::{Context, Result};

pub const WARRANTS_FILE: &str = "warrants_top.json";
/// 每檔股票的全部權證（還在交易的）和不符合條件的原因（`ml/warrants.py` 產生；2026-12-03 起）。
pub const WARRANT_LIST_FILE: &str = "warrants_by_stock.json";

/// 檔案不存在時回傳 `{"top": []}`。
pub fn warrants(path: &Path) -> Result<serde_json::Value> {
    if !path.exists() {
        return Ok(serde_json::json!({ "top": [] }));
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))
}

/// 一檔股票的全部權證：`{"as_of", "reasons", "rows"}`。檔案還不存在時 `rows` 是 null，沒有這檔股票時是空陣列。
/// 整個檔案有上萬檔權證，頁面一次只要一檔，所以只回傳那一檔。
pub fn warrant_list(path: &Path, id: &str) -> Result<serde_json::Value> {
    if !path.exists() {
        return Ok(serde_json::json!({ "rows": null }));
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    let v: serde_json::Value = serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))?;
    Ok(warrant_list_in(&v, id))
}

/// 從已經讀好的整份權證清單取出一檔（網頁版伺服器把整份留在記憶體裡，不用每次重讀 2MB 的檔案）。
pub fn warrant_list_in(v: &serde_json::Value, id: &str) -> serde_json::Value {
    let rows = v.get("stocks").and_then(|s| s.get(id)).cloned().unwrap_or_else(|| serde_json::json!([]));
    // otc_quotes：上櫃權證有沒有另外查買賣價（ml/warrants.py；2026-12-14 以前的檔案沒有這一項）
    serde_json::json!({ "as_of": v.get("as_of").cloned(), "reasons": v.get("reasons").cloned(), "otc_quotes": v.get("otc_quotes").cloned(), "rows": rows })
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
        std::fs::write(&file, r#"{"as_of": "2026-12-02", "reasons": {"ok": "符合條件"}, "otc_quotes": false, "stocks": {"3017": [["043363", "x", 1]], "2330": []}}"#).unwrap();
        let v = warrant_list(&file, "3017").unwrap();
        assert_eq!(v["as_of"], "2026-12-02");
        assert_eq!(v["otc_quotes"], false);
        assert_eq!(v["rows"][0][0], "043363");
        assert_eq!(warrant_list(&file, "9999").unwrap()["rows"].as_array().map(Vec::len), Some(0));
        assert!(warrant_list(&dir.join("none.json"), "3017").unwrap()["rows"].is_null());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

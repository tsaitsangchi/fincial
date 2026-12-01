//! 權證組合：讀取資料庫旁的 `warrants_top.json`（由 `ml/warrants.py` 產生），原樣交給前端顯示。

use std::path::Path;

use anyhow::{Context, Result};

pub const WARRANTS_FILE: &str = "warrants_top.json";

/// 檔案不存在時回傳 `{"top": []}`。
pub fn warrants(path: &Path) -> Result<serde_json::Value> {
    if !path.exists() {
        return Ok(serde_json::json!({ "top": [] }));
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_empty() {
        let v = warrants(Path::new("/nonexistent/warrants_top.json")).unwrap();
        assert_eq!(v["top"].as_array().map(Vec::len), Some(0));
    }
}

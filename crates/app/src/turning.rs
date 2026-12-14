//! 拐點燈號：讀取資料庫旁的 `turning_points.json`（由 `ml/turning_points.py` 產生），原樣交給前端顯示。

use std::path::Path;

use anyhow::{Context, Result};

pub const TURNING_FILE: &str = "turning_points.json";
/// 個股拐點燈號與名單（由 `fincial stock-turning` 產生，crates/app/src/stockturn；Python 備案 `ml/stock_turning.py`）
pub const STOCK_TURNING_FILE: &str = "stock_turning.json";
/// 實際結果檢討（由 `ml/live_review.py` 產生；docs/preregistration/live_review.md）
pub const LIVE_REVIEW_FILE: &str = "live_review.json";
/// 比較圖：每檔股票現在的線圖、過去最像的線圖與未來 30 個交易日的模擬走勢
/// （由 `ml/stock_turning.py` 產生；docs/preregistration/chart_compare.md）
pub const CHART_COMPARE_FILE: &str = "chart_compare.json";

/// 檔案不存在時回傳 `{}`。
pub fn turning(path: &Path) -> Result<serde_json::Value> {
    if !path.exists() {
        return Ok(serde_json::json!({}));
    }
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?;
    serde_json::from_str(&text).with_context(|| format!("{} 格式錯誤", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_file_is_empty_object() {
        let v = turning(Path::new("/nonexistent/turning_points.json")).unwrap();
        assert!(v.as_object().is_some_and(serde_json::Map::is_empty));
    }
}

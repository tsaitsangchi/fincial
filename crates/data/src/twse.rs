//! 證交所、櫃買中心的公開資料（免費、不用帳號）：權證基本資料、每日收盤行情、櫃買中心的權證資料和上櫃收盤行情、
//! 證交所即時報價。權證組合（`fincial warrants`，crates/app/src/warrantjob）用；這裡只負責抓，解析在 app。
//! 和 ml/warrants.py 的 get_json 相同：每次最多試 3 次，間隔 5 秒。

use std::time::Duration;

use serde_json::Value;

use crate::official::Page;

/// 權證基本資料：上市（證交所）與上櫃（櫃買中心），欄位相同
pub const BASIC_TSE: &str = "https://openapi.twse.com.tw/v1/opendata/t187ap37_L";
pub const BASIC_OTC: &str = "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap37_O";
/// 證交所即時報價（最佳一檔買價／賣價；每次最多 50 檔）
const MIS: &str = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?json=1&delay=0&ex_ch=";
/// 證交所每日收盤行情：0999 認購權證、0999P 認售權證、ALLBUT0999 全部（不含權證）
const MI_INDEX: &str = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX";
/// 上櫃權證發行基本資料（標的代號）
pub const TPEX_ISSUE: &str = "https://www.tpex.org.tw/openapi/v1/tpex_warrant_issue";
/// 上櫃權證收盤行情（授權給政府資料開放平臺的 CSV）：成交量、收市價；最後買價、賣價在上櫃收盤行情（[`crate::official::url`]）
pub const TPEX_WARRANTS: &str = "https://www.tpex.org.tw/web/extend/warrant/dailyQ/wntQuts_result.php?l=zh-tw&t=D&o=data";
/// 證交所開休市日期（一年一份；休市日 `fincial market-calendar` 用）
const HOLIDAY: &str = "https://openapi.twse.com.tw/v1/holidaySchedule/holidaySchedule";

pub struct Twse {
    client: reqwest::Client,
}

impl Twse {
    pub fn new() -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .user_agent(crate::UA)
            .connect_timeout(Duration::from_secs(30))
            .build()
            .map_err(|e| format!("無法建立連線：{e}"))?;
        Ok(Twse { client })
    }

    async fn once(&self, url: &str, timeout: Duration) -> Result<Value, String> {
        let resp = self.client.get(url).timeout(timeout).send().await.map_err(|e| e.to_string())?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("回應 {status}"));
        }
        resp.json().await.map_err(|e| format!("格式看不懂：{e}"))
    }

    /// 抓一個 JSON：最多試 3 次，間隔 5 秒
    pub async fn get_json(&self, url: &str, timeout_secs: u64) -> Result<Value, String> {
        let mut last = String::new();
        for attempt in 0..3 {
            match self.once(url, Duration::from_secs(timeout_secs)).await {
                Ok(v) => return Ok(v),
                Err(e) => last = e,
            }
            if attempt < 2 {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }
        let host = url.split('/').nth(2).unwrap_or(url);
        Err(format!("{host}：{last}"))
    }

    /// 抓一張公開的表格（CSV，UTF-8）和它的檔名：最多試 3 次，間隔 5 秒
    pub async fn get_page(&self, url: &str, timeout_secs: u64) -> Result<Page, String> {
        let mut last = String::new();
        for attempt in 0..3 {
            match self.page(url, Duration::from_secs(timeout_secs)).await {
                Ok(v) => return Ok(v),
                Err(e) => last = e,
            }
            if attempt < 2 {
                tokio::time::sleep(Duration::from_secs(5)).await;
            }
        }
        let host = url.split('/').nth(2).unwrap_or(url);
        Err(format!("{host}：{last}"))
    }

    async fn page(&self, url: &str, timeout: Duration) -> Result<Page, String> {
        let resp = self.client.get(url).timeout(timeout).send().await.map_err(|e| e.to_string())?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("回應 {status}"));
        }
        // 「attachment; filename="MI_MARGN_ALL_20261224.csv"」
        let head = resp.headers().get(reqwest::header::CONTENT_DISPOSITION).map(|v| String::from_utf8_lossy(v.as_bytes()).into_owned()).unwrap_or_default();
        let file = head.split("filename=").nth(1).unwrap_or_default().split(';').next().unwrap_or_default().trim().trim_matches('"').to_string();
        let body = resp.bytes().await.map_err(|_| "抓到一半中斷".to_string())?;
        Ok(Page { file, body: String::from_utf8(body.to_vec()).map_err(|_| "不是 UTF-8".to_string())? })
    }

    /// JSON 清單（不是清單的當成抓不到）
    pub async fn get_list(&self, url: &str, timeout_secs: u64) -> Result<Vec<Value>, String> {
        match self.get_json(url, timeout_secs).await? {
            Value::Array(v) => Ok(v),
            _ => Err(format!("{url} 回應的不是清單")),
        }
    }

    /// 證交所的開（休）市日期（公開介面，只有最新公布的那一年）
    pub async fn holiday_schedule(&self) -> Result<Vec<Value>, String> {
        self.get_list(HOLIDAY, 30).await
    }

    /// 證交所每日收盤行情（date：YYYY-MM-DD；kind：0999、0999P、ALLBUT0999）
    pub async fn mi_index(&self, date: &str, kind: &str, timeout_secs: u64) -> Result<Value, String> {
        let url = format!("{MI_INDEX}?date={}&type={kind}&response=json", date.replace('-', ""));
        self.get_json(&url, timeout_secs).await
    }

    /// 即時報價：channels 是「tse_2330.tw」這樣的代號（最多 50 個）；回傳 msgArray
    pub async fn mis(&self, channels: &[String]) -> Result<Vec<Value>, String> {
        let url = format!("{MIS}{}", channels.join("|"));
        let v = self.get_json(&url, 30).await?;
        Ok(v.get("msgArray").and_then(Value::as_array).cloned().unwrap_or_default())
    }
}

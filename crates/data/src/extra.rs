//! 抓「可能讓個股預測更準」的免費官方資料（每晚一次）：期交所、證交所、櫃買中心、集保結算所。只讀給程式用的公開介面，
//! 和授權給政府資料開放平臺（data.gov.tw）的檔——網站上其他的網頁，使用條款不准用程式下載。
//! 只負責抓；認內容和存檔在 `fincial_app::extra`。不用帳號，不送出任何資料。
//!
//! 期交所的網頁從 2026-12-25 起多了「確認你是真人」的關卡，程式不該繞過；改讀它給程式用的公開介面
//! （openapi.taifex.com.tw）：同樣的行情，只給最新一天，所以每晚收一份、自己累積（[`SNAPS`]）。

use std::time::Duration;

const TIMEOUT: Duration = Duration::from_secs(120);
/// 同一個網站兩次請求至少隔這麼久
pub const GAP: Duration = Duration::from_secs(5);
/// 公開介面的小表，同一個網站兩次請求隔多久（一次只問一個）
pub const SNAP_GAP: Duration = Duration::from_millis(2300);

/// 一個請求
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub url: String,
}

fn get(url: String) -> Request {
    Request { url }
}

/// 注意股：上市、上櫃當天公布的（授權給政府資料開放平臺的 CSV，只有最新一天）
pub fn notices() -> [Request; 2] {
    ["https://www.twse.com.tw/announcement/notice?response=open_data", "https://www.tpex.org.tw/www/zh-tw/bulletin/attention?response=data"].map(|u| get(u.into()))
}

/// 處置股：上市、上櫃最近公布的（授權給政府資料開放平臺的 CSV）
pub fn dispositions() -> [Request; 2] {
    [
        "https://www.twse.com.tw/announcement/punish?response=open_data",
        "https://www.tpex.org.tw/web/bulletin/disposal_information/disposal_information_result.php?l=zh-tw&o=data",
    ]
    .map(|u| get(u.into()))
}

/// 集保戶股權分散表：只有最新一週（CSV）
pub fn holders() -> Request {
    get("https://opendata.tdcc.com.tw/getOD.ashx?id=1-5".into())
}

/// 期交所當天的行情（[`SNAPS`] 裡的名字）：期貨、期貨大額交易人、選擇權
pub const FUTURES_DAY: &str = "期貨每日行情";
pub const LARGE_DAY: &str = "期貨大額交易人部位";
pub const OPTIONS_DAY: &str = "選擇權每日行情";
/// 每一檔上市權證前一天的成交金額、張數（隔天早上 5 點半左右公布，只留一天；前一天沒有開盤的是空的）
pub const WARRANTS_DAY: &str = "上市權證每日成交";

/// 集保結算所：表是 CSV，沒有給程式看的目錄
pub const DEPOSITORY: &str = "集保";

/// 官方開放資料裡只有最新一天（一週）、對個股可能有用的表：（哪個網站, 名字, 網址）。官方不給歷史，每晚收一份自己累積
pub const SNAPS: [(&str, &str, &str); 35] = [
    ("證交所", "上市：董監事持股和設質", "https://openapi.twse.com.tw/v1/opendata/t187ap11_L"),
    ("證交所", "上市：內部人申報要賣", "https://openapi.twse.com.tw/v1/opendata/t187ap12_L"),
    ("證交所", "上市：內部人申報後沒賣", "https://openapi.twse.com.tw/v1/opendata/t187ap13_L"),
    ("證交所", "上市：董監事設質比例", "https://openapi.twse.com.tw/v1/opendata/t187ap09_L"),
    ("證交所", "上市：持股逾一成的大股東", "https://openapi.twse.com.tw/v1/opendata/t187ap02_L"),
    ("證交所", "上市：股東會", "https://openapi.twse.com.tw/v1/opendata/t187ap38_L"),
    ("證交所", "上市：財測達成情形", "https://openapi.twse.com.tw/v1/opendata/t187ap15_L"),
    ("證交所", "上市：停資停券預告", "https://openapi.twse.com.tw/v1/exchangeReport/BFI84U"),
    ("證交所", "上市上櫃：當天可以借券賣出的股數", "https://openapi.twse.com.tw/v1/SBL/TWT96U"),
    ("證交所", "定期定額人數前 20 名", "https://openapi.twse.com.tw/v1/ETFReport/ETFRank"),
    ("證交所", WARRANTS_DAY, "https://openapi.twse.com.tw/v1/opendata/t187ap42_L"),
    ("證交所", "上市：注意次數快到處置的", "https://openapi.twse.com.tw/v1/announcement/notetrans"),
    ("櫃買中心", "上櫃：董監事持股和設質", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap11_O"),
    ("櫃買中心", "上櫃：內部人申報要賣", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap12_O"),
    ("櫃買中心", "上櫃：內部人申報後沒賣", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap13_O"),
    ("櫃買中心", "上櫃：董監事設質比例", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap09_O"),
    ("櫃買中心", "上櫃：持股逾一成的大股東", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap02_O"),
    ("櫃買中心", "上櫃：暫停融券預告", "https://www.tpex.org.tw/openapi/v1/tpex_margin_trading_term"),
    ("櫃買中心", "上櫃：注意次數快到處置的", "https://www.tpex.org.tw/openapi/v1/tpex_trading_warning_note"),
    ("櫃買中心", "上櫃：漲跌停還有多少買不到賣不掉", "https://www.tpex.org.tw/openapi/v1/tpex_ceil_non_trading"),
    ("櫃買中心", "上櫃：當沖券差借券費率", "https://www.tpex.org.tw/openapi/v1/tpex_intraday_fee"),
    ("櫃買中心", "上櫃：融券標借", "https://www.tpex.org.tw/openapi/v1/tpex_margin_trading_lend"),
    ("櫃買中心", "上櫃：融券和借券賣出的量", "https://www.tpex.org.tw/openapi/v1/tpex_short_sell"),
    ("櫃買中心", "上櫃：暫緩收盤", "https://www.tpex.org.tw/openapi/v1/tpex_delayed_stock_close"),
    ("櫃買中心", "可轉債買賣（各券商）", "https://www.tpex.org.tw/openapi/v1/bond_cb_daily"),
    ("期交所", "選擇權 Delta（每個履約價）", "https://openapi.taifex.com.tw/v1/DailyOptionsDelta"),
    ("期交所", "選擇權大額交易人", "https://openapi.taifex.com.tw/v1/OpenInterestOfLargeTradersOptions"),
    ("期交所", "個股選擇權未平倉", "https://openapi.taifex.com.tw/v1/va02"),
    ("期交所", FUTURES_DAY, "https://openapi.taifex.com.tw/v1/DailyMarketReportFut"),
    ("期交所", LARGE_DAY, "https://openapi.taifex.com.tw/v1/OpenInterestOfLargeTradersFutures"),
    ("期交所", OPTIONS_DAY, "https://openapi.taifex.com.tw/v1/DailyMarketReportOpt"),
    (DEPOSITORY, "集保：股票拿去設質的股數（每週）", "https://opendata.tdcc.com.tw/getOD.ashx?id=2-29"),
    (DEPOSITORY, "集保：董監事強制集保的股數", "https://opendata.tdcc.com.tw/getOD.ashx?id=1-4"),
    (DEPOSITORY, "集保：私募的股數", "https://opendata.tdcc.com.tw/getOD.ashx?id=1-9"),
    (DEPOSITORY, "集保：可轉債的轉換價格", "https://opendata.tdcc.com.tw/getOD.ashx?id=1-13"),
];

/// 官方開放資料的目錄，每週看一次有沒有新的：（哪個網站, 目錄的網址, 表的網址開頭）；FinMind 的目錄只有資料名稱
pub const CATALOGS: [(&str, &str, &str); 4] = [
    ("證交所", "https://openapi.twse.com.tw/v1/swagger.json", "https://openapi.twse.com.tw/v1"),
    ("櫃買中心", "https://www.tpex.org.tw/openapi/swagger.json", "https://www.tpex.org.tw/openapi/v1"),
    ("期交所", "https://openapi.taifex.com.tw/swagger.json", "https://openapi.taifex.com.tw/v1"),
    ("FinMind", "https://api.finmindtrade.com/openapi.json", ""),
];

pub fn snap(url: &str) -> Request {
    get(url.into())
}

pub struct Client(reqwest::Client);

impl Client {
    pub fn new() -> Result<Self, String> {
        let c = reqwest::Client::builder().user_agent(crate::UA).connect_timeout(Duration::from_secs(30)).timeout(TIMEOUT).build().map_err(|e| format!("無法建立連線：{e}"))?;
        Ok(Self(c))
    }

    async fn once(&self, r: &Request) -> Result<Vec<u8>, String> {
        let resp = self.0.get(&r.url).send().await.map_err(|e| if e.is_timeout() { "太久沒有回應".to_string() } else { "連不上".to_string() })?;
        if !resp.status().is_success() {
            return Err(format!("回應 {}", resp.status()));
        }
        Ok(resp.bytes().await.map_err(|_| "抓到一半中斷".to_string())?.to_vec())
    }

    /// 抓一個小表（當天可能只有一兩筆）：沒抓到再試一次
    pub async fn small(&self, r: &Request) -> Result<Vec<u8>, String> {
        match self.once(r).await {
            Ok(v) => Ok(v),
            Err(_) => {
                tokio::time::sleep(GAP).await;
                self.once(r).await
            }
        }
    }

    /// 抓一個；沒抓到隔一下再試，最多三次
    pub async fn fetch(&self, r: &Request) -> Result<Vec<u8>, String> {
        let mut last = String::new();
        for k in 0..3 {
            if k > 0 {
                tokio::time::sleep(GAP * 2 * k).await;
            }
            match self.once(r).await {
                Ok(v) if v.len() > 100 => return Ok(v),
                Ok(_) => last = "網站回了空的內容".into(),
                Err(e) => last = e,
            }
        }
        Err(last)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 只讀公開介面和授權給政府資料開放平臺的檔；期交所的網頁有真人檢查，也不從那裡抓
    #[test]
    fn only_open_data_is_read() {
        let open = |u: &str| {
            ["https://openapi.twse.com.tw/", "https://www.tpex.org.tw/openapi/", "https://openapi.taifex.com.tw/", "https://opendata.tdcc.com.tw/"].iter().any(|h| u.starts_with(h))
                || (u.starts_with("https://www.twse.com.tw/") && u.ends_with("?response=open_data"))
                || (u.starts_with("https://www.tpex.org.tw/") && (u.ends_with("?response=data") || u.ends_with("&o=data")))
        };
        for r in notices().into_iter().chain(dispositions()).chain([holders()]).chain(SNAPS.iter().map(|s| snap(s.2))) {
            assert!(open(&r.url), "{}", r.url);
        }
        assert!(CATALOGS.iter().all(|c| c.2.is_empty() || (open(c.1) && open(&format!("{}/x", c.2)) && c.1.starts_with("https://"))));
        let tdcc = |s: &(&str, &str, &str)| s.0 == DEPOSITORY && s.2.starts_with("https://opendata.tdcc.com.tw/getOD.ashx?id=");
        assert!(SNAPS.iter().all(|s| tdcc(s) || CATALOGS.iter().any(|c| c.0 == s.0 && s.2.starts_with(c.2))), "除了集保，每張表的網站都有目錄可以看");
        assert!([FUTURES_DAY, LARGE_DAY, OPTIONS_DAY, WARRANTS_DAY].iter().all(|n| SNAPS.iter().any(|s| s.1 == *n)));
        assert!(SNAPS.iter().enumerate().all(|(k, s)| (tdcc(s) || !s.2.contains('?')) && SNAPS[..k].iter().all(|t| t.1 != s.1 && t.2 != s.2)));
    }
}

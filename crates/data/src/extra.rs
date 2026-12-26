//! 抓「可能讓個股預測更準」的免費官方資料（每晚一次，十幾個請求）：期交所、證交所、櫃買中心、公開資訊觀測站、集保結算所。
//! 只負責抓；認內容和存檔在 `fincial_app::extra`。不用帳號，送出去的只有日期。
//!
//! 期交所的網頁從 2026-12-25 起多了「確認你是真人」的關卡，程式不該繞過；改讀它給程式用的公開介面
//! （openapi.taifex.com.tw）：同樣的行情，只給最新一天，所以每晚收一份、自己累積（[`SNAPS`]）。

use std::time::Duration;

use chrono::{Datelike, NaiveDate};

const UA: &str = "fincial/0.1";
const TIMEOUT: Duration = Duration::from_secs(120);
/// 同一個網站兩次請求至少隔這麼久
pub const GAP: Duration = Duration::from_secs(5);
/// 補歷史時同一個網站兩次請求開始的時間隔多久（一次只問一個）
pub const HISTORY_GAP: Duration = Duration::from_millis(2300);
/// 一次最多問幾天
pub const MAX_DAYS: u64 = 28;

/// 一個請求：網址，和要送出的表單（沒有就是一般的讀取）
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Request {
    pub url: String,
    pub form: Option<String>,
}

fn get(url: String) -> Request {
    Request { url, form: None }
}

fn slash(d: NaiveDate) -> String {
    d.format("%Y/%m/%d").to_string()
}

fn roc(d: NaiveDate) -> String {
    format!("{}{:02}{:02}", d.year() - 1911, d.month(), d.day())
}

/// 注意股：上市、上櫃（JSON）
pub fn notices(from: NaiveDate, to: NaiveDate) -> [Request; 2] {
    [
        get(format!("https://www.twse.com.tw/rwd/zh/announcement/notice?startDate={}&endDate={}&response=json", from.format("%Y%m%d"), to.format("%Y%m%d"))),
        get(format!("https://www.tpex.org.tw/www/zh-tw/bulletin/attention?startDate={}&endDate={}&response=json", slash(from), slash(to))),
    ]
}

/// 處置股：上市、上櫃（JSON）
pub fn dispositions(from: NaiveDate, to: NaiveDate) -> [Request; 2] {
    [
        get(format!("https://www.twse.com.tw/rwd/zh/announcement/punish?startDate={}&endDate={}&response=json", from.format("%Y%m%d"), to.format("%Y%m%d"))),
        get(format!("https://www.tpex.org.tw/www/zh-tw/bulletin/disposal?startDate={}&endDate={}&response=json", slash(from), slash(to))),
    ]
}

/// 庫藏股：董事會決議日在這段日子裡的，上市、上櫃（HTML）
pub fn buybacks(from: NaiveDate, to: NaiveDate) -> [Request; 2] {
    ["sii", "otc"].map(|t| Request {
        url: "https://mopsov.twse.com.tw/mops/web/ajax_t35sc09".into(),
        form: Some(format!("encodeURIComponent=1&step=1&firstin=1&off=1&TYPEK={t}&d1={}&d2={}&RD=1", roc(from), roc(to))),
    })
}

/// 集保戶股權分散表：只有最新一週（CSV）
pub fn holders() -> Request {
    get("https://opendata.tdcc.com.tw/getOD.ashx?id=1-5".into())
}

/// 證交所盤中：大盤和各產業指數、全市場的委託和成交（每 5 秒一列的 JSON，2005 年起）
pub fn intraday(d: NaiveDate) -> [Request; 2] {
    ["TAIEX/MI_5MINS_INDEX", "afterTrading/MI_5MINS"].map(|p| get(format!("https://www.twse.com.tw/rwd/zh/{p}?date={}&response=json", d.format("%Y%m%d"))))
}

/// 期交所當天的行情（[`SNAPS`] 裡的名字）：期貨、期貨大額交易人、選擇權
pub const FUTURES_DAY: &str = "期貨每日行情";
pub const LARGE_DAY: &str = "期貨大額交易人部位";
pub const OPTIONS_DAY: &str = "選擇權每日行情";

/// 官方開放資料裡只有最新一天、對個股可能有用的表：（哪個網站, 名字, 網址）。官方不給歷史，每晚收一份自己累積
pub const SNAPS: [(&str, &str, &str); 30] = [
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
];

pub fn snap(url: &str) -> Request {
    get(url.into())
}

pub struct Client(reqwest::Client);

impl Client {
    pub fn new() -> Result<Self, String> {
        let c = reqwest::Client::builder().user_agent(UA).connect_timeout(Duration::from_secs(30)).timeout(TIMEOUT).build().map_err(|e| format!("無法建立連線：{e}"))?;
        Ok(Self(c))
    }

    async fn once(&self, r: &Request) -> Result<Vec<u8>, String> {
        let q = match &r.form {
            Some(f) => self.0.post(&r.url).header(reqwest::header::CONTENT_TYPE, "application/x-www-form-urlencoded").body(f.clone()),
            None => self.0.get(&r.url),
        };
        let resp = q.send().await.map_err(|e| if e.is_timeout() { "太久沒有回應".to_string() } else { "連不上".to_string() })?;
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

    #[test]
    fn requests_carry_only_the_dates() {
        let (a, b): (NaiveDate, NaiveDate) = ("2026-12-01".parse().unwrap(), "2026-12-24".parse().unwrap());
        assert_eq!(notices(a, b)[0].url, "https://www.twse.com.tw/rwd/zh/announcement/notice?startDate=20261201&endDate=20261224&response=json");
        assert_eq!(buybacks(a, b)[1].form.as_deref(), Some("encodeURIComponent=1&step=1&firstin=1&off=1&TYPEK=otc&d1=1151201&d2=1151224&RD=1"));
        assert!(holders().url.starts_with("https://"));
        // 期交所只讀公開介面；網頁有真人檢查，不從那裡抓
        assert!(SNAPS.iter().filter(|s| s.0 == "期交所").all(|s| s.2.starts_with("https://openapi.taifex.com.tw/")));
        assert!([FUTURES_DAY, LARGE_DAY, OPTIONS_DAY].iter().all(|n| SNAPS.iter().any(|s| s.1 == *n)));
        assert!(SNAPS.iter().all(|s| s.2.starts_with("https://") && !s.2.contains('?')) && SNAPS.iter().enumerate().all(|(k, s)| SNAPS[..k].iter().all(|t| t.1 != s.1 && t.2 != s.2)));
        assert_eq!(intraday(b)[0].url, "https://www.twse.com.tw/rwd/zh/TAIEX/MI_5MINS_INDEX?date=20261224&response=json");
    }
}

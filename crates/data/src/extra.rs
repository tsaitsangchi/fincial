//! 抓「可能讓個股預測更準」的免費官方資料（每晚一次，十幾個請求）：期交所、證交所、櫃買中心、公開資訊觀測站、集保結算所。
//! 只負責抓；認內容和存檔在 `fincial_app::extra`。不用帳號，送出去的只有日期。

use std::time::Duration;

use chrono::{Datelike, NaiveDate};

const UA: &str = "fincial/0.1";
const TIMEOUT: Duration = Duration::from_secs(120);
/// 同一個網站兩次請求至少隔這麼久
pub const GAP: Duration = Duration::from_secs(5);
/// 一次最多問幾天（期交所一次只給一個月）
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

/// 期貨每日行情（全部契約，CSV）
pub fn futures(from: NaiveDate, to: NaiveDate) -> Request {
    Request {
        url: "https://www.taifex.com.tw/cht/3/futDataDown".into(),
        form: Some(format!("down_type=1&commodity_id=specialid&commodity_id2=all&queryStartDate={}&queryEndDate={}", slash(from), slash(to))),
    }
}

/// 期貨大額交易人未沖銷部位（CSV）
pub fn large_traders(from: NaiveDate, to: NaiveDate) -> Request {
    Request { url: "https://www.taifex.com.tw/cht/3/dlLargeTraderFutDown".into(), form: Some(format!("queryStartDate={}&queryEndDate={}", slash(from), slash(to))) }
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
        assert_eq!(futures(a, b).form.unwrap(), "down_type=1&commodity_id=specialid&commodity_id2=all&queryStartDate=2026/12/01&queryEndDate=2026/12/24");
        assert_eq!(notices(a, b)[0].url, "https://www.twse.com.tw/rwd/zh/announcement/notice?startDate=20261201&endDate=20261224&response=json");
        assert_eq!(buybacks(a, b)[1].form.as_deref(), Some("encodeURIComponent=1&step=1&firstin=1&off=1&TYPEK=otc&d1=1151201&d2=1151224&RD=1"));
        assert!([futures(a, b), large_traders(a, b), holders()].iter().all(|r| r.url.starts_with("https://")));
    }
}

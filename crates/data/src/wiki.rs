//! 讀維基百科（官方的 MediaWiki 介面，免費、不用帳號）：分類裡有哪些條目、開頭一段和別名、全文。
//!
//! 維基媒體 2026 年起的規定：沒有附聯絡方式的程式一分鐘最多 10 次
//! （<https://www.mediawiki.org/wiki/Wikimedia_APIs/Rate_limits>）。這裡不送任何個人資料，所以一次只發一個請求、
//! 每 [`GAP`] 秒一次；網站說忙（429、503）就照它說的時間等。
//! 內容授權是 CC BY-SA 4.0，存檔和顯示時都要寫出處。

use std::time::Duration;

use serde_json::Value;
use tokio::time::Instant;

/// 送給維基百科的 User-Agent（不放任何個人資料）
pub const UA: &str = concat!("fincial/", env!("CARGO_PKG_VERSION"), " (personal library reader)");
/// 兩次請求至少隔這麼久（一分鐘不到 10 次）
const GAP: Duration = Duration::from_millis(6500);
const TIMEOUT: Duration = Duration::from_secs(60);
/// 一次最多問幾個條目的開頭（介面的上限）
pub const INTROS: usize = 20;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    pub fn code(self) -> &'static str {
        match self {
            Lang::Zh => "zh",
            Lang::En => "en",
        }
    }

    fn other(self) -> &'static str {
        match self {
            Lang::Zh => "en",
            Lang::En => "zh",
        }
    }
}

/// 一個條目的基本資料
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Intro {
    pub id: i64,
    pub title: String,
    /// 台灣的顯示標題（中文條目；和 `title` 一樣就是一樣）
    pub shown: String,
    pub url: String,
    /// 開頭一段的文字
    pub lead: String,
    /// 會轉到這個條目的其他名稱（同義詞、簡稱、別的寫法）
    pub redirects: Vec<String>,
    /// 另一種語言的條目名稱（中文 ↔ 英文）
    pub other: String,
}

pub struct Wiki {
    client: reqwest::Client,
    next: Instant,
    /// 發了幾次請求
    pub requests: usize,
}

impl Wiki {
    pub fn new() -> Result<Self, String> {
        let client = reqwest::Client::builder()
            .user_agent(UA)
            .connect_timeout(Duration::from_secs(15))
            .timeout(TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .map_err(|e| format!("無法建立連線：{e}"))?;
        Ok(Self { client, next: Instant::now(), requests: 0 })
    }

    async fn ask(&mut self, lang: Lang, params: &[(&str, &str)]) -> Result<Value, String> {
        let url = format!("https://{}.wikipedia.org/w/api.php", lang.code());
        let mut why = String::new();
        for _ in 0..6 {
            tokio::time::sleep_until(self.next).await;
            self.next = Instant::now() + GAP;
            self.requests += 1;
            let base = [("action", "query"), ("format", "json"), ("formatversion", "2"), ("maxlag", "5")];
            let r = match self.client.get(&url).query(&base).query(params).send().await {
                Ok(r) => r,
                Err(e) => {
                    why = if e.is_timeout() { "太久沒有回應".into() } else { "連不上維基百科".into() };
                    self.next = Instant::now() + Duration::from_secs(20);
                    continue;
                }
            };
            let status = r.status().as_u16();
            let wait = r.headers().get("retry-after").and_then(|v| v.to_str().ok()?.parse::<u64>().ok());
            if status == 429 || status == 503 {
                why = format!("維基百科請我們慢一點（{status}）");
                self.next = Instant::now() + Duration::from_secs(wait.unwrap_or(60).clamp(5, 600) + 2);
                continue;
            }
            if status != 200 {
                return Err(format!("維基百科回應 {status}"));
            }
            let v: Value = r.json().await.map_err(|_| "維基百科回的內容看不懂".to_string())?;
            if v["error"]["code"] == "maxlag" {
                why = "維基百科正在忙".into();
                self.next = Instant::now() + Duration::from_secs(wait.unwrap_or(10).clamp(5, 600));
                continue;
            }
            if let Some(e) = v["error"]["info"].as_str() {
                return Err(format!("維基百科說：{e}"));
            }
            return Ok(v);
        }
        Err(why)
    }

    /// 一個分類裡的條目（代號, 標題）；`depth`＝1 時也看下一層的子分類
    pub async fn members(&mut self, lang: Lang, category: &str, depth: u8) -> Result<Vec<(i64, String)>, String> {
        let mut out = Vec::new();
        let mut todo = vec![(format!("Category:{category}"), depth)];
        while let Some((cat, depth)) = todo.pop() {
            let kind = if depth > 0 { "page|subcat" } else { "page" };
            let mut from = String::new();
            loop {
                let mut p = vec![("list", "categorymembers"), ("cmtitle", cat.as_str()), ("cmtype", kind), ("cmlimit", "500")];
                if !from.is_empty() {
                    p.push(("cmcontinue", &from));
                }
                let v = self.ask(lang, &p).await?;
                for m in v["query"]["categorymembers"].as_array().into_iter().flatten() {
                    let title = m["title"].as_str().unwrap_or("").to_string();
                    match m["ns"].as_i64() {
                        Some(0) => out.push((m["pageid"].as_i64().unwrap_or(0), title)),
                        Some(14) if depth > 0 => todo.push((title, depth - 1)),
                        _ => {}
                    }
                }
                match v["continue"]["cmcontinue"].as_str() {
                    Some(c) => from = c.to_string(),
                    None => break,
                }
            }
        }
        out.retain(|(id, _)| *id > 0);
        out.sort();
        out.dedup();
        Ok(out)
    }

    /// 幾個條目（最多 [`INTROS`] 個）的開頭、別名、另一種語言的名稱
    pub async fn intros(&mut self, lang: Lang, ids: &[i64]) -> Result<Vec<Intro>, String> {
        let ids: String = ids.iter().take(INTROS).map(i64::to_string).collect::<Vec<_>>().join("|");
        let mut got: Vec<Intro> = Vec::new();
        let mut more: Vec<(String, String)> = Vec::new();
        loop {
            let mut p = vec![
                ("prop", "extracts|redirects|langlinks|info"),
                ("pageids", ids.as_str()),
                ("exintro", "1"),
                ("explaintext", "1"),
                ("exlimit", "max"),
                ("rdlimit", "max"),
                ("rdnamespace", "0"),
                ("lllang", lang.other()),
                ("lllimit", "max"),
                ("inprop", "url|displaytitle"),
            ];
            if lang == Lang::Zh {
                p.extend([("variant", "zh-tw"), ("uselang", "zh-tw")]);
            }
            p.extend(more.iter().map(|(k, v)| (k.as_str(), v.as_str())));
            let v = self.ask(lang, &p).await?;
            for x in v["query"]["pages"].as_array().into_iter().flatten() {
                merge(&mut got, x);
            }
            more = v["continue"].as_object().map(|o| o.iter().map(|(k, v)| (k.clone(), v.as_str().unwrap_or_default().to_string())).collect()).unwrap_or_default();
            if more.is_empty() {
                return Ok(got);
            }
        }
    }

    /// 一個條目的全文（「== 小標題 ==」分節）；中文換成台灣用語
    pub async fn full(&mut self, lang: Lang, id: i64) -> Result<String, String> {
        let id = id.to_string();
        let mut p = vec![("prop", "extracts"), ("pageids", id.as_str()), ("explaintext", "1"), ("exsectionformat", "wiki")];
        if lang == Lang::Zh {
            p.push(("variant", "zh-tw"));
        }
        let v = self.ask(lang, &p).await?;
        Ok(v["query"]["pages"][0]["extract"].as_str().unwrap_or_default().to_string())
    }
}

/// 同一個條目分幾次回來的資料合在一起
fn merge(got: &mut Vec<Intro>, x: &Value) {
    let Some(id) = x["pageid"].as_i64() else { return };
    let i = got.iter().position(|p| p.id == id).unwrap_or_else(|| {
        got.push(Intro { id, ..Default::default() });
        got.len() - 1
    });
    let p = &mut got[i];
    let text = |k: &str| x[k].as_str().unwrap_or_default().to_string();
    for (to, from) in [(&mut p.title, text("title")), (&mut p.shown, plain(&text("displaytitle"))), (&mut p.url, text("fullurl")), (&mut p.lead, text("extract"))] {
        if !from.is_empty() {
            *to = from;
        }
    }
    p.redirects.extend(x["redirects"].as_array().into_iter().flatten().filter_map(|r| r["title"].as_str().map(str::to_string)));
    if let Some(t) = x["langlinks"][0]["title"].as_str() {
        p.other = t.to_string();
    }
}

/// 顯示標題可能有斜體之類的標籤
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut tag = false;
    for c in s.chars() {
        match c {
            '<' => tag = true,
            '>' if tag => tag = false,
            c if !tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&").replace("&#039;", "'").replace("&quot;", "\"").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn merges_the_parts_of_a_page() {
        let mut got = Vec::new();
        merge(&mut got, &json!({"pageid": 7, "title": "甲", "displaytitle": "<i>乙</i> &amp; 丙", "extract": "開頭。", "fullurl": "https://zh.wikipedia.org/wiki/x", "redirects": [{"title": "丁"}]}));
        merge(&mut got, &json!({"pageid": 7, "title": "甲", "redirects": [{"title": "戊"}], "langlinks": [{"lang": "en", "title": "A"}]}));
        merge(&mut got, &json!({"title": "沒有這一頁", "missing": true}));
        assert_eq!(got.len(), 1);
        assert_eq!((got[0].shown.as_str(), got[0].lead.as_str(), got[0].other.as_str()), ("乙 & 丙", "開頭。", "A"));
        assert_eq!(got[0].redirects, ["丁", "戊"]);
    }
}

//! 抓 RSS（讀書頁「每晚自動讀的 RSS」）：只負責網路這一段，解析和存檔在 `fincial_app::feeds`。
//!
//! 只抓名單上的網址、只用 https，轉址也只能到同一個來源允許的網站；每次最多 30 MB。
//! 不用帳號、不用付費；送出去的只有網址，沒有任何個人資料。

use std::time::Duration;

use reqwest::Url;

/// 送給這些網站的 User-Agent（不放任何個人資料）
pub const UA: &str = concat!("fincial/", env!("CARGO_PKG_VERSION"), " (personal RSS reader)");
/// 一個來源最多抓多大（2026-12-24 量：最大的中央銀行 3.4 MB）
pub const MAX_BYTES: usize = 30 * 1024 * 1024;
const TIMEOUT: Duration = Duration::from_secs(40);
/// 第一次沒抓到，等這麼久再試一次
const RETRY_AFTER: Duration = Duration::from_secs(5);

/// 這個網址可以抓：https、沒有帳號密碼、網站在 `hosts` 裡（要完全一樣，子網域不算）
pub fn allowed(url: &Url, hosts: &[&str]) -> bool {
    url.scheme() == "https" && url.username().is_empty() && url.password().is_none() && url.port().is_none() && url.host_str().is_some_and(|h| hosts.contains(&h))
}

/// 抓一個來源的內容；失敗（連不上、逾時、網站說忙）等幾秒再試一次
pub async fn get(url: &str, hosts: &'static [&'static str]) -> Result<Vec<u8>, String> {
    match once(url, hosts).await {
        Err((_, true)) => {
            tokio::time::sleep(RETRY_AFTER).await;
            once(url, hosts).await.map_err(|e| e.0)
        }
        r => r.map_err(|e| e.0),
    }
}

/// 抓一次；錯誤附上「再試一次有沒有用」
async fn once(url: &str, hosts: &'static [&'static str]) -> Result<Vec<u8>, (String, bool)> {
    let url = Url::parse(url).map_err(|e| (format!("網址不對：{e}"), false))?;
    if !allowed(&url, hosts) {
        return Err(("網址不在名單上，沒有抓".into(), false));
    }
    let policy = reqwest::redirect::Policy::custom(move |a| {
        if a.previous().len() >= 5 {
            a.error("轉址太多次")
        } else if allowed(a.url(), hosts) {
            a.follow()
        } else {
            a.stop()
        }
    });
    let client = reqwest::Client::builder()
        .user_agent(UA)
        .connect_timeout(Duration::from_secs(15))
        .timeout(TIMEOUT)
        .redirect(policy)
        .build()
        .map_err(|e| (format!("無法建立連線：{e}"), false))?;
    let mut resp = client.get(url).send().await.map_err(|e| (if e.is_timeout() { "太久沒有回應".into() } else { "連不上網站".to_string() }, true))?;
    let status = resp.status();
    if status.is_redirection() {
        return Err(("網站要轉到不在名單上的地方，沒有抓".into(), false));
    }
    if !status.is_success() {
        return Err((format!("網站回應 {}", status.as_u16()), status.is_server_error() || status.as_u16() == 429));
    }
    let big = || (format!("內容超過 {} MB，沒有讀", MAX_BYTES / 1024 / 1024), false);
    if resp.content_length().is_some_and(|n| n > MAX_BYTES as u64) {
        return Err(big());
    }
    let mut out = Vec::new();
    while let Some(chunk) = resp.chunk().await.map_err(|_| ("抓到一半中斷".to_string(), true))? {
        if out.len() + chunk.len() > MAX_BYTES {
            return Err(big());
        }
        out.extend_from_slice(&chunk);
    }
    if out.is_empty() {
        return Err(("網站回了空的內容".into(), true));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_listed_https_sites() {
        let hosts = &["feeds.example.com", "example.com"];
        let ok = |u: &str| allowed(&Url::parse(u).unwrap(), hosts);
        assert!(ok("https://feeds.example.com/rss?category=news"));
        assert!(!ok("http://feeds.example.com/rss"), "要 https");
        assert!(!ok("https://evil.example.com/rss"), "子網域不算");
        assert!(!ok("https://example.com.evil.com/rss"));
        assert!(!ok("https://user:pw@example.com/rss"));
        assert!(!ok("https://example.com:8443/rss"));
        assert!(!ok("https://127.0.0.1/rss"));
    }
}

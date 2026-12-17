//! 網路上的免費電子書（讀書頁「搜尋電子書」）：只找公共領域、開放授權、可以合法免費下載的書。
//!
//! - Project Gutenberg（官方的 OPDS 搜尋，約 1 秒；gutendex.com 要 15–45 秒，常常逾時）：美國的公共領域書，EPUB、純文字。
//! - Open Library ＋ Internet Archive：公共領域的掃描書。Open Library 說「public」的，
//!   還要 Internet Archive 自己沒有標成借閱限定（`access-restricted-item`）才給下載；其他的只給網址。
//! - 維基文庫（中文）：公共領域、自由授權的中文古籍和文獻，由 ws-export 轉成 EPUB。
//!
//! 受版權保護的新書這裡找不到，也不去找盜版網站。下載（加入書庫）只接受這幾個網站，轉址也一樣。
//! 不用 API 金鑰、不用付費；送出去的只有使用者打的字。

use std::io::Write;
use std::path::Path;
use std::time::Duration;

use reqwest::Url;
use serde::Serialize;
use serde_json::Value;

/// 送給這些網站的 User-Agent（不放任何個人資料）
pub const UA: &str = concat!("fincial/", env!("CARGO_PKG_VERSION"), " (personal ebook search)");

/// 每個網站最多列幾本
const PER_SOURCE: usize = 20;
/// Open Library 的結果裡，最多查幾本在 Internet Archive 能不能下載
const IA_CHECKS: usize = 8;

/// 書名有這些字的是法院的判決書、裁定書這類文件，不列（使用者 2026-12-17：「排除所有書庫中有判决书」）。
/// 維基文庫收了很多判決書，2026-12-17 搜「公司」前 30 筆有 24 筆是判決書、「股票」有 13 筆
const COURT_WORDS: &[&str] = &["判决", "判決", "裁定书", "裁定書", "裁判文书", "裁判文書", "调解书", "調解書"];

/// 送給維基文庫的搜尋要排除的書名（在維基文庫那邊先排除，判決書才不會佔掉名額；2026-12-17 實測：
/// 「公司」加上 `-intitle:"判决书"` 後前 30 筆沒有判決書）。漏掉的再用 [`is_court_document`] 擋
const WS_EXCLUDE: &str = r#"-intitle:"判决书" -intitle:"判決書" -intitle:"判决" -intitle:"判決" -intitle:"裁定书" -intitle:"裁定書""#;

/// 是不是法院的判決書、裁定書、調解書這類文件（看書名）
pub fn is_court_document(title: &str) -> bool {
    COURT_WORDS.iter().any(|w| title.contains(w))
}

/// 送給維基文庫的搜尋字串：使用者的字，加上排除判決書的條件
fn wikisource_query(q: &str) -> String {
    format!("{q} {WS_EXCLUDE}")
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Gutenberg,
    OpenLibrary,
    Wikisource,
}

impl Source {
    pub const ALL: [Source; 3] = [Source::Gutenberg, Source::OpenLibrary, Source::Wikisource];

    pub fn parse(s: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|x| x.key() == s)
    }

    pub fn key(self) -> &'static str {
        match self {
            Source::Gutenberg => "gutenberg",
            Source::OpenLibrary => "openlibrary",
            Source::Wikisource => "wikisource",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Source::Gutenberg => "Project Gutenberg",
            Source::OpenLibrary => "Open Library／Internet Archive",
            Source::Wikisource => "維基文庫",
        }
    }
}

/// 可以直接下載的一個檔
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WebFile {
    /// EPUB、PDF、純文字
    pub kind: String,
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bytes: Option<u64>,
}

/// 網路上找到的一本書
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WebBook {
    pub source: &'static str,
    pub title: String,
    pub authors: Vec<String>,
    pub year: String,
    pub lang: String,
    /// 書的網頁（網址）
    pub url: String,
    /// 可以直接下載的檔，加入書庫時用第一個；沒有就是只能在網站上看或借閱
    pub files: Vec<WebFile>,
    /// 能不能下載（人話）
    pub access: String,
}

/// 下載（加入書庫）只接受這幾個網站和它們的子網域
const DOWNLOAD_HOSTS: &[&str] = &["gutenberg.org", "archive.org", "ws-export.wmcloud.org"];

pub fn allowed_host(host: &str) -> bool {
    let host = host.trim_end_matches('.').to_ascii_lowercase();
    DOWNLOAD_HOSTS.iter().any(|h| host == *h || host.ends_with(&format!(".{h}")))
}

/// 這個網址可以下載：https（Gutenberg 也接受 http），而且是上面那幾個網站
pub fn allowed_url(url: &str) -> bool {
    let Ok(u) = Url::parse(url) else { return false };
    let host = u.host_str().unwrap_or("");
    let scheme_ok = u.scheme() == "https" || (u.scheme() == "http" && host.ends_with("gutenberg.org"));
    scheme_ok && u.username().is_empty() && u.password().is_none() && allowed_host(host)
}

fn api_client(timeout: Duration) -> Result<reqwest::Client, String> {
    reqwest::Client::builder()
        .user_agent(UA)
        .timeout(timeout)
        .redirect(reqwest::redirect::Policy::limited(5))
        .build()
        .map_err(|e| format!("無法建立連線：{e}"))
}

async fn get_json(client: &reqwest::Client, url: Url) -> Result<Value, String> {
    let host = url.host_str().unwrap_or("").to_string();
    let resp = client.get(url).send().await.map_err(|e| if e.is_timeout() { format!("{host} 太久沒有回應") } else { format!("連不上 {host}：{e}") })?;
    let status = resp.status();
    if !status.is_success() {
        return Err(if status.as_u16() == 429 { format!("{host} 說查詢太多次了，等一下再試") } else { format!("{host} 回應 {status}") });
    }
    resp.json().await.map_err(|e| format!("{host} 回應的格式看不懂：{e}"))
}

/// 在一個網站上找
pub async fn search(source: Source, q: &str) -> Result<Vec<WebBook>, String> {
    let q = q.trim();
    if q.is_empty() {
        return Ok(Vec::new());
    }
    // 不論哪個網站，法院的判決書這類文件都不列
    let mut out = search_source(source, q).await?;
    out.retain(|b| !is_court_document(&b.title));
    Ok(out)
}

async fn search_source(source: Source, q: &str) -> Result<Vec<WebBook>, String> {
    match source {
        Source::Gutenberg => {
            let client = api_client(Duration::from_secs(25))?;
            let mut url = Url::parse("https://www.gutenberg.org/ebooks/search.opds/").expect("固定網址");
            url.query_pairs_mut().append_pair("query", q);
            let resp = client.get(url).send().await.map_err(|e| if e.is_timeout() { "www.gutenberg.org 太久沒有回應".to_string() } else { format!("連不上 www.gutenberg.org：{e}") })?;
            if !resp.status().is_success() {
                return Err(format!("www.gutenberg.org 回應 {}", resp.status()));
            }
            Ok(parse_gutenberg_opds(&resp.text().await.map_err(|e| format!("www.gutenberg.org 回應的內容讀不到：{e}"))?))
        }
        Source::OpenLibrary => {
            if q.chars().count() < 3 {
                return Err("Open Library 要打 3 個字以上才能找".into());
            }
            let client = api_client(Duration::from_secs(25))?;
            let mut url = Url::parse("https://openlibrary.org/search.json").expect("固定網址");
            url.query_pairs_mut()
                .append_pair("q", q)
                .append_pair("fields", "key,title,author_name,first_publish_year,language,ebook_access,ia")
                .append_pair("limit", "40");
            let mut books = parse_openlibrary(&get_json(&client, url).await?);
            // 說是公共領域的，再問 Internet Archive 能不能下載（同時問，最多 IA_CHECKS 本）
            let checks: Vec<(usize, String)> = books.iter().enumerate().filter_map(|(i, b)| b.ia.clone().map(|ia| (i, ia))).take(IA_CHECKS).collect();
            let found = futures_util::future::join_all(checks.iter().map(|(_, ia)| ia_files(&client, ia))).await;
            for ((i, ia), files) in checks.iter().zip(found) {
                let b = &mut books[*i];
                match files {
                    Some(files) if !files.is_empty() => {
                        b.book.files = files;
                        b.book.url = format!("https://archive.org/details/{ia}");
                        b.book.access = "公共領域的掃描書，可以免費下載（Internet Archive）".into();
                    }
                    _ => b.book.access = "要用 Open Library 帳號借閱，只能線上看".into(),
                }
            }
            // 照 Open Library 自己的順序（最相關的在前），不把能下載的往前搬
            let mut out: Vec<WebBook> = books.into_iter().map(|b| b.book).collect();
            out.truncate(PER_SOURCE);
            Ok(out)
        }
        Source::Wikisource => {
            let client = api_client(Duration::from_secs(20))?;
            let mut url = Url::parse("https://zh.wikisource.org/w/api.php").expect("固定網址");
            url.query_pairs_mut()
                .append_pair("action", "query")
                .append_pair("list", "search")
                .append_pair("srsearch", &wikisource_query(q))
                .append_pair("srnamespace", "0")
                .append_pair("srlimit", "30")
                .append_pair("srprop", "wordcount")
                .append_pair("format", "json");
            Ok(parse_wikisource(&get_json(&client, url).await?))
        }
    }
}

fn text(v: &Value) -> String {
    v.as_str().unwrap_or("").trim().to_string()
}

/// Project Gutenberg 官方 OPDS 搜尋（Atom XML）的結果：每個 <entry> 是一本書（代號在 /ebooks/數字.opds），
/// 作者在 <content>；檔案的網址照 Gutenberg 固定的寫法
pub fn parse_gutenberg_opds(xml: &str) -> Vec<WebBook> {
    xml.split("<entry>")
        .skip(1)
        .filter_map(|e| {
            let e = e.split("</entry>").next().unwrap_or(e);
            let id: u64 = tag(e, "id")?.rsplit("/ebooks/").next()?.strip_suffix(".opds")?.parse().ok()?;
            let title = unescape(&tag(e, "title")?);
            if title.is_empty() {
                return None;
            }
            let author = tag(e, "content").map(|a| unescape(&a)).filter(|a| !a.is_empty());
            Some(WebBook {
                source: Source::Gutenberg.name(),
                title,
                authors: author.into_iter().collect(),
                year: String::new(),
                lang: String::new(),
                url: format!("https://www.gutenberg.org/ebooks/{id}"),
                files: vec![
                    WebFile { kind: "EPUB".into(), url: format!("https://www.gutenberg.org/ebooks/{id}.epub3.images"), bytes: None },
                    WebFile { kind: "純文字".into(), url: format!("https://www.gutenberg.org/ebooks/{id}.txt.utf-8"), bytes: None },
                ],
                access: "可以免費下載（多半是美國的公共領域；其他國家的版權年限可能不同）".into(),
            })
        })
        .take(PER_SOURCE)
        .collect()
}

/// <name ...>內容</name> 的內容（第一個）
fn tag(xml: &str, name: &str) -> Option<String> {
    let open = xml.find(&format!("<{name}"))?;
    let rest = &xml[open..];
    let body = &rest[rest.find('>')? + 1..];
    Some(body[..body.find(&format!("</{name}>"))?].trim().to_string())
}

/// XML 的 &amp; &lt; &#39; 這類寫法換回原本的字
fn unescape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let Some(j) = after.find(';').filter(|j| *j <= 10) else {
            out.push('&');
            rest = after;
            continue;
        };
        let ent = &after[..j];
        let c = match ent {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" => Some('\''),
            _ => ent
                .strip_prefix("#x")
                .and_then(|h| u32::from_str_radix(h, 16).ok())
                .or_else(|| ent.strip_prefix('#').and_then(|d| d.parse().ok()))
                .and_then(char::from_u32),
        };
        match c {
            Some(c) => out.push(c),
            None => {
                out.push('&');
                out.push_str(ent);
                out.push(';');
            }
        }
        rest = &after[j + 1..];
    }
    out.push_str(rest);
    out.trim().to_string()
}

fn lang_name(code: &str) -> String {
    match code {
        "en" | "eng" => "英文",
        "zh" | "chi" | "zho" => "中文",
        "ja" | "jpn" => "日文",
        "ko" | "kor" => "韓文",
        "fr" | "fre" | "fra" => "法文",
        "de" | "ger" | "deu" => "德文",
        "es" | "spa" => "西班牙文",
        other => return other.to_string(),
    }
    .to_string()
}

/// Open Library 的一本，和要問 Internet Archive 的代號
pub struct OlBook {
    pub book: WebBook,
    pub ia: Option<String>,
}

/// Open Library 的結果：有電子版（公共領域或可以借閱）的才列；公共領域的先標著，之後問 Internet Archive
pub fn parse_openlibrary(v: &Value) -> Vec<OlBook> {
    v["docs"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|d| {
            let access = d["ebook_access"].as_str().unwrap_or("no_ebook");
            if !matches!(access, "public" | "borrowable") {
                return None;
            }
            let title = text(&d["title"]);
            let key = text(&d["key"]);
            if title.is_empty() || !key.starts_with("/works/") {
                return None;
            }
            let ia = (access == "public").then(|| d["ia"].as_array().and_then(|a| a.first()).and_then(Value::as_str).map(str::to_string)).flatten();
            let ia = ia.filter(|s| !s.is_empty() && s.chars().all(|c| c.is_ascii_alphanumeric() || "_-.".contains(c)));
            let mut authors: Vec<String> = d["author_name"].as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect();
            authors.dedup();
            authors.truncate(3);
            Some(OlBook {
                book: WebBook {
                    source: Source::OpenLibrary.name(),
                    title,
                    authors,
                    year: d["first_publish_year"].as_i64().map(|y| y.to_string()).unwrap_or_default(),
                    lang: d["language"].as_array().into_iter().flatten().filter_map(Value::as_str).take(3).map(lang_name).collect::<Vec<_>>().join("、"),
                    url: format!("https://openlibrary.org{key}"),
                    files: Vec::new(),
                    access: "要用 Open Library 帳號借閱，只能線上看".into(),
                },
                ia,
            })
        })
        .collect()
}

/// Internet Archive 這本能不能下載：沒有標成借閱限定才算，給 EPUB、有文字的 PDF、純文字
async fn ia_files(client: &reqwest::Client, ia: &str) -> Option<Vec<WebFile>> {
    let url = Url::parse(&format!("https://archive.org/metadata/{ia}")).ok()?;
    let v = get_json(client, url).await.ok()?;
    Some(parse_ia_files(ia, &v))
}

pub fn parse_ia_files(ia: &str, v: &Value) -> Vec<WebFile> {
    let restricted = |x: &Value| matches!(x.as_str(), Some("true")) || x.as_bool() == Some(true);
    if restricted(&v["metadata"]["access-restricted-item"]) || v["is_dark"].as_bool() == Some(true) {
        return Vec::new();
    }
    let files: Vec<&Value> = v["files"].as_array().into_iter().flatten().collect();
    let mut out = Vec::new();
    for (format, kind) in [("EPUB", "EPUB"), ("Text PDF", "PDF"), ("DjVuTXT", "純文字")] {
        if let Some(f) = files.iter().find(|f| f["format"].as_str() == Some(format) && f["private"].as_str() != Some("true")) {
            let name = text(&f["name"]);
            if name.is_empty() || name.contains("..") {
                continue;
            }
            let mut url = Url::parse("https://archive.org/download/").expect("固定網址");
            url.path_segments_mut().expect("https").pop_if_empty().push(ia).push(&name);
            out.push(WebFile { kind: kind.into(), url: url.to_string(), bytes: f["size"].as_str().and_then(|s| s.parse().ok()) });
        }
    }
    out
}

/// 維基文庫的結果：作品的主頁（不列「/第幾回」這種子頁、消歧義頁），EPUB 由 ws-export 轉
pub fn parse_wikisource(v: &Value) -> Vec<WebBook> {
    v["query"]["search"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|x| {
            let title = text(&x["title"]);
            if title.is_empty() || title.contains('/') || title.contains("消歧義") || title.contains("消歧义") || is_court_document(&title) {
                return None;
            }
            let mut page = Url::parse("https://zh.wikisource.org/wiki/").expect("固定網址");
            page.path_segments_mut().expect("https").pop_if_empty().push(&title.replace(' ', "_"));
            let mut epub = Url::parse("https://ws-export.wmcloud.org/").expect("固定網址");
            epub.query_pairs_mut().append_pair("lang", "zh").append_pair("page", &title).append_pair("format", "epub");
            let words = x["wordcount"].as_u64().unwrap_or(0);
            Some(WebBook {
                source: Source::Wikisource.name(),
                title,
                authors: Vec::new(),
                year: String::new(),
                lang: "中文".into(),
                url: page.to_string(),
                files: vec![WebFile { kind: "EPUB".into(), url: epub.to_string(), bytes: None }],
                access: if words > 0 { format!("公共領域或自由授權，可以免費下載（這一頁約 {words} 字；有分卷的作品會連各卷一起轉成 EPUB）") } else { "公共領域或自由授權，可以免費下載".into() },
            })
        })
        .take(PER_SOURCE)
        .collect()
}

/// 下載好的檔
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fetched {
    pub ext: String,
    pub bytes: u64,
}

/// 下載一本書到 `to`（加入書庫用）：只接受上面那幾個網站（轉址也一樣），最多 `max_bytes`；
/// 下載到網頁（例如要先登入、驗證）就不算
pub async fn fetch(url: &str, to: &Path, max_bytes: u64) -> Result<Fetched, String> {
    if !allowed_url(url) {
        return Err("只能從 Project Gutenberg、Internet Archive、維基文庫下載".into());
    }
    let policy = reqwest::redirect::Policy::custom(|a| {
        if a.previous().len() >= 8 {
            a.error("轉址太多次")
        } else if a.url().host_str().is_some_and(allowed_host) && matches!(a.url().scheme(), "https" | "http") {
            a.follow()
        } else {
            a.stop()
        }
    });
    let client = reqwest::Client::builder()
        .user_agent(UA)
        .connect_timeout(Duration::from_secs(20))
        .timeout(Duration::from_secs(30 * 60))
        .redirect(policy)
        .build()
        .map_err(|e| format!("無法建立連線：{e}"))?;
    let mut resp = client.get(url).send().await.map_err(|e| format!("下載失敗：{e}"))?;
    let status = resp.status();
    if status.is_redirection() {
        return Err("網站要轉到不在名單上的地方，沒有下載".into());
    }
    if !status.is_success() {
        return Err(format!("網站回應 {status}（可能要先借閱或登入）"));
    }
    if resp.content_length().is_some_and(|n| n > max_bytes) {
        return Err(format!("檔案太大（超過 {} MB）", max_bytes / 1024 / 1024));
    }
    let ctype = resp.headers().get(reqwest::header::CONTENT_TYPE).and_then(|v| v.to_str().ok()).unwrap_or("").to_ascii_lowercase();
    let ext = file_ext(&ctype, resp.url().path()).ok_or_else(|| {
        if ctype.starts_with("text/html") { "下載到的是網頁，不是電子書（網站可能要先登入或驗證）".to_string() } else { format!("看不出是什麼檔（{ctype}）") }
    })?;
    let mut file = std::fs::File::create(to).map_err(|e| format!("無法寫入暫存檔：{e}"))?;
    let mut bytes = 0u64;
    let result: Result<(), String> = async {
        while let Some(chunk) = resp.chunk().await.map_err(|e| format!("下載中斷：{e}"))? {
            bytes += chunk.len() as u64;
            if bytes > max_bytes {
                return Err(format!("檔案太大（超過 {} MB）", max_bytes / 1024 / 1024));
            }
            file.write_all(&chunk).map_err(|e| format!("無法寫入暫存檔：{e}"))?;
        }
        file.flush().map_err(|e| format!("無法寫入暫存檔：{e}"))
    }
    .await;
    if let Err(e) = result {
        drop(file);
        let _ = std::fs::remove_file(to);
        return Err(e);
    }
    if bytes == 0 {
        let _ = std::fs::remove_file(to);
        return Err("下載到的是空檔".into());
    }
    Ok(Fetched { ext, bytes })
}

/// 下載的檔是哪一種：先看 Content-Type，看不出來（octet-stream 這類）再看網址的副檔名
pub fn file_ext(content_type: &str, path: &str) -> Option<String> {
    let ct = content_type.split(';').next().unwrap_or("").trim();
    let by_type = match ct {
        "application/epub+zip" => Some("epub"),
        "application/pdf" => Some("pdf"),
        "text/plain" => Some("txt"),
        _ => None,
    };
    if let Some(e) = by_type {
        return Some(e.to_string());
    }
    if ct.starts_with("text/html") || ct.starts_with("application/xhtml") {
        return None;
    }
    let lower = path.to_ascii_lowercase();
    ["epub", "pdf", "txt"].into_iter().find(|e| lower.ends_with(&format!(".{e}"))).map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn only_listed_sites_can_be_downloaded() {
        assert!(allowed_url("https://www.gutenberg.org/ebooks/60979.epub3.images"));
        assert!(allowed_url("http://www.gutenberg.org/files/60979/60979-0.txt"));
        assert!(allowed_url("https://ia800300.us.archive.org/1/items/x/x.pdf"));
        assert!(allowed_url("https://ws-export.wmcloud.org/?lang=zh&page=%E4%B8%89&format=epub"));
        assert!(!allowed_url("http://archive.org/download/x/x.pdf"), "只有 Gutenberg 接受 http");
        assert!(!allowed_url("https://evilgutenberg.org/x.epub"));
        assert!(!allowed_url("https://gutenberg.org.evil.com/x.epub"));
        assert!(!allowed_url("https://user:pw@archive.org/x"));
        assert!(!allowed_url("file:///etc/passwd"));
        assert!(!allowed_url("https://127.0.0.1/x.pdf"));
    }

    #[test]
    fn gutenberg_results_give_epub_and_text() {
        let xml = r#"<feed><title>Books: stock operator</title>
<entry><updated>2026-12-10T00:51:49Z</updated><id>https://www.gutenberg.org/ebooks/search.opds/?sort_order=title</id><title>Sort Alphabetically by Title</title></entry>
<entry><updated>2026-12-10T00:51:49Z</updated><id>https://www.gutenberg.org/ebooks/60979.opds</id><title>Reminiscences of a Stock Operator</title><content type="text">Edwin Lefevre</content></entry>
<entry><id>https://www.gutenberg.org/ebooks/23839.opds</id><title>範例書 &amp; 注</title><content type="text">作者甲 &#x26; &#20180;</content></entry></feed>"#;
        let b = parse_gutenberg_opds(xml);
        assert_eq!(b.len(), 2, "排序、導覽的項目不是書");
        assert_eq!(b[0].title, "Reminiscences of a Stock Operator");
        assert_eq!(b[0].authors, vec!["Edwin Lefevre"]);
        assert_eq!(b[0].url, "https://www.gutenberg.org/ebooks/60979");
        assert_eq!(b[0].files.iter().map(|f| f.kind.as_str()).collect::<Vec<_>>(), vec!["EPUB", "純文字"]);
        assert!(b[0].files.iter().all(|f| allowed_url(&f.url)));
        assert_eq!((b[1].title.as_str(), b[1].authors[0].as_str()), ("範例書 & 注", "作者甲 & 仔"));
        assert_eq!(unescape("a &unknown; b & c"), "a &unknown; b & c");
    }

    #[test]
    fn open_library_lists_ebooks_and_internet_archive_decides_downloads() {
        let v = json!({"docs": [
            {"key": "/works/OL1W", "title": "A", "author_name": ["X", "X"], "ebook_access": "public", "ia": ["a_ia"], "first_publish_year": 1923, "language": ["eng"]},
            {"key": "/works/OL2W", "title": "B", "ebook_access": "borrowable", "ia": ["b_ia"]},
            {"key": "/works/OL3W", "title": "C", "ebook_access": "no_ebook"},
            {"key": "/works/OL4W", "title": "D", "ebook_access": "public", "ia": ["../bad"]}]});
        let books = parse_openlibrary(&v);
        assert_eq!(books.iter().map(|b| b.book.title.as_str()).collect::<Vec<_>>(), vec!["A", "B", "D"], "沒有電子版的不列");
        assert_eq!(books[0].ia.as_deref(), Some("a_ia"));
        assert_eq!(books[0].book.authors, vec!["X"]);
        assert_eq!((books[0].book.year.as_str(), books[0].book.lang.as_str()), ("1923", "英文"));
        assert!(books[1].ia.is_none(), "借閱的不問能不能下載");
        assert!(books[2].ia.is_none(), "代號怪怪的不用");
        let files = json!({"metadata": {}, "files": [
            {"name": "a_ia.epub", "format": "EPUB", "size": "2636656"},
            {"name": "a_ia.pdf", "format": "Text PDF", "size": "15938289"},
            {"name": "a_ia_djvu.txt", "format": "DjVuTXT"}]});
        let f = parse_ia_files("a_ia", &files);
        assert_eq!(f.iter().map(|x| x.kind.as_str()).collect::<Vec<_>>(), vec!["EPUB", "PDF", "純文字"]);
        assert_eq!(f[0].url, "https://archive.org/download/a_ia/a_ia.epub");
        assert_eq!(f[0].bytes, Some(2_636_656));
        let lent = json!({"metadata": {"access-restricted-item": "true"}, "files": [{"name": "a_ia.pdf", "format": "Text PDF"}]});
        assert!(parse_ia_files("a_ia", &lent).is_empty(), "借閱限定的不給下載");
    }

    #[test]
    fn wikisource_lists_works_not_chapters() {
        let v = json!({"query": {"search": [{"title": "三國演義", "wordcount": 1200}, {"title": "三國演義 (消歧義)"}, {"title": "三國演義/第001回"}]}});
        let b = parse_wikisource(&v);
        assert_eq!(b.len(), 1);
        assert_eq!(b[0].url, "https://zh.wikisource.org/wiki/%E4%B8%89%E5%9C%8B%E6%BC%94%E7%BE%A9");
        assert!(b[0].files[0].url.starts_with("https://ws-export.wmcloud.org/?lang=zh&page=%E4%B8%89"));
        assert!(allowed_url(&b[0].files[0].url));
    }

    #[test]
    fn court_documents_are_left_out() {
        for t in ["甲公司与乙公司股票交易纠纷一审民事判决书", "最高法院九十年度台上字第一號民事判決", "某某公司破产案民事裁定书", "某某案調解書"] {
            assert!(is_court_document(t), "{t}");
        }
        for t in ["中华人民共和国公司法", "股票发行与交易管理暂行条例", "三國演義", "关于进一步规范人民法院冻结上市公司质押股票工作的意见"] {
            assert!(!is_court_document(t), "{t}");
        }
        let v = json!({"query": {"search": [{"title": "丙有限公司与丁公司破产债权确认纠纷一审民事判决书"}, {"title": "中华人民共和国公司法", "wordcount": 9000}]}});
        let b = parse_wikisource(&v);
        assert_eq!(b.iter().map(|x| x.title.as_str()).collect::<Vec<_>>(), vec!["中华人民共和国公司法"]);
        let q = wikisource_query("公司");
        assert!(q.starts_with("公司 ") && q.contains(r#"-intitle:"判决书""#) && q.contains(r#"-intitle:"判決""#));
    }

    #[test]
    fn downloaded_file_type() {
        assert_eq!(file_ext("application/epub+zip", "/x").as_deref(), Some("epub"));
        assert_eq!(file_ext("text/plain; charset=utf-8", "/x").as_deref(), Some("txt"));
        assert_eq!(file_ext("application/octet-stream", "/items/x/x.PDF").as_deref(), Some("pdf"));
        assert_eq!(file_ext("text/html; charset=utf-8", "/x.epub"), None, "網頁不算");
        assert_eq!(file_ext("application/zip", "/x.zip"), None);
    }
}

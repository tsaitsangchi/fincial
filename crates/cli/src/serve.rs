//! `fincial serve`：網頁版（給 iPhone／任何瀏覽器）。
//!
//! 與桌面版共用同一套畫面（`ui/`，編進執行檔）與同一個應用層（`fincial_app`）。
//! - **唯讀**：只提供今日風險、持股建議、紙上交易評估；不寫入紙上交易紀錄。
//! - **密碼**：綁定在本機以外的位址時必須設定 `FINCIAL_WEB_PASSWORD`（HTTP Basic 驗證，Safari 會記住）。
//!   家用網路以 HTTP 傳輸，密碼只是基本保護；不要把這個埠開放到網際網路。

use std::io::Read;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, Result, bail};
use fincial_storage::SqliteStorage;
use serde::Deserialize;
use tiny_http::{Header, Method, Request, Response, Server};

/// 編進執行檔的網頁檔案：(路徑, Content-Type, 內容)。
const ASSETS: &[(&str, &str, &[u8])] = &[
    ("/", "text/html; charset=utf-8", include_bytes!("../../../ui/index.html")),
    ("/index.html", "text/html; charset=utf-8", include_bytes!("../../../ui/index.html")),
    ("/app.js", "text/javascript; charset=utf-8", include_bytes!("../../../ui/app.js")),
    ("/style.css", "text/css; charset=utf-8", include_bytes!("../../../ui/style.css")),
    ("/icon.png", "image/png", include_bytes!("../../../ui/icon.png")),
    ("/apple-touch-icon.png", "image/png", include_bytes!("../../../ui/apple-touch-icon.png")),
    ("/manifest.webmanifest", "application/manifest+json", include_bytes!("../../../ui/manifest.webmanifest")),
];
const MAX_BODY: u64 = 64 * 1024;
const CSP: &str = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'";

pub struct Config {
    pub db: PathBuf,
    pub password: Option<String>,
}

/// 一個回應（與 HTTP 函式庫無關，方便測試）。
#[derive(Debug, PartialEq)]
pub struct Reply {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
    pub cache: bool,
}

impl Reply {
    fn text(status: u16, msg: impl Into<String>) -> Self {
        Self { status, content_type: "text/plain; charset=utf-8", body: msg.into().into_bytes(), cache: false }
    }
    fn json(value: &impl serde::Serialize) -> Self {
        match serde_json::to_vec(value) {
            Ok(body) => Self { status: 200, content_type: "application/json; charset=utf-8", body, cache: false },
            Err(e) => Self::text(500, format!("無法輸出 JSON：{e}")),
        }
    }
}

/// 一檔股票的代號（權證清單）。
#[derive(Deserialize)]
struct IdArgs {
    id: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct DecisionArgs {
    #[serde(default)]
    holdings: Vec<String>,
    target_vol: f64,
}

/// 長度不同也逐位元比較完，避免以回應時間推測密碼。
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff = a.len() ^ b.len();
    for i in 0..a.len().max(b.len()) {
        diff |= usize::from(a.get(i).copied().unwrap_or(0) ^ b.get(i).copied().unwrap_or(0));
    }
    diff == 0
}

fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let val = |c: u8| -> Option<u32> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        } as u32)
    };
    let s = s.trim().trim_end_matches('=').as_bytes();
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    for chunk in s.chunks(4) {
        let mut n = 0u32;
        for (i, c) in chunk.iter().enumerate() {
            n |= val(*c)? << (18 - 6 * i);
        }
        let bytes = n.to_be_bytes();
        out.extend_from_slice(&bytes[1..chunk.len()]);
    }
    Some(out)
}

/// `Authorization: Basic …` 的密碼是否正確（使用者名稱不限）。
fn authorized(header: Option<&str>, password: &str) -> bool {
    let Some(encoded) = header.and_then(|h| h.strip_prefix("Basic ")) else { return false };
    let Some(decoded) = base64_decode(encoded) else { return false };
    let given = decoded.iter().position(|b| *b == b':').map_or(&[][..], |i| &decoded[i + 1..]);
    constant_time_eq(given, password.as_bytes())
}

/// 處理一個請求（不含網路傳輸）。
pub fn route(cfg: &Config, method: &str, path: &str, auth: Option<&str>, body: &[u8]) -> Reply {
    if let Some(pw) = &cfg.password
        && !authorized(auth, pw)
    {
        return Reply::text(401, "需要密碼");
    }
    let path = path.split('?').next().unwrap_or("/");
    match (method, path) {
        ("GET", _) => match ASSETS.iter().find(|(p, _, _)| *p == path) {
            Some((_, ct, bytes)) => Reply { status: 200, content_type: ct, body: bytes.to_vec(), cache: true },
            None => Reply::text(404, "找不到"),
        },
        ("POST", p) if p.starts_with("/api/") => api(cfg, &p[5..], body),
        _ => Reply::text(405, "不支援的方法"),
    }
}

fn api(cfg: &Config, name: &str, body: &[u8]) -> Reply {
    let open = || SqliteStorage::open(&cfg.db).map_err(|e| format!("無法開啟資料庫 {}：{e}", cfg.db.display()));
    let result: Result<Reply, String> = (|| match name {
        "info" => Ok(Reply::json(&serde_json::json!({ "db": cfg.db.display().to_string(), "version": env!("CARGO_PKG_VERSION") }))),
        "risk" => fincial_app::latest_risk(&open()?).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "decision" => {
            let args: DecisionArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let holdings: Vec<String> = args.holdings.into_iter().map(|h| h.trim().to_string()).filter(|h| !h.is_empty()).collect();
            fincial_app::decision_report(&open()?, args.target_vol, &holdings).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "evaluation" => fincial_app::evaluate(&open()?).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "advice" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::ADVICE_FILE);
            fincial_app::advice(&open()?, &file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "health" => fincial_app::health(&open()?, cfg.db.parent().unwrap_or(Path::new("."))).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}")),
        "turning" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::TURNING_FILE);
            fincial_app::turning(&file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "stock_turning" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::STOCK_TURNING_FILE);
            fincial_app::turning(&file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "live_review" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::LIVE_REVIEW_FILE);
            fincial_app::turning(&file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "chart_compare" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::CHART_COMPARE_FILE);
            fincial_app::turning(&file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "warrants" => {
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::WARRANTS_FILE);
            fincial_app::warrants(&file).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "warrant_list" => {
            let args: IdArgs = serde_json::from_slice(body).map_err(|e| format!("參數格式錯誤：{e}"))?;
            let file = cfg.db.parent().unwrap_or(Path::new(".")).join(fincial_app::WARRANT_LIST_FILE);
            fincial_app::warrant_list(&file, args.id.trim()).map(|r| Reply::json(&r)).map_err(|e| format!("{e:#}"))
        }
        "ui_log" => Ok(Reply { status: 204, content_type: "text/plain", body: Vec::new(), cache: false }),
        _ => Ok(Reply::text(404, "找不到這個功能")),
    })();
    result.unwrap_or_else(|e| Reply::text(500, e))
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("固定的標頭")
}

/// 至少這麼大才壓縮（太小的回應壓了反而浪費時間）。
const GZIP_MIN: usize = 1024;

/// 真正送出的回應：狀態、標頭、內容（與 HTTP 函式庫無關，方便測試）。
#[derive(Debug)]
struct Wire {
    status: u16,
    headers: Vec<(&'static str, String)>,
    body: Vec<u8>,
}

/// 瀏覽器是否接受 gzip（`Accept-Encoding`；`q=0` 代表不要）。
fn accepts_gzip(accept: Option<&str>) -> bool {
    let mut star = false;
    for item in accept.unwrap_or("").split(',') {
        let mut parts = item.split(';').map(str::trim);
        let coding = parts.next().unwrap_or("");
        let q = parts.find_map(|p| p.strip_prefix("q=")).map_or(1.0, |q| q.trim().parse::<f32>().unwrap_or(0.0));
        if coding.eq_ignore_ascii_case("gzip") {
            return q > 0.0;
        }
        if coding == "*" {
            star = q > 0.0;
        }
    }
    star
}

/// 文字類（網頁、程式、樣式、JSON）才壓縮；圖片本身已經壓過。
fn compressible(content_type: &str) -> bool {
    content_type.starts_with("text/") || content_type.contains("json") || content_type.contains("javascript")
}

fn gzip(body: &[u8]) -> Option<Vec<u8>> {
    use std::io::Write;
    let mut enc = flate2::write::GzEncoder::new(Vec::with_capacity(body.len() / 3), flate2::Compression::default());
    enc.write_all(body).ok()?;
    enc.finish().ok()
}

/// 靜態檔的版本標記（內容的雜湊）：瀏覽器下次帶來比對，沒變就回 304、不重傳。
fn etag(body: &[u8]) -> String {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    body.hash(&mut h);
    format!("W/\"{:016x}\"", h.finish())
}

fn etag_matches(if_none_match: Option<&str>, tag: &str) -> bool {
    let bare = |t: &str| t.trim().trim_start_matches("W/").to_string();
    if_none_match.is_some_and(|v| v.split(',').any(|t| t.trim() == "*" || bare(t) == bare(tag)))
}

/// 送出前的最後一步：加安全標頭；靜態檔加版本標記（沒變回 304）；文字類用 gzip 壓縮。
fn encode(reply: Reply, accept_encoding: Option<&str>, if_none_match: Option<&str>) -> Wire {
    let mut headers = vec![
        ("Content-Type", reply.content_type.to_string()),
        ("X-Content-Type-Options", "nosniff".to_string()),
        ("Referrer-Policy", "no-referrer".to_string()),
        ("Content-Security-Policy", CSP.to_string()),
        ("Cache-Control", if reply.cache { "no-cache" } else { "no-store" }.to_string()),
    ];
    if reply.status == 401 {
        headers.push(("WWW-Authenticate", "Basic realm=\"fincial\", charset=\"UTF-8\"".to_string()));
    }
    let (mut status, mut body) = (reply.status, reply.body);
    if reply.cache && status == 200 {
        let tag = etag(&body);
        if etag_matches(if_none_match, &tag) {
            (status, body) = (304, Vec::new());
        }
        headers.push(("ETag", tag));
    }
    if compressible(reply.content_type) {
        headers.push(("Vary", "Accept-Encoding".to_string()));
        if body.len() >= GZIP_MIN
            && accepts_gzip(accept_encoding)
            && let Some(z) = gzip(&body)
        {
            body = z;
            headers.push(("Content-Encoding", "gzip".to_string()));
        }
    }
    Wire { status, headers, body }
}

fn respond(mut req: Request, cfg: &Config) {
    let method = match req.method() {
        Method::Get => "GET",
        Method::Post => "POST",
        _ => "OTHER",
    }
    .to_string();
    let path = req.url().to_string();
    let find = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.to_string());
    let (auth, accept, if_none_match) = (find("Authorization"), find("Accept-Encoding"), find("If-None-Match"));
    let mut body = Vec::new();
    let too_large = req.body_length().is_some_and(|n| n as u64 > MAX_BODY)
        || req.as_reader().take(MAX_BODY + 1).read_to_end(&mut body).map_or(true, |n| n as u64 > MAX_BODY);
    let reply = if too_large { Reply::text(413, "請求太大") } else { route(cfg, &method, &path, auth.as_deref(), &body) };

    let wire = encode(reply, accept.as_deref(), if_none_match.as_deref());
    let mut res = Response::from_data(wire.body).with_status_code(wire.status);
    for (name, value) in &wire.headers {
        res = res.with_header(header(name, value));
    }
    let _ = req.respond(res);
}

pub fn run(cfg: Config, bind: &str) -> Result<()> {
    let addr: SocketAddr = bind.parse().with_context(|| format!("位址格式錯誤：{bind}（例如 0.0.0.0:8787）"))?;
    if !addr.ip().is_loopback() && cfg.password.as_deref().is_none_or(str::is_empty) {
        bail!("綁定在 {addr} 會讓區域網路上的其他裝置連線：請先設定環境變數 FINCIAL_WEB_PASSWORD");
    }
    anyhow::ensure!(cfg.db.exists(), "找不到資料庫 {}", cfg.db.display());
    let server = Server::http(addr).map_err(|e| anyhow::anyhow!("無法監聽 {addr}：{e}"))?;
    println!("fincial 網頁版：http://{addr}/（資料庫 {}；{}）", cfg.db.display(), if cfg.password.is_some() { "需要密碼" } else { "僅限本機" });
    println!("iPhone：在同一個 Wi-Fi 用 Safari 開啟 http://<這台電腦的 IP>:{}/，再按「分享 → 加入主畫面」", addr.port());
    let cfg = Arc::new(cfg);
    for req in server.incoming_requests() {
        let cfg = Arc::clone(&cfg);
        std::thread::spawn(move || respond(req, &cfg));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(password: Option<&str>) -> Config {
        Config { db: PathBuf::from("/不存在/fincial.db"), password: password.map(String::from) }
    }

    #[test]
    fn basic_auth_and_base64() {
        // "user:秘密" 的 base64
        assert_eq!(base64_decode("dXNlcjrnp5jlr4Y=").unwrap(), "user:秘密".as_bytes());
        assert!(authorized(Some("Basic dXNlcjrnp5jlr4Y="), "秘密"));
        assert!(!authorized(Some("Basic dXNlcjrnp5jlr4Y="), "秘"));
        assert!(!authorized(Some("Bearer x"), "秘密"));
        assert!(!authorized(None, "秘密"));
        assert!(constant_time_eq(b"abc", b"abc") && !constant_time_eq(b"abc", b"abcd") && !constant_time_eq(b"", b"a"));
    }

    #[test]
    fn routes_assets_auth_and_errors() {
        let open = cfg(None);
        let page = route(&open, "GET", "/", None, b"");
        assert_eq!((page.status, page.content_type), (200, "text/html; charset=utf-8"));
        assert!(String::from_utf8_lossy(&page.body).contains("fincial 風險工具"));
        assert_eq!(route(&open, "GET", "/app.js?v=1", None, b"").status, 200);
        assert_eq!(route(&open, "GET", "/../Cargo.toml", None, b"").status, 404);
        assert_eq!(route(&open, "DELETE", "/", None, b"").status, 405);
        assert_eq!(route(&open, "POST", "/api/nope", None, b"").status, 404);
        // 資料庫不存在：回 500 與說明，而不是讓程式當掉
        let r = route(&open, "POST", "/api/risk", None, b"");
        assert_eq!(r.status, 500);
        assert_eq!(route(&open, "POST", "/api/decision", None, b"{bad json").status, 500);

        let locked = cfg(Some("秘密"));
        assert_eq!(route(&locked, "GET", "/", None, b"").status, 401);
        assert_eq!(route(&locked, "POST", "/api/risk", Some("Basic dXNlcjp4"), b"").status, 401);
        assert_eq!(route(&locked, "GET", "/", Some("Basic dXNlcjrnp5jlr4Y="), b"").status, 200);
    }

    #[test]
    fn chart_compare_reads_file_next_to_db() {
        // 檔案不存在：回空物件（頁面顯示「還沒有資料」），不是錯誤
        let missing = route(&cfg(None), "POST", "/api/chart_compare", None, b"");
        assert_eq!((missing.status, missing.body.as_slice()), (200, b"{}".as_slice()));
        let dir = std::env::temp_dir().join(format!("fincial-chart-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(fincial_app::CHART_COMPARE_FILE), r#"{"as_of":"2026-12-02","stocks":{}}"#).unwrap();
        let open = Config { db: dir.join("fincial.db"), password: None };
        let r = route(&open, "POST", "/api/chart_compare", None, b"");
        std::fs::remove_dir_all(&dir).unwrap();
        assert_eq!(r.status, 200);
        assert!(String::from_utf8_lossy(&r.body).contains("2026-12-02"));
    }

    #[test]
    fn gzip_and_etag() {
        let get = |w: &Wire, name: &str| w.headers.iter().find(|(n, _)| *n == name).map(|(_, v)| v.clone());
        let js = || route(&cfg(None), "GET", "/app.js", None, b"");
        let size = js().body.len();

        let w = encode(js(), Some("gzip, deflate, br, zstd"), None);
        assert_eq!((w.status, get(&w, "Content-Encoding").as_deref()), (200, Some("gzip")));
        assert_eq!(get(&w, "Vary").as_deref(), Some("Accept-Encoding"));
        assert!(w.body.len() < size / 2, "{} → {}", size, w.body.len());
        let mut plain = Vec::new();
        flate2::read::GzDecoder::new(&w.body[..]).read_to_end(&mut plain).unwrap();
        assert_eq!(plain, js().body);

        // 版本標記沒變：304、沒有內容；變了就照常送
        let tag = get(&w, "ETag").unwrap();
        let same = encode(js(), Some("gzip"), Some(&tag));
        assert_eq!((same.status, same.body.len(), get(&same, "Content-Encoding")), (304, 0, None));
        assert_eq!(encode(js(), Some("gzip"), Some("W/\"0\"")).status, 200);
        assert_eq!(encode(js(), None, Some(tag.trim_start_matches("W/"))).status, 304);

        // 不接受 gzip、圖片、太小：原樣送出
        assert_eq!(encode(js(), None, None).body.len(), size);
        assert_eq!(encode(js(), Some("gzip;q=0, br"), None).body.len(), size);
        let png = encode(route(&cfg(None), "GET", "/icon.png", None, b""), Some("gzip"), None);
        assert_eq!((get(&png, "Content-Encoding"), get(&png, "Vary")), (None, None));
        assert_eq!(get(&encode(Reply::text(404, "找不到"), Some("gzip"), None), "Content-Encoding"), None);

        // 資料（API）：壓縮、不加版本標記、不留快取；要密碼時附上驗證標頭
        let big = Reply::json(&vec!["一段重複的資料"; 500]);
        let api = encode(big, Some("gzip"), None);
        assert_eq!((get(&api, "Content-Encoding").as_deref(), get(&api, "ETag")), (Some("gzip"), None));
        assert_eq!(get(&api, "Cache-Control").as_deref(), Some("no-store"));
        let locked = encode(route(&cfg(Some("秘密")), "GET", "/", None, b""), Some("gzip"), None);
        assert_eq!((locked.status, get(&locked, "ETag")), (401, None));
        assert!(get(&locked, "WWW-Authenticate").is_some());

        assert!(accepts_gzip(Some("*")) && accepts_gzip(Some("GZIP")) && accepts_gzip(Some("br, gzip;q=0.5")));
        assert!(!accepts_gzip(None) && !accepts_gzip(Some("br")) && !accepts_gzip(Some("gzip;q=0, *")) && !accepts_gzip(Some("*;q=0")));
    }

    #[test]
    fn refuses_lan_without_password() {
        let err = run(cfg(None), "0.0.0.0:0").unwrap_err().to_string();
        assert!(err.contains("FINCIAL_WEB_PASSWORD"), "{err}");
        assert!(run(cfg(Some("")), "0.0.0.0:0").is_err(), "空密碼也不行");
    }
}

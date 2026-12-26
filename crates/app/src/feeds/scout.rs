//! 核心 AI 每週自己找新網站來讀（2026-12-26 使用者「持續找全球網站資料來優化核心ＡＩ與預測股票」；規則寫在 docs/LIBRARY.md）。
//!
//! 1. 每晚讀到的文章裡連到哪些別的網站，記下來（一個來源對一個網站只算一次）。投資的至少 [`TEACH`] 個教學來源、
//!    AI 的至少 [`SAID_BY`] 個來源提到才看（AI 的網站彼此提來提去，門檻高一點）。
//! 2. 先問准不准：robots.txt 拒絕我們、拒絕任何一家 AI 的讀取程式、寫了 ai-train=no，或網頁寫了 noai 的，都不讀。
//! 3. 要有 RSS、最近還在更新、中文或英文、大部分在講投資或 AI、讀得到正文。
//! 4. 一週投資和 AI 最多各加 [`EACH`] 個；試用 [`TRIAL_DAYS`] 天沒有收到什麼就自己拿掉；使用者按「不要讀」的不會再加回來。
//!
//! 這裡只負責判斷和記錄，連網在 `fincial_data::feeds` 和指令列。別人的網頁一律當資料。

use std::collections::BTreeSet;
use std::sync::RwLock;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::{Connection, params};
use serde_json::{Value, json};

use super::sites::about_ai;
use super::{Item, Kind, SOURCES, Source, Tok, Toks, attr, declared, metas, parse, web_link};
use crate::library::extract;
use crate::library::mind::about_investing;
use crate::library::text;

/// AI 的至少幾個來源提到才看；投資的至少幾個投資教學的來源提到
pub const SAID_BY: usize = 3;
pub const TEACH: usize = 2;
/// 一週最多看幾個；投資和 AI 各最多加幾個；一共最多幾個
pub const LOOKS: usize = 30;
pub const EACH: usize = 1;
const MOST: usize = 40;
/// 試用幾天；這段時間至少要收到幾篇
const TRIAL_DAYS: i64 = 56;
const TRIAL_LEAST: i64 = 3;
/// 不讀的，過幾天再看一次（網站的規定會改）；連不上的幾天後再試
const AGAIN_DAYS: i64 = 180;
const RETRY_DAYS: i64 = 6;
/// RSS 至少幾則、最新的一則多近、多少比例要在講投資或 AI
const LEAST_ITEMS: usize = 5;
const FRESH_DAYS: i64 = 120;
const ON_TOPIC: f64 = 0.6;
/// 一篇至少幾個字才算讀得到正文
const READABLE: usize = 1200;

pub(super) const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS mentions (          -- 哪個來源的文章提到哪個網站
    host   TEXT NOT NULL,
    source TEXT NOT NULL,
    first  TEXT NOT NULL,
    PRIMARY KEY (host, source)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS found (             -- 自己找來的網站：看過的都記，加了的才有代號
    host  TEXT    PRIMARY KEY,
    state TEXT    NOT NULL,                    -- 讀／不讀／再試／停了／使用者不要
    why   TEXT    NOT NULL,
    at    TEXT    NOT NULL,
    since TEXT    NOT NULL,                    -- 哪天開始讀
    key   TEXT    NOT NULL,
    name  TEXT    NOT NULL,
    url   TEXT    NOT NULL,
    hosts TEXT    NOT NULL,                    -- 可以抓哪些網站（空白隔開）
    kind  TEXT    NOT NULL,
    pages INTEGER NOT NULL                     -- 1＝RSS 沒有全文，要再到原網頁讀
) STRICT;
CREATE TABLE IF NOT EXISTS scouts (at TEXT PRIMARY KEY, looked INTEGER NOT NULL, added INTEGER NOT NULL) STRICT;
";

/// 不用看的：社群、誰都能貼看法的平台、影音、購物、期刊和要付錢的新聞（網站本身和它的子網域）。真的能不能讀還是看 robots.txt
const SKIP: &str = "google.com goo.gl youtube.com youtu.be twitter.com x.com t.co facebook.com fb.com instagram.com threads.net linkedin.com lnkd.in reddit.com bsky.app \
    mastodon.social tiktok.com pinterest.com whatsapp.com t.me telegram.org line.me discord.com discord.gg slack.com zoom.us github.com githubusercontent.com gitlab.com huggingface.co \
    wikipedia.org wikimedia.org archive.org archive.ph amazon.com amzn.to apple.com spotify.com soundcloud.com medium.com doi.org arxiv.org ssrn.com sciencedirect.com springer.com \
    link.springer.com wiley.com tandfonline.com oup.com jstor.org nature.com science.org ieee.org acm.org researchgate.net openreview.net semanticscholar.org nytimes.com wsj.com \
    bloomberg.com ft.com reuters.com cnbc.com economist.com forbes.com businessinsider.com theguardian.com washingtonpost.com bbc.com bbc.co.uk cnn.com theinformation.com w3.org \
    feedburner.com wordpress.org wordpress.com gravatar.com creativecommons.org eventbrite.com patreon.com gumroad.com buymeacoffee.com ko-fi.com paypal.com stripe.com notion.site \
    notion.so typeform.com mailchi.mp list-manage.com beehiiv.com substack.com substackcdn.com cloudfront.net cloudflare.com googleapis.com gstatic.com imgur.com giphy.com bit.ly \
    tinyurl.com ow.ly buff.ly tradingview.com investing.com seekingalpha.com stocktwits.com quora.com ptt.cc cnyes.com twse.com.tw tpex.org.tw taifex.com.tw openai.com chatgpt.com claude.ai example.com";
/// 平台上一個人一個子網域的部落格：平台本身不看，子網域可以
const BLOGS: &[&str] = &["substack.com", "wordpress.com", "beehiiv.com"];

/// 這個網站值不值得看：公開的網域名稱、不在 [`SKIP`]、不是已經在讀的
fn worth(host: &str, known: &BTreeSet<String>) -> bool {
    let end = host.rsplit('.').next().unwrap_or("");
    let public = host.contains('.')
        && host.len() <= 80
        && host.split('.').all(|p| !p.is_empty() && p.chars().all(|c| c.is_ascii_alphanumeric() || c == '-'))
        && end.chars().all(|c| c.is_ascii_alphabetic())
        && !["local", "localhost", "internal", "lan", "home", "test", "invalid", "onion", "arpa"].contains(&end);
    let under = |p: &str| host == p || host.strip_suffix(p).is_some_and(|h| h.ends_with('.'));
    let blog = BLOGS.iter().any(|p| host != *p && under(p));
    public && !known.contains(host) && (blog || !SKIP.split_whitespace().any(under))
}

fn plain(host: &str) -> &str {
    host.strip_prefix("www.").unwrap_or(host)
}

/// 一個 https 網址的網站（小寫、去掉 www.）
fn host_of(url: &str) -> Option<String> {
    let h = url.strip_prefix("https://")?.split(['/', '?', '#']).next()?.to_ascii_lowercase();
    (!h.contains(['@', ':'])).then(|| plain(&h).to_string()).filter(|h| !h.is_empty())
}

/// 一份 RSS 或一頁網頁裡連到哪些網站（RSS 的內文常常把 `<` 寫成 `&lt;`，先還原）
pub fn mentioned(bytes: &[u8]) -> BTreeSet<String> {
    let (s, _) = extract::decode_text(bytes, declared(bytes).as_deref());
    let s = super::without(&extract::decode_entities(&s).replace("<![CDATA[", " ").replace("]]>", " "), &["script", "style", "nav", "aside", "footer"]);
    let hosts = Toks { s: &s, at: 0 }.filter_map(|t| match t {
        Tok::Open { name, tag, .. } if name.eq_ignore_ascii_case("a") => attr(tag, "href").and_then(|h| host_of(&h)),
        _ => None,
    });
    hosts.collect()
}

fn known() -> BTreeSet<String> {
    SOURCES.iter().flat_map(|s| s.hosts).map(|h| plain(h).to_string()).collect()
}

/// 記下一個來源提到哪些網站（只記投資教學和 AI 研究的；新聞連到的多半是廣告）
pub fn note(con: &Connection, src: &Source, hosts: &BTreeSet<String>, at: &str) -> Result<()> {
    if !matches!(src.kind, Kind::Article | Kind::Ai) {
        return Ok(());
    }
    let known = known();
    let mut q = con.prepare_cached("INSERT OR IGNORE INTO mentions VALUES (?1, ?2, ?3)")?;
    for h in hosts.iter().filter(|h| worth(h, &known) && !src.hosts.iter().any(|x| plain(x) == h.as_str())) {
        q.execute(params![h, src.key, &at[..10]])?;
    }
    Ok(())
}

/// 別人推薦的網站
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub host: String,
    /// 哪些來源提到它
    pub by: Vec<String>,
    /// 提到它的多半是哪一種來源
    pub kind: Kind,
}

/// 要看的網站：投資教學推薦的和 AI 研究推薦的輪流，各自最多來源提到的在前
pub fn candidates(con: &Connection, today: NaiveDate) -> Result<Vec<Candidate>> {
    let mut q = con.prepare(
        "SELECT m.host, group_concat(m.source, ' '), f.state, f.at FROM mentions m LEFT JOIN found f ON f.host = m.host
         GROUP BY m.host HAVING count(*) >= ?1 ORDER BY count(*) DESC, m.host",
    )?;
    let rows = q.query_map([TEACH as i64], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, Option<String>>(2)?, r.get::<_, Option<String>>(3)?)))?;
    let known = known();
    let (mut invest, mut ai) = (Vec::new(), Vec::new());
    for r in rows {
        let (host, by, state, at) = r?;
        let age = at.and_then(|a| a.get(..10)?.parse::<NaiveDate>().ok()).map_or(i64::MAX, |a| (today - a).num_days());
        let look = match state.as_deref() {
            None => true,
            Some("再試") => age >= RETRY_DAYS,
            Some("不讀" | "停了") => age >= AGAIN_DAYS,
            _ => false,
        };
        if look && worth(&host, &known) {
            let from: Vec<&Source> = by.split(' ').filter_map(super::source).collect();
            let teach = from.iter().filter(|s| s.kind == Kind::Article).count();
            let kind = if teach * 2 >= from.len() { Kind::Article } else { Kind::Ai };
            if (kind == Kind::Article && teach < TEACH) || (kind == Kind::Ai && from.len() < SAID_BY) {
                continue;
            }
            let one = Candidate { host, by: from.iter().map(|s| s.name.to_string()).collect(), kind };
            if kind == Kind::Article { invest.push(one) } else { ai.push(one) }
        }
    }
    let (mut a, mut b, mut out) = (invest.into_iter(), ai.into_iter(), Vec::new());
    loop {
        let two = [a.next(), b.next()];
        if two.iter().all(Option::is_none) {
            return Ok(out);
        }
        out.extend(two.into_iter().flatten());
    }
}

/// 該不該找了：上一次找是 6 天多以前，而且已經讀過文章
pub fn due(con: &Connection, today: NaiveDate) -> Result<bool> {
    let last: Option<String> = con.query_row("SELECT max(at) FROM scouts", [], |r| r.get(0))?;
    let any: bool = con.query_row("SELECT EXISTS (SELECT 1 FROM mentions)", [], |r| r.get(0))?;
    Ok(any && last.and_then(|a| a.get(..10)?.parse::<NaiveDate>().ok()).is_none_or(|a| (today - a).num_days() >= 7))
}

// ---------------------------------------------------------------- 准不准讀

/// 各家 AI 的讀取程式：網站拒絕其中一個，就當作不想給 AI 讀
const AI_BOTS: &[&str] = &[
    "gptbot", "chatgpt-user", "oai-searchbot", "claudebot", "claude-web", "claude-user", "anthropic-ai", "ccbot", "google-extended", "applebot-extended", "perplexitybot", "bytespider",
    "meta-externalagent", "cohere-ai", "ai2bot", "diffbot", "omgili", "amazonbot",
];

/// robots.txt 准不准讀這些路徑。`Err`＝不准的原因
pub fn robots(txt: &str, paths: &[&str]) -> Result<(), String> {
    let mut groups: Vec<(Vec<String>, Vec<(bool, String)>)> = Vec::new();
    let mut naming = false;
    for line in txt.lines() {
        let line = line.split('#').next().unwrap_or("").trim();
        let Some((k, v)) = line.split_once(':') else { continue };
        let (k, v) = (k.trim().to_ascii_lowercase(), v.trim());
        match k.as_str() {
            "user-agent" => {
                if !naming {
                    groups.push((Vec::new(), Vec::new()));
                }
                groups.last_mut().expect("剛放進去").0.push(v.to_ascii_lowercase());
                naming = true;
                continue;
            }
            "allow" | "disallow" => {
                if let (Some(g), false) = (groups.last_mut(), v.is_empty()) {
                    g.1.push((k == "allow", v.to_string()));
                }
            }
            "content-signal" | "content-usage" => {
                let v = v.to_ascii_lowercase().replace(' ', "");
                if v.contains("ai-train=no") || v.contains("train-ai=n") {
                    return Err("寫了不准拿來訓練 AI".into());
                }
            }
            _ => {}
        }
        naming = false;
    }
    let ok = |rules: &[(bool, String)], path: &str| rules.iter().filter(|r| matches(&r.1, path)).max_by_key(|r| (r.1.len(), r.0)).is_none_or(|r| r.0);
    for (who, rules) in &groups {
        if let Some(bot) = who.iter().find(|w| AI_BOTS.contains(&w.as_str()))
            && (!ok(rules, "/") || !paths.iter().all(|p| ok(rules, p)))
        {
            return Err(format!("不准 AI 的讀取程式（{bot}）"));
        }
    }
    let all: Vec<(bool, String)> = groups.iter().filter(|g| g.0.iter().any(|w| w == "*")).flat_map(|g| g.1.clone()).collect();
    if paths.iter().all(|p| ok(&all, p)) { Ok(()) } else { Err("不准程式讀".into()) }
}

/// robots.txt 的一條路徑（`*` 是任何字、`$` 是結尾）對不對得上
fn matches(rule: &str, path: &str) -> bool {
    let (rule, whole) = rule.strip_suffix('$').map_or((rule, false), |r| (r, true));
    let mut parts = rule.split('*');
    let Some(mut rest) = path.strip_prefix(parts.next().unwrap_or("")) else { return false };
    for p in parts {
        let Some(i) = rest.find(p) else { return false };
        rest = &rest[i + p.len()..];
    }
    !whole || rest.is_empty() || rule.ends_with('*')
}

/// 首頁：不准 AI 用的是 `Err`；RSS 的網址（同一個網站或它的子網域），沒有寫的猜幾個常見的
pub fn home(bytes: &[u8], host: &str) -> Result<Vec<String>, String> {
    let (html, _) = extract::decode_text(bytes, Some("utf-8"));
    let meta = metas(&html);
    if ["robots", "googlebot"].iter().any(|k| meta.get(*k).is_some_and(|v| v.to_ascii_lowercase().contains("noai"))) || meta.get("tdm-reservation").is_some_and(|v| v == "1") {
        return Err("網頁寫了不准 AI 用".into());
    }
    let mut out: Vec<String> = Vec::new();
    for t in (Toks { s: &html, at: 0 }) {
        let Tok::Open { name, tag, .. } = t else { continue };
        let kind = attr(tag, "type").unwrap_or_default().to_ascii_lowercase();
        if !name.eq_ignore_ascii_case("link") || !["application/rss+xml", "application/atom+xml"].contains(&kind.as_str()) {
            continue;
        }
        let Some(href) = attr(tag, "href").map(|h| extract::decode_entities(&h)) else { continue };
        let url = if href.starts_with('/') && !href.starts_with("//") { format!("https://{host}{href}") } else { web_link(&href.replacen("http://", "https://", 1)) };
        let title = attr(tag, "title").unwrap_or_default().to_ascii_lowercase();
        if !url.contains("comments") && !title.contains("comments") && !title.contains("迴響") && host_of(&url).is_some_and(|h| h == plain(host) || h.ends_with(&format!(".{}", plain(host)))) && !out.contains(&url) {
            out.push(url);
        }
    }
    if out.is_empty() {
        out = ["/feed/", "/rss.xml", "/feed.xml", "/atom.xml", "/index.xml"].iter().map(|p| format!("https://{host}{p}")).collect();
    }
    out.truncate(5);
    Ok(out)
}

// ---------------------------------------------------------------- 試讀

/// 試讀一份 RSS 的結果
#[derive(Debug, Clone, PartialEq)]
pub struct Trial {
    pub kind: Kind,
    pub name: String,
    /// RSS 沒有全文：要再抓這一篇網頁，看讀不讀得到
    pub page: Option<String>,
    items: usize,
    share: f64,
}

/// 一則講的是投資還是 AI（標題、簡介、內文開頭）
fn topic(it: &Item) -> (bool, bool) {
    let t = format!("{} {} {} {}", it.title, it.summary, it.tags.join(" "), it.body.chars().take(1500).collect::<String>());
    (about_investing(&t), about_ai(&t))
}

pub fn judge(bytes: &[u8], host: &str, today: NaiveDate) -> Result<Trial, String> {
    let items = parse(bytes)?;
    if items.len() < LEAST_ITEMS {
        return Err(format!("RSS 只有 {} 則", items.len()));
    }
    let newest = items.iter().filter_map(|i| i.published.get(..10)?.parse::<NaiveDate>().ok()).max();
    if newest.is_none_or(|d| (today - d).num_days() > FRESH_DAYS) {
        return Err(newest.map_or("看不出什麼時候寫的".into(), |d| format!("很久沒更新了（最新的是 {d}）")));
    }
    let all: String = items.iter().map(|i| format!("{}{}", i.title, i.summary)).collect();
    let letters = all.chars().filter(|c| c.is_alphabetic()).count().max(1);
    let ours = all.chars().filter(|c| c.is_ascii_alphabetic() || ('\u{4e00}'..='\u{9fff}').contains(c)).count();
    let kana = all.chars().filter(|c| ('\u{3040}'..='\u{30ff}').contains(c)).count();
    if ours * 10 < letters * 9 || kana * 20 > letters || (all.is_ascii() && !english(&all)) {
        return Err("不是中文或英文".into());
    }
    let (mut invest, mut ai) = (0, 0);
    for (a, b) in items.iter().map(topic) {
        invest += usize::from(a);
        ai += usize::from(b);
    }
    let (kind, n) = if invest >= ai { (Kind::Article, invest) } else { (Kind::Ai, ai) };
    let share = n as f64 / items.len() as f64;
    if share < ON_TOPIC {
        return Err(format!("講投資的 {invest} 則、講 AI 的 {ai} 則（一共 {} 則），題目不夠近", items.len()));
    }
    let long = items.iter().filter(|i| i.body.chars().count() >= READABLE).count();
    let page = (long * 2 < items.len()).then(|| items.iter().find(|i| i.link.starts_with("https://")).map(|i| i.link.clone()));
    if page == Some(None) {
        return Err("RSS 沒有全文，也沒有連結".into());
    }
    let title = channel(bytes).filter(|t| !t.is_empty()).unwrap_or_else(|| host.to_string());
    Ok(Trial { kind, name: text::clip(&title, 30), page: page.flatten(), items: items.len(), share })
}

/// 全是英文字母的，常見的英文字要夠多（法文、西班牙文去掉重音以後也像英文）
fn english(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    let words: Vec<&str> = low.split(|c: char| !c.is_ascii_alphabetic()).filter(|w| !w.is_empty()).collect();
    let common = words.iter().filter(|w| ["the", "of", "and", "to", "in", "a", "is", "for", "on", "how", "with", "what"].contains(w)).count();
    common * 12 >= words.len()
}

/// RSS 開頭自己寫的網站名稱
fn channel(bytes: &[u8]) -> Option<String> {
    let (s, _) = extract::decode_text(bytes, declared(bytes).as_deref());
    let head = &s[..["<item", "<entry"].iter().filter_map(|p| s.find(p)).min().unwrap_or(s.len())];
    let mut toks = Toks { s: head, at: 0 };
    while let Some(t) = toks.next() {
        if let Tok::Open { name, empty: false, .. } = t
            && name.eq_ignore_ascii_case("title")
        {
            return Some(super::one_line(&super::field(&mut toks, "channel").0));
        }
    }
    None
}

/// 網頁讀不讀得到正文
pub fn readable(url: &str, bytes: &[u8]) -> bool {
    super::page_item(url, bytes).is_some_and(|i| i.body.chars().count() >= READABLE)
}

// ---------------------------------------------------------------- 記錄

/// 看完一個網站的結果
#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    /// 開始讀：RSS 的網址、試讀的結果
    Read(String, Trial),
    /// 不讀，和原因
    No(String),
    /// 連不上：下次再試
    Later(String),
}

/// 自己找來的網站的代號：網域的英數字，不和別的重複
fn new_key(con: &Connection, host: &str) -> Result<String> {
    let base: String = format!("x{}", host.chars().filter(char::is_ascii_alphanumeric).take(24).collect::<String>());
    for n in 0.. {
        let key = if n == 0 { base.clone() } else { format!("{base}{n}") };
        let used: bool = con.query_row("SELECT EXISTS (SELECT 1 FROM found WHERE key = ?1 AND host <> ?2)", [&key, host], |r| r.get(0))?;
        if !used && SOURCES.iter().all(|s| s.key != key) {
            return Ok(key);
        }
    }
    unreachable!("總有一個沒用過的")
}

/// 記下看的結果；`by`＝哪些來源提到它。回傳給人看的一句話
pub fn save(con: &Connection, host: &str, by: &[String], v: &Verdict, at: &str) -> Result<String> {
    let some = format!("{}{}", by.iter().take(3).cloned().collect::<Vec<_>>().join("、"), if by.len() > 3 { format!("等 {} 個網站", by.len()) } else { String::new() });
    let put = |state: &str, why: &str, key: &str, name: &str, url: &str, hosts: &str, kind: &str, pages: bool| {
        con.execute(
            "INSERT OR REPLACE INTO found VALUES (?1, ?2, ?3, ?4, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
            params![host, state, why, &at[..10], key, name, url, hosts, kind, pages],
        )
    };
    Ok(match v {
        Verdict::Read(url, t) => {
            let key = new_key(con, host)?;
            let feed = url.strip_prefix("https://").and_then(|u| u.split('/').next()).unwrap_or(host).to_string();
            let mut hosts: Vec<String> = vec![feed, host.to_string(), format!("www.{host}")];
            hosts.extend(t.page.as_deref().and_then(|p| Some(p.strip_prefix("https://")?.split('/').next()?.to_string())));
            let mut seen = BTreeSet::new();
            hosts.retain(|h| seen.insert(h.clone()));
            let why = format!("{some}提到它；試讀 {} 則，{:.0}% 在講{}", t.items, 100.0 * t.share, if t.kind == Kind::Article { "投資" } else { " AI" });
            put("讀", &why, &key, &t.name, url, &hosts.join(" "), t.kind.name(), t.page.is_some())?;
            format!("加進來：{}（{host}）：{why}", t.name)
        }
        Verdict::No(why) => {
            put("不讀", why, "", "", "", "", "", false)?;
            format!("不讀 {host}：{why}")
        }
        Verdict::Later(why) => {
            let twice: bool = con.query_row("SELECT EXISTS (SELECT 1 FROM found WHERE host = ?1 AND state = '再試')", [host], |r| r.get(0))?;
            put(if twice { "不讀" } else { "再試" }, &if twice { format!("兩次都{why}") } else { why.clone() }, "", "", "", "", "", false)?;
            if twice { format!("不讀 {host}：兩次都{why}") } else { format!("下次再試 {host}：{why}") }
        }
    })
}

/// 記下這一次找過了
pub fn done(con: &Connection, looked: usize, added: usize, at: &str) -> Result<()> {
    con.execute("INSERT OR REPLACE INTO scouts VALUES (?1, ?2, ?3)", params![at, looked as i64, added as i64])?;
    Ok(())
}

/// 自己找到的已經有幾十個，不再加了
pub fn full(con: &Connection) -> Result<bool> {
    let n: i64 = con.query_row("SELECT count(*) FROM found WHERE state = '讀'", [], |r| r.get(0))?;
    Ok(n as usize >= MOST)
}

/// 試用期滿的：這段時間幾乎沒收到文章，或最近每次都讀不到，就不讀了。回傳給人看的話
pub fn review(con: &Connection, today: NaiveDate) -> Result<Vec<String>> {
    let mut q = con.prepare("SELECT host, key, name, since FROM found WHERE state = '讀'")?;
    let rows: Vec<[String; 4]> = q.query_map([], |r| Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?]))?.collect::<rusqlite::Result<_>>()?;
    let mut out = Vec::new();
    for [host, key, name, since] in rows {
        if since.parse::<NaiveDate>().is_ok_and(|d| (today - d).num_days() < TRIAL_DAYS) {
            continue;
        }
        let from = (today - chrono::Days::new(TRIAL_DAYS as u64)).to_string();
        let kept: i64 = con.query_row("SELECT count(*) FROM items WHERE source = ?1 AND first_seen >= ?2", [&key, &from], |r| r.get(0))?;
        if kept < TRIAL_LEAST {
            let why = format!("{TRIAL_DAYS} 天只收到 {kept} 篇");
            con.execute("UPDATE found SET state = '停了', why = ?2, at = ?3 WHERE host = ?1", params![host, why, today.to_string()])?;
            out.push(format!("不再讀 {name}（{host}）：{why}"));
        }
    }
    Ok(out)
}

/// 使用者說不要讀（已經收進來的文章留著）。沒有這個代號是 false
pub fn drop(con: &Connection, key: &str, today: NaiveDate) -> Result<bool> {
    Ok(con.execute("UPDATE found SET state = '使用者不要', why = '使用者按了「不要讀」', at = ?2 WHERE key = ?1 AND key <> '' AND state = '讀'", params![key, today.to_string()])? > 0)
}

/// 自己找來的來源：每一個在記憶體裡只留一份（最多幾十個），其他地方才能和寫死的名單一樣用
static KEPT: RwLock<Vec<&'static Source>> = RwLock::new(Vec::new());

/// 讀過或正在讀的（`reading`＝只要正在讀的）
pub fn load(con: &Connection, reading: bool) -> Result<Vec<&'static Source>> {
    let mut q = con.prepare("SELECT key, name, url, hosts, kind, pages, why FROM found WHERE key <> '' AND (state = '讀' OR NOT ?1) ORDER BY since, host")?;
    let rows = q.query_map([reading], |r| Ok(([r.get::<_, String>(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(6)?], r.get::<_, bool>(5)?)))?;
    let mut out = Vec::new();
    for r in rows {
        let ([key, name, url, hosts, kind, why], pages) = r?;
        let same = |s: &&&Source| s.key == key && s.name == name && s.url == url && s.pages == pages && s.about == why;
        if let Some(s) = KEPT.read().expect("沒有人會弄壞").iter().find(same) {
            out.push(*s);
            continue;
        }
        let keep = |s: String| -> &'static str { Box::leak(s.into_boxed_str()) };
        let hosts: Vec<&'static str> = hosts.split(' ').map(|h| keep(h.to_string())).collect();
        let kind = if kind == Kind::Ai.name() { Kind::Ai } else { Kind::Article };
        let s: &'static Source = Box::leak(Box::new(Source { key: keep(key), name: keep(name), url: keep(url), hosts: Box::leak(hosts.into_boxed_slice()), kind, hourly: false, about: keep(why), pages, found: true }));
        KEPT.write().expect("沒有人會弄壞").push(s);
        out.push(s);
    }
    Ok(out)
}

pub(super) fn kept(key: &str) -> Option<&'static Source> {
    KEPT.read().expect("沒有人會弄壞").iter().rev().find(|s| s.key == key).copied()
}

/// 頁面：上次什麼時候找、還有幾個等著看、看過幾個、最近的決定
pub fn page(con: &Connection, today: NaiveDate) -> Result<Value> {
    let last: Option<String> = con.query_row("SELECT max(at) FROM scouts", [], |r| r.get(0))?;
    let n = |q: &str| con.query_row(q, [], |r| r.get::<_, i64>(0));
    let mut q = con.prepare("SELECT host, state, why, at, name FROM found ORDER BY at DESC, state = '讀' DESC, host LIMIT 40")?;
    let rows = q.query_map([], |r| {
        Ok(json!({"host": r.get::<_, String>(0)?, "state": r.get::<_, String>(1)?, "why": r.get::<_, String>(2)?, "at": r.get::<_, String>(3)?, "name": r.get::<_, String>(4)?}))
    })?;
    Ok(json!({
        "last": last, "waiting": candidates(con, today)?.len(),
        "reading": n("SELECT count(*) FROM found WHERE state = '讀'")?, "looked": n("SELECT count(*) FROM found")?, "rows": rows.collect::<rusqlite::Result<Vec<_>>>()?,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn robots_txt_is_respected() {
        let ok = |t: &str| robots(t, &["/", "/feed/"]);
        assert!(ok("").is_ok() && ok("User-agent: *\nDisallow: /private/\nAllow: /private/open.php").is_ok());
        assert_eq!(ok("User-agent: *\nDisallow: /").unwrap_err(), "不准程式讀");
        assert_eq!(ok("User-agent: *\nDisallow: /feed").unwrap_err(), "不准程式讀");
        assert!(ok("User-agent: *\nDisallow: /*.pdf$\nDisallow: /*?s=").is_ok());
        assert!(ok("User-agent: *\nContent-Signal: search=yes, ai-train=no\nAllow: /").unwrap_err().contains("訓練"));
        assert!(ok("User-agent: *\nAllow: /\n\nUser-agent: GPTBot\nUser-agent: ClaudeBot\nDisallow: /").unwrap_err().contains("gptbot"));
        assert!(ok("User-agent: GPTBot\nDisallow: /private/\nUser-agent: AhrefsBot\nDisallow: /").is_ok(), "只擋一部分、擋的是別種程式");
        assert!(ok("User-agent: *\nDisallow: /\nAllow: /$\nAllow: /feed/").is_ok(), "比較長的那一條算數");
        assert!(matches("/a*b$", "/axxb") && !matches("/a*b$", "/axxbc") && matches("/a*b", "/axxbc") && matches("/a*", "/a") && !matches("/a*z", "/ab"));
    }

    #[test]
    fn hosts_mentioned_in_a_feed() {
        let xml = br#"<?xml version="1.0"?><rss><channel><item><title>t</title><description>&lt;p&gt;See &lt;a href="https://www.good-research.org/a?x=1"&gt;this&lt;/a&gt;&lt;/p&gt;</description>
<content:encoded><![CDATA[<a href='https://blog.other.com/x'>o</a> <a href="http://plain.com/">no</a> <a href="https://user:pw@evil.com/">no</a><nav><a href="https://menu.com/">m</a></nav>]]></content:encoded></item></channel></rss>"#;
        let v: Vec<String> = mentioned(xml).into_iter().collect();
        assert_eq!(v, ["blog.other.com", "good-research.org"]);
        let known: BTreeSet<String> = ["alphaarchitect.com".to_string()].into();
        let ok = |h: &str| worth(h, &known);
        assert!(ok("good-research.org") && ok("someone.substack.com") && ok("someone.github.io"));
        for h in ["substack.com", "alphaarchitect.com", "m.youtube.com", "x.com", "localhost", "router.local", "192.168.1.1", "nodots", "a..b.com", "bad_host.com", "printer.lan"] {
            assert!(!ok(h), "{h}");
        }
        assert!(ok("netflix.com") && ok("fedex.com"), "x.com 不是它們的上一層");
    }

    #[test]
    fn a_home_page_tells_where_the_feed_is() {
        let page = |head: &str| home(format!("<html><head>{head}</head><body></body></html>").as_bytes(), "good.org");
        let v = page(r#"<link rel="alternate" type="application/rss+xml" title="Good" href="/feed/"><link rel="alternate" type="application/rss+xml" title="Good Comments Feed" href="/comments/feed/">
            <link rel="alternate" type="application/atom+xml" href="http://blog.good.org/atom.xml"><link rel="alternate" type="application/rss+xml" href="https://else.com/rss">"#).unwrap();
        assert_eq!(v, ["https://good.org/feed/", "https://blog.good.org/atom.xml"]);
        assert_eq!(page("").unwrap()[0], "https://good.org/feed/", "沒寫的猜幾個");
        assert!(page(r#"<meta name="robots" content="index, noai, noimageai">"#).is_err() && page(r#"<meta name="tdm-reservation" content="1">"#).is_err());
    }

    fn feed(n: usize, text: &str, body: &str, date: &str) -> Vec<u8> {
        let item = |k: usize| format!("<item><title>{text} {k}</title><link>https://good.org/{k}</link><guid>{k}</guid><pubDate>{date}</pubDate><description>{text}</description><content:encoded><![CDATA[<p>{body}</p>]]></content:encoded></item>");
        format!("<?xml version=\"1.0\"?><rss version=\"2.0\"><channel><title>Good Research</title>{}</channel></rss>", (0..n).map(item).collect::<String>()).into_bytes()
    }

    #[test]
    fn a_feed_has_to_be_fresh_and_on_topic() {
        let (now, date) = (day("2026-12-26"), "Mon, 21 Dec 2026 08:00:00 GMT");
        let invest = "How the stock market prices volatility and the return of a portfolio";
        let long = format!("{invest}. ").repeat(20);
        let t = judge(&feed(8, invest, &long, date), "good.org", now).unwrap();
        assert_eq!((t.kind, t.name.as_str(), t.page.as_deref()), (Kind::Article, "Good Research", None));
        let t = judge(&feed(8, invest, "short", date), "good.org", now).unwrap();
        assert_eq!(t.page.as_deref(), Some("https://good.org/0"), "沒有全文：要看網頁");
        let ai = "Training a language model with reinforcement learning for the agents";
        assert_eq!(judge(&feed(8, ai, &format!("{ai}. ").repeat(20), date), "good.org", now).unwrap().kind, Kind::Ai);
        let no = |b: Vec<u8>| judge(&b, "good.org", now).unwrap_err();
        assert!(no(feed(3, invest, &long, date)).contains("只有 3 則"));
        assert!(no(feed(8, invest, &long, "Mon, 01 Jun 2026 08:00:00 GMT")).contains("很久沒更新"));
        assert!(no(feed(8, "The best recipe for a cake in the oven", "Mix the flour and the sugar.", date)).contains("題目"));
        assert!(no(feed(8, "Как рынок акций оценивает риск портфеля", "", date)).contains("中文或英文"));
        assert!(no(feed(8, "Como el mercado de acciones valora la volatilidad stock market portfolio", "", date)).contains("中文或英文"));
    }

    #[test]
    fn a_site_is_found_read_and_dropped() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(super::super::SCHEMA).unwrap();
        con.execute_batch(SCHEMA).unwrap();
        let (at, today) = ("2026-12-26 09:15", day("2026-12-26"));
        assert!(!due(&con, today).unwrap(), "還沒讀過文章");
        let said: BTreeSet<String> = ["scout-test.org", "youtube.com", "once.org"].map(String::from).into();
        let by = |k: &str| super::super::source(k).unwrap();
        note(&con, by("ltn"), &said, at).unwrap();
        note(&con, by("quantpedia"), &["scout-test.org".to_string()].into(), at).unwrap();
        note(&con, by("lilian"), &["scout-test.org".to_string()].into(), at).unwrap();
        assert!(candidates(&con, today).unwrap().is_empty(), "投資教學的只有一個");
        for k in ["quantpedia", "alphaarchitect", "lilian"] {
            let own = if k == "alphaarchitect" { &said } else { &["scout-test.org".to_string()].into() };
            note(&con, by(k), own, at).unwrap();
            note(&con, by(k), own, at).unwrap();
        }
        assert!(due(&con, today).unwrap());
        let c = candidates(&con, today).unwrap();
        assert_eq!((c.len(), c[0].host.as_str(), c[0].by.len(), c[0].kind), (1, "scout-test.org", 3, Kind::Article), "新聞不算；一個來源只算一次；要三個來源");
        let t = Trial { kind: Kind::Ai, name: "測試找到的".into(), page: Some("https://www.scout-test.org/a".into()), items: 10, share: 0.8 };
        let say = save(&con, "scout-test.org", &c[0].by, &Verdict::Read("https://feeds.scout-test.org/rss".into(), t), at).unwrap();
        assert!(say.contains("加進來") && say.contains("80%"));
        done(&con, 1, 1, at).unwrap();
        assert!(!due(&con, day("2027-01-01")).unwrap() && due(&con, day("2027-01-02")).unwrap());
        assert!(candidates(&con, day("2028-01-01")).unwrap().is_empty(), "正在讀的不用再看");
        let v = load(&con, true).unwrap();
        assert_eq!((v.len(), v[0].key, v[0].pages, v[0].found, v[0].kind), (1, "xscouttestorg", true, true, Kind::Ai));
        assert_eq!(v[0].hosts, ["feeds.scout-test.org", "scout-test.org", "www.scout-test.org"]);
        assert!(std::ptr::eq(load(&con, true).unwrap()[0], v[0]), "同一個只留一份");
        assert_eq!(super::super::source("xscouttestorg").unwrap().name, "測試找到的");
        // 試用期滿：收到的不夠就停
        assert!(review(&con, day("2027-02-01")).unwrap().is_empty());
        assert!(review(&con, day("2027-02-20")).unwrap()[0].contains("只收到 0 篇"));
        assert!(load(&con, true).unwrap().is_empty() && load(&con, false).unwrap().len() == 1, "停了以後，讀過的文章還叫得出名字");
        assert!(candidates(&con, day("2027-03-01")).unwrap().is_empty() && candidates(&con, day("2027-12-01")).unwrap().len() == 1);
        // 使用者說不要的，不再加回來
        con.execute("UPDATE found SET state = '讀'", []).unwrap();
        assert!(drop(&con, "xscouttestorg", today).unwrap() && !drop(&con, "xscouttestorg", today).unwrap() && !drop(&con, "", today).unwrap());
        assert!(candidates(&con, day("2029-01-01")).unwrap().is_empty());
        assert_eq!(page(&con, today).unwrap()["rows"][0]["state"], "使用者不要");
        // 連不上的隔一週再試，不讀的半年後再看
        for (v, soon, later) in [(Verdict::Later("連不上".into()), "2026-12-31", "2027-01-02"), (Verdict::No("不准".into()), "2027-03-01", "2027-07-01")] {
            save(&con, "scout-test.org", &["甲".into()], &v, at).unwrap();
            assert!(candidates(&con, day(soon)).unwrap().is_empty() && !candidates(&con, day(later)).unwrap().is_empty(), "{v:?}");
        }
        // 連兩次連不上就不再每週試
        let later = Verdict::Later("連不上網站".into());
        assert!(save(&con, "scout-test.org", &[], &later, at).unwrap().contains("下次再試"));
        assert!(save(&con, "scout-test.org", &[], &later, at).unwrap().contains("兩次都連不上網站"));
        assert!(candidates(&con, day("2027-01-20")).unwrap().is_empty());
        // 投資和 AI 的輪流
        for (h, keys) in [("ai-one.org", ["lilian", "raschka", "bair", "metr"]), ("ai-two.org", ["lilian", "raschka", "bair", "goodfire"]), ("invest-one.org", ["quantpedia", "alphaarchitect", "verdad", "lilian"])] {
            keys.iter().for_each(|k| note(&con, by(k), &[h.to_string()].into(), at).unwrap());
        }
        let v: Vec<String> = candidates(&con, today).unwrap().into_iter().map(|c| c.host).collect();
        assert_eq!(v, ["invest-one.org", "ai-one.org", "ai-two.org"]);
    }
}

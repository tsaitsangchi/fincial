//! 讀書頁「每晚自動讀的 RSS」（2026-12-24 使用者「讓讀書每晚自動讀」，選了 12 個來源；做法見 docs/LIBRARY.md）。
//! 同一天加上 9 個 AI 研究的來源（「最新的AI造AI的資料都要詳讀，並做為此核心AI進化的依據」），
//! 和 GitHub、Hugging Face 的專案、模型、論文（[`cards`]）。
//!
//! 網路的部分在 `fincial_data::feeds`（只抓名單上的網址）；這裡負責解析、去掉重複、認出講的是哪一檔股票、存檔：
//! - 公告、新聞、政策：只存標題、摘要（最多 300 個字）和原文連結，記每檔股票每天有幾則；
//! - 教學文章：另外存內文，每個來源每年合成一本「書」放進書庫，問問題時找得到。這些書不出考題，也不算「有新書」；
//! - AI 研究：和教學文章一樣，但只收和核心 AI 有關的（怎麼讓 AI 自己進步、怎麼更小更省、怎麼預測），產品消息不收。
//!
//! 存在資料庫旁的 `feeds.db`，和股市資料分開。RSS 是別人寫的：一律當資料，去掉 HTML，連結只留 http(s)。
//! **還沒有拿來預測**：來源只留最近的內容，沒有過去可以檢驗，要先累積幾個月。

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::{DateTime, FixedOffset, NaiveDate};
pub use rusqlite::Connection;
use rusqlite::{OpenFlags, OptionalExtension, params};
use serde_json::{Value, json};

use crate::library::{self, TextBook, extract, index, text};

pub mod cards;

/// 存在資料庫旁的檔名
pub const DB_FILE: &str = "feeds.db";
/// 摘要最多幾個字
const SUMMARY_CHARS: usize = 300;
/// 一篇文章最多存幾個字（避免有來源把整本書放進來）
const BODY_CHARS: usize = 60_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Notice,
    News,
    Policy,
    Article,
    Ai,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Notice => "公告",
            Kind::News => "新聞",
            Kind::Policy => "政策",
            Kind::Article => "文章",
            Kind::Ai => "AI 研究",
        }
    }
}

/// 一個 RSS 來源
#[derive(Debug, Clone, Copy)]
pub struct Source {
    pub key: &'static str,
    pub name: &'static str,
    pub url: &'static str,
    /// 只能從這些網站抓（轉址也是）
    pub hosts: &'static [&'static str],
    pub kind: Kind,
    /// 只留最近半天的來源：每小時也讀一次，不然白天的會漏掉
    pub hourly: bool,
    pub about: &'static str,
}

/// 使用者 2026-12-24 同意自動讀的來源
pub const SOURCES: &[Source] = &[
    Source {
        key: "mops",
        name: "公開資訊觀測站",
        url: "https://mopsov.twse.com.tw/nas/rss/mopsrss201001.xml",
        hosts: &["mopsov.twse.com.tw"],
        kind: Kind::Notice,
        hourly: true,
        about: "上市櫃公司的重大訊息（官方）",
    },
    Source {
        key: "yahoo",
        name: "Yahoo股市",
        url: "https://tw.stock.yahoo.com/rss?category=tw-market",
        hosts: &["tw.stock.yahoo.com"],
        kind: Kind::News,
        hourly: true,
        about: "台股動態",
    },
    Source {
        key: "cna",
        name: "中央社",
        url: "https://feeds.feedburner.com/rsscna/finance",
        hosts: &["feeds.feedburner.com"],
        kind: Kind::News,
        hourly: true,
        about: "產經證券",
    },
    Source {
        key: "ltn",
        name: "自由財經",
        url: "https://news.ltn.com.tw/rss/business.xml",
        hosts: &["news.ltn.com.tw"],
        kind: Kind::News,
        hourly: true,
        about: "財經新聞",
    },
    Source {
        key: "cbc",
        name: "中央銀行",
        url: "https://www.cbc.gov.tw/tw/rss-302-1.xml",
        hosts: &["www.cbc.gov.tw"],
        kind: Kind::Policy,
        hourly: false,
        about: "新聞稿：利率、匯率、貨幣供給",
    },
    Source {
        key: "fsc",
        name: "金管會",
        url: "https://www.fsc.gov.tw/RSS/Messages?serno=201202290009&language=chinese",
        hosts: &["www.fsc.gov.tw"],
        kind: Kind::Policy,
        hourly: false,
        about: "新聞稿：股市規定、融資融券、當沖",
    },
    Source {
        key: "statementdog",
        name: "財報狗",
        url: "https://blog.statementdog.com/blog/feed",
        hosts: &["blog.statementdog.com", "statementdog.com"],
        kind: Kind::Article,
        hourly: false,
        about: "台股財務分析教學",
    },
    Source {
        key: "stockfeel",
        name: "股感",
        url: "https://www.stockfeel.com.tw/feed/",
        hosts: &["www.stockfeel.com.tw"],
        kind: Kind::Article,
        hourly: false,
        about: "投資知識、產業、總體經濟（全文）",
    },
    Source {
        key: "footnotes",
        name: "The Footnotes Analyst",
        url: "https://www.footnotesanalyst.com/feed/",
        hosts: &["www.footnotesanalyst.com"],
        kind: Kind::Article,
        hourly: false,
        about: "怎麼看財報附註（英文，摘要）",
    },
    Source {
        key: "damodaran",
        name: "Damodaran 教授",
        url: "https://aswathdamodaran.blogspot.com/feeds/posts/default",
        hosts: &["aswathdamodaran.blogspot.com"],
        kind: Kind::Article,
        hourly: false,
        about: "公司估價（英文，全文）",
    },
    Source {
        key: "alphaarchitect",
        name: "Alpha Architect",
        url: "https://alphaarchitect.com/feed/",
        hosts: &["alphaarchitect.com"],
        kind: Kind::Article,
        hourly: false,
        about: "選股因子的研究（英文，全文）",
    },
    Source {
        key: "quantpedia",
        name: "Quantpedia",
        url: "https://quantpedia.com/feed/",
        hosts: &["quantpedia.com"],
        kind: Kind::Article,
        hourly: false,
        about: "交易策略的研究（英文，摘要）",
    },
    Source {
        key: "anthropic",
        name: "Anthropic（Claude）",
        url: "https://www.anthropic.com/sitemap.xml",
        hosts: &["www.anthropic.com"],
        kind: Kind::Ai,
        hourly: false,
        about: "研究文章全文（英文；沒有 RSS，讀網站自己列的清單，一晚最多 8 篇）",
    },
    Source {
        key: "openai",
        name: "OpenAI",
        url: "https://openai.com/news/rss.xml",
        hosts: &["openai.com"],
        kind: Kind::Ai,
        hourly: false,
        about: "研究文章的標題和簡介（英文）",
    },
    Source {
        key: "deepmind",
        name: "Google DeepMind",
        url: "https://deepmind.google/blog/rss.xml",
        hosts: &["deepmind.google"],
        kind: Kind::Ai,
        hourly: false,
        about: "研究文章的標題和簡介（英文）",
    },
    Source {
        key: "googleresearch",
        name: "Google Research",
        url: "https://research.google/blog/rss/",
        hosts: &["research.google"],
        kind: Kind::Ai,
        hourly: false,
        about: "研究文章的標題（英文）",
    },
    Source {
        key: "huggingface",
        name: "Hugging Face 文章",
        url: "https://huggingface.co/blog/feed.xml",
        hosts: &["huggingface.co"],
        kind: Kind::Ai,
        hourly: false,
        about: "開放模型的文章標題（英文）",
    },
    Source {
        key: "bair",
        name: "柏克萊 BAIR",
        url: "https://bair.berkeley.edu/blog/feed.xml",
        hosts: &["bair.berkeley.edu"],
        kind: Kind::Ai,
        hourly: false,
        about: "AI 研究文章（英文，全文）",
    },
    Source {
        key: "sakana",
        name: "Sakana AI",
        url: "https://sakana.ai/feed.xml",
        hosts: &["sakana.ai"],
        kind: Kind::Ai,
        hourly: false,
        about: "AI 造 AI 的研究（英文、日文，全文）",
    },
    Source {
        key: "arxivai",
        name: "arXiv：AI 造 AI",
        url: "https://export.arxiv.org/api/query?search_query=all:%22self-improving%22+OR+all:%22recursive+self-improvement%22+OR+all:%22automated+machine+learning%22+OR+all:%22AI+scientist%22+OR+all:%22automated+AI+research%22+OR+all:%22AI+research+agent%22+OR+all:%22AI+research+agents%22+OR+ti:AutoML+OR+ti:distillation&sortBy=submittedDate&sortOrder=descending&max_results=50",
        hosts: &["export.arxiv.org"],
        kind: Kind::Ai,
        hourly: false,
        about: "自我改進、自動研究、小模型的新論文（英文，摘要）",
    },
    Source {
        key: "arxivfinance",
        name: "arXiv：股票與選擇權",
        url: "https://export.arxiv.org/api/query?search_query=%28cat:q-fin.ST+OR+cat:q-fin.TR+OR+cat:q-fin.PM+OR+cat:q-fin.CP+OR+cat:q-fin.PR%29+AND+%28abs:stock+OR+abs:stocks+OR+abs:option+OR+abs:options+OR+abs:volatility+OR+abs:alpha%29&sortBy=submittedDate&sortOrder=descending&max_results=50",
        hosts: &["export.arxiv.org"],
        kind: Kind::Ai,
        hourly: false,
        about: "股票、選擇權、波動預測的新論文（英文，摘要）",
    },
    Source {
        key: "hfpapers",
        name: "Hugging Face 每日論文",
        url: "https://huggingface.co/api/daily_papers?limit=100",
        hosts: &["huggingface.co"],
        kind: Kind::Ai,
        hourly: false,
        about: "大家每天挑出來的新論文（英文，摘要；arXiv 已經有的不重複收）",
    },
    Source {
        key: "hfmodels",
        name: "Hugging Face 模型",
        url: "https://huggingface.co/api/models?pipeline_tag=time-series-forecasting&sort=trendingScore&direction=-1&limit=40",
        hosts: &["huggingface.co"],
        kind: Kind::Ai,
        hourly: false,
        about: "預測數列、表格、比對意思的模型說明（英文；一晚最多 8 個，只讀說明，不下載模型）",
    },
    Source {
        key: "github",
        name: "GitHub 專案",
        url: "https://api.github.com/search/repositories?q=self-improving+stars:%3E200+archived:false&sort=stars&order=desc&per_page=50",
        hosts: &["api.github.com", "raw.githubusercontent.com"],
        kind: Kind::Ai,
        hourly: false,
        about: "自我改進、量化投資、時間序列、選擇權、小模型的專案說明（英文；一晚最多 8 個，只讀說明，不下載程式）",
    },
];

/// 沒有 RSS、只有網站清單（sitemap）的來源：清單裡哪些網址是文章。文章一篇一篇抓，一晚最多 `PAGES_A_NIGHT` 篇
pub const SITEMAPS: &[(&str, &[&str])] = &[("anthropic", &["https://www.anthropic.com/research/", "https://www.anthropic.com/institute/"])];
pub const PAGES_A_NIGHT: usize = 8;

/// AI 研究只收這些題目：AI 自己進步、更小更省、預測。標題、簡介、分類、內文開頭有其中一個就收（英文比小寫）
const AI_WORDS: &[&str] = &[
    "self-improv", "recursive", "automl", "ai research", "research agent", "automated research", "auto-research", "ai scientist", "scientific discovery",
    "evolution", "evolve", "meta-learning", "architecture search", "hyperparameter", "training data", "synthetic data", "reward model", "benchmark",
    "distill", "quantiz", "compress", "embedding", "retriev", "rerank", "small model", "smaller model", "on-device", "memory", "continual learning", "sparse",
    "time series", "time-series", "forecast", "financ", "stock", "trading", "option pricing", "volatility", "calibrat", "進化", "自己改善", "自己進步",
];

/// 這一則要不要收：AI 研究以外的來源全收；arXiv 的搜尋條件已經挑過
fn wanted(src: &Source, it: &Item) -> bool {
    if src.kind != Kind::Ai || src.key.starts_with("arxiv") {
        return true;
    }
    let start: String = it.body.chars().take(1500).collect();
    let text = format!("{} {} {} {start}", it.title, it.summary, it.tags.join(" ")).to_lowercase();
    AI_WORDS.iter().any(|w| text.contains(w))
}

pub fn source(key: &str) -> Option<&'static Source> {
    SOURCES.iter().find(|s| s.key == key)
}

/// 台灣的今天
pub fn today() -> NaiveDate {
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    chrono::Utc::now().with_timezone(&tw).date_naive()
}

// ---------------------------------------------------------------- 解析

/// RSS 裡的一則
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Item {
    /// 來源給的代號（沒有就用連結），同一個來源不會重複存
    pub guid: String,
    pub link: String,
    pub title: String,
    /// 台灣時間「2026-12-24 09:21」；只有日期的來源是「2026-12-23」；看不懂是空的
    pub published: String,
    pub summary: String,
    /// 內文（一段一行；只有教學文章才存）
    pub body: String,
    pub tags: Vec<String>,
}

enum Tok<'a> {
    Open { name: &'a str, tag: &'a str, empty: bool },
    Close(&'a str),
    Text(&'a str),
    Cdata(&'a str),
}

/// XML 切成標籤和文字（CDATA 裡的 `<` 不算標籤）
struct Toks<'a> {
    s: &'a str,
    at: usize,
}

impl<'a> Iterator for Toks<'a> {
    type Item = Tok<'a>;

    fn next(&mut self) -> Option<Tok<'a>> {
        loop {
            let rest = &self.s[self.at..];
            if rest.is_empty() {
                return None;
            }
            if let Some(r) = rest.strip_prefix("<![CDATA[") {
                let (body, used) = r.find("]]>").map_or((r, rest.len()), |e| (&r[..e], e + 12));
                self.at += used;
                return Some(Tok::Cdata(body));
            }
            let skip = [("<!--", "-->"), ("<?", "?>"), ("<!", ">")].iter().find(|(a, _)| rest.starts_with(a));
            if let Some((_, end)) = skip {
                self.at += rest.find(end).map_or(rest.len(), |e| e + end.len());
                continue;
            }
            if !rest.starts_with('<') {
                let end = rest.find('<').unwrap_or(rest.len());
                self.at += end;
                return Some(Tok::Text(&rest[..end]));
            }
            // 標籤的結尾：引號裡的 > 不算
            let mut quote = None;
            let end = rest.char_indices().skip(1).find_map(|(i, c)| {
                match (quote, c) {
                    (Some(q), c) if c == q => quote = None,
                    (Some(_), _) => {}
                    (None, '"' | '\'') => quote = Some(c),
                    (None, '>') => return Some(i),
                    _ => {}
                }
                None
            });
            let Some(end) = end else {
                self.at = self.s.len();
                return None;
            };
            self.at += end + 1;
            let tag = rest[1..end].trim();
            if let Some(n) = tag.strip_prefix('/') {
                return Some(Tok::Close(n.trim()));
            }
            let empty = tag.ends_with('/');
            let tag = tag.trim_end_matches('/').trim_end();
            return Some(Tok::Open { name: tag.split_whitespace().next().unwrap_or(""), tag, empty });
        }
    }
}

/// 標籤裡的屬性值
fn attr(tag: &str, key: &str) -> Option<String> {
    let mut rest = tag;
    while let Some(i) = rest.find(key) {
        let before = rest[..i].chars().last().is_some_and(char::is_whitespace);
        let after = rest[i + key.len()..].trim_start();
        if before && let Some(v) = after.strip_prefix('=') {
            let v = v.trim_start();
            let q = v.chars().next().filter(|c| *c == '"' || *c == '\'')?;
            return v[1..].find(q).map(|e| extract::decode_entities(&v[1..1 + e]));
        }
        rest = &rest[i + key.len()..];
    }
    None
}

/// 一個欄位的內容；`true`＝連這一則的結尾也讀掉了（來源少寫結尾標籤）
fn field(toks: &mut Toks, item: &str) -> (String, bool) {
    let mut out = String::new();
    let mut depth = 0usize;
    while let Some(t) = toks.next() {
        match t {
            Tok::Text(t) => out.push_str(&extract::decode_entities(t)),
            Tok::Cdata(t) => out.push_str(t),
            Tok::Open { tag, empty, .. } => {
                depth += usize::from(!empty);
                out.push_str(&format!("<{tag}>"));
            }
            Tok::Close(n) if n.eq_ignore_ascii_case(item) => return (out, true),
            Tok::Close(_) if depth == 0 => return (out, false),
            Tok::Close(n) => {
                depth -= 1;
                out.push_str(&format!("</{n}>"));
            }
        }
    }
    (out, true)
}

/// 網頁內容變成文字，一段一行（標題前面的 # 拿掉）
fn lines(html: &str) -> Vec<String> {
    let (t, _) = extract::html_to_text(html);
    t.lines()
        .map(|l| l.trim().trim_start_matches('#').trim())
        // WordPress 每一則最後的「The post … appeared first on …」
        .filter(|l| !l.is_empty() && !(l.starts_with("The post ") && l.contains(" appeared first on ")) && !l.contains(" was originally published at "))
        .map(str::to_string)
        .collect()
}

/// 網站內的連結（`/xxx/`；Sakana 這樣寫）補上網站
fn full_link(src: &Source, link: &str) -> String {
    if link.starts_with('/') { format!("https://{}{link}", src.hosts[0]) } else { link.to_string() }
}

/// 一行的文字（標題、分類）：有 HTML 才當 HTML 拆
fn one_line(s: &str) -> String {
    let s = extract::decode_entities(s);
    let html = s.match_indices('<').any(|(i, _)| s[i + 1..].starts_with(|c: char| c.is_ascii_alphabetic() || c == '/'));
    let t = if html { lines(&s).join(" ") } else { s };
    t.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn web_link(s: &str) -> String {
    let s = extract::decode_entities(s.trim());
    let site = s.starts_with("https://") || s.starts_with("http://") || (s.starts_with('/') && !s.starts_with("//"));
    let ok = site && !s.contains(char::is_whitespace) && !s.contains(['"', '<', '>', '\\']);
    if ok { s } else { String::new() }
}

/// 時間換成台灣時間；「00:00:00 GMT」的來源其實只有日期
fn taiwan_time(s: &str) -> String {
    let s = s.trim();
    let Some(t) = DateTime::parse_from_rfc2822(s).ok().or_else(|| DateTime::parse_from_rfc3339(s).ok()) else {
        return NaiveDate::parse_from_str(s.get(..10).unwrap_or(""), "%Y-%m-%d").map(|d| d.to_string()).unwrap_or_default();
    };
    if t.offset().local_minus_utc() == 0 && t.time() == chrono::NaiveTime::MIN {
        return t.date_naive().to_string();
    }
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    t.with_timezone(&tw).format("%Y-%m-%d %H:%M").to_string()
}

/// XML 開頭寫的編碼（`encoding="big5"`）
fn declared(bytes: &[u8]) -> Option<String> {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(200)]).to_lowercase();
    let head = head.split("?>").next()?.to_string();
    attr(&head, "encoding")
}

/// 解析 RSS 2.0 或 Atom；不是 RSS（例如網站回了錯誤頁）是錯誤
pub fn parse(bytes: &[u8]) -> Result<Vec<Item>, String> {
    let (xml, _) = extract::decode_text(bytes, declared(bytes).as_deref());
    let mut toks = Toks { s: &xml, at: 0 };
    let mut out = Vec::new();
    let mut feed = false;
    while let Some(t) = toks.next() {
        let Tok::Open { name, empty, .. } = t else { continue };
        let n = name.to_ascii_lowercase();
        match n.as_str() {
            "rss" | "feed" | "rdf:rdf" => feed = true,
            "item" | "entry" if feed && !empty => out.extend(read_item(&mut toks, &n)),
            _ => {}
        }
    }
    if feed { Ok(out) } else { Err("網站回的不是 RSS（可能是錯誤頁）".into()) }
}

fn read_item(toks: &mut Toks, item: &str) -> Option<Item> {
    let mut it = Item::default();
    let (mut content, mut description) = (String::new(), String::new());
    let mut dates: [String; 2] = Default::default();
    while let Some(t) = toks.next() {
        match t {
            Tok::Close(n) if n.eq_ignore_ascii_case(item) => break,
            Tok::Open { name, tag, empty } => {
                let name = name.to_ascii_lowercase();
                let rel = attr(tag, "rel").unwrap_or_else(|| "alternate".into());
                let href = attr(tag, "href");
                let (v, end) = if empty { (String::new(), false) } else { field(toks, item) };
                match name.as_str() {
                    "title" => it.title = one_line(&v),
                    "link" => {
                        let l = web_link(href.as_deref().unwrap_or(&v));
                        if rel == "alternate" && it.link.is_empty() {
                            it.link = l;
                        }
                    }
                    "guid" | "id" => it.guid = extract::decode_entities(v.trim()),
                    "pubdate" | "published" | "dc:date" => dates[0] = taiwan_time(&v),
                    "updated" => dates[1] = taiwan_time(&v),
                    "description" | "summary" => description = v,
                    "content:encoded" | "content" => content = v,
                    "category" => it.tags.push(one_line(&attr(tag, "term").unwrap_or(v))),
                    _ => {}
                }
                if end {
                    break;
                }
            }
            _ => {}
        }
    }
    it.published = dates.into_iter().find(|d| !d.is_empty()).unwrap_or_default();
    if it.link.is_empty() {
        it.link = web_link(&it.guid);
    }
    if it.guid.is_empty() {
        it.guid = if it.link.is_empty() { format!("{:016x}", index::fnv(&format!("{}|{}", it.title, it.published))) } else { it.link.clone() };
    }
    let short = lines(&description);
    let long = lines(&content);
    it.summary = text::clip(&if short.is_empty() { &long } else { &short }.join(" "), SUMMARY_CHARS);
    let body = if long.iter().map(String::len).sum::<usize>() > short.iter().map(String::len).sum::<usize>() { long } else { short };
    it.body = clip_lines(body);
    it.tags.retain(|t| !t.is_empty() && !t.chars().all(|c| c.is_ascii_alphanumeric() && !c.is_ascii_alphabetic()));
    (!it.title.is_empty()).then_some(it)
}

fn clip_lines(v: Vec<String>) -> String {
    let mut n = 0;
    v.into_iter()
        .take_while(|l| {
            n += l.chars().count();
            n <= BODY_CHARS
        })
        .collect::<Vec<_>>()
        .join("\n")
}

// ---------------------------------------------------------------- 講的是哪一檔股票

/// 兩、三個字的公司名稱裡，其實是常用字的（書庫裡 25 段以上有這兩個字，2026-12-24 算）：文章裡有代號才算
const COMMON: &str = include_str!("feeds_common.txt");

/// 新聞常用、和證券清單寫法不同的名稱
const ALIASES: &[(&str, &str)] = &[
    ("台積", "2330"),
    ("臺積電", "2330"),
    ("日月光", "3711"),
    ("世界先進", "5347"),
    ("台灣大哥大", "3045"),
    ("中華汽車", "2204"),
    ("統一企業", "1216"),
    ("大同公司", "2371"),
    ("創意電子", "3443"),
    ("高力熱處理", "8996"),
    ("合庫", "5880"),
];

/// 名稱前面、後面接這些字時，講的是別的東西（陽明山、東南亞、李長榮、表達方式…）
const NOT_BEFORE: &[(&str, &[&str])] = &[
    ("南亞", &["東"]),
    ("長榮", &["李"]),
    ("長興", &["湖"]),
    ("中鋼", &["華"]),
    ("達方", &["表", "到", "送"]),
    ("立達", &["設", "成", "建", "創"]),
    ("聯電", &["關"]),
];
const NOT_AFTER: &[(&str, &[&str])] = &[
    ("陽明", &["山", "交", "大", "醫"]),
    ("南亞", &["洲", "國", "區", "各", "諸", "地", "市場", "與中東", "及中東"]),
    ("新唐", &["人", "書"]),
    ("台灣大", &["學", "選", "盤", "廠", "型", "多", "幅", "量", "舉", "道", "樓", "地", "陸", "戰", "漲", "跌", "企業"]),
    ("長榮", &["大"]),
    ("長興", &["街", "島", "縣"]),
    ("第一金", &["屬", "額"]),
    ("可成", &["為", "立", "長", "熟", "就", "功"]),
    ("力成", &["長", "本", "為"]),
    ("精誠", &["所", "合", "團"]),
    ("達明", &["確", "年"]),
    ("達方", &["式", "向", "法"]),
    ("美時", &["間", "代"]),
    ("雄獅", &["少"]),
];

/// 從文字認出股票：證券清單的名稱（長的先比）和括號裡的代號
#[derive(Default)]
pub struct Names {
    /// 名稱第一個字 → （名稱, 代號, 要有代號才算）；長的在前
    by_first: HashMap<char, Vec<(Vec<char>, String, bool)>>,
    label: HashMap<String, String>,
}

/// 清單上的名稱拿掉「-KY」「*」這類記號
fn base_name(name: &str) -> &str {
    name.split(['-', '*', '＊']).next().unwrap_or(name).trim()
}

impl Names {
    pub fn new(list: impl IntoIterator<Item = (String, String)>) -> Self {
        let common: HashSet<&str> = COMMON.split_whitespace().collect();
        let mut n = Names::default();
        let mut add = |name: &str, id: &str, strict: bool| {
            let c: Vec<char> = name.chars().collect();
            if c.len() >= 2 {
                n.by_first.entry(c[0]).or_default().push((c, id.to_string(), strict));
            }
        };
        // 指數（TAIEX、TPEx）不是股票
        let list: Vec<(String, String)> = list.into_iter().filter(|(id, _)| id.starts_with(|c: char| c.is_ascii_digit())).collect();
        let ids: HashSet<&str> = list.iter().map(|(id, _)| id.as_str()).collect();
        for (name, id) in ALIASES.iter().filter(|(_, id)| ids.contains(id)) {
            add(name, id, false);
        }
        for (id, name) in &list {
            let base = base_name(name);
            add(base, id, common.contains(base));
        }
        for v in n.by_first.values_mut() {
            // 長的先比；一樣長時照放進去的順序（別名在前）
            v.sort_by_key(|x| std::cmp::Reverse(x.0.len()));
        }
        n.label = list.into_iter().collect();
        n
    }

    /// 主資料庫的證券清單
    pub fn load(db: &Path) -> Result<Self> {
        let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
        con.busy_timeout(Duration::from_secs(30))?;
        // 下市的不算：名稱常和現在的公司、一般的字混在一起（日月光、「其中壽險」的中壽）
        let mut q = con.prepare("SELECT stock_id, name FROM securities WHERE stock_id NOT IN (SELECT stock_id FROM delistings) ORDER BY stock_id")?;
        let list: Vec<(String, String)> = q.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        Ok(Self::new(list))
    }

    pub fn has(&self, id: &str) -> bool {
        self.label.contains_key(id)
    }

    /// 文字裡講到的股票（照出現的順序，不重複）
    pub fn find(&self, text: &str) -> Vec<String> {
        let c: Vec<char> = text.chars().collect();
        let mut out: Vec<String> = Vec::new();
        let mut push = |id: &str| {
            if !out.iter().any(|x| x == id) {
                out.push(id.to_string());
            }
        };
        let mut i = 0;
        while i < c.len() {
            if c[i] == '(' || c[i] == '（' {
                let end = (i + 1..c.len().min(i + 40)).find(|&j| c[j] == ')' || c[j] == '）');
                if let Some(e) = end {
                    for id in codes(&c[i + 1..e]) {
                        // 「(2026)」多半是年份：前面要正好是這家公司的名稱
                        let year = id.parse::<u32>().is_ok_and(|y| (1900..2100).contains(&y));
                        if self.label.get(&id).is_some_and(|name| !year || ends_with(&c[..i], base_name(name))) {
                            push(&id);
                        }
                    }
                }
                i += 1;
                continue;
            }
            let hit = self.by_first.get(&c[i]).and_then(|v| v.iter().find(|(n, _, _)| c[i..].starts_with(n)));
            let Some((name, id, strict)) = hit else {
                i += 1;
                continue;
            };
            let end = i + name.len();
            let word: String = name.iter().collect();
            let around = |list: &[(&str, &[&str])], near: &str, f: fn(&str, &str) -> bool| list.iter().any(|(n, x)| *n == word && x.iter().any(|x| f(near, x)));
            let (before, after): (String, String) = (c[i.saturating_sub(4)..i].iter().collect(), c[end..c.len().min(end + 4)].iter().collect());
            let wrong = around(NOT_BEFORE, &before, |s, x| s.ends_with(x)) || around(NOT_AFTER, &after, |s, x| s.starts_with(x));
            // 常用字的名稱：後面要接著它的代號，例如「創意(3443)」「創意 3443」
            let coded = || {
                let rest: String = c[end..c.len().min(end + 12)].iter().collect();
                rest.trim_start_matches(['(', '（', ' ', '-', 'K', 'Y', '*']).starts_with(id.as_str())
            };
            if !wrong && (!strict || coded()) {
                push(id);
            }
            i = if wrong { i + 1 } else { end };
        }
        out
    }
}

fn ends_with(c: &[char], name: &str) -> bool {
    let n: Vec<char> = name.chars().collect();
    let c: Vec<char> = c.iter().copied().filter(|x| !x.is_whitespace()).collect();
    !n.is_empty() && c.ends_with(&n)
}

/// 括號裡的股票代號：「2330」「2330-TW」「2330、2303」「TW:2330」
fn codes(inside: &[char]) -> Vec<String> {
    let s: String = inside.iter().collect();
    s.split(['、', ',', '，', '/', ';', '；', ' ', ':', '：'])
        .filter_map(|p| {
            let p = p.trim();
            let code: String = p.chars().take_while(char::is_ascii_alphanumeric).collect();
            let digits = code.chars().take_while(char::is_ascii_digit).count();
            let rest = &p[code.len()..];
            let tail_ok = rest.is_empty() || ["-tw", ".tw", "-two", "-ky"].iter().any(|t| rest.to_ascii_lowercase().starts_with(t));
            ((4..=6).contains(&digits) && code.len() <= digits + 1 && tail_ok).then_some(code)
        })
        .collect()
}

// ---------------------------------------------------------------- 存檔

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS items (
    id         INTEGER PRIMARY KEY,
    source     TEXT NOT NULL,
    guid       TEXT NOT NULL,
    published  TEXT NOT NULL,   -- 台灣時間；只有日期的來源只有日期
    day        TEXT NOT NULL,   -- 哪一天的（沒寫時間的用讀到的那天）
    title      TEXT NOT NULL,
    summary    TEXT NOT NULL,
    link       TEXT NOT NULL,
    first_seen TEXT NOT NULL,   -- 什麼時候讀到
    UNIQUE (source, guid)
) STRICT;
CREATE INDEX IF NOT EXISTS items_day ON items (day);
CREATE INDEX IF NOT EXISTS items_seen ON items (first_seen);
CREATE TABLE IF NOT EXISTS item_stocks (
    stock_id TEXT    NOT NULL,
    item     INTEGER NOT NULL REFERENCES items (id),
    PRIMARY KEY (stock_id, item)
) STRICT, WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS item_stocks_item ON item_stocks (item);
CREATE TABLE IF NOT EXISTS articles (          -- 教學文章的內文
    item    INTEGER PRIMARY KEY REFERENCES items (id),
    book    TEXT NOT NULL,                     -- 放在書庫的哪一本
    chapter TEXT NOT NULL,                     -- 書裡的章名（標題，太長的截短）
    tags    TEXT NOT NULL,
    body    TEXT NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS articles_book ON articles (book, chapter);
CREATE TABLE IF NOT EXISTS books (             -- 合成好放進書庫的書
    id      TEXT PRIMARY KEY,
    hash    TEXT NOT NULL,
    made_at TEXT NOT NULL
) STRICT;
CREATE TABLE IF NOT EXISTS reads (             -- 每一次讀的紀錄
    source TEXT    NOT NULL,
    at     TEXT    NOT NULL,
    items  INTEGER NOT NULL,
    added  INTEGER NOT NULL,
    gap    INTEGER NOT NULL,                   -- 1＝上次讀到的已經不在清單上，中間可能漏了幾則
    error  TEXT    NOT NULL
) STRICT;
CREATE INDEX IF NOT EXISTS reads_source ON reads (source, at);
CREATE TABLE IF NOT EXISTS pages (             -- 網站清單上看過的文章（收不收都記，不再抓）
    url    TEXT    PRIMARY KEY,
    source TEXT    NOT NULL,
    at     TEXT    NOT NULL,
    kept   INTEGER NOT NULL
) STRICT;
";

pub fn open(dir: &Path) -> Result<Connection> {
    let mut con = Connection::open(dir.join(DB_FILE)).context("無法開啟 feeds.db")?;
    con.busy_timeout(Duration::from_secs(30))?;
    con.execute_batch(SCHEMA)?;
    merge_notices(&mut con)?;
    Ok(con)
}

/// 只讀；還沒讀過任何來源是 None
fn open_read(dir: &Path) -> Result<Option<Connection>> {
    let p = dir.join(DB_FILE);
    if !p.exists() {
        return Ok(None);
    }
    let con = Connection::open_with_flags(p, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    con.busy_timeout(Duration::from_secs(10))?;
    let ready: Option<i64> = con.query_row("SELECT 1 FROM sqlite_master WHERE name = 'reads'", [], |r| r.get(0)).optional()?;
    Ok(ready.map(|_| con))
}

/// 讀一個來源的結果
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Saved {
    pub items: usize,
    pub added: usize,
    pub gap: bool,
}

/// 公開資訊觀測站的標題是「(2330)台積電-重大訊息」，主旨在摘要：換成「台積電（2330）：主旨」。回傳（代號, 標題）
fn notice(it: &Item) -> Option<(String, String)> {
    let rest = it.title.strip_prefix('(')?;
    let (code, name) = rest.split_once(')')?;
    let name = name.trim().trim_end_matches("-重大訊息").trim();
    let subject = if it.summary.is_empty() { "重大訊息" } else { it.summary.as_str() };
    (code.len() >= 4 && code.chars().all(|c| c.is_ascii_alphanumeric())).then(|| (code.to_string(), format!("{name}（{code}）：{subject}")))
}

/// 重大訊息的代號：公司、日期、幾點幾分幾秒、主旨。網站給的代號（連結）裡有「清單上第幾則」（`i=34&h340=…&h341=…`），
/// 清單一變就全部不同，2026-12-24 上線後每小時把同一則又存一次
fn notice_guid(link: &str) -> Option<String> {
    let q: Vec<(&str, &str)> = link.split_once('?')?.1.split('&').filter_map(|p| p.split_once('=')).collect();
    let i = q.iter().find(|p| p.0 == "i")?.1;
    let get = |k: &str| q.iter().find(|p| p.0 == format!("h{i}{k}")).map(|p| p.1).filter(|v| !v.is_empty());
    let (code, day, time, subject) = (get("1")?, get("2")?, get("3")?, get("4")?);
    Some(format!("{code}|{day}|{time}|{:016x}", index::fnv(subject)))
}

/// 以前存重複的重大訊息只留最早的一則（開檔時做一次，做過就沒有要做的）
fn merge_notices(con: &mut Connection) -> Result<usize> {
    let old: Vec<(i64, String)> = con
        .prepare("SELECT id, guid FROM items WHERE source = 'mops' AND guid LIKE 'http%' ORDER BY id")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    if old.is_empty() {
        return Ok(0);
    }
    let tx = con.transaction()?;
    let mut gone = 0;
    for (id, link) in old {
        let Some(guid) = notice_guid(&link) else { continue };
        if tx.execute("UPDATE OR IGNORE items SET guid = ?1 WHERE id = ?2", params![guid, id])? == 0 {
            tx.execute("DELETE FROM item_stocks WHERE item = ?1", [id])?;
            tx.execute("DELETE FROM items WHERE id = ?1", [id])?;
            gone += 1;
        }
    }
    tx.commit()?;
    Ok(gone)
}

/// 文章在書裡的章名：書的標題一行最多 60 個字，太長的截短（完整標題寫在內文第一行）
fn chapter_name(title: &str) -> String {
    text::clip(title.trim_start_matches('#').trim(), 56)
}

/// 每個來源每年一本
fn book_id(source: &str, seen: &str) -> String {
    format!("{}{source}{}", library::FEED_PREFIX, &seen[..4])
}

/// 存一個來源這次讀到的；已經有的不重複存。`at`＝現在（台灣時間「2026-12-24 22:30」）
pub fn save(con: &mut Connection, src: &Source, items: &[Item], names: &Names, at: &str) -> Result<Saved> {
    let items: Vec<&Item> = items.iter().filter(|it| wanted(src, it)).collect();
    let tx = con.transaction()?;
    let known: i64 = tx.query_row("SELECT count(*) FROM items WHERE source = ?1", [src.key], |r| r.get(0))?;
    let mut added = 0;
    // 照時間先後存（清單通常是新的在前）：書裡的章節順序就是時間順序
    let mut order: Vec<&Item> = items.iter().rev().copied().collect();
    order.sort_by(|a, b| a.published.cmp(&b.published));
    for it in order {
        let own = (src.kind == Kind::Notice).then(|| notice(it)).flatten();
        let (title, summary) = match &own {
            Some((_, t)) => (t.as_str(), ""),
            None => (it.title.as_str(), it.summary.as_str()),
        };
        // 同一篇論文，arXiv 和 Hugging Face 都有時只留先讀到的
        if let Some(paper) = cards::paper_id(&it.link) {
            let twin = tx
                .query_row(
                    "SELECT 1 FROM items WHERE source <> ?1 AND (link LIKE ?2 OR link LIKE ?3) LIMIT 1",
                    params![src.key, format!("%arxiv.org/abs/{paper}%"), format!("%huggingface.co/papers/{paper}")],
                    |_| Ok(()),
                )
                .optional()?;
            if twin.is_some() {
                continue;
            }
        }
        let day = if it.published.is_empty() { &at[..10] } else { &it.published[..10] };
        let guid = own.as_ref().and_then(|_| notice_guid(&it.link)).unwrap_or_else(|| it.guid.clone());
        let new = tx.execute(
            "INSERT OR IGNORE INTO items (source, guid, published, day, title, summary, link, first_seen) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
            params![src.key, guid, it.published, day, title, summary, full_link(src, &it.link), at],
        )?;
        if new == 0 {
            continue;
        }
        added += 1;
        let id = tx.last_insert_rowid();
        let stocks = match &own {
            Some((code, _)) => vec![code.clone()],
            // 外國的 AI 文章不會講台股；日文的「世界」也不是股票
            None if src.kind == Kind::Ai => Vec::new(),
            None => names.find(&format!("{title}\n{summary}")),
        };
        for s in stocks {
            tx.execute("INSERT OR IGNORE INTO item_stocks (stock_id, item) VALUES (?1, ?2)", params![s, id])?;
        }
        if matches!(src.kind, Kind::Article | Kind::Ai) {
            tx.execute(
                "INSERT INTO articles (item, book, chapter, tags, body) VALUES (?1, ?2, ?3, ?4, ?5)",
                params![id, book_id(src.key, at), chapter_name(title), it.tags.join("、"), it.body],
            )?;
        }
    }
    let gap = known > 0 && !items.is_empty() && added == items.len();
    tx.execute("INSERT INTO reads VALUES (?1, ?2, ?3, ?4, ?5, '')", params![src.key, at, items.len() as i64, added as i64, gap])?;
    tx.commit()?;
    Ok(Saved { items: items.len(), added, gap })
}

/// 網站清單（sitemap.xml）：（網址, 最後更新）
pub fn sitemap(bytes: &[u8]) -> Result<Vec<(String, String)>, String> {
    let (xml, _) = extract::decode_text(bytes, declared(bytes).as_deref());
    let mut toks = Toks { s: &xml, at: 0 };
    let (mut out, mut ok) = (Vec::new(), false);
    while let Some(t) = toks.next() {
        let Tok::Open { name, empty: false, .. } = t else { continue };
        match name.to_ascii_lowercase().as_str() {
            "urlset" => ok = true,
            "loc" if ok => out.push((web_link(&field(&mut toks, "url").0), String::new())),
            "lastmod" if ok => {
                let at = field(&mut toks, "url").0.trim().to_string();
                if let Some(l) = out.last_mut() {
                    l.1 = at;
                }
            }
            _ => {}
        }
    }
    if ok { Ok(out) } else { Err("網站回的不是清單（可能是錯誤頁）".into()) }
}

/// 清單裡還沒看過的文章，新的在前，一次最多 `PAGES_A_NIGHT` 篇
pub fn pages_due(con: &Connection, list: &[(String, String)], under: &[&str]) -> Result<Vec<String>> {
    let mut v: Vec<&(String, String)> = list.iter().filter(|(u, _)| under.iter().any(|p| u.starts_with(p) && u.len() > p.len())).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut out = Vec::new();
    for (u, _) in v {
        if con.query_row("SELECT 1 FROM pages WHERE url = ?1", [u], |_| Ok(())).optional()?.is_none() {
            out.push(u.clone());
            if out.len() == PAGES_A_NIGHT {
                break;
            }
        }
    }
    Ok(out)
}

/// 一篇網頁文章：標題、日期、簡介、`<article>` 裡的全文；不是文章是 None
pub fn page_item(url: &str, bytes: &[u8]) -> Option<Item> {
    let (html, _) = extract::decode_text(bytes, Some("utf-8"));
    let mut meta: HashMap<String, String> = HashMap::new();
    let mut toks = Toks { s: &html, at: 0 };
    while let Some(t) = toks.next() {
        if let Tok::Open { name, tag, .. } = t
            && name.eq_ignore_ascii_case("meta")
            && let (Some(k), Some(v)) = (attr(tag, "property").or_else(|| attr(tag, "name")), attr(tag, "content"))
        {
            meta.entry(k.to_lowercase()).or_insert_with(|| extract::decode_entities(&v));
        }
    }
    let get = |k: &str| meta.get(k).map(|v| one_line(v)).unwrap_or_default();
    let start = html.find("<article")?;
    let end = html[start..].rfind("</article>").map_or(html.len(), |e| start + e);
    let body = clip_lines(lines(&html[start..end]));
    let title = get("og:title");
    (!title.is_empty() && body.chars().count() > 200).then(|| Item {
        guid: url.into(),
        link: url.into(),
        title,
        published: taiwan_time(&get("article:published_time")),
        summary: text::clip(&get("description"), SUMMARY_CHARS),
        body,
        tags: Vec::new(),
    })
}

/// 這一篇看過了：`kept`＝有收進來（題目無關的也記，下次不再抓）
pub fn save_page(con: &Connection, src: &Source, url: &str, at: &str, it: Option<&Item>) -> Result<()> {
    con.execute("INSERT OR REPLACE INTO pages VALUES (?1, ?2, ?3, ?4)", params![url, src.key, at, it.is_some_and(|i| wanted(src, i))])?;
    Ok(())
}

/// 這次沒讀到（連不上、內容不對）
pub fn save_error(con: &Connection, src: &Source, error: &str, at: &str) -> Result<()> {
    con.execute("INSERT INTO reads VALUES (?1, ?2, 0, 0, 0, ?3)", params![src.key, at, text::clip(error, 200)])?;
    Ok(())
}

/// 備份：這些來源只留最近的內容，丟了就抓不回來。寫到 `to`（完整的一份，不是正在用的檔）；還沒讀過就不用備份
pub fn backup(dir: &Path, to: &Path) -> Result<bool> {
    let Some(con) = open_read(dir)? else { return Ok(false) };
    let _ = std::fs::remove_file(to);
    con.execute("VACUUM INTO ?1", [to.to_string_lossy()])?;
    Ok(true)
}

// ---------------------------------------------------------------- 教學文章放進書庫

/// 一篇文章寫成書裡的一章
fn chapter_text(source: &str, title: &str, chapter: &str, published: &str, tags: &str, body: &str) -> String {
    let mut s = format!("# {chapter}\n\n");
    if title != chapter {
        s.push_str(title);
        s.push_str("\n\n");
    }
    s.push_str(&format!("來源：{source}{}{published}。", if published.is_empty() { "" } else { "，" }));
    if !tags.is_empty() {
        s.push_str(&format!("分類：{tags}。"));
    }
    s.push_str("\n\n");
    for l in body.lines() {
        // 文章裡的小標題不要變成另一章
        if text::is_heading(l) {
            s.push_str(&format!("【{l}】\n\n"));
        } else {
            s.push_str(l);
            s.push_str("\n\n");
        }
    }
    s
}

/// 教學文章有新的就把那一本書重寫一次放進書庫；沒有新文章的不動。使用者拿掉的書不會再放回去。回傳更新了哪幾本
pub fn update_books(dir: &Path, con: &Connection, at: &str) -> Result<Vec<String>> {
    let mut ids = con.prepare("SELECT DISTINCT book FROM articles ORDER BY book")?;
    let ids: Vec<String> = ids.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    let mut books: Vec<(TextBook, String)> = Vec::new();
    for id in ids {
        let mut q = con.prepare(
            "SELECT i.source, i.title, a.chapter, i.published, a.tags, a.body FROM articles a JOIN items i ON i.id = a.item WHERE a.book = ?1 ORDER BY i.id",
        )?;
        let rows: Vec<[String; 6]> =
            q.query_map([&id], |r| Ok([r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?]))?.collect::<rusqlite::Result<_>>()?;
        let Some(src) = rows.first().and_then(|r| source(&r[0])) else { continue };
        let body: String = rows.iter().map(|r| chapter_text(src.name, &r[1], &r[2], &r[3], &r[4], &r[5])).collect();
        let hash = format!("{:016x}", index::fnv(&body));
        let made: Option<String> = con.query_row("SELECT hash FROM books WHERE id = ?1", [&id], |r| r.get(0)).optional()?;
        if made.as_ref() == Some(&hash) || (made.is_some() && !library::in_catalog(dir, &id)) {
            continue;
        }
        let year = id[id.len() - 4..].to_string();
        books.push((TextBook { id, name: format!("RSS：{} {year} 年", src.name), method: "RSS 文章".into(), text: body, facts: Vec::new() }, hash));
    }
    let made = library::put_texts(dir, books.iter().map(|b| &b.0))?;
    for (b, hash) in &books {
        con.execute(
            "INSERT INTO books VALUES (?1, ?2, ?3) ON CONFLICT (id) DO UPDATE SET hash = excluded.hash, made_at = excluded.made_at",
            params![b.id, hash, at],
        )?;
    }
    Ok(made)
}

/// 書庫搜尋結果的「看原文」：這一章是哪一篇文章
pub fn article_link(dir: &Path, book: &str, chapter: &str) -> Option<String> {
    if !library::is_feed(book) {
        return None;
    }
    let con = open_read(dir).ok()??;
    con.query_row(
        "SELECT i.link FROM articles a JOIN items i ON i.id = a.item WHERE a.book = ?1 AND a.chapter = ?2 ORDER BY i.id DESC LIMIT 1",
        [book, chapter],
        |r| r.get(0),
    )
    .optional()
    .ok()?
    .filter(|l: &String| !l.is_empty())
}

// ---------------------------------------------------------------- 頁面

/// 頁面一次最多列幾則
const PAGE_ITEMS: usize = 60;

fn item_rows(con: &Connection, filter: &str, args: &[&dyn rusqlite::ToSql], labels: &HashMap<String, String>) -> Result<Vec<Value>> {
    let sql = format!(
        "SELECT i.id, i.source, i.published, i.day, i.title, i.summary, i.link, i.first_seen,
                coalesce((SELECT group_concat(stock_id) FROM item_stocks s WHERE s.item = i.id), '')
         FROM items i WHERE {filter} ORDER BY CASE WHEN i.published = '' THEN i.first_seen ELSE i.published END DESC, i.id DESC LIMIT {PAGE_ITEMS}"
    );
    let mut q = con.prepare(&sql)?;
    let rows = q.query_map(args, |r| {
        let (key, published, stocks): (String, String, String) = (r.get(1)?, r.get(2)?, r.get(8)?);
        let src = source(&key);
        Ok(json!({
            "id": r.get::<_, i64>(0)?, "source": src.map_or(key.as_str(), |s| s.name), "kind": src.map_or("", |s| s.kind.name()),
            "at": if published.is_empty() { r.get::<_, String>(3)? } else { published }, "title": r.get::<_, String>(4)?,
            "summary": r.get::<_, String>(5)?, "link": r.get::<_, String>(6)?,
            "stocks": stocks.split(',').filter(|s| !s.is_empty()).map(|s| json!({"id": s, "name": labels.get(s)})).collect::<Vec<_>>(),
        }))
    })?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// 讀書頁「每晚自動讀的 RSS」：每個來源最近讀的情形、今天各檔幾則、最新的幾則。`today`＝台灣日期
pub fn page(dir: &Path, names: &Names, today: NaiveDate) -> Result<Value> {
    let con = open_read(dir)?;
    let today = today.to_string();
    let mut sources = Vec::new();
    for s in SOURCES {
        let (mut last, mut total, mut fresh) = (Value::Null, 0i64, 0i64);
        if let Some(con) = &con {
            last = con
                .query_row("SELECT at, items, added, gap, error FROM reads WHERE source = ?1 ORDER BY at DESC, rowid DESC LIMIT 1", [s.key], |r| {
                    Ok(json!({"at": r.get::<_, String>(0)?, "items": r.get::<_, i64>(1)?, "added": r.get::<_, i64>(2)?, "gap": r.get::<_, i64>(3)? == 1, "error": r.get::<_, String>(4)?}))
                })
                .optional()?
                .unwrap_or(Value::Null);
            total = con.query_row("SELECT count(*) FROM items WHERE source = ?1", [s.key], |r| r.get(0))?;
            fresh = con.query_row("SELECT count(*) FROM items WHERE source = ?1 AND day = ?2", [s.key, &today], |r| r.get(0))?;
        }
        sources.push(json!({
            "key": s.key, "name": s.name, "kind": s.kind.name(), "about": s.about, "url": s.url, "hourly": s.hourly,
            "last": last, "total": total, "today": fresh,
        }));
    }
    let Some(con) = con else {
        return Ok(json!({"sources": sources, "items": [], "stocks": [], "today": today}));
    };
    let mut q = con.prepare(
        "SELECT s.stock_id, sum(i.source = 'mops'), sum(i.source <> 'mops') FROM item_stocks s JOIN items i ON i.id = s.item
         WHERE i.day = ?1 GROUP BY s.stock_id ORDER BY count(*) DESC, s.stock_id LIMIT 30",
    )?;
    let stocks: Vec<Value> = q
        .query_map([&today], |r| {
            let id: String = r.get(0)?;
            Ok(json!({"id": id, "name": names.label.get(&id), "notices": r.get::<_, i64>(1)?, "news": r.get::<_, i64>(2)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!({"sources": sources, "items": item_rows(&con, "1", &[], &names.label)?, "stocks": stocks, "today": today}))
}

/// 找一檔股票（代號或名稱）、一個關鍵字，或一種來源（公告、新聞、政策、文章）的最新幾則
pub fn find(dir: &Path, names: &Names, q: &str, kind: &str) -> Result<Value> {
    let Some(con) = open_read(dir)? else {
        return Ok(json!({"items": []}));
    };
    let q = q.trim();
    let keys: Vec<&str> = SOURCES.iter().filter(|s| kind.is_empty() || s.kind.name() == kind).map(|s| s.key).collect();
    let within = format!("i.source IN ({})", keys.iter().map(|k| format!("'{k}'")).collect::<Vec<_>>().join(","));
    if q.is_empty() {
        return Ok(json!({"items": item_rows(&con, &within, &[], &names.label)?}));
    }
    // 代號或名稱認得出來的：列那一檔；其他當關鍵字找標題和摘要
    let id = if names.has(q) { Some(q.to_string()) } else { names.label.iter().filter(|(_, n)| base_name(n) == q || n.as_str() == q).map(|(id, _)| id.clone()).min() };
    let items = match &id {
        Some(id) => item_rows(&con, &format!("{within} AND i.id IN (SELECT item FROM item_stocks WHERE stock_id = ?1)"), &[id], &names.label)?,
        None => item_rows(&con, &format!("{within} AND (instr(lower(i.title), ?1) > 0 OR instr(lower(i.summary), ?1) > 0)"), &[&q.to_lowercase()], &names.label)?,
    };
    Ok(json!({"items": items, "stock": id.as_ref().map(|id| json!({"id": id, "name": names.label.get(id)}))}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Names {
        let list = [
            ("2330", "台積電"), ("2303", "聯電"), ("1303", "南亞"), ("2408", "南亞科"), ("2609", "陽明"), ("3443", "創意"), ("5347", "世界"),
            ("2327", "國巨*"), ("3045", "台灣大"), ("1216", "統一"), ("2912", "統一超"), ("2025", "千興"), ("5269", "祥碩"), ("2603", "長榮"),
            ("2618", "長榮航"), ("6669", "緯穎"), ("8227", "巨有科技"), ("6415", "矽力*-KY"), ("3711", "日月光投控"), ("8163", "達方"), ("TAIEX", "加權指數"),
        ];
        Names::new(list.map(|(a, b)| (a.to_string(), b.to_string())))
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fincial-feeds-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn sources_are_https_and_unique() {
        let keys: HashSet<&str> = SOURCES.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), 24);
        assert!(SITEMAPS.iter().all(|(k, _)| source(k).is_some_and(|s| s.kind == Kind::Ai)));
        for (k, urls) in cards::LISTS {
            let s = source(k).expect("清單要有來源");
            assert_eq!(urls[0], s.url, "第一份清單就是來源的網址");
            assert!(urls.iter().all(|u| s.hosts.iter().any(|h| u.starts_with(&format!("https://{h}/")))), "{k}");
        }
        for s in SOURCES {
            let host = s.url.strip_prefix("https://").and_then(|u| u.split('/').next()).unwrap();
            assert!(s.hosts.contains(&host), "{}：網址的網站要在名單上", s.key);
            assert!(s.key.chars().all(|c| c.is_ascii_lowercase()), "代號會變成書的代號");
        }
    }

    #[test]
    fn reads_an_rss_feed() {
        let xml = r#"<?xml version="1.0" encoding="UTF-8"?><rss version="2.0" xmlns:content="x"><channel><title>測試</title>
<item><title><![CDATA[甲公司 &amp; 乙公司 <b>合作</b>]]></title><link>https://news.example.com/a?x=1&amp;y=2</link>
<guid isPermaLink="false">A-1</guid><pubDate>Thu, 24 Dec 2026 01:21:48 GMT</pubDate><category><![CDATA[總經]]></category><category>540</category>
<description><![CDATA[<p>第一句。</p><p>The post <a href="x">甲</a> appeared first on <a href="y">乙</a>.</p>]]></description>
<content:encoded><![CDATA[<h2>小標題</h2><p>內文第一段，比較長一點。</p><script>alert(1)</script><p>內文第二段。</p>]]></content:encoded></item>
<item><title>Fund&#8217;s &lt;5% rule</title><link>javascript:alert(1)</link><pubDate>Wed, 23 Dec 2026 00:00:00 GMT</pubDate></item>
</channel></rss>"#;
        let v = parse(xml.as_bytes()).unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(v[0].title, "甲公司 & 乙公司 合作");
        assert_eq!(v[0].link, "https://news.example.com/a?x=1&y=2");
        assert_eq!((v[0].guid.as_str(), v[0].published.as_str()), ("A-1", "2026-12-24 09:21"));
        assert_eq!(v[0].summary, "第一句。");
        assert_eq!(v[0].body, "小標題\n內文第一段，比較長一點。\n內文第二段。");
        assert_eq!(v[0].tags, ["總經"]);
        assert_eq!(v[1].title, "Fund’s <5% rule");
        assert_eq!((v[1].link.as_str(), v[1].published.as_str()), ("", "2026-12-23"), "不是網頁的連結不留；只有日期就只寫日期");
        assert_eq!(v[1].guid.len(), 16, "沒有代號也沒有連結：用標題和時間算一個");
        assert!(parse(b"<html><body>error</body></html>").is_err());
    }

    #[test]
    fn reads_an_atom_feed() {
        let xml = r#"<?xml version='1.0' encoding='UTF-8'?><feed xmlns='http://www.w3.org/2005/Atom'><id>tag:x</id><title>Blog</title>
<entry><id>tag:x,post-1</id><published>2026-12-04T12:22:25.789-05:00</published><updated>2026-12-10T16:30:27.205-05:00</updated>
<category scheme="s" term="Valuation"/><title type='text'>Risk &amp; Return</title>
<content type='html'>&lt;p&gt;Price is what you pay.&lt;/p&gt;</content>
<link rel='replies' href='https://blog.example.com/comments'/><link rel='alternate' type='text/html' href='https://blog.example.com/post-1' title='T'/></entry></feed>"#;
        let v = parse(xml.as_bytes()).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!((v[0].title.as_str(), v[0].link.as_str()), ("Risk & Return", "https://blog.example.com/post-1"));
        assert_eq!(v[0].published, "2026-12-05 01:22", "換成台灣時間");
        assert_eq!((v[0].body.as_str(), v[0].summary.as_str()), ("Price is what you pay.", "Price is what you pay."));
        assert_eq!(v[0].tags, ["Valuation"]);
    }

    #[test]
    fn a_site_list_gives_the_newest_unread_pages() {
        let xml = r#"<?xml version="1.0"?><urlset><url><loc>https://a.example.com/research/old</loc><lastmod>2026-01-02T00:00:00Z</lastmod></url>
<url><loc>https://a.example.com/research/new?x=1&amp;y=2</loc><lastmod>2026-12-20T00:00:00Z</lastmod></url>
<url><loc>https://a.example.com/research/</loc><lastmod>2026-12-24T00:00:00Z</lastmod></url><url><loc>https://a.example.com/shop/x</loc></url></urlset>"#;
        let v = sitemap(xml.as_bytes()).unwrap();
        assert_eq!(v.len(), 4);
        assert!(sitemap(b"<html>no</html>").is_err());
        let d = folder("pages");
        let con = open(&d).unwrap();
        let under = &["https://a.example.com/research/"];
        assert_eq!(pages_due(&con, &v, under).unwrap(), ["https://a.example.com/research/new?x=1&y=2", "https://a.example.com/research/old"], "清單頁自己不算文章");
        save_page(&con, source("anthropic").unwrap(), "https://a.example.com/research/new?x=1&y=2", "2026-12-24 22:30", None).unwrap();
        assert_eq!(pages_due(&con, &v, under).unwrap(), ["https://a.example.com/research/old"], "看過的不再抓，收不收都一樣");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_web_page_becomes_an_article() {
        let long = "Agents can now propose, run and check experiments on their own. ".repeat(5);
        let html = format!(
            r#"<html><head><meta property="og:title" content="Small models &amp; memory"/><meta name="description" content="A short note."/>
<meta property="article:published_time" content="2026-12-21T00:00:00.000Z"/></head><body><nav>選單</nav><article><h2>Start</h2><p>{long}</p><script>x()</script></article><footer>頁尾</footer></body></html>"#
        );
        let it = page_item("https://a.example.com/research/new", html.as_bytes()).unwrap();
        assert_eq!((it.title.as_str(), it.published.as_str(), it.summary.as_str()), ("Small models & memory", "2026-12-21", "A short note."));
        assert!(it.body.starts_with("Start\nAgents can now") && !it.body.contains("選單") && !it.body.contains("頁尾") && !it.body.contains("x()"));
        assert!(page_item("https://a.example.com/x", b"<html><body>404</body></html>").is_none());
    }

    #[test]
    fn ai_sources_keep_what_helps_the_core_ai() {
        let s = source("openai").unwrap();
        let it = |t: &str, d: &str| Item { title: t.into(), summary: d.into(), ..Item::default() };
        assert!(wanted(s, &it("Agents that improve agents", "Recursive self-improvement in practice")));
        assert!(wanted(s, &it("A smaller embedding model", "")));
        assert!(!wanted(s, &it("A new office in Paris", "We are hiring.")));
        assert!(wanted(source("mops").unwrap(), &it("A new office in Paris", "")), "其他來源全收");
        assert!(wanted(source("arxivai").unwrap(), &it("Anything", "")), "搜尋時已經挑過");
        assert_eq!(full_link(source("sakana").unwrap(), "/post-1/"), "https://sakana.ai/post-1/");
        assert_eq!(web_link("//evil.example.com/x"), "");
    }

    #[test]
    fn finds_the_stocks_a_text_talks_about() {
        let n = names();
        let f = |s: &str| n.find(s);
        assert_eq!(f("台積電、聯電法說會"), ["2330", "2303"]);
        assert_eq!(f("南亞科營收創高"), ["2408"], "長的名稱先比，不會變成南亞");
        assert_eq!(f("東南亞需求回升，陽明山賞花"), Vec::<String>::new());
        assert_eq!(f("南亞、陽明漲停"), ["1303", "2609"]);
        assert_eq!(f("南亞市場、李長榮科技、表達方式、加權指數"), Vec::<String>::new());
        assert_eq!(f("日月光法說、達方營收"), ["3711", "8163"]);
        assert_eq!(f("這個創意很好，世界都在看，統一口徑"), Vec::<String>::new(), "常用字的名稱沒有代號不算");
        assert_eq!(f("創意(3443)和世界先進同步走揚"), ["3443", "5347"]);
        assert_eq!(f("看好個股（2330、2303、9999）"), ["2330", "2303"], "清單上沒有的代號不算");
        assert_eq!(f("緯穎 (6669-TW) 與長榮航"), ["6669", "2618"]);
        assert_eq!(f("明年(2025)展望"), Vec::<String>::new(), "年份不是代號");
        assert_eq!(f("千興(2025)公告"), ["2025"]);
        assert_eq!(f("國巨、台灣大學、台灣大哥大"), ["2327", "3045"]);
        assert_eq!(f("台積法說前，矽力-KY 走高"), ["2330", "6415"]);
    }

    fn item(guid: &str, title: &str, at: &str) -> Item {
        Item { guid: guid.into(), title: title.into(), published: at.into(), link: format!("https://a.example.com/{guid}"), summary: "摘要一句話。".into(), ..Default::default() }
    }

    #[test]
    fn saves_each_item_once_and_notices_gaps() {
        let dir = folder("save");
        let mut con = open(&dir).unwrap();
        let n = names();
        let src = source("mops").unwrap();
        let a = Item { summary: "公告董事會決議".into(), ..item("1", "(2330)台積電-重大訊息", "2026-12-24 08:00") };
        let b = Item { summary: "澄清媒體報導".into(), ..item("2", "(5269)祥碩-重大訊息", "2026-12-24 09:00") };
        assert_eq!(save(&mut con, src, &[a.clone()], &n, "2026-12-24 08:15").unwrap(), Saved { items: 1, added: 1, gap: false }, "第一次讀不算漏");
        assert_eq!(save(&mut con, src, &[b.clone(), a.clone()], &n, "2026-12-24 09:15").unwrap(), Saved { items: 2, added: 1, gap: false });
        assert_eq!(save(&mut con, src, &[b, a], &n, "2026-12-24 10:15").unwrap(), Saved { items: 2, added: 0, gap: false });
        let c = item("3", "(8227)巨有科技-重大訊息", "2026-12-24 23:00");
        assert!(save(&mut con, src, &[c], &n, "2026-12-24 23:15").unwrap().gap, "上次讀到的都不在清單上了：中間可能有漏");
        save_error(&con, source("cna").unwrap(), "連不上網站", "2026-12-24 10:15").unwrap();

        let today = NaiveDate::from_ymd_opt(2026, 12, 24).unwrap();
        let v = page(&dir, &n, today).unwrap();
        let s = |k: &str| v["sources"].as_array().unwrap().iter().find(|x| x["key"] == k).unwrap().clone();
        assert_eq!((s("mops")["total"].as_i64(), s("mops")["today"].as_i64()), (Some(3), Some(3)));
        assert_eq!(s("cna")["last"]["error"], "連不上網站");
        assert!(s("yahoo")["last"].is_null());
        assert_eq!(v["items"][1]["title"], "祥碩（5269）：澄清媒體報導", "公告的標題寫清楚哪一家、什麼事");
        assert_eq!(v["items"][1]["stocks"][0]["id"], "5269");
        assert_eq!(v["stocks"].as_array().unwrap().len(), 3);

        let copy = dir.join("copy.db");
        assert!(backup(&dir, &copy).unwrap());
        let n_copy: i64 = Connection::open(&copy).unwrap().query_row("SELECT count(*) FROM items", [], |r| r.get(0)).unwrap();
        assert_eq!(n_copy, 3);

        let hits = |q: &str, k: &str| find(&dir, &n, q, k).unwrap()["items"].as_array().unwrap().len();
        assert_eq!((hits("2330", ""), hits("台積電", ""), hits("媒體", ""), hits("%", "")), (1, 1, 1, 0));
        assert_eq!((hits("", "公告"), hits("", "新聞"), hits("2330", "新聞")), (3, 0, 0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_notice_is_the_same_wherever_it_is_on_the_list() {
        let link = |i: usize, code: &str, time: &str| format!("https://mopsov.twse.com.tw/mops/web/t05st02?step=1&TYPEK=sii&i={i}&h{i}0=%A4%54&h{i}1={code}&h{i}2=20261223&h{i}3={time}&h{i}4=%A4%BD&h{i}5=1&pgname=t05st02");
        assert_eq!(notice_guid(&link(3, "1438", "183541")), notice_guid(&link(40, "1438", "183541")));
        assert_ne!(notice_guid(&link(3, "1438", "183541")), notice_guid(&link(3, "1438", "183542")));
        assert_eq!(notice_guid("https://mopsov.twse.com.tw/mops/web/t05st02"), None);
        let d = folder("notice");
        let (src, names) = (source("mops").unwrap(), names());
        let one = |i: usize| Item { guid: link(i, "2330", "101500"), link: link(i, "2330", "101500"), title: "(2330)台積電-重大訊息".into(), summary: "公告董事會決議".into(), published: "2026-12-23 10:15".into(), ..Item::default() };
        let mut con = open(&d).unwrap();
        assert_eq!(save(&mut con, src, &[one(0)], &names, "2026-12-23 11:15").unwrap().added, 1);
        let s = save(&mut con, src, &[one(5)], &names, "2026-12-23 12:15").unwrap();
        assert_eq!((s.added, s.gap), (0, false), "換了位置還是同一則");
        // 以前存重複的（代號是連結）：開檔時只留一則
        for i in [7, 8, 9] {
            con.execute("INSERT INTO items (source, guid, published, day, title, summary, link, first_seen) VALUES ('mops', ?1, '', '2026-12-23', 'x', '', '', '')", [link(i, "2303", "090000")]).unwrap();
            con.execute("INSERT INTO item_stocks VALUES ('2303', ?1)", [con.last_insert_rowid()]).unwrap();
        }
        drop(con);
        let mut con = open(&d).unwrap();
        let n = |q: &str| con.query_row(q, [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!((n("SELECT count(*) FROM items"), n("SELECT count(*) FROM item_stocks WHERE stock_id = '2303'")), (2, 1));
        assert_eq!(merge_notices(&mut con).unwrap(), 0, "做過就沒有要做的");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn articles_become_one_book_per_source_and_year() {
        let dir = folder("book");
        let mut con = open(&dir).unwrap();
        let n = names();
        let src = source("stockfeel").unwrap();
        let long = "這是一個超過六十個字的標題用來確認書裡的章名會截短而且完整的標題還是找得到因為書的標題一行最多六十個字所以這裡一定要寫得很長很長很長才可以";
        let a = Item { body: "什麼是本益比\n本益比是股價除以每股盈餘的倍數，可以拿來比較同一個產業的公司貴不貴。\n結論\n便宜不代表會漲。".into(), ..item("1", "本益比怎麼看", "2026-12-20 10:00") };
        let b = Item { body: "殖利率是現金股利除以股價，配息不穩定的公司殖利率不能只看一年。".into(), ..item("2", long, "2026-12-21 10:00") };
        save(&mut con, src, &[b, a.clone()], &n, "2026-12-24 22:30").unwrap();
        let made = update_books(&dir, &con, "2026-12-24 22:30").unwrap();
        assert_eq!(made, ["RSS：股感 2026 年"]);
        let book = library::load_book(&dir, "rssstockfeel2026").unwrap();
        let titles: Vec<&str> = book.chapters.iter().map(|c| c.title.as_str()).collect();
        assert_eq!(titles.len(), 2, "一篇一章，文章裡的小標題（結論）不變成另一章：{titles:?}");
        assert_eq!(titles[0], "本益比怎麼看", "舊的在前");
        assert!(titles[1].ends_with('…') && titles[1].chars().count() <= 60);
        let texts: Vec<String> = book.passages.iter().map(|p| p.text.get().into_owned()).collect();
        assert!(texts[1].contains(long), "完整的標題在內文裡");
        assert!(texts[0].contains("來源：股感，2026-12-20 10:00"));
        assert_eq!(article_link(&dir, "rssstockfeel2026", "本益比怎麼看").as_deref(), Some("https://a.example.com/1"));
        assert_eq!(article_link(&dir, "b20261224", "本益比怎麼看"), None);

        // 從原檔重讀，章節一樣
        library::requeue(&dir, "rssstockfeel2026").unwrap();
        library::process_book(&dir, "rssstockfeel2026").unwrap();
        assert_eq!(library::load_book(&dir, "rssstockfeel2026").unwrap().chapters, book.chapters);

        assert!(update_books(&dir, &con, "2026-12-25 22:30").unwrap().is_empty(), "沒有新文章就不動");
        let c = Item { body: "加權指數是把所有上市股票照市值加權算出來的指數。".into(), ..item("3", "加權指數是什麼", "2026-12-25 10:00") };
        save(&mut con, src, &[c.clone()], &n, "2026-12-25 22:30").unwrap();
        assert_eq!(update_books(&dir, &con, "2026-12-25 22:30").unwrap().len(), 1);
        assert_eq!(library::load_book(&dir, "rssstockfeel2026").unwrap().chapters.len(), 3, "新文章接在後面");
        assert_eq!(library::load_catalog(&dir).books.len(), 1, "還是同一本");

        // 使用者拿掉的書不會再放回去
        library::delete(&dir, "rssstockfeel2026").unwrap();
        save(&mut con, src, &[item("4", "又一篇", "2026-12-26 10:00")], &n, "2026-12-26 22:30").unwrap();
        assert!(update_books(&dir, &con, "2026-12-26 22:30").unwrap().is_empty());
        assert!(library::load_catalog(&dir).books.is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! 讀書頁「每晚自動讀的 RSS」（2026-12-24 使用者「讓讀書每晚自動讀」，選了 12 個來源；做法見 docs/LIBRARY.md）。
//! 同一天加上 AI 研究的來源：「最新的AI造AI的資料都要詳讀，並做為此核心AI進化的依據」、GitHub 和 Hugging Face（[`cards`]）、
//! 「還有哪些網站有資料是研究AI都要抓進來」。名單在 [`sites`]。
//!
//! 網路的部分在 `fincial_data::feeds`（只抓名單上的網址）；這裡負責解析、去掉重複、認出講的是哪一檔股票、存檔：
//! - 公告、新聞、政策：只存標題、摘要（最多 300 個字）和原文連結，記每檔股票每天有幾則；
//! - 教學文章：另外存內文，每個來源每年合成一本「書」放進書庫，問問題時找得到。這些書不出考題，也不算「有新書」；
//! - AI 研究：和教學文章一樣；什麼都寫的網站只收和系統目標有關的（怎麼讓 AI 自己進步、怎麼更小更省、怎麼預測），產品消息不收。
//!   RSS 裡只有標題或簡介的，再到原網頁讀全文。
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
pub mod scout;
mod sites;

pub use sites::{PAGES_A_NIGHT, SITEMAPS, SOURCES, full_pages, pages_a_night};
use sites::wanted;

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
    /// 只留最近半天（公告是一天）的來源：每小時也讀一次，不然白天的會漏掉；公告當天的讀過了就不再讀（[`had_today`]）
    pub hourly: bool,
    pub about: &'static str,
    /// RSS 沒有全文，要再到原網頁讀（寫死的名單另外列在 `sites`，這裡只給自己找到的用）
    pub pages: bool,
    /// 核心 AI 自己找到的（[`scout`]）
    pub found: bool,
}

pub fn source(key: &str) -> Option<&'static Source> {
    SOURCES.iter().find(|s| s.key == key).or_else(|| scout::kept(key))
}

/// 每晚讀的全部來源：寫死的名單，加上核心 AI 自己找到、還在讀的
pub fn all(con: &Connection) -> Result<Vec<&'static Source>> {
    Ok(SOURCES.iter().chain(scout::load(con, true)?).collect())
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
    for t in toks.by_ref() {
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

/// 網站內的連結（`/xxx/`；Sakana 這樣寫）補上網站，統計用的參數拿掉
fn full_link(src: &Source, link: &str) -> String {
    if link.starts_with('/') { format!("https://{}{link}", src.hosts[0]) } else { clean_link(link) }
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
            "item" | "entry" | "rss:item" if feed && !empty => out.extend(read_item(&mut toks, &n)),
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
                match name.strip_prefix("rss:").unwrap_or(&name) {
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
    con.execute_batch(scout::SCHEMA)?;
    scout::load(&con, false)?;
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
    let ready: i64 = con.query_row("SELECT count(*) FROM sqlite_master WHERE name IN ('reads', 'scouts')", [], |r| r.get(0))?;
    match ready {
        0 => return Ok(None),
        // 以前的檔還沒有「自己找網站」的表：開一次補上
        1 => std::mem::drop(open(dir)?),
        _ => {}
    }
    scout::load(&con, false)?;
    Ok(Some(con))
}

/// 使用者不要讀自己找到的某個網站；還沒讀過任何網站、沒有這個代號是 false
pub fn drop_found(dir: &Path, key: &str, today: NaiveDate) -> Result<bool> {
    if !dir.join(DB_FILE).exists() {
        return Ok(false);
    }
    scout::drop(&open(dir)?, key, today)
}

/// 讀一個來源的結果
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Saved {
    pub items: usize,
    pub added: usize,
    pub gap: bool,
}

/// 主旨照畫面的寬度換行：中文字中間的換行直接接起來，和英文、數字之間留一個空白
fn joined(s: &str) -> String {
    let mut out = String::new();
    for w in s.split_whitespace() {
        if out.chars().last().zip(w.chars().next()).is_some_and(|(a, b)| a.is_ascii() || b.is_ascii()) {
            out.push(' ');
        }
        out.push_str(w);
    }
    out
}

/// 證交所、櫃買中心公開介面的重大訊息（JSON）：一份是前一天全部的，早上換一次。
/// 2026-12-26 以前讀公開資訊觀測站的 RSS；那個網站的 robots.txt 不讓程式讀
pub fn notices(bytes: &[u8]) -> Result<Vec<Item>, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| "網站回的不是重大訊息（可能是錯誤頁）")?;
    let rows = v.as_array().ok_or("網站回的不是重大訊息")?;
    // 上市的欄位是中文、有的後面多一個空白，上櫃的一半是英文
    let get = |r: &Value, names: [&str; 2]| -> Option<String> {
        let (_, v) = r.as_object()?.iter().find(|(k, _)| names.contains(&k.trim()))?;
        Some(joined(v.as_str()?))
    };
    rows.iter()
        .map(|r| {
            let of = |names: [&str; 2]| get(r, names).ok_or_else(|| format!("重大訊息的欄位變了：找不到「{}」", names[0]));
            let (code, name, subject) = (of(["公司代號", "SecuritiesCompanyCode"])?, of(["公司名稱", "CompanyName"])?, of(["主旨", "主旨"])?);
            let (day, time) = (of(["發言日期", "發言日期"])?, of(["發言時間", "發言時間"])?);
            let (d, t) = (day.parse::<u32>().unwrap_or(0) + 19_110_000, time.parse::<u32>().unwrap_or(0));
            let at = NaiveDate::from_ymd_opt((d / 10_000) as i32, d / 100 % 100, d % 100).ok_or_else(|| format!("重大訊息的日期看不懂：{day}"))?;
            Ok(Item {
                guid: format!("{code}|{d}|{time}|{:016x}", index::fnv(&subject)),
                title: format!("({code}){name}-重大訊息"),
                published: format!("{at} {:02}:{:02}", t / 10_000, t / 100 % 100),
                summary: subject,
                body: text::clip(&get(r, ["說明", "說明"]).unwrap_or_default(), SUMMARY_CHARS),
                ..Item::default()
            })
        })
        .collect()
}

/// 公告：今天早上換過的那一份已經讀過了（存過昨天以後的，而且是今天才讀到的）
pub fn had_today(con: &Connection, src: &Source, at: &str) -> Result<bool> {
    let Some(today) = at.get(..10).and_then(|d| d.parse::<NaiveDate>().ok()) else { return Ok(false) };
    let yesterday = today - chrono::Days::new(1);
    let q = "SELECT 1 FROM items WHERE source = ?1 AND day >= ?2 AND first_seen >= ?3 LIMIT 1";
    Ok(src.kind == Kind::Notice && con.query_row(q, params![src.key, yesterday.to_string(), today.to_string()], |_| Ok(())).optional()?.is_some())
}

/// 重大訊息的標題是「(2330)台積電-重大訊息」，主旨在摘要：換成「台積電（2330）：主旨」。回傳（代號, 標題）
fn notice(it: &Item) -> Option<(String, String)> {
    let rest = it.title.strip_prefix('(')?;
    let (code, name) = rest.split_once(')')?;
    let name = name.trim().trim_end_matches("-重大訊息").trim();
    let subject = if it.summary.is_empty() { "重大訊息" } else { it.summary.as_str() };
    (code.len() >= 4 && code.chars().all(|c| c.is_ascii_alphanumeric())).then(|| (code.to_string(), format!("{name}（{code}）：{subject}")))
}

/// 以前從 RSS 讀的重大訊息的代號：公司、日期、幾點幾分幾秒、主旨。網站給的代號（連結）裡有「清單上第幾則」（`i=34&h340=…&h341=…`），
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
            Some((_, t)) => (t.as_str(), it.body.as_str()),
            None => (it.title.as_str(), it.summary.as_str()),
        };
        // 同一篇論文，arXiv、Hugging Face、NEP 的幾份清單都有時只留先讀到的
        let mut twin = false;
        for same in cards::same_paper(&it.link) {
            twin |= tx.query_row("SELECT 1 FROM items WHERE source <> ?1 AND link LIKE ?2 LIMIT 1", params![src.key, same], |_| Ok(())).optional()?.is_some();
        }
        if twin {
            continue;
        }
        let day = if it.published.is_empty() { &at[..10] } else { &it.published[..10] };
        let guid = own.as_ref().and_then(|_| notice_guid(&it.link)).unwrap_or_else(|| it.guid.clone());
        // 以前從 RSS 存過的同一則公告（那時主旨的編碼不同，上櫃的也算在 mops 裡）
        if let Some((head, _)) = own.as_ref().and_then(|_| guid.rsplit_once('|')) {
            let q = "SELECT 1 FROM items WHERE source = 'mops' AND replace(title, ' ', '') = ?1 AND substr(guid, 1, ?2) = ?3 LIMIT 1";
            let old = tx.query_row(q, params![title.replace(' ', ""), head.chars().count() as i64, head], |_| Ok(()));
            if old.optional()?.is_some() {
                continue;
            }
        }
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
    let gap = if src.kind == Kind::Notice {
        // 一天一份：昨天沒有讀到過，就少了一份
        let last: Option<String> = tx.query_row("SELECT max(at) FROM reads WHERE source = ?1 AND error = ''", [src.key], |r| r.get(0))?;
        let (last, now) = (last.and_then(|a| a.get(..10)?.parse::<NaiveDate>().ok()), at[..10].parse::<NaiveDate>()?);
        last.is_some_and(|l| (now - l).num_days() > 1)
    } else {
        sites::keeps_all(src) && known > 0 && !items.is_empty() && added == items.len()
    };
    tx.execute("INSERT INTO reads VALUES (?1, ?2, ?3, ?4, ?5, '')", params![src.key, at, items.len() as i64, added as i64, gap])?;
    tx.commit()?;
    Ok(Saved { items: items.len(), added, gap })
}

/// 網站清單（sitemap.xml）或目錄頁裡的網址：（網址, 最後更新），照原來的順序。`base`＝這一頁的網址
pub fn sitemap(bytes: &[u8], base: &str) -> Result<Vec<(String, String)>, String> {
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
    if !ok {
        out = page_links(&xml, base).into_iter().map(|u| (u, String::new())).collect();
    }
    if out.is_empty() { Err("網站回的不是清單（可能是錯誤頁）".into()) } else { Ok(out) }
}

/// 目錄頁裡的連結，補成完整的網址
fn page_links(html: &str, base: &str) -> Vec<String> {
    let html = without(html, &["script", "style"]);
    let site = base.splitn(4, '/').take(3).collect::<Vec<_>>().join("/");
    let here = &base[..base.rfind('/').map_or(base.len(), |i| i + 1)];
    let mut out: Vec<String> = Vec::new();
    for t in (Toks { s: &html, at: 0 }) {
        let Tok::Open { name, tag, .. } = t else { continue };
        let Some(href) = name.eq_ignore_ascii_case("a").then(|| attr(tag, "href")).flatten() else { continue };
        let href = href.split('#').next().unwrap_or("");
        let full = match href {
            "" => continue,
            h if h.contains("://") => h.to_string(),
            h if h.starts_with("//") || h.starts_with("mailto:") || h.starts_with("javascript:") => continue,
            h if h.starts_with('/') => format!("{site}{h}"),
            h => format!("{here}{}", h.trim_start_matches("./")),
        };
        let full = web_link(&full);
        if !full.is_empty() && !out.contains(&full) {
            out.push(full);
        }
    }
    out
}

/// 連結後面給網站統計用的參數（utm_…）拿掉
fn clean_link(link: &str) -> String {
    let Some((page, q)) = link.split_once('?') else { return link.to_string() };
    let keep: Vec<&str> = q.split('&').filter(|p| !p.starts_with("utm_")).collect();
    if keep.is_empty() { page.to_string() } else { format!("{page}?{}", keep.join("&")) }
}

/// 清單裡還沒看過的文章，新的在前（沒有日期的照清單順序），一次最多 `most` 篇
pub fn pages_due(con: &Connection, list: &[(String, String)], under: &[&str], most: usize) -> Result<Vec<String>> {
    let mut v: Vec<&(String, String)> = list.iter().filter(|(u, _)| under.iter().any(|p| u.starts_with(p) && u.len() > p.len()) && !sites::not_an_article(u)).collect();
    v.sort_by(|a, b| b.1.cmp(&a.1));
    let mut out = Vec::new();
    for (u, _) in v {
        if !out.contains(u) && con.query_row("SELECT 1 FROM pages WHERE url = ?1", [u], |_| Ok(())).optional()?.is_none() {
            out.push(u.clone());
            if out.len() == most {
                break;
            }
        }
    }
    Ok(out)
}

/// 拿掉這些標籤和裡面的內容
fn without(html: &str, tags: &[&str]) -> String {
    let low = html.to_ascii_lowercase();
    let is = |rest: &str, t: &str| rest.starts_with(t) && rest[t.len()..].starts_with(|c: char| c.is_ascii_whitespace() || c == '>' || c == '/');
    let mut out = String::with_capacity(html.len());
    let mut at = 0;
    while let Some(i) = low[at..].find('<').map(|i| at + i) {
        out.push_str(&html[at..i]);
        let Some(t) = tags.iter().find(|t| is(&low[i + 1..], t)) else {
            out.push('<');
            at = i + 1;
            continue;
        };
        let head = low[i..].find('>').map_or(low.len(), |e| i + e + 1);
        at = head;
        if low[..head].ends_with("/>") {
            continue;
        }
        // 同樣的標籤可能一層包一層；script、style 裡面的字不算
        let (open, close) = (format!("<{t}"), format!("</{t}"));
        let flat = matches!(*t, "script" | "style");
        let (mut from, mut depth) = (head, 1usize);
        while let Some(c) = low[from..].find(&close).map(|c| from + c) {
            if !flat {
                depth += low[from..c].match_indices(&open).filter(|(k, _)| is(&low[from + k + 1..], t)).count();
            }
            depth -= 1;
            from = low[c..].find('>').map_or(low.len(), |e| c + e + 1);
            if depth == 0 {
                at = from;
                break;
            }
        }
    }
    out.push_str(&html[at.min(html.len())..]);
    out
}

/// 最外層的 `<tag>…</tag>`，有好幾個時拿最長的（旁邊的「相關文章」通常也是 `<article>`）
fn longest<'a>(html: &'a str, tag: &str) -> Option<&'a str> {
    let mut toks = Toks { s: html, at: 0 };
    let (mut depth, mut start, mut best) = (0usize, 0usize, "");
    loop {
        let before = toks.at;
        match toks.next() {
            None => break,
            Some(Tok::Open { name, empty: false, .. }) if name.eq_ignore_ascii_case(tag) => {
                if depth == 0 {
                    start = toks.at;
                }
                depth += 1;
            }
            Some(Tok::Close(n)) if n.eq_ignore_ascii_case(tag) && depth > 0 => {
                depth -= 1;
                if depth == 0 && before - start > best.len() {
                    best = &html[start..before];
                }
            }
            _ => {}
        }
    }
    if depth > 0 && html.len() - start > best.len() {
        best = &html[start..];
    }
    (!best.is_empty()).then_some(best)
}

/// 網頁的主要內容，一段一行：文章的部分；網站沒有標出哪裡是文章就拿整頁。選單、頁尾、旁邊的欄位不要
fn main_text(html: &str) -> Vec<String> {
    let html = without(html, &["script", "style", "noscript", "template", "svg", "iframe", "nav", "aside", "footer", "button", "select", "dialog"]);
    let size = |v: &[String]| v.iter().map(|l| l.chars().count()).sum::<usize>();
    for tag in ["article", "d-article", "main"] {
        let v = longest(&html, tag).map(lines).unwrap_or_default();
        if size(&v) >= 500 {
            return v;
        }
    }
    lines(&without(longest(&html, "body").unwrap_or(&html), &["header"]))
}

/// 網頁開頭給的資料（`<meta property="og:title" …>`）
fn metas(html: &str) -> HashMap<String, String> {
    let mut meta: HashMap<String, String> = HashMap::new();
    let head = without(&html[..html.find("</head>").unwrap_or(html.len())], &["script", "style"]);
    for t in (Toks { s: &head, at: 0 }) {
        if let Tok::Open { name, tag, .. } = t
            && name.eq_ignore_ascii_case("meta")
            && let (Some(k), Some(v)) = (attr(tag, "property").or_else(|| attr(tag, "name")), attr(tag, "content"))
        {
            meta.entry(k.to_lowercase()).or_insert_with(|| one_line(&extract::decode_entities(&v)));
        }
    }
    if let Some(t) = longest(&head, "title") {
        meta.entry("title".into()).or_insert_with(|| one_line(t));
    }
    meta
}

/// 網頁寫的日期：`article:published_time`，或給搜尋引擎看的 `"datePublished":"…"`
fn page_date(html: &str, meta: &HashMap<String, String>) -> String {
    let at = meta.get("article:published_time").map(|t| taiwan_time(t)).unwrap_or_default();
    if !at.is_empty() {
        return at;
    }
    let Some(i) = html.find("\"datePublished\"") else { return String::new() };
    html[i + 15..].split('"').nth(1).map(taiwan_time).unwrap_or_default()
}

/// 一篇網頁文章：標題、日期、簡介、全文；不是文章是 None
pub fn page_item(url: &str, bytes: &[u8]) -> Option<Item> {
    let (html, _) = extract::decode_text(bytes, Some("utf-8"));
    let meta = metas(&html);
    let get = |k: &str| meta.get(k).cloned().unwrap_or_default();
    let title = [get("og:title"), get("title")].into_iter().find(|t| !t.is_empty())?;
    let body = clip_lines(main_text(&html));
    (body.chars().count() > 200).then(|| Item {
        guid: url.into(),
        link: url.into(),
        title,
        published: page_date(&html, &meta),
        summary: text::clip(&[get("description"), get("og:description")].into_iter().find(|t| !t.is_empty()).unwrap_or_default(), SUMMARY_CHARS),
        body,
        tags: Vec::new(),
    })
}

/// RSS 只給標題或簡介：用原網頁的全文補上（網頁讀不出更多內容就照 RSS 的）
pub fn fill(it: &Item, bytes: &[u8]) -> Item {
    let Some(page) = page_item(&it.link, bytes) else { return it.clone() };
    let longer = page.body.chars().count() > it.body.chars().count();
    Item {
        published: if it.published.is_empty() { page.published } else { it.published.clone() },
        summary: if it.summary.is_empty() { page.summary } else { it.summary.clone() },
        body: if longer { page.body } else { it.body.clone() },
        ..it.clone()
    }
}

/// 這個來源的 RSS 裡，要到原網頁讀全文的（還沒看過、看得出有關或看不出來的），一次最多 `PAGES_A_NIGHT` 篇
pub fn items_due(con: &Connection, src: &Source, items: Vec<Item>) -> Result<Vec<Item>> {
    let mut list: Vec<Item> = items.into_iter().filter(|it| sites::worth_page(src, it)).collect();
    for it in &mut list {
        it.link = full_link(src, &it.link);
    }
    let urls: Vec<(String, String)> = list.iter().map(|it| (it.link.clone(), it.published.clone())).collect();
    let due = pages_due(con, &urls, &["https://"], PAGES_A_NIGHT)?;
    Ok(due.iter().filter_map(|u| list.iter().find(|it| it.link == *u).cloned()).collect())
}

/// 這一篇網頁看過了，下次不再抓：最後一欄＝有沒有收進來（題目無關的不收）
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
    for s in con.as_ref().map_or_else(|| Ok(SOURCES.iter().collect()), all)? {
        let (mut last, mut total, mut fresh) = (Value::Null, 0i64, 0i64);
        if let Some(con) = &con {
            last = con
                .query_row("SELECT at, items, added, gap, error FROM reads WHERE source = ?1 ORDER BY at DESC, rowid DESC LIMIT 1", [s.key], |r| {
                    Ok(json!({"at": r.get::<_, String>(0)?, "items": r.get::<_, i64>(1)?, "added": r.get::<_, i64>(2)?, "gap": r.get::<_, i64>(3)? == 1, "error": r.get::<_, String>(4)?}))
                })
                .optional()?
                .unwrap_or(Value::Null);
            total = con.query_row("SELECT count(*) FROM items WHERE source = ?1", [s.key], |r| r.get(0))?;
            fresh = con.query_row("SELECT count(*) FROM items WHERE source = ?1 AND substr(first_seen, 1, 10) = ?2", [s.key, &today], |r| r.get(0))?;
        }
        sources.push(json!({
            "key": s.key, "name": s.name, "kind": s.kind.name(), "about": s.about, "url": s.url, "hourly": s.hourly, "found": s.found,
            "last": last, "total": total, "today": fresh,
        }));
    }
    let Some(con) = con else {
        return Ok(json!({"sources": sources, "items": [], "stocks": [], "today": today}));
    };
    // 官方新開放的資料（還沒看過目錄的，頁面不顯示）
    let official = crate::extra::open_read(dir).and_then(|c| crate::extra::catalog::page(&c, today.parse()?)).unwrap_or_default();
    let mut q = con.prepare(
        "SELECT s.stock_id, sum(i.source IN ('mops', 'mopsotc')), sum(i.source NOT IN ('mops', 'mopsotc')) FROM item_stocks s JOIN items i ON i.id = s.item
         WHERE substr(i.first_seen, 1, 10) = ?1 GROUP BY s.stock_id ORDER BY count(*) DESC, s.stock_id LIMIT 30",
    )?;
    let stocks: Vec<Value> = q
        .query_map([&today], |r| {
            let id: String = r.get(0)?;
            Ok(json!({"id": id, "name": names.label.get(&id), "notices": r.get::<_, i64>(1)?, "news": r.get::<_, i64>(2)?}))
        })?
        .collect::<rusqlite::Result<_>>()?;
    Ok(json!({"sources": sources, "items": item_rows(&con, &first_look(), &[], &names.label)?, "stocks": stocks, "today": today, "scout": scout::page(&con, today.parse()?)?, "official": official}))
}

/// 沒有指定種類、也沒有要找的字時列的：台股的公告、新聞、政策（研究文章一多，會把它們蓋住）
fn first_look() -> String {
    among(SOURCES.iter(), |s| matches!(s.kind, Kind::Notice | Kind::News | Kind::Policy))
}

fn among<'a>(from: impl Iterator<Item = &'a Source>, keep: impl Fn(&Source) -> bool) -> String {
    format!("i.source IN ({})", from.filter(|s| keep(s)).map(|s| format!("'{}'", s.key)).collect::<Vec<_>>().join(","))
}

/// 一檔股票最近的新聞和公告：（時間、來源、標題），新的在前；`words` 不是空的時候，標題要有其中一個字
pub fn about_stock(dir: &Path, id: &str, words: &[&str], most: usize) -> Result<Vec<(String, String, String)>> {
    let Some(con) = open_read(dir)? else { return Ok(Vec::new()) };
    let mut q = con.prepare(
        "SELECT CASE WHEN i.published = '' THEN i.day ELSE i.published END, i.source, i.title FROM item_stocks s JOIN items i ON i.id = s.item WHERE s.stock_id = ?1 ORDER BY 1 DESC, i.id DESC",
    )?;
    let rows = q.query_map([id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))?;
    let mut out: Vec<(String, String, String)> = Vec::new();
    for row in rows {
        let (at, key, title) = row?;
        // 同一則新聞常常有好幾家轉載
        if (words.is_empty() || words.iter().any(|w| title.contains(w))) && !out.iter().any(|x| x.2 == title) {
            out.push((at, source(&key).map_or(key.clone(), |s| s.name.to_string()), title));
        }
        if out.len() >= most {
            break;
        }
    }
    Ok(out)
}

/// 找一檔股票（代號或名稱）、一個關鍵字，或一種來源（公告、新聞、政策、文章）的最新幾則
pub fn find(dir: &Path, names: &Names, q: &str, kind: &str) -> Result<Value> {
    let Some(con) = open_read(dir)? else {
        return Ok(json!({"items": []}));
    };
    let q = q.trim();
    let within = if kind.is_empty() && q.is_empty() { first_look() } else { among(SOURCES.iter().chain(scout::load(&con, false)?), |s| kind.is_empty() || s.kind.name() == kind) };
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
        assert_eq!(keys.len(), 132);
        assert!(SITEMAPS.iter().all(|(k, _)| source(k).is_some_and(|s| matches!(s.kind, Kind::Ai | Kind::Article))), "一篇一篇讀的都放進書庫");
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
    fn an_index_page_gives_its_links_in_order() {
        let html = r##"<html><script>var a = '<a href="/no">';</script><nav><a href="/">首頁</a></nav>
            <a href="2026/new/">新</a><a class="x" href="/2025/old/#top">舊</a><a href="2026/new/">又一次</a>
            <a href="https://other.example.com/x">外面</a><a href="mailto:a@b.c">信</a></html>"##;
        let v = sitemap(html.as_bytes(), "https://a.example.com/").unwrap();
        let v: Vec<&str> = v.iter().map(|x| x.0.as_str()).collect();
        assert_eq!(v, ["https://a.example.com/", "https://a.example.com/2026/new/", "https://a.example.com/2025/old/", "https://other.example.com/x"]);
    }

    #[test]
    fn the_article_is_found_without_menus_and_related_posts() {
        let text = "這是文章的內容，說明怎麼把模型變小。".repeat(40);
        let page = |inner: &str| format!("<html><head><title>頁面標題</title></head><body><nav>選單<nav>子選單</nav>還是選單</nav>{inner}<footer>版權</footer></body></html>");
        // 好幾個 <article>：拿最長的；script 裡的 < 和引號不會切錯
        let v = main_text(&page(&format!("<script>if (a<b) x = \"'<article>\";</script><article><p>{text}</p></article><article>相關文章</article>")));
        assert_eq!(v, std::slice::from_ref(&text));
        // <main>；沒有標的整頁拿，選單、頁首、頁尾不要
        assert_eq!(main_text(&page(&format!("<main><h1>大標</h1><p>{text}</p><aside>訂閱</aside></main>"))), ["大標".to_string(), text.clone()]);
        assert_eq!(main_text(&page(&format!("<header>網站名稱</header><p>{text}</p><button>按我</button>"))), std::slice::from_ref(&text));
        // 沒有 og:title 用 <title>，日期用給搜尋引擎看的
        let html = page(&format!("<main>{text}</main>")).replace("</body>", r#"<script>{"@type":"Article","datePublished":"2026-12-20T00:00:00Z"}</script></body>"#);
        let it = page_item("https://a.example.com/p", html.as_bytes()).unwrap();
        assert_eq!((it.title.as_str(), it.published.as_str()), ("頁面標題", "2026-12-20"));
    }

    #[test]
    fn short_feed_items_are_filled_from_the_page() {
        let d = folder("fill");
        let con = open(&d).unwrap();
        let src = source("infoq").unwrap();
        let it = |t: &str, u: &str, d: &str| Item { title: t.into(), link: u.into(), guid: u.into(), published: d.into(), summary: "Shrinking a memory-hungry model".into(), body: "Shrinking a memory-hungry model".into(), ..Default::default() };
        let list = vec![it("Old", "https://www.infoq.com/a?utm_source=rss&id=3&utm_medium=x", "2026-12-20"), it("New", "https://www.infoq.com/b?utm_source=rss", "2026-12-23")];
        let due = items_due(&con, src, list.clone()).unwrap();
        assert_eq!(due.iter().map(|i| i.link.as_str()).collect::<Vec<_>>(), ["https://www.infoq.com/b", "https://www.infoq.com/a?id=3"], "新的在前，統計用的參數拿掉");
        let text = "How we made it smaller. ".repeat(40);
        let full = fill(&due[0], format!("<html><head><title>x</title></head><body><article><p>{text}</p></article></body></html>").as_bytes());
        assert_eq!((full.title.as_str(), full.summary.as_str(), full.published.as_str()), ("New", "Shrinking a memory-hungry model", "2026-12-23"), "標題、簡介、日期照 RSS 的");
        assert_eq!(full.body, text.trim());
        assert_eq!(fill(&due[0], b"<html><body>403</body></html>"), due[0], "網頁讀不出來就照 RSS 的");
        save_page(&con, src, &due[0].link, "2026-12-24 22:30", Some(&full)).unwrap();
        assert_eq!(items_due(&con, src, list).unwrap().len(), 1, "讀過的不再抓");
        drop(con);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_site_list_gives_the_newest_unread_pages() {
        let xml = r#"<?xml version="1.0"?><urlset><url><loc>https://a.example.com/research/old</loc><lastmod>2026-01-02T00:00:00Z</lastmod></url>
<url><loc>https://a.example.com/research/new?x=1&amp;y=2</loc><lastmod>2026-12-20T00:00:00Z</lastmod></url>
<url><loc>https://a.example.com/research/</loc><lastmod>2026-12-24T00:00:00Z</lastmod></url><url><loc>https://a.example.com/shop/x</loc></url></urlset>"#;
        let v = sitemap(xml.as_bytes(), "https://a.example.com/sitemap.xml").unwrap();
        assert_eq!(v.len(), 4);
        assert!(sitemap(b"<html>no</html>", "https://a.example.com/").is_err());
        let d = folder("pages");
        let con = open(&d).unwrap();
        let under = &["https://a.example.com/research/"];
        assert_eq!(pages_due(&con, &v, under, 8).unwrap(), ["https://a.example.com/research/new?x=1&y=2", "https://a.example.com/research/old"], "清單頁自己不算文章");
        save_page(&con, source("anthropic").unwrap(), "https://a.example.com/research/new?x=1&y=2", "2026-12-24 22:30", None).unwrap();
        assert_eq!(pages_due(&con, &v, under, 8).unwrap(), ["https://a.example.com/research/old"], "看過的不再抓，收不收都一樣");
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
    fn lists_the_titles_about_one_stock() {
        let dir = folder("one-stock");
        let mut con = open(&dir).unwrap();
        let n = names();
        let it = |k: &str, title: &str, at: &str| Item { guid: k.into(), title: title.into(), published: at.into(), ..Default::default() };
        let (a, b) = (source("cna").unwrap(), source("ltn").unwrap());
        save(&mut con, a, &[it("1", "台積電法說會下週登場", "2026-12-23 08:00"), it("2", "聯電漲停", "2026-12-23 09:00"), it("3", "台積電漲價", "2026-12-24 10:00")], &n, "2026-12-24 22:30").unwrap();
        save(&mut con, b, &[it("4", "台積電漲價", "2026-12-24 11:00")], &n, "2026-12-24 22:30").unwrap();
        drop(con);
        // 新的在前；好幾家轉載同一則的只列一次
        let of = |id: &str, words: &[&str], most: usize| about_stock(&dir, id, words, most).unwrap().into_iter().map(|x| (x.0, x.2)).collect::<Vec<_>>();
        assert_eq!(of("2330", &[], 8), [("2026-12-24 11:00".to_string(), "台積電漲價".to_string()), ("2026-12-23 08:00".into(), "台積電法說會下週登場".into())]);
        assert_eq!(of("2330", &["法說"], 8).len(), 1);
        assert_eq!(of("2330", &[], 1).len(), 1);
        assert!(of("2317", &[], 8).is_empty());
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(about_stock(&dir, "2330", &[], 8).unwrap().is_empty(), "還沒讀過任何來源");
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
        assert_eq!(save(&mut con, src, std::slice::from_ref(&a), &n, "2026-12-24 08:15").unwrap(), Saved { items: 1, added: 1, gap: false }, "第一次讀不算漏");
        assert_eq!(save(&mut con, src, &[b.clone(), a.clone()], &n, "2026-12-24 09:15").unwrap(), Saved { items: 2, added: 1, gap: false });
        assert_eq!(save(&mut con, src, &[b, a], &n, "2026-12-24 10:15").unwrap(), Saved { items: 2, added: 0, gap: false });
        let c = item("3", "(8227)巨有科技-重大訊息", "2026-12-24 23:00");
        assert!(!save(&mut con, src, &[c], &n, "2026-12-24 23:15").unwrap().gap, "公告一天一份，內容全部不同是正常的");
        let cna = source("cna").unwrap();
        save(&mut con, cna, &[item("n1", "大盤收高", "2026-12-23 08:00")], &n, "2026-12-23 08:15").unwrap();
        assert!(save(&mut con, cna, &[item("n2", "美股收黑", "2026-12-23 23:00")], &n, "2026-12-23 23:15").unwrap().gap, "上次讀到的都不在清單上了：中間可能有漏");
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
        assert_eq!(n_copy, 5);

        let hits = |q: &str, k: &str| find(&dir, &n, q, k).unwrap()["items"].as_array().unwrap().len();
        assert_eq!((hits("2330", ""), hits("台積電", ""), hits("媒體", ""), hits("%", "")), (1, 1, 1, 0));
        assert_eq!((hits("", "公告"), hits("", "新聞"), hits("2330", "新聞")), (3, 2, 0));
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
    fn a_day_of_notices_from_the_open_interface() {
        let twse = r#"[{"出表日期":"1151226","發言日期":"1151225","發言時間":"91108","公司代號":"2330","公司名稱":"台積電","主旨 ":"公告董事會決議\r\n取得設備","符合條款":"第20款","事實發生日":"1151224","說明":"1.標的:\r\n機器"}]"#;
        let tpex = r#"[{"Date":"1151226","發言日期":"1151225","發言時間":"161319","SecuritiesCompanyCode":"5269","CompanyName":"祥碩","主旨":"澄清報導","符合條款":"","事實發生日":"","說明":""}]"#;
        let (a, b) = (notices(twse.as_bytes()).unwrap(), notices(tpex.as_bytes()).unwrap());
        assert_eq!((a[0].published.as_str(), a[0].summary.as_str(), a[0].body.as_str()), ("2026-12-25 09:11", "公告董事會決議取得設備", "1.標的: 機器"));
        assert!(notices(b"[]").unwrap().is_empty() && notices(b"<html>").is_err() && notices(br#"[{"x":"1"}]"#).unwrap_err().contains("欄位變了"));
        let d = folder("open_notices");
        let (listed, otc, names) = (source("mops").unwrap(), source("mopsotc").unwrap(), names());
        let mut con = open(&d).unwrap();
        // 換來源以前從 RSS 存過的同一則不再存一次（上櫃的那時也算在 mops 裡）
        for (guid, title) in [("2330|20261225|91108|00", "台積電（2330）：公告董事會決議 取得設備"), ("5269|20261225|161319|00", "祥碩（5269）：澄清報導")] {
            con.execute("INSERT INTO items (source, guid, published, day, title, summary, link, first_seen) VALUES ('mops', ?1, '', '2026-12-25', ?2, '', '', '2026-12-25 18:15')", [guid, title]).unwrap();
        }
        assert!(!had_today(&con, listed, "2026-12-26 08:15").unwrap());
        assert_eq!(save(&mut con, listed, &a, &names, "2026-12-26 08:15").unwrap().added, 0);
        let more = Item { guid: "2330|20261225|101500|01".into(), published: "2026-12-25 10:15".into(), summary: "另一件事".into(), ..a[0].clone() };
        assert_eq!(save(&mut con, listed, &[a[0].clone(), more], &names, "2026-12-26 09:15").unwrap(), Saved { items: 2, added: 1, gap: false });
        assert_eq!(save(&mut con, otc, &b, &names, "2026-12-26 09:15").unwrap().added, 0);
        assert!(had_today(&con, listed, "2026-12-26 10:15").unwrap() && !had_today(&con, listed, "2026-12-27 08:15").unwrap());
        assert!(save(&mut con, listed, &[], &names, "2026-12-28 08:15").unwrap().gap, "12-27 沒有讀：少了 12-26 的");
        let v = find(&d, &names, "2330", "公告").unwrap();
        assert_eq!((v["items"][0]["title"].as_str(), v["items"][0]["summary"].as_str()), (Some("台積電（2330）：另一件事"), Some("1.標的: 機器")));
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
        save(&mut con, src, std::slice::from_ref(&c), &n, "2026-12-25 22:30").unwrap();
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

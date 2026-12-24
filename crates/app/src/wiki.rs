//! 讀維基百科：投資、股市預測、AI 三類條目（2026-12-24 使用者「可以讀 wiki 百科有關投資或股市預測或 AI 相關資料並讀了解意義」）。
//!
//! 網路的部分在 `fincial_data::wiki`。這裡決定讀哪些分類、挑掉人物和公司、存檔（資料庫旁的 `wiki.db`），再合成書放進書庫：
//! - 一個條目一章，開頭寫「又稱」（同義詞、英文名）：問「市盈率」也找得到「本益比」；
//! - 每個條目的第一句就是這個詞的名詞解釋，中英文名稱是一組對照。
//!
//! 維基百科的內容授權是 CC BY-SA 4.0：每一章都寫出處，連結回原條目。

use std::collections::{BTreeMap, HashSet};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags, OptionalExtension, params};
use serde_json::{Value, json};

use crate::library::{self, TextBook, index, text};

/// 存在資料庫旁的檔名
pub const DB_FILE: &str = "wiki.db";
/// 一本書最多幾個條目（分成幾本，每本的重點詞、章節才看得完）
const PER_BOOK: usize = 150;
/// 一個條目最多放幾個字
const TEXT_CHARS: usize = 40_000;
/// 開頭和全文都不到這麼多字的條目不放
const MIN_CHARS: usize = 60;
/// 分類裡有哪些條目，幾天重新問一次；讀過的條目，幾天重新讀一次
const LIST_DAYS: i64 = 30;
const PAGE_DAYS: i64 = 180;

/// 一個主題：書名、書的代號、讀哪些分類（分類名稱, 看幾層子分類）
pub struct Topic {
    pub key: &'static str,
    pub name: &'static str,
    pub zh: &'static [(&'static str, u8)],
    pub en: &'static [(&'static str, u8)],
}

/// 讀的分類（2026-12-24 查過每個分類有幾個條目）；一個條目在好幾類時算第一個主題
pub const TOPICS: &[Topic] = &[
    Topic {
        key: "ta",
        name: "技術分析",
        zh: &[("技术分析", 1), ("投資指標", 0), ("市場趨勢", 0)],
        en: &[("Technical analysis", 0), ("Technical indicators", 0), ("Chart patterns", 0), ("Candlestick patterns", 0)],
    },
    Topic {
        key: "fin",
        name: "財報與估值",
        zh: &[("財務比率", 1), ("財務報表", 0), ("财务会计", 0), ("基本面分析", 0), ("估值", 0), ("会计学", 0), ("公司金融", 0), ("股息", 0)],
        en: &[("Financial ratios", 0), ("Fundamental analysis", 0), ("Valuation (finance)", 0), ("Financial statements", 0), ("Accounting terminology", 0), ("Dividends", 0)],
    },
    Topic {
        key: "mkt",
        name: "股市與投資",
        zh: &[
            ("股市", 0),
            ("股票", 0),
            ("台灣股市", 0),
            ("股災", 0),
            ("证券", 0),
            ("证券交易制度", 0),
            ("投资", 0),
            ("投资策略", 0),
            ("投资管理", 0),
            ("交易所交易產品", 0),
            ("演算法交易", 0),
            ("套利", 0),
            ("行為金融學", 0),
            ("行为经济学", 0),
            ("金融市场", 0),
        ],
        en: &[
            ("Stock market", 0),
            ("Investment", 0),
            ("Share trading", 0),
            ("Short selling", 0),
            ("Behavioral finance", 0),
            ("Financial markets", 0),
            ("Stock market crashes", 0),
            ("Economic bubbles", 0),
            ("Portfolio theories", 0),
            ("Financial economics", 0),
        ],
    },
    Topic {
        key: "der",
        name: "衍生性商品與風險",
        zh: &[("金融衍生工具", 1), ("期货市场", 0), ("期貨", 0), ("金融風險", 0), ("系统风险", 0), ("金融理论", 0), ("金融经济学", 0), ("金融术语", 0)],
        en: &[("Options (finance)", 0), ("Derivatives (finance)", 0), ("Futures markets", 0), ("Financial risk", 0), ("Mathematical finance", 0)],
    },
    Topic {
        key: "eco",
        name: "總體經濟與利率",
        zh: &[("利率", 0), ("货币政策", 0), ("通货膨胀", 0), ("景氣循環", 0), ("经济学术语", 0), ("债券", 0), ("固定收益", 0), ("外匯市場", 0), ("金融危機", 0)],
        en: &[("Economic indicators", 0), ("Monetary policy", 0), ("Inflation", 0), ("Interest rates", 0), ("Business cycle", 0), ("Bonds (finance)", 0)],
    },
    Topic {
        key: "fc",
        name: "預測與統計",
        zh: &[("预测", 0), ("時間序列", 0), ("时间序列", 0), ("時間序列分析", 0), ("計量經濟學", 0), ("回归分析", 0), ("随机过程", 0)],
        en: &[
            ("Forecasting", 0),
            ("Statistical forecasting", 0),
            ("Time series", 0),
            ("Time series models", 0),
            ("Regression analysis", 0),
            ("Statistical model validation", 0),
        ],
    },
    Topic {
        key: "ai",
        name: "機器學習與 AI",
        zh: &[
            ("机器学习", 0),
            ("機器學習演算法", 0),
            ("深度学习", 0),
            ("人工神经网络", 0),
            ("强化学习", 0),
            ("分類演算法", 0),
            ("聚类分析", 0),
            ("数据挖掘", 0),
            ("自然語言處理", 0),
            ("大型语言模型", 0),
            ("演化算法", 0),
            ("进化算法", 0),
            ("最优化算法", 0),
            ("人工智能", 0),
        ],
        en: &[
            ("Machine learning", 0),
            ("Machine learning algorithms", 0),
            ("Deep learning", 0),
            ("Neural network architectures", 0),
            ("Artificial neural networks", 0),
            ("Ensemble learning", 0),
            ("Reinforcement learning", 0),
            ("Supervised learning", 0),
            ("Unsupervised learning", 0),
            ("Classification algorithms", 0),
            ("Cluster analysis", 0),
            ("Natural language processing", 0),
            ("Large language models", 0),
            ("Artificial intelligence", 0),
            ("Evolutionary algorithms", 0),
            ("Semi-supervised learning", 0),
            ("Information retrieval techniques", 0),
        ],
    },
    Topic {
        key: "sci",
        name: "科學方法與決策",
        zh: &[("科学哲学", 0), ("科學方法", 0), ("科学方法", 0), ("决策论", 0), ("決策", 0), ("認知偏誤", 0), ("认知偏误", 0), ("概率論", 0), ("概率论", 0), ("贝叶斯统计", 0), ("博弈论", 0), ("逻辑谬误", 0)],
        en: &[
            ("Philosophy of science", 0),
            ("Scientific method", 0),
            ("Decision theory", 0),
            ("Cognitive biases", 0),
            ("Probability interpretations", 0),
            ("Bayesian statistics", 0),
            ("Causal inference", 0),
            ("Statistical hypothesis testing", 0),
            ("Game theory", 0),
        ],
    },
];

const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS members (           -- 分類裡有哪些條目
    lang     TEXT    NOT NULL,
    category TEXT    NOT NULL,
    topic    TEXT    NOT NULL,
    page     INTEGER NOT NULL,
    title    TEXT    NOT NULL,
    PRIMARY KEY (lang, category, page)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS categories (        -- 哪些分類問過了
    lang TEXT NOT NULL, category TEXT NOT NULL, read_at TEXT NOT NULL,
    PRIMARY KEY (lang, category)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS pages (
    lang      TEXT    NOT NULL,
    page      INTEGER NOT NULL,
    title     TEXT    NOT NULL,
    shown     TEXT    NOT NULL,                -- 台灣的顯示標題
    url       TEXT    NOT NULL,
    lead      TEXT    NOT NULL,                -- 開頭一段
    redirects TEXT    NOT NULL,                -- 別名，一行一個
    other     TEXT    NOT NULL,                -- 另一種語言的條目名稱
    skip      TEXT    NOT NULL,                -- 不放進書庫的原因（人物、公司…）；空的＝要讀
    read_at   TEXT    NOT NULL,
    body      TEXT,                            -- 全文（還沒讀是 NULL）
    body_at   TEXT,
    PRIMARY KEY (lang, page)
) STRICT, WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS books (id TEXT PRIMARY KEY, hash TEXT NOT NULL, made_at TEXT NOT NULL) STRICT;
CREATE TABLE IF NOT EXISTS chapters (          -- 書的哪一章是哪個條目（「看原文」）
    book TEXT NOT NULL, chapter TEXT NOT NULL, title TEXT NOT NULL, url TEXT NOT NULL,
    PRIMARY KEY (book, chapter)
) STRICT, WITHOUT ROWID;
";

/// 同一時間只讓一個程式讀維基百科（兩個一起讀就超過一分鐘 10 次了）；已經有別的在讀時是 None
pub fn only_reader(dir: &Path) -> Result<Option<std::fs::File>> {
    let f = std::fs::OpenOptions::new().create(true).append(true).open(dir.join("wiki.lock"))?;
    Ok(f.try_lock().is_ok().then_some(f))
}

pub fn open(dir: &Path) -> Result<Connection> {
    let con = Connection::open(dir.join(DB_FILE)).context("無法開啟 wiki.db")?;
    con.busy_timeout(Duration::from_secs(60))?;
    con.execute_batch(SCHEMA)?;
    Ok(con)
}

/// 一個條目開頭的資料（`fincial_data::wiki::Intro` 的內容）
#[derive(Debug, Clone, Default)]
pub struct Page {
    pub id: i64,
    pub title: String,
    pub shown: String,
    pub url: String,
    pub lead: String,
    pub redirects: Vec<String>,
    pub other: String,
}

/// `at`（「2026-12-24 10:20」）的幾天以前
fn days_before(at: &str, days: i64) -> String {
    let d = at.get(..10).and_then(|d| chrono::NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
    d.map_or(String::new(), |d| (d - chrono::Duration::days(days)).to_string())
}

/// 該問的分類（沒問過，或上次問是 [`LIST_DAYS`] 天以前）：（主題, 分類, 看幾層）
pub fn categories_due(con: &Connection, lang: &str, at: &str) -> Result<Vec<(&'static str, &'static str, u8)>> {
    let mut q = con.prepare("SELECT category FROM categories WHERE lang = ?1 AND read_at >= ?2")?;
    let done: HashSet<String> = q.query_map([lang, &days_before(at, LIST_DAYS)], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    let list = |t: &'static Topic| if lang == "zh" { t.zh } else { t.en };
    Ok(TOPICS.iter().flat_map(|t| list(t).iter().map(move |(c, d)| (t.key, *c, *d))).filter(|(_, c, _)| !done.contains(*c)).collect())
}

pub fn save_members(con: &mut Connection, lang: &str, topic: &str, category: &str, pages: &[(i64, String)], at: &str) -> Result<()> {
    let tx = con.transaction()?;
    tx.execute("DELETE FROM members WHERE lang = ?1 AND category = ?2", [lang, category])?;
    for (id, title) in pages {
        tx.execute("INSERT OR REPLACE INTO members VALUES (?1, ?2, ?3, ?4, ?5)", params![lang, category, topic, id, title])?;
    }
    tx.execute("INSERT OR REPLACE INTO categories VALUES (?1, ?2, ?3)", params![lang, category, at])?;
    tx.commit()?;
    Ok(())
}

/// 該讀開頭的條目（沒讀過，或上次讀是 [`PAGE_DAYS`] 天以前）
pub fn intros_due(con: &Connection, lang: &str, at: &str) -> Result<Vec<i64>> {
    let mut q = con.prepare(
        "SELECT DISTINCT page FROM members m WHERE lang = ?1
         AND NOT EXISTS (SELECT 1 FROM pages p WHERE p.lang = m.lang AND p.page = m.page AND p.read_at >= ?2) ORDER BY page",
    )?;
    Ok(q.query_map([lang, &days_before(at, PAGE_DAYS)], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?)
}

/// 存開頭；`asked` 裡問了卻沒有回來的（被刪掉的條目）也記下來，下次不再問
pub fn save_intros(con: &mut Connection, lang: &str, asked: &[i64], pages: &[Page], at: &str) -> Result<()> {
    let tx = con.transaction()?;
    let gone = asked.iter().filter(|id| !pages.iter().any(|p| p.id == **id)).map(|id| Page { id: *id, ..Default::default() });
    for p in pages.iter().cloned().chain(gone) {
        tx.execute(
            "INSERT INTO pages (lang, page, title, shown, url, lead, redirects, other, skip, read_at) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)
             ON CONFLICT (lang, page) DO UPDATE SET title = excluded.title, shown = excluded.shown, url = excluded.url, lead = excluded.lead,
                 redirects = excluded.redirects, other = excluded.other, skip = excluded.skip, read_at = excluded.read_at",
            params![lang, p.id, p.title, p.shown, p.url, p.lead, p.redirects.join("\n"), p.other, skip_reason(lang, &p.title, &p.lead).unwrap_or(""), at],
        )?;
    }
    tx.commit()?;
    Ok(())
}

/// 照現在的規則重新決定每個條目要不要放（規則改了，讀過的也跟著改）。回傳改了幾個
pub fn review(con: &mut Connection) -> Result<usize> {
    let rows: Vec<(String, i64, String, String, String)> = {
        let mut q = con.prepare("SELECT lang, page, title, lead, skip FROM pages")?;
        q.query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))?.collect::<rusqlite::Result<_>>()?
    };
    let tx = con.transaction()?;
    let mut n = 0;
    for (lang, page, title, lead, was) in rows {
        let now = skip_reason(&lang, &title, &lead).unwrap_or("");
        if now != was {
            tx.execute("UPDATE pages SET skip = ?3 WHERE lang = ?1 AND page = ?2", params![lang, page, now])?;
            n += 1;
        }
    }
    tx.commit()?;
    Ok(n)
}

/// 該讀全文的條目（沒讀過，或開頭後來又讀過一次），照主題的順序（技術分析先讀）
pub fn bodies_due(con: &Connection, lang: &str) -> Result<Vec<(usize, i64)>> {
    let mut q = con.prepare("SELECT p.page, m.topic FROM pages p JOIN members m ON m.lang = p.lang AND m.page = p.page WHERE p.lang = ?1 AND p.skip = '' AND (p.body IS NULL OR p.body_at < p.read_at)")?;
    let rows: Vec<(i64, String)> = q.query_map([lang], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    let order = |t: &str| TOPICS.iter().position(|x| x.key == t).unwrap_or(TOPICS.len());
    let mut best: BTreeMap<i64, usize> = BTreeMap::new();
    for (p, t) in rows {
        let o = order(&t);
        best.entry(p).and_modify(|x| *x = o.min(*x)).or_insert(o);
    }
    let mut v: Vec<(usize, i64)> = best.into_iter().map(|(p, o)| (o, p)).collect();
    v.sort_unstable();
    Ok(v)
}

/// 前幾個主題（技術分析、財報、股市、衍生性商品）和股票、選擇權直接有關：兩種語言都先讀完這些，再讀其他的
/// （使用者 2026-12-24：核心 AI 的定位是專門投資股票與選擇權的模型）
const FIRST: usize = 4;

/// 還沒讀全文的條目，照要讀的順序：（語言, 條目）
pub fn bodies_in_order(con: &Connection, langs: &[&'static str]) -> Result<Vec<(&'static str, i64)>> {
    let mut v = Vec::new();
    for (l, lang) in langs.iter().enumerate() {
        v.extend(bodies_due(con, lang)?.into_iter().map(|(topic, page)| (topic >= FIRST, l, topic, page, *lang)));
    }
    v.sort_unstable();
    Ok(v.into_iter().map(|x| (x.4, x.3)).collect())
}

pub fn save_body(con: &Connection, lang: &str, page: i64, body: &str, at: &str) -> Result<()> {
    con.execute("UPDATE pages SET body = ?3, body_at = ?4 WHERE lang = ?1 AND page = ?2", params![lang, page, body, at])?;
    Ok(())
}

/// 讀到哪裡：（分類裡的條目, 讀了開頭, 其中不用讀的, 讀了全文）
pub fn progress(con: &Connection, lang: &str) -> Result<[i64; 4]> {
    let one = |sql: &str| -> Result<i64> { Ok(con.query_row(sql, [lang], |r| r.get(0))?) };
    Ok([
        one("SELECT count(DISTINCT page) FROM members WHERE lang = ?1")?,
        one("SELECT count(*) FROM pages WHERE lang = ?1")?,
        one("SELECT count(*) FROM pages WHERE lang = ?1 AND skip <> ''")?,
        one("SELECT count(*) FROM pages WHERE lang = ?1 AND skip = '' AND body IS NOT NULL")?,
    ])
}

/// 不放進書庫的條目：人物、公司和機構、列表、作品（只看標題和開頭，所以全文不用讀）
fn skip_reason(lang: &str, title: &str, lead: &str) -> Option<&'static str> {
    if title.is_empty() {
        return Some("沒有這一頁");
    }
    let head: String = lead.chars().take(if lang == "zh" { 130 } else { 300 }).collect();
    let has = |list: &[&str]| list.iter().any(|w| head.contains(w));
    // 名字後面的括號裡寫了生卒年：「（1930年8月30日－）」「(May 8, 1894 – September 21, 1976)」「(born 1930)」；
    // 括號前面已經是一句話的（「…由查爾斯·道（1851–1902）…」）、標題是年份開頭的事件不算
    let (before, rest) = head.split_once(['（', '(']).unwrap_or((&head, ""));
    let named = before.chars().count() <= if lang == "zh" { 16 } else { 45 } && !title.starts_with(|c: char| c.is_ascii_digit());
    let paren: String = if named { rest.chars().take_while(|c| !"）)".contains(*c)).collect() } else { String::new() };
    let years = paren.split(|c: char| !c.is_ascii_digit()).filter(|x| x.len() == 4 && ("1500".."2030").contains(x)).count();
    let dash = paren.contains(['－', '—', '–', '-', '～']);
    if lang == "zh" {
        if title.ends_with("列表") || title.starts_with("各國") || title.contains("年表") {
            return Some("列表");
        }
        if (years >= 1 && paren.contains('日') && dash) || (years >= 2 && dash) || has(&["出生於"]) {
            return Some("人物");
        }
        // 台灣的交易所、主管機關留著：規則都從那裡來
        let local = ["臺灣", "台灣", "中華民國"].iter().any(|w| title.contains(w));
        // 「是一家美國的跨國科技公司」；「年報是一家公司…」「市值是指一家上市公司…」說的是名詞，不算
        let company = ["是一家", "是一間", "為一家", "為一間"].iter().any(|v| {
            head.split(v).skip(1).any(|x| {
                let x: String = x.chars().take(26).collect();
                let at = ["公司", "企業", "銀行", "集團", "券商", "機構", "基金會", "交易所"].iter().filter_map(|w| x.find(w)).min();
                !x.starts_with("上市") && at.is_some_and(|i| x[..i].chars().count() >= 2)
            })
        });
        if !local && (company || has(&["總部位於", "總部設", "NASDAQ：", "NYSE：", "港交所：", "上交所：", "深交所："])) {
            return Some("公司或機構");
        }
    } else {
        if ["List of", "Lists of", "Outline of", "Timeline of", "Index of", "Glossary of"].iter().any(|w| title.starts_with(w)) {
            return Some("列表");
        }
        if (years >= 2 && dash) || paren.contains("born") {
            return Some("人物");
        }
        if has(&["headquartered in", "based in ", "was founded", "founded in ", " Inc.", " Ltd", " LLC", " plc", " Corp.", " law firm"]) {
            return Some("公司或機構");
        }
        if years == 0 && has(&["film directed", "novel by", "television series", "is a book by", "documentary film", " film by "]) {
            return Some("作品");
        }
    }
    None
}

// ---------------------------------------------------------------- 合成書

/// 不放的節（參考文獻、外部連結…）
const DROP: &[&str] = &[
    "參見",
    "參看",
    "參考",
    "參考文獻",
    "參考資料",
    "參考來源",
    "註釋",
    "注釋",
    "註解",
    "備註",
    "腳註",
    "外部連結",
    "外部鏈接",
    "延伸閱讀",
    "擴展閱讀",
    "相關條目",
    "相關連結",
    "來源",
    "文獻",
    "see also",
    "references",
    "external links",
    "further reading",
    "notes",
    "bibliography",
    "footnotes",
    "sources",
    "citations",
    "notes and references",
    "references and notes",
    "works cited",
    "general references",
];

/// 全文整理成段落：拿掉參考文獻這些節、數學式的亂碼；小標題寫成「【…】」
pub fn clean(body: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    // 正在跳過的那一節是第幾層標題
    let mut dropping: Option<usize> = None;
    let mut n = 0;
    for line in body.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        let level = l.chars().take_while(|c| *c == '=').count();
        if level >= 2 && l.ends_with("==") {
            let name = l.trim_matches('=').trim();
            if dropping.is_some_and(|d| level > d) {
                continue;
            }
            dropping = DROP.contains(&name.to_lowercase().as_str()).then_some(level);
            if dropping.is_none() {
                out.push(format!("【{name}】"));
            }
            continue;
        }
        if dropping.is_some() || math_noise(l) {
            continue;
        }
        n += l.chars().count();
        if n > TEXT_CHARS {
            break;
        }
        out.push(l.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    // 沒有內容的小標題拿掉（內容都是表格、圖或數學式）
    let heading = |s: &String| s.starts_with('【') && s.ends_with('】');
    let keep: Vec<bool> = (0..out.len()).map(|i| !heading(&out[i]) || out.get(i + 1).is_some_and(|x| !heading(x))).collect();
    let mut k = keep.into_iter();
    out.retain(|_| k.next().unwrap_or(true));
    out
}

/// 數學式轉成文字後的亂碼：「{\displaystyle …}」、一行只有一兩個符號
fn math_noise(l: &str) -> bool {
    if l.contains("\\displaystyle") || l.contains("\\textstyle") || l.contains("{\\") {
        return true;
    }
    let letters = l.chars().filter(|c| c.is_alphanumeric()).count();
    l.chars().count() <= 3 && !l.chars().any(text::is_dense) || letters == 0
}

/// 條目的台灣名稱：開頭第一個詞（「本益比（英語：…）指…」），和標題、別名對得上才用；不然用標題
fn taiwan_name(p: &Page) -> String {
    let title = strip_note(if p.shown.is_empty() { &p.title } else { &p.shown }).to_string();
    let end = p.lead.find(['（', '(', '，', ',', '、', ' ']).unwrap_or(0);
    let first = p.lead[..end].trim().trim_end_matches(['是', '指', '為']).to_string();
    let n = first.chars().count();
    let known = |s: &str| {
        let f = text::fold_str(s);
        text::fold_str(&title) == f || p.redirects.iter().any(|r| text::fold_str(strip_note(r)) == f)
    };
    if (2..=20).contains(&n) && known(&first) { first } else { title }
}

/// 「期權 (金融)」→「期權」
fn strip_note(t: &str) -> &str {
    t.find([' ', '_'].as_slice()).filter(|&i| t[i..].trim_start_matches([' ', '_']).starts_with(['(', '（'])).map_or(t, |i| &t[..i]).trim()
}

/// 第一句裡寫的其他名稱：「（英語：Price-to-Earning Ratio，縮寫：P/E，又稱股價收益率，中國大陸、香港稱作市盈率）」
fn named_in(lead: &str) -> Vec<String> {
    const BEFORE: &[&str] = &[
        "英語縮寫為", "英語縮寫：", "英文縮寫為", "英文縮寫：", "縮寫為", "縮寫作", "縮寫：", "縮寫", "英語：", "英文：", "英語", "英文", "稱之為", "又稱為", "也稱為", "亦稱為",
        "又稱作", "也稱作", "稱作", "稱為", "又稱", "也稱", "亦稱", "或稱", "俗稱", "通稱", "簡稱為", "簡稱", "全稱", "又名", "又叫", "也叫", "又譯作", "又譯為", "又譯", "也譯作", "或譯", "譯作", "譯為",
    ];
    let first: String = lead.lines().next().unwrap_or("").chars().take(260).collect();
    let first = first.split('。').next().unwrap_or("");
    let mut out = Vec::new();
    let mut named = false;
    // 「縮寫：P/E、PE 或 PER」：同一小段裡，前面有「縮寫」「又稱」這些字，後面用頓號接的也算
    for (part, new) in first
        .split(['（', '）', '(', ')', '，', ',', '；', ';'])
        .skip(1)
        .flat_map(|x| x.split('、').flat_map(|y| y.split(" 或 ")).enumerate().map(|(k, y)| (y, k == 0)))
    {
        named &= !new;
        let at = BEFORE.iter().filter_map(|m| part.rfind(m).map(|i| i + m.len())).max();
        named |= at.is_some();
        if !named {
            continue;
        }
        let t = part[at.unwrap_or(0)..].trim().trim_matches(['「', '」', '『', '』', '《', '》', '“', '”', '"', '：', ':', ' ']);
        let han = t.chars().all(|c| text::is_dense(c) || c.is_ascii_alphanumeric());
        if (2..=12).contains(&t.chars().count()) && han && t.chars().any(text::is_dense) || t.is_ascii() && crate::library::understand::latin_term(t).is_some() {
            out.push(t.to_string());
        }
    }
    out
}

/// 這個條目的其他名稱：標題、第一句寫的、另一種語言的名稱、別名（不重複，拿掉和主要名稱一樣的、太長的、像句子的）
fn also_called(p: &Page, name: &str) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::from([key(name)]);
    [strip_note(&p.shown).to_string(), strip_note(&p.title).to_string()]
        .into_iter()
        .chain(named_in(&p.lead))
        .chain([strip_note(&p.other).to_string()])
        .chain(p.redirects.iter().map(|r| strip_note(r).to_string()))
        .map(|t| t.replace(['–', '—', '‐', '‑'], "-").trim().to_string())
        .filter(|t| (2..=60).contains(&t.chars().count()) && t.split_whitespace().count() <= 8 && !t.contains(['#', ':', '：']))
        .filter(|t| !key(t).is_empty() && seen.insert(key(t)))
        .take(24)
        .collect()
}

/// 比對名稱用：不分大小寫、繁簡、全半形，不看空白、連字號、句點
fn key(t: &str) -> String {
    text::fold_str(t).chars().filter(|c| c.is_alphanumeric()).collect()
}

/// 一個條目：名稱、又稱、開頭第一句、文字
#[derive(Debug, Clone, Default)]
pub struct Entry {
    pub name: String,
    pub also: Vec<String>,
    pub first: String,
    pub other: String,
    pub paras: Vec<String>,
}

fn entry(lang: &str, p: &Page, body: Option<&str>) -> Entry {
    let name = if lang == "zh" { taiwan_name(p) } else { strip_note(&p.title).to_string() };
    let paras = clean(body.filter(|b| !b.trim().is_empty()).unwrap_or(&p.lead));
    let first = paras.iter().find(|l| !l.starts_with('【')).and_then(|l| text::sentences(l).into_iter().next()).unwrap_or_default();
    Entry { also: also_called(p, &name), other: strip_note(&p.other).replace(['–', '—', '‐', '‑'], "-"), name, first, paras }
}

/// 一章的文字
fn chapter_text(lang: &str, e: &Entry, title: &str) -> String {
    let mut s = format!("# {}\n\n", text::clip(&e.name, 56));
    if lang == "zh" {
        s.push_str(&format!("來源：維基百科〈{title}〉（CC BY-SA 4.0）。"));
        if !e.also.is_empty() {
            s.push_str(&format!("{}又稱：{}。", e.name, e.also.join("、")));
        }
    } else {
        s.push_str(&format!("Source: Wikipedia, \"{title}\" (CC BY-SA 4.0). "));
        if !e.also.is_empty() {
            s.push_str(&format!("{} is also called: {}.", e.name, e.also.join(", ")));
        }
    }
    s.push_str("\n\n");
    for l in &e.paras {
        s.push_str(l);
        s.push_str("\n\n");
    }
    s
}

/// 每個條目算哪一個主題（在好幾個主題的分類裡：算排在前面的）
fn topics_of(con: &Connection, lang: &str) -> Result<BTreeMap<i64, usize>> {
    let mut topic: BTreeMap<i64, usize> = BTreeMap::new();
    let mut q = con.prepare("SELECT page, topic FROM members WHERE lang = ?1")?;
    for row in q.query_map([lang], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, String>(1)?)))? {
        let (p, t) = row?;
        let o = TOPICS.iter().position(|x| x.key == t).unwrap_or(TOPICS.len() - 1);
        topic.entry(p).and_modify(|x| *x = o.min(*x)).or_insert(o);
    }
    Ok(topic)
}

/// 讀過的條目（人物、公司不算）：主題 → 條目（照標題排）
fn load_pages(con: &Connection, lang: &str) -> Result<BTreeMap<usize, Vec<(Page, Option<String>)>>> {
    let topic = topics_of(con, lang)?;
    let mut q = con.prepare("SELECT page, title, shown, url, lead, redirects, other, body FROM pages WHERE lang = ?1 AND skip = '' ORDER BY title")?;
    let rows = q.query_map([lang], |r| {
        let red: String = r.get(5)?;
        let p = Page { id: r.get(0)?, title: r.get(1)?, shown: r.get(2)?, url: r.get(3)?, lead: r.get(4)?, redirects: red.lines().map(str::to_string).collect(), other: r.get(6)? };
        Ok((p, r.get::<_, Option<String>>(7)?))
    })?;
    let mut out: BTreeMap<usize, Vec<(Page, Option<String>)>> = BTreeMap::new();
    for row in rows {
        let (p, body) = row?;
        if let Some(t) = topic.get(&p.id) {
            out.entry(*t).or_default().push((p, body));
        }
    }
    Ok(out)
}

/// 每個主題有幾個條目、幾個讀了全文（只數，不讀內容）
fn counts(con: &Connection, lang: &str) -> Result<Vec<(usize, usize)>> {
    let topic = topics_of(con, lang)?;
    let mut out = vec![(0, 0); TOPICS.len()];
    let mut q = con.prepare("SELECT page, body IS NOT NULL FROM pages WHERE lang = ?1 AND skip = ''")?;
    for row in q.query_map([lang], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, bool>(1)?)))? {
        let (page, full) = row?;
        if let Some(t) = topic.get(&page) {
            out[*t].0 += 1;
            out[*t].1 += usize::from(full);
        }
    }
    Ok(out)
}

/// 一本合成的書，和它的每一章是哪個條目（章名, 條目, 連結）
pub struct WikiBook {
    pub book: TextBook,
    pub links: Vec<(String, String, String)>,
}

/// 合成的書：每個主題、每種語言，一本最多 [`PER_BOOK`] 個條目
pub fn books(con: &Connection) -> Result<Vec<WikiBook>> {
    let mut out = Vec::new();
    for lang in ["zh", "en"] {
        for (t, pages) in load_pages(con, lang)? {
            let topic = &TOPICS[t];
            // 只有一兩句話的條目不放
            let pages: Vec<_> = pages.into_iter().filter(|(p, body)| p.lead.chars().count().max(body.as_ref().map_or(0, |b| b.chars().count())) >= MIN_CHARS).collect();
            let parts = pages.len().div_ceil(PER_BOOK);
            for (k, part) in pages.chunks(pages.len().div_ceil(parts.max(1)).max(1)).enumerate() {
                let no = if parts > 1 { format!("（{}）", k + 1) } else { String::new() };
                let tag = if lang == "zh" { "中文" } else { "英文" };
                let entries: Vec<(Entry, &str)> = part.iter().map(|(p, body)| (entry(lang, p, body.as_deref()), p.title.as_str())).collect();
                let links = part.iter().zip(&entries).map(|((p, _), (e, _))| (text::clip(&e.name, 56), p.title.clone(), p.url.clone())).collect();
                let book = TextBook {
                    id: format!("wiki{lang}{}{}", topic.key, k + 1),
                    name: format!("維基百科：{}{no}，{tag}", topic.name),
                    method: "維基百科".into(),
                    text: entries.iter().map(|(e, title)| chapter_text(lang, e, title)).collect(),
                    facts: entries
                        .iter()
                        .map(|(e, _)| library::Fact {
                            chapter: text::clip(&e.name, 56),
                            terms: std::iter::once(e.name.clone()).chain(e.also.iter().take(8).cloned()).collect(),
                            text: e.first.clone(),
                            pair: (lang == "zh" && !e.other.is_empty()).then(|| (e.name.clone(), e.other.clone())),
                        })
                        .collect(),
                };
                out.push(WikiBook { book, links });
            }
        }
    }
    Ok(out)
}

/// 有新讀到的條目就把書重寫放進書庫；使用者拿掉的書不會再放回去。回傳更新了哪幾本
pub fn update_books(dir: &Path, con: &Connection, at: &str) -> Result<Vec<String>> {
    let mut due: Vec<(WikiBook, String)> = Vec::new();
    for b in books(con)? {
        let hash = format!("{:016x}", index::fnv(&b.book.text));
        let made: Option<String> = con.query_row("SELECT hash FROM books WHERE id = ?1", [&b.book.id], |r| r.get(0)).optional()?;
        if made.as_ref() == Some(&hash) || (made.is_some() && !library::in_catalog(dir, &b.book.id)) {
            continue;
        }
        due.push((b, hash));
    }
    let made = library::put_texts(dir, due.iter().map(|b| &b.0.book))?;
    for (b, hash) in &due {
        let id = &b.book.id;
        con.execute("DELETE FROM chapters WHERE book = ?1", [id])?;
        for (chapter, title, url) in &b.links {
            con.execute("INSERT OR IGNORE INTO chapters VALUES (?1, ?2, ?3, ?4)", params![id, chapter, title, url])?;
        }
        con.execute(
            "INSERT INTO books VALUES (?1, ?2, ?3) ON CONFLICT (id) DO UPDATE SET hash = excluded.hash, made_at = excluded.made_at",
            params![id, hash, at],
        )?;
    }
    Ok(made)
}

fn open_read(dir: &Path) -> Result<Option<Connection>> {
    let p = dir.join(DB_FILE);
    if !p.exists() {
        return Ok(None);
    }
    let con = Connection::open_with_flags(p, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    con.busy_timeout(Duration::from_secs(5))?;
    Ok(Some(con))
}

/// 書庫搜尋結果的「看原文」：這一章是哪一個條目
pub fn page_link(dir: &Path, book: &str, chapter: &str) -> Option<String> {
    if !book.starts_with("wiki") {
        return None;
    }
    let con = open_read(dir).ok()??;
    con.query_row("SELECT url FROM chapters WHERE book = ?1 AND chapter = ?2", [book, chapter], |r| r.get(0)).optional().ok()?
}

/// 讀書頁「維基百科」：每個主題讀了幾個條目、還有幾個要讀
pub fn page(dir: &Path) -> Result<Value> {
    let Some(con) = open_read(dir)? else { return Ok(json!({ "topics": [], "books": 0 })) };
    let (zh, en) = (counts(&con, "zh")?, counts(&con, "en")?);
    let topics: Vec<Value> = TOPICS
        .iter()
        .enumerate()
        .map(|(k, t)| json!({ "name": t.name, "zh": zh[k].0, "zh_full": zh[k].1, "en": en[k].0, "en_full": en[k].1 }))
        .collect();
    let last: Option<String> = con.query_row("SELECT max(coalesce(body_at, read_at)) FROM pages", [], |r| r.get(0))?;
    let books: i64 = con.query_row("SELECT count(*) FROM books", [], |r| r.get(0))?;
    Ok(json!({ "topics": topics, "books": books, "at": last }))
}

#[cfg(test)]
mod tests {
    use super::*;

    const LEAD: &str = "本益比（英語：Price-to-Earning Ratio ，縮寫：P/E、PE 或 PER，又稱股價收益率，中國大陸、香港稱作市盈率），指股票的每股市價除以每股盈餘，通常作為股票是便宜抑或昂貴的指標。本益比把企業的股價與其製造財富的能力聯繫起來。";

    fn pe() -> Page {
        Page {
            id: 1,
            title: "市盈率".into(),
            shown: "市盈率".into(),
            url: "https://zh.wikipedia.org/wiki/PE".into(),
            lead: LEAD.into(),
            redirects: vec!["本益比".into(), "股價收益比".into(), "市价盈利率".into()],
            other: "Price–earnings ratio".into(),
        }
    }

    #[test]
    fn names_follow_the_local_word_and_collect_the_others() {
        let p = pe();
        assert_eq!(taiwan_name(&p), "本益比");
        let also = also_called(&p, "本益比");
        for w in ["市盈率", "股價收益率", "股價收益比", "Price-earnings ratio", "Price-to-Earning Ratio", "PER"] {
            assert!(also.iter().any(|x| x == w), "少了 {w}：{also:?}");
        }
        assert!(!also.iter().any(|x| x == "本益比"));
        // 開頭的詞和標題對不上：用標題；標題的「(金融)」拿掉
        let q = Page { title: "期權 (金融)".into(), lead: "在金融中，期權是一種合約，持有人可以在某一天以固定的價格買進或賣出資產。".into(), ..Default::default() };
        assert_eq!(taiwan_name(&q), "期權");
        assert_eq!(strip_note("Beta (finance)"), "Beta");
        assert_eq!(strip_note("F分布"), "F分布");
    }

    #[test]
    fn people_companies_and_lists_are_left_out() {
        let r = |lang, title, lead: &str| skip_reason(lang, title, lead);
        assert_eq!(r("zh", "市盈率", LEAD), None);
        assert_eq!(r("zh", "某人", "某人（英語：Some One，1930年8月30日－），美國投資者，長期以價值投資聞名，寫過許多給股東的信，也常常公開談自己的看法。"), Some("人物"));
        assert_eq!(r("zh", "某公司", "某某資產管理是一家總部位於紐約的投資管理公司，在全球三十個國家設有辦公室，為法人和個人投資人管理資產，並提供風險管理的服務。"), Some("公司或機構"));
        assert_eq!(r("zh", "股市崩盤列表", &"這是歷年股市崩盤的列表。".repeat(6)), Some("列表"));
        let en = "In finance, a moving average is a calculation to analyze data points by creating a series of averages of different selections of the full data set.";
        assert_eq!(r("en", "Moving average", en), None);
        assert_eq!(r("en", "Some One", &format!("Some One (born August 30, 1930) is an American investor. {en}")), Some("人物"));
        assert_eq!(r("en", "List of x", en), Some("列表"));
        assert_eq!(r("en", "Public company", "A public company is a company whose ownership is organized via shares of stock which are freely traded on a stock exchange."), None);
        assert_eq!(r("en", "Some Capital", "Some Capital is an American hedge fund based in New York City, managing assets for institutions since 1990."), Some("公司或機構"));
        assert_eq!(r("zh", "本益成長比", "本益成長比（英語：Price/Earnings to Growth Ratio，PEG）是由上市公司的本益比除以盈利增長速度得到的數值，最先由投資家提出，用來看股價是不是太貴。"), None);
        assert_eq!(r("zh", "股票", "股票是一種有價證券，是股份有限公司為籌集資金發給投資者作為公司資本部分所有權的憑證，成為股東以此獲得股息，並分享公司成長的利潤。"), None);
        assert_eq!(r("zh", "2008年環球金融危機", "2008年環球金融危機（2007年8月9日－2009年3月），又稱金融海嘯，是一場在2007年8月9日開始浮現的金融危機，投資人開始對按揭證券的價值失去信心。"), None);
        assert_eq!(r("zh", "年報", "年報是一家公司每年向股東公布的報告，內容有經營的情形和財務報表，上市公司依規定要在期限以前公布，投資人可以從這裡了解公司。"), None);
        assert_eq!(r("zh", "市值", "市值，即市場價值，是指一家上市公司的發行股份按市場價格計算出來的股票總價值，其計算方法為每股股票的市場價格乘以發行總股數，整個股市所有上市公司的市值加總即為總市值。"), None);
        assert_eq!(r("en", "Dow theory", "The Dow theory on stock price movement is a form of technical analysis. It was derived from 255 editorials written by Charles H. Dow (1851–1902), journalist and founder."), None);
        assert_eq!(r("zh", "臺灣證券交易所", "臺灣證券交易所股份有限公司，簡稱證交所，是一家負責台灣上市股票集中交易的公司，股市的交易時間、漲跌幅限制都由它公告。"), None);
    }

    #[test]
    fn the_text_keeps_the_sections_that_say_something() {
        let body = "開頭第一段。\n\n\n== 計算方法 ==\n本益比＝每股市價／每股盈餘\n  \n    P\n    \n{\\displaystyle P}\n\n=== 例子 ===\n股價 100 元。\n\n== 公式 ==\n{\\displaystyle x}\n\n== 參見 ==\n甲\n=== 子節 ===\n乙\n\n== 評論 ==\n有人認為太簡單。\n\n== 參考文獻 ==\n某某";
        assert_eq!(clean(body), ["開頭第一段。", "【計算方法】", "本益比＝每股市價／每股盈餘", "【例子】", "股價 100 元。", "【評論】", "有人認為太簡單。"]);
    }

    #[test]
    fn pages_become_a_book_that_answers_by_any_name() {
        let dir = std::env::temp_dir().join(format!("fincial-wiki-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mut con = open(&dir).unwrap();
        let at = "2026-12-24 10:20";
        let n = categories_due(&con, "zh", at).unwrap().len();
        assert_eq!(n, TOPICS.iter().map(|t| t.zh.len()).sum::<usize>());
        let ma = Page {
            id: 2,
            title: "移動平均".into(),
            shown: "移動平均".into(),
            url: "https://zh.wikipedia.org/wiki/MA".into(),
            lead: "移動平均（英語：Moving Average，MA），又稱均線，是技術分析中一種分析時間序列的工具，把最近一段日子的收盤價加起來平均，用來看出趨勢的方向。".into(),
            redirects: vec!["均線".into()],
            other: "Moving average".into(),
        };
        save_members(&mut con, "zh", "fin", "財務比率", &[(1, "市盈率".into()), (3, "刪掉的".into())], at).unwrap();
        save_members(&mut con, "zh", "ta", "技术分析", &[(2, "移動平均".into())], at).unwrap();
        save_members(&mut con, "zh", "ta", "投資指標", &[(1, "市盈率".into())], at).unwrap();
        assert_eq!(categories_due(&con, "zh", at).unwrap().len(), n - 3);
        assert_eq!(categories_due(&con, "zh", "2027-01-30 10:20").unwrap().len(), n, "一個月後重新問");
        assert_eq!(intros_due(&con, "zh", at).unwrap(), [1, 2, 3]);
        save_intros(&mut con, "zh", &[1, 2, 3], &[pe(), ma], at).unwrap();
        assert!(intros_due(&con, "zh", at).unwrap().is_empty(), "刪掉的條目不再問");
        assert_eq!(bodies_due(&con, "zh").unwrap(), [(0, 1), (0, 2)]);
        // 股票、選擇權的主題兩種語言都先讀，再讀其他主題
        save_members(&mut con, "zh", "ai", "机器学习", &[(7, "神經網路".into())], at).unwrap();
        save_members(&mut con, "en", "der", "Options (finance)", &[(8, "Put option".into())], at).unwrap();
        let more = |id, t: &str, lead: &str| Page { id, title: t.into(), shown: t.into(), url: String::new(), lead: lead.into(), redirects: vec![], other: String::new() };
        save_intros(&mut con, "zh", &[7], &[more(7, "神經網路", "神經網路是一種模仿大腦的計算模型，由許多層節點組成，從大量的例子裡學會分類和預測，是深度學習的基礎，常用在影像、語音和文字。")], at).unwrap();
        save_intros(&mut con, "en", &[8], &[more(8, "Put option", "In finance, a put or put option is a derivative instrument that gives the holder the right to sell an asset at a specified price by a specified date to the writer of the put.")], at).unwrap();
        assert_eq!(bodies_in_order(&con, &["zh", "en"]).unwrap(), [("zh", 1), ("zh", 2), ("en", 8), ("zh", 7)]);
        con.execute_batch("DELETE FROM pages WHERE page IN (7, 8); DELETE FROM members WHERE page IN (7, 8)").unwrap();
        save_body(&con, "zh", 1, &format!("{LEAD}\n\n== 計算方法 ==\n本益比＝每股市價／每股盈餘。{}\n\n== 參考文獻 ==\n某某", "每股盈餘通常用過去四季的合計。".repeat(20)), at).unwrap();
        save_body(&con, "zh", 2, "", at).unwrap();
        assert!(bodies_due(&con, "zh").unwrap().is_empty());
        assert_eq!(progress(&con, "zh").unwrap(), [3, 3, 1, 2]);
        assert_eq!(review(&mut con).unwrap(), 0);

        // 兩個條目都在「技術分析」這本（一個條目在好幾類時算第一個主題）
        assert_eq!(update_books(&dir, &con, at).unwrap(), ["維基百科：技術分析，中文"]);
        assert!(update_books(&dir, &con, at).unwrap().is_empty(), "沒有新的就不動書庫");
        let b = library::load_book(&dir, "wikizhta1").unwrap();
        assert_eq!(b.chapters.iter().map(|c| c.title.as_str()).collect::<Vec<_>>(), ["本益比", "移動平均"]);
        let def = |t: &str| b.definitions.iter().find(|d| d.term == text::fold_str(t)).map(|d| (d.passage, d.text.clone()));
        let (at_pe, sentence) = def("市盈率").unwrap();
        assert_eq!(at_pe, b.chapters[0].first);
        assert!(sentence.starts_with("本益比（英語") && def("均線").unwrap().0 == b.chapters[1].first);
        assert!(b.aliases.contains(&(text::fold_str("本益比"), "price-earnings ratio".into())), "{:?}", b.aliases);
        assert!(b.passages[at_pe].text.get().contains("CC BY-SA 4.0"));
        assert!(!b.passages.iter().any(|p| p.text.get().contains("某某")));
        assert_eq!(page_link(&dir, "wikizhta1", "本益比").as_deref(), Some("https://zh.wikipedia.org/wiki/PE"));
        assert_eq!(page_link(&dir, "wikizhta1", "沒有這一章"), None);
        assert_eq!(page_link(&dir, "rssstockfeel2026", "本益比"), None);
        let v = page(&dir).unwrap();
        assert_eq!((v["topics"][0]["zh"].as_u64(), v["topics"][0]["zh_full"].as_u64(), v["books"].as_i64()), (Some(2), Some(2), Some(1)));

        // 使用者拿掉的書不會再放回去
        library::delete(&dir, "wikizhta1").unwrap();
        save_body(&con, "zh", 2, "移動平均，又稱均線，是技術分析的工具，有簡單、加權、指數三種算法，天數越長越平滑，也越慢反映最近的變化。", "2026-12-25 10:20").unwrap();
        assert!(update_books(&dir, &con, at).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

//! GitHub 和 Hugging Face（2026-12-24 使用者「可以讀github與hugging face相關AI資料」）：
//! 清單是 JSON；專案、模型的說明（README）另外一篇一篇抓，一晚最多 [`PAGES_A_NIGHT`] 篇。
//!
//! 不用帳號、不下載程式也不下載模型。說明是別人寫的，只當文字存（程式碼整段拿掉），不照裡面寫的做。

use serde_json::Value;

use super::{Connection, Item, OptionalExtension, PAGES_A_NIGHT, Result, SUMMARY_CHARS, Source, one_line, taiwan_time, text};

/// 一份說明最多存幾個字、少於幾個字的不收（只有標題，或只說「請看網站」）
const README_CHARS: usize = 12_000;
const README_LEAST: usize = 300;

/// 要查的清單（第一個和 [`Source::url`] 相同）。GitHub 照星星數排，只要有一定的人用；每一種題目輪流讀
pub const LISTS: &[(&str, &[&str])] = &[
    (
        "github",
        &[
            "https://api.github.com/search/repositories?q=self-improving+stars:%3E200+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:quantitative-finance+stars:%3E300+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:time-series-forecasting+stars:%3E200+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:automl+stars:%3E300+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:knowledge-distillation+stars:%3E200+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:options-pricing+stars:%3E50+archived:false&sort=stars&order=desc&per_page=50",
            "https://api.github.com/search/repositories?q=topic:learning-to-rank+stars:%3E100+archived:false&sort=stars&order=desc&per_page=50",
        ],
    ),
    (
        "hfmodels",
        &[
            "https://huggingface.co/api/models?pipeline_tag=time-series-forecasting&sort=trendingScore&direction=-1&limit=40",
            "https://huggingface.co/api/models?pipeline_tag=tabular-regression&sort=trendingScore&direction=-1&limit=20",
            "https://huggingface.co/api/models?pipeline_tag=tabular-classification&sort=trendingScore&direction=-1&limit=20",
            "https://huggingface.co/api/models?pipeline_tag=text-ranking&sort=trendingScore&direction=-1&limit=20",
            "https://huggingface.co/api/models?pipeline_tag=sentence-similarity&sort=trendingScore&direction=-1&limit=20",
        ],
    ),
];

/// 清單上的一個專案或模型（說明還沒抓）
#[derive(Debug, Clone, PartialEq)]
pub struct Card {
    /// 給人看的網址，也是「看過了」的記號
    pub page: String,
    pub readme: String,
    pub name: String,
    pub about: String,
    /// 幾顆星、下載幾次、授權（寫在內文第一行）
    pub facts: String,
    pub published: String,
    pub tags: Vec<String>,
}

fn thousands(n: u64) -> String {
    let s = n.to_string();
    s.bytes().enumerate().fold(String::new(), |mut o, (i, b)| {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            o.push(',');
        }
        o.push(b as char);
        o
    })
}

/// 「誰／名稱」：只留一般的字，免得組出奇怪的網址
fn safe_name(s: &str) -> bool {
    let part = |p: &str| !p.is_empty() && !p.starts_with('.') && p.chars().all(|c| c.is_ascii_alphanumeric() || "-_.".contains(c));
    s.split_once('/').is_some_and(|(a, b)| part(a) && part(b))
}

fn words(v: &Value) -> Vec<String> {
    v.as_array().into_iter().flatten().filter_map(Value::as_str).map(one_line).filter(|s| !s.is_empty()).collect()
}

/// 模型的用途（清單的 pipeline_tag）
fn task(tag: &str) -> &str {
    match tag {
        "time-series-forecasting" => "預測時間序列的模型",
        "tabular-regression" => "預測表格數字的模型",
        "tabular-classification" => "表格分類的模型",
        "text-ranking" => "重新排序搜尋結果的模型",
        "sentence-similarity" => "比對句子意思的模型",
        t => t,
    }
}

/// 一份清單：GitHub 是 `{"items": […]}`、Hugging Face 是 `[…]`
pub fn cards(bytes: &[u8]) -> Result<Vec<Card>, String> {
    let bad = || "網站回的不是清單（可能是錯誤頁）".to_string();
    let v: Value = serde_json::from_slice(bytes).map_err(|_| bad())?;
    let s = |x: &Value, k: &str| x[k].as_str().unwrap_or("").trim().to_string();
    if let Some(list) = v["items"].as_array() {
        let one = |x: &Value| {
            let (name, branch) = (s(x, "full_name"), s(x, "default_branch"));
            let ok = safe_name(&name) && !branch.is_empty() && branch.chars().all(|c| c.is_ascii_alphanumeric() || "-_./".contains(c)) && !branch.contains("..");
            ok.then(|| {
                let mut facts = format!("GitHub 專案：{} 顆星", thousands(x["stargazers_count"].as_u64().unwrap_or(0)));
                for (k, v) in [("程式語言 ", s(x, "language")), ("授權 ", s(&x["license"], "spdx_id"))] {
                    if !v.is_empty() && v != "NOASSERTION" {
                        facts += &format!("，{k}{v}");
                    }
                }
                Card {
                    page: format!("https://github.com/{name}"),
                    readme: format!("https://raw.githubusercontent.com/{name}/{branch}/README.md"),
                    about: one_line(&s(x, "description")),
                    facts,
                    published: taiwan_time(&s(x, "pushed_at")),
                    tags: words(&x["topics"]),
                    name,
                }
            })
        };
        return Ok(list.iter().filter_map(one).collect());
    }
    let list = v.as_array().ok_or_else(bad)?;
    let one = |x: &Value| {
        let name = s(x, "id");
        // 要登入才看得到的不抓
        let open = x["private"].as_bool() != Some(true) && matches!(x["gated"], Value::Null | Value::Bool(false));
        (safe_name(&name) && open).then(|| {
            let tags = words(&x["tags"]);
            let mut facts = format!("Hugging Face 模型：最近一個月下載 {} 次、{} 個讚", thousands(x["downloads"].as_u64().unwrap_or(0)), thousands(x["likes"].as_u64().unwrap_or(0)));
            if let Some(l) = tags.iter().find_map(|t| t.strip_prefix("license:")) {
                facts += &format!("，授權 {l}");
            }
            Card {
                page: format!("https://huggingface.co/{name}"),
                readme: format!("https://huggingface.co/{name}/raw/main/README.md"),
                about: task(&s(x, "pipeline_tag")).to_string(),
                facts,
                published: taiwan_time(&s(x, "createdAt")),
                tags: tags.into_iter().filter(|t| !t.contains(':')).collect(),
                name,
            }
        })
    };
    Ok(list.iter().filter_map(one).collect())
}

/// 還沒看過的，每份清單輪流拿一個（前面的先），一次最多 [`PAGES_A_NIGHT`] 個
pub fn cards_due(con: &Connection, lists: &[Vec<Card>]) -> Result<Vec<Card>> {
    let mut out: Vec<Card> = Vec::new();
    for k in 0..lists.iter().map(Vec::len).max().unwrap_or(0) {
        for c in lists.iter().filter_map(|l| l.get(k)) {
            let seen = out.iter().any(|x| x.page == c.page) || con.query_row("SELECT 1 FROM pages WHERE url = ?1", [&c.page], |_| Ok(())).optional()?.is_some();
            if !seen {
                out.push(c.clone());
                if out.len() == PAGES_A_NIGHT {
                    return Ok(out);
                }
            }
        }
    }
    Ok(out)
}

/// 專案或模型加上它的說明；說明太短的不收
pub fn card_item(c: &Card, readme: &[u8]) -> Option<Item> {
    let body = markdown(&String::from_utf8_lossy(readme));
    if body.iter().map(|l| l.chars().count()).sum::<usize>() < README_LEAST {
        return None;
    }
    let mut n = 0;
    let body: Vec<String> = body
        .into_iter()
        .take_while(|l| {
            n += l.chars().count();
            n <= README_CHARS
        })
        .collect();
    let title = if c.about.is_empty() { c.name.clone() } else { text::clip(&format!("{}：{}", c.name, c.about), 160) };
    let first = if c.published.is_empty() { format!("{}。", c.facts) } else { format!("{}，{}。", c.facts, &c.published[..10]) };
    Some(Item {
        guid: c.page.clone(),
        link: c.page.clone(),
        summary: text::clip(&format!("{first}{}", c.about), SUMMARY_CHARS),
        body: std::iter::once(first).chain(body).collect::<Vec<_>>().join("\n"),
        title,
        published: c.published.clone(),
        tags: c.tags.iter().take(12).cloned().collect(),
    })
}

/// Hugging Face 每天挑的論文（標題、摘要、關鍵字）
pub fn papers(bytes: &[u8]) -> Result<Vec<Item>, String> {
    let v: Value = serde_json::from_slice(bytes).map_err(|_| "網站回的不是清單（可能是錯誤頁）".to_string())?;
    let list = v.as_array().ok_or("網站回的不是清單（可能是錯誤頁）")?;
    let one = |x: &Value| {
        let p = &x["paper"];
        let id = p["id"].as_str().filter(|i| i.len() >= 9 && i.chars().all(|c| c.is_ascii_digit() || c == '.'))?;
        let (title, about) = (one_line(p["title"].as_str()?), one_line(p["summary"].as_str().unwrap_or("")));
        let link = format!("https://huggingface.co/papers/{id}");
        Some(Item {
            guid: link.clone(),
            link,
            published: taiwan_time(p["publishedAt"].as_str().unwrap_or("")).chars().take(10).collect(),
            summary: text::clip(&about, SUMMARY_CHARS),
            body: about,
            tags: words(&p["ai_keywords"]).into_iter().take(12).collect(),
            title,
        })
    };
    Ok(list.iter().filter_map(one).filter(|i| !i.title.is_empty()).collect())
}

/// arXiv 的論文編號：arXiv 的連結（…/abs/2612.10760v1）、Hugging Face 的（…/papers/2612.10760）和 NEP 的（…RePEc:arx:papers:2612.10760&…）是同一篇
pub fn paper_id(link: &str) -> Option<&str> {
    let rest = ["arxiv.org/abs/", "huggingface.co/papers/", "RePEc:arx:papers:"].iter().find_map(|p| link.split_once(p))?.1;
    let id = rest.split(['v', '?', '#', '/', '&']).next()?;
    (id.len() >= 9 && id.chars().all(|c| c.is_ascii_digit() || c == '.')).then_some(id)
}

/// 同一篇論文在別的來源會是哪些連結（SQL 的 LIKE 寫法）；不是論文的是空的
pub fn same_paper(link: &str) -> Vec<String> {
    if let Some(id) = paper_id(link) {
        return vec![format!("%arxiv.org/abs/{id}%"), format!("%huggingface.co/papers/{id}"), format!("%RePEc:arx:papers:{id}&%")];
    }
    // NEP 的幾份清單會收到同一篇：…?u=RePEc:xxx:yyyy:zz&r=&r=for
    let handle = link.split_once("u=RePEc:").and_then(|(_, r)| r.split('&').next()).filter(|h| h.len() > 8);
    handle.map(|h| format!("%u=RePEc:{}&%", h.replace(['%', '_'], "_"))).into_iter().collect()
}

/// 說明裡這些段落沒有內容：怎麼安裝、怎麼引用、授權、贊助、目錄
const SKIP: &[&str] = &[
    "install", "citation", "citing", "cite", "license", "licence", "contributing", "contributors", "acknowledg", "star history", "sponsor", "community",
    "contact", "table of contents", "contents", "changelog", "support", "目錄", "安裝", "安装", "引用", "授權", "许可", "聯絡", "联系", "贊助",
];

/// README（Markdown）變成文字，一段一行：拿掉開頭的設定、程式碼、圖片、網址和標記；沒有內容的段落（[`SKIP`]）不要
pub fn markdown(md: &str) -> Vec<String> {
    let md = md.trim_start_matches('\u{feff}');
    // 模型說明開頭的設定（--- … ---）
    let md = md.strip_prefix("---").and_then(|r| r.split_once("\n---")).map_or(md, |(_, rest)| rest);
    let md = without(md, "<!--", "-->");
    let (mut out, mut para) = (Vec::new(), String::new());
    let (mut fence, mut skip): (Option<&str>, Option<usize>) = (None, None);
    let end = |para: &mut String, out: &mut Vec<String>| {
        let l = one_line(&plain(para));
        // 只剩標點的（一排徽章）不算
        if l.chars().any(char::is_alphanumeric) {
            out.push(l);
        }
        para.clear();
    };
    for l in md.lines() {
        let t = l.trim();
        if let Some(f) = fence {
            if t.starts_with(f) {
                fence = None;
            }
            continue;
        }
        if let Some(f) = ["```", "~~~"].into_iter().find(|f| t.starts_with(f)) {
            end(&mut para, &mut out);
            fence = Some(f);
            continue;
        }
        let level = t.chars().take_while(|c| *c == '#').count();
        if (1..=6).contains(&level) && t[level..].starts_with([' ', '\t']) {
            end(&mut para, &mut out);
            if skip.is_none_or(|s| level <= s) {
                let name = one_line(&plain(t[level..].trim_matches(['#', ' ', '\t']))).to_lowercase();
                let name = name.trim_start_matches(|c: char| !c.is_alphanumeric());
                skip = SKIP.iter().any(|w| name.starts_with(w)).then_some(level);
            }
            if skip.is_none() {
                para.push_str(&t[level..]);
                end(&mut para, &mut out);
            }
            continue;
        }
        if skip.is_some() {
            continue;
        }
        let row = t.starts_with('|');
        // 表格的分隔線
        if row && t.chars().all(|c| "|-: \t".contains(c)) {
            continue;
        }
        let item = t.starts_with(['-', '*', '+', '>']) && t[1..].starts_with(' ') || t.split_once(". ").is_some_and(|(n, _)| !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()));
        if t.is_empty() || row || item {
            end(&mut para, &mut out);
        }
        if row {
            para.push_str(&t.trim_matches('|').split('|').map(str::trim).filter(|c| !c.is_empty()).collect::<Vec<_>>().join("，"));
            end(&mut para, &mut out);
        } else if !t.is_empty() {
            if !para.is_empty() {
                para.push(' ');
            }
            para.push_str(t.trim_start_matches(['>', ' ']));
        }
    }
    end(&mut para, &mut out);
    out
}

/// 拿掉每一段 `open` … `close`
fn without(s: &str, open: &str, close: &str) -> String {
    let (mut out, mut rest) = (String::new(), s);
    while let Some((before, after)) = rest.split_once(open) {
        out.push_str(before);
        rest = after.split_once(close).map_or("", |(_, r)| r);
    }
    out + rest
}

/// 一段的標記拿掉：圖片不要、連結只留文字、粗體和程式碼的記號不要
fn plain(s: &str) -> String {
    let c: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < c.len() {
        let image = c[i] == '!' && c.get(i + 1) == Some(&'[');
        let at = if image { i + 1 } else { i };
        if c[at] == '['
            && let Some(close) = pair(&c, at, '[', ']')
        {
            let target = c.get(close + 1).and_then(|n| match n {
                '(' => pair(&c, close + 1, '(', ')'),
                '[' => pair(&c, close + 1, '[', ']'),
                _ => None,
            });
            if let Some(e) = target {
                if !image {
                    out.push_str(&plain(&c[at + 1..close].iter().collect::<String>()));
                }
                i = e + 1;
                continue;
            }
        }
        if !matches!(c[i], '`' | '*') {
            out.push(c[i]);
        }
        i += 1;
    }
    // 直接寫出來的網址
    out.replace("__", "").split(' ').filter(|w| !w.trim_start_matches(['<', '(']).starts_with("http")).collect::<Vec<_>>().join(" ")
}

/// 和 `c[at]` 成對的右括號在哪裡
fn pair(c: &[char], at: usize, open: char, close: char) -> Option<usize> {
    let mut depth = 0usize;
    for (i, x) in c.iter().enumerate().skip(at) {
        if *x == open {
            depth += 1;
        } else if *x == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
    }
    None
}

/// 這個來源的清單網址（不是這一類的來源是 None）
pub fn lists_of(src: &Source) -> Option<&'static [&'static str]> {
    LISTS.iter().find(|x| x.0 == src.key).map(|x| x.1)
}

#[cfg(test)]
mod tests {
    use super::super::{save_page, source};
    use super::*;

    #[test]
    fn a_readme_becomes_plain_text() {
        let md = "---\nlicense: mit\ntags: [a]\n---\n\
            <p align=\"center\">\n  <img src=\"x.png\">\n</p>\n\n\
            # My **Model**\n[![Build](https://a/b.svg)](https://a/b) ![logo](l.png)\n\n\
            A small model that\npredicts `prices` ([paper](https://arxiv.org/abs/1)). See https://example.com now.\n\n\
            <!-- hidden\nnote -->\n## Installation\n\n```bash\npip install x\n```\nRun it.\n### From source\nmake\n\n\
            ## Results\n- first *point*\n- second point\n\n| Model | Error |\n|---|:--:|\n| ours | 0.1 |\n\n```python\nprint(1)\n```\nDone.\n\n## License\nMIT\n";
        assert_eq!(markdown(md), [
            "My Model",
            "A small model that predicts prices (paper). See now.",
            "Results",
            "- first point",
            "- second point",
            "Model，Error",
            "ours，0.1",
            "Done.",
        ]);
        assert!(markdown("只有 [壞掉的連結](沒有結尾").join("").contains("壞掉的連結"));
        assert!(markdown("```\n沒有結尾的程式碼").is_empty());
    }

    #[test]
    fn reads_the_lists_and_takes_turns() {
        let repos = br#"{"total_count": 3, "items": [
            {"full_name": "lab/evolve", "default_branch": "main", "description": "Self-improving agents", "stargazers_count": 25812, "language": "Python",
             "license": {"spdx_id": "Apache-2.0"}, "pushed_at": "2026-12-23T14:19:52Z", "topics": ["automl", "llm"]},
            {"full_name": "../etc", "default_branch": "main"},
            {"full_name": "lab/two", "default_branch": "dev/x", "description": null, "stargazers_count": 12, "language": null, "license": null, "pushed_at": "2026-12-01T00:00:01Z", "topics": []}]}"#;
        let r = cards(repos).unwrap();
        assert_eq!(r.len(), 2, "名稱奇怪的不要：{r:?}");
        assert_eq!((r[0].page.as_str(), r[0].readme.as_str()), ("https://github.com/lab/evolve", "https://raw.githubusercontent.com/lab/evolve/main/README.md"));
        assert_eq!(r[0].facts, "GitHub 專案：25,812 顆星，程式語言 Python，授權 Apache-2.0");
        assert_eq!(r[1].facts, "GitHub 專案：12 顆星");
        let models = br#"[{"id": "org/ts-small", "likes": 26, "downloads": 1380910, "pipeline_tag": "time-series-forecasting", "createdAt": "2026-08-24T22:05:51.000Z",
            "tags": ["time-series", "license:mit", "region:us"], "private": false}, {"id": "org/locked", "gated": "manual"}]"#;
        let m = cards(models).unwrap();
        assert_eq!(m.len(), 1);
        assert_eq!((m[0].facts.as_str(), m[0].tags.as_slice()), ("Hugging Face 模型：最近一個月下載 1,380,910 次、26 個讚，授權 mit", ["time-series".to_string()].as_slice()));
        assert!(cards(b"<html>403</html>").is_err() && cards(br#"{"message": "rate limit"}"#).is_err());

        // 每份清單輪流；看過的不再抓
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(super::super::SCHEMA).unwrap();
        let lists = [r.clone(), m.clone()];
        let names = |v: Vec<Card>| v.into_iter().map(|c| c.name).collect::<Vec<_>>();
        assert_eq!(names(cards_due(&con, &lists).unwrap()), ["lab/evolve", "org/ts-small", "lab/two"]);
        save_page(&con, source("github").unwrap(), &r[0].page, "2026-12-24 22:30", None).unwrap();
        assert_eq!(names(cards_due(&con, &lists).unwrap()), ["org/ts-small", "lab/two"]);

        let it = card_item(&m[0], format!("# TS small\n\n{}", "It forecasts a time series with little memory. ".repeat(12)).as_bytes()).unwrap();
        assert_eq!(it.title, "org/ts-small：預測時間序列的模型");
        assert!(it.body.starts_with("Hugging Face 模型：最近一個月下載 1,380,910 次、26 個讚，授權 mit，2026-08-25。\nTS small\n"), "{}", it.body);
        assert_eq!(card_item(&r[0], b"# x\n\nSee the site."), None, "說明太短");
    }

    #[test]
    fn a_paper_is_the_same_on_both_sites() {
        let day = br#"[{"paper": {"id": "2612.10760", "title": "Agents that\n improve", "summary": "We let a model improve itself.", "ai_keywords": ["self-improvement"], "publishedAt": "2026-12-23T00:00:00.000Z"}},
            {"paper": {"id": "../x", "title": "bad"}}]"#;
        let v = papers(day).unwrap();
        assert_eq!(v.len(), 1);
        assert_eq!((v[0].title.as_str(), v[0].published.as_str(), v[0].link.as_str()), ("Agents that improve", "2026-12-23", "https://huggingface.co/papers/2612.10760"));
        assert_eq!(paper_id("http://arxiv.org/abs/2612.10760v2"), paper_id(&v[0].link));
        assert_eq!(paper_id("https://huggingface.co/blog/x"), None);
        let nep = |list: &str| format!("https://d.repec.org/n?u=RePEc:arx:papers:2612.10760&r=&r={list}");
        assert_eq!(paper_id(&nep("for")), Some("2612.10760"));
        assert!(same_paper(&nep("for")).iter().any(|p| p.contains("arxiv.org/abs/2612.10760")));
        assert_eq!(same_paper("https://d.repec.org/n?u=RePEc:tin:wpaper:20260097&r=&r=for"), ["%u=RePEc:tin:wpaper:20260097&%"]);
        assert!(same_paper("https://example.com/a").is_empty());
    }
}

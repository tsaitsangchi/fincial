//! AI 對話答「有什麼優點、缺點」「怎麼改善」「可不可行」（使用者 2026-12-27「再列出所有核心ＡＩ與預測股票的所有優缺點，並安排所有改善計畫」）。
//! 答案就是 docs/SHORTCOMINGS.md 那一份（編進程式裡），不另外寫一份，兩邊才不會說得不一樣：
//! 每一大段第一句是回答的第一句，下面的表一列一列照抄。

use super::*;

const DOC: &str = include_str!("../../../../docs/SHORTCOMINGS.md");

/// 一張表：小標題、每一欄叫什麼、每一列
struct Table {
    title: String,
    cols: Vec<String>,
    rows: Vec<Vec<String>>,
}

/// 文件裡的一大段（`## 名稱`）：第一句話和底下的表
struct Part {
    head: String,
    tables: Vec<Table>,
}

/// 去掉粗體、連結和程式碼的記號
fn plain(s: &str) -> String {
    let mut out = String::new();
    let mut rest = s.trim();
    while let Some((before, after)) = rest.split_once('[') {
        let Some((text, tail)) = after.split_once("](").and_then(|(t, u)| Some((t, u.split_once(')')?.1))) else { break };
        out.push_str(before);
        out.push_str(text);
        rest = tail;
    }
    out.push_str(rest);
    out.replace("**", "").replace('`', "")
}

fn part(name: &str) -> Part {
    let mut p = Part { head: String::new(), tables: Vec::new() };
    let mut title = String::new();
    let mut lines = DOC.lines().skip_while(|l| l.strip_prefix("## ") != Some(name)).skip(1).take_while(|l| !l.starts_with("## ")).peekable();
    let cells = |l: &str| -> Vec<String> { l.trim().trim_matches('|').split('|').map(plain).collect() };
    while let Some(l) = lines.next() {
        if let Some(t) = l.strip_prefix("### ") {
            title = plain(t);
        } else if l.starts_with('|') {
            // 第一列是欄位名稱，第二列是分隔線
            if lines.next_if(|n| n.starts_with("|--")).is_some() {
                p.tables.push(Table { title: std::mem::take(&mut title), cols: cells(l), rows: Vec::new() });
            } else if let Some(t) = p.tables.last_mut() {
                t.rows.push(cells(l));
            }
        } else if p.tables.is_empty() && !l.trim().is_empty() {
            p.head += &plain(l);
        }
    }
    p
}

/// 一列：第一欄當名稱；第二欄直接寫，後面的欄位前面加上欄位名稱
fn told(t: &Table, few: usize) -> Section {
    t.rows.iter().take(few).fold(Section::new(t.title.clone()), |s, r| {
        let rest: Vec<String> = r.iter().enumerate().skip(2).map(|(k, v)| format!("{}：{v}", t.cols[k])).collect();
        let end = if r[1].ends_with(['。', '？']) { "" } else { "。" };
        s.fact(r[0].clone(), if rest.is_empty() { r[1].clone() } else { format!("{}{end}{}", r[1], rest.join("；")) }, "")
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Which {
    Both,
    Good,
    Weak,
    Plan,
    Works,
}

/// 「可行性」「優點」「缺點」「改善計畫」
pub(super) fn review(w: Which) -> BrainReply {
    const ALL: usize = 99;
    // 每張表只列前幾項的，標題說清楚還有
    let first = |name: &str, few: usize| {
        let p = part(name);
        let n: usize = p.tables.iter().map(|t| t.rows.len()).sum();
        let shown: usize = p.tables.iter().map(|t| t.rows.len().min(few)).sum();
        p.tables.iter().filter(|t| !t.rows.is_empty()).fold(Section::new(format!("{name}（{n} 項裡先列 {shown} 項）")), |s, t| told(t, few).facts.into_iter().fold(s, |s, f| s.fact(f.label, f.value, "")))
    };
    let whole = |name: &str, ask: &[&str]| {
        let p = part(name);
        p.tables.iter().fold(BrainReply::new("about", p.head.clone()), |r, t| r.section(told(t, ALL))).suggest(ask)
    };
    let mut r = match w {
        Which::Works => whole("可行性", &["系統有什麼優點", "系統有什麼缺點", "改善計畫"]),
        Which::Good => whole("優點", &["系統有什麼缺點", "照名單做可行嗎", "改善計畫"]),
        Which::Weak => whole("缺點", &["改善計畫", "系統有什麼優點", "照名單做可行嗎"]),
        Which::Plan => whole("改善計畫", &["系統有什麼缺點", "照名單做可行嗎", "核心 AI 第幾代"]),
        Which::Both => BrainReply::new("about", format!("優點：{}缺點：{}", part("優點").head, part("缺點").head.trim_start_matches("最大的缺點：")))
            .section(first("優點", 3))
            .section(first("缺點", 3))
            .suggest(&["系統有什麼優點", "系統有什麼缺點", "改善計畫", "照名單做可行嗎"]),
    };
    r.note = Some(crate::plan::NOTE.into());
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_document_is_read_whole() {
        for (name, tables, rows) in [("可行性", 1, 6), ("優點", 3, 15), ("缺點", 4, 18), ("改善計畫", 6, 25)] {
            let p = part(name);
            assert!(p.head.ends_with('。') && p.head.chars().count() < 90, "{name}：{}", p.head);
            assert_eq!(p.tables.len(), tables, "{name}");
            assert!(p.tables.iter().map(|t| t.rows.len()).sum::<usize>() >= rows, "{name}");
            for t in &p.tables {
                assert!(!t.rows.is_empty() && t.rows.iter().all(|r| r.len() == t.cols.len() && r.iter().all(|c| !c.is_empty())), "{name} {}：每一列的格數一樣、沒有空的", t.title);
                assert!(t.rows.iter().flatten().all(|c| !c.contains("**") && !c.contains("](") && !c.contains('`')), "{name} {}：記號要拿掉", t.title);
            }
        }
        assert!(part("沒有這一段").tables.is_empty());
    }

    #[test]
    fn marks_are_removed() {
        assert_eq!(plain(" **買**（[說明](a.md) 和 `b`）[x "), "買（說明 和 b）[x");
    }

    #[test]
    fn answers_come_from_the_document() {
        let r = review(Which::Plan);
        assert!(r.headline.starts_with("能自動的每晚自己做"), "{}", r.headline);
        let night = &r.sections[1].facts[0];
        assert!(night.label == "每晚" && night.value.contains("。有用的機會：") && night.value.contains("；怎樣算成功："), "{}", night.value);
        let r = review(Which::Weak);
        assert!(r.sections[0].facts[0].value.contains("怎麼改："));
        // 兩個一起問：各列幾項，說清楚還有
        let r = review(Which::Both);
        assert!(r.headline.starts_with("優點：最可靠的是") && r.headline.contains("缺點：大盤往哪邊走"), "{}", r.headline);
        assert_eq!(r.sections.len(), 2);
        // 每一張表先列三項
        assert!(r.sections[0].title.contains("項裡先列 9 項") && r.sections[1].facts.len() == 12, "{}、{} 項", r.sections[0].title, r.sections[1].facts.len());
    }
}

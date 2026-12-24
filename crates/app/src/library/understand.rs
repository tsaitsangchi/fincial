//! 理解一本書（不用 AI 模型，每一步都可以檢查；docs/preregistration/reading_loop.md 第 2 節）：
//! 重點詞、名詞解釋、中外文對照、規則句（變成可以檢驗的條件）、重點句。

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use super::text::{Kind, clip, fold, fold_str, is_dense, is_en_stop, kind, sentences};

/// 中日韓的詞開頭或結尾是這些字的不算重點詞（虛字、代名詞、常見動詞）
const STOP_EDGE: &str = "的了是在和與及或也都就而但並這那其之為以於從被把給讓向對一不有個我你他她它們會可能要說到來去上下中大小時後前很更最再又還只才所如若因此些每各該等著過嗎呢吧啊已將得地自己什麼怎樣沒無多少即則且";

/// 英文詞組中間可以有的小字（「margin of safety」「return on equity」）
const JOINERS: &[&str] = &["of", "on", "to", "for", "and", "in"];

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Term {
    pub term: String,
    pub count: usize,
}

#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Definition {
    /// 名詞（比對用的寫法：繁體、小寫）
    pub term: String,
    /// 書裡的那一句（最多約 200 字）
    pub text: String,
    pub passage: usize,
}

// ---------------------------------------------------------------- 重點詞

fn edge_ok(s: &[char]) -> bool {
    match (s.first(), s.last()) {
        (Some(a), Some(b)) => !STOP_EDGE.contains(*a) && !STOP_EDGE.contains(*b),
        _ => false,
    }
}

/// 一本書裡每個候選詞出現幾次（比對用的寫法）：中文 2–4 個字、日文片假名 3 個字以上、韓文一個詞、拼音文字 1–4 個字。
pub fn candidate_counts(passages: &[String]) -> HashMap<String, usize> {
    let mut counts: HashMap<String, usize> = HashMap::new();
    for p in passages {
        let f: Vec<char> = fold_str(p).chars().collect();
        let mut i = 0;
        while i < f.len() {
            let k = kind(f[i]);
            let mut j = i;
            while j < f.len() && kind(f[j]) == k {
                j += 1;
            }
            let run = &f[i..j];
            match k {
                Kind::Han => {
                    for a in 0..run.len() {
                        for n in 2..=4 {
                            if a + n <= run.len() && edge_ok(&run[a..a + n]) {
                                *counts.entry(run[a..a + n].iter().collect()).or_default() += 1;
                            }
                        }
                    }
                }
                Kind::Kana if run.len() >= 3 => *counts.entry(run.iter().collect()).or_default() += 1,
                Kind::Hangul if run.len() >= 2 => *counts.entry(run.iter().collect()).or_default() += 1,
                _ => {}
            }
            i = j.max(i + 1);
        }
        // 拼音文字：連續的非虛詞 1–4 個（中間可以有一個 of、on 這類小字）
        for s in sentences(p) {
            let words: Vec<String> = s
                .split(|c: char| !(c.is_alphanumeric() || c == '-' || c == '/' || c == '\'') || is_dense(c))
                .map(|w| fold_str(w.trim_matches(|c| c == '-' || c == '/' || c == '\'')))
                .collect();
            let mut run: Vec<&str> = Vec::new();
            let flush = |run: &mut Vec<&str>, counts: &mut HashMap<String, usize>| {
                for a in 0..run.len() {
                    for n in 1..=4 {
                        if a + n > run.len() {
                            break;
                        }
                        let g = &run[a..a + n];
                        let joiners = g.iter().filter(|w| JOINERS.contains(w)).count();
                        let edge = JOINERS.contains(&g[0]) || JOINERS.contains(&g[n - 1]);
                        if !edge && joiners <= 1 && (n > 1 || g[0].chars().count() >= 3) {
                            *counts.entry(g.join(" ")).or_default() += 1;
                        }
                    }
                }
                run.clear();
            };
            for w in &words {
                let letters = w.chars().filter(|c| c.is_alphabetic()).count();
                if JOINERS.contains(&w.as_str()) && !run.is_empty() {
                    run.push(w);
                } else if letters >= 2 && !is_en_stop(w) && !w.chars().any(is_dense) {
                    run.push(w);
                } else {
                    flush(&mut run, &mut counts);
                }
            }
            flush(&mut run, &mut counts);
        }
    }
    counts.retain(|t, n| *n >= 3 && !t.chars().all(|c| c.is_ascii_digit() || c == ' '));
    counts
}

/// 留下出現最多的 `n` 個候選詞（存在書的檔案裡，算各書之間的「其他書有多少本也有這個詞」用）
pub fn top_counts(counts: &HashMap<String, usize>, n: usize) -> Vec<Term> {
    let mut v: Vec<Term> = counts.iter().map(|(t, c)| Term { term: t.clone(), count: *c }).collect();
    v.sort_by(|a, b| b.count.cmp(&a.count).then(a.term.cmp(&b.term)));
    v.truncate(n);
    v
}

/// 重點詞：這本書裡常出現、其他書比較少出現的詞；被更長的詞包住、次數差不多的短詞去掉。
/// `df`：每個詞在幾本書裡（包含這本）；`n_books`：書庫幾本書。
pub fn top_terms(counts: &[Term], df: &HashMap<String, usize>, n_books: usize, n: usize) -> Vec<Term> {
    let dict = seed_words();
    let score = |t: &Term| {
        let chars = t.term.chars().count();
        let dense = t.term.chars().any(is_dense);
        let len_w = if dense {
            match chars {
                2 => 1.0,
                3 => 1.3,
                _ => 1.5,
            }
        } else {
            1.0 + 0.4 * (t.term.split(' ').count() as f64 - 1.0)
        };
        let d = df.get(&t.term).copied().unwrap_or(1) as f64;
        let idf = ((n_books as f64 + 1.0) / (d + 0.5)).ln().max(0.15);
        let boost = if dict.contains(&t.term) { 2.0 } else { 1.0 };
        (t.count as f64).powf(0.8) * idf * len_w * boost
    };
    let mut v: Vec<(f64, &Term)> = counts
        .iter()
        .filter(|t| !(t.term.chars().any(is_dense) && t.term.chars().count() == 2 && t.count < 5))
        .map(|t| (score(t), t))
        .collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.term.cmp(&b.1.term)));
    let by: HashMap<&str, usize> = counts.iter().map(|t| (t.term.as_str(), t.count)).collect();
    let mut out: Vec<Term> = Vec::new();
    for (_, t) in v {
        // 被已經選到的更長的詞包住、而且次數差不多：是那個詞的一部分，不另外列
        let inside = out.iter().any(|o| o.term.len() > t.term.len() && o.term.contains(&t.term) && o.count * 10 >= t.count * 7);
        // 比已經選到的詞多一兩個字、次數差不多：多出來的字多半是虛字
        let longer = out
            .iter()
            .any(|o| t.term.len() > o.term.len() && t.term.contains(&o.term) && by.get(o.term.as_str()).is_some_and(|c| *c * 10 <= t.count * 13));
        if inside || longer {
            continue;
        }
        out.push(t.clone());
        if out.len() == n {
            break;
        }
    }
    out
}

// ---------------------------------------------------------------- 名詞解釋

/// 名詞在前面的說法（比對用的寫法）
const ZH_MARKERS: &[&str] = &["是指", "指的是", "的意思是", "意思是", "就是指", "定義為", "即是", "就是", "是一種", "是一個", "とは"];
const EN_MARKERS: &[&str] = &[" is defined as ", " refers to ", " is known as ", " means ", " is the ", " is a ", " is an "];
const EN_NOT_TERM: &[&str] = &["this", "that", "it", "there", "he", "she", "they", "which", "what", "who", "here", "these", "those", "one", "each", "such", "we", "i", "you"];

fn trim_term(s: &str) -> String {
    let mut t = s.trim();
    for p in ["所謂", "「", "『", "“", "\"", "《"] {
        t = t.trim_start_matches(p).trim();
    }
    // 括號裡的英文別名去掉：「本益比（PER）」→「本益比」
    if let Some(i) = t.find(['（', '(']) {
        t = &t[..i];
    }
    for p in ["」", "』", "”", "\"", "》", "，", ",", " "] {
        t = t.trim_end_matches(p).trim();
    }
    // 「因此，本益比」→「本益比」
    if let Some(i) = t.rfind(['，', ',', '。', '；', ';', '：', ':']) {
        t = t[i..].trim_start_matches(['，', ',', '。', '；', ';', '：', ':']).trim();
    }
    t.to_string()
}

fn good_term(t: &str, counts: &HashMap<String, usize>) -> bool {
    let n = t.chars().count();
    let dense = t.chars().any(is_dense);
    let words = t.split_whitespace().count();
    let shape = if dense { (2..=12).contains(&n) && t.chars().all(|c| is_dense(c) || c.is_alphanumeric()) } else { (1..=4).contains(&words) && n >= 2 };
    shape && (counts.get(t).copied().unwrap_or(0) >= 3 || seed_words().contains(t))
}

/// 名詞解釋：「X 是指…」「所謂 X…」「X is defined as…」，X 要在書裡出現 3 次以上（或是內建的投資名詞）。每個名詞最多 3 則，全書最多 300 則。
pub fn definitions(passages: &[String], counts: &HashMap<String, usize>) -> Vec<Definition> {
    let mut out: Vec<Definition> = Vec::new();
    let mut per: HashMap<String, usize> = HashMap::new();
    for (pi, p) in passages.iter().enumerate() {
        for s in sentences(p) {
            let n = s.chars().count();
            if !(8..=240).contains(&n) {
                continue;
            }
            let f = fold_str(&s);
            let mut term = None;
            if let Some(rest) = f.strip_prefix("所謂") {
                let end = rest.find(['，', ',', '是', '就', '指', '（', '(']).unwrap_or(rest.len());
                term = Some(trim_term(&rest[..end]));
            }
            if term.as_deref().is_none_or(|t| !good_term(t, counts)) {
                term = ZH_MARKERS.iter().filter_map(|m| f.find(m).map(|i| trim_term(&f[..i]))).find(|t| good_term(t, counts));
            }
            if term.is_none() {
                let lower = format!(" {f}");
                term = EN_MARKERS.iter().filter_map(|m| lower.find(m).map(|i| lower[..i].trim().to_string())).find_map(|t| {
                    let words: Vec<&str> = t.split_whitespace().skip_while(|w| ["the", "a", "an"].contains(w)).collect();
                    let t = words.join(" ");
                    let first = words.first().copied().unwrap_or("");
                    (!EN_NOT_TERM.contains(&first) && good_term(&t, counts)).then_some(t)
                });
            }
            if let Some(t) = term {
                let c = per.entry(t.clone()).or_default();
                if *c < 3 {
                    *c += 1;
                    out.push(Definition { term: t, text: clip(&s, 200), passage: pi });
                }
            }
            if out.len() >= 300 {
                return out;
            }
        }
    }
    out
}

// ---------------------------------------------------------------- 中外文對照

/// 內建的投資名詞對照（比對用的寫法在載入時換）；同一組是同一個意思。
const SEED: &[&[&str]] = &[
    &["本益比", "市盈率", "per", "p/e", "pe ratio", "p/e ratio", "price-earnings ratio", "price earnings ratio", "price to earnings", "株価収益率", "주가수익비율"],
    &["股價淨值比", "市淨率", "淨值比", "pbr", "p/b", "pb ratio", "p/b ratio", "price-to-book", "price to book", "price/book", "株価純資産倍率", "주가순자산비율"],
    &["殖利率", "股息殖利率", "股息率", "現金殖利率", "dividend yield", "配当利回り", "배당수익률"],
    &["營收", "營業收入", "revenue", "売上高", "매출"],
    &["每股盈餘", "每股收益", "eps", "earnings per share"],
    &["股東權益報酬率", "淨值報酬率", "淨資產收益率", "roe", "return on equity", "自己資本利益率"],
    &["資產報酬率", "總資產收益率", "roa", "return on assets"],
    &["毛利率", "gross margin", "売上総利益率"],
    &["營業利益率", "營益率", "營業利潤率", "operating margin"],
    &["負債比", "負債比率", "資產負債率", "debt ratio"],
    &["自由現金流", "free cash flow", "fcf"],
    &["現金流", "現金流量", "cash flow", "キャッシュフロー"],
    &["安全邊際", "margin of safety"],
    &["價值投資", "value investing", "バリュー投資"],
    &["成長股", "growth stock", "グロース株"],
    &["動能", "動量", "momentum", "モメンタム"],
    &["均線", "移動平均線", "moving average", "移動平均"],
    &["停損", "止損", "stop loss", "stop-loss", "損切り"],
    &["部位", "倉位", "持倉", "position sizing"],
    &["波動", "波動率", "volatility", "ボラティリティ"],
    &["分散投資", "diversification"],
    &["資產配置", "asset allocation", "資産配分"],
    &["再平衡", "rebalancing", "リバランス"],
    &["複利", "compound interest", "compounding"],
    &["指數基金", "index fund", "インデックスファンド"],
    &["護城河", "moat", "economic moat"],
    &["市場先生", "mr. market", "mr market"],
    &["槓桿", "杠杆", "leverage", "レバレッジ"],
    &["融資", "margin trading", "信用取引"],
    &["放空", "賣空", "做空", "short selling", "空売り"],
    &["期貨", "futures", "先物"],
    &["選擇權", "期權", "options", "オプション"],
    &["債券", "bond", "bonds"],
    &["利率", "interest rate", "金利"],
    &["通膨", "通脹", "inflation", "インフレ"],
    &["股利", "股息", "dividend", "配当"],
    &["風險", "risk", "リスク"],
    &["報酬", "回報", "return", "リターン"],
    &["夏普值", "夏普比率", "sharpe ratio"],
    &["回撤", "最大回落", "drawdown", "max drawdown"],
    &["牛市", "多頭市場", "bull market"],
    &["熊市", "空頭市場", "bear market"],
    &["泡沫", "bubble", "バブル"],
    &["內在價值", "intrinsic value"],
    &["現金流折現", "discounted cash flow", "dcf"],
    &["資本支出", "capex", "capital expenditure"],
    &["營業現金流", "operating cash flow"],
    &["應計項目", "accruals"],
    &["外資", "foreign investors", "外国人投資家"],
    &["月營收", "monthly revenue", "monthly sales"],
    &["趨勢", "trend", "トレンド"],
    &["技術分析", "technical analysis", "テクニカル分析"],
    &["基本面", "基本分析", "fundamental analysis", "ファンダメンタルズ"],
    &["指數", "index"],
    &["基金", "fund", "ファンド"],
    &["股票", "stock", "stocks", "equity", "株式", "주식"],
];

/// 內建對照的每一組（比對用的寫法）
pub fn seed_groups() -> &'static [Vec<String>] {
    static G: LazyLock<Vec<Vec<String>>> = LazyLock::new(|| SEED.iter().map(|g| g.iter().map(|w| fold_str(w)).collect()).collect());
    &G
}

fn seed_words() -> &'static HashSet<String> {
    static W: LazyLock<HashSet<String>> = LazyLock::new(|| seed_groups().iter().flatten().cloned().collect());
    &W
}

/// 外文名詞（比對用的寫法）：5 個詞、40 個字以內，不是縮寫註記
pub(crate) fn latin_term(s: &str) -> Option<String> {
    let t = s.trim().trim_matches(|c: char| !c.is_alphanumeric());
    let words: Vec<&str> = t.split_whitespace().collect();
    let letters = t.chars().filter(|c| c.is_alphabetic()).count();
    let ok = (1..=5).contains(&words.len())
        && letters >= 2
        && t.chars().count() <= 40
        && !t.chars().any(is_dense)
        && t.chars().all(|c| c.is_alphanumeric() || " -/.&'".contains(c))
        && !t.chars().next().is_some_and(|c| c.is_ascii_digit())
        && !["e.g", "i.e", "etc", "see", "fig", "p", "pp", "ibid", "ed"].contains(&t.to_lowercase().as_str());
    ok.then(|| fold_str(t))
}

/// 書裡的中外文對照：「本益比（PER）」「Price-to-Book（股價淨值比）」。中文那一邊的詞在哪裡開始，
/// 照書裡出現 2 次以上的候選詞或內建名詞挑最長的（2–8 個字）。回傳（中文, 外文），都是比對用的寫法。
pub fn aliases(passages: &[String], counts: &HashMap<String, usize>) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    let known = |t: &str| counts.get(t).copied().unwrap_or(0) >= 2 || seed_words().contains(t);
    for p in passages {
        let chars: Vec<char> = p.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] != '（' && chars[i] != '(' {
                i += 1;
                continue;
            }
            let close = chars[i + 1..].iter().take(60).position(|c| *c == '）' || *c == ')').map(|k| i + 1 + k);
            let Some(close) = close else {
                i += 1;
                continue;
            };
            let inside: String = chars[i + 1..close].iter().collect();
            // 前面是中文：往前找最長、認得的詞
            let mut a = i;
            while a > 0 && kind(chars[a - 1]) == Kind::Han && i - a < 8 {
                a -= 1;
            }
            let before_han: Vec<char> = chars[a..i].iter().map(|c| fold(*c)).collect();
            let zh = (2..=before_han.len()).rev().map(|n| before_han[before_han.len() - n..].iter().collect::<String>()).find(|t| known(t));
            if let Some(zh) = zh {
                for part in inside.split(['，', ',', '、', ';', '；']) {
                    if let Some(lat) = latin_term(part) {
                        out.push((zh.clone(), lat));
                    }
                }
            } else {
                // 前面是外文、括號裡是中文
                let inside_f: String = inside.trim().chars().map(fold).collect();
                let han_inside = (2..=8).contains(&inside_f.chars().count()) && inside_f.chars().all(|c| kind(c) == Kind::Han);
                if han_inside {
                    let before: String = chars[i.saturating_sub(60)..i].iter().collect();
                    let words: Vec<&str> = before.split_whitespace().collect();
                    let tail: Vec<&str> = words.iter().rev().take(4).rev().copied().collect();
                    let tail: Vec<&str> = tail.into_iter().skip_while(|w| is_en_stop(&w.to_lowercase())).collect();
                    if let Some(lat) = latin_term(&tail.join(" ")) {
                        out.push((inside_f, lat));
                    }
                }
            }
            i = close + 1;
        }
    }
    out.sort();
    out.dedup();
    out
}

// ---------------------------------------------------------------- 規則句

/// 指標的單位：書裡寫的數字怎麼換成面板的數字
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// 本益比、股價淨值比：書裡寫「倍」，面板存倒數（ep、bp）
    Inverse,
    /// 書裡寫 %，面板存小數（ROE 0.21）
    Percent,
    /// 書裡寫 %，面板也存 %（殖利率 3.8、外資持股 27）
    Points,
    /// 沒有單位（RSI、K 值、Beta）
    Plain,
    /// 股價在均線之上或之下（面板存離均線多遠）
    MaGap,
    /// 接近一年新高（面板存離一年最高點多遠）
    NearHigh,
}

pub struct Metric {
    pub key: &'static str,
    pub name: &'static str,
    /// 書裡的說法（比對用的寫法在用的時候換）
    pub words: &'static [&'static str],
    pub col: &'static str,
    pub unit: Unit,
    /// 書裡的數字合理的範圍（書裡的單位）
    pub lo: f64,
    pub hi: f64,
    pub suffix: &'static str,
}

pub const METRICS: &[Metric] = &[
    Metric { key: "per", name: "本益比", words: &["本益比", "市盈率", "per", "p/e", "pe ratio", "p/e ratio", "price-earnings", "price earnings", "price to earnings", "price/earnings", "earnings multiple", "株価収益率", "주가수익비율"], col: "ep", unit: Unit::Inverse, lo: 1.0, hi: 200.0, suffix: " 倍" },
    Metric { key: "pbr", name: "股價淨值比", words: &["股價淨值比", "市淨率", "淨值比", "pbr", "p/b", "pb ratio", "p/b ratio", "price-to-book", "price to book", "price/book", "株価純資産倍率", "주가순자산비율"], col: "bp", unit: Unit::Inverse, lo: 0.1, hi: 30.0, suffix: " 倍" },
    Metric { key: "dy", name: "殖利率", words: &["殖利率", "股息殖利率", "股息率", "股利率", "現金殖利率", "dividend yield", "配当利回り", "배당수익률"], col: "dividend_yield", unit: Unit::Points, lo: 0.1, hi: 30.0, suffix: "%" },
    Metric { key: "rev", name: "營收年增率", words: &["營收年增", "營收成長", "營收年成長", "營業收入成長", "營收增長", "revenue growth", "sales growth", "売上高成長", "매출성장"], col: "rev_yoy", unit: Unit::Percent, lo: -100.0, hi: 1000.0, suffix: "%" },
    Metric { key: "eps", name: "EPS 年增率", words: &["eps成長", "eps 成長", "eps年增", "每股盈餘成長", "盈餘成長", "獲利成長", "利潤增長", "earnings growth", "eps growth", "利益成長"], col: "eps_yoy", unit: Unit::Percent, lo: -100.0, hi: 1000.0, suffix: "%" },
    Metric { key: "roe", name: "ROE", words: &["股東權益報酬率", "淨值報酬率", "淨資產收益率", "roe", "return on equity", "自己資本利益率"], col: "roe_ttm", unit: Unit::Percent, lo: -50.0, hi: 100.0, suffix: "%" },
    Metric { key: "roa", name: "ROA", words: &["資產報酬率", "總資產收益率", "roa", "return on assets"], col: "roa_ttm", unit: Unit::Percent, lo: -50.0, hi: 100.0, suffix: "%" },
    Metric { key: "gm", name: "毛利率", words: &["毛利率", "gross margin", "売上総利益率"], col: "gross_margin_ttm", unit: Unit::Percent, lo: 0.0, hi: 100.0, suffix: "%" },
    Metric { key: "om", name: "營業利益率", words: &["營業利益率", "營益率", "營業利潤率", "operating margin"], col: "op_margin_ttm", unit: Unit::Percent, lo: -100.0, hi: 100.0, suffix: "%" },
    Metric { key: "debt", name: "負債比", words: &["負債比率", "負債比", "資產負債率", "debt ratio", "debt-to-asset", "debt to asset"], col: "debt_ratio", unit: Unit::Percent, lo: 0.0, hi: 100.0, suffix: "%" },
    Metric { key: "foreign", name: "外資持股", words: &["外資持股", "外資持有", "foreign ownership", "外国人持株"], col: "foreign_ratio", unit: Unit::Points, lo: 0.0, hi: 100.0, suffix: "%" },
    Metric { key: "rsi", name: "RSI", words: &["rsi"], col: "ta_rsi_12", unit: Unit::Plain, lo: 0.0, hi: 100.0, suffix: "" },
    Metric { key: "k", name: "K 值", words: &["k值", "k 值", "kd值", "kd 值", "kd指標"], col: "ta_k_9", unit: Unit::Plain, lo: 0.0, hi: 100.0, suffix: "" },
    Metric { key: "ma20", name: "月線（20 日均線）", words: &["月線", "20日均線", "20 日均線", "20日線", "20日移動平均", "20-day moving average", "20 day moving average", "20-day ma", "20日平均線"], col: "gap_ma20", unit: Unit::MaGap, lo: 0.0, hi: 0.0, suffix: "" },
    Metric { key: "ma60", name: "季線（60 日均線）", words: &["季線", "60日均線", "60 日均線", "60日線", "60日移動平均", "60-day moving average", "60 day moving average", "60-day ma", "60日平均線"], col: "gap_ma60", unit: Unit::MaGap, lo: 0.0, hi: 0.0, suffix: "" },
    Metric { key: "high", name: "一年新高", words: &["創新高", "創一年新高", "52週新高", "52周新高", "一年新高", "歷史新高", "52-week high", "52 week high", "new high", "new highs", "年初来高値"], col: "high_250_gap", unit: Unit::NearHigh, lo: 0.0, hi: 0.0, suffix: "" },
    Metric { key: "mom", name: "過去一年漲幅", words: &["過去一年漲幅", "一年漲幅", "12個月報酬", "12-month return", "past year return", "momentum", "動能"], col: "mom_12_1", unit: Unit::Percent, lo: -100.0, hi: 1000.0, suffix: "%" },
    Metric { key: "vol", name: "波動", words: &["波動率", "波動", "volatility"], col: "vol_60", unit: Unit::Percent, lo: 0.0, hi: 300.0, suffix: "%" },
    Metric { key: "beta", name: "Beta", words: &["beta", "貝他", "貝塔", "β值"], col: "beta_60", unit: Unit::Plain, lo: -2.0, hi: 5.0, suffix: "" },
];

pub fn metric(key: &str) -> Option<&'static Metric> {
    METRICS.iter().find(|m| m.key == key)
}

/// 條件的比較方式
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Op {
    /// 低於 a
    Lt,
    /// 高於 a
    Gt,
    /// 介於 a、b
    Between,
    /// 最低的兩成（「低本益比」）
    Low,
    /// 最高的兩成（「高殖利率」）
    High,
    /// 在均線之上
    Above,
    /// 跌破均線
    Below,
    /// 接近一年新高（離最高點 2% 以內）
    NearHigh,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cond {
    pub metric: String,
    pub op: Op,
    /// 書裡的單位（倍、%）
    #[serde(default)]
    pub a: f64,
    #[serde(default)]
    pub b: f64,
}

/// 一條可以檢驗的規則：幾個條件都要符合；`avoid` 是「避開」（持有不符合的）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleSpec {
    pub conds: Vec<Cond>,
    pub avoid: bool,
}

fn num_text(x: f64) -> String {
    let s = format!("{x:.4}");
    s.trim_end_matches('0').trim_end_matches('.').to_string()
}

impl RuleSpec {
    /// 固定的寫法：同樣的條件只檢驗一次
    pub fn key(&self) -> String {
        let mut parts: Vec<String> = self
            .conds
            .iter()
            .map(|c| match c.op {
                Op::Lt => format!("{}<{}", c.metric, num_text(c.a)),
                Op::Gt => format!("{}>{}", c.metric, num_text(c.a)),
                Op::Between => format!("{}={}..{}", c.metric, num_text(c.a), num_text(c.b)),
                Op::Low => format!("{}:最低兩成", c.metric),
                Op::High => format!("{}:最高兩成", c.metric),
                Op::Above => format!("{}:之上", c.metric),
                Op::Below => format!("{}:之下", c.metric),
                Op::NearHigh => format!("{}:接近", c.metric),
            })
            .collect();
        parts.sort();
        format!("{}|{}", parts.join("&"), if self.avoid { "避開" } else { "做多" })
    }

    /// 人話
    pub fn describe(&self) -> String {
        let parts: Vec<String> = self
            .conds
            .iter()
            .map(|c| {
                let m = metric(&c.metric);
                let name = m.map_or(c.metric.as_str(), |m| m.name);
                let suf = m.map_or("", |m| m.suffix);
                match c.op {
                    Op::Lt => format!("{name}低於 {}{suf}", num_text(c.a)),
                    Op::Gt => format!("{name}高於 {}{suf}", num_text(c.a)),
                    Op::Between => format!("{name}介於 {}–{}{suf}", num_text(c.a), num_text(c.b)),
                    Op::Low => format!("{name}在 100 檔裡最低的兩成"),
                    Op::High => format!("{name}在 100 檔裡最高的兩成"),
                    Op::Above => format!("股價在{name}之上"),
                    Op::Below => format!("股價跌破{name}"),
                    Op::NearHigh => "股價接近一年新高（離最高點 2% 以內）".to_string(),
                }
            })
            .collect();
        let cond = parts.join("，而且");
        if self.avoid { format!("{cond}的股票避開（持有其他股票，每月換股）") } else { format!("{cond}的股票，每月換股、等權重持有") }
    }
}

/// 數字前面的「低於」「高於」
const PRE_LT: &[&str] =
    &["低於", "小於", "少於", "不到", "未滿", "不超過", "不高於", "不大於", "below", "under", "less than", "lower than", "at most", "no more than", "no higher than", "<", "≤", "<="];
const PRE_GT: &[&str] = &[
    "高於", "大於", "超過", "多於", "至少", "不低於", "不少於", "不小於", "above", "over", "greater than", "more than", "higher than", "at least", "exceeds", "exceed",
    "exceeding", "in excess of", ">", "≥", ">=",
];
/// 數字後面的「以下」「以上」
const TAIL_LT: &[&str] = &["以下", "以內", "之下", "or less", "or lower", "or below", "or under", "未滿", "まで"];
const TAIL_GT: &[&str] = &["以上", "之上", "or more", "or higher", "or above", "or greater", "超"];
const BETWEEN_PRE: &[&str] = &["介於", "在", "從", "between", "from"];
const ABOVE_WORDS: &[&str] = &["站上", "站穩", "之上", "上方", "突破", "上穿", "above", "cross above", "crosses above"];
const BELOW_WORDS: &[&str] = &["跌破", "之下", "下方", "下穿", "低於", "below", "under", "falls below", "cross below", "crosses below"];
const AVOID_WORDS: &[&str] = &[
    "賣出", "賣掉", "出場", "停損", "避開", "不要買", "不買", "減碼", "剔除", "排除", "放空", "sell", "exit", "avoid", "stay away", "don't buy", "do not buy", "short", "空売り",
    "売る",
];
const LONG_WORDS: &[&str] =
    &["買", "選", "挑", "持有", "布局", "投資", "篩選", "找", "buy", "purchase", "select", "pick", "invest", "hold", "screen", "choose", "look for", "購入", "買う"];
const SUBJECT_WORDS: &[&str] =
    &["股票", "公司", "個股", "企業", "股", "stocks", "stock", "companies", "company", "shares", "firms", "equities", "銘柄", "株式", "종목", "주식"];

/// 規則句：書裡的一句話和從這句找到的規則（一句可能有做多和避開兩條），或「看起來像規則、但系統沒有這項資料」的說明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RuleFound {
    pub text: String,
    pub passage: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spec: Option<RuleSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// `hay` 從 `at` 開始是不是 `w`；拼音文字的詞前後要是字的邊界
fn word_at(hay: &[char], at: usize, w: &[char]) -> bool {
    if w.is_empty() || at + w.len() > hay.len() || hay[at..at + w.len()] != *w {
        return false;
    }
    if w.iter().any(|c| c.is_ascii_alphabetic()) {
        let before = at.checked_sub(1).map(|i| hay[i]);
        let after = hay.get(at + w.len()).copied();
        let edge = |c: Option<char>| c.is_none_or(|c| !c.is_ascii_alphanumeric());
        return edge(before) && edge(after);
    }
    true
}

fn find_any(hay: &[char], from: usize, to: usize, words: &[Vec<char>]) -> Option<(usize, usize)> {
    let to = to.min(hay.len());
    (from..to).find_map(|i| words.iter().find(|w| word_at(hay, i, w)).map(|w| (i, i + w.len())))
}

fn chars_of(words: &[&str]) -> Vec<Vec<char>> {
    let mut v: Vec<Vec<char>> = words.iter().map(|w| fold_str(w).chars().collect()).collect();
    v.sort_by_key(|w| std::cmp::Reverse(w.len()));
    v
}

/// 中文數字（一到九十九、百）和阿拉伯數字；回傳（數字, 結束的位置）
fn number_at(s: &[char], at: usize) -> Option<(f64, usize)> {
    let mut i = at;
    let mut text = String::new();
    while i < s.len() && (s[i].is_ascii_digit() || (s[i] == '.' && s.get(i + 1).is_some_and(char::is_ascii_digit) && !text.is_empty())) {
        text.push(s[i]);
        i += 1;
    }
    if !text.is_empty() {
        return text.parse().ok().map(|v| (v, i));
    }
    const DIGITS: &str = "零一二三四五六七八九";
    let digit = |c: char| DIGITS.chars().position(|d| d == c).map(|p| p as f64).or(if c == '兩' { Some(2.0) } else { None });
    let (mut v, mut cur, mut any) = (0.0, 0.0, false);
    while i < s.len() {
        let c = s[i];
        if let Some(d) = digit(c) {
            cur = d;
            any = true;
        } else if c == '十' {
            v += if cur == 0.0 { 10.0 } else { cur * 10.0 };
            cur = 0.0;
            any = true;
        } else if c == '百' {
            v += if cur == 0.0 { 100.0 } else { cur * 100.0 };
            cur = 0.0;
            any = true;
        } else {
            break;
        }
        i += 1;
    }
    any.then_some((v + cur, i))
}

/// 句子裡的一個數字：位置、數值（「兩成」換成 20）、有沒有 % 或「倍」
#[derive(Debug, Clone, Copy, PartialEq)]
struct Num {
    start: usize,
    end: usize,
    v: f64,
    pct: bool,
    times: bool,
}

fn tail_at(s: &[char], at: usize, words: &[Vec<char>]) -> bool {
    let mut k = at;
    while k < s.len() && s[k] == ' ' {
        k += 1;
    }
    words.iter().any(|w| word_at(s, k, w))
}

static TAIL_LT_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(TAIL_LT));
static TAIL_GT_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(TAIL_GT));

fn num_at(s: &[char], i: usize) -> Option<Num> {
    let pct_prefix = s[i..].starts_with(&['百', '分', '之']);
    let j = if pct_prefix { i + 3 } else { i };
    let (v, end) = number_at(s, j)?;
    let arabic = s[j].is_ascii_digit();
    let mut k = end;
    while k < s.len() && s[k] == ' ' {
        k += 1;
    }
    let rest: String = s[k..(k + 6).min(s.len())].iter().collect();
    let (mut v, mut pct, mut times, mut uend) = (v, pct_prefix, false, end);
    if rest.starts_with(['%', '％']) {
        (pct, uend) = (true, k + 1);
    } else if rest.starts_with("percent") {
        (pct, uend) = (true, k + 7);
    } else if rest.starts_with("個百分點") {
        (pct, uend) = (true, k + 4);
    } else if rest.starts_with('倍') {
        (times, uend) = (true, k + 1);
    } else if rest.starts_with("times") {
        (times, uend) = (true, k + 5);
    } else if rest.starts_with('x') && !rest[1..].starts_with(|c: char| c.is_ascii_alphabetic()) {
        (times, uend) = (true, k + 1);
    } else if rest.starts_with('成') {
        (v, pct, uend) = (v * 10.0, true, k + 1);
    }
    // 中文數字要有單位或「以上」「以下」，「一定」「一般」不是數字
    if !arabic && !pct && !times && !tail_at(s, uend, &TAIL_LT_C) && !tail_at(s, uend, &TAIL_GT_C) {
        return None;
    }
    Some(Num { start: i, end: uend, v, pct, times })
}

/// `from` 到 `to` 之間第一個當門檻用的數字；日期、天數（「20 日」「2015 年」「52 週」）、「MA20」「第 3」這類跳過。
fn first_number(s: &[char], from: usize, to: usize) -> Option<Num> {
    let to = to.min(s.len());
    let mut i = from;
    while i < to {
        if let Some(n) = num_at(s, i) {
            let mut k = n.end;
            while k < s.len() && s[k] == ' ' {
                k += 1;
            }
            let unit: String = s[k..(k + 6).min(s.len())].iter().collect();
            let date_unit = unit.starts_with(['日', '年', '天', '月', '季', '週', '周', '檔', '張', '元'])
                || ["day", "days", "year", "years", "month", "months", "week", "weeks"].iter().any(|w| unit.starts_with(w));
            let is_year = (1900.0..=2100.0).contains(&n.v) && n.v.fract() == 0.0 && !n.pct;
            let glued = i > 0 && (s[i - 1].is_ascii_alphabetic() || s[i - 1] == '第' || s[i - 1] == '.');
            if !(date_unit || is_year || glued) {
                return Some(n);
            }
            i = n.end.max(i + 1);
            continue;
        }
        i += 1;
    }
    None
}

static METRIC_WORDS: LazyLock<Vec<(usize, Vec<char>)>> = LazyLock::new(|| {
    let mut v: Vec<(usize, Vec<char>)> = METRICS.iter().enumerate().flat_map(|(i, m)| m.words.iter().map(move |w| (i, fold_str(w).chars().collect()))).collect();
    v.sort_by_key(|(_, w)| std::cmp::Reverse(w.len()));
    v
});
static PRE_LT_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(PRE_LT));
static PRE_GT_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(PRE_GT));
static BETWEEN_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(BETWEEN_PRE));
static ABOVE_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(ABOVE_WORDS));
static BELOW_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(BELOW_WORDS));
static AVOID_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(AVOID_WORDS));
static LONG_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(LONG_WORDS));
static SUBJ_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(SUBJECT_WORDS));
static LOW_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(&["低", "便宜", "low", "cheap"]));
static HIGH_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(&["高", "high"]));
static PEAK_C: LazyLock<Vec<Vec<char>>> = LazyLock::new(|| chars_of(&["最高點"]));

/// 句子裡找到的指標：（開始, 結束, 第幾個指標）。英文句子裡的「per」多半是「每」（per share），不當本益比。
fn metrics_in(s: &[char]) -> Vec<(usize, usize, usize)> {
    let dense = s.iter().any(|c| is_dense(*c));
    let per: Vec<char> = "per".chars().collect();
    let mut found = Vec::new();
    let mut i = 0;
    while i < s.len() {
        if let Some((mi, w)) = METRIC_WORDS.iter().find(|(_, w)| word_at(s, i, w) && (dense || *w != per)) {
            found.push((i, i + w.len(), *mi));
            i += w.len();
        } else {
            i += 1;
        }
    }
    found
}

/// 一個指標的條件（看指標後面到下一個指標前的字）
fn cond_for(s: &[char], found: &[(usize, usize, usize)], k: usize) -> Option<Cond> {
    let (start, end, mi) = found[k];
    let m = &METRICS[mi];
    let dense = s.iter().any(|c| is_dense(*c));
    let next = found.get(k + 1).map_or(s.len(), |f| f.0);
    let mut win_end = (end + if dense { 18 } else { 45 }).min(next);
    let cond = |op, a, b| Some(Cond { metric: m.key.into(), op, a, b });
    match m.unit {
        Unit::MaGap => {
            // 一句裡有兩條均線（「月線在季線之上」）說的是均線之間，不是股價，不檢驗
            if found.iter().filter(|f| METRICS[f.2].unit == Unit::MaGap).count() > 1 {
                return None;
            }
            let pre = start.saturating_sub(if dense { 10 } else { 30 });
            if find_any(s, pre, win_end, &BELOW_C).is_some() {
                cond(Op::Below, 0.0, 0.0)
            } else if find_any(s, pre, win_end, &ABOVE_C).is_some() {
                cond(Op::Above, 0.0, 0.0)
            } else {
                None
            }
        }
        Unit::NearHigh => cond(Op::NearHigh, 0.0, 0.0),
        _ => {
            let (mut anchor, mut pos, mut saw) = (end, end, false);
            while let Some(n) = first_number(s, pos, win_end) {
                saw = true;
                let before = |ws: &[Vec<char>]| find_any(s, anchor, n.start, ws).is_some();
                let second = first_number(s, n.end, (n.end + 12).min(s.len())).filter(|b| {
                    let mid: String = s[n.end..b.start].iter().collect();
                    mid.contains(['到', '至', '~', '-', '–', '—', '和', '與', '跟']) || mid.contains(" and ") || mid.contains(" to ")
                });
                let op = match second {
                    Some(b) if before(&BETWEEN_C) => Some((Op::Between, b.v)),
                    _ if before(&PRE_LT_C) => Some((Op::Lt, 0.0)),
                    _ if before(&PRE_GT_C) => Some((Op::Gt, 0.0)),
                    _ if tail_at(s, n.end, &TAIL_LT_C) => Some((Op::Lt, 0.0)),
                    _ if tail_at(s, n.end, &TAIL_GT_C) => Some((Op::Gt, 0.0)),
                    _ => None,
                };
                if let Some((op, b)) = op {
                    let unit_ok = match m.unit {
                        Unit::Inverse => !n.pct,
                        Unit::Percent | Unit::Points => !n.times,
                        _ => !n.pct && !n.times,
                    };
                    let range_ok = n.v >= m.lo && n.v <= m.hi && (op != Op::Between || (b > n.v && b <= m.hi));
                    return if unit_ok && range_ok { cond(op, n.v, b) } else { None };
                }
                anchor = n.end;
                pos = n.end;
                // 這個數字沒有比較（例如「過去平均是 15 倍」）：往後多看一點，找同一個指標的下一個數字
                win_end = win_end.max((n.end + if dense { 12 } else { 30 }).min(next));
            }
            if saw {
                return None;
            }
            // 沒有數字：「低本益比」「殖利率高」「high dividend yield」
            let r = if dense { 3 } else { 12 };
            let near: Vec<char> = s[start.saturating_sub(r)..start].iter().chain(s[end..(end + r).min(s.len())].iter()).copied().collect();
            let near_has = |ws: &[Vec<char>]| find_any(&near, 0, near.len(), ws).is_some();
            match (near_has(&LOW_C), near_has(&HIGH_C) && !near_has(&PEAK_C)) {
                (true, false) => cond(Op::Low, 0.0, 0.0),
                (false, true) => cond(Op::High, 0.0, 0.0),
                _ => None,
            }
        }
    }
}

/// 從一句話找可以檢驗的規則（docs/preregistration/reading_loop.md 第 2 節）：每個條件看它所在的子句
/// （逗號、分號隔開）是「賣出、避開」還是「買進、選股」，做多和避開分成兩條；每條最多 3 個條件。
pub fn specs_in(sentence: &str) -> Vec<RuleSpec> {
    let s: Vec<char> = fold_str(sentence).chars().collect();
    let found = metrics_in(&s);
    if found.is_empty() {
        return Vec::new();
    }
    let has = |from: usize, to: usize, ws: &[Vec<char>]| find_any(&s, from, to, ws).is_some();
    let n = s.len();
    if !(has(0, n, &AVOID_C) || has(0, n, &LONG_C) || has(0, n, &SUBJ_C)) {
        return Vec::new();
    }
    let default_avoid = has(0, n, &AVOID_C) && !has(0, n, &LONG_C);
    let cuts: Vec<usize> = s.iter().enumerate().filter(|(_, c)| matches!(c, ',' | ';' | ':')).map(|(i, _)| i).collect();
    let clause = |at: usize| {
        let a = cuts.iter().rev().find(|c| **c < at).map_or(0, |c| c + 1);
        let b = cuts.iter().find(|c| **c >= at).copied().unwrap_or(n);
        (a, b)
    };
    let mut long: Vec<Cond> = Vec::new();
    let mut avoid: Vec<Cond> = Vec::new();
    for k in 0..found.len() {
        let Some(c) = cond_for(&s, &found, k) else { continue };
        if long.iter().chain(avoid.iter()).any(|x| x.metric == c.metric) {
            continue;
        }
        let (a, b) = clause(found[k].0);
        let side = if has(a, b, &AVOID_C) {
            true
        } else if has(a, b, &LONG_C) {
            false
        } else {
            default_avoid
        };
        let list = if side { &mut avoid } else { &mut long };
        if list.len() < 3 {
            list.push(c);
        }
    }
    let mut out = Vec::new();
    if !long.is_empty() {
        out.push(RuleSpec { conds: long, avoid: false });
    }
    if !avoid.is_empty() {
        out.push(RuleSpec { conds: avoid, avoid: true });
    }
    out
}

/// 看起來像選股規則（股票＋比較＋數字＋倍或 %），但沒有系統認得的指標
pub fn note_in(sentence: &str) -> Option<String> {
    let s: Vec<char> = fold_str(sentence).chars().collect();
    if !metrics_in(&s).is_empty() {
        return None;
    }
    let n = s.len();
    let cmp = [&*PRE_LT_C, &*PRE_GT_C, &*TAIL_LT_C, &*TAIL_GT_C].iter().any(|ws| find_any(&s, 0, n, ws).is_some());
    let t: String = s.iter().collect();
    let unit = t.contains('%') || t.contains('倍') || t.contains("percent") || t.contains("times");
    (find_any(&s, 0, n, &SUBJ_C).is_some() && cmp && unit && first_number(&s, 0, n).is_some()).then(|| "看起來像選股規則，但系統沒有這項資料，還不會檢驗".to_string())
}

/// 全書的規則句（最多 200 則）
pub fn rules(passages: &[String]) -> Vec<RuleFound> {
    let mut out = Vec::new();
    for (pi, p) in passages.iter().enumerate() {
        for s in sentences(p) {
            if s.chars().count() > 260 {
                continue;
            }
            let specs = specs_in(&s);
            if specs.is_empty() {
                if let Some(note) = note_in(&s) {
                    out.push(RuleFound { text: clip(&s, 200), passage: pi, spec: None, note: Some(note) });
                }
            }
            for spec in specs {
                out.push(RuleFound { text: clip(&s, 200), passage: pi, spec: Some(spec), note: None });
            }
            if out.len() >= 200 {
                return out;
            }
        }
    }
    out
}

// ---------------------------------------------------------------- 重點句

/// 每一章挑一句最有重點詞的句子（中日韓 12–90 字；拼音文字 6–40 個字），全書最多 `n` 句，照章節順序。
pub fn highlights(passages: &[String], chapter_of: &[usize], terms: &[Term], n: usize) -> Vec<(usize, String)> {
    let weights: Vec<(String, f64)> = terms.iter().enumerate().map(|(i, t)| (t.term.clone(), 1.0 / (1.0 + i as f64 / 10.0))).collect();
    let mut best: HashMap<usize, (f64, usize, String)> = HashMap::new();
    for (pi, p) in passages.iter().enumerate() {
        let ch = chapter_of.get(pi).copied().unwrap_or(0);
        for s in sentences(p) {
            let len = s.chars().count();
            let dense = s.chars().any(is_dense);
            let words = s.split_whitespace().count();
            let ok = if dense { (12..=90).contains(&len) } else { (6..=40).contains(&words) };
            if !ok {
                continue;
            }
            let f = fold_str(&s);
            let score: f64 = weights.iter().filter(|(t, _)| f.contains(t.as_str())).map(|(_, w)| w).sum::<f64>() / (len as f64).sqrt();
            if score > 0.0 && best.get(&ch).is_none_or(|b| score > b.0) {
                best.insert(ch, (score, pi, s.clone()));
            }
        }
    }
    let mut v: Vec<(usize, (f64, usize, String))> = best.into_iter().collect();
    v.sort_by(|a, b| b.1.0.total_cmp(&a.1.0).then(a.0.cmp(&b.0)));
    v.truncate(n);
    v.sort_by_key(|x| x.0);
    v.into_iter().map(|(_, (_, pi, s))| (pi, clip(&s, 90))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(s: &str) -> RuleSpec {
        specs_in(s).into_iter().next().unwrap_or_else(|| panic!("找不到規則：{s}"))
    }

    #[test]
    fn rules_in_chinese_english_japanese() {
        assert_eq!(spec("本益比低於15倍的股票長期報酬比較好。").key(), "per<15|做多");
        assert_eq!(spec("选择市盈率在十五倍以下、市净率低于1.5的公司").key(), "pbr<1.5&per<15|做多");
        assert_eq!(spec("Buy stocks with a P/E below 15 and dividend yield above 5%.").key(), "dy>5&per<15|做多");
        assert_eq!(spec("殖利率 5% 以上的股票").key(), "dy>5|做多");
        assert_eq!(spec("ROE 大於 15% 的公司").key(), "roe>15|做多");
        assert_eq!(spec("股價跌破季線就要賣出").key(), "ma60:之下|避開");
        assert_eq!(spec("站上20日均線的股票才買").key(), "ma20:之上|做多");
        assert_eq!(spec("買進低本益比的股票").key(), "per:最低兩成|做多");
        assert_eq!(spec("Pick companies with high return on equity.").key(), "roe:最高兩成|做多");
        assert_eq!(spec("負債比率介於 20% 到 40% 之間的企業").key(), "debt=20..40|做多");
        assert_eq!(spec("株価収益率が15倍以下の銘柄を買う").key(), "per<15|做多");
        assert_eq!(spec("創52週新高的股票值得買進").key(), "high:接近|做多");
        assert_eq!(spec("負債比低於五成的公司").key(), "debt<50|做多");
        assert_eq!(spec("本益比一定要低於十倍才買").key(), "per<10|做多");
        assert_eq!(spec("本益比在過去 10 年平均是 15 倍，低於 12 倍才買").key(), "per<12|做多");
        // 一句裡有做多和避開：分成兩條
        let both = specs_in("買進本益比低於 10 倍的股票，跌破季線就賣出");
        assert_eq!(both.iter().map(RuleSpec::key).collect::<Vec<_>>(), vec!["per<10|做多", "ma60:之下|避開"]);
        // 年份、天數不是門檻；沒有動作也沒有說股票只是描述
        assert!(specs_in("2015 年本益比的變化很大").is_empty());
        assert!(specs_in("本益比是股價除以每股盈餘").is_empty());
        // 單位不對：本益比不是 %
        assert!(specs_in("本益比低於 15% 的股票").is_empty());
        // 兩條均線之間的關係不是股價和均線
        assert!(specs_in("月線在季線之上的股票").is_empty());
        // 英文的 per 是「每」
        assert!(specs_in("Buy stocks that earn more than 5 dollars per share.").is_empty());
        // 看起來像規則、但沒有資料
        assert!(specs_in("自由現金流殖率高於 8% 的公司").is_empty());
        assert!(note_in("自由現金流殖率高於 8% 的公司").is_some());
    }

    #[test]
    fn rule_text_in_plain_words() {
        assert_eq!(spec("本益比低於15倍、殖利率高於5%的股票").describe(), "本益比低於 15 倍，而且殖利率高於 5%的股票，每月換股、等權重持有");
        assert_eq!(spec("跌破季線就賣出").describe(), "股價跌破季線（60 日均線）的股票避開（持有其他股票，每月換股）");
    }

    #[test]
    fn definitions_and_aliases() {
        let text = "所謂安全邊際，是指價格低於價值的部分。安全邊際越大越好。安全邊際很重要。\
                    本益比（PER，Price-Earnings Ratio）是股價除以每股盈餘。本益比越低越便宜。本益比常被使用。\
                    A margin of safety is the gap between price and value. The margin of safety protects you. Use a margin of safety.";
        let passages = vec![text.to_string()];
        let counts = candidate_counts(&passages);
        assert_eq!(counts.get("margin of safety"), Some(&3), "英文詞組中間可以有 of");
        let defs = definitions(&passages, &counts);
        assert!(defs.iter().any(|d| d.term == "安全邊際" && d.text.starts_with("所謂安全邊際")), "{defs:?}");
        assert!(defs.iter().any(|d| d.term == "margin of safety"), "{defs:?}");
        let al = aliases(&passages, &counts);
        assert!(al.contains(&("本益比".into(), "per".into())), "{al:?}");
        assert!(al.contains(&("本益比".into(), "price-earnings ratio".into())), "{al:?}");
        let al = aliases(&["本益比（P/E）很重要。本益比。本益比。".to_string()], &HashMap::new());
        assert!(al.contains(&("本益比".into(), "p/e".into())), "{al:?}");
    }

    #[test]
    fn terms_prefer_whole_words() {
        let p = vec!["安全邊際".repeat(6) + &"價值投資的方法。".repeat(5) + &"市場先生每天報價。".repeat(4)];
        let counts = candidate_counts(&p);
        let top = top_terms(&top_counts(&counts, 400), &HashMap::new(), 1, 10);
        let names: Vec<&str> = top.iter().map(|t| t.term.as_str()).collect();
        assert!(names.contains(&"安全邊際") && names.contains(&"價值投資") && names.contains(&"市場先生"), "{names:?}");
        assert!(!names.contains(&"安全邊"), "{names:?}");
    }

    #[test]
    fn chinese_numbers() {
        let s: Vec<char> = "十五倍".chars().collect();
        assert_eq!(number_at(&s, 0), Some((15.0, 2)));
        let s: Vec<char> = "二十".chars().collect();
        assert_eq!(number_at(&s, 0), Some((20.0, 2)));
        let s: Vec<char> = "1.5倍".chars().collect();
        assert_eq!(number_at(&s, 0), Some((1.5, 3)));
        let s: Vec<char> = "百分之十五".chars().collect();
        assert_eq!(num_at(&s, 0).map(|n| (n.v, n.pct)), Some((15.0, true)));
        let s: Vec<char> = "一定".chars().collect();
        assert_eq!(num_at(&s, 0), None);
    }
}

//! 大腦檢查 Rust 程式（docs/preregistration/rust_check.md）：編譯、執行、Clippy、測試資料（突變測試）
//!
//! 使用者 2026-12-15 貼了一段程式和一份檢查結果，說「請優化核心AI」。寫程式要靠模型、常寫錯；檢查不用模型：
//! 編譯器、Clippy、實際執行都是確定的，說出來的都是量到的事實。全部在沙盒裡跑（和寫程式相同：沒有網路、看不到家目錄）。
//!
//! 1. 抓程式碼（[`extract_blocks`]）
//! 2. Clippy 編譯（edition 2024、`-W clippy::pedantic`）：錯誤、警告、建議
//! 3. 有 main 就執行（10 秒）；有 `#[test]` 就跑測試
//! 4. 突變測試：回傳 bool 的函式換成 true／false、filter／retain 的條件換成永遠 true，輸出一樣 → 測試資料測不出
//! 5. 找測得出的資料：main 裡第一個整數陣列多加一個值試
//! 6. 改好的程式：套上可以直接套用的建議，重新編譯、執行，輸出一樣才給
//! 7. 說明表（[`super::explain`]）

use std::fs;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use anyhow::{Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::check_cases::{CASES, USER_EXAMPLE};
use super::explain::{error_zh, lint_zh, rule_notes, syntax_notes};
use super::{COMPILE_SECS, DocRef, Docs, RUN_SECS, Tools, WorkDir, clip, docs_for, now};

/// 編譯用的版本
pub const EDITION: &str = "2024";
/// 一次最多檢查幾段
pub const MAX_BLOCKS: usize = 3;
/// 每段最多幾個突變
pub const MAX_MUTANTS: usize = 6;
/// 找測得出的資料時，依序多加的值
pub const EXTRA_VALUES: [i64; 6] = [0, 1, -1, 3, -5, 7];
/// 每段做到這麼久就不再做突變、找資料（全部要在 30 秒內）
const SOFT_SECS: f64 = 22.0;
const OUT_CHARS: usize = 2000;
pub const EXAM_FILE: &str = "code_check_exam.json";
const LOG_FILE: &str = "code_check_log.jsonl";

static BUSY: Mutex<()> = Mutex::new(());

/// 一次檢查的回答
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CheckAnswer {
    pub blocks: Vec<BlockCheck>,
    /// 超過 [`MAX_BLOCKS`] 段、沒有檢查的段數
    pub skipped: usize,
    pub secs: f64,
    pub note: String,
    /// 考試的結果（還沒考是 None）
    pub exam: Option<ExamBrief>,
}

/// 一段程式的檢查結果
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BlockCheck {
    pub code: String,
    pub compiled: bool,
    pub has_main: bool,
    /// 一句話的結論
    pub verdict: String,
    pub run: Option<RunOut>,
    pub tests: Option<RunOut>,
    /// 測試過了幾個、沒過幾個（從測試程式的「test result」那一行讀）
    pub test_counts: Option<(usize, usize)>,
    pub errors: Vec<Finding>,
    pub warnings: Vec<Finding>,
    pub weak: Vec<Weak>,
    /// 試過幾個突變
    pub mutants: usize,
    pub notes: Vec<String>,
    pub syntax: Vec<String>,
    pub improved: Option<Improved>,
    /// 這台電腦有沒有 Clippy（沒有時只用編譯器）
    pub clippy: bool,
    pub secs: f64,
}

/// 執行的結果
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct RunOut {
    /// 印出的東西（最多 2000 字，不去掉前後的空白、換行）
    pub stdout: String,
    /// 完整的輸出（比較用，不傳給頁面）
    #[serde(skip)]
    pub full: String,
    pub stderr: String,
    pub ok: bool,
    pub panicked: bool,
    pub timed_out: bool,
    pub status: String,
}

/// 一個錯誤或建議
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Finding {
    /// E0382、clippy::cloned_instead_of_copied、unused_variables；語法錯誤沒有編號（空字串）
    pub code: String,
    /// error、rustc（編譯器的警告）、clippy、pedantic（比較嚴格的風格建議）
    pub group: String,
    pub line: usize,
    pub message: String,
    pub zh: Option<String>,
    pub doc: Option<DocRef>,
    /// 可以直接套用（改好的程式裡套了）
    pub fixable: bool,
    pub rendered: String,
}

/// 測試資料測不出的地方
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Weak {
    /// 函式名稱、filter、retain
    pub target: String,
    /// 換了什麼（「is_even 永遠回傳 true」）
    pub change: String,
    pub line: usize,
    pub better: Option<Better>,
}

/// 測得出的資料
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Better {
    pub line: usize,
    pub from: String,
    pub to: String,
    pub out_original: String,
    pub out_changed: String,
}

/// 改好的程式
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Improved {
    pub code: String,
    /// 套了哪些建議（不重複）
    pub applied: Vec<String>,
    /// 執行的輸出和原本一樣（沒有 main 時是「能編譯」）
    pub same_output: bool,
}

// ───────────── 抓程式碼 ─────────────

/// 問題裡的 Rust 程式：``` 包起來的段落；沒有的話，從第一個看起來是 Rust 的地方（[`rust_start`]）到最後一個 `}`。
/// 至少要有一個有本體的 `fn` 才算
pub fn extract_blocks(q: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut cur: Option<(String, Vec<&str>)> = None;
    for line in q.lines() {
        let t = line.trim_start();
        if let Some(rest) = t.strip_prefix("```") {
            match cur.take() {
                Some((lang, lines)) => {
                    let code = lines.join("\n");
                    if matches!(lang.as_str(), "" | "rust" | "rs") && looks_like_rust(&code) {
                        blocks.push(code + "\n");
                    }
                }
                None => cur = Some((rest.trim().to_lowercase(), Vec::new())),
            }
        } else if let Some((_, lines)) = cur.as_mut() {
            lines.push(line);
        }
    }
    if !blocks.is_empty() {
        return blocks;
    }
    // 沒有 ```：從第一個看起來是 Rust 的地方，到最後一個 `}`
    let (Some(start), Some(end)) = (rust_start(q), q.rfind('}')) else { return blocks };
    if end > start {
        let code = &q[start..=end];
        if looks_like_rust(code) {
            blocks.push(format!("{code}\n"));
        }
    }
    blocks
}

/// 沒有 ``` 時程式從哪裡開始：行首是 `fn`、`use`、`struct`、`impl`、`#[`… 的那一行；
/// 或更早的、句子中間的 `fn 名稱(`（「幫我改寫這段 fn add(…) {…}」，網頁的單行輸入框也會把換行拿掉）
fn rust_start(q: &str) -> Option<usize> {
    const STARTS: [&str; 15] = ["fn ", "pub ", "use ", "struct ", "enum ", "impl ", "impl<", "trait ", "mod ", "const ", "static ", "type ", "#[", "#!", "//"];
    let mut at = 0;
    let mut mid: Option<usize> = None;
    for line in q.split_inclusive('\n') {
        if STARTS.iter().any(|s| line.trim_start().starts_with(s)) {
            return Some(mid.unwrap_or(at));
        }
        if mid.is_none() {
            mid = mid_fn(line).map(|i| at + i);
        }
        at += line.len();
    }
    mid
}

/// 一行裡第一個 `fn 名稱(` 或 `fn 名稱<`（前面不是英數字）
fn mid_fn(line: &str) -> Option<usize> {
    let b = line.as_bytes();
    let mut from = 0;
    while let Some(i) = line[from..].find("fn ").map(|x| x + from) {
        from = i + 3;
        if i > 0 && is_ident(b[i - 1]) {
            continue;
        }
        let rest = line[i + 3..].trim_start();
        let name = rest.bytes().take_while(|&c| is_ident(c)).count();
        if name > 0 && !rest.as_bytes()[0].is_ascii_digit() && matches!(rest[name..].trim_start().bytes().next(), Some(b'(' | b'<')) {
            return Some(i);
        }
    }
    None
}

/// 問題裡有沒有 Rust 程式（大腦用來決定要不要檢查）
pub fn has_rust_code(q: &str) -> bool {
    !extract_blocks(q).is_empty()
}

/// 至少有一個有本體的 fn（`fn 名稱(…) … { … }`）
fn looks_like_rust(code: &str) -> bool {
    !fn_items(&code_only(code)).is_empty()
}

// ───────────── 程式碼的小工具 ─────────────

/// 字串、字元、註解換成空白（位置不變），找關鍵字、括號時不會找到字串裡的
pub fn code_only(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = b.to_vec();
    let blank = |out: &mut Vec<u8>, from: usize, to: usize| {
        for c in out.iter_mut().take(to.min(b.len())).skip(from) {
            if *c != b'\n' {
                *c = b' ';
            }
        }
    };
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let mut i = 0;
    while i < b.len() {
        let c = b[i];
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            let end = b[i..].iter().position(|&x| x == b'\n').map_or(b.len(), |p| i + p);
            blank(&mut out, i, end);
            i = end;
        } else if c == b'/' && b.get(i + 1) == Some(&b'*') {
            let (mut depth, mut j) = (1, i + 2);
            while j < b.len() && depth > 0 {
                if b[j] == b'/' && b.get(j + 1) == Some(&b'*') {
                    depth += 1;
                    j += 2;
                } else if b[j] == b'*' && b.get(j + 1) == Some(&b'/') {
                    depth -= 1;
                    j += 2;
                } else {
                    j += 1;
                }
            }
            blank(&mut out, i, j);
            i = j;
        } else if (c == b'r' || (c == b'b' && b.get(i + 1) == Some(&b'r'))) && (i == 0 || !ident(b[i - 1])) && {
            let s = if c == b'b' { i + 2 } else { i + 1 };
            let h = b[s..].iter().take_while(|&&x| x == b'#').count();
            b.get(s + h) == Some(&b'"')
        } {
            // 原始字串 r"…"、r#"…"#、br"…"
            let s = if c == b'b' { i + 2 } else { i + 1 };
            let h = b[s..].iter().take_while(|&&x| x == b'#').count();
            let body = s + h + 1;
            let mut j = body;
            let end = loop {
                if j >= b.len() {
                    break b.len();
                }
                if b[j] == b'"' && b[j + 1..].iter().take(h).filter(|&&x| x == b'#').count() == h && b.len() >= j + 1 + h {
                    break j;
                }
                j += 1;
            };
            blank(&mut out, body, end);
            i = (end + 1 + h).min(b.len());
        } else if c == b'"' {
            let mut j = i + 1;
            while j < b.len() && b[j] != b'"' {
                j += if b[j] == b'\\' { 2 } else { 1 };
            }
            blank(&mut out, i + 1, j);
            i = j + 1;
        } else if c == b'\'' {
            // 字元 'a'、'\n'、'中'；不是的話是生命週期（'a）
            if b.get(i + 1) == Some(&b'\\') {
                let mut j = i + 2;
                while j < b.len() && b[j] != b'\'' && b[j] != b'\n' {
                    j += 1;
                }
                blank(&mut out, i + 1, j);
                i = j + 1;
            } else {
                let ch_len = src[i + 1..].chars().next().map_or(0, char::len_utf8);
                if ch_len > 0 && b.get(i + 1 + ch_len) == Some(&b'\'') {
                    blank(&mut out, i + 1, i + 1 + ch_len);
                    i += 2 + ch_len;
                } else {
                    i += 1;
                }
            }
        } else {
            i += 1;
        }
    }
    String::from_utf8(out).unwrap_or_else(|_| src.to_string())
}

/// 從 `open`（一個開括號）找對應的關括號；找不到是 None
fn matching(b: &[u8], open: usize, o: u8, c: u8) -> Option<usize> {
    let mut depth = 0usize;
    for (k, &x) in b.iter().enumerate().skip(open) {
        if x == o {
            depth += 1;
        } else if x == c {
            depth = depth.checked_sub(1)?;
            if depth == 0 {
                return Some(k);
            }
        }
    }
    None
}

/// 泛型的 `<…>`：`->` 裡的 `>` 不算
fn matching_angle(b: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for k in open..b.len() {
        match b[k] {
            b'<' => depth += 1,
            b'>' if k > 0 && b[k - 1] == b'-' => {}
            b'>' => {
                depth = depth.checked_sub(1)?;
                if depth == 0 {
                    return Some(k);
                }
            }
            b'{' | b';' => return None,
            _ => {}
        }
    }
    None
}

fn line_of(src: &str, at: usize) -> usize {
    src[..at.min(src.len())].matches('\n').count() + 1
}

fn is_ident(c: u8) -> bool {
    c.is_ascii_alphanumeric() || c == b'_'
}

/// 一個有本體的函式
#[derive(Debug, Clone)]
struct FnItem {
    name: String,
    /// `->` 後面到 `{` 之前（沒有回傳值是空字串）
    ret: String,
    open: usize,
    close: usize,
    line: usize,
}

/// 程式裡有本體的函式（`co` 是 [`code_only`] 換過的）
fn fn_items(co: &str) -> Vec<FnItem> {
    let b = co.as_bytes();
    let mut out = Vec::new();
    let mut from = 0;
    while let Some(p) = co[from..].find("fn").map(|x| x + from) {
        from = p + 2;
        if (p > 0 && is_ident(b[p - 1])) || b.get(p + 2).is_none_or(|&c| !c.is_ascii_whitespace()) {
            continue;
        }
        let mut j = p + 2;
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        let start = j;
        while j < b.len() && is_ident(b[j]) {
            j += 1;
        }
        if j == start {
            continue;
        }
        let name = co[start..j].to_string();
        while j < b.len() && b[j].is_ascii_whitespace() {
            j += 1;
        }
        if b.get(j) == Some(&b'<') {
            let Some(e) = matching_angle(b, j) else { continue };
            j = e + 1;
            while j < b.len() && b[j].is_ascii_whitespace() {
                j += 1;
            }
        }
        if b.get(j) != Some(&b'(') {
            continue;
        }
        let Some(e) = matching(b, j, b'(', b')') else { continue };
        j = e + 1;
        let Some(k) = b[j..].iter().position(|&c| c == b'{' || c == b';').map(|x| x + j) else { continue };
        if b[k] == b';' {
            continue;
        }
        let Some(close) = matching(b, k, b'{', b'}') else { continue };
        let head = co[j..k].trim();
        let ret = head.strip_prefix("->").map_or(String::new(), |r| r.trim().to_string());
        out.push(FnItem { name, ret, open: k, close, line: line_of(co, p) });
        from = k + 1;
    }
    out
}

/// 回傳 bool 的函式（`-> bool`，後面可以接 where）
fn returns_bool(f: &FnItem) -> bool {
    f.ret == "bool" || f.ret.strip_prefix("bool").is_some_and(|r| r.starts_with(char::is_whitespace))
}

/// 照位置由後往前套用修改（範圍不能重疊）
fn apply_edits(src: &str, edits: &[(usize, usize, String)]) -> String {
    let mut e: Vec<&(usize, usize, String)> = edits.iter().collect();
    e.sort_by_key(|x| std::cmp::Reverse(x.0));
    let mut s = src.to_string();
    for (a, b, r) in e {
        s.replace_range(*a..*b, r);
    }
    s
}

// ───────────── 突變 ─────────────

/// 一個突變
#[derive(Debug, Clone)]
struct Mutant {
    target: String,
    change: String,
    line: usize,
    edit: (usize, usize, String),
}

/// 回傳 bool 的函式（main 以外）換成 true、false；filter、retain 的條件換成永遠 true（條件裡呼叫的函式已經換過的不重複）
fn mutants(src: &str) -> Vec<Mutant> {
    let co = code_only(src);
    let b = co.as_bytes();
    let fns: Vec<FnItem> = fn_items(&co).into_iter().filter(|f| f.name != "main" && returns_bool(f)).collect();
    let mut out = Vec::new();
    for f in &fns {
        for v in ["true", "false"] {
            out.push(Mutant { target: f.name.clone(), change: format!("{} 永遠回傳 {v}", f.name), line: f.line, edit: (f.open + 1, f.close, format!(" {v} ")) });
        }
    }
    let calls = |inner: &str| {
        fns.iter().any(|f| {
            let mut from = 0;
            while let Some(i) = inner[from..].find(&f.name).map(|x| x + from) {
                let before = i == 0 || !is_ident(inner.as_bytes()[i - 1]);
                let after = inner[i + f.name.len()..].trim_start().starts_with('(');
                if before && after {
                    return true;
                }
                from = i + f.name.len();
            }
            false
        })
    };
    let mut calls_at: Vec<(usize, &str)> = Vec::new();
    for pat in [".filter(", ".retain("] {
        let mut from = 0;
        while let Some(p) = co[from..].find(pat).map(|x| x + from) {
            from = p + pat.len();
            calls_at.push((p, pat));
        }
    }
    calls_at.sort();
    for (p, pat) in calls_at {
        let open = p + pat.len() - 1;
        let Some(close) = matching(b, open, b'(', b')') else { continue };
        if calls(&co[open + 1..close]) {
            continue;
        }
        let name = &pat[1..pat.len() - 1];
        out.push(Mutant {
            target: name.to_string(),
            change: format!("第 {} 行的 .{name}(…) 條件換成永遠 true", line_of(src, p)),
            line: line_of(src, p),
            edit: (open + 1, close, "|_| true".to_string()),
        });
    }
    out.truncate(MAX_MUTANTS);
    out
}

/// main 裡第一個只有整數的 `vec![…]`／`[…]`：（`[` 的位置、`]` 的位置）
fn int_literal(src: &str) -> Option<(usize, usize)> {
    let co = code_only(src);
    let b = co.as_bytes();
    let main = fn_items(&co).into_iter().find(|f| f.name == "main")?;
    let mut from = main.open;
    while let Some(p) = co[from..main.close].find('[').map(|x| x + from) {
        from = p + 1;
        let before = co[..p].trim_end();
        let prev = before.as_bytes().last().copied().unwrap_or(b' ');
        // 前面是關鍵字（`for y in [1, 2]`、`return [..]`）不是索引
        let word_len = before.bytes().rev().take_while(|&c| is_ident(c)).count();
        let keyword = matches!(&before[before.len() - word_len..], "in" | "return" | "break" | "else" | "match" | "if" | "while");
        if !co[..p].ends_with("vec!") && !keyword && (is_ident(prev) || matches!(prev, b')' | b']' | b'?')) {
            continue; // 索引 v[i]
        }
        let Some(close) = matching(b, p, b'[', b']') else { continue };
        let inner = &co[p + 1..close];
        let mut items: Vec<&str> = inner.split(',').map(str::trim).collect();
        if items.last() == Some(&"") {
            items.pop();
        }
        let int = |t: &str| {
            let t = t.strip_prefix('-').unwrap_or(t);
            let digits = t.bytes().take_while(|c| c.is_ascii_digit() || *c == b'_').count();
            let suffix = &t[digits..];
            digits > 0
                && t.as_bytes()[0].is_ascii_digit()
                && ["", "i8", "i16", "i32", "i64", "i128", "isize", "u8", "u16", "u32", "u64", "u128", "usize"].contains(&suffix)
        };
        if !items.is_empty() && items.iter().all(|t| int(t)) {
            return Some((p, close));
        }
    }
    None
}

// ───────────── 編譯、執行 ─────────────

struct Compiled {
    ok: bool,
    diags: Vec<Value>,
}

fn clippy_driver(tools: &Tools) -> Option<String> {
    let p = tools.sysroot.join("bin/clippy-driver");
    p.is_file().then(|| p.to_string_lossy().into_owned())
}

/// 編譯 `/work/{file}`；clippy=false 時用 rustc、關掉警告（突變、改好的程式用）
fn compile(tools: &Tools, work: &Path, file: &str, out: &str, lint: bool, kind: &str) -> Result<Compiled> {
    let driver = if lint { clippy_driver(tools) } else { None }.unwrap_or_else(|| tools.rustc.to_string_lossy().into_owned());
    let (src, dst) = (format!("/work/{file}"), format!("/work/{out}"));
    let mut args: Vec<&str> = vec![&driver, "--edition", EDITION, "--error-format=json"];
    args.extend(if lint { ["-W", "clippy::pedantic"] } else { ["-A", "warnings"] });
    match kind {
        "test" => args.push("--test"),
        "lib" => args.extend(["--crate-type", "lib", "--emit=metadata"]),
        _ => args.extend(["--crate-type", "bin"]),
    }
    args.extend(["-o", &dst, &src]);
    let o = tools.sandboxed(work, COMPILE_SECS, &args)?;
    let diags = String::from_utf8_lossy(&o.stderr).lines().filter(|l| l.starts_with('{')).filter_map(|l| serde_json::from_str(l).ok()).collect();
    Ok(Compiled { ok: o.status.success(), diags })
}

fn run(tools: &Tools, work: &Path, exe: &str, args: &[&str]) -> Result<RunOut> {
    let path = format!("/work/{exe}");
    let mut a = vec![path.as_str()];
    a.extend_from_slice(args);
    let o = tools.sandboxed(work, RUN_SECS, &a)?;
    let stderr = String::from_utf8_lossy(&o.stderr).into_owned();
    let code = o.status.code();
    let full = String::from_utf8_lossy(&o.stdout).into_owned();
    Ok(RunOut {
        stdout: clip_keep(&full, OUT_CHARS),
        full,
        panicked: stderr.contains("panicked at"),
        timed_out: matches!(code, Some(124 | 137)),
        ok: o.status.success(),
        status: code.map_or_else(|| "被停掉".to_string(), |c| c.to_string()),
        stderr: clip(&stderr, OUT_CHARS),
    })
}

/// 最多 n 個字（不去掉前後的空白、換行；輸出要原樣比）
fn clip_keep(s: &str, n: usize) -> String {
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// 寫檔、編譯（rustc、不 lint）、執行；編譯不過是 None
fn build_run(tools: &Tools, work: &Path, name: &str, src: &str) -> Result<Option<RunOut>> {
    fs::write(work.join(format!("{name}.rs")), src)?;
    if !compile(tools, work, &format!("{name}.rs"), name, false, "bin")?.ok {
        return Ok(None);
    }
    run(tools, work, name, &[]).map(Some)
}

// ───────────── 錯誤、建議 ─────────────

fn primary_line(d: &Value) -> usize {
    let spans = d["spans"].as_array();
    spans
        .and_then(|s| s.iter().find(|x| x["is_primary"].as_bool() == Some(true)).or_else(|| s.first()))
        .and_then(|x| x["line_start"].as_u64())
        .map_or(0, |l| l as usize)
}

/// 這個診斷裡可以直接套用的修改（每個子項目一組，一組要一起套）
fn machine_fixes(d: &Value, file: &str) -> Vec<Vec<(usize, usize, String)>> {
    let group = |spans: &Value| -> Vec<(usize, usize, String)> {
        spans
            .as_array()
            .into_iter()
            .flatten()
            .filter(|s| s["suggestion_applicability"].as_str() == Some("MachineApplicable") && s["file_name"].as_str().is_some_and(|f| f.ends_with(file)))
            .filter_map(|s| Some((s["byte_start"].as_u64()? as usize, s["byte_end"].as_u64()? as usize, s["suggested_replacement"].as_str()?.to_string())))
            .collect()
    };
    let mut out: Vec<Vec<(usize, usize, String)>> = d["children"].as_array().into_iter().flatten().map(|c| group(&c["spans"])).filter(|g| !g.is_empty()).collect();
    let top = group(&d["spans"]);
    if !top.is_empty() {
        out.push(top);
    }
    out
}

/// 錯誤（error）和警告、建議（其他）
fn findings(diags: &[Value], file: &str, docs: Option<&Docs>) -> (Vec<Finding>, Vec<Finding>) {
    let mut pedantic = std::collections::HashSet::new();
    for d in diags {
        let code = d["code"]["code"].as_str().unwrap_or("");
        if d["children"].as_array().into_iter().flatten().any(|c| c["message"].as_str().is_some_and(|m| m.contains("clippy::pedantic"))) {
            pedantic.insert(code.to_string());
        }
    }
    let (mut errors, mut warnings) = (Vec::new(), Vec::new());
    for d in diags {
        let level = d["level"].as_str().unwrap_or("");
        let message = d["message"].as_str().unwrap_or("").to_string();
        let code = d["code"]["code"].as_str().unwrap_or("").to_string();
        if code.is_empty() && (message.starts_with("aborting due to") || message.ends_with("emitted") || level != "error") {
            continue;
        }
        let group = match (level, code.starts_with("clippy::")) {
            ("error", _) => "error",
            (_, true) if pedantic.contains(&code) => "pedantic",
            (_, true) => "clippy",
            _ => "rustc",
        };
        let doc = if level == "error" && code.starts_with('E') {
            docs.and_then(|x| x.explain(&code)).or_else(|| {
                d["code"]["explanation"].as_str().map(|t| DocRef { title: "rustc --explain".into(), chapter: code.clone(), text: clip(t, 600) })
            })
        } else {
            None
        };
        let f = Finding {
            zh: if level == "error" { error_zh(&code) } else { lint_zh(&code) }.map(str::to_string),
            fixable: !machine_fixes(d, file).is_empty(),
            line: primary_line(d),
            rendered: clip(d["rendered"].as_str().unwrap_or(""), 1500),
            group: group.to_string(),
            doc,
            message,
            code,
        };
        if level == "error" { errors.push(f) } else { warnings.push(f) }
    }
    (errors, warnings)
}

// ───────────── 檢查一段 ─────────────

/// 檢查一段程式（在沙盒裡）
pub fn check_code(tools: &Tools, docs: Option<&Docs>, src: &str) -> Result<BlockCheck> {
    let t0 = Instant::now();
    let work = WorkDir::new()?;
    let w = work.0.clone();
    let co = code_only(src);
    let has_main = fn_items(&co).iter().any(|f| f.name == "main");
    let kind = if has_main { "bin" } else { "lib" };
    fs::write(w.join("main.rs"), src)?;
    let clippy = clippy_driver(tools).is_some();
    let c = compile(tools, &w, "main.rs", "main", true, kind)?;
    let (errors, warnings) = findings(&c.diags, "main.rs", docs);
    let mut b = BlockCheck {
        code: src.to_string(),
        compiled: c.ok,
        has_main,
        clippy,
        errors,
        warnings,
        notes: rule_notes(&co).into_iter().map(str::to_string).collect(),
        syntax: syntax_notes(&co).into_iter().map(str::to_string).collect(),
        ..Default::default()
    };
    if c.ok && has_main {
        b.run = Some(run(tools, &w, "main", &[])?);
    }
    if c.ok && co.contains("#[test]") {
        fs::write(w.join("t.rs"), src)?;
        if compile(tools, &w, "t.rs", "t", false, "test")?.ok {
            let t = run(tools, &w, "t", &["-q"])?;
            b.test_counts = test_counts(&t.full);
            b.tests = Some(t);
        }
    }
    let base = b.run.clone().filter(|r| r.ok && !r.full.trim().is_empty());
    // 突變測試：輸出和原本一模一樣 → 測試資料測不出
    if let Some(base) = &base {
        let lit = int_literal(src);
        let mut with_data: std::collections::HashMap<i64, Option<RunOut>> = std::collections::HashMap::new();
        for (k, m) in mutants(src).into_iter().enumerate() {
            if t0.elapsed().as_secs_f64() > SOFT_SECS {
                break;
            }
            b.mutants += 1;
            let ms = apply_edits(src, std::slice::from_ref(&m.edit));
            let Some(r) = build_run(tools, &w, &format!("m{k}"), &ms)? else { continue };
            if !(r.ok && r.full == base.full) {
                continue;
            }
            let mut weak = Weak { target: m.target.clone(), change: m.change.clone(), line: m.line, better: None };
            // 找測得出的資料：整數陣列多加一個值，原本和換過的輸出第一次不一樣
            if let Some((open, close)) = lit {
                let inner = &src[open + 1..close];
                for v in EXTRA_VALUES {
                    if t0.elapsed().as_secs_f64() > SOFT_SECS {
                        break;
                    }
                    let add = if inner.trim_end().ends_with(',') || inner.trim().is_empty() { format!(" {v}") } else { format!(", {v}") };
                    let at = src[..close].trim_end().len();
                    let ins = (at, at, add.clone());
                    let shift = |e: &(usize, usize, String)| if e.0 >= at { (e.0 + add.len(), e.1 + add.len(), e.2.clone()) } else { e.clone() };
                    let data_src = apply_edits(src, std::slice::from_ref(&ins));
                    if let std::collections::hash_map::Entry::Vacant(e) = with_data.entry(v) {
                        e.insert(build_run(tools, &w, &format!("d{v}").replace('-', "n"), &data_src)?);
                    }
                    let Some(Some(orig)) = with_data.get(&v).cloned() else { continue };
                    if !orig.ok {
                        continue;
                    }
                    let mut_src = apply_edits(&data_src, &[shift(&m.edit)]);
                    let Some(changed) = build_run(tools, &w, &format!("x{k}"), &mut_src)? else { continue };
                    if changed.full != orig.full || changed.ok != orig.ok {
                        let to_close = close + add.len();
                        weak.better = Some(Better {
                            line: line_of(src, open),
                            from: literal_text(src, open, close),
                            to: literal_text(&data_src, open, to_close),
                            out_original: orig.stdout,
                            out_changed: if changed.ok { changed.stdout } else { format!("（panic）{}", changed.stderr) },
                        });
                        break;
                    }
                }
            }
            b.weak.push(weak);
        }
    }
    // 改好的程式：可以直接套用的建議全部套上（範圍重疊的跳過），能編譯、輸出一樣才給
    if c.ok {
        let mut edits: Vec<(usize, usize, String)> = Vec::new();
        let mut applied: Vec<String> = Vec::new();
        for d in &c.diags {
            for g in machine_fixes(d, "main.rs") {
                let overlaps = g.iter().any(|(a, z, _)| edits.iter().any(|(x, y, _)| a < y && x < z || (a == z && x == y && a == x)));
                if overlaps || g.iter().any(|(a, z, _)| *z > src.len() || a > z || !src.is_char_boundary(*a) || !src.is_char_boundary(*z)) {
                    continue;
                }
                edits.extend(g);
                let name = d["code"]["code"].as_str().unwrap_or("").to_string();
                if !name.is_empty() && !applied.contains(&name) {
                    applied.push(name);
                }
            }
        }
        if !edits.is_empty() {
            let code = apply_edits(src, &edits);
            fs::write(w.join("fix.rs"), &code)?;
            if compile(tools, &w, "fix.rs", "fix", false, kind)?.ok {
                let same_output = match &b.run {
                    Some(orig) => run(tools, &w, "fix", &[]).is_ok_and(|r| r.full == orig.full && r.ok == orig.ok),
                    None => true,
                };
                if same_output {
                    b.improved = Some(Improved { code, applied, same_output });
                }
            }
        }
    }
    b.verdict = verdict(&b);
    b.secs = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    Ok(b)
}

/// 「test result: ok. 3 passed; 1 failed; …」→ (3, 1)
fn test_counts(out: &str) -> Option<(usize, usize)> {
    let line = out.lines().rev().find(|l| l.starts_with("test result:"))?;
    let num = |word: &str| {
        let i = line.find(word)?;
        line[..i].trim_end().rsplit(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
    };
    Some((num(" passed")?, num(" failed")?))
}

/// `[` 到 `]`（含 vec! 的話一起）
fn literal_text(src: &str, open: usize, close: usize) -> String {
    let start = if src[..open].ends_with("vec!") { open - 4 } else { open };
    src[start..=close].to_string()
}

fn verdict(b: &BlockCheck) -> String {
    if !b.compiled {
        let n = b.errors.len();
        return if n > 0 { format!("編譯沒有通過：{n} 個錯誤") } else { "編譯沒有通過（沒有完成，可能超過時間或記憶體上限）".into() };
    }
    let lints = b.warnings.len();
    let more = if lints > 0 { format!("；有 {lints} 個建議") } else { String::new() };
    let tests = match (&b.tests, b.test_counts) {
        (None, _) => String::new(),
        (Some(_), Some((p, 0))) => format!("；測試 {p} 個全部通過"),
        (Some(_), Some((p, f))) => format!("；測試 {} 個裡 {f} 個沒通過", p + f),
        (Some(t), None) => if t.ok { "；測試通過".into() } else { "；測試沒有正常跑完".into() },
    };
    match &b.run {
        None => format!("編譯通過（沒有 main，只編譯、不執行）{tests}{more}"),
        Some(r) if r.timed_out => format!("編譯通過，執行超過 {RUN_SECS} 秒被停掉{tests}{more}"),
        Some(r) if r.panicked => format!("編譯通過，執行時出錯（panic）{tests}{more}"),
        Some(r) if !r.ok => format!("編譯通過，執行沒有正常結束（結束碼 {}）{tests}{more}", r.status),
        Some(_) if !b.weak.is_empty() => format!("編譯通過、執行正常；測試資料有 {} 處測不出{tests}{more}", b.weak.len()),
        Some(_) => format!("編譯通過、執行正常{tests}{more}"),
    }
}

// ───────────── 大腦用的回答 ─────────────

/// 考試結果的摘要（給大腦和頁面）
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExamBrief {
    pub at: String,
    pub passed: bool,
    pub cases: usize,
    pub summary: String,
    /// 沒過的過關條件（中文）
    pub failed: Vec<String>,
}

pub fn exam_brief(dir: &Path) -> Option<ExamBrief> {
    let v: Value = serde_json::from_str(&fs::read_to_string(dir.join(EXAM_FILE)).ok()?).ok()?;
    Some(ExamBrief {
        at: v["at"].as_str()?.to_string(),
        passed: v["passed"].as_bool()?,
        cases: v["cases"].as_array()?.len(),
        summary: v["summary"].as_str().unwrap_or("").to_string(),
        failed: v["failed"].as_array().into_iter().flatten().filter_map(|x| x.as_str().map(str::to_string)).collect(),
    })
}

/// 對話裡貼的程式：抓出來、一段一段檢查
pub fn check_answer(dir: &Path, q: &str) -> Result<CheckAnswer> {
    let blocks = extract_blocks(q);
    if blocks.is_empty() {
        bail!("沒有找到 Rust 程式：把程式貼上來（可以用 ``` 包起來），至少要有一個函式");
    }
    let Ok(_busy) = BUSY.try_lock() else {
        bail!("大腦正在檢查另一段程式，請等它做完再問");
    };
    let t0 = Instant::now();
    let tools = Tools::find()?;
    let docs = docs_for(dir);
    let mut out = CheckAnswer { skipped: blocks.len().saturating_sub(MAX_BLOCKS), exam: exam_brief(dir), ..Default::default() };
    for src in blocks.iter().take(MAX_BLOCKS) {
        out.blocks.push(check_code(&tools, Some(&docs), src)?);
    }
    out.secs = (t0.elapsed().as_secs_f64() * 10.0).round() / 10.0;
    out.note = format!(
        "在沙盒裡用 Clippy（Rust {EDITION} 版）編譯、執行（沒有網路、看不到你的檔案，執行最多 {RUN_SECS} 秒）。編譯、執行、輸出、Clippy 和「測不出」都是實際跑出來的；\
         中文說明、語法說明是通用的 Rust 規則。Clippy 的建議是風格建議，不是錯誤。只能用標準函式庫（用到外部套件會編譯不過）。"
    );
    log_check(dir, q, &out);
    Ok(out)
}

fn log_check(dir: &Path, q: &str, a: &CheckAnswer) {
    let p = dir.join(LOG_FILE);
    let line = json!({"at": now(), "chars": q.chars().count(), "blocks": a.blocks.len(), "verdicts": a.blocks.iter().map(|b| b.verdict.clone()).collect::<Vec<_>>(),
                      "secs": a.secs})
    .to_string();
    let mut lines: Vec<String> = fs::read_to_string(&p).unwrap_or_default().lines().map(str::to_string).collect();
    lines.push(line);
    let skip = lines.len().saturating_sub(500);
    let _ = fs::write(&p, lines[skip..].join("\n") + "\n");
}

// ───────────── 考試（docs/preregistration/rust_check.md） ─────────────

/// 考一次：24 段考題加上使用者那段，照事先寫好的過關條件判斷，結果寫進 data/code_check_exam.json
pub fn run_exam(dir: &Path) -> Result<Value> {
    let tools = Tools::find()?;
    let docs = docs_for(dir);
    let mut rows = Vec::new();
    let (mut c1, mut c3_given, mut c3_ok, mut c5) = (0, 0, 0, 0);
    let (mut weak_c, mut weak_d) = (0, 0);
    let n_c = CASES.iter().filter(|c| c.id.starts_with('C')).count();
    let n_d = CASES.iter().filter(|c| c.id.starts_with('D')).count();
    let mut codes = std::collections::BTreeSet::new();
    let (mut better_found, mut weak_total) = (0, 0);
    let mut lints_found = 0;
    for case in &CASES {
        let b = check_code(&tools, Some(&docs), case.code)?;
        let run = b.run.as_ref();
        let first_error = b.errors.first().map(|e| e.code.clone());
        let ok1 = b.compiled == case.compiles
            && (case.compiles || first_error.as_deref() == case.error)
            && (!case.compiles || run.is_some_and(|r| r.panicked == case.panics))
            && case.output.is_none_or(|o| run.is_some_and(|r| r.ok && r.full == o));
        // C 類要指出寫好的那一個；D 類一個都不能說測不出（A、B 類不算）
        let ok2 = match (case.id.chars().next(), case.weak) {
            (Some('C'), Some(t)) => Some(b.weak.iter().any(|w| w.target == t)),
            (Some('D'), _) => Some(b.weak.is_empty()),
            _ => None,
        };
        // 改好的程式：另外用一般的 rustc 再編譯、執行一次，輸出（和正常結束與否）要和原本的一樣
        let ok3 = match &b.improved {
            None => None,
            Some(im) => {
                let work = WorkDir::new()?;
                let again = if b.has_main { build_run(&tools, &work.0, "again", &im.code)? } else { None };
                Some(match (&b.run, again) {
                    (Some(orig), Some(r)) => r.full == orig.full && r.ok == orig.ok,
                    (None, None) => {
                        fs::write(work.0.join("again.rs"), &im.code)?;
                        compile(&tools, &work.0, "again.rs", "again", false, "lib")?.ok
                    }
                    _ => false,
                })
            }
        };
        for f in b.errors.iter().chain(&b.warnings).filter(|f| !f.code.is_empty()) {
            codes.insert((f.code.clone(), f.zh.is_some()));
        }
        let lint_names: std::collections::BTreeSet<String> = b.warnings.iter().map(|f| f.code.trim_start_matches("clippy::").to_string()).collect();
        let lints_ok = case.lints.iter().all(|l| lint_names.contains(*l));
        lints_found += usize::from(lints_ok);
        if case.weak.is_some() {
            weak_total += 1;
            better_found += usize::from(b.weak.iter().any(|w| Some(w.target.as_str()) == case.weak && w.better.is_some()));
        }
        c1 += usize::from(ok1);
        match (case.id.chars().next(), ok2) {
            (Some('C'), Some(true)) => weak_c += 1,
            (Some('D'), Some(true)) => weak_d += 1,
            _ => {}
        }
        if let Some(ok) = ok3 {
            c3_given += 1;
            c3_ok += usize::from(ok);
        }
        c5 += usize::from(b.secs <= 30.0);
        rows.push(json!({"id": case.id, "desc": case.desc, "verdict": b.verdict, "secs": b.secs, "compile_run_ok": ok1, "weak_ok": ok2,
                         "first_error": first_error, "test_counts": b.test_counts, "weak": b.weak.iter().map(|w| json!({"target": w.target, "change": w.change, "better": w.better.as_ref().map(|x| &x.to)})).collect::<Vec<_>>(),
                         "lints": lint_names, "lints_expected_found": lints_ok, "improved": b.improved.as_ref().map(|i| json!({"applied": i.applied, "recheck_ok": ok3})),
                         "mutants": b.mutants}));
    }
    // 使用者那段
    let u = check_code(&tools, Some(&docs), USER_EXAMPLE)?;
    let u_lints: std::collections::BTreeSet<String> = u.warnings.iter().map(|f| f.code.trim_start_matches("clippy::").to_string()).collect();
    let u_weak = u.weak.iter().find(|w| w.target == "is_even" && w.change.ends_with("true"));
    let u_ok = u.compiled
        && u.run.as_ref().is_some_and(|r| r.ok && r.full == "Even numbers: [10, 20, 30, 40, 50]\n")
        && u_weak.is_some()
        && u_lints.contains("cloned_instead_of_copied")
        && u_lints.contains("uninlined_format_args")
        && u.improved.as_ref().is_some_and(|i| i.same_output)
        && u_weak.is_some_and(|w| w.better.is_some());
    let n = CASES.len();
    let with_zh = codes.iter().filter(|(_, zh)| *zh).count();
    let zh_rate = if codes.is_empty() { 1.0 } else { with_zh as f64 / codes.len() as f64 };
    let crit = json!({
        "1_compile_run": {"pass": c1 == n, "ok": c1, "of": n},
        "2_weak": {"pass": weak_c == n_c && weak_d == n_d, "c_ok": weak_c, "c_of": n_c, "d_ok": weak_d, "d_of": n_d},
        "3_improved": {"pass": c3_ok == c3_given, "ok": c3_ok, "given": c3_given},
        "4_chinese": {"pass": zh_rate >= 0.8, "with_zh": with_zh, "codes": codes.len(), "rate": (zh_rate * 1000.0).round() / 1000.0,
                      "missing": codes.iter().filter(|(_, zh)| !*zh).map(|(c, _)| c.clone()).collect::<Vec<_>>()},
        "5_time": {"pass": c5 == n && u.secs <= 30.0, "ok": c5, "of": n, "user_secs": u.secs},
        "6_user_example": {"pass": u_ok},
    });
    let passed = crit.as_object().is_some_and(|m| m.values().all(|v| v["pass"].as_bool() == Some(true)));
    const NAMES: [(&str, &str); 6] = [
        ("1_compile_run", "編譯和執行"),
        ("2_weak", "測試資料"),
        ("3_improved", "改好的程式"),
        ("4_chinese", "中文說明"),
        ("5_time", "時間"),
        ("6_user_example", "使用者貼的那段"),
    ];
    let failed: Vec<&str> = NAMES.iter().filter(|(k, _)| crit[*k]["pass"].as_bool() != Some(true)).map(|(_, zh)| *zh).collect();
    let summary = format!(
        "{n} 段：編譯和執行 {c1}/{n} 對；測試資料 C 類 {weak_c}/{n_c}、D 類 {weak_d}/{n_d} 對；改好的程式 {c3_ok}/{c3_given} 對；中文說明 {with_zh}/{} 個；30 秒內 {c5}/{n}；使用者那段{}。{}",
        codes.len(),
        if u_ok { "全部做到" } else { "沒有全部做到" },
        if passed { "過關" } else { "沒有過關" }
    );
    let out = json!({
        "at": now(), "passed": passed, "failed": failed, "summary": summary, "criteria": crit, "cases": rows,
        "recorded": {"better_found": better_found, "weak_cases": weak_total, "improved_given": c3_given, "lints_expected_found": lints_found},
        "user_example": {"verdict": u.verdict, "secs": u.secs, "stdout": u.run.as_ref().map(|r| r.stdout.clone()), "lints": u_lints,
                         "weak": u.weak.iter().map(|w| json!({"change": w.change, "better": w.better})).collect::<Vec<_>>(),
                         "improved": u.improved.as_ref().map(|i| &i.code)},
    });
    fs::write(dir.join(EXAM_FILE), serde_json::to_string_pretty(&out)?)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_code_blocks() {
        let q = "這段有錯嗎？\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\n輸出：\n```\nhi\n```\n";
        assert_eq!(extract_blocks(q), vec!["fn main() {\n    println!(\"hi\");\n}\n".to_string()]);
        // 沒有 ```：從第一行 fn 到最後一個 }
        let q = "幫我看\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n謝謝";
        assert_eq!(extract_blocks(q), vec!["fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n".to_string()]);
        // 句子中間的 fn（單行輸入框會把換行拿掉）
        assert_eq!(extract_blocks("幫我改寫這段 fn add(a: i32, b: i32) -> i32 { a + b } 謝謝"), vec!["fn add(a: i32, b: i32) -> i32 { a + b }\n".to_string()]);
        for q in ["fn main 是什麼", "Rust 的 impl 怎麼用", "Rust 的 fn 怎麼用 {}", "用 Rust 寫一個函式，把字串反轉", "{\"a\": 1}"] {
            assert!(!has_rust_code(q), "{q}");
        }
    }

    #[test]
    fn code_only_blanks_strings_comments_and_chars() {
        let src = "let s = \"fn x() { }\"; // fn y() {}\nlet c = '{'; let r = r#\"}\"#; fn f<'a>(x: &'a str) -> bool { true }";
        let co = code_only(src);
        assert_eq!(co.len(), src.len());
        assert!(!co.contains("fn x") && !co.contains("fn y") && !co.contains("'{'"));
        let fns = fn_items(&co);
        assert_eq!(fns.len(), 1);
        assert_eq!((fns[0].name.as_str(), fns[0].ret.as_str()), ("f", "bool"));
    }

    #[test]
    fn reads_test_counts() {
        assert_eq!(test_counts("running 3 tests\n...\ntest result: ok. 3 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.00s\n"), Some((3, 0)));
        assert_eq!(test_counts("test result: FAILED. 2 passed; 1 failed; 0 ignored"), Some((2, 1)));
        assert_eq!(test_counts("no tests here"), None);
    }

    #[test]
    fn mutants_and_literals() {
        let m = mutants(USER_EXAMPLE);
        // is_even 換 true、false；filter 的條件呼叫 is_even，不重複
        assert_eq!(m.iter().map(|x| x.change.as_str()).collect::<Vec<_>>(), ["is_even 永遠回傳 true", "is_even 永遠回傳 false"]);
        let mutated = apply_edits(USER_EXAMPLE, std::slice::from_ref(&m[0].edit));
        assert!(mutated.contains("fn is_even(number: i32) -> bool { true }"), "{mutated}");
        let (open, close) = int_literal(USER_EXAMPLE).expect("vec![10, …]");
        assert_eq!(literal_text(USER_EXAMPLE, open, close), "vec![10, 20, 30, 40, 50]");
        // 索引 v[i] 不算；泛型裡的 -> 不會弄錯括號
        let src = "fn keep<F: Fn(i32) -> bool>(v: &[i32], f: F) -> Vec<i32> { v.iter().copied().filter(|&x| f(x)).collect() }\nfn main() { let v = vec![1, 2]; println!(\"{}\", v[0]); let k = keep(&v, |x| x > 1); println!(\"{k:?}\"); }";
        let fns = fn_items(&code_only(src));
        assert_eq!(fns.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), ["keep", "main"]);
        assert_eq!(mutants(src).len(), 1, "filter 的條件換成永遠 true");
        assert_eq!(int_literal(src).map(|(o, c)| literal_text(src, o, c)), Some("vec![1, 2]".to_string()));
        // for 迴圈裡的陣列
        let src = "fn main() {\n    let v = [9];\n    let i = v[0];\n    for y in [1, 2] {\n        println!(\"{y} {i}\");\n    }\n}\n";
        let (o, c) = int_literal(src).unwrap();
        assert_eq!(literal_text(src, o, c), "[9]");
        let after = &src[c + 1..];
        let (o2, c2) = int_literal(&format!("fn main() {{{}", &after[after.find("let i").unwrap()..])).unwrap();
        let rest = format!("fn main() {{{}", &after[after.find("let i").unwrap()..]);
        assert_eq!(literal_text(&rest, o2, c2), "[1, 2]");
    }

    /// 真的在沙盒裡跑（要有 bwrap、systemd-run、rustc；沒有就跳過）
    #[test]
    fn checks_the_users_example_in_the_sandbox() {
        let Ok(tools) = Tools::find() else { return };
        let b = check_code(&tools, None, USER_EXAMPLE).unwrap();
        assert!(b.compiled && b.has_main, "{b:?}");
        assert_eq!(b.run.as_ref().unwrap().stdout, "Even numbers: [10, 20, 30, 40, 50]\n");
        let w = b.weak.iter().find(|w| w.change == "is_even 永遠回傳 true").expect("測不出");
        let better = w.better.as_ref().expect("找得到測得出的資料");
        assert_eq!(better.to, "vec![10, 20, 30, 40, 50, 1]");
        assert_eq!((better.out_original.as_str(), better.out_changed.as_str()), ("Even numbers: [10, 20, 30, 40, 50]\n", "Even numbers: [10, 20, 30, 40, 50, 1]\n"));
        if b.clippy {
            let names: Vec<&str> = b.warnings.iter().map(|f| f.code.as_str()).collect();
            assert!(names.contains(&"clippy::cloned_instead_of_copied") && names.contains(&"clippy::uninlined_format_args"), "{names:?}");
            assert!(b.warnings.iter().all(|f| f.group == "pedantic" && f.zh.is_some() && f.fixable));
            let im = b.improved.as_ref().expect("改好的程式");
            assert!(im.code.contains(".copied()") && im.code.contains("{even_numbers:?}") && im.same_output, "{}", im.code);
        }
        // 編譯不過：錯誤編號、中文說明
        let e = check_code(&tools, None, "fn main() {\n    let x = 1;\n    x = 2;\n    println!(\"{x}\");\n}\n").unwrap();
        assert!(!e.compiled);
        assert_eq!(e.errors[0].code, "E0384");
        assert!(e.errors[0].zh.as_deref().is_some_and(|t| t.contains("let mut")));
    }
}

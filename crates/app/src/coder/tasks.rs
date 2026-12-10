//! 寫 Rust 的考題（docs/preregistration/rust_writer.md）：8 類 × 6 題，全部自己寫的，不是抄現成的考題集。
//!
//! 每題有：
//! - 中文說明（`ask`）和骨架（`skeleton`）：模型看得到，要把 `todo!()` 換成真的程式碼；
//! - 藏起來的測試（`tests`）：模型看不到，放在 `mod fincial_hidden` 裡，裡面已經有 `use super::*;`、
//!   `std::collections` 的常用型別和 `close(a, b)`（浮點數差 < 1e-6）；
//! - 參考答案（`reference`）：只用來確認測試本身是對的（`fincial coder check`）。
//!
//! 每類照寫好的順序，第 1、3、5 題是 A 半（挑配方），第 2、4、6 題是 B 半（關卡），見 [`half`]。

pub struct Task {
    pub id: &'static str,
    pub topic: &'static str,
    pub ask: &'static str,
    pub skeleton: &'static str,
    pub tests: &'static str,
    pub reference: &'static str,
}

pub const TOPICS: [&str; 8] = ["字串", "集合", "所有權與借用", "結構與列舉", "特徵與泛型", "迭代器與閉包", "錯誤處理", "智慧指標與並行"];

/// 這一題在 A 半（0）還是 B 半（1）：每類照順序，第 1、3、5 題 A，第 2、4、6 題 B
pub fn half(i: usize) -> u8 {
    let t = TASKS[i].topic;
    let pos = TASKS[..i].iter().filter(|x| x.topic == t).count();
    (pos % 2) as u8
}

pub const TASKS: &[Task] = &[
    // ───────────── 字串 ─────────────
    Task {
        id: "str-reverse-words",
        topic: "字串",
        ask: r##"把句子裡的單字順序反過來。單字用空白分開（可能有好幾個連續空白，也可能前後有空白）；回傳時單字之間只用一個空白，前後不要有空白。空字串或只有空白時回傳空字串。例如 "  hello   world " → "world hello"。"##,
        skeleton: r##"pub fn reverse_words(s: &str) -> String {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(reverse_words("a b c"), "c b a"); }
#[test] fn spaces() { assert_eq!(reverse_words("  hello   world "), "world hello"); }
#[test] fn empty() { assert_eq!(reverse_words(""), ""); assert_eq!(reverse_words("   "), ""); }
#[test] fn one() { assert_eq!(reverse_words("台積電"), "台積電"); }
"##,
        reference: r##"pub fn reverse_words(s: &str) -> String {
    s.split_whitespace().rev().collect::<Vec<_>>().join(" ")
}"##,
    },
    Task {
        id: "str-palindrome",
        topic: "字串",
        ask: r##"判斷字串是不是迴文：只看英文字母和數字（ASCII），不分大小寫；其他字元（空白、標點、中文…）都略過。沒有任何英文字母和數字時算是迴文。例如 "A man, a plan, a canal: Panama" → true，"race a car" → false。"##,
        skeleton: r##"pub fn is_palindrome(s: &str) -> bool {
    todo!()
}"##,
        tests: r##"
#[test] fn yes() { assert!(is_palindrome("A man, a plan, a canal: Panama")); assert!(is_palindrome("No 'x' in Nixon")); }
#[test] fn no() { assert!(!is_palindrome("race a car")); assert!(!is_palindrome("ab")); assert!(!is_palindrome("0P")); }
#[test] fn edge() { assert!(is_palindrome("")); assert!(is_palindrome("台北!!")); assert!(is_palindrome("1a2,A1")); assert!(is_palindrome("12321")); }
"##,
        reference: r##"pub fn is_palindrome(s: &str) -> bool {
    let v: Vec<char> = s.chars().filter(|c| c.is_ascii_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
    v.iter().eq(v.iter().rev())
}"##,
    },
    Task {
        id: "str-caesar",
        topic: "字串",
        ask: r##"凱撒密碼：英文字母照字母順序往後移 shift 位。shift 可以是負數（往前移），也可以大於 26。超過 z 就從 a 繞回來；大寫和小寫各自繞，保持大小寫。其他字元（數字、空白、標點、中文）不變。例如 caesar("abc xyz", 2) → "cde zab"。"##,
        skeleton: r##"pub fn caesar(s: &str, shift: i32) -> String {
    todo!()
}"##,
        tests: r##"
#[test] fn forward() { assert_eq!(caesar("abc xyz", 2), "cde zab"); }
#[test] fn backward() { assert_eq!(caesar("Hello, World!", -1), "Gdkkn, Vnqkc!"); }
#[test] fn big() { assert_eq!(caesar("台積電 A1", 27), "台積電 B1"); assert_eq!(caesar("Zz", -53), "Yy"); }
#[test] fn round_trip() { let s = "Rust 2021 edition!"; assert_eq!(caesar(&caesar(s, 13), -13), s); }
"##,
        reference: r##"pub fn caesar(s: &str, shift: i32) -> String {
    let k = shift.rem_euclid(26) as u8;
    s.chars()
        .map(|c| {
            if c.is_ascii_lowercase() {
                ((c as u8 - b'a' + k) % 26 + b'a') as char
            } else if c.is_ascii_uppercase() {
                ((c as u8 - b'A' + k) % 26 + b'A') as char
            } else {
                c
            }
        })
        .collect()
}"##,
    },
    Task {
        id: "str-compress",
        topic: "字串",
        ask: r##"把連續重複的字元壓縮成「字元＋次數」，只出現一次的不寫次數。用字元（char）算，不是位元組。例如 "aaabcc" → "a3bc2"、"台台灣" → "台2灣"、"abc" → "abc"、空字串 → 空字串。次數可以是兩位數以上，例如 12 個 x → "x12"。"##,
        skeleton: r##"pub fn compress(s: &str) -> String {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(compress("aaabcc"), "a3bc2"); assert_eq!(compress("abc"), "abc"); }
#[test] fn unicode() { assert_eq!(compress("台台灣"), "台2灣"); }
#[test] fn long_run() { assert_eq!(compress(&"x".repeat(12)), "x12"); assert_eq!(compress("aab"), "a2b"); }
#[test] fn empty() { assert_eq!(compress(""), ""); }
"##,
        reference: r##"pub fn compress(s: &str) -> String {
    let mut out = String::new();
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        let mut n = 1;
        while it.peek() == Some(&c) {
            it.next();
            n += 1;
        }
        out.push(c);
        if n > 1 {
            out.push_str(&n.to_string());
        }
    }
    out
}"##,
    },
    Task {
        id: "str-parse-kv",
        topic: "字串",
        ask: r##"解析設定字串 "key=value;key2=value2"：用分號分成好幾段；每段用第一個等號分成鍵和值（值裡面可以再有等號），鍵和值都去掉前後空白。空的段落、沒有等號的段落、去掉空白後鍵是空的段落都略過。照原來的順序回傳。例如 "a=1; b = 2 ;;c" → [("a", "1"), ("b", "2")]。"##,
        skeleton: r##"pub fn parse_kv(s: &str) -> Vec<(String, String)> {
    todo!()
}"##,
        tests: r##"
fn kv(v: &[(&str, &str)]) -> Vec<(String, String)> { v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect() }
#[test] fn basic() { assert_eq!(parse_kv("a=1; b = 2 ;;c"), kv(&[("a", "1"), ("b", "2")])); }
#[test] fn eq_in_value() { assert_eq!(parse_kv("x=1=2"), kv(&[("x", "1=2")])); }
#[test] fn empty_parts() { assert_eq!(parse_kv(""), kv(&[])); assert_eq!(parse_kv(" = 3; k= ;"), kv(&[("k", "")])); }
"##,
        reference: r##"pub fn parse_kv(s: &str) -> Vec<(String, String)> {
    s.split(';')
        .filter_map(|part| {
            let (k, v) = part.split_once('=')?;
            let k = k.trim();
            if k.is_empty() {
                return None;
            }
            Some((k.to_string(), v.trim().to_string()))
        })
        .collect()
}"##,
    },
    Task {
        id: "str-wrap",
        topic: "字串",
        ask: r##"把文字依單字斷行。單字用空白分開（連續空白當一個）。每行盡量多放單字，但一行不超過 width 個字元（用 char 算，單字之間算一個空白）；單字本身比 width 長時自己一行（不切開）。沒有單字時回傳空的 Vec。例如 wrap_text("the quick brown fox", 10) → ["the quick", "brown fox"]。"##,
        skeleton: r##"pub fn wrap_text(s: &str, width: usize) -> Vec<String> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(wrap_text("the quick brown fox", 10), vec!["the quick", "brown fox"]); }
#[test] fn long_word() { assert_eq!(wrap_text("a verylongword b", 4), vec!["a", "verylongword", "b"]); }
#[test] fn exact() { assert_eq!(wrap_text("one two", 7), vec!["one two"]); assert_eq!(wrap_text("one  two", 6), vec!["one", "two"]); }
#[test] fn empty() { assert!(wrap_text("", 5).is_empty()); assert!(wrap_text("   ", 5).is_empty()); }
#[test] fn chars() { assert_eq!(wrap_text("台積電 鴻海 聯發科", 6), vec!["台積電 鴻海", "聯發科"]); }
"##,
        reference: r##"pub fn wrap_text(s: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut cur_len = 0;
    for w in s.split_whitespace() {
        let n = w.chars().count();
        if cur_len == 0 {
            cur.push_str(w);
            cur_len = n;
        } else if cur_len + 1 + n <= width {
            cur.push(' ');
            cur.push_str(w);
            cur_len += 1 + n;
        } else {
            lines.push(std::mem::take(&mut cur));
            cur.push_str(w);
            cur_len = n;
        }
    }
    if cur_len > 0 {
        lines.push(cur);
    }
    lines
}"##,
    },
    // ───────────── 集合 ─────────────
    Task {
        id: "col-dedup",
        topic: "集合",
        ask: r##"去掉重複的數字，保留每個數字第一次出現的順序。例如 [3, 1, 3, 2, 1] → [3, 1, 2]。"##,
        skeleton: r##"pub fn dedup_keep_order(v: &[i32]) -> Vec<i32> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(dedup_keep_order(&[3, 1, 3, 2, 1]), vec![3, 1, 2]); }
#[test] fn empty() { assert_eq!(dedup_keep_order(&[]), Vec::<i32>::new()); }
#[test] fn same() { assert_eq!(dedup_keep_order(&[7, 7, 7]), vec![7]); assert_eq!(dedup_keep_order(&[-1, 2, -1, 0]), vec![-1, 2, 0]); }
"##,
        reference: r##"use std::collections::HashSet;

pub fn dedup_keep_order(v: &[i32]) -> Vec<i32> {
    let mut seen = HashSet::new();
    v.iter().copied().filter(|x| seen.insert(*x)).collect()
}"##,
    },
    Task {
        id: "col-word-count",
        topic: "集合",
        ask: r##"算每個單字出現幾次：單字用空白分開，先把英文字母轉成小寫再算。回傳 HashMap（單字 → 次數）。例如 "The the cat" → {"the": 2, "cat": 1}。"##,
        skeleton: r##"use std::collections::HashMap;

pub fn word_count(s: &str) -> HashMap<String, usize> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { let m = word_count("The the cat"); assert_eq!(m.len(), 2); assert_eq!(m["the"], 2); assert_eq!(m["cat"], 1); }
#[test] fn empty() { assert!(word_count("  ").is_empty()); }
#[test] fn mixed() { let m = word_count("台積電 TSMC tsmc 台積電 Tsmc"); assert_eq!(m["tsmc"], 3); assert_eq!(m["台積電"], 2); }
"##,
        reference: r##"use std::collections::HashMap;

pub fn word_count(s: &str) -> HashMap<String, usize> {
    let mut m = HashMap::new();
    for w in s.split_whitespace() {
        *m.entry(w.to_ascii_lowercase()).or_insert(0) += 1;
    }
    m
}"##,
    },
    Task {
        id: "col-top-k",
        topic: "集合",
        ask: r##"給一串 (股票代號, 漲跌幅%)，回傳漲幅最大的 k 檔代號，由大到小。漲幅一樣時，代號（字串比較）小的排前面。k 比清單長就全部回傳。漲跌幅不會是 NaN。例如 [("2330", 1.5), ("2317", 3.0), ("2454", 1.5)]、k = 2 → ["2317", "2330"]。"##,
        skeleton: r##"pub fn top_k(v: &[(String, f64)], k: usize) -> Vec<String> {
    todo!()
}"##,
        tests: r##"
fn s(v: &[(&str, f64)]) -> Vec<(String, f64)> { v.iter().map(|(a, b)| (a.to_string(), *b)).collect() }
#[test] fn basic() { assert_eq!(top_k(&s(&[("2330", 1.5), ("2317", 3.0), ("2454", 1.5)]), 2), vec!["2317", "2330"]); }
#[test] fn all() { assert_eq!(top_k(&s(&[("1101", -2.0), ("2002", 0.5)]), 5), vec!["2002", "1101"]); }
#[test] fn ties_and_zero() { assert_eq!(top_k(&s(&[("b", 1.0), ("a", 1.0), ("c", 2.0)]), 3), vec!["c", "a", "b"]); assert!(top_k(&s(&[("a", 1.0)]), 0).is_empty()); }
"##,
        reference: r##"pub fn top_k(v: &[(String, f64)], k: usize) -> Vec<String> {
    let mut w: Vec<&(String, f64)> = v.iter().collect();
    w.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap().then_with(|| a.0.cmp(&b.0)));
    w.into_iter().take(k).map(|x| x.0.clone()).collect()
}"##,
    },
    Task {
        id: "col-group-len",
        topic: "集合",
        ask: r##"把單字依字數（用 char 算）分組，回傳 BTreeMap（字數 → 這個字數的單字）。每組裡照原來的順序，重複的單字也照樣放。例如 ["a", "bb", "c", "dd", "eee"] → {1: ["a", "c"], 2: ["bb", "dd"], 3: ["eee"]}。"##,
        skeleton: r##"use std::collections::BTreeMap;

pub fn group_by_len(words: &[&str]) -> BTreeMap<usize, Vec<String>> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() {
    let m = group_by_len(&["a", "bb", "c", "dd", "eee"]);
    assert_eq!(m.keys().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
    assert_eq!(m[&1], vec!["a", "c"]); assert_eq!(m[&2], vec!["bb", "dd"]); assert_eq!(m[&3], vec!["eee"]);
}
#[test] fn unicode_and_dups() { let m = group_by_len(&["台積電", "abc", "台積電", "鴻海"]); assert_eq!(m[&3], vec!["台積電", "abc", "台積電"]); assert_eq!(m[&2], vec!["鴻海"]); }
#[test] fn empty() { assert!(group_by_len(&[]).is_empty()); }
"##,
        reference: r##"use std::collections::BTreeMap;

pub fn group_by_len(words: &[&str]) -> BTreeMap<usize, Vec<String>> {
    let mut m: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for w in words {
        m.entry(w.chars().count()).or_default().push(w.to_string());
    }
    m
}"##,
    },
    Task {
        id: "col-sliding-max",
        topic: "集合",
        ask: r##"滑動視窗的最大值：依序回傳每 k 個連續數字裡的最大值，長度是 v.len() − k + 1。k 是 0 或比 v 長時回傳空的 Vec。例如 [1, 3, -1, -3, 5, 3, 6, 7]、k = 3 → [3, 3, 5, 5, 6, 7]。"##,
        skeleton: r##"pub fn sliding_max(v: &[i64], k: usize) -> Vec<i64> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(sliding_max(&[1, 3, -1, -3, 5, 3, 6, 7], 3), vec![3, 3, 5, 5, 6, 7]); }
#[test] fn edges() { assert_eq!(sliding_max(&[4, 2], 1), vec![4, 2]); assert_eq!(sliding_max(&[4, 2], 2), vec![4]); assert!(sliding_max(&[4, 2], 3).is_empty()); assert!(sliding_max(&[4, 2], 0).is_empty()); assert!(sliding_max(&[], 1).is_empty()); }
#[test] fn big() { let v: Vec<i64> = (0..2000).map(|i| (i * 7919) % 1000).collect(); let r = sliding_max(&v, 50); assert_eq!(r.len(), 1951); assert_eq!(r[0], *v[..50].iter().max().unwrap()); assert_eq!(r[1950], *v[1950..].iter().max().unwrap()); }
"##,
        reference: r##"use std::collections::VecDeque;

pub fn sliding_max(v: &[i64], k: usize) -> Vec<i64> {
    if k == 0 || k > v.len() {
        return Vec::new();
    }
    let mut q: VecDeque<usize> = VecDeque::new();
    let mut out = Vec::new();
    for i in 0..v.len() {
        while q.back().is_some_and(|&j| v[j] <= v[i]) {
            q.pop_back();
        }
        q.push_back(i);
        if q[0] + k <= i {
            q.pop_front();
        }
        if i + 1 >= k {
            out.push(v[q[0]]);
        }
    }
    out
}"##,
    },
    Task {
        id: "col-merge-intervals",
        topic: "集合",
        ask: r##"合併重疊的區間。每個區間是 (起點, 終點)，起點 ≤ 終點，輸入不一定排好。有重疊或端點相接（例如 (1, 3) 和 (3, 5)）就合成一個。回傳依起點由小到大排好的結果。例如 [(8, 10), (1, 3), (2, 6), (15, 18)] → [(1, 6), (8, 10), (15, 18)]。"##,
        skeleton: r##"pub fn merge_intervals(v: &[(i32, i32)]) -> Vec<(i32, i32)> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(merge_intervals(&[(8, 10), (1, 3), (2, 6), (15, 18)]), vec![(1, 6), (8, 10), (15, 18)]); }
#[test] fn touching() { assert_eq!(merge_intervals(&[(3, 5), (1, 3)]), vec![(1, 5)]); assert_eq!(merge_intervals(&[(1, 2), (4, 5)]), vec![(1, 2), (4, 5)]); }
#[test] fn nested() { assert_eq!(merge_intervals(&[(1, 10), (2, 3), (4, 12), (-5, -1)]), vec![(-5, -1), (1, 12)]); assert!(merge_intervals(&[]).is_empty()); }
"##,
        reference: r##"pub fn merge_intervals(v: &[(i32, i32)]) -> Vec<(i32, i32)> {
    let mut w = v.to_vec();
    w.sort();
    let mut out: Vec<(i32, i32)> = Vec::new();
    for (a, b) in w {
        match out.last_mut() {
            Some(last) if a <= last.1 => last.1 = last.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}"##,
    },
    // ───────────── 所有權與借用 ─────────────
    Task {
        id: "own-longest",
        topic: "所有權與借用",
        ask: r##"回傳兩個字串切片裡比較長（用 char 算）的那一個；一樣長時回傳第一個。回傳的切片要借用輸入，不能複製成新的字串。"##,
        skeleton: r##"pub fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(longest("ab", "abc"), "abc"); assert_eq!(longest("abcd", "x"), "abcd"); }
#[test] fn tie_and_chars() { assert_eq!(longest("ab", "cd"), "ab"); assert_eq!(longest("台積電", "abcd"), "abcd"); assert_eq!(longest("台積電", "ab"), "台積電"); }
#[test] fn borrows() { let s = String::from("hello"); let t = String::from("hi"); let r = longest(&s, &t); assert!(std::ptr::eq(r, s.as_str())); }
"##,
        reference: r##"pub fn longest<'a>(a: &'a str, b: &'a str) -> &'a str {
    if b.chars().count() > a.chars().count() { b } else { a }
}"##,
    },
    Task {
        id: "own-double",
        topic: "所有權與借用",
        ask: r##"把切片裡每個數字直接改成兩倍：改原本的資料，不回傳新的 Vec。數字不會溢位。"##,
        skeleton: r##"pub fn double_in_place(v: &mut [i32]) {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { let mut v = vec![1, -2, 3]; double_in_place(&mut v); assert_eq!(v, vec![2, -4, 6]); }
#[test] fn part() { let mut v = [1, 2, 3, 4]; double_in_place(&mut v[1..3]); assert_eq!(v, [1, 4, 6, 4]); }
#[test] fn empty() { let mut v: Vec<i32> = vec![]; double_in_place(&mut v); assert!(v.is_empty()); }
"##,
        reference: r##"pub fn double_in_place(v: &mut [i32]) {
    for x in v.iter_mut() {
        *x *= 2;
    }
}"##,
    },
    Task {
        id: "own-first-word",
        topic: "所有權與借用",
        ask: r##"回傳第一個單字：先跳過開頭的空白（空格、tab、換行都算空白），再取到下一個空白為止（不含空白）。沒有單字時回傳空字串。回傳的要是輸入裡的一段切片（借用），不能複製。例如 "  hello world" → "hello"。"##,
        skeleton: r##"pub fn first_word(s: &str) -> &str {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(first_word("  hello world"), "hello"); assert_eq!(first_word("one"), "one"); }
#[test] fn empty() { assert_eq!(first_word(""), ""); assert_eq!(first_word("   "), ""); }
#[test] fn borrows() { let s = String::from("台積電 2330"); let w = first_word(&s); assert_eq!(w, "台積電"); assert_eq!(w.as_ptr(), s.as_ptr()); }
#[test] fn tabs() { assert_eq!(first_word("\tab\ncd"), "ab"); }
"##,
        reference: r##"pub fn first_word(s: &str) -> &str {
    s.split_whitespace().next().unwrap_or("")
}"##,
    },
    Task {
        id: "own-split-max",
        topic: "所有權與借用",
        ask: r##"在最大值的位置把切片切成兩段：第一段是最大值前面的元素，第二段從最大值開始到最後。最大值出現好幾次時用第一個。空的切片回傳兩個空切片。回傳的兩段都要借用輸入。例如 [1, 5, 2, 5] → ([1], [5, 2, 5])。"##,
        skeleton: r##"pub fn split_at_max(v: &[i32]) -> (&[i32], &[i32]) {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { let v = [1, 5, 2, 5]; let (a, b) = split_at_max(&v); assert_eq!(a, &[1]); assert_eq!(b, &[5, 2, 5]); }
#[test] fn first_is_max() { let v = [9, 1, 2]; let (a, b) = split_at_max(&v); assert!(a.is_empty()); assert_eq!(b, &[9, 1, 2]); }
#[test] fn empty() { let (a, b) = split_at_max(&[]); assert!(a.is_empty() && b.is_empty()); }
#[test] fn negative() { let v = [-3, -1, -2]; let (a, b) = split_at_max(&v); assert_eq!(a, &[-3]); assert_eq!(b, &[-1, -2]); }
"##,
        reference: r##"pub fn split_at_max(v: &[i32]) -> (&[i32], &[i32]) {
    let mut best = 0;
    for i in 1..v.len() {
        if v[i] > v[best] {
            best = i;
        }
    }
    v.split_at(best)
}"##,
    },
    Task {
        id: "own-take-largest",
        topic: "所有權與借用",
        ask: r##"把最長（用 char 算）的字串從 v 裡拿出來回傳：拿出來以後 v 裡就沒有它了，其他字串順序不變；一樣長時拿最前面的那個。v 是空的時回傳 None。例如 v = ["ab", "abcd", "x", "abcd"] → 回傳 Some("abcd")，v 變成 ["ab", "x", "abcd"]。"##,
        skeleton: r##"pub fn take_largest(v: &mut Vec<String>) -> Option<String> {
    todo!()
}"##,
        tests: r##"
fn sv(v: &[&str]) -> Vec<String> { v.iter().map(|s| s.to_string()).collect() }
#[test] fn basic() { let mut v = sv(&["ab", "abcd", "x", "abcd"]); assert_eq!(take_largest(&mut v), Some("abcd".to_string())); assert_eq!(v, sv(&["ab", "x", "abcd"])); }
#[test] fn empty() { let mut v: Vec<String> = vec![]; assert_eq!(take_largest(&mut v), None); }
#[test] fn repeat() { let mut v = sv(&["台積電", "ab", "鴻海"]); assert_eq!(take_largest(&mut v).as_deref(), Some("台積電")); assert_eq!(take_largest(&mut v).as_deref(), Some("ab")); assert_eq!(take_largest(&mut v).as_deref(), Some("鴻海")); assert!(v.is_empty()); }
"##,
        reference: r##"pub fn take_largest(v: &mut Vec<String>) -> Option<String> {
    let mut best: Option<(usize, usize)> = None;
    for (i, s) in v.iter().enumerate() {
        let n = s.chars().count();
        if best.is_none_or(|(_, m)| n > m) {
            best = Some((i, n));
        }
    }
    best.map(|(i, _)| v.remove(i))
}"##,
    },
    Task {
        id: "own-word-iter",
        topic: "所有權與借用",
        ask: r##"寫一個借用字串的迭代器：words(s) 回傳 WordIter，每次 next() 回傳下一個單字（用空白分開，連續空白當一個），單字要是 s 裡的切片（借用，不複製）；沒有了就回傳 None。結構裡的欄位可以自己改。"##,
        skeleton: r##"pub struct WordIter<'a> {
    rest: &'a str,
}

impl<'a> Iterator for WordIter<'a> {
    type Item = &'a str;
    fn next(&mut self) -> Option<&'a str> {
        todo!()
    }
}

pub fn words<'a>(s: &'a str) -> WordIter<'a> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(words("a  bb c").collect::<Vec<_>>(), vec!["a", "bb", "c"]); }
#[test] fn empty() { assert_eq!(words("").next(), None); assert_eq!(words("   ").next(), None); }
#[test] fn borrows() { let s = String::from(" 台積電 2330 "); let v: Vec<&str> = words(&s).collect(); assert_eq!(v, vec!["台積電", "2330"]); assert_eq!(v[0].as_ptr(), s[1..].as_ptr()); }
#[test] fn step() { let mut it = words("x y"); assert_eq!(it.next(), Some("x")); assert_eq!(it.next(), Some("y")); assert_eq!(it.next(), None); assert_eq!(it.next(), None); }
"##,
        reference: r##"pub struct WordIter<'a> {
    rest: &'a str,
}

impl<'a> Iterator for WordIter<'a> {
    type Item = &'a str;
    fn next(&mut self) -> Option<&'a str> {
        let s = self.rest.trim_start();
        if s.is_empty() {
            self.rest = s;
            return None;
        }
        let end = s.find(char::is_whitespace).unwrap_or(s.len());
        let (w, rest) = s.split_at(end);
        self.rest = rest;
        Some(w)
    }
}

pub fn words<'a>(s: &'a str) -> WordIter<'a> {
    WordIter { rest: s }
}"##,
    },
    // ───────────── 結構與列舉 ─────────────
    Task {
        id: "st-rect",
        topic: "結構與列舉",
        ask: r##"長方形：area() 回傳面積（寬 × 高）；is_square() 判斷是不是正方形（寬和高差的絕對值小於 1e-9 就算）；scale(k) 回傳寬、高都乘上 k 的新長方形，原本的不變。"##,
        skeleton: r##"#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn area(&self) -> f64 {
        todo!()
    }
    pub fn is_square(&self) -> bool {
        todo!()
    }
    pub fn scale(&self, k: f64) -> Rect {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn area() { assert!(close(Rect { w: 2.0, h: 3.5 }.area(), 7.0)); }
#[test] fn square() { assert!(Rect { w: 2.0, h: 2.0 }.is_square()); assert!(!Rect { w: 2.0, h: 2.1 }.is_square()); }
#[test] fn scale() { let r = Rect { w: 1.0, h: 2.0 }; let s = r.scale(3.0); assert_eq!(s, Rect { w: 3.0, h: 6.0 }); assert_eq!(r, Rect { w: 1.0, h: 2.0 }); }
"##,
        reference: r##"#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn area(&self) -> f64 {
        self.w * self.h
    }
    pub fn is_square(&self) -> bool {
        (self.w - self.h).abs() < 1e-9
    }
    pub fn scale(&self, k: f64) -> Rect {
        Rect { w: self.w * k, h: self.h * k }
    }
}"##,
    },
    Task {
        id: "st-light",
        topic: "結構與列舉",
        ask: r##"紅綠燈：next() 回傳下一個燈（紅 → 綠 → 黃 → 紅）；seconds() 回傳這個燈亮幾秒（紅 30、綠 25、黃 5）。"##,
        skeleton: r##"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Light {
    Red,
    Yellow,
    Green,
}

impl Light {
    pub fn next(self) -> Light {
        todo!()
    }
    pub fn seconds(&self) -> u32 {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn cycle() { assert_eq!(Light::Red.next(), Light::Green); assert_eq!(Light::Green.next(), Light::Yellow); assert_eq!(Light::Yellow.next(), Light::Red); }
#[test] fn seconds() { assert_eq!(Light::Red.seconds(), 30); assert_eq!(Light::Green.seconds(), 25); assert_eq!(Light::Yellow.seconds(), 5); }
#[test] fn full_cycle() { let mut l = Light::Red; let mut total = 0; for _ in 0..3 { total += l.seconds(); l = l.next(); } assert_eq!(total, 60); assert_eq!(l, Light::Red); }
"##,
        reference: r##"#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Light {
    Red,
    Yellow,
    Green,
}

impl Light {
    pub fn next(self) -> Light {
        match self {
            Light::Red => Light::Green,
            Light::Green => Light::Yellow,
            Light::Yellow => Light::Red,
        }
    }
    pub fn seconds(&self) -> u32 {
        match self {
            Light::Red => 30,
            Light::Green => 25,
            Light::Yellow => 5,
        }
    }
}"##,
    },
    Task {
        id: "st-shape",
        topic: "結構與列舉",
        ask: r##"三種形狀算面積：圓（半徑 r，用 std::f64::consts::PI）、正方形（邊長 side）、三角形（三邊 a、b、c，用海龍公式；三邊一定能組成三角形）。total_area 回傳一串形狀的面積總和。"##,
        skeleton: r##"pub enum Shape {
    Circle { r: f64 },
    Square { side: f64 },
    Triangle { a: f64, b: f64, c: f64 },
}

pub fn area(s: &Shape) -> f64 {
    todo!()
}

pub fn total_area(shapes: &[Shape]) -> f64 {
    todo!()
}"##,
        tests: r##"
#[test] fn circle() { assert!(close(area(&Shape::Circle { r: 2.0 }), 4.0 * std::f64::consts::PI)); }
#[test] fn square_triangle() { assert!(close(area(&Shape::Square { side: 3.0 }), 9.0)); assert!(close(area(&Shape::Triangle { a: 3.0, b: 4.0, c: 5.0 }), 6.0)); }
#[test] fn total() { let v = vec![Shape::Square { side: 1.0 }, Shape::Triangle { a: 3.0, b: 4.0, c: 5.0 }]; assert!(close(total_area(&v), 7.0)); assert!(close(total_area(&[]), 0.0)); }
"##,
        reference: r##"pub enum Shape {
    Circle { r: f64 },
    Square { side: f64 },
    Triangle { a: f64, b: f64, c: f64 },
}

pub fn area(s: &Shape) -> f64 {
    match s {
        Shape::Circle { r } => std::f64::consts::PI * r * r,
        Shape::Square { side } => side * side,
        Shape::Triangle { a, b, c } => {
            let p = (a + b + c) / 2.0;
            (p * (p - a) * (p - b) * (p - c)).sqrt()
        }
    }
}

pub fn total_area(shapes: &[Shape]) -> f64 {
    shapes.iter().map(area).sum()
}"##,
    },
    Task {
        id: "st-money",
        topic: "結構與列舉",
        ask: r##"金額顯示：Money 存的是「分」（cents，可以是負數）。實作 Display，顯示成 "$1,234.56" 的樣子：整數部分每三位加一個逗號，小數固定兩位；負數在最前面加減號，例如 "-$0.05"。"##,
        skeleton: r##"use std::fmt;

pub struct Money {
    pub cents: i64,
}

impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(Money { cents: 123456 }.to_string(), "$1,234.56"); assert_eq!(format!("{}", Money { cents: 0 }), "$0.00"); }
#[test] fn negative() { assert_eq!(Money { cents: -5 }.to_string(), "-$0.05"); assert_eq!(Money { cents: -100000 }.to_string(), "-$1,000.00"); }
#[test] fn big() { assert_eq!(Money { cents: 100000000 }.to_string(), "$1,000,000.00"); assert_eq!(Money { cents: 99999 }.to_string(), "$999.99"); }
"##,
        reference: r##"use std::fmt;

pub struct Money {
    pub cents: i64,
}

impl fmt::Display for Money {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        let neg = self.cents < 0;
        let c = self.cents.unsigned_abs();
        let digits = (c / 100).to_string();
        let mut int = String::new();
        for (i, ch) in digits.chars().enumerate() {
            if i > 0 && (digits.len() - i) % 3 == 0 {
                int.push(',');
            }
            int.push(ch);
        }
        write!(f, "{}${}.{:02}", if neg { "-" } else { "" }, int, c % 100)
    }
}"##,
    },
    Task {
        id: "st-stack-machine",
        topic: "結構與列舉",
        ask: r##"小小的堆疊機：從空的堆疊開始，照順序做每個指令。Push(n) 放一個數字；Add、Mul 拿出最上面兩個數字，放回它們的和、積；Neg 把最上面的數字變號；Dup 把最上面的數字再放一個。任何一步數字不夠就回傳 None；全部做完回傳最上面的數字（堆疊是空的回傳 None）。數字不會溢位。"##,
        skeleton: r##"pub enum Op {
    Push(i64),
    Add,
    Mul,
    Neg,
    Dup,
}

pub fn run(ops: &[Op]) -> Option<i64> {
    todo!()
}"##,
        tests: r##"
#[test] fn arithmetic() { assert_eq!(run(&[Op::Push(2), Op::Push(3), Op::Add, Op::Push(4), Op::Mul]), Some(20)); }
#[test] fn neg_dup() { assert_eq!(run(&[Op::Push(5), Op::Dup, Op::Mul, Op::Neg]), Some(-25)); }
#[test] fn underflow() { assert_eq!(run(&[Op::Push(1), Op::Add]), None); assert_eq!(run(&[Op::Neg]), None); assert_eq!(run(&[Op::Dup]), None); assert_eq!(run(&[]), None); }
#[test] fn leaves_top() { assert_eq!(run(&[Op::Push(1), Op::Push(2)]), Some(2)); }
"##,
        reference: r##"pub enum Op {
    Push(i64),
    Add,
    Mul,
    Neg,
    Dup,
}

pub fn run(ops: &[Op]) -> Option<i64> {
    let mut st: Vec<i64> = Vec::new();
    for op in ops {
        match op {
            Op::Push(n) => st.push(*n),
            Op::Add => {
                let b = st.pop()?;
                let a = st.pop()?;
                st.push(a + b);
            }
            Op::Mul => {
                let b = st.pop()?;
                let a = st.pop()?;
                st.push(a * b);
            }
            Op::Neg => {
                let a = st.pop()?;
                st.push(-a);
            }
            Op::Dup => {
                let a = *st.last()?;
                st.push(a);
            }
        }
    }
    st.last().copied()
}"##,
    },
    Task {
        id: "st-account",
        topic: "結構與列舉",
        ask: r##"銀行帳戶：new(balance) 開戶；deposit(amount) 存錢、withdraw(amount) 領錢，成功時回傳新的餘額；領的比餘額多時回傳 Err(TxError::Insufficient { need: 要領的金額, have: 目前餘額 })，餘額不變；freeze() 凍結以後，存錢和領錢都回傳 Err(TxError::Frozen)（先檢查凍結，再檢查餘額）；balance() 回傳目前餘額。欄位自己決定。"##,
        skeleton: r##"#[derive(Debug, PartialEq)]
pub enum TxError {
    Insufficient { need: u64, have: u64 },
    Frozen,
}

pub struct Account {
    // 欄位自己決定
}

impl Account {
    pub fn new(balance: u64) -> Account {
        todo!()
    }
    pub fn deposit(&mut self, amount: u64) -> Result<u64, TxError> {
        todo!()
    }
    pub fn withdraw(&mut self, amount: u64) -> Result<u64, TxError> {
        todo!()
    }
    pub fn freeze(&mut self) {
        todo!()
    }
    pub fn balance(&self) -> u64 {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn deposit_withdraw() { let mut a = Account::new(100); assert_eq!(a.deposit(50), Ok(150)); assert_eq!(a.withdraw(30), Ok(120)); assert_eq!(a.balance(), 120); }
#[test] fn insufficient() { let mut a = Account::new(10); assert_eq!(a.withdraw(11), Err(TxError::Insufficient { need: 11, have: 10 })); assert_eq!(a.balance(), 10); assert_eq!(a.withdraw(10), Ok(0)); }
#[test] fn frozen() { let mut a = Account::new(10); a.freeze(); assert_eq!(a.deposit(1), Err(TxError::Frozen)); assert_eq!(a.withdraw(100), Err(TxError::Frozen)); assert_eq!(a.balance(), 10); }
"##,
        reference: r##"#[derive(Debug, PartialEq)]
pub enum TxError {
    Insufficient { need: u64, have: u64 },
    Frozen,
}

pub struct Account {
    balance: u64,
    frozen: bool,
}

impl Account {
    pub fn new(balance: u64) -> Account {
        Account { balance, frozen: false }
    }
    pub fn deposit(&mut self, amount: u64) -> Result<u64, TxError> {
        if self.frozen {
            return Err(TxError::Frozen);
        }
        self.balance += amount;
        Ok(self.balance)
    }
    pub fn withdraw(&mut self, amount: u64) -> Result<u64, TxError> {
        if self.frozen {
            return Err(TxError::Frozen);
        }
        if amount > self.balance {
            return Err(TxError::Insufficient { need: amount, have: self.balance });
        }
        self.balance -= amount;
        Ok(self.balance)
    }
    pub fn freeze(&mut self) {
        self.frozen = true;
    }
    pub fn balance(&self) -> u64 {
        self.balance
    }
}"##,
    },
    // ───────────── 特徵與泛型 ─────────────
    Task {
        id: "gen-largest",
        topic: "特徵與泛型",
        ask: r##"泛型函式：回傳切片裡最大的元素（用 PartialOrd 比較）；最大的有好幾個時回傳哪一個都可以；空的切片回傳 None。整數、浮點數、字元都要能用。"##,
        skeleton: r##"pub fn largest<T: PartialOrd + Copy>(v: &[T]) -> Option<T> {
    todo!()
}"##,
        tests: r##"
#[test] fn ints() { assert_eq!(largest(&[3, 7, 2]), Some(7)); assert_eq!(largest(&[-1i64]), Some(-1)); }
#[test] fn floats_chars() { assert_eq!(largest(&[1.5, -2.0, 0.3]), Some(1.5)); assert_eq!(largest(&['a', 'z', 'm']), Some('z')); }
#[test] fn empty() { assert_eq!(largest::<u8>(&[]), None); }
"##,
        reference: r##"pub fn largest<T: PartialOrd + Copy>(v: &[T]) -> Option<T> {
    let mut it = v.iter().copied();
    let mut best = it.next()?;
    for x in it {
        if x > best {
            best = x;
        }
    }
    Some(best)
}"##,
    },
    Task {
        id: "gen-describe",
        topic: "特徵與泛型",
        ask: r##"替兩種型別實作 Describe 特徵：Stock 顯示成 "代號 @ 價格"，價格固定兩位小數，例如 "2330 @ 1050.00"；i32 顯示成 "整數 5"。describe_all 把一串 &dyn Describe 的說明用 ", " 接起來（沒有東西時是空字串）。"##,
        skeleton: r##"pub trait Describe {
    fn describe(&self) -> String;
}

pub struct Stock {
    pub code: String,
    pub price: f64,
}

impl Describe for Stock {
    fn describe(&self) -> String {
        todo!()
    }
}

impl Describe for i32 {
    fn describe(&self) -> String {
        todo!()
    }
}

pub fn describe_all(items: &[&dyn Describe]) -> String {
    todo!()
}"##,
        tests: r##"
#[test] fn stock() { assert_eq!(Stock { code: "2330".into(), price: 1050.0 }.describe(), "2330 @ 1050.00"); assert_eq!(Stock { code: "0050".into(), price: 187.456 }.describe(), "0050 @ 187.46"); }
#[test] fn int() { assert_eq!(5.describe(), "整數 5"); assert_eq!((-3).describe(), "整數 -3"); }
#[test] fn all() { let s = Stock { code: "2317".into(), price: 200.5 }; assert_eq!(describe_all(&[&s, &7]), "2317 @ 200.50, 整數 7"); assert_eq!(describe_all(&[]), ""); }
"##,
        reference: r##"pub trait Describe {
    fn describe(&self) -> String;
}

pub struct Stock {
    pub code: String,
    pub price: f64,
}

impl Describe for Stock {
    fn describe(&self) -> String {
        format!("{} @ {:.2}", self.code, self.price)
    }
}

impl Describe for i32 {
    fn describe(&self) -> String {
        format!("整數 {self}")
    }
}

pub fn describe_all(items: &[&dyn Describe]) -> String {
    items.iter().map(|x| x.describe()).collect::<Vec<_>>().join(", ")
}"##,
    },
    Task {
        id: "gen-vector-ops",
        topic: "特徵與泛型",
        ask: r##"二維向量：實作 + 和 −（各分量相加、相減）、乘一個 f64（各分量乘上它，寫成 v * 2.0）、dot（內積）、len（長度）。"##,
        skeleton: r##"use std::ops::{Add, Mul, Sub};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

impl Add for V2 {
    type Output = V2;
    fn add(self, o: V2) -> V2 {
        todo!()
    }
}

impl Sub for V2 {
    type Output = V2;
    fn sub(self, o: V2) -> V2 {
        todo!()
    }
}

impl Mul<f64> for V2 {
    type Output = V2;
    fn mul(self, k: f64) -> V2 {
        todo!()
    }
}

impl V2 {
    pub fn dot(self, o: V2) -> f64 {
        todo!()
    }
    pub fn len(self) -> f64 {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn ops() { let a = V2 { x: 1.0, y: 2.0 }; let b = V2 { x: 3.0, y: -1.0 }; assert_eq!(a + b, V2 { x: 4.0, y: 1.0 }); assert_eq!(a - b, V2 { x: -2.0, y: 3.0 }); assert_eq!(a * 2.0, V2 { x: 2.0, y: 4.0 }); }
#[test] fn dot_len() { let a = V2 { x: 3.0, y: 4.0 }; assert!(close(a.len(), 5.0)); assert!(close(a.dot(V2 { x: 2.0, y: -1.0 }), 2.0)); }
#[test] fn chain() { let a = V2 { x: 1.0, y: 1.0 }; assert_eq!((a + a) * 0.5 - a, V2 { x: 0.0, y: 0.0 }); }
"##,
        reference: r##"use std::ops::{Add, Mul, Sub};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct V2 {
    pub x: f64,
    pub y: f64,
}

impl Add for V2 {
    type Output = V2;
    fn add(self, o: V2) -> V2 {
        V2 { x: self.x + o.x, y: self.y + o.y }
    }
}

impl Sub for V2 {
    type Output = V2;
    fn sub(self, o: V2) -> V2 {
        V2 { x: self.x - o.x, y: self.y - o.y }
    }
}

impl Mul<f64> for V2 {
    type Output = V2;
    fn mul(self, k: f64) -> V2 {
        V2 { x: self.x * k, y: self.y * k }
    }
}

impl V2 {
    pub fn dot(self, o: V2) -> f64 {
        self.x * o.x + self.y * o.y
    }
    pub fn len(self) -> f64 {
        self.dot(self).sqrt()
    }
}"##,
    },
    Task {
        id: "gen-stats",
        topic: "特徵與泛型",
        ask: r##"泛型的統計：Stats::new(items) 存一串數字（任何能轉成 f64 的型別，例如 i32、u8、f32）；mean() 回傳平均、max() 回傳最大值，都轉成 f64；沒有數字時回傳 None。欄位可以自己改。"##,
        skeleton: r##"pub struct Stats<T> {
    items: Vec<T>,
}

impl<T: Into<f64> + Copy> Stats<T> {
    pub fn new(items: Vec<T>) -> Self {
        todo!()
    }
    pub fn mean(&self) -> Option<f64> {
        todo!()
    }
    pub fn max(&self) -> Option<f64> {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn ints() { let s = Stats::new(vec![1i32, 2, 3, 6]); assert_eq!(s.mean(), Some(3.0)); assert_eq!(s.max(), Some(6.0)); }
#[test] fn floats() { let s = Stats::new(vec![1.5f32, -2.5]); assert_eq!(s.mean(), Some(-0.5)); assert_eq!(s.max(), Some(1.5)); }
#[test] fn empty() { let s: Stats<u8> = Stats::new(vec![]); assert_eq!(s.mean(), None); assert_eq!(s.max(), None); }
#[test] fn negative_max() { assert_eq!(Stats::new(vec![-5i32, -2, -9]).max(), Some(-2.0)); }
"##,
        reference: r##"pub struct Stats<T> {
    items: Vec<T>,
}

impl<T: Into<f64> + Copy> Stats<T> {
    pub fn new(items: Vec<T>) -> Self {
        Stats { items }
    }
    pub fn mean(&self) -> Option<f64> {
        if self.items.is_empty() {
            return None;
        }
        Some(self.items.iter().map(|x| (*x).into()).sum::<f64>() / self.items.len() as f64)
    }
    pub fn max(&self) -> Option<f64> {
        self.items.iter().map(|x| (*x).into()).fold(None, |m: Option<f64>, x| Some(m.map_or(x, |m| m.max(x))))
    }
}"##,
    },
    Task {
        id: "gen-fib-iter",
        topic: "特徵與泛型",
        ask: r##"費氏數列的迭代器：fib() 回傳一個 Iterator<Item = u64>，依序給 0, 1, 1, 2, 3, 5, 8…；下一個數字超過 u64 能放的範圍時就結束（回傳 None），不能 panic。最後一個是 12200160415121876738。結構的欄位自己決定。"##,
        skeleton: r##"pub struct Fib {
    // 欄位自己決定
}

impl Iterator for Fib {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        todo!()
    }
}

pub fn fib() -> Fib {
    todo!()
}"##,
        tests: r##"
#[test] fn first_ten() { assert_eq!(fib().take(10).collect::<Vec<_>>(), vec![0, 1, 1, 2, 3, 5, 8, 13, 21, 34]); }
#[test] fn ends_without_panic() { assert_eq!(fib().count(), 94); assert_eq!(fib().last(), Some(12200160415121876738)); }
#[test] fn adapters() { assert_eq!(fib().skip(20).next(), Some(6765)); assert_eq!(fib().filter(|x| x % 2 == 0).take(4).collect::<Vec<_>>(), vec![0, 2, 8, 34]); }
"##,
        reference: r##"pub struct Fib {
    a: Option<u64>,
    b: Option<u64>,
}

impl Iterator for Fib {
    type Item = u64;
    fn next(&mut self) -> Option<u64> {
        let a = self.a?;
        self.a = self.b;
        self.b = self.b.and_then(|b| a.checked_add(b));
        Some(a)
    }
}

pub fn fib() -> Fib {
    Fib { a: Some(0), b: Some(1) }
}"##,
    },
    Task {
        id: "gen-signals",
        topic: "特徵與泛型",
        ask: r##"訊號：Signal 特徵有 value（用價格序列算一個數字）和 name。LastPrice 的 value 是最後一個價格（沒有價格時是 0.0），name 是 "last"。Average { n } 的 value 是最後 n 個價格的平均（價格少於 n 個就用全部；沒有價格或 n 是 0 時是 0.0），name 是 "avg" 加上 n，例如 "avg5"。best 回傳 value 最大的那個訊號的 name；一樣大時取前面的；沒有訊號時回傳 None。"##,
        skeleton: r##"pub trait Signal {
    fn value(&self, prices: &[f64]) -> f64;
    fn name(&self) -> String;
}

pub struct LastPrice;

pub struct Average {
    pub n: usize,
}

impl Signal for LastPrice {
    fn value(&self, prices: &[f64]) -> f64 {
        todo!()
    }
    fn name(&self) -> String {
        todo!()
    }
}

impl Signal for Average {
    fn value(&self, prices: &[f64]) -> f64 {
        todo!()
    }
    fn name(&self) -> String {
        todo!()
    }
}

pub fn best(signals: &[Box<dyn Signal>], prices: &[f64]) -> Option<String> {
    todo!()
}"##,
        tests: r##"
#[test] fn values() { let p = [10.0, 12.0, 11.0, 15.0]; assert!(close(LastPrice.value(&p), 15.0)); assert!(close(Average { n: 2 }.value(&p), 13.0)); assert!(close(Average { n: 10 }.value(&p), 12.0)); assert!(close(Average { n: 0 }.value(&p), 0.0)); assert!(close(LastPrice.value(&[]), 0.0)); }
#[test] fn names() { assert_eq!(LastPrice.name(), "last"); assert_eq!(Average { n: 5 }.name(), "avg5"); }
#[test] fn best_pick() { let s: Vec<Box<dyn Signal>> = vec![Box::new(Average { n: 3 }), Box::new(LastPrice), Box::new(Average { n: 1 })]; assert_eq!(best(&s, &[1.0, 2.0, 9.0]), Some("last".to_string())); assert_eq!(best(&s, &[9.0, 2.0, 1.0]), Some("avg3".to_string())); assert_eq!(best(&[], &[1.0]), None); }
"##,
        reference: r##"pub trait Signal {
    fn value(&self, prices: &[f64]) -> f64;
    fn name(&self) -> String;
}

pub struct LastPrice;

pub struct Average {
    pub n: usize,
}

impl Signal for LastPrice {
    fn value(&self, prices: &[f64]) -> f64 {
        prices.last().copied().unwrap_or(0.0)
    }
    fn name(&self) -> String {
        "last".to_string()
    }
}

impl Signal for Average {
    fn value(&self, prices: &[f64]) -> f64 {
        if self.n == 0 || prices.is_empty() {
            return 0.0;
        }
        let w = &prices[prices.len().saturating_sub(self.n)..];
        w.iter().sum::<f64>() / w.len() as f64
    }
    fn name(&self) -> String {
        format!("avg{}", self.n)
    }
}

pub fn best(signals: &[Box<dyn Signal>], prices: &[f64]) -> Option<String> {
    let mut best: Option<(f64, String)> = None;
    for s in signals {
        let v = s.value(prices);
        if best.as_ref().is_none_or(|(b, _)| v > *b) {
            best = Some((v, s.name()));
        }
    }
    best.map(|(_, n)| n)
}"##,
    },
    // ───────────── 迭代器與閉包 ─────────────
    Task {
        id: "it-odd-squares",
        topic: "迭代器與閉包",
        ask: r##"把奇數的平方加起來（負的奇數也算）。用迭代器寫（filter、map、sum）。例如 [1, 2, 3, -5] → 1 + 9 + 25 = 35。"##,
        skeleton: r##"pub fn sum_of_squares_of_odds(v: &[i64]) -> i64 {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(sum_of_squares_of_odds(&[1, 2, 3, -5]), 35); }
#[test] fn none() { assert_eq!(sum_of_squares_of_odds(&[2, 4, 0]), 0); assert_eq!(sum_of_squares_of_odds(&[]), 0); }
#[test] fn negative_odd() { assert_eq!(sum_of_squares_of_odds(&[-1, -3]), 10); }
"##,
        reference: r##"pub fn sum_of_squares_of_odds(v: &[i64]) -> i64 {
    v.iter().filter(|x| *x % 2 != 0).map(|x| x * x).sum()
}"##,
    },
    Task {
        id: "it-moving-average",
        topic: "迭代器與閉包",
        ask: r##"N 日移動平均：回傳的第 i 個（從 0 開始）是 prices[i] 到 prices[i + n − 1] 這 n 個價格的平均，長度是 prices.len() − n + 1。n 是 0 或比價格的數量多時回傳空的 Vec。例如 [1, 2, 3, 4]、n = 2 → [1.5, 2.5, 3.5]。"##,
        skeleton: r##"pub fn moving_average(prices: &[f64], n: usize) -> Vec<f64> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { let r = moving_average(&[1.0, 2.0, 3.0, 4.0], 2); assert_eq!(r.len(), 3); assert!(close(r[0], 1.5) && close(r[1], 2.5) && close(r[2], 3.5)); }
#[test] fn whole() { let r = moving_average(&[10.0, 20.0, 60.0], 3); assert_eq!(r.len(), 1); assert!(close(r[0], 30.0)); }
#[test] fn edges() { assert!(moving_average(&[1.0], 0).is_empty()); assert!(moving_average(&[1.0, 2.0], 3).is_empty()); assert!(moving_average(&[], 1).is_empty()); }
"##,
        reference: r##"pub fn moving_average(prices: &[f64], n: usize) -> Vec<f64> {
    if n == 0 || n > prices.len() {
        return Vec::new();
    }
    prices.windows(n).map(|w| w.iter().sum::<f64>() / n as f64).collect()
}"##,
    },
    Task {
        id: "it-closures",
        topic: "迭代器與閉包",
        ask: r##"閉包：make_adder(n) 回傳一個函式，把輸入加上 n；compose(f, g) 回傳一個新函式，先做 f 再做 g，也就是 g(f(x))。"##,
        skeleton: r##"pub fn make_adder(n: i32) -> impl Fn(i32) -> i32 {
    move |x| {
        let _ = (n, x);
        todo!()
    }
}

pub fn compose<F, G>(f: F, g: G) -> impl Fn(i32) -> i32
where
    F: Fn(i32) -> i32,
    G: Fn(i32) -> i32,
{
    move |x| {
        let _ = (&f, &g, x);
        todo!()
    }
}"##,
        tests: r##"
#[test] fn adder() { let add5 = make_adder(5); assert_eq!(add5(1), 6); assert_eq!(add5(-5), 0); }
#[test] fn composes() { let h = compose(make_adder(1), |x| x * 10); assert_eq!(h(2), 30); let h2 = compose(|x| x * 10, make_adder(1)); assert_eq!(h2(2), 21); }
#[test] fn reuse() { let h = compose(make_adder(2), make_adder(3)); assert_eq!((0..3).map(&h).collect::<Vec<_>>(), vec![5, 6, 7]); }
"##,
        reference: r##"pub fn make_adder(n: i32) -> impl Fn(i32) -> i32 {
    move |x| x + n
}

pub fn compose<F, G>(f: F, g: G) -> impl Fn(i32) -> i32
where
    F: Fn(i32) -> i32,
    G: Fn(i32) -> i32,
{
    move |x| g(f(x))
}"##,
    },
    Task {
        id: "it-max-drawdown",
        topic: "迭代器與閉包",
        ask: r##"最大回撤：從之前出現過的最高價，跌到之後某一天的價格，跌掉的最大比例（例如從 100 跌到 80 是 0.2）。回傳 0 到 1 之間的數；一直沒有跌過、或價格少於 2 個時回傳 0.0。價格都大於 0。例如 [100, 120, 90, 130, 65] → (130 − 65) ÷ 130 = 0.5。"##,
        skeleton: r##"pub fn max_drawdown(prices: &[f64]) -> f64 {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert!(close(max_drawdown(&[100.0, 120.0, 90.0, 130.0, 65.0]), 0.5)); }
#[test] fn earlier_drop_bigger() { assert!(close(max_drawdown(&[100.0, 50.0, 60.0, 70.0, 66.0]), 0.5)); assert!(close(max_drawdown(&[100.0, 80.0, 200.0, 190.0]), 0.2)); }
#[test] fn none() { assert!(close(max_drawdown(&[1.0, 2.0, 3.0]), 0.0)); assert!(close(max_drawdown(&[5.0]), 0.0)); assert!(close(max_drawdown(&[]), 0.0)); }
"##,
        reference: r##"pub fn max_drawdown(prices: &[f64]) -> f64 {
    let mut peak = f64::MIN;
    let mut worst = 0.0f64;
    for &p in prices {
        peak = peak.max(p);
        worst = worst.max((peak - p) / peak);
    }
    worst
}"##,
    },
    Task {
        id: "it-count-by",
        topic: "迭代器與閉包",
        ask: r##"依照 key 分組數數量：key 是一個閉包，從每個元素算出它的組別；回傳 (組別, 數量) 的 Vec，依組別由小到大排好。例如數字依奇偶分組、單字依第一個字母分組。"##,
        skeleton: r##"pub fn count_by<T, K, F>(items: &[T], key: F) -> Vec<(K, usize)>
where
    F: Fn(&T) -> K,
    K: Ord,
{
    todo!()
}"##,
        tests: r##"
#[test] fn parity() { assert_eq!(count_by(&[1, 2, 3, 4, 5], |x| x % 2), vec![(0, 2), (1, 3)]); }
#[test] fn first_letter() { let w = ["apple", "avocado", "banana", "cherry", "blueberry"]; assert_eq!(count_by(&w, |s| s.chars().next().unwrap()), vec![('a', 2), ('b', 2), ('c', 1)]); }
#[test] fn empty_and_strings() { assert!(count_by(&Vec::<i32>::new(), |x| *x).is_empty()); let v = vec!["2330".to_string(), "2317".to_string(), "2330".to_string()]; assert_eq!(count_by(&v, |s| s.clone()), vec![("2317".to_string(), 1), ("2330".to_string(), 2)]); }
"##,
        reference: r##"use std::collections::BTreeMap;

pub fn count_by<T, K, F>(items: &[T], key: F) -> Vec<(K, usize)>
where
    F: Fn(&T) -> K,
    K: Ord,
{
    let mut m: BTreeMap<K, usize> = BTreeMap::new();
    for x in items {
        *m.entry(key(x)).or_insert(0) += 1;
    }
    m.into_iter().collect()
}"##,
    },
    Task {
        id: "it-streaks",
        topic: "迭代器與閉包",
        ask: r##"最長連漲和連跌：比前一天高算漲一天、比前一天低算跌一天；一樣就中斷（連漲和連跌都從 0 重新算）。回傳 (最長連漲天數, 最長連跌天數)。例如 [1, 2, 3, 2, 1, 0, 0, 1] → (2, 3)。"##,
        skeleton: r##"pub fn streaks(prices: &[f64]) -> (usize, usize) {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(streaks(&[1.0, 2.0, 3.0, 2.0, 1.0, 0.0, 0.0, 1.0]), (2, 3)); }
#[test] fn flat_breaks() { assert_eq!(streaks(&[1.0, 2.0, 2.0, 3.0, 4.0]), (2, 0)); assert_eq!(streaks(&[5.0, 4.0, 4.0, 3.0]), (0, 1)); }
#[test] fn short() { assert_eq!(streaks(&[]), (0, 0)); assert_eq!(streaks(&[3.0]), (0, 0)); }
#[test] fn alternating() { assert_eq!(streaks(&[1.0, 2.0, 1.0, 2.0, 1.0]), (1, 1)); }
"##,
        reference: r##"pub fn streaks(prices: &[f64]) -> (usize, usize) {
    let (mut up, mut down, mut best_up, mut best_down) = (0, 0, 0, 0);
    for w in prices.windows(2) {
        if w[1] > w[0] {
            up += 1;
            down = 0;
        } else if w[1] < w[0] {
            down += 1;
            up = 0;
        } else {
            up = 0;
            down = 0;
        }
        best_up = best_up.max(up);
        best_down = best_down.max(down);
    }
    (best_up, best_down)
}"##,
    },
    // ───────────── 錯誤處理 ─────────────
    Task {
        id: "err-parse-sum",
        topic: "錯誤處理",
        ask: r##"把用逗號分開的整數加起來，每個數字前後可能有空白。只要有一段不是整數（包括空的段落），就回傳那一段的解析錯誤（std::num::ParseIntError）。用 ? 寫。例如 "1, 2,3" → Ok(6)，"1,x" → Err(...)。"##,
        skeleton: r##"use std::num::ParseIntError;

pub fn parse_sum(s: &str) -> Result<i64, ParseIntError> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { assert_eq!(parse_sum("1, 2,3"), Ok(6)); assert_eq!(parse_sum(" -4 "), Ok(-4)); }
#[test] fn bad() { assert!(parse_sum("1,x").is_err()); assert!(parse_sum("1,,2").is_err()); assert!(parse_sum("").is_err()); }
#[test] fn error_kind() { let e = parse_sum("7, 2.5").unwrap_err(); assert_eq!(e, "2.5".parse::<i64>().unwrap_err()); }
"##,
        reference: r##"use std::num::ParseIntError;

pub fn parse_sum(s: &str) -> Result<i64, ParseIntError> {
    let mut total = 0;
    for part in s.split(',') {
        total += part.trim().parse::<i64>()?;
    }
    Ok(total)
}"##,
    },
    Task {
        id: "err-safe-div",
        topic: "錯誤處理",
        ask: r##"安全的整數除法：b 是 0、或結果會溢位（i32::MIN 除以 −1）時回傳 None；其他回傳 Some(a / b)（Rust 的整數除法，往 0 捨去）。"##,
        skeleton: r##"pub fn safe_div(a: i32, b: i32) -> Option<i32> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { assert_eq!(safe_div(7, 2), Some(3)); assert_eq!(safe_div(-7, 2), Some(-3)); }
#[test] fn zero() { assert_eq!(safe_div(1, 0), None); }
#[test] fn overflow() { assert_eq!(safe_div(i32::MIN, -1), None); assert_eq!(safe_div(i32::MIN, 1), Some(i32::MIN)); }
"##,
        reference: r##"pub fn safe_div(a: i32, b: i32) -> Option<i32> {
    a.checked_div(b)
}"##,
    },
    Task {
        id: "err-parse-price",
        topic: "錯誤處理",
        ask: r##"解析價格：先去掉前後空白。空的回傳 Err(PriceError::Empty)；不能轉成 f64 時回傳 Err(PriceError::NotNumber(去掉空白後的字串))；是負數時回傳 Err(PriceError::Negative(那個數))；其他回傳 Ok(價格)（0 也可以）。"##,
        skeleton: r##"#[derive(Debug, PartialEq)]
pub enum PriceError {
    Empty,
    NotNumber(String),
    Negative(f64),
}

pub fn parse_price(s: &str) -> Result<f64, PriceError> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { assert_eq!(parse_price(" 1050.5 "), Ok(1050.5)); assert_eq!(parse_price("0"), Ok(0.0)); }
#[test] fn empty() { assert_eq!(parse_price("   "), Err(PriceError::Empty)); assert_eq!(parse_price(""), Err(PriceError::Empty)); }
#[test] fn not_number() { assert_eq!(parse_price(" 12a "), Err(PriceError::NotNumber("12a".to_string()))); }
#[test] fn negative() { assert_eq!(parse_price("-3.5"), Err(PriceError::Negative(-3.5))); }
"##,
        reference: r##"#[derive(Debug, PartialEq)]
pub enum PriceError {
    Empty,
    NotNumber(String),
    Negative(f64),
}

pub fn parse_price(s: &str) -> Result<f64, PriceError> {
    let t = s.trim();
    if t.is_empty() {
        return Err(PriceError::Empty);
    }
    let v: f64 = t.parse().map_err(|_| PriceError::NotNumber(t.to_string()))?;
    if v < 0.0 {
        return Err(PriceError::Negative(v));
    }
    Ok(v)
}"##,
    },
    Task {
        id: "err-read-config",
        topic: "錯誤處理",
        ask: r##"從很多行的設定文字找出 host 和 port：每行去掉前後空白後，用第一個等號分成鍵和值，鍵和值都去掉前後空白；鍵是 host 的是主機、鍵是 port 的是埠號，其他行略過；同一個鍵出現好幾次時用最後一個。回傳 Ok((host, port))。少了 host 回傳 Err("missing host")；有 host 但少了 port 回傳 Err("missing port")；port 不是 0～65535 的整數回傳 Err("bad port")。錯誤訊息要一模一樣。"##,
        skeleton: r##"pub fn read_config(text: &str) -> Result<(String, u16), String> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { assert_eq!(read_config("# 設定\nhost = example.org\nport=8080\n"), Ok(("example.org".to_string(), 8080))); }
#[test] fn last_wins() { assert_eq!(read_config("host=a\nport=1\nhost=b"), Ok(("b".to_string(), 1))); }
#[test] fn missing() { assert_eq!(read_config("port=80"), Err("missing host".to_string())); assert_eq!(read_config("host=x"), Err("missing port".to_string())); assert_eq!(read_config(""), Err("missing host".to_string())); }
#[test] fn bad_port() { assert_eq!(read_config("host=x\nport=70000"), Err("bad port".to_string())); assert_eq!(read_config("host=x\nport=abc"), Err("bad port".to_string())); }
"##,
        reference: r##"pub fn read_config(text: &str) -> Result<(String, u16), String> {
    let (mut host, mut port) = (None, None);
    for line in text.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            match k.trim() {
                "host" => host = Some(v.trim().to_string()),
                "port" => port = Some(v.trim().to_string()),
                _ => {}
            }
        }
    }
    let host = host.ok_or("missing host")?;
    let port = port.ok_or("missing port")?.parse::<u16>().map_err(|_| "bad port")?;
    Ok((host, port))
}"##,
    },
    Task {
        id: "err-app-error",
        topic: "錯誤處理",
        ask: r##"自己的錯誤型別：parse_percent 把字串（去掉前後空白）轉成 0～100 的百分比。不是整數時，用 ? 把 std::num::ParseIntError 自動轉成 AppError::Parse（要實作 From）；是整數但不在 0～100 時回傳 AppError::Range(那個數)。另外實作 Display：Parse 顯示 "parse error: " 加上原本的錯誤訊息；Range(n) 顯示 "out of range: n"。"##,
        skeleton: r##"use std::fmt;
use std::num::ParseIntError;

#[derive(Debug)]
pub enum AppError {
    Parse(ParseIntError),
    Range(i64),
}

impl From<ParseIntError> for AppError {
    fn from(e: ParseIntError) -> Self {
        todo!()
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        todo!()
    }
}

pub fn parse_percent(s: &str) -> Result<u8, AppError> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { assert_eq!(parse_percent(" 42 ").unwrap(), 42); assert_eq!(parse_percent("0").unwrap(), 0); assert_eq!(parse_percent("100").unwrap(), 100); }
#[test] fn range() { match parse_percent("150") { Err(AppError::Range(150)) => {} other => panic!("{other:?}") } assert_eq!(parse_percent("-1").unwrap_err().to_string(), "out of range: -1"); }
#[test] fn parse() { let e = parse_percent("4x").unwrap_err(); assert!(matches!(e, AppError::Parse(_))); let want = format!("parse error: {}", "4x".parse::<i64>().unwrap_err()); assert_eq!(e.to_string(), want); }
#[test] fn from_works() { let e: AppError = "z".parse::<i64>().unwrap_err().into(); assert!(matches!(e, AppError::Parse(_))); }
"##,
        reference: r##"use std::fmt;
use std::num::ParseIntError;

#[derive(Debug)]
pub enum AppError {
    Parse(ParseIntError),
    Range(i64),
}

impl From<ParseIntError> for AppError {
    fn from(e: ParseIntError) -> Self {
        AppError::Parse(e)
    }
}

impl fmt::Display for AppError {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result {
        match self {
            AppError::Parse(e) => write!(f, "parse error: {e}"),
            AppError::Range(n) => write!(f, "out of range: {n}"),
        }
    }
}

pub fn parse_percent(s: &str) -> Result<u8, AppError> {
    let n: i64 = s.trim().parse()?;
    if !(0..=100).contains(&n) {
        return Err(AppError::Range(n));
    }
    Ok(n as u8)
}"##,
    },
    Task {
        id: "err-parse-trades",
        topic: "錯誤處理",
        ask: r##"解析交易紀錄：每行是 "代號,股數,價格"（各欄前後可能有空白），空白行略過。全部正確時回傳 Ok(每行的 (代號, 股數, 價格))。遇到第一個有錯的行就回傳 Err，訊息要一模一樣（N 是行號，從 1 開始算，空白行也算行號）：欄位不是 3 個 → "line N: expected 3 fields"；股數不是整數（i64）→ "line N: bad shares"；價格不是數字（f64）→ "line N: bad price"。"##,
        skeleton: r##"pub fn parse_trades(text: &str) -> Result<Vec<(String, i64, f64)>, String> {
    todo!()
}"##,
        tests: r##"
#[test] fn ok() { let r = parse_trades("2330, 1000, 1050.5\n\n2317,-200,200").unwrap(); assert_eq!(r, vec![("2330".to_string(), 1000, 1050.5), ("2317".to_string(), -200, 200.0)]); }
#[test] fn fields() { assert_eq!(parse_trades("2330,1\n"), Err("line 1: expected 3 fields".to_string())); assert_eq!(parse_trades("a,1,2\n\na,1,2,3"), Err("line 3: expected 3 fields".to_string())); }
#[test] fn bad_numbers() { assert_eq!(parse_trades("a,1.5,2"), Err("line 1: bad shares".to_string())); assert_eq!(parse_trades("a,1,2\nb,2,x"), Err("line 2: bad price".to_string())); }
#[test] fn empty() { assert_eq!(parse_trades(""), Ok(vec![])); assert_eq!(parse_trades("  \n  "), Ok(vec![])); }
"##,
        reference: r##"pub fn parse_trades(text: &str) -> Result<Vec<(String, i64, f64)>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let n = i + 1;
        if line.trim().is_empty() {
            continue;
        }
        let f: Vec<&str> = line.split(',').map(|x| x.trim()).collect();
        if f.len() != 3 {
            return Err(format!("line {n}: expected 3 fields"));
        }
        let shares: i64 = f[1].parse().map_err(|_| format!("line {n}: bad shares"))?;
        let price: f64 = f[2].parse().map_err(|_| format!("line {n}: bad price"))?;
        out.push((f[0].to_string(), shares, price));
    }
    Ok(out)
}"##,
    },
    // ───────────── 智慧指標與並行 ─────────────
    Task {
        id: "ptr-box-list",
        topic: "智慧指標與並行",
        ask: r##"用 Box 做的連結串列：from_slice 把切片變成串列（第一個元素在最前面）；sum 回傳全部加起來；to_vec 照順序變回 Vec。"##,
        skeleton: r##"#[derive(Debug, PartialEq)]
pub enum List {
    Cons(i32, Box<List>),
    Nil,
}

pub fn from_slice(v: &[i32]) -> List {
    todo!()
}

pub fn sum(l: &List) -> i32 {
    todo!()
}

pub fn to_vec(l: &List) -> Vec<i32> {
    todo!()
}"##,
        tests: r##"
#[test] fn build() { assert_eq!(from_slice(&[1, 2]), List::Cons(1, Box::new(List::Cons(2, Box::new(List::Nil))))); assert_eq!(from_slice(&[]), List::Nil); }
#[test] fn sums() { assert_eq!(sum(&from_slice(&[1, 2, 3])), 6); assert_eq!(sum(&List::Nil), 0); }
#[test] fn round_trip() { let v: Vec<i32> = (1..=50).collect(); assert_eq!(to_vec(&from_slice(&v)), v); }
"##,
        reference: r##"#[derive(Debug, PartialEq)]
pub enum List {
    Cons(i32, Box<List>),
    Nil,
}

pub fn from_slice(v: &[i32]) -> List {
    v.iter().rev().fold(List::Nil, |acc, x| List::Cons(*x, Box::new(acc)))
}

pub fn sum(l: &List) -> i32 {
    match l {
        List::Cons(x, rest) => x + sum(rest),
        List::Nil => 0,
    }
}

pub fn to_vec(l: &List) -> Vec<i32> {
    let mut out = Vec::new();
    let mut cur = l;
    while let List::Cons(x, rest) = cur {
        out.push(*x);
        cur = rest;
    }
    out
}"##,
    },
    Task {
        id: "ptr-parallel-sum",
        topic: "智慧指標與並行",
        ask: r##"用執行緒平行加總：把 v 分成 parts 段（parts 是 0 時當 1 段；比元素多時，最多一個元素一段），每段開一個 std::thread 加總，最後把各段的和加起來回傳。v 是空的回傳 0。"##,
        skeleton: r##"pub fn parallel_sum(v: Vec<i64>, parts: usize) -> i64 {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(parallel_sum((1..=100).collect(), 4), 5050); assert_eq!(parallel_sum((1..=10).collect(), 3), 55); }
#[test] fn edges() { assert_eq!(parallel_sum(vec![], 3), 0); assert_eq!(parallel_sum(vec![5], 8), 5); assert_eq!(parallel_sum(vec![1, 2, 3], 0), 6); }
#[test] fn big() { let v: Vec<i64> = (0..100_000).collect(); assert_eq!(parallel_sum(v, 7), 4_999_950_000); }
"##,
        reference: r##"pub fn parallel_sum(v: Vec<i64>, parts: usize) -> i64 {
    if v.is_empty() {
        return 0;
    }
    let parts = parts.max(1).min(v.len());
    let size = v.len().div_ceil(parts);
    let handles: Vec<_> = v
        .chunks(size)
        .map(|c| {
            let c = c.to_vec();
            std::thread::spawn(move || c.iter().sum::<i64>())
        })
        .collect();
    handles.into_iter().map(|h| h.join().unwrap()).sum()
}"##,
    },
    Task {
        id: "ptr-shared-counter",
        topic: "智慧指標與並行",
        ask: r##"共用的計數器：Counter::new() 建一個從 0 開始的計數器；handle() 回傳同一個計數器的另一個把手（不是複製數字：兩個把手看到的是同一個數字）；inc() 加 1；get() 回傳目前的數字。只用單執行緒（用 Rc 和 RefCell 或 Cell）。欄位自己決定。"##,
        skeleton: r##"pub struct Counter {
    // 欄位自己決定
}

impl Counter {
    pub fn new() -> Counter {
        todo!()
    }
    pub fn handle(&self) -> Counter {
        todo!()
    }
    pub fn inc(&self) {
        todo!()
    }
    pub fn get(&self) -> i32 {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn shared() { let a = Counter::new(); let b = a.handle(); a.inc(); b.inc(); b.inc(); assert_eq!(a.get(), 3); assert_eq!(b.get(), 3); }
#[test] fn separate() { let a = Counter::new(); let c = Counter::new(); a.inc(); assert_eq!(c.get(), 0); assert_eq!(a.get(), 1); }
#[test] fn handle_of_handle() { let a = Counter::new(); let b = a.handle(); let c = b.handle(); c.inc(); drop(a); assert_eq!(b.get(), 1); }
"##,
        reference: r##"use std::cell::Cell;
use std::rc::Rc;

pub struct Counter {
    n: Rc<Cell<i32>>,
}

impl Counter {
    pub fn new() -> Counter {
        Counter { n: Rc::new(Cell::new(0)) }
    }
    pub fn handle(&self) -> Counter {
        Counter { n: Rc::clone(&self.n) }
    }
    pub fn inc(&self) {
        self.n.set(self.n.get() + 1);
    }
    pub fn get(&self) -> i32 {
        self.n.get()
    }
}"##,
    },
    Task {
        id: "ptr-channel",
        topic: "智慧指標與並行",
        ask: r##"用 channel：開一個新的執行緒，把 v 裡每個數字的平方依序用 std::sync::mpsc 的 channel 送回來；主執行緒照收到的順序收集起來回傳。"##,
        skeleton: r##"pub fn squares_via_channel(v: Vec<i32>) -> Vec<i32> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { assert_eq!(squares_via_channel(vec![1, 2, 3]), vec![1, 4, 9]); }
#[test] fn empty() { assert!(squares_via_channel(vec![]).is_empty()); }
#[test] fn many() { let v: Vec<i32> = (-100..100).collect(); let want: Vec<i32> = v.iter().map(|x| x * x).collect(); assert_eq!(squares_via_channel(v), want); }
"##,
        reference: r##"use std::sync::mpsc;
use std::thread;

pub fn squares_via_channel(v: Vec<i32>) -> Vec<i32> {
    let (tx, rx) = mpsc::channel();
    let h = thread::spawn(move || {
        for x in v {
            tx.send(x * x).unwrap();
        }
    });
    let out: Vec<i32> = rx.iter().collect();
    h.join().unwrap();
    out
}"##,
    },
    Task {
        id: "ptr-parallel-words",
        topic: "智慧指標與並行",
        ask: r##"平行數單字：texts 的每一段文字開一個執行緒，數每個單字（用空白分開，大小寫照原樣）出現幾次，最後把全部的次數合起來回傳。可以用 Arc<Mutex<HashMap>>，也可以每個執行緒數完再合併。"##,
        skeleton: r##"use std::collections::HashMap;

pub fn count_words_parallel(texts: Vec<String>) -> HashMap<String, usize> {
    todo!()
}"##,
        tests: r##"
#[test] fn basic() { let m = count_words_parallel(vec!["a b a".to_string(), "b c".to_string()]); assert_eq!(m.len(), 3); assert_eq!(m["a"], 2); assert_eq!(m["b"], 2); assert_eq!(m["c"], 1); }
#[test] fn case_and_empty() { let m = count_words_parallel(vec!["A a".to_string(), String::new()]); assert_eq!(m["A"], 1); assert_eq!(m["a"], 1); assert!(count_words_parallel(vec![]).is_empty()); }
#[test] fn many_texts() { let texts: Vec<String> = (0..20).map(|i| format!("x y{}", i % 2)).collect(); let m = count_words_parallel(texts); assert_eq!(m["x"], 20); assert_eq!(m["y0"], 10); assert_eq!(m["y1"], 10); }
"##,
        reference: r##"use std::collections::HashMap;
use std::thread;

pub fn count_words_parallel(texts: Vec<String>) -> HashMap<String, usize> {
    let handles: Vec<_> = texts
        .into_iter()
        .map(|t| {
            thread::spawn(move || {
                let mut m: HashMap<String, usize> = HashMap::new();
                for w in t.split_whitespace() {
                    *m.entry(w.to_string()).or_insert(0) += 1;
                }
                m
            })
        })
        .collect();
    let mut all: HashMap<String, usize> = HashMap::new();
    for h in handles {
        for (k, v) in h.join().unwrap() {
            *all.entry(k).or_insert(0) += v;
        }
    }
    all
}"##,
    },
    Task {
        id: "ptr-bst",
        topic: "智慧指標與並行",
        ask: r##"用 Box 做二元搜尋樹：new() 建空樹；insert(v) 放一個數字（已經有的就不放）；contains(v) 判斷有沒有；in_order() 由小到大回傳全部；height() 回傳高度（空樹是 0，只有根是 1）。樹和節點的欄位自己決定。"##,
        skeleton: r##"pub struct Bst {
    // 欄位自己決定
}

impl Bst {
    pub fn new() -> Bst {
        todo!()
    }
    pub fn insert(&mut self, v: i32) {
        todo!()
    }
    pub fn contains(&self, v: i32) -> bool {
        todo!()
    }
    pub fn in_order(&self) -> Vec<i32> {
        todo!()
    }
    pub fn height(&self) -> usize {
        todo!()
    }
}"##,
        tests: r##"
#[test] fn basic() { let mut t = Bst::new(); for v in [5, 3, 8, 1, 4, 5] { t.insert(v); } assert_eq!(t.in_order(), vec![1, 3, 4, 5, 8]); assert!(t.contains(4)); assert!(!t.contains(6)); }
#[test] fn height() { let mut t = Bst::new(); assert_eq!(t.height(), 0); t.insert(2); assert_eq!(t.height(), 1); for v in [1, 3, 4, 5] { t.insert(v); } assert_eq!(t.height(), 4); }
#[test] fn sorted_input() { let mut t = Bst::new(); for v in 0..200 { t.insert(v); } assert_eq!(t.height(), 200); assert_eq!(t.in_order(), (0..200).collect::<Vec<_>>()); assert!(t.contains(199) && !t.contains(200)); }
"##,
        reference: r##"pub struct Bst {
    root: Option<Box<Node>>,
}

struct Node {
    v: i32,
    left: Option<Box<Node>>,
    right: Option<Box<Node>>,
}

impl Bst {
    pub fn new() -> Bst {
        Bst { root: None }
    }
    pub fn insert(&mut self, v: i32) {
        let mut cur = &mut self.root;
        while let Some(n) = cur {
            if v == n.v {
                return;
            }
            cur = if v < n.v { &mut n.left } else { &mut n.right };
        }
        *cur = Some(Box::new(Node { v, left: None, right: None }));
    }
    pub fn contains(&self, v: i32) -> bool {
        let mut cur = &self.root;
        while let Some(n) = cur {
            if v == n.v {
                return true;
            }
            cur = if v < n.v { &n.left } else { &n.right };
        }
        false
    }
    pub fn in_order(&self) -> Vec<i32> {
        fn walk(n: &Option<Box<Node>>, out: &mut Vec<i32>) {
            if let Some(n) = n {
                walk(&n.left, out);
                out.push(n.v);
                walk(&n.right, out);
            }
        }
        let mut out = Vec::new();
        walk(&self.root, &mut out);
        out
    }
    pub fn height(&self) -> usize {
        fn h(n: &Option<Box<Node>>) -> usize {
            n.as_ref().map_or(0, |n| 1 + h(&n.left).max(h(&n.right)))
        }
        h(&self.root)
    }
}"##,
    },
];

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn forty_eight_tasks_eight_topics_balanced_halves() {
        assert_eq!(TASKS.len(), 48);
        let ids: HashSet<&str> = TASKS.iter().map(|t| t.id).collect();
        assert_eq!(ids.len(), 48, "題目編號不重複");
        for topic in TOPICS {
            let idx: Vec<usize> = (0..TASKS.len()).filter(|i| TASKS[*i].topic == topic).collect();
            assert_eq!(idx.len(), 6, "{topic}");
            assert_eq!(idx.iter().map(|i| half(*i)).collect::<Vec<_>>(), vec![0, 1, 0, 1, 0, 1], "{topic}");
        }
        assert_eq!((0..TASKS.len()).filter(|i| half(*i) == 0).count(), 24);
        for t in TASKS {
            assert!(t.skeleton.contains("todo!()"), "{} 的骨架要有 todo!()", t.id);
            assert!(!t.reference.contains("todo!()"), "{} 的參考答案不能有 todo!()", t.id);
            assert!(t.tests.contains("#[test]"), "{}", t.id);
        }
    }
}

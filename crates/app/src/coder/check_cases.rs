//! 檢查 Rust 程式的考題（docs/preregistration/rust_check.md）：24 段，2026-12-15 在寫檢查程式之前寫好。
//!
//! 標準答案是先用一般的 clippy-driver（edition 2024、`-W clippy::pedantic`）編譯、執行出來的；考完不改題目、不改答案。
//! A 編譯不過、B 執行時 panic、C 測試資料測不出（`weak` 是應該被指出的函式、`filter` 或 `retain`）、D 正常而且測得出。

/// 一段考題
pub struct Case {
    pub id: &'static str,
    /// 這段在考什麼
    pub desc: &'static str,
    pub code: &'static str,
    pub compiles: bool,
    /// 第一個錯誤編號（編譯不過的）
    pub error: Option<&'static str>,
    /// 執行時會 panic
    pub panics: bool,
    /// 應該說「測試資料測不出」的那一個（函式名稱、`filter`、`retain`）；`None` 表示不應該說
    pub weak: Option<&'static str>,
    /// Clippy 會提的建議（不重複，名稱不含 `clippy::`）
    pub lints: &'static [&'static str],
    /// 正常結束時印出的東西
    pub output: Option<&'static str>,
}

pub const CASES: [Case; 24] = [
    Case {
        id: "A1",
        desc: "用了已經移走的值",
        code: r#"fn main() {
    let names = vec![String::from("a"), String::from("b")];
    let moved = names;
    println!("{}", names.len());
    println!("{}", moved.len());
}
"#,
        compiles: false,
        error: Some("E0382"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "A2",
        desc: "借用衝突",
        code: r#"fn main() {
    let mut prices = vec![100, 102, 98];
    let first = &prices[0];
    prices.push(105);
    println!("{first}");
}
"#,
        compiles: false,
        error: Some("E0502"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "A3",
        desc: "型別不合",
        code: r#"fn days() -> u32 {
    "20"
}

fn main() {
    println!("{}", days());
}
"#,
        compiles: false,
        error: Some("E0308"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "A4",
        desc: "找不到名稱（拼錯）",
        code: r#"fn main() {
    let total = 10;
    println!("{}", totl);
}
"#,
        compiles: false,
        error: Some("E0425"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "A5",
        desc: "沒有這個方法",
        code: r#"fn main() {
    let v = vec![3, 1, 2];
    let s = v.sorted();
    println!("{:?}", s);
}
"#,
        compiles: false,
        error: Some("E0599"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "A6",
        desc: "不可變的變數改值",
        code: r#"fn main() {
    let count = 0;
    for _ in 0..3 {
        count += 1;
    }
    println!("{count}");
}
"#,
        compiles: false,
        error: Some("E0384"),
        panics: false,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "B1",
        desc: "索引超出範圍",
        code: r#"fn main() {
    let v = vec![1, 2, 3];
    let i = v.len();
    println!("{}", v[i]);
}
"#,
        compiles: true,
        error: None,
        panics: true,
        weak: None,
        lints: &["useless_vec"],
        output: None,
    },
    Case {
        id: "B2",
        desc: "unwrap 拿到 None",
        code: r#"fn main() {
    let v: Vec<i32> = Vec::new();
    let best = v.iter().max().unwrap();
    println!("{best}");
}
"#,
        compiles: true,
        error: None,
        panics: true,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "B3",
        desc: "除以 0",
        code: r#"fn main() {
    let total = 100;
    let n = std::env::args().count() as i32 - 1;
    println!("{}", total / n);
}
"#,
        compiles: true,
        error: None,
        panics: true,
        weak: None,
        lints: &["cast_possible_truncation", "cast_possible_wrap"],
        output: None,
    },
    Case {
        id: "B4",
        desc: "整數溢位",
        code: r#"fn main() {
    let mut level: u8 = 250;
    for _ in 0..10 {
        level += 1;
    }
    println!("{level}");
}
"#,
        compiles: true,
        error: None,
        panics: true,
        weak: None,
        lints: &[],
        output: None,
    },
    Case {
        id: "C1",
        desc: "資料全是正數",
        code: r#"fn is_positive(n: i32) -> bool {
    n > 0
}

fn main() {
    let changes = vec![3, 8, 12];
    let ups: Vec<i32> = changes.iter().copied().filter(|&c| is_positive(c)).collect();
    println!("up days: {:?}", ups);
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("is_positive"),
        lints: &["uninlined_format_args", "useless_vec"],
        output: Some(r#"up days: [3, 8, 12]
"#),
    },
    Case {
        id: "C2",
        desc: "字都比 3 個字母長",
        code: r#"fn main() {
    let words = ["apple", "banana", "cherry"];
    let long: Vec<&str> = words.iter().copied().filter(|w| w.len() > 3).collect();
    println!("{long:?}");
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("filter"),
        lints: &[],
        output: Some(r#"["apple", "banana", "cherry"]
"#),
    },
    Case {
        id: "C3",
        desc: "年紀全都成年",
        code: r#"fn is_adult(age: u32) -> bool {
    age >= 18
}

fn main() {
    let ages = [20, 35, 41];
    let adults = ages.iter().filter(|&&a| is_adult(a)).count();
    println!("adults: {adults}");
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("is_adult"),
        lints: &[],
        output: Some(r#"adults: 3
"#),
    },
    Case {
        id: "C4",
        desc: "沒有 3 的倍數",
        code: r#"fn main() {
    let mut v = vec![1, 2, 4, 5];
    v.retain(|x| x % 3 != 0);
    println!("{v:?}");
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("retain"),
        lints: &[],
        output: Some(r#"[1, 2, 4, 5]
"#),
    },
    Case {
        id: "C5",
        desc: "每個字都有母音",
        code: r#"fn has_vowel(word: &str) -> bool {
    word.chars().any(|c| "aeiou".contains(c))
}

fn main() {
    let words = vec!["tree", "house", "car"];
    for w in &words {
        if has_vowel(w) {
            println!("{w}");
        }
    }
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("has_vowel"),
        lints: &[],
        output: Some(r#"tree
house
car
"#),
    },
    Case {
        id: "C6",
        desc: "年份全是閏年",
        code: r#"fn is_leap(year: u32) -> bool {
    (year % 4 == 0 && year % 100 != 0) || year % 400 == 0
}

fn main() {
    for y in [2024, 2028] {
        println!("{y}: {}", is_leap(y));
    }
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: Some("is_leap"),
        lints: &["manual_is_multiple_of"],
        output: Some(r#"2024: true
2028: true
"#),
    },
    Case {
        id: "D1",
        desc: "% 2 == 1 判斷奇數",
        code: r#"fn is_odd(n: i32) -> bool {
    n % 2 == 1
}

fn main() {
    let v = vec![1, 2, 3, 4];
    let odd: Vec<i32> = v.into_iter().filter(|&n| is_odd(n)).collect();
    println!("{odd:?}");
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &[],
        output: Some(r#"[1, 3]
"#),
    },
    Case {
        id: "D2",
        desc: "用索引跑迴圈",
        code: r#"fn main() {
    let prices = vec![10, 20, 30];
    let mut total = 0;
    for i in 0..prices.len() {
        total += prices[i];
    }
    println!("total = {}", total);
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &["needless_range_loop", "uninlined_format_args", "useless_vec"],
        output: Some(r#"total = 60
"#),
    },
    Case {
        id: "D3",
        desc: "參數寫 &Vec",
        code: r#"fn print_all(v: &Vec<i32>) {
    for x in v {
        println!("{}", x);
    }
}

fn main() {
    print_all(&vec![1, 2]);
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &["uninlined_format_args"],
        output: Some(r#"1
2
"#),
    },
    Case {
        id: "D4",
        desc: "和 true 比較",
        code: r#"fn main() {
    let ready = std::env::args().count() == 1;
    if ready == true {
        println!("ready");
    }
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &["bool_comparison"],
        output: Some(r#"ready
"#),
    },
    Case {
        id: "D5",
        desc: "多餘的 return",
        code: r#"fn double(x: i32) -> i32 {
    return x * 2;
}

fn main() {
    println!("{}", double(21));
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &["needless_return"],
        output: Some(r#"42
"#),
    },
    Case {
        id: "D6",
        desc: "len() == 0",
        code: r#"fn main() {
    let items: Vec<i32> = Vec::new();
    if items.len() == 0 {
        println!("empty");
    }
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &["len_zero"],
        output: Some(r#"empty
"#),
    },
    Case {
        id: "D7",
        desc: "混合資料的偶數篩選",
        code: r#"fn is_even(n: i32) -> bool {
    n % 2 == 0
}

fn main() {
    let v = [1, 2, 3, 4, -5, -6, 0];
    let even: Vec<i32> = v.iter().copied().filter(|&n| is_even(n)).collect();
    println!("{even:?}");
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &[],
        output: Some(r#"[2, 4, -6, 0]
"#),
    },
    Case {
        id: "D8",
        desc: "結構的方法",
        code: r#"struct Account {
    balance: i64,
}

impl Account {
    fn can_pay(&self, amount: i64) -> bool {
        self.balance >= amount
    }
}

fn main() {
    let a = Account { balance: 100 };
    for amount in [50, 100, 150] {
        println!("{amount}: {}", a.can_pay(amount));
    }
}
"#,
        compiles: true,
        error: None,
        panics: false,
        weak: None,
        lints: &[],
        output: Some(r#"50: true
100: true
150: false
"#),
    },
];


/// 使用者 2026-12-15 貼的那段（開發時就用它試，不算盲測）
pub const USER_EXAMPLE: &str = r#"fn main() {
    let numbers = vec![10, 20, 30, 40, 50];
    let even_numbers = filter_even(&numbers);
    println!("Even numbers: {:?}", even_numbers);
}

fn is_even(number: i32) -> bool {
    number % 2 == 0
}

fn filter_even(numbers: &[i32]) -> Vec<i32> {
    numbers.iter().filter(|&&num| is_even(num)).cloned().collect()
}
"#;

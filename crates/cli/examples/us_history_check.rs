//! 道瓊、S&P 500 早年每天資料的品質檢查（只讀檔和資料庫，不寫任何東西）。
//!
//! 資料（使用者 2026-12-08 要求找免費來源、檢查品質）：
//! - 道瓊：MeasuringWorth 的 DJA.csv（1885-02-16 起，只有收盤）。1896-10-07 以前是前身指數；
//!   1914-07-30 以前的 12 檔道瓊乘了 54.62/74.56，接到 1914-12-12 起的 20 檔道瓊。
//! - S&P：FinMind USStockPrice ^GSPC 1927-12-30..1999-12-31 的 JSON，加上資料庫裡同一個來源的 us:^GSPC:*（2000 年起）。
//!
//! 看結果之前先定好的標準：
//! 1. 沒有重複日期、日期順序錯、0 或負數；
//! 2. 已知全天休市的日子沒有資料，沒有星期日，1952-06-01 以後沒有星期六；
//! 3. Wikipedia（引用 S&P 道瓊指數公司）列的最大漲、最大跌各 20 天：每天的漲跌幅差在
//!    0.05 個百分點加上收盤四捨五入的誤差（1 ÷ 前一天收盤，單位百分點）以內；
//! 4. 沒有一天漲跌超過 25%；
//! 5. 道瓊和 S&P 每天的漲跌：每個年代都是「同一天」的相關最高（日期沒有錯開一天）。
//!
//! 用法：cargo run --release -p fincial-cli --example us_history_check -- <DJA.csv> <gspc_1927_1999.json>
//!
//! 第二種用法（2026-12-09，使用者同意下載 FinMind USStockPrice ^DJI 1992 年起，約 1.2 MB）：
//!   cargo run --release -p fincial-cli --example us_history_check -- --dji <DJA.csv> <dji_1992_2026.json> [gspc_1927_1999.json]
//! （第三個檔給了時，另外看兩份差超過 1 點的日子哪一份和 S&P 比較像；這是看了第一次結果才加的）
//! 看結果之前先定好的標準：
//! 1、2、4 同上，3 只比 1992 年以後官方列的日子（FinMind 道瓊自己）；
//! 6. 和 MeasuringWorth 重疊的日子：收盤差在 0.01 點以內的至少 99.9%；只有一邊有的日子全部列出，
//!    已知的（2019-04-19、2026 年缺的 9 天）以外不超過 5 天；
//! 7. MeasuringWorth 已知的 3 個問題：FinMind 的 2002-09-25 是 7841.82（差 0.01 點以內）、沒有 2019-04-19、
//!    2026 年缺的 9 天都有。
//!
//! 第三種用法（2026-12-14，使用者「抓取1885 年起到現在的道瓊所有資料」；FinMind ^DJI 1992 年起重新下載到最新一天）：
//!   cargo run --release -p fincial-cli --example us_history_check -- --join <DJA.csv> <dji_1992_新.json> <輸出.csv> [dji_1992_舊.json]
//! 照 docs/US_HISTORY_DATA.md 的結論接成一份：1885-02-16..1991-12-31 用 MeasuringWorth（只有收盤），
//! 1992-01-02 起用 FinMind（開高低收量）。寫 CSV：date,open,high,low,close,volume,source（沒有的留空）。
//! 檢查：標準 1、2、4 和 3（官方最大漲跌 40 天，1914-12-12 以前換回官方點數）看整份；接點 1992-01-02 的漲跌和
//! MeasuringWorth 自己那天的漲跌比；給了舊的 FinMind 檔時，看兩次下載重疊的日子有沒有不一樣（FinMind 有沒有改過去的數字）。
//!
//! 第四種用法（2026-12-14，使用者同意下載席勒教授的 ie_data.xls；LibreOffice 把 Data 工作表轉成 CSV）：
//!   cargo run --release -p fincial-cli --example us_history_check -- --shiller <ie_data-Data.csv> <gspc_1927_1999.json> <dow_daily_1885.csv> <輸出.csv>
//! 看資料之前先定好的標準（docs/US_HISTORY_DATA.md，2026-12-14 16:31 寫下）：
//! 1. 從 1871-01 起每個月都有、沒有重複、沒有缺月；價格、物價都大於 0；
//! 2. 和我們的 S&P 每天收盤（檔＋資料庫）同一個月的平均比：1928-01 到席勒最後一個完整月份，差在 ±1% 以內的至少 95%，
//!    差超過 ±3% 的不超過 5 個月；
//! 3. 沒有一個月的價格漲跌超過 ±50%；
//! 4. 和道瓊每月平均的漲跌比：1885 年以後每個年代的相關都至少 0.8，而且同一個月的相關比錯開一個月的高；
//! 5. 只描述：最後幾個月沒有股利、盈餘的有幾個月。
//!
//! 輸出：month,price,dividend,earnings,cpi,gs10,cape,price_source。席勒最後一個月只有月初一天，不用；
//! 那個月起改用我們的 S&P 每天收盤的月平均（只有價格），到最後一個完整的月份。

use anyhow::{ensure, Context, Result};
use chrono::{Datelike, NaiveDate, Weekday};
use fincial_storage::{SqliteStorage, Storage};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

type Day = (NaiveDate, f64);

fn d(s: &str) -> NaiveDate {
    s.parse().expect("日期")
}

/// 已知的全天休市（不含一般假日）：這些日子不該有資料
const CLOSURES: &[(&str, &str, &str)] = &[
    ("1914-07-31", "1914-12-11", "一戰休市"),
    ("1933-03-04", "1933-03-14", "銀行休假"),
    ("1963-11-25", "1963-11-25", "甘迺迪葬禮"),
    ("1972-12-28", "1972-12-28", "杜魯門葬禮"),
    ("1973-01-25", "1973-01-25", "詹森葬禮"),
    ("1977-07-14", "1977-07-14", "紐約大停電"),
    ("1985-09-27", "1985-09-27", "葛洛莉亞颶風"),
    ("1994-04-27", "1994-04-27", "尼克森葬禮"),
    ("2001-09-11", "2001-09-14", "911"),
    ("2004-06-11", "2004-06-11", "雷根葬禮"),
    ("2007-01-02", "2007-01-02", "福特葬禮"),
    ("2012-10-29", "2012-10-30", "珊迪颶風"),
    ("2018-12-05", "2018-12-05", "老布希葬禮"),
    ("2025-01-09", "2025-01-09", "卡特葬禮"),
];

/// Wikipedia「List of largest daily changes in the Dow Jones Industrial Average」（2026-12-08 讀）：日期、收盤、漲跌 %
const DOW_BIG: &[(&str, f64, f64)] = &[
    ("1933-03-15", 62.10, 15.34),
    ("1931-10-06", 99.34, 14.87),
    ("1929-10-30", 258.47, 12.34),
    ("2020-03-24", 20704.91, 11.37),
    ("1932-09-21", 75.16, 11.36),
    ("2008-10-13", 9387.61, 11.08),
    ("2008-10-28", 9065.12, 10.88),
    ("1987-10-21", 2027.85, 10.15),
    ("1932-08-03", 58.22, 9.52),
    ("1932-02-11", 78.60, 9.47),
    ("2020-03-13", 23185.62, 9.36),
    ("1929-11-14", 217.28, 9.36),
    ("1931-12-18", 80.69, 9.35),
    ("1932-02-13", 85.82, 9.19),
    ("1932-05-06", 59.01, 9.08),
    ("1933-04-19", 68.31, 9.03),
    ("1931-10-08", 105.79, 8.70),
    ("1932-06-10", 48.94, 7.99),
    ("2025-04-09", 40608.45, 7.87),
    ("2020-04-06", 22679.99, 7.73),
    ("1987-10-19", 1738.74, -22.61),
    ("2020-03-16", 20188.52, -12.93),
    ("1929-10-28", 260.64, -12.82),
    ("1929-10-29", 230.07, -11.73),
    ("2020-03-12", 21200.62, -9.99),
    ("1929-11-06", 232.13, -9.92),
    ("1899-12-18", 58.27, -8.72),
    ("1932-08-12", 63.11, -8.40),
    ("1907-03-14", 76.23, -8.29),
    ("1987-10-26", 1793.93, -8.04),
    ("2008-10-15", 8577.91, -7.87),
    ("1933-07-21", 88.71, -7.84),
    ("2020-03-09", 23851.02, -7.79),
    ("1937-10-18", 125.73, -7.75),
    ("2008-12-01", 8149.09, -7.70),
    ("2008-10-09", 8579.19, -7.33),
    ("1917-02-01", 88.52, -7.24),
    ("1997-10-27", 7161.14, -7.18),
    ("1932-10-05", 66.07, -7.15),
    ("2001-09-17", 8920.70, -7.13),
];

/// Wikipedia「List of largest daily changes in the S&P 500 Index」（2026-12-08 讀）：日期、收盤、漲跌 %
const SPX_BIG: &[(&str, f64, f64)] = &[
    ("1933-03-15", 6.81, 16.61),
    ("1929-10-30", 22.99, 12.53),
    ("1931-10-06", 9.91, 12.36),
    ("1932-09-21", 8.52, 11.81),
    ("2008-10-13", 1003.35, 11.58),
    ("2008-10-28", 940.51, 10.79),
    ("1939-09-05", 12.64, 9.63),
    ("1933-04-20", 7.82, 9.52),
    ("2025-04-09", 5456.90, 9.52),
    ("2020-03-24", 2447.33, 9.38),
    ("2020-03-13", 2711.02, 9.29),
    ("1987-10-21", 258.38, 9.10),
    ("1929-11-14", 19.24, 8.95),
    ("1932-08-03", 6.39, 8.86),
    ("1931-10-08", 10.62, 8.59),
    ("1932-02-13", 8.80, 8.37),
    ("1931-12-18", 8.36, 8.29),
    ("1932-02-11", 8.12, 8.27),
    ("1933-07-24", 10.50, 8.14),
    ("1932-06-10", 4.92, 7.66),
    ("1987-10-19", 224.84, -20.47),
    ("1929-10-28", 22.74, -12.34),
    ("2020-03-16", 2386.13, -11.98),
    ("1929-10-29", 20.43, -10.16),
    ("1929-11-06", 20.61, -9.92),
    ("2020-03-12", 2480.64, -9.51),
    ("1937-10-18", 10.76, -9.27),
    ("2008-10-15", 907.84, -9.04),
    ("2008-12-01", 816.21, -8.93),
    ("1933-07-20", 10.57, -8.88),
    ("2008-09-29", 1106.39, -8.79),
    ("1933-07-21", 9.65, -8.70),
    ("1987-10-26", 227.67, -8.28),
    ("1932-10-05", 7.39, -8.20),
    ("1932-08-12", 7.00, -8.02),
    ("1932-05-31", 4.47, -7.84),
    ("1934-07-26", 8.36, -7.83),
    ("2008-10-09", 909.92, -7.62),
    ("2020-03-09", 2746.56, -7.60),
    ("1940-05-14", 10.28, -7.47),
];

/// MeasuringWorth 的 CSV：說明幾行、"Date","DJIA" 標題，之後每行 "月/日/年","收盤"
fn read_dja(path: &str) -> Result<Vec<Day>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("讀不到 {path}"))?;
    let mut out = Vec::new();
    let mut header = false;
    for (n, line) in text.lines().enumerate() {
        let cells: Vec<&str> = line.split(',').map(|c| c.trim().trim_matches('"').trim()).collect();
        if !header {
            header = cells == ["Date", "DJIA"];
            continue;
        }
        if line.trim().is_empty() {
            continue;
        }
        ensure!(cells.len() == 2, "第 {} 行看不懂", n + 1);
        let mdy = cells[0]
            .split('/')
            .map(str::parse::<u32>)
            .collect::<Result<Vec<_>, _>>()
            .with_context(|| format!("第 {} 行的日期", n + 1))?;
        ensure!(mdy.len() == 3, "第 {} 行的日期", n + 1);
        let day = NaiveDate::from_ymd_opt(mdy[2] as i32, mdy[0], mdy[1]).with_context(|| format!("第 {} 行的日期不存在", n + 1))?;
        out.push((day, cells[1].parse().with_context(|| format!("第 {} 行的數字", n + 1))?));
    }
    ensure!(header, "找不到 \"Date\",\"DJIA\" 標題列");
    Ok(out)
}

#[derive(Deserialize)]
struct FinMindReply {
    status: i64,
    data: Vec<FinMindRow>,
}

#[derive(Deserialize)]
struct FinMindRow {
    date: String,
    #[serde(rename = "Open")]
    open: Option<f64>,
    #[serde(rename = "High")]
    high: Option<f64>,
    #[serde(rename = "Low")]
    low: Option<f64>,
    #[serde(rename = "Close")]
    close: Option<f64>,
    #[serde(rename = "Volume")]
    volume: Option<f64>,
}

/// S&P 一天：開、高、低、收、量（缺的是 None）
#[derive(Clone, Copy)]
struct Bar {
    open: Option<f64>,
    high: Option<f64>,
    low: Option<f64>,
    close: f64,
    volume: Option<f64>,
}

/// FinMind USStockPrice 的 JSON 檔：每天的開高低收量；沒有收盤的天數另外回傳
fn read_finmind(json: &str) -> Result<(Vec<(NaiveDate, Bar)>, usize)> {
    let text = std::fs::read_to_string(json).with_context(|| format!("讀不到 {json}"))?;
    let reply: FinMindReply = serde_json::from_str(&text).context("FinMind JSON 看不懂")?;
    ensure!(reply.status == 200, "FinMind status {}", reply.status);
    let mut out = Vec::new();
    let mut no_close = 0;
    for r in reply.data {
        let Some(close) = r.close else {
            no_close += 1;
            continue;
        };
        out.push((r.date.parse().with_context(|| format!("日期 {}", r.date))?, Bar { open: r.open, high: r.high, low: r.low, close, volume: r.volume }));
    }
    Ok((out, no_close))
}

fn read_gspc(json: &str, store: &SqliteStorage) -> Result<(Vec<(NaiveDate, Bar)>, usize)> {
    let (mut out, no_close) = read_finmind(json)?;
    let from_file = out.len();
    let get = |field: &str| -> Result<HashMap<NaiveDate, f64>> { Ok(store.series(&format!("us:^GSPC:{field}"), None, None)?.into_iter().collect()) };
    let (open, high, low, volume) = (get("Open")?, get("High")?, get("Low")?, get("Volume")?);
    for (day, close) in store.series("us:^GSPC:Close", None, None)? {
        out.push((day, Bar { open: open.get(&day).copied(), high: high.get(&day).copied(), low: low.get(&day).copied(), close, volume: volume.get(&day).copied() }));
    }
    if no_close > 0 {
        println!("（FinMind 檔裡有 {no_close} 天沒有收盤，先拿掉）");
    }
    Ok((out, from_file))
}

/// 標準 1：重複、順序、0／負數
fn integrity(name: &str, s: &[Day]) -> bool {
    let dup = s.windows(2).filter(|w| w[0].0 == w[1].0).count();
    let order = s.windows(2).filter(|w| w[0].0 > w[1].0).count();
    let bad = s.iter().filter(|(_, v)| !v.is_finite() || *v <= 0.0).count();
    println!("{name}：{} 天（{} 到 {}）；重複日期 {dup}、順序錯 {order}、0／負數／不是數字 {bad}", s.len(), s[0].0, s[s.len() - 1].0);
    dup == 0 && order == 0 && bad == 0
}

/// 標準 2 和每個年代的天數、星期六
fn calendar(name: &str, s: &[Day]) -> bool {
    println!("\n【{name}：日曆】");
    let (first_year, last_year) = (s[0].0.year(), s[s.len() - 1].0.year());
    // 年代 → (完整年份數, 天數, 星期六天數)
    let mut decades: BTreeMap<i32, (usize, usize, usize)> = BTreeMap::new();
    let mut per_year: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for (day, _) in s {
        let e = per_year.entry(day.year()).or_default();
        e.0 += 1;
        e.1 += usize::from(day.weekday() == Weekday::Sat);
    }
    for (&y, &(n, sat)) in &per_year {
        if y == first_year || y == last_year {
            continue; // 頭尾不完整的年份不算
        }
        let e = decades.entry(y / 10 * 10).or_default();
        e.0 += 1;
        e.1 += n;
        e.2 += sat;
    }
    println!("年代：每年平均幾天（其中星期六幾天），只算完整的年份");
    let row: Vec<String> = decades
        .iter()
        .map(|(dec, (years, n, sat))| format!("{dec}s {:.0}（{:.0}）", *n as f64 / *years as f64, *sat as f64 / *years as f64))
        .collect();
    for chunk in row.chunks(5) {
        println!("  {}", chunk.join("、"));
    }
    let sundays = s.iter().filter(|(day, _)| day.weekday() == Weekday::Sun).count();
    let late_sat = s.iter().filter(|(day, _)| day.weekday() == Weekday::Sat && *day >= d("1952-06-01")).count();
    let last_sat = s.iter().rev().find(|(day, _)| day.weekday() == Weekday::Sat).map(|(day, _)| day.to_string()).unwrap_or_else(|| "沒有".into());
    println!("星期日 {sundays} 天；1952-06-01 以後的星期六 {late_sat} 天；最後一個星期六 {last_sat}");
    let mut closed_ok = true;
    let mut lines = Vec::new();
    for (from, to, label) in CLOSURES {
        let (a, b) = (d(from), d(to));
        if b < s[0].0 || a > s[s.len() - 1].0 {
            continue;
        }
        let n = s.iter().filter(|(day, _)| *day >= a && *day <= b).count();
        closed_ok &= n == 0;
        lines.push(format!("{label} {from}{} {}", if a == b { String::new() } else { format!("～{to}") }, if n == 0 { "✓".to_string() } else { format!("✗ 有 {n} 天") }));
    }
    for chunk in lines.chunks(4) {
        println!("  休市：{}", chunk.join("；"));
    }
    let wed68 = s.iter().filter(|(day, _)| *day >= d("1968-06-12") && *day <= d("1968-12-31") && day.weekday() == Weekday::Wed).count();
    if s[0].0 < d("1968-06-12") {
        println!("  1968-06-12～12-31 的星期三（當時星期三休市處理文件）：{wed68} 天");
    }
    // 隔超過 4 天、又不是上面休市造成的空檔
    let mut gaps: Vec<(i64, NaiveDate, NaiveDate)> = s
        .windows(2)
        .map(|w| ((w[1].0 - w[0].0).num_days(), w[0].0, w[1].0))
        .filter(|(g, a, b)| *g > 4 && !CLOSURES.iter().any(|(from, to, _)| d(from) > *a && d(to) < *b))
        .collect();
    gaps.sort_by(|x, y| y.0.cmp(&x.0).then(x.1.cmp(&y.1)));
    println!(
        "  隔超過 4 天、不是已知休市的空檔 {} 個{}",
        gaps.len(),
        if gaps.is_empty() { String::new() } else { format!("，最長的：{}", gaps.iter().take(12).map(|(g, a, b)| format!("{a}→{b}（{g} 天）")).collect::<Vec<_>>().join("、")) }
    );
    closed_ok && sundays == 0 && late_sat == 0
}

/// 每天的漲跌（%）：(日期, 漲跌, 收盤, 前一天收盤)
fn returns(s: &[Day]) -> Vec<(NaiveDate, f64, f64, f64)> {
    s.windows(2).map(|w| (w[1].0, (w[1].1 / w[0].1 - 1.0) * 100.0, w[1].1, w[0].1)).collect()
}

/// 標準 3 和 4：和官方最大漲跌比、找超過 25% 的日子。scale 把這份資料的點數換回官方的點數
fn big_days(name: &str, s: &[Day], official: &[(&str, f64, f64)], scale: impl Fn(NaiveDate) -> f64) -> (usize, usize, usize) {
    println!("\n【{name}：最大漲跌的日子，和官方（Wikipedia）比】");
    let r = returns(s);
    let at: HashMap<NaiveDate, (f64, f64, f64)> = r.iter().map(|(day, x, c, p)| (*day, (*x, *c, *p))).collect();
    let mut ok = 0;
    let mut bad_lines = Vec::new();
    for (date, close, pct) in official {
        let day = d(date);
        let Some(&(x, c, _)) = at.get(&day) else {
            bad_lines.push(format!("  ✗ {date}：沒有這一天（官方 {pct:+.2}%）"));
            continue;
        };
        let prev_official = close / (1.0 + pct / 100.0);
        let tol = 0.05 + 1.0 / prev_official;
        let level = c * scale(day);
        let level_ok = (level - close).abs() <= 0.006 + close * 1e-5;
        if (x - pct).abs() <= tol {
            ok += 1;
            if !level_ok {
                bad_lines.push(format!("  △ {date}：漲跌對（{x:+.2}%），但點數 {level:.2} ≠ 官方 {close:.2}"));
            }
        } else {
            bad_lines.push(format!("  ✗ {date}：這份 {x:+.2}%，官方 {pct:+.2}%（差 {:+.2}，容許 {tol:.2}）；點數 {level:.2}／官方 {close:.2}", x - pct));
        }
    }
    println!("官方列的 {} 天裡，漲跌幅對得上 {ok} 天", official.len());
    for l in &bad_lines {
        println!("{l}");
    }
    // 這份資料自己的前 20 大漲、前 20 大跌，官方沒列的
    let listed: Vec<NaiveDate> = official.iter().map(|(date, _, _)| d(date)).collect();
    let mut sorted = r.clone();
    sorted.sort_by(|a, b| b.1.total_cmp(&a.1));
    let extra: Vec<String> = sorted
        .iter()
        .take(20)
        .chain(sorted.iter().rev().take(20))
        .filter(|(day, ..)| !listed.contains(day))
        .map(|(day, x, ..)| format!("{day} {x:+.2}%"))
        .collect();
    println!("這份資料的前 20 大漲／大跌裡，官方沒列的：{}", if extra.is_empty() { "沒有".into() } else { extra.join("、") });
    let huge: Vec<String> = r.iter().filter(|(_, x, ..)| x.abs() > 25.0).map(|(day, x, ..)| format!("{day} {x:+.2}%")).collect();
    println!("一天漲跌超過 25%：{}", if huge.is_empty() { "沒有".into() } else { huge.join("、") });
    (ok, official.len(), huge.len())
}

fn corr(xs: &[f64], ys: &[f64]) -> f64 {
    let n = xs.len() as f64;
    let (mx, my) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (x, y) in xs.iter().zip(ys) {
        sxy += (x - mx) * (y - my);
        sxx += (x - mx).powi(2);
        syy += (y - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

/// 標準 5：兩個指數在共同的日子之間的漲跌，同一天的相關要最高；也列出兩邊差很多的日子
fn cross(dja: &[Day], spx: &[Day]) -> bool {
    println!("\n【道瓊和 S&P 的日期對不對得上（只用兩邊都有的日子）】");
    let sp: HashMap<NaiveDate, f64> = spx.iter().copied().collect();
    let common: Vec<(NaiveDate, f64, f64)> = dja.iter().filter_map(|(day, c)| sp.get(day).map(|s| (*day, *c, *s))).collect();
    let rets: Vec<(NaiveDate, f64, f64)> =
        common.windows(2).map(|w| (w[1].0, (w[1].1 / w[0].1 - 1.0) * 100.0, (w[1].2 / w[0].2 - 1.0) * 100.0)).collect();
    println!("兩邊都有的日子 {} 天（{} 到 {}）", common.len(), common[0].0, common[common.len() - 1].0);
    let mut by_dec: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, (day, ..)) in rets.iter().enumerate() {
        by_dec.entry(day.year() / 10 * 10).or_default().push(i);
    }
    let mut all_ok = true;
    let mut lines = Vec::new();
    for (dec, idx) in &by_dec {
        let pick = |f: &dyn Fn(usize) -> Option<(f64, f64)>| -> f64 {
            let (xs, ys): (Vec<f64>, Vec<f64>) = idx.iter().filter_map(|&i| f(i)).unzip();
            corr(&xs, &ys)
        };
        let same = pick(&|i| Some((rets[i].1, rets[i].2)));
        let sp_next = pick(&|i| rets.get(i + 1).map(|n| (rets[i].1, n.2)));
        let dow_next = pick(&|i| rets.get(i + 1).map(|n| (n.1, rets[i].2)));
        let ok = same > sp_next && same > dow_next;
        all_ok &= ok;
        lines.push(format!("{dec}s 同一天 {same:.2}／S&P 晚一天 {sp_next:.2}／道瓊晚一天 {dow_next:.2}{}", if ok { "" } else { " ✗" }));
    }
    for l in &lines {
        println!("  {l}");
    }
    let mut far: Vec<&(NaiveDate, f64, f64)> = rets.iter().filter(|(_, a, b)| (a - b).abs() > 5.0).collect();
    far.sort_by(|x, y| (y.1 - y.2).abs().total_cmp(&(x.1 - x.2).abs()));
    println!(
        "同一段兩邊漲跌差超過 5 個百分點：{} 天{}",
        far.len(),
        if far.is_empty() { String::new() } else { format!("：{}", far.iter().take(12).map(|(day, a, b)| format!("{day} 道瓊 {a:+.2}% S&P {b:+.2}%")).collect::<Vec<_>>().join("、")) }
    );
    all_ok
}

/// S&P 的開高低收和成交量：每個年代有多少天只有收盤（開＝高＝低＝收）、成交量是 0、高低不合理
fn ohlc(name: &str, bars: &[(NaiveDate, Bar)]) {
    println!("\n【{name}：開高低收、成交量】");
    let mut by_dec: BTreeMap<i32, [usize; 5]> = BTreeMap::new(); // 天數、只有收盤、量 0 或缺、高低不合理、開高低缺
    for (day, b) in bars {
        let e = by_dec.entry(day.year() / 10 * 10).or_default();
        e[0] += 1;
        match (b.open, b.high, b.low) {
            (Some(o), Some(h), Some(l)) => {
                e[1] += usize::from(o == h && h == l && l == b.close);
                let eps = 1e-9 * b.close.abs();
                e[3] += usize::from(h + eps < o.max(b.close) || l - eps > o.min(b.close) || h + eps < l);
            }
            _ => e[4] += 1,
        }
        e[2] += usize::from(b.volume.is_none_or(|v| v <= 0.0));
    }
    for (dec, [n, flat, novol, bad, miss]) in &by_dec {
        let p = |k: &usize| *k as f64 / *n as f64 * 100.0;
        println!("  {dec}s {n} 天：只有收盤 {:.0}%、沒有成交量 {:.0}%、高低不合理 {bad} 天、缺開高低 {miss} 天", p(flat), p(novol));
    }
    let first_ohlc = bars.iter().find(|(_, b)| b.open.is_some_and(|o| o != b.close)).map(|(day, _)| day.to_string());
    let first_vol = bars.iter().find(|(_, b)| b.volume.is_some_and(|v| v > 0.0)).map(|(day, _)| day.to_string());
    println!("  第一天有真的開盤價：{}；第一天有成交量：{}", first_ohlc.unwrap_or_else(|| "沒有".into()), first_vol.unwrap_or_else(|| "沒有".into()));
}

/// 另外看的（不在事先定好的標準裡，看了第一次結果才加）：星期一到五兩邊缺的日子、
/// S&P 單獨一天的怪值（大漲大跌、隔天又跳回來、道瓊那天沒什麼動）、2002 年 9 月道瓊的怪點
fn extra(dja: &[Day], spx: &[Day]) {
    println!("\n【另外看的（不在事先的標準裡）】");
    let dset: std::collections::HashSet<NaiveDate> = dja.iter().map(|x| x.0).collect();
    let sset: std::collections::HashSet<NaiveDate> = spx.iter().map(|x| x.0).collect();
    let (from, to) = (spx[0].0.max(dja[0].0), spx[spx.len() - 1].0.min(dja[dja.len() - 1].0));
    let weekday = |day: &NaiveDate| !matches!(day.weekday(), Weekday::Sat | Weekday::Sun);
    let only = |a: &[Day], other: &std::collections::HashSet<NaiveDate>| -> Vec<NaiveDate> {
        a.iter().map(|x| x.0).filter(|day| *day >= from && *day <= to && weekday(day) && !other.contains(day)).collect()
    };
    for (label, v) in [("S&P 有、道瓊沒有", only(spx, &dset)), ("道瓊有、S&P 沒有", only(dja, &sset))] {
        println!("星期一到五 {label}：{} 天{}", v.len(), if v.is_empty() { String::new() } else { format!("：{}", v.iter().map(ToString::to_string).collect::<Vec<_>>().join("、")) });
    }
    let dow: HashMap<NaiveDate, f64> = returns(dja).into_iter().map(|(day, x, ..)| (day, x)).collect();
    let r = returns(spx);
    let spikes: Vec<String> = r
        .windows(2)
        .filter(|w| {
            let (a, b) = (w[0].1, w[1].1);
            a.abs() > 3.0 && b.abs() > 3.0 && a.signum() != b.signum() && (a + b).abs() < 1.5 && dow.get(&w[0].0).is_some_and(|x| x.abs() < 1.5)
        })
        .map(|w| format!("{} S&P {:+.2}%（道瓊 {:+.2}%），隔天 {:+.2}%", w[0].0, w[0].1, dow[&w[0].0], w[1].1))
        .collect();
    println!("S&P 單獨一天的怪值（大漲或大跌超過 3%、隔天又跳回來、道瓊那天動不到 1.5%）：{} 個", spikes.len());
    for s in &spikes {
        println!("  {s}");
    }
    let sp: HashMap<NaiveDate, f64> = spx.iter().copied().collect();
    let window: Vec<String> = dja
        .iter()
        .filter(|(day, _)| *day >= d("2002-09-19") && *day <= d("2002-10-01"))
        .map(|(day, c)| format!("{day} 道瓊 {c:.2} S&P {}", sp.get(day).map_or("—".into(), |v| format!("{v:.2}"))))
        .collect();
    println!("2002 年 9 月下旬（道瓊和 S&P 反方向的那幾天）：");
    for w in &window {
        println!("  {w}");
    }
}

const WEEKDAY: [&str; 7] = ["一", "二", "三", "四", "五", "六", "日"];
/// MeasuringWorth 2026 年缺的交易日（2026-12-08 的檢查找到的）
const MISSING_2026: &[&str] = &["2026-06-01", "2026-06-05", "2026-06-11", "2026-06-22", "2026-07-27", "2026-09-14", "2026-10-21", "2026-10-27", "2026-11-11"];

fn days_zh(v: &[NaiveDate]) -> String {
    v.iter().map(|day| format!("{day}（{}）", WEEKDAY[day.weekday().num_days_from_monday() as usize])).collect::<Vec<_>>().join("、")
}

/// 標準 6、7：兩份道瓊重疊的日子比對，和 MeasuringWorth 已知的 3 個問題
fn compare_dow(dja: &[Day], fm: &[Day]) -> (bool, bool) {
    println!("\n【兩份道瓊比對（重疊的日子）】");
    let (start, end) = (dja[0].0.max(fm[0].0), dja[dja.len() - 1].0.min(fm[fm.len() - 1].0));
    let pick = |s: &[Day]| -> BTreeMap<NaiveDate, f64> { s.iter().filter(|(day, _)| *day >= start && *day <= end).copied().collect() };
    let (a, b) = (pick(dja), pick(fm));
    let only = |x: &BTreeMap<NaiveDate, f64>, y: &BTreeMap<NaiveDate, f64>| -> Vec<NaiveDate> { x.keys().filter(|k| !y.contains_key(k)).copied().collect() };
    let (only_a, only_b) = (only(&a, &b), only(&b, &a));
    let both: Vec<(NaiveDate, f64, f64)> = a.iter().filter_map(|(k, x)| b.get(k).map(|y| (*k, *x, *y))).collect();
    let same = both.iter().filter(|(_, x, y)| (x - y).abs() <= 0.01 + 1e-9).count();
    println!(
        "{start} 到 {end}：MeasuringWorth {} 天、FinMind {} 天；兩邊都有 {} 天，收盤差 0.01 點以內 {same} 天（{:.3}%）",
        a.len(),
        b.len(),
        both.len(),
        same as f64 / both.len() as f64 * 100.0
    );
    println!("只有 MeasuringWorth 有 {} 天：{}", only_a.len(), if only_a.is_empty() { "沒有".into() } else { days_zh(&only_a) });
    println!("只有 FinMind 有 {} 天：{}", only_b.len(), if only_b.is_empty() { "沒有".into() } else { days_zh(&only_b) });
    // 收盤不一樣的：差多少點的分布，和差最多的幾天（附兩邊當天的漲跌，看是不是單獨一天的怪值）
    let ret = |m: &BTreeMap<NaiveDate, f64>, day: NaiveDate| -> Option<f64> {
        let (_, prev) = m.range(..day).next_back()?;
        m.get(&day).map(|c| (c / prev - 1.0) * 100.0)
    };
    let mut diff: Vec<(NaiveDate, f64, f64)> = both.iter().copied().filter(|(_, x, y)| (x - y).abs() > 0.01 + 1e-9).collect();
    let bucket = |lo: f64, hi: f64| diff.iter().filter(|(_, x, y)| (x - y).abs() > lo && (x - y).abs() <= hi).count();
    println!(
        "收盤不一樣的 {} 天：差 0.01–0.1 點 {}、0.1–1 點 {}、1–10 點 {}、超過 10 點 {}",
        diff.len(),
        bucket(0.01 + 1e-9, 0.1),
        bucket(0.1, 1.0),
        bucket(1.0, 10.0),
        bucket(10.0, f64::INFINITY)
    );
    diff.sort_by(|p, q| ((q.1 - q.2).abs() / q.2).total_cmp(&((p.1 - p.2).abs() / p.2)));
    for (day, x, y) in diff.iter().take(12) {
        let fmt = |r: Option<f64>| r.map_or("—".into(), |v| format!("{v:+.2}%"));
        println!(
            "  {day}：MeasuringWorth {x:.2}（當天 {}）、FinMind {y:.2}（當天 {}），差 {:+.2} 點（{:+.3}%）",
            fmt(ret(&a, *day)),
            fmt(ret(&b, *day)),
            x - y,
            (x / y - 1.0) * 100.0
        );
    }
    let mut by_dec: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for (day, x, y) in &both {
        let e = by_dec.entry(day.year() / 10 * 10).or_default();
        e.0 += 1;
        e.1 += usize::from((x - y).abs() > 0.01 + 1e-9);
    }
    println!("  每個年代收盤不一樣的天數：{}", by_dec.iter().map(|(dec, (n, k))| format!("{dec}s {k}/{n}")).collect::<Vec<_>>().join("、"));

    println!("\n【MeasuringWorth 已知的 3 個問題，FinMind 怎麼說】");
    let show = |m: &BTreeMap<NaiveDate, f64>, date: &str| m.get(&d(date)).map_or("沒有".into(), |v| format!("{v:.2}"));
    for date in ["2002-09-24", "2002-09-25", "2002-09-26"] {
        println!("  {date}：MeasuringWorth {}、FinMind {}", show(&a, date), show(&b, date));
    }
    let fix_2002 = b.get(&d("2002-09-25")).is_some_and(|v| (v - 7841.82).abs() <= 0.01 + 1e-9);
    let no_good_friday = !b.contains_key(&d("2019-04-19"));
    println!("  2019-04-19（耶穌受難日）：MeasuringWorth {}、FinMind {}", show(&a, "2019-04-19"), show(&b, "2019-04-19"));
    let filled: Vec<String> = MISSING_2026.iter().map(|date| format!("{} {}", &date[5..], show(&b, date))).collect();
    let all_2026 = MISSING_2026.iter().all(|date| b.contains_key(&d(date)));
    println!("  2026 年 MeasuringWorth 缺的 9 天，FinMind：{}", filled.join("、"));

    let known: Vec<NaiveDate> = std::iter::once("2019-04-19").chain(MISSING_2026.iter().copied()).map(d).collect();
    let unknown_one_side = only_a.iter().chain(&only_b).filter(|day| !known.contains(day)).count();
    let ok6 = same as f64 >= 0.999 * both.len() as f64 && unknown_one_side <= 5;
    println!("  已知的以外，只有一邊有的日子：{unknown_one_side} 天");
    (ok6, fix_2002 && no_good_friday && all_2026)
}

/// 另外看的（看了第一次結果才加，不在事先定好的標準裡）：兩份道瓊差超過 1 點的日子，
/// 哪一份當天的漲跌和 S&P 比較像（打錯一個數字的那份，當天和隔天會一大跌一大漲，和 S&P 不像）
fn which_right(dja: &[Day], fm: &[Day], spx: &[Day]) {
    println!("\n【另外看的：兩份差超過 1 點的日子，哪一份和 S&P 當天的漲跌比較像（不在事先定好的標準裡）】");
    let m = |s: &[Day]| -> BTreeMap<NaiveDate, f64> { s.iter().copied().collect() };
    let (a, b, c) = (m(dja), m(fm), m(spx));
    let ret = |m: &BTreeMap<NaiveDate, f64>, day: NaiveDate| -> Option<f64> {
        let (_, prev) = m.range(..day).next_back()?;
        m.get(&day).map(|v| (v / prev - 1.0) * 100.0)
    };
    let (mut mw, mut fmc, mut none) = (0, 0, 0);
    let mut lines = Vec::new();
    for (day, x) in &a {
        let Some(y) = b.get(day) else { continue };
        if (x - y).abs() <= 1.0 {
            continue;
        }
        match (ret(&a, *day), ret(&b, *day), ret(&c, *day)) {
            (Some(ra), Some(rb), Some(rc)) => {
                let fm_wins = (rb - rc).abs() <= (ra - rc).abs();
                if fm_wins {
                    fmc += 1;
                } else {
                    mw += 1;
                }
                lines.push(format!(
                    "  {day}：MeasuringWorth {x:.2}（{ra:+.2}%）、FinMind {y:.2}（{rb:+.2}%）、S&P {rc:+.2}% → 像{}",
                    if fm_wins { "FinMind" } else { "MeasuringWorth" }
                ));
            }
            _ => none += 1,
        }
    }
    println!("差超過 1 點的 {} 天：FinMind 和 S&P 比較像 {fmc} 天、MeasuringWorth 比較像 {mw} 天、沒有 S&P 可比 {none} 天", fmc + mw + none);
    for l in &lines {
        println!("{l}");
    }
}

/// 第二種用法：FinMind 1992 年起的道瓊自己的檢查，再和 MeasuringWorth 比；給了 S&P 檔時再看差很多的日子哪一份對
fn dji_mode(dja_path: &str, json: &str, gspc: Option<&str>) -> Result<()> {
    let dja = read_dja(dja_path)?;
    let (bars, no_close) = read_finmind(json)?;
    ensure!(!bars.is_empty(), "FinMind 檔沒有資料");
    if no_close > 0 {
        println!("（FinMind 檔裡有 {no_close} 天沒有收盤，先拿掉）");
    }
    let fm: Vec<Day> = bars.iter().map(|(day, b)| (*day, b.close)).collect();
    println!("【基本】");
    let ok1 = integrity("道瓊（FinMind）", &fm);
    let ok2 = calendar("道瓊（FinMind）", &fm);
    let official: Vec<(&str, f64, f64)> = DOW_BIG.iter().copied().filter(|(date, ..)| d(date) > fm[0].0).collect();
    let (big_ok, big_n, huge) = big_days("道瓊（FinMind）", &fm, &official, |_| 1.0);
    ohlc("道瓊（FinMind）", &bars);
    let (ok6, ok7) = compare_dow(&dja, &fm);
    if let Some(gspc) = gspc {
        let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
        let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
        let (spx_bars, _) = read_gspc(gspc, &store)?;
        let spx: Vec<Day> = spx_bars.iter().map(|(day, b)| (*day, b.close)).collect();
        which_right(&dja, &fm, &spx);
    }

    println!("\n【事先定好的標準（FinMind 道瓊）】");
    let mark = |ok: bool| if ok { "通過" } else { "沒通過" };
    println!("1. 沒有重複、順序錯、0 或負數：{}", mark(ok1));
    println!("2. 休市日沒資料、沒有星期日、沒有星期六：{}", mark(ok2));
    println!("3. 1992 年以後官方列的最大漲跌：{big_ok}/{big_n} 對得上");
    println!("4. 一天漲跌超過 25%：{huge} 天：{}", mark(huge == 0));
    println!("6. 和 MeasuringWorth 重疊的日子幾乎都一樣：{}", mark(ok6));
    println!("7. MeasuringWorth 的 3 個問題，FinMind 都對：{}", mark(ok7));
    Ok(())
}

type Month = (i32, u32);

fn month_of(day: NaiveDate) -> Month {
    (day.year(), day.month())
}

fn next_month((y, m): Month) -> Month {
    if m == 12 { (y + 1, 1) } else { (y, m + 1) }
}

/// 每天的收盤 → 每月平均（只算有收盤的日子）
fn monthly_avg(s: &[Day]) -> BTreeMap<Month, f64> {
    let mut acc: BTreeMap<Month, (f64, usize)> = BTreeMap::new();
    for (day, c) in s {
        let e = acc.entry(month_of(*day)).or_default();
        e.0 += c;
        e.1 += 1;
    }
    acc.into_iter().map(|(k, (sum, n))| (k, sum / n as f64)).collect()
}

/// 席勒 Data 工作表的一個月
struct ShillerRow {
    month: Month,
    p: f64,
    d: Option<f64>,
    e: Option<f64>,
    cpi: Option<f64>,
    gs10: Option<f64>,
    cape: Option<f64>,
}

/// LibreOffice 轉出來的 Data 工作表：第一格是 1871.01 這種年.月（10 月寫成 1871.1）
fn read_shiller(path: &str) -> Result<Vec<ShillerRow>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("讀不到 {path}"))?;
    let num = |c: &str| -> Option<f64> { c.trim().parse::<f64>().ok().filter(|v| v.is_finite()) };
    let mut out = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let cells: Vec<&str> = line.split(',').collect();
        let first = cells[0].trim();
        let Some((y, m)) = first.split_once('.') else { continue };
        let (Ok(y), Ok(mut m)) = (y.parse::<i32>(), m.parse::<u32>()) else { continue };
        if first.len() - first.find('.').unwrap_or(0) == 2 {
            m *= 10; // 1871.1 是 10 月
        }
        ensure!((1..=12).contains(&m), "第 {} 行的月份 {first}", n + 1);
        let get = |i: usize| cells.get(i).and_then(|c| num(c));
        out.push(ShillerRow { month: (y, m), p: get(1).with_context(|| format!("第 {} 行沒有價格", n + 1))?, d: get(2), e: get(3), cpi: get(4), gs10: get(6), cape: get(12) });
    }
    ensure!(!out.is_empty(), "{path} 裡找不到資料");
    Ok(out)
}

/// 每月的漲跌（log）：(月份, 漲跌)
fn month_changes(m: &BTreeMap<Month, f64>) -> BTreeMap<Month, f64> {
    m.iter().filter_map(|(k, v)| m.get(&prev_month(*k)).map(|p| (*k, (v / p).ln()))).collect()
}

fn prev_month((y, m): Month) -> Month {
    if m == 1 { (y - 1, 12) } else { (y, m - 1) }
}

/// 第四種用法：席勒的每月資料，檢查後接到現在
fn shiller_mode(csv: &str, gspc: &str, dow: &str, out: &str) -> Result<()> {
    let rows = read_shiller(csv)?;
    println!("【席勒 Data 工作表】{} 個月（{}-{:02} 到 {}-{:02}）", rows.len(), rows[0].month.0, rows[0].month.1, rows[rows.len() - 1].month.0, rows[rows.len() - 1].month.1);
    // 標準 1
    let mut gaps = Vec::new();
    for w in rows.windows(2) {
        if w[1].month != next_month(w[0].month) {
            gaps.push(format!("{}-{:02}→{}-{:02}", w[0].month.0, w[0].month.1, w[1].month.0, w[1].month.1));
        }
    }
    let bad_p = rows.iter().filter(|r| r.p <= 0.0).count();
    let bad_cpi = rows.iter().filter(|r| r.cpi.is_some_and(|c| c <= 0.0)).count();
    let no_cpi = rows.iter().filter(|r| r.cpi.is_none()).count();
    let ok1 = rows[0].month == (1871, 1) && gaps.is_empty() && bad_p == 0 && bad_cpi == 0;
    println!("  月份不連續 {} 處{}；價格 ≤ 0 {bad_p} 個月；物價 ≤ 0 {bad_cpi} 個月、沒有物價 {no_cpi} 個月", gaps.len(), if gaps.is_empty() { String::new() } else { format!("：{}", gaps.join("、")) });
    // 標準 3
    let shiller: BTreeMap<Month, f64> = rows.iter().map(|r| (r.month, r.p)).collect();
    let ch = month_changes(&shiller);
    let mut big: Vec<(Month, f64)> = ch.iter().map(|(k, v)| (*k, v.exp() - 1.0)).collect();
    big.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    let huge = big.iter().filter(|(_, x)| x.abs() > 0.5).count();
    println!(
        "  每月價格漲跌最大的：{}",
        big.iter().take(6).map(|((y, m), x)| format!("{y}-{m:02} {:+.1}%", x * 100.0)).collect::<Vec<_>>().join("、")
    );
    // 標準 2
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let (spx_bars, _) = read_gspc(gspc, &store)?;
    let spx: Vec<Day> = spx_bars.iter().map(|(day, b)| (*day, b.close)).collect();
    let ours = monthly_avg(&spx);
    let last = rows[rows.len() - 1].month;
    let mut diffs: Vec<(Month, f64)> = shiller
        .iter()
        .filter(|(k, _)| **k >= (1928, 1) && **k < last)
        .filter_map(|(k, v)| ours.get(k).map(|o| (*k, v / o - 1.0)))
        .collect();
    let n2 = diffs.len();
    let within1 = diffs.iter().filter(|(_, x)| x.abs() <= 0.01).count();
    let over3: Vec<(Month, f64)> = diffs.iter().copied().filter(|(_, x)| x.abs() > 0.03).collect();
    let ok2 = n2 > 0 && within1 as f64 >= 0.95 * n2 as f64 && over3.len() <= 5;
    diffs.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()));
    println!(
        "\n【和我們的 S&P 每月平均比】1928-01 到 {}-{:02}，{n2} 個月：差在 ±1% 以內 {within1} 個月（{:.1}%）、超過 ±3% {} 個月；差最多的：{}",
        prev_month(last).0,
        prev_month(last).1,
        within1 as f64 / n2.max(1) as f64 * 100.0,
        over3.len(),
        diffs.iter().take(8).map(|((y, m), x)| format!("{y}-{m:02} {:+.2}%", x * 100.0)).collect::<Vec<_>>().join("、")
    );
    let mut by_dec: BTreeMap<i32, (usize, usize)> = BTreeMap::new();
    for ((y, _), x) in &diffs {
        let e = by_dec.entry(y / 10 * 10).or_default();
        e.0 += 1;
        e.1 += usize::from(x.abs() <= 0.001);
    }
    println!(
        "  每個年代差在 ±0.1% 以內的比例：{}",
        by_dec.iter().map(|(dec, (n, k))| format!("{dec}s {:.0}%", *k as f64 / *n as f64 * 100.0)).collect::<Vec<_>>().join("、")
    );
    // 標準 4
    let text = std::fs::read_to_string(dow).with_context(|| format!("讀不到 {dow}"))?;
    let mut dow_days: Vec<Day> = Vec::new();
    for line in text.lines().skip(1) {
        let c: Vec<&str> = line.split(',').collect();
        ensure!(c.len() >= 5, "{dow} 的格式不對");
        dow_days.push((c[0].parse()?, c[4].parse()?));
    }
    let dow_m = monthly_avg(&dow_days);
    let (dc, sc) = (month_changes(&dow_m), ch.clone());
    println!("\n【和道瓊每月平均的漲跌比】年代：同一個月的相關（錯開一個月：席勒早一個月／晚一個月）");
    let mut ok4 = true;
    let mut lines = Vec::new();
    let decades: Vec<i32> = dc.keys().map(|(y, _)| y / 10 * 10).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
    for dec in decades {
        let pick = |shift: i32| -> (Vec<f64>, Vec<f64>) {
            let mut xs = Vec::new();
            let mut ys = Vec::new();
            for (k, v) in dc.iter().filter(|((y, _), _)| y / 10 * 10 == dec) {
                let mut j = *k;
                for _ in 0..shift.abs() {
                    j = if shift > 0 { next_month(j) } else { prev_month(j) };
                }
                if let Some(s) = sc.get(&j) {
                    xs.push(*v);
                    ys.push(*s);
                }
            }
            (xs, ys)
        };
        let (a0, b0) = pick(0);
        let (am, bm) = pick(-1);
        let (ap, bp) = pick(1);
        if a0.len() < 12 {
            continue;
        }
        let (c0, cm, cp) = (corr(&a0, &b0), corr(&am, &bm), corr(&ap, &bp));
        let ok = c0 >= 0.8 && c0 > cm && c0 > cp;
        ok4 &= ok;
        lines.push(format!("{dec}s {c0:.2}（{cm:.2}／{cp:.2}）{}", if ok { "" } else { " ✗" }));
    }
    for chunk in lines.chunks(4) {
        println!("  {}", chunk.join("、"));
    }
    // 標準 5
    let tail_no_de = rows.iter().rev().take_while(|r| r.d.is_none() || r.e.is_none()).count();
    let no_de = rows.iter().filter(|r| r.d.is_none() || r.e.is_none()).count();
    println!("\n【股利、盈餘】最後 {tail_no_de} 個月沒有股利或盈餘（全部 {no_de} 個月）");
    // 輸出：席勒到最後一個完整的月份，之後用我們的 S&P 每月平均（到最後一個完整的月份）
    let last_day = spx[spx.len() - 1].0;
    let ours_last_full = if last_day.succ_opt().is_some_and(|n| n.month() == last_day.month()) { prev_month(month_of(last_day)) } else { month_of(last_day) };
    let f = |v: Option<f64>| v.map_or_else(String::new, |x| format!("{x}"));
    let mut text = String::from("month,price,dividend,earnings,cpi,gs10,cape,price_source\n");
    let mut n_sh = 0;
    // 看了標準 2 的結果才加的（不在事先定好的標準裡）：1974-07 席勒填的是月底收盤（79.31），不是月平均；
    // 我們的 S&P 月平均 82.82，前後兩個月的漲跌和道瓊對得上。這個月的價格改用我們的月平均（原始檔不改）
    const FIX: [Month; 1] = [(1974, 7)];
    for r in rows.iter().filter(|r| r.month < last) {
        let (p, src) = match (FIX.contains(&r.month), ours.get(&r.month)) {
            (true, Some(o)) => (*o, "FinMind S&P 每天收盤的月平均（席勒這個月是月底收盤）"),
            _ => (r.p, "Shiller"),
        };
        text.push_str(&format!("{}-{:02},{p},{},{},{},{},{},{src}\n", r.month.0, r.month.1, f(r.d), f(r.e), f(r.cpi), f(r.gs10), f(r.cape)));
        n_sh += 1;
    }
    let mut m = last;
    let mut n_ext = 0;
    while m <= ours_last_full {
        let p = ours.get(&m).with_context(|| format!("我們的 S&P 沒有 {}-{:02}", m.0, m.1))?;
        text.push_str(&format!("{}-{:02},{p},,,,,,FinMind S&P 每天收盤的月平均\n", m.0, m.1));
        n_ext += 1;
        m = next_month(m);
    }
    std::fs::write(out, &text).with_context(|| format!("寫不了 {out}"))?;
    println!(
        "\n寫好 {out}：席勒 {n_sh} 個月（1871-01 到 {}-{:02}）＋ 我們的 S&P 月平均 {n_ext} 個月（{}-{:02} 到 {}-{:02}），{} bytes",
        prev_month(last).0,
        prev_month(last).1,
        last.0,
        last.1,
        ours_last_full.0,
        ours_last_full.1,
        text.len()
    );
    println!("\n【事先定好的標準（席勒每月資料）】");
    let mark = |ok: bool| if ok { "通過" } else { "沒通過" };
    println!("1. 1871-01 起每個月都有、沒有重複缺月、價格物價大於 0：{}", mark(ok1));
    println!("2. 和我們的 S&P 每月平均差 ±1% 以內至少 95%、超過 ±3% 不超過 5 個月：{}", mark(ok2));
    println!("3. 一個月漲跌超過 ±50%：{huge} 個月：{}", mark(huge == 0));
    println!("4. 和道瓊每個年代的相關至少 0.8、同一個月最高：{}", mark(ok4));
    println!("5.（只描述）最後 {tail_no_de} 個月沒有股利或盈餘");
    Ok(())
}

/// 第三種用法：接成一份 1885 年起的道瓊，寫 CSV
fn join_mode(dja_path: &str, json: &str, out: &str, old: Option<&str>) -> Result<()> {
    let dja = read_dja(dja_path)?;
    let (bars, no_close) = read_finmind(json)?;
    ensure!(!bars.is_empty(), "FinMind 檔沒有資料");
    if no_close > 0 {
        println!("（FinMind 檔裡有 {no_close} 天沒有收盤，先拿掉）");
    }
    let cut = d("1992-01-02");
    let mut rows: Vec<(NaiveDate, Bar, &str)> = dja
        .iter()
        .filter(|(day, _)| *day < cut)
        .map(|(day, c)| (*day, Bar { open: None, high: None, low: None, close: *c, volume: None }, "MeasuringWorth"))
        .collect();
    rows.extend(bars.iter().filter(|(day, _)| *day >= cut).map(|(day, b)| (*day, *b, "FinMind")));
    let s: Vec<Day> = rows.iter().map(|(day, b, _)| (*day, b.close)).collect();
    println!("【接起來的道瓊】");
    let ok1 = integrity("道瓊（1885 年起）", &s);
    let ok2 = calendar("道瓊（1885 年起）", &s);
    let splice = d("1914-12-12");
    let (big_ok, big_n, huge) = big_days("道瓊（1885 年起）", &s, DOW_BIG, |day| if day < splice { 74.56 / 54.62 } else { 1.0 });
    let at = s.iter().position(|(day, _)| *day >= cut).context("沒有 1992 年以後的資料")?;
    let (a, b) = (s[at - 1], s[at]);
    let mw = dja.iter().find(|(day, _)| *day == b.0).map(|(_, c)| *c);
    println!(
        "\n【接點】{} {:.2}（MeasuringWorth）→ {} {:.2}（FinMind）：{:+.3}%；MeasuringWorth 自己那天 {}",
        a.0,
        a.1,
        b.0,
        b.1,
        (b.1 / a.1 - 1.0) * 100.0,
        mw.map_or_else(|| "沒有".to_string(), |c| format!("{c:.2}（{:+.3}%）", (c / a.1 - 1.0) * 100.0))
    );
    let fm_part: Vec<(NaiveDate, Bar)> = rows.iter().filter(|(_, _, src)| *src == "FinMind").map(|(day, b, _)| (*day, *b)).collect();
    ohlc("道瓊（1992 年起，FinMind）", &fm_part);
    if let Some(old) = old {
        let (ob, _) = read_finmind(old)?;
        let new: HashMap<NaiveDate, Bar> = bars.iter().map(|(day, b)| (*day, *b)).collect();
        let olds: HashMap<NaiveDate, Bar> = ob.iter().map(|(day, b)| (*day, *b)).collect();
        let same_bar = |x: &Bar, y: &Bar| {
            let eq = |p: Option<f64>, q: Option<f64>| match (p, q) {
                (Some(p), Some(q)) => (p - q).abs() < 0.005,
                (None, None) => true,
                _ => false,
            };
            (x.close - y.close).abs() < 0.005 && eq(x.open, y.open) && eq(x.high, y.high) && eq(x.low, y.low) && eq(x.volume, y.volume)
        };
        let changed: Vec<NaiveDate> = ob.iter().filter(|(day, b)| new.get(day).is_some_and(|n| !same_bar(b, n))).map(|(day, _)| *day).collect();
        let gone: Vec<NaiveDate> = ob.iter().filter(|(day, _)| !new.contains_key(day)).map(|(day, _)| *day).collect();
        let added: Vec<NaiveDate> = bars.iter().filter(|(day, _)| !olds.contains_key(day)).map(|(day, _)| *day).collect();
        println!(
            "\n【和上次下載的 FinMind 比】上次 {} 天（到 {}）、這次 {} 天（到 {}）：重疊的日子有變的 {} 天{}；上次有、這次沒有的 {} 天；新增 {} 天：{}",
            ob.len(),
            ob.last().map(|(day, _)| day.to_string()).unwrap_or_default(),
            bars.len(),
            bars.last().map(|(day, _)| day.to_string()).unwrap_or_default(),
            changed.len(),
            if changed.is_empty() { String::new() } else { format!("（{}）", days_zh(&changed[..changed.len().min(10)])) },
            gone.len(),
            added.len(),
            days_zh(&added[..added.len().min(10)])
        );
    }
    let f = |v: Option<f64>| v.map_or_else(String::new, |x| format!("{x}"));
    let mut text = String::from("date,open,high,low,close,volume,source\n");
    for (day, b, src) in &rows {
        text.push_str(&format!("{day},{},{},{},{},{},{src}\n", f(b.open), f(b.high), f(b.low), b.close, f(b.volume)));
    }
    std::fs::write(out, &text).with_context(|| format!("寫不了 {out}"))?;
    let mw_n = rows.iter().filter(|(_, _, src)| *src == "MeasuringWorth").count();
    println!(
        "\n寫好 {out}：{} 天（{} 到 {}），MeasuringWorth {mw_n} 天、FinMind {} 天，{} bytes",
        rows.len(),
        s[0].0,
        s[s.len() - 1].0,
        rows.len() - mw_n,
        text.len()
    );
    println!("\n【事先定好的標準（接起來的道瓊）】");
    let mark = |ok: bool| if ok { "通過" } else { "沒通過" };
    println!("1. 沒有重複、順序錯、0 或負數：{}", mark(ok1));
    println!("2. 休市日沒資料、沒有星期日、1952 年 6 月以後沒有星期六：{}", mark(ok2));
    println!("3. 官方列的最大漲跌：{big_ok}/{big_n} 對得上");
    println!("4. 一天漲跌超過 25%：{huge} 天：{}", mark(huge == 0));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.first().map(String::as_str) == Some("--shiller") {
        ensure!(args.len() == 5, "用法：us_history_check --shiller <ie_data-Data.csv> <gspc_1927_1999.json> <dow_daily_1885.csv> <輸出.csv>");
        return shiller_mode(&args[1], &args[2], &args[3], &args[4]);
    }
    if args.first().map(String::as_str) == Some("--join") {
        ensure!(matches!(args.len(), 4 | 5), "用法：us_history_check --join <DJA.csv> <dji_1992_新.json> <輸出.csv> [dji_1992_舊.json]");
        return join_mode(&args[1], &args[2], &args[3], args.get(4).map(String::as_str));
    }
    if args.first().map(String::as_str) == Some("--dji") {
        ensure!(matches!(args.len(), 3 | 4), "用法：us_history_check --dji <DJA.csv> <dji_1992_2026.json> [gspc_1927_1999.json]");
        return dji_mode(&args[1], &args[2], args.get(3).map(String::as_str));
    }
    ensure!(args.len() == 2, "用法：us_history_check <DJA.csv> <gspc_1927_1999.json>");
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;

    let dja = read_dja(&args[0])?;
    let (bars, from_file) = read_gspc(&args[1], &store)?;
    let spx: Vec<Day> = bars.iter().map(|(day, b)| (*day, b.close)).collect();

    println!("【基本】");
    let ok1 = integrity("道瓊（MeasuringWorth）", &dja) & integrity("S&P（FinMind 檔＋資料庫）", &spx);
    if from_file > 0 && from_file < spx.len() {
        let (a, b) = (spx[from_file - 1], spx[from_file]);
        println!("S&P 檔和資料庫的接點：{} {:.2} → {} {:.2}（{:+.2}%）", a.0, a.1, b.0, b.1, (b.1 / a.1 - 1.0) * 100.0);
    }
    let ok2 = calendar("道瓊", &dja) & calendar("S&P", &spx);

    // 1914-12-12 以前的 12 檔道瓊，MeasuringWorth 乘了 54.62/74.56；換回官方點數
    let splice = d("1914-12-12");
    let (dow_ok, dow_n, dow_huge) = big_days("道瓊", &dja, DOW_BIG, |day| if day < splice { 74.56 / 54.62 } else { 1.0 });
    let (sp_ok, sp_n, sp_huge) = big_days("S&P", &spx, SPX_BIG, |_| 1.0);

    println!("\n【道瓊接起來的日子】");
    let r: HashMap<NaiveDate, f64> = returns(&dja).into_iter().map(|(day, x, ..)| (day, x)).collect();
    for (date, label) in [("1896-10-07", "前身換成道瓊"), ("1914-12-12", "休市後重新開盤（12 檔換 20 檔）"), ("1916-10-04", "20 檔正式開始"), ("1928-10-01", "換成 30 檔")] {
        match r.get(&d(date)) {
            Some(x) => println!("  {date} {label}：{x:+.2}%"),
            None => println!("  {date} {label}：沒有這一天"),
        }
    }

    let ok5 = cross(&dja, &spx);
    ohlc("S&P", &bars);
    extra(&dja, &spx);

    println!("\n【事先定好的標準】");
    let mark = |ok: bool| if ok { "通過" } else { "沒通過" };
    println!("1. 沒有重複、順序錯、0 或負數：{}", mark(ok1));
    println!("2. 休市日沒資料、沒有星期日、1952 年 6 月以後沒有星期六：{}", mark(ok2));
    println!("3. 最大漲跌的日子：道瓊 {dow_ok}/{dow_n}、S&P {sp_ok}/{sp_n} 對得上");
    println!("4. 一天漲跌超過 25%：道瓊 {dow_huge} 天、S&P {sp_huge} 天：{}", mark(dow_huge + sp_huge == 0));
    println!("5. 每個年代都是同一天的相關最高：{}", mark(ok5));
    Ok(())
}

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

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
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

//! 選擇權現在貴不貴：系統的數字有沒有比市場的價格準（規則：docs/preregistration/options_price.md）。
//!
//! 用法：
//!   options_price dev  [--db data/fincial.db]   2013–2018 年，寫程式、檢查用，可以看
//!   options_price exam [--db data/fincial.db]   2019–2026 年，只跑一次

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::marketvol::{Book, DAYS};
use fincial_app::trials;

/// 大盤的第幾次考試
const NTH: usize = 34;
/// 假考生用幾個交易日以前說的
const LATE: usize = 250;

/// 一天：市場的價格、系統說的、後來實際的 20 天波動（都取對數）
#[derive(Clone, Copy)]
struct Day {
    at: usize,
    date: NaiveDate,
    price: f64,
    said: f64,
    real: f64,
}

/// 一天的成績：市場（扣掉平常多報的）、系統的誤差；說「震得比價格小」的機會、平常的比例、有沒有發生
struct Mark {
    date: NaiveDate,
    market: f64,
    system: f64,
    chance: f64,
    usual: f64,
    small: bool,
}

/// `late`：系統說的換成幾個交易日以前的（0 是真的）
fn days(book: &Book, late: usize) -> Vec<Day> {
    let shown = book.shown();
    (late..book.dates.len())
        .filter_map(|i| Some(Day { at: i, date: book.dates[i], price: book.price(i)?, said: shown[i - late]?.ln(), real: book.real(i)?.ln() }))
        .collect()
}

/// 那一年的每一天，只用那年第一個交易日以前就知道答案的日子
fn marks(book: &Book, v: &[Day], from: i32, to: i32) -> Vec<Mark> {
    let mut out = Vec::new();
    for year in from..=to {
        let first = book.dates.partition_point(|d| d.year() < year);
        let past: Vec<&Day> = v.iter().filter(|d| d.at + DAYS < first).collect();
        if past.len() < 500 {
            continue;
        }
        let n = past.len() as f64;
        let extra = past.iter().map(|d| d.price - d.real).sum::<f64>() / n;
        let usual = past.iter().filter(|d| d.real < d.price).count() as f64 / n;
        let mut gap: Vec<f64> = past.iter().map(|d| d.real - d.said).collect();
        gap.sort_by(f64::total_cmp);
        out.extend(v.iter().filter(|d| d.date.year() == year).map(|d| Mark {
            date: d.date,
            market: (d.price - extra - d.real).powi(2),
            system: (d.said - d.real).powi(2),
            chance: gap.partition_point(|g| *g < d.price - d.said) as f64 / n,
            usual,
            small: d.real < d.price,
        }));
    }
    out
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    s / n
}

/// 每個月平均一次（市場的誤差 − 系統的誤差）的差距和 t（前後兩個月的相關算進去；和 market_intraday_vol 同一種）
fn compare(v: &[Mark]) -> (f64, f64) {
    let mut by: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for m in v {
        by.entry((m.date.year(), m.date.month())).or_default().push(m.market - m.system);
    }
    let m: Vec<f64> = by.values().map(|v| mean(v.iter().copied())).collect();
    let (n, a) = (m.len() as f64, mean(m.iter().copied()));
    let c = |k: usize| (k..m.len()).map(|i| (m[i] - a) * (m[i - k] - a)).sum::<f64>() / n;
    let var = c(0) + 2.0 * (2.0 / 3.0 * c(1) + 1.0 / 3.0 * c(2));
    (a, a / (var.max(1e-300) / n).sqrt())
}

fn brier(v: &[Mark], p: impl Fn(&Mark) -> f64) -> f64 {
    mean(v.iter().map(|m| (p(m) - f64::from(u8::from(m.small))).powi(2)))
}

/// 照說的機會分三等份：（說的平均、實際發生的比例、幾天）
fn thirds(v: &[Mark]) -> Vec<(f64, f64, usize)> {
    let mut o: Vec<&Mark> = v.iter().collect();
    o.sort_by(|a, b| a.chance.total_cmp(&b.chance));
    o.chunks(o.len().div_ceil(3)).map(|c| (mean(c.iter().map(|m| m.chance)), mean(c.iter().map(|m| f64::from(u8::from(m.small)))), c.len())).collect()
}

fn part(v: Vec<Mark>, from: i32, to: i32) -> Vec<Mark> {
    v.into_iter().filter(|m| (from..=to).contains(&m.date.year())).collect()
}

fn show(name: &str, v: &[Mark]) -> (f64, f64, f64, f64, f64, f64) {
    let (d, t) = compare(v);
    let (a, b) = (mean(v.iter().map(|m| m.market)), mean(v.iter().map(|m| m.system)));
    let (bu, bc) = (brier(v, |m| m.usual), brier(v, |m| m.chance));
    println!(
        "{name}：{} 天。誤差 市場 {a:.4}、系統 {b:.4}（少 {:.1}%），t {t:.2}；差的平方 平常的比例 {bu:.4}、說的機會 {bc:.4}；實際震得比價格小 {:.0}%（平常 {:.0}%）",
        v.len(),
        (1.0 - b / a) * 100.0,
        100.0 * mean(v.iter().map(|m| f64::from(u8::from(m.small)))),
        100.0 * mean(v.iter().map(|m| m.usual))
    );
    (a, b, d, t, bu, bc)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let db = args.iter().position(|a| a == "--db").and_then(|k| args.get(k + 1)).map_or("data/fincial.db", String::as_str);
    let dir = Path::new(db).parent().context("資料夾")?;
    let book = Book::load(Path::new(db), dir)?;
    let (real, late) = (days(&book, 0), days(&book, LATE));
    match args.first().map(String::as_str) {
        Some("dev") => {
            show("2013–2018", &marks(&book, &real, 2013, 2018));
            show("假考生", &marks(&book, &late, 2013, 2018));
            for (p, y, n) in thirds(&marks(&book, &real, 2013, 2018)) {
                println!("  說 {:.0}% → 實際 {:.0}%（{n} 天）", 100.0 * p, 100.0 * y);
            }
        }
        Some("exam") => {
            let done = dir.join("options_price.json");
            ensure!(!done.exists(), "已經考過了：{}", done.display());
            let bar = trials::bar(NTH);
            let v = marks(&book, &real, 2019, 2026);
            let all = show("2019–2026", &v);
            let fake = show("假考生", &marks(&book, &late, 2019, 2026));
            ensure!(fake.3 < bar, "假考生也過關：考試有問題，全部作廢");
            let groups = thirds(&v);
            for (p, y, n) in &groups {
                println!("  說 {:.0}% → 實際 {:.0}%（{n} 天）", 100.0 * p, 100.0 * y);
            }
            let (a, b) = (show("2019–2022", &part(marks(&book, &real, 2019, 2026), 2019, 2022)), show("2023–2026", &part(marks(&book, &real, 2019, 2026), 2023, 2026)));
            let gates = [
                ("比市場的價格準", all.3 >= bar && a.1 < a.0 && b.1 < b.0),
                ("機會比平常的比例準", a.5 < a.4 && b.5 < b.4),
                ("說的對得上", groups.iter().all(|(p, y, _)| (p - y).abs() <= 0.10)),
            ];
            for (g, ok) in gates {
                println!("  {g} → {}", if ok { "過" } else { "沒過" });
            }
            let passed = gates.iter().all(|g| g.1);
            println!("→ {}（t 要 {bar:.2}）", if passed { "過關" } else { "沒過關" });
            let now = chrono::Local::now().format("%Y-%m-%d %H:%M").to_string();
            let sum = |x: (f64, f64, f64, f64, f64, f64)| serde_json::json!({"市場誤差": x.0, "系統誤差": x.1, "差": x.2, "t": x.3, "平常的比例": x.4, "說的機會": x.5});
            let out = serde_json::json!({"rule": "docs/preregistration/options_price.md", "at": now, "全部": sum(all), "2019–2022": sum(a), "2023–2026": sum(b), "假考生 t": fake.3, "門檻": bar,
                "三等份": groups, "三關": gates.map(|g| (g.0, g.1)), "過關": passed, "天數": v.len(), "比價格小": mean(v.iter().map(|m| f64::from(u8::from(m.small))))});
            std::fs::write(&done, serde_json::to_vec_pretty(&out)?)?;
            trials::append(dir, &trials::Trial {
                at: now,
                core: trials::MARKET.into(),
                exam: "檢驗".into(),
                kind: "檢驗".into(),
                what: "選擇權現在貴不貴：系統的 20 天波動和市場的價格誰比較準".into(),
                tried: 1,
                diff: Some(all.2),
                t: Some(all.3),
                bar: Some(bar),
                fake_t: Some(fake.3),
                passed,
                note: format!("2019–2026 年誤差少 {:.1}%", (1.0 - all.1 / all.0) * 100.0),
                late: false,
            })?;
        }
        _ => bail!("用法：options_price dev｜exam [--db data/fincial.db]"),
    }
    Ok(())
}

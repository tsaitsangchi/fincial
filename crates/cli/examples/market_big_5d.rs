//! 大盤「會不會大動」換定義（合計漲跌 2% 以上，或中間有一段漲、跌 3% 以上）的檢驗。
//! 規則在 docs/preregistration/market_big_5d.md，2026-12-24 看成績以前寫好；只跑一次。
//!
//! 用法：cargo run --release -p fincial-cli --example market_big_5d [資料庫]

use std::collections::BTreeMap;

use anyhow::Result;
use chrono::Datelike;
use fincial_features::lookback::size_says;
use fincial_features::next5::{self, HORIZON};
use fincial_storage::SqliteStorage;
use serde_json::{Value, json};

const PERIODS: [(i32, i32); 2] = [(2019, 2022), (2023, 2026)];
const DRAWS: usize = 2000;

struct Day {
    year: i32,
    month: u32,
    p: f64,
    base: f64,
    hit: f64,
}

/// 誤差（Brier）：模型、只說平常的比例
fn brier<'a>(days: impl Iterator<Item = &'a Day>) -> (f64, f64) {
    let (mut a, mut b, mut n) = (0.0, 0.0, 0.0);
    for d in days {
        a += (d.p - d.hit).powi(2);
        b += (d.base - d.hit).powi(2);
        n += 1.0;
    }
    (a / n, b / n)
}

fn main() -> Result<()> {
    let db = std::env::args().nth(1).unwrap_or_else(|| "data/fincial.db".into());
    let store = SqliteStorage::open(&db)?;
    let inp = fincial_app::next5::inputs(&store)?;
    let said = next5::walk_forward_big(&inp, PERIODS[0].0);
    let days: Vec<Day> = (0..inp.dates.len().saturating_sub(HORIZON))
        .filter_map(|i| {
            let b = said[i]?;
            let hit = f64::from(u8::from(next5::big_move(&inp.close[i..=i + HORIZON])));
            Some(Day { year: inp.dates[i].year(), month: inp.dates[i].month(), p: b.p, base: b.base, hit })
        })
        .collect();
    let pct = |v: f64| format!("{:.1}%", v * 100.0);
    let (mut out, mut all_ok) = (Vec::<Value>::new(), true);
    for (from, to) in PERIODS {
        let v: Vec<&Day> = days.iter().filter(|d| (from..=to).contains(&d.year)).collect();
        let mut months: BTreeMap<(i32, u32), Vec<&Day>> = BTreeMap::new();
        v.iter().for_each(|d| months.entry((d.year, d.month)).or_default().push(d));
        let months: Vec<Vec<&Day>> = months.into_values().collect();
        let (model, usual) = brier(v.iter().copied());
        // 月份重抽
        let mut seed = 20_261_224u64;
        let mut draw = |n: usize| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            ((seed >> 33) as usize) % n
        };
        let better = (0..DRAWS)
            .filter(|_| {
                let pick: Vec<usize> = (0..months.len()).map(|_| draw(months.len())).collect();
                let (a, b) = brier(pick.iter().flat_map(|&k| months[k].iter().copied()));
                a < b
            })
            .count() as f64
            / DRAWS as f64;
        let share = |says: i32| {
            let d: Vec<&&Day> = v.iter().filter(|d| size_says(d.p, d.base) == says).collect();
            (d.len(), d.iter().map(|d| d.hit).sum::<f64>() / d.len().max(1) as f64)
        };
        let (big, calm) = (share(1), share(-1));
        let ok = better >= 0.9 && big.1 - calm.1 >= 0.15;
        all_ok &= ok;
        println!("{from}–{to}：{} 天、{} 個月，大動 {}", v.len(), months.len(), pct(v.iter().map(|d| d.hit).sum::<f64>() / v.len() as f64));
        println!("  誤差：模型 {model:.4}、只說平常的比例 {usual:.4}（少 {}），把握 {}", pct(1.0 - model / usual), pct(better));
        println!("  說比平常容易大動 {} 天 → 真的大動 {}；說比平常平靜 {} 天 → {}", big.0, pct(big.1), calm.0, pct(calm.1));
        let mut sorted = v.clone();
        sorted.sort_by(|a, b| a.p.total_cmp(&b.p));
        let fifths: Vec<(f64, f64, usize)> = (0..5)
            .map(|k| {
                let g = &sorted[k * sorted.len() / 5..(k + 1) * sorted.len() / 5];
                let mean = |f: fn(&Day) -> f64| g.iter().map(|d| f(d)).sum::<f64>() / g.len() as f64;
                (mean(|d| d.p), mean(|d| d.hit), g.len())
            })
            .collect();
        println!("  說的 → 實際：{}", fifths.iter().map(|(p, h, n)| format!("{}→{}（{n}）", pct(*p), pct(*h))).collect::<Vec<_>>().join("、"));
        println!("  → {}", if ok { "過關" } else { "沒過關" });
        out.push(json!({"從": from, "到": to, "天數": v.len(), "誤差": model, "平常的誤差": usual, "把握": better,
            "說容易大動": [big.0, big.1], "說平靜": [calm.0, calm.1], "五等分": fifths, "過關": ok}));
    }
    println!("{}", if all_ok { "兩段都過關：頁面照新定義寫機會和對錯" } else { "沒有兩段都過關：頁面只寫平常的比例" });
    let path = std::path::Path::new(&db).with_file_name("market_big_5d.json");
    std::fs::write(&path, serde_json::to_vec_pretty(&json!({"rule": "docs/preregistration/market_big_5d.md", "資料到": inp.dates.last(), "期間": out, "過關": all_ok}))?)?;
    println!("已寫入 {}", path.display());
    Ok(())
}

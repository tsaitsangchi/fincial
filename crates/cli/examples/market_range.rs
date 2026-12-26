//! 大盤一個月後會落在哪裡：把範圍調到「說八成就真的有八成」。
//! 規則：docs/preregistration/market_range.md（只跑一次；結果檔已經有了就不跑）
//!
//! `cargo run --release --example market_range -- <資料庫> <結果放哪個資料夾>`

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, NaiveDate};
use fincial_app::marketvol::{
    Book,
    range::{BELL, Times, loss, month},
};
use fincial_app::trials::{self, Trial};
use serde_json::json;

const EARLY: (i32, i32) = (2015, 2018);
const LATE: (i32, i32) = (2019, 2026);
const FAKE_LAG: usize = 250;
const OUT: &str = "market_range.json";

/// 一天：那天、四個百分位的漲跌（新的、現在的、假考生的）、實際
struct Day {
    date: NaiveDate,
    new: [f64; 4],
    now: [f64; 4],
    fake: Option<[f64; 4]>,
    real: f64,
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (n, s) = v.fold((0.0, 0.0), |(n, s), x| (n + 1.0, s + x));
    s / n
}

/// 「現在的誤差 − 新的誤差」每月平均：平均、t（隔兩個月內的相關算進去）、幾個月
fn compare(days: &[&Day], new: impl Fn(&Day) -> Option<[f64; 4]>) -> (f64, f64, usize) {
    let mut by: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for d in days {
        if let Some(q) = new(d) {
            by.entry((d.date.year(), d.date.month())).or_default().push(loss(&d.now, d.real) - loss(&q, d.real));
        }
    }
    let m: Vec<f64> = by.values().map(|v| mean(v.iter().copied())).collect();
    let (n, a) = (m.len() as f64, mean(m.iter().copied()));
    let c = |k: usize| (k..m.len()).map(|i| (m[i] - a) * (m[i - k] - a)).sum::<f64>() / n;
    let var = c(0) + 2.0 * (2.0 / 3.0 * c(1) + 1.0 / 3.0 * c(2));
    (a, a / (var.max(1e-300) / n).sqrt(), m.len())
}

/// 八成的範圍裝到幾成、漲超過、跌超過；一半的範圍裝到幾成
fn cover(days: &[&Day], q: impl Fn(&Day) -> [f64; 4]) -> [f64; 4] {
    let part = |f: &dyn Fn(&[f64; 4], f64) -> bool| mean(days.iter().map(|d| f64::from(u8::from(f(&q(d), d.real)))));
    [part(&|q, y| (q[0]..=q[3]).contains(&y)), part(&|q, y| y > q[3]), part(&|q, y| y < q[0]), part(&|q, y| (q[1]..=q[2]).contains(&y))]
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let [db, dir] = &a[..] else { bail!("用法：market_range <資料庫> <結果放哪個資料夾>") };
    let (db, dir) = (Path::new(db), Path::new(dir));
    let out = dir.join(OUT);
    if out.exists() {
        bail!("{} 已經有了：只跑一次", out.display());
    }
    let book = Book::load(db, db.parent().context("資料庫沒有資料夾")?)?;
    let shown = book.shown();
    let lagged: Vec<Option<f64>> = (0..shown.len()).map(|i| i.checked_sub(FAKE_LAG).and_then(|k| shown[k])).collect();
    let mut days = Vec::new();
    let mut times: Vec<(i32, Times)> = Vec::new();
    for year in EARLY.0..=LATE.1 {
        let k = book.times(&shown, year).with_context(|| format!("{year} 年以前的答案不夠"))?;
        let fake = book.times(&lagged, year);
        times.push((year, k));
        for i in (0..book.dates.len()).filter(|&i| book.dates[i].year() == year) {
            let (Some(v), Some(real)) = (shown[i], book.moved(i)) else { continue };
            days.push(Day { date: book.dates[i], new: k.at(v), now: BELL.map(|b| b * month(v)), fake: fake.zip(lagged[i]).map(|(f, v)| f.at(v)), real });
        }
    }
    let within = |(a, b): (i32, i32)| days.iter().filter(|d| (a..=b).contains(&d.date.year())).collect::<Vec<_>>();
    let (early, late) = (within(EARLY), within(LATE));
    let new = |d: &Day| Some(d.new);
    let (e, l) = (compare(&early, new), compare(&late, new));
    let f = compare(&late, |d| d.fake);
    let (c_new, c_now) = (cover(&late, |d| d.new), cover(&late, |d| d.now));
    let (c_new0, c_now0) = (cover(&early, |d| d.new), cover(&early, |d| d.now));
    let side = |x: f64| (0.05..=0.15).contains(&x);
    let gates = [
        (0.74..=0.86).contains(&c_new[0]) && side(c_new[1]) && side(c_new[2]) && (0.43..=0.57).contains(&c_new[3]),
        l.1 >= 2.0 && e.0 >= 0.0,
        !(f.0 > 0.0 && f.1 >= 2.0),
    ];
    let passed = gates.iter().all(|g| *g);
    let total = |v: &[&Day], q: &dyn Fn(&Day) -> [f64; 4]| mean(v.iter().map(|d| loss(&q(d), d.real)));
    let text = |c: [f64; 4]| format!("八成的範圍裝到 {:.0}%（漲超過 {:.0}%、跌超過 {:.0}%）、一半的裝到 {:.0}%", 100.0 * c[0], 100.0 * c[1], 100.0 * c[2], 100.0 * c[3]);
    for (name, v, r, a, b) in [("2015–2018", &early, e, c_now0, c_new0), ("2019 年起", &late, l, c_now, c_new)] {
        println!("{name}：{} 天、{} 個月", v.len(), r.2);
        println!("  現在：{}；誤差 {:.5}", text(a), total(v, &|d| d.now));
        println!("  新的：{}；誤差 {:.5}，t {:.2}", text(b), total(v, &|d| d.new), r.1);
    }
    println!("假考生（250 天前說的波動）：t {:.2}", f.1);
    times.iter().for_each(|(y, k)| println!("  {y} 年用的倍數 {:.2?}（{} 天）", k.times, k.days));
    println!("三個條件 {gates:?} → {}", if passed { "過了" } else { "沒過" });
    let v = json!({"plan": "docs/preregistration/market_range.md", "early": {"days": early.len(), "now": c_now0, "new": c_new0, "t": e.1}, "late": {"days": late.len(), "now": c_now, "new": c_new, "t": l.1},
        "fake_t": f.1, "times": times, "gates": gates, "passed": passed, "last": days.last().map(|d| d.date)});
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    trials::append(dir, &Trial {
        at: chrono::Local::now().format("%F %H:%M").to_string(),
        core: trials::MARKET.into(),
        exam: "一個月的範圍（刻度）".into(),
        kind: "檢驗".into(),
        what: "照過去說的波動和實際走的倍數換算範圍，不假設漲跌對稱".into(),
        tried: 1,
        diff: Some(l.0),
        t: Some(l.1),
        bar: Some(2.0),
        fake_t: Some(f.1),
        passed,
        note: format!("2019 年起八成的範圍裝到 {:.0}% → {:.0}%", 100.0 * c_now[0], 100.0 * c_new[0]),
        late: false,
    })
}

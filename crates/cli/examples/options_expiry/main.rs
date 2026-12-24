//! 選擇權到期時有沒有價值的考試（docs/preregistration/options_expiry.md）。
//! 用法：options_expiry build <期交所 CSV 的資料夾>… --db data/fincial.db --out <檔案>
//!       options_expiry dev <檔案>     （只看 2010–2016 年）
//!       options_expiry exam <檔案>    （2017–2026 年，只跑一次）
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::PathBuf;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, NaiveDate};

use fincial_storage::{SqliteStorage, Storage};

use options::{Case, GRID, Quote, Smile, Tilt};

mod options;

const DAYS: usize = 30;

fn build(dirs: &[PathBuf], db: &str, out: &str) -> Result<()> {
    let store = SqliteStorage::open(db)?;
    let bars: Vec<(NaiveDate, f64)> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| (b.date, fincial_core::decimal::to_f64(b.close))).filter(|x| x.1 > 0.0).collect();
    let at: HashMap<NaiveDate, usize> = bars.iter().enumerate().map(|(i, b)| (b.0, i)).collect();
    let ret: Vec<f64> = std::iter::once(0.0).chain(bars.windows(2).map(|w| (w[1].1 / w[0].1).ln())).collect();
    let swing: Vec<Option<f64>> = (0..bars.len()).map(|i| (i >= 60).then(|| options::swing(&ret[i - 59..=i])).flatten()).collect();
    println!("加權指數 {}～{}", bars[0].0, bars[bars.len() - 1].0);
    let mut files: Vec<PathBuf> = dirs.iter().flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path())).filter(|p| p.file_name().is_some_and(|n| n.to_string_lossy().contains("opt") && n.to_string_lossy().ends_with(".csv") && !n.to_string_lossy().starts_with("large"))).collect();
    files.sort();
    let quotes: Vec<Quote> = std::thread::scope(|s| {
        let h: Vec<_> = files.chunks(files.len().div_ceil(6)).map(|c| s.spawn(move || c.iter().flat_map(|p| options::parse(&fs::read(p).expect("讀檔"), "TXO")).collect::<Vec<_>>())).collect();
        h.into_iter().flat_map(|h| h.join().expect("讀檔")).collect()
    });
    let end = quotes.iter().map(|q| q.date).max().context("沒有資料")?;
    println!("{} 個檔案、{} 列，到 {end}", files.len(), quotes.len());
    let mut by: BTreeMap<&str, BTreeMap<NaiveDate, Vec<&Quote>>> = BTreeMap::new();
    for q in &quotes {
        by.entry(&q.month).or_default().entry(q.date).or_default().push(q);
    }
    // 照過去的經驗：每個天數，一路上標準化的漲跌幅
    let past = |i: usize, n: usize, z: f64| -> f64 {
        let v: Vec<f64> = (0..=i.saturating_sub(n)).filter_map(|j| Some((bars[j + n].1 / bars[j].1).ln() / (swing[j]? * (n as f64).sqrt()))).collect();
        if v.is_empty() { 0.5 } else { v.iter().filter(|x| **x > z).count() as f64 / v.len() as f64 }
    };
    let months: Vec<_> = by.iter().collect();
    let done: Vec<(Vec<Case>, [usize; 4])> = std::thread::scope(|s| {
        let h: Vec<_> = (0..10usize)
            .map(|t| {
                let (months, at, bars, swing, past) = (&months, &at, &bars, &swing, &past);
                s.spawn(move || {
                    let mut cases = Vec::new();
                    let mut n = [0usize; 4];
                    for (_, days) in months.iter().skip(t).step_by(10) {
                        let (&last, q) = days.last_key_value().expect("至少一天");
                        if last >= end {
                            continue; // 還沒到期
                        }
                        n[0] += 1;
                        let Some(&e) = at.get(&last) else { continue };
                        let Some(st) = options::settled(q) else { n[1] += 1; continue };
                        if (st / bars[e].1 - 1.0).abs() > 0.015 {
                            n[2] += 1;
                            println!("  {last} 結算 {st:.0} 和收盤 {:.0} 差太多", bars[e].1);
                            continue;
                        }
                        for (d, q) in days.iter() {
                            let Some(&i) = at.get(d) else { continue };
                            if i >= e || e - i > DAYS {
                                continue;
                            }
                            let (Some(sm), Some(sw)) = (Smile::fit(q), swing[i]) else { n[3] += 1; continue };
                            let k = e - i;
                            let r = (k as f64).sqrt();
                            let high = bars[i.saturating_sub(249)..=i].iter().map(|b| b.1).fold(0.0, f64::max);
                            let f = sm.forward;
                            cases.push(Case {
                                date: *d,
                                expiry: last,
                                days: k,
                                x: [(sm.a / r / sw).ln(), (k as f64 / 5.0).ln(), bars[i].1 / high - 1.0, sm.b / sm.a],
                                u: sm.place(st),
                                past: GRID.map(|u| past(i, k, (sm.level(u) / bars[i].1).ln() / (sw * r))),
                                pay: GRID.map(|u| { let l = sm.level(u); [sm.price(true, l) / f, (st - l).max(0.0) / f, sm.price(false, l) / f, (l - st).max(0.0) / f] }),
                            });
                        }
                    }
                    (cases, n)
                })
            })
            .collect();
        h.into_iter().map(|h| h.join().expect("算")).collect()
    });
    let mut n = [0; 4];
    let mut cases: Vec<Case> = Vec::new();
    for (c, k) in done {
        cases.extend(c);
        (0..4).for_each(|i| n[i] += k[i]);
    }
    cases.sort_by_key(|c| (c.expiry, c.date));
    println!("到期日 {} 個（算不出結算 {}、和收盤差太多 {}）；{} 筆（價格太少、配不出曲線 {}）", n[0], n[1], n[2], cases.len(), n[3]);
    let mut years: BTreeMap<i32, (usize, std::collections::BTreeSet<NaiveDate>)> = BTreeMap::new();
    for c in &cases {
        let y = years.entry(c.expiry.year()).or_default();
        y.0 += 1;
        y.1.insert(c.expiry);
    }
    println!("{}", years.iter().map(|(y, v)| format!("{y}：{} 個到期日 {} 筆", v.1.len(), v.0)).collect::<Vec<_>>().join("、"));
    fs::write(out, serde_json::to_string(&cases)?)?;
    Ok(())
}

/// 核心 AI 說的（第 k 格以上的機會）：市場價格、過去的經驗，兩個的對數勝算各半；`t` 有給就用學的（開發時試過、沒有比較準）
fn say(c: &Case, t: Option<&Tilt>, k: usize) -> f64 {
    t.map_or_else(|| options::half(1.0 - options::cdf(GRID[k]), c.past[k]), |t| t.above(&c.x, GRID[k]))
}

/// 一筆三種算法的分數（九格的平方差平均、交叉熵平均）：市場價格、照過去的經驗、核心 AI
fn score(c: &Case, t: Option<&Tilt>) -> [[f64; 2]; 3] {
    let mut s = [[0.0; 2]; 3];
    for (k, u) in GRID.iter().enumerate() {
        let y = f64::from(u8::from(c.u > *u));
        for (j, p) in [1.0 - options::cdf(*u), c.past[k], say(c, t, k)].into_iter().enumerate() {
            let q = p.clamp(0.002, 0.998);
            s[j][0] += (p - y).powi(2) / 9.0;
            s[j][1] -= (y * q.ln() + (1.0 - y) * (1.0 - q).ln()) / 9.0;
        }
    }
    s
}

/// 平均和 t（把前後 `lag` 個的相關算進去）
fn hac(v: &[f64], lag: usize) -> (f64, f64) {
    let n = v.len() as f64;
    let m = v.iter().sum::<f64>() / n;
    let g = |l: usize| v.iter().zip(&v[l..]).map(|(a, b)| (a - m) * (b - m)).sum::<f64>() / n;
    let var = g(0) + 2.0 * (1..=lag).map(|l| (1.0 - l as f64 / (lag + 1) as f64) * g(l)).sum::<f64>();
    (m, m / (var.max(1e-300) / n).sqrt())
}

/// 每年年初重新學、考那一年到期的
fn walk(cases: &[Case], years: std::ops::RangeInclusive<i32>, shrink: f64) -> Vec<(Case, Option<Tilt>)> {
    let runs: Vec<Vec<(Case, Option<Tilt>)>> = std::thread::scope(|s| {
        let h: Vec<_> = years
            .map(|y| {
                s.spawn(move || {
                    let first = NaiveDate::from_ymd_opt(y, 1, 1).expect("日期");
                    let old: Vec<Case> = cases.iter().filter(|c| c.expiry < first).cloned().collect();
                    let t = Tilt::learn(&old, shrink);
                    cases.iter().filter(|c| c.expiry.year() == y && c.date >= first).map(|c| (c.clone(), Some(t.clone()))).collect()
                })
            })
            .collect();
        h.into_iter().map(|h| h.join().expect("學")).collect()
    });
    runs.into_iter().flatten().collect()
}

fn report(v: &[(Case, Option<Tilt>)]) -> bool {
    let mut by: BTreeMap<NaiveDate, Vec<[[f64; 2]; 3]>> = BTreeMap::new();
    for (c, t) in v {
        by.entry(c.expiry).or_default().push(score(c, t.as_ref()));
    }
    let mean: Vec<(NaiveDate, [[f64; 2]; 3])> = by.iter().map(|(d, s)| (*d, std::array::from_fn(|j| std::array::from_fn(|k| s.iter().map(|x| x[j][k]).sum::<f64>() / s.len() as f64)))).collect();
    let avg = |j: usize, k: usize| mean.iter().map(|x| x.1[j][k]).sum::<f64>() / mean.len() as f64;
    println!("{} 個到期日、{} 筆", mean.len(), v.len());
    for (j, n) in ["市場價格", "照過去的經驗", "核心 AI"].iter().enumerate() {
        println!("  {n}：平方差 {:.5}、交叉熵 {:.5}", avg(j, 0), avg(j, 1));
    }
    let diff = |j: usize, k: usize, from: i32, to: i32| -> (f64, f64) { hac(&mean.iter().filter(|x| (from..=to).contains(&x.0.year())).map(|x| x.1[j][k] - x.1[2][k]).collect::<Vec<_>>(), 8) };
    let (y0, y1) = (mean[0].0.year(), mean[mean.len() - 1].0.year());
    let mid = if y1 >= 2026 { 2021 } else { (y0 + y1) / 2 };
    let (a, b) = (diff(0, 0, y0, y1), diff(1, 0, y0, y1));
    let (h1, h2) = (diff(0, 0, y0, mid), diff(0, 0, mid + 1, y1));
    println!("  比市場價格少錯 {:.5}（t {:.2}；交叉熵 t {:.2}）、比過去的經驗少錯 {:.5}（t {:.2}）", a.0, a.1, diff(0, 1, y0, y1).1, b.0, b.1);
    println!("  {y0}–{mid} 少錯 {:.5}（t {:.2}）、{}–{y1} 少錯 {:.5}（t {:.2}）", h1.0, h1.1, mid + 1, h2.0, h2.1);
    // 說的機會和實際
    let mut bins: Vec<(f64, f64, f64, std::collections::BTreeSet<NaiveDate>)> = vec![(0.0, 0.0, 0.0, Default::default()); 10];
    let w = |c: &Case| 1.0 / by[&c.expiry].len() as f64;
    let mut raw = vec![(0.0, 0.0, 0.0); 9];
    for (c, t) in v {
        for (k, u) in GRID.iter().enumerate() {
            let p = say(c, t.as_ref(), k);
            let y = f64::from(u8::from(c.u > *u));
            let b = &mut bins[((p * 10.0) as usize).min(9)];
            b.0 += w(c);
            b.1 += w(c) * p;
            b.2 += w(c) * y;
            b.3.insert(c.expiry);
            raw[k].0 += w(c);
            raw[k].1 += w(c) * y;
            raw[k].2 += w(c) * p;
        }
    }
    let mut even = true;
    for b in bins.iter().filter(|b| b.3.len() >= 50) {
        let (p, y) = (100.0 * b.1 / b.0, 100.0 * b.2 / b.0);
        even &= (p - y).abs() < 4.0;
        println!("  說 {p:5.1}% → 實際 {y:5.1}%（{} 個到期日）", b.3.len());
    }
    println!("  九格：市場說／核心 AI 說／實際 {}", GRID.iter().zip(&raw).map(|(u, r)| format!("{:.1}/{:.1}/{:.1}", 100.0 * (1.0 - options::cdf(*u)), 100.0 * r.2 / r.0, 100.0 * r.1 / r.0)).collect::<Vec<_>>().join("  "));
    for (side, i) in [("買權", 0usize), ("賣權", 2)] {
        println!("  買{side}平均拿回付出去的幾成（照九格）：{}", (0..9).map(|k| { let (a, b) = v.iter().fold((0.0, 0.0), |s, (c, _)| (s.0 + w(c) * c.pay[k][i], s.1 + w(c) * c.pay[k][i + 1])); format!("{:.0}%", 100.0 * b / a) }).collect::<Vec<_>>().join(" "));
    }
    let ok = [a.1 >= 2.0, b.1 >= 2.0, h1.0 > 0.0 && h2.0 > 0.0, even];
    println!("  四關：{ok:?}");
    ok.iter().all(|x| *x)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    match args.first().map(String::as_str) {
        Some("build") => {
            let dirs: Vec<PathBuf> = args[1..].iter().take_while(|a| !a.starts_with("--")).map(PathBuf::from).collect();
            build(&dirs, &flag("--db").context("--db")?, &flag("--out").context("--out")?)
        }
        Some("dev") => {
            let cases: Vec<Case> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let cases: Vec<Case> = cases.into_iter().filter(|c| c.expiry.year() <= 2016).collect();
            println!("== 各半（2010–2016）");
            report(&cases.iter().map(|c| (c.clone(), None)).collect::<Vec<_>>());
            for shrink in [0.001, 0.01, 0.1] {
                println!("== 縮 {shrink}（2012–2016 每年往前考）");
                let v = walk(&cases, 2012..=2016, shrink);
                report(&v);
                let t = Tilt::learn(&cases, shrink);
                println!("  學到的：位置 {:.3?}、寬度 {:.3?}", t.shift, t.scale);
            }
            Ok(())
        }
        Some("exam") => {
            let cases: Vec<Case> = serde_json::from_str(&fs::read_to_string(&args[1])?)?;
            let v: Vec<(Case, Option<Tilt>)> = cases.into_iter().filter(|c| c.expiry.year() >= 2017 && c.date.year() >= 2017).map(|c| (c, None)).collect();
            println!("== 2017–2026（只考一次）：市場價格、過去的經驗各半");
            let ok = report(&v);
            println!("{}", if ok { "全部過關" } else { "沒有全部過關" });
            Ok(())
        }
        _ => bail!("build、dev、exam"),
    }
}

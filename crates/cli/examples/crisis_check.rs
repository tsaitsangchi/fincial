//! 像 2000、2008 年那樣的空頭裡，大盤 5 天的機會還準嗎（docs/preregistration/crisis_check_5d.md，只跑一次）。
//!
//! - A：只看加權指數（2000 年起）：20 日波動很大、而且比 250 日高點低 20% 以上的日子，之後 5 個交易日怎麼走。
//! - B：每晚的模型拿掉 2008–2009 年再訓練，算那兩年每天的機會，和實際結果比。
//!
//! 用法：cargo run --release -p fincial-cli --example crisis_check

use anyhow::{Context, Result};
use chrono::NaiveDate;
use fincial_core::decimal;
use fincial_features::next5::{self, HORIZON, LIGHTS, THRESHOLD, UP_TOP};
use fincial_storage::{SqliteStorage, Storage};

fn d(s: &str) -> NaiveDate {
    s.parse().expect("日期")
}

/// 線性內插的百分位（和 numpy 預設相同）
fn quantile(xs: &[f64], q: f64) -> f64 {
    let mut v = xs.to_vec();
    v.sort_by(f64::total_cmp);
    let pos = q * (v.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    v[lo] + (v[hi] - v[lo]) * (pos - lo as f64)
}

/// 樣本標準差（n − 1，和特徵的算法相同）
fn std(xs: &[f64]) -> f64 {
    let m = xs.iter().sum::<f64>() / xs.len() as f64;
    (xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (xs.len() - 1) as f64).sqrt()
}

/// 相鄰兩天隔不到 10 個交易日算同一段：每一段的 (第一天, 最後一天) 位置
fn episodes(idx: &[usize]) -> Vec<(usize, usize)> {
    let mut out: Vec<(usize, usize)> = Vec::new();
    for &i in idx {
        match out.last_mut() {
            Some(last) if i - last.1 < 10 => last.1 = i,
            _ => out.push((i, i)),
        }
    }
    out
}

fn share(r: &[f64], hit: impl Fn(f64) -> bool) -> f64 {
    r.iter().filter(|x| hit(**x)).count() as f64 / r.len() as f64
}

/// 一組日子（都有 5 天後的結果）的摘要；`show` 時列出每一段。
fn summary(label: &str, idx: &[usize], ret5: &[Option<f64>], dates: &[NaiveDate], show: bool) {
    let r: Vec<f64> = idx.iter().map(|&i| ret5[i].expect("已篩選")).collect();
    if r.is_empty() {
        println!("  {label}：0 天");
        return;
    }
    let eps = episodes(idx);
    println!(
        "  {label}：{} 天、{} 段；漲超過 2% {:.1}%、跌超過 2% {:.1}%；5 天報酬中位數 {:+.2}%、最差 {:+.2}%",
        r.len(),
        eps.len(),
        share(&r, |x| x >= THRESHOLD) * 100.0,
        share(&r, |x| x <= -THRESHOLD) * 100.0,
        quantile(&r, 0.5) * 100.0,
        r.iter().copied().fold(f64::INFINITY, f64::min) * 100.0
    );
    if show {
        for (a, b) in eps {
            let part: Vec<f64> = idx.iter().filter(|&&i| i >= a && i <= b).map(|&i| ret5[i].expect("已篩選")).collect();
            let up = part.iter().filter(|x| **x >= THRESHOLD).count();
            let down = part.iter().filter(|x| **x <= -THRESHOLD).count();
            println!("    {} ～ {}：{} 天，漲超過 2% {up} 天、跌超過 2% {down} 天", dates[a], dates[b], part.len());
        }
    }
}

const ERAS: [(&str, &str, &str); 2] = [("2000–2002（網路泡沫）", "2000-01-01", "2002-12-31"), ("2008–2009（金融海嘯）", "2008-01-01", "2009-12-31")];

fn era_of(day: NaiveDate) -> usize {
    ERAS.iter().position(|(_, a, b)| day >= d(a) && day <= d(b)).unwrap_or(ERAS.len())
}

/// A：只看加權指數
fn part_a(store: &SqliteStorage) -> Result<()> {
    let bars: Vec<(NaiveDate, f64)> =
        store.daily_bars("TAIEX", None, None)?.iter().map(|b| (b.date, decimal::to_f64(b.close))).filter(|(_, c)| *c > 0.0).collect();
    let n = bars.len();
    let dates: Vec<NaiveDate> = bars.iter().map(|b| b.0).collect();
    let c: Vec<f64> = bars.iter().map(|b| b.1).collect();
    // lr[i - 1] 是第 i 天的對數報酬；第 i 天的 20 日波動用第 i−19..=i 天
    let lr: Vec<f64> = (1..n).map(|i| (c[i] / c[i - 1]).ln()).collect();
    let vol: Vec<Option<f64>> = (0..n).map(|i| (i >= 20).then(|| std(&lr[i - 20..i]) * 252f64.sqrt())).collect();
    let dd: Vec<Option<f64>> = (0..n)
        .map(|i| (i + 1 >= 60).then(|| c[i] / c[i.saturating_sub(249)..=i].iter().copied().fold(f64::MIN, f64::max) - 1.0))
        .collect();
    let ret5: Vec<Option<f64>> = (0..n).map(|i| (i + HORIZON < n).then(|| c[i + HORIZON] / c[i] - 1.0)).collect();

    let all_vol: Vec<f64> = vol.iter().flatten().copied().collect();
    let (p95, p99) = (quantile(&all_vol, 0.95), quantile(&all_vol, 0.99));
    let known: Vec<f64> = ret5.iter().flatten().copied().collect();
    println!("A：加權指數 {} ～ {}，{} 個交易日", dates[0], dates[n - 1], n);
    println!(
        "  20 日波動：第 95 百分位 {:.3}、第 99 百分位 {:.3}；今天（{}）{:.3}，比高點低 {:+.1}%",
        p95,
        p99,
        dates[n - 1],
        vol[n - 1].unwrap_or(f64::NAN),
        dd[n - 1].unwrap_or(f64::NAN) * 100.0
    );
    println!(
        "  2000 年起所有日子（{} 天）：漲超過 2% {:.1}%、跌超過 2% {:.1}%",
        known.len(),
        share(&known, |x| x >= THRESHOLD) * 100.0,
        share(&known, |x| x <= -THRESHOLD) * 100.0
    );
    for (name, cut) in [("波動 ≥ 第 95 百分位", p95), ("波動 ≥ 第 99 百分位", p99)] {
        println!("  【{name}、比 250 日高點低 20% 以上】");
        let pick: Vec<usize> = (0..n)
            .filter(|&i| ret5[i].is_some() && vol[i].is_some_and(|v| v >= cut) && dd[i].is_some_and(|x| x <= -0.20))
            .collect();
        for (k, (label, _, _)) in ERAS.iter().map(|e| (e.0, e.1, e.2)).chain([("其他年份", "", "")]).enumerate() {
            let idx: Vec<usize> = pick.iter().copied().filter(|&i| era_of(dates[i]) == k).collect();
            summary(label, &idx, &ret5, &dates, true);
        }
    }
    Ok(())
}

/// B：模型拿掉 2008–2009 年再訓練
fn part_b(store: &SqliteStorage) -> Result<()> {
    let inp = fincial_app::next5::inputs(store)?;
    let n = inp.dates.len();
    let first = inp.dates.partition_point(|x| *x < d("2008-01-01"));
    let last = inp.dates.partition_point(|x| *x <= d("2009-12-31")) - 1;
    let test: Vec<usize> = (first..=last).collect();
    // 5 天結果（i..=i+5）會碰到 2008–2009 的日子不訓練
    let train: Vec<usize> = (0..n).filter(|&i| i + HORIZON < first || i > last).collect();
    let f = next5::fit_predict(&inp, &train, &test).map_err(anyhow::Error::msg)?;
    println!();
    println!(
        "B：訓練 {} 天（拿掉 5 天結果碰到 {} ～ {} 的日子）；訓練期間平常：漲超過 2% {:.1}%、跌超過 2% {:.1}%",
        f.train_rows,
        inp.dates[first],
        inp.dates[last],
        f.base_up * 100.0,
        f.base_down * 100.0
    );
    let ret5: Vec<Option<f64>> = (0..n).map(|i| (i + HORIZON < n).then(|| inp.close[i + HORIZON] / inp.close[i] - 1.0)).collect();
    let mut page: Vec<Option<(f64, f64)>> = vec![None; n];
    for (k, &i) in test.iter().enumerate() {
        if let Some((u, dn)) = f.chances[k] {
            let (up, _, down) = next5::split(u, dn);
            page[i] = Some((up, down));
        }
    }
    let have: Vec<usize> = test.iter().copied().filter(|&i| page[i].is_some() && ret5[i].is_some()).collect();
    let chance = |i: usize| page[i].expect("已篩選");
    let light = |i: usize| next5::market_light(chance(i).0, chance(i).1, f.base_up, f.base_down);
    println!("  2008–2009：{} 個交易日，有機會也有結果的 {} 天", test.len(), have.len());
    let counts: Vec<String> = LIGHTS.iter().map(|l| format!("{l} {}", have.iter().filter(|&&i| light(i) == *l).count())).collect();
    println!("  燈號：{}", counts.join("、"));

    let mean = |idx: &[usize], g: &dyn Fn(usize) -> f64| idx.iter().map(|&i| g(i)).sum::<f64>() / idx.len() as f64;
    let report = |label: &str, idx: &[usize]| {
        summary(label, idx, &ret5, &inp.dates, true);
        if !idx.is_empty() {
            println!(
                "    模型平均說：漲超過 2% {:.1}%、跌超過 2% {:.1}%",
                mean(idx, &|i| chance(i).0) * 100.0,
                mean(idx, &|i| chance(i).1) * 100.0
            );
        }
    };
    report("2008–2009 全部", &have);
    let hi: Vec<usize> = have.iter().copied().filter(|&i| chance(i).0 >= UP_TOP).collect();
    report("漲的機會 ≥ 54.9%", &hi);
    let deep: Vec<usize> = have.iter().copied().filter(|&i| light(i) == "深紅").collect();
    report("深紅", &deep);

    // Brier skill：和訓練期間的平常比例比
    let bss = |p: &dyn Fn(usize) -> f64, base: f64, hit: &dyn Fn(f64) -> bool| {
        let y = |i: usize| f64::from(u8::from(hit(ret5[i].expect("已篩選"))));
        let model: f64 = have.iter().map(|&i| (p(i) - y(i)).powi(2)).sum();
        let usual: f64 = have.iter().map(|&i| (base - y(i)).powi(2)).sum();
        1.0 - model / usual
    };
    println!(
        "  Brier skill（2008–2009 全部）：漲 {:+.3}、跌 {:+.3}",
        bss(&|i| chance(i).0, f.base_up, &|r| r >= THRESHOLD),
        bss(&|i| chance(i).1, f.base_down, &|r| r <= -THRESHOLD)
    );
    Ok(())
}

fn main() -> Result<()> {
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    part_a(&store)?;
    part_b(&store)
}

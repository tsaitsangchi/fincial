//! 用道瓊 1885 年起的資料，看大跌預警和灰色範圍在 1929 年等大空頭裡靠不靠得住
//! （docs/preregistration/dow_crash_check.md，2026-12-15 08:24 寫好；只跑一次）。
//!
//! - A 大跌預警：未來 10 個交易日 < −5% 的機率。4 個只靠收盤價的線索（20 日波動、20 日 ÷ 60 日波動、
//!   離 250 日高點、離 200 日均線），和台股大跌模型相同的做法（中位數補值、標準化、L2 邏輯迴歸 C = 0.1），
//!   逐年往前測 1900–2026。比較對象是訓練期間的大跌比例。
//! - B 灰色範圍：對數的 20 日、60 日波動預測未來 20 日波動（最小平方法），範圍 ±0.6745 × 波動 × √(20/252)。
//!
//! 用法：cargo run --release -p fincial-cli --example dow_crash_check -- data/world/dow_daily_1885.csv [輸出.json]

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::train::{logistic_l2, ols};
use serde_json::json;

const C: f64 = 0.1;
const H_DOWN: usize = 10;
const H_RANGE: usize = 20;
const DOWN: f64 = -0.05;
/// 休市超過這麼多天（日曆日），跨過去的報酬當缺值
const GAP_DAYS: i64 = 7;
const FIRST_YEAR: i32 = 1900;
const LAST_YEAR: i32 = 2026;
/// 訓練資料扣掉測試年之前最後幾個交易日（A：10；B：25）
const PURGE_A: usize = 10;
const PURGE_B: usize = 25;
const Z75: f64 = 0.674_489_750_196_081_7;
const SEED: u64 = 20_261_215;
const DRAWS: usize = 10_000;

/// 7 段大空頭：（名稱、一般史料的高點、低點）
const CRASHES: [(&str, &str, &str); 7] = [
    ("1929", "1929-09-03", "1932-07-08"),
    ("1937", "1937-03-10", "1938-03-31"),
    ("1973", "1973-01-11", "1974-12-06"),
    ("1987", "1987-08-25", "1987-10-19"),
    ("2000", "2000-01-14", "2002-10-09"),
    ("2008", "2007-10-09", "2009-03-09"),
    ("2020", "2020-02-12", "2020-03-23"),
];

type Col = Vec<Option<f64>>;

fn std_ddof1(v: &[f64]) -> f64 {
    let m = v.iter().sum::<f64>() / v.len() as f64;
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt()
}

/// 第 i 天往回 n 個值（含第 i 天）都有值時，回傳那 n 個值
fn window(x: &Col, i: usize, n: usize) -> Option<Vec<f64>> {
    if i + 1 < n {
        return None;
    }
    x[i + 1 - n..=i].iter().copied().collect()
}

fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 { 1.0 / (1.0 + (-z).exp()) } else { z.exp() / (1.0 + z.exp()) }
}

/// xorshift64*（重抽用，固定種子）
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

struct Dow {
    dates: Vec<NaiveDate>,
    close: Vec<f64>,
    /// 日對數報酬；第一天和休市超過 7 天後的那一天是缺值
    r: Col,
}

fn read(path: &str) -> Result<Dow> {
    let text = std::fs::read_to_string(path).with_context(|| format!("讀不到 {path}"))?;
    let mut dates = Vec::new();
    let mut close = Vec::new();
    for (n, line) in text.lines().enumerate().skip(1) {
        let c: Vec<&str> = line.split(',').collect();
        ensure!(c.len() >= 5, "第 {} 行格式不對", n + 1);
        dates.push(c[0].parse::<NaiveDate>().with_context(|| format!("第 {} 行的日期", n + 1))?);
        let v: f64 = c[4].parse().with_context(|| format!("第 {} 行的收盤價", n + 1))?;
        ensure!(v > 0.0, "第 {} 行的收盤價 ≤ 0", n + 1);
        close.push(v);
    }
    let r = (0..close.len())
        .map(|i| (i > 0 && (dates[i] - dates[i - 1]).num_days() <= GAP_DAYS).then(|| (close[i] / close[i - 1]).ln()))
        .collect();
    Ok(Dow { dates, close, r })
}

struct Prepared {
    /// A 的 4 個線索
    xa: [Col; 4],
    vol20: Col,
    vol60: Col,
    /// 未來 10 個交易日的報酬（中間沒有長休市）
    fwd10: Col,
    /// 未來 20 個交易日的已實現波動（年化）和對數報酬
    fv20: Col,
    ret20: Col,
}

fn prepare(d: &Dow) -> Prepared {
    let n = d.close.len();
    let vol = |w: usize| -> Col { (0..n).map(|i| window(&d.r, i, w).map(|v| std_ddof1(&v) * 252f64.sqrt())).collect() };
    let vol20 = vol(20);
    let vol60 = vol(60);
    let ratio: Col = vol20.iter().zip(&vol60).map(|(a, b)| Some((*a)? / (*b)?)).collect();
    let dd250: Col = (0..n)
        .map(|i| (i + 1 >= 250).then(|| d.close[i] / d.close[i + 1 - 250..=i].iter().copied().fold(f64::MIN, f64::max) - 1.0))
        .collect();
    let gap200: Col = (0..n)
        .map(|i| (i + 1 >= 200).then(|| d.close[i] / (d.close[i + 1 - 200..=i].iter().sum::<f64>() / 200.0) - 1.0))
        .collect();
    // 未來的結果：中間每一天的報酬都要有值（沒有跨過長休市）
    let ahead = |i: usize, h: usize| -> Option<Vec<f64>> { d.r.get(i + 1..=i + h)?.iter().copied().collect() };
    let fwd10: Col = (0..n).map(|i| ahead(i, H_DOWN).map(|_| d.close[i + H_DOWN] / d.close[i] - 1.0)).collect();
    let fv20: Col = (0..n).map(|i| ahead(i, H_RANGE).map(|v| std_ddof1(&v) * 252f64.sqrt())).collect();
    let ret20: Col = (0..n).map(|i| ahead(i, H_RANGE).map(|_| (d.close[i + H_RANGE] / d.close[i]).ln())).collect();
    Prepared { xa: [vol20.clone(), ratio, dd250, gap200], vol20, vol60, fwd10, fv20, ret20 }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    let n = v.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// A：一年的模型（和 `train::TailFit` 相同：中位數補值 → 標準化（母體標準差）→ L2 邏輯迴歸）
struct FitA {
    impute: [f64; 4],
    mean: [f64; 4],
    scale: [f64; 4],
    b: f64,
    w: Vec<f64>,
    base: f64,
}

impl FitA {
    fn fit(p: &Prepared, rows: &[usize]) -> Self {
        let rows: Vec<usize> = rows.iter().copied().filter(|&i| p.fwd10[i].is_some()).collect();
        let mut impute = [0.0; 4];
        let mut mean = [0.0; 4];
        let mut scale = [1.0; 4];
        let mut x: Vec<Vec<f64>> = Vec::new();
        for j in 0..4 {
            impute[j] = median(rows.iter().filter_map(|&i| p.xa[j][i].filter(|v| v.is_finite())).collect());
            let col: Vec<f64> = rows.iter().map(|&i| p.xa[j][i].filter(|v| v.is_finite()).unwrap_or(impute[j])).collect();
            mean[j] = col.iter().sum::<f64>() / col.len() as f64;
            let s = (col.iter().map(|v| (v - mean[j]).powi(2)).sum::<f64>() / col.len() as f64).sqrt();
            scale[j] = if s == 0.0 { 1.0 } else { s };
            x.push(col.iter().map(|v| (v - mean[j]) / scale[j]).collect());
        }
        let y: Vec<f64> = rows.iter().map(|&i| f64::from(u8::from(p.fwd10[i].expect("已篩選") < DOWN))).collect();
        let base = y.iter().sum::<f64>() / y.len() as f64;
        let (b, w) = logistic_l2(&x, &y, C);
        Self { impute, mean, scale, b, w, base }
    }

    fn predict(&self, p: &Prepared, i: usize) -> f64 {
        let z: f64 = (0..4).map(|j| self.w[j] * (p.xa[j][i].filter(|v| v.is_finite()).unwrap_or(self.impute[j]) - self.mean[j]) / self.scale[j]).sum();
        sigmoid(self.b + z)
    }
}

/// 一天的結果
#[derive(Clone, Copy)]
struct DayA {
    i: usize,
    p: f64,
    base: f64,
    y: f64,
}

#[derive(Clone, Copy)]
struct DayB {
    i: usize,
    sigma: f64,
    inside: bool,
    fv: Option<f64>,
}

fn brier(v: &[DayA]) -> (f64, f64) {
    let n = v.len() as f64;
    (v.iter().map(|d| (d.p - d.y).powi(2)).sum::<f64>() / n, v.iter().map(|d| (d.base - d.y).powi(2)).sum::<f64>() / n)
}

/// 照預測高低分 5 組：(平均預測, 實際比例, 天數)
fn groups(v: &[DayA]) -> Vec<(f64, f64, usize)> {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.p.total_cmp(&b.p));
    let n = s.len();
    (0..5)
        .map(|g| {
            let part = &s[g * n / 5..(g + 1) * n / 5];
            let k = part.len() as f64;
            (part.iter().map(|d| d.p).sum::<f64>() / k, part.iter().map(|d| d.y).sum::<f64>() / k, part.len())
        })
        .collect()
}

fn coverage(v: &[DayB]) -> f64 {
    v.iter().filter(|d| d.inside).count() as f64 / v.len() as f64
}

fn pct(x: f64) -> String {
    format!("{:.1}%", x * 100.0)
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    ensure!(!args.is_empty(), "用法：dow_crash_check <dow_daily_1885.csv> [輸出.json]");
    let d = read(&args[0])?;
    let p = prepare(&d);
    let n = d.dates.len();
    println!("道瓊 {} 天（{} 到 {}）", n, d.dates[0], d.dates[n - 1]);
    let long_gaps: Vec<String> = (1..n)
        .filter(|&i| (d.dates[i] - d.dates[i - 1]).num_days() > GAP_DAYS)
        .map(|i| format!("{} → {}", d.dates[i - 1], d.dates[i]))
        .collect();
    println!("休市超過 {GAP_DAYS} 天：{}", long_gaps.join("、"));

    // ---------------------------------------------------------------- 逐年往前測
    let mut all_a: Vec<DayA> = Vec::new();
    let mut nov_a: Vec<DayA> = Vec::new();
    let mut all_b: Vec<DayB> = Vec::new();
    let mut nov_b: Vec<DayB> = Vec::new();
    let mut p_of = vec![f64::NAN; n];
    let mut base_of = vec![f64::NAN; n];
    let mut sigma_of = vec![f64::NAN; n];
    for year in FIRST_YEAR..=LAST_YEAR {
        let test: Vec<usize> = (0..n).filter(|&i| d.dates[i].year() == year).collect();
        if test.is_empty() {
            continue;
        }
        let start = test[0];
        let train_a: Vec<usize> = (0..start.saturating_sub(PURGE_A)).collect();
        let fit = FitA::fit(&p, &train_a);
        // B：對數的 20 日、60 日波動 → 對數的未來 20 日波動
        let train_b: Vec<usize> = (0..start.saturating_sub(PURGE_B))
            .filter(|&i| p.fv20[i].is_some_and(|v| v > 0.0) && p.vol20[i].is_some_and(|v| v > 0.0) && p.vol60[i].is_some_and(|v| v > 0.0))
            .collect();
        let xb = vec![
            train_b.iter().map(|&i| p.vol20[i].expect("已篩選").ln()).collect::<Vec<_>>(),
            train_b.iter().map(|&i| p.vol60[i].expect("已篩選").ln()).collect::<Vec<_>>(),
        ];
        let yb: Vec<f64> = train_b.iter().map(|&i| p.fv20[i].expect("已篩選").ln()).collect();
        let (bb, wb) = ols(&xb, &yb);
        for (k, &i) in test.iter().enumerate() {
            let pr = fit.predict(&p, i);
            p_of[i] = pr;
            base_of[i] = fit.base;
            if let Some(r) = p.fwd10[i] {
                let day = DayA { i, p: pr, base: fit.base, y: f64::from(u8::from(r < DOWN)) };
                all_a.push(day);
                if k % H_DOWN == 0 {
                    nov_a.push(day);
                }
            }
            if let (Some(v20), Some(v60)) = (p.vol20[i].filter(|v| *v > 0.0), p.vol60[i].filter(|v| *v > 0.0)) {
                let sigma = (bb + wb[0] * v20.ln() + wb[1] * v60.ln()).exp();
                sigma_of[i] = sigma;
                if let Some(r20) = p.ret20[i] {
                    let half = Z75 * sigma * (H_RANGE as f64 / 252.0).sqrt();
                    let day = DayB { i, sigma, inside: r20.abs() <= half, fv: p.fv20[i] };
                    all_b.push(day);
                    if k % H_RANGE == 0 {
                        nov_b.push(day);
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- 大空頭的日期（照資料檢查）
    let idx_on_or_after = |s: &str| -> Result<usize> {
        let t: NaiveDate = s.parse()?;
        d.dates.iter().position(|x| *x >= t).with_context(|| format!("{s} 之後沒有資料"))
    };
    let mut crashes: Vec<(&str, usize, usize)> = Vec::new();
    println!("\n【大空頭的日期】");
    for (name, hi, lo) in CRASHES {
        let (mut a, mut b) = (idx_on_or_after(hi)?, idx_on_or_after(lo)?);
        let around = |i: usize| i.saturating_sub(10)..=(i + 10).min(n - 1);
        let top = around(a).max_by(|x, y| d.close[*x].total_cmp(&d.close[*y])).expect("非空");
        let bottom = around(b).min_by(|x, y| d.close[*x].total_cmp(&d.close[*y])).expect("非空");
        let mut note = Vec::new();
        if top != a {
            note.push(format!("高點改成 {}（{:.2} > {:.2}）", d.dates[top], d.close[top], d.close[a]));
            a = top;
        }
        if bottom != b {
            note.push(format!("低點改成 {}（{:.2} < {:.2}）", d.dates[bottom], d.close[bottom], d.close[b]));
            b = bottom;
        }
        println!(
            "  {name}：{} {:.2} → {} {:.2}（{:+.1}%，{} 個交易日）{}",
            d.dates[a],
            d.close[a],
            d.dates[b],
            d.close[b],
            (d.close[b] / d.close[a] - 1.0) * 100.0,
            b - a,
            if note.is_empty() { "；和資料相符".to_string() } else { format!("；{}", note.join("、")) }
        );
        crashes.push((name, a, b));
    }
    let in_crash = |i: usize| crashes.iter().any(|(_, a, b)| (*a..=*b).contains(&i));

    // ---------------------------------------------------------------- A
    let (bm, bb0) = brier(&nov_a);
    let years: Vec<i32> = (FIRST_YEAR..=LAST_YEAR).collect();
    let per_year: Vec<(f64, f64)> = years
        .iter()
        .map(|y| {
            let v: Vec<&DayA> = nov_a.iter().filter(|x| d.dates[x.i].year() == *y).collect();
            (v.iter().map(|x| (x.p - x.y).powi(2)).sum::<f64>(), v.iter().map(|x| (x.base - x.y).powi(2)).sum::<f64>())
        })
        .collect();
    let mut rng = Rng(SEED);
    let mut wins = 0usize;
    for _ in 0..DRAWS {
        let (mut sm, mut sb) = (0.0, 0.0);
        for _ in 0..per_year.len() {
            let k = (rng.next() % per_year.len() as u64) as usize;
            sm += per_year[k].0;
            sb += per_year[k].1;
        }
        wins += usize::from(sm < sb);
    }
    let boot = wins as f64 / DRAWS as f64;
    let diffs: Vec<f64> = nov_a.iter().map(|x| (x.base - x.y).powi(2) - (x.p - x.y).powi(2)).collect();
    let md = diffs.iter().sum::<f64>() / diffs.len() as f64;
    let t = md / (std_ddof1(&diffs) / (diffs.len() as f64).sqrt());
    let events = nov_a.iter().filter(|x| x.y > 0.5).count();
    println!("\n【A 大跌預警】不重疊 {} 天（每 10 個交易日一天，1900–2026），大跌 {events} 次（{}）", nov_a.len(), pct(events as f64 / nov_a.len() as f64));
    println!("  Brier：模型 {bm:.5}、平常的機率 {bb0:.5}；以年重抽 {DRAWS} 次，模型比較準 {}（t = {t:.2}）", pct(boot));
    let g = groups(&nov_a);
    println!("  分 5 組（平均預測 → 實際）：{}", g.iter().map(|(a, b, k)| format!("{} → {}（{k} 天）", pct(*a), pct(*b))).collect::<Vec<_>>().join("、"));
    let a2 = g.iter().all(|(a, b, _)| (a - b).abs() <= 0.05);
    let crash_a: Vec<DayA> = nov_a.iter().copied().filter(|x| in_crash(x.i)).collect();
    let ca_p = crash_a.iter().map(|x| x.p).sum::<f64>() / crash_a.len() as f64;
    let ca_y = crash_a.iter().map(|x| x.y).sum::<f64>() / crash_a.len() as f64;
    let ca_b = crash_a.iter().map(|x| x.base).sum::<f64>() / crash_a.len() as f64;
    println!("  7 段大空頭合起來（{} 天）：平均預測 {}、實際 {}、平常的機率 {}", crash_a.len(), pct(ca_p), pct(ca_y), pct(ca_b));
    let a3 = ca_p >= 0.5 * ca_y;

    // ---------------------------------------------------------------- B
    let cov = coverage(&nov_b);
    let crash_b: Vec<DayB> = nov_b.iter().copied().filter(|x| in_crash(x.i)).collect();
    let cov_c = coverage(&crash_b);
    println!("\n【B 灰色範圍】不重疊 {} 天（每 20 個交易日一天）：落在 25%～75% 範圍裡 {}", nov_b.len(), pct(cov));
    println!("  7 段大空頭合起來（{} 天）：落在範圍裡 {}", crash_b.len(), pct(cov_c));

    // ---------------------------------------------------------------- 每段大空頭（只描述）
    println!("\n【每段大空頭】（大跌：平均預測／實際／平常；範圍：落在裡面、實際波動 ÷ 預測波動；跌最兇的 10 天開始那天）");
    let mut per_crash = Vec::new();
    for (name, a, b) in &crashes {
        let va: Vec<&DayA> = all_a.iter().filter(|x| (*a..=*b).contains(&x.i)).collect();
        let vb: Vec<&DayB> = all_b.iter().filter(|x| (*a..=*b).contains(&x.i)).collect();
        let k = va.len() as f64;
        let (mp, my, mb) = (va.iter().map(|x| x.p).sum::<f64>() / k, va.iter().map(|x| x.y).sum::<f64>() / k, va.iter().map(|x| x.base).sum::<f64>() / k);
        let cb = vb.iter().filter(|x| x.inside).count() as f64 / vb.len().max(1) as f64;
        let ratio: Vec<f64> = vb.iter().filter_map(|x| x.fv.map(|f| f / x.sigma)).collect();
        let rmed = median(ratio);
        let worst = (*a..=*b).filter(|&i| p.fwd10[i].is_some()).min_by(|x, y| p.fwd10[*x].unwrap_or(0.0).total_cmp(&p.fwd10[*y].unwrap_or(0.0)));
        let w_text = worst.map_or("—".to_string(), |i| {
            let before = (i.saturating_sub(20)..i).map(|j| p_of[j]).filter(|v| v.is_finite()).fold(f64::NAN, f64::max);
            format!(
                "{} 起 10 天 {:+.1}%：那天的預測 {}（平常 {} 的 {:.1} 倍），之前 20 天最高 {}",
                d.dates[i],
                p.fwd10[i].unwrap_or(f64::NAN) * 100.0,
                pct(p_of[i]),
                pct(base_of[i]),
                p_of[i] / base_of[i],
                pct(before)
            )
        });
        println!("  {name}：大跌 {}／{}／{}；範圍 {}、{:.2} 倍；{w_text}", pct(mp), pct(my), pct(mb), pct(cb), rmed);
        per_crash.push(json!({"name": name, "from": d.dates[*a].to_string(), "to": d.dates[*b].to_string(),
            "p_mean": mp, "actual": my, "base": mb, "coverage": cb, "vol_ratio_median": rmed,
            "worst_start": worst.map(|i| d.dates[i].to_string()), "worst_ret10": worst.and_then(|i| p.fwd10[i]),
            "worst_p": worst.map(|i| p_of[i]), "worst_base": worst.map(|i| base_of[i])}));
    }

    // ---------------------------------------------------------------- 每一天、每 20 年（只描述）
    let (bm_all, bb_all) = brier(&all_a);
    let crash_all: Vec<&DayA> = all_a.iter().filter(|x| in_crash(x.i)).collect();
    let k = crash_all.len() as f64;
    println!(
        "\n【每一天都算】大跌 Brier 模型 {bm_all:.5}、平常 {bb_all:.5}；大空頭裡平均預測 {}、實際 {}；範圍整體 {}、大空頭裡 {}",
        pct(crash_all.iter().map(|x| x.p).sum::<f64>() / k),
        pct(crash_all.iter().map(|x| x.y).sum::<f64>() / k),
        pct(coverage(&all_b)),
        pct(coverage(&all_b.iter().copied().filter(|x| in_crash(x.i)).collect::<Vec<_>>()))
    );
    println!("  分 5 組（每一天）：{}", groups(&all_a).iter().map(|(a, b, _)| format!("{} → {}", pct(*a), pct(*b))).collect::<Vec<_>>().join("、"));
    println!("\n【每 20 年】（不重疊的日子：大跌 Brier 模型／平常、大跌次數；範圍裡的比例）");
    let mut eras = Vec::new();
    for e0 in (FIRST_YEAR..=LAST_YEAR).step_by(20) {
        let e1 = (e0 + 19).min(LAST_YEAR);
        let va: Vec<DayA> = nov_a.iter().copied().filter(|x| (e0..=e1).contains(&d.dates[x.i].year())).collect();
        let vb: Vec<DayB> = nov_b.iter().copied().filter(|x| (e0..=e1).contains(&d.dates[x.i].year())).collect();
        let (m, b) = brier(&va);
        let ev = va.iter().filter(|x| x.y > 0.5).count();
        println!("  {e0}–{e1}：{m:.5}／{b:.5}（{}），大跌 {ev} 次；範圍 {}", if m < b { "模型較準" } else { "平常較準" }, pct(coverage(&vb)));
        eras.push(json!({"from": e0, "to": e1, "brier_model": m, "brier_base": b, "events": ev, "coverage": coverage(&vb)}));
    }

    // ---------------------------------------------------------------- 標準
    let mark = |ok: bool| if ok { "通過" } else { "沒通過" };
    let a1 = boot >= 0.95;
    let b1 = (0.45..=0.55).contains(&cov);
    let b2 = cov_c >= 0.40;
    println!("\n【事先定好的標準】");
    println!("A1 大跌預警比平常的機率準（以年重抽，模型較準 ≥ 95%）：{}（{}）", mark(a1), pct(boot));
    println!("A2 分 5 組，每組實際和平均預測差 ≤ 5 個百分點：{}", mark(a2));
    println!("A3 大空頭裡平均預測 ≥ 實際的一半：{}（{} 對 {}）", mark(a3), pct(ca_p), pct(ca_y));
    println!("B1 灰色範圍整體 45%～55%：{}（{}）", mark(b1), pct(cov));
    println!("B2 大空頭裡落在範圍 ≥ 40%：{}（{}）", mark(b2), pct(cov_c));

    if let Some(out) = args.get(1) {
        let j = json!({
            "prereg": "docs/preregistration/dow_crash_check.md",
            "days": n, "first": d.dates[0].to_string(), "last": d.dates[n - 1].to_string(),
            "a": {"samples": nov_a.len(), "events": events, "brier_model": bm, "brier_base": bb0, "boot_model_better": boot, "t": t,
                  "groups": g.iter().map(|(a, b, k)| json!({"pred": a, "actual": b, "n": k})).collect::<Vec<_>>(),
                  "crash_pred": ca_p, "crash_actual": ca_y, "crash_base": ca_b},
            "b": {"samples": nov_b.len(), "coverage": cov, "crash_coverage": cov_c},
            "crashes": per_crash, "eras": eras,
            "pass": {"a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2": b2},
        });
        std::fs::write(out, serde_json::to_string_pretty(&j)?).with_context(|| format!("寫不了 {out}"))?;
        println!("\n寫好 {out}");
    }
    Ok(())
}

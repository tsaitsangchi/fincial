//! 個股未來走勢：一天一天往前推、每天重新比對（docs/preregistration/stock_path_daily.md，2026-12-14 事先設定）。
//! 只跑一次：結果檔已經存在就不跑。
//!
//! - 方法 A（`fincial_app::stockpath::simulate`）：每天找最像的 200 個過去例子、抽一個的隔天漲跌，推到第 30 個交易日，每個樣本 50 條。
//! - 對照：灰色範圍（風險模型）；頁面的一個月方向機率（最像的 200 個例子一個月後上漲的比例，用 2016–2020 全部樣本做保序校準）。
//! - 樣本：形狀比對的樣本每一檔照日期排、每 4 個取 1 個（第 1、5、9…個），2016 年起、要有風險模型的預測波動、m > 0、
//!   算得出今天的趨勢狀態。樣本的編號＝CSV 的列號（0 起），亂數種子＝20261214 ＋ 編號。
//! - 檢驗（2021 起；每一檔每一天的差先取每個月的平均，再一個月一個月比，t ≥ 2）：
//!   1. 25%、75% 兩條線第 1–30 天的分位數損失（30 天都已知的樣本），A 比灰色範圍小；
//!   2. 實際落在 A 的 25%–75% 之間的比例（第 1–30 天一起算）在 45%–55%；
//!   3. 第 20 天的方向：A 校正後的 Brier 比頁面的一個月方向機率小。
//! - 跑之前先做兩個技術檢查，不看 A 的任何成績；沒過就停，不寫結果檔：
//!   - 頁面的原始比例和 ml/stock_dir_export.py（Python）算的一樣；
//!   - 樣本接著走真的 5 天，形狀、趨勢、最高（低）點和 5 天後的樣本一樣（轉向規則對上真資料）。
//!
//! 用法：FINCIAL_DB=data/fincial.db ml/.venv/bin/python ml/stock_path_export.py
//!       nice -n 5 cargo run --release -p fincial-cli --example stock_path_check

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::{Datelike, Duration, NaiveDate};
use fincial_app::stockdir_ai::{self, Iso};
use fincial_app::stockpath::{self as sp, Library, Row, Sim, Trend, HORIZON, K, LOOK, QS};
use serde_json::json;

const SAMPLES: &str = "data/stock_path_samples.csv";
const DIR_SAMPLES: &str = "data/stock_dir_samples.csv";
const OUT: &str = "data/stock_path_check.json";
/// 保序校準用的年份、算成績從哪一年開始
const CAL: (i32, i32) = (2016, 2020);
const TEST_FROM: i32 = 2021;
/// 通過的條件（事先設定）
const T_MIN: f64 = 2.0;
const COVER: (f64, f64) = (0.45, 0.55);

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 平行算 `n` 個；每個執行緒有自己的計算空間。`label` 不是空的就每 500 個印一次進度
fn par_map<T: Send>(n: usize, threads: usize, label: &str, f: impl Fn(usize, &mut Vec<(f64, u32)>) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let start = Instant::now();
    let (f, next, done) = (&f, &next, &done);
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(move || {
                    let mut buf = Vec::new();
                    let mut got = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        got.push((i, f(i, &mut buf)));
                        let d = done.fetch_add(1, Ordering::Relaxed) + 1;
                        if !label.is_empty() && (d % 500 == 0 || d == n) {
                            eprintln!("  {label}：{d}/{n}（{:.0} 秒）", start.elapsed().as_secs_f64());
                        }
                    }
                    got
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().expect("執行緒出錯")).collect()
    });
    let mut all: Vec<(usize, T)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|x| x.0);
    all.into_iter().map(|x| x.1).collect()
}

/// 一個樣本要記的：A 每天的 25%、50%、75%，第 20、30 天上漲的條數比例；不重新比對的做法每天的 25%、75%、第 30 天上漲的比例
struct Res {
    a: [[f64; HORIZON]; 3],
    d: [[f64; HORIZON]; 2],
    a20: f64,
    a30: f64,
    d30: f64,
}

fn summarize(sim: &Sim, lib: &Library) -> Res {
    let mut col: Vec<f64> = Vec::with_capacity(K);
    let mut a = [[f64::NAN; HORIZON]; 3];
    for t in 0..HORIZON {
        for (k, q) in [0.25, 0.5, 0.75].into_iter().enumerate() {
            col.clear();
            col.extend(sim.paths.iter().map(|p| p[t]));
            a[k][t] = sp::quantile(&mut col, q);
        }
    }
    let up = |t: usize| sim.paths.iter().filter(|p| p[t] > 0.0).count() as f64 / sim.paths.len() as f64;
    let mut d = [[f64::NAN; HORIZON]; 2];
    let mut d30 = f64::NAN;
    for t in 0..HORIZON {
        col.clear();
        col.extend(sim.first.iter().map(|&x| lib.fwd[x as usize * HORIZON + t]).filter(|v| v.is_finite()));
        if col.is_empty() {
            continue;
        }
        if t == HORIZON - 1 {
            d30 = col.iter().filter(|v| **v > 0.0).count() as f64 / col.len() as f64;
        }
        for (k, q) in QS.into_iter().enumerate() {
            d[k][t] = sp::quantile(&mut col, q);
        }
    }
    Res { a, d, a20: up(sp::DIR_DAY - 1), a30: up(HORIZON - 1), d30 }
}

/// 兩條線（25%、75%）的分位數損失，第 `days` 天的平均
fn loss2(y: &[f64], lo: impl Fn(usize) -> f64, hi: impl Fn(usize) -> f64, days: std::ops::Range<usize>) -> f64 {
    let n = days.len() as f64;
    days.map(|t| sp::pinball(QS[0], y[t], lo(t)) + sp::pinball(QS[1], y[t], hi(t))).sum::<f64>() / (2.0 * n)
}

/// 月平均的差：(月數, t)
fn monthly_t(dates: &[NaiveDate], d: &[f64]) -> (usize, f64) {
    let m = stockdir_ai::monthly(dates, d);
    (m.len(), stockdir_ai::t_stat(&m))
}

fn peak_mb() -> f64 {
    std::fs::read_to_string("/proc/self/status")
        .ok()
        .and_then(|s| s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok()))
        .map_or(f64::NAN, |kb| kb / 1024.0)
}

fn main() -> Result<()> {
    if Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：事先設定只跑一次");
    }
    let t0 = Instant::now();
    let rows: Vec<Row> = sp::load(Path::new(SAMPLES))?;
    if rows.is_empty() {
        bail!("{SAMPLES} 沒有樣本");
    }
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).saturating_sub(2).max(1);
    let first = rows.iter().map(|r| r.date).min().unwrap();
    let last = rows.iter().map(|r| r.date).max().unwrap();
    println!("樣本 {} 筆（{first}～{last}），用 {threads} 個執行緒", rows.len());

    // 每一年的圖庫（那年 1 月 1 日前 30 天以前、20 天的結果已知；太少就不算，和 Python 一樣）
    let jan1 = |y: i32| NaiveDate::from_ymd_opt(y, 1, 1).unwrap();
    let mut libs: BTreeMap<i32, Library> = BTreeMap::new();
    for y in CAL.0..=last.year() {
        let lib = Library::build(&rows, jan1(y) - Duration::days(sp::GAP_DAYS));
        if lib.len() >= K * 5 {
            libs.insert(y, lib);
        }
    }

    // 頁面的原始比例：每一筆（2016 起）最像的 200 個例子一個月後上漲的比例
    let mut page_raw = vec![f64::NAN; rows.len()];
    for (&y, lib) in &libs {
        let ids: Vec<usize> = (0..rows.len()).filter(|&i| rows[i].date.year() == y).collect();
        let raws = par_map(ids.len(), threads, "", |j, buf| {
            let p = rows[ids[j]].point();
            if p.iter().any(|v| !v.is_finite()) {
                return f64::NAN;
            }
            let near = lib.nearest(&p, K, buf);
            near.iter().map(|&a| lib.up20[a as usize]).sum::<f64>() / near.len() as f64
        });
        for (j, r) in raws.into_iter().enumerate() {
            page_raw[ids[j]] = r;
        }
        println!("  {y}：圖庫 {}，頁面原始比例 {} 筆", lib.len(), ids.len());
    }

    // 技術檢查 1：和 Python 算的頁面原始比例一樣
    let dir = stockdir_ai::load(Path::new(DIR_SAMPLES))?;
    let want: HashMap<(NaiveDate, &str), f64> = dir.iter().filter_map(|s| s.raw.map(|r| ((s.date, s.sid.as_str()), r))).collect();
    let (mut n_have, mut n_match, mut n_same, mut max_d, mut sum_d) = (0usize, 0usize, 0usize, 0.0f64, 0.0f64);
    for (i, r) in rows.iter().enumerate() {
        if !page_raw[i].is_finite() {
            continue;
        }
        n_have += 1;
        if let Some(&w) = want.get(&(r.date, r.sid.as_str())) {
            n_match += 1;
            let d = (page_raw[i] - w).abs();
            n_same += usize::from(d < 1e-6);
            max_d = max_d.max(d);
            sum_d += d;
        }
    }
    let parity = json!({
        "rust_rows": n_have, "python_rows": want.len(), "matched": n_match, "same": n_same,
        "same_share": n_same as f64 / n_match.max(1) as f64, "max_diff": max_d, "mean_diff": sum_d / n_match.max(1) as f64,
    });
    println!("技術檢查 1（頁面原始比例 Rust 對 Python）：{parity}");
    if (n_match as f64) < 0.99 * want.len() as f64 || (n_match as f64) < 0.99 * n_have as f64 || (n_same as f64) < 0.95 * n_match as f64 || max_d > 0.02 {
        bail!("頁面原始比例和 Python 算的不一樣，先查清楚（還沒算 A，不寫結果檔）");
    }

    // 技術檢查 2：樣本接著走真的 5 天，和 5 天後的樣本比
    let mut by_sid: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_sid.entry(r.sid.as_str()).or_default().push(i);
    }
    for v in by_sid.values_mut() {
        v.sort_by_key(|&i| rows[i].date);
    }
    let (mut pairs, mut shape_ok, mut no_state, mut trend_ok) = (0usize, 0usize, 0usize, 0usize);
    for v in by_sid.values() {
        for w in v.windows(2) {
            let (a, b) = (&rows[w[0]], &rows[w[1]]);
            if !a.f[4].is_finite() {
                continue;
            }
            pairs += 1;
            let (f5, s) = (a.f[4], a.m / b.m);
            let rel = |j: usize| if j + 5 < LOOK { a.l[j + 5] } else if j == LOOK - 5 { 0.0 } else { a.f[j - (LOOK - 5) - 1] };
            if !(0..LOOK).all(|j| (b.l[j] - (rel(j) - f5) * s).abs() < 1e-6) {
                continue; // 不是剛好 5 個交易日後（中間有幾天不在股票池）
            }
            shape_ok += 1;
            let (Some(mut tr), Some(tb)) = (Trend::start(a), Trend::start(b)) else {
                no_state += 1;
                continue;
            };
            for t in 0..5 {
                tr.step(a.f[t]);
            }
            trend_ok += usize::from(tr.up == tb.up && (tr.ext - (f5 + tb.ext / s)).abs() * a.m < 1e-6);
        }
    }
    let replay = json!({
        "pairs": pairs, "five_days_apart": shape_ok, "no_state": no_state, "same_trend_and_extreme": trend_ok,
        "share": trend_ok as f64 / (shape_ok - no_state).max(1) as f64,
    });
    println!("技術檢查 2（接著走 5 天）：{replay}");
    if (shape_ok as f64) < 0.9 * pairs as f64 || (trend_ok as f64) < 0.95 * (shape_ok - no_state) as f64 {
        bail!("接著走 5 天和下一個樣本對不上，先查清楚（還沒算 A，不寫結果檔）");
    }

    // 要檢驗的樣本：每一檔照日期排、每 4 個取 1 個
    let mut sel: Vec<usize> = Vec::new();
    for v in by_sid.values() {
        for (p, &i) in v.iter().enumerate() {
            let r = &rows[i];
            if p % sp::EVERY == 0 && libs.contains_key(&r.date.year()) && r.v20.is_finite() && r.m > 0.0 && page_raw[i].is_finite() {
                sel.push(i);
            }
        }
    }
    sel.sort_unstable();
    println!("要檢驗的樣本 {} 個；開始一天一天往前推（每個 {} 條 × {} 天）", sel.len(), sp::PATHS, HORIZON);

    // 一天一天往前推（一年一年，用那一年的圖庫）
    let t_sim = Instant::now();
    let mut res: HashMap<usize, Res> = HashMap::new();
    for (&y, lib) in &libs {
        let ids: Vec<usize> = sel.iter().copied().filter(|&i| rows[i].date.year() == y).collect();
        let got = par_map(ids.len(), threads, &y.to_string(), |j, buf| {
            let i = ids[j];
            sp::simulate(&rows[i], lib, sp::SEED + i as u64, buf).map(|sim| summarize(&sim, lib))
        });
        for (j, r) in got.into_iter().enumerate() {
            if let Some(r) = r {
                res.insert(ids[j], r);
            }
        }
    }
    let sim_secs = t_sim.elapsed().as_secs_f64();
    let n_none = sel.len() - res.len();
    let done: Vec<usize> = sel.iter().copied().filter(|i| res.contains_key(i)).collect();

    // 保序校準（2016–2020）
    let in_cal = |d: NaiveDate| (CAL.0..=CAL.1).contains(&d.year());
    let cal_all: Vec<usize> = (0..rows.len()).filter(|&i| in_cal(rows[i].date) && rows[i].up20.is_some() && page_raw[i].is_finite()).collect();
    let iso_page = Iso::fit(&cal_all.iter().map(|&i| page_raw[i]).collect::<Vec<_>>(), &cal_all.iter().map(|&i| rows[i].up20.unwrap()).collect::<Vec<_>>());
    let cal_sel: Vec<usize> = done.iter().copied().filter(|&i| in_cal(rows[i].date) && rows[i].up20.is_some()).collect();
    let iso_a = Iso::fit(&cal_sel.iter().map(|&i| res[&i].a20).collect::<Vec<_>>(), &cal_sel.iter().map(|&i| rows[i].up20.unwrap()).collect::<Vec<_>>());
    let up30 = |i: usize| rows[i].f[HORIZON - 1].is_finite().then(|| f64::from(u8::from(rows[i].f[HORIZON - 1] > 0.0)));
    let cal30: Vec<usize> = done.iter().copied().filter(|&i| in_cal(rows[i].date) && up30(i).is_some()).collect();
    let y30: Vec<f64> = cal30.iter().map(|&i| up30(i).unwrap()).collect();
    let iso_a30 = Iso::fit(&cal30.iter().map(|&i| res[&i].a30).collect::<Vec<_>>(), &y30);
    let iso_d30 = Iso::fit(&cal30.iter().map(|&i| res[&i].d30).collect::<Vec<_>>(), &y30);

    // 成績（2021 起）
    let test: Vec<usize> = done.iter().copied().filter(|&i| rows[i].date.year() >= TEST_FROM).collect();
    let complete: Vec<usize> = test.iter().copied().filter(|&i| rows[i].f.iter().all(|v| v.is_finite())).collect();
    let (mut dates1, mut d1, mut d_direct) = (Vec::new(), Vec::new(), Vec::new());
    let (mut la, mut lb, mut ld) = (Vec::new(), Vec::new(), Vec::new());
    let (mut l20_line, mut l20_a, mut l20_b) = (Vec::new(), Vec::new(), Vec::new());
    let mut by_day = [[0.0f64; HORIZON]; 3];
    let mut width = [[0.0f64; HORIZON]; 2];
    let mut cover = [[0usize; HORIZON]; 3];
    for &i in &complete {
        let (r, x) = (&rows[i], &res[&i]);
        let y = &r.f;
        let a = loss2(y, |t| x.a[0][t], |t| x.a[2][t], 0..HORIZON);
        let b = loss2(y, |t| sp::band(r.v20, t + 1, QS[0]), |t| sp::band(r.v20, t + 1, QS[1]), 0..HORIZON);
        let d = loss2(y, |t| x.d[0][t], |t| x.d[1][t], 0..HORIZON);
        dates1.push(r.date);
        d1.push(b - a);
        d_direct.push(d - a);
        la.push(a);
        lb.push(b);
        ld.push(d);
        l20_line.push(loss2(y, |t| sp::line(r.v20, r.m, t + 1, QS[0]), |t| sp::line(r.v20, r.m, t + 1, QS[1]), 0..sp::DIR_DAY));
        l20_a.push(loss2(y, |t| x.a[0][t], |t| x.a[2][t], 0..sp::DIR_DAY));
        l20_b.push(loss2(y, |t| sp::band(r.v20, t + 1, QS[0]), |t| sp::band(r.v20, t + 1, QS[1]), 0..sp::DIR_DAY));
        for t in 0..HORIZON {
            let (blo, bhi) = (sp::band(r.v20, t + 1, QS[0]), sp::band(r.v20, t + 1, QS[1]));
            by_day[0][t] += loss2(y, |_| x.a[0][t], |_| x.a[2][t], t..t + 1);
            by_day[1][t] += loss2(y, |_| blo, |_| bhi, t..t + 1);
            by_day[2][t] += loss2(y, |_| x.d[0][t], |_| x.d[1][t], t..t + 1);
            width[0][t] += x.a[2][t] - x.a[0][t];
            width[1][t] += bhi - blo;
            cover[0][t] += usize::from(x.a[0][t] <= y[t] && y[t] <= x.a[2][t]);
            cover[1][t] += usize::from(blo <= y[t] && y[t] <= bhi);
            cover[2][t] += usize::from(x.d[0][t] <= y[t] && y[t] <= x.d[1][t]);
        }
    }
    let nc = complete.len().max(1) as f64;
    let share = |c: &[usize; HORIZON]| c.iter().sum::<usize>() as f64 / (nc * HORIZON as f64);
    let per_day = |v: &[f64; HORIZON]| v.iter().map(|x| x / nc).collect::<Vec<_>>();
    let per_day_share = |c: &[usize; HORIZON]| c.iter().map(|x| *x as f64 / nc).collect::<Vec<_>>();
    let (m1, t1) = monthly_t(&dates1, &d1);
    let (_, t_direct) = monthly_t(&dates1, &d_direct);
    let cov_a = share(&cover[0]);

    // 第 20 天的方向（頁面的一個月方向機率 對 A 校正後）、第 30 天（只記錄）
    let with20: Vec<usize> = test.iter().copied().filter(|&i| rows[i].up20.is_some()).collect();
    let (mut dates3, mut d3, mut ba, mut bp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &i in &with20 {
        let y = rows[i].up20.unwrap();
        let (pa, pp) = (iso_a.predict(res[&i].a20), iso_page.predict(page_raw[i]));
        dates3.push(rows[i].date);
        ba.push((pa - y).powi(2));
        bp.push((pp - y).powi(2));
        d3.push((pp - y).powi(2) - (pa - y).powi(2));
    }
    let (m3, t3) = monthly_t(&dates3, &d3);
    let (mut dates30, mut d30, mut b30a, mut b30d) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for &i in test.iter().filter(|&&i| up30(i).is_some()) {
        let y = up30(i).unwrap();
        let (pa, pd) = (iso_a30.predict(res[&i].a30), iso_d30.predict(res[&i].d30));
        dates30.push(rows[i].date);
        b30a.push((pa - y).powi(2));
        b30d.push((pd - y).powi(2));
        d30.push((pd - y).powi(2) - (pa - y).powi(2));
    }
    let (_, t30) = monthly_t(&dates30, &d30);

    let pass1 = t1 >= T_MIN;
    let pass2 = (COVER.0..=COVER.1).contains(&cov_a);
    let pass3 = t3 >= T_MIN;
    let decision = match (pass1 && pass2, pass3) {
        (true, true) => "1、2、3 都過：虛線改成一天一天往前推的線（75%／25%，畫到第 30 天），一個月方向機率也改用 A（換之前先告訴使用者每一檔差多少）",
        (true, false) => "1、2 過：虛線改成一天一天往前推的線（75%／25%，畫到第 30 天）；一個月方向機率照舊",
        _ => "1 或 2 沒過：頁面不變",
    };
    let out = json!({
        "prereg": "docs/preregistration/stock_path_daily.md",
        "run_on": chrono::Local::now().format("%F %T").to_string(),
        "samples": {
            "rows": rows.len(), "selected": sel.len(), "no_state": n_none, "simulated": done.len(),
            "calibration_page_rows": cal_all.len(), "calibration_a": cal_sel.len(),
            "test": test.len(), "test_complete_30": complete.len(), "test_with_up20": with20.len(),
            "test_from": complete.iter().map(|&i| rows[i].date).min().map(|d| d.to_string()),
            "test_to": complete.iter().map(|&i| rows[i].date).max().map(|d| d.to_string()),
        },
        "checks": {"page_raw_parity": parity, "replay_5_days": replay},
        "gate1_range": {"loss_a": mean(&la), "loss_band": mean(&lb), "months": m1, "t": t1, "pass": pass1},
        "gate2_coverage": {"a": cov_a, "range": [COVER.0, COVER.1], "pass": pass2},
        "gate3_direction20": {"brier_a": mean(&ba), "brier_page": mean(&bp), "months": m3, "t": t3, "pass": pass3},
        "decision": decision,
        "recorded": {
            "direct_paths": {"loss": mean(&ld), "t_a_better": t_direct, "coverage": share(&cover[2])},
            "band_coverage": share(&cover[1]),
            "straight_lines_days_1_20": {"loss_line": mean(&l20_line), "loss_a": mean(&l20_a), "loss_band": mean(&l20_b)},
            "direction30": {"brier_a": mean(&b30a), "brier_direct": mean(&b30d), "t_a_better": t30, "n": dates30.len()},
            "loss_by_day": {"a": per_day(&by_day[0]), "band": per_day(&by_day[1]), "direct": per_day(&by_day[2])},
            "width_by_day": {"a": per_day(&width[0]), "band": per_day(&width[1])},
            "coverage_by_day": {"a": per_day_share(&cover[0]), "band": per_day_share(&cover[1]), "direct": per_day_share(&cover[2])},
            "seconds_total": t0.elapsed().as_secs_f64(), "seconds_simulation": sim_secs, "peak_mb": peak_mb(),
        },
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    println!("{}", serde_json::to_string_pretty(&out["gate1_range"])?);
    println!("{}", serde_json::to_string_pretty(&out["gate2_coverage"])?);
    println!("{}", serde_json::to_string_pretty(&out["gate3_direction20"])?);
    println!("{decision}");
    println!("已寫入 {OUT}（{:.0} 秒）", t0.elapsed().as_secs_f64());
    Ok(())
}

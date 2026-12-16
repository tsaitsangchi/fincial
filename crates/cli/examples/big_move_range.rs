//! 大波動時照過去的經驗把範圍放寬，用沒看過的年份檢驗（docs/preregistration/big_move_range.md，2026-12-15 事先設定）。
//! 只跑一次：結果檔已經存在就不跑。
//!
//! - 大波動的日子：加權指數最近 20 天的波動（`twii_vol_20`，年化）≥ 30%（預測那天的值）。
//! - 放寬：大波動的日子把波動乘上 k；k 是過去大波動日子「|實際 20 天對數報酬| ÷（0.674 × 預測波動 × √(20/252)）」的中位數，
//!   小於 1 用 1。逐年：只用那年第一個交易日往前 25 個交易日以前、結果已知的樣本學。
//! - A. 個股：AI 核心上線的配方逐年重新訓練的波動，檢驗 2021 年起。B. 大盤：資料庫 `risk-v1-walkforward` 的大盤波動，檢驗 2016 年起。
//! - 判定（各自）：1. 大波動日子深色範圍的比例更接近 50% 而且離 50% ≤ 5 個百分點；
//!   2. 常態對數分數的 d（不放寬 − 放寬）月平均 t ≥ 2；3. 全部日子深色範圍的比例離 50% ≤ 3 個百分點。
//!
//! 用法：nice -n 5 cargo run --release -p fincial-cli --example big_move_range

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, bail};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::{boot_p, monthly, t_stat};
use fincial_app::stockvol_ai::{self as sv};
use fincial_storage::{RiskStorage, SqliteStorage};
use serde_json::{Value, json};

const OUT: &str = "data/big_move_range.json";
/// 大波動：加權指數 20 日波動（年化）≥ 30%
const BIG: f64 = 0.30;
/// 學 k 的截止：檢驗年第一個交易日往前幾個交易日（和模型逐年重新訓練相同）
const PURGE: i64 = 25;
const STOCK_TEST_FROM: i32 = 2021;
const MARKET_TEST_FROM: i32 = 2016;
const T_MIN: f64 = 2.0;
/// 條件 1：放寬以後大波動日子的比例離 50% 不超過
const BIG_GAP: f64 = 0.05;
/// 條件 3：全部日子的比例離 50% 不超過
const ALL_GAP: f64 = 0.03;
const B: usize = 5000;
const BOOT_SEED: u64 = 20_261_215;
const Z90: f64 = 1.281_551_565_544_600_4;
/// 參考（只記）：個股自己的「像今天的日子」：最近 20 天的波動 ≥ 80%、20 天漲跌 ≤ −14.2%
const REF_VOL: f64 = 0.80;
const REF_RET: f64 = -0.142;

/// 一個樣本：預測那天、交易日序號、預測的波動（年化）、實際的 20 天對數報酬、實際的 ln 20 日波動、是不是大波動
#[derive(Clone)]
struct Obs {
    date: NaiveDate,
    day: i64,
    vol: f64,
    r20: Option<f64>,
    ln_actual: Option<f64>,
    big: bool,
}

fn h() -> f64 {
    (20.0f64 / 252.0).sqrt()
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
}

fn mean(v: &[f64]) -> f64 {
    if v.is_empty() { f64::NAN } else { v.iter().sum::<f64>() / v.len() as f64 }
}

fn inside(vol: f64, r: f64, z: f64) -> bool {
    r.abs() <= z * vol * h()
}

/// 常態分布的對數分數（越小越好）：ln s + r² / (2 s²)，s = 波動 × √(20/252)
fn score(vol: f64, r: f64) -> f64 {
    let s = vol * h();
    s.ln() + r * r / (2.0 * s * s)
}

/// 一個部分的檢驗：`years` 每一年只用截止以前的大波動樣本學 k，放寬那年的大波動樣本
fn part(obs: &[Obs], years: std::ops::RangeInclusive<i32>) -> Value {
    struct T {
        date: NaiveDate,
        big: bool,
        vol: f64,
        new: f64,
        r: f64,
        ln_actual: Option<f64>,
    }
    let mut tests: Vec<T> = Vec::new();
    let mut ks: Vec<Value> = Vec::new();
    for y in years {
        let Some(first) = obs.iter().filter(|o| o.date.year() == y).map(|o| o.day).min() else { continue };
        let cut = first - PURGE;
        let ratios: Vec<f64> = obs
            .iter()
            .filter(|o| o.day < cut && o.big)
            .filter_map(|o| o.r20.map(|r| r.abs() / (sv::Z75 * o.vol * h())))
            .filter(|x| x.is_finite())
            .collect();
        let n_learn = ratios.len();
        let k_raw = median(ratios).unwrap_or(1.0);
        let k = k_raw.max(1.0);
        let mut n_big = 0usize;
        for o in obs.iter().filter(|o| o.date.year() == y) {
            let Some(r) = o.r20 else { continue };
            n_big += usize::from(o.big);
            tests.push(T { date: o.date, big: o.big, vol: o.vol, new: if o.big { o.vol * k } else { o.vol }, r, ln_actual: o.ln_actual });
        }
        ks.push(json!({"year": y, "k_raw": k_raw, "k": k, "n_learn": n_learn, "n_big_test": n_big}));
    }
    let big: Vec<&T> = tests.iter().filter(|t| t.big).collect();
    let share = |v: &[&T], z: f64, new: bool| -> f64 {
        v.iter().filter(|t| inside(if new { t.new } else { t.vol }, t.r, z)).count() as f64 / v.len().max(1) as f64
    };
    let all: Vec<&T> = tests.iter().collect();
    let (cov_old, cov_new) = (share(&big, sv::Z75, false), share(&big, sv::Z75, true));
    let (all_old, all_new) = (share(&all, sv::Z75, false), share(&all, sv::Z75, true));
    let d: Vec<f64> = big.iter().map(|t| score(t.vol, t.r) - score(t.new, t.r)).collect();
    let dates: Vec<NaiveDate> = big.iter().map(|t| t.date).collect();
    let m = monthly(&dates, &d);
    let t = t_stat(&m);
    let sq = |new: bool| -> f64 {
        mean(&big.iter().filter_map(|t| t.ln_actual.map(|a| ((if new { t.new } else { t.vol }).ln() - a).powi(2))).collect::<Vec<_>>())
    };
    let c1 = (cov_new - 0.5).abs() < (cov_old - 0.5).abs() && (cov_new - 0.5).abs() <= BIG_GAP;
    let c2 = t >= T_MIN;
    let c3 = (all_new - 0.5).abs() <= ALL_GAP;
    let mut by_year: BTreeMap<i32, Vec<&T>> = BTreeMap::new();
    for t in &big {
        by_year.entry(t.date.year()).or_default().push(t);
    }
    let years_out: Vec<Value> = by_year
        .iter()
        .map(|(y, v)| {
            let dd: Vec<f64> = v.iter().map(|t| score(t.vol, t.r) - score(t.new, t.r)).collect();
            json!({"year": y, "n": v.len(), "cover_old": share(v, sv::Z75, false), "cover_new": share(v, sv::Z75, true), "mean_d": mean(&dd)})
        })
        .collect();
    json!({
        "k": ks,
        "n_test": tests.len(), "n_big": big.len(), "months_big": m.len(),
        "big_cover_old": cov_old, "big_cover_new": cov_new,
        "big_cover80_old": share(&big, Z90, false), "big_cover80_new": share(&big, Z90, true),
        "all_cover_old": all_old, "all_cover_new": all_new,
        "mean_d": mean(&d), "t": t, "p_better": boot_p(&m, B, BOOT_SEED),
        "sq_err_old": sq(false), "sq_err_new": sq(true),
        "by_year": years_out,
        "criteria": {"1_closer_to_half": c1, "2_score_t": c2, "3_overall": c3},
        "passed": c1 && c2 && c3,
    })
}

fn line(name: &str, p: &Value) {
    let f = |k: &str| p[k].as_f64().unwrap_or(f64::NAN);
    println!(
        "{name}：大波動 {} 筆、{} 個月；深色範圍 {:.1}% → {:.1}%（淺色 {:.1}% → {:.1}%）；全部日子 {:.1}% → {:.1}%；d 平均 {:+.4}，月平均 t {:.2}，P {:.1}%；平方誤差 {:.4} → {:.4}；條件 {}；{}",
        p["n_big"], p["months_big"], f("big_cover_old") * 100.0, f("big_cover_new") * 100.0,
        f("big_cover80_old") * 100.0, f("big_cover80_new") * 100.0, f("all_cover_old") * 100.0, f("all_cover_new") * 100.0,
        f("mean_d"), f("t"), f("p_better") * 100.0, f("sq_err_old"), f("sq_err_new"), p["criteria"],
        if p["passed"].as_bool() == Some(true) { "通過" } else { "沒通過" }
    );
    for k in p["k"].as_array().into_iter().flatten() {
        println!("   {} 年：k {:.3}（學到 {:.3}，{} 筆），檢驗的大波動 {} 筆", k["year"], k["k"].as_f64().unwrap_or(f64::NAN), k["k_raw"].as_f64().unwrap_or(f64::NAN), k["n_learn"], k["n_big_test"]);
    }
}

fn main() -> Result<()> {
    if Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（事先設定）");
    }
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let t0 = Instant::now();

    // 大盤：20 日波動、未來 20 日波動、含息報酬指數 t → t+20 的對數報酬
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let m = fincial_app::data::market_data(&store)?;
    let v20 = m.features.get("twii_vol_20").context("沒有 twii_vol_20")?;
    let mvol: HashMap<NaiveDate, f64> = m.dates.iter().zip(v20).filter_map(|(d, v)| v.map(|v| (*d, v))).collect();
    let fvol = m.future_vol();
    let mr20: Vec<Option<f64>> = (0..m.dates.len())
        .map(|i| {
            let w: Option<Vec<f64>> = m.ret_next.get(i..i + 20)?.iter().copied().collect();
            w.map(|w| w.iter().map(|r| (1.0 + r).ln()).sum())
        })
        .collect();
    let mut wf: HashMap<NaiveDate, f64> = HashMap::new();
    store.for_each_risk_prediction("risk-v1-walkforward", "market", &mut |date, id, metric, v| {
        if id == "TAIEX" && metric == "pred_vol_20" {
            wf.insert(date, v);
        }
    })?;
    let market: Vec<Obs> = (0..m.dates.len())
        .filter_map(|i| {
            let vol = *wf.get(&m.dates[i])?;
            Some(Obs {
                date: m.dates[i],
                day: i as i64,
                vol,
                r20: mr20[i],
                ln_actual: fvol[i].filter(|v| *v > 0.0).map(f64::ln),
                big: mvol.get(&m.dates[i]).is_some_and(|v| *v >= BIG),
            })
        })
        .collect();
    println!(
        "大盤：{} 天有逐年預測（{}～{}），其中大波動 {} 天；{:.0} 秒",
        market.len(),
        market.first().map_or(String::new(), |o| o.date.to_string()),
        market.last().map_or(String::new(), |o| o.date.to_string()),
        market.iter().filter(|o| o.big).count(),
        t0.elapsed().as_secs_f64()
    );

    // 個股：AI 核心上線的配方逐年重新訓練
    let d = sv::load(Path::new(&db))?;
    let g = sv::Genome::from_text(sv::LIVE_RECIPE, sv::FEATURES.len()).context("上線的配方讀不懂")?;
    let first_year = d.date.first().map_or(2012, |x| x.year());
    let last_year = d.date.last().map_or(STOCK_TEST_FROM, |x| x.year());
    let folds = sv::folds(&d, first_year..=last_year);
    println!("個股：面板 {} 列，逐年預測 {} 年（{}）；開始訓練，{:.0} 秒", d.date.len(), folds.len(), folds.iter().map(|f| f.year.to_string()).collect::<Vec<_>>().join("、"), t0.elapsed().as_secs_f64());
    let preds = sv::walk(&folds, &g);
    let mut stocks: Vec<Obs> = Vec::with_capacity(preds.len());
    let mut own: Vec<Obs> = Vec::with_capacity(preds.len());
    for (i, p) in preds {
        let vol = p.exp();
        if !vol.is_finite() || vol <= 0.0 {
            continue;
        }
        let o = Obs { date: d.date[i], day: d.day[i], vol, r20: d.r20[i], ln_actual: d.y[i], big: mvol.get(&d.date[i]).is_some_and(|v| *v >= BIG) };
        let (v20s, r20s) = (d.raw[i][0], d.raw[i][11]);
        own.push(Obs { big: v20s.is_finite() && r20s.is_finite() && v20s >= REF_VOL && r20s <= REF_RET, ..o.clone() });
        stocks.push(o);
    }
    stocks.sort_by_key(|o| (o.day, o.date));
    own.sort_by_key(|o| (o.day, o.date));
    println!("個股：{} 筆預測，其中大波動 {} 筆；{:.0} 秒", stocks.len(), stocks.iter().filter(|o| o.big).count(), t0.elapsed().as_secs_f64());

    let a = part(&stocks, STOCK_TEST_FROM..=last_year);
    let a_ref = part(&own, STOCK_TEST_FROM..=last_year);
    let b = part(&market, MARKET_TEST_FROM..=m.dates.last().map_or(MARKET_TEST_FROM, |x| x.year()));
    line("A. 個股灰色範圍", &a);
    line("   參考：個股自己的「像今天的日子」", &a_ref);
    line("B. 大盤範圍", &b);

    let out = json!({
        "at": chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string(),
        "secs": t0.elapsed().as_secs_f64(),
        "big_threshold": BIG,
        "stocks": a,
        "stocks_reference_own": a_ref,
        "market": b,
        "folds": folds.iter().map(|f| f.year).collect::<Vec<_>>(),
        "recipe": sv::LIVE_RECIPE,
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    println!("寫進 {OUT}；{:.0} 秒", t0.elapsed().as_secs_f64());
    Ok(())
}

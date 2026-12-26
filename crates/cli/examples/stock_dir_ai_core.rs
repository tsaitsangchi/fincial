//! AI 核心挑戰個股一個月方向（docs/preregistration/stock_dir_ai_core.md，2026-12-14 事先設定）。只跑一次：結果檔已經存在就不跑。
//!
//! - 對手：現在頁面上的「一個月後上漲的機會」（形狀比對最像的 200 個例子，用 2016–2020 的樣本外結果做保序校準）。
//! - AI 核心：`fincial_app::stockdir_ai`，小神經網路、3 個亂數平均；配方由自我進化只看 2016–2020 每年的樣本外預測找，
//!   同樣用 2016–2020 的樣本外預測做保序校準。
//! - 檢驗期 2021 年起（每年用那年以前的樣本重新訓練）：三個條件都成立才算通過——
//!   1. 逐筆比 Brier，d =（現在的方法 − AI 核心），月平均的 t ≥ 2；
//!   2. AI 核心校正後分 5 組，每組預測和實際差 ≤ 5 個百分點；
//!   3. AI 核心比「每次都猜平常的上漲比例」準：月平均重抽 5,000 次，平均大於 0 的比例 ≥ 0.8。
//!
//! 用法：FINCIAL_DB=data/fincial.db ml/.venv/bin/python ml/stock_dir_export.py
//!       nice -n 5 cargo run --release -p fincial-cli --example stock_dir_ai_core

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::{self, Iso};
use serde_json::json;

const SAMPLES: &str = "data/stock_dir_samples.csv";
const OUT: &str = "data/stock_dir_ai_core.json";
/// 選配方期、檢驗期從哪一年開始
const SELECT: (i32, i32) = (2016, 2020);
const TEST_FROM: i32 = 2021;
/// 通過的條件（事先設定）
const T_MIN: f64 = 2.0;
const CAL_TOL: f64 = 0.05;
const P_MIN: f64 = 0.8;
/// 月平均重抽幾次、亂數種子
const B: usize = 5000;
const BOOT_SEED: u64 = 20_261_214;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn main() -> Result<()> {
    if Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（事先設定）");
    }
    let t0 = Instant::now();
    let s = stockdir_ai::load(Path::new(SAMPLES))?;
    let last_year = s.iter().map(|x| x.date.year()).max().unwrap_or(TEST_FROM);
    let sel = stockdir_ai::folds(&s, SELECT.0..=SELECT.1);
    let tst = stockdir_ai::folds(&s, TEST_FROM..=last_year);
    println!(
        "樣本 {} 筆（{}～{}）；選配方期 {} 年、檢驗期 {} 年；每年的訓練樣本 {}",
        s.len(),
        s.iter().map(|x| x.date).min().map_or(String::new(), |d| d.to_string()),
        s.iter().map(|x| x.date).max().map_or(String::new(), |d| d.to_string()),
        sel.len(),
        tst.len(),
        sel.iter().chain(&tst).map(|f| format!("{}:{}", f.year, f.x.len())).collect::<Vec<_>>().join("、")
    );

    // 1. 自我進化：只看 2016–2020
    let sr = stockdir_ai::search(&s, &sel, stockdir_ai::start_genome(), stockdir_ai::ROUNDS, stockdir_ai::MUTANTS, &mut |l| println!("{l}"));
    println!("選出的配方：{}（選配方期 Brier {:.5}，起點 {:.5}）；{:.0} 秒", sr.champion_describe, sr.champion_score, sr.start_score, t0.elapsed().as_secs_f64());

    // 2. 校正：兩邊都用 2016–2020 的樣本外結果（結果已知、兩邊都有預測的樣本）
    let in_sel = |d: NaiveDate| (SELECT.0..=SELECT.1).contains(&d.year());
    let cal_rows: Vec<(f64, f64, f64)> = sr
        .champion_preds
        .iter()
        .filter(|&&(i, _)| in_sel(s[i].date))
        .filter_map(|&(i, p)| Some((p, s[i].raw?, s[i].up?)))
        .collect();
    let iso_ai = Iso::fit(&cal_rows.iter().map(|r| r.0).collect::<Vec<_>>(), &cal_rows.iter().map(|r| r.2).collect::<Vec<_>>());
    let iso_an = Iso::fit(&cal_rows.iter().map(|r| r.1).collect::<Vec<_>>(), &cal_rows.iter().map(|r| r.2).collect::<Vec<_>>());
    let base = mean(&cal_rows.iter().map(|r| r.2).collect::<Vec<_>>());

    // 3. 檢驗期：用選出的配方每年重新訓練
    let preds = stockdir_ai::walk(&tst, &sr.champion);
    let mut rows: Vec<(NaiveDate, f64, f64, f64, f64)> = preds
        .iter()
        .filter_map(|&(i, p)| Some((s[i].date, s[i].up?, iso_ai.predict(p), iso_an.predict(s[i].raw?), p)))
        .collect();
    rows.sort_by_key(|r| r.0);
    if rows.is_empty() {
        bail!("檢驗期沒有兩邊都有預測、結果已知的樣本");
    }
    let dates: Vec<NaiveDate> = rows.iter().map(|r| r.0).collect();
    let y: Vec<f64> = rows.iter().map(|r| r.1).collect();
    let ai: Vec<f64> = rows.iter().map(|r| r.2).collect();
    let an: Vec<f64> = rows.iter().map(|r| r.3).collect();
    let brier = |p: &[f64]| mean(&p.iter().zip(&y).map(|(a, b)| (a - b).powi(2)).collect::<Vec<_>>());
    let d_vs_now: Vec<f64> = rows.iter().map(|r| (r.3 - r.1).powi(2) - (r.2 - r.1).powi(2)).collect();
    let d_vs_base: Vec<f64> = rows.iter().map(|r| (base - r.1).powi(2) - (r.2 - r.1).powi(2)).collect();
    let an_vs_base: Vec<f64> = rows.iter().map(|r| (base - r.1).powi(2) - (r.3 - r.1).powi(2)).collect();
    let m_now = stockdir_ai::monthly(&dates, &d_vs_now);
    let t = stockdir_ai::t_stat(&m_now);
    let p_now = stockdir_ai::boot_p(&m_now, B, BOOT_SEED);
    let p_base = stockdir_ai::boot_p(&stockdir_ai::monthly(&dates, &d_vs_base), B, BOOT_SEED);
    let p_an_base = stockdir_ai::boot_p(&stockdir_ai::monthly(&dates, &an_vs_base), B, BOOT_SEED);
    let cal_ai = stockdir_ai::calib(&ai, &y);
    let cal_an = stockdir_ai::calib(&an, &y);
    let cal_ok = cal_ai.iter().all(|g| (g[0] - g[1]).abs() <= CAL_TOL);
    let pass = t >= T_MIN && cal_ok && p_base >= P_MIN;
    let (lo, hi) = ai.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let rep = json!({
        "run_on": chrono::Local::now().format("%F %T").to_string(),
        "事先設定": "docs/preregistration/stock_dir_ai_core.md",
        "樣本數": s.len(),
        "檢驗期樣本數（2021 起，結果已知）": rows.len(),
        "檢驗期月數": m_now.len(),
        "平常上漲比例（2016–2020）": base,
        "實際上漲比例（2021 起）": mean(&y),
        "Brier AI 核心": brier(&ai),
        "Brier 現在的方法": brier(&an),
        "Brier 平常": mean(&y.iter().map(|v| (base - v).powi(2)).collect::<Vec<_>>()),
        "逐筆差的月平均 t（正的是 AI 核心比較準）": t,
        "P(AI 核心比現在的方法準)": p_now,
        "P(AI 核心比平常準)": p_base,
        "P(現在的方法比平常準)": p_an_base,
        "AI 核心校正後的校準（2021 起）": cal_ai,
        "現在的方法校正後的校準（2021 起）": cal_an,
        "AI 核心校正後範圍（2021 起）": [lo, hi],
        "條件": {"t ≥ 2": t >= T_MIN, "校準每組差 ≤ 5 個百分點": cal_ok, "比平常準 P ≥ 0.8": p_base >= P_MIN},
        "判定": if pass { "通過" } else { "沒通過" },
        "自我進化": sr,
        "秒數": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&rep)?)?;
    println!(
        "2021 起 {} 筆、{} 個月：Brier AI 核心 {:.5}、現在的方法 {:.5}、平常 {:.5}；t {:.2}，P(比現在準) {:.0}%，P(比平常準) {:.0}%",
        rows.len(),
        m_now.len(),
        brier(&ai),
        brier(&an),
        rep["Brier 平常"].as_f64().unwrap_or(f64::NAN),
        t,
        p_now * 100.0,
        p_base * 100.0
    );
    println!("AI 核心的校準：{}", cal_ai.iter().map(|g| format!("{:.0}%→{:.0}%", g[0] * 100.0, g[1] * 100.0)).collect::<Vec<_>>().join("、"));
    println!("判定：{}（{:.0} 秒）；已寫入 {OUT}", if pass { "通過" } else { "沒通過" }, t0.elapsed().as_secs_f64());
    Ok(())
}

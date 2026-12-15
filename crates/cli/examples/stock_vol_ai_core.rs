//! AI 核心挑戰個股未來 20 天的漲跌幅度（docs/preregistration/stock_vol_ai_core.md，2026-12-15 事先設定）。只跑一次：結果檔已經存在就不跑。
//!
//! - 對手：頁面灰色範圍用的風險模型（ln 未來 20 日波動對 10 個線索的直線迴歸），逐年重新訓練。
//! - AI 核心：`fincial_app::stockvol_ai`，風險模型的預測加上小神經網路的修正（14 個線索、3 個亂數平均）；
//!   配方由自我進化只看 2016–2020 每年的樣本外平方誤差找。
//! - 技術檢查（先做，只看風險模型）：Rust 重算的逐年預測和資料庫的 `risk-v1-walkforward` 比，相對差 < 0.1% 的要 ≥ 99%，不然停下來找原因。
//! - 檢驗期 2021 年起（每年用那年截止日以前的資料重新訓練）：三個條件都成立才算通過——
//!   1. 逐筆 d =（風險模型的平方誤差）−（AI 核心的平方誤差），月平均的 t ≥ 2；
//!   2. 依風險模型預測的波動分 5 組，每組月平均 d 的 t > −2；
//!   3. 灰色範圍第 20 天 25%–75% 實際落在裡面的比例：AI 核心離 50% 不比風險模型遠超過 2 個百分點。
//!
//! 用法：nice -n 5 cargo run --release -p fincial-cli --example stock_vol_ai_core

use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Result};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::{boot_p, monthly, t_stat};
use fincial_app::stockvol_ai::{self as sv};
use serde_json::json;

const OUT: &str = "data/stock_vol_ai_core.json";
/// 選配方期、檢驗期從哪一年開始
const SELECT: (i32, i32) = (2016, 2020);
const TEST_FROM: i32 = 2021;
/// 通過的條件（事先設定）
const T_MIN: f64 = 2.0;
const T_GROUP: f64 = -2.0;
const COVER_SLACK: f64 = 0.02;
/// 技術檢查：相對差小於這個數的要有這麼多比例
const TECH_TOL: f64 = 0.001;
const TECH_SHARE: f64 = 0.99;
/// 月平均重抽幾次、亂數種子
const B: usize = 5000;
const BOOT_SEED: u64 = 20_261_215;

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

fn main() -> Result<()> {
    if Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（事先設定）");
    }
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let t0 = Instant::now();
    let d = sv::load(Path::new(&db))?;
    let last_year = d.date.iter().map(|x| x.year()).max().unwrap_or(TEST_FROM);
    let sel = sv::folds(&d, SELECT.0..=SELECT.1);
    let tst = sv::folds(&d, TEST_FROM..=last_year);
    println!(
        "面板 {} 列（{}～{}），結果已知 {} 列；選配方期 {} 年、檢驗期 {} 年；每年的訓練（直線／神經網路）：{}；{:.0} 秒",
        d.date.len(),
        d.date.first().map_or(String::new(), |x| x.to_string()),
        d.date.last().map_or(String::new(), |x| x.to_string()),
        d.y.iter().filter(|y| y.is_some()).count(),
        sel.len(),
        tst.len(),
        sel.iter().chain(&tst).map(|f| format!("{}:{}/{}", f.year, f.n_line, f.x.len())).collect::<Vec<_>>().join("、"),
        t0.elapsed().as_secs_f64()
    );
    if sel.len() != (SELECT.1 - SELECT.0 + 1) as usize || tst.is_empty() {
        bail!("選配方期或檢驗期的年份不齊：{} / {}", sel.len(), tst.len());
    }

    // 0. 技術檢查：只看風險模型自己的數字
    let wf = sv::db_walkforward(Path::new(&db))?;
    let (mut matched, mut close) = (0usize, 0usize);
    let mut worst: f64 = 0.0;
    for f in sel.iter().chain(&tst) {
        for (k, &i) in f.test.iter().enumerate() {
            if let Some(v) = wf.get(&(d.date[i], d.sid[i].clone())) {
                matched += 1;
                let rel = (f.risk[k].exp() / v - 1.0).abs();
                worst = worst.max(rel);
                close += usize::from(rel < TECH_TOL);
            }
        }
    }
    let tech_share = close as f64 / matched.max(1) as f64;
    println!("技術檢查：和資料庫的 risk-v1-walkforward 比 {matched} 列，相對差 < 0.1% 的 {:.2}%（最大 {:.2e}）", tech_share * 100.0, worst);
    if matched == 0 || tech_share < TECH_SHARE {
        bail!("技術檢查沒過（{:.2}% < 99%）：先找原因，還沒打分數", tech_share * 100.0);
    }

    // 1. 自我進化：只看 2016–2020
    let sr = sv::search(&d, &sel, sv::start_genome(), sv::ROUNDS, sv::MUTANTS, &mut |l| println!("{l}"));
    println!(
        "選出的配方：{}（選配方期平方誤差 {:.5}，起點 {:.5}，風險模型 {:.5}）；{:.0} 秒",
        sr.champion_describe,
        sr.champion_score,
        sr.start_score,
        sr.risk_score,
        t0.elapsed().as_secs_f64()
    );

    // 2. 檢驗期：用選出的配方每年重新訓練
    let ai_map: BTreeMap<usize, f64> = sv::walk(&tst, &sr.champion).into_iter().collect();
    struct Row {
        date: NaiveDate,
        y: f64,
        risk: f64,
        ai: f64,
        line14: f64,
        r20: Option<f64>,
    }
    let mut rows: Vec<Row> = Vec::new();
    for f in &tst {
        for (k, &i) in f.test.iter().enumerate() {
            let (Some(y), Some(&ai)) = (d.y[i], ai_map.get(&i)) else { continue };
            rows.push(Row { date: d.date[i], y, risk: f.risk[k], ai, line14: f.line14[k], r20: d.r20[i] });
        }
    }
    rows.sort_by_key(|r| r.date);
    if rows.is_empty() {
        bail!("檢驗期沒有結果已知的樣本");
    }
    let dates: Vec<NaiveDate> = rows.iter().map(|r| r.date).collect();
    let se = |p: f64, y: f64| (p - y).powi(2);
    let d_ai: Vec<f64> = rows.iter().map(|r| se(r.risk, r.y) - se(r.ai, r.y)).collect();
    let m_ai = monthly(&dates, &d_ai);
    let t = t_stat(&m_ai);
    let p_better = boot_p(&m_ai, B, BOOT_SEED);

    // 條件 2：依風險模型的預測分 5 組
    let groups = sv::quintile_groups(&rows.iter().map(|r| r.risk).collect::<Vec<_>>());
    let mut group_rep = Vec::new();
    let mut groups_ok = true;
    for g in 0..5 {
        let (gd, gv): (Vec<NaiveDate>, Vec<f64>) = rows.iter().zip(&groups).zip(&d_ai).filter(|((_, gg), _)| **gg == g).map(|((r, _), x)| (r.date, *x)).unzip();
        let gm = monthly(&gd, &gv);
        let gt = t_stat(&gm);
        groups_ok &= gt > T_GROUP;
        let lo_hi = rows.iter().zip(&groups).filter(|(_, gg)| **gg == g).map(|(r, _)| r.risk.exp()).fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), v| (a.min(v), b.max(v)));
        group_rep.push(json!({"組": g + 1, "風險模型預測的波動範圍": [lo_hi.0, lo_hi.1], "筆數": gv.len(), "平均 d": mean(&gv), "月平均 t": gt}));
    }

    // 條件 3：灰色範圍第 20 天 25%–75%
    let cov_rows: Vec<&Row> = rows.iter().filter(|r| r.r20.is_some()).collect();
    let r20: Vec<f64> = cov_rows.iter().map(|r| r.r20.unwrap_or(0.0)).collect();
    let cov_risk = sv::coverage(&cov_rows.iter().map(|r| r.risk).collect::<Vec<_>>(), &r20);
    let cov_ai = sv::coverage(&cov_rows.iter().map(|r| r.ai).collect::<Vec<_>>(), &r20);
    let cover_ok = (cov_ai - 0.5).abs() <= (cov_risk - 0.5).abs() + COVER_SLACK;

    let pass = t >= T_MIN && groups_ok && cover_ok;

    // 一起記下來的
    let ys: Vec<f64> = rows.iter().map(|r| r.y).collect();
    let mse = |f: &dyn Fn(&Row) -> f64| mean(&rows.iter().map(|r| se(f(r), r.y)).collect::<Vec<_>>());
    let d14: Vec<f64> = rows.iter().map(|r| se(r.risk, r.y) - se(r.line14, r.y)).collect();
    let d_ai14: Vec<f64> = rows.iter().map(|r| se(r.line14, r.y) - se(r.ai, r.y)).collect();
    let mut by_year: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
    for (r, x) in rows.iter().zip(&d_ai) {
        by_year.entry(r.date.year()).or_default().push(*x);
    }
    let mut ratio: Vec<f64> = rows.iter().map(|r| (r.ai - r.risk).exp() - 1.0).collect();
    ratio.sort_by(f64::total_cmp);
    let q = |p: f64| fincial_features::train::quantile(&ratio, p);
    let sp_risk = sv::daily_spearman(&dates, &rows.iter().map(|r| r.risk).collect::<Vec<_>>(), &ys);
    let sp_ai = sv::daily_spearman(&dates, &rows.iter().map(|r| r.ai).collect::<Vec<_>>(), &ys);

    let rep = json!({
        "run_on": chrono::Local::now().format("%F %T").to_string(),
        "事先設定": "docs/preregistration/stock_vol_ai_core.md",
        "面板列數": d.date.len(),
        "技術檢查": {"比對列數": matched, "相對差 < 0.1% 的比例": tech_share, "最大相對差": worst},
        "檢驗期樣本數（2021 起，結果已知）": rows.len(),
        "檢驗期月數": m_ai.len(),
        "平方誤差 風險模型": mse(&|r| r.risk),
        "平方誤差 AI 核心": mse(&|r| r.ai),
        "平方誤差 14 個線索的直線": mse(&|r| r.line14),
        "逐筆差的月平均 t（正的是 AI 核心比較準）": t,
        "P(AI 核心比風險模型準)": p_better,
        "依風險模型的預測分 5 組": group_rep,
        "灰色範圍第 20 天落在裡面的比例": {"風險模型": cov_risk, "AI 核心": cov_ai, "筆數": cov_rows.len()},
        "每天的排名相關": {"風險模型": sp_risk, "AI 核心": sp_ai},
        "各年的平均 d": by_year.iter().map(|(y, v)| (y.to_string(), json!({"平均 d": mean(v), "筆數": v.len()}))).collect::<serde_json::Map<_, _>>(),
        "14 個線索的直線比風險模型準的月平均 t": t_stat(&monthly(&dates, &d14)),
        "AI 核心比 14 個線索的直線準的月平均 t": t_stat(&monthly(&dates, &d_ai14)),
        "AI 核心的波動 ÷ 風險模型的 − 1（10%、50%、90%）": [q(0.1), q(0.5), q(0.9)],
        "條件": {
            "1. 比風險模型準 t ≥ 2": t >= T_MIN,
            "2. 5 組都沒有明顯變差 t > −2": groups_ok,
            "3. 灰色範圍離 50% 不比風險模型遠超過 2 個百分點": cover_ok,
        },
        "判定": if pass { "通過" } else { "沒通過" },
        "自我進化": sr,
        "秒數": t0.elapsed().as_secs_f64(),
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&rep)?)?;
    println!(
        "2021 起 {} 筆、{} 個月：平方誤差 風險模型 {:.5}、AI 核心 {:.5}、14 個線索的直線 {:.5}；t {:.2}，P(比風險模型準) {:.0}%",
        rows.len(),
        m_ai.len(),
        mse(&|r| r.risk),
        mse(&|r| r.ai),
        mse(&|r| r.line14),
        t,
        p_better * 100.0
    );
    println!("5 組的 t：{}", group_rep.iter().map(|g| format!("{:.2}", g["月平均 t"].as_f64().unwrap_or(f64::NAN))).collect::<Vec<_>>().join("、"));
    println!("灰色範圍第 20 天落在裡面：風險模型 {:.1}%、AI 核心 {:.1}%", cov_risk * 100.0, cov_ai * 100.0);
    println!("每天的排名相關：風險模型 {sp_risk:.4}、AI 核心 {sp_ai:.4}");
    println!("判定：{}（{:.0} 秒）；已寫入 {OUT}", if pass { "通過" } else { "沒通過" }, t0.elapsed().as_secs_f64());
    Ok(())
}

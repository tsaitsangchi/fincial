//! AI 核心的波動（docs/preregistration/stock_vol_ai_core.md，2026-12-15 通過）上線前的比較：今天每檔的灰色範圍換之前、換之後差多少。
//! 不改頁面、不寫資料庫；結果寫進 data/stock_vol_ai_today.json。
//!
//! - 換之前：頁面現在用的風險模型（資料庫裡最新一天的 pred_vol_20）。
//! - 換之後：檢驗選出的配方（data/stock_vol_ai_core.json），用「最新一天往前 25 個交易日」以前的全部資料訓練（上線時同樣的做法）。
//!
//! - 參考（事後看的，不是事先定的條件）：檢驗期 2021 年起「像今天的日子」——那檔最近 20 天的波動在前 10%、
//!   最近 20 天的漲跌在後 10%（大跌又大波動）——AI 核心有沒有比風險模型準、灰色範圍落在裡面的比例。
//!
//! 用法：nice -n 5 cargo run --release -p fincial-cli --example stock_vol_ai_today

use std::path::Path;
use std::time::Instant;

use anyhow::{bail, Context, Result};
use chrono::Datelike;
use fincial_app::stockdir_ai::{monthly, t_stat};
use fincial_app::stockvol_ai::{self as sv, Ensemble, Genome};
use serde_json::json;

const RESULT: &str = "data/stock_vol_ai_core.json";
const OUT: &str = "data/stock_vol_ai_today.json";

fn main() -> Result<()> {
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let t0 = Instant::now();
    let rep: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(RESULT).context("先跑 stock_vol_ai_core")?)?;
    if rep["判定"] != "通過" {
        bail!("檢驗沒有通過，不做上線前的比較");
    }
    let text = rep["自我進化"]["champion_text"].as_str().context("沒有選出的配方")?;
    let g = Genome::from_text(text, sv::FEATURES.len()).context("配方讀不懂")?;
    let d = sv::load(Path::new(&db))?;
    let f = sv::latest_fold(&d).context("最新一天的資料不夠")?;
    let date = d.date[f.test[0]];
    println!("最新一天 {date}，{} 檔；直線訓練 {} 列、神經網路 {} 列；配方 {}", f.test.len(), f.n_line, f.x.len(), g.describe());
    let e = Ensemble::fit_parallel(&f.x, &f.y, &g);
    let (page_date, page) = sv::page_vol(Path::new(&db))?;
    let names = sv::stock_names(Path::new(&db))?;
    let k20 = sv::Z75 * (20.0f64 / 252.0).sqrt();
    let mut rows = Vec::new();
    for (j, &i) in f.test.iter().enumerate() {
        let sid = &d.sid[i];
        let Some(&before) = page.get(sid) else { continue };
        let refit = f.risk[j].exp();
        let after = (f.risk[j] + f.r_sd * e.predict(&f.xt[j])).exp();
        rows.push(json!({
            "代號": sid,
            "名稱": names.get(sid).cloned().unwrap_or_default(),
            "頁面現在的波動": before,
            "風險模型同一天截止重算": refit,
            "AI 核心的波動": after,
            "第 20 天 75% 那條線 現在": (k20 * before).exp() - 1.0,
            "第 20 天 75% 那條線 AI 核心": (k20 * after).exp() - 1.0,
            "第 20 天 25% 那條線 現在": (-k20 * before).exp() - 1.0,
            "第 20 天 25% 那條線 AI 核心": (-k20 * after).exp() - 1.0,
            "寬度變化": after / before - 1.0,
        }));
    }
    rows.sort_by(|a, b| a["寬度變化"].as_f64().unwrap_or(0.0).total_cmp(&b["寬度變化"].as_f64().unwrap_or(0.0)));
    let mut ch: Vec<f64> = rows.iter().map(|r| r["寬度變化"].as_f64().unwrap_or(0.0)).collect();
    ch.sort_by(f64::total_cmp);
    let q = |p: f64| fincial_features::train::quantile(&ch, p);
    let mut refit: Vec<f64> = rows.iter().map(|r| (r["風險模型同一天截止重算"].as_f64().unwrap_or(0.0) / r["頁面現在的波動"].as_f64().unwrap_or(1.0) - 1.0).abs()).collect();
    refit.sort_by(f64::total_cmp);
    let out = json!({
        "run_on": chrono::Local::now().format("%F %T").to_string(),
        "日期": date.to_string(),
        "頁面的日期": page_date.map(|d| d.to_string()),
        "配方": g.describe(),
        "檔數": rows.len(),
        "寬度變化（10%、50%、90%）": [q(0.1), q(0.5), q(0.9)],
        "變寬超過 10% 的檔數": ch.iter().filter(|c| **c > 0.1).count(),
        "變窄超過 10% 的檔數": ch.iter().filter(|c| **c < -0.1).count(),
        "風險模型同一天截止重算和頁面差多少（中位數）": fincial_features::train::quantile(&refit, 0.5),
        "每檔": rows,
        "秒數": t0.elapsed().as_secs_f64(),
    });
    // 參考：檢驗期裡像今天的日子（事後看的）
    let last_year = d.date.iter().map(|x| x.year()).max().unwrap_or(2026);
    let tst = sv::folds(&d, 2021..=last_year);
    let ai: std::collections::BTreeMap<usize, f64> = sv::walk(&tst, &g).into_iter().collect();
    let mut cmp: Vec<(usize, f64, f64)> = Vec::new(); // (列, 風險模型, AI 核心)
    for f in &tst {
        for (k, &i) in f.test.iter().enumerate() {
            if let (Some(_), Some(&a)) = (d.y[i], ai.get(&i)) {
                cmp.push((i, f.risk[k], a));
            }
        }
    }
    // 參考（事後看的）：檢驗期全部的樣本，淺色（10%–90%）範圍第 20 天落在裡面的比例（事先設定只看了深色的 25%–75%）
    let all: Vec<&(usize, f64, f64)> = cmp.iter().filter(|c| d.r20[c.0].is_some()).collect();
    let ra: Vec<f64> = all.iter().map(|c| d.r20[c.0].unwrap_or(0.0)).collect();
    let light = json!({
        "風險模型": sv::coverage80(&all.iter().map(|c| c.1).collect::<Vec<_>>(), &ra),
        "AI 核心": sv::coverage80(&all.iter().map(|c| c.2).collect::<Vec<_>>(), &ra),
        "深色 風險模型": sv::coverage(&all.iter().map(|c| c.1).collect::<Vec<_>>(), &ra),
        "深色 AI 核心": sv::coverage(&all.iter().map(|c| c.2).collect::<Vec<_>>(), &ra),
        "筆數": all.len(),
    });
    println!("淺色範圍（八成）第 20 天：{light}");
    let finite = |v: Vec<f64>| v.into_iter().filter(|x| x.is_finite()).collect::<Vec<_>>();
    let v20 = finite(cmp.iter().map(|c| d.raw[c.0][0]).collect());
    let r20 = finite(cmp.iter().map(|c| d.raw[c.0][11]).collect());
    let (v_cut, r_cut) = (fincial_features::train::quantile(&v20, 0.9), fincial_features::train::quantile(&r20, 0.1));
    let like: Vec<&(usize, f64, f64)> = cmp.iter().filter(|c| d.raw[c.0][0] >= v_cut && d.raw[c.0][11] <= r_cut).collect();
    let dd: Vec<f64> = like.iter().map(|c| { let y = d.y[c.0].unwrap_or(0.0); (c.1 - y).powi(2) - (c.2 - y).powi(2) }).collect();
    let dates: Vec<chrono::NaiveDate> = like.iter().map(|c| d.date[c.0]).collect();
    let m = monthly(&dates, &dd);
    let cov: Vec<&&(usize, f64, f64)> = like.iter().filter(|c| d.r20[c.0].is_some()).collect();
    let rr: Vec<f64> = cov.iter().map(|c| d.r20[c.0].unwrap_or(0.0)).collect();
    let cov_risk = sv::coverage(&cov.iter().map(|c| c.1).collect::<Vec<_>>(), &rr);
    let cov_ai = sv::coverage(&cov.iter().map(|c| c.2).collect::<Vec<_>>(), &rr);
    let vol_now = |pick: fn(&&(usize, f64, f64)) -> f64| like.iter().map(pick).sum::<f64>() / like.len().max(1) as f64;
    let actual = like.iter().map(|c| d.y[c.0].unwrap_or(0.0).exp()).sum::<f64>() / like.len().max(1) as f64;
    let mut out = out;
    out["檢驗期淺色範圍第 20 天落在裡面（2021 起，事後看的）"] = light;
    out["過去像今天的日子（2021 起，事後看的，僅供參考）"] = json!({
        "條件": format!("最近 20 天波動 ≥ {:.0}%（前 10%）而且最近 20 天漲跌 ≤ {:+.1}%（後 10%）", v_cut * 100.0, r_cut * 100.0),
        "筆數": like.len(),
        "月數": m.len(),
        "平均 d（正的是 AI 核心比較準）": dd.iter().sum::<f64>() / dd.len().max(1) as f64,
        "月平均 t": t_stat(&m),
        "灰色範圍第 20 天落在裡面": {"風險模型": cov_risk, "AI 核心": cov_ai, "筆數": cov.len()},
        "平均預測的波動": {"風險模型": vol_now(|c| c.1.exp()), "AI 核心": vol_now(|c| c.2.exp()), "實際": actual},
    });
    println!("像今天的日子：{}", out["過去像今天的日子（2021 起，事後看的，僅供參考）"]);
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    println!(
        "{} 檔：寬度變化 10% {:+.1}%、中位數 {:+.1}%、90% {:+.1}%；變寬 >10% {} 檔、變窄 >10% {} 檔；{:.0} 秒；已寫入 {OUT}",
        ch.len(),
        q(0.1) * 100.0,
        q(0.5) * 100.0,
        q(0.9) * 100.0,
        out["變寬超過 10% 的檔數"],
        out["變窄超過 10% 的檔數"],
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

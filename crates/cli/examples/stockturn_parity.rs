//! 個股轉折改成 Rust 的對照（一次性的檢查用）：把 Rust 算的結果寫到一個資料夾，再用 Python 的結果比
//! （比對程式在暫存資料夾，不放進專案）。
//!
//! 用法：cargo run --release -p fincial-cli --example stockturn_parity -- <資料夾>
//! 寫出 frames_rs.json（每檔最新一天的細節：latest、watch）、allx_rs.bin／allx_rs.json（型態模型的每一列：
//! 22 個特徵、pos、conf（1970-01-01 起第幾天）、state）。

use std::path::PathBuf;

use anyhow::{Context, Result};
use fincial_app::{shape, stockturn, stockturn::frames};
use serde_json::json;

fn main() -> Result<()> {
    let out = PathBuf::from(std::env::args().nth(1).context("要給輸出的資料夾")?);
    std::fs::create_dir_all(&out)?;
    let db = PathBuf::from(std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into()));
    if std::env::args().nth(2).as_deref() == Some("run") {
        return run(&db, &out);
    }
    let conn = shape::open(&db)?;
    let ids = stockturn::panel_ids(&conn)?;
    let extra = stockturn::watchlist(&conn)?;
    let t0 = std::time::Instant::now();
    let (rows, latest) = frames::frames(&db, &ids)?;
    let extra: Vec<String> = extra.into_iter().filter(|s| !latest.contains_key(s)).collect();
    let (_, watch) = frames::frames(&db, &extra)?;
    eprintln!("Rust：{} 檔、{} 列、自選 {} 檔，{:.1} 秒", latest.len(), rows.len(), watch.len(), t0.elapsed().as_secs_f64());
    let to = |m: &std::collections::BTreeMap<String, frames::Latest>| stockturn::json::J::Obj(m.iter().map(|(k, v)| (k.clone(), v.to_j(true))).collect());
    let both = stockturn::json::J::Obj(vec![("latest".into(), to(&latest)), ("watch".into(), to(&watch))]);
    std::fs::write(out.join("frames_rs.json"), both.compact())?;
    let epoch = chrono::NaiveDate::from_ymd_opt(1970, 1, 1).expect("日期");
    let mut buf = Vec::with_capacity(rows.len() * 25 * 8);
    for (_, r) in &rows {
        let conf = r.conf.map_or(f64::NAN, |d| (d - epoch).num_days() as f64);
        for v in r.x.iter().copied().chain([r.pos, conf, r.state]) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    std::fs::write(out.join("allx_rs.bin"), buf)?;
    std::fs::write(
        out.join("allx_rs.json"),
        serde_json::to_string(&json!({"sid": rows.iter().map(|r| &r.0).collect::<Vec<_>>(),
                                      "date": rows.iter().map(|r| r.1.date.to_string()).collect::<Vec<_>>()}))?,
    )?;
    Ok(())
}

/// 整個個股轉折跑一次（不寫資料庫），把兩個頁面檔寫到資料夾，另外寫 run_rs.json（模型係數、預測對帳的列、到期對帳、燈號、30 天的線）
fn run(db: &std::path::Path, out: &std::path::Path) -> Result<()> {
    use stockturn::json::J;
    let t0 = std::time::Instant::now();
    let today = std::env::var("TODAY").ok().and_then(|d| d.parse().ok());
    let r = stockturn::run(db, &stockturn::Opts { out: Some(out.to_path_buf()), dry_run: true, today })?;
    for line in &r.lines {
        eprintln!("{line}");
    }
    let opt = |v: Option<f64>| v.map_or(J::Null, J::Num);
    let ledger: Vec<J> = r
        .ledger
        .iter()
        .map(|x| J::Arr(vec![x.date.as_str().into(), x.kind.as_str().into(), x.id.as_str().into(), J::Int(x.horizon), J::Num(x.p), opt(x.base), opt(x.p_raw)]))
        .collect();
    let resolved: Vec<J> = r.resolved.iter().map(|x| J::Arr(vec![x.0.as_str().into(), x.1.as_str().into(), x.2.as_str().into(), J::Num(x.3), x.4.as_str().into()])).collect();
    let lights: Vec<J> = r.lights.iter().map(|x| J::Arr(vec![x.0.as_str().into(), x.1.as_str().into(), x.2.as_str().into(), J::Int(x.3)])).collect();
    let curves: Vec<J> = r.curves.iter().map(|x| J::Arr(vec![x.0.as_str().into(), x.1.as_str().into(), x.2.as_str().into()])).collect();
    let all = J::Obj(vec![
        ("train".into(), r.train.to_j()),
        ("live".into(), r.live.to_j()),
        ("ledger".into(), J::Arr(ledger)),
        ("resolved".into(), J::Arr(resolved)),
        ("lights".into(), J::Arr(lights)),
        ("curves".into(), J::Arr(curves)),
    ]);
    std::fs::write(out.join("run_rs.json"), all.compact())?;
    let conn = fincial_app::shape::open(db)?;
    let (n, bad) = stockturn::ledger::recheck_answers(&conn)?;
    eprintln!("已經對過答案的 {n} 筆用 Rust 再算一次：{} 筆不一樣", bad.len());
    for (r, y, at) in bad.iter().take(10) {
        eprintln!("  {} {} {}：資料庫 {y} {at}，Rust {} {}", r.0, r.1, r.2, r.3, r.4);
    }
    eprintln!("Rust 全部跑完：{:.1} 秒", t0.elapsed().as_secs_f64());
    Ok(())
}

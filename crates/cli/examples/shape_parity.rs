//! 形狀比對的樣本：Rust 版（`fincial_app::shape::build`）和 Python 版（ml/shape_analog_check.py 的 build()）逐欄比對。
//!
//! 用法：Python 先把 build() 全部欄位用 17 位數寫成 CSV，再
//!       cargo run --release -p fincial-cli --example shape_parity -- <python.csv> [data/stock_path_samples.csv]
//! 第二個檔案（ml/stock_path_export.py 寫的，9 位數）用來比以前 60 天的走勢 L0–L59。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use fincial_app::shape::{self, Sample, FWD, LOOK, NX};

type Table = HashMap<(NaiveDate, String), HashMap<String, f64>>;

fn read(path: &str) -> Result<Table> {
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {path}"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().context("CSV 是空的")?.split(',').collect();
    let (di, si) = (head.iter().position(|h| *h == "date").context("沒有 date")?, head.iter().position(|h| *h == "sid").context("沒有 sid")?);
    let mut out = Table::new();
    for line in lines {
        let c: Vec<&str> = line.split(',').collect();
        if c.len() != head.len() {
            bail!("{path} 有一行欄數不對");
        }
        let key = (c[di].parse()?, c[si].to_string());
        let vals = head.iter().zip(&c).filter(|(h, _)| **h != "date" && **h != "sid").map(|(h, v)| (h.to_string(), v.parse::<f64>().unwrap_or(f64::NAN))).collect();
        out.insert(key, vals);
    }
    Ok(out)
}

fn columns(s: &Sample) -> Vec<(String, f64)> {
    let mut v: Vec<(String, f64)> = (0..NX).map(|i| (format!("x{i}"), s.x[i])).collect();
    v.extend([("trend", s.trend), ("gap", s.gap), ("y", s.y), ("y5", s.y5), ("t30", s.t30), ("up20", s.up20), ("m", s.m), ("v20", s.v20)].map(|(k, x)| (k.to_string(), x)));
    v.extend((0..FWD).map(|j| (format!("f{}", j + 1), s.f[j])));
    v
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let py_path = args.first().context("要給 Python 的 CSV")?;
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let t0 = std::time::Instant::now();
    let rs = shape::build(Path::new(&db))?;
    println!("Rust：{} 筆（{:.1} 秒）", rs.len(), t0.elapsed().as_secs_f64());
    let py = read(py_path)?;
    println!("Python：{} 筆", py.len());
    let mut only_rust = 0;
    let mut worst: HashMap<String, (f64, usize)> = HashMap::new(); // 欄 → (最大差, NaN 不一致的筆數)
    let mut matched = 0;
    for s in &rs {
        let Some(p) = py.get(&(s.date, s.sid.clone())) else {
            only_rust += 1;
            continue;
        };
        matched += 1;
        for (k, a) in columns(s) {
            let b = p.get(&k).copied().unwrap_or(f64::NAN);
            let e = worst.entry(k).or_insert((0.0, 0));
            match (a.is_nan(), b.is_nan()) {
                (true, true) => {}
                (false, false) => e.0 = e.0.max((a - b).abs()),
                _ => e.1 += 1,
            }
        }
    }
    let only_py = py.len() - matched;
    println!("對上 {matched} 筆；只有 Rust 有 {only_rust}、只有 Python 有 {only_py}");
    let mut keys: Vec<&String> = worst.keys().collect();
    keys.sort_by(|a, b| worst[*b].0.total_cmp(&worst[*a].0));
    let max_all = worst.values().map(|v| v.0).fold(0.0, f64::max);
    let nan_bad: usize = worst.values().map(|v| v.1).sum();
    println!("全部欄位最大差 {max_all:.3e}；有一邊是空的、另一邊不是的 {nan_bad} 格");
    for k in keys.iter().take(6) {
        println!("  {k}：最大差 {:.3e}，空的不一致 {}", worst[*k].0, worst[*k].1);
    }
    if let Some(lp) = args.get(1) {
        let lt = read(lp)?;
        let (mut n, mut big) = (0usize, 0.0f64);
        for s in &rs {
            if let Some(p) = lt.get(&(s.date, s.sid.clone())) {
                n += 1;
                for j in 0..LOOK {
                    let b = p[&format!("L{j}")];
                    big = big.max((s.l[j] - b).abs() / b.abs().max(1.0));
                }
            }
        }
        println!("以前 60 天的走勢（對 {lp}，9 位數）：{n} 筆，最大相對差 {big:.3e}");
    }
    Ok(())
}

//! 在指定的資料夾跑一圈讀書的 AI 核心，印出決定和時間（開發用；不要對著正式資料跑）。
//!
//! 用法：`one_round <資料夾> [跑幾圈]`

use std::path::Path;

fn main() -> anyhow::Result<()> {
    let arg: Vec<String> = std::env::args().collect();
    let dir = Path::new(arg.get(1).map_or("", String::as_str));
    anyhow::ensure!(dir.join("library.json").exists(), "用法：one_round <資料夾> [跑幾圈]");
    for _ in 0..arg.get(2).and_then(|n| n.parse().ok()).unwrap_or(1) {
        let t = std::time::Instant::now();
        let r = fincial_app::library::round(dir, None, "試跑")?;
        println!("== {}：{} 本、{} 段、{} 題（{:.0} 秒）", r.at, r.books, r.passages, r.questions, t.elapsed().as_secs_f64());
        r.decisions.iter().for_each(|d| println!("  - {d}"));
        println!("  時間：{:?}", r.phases.iter().filter(|p| p.1 >= 1.0).collect::<Vec<_>>());
        for t in r.core.iter().flat_map(|c| &c.population) {
            println!("    {:.4} {:>5.0} 秒 {}{}", t.a2_mrr, t.secs, if t.mutation.is_empty() { "現任的配方" } else { &t.mutation }, if t.won { " ←" } else { "" });
        }
    }
    for t in fincial_app::trials::load(dir).iter().rev().take(3) {
        println!("帳本：{}", serde_json::to_string(t)?);
    }
    Ok(())
}

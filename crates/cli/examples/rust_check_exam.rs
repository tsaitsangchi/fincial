//! 大腦檢查 Rust 程式的考試（docs/preregistration/rust_check.md）：24 段考題（crates/app/src/coder/check_cases.rs）
//! 加上使用者 2026-12-15 貼的那段，照事先寫好的 6 個過關條件判斷。
//!
//! 結果寫進 data/code_check_exam.json（大腦回答時附上）；照事先登記只考一次。
//! 用法：`cargo run --release --example rust_check_exam`（在專案目錄下；要有 bwrap、systemd-run、rustc、clippy-driver）

use anyhow::Result;

fn main() -> Result<()> {
    let dir = std::path::Path::new("data");
    let t0 = std::time::Instant::now();
    let v = fincial_app::coder::check::run_exam(dir)?;
    for c in v["cases"].as_array().into_iter().flatten() {
        println!(
            "{:3} {:5.1}s 編譯執行{} 測試資料{} ｜ {}",
            c["id"].as_str().unwrap_or(""),
            c["secs"].as_f64().unwrap_or(0.0),
            if c["compile_run_ok"].as_bool() == Some(true) { "✓" } else { "✗" },
            match c["weak_ok"].as_bool() { Some(true) => "✓", Some(false) => "✗", None => "－" },
            c["verdict"].as_str().unwrap_or("")
        );
    }
    println!("{}", serde_json::to_string_pretty(&v["criteria"])?);
    println!("{}", serde_json::to_string_pretty(&v["recorded"])?);
    println!("{}（{:.0} 秒）", v["summary"].as_str().unwrap_or(""), t0.elapsed().as_secs_f64());
    Ok(())
}

//! numpy 亂數（crates/app/src/stockturn/nprng.rs）和 numpy 本身逐位元比：standard_normal、binomial、multinomial。
//! 參考答案由 numpy 產生（JSON）：normal_seed0、binomial_seed12345、legs（權證組合每檔每一邊的抽法）、pairs_seed0。
//! 用法：cargo run --release --example nprng_check -p fincial-cli -- 參考答案.json
use fincial_app::stockturn::nprng::Pcg64;
use serde_json::Value;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().nth(1).ok_or_else(|| anyhow::anyhow!("要給參考答案的檔案"))?;
    let v: Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let u64s = |x: &Value| x.as_array().map(|a| a.iter().filter_map(Value::as_u64).collect::<Vec<u64>>()).unwrap_or_default();
    let mut bad = 0usize;
    // 1) 常態
    let want = u64s(&v["normal_seed0"]);
    let mut r = Pcg64::new(0);
    let got: Vec<u64> = (0..want.len()).map(|_| r.standard_normal().to_bits()).collect();
    let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
    println!("常態 {} 個：不同 {diff}", want.len());
    bad += diff;
    // 2) 二項
    let mut r = Pcg64::new(12345);
    for case in v["binomial_seed12345"].as_array().into_iter().flatten() {
        let n = case[0].as_i64().unwrap_or(0);
        let p = case[1].as_f64().unwrap_or(0.0);
        let want: Vec<i64> = case[2].as_array().into_iter().flatten().filter_map(Value::as_i64).collect();
        let got: Vec<i64> = (0..want.len()).map(|_| r.binomial(n, p)).collect();
        let diff = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        println!("二項 n={n} p={p}：{} 個，不同 {diff}", want.len());
        bad += diff;
    }
    // 3) 權證每一邊：多項 1000 列、再常態 1000 個
    for leg in v["legs"].as_array().into_iter().flatten() {
        let seed = leg["seed"].as_u64().unwrap_or(0);
        let m = leg["m"].as_u64().unwrap_or(1) as usize;
        let mut r = Pcg64::new(seed);
        let p = vec![1.0 / m as f64; m];
        let mut diff = 0;
        for row in leg["w"].as_array().into_iter().flatten() {
            let want: Vec<i64> = row.as_array().into_iter().flatten().filter_map(Value::as_i64).collect();
            diff += usize::from(r.multinomial(m as i64, &p) != want);
        }
        let z = u64s(&leg["z"]);
        diff += z.iter().filter(|b| r.standard_normal().to_bits() != **b).count();
        println!("種子 {seed}（{m} 個月）：多項 1000 列＋常態 1000 個，不同 {diff}");
        bad += diff;
    }
    // 4) 配對用的 default_rng(0)：連續三次多項
    let mut r = Pcg64::new(0);
    for (k, block) in v["pairs_seed0"].as_array().into_iter().flatten().enumerate() {
        let rows = block.as_array().map_or(0, Vec::len);
        let m = block[0].as_array().map_or(1, Vec::len);
        let p = vec![1.0 / m as f64; m];
        let diff = block
            .as_array()
            .into_iter()
            .flatten()
            .filter(|row| r.multinomial(m as i64, &p) != row.as_array().into_iter().flatten().filter_map(Value::as_i64).collect::<Vec<i64>>())
            .count();
        println!("配對第 {k} 次（{m} 個月、{rows} 列）：不同 {diff}");
        bad += diff;
    }
    // 5) 二項，每種各自一個新的種子（一種錯了不會拖累後面的）
    if let Some(path) = std::env::args().nth(2) {
        let b: Value = serde_json::from_slice(&std::fs::read(path)?)?;
        for case in b.as_array().into_iter().flatten() {
            let n = case[0].as_i64().unwrap_or(0);
            let p = case[1].as_f64().unwrap_or(0.0);
            let mut r = Pcg64::new(case[2].as_u64().unwrap_or(0));
            let want: Vec<i64> = case[3].as_array().into_iter().flatten().chain(case[4].as_array().into_iter().flatten()).filter_map(Value::as_i64).collect();
            let got: Vec<i64> = (0..want.len()).map(|_| r.binomial(n, p)).collect();
            let first = got.iter().zip(&want).position(|(a, b)| a != b);
            println!("二項（各自的種子）n={n} p={p}：不同 {}，第一個不同在 {first:?}；numpy 前 5 個 {:?}、Rust {:?}", got.iter().zip(&want).filter(|(a, b)| a != b).count(), &want[..5], &got[..5]);
        }
    }
    println!("{}", if bad == 0 { "全部和 numpy 一模一樣" } else { "有不同" });
    if bad > 0 {
        std::process::exit(1);
    }
    Ok(())
}

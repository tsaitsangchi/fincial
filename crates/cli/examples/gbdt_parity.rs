//! 樹模型和 scikit-learn 逐位元比對：`ml/gbdt_export.py` 匯出的 `<名字>.json` ＋ 比對資料 `<名字>.bin`
//! （n、k、X 照列存、scikit-learn 的機率、分數，都是小端 f64）。
//!
//! 用法：cargo run --release --example gbdt_parity -- <路徑/名字> [...]
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let mut bad_total = 0usize;
    for name in std::env::args().skip(1) {
        let m = fincial_app::gbdt::Gbdt::load(Path::new(&format!("{name}.json")))?;
        let b = std::fs::read(format!("{name}.bin"))?;
        let u = |i: usize| u64::from_le_bytes(b[8 * i..8 * i + 8].try_into().unwrap());
        let (n, k) = (u(0) as usize, u(1) as usize);
        anyhow::ensure!(k == m.features.len(), "特徵數不同：{k} vs {}", m.features.len());
        anyhow::ensure!(b.len() == 8 * (2 + n * k + 2 * n), "檔案長度不對");
        let x: Vec<f64> = (0..n * k).map(|i| f64::from_bits(u(2 + i))).collect();
        let (mut bad_p, mut bad_r, mut worst) = (0usize, 0usize, 0f64);
        for r in 0..n {
            let row = &x[r * k..(r + 1) * k];
            let (raw, p) = (m.raw(row), m.proba(row));
            let (want_p, want_r) = (u(2 + n * k + r), u(2 + n * k + n + r));
            if p.to_bits() != want_p {
                bad_p += 1;
                worst = worst.max((p - f64::from_bits(want_p)).abs());
            }
            if raw.to_bits() != want_r {
                bad_r += 1;
            }
        }
        println!("{name}：{n} 列、{k} 個特徵、{} 棵樹；機率不同 {bad_p} 列、分數不同 {bad_r} 列（最多差 {worst:e}）", m.n_trees());
        bad_total += bad_p + bad_r;
    }
    anyhow::ensure!(bad_total == 0, "有 {bad_total} 個數字和 scikit-learn 不同");
    Ok(())
}

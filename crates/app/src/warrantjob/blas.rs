//! numpy 矩陣乘法的加法順序（numpy 用 OpenBLAS，這台電腦是 Haswell 的程式）。
//!
//! 兩邊都是矩陣（dgemm）時：每個輸出沿相乘後相加的那一維（K）每 256 個一塊，塊內從 0 開始逐項 FMA（乘加只捨入一次），
//! 一塊算完加到結果上；剩下不到 512 個時分成兩塊（多執行緒時前一塊 (r+1)/2，單執行緒時 r/2 往上對齊 4）。
//! M×N×K 不超過 4×65536 時單執行緒。2026-12-15 用 2330 的 286 個輸出逐一比過：0 個不同。
//! 一列乘矩陣（只有一檔權證、numpy 改用 dgemv）、權證檔數不是 4 的倍數時剩下的幾檔（OpenBLAS 用別的小程式算，
//! 也和分給幾個 CPU 核心有關）加法順序不同，這裡照逐項 FMA 算，最後一兩位可能和 numpy 不同：12-14、12-15 兩天的
//! 平均報酬有 77、96 個差在最後一兩位（相對差 ≤ 3.2e-15）；可行機率、挑到的權證和順序完全一樣。

const GEMM_Q: usize = 256;
const SMP_THRESHOLD: f64 = 65536.0 * 4.0;
const CPUS: f64 = 12.0;

/// K 方向的分塊（OpenBLAS level3.c／level3_thread.c）
pub fn k_blocks(k: usize, mnk: f64) -> Vec<(usize, usize)> {
    let threads = if mnk <= SMP_THRESHOLD {
        1.0
    } else if mnk / CPUS < SMP_THRESHOLD {
        (mnk / SMP_THRESHOLD).floor()
    } else {
        CPUS
    };
    let threaded = threads > 1.0;
    let mut out = Vec::new();
    let mut ls = 0;
    while ls < k {
        let mut min_l = k - ls;
        if min_l >= 2 * GEMM_Q {
            min_l = GEMM_Q;
        } else if min_l > GEMM_Q {
            min_l = if threaded { min_l.div_ceil(2) } else { (min_l / 2).div_ceil(4) * 4 };
        }
        out.push((ls, ls + min_l));
        ls += min_l;
    }
    out
}

#[inline]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

/// rows @ G：G 的每一列只有一個不是 0（第 r 列在 month[r] 欄，值 w[month[r]]）。回傳每一列 × 每一欄
pub fn onehot_matmul(rows: &[Vec<f64>], month: &[usize], w: &[f64]) -> Vec<Vec<f64>> {
    let (m, k, n) = (rows.len(), month.len(), w.len());
    let blocks = k_blocks(k, m as f64 * n as f64 * k as f64);
    rows.iter()
        .map(|x| {
            debug_assert_eq!(x.len(), k);
            let mut out = vec![0.0f64; n];
            let mut acc = vec![0.0f64; n];
            for &(a, b) in &blocks {
                acc.iter_mut().for_each(|v| *v = 0.0);
                for r in a..b {
                    let j = month[r];
                    acc[j] = fma(x[r], w[j], acc[j]);
                }
                for (o, v) in out.iter_mut().zip(&acc) {
                    *o += *v;
                }
            }
            out
        })
        .collect()
}

/// 兩個向量逐項 FMA 相加（K 小於 256 時 dgemm 的一個輸出就是這樣算的）
pub fn dot_fma(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (x, y) in a.iter().zip(b) {
        acc = fma(*x, *y, acc);
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_split_the_last_part_in_two() {
        // 67405 = 262 塊 × 256 + 333：多執行緒時最後兩塊 167、166；單執行緒 168、165
        let b = k_blocks(67405, 1e9);
        assert_eq!(b.len(), 264);
        assert_eq!((b[262].1 - b[262].0, b[263].1 - b[263].0), (167, 166));
        let b = k_blocks(845, 1000.0);
        assert_eq!(b.iter().map(|(a, z)| z - a).collect::<Vec<_>>(), vec![256, 256, 168, 165]);
        assert_eq!(k_blocks(100, 1e9), vec![(0, 100)]);
    }

    #[test]
    fn onehot_sums_each_month() {
        let rows = vec![vec![1.0, 2.0, 3.0, 4.0]];
        let out = onehot_matmul(&rows, &[0, 1, 0, 1], &[0.5, 0.25]);
        assert_eq!(out, vec![vec![2.0, 1.5]]);
    }
}

//! 分批訓練的小神經網路（f32）：例子有幾十萬個時用。
//!
//! [`crate::train_regression`] 每一輪用全部的例子走一步，例子多的時候又慢、步數又少。這裡每批（例如 512 個）走一步。
//! - 一個輸出、平方誤差的一半，每個例子可以有權重；Adam 和權重衰減的算法和 [`crate::Adam`] 一樣（梯度加上 wd × 權重，偏差不衰減）。
//! - 學習率從頭到尾直線降到 `lr × lr_end`。
//! - 例子放在一個大的 f32 表（一列一個例子），訓練時只拿要用的列和欄，所以很多個網路可以同時用同一份表。
//! - 同樣的種子每次結果一樣。
//! - 快：沒在用的神經元，權重會被衰減縮到比 1e-38 還小（非正規數），CPU 算這種數字慢上百倍，所以小於 [`TINY`] 的當 0；
//!   算梯度時一次做 4 個例子，加的順序不變。
//!   2026-12-22 拿個股排名的正式檢驗核對：一次做 4 個例子，結果一個位元都沒變；太小當 0 會讓分數最多差 0.005，
//!   10,680 個名單位子換了 5 個，檢驗的五個條件算出來到小數第三位都一樣。訓練快約 9 倍。
//!
//! 用法：個股「同一天裡誰比較會漲」（docs/preregistration/stock_rank_ai_core.md）。

use crate::{Act, Rng};

/// 全連接的網路；隱藏層用同一種轉換，最後一層是直線、只有一個輸出
#[derive(Debug, Clone, PartialEq)]
pub struct Net {
    /// \[輸入, 隱藏層…, 1\]
    pub sizes: Vec<usize>,
    pub act: Act,
    /// 每層的權重：第 i 個輸入到第 j 個輸出放在 `i × 輸出數 + j`
    pub w: Vec<Vec<f32>>,
    pub b: Vec<Vec<f32>>,
}

/// 比這個小的權重、梯度、動量當 0（f32 的正規數最小約 1.2e-38；平方以後也還在範圍裡）
const TINY: f32 = 1e-18;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    pub batch: usize,
    pub epochs: usize,
    pub lr: f64,
    /// 最後一步的學習率是開頭的幾倍（1 = 不降）
    pub lr_end: f64,
    pub wd: f64,
    /// 每一輪打亂順序用（網路的初始亂數在 [`Net::new`]）
    pub seed: u64,
    /// 訓練時每個例子隨機遮住幾成的輸入（當 0），其他的照比例放大；預測時不遮。0 = 不遮
    pub mask: f64,
}

/// 例子的表：`x` 一列 `width` 個數字，`cols` 是要給網路的欄
#[derive(Debug, Clone, Copy)]
pub struct Table<'a> {
    pub x: &'a [f32],
    pub width: usize,
    pub cols: &'a [usize],
}

impl Table<'_> {
    fn gather(&self, rows: &[u32], out: &mut Vec<f32>) {
        out.clear();
        for &r in rows {
            let row = &self.x[r as usize * self.width..][..self.width];
            out.extend(self.cols.iter().map(|&c| row[c]));
        }
    }
}

/// 一批的計算空間
#[derive(Default)]
struct Space {
    /// a\[0\] 是輸入、a\[l + 1\] 是第 l 層的輸出（轉換以後），一列一個例子
    a: Vec<Vec<f32>>,
    /// 損失對每層輸出（轉換以前）的微分
    d: Vec<Vec<f32>>,
    gw: Vec<Vec<f32>>,
    gb: Vec<Vec<f32>>,
}

impl Net {
    /// Xavier 初始化（和 [`crate::Mlp::new`] 同樣的分配）；`hidden` 是空的就是一條直線
    pub fn new(n_in: usize, hidden: &[usize], act: Act, seed: u64) -> Self {
        let mut sizes = vec![n_in];
        sizes.extend(hidden);
        sizes.push(1);
        let mut rng = Rng::new(seed);
        let w = sizes
            .windows(2)
            .map(|s| {
                let sd = (2.0 / (s[0] + s[1]) as f64).sqrt();
                (0..s[0] * s[1]).map(|_| (rng.normal() * sd) as f32).collect()
            })
            .collect();
        let b = sizes[1..].iter().map(|&n| vec![0.0; n]).collect();
        Self { sizes, act, w, b }
    }

    fn space(&self) -> Space {
        Space {
            a: vec![Vec::new(); self.sizes.len()],
            d: vec![Vec::new(); self.sizes.len()],
            gw: self.w.iter().map(|v| vec![0.0; v.len()]).collect(),
            gb: self.b.iter().map(|v| vec![0.0; v.len()]).collect(),
        }
    }

    /// `s.a[0]` 放好 `n` 個例子以後，算到最後一層
    fn forward(&self, n: usize, s: &mut Space) {
        let last = self.w.len() - 1;
        for l in 0..self.w.len() {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            let (left, right) = s.a.split_at_mut(l + 1);
            let (x, out) = (&left[l], &mut right[0]);
            out.clear();
            out.resize(n * no, 0.0);
            for (row, o) in x.chunks_exact(ni).zip(out.chunks_exact_mut(no)) {
                o.copy_from_slice(&self.b[l]);
                let mut it = row.chunks_exact(4).zip(self.w[l].chunks_exact(4 * no));
                for (v, w) in &mut it {
                    let (w0, w1) = w.split_at(no);
                    let (w1, w2) = w1.split_at(no);
                    let (w2, w3) = w2.split_at(no);
                    for j in 0..no {
                        o[j] += v[0] * w0[j] + v[1] * w1[j] + v[2] * w2[j] + v[3] * w3[j];
                    }
                }
                let done = ni / 4 * 4;
                for (v, w) in row[done..].iter().zip(self.w[l][done * no..].chunks_exact(no)) {
                    for j in 0..no {
                        o[j] += v * w[j];
                    }
                }
            }
            if l < last {
                for v in out.iter_mut() {
                    *v = apply(self.act, *v);
                }
            }
        }
    }

    /// 前向以後，`s.d` 的最後一層放好損失對輸出的微分，把梯度加到 `s.gw`、`s.gb`（先清空）
    fn backward(&self, n: usize, s: &mut Space) {
        for l in (0..self.w.len()).rev() {
            let (ni, no) = (self.sizes[l], self.sizes[l + 1]);
            let gw = &mut s.gw[l];
            gw.fill(0.0);
            let gb = &mut s.gb[l];
            gb.fill(0.0);
            let (before, after) = s.d.split_at_mut(l + 1);
            let d = &after[0];
            let x = &s.a[l];
            for dr in d.chunks_exact(no) {
                for (g, v) in gb.iter_mut().zip(dr) {
                    *g += v;
                }
            }
            // 一次 4 個例子，照例子的順序一個一個加（和一次一個的結果完全一樣，少讀寫 3 次）
            let mut r = 0;
            while r + 4 <= n {
                let (d0, rest) = d[r * no..(r + 4) * no].split_at(no);
                let (d1, rest) = rest.split_at(no);
                let (d2, d3) = rest.split_at(no);
                let rows = &x[r * ni..(r + 4) * ni];
                for (i, g) in gw.chunks_exact_mut(no).enumerate() {
                    let v = [rows[i], rows[ni + i], rows[2 * ni + i], rows[3 * ni + i]];
                    for j in 0..no {
                        g[j] = g[j] + v[0] * d0[j] + v[1] * d1[j] + v[2] * d2[j] + v[3] * d3[j];
                    }
                }
                r += 4;
            }
            for r in r..n {
                let (row, dr) = (&x[r * ni..(r + 1) * ni], &d[r * no..(r + 1) * no]);
                for (v, g) in row.iter().zip(gw.chunks_exact_mut(no)) {
                    for j in 0..no {
                        g[j] += v * dr[j];
                    }
                }
            }
            if l > 0 {
                let prev = &mut before[l];
                prev.clear();
                prev.resize(n * ni, 0.0);
                for r in 0..n {
                    let (dr, out) = (&d[r * no..(r + 1) * no], &mut prev[r * ni..(r + 1) * ni]);
                    for (i, o) in out.iter_mut().enumerate() {
                        let mut sum = 0.0;
                        for (w, v) in self.w[l][i * no..(i + 1) * no].iter().zip(dr) {
                            sum += w * v;
                        }
                        *o = sum * deriv(self.act, x[r * ni + i]);
                    }
                }
            }
        }
    }

    /// 每個例子的輸出
    pub fn predict(&self, t: Table, rows: &[u32]) -> Vec<f32> {
        assert_eq!(t.cols.len(), self.sizes[0]);
        let mut s = self.space();
        let mut out = Vec::with_capacity(rows.len());
        for part in rows.chunks(1024) {
            t.gather(part, &mut s.a[0]);
            self.forward(part.len(), &mut s);
            out.extend_from_slice(&s.a[self.sizes.len() - 1]);
        }
        out
    }

    /// 訓練：`y`、`w` 是整張表每一列的答案和權重，`rows` 是要學的列。回傳每一輪的平均損失（權重平均）
    pub fn train(&mut self, t: Table, rows: &[u32], y: &[f32], w: &[f32], cfg: Config) -> Vec<f64> {
        assert_eq!(t.cols.len(), self.sizes[0]);
        let mut order = rows.to_vec();
        let mut rng = Rng::new(cfg.seed);
        let mut hide = Rng::new(cfg.seed ^ 0x6d61_736b);
        let batch = cfg.batch.max(1);
        let steps = (order.len().div_ceil(batch) * cfg.epochs).max(1);
        let mut s = self.space();
        let mut m = [self.w.iter().map(|v| vec![0.0f32; v.len()]).collect::<Vec<_>>(), self.b.iter().map(|v| vec![0.0; v.len()]).collect()];
        let mut v = m.clone();
        let top = self.sizes.len() - 1;
        let (mut step, mut hist) = (0usize, Vec::with_capacity(cfg.epochs));
        for _ in 0..cfg.epochs {
            if batch < order.len() {
                rng.shuffle(&mut order);
            }
            let (mut loss, mut weight) = (0.0f64, 0.0f64);
            for part in order.chunks(batch) {
                let n = part.len();
                t.gather(part, &mut s.a[0]);
                if cfg.mask > 0.0 {
                    let more = (1.0 / (1.0 - cfg.mask)) as f32;
                    s.a[0].iter_mut().for_each(|v| *v = if hide.uniform() < cfg.mask { 0.0 } else { *v * more });
                }
                self.forward(n, &mut s);
                let k = 1.0 / n as f32;
                s.d[top].clear();
                for (&r, &p) in part.iter().zip(&s.a[top]) {
                    let (e, wr) = (p - y[r as usize], w[r as usize]);
                    loss += 0.5 * f64::from(wr) * f64::from(e) * f64::from(e);
                    weight += f64::from(wr);
                    s.d[top].push(e * wr * k);
                }
                self.backward(n, &mut s);
                step += 1;
                let left = 1.0 - (step - 1) as f64 / steps as f64;
                let lr = cfg.lr * (cfg.lr_end + (1.0 - cfg.lr_end) * left);
                let c = Adam { lr: lr as f32, bc1: (1.0 - 0.9f64.powi(step as i32)) as f32, bc2: (1.0 - 0.999f64.powi(step as i32)) as f32 };
                for l in 0..self.w.len() {
                    c.step(&mut self.w[l], &s.gw[l], &mut m[0][l], &mut v[0][l], cfg.wd as f32);
                    c.step(&mut self.b[l], &s.gb[l], &mut m[1][l], &mut v[1][l], 0.0);
                }
            }
            hist.push(loss / weight.max(1e-12));
        }
        hist
    }
}

struct Adam {
    lr: f32,
    bc1: f32,
    bc2: f32,
}

impl Adam {
    #[inline(always)]
    fn step(&self, p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], wd: f32) {
        for (((p, g), m), v) in p.iter_mut().zip(g).zip(m).zip(v) {
            let gr = zero(g + wd * *p, TINY);
            *m = zero(0.9 * *m + 0.1 * gr, TINY);
            *v = zero(0.999 * *v + 0.001 * gr * gr, TINY * TINY);
            *p = zero(*p - self.lr * (*m / self.bc1) / ((*v / self.bc2).sqrt() + 1e-8), TINY);
        }
    }
}

/// 太小的當 0
#[inline(always)]
fn zero(v: f32, tiny: f32) -> f32 {
    if v.abs() < tiny { 0.0 } else { v }
}

#[inline(always)]
fn apply(a: Act, z: f32) -> f32 {
    match a {
        Act::Linear => z,
        Act::Tanh => z.tanh(),
        Act::Relu => z.max(0.0),
        Act::Sigmoid => 1.0 / (1.0 + (-z).exp()),
    }
}

/// 用輸出（轉換以後）算微分
#[inline(always)]
fn deriv(a: Act, out: f32) -> f32 {
    match a {
        Act::Linear => 1.0,
        Act::Tanh => 1.0 - out * out,
        Act::Relu => f32::from(u8::from(out > 0.0)),
        Act::Sigmoid => out * (1.0 - out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Dense, Mlp, TrainConfig};

    /// 亂數的表：`n` 列、`p` 欄，答案是彎的關係加雜訊
    fn table(n: usize, p: usize, noise: f64) -> (Vec<f32>, Vec<f32>) {
        let mut r = Rng::new(7);
        let x: Vec<f32> = (0..n * p).map(|_| r.normal() as f32).collect();
        let y = x.chunks_exact(p).map(|v| (f64::from(v[0]) * 0.5 - f64::from(v[1]).powi(2) * 0.3 + noise * r.normal()) as f32).collect();
        (x, y)
    }

    fn as_mlp(net: &Net) -> Mlp {
        let last = net.w.len() - 1;
        let layers = (0..net.w.len())
            .map(|l| {
                let (ni, no) = (net.sizes[l], net.sizes[l + 1]);
                // Mlp 的權重一列一個輸出，這裡一列一個輸入
                let w = (0..no * ni).map(|k| f64::from(net.w[l][(k % ni) * no + k / ni])).collect();
                Dense { n_in: ni, n_out: no, w, b: net.b[l].iter().map(|&v| f64::from(v)).collect(), act: if l == last { Act::Linear } else { net.act } }
            })
            .collect();
        Mlp { layers }
    }

    /// 一批放全部、學習率不降：和原本每一輪用全部例子走一步的訓練一樣（f64 對 f32，差在小數後面）
    #[test]
    fn one_full_batch_is_the_old_training() {
        let (n, p) = (60, 5);
        let (x, y) = table(n, p, 0.1);
        let rows: Vec<u32> = (0..n as u32).collect();
        for (hidden, act) in [(vec![], Act::Relu), (vec![6], Act::Tanh), (vec![7, 3], Act::Sigmoid), (vec![8], Act::Relu)] {
            let mut net = Net::new(p, &hidden, act, 3);
            let mut old = as_mlp(&net);
            let xs: Vec<Vec<f64>> = x.chunks_exact(p).map(|v| v.iter().map(|&a| f64::from(a)).collect()).collect();
            let ys: Vec<f64> = y.iter().map(|&a| f64::from(a)).collect();
            let cols: Vec<usize> = (0..p).collect();
            let t = Table { x: &x, width: p, cols: &cols };
            let h = net.train(t, &rows, &y, &vec![1.0; n], Config { batch: n, epochs: 40, lr: 0.01, lr_end: 1.0, wd: 1e-3, seed: 1, mask: 0.0 });
            let h0 = crate::train_regression(&mut old, &xs, &ys, TrainConfig { epochs: 40, lr: 0.01, wd: 1e-3 });
            for (a, b) in h.iter().zip(&h0) {
                assert!((a - b).abs() < 1e-4, "{hidden:?} {act:?} 損失 {a} {b}");
            }
            for (a, v) in net.predict(t, &rows).iter().zip(&xs) {
                let b = old.forward(v)[0];
                assert!((f64::from(*a) - b).abs() < 2e-3, "{hidden:?} {act:?} 輸出 {a} {b}");
            }
        }
    }

    /// 同樣的種子每次一樣，不同的種子不一樣
    #[test]
    fn the_same_seed_gives_the_same_bits() {
        let (n, p) = (500, 9);
        let (x, y) = table(n, p, 0.5);
        let rows: Vec<u32> = (0..n as u32).collect();
        let w: Vec<f32> = (0..n).map(|i| if i % 3 == 0 { 0.5 } else { 1.0 }).collect();
        let cols = [0, 1, 2, 4, 5, 8];
        let t = Table { x: &x, width: p, cols: &cols };
        let cfg = Config { batch: 32, epochs: 3, lr: 0.003, lr_end: 0.1, wd: 1e-3, seed: 5, mask: 0.0 };
        let start = Net::new(cols.len(), &[16, 5], Act::Relu, 11);
        let (mut a, mut b, mut c) = (start.clone(), start.clone(), start);
        assert_eq!(a.train(t, &rows, &y, &w, cfg), b.train(t, &rows, &y, &w, cfg));
        assert_eq!(a, b);
        c.train(t, &rows, &y, &w, Config { seed: 6, ..cfg });
        assert_ne!(a, c);
    }

    /// 學得會彎的關係；權重 0 的例子等於沒有；沒用到的欄不影響
    #[test]
    fn learns_a_bent_relation_and_ignores_zero_weight() {
        let (n, p) = (4000, 4);
        let (mut x, mut y) = table(n, p, 0.2);
        // 後面 1000 個是亂寫的答案，權重 0
        for v in &mut y[3000..] {
            *v = 50.0;
        }
        let w: Vec<f32> = (0..n).map(|i| f32::from(u8::from(i < 3000))).collect();
        let rows: Vec<u32> = (0..n as u32).collect();
        let cols = [0, 1];
        let cfg = Config { batch: 64, epochs: 25, lr: 0.01, lr_end: 0.1, wd: 0.0, seed: 2, mask: 0.0 };
        let fit = |x: &[f32]| {
            let mut net = Net::new(2, &[16], Act::Tanh, 4);
            net.train(Table { x, width: p, cols: &cols }, &rows, &y, &w, cfg);
            net
        };
        let net = fit(&x);
        let pred = net.predict(Table { x: &x, width: p, cols: &cols }, &rows[..3000]);
        let err: f64 = pred.iter().zip(&y).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / 3000.0;
        assert!(err < 0.06, "雜訊的變異數是 0.04，學到 {err}");
        for v in x.iter_mut().skip(3).step_by(4) {
            *v = 1e6;
        }
        assert_eq!(fit(&x), net);
    }

    /// 兩個輸入講同一件事、第一個比較準：不遮的時候幾乎只靠第一個，隨機遮住以後兩個都會用，少了第一個也不會差太多
    #[test]
    fn hiding_inputs_while_training_spreads_the_trust() {
        let n = 4000;
        let mut r = Rng::new(3);
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for _ in 0..n {
            let v = r.normal();
            x.extend([v as f32, (v + 0.5 * r.normal()) as f32]);
            y.push(v as f32);
        }
        let rows: Vec<u32> = (0..n as u32).collect();
        let t = Table { x: &x, width: 2, cols: &[0, 1] };
        let fit = |mask: f64| {
            let mut net = Net::new(2, &[16], Act::Relu, 4);
            net.train(t, &rows, &y, &vec![1.0; n], Config { batch: 64, epochs: 20, lr: 0.01, lr_end: 0.1, wd: 0.0, seed: 2, mask });
            net
        };
        let (plain, masked) = (fit(0.0), fit(0.3));
        assert_eq!(masked, fit(0.3), "同樣的種子每次一樣");
        // 考試的時候少了第一個輸入
        let mut blind = x.clone();
        blind.iter_mut().step_by(2).for_each(|v| *v = 0.0);
        let err = |net: &Net, x: &[f32]| net.predict(Table { x, width: 2, cols: &[0, 1] }, &rows).iter().zip(&y).map(|(a, b)| f64::from(a - b).powi(2)).sum::<f64>() / n as f64;
        assert!(err(&plain, &x) < 0.01 && err(&plain, &blind) > 0.9, "{} {}", err(&plain, &x), err(&plain, &blind));
        assert!(err(&masked, &blind) < 0.75 * err(&plain, &blind), "{} {}", err(&masked, &blind), err(&plain, &blind));
    }
}

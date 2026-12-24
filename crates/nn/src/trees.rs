//! 提升樹：很多棵小的決策樹接力，每一棵學前面加起來還差多少（平方誤差）。
//!
//! 個股排名用（docs/preregistration/stock_rank_trees.md）：和小神經網路是不同種類的模型，看錯的地方不一樣，一起投票比較準。
//! 線索先分成最多 256 格（[`Bins`]，一次分好、每棵樹共用），一層一層長，每一片葉子至少有 `min_leaf` 的權重。

use std::io::{Error, ErrorKind, Read, Result, Write};

use crate::Rng;

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Config {
    /// 幾棵樹、每棵幾層（2^depth 片葉子）
    pub trees: usize,
    pub depth: usize,
    /// 每一棵只加這麼多倍（越小越慢、越穩）
    pub lr: f64,
    /// 一片葉子的權重至少多少
    pub min_leaf: f64,
    /// 每棵樹隨機用幾成的線索、幾成的例子
    pub cols: f64,
    pub rows: f64,
    /// 葉子的數字往 0 拉多少（加在權重上）
    pub l2: f64,
    pub seed: u64,
}

/// 分好格的線索：`bin[c][i]` 是第 c 欄、第 i 列在第幾格（有幾個分界小於它）
pub struct Bins {
    pub cuts: Vec<Vec<f32>>,
    pub bin: Vec<Vec<u8>>,
}

impl Bins {
    /// `x` 一列 `cuts.len()` 個線索；每一欄的分界由小到大，最多 255 個
    pub fn new(x: &[f32], cuts: Vec<Vec<f32>>, threads: usize) -> Self {
        let width = cuts.len();
        assert!(cuts.iter().all(|c| c.len() < 256 && c.windows(2).all(|w| w[0] < w[1])), "分界要由小到大、最多 255 個");
        let next = std::sync::atomic::AtomicUsize::new(0);
        let mut done: Vec<(usize, Vec<u8>)> = std::thread::scope(|s| {
            let hs: Vec<_> = (0..threads.max(1))
                .map(|_| {
                    s.spawn(|| {
                        let mut got = Vec::new();
                        loop {
                            let c = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            if c >= width {
                                return got;
                            }
                            got.push((c, x.iter().skip(c).step_by(width).map(|v| bin_of(&cuts[c], *v)).collect()));
                        }
                    })
                })
                .collect();
            hs.into_iter().flat_map(|h| h.join().expect("分格中斷")).collect()
        });
        done.sort_by_key(|d| d.0);
        Self { cuts, bin: done.into_iter().map(|d| d.1).collect() }
    }
}

fn bin_of(cuts: &[f32], v: f32) -> u8 {
    cuts.partition_point(|c| *c < v) as u8
}

/// 一棵樹（每一層都長滿；不用再分的地方全部往左）：第 k 個節點往左是 2k+1、往右是 2k+2
#[derive(Debug, Clone, PartialEq)]
struct Tree {
    /// 看哪一欄、小於等於哪個數字往左（和 [`Bins`] 的格號對應的分界）
    col: Vec<u16>,
    cut: Vec<f32>,
    bin: Vec<u8>,
    leaf: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Forest {
    pub depth: usize,
    trees: Vec<Tree>,
}

fn add(h: &mut [f64; 2], g: &[f64; 2]) {
    h[0] += g[0];
    h[1] += g[1];
}

/// 全部往左的記號
const LEFT: u8 = u8::MAX;

impl Forest {
    /// 用 `rows` 這些列學 `y`（`w` 是每一列的權重；都和整張表一樣長）。`cols` 是可以用的欄
    pub fn train(b: &Bins, cols: &[usize], rows: &[u32], y: &[f32], w: &[f32], cfg: Config) -> Self {
        assert!(cfg.depth >= 1 && cfg.depth <= 8 && !cols.is_empty() && !rows.is_empty());
        let mut rng = Rng::new(cfg.seed);
        // 只留要學的列，排緊一點，跑起來快
        let bins: Vec<Vec<u8>> = b.bin.iter().enumerate().map(|(c, v)| if cols.contains(&c) { rows.iter().map(|&i| v[i as usize]).collect() } else { Vec::new() }).collect();
        let w: Vec<f32> = rows.iter().map(|&i| w[i as usize]).collect();
        // 還差多少
        let mut rest: Vec<f32> = rows.iter().map(|&i| y[i as usize]).collect();
        let n = rows.len();
        let (inner, leaves) = ((1usize << cfg.depth) - 1, 1usize << cfg.depth);
        let mut node = vec![0u16; n];
        let mut trees = Vec::with_capacity(cfg.trees);
        let (mut at, mut gw) = (Vec::<u32>::new(), Vec::<[f64; 2]>::new());
        for _ in 0..cfg.trees {
            let mut use_cols = cols.to_vec();
            if cfg.cols < 1.0 {
                rng.shuffle(&mut use_cols);
                use_cols.truncate(((cols.len() as f64 * cfg.cols).round() as usize).max(1));
                use_cols.sort_unstable();
            }
            let part: Vec<u32> = if cfg.rows < 1.0 { (0..n as u32).filter(|_| rng.uniform() < cfg.rows).collect() } else { (0..n as u32).collect() };
            let mut t = Tree { col: vec![0; inner], cut: vec![f32::INFINITY; inner], bin: vec![LEFT; inner], leaf: vec![0.0; leaves] };
            node.fill(0);
            for level in 0..cfg.depth {
                let (first, width) = ((1usize << level) - 1, 1usize << level);
                // 每一列在這一層的第幾個節點、要加的（還差多少 × 權重、權重）；順便算每個節點的合計
                at.clear();
                gw.clear();
                let mut all = vec![[0.0f64; 2]; width];
                for &i in &part {
                    let i = i as usize;
                    let (q, g) = (node[i] as usize - first, [f64::from(rest[i] * w[i]), f64::from(w[i])]);
                    all[q][0] += g[0];
                    all[q][1] += g[1];
                    at.push(q as u32);
                    gw.push(g);
                }
                let mut best = vec![(1e-9f64, 0usize, LEFT); width];
                // 一次看 4 欄：同一列的 4 個線索一起加，比一欄一欄快；每一欄加的順序不變，結果一個位元都不會變
                for four in use_cols.chunks(4) {
                    let ks: Vec<usize> = four.iter().map(|&c| b.cuts[c].len() + 1).collect();
                    let mut hists: Vec<Vec<[f64; 2]>> = ks.iter().map(|k| vec![[0.0; 2]; width * k]).collect();
                    if let ([h0, h1, h2, h3], [k0, k1, k2, k3], [c0, c1, c2, c3]) = (&mut hists[..], &ks[..], four) {
                        let (v0, v1, v2, v3) = (&bins[*c0], &bins[*c1], &bins[*c2], &bins[*c3]);
                        for ((&i, &q), g) in part.iter().zip(&at).zip(&gw) {
                            let (i, q) = (i as usize, q as usize);
                            add(&mut h0[q * k0 + v0[i] as usize], g);
                            add(&mut h1[q * k1 + v1[i] as usize], g);
                            add(&mut h2[q * k2 + v2[i] as usize], g);
                            add(&mut h3[q * k3 + v3[i] as usize], g);
                        }
                    } else {
                        for ((h, k), c) in hists.iter_mut().zip(&ks).zip(four) {
                            let v = &bins[*c];
                            for ((&i, &q), g) in part.iter().zip(&at).zip(&gw) {
                                add(&mut h[q as usize * k + v[i as usize] as usize], g);
                            }
                        }
                    }
                    for ((hist, &k), &c) in hists.iter().zip(&ks).zip(four) {
                        for (q, (h, a)) in hist.chunks(k).zip(&all).enumerate() {
                            if a[1] < 2.0 * cfg.min_leaf {
                                continue;
                            }
                            let whole = a[0] * a[0] / (a[1] + cfg.l2);
                            let (mut g, mut m) = (0.0, 0.0);
                            for (cut, x) in h[..k - 1].iter().enumerate() {
                                g += x[0];
                                m += x[1];
                                if m < cfg.min_leaf {
                                    continue;
                                }
                                if a[1] - m < cfg.min_leaf {
                                    break;
                                }
                                let gain = g * g / (m + cfg.l2) + (a[0] - g).powi(2) / (a[1] - m + cfg.l2) - whole;
                                if gain > best[q].0 {
                                    best[q] = (gain, c, cut as u8);
                                }
                            }
                        }
                    }
                }
                for (q, &(_, c, cut)) in best.iter().enumerate() {
                    if cut != LEFT {
                        (t.col[first + q], t.cut[first + q], t.bin[first + q]) = (c as u16, b.cuts[c][cut as usize], cut);
                    }
                }
                for (i, k) in node.iter_mut().enumerate() {
                    let at = *k as usize;
                    let right = t.bin[at] != LEFT && bins[t.col[at] as usize][i] > t.bin[at];
                    *k = (2 * at + 1 + usize::from(right)) as u16;
                }
            }
            let mut sum = vec![[0.0f64; 2]; leaves];
            for &i in &part {
                let (i, a) = (i as usize, &mut sum[node[i as usize] as usize - inner]);
                a[0] += f64::from(rest[i] * w[i]);
                a[1] += f64::from(w[i]);
            }
            for (l, s) in t.leaf.iter_mut().zip(&sum) {
                *l = if s[1] > 0.0 { (cfg.lr * s[0] / (s[1] + cfg.l2)) as f32 } else { 0.0 };
            }
            for (r, k) in rest.iter_mut().zip(&node) {
                *r -= t.leaf[*k as usize - inner];
            }
            trees.push(t);
        }
        Self { depth: cfg.depth, trees }
    }

    pub fn len(&self) -> usize {
        self.trees.len()
    }

    pub fn is_empty(&self) -> bool {
        self.trees.is_empty()
    }

    /// 存起來（幾層、幾棵由呼叫的地方記）
    pub fn write(&self, f: &mut impl Write) -> Result<()> {
        for t in &self.trees {
            t.col.iter().try_for_each(|v| f.write_all(&v.to_le_bytes()))?;
            f.write_all(&t.bin)?;
            t.cut.iter().chain(&t.leaf).try_for_each(|v| f.write_all(&v.to_le_bytes()))?;
        }
        Ok(())
    }

    /// 讀 [`Self::write`] 存的 `trees` 棵、每棵 `depth` 層；`width` 是一列有幾個線索（欄號超過的不收）
    pub fn read(f: &mut impl Read, trees: usize, depth: usize, width: usize) -> Result<Self> {
        let bad = |what: &str| Error::new(ErrorKind::InvalidData, format!("樹的檔案不對：{what}"));
        if !(1..=8).contains(&depth) || trees > 1 << 20 {
            return Err(bad("大小"));
        }
        let (inner, leaves) = ((1usize << depth) - 1, 1usize << depth);
        let mut out = Vec::with_capacity(trees);
        for _ in 0..trees {
            let (mut two, mut bin, mut four) = (vec![0u8; inner * 2], vec![0u8; inner], vec![0u8; (inner + leaves) * 4]);
            f.read_exact(&mut two)?;
            f.read_exact(&mut bin)?;
            f.read_exact(&mut four)?;
            let col: Vec<u16> = two.chunks_exact(2).map(|b| u16::from_le_bytes([b[0], b[1]])).collect();
            if col.iter().any(|c| usize::from(*c) >= width) {
                return Err(bad("欄號"));
            }
            let mut cut: Vec<f32> = four.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
            let leaf = cut.split_off(inner);
            out.push(Tree { col, cut, bin, leaf });
        }
        Ok(Self { depth, trees: out })
    }

    /// 攤平成三張表（模型檔用）：每個節點看哪一欄、分界（一棵樹 2^深度 − 1 個），每片葉子加多少（一棵樹 2^深度 個）
    pub fn tables(&self) -> (Vec<i16>, Vec<f32>, Vec<f32>) {
        let col = self.trees.iter().flat_map(|t| &t.col).map(|c| *c as i16).collect();
        let cut = self.trees.iter().flat_map(|t| &t.cut).copied().collect();
        (col, cut, self.trees.iter().flat_map(|t| &t.leaf).copied().collect())
    }

    /// [`Self::tables`] 的反向；大小不對、欄號超過 `width` 是 None。訓練時用的格號沒有留，所以只能拿來預測
    pub fn from_tables(depth: usize, width: usize, col: &[i16], cut: &[f32], leaf: &[f32]) -> Option<Self> {
        if !(1..=8).contains(&depth) {
            return None;
        }
        let (inner, leaves) = ((1usize << depth) - 1, 1usize << depth);
        let n = leaf.len() / leaves;
        let col: Vec<u16> = col.iter().map(|c| u16::try_from(*c).ok().filter(|c| usize::from(*c) < width)).collect::<Option<_>>()?;
        if (col.len(), cut.len(), leaf.len()) != (n * inner, n * inner, n * leaves) {
            return None;
        }
        let trees = col
            .chunks_exact(inner)
            .zip(cut.chunks_exact(inner))
            .zip(leaf.chunks_exact(leaves))
            .map(|((col, cut), leaf)| Tree { col: col.to_vec(), cut: cut.to_vec(), bin: vec![0; inner], leaf: leaf.to_vec() })
            .collect();
        Some(Self { depth, trees })
    }

    /// 每一列的分數（`x` 一列 `width` 個線索）
    pub fn predict(&self, x: &[f32], width: usize, rows: &[u32]) -> Vec<f32> {
        self.predict_at(x, width, rows, &[self.trees.len()]).pop().expect("有一份")
    }

    /// 用前幾棵樹的分數：`at` 由小到大，一次算好幾份（挑要幾棵時不用重新訓練）
    pub fn predict_at(&self, x: &[f32], width: usize, rows: &[u32], at: &[usize]) -> Vec<Vec<f32>> {
        let mut out = vec![vec![0.0f32; rows.len()]; at.len()];
        let inner = (1usize << self.depth) - 1;
        for (j, &i) in rows.iter().enumerate() {
            let r = &x[i as usize * width..][..width];
            let (mut sum, mut next) = (0.0f32, 0);
            for (k, t) in self.trees.iter().enumerate() {
                while next < at.len() && at[next] == k {
                    out[next][j] = sum;
                    next += 1;
                }
                let mut q = 0;
                for _ in 0..self.depth {
                    q = 2 * q + 1 + usize::from(r[t.col[q] as usize] > t.cut[q]);
                }
                sum += t.leaf[q - inner];
            }
            for o in out.iter_mut().skip(next) {
                o[j] = sum;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cuts(width: usize) -> Vec<Vec<f32>> {
        vec![(1..64).map(|k| -0.5 + k as f32 / 64.0).collect(); width]
    }

    /// 答案是「第 0 欄大於 0 而且第 1 欄大於 0」（要兩層才學得會），第 2 欄是雜訊
    fn toy(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut rng = Rng::new(7);
        let x: Vec<f32> = (0..n * 3).map(|_| rng.uniform() as f32 - 0.5).collect();
        let y = x.chunks(3).map(|r| if r[0] > 0.0 && r[1] > 0.0 { 1.0 } else { 0.0 }).collect();
        (x, y)
    }

    const CFG: Config = Config { trees: 40, depth: 2, lr: 0.3, min_leaf: 20.0, cols: 1.0, rows: 1.0, l2: 1.0, seed: 1 };

    #[test]
    fn two_clues_together_are_learned() {
        let (x, y) = toy(4000);
        let b = Bins::new(&x, cuts(3), 2);
        let (rows, test): (Vec<u32>, Vec<u32>) = ((0..3000).collect(), (3000..4000).collect());
        let w = vec![1.0; 4000];
        let f = Forest::train(&b, &[0, 1, 2], &rows, &y, &w, CFG);
        let p = f.predict(&x, 3, &test);
        let err = p.iter().zip(&test).map(|(p, &i)| (p - y[i as usize]).abs()).sum::<f32>() / 1000.0;
        assert!(err < 0.05, "平均誤差 {err}");
        assert_eq!((f.len(), f.is_empty()), (40, false));
        // 不給第 1 欄就學不會
        let f = Forest::train(&b, &[0, 2], &rows, &y, &w, CFG);
        let err = f.predict(&x, 3, &test).iter().zip(&test).map(|(p, &i)| (p - y[i as usize]).abs()).sum::<f32>() / 1000.0;
        assert!(err > 0.2, "平均誤差 {err}");
    }

    #[test]
    fn same_seed_same_trees_and_stages_add_up() {
        let (x, y) = toy(2000);
        let b = Bins::new(&x, cuts(3), 1);
        let rows: Vec<u32> = (0..2000).collect();
        let w = vec![1.0; 2000];
        let cfg = Config { cols: 0.67, rows: 0.5, ..CFG };
        let a = Forest::train(&b, &[0, 1, 2], &rows, &y, &w, cfg);
        assert_eq!(a, Forest::train(&b, &[0, 1, 2], &rows, &y, &w, cfg));
        assert_ne!(a, Forest::train(&b, &[0, 1, 2], &rows, &y, &w, Config { seed: 2, ..cfg }));
        // 前 10 棵的分數，和只訓練 10 棵一樣（亂數照同樣的順序用）
        let short = Forest::train(&b, &[0, 1, 2], &rows, &y, &w, Config { trees: 10, ..cfg });
        let both = a.predict_at(&x, 3, &rows, &[10, 40]);
        assert_eq!(both[0], short.predict(&x, 3, &rows));
        assert_eq!(both[1], a.predict(&x, 3, &rows));
    }

    #[test]
    fn saved_trees_come_back_the_same() {
        let (x, y) = toy(1000);
        let rows: Vec<u32> = (0..1000).collect();
        let f = Forest::train(&Bins::new(&x, cuts(3), 1), &[0, 1, 2], &rows, &y, &[1.0; 1000], CFG);
        let mut file = Vec::new();
        f.write(&mut file).unwrap();
        // 每棵 3 個節點（欄 2、格 1、分界 4）、4 片葉子
        assert_eq!(file.len(), 40 * (3 * 7 + 4 * 4));
        assert_eq!(Forest::read(&mut &file[..], 40, 2, 3).unwrap(), f);
        assert!(Forest::read(&mut &file[..], 41, 2, 3).is_err(), "檔案太短");
        assert!(Forest::read(&mut &file[..], 40, 2, 1).unwrap_err().to_string().contains("欄號"));
        assert!(Forest::read(&mut &file[..], 40, 9, 3).is_err());
    }

    #[test]
    fn weight_zero_rows_and_small_leaves_do_not_count() {
        let (x, mut y) = toy(1000);
        // 後半的答案亂給，但權重是 0：學出來和只有前半一樣
        y[500..].iter_mut().for_each(|v| *v = 9.0);
        let w: Vec<f32> = (0..1000).map(|i| if i < 500 { 1.0 } else { 0.0 }).collect();
        let b = Bins::new(&x, cuts(3), 1);
        let all: Vec<u32> = (0..1000).collect();
        let half: Vec<u32> = (0..500).collect();
        let f = Forest::train(&b, &[0, 1, 2], &all, &y, &w, CFG);
        assert_eq!(f.predict(&x, 3, &all), Forest::train(&b, &[0, 1, 2], &half, &y, &w, CFG).predict(&x, 3, &all));
        // 每片葉子至少要 600 的權重：分不下去，只剩平均
        let f = Forest::train(&b, &[0, 1, 2], &half, &y, &w, Config { min_leaf: 600.0, trees: 1, lr: 1.0, l2: 0.0, ..CFG });
        let p = f.predict(&x, 3, &all);
        let mean = y[..500].iter().sum::<f32>() / 500.0;
        assert!(p.iter().all(|v| (v - mean).abs() < 1e-6), "{} {mean}", p[0]);
    }

    #[test]
    fn a_value_on_the_cut_goes_left_in_both_ways() {
        let cuts = vec![vec![-0.25, 0.0, 0.25]];
        assert_eq!([-0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5].map(|v| bin_of(&cuts[0], v)), [0, 0, 1, 1, 2, 2, 3]);
        let x = [-0.5f32, 0.0, 0.0, 0.1, 0.5, 0.5];
        let y = [0.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let b = Bins::new(&x, cuts, 1);
        let rows: Vec<u32> = (0..6).collect();
        let f = Forest::train(&b, &[0], &rows, &y, &[1.0; 6], Config { trees: 1, depth: 1, lr: 1.0, min_leaf: 1.0, l2: 0.0, ..CFG });
        assert_eq!(f.predict(&x, 1, &rows), y);
    }
}

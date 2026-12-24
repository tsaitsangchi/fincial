//! 直方圖提升樹（二元分類）的訓練：和 scikit-learn 1.9 的 `HistGradientBoostingClassifier` 同一套算法，
//! 樹的分支、門檻、葉子值都一樣（docs/RUST_MIGRATION.md）。2026-12-24 起不再需要 Python 訓練。
//!
//! 照抄的細節（少一個，小數後面幾位就會不同）：
//! - 分格：不同的值不超過 255 個時取中點；超過時取 254 個百分位（numpy 的 `averaged_inverted_cdf`）。超過 20 萬列時
//!   先用 numpy 舊版亂數（MT19937）抽 20 萬列來定門檻。
//! - 梯度用單精度存、用倍精度加總；兩個子節點只數小的那一邊，另一邊用減的。
//! - 找切點由左往右（缺值往右），有缺值的線索再由右往左找一次（缺值往左）；一樣好時取先找到的。
//!
//! 沒有做的：類別線索、樣本權重、提早停（`early_stopping=False`）。

use std::sync::atomic::{AtomicUsize, Ordering};

/// 缺值放在最後一格
const MISSING: u8 = 255;
const BINS: usize = 256;
const SUBSAMPLE: usize = 200_000;
const MIN_HESSIAN: f64 = 1e-3;
const ALMOST_INF: f64 = 1e300;

#[derive(Debug, Clone, Copy)]
pub struct Params {
    pub max_iter: usize,
    pub max_depth: usize,
    pub learning_rate: f64,
    pub min_samples_leaf: usize,
    pub l2: f64,
    /// `random_state`（只有超過 20 萬列時抽樣用得到）
    pub seed: u32,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Node {
    Leaf(f64),
    Split { feature: usize, threshold: f64, missing_left: bool, left: usize, right: usize },
}

/// 訓練好的樹：起始值（log-odds）和每一棵樹的節點（前序）
#[derive(Debug, Clone, PartialEq)]
pub struct Trees {
    pub baseline: f64,
    pub trees: Vec<Vec<Node>>,
}

/// numpy 舊版的亂數（`RandomState`）：MT19937
struct Mt {
    key: [u32; 624],
    pos: usize,
}

impl Mt {
    fn new(seed: u32) -> Self {
        let mut key = [0u32; 624];
        let mut s = seed;
        for (i, k) in key.iter_mut().enumerate() {
            *k = s;
            s = 1_812_433_253u32.wrapping_mul(s ^ (s >> 30)).wrapping_add(i as u32 + 1);
        }
        Mt { key, pos: 624 }
    }

    fn next(&mut self) -> u32 {
        if self.pos == 624 {
            for i in 0..624 {
                let y = (self.key[i] & 0x8000_0000) | (self.key[(i + 1) % 624] & 0x7fff_ffff);
                self.key[i] = self.key[(i + 397) % 624] ^ (y >> 1) ^ (if y & 1 == 1 { 0x9908_b0df } else { 0 });
            }
            self.pos = 0;
        }
        let mut y = self.key[self.pos];
        self.pos += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^ (y >> 18)
    }

    /// 0 到 `max`（含）的整數：`randint` 的舊做法（遮罩後太大就重抽）
    fn upto(&mut self, max: u32) -> u32 {
        let mask = u32::MAX >> max.leading_zeros();
        loop {
            let v = self.next() & mask;
            if v <= max {
                return v;
            }
        }
    }
}

/// 一欄的分格門檻（由小到大；值 ≤ 第 k 個門檻的在第 k 格以前）
fn thresholds(col: &[f64], subset: Option<&[u32]>) -> Vec<f64> {
    let mut v: Vec<f64> = match subset {
        Some(s) => s.iter().map(|&i| col[i as usize]).filter(|x| !x.is_nan()).collect(),
        None => col.iter().copied().filter(|x| !x.is_nan()).collect(),
    };
    v.sort_unstable_by(f64::total_cmp);
    let mut distinct = v.clone();
    distinct.dedup();
    if distinct.len() <= 1 {
        return Vec::new();
    }
    let mut out: Vec<f64> = if distinct.len() < BINS {
        distinct.windows(2).map(|w| (w[0] + w[1]) / 2.0).collect()
    } else {
        let n = v.len();
        let step = 100.0 / 255.0;
        (1..255)
            .map(|k| {
                let q = f64::from(k) * step / 100.0;
                let at = n as f64 * q - 1.0;
                let lo = at.floor();
                let (a, b) = if at >= (n - 1) as f64 {
                    (v[n - 1], v[n - 1])
                } else if at < 0.0 {
                    (v[0], v[0])
                } else {
                    (v[lo as usize], v[lo as usize + 1])
                };
                // 剛好落在兩個值之間取平均，其他取後面那個
                if at - lo == 0.0 { b - (b - a) * 0.5 } else { b }
            })
            .collect()
    };
    out.sort_unstable_by(f64::total_cmp);
    out.dedup();
    for t in &mut out {
        *t = t.min(ALMOST_INF);
    }
    out
}

fn bin_of(cuts: &[f64], v: f64) -> u8 {
    if v.is_nan() { MISSING } else { cuts.partition_point(|c| *c < v) as u8 }
}

#[derive(Clone, Copy, Default)]
struct Cell {
    g: f64,
    h: f64,
    n: u32,
}

/// 一個節點每個線索、每一格的加總
type Hist = Vec<Cell>;

struct Split {
    gain: f64,
    feature: usize,
    bin: usize,
    missing_left: bool,
    left: (f64, f64),
    right: (f64, f64),
    value: (f64, f64),
}

struct Grower<'a> {
    bins: &'a [Vec<u8>],
    cuts: &'a [Vec<f64>],
    missing: &'a [bool],
    p: Params,
    threads: usize,
    g: Vec<f32>,
    h: Vec<f32>,
}

/// 平行做 0..n 件事，照順序收回結果
fn each<T: Send>(n: usize, threads: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    if threads <= 1 {
        return (0..n).map(f).collect();
    }
    let next = AtomicUsize::new(0);
    let mut got: Vec<(usize, T)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads.min(n))
            .map(|_| {
                s.spawn(|| {
                    let mut out = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= n {
                            return out;
                        }
                        out.push((i, f(i)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("訓練中斷")).collect()
    });
    got.sort_by_key(|x| x.0);
    got.into_iter().map(|x| x.1).collect()
}

/// numpy 的加總（一對一對加，誤差小；256 個以內）
fn pairwise(v: &[f64]) -> f64 {
    if v.len() < 8 {
        return v.iter().sum();
    }
    if v.len() <= 128 {
        let mut r = [0.0; 8];
        r.copy_from_slice(&v[..8]);
        let whole = v.len() - v.len() % 8;
        for c in v[8..whole].chunks_exact(8) {
            for (a, b) in r.iter_mut().zip(c) {
                *a += b;
            }
        }
        let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for x in &v[whole..] {
            s += x;
        }
        return s;
    }
    let half = v.len() / 2;
    let half = half - half % 8;
    pairwise(&v[..half]) + pairwise(&v[half..])
}

impl Grower<'_> {
    fn hist(&self, rows: &[u32]) -> Hist {
        let g: Vec<f32> = rows.iter().map(|&i| self.g[i as usize]).collect();
        let h: Vec<f32> = rows.iter().map(|&i| self.h[i as usize]).collect();
        // 小的節點開執行緒不划算
        let threads = if rows.len() * self.bins.len() < 400_000 { 1 } else { self.threads };
        let per = each(self.bins.len(), threads, |j| {
            let bin = &self.bins[j];
            let mut out = [Cell::default(); BINS];
            for ((&i, &g), &h) in rows.iter().zip(&g).zip(&h) {
                let c = &mut out[usize::from(bin[i as usize])];
                c.g += f64::from(g);
                c.h += f64::from(h);
                c.n += 1;
            }
            out
        });
        per.concat()
    }

    fn value(&self, g: f64, h: f64) -> f64 {
        -g / (h + self.p.l2 + 1e-15)
    }

    /// 這個節點最好的切法；沒有任何切法有幫助就是 None
    fn best(&self, hist: &[Cell], n: u32, g: f64, h: f64, value: f64) -> Option<Split> {
        let now = g * value;
        let min = self.p.min_samples_leaf as u32;
        let mut best: Option<Split> = None;
        for j in 0..self.bins.len() {
            let cells = &hist[j * BINS..(j + 1) * BINS];
            let used = self.cuts[j].len() + 1;
            // 這個線索自己最好的：(好處, 第幾格, 缺值往左, 左邊的梯度和曲率)
            let mut own: (f64, usize, bool, f64, f64) = (-1.0, 0, false, 0.0, 0.0);
            let gain = |gl: f64, hl: f64, gr: f64, hr: f64| now - gl * self.value(gl, hl) - gr * self.value(gr, hr);
            let (mut gl, mut hl, mut nl) = (0.0, 0.0, 0u32);
            for (b, c) in cells.iter().enumerate().take(used - 1 + usize::from(self.missing[j])) {
                nl += c.n;
                hl += c.h;
                gl += c.g;
                let (nr, hr, gr) = (n - nl, h - hl, g - gl);
                if nl < min {
                    continue;
                }
                if nr < min {
                    break;
                }
                if hl < MIN_HESSIAN {
                    continue;
                }
                if hr < MIN_HESSIAN {
                    break;
                }
                let x = gain(gl, hl, gr, hr);
                if x > own.0 && x > 0.0 {
                    own = (x, b, false, gl, hl);
                }
            }
            if self.missing[j] && used >= 2 {
                let (mut gr, mut hr, mut nr) = (0.0, 0.0, 0u32);
                for b in (0..=used - 2).rev() {
                    let c = cells[b + 1];
                    nr += c.n;
                    hr += c.h;
                    gr += c.g;
                    let (nl, hl, gl) = (n - nr, h - hr, g - gr);
                    if nr < min {
                        continue;
                    }
                    if nl < min {
                        break;
                    }
                    if hr < MIN_HESSIAN {
                        continue;
                    }
                    if hl < MIN_HESSIAN {
                        break;
                    }
                    let x = gain(gl, hl, gr, hr);
                    if x > own.0 && x > 0.0 {
                        own = (x, b, true, gl, hl);
                    }
                }
            }
            if own.0 > best.as_ref().map_or(0.0, |s| s.gain) {
                let (gain, bin, missing_left, gl, hl) = own;
                let (gr, hr) = (g - gl, h - hl);
                best = Some(Split { gain, feature: j, bin, missing_left, left: (gl, hl), right: (gr, hr), value: (self.value(gl, hl), self.value(gr, hr)) });
            }
        }
        best
    }

    /// 長出這個節點以下的樹；順便把每一片葉子的值加到 `raw`
    #[allow(clippy::too_many_arguments)]
    fn grow(&self, rows: &mut [u32], depth: usize, sums: (f64, f64), value: f64, hist: Option<Hist>, out: &mut Vec<Node>, raw: &mut [f64]) {
        let at = out.len();
        let found = hist.and_then(|h| self.best(&h, rows.len() as u32, sums.0, sums.1, value).map(|s| (h, s)));
        let Some((mut hist, s)) = found else {
            let v = value * self.p.learning_rate;
            for &i in rows.iter() {
                raw[i as usize] += v;
            }
            out.push(Node::Leaf(v));
            return;
        };
        let bin = &self.bins[s.feature];
        let goes_left = |i: u32| {
            let b = bin[i as usize];
            (s.missing_left && b == MISSING) || usize::from(b) <= s.bin
        };
        // 保持原來的先後順序分成左右兩邊
        let right: Vec<u32> = rows.iter().copied().filter(|&i| !goes_left(i)).collect();
        let nl = rows.len() - right.len();
        let mut k = 0;
        for i in 0..rows.len() {
            if goes_left(rows[i]) {
                rows[k] = rows[i];
                k += 1;
            }
        }
        rows[nl..].copy_from_slice(&right);
        let cuts = &self.cuts[s.feature];
        let threshold = if s.bin == cuts.len() { f64::INFINITY } else { cuts[s.bin] };
        // 訓練時沒有缺值的線索：以後遇到缺值，走例子比較多的那一邊
        let missing_left = if self.missing[s.feature] { s.missing_left } else { nl > right.len() };
        out.push(Node::Split { feature: s.feature, threshold, missing_left, left: 0, right: 0 });
        let (l, r) = rows.split_at_mut(nl);
        let deeper = depth + 1 < self.p.max_depth;
        let more = |n: usize| deeper && n >= 2 * self.p.min_samples_leaf;
        let (mut hl, mut hr) = (None, None);
        if more(l.len()) || more(r.len()) {
            let small = self.hist(if l.len() < r.len() { l } else { r });
            for (a, b) in hist.iter_mut().zip(&small) {
                a.g -= b.g;
                a.h -= b.h;
                a.n -= b.n;
            }
            (hl, hr) = if l.len() < r.len() { (Some(small), Some(hist)) } else { (Some(hist), Some(small)) };
        }
        let hl = hl.filter(|_| more(l.len()));
        let hr = hr.filter(|_| more(r.len()));
        self.grow(l, depth + 1, s.left, s.value.0, hl, out, raw);
        let second = out.len();
        self.grow(r, depth + 1, s.right, s.value.1, hr, out, raw);
        if let Node::Split { left, right, .. } = &mut out[at] {
            (*left, *right) = (at + 1, second);
        }
    }
}

/// `scipy.special.logit`
fn logit(x: f64) -> f64 {
    if !(0.3..=0.65).contains(&x) {
        (x / (1.0 - x)).ln()
    } else {
        let s = 2.0 * (x - 0.5);
        s.ln_1p() - (-s).ln_1p()
    }
}

/// 訓練：`cols[j][i]` 是第 j 個線索、第 i 列的值（缺值是 NaN），`y` 是 0 或 1
pub fn fit(cols: &[Vec<f64>], y: &[f64], p: Params, threads: usize) -> Trees {
    let n = y.len();
    assert!(n > 0 && !cols.is_empty() && cols.iter().all(|c| c.len() == n), "每一欄都要有 {n} 列");
    let subset: Option<Vec<u32>> = (n > SUBSAMPLE).then(|| {
        let seed = Mt::new(p.seed).upto(u32::MAX - 1);
        let mut rng = Mt::new(seed);
        (0..SUBSAMPLE).map(|_| rng.upto(n as u32 - 1)).collect()
    });
    let binned = each(cols.len(), threads, |j| {
        let cuts = thresholds(&cols[j], subset.as_deref());
        let bin: Vec<u8> = cols[j].iter().map(|v| bin_of(&cuts, *v)).collect();
        let missing = bin.contains(&MISSING);
        (cuts, bin, missing)
    });
    let mut cuts = Vec::with_capacity(cols.len());
    let mut bins = Vec::with_capacity(cols.len());
    let mut missing = Vec::with_capacity(cols.len());
    for (c, b, m) in binned {
        cuts.push(c);
        bins.push(b);
        missing.push(m);
    }
    fit_binned(&cuts, &bins, &missing, y, p, threads)
}

fn fit_binned(cuts: &[Vec<f64>], bins: &[Vec<u8>], missing: &[bool], y: &[f64], p: Params, threads: usize) -> Trees {
    let n = y.len();
    let eps = 10.0 * f64::EPSILON;
    let baseline = logit((y.iter().sum::<f64>() / n as f64).clamp(eps, 1.0 - eps));
    let mut raw = vec![baseline; n];
    let mut gr = Grower { bins, cuts, missing, p, threads, g: vec![0.0; n], h: vec![0.0; n] };
    let mut trees = Vec::with_capacity(p.max_iter);
    for _ in 0..p.max_iter {
        for i in 0..n {
            let (r, y) = (raw[i], y[i]);
            // 梯度 = 現在的機率 − 答案；曲率 = 機率 ×（1 − 機率）
            let (g, h) = if r > -37.0 {
                let e = (-r).exp();
                (((1.0 - y) - y * e) / (1.0 + e), e / ((1.0 + e) * (1.0 + e)))
            } else {
                let e = r.exp();
                (e - y, e)
            };
            gr.g[i] = g as f32;
            gr.h[i] = h as f32;
        }
        let mut rows: Vec<u32> = (0..n as u32).collect();
        let hist = gr.hist(&rows);
        let g = pairwise(&hist[..BINS].iter().map(|c| c.g).collect::<Vec<_>>());
        let h = pairwise(&hist[..BINS].iter().map(|c| c.h).collect::<Vec<_>>());
        let can = n >= 2 * p.min_samples_leaf && h >= MIN_HESSIAN && p.max_depth > 0;
        let mut out = Vec::new();
        gr.grow(&mut rows, 0, (g, h), 0.0, can.then_some(hist), &mut out, &mut raw);
        trees.push(out);
    }
    Trees { baseline, trees }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_numpy_random_numbers() {
        // np.random.RandomState(0).randint(2**32 - 1, dtype='u8') == 2357136044；RandomState(0).randint(0, 10, 5) == [5, 0, 3, 3, 7]
        assert_eq!(Mt::new(0).upto(u32::MAX - 1), 2_357_136_044);
        let mut r = Mt::new(0);
        assert_eq!((0..5).map(|_| r.upto(9)).collect::<Vec<_>>(), [5, 0, 3, 3, 7]);
    }

    #[test]
    fn cuts_between_values() {
        assert_eq!(thresholds(&[1.0, 3.0, f64::NAN, 2.0, 3.0], None), [1.5, 2.5]);
        assert!(thresholds(&[2.0, 2.0], None).is_empty() && thresholds(&[f64::NAN], None).is_empty());
        let many: Vec<f64> = (0..1000).map(f64::from).collect();
        let c = thresholds(&many, None);
        assert_eq!(c.len(), 254);
        assert_eq!((bin_of(&c, -1.0), bin_of(&c, 999.0), bin_of(&c, f64::NAN)), (0, 254, MISSING));
    }

    #[test]
    fn learns_a_rule_and_sends_missing_the_right_way() {
        // 第一個線索大於 0.5 就是 1；缺值的也都是 1
        let x: Vec<f64> = (0..400).map(|i| if i % 10 == 0 { f64::NAN } else { f64::from(i % 97) / 96.0 }).collect();
        let noise: Vec<f64> = (0..400).map(|i| f64::from(i * 7 % 31)).collect();
        let y: Vec<f64> = x.iter().map(|v| if v.is_nan() || *v > 0.5 { 1.0 } else { 0.0 }).collect();
        let p = Params { max_iter: 30, max_depth: 3, learning_rate: 0.3, min_samples_leaf: 20, l2: 1.0, seed: 0 };
        let t = fit(&[x.clone(), noise.clone()], &y, p, 1);
        assert_eq!(t, fit(&[x, noise], &y, p, 4), "幾個執行緒都一樣");
        let score = |v: [f64; 2]| {
            t.trees.iter().fold(t.baseline, |s, nodes| {
                let mut i = 0;
                loop {
                    match nodes[i] {
                        Node::Leaf(w) => return s + w,
                        Node::Split { feature, threshold, missing_left, left, right } => {
                            let x = v[feature];
                            i = if (x.is_nan() && missing_left) || x <= threshold { left } else { right };
                        }
                    }
                }
            })
        };
        assert!(score([0.9, 3.0]) > 2.0 && score([0.1, 3.0]) < -2.0 && score([f64::NAN, 3.0]) > 2.0);
    }
}

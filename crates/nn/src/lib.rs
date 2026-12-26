//! 小神經網路：純 Rust，只用標準函式庫，沒有任何外部套件。
//!
//! - [`Mlp`]：全連接層，每層選一種轉換（不轉換、tanh、ReLU、sigmoid）
//! - 反向傳播、[`Adam`]、權重衰減都自己寫；[`Rng`] 是固定種子的亂數，同樣的種子每次結果一樣
//! - 兩種訓練：[`train_binary`]（是／否）、[`train_listwise`]（一組候選裡挑出對的那一個，例如找段落的重新排序）
//! - 權重存成純文字（[`Mlp::to_text`]、[`Mlp::from_text`]），人看得懂、也不需要其他套件
//! - [`batch`]：例子很多時用的分批訓練（f32）
//! - [`evolve`]：自我進化（配方的基因、突變、從經驗學哪種突變比較常贏、幾個配方同時訓練）
//!
//! 用法（書庫找段落的重新排序）：docs/preregistration/reading_loop.md 第 7 節。

#![forbid(unsafe_code)]

pub mod batch;
pub mod evolve;
pub mod gguf;
pub mod hgb;
pub mod trees;

/// 固定種子的亂數（SplitMix64）
#[derive(Debug, Clone)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// 0（含）到 1（不含）
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// 標準常態分配（Box–Muller）
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(f64::MIN_POSITIVE);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }

    /// 打亂順序（Fisher–Yates）
    pub fn shuffle<T>(&mut self, v: &mut [T]) {
        for i in (1..v.len()).rev() {
            let j = (self.next_u64() % (i as u64 + 1)) as usize;
            v.swap(i, j);
        }
    }
}

/// 每層的轉換
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Act {
    Linear,
    Tanh,
    Relu,
    Sigmoid,
}

impl Act {
    pub fn apply(self, z: f64) -> f64 {
        match self {
            Act::Linear => z,
            Act::Tanh => z.tanh(),
            Act::Relu => z.max(0.0),
            Act::Sigmoid => sigmoid(z),
        }
    }

    /// 對 z 的微分（用 z 和輸出 a 算）
    pub fn deriv(self, z: f64, a: f64) -> f64 {
        match self {
            Act::Linear => 1.0,
            Act::Tanh => 1.0 - a * a,
            Act::Relu => {
                if z > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Act::Sigmoid => a * (1.0 - a),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Act::Linear => "linear",
            Act::Tanh => "tanh",
            Act::Relu => "relu",
            Act::Sigmoid => "sigmoid",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "linear" => Some(Act::Linear),
            "tanh" => Some(Act::Tanh),
            "relu" => Some(Act::Relu),
            "sigmoid" => Some(Act::Sigmoid),
            _ => None,
        }
    }
}

/// 不會溢位的 sigmoid
pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}

/// log(1 + e^z)，不會溢位
fn softplus(z: f64) -> f64 {
    if z > 30.0 { z } else if z < -30.0 { z.exp() } else { z.exp().ln_1p() }
}

/// 一層全連接：輸出 = act(W·輸入 + b)；W 是 n_out 列、n_in 欄
#[derive(Debug, Clone, PartialEq)]
pub struct Dense {
    pub n_in: usize,
    pub n_out: usize,
    pub w: Vec<f64>,
    pub b: Vec<f64>,
    pub act: Act,
}

/// 多層感知器
#[derive(Debug, Clone, PartialEq)]
pub struct Mlp {
    pub layers: Vec<Dense>,
}

/// 一次前向計算留下的中間值（反向傳播用）：zs[l] 是第 l 層轉換前，acts[0] 是輸入、acts[l+1] 是第 l 層輸出
#[derive(Debug, Clone)]
pub struct Trace {
    zs: Vec<Vec<f64>>,
    acts: Vec<Vec<f64>>,
}

impl Trace {
    pub fn output(&self) -> &[f64] {
        self.acts.last().map_or(&[], Vec::as_slice)
    }
}

/// 每個權重的梯度（和 [`Mlp`] 同樣的形狀）
#[derive(Debug, Clone, PartialEq)]
pub struct Grads {
    pub w: Vec<Vec<f64>>,
    pub b: Vec<Vec<f64>>,
}

impl Grads {
    pub fn scale(&mut self, k: f64) {
        for v in self.w.iter_mut().chain(self.b.iter_mut()) {
            v.iter_mut().for_each(|x| *x *= k);
        }
    }
}

impl Mlp {
    /// `sizes`：[輸入, 隱藏層…, 輸出]；`acts`：每層的轉換（比 sizes 少一個）。用 Xavier 初始化（常態分配，變異數 2 ÷（輸入＋輸出））。
    pub fn new(sizes: &[usize], acts: &[Act], seed: u64) -> Self {
        assert!(sizes.len() >= 2 && sizes.len() == acts.len() + 1, "sizes 要比 acts 多一個");
        let mut rng = Rng::new(seed);
        let layers = sizes
            .windows(2)
            .zip(acts)
            .map(|(s, &act)| {
                let (n_in, n_out) = (s[0], s[1]);
                let scale = (2.0 / (n_in + n_out) as f64).sqrt();
                Dense { n_in, n_out, w: (0..n_in * n_out).map(|_| rng.normal() * scale).collect(), b: vec![0.0; n_out], act }
            })
            .collect();
        Self { layers }
    }

    pub fn n_in(&self) -> usize {
        self.layers.first().map_or(0, |l| l.n_in)
    }

    pub fn n_out(&self) -> usize {
        self.layers.last().map_or(0, |l| l.n_out)
    }

    /// 權重和偏差的總數
    pub fn n_params(&self) -> usize {
        self.layers.iter().map(|l| l.w.len() + l.b.len()).sum()
    }

    pub fn trace(&self, x: &[f64]) -> Trace {
        assert_eq!(x.len(), self.n_in(), "輸入的長度不對");
        let mut zs = Vec::with_capacity(self.layers.len());
        let mut acts = Vec::with_capacity(self.layers.len() + 1);
        acts.push(x.to_vec());
        for l in &self.layers {
            let input = acts.last().expect("至少有輸入");
            let z: Vec<f64> = (0..l.n_out).map(|o| l.b[o] + l.w[o * l.n_in..(o + 1) * l.n_in].iter().zip(input).map(|(w, x)| w * x).sum::<f64>()).collect();
            let a: Vec<f64> = z.iter().map(|&v| l.act.apply(v)).collect();
            zs.push(z);
            acts.push(a);
        }
        Trace { zs, acts }
    }

    pub fn forward(&self, x: &[f64]) -> Vec<f64> {
        self.trace(x).acts.pop().unwrap_or_default()
    }

    pub fn zero_grads(&self) -> Grads {
        Grads { w: self.layers.iter().map(|l| vec![0.0; l.w.len()]).collect(), b: self.layers.iter().map(|l| vec![0.0; l.b.len()]).collect() }
    }

    /// 反向傳播：`dout` 是損失對輸出（最後一層轉換以後）的微分，梯度加到 `g`
    pub fn backward(&self, t: &Trace, dout: &[f64], g: &mut Grads) {
        let last = self.layers.len() - 1;
        let mut delta: Vec<f64> = dout.iter().enumerate().map(|(o, d)| d * self.layers[last].act.deriv(t.zs[last][o], t.acts[last + 1][o])).collect();
        for l in (0..self.layers.len()).rev() {
            let layer = &self.layers[l];
            let input = &t.acts[l];
            for o in 0..layer.n_out {
                g.b[l][o] += delta[o];
                let row = &mut g.w[l][o * layer.n_in..(o + 1) * layer.n_in];
                for (gw, x) in row.iter_mut().zip(input) {
                    *gw += delta[o] * x;
                }
            }
            if l > 0 {
                let prev = &self.layers[l - 1];
                delta = (0..layer.n_in)
                    .map(|i| {
                        let s: f64 = (0..layer.n_out).map(|o| layer.w[o * layer.n_in + i] * delta[o]).sum();
                        s * prev.act.deriv(t.zs[l - 1][i], t.acts[l][i])
                    })
                    .collect();
            }
        }
    }

    /// 存成純文字（每個數字都能完整還原）
    pub fn to_text(&self) -> String {
        let mut s = String::from("fincial-nn 1\n");
        for l in &self.layers {
            s.push_str(&format!("layer {} {} {}\n", l.n_in, l.n_out, l.act.name()));
            s.push('w');
            for v in &l.w {
                s.push_str(&format!(" {v:?}"));
            }
            s.push_str("\nb");
            for v in &l.b {
                s.push_str(&format!(" {v:?}"));
            }
            s.push('\n');
        }
        s
    }

    /// 從 [`Mlp::to_text`] 的文字讀回來；格式不對回傳 None
    pub fn from_text(s: &str) -> Option<Self> {
        let mut lines = s.lines();
        if lines.next()?.trim() != "fincial-nn 1" {
            return None;
        }
        let mut layers = Vec::new();
        while let Some(head) = lines.next() {
            if head.trim().is_empty() {
                continue;
            }
            let p: Vec<&str> = head.split_whitespace().collect();
            if p.len() != 4 || p[0] != "layer" {
                return None;
            }
            let (n_in, n_out, act): (usize, usize, Act) = (p[1].parse().ok()?, p[2].parse().ok()?, Act::parse(p[3])?);
            let nums = |line: Option<&str>, tag: &str, n: usize| -> Option<Vec<f64>> {
                let mut it = line?.split_whitespace();
                if it.next()? != tag {
                    return None;
                }
                let v: Vec<f64> = it.map(|x| x.parse().ok()).collect::<Option<_>>()?;
                (v.len() == n && v.iter().all(|x| x.is_finite())).then_some(v)
            };
            let w = nums(lines.next(), "w", n_in * n_out)?;
            let b = nums(lines.next(), "b", n_out)?;
            if layers.last().is_some_and(|l: &Dense| l.n_out != n_in) {
                return None;
            }
            layers.push(Dense { n_in, n_out, w, b, act });
        }
        (!layers.is_empty()).then_some(Self { layers })
    }
}

/// Adam（含權重衰減：梯度加上 wd × 權重；偏差不衰減）
#[derive(Debug, Clone)]
pub struct Adam {
    pub lr: f64,
    pub b1: f64,
    pub b2: f64,
    pub eps: f64,
    pub wd: f64,
    t: i32,
    m: Grads,
    v: Grads,
}

impl Adam {
    pub fn new(net: &Mlp, lr: f64, wd: f64) -> Self {
        Self { lr, b1: 0.9, b2: 0.999, eps: 1e-8, wd, t: 0, m: net.zero_grads(), v: net.zero_grads() }
    }

    pub fn step(&mut self, net: &mut Mlp, g: &Grads) {
        self.t += 1;
        let bc1 = 1.0 - self.b1.powi(self.t);
        let bc2 = 1.0 - self.b2.powi(self.t);
        for (l, layer) in net.layers.iter_mut().enumerate() {
            for (k, p) in layer.w.iter_mut().enumerate() {
                let gr = g.w[l][k] + self.wd * *p;
                let m = &mut self.m.w[l][k];
                let v = &mut self.v.w[l][k];
                *m = self.b1 * *m + (1.0 - self.b1) * gr;
                *v = self.b2 * *v + (1.0 - self.b2) * gr * gr;
                *p -= self.lr * (*m / bc1) / ((*v / bc2).sqrt() + self.eps);
            }
            for (k, p) in layer.b.iter_mut().enumerate() {
                let gr = g.b[l][k];
                let m = &mut self.m.b[l][k];
                let v = &mut self.v.b[l][k];
                *m = self.b1 * *m + (1.0 - self.b1) * gr;
                *v = self.b2 * *v + (1.0 - self.b2) * gr * gr;
                *p -= self.lr * (*m / bc1) / ((*v / bc2).sqrt() + self.eps);
            }
        }
    }
}

/// 訓練設定
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrainConfig {
    pub epochs: usize,
    pub lr: f64,
    pub wd: f64,
}

/// 是／否的機率（最後一層要是 Linear，輸出當成 logit）
pub fn predict_proba(net: &Mlp, x: &[f64]) -> f64 {
    sigmoid(net.forward(x)[0])
}

/// 是／否的訓練（交叉熵；全部資料一起算梯度，每輪走一步）。回傳每輪的平均損失。
pub fn train_binary(net: &mut Mlp, xs: &[Vec<f64>], ys: &[f64], cfg: TrainConfig) -> Vec<f64> {
    assert_eq!(xs.len(), ys.len());
    let mut opt = Adam::new(net, cfg.lr, cfg.wd);
    let n = xs.len().max(1) as f64;
    let mut hist = Vec::with_capacity(cfg.epochs);
    for _ in 0..cfg.epochs {
        let mut g = net.zero_grads();
        let mut total = 0.0;
        for (x, &y) in xs.iter().zip(ys) {
            let t = net.trace(x);
            let z = t.output()[0];
            total += softplus(z) - y * z;
            net.backward(&t, &[sigmoid(z) - y], &mut g);
        }
        g.scale(1.0 / n);
        opt.step(net, &g);
        hist.push(total / n);
    }
    hist
}

/// 數字的訓練（平方誤差的一半；全部資料一起算梯度，每輪走一步，和 [`train_binary`] 相同）。回傳每輪的平均損失。
/// 最後一層要是 Linear，輸出就是預測的數字（2026-12-15 AI 核心挑戰個股波動用，docs/preregistration/stock_vol_ai_core.md）。
pub fn train_regression(net: &mut Mlp, xs: &[Vec<f64>], ys: &[f64], cfg: TrainConfig) -> Vec<f64> {
    assert_eq!(xs.len(), ys.len());
    let mut opt = Adam::new(net, cfg.lr, cfg.wd);
    let n = xs.len().max(1) as f64;
    let mut hist = Vec::with_capacity(cfg.epochs);
    for _ in 0..cfg.epochs {
        let mut g = net.zero_grads();
        let mut total = 0.0;
        for (x, &y) in xs.iter().zip(ys) {
            let t = net.trace(x);
            let e = t.output()[0] - y;
            total += 0.5 * e * e;
            net.backward(&t, &[e], &mut g);
        }
        g.scale(1.0 / n);
        opt.step(net, &g);
        hist.push(total / n);
    }
    hist
}

/// 一題：每個候選的特徵、正確的是第幾個、其他也正確的（2026-12-23 起；不重複、不含 `pos`）、這題的權重（一般是 1；錯題加重用 2）
#[derive(Debug, Clone, PartialEq)]
pub struct Group {
    pub x: Vec<Vec<f64>>,
    pub pos: usize,
    pub also: Vec<usize>,
    pub w: f64,
}

impl Group {
    pub fn new(x: Vec<Vec<f64>>, pos: usize) -> Self {
        Self { x, pos, also: Vec::new(), w: 1.0 }
    }
}

/// 答對的候選（`pos` 和 `also`）：每個占「答對的那幾個的機率加起來」的幾成寫進 `share`（答錯的是 0），
/// 回傳 ln（答對的 e^(分數 − 最高分 `m`) 加起來）。
/// 只有一個答對時，占 1、回傳「分數 − 最高分」，和 2026-12-23 以前只能有一個答案的寫法一個位元都不差
fn right_share(s: &[f64], m: f64, pos: usize, also: &[usize], share: &mut Vec<f64>) -> f64 {
    debug_assert!(also.iter().enumerate().all(|(k, i)| *i != pos && !also[..k].contains(i)), "答對的候選不能重複");
    share.clear();
    share.resize(s.len(), 0.0);
    if also.is_empty() {
        share[pos] = 1.0;
        return s[pos] - m;
    }
    let right = || std::iter::once(pos).chain(also.iter().copied());
    // 從答對的裡面最高的分數算起，分數差很多時也不會變成 0 除以 0
    let top = right().map(|i| s[i]).fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = right().map(|i| (s[i] - top).exp()).sum();
    for i in right() {
        share[i] = (s[i] - top).exp() / sum;
    }
    top - m + sum.ln()
}

/// 一題的 softmax 交叉熵（−log 正確那幾個的機率加起來）乘上權重；給 `g` 就把梯度加進去
pub fn listwise_loss(net: &Mlp, group: &Group, g: Option<&mut Grads>) -> f64 {
    listwise_rows(net, group.x.iter().map(Vec::as_slice), group.pos, &group.also, group.w, g)
}

/// [`listwise_loss`] 的本體：一列一列的特徵（每列一個候選）
fn listwise_rows<'a>(net: &Mlp, rows: impl Iterator<Item = &'a [f64]>, pos: usize, also: &[usize], w: f64, g: Option<&mut Grads>) -> f64 {
    let traces: Vec<Trace> = rows.map(|x| net.trace(x)).collect();
    let s: Vec<f64> = traces.iter().map(|t| t.output()[0]).collect();
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
    let mut share = Vec::new();
    let loss = -(right_share(&s, m, pos, also, &mut share) - z.ln());
    if let Some(g) = g {
        for (i, t) in traces.iter().enumerate() {
            let p = (s[i] - m).exp() / z;
            let d = w * (p - share[i]);
            net.backward(t, &[d], g);
        }
    }
    w * loss
}

/// 一題的候選一起算用的暫存（2026-12-21 起，每題重複用）：每一層的值按「特徵 × 候選」排，同一個特徵的各候選接在一起
#[derive(Debug, Default)]
struct Batch {
    /// acts[0] 是輸入、acts[l+1] 是第 l 層輸出（轉換以後）
    acts: Vec<Vec<f64>>,
    /// 第 l 層轉換以前
    zs: Vec<Vec<f64>>,
    /// e^(分數 − 最高分)
    e: Vec<f64>,
    /// 答對的候選各占幾成（[`right_share`]）
    share: Vec<f64>,
    delta: Vec<f64>,
    next: Vec<f64>,
    /// 一層的輸入一列一列排（加梯度用）
    rowin: Vec<f64>,
}

/// 和 [`listwise_rows`] 算出來一個位元都不差，只是同一題的候選並排算（2026-12-21）：
/// 每個候選的每個數字都用一樣的算式、一樣的加法順序（連 `.sum()` 從哪個數開始加都照抄，一項一項往後加），
/// 只是把很多候選的同一步排在一起，CPU 一個指令能做好幾個候選；梯度也照候選的順序一個一個加。
/// `x` 是一列一列的特徵（每列 `net.n_in()` 個）接在一起
fn listwise_batch(net: &Mlp, x: &[f64], pos: usize, also: &[usize], w: f64, g: Option<&mut Grads>, b: &mut Batch) -> f64 {
    let n_in = net.n_in();
    let rows = x.len() / n_in;
    let x = &x[..rows * n_in];
    // f64 的 .sum() 從哪個數開始加（照抄，連 0 的正負號都一樣）
    let start: f64 = std::iter::empty::<f64>().sum();
    let nl = net.layers.len();
    b.acts.resize_with(nl + 1, Vec::new);
    b.zs.resize_with(nl, Vec::new);
    let a0 = &mut b.acts[0];
    a0.clear();
    a0.resize(n_in * rows, 0.0);
    for (r, xr) in x.chunks_exact(n_in).enumerate() {
        for (i, v) in xr.iter().enumerate() {
            a0[i * rows + r] = *v;
        }
    }
    for (li, l) in net.layers.iter().enumerate() {
        let (done, rest) = b.acts.split_at_mut(li + 1);
        let input = &done[li];
        let z = &mut b.zs[li];
        z.clear();
        z.resize(l.n_out * rows, start);
        for (o, zo) in z.chunks_exact_mut(rows).enumerate() {
            // 每個候選：起點，依序加上 w·x，最後加 b（和 b + Σ w·x 一樣）
            for (i, xi) in input.chunks_exact(rows).enumerate() {
                let wv = l.w[o * l.n_in + i];
                for (acc, xv) in zo.iter_mut().zip(xi) {
                    *acc += wv * xv;
                }
            }
            let bo = l.b[o];
            for v in zo.iter_mut() {
                // 加的順序和訓練時的紀錄一樣（逐位元相同）
                #[allow(clippy::assign_op_pattern)]
                {
                    *v = bo + *v;
                }
            }
        }
        let a = &mut rest[0];
        a.clear();
        a.extend(z.iter().map(|&v| l.act.apply(v)));
    }
    let s = &b.acts[nl][..rows];
    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    b.e.clear();
    b.e.extend(s.iter().map(|v| (v - m).exp()));
    let zsum: f64 = b.e.iter().copied().sum();
    let loss = -(right_share(s, m, pos, also, &mut b.share) - zsum.ln());
    if let Some(g) = g {
        let last = nl - 1;
        let act = net.layers[last].act;
        b.delta.clear();
        b.delta.extend((0..rows).map(|r| {
            let p = b.e[r] / zsum;
            let d = w * (p - b.share[r]);
            d * act.deriv(b.zs[last][r], b.acts[nl][r])
        }));
        for l in (0..nl).rev() {
            let layer = &net.layers[l];
            // 這一層的輸入一列一列排；梯度照候選的順序一個一個加（每個梯度加的順序和一列一列算時一樣）
            let rowin: &[f64] = if l == 0 {
                x
            } else {
                b.rowin.clear();
                b.rowin.resize(layer.n_in * rows, 0.0);
                for (i, col) in b.acts[l].chunks_exact(rows).enumerate() {
                    for (r, v) in col.iter().enumerate() {
                        b.rowin[r * layer.n_in + i] = *v;
                    }
                }
                &b.rowin
            };
            for (r, xin) in rowin.chunks_exact(layer.n_in).enumerate() {
                for o in 0..layer.n_out {
                    let dv = b.delta[o * rows + r];
                    g.b[l][o] += dv;
                    for (gw, xv) in g.w[l][o * layer.n_in..(o + 1) * layer.n_in].iter_mut().zip(xin) {
                        *gw += dv * xv;
                    }
                }
            }
            if l > 0 {
                let prev = net.layers[l - 1].act;
                b.next.clear();
                b.next.resize(layer.n_in * rows, start);
                for (i, acc) in b.next.chunks_exact_mut(rows).enumerate() {
                    for (o, dcol) in b.delta.chunks_exact(rows).enumerate() {
                        let wv = layer.w[o * layer.n_in + i];
                        for (a, dv) in acc.iter_mut().zip(dcol) {
                            *a += wv * dv;
                        }
                    }
                    let zp = &b.zs[l - 1][i * rows..(i + 1) * rows];
                    let ap = &b.acts[l][i * rows..(i + 1) * rows];
                    for ((a, z), y) in acc.iter_mut().zip(zp).zip(ap) {
                        *a *= prev.deriv(*z, *y);
                    }
                }
                std::mem::swap(&mut b.delta, &mut b.next);
            }
        }
    }
    w * loss
}

/// 訓練用的一題一題候選，用到時才把特徵寫出來（2026-12-15 省記憶體：書庫自我進化一次訓練 6 個配方，
/// 每個配方先把 2 萬題、每題上百個候選的特徵全部放進記憶體，要多用 2 GB 左右）。
/// 和先放好 [`Group`] 的 [`train_listwise`] 算出來一模一樣（同樣的數字、同樣的順序）
pub trait GroupSource: Sync {
    /// 幾題
    fn len(&self) -> usize;
    /// 第 `i` 題的權重
    fn weight(&self, i: usize) -> f64;
    /// 第 `i` 題：每個候選的特徵（每列 `n_in` 個）接在一起寫進 `x`（先清空），回傳答案是第幾個候選
    fn fill(&self, i: usize, x: &mut Vec<f64>) -> usize;
    /// 第 `i` 題其他也正確的候選（不重複、不含 [`GroupSource::fill`] 回傳的那一個）；預設只有一個答案
    fn also(&self, _i: usize) -> &[usize] {
        &[]
    }
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl GroupSource for [Group] {
    fn len(&self) -> usize {
        <[Group]>::len(self)
    }
    fn weight(&self, i: usize) -> f64 {
        self[i].w
    }
    fn fill(&self, i: usize, x: &mut Vec<f64>) -> usize {
        x.clear();
        for row in &self[i].x {
            x.extend_from_slice(row);
        }
        self[i].pos
    }
    fn also(&self, i: usize) -> &[usize] {
        &self[i].also
    }
}

/// 和 [`train_listwise`] 一樣，但一題一題向 `data` 拿特徵（記憶體只放一題）
pub fn train_listwise_from(net: &mut Mlp, data: &(impl GroupSource + ?Sized), cfg: TrainConfig) -> Vec<f64> {
    let n_in = net.n_in().max(1);
    let mut opt = Adam::new(net, cfg.lr, cfg.wd);
    let n = (0..data.len()).map(|i| data.weight(i)).sum::<f64>().max(1e-12);
    let mut hist = Vec::with_capacity(cfg.epochs);
    let mut buf: Vec<f64> = Vec::new();
    // 一題的候選一起算（2026-12-21 起；和一列一列算一個位元都不差，見 listwise_batch）
    let mut batch = Batch::default();
    let together = net.n_in() > 0 && net.layers.last().is_some_and(|l| l.n_out == 1);
    for _ in 0..cfg.epochs {
        let mut g = net.zero_grads();
        let total: f64 = (0..data.len())
            .map(|i| {
                let pos = data.fill(i, &mut buf);
                if together {
                    listwise_batch(net, &buf, pos, data.also(i), data.weight(i), Some(&mut g), &mut batch)
                } else {
                    listwise_rows(net, buf.chunks_exact(n_in), pos, data.also(i), data.weight(i), Some(&mut g))
                }
            })
            .sum();
        g.scale(1.0 / n);
        opt.step(net, &g);
        hist.push(total / n);
    }
    hist
}

/// 挑對的那一個的訓練（softmax 交叉熵；全部題目一起算梯度，每輪走一步）。回傳每輪的平均損失（照權重平均）。
/// 從現在的權重接著訓練：要接續上一代就傳上一代的網路進來。
pub fn train_listwise(net: &mut Mlp, data: &[Group], cfg: TrainConfig) -> Vec<f64> {
    let mut opt = Adam::new(net, cfg.lr, cfg.wd);
    let n = data.iter().map(|g| g.w).sum::<f64>().max(1e-12);
    let mut hist = Vec::with_capacity(cfg.epochs);
    for _ in 0..cfg.epochs {
        let mut g = net.zero_grads();
        let total: f64 = data.iter().map(|grp| listwise_loss(net, grp, Some(&mut g))).sum();
        g.scale(1.0 / n);
        opt.step(net, &g);
        hist.push(total / n);
    }
    hist
}

/// 一組候選的分數（越大越前面）
pub fn scores(net: &Mlp, xs: &[Vec<f64>]) -> Vec<f64> {
    xs.iter().map(|x| net.forward(x)[0]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2026-12-21 以前的前向：每一列配置新的記憶體（拿來對照）
    fn old_trace(net: &Mlp, x: &[f64]) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut zs = Vec::new();
        let mut acts = vec![x.to_vec()];
        for l in &net.layers {
            let input = acts.last().expect("至少有輸入");
            let z: Vec<f64> = (0..l.n_out).map(|o| l.b[o] + l.w[o * l.n_in..(o + 1) * l.n_in].iter().zip(input).map(|(w, x)| w * x).sum::<f64>()).collect();
            let a: Vec<f64> = z.iter().map(|&v| l.act.apply(v)).collect();
            zs.push(z);
            acts.push(a);
        }
        (zs, acts)
    }

    /// 2026-12-21 以前的反向（拿來對照）
    fn old_backward(net: &Mlp, zs: &[Vec<f64>], acts: &[Vec<f64>], dout: &[f64], g: &mut Grads) {
        let last = net.layers.len() - 1;
        let mut delta: Vec<f64> = dout.iter().enumerate().map(|(o, d)| d * net.layers[last].act.deriv(zs[last][o], acts[last + 1][o])).collect();
        for l in (0..net.layers.len()).rev() {
            let layer = &net.layers[l];
            let input = &acts[l];
            for o in 0..layer.n_out {
                g.b[l][o] += delta[o];
                let row = &mut g.w[l][o * layer.n_in..(o + 1) * layer.n_in];
                for (gw, x) in row.iter_mut().zip(input) {
                    *gw += delta[o] * x;
                }
            }
            if l > 0 {
                let prev = &net.layers[l - 1];
                delta = (0..layer.n_in)
                    .map(|i| {
                        let s: f64 = (0..layer.n_out).map(|o| layer.w[o * layer.n_in + i] * delta[o]).sum();
                        s * prev.act.deriv(zs[l - 1][i], acts[l][i])
                    })
                    .collect();
            }
        }
    }

    /// 2026-12-21 以前的訓練（拿來對照）
    fn old_train(net: &mut Mlp, groups: &[Group], cfg: TrainConfig) -> Vec<f64> {
        let mut opt = Adam::new(net, cfg.lr, cfg.wd);
        let n = groups.iter().map(|g| g.w).sum::<f64>().max(1e-12);
        let mut hist = Vec::new();
        for _ in 0..cfg.epochs {
            let mut g = net.zero_grads();
            let total: f64 = groups
                .iter()
                .map(|grp| {
                    let traces: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>)> = grp.x.iter().map(|x| old_trace(net, x)).collect();
                    let s: Vec<f64> = traces.iter().map(|t| t.1.last().expect("有輸出")[0]).collect();
                    let m = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let z: f64 = s.iter().map(|v| (v - m).exp()).sum();
                    let loss = -(s[grp.pos] - m - z.ln());
                    for (i, t) in traces.iter().enumerate() {
                        let p = (s[i] - m).exp() / z;
                        let d = grp.w * (p - if i == grp.pos { 1.0 } else { 0.0 });
                        old_backward(net, &t.0, &t.1, &[d], &mut g);
                    }
                    grp.w * loss
                })
                .sum();
            g.scale(1.0 / n);
            opt.step(net, &g);
            hist.push(total / n);
        }
        hist
    }

    /// 2026-12-21 訓練改成同一題的候選並排算、暫存重複用：和原本一列一列的寫法訓練出來的權重、每輪損失一個位元都不差
    #[test]
    fn batched_training_is_bit_for_bit_like_before() {
        let shapes: [(&[usize], &[Act]); 4] = [
            (&[6, 12, 1], &[Act::Tanh, Act::Linear]),
            (&[6, 8, 5, 1], &[Act::Relu, Act::Tanh, Act::Linear]),
            (&[6, 4, 1], &[Act::Sigmoid, Act::Linear]),
            (&[6, 1], &[Act::Linear]),
        ];
        for (k, (sizes, acts)) in shapes.into_iter().enumerate() {
            let mut rng = Rng::new(100 + k as u64);
            let groups: Vec<Group> = (0..60)
                .map(|j| {
                    let rows = if j % 13 == 0 { 100 } else { 1 + j % 9 };
                    let x: Vec<Vec<f64>> = (0..rows).map(|_| (0..6).map(|_| rng.normal() * 3.0).collect()).collect();
                    Group { x, pos: (j * 7) % rows, also: Vec::new(), w: if j % 4 == 0 { 2.0 } else { 1.0 } }
                })
                .collect();
            let cfg = TrainConfig { epochs: 40, lr: 0.02, wd: 1e-4 };
            let mut a = Mlp::new(sizes, acts, 7 + k as u64);
            let mut b = a.clone();
            let mut c = a.clone();
            let ha = old_train(&mut a, &groups, cfg);
            let hb = train_listwise_from(&mut b, groups.as_slice(), cfg);
            let hc = train_listwise(&mut c, &groups, cfg);
            let bits = |n: &Mlp| n.layers.iter().flat_map(|l| l.w.iter().chain(&l.b)).map(|v| v.to_bits()).collect::<Vec<u64>>();
            assert_eq!(bits(&a), bits(&b), "形狀 {k}：權重一個位元都不差");
            assert_eq!(bits(&a), bits(&c), "形狀 {k}");
            assert_eq!(ha.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), hb.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "形狀 {k}：每輪損失");
            assert_eq!(ha.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), hc.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "形狀 {k}");
        }
    }

    #[test]
    fn training_from_a_source_matches_prepared_groups() {
        let mut rng = Rng::new(9);
        let groups: Vec<Group> = (0..40)
            .map(|k| {
                let rows = 3 + k % 5;
                let x: Vec<Vec<f64>> = (0..rows).map(|_| (0..4).map(|_| rng.normal()).collect()).collect();
                Group { x, pos: k % rows, also: if k % 4 == 0 { vec![(k + 1) % rows, (k + 2) % rows] } else { Vec::new() }, w: if k % 3 == 0 { 2.0 } else { 1.0 } }
            })
            .collect();
        let cfg = TrainConfig { epochs: 50, lr: 0.01, wd: 1e-4 };
        let mut a = Mlp::new(&[4, 6, 1], &[Act::Tanh, Act::Linear], 3);
        let mut b = a.clone();
        let ha = train_listwise(&mut a, &groups, cfg);
        let hb = train_listwise_from(&mut b, groups.as_slice(), cfg);
        assert_eq!(ha, hb, "每輪的損失一模一樣");
        assert_eq!(a.to_text(), b.to_text(), "權重一模一樣");
    }

    #[test]
    fn learns_xor() {
        let xs = vec![vec![0.0, 0.0], vec![0.0, 1.0], vec![1.0, 0.0], vec![1.0, 1.0]];
        let ys = vec![0.0, 1.0, 1.0, 0.0];
        let mut net = Mlp::new(&[2, 8, 1], &[Act::Tanh, Act::Linear], 7);
        let hist = train_binary(&mut net, &xs, &ys, TrainConfig { epochs: 2000, lr: 0.05, wd: 0.0 });
        assert!(hist.last().unwrap() < &0.05, "損失 {:?}", hist.last());
        for (x, y) in xs.iter().zip(&ys) {
            assert_eq!(predict_proba(&net, x) > 0.5, *y > 0.5, "{x:?}");
        }
    }

    /// 反向傳播的梯度和數值微分一樣
    #[test]
    fn gradients_match_finite_differences() {
        let mut net = Mlp::new(&[3, 5, 4, 1], &[Act::Tanh, Act::Sigmoid, Act::Linear], 11);
        let mut rng = Rng::new(3);
        for l in &mut net.layers {
            l.b.iter_mut().for_each(|b| *b = rng.normal() * 0.3);
        }
        let x: Vec<Vec<f64>> = (0..4).map(|_| (0..3).map(|_| rng.normal()).collect()).collect();
        // 一個答案、三個候選都算對（2026-12-23）
        for also in [Vec::new(), vec![0, 3]] {
            check_gradients(&net, &Group { x: x.clone(), pos: 2, also, w: 1.5 });
        }
    }

    fn check_gradients(net: &Mlp, group: &Group) {
        let mut g = net.zero_grads();
        listwise_loss(net, group, Some(&mut g));
        let h = 1e-6;
        let mut worst: f64 = 0.0;
        for l in 0..net.layers.len() {
            for k in 0..net.layers[l].w.len() {
                let mut up = net.clone();
                up.layers[l].w[k] += h;
                let mut dn = net.clone();
                dn.layers[l].w[k] -= h;
                let num = (listwise_loss(&up, group, None) - listwise_loss(&dn, group, None)) / (2.0 * h);
                worst = worst.max((num - g.w[l][k]).abs());
            }
            for k in 0..net.layers[l].b.len() {
                let mut up = net.clone();
                up.layers[l].b[k] += h;
                let mut dn = net.clone();
                dn.layers[l].b[k] -= h;
                let num = (listwise_loss(&up, group, None) - listwise_loss(&dn, group, None)) / (2.0 * h);
                worst = worst.max((num - g.b[l][k]).abs());
            }
        }
        assert!(worst < 1e-7, "最大誤差 {worst}");
    }

    #[test]
    fn learns_to_pick_the_right_candidate() {
        // 第 0 個特徵是線索（對的那個比較大），第 1 個是雜訊
        let mut rng = Rng::new(5);
        let make = |rng: &mut Rng| {
            let pos = (rng.next_u64() % 6) as usize;
            let x = (0..6).map(|i| vec![rng.uniform() * 0.5 + if i == pos { 0.6 } else { 0.0 }, rng.uniform()]).collect();
            Group::new(x, pos)
        };
        let train: Vec<Group> = (0..80).map(|_| make(&mut rng)).collect();
        let test: Vec<Group> = (0..200).map(|_| make(&mut rng)).collect();
        let mut net = Mlp::new(&[2, 6, 1], &[Act::Tanh, Act::Linear], 9);
        let hist = train_listwise(&mut net, &train, TrainConfig { epochs: 300, lr: 0.01, wd: 1e-4 });
        assert!(hist.last().unwrap() < &hist[0], "損失沒有下降");
        let right = test
            .iter()
            .filter(|g| {
                let s = scores(&net, &g.x);
                let best = (0..s.len()).max_by(|a, b| s[*a].total_cmp(&s[*b])).unwrap();
                best == g.pos
            })
            .count();
        assert!(right >= 190, "200 題答對 {right} 題");
    }

    /// 一題有好幾個正確答案（2026-12-23）：損失是 −ln（答對的機率加起來）；分數差很多也算得出來；
    /// 訓練會把其中一個排到第一名，不會因為另一個也對就互相拉扯
    #[test]
    fn several_right_answers_share_the_credit() {
        let mut share = Vec::new();
        let s = [1.0, 3.0, 2.0, -1.0];
        let z: f64 = s.iter().map(|v: &f64| (v - 3.0).exp()).sum();
        let one = right_share(&s, 3.0, 2, &[], &mut share);
        assert_eq!((one, share.clone()), (-1.0, vec![0.0, 0.0, 1.0, 0.0]), "一個答案和以前一樣");
        let two = right_share(&s, 3.0, 2, &[0], &mut share);
        let p = |i: usize| (s[i] - 3.0).exp() / z;
        assert!((-(two - z.ln()) - -(p(0) + p(2)).ln()).abs() < 1e-12);
        assert!((share[0] + share[2] - 1.0).abs() < 1e-12 && (share[2] / share[0] - (1.0f64).exp()).abs() < 1e-12 && share[1] == 0.0);
        let far = right_share(&[0.0, -2000.0, -2001.0], 0.0, 1, &[2], &mut share);
        assert!(far.is_finite() && share.iter().all(|v| v.is_finite()), "分數差很多：{far} {share:?}");
        // 第 0 個特徵大的都是正確的（每題 2 個），第 1 個是雜訊
        let mut rng = Rng::new(6);
        let make = |rng: &mut Rng| {
            let (a, b) = ((rng.next_u64() % 3) as usize, 3 + (rng.next_u64() % 3) as usize);
            let x = (0..6).map(|i| vec![rng.uniform() * 0.5 + if i == a || i == b { 0.6 } else { 0.0 }, rng.uniform()]).collect();
            Group { also: vec![b], ..Group::new(x, a) }
        };
        let train: Vec<Group> = (0..80).map(|_| make(&mut rng)).collect();
        let test: Vec<Group> = (0..200).map(|_| make(&mut rng)).collect();
        let mut net = Mlp::new(&[2, 6, 1], &[Act::Tanh, Act::Linear], 9);
        let hist = train_listwise(&mut net, &train, TrainConfig { epochs: 300, lr: 0.01, wd: 1e-4 });
        assert!(hist.last().unwrap() < &hist[0]);
        let right = test
            .iter()
            .filter(|g| {
                let s = scores(&net, &g.x);
                let best = (0..s.len()).max_by(|a, b| s[*a].total_cmp(&s[*b])).unwrap();
                best == g.pos || g.also.contains(&best)
            })
            .count();
        assert!(right >= 190, "200 題答對 {right} 題");
    }

    /// 權重 2 的一題＝同一題出現兩次
    #[test]
    fn weight_two_equals_two_copies() {
        let net = Mlp::new(&[2, 3, 1], &[Act::Tanh, Act::Linear], 4);
        let x = vec![vec![0.3, -0.2], vec![0.1, 0.9], vec![-0.5, 0.4]];
        let one = Group::new(x.clone(), 1);
        let two = Group { x, pos: 1, also: Vec::new(), w: 2.0 };
        let (mut g1, mut g2) = (net.zero_grads(), net.zero_grads());
        let l1 = listwise_loss(&net, &one, Some(&mut g1)) + listwise_loss(&net, &one, Some(&mut g1));
        let l2 = listwise_loss(&net, &two, Some(&mut g2));
        assert!((l1 - l2).abs() < 1e-12);
        for (a, b) in g1.w.iter().flatten().zip(g2.w.iter().flatten()) {
            assert!((a - b).abs() < 1e-12);
        }
        // 從上一代接著訓練：損失接著往下
        let data = vec![two.clone(), Group::new(vec![vec![0.9, 0.1], vec![0.0, 0.0]], 0)];
        let cfg = TrainConfig { epochs: 100, lr: 0.01, wd: 1e-4 };
        let mut gen1 = net.clone();
        let h1 = train_listwise(&mut gen1, &data, cfg);
        let mut gen2 = gen1.clone();
        let h2 = train_listwise(&mut gen2, &data, cfg);
        assert!(h2[0] <= h1[h1.len() - 1] + 1e-9 && h2[h2.len() - 1] < h2[0], "{} {} {}", h1[h1.len() - 1], h2[0], h2[h2.len() - 1]);
    }

    /// 數字的訓練學得會彎曲的關係（y = x²），而且比一條直線準
    #[test]
    fn regression_learns_a_curve() {
        let xs: Vec<Vec<f64>> = (0..41).map(|i| vec![-1.0 + i as f64 / 20.0]).collect();
        let ys: Vec<f64> = xs.iter().map(|x| x[0] * x[0]).collect();
        let mut net = Mlp::new(&[1, 8, 1], &[Act::Tanh, Act::Linear], 3);
        let hist = train_regression(&mut net, &xs, &ys, TrainConfig { epochs: 3000, lr: 0.02, wd: 0.0 });
        let mse = |p: &dyn Fn(&[f64]) -> f64| xs.iter().zip(&ys).map(|(x, y)| (p(x) - y).powi(2)).sum::<f64>() / xs.len() as f64;
        let net_mse = mse(&|x| net.forward(x)[0]);
        // 最好的直線是 y = 平均（x 和 x² 在對稱的範圍裡不相關）
        let avg = ys.iter().sum::<f64>() / ys.len() as f64;
        let line_mse = mse(&|_| avg);
        assert!(hist.last().unwrap() < &hist[0], "損失沒有下降");
        assert!(net_mse < line_mse / 20.0, "神經網路 {net_mse}，直線 {line_mse}");
    }

    #[test]
    fn same_seed_same_result_and_text_round_trip() {
        let xs = vec![vec![0.1, 0.2], vec![0.9, 0.4]];
        let ys = vec![0.0, 1.0];
        let cfg = TrainConfig { epochs: 50, lr: 0.01, wd: 1e-4 };
        let mut a = Mlp::new(&[2, 3, 1], &[Act::Relu, Act::Linear], 42);
        let mut b = Mlp::new(&[2, 3, 1], &[Act::Relu, Act::Linear], 42);
        train_binary(&mut a, &xs, &ys, cfg);
        train_binary(&mut b, &xs, &ys, cfg);
        assert_eq!(a, b);
        let back = Mlp::from_text(&a.to_text()).unwrap();
        assert_eq!(a, back);
        assert!(Mlp::from_text("fincial-nn 1\nlayer 2 3 tanh\nw 1 2\nb 0 0 0\n").is_none(), "數量不對要拒絕");
        assert_eq!(a.n_params(), 2 * 3 + 3 + 3 + 1);
        let mut rng = Rng::new(1);
        let mut v: Vec<u32> = (0..10).collect();
        rng.shuffle(&mut v);
        let mut sorted = v.clone();
        sorted.sort();
        assert_eq!(sorted, (0..10).collect::<Vec<_>>());
    }
}

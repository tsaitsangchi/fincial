//! pandas／numpy 的算法（ml/stock_turning.py 改成 Rust 用；使用者 2026-12-14「此系統以rust為主」）。
//!
//! - 移動平均：pandas 的 roll_mean（Kahan 加減、加和減各自的補償、「連續相同的值」與正負號的特例），結果和 pandas 逐位元相同。
//! - 移動標準差：pandas 3.1 的 roll_var 試了四種寫法都對不上最後一位，改用每個視窗直接算（兩次走訪）；
//!   和 pandas 差在 1e-15 左右（相對），不影響任何比大小（形狀比對的圖庫已經用同樣的算法、標籤完全一樣）。
//! - 移動最大／最小、位移、漲跌幅：沒有加減的誤差，和 pandas 完全相同。
//! - numpy 的加總（8 個累加器的兩兩加總）、分位數（線性內插）、中位數、np.interp。

/// numpy 排序的大小（np.sort／argsort）：NaN 一律排最後（不管正負號），−0 和 0 一樣大。
/// Rust 的 total_cmp 會把帶負號的 NaN（x86 上 0/0、log(負數) 算出來的）排在最前面，不能用
pub fn cmp_nan_last(a: f64, b: f64) -> std::cmp::Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).expect("不是 NaN"),
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
    }
}

/// pandas 的 shift(k)
pub fn shift(v: &[f64], k: usize) -> Vec<f64> {
    (0..v.len()).map(|i| if i >= k { v[i - k] } else { f64::NAN }).collect()
}

/// pandas 的 pct_change(k)：v[i] / v[i − k] − 1
pub fn pct_change(v: &[f64], k: usize) -> Vec<f64> {
    (0..v.len()).map(|i| if i >= k { v[i] / v[i - k] - 1.0 } else { f64::NAN }).collect()
}

#[derive(Default)]
struct MeanState {
    nobs: i64,
    neg: i64,
    sum: f64,
    c_add: f64,
    c_rem: f64,
    same: i64,
    prev: f64,
}

impl MeanState {
    fn add(&mut self, val: f64) {
        if val.is_nan() {
            return;
        }
        self.nobs += 1;
        let y = val - self.c_add;
        let t = self.sum + y;
        self.c_add = t - self.sum - y;
        self.sum = t;
        if val.is_sign_negative() {
            self.neg += 1;
        }
        self.same = if val == self.prev { self.same + 1 } else { 1 };
        self.prev = val;
    }

    fn remove(&mut self, val: f64) {
        if val.is_nan() {
            return;
        }
        self.nobs -= 1;
        let y = -val - self.c_rem;
        let t = self.sum + y;
        self.c_rem = t - self.sum - y;
        self.sum = t;
        if val.is_sign_negative() {
            self.neg -= 1;
        }
    }

    fn value(&self, minp: i64) -> f64 {
        if self.nobs >= minp && self.nobs > 0 {
            let r = self.sum / self.nobs as f64;
            if self.same >= self.nobs {
                self.prev
            } else if (self.neg == 0 && r < 0.0) || (self.neg == self.nobs && r > 0.0) {
                0.0
            } else {
                r
            }
        } else {
            f64::NAN
        }
    }
}

/// pandas 的 rolling(w).mean()（min_periods = w；NaN 不算）
pub fn rolling_mean(v: &[f64], w: usize) -> Vec<f64> {
    let n = v.len();
    let minp = w.max(1) as i64;
    let mut out = vec![f64::NAN; n];
    let mut st = MeanState::default();
    for i in 0..n {
        let s = (i + 1).saturating_sub(w);
        if i == 0 || s >= i {
            st = MeanState { prev: v[s], ..Default::default() };
            for &x in &v[s..=i] {
                st.add(x);
            }
        } else {
            for &x in &v[i.saturating_sub(w)..s] {
                st.remove(x);
            }
            st.add(v[i]);
        }
        out[i] = st.value(minp);
    }
    out
}

/// pandas 的 rolling(w).std()（ddof 1；視窗裡要有 w 個不是 NaN 的值），逐位元組和 pandas 3.1.1 一樣。
/// 照 pandas 的原始碼（pandas/_libs/window/aggregations.pyx 的 roll_var）：無限大先當成 NaN；Welford 加 Kahan 補償
/// （加進來和移出去各一個補償）；一次更新以後平方和掉到原本的 1e3 × ε 以下（精度幾乎沒了）就把整個視窗重新加一次；
/// 變異數是負的時標準差是 0。2026-12-21 和 pandas 逐列比：579 檔的日報酬 × 20、60 日共 4,380,300 列、2,000 組隨機資料，全部一樣。
/// 原本每個視窗直接算，最後一位會差一點
pub fn rolling_std(v: &[f64], w: usize) -> Vec<f64> {
    const INV_COND_TOL: f64 = f64::EPSILON * 1e3;
    #[derive(Default)]
    struct Var {
        nobs: f64,
        mean: f64,
        ssq: f64,
        c_add: f64,
        c_rem: f64,
        unstable: bool,
    }
    impl Var {
        fn add(&mut self, x: f64) {
            let m2 = self.ssq;
            if x.is_nan() {
                return;
            }
            self.nobs += 1.0;
            let pm = self.mean - self.c_add;
            let y = x - self.c_add;
            let t = y - self.mean;
            self.c_add = t + self.mean - y;
            self.mean = if self.nobs != 0.0 { self.mean + t / self.nobs } else { 0.0 };
            self.ssq += (x - pm) * (x - self.mean);
            if m2 * INV_COND_TOL > self.ssq {
                self.unstable = true;
            }
        }
        fn remove(&mut self, x: f64) {
            let m2 = self.ssq;
            if x.is_nan() {
                return;
            }
            self.nobs -= 1.0;
            if self.nobs != 0.0 {
                let pm = self.mean - self.c_rem;
                let y = x - self.c_rem;
                let t = y - self.mean;
                self.c_rem = t + self.mean - y;
                self.mean -= t / self.nobs;
                self.ssq -= (x - pm) * (x - self.mean);
                if m2 * INV_COND_TOL > self.ssq {
                    self.unstable = true;
                }
            } else {
                self.mean = 0.0;
                self.ssq = 0.0;
                self.unstable = false;
            }
        }
    }
    // pandas 先把無限大換成 NaN 再算
    let v: Vec<f64> = v.iter().map(|&x| if x.is_infinite() { f64::NAN } else { x }).collect();
    let mut out = vec![f64::NAN; v.len()];
    let minp = w.max(1) as f64;
    let mut st = Var::default();
    for i in 0..v.len() {
        let s = (i + 1).saturating_sub(w);
        let recompute = i == 0 || s >= i;
        if !recompute {
            for x in &v[i.saturating_sub(w)..s] {
                st.remove(*x);
            }
            st.add(v[i]);
        }
        if recompute || st.unstable {
            st = Var::default();
            for x in &v[s..=i] {
                st.add(*x);
            }
            st.unstable = false;
        }
        if st.nobs >= minp && st.nobs > 1.0 {
            let var = st.ssq / (st.nobs - 1.0);
            out[i] = if var < 0.0 { 0.0 } else { var.sqrt() };
        }
    }
    out
}

fn rolling_ext(v: &[f64], w: usize, max: bool) -> Vec<f64> {
    (0..v.len())
        .map(|i| {
            if i + 1 < w {
                return f64::NAN;
            }
            let win = &v[i + 1 - w..=i];
            if win.iter().any(|x| x.is_nan()) {
                return f64::NAN;
            }
            win.iter().copied().fold(win[0], |a, b| if (max && b > a) || (!max && b < a) { b } else { a })
        })
        .collect()
}

/// pandas 的 rolling(w).max()
pub fn rolling_max(v: &[f64], w: usize) -> Vec<f64> {
    rolling_ext(v, w, true)
}

/// pandas 的 rolling(w).min()
pub fn rolling_min(v: &[f64], w: usize) -> Vec<f64> {
    rolling_ext(v, w, false)
}

/// pandas 的 rolling(w).sum()，只用在 0／1 的值（加總沒有誤差）
pub fn rolling_count(v: &[f64], w: usize) -> Vec<f64> {
    (0..v.len())
        .map(|i| {
            if i + 1 < w {
                return f64::NAN;
            }
            let win = &v[i + 1 - w..=i];
            if win.iter().any(|x| x.is_nan()) { f64::NAN } else { win.iter().sum() }
        })
        .collect()
}

/// rolling(w).apply(lambda a: w − 1 − argmin(a))（max = true 是 argmax）：最低（高）點在幾天前，一樣低（高）取最早的
pub fn rolling_days_since_ext(v: &[f64], w: usize, max: bool) -> Vec<f64> {
    (0..v.len())
        .map(|i| {
            if i + 1 < w {
                return f64::NAN;
            }
            let win = &v[i + 1 - w..=i];
            if win.iter().any(|x| x.is_nan()) {
                return f64::NAN;
            }
            let mut best = 0;
            for j in 1..w {
                if (max && win[j] > win[best]) || (!max && win[j] < win[best]) {
                    best = j;
                }
            }
            (w - 1 - best) as f64
        })
        .collect()
}

/// numpy 的加總（np.sum：從 0 開始加兩兩加總；8 個累加器）
pub fn np_sum(a: &[f64]) -> f64 {
    fn pw(a: &[f64]) -> f64 {
        let n = a.len();
        if n < 8 {
            let mut r = 0.0;
            for &x in a {
                r += x;
            }
            r
        } else if n <= 128 {
            let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
            let mut i = 8;
            while i < n - n % 8 {
                for j in 0..8 {
                    r[j] += a[i + j];
                }
                i += 8;
            }
            let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            while i < n {
                res += a[i];
                i += 1;
            }
            res
        } else {
            let mut n2 = n / 2;
            n2 -= n2 % 8;
            pw(&a[..n2]) + pw(&a[n2..])
        }
    }
    0.0 + pw(a)
}

/// numpy 的平均（np.mean：加總 ÷ 個數）
pub fn np_mean(a: &[f64]) -> f64 {
    np_sum(a) / a.len() as f64
}

/// numpy 的分位數（線性內插，np.quantile 預設；`v` 不能是空的，會被排序）
pub fn np_quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_unstable_by(|a, b| cmp_nan_last(*a, *b));
    let n = v.len();
    let virt = (n - 1) as f64 * q;
    let lo = (virt.floor() as usize).min(n - 1);
    let hi = (lo + 1).min(n - 1);
    let g = virt - lo as f64;
    lerp(v[lo], v[hi], g)
}

/// numpy 的內插（_lerp：t ≥ 0.5 時從 b 往回算）
fn lerp(a: f64, b: f64, t: f64) -> f64 {
    let d = b - a;
    if t >= 0.5 { b - d * (1.0 - t) } else { a + d * t }
}

/// numpy 的中位數（偶數個是中間兩個的平均；`v` 不能是空的，會被排序）
pub fn np_median(v: &mut [f64]) -> f64 {
    v.sort_unstable_by(|a, b| cmp_nan_last(*a, *b));
    let n = v.len();
    if n % 2 == 1 { v[n / 2] } else { np_mean(&[v[n / 2 - 1], v[n / 2]]) }
}

/// np.interp(x, xp, fp)（xp 由小到大）
pub fn np_interp(x: f64, xp: &[f64], fp: &[f64]) -> f64 {
    let n = xp.len();
    if x.is_nan() {
        return f64::NAN;
    }
    if x <= xp[0] {
        return fp[0]; // 剛好等於第一個也是 fp[0]
    }
    if x >= xp[n - 1] {
        return fp[n - 1];
    }
    let j = xp.partition_point(|&v| v <= x) - 1; // xp[j] ≤ x < xp[j + 1]
    if xp[j] == x {
        return fp[j];
    }
    let slope = (fp[j + 1] - fp[j]) / (xp[j + 1] - xp[j]);
    let r = slope * (x - xp[j]) + fp[j];
    if r.is_nan() {
        let r2 = slope * (x - xp[j + 1]) + fp[j + 1];
        if r2.is_nan() && fp[j] == fp[j + 1] { fp[j] } else { r2 }
    } else {
        r
    }
}

/// Python 的 float(f"{v:.5g}")：留 5 位有效數字
pub fn sig5(v: f64) -> f64 {
    if !v.is_finite() || v == 0.0 {
        return v;
    }
    format!("{v:.4e}").parse().unwrap_or(v)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rolling_mean_handles_flat_stretches_and_nan() {
        let v = [1.0, 2.0, f64::NAN, 4.0, 4.0, 4.0, 4.0];
        let m = rolling_mean(&v, 3);
        assert!(m[0].is_nan() && m[1].is_nan() && m[2].is_nan() && m[3].is_nan() && m[4].is_nan());
        assert_eq!(m[5], 4.0);
        assert_eq!(m[6], 4.0);
        let m2 = rolling_mean(&[1.0, 2.0, 3.0, 4.0], 2);
        assert_eq!(m2[1..], [1.5, 2.5, 3.5]);
    }

    #[test]
    fn rolling_std_is_bit_for_bit_pandas() {
        // pandas 3.1.1：pd.Series(v).rolling(3).std()（有 NaN、無限大、一段一樣的值、大小差很多的值）
        let v = [
            1.0,
            2.0,
            4.0,
            f64::NAN,
            3.0,
            3.0,
            3.0,
            3.0,
            0.1,
            0.2,
            0.3,
            0.7,
            1e-3,
            5.5,
            f64::INFINITY,
            0.5,
            0.25,
            0.125,
            1e6,
            1e-6,
            2.0,
        ];
        let want = [
            f64::NAN,
            f64::NAN,
            1.5275252316519465,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.0,
            0.0,
            1.6743157806499145,
            1.6462077633154326,
            0.09999999999999318,
            0.26457513110645664,
            0.35071403355630354,
            2.9935375394339054,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            0.19094065395649334,
            577350.1609364537,
            577350.2331049488,
            577349.691839934,
        ];
        let got = rolling_std(&v, 3);
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()), "第 {i} 個：{g:?} 應該是 {w:?}");
        }
    }

    #[test]
    fn numpy_helpers_match_hand_values() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(np_quantile(&mut v.clone(), 0.5), 2.5);
        assert_eq!(np_quantile(&mut v, 0.25), 1.75);
        assert_eq!(np_median(&mut vec![3.0, 1.0, 2.0]), 2.0);
        assert_eq!(np_interp(0.5, &[0.0, 1.0], &[0.0, 2.0]), 1.0);
        assert_eq!(np_interp(-1.0, &[0.0, 1.0], &[5.0, 2.0]), 5.0);
        assert_eq!(np_interp(1.0, &[0.0, 1.0], &[5.0, 2.0]), 2.0);
        assert_eq!(sig5(123.456789), 123.46);
        assert_eq!(sig5(0.000123456), 0.00012346);
        assert_eq!(rolling_days_since_ext(&[3.0, 1.0, 1.0, 2.0], 3, false)[3], 2.0, "視窗 [1, 1, 2]：最低點取最早的，在 2 天前");
        assert_eq!(np_sum(&(1..=20).map(f64::from).collect::<Vec<_>>()), 210.0);
        let neg_nan = f64::from_bits(0xFFF8_0000_0000_0000);
        let mut v = [2.0, neg_nan, -1.0, f64::NAN];
        v.sort_by(|a, b| cmp_nan_last(*a, *b));
        assert_eq!(v[..2], [-1.0, 2.0], "NaN（不管正負號）排最後");
        // scipy：norm.cdf(0.3)、norm.cdf(-1.7)、norm.cdf(9.5)、norm.cdf(-40.0)
        assert_eq!([ndtr(0.3), ndtr(-1.7), ndtr(9.5), ndtr(-40.0)], [0.6179114221889526, 0.04456546275854304, 1.0, 0.0]);
        assert_eq!(max_accumulate(&[0.2, 0.1, 0.5, f64::NAN, 0.9])[..3], [0.2, 0.2, 0.5]);
    }
}

// ---------------------------------------------------------------- scipy 的常態分配（cephes，和 scipy.special.ndtr 逐位元相同）

const ERF_P: [f64; 9] = [
    2.46196981473530512524E-10, 5.64189564831068821977E-1, 7.46321056442269912687E0, 4.86371970985681366614E1,
    1.96520832956077098242E2, 5.26445194995477358631E2, 9.34528527171957607540E2, 1.02755188689515710272E3,
    5.57535335369399327526E2,
];
const ERF_Q: [f64; 8] = [
    1.32281951154744992508E1, 8.67072140885989742329E1, 3.54937778887819891062E2, 9.75708501743205489753E2,
    1.82390916687909736289E3, 2.24633760818710981792E3, 1.65666309194161350182E3, 5.57535340817727675546E2,
];
const ERF_R: [f64; 6] = [
    5.64189583547755073984E-1, 1.27536670759978104416E0, 5.01905042251180477414E0, 6.16021097993053585195E0,
    7.40974269950448939160E0, 2.97886665372100240670E0,
];
const ERF_S: [f64; 6] = [
    2.26052863220117276590E0, 9.39603524938001434673E0, 1.20489539808096656605E1, 1.70814450747565897222E1,
    9.60896809063285878198E0, 3.36907645100081516050E0,
];
const ERF_T: [f64; 5] = [
    9.60497373987051638749E0, 9.00260197203842689217E1, 2.23200534594684319226E3, 7.00332514112805075473E3,
    5.55923013010394962768E4,
];
const ERF_U: [f64; 5] = [
    3.35617141647503099647E1, 5.21357949780152679795E2, 4.59432382970980127987E3, 2.26290000613890934246E4,
    4.92673942608635921086E4,
];
const MAXLOG: f64 = 7.09782712893383996843E2;

fn polevl(x: f64, c: &[f64]) -> f64 {
    c[1..].iter().fold(c[0], |a, v| a * x + v)
}

fn p1evl(x: f64, c: &[f64]) -> f64 {
    c[1..].iter().fold(x + c[0], |a, v| a * x + v)
}

fn erf(x: f64) -> f64 {
    if x.abs() > 1.0 {
        return 1.0 - erfc(x);
    }
    let z = x * x;
    x * polevl(z, &ERF_T) / p1evl(z, &ERF_U)
}

fn erfc(a: f64) -> f64 {
    let x = a.abs();
    if x < 1.0 {
        return 1.0 - erf(a);
    }
    let z = -a * a;
    if z < -MAXLOG {
        return if a < 0.0 { 2.0 } else { 0.0 };
    }
    let z = z.exp();
    let (p, q) = if x < 8.0 { (polevl(x, &ERF_P), p1evl(x, &ERF_Q)) } else { (polevl(x, &ERF_R), p1evl(x, &ERF_S)) };
    let mut y = (z * p) / q;
    if a < 0.0 {
        y = 2.0 - y;
    }
    if y == 0.0 {
        return if a < 0.0 { 2.0 } else { 0.0 };
    }
    y
}

/// scipy.stats.norm.cdf（＝ scipy.special.ndtr）
pub fn ndtr(a: f64) -> f64 {
    if a.is_nan() {
        return f64::NAN;
    }
    let x = a * std::f64::consts::FRAC_1_SQRT_2;
    let z = x.abs();
    if z < std::f64::consts::FRAC_1_SQRT_2 {
        return 0.5 + 0.5 * erf(x);
    }
    let y = 0.5 * erfc(z);
    if x > 0.0 { 1.0 - y } else { y }
}

/// np.clip(v, lo, hi)（NaN 維持 NaN）
pub fn clip(v: f64, lo: f64, hi: f64) -> f64 {
    if v.is_nan() { v } else { v.max(lo).min(hi) }
}

/// np.maximum.accumulate（遇到 NaN 之後都是 NaN）
pub fn max_accumulate(v: &[f64]) -> Vec<f64> {
    let mut best = f64::NAN;
    v.iter()
        .enumerate()
        .map(|(i, &x)| {
            best = if i == 0 { x } else if x.is_nan() || best.is_nan() { f64::NAN } else { best.max(x) };
            best
        })
        .collect()
}

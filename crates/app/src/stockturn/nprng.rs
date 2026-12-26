//! numpy 的亂數（np.random.default_rng(seed)：SeedSequence → PCG64；integers 用 Lemire 的方法），
//! 同一個種子出來的整數和 numpy 一模一樣。ml/futures_strategies.py 的 boot_p（拔靴法的可行機率）改成 Rust 時用，
//! 這樣頁面上的「可行機率」和 Python 算的相同。

const MULT: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

/// numpy 的 PCG64（XSL-RR 128/64）
pub struct Pcg64 {
    state: u128,
    inc: u128,
    has32: bool,
    u32buf: u32,
}

fn hashmix(value: u32, hash_const: &mut u32) -> u32 {
    let mut v = value ^ *hash_const;
    *hash_const = hash_const.wrapping_mul(0x931e_8875);
    v = v.wrapping_mul(*hash_const);
    v ^ (v >> 16)
}

fn mix(x: u32, y: u32) -> u32 {
    let r = 0xca01_f9dd_u32.wrapping_mul(x).wrapping_sub(0x4973_f715_u32.wrapping_mul(y));
    r ^ (r >> 16)
}

/// SeedSequence(seed).generate_state(4, uint64)
fn seed_state(seed: u64) -> [u64; 4] {
    let mut entropy = vec![seed as u32];
    if seed >> 32 != 0 {
        entropy.push((seed >> 32) as u32);
    }
    let mut pool = [0u32; 4];
    let mut hc = 0x43b0_d7e5_u32;
    for (i, p) in pool.iter_mut().enumerate() {
        *p = hashmix(entropy.get(i).copied().unwrap_or(0), &mut hc);
    }
    for src in 0..4 {
        for dst in 0..4 {
            if src != dst {
                let h = hashmix(pool[src], &mut hc);
                pool[dst] = mix(pool[dst], h);
            }
        }
    }
    let mut hb = 0x8b51_f9dd_u32;
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        let mut d = pool[i % 4] ^ hb;
        hb = hb.wrapping_mul(0x58f3_8ded);
        d = d.wrapping_mul(hb);
        *w = d ^ (d >> 16);
    }
    std::array::from_fn(|j| u64::from(words[2 * j]) | (u64::from(words[2 * j + 1]) << 32))
}

impl Pcg64 {
    /// np.random.default_rng(seed)
    pub fn new(seed: u64) -> Self {
        let v = seed_state(seed);
        let s = (u128::from(v[0]) << 64) | u128::from(v[1]);
        let i = (u128::from(v[2]) << 64) | u128::from(v[3]);
        let mut r = Pcg64 { state: 0, inc: (i << 1) | 1, has32: false, u32buf: 0 };
        r.step();
        r.state = r.state.wrapping_add(s);
        r.step();
        r
    }

    fn step(&mut self) {
        self.state = self.state.wrapping_mul(MULT).wrapping_add(self.inc);
    }

    pub fn next_u64(&mut self) -> u64 {
        self.step();
        let hi = (self.state >> 64) as u64;
        let lo = self.state as u64;
        (hi ^ lo).rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if self.has32 {
            self.has32 = false;
            return self.u32buf;
        }
        let n = self.next_u64();
        self.has32 = true;
        self.u32buf = (n >> 32) as u32;
        n as u32
    }

    /// rng.integers(0, n)（n ≤ 2^32；numpy 的 Lemire 方法）
    pub fn below(&mut self, n: u64) -> u64 {
        assert!((1..=1 << 32).contains(&n));
        let rng = (n - 1) as u32;
        if rng == 0 {
            return 0;
        }
        if rng == u32::MAX {
            return u64::from(self.next_u32());
        }
        let excl = rng + 1;
        let mut m = u64::from(self.next_u32()) * u64::from(excl);
        let mut left = m as u32;
        if left < excl {
            let threshold = (u32::MAX - rng) % excl;
            while left < threshold {
                m = u64::from(self.next_u32()) * u64::from(excl);
                left = m as u32;
            }
        }
        m >> 32
    }
}

// ---------------------------------------------------------------- 連續分配（權證組合改成 Rust 用，2026-12-15）
// numpy（random/src/distributions/distributions.c）的 next_double、standard_normal（ziggurat，表格是 numpy 自己的）、
// binomial（反函數法；n·p > 30 時 BTPE）、multinomial（依序抽二項分配）。同一個種子出來的數和 numpy 一模一樣
// （crates/cli/examples/nprng_check.rs 拿 numpy 本身的輸出逐位元比過）。

use super::nprng_ziggurat::{FI_BITS, KI, WI_BITS, ZIGGURAT_NOR_INV_R, ZIGGURAT_NOR_R};

impl Pcg64 {
    /// numpy 的 next_double：(next_uint64 >> 11) / 2^53
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    /// rng.standard_normal()
    pub fn standard_normal(&mut self) -> f64 {
        loop {
            let mut r = self.next_u64();
            let idx = (r & 0xff) as usize;
            r >>= 8;
            let sign = r & 0x1;
            let rabs = (r >> 1) & 0x000f_ffff_ffff_ffff;
            let mut x = rabs as f64 * f64::from_bits(WI_BITS[idx]);
            if sign & 0x1 == 1 {
                x = -x;
            }
            if rabs < KI[idx] {
                return x;
            }
            if idx == 0 {
                loop {
                    // numpy：用 1 − U 避開 log(0)
                    let xx = -ZIGGURAT_NOR_INV_R * (-self.next_f64()).ln_1p();
                    let yy = -(-self.next_f64()).ln_1p();
                    if yy + yy > xx * xx {
                        return if (rabs >> 8) & 0x1 == 1 { -(ZIGGURAT_NOR_R + xx) } else { ZIGGURAT_NOR_R + xx };
                    }
                }
            } else if (f64::from_bits(FI_BITS[idx - 1]) - f64::from_bits(FI_BITS[idx])) * self.next_f64() + f64::from_bits(FI_BITS[idx])
                < (-0.5 * x * x).exp()
            {
                return x;
            }
        }
    }

    /// rng.binomial(n, p)
    pub fn binomial(&mut self, n: i64, p: f64) -> i64 {
        if n == 0 || p == 0.0 {
            return 0;
        }
        if p <= 0.5 {
            if p * n as f64 <= 30.0 { self.binomial_inversion(n, p) } else { self.binomial_btpe(n, p) }
        } else {
            let q = 1.0 - p;
            if q * n as f64 <= 30.0 { n - self.binomial_inversion(n, q) } else { n - self.binomial_btpe(n, q) }
        }
    }

    fn binomial_inversion(&mut self, n: i64, p: f64) -> i64 {
        let q = 1.0 - p;
        let qn = (n as f64 * q.ln()).exp();
        let np = n as f64 * p;
        let bound = (n as f64).min(np + 10.0 * (np * q + 1.0).sqrt()) as i64;
        let mut x: i64 = 0;
        let mut px = qn;
        let mut u = self.next_f64();
        while u > px {
            x += 1;
            if x > bound {
                x = 0;
                px = qn;
                u = self.next_f64();
            } else {
                u -= px;
                px = ((n - x + 1) as f64 * p * px) / (x as f64 * q);
            }
        }
        x
    }

    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn binomial_btpe(&mut self, n: i64, p: f64) -> i64 {
        let r = p.min(1.0 - p);
        let q = 1.0 - r;
        let fm = n as f64 * r + r;
        let m = fm.floor() as i64;
        let p1 = (2.195 * (n as f64 * r * q).sqrt() - 4.6 * q).floor() + 0.5;
        let xm = m as f64 + 0.5;
        let xl = xm - p1;
        let xr = xm + p1;
        let c = 0.134 + 20.5 / (15.3 + m as f64);
        let a = (fm - xl) / (fm - xl * r);
        let laml = a * (1.0 + a / 2.0);
        let a = (xr - fm) / (xr * q);
        let lamr = a * (1.0 + a / 2.0);
        let p2 = p1 * (1.0 + 2.0 * c);
        let p3 = p2 + c / laml;
        let p4 = p3 + c / lamr;
        let nf = n as f64;
        loop {
            // Step10
            let nrq = nf * r * q;
            let u = self.next_f64() * p4;
            let mut v = self.next_f64();
            let y: i64;
            if u <= p1 {
                y = (xm - p1 * v + u).floor() as i64;
                return if p > 0.5 { n - y } else { y };
            }
            if u <= p2 {
                // Step20
                let x = xl + (u - p1) / c;
                v = v * c + 1.0 - (m as f64 - x + 0.5).abs() / p1;
                if v > 1.0 {
                    continue;
                }
                y = x.floor() as i64;
            } else if u <= p3 {
                // Step30
                y = (xl + v.ln() / laml).floor() as i64;
                if y < 0 || v == 0.0 {
                    continue;
                }
                v = v * (u - p2) * laml;
            } else {
                // Step40
                y = (xr - v.ln() / lamr).floor() as i64;
                if y > n || v == 0.0 {
                    continue;
                }
                v = v * (u - p3) * lamr;
            }
            // Step50
            let k = (y - m).abs();
            if !(k > 20 && (k as f64) < nrq / 2.0 - 1.0) {
                let s = r / q;
                let a = s * (nf + 1.0);
                let mut f = 1.0;
                if m < y {
                    for i in (m + 1)..=y {
                        f *= a / i as f64 - s;
                    }
                } else if m > y {
                    for i in (y + 1)..=m {
                        f /= a / i as f64 - s;
                    }
                }
                if v > f {
                    continue;
                }
                return if p > 0.5 { n - y } else { y };
            }
            // Step52
            let kf = k as f64;
            let rho = (kf / nrq) * ((kf * (kf / 3.0 + 0.625) + 0.166_666_666_666_666_66) / nrq + 0.5);
            let t = -kf * kf / (2.0 * nrq);
            let big_a = v.ln();
            if big_a < t - rho {
                return if p > 0.5 { n - y } else { y };
            }
            if big_a > t + rho {
                continue;
            }
            let x1 = (y + 1) as f64;
            let f1 = (m + 1) as f64;
            let z = (n + 1 - m) as f64;
            let w = (n - y + 1) as f64;
            let x2 = x1 * x1;
            let f2 = f1 * f1;
            let z2 = z * z;
            let w2 = w * w;
            // numpy 的常數是 13860（1/12 的 Stirling 修正），x1、w 兩項是減的（拿 numpy 的輸出和機器碼對過，2026-12-15）
            let corr = |a1: f64, a2: f64| (13860. - (462. - (132. - (99. - 140. / a2) / a2) / a2) / a2) / a1 / 166_320.;
            let bound = xm * (f1 / x1).ln()
                + (nf - m as f64 + 0.5) * (z / w).ln()
                + (y - m) as f64 * (w * r / (x1 * q)).ln()
                + corr(f1, f2)
                + corr(z, z2)
                - corr(x1, x2)
                - corr(w, w2);
            if big_a > bound {
                continue;
            }
            return if p > 0.5 { n - y } else { y };
        }
    }

    /// rng.multinomial(n, pvals)（一列）
    pub fn multinomial(&mut self, n: i64, pvals: &[f64]) -> Vec<i64> {
        let d = pvals.len();
        let mut out = vec![0i64; d];
        if d == 0 {
            return out;
        }
        let mut remaining_p = 1.0;
        let mut dn = n;
        for j in 0..d - 1 {
            out[j] = self.binomial(dn, pvals[j] / remaining_p);
            dn -= out[j];
            if dn <= 0 {
                break;
            }
            remaining_p -= pvals[j];
        }
        if dn > 0 {
            out[d - 1] = dn;
        }
        out
    }
}

/// ml/futures_strategies.py 的 boot_p：拔靴 2000 次的平均 > 0 的比例（不到 10 個是 NaN）。
/// `rng` 要和 Python 一樣是同一個（模組共用的 default_rng(0)，照呼叫的順序一直用下去）
pub fn boot_p(x: &[f64], rng: &mut Pcg64) -> f64 {
    let x: Vec<f64> = x.iter().copied().filter(|v| !v.is_nan()).collect();
    let n = x.len();
    if n < 10 {
        return f64::NAN;
    }
    let mut buf = vec![0.0; n];
    let mut pos = 0usize;
    for _ in 0..2000 {
        for b in buf.iter_mut() {
            *b = x[rng.below(n as u64) as usize];
        }
        if super::pd::np_mean(&buf) > 0.0 {
            pos += 1;
        }
    }
    pos as f64 / 2000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_numpy_default_rng() {
        // numpy：np.random.default_rng(0).integers(0, 70, 8)、接著 .integers(0, 1000, 3)、再接著 .integers(0, 2**32, 2)
        let mut r = Pcg64::new(0);
        let a: Vec<u64> = (0..8).map(|_| r.below(70)).collect();
        let b: Vec<u64> = (0..3).map(|_| r.below(1000)).collect();
        let c: Vec<u64> = (0..2).map(|_| r.below(1 << 32)).collect();
        let want = include_str!("nprng_expected.txt").trim().to_string();
        assert_eq!(format!("{a:?} {b:?} {c:?}"), want);
    }
}

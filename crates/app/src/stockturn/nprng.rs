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
        assert!(n >= 1 && n <= 1 << 32);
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

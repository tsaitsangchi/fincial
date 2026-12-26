//! 自己寫線索用的語言（docs/preregistration/stock_replay.md 的 B）：一個線索的 6 種看法、兩個看法的 6 種合法、大盤條件。
//! 考試（`stock_range_300 think`）和每晚（[`super::night`]）用同一份。

use fincial_nn::Rng;

/// 線索的百分位壓成 16 位元：一格 1/8000
pub const PACK: f32 = 8000.0;
pub const VIEWS: [&str; 6] = ["", "（比 4 週前）", "（比 13 週前）", "（離中間多遠）", "（只看高的一半）", "（只看低的一半）"];
pub const OPS: [&str; 7] = ["", "＋", "－", "×", "取大", "取小", "，要後面這個高的時候："];
pub const CONDS: [&str; 7] = ["", "大盤波動大", "大盤波動小", "大盤 60 天漲多", "大盤 60 天跌多", "大盤離一年高點近", "大盤離一年高點遠"];

/// 一個公式：第一個線索的看法、合法、第二個線索的看法、大盤條件
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Formula {
    pub a: (u16, u8),
    pub op: u8,
    pub b: (u16, u8),
    pub cond: u8,
}

impl Formula {
    pub fn pick(rng: &mut Rng, n: usize) -> usize {
        ((rng.uniform() * n as f64) as usize).min(n - 1)
    }

    fn part(rng: &mut Rng, cols: &[u16]) -> (u16, u8) {
        (cols[Self::pick(rng, cols.len())], Self::pick(rng, VIEWS.len()) as u8)
    }

    fn cond(rng: &mut Rng) -> u8 {
        if rng.uniform() < 0.25 { 1 + Self::pick(rng, 6) as u8 } else { 0 }
    }

    pub fn random(rng: &mut Rng, cols: &[u16]) -> Self {
        Self { a: Self::part(rng, cols), op: Self::pick(rng, OPS.len()) as u8, b: Self::part(rng, cols), cond: Self::cond(rng) }.tidy()
    }

    /// 只用一個線索時，第二個一律寫成 0（同一個公式才不會算兩次）；兩個順序沒有差的，小的放前面
    pub fn tidy(mut self) -> Self {
        if self.op == 0 {
            self.b = (0, 0);
        } else if matches!(self.op, 1 | 3 | 4 | 5) && self.b < self.a {
            std::mem::swap(&mut self.a, &mut self.b);
        }
        self
    }

    /// 改一個零件
    pub fn change(mut self, rng: &mut Rng, cols: &[u16]) -> Self {
        let new = Self::random(rng, cols);
        match Self::pick(rng, 6) {
            0 => self.a.0 = Self::part(rng, cols).0,
            1 => self.a.1 = Self::pick(rng, VIEWS.len()) as u8,
            2 => self.b = Self::part(rng, cols),
            3 => self.b.1 = Self::pick(rng, VIEWS.len()) as u8,
            4 => self.op = new.op,
            _ => self.cond = Self::cond(rng),
        }
        if self.op > 0 && self.b == (0, 0) {
            self.b = Self::part(rng, cols);
        }
        self.tidy()
    }

    /// 兩個公式的零件互換
    pub fn cross(self, o: Self, rng: &mut Rng) -> Self {
        let one = |x: bool| if x { self } else { o };
        let part = |f: Self, second: bool| if second && f.op > 0 { f.b } else { f.a };
        let mut coin = || rng.uniform() < 0.5;
        Self { a: part(self, coin()), b: part(o, coin()), op: one(coin()).op, cond: one(coin()).cond }.tidy()
    }

    pub fn describe(&self, names: &[String]) -> String {
        let part = |p: (u16, u8)| format!("{}{}", names[usize::from(p.0)], VIEWS[usize::from(p.1)]);
        let body = match self.op {
            0 => part(self.a),
            4 | 5 => format!("{}、{} {}", part(self.a), part(self.b), OPS[usize::from(self.op)]),
            6 => format!("「{}」高的時候看「{}」", part(self.b), part(self.a)),
            op => format!("{} {} {}", part(self.a), OPS[usize::from(op)], part(self.b)),
        };
        if self.cond == 0 { body } else { format!("{body}（只在{}的時候）", CONDS[usize::from(self.cond)]) }
    }
}

/// 一個看法的值（`d`：比 4 週前、比 13 週前的變化）
pub fn see(view: u8, now: f32, d: [f32; 2]) -> f32 {
    match view {
        0 => now,
        1 => d[0],
        2 => d[1],
        3 => now.abs(),
        4 => now.max(0.0),
        _ => now.min(0.0),
    }
}

/// 兩個看法合起來
pub fn join(op: u8, a: f32, b: f32) -> f32 {
    match op {
        0 => a,
        1 => a + b,
        2 => a - b,
        3 => a * b,
        4 => a.max(b),
        5 => a.min(b),
        _ => if b > 0.0 { a } else { 0.0 },
    }
}

/// 對角線先消去的聯立方程式（最後一欄是答案）
pub fn solve(mut m: Vec<Vec<f64>>) -> Vec<f64> {
    let k = m.len();
    for c in 0..k {
        let p = (c..k).max_by(|&a, &b| m[a][c].abs().total_cmp(&m[b][c].abs())).expect("有列");
        m.swap(c, p);
        if m[c][c].abs() < 1e-12 {
            continue;
        }
        let top = m[c].clone();
        for (r, row) in m.iter_mut().enumerate().filter(|(r, _)| *r != c) {
            let _ = r;
            let f = row[c] / top[c];
            if f != 0.0 {
                row.iter_mut().zip(&top).for_each(|(v, t)| *v -= f * t);
            }
        }
    }
    (0..k).map(|i| if m[i][i].abs() < 1e-12 { 0.0 } else { m[i][k] / m[i][i] }).collect()
}

/// 季數少的時候 t 會虛胖：換算成常態分布的 z（Wallace 的近似）
pub fn z_of(v: impl Iterator<Item = f64> + Clone) -> f64 {
    let n = v.clone().count() as f64;
    if n < 4.0 {
        return 0.0;
    }
    let m = v.clone().sum::<f64>() / n;
    let var = v.map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1.0);
    if var <= 0.0 {
        return 0.0;
    }
    let (t, df) = (m / (var / n).sqrt(), n - 1.0);
    t.signum() * (8.0 * df + 1.0) / (8.0 * df + 3.0) * (df * (1.0 + t * t / df).ln()).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_same_formula_is_written_one_way() {
        let f = |a, op, b| Formula { a, op, b, cond: 0 }.tidy();
        assert_eq!(f((7, 1), 0, (3, 2)).b, (0, 0), "只用一個線索：第二個不算");
        for op in [1, 3, 4, 5] {
            assert_eq!(f((7, 1), op, (3, 2)), f((3, 2), op, (7, 1)), "{} 前後對調一樣", OPS[usize::from(op)]);
        }
        for op in [2, 6] {
            assert_ne!(f((7, 1), op, (3, 2)), f((3, 2), op, (7, 1)), "{} 前後對調不一樣", OPS[usize::from(op)]);
        }
        // 亂想、改零件、互換都不會跑出範圍，同一個亂數種子想出一樣的
        let cols: Vec<u16> = (10..30).collect();
        let think = |seed| {
            let mut rng = Rng::new(seed);
            let mut v: Vec<Formula> = (0..300).map(|_| Formula::random(&mut rng, &cols)).collect();
            v.extend((0..300).map(|i| v[i].change(&mut rng, &cols)).collect::<Vec<_>>());
            v.extend((0..300).map(|i| v[i].cross(v[i + 300], &mut rng)).collect::<Vec<_>>());
            v
        };
        let v = think(1);
        assert!(v == think(1) && v != think(2));
        for f in &v {
            assert!(cols.contains(&f.a.0) && usize::from(f.a.1) < VIEWS.len() && usize::from(f.op) < OPS.len() && usize::from(f.cond) < CONDS.len());
            assert!(if f.op == 0 { f.b == (0, 0) } else { cols.contains(&f.b.0) && usize::from(f.b.1) < VIEWS.len() }, "{f:?}");
            assert_eq!(*f, f.tidy());
        }
        assert!(v.iter().any(|f| f.cond > 0) && v.iter().filter(|f| f.cond == 0).count() > v.len() / 2);
    }

    #[test]
    fn views_and_operations() {
        assert_eq!([0, 1, 2, 3, 4, 5].map(|v| see(v, -2.0, [0.5, -1.0])), [-2.0, 0.5, -1.0, 2.0, 0.0, -2.0]);
        assert_eq!([0, 1, 2, 3, 4, 5, 6].map(|op| join(op, 3.0, -2.0)), [3.0, 1.0, 5.0, -6.0, 3.0, -2.0, 0.0]);
        assert_eq!(join(6, 3.0, 0.5), 3.0, "後面那個高的時候才看前面的");
        let names: Vec<String> = ["營收", "基期"].map(String::from).to_vec();
        let f = Formula { a: (0, 0), op: 2, b: (1, 1), cond: 2 };
        assert_eq!(f.describe(&names), "營收 － 基期（比 4 週前）（只在大盤波動小的時候）");
        assert_eq!(Formula { op: 6, cond: 0, ..f }.describe(&names), "「基期（比 4 週前）」高的時候看「營收」");
    }

    #[test]
    fn equations_and_the_z_of_a_few_quarters() {
        // 2x + y = 5、x − y = 1；第三個未知數沒有資料 → 0
        let x = solve(vec![vec![2.0, 1.0, 0.0, 5.0], vec![1.0, -1.0, 0.0, 1.0], vec![0.0; 4]]);
        assert!((x[0] - 2.0).abs() < 1e-12 && (x[1] - 1.0).abs() < 1e-12 && x[2] == 0.0, "{x:?}");
        let z = |v: &[f64]| z_of(v.iter().copied());
        assert_eq!((z(&[1.0, 2.0, 3.0]), z(&[1.0; 9])), (0.0, 0.0), "不到四季、每季都一樣：不算");
        let few = [0.03, 0.05, 0.02, 0.06];
        // t = 0.04 ÷ (0.018257 ÷ 2) = 4.38；四季的 t 不能當成常態看
        assert!((z(&few) - 2.269).abs() < 0.001 && (z(&few.map(|v| -v)) + z(&few)).abs() < 1e-12, "{}", z(&few));
        let many: Vec<f64> = (0..400).map(|i| if i % 2 == 0 { 1.2 } else { -1.0 }).collect();
        let t = 0.1 / (1.1 * (400.0f64 / 399.0).sqrt() / 20.0);
        assert!((z(&many) - t).abs() < 0.01, "季數多的時候就是 t：{} {t}", z(&many));
    }
}

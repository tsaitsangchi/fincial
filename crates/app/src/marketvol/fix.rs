//! 在現在的做法上面加一個小修正：係數都往 0 縮，0 就是和現在一樣（docs/preregistration/market_intraday_vol.md）。

/// 要猜的是機會（0～1）還是寬度（波動，正的）
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    Chance,
    Width,
}

impl Kind {
    /// 一天的誤差：機會用差的平方，波動用對數差的平方
    pub fn error(self, said: f64, y: f64) -> f64 {
        match self {
            Kind::Chance => (said - y).powi(2),
            Kind::Width => (said.ln() - y.ln()).powi(2),
        }
    }

    /// 起點：機會用對數勝算，波動用對數
    fn start(self, old: f64) -> f64 {
        match self {
            Kind::Chance => {
                let p = old.clamp(1e-4, 1.0 - 1e-4);
                (p / (1.0 - p)).ln()
            }
            Kind::Width => old.ln(),
        }
    }

    fn end(self, z: f64) -> f64 {
        match self {
            Kind::Chance => 1.0 / (1.0 + (-z).exp()),
            Kind::Width => z.exp(),
        }
    }
}

/// 學到的修正：固定的一個、起點的係數、各線索的係數
#[derive(Debug, Clone)]
pub struct Fix {
    kind: Kind,
    /// 起點、各線索的平均和標準差
    scale: Vec<(f64, f64)>,
    pub coef: Vec<f64>,
}

impl Fix {
    /// `rows`：（現在的做法說的，線索，實際）；`strength`：往 0 縮的力道
    pub fn learn(kind: Kind, rows: &[(f64, &[f64], f64)], strength: f64) -> Self {
        let n = rows.len() as f64;
        let raw: Vec<Vec<f64>> = rows.iter().map(|(o, x, _)| std::iter::once(kind.start(*o)).chain(x.iter().copied()).collect()).collect();
        let k = raw[0].len();
        let scale: Vec<(f64, f64)> = (0..k)
            .map(|j| {
                let m = raw.iter().map(|r| r[j]).sum::<f64>() / n;
                let s = (raw.iter().map(|r| (r[j] - m).powi(2)).sum::<f64>() / n).sqrt();
                (m, if s > 1e-12 { s } else { 1.0 })
            })
            .collect();
        let x: Vec<Vec<f64>> = raw.iter().map(|r| std::iter::once(1.0).chain(r.iter().zip(&scale).map(|(v, (m, s))| (v - m) / s)).collect()).collect();
        // 波動的損失先除以現在做法誤差的變異數，力道的大小才和機會的差不多
        let noise = match kind {
            Kind::Chance => 1.0,
            Kind::Width => {
                let e: Vec<f64> = rows.iter().map(|(o, _, y)| y.ln() - o.ln()).collect();
                let m = e.iter().sum::<f64>() / n;
                (e.iter().map(|v| (v - m).powi(2)).sum::<f64>() / n).max(1e-12)
            }
        };
        let mut coef = vec![0.0; k + 1];
        for _ in 0..50 {
            let mut g: Vec<f64> = coef.iter().map(|c| strength * c).collect();
            let mut h = vec![vec![0.0; k + 1]; k + 1];
            for (r, (o, _, y)) in x.iter().zip(rows) {
                let z = kind.start(*o) + r.iter().zip(&coef).map(|(a, b)| a * b).sum::<f64>();
                let (e, w) = match kind {
                    Kind::Chance => {
                        let p = 1.0 / (1.0 + (-z).exp());
                        (p - y, p * (1.0 - p))
                    }
                    Kind::Width => ((z - y.ln()) / noise, 1.0 / noise),
                };
                for i in 0..=k {
                    g[i] += e * r[i];
                    for j in 0..=k {
                        h[i][j] += w * r[i] * r[j];
                    }
                }
            }
            for (i, row) in h.iter_mut().enumerate() {
                row[i] += strength;
            }
            let step = solve(h, g);
            coef.iter_mut().zip(&step).for_each(|(c, s)| *c -= s);
            if step.iter().all(|s| s.abs() < 1e-10) {
                break;
            }
        }
        Self { kind, scale, coef }
    }

    pub fn apply(&self, old: f64, x: &[f64]) -> f64 {
        let s = self.kind.start(old);
        let r = std::iter::once(s).chain(x.iter().copied());
        self.kind.end(s + self.coef[0] + r.zip(&self.scale).zip(&self.coef[1..]).map(|((v, (m, d)), c)| c * (v - m) / d).sum::<f64>())
    }
}

/// 解聯立方程式（對稱、正定）
fn solve(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Vec<f64> {
    let n = b.len();
    for i in 0..n {
        let p = (i..n).max_by(|x, y| a[*x][i].abs().total_cmp(&a[*y][i].abs())).unwrap_or(i);
        a.swap(i, p);
        b.swap(i, p);
        for r in i + 1..n {
            let k = a[r][i] / a[i][i];
            for c in i..n {
                let v = a[i][c];
                a[r][c] -= k * v;
            }
            b[r] -= k * b[i];
        }
    }
    for i in (0..n).rev() {
        b[i] = (b[i] - (i + 1..n).map(|c| a[i][c] * b[c]).sum::<f64>()) / a[i][i];
    }
    b
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(k: usize) -> f64 {
        let x = (k as f64 * 12.9898).sin() * 43758.5453;
        x - x.floor() - 0.5
    }

    #[test]
    fn useless_clues_change_nothing_and_useful_ones_help() {
        let x: Vec<[f64; 1]> = (0..2000).map(|k| [noise(k)]).collect();
        // 現在的做法永遠說 40%，其實看線索就知道一半
        let y: Vec<f64> = (0..2000).map(|k| f64::from(u8::from(noise(k) + 0.4 * noise(k + 7000) > 0.1))).collect();
        let rows: Vec<(f64, &[f64], f64)> = (0..2000).map(|k| (0.4, x[k].as_slice(), y[k])).collect();
        let f = Fix::learn(Kind::Chance, &rows, 3.0);
        let e = |g: &dyn Fn(usize) -> f64| (0..2000).map(|k| Kind::Chance.error(g(k), y[k])).sum::<f64>() / 2000.0;
        assert!(e(&|k| f.apply(0.4, &x[k])) < 0.5 * e(&|_| 0.4), "線索有用：誤差少一半以上");
        let hard = Fix::learn(Kind::Chance, &rows, 1e12);
        assert!((hard.apply(0.4, &[0.3]) - 0.4).abs() < 1e-6, "縮到底就是現在的做法");
    }

    #[test]
    fn width_learns_a_constant_factor() {
        let x: Vec<[f64; 1]> = (0..800).map(|k| [noise(k)]).collect();
        let rows: Vec<(f64, &[f64], f64)> = (0..800).map(|k| (0.1 + 0.1 * noise(k + 9).abs(), x[k].as_slice(), 1.5 * (0.1 + 0.1 * noise(k + 9).abs()) * (0.2 * noise(k + 99)).exp())).collect();
        let f = Fix::learn(Kind::Width, &rows, 1.0);
        assert!((f.apply(0.12, &[0.0]) / 0.18 - 1.0).abs() < 0.03, "{}", f.apply(0.12, &[0.0]));
    }
}

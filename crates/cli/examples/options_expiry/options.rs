//! 選擇權：到期時指數在每個履約價以上的機會（docs/preregistration/options_expiry.md，2026-12-24）。
//!
//! 市場價格本身就藏著一個機會分布（[`Smile`]）；核心 AI 學它平常偏在哪裡、歪多少（[`Tilt`]，只有 10 個數字）。

use std::collections::BTreeMap;

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------- 常態分布

pub fn phi(x: f64) -> f64 {
    (-0.5 * x * x).exp() / (2.0 * std::f64::consts::PI).sqrt()
}

/// 標準常態小於 `x` 的機率（Hart 1968 的有理式，誤差約 1e-15）
pub fn cdf(x: f64) -> f64 {
    let a = x.abs();
    let p = if a > 37.0 {
        0.0
    } else if a < 7.071_067_811_865_475 {
        let up = [3.526_249_659_989_11e-2, 0.700_383_064_443_688, 6.373_962_203_531_65, 33.912_866_078_383, 112.079_291_497_871, 221.213_596_169_931, 220.206_867_912_376];
        let dn = [8.838_834_764_831_84e-2, 1.755_667_163_182_64, 16.064_177_579_207, 86.780_732_202_946_1, 296.564_248_779_674, 637.333_633_378_831, 793.826_512_519_948, 440.413_735_824_752];
        let f = |c: &[f64]| c.iter().fold(0.0, |s, v| s * a + v);
        (-0.5 * a * a).exp() * f(&up) / f(&dn)
    } else {
        phi(a) / (a + 1.0 / (a + 2.0 / (a + 3.0 / (a + 4.0 / (a + 0.65)))))
    };
    if x > 0.0 { 1.0 - p } else { p }
}

/// 反過來：機率 → 標準常態的位置
pub fn inv(p: f64) -> f64 {
    let p = p.clamp(1e-12, 1.0 - 1e-12);
    let (mut a, mut b) = (-8.0, 8.0);
    for _ in 0..60 {
        let m = 0.5 * (a + b);
        if cdf(m) < p { a = m } else { b = m }
    }
    0.5 * (a + b)
}

// ---------------------------------------------------------------- 期交所的檔案

/// 一個契約一天的行情（一般交易時段）
#[derive(Debug, Clone, PartialEq)]
pub struct Quote {
    pub date: NaiveDate,
    /// 到期年月（週別），例如 202612、202612W1
    pub month: String,
    pub strike: f64,
    pub call: bool,
    pub close: Option<f64>,
    pub settle: Option<f64>,
    pub volume: f64,
    /// 到期日（新的檔案才有）
    pub expiry: Option<NaiveDate>,
}

fn text(b: &[u8]) -> &str {
    std::str::from_utf8(b).map_or("", |s| s.trim().trim_matches('"').trim())
}

/// 讀期交所「選擇權每日交易行情」的 CSV（Big5；要用的欄位都是英數字，直接照位元組讀），只留 `code`（TXO）、一般交易時段
pub fn parse(csv: &[u8], code: &str) -> Vec<Quote> {
    const BUY: [u8; 2] = [0xB6, 0x52];
    const AFTER: [u8; 2] = [0xBD, 0x4C];
    let num = |b: &[u8]| text(b).replace(',', "").parse::<f64>().ok();
    csv.split(|b| *b == b'\n')
        .filter_map(|l| {
            let c: Vec<&[u8]> = l.split(|b| *b == b',').collect();
            if c.len() < 12 || text(c[1]) != code || c.get(17).is_some_and(|s| s.windows(2).any(|w| w == AFTER)) {
                return None;
            }
            let mut p = text(c[0]).split('/').map(str::parse::<u32>);
            let date = NaiveDate::from_ymd_opt(i32::try_from(p.next()?.ok()?).ok()?, p.next()?.ok()?, p.next()?.ok()?)?;
            Some(Quote {
                date,
                month: text(c[2]).into(),
                strike: num(c[3])?,
                call: c[4].windows(2).any(|w| w == BUY),
                close: num(c[8]).filter(|x| *x > 0.0),
                settle: num(c[10]).filter(|x| *x > 0.0),
                volume: num(c[9]).unwrap_or(0.0),
                expiry: c.get(20).and_then(|x| NaiveDate::parse_from_str(text(x), "%Y%m%d").ok()),
            })
        })
        .collect()
}

/// 同一天、同一個到期日：履約價 →（買權、賣權的價錢，成交量）
type Pairs = BTreeMap<i64, [Option<(f64, f64)>; 2]>;

fn pairs<'a>(q: impl Iterator<Item = &'a Quote>, price: impl Fn(&Quote) -> Option<f64>) -> Pairs {
    let mut m = Pairs::new();
    for x in q {
        if let Some(p) = price(x) {
            m.entry((x.strike * 100.0).round() as i64).or_default()[usize::from(!x.call)] = Some((p, x.volume));
        }
    }
    m
}

fn median(mut v: Vec<f64>) -> Option<f64> {
    if v.is_empty() {
        return None;
    }
    v.sort_by(f64::total_cmp);
    let n = v.len();
    Some(if n % 2 == 1 { v[n / 2] } else { 0.5 * (v[n / 2 - 1] + v[n / 2]) })
}

/// 到期日最後的價錢算回結算的指數：最多人交易的五個履約價，履約價＋買權−賣權的中位數
pub fn settled(q: &[&Quote]) -> Option<f64> {
    let p = pairs(q.iter().copied(), |x| x.close);
    let mut v: Vec<(f64, f64)> = p.iter().filter_map(|(k, x)| Some((x[0]?.1.min(x[1]?.1), *k as f64 / 100.0 + x[0]?.0 - x[1]?.0))).filter(|x| x.0 > 0.0).collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0));
    v.truncate(5);
    if v.len() < 3 { None } else { median(v.into_iter().map(|x| x.1).collect()) }
}

// ---------------------------------------------------------------- 價格裡藏的機會

/// 一個到期日、一天的價格藏的機會分布：價外選擇權的波動配一條二次曲線
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Smile {
    /// 價格認為到期時的指數（買權、賣權算回來的）
    pub forward: f64,
    /// 到期前總共的波動：現價附近的（a）、斜的（b）、彎的（c）；x＝ln(履約價 ÷ forward) ÷ a
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

/// 曲線兩邊到哪裡為止（再出去就平的）
const LOW: f64 = -3.5;
const HIGH: f64 = 3.0;

/// 買權（call）或賣權的價錢 ÷ forward；`k`＝ln(履約價 ÷ forward)、`w`＝到期前總共的波動
fn price(call: bool, k: f64, w: f64) -> f64 {
    let d1 = -k / w + 0.5 * w;
    let c = cdf(d1) - k.exp() * cdf(d1 - w);
    if call { c } else { c - 1.0 + k.exp() }
}

fn width(call: bool, k: f64, p: f64) -> Option<f64> {
    let (mut a, mut b) = (1e-4, 2.0);
    if p <= price(call, k, a) || p >= price(call, k, b) {
        return None;
    }
    for _ in 0..60 {
        let m = 0.5 * (a + b);
        if price(call, k, m) < p { a = m } else { b = m }
    }
    Some(0.5 * (a + b))
}

impl Smile {
    /// 一天、一個到期日的全部契約（用結算價）；資料太少是 None
    pub fn fit(q: &[&Quote]) -> Option<Self> {
        let p = pairs(q.iter().copied(), |x| x.settle);
        // 買權和賣權最接近的三個履約價 → forward
        let mut near: Vec<(f64, f64)> = p.iter().filter_map(|(k, x)| Some((x[0]?.0 - x[1]?.0, *k as f64 / 100.0))).map(|(d, k)| (d.abs(), k + d)).collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        near.truncate(3);
        if near.len() < 3 {
            return None;
        }
        let f = near.iter().map(|x| x.1).sum::<f64>() / 3.0;
        // 價外那一邊（便宜的）每個履約價的波動
        let mut pts: Vec<(f64, f64, f64)> = Vec::new();
        for (k, x) in &p {
            let k = (*k as f64 / 100.0 / f).ln();
            let call = k >= 0.0;
            let Some((v, vol)) = x[usize::from(!call)] else { continue };
            if v < 0.3 {
                continue;
            }
            if let Some(w) = width(call, k, v / f) {
                pts.push((k, w, if vol > 0.0 { 1.0 } else { 0.3 }));
            }
        }
        pts.sort_by(|a, b| a.0.abs().total_cmp(&b.0.abs()));
        let at = median(pts.iter().take(4).map(|x| x.1).collect())?;
        let use_: Vec<(f64, f64, f64)> = pts.into_iter().map(|(k, w, g)| (k / at, w, g * phi(k / at).max(0.02))).filter(|x| (LOW..=HIGH).contains(&x.0)).collect();
        if use_.len() < 5 || use_.iter().filter(|x| x.0 < 0.0).count() < 2 || use_.iter().filter(|x| x.0 > 0.0).count() < 2 {
            return None;
        }
        // 加權最小平方：w = a + b x + c x²
        let mut m = [[0.0f64; 4]; 3];
        for (x, w, g) in &use_ {
            let r = [1.0, *x, x * x];
            for i in 0..3 {
                for j in 0..3 {
                    m[i][j] += g * r[i] * r[j];
                }
                m[i][3] += g * r[i] * w;
            }
        }
        for i in 0..3 {
            let p = (i..3).max_by(|a, b| m[*a][i].abs().total_cmp(&m[*b][i].abs()))?;
            m.swap(i, p);
            if m[i][i].abs() < 1e-12 {
                return None;
            }
            for r in 0..3 {
                if r != i {
                    let k = m[r][i] / m[i][i];
                    for c in i..4 {
                        m[r][c] -= k * m[i][c];
                    }
                }
            }
        }
        let [a, b, c] = [m[0][3] / m[0][0], m[1][3] / m[1][1], m[2][3] / m[2][2]];
        (a > 1e-4 && a.is_finite()).then_some(Self { forward: f, a, b, c })
    }

    /// 這個履約價的波動、和它對 ln(履約價) 的斜率
    fn at(&self, k: f64) -> (f64, f64) {
        let x = k / self.a;
        let y = x.clamp(LOW, HIGH);
        let w = self.a + self.b * y + self.c * y * y;
        if w <= 0.2 * self.a {
            return (0.2 * self.a, 0.0);
        }
        (w, if x == y { (self.b + 2.0 * self.c * y) / self.a } else { 0.0 })
    }

    /// 價格認為到期時指數在 `strike` 以上的機會
    pub fn above(&self, strike: f64) -> f64 {
        let k = (strike / self.forward).ln();
        let (w, s) = self.at(k);
        let d2 = -k / w - 0.5 * w;
        (cdf(d2) - phi(d2) * s).clamp(1e-4, 1.0 - 1e-4)
    }

    /// 把機會換成標準常態的位置（指數越高越大）；價格是對的話，到期時的位置就是標準常態
    pub fn place(&self, level: f64) -> f64 {
        -inv(self.above(level))
    }

    /// 反過來：這個位置是多少點
    pub fn level(&self, u: f64) -> f64 {
        let (mut lo, mut hi) = (self.forward * (-5.0 * self.a).exp(), self.forward * (5.0 * self.a).exp());
        for _ in 0..60 {
            let m = 0.5 * (lo + hi);
            if self.place(m) < u { lo = m } else { hi = m }
        }
        0.5 * (lo + hi)
    }

    /// 曲線算的價錢
    pub fn price(&self, call: bool, strike: f64) -> f64 {
        let k = (strike / self.forward).ln();
        price(call, k, self.at(k).0) * self.forward
    }
}

// ---------------------------------------------------------------- 核心 AI

/// 兩個機會的對數勝算各半
pub fn half(a: f64, b: f64) -> f64 {
    let g = |p: f64| { let p = p.clamp(0.002, 0.998); (p / (1.0 - p)).ln() };
    1.0 / (1.0 + (-0.5 * (g(a) + g(b))).exp())
}

/// 看的四個數字：市場的波動比實際的高多少、離到期幾天、離一年高點多遠、曲線有多斜
pub const N: usize = 4;

/// 學「市場價格平常偏在哪裡、歪多少」：位置 m、寬度 s，各是「固定的一個＋4 個數字」
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tilt {
    pub mean: [f64; N],
    pub sd: [f64; N],
    pub shift: [f64; N + 1],
    pub scale: [f64; N + 1],
    pub trained_through: String,
    pub expiries: usize,
}

/// 考試的九格
pub const GRID: [f64; 9] = [-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0];

/// 一天、一個到期日的一筆
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Case {
    pub date: NaiveDate,
    pub expiry: NaiveDate,
    /// 還有幾個交易日
    pub days: usize,
    pub x: [f64; N],
    /// 到期時落在哪裡（[`Smile::place`]）
    pub u: f64,
    /// 照過去的經驗，九格各自以上的機會
    pub past: [f64; 9],
    /// 九格的買權、賣權：付的錢、到期拿回的錢（÷ forward）
    pub pay: [[f64; 4]; 9],
}

impl Tilt {
    fn ms(&self, x: &[f64; N]) -> (f64, f64) {
        let mut m = self.shift[0];
        let mut s = self.scale[0];
        for i in 0..N {
            let z = ((x[i] - self.mean[i]) / self.sd[i]).clamp(-3.0, 3.0);
            m += self.shift[i + 1] * z;
            s += self.scale[i + 1] * z;
        }
        (m, s.exp())
    }

    /// 到期時在位置 `u` 以上的機會
    pub fn above(&self, x: &[f64; N], u: f64) -> f64 {
        let (m, s) = self.ms(x);
        cdf((m - u) / s)
    }

    /// 每個到期日的重量一樣；不固定的數字往 0 縮 `shrink`
    pub fn learn(cases: &[Case], shrink: f64) -> Self {
        let mut n: BTreeMap<NaiveDate, f64> = BTreeMap::new();
        cases.iter().for_each(|c| *n.entry(c.expiry).or_default() += 1.0);
        let total = n.len().max(1) as f64;
        let w: Vec<f64> = cases.iter().map(|c| 1.0 / n[&c.expiry] / total).collect();
        let mut t = Self { mean: [0.0; N], sd: [1.0; N], shift: [0.0; N + 1], scale: [0.0; N + 1], trained_through: cases.iter().map(|c| c.expiry).max().map_or(String::new(), |d| d.to_string()), expiries: n.len() };
        for i in 0..N {
            t.mean[i] = cases.iter().zip(&w).map(|(c, w)| c.x[i] * w).sum();
            t.sd[i] = cases.iter().zip(&w).map(|(c, w)| (c.x[i] - t.mean[i]).powi(2) * w).sum::<f64>().sqrt().max(1e-9);
        }
        let (mut v1, mut v2) = ([0.0f64; 2 * (N + 1)], [0.0f64; 2 * (N + 1)]);
        for step in 1..=600 {
            let mut g = [0.0f64; 2 * (N + 1)];
            for (c, w) in cases.iter().zip(&w) {
                let (m, s) = t.ms(&c.x);
                let (mut dm, mut ds) = (0.0, 0.0);
                for u in GRID {
                    let z = (m - u) / s;
                    let p = cdf(z).clamp(1e-9, 1.0 - 1e-9);
                    let d = (p - f64::from(u8::from(c.u > u))) / (p * (1.0 - p)) * phi(z);
                    dm += d / s;
                    ds -= d * z;
                }
                for i in 0..=N {
                    let z = if i == 0 { 1.0 } else { ((c.x[i - 1] - t.mean[i - 1]) / t.sd[i - 1]).clamp(-3.0, 3.0) };
                    g[i] += w * dm / 9.0 * z;
                    g[N + 1 + i] += w * ds / 9.0 * z;
                }
            }
            for i in 0..2 * (N + 1) {
                let th = if i <= N { &mut t.shift[i] } else { &mut t.scale[i - N - 1] };
                if i != 0 && i != N + 1 {
                    g[i] += 2.0 * shrink * *th;
                }
                v1[i] = 0.9 * v1[i] + 0.1 * g[i];
                v2[i] = 0.999 * v2[i] + 0.001 * g[i] * g[i];
                let k = f64::from(step);
                *th -= 0.01 * (v1[i] / (1.0 - 0.9f64.powf(k))) / ((v2[i] / (1.0 - 0.999f64.powf(k))).sqrt() + 1e-9);
            }
        }
        t
    }
}

/// 每天的波動：最近 5、20、60 天平均的變異數，再取平均開根號（一個交易日）
pub fn swing(ret: &[f64]) -> Option<f64> {
    let v = |n: usize| (ret.len() >= n).then(|| ret[ret.len() - n..].iter().map(|r| r * r).sum::<f64>() / n as f64);
    Some(((v(5)? + v(20)? + v(60)?) / 3.0).sqrt()).filter(|x| *x > 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quote(date: &str, k: f64, call: bool, p: f64) -> Quote {
        Quote { date: date.parse().unwrap(), month: "202612".into(), strike: k, call, close: Some(p), settle: Some(p), volume: 10.0, expiry: None }
    }

    #[test]
    fn normal_table() {
        assert!((cdf(0.0) - 0.5).abs() < 1e-12 && (cdf(1.0) - 0.841_344_746_068_543).abs() < 1e-12 && (cdf(-2.0) - 0.022_750_131_948_179).abs() < 1e-12);
        for x in [-3.0, -0.7, 0.0, 1.3] {
            assert!((inv(cdf(x)) - x).abs() < 1e-9);
        }
    }

    #[test]
    fn a_flat_curve_gives_back_the_same_width_and_chances() {
        // 沒有斜、沒有彎的價格：算回來的波動、機會要和公式一樣
        let (f, w) = (20_000.0, 0.03);
        let q: Vec<Quote> = (0..21).flat_map(|i| [true, false].map(|c| { let k = 18_000.0 + 200.0 * f64::from(i); quote("2026-12-01", k, c, price(c, (k / f).ln(), w) * f) })).collect();
        let s = Smile::fit(&q.iter().collect::<Vec<_>>()).unwrap();
        assert!((s.forward - f).abs() < 1.0 && (s.a - w).abs() < 1e-4 && s.b.abs() < 1e-3, "{s:?}");
        let k = 20_600.0f64;
        assert!((s.above(k) - cdf(-(k / f).ln() / w - 0.5 * w)).abs() < 2e-3);
        assert!((s.place(s.level(0.8)) - 0.8).abs() < 1e-6);
        assert!(s.above(19_000.0) > s.above(20_000.0) && s.above(20_000.0) > s.above(21_000.0));
    }

    #[test]
    fn reads_the_official_file_and_the_settled_level() {
        let mut csv = b"2024/10/16,TXO,202410  ,23100.0000,\xB6\x52\xC5\x76,1,1,1,0.1,55982,0,8113,-,0.1,1,1,,\xA4\x40\xAF\xEB,-,-,\n".to_vec();
        csv.extend(b"2024/10/16,TXO,202410  ,23100.0000,\xBD\xE6\xC5\x76,1,1,1,113,51450,0,4071,112,114,1,1,,\xA4\x40\xAF\xEB,-,-,\n");
        csv.extend(b"2024/10/16,TXO,202410  ,23100.0000,\xBD\xE6\xC5\x76,1,1,1,240,19547,-,-,236,255,1,1,,\xBD\x4C\xAB\xE1,-,-,\n");
        csv.extend(b"2024/10/16,CDO,202410  ,800.0000,\xBD\xE6\xC5\x76,1,1,1,240,19547,-,-,236,255,1,1,,\xA4\x40\xAF\xEB,-,-,\n");
        let q = parse(&csv, "TXO");
        assert_eq!((q.len(), q[0].call, q[1].call, q[1].close, q[1].month.as_str()), (2, true, false, Some(113.0), "202410"));
        let v: Vec<Quote> = [23_000.0, 23_100.0, 23_200.0].iter().flat_map(|k| [quote("2024-10-16", *k, true, (22_987.0 - k).max(0.1)), quote("2024-10-16", *k, false, (k - 22_987.0f64).max(0.1))]).collect();
        assert!((settled(&v.iter().collect::<Vec<_>>()).unwrap() - 22_987.0).abs() < 1.0);
    }

    #[test]
    fn learns_a_known_tilt() {
        // 做一批「真的比價格窄兩成、高 0.2」的例子，學回來要差不多
        let mut r = fincial_nn::Rng::new(7);
        let day: NaiveDate = "2020-01-01".parse().unwrap();
        let cases: Vec<Case> = (0..3000).map(|i| Case { date: day, expiry: day + chrono::Days::new(i), days: 5, x: [r.normal(), r.normal(), r.normal(), r.normal()], u: 0.2 + 0.8 * r.normal(), past: [0.5; 9], pay: [[0.0; 4]; 9] }).collect();
        let t = Tilt::learn(&cases, 0.001);
        assert!((t.shift[0] - 0.2).abs() < 0.05 && (t.scale[0].exp() - 0.8).abs() < 0.05, "{t:?}");
        assert!(t.above(&[0.0; 4], -1.0) > t.above(&[0.0; 4], 0.0));
    }
}

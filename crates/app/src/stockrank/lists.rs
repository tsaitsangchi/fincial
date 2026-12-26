//! 每天的名單（看好 10 檔、不看好 10 檔）和現行名單比，以及新的機會準不準（事先設定的門檻都在這裡）。

use chrono::{Datelike, NaiveDate};
use serde::Serialize;

use crate::stockdir_ai::{boot_p, monthly, t_stat, Iso};

/// 一張名單幾檔、一天至少幾檔才算
pub const N: usize = 10;
pub const MIN_STOCKS: usize = 50;
pub const BOOT: usize = 5000;
pub const SEED: u64 = 20_261_222;
/// 漲跌超過多少算大
pub const BIG: f64 = 0.05;

/// 一檔股票的一天：新的分數、現行的原始比例、結果（一般的漲跌幅；沒有是 NaN）
#[derive(Debug, Clone)]
pub struct Item {
    pub sid: String,
    pub new: f64,
    pub old: f64,
    pub m: f64,
    pub ret: f64,
    /// 隔天開盤買、20 天後開盤賣
    pub open: f64,
}

pub struct Day {
    pub date: NaiveDate,
    pub items: Vec<Item>,
}

/// 一張名單的結果
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct Side {
    /// 上漲的比例、平均漲跌幅、漲（跌）超過 5% 的比例
    pub up: f64,
    pub ret: f64,
    pub rise5: f64,
    pub fall5: f64,
    /// 平均 m
    pub m: f64,
    /// 隔天開盤進場的上漲比例、平均漲跌幅
    pub open_up: f64,
    pub open_ret: f64,
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.filter(|x| x.is_finite()).fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    if n > 0.0 { s / n } else { f64::NAN }
}

fn yes(v: f64, hit: bool) -> f64 {
    if v.is_finite() { f64::from(u8::from(hit)) } else { f64::NAN }
}

impl Side {
    pub fn of<'a>(items: impl Iterator<Item = &'a Item> + Clone) -> Self {
        let f = |g: fn(&Item) -> f64| mean(items.clone().map(g));
        Self {
            up: f(|i| yes(i.ret, i.ret > 0.0)),
            ret: f(|i| i.ret),
            rise5: f(|i| yes(i.ret, i.ret > BIG)),
            fall5: f(|i| yes(i.ret, i.ret < -BIG)),
            m: f(|i| i.m),
            open_up: f(|i| yes(i.open, i.open > 0.0)),
            open_ret: f(|i| i.open),
        }
    }
}

/// 分數最高（`high`）或最低的 [`N`] 檔；一樣高時照股票代號排
pub fn pick(items: &[Item], key: fn(&Item) -> f64, high: bool) -> Vec<&Item> {
    let mut v: Vec<&Item> = items.iter().collect();
    v.sort_by(|a, b| if high { key(b).total_cmp(&key(a)) } else { key(a).total_cmp(&key(b)) }.then_with(|| a.sid.cmp(&b.sid)));
    v.truncate(N);
    v
}

/// 一天的四張名單
#[derive(Debug, Clone, Serialize)]
pub struct Compared {
    pub date: NaiveDate,
    pub n: usize,
    pub all: Side,
    pub new_top: Side,
    pub old_top: Side,
    pub new_bot: Side,
    pub old_bot: Side,
    /// 新舊看好、不看好名單有幾檔一樣
    pub same_top: usize,
    pub same_bot: usize,
}

impl Compared {
    /// 結果已知、兩種做法都有分數的股票不到 [`MIN_STOCKS`] 檔是 None
    pub fn of(day: &Day) -> Option<Self> {
        let items: Vec<Item> = day.items.iter().filter(|i| i.new.is_finite() && i.old.is_finite() && i.ret.is_finite()).cloned().collect();
        if items.len() < MIN_STOCKS {
            return None;
        }
        let (nt, ot) = (pick(&items, |i| i.new, true), pick(&items, |i| i.old, true));
        let (nb, ob) = (pick(&items, |i| i.new, false), pick(&items, |i| i.old, false));
        let same = |a: &[&Item], b: &[&Item]| a.iter().filter(|x| b.iter().any(|y| y.sid == x.sid)).count();
        Some(Self {
            date: day.date,
            n: items.len(),
            all: Side::of(items.iter()),
            new_top: Side::of(nt.iter().copied()),
            old_top: Side::of(ot.iter().copied()),
            new_bot: Side::of(nb.iter().copied()),
            old_bot: Side::of(ob.iter().copied()),
            same_top: same(&nt, &ot),
            same_bot: same(&nb, &ob),
        })
    }

    /// 看好的進步、不看好的進步、進步（兩個的平均）
    pub fn gain_top(&self) -> f64 {
        self.new_top.up - self.old_top.up
    }
    pub fn gain_bot(&self) -> f64 {
        self.old_bot.up - self.new_bot.up
    }
    pub fn gain(&self) -> f64 {
        (self.gain_top() + self.gain_bot()) / 2.0
    }
    /// 看好 − 不看好的平均漲跌幅：新的比現行的多多少
    pub fn spread_gain(&self) -> f64 {
        (self.new_top.ret - self.new_bot.ret) - (self.old_top.ret - self.old_bot.ret)
    }
}

/// 每一季的平均（照日期排）
pub fn quarterly(days: &[Compared], v: impl Fn(&Compared) -> f64) -> Vec<f64> {
    let mut out: Vec<((i32, u32), f64, f64)> = Vec::new();
    for d in days {
        let q = (d.date.year(), d.date.month0() / 3);
        match out.last_mut() {
            Some(l) if l.0 == q => {
                l.1 += v(d);
                l.2 += 1.0;
            }
            _ => out.push((q, v(d), 1.0)),
        }
    }
    out.into_iter().map(|(_, s, n)| s / n).collect()
}

/// 名單的五個條件（docs/preregistration/stock_rank_ai_core.md）
#[derive(Debug, Clone, Serialize)]
pub struct ListGates {
    pub days: usize,
    pub quarters: usize,
    /// 進步：每一天的平均、每一季平均的平均、t
    pub gain: f64,
    pub gain_quarterly: f64,
    pub t: f64,
    pub gain_top: f64,
    pub gain_bot: f64,
    /// 2021 年起
    pub gain_2021: f64,
    pub p_2021: f64,
    /// 看好名單平均 m ÷ 當天平均 m（新的、現行的）
    pub m_ratio: f64,
    pub m_ratio_old: f64,
    /// 看好 − 不看好的平均漲跌幅比現行的多多少、t
    pub spread_gain: f64,
    pub spread_t: f64,
    pub passed: [bool; 5],
    pub all_passed: bool,
}

pub fn list_gates(days: &[Compared]) -> ListGates {
    let q = quarterly(days, Compared::gain);
    let recent: Vec<Compared> = days.iter().filter(|d| d.date.year() >= 2021).cloned().collect();
    let (gain_quarterly, t) = (mean(q.iter().copied()), t_stat(&q));
    let (gain_top, gain_bot) = (mean(days.iter().map(Compared::gain_top)), mean(days.iter().map(Compared::gain_bot)));
    let p_2021 = boot_p(&quarterly(&recent, Compared::gain), BOOT, SEED);
    let m_ratio = mean(days.iter().map(|d| d.new_top.m / d.all.m));
    let spread_t = t_stat(&quarterly(days, Compared::spread_gain));
    let passed = [gain_quarterly > 0.0 && t >= 2.0, gain_top >= 0.0 && gain_bot >= 0.0, p_2021 >= 0.8, m_ratio >= 2.0 / 3.0, spread_t > -1.0];
    ListGates {
        days: days.len(),
        quarters: q.len(),
        gain: mean(days.iter().map(Compared::gain)),
        gain_quarterly,
        t,
        gain_top,
        gain_bot,
        gain_2021: mean(recent.iter().map(Compared::gain)),
        p_2021,
        m_ratio,
        m_ratio_old: mean(days.iter().map(|d| d.old_top.m / d.all.m)),
        spread_gain: mean(days.iter().map(Compared::spread_gain)),
        spread_t,
        passed,
        all_passed: passed.iter().all(|p| *p),
    }
}

/// 邏輯迴歸（牛頓法）：y ~ x（`x` 自己帶常數項）
pub fn fit_logit<const P: usize>(x: &[[f64; P]], y: &[f64]) -> [f64; P] {
    let mut b = [0.0; P];
    for _ in 0..50 {
        let (mut h, mut g) = ([[0.0; P]; P], [0.0; P]);
        for (r, t) in x.iter().zip(y) {
            let p = sigmoid(r.iter().zip(&b).map(|(a, c)| a * c).sum());
            for i in 0..P {
                g[i] += (t - p) * r[i];
                for j in 0..P {
                    h[i][j] += p * (1.0 - p) * r[i] * r[j];
                }
            }
        }
        let step = solve(h, g);
        for i in 0..P {
            b[i] += step[i];
        }
        if step.iter().all(|s| s.abs() < 1e-10) {
            break;
        }
    }
    b
}

/// 高斯消去（挑最大的當主元）；沒有變化的方向給 0
fn solve<const P: usize>(mut a: [[f64; P]; P], mut b: [f64; P]) -> [f64; P] {
    for c in 0..P {
        let p = (c..P).max_by(|&i, &j| a[i][c].abs().total_cmp(&a[j][c].abs())).expect("有");
        a.swap(c, p);
        b.swap(c, p);
        if a[c][c].abs() < 1e-12 {
            continue;
        }
        for r in 0..P {
            if r != c {
                let f = a[r][c] / a[c][c];
                for k in c..P {
                    a[r][k] -= f * a[c][k];
                }
                b[r] -= f * b[c];
            }
        }
    }
    std::array::from_fn(|i| if a[i][i].abs() < 1e-12 { 0.0 } else { b[i] / a[i][i] })
}

pub fn sigmoid(v: f64) -> f64 {
    1.0 / (1.0 + (-v).exp())
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(0.01, 0.99);
    (p / (1.0 - p)).ln()
}

/// 機會的三個條件：2016–2020 年估、2021 年起看
#[derive(Debug, Clone, Serialize)]
pub struct ChanceGates {
    /// a、b、c
    pub coef: [f64; 3],
    pub base: f64,
    pub n: usize,
    /// 每組：平均機會、實際上漲的比例、個數
    pub bins: Vec<[f64; 3]>,
    pub worst_gap: f64,
    pub brier_new: f64,
    pub brier_old: f64,
    pub brier_base: f64,
    pub p_vs_base: f64,
    pub p_vs_old: f64,
    pub passed: [bool; 3],
    pub all_passed: bool,
}

pub fn chance_gates(days: &[Day]) -> ChanceGates {
    // （日期, 現行原始比例, 當天標準化的新分數, 有沒有上漲）
    let known: Vec<(NaiveDate, Vec<&Item>)> = days
        .iter()
        .map(|d| (d.date, d.items.iter().filter(|i| i.new.is_finite() && i.old.is_finite() && i.ret.is_finite()).collect::<Vec<_>>()))
        .filter(|d| d.1.len() >= MIN_STOCKS)
        .collect();
    let up = |i: &Item| f64::from(u8::from(i.ret > 0.0));
    let early = |d: &NaiveDate| d.year() <= 2020;
    let (rx, ry): (Vec<f64>, Vec<f64>) = known.iter().filter(|d| early(&d.0)).flat_map(|d| d.1.iter().map(|i| (i.old, up(i)))).unzip();
    let iso = Iso::fit(&rx, &ry);
    let base = mean(ry.iter().copied());
    let (mut x, mut y, mut old, mut date) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for (d, items) in &known {
        let p: Vec<f64> = items.iter().map(|i| iso.predict(i.old)).collect();
        let level = mean(p.iter().map(|&p| logit(p)));
        let (m, n) = (mean(items.iter().map(|i| i.new)), items.len() as f64);
        let sd = (items.iter().map(|i| (i.new - m).powi(2)).sum::<f64>() / n).sqrt();
        for (i, p) in items.iter().zip(p) {
            x.push([1.0, level, if sd > 1e-9 { (i.new - m) / sd } else { 0.0 }]);
            y.push(up(i));
            old.push(p);
            date.push(*d);
        }
    }
    let cut = date.partition_point(early);
    let coef = fit_logit(&x[..cut], &y[..cut]);
    let new: Vec<f64> = x[cut..].iter().map(|r| sigmoid(r.iter().zip(&coef).map(|(a, b)| a * b).sum())).collect();
    let (y, old, date) = (&y[cut..], &old[cut..], &date[cut..]);
    let mut order: Vec<usize> = (0..new.len()).collect();
    order.sort_by(|&a, &b| new[a].total_cmp(&new[b]));
    let bins: Vec<[f64; 3]> = (0..5)
        .map(|k| &order[order.len() * k / 5..order.len() * (k + 1) / 5])
        .map(|g| [mean(g.iter().map(|&i| new[i])), mean(g.iter().map(|&i| y[i])), g.len() as f64])
        .collect();
    let worst_gap = bins.iter().map(|b| (b[0] - b[1]).abs()).fold(0.0, f64::max);
    let sq = |p: &dyn Fn(usize) -> f64| -> Vec<f64> { (0..y.len()).map(|i| (p(i) - y[i]).powi(2)).collect() };
    let (sn, so, sb) = (sq(&|i| new[i]), sq(&|i| old[i]), sq(&|_| base));
    let better = |a: &[f64], b: &[f64]| boot_p(&monthly(date, &b.iter().zip(a).map(|(b, a)| b - a).collect::<Vec<_>>()), BOOT, SEED);
    let (p_vs_base, p_vs_old) = (better(&sn, &sb), better(&sn, &so));
    let passed = [worst_gap <= 0.05, p_vs_base >= 0.8, p_vs_old >= 0.8];
    ChanceGates {
        coef,
        base,
        n: y.len(),
        bins,
        worst_gap,
        brier_new: mean(sn.iter().copied()),
        brier_old: mean(so.iter().copied()),
        brier_base: mean(sb.iter().copied()),
        p_vs_base,
        p_vs_old,
        passed,
        all_passed: passed.iter().all(|p| *p),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_nn::Rng;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    fn item(k: usize, new: f64, old: f64, ret: f64) -> Item {
        Item { sid: format!("{k:04}"), new, old, m: 0.1 + k as f64 / 1000.0, ret, open: ret }
    }

    /// 60 檔：新的分數剛好等於代號，現行的分數全部一樣（照代號排）
    #[test]
    fn a_day_by_hand() {
        // 代號 50–59 漲、其他跌；但 0–4 也漲
        let up = |k: usize| !(5..50).contains(&k);
        let items: Vec<Item> = (0..60).map(|k| item(k, k as f64, 0.5, if up(k) { 0.10 } else { -0.02 })).collect();
        let c = Compared::of(&Day { date: d("2021-03-01"), items: items.clone() }).unwrap();
        // 新的看好 = 50–59（全漲）；現行的看好、不看好都是 0–9（一樣高照代號排；5 檔漲）；新的不看好 = 0–9
        assert_eq!((c.new_top.up, c.old_top.up, c.new_bot.up, c.old_bot.up, c.all.up), (1.0, 0.5, 0.5, 0.5, 0.25));
        assert_eq!((c.gain_top(), c.gain_bot(), c.gain()), (0.5, 0.0, 0.25));
        assert_eq!((c.same_top, c.same_bot), (0, 10));
        assert!((c.new_top.ret - 0.10).abs() < 1e-12 && (c.old_top.ret - 0.04).abs() < 1e-12);
        assert!((c.spread_gain() - ((0.10 - 0.04) - 0.0)).abs() < 1e-12);
        assert_eq!((c.new_top.rise5, c.new_bot.fall5), (1.0, 0.0));
        assert!((c.new_top.m - 0.1545).abs() < 1e-9);
        // 沒有結果、沒有現行分數的不算；不到 50 檔不算那天
        let mut few = items.clone();
        for i in &mut few[..11] {
            i.old = f64::NAN;
        }
        assert!(Compared::of(&Day { date: d("2021-03-01"), items: few }).is_none());
    }

    fn days(gain: f64, seed: u64) -> Vec<Day> {
        // 新的分數真的有用（gain）、現行的沒用；每天有共同的漲跌
        let mut r = Rng::new(seed);
        let start = d("2016-01-04");
        (0..540)
            .map(|k| {
                let common = 0.03 * r.normal();
                let items = (0..100)
                    .map(|i| {
                        let (new, old) = (r.normal(), 0.5 + 0.05 * r.normal());
                        item(i, new, old, common + gain * new + 0.08 * r.normal())
                    })
                    .collect();
                Day { date: start + chrono::Duration::days(k * 7), items }
            })
            .collect()
    }

    #[test]
    fn gates_pass_a_real_edge_and_stop_a_fake_one() {
        let compared = |v: &[Day]| v.iter().filter_map(Compared::of).collect::<Vec<_>>();
        let (good, none) = (days(0.02, 1), days(0.0, 2));
        let g = list_gates(&compared(&good));
        assert!(g.all_passed, "{g:?}");
        assert!(g.days == 540 && (40..44).contains(&g.quarters));
        let n = list_gates(&compared(&none));
        assert!(!n.passed[0] && n.t.abs() < 2.0, "{n:?}");
        let c = chance_gates(&good);
        assert!(c.all_passed && c.coef[2] > 0.1, "{c:?}");
        let c = chance_gates(&none);
        assert!(c.coef[2].abs() < 0.05, "{c:?}");
        // 新的反而比較差：不會過
        let bad = days(-0.02, 3);
        let b = list_gates(&compared(&bad));
        assert!(!b.passed[0] && !b.passed[1] && !b.passed[2] && !b.passed[4], "{b:?}");
    }

    #[test]
    fn quarters_and_logit() {
        let mk = |s: &str, up: f64| {
            let mut c = Compared::of(&Day { date: d(s), items: (0..50).map(|k| item(k, 0.0, 0.0, 0.1)).collect() }).unwrap();
            c.new_top.up = up;
            c
        };
        let v = [mk("2020-12-30", 0.5), mk("2021-01-04", 1.0), mk("2021-03-31", 0.0), mk("2021-04-01", 0.25)];
        assert_eq!(quarterly(&v, |c| c.new_top.up), [0.5, 0.5, 0.25]);
        let mut r = Rng::new(4);
        let x: Vec<[f64; 3]> = (0..20_000).map(|_| [1.0, r.normal(), r.normal()]).collect();
        let y: Vec<f64> = x.iter().map(|v| f64::from(u8::from(r.uniform() < sigmoid(0.2 + 0.5 * v[1] - 0.8 * v[2])))).collect();
        let b = fit_logit(&x, &y);
        assert!((b[0] - 0.2).abs() < 0.06 && (b[1] - 0.5).abs() < 0.06 && (b[2] + 0.8).abs() < 0.06, "{b:?}");
        // 有一欄都一樣（和常數項重複）也不會壞
        let same: Vec<[f64; 2]> = x.iter().map(|_| [1.0, 1.0]).collect();
        let b = fit_logit(&same, &y);
        assert!((sigmoid(b[0] + b[1]) - y.iter().sum::<f64>() / y.len() as f64).abs() < 1e-6);
    }
}

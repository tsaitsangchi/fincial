//! 怎麼學（docs/preregistration/stock_replay.md 的 B，考過的「亂想、最好的 50 個平均」）：一個公式在一天的成績、
//! 挑哪 50 個、和現在的分數一起算一條往 0 縮的直線、一天的新分數。每一步都和考試程式（`stock_range_300 think`）逐位元相同。

use std::ops::Range;

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use super::formula::{Formula, PACK, solve, z_of};
use crate::stockrank::data::rank_labels;
use crate::stockrank::lists::MIN_STOCKS;
use crate::stockrank::live::LAMBDA;
use crate::stockrank::model::{flatten, rank_corr, standardize};

/// 5 組亂數各自想、各自挑，分數平均
pub const MINDS: usize = 5;
/// 每一組用最好的幾個、從前幾名裡挑、彼此的相關要低於多少（看最近幾個考試日）
pub const MANY: usize = 50;
pub const LOOK_AT: usize = 400;
pub const ALIKE: f64 = 0.7;
pub const RECENT: usize = 52;
/// 往 0 縮的力道、一個不重疊的 20 天有幾個考試日
const SHRINK: f64 = 100.0;
const PER_MONTH: f64 = 4.0;
/// 第一季是 2010 年第一季
pub const FIRST: i32 = 2010;

pub fn quarter(d: NaiveDate) -> usize {
    usize::try_from((d.year() - FIRST) * 4 + d.month0() as i32 / 3).expect("2010 年以後")
}

pub fn quarter_start(q: usize) -> NaiveDate {
    NaiveDate::from_ymd_opt(FIRST + q as i32 / 4, 1 + 3 * (q as u32 % 4), 1).expect("日期")
}

/// 一天的線索：幾檔、第幾個線索 × 現在、4 週前、13 週前 × 第幾檔；大盤條件（第 0 個一律成立）
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub n: usize,
    pub x: Vec<i16>,
    pub cond: [bool; 7],
}

/// 算公式時的暫存
#[derive(Default)]
pub struct Buf([Vec<f32>; 3]);

impl Block {
    fn part(&self, (c, view): (u16, u8), out: &mut Vec<f32>) {
        let col = |v: usize| &self.x[(usize::from(c) * 3 + v) * self.n..][..self.n];
        let now = col(0).iter().map(|v| f32::from(*v) / PACK);
        out.clear();
        match view {
            1 | 2 => out.extend(now.zip(col(usize::from(view))).map(|(a, b)| a - f32::from(*b) / PACK)),
            3 => out.extend(now.map(f32::abs)),
            4 => out.extend(now.map(|v| v.max(0.0))),
            5 => out.extend(now.map(|v| v.min(0.0))),
            _ => out.extend(now),
        }
    }

    /// 公式的值（還沒標準化）；大盤條件不成立的是 None
    fn raw<'b>(&self, f: &Formula, buf: &'b mut Buf) -> Option<&'b [f32]> {
        if !self.cond[usize::from(f.cond)] {
            return None;
        }
        let [a, b, v] = &mut buf.0;
        self.part(f.a, a);
        if f.op == 0 {
            return Some(a);
        }
        self.part(f.b, b);
        let each = a.iter().zip(b.iter());
        v.clear();
        match f.op {
            1 => v.extend(each.map(|(a, b)| a + b)),
            2 => v.extend(each.map(|(a, b)| a - b)),
            3 => v.extend(each.map(|(a, b)| a * b)),
            4 => v.extend(each.map(|(a, b)| a.max(*b))),
            5 => v.extend(each.map(|(a, b)| a.min(*b))),
            _ => v.extend(each.map(|(a, b)| if *b > 0.0 { *a } else { 0.0 })),
        }
        Some(v)
    }

    /// 公式的值，當天標準化（大盤條件不成立、或全部一樣的是 0）
    pub fn value(&self, f: &Formula, buf: &mut Buf) -> Vec<f64> {
        let Some(v) = self.raw(f, buf) else { return vec![0.0; self.n] };
        let mut v: Vec<f64> = v.iter().map(|v| f64::from(*v)).collect();
        standardize(&mut v, &whole(self.n));
        v
    }

    /// 只留 `who` 這幾檔
    fn only(&self, who: &[usize]) -> Self {
        if who.len() == self.n {
            return self.clone();
        }
        Self { n: who.len(), x: self.x.chunks_exact(self.n).flat_map(|c| who.iter().map(|&k| c[k])).collect(), cond: self.cond }
    }
}

fn whole(n: usize) -> [Range<usize>; 1] {
    [0..n]
}

/// 一個知道答案的考試日（只有知道答案的股票）
pub struct Session {
    pub date: NaiveDate,
    pub quarter: usize,
    /// 最後一個答案是哪一天知道的
    pub known: NaiveDate,
    pub block: Block,
    /// 現在的分數（當天標準化）、答案的名次、答案扣掉現在分數以後剩下的
    s: Vec<f32>,
    y: Vec<f32>,
    e: Vec<f32>,
    /// 1 ÷ 剩下的答案的長度
    size: f64,
}

impl Session {
    /// `answers`：每一檔的答案和哪一天知道的（還不知道的是 None）。知道答案的不到 [`MIN_STOCKS`] 檔就沒有
    pub fn new(date: NaiveDate, block: &Block, base: &[f64], answers: &[Option<(f32, NaiveDate)>]) -> Option<Self> {
        let who: Vec<usize> = (0..block.n).filter(|&k| answers[k].is_some_and(|a| a.0.is_finite())).collect();
        if who.len() < MIN_STOCKS {
            return None;
        }
        let mut s: Vec<f64> = who.iter().map(|&k| base[k]).collect();
        standardize(&mut s, &whole(who.len()));
        let of = |k: &usize| answers[*k].expect("知道答案");
        let y = rank_labels(&who.iter().map(|k| f64::from(of(k).0)).collect::<Vec<_>>());
        let b = s.iter().zip(&y).map(|(s, y)| s * f64::from(*y)).sum::<f64>() / who.len() as f64;
        let e: Vec<f64> = s.iter().zip(&y).map(|(s, y)| f64::from(*y) - b * s).collect();
        Some(Self {
            date,
            quarter: quarter(date),
            known: who.iter().map(|k| of(k).1).max()?,
            block: block.only(&who),
            size: 1.0 / e.iter().map(|e| e * e).sum::<f64>().sqrt(),
            s: s.iter().map(|v| *v as f32).collect(),
            e: e.iter().map(|v| *v as f32).collect(),
            y,
        })
    }

    /// `at` 那天看不看得到這一天全部的答案（和考試一樣：再前一季以前的一律算看得到）
    pub fn seen(&self, at: NaiveDate) -> bool {
        self.quarter + 1 < quarter(at) || self.known < at
    }

    /// 公式（扣掉平均和現在的分數）和剩下的答案的相關；大盤條件不成立是 0
    pub fn ic(&self, f: &Formula, buf: &mut Buf) -> f64 {
        let Some(v) = self.block.raw(f, buf) else { return 0.0 };
        let (mut f1, mut f2, mut fs, mut fe) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for (v, (s, e)) in v.iter().zip(self.s.iter().zip(&self.e)) {
            f1 += v;
            f2 += v * v;
            fs += v * s;
            fe += v * e;
        }
        let (n, f1, f2, fs, fe) = (self.block.n as f64, f64::from(f1), f64::from(f2), f64::from(fs), f64::from(fe));
        let left = f2 - f1 * f1 / n - fs * fs / n;
        if left <= 1e-3 * n { 0.0 } else { fe * self.size / left.sqrt() }
    }
}

/// 一個公式每一季的成績合計（除以那一季有幾天就是平均）
pub type Sums = Vec<f64>;

/// 每一季的平均變成一個 z。`days`：每一季算過幾天；第 `until` 季（含）以後的還沒過完，不算
pub fn z(sums: &[f64], days: &[u32], until: usize) -> f64 {
    // 考試時存成 16 位元（一格 1/8000），這裡照做，挑出來的才會一樣
    let v = sums.iter().zip(days).take(until).filter(|x| *x.1 > 0).map(|(s, n)| f64::from((((s / f64::from(*n)) as f32) * PACK).round().clamp(-32000.0, 32000.0) as i16));
    z_of(v)
}

/// 一組挑好的公式和係數（第一個是現在的分數的）
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Mind {
    #[serde(with = "codes")]
    pub formulas: Vec<Formula>,
    pub beta: Vec<f64>,
}

/// 公式存成 7 個數字
pub mod codes {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    use super::Formula;

    pub type Code = (u16, u8, u8, u16, u8, u8);

    pub fn of(f: &Formula) -> Code {
        (f.a.0, f.a.1, f.op, f.b.0, f.b.1, f.cond)
    }

    pub fn back(c: Code) -> Formula {
        Formula { a: (c.0, c.1), op: c.2, b: (c.3, c.4), cond: c.5 }
    }

    pub fn serialize<S: Serializer>(v: &[Formula], s: S) -> Result<S::Ok, S::Error> {
        v.iter().map(of).collect::<Vec<Code>>().serialize(s)
    }

    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<Formula>, D::Error> {
        Ok(Vec::<Code>::deserialize(d)?.into_iter().map(back).collect())
    }
}

/// 從最好的排起（`order`），挑彼此不像的 [`MANY`] 個。`recent`：最近 [`RECENT`] 個看得到答案的考試日
pub fn choose(order: &[Formula], recent: &[&Session]) -> Vec<Formula> {
    let mut buf = Buf::default();
    let (mut out, mut have): (Vec<Formula>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
    for f in order.iter().take(LOOK_AT) {
        if out.len() == MANY {
            break;
        }
        let v: Vec<f64> = recent.iter().flat_map(|d| d.block.value(f, &mut buf)).collect();
        let size = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if size < 1e-9 {
            continue;
        }
        let v: Vec<f64> = v.into_iter().map(|x| x / size).collect();
        if have.iter().all(|h| h.iter().zip(&v).map(|(a, b)| a * b).sum::<f64>().abs() < ALIKE) {
            have.push(v);
            out.push(*f);
        }
    }
    out
}

/// 一條往 0 縮的直線：一天一天加進來，最後算係數
pub struct Line {
    fs: Vec<Formula>,
    xx: Vec<f64>,
    xy: Vec<f64>,
    days: f64,
}

impl Line {
    pub fn new(fs: Vec<Formula>) -> Self {
        let w = fs.len() + 1;
        Self { fs, xx: vec![0.0; w * w], xy: vec![0.0; w], days: 0.0 }
    }

    pub fn add(&mut self, d: &Session, buf: &mut Buf) {
        let w = self.fs.len() + 1;
        let n = d.block.n as f64;
        let mut x: Vec<Vec<f64>> = vec![d.s.iter().map(|v| f64::from(*v)).collect()];
        x.extend(self.fs.iter().map(|f| d.block.value(f, buf)));
        for a in 0..w {
            self.xy[a] += x[a].iter().zip(&d.y).map(|(x, y)| x * f64::from(*y)).sum::<f64>() / n;
            for b in a..w {
                let v = x[a].iter().zip(&x[b]).map(|(p, q)| p * q).sum::<f64>() / n;
                self.xx[a * w + b] += v;
                if a != b {
                    self.xx[b * w + a] += v;
                }
            }
        }
        self.days += 1.0;
    }

    pub fn solve(self) -> Mind {
        let (w, days) = (self.fs.len() + 1, self.days);
        let pull = SHRINK / (days / PER_MONTH);
        let m: Vec<Vec<f64>> = (0..w)
            .map(|a| (0..w).map(|b| self.xx[a * w + b] / days + if a == b && a > 0 { pull } else { 0.0 }).chain([self.xy[a] / days]).collect())
            .collect();
        Mind { formulas: self.fs, beta: solve(m) }
    }
}

/// 一天的新分數：現在的分數加公式，標準化以後照現在的 λ 扣掉平常幅度的影響；幾組平均。沒有公式就是現在的分數
pub fn say(block: &Block, base: &[f64], m: &[f32], minds: &[Mind]) -> Vec<f64> {
    let (n, mut buf) = (block.n, Buf::default());
    let mut s = base.to_vec();
    standardize(&mut s, &whole(n));
    let size: Vec<f64> = m.iter().map(|v| f64::from(*v)).collect();
    let mut one = |mind: Option<&Mind>| {
        let mut v = s.clone();
        if let Some(mind) = mind {
            v.iter_mut().for_each(|v| *v *= mind.beta[0]);
            for (f, b) in mind.formulas.iter().zip(&mind.beta[1..]) {
                v.iter_mut().zip(block.value(f, &mut buf)).for_each(|(v, x)| *v += b * x);
            }
        }
        standardize(&mut v, &whole(n));
        flatten(&mut v, &size, LAMBDA);
        v
    };
    if minds.is_empty() {
        return one(None);
    }
    let mut out = vec![0.0; n];
    for mind in minds {
        out.iter_mut().zip(one(Some(mind))).for_each(|(o, v)| *o += v / minds.len() as f64);
    }
    out
}

/// 一天的分數和答案的排名相關（只看知道答案的；不到 [`MIN_STOCKS`] 檔是 None）
pub fn grade(score: &[f64], answers: &[Option<(f32, NaiveDate)>]) -> Option<f64> {
    let (s, y): (Vec<f64>, Vec<f64>) = score.iter().zip(answers).filter_map(|(s, a)| Some((*s, f64::from(a.filter(|a| a.0.is_finite())?.0)))).unzip();
    (s.len() >= MIN_STOCKS).then(|| rank_corr(&s, &y))
}

/// 大盤條件：三個狀態各自比過去兩年（104 個考試日，含今天）的中位數高還是低。`before`：由早到晚、不含今天
pub fn conditions(before: &[[f32; 3]], now: [f32; 3]) -> [bool; 7] {
    const YEARS2: usize = 104;
    let mut out = [true; 7];
    for c in 0..3 {
        let mut v: Vec<f32> = before[before.len().saturating_sub(YEARS2 - 1)..].iter().map(|s| s[c]).chain([now[c]]).collect();
        v.sort_by(f32::total_cmp);
        let high = now[c] > v[v.len() / 2];
        out[1 + 2 * c] = high;
        out[2 + 2 * c] = !high;
    }
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use fincial_nn::Rng;

    pub fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    /// 60 檔、`clues` 個線索的一天；答案 = 第 0 個線索的負的加一點雜訊
    pub fn made_up(seed: u64, clues: usize, date: NaiveDate, known: NaiveDate) -> (Block, Vec<f64>, Vec<f32>, Vec<Option<(f32, NaiveDate)>>) {
        let (n, mut rng) = (60, Rng::new(seed));
        let x: Vec<i16> = (0..clues * 3 * n).map(|_| ((rng.uniform() - 0.5) * 3.4 * 8000.0) as i16).collect();
        let base: Vec<f64> = (0..n).map(|_| rng.normal()).collect();
        let m: Vec<f32> = (0..n).map(|_| 0.05 + 0.1 * rng.uniform() as f32).collect();
        let answers = (0..n).map(|k| Some(((-f64::from(x[k]) / 8000.0 + 0.3 * base[k] + 0.5 * rng.normal()) as f32, known))).collect();
        let _ = date;
        (Block { n, x, cond: [true, true, false, true, false, true, false] }, base, m, answers)
    }

    #[test]
    fn a_formula_reads_now_and_the_change() {
        // 一個線索、兩檔：現在 1.0、0.5；4 週前 0.5、0.5；13 週前 −1.0、0.25
        let b = Block { n: 2, x: vec![8000, 4000, 4000, 4000, -8000, 2000], cond: [true, true, false, true, false, true, false] };
        let mut buf = Buf::default();
        let f = |view: u8, op: u8, cond: u8| Formula { a: (0, view), op, b: (0, 0), cond };
        assert_eq!(b.raw(&f(1, 0, 0), &mut buf).unwrap(), [0.5, 0.0]);
        assert_eq!(b.raw(&f(2, 0, 0), &mut buf).unwrap(), [2.0, 0.25]);
        assert_eq!(b.raw(&f(1, 1, 1), &mut buf).unwrap(), [1.5, 0.5], "變化＋現在");
        assert!(b.raw(&f(0, 0, 2), &mut buf).is_none(), "大盤條件不成立");
        assert_eq!(b.value(&f(0, 0, 2), &mut buf), [0.0, 0.0]);
        assert_eq!(b.value(&f(0, 0, 0), &mut buf), [1.0, -1.0]);
    }

    #[test]
    fn it_finds_the_clue_that_works_and_ranks_by_it() {
        let days: Vec<_> = (0..24u64).map(|k| (d("2025-01-06") + chrono::Days::new(k * 7), k)).map(|(day, k)| (day, made_up(k + 1, 6, day, day + chrono::Days::new(30)))).collect();
        let sessions: Vec<Session> = days.iter().map(|(day, (b, s, _, a))| Session::new(*day, b, s, a).unwrap()).collect();
        let mut buf = Buf::default();
        let f = |c: u16| Formula { a: (c, 0), op: 0, b: (0, 0), cond: 0 };
        let ic = |c: u16, buf: &mut Buf| sessions.iter().map(|s| s.ic(&f(c), buf)).sum::<f64>() / 24.0;
        assert!(ic(0, &mut buf) < -0.5, "{}", ic(0, &mut buf));
        assert!(ic(3, &mut buf).abs() < 0.1);
        let recent: Vec<&Session> = sessions.iter().collect();
        assert_eq!(choose(&[f(0), f(0), f(3)], &recent), [f(0), f(3)], "一樣的只留一個");
        let mut line = Line::new(vec![f(0), f(3)]);
        sessions.iter().for_each(|s| line.add(s, &mut buf));
        let mind = line.solve();
        assert!(mind.beta[1] < 0.0 && mind.beta[1].abs() > 5.0 * mind.beta[2].abs(), "{:?}", mind.beta);
        let (b, s, m, a) = made_up(99, 6, d("2025-12-01"), d("2025-12-30"));
        let (new, old) = (grade(&say(&b, &s, &m, std::slice::from_ref(&mind)), &a).unwrap(), grade(&say(&b, &s, &m, &[]), &a).unwrap());
        assert!(new > old + 0.1, "{new} {old}");
        // 兩組一模一樣的平均還是自己
        let two = say(&b, &s, &m, &[mind.clone(), mind.clone()]);
        assert!(two.iter().zip(say(&b, &s, &m, &[mind])).all(|(a, b)| (a - b).abs() < 1e-12));
    }

    #[test]
    fn answers_that_are_not_known_yet_are_not_seen() {
        let (b, s, _, mut a) = made_up(5, 2, d("2026-11-02"), d("2026-11-30"));
        let one = Session::new(d("2026-11-02"), &b, &s, &a).unwrap();
        assert!(!one.seen(d("2026-11-30")) && one.seen(d("2026-12-01")));
        a[3] = None;
        let less = Session::new(d("2026-11-02"), &b, &s, &a).unwrap();
        assert_eq!((one.block.n, less.block.n, less.block.x.len()), (60, 59, 2 * 3 * 59));
        a[10..].iter_mut().for_each(|a| *a = None);
        assert!(Session::new(d("2026-11-02"), &b, &s, &a).is_none(), "知道的太少");
        // 再前一季的一律看得到
        assert!(one.seen(quarter_start(quarter(d("2027-04-01")))));
    }

    #[test]
    fn a_quarter_only_counts_when_it_is_over() {
        let sums = [0.05, 0.04, 0.06, 0.05, 9.0];
        let days = [1, 1, 1, 1, 1];
        assert!(z(&sums, &days, 4) > 2.0);
        assert_eq!(z(&sums, &days, 4), z(&[0.05, 0.04, 0.06, 0.05, -9.0], &days, 4));
        assert_eq!(z(&sums, &[1, 1, 0, 1, 1], 4), 0.0, "不到四季");
        assert_eq!((quarter(d("2027-01-04")), quarter_start(68)), (68, d("2027-01-01")));
    }

    #[test]
    fn conditions_compare_with_the_last_two_years() {
        let before: Vec<[f32; 3]> = (0..200).map(|k| [k as f32, 0.0, -(k as f32)]).collect();
        let c = conditions(&before, [200.0, 0.0, -150.0]);
        assert_eq!(c, [true, true, false, false, true, false, true]);
        assert_eq!(conditions(&[], [1.0; 3])[1..3], [false, true], "只有自己一天");
    }

    #[test]
    fn minds_read_back_the_same() {
        let m = Mind { formulas: vec![Formula { a: (300, 2), op: 6, b: (17, 5), cond: 4 }], beta: vec![0.8, -0.0123456789] };
        let text = serde_json::to_string(&m).unwrap();
        assert_eq!(text, r#"{"formulas":[[300,2,6,17,5,4]],"beta":[0.8,-0.0123456789]}"#);
        assert_eq!(serde_json::from_str::<Mind>(&text).unwrap(), m);
    }
}

//! 每一檔台股最像哪 10 家美國公司（只用過去兩年的走勢找），和那些公司最近的漲跌
//! （docs/preregistration/stock_more_data.md 第三個）。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::ops::Col;
use serde_json::Value;

use super::more::N;

/// 看過去幾個台股交易日的相關、至少要有幾天
const WINDOW: usize = 500;
const LEAST: usize = 400;
/// 連幾家、相關至少多少、至少要連到幾家
const TOP: usize = 10;
const TIGHT: f32 = 0.10;
const FEW: usize = 3;
/// 單日漲跌的上下限
const CAP: f64 = 0.10;
/// 最後一個收盤超過幾天就當作沒有
const STALE: i64 = 10;

/// 美國公司每天的漲跌，對齊台股的交易日
pub struct World {
    pub names: Vec<String>,
    /// [名字][第 t 天]：台股前一個交易日晚上到第 t 天早上之間，美國收盤的漲跌（扣掉 SPY）；沒有是 NaN
    u: Vec<Vec<f32>>,
    /// [名字][k]：前 k 天的合計（沒有的算 0）
    cum: Vec<Vec<f64>>,
    /// 哪一年可以用哪些：前一年年底的成分股，加上 ETF
    usable: BTreeMap<i32, Vec<u16>>,
}

/// 每個台股交易日的早上，最近一個美國收盤（日期在那天以前）
fn seen(days: &[NaiveDate], closes: &[(NaiveDate, f64)]) -> Vec<Option<f64>> {
    let mut k = 0;
    days.iter()
        .map(|d| {
            while k < closes.len() && closes[k].0 < *d {
                k += 1;
            }
            closes[..k].last().filter(|c| (*d - c.0).num_days() <= STALE).map(|c| c.1)
        })
        .collect()
}

/// 每個台股交易日看到的漲跌（ln）
fn moves(seen: &[Option<f64>]) -> Vec<Option<f64>> {
    (0..seen.len()).map(|t| Some((seen[t]? / seen[t.checked_sub(1)?]?).ln())).collect()
}

fn read(path: &Path) -> Result<Vec<(NaiveDate, f64)>> {
    let mut v = Vec::new();
    for l in std::fs::read_to_string(path)?.lines() {
        let (d, p) = l.split_once(',').context("一行要有日期和價格")?;
        v.push((NaiveDate::parse_from_str(d, "%Y%m%d")?, p.parse::<f64>()?));
    }
    v.retain(|x| x.1 > 0.0);
    v.sort_by_key(|x| x.0);
    Ok(v)
}

impl World {
    pub fn load(dir: &Path, days: &[NaiveDate]) -> Result<Self> {
        let m: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("members.json"))?)?;
        let list = |v: &Value| -> Vec<String> { v.as_array().into_iter().flatten().filter_map(Value::as_str).map(str::to_string).collect() };
        let etf = list(&m["etf"]);
        let members: BTreeMap<i32, Vec<String>> = m["members"].as_object().context("members")?.iter().map(|(y, v)| Ok((y.parse::<i32>()? + 1, list(v)))).collect::<Result<_>>()?;
        let market = read(&dir.join(format!("{}.csv", m["market"].as_str().context("market")?)))?;
        let all: BTreeSet<String> = members.values().flatten().chain(&etf).cloned().collect();
        let mut prices = Vec::new();
        for n in all {
            let v = read(&dir.join(format!("{n}.csv"))).with_context(|| n.clone())?;
            if !v.is_empty() {
                prices.push((n, v));
            }
        }
        Self::new(days, &market, prices, &members, &etf)
    }

    fn new(days: &[NaiveDate], market: &[(NaiveDate, f64)], prices: Vec<(String, Vec<(NaiveDate, f64)>)>, members: &BTreeMap<i32, Vec<String>>, etf: &[String]) -> Result<Self> {
        let base = moves(&seen(days, market));
        let (mut names, mut u, mut cum) = (Vec::new(), Vec::new(), Vec::new());
        for (n, v) in prices {
            let x: Vec<f32> = moves(&seen(days, &v)).iter().zip(&base).map(|(a, b)| a.zip(*b).map_or(f32::NAN, |(a, b)| (a - b).clamp(-CAP, CAP) as f32)).collect();
            cum.push(sums(&x));
            names.push(n);
            u.push(x);
        }
        ensure!(names.len() < usize::from(u16::MAX), "太多名字");
        let at = |n: &String| names.binary_search(n).ok().map(|i| i as u16);
        let usable = members.iter().map(|(y, v)| (*y, v.iter().chain(etf).filter_map(at).collect::<BTreeSet<_>>().into_iter().collect())).collect();
        Ok(Self { names, u, cum, usable })
    }

    /// 那一年可以用幾家（有股價的）
    pub fn count(&self) -> Vec<(i32, usize)> {
        self.usable.iter().map(|(y, v)| (*y, v.len())).collect()
    }

    /// 一檔台股每一天連到哪幾家：（第幾個名字、相關），相關高的在前面；不到 3 家是空的。`own`：扣掉大盤的漲跌
    fn links(&self, days: &[NaiveDate], own: &[f32]) -> Vec<Vec<(u16, f32)>> {
        let n = own.len();
        let mut best: Vec<Vec<(u16, f32)>> = vec![Vec::new(); n];
        let years: Vec<(i32, std::ops::Range<usize>)> = self.usable.keys().map(|&y| (y, days[..n].partition_point(|d| d.year() < y).max(WINDOW - 1)..days[..n].partition_point(|d| d.year() <= y))).filter(|x| !x.1.is_empty()).collect();
        let mut sum = vec![[0.0f64; 6]; n + 1];
        for (i, u) in self.u.iter().enumerate() {
            let i = i as u16;
            let when: Vec<&std::ops::Range<usize>> = years.iter().filter(|(y, _)| self.usable[y].binary_search(&i).is_ok()).map(|x| &x.1).collect();
            let Some(end) = when.last().map(|r| r.end) else { continue };
            for t in 0..end {
                let mut s = sum[t];
                let (x, y) = (f64::from(own[t]), f64::from(u[t]));
                if !x.is_nan() && !y.is_nan() {
                    [1.0, x, y, x * x, y * y, x * y].iter().zip(&mut s).for_each(|(v, s)| *s += v);
                }
                sum[t + 1] = s;
            }
            for t in when.into_iter().cloned().flatten() {
                let (a, b) = (&sum[t + 1], &sum[t + 1 - WINDOW]);
                let [c, x, y, xx, yy, xy]: [f64; 6] = std::array::from_fn(|k| a[k] - b[k]);
                if c < LEAST as f64 {
                    continue;
                }
                let (vx, vy) = (xx - x * x / c, yy - y * y / c);
                let r = ((xy - x * y / c) / (vx * vy).sqrt()) as f32;
                if vx > 1e-9 && vy > 1e-9 && r >= TIGHT {
                    let v = &mut best[t];
                    let at = v.partition_point(|e| e.1 >= r);
                    if at < TOP {
                        v.insert(at, (i, r));
                        v.truncate(TOP);
                    }
                }
            }
        }
        best.iter_mut().filter(|v| v.len() < FEW).for_each(Vec::clear);
        best
    }

    /// 一檔台股的 8 個線索。`own`：每天扣掉加權指數以後的漲跌（到哪天為止就算到哪天，後面的是沒有）
    pub fn columns(&self, days: &[NaiveDate], own: &[f32]) -> Vec<Col> {
        let mut out = vec![vec![None; days.len()]; N];
        let mine = sums(own);
        for (t, l) in self.links(days, own).into_iter().enumerate().filter(|x| !x.1.is_empty()) {
            let all: f32 = l.iter().map(|x| x.1).sum();
            let w: Vec<(usize, f64)> = l.iter().map(|x| (usize::from(x.0), f64::from(x.1 / all))).collect();
            let over = |a: usize, b: usize| w.iter().map(|(i, w)| w * (self.cum[*i][t + 1 - b] - self.cum[*i][t + 1 - a])).sum::<f64>();
            let spread = |v: &mut dyn Iterator<Item = f64>| {
                let (n, s, ss) = v.fold((0.0, 0.0, 0.0), |(n, s, ss), x| (n + 1.0, s + x, ss + x * x));
                (ss / n - (s / n) * (s / n)).max(0.0).sqrt()
            };
            let back = t + 1 - WINDOW..t + 1;
            let linked = spread(&mut back.clone().map(|s| w.iter().map(|(i, w)| if self.u[*i][s].is_nan() { 0.0 } else { w * f64::from(self.u[*i][s]) }).sum()));
            let alone = spread(&mut own[back].iter().filter(|x| !x.is_nan()).map(|x| f64::from(*x)));
            let behind = |k: usize| {
                let have = own[t + 1 - k..=t].iter().filter(|x| !x.is_nan()).count();
                (have * 5 >= k * 4 && linked > 0.0 && alone > 0.0).then(|| (over(k, 0) / linked - (mine[t + 1] - mine[t + 1 - k]) / alone) / (k as f64).sqrt())
            };
            let jump = |i: usize| self.u[i][t + 1 - 20..=t].iter().filter(|x| !x.is_nan()).fold(0.0f32, |m, x| if x.abs() >= m.abs() { *x } else { m });
            let row = [
                Some(over(5, 0)),
                Some(over(20, 0)),
                Some(over(60, 0)),
                Some(over(250, 20)),
                behind(5),
                behind(20),
                Some(w.iter().map(|(i, w)| w * f64::from(jump(*i))).sum()),
                Some(f64::from(all) / l.len() as f64),
            ];
            row.into_iter().zip(&mut out).for_each(|(v, c)| c[t] = v.filter(|v| v.is_finite()));
        }
        out
    }

    /// 那一天連到哪幾家（只拿來看合不合理）
    pub fn who(&self, days: &[NaiveDate], own: &[f32]) -> String {
        self.links(days, own).last().into_iter().flatten().map(|(i, r)| format!("{} {r:.2}", self.names[usize::from(*i)])).collect::<Vec<_>>().join("、")
    }
}

/// 前 k 天的合計（沒有的算 0）
fn sums(x: &[f32]) -> Vec<f64> {
    std::iter::once(0.0).chain(x.iter().scan(0.0, |a, x| { *a += if x.is_nan() { 0.0 } else { f64::from(*x) }; Some(*a) })).collect()
}

/// 每天扣掉大盤以後的漲跌（ln，上下限 10%）；沒有的是 NaN
pub fn excess(own: &Col, market: &Col) -> Vec<f32> {
    own.iter().zip(market).map(|(a, b)| a.zip(*b).map_or(f32::NAN, |(a, b)| (a.ln_1p() - b.ln_1p()).clamp(-CAP, CAP) as f32)).collect()
}

#[cfg(test)]
mod tests {
    use chrono::Days;

    use super::*;

    fn weekdays(from: &str, n: usize) -> Vec<NaiveDate> {
        let from: NaiveDate = from.parse().unwrap();
        (0..).map(|k| from + Days::new(k)).filter(|d| d.weekday().num_days_from_monday() < 5).take(n).collect()
    }

    /// 台股第 t 天和美國前一晚的漲跌同方向的三家（一家才 2013 年底加入）、不相干的一家
    fn world(days: &[NaiveDate], shock: &[f64]) -> World {
        let mut rng = fincial_nn::Rng::new(5);
        let mut noise = || rng.uniform() * 0.01 - 0.005;
        let us: Vec<NaiveDate> = days.iter().map(|d| *d - Days::new(1)).collect();
        let mut path = |mix: f64| -> Vec<(NaiveDate, f64)> {
            let mut p = 100.0;
            us.iter().zip(shock).map(|(d, s)| { p *= (mix * s + noise()).exp(); (*d, p) }).collect()
        };
        let prices = vec![("AAA".to_string(), path(1.0)), ("BBB".into(), path(0.8)), ("CCC".into(), path(0.6)), ("DDD".into(), path(0.0))];
        let flat: Vec<(NaiveDate, f64)> = us.iter().map(|d| (*d, 50.0)).collect();
        let v = |x: &[&str]| x.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let members = (2011..=2016).map(|y| (y, if y < 2014 { v(&["AAA", "DDD"]) } else { v(&["AAA", "BBB", "DDD"]) })).collect();
        World::new(days, &flat, prices, &members, &v(&["CCC"])).unwrap()
    }

    #[test]
    fn a_stock_finds_the_companies_that_move_with_it() {
        let days = weekdays("2011-01-03", 1200);
        let mut rng = fincial_nn::Rng::new(9);
        let shock: Vec<f64> = (0..days.len()).map(|_| rng.uniform() * 0.04 - 0.02).collect();
        let w = world(&days, &shock);
        let own: Vec<f32> = shock.iter().map(|x| *x as f32).collect();
        let l = w.links(&days, &own);
        let name = |t: usize| l[t].iter().map(|x| w.names[usize::from(x.0)].as_str()).collect::<Vec<_>>();
        let first = days.partition_point(|d| d.year() < 2014);
        assert!(l[first - 1].is_empty(), "2013 年只有兩家連得上，不到 3 家");
        assert_eq!(name(first), ["AAA", "BBB", "CCC"], "前一年年底加入的，一月一日就能用；相關高的在前面");
        assert!(l[first].iter().all(|x| x.1 > 0.5) && l[first][0].1 > l[first][2].1);
        let c = w.columns(&days, &own);
        let t = 1100;
        let share: Vec<f64> = l[t].iter().map(|x| f64::from(x.1)).collect();
        let all: f64 = share.iter().sum();
        let by_hand = |a: usize, b: usize| (0..3).map(|k| share[k] / all * (t + 1 - a..t + 1 - b).map(|s| f64::from(w.u[usize::from(l[t][k].0)][s])).sum::<f64>()).sum::<f64>();
        for (k, a, b) in [(0, 5, 0), (1, 20, 0), (2, 60, 0), (3, 250, 20)] {
            assert!((c[k][t].unwrap() - by_hand(a, b)).abs() < 1e-6, "{k}");
        }
        assert!((c[7][t].unwrap() - all / 3.0).abs() < 1e-6);
        assert!(c[5][t].unwrap().abs() < 0.8, "一直同步的，沒有落後多少");
        assert!(c[6][t].unwrap().abs() <= 0.1);
        // 自己最近 20 天沒動、連到的漲了很多：還沒跟上
        let mut up = shock.clone();
        up[t - 19..=t].fill(0.02);
        let v = world(&days, &up);
        let mut slow = own.clone();
        slow[t - 19..=t].fill(0.0);
        assert!(v.columns(&days, &slow)[5][t].unwrap() > 3.0);
        // 只給到第 t 天的，那天算出來一模一樣
        let past = w.columns(&days, &own[..=t]);
        assert!((0..N).all(|k| past[k][t].map(f64::to_bits) == c[k][t].map(f64::to_bits) && past[k][t + 1].is_none()));
        assert!(w.who(&days, &own[..=t]).starts_with("AAA 0."));
    }

    #[test]
    fn a_us_close_is_seen_the_next_morning() {
        let d = |s: &str| s.parse::<NaiveDate>().unwrap();
        // 台股連假：11 日到 16 日中間美國收了 12、13、15 日
        let days = [d("2026-02-11"), d("2026-02-16"), d("2026-02-17"), d("2026-03-05")];
        let closes = [(d("2026-02-10"), 100.0), (d("2026-02-11"), 101.0), (d("2026-02-13"), 104.0), (d("2026-02-16"), 103.0)];
        let s = seen(&days, &closes);
        assert_eq!(s, [Some(100.0), Some(104.0), Some(103.0), None], "當天的美國收盤還看不到；太久以前的不算");
        let m = moves(&s);
        assert!(m[0].is_none() && (m[1].unwrap() - 1.04f64.ln()).abs() < 1e-12 && m[3].is_none());
        let x = excess(&vec![Some(0.05), Some(0.3), None], &vec![Some(0.01), Some(0.0), Some(0.0)]);
        assert!((f64::from(x[0]) - (1.05f64 / 1.01).ln()).abs() < 1e-6 && (x[1] - 0.10).abs() < 1e-7 && x[2].is_nan());
    }
}

//! 每個線索和別的線索一起、輪流用不同年份、重複很多輪驗證（docs/preregistration/stock_range_300.md 的 B3，只看 2010–2015 年）。
//!
//! - 一輪：六個年份各自當考題（只用那年以前的例子訓練），量每個線索拿掉以後排名相關掉多少；一半是別的都在時量的，
//!   一半是和它最像的 [`PARTNERS`] 個輪流不在時量的。拿掉用處最小的，再訓練、再量，到剩 [`SMALLEST`] 個以下。
//! - 做七次：六次各留一年不看，一次全看。留下來不看的那一年，就是這套挑法的老實成績。

use std::collections::HashMap;

use anyhow::Result;
use fincial_app::stockrank::data::{Dataset, Fold, by_day, new_year, par, rank_labels};
use fincial_app::stockrank::model::{Ask, MIN_DAY, standardize};
use fincial_nn::Act;
use fincial_nn::batch::{Net, Table};
use serde_json::{Value, json};

use crate::again::Plan;
use crate::evolve::{self, Later};

/// 每份線索每年幾個網路、每一輪拿掉幾成、到剩幾個為止、和最像的幾個交叉量、多像的兩個同一輪只拿掉一個、七次裡至少留下幾次才用
pub const SEEDS: u64 = 4;
const DROP: f64 = 0.12;
pub const SMALLEST: usize = 30;
const PARTNERS: usize = 5;
const ALIKE: f64 = 0.7;
pub const SURVIVE: usize = 4;

/// 全部線索放在一張表（缺值是 0），和每一欄的名字
pub struct Wide {
    pub x: Vec<f32>,
    pub width: usize,
    pub names: Vec<String>,
    /// 每一欄是哪一組的
    pub groups: Vec<&'static str>,
}

impl Wide {
    /// 只留 `cols` 這幾欄（照這個順序）：表小一點，訓練比較快
    pub fn only(&self, cols: &[usize]) -> Self {
        Self { x: self.x.chunks_exact(self.width).flat_map(|r| cols.iter().map(|&c| r[c])).collect(), width: cols.len(), names: cols.iter().map(|&c| self.names[c].clone()).collect(), groups: cols.iter().map(|&c| self.groups[c]).collect() }
    }
}

/// 一年的考題：要算的列、每一天的範圍，和結果知道的列的答案（名次，平均 0、長度 1）
pub struct Question {
    pub rows: Vec<u32>,
    days: Vec<std::ops::Range<usize>>,
    answers: Vec<(Vec<usize>, Vec<f64>)>,
}

impl Question {
    pub fn new(data: &Dataset, ask: &Ask) -> Self {
        let answers = ask
            .days
            .iter()
            .map(|d| {
                let who: Vec<usize> = d.clone().filter(|&i| data.rows[ask.rows[i] as usize].rel.is_finite()).collect();
                let y = unit(&who.iter().map(|&i| f64::from(data.rows[ask.rows[i] as usize].rel)).collect::<Vec<_>>());
                (who, y)
            })
            .collect();
        Self { rows: ask.rows.clone(), days: ask.days.clone(), answers }
    }

    /// 每天排名相關的平均（一天不到 [`MIN_DAY`] 檔的不算）
    fn grade(&self, score: &[f64]) -> f64 {
        let v: Vec<f64> = self
            .answers
            .iter()
            .filter(|(who, _)| who.len() >= MIN_DAY)
            .map(|(who, y)| unit(&who.iter().map(|&i| score[i]).collect::<Vec<_>>()).iter().zip(y).map(|(a, b)| a * b).sum())
            .collect();
        v.iter().sum::<f64>() / v.len().max(1) as f64
    }
}

/// 一年的成績：每個網路的分數先在當天標準化再相加
pub fn grade(q: &Question, nets: &[Net], t: Table) -> f64 {
    let mut total = vec![0.0f64; q.rows.len()];
    for net in nets {
        let mut one: Vec<f64> = net.predict(t, &q.rows).into_iter().map(f64::from).collect();
        standardize(&mut one, &q.days);
        total.iter_mut().zip(&one).for_each(|(t, o)| *t += o);
    }
    q.grade(&total)
}

/// 換成名次，再縮成長度 1（名次的平均本來就是 0）；全部一樣的是 0
fn unit(v: &[f64]) -> Vec<f64> {
    let r: Vec<f64> = rank_labels(v).into_iter().map(f64::from).collect();
    let size = r.iter().map(|x| x * x).sum::<f64>().sqrt();
    r.into_iter().map(|x| if size > 0.0 { x / size } else { 0.0 }).collect()
}

/// 一份線索、一年：幾個網路，和每一列第一層轉換以前的數字（拿掉線索時只要改這裡）
struct Judge<'a> {
    q: &'a Question,
    nets: &'a [Net],
    /// 一列 `k` 個線索
    x: Vec<f32>,
    k: usize,
    first: Vec<Vec<f32>>,
}

impl<'a> Judge<'a> {
    fn new(q: &'a Question, nets: &'a [Net], t: Table) -> Self {
        let k = t.cols.len();
        let x: Vec<f32> = q.rows.iter().flat_map(|&r| { let row = &t.x[r as usize * t.width..][..t.width]; t.cols.iter().map(|&c| row[c]) }).collect();
        let first = nets
            .iter()
            .map(|net| {
                let h = net.sizes[1];
                let mut out = Vec::with_capacity(q.rows.len() * h);
                for row in x.chunks_exact(k) {
                    let mut a = net.b[0].clone();
                    for (v, w) in row.iter().zip(net.w[0].chunks_exact(h)) {
                        a.iter_mut().zip(w).for_each(|(a, w)| *a += v * w);
                    }
                    out.extend(a);
                }
                out
            })
            .collect();
        Self { q, nets, x, k, first }
    }

    /// 拿掉 `off`（在 `cols` 裡的第幾個；當缺值）以後，這一年每天排名相關的平均
    fn score(&self, off: &[usize]) -> f64 {
        let mut total = vec![0.0f64; self.q.rows.len()];
        let mut one = vec![0.0f64; self.q.rows.len()];
        for (net, first) in self.nets.iter().zip(&self.first) {
            let h = net.sizes[1];
            let (mut a, mut next) = (vec![0.0f32; h], Vec::new());
            for (r, o) in one.iter_mut().enumerate() {
                a.clear();
                a.extend(&first[r * h..(r + 1) * h]);
                for &c in off {
                    let v = self.x[r * self.k + c];
                    if v != 0.0 {
                        a.iter_mut().zip(&net.w[0][c * h..(c + 1) * h]).for_each(|(a, w)| *a -= v * w);
                    }
                }
                *o = f64::from(rest(net, &mut a, &mut next));
            }
            standardize(&mut one, &self.q.days);
            total.iter_mut().zip(&one).for_each(|(t, o)| *t += o);
        }
        self.q.grade(&total)
    }
}

/// 從第一層轉換以前的數字算到最後的輸出
fn rest(net: &Net, a: &mut Vec<f32>, next: &mut Vec<f32>) -> f32 {
    for l in 1..net.w.len() {
        let no = net.sizes[l + 1];
        next.clear();
        next.extend(&net.b[l]);
        for (v, w) in a.iter().zip(net.w[l].chunks_exact(no)) {
            let v = match net.act {
                Act::Relu => v.max(0.0),
                Act::Tanh => v.tanh(),
                other => unreachable!("配方沒有 {other:?}"),
            };
            if v != 0.0 {
                next.iter_mut().zip(w).for_each(|(o, w)| *o += v * w);
            }
        }
        std::mem::swap(a, next);
    }
    a[0]
}

/// 線索之間的相關（照候選池裡的列；不看漲跌）
pub struct Alike {
    at: HashMap<usize, usize>,
    n: usize,
    c: Vec<f32>,
}

impl Alike {
    pub fn new(t: &Wide, cols: &[usize], rows: &[usize], threads: usize) -> Result<Self> {
        let col: Vec<Vec<f32>> = par(threads, cols, || Ok(()), |(), &c| {
            let v: Vec<f32> = rows.iter().map(|&r| t.x[r * t.width + c]).collect();
            let m = v.iter().map(|v| f64::from(*v)).sum::<f64>() / v.len().max(1) as f64;
            let size = v.iter().map(|v| (f64::from(*v) - m).powi(2)).sum::<f64>().sqrt();
            Ok(v.iter().map(|v| if size > 0.0 { ((f64::from(*v) - m) / size) as f32 } else { 0.0 }).collect())
        })?;
        let n = cols.len();
        let rows = par(threads, &(0..n).collect::<Vec<_>>(), || Ok(()), |(), &i| Ok(col.iter().map(|b| col[i].iter().zip(b).map(|(a, b)| f64::from(a * b)).sum::<f64>() as f32).collect::<Vec<f32>>()))?;
        Ok(Self { at: cols.iter().enumerate().map(|(i, &c)| (c, i)).collect(), n, c: rows.concat() })
    }

    fn of(&self, a: usize, b: usize) -> f64 {
        f64::from(self.c[self.at[&a] * self.n + self.at[&b]].abs())
    }

    /// `cols` 裡和第 `i` 個最像的幾個（在 `cols` 裡的第幾個）
    fn partners(&self, cols: &[usize], i: usize) -> Vec<usize> {
        let mut v: Vec<usize> = (0..cols.len()).filter(|&j| j != i).collect();
        v.sort_by(|&a, &b| self.of(cols[i], cols[b]).total_cmp(&self.of(cols[i], cols[a])).then(a.cmp(&b)));
        v.truncate(PARTNERS);
        v
    }
}

/// 一份線索在一年裡的成績，和每個線索的用處（拿掉它掉多少：一半是別的都在，一半是最像的幾個輪流不在）
fn judge(j: &Judge, partners: &[Vec<usize>]) -> (f64, Vec<f64>) {
    let full = j.score(&[]);
    let single: Vec<f64> = (0..partners.len()).map(|i| j.score(&[i])).collect();
    let mut pair: HashMap<(usize, usize), f64> = HashMap::new();
    let used = partners
        .iter()
        .enumerate()
        .map(|(i, near)| {
            let other: f64 = near.iter().map(|&k| single[k] - *pair.entry((i.min(k), i.max(k))).or_insert_with(|| j.score(&[i, k]))).sum();
            let alone = full - single[i];
            if near.is_empty() { alone } else { 0.5 * alone + 0.5 * other / near.len() as f64 }
        })
        .collect();
    (full, used)
}

/// 這一輪以後還留著的：拿掉用處最小的 `n` 個；和這一輪已經拿掉的很像（相關 ±[`ALIKE`] 以上）的先留著
fn keep(cols: &[usize], used: &[f64], alike: impl Fn(usize, usize) -> f64, n: usize) -> Vec<usize> {
    let mut order: Vec<usize> = (0..cols.len()).collect();
    order.sort_by(|&a, &b| used[a].total_cmp(&used[b]).then(cols[a].cmp(&cols[b])));
    let mut off: Vec<usize> = Vec::new();
    for i in order {
        if off.len() == n {
            break;
        }
        if off.iter().all(|&o| alike(cols[i], cols[o]) < ALIKE) {
            off.push(i);
        }
    }
    cols.iter().enumerate().filter(|(i, _)| !off.contains(i)).map(|(_, &c)| c).collect()
}

/// 一次遞迴的每一步：用哪些線索、每一年的成績、每個線索每一年的用處
pub struct Step {
    pub cols: Vec<usize>,
    pub scores: Vec<f64>,
    pub used: Vec<Vec<f64>>,
}

pub struct Exam<'a> {
    pub data: &'a Dataset,
    pub table: &'a Wide,
    pub folds: &'a [Fold],
    pub questions: &'a [Question],
    pub later: &'a Later,
    pub plan: Plan,
    pub threads: usize,
}

impl Exam<'_> {
    fn view<'b>(&'b self, cols: &'b [usize]) -> Table<'b> {
        Table { x: &self.table.x, width: self.table.width, cols }
    }

    fn learn(&self, cols: &[usize], y: usize, plan: &Plan, k: u64) -> Net {
        let fold = &self.folds[y];
        evolve::train(self.data, self.later, self.view(cols), fold, new_year(fold.year), &plan.genes, plan.mask(), k)
    }

    /// 同一份線索、不同的配方：每個配方每一年的成績（`seeds`：哪幾個亂數）
    pub fn plans(&self, cols: &[usize], plans: &[Plan], seeds: std::ops::Range<u64>) -> Result<Vec<Vec<f64>>> {
        let years = self.folds.len();
        let mut jobs: Vec<(usize, usize, u64)> = (0..plans.len()).flat_map(|p| (0..years).flat_map({ let seeds = seeds.clone(); move |y| seeds.clone().map(move |k| (p, y, k)) })).collect();
        jobs.sort_by_key(|&(p, y, _)| std::cmp::Reverse(self.folds[y].rows.len() * plans[p].cost()));
        let nets = par(self.threads, &jobs, || Ok(()), |(), &(p, y, k)| Ok(self.learn(cols, y, &plans[p], k)))?;
        let mut done: Vec<((usize, usize, u64), Net)> = jobs.into_iter().zip(nets).collect();
        done.sort_by_key(|x| x.0);
        let each: Vec<Vec<Net>> = done.chunk_by(|a, b| (a.0.0, a.0.1) == (b.0.0, b.0.1)).map(|c| c.iter().map(|x| x.1.clone()).collect()).collect();
        let at: Vec<usize> = (0..plans.len() * years).collect();
        Ok(par(self.threads, &at, || Ok(()), |(), &i| Ok(grade(&self.questions[i % years], &each[i], self.view(cols))))?.chunks(years).map(<[f64]>::to_vec).collect())
    }

    /// 每一份線索、每一年各訓練 [`SEEDS`] 個網路：`[第幾份][第幾年]`
    fn train(&self, sets: &[Vec<usize>]) -> Result<Vec<Vec<Vec<Net>>>> {
        let years = self.folds.len();
        let mut jobs: Vec<(usize, usize, u64)> = (0..sets.len()).flat_map(|s| (0..years).flat_map(move |y| (0..SEEDS).map(move |k| (s, y, k)))).collect();
        jobs.sort_by_key(|&(s, y, _)| std::cmp::Reverse(self.folds[y].rows.len() * sets[s].len()));
        let nets = par(self.threads, &jobs, || Ok(()), |(), &(s, y, k)| Ok(self.learn(&sets[s], y, &self.plan, k)))?;
        let mut out: Vec<Vec<Vec<(u64, Net)>>> = (0..sets.len()).map(|_| (0..years).map(|_| Vec::new()).collect()).collect();
        for ((s, y, k), net) in jobs.into_iter().zip(nets) {
            out[s][y].push((k, net));
        }
        Ok(out
            .into_iter()
            .map(|s| {
                s.into_iter()
                    .map(|mut y| {
                        y.sort_by_key(|x| x.0);
                        y.into_iter().map(|x| x.1).collect()
                    })
                    .collect()
            })
            .collect())
    }

    /// 每一份線索每一年的成績
    pub fn scores(&self, sets: &[Vec<usize>]) -> Result<Vec<Vec<f64>>> {
        let nets = self.train(sets)?;
        Ok(sets.iter().zip(&nets).map(|(cols, years)| years.iter().zip(self.questions).map(|(nets, q)| grade(q, nets, self.view(cols))).collect()).collect())
    }

    /// 七次遞迴（第幾次留哪一年不看；最後一次全看），每一次的每一步
    pub fn recurse(&self, start: &[usize], alike: &Alike, mut log: impl FnMut(&str)) -> Result<Vec<Vec<Step>>> {
        let years = self.folds.len();
        let mut runs: Vec<Vec<Step>> = (0..=years).map(|_| Vec::new()).collect();
        let mut now: Vec<Vec<usize>> = vec![start.to_vec(); years + 1];
        loop {
            let mut sets: Vec<Vec<usize>> = now.clone();
            sets.sort();
            sets.dedup();
            let nets = self.train(&sets)?;
            let partners: Vec<Vec<Vec<usize>>> = sets.iter().map(|cols| (0..cols.len()).map(|i| alike.partners(cols, i)).collect()).collect();
            let jobs: Vec<(usize, usize)> = (0..sets.len()).flat_map(|s| (0..years).map(move |y| (s, y))).collect();
            let done = par(self.threads, &jobs, || Ok(()), |(), &(s, y)| Ok(judge(&Judge::new(&self.questions[y], &nets[s][y], self.view(&sets[s])), &partners[s])))?;
            for (run, cols) in now.iter_mut().enumerate() {
                let s = sets.binary_search(cols).expect("有這一份");
                let of = &done[s * years..(s + 1) * years];
                let step = Step { cols: cols.clone(), scores: of.iter().map(|x| x.0).collect(), used: (0..cols.len()).map(|i| of.iter().map(|x| x.1[i]).collect()).collect() };
                let seen: Vec<f64> = step.used.iter().map(|u| average(u.iter().enumerate().filter(|(y, _)| *y != run).map(|x| *x.1))).collect();
                let n = (cols.len() as f64 * DROP).ceil() as usize;
                *cols = keep(cols, &seen, |a, b| alike.of(a, b), n);
                runs[run].push(step);
            }
            let k = runs[0].len() - 1;
            log(&format!("第 {} 步：{} 個線索（{} 份不同的），留下來不看的那一年平均 {:.4}", k + 1, runs[0][k].cols.len(), sets.len(), average((0..years).map(|y| runs[y][k].scores[y]))));
            if runs[0][k].cols.len() <= SMALLEST {
                return Ok(runs);
            }
        }
    }

    /// 選好的線索裡，兩個兩個一起拿掉比各自拿掉的和多掉多少（六年平均）：正的是互相備援，負的是要一起才有用
    pub fn together(&self, cols: &[usize]) -> Result<Vec<(usize, usize, f64)>> {
        let nets = self.train(&[cols.to_vec()])?;
        let years: Vec<usize> = (0..self.folds.len()).collect();
        let by_year = par(self.threads, &years, || Ok(()), |(), &y| {
            let j = Judge::new(&self.questions[y], &nets[0][y], self.view(cols));
            let full = j.score(&[]);
            let lost: Vec<f64> = (0..cols.len()).map(|i| full - j.score(&[i])).collect();
            Ok((0..cols.len()).flat_map(|a| (a + 1..cols.len()).map(move |b| (a, b))).map(|(a, b)| full - j.score(&[a, b]) - lost[a] - lost[b]).collect::<Vec<f64>>())
        })?;
        Ok((0..cols.len()).flat_map(|a| (a + 1..cols.len()).map(move |b| (a, b))).enumerate().map(|(i, (a, b))| (cols[a], cols[b], average(by_year.iter().map(|y| y[i])))).collect())
    }
}

pub fn average(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    s / n
}

/// 挑到第幾步、用哪些線索：留下來不看的那幾年的成績，前後三步平均最高的那一步；那一步七次裡至少 [`SURVIVE`] 次還留著的
pub fn choose(runs: &[Vec<Step>]) -> (usize, Vec<usize>) {
    let years = runs.len() - 1;
    let honest: Vec<f64> = (0..runs[0].len()).map(|k| average((0..years).map(|y| runs[y][k].scores[y]))).collect();
    let smooth: Vec<f64> = (0..honest.len()).map(|k| average(honest[k.saturating_sub(1)..(k + 2).min(honest.len())].iter().copied())).collect();
    let k = (0..smooth.len()).max_by(|&a, &b| smooth[a].total_cmp(&smooth[b]).then(b.cmp(&a))).expect("有");
    let cols = runs[years][0].cols.iter().copied().filter(|c| runs.iter().filter(|r| r[k].cols.contains(c)).count() >= SURVIVE).collect();
    (k, cols)
}

/// 存起來的結果
pub fn summary(t: &Wide, runs: &[Vec<Step>], k: usize, cols: &[usize], rivals: &[(&str, Vec<f64>)]) -> Value {
    let years = runs.len() - 1;
    let honest = |k: usize| -> Vec<f64> { (0..years).map(|y| runs[y][k].scores[y]).collect() };
    let all = &runs[years][0];
    let clues: Vec<Value> = all
        .cols
        .iter()
        .enumerate()
        .map(|(i, c)| {
            // 每一次、每一步，那一次看得到的年份的用處
            let every: Vec<f64> = runs.iter().enumerate().flat_map(|(r, steps)| steps.iter().flat_map(move |s| s.cols.iter().position(|x| x == c).into_iter().flat_map(move |i| s.used[i].iter().enumerate().filter(move |(y, _)| *y != r).map(|x| *x.1)))).collect();
            json!({
                "name": t.names[*c], "group": t.groups[*c], "col": c, "kept": runs.iter().filter(|r| r[k].cols.contains(c)).count(), "chosen": cols.contains(c),
                "first": average(all.used[i].iter().copied()), "first_years": all.used[i].iter().filter(|u| **u > 0.0).count(),
                "last_step": runs.iter().map(|r| r.iter().rposition(|s| s.cols.contains(c)).map_or(0, |x| x + 1)).collect::<Vec<_>>(),
                "average": average(every.iter().copied()), "measured": every.len(),
            })
        })
        .collect();
    json!({
        "steps": (0..runs[0].len()).map(|k| json!({ "clues": runs[years][k].cols.len(), "honest": honest(k), "mean": average(honest(k).into_iter()) })).collect::<Vec<_>>(),
        "step": k + 1, "cols": cols, "names": cols.iter().map(|c| &t.names[*c]).collect::<Vec<_>>(),
        "rivals": rivals.iter().map(|(n, s)| json!({ "name": n, "by_year": s, "mean": average(s.iter().copied()) })).collect::<Vec<_>>(),
        "clues": clues,
    })
}

/// 這套挑法在沒看過的那一年，比對手平均高，而且至少 4 年比較好
pub fn better(runs: &[Vec<Step>], k: usize, rival: &[f64]) -> (f64, usize, bool) {
    let years = runs.len() - 1;
    let gain: Vec<f64> = (0..years).map(|y| runs[y][k].scores[y] - rival[y]).collect();
    let (mean, ahead) = (average(gain.iter().copied()), gain.iter().filter(|g| **g > 0.0).count());
    (mean, ahead, mean > 0.0 && ahead >= 4)
}

/// 一年的考題要算的列：那年候選池裡、`ask` 說可以比的
pub fn question(data: &Dataset, year: i32, ask: impl Fn(usize) -> bool) -> Question {
    use chrono::Datelike;
    let rows: Vec<u32> = (0..data.rows.len()).filter(|&i| data.rows[i].hot() && ask(i) && data.days[data.rows[i].day as usize].year() == year).map(|i| i as u32).collect();
    let picked: Vec<fincial_app::stockrank::data::Row> = rows.iter().map(|&i| data.rows[i as usize]).collect();
    Question::new(data, &Ask { year, days: by_day(&picked), rows })
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{Days, NaiveDate};
    use fincial_app::stockrank::data::Row;
    use fincial_nn::Rng;

    /// 每週一天、一天 60 檔；線索 8 個：0 有用、1 和 0 幾乎一樣、2 有用、3 只有和 4 一起才有用，其他都是雜訊
    fn world() -> (Dataset, Wide) {
        let start = NaiveDate::from_ymd_opt(2008, 1, 7).unwrap();
        let days: Vec<NaiveDate> = (0..312).map(|k| start + Days::new(7 * k)).collect();
        let (mut rng, mut rows, mut x) = (Rng::new(9), Vec::new(), Vec::new());
        for (d, day) in days.iter().enumerate() {
            for s in 0..60u32 {
                let c: Vec<f64> = (0..8).map(|_| (rng.uniform() - 0.5) * 3.46).collect();
                let twin = c[0] * 0.98 + 0.05 * c[1];
                let y = 0.5 * c[0] + 0.5 * c[2] + 0.6 * c[3] * c[4] + rng.normal();
                x.extend([c[0], twin, c[2], c[3], c[4], c[5], c[6], c[7]].map(|v| v as f32));
                rows.push(Row { day: d as u32, sid: s, liq: 1, panel: true, known: Some(*day + Days::new(30)), m: 0.1, ret: 0.1 * y as f32, rel: y as f32, open: 0.0 });
            }
        }
        let data = Dataset { days, sids: (0..60).map(|s| s.to_string()).collect(), entry: vec![start; 60], rows, shape: vec![], x: vec![] };
        (data, Wide { x, width: 8, names: (0..8).map(|k| format!("線索 {k}")).collect(), groups: vec!["一組"; 8] })
    }

    #[test]
    fn taking_a_clue_away_is_the_same_as_a_missing_value() {
        let (data, t) = world();
        let (q, later) = (question(&data, 2012, |_| true), Later::new(&data));
        let fold = Fold::before(&data, 2012, new_year(2012));
        let cols = [0, 2, 3, 4, 5];
        fn view<'a>(x: &'a [f32], cols: &'a [usize]) -> Table<'a> {
            Table { x, width: 8, cols }
        }
        // 一層 relu、兩層 tanh、沒有隱藏層
        let mut plans = [Plan::live(0); 3];
        (plans[1].genes.base.hidden, plans[1].genes.base.tanh, plans[2].genes.base.hidden) = (4, true, 0);
        for p in plans {
            let nets: Vec<Net> = (0..2).map(|k| evolve::train(&data, &later, view(&t.x, &cols), &fold, new_year(2012), &p.genes, p.mask(), k)).collect();
            let j = Judge::new(&q, &nets, view(&t.x, &cols));
            assert!((j.score(&[]) - grade(&q, &nets, view(&t.x, &cols))).abs() < 1e-3);
            let mut blank = t.x.clone();
            blank.chunks_exact_mut(8).for_each(|r| (r[2], r[4]) = (0.0, 0.0));
            assert!((j.score(&[1, 3]) - grade(&q, &nets, view(&blank, &cols))).abs() < 1e-3, "拿掉第 1、3 個（第 2、4 欄）");
            assert!(j.score(&[]) > j.score(&[1]) + 0.05);
        }
    }

    #[test]
    fn alike_clues_do_not_leave_together() {
        let alike = |a: usize, b: usize| if (a, b) == (10, 11) || (a, b) == (11, 10) { 0.95 } else { 0.0 };
        assert_eq!(keep(&[10, 11, 12, 13], &[0.1, 0.0, 0.2, 0.3], alike, 2), [10, 13], "10、11 很像：先拿掉用處小的 11，再拿掉 12");
        assert_eq!(keep(&[10, 11, 12, 13], &[-1.0, 5.0, 0.2, 0.3], |_, _| 0.0, 1), [11, 12, 13]);
    }

    #[test]
    fn recursion_finds_the_useful_clues_and_the_honest_year_is_not_used() {
        let (data, t) = world();
        let years = [2010, 2011, 2012];
        let folds: Vec<Fold> = years.iter().map(|y| Fold::before(&data, *y, new_year(*y))).collect();
        let questions: Vec<Question> = years.iter().map(|y| question(&data, *y, |_| true)).collect();
        let later = Later::new(&data);
        let exam = Exam { data: &data, table: &t, folds: &folds, questions: &questions, later: &later, plan: Plan::live(0), threads: 2 };
        let cols: Vec<usize> = (0..8).collect();
        let alike = Alike::new(&t, &cols, &(0..data.rows.len()).collect::<Vec<_>>(), 2).unwrap();
        assert!(alike.of(0, 1) > 0.95 && alike.of(0, 2) < 0.1 && alike.partners(&cols, 0)[0] == 1);
        let runs = exam.recurse(&cols, &alike, |_| {}).unwrap();
        // 不到 30 個，只量一步就停
        assert_eq!((runs.len(), runs[0].len()), (4, 1));
        let used = |c: usize| average(runs[3][0].used[c].iter().copied());
        // 有雙胞胎的、要一起才有用的，都量得到用處；雜訊沒有
        assert!([0, 2, 3, 4].iter().all(|&c| used(c) > 0.01), "{:?}", (0..8).map(used).collect::<Vec<_>>());
        assert!([5, 6, 7].iter().all(|&c| used(c) < 0.01), "{:?}", (0..8).map(used).collect::<Vec<_>>());
        let pairs = exam.together(&cols).unwrap();
        let of = |a: usize, b: usize| pairs.iter().find(|p| (p.0, p.1) == (a, b)).unwrap().2;
        assert!(of(3, 4) < -0.02 && of(0, 1) > of(0, 2), "3、4 要一起才有用：{}；0、1 互相備援：{}", of(3, 4), of(0, 1));
        assert_eq!(pairs.len(), 28);
        // 換配方也用同一份考題：同一個配方、同樣的亂數，和前面量的一樣
        let same = exam.plans(&cols, &[Plan::live(0), Plan { hide: 3, ..Plan::live(0) }], 0..SEEDS).unwrap();
        assert!(same[0].iter().zip(&runs[3][0].scores).all(|(a, b)| (a - b).abs() < 1e-3) && same[0] != same[1]);
    }

    #[test]
    fn the_step_is_chosen_by_the_years_nobody_looked_at() {
        let step = |cols: &[usize], scores: [f64; 2]| Step { cols: cols.to_vec(), scores: scores.to_vec(), used: vec![vec![0.0; 2]; cols.len()] };
        // 第 1 次留第 1 年不看：只看它在第 1 年的成績（9.0 是它看過的那一年，不算）
        let runs = vec![
            vec![step(&[1, 2, 3], [0.1, 9.0]), step(&[1, 2], [0.3, 9.0]), step(&[1], [0.2, 9.0])],
            vec![step(&[1, 2, 3], [9.0, 0.1]), step(&[2, 3], [9.0, 0.3]), step(&[2], [9.0, 0.2])],
            vec![step(&[1, 2, 3], [0.0, 0.0]), step(&[1, 2], [0.0, 0.0]), step(&[1], [0.0, 0.0])],
        ];
        // 前後平均：0.2、0.2、0.25 → 第 3 步；那一步沒有線索留下 4 次
        assert_eq!(choose(&runs), (2, vec![]));
        assert_eq!(better(&runs, 1, &[0.2, 0.2]).1, 2);
        assert!(!better(&runs, 1, &[0.2, 0.2]).2, "只有兩年，不到 4 年");
    }
}

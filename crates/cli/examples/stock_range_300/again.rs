//! 核心 AI 多次驗證以後再進化（docs/preregistration/stock_range_300.md 的 B4，只看 2010–2015 年）。
//!
//! - 做七次：六次各留一年不看，一次全看；每一次從現在最好的配方出發，[`ROUNDS`] 輪、每輪 [`MUTANTS`] 個新配方。
//! - 換配方要驗兩次：2 個亂數選出這一輪最好的，再用 4 個沒用過的亂數和現任重新比過，夠多年份都比較好才換。
//! - 新本事：訓練時隨機遮住線索，逼它不要只靠一兩個。

use std::ops::Range;

use anyhow::Result;
use fincial_app::stockrank::live::RECIPES;
use fincial_app::stockrank::model::{COLD, EPOCHS, HIDDEN, LR, WD};
use fincial_nn::Rng;
use serde::{Deserialize, Serialize};

use crate::evolve::Genes;
use crate::recurse::average;

/// 訓練時遮住幾成的線索
pub const HIDE: [f64; 4] = [0.0, 0.1, 0.2, 0.3];
const ROUNDS: usize = 8;
const MUTANTS: usize = 6;
const DRAWS: u64 = 20_261_224;
/// 選這一輪最好的用的亂數、重驗用的亂數
pub const FIRST: Range<u64> = 0..2;
pub const CHECK: Range<u64> = 2..6;
/// 最後用幾個配方
pub const BEST: usize = 3;

/// 一個配方：原本的、答案的形狀等等，加上訓練時遮住幾成的線索（用哪些線索另外決定）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Plan {
    pub genes: Genes,
    /// [`HIDE`] 的第幾個
    pub hide: u8,
}

impl Plan {
    /// 現在上線的第 `k` 個配方
    pub fn live(k: usize) -> Self {
        Self { genes: Genes::plain(RECIPES[k]), hide: 0 }
    }

    pub fn mask(&self) -> f64 {
        HIDE[usize::from(self.hide)]
    }

    /// 改 1 個或 2 個地方（各一半機會）；不會變回原樣
    fn mutate(&self, rng: &mut Rng) -> Self {
        let mut spots: Vec<usize> = (0..11).collect();
        rng.shuffle(&mut spots);
        let n = 1 + usize::from(rng.uniform() < 0.5);
        let mut out = *self;
        let mut other = |now: usize, len: usize| (now + 1 + ((rng.uniform() * (len - 1) as f64) as usize).min(len - 2)) % len;
        for spot in &spots[..n] {
            let g = &mut out.genes;
            let b = &mut g.base;
            match spot {
                0 => b.hidden = other(b.hidden, HIDDEN.len()),
                1 => b.tanh = !b.tanh,
                2 => b.lr = other(b.lr, LR.len()),
                3 => b.epochs = other(b.epochs, EPOCHS.len()),
                4 => b.wd = other(b.wd, WD.len()),
                5 => b.label_r = !b.label_r,
                6 => b.cold = other(b.cold, COLD.len()),
                7 => g.shape = other(usize::from(g.shape), 3) as u8,
                8 => g.long = other(usize::from(g.long), 3) as u8,
                9 => g.recent = other(usize::from(g.recent), 3) as u8,
                _ => out.hide = other(usize::from(out.hide), HIDE.len()) as u8,
            }
        }
        out
    }

    pub fn describe(&self) -> String {
        // 用哪些線索另外決定，配方裡的那兩句不說
        let text: Vec<String> = self.genes.describe().split('；').filter(|s| !s.contains("線索的變化")).map(|s| s.split("、不用").next().unwrap_or(s).replace("、線索全用", "")).collect();
        format!("{}；{}", text.join("；"), if self.hide == 0 { "訓練時不遮線索".into() } else { format!("訓練時隨機遮住 {:.0}% 的線索", self.mask() * 100.0) })
    }

    /// 訓練要多久（越大越久）
    pub fn cost(&self) -> usize {
        EPOCHS[self.genes.base.epochs] * (1 + HIDDEN[self.genes.base.hidden].iter().sum::<usize>())
    }
}

/// 一次進化
#[derive(Debug, Clone, Serialize)]
pub struct Run {
    /// 留哪一年不看（第幾年；最後一次全看）
    pub blind: Option<usize>,
    /// 現任，和每次換成什麼（第幾輪, 配方）
    pub now: Plan,
    pub changes: Vec<(usize, Plan)>,
    /// 試過的
    pub tried: Vec<Plan>,
}

impl Run {
    /// 看得到的年份的平均
    fn mean(&self, years: &[f64]) -> f64 {
        average(years.iter().enumerate().filter(|(y, _)| Some(*y) != self.blind).map(|x| *x.1))
    }

    /// 重驗：看得到的年份平均比較好，而且留一年的至少 3 年、全看的至少 4 年比較好
    fn holds(&self, new: &[f64], old: &[f64]) -> bool {
        let ahead = (0..new.len()).filter(|y| Some(*y) != self.blind && new[*y] > old[*y]).count();
        self.mean(new) > self.mean(old) && ahead >= if self.blind.is_some() { 3 } else { 4 }
    }
}

/// 七次進化。`score(配方, 哪幾個亂數)`：每個配方在每一年的成績
pub fn evolve(start: Plan, years: usize, mut score: impl FnMut(&[Plan], Range<u64>) -> Result<Vec<Vec<f64>>>, mut log: impl FnMut(&str)) -> Result<Vec<Run>> {
    let mut runs: Vec<Run> = (0..=years).map(|y| Run { blind: (y < years).then_some(y), now: start, changes: Vec::new(), tried: vec![start] }).collect();
    let mut rngs: Vec<Rng> = runs.iter().map(|_| Rng::new(DRAWS)).collect();
    let mut table = |plans: Vec<Plan>, seeds: Range<u64>| -> Result<Vec<(Plan, Vec<f64>)>> {
        let mut ask: Vec<Plan> = Vec::new();
        plans.into_iter().for_each(|p| if !ask.contains(&p) { ask.push(p) });
        let v = score(&ask, seeds)?;
        Ok(ask.into_iter().zip(v).collect())
    };
    let of = |t: &[(Plan, Vec<f64>)], p: &Plan| t.iter().find(|x| x.0 == *p).expect("算過").1.clone();
    for round in 1..=ROUNDS {
        let next: Vec<Vec<Plan>> = runs
            .iter()
            .zip(&mut rngs)
            .map(|(run, rng)| {
                let mut v: Vec<Plan> = Vec::new();
                while v.len() < MUTANTS {
                    let p = run.now.mutate(rng);
                    if !v.contains(&p) && !run.tried.contains(&p) {
                        v.push(p);
                    }
                }
                v
            })
            .collect();
        let first = table(next.iter().flatten().copied().chain(runs.iter().map(|r| r.now)).collect(), FIRST)?;
        // 每一次這一輪最好的；比現任好的才重驗
        let best: Vec<Option<Plan>> = runs
            .iter()
            .zip(&next)
            .map(|(run, next)| {
                let best = next.iter().max_by(|a, b| run.mean(&of(&first, a)).total_cmp(&run.mean(&of(&first, b)))).expect("有");
                (run.mean(&of(&first, best)) > run.mean(&of(&first, &run.now))).then_some(*best)
            })
            .collect();
        let check = table(runs.iter().zip(&best).filter_map(|(r, b)| b.map(|b| [b, r.now])).flatten().collect(), CHECK)?;
        let mut said: Vec<String> = Vec::new();
        for ((run, next), best) in runs.iter_mut().zip(next).zip(best) {
            run.tried.extend(next);
            let Some(best) = best else { continue };
            let (new, old) = (of(&check, &best), of(&check, &run.now));
            let ok = run.holds(&new, &old);
            let line = format!("    {}：重驗 {:.4} → {:.4} {}", best.describe(), run.mean(&old), run.mean(&new), if ok { "換" } else { "不換" });
            if ok {
                run.now = best;
                run.changes.push((round, best));
            }
            said.push(line);
        }
        said.sort();
        said.dedup();
        log(&format!("第 {round} 輪：試了 {} 個配方，{} 次換了現任\n{}", first.len(), runs.iter().filter(|r| r.changes.last().is_some_and(|c| c.0 == round)).count(), said.join("\n")));
    }
    // 出發的配方、每一次最後的配方，都要有重驗用的成績
    table(runs.iter().map(|r| r.now).chain([start]).collect(), CHECK)?;
    Ok(runs)
}

/// 留下來不看的那一年，最後的配方比出發的多多少（`check`：重驗用的成績）；六年平均比較高、而且至少 4 年比較好才算過
pub fn honest(runs: &[Run], check: impl Fn(&Plan) -> Vec<f64>) -> (Vec<f64>, bool) {
    let start = check(&runs[0].tried[0]);
    let gain: Vec<f64> = runs.iter().filter_map(|r| r.blind.map(|y| check(&r.now)[y] - start[y])).collect();
    let passed = average(gain.iter().copied()) > 0.0 && gain.iter().filter(|g| **g > 0.0).count() >= 4;
    (gain, passed)
}

/// 重驗過的配方裡六年平均最好的 [`BEST`] 個；不到的用現在上線的補
pub fn best(checked: &[(Plan, Vec<f64>)]) -> Vec<Plan> {
    let mut v: Vec<&(Plan, Vec<f64>)> = checked.iter().collect();
    v.sort_by(|a, b| average(b.1.iter().copied()).total_cmp(&average(a.1.iter().copied())));
    let mut out: Vec<Plan> = v.into_iter().map(|x| x.0).collect();
    for k in 0..RECIPES.len() {
        if !out.contains(&Plan::live(k)) {
            out.push(Plan::live(k));
        }
    }
    out.truncate(BEST);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_change_moves_one_or_two_spots_and_leaves_the_clues_alone() {
        let (start, mut rng) = (Plan::live(0), Rng::new(1));
        let mut hides = std::collections::BTreeSet::new();
        for _ in 0..500 {
            let p = start.mutate(&mut rng);
            let (a, b) = (&p.genes, &start.genes);
            let moved = [a.base.hidden != b.base.hidden, a.base.tanh != b.base.tanh, a.base.lr != b.base.lr, a.base.epochs != b.base.epochs, a.base.wd != b.base.wd, a.base.label_r != b.base.label_r, a.base.cold != b.base.cold, a.shape != b.shape, a.long != b.long, a.recent != b.recent, p.hide != start.hide];
            assert!((1..=2).contains(&moved.iter().filter(|m| **m).count()), "{p:?}");
            assert_eq!((a.base.groups, a.change), (b.base.groups, false));
            hides.insert(p.hide);
        }
        assert_eq!(hides.len(), HIDE.len());
        let text = Plan { hide: 2, ..start }.describe();
        assert!(text.contains("隨機遮住 20% 的線索") && !text.contains("不用") && !text.contains("線索的變化"), "{text}");
        assert!(Plan::live(2).describe().contains("25 輪") && Plan::live(0).cost() == 12 * 33);
    }

    /// 遮線索每年都比較好；tanh 只有第 0 年好很多、別的年份都差一點；其他的沒有差
    fn world(p: &Plan) -> Vec<f64> {
        (0..6).map(|y| 0.1 + 0.02 * f64::from(p.hide) + if p.genes.base.tanh { if y == 0 { 0.6 } else { -0.01 } } else { 0.0 }).collect()
    }

    #[test]
    fn only_what_holds_in_enough_years_is_taken_and_the_blind_year_decides() {
        let mut asked = Vec::new();
        let runs = evolve(Plan::live(0), 6, |p, seeds| { asked.push((p.len(), seeds)); Ok(p.iter().map(world).collect()) }, |_| {}).unwrap();
        assert_eq!((runs.len(), runs[6].blind, runs[2].blind), (7, None, Some(2)));
        for r in &runs {
            assert!(!r.now.genes.base.tanh, "只靠一年好的不換");
            assert!(r.now.hide > 0, "{:?}", r.changes);
            assert_eq!(r.tried.len(), 1 + ROUNDS * MUTANTS);
            assert!(r.tried.iter().enumerate().all(|(i, a)| !r.tried[..i].contains(a)), "試過的不再試");
        }
        // 每一輪先用 2 個亂數，要重驗才用另外 4 個；兩組不重疊
        assert!(asked.iter().any(|a| a.1 == FIRST) && asked.iter().any(|a| a.1 == CHECK) && FIRST.end <= CHECK.start);
        let (gain, passed) = honest(&runs, world);
        assert!(passed && gain.len() == 6 && gain.iter().all(|g| *g > 0.0));
        // 最後三個：成績照六年平均；不到三個用上線的補
        let some = [Plan { hide: 3, ..Plan::live(0) }, Plan::live(0)];
        let b = best(&some.map(|p| (p, world(&p))));
        assert_eq!(b, [some[0], some[1], Plan::live(1)]);
    }

    #[test]
    fn nothing_better_means_nothing_changes() {
        let runs = evolve(Plan::live(0), 6, |p, _| Ok(p.iter().map(|p| vec![if *p == Plan::live(0) { 0.2 } else { 0.1 }; 6]).collect()), |_| {}).unwrap();
        assert!(runs.iter().all(|r| r.now == Plan::live(0) && r.changes.is_empty()));
        let (gain, passed) = honest(&runs, |_| vec![0.1; 6]);
        assert!(!passed && gain == [0.0; 6]);
    }
}

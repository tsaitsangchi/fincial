//! 想公式、記成績、寫出一代（docs/preregistration/stock_think_live.md 的第 1、2 節）。
//!
//! 第一次先把考過的過程重走一遍（[`retrace`]：5 組亂數從 2012 年起每季想 5,000 個），之後每晚接著想（[`think`]），
//! 新的答案一到就更新每個公式的成績（[`absorb`]）。

use std::collections::HashSet;
use std::sync::Mutex;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_nn::Rng;

use super::evolve::Generation;
use super::formula::Formula;
use super::learn::{Buf, LOOK_AT, Line, MINDS, Mind, RECENT, Session, choose, quarter, z};
use super::store::{Kept, Store, per_quarter};
use crate::stockrank::data::par;

/// 從 2012 年第一季開始想，每季每組幾個（和考試一樣）；每晚每組幾個（一季約 62 個交易日，差不多一樣多）
const START: usize = 8;
const ROUND: usize = 5000;
pub const A_NIGHT: usize = 80;
/// 每一組留下成績最好的幾個。挑的時候只看前 [`LOOK_AT`] 名，多留十倍，名次變動也夠用
const KEEP: usize = 4000;
const SEED: u64 = 20_261_224;
/// 記想過幾個用的
const COUNT: &str = "tried";

/// 一組的公式依成績由好到壞（`until`：第幾季以前算過完了）；一樣好的先想到的在前
fn order(kept: &[Kept], days: &[u32], until: usize) -> Vec<(f64, usize)> {
    let mut v: Vec<(f64, usize)> = kept.iter().enumerate().map(|(k, t)| (z(&t.sums, days, until).abs(), k)).collect();
    v.sort_by(|a, b| b.0.total_cmp(&a.0).then(kept[a.1].seq.cmp(&kept[b.1].seq)));
    v
}

/// 只留最好的 [`KEEP`] 個，照想到的順序
fn prune(kept: &mut Vec<Kept>, days: &[u32], until: usize) {
    if kept.len() <= KEEP {
        return;
    }
    let good: HashSet<usize> = order(kept, days, until).into_iter().take(KEEP).map(|x| x.1).collect();
    let mut k = 0;
    kept.retain(|_| {
        k += 1;
        good.contains(&(k - 1))
    });
}

fn sums(sessions: &[&Session], f: &Formula, quarters: usize, buf: &mut Buf) -> Vec<f64> {
    let mut v = vec![0.0; quarters];
    sessions.iter().for_each(|s| v[s.quarter] += s.ic(f, buf));
    v
}

/// 站在 `at` 那天，考過的過程想到的公式：每一組留下來的、想過幾個。`sessions`：由早到晚
pub fn retrace(sessions: &[Session], clues: usize, at: NaiveDate, threads: usize) -> Result<Vec<(Vec<Kept>, usize)>> {
    let seen: Vec<&Session> = sessions.iter().filter(|s| s.seen(at)).collect();
    let (now, quarters) = (quarter(at), seen.iter().map(|s| s.quarter).max().context("沒有考試日")? + 1);
    let mut days = vec![0u32; quarters];
    seen.iter().for_each(|s| days[s.quarter] += 1);
    let cols: Vec<u16> = (0..u16::try_from(clues)?).collect();
    let rounds = now + 1 - START;
    let jobs: Vec<(usize, usize, Vec<Formula>)> = (0..MINDS)
        .flat_map(|mind| {
            let (mut rng, mut had) = (Rng::new(SEED * 10 + mind as u64), HashSet::new());
            let all: Vec<Formula> = std::iter::repeat_with(|| Formula::random(&mut rng, &cols)).filter(|f| had.insert(*f)).take(ROUND * rounds).collect();
            all.chunks(ROUND / 5).enumerate().map(|(k, c)| (mind, k * (ROUND / 5), c.to_vec())).collect::<Vec<_>>()
        })
        .collect();
    let best: Vec<Mutex<Vec<Kept>>> = (0..MINDS).map(|_| Mutex::new(Vec::new())).collect();
    par(threads, &jobs, || Ok(Buf::default()), |buf, (mind, from, fs)| {
        let mut v: Vec<Kept> = fs.iter().enumerate().map(|(k, f)| Kept { seq: (from + k) as i64, f: *f, sums: sums(&seen, f, quarters, buf) }).collect();
        let mut all = best[*mind].lock().expect("沒有執行緒出錯");
        all.append(&mut v);
        if all.len() >= 2 * KEEP {
            prune(&mut all, &days, now);
        }
        Ok(())
    })?;
    Ok(best
        .into_iter()
        .map(|b| {
            let mut v = b.into_inner().expect("沒有執行緒出錯");
            prune(&mut v, &days, now);
            v.sort_by_key(|k| k.seq);
            (v, ROUND * rounds)
        })
        .collect())
}

/// 站在 `at` 那天寫出一代的公式和係數：每一組從自己留下來的公式裡挑，用那天看得到的全部答案算
pub fn minds(store: &Store, kept: &[Vec<Kept>], at: NaiveDate) -> Result<Vec<Mind>> {
    let seen = store.seen(at)?;
    ensure!(seen.len() >= RECENT, "考試日只有 {} 個", seen.len());
    let mut recent: Vec<Session> = Vec::new();
    store.each(seen[seen.len() - RECENT..].iter().copied(), |s| recent.push(s))?;
    let recent: Vec<&Session> = recent.iter().collect();
    let days = per_quarter(&seen.iter().map(|d| (*d, true)).collect::<Vec<_>>());
    let mut lines: Vec<Line> = kept
        .iter()
        .map(|k| {
            let best: Vec<Formula> = order(k, &days, quarter(at)).into_iter().take(LOOK_AT).map(|x| k[x.1].f).collect();
            Line::new(choose(&best, &recent))
        })
        .collect();
    let mut buf = Buf::default();
    store.each(seen, |s| lines.iter_mut().for_each(|l| l.add(&s, &mut buf)))?;
    Ok(lines.into_iter().map(Line::solve).collect())
}

/// 用到 `at` 為止的答案寫出第 `number` 代（還沒存）
pub fn generation(store: &Store, number: u32, at: NaiveDate, why: String) -> Result<Generation> {
    let kept: Vec<Vec<Kept>> = (0..MINDS).map(|k| store.kept(k)).collect::<Result<_>>()?;
    let seen = store.seen(at)?;
    Ok(Generation {
        number,
        born: at,
        through: *seen.last().context("還沒有考試日")?,
        days: seen.len(),
        tried: tried(store)?.iter().sum(),
        why,
        minds: minds(store, &kept, at)?,
        from: None,
        to: None,
        ended: None,
    })
}

/// 每一組想過幾個
pub fn tried(store: &Store) -> Result<Vec<usize>> {
    Ok(store.get(COUNT)?.unwrap_or_default())
}

/// 存重走一遍的結果
pub fn start(store: &Store, v: Vec<(Vec<Kept>, usize)>) -> Result<()> {
    store.set(COUNT, &v.iter().map(|x| x.1).collect::<Vec<_>>())?;
    v.iter().enumerate().try_for_each(|(k, (kept, _))| store.keep(k, kept))
}

/// 新的考試日答案齊了：留下來的每個公式都加上那天的成績。`fresh` 還沒有算過
pub fn absorb(store: &Store, fresh: &[NaiveDate]) -> Result<()> {
    if fresh.is_empty() {
        return Ok(());
    }
    let mut new: Vec<Session> = Vec::new();
    store.each(fresh.iter().copied(), |s| new.push(s))?;
    let mut buf = Buf::default();
    for mind in 0..MINDS {
        let mut kept = store.kept(mind)?;
        for s in &new {
            for k in &mut kept {
                if k.sums.len() <= s.quarter {
                    k.sums.resize(s.quarter + 1, 0.0);
                }
                k.sums[s.quarter] += s.ic(&k.f, &mut buf);
            }
        }
        store.keep(mind, &kept)?;
    }
    Ok(())
}

/// 每一組想 [`A_NIGHT`] 個新公式，用全部看得到的答案打分數，好的留下。回傳想了幾個、進了各組前 [`LOOK_AT`] 名的有幾個
pub fn think(store: &Store, clues: usize, at: NaiveDate) -> Result<(usize, usize)> {
    let cols: Vec<u16> = (0..u16::try_from(clues)?).collect();
    let mut count = tried(store)?;
    ensure!(count.len() == MINDS, "還沒有重走過考試的過程（先跑 fincial stock-think import）");
    let seen: Vec<NaiveDate> = store.dates()?.into_iter().filter(|d| d.1).map(|d| d.0).collect();
    let days = per_quarter(&seen.iter().map(|d| (*d, true)).collect::<Vec<_>>());
    let mut kept: Vec<Vec<Kept>> = (0..MINDS).map(|k| store.kept(k)).collect::<Result<_>>()?;
    let mut new: Vec<Vec<Kept>> = kept
        .iter()
        .enumerate()
        .map(|(mind, old)| {
            let mut had: HashSet<Formula> = old.iter().map(|k| k.f).collect();
            // 每晚一個自己的種子：同一晚重跑想到的一樣
            let mut rng = Rng::new((SEED + at.num_days_from_ce() as u64) * 100 + mind as u64);
            std::iter::repeat_with(|| Formula::random(&mut rng, &cols))
                .filter(|f| had.insert(*f))
                .take(A_NIGHT)
                .enumerate()
                .map(|(k, f)| Kept { seq: (count[mind] + k) as i64, f, sums: vec![0.0; days.len()] })
                .collect()
        })
        .collect();
    let mut buf = Buf::default();
    store.each(seen, |s| new.iter_mut().flatten().for_each(|k| k.sums[s.quarter] += s.ic(&k.f, &mut buf)))?;
    let mut good = 0;
    for (mind, (old, new)) in kept.iter_mut().zip(new).enumerate() {
        let first = count[mind] as i64;
        count[mind] += new.len();
        old.extend(new);
        good += order(old, &days, quarter(at)).into_iter().take(LOOK_AT).filter(|x| old[x.1].seq >= first).count();
        prune(old, &days, quarter(at));
        store.keep(mind, old)?;
    }
    store.set(COUNT, &count)?;
    Ok((MINDS * A_NIGHT, good))
}

#[cfg(test)]
mod tests {
    use super::super::learn::tests::{d, made_up};
    use super::super::store::Day;
    use super::*;

    /// 2010 年起每 7 天一個考試日，6 個線索，第 0 個（反過來）有用
    fn world(n: u64) -> Store {
        let s = Store::memory();
        for k in 0..n {
            let date = d("2010-01-04") + chrono::Days::new(7 * k);
            let (block, base, m, answers) = made_up(k + 1, 6, date, date + chrono::Days::new(28));
            let day = Day { date, sids: (0..block.n).map(|k| k.to_string()).collect(), base, m, state: [0.0; 3], block, answers, done: true };
            s.put(&day, "").unwrap();
        }
        s
    }

    fn all(s: &Store) -> Vec<Session> {
        let mut v = Vec::new();
        s.each(s.dates().unwrap().into_iter().map(|d| d.0), |x| v.push(x)).unwrap();
        v
    }

    #[test]
    fn the_retraced_past_does_not_know_the_future() {
        let s = world(160);
        let (sessions, at) = (all(&s), d("2012-04-01"));
        let a = retrace(&sessions, 6, at, 4).unwrap();
        assert_eq!((a.len(), a[0].1, a[0].0.len()), (5, 10_000, KEEP), "2012 年第一、二季各想一輪");
        // 把看不到的答案改掉，結果不變
        let mut other = world(160);
        other.scramble_after(at);
        let b = retrace(&all(&other), 6, at, 3).unwrap();
        assert!(a == b, "用到了以後的答案");
        assert_eq!(minds(&s, &a.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), at).unwrap(), minds(&other, &b.iter().map(|x| x.0.clone()).collect::<Vec<_>>(), at).unwrap());
    }

    #[test]
    fn nights_carry_on_from_there() {
        let s = world(150);
        // 第 150 天（11-12）的答案 28 天後（12-10）才知道：這一天晚上 150 天都看得到
        let at = d("2012-12-11");
        start(&s, retrace(&all(&s), 6, at, 4).unwrap()).unwrap();
        let (n, good) = think(&s, 6, at).unwrap();
        assert!(n == 400 && good <= 400);
        assert_eq!(tried(&s).unwrap(), [4 * 5000 + 80; 5]);
        let g = generation(&s, 1, at, "第一代".into()).unwrap();
        assert_eq!((g.minds.len(), g.days, g.tried), (5, 150, 5 * 20_080));
        assert_eq!(generation(&s, 1, d("2012-12-10"), String::new()).unwrap().days, 149, "最後一天的答案還沒知道");
        // 用到有用的線索：第 0 個
        assert!(g.minds.iter().all(|m| m.formulas.iter().any(|f| f.a.0 == 0 || f.op > 0 && f.b.0 == 0)));
        // 新的一天答案齊了：成績加上那一天，等於從頭算
        let new = d("2010-01-04") + chrono::Days::new(7 * 150);
        let (block, base, m, answers) = made_up(151, 6, new, new + chrono::Days::new(28));
        s.put(&Day { date: new, sids: (0..60).map(|k| k.to_string()).collect(), base, m, state: [0.0; 3], block, answers, done: true }, "").unwrap();
        absorb(&s, &[new]).unwrap();
        let (kept, sessions) = (s.kept(2).unwrap(), all(&s));
        let v: Vec<&Session> = sessions.iter().collect();
        for k in kept.iter().step_by(701) {
            let whole = sums(&v, &k.f, k.sums.len(), &mut Buf::default());
            assert!(whole.iter().zip(&k.sums).all(|(a, b)| (a - b).abs() < 1e-9), "{:?}", k.f);
        }
    }
}

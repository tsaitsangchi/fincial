//! 前 300 名的第二次登記（docs/preregistration/stock_range_300_repair.md，2026-12-23 看結果之前寫好）：
//! 「平常會動多少」多扣一點（λ）、續看到前幾名放寬。兩個設定只用 2010–2015 年交互、多次驗證；2016–2026 年只考一次。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockrank::data::{Dataset, par};
use fincial_app::stockrank::keep::{follow, moved};
use fincial_app::stockrank::lists::{MIN_STOCKS, N};
use fincial_app::stockrank::live::LAMBDA;
use fincial_app::stockrank::model::flatten;
use serde_json::{Value, json};

use super::{Kind, Marks, Model, NETS, Part, SEED, TREES, blend, listing, load, marks, num, ones, parts, read_votes, save_items, scores, vote_file, wide_gates, wide_rank, widen, years};

const OUT: &str = "data/stock_range_300_repair.json";
/// 兩個設定的候選，兩兩交互
pub const LAMBDAS: [f64; 6] = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0];
pub const KEEPS: [usize; 6] = [15, 20, 25, 30, 35, 40];
/// 第一次考試的設定（比較的基準）：λ 0.5、前 20 名
const FIRST: (usize, usize) = (0, 1);
/// 第二輪驗幾次、每次用幾個網路、幾片森林、留下幾成的股票
const DRAWS: usize = 200;
const USE_NETS: usize = 8;
const USE_TREES: usize = 5;
const USE_STOCKS: f64 = 0.9;

/// 三件事：看好名單的平常幅度是範圍平均的幾倍、換股次數剩幾成、名單的上漲比例（兩邊平均）比基準多多少
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Got {
    pub m: f64,
    pub swaps: f64,
    pub up: f64,
}

/// 目標（挑設定用，留了餘地）和及格（驗的時候用）
const AIM: Got = Got { m: 0.90, swaps: 0.55, up: -0.005 };
const PASS: Got = Got { m: 0.857, swaps: 0.60, up: -0.005 };

impl Got {
    fn meets(&self, t: &Got) -> [bool; 3] {
        [self.m >= t.m, self.swaps <= t.swaps, self.up > t.up]
    }

    fn ok(&self, t: &Got) -> bool {
        self.meets(t).iter().all(|x| *x)
    }
}

/// 一檔股票的一天：`raw` 是還沒扣平常波動的分數
#[derive(Debug, Clone, Copy)]
pub struct Stock {
    pub sid: u32,
    pub raw: f64,
    pub m: f64,
    /// 一個月後的漲跌（還不知道是 NaN）
    pub ret: f64,
}

pub struct Session {
    pub date: NaiveDate,
    pub stocks: Vec<Stock>,
}

/// 一天在一組設定下的結果
#[derive(Debug, Clone, Copy)]
pub struct Seen {
    year: i32,
    m: f64,
    /// 手上的 10 檔：（看好的上漲比例 − 不看好的）÷ 2
    up: f64,
    /// 換了幾檔：天天換成前 10 名、掉出前幾名才換
    swaps: [usize; 2],
}

/// 照順序走過每一天。每一天用 `lambda` 扣掉平常波動再排名，手上的掉出前 `keep` 名才換
pub fn play(days: &[Session], lambda: f64, keep: usize) -> Vec<Seen> {
    let mut held: [[Vec<u32>; 2]; 2] = Default::default(); // [看好、不看好][天天換、有緩衝]
    let mut out = Vec::with_capacity(days.len());
    for (t, day) in days.iter().enumerate() {
        let m: Vec<f64> = day.stocks.iter().map(|s| s.m).collect();
        let mut score: Vec<f64> = day.stocks.iter().map(|s| s.raw).collect();
        flatten(&mut score, &m, lambda);
        let mut order: Vec<usize> = (0..score.len()).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then(day.stocks[a].sid.cmp(&day.stocks[b].sid)));
        let mut ids: Vec<u32> = order.iter().map(|&i| day.stocks[i].sid).collect();
        let up: HashMap<u32, f64> = day.stocks.iter().filter(|s| s.ret.is_finite()).map(|s| (s.sid, f64::from(u8::from(s.ret > 0.0)))).collect();
        let (mut swaps, mut side) = ([0; 2], [f64::NAN; 2]);
        for (k, held) in held.iter_mut().enumerate() {
            if k == 1 {
                ids.reverse();
            }
            for (j, width) in [N, keep].into_iter().enumerate() {
                let now = follow(&held[j], &ids, width);
                if t > 0 {
                    swaps[j] += moved(&held[j], &now);
                }
                held[j] = now;
            }
            let known: Vec<f64> = held[1].iter().filter_map(|s| up.get(s).copied()).collect();
            side[k] = known.iter().sum::<f64>() / known.len() as f64;
        }
        // 名單的平常幅度：和正式考試一樣，結果知道的裡面最前面 10 檔
        let known: Vec<f64> = order.iter().filter(|&&i| day.stocks[i].ret.is_finite()).map(|&i| day.stocks[i].m).collect();
        let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
        let ratio = if known.len() < MIN_STOCKS { f64::NAN } else { mean(&known[..N]) / mean(&known) };
        out.push(Seen { year: day.date.year(), m: ratio, up: (side[0] - side[1]) / 2.0, swaps });
    }
    out
}

/// 幾個年份合起來（`base` 是基準的設定在同樣的日子）
fn sum(v: &[Seen], base: &[Seen], pick: impl Fn(i32) -> bool) -> Got {
    let mean = |x: Vec<f64>| x.iter().sum::<f64>() / x.len() as f64;
    let on: Vec<(&Seen, &Seen)> = v.iter().zip(base).filter(|(a, _)| pick(a.year)).collect();
    let n = |k: usize| on.iter().map(|(a, _)| a.swaps[k]).sum::<usize>() as f64;
    Got {
        m: mean(on.iter().map(|(a, _)| a.m).filter(|x| x.is_finite()).collect()),
        swaps: n(1) / n(0),
        up: mean(on.iter().map(|(a, b)| a.up - b.up).filter(|x| x.is_finite()).collect()),
    }
}

type Grid = BTreeMap<(usize, usize), Vec<Seen>>;

fn grid(days: &[Session], pairs: &[(usize, usize)], threads: usize) -> Result<Grid> {
    let got = par(threads, pairs, || Ok(()), |(), &(l, k)| Ok(play(days, LAMBDAS[l], KEEPS[k])))?;
    Ok(pairs.iter().copied().zip(got).collect())
}

/// 三個目標都到的裡面改動最小的：先看 λ 最小，再看名次最少
fn choose(g: &Grid, pick: impl Fn(i32) -> bool + Copy) -> Option<(usize, usize)> {
    g.iter().find(|(_, v)| sum(v, &g[&FIRST], pick).ok(&AIM)).map(|(k, _)| *k)
}

/// 設計的年份：每一段（半年）每一票的分數，和哪些列在前 300 名裡
struct Votes {
    part: Part,
    keep: Vec<usize>,
    nets: Vec<Vec<f64>>,
    trees: Vec<Vec<f64>>,
}

fn sessions(data: &Dataset, votes: &[Votes], nets: &[usize], trees: &[usize], gone: &HashSet<u32>) -> Vec<Session> {
    let mut out: Vec<Session> = Vec::new();
    for v in votes {
        let keep: Vec<usize> = v.keep.iter().copied().filter(|&k| !gone.contains(&data.rows[v.part.rows[k] as usize].sid)).collect();
        let some = |all: &[Vec<f64>], who: &[usize]| -> Vec<Vec<f64>> { who.iter().map(|&i| all[i].clone()).collect() };
        let score = blend(data, &v.part.rows, &keep, &some(&v.nets, nets), &some(&v.trees, trees), 0.0);
        for (&k, raw) in keep.iter().zip(score) {
            let r = &data.rows[v.part.rows[k] as usize];
            let date = data.days[r.day as usize];
            if out.last().is_none_or(|s| s.date != date) {
                out.push(Session { date, stocks: Vec::new() });
            }
            out.last_mut().expect("剛放的").stocks.push(Stock { sid: r.sid, raw, m: f64::from(r.m), ret: f64::from(r.ret) });
        }
    }
    out
}

/// 隨機挑 `n` 個（`from` 個裡面）
pub fn some_of(n: usize, from: usize, x: &mut u64) -> Vec<usize> {
    let mut v: Vec<(u64, usize)> = (0..from).map(|i| (next(x), i)).collect();
    v.sort_unstable();
    let mut v: Vec<usize> = v.into_iter().take(n).map(|p| p.1).collect();
    v.sort_unstable();
    v
}

/// 小亂數（splitmix64）
fn next(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn show((l, k): (usize, usize)) -> String {
    format!("λ {:.1}、前 {} 名", LAMBDAS[l], KEEPS[k])
}

fn text(g: &Got) -> String {
    format!("平常幅度 {:.3} 倍、換股剩 {:.1}%、上漲比例 {:+.2} 點", g.m, g.swaps * 100.0, g.up * 100.0)
}

/// 設計：36 組交互；藏兩年的 15 種；換掉模型和股票的 200 次。沒過就把常常沒到的那個設定往上一格，最多三次
pub fn design(work: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let wide = wide_rank(&data, work, "early")?;
    let dir = work.join("votes_early");
    let votes: Vec<Votes> = parts(&data, &wide, years("early")?)
        .into_iter()
        .map(|p| {
            let all = |kind: Kind| (0..kind.count()).map(|k| read_votes(&vote_file(&dir, &p, kind, k, p.half), p.rows.len())).collect::<Result<Vec<_>>>();
            let (nets, trees) = (all(Kind::Net)?, all(Kind::Tree)?);
            let keep = (0..p.rows.len()).filter(|&k| wide[p.rows[k] as usize] > 0).collect();
            Ok(Votes { keep, nets, trees, part: p })
        })
        .collect::<Result<_>>()?;
    let every = |n: usize| (0..n).collect::<Vec<usize>>();
    let days = sessions(&data, &votes, &every(NETS), &every(TREES), &HashSet::new());
    ensure!(days.iter().all(|d| d.date.year() < 2016), "只能看 2010–2015");
    // 每一筆存起來（還沒扣平常波動的分數），要再看細節時用；只有 2010–2015 年
    let mut csv = String::from("date,sid,raw,m,ret\n");
    for (d, s) in days.iter().flat_map(|d| d.stocks.iter().map(move |s| (d, s))) {
        csv.push_str(&format!("{},{},{},{},{}\n", d.date, data.sids[s.sid as usize], s.raw, s.m, s.ret.exp_m1()));
    }
    std::fs::write(work.join("early_repair.csv"), csv)?;
    let pairs: Vec<(usize, usize)> = (0..LAMBDAS.len()).flat_map(|l| (0..KEEPS.len()).map(move |k| (l, k))).collect();
    let g = grid(&days, &pairs, threads)?;
    println!("2010–2015 年 {} 個日子，每天平均 {:.0} 檔。36 組交互（基準：{}）：", days.len(), days.iter().map(|d| d.stocks.len()).sum::<usize>() as f64 / days.len() as f64, show(FIRST));
    for (p, v) in &g {
        let got = sum(v, &g[&FIRST], |_| true);
        println!("  {}：{}{}", show(*p), text(&got), if got.ok(&AIM) { "  ← 三個目標都到" } else { "" });
    }
    let first = choose(&g, |_| true).context("沒有一組三個目標都到")?;
    println!("六年一起挑：{}", show(first));

    let mut bump = (0, 0);
    let mut rounds = Vec::new();
    let mut done = None;
    for round in 1..=3 {
        let up = |p: (usize, usize)| ((p.0 + bump.0).min(LAMBDAS.len() - 1), (p.1 + bump.1).min(KEEPS.len() - 1));
        // 第一輪：藏兩年
        let mut missed = [0usize; 3];
        let (mut splits, mut good) = (Vec::new(), 0);
        for a in 2010..2016 {
            for b in a + 1..2016 {
                let hidden = move |y: i32| y == a || y == b;
                let Some(p) = choose(&g, |y| !hidden(y)).map(up) else {
                    splits.push(json!({ "hidden": [a, b], "chosen": null, "ok": false }));
                    continue;
                };
                let got = sum(&g[&p], &g[&FIRST], hidden);
                let ok = got.ok(&PASS);
                got.meets(&PASS).iter().zip(&mut missed).for_each(|(m, n)| *n += usize::from(!m));
                good += usize::from(ok);
                println!("  第 {round} 次・藏 {a}、{b}：挑到 {}；藏起來的兩年 {} {}", show(p), text(&got), if ok { "✔" } else { "✘" });
                splits.push(json!({ "hidden": [a, b], "chosen": [LAMBDAS[p.0], KEEPS[p.1]], "m": got.m, "swaps": got.swaps, "up": got.up, "ok": ok }));
            }
        }
        // 第二輪：換掉模型和股票
        let p = up(first);
        let sids: Vec<u32> = votes.iter().flat_map(|v| v.keep.iter().map(|&k| data.rows[v.part.rows[k] as usize].sid)).collect::<std::collections::BTreeSet<_>>().into_iter().collect();
        let draws: Vec<u64> = (0..DRAWS as u64).map(|i| SEED + 1000 * round as u64 + i).collect();
        let got: Vec<Got> = par(threads, &draws, || Ok(()), |(), &seed| {
            let mut x = seed;
            let (nets, trees) = (some_of(USE_NETS, NETS, &mut x), some_of(USE_TREES, TREES, &mut x));
            let left: HashSet<usize> = some_of((sids.len() as f64 * USE_STOCKS).round() as usize, sids.len(), &mut x).into_iter().collect();
            let gone: HashSet<u32> = (0..sids.len()).filter(|i| !left.contains(i)).map(|i| sids[i]).collect();
            let d = sessions(&data, &votes, &nets, &trees, &gone);
            Ok(sum(&play(&d, LAMBDAS[p.0], KEEPS[p.1]), &play(&d, LAMBDAS[FIRST.0], KEEPS[FIRST.1]), |_| true))
        })?;
        let share = got.iter().filter(|g| g.ok(&PASS)).count() as f64 / got.len() as f64;
        got.iter().for_each(|g| g.meets(&PASS).iter().zip(&mut missed).for_each(|(m, n)| *n += usize::from(!m)));
        let range = |f: &dyn Fn(&Got) -> f64| {
            let mut v: Vec<f64> = got.iter().map(f).collect();
            v.sort_by(f64::total_cmp);
            [v[0], v[v.len() / 2], v[v.len() - 1]]
        };
        let (m, s, u) = (range(&|g| g.m), range(&|g| g.swaps), range(&|g| g.up));
        println!("  第 {round} 次・{} 換掉模型和股票 {DRAWS} 次：驗過 {:.0}%；最低／中間／最高 平常幅度 {:.3}／{:.3}／{:.3}、換股剩 {:.1}／{:.1}／{:.1}%、上漲比例 {:+.2}／{:+.2}／{:+.2} 點", show(p), share * 100.0,
            m[0], m[1], m[2], s[0] * 100.0, s[1] * 100.0, s[2] * 100.0, u[0] * 100.0, u[1] * 100.0, u[2] * 100.0);
        let passed = good >= 12 && share >= 0.9;
        println!("  第 {round} 次：藏兩年 15 種驗過 {good} 種、換模型和股票驗過 {:.0}% → {}", share * 100.0, if passed { "可以去考" } else { "還不行" });
        rounds.push(json!({ "round": round, "setting": [LAMBDAS[p.0], KEEPS[p.1]], "splits": splits, "splits_ok": good, "draws": DRAWS, "draws_ok": share, "m": m, "swaps": s, "up": u, "missed": missed, "passed": passed }));
        if passed {
            done = Some(p);
            break;
        }
        // 哪一個目標常常沒到，那個設定往上一格（命中率不能靠往上修）
        if missed[0] >= missed[1] && missed[0] > 0 {
            bump.0 += 1;
        } else if missed[1] > 0 {
            bump.1 += 1;
        } else {
            break;
        }
    }
    let table: Vec<Value> = g.iter().map(|(p, v)| { let t = sum(v, &g[&FIRST], |_| true); json!({ "lambda": LAMBDAS[p.0], "keep": KEEPS[p.1], "m": t.m, "swaps": t.swaps, "up": t.up }) }).collect();
    let out = json!({
        "plan": "docs/preregistration/stock_range_300_repair.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "days": days.len(), "grid": table, "rounds": rounds,
        "passed": done.is_some(), "lambda": done.map(|p| LAMBDAS[p.0]), "keep": done.map(|p| KEEPS[p.1]),
    });
    std::fs::write(work.join("repair.json"), serde_json::to_string_pretty(&out)?)?;
    println!("{}", done.map_or("沒有驗過，不去考".into(), |p| format!("定案：{}", show(p))));
    Ok(())
}

/// 正式考試：定案的設定，2016–2026 年只算一次
pub fn exam(work: &Path) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let plan: Value = serde_json::from_str(&std::fs::read_to_string(work.join("repair.json")).context("設定還沒定案")?)?;
    ensure!(plan["passed"] == true, "設定沒有驗過，不能去考");
    let lambda = num(&plan, "lambda");
    ensure!(lambda.is_finite(), "沒有 λ");
    let data = load(work)?;
    let wide = wide_rank(&data, work, "final")?;
    let (span, dir) = (years("final")?, work.join("votes_final"));
    let score = |inside: bool, lambda: f64| scores(&data, &wide, &dir, span.clone(), Model::Now, inside, lambda);
    let (now, before, new) = (score(false, LAMBDA)?, score(true, LAMBDA)?, score(true, lambda)?);
    let (panel, range) = (listing(&data, &span, |i| data.rows[i].panel), listing(&data, &span, |i| wide[i] > 0));
    save_items(&work.join("final_repair.csv"), &data, &range, &new, &super::places(&data, &panel, &now), &wide)?;
    let by_date: HashMap<NaiveDate, &(NaiveDate, Vec<usize>)> = range.iter().map(|l| (l.0, l)).collect();
    let pairs = |old: &[f64], from: &[(NaiveDate, Vec<usize>)]| -> Vec<(NaiveDate, Marks, Marks)> {
        from.iter().filter_map(|l| Some((l.0, marks(&ones(&data, l, old))?, marks(&ones(&data, by_date.get(&l.0)?, &new))?))).collect()
    };
    let (vs_now, vs_first) = (widen(&pairs(&now, &panel)), widen(&pairs(&before, &range)));
    let mut gates = wide_gates(&vs_now).to_vec();
    gates.push(num(&vs_first["up"], "mean") > -0.005);
    let passed = gates.iter().all(|g| *g);
    let v = json!({
        "plan": "docs/preregistration/stock_range_300_repair.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "lambda": lambda, "keep": plan["keep"],
        "wide_vs_now": vs_now, "vs_first": vs_first, "gates": gates, "list_passed": passed,
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&v)?)?;
    super::report_range(&v["wide_vs_now"], &format!("前 300 名、λ {lambda}"));
    let f = &v["vs_first"];
    println!("和第一次的前 300 名（λ {LAMBDA}）比：上漲比例 {:+.2} 點（看好 {:+.2}、不看好 {:+.2}）；平常幅度 {:.3} → {:.3}", num(&f["up"], "mean") * 100.0, num(&f["up_top"], "mean") * 100.0, num(&f["up_bottom"], "mean") * 100.0,
        f["all"]["now"]["m_ratio"][0].as_f64().unwrap_or(f64::NAN), f["all"]["new"]["m_ratio"][0].as_f64().unwrap_or(f64::NAN));
    println!("R1 六個條件 {} → {}", v["gates"], if passed { "名單這一關過" } else { "沒過" });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn session(day: u32, stocks: Vec<Stock>) -> Session {
        Session { date: NaiveDate::from_ymd_opt(2012, 1 + day / 28, 1 + day % 28).unwrap(), stocks }
    }

    /// 60 檔：分數照代號由高到低；平常幅度也跟著代號變大（前面的都不太動）
    fn quiet_first() -> Vec<Stock> {
        (0..60).map(|k| Stock { sid: k, raw: -f64::from(k), m: 0.05 + f64::from(k) * 0.002, ret: if k < 10 { 0.1 } else { -0.1 } }).collect()
    }

    #[test]
    fn taking_out_more_of_the_usual_move_picks_livelier_stocks() {
        let day = [session(0, quiet_first())];
        let m = |lambda: f64| play(&day, lambda, 20)[0].m;
        // 分數和平常幅度的名次完全同一條線：扣一半還是同樣的順序，全扣掉就看不出高低（只剩代號的順序）
        assert!((m(0.5) - (0.05 + 4.5 * 0.002) / (0.05 + 29.5 * 0.002)).abs() < 1e-9);
        // 分數有一部分和平常幅度無關：扣得越多，看好名單越會動（40 天平均）
        let mut x = 3;
        let days: Vec<Session> = (0..40)
            .map(|d| session(d, quiet_first().into_iter().map(|s| Stock { raw: s.raw + 40.0 * (next(&mut x) % 1000) as f64 / 1000.0, ..s }).collect()))
            .collect();
        let at = |lambda: f64| play(&days, lambda, 20).iter().map(|s| s.m).sum::<f64>() / 40.0;
        assert!(at(0.5) + 0.05 < at(0.8) && at(0.8) + 0.02 < at(1.0), "{} {} {}", at(0.5), at(0.8), at(1.0));
    }

    #[test]
    fn a_wider_buffer_swaps_less() {
        // 每天把第 1 名丟到第 25 名
        let mut ids: Vec<u32> = (0..60).collect();
        let days: Vec<Session> = (0..30)
            .map(|d| {
                let first = ids.remove(0);
                ids.insert(24, first);
                session(d, ids.iter().enumerate().map(|(i, &sid)| Stock { sid, raw: -(i as f64), m: 0.1, ret: 0.1 }).collect())
            })
            .collect();
        let n = |keep: usize| play(&days, 0.5, keep).iter().map(|s| s.swaps[1]).sum::<usize>();
        let every = play(&days, 0.5, 10).iter().map(|s| s.swaps[0]).sum::<usize>();
        assert!(n(10) == every && n(20) == every && n(30) < n(20), "{every} {} {}", n(20), n(30));
        // 平常幅度全部一樣：扣不扣都一樣
        assert_eq!(play(&days, 1.0, 20).iter().map(|s| s.swaps[0]).sum::<usize>(), every);
    }

    #[test]
    fn the_smallest_change_that_reaches_all_three_is_chosen() {
        let seen = |m: f64, up: f64, new: usize| vec![Seen { year: 2010, m, up, swaps: [100, new] }, Seen { year: 2011, m, up, swaps: [100, new] }];
        let mut g = Grid::new();
        for l in 0..6 {
            for k in 0..6 {
                g.insert((l, k), seen(0.8 + 0.04 * l as f64, 0.1, 90 - 12 * k));
            }
        }
        // λ 要到第 4 個（0.92）、名次要到第 4 個（54%）
        assert_eq!(choose(&g, |_| true), Some((3, 3)));
        // 那一組命中率掉太多：往後找
        g.insert((3, 3), seen(0.92, 0.09, 54));
        assert_eq!(choose(&g, |_| true), Some((3, 4)));
        let got = sum(&g[&(3, 4)], &g[&FIRST], |y| y == 2011);
        assert!((got.m - 0.92).abs() < 1e-12 && (got.swaps - 0.42).abs() < 1e-12 && got.up.abs() < 1e-12);
        assert_eq!(Got { m: 0.86, swaps: 0.61, up: -0.001 }.meets(&PASS), [true, false, true]);
    }

    #[test]
    fn draws_are_repeatable_and_have_the_right_size() {
        let (mut a, mut b) = (7, 7);
        let v = some_of(8, 15, &mut a);
        assert_eq!((v.len(), &v), (8, &some_of(8, 15, &mut b)));
        assert!(v.windows(2).all(|w| w[0] < w[1]) && v[7] < 15);
        assert_ne!(v, some_of(8, 15, &mut a), "下一次不一樣");
    }
}

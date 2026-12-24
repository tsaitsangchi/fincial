//! 個股排名：小神經網路加上提升樹一起投票（docs/preregistration/stock_rank_trees.md，2026-12-22 事先登記）。
//!
//! ```text
//! cargo build --offline --release -p fincial-cli --example stock_rank_trees
//! target/release/examples/stock_rank_trees pick  --work <暫存資料夾>   # 第一關：只看 2010–2015
//! target/release/examples/stock_rank_trees speed --work <暫存資料夾>   # 只量第二關要跑多久，不算成績
//! target/release/examples/stock_rank_trees final --work <暫存資料夾>   # 第二關：2016–2026 只跑一次
//! target/release/examples/stock_rank_trees scores --work <暫存資料夾>  # 上線的做法 2010–2026 每一列的分數（個股燈號的檢驗用）
//! target/release/examples/stock_rank_trees check --work <暫存資料夾> [--from 2026-07-01]  # 上線的程式和第二關的分數逐筆核對
//! ```
//! 暫存資料夾裡要有 `stock_rank_ai_core data` 建好的 rank_data.bin。

use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use chrono::{Datelike, Months, NaiveDate};
use fincial_app::stockrank::data::{by_day, new_year, par, Dataset, Fold, Row, N_SHAPE, WIDTH};
use fincial_app::stockrank::lists::{Compared, Day, Item};
use fincial_app::stockrank::live::{Model, LAMBDA, RECIPES};
use fincial_app::stockrank::model::{average, daily_corr, fit, neutralize, rank_corr, standardize, Ask, FINAL_SEEDS, SEED};
use fincial_nn::trees::{Bins, Config, Forest};
use serde_json::{json, Value};

const PICKED: &str = "data/stock_rank_trees_recipe.json";
const OUT: &str = "data/stock_rank_trees.json";
const DEV: Range<i32> = 2010..2016;
const FINAL: Range<i32> = 2016..2027;

const DEPTH: [usize; 3] = [3, 4, 6];
const LR: [f64; 2] = [0.03, 0.1];
const MIN_LEAF: [f64; 2] = [300.0, 2000.0];
const COLS: [f64; 2] = [0.3, 1.0];
const TREES: [usize; 4] = [50, 100, 200, 400];
const BEST: usize = 3;
const TREE_SEEDS: u64 = 3;
const COLD: f32 = 0.5;
const WEIGHTS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
/// 每一欄最多幾個分界（另外加上 0 的兩邊）
const N_CUTS: usize = 64;

fn load(work: &Path) -> Result<Dataset> {
    Dataset::load(&work.join("rank_data.bin"))
}

/// 分界：2010 年以前的例子排成 64 等份；剛好 0 的自己一格
fn cuts(data: &Dataset) -> Vec<Vec<f32>> {
    let n = data.rows.partition_point(|r| data.days[r.day as usize] < new_year(DEV.start));
    (0..WIDTH)
        .map(|c| {
            let mut v: Vec<f32> = (0..n).map(|i| data.x[i * WIDTH + c]).filter(|v| *v != 0.0).collect();
            v.sort_by(f32::total_cmp);
            let mut cut: Vec<f32> = if v.is_empty() { Vec::new() } else { (1..N_CUTS).map(|k| v[k * v.len() / N_CUTS]).collect() };
            cut.extend([-1e-6, 0.0]);
            cut.sort_by(f32::total_cmp);
            cut.dedup();
            cut
        })
        .collect()
}

/// 一段：用 `from` 以前就知道的例子訓練，算 `from`～`to`（不含）的分數
struct Part {
    year: i32,
    fold: Fold,
    ask: Ask,
}

fn parts(data: &Dataset, years: Range<i32>, times: u32) -> Vec<Part> {
    let mut out = Vec::new();
    for year in years {
        for k in 0..times {
            let at = |k: u32| new_year(year).checked_add_months(Months::new(k * 12 / times)).expect("日期");
            let (from, to) = (at(k), at(k + 1));
            let (mut rows, mut days) = (Vec::new(), Vec::new());
            for d in by_day(&data.rows) {
                if !(from..to).contains(&data.days[data.rows[d.start].day as usize]) {
                    continue;
                }
                let first = rows.len();
                rows.extend(d.filter(|&i| data.rows[i].hot()).map(|i| i as u32));
                if rows.len() > first {
                    days.push(first..rows.len());
                }
            }
            if !days.is_empty() {
                out.push(Part { year, fold: Fold::before(data, year, from), ask: Ask { year, rows, days } });
            }
        }
    }
    out
}

fn forest(bins: &Bins, w: &[f32], part: &Part, cfg: Config, k: u64) -> Forest {
    let seed = (SEED * 100 + 50 + k) * 10_000 + part.year as u64;
    Forest::train(bins, &(0..WIDTH).collect::<Vec<_>>(), &part.fold.rows, &part.fold.z, w, Config { seed, ..cfg })
}

fn to_f64(v: Vec<f32>, days: &[Range<usize>]) -> Vec<f64> {
    let mut v: Vec<f64> = v.into_iter().map(f64::from).collect();
    standardize(&mut v, days);
    v
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 每一季平均的平均、t
fn by_quarter(v: &[(NaiveDate, f64)]) -> (f64, f64) {
    let mut q: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for (d, x) in v {
        q.entry((d.year(), d.month0() / 3)).or_default().push(*x);
    }
    let m: Vec<f64> = q.values().map(|v| mean(v)).collect();
    let avg = mean(&m);
    let sd = (m.iter().map(|x| (x - avg).powi(2)).sum::<f64>() / (m.len() as f64 - 1.0)).sqrt();
    (avg, avg / (sd / (m.len() as f64).sqrt()))
}

/// 每段的分數（15 個網路的平均、森林的平均，各自每天標準化）
struct Both {
    nets: Vec<Vec<f64>>,
    trees: Vec<Vec<f64>>,
}

fn both(data: &Dataset, bins: &Bins, w: &[f32], parts: &[Part], forests: &[Config], threads: usize) -> Result<Both> {
    // （第幾段, 網路或森林, 第幾個配方, 亂數）；例子多的先做
    let mut jobs: Vec<(usize, bool, usize, u64)> = (0..parts.len())
        .flat_map(|p| {
            let nets = (0..RECIPES.len()).flat_map(move |r| (0..FINAL_SEEDS).map(move |k| (p, false, r, k)));
            let trees = (0..forests.len()).flat_map(move |r| (0..TREE_SEEDS).map(move |k| (p, true, r, k)));
            nets.chain(trees)
        })
        .collect();
    jobs.sort_by_key(|j| std::cmp::Reverse((j.1, parts[j.0].fold.rows.len() * if j.1 { forests[j.2].trees * forests[j.2].depth } else { 1 })));
    let done = par(threads, &jobs, || Ok(()), |(), (p, tree, r, k)| {
        let p = &parts[*p];
        Ok(if *tree {
            to_f64(forest(bins, w, p, forests[*r], *k).predict(&data.x, WIDTH, &p.ask.rows), &p.ask.days)
        } else {
            fit(data, &p.fold, &p.ask, &RECIPES[*r], *k)
        })
    })?;
    let gather = |tree: bool| -> Vec<Vec<f64>> {
        parts
            .iter()
            .enumerate()
            .map(|(p, part)| {
                let got: Vec<_> = jobs.iter().zip(&done).filter(|(j, _)| j.0 == p && j.1 == tree).map(|x| x.1).collect();
                // 只要網路的時候（沒有給森林的配方），森林那邊是 0
                if got.is_empty() {
                    return vec![0.0; part.ask.rows.len()];
                }
                let mut v = average(&got);
                standardize(&mut v, &part.ask.days);
                v
            })
            .collect()
    };
    Ok(Both { nets: gather(false), trees: gather(true) })
}

/// 照比重相加、扣掉 λ 以後，每一段的分數
fn blend(data: &Dataset, parts: &[Part], b: &Both, weight: f64) -> Vec<Vec<f64>> {
    parts
        .iter()
        .enumerate()
        .map(|(p, part)| {
            let mut s: Vec<f64> = b.nets[p].iter().zip(&b.trees[p]).map(|(n, t)| (1.0 - weight) * n + weight * t).collect();
            neutralize(data, &part.ask, &mut s, LAMBDA);
            s
        })
        .collect()
}

fn corr_by_day(data: &Dataset, parts: &[Part], s: &[Vec<f64>]) -> Vec<(NaiveDate, f64)> {
    parts.iter().zip(s).flat_map(|(p, s)| daily_corr(data, &p.ask, s)).map(|(d, v)| (data.days[d as usize], v)).collect()
}

fn config(d: usize, lr: f64, leaf: f64, cols: f64, trees: usize) -> Config {
    Config { trees, depth: d, lr, min_leaf: leaf, cols, rows: 0.5, l2: 1.0, seed: 0 }
}

fn describe(c: &Config) -> String {
    format!("{} 層、每棵加 {}、葉子至少 {}、線索 {:.0}%、{} 棵", c.depth, c.lr, c.min_leaf, c.cols * 100.0, c.trees)
}

fn step_pick(work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(PICKED).exists(), "{PICKED} 已經有了：第一關選好就不再改");
    let t0 = Instant::now();
    let data = load(work)?;
    let bins = Bins::new(&data.x, cuts(&data), threads);
    let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { COLD }).collect();
    let once = parts(&data, DEV, 1);
    println!("[{:>4.0}s] 每年可以學的例子：{:?}", t0.elapsed().as_secs_f64(), once.iter().map(|p| (p.year, p.fold.rows.len())).collect::<Vec<_>>());

    // 1. 96 種
    let grid: Vec<Config> = DEPTH
        .iter()
        .flat_map(|&d| LR.iter().flat_map(move |&lr| MIN_LEAF.iter().flat_map(move |&leaf| COLS.iter().map(move |&c| config(d, lr, leaf, c, TREES[TREES.len() - 1])))))
        .collect();
    let mut jobs: Vec<(usize, usize)> = (0..grid.len()).flat_map(|g| (0..once.len()).map(move |p| (g, p))).collect();
    jobs.sort_by_key(|j| std::cmp::Reverse((once[j.1].fold.rows.len() as f64 * grid[j.0].depth as f64 * grid[j.0].cols) as usize));
    let done = par(threads, &jobs, || Ok(()), |(), (g, p)| {
        let p = &once[*p];
        let f = forest(&bins, &w, p, grid[*g], 0);
        Ok(f.predict_at(&data.x, WIDTH, &p.ask.rows, &TREES).into_iter().map(|v| daily_corr(&data, &p.ask, &to_f64(v, &p.ask.days))).collect::<Vec<_>>())
    })?;
    let mut tried: Vec<(f64, usize, Config)> = Vec::new();
    for (g, cfg) in grid.iter().enumerate() {
        for (t, trees) in TREES.iter().enumerate() {
            let v: Vec<f64> = jobs.iter().zip(&done).filter(|(j, _)| j.0 == g).flat_map(|(_, d)| d[t].iter().map(|x| x.1)).collect();
            tried.push((mean(&v), g, Config { trees: *trees, ..*cfg }));
        }
    }
    tried.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("[{:>4.0}s] 96 種，成績最好的 8 種（2010–2015 的排名相關）：", t0.elapsed().as_secs_f64());
    for (s, _, c) in tried.iter().take(8) {
        println!("  {s:.4} {}", describe(c));
    }
    println!("  中間 {:.4}、最差 {:.4}", tried[tried.len() / 2].0, tried[tried.len() - 1].0);
    let mut best: Vec<(usize, Config)> = Vec::new();
    for (_, g, c) in &tried {
        if best.len() < BEST && best.iter().all(|b| b.0 != *g) {
            best.push((*g, *c));
        }
    }
    let best: Vec<Config> = best.into_iter().map(|b| b.1).collect();

    // 2. 比重 × 一年訓練幾次
    let mut table = Vec::new();
    let mut now: Vec<(NaiveDate, f64)> = Vec::new();
    let mut all: Vec<(f64, f64, u32, Vec<(NaiveDate, f64)>)> = Vec::new();
    for times in [1u32, 2] {
        let ps = if times == 1 { parts(&data, DEV, 1) } else { parts(&data, DEV, times) };
        let b = both(&data, &bins, &w, &ps, &best, threads)?;
        for weight in WEIGHTS {
            let v = corr_by_day(&data, &ps, &blend(&data, &ps, &b, weight));
            let score = mean(&v.iter().map(|x| x.1).collect::<Vec<_>>());
            println!("[{:>4.0}s] 一年訓練 {times} 次、森林比重 {weight:.2}：{score:.4}（{} 天）", t0.elapsed().as_secs_f64(), v.len());
            table.push(json!({ "times": times, "weight": weight, "rank_corr": score }));
            if times == 1 && weight == 0.0 {
                now.clone_from(&v);
            }
            all.push((score, weight, times, v));
        }
        let alike: Vec<f64> = ps.iter().enumerate().flat_map(|(p, part)| part.ask.days.iter().map(|d| rank_corr(&b.nets[p][d.clone()], &b.trees[p][d.clone()])).collect::<Vec<_>>()).collect();
        println!("  網路和森林的分數有多像（排名相關）：{:.3}", mean(&alike));
    }
    let top = all.iter().max_by(|a, b| a.0.total_cmp(&b.0)).context("沒有結果")?;
    let diff: Vec<(NaiveDate, f64)> = top.3.iter().zip(&now).map(|(a, b)| (a.0, a.1 - b.1)).collect();
    ensure!(top.3.iter().zip(&now).all(|(a, b)| a.0 == b.0) && top.3.len() == now.len(), "兩邊的日子對不上");
    let (gain, t) = by_quarter(&diff);
    let years: Vec<(i32, f64)> = DEV.map(|y| (y, mean(&diff.iter().filter(|d| d.0.year() == y).map(|d| d.1).collect::<Vec<_>>()))).collect();
    let better = years.iter().filter(|y| y.1 > 0.0).count();
    let go = t >= 2.0 && better >= 4;
    println!("新的做法：一年訓練 {} 次、森林比重 {:.2}；比現在的做法多 {gain:+.4}，t {t:.2}，{better}／6 年比較好 {years:.4?}", top.2, top.1);
    println!("{}", if go { "→ 第一關過，可以跑第二關（只跑一次）" } else { "→ 第一關沒過，停" });
    let text: Vec<String> = best.iter().map(describe).collect();
    save(Path::new(PICKED), &json!({
        "plan": "docs/preregistration/stock_rank_trees.md", "made": now_text(), "period": "2010–2015",
        "forests": best.iter().map(|c| json!({ "depth": c.depth, "lr": c.lr, "min_leaf": c.min_leaf, "cols": c.cols, "trees": c.trees })).collect::<Vec<_>>(),
        "forests_text": text, "weight": top.1, "times": top.2, "table": table,
        "gain": gain, "t": t, "years": years, "go": go,
        "tried": tried.iter().map(|(s, _, c)| json!({ "rank_corr": s, "text": describe(c) })).collect::<Vec<_>>(),
    }))
}

fn now_text() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M").to_string()
}

fn save(path: &Path, v: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(v)?).with_context(|| format!("寫不進 {}", path.display()))
}

/// 第一關選好的：森林、比重、一年訓練幾次
fn recipe() -> Result<(Vec<Config>, f64, u32)> {
    let got: Value = serde_json::from_str(&std::fs::read_to_string(PICKED).with_context(|| format!("先跑 pick（{PICKED}）"))?)?;
    ensure!(got["go"] == true, "第一關沒過，不跑第二關");
    let num = |v: &Value, k: &str| v[k].as_f64().with_context(|| format!("少了 {k}"));
    let forests = got["forests"]
        .as_array()
        .context("forests")?
        .iter()
        .map(|c| Ok(config(num(c, "depth")? as usize, num(c, "lr")?, num(c, "min_leaf")?, num(c, "cols")?, num(c, "trees")? as usize)))
        .collect::<Result<_>>()?;
    Ok((forests, num(&got, "weight")?, num(&got, "times")? as u32))
}

fn step_final(work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：第二關只跑一次");
    let (forests, weight, times) = recipe()?;
    let t0 = Instant::now();
    let data = load(work)?;
    let bins = Bins::new(&data.x, cuts(&data), threads);
    let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { COLD }).collect();

    // 新的、現在的分數
    let mut score = [vec![f64::NAN; data.rows.len()], vec![f64::NAN; data.rows.len()]];
    let ps = parts(&data, FINAL, times);
    let b = both(&data, &bins, &w, &ps, &forests, threads)?;
    println!("[{:>4.0}s] 新的做法算好（{} 段）", t0.elapsed().as_secs_f64(), ps.len());
    for (p, s) in ps.iter().zip(blend(&data, &ps, &b, weight)) {
        for (i, v) in p.ask.rows.iter().zip(s) {
            score[0][*i as usize] = v;
        }
    }
    let (one, nets) = if times == 1 {
        (ps, b)
    } else {
        let one = parts(&data, FINAL, 1);
        let nets = both(&data, &bins, &w, &one, &[], threads);
        (one, nets?)
    };
    let flat = Both { trees: nets.nets.iter().map(|v| vec![0.0; v.len()]).collect(), nets: nets.nets };
    for (p, s) in one.iter().zip(blend(&data, &one, &flat, 0.0)) {
        for (i, v) in p.ask.rows.iter().zip(s) {
            score[1][*i as usize] = v;
        }
    }
    println!("[{:>4.0}s] 現在的做法算好", t0.elapsed().as_secs_f64());
    write_scores(&work.join("final_new.bin"), &score[0])?;
    write_scores(&work.join("final_now.bin"), &score[1])?;

    // 現在的做法和正式檢驗的分數核對（正規化以後的名次）
    let mut formal: HashMap<(NaiveDate, String), f64> = HashMap::new();
    for l in std::fs::read_to_string(work.join("items.csv"))?.lines().skip(1) {
        let c: Vec<&str> = l.split(',').collect();
        formal.insert((c[0].parse()?, c[1].to_string()), c[2].parse()?);
    }

    let simple = |v: f32| f64::from(v).exp_m1();
    let days: Vec<Day> = by_day(&data.rows)
        .into_iter()
        .filter(|d| FINAL.contains(&data.days[data.rows[d.start].day as usize].year()))
        .map(|d| Day {
            date: data.days[data.rows[d.start].day as usize],
            items: d
                .filter(|&i| data.rows[i].panel)
                .map(|i| {
                    let r = &data.rows[i];
                    Item { sid: data.sids[r.sid as usize].clone(), new: score[0][i], old: score[1][i], m: f64::from(r.m), ret: simple(r.ret), open: simple(r.open) }
                })
                .collect(),
        })
        .collect();
    let same: Vec<f64> = days
        .iter()
        .filter_map(|d| {
            let v: Vec<(f64, f64)> = d.items.iter().filter_map(|i| formal.get(&(d.date, i.sid.clone())).filter(|v| v.is_finite()).map(|f| (i.old, *f))).collect();
            (v.len() >= 50).then(|| rank_corr(&v.iter().map(|x| x.0).collect::<Vec<_>>(), &v.iter().map(|x| x.1).collect::<Vec<_>>()))
        })
        .collect();
    let least = same.iter().copied().fold(f64::MAX, f64::min);
    println!("現在的做法和正式檢驗的名次有多像：平均 {:.6}、最低 {least:.6}（{} 天）", mean(&same), same.len());
    ensure!(least > 0.999, "現在的做法重算出來和正式檢驗不一樣，先查清楚");

    let compared: Vec<Compared> = days.iter().filter_map(Compared::of).collect();
    let corr = |d: &Day, key: fn(&Item) -> f64| {
        let v: Vec<&Item> = d.items.iter().filter(|i| i.new.is_finite() && i.old.is_finite() && i.ret.is_finite()).collect();
        rank_corr(&v.iter().map(|i| key(i)).collect::<Vec<_>>(), &v.iter().map(|i| i.ret.ln_1p() / i.m).collect::<Vec<_>>())
    };
    let ic: Vec<(NaiveDate, f64, f64)> = days.iter().filter(|d| compared.iter().any(|c| c.date == d.date)).map(|d| (d.date, corr(d, |i| i.new), corr(d, |i| i.old))).collect();
    let diff = |from: i32| -> Vec<(NaiveDate, f64)> { ic.iter().filter(|x| x.0.year() >= from).map(|x| (x.0, x.1 - x.2)).collect() };
    let ((gain, t), (gain21, t21)) = (by_quarter(&diff(0)), by_quarter(&diff(2021)));
    let avg = |from: i32, f: &dyn Fn(&Compared) -> f64| mean(&compared.iter().filter(|c| c.date.year() >= from).map(f).collect::<Vec<_>>());
    let (top, bot) = (avg(0, &Compared::gain_top), avg(0, &Compared::gain_bot));
    let m_ratio = avg(0, &|c| c.new_top.m / c.all.m);
    let passed = [gain > 0.0 && t >= 2.0, (top + bot) / 2.0 >= 0.0 && top >= -0.005 && bot >= -0.005, gain21 > 0.0, m_ratio >= 2.0 / 3.0];
    let table = |from: i32, to: i32| -> Value {
        let c: Vec<&Compared> = compared.iter().filter(|c| (from..to).contains(&c.date.year())).collect();
        let a = |f: &dyn Fn(&Compared) -> f64| mean(&c.iter().map(|c| f(c)).collect::<Vec<_>>());
        let i: Vec<&(NaiveDate, f64, f64)> = ic.iter().filter(|x| (from..to).contains(&x.0.year())).collect();
        json!({
            "days": c.len(), "rank_corr_new": mean(&i.iter().map(|x| x.1).collect::<Vec<_>>()), "rank_corr_now": mean(&i.iter().map(|x| x.2).collect::<Vec<_>>()),
            "up_all": a(&|c| c.all.up), "up_top_new": a(&|c| c.new_top.up), "up_top_now": a(&|c| c.old_top.up), "up_bot_new": a(&|c| c.new_bot.up), "up_bot_now": a(&|c| c.old_bot.up),
            "ret_top_new": a(&|c| c.new_top.ret), "ret_top_now": a(&|c| c.old_top.ret), "ret_bot_new": a(&|c| c.new_bot.ret), "ret_bot_now": a(&|c| c.old_bot.ret),
            "same_top": a(&|c| c.same_top as f64), "same_bot": a(&|c| c.same_bot as f64),
        })
    };
    let by_year: BTreeMap<String, Value> = FINAL.map(|y| (y.to_string(), table(y, y + 1))).collect();
    let out = json!({
        "plan": "docs/preregistration/stock_rank_trees.md", "made": now_text(), "recipe": serde_json::from_str::<Value>(&std::fs::read_to_string(PICKED)?)?,
        "period": [compared.first().map(|c| c.date), compared.last().map(|c| c.date)], "days": compared.len(),
        "rank_corr_gain": gain, "t": t, "rank_corr_gain_2021": gain21, "t_2021": t21,
        "gain_top": top, "gain_bot": bot, "m_ratio": m_ratio, "passed": passed, "all_passed": passed.iter().all(|p| *p),
        "all": table(0, 9999), "since_2021": table(2021, 9999), "by_year": by_year,
    });
    save(Path::new(OUT), &out)?;
    let mut csv = String::from("date,sid,new,now,m,ret,open\n");
    for d in &days {
        for i in &d.items {
            csv.push_str(&format!("{},{},{},{},{},{},{}\n", d.date, i.sid, i.new, i.old, i.m, i.ret, i.open));
        }
    }
    std::fs::write(work.join("trees_items.csv"), csv)?;
    println!("{}", serde_json::to_string_pretty(&json!({ "all": out["all"], "since_2021": out["since_2021"] }))?);
    println!("排名相關多 {gain:+.4}（t {t:.2}）、2021 年起 {gain21:+.4}（t {t21:.2}）；看好 {:+.2} 個百分點、不看好 {:+.2} 個百分點；平常幅度比例 {m_ratio:.3}", 100.0 * top, 100.0 * bot);
    println!("四個條件 {passed:?} → {}", if passed.iter().all(|p| *p) { "過，換上" } else { "沒過，照舊" });
    Ok(())
}

/// 只量時間，不算成績：第二關最大的一段，三種森林各一個（同時跑滿 `threads` 個），推估整個第二關要多久
fn step_speed(work: &Path, threads: usize) -> Result<()> {
    let (forests, _, times) = recipe()?;
    let t0 = Instant::now();
    let data = load(work)?;
    let bins = Bins::new(&data.x, cuts(&data), threads);
    let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { COLD }).collect();
    let ps = parts(&data, FINAL, times);
    println!("[{:>4.0}s] 讀好、分好格；{} 段的例子：{:?}", t0.elapsed().as_secs_f64(), ps.len(), ps.iter().map(|p| p.fold.rows.len()).collect::<Vec<_>>());
    let last = ps.last().context("沒有例子")?;
    let jobs: Vec<usize> = (0..threads).map(|k| k % forests.len()).collect();
    let took = par(threads, &jobs, || Ok(()), |(), f| {
        let t = Instant::now();
        let got = forest(&bins, &w, last, Config { trees: 40, ..forests[*f] }, 0);
        Ok((*f, t.elapsed().as_secs_f64() * forests[*f].trees as f64 / got.len() as f64))
    })?;
    let each: Vec<f64> = (0..forests.len()).map(|f| mean(&took.iter().filter(|t| t.0 == f).map(|t| t.1).collect::<Vec<_>>())).collect();
    let share: f64 = ps.iter().map(|p| p.fold.rows.len() as f64 / last.fold.rows.len() as f64).sum();
    println!("最後一段每個森林要 {each:.0?} 秒；全部約 {:.0} 分鐘（{threads} 個同時跑，不含神經網路）", each.iter().sum::<f64>() * TREE_SEEDS as f64 * share / threads as f64 / 60.0);
    Ok(())
}

fn write_scores(path: &Path, v: &[f64]) -> Result<()> {
    Ok(std::fs::write(path, v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?)
}

/// 上線的做法（第二關過了是新的，沒過是現在的 15 個網路）2010–2026 每一列的分數，寫到 scores.bin（一列一個 f64，沒有的是 NaN）。
/// 2016 年以後的，第二關跑過就直接拿那時候存的
fn step_scores(work: &Path, threads: usize) -> Result<()> {
    let passed = std::fs::read_to_string(OUT).ok().and_then(|t| serde_json::from_str::<Value>(&t).ok()).is_some_and(|v| v["all_passed"] == true);
    let data = load(work)?;
    let (forests, weight, times) = if passed { recipe()? } else { (Vec::new(), 0.0, 1) };
    println!("用{}的做法", if passed { "新" } else { "現在" });
    let done = std::fs::read(work.join(if passed { "final_new.bin" } else { "final_now.bin" })).ok();
    let mut score: Vec<f64> = match &done {
        Some(b) => b.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 個位元組"))).collect(),
        None => vec![f64::NAN; data.rows.len()],
    };
    ensure!(score.len() == data.rows.len(), "存的分數和資料的列數不一樣");
    let bins = Bins::new(&data.x, if passed { cuts(&data) } else { vec![Vec::new(); WIDTH] }, threads);
    let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { COLD }).collect();
    let ps = parts(&data, DEV.start..if done.is_some() { DEV.end } else { FINAL.end }, times);
    let mut b = both(&data, &bins, &w, &ps, &forests, threads)?;
    if !passed {
        b.trees = b.nets.iter().map(|v| vec![0.0; v.len()]).collect();
    }
    for (p, s) in ps.iter().zip(blend(&data, &ps, &b, weight)) {
        for (i, v) in p.ask.rows.iter().zip(s) {
            score[*i as usize] = v;
        }
    }
    println!("{} 列有分數", score.iter().filter(|v| v.is_finite()).count());
    write_scores(&work.join("scores.bin"), &score)
}

/// 上線的程式（fincial_app::stockrank::live）訓練 `from` 起用的模型、存檔再讀回來、一天一天打分數，和第二關存的逐筆核對。
/// 只核對程式，不算任何成績
fn step_check(work: &Path, from: NaiveDate, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let data = load(work)?;
    let want: Vec<f64> = std::fs::read(work.join("final_new.bin"))?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().expect("8 個位元組"))).collect();
    ensure!(want.len() == data.rows.len(), "存的分數和資料的列數不一樣");
    let path = work.join("check_model.bin");
    Model::learn(&data, from, now_text(), threads)?.save(&path)?;
    let model = Model::load(&path)?;
    println!("[{:>4.0}s] 訓練好：{} 個例子（到 {}）、圖庫 {} 個、{} 個網路、{} 片森林", t0.elapsed().as_secs_f64(), model.head.examples, model.head.through, model.head.library, model.nets.len(), model.forests.len());
    let to = from.checked_add_months(Months::new(6)).context("日期")?;
    let (mut days, mut n, mut worst) = (0, 0, 0.0f64);
    for d in by_day(&data.rows) {
        let day = data.days[data.rows[d.start].day as usize];
        if !(from..to).contains(&day) {
            continue;
        }
        let hot: Vec<usize> = d.filter(|&i| data.rows[i].hot()).collect();
        let part = |v: &[f32], w: usize| hot.iter().flat_map(|&i| v[i * w..][..w].to_vec()).collect::<Vec<f32>>();
        let mut one = Dataset {
            days: vec![day],
            sids: data.sids.clone(),
            entry: data.entry.clone(),
            rows: hot.iter().map(|&i| Row { day: 0, ..data.rows[i] }).collect(),
            shape: part(&data.shape, N_SHAPE),
            x: part(&data.x, WIDTH),
        };
        model.look_back(&mut one);
        for (i, v) in hot.iter().zip(model.scores(&one, &one.hot_rows())) {
            worst = worst.max((v - want[*i]).abs());
            n += 1;
        }
        days += 1;
    }
    println!("[{:>4.0}s] {from} 起 {days} 天、{n} 筆，和第二關的分數差最多 {worst:.1e}", t0.elapsed().as_secs_f64());
    ensure!(n > 0 && worst < 1e-9, "上線的程式和檢驗的分數不一樣");
    Ok(())
}

fn main() -> Result<()> {
    let mut a = std::env::args().skip(1);
    let step = a.next().context("要跑哪一步：pick、final")?;
    let (mut work, mut threads, mut from) = (PathBuf::new(), 10, new_year(2026));
    while let Some(k) = a.next() {
        let v = a.next().with_context(|| format!("{k} 後面少了東西"))?;
        match k.as_str() {
            "--work" => work = v.into(),
            "--threads" => threads = v.parse()?,
            "--from" => from = v.parse()?,
            _ => anyhow::bail!("看不懂 {k}"),
        }
    }
    let t0 = Instant::now();
    match step.as_str() {
        "pick" => step_pick(&work, threads)?,
        "final" => step_final(&work, threads)?,
        "scores" => step_scores(&work, threads)?,
        "speed" => step_speed(&work, threads)?,
        "check" => step_check(&work, from, threads)?,
        _ => anyhow::bail!("看不懂 {step}"),
    }
    println!("（{:.0} 秒）", t0.elapsed().as_secs_f64());
    Ok(())
}

//! 拿掉「有沒有資料就看得出後來紅不紅」的線索重考，和「名單改從成交前 300 名裡挑」（docs/preregistration/stock_range_300.md，2026-12-23）。
//!
//! ```text
//! cargo build --offline --release -p fincial-cli --example stock_range_300
//! target/release/examples/stock_range_300 range --work <暫存資料夾>               # 每月的前 300 名（前 150 名和資料庫核對），不看漲跌
//! target/release/examples/stock_range_300 train --part early --work <暫存資料夾>  # 2010–2015：訓練，存每一票的分數，不算成績
//! target/release/examples/stock_range_300 evolve --work <暫存資料夾>              # 再進化：只用 2010–2015 年自己試配方，存成 evolved.json
//! target/release/examples/stock_range_300 train --part early --new --work <暫存資料夾>  # 新配方的 2010–2015
//! target/release/examples/stock_range_300 pick --work <暫存資料夾>                # 再進化的第一關（2010–2015），過了才有 passed.json
//! target/release/examples/stock_range_300 clues --work <暫存資料夾>               # 28 個新線索（檢查有沒有偷看），存成 fresh.bin
//! target/release/examples/stock_range_300 choose --work <暫存資料夾>              # 用哪幾組新線索：只用 2010–2015 年，存成 fresh.json
//! target/release/examples/stock_range_300 train --part early --fresh --work <暫存資料夾>  # 加上新線索的 2010–2015
//! target/release/examples/stock_range_300 pick --fresh --work <暫存資料夾>        # 新線索的第一關，過了才有 passed.json
//! target/release/examples/stock_range_300 clues --second --work <暫存資料夾>      # 第二批 40 個新線索，存成 second.bin
//! target/release/examples/stock_range_300 recurse --work <暫存資料夾>             # 161 個線索交互、多次遞迴驗證（只用 2010–2015 年），存成 recurse.json
//! target/release/examples/stock_range_300 again --work <暫存資料夾>               # 核心 AI 的配方：七次進化、換配方驗兩次（只用 2010–2015 年），存成 again.json
//! target/release/examples/stock_range_300 recurse-again --work <暫存資料夾>       # 配方換了，回頭重驗線索，存成 recurse_again.json
//! target/release/examples/stock_range_300 train --part early --second --work <暫存資料夾>  # 遞迴驗證選好的線索和配方，2010–2015
//! target/release/examples/stock_range_300 pick --second --work <暫存資料夾>       # 它的第一關，過了才有 passed_second.json（改由它進正式考試）
//! target/release/examples/stock_range_300 train --part final [--fresh|--second] --work <暫存資料夾>  # 2016–2026
//! target/release/examples/stock_range_300 grade --part early --work <暫存資料夾>  # 算成績；final 只算一次
//! target/release/examples/stock_range_300 repair --part early --work <暫存資料夾> # 第二次登記（stock_range_300_repair.md）：兩個設定交互、多次驗證，存成 repair.json
//! target/release/examples/stock_range_300 repair --part final --work <暫存資料夾> # 第二次登記的正式考試，只算一次
//! target/release/examples/stock_range_300 renew-train --work <暫存資料夾> --db <資料庫>  # 遞迴再進化（stock_rank_evolve.md）：2009 下半年起的五批票，只存分數
//! target/release/examples/stock_range_300 renew --work <暫存資料夾>              # 216 種組合交互、藏年份、精簡、換模型和股票（只用 2010–2015 年），存成 renew.json
//! target/release/examples/stock_range_300 live --work <暫存資料夾> --db <資料庫>   # 每晚的程式和考試的分數逐檔核對（不看漲跌）
//! target/release/examples/stock_range_300 newdata-clues --work <暫存資料夾> --db <補齊歷史的資料庫>  # 沒用過的官方資料（stock_new_data.md）：22 個線索
//! target/release/examples/stock_range_300 newdata-check --work <暫存資料夾>      # 答案換成別檔的，檢查程式（不算成績）
//! target/release/examples/stock_range_300 newdata --work <暫存資料夾>            # 小修正的正式考試（2012–2026），只算一次
//! ```
//! 暫存資料夾裡要有 `stock_rank_ai_core data` 建好的 rank_data.bin，和它的正式檢驗留下的 items.csv（線圖比對的原始比例）。
//! 訓練到一半斷掉可以接著跑：算好的票都在 `<暫存資料夾>/votes_<哪一段>/`。

mod again;
mod evolve;
mod exits;
mod follow;
mod sizing;
mod links;
mod more;
mod newdata;
mod queue;
mod raw;
mod recurse;
mod renew;
mod repair;
mod replay;
mod think;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, Days, Months, NaiveDate};
use fincial_app::stockdir_ai::{boot_p, t_stat};
use fincial_app::stockthink::{fresh, second};
use fincial_app::stockrank::data::{Dataset, Fold, GROUPS, N_SHAPE, NEAR, Pool, WIDTH, by_day, group_of, new_year, par};
use fincial_app::stockrank::forest::{FORESTS, Ground, TREE_SEEDS, WEIGHT, grow};
use fincial_app::stockrank::lists::{Compared, Day, Item, ListGates, MIN_STOCKS, N, list_gates};
use fincial_app::stockrank::live::{self, LAMBDA, RECIPES};
use fincial_app::stockrank::model::{Ask, BATCH, COLD, EPOCHS, FINAL_SEEDS, HIDDEN, LR, LR_END, Recipe, WD, average, daily_corr, learn, neutralize, rank_corr, standardize};
use fincial_core::UniverseMember;
use fincial_data::stock::is_common_stock_id;
use fincial_features::stock::FEATURE_NAMES;
use fincial_features::universe::{DEFAULT_POOL, DEFAULT_WINDOW, MIN_LISTED_DAYS, UniverseBuilder};
use fincial_nn::Act;
use fincial_nn::batch::{Config, Net, Table};
use fincial_nn::trees::{self, Bins, Forest};
use fincial_storage::{SqliteStorage, StockStorage, Storage};
use again::Plan;
use evolve::{Clues, Genes, Later};
use recurse::{Alike, Exam, Question, Wide};
use serde::Serialize;
use serde_json::{Value, json};

/// 過去的資料只有「後來還熱門」或「後來沒有下市」的股票才有的線索：整欄當缺值
const BLANK: [&str; 4] = ["day_trade_ratio_20", "sbl_ratio", "sbl_chg_20", "cash_div_yield"];
/// 新的範圍：每月成交金額前幾名
const WIDE: usize = 300;
/// 一個模型幾票：網路、森林
const NETS: usize = RECIPES.len() * FINAL_SEEDS as usize;
const TREES: usize = FORESTS.len() * TREE_SEEDS as usize;
const OUT: &str = "data/stock_range_300.json";
const BOOT: usize = 5000;
const SEED: u64 = 20_261_223;

fn years(part: &str) -> Result<Range<i32>> {
    Ok(match part {
        "early" => 2010..2016,
        "final" => 2016..2027,
        _ => bail!("--part 只能是 early、final"),
    })
}

fn load(work: &Path) -> Result<Dataset> {
    let mut data = Dataset::load(&work.join("rank_data.bin"))?;
    let cols: Vec<usize> = BLANK.iter().map(|n| FEATURE_NAMES.iter().position(|f| f == n).with_context(|| format!("沒有 {n}"))).collect::<Result<_>>()?;
    for r in data.x.chunks_exact_mut(WIDTH) {
        cols.iter().for_each(|&c| r[c] = 0.0);
    }
    Ok(data)
}

// ---------------------------------------------------------------- 範圍

/// 每一檔四種每日資料、月營收公布日的日期（和 `fincial universe` 判斷資料齊不齊的做法一樣）
struct Dates([Vec<NaiveDate>; 4]);

impl Dates {
    fn load(store: &SqliteStorage, id: &str) -> Result<Self> {
        let mut flow: Vec<NaiveDate> = store.stock_institutional(id, None, None)?.into_iter().map(|x| x.date).collect();
        flow.dedup();
        let mut revenue: Vec<NaiveDate> = store.monthly_revenue(id)?.into_iter().map(|x| x.published).collect();
        revenue.sort();
        Ok(Self([
            store.stock_valuation(id, None, None)?.into_iter().map(|x| x.date).collect(),
            store.stock_margin(id, None, None)?.into_iter().map(|x| x.date).collect(),
            flow,
            revenue,
        ]))
    }

    /// 調整日前 10 天內有本益比、融資融券、法人，75 天內公布過月營收（只看那天以前的）
    fn complete_on(&self, day: NaiveDate) -> bool {
        self.0.iter().zip([10, 10, 10, 75]).all(|(v, days)| {
            let i = v.partition_point(|d| *d < day - Days::new(days));
            v.get(i).is_some_and(|d| *d <= day)
        })
    }
}

/// 每月成交金額前 [`WIDE`] 名裡，進過前 150 名、資料齊的
fn step_range(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let store = SqliteStorage::open(db)?;
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let mut ids: BTreeSet<String> =
        store.securities()?.into_iter().filter(|s| matches!(s.market.as_str(), "twse" | "tpex") && is_common_stock_id(&s.stock_id)).map(|s| s.stock_id).collect();
    ids.extend(store.delistings()?.into_iter().map(|d| d.stock_id).filter(|id| is_common_stock_id(id)));
    let mut builder = UniverseBuilder::new(&calendar, DEFAULT_WINDOW, MIN_LISTED_DAYS);
    for id in &ids {
        builder.add_stock(id, &store.daily_bars(id, None, None)?);
    }
    let mut members = builder.build(WIDE);
    let stored = store.universe()?;
    let key = |m: &UniverseMember| (m.rebalance_date, m.stock_id.clone(), m.liquidity_rank);
    let (a, b): (BTreeSet<_>, BTreeSet<_>) = (members.iter().filter(|m| m.liquidity_rank as usize <= DEFAULT_POOL).map(key).collect(), stored.iter().map(key).collect());
    let months: BTreeSet<NaiveDate> = a.symmetric_difference(&b).map(|k| k.0).collect();
    println!("前 {DEFAULT_POOL} 名和資料庫的候選池：{} 筆一樣、{} 筆不一樣（{:?}）", a.intersection(&b).count(), a.symmetric_difference(&b).count(), months.iter().rev().take(5).collect::<Vec<_>>());

    let mut entry: HashMap<&str, NaiveDate> = HashMap::new();
    for m in &stored {
        let e = entry.entry(&m.stock_id).or_insert(m.rebalance_date);
        *e = (*e).min(m.rebalance_date);
    }
    let need: Vec<String> = members.iter().filter(|m| entry.get(m.stock_id.as_str()).is_some_and(|e| *e <= m.rebalance_date)).map(|m| m.stock_id.clone()).collect::<BTreeSet<_>>().into_iter().collect();
    let dates: HashMap<&String, Dates> = need.iter().zip(par(threads, &need, || Ok(SqliteStorage::open(db)?), |s, id| Dates::load(s, id))?).collect();
    let mut by_year: BTreeMap<i32, [usize; 4]> = BTreeMap::new();
    let mut last = BTreeSet::new();
    for m in &mut members {
        let known = entry.get(m.stock_id.as_str()).is_some_and(|e| *e <= m.rebalance_date);
        m.complete = known && dates[&m.stock_id].complete_on(m.rebalance_date);
        let y = by_year.entry(m.rebalance_date.year()).or_default();
        y[0] += 1;
        y[1] += usize::from(known);
        y[2] += usize::from(m.complete);
        y[3] += usize::from(last.insert(m.rebalance_date));
    }
    for (y, n) in &by_year {
        let per = |k: usize| n[k] as f64 / n[3] as f64;
        println!("  {y}：每月前 {WIDE} 名 {:.0} 檔，進過前 {DEFAULT_POOL} 名的 {:.0} 檔，資料也齊的 {:.0} 檔", per(0), per(1), per(2));
    }
    // 資料庫裡入選的（資料齊、前 100 檔）都應該在新的範圍裡
    let have: BTreeSet<(NaiveDate, &str)> = members.iter().filter(|m| m.complete).map(|m| (m.rebalance_date, m.stock_id.as_str())).collect();
    let selected: Vec<&UniverseMember> = stored.iter().filter(|m| m.selected()).collect();
    println!("資料庫裡入選的 {} 筆，在新範圍裡的 {} 筆", selected.len(), selected.iter().filter(|m| have.contains(&(m.rebalance_date, m.stock_id.as_str()))).count());
    let mut csv = String::from("rebalance,sid,rank,turnover,complete\n");
    for m in members.iter().filter(|m| entry.get(m.stock_id.as_str()).is_some_and(|e| *e <= m.rebalance_date)) {
        csv.push_str(&format!("{},{},{},{:.0},{}\n", m.rebalance_date, m.stock_id, m.liquidity_rank, m.avg_turnover, u8::from(m.complete)));
    }
    Ok(std::fs::write(work.join("range.csv"), csv)?)
}

/// 每一列在不在新範圍裡：那天適用的名次（0＝不在）。2010–2015 不要求資料齊：法人的資料 2012 年才有，那之前只有三十幾檔齊
fn wide_rank(data: &Dataset, work: &Path, part: &str) -> Result<Vec<u16>> {
    let text = std::fs::read_to_string(work.join("range.csv")).context("先跑 range")?;
    let members: Vec<UniverseMember> = text
        .lines()
        .skip(1)
        .map(|l| l.split(',').collect::<Vec<&str>>())
        .filter(|c| part == "early" || c[4] == "1")
        .map(|c| {
            Ok(UniverseMember { rebalance_date: c[0].parse()?, stock_id: c[1].into(), liquidity_rank: c[2].parse()?, avg_turnover: c[3].parse()?, complete: true, rank: None })
        })
        .collect::<Result<_>>()?;
    let pool = Pool::new(&members);
    let mut out = vec![0u16; data.rows.len()];
    for d in by_day(&data.rows) {
        let Some(on) = pool.on(data.days[data.rows[d.start].day as usize]) else { continue };
        for i in d {
            out[i] = on.get(&data.sids[data.rows[i].sid as usize]).copied().unwrap_or(0);
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- 訓練

/// 半年一段：用 `from` 以前就知道的例子訓練，算 `rows`（那半年、在兩個範圍其中一個裡的）
struct Part {
    year: i32,
    half: usize,
    from: NaiveDate,
    rows: Vec<u32>,
}

fn parts(data: &Dataset, wide: &[u16], years: Range<i32>) -> Vec<Part> {
    let mut out = Vec::new();
    for year in years {
        for half in 0..2usize {
            let at = |k: usize| new_year(year).checked_add_months(Months::new(k as u32 * 6)).expect("日期");
            let rows: Vec<u32> = (0..data.rows.len())
                .filter(|&i| (at(half)..at(half + 1)).contains(&data.days[data.rows[i].day as usize]) && (data.rows[i].hot() || wide[i] > 0))
                .map(|i| i as u32)
                .collect();
            if !rows.is_empty() {
                out.push(Part { year, half, from: at(half), rows });
            }
        }
    }
    out
}

/// 哪一種票：現在配方的網路、森林、再進化出來的網路（B1）、多給新線索的網路和森林（B2）、遞迴驗證選好的線索和配方（B3、B4）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Net,
    Tree,
    New,
    FreshNet,
    FreshTree,
    SecondNet,
    SecondTree,
}

impl Kind {
    fn is_tree(self) -> bool {
        matches!(self, Self::Tree | Self::FreshTree | Self::SecondTree)
    }

    fn count(self) -> usize {
        if self.is_tree() { TREES } else { NETS }
    }
}

/// 一票存成一個檔：第幾段、哪一種、第幾個、算的是哪一段的列（上半年的網路也算下半年：等於一年只訓練一次的做法）
fn vote_file(dir: &Path, p: &Part, kind: Kind, n: usize, half: usize) -> PathBuf {
    let name = match kind {
        Kind::Net => "net",
        Kind::Tree => "tree",
        Kind::New => "new",
        Kind::FreshNet => "fnet",
        Kind::FreshTree => "ftree",
        Kind::SecondNet => "snet",
        Kind::SecondTree => "stree",
    };
    dir.join(format!("{}h{}_{name}{n:02}_on_h{}.f32", p.year, p.half + 1, half + 1))
}

fn write_votes(path: &Path, v: &[f32]) -> Result<()> {
    let tmp = path.with_extension("part");
    std::fs::write(&tmp, v.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(std::fs::rename(tmp, path)?)
}

fn read_votes(path: &Path, n: usize) -> Result<Vec<f64>> {
    let b = std::fs::read(path).with_context(|| format!("還沒算好 {}", path.display()))?;
    ensure!(b.len() == 4 * n, "{} 的長度不對", path.display());
    Ok(b.chunks_exact(4).map(|b| f64::from(f32::from_le_bytes(b.try_into().expect("4 個位元組")))).collect())
}

fn step_train(work: &Path, part: &str, mode: Mode, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let data = load(work)?;
    let wide = wide_rank(&data, work, part)?;
    let ps = parts(&data, &wide, years(part)?);
    let dir = work.join(format!("votes_{part}"));
    std::fs::create_dir_all(&dir)?;
    let evolved: Vec<Genes> = if mode == Mode::New { evolved(work)? } else { Vec::new() };
    let kinds: &[Kind] = match mode {
        Mode::Now => &[Kind::Tree, Kind::Net],
        Mode::New => &[Kind::New],
        Mode::Fresh => &[Kind::FreshTree, Kind::FreshNet],
        Mode::Second => &[Kind::SecondTree, Kind::SecondNet],
    };
    let folds: Vec<Fold> = par(threads, &ps, || Ok(()), |(), p| Ok(Fold::before(&data, p.year, p.from)))?;
    let ground = (mode == Mode::Now).then(|| Ground::new(&data, threads));
    let clues = (mode == Mode::New).then(|| Clues::new(&data));
    let later = (mode == Mode::Second).then(|| Later::new(&data));
    let more = match mode {
        Mode::Fresh => Some(More::load(&data, work, &chosen(work)?)?),
        Mode::Second => Some(More::second(&data, work)?),
        _ => None,
    };
    let bins = more.as_ref().map(|m| m.bins(&data, threads));
    // （第幾段, 哪一種, 第幾個）；久的先做
    let mut jobs: Vec<(usize, Kind, usize)> = (0..ps.len()).flat_map(|p| kinds.iter().flat_map(move |&k| (0..k.count()).map(move |n| (p, k, n)))).collect();
    jobs.retain(|&(p, kind, n)| !vote_file(&dir, &ps[p], kind, n, ps[p].half).exists());
    let cost = |&(p, kind, n): &(usize, Kind, usize)| {
        let g = &FORESTS[n / TREE_SEEDS as usize % FORESTS.len()];
        folds[p].rows.len() as f64 * if kind.is_tree() { 1e3 * g.depth as f64 * (0.3 + g.cols) } else { 1.0 }
    };
    jobs.sort_by(|a, b| cost(b).total_cmp(&cost(a)));
    let (all, done) = (jobs.len(), AtomicUsize::new(0));
    println!("[{:>4.0}s] {} 段、{} 列要算、{all} 票還沒算", t0.elapsed().as_secs_f64(), ps.len(), ps.iter().map(|p| p.rows.len()).sum::<usize>());
    par(threads, &jobs, || Ok(()), |(), &(p, kind, n)| {
        let part = &ps[p];
        let seed = (n % FINAL_SEEDS as usize) as u64;
        match kind {
            Kind::Tree => {
                let f = grow(ground.as_ref().expect("森林的份"), &folds[p], &FORESTS[n / TREE_SEEDS as usize], (n % TREE_SEEDS as usize) as u64);
                write_votes(&vote_file(&dir, part, kind, n, part.half), &f.predict(&data.x, WIDTH, &part.rows))?;
            }
            Kind::Net => {
                let recipe = &RECIPES[n / FINAL_SEEDS as usize];
                let net = learn(&data, &folds[p], recipe, HIDDEN[recipe.hidden], WD[recipe.wd], seed);
                let cols = recipe.cols();
                let say = |rows: &[u32]| net.predict(Table { x: &data.x, width: WIDTH, cols: &cols }, rows);
                if let Some(late) = ps.iter().find(|q| part.half == 0 && q.year == part.year && q.half == 1) {
                    write_votes(&vote_file(&dir, part, kind, n, 1), &say(&late.rows))?;
                }
                write_votes(&vote_file(&dir, part, kind, n, part.half), &say(&part.rows))?;
            }
            Kind::FreshTree | Kind::SecondTree => {
                let (m, g) = (more.as_ref().expect("新線索"), &FORESTS[n / TREE_SEEDS as usize]);
                let f = m.grow(&data, bins.as_ref().expect("分好的格"), &folds[p], g, (n % TREE_SEEDS as usize) as u64);
                write_votes(&vote_file(&dir, part, kind, n, part.half), &f.predict(&m.x, m.width, &part.rows))?;
            }
            Kind::FreshNet => {
                let (m, recipe) = (more.as_ref().expect("新線索"), &RECIPES[n / FINAL_SEEDS as usize]);
                let net = m.learn(&data, &folds[p], recipe, seed);
                write_votes(&vote_file(&dir, part, kind, n, part.half), &m.say(&net, recipe, &part.rows))?;
            }
            Kind::SecondNet => {
                let m = more.as_ref().expect("新線索");
                let d = m.decided.as_ref().expect("遞迴驗證選好的");
                let (plan, t) = (&d.plans[n / FINAL_SEEDS as usize], Table { x: &m.x, width: m.width, cols: &d.nets });
                let net = evolve::train(&data, later.as_ref().expect("以後的列"), t, &folds[p], part.from, &plan.genes, plan.mask(), seed);
                write_votes(&vote_file(&dir, part, kind, n, part.half), &net.predict(t, &part.rows))?;
            }
            Kind::New => {
                let (g, clues) = (&evolved[n / FINAL_SEEDS as usize], clues.as_ref().expect("新配方的線索"));
                let net = evolve::learn(&data, clues, &folds[p], part.from, g, seed);
                write_votes(&vote_file(&dir, part, kind, n, part.half), &evolve::say(&net, clues, g, &part.rows))?;
            }
        }
        let k = done.fetch_add(1, Ordering::Relaxed) + 1;
        if k % 24 == 0 || k == all {
            println!("[{:>4.0}s] {k}／{all}", t0.elapsed().as_secs_f64());
        }
        Ok(())
    })?;
    println!("[{:>4.0}s] 每一票都存好了（還沒算成績）", t0.elapsed().as_secs_f64());
    Ok(())
}

// ---------------------------------------------------------------- 再進化（只用 2010–2015）

/// 自我進化選出來的 3 個配方
fn evolved(work: &Path) -> Result<Vec<Genes>> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(work.join("evolved.json")).context("先跑 evolve")?)?;
    Ok(serde_json::from_value(v["best"].clone())?)
}

/// 挑東西用的年份（2010–2015）：每年 1 月 1 日以前的例子、那年候選池的列
struct Early {
    folds: Vec<Fold>,
    asks: Vec<Ask>,
}

impl Early {
    fn new(data: &Dataset, threads: usize, ask: impl Fn(usize) -> bool) -> Result<Self> {
        let folds: Vec<Fold> = par(threads, &evolve::YEARS.collect::<Vec<_>>(), || Ok(()), |(), y| Ok(Fold::before(data, *y, new_year(*y))))?;
        let asks = evolve::YEARS
            .map(|year| {
                let rows: Vec<u32> = (0..data.rows.len()).filter(|&i| data.rows[i].hot() && ask(i) && data.days[data.rows[i].day as usize].year() == year).map(|i| i as u32).collect();
                let picked: Vec<fincial_app::stockrank::data::Row> = rows.iter().map(|&i| data.rows[i as usize]).collect();
                Ask { year, days: by_day(&picked), rows }
            })
            .collect();
        println!("每年可以學的例子：{:?}", folds.iter().map(|f| (f.year, f.rows.len())).collect::<Vec<_>>());
        Ok(Self { folds, asks })
    }

    /// `n` 種做法各自的成績：每一天排名相關的平均。`vote(第幾種, 例子, 要算的列, 第幾個亂數)` 回傳原始分數
    fn grade(&self, data: &Dataset, n: usize, threads: usize, vote: impl Fn(usize, &Fold, &[u32], u64) -> Vec<f32> + Sync) -> Result<Vec<f64>> {
        let jobs: Vec<(usize, usize, u64)> = (0..n).flat_map(|g| (0..self.folds.len()).flat_map(move |y| (0..evolve::EVOLVE_SEEDS).map(move |k| (g, y, k)))).collect();
        let votes: Vec<Vec<f64>> = par(threads, &jobs, || Ok(()), |(), &(g, y, k)| {
            let mut v: Vec<f64> = vote(g, &self.folds[y], &self.asks[y].rows, k).into_iter().map(f64::from).collect();
            standardize(&mut v, &self.asks[y].days);
            Ok(v)
        })?;
        Ok((0..n)
            .map(|g| {
                let corr: Vec<f64> = self
                    .asks
                    .iter()
                    .enumerate()
                    .flat_map(|(y, ask)| {
                        let mine: Vec<&Vec<f64>> = jobs.iter().zip(&votes).filter(|(j, _)| j.0 == g && j.1 == y).map(|x| x.1).collect();
                        daily_corr(data, ask, &average(&mine)).into_iter().map(|x| x.1)
                    })
                    .collect();
                corr.iter().sum::<f64>() / corr.len() as f64
            })
            .collect())
    }
}

fn step_evolve(work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let out = work.join("evolved.json");
    ensure!(!out.exists(), "{} 已經有了：配方選好就不再改", out.display());
    let data = load(work)?;
    let clues = Clues::new(&data);
    let early = Early::new(&data, threads, |_| true)?;
    let grade = |genes: &[Genes]| {
        early.grade(&data, genes.len(), threads, |g, fold, rows, k| evolve::say(&evolve::learn(&data, &clues, fold, new_year(fold.year), &genes[g], k), &clues, &genes[g], rows))
    };
    let tried = evolve::evolve(Genes::plain(RECIPES[0]), evolve::ROUNDS, grade, |s| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64()))?;
    let best = evolve::best(&tried, RECIPES.len());
    println!("最好的 {} 個：", best.len());
    for g in &best {
        println!("  {:.4} {}", tried.iter().find(|t| t.genes == *g).expect("試過").score, g.describe());
    }
    Ok(std::fs::write(out, serde_json::to_string_pretty(&json!({ "best": best, "text": best.iter().map(Genes::describe).collect::<Vec<_>>(), "tried": tried }))?)?)
}

// ---------------------------------------------------------------- 新線索（B2）

/// 原本的線索後面接上新線索
struct More {
    x: Arc<Vec<f32>>,
    width: usize,
    /// 要用的新線索（在 `x` 裡的第幾欄）
    extra: Vec<usize>,
    /// 遞迴驗證選好的（有的話，線索、配方都照它的）
    decided: Option<Decided>,
}

/// 遞迴驗證（B3、B4）最後決定的：網路用的線索、樹用的線索、三個配方
#[derive(Debug, Clone, PartialEq)]
struct Decided {
    nets: Vec<usize>,
    trees: Vec<usize>,
    plans: Vec<Plan>,
}

fn read(work: &Path, name: &str) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(work.join(name)).with_context(|| format!("沒有 {name}：先跑前一步"))?)?)
}

/// 過了的話，選好的線索
fn passed_cols(v: &Value) -> Result<Option<Vec<usize>>> {
    Ok(if v["passed"] == true { Some(serde_json::from_value(v["cols"].clone())?) } else { None })
}

/// 會偷看未來的四欄
fn blank_cols() -> Vec<usize> {
    BLANK.iter().map(|n| FEATURE_NAMES.iter().position(|f| f == n).expect("有這個線索")).collect()
}

/// 更正後的網路用的線索（拿掉整欄都是 0 的），和第一批選好的（後面多幾個新線索）
fn earlier_cols(work: &Path) -> Result<[Vec<usize>; 2]> {
    let (keep, blank) = (chosen(work)?, blank_cols());
    let plain: Vec<usize> = RECIPES[0].cols().into_iter().filter(|c| !blank.contains(c)).collect();
    let first = plain.iter().copied().chain(fresh::CLUES.iter().enumerate().filter(|(_, c)| keep[c.1]).map(|(k, _)| WIDTH + k)).collect();
    Ok([plain, first])
}

impl Decided {
    /// 照 recurse.json、again.json、recurse_again.json；線索、配方都沒有換的是 `None`（第一批直接進正式考試）
    fn new(work: &Path) -> Result<Option<Self>> {
        let first = passed_cols(&read(work, "recurse.json")?)?;
        let evolved = read(work, "again.json")?;
        let plans: Option<Vec<Plan>> = if evolved["passed"] == true { Some(serde_json::from_value(evolved["best"].clone())?) } else { None };
        // 配方換了就要回頭重驗過線索
        let second = if plans.is_some() { passed_cols(&read(work, "recurse_again.json")?)? } else { None };
        let clues = second.or(first);
        if clues.is_none() && plans.is_none() {
            return Ok(None);
        }
        let (nets, trees) = match clues {
            Some(c) => (c.clone(), c),
            None => {
                let [_, nets] = earlier_cols(work)?;
                let trees = (0..WIDTH).chain(nets.iter().copied().filter(|c| *c >= WIDTH)).collect();
                (nets, trees)
            }
        };
        Ok(Some(Self { nets, trees, plans: plans.unwrap_or_else(|| (0..again::BEST).map(Plan::live).collect()) }))
    }
}

/// 每一列的營收、股數是不是都有（來源沒有留後來下市公司的營收，2010–2015 年要拿掉這些列再比，不然缺值會洩漏後來的事）
fn whole(data: &Dataset, work: &Path) -> Result<Vec<bool>> {
    let raw = std::fs::read(work.join("fresh.bin")).context("先跑 clues")?;
    ensure!(raw.len() == 4 * data.rows.len() * fresh::N, "fresh.bin 和資料對不起來");
    let has = |b: &[u8], c: usize| !f32::from_le_bytes(b[4 * c..4 * c + 4].try_into().expect("4 個位元組")).is_nan();
    Ok(raw.chunks_exact(4 * fresh::N).map(|b| fresh::NEEDED.iter().all(|&c| has(b, c))).collect())
}

/// 要用哪幾組新線索（[`step_choose`] 選的）
fn chosen(work: &Path) -> Result<[bool; 7]> {
    let v: Value = serde_json::from_str(&std::fs::read_to_string(work.join("fresh.json")).context("先跑 choose")?)?;
    Ok(serde_json::from_value(v["keep"].clone())?)
}

impl More {
    fn load(data: &Dataset, work: &Path, keep: &[bool; 7]) -> Result<Self> {
        let raw = std::fs::read(work.join("fresh.bin")).context("先跑 clues")?;
        ensure!(raw.len() == 4 * data.rows.len() * fresh::N, "fresh.bin 和資料對不起來");
        let width = WIDTH + fresh::N;
        let mut x = vec![0.0f32; data.rows.len() * width];
        for ((o, a), b) in x.chunks_exact_mut(width).zip(data.x.chunks_exact(WIDTH)).zip(raw.chunks_exact(4 * fresh::N)) {
            o[..WIDTH].copy_from_slice(a);
            let read = |b: &[u8]| f32::from_le_bytes(b.try_into().expect("4 個位元組"));
            o[WIDTH..].iter_mut().zip(b.chunks_exact(4)).for_each(|(o, b)| *o = Some(read(b)).filter(|v| !v.is_nan()).unwrap_or(0.0));
        }
        Ok(Self { x: Arc::new(x), width, extra: Vec::new(), decided: None }.with(keep))
    }

    /// 同一張表，只用這幾組新線索
    fn with(&self, keep: &[bool; 7]) -> Self {
        Self { x: self.x.clone(), width: self.width, extra: fresh::CLUES.iter().enumerate().filter(|(_, c)| keep[c.1]).map(|(k, _)| WIDTH + k).collect(), decided: None }
    }

    /// 遞迴驗證選好的線索和配方（[`step_recurse`]、[`step_again`]）；表裡只留用得到的欄
    fn second(data: &Dataset, work: &Path) -> Result<Self> {
        let d = Decided::new(work)?.context("線索和配方都沒有換：第一批直接進正式考試，不用再訓練")?;
        let all: Vec<usize> = d.nets.iter().chain(&d.trees).copied().collect::<BTreeSet<_>>().into_iter().collect();
        let here = |cols: &[usize]| cols.iter().map(|c| all.binary_search(c).expect("有這一欄")).collect();
        let decided = Decided { nets: here(&d.nets), trees: here(&d.trees), plans: d.plans };
        let table = everything(data, work)?.only(&all);
        Ok(Self { width: table.width, x: Arc::new(table.x), extra: Vec::new(), decided: Some(decided) })
    }

    fn cols(&self, recipe: &Recipe) -> Vec<usize> {
        recipe.cols().into_iter().chain(self.extra.iter().copied()).collect()
    }

    /// 和 `stockrank::model::learn` 一樣，多給新線索
    fn learn(&self, data: &Dataset, fold: &Fold, r: &Recipe, k: u64) -> Net {
        let cold = COLD[r.cold] as f32;
        let rows: Vec<u32> = fold.rows.iter().copied().filter(|&i| cold > 0.0 || data.rows[i as usize].hot()).collect();
        let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { cold }).collect();
        let cols = self.cols(r);
        let seed = (fincial_app::stockrank::model::SEED * 100 + k) * 10_000 + fold.year as u64;
        let mut net = Net::new(cols.len(), HIDDEN[r.hidden], if r.tanh { Act::Tanh } else { Act::Relu }, seed);
        let cfg = Config { batch: BATCH, epochs: EPOCHS[r.epochs], lr: LR[r.lr], lr_end: LR_END, wd: WD[r.wd], seed: seed + 1, mask: 0.0 };
        net.train(Table { x: &self.x, width: self.width, cols: &cols }, &rows, if r.label_r { &fold.r } else { &fold.z }, &w, cfg);
        net
    }

    fn say(&self, net: &Net, r: &Recipe, rows: &[u32]) -> Vec<f32> {
        net.predict(Table { x: &self.x, width: self.width, cols: &self.cols(r) }, rows)
    }

    fn bins(&self, data: &Dataset, threads: usize) -> Bins {
        bins(data, &self.x, self.width, threads)
    }

    fn grow(&self, data: &Dataset, bins: &Bins, fold: &Fold, g: &fincial_app::stockrank::forest::Grown, k: u64) -> Forest {
        let seed = (fincial_app::stockrank::model::SEED * 100 + 50 + k) * 10_000 + fold.year as u64;
        let w: Vec<f32> = data.rows.iter().map(|r| if r.hot() { 1.0 } else { 0.5 }).collect();
        let cols: Vec<usize> = self.decided.as_ref().map_or_else(|| (0..WIDTH).chain(self.extra.iter().copied()).collect(), |d| d.trees.clone());
        let cfg = trees::Config { trees: g.trees, depth: g.depth, lr: g.lr, min_leaf: g.min_leaf, cols: g.cols, rows: 0.5, l2: 1.0, seed };
        Forest::train(bins, &cols, &fold.rows, &fold.z, &w, cfg)
    }
}

/// 分格：和 `stockrank::forest` 一樣，分界照 2010 年以前的例子排成 64 等份，剛好 0 的自己一格
fn bins(data: &Dataset, x: &[f32], width: usize, threads: usize) -> Bins {
    let n = data.rows.partition_point(|r| data.days[r.day as usize] < new_year(2010));
    let cuts = (0..width)
        .map(|c| {
            let mut v: Vec<f32> = (0..n).map(|i| x[i * width + c]).filter(|v| *v != 0.0).collect();
            v.sort_by(f32::total_cmp);
            let mut cut: Vec<f32> = if v.is_empty() { Vec::new() } else { (1..64).map(|k| v[k * v.len() / 64]).collect() };
            cut.extend([-1e-6, 0.0]);
            cut.sort_by(f32::total_cmp);
            cut.dedup();
            cut
        })
        .collect();
    Bins::new(x, cuts, threads)
}

/// 新線索：建好、檢查、存起來（不看漲跌）；第一批 28 個（fresh.bin）、第二批 40 個（second.bin）
fn step_clues(db: &Path, work: &Path, mode: Mode, threads: usize) -> Result<()> {
    let data = load(work)?;
    let second = mode == Mode::Second;
    let (mut x, names): (Vec<f32>, Vec<&str>) = if second {
        (second::build(db, &data, threads)?, second::CLUES.iter().map(|c| c.0).collect())
    } else {
        (fresh::build(db, &data, threads)?, fresh::CLUES.iter().map(|c| c.0).collect())
    };
    let n = names.len();
    let whole = if second { whole(&data, work)? } else { x.chunks_exact(n).map(|r| fresh::NEEDED.iter().all(|&c| !r[c].is_nan())).collect() };
    // 會拿來比成績的列：2010–2015 是候選池裡營收、股數都有的，2016 年起是入選的和新範圍（都要求資料齊）
    let wide = wide_rank(&data, work, "final")?;
    let rows: Vec<usize> = (0..data.rows.len())
        .filter(|&i| match data.days[data.rows[i].day as usize].year() {
            2010..2016 => data.rows[i].hot() && whole[i],
            2016.. => data.rows[i].panel || wide[i] > 0,
            _ => false,
        })
        .collect();
    let new = fresh::telling(db, &data, &rows, &names, |i, c| x[i * n + c].is_nan())?;
    // 原本的線索已經換成百分位，缺值是剛好 0
    let old = if second { Vec::new() } else { fresh::telling(db, &data, &rows, FEATURE_NAMES, |i, c| data.x[i * WIDTH + c] == 0.0)? };
    println!("比成績用的 {} 列；同一年裡，缺值的比例差 5 個百分點以上的：", rows.len());
    for (what, name, gap, lost) in new.iter().chain(&old).filter(|t| t.2.abs() >= 0.05) {
        println!("  {name}：{what}的和其他的差 {:.1} 點（其他的缺 {lost} 列）", gap * 100.0);
    }
    let have: Vec<String> = names.iter().enumerate().map(|(c, name)| format!("{name} {:.0}%", 100.0 * mean(rows.iter().map(|&i| f64::from(u8::from(!x[i * n + c].is_nan())))))).collect();
    println!("有數字的比例：{}", have.join("、"));
    // 缺值的比例差太多的不能用：整欄當缺值，之後當作沒有這個線索
    let off: BTreeSet<usize> = new.iter().filter(|t| t.2.abs() >= 0.2).map(|t| names.iter().position(|n| *n == t.1).expect("有這個線索")).collect();
    println!("缺值會洩漏後來的事、不能用的 {} 個：{}", off.len(), off.iter().map(|c| names[*c]).collect::<Vec<_>>().join("、"));
    x.chunks_exact_mut(n).for_each(|r| off.iter().for_each(|c| r[*c] = f32::NAN));
    Ok(std::fs::write(work.join(if second { "second.bin" } else { "fresh.bin" }), x.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?)
}

/// 全部線索放在同一張表：原本的 [`WIDTH`] 欄、第一批 28 欄、第二批 40 欄（缺值是 0）
fn everything(data: &Dataset, work: &Path) -> Result<Wide> {
    let width = WIDTH + fresh::N + second::N;
    let mut x = vec![0.0f32; data.rows.len() * width];
    x.chunks_exact_mut(width).zip(data.x.chunks_exact(WIDTH)).for_each(|(o, a)| o[..WIDTH].copy_from_slice(a));
    for (file, from, n) in [("fresh.bin", WIDTH, fresh::N), ("second.bin", WIDTH + fresh::N, second::N)] {
        let raw = std::fs::read(work.join(file)).with_context(|| format!("沒有 {file}：先跑 clues"))?;
        ensure!(raw.len() == 4 * data.rows.len() * n, "{file} 和資料對不起來");
        for (o, b) in x.chunks_exact_mut(width).zip(raw.chunks_exact(4 * n)) {
            for (o, b) in o[from..from + n].iter_mut().zip(b.chunks_exact(4)) {
                *o = Some(f32::from_le_bytes(b.try_into().expect("4 個位元組"))).filter(|v| !v.is_nan()).unwrap_or(0.0);
            }
        }
    }
    let mut names: Vec<String> = FEATURE_NAMES.iter().map(|n| n.to_string()).collect();
    names.push("產業相對強弱".into());
    names.extend((1..=N_SHAPE).map(|k| format!("線圖形狀 {k}")));
    names.extend(NEAR.iter().map(|k| format!("最像的 {k} 張圖")));
    names.extend(["大盤波動", "大盤 60 天漲跌", "大盤離一年高點"].map(String::from));
    names.extend(fresh::CLUES.iter().chain(&second::CLUES).map(|c| c.0.to_string()));
    let groups: Vec<&'static str> = (0..WIDTH).map(|c| GROUPS[group_of(c)]).chain(fresh::CLUES.iter().map(|c| fresh::GROUPS[c.1])).chain(second::CLUES.iter().map(|c| second::GROUPS[c.1])).collect();
    ensure!(names.len() == width && groups.len() == width, "名字的數目不對");
    Ok(Wide { x, width, names, groups })
}

/// 2010–2015 年當考題：每年 1 月 1 日以前就知道的例子、那年候選池裡營收和股數都有的列
struct Six {
    folds: Vec<Fold>,
    questions: Vec<Question>,
    later: Later,
}

impl Six {
    fn new(data: &Dataset, work: &Path, threads: usize) -> Result<Self> {
        let whole = whole(data, work)?;
        let folds = par(threads, &evolve::YEARS.collect::<Vec<_>>(), || Ok(()), |(), y| Ok(Fold::before(data, *y, new_year(*y))))?;
        Ok(Self { folds, questions: evolve::YEARS.map(|y| recurse::question(data, y, |i| whole[i])).collect(), later: Later::new(data) })
    }

    fn exam<'a>(&'a self, data: &'a Dataset, table: &'a Wide, plan: Plan, threads: usize) -> Exam<'a> {
        Exam { data, table, folds: &self.folds, questions: &self.questions, later: &self.later, plan, threads }
    }
}

fn four(v: &[f64]) -> String {
    v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(" ")
}

/// 161 個線索一起、輪流、多次遞迴驗證，選出要用的（只看 2010–2015 年）；要在沒看過的年份比第一批選好的線索好才算數。
/// `again`：配方換了以後回頭重驗——從上次七次裡至少留下一次的線索開始，要比現在用的線索好
fn step_recurse(work: &Path, again: bool, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let out = work.join(if again { "recurse_again.json" } else { "recurse.json" });
    ensure!(!out.exists(), "{} 已經有了：選好就不再改", out.display());
    let data = load(work)?;
    let table = everything(&data, work)?;
    let six = Six::new(&data, work, threads)?;
    let [plain, fresh] = earlier_cols(work)?;
    let (start, plan, rivals): (Vec<usize>, Plan, Vec<(&str, Vec<usize>)>) = if again {
        let (evolved, before) = (read(work, "again.json")?, read(work, "recurse.json")?);
        ensure!(evolved["passed"] == true, "配方沒有換，不用重驗線索");
        let plans: Vec<Plan> = serde_json::from_value(evolved["best"].clone())?;
        let left: Vec<usize> = before["clues"].as_array().context("recurse.json 沒有 clues")?.iter().filter(|c| num(c, "kept") >= 1.0).map(|c| num(c, "col") as usize).collect();
        (left, plans[0], vec![("現在用的", passed_cols(&before)?.unwrap_or(fresh))])
    } else {
        // 整欄都是缺值的（會偷看未來、不能用的）不算
        let real = |c: &usize| table.x.iter().skip(*c).step_by(table.width).any(|v| *v != 0.0);
        ((0..table.width).filter(real).collect(), Plan::live(0), vec![("第一批選好的", fresh), ("更正後的", plain)])
    };
    let exam = six.exam(&data, &table, plan, threads);
    let seen: Vec<usize> = (0..data.rows.len()).filter(|&i| data.rows[i].hot() && data.days[data.rows[i].day as usize] < new_year(2016)).collect();
    let alike = Alike::new(&table, &start, &seen, threads)?;
    let say = |s: &str| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64());
    say(&format!("{} 個候選線索、每年的考題 {:?} 列；配方：{}", start.len(), six.questions.iter().map(|q| q.rows.len()).collect::<Vec<_>>(), plan.describe()));
    let scores = exam.scores(&rivals.iter().map(|r| r.1.clone()).collect::<Vec<_>>())?;
    let rivals: Vec<(&str, Vec<f64>)> = rivals.iter().map(|r| r.0).zip(scores).collect();
    say(&format!("對手：{}", rivals.iter().map(|(n, v)| format!("{n} {:.4}（{}）", mean(v.iter().copied()), four(v))).collect::<Vec<_>>().join("、")));
    let runs = exam.recurse(&start, &alike, say)?;
    let (k, cols) = recurse::choose(&runs);
    let (gain, ahead, passed) = recurse::better(&runs, k, &rivals[0].1);
    let mut v = recurse::summary(&table, &runs, k, &cols, &rivals);
    (v["gain"], v["ahead"], v["passed"], v["plan"]) = (json!(gain), json!(ahead), json!(passed), json!(plan.describe()));
    say(&format!("選第 {} 步：{} 個線索；沒看過的那一年比{}平均多 {gain:+.4}、{ahead}／6 年比較好 → {}", k + 1, cols.len(), rivals[0].0, if passed { "過" } else { "沒過" }));
    let mut pairs = exam.together(&cols)?;
    pairs.sort_by(|a, b| a.2.total_cmp(&b.2));
    let name = |p: &(usize, usize, f64)| json!([table.names[p.0], table.names[p.1], p.2]);
    v["need_each_other"] = pairs.iter().take(12).map(name).collect();
    v["back_each_other_up"] = pairs.iter().rev().take(12).map(name).collect();
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    let mut order: Vec<&Value> = v["clues"].as_array().expect("有").iter().collect();
    order.sort_by(|a, b| num(b, "average").total_cmp(&num(a, "average")));
    for c in &order {
        println!("  {}{:<28} 平均用處 {:+.5}（量了 {} 次）；七次留下 {} 次", if c["chosen"] == true { "✓ " } else { "  " }, c["name"].as_str().unwrap_or(""), num(c, "average"), c["measured"], c["kept"]);
    }
    println!("要一起才有用：{}\n互相備援：{}", v["need_each_other"], v["back_each_other_up"]);
    Ok(())
}

/// 算過的配方成績，一行一個存檔：斷掉可以接著跑（第一行是用哪些線索，不一樣就不能接）
struct Memo {
    path: PathBuf,
    done: Vec<(Plan, Range<u64>, Vec<f64>)>,
}

impl Memo {
    fn open(path: PathBuf, cols: &[usize]) -> Result<Self> {
        let head = serde_json::to_string(cols)?;
        if !path.exists() {
            std::fs::write(&path, head + "\n")?;
            return Ok(Self { path, done: Vec::new() });
        }
        let text = std::fs::read_to_string(&path)?;
        let mut lines = text.lines();
        ensure!(lines.next() == Some(&head), "{} 是用別的線索算的", path.display());
        let done = lines.map(|l| Ok(serde_json::from_str(l)?)).collect::<Result<_>>()?;
        Ok(Self { path, done })
    }

    fn get(&mut self, plans: &[Plan], seeds: Range<u64>, make: impl FnOnce(&[Plan]) -> Result<Vec<Vec<f64>>>) -> Result<Vec<Vec<f64>>> {
        let find = |done: &[(Plan, Range<u64>, Vec<f64>)], p: &Plan| done.iter().find(|d| d.0 == *p && d.1 == seeds).map(|d| d.2.clone());
        let missing: Vec<Plan> = plans.iter().filter(|p| find(&self.done, p).is_none()).copied().collect();
        if !missing.is_empty() {
            let mut f = std::fs::OpenOptions::new().append(true).open(&self.path)?;
            for (p, v) in missing.iter().zip(make(&missing)?) {
                let line = (*p, seeds.clone(), v);
                std::io::Write::write_all(&mut f, (serde_json::to_string(&line)? + "\n").as_bytes())?;
                self.done.push(line);
            }
        }
        Ok(plans.iter().map(|p| find(&self.done, p).expect("算過")).collect())
    }
}

/// 核心 AI 的配方：七次進化、換配方驗兩次（只看 2010–2015 年）；留下來不看的那一年比較好才換
fn step_again(work: &Path, threads: usize) -> Result<()> {
    let t0 = Instant::now();
    let out = work.join("again.json");
    ensure!(!out.exists(), "{} 已經有了：配方選好就不再改", out.display());
    let data = load(work)?;
    let [_, fresh] = earlier_cols(work)?;
    let cols = passed_cols(&read(work, "recurse.json")?)?.unwrap_or(fresh);
    let table = everything(&data, work)?.only(&cols);
    let six = Six::new(&data, work, threads)?;
    let exam = six.exam(&data, &table, Plan::live(0), threads);
    let here: Vec<usize> = (0..cols.len()).collect();
    let mut memo = Memo::open(work.join("again_scores.jsonl"), &cols)?;
    println!("[{:>4.0}s] {} 個線索", t0.elapsed().as_secs_f64(), cols.len());
    let runs = again::evolve(
        Plan::live(0),
        six.folds.len(),
        |plans, seeds| memo.get(plans, seeds.clone(), |missing| exam.plans(&here, missing, seeds)),
        |s| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64()),
    )?;
    let checked: Vec<(Plan, Vec<f64>)> = memo.done.iter().filter(|d| d.1 == again::CHECK).map(|d| (d.0, d.2.clone())).collect();
    let (gain, passed) = again::honest(&runs, |p| checked.iter().find(|c| c.0 == *p).expect("重驗過").1.clone());
    let best = again::best(&checked);
    for r in &runs {
        println!("  {}：{}", r.blind.map_or("六年全看".into(), |y| format!("{} 年不看", evolve::YEARS.start + y as i32)), r.now.describe());
    }
    println!("沒看過的那一年，進化後比出發的多：{}；平均 {:+.4}、{}／6 年比較好 → {}", four(&gain), mean(gain.iter().copied()), gain.iter().filter(|g| **g > 0.0).count(), if passed { "過" } else { "沒過，配方照舊" });
    println!("重驗過 {} 個配方，最好的 {} 個：", checked.len(), best.len());
    for p in &best {
        println!("  {} {}", checked.iter().find(|c| c.0 == *p).map_or("（現在上線的）".into(), |c| format!("{:.4}（{}）", mean(c.1.iter().copied()), four(&c.1))), p.describe());
    }
    let of = |v: &[(Plan, Vec<f64>)]| v.iter().map(|(p, s)| json!({ "plan": p, "text": p.describe(), "by_year": s })).collect::<Vec<_>>();
    let first: Vec<(Plan, Vec<f64>)> = memo.done.iter().filter(|d| d.1 == again::FIRST).map(|d| (d.0, d.2.clone())).collect();
    let v = json!({
        "passed": passed, "gain": gain, "best": best, "text": best.iter().map(Plan::describe).collect::<Vec<_>>(), "cols": cols,
        "runs": runs.iter().map(|r| json!({ "blind": r.blind.map(|y| evolve::YEARS.start + y as i32), "now": r.now.describe(), "changes": r.changes.iter().map(|c| json!([c.0, c.1.describe()])).collect::<Vec<_>>() })).collect::<Vec<_>>(),
        "checked": of(&checked), "tried": of(&first),
    });
    Ok(std::fs::write(out, serde_json::to_string_pretty(&v)?)?)
}

/// 用哪幾組：從全加開始，一次拿掉一組，拿掉以後比較好就拿掉最有幫助的那一組，最多拿掉兩組（只看 2010–2015）
fn step_choose(work: &Path, threads: usize) -> Result<()> {
    let out = work.join("fresh.json");
    ensure!(!out.exists(), "{} 已經有了：選好就不再改", out.display());
    let data = load(work)?;
    let whole = whole(&data, work)?;
    let early = Early::new(&data, threads, |i| whole[i])?;
    let all = More::load(&data, work, &[true; 7])?;
    let grade = |sets: &[[bool; 7]]| {
        let tables: Vec<More> = sets.iter().map(|s| all.with(s)).collect();
        early.grade(&data, sets.len(), threads, |s, fold, rows, k| tables[s].say(&tables[s].learn(&data, fold, &RECIPES[0], k), &RECIPES[0], rows))
    };
    let name = |s: &[bool; 7]| {
        let off: Vec<&str> = fresh::GROUPS.iter().zip(s).filter(|x| !x.1).map(|x| *x.0).collect();
        if off.len() == 7 { "不加新線索".to_string() } else if off.is_empty() { "七組全加".to_string() } else { format!("不加「{}」", off.join("」「")) }
    };
    let without = |s: &[bool; 7]| -> Vec<[bool; 7]> {
        (0..7).filter(|&k| s[k]).map(|k| { let mut t = *s; t[k] = false; t }).collect()
    };
    let mut tried: Vec<([bool; 7], f64)> = Vec::new();
    let first = [[false; 7], [true; 7]];
    tried.extend(first.into_iter().zip(grade(&first)?));
    let mut now = tried[1];
    for t in &tried {
        println!("  {:.4} {}", t.1, name(&t.0));
    }
    for _ in 0..2 {
        let next = without(&now.0);
        let scores: Vec<([bool; 7], f64)> = next.iter().copied().zip(grade(&next)?).collect();
        for t in &scores {
            println!("  {:.4} {}", t.1, name(&t.0));
        }
        tried.extend(&scores);
        let best = scores.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)).expect("有");
        if best.1 <= now.1 {
            break;
        }
        now = best;
    }
    println!("選好了：{:.4} {}", now.1, name(&now.0));
    Ok(std::fs::write(out, serde_json::to_string_pretty(&json!({ "keep": now.0, "text": name(&now.0), "score": now.1, "tried": tried.iter().map(|t| json!({ "keep": t.0, "text": name(&t.0), "score": t.1 })).collect::<Vec<_>>() }))?)?)
}

/// 第一關：2010–2015 年，新配方或新線索（加森林、一年兩次）和更正後的做法比排名相關；遞迴選好的還要比第一批選好的高、至少 4 年比較好
fn step_pick(work: &Path, mode: Mode) -> Result<()> {
    let out = work.join(if mode == Mode::Second { "passed_second.json" } else { "passed.json" });
    let data = load(work)?;
    let wide = wide_rank(&data, work, "early")?;
    let dir = work.join("votes_early");
    let model = match mode {
        Mode::Fresh => Model::Fresh,
        Mode::Second => Model::Second,
        _ => Model::New,
    };
    // 沒有營收、股數的列都不比（新線索才有這個問題）
    let whole = if model == Model::New { vec![true; data.rows.len()] } else { whole(&data, work)? };
    let of = |m: Model| -> Result<Vec<f64>> { Ok(scores(&data, &wide, &dir, evolve::YEARS, m, false, LAMBDA)?.into_iter().zip(&whole).map(|(s, ok)| if *ok { s } else { f64::NAN }).collect()) };
    let new = of(model)?;
    let average = |s: &[f64]| mean(corr_by_day(&data, s).into_iter().map(|x| x.1));
    let mut passed = true;
    let mut v = json!({ "model": model, "new": average(&new) });
    for (who, rival, t) in [("更正後的做法", Model::Now, 2.0), ("第一批選好的", Model::Fresh, f64::NEG_INFINITY)] {
        if rival == Model::Fresh && mode != Mode::Second {
            continue;
        }
        let old = of(rival)?;
        let gain: Vec<(NaiveDate, f64)> = corr_by_day(&data, &new).into_iter().zip(corr_by_day(&data, &old)).map(|(a, b)| (a.0, a.1 - b.1)).collect();
        let g = verdict(&gain);
        let ahead = g["by_year"].as_object().map_or(0, |o| o.values().filter(|x| x.as_f64().is_some_and(|x| x > 0.0)).count());
        let ok = num(&g, "quarterly") > 0.0 && num(&g, "t") >= t && ahead >= 4;
        passed &= ok;
        println!("【再進化第一關】對{who}：排名相關 {:.4} → {:.4}，每季平均多 {:+.4}、t {:.2}；{ahead}／6 年比較好 {} → {}", average(&old), average(&new), num(&g, "quarterly"), num(&g, "t"), g["by_year"], if ok { "過" } else { "沒過" });
        v[if rival == Model::Now { "gain" } else { "gain_over_first" }] = g;
        v[if rival == Model::Now { "now" } else { "first" }] = json!(average(&old));
    }
    if passed {
        std::fs::write(out, serde_json::to_string_pretty(&v)?)?;
    }
    Ok(())
}

/// 每一天候選池裡的排名相關
fn corr_by_day(data: &Dataset, score: &[f64]) -> Vec<(NaiveDate, f64)> {
    by_day(&data.rows)
        .into_iter()
        .filter_map(|d| {
            let who: Vec<usize> = d.filter(|&i| score[i].is_finite() && data.rows[i].rel.is_finite()).collect();
            let date = data.days[data.rows[*who.first()?].day as usize];
            (who.len() >= MIN_STOCKS).then(|| (date, rank_corr(&who.iter().map(|&i| score[i]).collect::<Vec<_>>(), &who.iter().map(|&i| f64::from(data.rows[i].rel)).collect::<Vec<_>>())))
        })
        .collect()
}

// ---------------------------------------------------------------- 分數

/// `keep` 的列合起來的分數：每一票先在當天標準化、平均、再標準化，網路和森林照比重相加，最後扣掉 λ（和上線的步驟一樣）
fn blend(data: &Dataset, rows: &[u32], keep: &[usize], nets: &[Vec<f64>], trees: &[Vec<f64>], lambda: f64) -> Vec<f64> {
    let picked: Vec<u32> = keep.iter().map(|&k| rows[k]).collect();
    let mut days: Vec<Range<usize>> = Vec::new();
    for (k, &i) in picked.iter().enumerate() {
        match days.last_mut() {
            Some(d) if data.rows[picked[d.start] as usize].day == data.rows[i as usize].day => d.end = k + 1,
            _ => days.push(k..k + 1),
        }
    }
    let side = |votes: &[Vec<f64>]| {
        let each: Vec<Vec<f64>> = votes
            .iter()
            .map(|v| {
                let mut v: Vec<f64> = keep.iter().map(|&k| v[k]).collect();
                standardize(&mut v, &days);
                v
            })
            .collect();
        let mut v = average(&each.iter().collect::<Vec<_>>());
        standardize(&mut v, &days);
        v
    };
    let mut out = side(nets);
    if !trees.is_empty() {
        out = out.iter().zip(side(trees)).map(|(n, t)| (1.0 - WEIGHT) * n + WEIGHT * t).collect();
    }
    let ask = Ask { year: 0, rows: picked, days };
    neutralize(data, &ask, &mut out, lambda);
    out
}

/// 哪一種做法：現在的（15 個網路＋9 片森林、一年訓練兩次）、只有網路而且一年訓練一次、新配方的網路＋同樣的森林（B1）、
/// 網路和森林都多給新線索（B2）、都改用遞迴驗證選好的線索和配方（B3、B4）
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
enum Model {
    Now,
    Nets,
    New,
    Fresh,
    Second,
}

/// 每一列的分數（沒有的是 NaN）；`inside`：在新範圍（前 300 名）裡比，不然在候選池（前 150 名）裡比；`lambda`：平常波動扣幾成
fn scores(data: &Dataset, wide: &[u16], dir: &Path, years: Range<i32>, model: Model, inside: bool, lambda: f64) -> Result<Vec<f64>> {
    let mut out = vec![f64::NAN; data.rows.len()];
    let ps = parts(data, wide, years);
    for p in &ps {
        let votes = |kind: Kind, from: &Part| (0..kind.count()).map(|k| read_votes(&vote_file(dir, from, kind, k, p.half), p.rows.len())).collect::<Result<Vec<_>>>();
        let (nets, trees) = match model {
            Model::Now => (votes(Kind::Net, p)?, votes(Kind::Tree, p)?),
            Model::New => (votes(Kind::New, p)?, votes(Kind::Tree, p)?),
            Model::Fresh => (votes(Kind::FreshNet, p)?, votes(Kind::FreshTree, p)?),
            Model::Second => (votes(Kind::SecondNet, p)?, votes(Kind::SecondTree, p)?),
            Model::Nets => (votes(Kind::Net, ps.iter().find(|q| q.year == p.year && q.half == 0).context("上半年")?)?, Vec::new()),
        };
        let keep: Vec<usize> = (0..p.rows.len()).filter(|&k| if inside { wide[p.rows[k] as usize] > 0 } else { data.rows[p.rows[k] as usize].hot() }).collect();
        for (&k, v) in keep.iter().zip(blend(data, &p.rows, &keep, &nets, &trees, lambda)) {
            out[p.rows[k] as usize] = v;
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------- 成績

/// 一張名單一天的結果
#[derive(Debug, Clone, Copy)]
struct Marks {
    /// 幾檔
    n: usize,
    /// 全部、看好、不看好：上漲的比例、平均漲跌、漲跌 ÷ 平常幅度、平常幅度
    up: [f64; 3],
    ret: [f64; 3],
    rel: [f64; 3],
    m: [f64; 3],
    /// 看好、不看好裡，不在候選池（前 150 名）的比例
    out: [f64; 2],
}

impl Marks {
    /// 看好和不看好的差的一半：每一邊平均比整體好多少（整體漲得多不多不影響）
    fn half(v: [f64; 3]) -> f64 {
        (v[1] - v[2]) / 2.0
    }
}

/// 一檔股票的一天
#[derive(Debug, Clone)]
struct One {
    sid: String,
    score: f64,
    m: f64,
    ret: f64,
    outside: bool,
}

fn marks(items: &[One]) -> Option<Marks> {
    let mut v: Vec<&One> = items.iter().filter(|i| i.score.is_finite() && i.ret.is_finite()).collect();
    if v.len() < MIN_STOCKS {
        return None;
    }
    v.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.sid.cmp(&b.sid)));
    let sides = [&v[..], &v[..N], &v[v.len() - N..]];
    let of = |f: &dyn Fn(&One) -> f64| sides.map(|s| s.iter().map(|i| f(i)).sum::<f64>() / s.len() as f64);
    let out = of(&|i| f64::from(u8::from(i.outside)));
    Some(Marks { n: v.len(), up: of(&|i| f64::from(u8::from(i.ret > 0.0))), ret: of(&|i| i.ret), rel: of(&|i| i.ret.ln_1p() / i.m), m: of(&|i| i.m), out: [out[1], out[2]] })
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.filter(|x| x.is_finite()).fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    s / n
}

/// 每一季平均（照日期排）
fn quarters(v: &[(NaiveDate, f64)]) -> Vec<f64> {
    let mut m: BTreeMap<(i32, u32), (f64, f64)> = BTreeMap::new();
    for (d, x) in v {
        let e = m.entry((d.year(), d.month0() / 3)).or_default();
        *e = (e.0 + x, e.1 + 1.0);
    }
    m.into_values().map(|(s, n)| s / n).collect()
}

/// 每一天的差：平均、每季平均的平均、t、大於 0 的把握；同樣的四個只看 2021 年起
fn verdict(v: &[(NaiveDate, f64)]) -> Value {
    let one = |v: &[(NaiveDate, f64)]| {
        let q = quarters(v);
        (mean(v.iter().map(|x| x.1)), mean(q.iter().copied()), t_stat(&q), boot_p(&q, BOOT, SEED))
    };
    let recent: Vec<(NaiveDate, f64)> = v.iter().filter(|x| x.0.year() >= 2021).copied().collect();
    let (a, b) = (one(v), if recent.is_empty() { (f64::NAN, f64::NAN, f64::NAN, f64::NAN) } else { one(&recent) });
    let years: BTreeMap<i32, f64> = v.iter().map(|x| x.0.year()).collect::<BTreeSet<_>>().into_iter().map(|y| (y, mean(v.iter().filter(|x| x.0.year() == y).map(|x| x.1)))).collect();
    json!({ "mean": a.0, "quarterly": a.1, "t": a.2, "sure": a.3, "mean_2021": b.0, "quarterly_2021": b.1, "t_2021": b.2, "sure_2021": b.3, "by_year": years })
}

fn num(v: &Value, k: &str) -> f64 {
    v[k].as_f64().unwrap_or(f64::NAN)
}

/// 新範圍的名單和現在的（更正過的）名單比：每天兩邊各自的結果
fn widen(days: &[(NaiveDate, Marks, Marks)]) -> Value {
    let diff = |f: &dyn Fn(&Marks) -> f64| -> Vec<(NaiveDate, f64)> { days.iter().map(|(d, now, new)| (*d, f(new) - f(now))).collect() };
    let edge = |k: usize| move |m: &Marks| if k == 1 { m.up[1] - m.up[0] } else { m.up[0] - m.up[2] };
    let table = |from: i32, to: i32| -> Value {
        let v: Vec<&(NaiveDate, Marks, Marks)> = days.iter().filter(|d| (from..to).contains(&d.0.year())).collect();
        let side = |pick: &dyn Fn(&(NaiveDate, Marks, Marks)) -> Marks| {
            let a = |f: &dyn Fn(&Marks) -> f64| mean(v.iter().map(|d| f(&pick(d))));
            json!({
                "stocks": a(&|m| m.n as f64), "up": [a(&|m| m.up[0]), a(&|m| m.up[1]), a(&|m| m.up[2])], "ret": [a(&|m| m.ret[0]), a(&|m| m.ret[1]), a(&|m| m.ret[2])],
                "rel": [a(&|m| m.rel[0]), a(&|m| m.rel[1]), a(&|m| m.rel[2])], "m_ratio": [a(&|m| m.m[1] / m.m[0]), a(&|m| m.m[2] / m.m[0])], "outside_150": m_out(&a),
            })
        };
        json!({ "days": v.len(), "now": side(&|d| d.1), "new": side(&|d| d.2) })
    };
    fn m_out(a: &dyn Fn(&dyn Fn(&Marks) -> f64) -> f64) -> [f64; 2] {
        [a(&|m| m.out[0]), a(&|m| m.out[1])]
    }
    let years: BTreeSet<i32> = days.iter().map(|d| d.0.year()).collect();
    json!({
        "days": days.len(), "from": days[0].0.to_string(), "to": days[days.len() - 1].0.to_string(),
        "rel": verdict(&diff(&|m| Marks::half(m.rel))), "up": verdict(&diff(&|m| Marks::half(m.up))), "ret": verdict(&diff(&|m| Marks::half(m.ret))),
        "up_top": verdict(&diff(&edge(1))), "up_bottom": verdict(&diff(&edge(2))),
        "all": table(0, 9999), "since_2021": table(2021, 9999), "by_year": years.into_iter().map(|y| (y.to_string(), table(y, y + 1))).collect::<BTreeMap<_, _>>(),
    })
}

/// 名單換範圍的條件（docs/preregistration/stock_range_300.md 的 B1）
fn wide_gates(v: &Value) -> [bool; 5] {
    let (rel, up, top, bottom) = (&v["rel"], &v["up"], &v["up_top"], &v["up_bottom"]);
    [
        num(rel, "quarterly") > 0.0 && num(rel, "t") >= 2.0,
        num(up, "mean") > 0.0 && num(up, "sure") >= 0.8,
        num(top, "mean") >= -0.005 && num(bottom, "mean") >= -0.005,
        num(rel, "mean_2021") > 0.0 && num(up, "mean_2021") >= 0.0,
        v["all"]["new"]["m_ratio"][0].as_f64().unwrap_or(0.0) >= 2.0 / 3.0,
    ]
}

/// 提升樹的四個條件（docs/preregistration/stock_rank_trees.md 第二關，照原本的）；`days` 的 `old` 是只有網路、一年訓練一次的
fn tree_gates(days: &[Day]) -> Value {
    let compared: Vec<Compared> = days.iter().filter_map(Compared::of).collect();
    let on: BTreeSet<NaiveDate> = compared.iter().map(|c| c.date).collect();
    let corr = |d: &Day, key: fn(&Item) -> f64| {
        let v: Vec<&Item> = d.items.iter().filter(|i| i.new.is_finite() && i.old.is_finite() && i.ret.is_finite()).collect();
        rank_corr(&v.iter().map(|i| key(i)).collect::<Vec<_>>(), &v.iter().map(|i| i.ret.ln_1p() / i.m).collect::<Vec<_>>())
    };
    let ic: Vec<(NaiveDate, f64, f64)> = days.iter().filter(|d| on.contains(&d.date)).map(|d| (d.date, corr(d, |i| i.new), corr(d, |i| i.old))).collect();
    let gain = verdict(&ic.iter().map(|x| (x.0, x.1 - x.2)).collect::<Vec<_>>());
    let (top, bottom) = (mean(compared.iter().map(Compared::gain_top)), mean(compared.iter().map(Compared::gain_bot)));
    let m_ratio = mean(compared.iter().map(|c| c.new_top.m / c.all.m));
    let passed = [
        num(&gain, "quarterly") > 0.0 && num(&gain, "t") >= 2.0,
        (top + bottom) / 2.0 >= 0.0 && top >= -0.005 && bottom >= -0.005,
        num(&gain, "quarterly_2021") > 0.0,
        m_ratio >= 2.0 / 3.0,
    ];
    json!({
        "rank_corr_new": mean(ic.iter().map(|x| x.1)), "rank_corr_nets": mean(ic.iter().map(|x| x.2)), "rank_corr_new_2021": mean(ic.iter().filter(|x| x.0.year() >= 2021).map(|x| x.1)),
        "gain": gain, "gain_top": top, "gain_bottom": bottom, "m_ratio": m_ratio, "passed": passed, "all_passed": passed.iter().all(|p| *p),
    })
}

/// 看好、不看好、全部：每一段年份的上漲比例、平均漲跌
fn list_table(compared: &[Compared]) -> Value {
    let table = |from: i32, to: i32| {
        let v: Vec<&Compared> = compared.iter().filter(|c| (from..to).contains(&c.date.year())).collect();
        let a = |f: &dyn Fn(&Compared) -> f64| mean(v.iter().map(|c| f(c)));
        json!({
            "days": v.len(), "up": [a(&|c| c.all.up), a(&|c| c.new_top.up), a(&|c| c.new_bot.up)], "ret": [a(&|c| c.all.ret), a(&|c| c.new_top.ret), a(&|c| c.new_bot.ret)],
            "old_up": [a(&|c| c.old_top.up), a(&|c| c.old_bot.up)], "open_up": [a(&|c| c.all.open_up), a(&|c| c.new_top.open_up), a(&|c| c.new_bot.open_up)],
        })
    };
    let years: BTreeSet<i32> = compared.iter().map(|c| c.date.year()).collect();
    json!({ "all": table(0, 9999), "since_2021": table(2021, 9999), "by_year": years.into_iter().map(|y| (y.to_string(), table(y, y + 1))).collect::<BTreeMap<_, _>>() })
}

/// 每天要比的列：`listed` 說哪些列在名單的範圍裡
fn listing(data: &Dataset, span: &Range<i32>, listed: impl Fn(usize) -> bool) -> Vec<(NaiveDate, Vec<usize>)> {
    by_day(&data.rows)
        .into_iter()
        .map(|d| (data.days[data.rows[d.start].day as usize], d.filter(|&i| listed(i)).collect::<Vec<usize>>()))
        .filter(|(date, who)| span.contains(&date.year()) && !who.is_empty())
        .collect()
}

/// 一天的名單：兩種分數
fn day(data: &Dataset, (date, who): &(NaiveDate, Vec<usize>), new: &[f64], old: &[f64]) -> Day {
    let item = |&i: &usize| {
        let r = &data.rows[i];
        let simple = |v: f32| f64::from(v).exp_m1();
        Item { sid: data.sids[r.sid as usize].clone(), new: new[i], old: old[i], m: f64::from(r.m), ret: simple(r.ret), open: simple(r.open) }
    };
    Day { date: *date, items: who.iter().map(item).collect() }
}

/// 給燈號、緩衝的檢驗程式讀的（`rank`：那天在新範圍的名次）
fn save_items(path: &Path, data: &Dataset, list: &[(NaiveDate, Vec<usize>)], new: &[f64], old: &[f64], wide: &[u16]) -> Result<()> {
    let mut csv = String::from("date,sid,new,old,m,ret,open,rank\n");
    for l in list {
        for (o, &i) in day(data, l, new, old).items.iter().zip(&l.1) {
            csv.push_str(&format!("{},{},{},{},{},{},{},{}\n", l.0, o.sid, o.new, o.old, o.m, o.ret, o.open, wide[i]));
        }
    }
    Ok(std::fs::write(path, csv)?)
}

/// 每一列在 `list` 那天的名單裡由最後面數來的位置（0～1，愈大愈看好；不在名單裡是 NaN）
fn places(data: &Dataset, list: &[(NaiveDate, Vec<usize>)], score: &[f64]) -> Vec<f64> {
    let mut place = vec![f64::NAN; data.rows.len()];
    for (_, who) in list {
        let mut order: Vec<usize> = who.iter().copied().filter(|&i| score[i].is_finite()).collect();
        order.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then_with(|| data.rows[a].sid.cmp(&data.rows[b].sid)));
        let n = order.len() as f64;
        order.iter().enumerate().for_each(|(k, &i)| place[i] = 1.0 - (k as f64 + 0.5) / n);
    }
    place
}

fn ones(data: &Dataset, l: &(NaiveDate, Vec<usize>), s: &[f64]) -> Vec<One> {
    let items = day(data, l, s, s).items;
    items.into_iter().zip(&l.1).map(|(o, &i)| One { sid: o.sid, score: o.new, m: o.m, ret: o.ret, outside: !data.rows[i].hot() }).collect()
}

fn step_grade(work: &Path, part: &str) -> Result<()> {
    let out = if part == "final" { PathBuf::from(OUT) } else { work.join(format!("{part}.json")) };
    ensure!(part != "final" || !out.exists(), "{} 已經有了：只算一次", out.display());
    let data = load(work)?;
    let wide = wide_rank(&data, work, part)?;
    let (span, dir) = (years(part)?, work.join(format!("votes_{part}")));
    let score = |m: Model, inside: bool| scores(&data, &wide, &dir, span.clone(), m, inside, LAMBDA);
    // 線圖比對的原始比例（第一次正式檢驗留下的，只有 2016 年起）
    let mut kept: HashMap<(NaiveDate, String), f64> = HashMap::new();
    for l in std::fs::read_to_string(work.join("items.csv"))?.lines().skip(1) {
        let c: Vec<&str> = l.split(',').collect();
        kept.insert((c[0].parse()?, c[1].to_string()), c[3].parse()?);
    }
    let chart: Vec<f64> = data.rows.iter().map(|r| kept.get(&(data.days[r.day as usize], data.sids[r.sid as usize].clone())).copied().unwrap_or(f64::NAN)).collect();
    // 現在的名單只從選股範圍（約 100 檔）挑；2012 年以前入選的太少，改用成交前 100 名
    let panel = listing(&data, &span, |i| if part == "final" { data.rows[i].panel } else { (1..=100).contains(&data.rows[i].liq) });
    let versus = |new: &[f64], old: &[f64]| -> Vec<Day> { panel.iter().map(|l| day(&data, l, new, old)).collect() };

    // A：更正重考
    let (now, nets) = (score(Model::Now, false)?, score(Model::Nets, false)?);
    let compared: Vec<Compared> = versus(&now, &chart).iter().filter_map(Compared::of).collect();
    let fixed: Option<(ListGates, Value)> = (!compared.is_empty()).then(|| (list_gates(&compared), list_table(&compared)));
    let trees = tree_gates(&versus(&now, &nets));
    let (fixed_model, fixed_score) = if trees["all_passed"] == true { (Model::Now, &now) } else { (Model::Nets, &nets) };
    save_items(&work.join(format!("{part}_now.csv")), &data, &panel, fixed_score, &chart, &wide)?;
    // B：再進化的第二關。進來考的只有一個：遞迴驗證選好的（第一關過了才有），不然是第一批新線索
    let entrant = if work.join("passed_second.json").exists() { Some(Model::Second) } else { work.join("passed.json").exists().then_some(Model::Fresh) };
    let new = entrant.map(|m| score(m, false)).transpose()?;
    let evolved = new.as_ref().map(|new| tree_gates(&versus(new, fixed_score)));
    let (model, inside_100) = match (&new, &evolved, entrant) {
        (Some(new), Some(v), Some(entrant)) => {
            save_items(&work.join(format!("{part}_new.csv")), &data, &panel, new, &chart, &wide)?;
            if v["all_passed"] == true { (entrant, new) } else { (fixed_model, fixed_score) }
        }
        _ => (fixed_model, fixed_score),
    };
    // C：從前 300 名裡挑。現在的燈號照名次：換成「由最後面數來的位置」，給燈號的檢驗當對手
    let far = score(model, true)?;
    let range = listing(&data, &span, |i| wide[i] > 0);
    save_items(&work.join(format!("{part}_wide.csv")), &data, &range, &far, &places(&data, &panel, inside_100), &wide)?;
    let by_date: HashMap<NaiveDate, &(NaiveDate, Vec<usize>)> = range.iter().map(|l| (l.0, l)).collect();
    let pairs: Vec<(NaiveDate, Marks, Marks)> =
        panel.iter().filter_map(|l| Some((l.0, marks(&ones(&data, l, inside_100))?, marks(&ones(&data, by_date.get(&l.0)?, &far))?))).collect();
    let wider = widen(&pairs);
    let gates = wide_gates(&wider);

    let table = |s: &[f64]| list_table(&versus(s, s).iter().filter_map(Compared::of).collect::<Vec<_>>());
    // 只供參考：來源沒有留後來下市公司的營收，入選的（要求資料齊）2016、2017 年少了幾檔；改成成交前 100 名、不管資料齊不齊
    let anyone = listing(&data, &span, |i| (1..=100).contains(&data.rows[i].liq));
    let loose = list_table(&anyone.iter().map(|l| day(&data, l, fixed_score, fixed_score)).filter_map(|d| Compared::of(&d)).collect::<Vec<_>>());
    let v = json!({
        "plan": "docs/preregistration/stock_range_300.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "part": part, "blank": BLANK, "wide": WIDE,
        "list_vs_chart": fixed.as_ref().map(|f| json!({ "gates": f.0, "table": f.1 })),
        "list": table(fixed_score), "list_top_100": loose, "trees_vs_nets": trees, "fixed_model": fixed_model,
        "evolved_list": new.as_ref().map(|s| table(s)), "evolved_vs_fixed": evolved, "entrant": entrant, "model": model,
        "wide_vs_now": wider, "wide_passed": gates, "wide_all_passed": gates.iter().all(|g| *g),
    });
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    report(&v, fixed.as_ref().map(|f| &f.0));
    Ok(())
}

fn report(v: &Value, fixed: Option<&ListGates>) {
    let pc = |x: f64| format!("{:.1}", x * 100.0);
    let at = |t: &Value, a: &str, i: usize| t[a][i].as_f64().unwrap_or(f64::NAN);
    if let Some(g) = fixed {
        println!("【A1 名單】比線圖比對：進步 {:+.2} 點（每季 {:+.2}、t {:.2}）；看好 {:+.2}、不看好 {:+.2}；2021 年起 {:+.2}、把握 {:.1}%；平常幅度 {:.3}；報酬差 t {:.2} → {:?}",
            g.gain * 100.0, g.gain_quarterly * 100.0, g.t, g.gain_top * 100.0, g.gain_bot * 100.0, g.gain_2021 * 100.0, g.p_2021 * 100.0, g.m_ratio, g.spread_t, g.passed);
    }
    for (who, k) in [("更正後", "list"), ("更正後，成交前 100 名不管資料齊不齊", "list_top_100"), ("再進化", "evolved_list")] {
        for (name, years) in [("全部", "all"), ("2021 年起", "since_2021")] {
            let t = &v[k][years];
            if t.is_object() {
                println!("【{who}】{name} {} 天：上漲比例 全部 {}、看好 {}、不看好 {}；平均漲跌 {:+.2}%／{:+.2}%／{:+.2}%", t["days"], pc(at(t, "up", 0)), pc(at(t, "up", 1)), pc(at(t, "up", 2)),
                    at(t, "ret", 0) * 100.0, at(t, "ret", 1) * 100.0, at(t, "ret", 2) * 100.0);
            }
        }
    }
    for (name, k) in [("A2 提升樹（對只有網路）", "trees_vs_nets"), ("B 再進化（對更正後）", "evolved_vs_fixed")] {
        let t = &v[k];
        if t.is_object() {
            println!("【{name}】排名相關 {:.4}（對手 {:.4}），每季多 {:+.4}、t {:.2}；2021 年起 {:+.4}；看好 {:+.2}、不看好 {:+.2} 點；平常幅度 {:.3} → {}；{}", num(t, "rank_corr_new"), num(t, "rank_corr_nets"),
                num(&t["gain"], "quarterly"), num(&t["gain"], "t"), num(&t["gain"], "quarterly_2021"), num(t, "gain_top") * 100.0, num(t, "gain_bottom") * 100.0, num(t, "m_ratio"), t["passed"], t["gain"]["by_year"]);
        }
    }
    println!("選好的做法：{}", v["model"]);
    report_range(&v["wide_vs_now"], "前 300 名");
    println!("【C 範圍】五個條件 {} → {}", v["wide_passed"], if v["wide_all_passed"] == true { "名單這一關過" } else { "沒過" });
}

/// 新範圍和現在的比（[`widen`] 的結果）
fn report_range(w: &Value, new: &str) {
    let pc = |x: f64| format!("{:.1}", x * 100.0);
    let at = |t: &Value, a: &str, i: usize| t[a][i].as_f64().unwrap_or(f64::NAN);
    for (name, k) in [("全部", "all"), ("2021 年起", "since_2021")] {
        for (who, side) in [("現在", "now"), (new, "new")] {
            let t = &w[k][side];
            println!("【C 範圍】{name}，{who}（{:.0} 檔）：上漲比例 {}、看好 {}、不看好 {}；平均漲跌 {:+.2}%／{:+.2}%／{:+.2}%；平常幅度 {:.2}／{:.2} 倍；150 名以外 {}%／{}%", num(t, "stocks"), pc(at(t, "up", 0)), pc(at(t, "up", 1)), pc(at(t, "up", 2)),
                at(t, "ret", 0) * 100.0, at(t, "ret", 1) * 100.0, at(t, "ret", 2) * 100.0, at(t, "m_ratio", 0), at(t, "m_ratio", 1), pc(at(t, "outside_150", 0)), pc(at(t, "outside_150", 1)));
        }
    }
    for (name, k, unit) in [("漲跌÷平常幅度", "rel", 1.0), ("上漲比例（點）", "up", 100.0), ("  看好", "up_top", 100.0), ("  不看好", "up_bottom", 100.0), ("平均漲跌（%）", "ret", 100.0)] {
        let x = &w[k];
        let years: Vec<String> = x["by_year"].as_object().map(|o| o.iter().map(|(y, v)| format!("{y} {:+.2}", v.as_f64().unwrap_or(f64::NAN) * unit)).collect()).unwrap_or_default();
        println!("【C 範圍】{name} 多 {:+.3}，t {:.2}、把握 {:.1}%；2021 年起 {:+.3}（把握 {:.1}%）；{}", num(x, "mean") * unit, num(x, "t"), num(x, "sure") * 100.0, num(x, "mean_2021") * unit, num(x, "sure_2021") * 100.0, years.join("、"));
    }
}

/// 訓練、第一關是哪一種：現在的、換配方（`--new`）、新線索（`--fresh`）、遞迴驗證選好的（`--second`）
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Mode {
    Now,
    New,
    Fresh,
    Second,
}

/// 每晚的程式（`live::rank`）排出來的，和考試存的分數（final_wide.csv）逐檔核對：現在這一段模型的日子裡平均挑 5 天，加上最後一天。
/// 只比分數和名次，不看漲跌
fn step_live(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let model = live::Model::load(&db.with_file_name(live::MODEL_FILE))?;
    let mut want: BTreeMap<NaiveDate, BTreeMap<String, f64>> = BTreeMap::new();
    for line in std::fs::read_to_string(work.join("final_wide.csv"))?.lines().skip(1) {
        let mut f = line.split(',');
        let (Some(day), Some(sid), Some(score)) = (f.next(), f.next(), f.next()) else { bail!("final_wide.csv 有一行讀不懂") };
        let day: NaiveDate = day.parse()?;
        if day >= model.head.from {
            want.entry(day).or_default().insert(sid.to_string(), score.parse()?);
        }
    }
    let every = want.len().div_ceil(5).max(1);
    let keep: BTreeSet<NaiveDate> = want.keys().copied().step_by(every).chain(want.keys().next_back().copied()).collect();
    let mut worst = 0.0f64;
    for (day, want) in want.iter().filter(|(d, _)| keep.contains(d)) {
        let t0 = Instant::now();
        let r = live::rank(db, &model, *day, "", threads)?.list;
        let got: BTreeMap<&str, f64> = r.stocks.iter().map(|s| (s.stock_id.as_str(), s.score)).collect();
        let off = got.iter().filter_map(|(id, v)| Some((v - want.get(*id)?).abs())).fold(0.0, f64::max);
        let (lost, more): (Vec<&String>, Vec<&&str>) =
            (want.keys().filter(|id| !got.contains_key(id.as_str())).collect(), got.keys().filter(|id| !want.contains_key(**id)).collect());
        let mut order: Vec<(&String, f64)> = want.iter().map(|(id, v)| (id, *v)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
        let same = |a: Vec<&str>, b: Vec<&str>| a.iter().filter(|x| b.contains(x)).count();
        let ids: Vec<&str> = order.iter().map(|x| x.0.as_str()).collect();
        println!(
            "{day}：考試 {} 檔、每晚的程式 {} 檔（少 {lost:?}、多 {more:?}）；分數差最多 {off:.1e}；看好 {}/10、不看好 {}/10 相同；{:.0} 秒",
            want.len(),
            got.len(),
            same(r.top().iter().map(|s| s.stock_id.as_str()).collect(), ids[..N].to_vec()),
            same(r.bottom().iter().map(|s| s.stock_id.as_str()).collect(), ids[ids.len() - N..].to_vec()),
            t0.elapsed().as_secs_f64()
        );
        worst = worst.max(off);
    }
    println!("分數差最多 {worst:.1e}");
    Ok(())
}

fn main() -> Result<()> {
    let mut a = std::env::args().skip(1);
    let step = a.next().context("要跑哪一步：range、train、evolve、clues、choose、recurse、again、recurse-again、pick、grade、repair、live")?;
    let (mut work, mut threads, mut part, mut db, mut mode) = (PathBuf::new(), 10, String::new(), PathBuf::from("data/fincial.db"), Mode::Now);
    while let Some(k) = a.next() {
        if let Some(m) = [("--new", Mode::New), ("--fresh", Mode::Fresh), ("--second", Mode::Second)].into_iter().find(|x| x.0 == k) {
            mode = m.1;
            continue;
        }
        let v = a.next().with_context(|| format!("{k} 後面少了東西"))?;
        match k.as_str() {
            "--work" => work = v.into(),
            "--threads" => threads = v.parse()?,
            "--part" => part = v,
            "--db" => db = v.into(),
            _ => bail!("看不懂 {k}"),
        }
    }
    let t0 = Instant::now();
    match step.as_str() {
        "range" => step_range(&db, &work, threads)?,
        "train" => step_train(&work, &part, mode, threads)?,
        "evolve" => step_evolve(&work, threads)?,
        "clues" => step_clues(&db, &work, mode, threads)?,
        "recurse" => step_recurse(&work, false, threads)?,
        "again" => step_again(&work, threads)?,
        "recurse-again" => step_recurse(&work, true, threads)?,
        "choose" => step_choose(&work, threads)?,
        "pick" => step_pick(&work, mode)?,
        "grade" => step_grade(&work, &part)?,
        "live" => step_live(&db, &work, threads)?,
        "renew-train" => renew::train(&db, &work, threads)?,
        "renew-same" => renew::same(&work)?,
        "renew" => renew::design(&work, threads)?,
        "newdata-clues" => newdata::clues(&db, &work, threads)?,
        "newdata-sizes" => newdata::sizes(&work)?,
        "newdata-check" => newdata::placebo(&work, threads)?,
        "newdata" => newdata::exam(&work, threads)?,
        // 時光機（docs/preregistration/stock_replay.md）；--part 是最多訓練幾個（先量時間用）
        "replay-train" => replay::train(&work, threads, if part.is_empty() { usize::MAX } else { part.parse()? })?,
        "replay-check" => replay::check(&work, threads)?,
        "replay" => replay::exam(&work, threads)?,
        "think-raw" => raw::build(&db, &work, threads)?,
        "think-check" => think::check(&work, threads)?,
        "think" => think::exam(&work, threads)?,
        // 搬進每晚接著學用的資料庫（放在 --db 的資料夾裡）
        "think-export" => think::export(&work, db.parent().context("--db 的資料夾")?)?,
        // 每晚用的程式和考試的一不一樣（--work 是 stock_think.db 的資料夾）
        "think-same" => think::same(&work, threads)?,
        "think-same-days" => think::same_days(&db, &work, part.parse().unwrap_or(4), threads)?,
        // 多了一種新資料（docs/preregistration/stock_more_data.md）；--part 是零股原始檔的資料夾、成績放哪裡
        "odd-clues" => more::clues(&more::ODD, &db, &work, Path::new(&part), threads)?,
        "odd-first" => more::first(&more::ODD, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "odd-check" => more::check(&more::ODD, &work, threads)?,
        "odd" => more::exam(&more::ODD, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "us-clues" => more::clues(&more::US, &db, &work, Path::new(&part), threads)?,
        "us-first" => more::first(&more::US, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "us-check" => more::check(&more::US, &work, threads)?,
        "us" => more::exam(&more::US, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "queue-clues" => more::clues(&more::QUEUE, &db, &work, Path::new(&part), threads)?,
        "queue-first" => more::first(&more::QUEUE, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "queue-check" => more::check(&more::QUEUE, &work, threads)?,
        "queue" => more::exam(&more::QUEUE, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "wiki-clues" => more::clues(&more::WIKI, &db, &work, Path::new(&part), threads)?,
        "wiki-first" => more::first(&more::WIKI, &work, db.parent().context("--db 的資料夾")?, threads)?,
        "wiki-check" => more::check(&more::WIKI, &work, threads)?,
        "wiki" => more::exam(&more::WIKI, &work, db.parent().context("--db 的資料夾")?, threads)?,
        // 停損、停利、等跌再買（docs/preregistration/list_exits.md）
        "exits" => exits::run(&db, &work, threads)?,
        "exits-years" => exits::by_year(&db, &work, threads)?,
        // 要拿多少錢去買、同一個產業最多買幾檔（docs/preregistration/list_sizing.md）
        "sizing" => sizing::run(&db, &work, threads)?,
        // 照單子做，和直接放 0050 比（docs/preregistration/list_vs_0050.md）
        "follow" => follow::run(&db, &work, threads)?,
        "follow-new" => follow::run_new(&db, &work, threads)?,
        "exits-path" => exits::path(&db, &work, threads)?,
        "exits-lists" => exits::dump(&db, &work, threads, Path::new("data/research/list_dump.json"))?,
        "repair" if part == "early" => repair::design(&work, threads)?,
        "repair" if part == "final" => repair::exam(&work)?,
        _ => bail!("看不懂 {step}"),
    }
    println!("（{:.0} 秒）", t0.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(m: u32, day: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, m, day).unwrap()
    }

    fn one(k: usize, ret: f64) -> One {
        One { sid: format!("{k:04}"), score: -(k as f64), m: 0.1, ret, outside: k % 2 == 1 }
    }

    #[test]
    fn a_day_needs_all_four_kinds_of_data() {
        let day = d(3, 31);
        let full = Dates([vec![d(3, 30)], vec![d(3, 21)], vec![d(3, 31)], vec![d(1, 20)]]);
        assert!(full.complete_on(day));
        assert!(!full.complete_on(d(4, 20)), "每日的太舊");
        assert!(!Dates([vec![d(3, 30)], vec![d(4, 1)], vec![d(3, 31)], vec![d(3, 10)]]).complete_on(day), "只有之後的不算");
        assert!(!Dates([vec![d(3, 30)], vec![d(3, 30)], vec![d(3, 31)], vec![]]).complete_on(day), "沒有月營收");
    }

    /// 線索、配方各自過或沒過，最後用哪一份
    #[test]
    fn what_was_decided_follows_what_passed() {
        let work = std::env::temp_dir().join(format!("fincial_decided_{}", std::process::id()));
        std::fs::create_dir_all(&work).unwrap();
        let write = |name: &str, v: Value| std::fs::write(work.join(name), v.to_string()).unwrap();
        let plan = Plan { hide: 2, ..Plan::live(0) };
        write("fresh.json", json!({ "keep": [true, false, false, false, false, false, false] }));
        write("recurse.json", json!({ "passed": false, "cols": [1, 100] }));
        assert!(Decided::new(&work).is_err(), "配方還沒進化");
        write("again.json", json!({ "passed": false, "best": [plan, plan, plan] }));
        assert_eq!(Decided::new(&work).unwrap(), None, "都沒有換");
        // 只有線索過：網路和樹同一份，配方照舊
        write("recurse.json", json!({ "passed": true, "cols": [1, 100] }));
        let live: Vec<Plan> = (0..3).map(Plan::live).collect();
        assert_eq!(Decided::new(&work).unwrap(), Some(Decided { nets: vec![1, 100], trees: vec![1, 100], plans: live }));
        // 配方也過：要先回頭重驗線索
        write("again.json", json!({ "passed": true, "best": [plan, plan, plan] }));
        assert!(Decided::new(&work).is_err());
        write("recurse_again.json", json!({ "passed": false, "cols": [7] }));
        assert_eq!(Decided::new(&work).unwrap(), Some(Decided { nets: vec![1, 100], trees: vec![1, 100], plans: vec![plan; 3] }));
        write("recurse_again.json", json!({ "passed": true, "cols": [7] }));
        assert_eq!(Decided::new(&work).unwrap().unwrap().nets, [7]);
        // 只有配方過：線索照第一批選好的，樹也和第一批一樣（全部原本的線索加上新的）
        write("recurse.json", json!({ "passed": false, "cols": [1, 100] }));
        write("recurse_again.json", json!({ "passed": false, "cols": [7] }));
        let d = Decided::new(&work).unwrap().unwrap();
        let new: Vec<usize> = d.trees.iter().copied().filter(|c| *c >= WIDTH).collect();
        assert!(!new.is_empty() && new.iter().all(|c| fresh::CLUES[c - WIDTH].1 == 0) && d.nets.ends_with(&new));
        assert_eq!(d.trees.len(), WIDTH + new.len());
        assert!(blank_cols().iter().all(|c| !d.nets.contains(c)));
        std::fs::remove_dir_all(&work).unwrap();
    }

    #[test]
    fn scores_already_measured_are_not_measured_again() {
        let path = std::env::temp_dir().join(format!("fincial_memo_{}", std::process::id()));
        let (a, b) = (Plan::live(0), Plan::live(1));
        let mut m = Memo::open(path.clone(), &[3, 5]).unwrap();
        assert_eq!(m.get(&[a, b], 0..2, |p| Ok(vec![vec![0.1, 0.25]; p.len()])).unwrap(), vec![vec![0.1, 0.25]; 2]);
        // 接著跑：讀得回來，沒算過的才算；換一組亂數要另外算
        let mut m = Memo::open(path.clone(), &[3, 5]).unwrap();
        assert_eq!(m.get(&[b, a], 0..2, |_| panic!("算過了")).unwrap()[0], [0.1, 0.25]);
        assert_eq!(m.get(&[a], 2..6, |p| Ok(vec![vec![0.5, 0.5]; p.len()])).unwrap(), [[0.5, 0.5]]);
        assert!(Memo::open(path.clone(), &[3]).is_err(), "別的線索算的不能接");
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn marks_take_the_first_and_last_ten() {
        // 60 檔：前 10 名都漲 10%，最後 10 名都跌 5%，中間不動
        let items: Vec<One> = (0..60).map(|k| one(k, if k < 10 { 0.1 } else if k >= 50 { -0.05 } else { 0.0 })).collect();
        let m = marks(&items).unwrap();
        assert_eq!((m.n, m.up), (60, [10.0 / 60.0, 1.0, 0.0]));
        assert!((m.ret[1] - 0.1).abs() < 1e-12 && (m.ret[2] + 0.05).abs() < 1e-12);
        assert_eq!((m.out, Marks::half(m.up)), ([0.5, 0.5], 0.5));
        assert!(marks(&items[..49]).is_none(), "不到 50 檔不算");
        // 結果還不知道的不算
        let mut unknown = items.clone();
        unknown[0].ret = f64::NAN;
        assert_eq!(marks(&unknown).unwrap().n, 59);
    }

    #[test]
    fn a_wider_range_has_to_be_better_on_every_count() {
        // 44 季：新的每天兩邊各多 10%（有一點雜訊）
        let day = |k: i32| NaiveDate::from_ymd_opt(2016 + k / 4, (k % 4 * 3 + 1) as u32, 5).unwrap();
        let base = Marks { n: 100, up: [0.5, 0.6, 0.45], ret: [0.0, 0.02, -0.01], rel: [0.0, 0.2, -0.1], m: [0.1, 0.08, 0.1], out: [0.0, 0.0] };
        let better = |k: i32, by: f64| Marks { up: [0.5, 0.6 + by + 0.01 * f64::from(k % 3 - 1), 0.45 - by], rel: [0.0, 0.2 + by, -0.1 - by - 0.01 * f64::from(k % 2)], ..base };
        let days = |by: f64| (0..44).map(|k| (day(k), base, better(k, by))).collect::<Vec<_>>();
        assert_eq!(wide_gates(&widen(&days(0.05))), [true; 5]);
        assert_eq!(wide_gates(&widen(&days(-0.05)))[..4], [false; 4]);
        let mut still: Vec<_> = days(0.05);
        still.iter_mut().for_each(|d| d.2.m[1] = 0.05);
        assert!(!wide_gates(&widen(&still))[4], "看好名單都是不太會動的股票");
    }

    #[test]
    fn scores_blend_like_the_live_steps() {
        use fincial_app::stockrank::data::Row;
        let row = |day: u32, sid: u32| Row { day, sid, liq: 1, panel: true, known: None, m: 0.1 + sid as f32 * 0.01, ret: 0.0, rel: 0.0, open: 0.0 };
        let data = Dataset { days: vec![d(1, 2), d(1, 9)], sids: (0..4).map(|i| i.to_string()).collect(), entry: vec![d(1, 1); 4], rows: (0..8).map(|i| row(i / 4, i % 4)).collect(), shape: vec![], x: vec![] };
        let rows: Vec<u32> = (0..8).collect();
        let nets = vec![vec![1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0], vec![2.0, 4.0, 6.0, 8.0, 8.0, 6.0, 4.0, 2.0]];
        let trees = vec![vec![1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]];
        // 每一票都一樣的順序；m 跟著代號變大，扣掉一半的關聯
        let v = blend(&data, &rows, &(0..8).collect::<Vec<_>>(), &nets, &trees, LAMBDA);
        let z = 1.5 / 1.25f64.sqrt();
        assert!((v[3] - z * 0.5).abs() < 1e-6 && (v[4] - z * 0.5).abs() < 1e-6, "{v:?}");
        // 只留第一天的前三檔：平均、標準差照留下的算
        let v = blend(&data, &rows, &[0, 1, 2], &nets, &[], LAMBDA);
        assert!((v[2] - 0.5 * 1.5f64.sqrt()).abs() < 1e-6 && v[1].abs() < 1e-9 && v.len() == 3);
    }
}

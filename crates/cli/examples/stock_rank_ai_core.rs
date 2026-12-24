//! 核心 AI 學「同一天裡誰比較會漲、誰比較會跌」的檢驗（docs/preregistration/stock_rank_ai_core.md，2026-12-22 事先設定）。
//!
//! 照順序跑（每一步都印花了多久、最多用多少記憶體）：
//! ```text
//! cargo build --offline --release -p fincial-cli --example stock_rank_ai_core
//! target/release/examples/stock_rank_ai_core data   --work <暫存資料夾>   # 建例子和線索
//! target/release/examples/stock_rank_ai_core check  --work <暫存資料夾>   # 四個技術檢查
//! target/release/examples/stock_rank_ai_core evolve --work <暫存資料夾>   # 自我進化、λ、線索有沒有幫助：只看 2010–2015
//! target/release/examples/stock_rank_ai_core check  --work <暫存資料夾>   # 用選好的配方再檢查一次
//! target/release/examples/stock_rank_ai_core look   --work <暫存資料夾>   # 排名相關是哪裡來的（還是只看 2010–2015）
//! target/release/examples/stock_rank_ai_core final  --work <暫存資料夾>   # 2016–2026 只跑一次，寫 data/stock_rank_ai_core.json
//! # 正式檢驗以後（都不改正式的結果）
//! target/release/examples/stock_rank_ai_core today  --work <暫存資料夾>   # 最近一個交易日：新名單和現行的差在哪
//! target/release/examples/stock_rank_ai_core again  --work <暫存資料夾>   # 訓練改快以後，2016–2026 重算一次，只和正式檢驗核對
//! target/release/examples/stock_rank_ai_core wider  --work <暫存資料夾>   # 還有沒有空間：更大的網路、更強的衰減（只看 2010–2015）
//! target/release/examples/stock_rank_ai_core often  --work <暫存資料夾>   # 還有沒有空間：一年重新訓練好幾次（只看 2010–2015）
//! # 上線（crates/app/src/stockrank/live.rs）：暫存資料夾裡放 `fincial stock-rank --dir <暫存資料夾> --dry-run` 存的模型
//! target/release/examples/stock_rank_ai_core live   --work <暫存資料夾>   # 每晚的程式和檢驗的分數一樣嗎；當沖資料舊幾天差多少
//! ```

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{bail, ensure, Context, Result};
use chrono::Datelike;
use fincial_app::stockrank::current::{raw_ratios, Current};
use fincial_app::stockrank::data::{self, by_day, Dataset, PanelCheck, GROUPS, LIBRARY_CHECK_FROM};
use fincial_app::stockrank::lists::{chance_gates, list_gates, Compared, Day, Item, Side};
use fincial_app::stockrank::live;
use fincial_app::stockrank::model::{self, average, daily_corr, evolve, neutralize, rank_corr, Recipe, Tried, Years, COLD};
use fincial_app::{shape, stockdir_ai};
use fincial_storage::SqliteStorage;
use serde_json::{json, Value};

const OUT: &str = "data/stock_rank_ai_core.json";
const DIR_SAMPLES: &str = "data/stock_dir_samples.csv";
/// 正式檢驗
const FINAL_YEARS: std::ops::Range<i32> = 2016..2027;
/// λ 可以是多少、看好名單的平均 m 至少是當天平均的幾倍、名單從成交金額前幾名挑（2010–2015）
const LAMBDAS: [f64; 5] = [0.0, 0.25, 0.5, 0.75, 1.0];
const M_RATIO: f64 = 0.75;
const TOP_LIQ: u16 = 100;
/// 核對時近鄰分數重算到哪一年以前
const NEAR_CHECK_UNTIL: i32 = 2012;

struct Args {
    step: String,
    db: PathBuf,
    work: PathBuf,
    threads: usize,
    /// 正式檢驗的程式試跑：只看 2013–2015、現行的分數用亂數，寫到暫存資料夾
    dry: bool,
}

fn args() -> Result<Args> {
    let mut a = std::env::args().skip(1);
    let mut out = Args { step: a.next().context("要跑哪一步：data、check、evolve、final")?, db: "data/fincial.db".into(), work: PathBuf::new(), threads: 10, dry: false };
    while let Some(k) = a.next() {
        let v = a.next().with_context(|| format!("{k} 後面少了東西"))?;
        match k.as_str() {
            "--db" => out.db = v.into(),
            "--work" => out.work = v.into(),
            "--threads" => out.threads = v.parse()?,
            "--dry" => out.dry = v == "1",
            _ => bail!("不認得 {k}"),
        }
    }
    ensure!(out.work.is_dir(), "請用 --work 指定一個暫存資料夾");
    Ok(out)
}

fn peak_mb() -> f64 {
    let s = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kb = s.lines().find(|l| l.starts_with("VmHWM:")).and_then(|l| l.split_whitespace().nth(1)).and_then(|v| v.parse::<f64>().ok());
    kb.map_or(f64::NAN, |k| k / 1024.0)
}

fn save(path: &Path, v: &Value) -> Result<()> {
    std::fs::write(path, serde_json::to_string_pretty(v)?).with_context(|| format!("無法寫入 {}", path.display()))
}

fn read(path: &Path) -> Result<Value> {
    Ok(serde_json::from_str(&std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}", path.display()))?)?)
}

/// 記下一個技術檢查的結果（`checks.json`）
fn note(work: &Path, name: &str, v: Value) -> Result<()> {
    let p = work.join("checks.json");
    let mut all = if p.exists() { read(&p)? } else { json!({}) };
    all[name] = v;
    save(&p, &all)
}

fn main() -> Result<()> {
    let a = args()?;
    let t0 = Instant::now();
    match a.step.as_str() {
        "data" => step_data(&a)?,
        "check" => step_check(&a)?,
        "evolve" => step_evolve(&a)?,
        "look" => step_look(&a)?,
        "delay" => step_delay(&a)?,
        "final" => step_final(&a)?,
        "today" => step_today(&a)?,
        "again" => step_again(&a)?,
        "wider" => step_wider(&a)?,
        "often" => step_often(&a)?,
        "live" => step_live(&a)?,
        s => bail!("沒有 {s} 這一步"),
    }
    println!("（{:.0} 秒，最多用 {:.0} MB）", t0.elapsed().as_secs_f64(), peak_mb());
    Ok(())
}

fn load(a: &Args) -> Result<Dataset> {
    Dataset::load(&a.work.join("rank_data.bin"))
}

fn step_data(a: &Args) -> Result<()> {
    let t0 = Instant::now();
    let log = |s: &str| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64());
    let mut data = data::build(&a.db, a.threads, false, &log, &mut PanelCheck::default())?;
    // 近鄰分數只看形狀和結果：這兩樣和上次存的完全一樣時，直接用上次的（從頭算要三分多鐘；check 會重算前面幾年核對）
    match load(a) {
        Ok(old) if same_rows(&old, &data) => {
            log("近鄰分數：形狀和結果都沒變，用上次算好的");
            for (n, o) in data.x.chunks_exact_mut(data::WIDTH).zip(old.x.chunks_exact(data::WIDTH)) {
                n[data::NB..data::MARKET].copy_from_slice(&o[data::NB..data::MARKET]);
            }
        }
        _ => {
            log("近鄰分數");
            data.set_neighbours(i32::MAX, a.threads, &log)?;
        }
    }
    data.save(&a.work.join("rank_data.bin"))
}

/// 例子、結果、形狀都一樣
fn same_rows(a: &Dataset, b: &Dataset) -> bool {
    a.days == b.days && a.sids == b.sids && a.entry == b.entry && a.rows.len() == b.rows.len() && a.rows.iter().zip(&b.rows).all(|(x, y)| x.same(y)) && a.shape == b.shape
}

/// 技術檢查 2：重建一次，和存下來的一樣；線索和個股面板逐格比（今天早上才改成定稿的那幾天分開看）
fn check_panel(a: &Args, saved: &Dataset) -> Result<()> {
    let mut check = PanelCheck::default();
    let mut data = data::build(&a.db, a.threads, false, &|_: &str| {}, &mut check)?;
    data.set_neighbours(NEAR_CHECK_UNTIL, a.threads, &|_: &str| {})?;
    let same = same_rows(&data, saved)
        && data.rows.iter().zip(data.x.chunks_exact(data::WIDTH).zip(saved.x.chunks_exact(data::WIDTH))).all(|(r, (a, b))| {
            let near = data::NB..data::MARKET;
            (data.days[r.day as usize].year() >= NEAR_CHECK_UNTIL || a[near.clone()] == b[near.clone()]) && a[..near.start] == b[..near.start] && a[near.end..] == b[near.end..]
        });
    let hot = data.rows.iter().filter(|r| r.hot()).count();
    let last = data::Fold::new(&data, 2026).rows.len();
    println!(
        "例子 {} 個（熱門 {hot}、冷門 {}；在選股範圍 {}；價格有說不通的跳動、沒用的 {} 個）；最後一年可以學的 {last} 個",
        data.rows.len(),
        data.rows.len() - hot,
        data.rows.iter().filter(|r| r.panel).count(),
        check.jumps
    );
    let from = LIBRARY_CHECK_FROM.parse()?;
    let old: Vec<_> = check.different.iter().filter(|d| d.0 < from).collect();
    let mut late: BTreeMap<&str, usize> = BTreeMap::new();
    for d in check.different.iter().filter(|d| d.0 >= from) {
        *late.entry(d.2).or_default() += 1;
    }
    let ok = old.is_empty() && same && check.cells > 5_000_000;
    println!(
        "技術檢查 2（線索和個股面板一樣）：比了 {} 格，{LIBRARY_CHECK_FROM} 以前不一樣的 {} 格（同業有缺、沒比的 {} 格；當沖比例當天沒資料、當缺值的 {} 格）；重建一次{} → {}",
        check.cells,
        old.len(),
        check.skipped,
        check.filled_later,
        if same { "一樣" } else { "不一樣" },
        pass(ok)
    );
    println!("  {LIBRARY_CHECK_FROM} 起（定稿前後）不一樣的：{late:?}");
    for d in old.iter().take(8) {
        println!("  {} {} {}：面板 {}、這裡 {}", d.0, d.1, d.2, d.3, d.4);
    }
    note(
        &a.work,
        "panel",
        json!({ "passed": ok, "cells": check.cells, "different": old.len(), "different_after_final_numbers": late, "skipped": check.skipped, "day_trade_missing": check.filled_later,
                "rebuild_same": same, "examples": data.rows.len(), "hot": hot, "jumps_dropped": check.jumps, "last_fold": last }),
    )
}

fn step_check(a: &Args) -> Result<()> {
    let mut data = load(a)?;
    check_panel(a, &data)?;

    // 1. 現行做法的原始比例和 Python 算的一樣
    let samples = shape::build(&a.db)?;
    let now = Current::new(&samples);
    let want: HashMap<(chrono::NaiveDate, String), f64> =
        stockdir_ai::load(Path::new(DIR_SAMPLES))?.into_iter().filter_map(|s| Some(((s.date, s.sid.clone()), s.raw?))).collect();
    let ask: Vec<(&shape::Sample, f64)> = samples.iter().filter_map(|s| Some((s, *want.get(&(s.date, s.sid.clone()))?))).collect();
    let diff = data::par(a.threads, &ask, || Ok(Vec::new()), |buf, (s, w)| Ok((now.raw(s, buf) - w).abs()))?;
    let same = diff.iter().filter(|d| **d < 1e-6).count();
    let max = diff.iter().copied().fold(0.0, f64::max);
    let ok = same as f64 >= 0.99 * want.len() as f64 && max <= 0.02;
    println!("技術檢查 1（現行做法和 Python 一樣）：Python 有 {} 個，對到 {} 個，一樣 {same} 個，最大差 {max:.4} → {}", want.len(), ask.len(), pass(ok));
    note(&a.work, "current", json!({ "passed": ok, "python": want.len(), "matched": ask.len(), "same": same, "max_diff": max }))?;

    // 4. 線索沒有偷看：每一檔隨機挑幾天，用只到那天的資料重算
    let store = SqliteStorage::open(&a.db)?;
    let (calendar, market) = data::calendar(&store)?;
    drop(store);
    let mut rng = stockdir_ai::Rng(model::SEED);
    let mut pick: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
    for _ in 0..800 {
        let r = &data.rows[rng.below(data.rows.len())];
        let day = data.days[r.day as usize];
        pick.entry(r.sid).or_default().push(calendar.partition_point(|d| *d < day));
    }
    let pick: Vec<(u32, Vec<usize>)> = pick.into_iter().collect();
    let found = data::par(
        a.threads,
        &pick,
        || Ok((SqliteStorage::open(&a.db)?, shape::open(&a.db)?)),
        |(store, conn), (sid, days)| {
            let id = &data.sids[*sid as usize];
            let inp = fincial_features::stock::StockInputs::load(store, id)?;
            let full = shape::frame_from(conn, id, data::START, None, shape::LOOK + 1)?.context("有價格")?;
            days.iter()
                .map(|&c| {
                    let cut = shape::frame_from(conn, id, data::START, Some(calendar[c]), shape::LOOK + 1)?.context("有價格")?;
                    Ok(data::peeks(&calendar, &market, &inp, &full, &cut, c).map(|v| v.into_iter().map(|s| format!("{} {id} {s}", calendar[c])).collect::<Vec<_>>()))
                })
                .collect::<Result<Vec<_>>>()
        },
    )?;
    let all: Vec<&Option<Vec<String>>> = found.iter().flatten().collect();
    let compared = all.iter().filter(|v| v.is_some()).count();
    let bad: Vec<&String> = all.iter().filter_map(|v| v.as_ref()).flatten().collect();
    let ok = bad.is_empty() && compared >= 700;
    println!("技術檢查 4（沒有偷看）：{compared} 個例子用只到當天的資料重算，不一樣的數字 {} 個 → {}", bad.len(), pass(ok));
    for b in bad.iter().take(10) {
        println!("  {b}");
    }
    note(&a.work, "no_peek", json!({ "passed": ok, "examples": compared, "different": bad.len() }))?;

    // 3. 答案打亂以後學不到東西（近鄰分數也用打亂的答案重算）
    let frozen = a.work.join("frozen.json");
    let recipes: Vec<Recipe> = if frozen.exists() { serde_json::from_value(read(&frozen)?["recipes"].clone())? } else { vec![Recipe::start()] };
    data.shuffle_answers(model::SEED);
    data.set_neighbours(model::EVOLVE_YEARS.end, a.threads, &|_: &str| {})?;
    let years = Years::new(&data, model::EVOLVE_YEARS);
    let score = years.grade(&data, &recipes, model::EVOLVE_SEEDS, a.threads)?;
    let ok = score.iter().all(|s| s.abs() <= 0.02);
    println!("技術檢查 3（答案打亂）：{} 個配方的排名相關 {:?} → {}", recipes.len(), score.iter().map(|s| format!("{s:.4}")).collect::<Vec<_>>(), pass(ok));
    note(&a.work, "shuffled", json!({ "passed": ok, "recipes": recipes, "rank_corr": score, "with_final_recipes": frozen.exists() }))
}

fn pass(ok: bool) -> &'static str {
    if ok { "通過" } else { "沒過" }
}

/// 2010–2015：看好名單（候選池成交金額前 100 名裡分數最高的 10 檔）的平均 m ÷ 當天平均 m
fn m_ratio(data: &Dataset, years: &Years, scores: &[Vec<f64>]) -> f64 {
    let mut v = Vec::new();
    for (ask, s) in years.asks.iter().zip(scores) {
        for d in &ask.days {
            let mut who: Vec<(f64, u32, f64)> = d
                .clone()
                .map(|i| (s[i], data.rows[ask.rows[i] as usize]))
                .filter(|(_, r)| r.liq <= TOP_LIQ)
                .map(|(s, r)| (s, r.sid, f64::from(r.m)))
                .collect();
            let all = who.iter().map(|w| w.2).sum::<f64>() / who.len() as f64;
            who.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            v.push(who.iter().take(10).map(|w| w.2).sum::<f64>() / 10.0 / all);
        }
    }
    v.iter().sum::<f64>() / v.len() as f64
}

/// 每一年：配方 × 亂數的分數全部平均
fn combined(all: &[Vec<Vec<Vec<f64>>>]) -> Vec<Vec<f64>> {
    (0..all[0].len()).map(|y| average(&all.iter().flat_map(|r| &r[y]).collect::<Vec<_>>())).collect()
}

fn step_evolve(a: &Args) -> Result<()> {
    let t0 = Instant::now();
    let frozen = a.work.join("frozen.json");
    ensure!(!frozen.exists(), "{} 已經存在：配方選好就不再改", frozen.display());
    let data = load(a)?;
    let years = Years::new(&data, model::EVOLVE_YEARS);
    println!("每年可以學的例子：{:?}", years.folds.iter().map(|f| (f.year, f.rows.len())).collect::<Vec<_>>());
    let tried: Vec<Tried> = evolve(
        model::ROUNDS,
        |rs| years.grade(&data, rs, model::EVOLVE_SEEDS, a.threads),
        |s| println!("[{:>4.0}s] {s}", t0.elapsed().as_secs_f64()),
    )?;
    let recipes = model::best(&tried, model::BEST);
    println!("最好的 {} 個配方：", model::BEST);
    for r in &recipes {
        println!("  {:.4} {}", tried.iter().find(|t| t.recipe == *r).expect("試過").score, r.describe());
    }

    // λ：看好名單不能都是不太會動的股票
    let all = combined(&years.scores(&data, &recipes, model::FINAL_SEEDS, a.threads)?);
    let ic = |s: &[Vec<f64>]| {
        let v: Vec<f64> = years.asks.iter().zip(s).flat_map(|(ask, s)| daily_corr(&data, ask, s)).map(|x| x.1).collect();
        v.iter().sum::<f64>() / v.len() as f64
    };
    let mut table = Vec::new();
    let mut lambda = 1.0;
    for l in LAMBDAS.into_iter().rev() {
        let s: Vec<Vec<f64>> = years
            .asks
            .iter()
            .zip(&all)
            .map(|(ask, s)| {
                let mut s = s.clone();
                neutralize(&data, ask, &mut s, l);
                s
            })
            .collect();
        let (ratio, corr) = (m_ratio(&data, &years, &s), ic(&s));
        println!("λ {l:.2}：看好名單的平均 m ÷ 當天平均 {ratio:.3}、排名相關 {corr:.4}");
        table.push(json!({ "lambda": l, "m_ratio": ratio, "rank_corr": corr }));
        if ratio >= M_RATIO {
            lambda = l;
        }
    }
    println!("→ λ = {lambda}");

    // 線索、冷門例子有沒有幫助：拿最好的配方改一個地方
    let top = recipes[0];
    let mut variants = vec![("最好的配方".to_string(), top)];
    for (g, name) in GROUPS.iter().enumerate() {
        let mut r = top;
        r.groups[g] = !r.groups[g];
        if r.valid() {
            variants.push((format!("{}{name}", if top.groups[g] { "拿掉" } else { "加上" }), r));
        }
    }
    for (k, c) in COLD.iter().enumerate().filter(|(k, _)| *k != top.cold) {
        variants.push((format!("冷門例子的權重 {c}"), Recipe { cold: k, ..top }));
    }
    let scores = years.grade(&data, &variants.iter().map(|v| v.1).collect::<Vec<_>>(), model::EVOLVE_SEEDS, a.threads)?;
    println!("2010–2015 的排名相關（只改一個地方）：");
    for ((name, _), s) in variants.iter().zip(&scores) {
        println!("  {name}：{s:.4}（{:+.4}）", s - scores[0]);
    }
    save(
        &frozen,
        &json!({
            "recipes": recipes,
            "recipes_text": recipes.iter().map(Recipe::describe).collect::<Vec<_>>(),
            "lambda": lambda,
            "lambda_table": table,
            "tried": tried.iter().map(|t| json!({ "round": t.round, "score": t.score, "recipe": t.recipe, "text": t.recipe.describe() })).collect::<Vec<_>>(),
            "one_change": variants.iter().zip(&scores).map(|((n, _), s)| json!({ "name": n, "rank_corr": s })).collect::<Vec<_>>(),
        }),
    )
}

/// 排名相關是哪裡來的（只看 2010–2015，配方選好以後才看，不會改配方）：每年、每個線索、缺資料的例子
fn step_look(a: &Args) -> Result<()> {
    let data = load(a)?;
    let frozen = read(&a.work.join("frozen.json"))?;
    let recipes: Vec<Recipe> = serde_json::from_value(frozen["recipes"].clone())?;
    let years = Years::new(&data, model::EVOLVE_YEARS);
    let all = combined(&years.scores(&data, &recipes, 2, a.threads)?);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    // 某一種結果、某些列的排名相關
    type Get = fn(&data::Row) -> f64;
    let results: [(&str, Get); 3] = [("漲跌÷m", |r| f64::from(r.rel)), ("漲跌", |r| f64::from(r.ret)), ("隔天開盤起÷m", |r| f64::from(r.open) / f64::from(r.m))];
    let corr = |y: usize, score: &dyn Fn(usize) -> f64, get: Get, keep: &dyn Fn(&data::Row) -> bool| -> Vec<f64> {
        let ask = &years.asks[y];
        ask.days
            .iter()
            .filter_map(|d| {
                let v: Vec<(f64, f64)> = d.clone().filter(|&i| keep(&data.rows[ask.rows[i] as usize])).map(|i| (score(i), get(&data.rows[ask.rows[i] as usize]))).filter(|v| v.1.is_finite()).collect();
                (v.len() >= 30).then(|| rank_corr(&v.iter().map(|x| x.0).collect::<Vec<_>>(), &v.iter().map(|x| x.1).collect::<Vec<_>>()))
            })
            .collect()
    };
    for (y, ask) in years.asks.iter().enumerate() {
        let s = &all[y];
        let line: Vec<String> = results.iter().map(|(n, g)| format!("{n} {:.3}", mean(&corr(y, &|i| s[i], *g, &|_| true)))).collect();
        let (big, small) = (mean(&corr(y, &|i| s[i], results[0].1, &|r| r.liq <= 75)), mean(&corr(y, &|i| s[i], results[0].1, &|r| r.liq > 75)));
        println!("{}：{}｜成交前 75 名 {big:.3}、後 75 名 {small:.3}", ask.year, line.join("、"));
    }
    // 每個線索自己的排名相關
    let names: Vec<String> = fincial_features::stock::FEATURE_NAMES
        .iter()
        .map(ToString::to_string)
        .chain(["ind_rel_20".into()])
        .chain((0..data::N_SHAPE).map(|i| format!("形狀{i}")))
        .chain(data::NEAR.iter().map(|k| format!("近鄰{k}")))
        .collect();
    let mut one: Vec<(f64, String)> = Vec::new();
    for (c, name) in names.iter().enumerate() {
        let per: Vec<f64> = (0..years.asks.len()).map(|y| mean(&corr(y, &|i| f64::from(data.x[years.asks[y].rows[i] as usize * data::WIDTH + c]), results[0].1, &|_| true))).collect();
        let miss: usize = years.asks.iter().flat_map(|k| &k.rows).filter(|&&i| data.x[i as usize * data::WIDTH + c] == 0.0).count();
        let total: usize = years.asks.iter().map(|k| k.rows.len()).sum();
        one.push((mean(&per), format!("{name:<22} {:+.3}｜{}｜剛好 0（多半是缺值）{:.0}%", mean(&per), per.iter().map(|v| format!("{v:+.2}")).collect::<Vec<_>>().join(" "), 100.0 * miss as f64 / total as f64)));
    }
    one.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    println!("單一線索（漲跌÷m；每年 2010…2015）：");
    for (_, l) in one.iter().take(30) {
        println!("  {l}");
    }
    // 缺資料的例子：後來還有沒有股價、結果是不是特別好或特別差
    let col = |n: &str| names.iter().position(|x| x == n).expect("有這個線索");
    println!("缺資料的例子（熱門，2010–2015）：幾個、平均的答案（z，−1.73～1.73）");
    for (what, c) in [("法人", col("foreign_net_20")), ("融資", col("margin_chg_20")), ("淨值比", col("bp")), ("營收", col("rev_yoy")), ("外資持股", col("foreign_ratio")), ("財報", col("roe_ttm"))] {
        let line: Vec<String> = years
            .asks
            .iter()
            .map(|k| {
                let miss: Vec<u32> = k.rows.iter().copied().filter(|&i| data.x[i as usize * data::WIDTH + c] == 0.0).collect();
                let f = data::Fold::new(&data, k.year + 2);
                let z: Vec<f64> = miss.iter().map(|&i| f64::from(f.z[i as usize])).filter(|v| v.is_finite()).collect();
                format!("{} 年 {:.0}%（{:+.2}）", k.year, 100.0 * miss.len() as f64 / k.rows.len() as f64, mean(&z))
            })
            .collect();
        println!("  {what}：{}", line.join("、"));
    }
    Ok(())
}

/// 防呆（只看 2010–2015）：線索全部換成同一檔 5、10 個交易日前的舊線索。真的有用的線索只會差一點；
/// 如果一下子掉光，表示當天的線索裡混進了後來的資訊
fn step_delay(a: &Args) -> Result<()> {
    let mut data = load(a)?;
    let recipes: Vec<Recipe> = serde_json::from_value(read(&a.work.join("frozen.json"))?["recipes"].clone())?;
    let years = Years::new(&data, model::EVOLVE_YEARS);
    let at: HashMap<(u32, u32), usize> = data.rows.iter().enumerate().map(|(i, r)| ((r.day, r.sid), i)).collect();
    let fresh = data.x.clone();
    for back in [0u32, 1, 2] {
        for (i, r) in data.rows.iter().enumerate() {
            let old = r.day.checked_sub(back).and_then(|d| at.get(&(d, r.sid)));
            let to = &mut data.x[i * data::WIDTH..][..data::WIDTH];
            match old {
                Some(&k) => to.copy_from_slice(&fresh[k * data::WIDTH..][..data::WIDTH]),
                None => to.fill(0.0),
            }
        }
        println!("線索晚 {} 個交易日：排名相關 {:.4}", back as usize * data::STEP, years.grade(&data, &recipes[..1], model::EVOLVE_SEEDS, a.threads)?[0]);
    }
    Ok(())
}

fn pct(v: f64) -> String {
    format!("{:.1}%", v * 100.0)
}

/// 訓練改快以後，把 2016–2026 重算一次，只和正式檢驗的分數、名單核對（正式結果不動）
fn step_again(a: &Args) -> Result<()> {
    let result = read(Path::new(OUT))?;
    let recipes: Vec<Recipe> = serde_json::from_value(result["frozen"]["recipes"].clone())?;
    let lambda = result["frozen"]["lambda"].as_f64().context("λ")?;
    let data = load(a)?;
    let years = Years::new(&data, FINAL_YEARS);
    let t0 = Instant::now();
    let mut all = combined(&years.scores(&data, &recipes, model::FINAL_SEEDS, a.threads)?);
    println!("訓練 {:.0} 秒", t0.elapsed().as_secs_f64());
    let mut new: HashMap<(String, &str), f64> = HashMap::new();
    for (ask, s) in years.asks.iter().zip(&mut all) {
        neutralize(&data, ask, s, lambda);
        for (&i, v) in ask.rows.iter().zip(s) {
            let r = &data.rows[i as usize];
            new.insert((data.days[r.day as usize].to_string(), data.sids[r.sid as usize].as_str()), *v);
        }
    }
    let (mut formal, mut fast): (Vec<Day>, Vec<Day>) = (Vec::new(), Vec::new());
    let (mut n, mut worst) = (0, 0.0f64);
    for l in std::fs::read_to_string(a.work.join("items.csv"))?.lines().skip(1) {
        let c: Vec<&str> = l.split(',').collect();
        let v: Vec<f64> = c[2..].iter().map(|v| v.parse()).collect::<std::result::Result<_, _>>()?;
        let date = c[0].parse()?;
        if formal.last().is_none_or(|d| d.date != date) {
            formal.push(Day { date, items: Vec::new() });
            fast.push(Day { date, items: Vec::new() });
        }
        let item = Item { sid: c[1].to_string(), new: v[0], old: v[1], m: v[2], ret: v[3], open: v[4] };
        let again = new.get(&(c[0].to_string(), c[1])).copied().unwrap_or(f64::NAN);
        n += 1;
        worst = worst.max((again - v[0]).abs());
        fast.last_mut().expect("有").items.push(Item { new: again, ..item.clone() });
        formal.last_mut().expect("有").items.push(item);
    }
    let ids = |d: &Day, high: bool| -> Vec<String> { fincial_app::stockrank::lists::pick(&d.items, |i| i.new, high).iter().map(|i| i.sid.clone()).collect() };
    let moved: usize = formal.iter().zip(&fast).map(|(x, y)| [true, false].map(|h| ids(x, h).iter().filter(|s| !ids(y, h).contains(s)).count()).iter().sum::<usize>()).sum();
    println!("{n} 個分數，最大差 {worst:.2e}；{} 天、{} 個名單位子裡換了人的 {moved} 個", formal.len(), formal.len() * 20);
    for (name, d) in [("正式檢驗", &formal), ("快的版本", &fast)] {
        let g = list_gates(&d.iter().filter_map(Compared::of).collect::<Vec<_>>());
        println!("{name}：進步 {:.4}（看好 {:.4}、不看好 {:.4}）、t {:.3}、2021 起的機率 {:.3}、平均 m 比例 {:.3}、五個條件 {:?}", g.gain, g.gain_top, g.gain_bot, g.t, g.p_2021, g.m_ratio, g.passed);
    }
    Ok(())
}

/// 還有沒有進步空間：只看 2010–2015，一年重新訓練 1、2、4、12 次（其他都和最好的配方一樣）
fn step_often(a: &Args) -> Result<()> {
    let data = load(a)?;
    let recipes: Vec<Recipe> = serde_json::from_value(read(&a.work.join("frozen.json"))?["recipes"].clone())?;
    let base = recipes[0];
    let asks: Vec<model::Ask> = model::EVOLVE_YEARS.map(|y| model::Ask::new(&data, y)).collect();
    for times in [1u32, 2, 4, 12] {
        // 每一段：用那一段開始以前的例子訓練，只拿那一段的分數
        let parts: Vec<(usize, chrono::NaiveDate, chrono::NaiveDate)> = (0..asks.len())
            .flat_map(|y| {
                let first = |k: u32| data::new_year(asks[y].year).checked_add_months(chrono::Months::new(k * 12 / times)).expect("日期");
                (0..times).map(move |k| (y, first(k), first(k + 1))).collect::<Vec<_>>()
            })
            .collect();
        let got = data::par(a.threads, &parts, || Ok(()), |(), (y, from, to)| {
            let ask = &asks[*y];
            let days: Vec<_> = ask.days.iter().filter(|d| (*from..*to).contains(&data.days[data.rows[ask.rows[d.start] as usize].day as usize])).cloned().collect();
            if days.is_empty() {
                return Ok(Vec::new());
            }
            let part = model::Ask { year: ask.year, rows: ask.rows.clone(), days };
            let fold = data::Fold::before(&data, ask.year, *from);
            let s: Vec<Vec<f64>> = (0..model::EVOLVE_SEEDS).map(|k| model::fit(&data, &fold, &part, &base, k)).collect();
            Ok(daily_corr(&data, &part, &average(&s.iter().collect::<Vec<_>>())))
        })?;
        let v: Vec<f64> = got.into_iter().flatten().map(|x| x.1).collect();
        println!("  一年重新訓練 {times:>2} 次：{:.4}（{} 天）", v.iter().sum::<f64>() / v.len() as f64, v.len());
    }
    Ok(())
}

/// 還有沒有進步空間：只看 2010–2015，試幾個原本範圍以外的（權重衰減更大、網路更大）
fn step_wider(a: &Args) -> Result<()> {
    let data = load(a)?;
    let recipes: Vec<Recipe> = serde_json::from_value(read(&a.work.join("frozen.json"))?["recipes"].clone())?;
    let years = Years::new(&data, model::EVOLVE_YEARS);
    let base = recipes[0];
    let tries: Vec<(&[usize], f64)> = vec![(&[32], 0.01), (&[32], 0.03), (&[32], 0.1), (&[64], 0.01), (&[64], 0.03), (&[128], 0.03), (&[64, 32], 0.03), (&[], 0.01)];
    let jobs: Vec<(usize, usize, u64)> = (0..tries.len()).flat_map(|t| (0..years.folds.len()).flat_map(move |y| (0..2).map(move |k| (t, y, k)))).collect();
    let done = data::par(a.threads, &jobs, || Ok(()), |(), (t, y, k)| Ok(model::fit_with(&data, &years.folds[*y], &years.asks[*y], &base, tries[*t].0, tries[*t].1, *k)))?;
    for (t, (hidden, wd)) in tries.iter().enumerate() {
        let v: Vec<f64> = (0..years.folds.len())
            .flat_map(|y| {
                let s: Vec<&Vec<f64>> = jobs.iter().zip(&done).filter(|(j, _)| j.0 == t && j.1 == y).map(|x| x.1).collect();
                daily_corr(&data, &years.asks[y], &average(&s)).into_iter().map(|x| x.1).collect::<Vec<_>>()
            })
            .collect();
        println!("  隱藏層 {hidden:?}、權重衰減 {wd}：{:.4}", v.iter().sum::<f64>() / v.len() as f64);
    }
    Ok(())
}

/// 最近一個交易日：新的名單和現行的差在哪（名單通過以後才跑，給使用者看差別；不改頁面）
fn step_today(a: &Args) -> Result<()> {
    let result = read(Path::new(OUT))?;
    ensure!(result["list_gates"]["all_passed"] == true, "名單沒有通過，不用看差別");
    let recipes: Vec<Recipe> = serde_json::from_value(result["frozen"]["recipes"].clone())?;
    let lambda = result["frozen"]["lambda"].as_f64().context("λ")?;
    let old_file = load(a)?;
    let mut data = data::build(&a.db, a.threads, true, &|_: &str| {}, &mut PanelCheck::default())?;
    let n = old_file.rows.len();
    ensure!(data.rows.len() > n && data.rows[..n].iter().zip(&old_file.rows).all(|(x, y)| x.same(y)), "資料變了，請先重跑 data");
    for (x, o) in data.x.chunks_exact_mut(data::WIDTH).zip(old_file.x.chunks_exact(data::WIDTH)) {
        x[data::NB..data::MARKET].copy_from_slice(&o[data::NB..data::MARKET]);
    }
    drop(old_file);
    data.set_neighbours_from(n, i32::MAX, a.threads, &|_: &str| {})?;
    let day = data.days[data.rows[n].day as usize];
    let years = Years::new(&data, day.year()..day.year() + 1);
    let t0 = Instant::now();
    let mut all = combined(&years.scores(&data, &recipes, model::FINAL_SEEDS, a.threads)?);
    println!("訓練 {} 個網路 {:.0} 秒", recipes.len() as u64 * model::FINAL_SEEDS, t0.elapsed().as_secs_f64());
    neutralize(&data, &years.asks[0], &mut all[0], lambda);
    let new: HashMap<u32, f64> = years.asks[0].rows.iter().copied().zip(all[0].iter().copied()).collect();
    // 今年其他日子的分數要和正式檢驗的一樣（程式改快以後的核對）
    let csv = std::fs::read_to_string(a.work.join("items.csv"))?;
    let mut formal: HashMap<(String, String), f64> = HashMap::new();
    for l in csv.lines().skip(1).filter(|l| l.starts_with(&day.year().to_string())) {
        let c: Vec<&str> = l.split(',').collect();
        formal.insert((c[0].to_string(), c[1].to_string()), c[2].parse()?);
    }
    let (mut n_same, mut worst) = (0, 0.0f64);
    let mut by_day: BTreeMap<chrono::NaiveDate, Vec<(f64, f64, &str)>> = BTreeMap::new();
    for (&i, v) in &new {
        let r = &data.rows[i as usize];
        let (day, sid) = (data.days[r.day as usize], &data.sids[r.sid as usize]);
        if let Some(f) = formal.get(&(day.to_string(), sid.clone())) {
            n_same += usize::from(f.to_bits() == v.to_bits());
            worst = worst.max((f - v).abs());
            by_day.entry(day).or_default().push((*f, *v, sid));
        }
    }
    println!("和正式檢驗核對：今年 {} 個分數，一個位元都不差的 {n_same} 個，最大差 {worst:.2e}", formal.len());
    // 每天看好、不看好各 10 檔是不是同樣的股票
    let ten = |v: &[(f64, f64, &str)], new: bool, high: bool| {
        let mut k: Vec<(f64, &str)> = v.iter().map(|x| (if new { x.1 } else { x.0 } * if high { -1.0 } else { 1.0 }, x.2)).collect();
        k.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(b.1)));
        k.truncate(10);
        k.into_iter().map(|x| x.1.to_string()).collect::<std::collections::BTreeSet<_>>()
    };
    let moved: usize = by_day.values().map(|v| [true, false].map(|h| ten(v, true, h).difference(&ten(v, false, h)).count()).iter().sum::<usize>()).sum();
    println!("  {} 天的看好、不看好名單（{} 個位子）裡，換了人的 {moved} 個", by_day.len(), by_day.len() * 20);
    let old = raw_ratios(&a.db, &data, &Current::new(&shape::build(&a.db)?), day.year()..day.year() + 1, a.threads)?;
    let items: Vec<Item> = (n..data.rows.len())
        .filter(|&i| data.rows[i].panel)
        .map(|i| Item {
            sid: data.sids[data.rows[i].sid as usize].clone(),
            new: new.get(&(i as u32)).copied().unwrap_or(f64::NAN),
            old: old[i],
            m: f64::from(data.rows[i].m),
            ret: f64::NAN,
            open: f64::NAN,
        })
        .collect();
    println!("{day}：選股範圍 {} 檔有分數", items.iter().filter(|i| i.new.is_finite()).count());
    save(&a.work.join("today.json"), &json!({ "date": day, "items": items.iter().map(|i| json!({ "sid": i.sid, "new": i.new, "old": i.old, "m": i.m })).collect::<Vec<_>>() }))
}

/// 分數由高到低排的前 10 名、最後 10 名（只排現行的分數也有的，和檢驗時一樣）
fn ends(scores: &BTreeMap<String, f64>) -> [Vec<String>; 2] {
    let mut v: Vec<(&String, f64)> = scores.iter().map(|(k, s)| (k, *s)).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    let id = |x: &(&String, f64)| x.0.clone();
    [v.iter().take(10).map(id).collect(), v.iter().rev().take(10).map(id).collect()]
}

/// 每晚的程式（一天、只算候選池、模型從檔案讀）和檢驗時整份資料一次算的分數一樣嗎；當沖資料舊幾天或沒有，名單會差多少
fn step_live(a: &Args) -> Result<()> {
    use std::ops::RangeInclusive;
    let model = live::Model::load(&a.work.join(live::MODEL_FILE))?;
    println!(
        "模型：{}起用、{} 個例子（到 {}）、{} 個網路、{} 片森林",
        model.head.since(),
        model.head.examples,
        model.head.through,
        model.nets.len(),
        model.forests.len()
    );
    // 檢驗存下的分數：模型那半年的每一天（加上提升樹以後的正式檢驗，stock_rank_trees 第二關的 trees_items.csv）
    let to = model.head.from.checked_add_months(chrono::Months::new(6)).context("日期")?;
    let mut want: BTreeMap<chrono::NaiveDate, BTreeMap<String, f64>> = BTreeMap::new();
    for line in std::fs::read_to_string(a.work.join("trees_items.csv"))?.lines().skip(1) {
        let mut f = line.split(',');
        let (Some(day), Some(sid), Some(new)) = (f.next(), f.next(), f.next()) else { bail!("trees_items.csv 有一行讀不懂") };
        let day: chrono::NaiveDate = day.parse()?;
        if (model.head.from..to).contains(&day) {
            want.entry(day).or_default().insert(sid.to_string(), new.parse()?);
        }
    }
    // 一天要重讀 150 檔的全部歷史，很慢：平均挑 7 天，加上最後一天
    let every = want.len().div_ceil(7).max(1);
    let keep: Vec<chrono::NaiveDate> = want.keys().copied().step_by(every).chain(want.keys().next_back().copied()).collect();
    want.retain(|d, _| keep.contains(d));
    let days: Vec<chrono::NaiveDate> = want.keys().copied().collect();
    ensure!(!days.is_empty(), "檢驗裡沒有 {} 起的日子", model.head.from);
    println!("比 {} 天：{}～{}", days.len(), days[0], days[days.len() - 1]);
    // 當沖資料：檢驗時的（當天就有）、上線用的（最多沿用 7 天）、都舊 2 天、都舊 4 天、完全沒有
    let ways: [(&str, RangeInclusive<usize>); 5] =
        [("檢驗時的（當天就有）", data::SAME_DAY), ("上線用的（沿用最近的）", data::LAST_KNOWN), ("都舊 2 天", 2..=7), ("都舊 4 天", 4..=7), ("完全沒有", RangeInclusive::new(1, 0))];
    let jobs: Vec<(usize, usize)> = (0..days.len()).flat_map(|d| (0..ways.len()).map(move |w| (d, w))).collect();
    let t0 = Instant::now();
    let got = data::par(a.threads, &jobs, || Ok(()), |(), (d, w)| {
        let mut check = PanelCheck::default();
        let mut one = data::one_day(&a.db, 1, Some(days[*d]), &ways[*w].1, &mut check)?;
        model.look_back(&mut one);
        let scores = model.scores(&one, &one.hot_rows());
        let have = one.rows.iter().filter(|r| r.panel).count();
        let s: BTreeMap<String, f64> = one
            .rows
            .iter()
            .filter(|r| r.hot())
            .zip(scores)
            .filter(|(r, _)| r.panel)
            .map(|(r, s)| (one.sids[r.sid as usize].clone(), s))
            .filter(|(id, _)| want[&days[*d]].contains_key(id))
            .collect();
        Ok((s, have, check))
    })?;
    println!("{} 次，{:.0} 秒，最多 {:.0} MB", jobs.len(), t0.elapsed().as_secs_f64(), peak_mb());
    for (w, (name, _)) in ways.iter().enumerate() {
        let (mut n, mut exact, mut worst, mut worst_last, mut same_top, mut same_bottom, mut lost) = (0usize, 0usize, 0.0f64, 0.0f64, 0usize, 0usize, 0usize);
        for (d, day) in days.iter().enumerate() {
            let (s, _, _) = &got[d * ways.len() + w];
            lost += want[day].len() - s.len();
            for (id, v) in s {
                let gap = (v - want[day][id]).abs();
                n += 1;
                exact += usize::from(gap == 0.0);
                worst = worst.max(gap);
                if d + 1 == days.len() {
                    worst_last = worst_last.max(gap);
                }
            }
            let (x, y) = (ends(s), ends(&want[day]));
            same_top += x[0].iter().filter(|i| y[0].contains(i)).count();
            same_bottom += x[1].iter().filter(|i| y[1].contains(i)).count();
            // 上線用的那一種：哪一天、哪一檔換了，差多少
            for (side, (now, then)) in ["看好", "不看好"].iter().zip(x.iter().zip(&y)).filter(|_| w == 1) {
                let gap = |id: &String| format!("{id}（檢驗 {:.3}、現在 {:.3}）", want[day][id], s[id]);
                let (gone, come): (Vec<_>, Vec<_>) =
                    (then.iter().filter(|i| !now.contains(i)).map(gap).collect(), now.iter().filter(|i| !then.contains(i)).map(gap).collect());
                if !gone.is_empty() {
                    println!("    {day} {side}：{} → {}", gone.join("、"), come.join("、"));
                }
            }
        }
        println!(
            "{name}：{n} 個分數、一個位元都不差的 {exact} 個、差最多 {worst:.2e}（最後一天 {worst_last:.2e}）、少了 {lost} 個；名單相同：看好 {same_top}/{}、不看好 {same_bottom}/{}",
            days.len() * 10,
            days.len() * 10
        );
    }
    for d in [0, days.len() / 2, days.len() - 1] {
        let (_, have, check) = &got[d * ways.len()];
        let mut by: BTreeMap<&str, usize> = BTreeMap::new();
        check.different.iter().for_each(|x| *by.entry(x.2).or_default() += 1);
        println!("{} 和個股面板核對：入選 {have} 檔、{} 格、不一樣 {}（{by:?}）、當沖補的 {}", days[d], check.cells, check.different.len(), check.filled_later);
        for x in check.different.iter().step_by((check.different.len() / 6).max(1)).take(6) {
            println!("    {} {}：面板 {:.6}、這裡 {:.6}", x.1, x.2, x.3, x.4);
        }
    }
    Ok(())
}

fn step_final(a: &Args) -> Result<()> {
    let (out_path, span) = if a.dry { (a.work.join("dry.json"), 2013..2016) } else { (PathBuf::from(OUT), FINAL_YEARS) };
    ensure!(a.dry || !out_path.exists(), "{OUT} 已經存在：事先設定只跑一次");
    let frozen = read(&a.work.join("frozen.json"))?;
    let checks = read(&a.work.join("checks.json"))?;
    if !a.dry {
        for k in ["current", "panel", "shuffled", "no_peek"] {
            ensure!(checks[k]["passed"] == true, "技術檢查 {k} 還沒過，不能跑正式檢驗");
        }
        ensure!(checks["shuffled"]["with_final_recipes"] == true && checks["shuffled"]["recipes"] == frozen["recipes"], "請先用選好的配方再跑一次 check");
    }
    let recipes: Vec<Recipe> = serde_json::from_value(frozen["recipes"].clone())?;
    let lambda = frozen["lambda"].as_f64().context("λ")?;
    let data = load(a)?;

    // 新的分數
    let years = Years::new(&data, span.clone());
    let mut all = combined(&years.scores(&data, &recipes, model::FINAL_SEEDS, a.threads)?);
    let mut new = vec![f64::NAN; data.rows.len()];
    for (ask, s) in years.asks.iter().zip(&mut all) {
        neutralize(&data, ask, s, lambda);
        for (i, v) in ask.rows.iter().zip(s) {
            new[*i as usize] = *v;
        }
    }
    // 現行的分數
    let old = if a.dry {
        let mut rng = stockdir_ai::Rng(1);
        (0..data.rows.len()).map(|_| rng.below(200) as f64 / 200.0).collect()
    } else {
        raw_ratios(&a.db, &data, &Current::new(&shape::build(&a.db)?), span.clone(), a.threads)?
    };

    let simple = |v: f32| f64::from(v).exp_m1();
    let days: Vec<Day> = by_day(&data.rows)
        .into_iter()
        .filter(|d| span.contains(&data.days[data.rows[d.start].day as usize].year()))
        .map(|d| Day {
            date: data.days[data.rows[d.start].day as usize],
            items: d
                .filter(|&i| data.rows[i].panel)
                .map(|i| {
                    let r = &data.rows[i];
                    Item { sid: data.sids[r.sid as usize].clone(), new: new[i], old: old[i], m: f64::from(r.m), ret: simple(r.ret), open: simple(r.open) }
                })
                .collect(),
        })
        .collect();
    // 每一檔的分數和結果（用別的程式獨立驗算用）
    let mut csv = String::from("date,sid,new,old,m,ret,open\n");
    for d in &days {
        for i in &d.items {
            csv.push_str(&format!("{},{},{},{},{},{},{}\n", d.date, i.sid, i.new, i.old, i.m, i.ret, i.open));
        }
    }
    std::fs::write(a.work.join(if a.dry { "dry_items.csv" } else { "items.csv" }), csv)?;
    let compared: Vec<Compared> = days.iter().filter_map(Compared::of).collect();
    let gates = list_gates(&compared);
    let chance = (gates.all_passed || a.dry).then(|| chance_gates(&days));

    // 每年：排名相關（同一群股票：兩種做法都有分數、結果已知的）、進步
    let corr = |d: &Day, key: fn(&Item) -> f64| {
        let v: Vec<&Item> = d.items.iter().filter(|i| i.new.is_finite() && i.old.is_finite() && i.ret.is_finite()).collect();
        rank_corr(&v.iter().map(|i| key(i)).collect::<Vec<_>>(), &v.iter().map(|i| i.ret.ln_1p() / i.m).collect::<Vec<_>>())
    };
    let used: Vec<&Day> = days.iter().filter(|d| compared.iter().any(|c| c.date == d.date)).collect();
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len().max(1) as f64;
    let table = |keep: &dyn Fn(i32) -> bool| -> Value {
        let c: Vec<&Compared> = compared.iter().filter(|c| keep(c.date.year())).collect();
        let avg = |f: &dyn Fn(&Compared) -> f64| mean(&c.iter().map(|c| f(c)).filter(|v| v.is_finite()).collect::<Vec<_>>());
        let side = |f: &dyn Fn(&Compared) -> Side| {
            json!({ "up": avg(&|c| f(c).up), "ret": avg(&|c| f(c).ret), "rise5": avg(&|c| f(c).rise5), "fall5": avg(&|c| f(c).fall5),
                    "m": avg(&|c| f(c).m), "open_up": avg(&|c| f(c).open_up), "open_ret": avg(&|c| f(c).open_ret) })
        };
        let ic = |key: fn(&Item) -> f64| mean(&used.iter().filter(|d| keep(d.date.year())).map(|d| corr(d, key)).collect::<Vec<_>>());
        json!({
            "days": c.len(), "stocks_per_day": avg(&|c| c.n as f64),
            "rank_corr_new": ic(|i| i.new), "rank_corr_old": ic(|i| i.old),
            "gain": avg(&|c| c.gain()), "gain_top": avg(&|c| c.gain_top()), "gain_bot": avg(&|c| c.gain_bot()), "spread_gain": avg(&|c| c.spread_gain()),
            "same_top": avg(&|c| c.same_top as f64), "same_bot": avg(&|c| c.same_bot as f64),
            "all": side(&|c| c.all), "new_top": side(&|c| c.new_top), "old_top": side(&|c| c.old_top), "new_bot": side(&|c| c.new_bot), "old_bot": side(&|c| c.old_bot),
        })
    };
    let by_year: BTreeMap<String, Value> = span.clone().filter(|y| compared.iter().any(|c| c.date.year() == *y)).map(|y| (y.to_string(), table(&|x| x == y))).collect();
    let total = table(&|_| true);
    let recent = table(&|y| y >= 2021);
    let out = json!({
        "plan": "docs/preregistration/stock_rank_ai_core.md",
        "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "period": [compared.first().map(|c| c.date), compared.last().map(|c| c.date)],
        "list_gates": gates, "chance_gates": chance,
        "all": total, "since_2021": recent, "by_year": by_year,
        "frozen": frozen, "checks": checks,
    });
    save(&out_path, &out)?;
    save(&a.work.join(if a.dry { "dry_days.json" } else { "days.json" }), &json!(compared))?;

    println!("正式檢驗 {}～{}：{} 天、{} 季", compared[0].date, compared[compared.len() - 1].date, gates.days, gates.quarters);
    for (name, t) in [("2016 起", &total), ("2021 起", &recent)] {
        let up = |s: &str| pct(t[s]["up"].as_f64().unwrap_or(f64::NAN));
        println!(
            "{name}：全部 {}｜看好 新 {} 現行 {}｜不看好 新 {} 現行 {}｜排名相關 新 {:.4} 現行 {:.4}",
            up("all"), up("new_top"), up("old_top"), up("new_bot"), up("old_bot"),
            t["rank_corr_new"].as_f64().unwrap_or(f64::NAN), t["rank_corr_old"].as_f64().unwrap_or(f64::NAN)
        );
    }
    println!("{}", serde_json::to_string_pretty(&out["list_gates"])?);
    println!("{}", serde_json::to_string_pretty(&out["chance_gates"])?);
    Ok(())
}

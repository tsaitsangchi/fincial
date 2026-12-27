//! 照名單買了以後，停損、停利、等跌再買……哪一種比較好（docs/preregistration/list_exits.md，看結果之前寫好）。
//! 只拿來回答問題，不改名單的規則。用法：`stock_range_300 exits --work data/research/stock_think_exam --db data/research/fincial.db`

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::t_stat;
use fincial_app::stockrank::data::par;
use fincial_features::stock::{self, Adjusted, StockInputs};
use fincial_storage::{SqliteStorage, Storage};
use serde_json::{Value, json};

use super::{LAMBDA, Model, listing, load, scores, wide_rank, years};

/// 手續費 0.1425% × 2 ＋ 證交稅 0.3%
const COST: f64 = 0.00585;
const MONTH: usize = 20;
pub(super) const TOP: usize = 10;
/// 掛低價等幾天
const WAIT: usize = 5;
const OUT: &str = "data/stock_list_exits.json";
const OUT_YEARS: &str = "data/stock_list_years.json";

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Way {
    Base,
    Stop(f64),
    Take(f64),
    Dip(f64),
    Close,
    Halves,
    Late(usize),
    Hold(usize),
}

const WAYS: [(&str, Way); 17] = [
    ("基準：隔天開盤買，放一個月", Way::Base),
    ("跌 7% 停損", Way::Stop(0.07)),
    ("跌 10% 停損", Way::Stop(0.10)),
    ("跌 15% 停損", Way::Stop(0.15)),
    ("跌 20% 停損", Way::Stop(0.20)),
    ("漲 10% 停利", Way::Take(0.10)),
    ("漲 20% 停利", Way::Take(0.20)),
    ("漲 30% 停利", Way::Take(0.30)),
    ("等跌 3% 再買", Way::Dip(0.03)),
    ("等跌 5% 再買", Way::Dip(0.05)),
    ("收盤買", Way::Close),
    ("分兩次買", Way::Halves),
    ("晚 1 天買", Way::Late(1)),
    ("晚 5 天買", Way::Late(5)),
    ("放 10 天", Way::Hold(10)),
    ("放 40 天", Way::Hold(40)),
    ("放 60 天", Way::Hold(60)),
];

/// 一筆的結果：扣掉成本的賺賠、有沒有用到這個做法
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Trade {
    pub(super) net: f64,
    used: bool,
}

/// 開盤可以賣的第一天（跌停、停牌往後延；最多延到資料最後）
pub(super) fn can_sell(a: &Adjusted, from: usize) -> Option<usize> {
    (from..a.adj_open.len()).find(|&i| a.adj_open[i].is_some() && !a.open_limit_down[i])
}

/// 訊號在第 `s` 天收盤以後出來的一檔，照 `way` 買賣。資料不夠、停牌、有斷點的是 None；買不到的是 0（放現金）
fn trade(a: &Adjusted, s: usize, way: Way) -> Option<Trade> {
    let (late, hold) = match way {
        Way::Late(k) => (k, MONTH),
        Way::Hold(h) => (0, h),
        _ => (0, MONTH),
    };
    let e = s + 1 + late;
    let x = e + hold;
    if x >= a.adj_open.len() || a.discontinuity[s + 1..=x].iter().any(|d| *d) {
        return None;
    }
    let (open, close) = (|i: usize| a.adj_open[i].filter(|v| *v > 0.0), |i: usize| a.total_return[i].filter(|v| *v > 0.0));
    let buy = open(e)?;
    let end = open(can_sell(a, x)?)?;
    if a.open_limit_up[e] {
        return Some(Trade { net: 0.0, used: false });
    }
    let full = |from: f64, to: f64| to / from - 1.0 - COST;
    let plain = Trade { net: full(buy, end), used: false };
    // 收盤碰到條件的第一天，隔天開盤賣
    let early = |hit: &dyn Fn(f64) -> bool| -> Option<Trade> {
        let Some(i) = (e..x).find(|&i| close(i).is_some_and(|c| hit(c / buy - 1.0))) else { return Some(plain) };
        let j = can_sell(a, i + 1)?;
        Some(Trade { net: full(buy, open(j)?), used: true })
    };
    match way {
        Way::Base | Way::Late(_) | Way::Hold(_) => Some(plain),
        // 剛好跌 20% 也算（浮點數會差一點點）
        Way::Stop(p) => early(&|r| r <= -p + 1e-9),
        Way::Take(p) => early(&|r| r >= p - 1e-9),
        Way::Dip(p) => {
            let want = close(s)? * (1.0 - p);
            let got = (e..e + WAIT).find_map(|i| a.adj_low[i].filter(|l| *l <= want).and_then(|_| open(i)).map(|o| o.min(want)));
            Some(got.map_or(Trade { net: 0.0, used: false }, |b| Trade { net: full(b, end), used: true }))
        }
        Way::Close => Some(Trade { net: full(close(e)?, end), used: true }),
        Way::Halves => Some(Trade { net: (full(buy, end) + full(open(e + WAIT)?, end)) / 2.0, used: true }),
    }
}

pub(super) fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

pub(super) fn quarters(v: &[(NaiveDate, f64)]) -> Vec<f64> {
    let mut m: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for (d, x) in v {
        m.entry((d.year(), d.month0() / 3)).or_default().push(*x);
    }
    m.into_values().map(|v| mean(&v)).collect()
}

/// 最慘的一成平均
pub(super) fn worst(v: &[f64]) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    mean(&v[..(v.len() / 10).max(1)])
}

pub(super) fn won(v: &[f64]) -> f64 {
    v.iter().filter(|x| **x > 0.0).count() as f64 / v.len().max(1) as f64
}

pub(super) type Lists = Vec<(NaiveDate, Vec<String>)>;
pub(super) type Results<const N: usize> = Vec<BTreeMap<String, [Option<Trade>; N]>>;

/// 每次名單（由最看好排起），和每一檔在每一次名單、每一種做法的結果
pub(super) fn results<const N: usize>(db: &Path, work: &Path, threads: usize, ways: [Way; N]) -> Result<(Lists, Results<N>)> {
    each(db, work, threads, |a, s| ways.map(|w| trade(a, s, w)))
}

/// 每次名單（由最看好排起），和名單上每一檔照 `f`（那檔的還原股價、名單那天的位置）算出來的
fn each<T: Send>(db: &Path, work: &Path, threads: usize, f: impl Fn(&Adjusted, usize) -> T + Sync) -> Result<(Lists, Vec<BTreeMap<String, T>>)> {
    let lists = now(work)?;
    let by = on(db, threads, &lists, f)?;
    Ok((lists, by))
}

/// 上線的核心 AI 每一次的名單（2016–2026 年，由最看好排起）
pub(super) fn now(work: &Path) -> Result<Lists> {
    let data = load(work)?;
    let wide = wide_rank(&data, work, "final")?;
    let span = years("final")?;
    let score = scores(&data, &wide, &work.join("votes_final"), span.clone(), Model::Now, true, LAMBDA)?;
    Ok(listing(&data, &span, |i| wide[i] > 0 && score[i].is_finite())
        .into_iter()
        .map(|(d, mut who)| {
            who.sort_by(|&a, &b| score[b].total_cmp(&score[a]).then_with(|| data.sids[data.rows[a].sid as usize].cmp(&data.sids[data.rows[b].sid as usize])));
            (d, who.into_iter().map(|i| data.sids[data.rows[i].sid as usize].clone()).collect())
        })
        .collect())
}

/// 名單上每一檔照 `f` 算出來的
pub(super) fn on<T: Send>(db: &Path, threads: usize, lists: &Lists, f: impl Fn(&Adjusted, usize) -> T + Sync) -> Result<Vec<BTreeMap<String, T>>> {
    let calendar: Vec<NaiveDate> = SqliteStorage::open(db)?.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let mut need: BTreeMap<&str, Vec<(usize, usize)>> = BTreeMap::new();
    for (k, (d, who)) in lists.iter().enumerate() {
        let Ok(s) = calendar.binary_search(d) else { continue };
        who.iter().for_each(|id| need.entry(id).or_default().push((k, s)));
    }
    let need: Vec<(&str, Vec<(usize, usize)>)> = need.into_iter().collect();
    println!("{} 次名單（{}～{}），{} 檔股票", lists.len(), lists[0].0, lists[lists.len() - 1].0, need.len());
    let got = par(threads, &need, || Ok(SqliteStorage::open(db)?), |store, (id, spots)| {
        let a = stock::adjust(&calendar, &StockInputs::load(store, id)?);
        Ok(spots.iter().map(|&(k, s)| (k, id.to_string(), f(&a, s))).collect::<Vec<_>>())
    })?;
    let mut by: Vec<BTreeMap<String, T>> = lists.iter().map(|_| BTreeMap::new()).collect();
    got.into_iter().flatten().for_each(|(k, id, t)| {
        by[k].insert(id, t);
    });
    Ok(by)
}

/// 基準的做法（隔天開盤買前 10 名、放一個月）一年一年分開看。只是把同一批結果照年份分組，不挑、不改任何做法
pub fn by_year(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let (lists, by) = results(db, work, threads, [Way::Base])?;
    let mut years: BTreeMap<i32, Vec<(f64, f64)>> = BTreeMap::new();
    for (k, (d, who)) in lists.iter().enumerate() {
        let net = |id: &String| by[k].get(id).and_then(|t| t[0]).map(|t| t.net);
        let (top, all): (Vec<f64>, Vec<f64>) = (who.iter().take(TOP).filter_map(net).collect(), who.iter().filter_map(net).collect());
        if !top.is_empty() {
            years.entry(d.year()).or_default().push((mean(&top), mean(&all)));
        }
    }
    let out: Vec<Value> = years
        .iter()
        .map(|(y, v)| {
            let (top, all): (Vec<f64>, Vec<f64>) = v.iter().copied().unzip();
            println!("{y}：{} 次名單，照名單平均一次 {:+.2}%（{:.0}% 的次數賺），全部股票 {:+.2}%", v.len(), mean(&top) * 100.0, won(&top) * 100.0, mean(&all) * 100.0);
            json!({"year": y, "lists": v.len(), "net": mean(&top), "won": won(&top), "all": mean(&all)})
        })
        .collect();
    std::fs::write(OUT_YEARS, serde_json::to_string_pretty(&json!({"plan": "docs/preregistration/list_exits.md", "years": out}))?)?;
    Ok(())
}

/// 過了 5、10、15、20 天，看好、不看好的 10 檔平均比全部股票多多少（從名單那天的收盤算起，還沒扣成本）。只做描述：讓上線後「走到哪了」有得比
pub fn path(db: &Path, work: &Path, threads: usize) -> Result<()> {
    const AGES: [usize; 5] = [1, 5, 10, 15, 20];
    let (lists, by) = each(db, work, threads, |a, s| {
        let at = |i: usize| a.total_return.get(i).copied().flatten().filter(|v| *v > 0.0);
        AGES.map(|k| if a.discontinuity[s + 1..=s + k].contains(&true) { None } else { Some(at(s + k)? / at(s)? - 1.0) })
    })?;
    for (g, age) in AGES.iter().enumerate() {
        let (mut good, mut bad) = (Vec::new(), Vec::new());
        for (k, (_, who)) in lists.iter().enumerate() {
            let of = |v: &[String]| mean(&v.iter().filter_map(|id| by[k].get(id)?[g]).collect::<Vec<_>>());
            if who.iter().filter(|id| by[k].get(*id).is_some_and(|x| x[g].is_some())).count() * 10 < who.len() * 9 {
                continue;
            }
            let all = of(who);
            good.push(of(&who[..TOP]) - all);
            bad.push(of(&who[who.len() - TOP..]) - all);
        }
        let say = |v: &mut Vec<f64>| {
            v.sort_by(f64::total_cmp);
            let at = |p: f64| v[(p * (v.len() - 1) as f64).round() as usize] * 100.0;
            format!("{:+.2}%（10 次有 8 次在 {:+.1}%～{:+.1}%；贏的次數 {:.0}%）", mean(v) * 100.0, at(0.1), at(0.9), won(v) * 100.0)
        };
        println!("過了 {age:>2} 天，{} 次名單：看好的比全部 {}；不看好的比全部 {}", good.len(), say(&mut good), say(&mut bad));
    }
    Ok(())
}

/// 每次名單的前 20 名、最後 20 名和各自放一個月的結果，倒進一個檔（看集中在哪些產業、大盤跌的時候怎樣）。同一批結果，不挑、不改任何做法
pub fn dump(db: &Path, work: &Path, threads: usize, out: &Path) -> Result<()> {
    let (lists, by) = results(db, work, threads, [Way::Base])?;
    let rows: Vec<Value> = lists
        .iter()
        .enumerate()
        .map(|(k, (d, who))| {
            let net = |id: &String| by[k].get(id).and_then(|t| t[0]).map(|t| t.net);
            let part = |v: &[String]| v.iter().map(|id| json!([id, net(id)])).collect::<Vec<_>>();
            let all: Vec<f64> = who.iter().filter_map(net).collect();
            json!({"date": d.to_string(), "top": part(&who[..who.len().min(20)]), "bottom": part(&who[who.len().saturating_sub(20)..]), "all": mean(&all), "n": all.len()})
        })
        .collect();
    std::fs::write(out, serde_json::to_string(&rows)?)?;
    Ok(())
}

pub fn run(db: &Path, work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let (lists, by) = results(db, work, threads, WAYS.map(|w| w.1))?;

    // 一次名單的前 n 名平均；全部股票平均（放多久的比較要用）。每一檔要基準和那種做法都算得出來
    let top = |k: usize, w: usize, n: usize| -> Vec<Trade> {
        lists[k].1.iter().take(n).filter_map(|id| by[k].get(id)).filter(|t| t[0].is_some()).filter_map(|t| t[w]).collect()
    };
    let avg = |v: &[Trade]| (!v.is_empty()).then(|| v.iter().map(|t| t.net).sum::<f64>() / v.len() as f64);
    let everyone = |k: usize, w: usize| {
        let v: Vec<f64> = by[k].values().filter_map(|t| t[w]).map(|t| t.net + COST).collect();
        (!v.is_empty()).then(|| mean(&v))
    };
    let per_month = |way: Way| if let Way::Hold(h) = way { MONTH as f64 / h as f64 } else { 1.0 };
    let mut out = Vec::new();
    for (w, (name, way)) in WAYS.iter().enumerate() {
        let hold = matches!(way, Way::Hold(_));
        let mut diff = Vec::new();
        let (mut each, mut lots) = (Vec::new(), Vec::new());
        for (k, (d, _)) in lists.iter().enumerate() {
            let (a, b) = (top(k, w, TOP), top(k, 0, TOP));
            let (Some(x), Some(y)) = (avg(&a), avg(&b)) else { continue };
            if hold {
                // 比同一天全部股票多賺的，扣掉成本，換算成每 20 個交易日
                let (Some(ex), Some(ey)) = (everyone(k, w), everyone(k, 0)) else { continue };
                diff.push((*d, (x - ex) * per_month(*way) - (y - ey)));
                lots.push((x - ex) * per_month(*way));
            } else {
                diff.push((*d, x - y));
                lots.push(x);
            }
            each.extend(a);
        }
        let nets: Vec<f64> = each.iter().map(|t| t.net).collect();
        let since: Vec<(NaiveDate, f64)> = diff.iter().filter(|x| x.0.year() >= 2021).copied().collect();
        let late = mean(&since.iter().map(|x| x.1).collect::<Vec<_>>());
        let t = if w == 0 { 0.0 } else { t_stat(&quarters(&diff)) };
        let gain = mean(&diff.iter().map(|x| x.1).collect::<Vec<_>>());
        let word = if t >= 3.0 && late > 0.0 { "比較好" } else if t <= -3.0 && late < 0.0 { "比較差" } else { "差不多" };
        out.push(json!({"way": name, "lists": diff.len(), "trades": nets.len(), "net": mean(&nets), "won": won(&nets), "worst": worst(&nets),
            "used": each.iter().filter(|t| t.used).count() as f64 / each.len().max(1) as f64, "list_net": mean(&lots), "list_worst": worst(&lots),
            "gain": gain, "gain_2021": late, "t": t, "word": if w == 0 { "" } else { word }}));
    }
    // 只買幾檔：每次名單的平均
    let few: Vec<Value> = [1, 3, 5, 10]
        .into_iter()
        .map(|n| {
            let v: Vec<f64> = (0..lists.len()).filter_map(|k| avg(&top(k, 0, n))).collect();
            json!({"n": n, "lists": v.len(), "net": mean(&v), "lost": 1.0 - won(&v), "worst": worst(&v)})
        })
        .collect();
    // 開盤就漲停、買不到的比例
    let (mut stuck, mut all) = (0usize, 0usize);
    for k in 0..lists.len() {
        for t in top(k, 0, TOP) {
            all += 1;
            stuck += usize::from(t.net == 0.0);
        }
    }
    let v = json!({"plan": "docs/preregistration/list_exits.md", "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "ways": out, "few": few, "limit_up_at_open": stuck as f64 / all.max(1) as f64});
    std::fs::write(OUT, serde_json::to_string_pretty(&v)?)?;
    let f = |x: &Value, k: &str| x[k].as_f64().unwrap_or(f64::NAN) * 100.0;
    println!("| 做法 | 平均一次 | 賺錢 | 最慘一成 | 用到 | 比基準 | 2021 年起 | t | |\n|---|---|---|---|---|---|---|---|---|");
    for x in &out {
        println!(
            "| {} | {:+.2}% | {:.1}% | {:.1}% | {:.0}% | {:+.2}% | {:+.2}% | {:.2} | {} |",
            x["way"].as_str().unwrap_or(""), f(x, "net"), f(x, "won"), f(x, "worst"), f(x, "used"), f(x, "gain"), f(x, "gain_2021"), x["t"].as_f64().unwrap_or(0.0), x["word"].as_str().unwrap_or("")
        );
    }
    for x in &few {
        println!("只買前 {} 名：平均 {:+.2}%，{:.1}% 的次數賠錢，最慘的一成平均 {:.1}%", x["n"], f(x, "net"), f(x, "lost"), f(x, "worst"));
    }
    println!("開盤就漲停、買不到的：{:.2}%", f(&v, "limit_up_at_open"));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 30 天的假股票：每天開盤 = 收盤 = `v`
    fn flat(v: &[f64]) -> Adjusted {
        let col: Vec<Option<f64>> = v.iter().map(|x| Some(*x)).collect();
        let n = v.len();
        Adjusted {
            close: col.clone(), total_return: col.clone(), adj_open: col.clone(), adj_high: col.clone(), adj_low: col.clone(), daily_return: vec![None; n], volume: vec![None; n],
            turnover: vec![None; n], open_limit_up: vec![false; n], open_limit_down: vec![false; n], discontinuity: vec![false; n],
        }
    }

    #[test]
    fn each_way_buys_and_sells_when_it_says() {
        // 第 0 天訊號，第 1 天開盤 100 買；第 3 天收盤 85，第 4 天 80，第 21 天 120
        let mut v = vec![100.0; 30];
        (v[3], v[4], v[21]) = (85.0, 80.0, 120.0);
        let a = flat(&v);
        let net = |w: Way| trade(&a, 0, w).unwrap();
        assert!((net(Way::Base).net - (0.2 - COST)).abs() < 1e-12 && !net(Way::Base).used);
        // 跌 15% 那天收盤才知道，隔天（80）賣；跌 20% 是第 4 天收盤，第 5 天回到 100 才賣
        assert!((net(Way::Stop(0.15)).net - (-0.2 - COST)).abs() < 1e-12 && net(Way::Stop(0.15)).used);
        assert!((net(Way::Stop(0.20)).net - (0.0 - COST)).abs() < 1e-12);
        assert!(!net(Way::Take(0.1)).used, "第 21 天才漲，那天本來就要賣");
        // 掛 95：第 3 天最低 85 買到，付的是開盤的 85；掛 5 天內沒到的不買
        assert!((net(Way::Dip(0.05)).net - (120.0 / 85.0 - 1.0 - COST)).abs() < 1e-12);
        assert_eq!(trade(&flat(&[100.0; 30]), 0, Way::Dip(0.03)), Some(Trade { net: 0.0, used: false }));
        assert!((net(Way::Halves).net - (0.2 - COST)).abs() < 1e-12);
        // 晚 1 天：第 2 天買、第 22 天賣
        assert!((net(Way::Late(1)).net + COST).abs() < 1e-12);
        // 開盤漲停買不到；跌停賣不掉，延一天
        let mut b = flat(&v);
        b.open_limit_up[1] = true;
        assert_eq!(trade(&b, 0, Way::Stop(0.07)), Some(Trade { net: 0.0, used: false }));
        let mut b = flat(&v);
        b.open_limit_down[21] = true;
        assert!((trade(&b, 0, Way::Base).unwrap().net + COST).abs() < 1e-12);
        // 有斷點、資料不夠長的不算
        b.discontinuity[10] = true;
        assert!(trade(&b, 0, Way::Base).is_none() && trade(&a, 20, Way::Base).is_none());
    }
}

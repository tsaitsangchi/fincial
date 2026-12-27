//! 照「今天要做的事」那張單子做（前 10 名各買一份、掉出前 20 名才賣、賣掉的錢買新的），和同一段時間直接放 0050 比
//! （docs/preregistration/list_vs_0050.md）。只描述：不挑做法、不改名單、不改模型。
//! 用法：`stock_range_300 follow --work data/research/stock_think_exam --db data/research/fincial.db`

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::stock::{self, Adjusted, StockInputs};
use fincial_storage::{SqliteStorage, Storage};
use serde_json::{Value, json};

use super::exits::{Lists, TOP, can_sell, mean, now, on, won};

const OUT: &str = "data/stock_list_follow.json";
/// 每 5 個交易日一份名單；4 份算一個月
const STEP: usize = 5;
const MONTH: usize = 4;
/// 掉出前 20 名才賣
const KEEP: usize = 20;
const FEE: f64 = 0.001425;
const TAX: f64 = 0.003;
const ETF: &str = "0050";
const ETF_TAX: f64 = 0.001;
const MONTHS: [usize; 6] = [1, 3, 6, 12, 24, 36];
const SPANS: [(&str, i32, i32); 4] = [("2016 年起", 2016, 9999), ("2016～2020", 2016, 2020), ("2021～2023", 2021, 2023), ("2024 年起", 2024, 9999)];
const SPANS_NEW: [(&str, i32, i32); 3] = [("2020 年起", 2020, 9999), ("2020～2023", 2020, 2023), ("2024 年起", 2024, 9999)];

/// 一檔從這份名單隔天的開盤，到下一份名單隔天的開盤
#[derive(Debug, Clone, Copy, PartialEq)]
struct Leg {
    /// 買得到（有開盤、不是一開盤就漲停）
    buy: bool,
    /// 繼續放著：1 元變多少
    hold: f64,
    /// 到期要賣（一開盤就跌停或停牌，就等到第一個賣得掉的開盤）：1 元變多少
    sell: f64,
}

fn leg(a: &Adjusted, s: usize) -> Option<Leg> {
    let (e, x) = (s + 1, s + 1 + STEP);
    if x >= a.adj_open.len() {
        return None;
    }
    let good = |v: Option<f64>| v.filter(|v| *v > 0.0);
    // 停牌的日子沒有開盤價：用之前最近一次的價格
    let at = |i: usize| (0..=i).rev().find_map(|j| good(a.adj_open[j]).or(good(a.total_return[j])));
    let (from, to) = (at(e)?, at(x)?);
    let out = can_sell(a, x).and_then(|i| good(a.adj_open[i])).unwrap_or(to);
    Some(Leg { buy: good(a.adj_open[e]).is_some() && !a.open_limit_up[e], hold: to / from, sell: out / from })
}

type Legs = Vec<BTreeMap<String, Option<Leg>>>;

/// 照單子做下來的結果
#[derive(Debug, Clone, PartialEq)]
struct Done {
    /// 1 元最後變多少（全部賣掉以後）
    end: f64,
    /// 換了幾檔（不含第一次買、最後一次賣）
    swaps: usize,
    /// 每一份名單以後的市值
    curve: Vec<f64>,
}

/// 從第 `from` 份名單開始，照做 `n` 份，最後全部賣掉
fn follow(lists: &Lists, legs: &Legs, from: usize, n: usize) -> Option<Done> {
    let mut slots: Vec<(Option<&str>, f64)> = vec![(None, 1.0 / TOP as f64); TOP];
    let mut done = Done { end: 0.0, swaps: 0, curve: Vec::with_capacity(n) };
    for k in from..from + n {
        let who = &lists.get(k)?.1;
        let held: Vec<&str> = slots.iter().filter_map(|s| s.0).collect();
        let mut new = who.iter().take(TOP).map(String::as_str).filter(|id| !held.contains(id) && legs[k].get(*id).copied().flatten().is_some_and(|l| l.buy));
        for (id, v) in slots.iter_mut().filter(|s| s.0.is_none()) {
            *id = new.next();
            if id.is_some() {
                *v *= 1.0 - FEE;
            }
        }
        let last = k + 1 == from + n;
        for (id, v) in slots.iter_mut() {
            let Some(who) = *id else { continue };
            let l = legs[k].get(who).copied().flatten()?;
            if last || !lists.get(k + 1)?.1.iter().take(KEEP).any(|x| x == who) {
                *v *= l.sell * (1.0 - FEE - TAX);
                *id = None;
                done.swaps += usize::from(!last);
            } else {
                *v *= l.hold;
            }
        }
        done.curve.push(slots.iter().map(|s| s.1).sum());
    }
    done.end = *done.curve.last()?;
    Some(done)
}

/// 同一段時間直接放 0050（配息再買）
fn hold(etf: &[Option<Leg>], from: usize, n: usize) -> Option<Done> {
    let mut v = 1.0 - FEE;
    let mut curve = Vec::with_capacity(n);
    for l in etf.get(from..from + n)? {
        v *= (*l)?.hold;
        curve.push(v);
    }
    Some(Done { end: v * (1.0 - FEE - ETF_TAX), swaps: 0, curve })
}

/// 從高點最多掉多少
fn drop(curve: &[f64]) -> f64 {
    let mut top = 1.0f64;
    curve.iter().fold(0.0f64, |d, v| {
        top = top.max(*v);
        d.min(v / top - 1.0)
    })
}

/// 每一年第一份名單是第幾份、那一年有幾份（最後一年不滿也算）
fn years_of(lists: &Lists) -> Vec<(i32, usize, usize)> {
    let mut out: Vec<(i32, usize, usize)> = Vec::new();
    for (k, l) in lists.iter().enumerate() {
        match out.last_mut() {
            Some(y) if y.0 == l.0.year() => y.2 += 1,
            _ => out.push((l.0.year(), k, 1)),
        }
    }
    out
}

/// 由差到好排起，排在 `p` 那個位置的
fn at(v: &[f64], p: f64) -> f64 {
    let mut v = v.to_vec();
    v.sort_by(f64::total_cmp);
    v.get((v.len() as f64 * p) as usize).copied().unwrap_or(f64::NAN)
}

/// 最差的一成（那一成裡最好的一個）
fn tenth(v: &[f64]) -> f64 {
    at(v, 0.1)
}

fn text(v: &[f64]) -> Value {
    json!({"won": won(v), "mean": mean(v), "median": at(v, 0.5), "tenth": tenth(v)})
}

/// 一種名單照做的成績：從頭做到尾，和從每一份名單開始做幾個月
fn table(db: &Path, threads: usize, lists: &Lists, spans: &[(&str, i32, i32)]) -> Result<Value> {
    let legs = on(db, threads, lists, leg)?;
    let store = SqliteStorage::open(db)?;
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let etf = stock::adjust(&calendar, &StockInputs::load(&store, ETF)?);
    let spot = |d: &NaiveDate| calendar.binary_search(d).ok().with_context(|| format!("{d} 不是交易日"));
    let days: Vec<usize> = lists.iter().map(|l| spot(&l.0)).collect::<Result<_>>()?;
    ensure!(days.windows(2).all(|w| w[1] - w[0] == STEP), "名單不是每 {STEP} 個交易日一份");
    let etf: Vec<Option<Leg>> = days.iter().map(|&s| leg(&etf, s)).collect();

    let n = etf.iter().take_while(|l| l.is_some()).count();
    let years = (n * STEP) as f64 / 244.0;
    let (a, b) = (follow(lists, &legs, 0, n).context("算不出從頭做到尾")?, hold(&etf, 0, n).context("0050 算不出來")?);
    let year = |d: &Done| d.end.powf(1.0 / years) - 1.0;
    let swaps = a.swaps as f64 / n as f64 * MONTH as f64;
    println!("從頭做到尾（{}～，{years:.1} 年）：照單子一年 {:+.1}%、最多掉 {:.1}%、一個月換 {swaps:.1} 檔；0050 一年 {:+.1}%、最多掉 {:.1}%", lists[0].0, year(&a) * 100.0, drop(&a.curve) * 100.0, year(&b) * 100.0, drop(&b.curve) * 100.0);
    // 每年年初重新平均分成 10 份、年底全部賣掉：一路做下來不重新平均分，最後會只剩一兩檔在決定輸贏
    let mut each = Vec::new();
    for (y, k, m) in years_of(lists) {
        let m = m.min(n.saturating_sub(k));
        if let (Some(l), Some(e)) = (follow(lists, &legs, k, m), hold(&etf, k, m)) {
            println!("{y} 年：照單子 {:+.1}%（最多掉 {:.1}%）、0050 {:+.1}%（{:.1}%）", (l.end - 1.0) * 100.0, drop(&l.curve) * 100.0, (e.end - 1.0) * 100.0, drop(&e.curve) * 100.0);
            each.push(json!({"year": y, "lists": m, "list": l.end - 1.0, "list_drop": drop(&l.curve), "etf": e.end - 1.0, "etf_drop": drop(&e.curve)}));
        }
    }
    let whole = json!({"from": lists[0].0.to_string(), "years": years, "list": {"year": year(&a), "drop": drop(&a.curve), "swaps_a_month": swaps}, "etf": {"year": year(&b), "drop": drop(&b.curve)}});

    let mut rows = Vec::new();
    for m in MONTHS {
        let all: Vec<(i32, f64, f64)> =
            (0..lists.len()).filter_map(|i| Some((lists[i].0.year(), follow(lists, &legs, i, m * MONTH)?.end - 1.0, hold(&etf, i, m * MONTH)?.end - 1.0))).collect();
        for (name, lo, hi) in spans {
            let part: Vec<&(i32, f64, f64)> = all.iter().filter(|r| (*lo..=*hi).contains(&r.0)).collect();
            if part.len() < 20 {
                continue;
            }
            let of = |f: &dyn Fn(&(i32, f64, f64)) -> f64| part.iter().map(|r| f(r)).collect::<Vec<f64>>();
            let (x, y, half) = (of(&|r| r.1), of(&|r| r.2), of(&|r| (r.1 + r.2) / 2.0));
            let beat = part.iter().filter(|r| r.1 > r.2).count() as f64 / part.len() as f64;
            println!(
                "{m:>2} 個月 {name} {} 段：賺的次數 單子 {:.0}%、0050 {:.0}%、一半一半 {:.0}%；單子贏 0050 {:.0}%；平均 {:+.1}%、{:+.1}%；最差一成 {:+.1}%、{:+.1}%、{:+.1}%",
                part.len(), won(&x) * 100.0, won(&y) * 100.0, won(&half) * 100.0, beat * 100.0, mean(&x) * 100.0, mean(&y) * 100.0, tenth(&x) * 100.0, tenth(&y) * 100.0, tenth(&half) * 100.0
            );
            rows.push(json!({"months": m, "span": name, "runs": part.len(), "list": text(&x), "etf": text(&y), "half": text(&half), "beat": beat}));
        }
    }
    Ok(json!({"whole": whole, "each_year": each, "runs": rows}))
}

fn save(v: &Value) -> Result<()> {
    let mut all: Value = std::fs::read(OUT).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"plan": "docs/preregistration/list_vs_0050.md"}));
    v.as_object().into_iter().flatten().for_each(|(k, v)| all[k] = v.clone());
    Ok(std::fs::write(OUT, serde_json::to_string_pretty(&all)?)?)
}

/// 2016–2026 年，上線到 12/24 的核心 AI 的名單
pub fn run(db: &Path, work: &Path, threads: usize) -> Result<()> {
    save(&json!({"now": table(db, threads, &now(work)?, &SPANS)?}))
}

/// 2020–2026 年，12/28 起用的新排名（自己寫公式）和原本的，同一批日子
pub fn run_new(db: &Path, work: &Path, threads: usize) -> Result<()> {
    let [old, new] = super::think::lists(work, threads)?;
    println!("== 原本的名單");
    let a = table(db, threads, &old, &SPANS_NEW)?;
    println!("== 新排名的名單");
    let b = table(db, threads, &new, &SPANS_NEW)?;
    save(&json!({"exam_now": a, "exam_new": b}))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(i: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2024, 1, i).unwrap()
    }

    #[test]
    fn a_stock_is_only_sold_when_it_leaves_the_first_twenty() {
        // A 一直在第 1 名；B 第二份掉到第 21 名（要賣）；C 補進來
        let fill = |n: usize| (0..n).map(|i| format!("x{i}")).collect::<Vec<_>>();
        let first: Vec<String> = ["A", "B"].iter().map(|s| s.to_string()).chain(fill(8)).collect();
        let mut second: Vec<String> = ["A", "C"].iter().map(|s| s.to_string()).chain(fill(18)).collect();
        second.push("B".into());
        let lists: Lists = vec![(day(1), first.clone()), (day(8), second.clone())];
        let flat = Some(Leg { buy: true, hold: 1.0, sell: 1.0 });
        let mut legs: Legs = lists.iter().map(|l| l.1.iter().map(|id| (id.clone(), flat)).collect()).collect();
        legs[0].insert("A".into(), Some(Leg { buy: true, hold: 1.1, sell: 9.0 }));
        legs[0].insert("B".into(), Some(Leg { buy: true, hold: 9.0, sell: 0.8 }));
        legs[1].insert("C".into(), Some(Leg { buy: true, hold: 9.0, sell: 1.5 }));
        let d = follow(&lists, &legs, 0, 2).unwrap();
        let (buy, sell) = (1.0 - FEE, 1.0 - FEE - TAX);
        // A 放著（用 hold），B 賣掉（用 sell）再買 C；其他 8 檔都還在前 20 名
        let want = 0.1 * buy * 1.1 * sell + 0.1 * buy * 0.8 * sell * buy * 1.5 * sell + 0.8 * buy * sell;
        assert!((d.end - want).abs() < 1e-12 && d.swaps == 1 && d.curve.len() == 2, "{d:?} {want}");
        // 買不到的先放現金；名單不夠長就沒有答案
        legs[0].insert("A".into(), Some(Leg { buy: false, hold: 5.0, sell: 5.0 }));
        let one = follow(&lists, &legs, 0, 1).unwrap();
        assert!((one.end - (0.1 + 0.1 * buy * 0.8 * sell + 0.8 * buy * sell)).abs() < 1e-12, "{one:?}");
        assert!(follow(&lists, &legs, 1, 2).is_none());
        legs[1].insert("C".into(), None);
        assert!(follow(&lists, &legs, 0, 2).unwrap().end.is_finite(), "沒有價格的不買");
    }

    #[test]
    fn holding_the_fund_pays_the_cost_once() {
        let l = |h: f64| Some(Leg { buy: true, hold: h, sell: h });
        let d = hold(&[l(1.1), l(0.5), l(1.2), None], 0, 3).unwrap();
        assert!((d.end - (1.0 - FEE) * 1.1 * 0.5 * 1.2 * (1.0 - FEE - ETF_TAX)).abs() < 1e-12);
        assert!((drop(&d.curve) + 0.5).abs() < 1e-9, "{}", drop(&d.curve));
        assert!(hold(&[l(1.1), None], 0, 2).is_none() && hold(&[l(1.1)], 0, 2).is_none());
        // 一年一年分開：每一年從第幾份開始、有幾份
        let lists: Lists = [(2020, 12), (2021, 1), (2021, 6), (2022, 3)].iter().map(|(y, m)| (NaiveDate::from_ymd_opt(*y, *m, 1).unwrap(), Vec::new())).collect();
        assert_eq!(years_of(&lists), [(2020, 0, 1), (2021, 1, 2), (2022, 3, 1)]);
        assert_eq!(tenth(&[5.0, 1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0]), 2.0);
    }
}

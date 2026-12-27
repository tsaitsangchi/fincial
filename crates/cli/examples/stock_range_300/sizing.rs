//! 照名單買，要拿多少錢去買、同一個產業最多買幾檔（docs/preregistration/list_sizing.md，看結果之前寫好）。
//! 只問「怎麼買」，不改名單。用法：`stock_range_300 sizing --work data/research/stock_think_exam --db data/research/fincial.db`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::marketvol::Book;
use fincial_app::stockdir_ai::t_stat;
use serde_json::{Value, json};

use super::exits::{Lists, TOP, Way, mean, quarters, results, won, worst};

/// 大盤波動的預測和產業在正式的資料庫裡（只讀）
const LIVE: &str = "data/fincial.db";
const OUT: &str = "data/stock_list_sizing.json";
/// 一年震 15%（「股票放幾成」的目標，和 `fincial risk` 同一個）
const TARGET: f64 = 0.15;
/// 每 5 個交易日一次名單、放 20 天：每 4 次取一次就不重疊
const CHAINS: usize = 4;
const CAPS: [usize; 3] = [2, 3, 4];

/// 一次名單：日期、賺賠
type Month = (NaiveDate, f64);

/// 從高點最多掉多少（一次接一次做下去）
fn drop(v: impl Iterator<Item = f64>) -> f64 {
    let (mut now, mut top, mut most) = (1.0f64, 1.0f64, 0.0f64);
    for x in v {
        now *= 1.0 + x;
        top = top.max(now);
        most = most.min(now / top - 1.0);
    }
    most
}

fn spread(v: &[f64]) -> f64 {
    let m = mean(v);
    (v.iter().map(|x| (x - m).powi(2)).sum::<f64>() / v.len().max(1) as f64).sqrt()
}

/// 4 串各自從高點最多掉多少、一年平均賺多少
fn chains(v: &[Month]) -> (Vec<f64>, Vec<f64>) {
    (0..CHAINS)
        .map(|o| {
            let c: Vec<f64> = v.iter().skip(o).step_by(CHAINS).map(|x| x.1).collect();
            let grown: f64 = c.iter().map(|x| 1.0 + x).product();
            (drop(c.iter().copied()), grown.powf(12.6 / c.len().max(1) as f64) - 1.0)
        })
        .unzip()
}

fn show(name: &str, v: &[Month]) -> Value {
    let x: Vec<f64> = v.iter().map(|m| m.1).collect();
    let (down, year) = chains(v);
    let pct = |v: &[f64]| v.iter().map(|x| format!("{:.1}%", x * 100.0)).collect::<Vec<_>>().join("、");
    println!("{name:<14} 平均一個月 {:+.2}%、賺的次數 {:.1}%、最慘一成 {:+.1}%、高低差 {:.2}%、一年平均 {}、最多掉 {}", mean(&x) * 100.0, won(&x) * 100.0, worst(&x) * 100.0, spread(&x) * 100.0, pct(&year), pct(&down));
    json!({"way": name, "lists": x.len(), "net": mean(&x), "won": won(&x), "worst": worst(&x), "spread": spread(&x), "year": year, "drop": down})
}

/// 由最看好的往下挑 `want` 檔，同一個產業最多 `cap` 檔；沒有分類的不限制
fn capped<'a>(who: &'a [String], of: &HashMap<String, String>, cap: usize, want: usize) -> Vec<&'a String> {
    let mut have: HashMap<&str, usize> = HashMap::new();
    who.iter()
        .filter(|id| match of.get(*id) {
            None => true,
            Some(i) => {
                let n = have.entry(i).or_default();
                *n += 1;
                *n <= cap
            }
        })
        .take(want)
        .collect()
}

fn crowd(who: &[String], of: &HashMap<String, String>) -> usize {
    let mut n: HashMap<&str, usize> = HashMap::new();
    who.iter().take(TOP).filter_map(|id| of.get(id)).for_each(|i| *n.entry(i).or_default() += 1);
    n.into_values().max().unwrap_or(0)
}

/// 每次名單挑出來的平均賺賠；算不出來的那次不算
fn months<'a>(lists: &'a Lists, net: impl Fn(usize, &str) -> Option<f64>, pick: impl Fn(&'a [String]) -> Vec<&'a String>) -> Vec<Option<Month>> {
    lists
        .iter()
        .enumerate()
        .map(|(k, (d, who))| {
            let v: Vec<f64> = pick(who).into_iter().filter_map(|id| net(k, id)).collect();
            (!v.is_empty()).then(|| (*d, mean(&v)))
        })
        .collect()
}

/// 比基準好、差、差不多：每一季平均的 t，和 2021 年以後是不是同一邊（和 list_exits 同一把尺）
fn against(new: &[Month], old: &[Month]) -> (f64, f64, f64, &'static str) {
    let diff: Vec<Month> = new.iter().zip(old).map(|(a, b)| (a.0, a.1 - b.1)).collect();
    let late = mean(&diff.iter().filter(|x| x.0.year() >= 2021).map(|x| x.1).collect::<Vec<_>>());
    let (gain, t) = (mean(&diff.iter().map(|x| x.1).collect::<Vec<_>>()), t_stat(&quarters(&diff)));
    (gain, late, t, if t >= 3.0 && late > 0.0 { "比較好" } else if t <= -3.0 && late < 0.0 { "比較差" } else { "差不多" })
}

pub fn run(db: &Path, work: &Path, threads: usize) -> Result<()> {
    ensure!(!Path::new(OUT).exists(), "{OUT} 已經有了：只算一次");
    let live = Path::new(LIVE);
    let (lists, by) = results(db, work, threads, [Way::Base])?;
    let net = |k: usize, id: &str| by[k].get(id).and_then(|t| t[0]).map(|t| t.net);
    let base = months(&lists, net, |w| w.iter().take(TOP).collect());
    let all = months(&lists, net, |w| w.iter().collect());

    // 頁面每一天會說的震盪：只用以前就知道的
    let book = Book::load(live, live.parent().context("正式的資料庫沒有資料夾")?)?;
    let said: BTreeMap<NaiveDate, f64> = book.dates.iter().zip(book.shown()).filter_map(|(d, v)| Some((*d, v?))).collect();
    let rows: Vec<(NaiveDate, f64, f64, f64)> =
        base.iter().zip(&all).filter_map(|(b, a)| Some((b.as_ref()?.0, b.as_ref()?.1, a.as_ref()?.1, *said.get(&b.as_ref()?.0)?))).collect();
    println!("{} 次名單有結果、也有當天的震盪", rows.len());

    println!("\n問題一：拿多少錢去買");
    let share = |vol: f64| (TARGET / vol).min(1.0);
    let usual = mean(&rows.iter().map(|r| share(r.3)).collect::<Vec<_>>());
    let full: Vec<Month> = rows.iter().map(|r| (r.0, r.1)).collect();
    let scaled: Vec<Month> = rows.iter().map(|r| (r.0, r.1 * share(r.3))).collect();
    let fixed: Vec<Month> = rows.iter().map(|r| (r.0, r.1 * usual)).collect();
    println!("照比例買平均放 {:.0}%（最少 {:.0}%）", usual * 100.0, rows.iter().map(|r| share(r.3)).fold(1.0, f64::min) * 100.0);
    let ways = [show("每次全部買", &full), show("照比例買", &scaled), show("每次放一樣多", &fixed)];
    let mut order: Vec<usize> = (0..rows.len()).collect();
    order.sort_by(|&a, &b| rows[a].3.total_cmp(&rows[b].3));
    let third = |v: &[Month], p: usize| spread(&order[p * order.len() / 3..(p + 1) * order.len() / 3].iter().map(|&i| v[i].1).collect::<Vec<_>>());
    let (even, plain) = (third(&scaled, 2) / third(&scaled, 0), third(&full, 2) / third(&full, 0));
    println!("震最大的三分之一，賺賠的高低差是震最小的幾倍：照比例買 {even:.2}、全部買 {plain:.2}");
    let down = |v: &[Month]| chains(v).0;
    let less = |a: &[f64], b: &[f64]| a.iter().zip(b).filter(|(a, b)| a > b).count();
    let (calmer, below) = (less(&down(&scaled), &down(&full)), less(&down(&scaled), &down(&fixed)));
    let (gain, late, t, _) = against(&scaled, &fixed);
    let word = if below >= 3 && t > -1.0 { "比較好" } else if below <= CHAINS - 3 && t < 0.0 { "比較差" } else { "差不多" };
    println!("最多掉的：{calmer} 串比全部買少、{below} 串比放一樣多少；和放一樣多比，平均一個月 {:+.3}%（2021 年起 {:+.3}%，t {t:+.2}）→ {word}", gain * 100.0, late * 100.0);

    println!("\n問題二：同一個產業最多幾檔");
    let of = fincial_app::paper::industries(&fincial_app::shape::open(live)?)?;
    let mut spread_out = vec![show("不限制", &full)];
    for cap in CAPS {
        let v = months(&lists, net, |w| capped(w, &of, cap, TOP));
        let (new, old): (Vec<Month>, Vec<Month>) = v.iter().zip(&base).filter_map(|(a, b)| Some(((*a)?, (*b)?))).unzip();
        let mut x = show(&format!("最多 {cap} 檔"), &new);
        let (gain, late, t, word) = against(&new, &old);
        let calmer = less(&down(&new), &down(&old));
        println!("  比不限制：平均一個月 {:+.2}%（2021 年起 {:+.2}%，t {t:+.2}）→ {word}；最多掉的 {calmer} 串比較少", gain * 100.0, late * 100.0);
        x.as_object_mut().context("是物件")?.extend([("cap".into(), json!(cap)), ("gain".into(), json!(gain)), ("gain_2021".into(), json!(late)), ("t".into(), json!(t)), ("word".into(), json!(word)), ("calmer".into(), json!(calmer))]);
        spread_out.push(x);
    }

    // 全部股票漲、跌的時候名單怎樣；多常擠在同一個產業（只做描述）
    let moods: Vec<Value> = [("跌超過 5%", f64::NEG_INFINITY, -0.05), ("跌 5% 以內", -0.05, 0.0), ("漲 5% 以內", 0.0, 0.05), ("漲超過 5%", 0.05, f64::INFINITY)]
        .iter()
        .map(|&(name, lo, hi)| {
            let v: Vec<_> = rows.iter().filter(|r| r.2 >= lo && r.2 < hi).collect();
            let (top, everyone): (Vec<f64>, Vec<f64>) = v.iter().map(|r| (r.1, r.2)).unzip();
            json!({"all": name, "lists": v.len(), "net": mean(&top), "won": won(&top), "all_net": mean(&everyone)})
        })
        .collect();
    let crowds: Vec<usize> = lists.iter().map(|l| crowd(&l.1, &of)).collect();
    let out = json!({
        "plan": "docs/preregistration/list_sizing.md", "from": rows[0].0.to_string(), "to": rows[rows.len() - 1].0.to_string(), "lists": rows.len(),
        "share": {"target": TARGET, "usual": usual, "ways": ways, "even": even, "plain": plain, "calmer": calmer, "below_fixed": below, "gain": gain, "gain_2021": late, "t": t, "word": word},
        "caps": spread_out, "moods": moods, "crowded": crowds.iter().filter(|n| **n >= 4).count() as f64 / crowds.len() as f64,
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_the_biggest_fall_from_the_top() {
        assert!((drop([0.1, -0.2, 0.05, -0.1, 0.5].into_iter()) - (0.8 * 1.05 * 0.9 - 1.0)).abs() < 1e-12);
        assert_eq!(drop([0.1, 0.2].into_iter()), 0.0);
    }

    #[test]
    fn skips_a_stock_when_its_industry_is_full() {
        let who: Vec<String> = ["A", "B", "C", "D", "E", "F"].map(String::from).to_vec();
        let of: HashMap<String, String> = [("A", "半導體"), ("B", "半導體"), ("C", "半導體"), ("D", "金融"), ("F", "半導體")].map(|(a, b)| (a.into(), b.into())).into();
        assert_eq!(capped(&who, &of, 2, 4), ["A", "B", "D", "E"]);
        assert_eq!(capped(&who, &of, 9, 3), ["A", "B", "C"]);
        assert_eq!(crowd(&who, &of), 4);
    }

    #[test]
    fn four_chains_do_not_share_a_month() {
        let d = NaiveDate::from_ymd_opt(2020, 1, 1).unwrap();
        // 第 0 串：−10%、−10%；其他串都是 0
        let v: Vec<Month> = (0..8).map(|i| (d, if i % 4 == 0 { -0.1 } else { 0.0 })).collect();
        let (down, year) = chains(&v);
        assert!((down[0] + 0.19).abs() < 1e-12 && down[1..].iter().all(|x| *x == 0.0));
        assert!((year[0] - (0.81f64.powf(6.3) - 1.0)).abs() < 1e-12);
    }
}

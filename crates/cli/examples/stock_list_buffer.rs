//! 名單加緩衝的檢驗（docs/preregistration/stock_list_buffer.md，2026-12-23 看結果之前寫好）。
//!
//! 用法：
//! - `cargo run --release -p fincial-cli --example stock_list_buffer -- exam`：2016–2026，只跑一次，寫 `data/stock_list_buffer.json`
//!   （`--items 分數檔 --out 輸出.json`；`--keep 30`：掉出前 30 名才換，docs/preregistration/stock_range_300_repair.md）
//! - `… -- daily [--from 2026-07-01]`：用現在的模型把每個交易日都排一次（只看名字：每天更新時換幾檔、續看幾檔），
//!   寫 `data/stock_rank_daily.csv`

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::shape;
use fincial_app::stockdir_ai::t_stat;
use fincial_app::stockrank::data::{self, LAST_KNOWN, PanelCheck, par};
use fincial_app::stockrank::keep::{Held, KEEP, follow, moved, turn, turn_within};
use fincial_app::stockrank::lists::N;
use fincial_app::stockrank::live::{MODEL_FILE, Model};
use fincial_features::stock::{self, StockInputs};
use fincial_storage::{SqliteStorage, Storage};
use serde_json::{Value, json};

/// 每換一檔：手續費 0.1425% × 2 ＋ 證交稅 0.3%
const COST: f64 = 0.00585;
const RECENT: i32 = 2021;
const THREADS: usize = 6;

struct Item {
    sid: String,
    score: f64,
    /// 20 個交易日後有沒有比那天高（還不知道是 None）
    up: Option<bool>,
}

struct Day {
    date: NaiveDate,
    /// 由最看好到最不看好
    items: Vec<Item>,
}

impl Day {
    /// 由這一邊的最前面排起（看好：分數高的；不看好：分數低的）
    fn order(&self, good: bool) -> Vec<&str> {
        let v = self.items.iter().map(|i| i.sid.as_str());
        if good { v.collect() } else { v.rev().collect() }
    }

    /// `who` 裡面 20 個交易日後上漲的比例（都還不知道是 None）
    fn up(&self, who: &HashSet<&str>) -> Option<f64> {
        let v: Vec<f64> = self.items.iter().filter(|i| who.contains(i.sid.as_str())).filter_map(|i| i.up).map(|u| f64::from(u8::from(u))).collect();
        (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
    }
}

fn days_of(rows: impl Iterator<Item = (NaiveDate, Item)>) -> Vec<Day> {
    let mut by: BTreeMap<NaiveDate, Vec<Item>> = BTreeMap::new();
    for (d, i) in rows {
        by.entry(d).or_default().push(i);
    }
    by.into_iter()
        .map(|(date, mut items)| {
            items.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.sid.cmp(&b.sid)));
            Day { date, items }
        })
        .collect()
}

/// 每一季平均（沒有數字的日子不算）
fn quarters(v: &[(NaiveDate, f64)]) -> Vec<f64> {
    let mut m: BTreeMap<(i32, u32), (f64, f64)> = BTreeMap::new();
    for (d, x) in v {
        let e = m.entry((d.year(), d.month0() / 3)).or_default();
        *e = (e.0 + x, e.1 + 1.0);
    }
    m.into_values().map(|(s, n)| s / n).collect()
}

fn mean(v: &[(NaiveDate, f64)]) -> f64 {
    v.iter().map(|x| x.1).sum::<f64>() / v.len().max(1) as f64
}

fn recent(v: &[(NaiveDate, f64)]) -> Vec<(NaiveDate, f64)> {
    v.iter().filter(|x| x.0.year() >= RECENT).copied().collect()
}

fn both(a: &[(NaiveDate, f64)], b: &[(NaiveDate, f64)]) -> Vec<(NaiveDate, f64)> {
    let mut m: BTreeMap<NaiveDate, (f64, f64)> = BTreeMap::new();
    for (d, x) in a.iter().chain(b) {
        let e = m.entry(*d).or_default();
        *e = (e.0 + x, e.1 + 1.0);
    }
    m.into_iter().map(|(d, (s, n))| (d, s / n)).collect()
}

fn text(v: &[(NaiveDate, f64)]) -> Value {
    json!({"all": mean(v), "t": t_stat(&quarters(v)), "since_2021": mean(&recent(v)), "t_2021": t_stat(&quarters(&recent(v))), "days": v.len()})
}

/// 每檔在每個換股日的下一天開盤買、下一個換股日的下一天開盤賣，漲跌多少（還原除權息；停牌、有價格斷點的沒有）
fn weekly(db: &Path, days: &[Day]) -> Result<HashMap<(NaiveDate, String), f64>> {
    let calendar: Vec<NaiveDate> = SqliteStorage::open(db)?.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let at: HashMap<NaiveDate, usize> = calendar.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let mut need: BTreeMap<String, Vec<(NaiveDate, usize, usize)>> = BTreeMap::new();
    for w in days.windows(2) {
        let (a, b) = (at[&w[0].date] + 1, at[&w[1].date] + 1);
        for i in &w[0].items {
            need.entry(i.sid.clone()).or_default().push((w[0].date, a, b));
        }
    }
    let list: Vec<(String, Vec<(NaiveDate, usize, usize)>)> = need.into_iter().collect();
    let got = par(THREADS, &list, || Ok(SqliteStorage::open(db)?), |store, (id, spans)| {
        let adj = stock::adjust(&calendar, &StockInputs::load(store, id)?);
        Ok(spans
            .iter()
            .filter_map(|&(d, a, b)| {
                let (buy, sell) = (adj.adj_open.get(a).copied().flatten()?, adj.adj_open.get(b).copied().flatten()?);
                (buy > 0.0 && !adj.discontinuity[a + 1..=b].iter().any(|x| *x)).then(|| ((d, id.clone()), sell / buy - 1.0))
            })
            .collect::<Vec<_>>())
    })?;
    Ok(got.into_iter().flatten().collect())
}

fn exam(db: &Path, input: &str, out: &str, keep: usize) -> Result<()> {
    ensure!(!Path::new(out).exists(), "{out} 已經存在：只跑一次");
    let body = std::fs::read_to_string(input).with_context(|| format!("讀不到 {input}"))?;
    let mut lines = body.lines();
    let head: Vec<&str> = lines.next().context("空的檔")?.split(',').collect();
    let col = |n: &str| head.iter().position(|h| *h == n).with_context(|| format!("沒有 {n} 這一欄"));
    let (date, sid, new, ret) = (col("date")?, col("sid")?, col("new")?, col("ret")?);
    let mut rows = Vec::new();
    for l in lines {
        let c: Vec<&str> = l.split(',').collect();
        let r: f64 = c[ret].parse()?;
        rows.push((c[date].parse()?, Item { sid: c[sid].to_string(), score: c[new].parse()?, up: r.is_finite().then_some(r > 0.0) }));
    }
    let days = days_of(rows.into_iter());
    println!("{} 個日子（{}～{}）", days.len(), days[0].date, days[days.len() - 1].date);
    let week = weekly(db, &days)?;
    println!("一週的漲跌算得出來的 {} 筆", week.len());

    // 兩邊各算一次
    let mut kept_edge: [Vec<(NaiveDate, f64)>; 2] = Default::default(); // 條件 1：續看的比全部好多少（不看好：少多少）
    let mut hit_gain: [Vec<(NaiveDate, f64)>; 2] = Default::default(); // 條件 2：緩衝的命中率 − 現在的（不看好：反過來）
    let mut net_gain: [Vec<(NaiveDate, f64)>; 2] = Default::default(); // 條件 3：扣掉成本以後，緩衝 − 現在（每週）
    let mut net_now: [Vec<(NaiveDate, f64)>; 2] = Default::default();
    let mut net_new: [Vec<(NaiveDate, f64)>; 2] = Default::default();
    let mut hits: [[Vec<(NaiveDate, f64)>; 3]; 2] = Default::default(); // 全部、現在、緩衝的上漲比例
    let mut kept_up: [Vec<(NaiveDate, f64)>; 2] = Default::default();
    let mut swaps = [[0usize; 2]; 2]; // 換股次數：現在、緩衝
    let mut size = [0usize; 2];
    for (k, good) in [true, false].into_iter().enumerate() {
        let sign = if good { 1.0 } else { -1.0 };
        let (mut list, mut now, mut new): (_, Vec<&str>, Vec<&str>) = (Held::new(), Vec::new(), Vec::new());
        for (t, day) in days.iter().enumerate() {
            let order = day.order(good);
            list = turn_within(&list, &order, day.date, keep);
            size[k] += list.len();
            let (before_now, before_new) = (std::mem::take(&mut now), std::mem::take(&mut new));
            now = follow(&before_now, &order, N);
            new = follow(&before_new, &order, keep);
            assert_eq!(now.iter().copied().collect::<HashSet<_>>(), order[..N].iter().copied().collect::<HashSet<_>>(), "現在的就是前 10 名");
            assert!(new.iter().all(|s| list.contains_key(*s)), "手上的一定在名單上");
            let (a, b) = if t == 0 { (0, 0) } else { (moved(&before_now, &now), moved(&before_new, &new)) };
            swaps[k][0] += a;
            swaps[k][1] += b;
            let set = |v: &[&str]| -> Option<f64> { day.up(&v.iter().copied().collect()) };
            let everyone: HashSet<&str> = order.iter().copied().collect();
            if let (Some(all), Some(x), Some(y)) = (day.up(&everyone), set(&now), set(&new)) {
                hits[k][0].push((day.date, all));
                hits[k][1].push((day.date, x));
                hits[k][2].push((day.date, y));
                hit_gain[k].push((day.date, sign * (y - x)));
                let still: HashSet<&str> = list.keys().map(String::as_str).filter(|s| !order[..N].contains(s)).collect();
                if let Some(u) = day.up(&still) {
                    kept_up[k].push((day.date, u));
                    kept_edge[k].push((day.date, sign * (u - all)));
                }
            }
            // 這一次換股到下一次換股
            let avg = |ids: &mut dyn Iterator<Item = &str>| -> Option<f64> {
                let v: Vec<f64> = ids.filter_map(|s| week.get(&(day.date, s.to_string())).copied()).collect();
                (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
            };
            if t > 0
                && let (Some(all), Some(x), Some(y)) =
                    (avg(&mut order.iter().copied()), avg(&mut now.iter().copied()), avg(&mut new.iter().copied()))
            {
                let (nx, ny) = (sign * (x - all) - COST * a as f64 / N as f64, sign * (y - all) - COST * b as f64 / N as f64);
                net_now[k].push((day.date, nx));
                net_new[k].push((day.date, ny));
                net_gain[k].push((day.date, ny - nx));
            }
        }
    }
    let edge = both(&kept_edge[0], &kept_edge[1]);
    let hit = both(&hit_gain[0], &hit_gain[1]);
    let net = both(&net_gain[0], &net_gain[1]);
    let share = |k: usize| swaps[k][1] as f64 / swaps[k][0] as f64;
    let ratio = (swaps[0][1] + swaps[1][1]) as f64 / (swaps[0][0] + swaps[1][0]) as f64;
    let gate = [
        t_stat(&quarters(&edge)) >= 2.0 && mean(&kept_edge[0]) > 0.0 && mean(&kept_edge[1]) > 0.0 && mean(&recent(&edge)) > 0.0,
        mean(&hit) >= -0.007 && mean(&hit_gain[0]) >= -0.015 && mean(&hit_gain[1]) >= -0.015 && mean(&recent(&hit)) >= -0.010,
        mean(&net) > 0.0 && mean(&recent(&net)) > 0.0,
        ratio <= 0.6,
    ];
    let side = |k: usize| {
        json!({
            "all_up": text(&hits[k][0]), "now_up": text(&hits[k][1]), "buffer_up": text(&hits[k][2]), "kept_up": text(&kept_up[k]),
            "kept_edge": text(&kept_edge[k]), "hit_gain": text(&hit_gain[k]),
            "net_week_now": text(&net_now[k]), "net_week_buffer": text(&net_new[k]), "net_week_gain": text(&net_gain[k]),
            "swaps_now": swaps[k][0], "swaps_buffer": swaps[k][1], "swap_ratio": share(k), "list_size": size[k] as f64 / days.len() as f64,
        })
    };
    let v = json!({
        "days": days.len(), "from": days[0].date.to_string(), "to": days[days.len() - 1].date.to_string(), "keep": keep, "cost": COST,
        "good": side(0), "bad": side(1),
        "both": {"kept_edge": text(&edge), "hit_gain": text(&hit), "net_week_gain": text(&net), "swap_ratio": ratio},
        "passed": gate, "all_passed": gate.iter().all(|g| *g),
    });
    std::fs::write(out, serde_json::to_string_pretty(&v)?)?;
    let pc = |x: &Value| format!("{:+.2}", x.as_f64().unwrap_or(f64::NAN) * 100.0);
    for (k, name) in ["good", "bad"].iter().zip(["看好", "不看好"]) {
        let s = &v[*k];
        println!("{name}：上漲比例 全部 {}、現在 {}、緩衝 {}、續看 {}（2021 年起 {}、{}、{}、{}）", pc(&s["all_up"]["all"]), pc(&s["now_up"]["all"]), pc(&s["buffer_up"]["all"]), pc(&s["kept_up"]["all"]),
            pc(&s["all_up"]["since_2021"]), pc(&s["now_up"]["since_2021"]), pc(&s["buffer_up"]["since_2021"]), pc(&s["kept_up"]["since_2021"]));
        println!("  續看比全部好 {}（t {:.2}；2021 年起 {}）、命中率變化 {}（2021 年起 {}）", pc(&s["kept_edge"]["all"]), s["kept_edge"]["t"].as_f64().unwrap_or(f64::NAN), pc(&s["kept_edge"]["since_2021"]), pc(&s["hit_gain"]["all"]), pc(&s["hit_gain"]["since_2021"]));
        println!("  扣掉成本每週比全部多：現在 {}、緩衝 {}（2021 年起 {}、{}）；換股 {} → {} 次；名單平均 {:.1} 檔", pc(&s["net_week_now"]["all"]), pc(&s["net_week_buffer"]["all"]),
            pc(&s["net_week_now"]["since_2021"]), pc(&s["net_week_buffer"]["since_2021"]), s["swaps_now"], s["swaps_buffer"], s["list_size"].as_f64().unwrap_or(f64::NAN));
    }
    println!("兩邊平均：續看 {}（t {:.2}）、命中率 {}、每週扣掉成本 {}（t {:.2}；2021 年起 {}）、換股次數是現在的 {:.0}%", pc(&v["both"]["kept_edge"]["all"]), v["both"]["kept_edge"]["t"].as_f64().unwrap_or(f64::NAN),
        pc(&v["both"]["hit_gain"]["all"]), pc(&v["both"]["net_week_gain"]["all"]), v["both"]["net_week_gain"]["t"].as_f64().unwrap_or(f64::NAN), pc(&v["both"]["net_week_gain"]["since_2021"]), ratio * 100.0);
    println!("四個條件：{gate:?} → {}", if gate.iter().all(|g| *g) { "全部通過" } else { "沒有通過" });
    Ok(())
}

/// 每個交易日都排一次，只看名字
fn daily(db: &Path, from: NaiveDate, out: &str) -> Result<()> {
    let model = Model::load(&db.with_file_name(MODEL_FILE))?;
    ensure!(model.head.from <= from, "這個模型是 {} 起用的，不能排更早的日子", model.head.from);
    let calendar: Vec<NaiveDate> = SqliteStorage::open(db)?.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).filter(|d| *d >= from).collect();
    let got = par(THREADS, &calendar, || shape::open(db), |con, day| {
        let mut data = data::one_day(db, 1, Some(*day), &LAST_KNOWN, &mut PanelCheck::default())?;
        model.look_back(&mut data);
        // 照以前的名單範圍（選股範圍約 100 檔；分數和候選池比）
        let scores = model.scores(&data, &data.hot_rows());
        let mut v = Vec::new();
        for (r, s) in data.rows.iter().filter(|r| r.hot()).zip(scores).filter(|(r, _)| r.panel) {
            let sid = data.sids[r.sid as usize].clone();
            if shape::stock_frame(con, &sid, Some(*day))?.is_some_and(|f| f.dates.last() == Some(day)) {
                v.push((*day, Item { sid, score: s, up: None }));
            }
        }
        Ok(v)
    })?;
    let days = days_of(got.into_iter().flatten());
    let mut csv = String::from("date,sid,score\n");
    for d in &days {
        for i in &d.items {
            csv.push_str(&format!("{},{},{}\n", d.date, i.sid, i.score));
        }
    }
    std::fs::write(out, csv)?;
    println!("{} 個交易日（{}～{}）", days.len(), days[0].date, days[days.len() - 1].date);
    let (mut a, mut b) = (0, 0);
    for (good, name) in [(true, "看好"), (false, "不看好")] {
        let (mut list, mut now, mut new): (_, Vec<&str>, Vec<&str>) = (Held::new(), Vec::new(), Vec::new());
        let (mut x, mut y, mut still, mut most) = (0, 0, 0, 0);
        for (t, day) in days.iter().enumerate() {
            let order = day.order(good);
            list = turn(&list, &order, day.date);
            let extra = list.len() - N;
            (still, most) = (still + extra, most.max(extra));
            let (p, q) = (follow(&now, &order, N), follow(&new, &order, KEEP));
            if t > 0 {
                (x, y) = (x + moved(&now, &p), y + moved(&new, &q));
            }
            (now, new) = (p, q);
        }
        let weeks = (days.len() - 1) as f64 / 5.0;
        println!("{name}：每天跟著前 10 名換，一週 {:.1} 檔；掉出前 {KEEP} 名才換，一週 {:.1} 檔（{:.0}%）；續看平均 {:.1} 檔、最多 {most} 檔", x as f64 / weeks, y as f64 / weeks,
            100.0 * f64::from(y as u32) / f64::from(x as u32), f64::from(still as u32) / days.len() as f64);
        (a, b) = (a + x, b + y);
    }
    println!("兩邊合計是現在的 {:.0}%（條件 4：最多 60%）", 100.0 * f64::from(b as u32) / f64::from(a as u32));
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let db = flag("--db").unwrap_or_else(|| "data/fincial.db".into());
    match args.first().map(String::as_str) {
        Some("exam") => exam(
            Path::new(&db),
            &flag("--items").unwrap_or_else(|| "data/stock_rank_trees_items.csv".into()),
            &flag("--out").unwrap_or_else(|| "data/stock_list_buffer.json".into()),
            flag("--keep").map_or(Ok(KEEP), |k| k.parse())?,
        ),
        Some("daily") => daily(
            Path::new(&db),
            flag("--from").unwrap_or_else(|| "2026-07-01".into()).parse()?,
            &flag("--out").unwrap_or_else(|| "data/stock_rank_daily.csv".into()),
        ),
        _ => bail!("用法：stock_list_buffer exam｜daily"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn averages_by_quarter_and_both_sides() {
        let d = |m: u32| NaiveDate::from_ymd_opt(2026, m, 1).unwrap();
        assert_eq!(quarters(&[(d(1), 1.0), (d(3), 3.0), (d(4), 5.0)]), vec![2.0, 5.0]);
        assert_eq!(both(&[(d(1), 1.0), (d(2), 4.0)], &[(d(1), 3.0)]), vec![(d(1), 2.0), (d(2), 4.0)]);
    }
}

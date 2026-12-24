//! 個股燈號改成照核心 AI 的排名：說的和實際的對不對得上（docs/preregistration/stock_light_rank.md，2026-12-22 看結果之前寫好）。
//!
//! 讀核心 AI 正式檢驗留下的每一筆（`stock_rank_ai_core final` 或 `stock_rank_trees final` 寫的 items.csv：
//! 日子、股票、新的分數、線圖比對的原始比例、20 天後的漲跌），逐年往前算對照表和燈號，結果寫進 `data/stock_light_rank.json`（只跑一次）。
//!
//! 用法：cargo run --release -p fincial-cli --example stock_light_rank -- <items.csv> [--db data/fincial.db --days 30] [--out 輸出.json]
//!
//! `--days 30`：答案換成 30 個交易日後（從資料庫的日 K 算），寫進 `data/stock_light_rank_30.json`。
//!
//! `--no-worse`：範圍改大時用（docs/preregistration/stock_range_300.md 的 C3）：第 4 條換成「原本就有燈號的股票不能明顯變差，誤差比現在小的把握 ≥ 20%」，
//! 這時 items.csv 的 old 是現在的名次由最後面數來的位置（愈大愈看好）。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, Days, NaiveDate};
use fincial_app::shape;
use fincial_app::stockdir_ai::{Iso, boot_p};
use fincial_app::stockrank::live::{GROUPS_OF_DAY, Places};
use fincial_app::stockturn::probs::stock_light;
use serde_json::{Value, json};

const YEARS: std::ops::RangeInclusive<i32> = 2018..=2026;
const RECENT: i32 = 2021;
const SEED: u64 = 20_261_222;
/// 20、30 個交易日後的結果，年初以前就知道的：保守一點用 35、50 個日曆日（中間可能有連假）
const fn known_days(h: usize) -> u64 {
    if h <= 20 { 35 } else { 50 }
}

struct Item {
    /// 那天排第幾（0 最前面、1 最後面，取每檔的中間）
    place: f64,
    raw: f64,
    up: f64,
    /// 是不是看好、不看好的 10 檔
    top: bool,
    bottom: bool,
}

struct Day {
    date: NaiveDate,
    mean: f64,
    items: Vec<Item>,
}

/// 每檔每天 `h` 個交易日後有沒有比那天高（還原除權息的收盤價；還不知道的沒有）
fn outcomes(db: &Path, h: usize, from: &str, ids: &[String]) -> Result<HashMap<(NaiveDate, String), f64>> {
    let con = shape::open(db)?;
    let mut out = HashMap::new();
    for id in ids {
        let Some(f) = shape::frame_from(&con, id, from, None, 1)? else { continue };
        for k in 0..f.close.len().saturating_sub(h) {
            out.insert((f.dates[k], id.clone()), f64::from(u8::from(f.close[k + h] > f.close[k])));
        }
    }
    Ok(out)
}

fn read(path: &str, longer: Option<(&Path, usize)>) -> Result<Vec<Day>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("讀不到 {path}"))?;
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().context("空的檔")?.split(',').collect();
    let col = |n: &str| head.iter().position(|h| *h == n).with_context(|| format!("沒有 {n} 這一欄"));
    let (date, sid, new, old, ret) = (col("date")?, col("sid")?, col("new")?, col("old")?, col("ret")?);
    let mut days: BTreeMap<NaiveDate, Vec<(f64, String, f64, f64)>> = BTreeMap::new();
    let rows: Vec<Vec<&str>> = lines.map(|l| l.split(',').collect()).collect();
    let other = match longer {
        Some((db, h)) => {
            let mut ids: Vec<String> = rows.iter().map(|c| c[sid].to_string()).collect();
            ids.sort();
            ids.dedup();
            Some(outcomes(db, h, rows[0][date], &ids)?)
        }
        None => None,
    };
    let mut same = (0usize, 0usize);
    for c in rows {
        let (day, r): (NaiveDate, f64) = (c[date].parse()?, c[ret].parse()?);
        let up = match &other {
            Some(o) => o.get(&(day, c[sid].to_string())).copied(),
            None => r.is_finite().then(|| f64::from(u8::from(r > 0.0))),
        };
        if let Some(up) = up {
            same = (same.0 + usize::from(up == f64::from(u8::from(r > 0.0))), same.1 + 1);
            days.entry(day).or_default().push((c[new].parse()?, c[sid].to_string(), c[old].parse()?, up));
        }
    }
    if other.is_some() {
        println!("和 20 個交易日後的漲跌同一邊的 {:.0}%", same.0 as f64 / same.1 as f64 * 100.0);
    }
    Ok(days
        .into_iter()
        .map(|(date, mut v)| {
            // 和名單一樣的排法：分數高的在前，一樣高照代號
            v.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            let n = v.len();
            let mean = v.iter().map(|x| x.3).sum::<f64>() / n as f64;
            let items = v.into_iter().enumerate().map(|(i, x)| Item { place: (i as f64 + 0.5) / n as f64, raw: x.2, up: x.3, top: i < 10, bottom: i + 10 >= n }).collect();
            Day { date, mean, items }
        })
        .collect())
}

/// 紅色系 1、灰 0、綠色系 −1
fn side(light: &str) -> i32 {
    match light {
        "深紅" | "紅" | "淺紅" => 1,
        "灰" => 0,
        _ => -1,
    }
}

/// 整季平均
fn quarters(v: &[(NaiveDate, f64, f64)]) -> Vec<f64> {
    let mut m: BTreeMap<(i32, u32), (f64, f64)> = BTreeMap::new();
    for (d, s, n) in v {
        let e = m.entry((d.year(), d.month0() / 3)).or_default();
        *e = (e.0 + s, e.1 + n);
    }
    m.into_values().filter(|x| x.1 > 0.0).map(|(s, n)| s / n).collect()
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let input = args.first().context("用法：stock_light_rank <items.csv> [--db … --days 30] [--out 輸出.json]")?;
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let h: usize = flag("--days").map_or(Ok(20), |v| v.parse())?;
    ensure!(h == 20 || h == 30, "只檢驗 20、30 個交易日");
    let db = flag("--db").unwrap_or_else(|| "data/fincial.db".into());
    let no_worse = args.iter().any(|a| a == "--no-worse");
    let out = flag("--out").unwrap_or_else(|| if h == 20 { "data/stock_light_rank.json".into() } else { format!("data/stock_light_rank_{h}.json") });
    ensure!(!Path::new(&out).exists(), "{out} 已經存在：只跑一次");
    let days = read(input, (h != 20).then_some((Path::new(&db), h)))?;
    println!("{} 天、{} 筆（{}～{}）", days.len(), days.iter().map(|d| d.items.len()).sum::<usize>(), days[0].date, days[days.len() - 1].date);

    // 每一年的對照表只用以前就知道結果的
    let learn = |before: Option<NaiveDate>| {
        let part: Vec<&Day> = days.iter().filter(|d| before.is_none_or(|b| d.date + Days::new(known_days(h)) < b)).collect();
        let places = Places::fit(part.iter().map(|d| (d.mean, d.items.iter().map(|i| (i.place, i.up)).collect::<Vec<_>>())));
        let (raw, up): (Vec<f64>, Vec<f64>) = part.iter().flat_map(|d| d.items.iter().filter(|i| i.raw.is_finite()).map(|i| (i.raw, i.up))).unzip();
        (places, Iso::fit(&raw, &up))
    };

    // 每個色系：（天, 實際和同一天平均的差的總和, 檔數）、說的差的總和
    let mut real: [Vec<(NaiveDate, f64, f64)>; 3] = Default::default();
    let mut said = [0.0; 3];
    let mut better: Vec<(NaiveDate, f64, f64)> = Vec::new();
    let mut lists = [[0usize; 2]; 2];
    let mut counts: BTreeMap<&str, (usize, f64, f64, f64)> = BTreeMap::new();
    for year in YEARS {
        let (places, chart) = learn(Some(NaiveDate::from_ymd_opt(year, 1, 1).context("年初")?));
        for d in days.iter().filter(|d| d.date.year() == year) {
            // 條件 4 只比兩邊都有機會的股票；沒有線圖比例的（上市太短）現在本來就沒有燈號
            let old: Vec<Option<f64>> = d.items.iter().map(|i| i.raw.is_finite().then(|| chart.predict(i.raw))).collect();
            let both = old.iter().flatten().count() as f64;
            let old_mean = old.iter().flatten().sum::<f64>() / both;
            let mut one = [(0.0, 0.0); 3];
            let mut win = 0.0;
            for (i, o) in d.items.iter().zip(&old) {
                let p = places.chance(i.place);
                let light = stock_light(Some(p), Some(places.usual)).context("燈號")?;
                let k = (side(light) + 1) as usize;
                let z = i.up - d.mean;
                one[k] = (one[k].0 + z, one[k].1 + 1.0);
                said[k] += p - places.usual;
                if let Some(o) = o {
                    win += (z - (o - old_mean)).powi(2) - (z - (p - places.usual)).powi(2);
                }
                for (list, on, want) in [(0, i.top, 1), (1, i.bottom, -1)] {
                    if on {
                        lists[list][0] += 1;
                        lists[list][1] += usize::from(side(light) == want);
                    }
                }
                let c = counts.entry(light).or_default();
                *c = (c.0 + 1, c.1 + p, c.2 + i.up, c.3 + d.mean);
            }
            for k in 0..3 {
                real[k].push((d.date, one[k].0, one[k].1));
            }
            better.push((d.date, win / both, 1.0));
        }
    }
    let sum = |v: &[(NaiveDate, f64, f64)]| v.iter().fold((0.0, 0.0), |a, x| (a.0 + x.1, a.1 + x.2));
    let recent = |v: &[(NaiveDate, f64, f64)]| v.iter().filter(|x| x.0.year() >= RECENT).copied().collect::<Vec<_>>();
    let sure = |v: &[(NaiveDate, f64, f64)], sign: f64| boot_p(&quarters(v).iter().map(|x| x * sign).collect::<Vec<_>>(), 5000, SEED);
    let names = ["綠色系", "灰", "紅色系"];
    let mut table = Vec::new();
    for k in [2, 1, 0] {
        let ((s, n), (rs, rn)) = (sum(&real[k]), sum(&recent(&real[k])));
        let sign = if k == 0 { -1.0 } else { 1.0 };
        let row = json!({"色系": names[k], "檔次": n, "實際差": s / n, "說的差": said[k] / n, "把握": sure(&real[k], sign),
            "2021 起實際差": rs / rn, "2021 起把握": sure(&recent(&real[k]), sign)});
        println!("{}：{n:.0} 次，實際比同一天全部股票 {:+.1} 點（說的 {:+.1}）、把握 {:.1}%；{RECENT} 起 {:+.1} 點、把握 {:.1}%",
            names[k], s / n * 100.0, said[k] / n * 100.0, row["把握"].as_f64().unwrap_or(0.0) * 100.0, rs / rn * 100.0, row["2021 起把握"].as_f64().unwrap_or(0.0) * 100.0);
        table.push(row);
    }
    for l in ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"] {
        if let Some((n, p, up, all)) = counts.get(l) {
            let n_ = *n as f64;
            println!("   {l}：{n} 次，說 {:.1}%、實際 {:.1}%（同一天全部 {:.1}%）", p / n_ * 100.0, up / n_ * 100.0, all / n_ * 100.0);
        }
    }
    let (b, days_n) = sum(&better);
    let win = boot_p(&quarters(&better), 5000, SEED);
    println!("和同一天其他股票比：誤差比現在的燈號小 {:+.5}（{days_n:.0} 天），把握 {:.1}%", b / days_n, win * 100.0);
    let share = |k: usize| lists[k][1] as f64 / lists[k][0] as f64;
    println!("看好的 10 檔是紅色系：{:.1}%；不看好的 10 檔是綠色系：{:.1}%", share(0) * 100.0, share(1) * 100.0);

    let f = |v: &Value, k: &str| v[k].as_f64().unwrap_or(f64::NAN);
    let (red, gray, green) = (&table[0], &table[1], &table[2]);
    let pass = [
        ("1 紅色系比同一天高、綠色系比較低，把握各 ≥ 95%", f(red, "實際差") > 0.0 && f(green, "實際差") < 0.0 && f(red, "把握") >= 0.95 && f(green, "把握") >= 0.95),
        ("2 2021 年以後也成立，把握各 ≥ 80%", f(red, "2021 起實際差") > 0.0 && f(green, "2021 起實際差") < 0.0 && f(red, "2021 起把握") >= 0.8 && f(green, "2021 起把握") >= 0.8),
        ("3 說的和實際的差 ≤ 2.5 點", [red, gray, green].iter().all(|r| (f(r, "實際差") - f(r, "說的差")).abs() <= 0.025)),
        if no_worse { ("4 原本就有燈號的股票沒有明顯變差，把握 ≥ 20%", win >= 0.2) } else { ("4 比現在的燈號準，把握 ≥ 95%", b > 0.0 && win >= 0.95) },
        ("5 看好 ≥ 90% 紅色系、不看好 ≥ 90% 綠色系", share(0) >= 0.9 && share(1) >= 0.9),
    ];
    for (t, ok) in &pass {
        println!("{} {t}", if *ok { "✅" } else { "❌" });
    }
    // 第 5 條是名單和燈號的，30 天的機會不看
    let pass = &pass[..if h == 20 { 5 } else { 4 }];
    let ok = pass.iter().all(|p| p.1);
    println!("{}", if ok { "全部通過" } else { "沒有通過" });

    // 上線用的對照表：用全部已經知道結果的日子
    let (places, _) = learn(None);
    println!("上線用：平常 {:.4}；20 組和平常的差（最前面到最後面）：{:?}", places.usual, places.diff.map(|d| (d * 1e4).round() / 1e4));
    let lights: Vec<&str> = (0..GROUPS_OF_DAY).filter_map(|g| stock_light(Some(places.chance((g as f64 + 0.5) / GROUPS_OF_DAY as f64)), Some(places.usual))).collect();
    println!("   燈號：{lights:?}");
    let v = json!({"rule": if no_worse { "docs/preregistration/stock_range_300.md" } else { "docs/preregistration/stock_light_rank.md" }, "幾個交易日後": h, "items": input.rsplit('/').next(), "天數": days_n, "色系": table, "誤差小了": b / days_n, "誤差的把握": win,
        "看好是紅色系": share(0), "不看好是綠色系": share(1), "條件": pass.iter().map(|(t, ok)| json!({"條件": t, "通過": ok})).collect::<Vec<_>>(), "通過": ok,
        "上線用": {"平常": places.usual, "差": places.diff}});
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    Ok(())
}

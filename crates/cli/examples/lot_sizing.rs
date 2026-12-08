//! 照燈號決定張數的回測（docs/preregistration/lot_sizing.md）。
//!
//! - `parity`：和 Python 的回測（`ml/turning_points.py` 的 `walk_forward`、`backtest`）對數字。
//!   只用和燈號無關的部位（一直持有 0050、一直持有 00632R、固定半倉、照月份單雙號），不看任何燈號策略的成績。
//!
//! - `run`：照事先設定跑一次（結果寫 `data/lot_sizing.json`；檔案已經存在就不跑）。
//!
//! - `detail`：看過結果後的描述（僅供參考，不影響結論）：各燈號之後 5 天 0050 的漲跌、例子版本最大虧損的那一段、
//!   和權證的打平條件（時間價值用 Black–Scholes 估計，沒有權證歷史價格可以驗證）。
//!
//! - `lights`：燈號只講未來時的兩種畫法（2026-12-08 使用者要求燈號只表示未來的機會）：各顏色出現的比例、之後 5 天 0050 漲的比例（描述，僅供參考）。
//!
//! 用法：cargo run --release -p fincial-cli --example lot_sizing -- parity|run|detail|lights

use std::collections::HashMap;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate};
use fincial_core::decimal;
use fincial_features::backtest::{self, Metrics};
use fincial_features::next5;
use fincial_storage::{SqliteStorage, StockStorage, Storage};

/// 含息、含分割與減資調整的日報酬，對齊交易日曆；也回傳第一個有報酬的日子。
fn returns(store: &SqliteStorage, id: &str, calendar: &[NaiveDate]) -> Result<(Vec<f64>, NaiveDate)> {
    let closes: Vec<(NaiveDate, f64)> =
        store.daily_bars(id, None, None)?.iter().map(|b| (b.date, decimal::to_f64(b.close))).filter(|(_, c)| *c > 0.0).collect();
    let mut factors: HashMap<NaiveDate, f64> = HashMap::new();
    let events = store
        .dividend_events(id)?
        .into_iter()
        .map(|e| (e.date, e.before_price, e.reference_price))
        .chain(store.corporate_actions(id)?.into_iter().map(|e| (e.date, e.before_price, e.reference_price)));
    for (date, before, reference) in events {
        let (b, r) = (decimal::to_f64(before), decimal::to_f64(reference));
        if b > 0.0 && r > 0.0 {
            *factors.entry(date).or_insert(1.0) *= r / b;
        }
    }
    let r = backtest::adjusted_returns(&closes, &factors);
    let first = r.first().map(|x| x.0).context("沒有報酬")?;
    Ok((backtest::align(&r, calendar), first))
}

fn d(s: &str) -> NaiveDate {
    s.parse().expect("日期")
}

const PERIODS: [(&str, &str, &str); 2] = [("2012–2022", "2012-01-01", "2022-12-31"), ("2023 起", "2023-01-01", "2100-01-01")];

fn show(name: &str, m: &Metrics) {
    println!(
        "  {name:<14} 年化 {:+.4}  最大回撤 {:+.4}  Calmar {}  平均淨部位 {:.4}  每年切換 {:.2}  擇時可行機率 {:.3}",
        m.ann,
        m.mdd,
        m.calmar.map_or("—".into(), |c| format!("{c:.4}")),
        m.expo,
        m.switches,
        m.feasibility
    );
}

fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db)?;
    let inp = fincial_app::next5::inputs(&store)?;
    let cal = &inp.dates;
    let (r50, _) = returns(&store, "0050", cal)?;
    let (r632_raw, first632) = returns(&store, "00632R", cal)?;
    let r632 = backtest::inverse_with_history(&r632_raw, &r50, cal, first632);
    match mode.as_str() {
        "parity" => parity(&inp, &r50, &r632),
        "run" => run(&inp, &r50, &r632),
        "detail" => detail(&inp, &r50, &r632),
        "lights" => lights(&inp, &r50),
        _ => anyhow::bail!("用法：lot_sizing parity|run|detail|lights"),
    }
}

fn parity(inp: &next5::Inputs, r50: &[f64], r632: &[f64]) -> Result<()> {
    let cal = &inp.dates;
    let wf = next5::walk_forward(inp, 2012);
    println!("逐年重新訓練的 5 天機會：{} 天有數字（第一天 {}）", wf.iter().flatten().count(),
             cal[wf.iter().position(Option::is_some).context("沒有數字")?]);
    for (name, lo, hi) in PERIODS {
        let v: Vec<(f64, f64)> = (0..cal.len()).filter(|&i| cal[i] >= d(lo) && cal[i] <= d(hi)).filter_map(|i| wf[i]).collect();
        let n = v.len() as f64;
        println!("  {name}：{} 天，P(漲) 平均 {:.6}、P(跌) 平均 {:.6}", v.len(), v.iter().map(|x| x.0).sum::<f64>() / n, v.iter().map(|x| x.1).sum::<f64>() / n);
    }
    for day in ["2012-01-03", "2016-06-01", "2020-03-19", "2024-08-05", "2026-11-30"] {
        if let Some(i) = cal.iter().position(|c| *c == d(day)) {
            println!("  {day}：{:?}", wf[i].map(|(u, dn)| (format!("{u:.6}"), format!("{dn:.6}"))));
        }
    }
    // 和燈號無關的部位
    let n = cal.len();
    let rules: Vec<(&str, Vec<f64>)> = vec![
        ("一直持有 0050", vec![1.0; n]),
        ("一直持有 00632R", vec![-1.0; n]),
        ("固定半倉", vec![0.5; n]),
        ("單月 0050／雙月 −0.2", cal.iter().map(|c| if c.month() % 2 == 1 { 1.0 } else { -0.2 }).collect()),
    ];
    for (name, lo, hi) in PERIODS {
        println!("{name}");
        for (rule, pos) in &rules {
            let net = backtest::net_returns(pos, r50, r632);
            show(rule, &backtest::metrics(cal, pos, &net, r50, d(lo), d(hi), 7));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------- 照事先設定跑一次

const OUT: &str = "data/lot_sizing.json";
const NAMES: [&str; 7] = ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
/// 張數的選項（以最多可以買的金額為 1）：多 10、5、2 張、0、空 2、5、10 張
const LADDER: [f64; 7] = [1.0, 0.5, 0.2, 0.0, -0.2, -0.5, -1.0];
const GRAY: usize = 3;
const FIRST_SIZING_YEAR: i32 = 2014; // 2014 年的張數用 2012–2013 選，只用來決定 2014 年最後一天收盤後的部位
const MAIN_B: (&str, &str) = ("2015-01-01", "2022-12-31");
const MAIN_A: (&str, &str) = ("2012-01-01", "2022-12-31");
const HOLD: (&str, &str) = ("2023-01-01", "2100-01-01");

/// e = P(漲) − P(跌) → 燈號（0 = 深紅 … 6 = 深綠）。
fn level(e: f64) -> usize {
    if e >= 0.25 {
        0
    } else if e >= 0.15 {
        1
    } else if e >= 0.05 {
        2
    } else if e > -0.05 {
        3
    } else if e > -0.15 {
        4
    } else if e > -0.25 {
        5
    } else {
        6
    }
}

/// 越紅張數不能比較少：選項的索引不遞減（LADDER 由大到小），共 C(13, 7) = 1,716 組。
fn candidates() -> Vec<[usize; 7]> {
    let mut out = Vec::new();
    let mut cur = [0usize; 7];
    fn go(k: usize, lo: usize, cur: &mut [usize; 7], out: &mut Vec<[usize; 7]>) {
        if k == 7 {
            out.push(*cur);
            return;
        }
        for v in lo..7 {
            cur[k] = v;
            go(k + 1, v, cur, out);
        }
    }
    go(0, 0, &mut cur, &mut out);
    out
}

/// 沒出現過的燈號：張數和往灰燈方向、最近一個出現過的燈號相同；都沒出現過就是 0。
fn effective(c: &[usize; 7], seen: &[bool; 7]) -> [f64; 7] {
    let mut out = [0.0; 7];
    for (k, o) in out.iter_mut().enumerate() {
        let path: Vec<usize> = if k <= GRAY { (k..=GRAY).collect() } else { (GRAY..=k).rev().collect() };
        *o = path.iter().find(|&&j| seen[j]).map_or(0.0, |&j| LADDER[c[j]]);
    }
    out
}

fn positions(levels: &[Option<usize>], sizes: impl Fn(usize, usize) -> [f64; 7]) -> Vec<f64> {
    levels.iter().enumerate().map(|(i, l)| l.map_or(0.0, |l| sizes(i, l)[l])).collect()
}

fn range(cal: &[NaiveDate], lo: &str, hi: &str) -> std::ops::Range<usize> {
    cal.partition_point(|c| *c < d(lo))..cal.partition_point(|c| *c <= d(hi))
}

fn years_up(cal: &[NaiveDate], net: &[f64], r: std::ops::Range<usize>) -> (usize, usize) {
    let mut by: Vec<(i32, f64)> = Vec::new();
    for i in r {
        match by.last_mut() {
            Some(y) if y.0 == cal[i].year() => y.1 *= 1.0 + net[i],
            _ => by.push((cal[i].year(), 1.0 + net[i])),
        }
    }
    (by.iter().filter(|y| y.1 > 1.0).count(), by.len())
}

fn judge(main: &Metrics, bh_main: &Metrics, hold: &Metrics, bh_hold: &Metrics) -> (bool, Vec<String>) {
    let c1 = main.calmar.unwrap_or(f64::NEG_INFINITY) > bh_main.calmar.unwrap_or(f64::INFINITY);
    let c2 = main.feasibility >= 0.6;
    let c3 = hold.mdd >= bh_hold.mdd;
    let c4 = hold.feasibility >= 0.5;
    let mark = |b: bool| if b { "過" } else { "沒過" };
    (c1 && c2 && c3 && c4, vec![
        format!("1. 主要期 Calmar {:.3} vs 一直持有 {:.3}：{}", main.calmar.unwrap_or(f64::NAN), bh_main.calmar.unwrap_or(f64::NAN), mark(c1)),
        format!("2. 主要期擇時可行機率 {:.3}（要 ≥ 0.6）：{}", main.feasibility, mark(c2)),
        format!("3. 保留期最大回撤 {:.1}% vs 一直持有 {:.1}%：{}", hold.mdd * 100.0, bh_hold.mdd * 100.0, mark(c3)),
        format!("4. 保留期擇時可行機率 {:.3}（要 ≥ 0.5）：{}", hold.feasibility, mark(c4)),
    ])
}

fn run(inp: &next5::Inputs, r50: &[f64], r632: &[f64]) -> Result<()> {
    anyhow::ensure!(!std::path::Path::new(OUT).exists(), "{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/lot_sizing.md）");
    let cal = &inp.dates;
    let n = cal.len();
    let wf = next5::walk_forward(inp, 2012);
    // 燈號：沒有數字的日子沿用前一天
    let mut levels: Vec<Option<usize>> = Vec::with_capacity(n);
    let mut prev = None;
    for x in &wf {
        if let Some((u, dn)) = x {
            prev = Some(level(u - dn));
        }
        levels.push(prev);
    }
    let today = wf.iter().rposition(Option::is_some).context("沒有數字")?;
    let bh = vec![1.0; n];
    let net_bh = backtest::net_returns(&bh, r50, r632);
    let m = |pos: &[f64], net: &[f64], (lo, hi): (&str, &str), seed: u64| backtest::metrics(cal, pos, net, r50, d(lo), d(hi), seed);

    // A：使用者的例子
    let pos_a = positions(&levels, |_, _| LADDER);
    let net_a = backtest::net_returns(&pos_a, r50, r632);

    // B：每年用 2012 到去年底的資料選張數
    let cands = candidates();
    anyhow::ensure!(cands.len() == 1716, "組合數不對：{}", cands.len());
    let last_year = cal[n - 1].year();
    let mut chosen: Vec<(i32, [f64; 7], f64, [usize; 7])> = Vec::new();
    for year in FIRST_SIZING_YEAR..=last_year {
        let train = range(cal, "2012-01-01", &format!("{}-12-31", year - 1));
        let mut seen = [false; 7];
        let mut count = [0usize; 7];
        for l in levels[train.clone()].iter().flatten() {
            seen[*l] = true;
            count[*l] += 1;
        }
        let mut best: Option<([f64; 7], f64, f64)> = None;
        for c in &cands {
            let sizes = effective(c, &seen);
            let pos = positions(&levels, |_, _| sizes);
            let net = backtest::net_returns(&pos, r50, r632);
            let sh = backtest::sharpe(&net, train.clone());
            let avg = train.clone().map(|i| if i == 0 { pos[0] } else { pos[i - 1] }).sum::<f64>() / train.len() as f64;
            let better = match best {
                None => true,
                Some((_, bs, ba)) => sh > bs + 1e-9 || ((sh - bs).abs() <= 1e-9 && avg > ba + 1e-12),
            };
            if better {
                best = Some((sizes, sh, avg));
            }
        }
        let (sizes, sh, _) = best.expect("至少一組");
        chosen.push((year, sizes, sh, count));
    }
    let size_of = |i: usize| -> Option<[f64; 7]> { chosen.iter().find(|c| c.0 == cal[i].year()).map(|c| c.1) };
    let pos_b: Vec<f64> = levels.iter().enumerate().map(|(i, l)| match (l, size_of(i)) { (Some(l), Some(s)) => s[*l], _ => 0.0 }).collect();
    let net_b = backtest::net_returns(&pos_b, r50, r632);
    let long_only = |pos: &[f64]| -> Vec<f64> { pos.iter().map(|p| p.max(0.0)).collect() };
    let (pos_al, pos_bl) = (long_only(&pos_a), long_only(&pos_b));
    let (net_al, net_bl) = (backtest::net_returns(&pos_al, r50, r632), backtest::net_returns(&pos_bl, r50, r632));

    let bh_a = m(&bh, &net_bh, MAIN_A, 1);
    let bh_b = m(&bh, &net_bh, MAIN_B, 1);
    let bh_h = m(&bh, &net_bh, HOLD, 1);
    let a_main = m(&pos_a, &net_a, MAIN_A, 2);
    let a_hold = m(&pos_a, &net_a, HOLD, 3);
    let b_main = m(&pos_b, &net_b, MAIN_B, 4);
    let b_hold = m(&pos_b, &net_b, HOLD, 5);
    let (pass_a, why_a) = judge(&a_main, &bh_a, &a_hold, &bh_h);
    let (pass_b, why_b) = judge(&b_main, &bh_b, &b_hold, &bh_h);

    let counts = |r: std::ops::Range<usize>| -> Vec<usize> {
        (0..7).map(|k| levels[r.clone()].iter().filter(|l| **l == Some(k)).count()).collect()
    };
    let yr = |net: &[f64], (lo, hi): (&str, &str)| years_up(cal, net, range(cal, lo, hi));
    let block = |name: &str, pos: &[f64], net: &[f64], main: (&str, &str), seed: u64| {
        let mm = m(pos, net, main, seed);
        let mh = m(pos, net, HOLD, seed + 100);
        let (ym, yn) = yr(net, main);
        let (hm, hn) = yr(net, HOLD);
        serde_json::json!({"name": name, "main": mm, "hold": mh, "years_up_main": [ym, yn], "years_up_hold": [hm, hn]})
    };
    // 權證的打平條件（參考）
    let warrants = warrant_spreads().unwrap_or_else(|e| serde_json::json!({"error": format!("{e:#}")}));
    let edge = |pos: &[f64], (lo, hi): (&str, &str)| -> serde_json::Value {
        let r = range(cal, lo, hi);
        let yrs = (cal[r.end - 1] - cal[r.start]).num_days() as f64 / 365.25;
        // 毛報酬（不扣成本）、平均持有部位的大小、每年部位變動的單位數
        let gross: f64 = r.clone().map(|i| {
            let p = if i == 0 { pos[0] } else { pos[i - 1] };
            if p > 0.0 { r50[i] * p } else if p < 0.0 { r632[i] * -p } else { 0.0 }
        }).sum::<f64>() / yrs;
        let size = r.clone().map(|i| if i == 0 { pos[0].abs() } else { pos[i - 1].abs() }).sum::<f64>() / r.len() as f64;
        let turnover = r.clone().skip(1).map(|i| (pos[i] - pos[i - 1]).abs()).sum::<f64>() / yrs;
        serde_json::json!({"gross_per_year": gross, "avg_size": size, "turnover_units_per_year": turnover,
                           "gross_per_unit": if size > 0.0 { gross / size } else { 0.0 }})
    };

    let out = serde_json::json!({
        "rule": "docs/preregistration/lot_sizing.md",
        "as_of": cal[n - 1].to_string(),
        "today": {"date": cal[today].to_string(), "p_up": wf[today].map(|x| x.0), "p_down": wf[today].map(|x| x.1),
                  "level": levels[today].map(|l| NAMES[l])},
        "level_days": {"2012–2022": counts(range(cal, MAIN_A.0, MAIN_A.1)), "2015–2022": counts(range(cal, MAIN_B.0, MAIN_B.1)),
                       "2023 起": counts(range(cal, HOLD.0, HOLD.1)), "names": NAMES},
        "hold_0050": {"2012–2022": bh_a, "2015–2022": bh_b, "2023 起": bh_h,
                      "years_up": {"2012–2022": yr(&net_bh, MAIN_A), "2015–2022": yr(&net_bh, MAIN_B), "2023 起": yr(&net_bh, HOLD)}},
        "A": {"sizes": LADDER, "result": block("A 使用者的例子", &pos_a, &net_a, MAIN_A, 10), "pass": pass_a, "checks": why_a,
              "long_only": block("A 只做多", &pos_al, &net_al, MAIN_A, 20), "edge": edge(&pos_a, MAIN_A)},
        "B": {"chosen": chosen.iter().map(|(y, s, sh, c)| serde_json::json!({"year": y, "sizes": s, "train_sharpe": sh, "train_days": c})).collect::<Vec<_>>(),
              "result": block("B 逐年選張數", &pos_b, &net_b, MAIN_B, 30), "pass": pass_b, "checks": why_b,
              "long_only": block("B 只做多", &pos_bl, &net_bl, MAIN_B, 40), "edge": edge(&pos_b, MAIN_B)},
        "warrant_spreads": warrants,
        "pass": pass_a || pass_b,
        "use": if pass_b { "B" } else if pass_a { "A" } else { "none" },
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;

    println!("今天（{}）：P(漲) {:.1}%、P(跌) {:.1}% → {}", cal[today], wf[today].map_or(f64::NAN, |x| x.0 * 100.0),
             wf[today].map_or(f64::NAN, |x| x.1 * 100.0), levels[today].map_or("—", |l| NAMES[l]));
    for (name, r) in [("2012–2022", range(cal, MAIN_A.0, MAIN_A.1)), ("2023 起", range(cal, HOLD.0, HOLD.1))] {
        let c = counts(r);
        println!("燈號天數 {name}：{}", (0..7).map(|k| format!("{} {}", NAMES[k], c[k])).collect::<Vec<_>>().join("、"));
    }
    println!("一直持有 0050");
    show("2012–2022", &bh_a);
    show("2015–2022", &bh_b);
    show("2023 起", &bh_h);
    println!("A 使用者的例子（{}）", if pass_a { "通過" } else { "沒通過" });
    show("2012–2022", &a_main);
    show("2023 起", &a_hold);
    for w in &why_a {
        println!("    {w}");
    }
    println!("B 逐年選張數（{}）", if pass_b { "通過" } else { "沒通過" });
    show("2015–2022", &b_main);
    show("2023 起", &b_hold);
    for w in &why_b {
        println!("    {w}");
    }
    for (y, s, sh, _) in &chosen {
        println!("    {y}：{}（訓練期夏普 {sh:.3}）", (0..7).map(|k| format!("{} {:+.1}", NAMES[k], s[k])).collect::<Vec<_>>().join(" "));
    }
    println!("已寫入 {OUT}");
    Ok(())
}

/// 今天 0050 認購、認售權證的買賣價差（價內外 ±10%、還有 60–180 天、有成交）中位數。
fn warrant_spreads() -> Result<serde_json::Value> {
    let w: serde_json::Value = serde_json::from_slice(&std::fs::read("data/warrants_by_stock.json")?)?;
    let as_of = d(w["as_of"].as_str().context("as_of")?);
    let rows = w["stocks"]["0050"].as_array().context("沒有 0050 的權證")?;
    let mut call = Vec::new();
    let mut put = Vec::new();
    for r in rows {
        let (Some(is_call), Some(m), Some(bid), Some(ask), Some(vol), Some(last)) =
            (r[2].as_i64(), r[5].as_f64(), r[6].as_f64(), r[7].as_f64(), r[8].as_f64(), r[4].as_str())
        else {
            continue;
        };
        let days = (d(last) - as_of).num_days();
        if m.abs() <= 0.10 && (60..=180).contains(&days) && vol > 0.0 && bid > 0.0 && ask > bid {
            let s = (ask - bid) / ((ask + bid) / 2.0);
            if is_call == 1 { call.push(s) } else { put.push(s) }
        }
    }
    let med = |v: &mut Vec<f64>| -> Option<f64> {
        if v.is_empty() {
            return None;
        }
        v.sort_by(f64::total_cmp);
        let k = v.len();
        Some(if k % 2 == 1 { v[k / 2] } else { (v[k / 2 - 1] + v[k / 2]) / 2.0 })
    };
    Ok(serde_json::json!({"as_of": as_of.to_string(), "calls": call.len(), "puts": put.len(),
                          "call_spread_median": med(&mut call), "put_spread_median": med(&mut put)}))
}

/// 看過結果後的描述（僅供參考）。
fn detail(inp: &next5::Inputs, r50: &[f64], r632: &[f64]) -> Result<()> {
    let cal = &inp.dates;
    let wf = next5::walk_forward(inp, 2012);
    let mut levels: Vec<Option<usize>> = Vec::new();
    let mut prev = None;
    for x in &wf {
        if let Some((u, dn)) = x {
            prev = Some(level(u - dn));
        }
        levels.push(prev);
    }
    // 各燈號之後 5 個交易日 0050 的含息報酬
    for (name, lo, hi) in PERIODS {
        println!("{name}：燈號之後 5 個交易日 0050 的漲跌（含息）");
        let r = range(cal, lo, hi);
        for (k, light) in NAMES.iter().enumerate() {
            let v: Vec<f64> = r.clone().filter(|&i| levels[i] == Some(k) && i + 5 < cal.len())
                .map(|i| (i + 1..=i + 5).map(|j| 1.0 + r50[j]).product::<f64>() - 1.0).collect();
            if v.len() < 5 {
                continue;
            }
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let sd = (v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt();
            let up = v.iter().filter(|x| **x > 0.0).count() as f64 / v.len() as f64;
            let big_dn = v.iter().filter(|x| **x <= -0.02).count() as f64 / v.len() as f64;
            // 燈號之前 20 個交易日加權指數的漲跌
            let before: Vec<f64> = r.clone().filter(|&i| levels[i] == Some(k) && i >= 20).map(|i| inp.close[i] / inp.close[i - 20] - 1.0).collect();
            let b_mean = before.iter().sum::<f64>() / before.len() as f64;
            let b_drop = before.iter().filter(|x| **x <= -0.05).count() as f64 / before.len() as f64;
            println!("  {:<4} {:>5} 天：平均 {:+.2}%、上下 {:.2}%、會漲 {:.0}%、跌超過 2% {:.0}%；之前 20 天加權指數平均 {:+.1}%、跌超過 5% 的 {:.0}%",
                     light, v.len(), mean * 100.0, sd * 100.0, up * 100.0, big_dn * 100.0, b_mean * 100.0, b_drop * 100.0);
        }
    }
    // 例子版本（A）最大虧損的那一段
    let pos_a = positions(&levels, |_, _| LADDER);
    let net_a = backtest::net_returns(&pos_a, r50, r632);
    for (name, lo, hi) in PERIODS {
        let r = range(cal, lo, hi);
        let (mut eq, mut peak, mut peak_i, mut worst) = (1.0, f64::NEG_INFINITY, r.start, (0.0, r.start, r.start));
        for i in r.clone() {
            eq *= 1.0 + net_a[i];
            if eq > peak {
                peak = eq;
                peak_i = i;
            }
            if eq / peak - 1.0 < worst.0 {
                worst = (eq / peak - 1.0, peak_i, i);
            }
        }
        let (dd, a, b) = worst;
        let mut c = [0usize; 7];
        for i in a + 1..=b {
            if let Some(l) = levels[i - 1] {
                c[l] += 1;
            }
        }
        let loss_by: Vec<String> = (0..7).filter(|&k| c[k] > 0).map(|k| {
            let l: f64 = (a + 1..=b).filter(|&i| levels[i - 1] == Some(k)).map(|i| net_a[i]).sum();
            format!("{} {} 天（{:+.1}%）", NAMES[k], c[k], l * 100.0)
        }).collect();
        let tx = (cal[b], inp.close[b] / inp.close[a] - 1.0);
        println!("{name} 例子版本最大虧損 {:.1}%：{} 到 {}（加權指數 {:+.1}%）；那段期間持有的燈號：{}", dd * 100.0, cal[a], tx.0, tx.1 * 100.0, loss_by.join("、"));
        // 那段期間深紅（全部買進）虧最多的 5 天
        let mut worst_red: Vec<(f64, NaiveDate)> = (a + 1..=b).filter(|&i| levels[i - 1] == Some(0)).map(|i| (net_a[i], cal[i])).collect();
        worst_red.sort_by(|x, y| x.0.total_cmp(&y.0));
        println!("  深紅虧最多的日子：{}", worst_red.iter().take(5).map(|(x, dt)| format!("{dt} {:+.1}%", x * 100.0)).collect::<Vec<_>>().join("、"));
    }
    // B（逐年選張數）2015–2022 每個燈號的損益：用 run 存下的張數重建部位
    let saved_b: serde_json::Value = serde_json::from_slice(&std::fs::read(OUT).context("先跑 run")?)?;
    let mut by_year: HashMap<i32, [f64; 7]> = HashMap::new();
    for c in saved_b["B"]["chosen"].as_array().context("chosen")? {
        let y = c["year"].as_i64().context("year")? as i32;
        let v: Vec<f64> = c["sizes"].as_array().context("sizes")?.iter().filter_map(|x| x.as_f64()).collect();
        by_year.insert(y, v.try_into().map_err(|_| anyhow::anyhow!("張數不是 7 個"))?);
    }
    let pos_b: Vec<f64> = levels.iter().enumerate()
        .map(|(i, l)| match (l, by_year.get(&cal[i].year())) { (Some(l), Some(s)) => s[*l], _ => 0.0 }).collect();
    let net_b = backtest::net_returns(&pos_b, r50, r632);
    let rb = range(cal, MAIN_B.0, MAIN_B.1);
    let yrs = (cal[rb.end - 1] - cal[rb.start]).num_days() as f64 / 365.25;
    let part: Vec<String> = (0..7).filter_map(|k| {
        let days: Vec<usize> = rb.clone().filter(|&i| i > 0 && levels[i - 1] == Some(k)).collect();
        (!days.is_empty()).then(|| format!("{} {} 天 {:+.2}%／年", NAMES[k], days.len(), days.iter().map(|&i| net_b[i]).sum::<f64>() / yrs * 100.0))
    }).collect();
    println!("B 2015–2022 各燈號的損益（扣成本，加總）：{}", part.join("、"));
    // 金額的算法要用的最大虧損：一直持有 0050，從資料的第一天起
    let (mut eq, mut peak, mut peak_i, mut worst) = (1.0, 1.0, 0, (0.0, 0, 0));
    for (i, r) in r50.iter().enumerate() {
        eq *= 1.0 + r;
        if eq > peak {
            peak = eq;
            peak_i = i;
        }
        if eq / peak - 1.0 < worst.0 {
            worst = (eq / peak - 1.0, peak_i, i);
        }
    }
    println!("一直持有 0050（{} 起）最大虧損 {:.1}%：{} 到 {}", cal[0], worst.0 * 100.0, cal[worst.1], cal[worst.2]);
    // 權證的打平條件：用 run 存下的例子版本數字（2012–2022）和今天的認購價差
    let saved: serde_json::Value = serde_json::from_slice(&std::fs::read(OUT).context("先跑 run")?)?;
    let e = &saved["A"]["edge"];
    let g = e["gross_per_year"].as_f64().context("gross_per_year")?;
    let a = e["avg_size"].as_f64().context("avg_size")?;
    let t = e["turnover_units_per_year"].as_f64().context("turnover_units_per_year")?;
    let h = saved["warrant_spreads"]["call_spread_median"].as_f64().context("call_spread_median")? / 2.0;
    let c = backtest::COST_UNIT;
    let r = range(cal, MAIN_A.0, HOLD.1);
    let m = r.clone().map(|i| r50[i]).sum::<f64>() / r.len() as f64;
    let sigma = (r.clone().map(|i| (r50[i] - m).powi(2)).sum::<f64>() / (r.len() - 1) as f64 * 252.0).sqrt();
    println!("權證打平條件（例子版本 2012–2022：毛報酬 {:.2}%/年、平均部位 {a:.3}、每年變動 {t:.2} 單位；認購價差的一半 {:.3}%；0050 年波動 {:.1}%）",
             g * 100.0, h * 100.0, sigma * 100.0);
    for (name, k) in [("價內 10%", 0.9), ("價平", 1.0), ("價外 10%", 1.1)] {
        // 從還有 180 天持有到剩 60 天就換新的；價格不動時，每年流失的時間價值占權證價格的比例
        let (c180, c120, c60) = (bs_call(k, sigma, 180.0 / 365.0), bs_call(k, sigma, 120.0 / 365.0), bs_call(k, sigma, 60.0 / 365.0));
        let theta = (c180 - c60) / c180 * 365.0 / 120.0;
        let lev = bs_delta(k, sigma, 120.0 / 365.0) / c120; // 實質槓桿
        // 同樣的部位，權證不比 0050 差：(t(c + h) + θ·a) / L ≤ t·c
        let breakeven = t * (c * lev - c - h) / a;
        // 同樣的部位每年淨賺（以最多買的 0050 金額為 1；沒算股利和省下的錢的利息）
        let net = g - t * (c + h) / lev - theta * a / lev;
        println!("  {name}：實質槓桿約 {lev:.1} 倍；時間價值每年流失要低於 {:.0}% 才不比 0050 差，估計約 {:.0}%；同樣部位每年淨賺 {:+.2}%（用 0050 {:+.2}%）",
                 breakeven * 100.0, theta * 100.0, net * 100.0, (g - t * c) * 100.0);
    }
    Ok(())
}

/// 標準常態的累積機率（Abramowitz–Stegun 7.1.26，誤差 < 1.5e-7）。
fn norm_cdf(x: f64) -> f64 {
    let z = x.abs() / std::f64::consts::SQRT_2;
    let t = 1.0 / (1.0 + 0.327_591_1 * z);
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    let erf = 1.0 - poly * (-z * z).exp();
    if x >= 0.0 { 0.5 * (1.0 + erf) } else { 0.5 * (1.0 - erf) }
}

/// Black–Scholes 的 d1（現價 1、履約價 k，不計利率和股利）。
fn bs_d1(k: f64, sigma: f64, t: f64) -> f64 {
    (-k.ln() + 0.5 * sigma * sigma * t) / (sigma * t.sqrt())
}

/// Black–Scholes 認購價格（現價 1）。
fn bs_call(k: f64, sigma: f64, t: f64) -> f64 {
    let d1 = bs_d1(k, sigma, t);
    norm_cdf(d1) - k * norm_cdf(d1 - sigma * t.sqrt())
}

/// Black–Scholes 認購的 delta。
fn bs_delta(k: f64, sigma: f64, t: f64) -> f64 {
    norm_cdf(bs_d1(k, sigma, t))
}

/// 燈號只講未來的兩種畫法：A 照「漲超過 2%」減「跌超過 2%」的機會；B 兩個機會各自先減掉平常的比例再比。
/// 列出各顏色出現的比例和之後 5 天 0050 漲的比例（逐年重新訓練的數字；描述，僅供參考）。
fn lights(inp: &next5::Inputs, r50: &[f64]) -> Result<()> {
    let cal = &inp.dates;
    let wf = next5::walk_forward(inp, 2012);
    let live = next5::next5(inp).map_err(|e| anyhow::anyhow!(e))?;
    let (bu, bd) = (live.base_up, live.base_down);
    println!("平常的比例：漲超過 2% {:.1}%、跌超過 2% {:.1}%；今天（{}）漲 {:.1}%、跌 {:.1}%", bu * 100.0, bd * 100.0, live.as_of, live.up * 100.0, live.down * 100.0);
    for (title, f) in [("A 漲的機會 − 跌的機會", Box::new(|u: f64, d: f64| u - d) as Box<dyn Fn(f64, f64) -> f64>),
                       ("B 和平常比（漲多出的 − 跌多出的）", Box::new(move |u: f64, d: f64| (u - bu) - (d - bd)))] {
        println!("{title}：今天 {}", NAMES[level(f(live.up, live.down))]);
        for (name, lo, hi) in PERIODS {
            let r = range(cal, lo, hi);
            let days: Vec<(usize, usize)> = r.clone().filter_map(|i| wf[i].map(|(u, d)| (i, level(f(u, d))))).collect();
            let total = days.len() as f64;
            let parts: Vec<String> = (0..7).filter_map(|k| {
                let v: Vec<usize> = days.iter().filter(|(_, l)| *l == k).map(|(i, _)| *i).collect();
                if v.is_empty() {
                    return None;
                }
                let ahead: Vec<(usize, f64)> = v.iter().filter(|&&i| i + 5 < cal.len())
                    .map(|&i| (i, (i + 1..=i + 5).map(|j| 1.0 + r50[j]).product::<f64>() - 1.0)).collect();
                let m = ahead.len().max(1) as f64;
                let up = ahead.iter().filter(|x| x.1 > 0.0).count() as f64 / m;
                let mean = ahead.iter().map(|x| x.1).sum::<f64>() / m;
                let big_dn = ahead.iter().filter(|x| x.1 <= -0.02).count() as f64 / m;
                let (wi, worst) = ahead.iter().cloned().fold((0, f64::INFINITY), |a, b| if b.1 < a.1 { b } else { a });
                let mut months: Vec<String> = v.iter().map(|&i| cal[i].to_string()[..7].to_string()).collect();
                months.dedup();
                let when = if k == 0 || k == 6 { format!("；出現在 {}", months.join(" ")) } else { String::new() };
                Some(format!("{} {:.0}%／{} 天（5 天後漲 {:.0}%、平均 {:+.2}%、跌超過 2% {:.0}%、最差 {:+.1}% 在 {}{}）", NAMES[k], v.len() as f64 / total * 100.0,
                             v.len(), up * 100.0, mean * 100.0, big_dn * 100.0, worst * 100.0, cal[wi], when))
            }).collect();
            println!("  {name}：{}", parts.join("、"));
        }
    }
    Ok(())
}

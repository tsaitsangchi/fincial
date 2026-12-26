//! 多了一種新資料，能不能放進股票的排名：固定考法（docs/preregistration/stock_more_data.md）。第一個：零股。
//!
//! 現在的分數＝核心 AI ＋ 它自己寫的公式（時光機 B 挑出來的做法照日期走出來的）。新線索只找「剩下的部分」。
//! 第一步只看 2014–2019 年；沒有一個線索過門檻，2020 年以後就不看。

use std::collections::{BTreeMap, HashMap};
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::stockdir_ai::t_stat;
use fincial_app::stockrank::data::{calendar, par};
use fincial_app::stockrank::model::standardize;
use fincial_app::stockthink::formula::Formula;
use fincial_app::trials::bar;
use fincial_features::ops::Col;
use fincial_storage::SqliteStorage;
use serde_json::{Value, json};

use super::fresh::{collect, percentiles, telling};
use super::think::{Arena, Q, Setup, Walks, Way, minds, quarter, setup};
use super::{load, mean, wide_rank};

pub const N: usize = 8;
pub const CLUES: [&str; N] =
    ["零股占多少", "零股變多了嗎", "零股一筆買多大", "零股一筆變大了嗎", "盤後零股排隊要買的多不多（5 天）", "盤後零股排隊要買的多不多（20 天）", "盤後零股比收盤貴多少", "零股筆數變多了嗎"];
const FILE: &str = "odd_clues.bin";
/// 第一步看的年份
const FIRST: std::ops::Range<i32> = 2014..2020;

/// 一檔一天的零股：盤後＋盤中的成交金額、筆數；盤後的成交價、最後揭示的買量、賣量
#[derive(Debug, Clone, Copy, PartialEq)]
struct Odd {
    amount: f64,
    trades: f64,
    price: Option<f64>,
    bid: f64,
    ask: f64,
}

/// 一個檔案的每一檔：代號 → 欄位名稱對應的數字
fn table(b: &[u8]) -> Result<Vec<(String, HashMap<String, f64>)>> {
    let mut s = Vec::new();
    flate2::read::GzDecoder::new(b).read_to_end(&mut s)?;
    let v: Value = serde_json::from_slice(&s)?;
    let names: Vec<&str> = v["fields"].as_array().into_iter().flatten().filter_map(Value::as_str).collect();
    let num = |x: &Value| x.as_str().and_then(|s| s.replace(',', "").trim().parse::<f64>().ok());
    Ok(v["data"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|r| {
            let r = r.as_array()?;
            let id = r.first()?.as_str()?.trim().to_string();
            Some((id, names.iter().zip(r).filter_map(|(k, x)| Some((k.to_string(), num(x)?))).collect()))
        })
        .collect())
}

/// 每一檔對齊日曆的零股（檔案裡沒有這一檔＝不是上市的，或那天還沒抓）
fn odd(dir: &Path, days: &[NaiveDate], sids: &[String], threads: usize) -> Result<(Vec<Vec<Option<Odd>>>, usize)> {
    let at: HashMap<&str, usize> = sids.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
    let got: Vec<Option<Vec<(usize, Odd)>>> = par(threads, days, || Ok(()), |(), d| {
        let file = |kind: &str| std::fs::read(dir.join(format!("{kind}_{}.gz", d.format("%Y%m%d")))).ok().map(|b| table(&b)).transpose();
        let Some(after) = file("odd")? else { return Ok(None) };
        let mut m: BTreeMap<usize, Odd> = BTreeMap::new();
        for (id, r) in after {
            let of = |k: &str| r.get(k).copied();
            if let Some(&i) = at.get(id.as_str()) {
                let one = Odd {
                    amount: of("成交金額").unwrap_or(0.0),
                    trades: of("成交筆數").unwrap_or(0.0),
                    price: of("成交價").filter(|p| *p > 0.0),
                    bid: of("最後揭示買量").unwrap_or(0.0),
                    ask: of("最後揭示賣量").unwrap_or(0.0),
                };
                m.insert(i, one);
            }
        }
        for (id, r) in file("intra")?.unwrap_or_default() {
            if let Some(o) = at.get(id.as_str()).and_then(|i| m.get_mut(i)) {
                o.amount += r.get("成交金額").copied().unwrap_or(0.0);
                o.trades += r.get("成交筆數").copied().unwrap_or(0.0);
            }
        }
        Ok(Some(m.into_iter().collect()))
    })?;
    let mut out = vec![vec![None; days.len()]; sids.len()];
    let files = got.iter().flatten().count();
    for (t, v) in got.into_iter().enumerate() {
        v.into_iter().flatten().for_each(|(i, o)| out[i][t] = Some(o));
    }
    Ok((out, files))
}

/// 一檔的 8 個線索。`turnover`、`close`：每天的全部成交金額、收盤價
fn columns(odd: &[Option<Odd>], turnover: &[Option<f64>], close: &[Option<f64>]) -> Vec<Col> {
    let n = odd.len();
    // 過去 w 天（八成以上的日子有資料才算）
    let past = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| -> Option<Vec<f64>> {
        let v: Vec<f64> = ((t + 1).checked_sub(w)?..=t).filter_map(f).collect();
        (v.len() * 5 >= w * 4).then_some(v)
    };
    let sum = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>()).filter(|x| *x > 0.0);
    let avg = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>() / v.len() as f64);
    let amount = |t: usize| odd[t].map(|o| o.amount);
    let trades = |t: usize| odd[t].map(|o| o.trades);
    let both = |t: usize| odd[t].and(turnover[t]);
    let share = |t: usize, w: usize| Some(sum(t, w, &amount)? / sum(t, w, &both)?);
    let size = |t: usize, w: usize| Some(sum(t, w, &amount)? / sum(t, w, &trades)?);
    let queue = |t: usize| odd[t].map(|o| ((o.bid + 1.0) / (o.ask + 1.0)).ln());
    let dear = |t: usize| Some(odd[t]?.price? / close[t].filter(|c| *c > 0.0)? - 1.0);
    let on = |f: &dyn Fn(usize) -> Option<f64>| -> Col { (0..n).map(|t| f(t).filter(|v| v.is_finite())).collect() };
    vec![
        on(&|t| share(t, 20)),
        on(&|t| Some((share(t, 5)? / share(t, 60)?).ln())),
        on(&|t| size(t, 20)),
        on(&|t| Some((size(t, 5)? / size(t, 60)?).ln())),
        on(&|t| avg(t, 5, &queue)),
        on(&|t| avg(t, 20, &queue)),
        on(&|t| avg(t, 5, &dear)),
        on(&|t| Some((avg(t, 5, &trades)? / avg(t, 60, &trades)?).ln())),
    ]
}

/// 建好 8 個線索、檢查有沒有偷看、缺值會不會洩漏後來的事，存起來（不看漲跌）
pub fn clues(db: &Path, work: &Path, raw: &Path, threads: usize) -> Result<()> {
    let data = load(work)?;
    let store = SqliteStorage::open(db)?;
    let days = calendar(&store)?.0;
    let (all, files) = odd(raw, &days, &data.sids, threads)?;
    println!("零股 {files} 天、{} 檔有（全部 {} 檔）", all.iter().filter(|v| v.iter().any(Option::is_some)).count(), all.len());
    let mut x = collect(db, &data, threads, &days, &CLUES, |s, inp, t| {
        let bars: HashMap<NaiveDate, (f64, f64)> = inp.bars.iter().map(|b| (b.date, (b.turnover as f64, fincial_core::decimal::to_f64(b.close)))).collect();
        let of = |f: fn(&(f64, f64)) -> f64| -> Vec<Option<f64>> { days.iter().map(|d| bars.get(d).map(f).filter(|v| *v > 0.0)).collect() };
        let mut one = all[s].clone();
        if let Some(t) = t {
            one[t + 1..].fill(None);
        }
        columns(&one, &of(|b| b.0), &of(|b| b.1))
    })?;
    let wide = [wide_rank(&data, work, "early")?, wide_rank(&data, work, "final")?];
    let year = |i: usize| data.days[data.rows[i].day as usize].year();
    let rows: Vec<usize> = (0..data.rows.len()).filter(|&i| year(i) >= 2012 && wide[usize::from(year(i) >= 2016)][i] > 0).collect();
    let mut have: BTreeMap<i32, (f64, [f64; N])> = BTreeMap::new();
    for &i in &rows {
        let e = have.entry(year(i)).or_insert((0.0, [0.0; N]));
        e.0 += 1.0;
        (0..N).filter(|&c| !x[i * N + c].is_nan()).for_each(|c| e.1[c] += 1.0);
    }
    for (y, (n, v)) in &have {
        println!("  {y}：有數字的比例 {}", v.map(|v| format!("{:.0}%", 100.0 * v / n)).join("、"));
    }
    // 沒有零股資料＝當時是上櫃的，那天就知道；只看有零股資料的股票裡，哪些線索的缺值和後來的事有關
    for (what, name, gap, lost) in telling(db, &data, &rows, &CLUES, |i, c| x[i * N + c].is_nan() && !x[i * N].is_nan())? {
        if gap.abs() >= 0.05 {
            println!("  {name}：{what}的和其他的差 {:.1} 點（其他的缺 {lost} 列）", gap * 100.0);
        }
        ensure!(gap.abs() < 0.2, "{name} 缺不缺會洩漏後來的事");
    }
    percentiles(&data, N, &mut x);
    Ok(std::fs::write(work.join(FILE), x.iter().flat_map(|v| if v.is_nan() { 0.0f32 } else { *v }.to_le_bytes()).collect::<Vec<u8>>())?)
}

/// 時光機 B 挑出來、現在每晚在用的做法
const NOW: Way = Way { learns: false, round: 5000, many: true, yearly: true };

/// 第一步：每個線索單獨和「答案扣掉現在分數以後剩下的部分」的相關，只看 2014–2019 年
pub fn first(work: &Path, out: &Path, threads: usize) -> Result<()> {
    ensure!(!out.exists(), "{} 已經有了：只算一次", out.display());
    let t0 = Instant::now();
    let Setup { data, stuff, dates, mut base, .. } = setup(work)?;
    let rel: Vec<f32> = data.rows.iter().map(|r| r.rel).collect();
    let until = quarter(NaiveDate::from_ymd_opt(FIRST.end, 1, 1).expect("日期"));
    let dates: Vec<_> = dates.into_iter().filter(|d| d.0.year() < FIRST.end).collect();
    // 現在的分數：核心 AI ＋ 自己寫的公式，一季一季走出來的
    let a = Arena::new(&data, &stuff, &dates, &base, &rel, None);
    let walks = Walks::run(&a, &minds(&[NOW]), threads, until)?;
    println!("[{:>4.0}s] 走完現在的做法", t0.elapsed().as_secs_f64());
    base.fill(f64::NAN);
    for d in a.days.iter().filter(|d| FIRST.contains(&d.date.year())) {
        let mut v = walks.before_flat(&a, d, NOW);
        standardize(&mut v, std::slice::from_ref(&(0..d.rows.len())));
        d.rows.iter().zip(v).for_each(|(&i, v)| base[i as usize] = v);
    }
    drop((a, walks));
    let stuff = stuff.only(&CLUES, &std::fs::read(work.join(FILE)).context("先算線索")?)?;
    let dates: Vec<_> = dates.into_iter().filter(|d| FIRST.contains(&d.0.year())).collect();
    let a = Arena::new(&data, &stuff, &dates, &base, &rel, None);
    let need = bar(N);
    let mut buf = a.buffers();
    let mut rows = Vec::new();
    for (c, name) in CLUES.iter().enumerate() {
        let g = a.grade(&Formula { a: (c as u16, 0), op: 0, b: (0, 0), cond: 0 }, &mut buf)[0];
        let q: Vec<f64> = (0..Q).filter(|&q| g[q].is_finite()).map(|q| f64::from(g[q])).collect();
        let t = t_stat(&q);
        println!("  {name}：{:+.4}（t {t:+.2}，{} 季）", mean(q.iter().copied()), q.len());
        rows.push(json!({ "clue": name, "mean": mean(q.iter().copied()), "t": t, "quarters": q.len() }));
    }
    let best = rows.iter().map(|r| r["t"].as_f64().unwrap_or(0.0).abs()).fold(0.0, f64::max);
    println!("最大的 t 是 {best:.2}（要 {need:.2}）→ {}", if best >= need { "可以正式考" } else { "到此為止，2020 年以後不看" });
    let v = json!({ "plan": "docs/preregistration/stock_more_data.md", "data": "零股", "step": 1, "made": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(), "years": "2014–2019", "clues": rows, "need": need, "passed": best >= need });
    Ok(std::fs::write(out, serde_json::to_string_pretty(&v)?)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_clues_from_odd_lots() {
        let n = 80;
        let day = |amount: f64, trades: f64, bid: f64| Some(Odd { amount, trades, price: Some(50.5), bid, ask: 99.0 });
        // 前 75 天每天 1,000 元、10 筆；最後 5 天 3,000 元、15 筆，排隊要買的變多
        let odd: Vec<Option<Odd>> = (0..n).map(|t| if t < 75 { day(1000.0, 10.0, 99.0) } else { day(3000.0, 15.0, 399.0) }).collect();
        let c = columns(&odd, &vec![Some(100_000.0); n], &vec![Some(50.0); n]);
        assert_eq!(c.len(), N);
        let at = |k: usize| c[k][n - 1].unwrap();
        assert!((at(0) - 0.015).abs() < 1e-12, "20 天裡 15 天 1%、5 天 3%");
        let sixty: f64 = (55.0 * 1000.0 + 5.0 * 3000.0) / 60.0;
        assert!((at(1) - (3000.0 / sixty).ln()).abs() < 1e-12);
        assert!((at(2) - 30_000.0 / 225.0).abs() < 1e-9);
        assert!((at(4) - 4.0f64.ln()).abs() < 1e-12 && (at(5) - 4.0f64.ln() / 4.0).abs() < 1e-12);
        assert!((at(6) - 0.01).abs() < 1e-12);
        assert!((at(7) - (15.0 / ((55.0 * 10.0 + 5.0 * 15.0) / 60.0f64)).ln()).abs() < 1e-12);
        assert!(c[1][58].is_none() && c[1][59].is_some(), "60 天才夠");
        // 只用當天以前的，後面怎麼變都一樣
        let mut later = odd.clone();
        later[71..].fill(None);
        let d = columns(&later, &vec![Some(100_000.0); n], &vec![Some(50.0); n]);
        assert!((0..N).all(|k| c[k][70] == d[k][70]));
        // 缺太多天就不算
        let mut gaps = odd;
        gaps[70..75].fill(None);
        assert!(columns(&gaps, &vec![Some(100_000.0); n], &vec![Some(50.0); n])[0][n - 1].is_none());
    }

    #[test]
    fn a_file_is_read_by_field_names() {
        let text = r#"{"stat":"OK","fields":["證券代號","證券名稱","成交股數","成交筆數","成交金額","成交價"],"data":[["2330","台積電","118,786","2,069","133,040,320","1,120.00"],["1234","沒成交","0","0","0","--"]]}"#;
        let mut z = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        std::io::Write::write_all(&mut z, text.as_bytes()).unwrap();
        let v = table(&z.finish().unwrap()).unwrap();
        assert_eq!((v[0].0.as_str(), v[0].1["成交金額"], v[0].1["成交價"]), ("2330", 133_040_320.0, 1120.0));
        assert!(v[1].1.get("成交價").is_none() && v[1].1["成交筆數"] == 0.0);
    }
}

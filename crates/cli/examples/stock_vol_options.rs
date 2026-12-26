//! 個股的灰色範圍加上「臺指選擇權認為會震多大」（docs/preregistration/stock_vol_options.md，2026-12-26 事先登記）。
//!
//! 用法：
//!   stock_vol_options walk <資料庫> <暫存檔>            逐年重算核心 AI 說的波動（2013 年起）
//!   stock_vol_options dev  <資料庫> <暫存檔>            只看 2015–2018 年，6 種裡挑一種（寫進 <暫存檔>.choice.json）
//!   stock_vol_options exam <資料庫> <暫存檔> <結果資料夾>  只跑一次：結果檔已經存在就不跑
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::marketvol;
use fincial_app::marketvol::fix::{Fix, Kind};
use fincial_app::stockvol_ai as sv;
use fincial_app::trials::{self, Trial};
use serde::{Deserialize, Serialize};
use serde_json::json;

const FIRST: i32 = 2013;
const DEV: (i32, i32) = (2015, 2018);
const EXAM: (i32, i32) = (2019, 2026);
const HALF: i32 = 2023;
const SHRINK: [f64; 3] = [30.0, 300.0, 3000.0];
const HARDER: [f64; 3] = [3e4, 3e5, 3e6];
/// 一天至少幾檔才算；至少學幾天
const STOCKS: usize = 50;
const FEWEST: usize = 400;
/// 照連動的程度分時，最多幾倍
const MOST: f64 = 3.0;
const FAKE_LAG: usize = 250;
const OUT: &str = "stock_vol_options.json";

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
struct Way {
    shrink: f64,
    /// 照每檔和大盤連動的程度分（不然每檔一樣）
    linked: bool,
}

/// 一檔股票的一天
struct Row {
    day: usize,
    /// 現在的做法說的、實際的（都取對數）
    old: f64,
    real: Option<f64>,
    /// 波動有幾成是跟著大盤來的，除以當天平均
    part: f64,
    r20: Option<f64>,
}

/// 一天：所有股票的平均
#[derive(Clone, Copy, Default)]
struct Day {
    /// 每一檔都算的平均（用的時候）
    old: Option<f64>,
    /// 答案已經知道的那些：（現在的做法的平均、實際的平均）
    known: Option<(f64, f64)>,
}

struct Panel {
    dates: Vec<NaiveDate>,
    rows: Vec<Row>,
    days: Vec<Day>,
    x: Vec<Option<[f64; 2]>>,
    fake: Vec<Option<[f64; 2]>>,
}

fn walk(db: &Path, out: &Path) -> Result<()> {
    let t = Instant::now();
    let d = sv::load(db)?;
    let last = d.date.last().context("沒有資料")?.year();
    let folds = sv::folds(&d, FIRST..=last);
    let recipe = sv::Genome::from_text(sv::LIVE_RECIPE, sv::FEATURES.len()).context("配方讀不出來")?;
    println!("{} 列、{} 年（{}～{last}）；{:.0} 秒", d.date.len(), folds.len(), folds.first().map_or(0, |f| f.year), t.elapsed().as_secs_f64());
    let said = sv::walk(&folds, &recipe);
    let mut raw = (d.date.len() as u64).to_le_bytes().to_vec();
    for (i, v) in &said {
        raw.extend((*i as u64).to_le_bytes());
        raw.extend(v.to_le_bytes());
    }
    std::fs::write(out, raw)?;
    println!("存好 {} 筆；{:.0} 秒", said.len(), t.elapsed().as_secs_f64());
    Ok(())
}

fn mean(v: impl Iterator<Item = f64>) -> Option<f64> {
    let (s, n) = v.fold((0.0, 0usize), |a, x| (a.0 + x, a.1 + 1));
    (n > 0).then(|| s / n as f64)
}

fn panel(db: &Path, said: &Path) -> Result<Panel> {
    let d = sv::load(db)?;
    let raw = std::fs::read(said).with_context(|| format!("先跑 walk：{}", said.display()))?;
    let num = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("8 個位元組"));
    ensure!(num(&raw[..8]) as usize == d.date.len(), "資料庫和重算時的不一樣了，重跑 walk");
    let n = *d.day.last().context("沒有資料")? as usize + 1;
    let mut dates = vec![NaiveDate::MIN; n];
    d.day.iter().zip(&d.date).for_each(|(k, x)| dates[*k as usize] = *x);
    let share = |i: usize| -> Option<f64> {
        // 第 2、第 3 個線索：60 天的波動、扣掉大盤以後自己的波動
        let (all, own) = (d.raw[i][1], d.raw[i][2]);
        (all > 0.0 && own.is_finite()).then(|| (1.0 - (own / all).powi(2)).clamp(0.0, 1.0))
    };
    let mut rows: Vec<Row> = raw[8..]
        .chunks_exact(16)
        .map(|c| {
            let i = num(&c[..8]) as usize;
            Row { day: d.day[i] as usize, old: f64::from_le_bytes(c[8..].try_into().expect("8 個位元組")), real: d.y[i], part: share(i).unwrap_or(f64::NAN), r20: d.r20[i] }
        })
        .collect();
    rows.sort_by_key(|r| r.day);
    let mut days = vec![Day::default(); n];
    let mut at = 0;
    while at < rows.len() {
        let day = rows[at].day;
        let end = at + rows[at..].iter().take_while(|r| r.day == day).count();
        let some = &mut rows[at..end];
        let m = mean(some.iter().map(|r| r.part).filter(|p| p.is_finite())).unwrap_or(0.0);
        some.iter_mut().for_each(|r| r.part = if r.part.is_finite() && m > 1e-6 { (r.part / m).min(MOST) } else { 1.0 });
        let known: Vec<(f64, f64)> = some.iter().filter_map(|r| Some((r.old, r.real?))).collect();
        let both = (mean(known.iter().map(|k| k.0)), mean(known.iter().map(|k| k.1)));
        days[day] = Day {
            old: mean(some.iter().map(|r| r.old)).filter(|_| some.len() >= STOCKS),
            known: if let ((Some(a), Some(b)), true) = (both, known.len() >= STOCKS) { Some((a, b)) } else { None },
        };
        at = end;
    }
    // 假考生要用 250 個交易日以前的：面板開始以前的日子也要有
    let dir = db.parent().context("資料夾")?;
    let mut all = marketvol::sessions(db)?;
    all.extend(&dates);
    all.sort();
    all.dedup();
    let iv = marketvol::on_days(dir, &all)?;
    let pos: BTreeMap<NaiveDate, usize> = all.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let pick = |lag: usize| -> Vec<Option<[f64; 2]>> { dates.iter().map(|d| iv[pos[d].checked_sub(lag)?]).collect() };
    Ok(Panel { x: pick(0), fake: pick(FAKE_LAG), dates, rows, days })
}

/// 新的做法：`from`～`to` 年每一檔每一天說的（和 `rows` 一一對應）；學不到、沒有選擇權的日子照舊
fn answer(p: &Panel, x: &[Option<[f64; 2]>], way: Way, from: i32, to: i32) -> Vec<f64> {
    let mut shift = vec![0.0; p.dates.len()];
    for year in from..=to {
        let first = p.dates.partition_point(|d| d.year() < year);
        // 答案在那年以前就知道的日子（和核心 AI 每年重新訓練的截止一樣）
        let past: Vec<([f64; 2], f64, f64)> = (0..first.saturating_sub(sv::PURGE as usize)).filter_map(|i| p.days[i].known.and_then(|(o, y)| Some((x[i]?, o.exp(), y.exp())))).collect();
        if past.len() < FEWEST {
            continue;
        }
        let fix = Fix::learn(Kind::Width, &past.iter().map(|(x, o, y)| (*o, &x[..], *y)).collect::<Vec<_>>(), way.shrink);
        for i in (first..p.dates.len()).take_while(|&i| p.dates[i].year() == year) {
            if let (Some(x), Some(old)) = (x[i], p.days[i].old) {
                shift[i] = fix.apply(old.exp(), &x).ln() - old;
            }
        }
    }
    p.rows.iter().map(|r| r.old + shift[r.day] * if way.linked { r.part } else { 1.0 }).collect()
}

/// 每個月平均一次（現在的誤差 − 新的誤差）；t 把前後兩個月的相關算進去（和大盤那次同一個算法）
fn compare(p: &Panel, new: &[f64], keep: impl Fn(usize) -> bool) -> (f64, f64, usize) {
    let mut by_day: BTreeMap<usize, (f64, f64)> = BTreeMap::new();
    for (i, r) in p.rows.iter().enumerate().filter(|(i, _)| keep(*i)) {
        let Some(y) = r.real else { continue };
        let e = by_day.entry(r.day).or_default();
        e.0 += (r.old - y).powi(2) - (new[i] - y).powi(2);
        e.1 += 1.0;
    }
    let mut by: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for (d, (s, n)) in by_day {
        by.entry((p.dates[d].year(), p.dates[d].month())).or_default().push(s / n);
    }
    let m: Vec<f64> = by.values().filter_map(|v| mean(v.iter().copied())).collect();
    let n = m.len() as f64;
    let a = mean(m.iter().copied()).unwrap_or(f64::NAN);
    let c = |k: usize| (k..m.len()).map(|i| (m[i] - a) * (m[i - k] - a)).sum::<f64>() / n;
    let var = c(0) + 2.0 * (2.0 / 3.0 * c(1) + 1.0 / 3.0 * c(2));
    (a, a / (var.max(1e-300) / n).sqrt(), m.len())
}

/// 平均誤差（逐筆）
fn error(p: &Panel, said: impl Fn(usize) -> f64, from: i32, to: i32) -> f64 {
    let of = |(i, r): (usize, &Row)| r.real.filter(|_| (from..=to).contains(&p.dates[r.day].year())).map(|y| (said(i) - y).powi(2));
    mean(p.rows.iter().enumerate().filter_map(of)).unwrap_or(f64::NAN)
}

fn years(p: &Panel, from: i32, to: i32) -> impl Fn(usize) -> bool + '_ {
    move |i| (from..=to).contains(&p.dates[p.rows[i].day].year())
}

fn choice(said: &Path) -> PathBuf {
    said.with_extension("choice.json")
}

fn dev(db: &Path, said: &Path) -> Result<()> {
    let p = panel(db, said)?;
    // 核對重算的對不對：只看現在的做法（12-15 那次考試是 2021 年起到 2026-11-16 的 126,262 筆、0.11401）
    let to = NaiveDate::from_ymd_opt(2026, 11, 16).context("日期")?;
    let old: Vec<f64> = p.rows.iter().filter(|r| p.dates[r.day].year() >= 2021 && p.dates[r.day] <= to).filter_map(|r| Some((r.old - r.real?).powi(2))).collect();
    println!("核對：2021 年起到 {to}，現在的做法 {} 筆，誤差 {:.5}", old.len(), old.iter().sum::<f64>() / old.len() as f64);
    let with = (p.x.iter().filter(|x| x.is_some()).count(), p.fake.iter().filter(|x| x.is_some()).count(), p.days.iter().filter(|d| d.known.is_some()).count());
    println!("{} 個交易日（{}～{}）：有選擇權 {}、假考生 {}、有答案 {}", p.dates.len(), p.dates[0], p.dates[p.dates.len() - 1], with.0, with.1, with.2);
    let base = error(&p, |i| p.rows[i].old, DEV.0, DEV.1);
    println!("開發 {}–{} 年：現在的誤差 {base:.5}", DEV.0, DEV.1);
    let mut all = Vec::new();
    // 每檔一樣、縮得多的排前面：差不到 0.1% 時留前面的
    // 開發期 6 種都變差以後補的三種：真的縮很多的（規則文件的補充）
    for shrink in HARDER {
        let new = answer(&p, &p.x, Way { shrink, linked: false }, DEV.0, DEV.1);
        let e = error(&p, |i| new[i], DEV.0, DEV.1);
        let by = (DEV.0..=DEV.1).map(|y| format!("{y} {:+.1}%", 100.0 * (1.0 - error(&p, |i| new[i], y, y) / error(&p, |i| p.rows[i].old, y, y)))).collect::<Vec<_>>().join("、");
        println!("  補充：每檔一樣 λ {shrink:<8} 誤差 {e:.5}（少 {:.2}%），t {:.2}；{by}", 100.0 * (1.0 - e / base), compare(&p, &new, years(&p, DEV.0, DEV.1)).1);
    }
    for linked in [false, true] {
        for shrink in SHRINK.into_iter().rev() {
            let way = Way { shrink, linked };
            let new = answer(&p, &p.x, way, DEV.0, DEV.1);
            let (e, (d, t, n)) = (error(&p, |i| new[i], DEV.0, DEV.1), compare(&p, &new, years(&p, DEV.0, DEV.1)));
            println!("  {} λ {shrink:<5} 誤差 {e:.5}（少 {:.2}%）；每月平均差 {d:.5}，t {t:.2}，{n} 個月", if linked { "照連動的程度" } else { "每檔一樣　　" }, 100.0 * (1.0 - e / base));
            all.push((way, e));
        }
    }
    let least = all.iter().map(|x| x.1).fold(f64::INFINITY, f64::min);
    let way = all.iter().find(|x| x.1 <= least * 1.001).context("沒有")?.0;
    println!("挑定：{way:?}");
    Ok(std::fs::write(choice(said), serde_json::to_string(&way)?)?)
}

/// 只看 2018 年以前：每年現在的做法平均偏多少、每天的平均和選擇權的關係（找原因用）
fn look(db: &Path, said: &Path) -> Result<()> {
    let p = panel(db, said)?;
    for y in FIRST..=DEV.1 {
        let v: Vec<(f64, f64, [f64; 2])> = (0..p.dates.len()).filter(|&i| p.dates[i].year() == y).filter_map(|i| p.days[i].known.and_then(|(o, r)| Some((o, r, p.x[i]?)))).collect();
        let m = |f: &dyn Fn(&(f64, f64, [f64; 2])) -> f64| mean(v.iter().map(f)).unwrap_or(f64::NAN);
        println!(
            "{y}：{} 天，猜 {:.1}%、實際 {:.1}%（取對數平均偏 {:+.3}），選擇權 20 天 {:.1}%；逐筆誤差 {:.4}、每天平均的誤差 {:.4}",
            v.len(), 100.0 * m(&|r| r.0).exp(), 100.0 * m(&|r| r.1).exp(), m(&|r| r.1 - r.0), 100.0 * m(&|r| r.2[1]).exp(), error(&p, |i| p.rows[i].old, y, y), m(&|r| (r.1 - r.0).powi(2))
        );
    }
    Ok(())
}

fn exam(db: &Path, said: &Path, dir: &Path) -> Result<()> {
    let out = dir.join(OUT);
    if out.exists() {
        bail!("{} 已經有了：只跑一次", out.display());
    }
    let way: Way = serde_json::from_slice(&std::fs::read(choice(said)).context("先跑 dev")?)?;
    let p = panel(db, said)?;
    let nth = trials::load(dir).iter().filter(|t| t.core == trials::STOCK).count() + 1;
    let bar = trials::bar(nth);
    let new = answer(&p, &p.x, way, EXAM.0, EXAM.1);
    let fake = answer(&p, &p.fake, way, EXAM.0, EXAM.1);
    let (d, t, months) = compare(&p, &new, years(&p, EXAM.0, EXAM.1));
    let (_, fake_t, _) = compare(&p, &fake, years(&p, EXAM.0, EXAM.1));
    let halves = [(EXAM.0, HALF - 1), (HALF, EXAM.1)].map(|(a, b)| {
        let c = compare(&p, &new, years(&p, a, b));
        (error(&p, |i| p.rows[i].old, a, b), error(&p, |i| new[i], a, b), c.0, c.1)
    });
    let (e0, e1) = (error(&p, |i| p.rows[i].old, EXAM.0, EXAM.1), error(&p, |i| new[i], EXAM.0, EXAM.1));
    // 照現在猜的波動由小到大分 5 組
    let inside = years(&p, EXAM.0, EXAM.1);
    let test: Vec<usize> = (0..p.rows.len()).filter(|&i| inside(i) && p.rows[i].real.is_some()).collect();
    let mut group = vec![usize::MAX; p.rows.len()];
    sv::quintile_groups(&test.iter().map(|&i| p.rows[i].old).collect::<Vec<_>>()).into_iter().zip(&test).for_each(|(g, i)| group[*i] = g);
    let groups: Vec<f64> = (0..5).map(|g| compare(&p, &new, |i| group[i] == g).1).collect();
    // 灰色範圍第 20 天
    let (some, r20): (Vec<usize>, Vec<f64>) = test.iter().filter_map(|&i| Some((i, p.rows[i].r20?))).unzip();
    let cover = |f: &dyn Fn(usize) -> f64| sv::coverage(&some.iter().map(|i| f(*i)).collect::<Vec<_>>(), &r20);
    let (c0, c1) = (cover(&|i| p.rows[i].old), cover(&|i| new[i]));
    let by_year: Vec<(i32, f64, f64)> = (EXAM.0..=EXAM.1).map(|y| (y, error(&p, |i| p.rows[i].old, y, y), error(&p, |i| new[i], y, y))).collect();
    let gates = [t >= bar, halves.iter().all(|h| h.2 > 0.0), groups.iter().all(|t| *t > -2.0), (c1 - 0.5).abs() <= (c0 - 0.5).abs() + 0.02, fake_t < bar];
    let passed = gates.iter().all(|g| *g);
    let last = p.rows.iter().filter(|r| r.real.is_some()).map(|r| p.dates[r.day]).max();
    println!("{way:?}；{} 筆、{months} 個月，到 {last:?}", test.len());
    println!("誤差 {e0:.5} → {e1:.5}（少 {:.1}%）；每月平均差 {d:.5}，t {t:.2}（第 {nth} 次，要 {bar:.2}）；假考生 t {fake_t:.2}", 100.0 * (1.0 - e1 / e0));
    halves.iter().zip(["2019–2022", "2023 以後"]).for_each(|(h, n)| println!("  {n}：{:.5} → {:.5}（少 {:.1}%），t {:.2}", h.0, h.1, 100.0 * (1.0 - h.1 / h.0), h.3));
    println!("  每年：{}", by_year.iter().map(|(y, a, b)| format!("{y} {:.1}%", 100.0 * (1.0 - b / a))).collect::<Vec<_>>().join("、"));
    println!("  5 組的 t：{}", groups.iter().map(|t| format!("{t:.2}")).collect::<Vec<_>>().join("、"));
    println!("  第 20 天落在灰色範圍裡：{:.1}% → {:.1}%", 100.0 * c0, 100.0 * c1);
    println!("五個條件 {gates:?} → {}", if passed { "過了" } else { "沒過" });
    let v = json!({"plan": "docs/preregistration/stock_vol_options.md", "way": way, "rows": test.len(), "months": months, "last": last, "error": [e0, e1], "diff": d, "t": t, "nth": nth, "bar": bar,
        "fake_t": fake_t, "halves": halves, "by_year": by_year, "groups_t": groups, "cover": [c0, c1], "gates": gates, "passed": passed});
    std::fs::write(&out, serde_json::to_string_pretty(&v)?)?;
    trials::append(dir, &Trial {
        at: chrono::Local::now().format("%F %H:%M").to_string(),
        core: trials::STOCK.into(),
        exam: "灰色範圍（選擇權）".into(),
        kind: "檢驗".into(),
        what: format!("每檔股票之後 20 天的波動，加上臺指選擇權認為會震多大（λ {}、{}）", way.shrink, if way.linked { "照連動的程度" } else { "每檔一樣" }),
        tried: 6,
        diff: Some(d),
        t: Some(t),
        bar: Some(bar),
        fake_t: Some(fake_t),
        passed,
        note: format!("誤差 {e0:.5} → {e1:.5}"),
        late: false,
    })
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let path = |i: usize| a.get(i).map(PathBuf::from).context("少了檔案或資料夾");
    match a.first().map(String::as_str) {
        Some("walk") => walk(&path(1)?, &path(2)?),
        Some("dev") => dev(&path(1)?, &path(2)?),
        Some("look") => look(&path(1)?, &path(2)?),
        Some("exam") => exam(&path(1)?, &path(2)?, &path(3)?),
        _ => bail!("walk、dev、exam"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(k: usize) -> f64 {
        let x = (k as f64 * 12.9898).sin() * 43758.5453;
        x - x.floor() - 0.5
    }

    /// 60 檔、2013–2016 年：實際＝現在說的＋選擇權線索的一半＋雜訊
    fn made() -> Panel {
        let dates: Vec<NaiveDate> = NaiveDate::from_ymd_opt(2013, 1, 1).unwrap().iter_days().take_while(|d| d.year() < 2017).filter(|d| d.weekday().num_days_from_monday() < 5).collect();
        let n = dates.len();
        let clue = |i: usize| (i as f64 / 90.0).sin() * 0.4;
        let mut rows = Vec::new();
        let mut days = Vec::new();
        for i in 0..n {
            let olds: Vec<f64> = (0..60).map(|k| -1.0 + 0.3 * noise(i * 60 + k)).collect();
            let reals: Vec<f64> = (0..60).map(|k| olds[k] + 0.5 * clue(i) + 0.2 * noise(i * 77 + k + 5)).collect();
            days.push(Day { old: mean(olds.iter().copied()), known: Some((mean(olds.iter().copied()).unwrap(), mean(reals.iter().copied()).unwrap())) });
            rows.extend((0..60).map(|k| Row { day: i, old: olds[k], real: Some(reals[k]), part: 1.0, r20: None }));
        }
        let x: Vec<Option<[f64; 2]>> = (0..n).map(|i| Some([noise(i * 3), clue(i)])).collect();
        Panel { fake: (0..n).map(|i| Some([noise(i * 5), noise(i * 7 + 1)])).collect(), x, dates, rows, days }
    }

    #[test]
    fn the_clue_helps_and_a_fake_one_does_not() {
        let p = made();
        let way = Way { shrink: 30.0, linked: false };
        let (new, fake) = (answer(&p, &p.x, way, 2015, 2016), answer(&p, &p.fake, way, 2015, 2016));
        let (old, better) = (error(&p, |i| p.rows[i].old, 2015, 2016), error(&p, |i| new[i], 2015, 2016));
        assert!(better < 0.5 * old, "{old} → {better}");
        assert!(compare(&p, &new, years(&p, 2015, 2016)).1 > 3.0);
        assert!(compare(&p, &fake, years(&p, 2015, 2016)).1 < 2.0);
        // 2013–2014 年還沒有學到東西：照舊
        assert!((0..p.rows.len()).filter(|&i| years(&p, 2013, 2014)(i)).all(|i| new[i] == p.rows[i].old));
    }

    /// 那一年和截止日以後的答案怎麼改，說的都不會變
    #[test]
    fn answers_that_come_later_do_not_matter() {
        let way = Way { shrink: 300.0, linked: true };
        let mut p = made();
        let before = answer(&p, &p.x, way, 2015, 2015);
        let cut = p.dates.partition_point(|d| d.year() < 2015) - sv::PURGE as usize;
        p.days[cut..].iter_mut().for_each(|d| d.known = Some((0.0, 9.0)));
        assert_eq!(answer(&p, &p.x, way, 2015, 2015), before);
        p.days[cut - 1].known = Some((0.0, 9.0));
        assert_ne!(answer(&p, &p.x, way, 2015, 2015), before, "截止日前一天的有算到");
    }
}

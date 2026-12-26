//! 盤中波動＋選擇權價格的考試（docs/preregistration/market_intraday_vol.md，2026-12-24 看成績以前寫好）。
//! 用法：market_intraday_vol clues <期交所選擇權 CSV 的資料夾>… --db data/fincial.db --out <檔案>
//!       market_intraday_vol dev  <檔案> --db data/fincial.db                    （只看 2013–2018 年，挑線索和力道）
//!       market_intraday_vol exam <檔案> --db data/fincial.db --question A|B|C   （2019 年起，每個問題只跑一次）
//! 第四題 D：全市場的買賣單（docs/preregistration/market_orders.md，2026-12-26 看成績以前寫好），考法一樣：
//!       market_intraday_vol orders --db data/fincial.db --out <檔案>；dev、exam 加 --question D；--dir 是成績和帳本放哪裡
use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::bigmove::{self, Side};
use fincial_app::extra::{self, intraday};
use fincial_app::trials;
use fincial_features::next5::{self, HORIZON};
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use serde::{Deserialize, Serialize};

use fincial_app::marketvol::fix::{Fix, Kind};
use fincial_app::marketvol::options::{self, Quote};
use fincial_app::marketvol::{self, CARRY, YEAR};

const NAMES: [&str; 6] = ["iv5", "iv20", "skew", "rv1", "rv5", "rv22"];
/// 四組線索
const SETS: [(&str, &[usize]); 4] = [("選擇權", &[0, 1]), ("盤中波動", &[3, 4, 5]), ("兩種都看", &[0, 1, 3, 4, 5]), ("全部", &[0, 1, 2, 3, 4, 5])];
const STRENGTH: [f64; 3] = [3.0, 30.0, 300.0];
/// D：買賣單的線索，每一種看今天和最近 5 天平均
const ORDER_NAMES: [&str; 6] = ["筆數", "筆數 5 天", "大小", "大小 5 天", "尾盤", "尾盤 5 天"];
const ORDER_SETS: [(&str, &[usize]); 4] = [("筆數", &[0, 1]), ("大小", &[2, 3]), ("尾盤", &[4, 5]), ("全部", &[0, 1, 2, 3, 4, 5])];
/// D 是帳本裡大盤的第幾次檢驗：第一關的門檻照這個拉高
const ORDER_TRIAL: usize = 32;
/// 和自己前幾個交易日比
const OWN: usize = 60;
/// 13:00 是第幾個時間點（09:00 起每 5 分鐘）
const LATE: usize = 48;
/// 假考生看的是幾個交易日以前的線索
const FAKE_LAG: usize = 250;
const DRAWS: usize = 5000;

#[derive(Serialize, Deserialize)]
struct Clues {
    dates: Vec<NaiveDate>,
    v: Vec<[Option<f64>; 6]>,
}

// ---------------------------------------------------------------- 線索

fn clues(dirs: &[PathBuf], db: &str, out: &str) -> Result<()> {
    let store = SqliteStorage::open(db)?;
    let dates: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().filter(|b| b.volume > 0).map(|b| b.date).filter(|d| d.year() >= 2009).collect();
    // 盤中
    let con = extra::open(&fincial_app_dir(db))?;
    let day: BTreeMap<NaiveDate, f64> = intraday::load(&con, intraday::TAIEX)?
        .into_iter()
        .filter_map(|(d, v)| {
            let v: Vec<f64> = v.into_iter().map(f64::from).filter(|x| x.is_finite() && *x > 0.0).collect();
            (v.len() >= 40).then(|| (d, v.windows(2).map(|w| (w[1] / w[0]).ln().powi(2)).sum::<f64>()))
        })
        .collect();
    let rv: Vec<Option<f64>> = dates.iter().map(|d| day.get(d).copied()).collect();
    let mean = |i: usize, n: usize| -> Option<f64> {
        let w = &rv[(i + 1).checked_sub(n)?..=i];
        let v: Vec<f64> = w.iter().flatten().copied().collect();
        // 少數幾天沒有資料時用有的平均，至少要八成
        (v.len() * 5 >= n * 4).then(|| 0.5 * (v.iter().sum::<f64>() / v.len() as f64 * YEAR).ln())
    };
    // 選擇權
    let mut files: Vec<PathBuf> = dirs
        .iter()
        .flat_map(|d| fs::read_dir(d).into_iter().flatten().flatten().map(|e| e.path()))
        .filter(|p| p.file_name().is_some_and(|n| { let n = n.to_string_lossy(); n.contains("opt") && n.ends_with(".csv") && !n.starts_with("large") }))
        .collect();
    files.sort();
    let quotes: Vec<Quote> = std::thread::scope(|s| {
        let h: Vec<_> = files.chunks(files.len().div_ceil(6).max(1)).map(|c| s.spawn(move || c.iter().flat_map(|p| options::parse(&fs::read(p).expect("讀檔"), "TXO")).collect::<Vec<_>>())).collect();
        h.into_iter().flat_map(|h| h.join().expect("讀檔")).collect()
    });
    let end = quotes.iter().map(|q| q.date).max().context("沒有選擇權的資料")?;
    println!("加權指數 {}～{}；盤中 {} 天；選擇權 {} 個檔、{} 列，到 {end}", dates[0], dates[dates.len() - 1], day.len(), files.len(), quotes.len());
    let curves = marketvol::implied(&quotes, &dates, &marketvol::closed_days(&fincial_app_dir(db)));
    let mut v: Vec<[Option<f64>; 6]> = dates
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let c = curves.get(d);
            [c.map(|c| c[0]), c.map(|c| c[1]), c.map(|c| c[2]), mean(i, 1), mean(i, 5), mean(i, 22)]
        })
        .collect();
    for (j, name) in NAMES.iter().enumerate() {
        let have = v.iter().filter(|x| x[j].is_some()).count();
        let (mut keep, mut age, mut carried) = (None, 0, 0);
        for x in &mut v {
            if x[j].is_some() {
                (keep, age) = (x[j], 0);
            } else {
                age += 1;
                if age <= CARRY && keep.is_some() {
                    x[j] = keep;
                    carried += 1;
                }
            }
        }
        let first = v.iter().position(|x| x[j].is_some()).map(|i| dates[i]);
        let mut s: Vec<f64> = v.iter().filter_map(|x| x[j]).collect();
        s.sort_by(f64::total_cmp);
        let q = |p: f64| s.get((p * s.len().saturating_sub(1) as f64) as usize).copied().unwrap_or(f64::NAN);
        println!("  {name:<5} {have} 天有（{} 起），沿用 {carried} 天；1%／中間／99%：{:.3}／{:.3}／{:.3}", first.map_or(String::new(), |d| d.to_string()), q(0.01), q(0.5), q(0.99));
    }
    fs::write(out, serde_json::to_vec(&Clues { dates, v })?)?;
    Ok(())
}

/// D 的線索：買賣單的筆數、大小、尾盤，減自己前 60 天的平均、除以標準差；今天的和最近 5 天平均
fn orders(db: &str, out: &str) -> Result<()> {
    let store = SqliteStorage::open(db)?;
    let dates: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().filter(|b| b.volume > 0).map(|b| b.date).filter(|d| d.year() >= 2005).collect();
    let con = extra::open(&fincial_app_dir(db))?;
    let table = |k: usize| -> Result<HashMap<NaiveDate, Vec<f32>>> { Ok(intraday::load(&con, intraday::ORDERS[k])?.into_iter().collect()) };
    let (bn, bv, an, av) = (table(0)?, table(1)?, table(2)?, table(3)?);
    let raw: Vec<[Option<f64>; 3]> = dates
        .iter()
        .map(|d| {
            let at = |t: &HashMap<NaiveDate, Vec<f32>>, k: usize| t.get(d).map(|v| f64::from(v[k])).filter(|x| x.is_finite());
            let last = intraday::MARKS - 1;
            let ln = |a: Option<f64>, b: Option<f64>| Some((a.filter(|x| *x > 0.0)? / b.filter(|x| *x > 0.0)?).ln());
            let late = |t| Some(at(t, last)? - at(t, LATE)?);
            let n = ln(at(&bn, last), at(&an, last));
            [n, ln(at(&bv, last), at(&av, last)).zip(n).map(|(v, n)| v - n), ln(late(&bn), late(&an))]
        })
        .collect();
    let mut v = vec![[None; 6]; dates.len()];
    for j in 0..3 {
        let own: Vec<Option<f64>> = (0..dates.len())
            .map(|i| {
                let w: Vec<f64> = raw[i.checked_sub(OWN)?..i].iter().filter_map(|x| x[j]).collect();
                // 至少八成的日子有資料
                if w.len() * 5 < OWN * 4 {
                    return None;
                }
                let m = mean(w.iter().copied());
                let sd = (w.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (w.len() - 1) as f64).sqrt();
                (sd > 1e-9).then(|| Some((raw[i][j]? - m) / sd))?
            })
            .collect();
        for i in 0..dates.len() {
            v[i][2 * j] = own[i];
            v[i][2 * j + 1] = i.checked_sub(4).and_then(|a| own[a..=i].iter().copied().collect::<Option<Vec<f64>>>()).map(|w| mean(w.into_iter()));
        }
    }
    println!("買賣單 {}～{}（{} 天）", dates[0], dates[dates.len() - 1], dates.len());
    for (j, name) in ORDER_NAMES.iter().enumerate() {
        let mut s: Vec<f64> = v.iter().filter_map(|x| x[j]).collect();
        s.sort_by(f64::total_cmp);
        let q = |p: f64| s.get((p * s.len().saturating_sub(1) as f64) as usize).copied().unwrap_or(f64::NAN);
        println!("  {name:<6} {} 天有；1%／中間／99%：{:.2}／{:.2}／{:.2}", s.len(), q(0.01), q(0.5), q(0.99));
    }
    fs::write(out, serde_json::to_vec(&Clues { dates, v })?)?;
    Ok(())
}

fn names(question: char) -> [&'static str; 6] {
    if question == 'D' { ORDER_NAMES } else { NAMES }
}

fn sets(question: char) -> [(&'static str, &'static [usize]); 4] {
    if question == 'D' { ORDER_SETS } else { SETS }
}

/// 第一關的 t 要多少
fn bar(question: char) -> f64 {
    if question == 'D' { trials::bar(ORDER_TRIAL) } else { 2.5 }
}

fn fincial_app_dir(db: &str) -> PathBuf {
    Path::new(db).parent().map(Path::to_path_buf).unwrap_or_default()
}

// ---------------------------------------------------------------- 三個問題

/// 一個問題的一種答案（C 有漲、跌兩種）
struct Task {
    kind: Kind,
    /// 幾個交易日後才知道答案
    horizon: usize,
    dates: Vec<NaiveDate>,
    /// 現在的做法說的（機會或波動）、實際、平常的比例（B 沒有）
    old: Vec<f64>,
    y: Vec<f64>,
    base: Vec<f64>,
    /// B：之後 20 天的對數漲跌（看有沒有落在範圍裡）
    ret: Vec<f64>,
}

fn tasks(db: &str, question: char) -> Result<Vec<Task>> {
    let store = SqliteStorage::open(db)?;
    let inp = fincial_app::next5::inputs(&store)?;
    let pos: HashMap<NaiveDate, usize> = inp.dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    Ok(match question {
        'A' => {
            let said = next5::walk_forward_big(&inp, 2010);
            let mut t = Task { kind: Kind::Chance, horizon: HORIZON, dates: vec![], old: vec![], y: vec![], base: vec![], ret: vec![] };
            for i in 0..inp.dates.len().saturating_sub(HORIZON) {
                let Some(b) = said[i] else { continue };
                t.dates.push(inp.dates[i]);
                t.old.push(b.p);
                t.base.push(b.base);
                t.y.push(f64::from(u8::from(next5::big_move(&inp.close[i..=i + HORIZON]))));
            }
            vec![t]
        }
        'B' => {
            let mut t = Task { kind: Kind::Width, horizon: 20, dates: vec![], old: vec![], y: vec![], base: vec![], ret: vec![] };
            let mut said: BTreeMap<NaiveDate, f64> = BTreeMap::new();
            store.for_each_risk_prediction("risk-v1-walkforward", "market", &mut |date, id, metric, v| {
                if id == "TAIEX" && metric == "pred_vol_20" {
                    said.insert(date, v);
                }
            })?;
            for (d, s) in said {
                let Some(&i) = pos.get(&d) else { continue };
                if i + 20 >= inp.close.len() || s <= 0.0 {
                    continue;
                }
                let r: Vec<f64> = inp.close[i..=i + 20].windows(2).map(|w| w[1] / w[0] - 1.0).collect();
                let m = r.iter().sum::<f64>() / 20.0;
                let vol = (r.iter().map(|x| (x - m).powi(2)).sum::<f64>() / 19.0 * YEAR).sqrt();
                t.dates.push(d);
                t.old.push(s);
                t.y.push(vol);
                t.ret.push((inp.close[i + 20] / inp.close[i]).ln());
            }
            vec![t]
        }
        'C' => [Side::Down, Side::Up]
            .into_iter()
            .map(|side| {
                let v = bigmove::walk_forward(Path::new(db), side, 2010)?;
                Ok(Task {
                    kind: Kind::Chance,
                    horizon: 10,
                    dates: v.iter().map(|x| x.date).collect(),
                    old: v.iter().map(|x| x.p).collect(),
                    y: v.iter().map(|x| x.y).collect(),
                    base: v.iter().map(|x| x.base).collect(),
                    ret: vec![],
                })
            })
            .collect::<Result<_>>()?,
        'D' => {
            let said = next5::walk_forward_spec(&inp, 2010, next5::FIVE);
            let one = |up: bool| {
                let mut t = Task { kind: Kind::Chance, horizon: HORIZON, dates: vec![], old: vec![], y: vec![], base: vec![], ret: vec![] };
                for i in 0..inp.dates.len().saturating_sub(HORIZON) {
                    let Some(w) = said[i] else { continue };
                    let r = inp.close[i + HORIZON] / inp.close[i] - 1.0;
                    t.dates.push(inp.dates[i]);
                    t.old.push(if up { w.up } else { w.down });
                    t.base.push(if up { w.base_up } else { w.base_down });
                    t.y.push(f64::from(u8::from(if up { r >= next5::THRESHOLD } else { r <= -next5::THRESHOLD })));
                    t.ret.push(r);
                }
                t
            };
            vec![one(true), one(false)]
        }
        _ => bail!("問題只有 A、B、C、D"),
    })
}

/// 新做法在 `from`～`to` 年每天說的；線索不齊的日子照舊
fn answer(t: &Task, clues: &Clues, lag: usize, set: &[usize], strength: f64, from: i32, to: i32) -> Vec<f64> {
    let at: HashMap<NaiveDate, usize> = clues.dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let x: Vec<Option<Vec<f64>>> = t
        .dates
        .iter()
        .map(|d| {
            let i = at.get(d)?.checked_sub(lag)?;
            set.iter().map(|&j| clues.v[i][j]).collect()
        })
        .collect();
    let mut out = t.old.clone();
    for y in from..=to {
        // 答案在那年以前就知道的日子
        let mut train: Vec<usize> = (0..t.dates.len()).filter(|&i| t.dates[i].year() < y).collect();
        train.truncate(train.len().saturating_sub(t.horizon));
        train.retain(|&i| x[i].is_some());
        if train.len() < 500 {
            continue;
        }
        let row = |i: usize| x[i].as_deref().expect("已篩選");
        let fix = Fix::learn(t.kind, &train.iter().map(|&i| (t.old[i], row(i), t.y[i])).collect::<Vec<_>>(), strength);
        for i in (0..t.dates.len()).filter(|&i| t.dates[i].year() == y && x[i].is_some()) {
            out[i] = fix.apply(t.old[i], row(i));
        }
    }
    out
}

/// 每天的誤差（同一天幾種答案加起來）
fn errors(ts: &[Task], said: &[Vec<f64>]) -> BTreeMap<NaiveDate, f64> {
    let mut m: BTreeMap<NaiveDate, (f64, usize)> = BTreeMap::new();
    for (t, p) in ts.iter().zip(said) {
        for i in 0..t.dates.len() {
            let e = m.entry(t.dates[i]).or_default();
            e.0 += t.kind.error(p[i], t.y[i]);
            e.1 += 1;
        }
    }
    m.into_iter().filter(|x| x.1.1 == ts.len()).map(|(d, x)| (d, x.0)).collect()
}

fn mean(v: impl Iterator<Item = f64>) -> f64 {
    let (s, n) = v.fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    s / n
}

/// 每個月平均一次（現在的誤差 − 新的誤差）的差距和 t（前後兩個月的相關算進去）
fn compare(old: &BTreeMap<NaiveDate, f64>, new: &BTreeMap<NaiveDate, f64>, from: i32, to: i32) -> (f64, f64, Vec<f64>) {
    let mut by: BTreeMap<(i32, u32), Vec<f64>> = BTreeMap::new();
    for (d, o) in old.iter().filter(|x| (from..=to).contains(&x.0.year())) {
        by.entry((d.year(), d.month())).or_default().push(o - new[d]);
    }
    let m: Vec<f64> = by.values().map(|v| mean(v.iter().copied())).collect();
    let n = m.len() as f64;
    let a = mean(m.iter().copied());
    let c = |k: usize| (k..m.len()).map(|i| (m[i] - a) * (m[i - k] - a)).sum::<f64>() / n;
    let var = c(0) + 2.0 * (2.0 / 3.0 * c(1) + 1.0 / 3.0 * c(2));
    (a, a / (var.max(1e-300) / n).sqrt(), m)
}

fn sure(m: &[f64]) -> f64 {
    let mut seed = 20_261_224u64;
    let mut draw = |n: usize| {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        ((seed >> 33) as usize) % n
    };
    (0..DRAWS).filter(|_| (0..m.len()).map(|_| m[draw(m.len())]).sum::<f64>() > 0.0).count() as f64 / DRAWS as f64
}

fn span(e: &BTreeMap<NaiveDate, f64>, from: i32, to: i32) -> f64 {
    mean(e.iter().filter(|x| (from..=to).contains(&x.0.year())).map(|x| *x.1))
}

#[derive(Serialize, Deserialize, Clone)]
struct Choice {
    question: char,
    set: usize,
    strength: f64,
}

fn dev(file: &str, db: &str, questions: &str) -> Result<()> {
    let clues: Clues = serde_json::from_slice(&fs::read(file)?)?;
    let mut picks = Vec::new();
    for q in questions.chars() {
        let sets = sets(q);
        let ts = tasks(db, q)?;
        let old = errors(&ts, &ts.iter().map(|t| t.old.clone()).collect::<Vec<_>>());
        let base = span(&old, 2013, 2018);
        println!("{q}：現在的誤差 {base:.5}（2013–2018，{} 天）", old.keys().filter(|d| (2013..=2018).contains(&d.year())).count());
        let mut best: Option<(f64, usize, f64)> = None;
        // 線索少的、縮得多的先看，後面的要好 0.1% 以上才換
        for (k, (name, set)) in sets.iter().enumerate() {
            for s in STRENGTH.iter().rev() {
                let new = errors(&ts, &ts.iter().map(|t| answer(t, &clues, 0, set, *s, 2013, 2018)).collect::<Vec<_>>());
                let e = span(&new, 2013, 2018);
                let (_, t, m) = compare(&old, &new, 2013, 2018);
                println!("  {name:<6} λ {s:<4} 誤差 {e:.5}（少 {:.2}%）t {t:.2}，{} 個月裡 {} 個月比較好", (1.0 - e / base) * 100.0, m.len(), m.iter().filter(|x| **x > 0.0).count());
                if best.is_none_or(|b| e < b.0 * 0.999) {
                    best = Some((e, k, *s));
                }
            }
        }
        let (e, k, s) = best.context("沒有結果")?;
        println!("  → 挑「{}」λ {s}（少 {:.2}%）", sets[k].0, (1.0 - e / base) * 100.0);
        if q == 'D' && e >= base {
            println!("  沒有一種比現在準：到此為止，不看 2019 年以後");
            continue;
        }
        picks.push(Choice { question: q, set: k, strength: s });
    }
    fs::write(Path::new(file).with_extension("choice.json"), serde_json::to_vec_pretty(&picks)?)?;
    Ok(())
}

fn exam(file: &str, dir: &Path, db: &str, question: char) -> Result<()> {
    let (paper, bar) = (if question == 'D' { "market_orders" } else { "market_intraday_vol" }, bar(question));
    let done = dir.join(if question == 'D' { "market_orders.json".to_string() } else { format!("market_intraday_vol_{question}.json") });
    ensure!(!done.exists(), "{question} 已經考過了：{}", done.display());
    let clues: Clues = serde_json::from_slice(&fs::read(file)?)?;
    let picks: Vec<Choice> = serde_json::from_slice(&fs::read(Path::new(file).with_extension("choice.json")).context("先跑 dev")?)?;
    let c = picks.iter().find(|c| c.question == question).context("沒有這個問題")?;
    let (name, set) = sets(question)[c.set];
    let ts = tasks(db, question)?;
    let said = |lag: usize, to: i32| ts.iter().map(|t| answer(t, &clues, lag, set, c.strength, 2019, to)).collect::<Vec<_>>();
    let old = errors(&ts, &ts.iter().map(|t| t.old.clone()).collect::<Vec<_>>());
    let (new, fake) = (said(0, 2022), said(FAKE_LAG, 2022));
    let (en, ef) = (errors(&ts, &new), errors(&ts, &fake));
    let (o1, n1) = (span(&old, 2019, 2022), span(&en, 2019, 2022));
    let (d1, t1, _) = compare(&old, &en, 2019, 2022);
    let (_, tf, _) = compare(&old, &ef, 2019, 2022);
    println!("{question}（{name}，λ {}）2019–2022：誤差 {o1:.5} → {n1:.5}（少 {:.2}%），t {t1:.2}（要 {bar:.2}）；假考生 t {tf:.2}", c.strength, (1.0 - n1 / o1) * 100.0);
    let mut out = serde_json::json!({"rule": format!("docs/preregistration/{paper}.md"), "at": chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        "問題": question.to_string(), "線索": set.iter().map(|&j| names(question)[j]).collect::<Vec<_>>(), "力道": c.strength,
        "第一關": {"現在": o1, "新的": n1, "差": d1, "t": t1, "假考生 t": tf}});
    ensure!(tf < bar, "假考生也過關：考試有問題，全部作廢");
    let mut passed = n1 < o1 && t1 >= bar;
    if passed {
        let new = said(0, 2026);
        let en = errors(&ts, &new);
        let (o2, n2) = (span(&old, 2023, 2026), span(&en, 2023, 2026));
        let (d2, t2, m) = compare(&old, &en, 2023, 2026);
        let p = sure(&m);
        println!("  2023 起：誤差 {o2:.5} → {n2:.5}（少 {:.2}%），t {t2:.2}，把握 {:.1}%（要 90%）", (1.0 - n2 / o2) * 100.0, p * 100.0);
        let (ok, text) = matches(question, &ts, &new);
        println!("  說的要對得上：{text} → {}", if ok { "過" } else { "沒過" });
        out["第二關"] = serde_json::json!({"現在": o2, "新的": n2, "差": d2, "t": t2, "把握": p});
        out["對得上"] = serde_json::json!({"說明": text, "過": ok});
        passed = n2 < o2 && p >= 0.9 && ok;
    } else {
        println!("  第一關沒過，不看 2023 年以後");
    }
    out["過關"] = passed.into();
    println!("  → {}", if passed { "過關" } else { "沒過關" });
    fs::write(&done, serde_json::to_vec_pretty(&out)?)?;
    trials::append(dir, &trials::Trial {
        at: chrono::Local::now().format("%Y-%m-%d %H:%M").to_string(),
        core: trials::MARKET.into(),
        exam: "檢驗".into(),
        kind: "檢驗".into(),
        what: match question {
            'A' => format!("盤中波動＋選擇權價格（{name}）：會不會大動"),
            'B' => format!("盤中波動＋選擇權價格（{name}）：之後 20 天的漲跌範圍"),
            'C' => format!("盤中波動＋選擇權價格（{name}）：兩週大漲、大跌預警"),
            _ => format!("全市場的買賣單（{name}）：5 天漲、跌超過 2%"),
        },
        tried: 12,
        diff: Some(d1),
        t: Some(t1),
        bar: Some(bar),
        fake_t: Some(tf),
        passed,
        note: format!("2019–2022 誤差少 {:.2}%", (1.0 - n1 / o1) * 100.0),
        late: false,
    })?;
    Ok(())
}

/// 第三關：說的要和實際對得上（2019 年起合起來）
fn matches(question: char, ts: &[Task], new: &[Vec<f64>]) -> (bool, String) {
    let t = &ts[0];
    let rows: Vec<usize> = (0..t.dates.len()).filter(|&i| t.dates[i].year() >= 2019).collect();
    match question {
        'A' => {
            let gap = |p: &[f64]| {
                let share = |f: &dyn Fn(f64) -> bool| mean(rows.iter().filter(|&&i| f(p[i] - t.base[i])).map(|&i| t.y[i]));
                (share(&|e| e >= 0.05), share(&|e| e <= -0.05))
            };
            let (a, b) = (gap(&t.old), gap(&new[0]));
            (
                (b.0 - b.1) >= (a.0 - a.1) - 0.02,
                format!("說容易大動／平靜 → 真的大動：現在 {:.1}%／{:.1}%，新的 {:.1}%／{:.1}%", a.0 * 100.0, a.1 * 100.0, b.0 * 100.0, b.1 * 100.0),
            )
        }
        'B' => {
            let inside = |p: &[f64]| mean(rows.iter().map(|&i| f64::from(u8::from(t.ret[i].abs() <= 0.674_489_75 * p[i] * (20.0f64 / YEAR).sqrt()))));
            let (a, b) = (inside(&t.old), inside(&new[0]));
            ((b - 0.5).abs() <= (a - 0.5).abs() + 0.02, format!("落在灰色範圍（應該 50%）：現在 {:.1}%，新的 {:.1}%", a * 100.0, b * 100.0))
        }
        'D' => {
            // 分辨漲跌的本事：漲的機會比平常多多少 − 跌的機會比平常多多少
            let edge = |up: &[f64], down: &[f64]| -> Vec<f64> { rows.iter().map(|&i| next5::market_edge(up[i], down[i], ts[0].base[i], ts[1].base[i])).collect() };
            let rose: Vec<bool> = rows.iter().map(|&i| t.ret[i] > 0.0).collect();
            let (a, b) = (auc(&edge(&ts[0].old, &ts[1].old), &rose), auc(&edge(&new[0], &new[1]), &rose));
            (b >= a + 0.01, format!("分辨 5 天後漲跌的本事（0.5＝丟銅板）：現在 {a:.3}，新的 {b:.3}"))
        }
        _ => {
            let v: Vec<(f64, f64)> = ts.iter().zip(new).map(|(t, p)| { let r: Vec<usize> = (0..t.dates.len()).filter(|&i| t.dates[i].year() >= 2019).collect(); (mean(r.iter().map(|&i| p[i])), mean(r.iter().map(|&i| t.y[i]))) }).collect();
            (v.iter().all(|x| (x.0 - x.1).abs() < 0.03), format!("說的／實際：大跌 {:.1}%／{:.1}%，大漲 {:.1}%／{:.1}%", v[0].0 * 100.0, v[0].1 * 100.0, v[1].0 * 100.0, v[1].1 * 100.0))
        }
    }
}

/// 隨便挑一個漲的日子和一個跌的日子，漲的那天分數比較高的機會（一樣高算一半）
fn auc(score: &[f64], yes: &[bool]) -> f64 {
    let mut o: Vec<usize> = (0..score.len()).collect();
    o.sort_by(|a, b| score[*a].total_cmp(&score[*b]));
    let (mut sum, mut i) = (0.0, 0);
    while i < o.len() {
        let same = o[i..].iter().take_while(|k| score[**k] == score[o[i]]).count();
        let rank = i as f64 + (same as f64 + 1.0) / 2.0;
        sum += rank * o[i..i + same].iter().filter(|k| yes[**k]).count() as f64;
        i += same;
    }
    let n = yes.iter().filter(|y| **y).count() as f64;
    (sum - n * (n + 1.0) / 2.0) / (n * (yes.len() as f64 - n))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |n: &str| args.iter().position(|a| a == n).and_then(|i| args.get(i + 1)).cloned();
    let plain: Vec<&String> = args.iter().enumerate().filter(|(i, a)| !a.starts_with("--") && (*i == 0 || !args[i - 1].starts_with("--"))).map(|x| x.1).collect();
    let db = flag("--db").unwrap_or_else(|| "data/fincial.db".into());
    match plain.first().map(|s| s.as_str()) {
        Some("clues") => clues(&plain[1..].iter().map(PathBuf::from).collect::<Vec<_>>(), &db, &flag("--out").context("--out")?),
        Some("orders") => orders(&db, &flag("--out").context("--out")?),
        Some("dev") => dev(plain.get(1).context("檔案")?, &db, &flag("--question").unwrap_or_else(|| "ABC".into())),
        Some("exam") => exam(plain.get(1).context("檔案")?, &flag("--dir").map_or_else(|| fincial_app_dir(&db), PathBuf::from), &db, flag("--question").and_then(|q| q.chars().next()).context("--question")?),
        _ => bail!("用法：clues／orders／dev／exam"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn telling_up_from_down() {
        assert_eq!(auc(&[0.1, 0.4, 0.2, 0.9], &[false, true, false, true]), 1.0);
        assert_eq!(auc(&[0.5; 4], &[false, true, false, true]), 0.5);
        assert!((auc(&[3.0, 1.0, 2.0, 2.0], &[false, true, true, false]) - 0.125).abs() < 1e-12);
        assert!((bar('D') - 3.163).abs() < 1e-3 && bar('A') == 2.5);
    }

    #[test]
    fn months_are_compared_not_days() {
        let d = |m: u32, k: u32| NaiveDate::from_ymd_opt(2019, m, k).unwrap();
        let old: BTreeMap<_, _> = (1..=12).flat_map(|m| (1..=20).map(move |k| (d(m, k), 0.25 + 0.01 * f64::from(m % 2)))).collect();
        let new: BTreeMap<_, _> = old.keys().map(|k| (*k, 0.24)).collect();
        let (a, t, m) = compare(&old, &new, 2019, 2022);
        assert!((a - 0.015).abs() < 1e-12 && m.len() == 12 && t > 5.0);
        assert!(sure(&m) > 0.999);
        assert_eq!(compare(&old, &old, 2019, 2022).0, 0.0);
    }
}

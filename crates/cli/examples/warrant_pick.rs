//! 同一檔股票有好幾張權證，挑哪一張最便宜（docs/preregistration/warrant_pick.md；只跑一次）。
//!
//! 用法：`warrant_pick 資料庫 warrants_top.json 結果.json`

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_app::shape::open;
use fincial_app::stockrank::data::par;
use fincial_app::stockturn::pattern::Returns;
use fincial_app::warrantjob::{H, MAX_MONEY, MAX_SPREAD, MIN_DAYS, MIN_VOLUME, VOL_BAND, Warrant};
use fincial_app::warrantjob::bs::delta;
use fincial_app::warrantjob::dist::Dist;
use fincial_app::warrantjob::score::{lexsort_desc, rate};
use serde_json::{Value, json};

/// 賣價至少幾元
const CHEAP: f64 = 0.2;
/// 放幾個交易日
const HOLDS: [usize; 2] = [5, 10];
/// 賣的那天沒有買價，最多往後幾個交易日
const LATE: usize = 3;
const WAYS: [&str; 5] = ["現在", "A 模擬花費最少", "B 價差最小", "C 隱含波動率最低", "D 成交最多"];
/// 名單以前的平均（2016～2026 年一個月 20 個交易日）：看好、不看好
const LIST: [f64; 2] = [0.024, -0.007];

/// 一天、一檔股票、一邊：五種挑法各挑到哪一張，和可以挑的全部
struct Case {
    day: usize,
    sid: String,
    call: bool,
    legs: Vec<usize>,
    pick: [usize; 5],
}

fn main() -> Result<()> {
    let a: Vec<String> = std::env::args().skip(1).collect();
    ensure!(a.len() == 3, "用法：warrant_pick 資料庫 warrants_top.json 結果.json");
    ensure!(!Path::new(&a[2]).exists(), "{} 已經有了：這個考試只跑一次", a[2]);
    let db = open(Path::new(&a[0]))?;
    // 真的報價，一天一天
    let mut days: Vec<NaiveDate> = Vec::new();
    let mut quotes: Vec<HashMap<String, Warrant>> = Vec::new();
    let mut st = db.prepare(
        "SELECT date, code, stock_id, type, strike, ratio, last_day, spot, bid, ask, iv_bid, iv_ask, volume FROM warrant_quotes WHERE date >= '2026-12-01' AND date <= '2026-12-24' ORDER BY date, code",
    )?;
    let mut rows = st.query([])?;
    while let Some(r) = rows.next()? {
        let day: NaiveDate = r.get::<_, String>(0)?.parse()?;
        if days.last() != Some(&day) {
            days.push(day);
            quotes.push(HashMap::new());
        }
        let f = |k: usize| -> Result<f64> { Ok(r.get::<_, Option<f64>>(k)?.unwrap_or(f64::NAN)) };
        let (code, kind, last): (String, String, NaiveDate) = (r.get(1)?, r.get(3)?, r.get::<_, String>(6)?.parse()?);
        let (k, s, call) = (f(4)?, f(7)?, kind == "認購");
        let w: Warrant = serde_json::from_value(json!({
            "code": code, "name": "", "kind": kind, "call": call, "category": "", "note": "", "underlying": "", "ex": "", "stock_id": r.get::<_, String>(2)?,
            "k": k, "ratio": f(5)?, "last_day": last, "s": s, "money": if call { s / k - 1.0 } else { k / s - 1.0 }, "t": (last - day).num_days() as f64 / 365.0,
            "in_model": true, "reason": null,
        }))
        .context("權證的欄位")?;
        let w = Warrant { bid: f(8)?, ask: f(9)?, iv_bid: f(10)?, iv_ask: f(11)?, volume: f(12)?, ..w };
        quotes.last_mut().expect("剛加的").insert(code, w);
    }
    println!("真的報價 {} 天（{} → {}）", days.len(), days[0], days[days.len() - 1]);

    let vol = |day: NaiveDate| -> Result<HashMap<String, f64>> {
        let mut st = db.prepare("SELECT id, value FROM risk_predictions WHERE date = ?1 AND scope IN ('stock', 'range') AND metric = 'pred_vol_20' ORDER BY scope")?;
        let v = st.query_map([day.to_string()], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)))?.collect::<Result<_, _>>()?;
        Ok(v)
    };
    let vols: Vec<HashMap<String, f64>> = days.iter().map(|d| vol(*d)).collect::<Result<_>>()?;

    // 股價的震幅：只用 2026 年 10 月以前開始的（最晚 11 月下旬就知道答案）
    let mut past: Vec<(f64, f64, i32)> = Vec::new();
    {
        let mut st = db.prepare(
            "SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' AND metric = 'pred_vol_20' ORDER BY date, id",
        )?;
        let rows: Vec<(NaiveDate, String, f64)> = st
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)))?
            .map(|r| r.map_err(anyhow::Error::from).and_then(|(d, i, v)| Ok((d.parse()?, i, v))))
            .collect::<Result<_>>()?;
        let mut cal: Vec<NaiveDate> = rows.iter().map(|r| r.0).collect();
        cal.dedup();
        let mut ids: Vec<String> = rows.iter().map(|r| r.1.clone()).collect();
        ids.sort();
        ids.dedup();
        let rt = Returns::new_from(&db, &ids, &cal, "2014-12-01")?;
        let pos: HashMap<NaiveDate, usize> = cal.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        for (d, s, v) in rows.iter().filter(|r| r.0 < NaiveDate::from_ymd_opt(2026, 11, 1).expect("日期")) {
            let r = rt.hold(s, pos[d], H);
            if !r.is_nan() {
                past.push((*v, r, d.year() * 12 + d.month0() as i32));
            }
        }
    }
    println!("以前的漲跌 {} 筆", past.len());
    let shape = |v: f64| {
        let near: Vec<&(f64, f64, i32)> = past.iter().filter(|p| (p.0 - v).abs() <= VOL_BAND).collect();
        let m = near.iter().map(|p| p.1).sum::<f64>() / near.len() as f64;
        Dist { r: near.iter().map(|p| (p.1 - m).max(-0.99)).collect(), months: near.iter().map(|p| p.2).collect() }
    };

    // 可以挑的
    let ok = |w: &Warrant, day: NaiveDate| {
        (w.last_day - day).num_days() >= MIN_DAYS
            && w.money.abs() <= MAX_MONEY
            && w.bid > 0.0
            && w.ask >= CHEAP
            && w.ask / w.bid - 1.0 <= MAX_SPREAD
            && w.volume >= MIN_VOLUME
            && w.iv_bid > 0.0
            && w.iv_ask > 0.0
            && w.ratio > 0.0
    };
    let mut groups: Vec<(usize, String, bool, Vec<&Warrant>)> = Vec::new();
    for (i, q) in quotes.iter().enumerate() {
        let mut g: BTreeMap<(String, bool), Vec<&Warrant>> = BTreeMap::new();
        for w in q.values().filter(|w| ok(w, days[i])) {
            let sid = w.stock_id.clone().expect("都有標的");
            if vols[i].contains_key(&sid) {
                g.entry((sid, w.call)).or_default().push(w);
            }
        }
        for ((sid, call), mut legs) in g {
            legs.sort_by(|a, b| a.code.cmp(&b.code));
            groups.push((i, sid, call, legs));
        }
    }
    let exposure = |w: &Warrant| delta(w.s, w.k, w.t, (w.iv_bid + w.iv_ask) / 2.0, w.call).abs() * w.ratio * w.s;
    let least = |v: &[f64]| (0..v.len()).min_by(|a, b| v[*a].total_cmp(&v[*b])).expect("有得挑");
    let threads = 8;
    let rated = par(threads, &groups, || Ok(()), |(), (i, sid, _, legs)| {
        let v = rate(legs, &shape(vols[*i][sid]), sid, 0.0);
        let (f, m): (Vec<f64>, Vec<f64>) = v.iter().map(|x| (x.0, x.1)).unzip();
        let by = |g: &dyn Fn(usize) -> f64| least(&(0..legs.len()).map(g).collect::<Vec<_>>());
        Ok([
            lexsort_desc(&f, &m)[0],
            by(&|k| -m[k] * legs[k].ask / exposure(legs[k])),
            by(&|k| (legs[k].ask - legs[k].bid) / exposure(legs[k])),
            by(&|k| legs[k].iv_ask),
            by(&|k| -legs[k].volume),
        ])
    })?;
    let cases: Vec<Case> = groups
        .iter()
        .zip(&rated)
        .filter(|(g, _)| g.3.len() >= 2)
        .map(|(g, p)| Case { day: g.0, sid: g.1.clone(), call: g.2, legs: (0..g.3.len()).collect(), pick: *p })
        .collect();
    let of: HashMap<(usize, &str, bool), &Vec<&Warrant>> = groups.iter().map(|g| ((g.0, g.1.as_str(), g.2), &g.3)).collect();

    // 真的花了多少；賣不掉是 Err(true)，除權息、日子不夠是 Err(false)
    let cost = |i: usize, w: &Warrant, h: usize| -> std::result::Result<f64, bool> {
        if i + h >= days.len() {
            return Err(false);
        }
        for q in quotes.iter().take(days.len().min(i + h + LATE + 1)).skip(i + h) {
            let Some(x) = q.get(&w.code) else { continue };
            if (x.k - w.k).abs() > 1e-9 || (x.ratio - w.ratio).abs() > 1e-9 {
                return Err(false);
            }
            if x.bid > 0.0 && x.s > 0.0 {
                let d = delta(w.s, w.k, w.t, (w.iv_bid + w.iv_ask) / 2.0, w.call);
                return Ok((w.ask - x.bid + d * w.ratio * (x.s - w.s)) / (d.abs() * w.ratio * w.s));
            }
        }
        Err(true)
    };
    let half = |sid: &str| {
        let mut c = flate2::Crc::new();
        c.update(sid.as_bytes());
        c.sum() % 2
    };

    // 四格：（認購 5、認購 10、認售 5、認售 10）× 挑法 × 每檔股票的平均
    #[derive(Default, Clone)]
    struct Cell {
        by: BTreeMap<String, Vec<f64>>,
        diff: BTreeMap<String, Vec<f64>>,
        stuck: usize,
        tried: usize,
    }
    let run = |part: u32| -> Vec<Vec<Cell>> {
        let mut out = vec![vec![Cell::default(); WAYS.len() + 1]; 4];
        for c in cases.iter().filter(|c| half(&c.sid) == part) {
            let legs = of[&(c.day, c.sid.as_str(), c.call)];
            for (b, &h) in HOLDS.iter().enumerate() {
                if c.day + h >= days.len() {
                    continue;
                }
                let cell = usize::from(!c.call) * 2 + b;
                let each: Vec<_> = legs.iter().map(|w| cost(c.day, w, h)).collect();
                let now = each[c.pick[0]];
                for (k, &p) in c.pick.iter().enumerate() {
                    let x = &mut out[cell][k];
                    match each[p] {
                        Err(false) => continue,
                        Err(true) => {
                            x.tried += 1;
                            x.stuck += 1;
                        }
                        Ok(v) => {
                            x.tried += 1;
                            x.by.entry(c.sid.clone()).or_default().push(v);
                            if let Ok(n) = now {
                                x.diff.entry(c.sid.clone()).or_default().push(v - n);
                            }
                        }
                    }
                }
                let all: Vec<f64> = c.legs.iter().filter_map(|&k| each[k].ok()).collect();
                if !all.is_empty() {
                    out[cell][WAYS.len()].by.entry(c.sid.clone()).or_default().push(all.iter().sum::<f64>() / all.len() as f64);
                }
            }
        }
        out
    };
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let flat = |m: &BTreeMap<String, Vec<f64>>| -> Vec<f64> { m.values().map(|v| mean(v)).collect() };
    let show = |name: &str, r: &[Vec<Cell>]| -> Vec<f64> {
        println!("== {name}：每參與 100 元股票花幾元（認購 5 天、認購 10 天、認售 5 天、認售 10 天｜平均｜賣不掉）");
        (0..=WAYS.len())
            .map(|k| {
                let v: Vec<f64> = r.iter().map(|c| mean(&flat(&c[k].by))).collect();
                let (s, t) = r.iter().fold((0, 0), |a, c| (a.0 + c[k].stuck, a.1 + c[k].tried));
                let label = WAYS.get(k).copied().unwrap_or("（隨便挑一張）");
                println!("{label}：{}｜{:.3}｜{s}/{t}", v.iter().map(|x| format!("{:.3}", x * 100.0)).collect::<Vec<_>>().join("、"), mean(&v) * 100.0);
                mean(&v)
            })
            .collect()
    };
    let dev = run(0);
    println!("開發半：{} 檔", cases.iter().filter(|c| half(&c.sid) == 0).map(|c| &c.sid).collect::<std::collections::BTreeSet<_>>().len());
    let d = show("開發半", &dev);
    let best = (1..WAYS.len()).min_by(|a, b| d[*a].total_cmp(&d[*b])).expect("有四種");
    println!("開發半挑到：{}", WAYS[best]);

    let exam = run(1);
    println!("考試半：{} 檔（只看「現在」和「{}」）", cases.iter().filter(|c| half(&c.sid) == 1).map(|c| &c.sid).collect::<std::collections::BTreeSet<_>>().len(), WAYS[best]);
    let cells = |k: usize| -> Vec<f64> { exam.iter().map(|c| mean(&flat(&c[k].by))).collect() };
    let (now, new) = (cells(0), cells(best));
    // 配對相減：每檔股票四格的平均，再以股票為一群算 t
    let mut per: BTreeMap<&String, Vec<f64>> = BTreeMap::new();
    exam.iter().for_each(|c| c[best].diff.iter().for_each(|(s, v)| per.entry(s).or_default().push(mean(v))));
    let v: Vec<f64> = per.values().map(|v| mean(v)).collect();
    let sd = (v.iter().map(|x| (x - mean(&v)).powi(2)).sum::<f64>() / (v.len() - 1) as f64).sqrt();
    let t = -mean(&v) / (sd / (v.len() as f64).sqrt());
    let stuck = |k: usize| {
        let (s, n) = exam.iter().fold((0, 0), |a, c| (a.0 + c[k].stuck, a.1 + c[k].tried));
        s as f64 / n as f64
    };
    let less = 1.0 - mean(&new) / mean(&now);
    let checks = [less >= 0.10, t >= 3.0, now.iter().zip(&new).all(|(a, b)| b <= a), stuck(best) <= stuck(0) + 0.02];
    let text = |v: &[f64]| v.iter().map(|x| format!("{:.3}", x * 100.0)).collect::<Vec<_>>().join("、");
    println!("現在 {}｜平均 {:.3}｜賣不掉 {:.1}%", text(&now), mean(&now) * 100.0, stuck(0) * 100.0);
    println!("{} {}｜平均 {:.3}｜賣不掉 {:.1}%", WAYS[best], text(&new), mean(&new) * 100.0, stuck(best) * 100.0);
    println!("少花 {:.1}%，t {t:.2}（{} 檔），四個條件 {checks:?} → {}", less * 100.0, v.len(), if checks.iter().all(|x| *x) { "過" } else { "沒過" });

    // 描述用：名單像以前一樣準的話，現在的挑法平均一次賺賠多少（12-24 的報價）
    let last = days.len() - 1;
    let top: Value = serde_json::from_slice(&std::fs::read(&a[1])?)?;
    let listed = |side: &str| -> Vec<String> {
        top["directional"]["top"].as_array().into_iter().flatten().filter(|x| x["side"] == side).filter_map(|x| x["stock_id"].as_str().map(str::to_string)).collect()
    };
    let names = [listed("看多"), listed("看空")];
    let today: Vec<_> = groups.iter().filter(|g| g.0 == last).collect();
    let drifted = par(threads, &today, || Ok(()), |(), g| {
        let sh = shape(vols[last][&g.1]);
        let (v0, v1) = (rate(&g.3, &sh, &g.1, 0.0), rate(&g.3, &sh, &g.1, LIST[usize::from(!g.2)] * H as f64 / 20.0));
        let (f, m): (Vec<f64>, Vec<f64>) = v0.iter().map(|x| (x.0, x.1)).unzip();
        let k = lexsort_desc(&f, &m)[0];
        let w = g.3[k];
        // 股價平均要漲（跌）多少才打平
        let even = (0..=60).map(|j| f64::from(j) * 0.0025).find(|x| rate(&[w], &sh, &g.1, if g.2 { *x } else { -*x })[0].1 >= 0.0);
        Ok((v0[k], v1[k], exposure(w) / w.ask, even))
    })?;
    let mut said = Vec::new();
    for call in [true, false] {
        for (who, only) in [("名單上的", true), ("全部買得到的股票", false)] {
            let v: Vec<_> = today.iter().zip(&drifted).filter(|(g, _)| g.2 == call && (!only || names[usize::from(!call)].contains(&g.1))).map(|x| x.1).collect();
            if v.is_empty() {
                println!("{}・{who}：沒有", if call { "認購" } else { "認售" });
                continue;
            }
            let avg = |f: &dyn Fn(&((f64, f64, f64), (f64, f64, f64), f64, Option<f64>)) -> f64| v.iter().map(|x| f(x)).sum::<f64>() / v.len() as f64;
            let even: Vec<f64> = v.iter().filter_map(|x| x.3).collect();
            let row = json!({
                "side": if call { "認購" } else { "認售" }, "who": who, "n": v.len(), "mean0": avg(&|x| x.0.1), "win0": avg(&|x| x.0.2),
                "mean1": avg(&|x| x.1.1), "win1": avg(&|x| x.1.2), "gear": avg(&|x| x.2), "even": mean(&even), "no_even": v.len() - even.len(),
            });
            println!("{row}");
            said.push(row);
        }
    }
    let out = json!({
        "doc": "docs/preregistration/warrant_pick.md", "days": days.len(), "cases": cases.len(), "dev": d, "best": WAYS[best],
        "exam": {"now": now, "new": new, "less": less, "t": t, "stocks": v.len(), "stuck_now": stuck(0), "stuck_new": stuck(best), "checks": checks},
        "if_list_right": said,
    });
    std::fs::write(&a[2], serde_json::to_vec_pretty(&out)?)?;
    Ok(())
}

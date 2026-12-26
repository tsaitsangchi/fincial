//! 個股方向模型的每月重訓（ml/stock_direction.py 的 Rust 版；docs/preregistration/stock_direction_model.md、v2、v3）。
//!
//! 「跑贏加權指數」「會漲」的機會（到下次換股日），和 5、10 個交易日「跑贏加權指數」的機會：四個邏輯迴歸，看每天在選股範圍裡的排名。
//! 2015–2022 年訓練、2023 年起檢驗；過了才用，再用全部資料重新訓練，寫 stock_direction_model.json 給每晚的紙上交易用。
//!
//! 和 Python 版的差別：以前每個月都陪考、每次都輸的五個備選（集成、多空狀態、波動加權、依情境分開、C4 名單的條件）不再陪考。
//! 2026-12-22 起名單和燈號都改用核心 AI 的排名，這個模型只剩 5／10 天的機會和備用。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};

use super::rules::{HIGH_RISK_VOL, high_asof, revenue_high};
use super::{Cal, N_SIDE, Panel, rank_pct};
use crate::shape;
use crate::stockturn::json::{J, jo};
use crate::stockturn::nprng::{Pcg64, boot_p};
use crate::stockturn::pattern::{Returns, taiex_open_tr};
use crate::stockturn::pd;
use crate::stockturn::rebound::auc;

pub const FILE: &str = "stock_direction_model.json";
pub const RETRAIN_DAYS: i64 = 30;
const LISTING: &str = "futures_listing.json";
const RANKED: [&str; 11] =
    ["rev_yoy", "rev_yoy_3m", "rev_accel", "rev_high_12", "foreign_ratio_chg_60", "foreign_ratio", "accruals_ttm", "ret_20", "mom_12_1", "vol_60", "pred_vol"];
const SHORT_EXTRA: [&str; 5] = ["ret_5", "max_ret_20", "volume_ratio_5_60", "ta_rsi_6", "gap_ma20"];
/// 面板裡沒有、另外算的
const OWN: [&str; 2] = ["rev_high_12", "pred_vol"];
const HORIZONS: [usize; 2] = [5, 10];
const NAME: &str = "跑贏加權指數";

fn from_2015() -> NaiveDate {
    NaiveDate::from_ymd_opt(2015, 1, 1).expect("日期")
}

/// 訓練和檢驗的分界
fn split() -> NaiveDate {
    NaiveDate::from_ymd_opt(2023, 1, 1).expect("日期")
}

/// 一檔股票、一個起算日
struct Case {
    date: NaiveDate,
    /// 16 個排名（當天、減 0.5、缺的是 0）
    x: [f64; 16],
    beat: bool,
    up: bool,
    /// 比加權指數多漲多少
    excess: f64,
}

#[derive(Clone, Copy, PartialEq)]
enum Label {
    Beat,
    Up,
}

impl Label {
    fn of(self, c: &Case) -> f64 {
        f64::from(u8::from(if self == Label::Beat { c.beat } else { c.up }))
    }
}

struct Source {
    conn: rusqlite::Connection,
    panel: Panel,
    cal: Cal,
    ret: Returns,
    open: BTreeMap<NaiveDate, f64>,
    high: HashMap<String, Vec<(NaiveDate, f64)>>,
    /// 每檔從哪天起有股票期貨
    first: HashMap<String, NaiveDate>,
}

impl Source {
    fn load(db: &Path, dir: &Path) -> Result<Source> {
        let conn = shape::open(db)?;
        let panel = Panel::load(&conn)?;
        let listing: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(LISTING)).with_context(|| format!("沒有 {LISTING}"))?)?;
        let early = NaiveDate::from_ymd_opt(2000, 1, 1).expect("日期");
        let first = listing
            .as_object()
            .context("股票期貨上市日的檔案看不懂")?
            .iter()
            .filter_map(|(s, v)| {
                let d = v.get("first_date")?.as_str()?;
                Some((s.clone(), if d == "before-2015" { early } else { d.parse().ok()? }))
            })
            .collect();
        Ok(Source { ret: Returns::new(&conn, &panel.ids, &panel.dates)?, open: taiex_open_tr(&conn)?, high: revenue_high(&conn)?, cal: Cal::load(dir), panel, conn, first })
    }

    /// 起算日和持有幾個交易日。`step` 是 None：每月換股日、持有到下一個換股日
    fn anchors(&self, step: Option<usize>) -> Vec<(usize, usize)> {
        let dates = &self.panel.dates;
        let start = from_2015();
        if let Some(h) = step {
            return (0..dates.len()).filter(|&i| dates[i] >= start).step_by(h).map(|i| (i, h)).collect();
        }
        let mut first: Vec<usize> =
            self.cal.expiries.iter().filter(|e| **e >= start).map(|e| dates.partition_point(|d| d <= e)).filter(|&i| i < dates.len()).collect();
        first.dedup();
        first.windows(2).map(|w| (w[0], w[1] - w[0])).collect()
    }

    fn cases(&self, step: Option<usize>) -> Result<Vec<Case>> {
        let dates = &self.panel.dates;
        let feats: Vec<&str> = RANKED.iter().chain(&SHORT_EXTRA).copied().collect();
        let raw: Vec<String> = feats.iter().filter(|f| !OWN.contains(f) && self.panel.columns.contains(**f)).map(|f| (*f).to_string()).collect();
        let mut vol = self.conn.prepare(
            "SELECT id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' AND metric = 'pred_vol_20' AND date = ?1",
        )?;
        let mut out = Vec::new();
        for (i, hold) in self.anchors(step) {
            if i + 1 + hold >= dates.len() {
                continue;
            }
            let (a, e0, e1) = (dates[i], dates[i + 1], dates[i + 1 + hold]);
            let pv: HashMap<String, f64> = vol
                .query_map([a.to_string()], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?.unwrap_or(f64::NAN))))?
                .collect::<rusqlite::Result<_>>()?;
            let of = |s: &str| pv.get(s).copied().unwrap_or(f64::NAN);
            let rows: Vec<(String, Vec<f64>)> = self
                .panel
                .day_rows(&self.conn, a, &raw)?
                .into_iter()
                .filter(|(s, _)| self.first.get(s).is_some_and(|d| *d <= a) && !(of(s) >= HIGH_RISK_VOL))
                .collect();
            let (Some(b0), Some(b1)) = (self.open.get(&e0), self.open.get(&e1)) else { continue };
            if rows.len() < 2 * N_SIDE {
                continue;
            }
            let bench = b1 / b0 - 1.0;
            let ids: Vec<String> = rows.iter().map(|r| r.0.clone()).collect();
            let ranks: Vec<Vec<f64>> = feats
                .iter()
                .map(|f| {
                    let v = match *f {
                        "rev_high_12" => high_asof(&self.high, a, &ids),
                        "pred_vol" => ids.iter().map(|s| of(s)).collect(),
                        f => raw.iter().position(|r| r == f).map_or_else(|| vec![f64::NAN; ids.len()], |j| rows.iter().map(|r| r.1[j]).collect()),
                    };
                    rank_pct(&v).iter().map(|r| if r.is_nan() { 0.0 } else { r - 0.5 }).collect()
                })
                .collect();
            for (k, s) in ids.iter().enumerate() {
                // 持有期間停牌、算不出來的當作 0（不排除，避免偷看未來）
                let r = self.ret.hold0(s, i, hold);
                out.push(Case { date: a, x: std::array::from_fn(|j| ranks[j][k]), beat: r > bench, up: r > 0.0, excess: r - bench });
            }
        }
        Ok(out)
    }
}

/// 截距和係數
struct Logit(f64, Vec<f64>);

impl Logit {
    fn fit(rows: &[&Case], n: usize, label: Label) -> Logit {
        let x: Vec<Vec<f64>> = (0..n).map(|j| rows.iter().map(|c| c.x[j]).collect()).collect();
        let (b, w) = fincial_features::train::logistic_l2(&x, &rows.iter().map(|c| label.of(c)).collect::<Vec<_>>(), 1.0);
        Logit(b, w)
    }

    fn p(&self, c: &Case) -> f64 {
        1.0 / (1.0 + (-(self.0 + self.1.iter().zip(&c.x).map(|(w, x)| w * x).sum::<f64>())).exp())
    }

    fn to_j(&self, feats: &[&str]) -> J {
        jo! {"type" => "logit", "features" => feats.iter().map(|f| J::from(*f)).collect::<Vec<_>>(), "coef" => self.1.clone(), "intercept" => self.0}
    }
}

/// 保序迴歸的節點（scikit-learn 的 IsotonicRegression(0.01, 0.99, clip)）
fn isotonic(p: &[f64], y: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut at: Vec<usize> = (0..p.len()).collect();
    at.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    // 一樣的機會先平均
    let mut points: Vec<(f64, f64, f64)> = Vec::new();
    for k in at {
        match points.last_mut() {
            Some(q) if q.0 == p[k] => {
                q.1 += y[k];
                q.2 += 1.0;
            }
            _ => points.push((p[k], y[k], 1.0)),
        }
    }
    // 往上走的平均：後面比前面低就併在一起（總和、個數、第一點到哪一點）
    let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
    for q in &points {
        blocks.push((q.1, q.2, 1));
        while blocks.len() > 1 {
            let (a, b) = (blocks[blocks.len() - 2], blocks[blocks.len() - 1]);
            if a.0 / a.1 < b.0 / b.1 {
                break;
            }
            blocks.pop();
            *blocks.last_mut().expect("有") = (a.0 + b.0, a.1 + b.1, a.2 + b.2);
        }
    }
    let v: Vec<f64> = blocks.iter().flat_map(|b| std::iter::repeat_n((b.0 / b.1).clamp(0.01, 0.99), b.2)).collect();
    let keep: Vec<usize> = (0..v.len()).filter(|&i| i == 0 || i + 1 == v.len() || v[i] != v[i - 1] || v[i] != v[i + 1]).collect();
    (keep.iter().map(|&i| points[i].0).collect(), keep.iter().map(|&i| v[i]).collect())
}

/// 每一年只用更早的年份訓練，猜那一年：拿來做校準曲線
fn walk_isotonic(rows: &[&Case], n: usize, label: Label, years: std::ops::RangeInclusive<i32>) -> (Vec<f64>, Vec<f64>) {
    let (mut p, mut y) = (Vec::new(), Vec::new());
    for year in years {
        let (tr, te): (Vec<&Case>, Vec<&Case>) = rows.iter().filter(|c| c.date.year() <= year).partition(|c| c.date.year() < year);
        if tr.is_empty() || te.is_empty() {
            continue;
        }
        let m = Logit::fit(&tr, n, label);
        p.extend(te.iter().map(|c| m.p(c)));
        y.extend(te.iter().map(|c| label.of(c)));
    }
    isotonic(&p, &y)
}

/// 每個月平均一次，重抽樣 2,000 次大於 0 的比例
fn month_p(rows: &[&Case], diff: &[f64], rng: &mut Pcg64) -> f64 {
    let mut m: BTreeMap<(i32, u32), (f64, f64)> = BTreeMap::new();
    for (c, d) in rows.iter().zip(diff) {
        let e = m.entry((c.date.year(), c.date.month())).or_default();
        *e = (e.0 + d, e.1 + 1.0);
    }
    boot_p(&m.values().map(|v| v.0 / v.1).collect::<Vec<_>>(), rng)
}

fn mean(v: impl IntoIterator<Item = f64>) -> f64 {
    let (s, n) = v.into_iter().fold((0.0, 0.0), |a, x| (a.0 + x, a.1 + 1.0));
    s / n
}

/// 照說的機會分 5 組：說的平均、實際發生的比例
fn calibration(p: &[f64], y: &[f64]) -> Vec<(f64, f64, usize)> {
    let mut edges: Vec<f64> = (0..=5).map(|k| pd::np_quantile(&mut p.to_vec(), f64::from(k) / 5.0)).collect();
    edges.dedup();
    (1..edges.len())
        .filter_map(|k| {
            let g: Vec<usize> = (0..p.len()).filter(|&i| p[i] <= edges[k] && (k == 1 || p[i] > edges[k - 1])).collect();
            (!g.is_empty()).then(|| (mean(g.iter().map(|&i| p[i])), mean(g.iter().map(|&i| y[i])), g.len()))
        })
        .collect()
}

/// 檢驗：2015–2022 訓練、2023 起
struct Check {
    p: Vec<f64>,
    j: J,
    use_cal: bool,
    /// 比只說平常的比例準，而且說的和實際差不到 5 個百分點
    passed: bool,
}

fn check(rows: &[Case], n: usize, label: Label, calibrate: bool, rng: &mut Pcg64) -> Check {
    let (tr, te): (Vec<&Case>, Vec<&Case>) = rows.iter().partition(|c| c.date < split());
    let y: Vec<f64> = te.iter().map(|c| label.of(c)).collect();
    let m = Logit::fit(&tr, n, label);
    let raw: Vec<f64> = te.iter().map(|c| m.p(c)).collect();
    let (cx, cy) = walk_isotonic(&tr, n, label, 2018..=2022);
    let cal: Vec<f64> = raw.iter().map(|p| pd::np_interp(*p, &cx, &cy)).collect();
    let sq = |p: f64, y: f64| (p - y) * (p - y);
    let better = month_p(&te, &(0..y.len()).map(|i| sq(raw[i], y[i]) - sq(cal[i], y[i])).collect::<Vec<_>>(), rng);
    let use_cal = calibrate && better >= 0.7;
    let p = if use_cal { cal } else { raw.clone() };
    let base = mean(tr.iter().map(|c| label.of(c)));
    let beats = month_p(&te, &(0..y.len()).map(|i| sq(base, y[i]) - sq(p[i], y[i])).collect::<Vec<_>>(), rng);
    let bins = calibration(&p, &y);
    let close = bins.iter().all(|b| (b.0 - b.1).abs() <= 0.05);
    let bin = |(k, b): (usize, &(f64, f64, usize))| jo! {"組" => k + 1, "預測" => b.0, "實際" => b.1, "筆數" => b.2};
    let j = jo! {
        "AUC" => auc(&y.iter().map(|v| *v > 0.5).collect::<Vec<_>>(), &p),
        "Brier" => mean((0..y.len()).map(|i| sq(p[i], y[i]))), "Brier 未校準" => mean((0..y.len()).map(|i| sq(raw[i], y[i]))),
        "Brier（固定為訓練期比例）" => mean(y.iter().map(|v| sq(base, *v))), "P(校準較準)" => better, "採用校準" => use_cal,
        "P(比固定比例準)" => beats, "訓練期比例" => base, "實際比例" => mean(y.iter().copied()),
        "校準" => bins.iter().enumerate().map(bin).collect::<Vec<_>>(), "校準 ±5 點" => close, "檢驗筆數" => y.len(),
    };
    Check { p, j, use_cal, passed: beats >= 0.8 && close }
}

/// 上線的模型：全部資料重新訓練
fn live(rows: &[Case], feats: &[&str], label: Label, use_cal: bool) -> J {
    let all: Vec<&Case> = rows.iter().collect();
    let mut j = Logit::fit(&all, feats.len(), label).to_j(feats);
    if use_cal {
        let last = rows.iter().map(|c| c.date.year()).max().unwrap_or(2018);
        let (x, y) = walk_isotonic(&all, feats.len(), label, 2018..=last);
        j.set("calibration", jo! {"x" => x, "y" => y});
    }
    j
}

/// 照說的機會分 5 組，每組之後比大盤多漲多少（權證的方向型名單用）：下緣、上緣、平均、標準誤（以月為單位）
fn excess_by_chance(rows: &[Case], p: &[f64]) -> Vec<J> {
    let te: Vec<&Case> = rows.iter().filter(|c| c.date >= split()).collect();
    let edges: Vec<f64> = (0..=5).map(|k| pd::np_quantile(&mut p.to_vec(), f64::from(k) / 5.0)).collect();
    (0..5)
        .map(|k| {
            let g: Vec<&Case> = te.iter().zip(p).filter(|(_, v)| **v >= edges[k] && **v <= edges[k + 1]).map(|(c, _)| *c).collect();
            let mut by: BTreeMap<NaiveDate, Vec<f64>> = BTreeMap::new();
            g.iter().for_each(|c| by.entry(c.date).or_default().push(c.excess));
            let m: Vec<f64> = by.values().map(|v| mean(v.iter().copied())).collect();
            let avg = mean(m.iter().copied());
            let sd = (m.iter().map(|v| (v - avg) * (v - avg)).sum::<f64>() / (m.len() as f64 - 1.0)).sqrt();
            J::Arr(vec![edges[k].into(), edges[k + 1].into(), mean(g.iter().map(|c| c.excess)).into(), (sd / (m.len() as f64).sqrt()).into()])
        })
        .collect()
}

/// 重訓並寫檔；`if_stale` 而且 30 天內訓練過就跳過（回傳 None）。沒過檢驗時照樣寫，但會說明
pub fn train(db: &Path, dir: &Path, out_dir: &Path, today: NaiveDate, if_stale: bool) -> Result<Option<J>> {
    let path = out_dir.join(FILE);
    let trained = J::read(&path)?.get("trained_on").str().and_then(|d| d.parse::<NaiveDate>().ok());
    if if_stale && trained.is_some_and(|d| (today - d).num_days() < RETRAIN_DAYS) {
        return Ok(None);
    }
    let src = Source::load(db, dir)?;
    let mut rng = Pcg64::new(0);
    let all: Vec<&str> = RANKED.iter().chain(&SHORT_EXTRA).copied().collect();
    let month = src.cases(None)?;
    ensure!(month.len() > 3000, "樣本只有 {} 筆，資料不完整", month.len());
    let early = month.iter().filter(|c| c.date < split()).count();
    let beat = check(&month, RANKED.len(), Label::Beat, true, &mut rng);
    let up = check(&month, RANKED.len(), Label::Up, false, &mut rng);
    let mut checks = J::obj();
    let mut one = beat.j.clone();
    one.set("通過", beat.passed);
    checks.set("1 跑贏加權指數", one);
    let mut rel = beat.j.clone();
    rel.set("超額報酬依機率分組", J::Arr(excess_by_chance(&month, &beat.p)));
    rel.set("模型", "邏輯迴歸");
    rel.set("標籤", NAME);
    checks.set("相對（跑贏大盤）", rel);
    checks.set("絕對（會漲）", up.j);
    let mut horizons = J::obj();
    for h in HORIZONS {
        let rows = src.cases(Some(h))?;
        let c = check(&rows, all.len(), Label::Beat, true, &mut rng);
        if c.passed {
            let mut m = live(&rows, &all, Label::Beat, c.use_cal);
            m.set("base", mean(rows.iter().map(|r| Label::Beat.of(r))));
            m.set("AUC", c.j.get("AUC").clone());
            horizons.set(&h.to_string(), m);
        }
        let mut j = c.j;
        j.set("通過", c.passed);
        checks.set(&format!("2 {h} 日跑贏加權指數"), j);
    }
    let out = jo! {
        "features" => RANKED.iter().map(|f| J::from(*f)).collect::<Vec<_>>(),
        "樣本" => jo! {"訓練（2015–2022）" => early, "檢驗（2023 起）" => month.len() - early},
        "relative_label" => "beat_taiex", "relative_name" => NAME, "相對機率改用模型" => beat.passed, "horizons" => horizons.clone(),
        "上線模型" => jo! {"relative" => live(&month, &RANKED, Label::Beat, beat.use_cal), "absolute" => live(&month, &RANKED, Label::Up, false)},
        "檢驗" => checks,
        "訓練期間" => vec![J::from(month.first().map_or(String::new(), |c| c.date.to_string())), J::from(month.last().map_or(String::new(), |c| c.date.to_string()))],
        "trained_on" => today.to_string(),
    };
    std::fs::write(&path, out.pretty()).with_context(|| format!("寫不進 {FILE}"))?;
    let metrics = [
        ("標籤", J::from(NAME)),
        ("模型", J::from("邏輯迴歸")),
        ("AUC", beat.j.get("AUC").clone()),
        ("Brier", beat.j.get("Brier").clone()),
        ("短期通過", J::Arr(horizons.entries().iter().map(|h| J::from(&h.0)).collect())),
        ("檢驗筆數", J::from(month.len() - early)),
    ];
    crate::bigmove::record_model(out_dir, "個股方向模型", beat.passed, &metrics, today)?;
    Ok(Some(out))
}

/// 給人看的幾行
pub fn lines(j: &J) -> Vec<String> {
    let f = |v: &J| v.f64().unwrap_or(f64::NAN);
    j.get("檢驗")
        .entries()
        .iter()
        .filter(|(k, _)| k != "相對（跑贏大盤）")
        .map(|(k, r)| {
            let c: Vec<String> = r.get("校準").arr().iter().map(|c| format!("{:.0}%→{:.0}%", 100.0 * f(c.get("預測")), 100.0 * f(c.get("實際")))).collect();
            format!("{k}：AUC {:.3}，比只說平常比例準的把握 {:.0}%，說的→實際 {}{}", f(r.get("AUC")), 100.0 * f(r.get("P(比固定比例準)")), c.join("、"),
                if !r.has("通過") { "" } else if r.get("通過").truthy() { "；通過" } else { "；沒過" })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isotonic_matches_scikit_learn() {
        // IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit([.1,.2,.3,.4,.5,.6], [0,1,0,1,1,0])
        // 節點 X [0.1, 0.2, 0.3, 0.4, 0.6]、Y [0.01, 0.5, 0.5, 2/3, 2/3]
        let (x, y) = isotonic(&[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], &[0.0, 1.0, 0.0, 1.0, 1.0, 0.0]);
        assert_eq!(x, [0.1, 0.2, 0.3, 0.4, 0.6]);
        assert!(y.iter().zip([0.01, 0.5, 0.5, 2.0 / 3.0, 2.0 / 3.0]).all(|(a, b)| (a - b).abs() < 1e-12), "{y:?}");
        // 一樣的機會先平均
        let (x, y) = isotonic(&[0.3, 0.3, 0.1], &[1.0, 0.0, 0.0]);
        assert_eq!((x, y), (vec![0.1, 0.3], vec![0.01, 0.5]));
    }

    #[test]
    fn the_five_groups_cover_everything_once() {
        let p: Vec<f64> = (0..100).map(|k| f64::from(k) / 100.0).collect();
        let y: Vec<f64> = p.iter().map(|v| f64::from(u8::from(*v > 0.5))).collect();
        let b = calibration(&p, &y);
        assert_eq!((b.len(), b.iter().map(|g| g.2).sum::<usize>()), (5, 100));
        assert!(b.windows(2).all(|w| w[0].0 < w[1].0) && b[0].1 == 0.0 && b[4].1 == 1.0);
    }
}

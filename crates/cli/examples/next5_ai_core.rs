//! AI 核心挑戰大盤 5 天 ±2%（docs/preregistration/next5_ai_core.md，2026-12-10 08:06 事先設定）。只跑一次：結果檔已經存在就不跑。
//!
//! - 對手：每晚的兩個邏輯迴歸（`next5::walk_forward_spec`，2012 起每年重新訓練）。
//! - AI 核心：`fincial_app::next5_ai`，漲、跌各一個小神經網路，5 個亂數平均；配方由自我進化只看 2012–2018 找。
//! - 驗證期 2019–2022：每 5 天取 1 天，d =（邏輯迴歸的 Brier 漲 + 跌）−（AI 核心的），可行機率 ≥ 0.8 才算通過驗證。
//! - 保留期 2023 起（只有通過驗證才跑、只跑一次）：平均 d > 0 且可行機率 ≥ 0.8、漲跌各自 BSS > 0、
//!   漲跌各自的 Brier 不比邏輯迴歸差，三個都成立才算通過。
//!
//! 用法：nice -n 5 cargo run --release -p fincial-cli --example next5_ai_core

use std::time::Instant;

use anyhow::{bail, Context, Result};
use chrono::{Datelike, NaiveDate};
use fincial_app::next5_ai::{self, Day};
use fincial_features::next5::{self, Inputs, WalkDay, FIVE};
use fincial_storage::SqliteStorage;
use serde_json::{json, Value};

const OUT: &str = "data/next5_ai_core.json";
/// bootstrap 抽幾次、亂數種子（事先設定）
const B: usize = 2000;
const SEED: u64 = 20_261_210;
const SEARCH: (i32, i32) = (2012, 2018);
const VALID: (&str, &str) = ("2019-01-01", "2022-12-31");
const HOLDOUT: (&str, &str) = ("2023-01-01", "2100-01-01");

fn d(s: &str) -> NaiveDate {
    s.parse().expect("日期")
}

/// 固定種子的亂數（splitmix64），和 market_3way_10d 的 bootstrap 相同
struct Rng(u64);

impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) % n as u64) as usize
    }
}

/// 重抽 B 次、每次抽一樣多期：平均大於 0 的比例
fn boot_p(diff: &[f64], rng: &mut Rng) -> f64 {
    let n = diff.len();
    let wins = (0..B).filter(|_| (0..n).map(|_| diff[rng.below(n)]).sum::<f64>() / n as f64 > 0.0).count();
    wins as f64 / B as f64
}

/// 兩邊都有預測、也知道 5 天後結果的一天
struct Pair {
    date: NaiveDate,
    ai: Day,
    lr: WalkDay,
    ret: f64,
}

fn pairs(inp: &Inputs, ai: &[Day], lr: &[Option<WalkDay>]) -> Vec<Pair> {
    ai.iter()
        .filter_map(|x| Some(Pair { date: inp.dates[x.i], ai: *x, lr: lr[x.i]?, ret: next5_ai::ret(inp, x.i, FIVE)? }))
        .collect()
}

/// 期間內的日子，每 5 天取 1 天（和 Python 的 `.iloc[::H]`、market_3way_10d 的 window 相同）
fn window<'a>(ps: &'a [Pair], (lo, hi): (&str, &str)) -> Vec<&'a Pair> {
    ps.iter().filter(|x| x.date >= d(lo) && x.date <= d(hi)).step_by(FIVE.horizon).collect()
}

/// 參考：P(漲) − P(跌) 分 5 天後漲或跌的 AUC（同分取平均名次）
fn auc(v: &mut [(f64, bool)]) -> f64 {
    v.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut rank_sum = 0.0;
    let mut i = 0;
    while i < v.len() {
        let j = (i..v.len()).find(|&j| v[j].0 != v[i].0).unwrap_or(v.len());
        let avg = (i + 1 + j) as f64 / 2.0;
        rank_sum += avg * v[i..j].iter().filter(|x| x.1).count() as f64;
        i = j;
    }
    let pos = v.iter().filter(|x| x.1).count() as f64;
    let neg = v.len() as f64 - pos;
    (rank_sum - pos * (pos + 1.0) / 2.0) / (pos * neg)
}

/// 一段期間兩個模型的比較
fn compare(ps: &[&Pair], rng: &mut Rng) -> Value {
    let n = ps.len() as f64;
    let k = FIVE.threshold;
    let diff: Vec<f64> = ps
        .iter()
        .map(|x| next5_ai::brier2(x.lr.up, x.lr.down, x.ret, FIVE) - next5_ai::brier2(x.ai.up, x.ai.down, x.ret, FIVE))
        .collect();
    let event = |name: &str, pick: &dyn Fn(&Pair) -> (f64, f64, f64, bool)| -> Value {
        let (mut ai, mut lr, mut usual, mut hit, mut base) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for x in ps {
            let (pa, pl, b, y) = pick(x);
            let y = f64::from(u8::from(y));
            ai += (pa - y).powi(2);
            lr += (pl - y).powi(2);
            usual += (b - y).powi(2);
            hit += y;
            base += b;
        }
        let (ai, lr, usual) = (ai / n, lr / n, usual / n);
        json!({"事件": name, "實際比例": hit / n, "平常比例（平均）": base / n,
               "Brier AI 核心": ai, "Brier 邏輯迴歸": lr, "Brier 平常": usual,
               "BSS AI 核心": 1.0 - ai / usual, "BSS 邏輯迴歸": 1.0 - lr / usual})
    };
    let up = event("漲 ≥ +2%", &|x| (x.ai.up, x.lr.up, x.lr.base_up, x.ret >= k));
    let down = event("跌 ≤ −2%", &|x| (x.ai.down, x.lr.down, x.lr.base_down, x.ret <= -k));
    let mut a: Vec<(f64, bool)> = ps.iter().map(|x| (x.ai.up - x.ai.down, x.ret > 0.0)).collect();
    let mut l: Vec<(f64, bool)> = ps.iter().map(|x| (x.lr.up - x.lr.down, x.ret > 0.0)).collect();
    json!({
        "期數": ps.len(), "從": ps.first().map(|x| x.date.to_string()), "到": ps.last().map(|x| x.date.to_string()),
        "平均 d（邏輯迴歸 − AI 核心）": diff.iter().sum::<f64>() / n, "可行機率": boot_p(&diff, rng),
        "漲": up, "跌": down,
        "參考：分漲跌的 AUC": {"AI 核心": auc(&mut a), "邏輯迴歸": auc(&mut l)},
    })
}

fn f(v: &Value, path: &[&str]) -> f64 {
    path.iter().fold(v, |v, k| &v[*k]).as_f64().unwrap_or(f64::NAN)
}

fn show(part: &str, v: &Value) {
    println!("{part}");
    if let Some(s) = v.as_str() {
        println!("  {s}");
        return;
    }
    println!(
        "  {} 期（{} ～ {}）：平均 d {:+.5}、可行機率 {:.0}%",
        v["期數"],
        v["從"].as_str().unwrap_or(""),
        v["到"].as_str().unwrap_or(""),
        f(v, &["平均 d（邏輯迴歸 − AI 核心）"]),
        f(v, &["可行機率"]) * 100.0
    );
    for e in ["漲", "跌"] {
        println!(
            "  {}：實際 {:.1}%、平常 {:.1}%；Brier AI {:.5}／邏輯迴歸 {:.5}；BSS AI {:+.3}／邏輯迴歸 {:+.3}",
            v[e]["事件"].as_str().unwrap_or(e),
            f(v, &[e, "實際比例"]) * 100.0,
            f(v, &[e, "平常比例（平均）"]) * 100.0,
            f(v, &[e, "Brier AI 核心"]),
            f(v, &[e, "Brier 邏輯迴歸"]),
            f(v, &[e, "BSS AI 核心"]),
            f(v, &[e, "BSS 邏輯迴歸"])
        );
    }
    println!("  參考：分漲跌的 AUC：AI {:.3}／邏輯迴歸 {:.3}", f(v, &["參考：分漲跌的 AUC", "AI 核心"]), f(v, &["參考：分漲跌的 AUC", "邏輯迴歸"]));
}

fn main() -> Result<()> {
    if std::path::Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/next5_ai_core.md）");
    }
    let t0 = Instant::now();
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let inp = fincial_app::next5::inputs(&store)?;
    drop(store);
    let n = inp.dates.len();
    let last_year = inp.dates[n - 1].year();
    let lr = next5::walk_forward_spec(&inp, 2012, FIVE);
    let mut rng = Rng(SEED);

    // 1. 自我進化：只看選配方期
    let sf = next5_ai::folds(&inp, SEARCH.0..=SEARCH.1, FIVE);
    println!("選配方期 {}–{}：{} 年、預測 {} 天", SEARCH.0, SEARCH.1, sf.len(), sf.iter().map(|x| x.test.len()).sum::<usize>());
    let s = next5_ai::search(&inp, &sf, FIVE, next5_ai::ROUNDS, next5_ai::MUTANTS, |line| {
        println!("  [{:>5.0} 秒] {line}", t0.elapsed().as_secs_f64());
    });
    println!("最後的配方：{}（選配方期成績 {:.5}，起點 {:.5}）", s.champion_describe, s.champion_score, s.start_score);
    // 參考：選配方期兩個模型的比較（挑出來的，一定偏好）
    let search_days = next5_ai::walk(&sf, &s.champion);
    let sp = pairs(&inp, &search_days, &lr);
    let reference = compare(&window(&sp, (&format!("{}-01-01", SEARCH.0), &format!("{}-12-31", SEARCH.1))), &mut rng);

    // 2. 驗證期：只算最後選出的配方一次
    let vf = next5_ai::folds(&inp, 2019..=2022, FIVE);
    let vp = pairs(&inp, &next5_ai::walk(&vf, &s.champion), &lr);
    let valid = compare(&window(&vp, VALID), &mut rng);
    let ok = f(&valid, &["可行機率"]) >= 0.8;

    let mut out = json!({
        "rule": "docs/preregistration/next5_ai_core.md", "as_of": inp.dates[n - 1].to_string(),
        "自我進化": s, "參考：選配方期 2012–2018（挑出來的，一定偏好）": reference,
        "驗證 2019–2022": valid, "通過驗證": ok,
    });
    // 3. 保留期：只有通過驗證才跑，只跑一次
    if ok {
        let hf = next5_ai::folds(&inp, 2023..=last_year, FIVE);
        let hp = pairs(&inp, &next5_ai::walk(&hf, &s.champion), &lr);
        let hold = compare(&window(&hp, HOLDOUT), &mut rng);
        let pass = f(&hold, &["平均 d（邏輯迴歸 − AI 核心）"]) > 0.0
            && f(&hold, &["可行機率"]) >= 0.8
            && ["漲", "跌"].iter().all(|e| f(&hold, &[e, "BSS AI 核心"]) > 0.0)
            && ["漲", "跌"].iter().all(|e| f(&hold, &[e, "Brier AI 核心"]) <= f(&hold, &[e, "Brier 邏輯迴歸"]));
        out["保留 2023 起"] = hold;
        out["通過"] = json!(pass);
        if pass {
            // 參考：用全部資料訓練的今天（上線要使用者同意）
            if let Some((up, down, bu, bd)) = next5_ai::today(&inp, &s.champion, FIVE) {
                let (u, fl, dn) = next5::split(up, down);
                out["今天（用全部資料訓練，參考）"] = json!({"日期": inp.dates[n - 1].to_string(), "漲": u, "盤整": fl, "跌": dn, "平常漲": bu, "平常跌": bd});
            }
        }
    } else {
        out["保留 2023 起"] = json!("沒有通過驗證，沒有跑");
        out["通過"] = json!(false);
    }
    out["秒數"] = json!(t0.elapsed().as_secs_f64());
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;

    show("參考：選配方期 2012–2018（挑出來的，一定偏好）", &out["參考：選配方期 2012–2018（挑出來的，一定偏好）"]);
    show("驗證 2019–2022", &out["驗證 2019–2022"]);
    show("保留 2023 起", &out["保留 2023 起"]);
    if let Some(t) = out.get("今天（用全部資料訓練，參考）") {
        println!("今天：{t}");
    }
    println!("{}（{:.0} 秒）", if out["通過"].as_bool() == Some(true) { "通過" } else { "沒有通過" }, t0.elapsed().as_secs_f64());
    Ok(())
}

//! 大盤之後 10 個交易日：漲超過 3%、跌超過 3%、盤整（±3% 以內）的機會。
//!
//! 事先設定：docs/preregistration/market_3way_10d.md（2026-12-08，看結果之前寫好）。只跑一次：結果檔已經存在就不跑。
//! 和 5 天的檢驗（ml/market_3way_5d.py）同樣的做法，只把天數改成 10、門檻改成 3%：
//! - 每年重新訓練（`next5::walk_forward_spec`）。
//! - 驗證期 2012–2022 每 10 天取 1 天；兩個模型的可行機率都 ≥ 0.8，才跑一次保留期 2023 起。
//! - 保留期兩個 BSS 都 > 0 才算通過。
//!
//! 用法：cargo run --release -p fincial-cli --example market_3way_10d

use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use fincial_features::next5::{self, Spec, FIVE, TEN};
use fincial_storage::SqliteStorage;
use serde_json::{json, Value};

const OUT: &str = "data/market_3way_10d.json";
/// bootstrap 抽幾次（和 Python 的 boot_p 相同）
const B: usize = 2000;
const VALID: (&str, &str) = ("2012-01-01", "2022-12-31");
const HOLDOUT: (&str, &str) = ("2023-01-01", "2100-01-01");

fn d(s: &str) -> NaiveDate {
    s.parse().expect("日期")
}

/// 固定種子的亂數（splitmix64），bootstrap 用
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

/// 每期「平常的 Brier − 模型的 Brier」：重抽 B 次、每次抽一樣多期，平均大於 0 的比例
fn boot_p(diff: &[f64], rng: &mut Rng) -> f64 {
    let n = diff.len();
    let wins = (0..B).filter(|_| (0..n).map(|_| diff[rng.below(n)]).sum::<f64>() / n as f64 > 0.0).count();
    wins as f64 / B as f64
}

/// 線性內插的百分位（和 numpy、pandas 預設相同）
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let pos = q * (sorted.len() - 1) as f64;
    let (lo, hi) = (pos.floor() as usize, pos.ceil() as usize);
    sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo as f64)
}

/// 有預測、也知道 10 天後結果的一天
struct Day {
    date: NaiveDate,
    w: next5::WalkDay,
    ret: f64,
}

/// 期間內的日子，每 10 天取 1 天（和 Python 的 `.iloc[::H]` 相同）
fn window<'a>(days: &'a [Day], (lo, hi): (&str, &str), spec: Spec) -> Vec<&'a Day> {
    days.iter().filter(|x| x.date >= d(lo) && x.date <= d(hi)).step_by(spec.horizon).collect()
}

/// 一個模型在一段期間的成績；`pick` 回傳 (模型機率, 平常比例, 有沒有發生)
fn score(days: &[&Day], pick: impl Fn(&Day) -> (f64, f64, bool), rng: &mut Rng) -> Value {
    let n = days.len() as f64;
    let (mut bm, mut bb, mut hit, mut base) = (0.0, 0.0, 0.0, 0.0);
    let mut diff = Vec::with_capacity(days.len());
    let mut ps = Vec::with_capacity(days.len());
    for x in days {
        let (p, b, y) = pick(x);
        let y = f64::from(u8::from(y));
        let (em, eb) = ((p - y).powi(2), (b - y).powi(2));
        bm += em;
        bb += eb;
        hit += y;
        base += b;
        diff.push(eb - em);
        ps.push(p);
    }
    ps.sort_by(f64::total_cmp);
    let (bm, bb) = (bm / n, bb / n);
    json!({
        "期數": days.len(), "實際比例": hit / n, "平常比例（平均）": base / n,
        "Brier 模型": bm, "Brier 平常": bb, "BSS": 1.0 - bm / bb, "可行機率": boot_p(&diff, rng),
        "模型機率 5%–95%": [quantile(&ps, 0.05), quantile(&ps, 0.95)],
    })
}

fn both(days: &[&Day], spec: Spec, rng: &mut Rng) -> Value {
    let k = spec.threshold;
    let up = score(days, |x| (x.w.up, x.w.base_up, x.ret >= k), rng);
    let down = score(days, |x| (x.w.down, x.w.base_down, x.ret <= -k), rng);
    json!({"漲": up, "跌": down})
}

/// 參考：P(漲) − P(跌) 分 10 天後漲或跌的 AUC（同分取平均名次）
fn auc(days: &[&Day]) -> f64 {
    let mut v: Vec<(f64, bool)> = days.iter().map(|x| (x.w.up - x.w.down, x.ret > 0.0)).collect();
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

fn line(part: &str, v: &Value) {
    println!("{part}");
    let Some(m) = v.as_object() else {
        println!("  {}", v.as_str().unwrap_or(""));
        return;
    };
    for (name, s) in m {
        let f = |k: &str| s[k].as_f64().unwrap_or(f64::NAN);
        println!(
            "  {name}：實際 {:.1}%、平常 {:.1}%、BSS {:+.3}、可行機率 {:.0}%、模型 {:.0}%–{:.0}%、{} 期",
            f("實際比例") * 100.0,
            f("平常比例（平均）") * 100.0,
            f("BSS"),
            f("可行機率") * 100.0,
            s["模型機率 5%–95%"][0].as_f64().unwrap_or(f64::NAN) * 100.0,
            s["模型機率 5%–95%"][1].as_f64().unwrap_or(f64::NAN) * 100.0,
            s["期數"]
        );
    }
}

fn main() -> Result<()> {
    // --parity5：同一份程式改用 5 天 ±2%，和 Python 的 data/market_3way_5d.json 對照（不寫檔、不看 10 天的結果）
    let parity = std::env::args().any(|a| a == "--parity5");
    let spec = if parity { FIVE } else { TEN };
    if !parity && std::path::Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/market_3way_10d.md）");
    }
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let inp = fincial_app::next5::inputs(&store)?;
    let n = inp.dates.len();
    let wf = next5::walk_forward_spec(&inp, 2012, spec);
    let days: Vec<Day> = (0..n)
        .filter(|&i| i + spec.horizon < n)
        .filter_map(|i| wf[i].map(|w| Day { date: inp.dates[i], w, ret: inp.close[i + spec.horizon] / inp.close[i] - 1.0 }))
        .collect();
    let mut rng = Rng(20_261_208);

    let v = window(&days, VALID, spec);
    let valid = both(&v, spec, &mut rng);
    let ok = ["漲", "跌"].iter().all(|k| valid[*k]["可行機率"].as_f64().is_some_and(|p| p >= 0.8));
    let flat = v.iter().filter(|x| x.ret.abs() < spec.threshold).count() as f64 / v.len() as f64;
    let a = auc(&v);
    if parity {
        let hold = both(&window(&days, HOLDOUT, spec), spec, &mut rng);
        line("5 天 ±2%（Rust）驗證 2012–2022", &valid);
        line("5 天 ±2%（Rust）保留 2023 起", &hold);
        println!("參考：盤整 {:.1}%、AUC {a:.3}", flat * 100.0);
        return Ok(());
    }
    let mut out = json!({
        "rule": "docs/preregistration/market_3way_10d.md", "as_of": inp.dates[n - 1].to_string(),
        "門檻": TEN.threshold, "天數": TEN.horizon, "驗證 2012–2022": valid, "通過驗證": ok,
        "參考：盤整的實際比例（驗證期）": flat, "參考：P(漲) − P(跌) 分漲跌的 AUC（驗證期）": a,
    });
    if ok {
        let hold = both(&window(&days, HOLDOUT, spec), spec, &mut rng);
        let pass = ["漲", "跌"].iter().all(|k| hold[*k]["BSS"].as_f64().is_some_and(|b| b > 0.0));
        out["保留 2023 起"] = hold;
        out["通過"] = json!(pass);
        // 用全部資料訓練的今天（通過時頁面要用的數字）
        let t = next5::next_n(&inp, TEN).map_err(anyhow::Error::msg)?;
        out["今天（用全部資料訓練）"] = json!({
            "日期": t.as_of.to_string(), "漲": t.up, "盤整": t.flat, "跌": t.down,
            "平常漲": t.base_up, "平常盤整": t.base_flat, "平常跌": t.base_down,
        });
    } else {
        out["保留 2023 起"] = json!("沒有通過驗證，沒有跑");
        out["通過"] = json!(false);
    }
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;

    line("驗證 2012–2022", &out["驗證 2012–2022"]);
    line("保留 2023 起", &out["保留 2023 起"]);
    println!("參考：盤整的實際比例 {:.1}%；P(漲) − P(跌) 分漲跌 AUC {a:.3}", flat * 100.0);
    if let Some(t) = out.get("今天（用全部資料訓練）") {
        println!("今天：{t}");
    }
    println!("{}", if out["通過"].as_bool() == Some(true) { "通過" } else { "沒有通過" });
    Ok(())
}

//! 大盤燈號的未來 30 天：第 10、20、30 天「曾經漲、跌超過 θ(k)」的機會準不準。
//!
//! 事先設定：docs/preregistration/market_light_30d.md（2026-12-22，看結果之前寫好）。只跑一次：結果檔已經存在就不跑。
//! - 每年重新訓練（`ahead::walk_forward`），2012 年起是樣本外；用全部的日子，bootstrap 一次抽連續 k 天。
//! - 驗證期 2012–2022：漲、跌的可行機率都 ≥ 0.8，才看保留期 2023 起；保留期兩個 BSS 都 > 0 才算通過。
//!
//! 用法：cargo run --release -p fincial-cli --example market_ahead30
//! `-- --parity20`：用舊檢驗的算法（2012 年起每 20 天取一天）算第 20 天，和頁面上一個月預警的檢驗數字對照；不看新的結果。

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_features::ahead::{self, CHECKS, FIRST, LAST};
use fincial_features::next5::{Inputs, LIGHTS, WalkDay, light_level, market_edge};
use fincial_storage::SqliteStorage;
use serde_json::{Value, json};

const OUT: &str = "data/market_light_30d.json";
const B: usize = 2000;
const VALID: (&str, &str) = ("2012-01-01", "2022-12-31");
const HOLDOUT: (&str, &str) = ("2023-01-01", "2100-01-01");

/// 固定種子的亂數（splitmix64）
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

/// 每次抽連續 `block` 天、抽滿一樣多天，重抽 B 次：平均大於 0 的比例
fn boot_p(diff: &[f64], block: usize, rng: &mut Rng) -> f64 {
    let n = diff.len();
    let wins = (0..B)
        .filter(|_| {
            let (mut sum, mut got) = (0.0, 0);
            while got < n {
                let (start, len) = (rng.below(n - block + 1), block.min(n - got));
                sum += diff[start..start + len].iter().sum::<f64>();
                got += len;
            }
            sum > 0.0
        })
        .count();
    wins as f64 / B as f64
}

/// 有預測、也知道第 k 天結果的一天
struct Day {
    date: NaiveDate,
    w: WalkDay,
    up: bool,
    down: bool,
    /// 第 k 天收盤比今天高
    higher: bool,
}

fn days(inp: &Inputs, k: usize) -> Vec<Day> {
    let wf = ahead::walk_forward(inp, 2012, k);
    (0..inp.dates.len())
        .filter_map(|i| {
            let (w, (up, down)) = (wf[i]?, ahead::touched(&inp.close, i, k)?);
            Some(Day { date: inp.dates[i], w, up, down, higher: inp.close[i + k] > inp.close[i] })
        })
        .collect()
}

fn window<'a>(v: &'a [Day], (lo, hi): (&str, &str)) -> Vec<&'a Day> {
    let d = |s: &str| s.parse::<NaiveDate>().expect("日期");
    v.iter().filter(|x| x.date >= d(lo) && x.date <= d(hi)).collect()
}

/// 一個模型在一段期間的成績；`pick` 回傳 (模型機率, 平常比例, 有沒有發生)
fn score(v: &[&Day], block: usize, rng: &mut Rng, pick: impl Fn(&Day) -> (f64, f64, bool)) -> Value {
    let n = v.len() as f64;
    let (mut bm, mut bb, mut hit, mut base) = (0.0, 0.0, 0.0, 0.0);
    let mut diff = Vec::with_capacity(v.len());
    let mut ps = Vec::with_capacity(v.len());
    for x in v {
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
    let q = |q: f64| ps[(q * (ps.len() - 1) as f64).round() as usize];
    json!({
        "天數": v.len(), "實際比例": hit / n, "平常比例（平均）": base / n, "Brier 模型": bm / n, "Brier 平常": bb / n,
        "BSS": 1.0 - bm / bb, "可行機率": boot_p(&diff, block, rng), "模型機率 5%–95%": [q(0.05), q(0.95)],
    })
}

fn both(v: &[&Day], block: usize, rng: &mut Rng) -> Value {
    let up = score(v, block, rng, |x| (x.w.up, x.w.base_up, x.up));
    let down = score(v, block, rng, |x| (x.w.down, x.w.base_down, x.down));
    json!({"漲": up, "跌": down})
}

/// 參考：照燈號分三組，第 k 天收盤比今天高的比例
fn by_light(v: &[&Day]) -> Value {
    let level = |x: &Day| light_level(market_edge(x.w.up, x.w.down, x.w.base_up, x.w.base_down));
    let part = |keep: &dyn Fn(usize) -> bool| {
        let g: Vec<&&Day> = v.iter().filter(|x| keep(level(x))).collect();
        let r = |f: &dyn Fn(&Day) -> bool| if g.is_empty() { Value::Null } else { json!(g.iter().filter(|x| f(x)).count() as f64 / g.len() as f64) };
        json!({"天數": g.len(), "比今天高": r(&|x| x.higher), "曾經漲超過": r(&|x| x.up), "曾經跌超過": r(&|x| x.down)})
    };
    json!({"紅色系": part(&|l| l < 3), "灰": part(&|l| l == 3), "綠色系": part(&|l| l > 3), "全部": part(&|_| true)})
}

fn line(part: &str, v: &Value) {
    for (name, s) in v.as_object().into_iter().flatten() {
        let f = |k: &str| s[k].as_f64().unwrap_or(f64::NAN);
        println!(
            "  {part} {name}：實際 {:.1}%、平常 {:.1}%、BSS {:+.3}、可行機率 {:.0}%、{} 天",
            f("實際比例") * 100.0,
            f("平常比例（平均）") * 100.0,
            f("BSS"),
            f("可行機率") * 100.0,
            s["天數"]
        );
    }
}

fn main() -> Result<()> {
    let parity = std::env::args().any(|a| a == "--parity20");
    if !parity && std::path::Path::new(OUT).exists() {
        bail!("{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/market_light_30d.md）");
    }
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let inp = fincial_app::next5::inputs(&store)?;
    let mut rng = Rng(20_261_222);
    if parity {
        // 舊檢驗：2012 年起全部的日子每 20 天取一天、一天一天抽
        let all = days(&inp, 20);
        let v: Vec<&Day> = all.iter().step_by(20).collect();
        line("第 20 天，舊算法", &both(&v, 1, &mut rng));
        let t = ahead::today(&inp, 20).map_err(anyhow::Error::msg)?;
        println!("  今天：漲 {:.4}（平常 {:.4}）、跌 {:.4}（平常 {:.4}）", t.up, t.base_up, t.down, t.base_down);
        return Ok(());
    }

    let ks: Vec<usize> = (FIRST..=LAST).collect();
    // 每個 k 各自獨立：分給 6 個執行緒
    let table: Vec<Vec<Day>> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..6).map(|t| { let (ks, inp) = (&ks, &inp); s.spawn(move || ks.iter().skip(t).step_by(6).map(|&k| (k, days(inp, k))).collect::<Vec<_>>()) }).collect();
        let mut v: Vec<(usize, Vec<Day>)> = hs.into_iter().flat_map(|h| h.join().expect("計算中斷")).collect();
        v.sort_by_key(|x| x.0);
        v.into_iter().map(|x| x.1).collect()
    });
    let of = |k: usize| &table[k - FIRST];

    let mut checks = serde_json::Map::new();
    let mut open = Vec::new();
    for k in CHECKS {
        let v = window(of(k), VALID);
        let valid = both(&v, k, &mut rng);
        println!("第 {k} 天（±{:.1}%）", ahead::threshold(k) * 100.0);
        line("驗證 2012–2022", &valid);
        let ok = ["漲", "跌"].iter().all(|s| valid[*s]["可行機率"].as_f64().is_some_and(|p| p >= 0.8));
        let mut c = json!({"門檻": ahead::threshold(k), "驗證 2012–2022": valid, "通過驗證": ok, "參考：燈號之後（驗證期）": by_light(&v)});
        let mut pass = false;
        if ok {
            open.push(k);
            let h = window(of(k), HOLDOUT);
            let hold = both(&h, k, &mut rng);
            line("保留 2023 起", &hold);
            pass = ["漲", "跌"].iter().all(|s| hold[*s]["BSS"].as_f64().is_some_and(|b| b > 0.0));
            c["保留 2023 起"] = hold;
            c["參考：燈號之後（保留期）"] = by_light(&h);
        }
        c["通過"] = json!(pass);
        println!("  {}", if pass { "通過" } else { "沒有通過" });
        checks.insert(k.to_string(), c);
    }
    // 參考：每一天的 BSS（保留期只看驗證通過的檢查日負責的那幾天）
    let bss = |v: &[&Day]| -> Value {
        let f = |pick: &dyn Fn(&Day) -> (f64, f64, bool)| {
            let (m, b) = v.iter().fold((0.0, 0.0), |(m, b), x| {
                let (p, q, y) = pick(x);
                let y = f64::from(u8::from(y));
                (m + (p - y).powi(2), b + (q - y).powi(2))
            });
            1.0 - m / b
        };
        json!([f(&|x| (x.w.up, x.w.base_up, x.up)), f(&|x| (x.w.down, x.w.base_down, x.down))])
    };
    let each: serde_json::Map<String, Value> = ks
        .iter()
        .map(|&k| {
            let hold = if open.contains(&ahead::check_day(k)) { bss(&window(of(k), HOLDOUT)) } else { Value::Null };
            (k.to_string(), json!({"驗證 漲、跌": bss(&window(of(k), VALID)), "保留 漲、跌": hold}))
        })
        .collect();
    let out = json!({
        "rule": "docs/preregistration/market_light_30d.md", "as_of": inp.dates.last().map(ToString::to_string),
        "燈號": LIGHTS, "檢查日": checks, "參考：每一天的 BSS": each,
    });
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    println!("寫入 {OUT}");
    Ok(())
}

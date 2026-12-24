//! 用美國 1871、1885 年起的資料，強化大盤的機會（docs/preregistration/market_us_history.md，2026-12-22 看結果之前寫好）。
//!
//! - `check`：不算成績。用同一個函式算台股的 6 個價格線索，和資料庫裡大盤模型用的逐日比對；印出席勒線索接起來的樣子。
//! - `one`：第一關，道瓊自己考自己（1906–2005）：記得久（1885 年起）有沒有比只記得最近 15 年準。
//! - `two`：第二關，台股 2012–2022；`three`：第三關，台股 2023 年起（通過第二關才跑）。
//!
//! 每一關只跑一次，結果寫進 `data/market_us_history.json`。
//!
//! 用法：cargo run --release -p fincial-cli --example market_us_history -- check|one|two|three [--threads 3]

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_features::next5::{self, FIVE, WalkDay};
use fincial_features::train::logistic_l2;
use fincial_features::{ahead, ops};
use fincial_storage::{SqliteStorage, Storage};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};

const RULE: &str = "docs/preregistration/market_us_history.md";
const OUT: &str = "data/market_us_history.json";
const DOW: &str = "data/world/dow_daily_1885.csv";
const SHILLER: &str = "data/world/sp_monthly_1871.csv";
/// 0 是第 5 天收盤 ±2%；其他是到第 k 天為止曾經 ±θ(k)
const WHEN: [usize; 4] = [5, 10, 20, 30];
const EVENTS: usize = WHEN.len() * 2;
const C: f64 = 0.1;
/// 休市超過這麼多天（日曆日），跨過去的不算
const GAP_DAYS: i64 = 7;
/// 短記憶：最近幾年
const SHORT: i32 = 15;
const ONE: (i32, i32) = (1906, 2005);
const TWO: (i32, i32) = (2012, 2022);
const THREE: (i32, i32) = (2023, 2100);
const PRICE: usize = 6;
const ALL: usize = 8;
const SEED: u64 = 20_261_222;

type Col = Vec<Option<f64>>;

fn logit(p: f64) -> f64 {
    let p = p.clamp(0.005, 0.995);
    (p / (1.0 - p)).ln()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// 兩個機會各一半（取 log odds 後平均）
fn half(a: f64, b: f64) -> f64 {
    sigmoid(0.5 * (logit(a) + logit(b)))
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len() as f64
}

/// 6 個價格線索，算法和大盤模型相同（`market::market_features`）。`r` 是每天的對數報酬，跨過長休市的那一天是缺值。
fn price_clues(close: &[f64], r: &Col) -> [Col; PRICE] {
    let c: Col = close.iter().map(|x| Some(*x)).collect();
    let vol = |n| ops::map(&ops::rolling(r, n, ops::std), |s| s * 252f64.sqrt());
    let (v20, v60) = (vol(20), vol(60));
    [
        v20.clone(),
        ops::zip_with(&v20, &v60, |a, b| a / b),
        ops::zip_with(&c, &ops::rolling(&c, 250, ops::max), |x, m| x / m - 1.0),
        ops::gap_to_ma(&c, 200),
        ops::gap_to_ma(&c, 60),
        ops::pct_change(&c, 20),
    ]
}

fn month_of(d: NaiveDate) -> i32 {
    d.year() * 12 + d.month0() as i32
}

/// 席勒的每月資料：席勒本益比取對數、十年期利率。月份用「年 × 12 + 月」編號。
struct Shiller {
    cape: BTreeMap<i32, f64>,
    rate: BTreeMap<i32, f64>,
    /// 本益比只到這個月，之後是接上去的
    last_cape: i32,
    growth: f64,
}

impl Shiller {
    /// `bonds` 是每天的十年期利率（席勒沒有的月份取月平均）。
    fn read(text: &str, bonds: &[(NaiveDate, f64)]) -> Result<Self> {
        let (mut price, mut cape, mut rate) = (BTreeMap::new(), BTreeMap::new(), BTreeMap::new());
        for line in text.lines().skip(1) {
            let c: Vec<&str> = line.split(',').collect();
            ensure!(c.len() >= 7, "席勒資料格式不對：{line}");
            let (y, m) = c[0].split_once('-').context("月份")?;
            let id = y.parse::<i32>()? * 12 + m.parse::<i32>()? - 1;
            for (to, col) in [(&mut price, 1), (&mut rate, 5), (&mut cape, 6)] {
                if !c[col].is_empty() {
                    to.insert(id, c[col].parse::<f64>()?);
                }
            }
        }
        // 本益比後來沒有了：用價格的漲幅，除以「十年平均獲利照最後一年的速度成長」
        let last = *cape.keys().last().context("沒有席勒本益比")?;
        let earned = |m: i32| price[&m] / cape[&m];
        let growth = earned(last) / earned(last - 12);
        for (&m, p) in price.range(last + 1..) {
            cape.insert(m, cape[&last] * (p / price[&last]) / growth.powf(f64::from(m - last) / 12.0));
        }
        let mut daily: BTreeMap<i32, Vec<f64>> = BTreeMap::new();
        for (d, v) in bonds {
            daily.entry(month_of(*d)).or_default().push(*v);
        }
        for (m, v) in daily {
            rate.entry(m).or_insert(mean(&v));
        }
        Ok(Self { cape: cape.into_iter().map(|(m, v)| (m, v.ln())).collect(), rate, last_cape: last, growth })
    }

    /// 某一天看得到的（貴不貴, 利率變化）：本益比用 3 個月前的、利率用上個月的
    fn clues(&self, d: NaiveDate) -> [Option<f64>; 2] {
        let m = month_of(d);
        let past: Vec<f64> = self.cape.range(m - 3 - 239..=m - 3).map(|(_, v)| *v).collect();
        let dear = (past.len() >= 120).then(|| self.cape.get(&(m - 3)).map(|v| v - mean(&past))).flatten();
        let rate = self.rate.get(&(m - 1)).zip(self.rate.get(&(m - 13))).map(|(a, b)| a - b);
        [dear, rate]
    }
}

/// 道瓊：日期、收盤、8 個線索、8 件事的答案
struct Us {
    dates: Vec<NaiveDate>,
    x: Vec<[Option<f64>; ALL]>,
    /// `y[件事][天]`；窗口跨過長休市或還沒滿的是 None
    y: Vec<Vec<Option<bool>>>,
}

fn outcome(c: &[f64], i: usize, k: usize) -> Option<(bool, bool)> {
    if k == 5 { c.get(i + 5).map(|x| (x / c[i] - 1.0 >= 0.02, x / c[i] - 1.0 <= -0.02)) } else { ahead::touched(c, i, k) }
}

fn answers(close: &[f64], whole: impl Fn(usize, usize) -> bool) -> Vec<Vec<Option<bool>>> {
    WHEN.iter()
        .flat_map(|&k| {
            let (up, down): (Vec<_>, Vec<_>) =
                (0..close.len()).map(|i| outcome(close, i, k).filter(|_| whole(i, k)).map_or((None, None), |(u, d)| (Some(u), Some(d)))).unzip();
            [up, down]
        })
        .collect()
}

fn us(shiller: &Shiller) -> Result<Us> {
    let text = std::fs::read_to_string(DOW).with_context(|| format!("讀不到 {DOW}"))?;
    let (mut dates, mut close) = (Vec::new(), Vec::new());
    for line in text.lines().skip(1) {
        let c: Vec<&str> = line.split(',').collect();
        ensure!(c.len() >= 5, "道瓊資料格式不對：{line}");
        dates.push(c[0].parse::<NaiveDate>()?);
        close.push(c[4].parse::<f64>()?);
    }
    ensure!(dates.windows(2).all(|w| w[0] < w[1]) && close.iter().all(|c| *c > 0.0), "道瓊資料的日期或價格不對");
    let r: Col = (0..close.len()).map(|i| (i > 0 && (dates[i] - dates[i - 1]).num_days() <= GAP_DAYS).then(|| (close[i] / close[i - 1]).ln())).collect();
    let p = price_clues(&close, &r);
    let x = (0..close.len())
        .map(|i| {
            let s = shiller.clues(dates[i]);
            std::array::from_fn(|j| if j < PRICE { p[j][i] } else { s[j - PRICE] })
        })
        .collect();
    let y = answers(&close, |i, k| r[i + 1..=i + k].iter().all(Option::is_some));
    Ok(Us { dates, x, y })
}

struct Fit {
    scale: Vec<(f64, f64)>,
    b0: f64,
    b: Vec<f64>,
}

/// 和大盤模型相同：標準化（樣本標準差）後做 L2 邏輯迴歸
fn fit(u: &Us, rows: &[usize], cols: usize, ev: usize) -> (Fit, f64) {
    let x: Vec<Vec<f64>> = (0..cols).map(|j| rows.iter().map(|&i| u.x[i][j].expect("已篩選")).collect()).collect();
    let y: Vec<f64> = rows.iter().map(|&i| f64::from(u8::from(u.y[ev][i].expect("已篩選")))).collect();
    let scale: Vec<(f64, f64)> = x
        .iter()
        .map(|c| {
            let m = mean(c);
            let s = (c.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (c.len() - 1) as f64).sqrt();
            (m, if s == 0.0 { 1.0 } else { s })
        })
        .collect();
    let z: Vec<Vec<f64>> = x.iter().zip(&scale).map(|(c, (m, s))| c.iter().map(|v| (v - m) / s).collect()).collect();
    let (b0, b) = logistic_l2(&z, &y, C);
    (Fit { scale, b0, b }, mean(&y))
}

impl Fit {
    fn chance(&self, x: &[Option<f64>]) -> Option<f64> {
        let mut z = self.b0;
        for (j, (m, s)) in self.scale.iter().enumerate() {
            z += self.b[j] * (x[j]? - m) / s;
        }
        Some(sigmoid(z))
    }
}

/// `year` 年初時已經知道結果、線索齊全的道瓊日子；`from` 是從哪一年起
fn known(u: &Us, year: i32, ev: usize, cols: usize, from: i32) -> Vec<usize> {
    let first = u.dates.partition_point(|d| d.year() < year);
    (0..first.saturating_sub(WHEN[ev / 2])).filter(|&i| u.dates[i].year() >= from && u.y[ev][i].is_some() && u.x[i][..cols].iter().all(Option::is_some)).collect()
}

/// 每一天、每一件事：對手的機會、平常的比例、實際
struct Rival {
    years: Vec<i32>,
    p: Vec<Vec<Option<(f64, f64)>>>,
    y: Vec<Vec<Option<bool>>>,
}

struct Score {
    /// 每天的 d（8 件事平均）和那天是哪一年
    d: Vec<(i32, f64)>,
    side: [f64; 2],
    /// 每件事：（Brier 比對手小多少、新的 BSS、對手的 BSS、實際比例、對手平均、新的平均）
    each: Vec<[f64; 6]>,
}

fn score(rv: &Rival, p: &[Vec<Option<f64>>], years: (i32, i32)) -> Score {
    let n = rv.years.len();
    let mut d = vec![(0.0, 0usize); n];
    let mut each = Vec::new();
    for ev in 0..EVENTS {
        let rows: Vec<(usize, [f64; 6])> = (0..n)
            .filter(|&i| (years.0..=years.1).contains(&rv.years[i]))
            .filter_map(|i| {
                let ((old, usual), new, y) = (rv.p[ev][i]?, p[ev][i]?, f64::from(u8::from(rv.y[ev][i]?)));
                Some((i, [(old - y).powi(2), (new - y).powi(2), (usual - y).powi(2), y, old, new]))
            })
            .collect();
        let m = rows.len() as f64;
        let [a, b, u, y, old, new] = std::array::from_fn(|j| rows.iter().map(|r| r.1[j]).sum::<f64>() / m);
        for (i, r) in &rows {
            d[*i].0 += (r[0] - r[1]) / a;
            d[*i].1 += 1;
        }
        each.push([1.0 - b / a, 1.0 - b / u, 1.0 - a / u, y, old, new]);
    }
    let side = [0, 1].map(|s| (0..WHEN.len()).map(|t| each[2 * t + s][0]).sum::<f64>() / WHEN.len() as f64);
    Score { d: (0..n).filter(|&i| d[i].1 > 0).map(|i| (rv.years[i], d[i].0 / EVENTS as f64)).collect(), side, each }
}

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

/// 整年重抽 5,000 次：平均大於 0 的比例
fn by_years(d: &[(i32, f64)]) -> f64 {
    let mut years: BTreeMap<i32, (f64, f64)> = BTreeMap::new();
    for (y, v) in d {
        let e = years.entry(*y).or_default();
        *e = (e.0 + v, e.1 + 1.0);
    }
    let v: Vec<(f64, f64)> = years.into_values().collect();
    let mut rng = Rng(SEED);
    let wins = (0..5000).filter(|_| (0..v.len()).map(|_| v[rng.below(v.len())].0).sum::<f64>() > 0.0).count();
    wins as f64 / 5000.0
}

/// 一次抽連續 30 天，重抽 2,000 次：平均大於 0 的比例
fn by_blocks(d: &[(i32, f64)]) -> f64 {
    let mut rng = Rng(SEED);
    let wins = (0..2000)
        .filter(|_| {
            let (mut sum, mut got) = (0.0, 0);
            while got < d.len() {
                let len = 30.min(d.len() - got);
                let s = rng.below(d.len() - len + 1);
                sum += d[s..s + len].iter().map(|x| x.1).sum::<f64>();
                got += len;
            }
            sum > 0.0
        })
        .count();
    wins as f64 / 2000.0
}

fn gain(s: &Score) -> f64 {
    s.d.iter().map(|x| x.1).sum::<f64>() / s.d.len() as f64
}

fn report(s: &Score, sure: f64) -> Value {
    let each: Vec<Value> = s
        .each
        .iter()
        .enumerate()
        .map(|(ev, e)| {
            let k = WHEN[ev / 2];
            json!({"事件": format!("第 {k} 天{}{}", if k == 5 { "收盤" } else { "為止曾經" }, if ev % 2 == 0 { "漲" } else { "跌" }),
                "Brier 小了": e[0], "BSS 新的": e[1], "BSS 對手": e[2], "實際比例": e[3], "對手平均說": e[4], "新的平均說": e[5]})
        })
        .collect();
    json!({"天數": s.d.len(), "平均 d": gain(s), "可行機率": sure, "漲的 4 件事": s.side[0], "跌的 4 件事": s.side[1], "每一件": each})
}

fn show(name: &str, s: &Score, sure: f64) {
    println!(
        "{name}：{} 天，平均比對手準 {:+.2}%、可行機率 {:.1}%；漲 {:+.2}%、跌 {:+.2}%",
        s.d.len(), gain(s) * 100.0, sure * 100.0, s.side[0] * 100.0, s.side[1] * 100.0
    );
    for (ev, e) in s.each.iter().enumerate() {
        println!(
            "   第 {:>2} 天{}：{:+.2}%（BSS {:+.3}，對手 {:+.3}）；實際 {:.1}%，對手平均說 {:.1}%、新的 {:.1}%",
            WHEN[ev / 2], if ev % 2 == 0 { "漲" } else { "跌" }, e[0] * 100.0, e[1], e[2], e[3] * 100.0, e[4] * 100.0, e[5] * 100.0
        );
    }
}

/// 把 `work` 裡的每一件事分給幾條執行緒做，照順序收回來
fn spread<T: Send>(threads: usize, work: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let mut got: Vec<(usize, T)> = std::thread::scope(|s| {
        let hs: Vec<_> = (0..threads)
            .map(|_| {
                s.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        if i >= work {
                            return mine;
                        }
                        mine.push((i, f(i)));
                    }
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().expect("計算中斷")).collect()
    });
    got.sort_by_key(|x| x.0);
    got.into_iter().map(|x| x.1).collect()
}

/// 第一關：道瓊 1906–2005，短記憶對長記憶
fn one(u: &Us, threads: usize) -> Value {
    let n = u.dates.len();
    let years: Vec<i32> = (ONE.0..=ONE.1).collect();
    // 每一年 × 每一件事：（天, 短, 短的平常, 長一, 長二）
    let got = spread(threads, years.len() * EVENTS, |w| {
        let (year, ev) = (years[w / EVENTS], w % EVENTS);
        let (short, usual) = fit(u, &known(u, year, ev, PRICE, year - SHORT), PRICE, ev);
        let (long1, _) = fit(u, &known(u, year, ev, PRICE, 0), PRICE, ev);
        let (long2, _) = fit(u, &known(u, year, ev, ALL, 0), ALL, ev);
        let days = u.dates.partition_point(|d| d.year() < year)..u.dates.partition_point(|d| d.year() <= year);
        let day = |i: usize| Some((i, short.chance(&u.x[i])?, usual, long1.chance(&u.x[i])?, long2.chance(&u.x[i])?));
        (ev, days.filter_map(day).collect::<Vec<_>>())
    });
    let mut rv = Rival { years: u.dates.iter().map(|d| d.year()).collect(), p: vec![vec![None; n]; EVENTS], y: u.y.clone() };
    // 長一、長二自己的成績，和各一半合起來的成績
    let mut ways = vec![vec![vec![None; n]; EVENTS]; 4];
    for (ev, days) in got {
        for (i, s, usual, l1, l2) in days {
            rv.p[ev][i] = Some((s, usual));
            for (w, p) in [half(s, l1), half(s, l2), l1, l2].into_iter().enumerate() {
                ways[w][ev][i] = Some(p);
            }
        }
    }
    let names = ["新的做法一：短＋長（6 個價格線索）各一半", "新的做法二：短＋長（再加席勒 2 個線索）各一半", "只描述：只用長記憶（6 個）", "只描述：只用長記憶（8 個）"];
    let scores: Vec<Score> = ways.iter().map(|p| score(&rv, p, ONE)).collect();
    let sure: Vec<f64> = scores.iter().map(|s| by_years(&s.d)).collect();
    for ((name, s), p) in names.iter().zip(&scores).zip(&sure) {
        show(name, s, *p);
    }
    for (a, b) in [(1906, 1925), (1926, 1945), (1946, 1965), (1966, 1985), (1986, 2005)] {
        println!("   只描述：{a}–{b} 年，做法一 {:+.2}%、做法二 {:+.2}%", gain(&score(&rv, &ways[0], (a, b))) * 100.0, gain(&score(&rv, &ways[1], (a, b))) * 100.0);
    }
    let best = usize::from(gain(&scores[1]) > gain(&scores[0]));
    let ok = gain(&scores[best]) > 0.0 && sure[best] >= 0.9 && scores[best].side.iter().all(|x| *x >= 0.0);
    println!("當選：{}；{}", names[best], if ok { "通過" } else { "沒有通過" });
    json!({"做法": names[..].iter().zip(&scores).zip(&sure).map(|((n, s), p)| json!({"名稱": n, "成績": report(s, *p)})).collect::<Vec<_>>(),
        "當選": best, "線索數": if best == 0 { PRICE } else { ALL }, "通過": ok})
}

/// 第二、三關：台股。現在的模型，對「現在的模型＋用道瓊學的模型」各一半
fn taiwan(store: &SqliteStorage, u: &Us, shiller: &Shiller, cols: usize, years: (i32, i32), threads: usize) -> Result<(Score, Score, f64)> {
    let inp = fincial_app::next5::inputs(store)?;
    let n = inp.dates.len();
    let days: Vec<Vec<Option<WalkDay>>> = spread(threads.min(4), WHEN.len(), |t| {
        if WHEN[t] == 5 { next5::walk_forward_spec(&inp, TWO.0, FIVE) } else { ahead::walk_forward(&inp, TWO.0, WHEN[t]) }
    });
    let mut rv = Rival { years: inp.dates.iter().map(|d| d.year()).collect(), p: Vec::new(), y: answers(&inp.close, |_, _| true) };
    for d in &days {
        rv.p.push(d.iter().map(|x| x.as_ref().map(|w| (w.up, w.base_up))).collect());
        rv.p.push(d.iter().map(|x| x.as_ref().map(|w| (w.down, w.base_down))).collect());
    }
    let last = rv.years.last().copied().unwrap_or(0);
    let list: Vec<i32> = (years.0..=years.1.min(last)).collect();
    let fits = spread(threads, list.len() * EVENTS, |w| {
        let (year, ev) = (list[w / EVENTS], w % EVENTS);
        fit(u, &known(u, year, ev, cols, 0), cols, ev).0
    });
    let (mut both, mut alone) = (vec![vec![None; n]; EVENTS], vec![vec![None; n]; EVENTS]);
    for i in 0..n {
        let Some(at) = list.iter().position(|y| *y == rv.years[i]) else { continue };
        let s = shiller.clues(inp.dates[i]);
        let x: [Option<f64>; ALL] = std::array::from_fn(|j| if j < PRICE { inp.features[j][i].filter(|v| v.is_finite()) } else { s[j - PRICE] });
        for ev in 0..EVENTS {
            if let (Some((now, _)), Some(p)) = (rv.p[ev][i], fits[at * EVENTS + ev].chance(&x[..cols])) {
                (both[ev][i], alone[ev][i]) = (Some(half(now, p)), Some(p));
            }
        }
    }
    let s = score(&rv, &both, years);
    let sure = by_blocks(&s.d);
    Ok((s, score(&rv, &alone, years), sure))
}

/// 不算成績：台股的 6 個價格線索用同一個函式算，和資料庫裡的比對
fn check(store: &SqliteStorage, u: &Us, shiller: &Shiller) -> Result<()> {
    let tri = store.series("tri:TAIEX:price", None, None)?;
    let inp = fincial_app::next5::inputs(store)?;
    // 線索是用含息報酬指數自己的日曆算的（FinMind 有 52 天的加權指數沒有成交量，那些天也算在內）
    let close: Vec<f64> = tri.iter().map(|x| x.1).collect();
    let r = ops::log_returns(&close.iter().map(|c| Some(*c)).collect::<Vec<_>>());
    let mine = price_clues(&close, &r);
    let at: std::collections::HashMap<NaiveDate, usize> = tri.iter().enumerate().map(|(i, x)| (x.0, i)).collect();
    for (j, col) in mine.iter().enumerate() {
        let (mut seen, mut worst) = (0, 0f64);
        for (d, b) in inp.dates.iter().zip(&inp.features[j]) {
            if let (Some(a), Some(b)) = (at.get(d).and_then(|&i| col[i]), b) {
                seen += 1;
                worst = worst.max((a - b).abs());
            }
        }
        println!("線索 {}：比對 {seen} 天，最大差 {worst:.1e}", next5::FEATURES[j]);
    }
    let full = |c: usize| u.x.iter().filter(|x| x[..c].iter().all(Option::is_some)).count();
    println!("道瓊 {} 天，6 個線索齊全 {} 天，8 個齊全 {} 天（從 {:?} 起）", u.dates.len(), full(PRICE), full(ALL), u.x.iter().position(|x| x.iter().all(Option::is_some)).map(|i| u.dates[i]));
    println!("席勒本益比到 {}-{:02}，之後十年平均獲利每年 ×{:.3}", shiller.last_cape / 12, shiller.last_cape % 12 + 1, shiller.growth);
    for d in ["1929-09-03", "1982-08-12", "2000-01-14", "2009-03-09", "2023-08-31", "2026-12-21"] {
        let d: NaiveDate = d.parse()?;
        let m = month_of(d) - 3;
        println!("  {d}：3 個月前的席勒本益比 {:.1}，貴不貴 {:+.2}，利率一年變化 {:+.2}", shiller.cape[&m].exp(), shiller.clues(d)[0].unwrap_or(f64::NAN), shiller.clues(d)[1].unwrap_or(f64::NAN));
    }
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let step = args.first().cloned().unwrap_or_default();
    let threads = args.iter().position(|a| a == "--threads").and_then(|i| args.get(i + 1)?.parse().ok()).unwrap_or(3);
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db).with_context(|| format!("無法開啟 {db}"))?;
    let bonds = store.series("bond:United States 10-Year:value", None, None)?;
    let shiller = Shiller::read(&std::fs::read_to_string(SHILLER).with_context(|| format!("讀不到 {SHILLER}"))?, &bonds)?;
    let u = us(&shiller)?;
    if step == "check" {
        return check(&store, &u, &shiller);
    }
    let mut out: Value = std::fs::read(OUT).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_else(|| json!({"rule": RULE}));
    let (key, before) = match step.as_str() {
        "one" => ("第一關", None),
        "two" => ("第二關", Some("第一關")),
        "three" => ("第三關", Some("第二關")),
        _ => bail!("用法：market_us_history check|one|two|three [--threads 3]"),
    };
    ensure!(out[key].is_null(), "{key}已經跑過，只跑一次");
    if let Some(b) = before {
        ensure!(out[b]["通過"] == json!(true), "{b}沒有通過，不往下跑");
    }
    if step == "one" {
        out[key] = one(&u, threads);
    } else {
        let cols = out["第一關"]["線索數"].as_u64().context("第一關沒有線索數")? as usize;
        let last = step == "three";
        let years = if last { THREE } else { TWO };
        let (s, alone, sure) = taiwan(&store, &u, &shiller, cols, years, threads)?;
        show(&format!("{key}（台股 {} 起）", years.0), &s, sure);
        println!("   只描述：只用道瓊學的模型，平均 {:+.2}%", gain(&alone) * 100.0);
        let ok = gain(&s) > 0.0 && sure >= if last { 0.8 } else { 0.95 } && s.side.iter().all(|x| *x >= 0.0) && (!last || s.each.iter().all(|e| e[1] > 0.0));
        println!("{}", if ok { "通過" } else { "沒有通過" });
        out[key] = json!({"成績": report(&s, sure), "只用道瓊學的": report(&alone, by_blocks(&alone.d)), "通過": ok});
    }
    std::fs::write(OUT, serde_json::to_string_pretty(&out)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sheet(months: i32, last_cape: i32) -> String {
        let mut s = String::from("month,price,dividend,earnings,cpi,gs10,cape,price_source\n");
        for m in 0..months {
            let price = 100.0 * 1.01f64.powi(m);
            // 十年平均獲利每年成長 6%
            let cape = if m <= last_cape { (price / (5.0 * 1.06f64.powf(f64::from(m) / 12.0))).to_string() } else { String::new() };
            s += &format!("{}-{:02},{price},,,,{},{cape},x\n", 1900 + m / 12, m % 12 + 1, 3.0 + 0.01 * f64::from(m));
        }
        s
    }

    #[test]
    fn missing_cape_keeps_growing_at_the_last_speed() {
        let full = Shiller::read(&sheet(240, 239), &[]).unwrap();
        let cut = Shiller::read(&sheet(240, 200), &[]).unwrap();
        assert!((cut.growth - 1.06).abs() < 1e-9);
        for (m, v) in &full.cape {
            assert!((cut.cape[m] - v).abs() < 1e-9);
        }
    }

    #[test]
    fn shiller_clues_only_use_months_already_published() {
        let text = sheet(240, 239);
        let whole = Shiller::read(&text, &[]).unwrap();
        // 1915-06 只看得到 1915-03 以前的本益比、1915-05 以前的利率
        let d: NaiveDate = "1915-06-30".parse().unwrap();
        let head = |upto: &str| text.lines().take_while(|l| !l.starts_with(upto)).collect::<Vec<_>>().join("\n");
        let early = Shiller::read(&head("1915-04"), &[]).unwrap();
        assert_eq!(early.clues(d)[0], whole.clues(d)[0]);
        assert!((whole.clues(d)[1].unwrap() - 0.12).abs() < 1e-9);
        assert_eq!(Shiller::read(&head("1915-06"), &[]).unwrap().clues(d)[1], whole.clues(d)[1]);
        // 不到 10 年的本益比不算
        assert_eq!(whole.clues("1909-12-31".parse().unwrap())[0], None);
    }

    #[test]
    fn windows_across_a_long_closure_do_not_count() {
        let close: Vec<f64> = (0..40).map(|i| 100.0 + f64::from(i)).collect();
        // 第 10 天是長休市後的第一天
        let y = answers(&close, |i, k| !(i + 1..=i + k).contains(&10));
        assert_eq!(y[0][4], Some(true));
        assert_eq!(y[0][5], None);
        assert_eq!(y[0][9], None);
        assert_eq!(y[0][10], Some(true));
        assert_eq!(y[1][10], Some(false));
        assert_eq!(y[7][9], None);
        // 還沒滿的窗口也不算
        assert_eq!(y[0][35], None);
    }
}

//! 大盤燈號的未來 30 個交易日（docs/preregistration/market_light_30d.md）。
//!
//! 第 1–5 天就是今天的燈號（[`crate::next5`]：第 5 天收盤漲、跌超過 2% 的機會）。這裡算第 6–30 天，第 k 天問的是：
//! 到那天為止，收盤「曾經」比今天高 [`threshold`]`(k)` 以上、低 `threshold(k)` 以上的機會，和平常比差多少。
//! 第 20 天就是卡片上「一個月內漲、跌超過 8%」的那兩個機會。模型和 5 天的相同，只有要猜的事不同。

use serde::{Deserialize, Serialize};

use crate::next5::{self, DayModel, Inputs, LIGHTS, WalkDay, light_level, market_edge};

/// 第幾天到第幾天是這裡算的（更前面的是今天的燈號）
pub const FIRST: usize = next5::HORIZON + 1;
pub const LAST: usize = 30;
/// 有單獨檢驗的日子；其他天看最靠近的那一個（[`check_day`]）。2026-12-22 三天都通過，所以整排都有燈號
pub const CHECKS: [usize; 3] = [10, 20, 30];
/// 這裡記進預測對帳的日子（第 20 天由大盤拐點燈號那一步記，見 `crates/app/src/marketturn.rs`）
pub const LOGGED: [usize; 2] = [10, 30];

/// 檢驗時算出紅色系、綠色系的日子，20 個交易日後收盤比那天高的比例（`data/market_light_30d.json`，2026-12-22；只當參考）。
/// 燈號說的是大漲、大跌的機會，不是一定會漲或跌：頁面和 AI 對話寫出來，免得看到綠就以為會跌
pub const LATER: [Later; 2] = [
    Later { from: 2012, to: Some(2022), red: 0.6082, green: 0.6609, all: 0.6040 },
    Later { from: 2023, to: None, red: 0.8169, green: 0.5812, all: 0.6902 },
];

/// [`LATER`] 的一段期間：哪一年到哪一年（沒有 `to` 是到現在）、三種日子之後漲的比例。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Later {
    pub from: i32,
    pub to: Option<i32>,
    pub red: f64,
    pub green: f64,
    /// 全部的日子
    pub all: f64,
}

/// 未來的一格：從今天到第 `day` 個交易日為止的兩個機會、平常的比例，和換成的燈號。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AheadDay {
    pub day: usize,
    /// 漲跌的門檻（[`threshold`]）
    pub threshold: f64,
    pub up: f64,
    pub down: f64,
    pub base_up: f64,
    pub base_down: f64,
    pub light: String,
}

/// 第 k 天的漲跌門檻：20 天 8%，其他天照天數的平方根，每一天的平常比例才差不多。
pub fn threshold(k: usize) -> f64 {
    0.08 * (k as f64 / 20.0).sqrt()
}

/// 第 k 天看哪一個檢查日：6–14 → 10、15–24 → 20、25–30 → 30（一樣近時看後面的）。
pub fn check_day(k: usize) -> usize {
    CHECKS.into_iter().rev().min_by_key(|c| c.abs_diff(k)).expect("有檢查日")
}

/// 第 i 天之後 k 天內，收盤有沒有曾經漲、跌超過門檻；還沒滿 k 天時是 None。
pub fn touched(close: &[f64], i: usize, k: usize) -> Option<(bool, bool)> {
    let after = close.get(i + 1..=i + k)?;
    let (hi, lo) = after.iter().fold((f64::NEG_INFINITY, f64::INFINITY), |(h, l), &c| (h.max(c), l.min(c)));
    Some((hi / close[i] - 1.0 >= threshold(k), lo / close[i] - 1.0 <= -threshold(k)))
}

fn labels(inp: &Inputs, rows: &[usize], k: usize) -> (Vec<f64>, Vec<f64>) {
    let one = |b: bool| f64::from(u8::from(b));
    rows.iter().map(|&i| touched(&inp.close, i, k).map(|(u, d)| (one(u), one(d))).expect("訓練的日子都已經知道結果")).unzip()
}

/// 逐年重新訓練的樣本外機會（和 [`next5::walk_forward_spec`] 相同的切法）。
pub fn walk_forward(inp: &Inputs, first_year: i32, k: usize) -> Vec<Option<WalkDay>> {
    next5::walk_forward_with(inp, first_year, k, |rows| labels(inp, rows, k))
}

/// 用全部已經知道第 k 天結果的日子訓練，算今天的兩個機會和平常的比例。
pub fn today(inp: &Inputs, k: usize) -> Result<WalkDay, String> {
    next5::chances_today(inp, k, |rows| labels(inp, rows, k))
}

/// 今天往後第 6–30 天每一格的燈號。有一天算不出來就整排不給。
pub fn next30(inp: &Inputs) -> Result<Vec<AheadDay>, String> {
    (FIRST..=LAST).map(|day| Ok(cell(day, today(inp, day)?))).collect()
}

/// 第 `day` 天的兩個機會換成一格
pub fn cell(day: usize, w: WalkDay) -> AheadDay {
    let light = LIGHTS[light_level(market_edge(w.up, w.down, w.base_up, w.base_down))].to_string();
    AheadDay { day, threshold: threshold(day), up: w.up, down: w.down, base_up: w.base_up, base_down: w.base_down, light }
}

/// 用 `m` 算 `row`（[`next5::latest`]）那天的一格。第 5 天和今天的燈號一樣：兩個加起來超過 1 時等比例縮到 1
pub fn cell_of(m: &DayModel, row: &[f64]) -> AheadDay {
    let mut w = m.chances(row);
    if m.day == next5::HORIZON {
        (w.up, _, w.down) = next5::split(w.up, w.down);
    }
    AheadDay { threshold: m.threshold, ..cell(m.day, w) }
}

/// 今天（第 5 天）和第 6–30 天的模型：和 [`next5::next5`]、[`next30`] 用同樣的資料、同樣的算法訓練，只是把係數留下來。
pub fn models(inp: &Inputs) -> Result<Vec<DayModel>, String> {
    let rest = (FIRST..=LAST).map(|day| next5::model_with(inp, day, threshold(day), |rows| labels(inp, rows, day)));
    std::iter::once(next5::five_model(inp)).chain(rest).collect()
}

/// 連續同一種燈號的合成一段：(從第幾天, 到第幾天, 燈號)。第 1–5 天是今天的燈號 `now`。
pub fn runs<'a>(now: &'a str, days: &'a [AheadDay]) -> Vec<(usize, usize, &'a str)> {
    let mut out = vec![(1, next5::HORIZON, now)];
    for d in days {
        match out.last_mut() {
            Some(r) if r.2 == d.light => r.1 = d.day,
            _ => out.push((d.day, d.day, &d.light)),
        }
    }
    out
}

/// 預測對帳的種類名稱（只有 [`LOGGED`] 的日子）；結果由 [`touched`] 判斷，和模型的答案相同。
pub fn kind(day: usize, up: bool) -> String {
    format!("大盤 {day} 日內{} ≥ {:.1}%", if up { "漲" } else { "跌" }, threshold(day) * 100.0)
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::next5::FEATURES;
    use chrono::NaiveDate;

    #[test]
    fn thresholds_and_check_days() {
        assert_eq!(threshold(20), 0.08);
        assert_eq!([10, 30].map(|k| format!("{:.1}", threshold(k) * 100.0)), ["5.7", "9.8"]);
        let days: Vec<usize> = [6, 14, 15, 24, 25, 30].map(check_day).to_vec();
        assert_eq!(days, [10, 10, 20, 20, 30, 30]);
        assert_eq!([kind(10, true), kind(30, false)], ["大盤 10 日內漲 ≥ 5.7%", "大盤 30 日內跌 ≥ 9.8%"]);
    }

    /// 曾經碰到就算，之後跌回來也算；兩邊可以都碰到；還沒滿天數的不知道
    #[test]
    fn touching_counts_even_if_it_comes_back() {
        let close = [100.0, 104.4, 95.0, 100.0, 100.0, 100.0, 100.0, 100.0];
        // 第 6 天的門檻是 4.38%
        assert_eq!(touched(&close, 0, 6), Some((true, true)));
        assert_eq!(touched(&close, 1, 6), Some((false, true)));
        assert_eq!(touched(&close, 2, 6), None, "只剩 5 天，還不知道");
    }

    #[test]
    fn same_lights_are_joined() {
        let d = |day: usize, light: &str| AheadDay { day, threshold: 0.0, up: 0.0, down: 0.0, base_up: 0.0, base_down: 0.0, light: light.into() };
        let days = [d(6, "灰"), d(7, "淺綠"), d(8, "淺綠"), d(9, "綠")];
        assert_eq!(runs("灰", &days), [(1, 6, "灰"), (7, 8, "淺綠"), (9, 9, "綠")]);
        assert_eq!(runs("紅", &[]), [(1, 5, "紅")]);
    }

    /// 人造資料：第一個特徵每 40 天高低輪流，高的時候之後一直漲、低的時候一直跌
    pub(crate) fn waves(n: usize) -> Inputs {
        let high = |i: usize| (i / 40).is_multiple_of(2);
        let mut close = vec![100.0f64];
        for i in 1..n {
            let wave = if i % 2 == 0 { 0.004 } else { -0.004 };
            close.push(close[i - 1] * (1.0 + wave + if high(i - 1) { 0.012 } else { -0.012 }));
        }
        let noise = |i: usize, j: usize| ((i * 31 + j * 17) % 13) as f64;
        let features = (0..FEATURES.len()).map(|j| (0..n).map(|i| Some(if j == 0 { f64::from(u8::from(high(i))) } else { noise(i, j) })).collect()).collect();
        let first = NaiveDate::from_ymd_opt(2010, 1, 1).unwrap();
        Inputs { dates: (0..n).map(|i| first + chrono::Days::new(i as u64)).collect(), close, features }
    }

    /// 今天是高的（第 880–899 天），整排都應該是紅色系
    #[test]
    fn a_strong_day_is_red_all_the_way() {
        let inp = waves(900);
        let days = next30(&inp).unwrap();
        assert_eq!((days.len(), days[0].day, days[24].day), (25, 6, 30));
        assert!(days[..10].iter().all(|d| ["深紅", "紅", "淺紅"].contains(&d.light.as_str())), "{days:?}");
        assert!(days.iter().all(|d| (0.0..=1.0).contains(&d.up) && (0.0..=1.0).contains(&d.down)));
        // 逐年重新訓練只看年初以前：改掉最後一年的收盤，前面幾年的機會不變
        let wf = walk_forward(&inp, 2011, 10);
        let mut later = inp.until(899);
        let cut = inp.dates.partition_point(|d| *d < NaiveDate::from_ymd_opt(2012, 1, 1).unwrap());
        later.close[cut..].iter_mut().for_each(|c| *c *= 1.5);
        let again = walk_forward(&later, 2011, 10);
        assert!(wf[..cut].iter().any(Option::is_some) && wf[..cut] == again[..cut]);
    }
}

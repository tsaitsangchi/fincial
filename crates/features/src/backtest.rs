//! 部位回測（和 `ml/turning_points.py` 的 `backtest` 相同）：+1 = 0050、−1 = 00632R、0 = 空手，可以是分數。
//!
//! - 今天收盤決定部位、明天收盤成交：第 t 天的報酬用第 t − 1 天決定的部位。
//! - 部位每變動 1 個單位成本 0.1%（0050 換到 00632R 是 2 個單位 = 0.2%），在成交那天扣。
//! - 擇時可行機率：每月「策略報酬 − 平均淨部位 × 0050 報酬」的平均大於 0 的 bootstrap 機率
//!   （和持有同樣平均部位的 0050 比；`ml/futures_strategies.py` 的 `boot_p`，2000 次）。
//!   亂數和 numpy 不同，所以這一項和 Python 會差一點（約 1 個百分點以內）；其他數字完全相同。

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};
use serde::Serialize;

/// 部位每變動 1 個單位的成本
pub const COST_UNIT: f64 = 0.001;
/// 00632R 上市（2014-10）前的模擬：0050 每日報酬的反向，每年扣 1%
pub const INV_FEE: f64 = 0.01;
const BOOT: usize = 2000;

/// 一段期間的成績。
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Metrics {
    /// 年化報酬
    pub ann: f64,
    /// 最大回撤（負數）
    pub mdd: f64,
    pub calmar: Option<f64>,
    /// 年化夏普值（每日淨報酬的平均 ÷ 標準差 × √252，不扣無風險利率）
    pub sharpe: f64,
    /// 平均淨部位（多 − 空）
    pub expo: f64,
    /// 每年部位變動的次數
    pub switches: f64,
    /// 擇時可行機率
    pub feasibility: f64,
    /// 賺錢的月份比例
    pub up_months: f64,
    pub days: usize,
    pub months: usize,
}

/// 每天的淨報酬：`pos[t]` 是第 t 天收盤決定的部位。
pub fn net_returns(pos: &[f64], r_long: &[f64], r_short: &[f64]) -> Vec<f64> {
    let n = pos.len();
    (0..n)
        .map(|t| {
            let p = if t == 0 { pos[0] } else { pos[t - 1] };
            let ret = if p > 0.0 {
                r_long[t] * p
            } else if p < 0.0 {
                r_short[t] * -p
            } else {
                0.0
            };
            let cost = if t >= 2 { (pos[t - 1] - pos[t - 2]).abs() * COST_UNIT } else { 0.0 };
            ret - cost
        })
        .collect()
}

/// 只看 `lo`–`hi`（含）的成績；`bench` 是同一段期間比較用的 0050 日報酬。
pub fn metrics(dates: &[NaiveDate], pos: &[f64], net: &[f64], bench: &[f64], lo: NaiveDate, hi: NaiveDate, seed: u64) -> Metrics {
    let sel: Vec<usize> = (0..dates.len()).filter(|&i| dates[i] >= lo && dates[i] <= hi).collect();
    let (first, last) = (sel[0], *sel.last().expect("期間內要有交易日"));
    let yrs = (dates[last] - dates[first]).num_days() as f64 / 365.25;
    let mut eq = 1.0;
    let mut peak = f64::NEG_INFINITY;
    let mut mdd = 0.0f64;
    for &i in &sel {
        eq *= 1.0 + net[i];
        peak = peak.max(eq);
        mdd = mdd.min(eq / peak - 1.0);
    }
    let ann = eq.powf(1.0 / yrs) - 1.0;
    let held: Vec<f64> = sel.iter().map(|&i| if i == 0 { pos[0] } else { pos[i - 1] }).collect();
    let expo = held.iter().sum::<f64>() / held.len() as f64;
    let switches = sel.windows(2).filter(|w| pos[w[1]] != pos[w[0]]).count() as f64 / yrs;
    let x: Vec<f64> = sel.iter().map(|&i| net[i]).collect();
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt();
    // 每月複利
    let mut months: Vec<(i32, u32, f64, f64)> = Vec::new();
    for &i in &sel {
        let key = (dates[i].year(), dates[i].month());
        match months.last_mut() {
            Some(m) if (m.0, m.1) == key => {
                m.2 *= 1.0 + net[i];
                m.3 *= 1.0 + bench[i];
            }
            _ => months.push((key.0, key.1, 1.0 + net[i], 1.0 + bench[i])),
        }
    }
    let excess: Vec<f64> = months.iter().map(|m| (m.2 - 1.0) - expo * (m.3 - 1.0)).collect();
    Metrics {
        ann,
        mdd,
        calmar: (mdd < 0.0).then(|| ann / mdd.abs()),
        sharpe: if sd > 0.0 { mean / sd * 252f64.sqrt() } else { 0.0 },
        expo,
        switches,
        feasibility: boot_p(&excess, seed),
        up_months: months.iter().filter(|m| m.2 > 1.0).count() as f64 / months.len() as f64,
        days: sel.len(),
        months: months.len(),
    }
}

/// 年化夏普值（給最佳化用，比 [`metrics`] 快）：只看 `sel` 這些天。
pub fn sharpe(net: &[f64], sel: std::ops::Range<usize>) -> f64 {
    let x = &net[sel];
    if x.len() < 2 {
        return 0.0;
    }
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let sd = (x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt();
    if sd > 0.0 { mean / sd * 252f64.sqrt() } else { 0.0 }
}

/// 平均大於 0 的 bootstrap 機率（少於 10 個數字時是 NaN）。
pub fn boot_p(x: &[f64], seed: u64) -> f64 {
    if x.len() < 10 {
        return f64::NAN;
    }
    let mut rng = SplitMix(seed);
    let n = x.len();
    let pos = (0..BOOT).filter(|_| (0..n).map(|_| x[rng.below(n)]).sum::<f64>() > 0.0).count();
    pos as f64 / BOOT as f64
}

/// 小型亂數產生器（SplitMix64），不另外加套件。
struct SplitMix(u64);

impl SplitMix {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// 含息、含分割與減資調整的每日報酬（和 `ml/turning_points.py` 的 `adj_returns` 相同）：
/// `closes` 是依日期排序的收盤價（> 0），`factors` 是那天的 參考價 ÷ 除權息（或減資）前收盤 的乘積。
pub fn adjusted_returns(closes: &[(NaiveDate, f64)], factors: &HashMap<NaiveDate, f64>) -> Vec<(NaiveDate, f64)> {
    closes
        .windows(2)
        .map(|w| (w[1].0, w[1].1 / (w[0].1 * factors.get(&w[1].0).copied().unwrap_or(1.0)) - 1.0))
        .collect()
}

/// 對齊交易日曆：沒有報酬的日子補 0，日曆以外的日子不用（和 pandas 的 reindex + fillna(0) 相同）。
pub fn align(returns: &[(NaiveDate, f64)], calendar: &[NaiveDate]) -> Vec<f64> {
    let map: HashMap<NaiveDate, f64> = returns.iter().copied().collect();
    calendar.iter().map(|d| map.get(d).copied().unwrap_or(0.0)).collect()
}

/// 00632R 的日報酬：上市以前用 0050 的反向、每年扣 1% 模擬（`first` 是 00632R 第一個有報酬的日子）。
pub fn inverse_with_history(r632: &[f64], r50: &[f64], calendar: &[NaiveDate], first: NaiveDate) -> Vec<f64> {
    calendar
        .iter()
        .enumerate()
        .map(|(i, d)| if *d >= first { r632[i] } else { -r50[i] - INV_FEE / 252.0 })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn positions_take_effect_the_next_day_and_pay_for_changes() {
        let pos = [1.0, 1.0, -1.0, -1.0, 0.0];
        let r_long = [0.01, 0.02, 0.03, 0.04, 0.05];
        let r_short = [-0.01, -0.02, -0.03, -0.04, -0.05];
        let net = net_returns(&pos, &r_long, &r_short);
        // 第 0 天用第 0 天的部位；第 3 天開始持有 00632R，並扣 2 個單位的成本；第 4 天空手前還是 00632R
        let want = [0.01, 0.02, 0.03, -0.04 - 2.0 * COST_UNIT, -0.05];
        for (a, b) in net.iter().zip(want) {
            assert!((a - b).abs() < 1e-15, "{net:?}");
        }
        let half = net_returns(&[0.5, 0.5, 0.0], &[0.0, 0.1, 0.1], &[0.0, -0.1, -0.1]);
        assert!((half[1] - 0.05).abs() < 1e-15 && (half[2] - 0.05).abs() < 1e-15);
    }

    #[test]
    fn metrics_of_a_simple_path() {
        let dates: Vec<NaiveDate> = ["2020-01-30", "2020-01-31", "2020-02-03", "2021-01-29"].iter().map(|s| d(s)).collect();
        let pos = [1.0; 4];
        let net = [0.1, -0.5, 0.2, 0.0];
        let m = metrics(&dates, &pos, &net, &net, dates[0], dates[3], 1);
        // 淨值 1.1 → 0.55 → 0.66 → 0.66：最大回撤 −50%（高點是第一天之後的 1.1）
        assert!((m.mdd + 0.5).abs() < 1e-12);
        let yrs = (dates[3] - dates[0]).num_days() as f64 / 365.25;
        assert!((m.ann - (0.66f64.powf(1.0 / yrs) - 1.0)).abs() < 1e-12);
        assert_eq!((m.days, m.months), (4, 3));
        assert!((m.expo - 1.0).abs() < 1e-12 && m.switches == 0.0);
        // 1 月 1.1 × 0.5 虧、2 月 +20% 賺、隔年 1 月持平：只有 1 個月賺
        assert!((m.up_months - 1.0 / 3.0).abs() < 1e-12);
    }

    #[test]
    fn bootstrap_sees_a_clear_edge() {
        let up: Vec<f64> = (0..60).map(|i| 0.01 + 0.001 * (i % 5) as f64).collect();
        assert_eq!(boot_p(&up, 3), 1.0);
        let down: Vec<f64> = up.iter().map(|v| -v).collect();
        assert_eq!(boot_p(&down, 3), 0.0);
        assert!(boot_p(&up[..5], 3).is_nan());
    }

    #[test]
    fn adjusted_returns_remove_the_dividend_drop() {
        let closes = [(d("2024-07-17"), 100.0), (d("2024-07-18"), 96.0), (d("2024-07-19"), 97.0)];
        let f = HashMap::from([(d("2024-07-18"), 96.0 / 100.0)]);
        let r = adjusted_returns(&closes, &f);
        assert!(r[0].1.abs() < 1e-12 && (r[1].1 - (97.0 / 96.0 - 1.0)).abs() < 1e-12);
        let cal = [d("2024-07-17"), d("2024-07-18"), d("2024-07-19"), d("2024-07-22")];
        assert_eq!(align(&r, &cal)[3], 0.0);
        let inv = inverse_with_history(&[9.0; 4], &[0.01; 4], &cal, d("2024-07-19"));
        assert!((inv[0] + 0.01 + INV_FEE / 252.0).abs() < 1e-15 && inv[2] == 9.0);
    }
}

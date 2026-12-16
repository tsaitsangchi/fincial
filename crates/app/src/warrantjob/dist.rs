//! 標的未來的漲跌分布（ml/warrants.py 的 forward_returns、forward_returns_long、vol_to_expiry）：
//! 歷史上風險模型預測波動和標的現在的預測波動相近（±5 個百分點）的所有個股日（2015 起，walk-forward），
//! 之後 h 個交易日的含息報酬；平均調成 0（不押方向），最低 −99%。

use std::collections::HashMap;

use anyhow::Result;
use chrono::{Datelike, NaiveDate};
use rusqlite::Connection;

use super::{H, VOL_BAND};
use crate::stockturn::pattern::Returns;
use crate::stockturn::pd::{np_mean, np_sum};

/// 持有到到期：交易日數取最接近的一個
pub const LONG_H: [usize; 7] = [20, 40, 60, 90, 120, 180, 250];

/// 一個分布：報酬（平均調成 0）和每一筆的月份（年 × 12 + 月 − 1，排序和 pandas 的 Period 相同）
#[derive(Clone, Debug, Default)]
pub struct Dist {
    pub r: Vec<f64>,
    pub months: Vec<i32>,
}

/// 每檔標的：H 日（dist）和到期用的各期間（long，順序同 LONG_H）
pub struct Dists {
    pub short: HashMap<String, Dist>,
    pub long: HashMap<String, Vec<Dist>>,
}

fn demean(r: Vec<f64>, months: Vec<i32>) -> Dist {
    let m = np_mean(&r);
    let r = r.into_iter().map(|x| { let v = x - m; if v < -0.99 { -0.99 } else { v } }).collect();
    Dist { r, months }
}

/// 讀 risk_predictions（walk-forward 的個股預測波動）和日 K，算出每檔標的的分布
pub fn build(conn: &Connection, today_vol: &[(String, f64)]) -> Result<Dists> {
    let mut st = conn.prepare(
        "SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' \
         AND scope = 'stock' AND metric = 'pred_vol_20' ORDER BY date, id",
    )?;
    let mut rows: Vec<(NaiveDate, String, f64)> = Vec::new();
    for r in st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)))? {
        let (d, id, v) = r?;
        rows.push((d.parse()?, id, v));
    }
    let mut cal: Vec<NaiveDate> = rows.iter().map(|r| r.0).collect();
    cal.dedup();
    let mut ids: Vec<String> = rows.iter().map(|r| r.1.clone()).collect();
    ids.sort();
    ids.dedup();
    let rt = Returns::new_from(conn, &ids, &cal, "2014-12-01")?;
    let pos: HashMap<NaiveDate, usize> = cal.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let n = rows.len();
    let mut r15 = Vec::with_capacity(n);
    let mut rl: Vec<Vec<f64>> = vec![Vec::with_capacity(n); LONG_H.len()];
    let mut months = Vec::with_capacity(n);
    for (d, s, _) in &rows {
        let i = pos[d];
        r15.push(rt.hold(s, i, H));
        for (k, &h) in LONG_H.iter().enumerate() {
            rl[k].push(rt.hold(s, i, h));
        }
        months.push(d.year() * 12 + d.month0() as i32);
    }
    let mut short = HashMap::new();
    let mut long = HashMap::new();
    for (sid, v) in today_vol {
        let near: Vec<usize> = (0..n).filter(|&i| (rows[i].2 - v).abs() <= VOL_BAND).collect();
        let keep: Vec<usize> = near.iter().copied().filter(|&i| !r15[i].is_nan()).collect();
        short.insert(sid.clone(), demean(keep.iter().map(|&i| r15[i]).collect(), keep.iter().map(|&i| months[i]).collect()));
        let per_h = (0..LONG_H.len())
            .map(|k| {
                let keep: Vec<usize> = near.iter().copied().filter(|&i| !rl[k][i].is_nan()).collect();
                demean(keep.iter().map(|&i| rl[k][i]).collect(), keep.iter().map(|&i| months[i]).collect())
            })
            .collect();
        long.insert(sid.clone(), per_h);
    }
    Ok(Dists { short, long })
}

/// 最接近 days 的期間（一樣近時取短的）在 LONG_H 的位置
pub fn nearest_h(days: f64) -> usize {
    let mut best = 0;
    for (k, &h) in LONG_H.iter().enumerate() {
        if (h as f64 - days).abs() < (LONG_H[best] as f64 - days).abs() {
            best = k;
        }
    }
    best
}

/// np.std（除以 n）
pub fn np_std(x: &[f64]) -> f64 {
    let m = np_sum(x) / x.len() as f64;
    let sq: Vec<f64> = x.iter().map(|v| { let d = v - m; d * d }).collect();
    (np_sum(&sq) / x.len() as f64).sqrt()
}

/// 到期為止的預測波動（年化）：最接近期間的報酬分布的對數標準差
pub fn vol_to_expiry(long: &[Dist], days: f64) -> f64 {
    let k = nearest_h(days);
    let lr: Vec<f64> = long[k].r.iter().map(|x| x.ln_1p()).collect();
    np_std(&lr) * (252.0 / LONG_H[k] as f64).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearest_period() {
        assert_eq!(LONG_H[nearest_h(19.0)], 20);
        assert_eq!(LONG_H[nearest_h(30.0)], 20, "一樣近取短的");
        assert_eq!(LONG_H[nearest_h(31.0)], 40);
        assert_eq!(LONG_H[nearest_h(400.0)], 250);
    }

    #[test]
    fn std_like_numpy() {
        // np.std([1, 2, 3, 4]) = 1.118033988749895
        assert_eq!(np_std(&[1.0, 2.0, 3.0, 4.0]), 1.118_033_988_749_895);
    }
}

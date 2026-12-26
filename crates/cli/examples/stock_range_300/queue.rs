//! 盤後定價交易：收盤以後還可以用收盤價買賣半小時，有多少人買不到、賣不掉
//! （docs/preregistration/stock_more_data.md 第四個）。

use std::path::Path;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use fincial_features::ops::Col;

use super::more::N;

/// 一檔一天：盤後成交、沒買到、沒賣掉的股數
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Queue {
    done: f64,
    buy: f64,
    sell: f64,
}

impl Queue {
    fn all(&self) -> f64 {
        self.done + self.buy + self.sell
    }

    /// 搶買程度：1 是只有買不到的，−1 是只有賣不掉的；沒有人排隊是 0
    fn rush(&self) -> f64 {
        if self.all() > 0.0 { (self.buy - self.sell) / self.all() } else { 0.0 }
    }
}

/// 一檔對齊日曆；一行是「日期,盤後成交,沒買到,沒賣掉」（張）。沒有資料的股票是空的檔，沒有檔是還沒抓
pub fn read(dir: &Path, id: &str, days: &[NaiveDate]) -> Result<Vec<Option<Queue>>> {
    let text = std::fs::read_to_string(dir.join(format!("{id}.csv"))).with_context(|| format!("還沒有抓 {id}"))?;
    let mut out = vec![None; days.len()];
    for l in text.lines() {
        let (d, rest) = l.split_once(',').context("一行要有四欄")?;
        let v: Vec<f64> = rest.split(',').map(|x| x.parse::<f64>().map(|x| x * 1000.0)).collect::<Result<_, _>>()?;
        let [done, buy, sell] = v[..] else { bail!("一行要有四欄：{l}") };
        if let Ok(t) = days.binary_search(&NaiveDate::parse_from_str(d, "%Y%m%d")?) {
            out[t] = Some(Queue { done, buy, sell });
        }
    }
    Ok(out)
}

/// 一檔的 8 個線索。`volume`：每天的全部成交股數；`moved`：每天的漲跌
pub fn columns(q: &[Option<Queue>], volume: &[Option<f64>], moved: &[Option<f64>]) -> Vec<Col> {
    // 過去 w 天（八成以上的日子有資料才算）
    let past = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| -> Option<Vec<f64>> {
        let v: Vec<f64> = ((t + 1).checked_sub(w)?..=t).filter_map(f).collect();
        (v.len() * 5 >= w * 4).then_some(v)
    };
    let sum = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>());
    let avg = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| past(t, w, f).map(|v| v.iter().sum::<f64>() / v.len() as f64);
    let rush = |t: usize| q[t].map(|x| x.rush());
    // 和成交量比的，兩邊都要有
    let part = |f: fn(&Queue) -> f64| move |t: usize| q[t].filter(|_| volume[t].is_some()).map(|x| f(&x));
    let (more, all, done) = (part(|x| x.buy - x.sell), part(Queue::all), part(|x| x.done));
    let traded = |t: usize| q[t].and(volume[t]);
    let share = |t: usize, w: usize, f: &dyn Fn(usize) -> Option<f64>| Some(sum(t, w, f)? / sum(t, w, &traded)?);
    let against = |t: usize| Some(-rush(t)? * moved[t].map(|m| if m == 0.0 { 0.0 } else { m.signum() })?);
    let on = |f: &dyn Fn(usize) -> Option<f64>| -> Col { (0..q.len()).map(|t| f(t).filter(|v| v.is_finite())).collect() };
    let out = vec![
        on(&|t| avg(t, 5, &rush)),
        on(&|t| avg(t, 20, &rush)),
        on(&|t| share(t, 5, &more)),
        on(&|t| share(t, 20, &more)),
        on(&|t| Some(avg(t, 5, &rush)? - avg(t, 60, &rush)?)),
        on(&|t| Some((share(t, 5, &all)? / share(t, 60, &all)?).ln())),
        on(&|t| share(t, 20, &done)),
        on(&|t| avg(t, 20, &against)),
    ];
    debug_assert_eq!(out.len(), N);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eight_clues_from_the_after_hours_queue() {
        let n = 80;
        // 前 75 天：成交 10、賣不掉 30（搶買 −0.75），股價漲；最後 5 天：成交 10、買不到 90（0.9），股價跌
        let q: Vec<Option<Queue>> = (0..n).map(|t| Some(if t < 75 { Queue { done: 10.0, buy: 0.0, sell: 30.0 } } else { Queue { done: 10.0, buy: 90.0, sell: 0.0 } })).collect();
        let volume = vec![Some(1000.0); n];
        let moved: Vec<Option<f64>> = (0..n).map(|t| Some(if t < 75 { 0.01 } else { -0.02 })).collect();
        let c = columns(&q, &volume, &moved);
        let at = |k: usize| c[k][n - 1].unwrap();
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} {b}");
        near(at(0), 0.9);
        near(at(1), (15.0 * -0.75 + 5.0 * 0.9) / 20.0);
        near(at(2), 0.09);
        near(at(3), (15.0 * -30.0 + 5.0 * 90.0) / 20_000.0);
        near(at(4), 0.9 - (55.0 * -0.75 + 5.0 * 0.9) / 60.0);
        near(at(5), (0.1f64 / ((55.0 * 40.0 + 5.0 * 100.0) / 60_000.0)).ln());
        near(at(6), 0.01);
        near(at(7), (15.0 * 0.75 + 5.0 * 0.9) / 20.0);
        assert!(c[4][58].is_none() && c[4][59].is_some(), "60 天才夠");
        // 只用當天以前的
        let mut early = q.clone();
        early[71..].fill(None);
        let d = columns(&early, &volume, &moved);
        assert!((0..N).all(|k| c[k][70] == d[k][70]) && d[0][75].is_none());
        // 沒有人排隊的日子算 0，不是沒有資料；整段都沒有人排隊，比不出變多還是變少
        let quiet = vec![Some(Queue { done: 0.0, buy: 0.0, sell: 0.0 }); n];
        let e = columns(&quiet, &volume, &moved);
        assert!(e[0][n - 1] == Some(0.0) && e[2][n - 1] == Some(0.0) && e[5][n - 1].is_none());
        // 停牌的日子（沒有成交量）不算進比例
        let mut stop = volume.clone();
        stop[77] = None;
        near(columns(&q, &stop, &moved)[2][n - 1].unwrap(), 0.09);
    }

    #[test]
    fn a_file_is_lined_up_with_the_calendar() {
        let dir = std::env::temp_dir().join(format!("fincial_queue_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("1101.csv"), "20240102,66,0,31\n20240104,3,5,0\n").unwrap();
        std::fs::write(dir.join("9999.csv"), "").unwrap();
        let days: Vec<NaiveDate> = ["2024-01-02", "2024-01-03", "2024-01-04"].map(|d| d.parse().unwrap()).into();
        let v = read(&dir, "1101", &days).unwrap();
        assert_eq!(v, [Some(Queue { done: 66_000.0, buy: 0.0, sell: 31_000.0 }), None, Some(Queue { done: 3000.0, buy: 5000.0, sell: 0.0 })]);
        assert!(read(&dir, "9999", &days).unwrap().iter().all(Option::is_none) && read(&dir, "1102", &days).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! 現行名單的做法：最近 60 個交易日的形狀，最像的 200 個過去例子裡一個月後上漲的比例（原始比例）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::Result;
use chrono::{Datelike, Duration, NaiveDate};

use super::data::{new_year, par, Dataset};
use crate::shape::{self, Sample, LOOK};
use crate::stockpath::{self, Library, K};

/// 每一年的圖庫：那年 1 月 1 日前 30 天以前的例子（太少的年份沒有）
pub struct Current {
    libs: BTreeMap<i32, Library>,
}

fn as_row(s: &Sample) -> stockpath::Row {
    stockpath::Row {
        date: s.date,
        sid: s.sid.clone(),
        m: s.m,
        trend: s.trend,
        gap: s.gap,
        v20: s.v20,
        up20: Some(s.up20).filter(|v| v.is_finite()),
        f: s.f.to_vec(),
        l: s.l.to_vec(),
    }
}

impl Current {
    pub fn new(samples: &[Sample]) -> Self {
        let rows: Vec<stockpath::Row> = samples.iter().map(as_row).collect();
        let mut libs = BTreeMap::new();
        if let (Some(a), Some(b)) = (rows.first(), rows.last()) {
            for year in a.date.year()..=b.date.year() {
                let lib = Library::build(&rows, new_year(year) - Duration::days(stockpath::GAP_DAYS));
                if lib.len() >= K * 5 {
                    libs.insert(year, lib);
                }
            }
        }
        Self { libs }
    }

    /// 原始比例（那一年沒有圖庫是 NaN）
    pub fn raw(&self, s: &Sample, buf: &mut Vec<(f64, u32)>) -> f64 {
        let Some(lib) = self.libs.get(&s.date.year()) else { return f64::NAN };
        let near = lib.nearest(&as_row(s).point(), K, buf);
        near.iter().map(|&i| lib.up20[i as usize]).sum::<f64>() / near.len() as f64
    }
}

/// `data` 每一列的原始比例（只算 `years` 裡、在選股範圍的；其他是 NaN）
pub fn raw_ratios(db: &Path, data: &Dataset, now: &Current, years: std::ops::Range<i32>, threads: usize) -> Result<Vec<f64>> {
    let mut want: HashMap<u32, HashMap<NaiveDate, usize>> = HashMap::new();
    for (i, r) in data.rows.iter().enumerate() {
        let day = data.days[r.day as usize];
        if r.panel && years.contains(&day.year()) {
            want.entry(r.sid).or_default().insert(day, i);
        }
    }
    let sids: Vec<u32> = want.keys().copied().collect();
    let got = par(
        threads,
        &sids,
        || Ok((shape::open(db)?, Vec::new())),
        |(conn, buf), sid| {
            let id = &data.sids[*sid as usize];
            let Some(frame) = shape::stock_frame(conn, id, None)? else { return Ok(Vec::new()) };
            let days: &HashMap<NaiveDate, usize> = &want[sid];
            let ks: HashSet<usize> = (LOOK..frame.dates.len()).filter(|&k| days.contains_key(&frame.dates[k])).collect();
            let mut ks: Vec<usize> = ks.into_iter().collect();
            ks.sort_unstable();
            Ok(shape::samples_at(id, &frame, None, ks, |_| true).iter().map(|s| (days[&s.date], now.raw(s, buf))).collect::<Vec<_>>())
        },
    )?;
    let mut out = vec![f64::NAN; data.rows.len()];
    for (i, v) in got.into_iter().flatten() {
        out[i] = v;
    }
    Ok(out)
}

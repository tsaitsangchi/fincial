//! 個股面板：選股範圍內每檔股票、每個交易日一列，包含特徵與標籤。
//!
//! 某月月底的選股範圍適用於「下一個交易日起到下一次調整日（含）」。
//! 標籤（t+1 開盤進場）只用來訓練與評估，特徵只用 t 收盤以前的資料。

use std::collections::{BTreeMap, HashMap};

use chrono::NaiveDate;
use fincial_core::{FeatureSetInfo, StockPanelRow, UniverseMember};

use crate::ops::Col;
use crate::stock::{self, FEATURE_NAMES, StockInputs};

pub const FEATURE_SET: &str = "stock";
/// 面板定義版本；特徵或標籤的計算方式改變時遞增。
pub const PANEL_VERSION: u32 = 3; // v3：加入 1 日標籤（t+1 開盤到 t+2 開盤），供每日調整的組合模擬
/// 標籤的持有天數（交易日）。
pub const LABEL_HORIZONS: [usize; 4] = [1, 10, 20, 40];
/// 同產業至少要有幾檔，才計算產業相對強弱。
const MIN_INDUSTRY_PEERS: usize = 3;

/// 面板欄位：特徵 → 產業相對 → 各天數的原始與超額報酬 → 進場限制旗標。
pub fn columns() -> Vec<String> {
    let mut c: Vec<String> = FEATURE_NAMES.iter().map(|s| s.to_string()).collect();
    c.push("ind_rel_20".into());
    for h in LABEL_HORIZONS {
        c.push(format!("fwd_ret_{h}"));
        c.push(format!("excess_{h}"));
    }
    c.push("entry_blocked_long".into());
    c.push("entry_blocked_short".into());
    c
}

pub fn info() -> FeatureSetInfo {
    FeatureSetInfo { name: FEATURE_SET.into(), version: PANEL_VERSION, columns: columns(), computed_at: None }
}

/// 每檔股票是選股範圍成員的交易日索引。
pub fn membership(calendar: &[NaiveDate], universe: &[UniverseMember]) -> BTreeMap<String, Vec<usize>> {
    let mut by_date: BTreeMap<NaiveDate, Vec<&str>> = BTreeMap::new();
    for m in universe.iter().filter(|m| m.selected()) {
        by_date.entry(m.rebalance_date).or_default().push(&m.stock_id);
    }
    let rebalances: Vec<NaiveDate> = by_date.keys().copied().collect();
    let mut out: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (k, r) in rebalances.iter().enumerate() {
        let until = rebalances.get(k + 1).copied();
        let days: Vec<usize> = calendar
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > *r && until.is_none_or(|u| **d <= u))
            .map(|(i, _)| i)
            .collect();
        for id in &by_date[r] {
            out.entry(id.to_string()).or_default().extend(&days);
        }
    }
    out
}

/// 建立面板。`load` 依股票代號載入資料；`industry_of` 回傳產業（沒有時給「未分類」）。
pub fn build<E>(
    calendar: &[NaiveDate],
    market_return: &[Option<f64>],
    universe: &[UniverseMember],
    industry_of: impl Fn(&str) -> String,
    mut load: impl FnMut(&str) -> Result<StockInputs, E>,
) -> Result<Vec<StockPanelRow>, E> {
    let n_feat = FEATURE_NAMES.len();
    let ncol = columns().len();
    let mut rows = Vec::new();
    for (id, days) in membership(calendar, universe) {
        let inp = load(&id)?;
        let adj = stock::adjust(calendar, &inp);
        let feats = stock::stock_features(calendar, market_return, &inp);
        let fwd: Vec<Col> = LABEL_HORIZONS.iter().map(|h| stock::forward_open_returns(&adj, *h)).collect();
        let industry = industry_of(&id);
        for t in days {
            let mut values = Vec::with_capacity(ncol);
            values.extend(feats.iter().map(|(_, c)| c[t]));
            values.push(None); // ind_rel_20：之後依橫斷面計算
            for f in &fwd {
                values.push(f[t]);
                values.push(None); // excess：之後依橫斷面計算
            }
            let flag = |v: &[bool]| v.get(t + 1).map(|b| f64::from(u8::from(*b)));
            values.push(flag(&adj.open_limit_up));
            values.push(flag(&adj.open_limit_down));
            debug_assert_eq!(values.len(), ncol);
            rows.push(StockPanelRow { date: calendar[t], stock_id: id.clone(), industry: industry.clone(), values });
        }
    }
    cross_section(&mut rows, n_feat);
    rows.sort_by(|a, b| a.date.cmp(&b.date).then_with(|| a.stock_id.cmp(&b.stock_id)));
    Ok(rows)
}

/// 同一天的橫斷面計算：超額報酬 = 報酬 − 當天有標籤的成員平均；
/// 產業相對 = 20 日報酬 − 同產業中位數。
fn cross_section(rows: &mut [StockPanelRow], n_feat: usize) {
    let ret20 = FEATURE_NAMES.iter().position(|n| *n == "ret_20").expect("ret_20");
    let ind_col = n_feat;
    let mut by_date: HashMap<NaiveDate, Vec<usize>> = HashMap::new();
    for (i, r) in rows.iter().enumerate() {
        by_date.entry(r.date).or_default().push(i);
    }
    for idx in by_date.values() {
        for k in 0..LABEL_HORIZONS.len() {
            let raw = n_feat + 1 + 2 * k;
            let vals: Vec<f64> = idx.iter().filter_map(|&i| rows[i].values[raw]).collect();
            if vals.is_empty() {
                continue;
            }
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            for &i in idx {
                rows[i].values[raw + 1] = rows[i].values[raw].map(|v| v - mean);
            }
        }
        let mut by_ind: HashMap<&str, Vec<f64>> = HashMap::new();
        for &i in idx {
            if let Some(v) = rows[i].values[ret20] {
                by_ind.entry(rows[i].industry.as_str()).or_default().push(v);
            }
        }
        let medians: HashMap<String, f64> = by_ind
            .into_iter()
            .filter(|(_, v)| v.len() >= MIN_INDUSTRY_PEERS)
            .map(|(k, mut v)| {
                v.sort_by(f64::total_cmp);
                let m = if v.len() % 2 == 1 { v[v.len() / 2] } else { (v[v.len() / 2 - 1] + v[v.len() / 2]) / 2.0 };
                (k.to_string(), m)
            })
            .collect();
        for &i in idx {
            let med = medians.get(&rows[i].industry).copied();
            rows[i].values[ind_col] = rows[i].values[ret20].zip(med).map(|(v, m)| v - m);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    fn member(date: &str, id: &str, rank: Option<u32>) -> UniverseMember {
        UniverseMember { rebalance_date: d(date), stock_id: id.into(), liquidity_rank: 1, avg_turnover: 1.0, complete: rank.is_some(), rank }
    }

    #[test]
    fn membership_applies_after_rebalance_until_next() {
        let cal = [d("2026-09-29"), d("2026-09-30"), d("2026-10-01"), d("2026-10-30"), d("2026-11-02"), d("2026-11-03")];
        let u = vec![member("2026-09-30", "A", Some(1)), member("2026-09-30", "B", None), member("2026-10-30", "B", Some(1))];
        let m = membership(&cal, &u);
        assert_eq!(m["A"], vec![2, 3], "9/30 選入：10/1 起到 10/30（含）");
        assert_eq!(m["B"], vec![4, 5], "9 月底未入選，10 月底選入後才有");
    }

    #[test]
    fn excess_and_industry_relative_are_cross_sectional() {
        let n_feat = FEATURE_NAMES.len();
        let ret20 = FEATURE_NAMES.iter().position(|n| *n == "ret_20").unwrap();
        let mk = |id: &str, ind: &str, r20: f64, fwd10: Option<f64>| {
            let mut values = vec![None; columns().len()];
            values[ret20] = Some(r20);
            values[n_feat + 1] = fwd10;
            StockPanelRow { date: d("2026-11-02"), stock_id: id.into(), industry: ind.into(), values }
        };
        let mut rows = vec![
            mk("A", "電子", 0.10, Some(0.03)),
            mk("B", "電子", 0.00, Some(0.01)),
            mk("C", "電子", 0.04, None),
            mk("D", "航運", 0.20, Some(-0.01)),
        ];
        cross_section(&mut rows, n_feat);
        // 10 日超額：平均 = (0.03 + 0.01 − 0.01) / 3
        let mean = 0.01;
        assert!((rows[0].values[n_feat + 2].unwrap() - (0.03 - mean)).abs() < 1e-12);
        assert_eq!(rows[2].values[n_feat + 2], None, "沒有標籤就沒有超額");
        // 電子 3 檔中位數 0.04；航運只有 1 檔不計算
        assert!((rows[0].values[n_feat].unwrap() - 0.06).abs() < 1e-12);
        assert_eq!(rows[3].values[n_feat], None);
    }
}

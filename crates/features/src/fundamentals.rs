//! 財報、借券、當沖、股利政策的個股特徵（資料來自 `stock_series`）。
//!
//! 季報規則：
//! - 損益表為單季數字；現金流量表為「年初至今」累計，先扣掉同年前一季還原成單季。
//! - 每一季的指標只用該季（含）以前的季資料，並在「公布期限」之後才可使用
//!   （取所用各項目 `available` 的最大值）。
//! - 近四季合計（TTM）需要連續四季都有資料。

use std::collections::{BTreeMap, HashMap};

use chrono::{Datelike, Months, NaiveDate};
use fincial_core::StockSeriesPoint;

use crate::ops::{self, Col};

/// 季資料最多往回找幾個日曆日（季報間隔約 90 天，再加公布延遲）。
const MAX_GAP_QUARTERLY: i64 = 200;
const MAX_GAP_DAILY: i64 = 10;

pub const NAMES: &[&str] = &[
    "gross_margin_ttm", "op_margin_ttm", "roe_ttm", "roa_ttm", "eps_yoy", "gross_margin_chg_yoy",
    "debt_ratio", "ocf_to_assets_ttm", "accruals_ttm",
    "sbl_ratio", "sbl_chg_20", "lend_fee_20", "day_trade_ratio_20", "cash_div_yield",
];

/// 依序列名稱整理：序列 → 日期 → (數值, 可使用日期)。
pub struct SeriesBook<'a> {
    by: HashMap<&'a str, BTreeMap<NaiveDate, (f64, NaiveDate)>>,
}

impl<'a> SeriesBook<'a> {
    pub fn new(points: &'a [StockSeriesPoint]) -> Self {
        let mut by: HashMap<&str, BTreeMap<NaiveDate, (f64, NaiveDate)>> = HashMap::new();
        for p in points {
            by.entry(p.series.as_str()).or_default().insert(p.date, (p.value, p.available));
        }
        Self { by }
    }

    /// 依序嘗試多個名稱（同一項目在不同年份可能用不同名稱）。
    fn get(&self, names: &[&str], date: NaiveDate) -> Option<(f64, NaiveDate)> {
        names.iter().find_map(|n| self.by.get(n)?.get(&date).copied())
    }

    fn daily(&self, name: &str) -> Vec<(NaiveDate, f64)> {
        self.by.get(name).map(|m| m.iter().map(|(d, (v, _))| (*d, *v)).collect()).unwrap_or_default()
    }
}

const REVENUE: &[&str] = &["fs:Revenue"];
const GROSS: &[&str] = &["fs:GrossProfit"];
const OP_INCOME: &[&str] = &["fs:OperatingIncome"];
const NET_INCOME: &[&str] = &["fs:IncomeAfterTaxes", "fs:IncomeAfterTax"];
const EPS: &[&str] = &["fs:EPS"];
const ASSETS: &[&str] = &["bs:TotalAssets"];
const LIABILITIES: &[&str] = &["bs:Liabilities"];
const EQUITY: &[&str] = &["bs:Equity", "bs:EquityAttributableToOwnersOfParent"];
const OCF_CUM: &[&str] = &["cf:CashFlowsFromOperatingActivities", "cf:NetCashInflowFromOperatingActivities"];

/// 季末日期往前推 k 季。
fn quarters_back(q: NaiveDate, k: u32) -> NaiveDate {
    let first = NaiveDate::from_ymd_opt(q.year(), q.month(), 1).expect("季末").checked_sub_months(Months::new(3 * k)).expect("合法");
    first.checked_add_months(Months::new(1)).and_then(|d| d.pred_opt()).expect("合法")
}

/// 單季營業現金流（由年初累計還原）。
fn ocf_quarter(book: &SeriesBook, q: NaiveDate) -> Option<(f64, NaiveDate)> {
    let (cum, av) = book.get(OCF_CUM, q)?;
    if q.month() == 3 {
        return Some((cum, av));
    }
    let (prev, av2) = book.get(OCF_CUM, quarters_back(q, 1))?;
    Some((cum - prev, av.max(av2)))
}

/// 近四季合計，以及所用資料中最晚的可使用日期。
fn ttm(q: NaiveDate, f: impl Fn(NaiveDate) -> Option<(f64, NaiveDate)>) -> Option<(f64, NaiveDate)> {
    (0..4).try_fold((0.0, NaiveDate::MIN), |(s, a), k| {
        let (v, av) = f(quarters_back(q, k))?;
        Some((s + v, a.max(av)))
    })
}

fn ratio(a: Option<(f64, NaiveDate)>, b: Option<(f64, NaiveDate)>) -> Option<(f64, NaiveDate)> {
    let ((x, ax), (y, ay)) = (a?, b?);
    (y.abs() > 0.0).then(|| (x / y, ax.max(ay)))
}

/// 計算每季的財報指標 → 以可使用日期對齊交易日。
fn quarterly_features(calendar: &[NaiveDate], book: &SeriesBook) -> Vec<Col> {
    let quarters: Vec<NaiveDate> = book.by.get("fs:Revenue").map(|m| m.keys().copied().collect()).unwrap_or_default();
    let mut pts: Vec<Vec<(NaiveDate, f64)>> = vec![Vec::new(); 9];
    let mut push = |k: usize, v: Option<(f64, NaiveDate)>| {
        if let Some((x, av)) = v.filter(|(x, _)| x.is_finite()) {
            pts[k].push((av, x));
        }
    };
    let single_gm = |q: NaiveDate| ratio(book.get(GROSS, q), book.get(REVENUE, q));
    for &q in &quarters {
        let rev = ttm(q, |d| book.get(REVENUE, d));
        let ni = ttm(q, |d| book.get(NET_INCOME, d));
        let assets = book.get(ASSETS, q);
        let ocf = ttm(q, |d| ocf_quarter(book, d));
        push(0, ratio(ttm(q, |d| book.get(GROSS, d)), rev));
        push(1, ratio(ttm(q, |d| book.get(OP_INCOME, d)), rev));
        push(2, ratio(ni, book.get(EQUITY, q)));
        push(3, ratio(ni, assets));
        push(4, {
            let (now, prev) = (book.get(EPS, q), book.get(EPS, quarters_back(q, 4)));
            match (now, prev) {
                (Some((a, aa)), Some((b, ab))) if b.abs() >= 0.01 => Some(((a - b) / b.abs(), aa.max(ab))),
                _ => None,
            }
        });
        push(5, match (single_gm(q), single_gm(quarters_back(q, 4))) {
            (Some((a, aa)), Some((b, ab))) => Some((a - b, aa.max(ab))),
            _ => None,
        });
        push(6, ratio(book.get(LIABILITIES, q), assets));
        push(7, ratio(ocf, assets));
        push(8, match (ni, ocf, assets) {
            (Some((n, an)), Some((o, ao)), Some((a, aa))) if a > 0.0 => Some(((n - o) / a, an.max(ao).max(aa))),
            _ => None,
        });
    }
    pts.into_iter()
        .map(|mut p| {
            // 同一天公布多季時保留最新一季（排序後同日期取最後一筆）
            p.sort_by_key(|x| x.0);
            let mut dedup: Vec<(NaiveDate, f64)> = Vec::with_capacity(p.len());
            for (d, v) in p {
                match dedup.last_mut() {
                    Some(last) if last.0 == d => last.1 = v,
                    _ => dedup.push((d, v)),
                }
            }
            ops::align_asof(calendar, &dedup, false, MAX_GAP_QUARTERLY)
        })
        .collect()
}

/// 個股的財報與籌碼延伸特徵。`volume`：成交股數；`close`：原始收盤價；`shares`：發行股數。
pub fn features(
    calendar: &[NaiveDate],
    points: &[StockSeriesPoint],
    volume: &[Option<f64>],
    close: &[Option<f64>],
    shares: &[Option<f64>],
) -> Vec<(&'static str, Col)> {
    let book = SeriesBook::new(points);
    let mut cols: Vec<(&'static str, Col)> = NAMES[..9].iter().copied().zip(quarterly_features(calendar, &book)).collect();

    // 借券賣出餘額（股）占發行股數
    let sbl = ops::align_asof(calendar, &book.daily("sbl:SBLShortSalesCurrentDayBalance"), false, MAX_GAP_DAILY);
    // 借券成交與當沖：沒有成交的日子記為 0（第一筆資料之後）
    let zero_filled = |name: &str| ops::zero_fill_after_start(&ops::align_exact(calendar, &book.daily(name)));
    let lend_vol = zero_filled("lend:volume");
    let fee: Col = ops::align_exact(calendar, &book.daily("lend:fee_rate"));
    let fee_vol: Col = lend_vol.iter().zip(&fee).map(|(v, f)| v.map(|v| v * f.unwrap_or(0.0))).collect();
    // 當沖有時比別的資料晚到（官方當晚沒公布、改向 FinMind 一週抓一次時）：最後一筆以後不知道，不當成 0
    let dt_vol = ops::zero_fill_between(&ops::align_exact(calendar, &book.daily("dt:Volume")));
    // 過去 365 天公告的現金股利合計 ÷ 收盤價
    let divs = book.daily("div:CashEarningsDistribution");
    let cash_div: Col = calendar
        .iter()
        .map(|d| {
            let from = *d - chrono::Days::new(365);
            let total: f64 = divs.iter().filter(|(x, _)| *x > from && *x <= *d).map(|(_, v)| v).sum();
            (!divs.is_empty() && divs[0].0 <= *d).then_some(total)
        })
        .collect();

    cols.extend([
        ("sbl_ratio", ops::zip_with(&sbl, shares, |b, s| b / s)),
        ("sbl_chg_20", ops::pct_change(&sbl, 20)),
        ("lend_fee_20", ops::rolling_ratio(&fee_vol, &lend_vol, 20)),
        ("day_trade_ratio_20", ops::rolling_ratio(&dt_vol, volume, 20)),
        ("cash_div_yield", ops::zip_with(&cash_div, close, |d, c| d / c)),
    ]);
    debug_assert_eq!(cols.iter().map(|c| c.0).collect::<Vec<_>>(), NAMES);
    cols
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    fn p(series: &str, date: &str, value: f64) -> StockSeriesPoint {
        let date = d(date);
        let available = if series.starts_with("fs:") || series.starts_with("bs:") || series.starts_with("cf:") {
            fincial_data_like_deadline(date)
        } else {
            date
        };
        StockSeriesPoint { stock_id: "2330".into(), series: series.into(), date, available, value }
    }

    /// 與 data::stock_series::quarterly_available 相同的規則（測試內複製，避免依賴 data crate）。
    fn fincial_data_like_deadline(q: NaiveDate) -> NaiveDate {
        let y = q.year();
        match q.month() {
            3 => NaiveDate::from_ymd_opt(y, 5, 16),
            6 => NaiveDate::from_ymd_opt(y, 8, 15),
            9 => NaiveDate::from_ymd_opt(y, 11, 15),
            _ => NaiveDate::from_ymd_opt(y + 1, 4, 1),
        }
        .unwrap()
    }

    #[test]
    fn quarter_arithmetic() {
        assert_eq!(quarters_back(d("2026-03-31"), 1), d("2025-12-31"));
        assert_eq!(quarters_back(d("2026-09-30"), 4), d("2025-09-30"));
        assert_eq!(quarters_back(d("2026-06-30"), 2), d("2025-12-31"));
    }

    #[test]
    fn ttm_margins_ocf_and_availability() {
        let qs = ["2025-03-31", "2025-06-30", "2025-09-30", "2025-12-31", "2026-03-31"];
        let mut pts = Vec::new();
        for (i, q) in qs.iter().enumerate() {
            let k = i as f64 + 1.0;
            pts.push(p("fs:Revenue", q, 100.0 * k));
            pts.push(p("fs:GrossProfit", q, 50.0 * k));
            pts.push(p("fs:OperatingIncome", q, 20.0 * k));
            pts.push(p("fs:IncomeAfterTaxes", q, 10.0 * k));
            pts.push(p("bs:TotalAssets", q, 1000.0));
            pts.push(p("bs:Liabilities", q, 400.0));
            pts.push(p("bs:Equity", q, 600.0));
        }
        // 現金流量表為年初累計：2025 每季單季 5，2026 Q1 = 7
        for (q, cum) in [("2025-03-31", 5.0), ("2025-06-30", 10.0), ("2025-09-30", 15.0), ("2025-12-31", 20.0), ("2026-03-31", 7.0)] {
            pts.push(p("cf:CashFlowsFromOperatingActivities", q, cum));
        }
        let cal: Vec<NaiveDate> = ["2026-03-31", "2026-04-01", "2026-05-15", "2026-05-18"].iter().map(|s| d(s)).collect();
        let none = vec![None; cal.len()];
        let f = features(&cal, &pts, &none, &none, &none);
        let col = |name: &str| f.iter().find(|c| c.0 == name).unwrap().1.clone();
        // 2025 Q4 的 TTM 在 2026-04-01 公布：營收 100+200+300+400，毛利 = 一半
        assert_eq!(col("gross_margin_ttm")[0], None, "2026-03-31 還沒公布任何四季合計");
        assert_eq!(col("gross_margin_ttm")[1], Some(0.5));
        // 2026 Q1（5/16 公布）之前仍是 2025 Q4 的值
        assert_eq!(col("roe_ttm")[2], Some(100.0 / 600.0));
        assert_eq!(col("roe_ttm")[3], Some(140.0 / 600.0), "Q1 公布後：10×(2+3+4+5)");
        // 單季營業現金流：2025 每季 5、2026 Q1 7 → TTM 22；應計 = (140 − 22) / 1000
        assert_eq!(col("ocf_to_assets_ttm")[3], Some(22.0 / 1000.0));
        assert!((col("accruals_ttm")[3].unwrap() - 118.0 / 1000.0).abs() < 1e-12);
        assert_eq!(col("debt_ratio")[3], Some(0.4));
    }

    #[test]
    fn chip_and_dividend_features() {
        let cal: Vec<NaiveDate> = (0..25).map(|i| d("2026-10-01") + chrono::Days::new(i)).collect();
        let mut pts = Vec::new();
        for (i, day) in cal.iter().enumerate() {
            let s = day.to_string();
            pts.push(p("sbl:SBLShortSalesCurrentDayBalance", &s, 1000.0 + i as f64));
            if i % 2 == 0 {
                pts.push(p("lend:volume", &s, 100.0));
                pts.push(p("lend:fee_rate", &s, if i % 4 == 0 { 1.0 } else { 3.0 }));
                pts.push(p("dt:Volume", &s, 50.0));
            }
        }
        pts.push(p("div:CashEarningsDistribution", "2026-10-05", 3.0));
        let volume = vec![Some(200.0); cal.len()];
        let close = vec![Some(100.0); cal.len()];
        let shares = vec![Some(100_000.0); cal.len()];
        let f = features(&cal, &pts, &volume, &close, &shares);
        let col = |name: &str| f.iter().find(|c| c.0 == name).unwrap().1.clone();
        assert_eq!(col("sbl_ratio")[0], Some(0.01));
        // 20 日內：10 天有借券，各 100 股，費率 1 與 3 各半 → 2
        assert!((col("lend_fee_20")[19].unwrap() - 2.0).abs() < 1e-12);
        // 當沖 10 天 × 50 / (20 天 × 200)
        assert!((col("day_trade_ratio_20")[19].unwrap() - 500.0 / 4000.0).abs() < 1e-12);
        assert_eq!(col("cash_div_yield")[3], None, "公告前沒有資料");
        assert_eq!(col("cash_div_yield")[4], Some(0.03));
    }
}

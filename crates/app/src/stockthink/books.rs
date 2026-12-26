//! 財報的原始科目變成線索（docs/preregistration/stock_replay.md 的 B）：每個科目機械式換成三個：占總資產、占市值、比去年同季多多少（占總資產）。
//!
//! 損益和現金流量用最近四季合計（現金流量公布的是年初累計，先還原成單季）；都照公布日對齊，公布以前看不到。

use std::collections::{BTreeMap, HashMap};

use chrono::{Datelike, Months, NaiveDate};
use fincial_features::ops::{self, Col};
use fincial_features::stock::StockInputs;

/// 財報最多沿用幾天、股數最多沿用幾天
const GAP: i64 = 200;
const SHARES_GAP: i64 = 10;
const ASSETS: &str = "bs:TotalAssets";
/// 一個科目換成的三個線索（名字接在科目後面）
pub const KINDS: [&str; 3] = ["占資產", "占市值", "比去年同季"];

fn back(q: NaiveDate, quarters: u32) -> Option<NaiveDate> {
    let first = NaiveDate::from_ymd_opt(q.year(), q.month(), 1)?.checked_sub_months(Months::new(3 * quarters))?;
    first.checked_add_months(Months::new(1))?.pred_opt()
}

type Said = (f64, NaiveDate);

/// 一檔的財報：科目 → 季底 → （數字, 公布日）
struct Book<'a>(HashMap<&'a str, BTreeMap<NaiveDate, Said>>);

impl<'a> Book<'a> {
    fn new(inp: &'a StockInputs) -> Self {
        let mut by: HashMap<&str, BTreeMap<NaiveDate, Said>> = HashMap::new();
        for p in inp.series.iter().filter(|p| ["fs:", "bs:", "cf:"].contains(&p.series.get(..3).unwrap_or(""))) {
            by.entry(p.series.as_str()).or_default().insert(p.date, (p.value, p.available));
        }
        Self(by)
    }

    fn at(&self, item: &str, q: NaiveDate) -> Option<Said> {
        self.0.get(item)?.get(&q).copied()
    }

    /// 單季：現金流量是年初累計，減掉前一季的
    fn single(&self, item: &str, q: NaiveDate) -> Option<Said> {
        let (v, a) = self.at(item, q)?;
        if !item.starts_with("cf:") || q.month() == 3 {
            return Some((v, a));
        }
        let (p, b) = self.at(item, back(q, 1)?)?;
        Some((v - p, a.max(b)))
    }

    /// 某一季看得到的數字：資產負債表是季底的，損益和現金流量是最近四季合計
    fn value(&self, item: &str, q: NaiveDate) -> Option<Said> {
        if item.starts_with("bs:") {
            return self.at(item, q);
        }
        (0..4).try_fold((0.0, NaiveDate::MIN), |(s, d), k| {
            let (v, a) = self.single(item, back(q, k)?)?;
            Some((s + v, d.max(a)))
        })
    }
}

/// 照公布日對齊日曆；同一天公布好幾季的用最新一季
fn align(calendar: &[NaiveDate], mut v: Vec<(NaiveDate, NaiveDate, f64)>) -> Col {
    v.retain(|x| x.2.is_finite());
    v.sort_by_key(|x| (x.0, x.1));
    let mut out: Vec<(NaiveDate, f64)> = Vec::with_capacity(v.len());
    let mut newest = NaiveDate::MIN;
    for (known, q, v) in v {
        // 晚公布的舊季不蓋掉已經知道的新季
        if q < newest {
            continue;
        }
        newest = q;
        match out.last_mut() {
            Some(last) if last.0 == known => last.1 = v,
            _ => out.push((known, v)),
        }
    }
    ops::align_asof(calendar, &out, false, GAP)
}

/// `items` 每個科目的三個線索（照 [`KINDS`] 的順序，對齊日曆）
pub fn columns(calendar: &[NaiveDate], items: &[String], inp: &StockInputs) -> Vec<Col> {
    let book = Book::new(inp);
    let close = ops::align_asof(calendar, &inp.bars.iter().filter(|b| !b.is_untraded()).map(|b| (b.date, fincial_core::decimal::to_f64(b.close))).collect::<Vec<_>>(), false, SHARES_GAP);
    let shares = ops::align_asof(calendar, &inp.shareholding.iter().filter(|s| s.shares_issued > 0).map(|s| (s.date, s.shares_issued as f64)).collect::<Vec<_>>(), false, SHARES_GAP);
    let worth = ops::zip_with(&close, &shares, |c, s| c * s);
    let mut out = Vec::with_capacity(3 * items.len());
    for item in items {
        let (mut size, mut plain, mut more) = (Vec::new(), Vec::new(), Vec::new());
        for q in book.0.get(item.as_str()).into_iter().flat_map(|m| m.keys().copied()) {
            let Some((v, a)) = book.value(item, q) else { continue };
            plain.push((a, q, v));
            let Some((assets, b)) = book.at(ASSETS, q).filter(|x| x.0 > 0.0) else { continue };
            size.push((a.max(b), q, v / assets));
            if let Some((p, c)) = back(q, 4).and_then(|p| book.value(item, p)) {
                more.push((a.max(b).max(c), q, (v - p) / assets));
            }
        }
        out.push(align(calendar, size));
        out.push(ops::zip_with(&align(calendar, plain), &worth, |v, w| v / w));
        out.push(align(calendar, more));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_core::StockSeriesPoint;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn cash_flow_is_turned_into_single_quarters_and_known_late() {
        let mut inp = StockInputs { stock_id: "1".into(), ..StockInputs::default() };
        let mut add = |s: &str, q: &str, known: &str, v: f64| inp.series.push(StockSeriesPoint { stock_id: "1".into(), series: s.into(), date: d(q), available: d(known), value: v });
        for (q, known, cum) in [("2020-03-31", "2020-05-15", 1.0), ("2020-06-30", "2020-08-14", 3.0), ("2020-09-30", "2020-11-14", 6.0), ("2020-12-31", "2021-03-31", 10.0), ("2021-03-31", "2021-05-15", 5.0)] {
            add("cf:X", q, known, cum);
            add(ASSETS, q, known, 100.0);
        }
        let b = Book::new(&inp);
        assert_eq!(b.value("cf:X", d("2020-12-31")), Some((10.0, d("2021-03-31"))));
        assert_eq!(b.value("cf:X", d("2021-03-31")), Some((14.0, d("2021-05-15"))), "2＋3＋4＋5");
        assert_eq!(b.value("cf:X", d("2020-09-30")), None, "不滿四季");
        let cal: Vec<NaiveDate> = ["2021-03-30", "2021-03-31", "2021-05-14", "2021-05-17"].map(d).to_vec();
        let c = columns(&cal, &["cf:X".to_string()], &inp);
        assert_eq!(c[0], vec![None, Some(0.1), Some(0.1), Some(0.14)], "公布以後才看得到");
    }

    #[test]
    fn an_old_quarter_published_late_does_not_replace_a_new_one() {
        let v = vec![(d("2021-05-10"), d("2021-03-31"), 2.0), (d("2021-05-20"), d("2020-12-31"), 1.0)];
        assert_eq!(align(&[d("2021-05-10"), d("2021-05-21")], v), vec![Some(2.0), Some(2.0)]);
    }
}

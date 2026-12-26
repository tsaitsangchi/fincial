//! 官方資料的 22 個線索（docs/preregistration/stock_new_data.md，2026-12-24）：借券賣出、當沖、個股期貨、注意股和處置股。
//! 單獨加進核心 AI 沒過考試；自己寫線索的時候當原料（docs/preregistration/stock_replay.md 的 B）。

use chrono::NaiveDate;
use fincial_features::ops::{self, Col, mean, sum};
use fincial_features::stock::{self, StockInputs};

use super::fresh::{over, share};
use crate::extra::{self, Extra};

pub const GROUPS: [&str; 4] = ["借券賣出", "當沖", "個股期貨", "注意、處置"];
pub const N: usize = 22;
pub const CLUES: [(&str, usize); N] = [
    ("借券餘額占股本", 0),
    ("借券餘額 5 天變化", 0),
    ("借券餘額 20 天變化", 0),
    ("借券賣出占成交 20 天", 0),
    ("借券餘額要幾天買回", 0),
    ("當沖占成交 5 天", 1),
    ("當沖占成交 20 天", 1),
    ("當沖占成交 20 天減 250 天", 1),
    ("當沖的人 20 天賺賠", 1),
    ("期貨未平倉比均量", 2),
    ("期貨未平倉 5 天變化", 2),
    ("期貨未平倉 20 天變化", 2),
    ("期貨成交占現貨 20 天", 2),
    ("期貨比現貨貴多少", 2),
    ("前十大淨部位", 2),
    ("前十大淨部位 20 天變化", 2),
    ("特定法人淨部位", 2),
    ("特定法人淨部位 20 天變化", 2),
    ("20 天內被注意幾天", 3),
    ("因為漲被注意減因為跌", 3),
    ("正在處置", 3),
    ("處置剛結束", 3),
];
/// 期貨和現貨差這麼多的是契約調整，當作沒有
const FAR: f64 = 0.05;
/// 期交所隔天早上才公布當天的期貨：還沒公布的，最多用幾個交易日以前的
const LATE: usize = 5;
const GAP_SHARES: i64 = 10;
const GAP_DAILY: i64 = 10;

/// 期貨的部位：最後公布的那一天（`known`）以後、還沒公布的日子，先用最後公布的
fn late(calendar: &[NaiveDate], mut v: Col, known: Option<NaiveDate>) -> Col {
    if let Some(last) = known.and_then(|k| calendar.binary_search(&k).ok()) {
        let end = calendar.len().min(last + 1 + LATE);
        v[last..end].iter_mut().reduce(|a, b| {
            *b = *a;
            b
        });
    }
    v
}

/// 一檔股票的 22 個線索（對齊日曆）
pub fn columns(calendar: &[NaiveDate], inp: &StockInputs, ex: &Extra) -> Vec<Col> {
    let adj = stock::adjust(calendar, inp);
    let volume = ops::zero_fill_after_start(&adj.volume);
    let shares = {
        let v: Vec<(NaiveDate, f64)> = inp.shareholding.iter().filter(|s| s.shares_issued > 0).map(|s| (s.date, s.shares_issued as f64)).collect();
        ops::align_asof(calendar, &v, false, GAP_SHARES)
    };
    let usual = ops::map(&over(&volume, 20, mean), |v| if v > 0.0 { v } else { f64::NAN });
    let by = |a: &Col, b: &Col| -> Col { ops::zip_with(a, b, |a, b| a / b).into_iter().map(|v| v.filter(|v| v.is_finite())).collect() };
    let change = |a: &Col, n: usize| -> Col { (0..a.len()).map(|t| Some(a[t]? - a[t.checked_sub(n)?]?)).collect() };
    let points = |name: &str| -> Vec<(NaiveDate, f64)> { inp.series.iter().filter(|p| p.series == name).map(|p| (p.available, p.value)).collect() };

    let balance = ops::align_asof(calendar, &points("sbl:SBLShortSalesCurrentDayBalance"), false, GAP_DAILY);
    let sold = ops::align_exact(calendar, &points("sbl:SBLShortSalesShortSales"));
    let (day, buy, sell) = (ops::align_exact(calendar, &points("dt:Volume")), ops::align_exact(calendar, &points("dt:BuyAmount")), ops::align_exact(calendar, &points("dt:SellAmount")));
    let day20 = share(&day, &volume, 20);

    let fut = |f: &dyn Fn(&extra::FuturesDay) -> Option<f64>| ops::align_exact(calendar, &ex.futures.iter().filter_map(|(d, v)| Some((*d, f(v)?))).collect::<Vec<_>>());
    let open = late(calendar, fut(&|v| Some(v.open_interest)), ex.futures_to);
    let net = |side: &dyn Fn(&extra::FuturesDay) -> Option<[f64; 4]>| {
        late(calendar, fut(&|v| side(v).filter(|_| v.open_interest > 0.0).map(|h| (h[2] - h[3]) / v.open_interest)), ex.futures_to)
    };
    let (all, house) = (net(&|v| v.all), net(&|v| v.institution));
    let rich = ops::zip_with(&fut(&|v| v.near), &adj.close, |f, c| (f / c).ln()).into_iter().map(|v| v.filter(|v| v.abs() <= FAR)).collect::<Col>();

    // 注意、處置：2010 年以前沒有資料
    let start = NaiveDate::from_ymd_opt(2010, 2, 1).expect("日期");
    let at = |d: NaiveDate| calendar.partition_point(|c| *c < d);
    let mut told = vec![[0.0f64; 2]; calendar.len()];
    for (d, _, up, down) in &ex.notices {
        if let Ok(t) = calendar.binary_search(d) {
            told[t] = [1.0, f64::from(u8::from(*up)) - f64::from(u8::from(*down))];
        }
    }
    let lately = |k: usize, n: usize| -> Col { (0..calendar.len()).map(|t| (calendar[t] >= start).then(|| told[(t + 1).saturating_sub(n)..=t].iter().map(|v| v[k]).sum())).collect() };
    let (mut now, mut after) = (vec![0.0f64; calendar.len()], vec![0.0f64; calendar.len()]);
    for (known, _, to) in &ex.dispositions {
        // 公布以後到處置結束那天；結束以後的 20 個交易日
        let (a, b) = (at(*known), at(*to + chrono::Days::new(1)));
        now[a.min(b)..b].iter_mut().for_each(|v| *v = 1.0);
        let end = (b + 20).min(calendar.len());
        after[b.max(a).min(end)..end].iter_mut().for_each(|v| *v = 1.0);
    }
    now.iter().zip(&mut after).filter(|(n, _)| **n > 0.0).for_each(|(_, a)| *a = 0.0);
    let since = |v: Vec<f64>| -> Col { v.into_iter().zip(calendar).map(|(v, d)| (*d >= start).then_some(v)).collect() };

    vec![
        by(&balance, &shares),
        by(&change(&balance, 5), &shares),
        by(&change(&balance, 20), &shares),
        share(&sold, &volume, 20),
        by(&balance, &usual),
        share(&day, &volume, 5),
        day20.clone(),
        ops::zip_with(&day20, &share(&day, &volume, 250), |a, b| a - b),
        ops::zip_with(&over(&sell, 20, sum), &over(&buy, 20, sum), |s, b| s / b - 1.0).into_iter().map(|v| v.filter(|v| v.is_finite())).collect(),
        by(&open, &usual),
        by(&change(&open, 5), &usual),
        by(&change(&open, 20), &usual),
        share(&fut(&|v| Some(v.volume)), &volume, 20),
        over(&rich, 5, mean),
        all.clone(),
        change(&all, 20),
        house.clone(),
        change(&house, 20),
        lately(0, 20),
        lately(1, 10),
        since(now),
        since(after),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_not_published_yet_use_the_last_ones() {
        let days: Vec<NaiveDate> = "2026-12-01".parse::<NaiveDate>().unwrap().iter_days().take(12).collect();
        let v = |n: usize| -> Col { (0..12).map(|k| (k < n && k != 3).then_some(k as f64)).collect() };
        // 公布到第 5 天：後面最多 5 天用它的，中間本來就沒有的（第 3 天）不補
        let got = late(&days, v(5), Some(days[4]));
        assert_eq!(got[..5], v(5)[..5]);
        assert_eq!(got[5..], [Some(4.0), Some(4.0), Some(4.0), Some(4.0), Some(4.0), None, None]);
        // 公布到最後一天、不知道公布到哪一天：不變
        assert_eq!(late(&days, v(12), Some(days[11])), v(12));
        assert_eq!(late(&days, v(5), None), v(5));
        // 那檔最後一天自己沒有期貨：後面也沒有
        assert_eq!(late(&days, v(3), Some(days[3])), v(3));
    }
}

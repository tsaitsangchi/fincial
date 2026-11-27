//! 用合成資料驗證大盤特徵：沒有偷看未來、數值與手算一致。

use chrono::{Datelike, Days, NaiveDate, Weekday};
use fincial_core::{DailyBar, decimal};
use fincial_features::market::{SERIES_IDS, availability, Availability};
use fincial_features::{MarketInputs, market_features};

/// 簡單的線性同餘亂數，讓測試可重現又不需要額外依賴。
struct Lcg(u64);
impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn weekdays(start: &str, n: usize) -> Vec<NaiveDate> {
    let mut d = fincial_core::parse_date(start).unwrap();
    let mut out = Vec::new();
    while out.len() < n {
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
            out.push(d);
        }
        d = d + Days::new(1);
    }
    out
}

fn bar(id: &str, date: NaiveDate, close: f64, rng: &mut Lcg) -> DailyBar {
    let px = |x: f64| decimal::from_f64(x).unwrap().round_dp(2);
    DailyBar {
        stock_id: id.into(),
        date,
        open: px(close * (1.0 + (rng.next() - 0.5) * 0.01)),
        high: px(close * (1.0 + rng.next() * 0.02)),
        low: px(close * (1.0 - rng.next() * 0.02)),
        close: px(close),
        volume: 1_000_000 + (rng.next() * 1e6) as i64,
        turnover: 200_000_000_000 + (rng.next() * 1e11) as i64,
        trades: 1000,
    }
}

/// 約兩年的合成資料。台股每 37 個平日休市一天；美股照平日開盤，所以有台股
/// 休市但美股有資料的日子，也有自營商在中途改制的情況。
fn synthetic() -> MarketInputs {
    let mut rng = Lcg(42);
    let all = weekdays("2016-01-04", 560);
    let calendar: Vec<NaiveDate> = all.iter().enumerate().filter(|(i, _)| i % 37 != 20).map(|(_, d)| *d).collect();
    let split_at = calendar[calendar.len() / 2];

    let mut level = 10_000.0;
    let mut taiex = Vec::new();
    let mut tsmc = Vec::new();
    let mut series: std::collections::HashMap<String, Vec<(NaiveDate, f64)>> = Default::default();
    for d in &calendar {
        level *= 1.0 + (rng.next() - 0.48) * 0.03;
        taiex.push(bar("TAIEX", *d, level, &mut rng));
        tsmc.push(bar("2330", *d, level / 20.0, &mut rng));
    }
    for id in SERIES_IDS {
        let dates: &[NaiveDate] = if availability(id) == Availability::PreviousDay || id.starts_with("fx:") {
            &all
        } else {
            &calendar
        };
        let mut v = 100.0;
        let pts = dates
            .iter()
            .filter(|d| match *id {
                id if id.starts_with("inst:Dealer:") => **d < split_at,
                id if id.starts_with("inst:Dealer_") => **d >= split_at,
                _ => true,
            })
            .map(|d| {
                v *= 1.0 + (rng.next() - 0.5) * 0.04;
                (*d, if id.starts_with("inst:") { rng.next() * 1e10 } else { v })
            })
            .collect();
        series.insert(id.to_string(), pts);
    }
    MarketInputs { calendar, taiex, tsmc, series }
}

#[test]
fn features_never_use_future_data() {
    let inp = synthetic();
    let full = market_features(&inp, 10);
    for cut in (250..inp.calendar.len()).step_by(3) {
        let end = inp.calendar[cut];
        let part = market_features(&inp.as_of(end), 10);
        assert_eq!(part.dates.len(), cut + 1);
        for ((name, a), (_, b)) in full.features.iter().zip(&part.features) {
            assert_eq!(&a[..=cut], &b[..], "特徵 {name} 在截止日 {end} 之前的值被未來資料影響");
        }
        // 標籤：截止日前 10 天以前的相同，之後因為未來未知而是 None
        let known = (cut + 1).saturating_sub(10);
        assert_eq!(full.forward_return[..known], part.forward_return[..known]);
        assert!(part.forward_return[known..].iter().all(Option::is_none), "截止日 {end}");
    }
}

#[test]
fn every_feature_eventually_has_values() {
    let inp = synthetic();
    let t = market_features(&inp, 10);
    for (name, col) in &t.features {
        let n = col.iter().filter(|x| x.is_some()).count();
        assert!(n > 100, "{name} 只有 {n} 筆有值");
    }
}

#[test]
fn values_match_hand_calculation() {
    let inp = synthetic();
    let t = market_features(&inp, 10);
    let tri: Vec<f64> = inp.series["tri:TAIEX:price"].iter().map(|p| p.1).collect();
    let i = 300;
    let get = |name: &str| t.feature(name).unwrap()[i].unwrap();
    let approx = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} vs {b}");

    approx(get("twii_ret_5"), tri[i] / tri[i - 5] - 1.0);
    approx(t.forward_return[i].unwrap(), tri[i + 10] / tri[i] - 1.0);
    assert_eq!(t.label_up()[i], Some(u8::from(tri[i + 10] > tri[i])));

    // 外資 5 日淨買超 / 5 日成交金額（含外資自營）
    let s = |id: &str, k: usize| inp.series[id][k].1;
    let net = |k| {
        s("inst:Foreign_Investor:buy", k) - s("inst:Foreign_Investor:sell", k)
            + s("inst:Foreign_Dealer_Self:buy", k)
            - s("inst:Foreign_Dealer_Self:sell", k)
    };
    let turnover: f64 = (i - 4..=i).map(|k| inp.taiex[k].turnover as f64).sum();
    approx(get("foreign_net_5"), (i - 4..=i).map(net).sum::<f64>() / turnover);

    // 美股：台股 t 日只能用嚴格早於 t 的美股收盤
    let us = &inp.series["us:^GSPC:Close"];
    let k = us.iter().rposition(|p| p.0 < inp.calendar[i]).unwrap();
    approx(get("spx_ret_1"), us[k].1 / us[k - 1].1 - 1.0);
}

#[test]
fn dealer_series_is_continuous_across_the_split() {
    let inp = synthetic();
    let t = market_features(&inp, 10);
    let col = t.feature("dealer_net_5").unwrap();
    let split = inp.calendar.len() / 2;
    // 改制前後都有值（改制當週因視窗跨越兩種資料，仍然完整）
    assert!(col[split - 10].is_some() && col[split + 10].is_some());
    assert!(col[split - 1..split + 5].iter().all(Option::is_some));
}

#[test]
fn zero_turnover_is_missing_not_distorted() {
    let mut inp = synthetic();
    let i = 300;
    inp.taiex[i].turnover = 0;
    let t = market_features(&inp, 10);
    let f5 = t.feature("foreign_net_5").unwrap();
    assert!(f5[i..i + 5].iter().all(Option::is_none), "視窗含 0 成交金額的那幾天應為缺值");
    assert!(f5[i - 1].is_some() && f5[i + 5].is_some());
    assert!(t.feature("twii_turnover_ratio").unwrap()[i].is_none());
}

#[test]
fn last_rows_have_no_label() {
    let inp = synthetic();
    let t = market_features(&inp, 10);
    let n = t.dates.len();
    assert!(t.forward_return[n - 10..].iter().all(Option::is_none));
    assert!(t.forward_return[n - 11].is_some());

    let mut csv = Vec::new();
    t.write_csv(&mut csv).unwrap();
    let text = String::from_utf8(csv).unwrap();
    let header = text.lines().next().unwrap();
    assert!(header.starts_with("date,twii_ret_1,") && header.ends_with(",fwd_ret_10,label_up"));
    assert_eq!(text.lines().count(), n + 1);
    assert!(text.lines().last().unwrap().ends_with(",,"), "最後一列沒有標籤");
}

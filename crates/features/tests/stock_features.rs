//! 個股特徵：還原報酬、標籤、公布日對齊，以及沒有偷看未來。

use std::str::FromStr;

use chrono::{Datelike, Days, NaiveDate, Weekday};
use fincial_core::{
    CorporateAction, CorporateActionKind, DailyBar, DividendEvent, DividendKind, MonthlyRevenue,
    StockInstitutional, StockMargin, StockSeriesPoint, StockShareholding, StockValuation, decimal,
};
use fincial_features::stock::{FEATURE_NAMES, StockInputs, adjust, forward_open_returns, stock_features};
use rust_decimal::Decimal;

fn d(s: &str) -> NaiveDate {
    fincial_core::parse_date(s).unwrap()
}

fn dec(s: &str) -> Decimal {
    Decimal::from_str(s).unwrap()
}

fn bar(id: &str, date: NaiveDate, open: &str, close: &str) -> DailyBar {
    let (o, c) = (dec(open), dec(close));
    DailyBar { stock_id: id.into(), date, open: o, high: o.max(c), low: o.min(c), close: c, volume: 1000, turnover: 100_000, trades: 1 }
}

fn approx(a: Option<f64>, b: f64) {
    let a = a.expect("應有值");
    assert!((a - b).abs() < 1e-12, "{a} vs {b}");
}

#[test]
fn split_and_dividend_do_not_create_fake_returns() {
    let cal = [d("2025-06-16"), d("2025-06-17"), d("2025-06-18"), d("2025-06-19")];
    let inp = StockInputs {
        stock_id: "0050".into(),
        bars: vec![
            bar("0050", cal[0], "190", "190"),
            bar("0050", cal[1], "189", "188.65"),
            // 一拆四：參考價 47.16
            bar("0050", cal[2], "47.16", "47.57"),
            // 除息 1 元：前收 47.57 → 參考價 46.57
            bar("0050", cal[3], "46.6", "46.57"),
        ],
        actions: vec![CorporateAction {
            stock_id: "0050".into(),
            date: cal[2],
            kind: CorporateActionKind::Split,
            before_price: dec("188.65"),
            reference_price: dec("47.16"),
            note: "分割".into(),
        }],
        dividends: vec![DividendEvent {
            stock_id: "0050".into(),
            date: cal[3],
            before_price: dec("47.57"),
            reference_price: dec("46.57"),
            amount: dec("1"),
            kind: DividendKind::Cash,
        }],
        ..Default::default()
    };
    let a = adjust(&cal, &inp);
    approx(a.daily_return[2], 47.57 / 47.16 - 1.0); // 不是 −75%
    approx(a.daily_return[3], 0.0); // 收在參考價 = 總報酬 0
    approx(a.total_return[3], (188.65 / 190.0) * (47.57 / 47.16));
    // 開盤價和收盤價用同一個還原因子
    approx(a.adj_open[2], 47.16 * a.total_return[2].unwrap() / 47.57);
}

#[test]
fn impossible_jump_is_a_discontinuity_and_blocks_labels() {
    let cal: Vec<NaiveDate> = (0..10).map(|k| d("2026-11-02") + Days::new(k)).collect();
    let mut bars: Vec<DailyBar> = cal.iter().map(|x| bar("2330", *x, "100", "100")).collect();
    // 第 7 天沒有公司行動卻跳到 300：超出 ±10%，視為斷點
    for b in bars.iter_mut().skip(7) {
        b.open = dec("300");
        b.close = dec("300");
        b.high = dec("300");
        b.low = dec("300");
    }
    let inp = StockInputs { stock_id: "2330".into(), bars, ..Default::default() };
    let a = adjust(&cal, &inp);
    assert!(a.discontinuity[7] && a.discontinuity.iter().filter(|x| **x).count() == 1);
    assert_eq!(a.daily_return[7], None);
    approx(a.total_return[8], 1.0); // 總報酬指數不跟著跳
    let f = forward_open_returns(&a, 2);
    approx(f[3], 0.0); // 進場第 4 天、出場第 6 天：不跨斷點
    assert_eq!(f[5], None, "持有期間跨過斷點");
    approx(f[6], 0.0); // 第 7 天開盤進場：斷點發生在進場日（開盤前），不影響
}

#[test]
fn forward_label_enters_next_open_and_flags_limit_up() {
    let cal: Vec<NaiveDate> = (0..5).map(|k| d("2026-11-02") + Days::new(k)).collect();
    let inp = StockInputs {
        stock_id: "2330".into(),
        bars: vec![
            bar("2330", cal[0], "100", "100"),
            bar("2330", cal[1], "110", "110"), // 開盤即漲停（100 × 1.1）
            bar("2330", cal[2], "105", "104"),
            bar("2330", cal[3], "103", "100"),
            bar("2330", cal[4], "99", "99"),
        ],
        ..Default::default()
    };
    let a = adjust(&cal, &inp);
    assert!(a.open_limit_up[1] && !a.open_limit_up[2]);
    let f = forward_open_returns(&a, 2);
    approx(f[0], 103.0 / 110.0 - 1.0); // t=0 收盤後 → 隔天開盤 110 進場，持有 2 天後開盤 103 出場
    approx(f[1], 99.0 / 105.0 - 1.0);
    assert_eq!(f[2], None, "出場日超出資料範圍");
}

/// 約兩年半的合成資料，涵蓋所有資料集。
fn synthetic() -> (Vec<NaiveDate>, Vec<Option<f64>>, StockInputs) {
    let mut seed = 7u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (seed >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut cal = Vec::new();
    let mut x = d("2023-01-02");
    while cal.len() < 620 {
        if !matches!(x.weekday(), Weekday::Sat | Weekday::Sun) {
            cal.push(x);
        }
        x = x + Days::new(1);
    }
    let id = "2603";
    let px = |v: f64| decimal::from_f64(v).unwrap().round_dp(1);
    let mut close = 100.0;
    let mut inp = StockInputs { stock_id: id.into(), ..Default::default() };
    for (i, date) in cal.iter().enumerate() {
        if i % 97 == 50 {
            continue; // 偶爾停牌
        }
        let open = close * (1.0 + (rnd() - 0.5) * 0.02);
        close *= 1.0 + (rnd() - 0.49) * 0.04;
        inp.bars.push(DailyBar {
            stock_id: id.into(),
            date: *date,
            open: px(open),
            high: px(open.max(close) * 1.01),
            low: px(open.min(close) * 0.99),
            close: px(close),
            volume: 1_000_000 + (rnd() * 1e6) as i64,
            turnover: 100_000_000 + (rnd() * 1e8) as i64,
            trades: 100,
        });
        for who in ["Foreign_Investor", "Investment_Trust", "Dealer_self", "Dealer_Hedging"] {
            inp.institutional.push(StockInstitutional {
                stock_id: id.into(),
                date: *date,
                investor: who.into(),
                buy: (rnd() * 1e5) as i64,
                sell: (rnd() * 1e5) as i64,
            });
        }
        inp.margin.push(StockMargin {
            stock_id: id.into(),
            date: *date,
            margin_balance: 10_000 + (rnd() * 1000.0) as i64,
            margin_limit: 50_000,
            short_balance: (rnd() * 500.0) as i64,
            short_limit: if i % 200 < 10 { 0 } else { 50_000 },
            ..Default::default()
        });
        inp.shareholding.push(StockShareholding {
            stock_id: id.into(),
            date: *date,
            foreign_shares: 1_000_000,
            foreign_ratio: 30.0 + rnd() * 5.0,
            shares_issued: 3_000_000,
            foreign_limit_ratio: 100.0,
        });
        inp.valuation.push(StockValuation {
            stock_id: id.into(),
            date: *date,
            per: if i % 300 < 20 { 0.0 } else { 10.0 + rnd() * 10.0 },
            pbr: 1.0 + rnd(),
            dividend_yield: rnd() * 5.0,
        });
    }
    // 除息與減資各一次
    let ex = &inp.bars[300];
    inp.dividends.push(DividendEvent {
        stock_id: id.into(),
        date: ex.date,
        before_price: inp.bars[299].close,
        reference_price: inp.bars[299].close - Decimal::TWO,
        amount: Decimal::TWO,
        kind: DividendKind::Cash,
    });
    inp.actions.push(CorporateAction {
        stock_id: id.into(),
        date: inp.bars[450].date,
        kind: CorporateActionKind::CapitalReduction,
        before_price: inp.bars[449].close,
        reference_price: inp.bars[449].close * Decimal::TWO,
        note: "Cash refund".into(),
    });
    // 月營收：次月 10 日公布
    let (mut y, mut m) = (2022, 1);
    while (y, m) <= (2025, 6) {
        inp.revenue.push(MonthlyRevenue {
            stock_id: id.into(),
            year: y,
            month: m,
            revenue: 1_000_000_000 + (rnd() * 3e8) as i64,
            published: fincial_data_revenue_deadline(y, m),
        });
        (y, m) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
    }
    // 季報（季末日期、公布期限才可用）與每日籌碼序列
    let sp = |series: &str, date: NaiveDate, available: NaiveDate, value: f64| StockSeriesPoint { stock_id: id.into(), series: series.into(), date, available, value };
    let mut q = d("2022-03-31");
    while q <= d("2025-06-30") {
        let avail = match q.month() {
            3 => NaiveDate::from_ymd_opt(q.year(), 5, 16),
            6 => NaiveDate::from_ymd_opt(q.year(), 8, 15),
            9 => NaiveDate::from_ymd_opt(q.year(), 11, 15),
            _ => NaiveDate::from_ymd_opt(q.year() + 1, 4, 1),
        }
        .unwrap();
        let rev = 1e9 * (1.0 + rnd());
        for (name, v) in [
            ("fs:Revenue", rev),
            ("fs:GrossProfit", rev * 0.4),
            ("fs:OperatingIncome", rev * 0.2),
            ("fs:IncomeAfterTaxes", rev * 0.1),
            ("fs:EPS", 1.0 + rnd()),
            ("bs:TotalAssets", 1e10),
            ("bs:Liabilities", 4e9),
            ("bs:Equity", 6e9),
            ("cf:CashFlowsFromOperatingActivities", rev * 0.15 * f64::from(q.month() / 3)),
        ] {
            inp.series.push(sp(name, q, avail, v));
        }
        q = NaiveDate::from_ymd_opt(q.year(), q.month(), 1).unwrap().checked_add_months(chrono::Months::new(4)).unwrap().pred_opt().unwrap();
    }
    for (i, date) in cal.iter().enumerate() {
        inp.series.push(sp("sbl:SBLShortSalesCurrentDayBalance", *date, *date, 10_000.0 + rnd() * 1000.0));
        if i % 3 == 0 {
            inp.series.push(sp("lend:volume", *date, *date, 100.0 + rnd() * 100.0));
            inp.series.push(sp("lend:fee_rate", *date, *date, rnd() * 5.0));
        }
        inp.series.push(sp("dt:Volume", *date, *date, 1000.0 + rnd() * 1e5));
        if i % 60 == 10 {
            inp.series.push(sp("div:CashEarningsDistribution", *date, *date, 1.0 + rnd()));
        }
    }
    let market: Vec<Option<f64>> = cal.iter().map(|_| Some((rnd() - 0.5) * 0.02)).collect();
    (cal, market, inp)
}

fn fincial_data_revenue_deadline(y: i32, m: u32) -> NaiveDate {
    let (ny, nm) = if m == 12 { (y + 1, 1) } else { (y, m + 1) };
    NaiveDate::from_ymd_opt(ny, nm, 10).unwrap()
}

#[test]
fn stock_features_never_use_future_data() {
    let (cal, market, inp) = synthetic();
    let full = stock_features(&cal, &market, &inp);
    assert_eq!(full.iter().map(|c| c.0).collect::<Vec<_>>(), FEATURE_NAMES);
    // 密集的截止日：只在特定日期才會出現的洩漏（例如月營收公布前幾天）也抓得到
    for cut in (250..cal.len()).step_by(2) {
        let end = cal[cut];
        let part = stock_features(&cal, &market, &inp.as_of(end));
        for ((name, a), (_, b)) in full.iter().zip(&part) {
            assert_eq!(&a[..=cut], &b[..=cut], "特徵 {name} 在 {end} 以前被未來資料影響");
        }
    }
}

#[test]
fn every_stock_feature_has_values() {
    let (cal, market, inp) = synthetic();
    for (name, col) in stock_features(&cal, &market, &inp) {
        let n = col.iter().filter(|x| x.is_some()).count();
        assert!(n > 100, "{name} 只有 {n} 筆有值");
    }
}

#[test]
fn revenue_becomes_available_on_publish_date() {
    let (cal, market, inp) = synthetic();
    let f = stock_features(&cal, &market, &inp);
    let yoy = &f.iter().find(|c| c.0 == "rev_yoy").unwrap().1;
    let days = &f.iter().find(|c| c.0 == "rev_days_since").unwrap().1;
    // 2024-01 營收在 2024-02-09（五）以前未公布：2024-02-08 仍是 2023-12 的年增率
    let i8 = cal.iter().position(|x| *x == d("2024-02-08")).unwrap();
    let i12 = cal.iter().position(|x| *x == d("2024-02-12")).unwrap();
    let rev = |y, m| inp.revenue.iter().find(|r| (r.year, r.month) == (y, m)).unwrap().revenue as f64;
    approx(yoy[i8], rev(2023, 12) / rev(2022, 12) - 1.0);
    approx(yoy[i12], rev(2024, 1) / rev(2023, 1) - 1.0);
    approx(days[i12], 2.0); // 2/10 公布（週六），2/12 已過 2 天
}

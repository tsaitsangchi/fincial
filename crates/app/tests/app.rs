//! 應用層的整合測試：在記憶體資料庫放入少量合成資料，檢查回傳的結構。

use chrono::{Datelike, NaiveDate, Weekday};
use fincial_app::{decision_report, evaluate, latest_risk, risk_report};
use fincial_core::{DailyBar, FeatureSetInfo, FeatureValue, Market, RiskModelRow, Security, StockPanelRow};
use fincial_storage::{RiskStorage, SqliteStorage, StockStorage, Storage};
use rust_decimal::Decimal;
use rust_decimal::prelude::FromPrimitive;

const VERSION: &str = "risk-v1-2026test";
const STOCKS: usize = 12;
const DAYS: usize = 80;
/// 面板只有最後 4 天；模型訓練資料到倒數第 3 天（倒數第 4 天有完整資料，但早於訓練期）
const PANEL_DAYS: usize = 4;

fn weekdays(n: usize) -> Vec<NaiveDate> {
    let mut d = NaiveDate::from_ymd_opt(2026, 7, 1).unwrap();
    let mut out = Vec::new();
    while out.len() < n {
        if !matches!(d.weekday(), Weekday::Sat | Weekday::Sun) {
            out.push(d);
        }
        d = d.succ_opt().unwrap();
    }
    out
}

fn bar(id: &str, date: NaiveDate, close: f64) -> DailyBar {
    let p = Decimal::from_f64(close).unwrap().round_dp(2);
    DailyBar { stock_id: id.into(), date, open: p, high: p, low: p, close: p, volume: 1_000_000, turnover: 100_000_000, trades: 1000 }
}

fn spec(kind: &str, intercept: f64, feature: &str, transform: &str, coef: f64, extra: &str) -> String {
    format!(
        r#"{{"kind": "{kind}", "intercept": {intercept}, "terms": [{{"feature": "{feature}", "coef": {coef}, "impute": 0.3, "transform": "{transform}", "clip_min": null, "mean": null, "scale": null}}], "extra": {{{extra}}}}}"#
    )
}

/// `wild`：最近 20 日每檔每天 ±4%（實際波動遠高於模型預測的 vol_20）。
fn fixture(wild: bool) -> (SqliteStorage, Vec<NaiveDate>) {
    let mut s = SqliteStorage::open_in_memory().unwrap();
    let dates = weekdays(DAYS);
    let ids: Vec<String> = (0..STOCKS).map(|i| format!("{}", 1001 + i)).collect();

    s.upsert_securities(
        &ids.iter()
            .map(|id| Security { stock_id: id.clone(), name: format!("測試{id}"), market: Market::Twse, industries: vec!["半導體業".into()], info_date: None })
            .collect::<Vec<_>>(),
    )
    .unwrap();

    let mut bars: Vec<DailyBar> = dates.iter().map(|d| bar("TAIEX", *d, 20000.0)).collect();
    for (k, id) in ids.iter().enumerate() {
        let mut px = 100.0;
        for (t, d) in dates.iter().enumerate() {
            let common = if t % 2 == 0 { 0.004 } else { -0.004 };
            let own = (((t * 7 + k * 13) % 11) as f64 - 5.0) / 1000.0;
            let shock = if wild && t + 20 >= DAYS { if (t + k) % 2 == 0 { 0.04 } else { -0.04 } } else { 0.0 };
            px *= 1.0 + common + own + shock;
            bars.push(bar(id, *d, px));
        }
    }
    // 選股範圍以外：0050（跟著共同因子）與 00632R（共同因子的反向）
    let (mut etf, mut inv) = (100.0, 20.0);
    for (t, d) in dates.iter().enumerate() {
        let common = if t % 2 == 0 { 0.004 } else { -0.004 };
        let wiggle = (((t * 5) % 7) as f64 - 3.0) / 2000.0;
        etf *= 1.0 + common + wiggle;
        inv *= 1.0 - common;
        bars.push(bar("0050", *d, etf));
        bars.push(bar("00632R", *d, inv));
    }
    s.upsert_daily_bars(&bars).unwrap();

    let info = FeatureSetInfo { name: "market".into(), version: 1, columns: vec!["twii_vol_20".into()], computed_at: None };
    let values: Vec<FeatureValue> = dates.iter().map(|d| FeatureValue { date: *d, name: "twii_vol_20".into(), value: 0.2 }).collect();
    s.replace_feature_set(&info, &values).unwrap();

    let panel_info = FeatureSetInfo { name: "stock".into(), version: 1, columns: vec!["vol_20".into()], computed_at: None };
    let panel: Vec<StockPanelRow> = dates[DAYS - PANEL_DAYS..]
        .iter()
        .flat_map(|d| {
            ids.iter().enumerate().map(move |(k, id)| StockPanelRow {
                date: *d,
                stock_id: id.clone(),
                industry: "半導體業".into(),
                // 0.15–0.92：最後兩檔是高風險股（≥ 80%）
                values: vec![Some(0.15 + 0.07 * k as f64)],
            })
        })
        .collect();
    s.replace_stock_panel(&panel_info, &panel).unwrap();

    let trained = dates[DAYS - 3];
    let m = |name: &str, spec: String| RiskModelRow { model_version: VERSION.into(), name: name.into(), trained_through: trained, spec };
    s.replace_risk_models(
        VERSION,
        &[
            m("market_vol", spec("linear_log", 0.0, "twii_vol_20", "log", 1.0, r#""target_vol": 0.15, "max_exposure": 1.0"#)),
            m("market_p_down", spec("logistic", -2.0, "twii_vol_20", "raw", 0.0, r#""state_q70": 0.5, "state_q90": 0.9"#)),
            m("market_p_up", spec("logistic", -1.0, "twii_vol_20", "raw", 0.0, "")),
            m("stock_vol", spec("linear_log", 0.0, "vol_20", "log", 1.0, "")),
            m("stock_extreme", spec("logistic", -3.0, "vol_20", "raw", 1.0, "")),
        ],
    )
    .unwrap();
    (s, dates)
}

#[test]
fn decision_report_weights_missing_and_breadth() {
    let (s, dates) = fixture(false);
    let r = decision_report(&s, 0.15, &["1001".into(), "1003".into(), "9999".into()]).unwrap();
    assert_eq!(r.panel_date, dates[DAYS - 1]);
    assert_eq!(r.missing, vec!["9999".to_string()]);
    assert!(r.holdings_given);
    assert_eq!(r.positions.len(), 2);
    // 波動倒數加權：1001（15%）的權重是 1003（29%）的 0.29 / 0.15 倍，依權重由大到小
    let (a, b) = (&r.positions[0], &r.positions[1]);
    assert_eq!((a.stock_id.as_str(), b.stock_id.as_str()), ("1001", "1003"));
    assert!((a.weight + b.weight - 1.0).abs() < 1e-12);
    assert!((a.weight / b.weight - b.pred_vol / a.pred_vol).abs() < 1e-9);
    assert_eq!(a.name, "測試1001");
    assert!(a.p_extreme.is_some() && a.source == fincial_app::decision::RiskSource::Model);
    let c = a.close.expect("有日 K 就有收盤價");
    assert_eq!(c.date, dates[DAYS - 1]);
    assert!(c.price > 0.0);
    assert_eq!(r.vol_method, fincial_app::decision::VolMethod::Equicorr);
    // 2 檔：上限無法同時滿足、分散度提醒取 5 檔那一列
    assert!(!r.caps_apply);
    assert_eq!(r.breadth_warning.as_ref().map(|w| w.sample_size), Some(5));
    assert!((r.exposure - (r.target_vol / r.portfolio_vol).min(1.0)).abs() < 1e-12);
    assert!(r.rho > 0.0 && r.rho <= 1.0, "共同因子讓相關為正：{}", r.rho);
    assert!(r.realized_vol.is_some());
}

#[test]
fn decision_report_whole_universe_flags_high_risk() {
    let (s, _) = fixture(false);
    let r = decision_report(&s, 0.15, &[]).unwrap();
    assert!(!r.holdings_given);
    assert_eq!(r.positions.len(), STOCKS);
    let high: Vec<&str> = r.positions.iter().filter(|p| p.high_risk).map(|p| p.stock_id.as_str()).collect();
    assert_eq!(high, vec!["1011", "1012"]);
    assert!((r.positions.iter().map(|p| p.weight).sum::<f64>() - 1.0).abs() < 1e-12);
    assert!(r.positions.windows(2).all(|w| w[0].weight >= w[1].weight));
}

#[test]
fn decision_report_rejects_bad_input() {
    let (s, _) = fixture(false);
    assert!(decision_report(&s, 0.15, &["9999".into()]).is_err(), "全部不在選股範圍");
    assert!(decision_report(&s, 0.0, &[]).is_err(), "目標波動超出範圍");
}

#[test]
fn decision_report_warns_when_realized_vol_spikes() {
    let (calm, _) = fixture(false);
    let (wild, _) = fixture(true);
    let holdings = ["1001".to_string(), "1002".into(), "1003".into()];
    assert!(decision_report(&calm, 0.15, &holdings).unwrap().spike_exposure.is_none());
    let r = decision_report(&wild, 0.15, &holdings).unwrap();
    let rv = r.realized_vol.unwrap();
    assert!(rv > r.portfolio_vol * fincial_app::decision::SPIKE_RATIO, "{rv} vs {}", r.portfolio_vol);
    let e = r.spike_exposure.expect("實際波動急升時要提醒");
    assert!((e - (0.15 / rv).min(1.0)).abs() < 1e-12 && e < r.exposure);
}

#[test]
fn risk_report_writes_predictions_and_catches_up() {
    let (mut s, dates) = fixture(false);
    let trained = dates[DAYS - 3];
    // 早於訓練期的日期（面板與特徵都有）：會偷看未來，必須因為這個原因拒絕
    let err = risk_report(&mut s, None, Some(dates[DAYS - 4]), false).unwrap_err().to_string();
    assert!(err.contains("偷看未來"), "{err}");

    let first = risk_report(&mut s, None, Some(dates[DAYS - 3]), false).unwrap();
    assert_eq!((first.market_date, first.panel_date), (dates[DAYS - 3], dates[DAYS - 3]));
    assert_eq!(first.stocks.len(), STOCKS);
    assert!((first.market.pred_vol - 0.2).abs() < 1e-12);
    assert!(first.market_date >= trained);

    // 補上漏掉的倒數第 2 天，再產生最新一天
    let latest = risk_report(&mut s, None, None, true).unwrap();
    assert_eq!(latest.caught_up, vec![dates[DAYS - 2]]);
    assert_eq!(latest.market_date, dates[DAYS - 1]);
    assert_eq!(s.last_prediction_date("market", "risk-v1-2").unwrap(), Some(dates[DAYS - 1]));

    // 評估：3 天的預測都還沒有已實現的結果
    let ev = evaluate(&s);
    // 測試資料沒有 10 日、1 日標籤，評估應回報缺少標籤而不是 panic
    assert!(ev.is_err());
}

#[test]
fn catch_up_skips_days_before_training_cutoff() {
    // 舊版本最後預測在倒數第 5 天；新模型訓練到倒數第 3 天。
    // 倒數第 4 天有完整資料，但早於新模型的訓練期：補漏時必須跳過（否則會偷看未來）。
    let (mut s, dates) = fixture(false);
    let old = fincial_core::RiskPrediction {
        date: dates[DAYS - 5],
        scope: "market".into(),
        id: "TAIEX".into(),
        metric: "pred_vol_20".into(),
        value: 0.2,
        model_version: "risk-v1-2025old".into(),
    };
    s.upsert_risk_predictions(&[old]).unwrap();
    let r = risk_report(&mut s, None, None, true).unwrap();
    assert_eq!(r.caught_up, vec![dates[DAYS - 3], dates[DAYS - 2]]);
}

#[test]
fn latest_risk_does_not_write() {
    let (s, dates) = fixture(false);
    let r = latest_risk(&s).unwrap();
    assert_eq!((r.market_date, r.panel_date), (dates[DAYS - 1], dates[DAYS - 1]));
    assert_eq!(r.stocks.len(), STOCKS);
    assert_eq!(r.stocks[0].name, "測試1001");
    assert_eq!(r.stocks[0].close.map(|c| c.date), Some(dates[DAYS - 1]));
    // 測試面板沒有 RSI 欄位：有 rsi 結構但值為空
    assert_eq!(r.stocks[0].rsi.map(|x| (x.rsi_6, x.rsi_12)), Some((None, None)));
    assert!(s.risk_prediction_versions().unwrap().is_empty(), "檢視用的報告不可寫入紙上交易紀錄");
}

#[test]
fn holdings_outside_universe_and_inverse_etf() {
    use fincial_app::decision::{EtfKind, RiskSource, VolMethod};
    let (s, _) = fixture(false);
    let r = decision_report(&s, 0.15, &["1001".into(), "0050".into(), "00632R".into(), "9999".into()]).unwrap();
    // 0050 用實際波動估計，放進權重；00632R 另外列出；9999 沒有資料
    let ids: Vec<&str> = r.positions.iter().map(|p| p.stock_id.as_str()).collect();
    assert_eq!(ids.len(), 2);
    assert!(ids.contains(&"1001") && ids.contains(&"0050"));
    let etf = r.positions.iter().find(|p| p.stock_id == "0050").unwrap();
    assert_eq!((etf.source, etf.p_extreme), (RiskSource::Realized, None));
    assert!(etf.pred_vol > 0.0);
    assert_eq!(r.vol_method, VolMethod::SampleCorr);
    assert_eq!(r.missing, vec!["9999".to_string()]);
    let h = &r.hedges[0];
    assert_eq!((h.stock_id.as_str(), h.kind), ("00632R", EtfKind::Inverse));
    assert!(h.corr_to_stocks.unwrap() < -0.5, "反向 ETF 與股票部位負相關：{:?}", h.corr_to_stocks);
    assert!(h.beta_to_stocks.unwrap() < 0.0);
    assert!(h.vol_60.unwrap() > 0.0);
    assert!(h.close.is_some() && etf.close.is_some());
    // 只有反向 ETF：拒絕並說明
    let err = decision_report(&s, 0.15, &["00632R".into()]).unwrap_err().to_string();
    assert!(err.contains("反向"), "{err}");
}

//! 大盤特徵與未來 N 日報酬標籤。
//!
//! 每一列代表台股交易日 t 收盤後的狀態：特徵只使用 t 收盤時已經公布的資料，
//! 標籤是含息報酬指數從 t 收盤到 t+N 收盤的報酬。

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};
use fincial_core::{DailyBar, decimal};
use rust_decimal::Decimal;
use fincial_storage::Storage;

use crate::ops::{self, Col, Points};

/// 預設預測天數（交易日）。
pub const DEFAULT_HORIZON: usize = 10;

/// 資料庫中的特徵組與標籤組名稱。
pub const FEATURE_SET: &str = "market";
/// 特徵公式版本。修改任何特徵的計算方式（名稱不變）時要遞增，
/// 讓讀取端知道資料庫裡的特徵是哪一版公式算出來的。
pub const FEATURE_VERSION: u32 = 4; // v4：加入台指期基差、美債殖利率、央行利率、原油、黃金

/// 交易日曆所用的指數。
const CALENDAR_ID: &str = "TAIEX";
/// 計算台積電 ADR 溢價用的現股。
const TSMC_ID: &str = "2330";
/// 一股 ADR 代表的普通股股數。
const TSM_ADR_RATIO: f64 = 5.0;

/// 美股、匯率最多容許往回找幾個日曆日（涵蓋長假）。
const MAX_GAP_DAYS: i64 = 7;

/// 序列在台股 t 日收盤時是否已知。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Availability {
    /// 台股當天收盤後公布（指數、法人、融資融券、期貨、匯率）
    SameDay,
    /// 只能用前一個日期以前的值（美股：美國 t 日收盤在台股 t 日收盤之後）
    PreviousDay,
}

/// 在美國或國際市場交易的序列，台股收盤時只知道前一天的值。
const FOREIGN_PREFIXES: &[&str] = &["us:", "bond:", "rate:", "crude:", "gold:"];

pub fn availability(series_id: &str) -> Availability {
    if FOREIGN_PREFIXES.iter().any(|p| series_id.starts_with(p)) { Availability::PreviousDay } else { Availability::SameDay }
}

/// 計算特徵需要的序列。
pub const SERIES_IDS: &[&str] = &[
    "tri:TAIEX:price",
    "tri:TPEx:price",
    "inst:Foreign_Investor:buy",
    "inst:Foreign_Investor:sell",
    "inst:Foreign_Dealer_Self:buy",
    "inst:Foreign_Dealer_Self:sell",
    "inst:Investment_Trust:buy",
    "inst:Investment_Trust:sell",
    "inst:Dealer:buy",
    "inst:Dealer:sell",
    "inst:Dealer_self:buy",
    "inst:Dealer_self:sell",
    "inst:Dealer_Hedging:buy",
    "inst:Dealer_Hedging:sell",
    "margin:MarginPurchaseMoney:TodayBalance",
    "margin:ShortSale:TodayBalance",
    "fut_inst:TX:外資:long_open_interest_balance_volume",
    "fut_inst:TX:外資:short_open_interest_balance_volume",
    "us:^GSPC:Close",
    "us:^SOX:Close",
    "us:^VIX:Close",
    "us:TSM:Close",
    "fx:USD:spot_buy",
    "fx:USD:cash_buy",
    "fx:JPY:cash_buy",
    "fx:KRW:cash_buy",
    "fx:CNY:cash_buy",
    "opt:TXO:call_volume",
    "opt:TXO:put_volume",
    "opt:TXO:call_oi",
    "opt:TXO:put_oi",
    "opt_inst:TXO:買權:外資:long_open_interest_balance_volume",
    "opt_inst:TXO:買權:外資:short_open_interest_balance_volume",
    "opt_inst:TXO:賣權:外資:long_open_interest_balance_volume",
    "opt_inst:TXO:賣權:外資:short_open_interest_balance_volume",
    "fut:TX:near_close",
    "fut:TX:oi",
    "bond:United States 3-Month:value",
    "bond:United States 2-Year:value",
    "bond:United States 10-Year:value",
    "rate:FED:interest_rate",
    "crude:WTI:price",
    "gold:Price",
];

/// 特徵計算的輸入，全部載入記憶體。
#[derive(Debug, Clone, Default)]
pub struct MarketInputs {
    /// 台股交易日（加權指數有資料的日子），與 `taiex` 一一對應
    pub calendar: Vec<NaiveDate>,
    pub taiex: Vec<DailyBar>,
    /// 台積電現股日 K
    pub tsmc: Vec<DailyBar>,
    pub series: HashMap<String, Vec<(NaiveDate, f64)>>,
}

impl MarketInputs {
    pub fn load(store: &impl Storage) -> fincial_storage::Result<Self> {
        let taiex = store.daily_bars(CALENDAR_ID, None, None)?;
        let tsmc = store.daily_bars(TSMC_ID, None, None)?;
        let mut series = HashMap::new();
        for id in SERIES_IDS {
            series.insert(id.to_string(), store.series(id, None, None)?);
        }
        Ok(Self { calendar: taiex.iter().map(|b| b.date).collect(), taiex, tsmc, series })
    }

    /// 模擬「站在 `end` 收盤時」能取得的資料：台股資料到 `end`（含），
    /// 美股只到 `end` 之前。用來驗證特徵沒有偷看未來。
    pub fn as_of(&self, end: NaiveDate) -> Self {
        let taiex: Vec<_> = self.taiex.iter().filter(|b| b.date <= end).cloned().collect();
        let series = self
            .series
            .iter()
            .map(|(id, pts)| {
                let keep = |d: NaiveDate| match availability(id) {
                    Availability::SameDay => d <= end,
                    Availability::PreviousDay => d < end,
                };
                (id.clone(), pts.iter().copied().filter(|p| keep(p.0)).collect())
            })
            .collect();
        Self {
            calendar: taiex.iter().map(|b| b.date).collect(),
            taiex,
            tsmc: self.tsmc.iter().filter(|b| b.date <= end).cloned().collect(),
            series,
        }
    }

    fn s(&self, id: &str) -> &Points {
        self.series.get(id).map_or(&[], Vec::as_slice)
    }

    /// 台股序列對齊交易日（日期必須相同）。
    fn tw(&self, id: &str) -> Col {
        debug_assert_eq!(availability(id), Availability::SameDay);
        ops::align_exact(&self.calendar, self.s(id))
    }

    /// 依可用性對齊非台股日曆的序列。
    fn asof(&self, id: &str, pts: &Points) -> Col {
        let strict = availability(id) == Availability::PreviousDay;
        ops::align_asof(&self.calendar, pts, strict, MAX_GAP_DAYS)
    }

    /// 在來源自己的交易日上算 n 期報酬，再對齊台股交易日。
    fn ext_ret(&self, id: &str, n: usize) -> Col {
        self.asof(id, &ops::native_pct_change(self.s(id), n))
    }

    fn net(&self, entity: &str) -> Col {
        ops::zip_with(&self.tw(&format!("inst:{entity}:buy")), &self.tw(&format!("inst:{entity}:sell")), |b, s| b - s)
    }
}

/// 特徵表：每列一個交易日。
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureTable {
    pub dates: Vec<NaiveDate>,
    /// （欄位名稱, 值），順序固定
    pub features: Vec<(&'static str, Col)>,
    pub horizon: usize,
    /// 未來 `horizon` 個交易日的含息報酬；最後 `horizon` 列為 `None`
    pub forward_return: Col,
}

impl FeatureTable {
    pub fn feature(&self, name: &str) -> Option<&Col> {
        self.features.iter().find(|(n, _)| *n == name).map(|(_, c)| c)
    }

    /// 標籤：未來報酬大於 0 為 1（多），否則為 0（空）。
    pub fn label_up(&self) -> Vec<Option<u8>> {
        self.forward_return.iter().map(|r| r.map(|r| u8::from(r > 0.0))).collect()
    }
}

/// 計算大盤特徵與標籤。
pub fn market_features(inp: &MarketInputs, horizon: usize) -> FeatureTable {
    let tri = inp.tw("tri:TAIEX:price");
    let tpex = inp.tw("tri:TPEx:price");
    let bar = |f: fn(&DailyBar) -> Option<f64>| -> Col { inp.taiex.iter().map(f).collect() };
    let range = bar(|b| Some(decimal::to_f64(b.high - b.low) / decimal::to_f64(b.close)));
    // FinMind 的加權指數有整段成交金額為 0 的資料（2017-12、2018-09、2026-02），
    // 視為缺值，否則以成交金額為分母的比例會被嚴重放大
    let turnover = bar(|b| (b.turnover > 0).then_some(b.turnover as f64));

    let logret = ops::log_returns(&tri);
    let vol = |n| ops::map(&ops::rolling(&logret, n, ops::std), |s| s * 252f64.sqrt());
    let vol20 = vol(20);
    let vol60 = vol(60);
    let ret20 = ops::pct_change(&tri, 20);

    // 法人淨買超：外資含外資自營（2017-12 起分開揭露）；
    // 自營商在 2014-12 拆成自行買賣與避險，合併回來保持前後一致
    let foreign_dealer = inp.net("Foreign_Dealer_Self");
    let foreign = ops::zip_with(
        &inp.net("Foreign_Investor"),
        &foreign_dealer.iter().map(|x| Some(x.unwrap_or(0.0))).collect::<Col>(),
        |a, b| a + b,
    );
    let trust = inp.net("Investment_Trust");
    let dealer_split = ops::zip_with(&inp.net("Dealer_self"), &inp.net("Dealer_Hedging"), |a, b| a + b);
    let dealer: Col =
        dealer_split.iter().zip(inp.net("Dealer")).map(|(new, old)| new.or(old)).collect();

    let margin = inp.tw("margin:MarginPurchaseMoney:TodayBalance");
    let short = inp.tw("margin:ShortSale:TodayBalance");
    let fut_net_oi = ops::map(
        &ops::zip_with(
            &inp.tw("fut_inst:TX:外資:long_open_interest_balance_volume"),
            &inp.tw("fut_inst:TX:外資:short_open_interest_balance_volume"),
            |l, s| l - s,
        ),
        |x| x / 10_000.0, // 萬口
    );

    let vix = inp.asof("us:^VIX:Close", inp.s("us:^VIX:Close"));
    let tsm = inp.asof("us:TSM:Close", inp.s("us:TSM:Close"));
    let usd = inp.asof("fx:USD:spot_buy", inp.s("fx:USD:spot_buy"));
    let tsmc_close = ops::align_exact(
        &inp.calendar,
        &inp.tsmc.iter().map(|b| (b.date, decimal::to_f64(b.close))).collect::<Vec<_>>(),
    );
    let adr_twd = ops::zip_with(&tsm, &usd, |t, fx| t * fx / TSM_ADR_RATIO);
    let usd_chg20 = ops::pct_change(&usd, 20);
    let foreign_net20 = ops::rolling_ratio(&foreign, &turnover, 20);
    // 美元兌某貨幣 = (台幣/美元) / (台幣/該貨幣)，用現金買入價
    let usd_cash = inp.asof("fx:USD:cash_buy", inp.s("fx:USD:cash_buy"));
    let cross = |code: &str| {
        let id = format!("fx:{code}:cash_buy");
        ops::zip_with(&usd_cash, &inp.asof(&id, inp.s(&id)), |u, x| u / x)
    };

    let mut features: Vec<(&'static str, Col)> = vec![
        // 大盤動能與趨勢（含息報酬指數）
        ("twii_ret_1", ops::pct_change(&tri, 1)),
        ("twii_ret_5", ops::pct_change(&tri, 5)),
        ("twii_ret_20", ret20.clone()),
        ("twii_ret_60", ops::pct_change(&tri, 60)),
        ("twii_ret_120", ops::pct_change(&tri, 120)),
        ("twii_gap_ma20", ops::gap_to_ma(&tri, 20)),
        ("twii_gap_ma60", ops::gap_to_ma(&tri, 60)),
        ("twii_gap_ma200", ops::gap_to_ma(&tri, 200)),
        ("twii_drawdown_250", ops::zip_with(&tri, &ops::rolling(&tri, 250, ops::max), |x, m| x / m - 1.0)),
        // 波動與量能（加權指數日 K）
        ("twii_vol_20", vol20.clone()),
        ("twii_vol_60", vol60.clone()),
        ("twii_vol_ratio", ops::zip_with(&vol20, &vol60, |a, b| a / b)),
        ("twii_range_20", ops::rolling(&range, 20, ops::mean)),
        ("twii_turnover_ratio", ops::zip_with(&ops::rolling(&turnover, 5, ops::mean), &ops::rolling(&turnover, 60, ops::mean), |a, b| a / b)),
        // 中小型股相對強弱
        ("tpex_rel_20", ops::zip_with(&ops::pct_change(&tpex, 20), &ret20, |a, b| a - b)),
        // 法人淨買超占成交金額比例
        ("foreign_net_5", ops::rolling_ratio(&foreign, &turnover, 5)),
        ("foreign_net_20", foreign_net20.clone()),
        ("trust_net_5", ops::rolling_ratio(&trust, &turnover, 5)),
        ("trust_net_20", ops::rolling_ratio(&trust, &turnover, 20)),
        ("dealer_net_5", ops::rolling_ratio(&dealer, &turnover, 5)),
        // 融資融券
        ("margin_chg_5", ops::pct_change(&margin, 5)),
        ("margin_chg_20", ops::pct_change(&margin, 20)),
        ("short_chg_20", ops::pct_change(&short, 20)),
        // 台指期外資淨未平倉（2018-06 起）
        ("fut_foreign_net_oi", fut_net_oi.clone()),
        ("fut_foreign_net_oi_chg_5", ops::diff(&fut_net_oi, 5)),
        // 美股前一晚
        ("spx_ret_1", inp.ext_ret("us:^GSPC:Close", 1)),
        ("spx_ret_5", inp.ext_ret("us:^GSPC:Close", 5)),
        ("sox_ret_1", inp.ext_ret("us:^SOX:Close", 1)),
        ("sox_ret_5", inp.ext_ret("us:^SOX:Close", 5)),
        ("sox_ret_20", inp.ext_ret("us:^SOX:Close", 20)),
        ("vix", vix),
        ("vix_chg_5", inp.ext_ret("us:^VIX:Close", 5)),
        ("tsm_ret_1", inp.ext_ret("us:TSM:Close", 1)),
        // 台積電 ADR 換算新台幣後相對現股的溢價
        ("tsm_adr_premium", ops::zip_with(&adr_twd, &tsmc_close, |adr, tw| adr / tw - 1.0)),
        // 匯率：正值代表新台幣貶值（外資匯出時台幣通常走貶）
        ("usd_twd_chg_1", ops::pct_change(&usd, 1)),
        ("usd_twd_chg_5", ops::pct_change(&usd, 5)),
        ("usd_twd_chg_20", usd_chg20.clone()),
        ("usd_twd_chg_60", ops::pct_change(&usd, 60)),
        ("usd_twd_gap_ma60", ops::gap_to_ma(&usd, 60)),
        ("usd_twd_vol_20", ops::map(&ops::rolling(&ops::log_returns(&usd), 20, ops::std), |s| s * 252f64.sqrt())),
        // 區域資金：美元兌亞洲貨幣 20 日變化，正值代表該貨幣貶值
        ("usd_jpy_chg_20", ops::pct_change(&cross("JPY"), 20)),
        ("usd_krw_chg_20", ops::pct_change(&cross("KRW"), 20)),
        ("usd_cny_chg_20", ops::pct_change(&cross("CNY"), 20)),
        // 外資長期資金方向，以及「外資賣超 × 台幣貶值」同時發生的程度（匯出的替代指標）
        ("foreign_net_60", ops::rolling_ratio(&foreign, &turnover, 60)),
        ("foreign_outflow_20", ops::zip_with(&foreign_net20, &usd_chg20, |f, fx| (-f).max(0.0) * fx.max(0.0) * 1e4)),
        // 日曆：月份（除權息旺季、年底作帳等季節性）與當月第幾個交易日（月初效應）。
        // 不提供「距月底幾天」，因為那需要知道未來的交易日曆
        ("cal_month", inp.calendar.iter().map(|d| Some(f64::from(d.month()))).collect()),
        ("cal_tdom", trading_day_of_month(&inp.calendar)),
    ];

    // 台指選擇權：Put/Call 比（成交量、未平倉量）與外資在買權、賣權的淨未平倉（萬口）
    let opt = |f: &str| inp.tw(&format!("opt:TXO:{f}"));
    let (call_vol, put_vol, call_oi, put_oi) = (opt("call_volume"), opt("put_volume"), opt("call_oi"), opt("put_oi"));
    let pc_oi = ops::zip_with(&put_oi, &call_oi, |p, c| p / c);
    let foreign_opt = |side: &str| {
        let id = |f: &str| format!("opt_inst:TXO:{side}:外資:{f}_open_interest_balance_volume");
        ops::map(&ops::zip_with(&inp.tw(&id("long")), &inp.tw(&id("short")), |l, s| l - s), |x| x / 10_000.0)
    };
    let (foreign_call, foreign_put) = (foreign_opt("買權"), foreign_opt("賣權"));
    features.extend([
        ("opt_pc_volume_5", ops::rolling_ratio(&put_vol, &call_vol, 5)),
        ("opt_pc_volume_20", ops::rolling_ratio(&put_vol, &call_vol, 20)),
        ("opt_pc_oi", pc_oi.clone()),
        ("opt_pc_oi_chg_5", ops::diff(&pc_oi, 5)),
        ("opt_foreign_net_call_oi", foreign_call.clone()),
        ("opt_foreign_net_put_oi", foreign_put.clone()),
        // 外資選擇權偏多程度：買權淨多單 − 賣權淨多單
        ("opt_foreign_bias", ops::zip_with(&foreign_call, &foreign_put, |c, p| c - p)),
    ]);

    // 台指期：基差（近月收盤 / 加權指數 − 1，正 = 期貨溢價）與未平倉變化
    let spot: Col = inp.taiex.iter().map(|b| Some(decimal::to_f64(b.close))).collect();
    let basis = ops::zip_with(&inp.tw("fut:TX:near_close"), &spot, |f, s| f / s - 1.0);
    let tx_oi = inp.tw("fut:TX:oi");
    // 美國與國際市場：只用前一天（含）以前的值
    let ext = |id: &str| inp.asof(id, inp.s(id));
    let y10 = ext("bond:United States 10-Year:value");
    let y2 = ext("bond:United States 2-Year:value");
    let y3m = ext("bond:United States 3-Month:value");
    // 央行利率只在會議日有資料，是階梯函數：沿用最近一次決議（最多往回 400 天）
    let fed = ops::align_asof(&inp.calendar, inp.s("rate:FED:interest_rate"), true, 400);
    features.extend([
        ("fut_basis", basis.clone()),
        ("fut_basis_5", ops::rolling(&basis, 5, ops::mean)),
        ("fut_oi_chg_20", ops::pct_change(&tx_oi, 20)),
        ("bond_10y", y10.clone()),
        ("bond_spread_10_2", ops::zip_with(&y10, &y2, |a, b| a - b)),
        ("bond_spread_10_3m", ops::zip_with(&y10, &y3m, |a, b| a - b)),
        ("bond_10y_chg_20", ops::diff(&y10, 20)),
        ("fed_rate_chg_250", ops::diff(&fed, 250)),
        ("crude_chg_20", ops::pct_change(&ext("crude:WTI:price"), 20)),
        ("gold_chg_20", ops::pct_change(&ext("gold:Price"), 20)),
    ]);

    // 技術指標：以加權指數（價格指數）的開高低收計算
    let px = |f: fn(&DailyBar) -> Decimal| -> Col { inp.taiex.iter().map(|b| Some(decimal::to_f64(f(b)))).collect() };
    features.extend(crate::indicators::indicator_set(&px(|b| b.high), &px(|b| b.low), &px(|b| b.close)));

    let forward_return = forward_returns(&tri, horizon);
    FeatureTable { dates: inp.calendar.clone(), features, horizon, forward_return }
}

/// 含息報酬指數從 t 收盤到 t+horizon 收盤的報酬。
fn forward_returns(tri: &[Option<f64>], horizon: usize) -> Col {
    (0..tri.len())
        .map(|t| match (tri[t], tri.get(t + horizon).copied().flatten()) {
            (Some(now), Some(later)) if now != 0.0 => Some(later / now - 1.0),
            _ => None,
        })
        .collect()
}

/// 各預測天數的未來報酬（標籤）；特徵與預測天數無關，只需計算一次。
pub fn market_labels(inp: &MarketInputs, horizon: usize) -> Col {
    forward_returns(&inp.tw("tri:TAIEX:price"), horizon)
}

/// 當月第幾個交易日（從 1 開始），只依賴當天以前的交易日。
fn trading_day_of_month(calendar: &[NaiveDate]) -> Col {
    let mut n = 0.0;
    calendar
        .iter()
        .enumerate()
        .map(|(i, d)| {
            let same_month = i > 0 && {
                let prev = calendar[i - 1];
                (prev.year(), prev.month()) == (d.year(), d.month())
            };
            n = if same_month { n + 1.0 } else { 1.0 };
            Some(n)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trading_day_of_month_resets_each_month() {
        let d = |s| fincial_core::parse_date(s).unwrap();
        let cal = [d("2026-10-29"), d("2026-10-30"), d("2026-11-02"), d("2026-11-03"), d("2026-11-04")];
        assert_eq!(
            trading_day_of_month(&cal),
            vec![Some(1.0), Some(2.0), Some(1.0), Some(2.0), Some(3.0)]
        );
    }
}

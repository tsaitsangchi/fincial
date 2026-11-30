//! 個股特徵與標籤（全部對齊台股交易日曆）。
//!
//! 還原報酬：除權息、分割、減資都以「事件前收盤價 → 參考價」表示，事件當天的
//! 報酬 = 收盤價 / (前一日收盤 × 參考價 / 事件前價格) − 1，等於股利再投入的
//! 總報酬。開盤價以同一天的還原因子換算，用來計算「隔天開盤進場」的標籤。

use std::collections::{BTreeMap, HashMap};

use chrono::NaiveDate;
use fincial_core::tw::{SecurityKind, limit_ratio, price_limits};
use fincial_core::{
    CorporateAction, DailyBar, DividendEvent, MonthlyRevenue, StockInstitutional, StockMargin,
    StockSeriesPoint, StockShareholding, StockValuation, decimal,
};
use fincial_storage::{StockStorage, Storage};
use rust_decimal::Decimal;

use crate::ops::{self, Col};

/// 新上市（櫃）前幾個交易日不設漲跌幅。
const NO_LIMIT_FIRST_DAYS: usize = 5;
/// 判斷超出漲跌幅時的容許誤差。
const LIMIT_TOLERANCE: f64 = 0.0005;

/// 本益比等每日資料最多往回找幾個日曆日。
const MAX_GAP_DAILY: i64 = 10;
/// 月營收最多往回找幾個日曆日。
const MAX_GAP_REVENUE: i64 = 75;

/// 單一股票計算特徵所需的全部資料。
#[derive(Debug, Clone, Default)]
pub struct StockInputs {
    pub stock_id: String,
    pub bars: Vec<DailyBar>,
    pub dividends: Vec<DividendEvent>,
    pub actions: Vec<CorporateAction>,
    pub institutional: Vec<StockInstitutional>,
    pub margin: Vec<StockMargin>,
    pub valuation: Vec<StockValuation>,
    pub revenue: Vec<MonthlyRevenue>,
    pub shareholding: Vec<StockShareholding>,
    /// 財報、借券、當沖、股利政策等一般序列
    pub series: Vec<StockSeriesPoint>,
}

impl StockInputs {
    pub fn load<S: Storage + StockStorage>(store: &S, stock_id: &str) -> fincial_storage::Result<Self> {
        Ok(Self {
            stock_id: stock_id.to_string(),
            bars: store.daily_bars(stock_id, None, None)?,
            dividends: store.dividend_events(stock_id)?,
            actions: store.corporate_actions(stock_id)?,
            institutional: store.stock_institutional(stock_id, None, None)?,
            margin: store.stock_margin(stock_id, None, None)?,
            valuation: store.stock_valuation(stock_id, None, None)?,
            revenue: store.monthly_revenue(stock_id)?,
            shareholding: store.stock_shareholding(stock_id, None, None)?,
            series: store.stock_series(stock_id, "")?,
        })
    }

    /// 站在 `end` 收盤時能取得的資料（月營收以公布日判斷）。
    pub fn as_of(&self, end: NaiveDate) -> Self {
        Self {
            stock_id: self.stock_id.clone(),
            bars: self.bars.iter().filter(|x| x.date <= end).cloned().collect(),
            dividends: self.dividends.iter().filter(|x| x.date <= end).cloned().collect(),
            actions: self.actions.iter().filter(|x| x.date <= end).cloned().collect(),
            institutional: self.institutional.iter().filter(|x| x.date <= end).cloned().collect(),
            margin: self.margin.iter().filter(|x| x.date <= end).cloned().collect(),
            valuation: self.valuation.iter().filter(|x| x.date <= end).cloned().collect(),
            revenue: self.revenue.iter().filter(|x| x.published <= end).cloned().collect(),
            shareholding: self.shareholding.iter().filter(|x| x.date <= end).cloned().collect(),
            // 季報以公布期限判斷，其餘為資料日期
            series: self.series.iter().filter(|x| x.available <= end).cloned().collect(),
        }
    }
}

/// 對齊交易日曆的還原價格序列。停牌或沒有資料的日子為 `None`。
#[derive(Debug, Clone, PartialEq)]
pub struct Adjusted {
    /// 原始收盤價
    pub close: Col,
    /// 總報酬指數（第一個交易日 = 1）
    pub total_return: Col,
    /// 以同日還原因子換算的開盤價、最高價、最低價（與 `total_return` 同一尺度）
    pub adj_open: Col,
    pub adj_high: Col,
    pub adj_low: Col,
    /// 每日總報酬
    pub daily_return: Col,
    /// 成交股數、成交金額
    pub volume: Col,
    pub turnover: Col,
    /// 開盤即在漲停價（買不到）、跌停價（賣不掉）
    pub open_limit_up: Vec<bool>,
    pub open_limit_down: Vec<bool>,
    /// 價格斷點：依參考價的單日報酬超出漲跌幅，代表缺漏的公司行動、長期停牌
    /// 或代號重複使用等資料問題。這天的報酬視為未知（總報酬指數不跳動），
    /// 跨過斷點的標籤設為缺值。
    pub discontinuity: Vec<bool>,
}

/// 依除權息、分割、減資計算還原報酬。
pub fn adjust(calendar: &[NaiveDate], inp: &StockInputs) -> Adjusted {
    let n = calendar.len();
    let index: HashMap<NaiveDate, usize> = calendar.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    // 每天的還原因子 = Π 參考價 / 事件前價格
    let mut factor: HashMap<NaiveDate, Decimal> = HashMap::new();
    let mut add = |date: NaiveDate, before: Decimal, reference: Decimal| {
        if before > Decimal::ZERO && reference > Decimal::ZERO {
            *factor.entry(date).or_insert(Decimal::ONE) *= reference / before;
        }
    };
    for e in &inp.dividends {
        add(e.date, e.before_price, e.reference_price);
    }
    for a in &inp.actions {
        add(a.date, a.before_price, a.reference_price);
    }

    let kind = SecurityKind::infer(&inp.stock_id);
    let mut out = Adjusted {
        close: vec![None; n],
        total_return: vec![None; n],
        adj_open: vec![None; n],
        adj_high: vec![None; n],
        adj_low: vec![None; n],
        daily_return: vec![None; n],
        volume: vec![None; n],
        turnover: vec![None; n],
        open_limit_up: vec![false; n],
        open_limit_down: vec![false; n],
        discontinuity: vec![false; n],
    };
    let mut traded = 0usize;
    let mut prev: Option<(Decimal, f64)> = None; // (前一個有成交日的收盤, 總報酬指數)
    for b in &inp.bars {
        if b.is_untraded() {
            continue;
        }
        let Some(&i) = index.get(&b.date) else { continue };
        let f = factor.get(&b.date).copied().unwrap_or(Decimal::ONE);
        let close = decimal::to_f64(b.close);
        let tr = match prev {
            Some((prev_close, prev_tr)) => {
                let reference = prev_close * f;
                let limits = price_limits(reference, kind, b.date);
                out.open_limit_up[i] = b.open >= limits.up;
                out.open_limit_down[i] = b.open <= limits.down;
                let r = close / decimal::to_f64(reference) - 1.0;
                let limit = decimal::to_f64(limit_ratio(b.date)) + LIMIT_TOLERANCE;
                if traded >= NO_LIMIT_FIRST_DAYS && r.abs() > limit {
                    out.discontinuity[i] = true;
                    prev_tr
                } else {
                    out.daily_return[i] = Some(r);
                    prev_tr * (1.0 + r)
                }
            }
            None => 1.0,
        };
        out.close[i] = Some(close);
        out.total_return[i] = Some(tr);
        out.adj_open[i] = Some(decimal::to_f64(b.open) * tr / close);
        out.adj_high[i] = Some(decimal::to_f64(b.high) * tr / close);
        out.adj_low[i] = Some(decimal::to_f64(b.low) * tr / close);
        out.volume[i] = Some(b.volume as f64);
        out.turnover[i] = Some(b.turnover as f64);
        prev = Some((b.close, tr));
        traded += 1;
    }
    out
}

/// t+1 開盤進場、持有 `horizon` 個交易日、t+1+horizon 開盤出場的總報酬。
/// 持有期間（不含進場日當天）有價格斷點時為缺值。
pub fn forward_open_returns(adj: &Adjusted, horizon: usize) -> Col {
    let n = adj.adj_open.len();
    // 斷點的前綴和，用來快速判斷區間內有沒有斷點
    let mut breaks = vec![0usize; n + 1];
    for i in 0..n {
        breaks[i + 1] = breaks[i] + usize::from(adj.discontinuity[i]);
    }
    (0..n)
        .map(|t| {
            let (entry_i, exit_i) = (t + 1, t + 1 + horizon);
            let entry = adj.adj_open.get(entry_i).copied().flatten()?;
            let exit = adj.adj_open.get(exit_i).copied().flatten()?;
            if breaks[exit_i + 1] - breaks[entry_i + 1] > 0 {
                return None;
            }
            (entry > 0.0).then(|| exit / entry - 1.0)
        })
        .collect()
}

/// 個股特徵名稱（順序固定）。
pub const FEATURE_NAMES: &[&str] = &[
    "ret_5", "ret_20", "ret_60", "ret_120", "mom_12_1", "gap_ma20", "gap_ma60", "high_250_gap",
    "vol_20", "vol_60", "beta_60", "idio_vol_60", "max_ret_20", "volume_ratio_5_60", "log_turnover_60",
    "foreign_net_5", "foreign_net_20", "trust_net_5", "trust_net_20", "dealer_net_5", "foreign_streak",
    "trust_streak", "margin_chg_5", "margin_chg_20", "short_chg_20", "short_margin_ratio", "margin_util",
    "shortable", "ep", "is_loss", "bp", "dividend_yield", "rev_yoy", "rev_yoy_3m", "rev_mom", "rev_accel",
    "rev_days_since",
    // 外資持股比例（%）與變化（百分點）
    "foreign_ratio", "foreign_ratio_chg_5", "foreign_ratio_chg_20", "foreign_ratio_chg_60",
    // 財報、借券、當沖、股利政策（fundamentals.rs）
    "gross_margin_ttm", "op_margin_ttm", "roe_ttm", "roa_ttm", "eps_yoy", "gross_margin_chg_yoy",
    "debt_ratio", "ocf_to_assets_ttm", "accruals_ttm",
    "sbl_ratio", "sbl_chg_20", "lend_fee_20", "day_trade_ratio_20", "cash_div_yield",
    // 技術指標（以還原後的開高低收計算）
    "ta_rsi_6", "ta_rsi_12", "ta_rsi_20", "ta_rsi_40", "ta_k_9", "ta_d_9", "ta_kd_diff_9", "ta_k_40",
    "ta_kd_diff_40", "ta_macd_hist", "ta_boll_b_20", "ta_boll_b_60", "ta_willr_14",
];

/// 計算單一股票在每個交易日的特徵；`market_return` 為大盤每日報酬（算 β 用）。
pub fn stock_features(calendar: &[NaiveDate], market_return: &[Option<f64>], inp: &StockInputs) -> Vec<(&'static str, Col)> {
    let adj = adjust(calendar, inp);
    // 停牌期間價格不變、成交量為 0；只用過去的值填補，長視窗特徵才不會因停牌整段消失
    let tr = &ops::ffill(&adj.total_return);
    let volume = &ops::zero_fill_after_start(&adj.volume);
    let turnover = &ops::zero_fill_after_start(&adj.turnover);
    let logret = ops::log_returns(tr);
    let ann = |s: f64| s * 252f64.sqrt();
    let vol = |n| ops::map(&ops::rolling(&logret, n, ops::std), ann);
    let (beta, idio) = beta_and_idio(&adj.daily_return, market_return, 60);

    let flows = institutional_nets(calendar, &inp.institutional);
    let margin = margin_columns(calendar, &inp.margin);
    let val = valuation_columns(calendar, &inp.valuation);
    let rev = revenue_columns(calendar, &inp.revenue);

    let mut cols: Vec<(&'static str, Col)> = vec![
        ("ret_5", ops::pct_change(tr, 5)),
        ("ret_20", ops::pct_change(tr, 20)),
        ("ret_60", ops::pct_change(tr, 60)),
        ("ret_120", ops::pct_change(tr, 120)),
        // 12-1 個月動能：跳過最近一個月（避開短期反轉）
        ("mom_12_1", shift_ratio(tr, 20, 250)),
        ("gap_ma20", ops::gap_to_ma(tr, 20)),
        ("gap_ma60", ops::gap_to_ma(tr, 60)),
        ("high_250_gap", ops::zip_with(tr, &ops::rolling(tr, 250, ops::max), |x, m| x / m - 1.0)),
        ("vol_20", vol(20)),
        ("vol_60", vol(60)),
        ("beta_60", beta),
        ("idio_vol_60", ops::map(&idio, ann)),
        ("max_ret_20", ops::rolling(&adj.daily_return, 20, ops::max)),
        ("volume_ratio_5_60", ops::zip_with(&ops::rolling(volume, 5, ops::mean), &ops::rolling(volume, 60, ops::mean), |a, b| a / b)),
        ("log_turnover_60", ops::map(&ops::rolling(turnover, 60, ops::mean), |x| x.max(1.0).ln())),
        ("foreign_net_5", ops::rolling_ratio(&flows.foreign, volume, 5)),
        ("foreign_net_20", ops::rolling_ratio(&flows.foreign, volume, 20)),
        ("trust_net_5", ops::rolling_ratio(&flows.trust, volume, 5)),
        ("trust_net_20", ops::rolling_ratio(&flows.trust, volume, 20)),
        ("dealer_net_5", ops::rolling_ratio(&flows.dealer, volume, 5)),
        ("foreign_streak", streak(&flows.foreign)),
        ("trust_streak", streak(&flows.trust)),
        ("margin_chg_5", ops::pct_change(&margin.balance, 5)),
        ("margin_chg_20", ops::pct_change(&margin.balance, 20)),
        ("short_chg_20", ops::pct_change(&margin.short_balance, 20)),
        ("short_margin_ratio", ops::zip_with(&margin.short_balance, &margin.balance, |s, m| s / m)),
        ("margin_util", ops::zip_with(&margin.balance, &margin.limit, |b, l| b / l)),
        ("shortable", margin.shortable),
        ("ep", val.ep),
        ("is_loss", val.is_loss),
        ("bp", val.bp),
        ("dividend_yield", val.dividend_yield),
        ("rev_yoy", rev.yoy),
        ("rev_yoy_3m", rev.yoy_3m),
        ("rev_mom", rev.mom),
        ("rev_accel", rev.accel),
        ("rev_days_since", rev.days_since),
    ];
    let ratio = ops::align_asof(calendar, &inp.shareholding.iter().map(|x| (x.date, x.foreign_ratio)).collect::<Vec<_>>(), false, MAX_GAP_DAILY);
    cols.extend([
        ("foreign_ratio", ratio.clone()),
        ("foreign_ratio_chg_5", ops::diff(&ratio, 5)),
        ("foreign_ratio_chg_20", ops::diff(&ratio, 20)),
        ("foreign_ratio_chg_60", ops::diff(&ratio, 60)),
    ]);
    let shares = ops::align_asof(calendar, &inp.shareholding.iter().map(|x| (x.date, x.shares_issued as f64)).collect::<Vec<_>>(), false, MAX_GAP_DAILY);
    cols.extend(crate::fundamentals::features(calendar, &inp.series, volume, &adj.close, &shares));
    // 技術指標：停牌日沿用前值，避免視窗型指標整段消失
    cols.extend(crate::indicators::indicator_set(&ops::ffill(&adj.adj_high), &ops::ffill(&adj.adj_low), tr));
    debug_assert_eq!(cols.iter().map(|c| c.0).collect::<Vec<_>>(), FEATURE_NAMES);
    cols
}

/// tr[t−skip] / tr[t−lookback] − 1
fn shift_ratio(v: &[Option<f64>], skip: usize, lookback: usize) -> Col {
    (0..v.len())
        .map(|t| {
            let recent = v.get(t.checked_sub(skip)?).copied().flatten()?;
            let old = v.get(t.checked_sub(lookback)?).copied().flatten()?;
            (old > 0.0).then(|| recent / old - 1.0)
        })
        .collect()
}

/// 滾動 β 與殘差波動（日報酬，未年化）；視窗內缺值的日子略過，有效天數須達 80%。
fn beta_and_idio(stock: &[Option<f64>], market: &[Option<f64>], n: usize) -> (Col, Col) {
    let min_obs = n * 4 / 5;
    let mut beta = vec![None; stock.len()];
    let mut idio = vec![None; stock.len()];
    for t in (n - 1)..stock.len() {
        let pairs: Vec<(f64, f64)> = (t + 1 - n..=t)
            .filter_map(|k| Some((stock[k]?, *market.get(k)?.as_ref()?)))
            .collect();
        if pairs.len() < min_obs {
            continue;
        }
        let m = pairs.len() as f64;
        let (mx, my) = (pairs.iter().map(|p| p.1).sum::<f64>() / m, pairs.iter().map(|p| p.0).sum::<f64>() / m);
        let cov: f64 = pairs.iter().map(|(y, x)| (x - mx) * (y - my)).sum();
        let var: f64 = pairs.iter().map(|(_, x)| (x - mx).powi(2)).sum();
        if var <= 0.0 {
            continue;
        }
        let b = cov / var;
        let a = my - b * mx;
        let resid: Vec<f64> = pairs.iter().map(|(y, x)| y - a - b * x).collect();
        beta[t] = Some(b);
        idio[t] = Some(ops::std(&resid));
    }
    (beta, idio)
}

/// 連續淨買超（正）或淨賣超（負）的天數；缺值時歸零。
fn streak(net: &[Option<f64>]) -> Col {
    let mut s = 0.0f64;
    net.iter()
        .map(|x| {
            s = match x {
                Some(v) if *v > 0.0 => s.max(0.0) + 1.0,
                Some(v) if *v < 0.0 => s.min(0.0) - 1.0,
                Some(_) => 0.0,
                None => return None,
            };
            Some(s)
        })
        .collect()
}

struct Flows {
    foreign: Col,
    trust: Col,
    dealer: Col,
}

/// 法人每日淨買超股數：外資含外資自營；自營商含自行買賣、避險與改制前的合計。
fn institutional_nets(calendar: &[NaiveDate], rows: &[StockInstitutional]) -> Flows {
    let mut by_date: BTreeMap<NaiveDate, (f64, f64, f64)> = BTreeMap::new();
    for r in rows {
        let e = by_date.entry(r.date).or_default();
        let net = (r.buy - r.sell) as f64;
        match r.investor.as_str() {
            "Foreign_Investor" | "Foreign_Dealer_Self" => e.0 += net,
            "Investment_Trust" => e.1 += net,
            "Dealer_self" | "Dealer_Hedging" | "Dealer" => e.2 += net,
            _ => {}
        }
    }
    let pts = |f: fn(&(f64, f64, f64)) -> f64| -> Vec<(NaiveDate, f64)> { by_date.iter().map(|(d, v)| (*d, f(v))).collect() };
    Flows {
        foreign: ops::align_exact(calendar, &pts(|v| v.0)),
        trust: ops::align_exact(calendar, &pts(|v| v.1)),
        dealer: ops::align_exact(calendar, &pts(|v| v.2)),
    }
}

struct MarginCols {
    balance: Col,
    short_balance: Col,
    limit: Col,
    shortable: Col,
}

fn margin_columns(calendar: &[NaiveDate], rows: &[StockMargin]) -> MarginCols {
    let col = |f: fn(&StockMargin) -> f64| ops::align_exact(calendar, &rows.iter().map(|m| (m.date, f(m))).collect::<Vec<_>>());
    let positive = |c: Col| c.into_iter().map(|x| x.filter(|v| *v > 0.0)).collect::<Col>();
    MarginCols {
        balance: positive(col(|m| m.margin_balance as f64)),
        short_balance: col(|m| m.short_balance as f64),
        limit: positive(col(|m| m.margin_limit as f64)),
        shortable: col(|m| f64::from(u8::from(m.short_limit > 0))),
    }
}

struct ValuationCols {
    ep: Col,
    is_loss: Col,
    bp: Col,
    dividend_yield: Col,
}

/// 本益比為 0 代表虧損：盈餘殖利率記為 0 並標記 `is_loss`。
fn valuation_columns(calendar: &[NaiveDate], rows: &[StockValuation]) -> ValuationCols {
    let col = |f: fn(&StockValuation) -> Option<f64>| {
        let pts: Vec<(NaiveDate, f64)> = rows.iter().filter_map(|v| Some((v.date, f(v)?))).collect();
        ops::align_asof(calendar, &pts, false, MAX_GAP_DAILY)
    };
    ValuationCols {
        ep: col(|v| Some(if v.per > 0.0 { 1.0 / v.per } else { 0.0 })),
        is_loss: col(|v| Some(f64::from(u8::from(v.per <= 0.0)))),
        bp: col(|v| (v.pbr > 0.0).then(|| 1.0 / v.pbr)),
        dividend_yield: col(|v| Some(v.dividend_yield)),
    }
}

struct RevenueCols {
    yoy: Col,
    yoy_3m: Col,
    mom: Col,
    accel: Col,
    days_since: Col,
}

/// 月營收指標：每筆以「公布日」為可用日期，只用該月份（含）以前的營收計算。
fn revenue_columns(calendar: &[NaiveDate], rows: &[MonthlyRevenue]) -> RevenueCols {
    let by_month: HashMap<(i32, u32), f64> = rows.iter().map(|r| ((r.year, r.month), r.revenue as f64)).collect();
    let back = |(y, m): (i32, u32), k: u32| -> (i32, u32) {
        let idx = y * 12 + m as i32 - 1 - k as i32;
        (idx.div_euclid(12), idx.rem_euclid(12) as u32 + 1)
    };
    let get = |ym: (i32, u32)| by_month.get(&ym).copied().filter(|v| *v > 0.0);
    let yoy_of = |ym: (i32, u32)| Some(get(ym)? / get(back(ym, 12))? - 1.0);

    let mut sorted: Vec<&MonthlyRevenue> = rows.iter().collect();
    sorted.sort_by_key(|r| (r.published, r.year, r.month));
    let mut pts: [Vec<(NaiveDate, f64)>; 5] = Default::default();
    for r in sorted {
        let ym = (r.year, r.month);
        let metrics = [
            yoy_of(ym),
            (|| {
                let now: f64 = (0..3).map(|k| get(back(ym, k))).sum::<Option<f64>>()?;
                let before: f64 = (12..15).map(|k| get(back(ym, k))).sum::<Option<f64>>()?;
                Some(now / before - 1.0)
            })(),
            (|| Some(get(ym)? / get(back(ym, 1))? - 1.0))(),
            (|| Some(yoy_of(ym)? - yoy_of(back(ym, 1))?))(),
            Some(0.0), // 佔位：公布日
        ];
        for (k, v) in metrics.into_iter().enumerate() {
            if let Some(v) = v {
                pts[k].push((r.published, v));
            }
        }
    }
    let align = |p: &[(NaiveDate, f64)]| ops::align_asof(calendar, &dedup_last(p), false, MAX_GAP_REVENUE);
    // 距最新公布日的天數
    let published: Vec<(NaiveDate, f64)> = dedup_last(&pts[4]).into_iter().map(|(d, _)| (d, 0.0)).collect();
    let mut days_since = vec![None; calendar.len()];
    let mut j = 0;
    for (i, d) in calendar.iter().enumerate() {
        while j < published.len() && published[j].0 <= *d {
            j += 1;
        }
        if let Some((p, _)) = j.checked_sub(1).map(|k| published[k]) {
            let days = (*d - p).num_days();
            if days <= MAX_GAP_REVENUE {
                days_since[i] = Some(days as f64);
            }
        }
    }
    RevenueCols { yoy: align(&pts[0]), yoy_3m: align(&pts[1]), mom: align(&pts[2]), accel: align(&pts[3]), days_since }
}

/// 同一天有多筆時保留最後一筆（同日公布多個月份時取最新月份）。
fn dedup_last(p: &[(NaiveDate, f64)]) -> Vec<(NaiveDate, f64)> {
    let mut out: Vec<(NaiveDate, f64)> = Vec::with_capacity(p.len());
    for &(d, v) in p {
        match out.last_mut() {
            Some(last) if last.0 == d => last.1 = v,
            _ => out.push((d, v)),
        }
    }
    out
}

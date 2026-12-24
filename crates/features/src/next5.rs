//! 大盤之後 5 個交易日：漲 ≥ +2%、跌 ≤ −2%、盤整（兩者之間）的機會。
//!
//! 事先設定與檢驗：docs/preregistration/market_3way_5d.md（2026-12-08 通過）。研究版是 `ml/market_3way_5d.py`
//! （逐年重新訓練）；這裡是每晚用的版本，和 `ml/turning_points.py` 的 `fit_live`／`apply_live` 相同：
//! - 用今天以前、已經知道 5 天後結果的所有日子訓練（大盤特徵 2006-02-08 起）。
//! - 15 個市場特徵（和 20 日預警相同），用平均與標準差（ddof = 1，和 pandas 相同）標準化。
//! - L2 邏輯迴歸（C = 0.1，截距不懲罰；和 scikit-learn 相同的目標函數，見 [`logistic_l2`]）。
//! - 今天的特徵缺值時，沿用最近一天的值。
//! - P(盤整) = 1 − P(漲) − P(跌)；兩個加起來超過 1 時等比例縮到 1，盤整為 0。

use chrono::{Datelike, NaiveDate};
use serde::{Deserialize, Serialize};

use crate::train::{logistic_l2, sigmoid};

/// 和 `ml/turning_points.py` 的 `WARN_FEATS` 相同（順序也相同）。
pub const FEATURES: [&str; 15] = [
    "twii_vol_20",
    "twii_vol_ratio",
    "twii_drawdown_250",
    "twii_gap_ma200",
    "twii_gap_ma60",
    "twii_ret_20",
    "foreign_net_20",
    "margin_chg_20",
    "opt_pc_oi",
    "opt_pc_volume_5",
    "fut_basis",
    "vix",
    "vix_chg_5",
    "sox_ret_20",
    "usd_twd_chg_20",
];
/// 幾個交易日後
pub const HORIZON: usize = 5;
/// 漲跌的門檻
pub const THRESHOLD: f64 = 0.02;
/// 「大動」：中間有一段漲、跌這麼多也算（[`big_move`]）
pub const SWING: f64 = 0.03;
const C: f64 = 0.1;

/// 猜幾個交易日後、漲跌超過多少。模型、特徵都一樣，只有這兩個數字不同。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub horizon: usize,
    pub threshold: f64,
}
/// 每晚的 5 天 ±2%（燈號用這個）
pub const FIVE: Spec = Spec { horizon: HORIZON, threshold: THRESHOLD };
/// 兩週 ±3%（使用者 2026-12-08：漲跌都用 3% 才一致；docs/preregistration/market_3way_10d.md）
pub const TEN: Spec = Spec { horizon: 10, threshold: 0.03 };
/// 保留期（2023 起）模型數字的 95% 分位（`data/market_3way_5d.json`）：比這高的數字很少出現，驗證的依據較少。
pub const UP_TOP: f64 = 0.549;
pub const DOWN_TOP: f64 = 0.312;

/// 像 2008 年那樣的長空頭裡，模型（拿掉 2008–2009 年重新訓練）說漲的機會 ≥ [`UP_TOP`] 的日子，之後 5 個交易日實際怎麼走
/// （docs/preregistration/crisis_check_5d.md；`crates/cli/examples/crisis_check.rs` 2026-12-08 跑一次，僅供參考）。
/// 頁面和 AI 對話在「很少見」那句後面寫出來（使用者 2026-12-08 同意）。
pub const BEAR_2008: BearCheck = BearCheck { days: 179, up_days: 73, down_days: 55 };

/// 一段期間裡，之後 5 個交易日漲超過 2%、跌超過 2% 的天數。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct BearCheck {
    pub days: usize,
    pub up_days: usize,
    pub down_days: usize,
}

/// 七種燈號，由紅到綠（docs/preregistration/future_lights.md）：紅色系＝往上的機會比平常高，綠色系＝往下的機會比平常高，
/// 灰＝和平常差不多。燈號只說未來的機會，不說過去的走勢（使用者 2026-12-08 要求），也不是買賣建議。
pub const LIGHTS: [&str; 7] = ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
/// 過去幾個交易日拿來和實際比（使用者 2026-12-24：「改為過去 60 個交易日」；以前是 30）
pub const HISTORY_DAYS: usize = 60;

/// e（機會比平常多出多少）→ 燈號在 [`LIGHTS`] 的位置。分界 ±0.05、±0.15、±0.25；
/// 剛好在 +0.05、+0.15、+0.25 算比較紅的那一級，剛好在 −0.05、−0.15、−0.25 算比較綠的那一級（和 lot_sizing 的 level() 相同）。
pub fn light_level(e: f64) -> usize {
    if e >= 0.25 {
        0
    } else if e >= 0.15 {
        1
    } else if e >= 0.05 {
        2
    } else if e > -0.05 {
        3
    } else if e > -0.15 {
        4
    } else if e > -0.25 {
        5
    } else {
        6
    }
}

/// 大盤的 e：(漲超過 2% 的機會 − 平常的比例) − (跌超過 2% 的機會 − 平常的比例)。
pub fn market_edge(up: f64, down: f64, base_up: f64, base_down: f64) -> f64 {
    (up - base_up) - (down - base_down)
}

/// 大盤的燈號名稱。
pub fn market_light(up: f64, down: f64, base_up: f64, base_down: f64) -> &'static str {
    LIGHTS[light_level(market_edge(up, down, base_up, base_down))]
}

/// 會不會大動（[`big_move`]）的機會和平常的比例。docs/preregistration/market_big_5d.md
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Big {
    /// 頁面上的機會：不會比「漲超過 2%」加「跌超過 2%」小（大動包含那兩件事）
    pub p: f64,
    /// 平常的比例：訓練期間大動的比例
    pub base: f64,
    /// 模型原本的數字
    pub raw: f64,
}

impl Big {
    fn new(raw: f64, base: f64, up: f64, down: f64) -> Self {
        Big { p: raw.max(up + down).min(1.0), base, raw }
    }
}

/// 一段收盤裡，任何一個收盤到後面任何一個收盤，最多漲過、跌過多少（都是正的）。
pub fn swings(closes: &[f64]) -> (f64, f64) {
    let (mut up, mut down) = (0.0f64, 0.0f64);
    let (mut low, mut high) = (f64::INFINITY, 0.0f64);
    for &c in closes {
        (low, high) = (low.min(c), high.max(c));
        (up, down) = (up.max(c / low - 1.0), down.max(1.0 - c / high));
    }
    (up, down)
}

/// 大動：合計漲跌 2% 以上，或中間有一段漲、跌 3% 以上。使用者 2026-12-24：「12/17~12/23有漲3%與跌3%應視為有大動」
/// （先漲 7%、再跌 6%，合計只有 1.1%；以前只看合計，所以寫成沒大動）。`closes`：說的那天和之後每一天的收盤。
pub fn big_move(closes: &[f64]) -> bool {
    let (Some(from), Some(to)) = (closes.first(), closes.last()) else { return false };
    let (up, down) = swings(closes);
    (to / from - 1.0).abs() >= THRESHOLD || up >= SWING || down >= SWING
}

/// 某一天的燈號：那天的兩個機會、平常的比例（都是用那天以前的資料訓練的）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightDay {
    pub date: NaiveDate,
    pub up: f64,
    pub down: f64,
    pub base_up: f64,
    pub base_down: f64,
    pub light: String,
    /// 5 個交易日後實際漲跌多少；還沒滿 5 天時沒有
    #[serde(default)]
    pub ret: Option<f64>,
    /// 那天的收盤，和那天自己比前一個交易日漲跌多少（頁面上「大盤當天」那一排；舊檔案沒有）
    #[serde(default)]
    pub close: Option<f64>,
    #[serde(default)]
    pub moved: Option<f64>,
    /// 用的是當天就記下來的機會（預測對帳）；不是的話是用那天以前的資料重算的
    #[serde(default)]
    pub logged: bool,
    /// 會不會大動：那天說的（`big_logged`：當天就記下來的；2026-12-24 起才有）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub big: Option<Big>,
    #[serde(default)]
    pub big_logged: bool,
    /// 之後 5 個交易日中間最多漲過、跌過多少（[`swings`]）；還沒滿 5 天時沒有
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swung: Option<(f64, f64)>,
}

impl LightDay {
    /// 後來有沒有大動；還沒滿 5 天時是 None
    pub fn moved_big(&self) -> Option<bool> {
        let (up, down) = self.swung.unwrap_or_default();
        self.ret.map(|r| r.abs() >= THRESHOLD || up >= SWING || down >= SWING)
    }
}

/// 依交易日排序的加權指數收盤與特徵；`features[j][i]` 是 [`FEATURES`] 第 j 個在第 i 天的值。
pub struct Inputs {
    pub dates: Vec<NaiveDate>,
    pub close: Vec<f64>,
    pub features: Vec<Vec<Option<f64>>>,
}

impl Inputs {
    /// 站在第 `i` 天看得到的部分（那天和以前）。
    pub fn until(&self, i: usize) -> Inputs {
        Inputs { dates: self.dates[..=i].to_vec(), close: self.close[..=i].to_vec(), features: self.features.iter().map(|c| c[..=i].to_vec()).collect() }
    }
}

/// 今天的三個機會。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Next5 {
    /// 資料日期（加權指數最後一個有成交量的交易日）
    pub as_of: NaiveDate,
    pub horizon: usize,
    pub threshold: f64,
    /// 頁面上的機會（三個加起來是 1）
    pub up: f64,
    pub flat: f64,
    pub down: f64,
    /// 模型原本的數字（兩個加起來超過 1 時才和 `up`／`down` 不同）
    pub up_raw: f64,
    pub down_raw: f64,
    /// 平常的比例：訓練期間實際發生的比例
    pub base_up: f64,
    pub base_flat: f64,
    pub base_down: f64,
    /// 會不會大動（只有 5 天的有）
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub big: Option<Big>,
    /// 過去很少出現的高數字（保留期的 95% 分位）；超過時頁面加註
    pub up_top: f64,
    pub down_top: f64,
    /// 像 2008 年那樣的長空頭裡，漲的機會超過 `up_top` 的日子實際怎麼走（[`BEAR_2008`]）；頁面接在「很少見」後面
    #[serde(default)]
    pub bear_2008: BearCheck,
    /// 訓練用的日子
    pub train_rows: usize,
    pub train_from: NaiveDate,
    pub train_to: NaiveDate,
    /// 今天缺值、沿用前幾天數值的特徵
    pub carried: Vec<String>,
    /// 燈號（[`LIGHTS`] 之一；docs/preregistration/future_lights.md）
    #[serde(default)]
    pub light: String,
    /// 過去 [`HISTORY_DAYS`] 個交易日的燈號，由舊到新，最後一天是今天（[`history`]；只有寫檔前才補上）
    #[serde(default)]
    pub history: Vec<LightDay>,
    /// `history` 第一天的前一個交易日晚上說的：第一段（每 5 天一段）講的就是它說的那 5 天
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub before: Option<LightDay>,
    /// 未來第 6–30 個交易日每一格的燈號（第 1–5 天就是今天的燈號；[`crate::ahead::next30`]；只有寫檔前才補上）
    #[serde(default)]
    pub ahead: Vec<crate::ahead::AheadDay>,
    /// 未來第 1–30 個交易日是哪一天（扣掉已公布的休市日；沒有休市日的資料時是空的）
    #[serde(default)]
    pub ahead_dates: Vec<NaiveDate>,
    /// 檢驗時紅色系、綠色系的日子後來漲的比例（[`crate::ahead::LATER`]）
    #[serde(default)]
    pub ahead_later: Vec<crate::ahead::Later>,
    /// 過去 [`HISTORY_DAYS`] 個交易日的預測和實際比對（[`crate::lookback`]）：`history` 裡滿 5 天的日子加起來
    #[serde(default)]
    pub tally: Option<crate::lookback::Tally>,
    /// 30 個交易日前說的接下來 30 天，和後來實際走的
    #[serde(default)]
    pub look: Option<crate::lookback::Look>,
    /// 沒看過的年份裡，會不會大動、往哪邊各看得多準（[`crate::lookback::SIZE_SEEN`]）
    #[serde(default)]
    pub size_seen: Vec<crate::lookback::SizeSeen>,
    /// 兩週（10 個交易日）±3% 的平常比例（[`base_rates`]；只有寫檔前才補上）。
    /// 漲跌用同一個門檻（使用者 2026-12-08）；10 天 ±3% 的模型沒有通過驗證（docs/preregistration/market_3way_10d.md），
    /// 所以跌超過 3% 只給平常的比例
    #[serde(default)]
    pub two_week: Option<Base>,
}

/// 某個天數、門檻的平常比例：訓練用的日子（15 個特徵都有值、知道結果）裡，漲超過、跌超過門檻的比例。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Base {
    pub horizon: usize,
    pub threshold: f64,
    pub up: f64,
    pub down: f64,
    /// 算比例用的天數
    pub days: usize,
}

/// [`Base`]：和模型訓練用同樣的日子（所以和 [`next_n`] 的 `base_up`、`base_down` 相同），不訓練模型。日子太少（< 200）時是 None。
pub fn base_rates(inp: &Inputs, spec: Spec) -> Option<Base> {
    let n = inp.dates.len();
    if n <= spec.horizon {
        return None;
    }
    let full = |i: usize| (0..FEATURES.len()).all(|j| inp.features[j][i].is_some_and(f64::is_finite));
    let rows: Vec<usize> = (0..n - spec.horizon).filter(|&i| full(i)).collect();
    if rows.len() < 200 {
        return None;
    }
    let (up, down) = labels(inp, &rows, spec);
    let k = rows.len() as f64;
    Some(Base { horizon: spec.horizon, threshold: spec.threshold, up: up.iter().sum::<f64>() / k, down: down.iter().sum::<f64>() / k, days: rows.len() })
}

/// 一個事件（漲或跌）的模型。
#[derive(Debug, Clone, PartialEq)]
pub struct Fit {
    /// 訓練期間每個特徵的平均、標準差
    pub mean: Vec<f64>,
    pub sd: Vec<f64>,
    pub intercept: f64,
    pub coef: Vec<f64>,
    /// 平常的比例
    pub base: f64,
}

impl Fit {
    /// `x[j]` 是第 j 個特徵（只含訓練的日子），`y` 為 0／1。
    fn new(x: &[Vec<f64>], y: &[f64]) -> Self {
        let n = y.len() as f64;
        let mean: Vec<f64> = x.iter().map(|c| c.iter().sum::<f64>() / n).collect();
        let sd: Vec<f64> = x
            .iter()
            .zip(&mean)
            .map(|(c, m)| {
                let s = (c.iter().map(|v| (v - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
                if s == 0.0 { 1.0 } else { s }
            })
            .collect();
        let z: Vec<Vec<f64>> = x.iter().zip(&mean).zip(&sd).map(|((c, m), s)| c.iter().map(|v| (v - m) / s).collect()).collect();
        let (intercept, coef) = logistic_l2(&z, y, C);
        Self { mean, sd, intercept, coef, base: y.iter().sum::<f64>() / n }
    }

    pub fn predict(&self, row: &[f64]) -> f64 {
        let z: f64 = row.iter().enumerate().map(|(j, v)| self.coef[j] * (v - self.mean[j]) / self.sd[j]).sum();
        sigmoid(self.intercept + z)
    }
}

/// 猜「接下來 `day` 個交易日」的兩個模型：每晚訓練的係數單獨拿出來，放進模型檔用（crates/app/src/modelfile.rs）。
#[derive(Debug, Clone, PartialEq)]
pub struct DayModel {
    pub day: usize,
    /// 漲跌的門檻
    pub threshold: f64,
    pub up: Fit,
    pub down: Fit,
    /// 訓練用的日子：幾天、從哪天到哪天
    pub rows: usize,
    pub from: NaiveDate,
    pub to: NaiveDate,
}

impl DayModel {
    /// `row`：照 [`FEATURES`] 的特徵（[`latest`]）
    pub fn chances(&self, row: &[f64]) -> WalkDay {
        WalkDay { up: self.up.predict(row), down: self.down.predict(row), base_up: self.up.base, base_down: self.down.base }
    }
}

/// 第 5 天（今天的燈號）的模型
pub fn five_model(inp: &Inputs) -> Result<DayModel, String> {
    model_with(inp, HORIZON, THRESHOLD, |rows| labels(inp, rows, FIVE))
}

pub(crate) fn model_with(inp: &Inputs, day: usize, threshold: f64, labels: impl Fn(&[usize]) -> (Vec<f64>, Vec<f64>)) -> Result<DayModel, String> {
    let t = today_with(inp, day, labels)?;
    let (from, to) = (inp.dates[t.rows[0]], inp.dates[*t.rows.last().expect("至少 200 天")]);
    Ok(DayModel { day, threshold, up: t.fit_up, down: t.fit_down, rows: t.rows.len(), from, to })
}

/// 今天的特徵；缺值的沿用最近一天的值，回傳的第二項是哪幾個。
pub fn latest(inp: &Inputs) -> Result<(Vec<f64>, Vec<String>), String> {
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    let last = inp.dates.len().checked_sub(1).ok_or("沒有加權指數的資料")?;
    let mut row = Vec::with_capacity(FEATURES.len());
    let mut carried = Vec::new();
    for (j, name) in FEATURES.iter().enumerate() {
        let v = (0..=last).rev().find_map(|i| value(j, i)).ok_or_else(|| format!("特徵 {name} 沒有任何資料"))?;
        if value(j, last).is_none() {
            carried.push((*name).to_string());
        }
        row.push(v);
    }
    Ok((row, carried))
}

/// 今天要用的兩個模型與特徵（[`next5`]、[`drivers`]、[`crate::ahead`] 共用）。
struct Today {
    fit_up: Fit,
    fit_down: Fit,
    row: Vec<f64>,
    carried: Vec<String>,
    rows: Vec<usize>,
    /// 訓練日子的特徵（一個特徵一串）
    x: Vec<Vec<f64>>,
}

fn today(inp: &Inputs, spec: Spec) -> Result<Today, String> {
    today_with(inp, spec.horizon, |rows| labels(inp, rows, spec))
}

/// 用全部已經知道 `horizon` 天結果的日子訓練，算今天漲、跌兩件事的機會和平常的比例；`labels` 給訓練日子的答案。
pub(crate) fn chances_today(inp: &Inputs, horizon: usize, labels: impl Fn(&[usize]) -> (Vec<f64>, Vec<f64>)) -> Result<WalkDay, String> {
    let t = today_with(inp, horizon, labels)?;
    Ok(WalkDay { up: t.fit_up.predict(&t.row), down: t.fit_down.predict(&t.row), base_up: t.fit_up.base, base_down: t.fit_down.base })
}

fn today_with(inp: &Inputs, horizon: usize, labels: impl Fn(&[usize]) -> (Vec<f64>, Vec<f64>)) -> Result<Today, String> {
    let n = inp.dates.len();
    if inp.close.len() != n || inp.features.len() != FEATURES.len() || inp.features.iter().any(|c| c.len() != n) {
        return Err("加權指數收盤和特徵的天數不一致".into());
    }
    if n <= horizon {
        return Err("加權指數的資料太少".into());
    }
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    // 訓練：15 個特徵都有值、而且知道 horizon 天後結果的日子
    let rows: Vec<usize> = (0..n - horizon).filter(|&i| (0..FEATURES.len()).all(|j| value(j, i).is_some())).collect();
    if rows.len() < 200 {
        return Err(format!("可以訓練的日子只有 {} 天（至少要 200 天）", rows.len()));
    }
    let x: Vec<Vec<f64>> = (0..FEATURES.len()).map(|j| rows.iter().map(|&i| value(j, i).expect("已篩選")).collect()).collect();
    let (y_up, y_down) = labels(&rows);
    let (fit_up, fit_down) = (Fit::new(&x, &y_up), Fit::new(&x, &y_down));
    let (row, carried) = latest(inp)?;
    Ok(Today { fit_up, fit_down, row, carried, rows, x })
}

/// 用 `inp` 全部已知結果的日子訓練，算最後一天的三個機會。
pub fn next5(inp: &Inputs) -> Result<Next5, String> {
    next_n(inp, FIVE)
}

/// 和 [`next5`] 相同，但猜 `spec` 的天數和門檻。燈號、很少見的分位、2008 年的對照只有 5 天有；其他天數是空的。
pub fn next_n(inp: &Inputs, spec: Spec) -> Result<Next5, String> {
    let Today { fit_up, fit_down, row, carried, rows, x } = today(inp, spec)?;
    let last = inp.dates.len() - 1;
    let (up_raw, down_raw) = (fit_up.predict(&row), fit_down.predict(&row));
    let (up, flat, down) = split(up_raw, down_raw);
    let five = spec == FIVE;
    let big = five.then(|| {
        let fit = Fit::new(&x, &big_labels(inp, &rows));
        Big::new(fit.predict(&row), fit.base, up, down)
    });
    Ok(Next5 {
        as_of: inp.dates[last],
        horizon: spec.horizon,
        threshold: spec.threshold,
        up,
        flat,
        down,
        up_raw,
        down_raw,
        base_up: fit_up.base,
        base_flat: 1.0 - fit_up.base - fit_down.base,
        base_down: fit_down.base,
        big,
        // 其他天數沒有算過很少見的分位：設成 1，頁面就不會加註
        up_top: if five { UP_TOP } else { 1.0 },
        down_top: if five { DOWN_TOP } else { 1.0 },
        bear_2008: if five { BEAR_2008 } else { BearCheck::default() },
        train_rows: rows.len(),
        train_from: inp.dates[rows[0]],
        train_to: inp.dates[*rows.last().expect("至少 200 天")],
        carried,
        light: if five { market_light(up, down, fit_up.base, fit_down.base).to_string() } else { String::new() },
        history: Vec::new(),
        before: None,
        ahead: Vec::new(),
        ahead_dates: Vec::new(),
        ahead_later: Vec::new(),
        tally: None,
        look: None,
        size_seen: Vec::new(),
        two_week: None,
    })
}

/// 今天一個特徵對兩個機會的影響（說明「為什麼是這個燈號」用）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Driver {
    pub feature: String,
    /// 今天的值（缺值時是沿用的值）
    pub value: f64,
    /// 和訓練期間的平均差幾個標準差
    pub z: f64,
    /// 這個特徵如果是平常的水準（訓練期間的平均），漲超過 2%、跌超過 2% 的機會會少多少（模型原本的數字，負的是會變多）
    pub up_pts: f64,
    pub down_pts: f64,
}

/// 今天每個特徵的影響：把那一個特徵換成平常的水準，其他不變，兩個機會各差多少。
pub fn drivers(inp: &Inputs) -> Result<Vec<Driver>, String> {
    let t = today(inp, FIVE)?;
    let (up, down) = (t.fit_up.predict(&t.row), t.fit_down.predict(&t.row));
    Ok(FEATURES
        .iter()
        .enumerate()
        .map(|(j, f)| {
            let mut usual = t.row.clone();
            usual[j] = t.fit_up.mean[j]; // 兩個模型用同樣的資料訓練，平均和標準差相同
            Driver {
                feature: (*f).to_string(),
                value: t.row[j],
                z: (t.row[j] - t.fit_up.mean[j]) / t.fit_up.sd[j],
                up_pts: up - t.fit_up.predict(&usual),
                down_pts: down - t.fit_down.predict(&usual),
            }
        })
        .collect())
}

/// 最後 `days` 個交易日每一天的燈號（由舊到新）：每一天只用那天和以前的資料，照 [`next5`] 重新訓練（和每晚的算法相同；
/// 頁面標「重算」）。算不出來的日子（例如資料太少）略過。每一天互不相干，分給幾個執行緒一起算，結果和一天一天算的一樣。
pub fn history(inp: &Inputs, days: usize) -> Vec<LightDay> {
    let n = inp.dates.len();
    let one = |i: usize| {
        let r = next5(&inp.until(i)).ok()?;
        let ret = inp.close.get(i + HORIZON).map(|c| c / inp.close[i] - 1.0);
        Some(LightDay {
            date: r.as_of,
            up: r.up,
            down: r.down,
            base_up: r.base_up,
            base_down: r.base_down,
            light: r.light,
            ret,
            close: Some(inp.close[i]),
            moved: i.checked_sub(1).map(|p| inp.close[i] / inp.close[p] - 1.0),
            logged: false,
            big: r.big,
            big_logged: false,
            swung: ret.map(|_| swings(&inp.close[i..=i + HORIZON])),
        })
    };
    let at: Vec<usize> = (n.saturating_sub(days)..n).collect();
    let threads = std::thread::available_parallelism().map_or(1, usize::from).min(8);
    let one = &one;
    std::thread::scope(|s| {
        let jobs: Vec<_> = at.chunks(at.len().div_ceil(threads).max(1)).map(|part| s.spawn(move || part.iter().filter_map(|&i| one(i)).collect::<Vec<_>>())).collect();
        jobs.into_iter().flat_map(|j| j.join().expect("重算過去的燈號")).collect()
    })
}

/// 逐年重新訓練的樣本外機率（和 `ml/turning_points.py` 的 `walk_forward(horizon = 5)` 相同）：
/// `first_year` 起每年只用年初以前、而且年初時已經知道 5 天後結果的日子訓練（至少 200 天），預測那一年 15 個特徵都有值的日子。
/// 回傳每天的 (P(漲), P(跌))；沒有模型的日子是 None。
pub fn walk_forward(inp: &Inputs, first_year: i32) -> Vec<Option<(f64, f64)>> {
    walk_forward_spec(inp, first_year, FIVE).into_iter().map(|w| w.map(|w| (w.up, w.down))).collect()
}

/// [`walk_forward_spec`] 一天的結果：兩個機會，和那一年訓練期間的平常比例。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WalkDay {
    pub up: f64,
    pub down: f64,
    pub base_up: f64,
    pub base_down: f64,
}

/// 和 [`walk_forward`] 相同，但猜 `spec` 的天數和門檻；每年只用年初時已經知道 `spec.horizon` 天後結果的日子訓練。
pub fn walk_forward_spec(inp: &Inputs, first_year: i32, spec: Spec) -> Vec<Option<WalkDay>> {
    walk_forward_with(inp, first_year, spec.horizon, |rows| labels(inp, rows, spec))
}

/// [`walk_forward_spec`] 的骨架；`labels` 給訓練日子的答案（漲、跌各一串 0／1），答案最多用到之後 `horizon` 天。
pub(crate) fn walk_forward_with(inp: &Inputs, first_year: i32, horizon: usize, labels: impl Fn(&[usize]) -> (Vec<f64>, Vec<f64>)) -> Vec<Option<WalkDay>> {
    let n = inp.dates.len();
    let mut out = vec![None; n];
    let Some(last_year) = inp.dates.last().map(|d| d.year()) else { return out };
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    let full = |i: usize| (0..FEATURES.len()).all(|j| value(j, i).is_some());
    let row = |i: usize| -> Vec<f64> { (0..FEATURES.len()).map(|j| value(j, i).expect("已篩選")).collect() };
    for year in first_year..=last_year {
        let cut = NaiveDate::from_ymd_opt(year, 1, 1).expect("年初");
        let k = inp.dates.partition_point(|d| *d < cut);
        if k <= horizon {
            continue;
        }
        let rows: Vec<usize> = (0..k - horizon).filter(|&i| full(i)).collect();
        let test: Vec<usize> = (k..n).take_while(|&i| inp.dates[i].year() == year).filter(|&i| full(i)).collect();
        if rows.len() < 200 || test.is_empty() {
            continue;
        }
        let x: Vec<Vec<f64>> = (0..FEATURES.len()).map(|j| rows.iter().map(|&i| value(j, i).expect("已篩選")).collect()).collect();
        let (y_up, y_down) = labels(&rows);
        let (fit_up, fit_down) = (Fit::new(&x, &y_up), Fit::new(&x, &y_down));
        for i in test {
            let r = row(i);
            out[i] = Some(WalkDay { up: fit_up.predict(&r), down: fit_down.predict(&r), base_up: fit_up.base, base_down: fit_down.base });
        }
    }
    out
}

/// [`fit_predict`] 的結果。
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// 訓練期間漲超過 2%、跌超過 2% 的平常比例
    pub base_up: f64,
    pub base_down: f64,
    /// 實際用來訓練的天數
    pub train_rows: usize,
    /// `test` 每一天的 (P(漲), P(跌))（模型原本的數字，還沒 [`split`]）；15 個特徵不齊的日子是 None
    pub chances: Vec<Option<(f64, f64)>>,
}

/// 研究用：只用 `train` 裡的日子訓練（15 個特徵都有值、而且有 5 天後結果的才算），算 `test` 每一天的機會。
/// 例如拿掉某一段期間再訓練（docs/preregistration/crisis_check_5d.md）。模型和 [`next5`] 相同。
pub fn fit_predict(inp: &Inputs, train: &[usize], test: &[usize]) -> Result<Fitted, String> {
    let n = inp.dates.len();
    let value = |j: usize, i: usize| inp.features[j][i].filter(|v| v.is_finite());
    let full = |i: usize| i < n && (0..FEATURES.len()).all(|j| value(j, i).is_some());
    let row = |i: usize| -> Vec<f64> { (0..FEATURES.len()).map(|j| value(j, i).expect("已篩選")).collect() };
    let rows: Vec<usize> = train.iter().copied().filter(|&i| i + HORIZON < n && full(i)).collect();
    if rows.len() < 200 {
        return Err(format!("可以訓練的日子只有 {} 天（至少要 200 天）", rows.len()));
    }
    let x: Vec<Vec<f64>> = (0..FEATURES.len()).map(|j| rows.iter().map(|&i| value(j, i).expect("已篩選")).collect()).collect();
    let (y_up, y_down) = labels(inp, &rows, FIVE);
    let (fit_up, fit_down) = (Fit::new(&x, &y_up), Fit::new(&x, &y_down));
    let chances = test.iter().map(|&i| full(i).then(|| (fit_up.predict(&row(i)), fit_down.predict(&row(i))))).collect();
    Ok(Fitted { base_up: fit_up.base, base_down: fit_down.base, train_rows: rows.len(), chances })
}

/// 訓練日子的標籤：`spec.horizon` 個交易日後漲 ≥ 門檻、跌 ≤ −門檻（0／1）。
fn labels(inp: &Inputs, rows: &[usize], spec: Spec) -> (Vec<f64>, Vec<f64>) {
    let ret: Vec<f64> = rows.iter().map(|&i| inp.close[i + spec.horizon] / inp.close[i] - 1.0).collect();
    (
        ret.iter().map(|r| f64::from(u8::from(*r >= spec.threshold))).collect(),
        ret.iter().map(|r| f64::from(u8::from(*r <= -spec.threshold))).collect(),
    )
}

/// 每個訓練日子之後 5 個交易日有沒有大動（[`big_move`]）。
fn big_labels(inp: &Inputs, rows: &[usize]) -> Vec<f64> {
    rows.iter().map(|&i| f64::from(u8::from(big_move(&inp.close[i..=i + HORIZON])))).collect()
}

/// 逐年重新訓練的樣本外「會不會大動」（檢驗用；[`walk_forward`] 同樣的日子）。
pub fn walk_forward_big(inp: &Inputs, first_year: i32) -> Vec<Option<Big>> {
    let sides = walk_forward(inp, first_year);
    let big = walk_forward_with(inp, first_year, HORIZON, |rows| (big_labels(inp, rows), vec![0.0; rows.len()]));
    big.into_iter()
        .zip(sides)
        .map(|(b, s)| {
            let ((up, _, down), b) = (split(s?.0, s?.1), b?);
            Some(Big::new(b.up, b.base_up, up, down))
        })
        .collect()
}

/// 兩個模型的數字 → (漲, 盤整, 跌)：加起來超過 1 時等比例縮到 1，盤整為 0。
pub fn split(up: f64, down: f64) -> (f64, f64, f64) {
    let total = up + down;
    if total > 1.0 { (up / total, 0.0, down / total) } else { (up, 1.0 - total, down) }
}

/// 預測對帳的種類名稱（`prediction_log.kind`）；結果由 [`outcome`] 判斷，和模型的標籤相同。
pub const KIND_UP: &str = "大盤 5 日漲 ≥ 2%";
pub const KIND_DOWN: &str = "大盤 5 日跌 ≤ −2%";
/// 會不會大動（[`big_move`]），2026-12-24 起；答案要看中間每天的收盤，不能用 [`outcome`]
pub const KIND_BIG: &str = "大盤 5 日大動";

/// 預測日收盤 `from`、5 個交易日後收盤 `to`：事件有沒有發生。不是這兩種時回傳 None。
pub fn outcome(kind: &str, from: f64, to: f64) -> Option<bool> {
    let r = to / from - 1.0;
    match kind {
        KIND_UP => Some(r >= THRESHOLD),
        KIND_DOWN => Some(r <= -THRESHOLD),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn day(i: usize) -> NaiveDate {
        NaiveDate::from_ymd_opt(2010, 1, 1).unwrap() + chrono::Days::new(i as u64)
    }

    /// 人造資料：第一個特徵高的日子之後容易大漲、低的日子容易大跌，其餘特徵是雜訊。
    fn sample(n: usize) -> Inputs {
        let mut close = vec![100.0];
        let mut f0 = Vec::with_capacity(n);
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f64) / f64::from(1u32 << 31) - 0.5
        };
        for i in 0..n {
            let signal = ((i / 7) % 3) as f64 - 1.0; // −1、0、+1 輪流，每段 7 天
            f0.push(Some(signal + 0.3 * rnd()));
            if i + 1 < n {
                let prev: f64 = *close.last().unwrap();
                close.push(prev * (1.0 + 0.006 * signal + 0.01 * rnd()));
            }
        }
        let mut features = vec![f0];
        for _ in 1..FEATURES.len() {
            features.push((0..n).map(|_| Some(rnd())).collect());
        }
        Inputs { dates: (0..n).map(day).collect(), close, features }
    }

    #[test]
    fn probabilities_add_up_and_follow_the_signal() {
        let mut inp = sample(600);
        let r = next5(&inp).unwrap();
        assert!((r.up + r.flat + r.down - 1.0).abs() < 1e-12);
        assert_eq!(r.train_rows, 600 - HORIZON);
        assert_eq!(r.as_of, day(599));
        assert!(r.carried.is_empty());
        // 2008 年那段的檢查結果跟著寫進檔案（crisis_check_5d.md：179 天，漲超過 2% 40.8%、跌超過 2% 30.7%）
        assert_eq!(r.bear_2008, BEAR_2008);
        let share = |k: usize| k as f64 / BEAR_2008.days as f64 * 100.0;
        assert_eq!(format!("{:.1} {:.1}", share(BEAR_2008.up_days), share(BEAR_2008.down_days)), "40.8 30.7");
        // 最後一天的訊號改成很高 → 漲的機會應該比跌高
        inp.features[0][599] = Some(1.2);
        let hi = next5(&inp).unwrap();
        inp.features[0][599] = Some(-1.2);
        let lo = next5(&inp).unwrap();
        assert!(hi.up > hi.down && lo.down > lo.up, "{hi:?} {lo:?}");
        assert!(hi.up > r.base_up);
    }

    /// 使用者 2026-12-24：「12/17~12/23有漲3%與跌3%應視為有大動」（每天 +3.80%、+0.44%、+2.82%、−2.16%、−3.61%）
    #[test]
    fn up_then_back_down_is_a_big_move() {
        let walk = |moves: &[f64]| moves.iter().fold(vec![100.0], |mut v, m| {
            v.push(v.last().unwrap() * (1.0 + m / 100.0));
            v
        });
        let week = walk(&[3.80, 0.44, 2.82, -2.16, -3.61]);
        assert!((week[5] / week[0] - 1.0).abs() < THRESHOLD, "合計只有 {:.3}", week[5] / week[0] - 1.0);
        let (up, down) = swings(&week);
        assert!((up - 0.0720).abs() < 5e-4 && (down - 0.0569).abs() < 5e-4, "{up} {down}");
        assert!(big_move(&week));
        assert!(big_move(&walk(&[0.1, 0.0, 3.0, -1.0, -1.5])), "一天漲 3%");
        assert!(big_move(&walk(&[0.5, 0.5, 0.5, 0.5, 0.1])), "合計 2% 以上");
        assert!(!big_move(&walk(&[1.0, -1.0, 1.0, -1.0, 1.0])));
        assert!(!big_move(&walk(&[1.0, 0.9, -1.0, -1.0, 0.0])), "中間只漲過 1.9%");
        // 先跌再漲：漲的那一段是從最低點算起，不是從第一天
        assert!((swings(&[100.0, 97.0, 99.0]).0 - 2.0 / 97.0).abs() < 1e-12);
        assert_eq!(swings(&[]), (0.0, 0.0));
    }

    /// 會不會大動的機會不會比兩邊加起來小；過去每一天配上後來中間的漲跌，還沒滿 5 天的沒有
    #[test]
    fn big_moves_include_both_sides() {
        let inp = sample(600);
        let r = next5(&inp).unwrap();
        let big = r.big.unwrap();
        assert!(big.p >= r.up + r.down - 1e-12 && big.p <= 1.0 && big.base >= r.base_up + r.base_down, "{big:?} {r:?}");
        assert!(next_n(&inp, TEN).unwrap().big.is_none(), "只有 5 天的有");
        let days = history(&inp, 20);
        assert_eq!(days.iter().filter(|d| d.swung.is_some()).count(), 15);
        assert!(days[15..].iter().all(|d| d.moved_big().is_none() && d.big.is_some()));
        let i = 600 - 20;
        assert_eq!(days[0].swung, Some(swings(&inp.close[i..=i + 5])));
        assert_eq!(days[0].moved_big(), Some(big_move(&inp.close[i..=i + 5])));
        // 樣本外：改掉後來的收盤，以前說的不變
        let wf = walk_forward_big(&sample(900), 2011);
        let mut other = sample(900);
        other.close[800..].iter_mut().for_each(|c| *c *= 1.5);
        let again = walk_forward_big(&other, 2011);
        assert!(wf[366..700].iter().any(Option::is_some));
        assert_eq!(wf[..700], again[..700]);
    }

    #[test]
    fn missing_today_uses_the_latest_value() {
        let mut inp = sample(400);
        let before = next5(&inp).unwrap();
        let v = inp.features[3][399];
        inp.features[3][399] = None;
        inp.features[3][398] = v;
        let after = next5(&inp).unwrap();
        assert_eq!(after.carried, vec![FEATURES[3].to_string()]);
        // 訓練的日子不變（最後 5 天本來就不能訓練），今天的值也一樣 → 數字相同
        assert_eq!(after.up, before.up);
        assert_eq!(after.train_rows, before.train_rows);
    }

    #[test]
    fn rows_without_all_features_are_not_trained() {
        let mut inp = sample(400);
        inp.features[5][10] = None;
        inp.features[6][20] = Some(f64::NAN);
        assert_eq!(next5(&inp).unwrap().train_rows, 400 - HORIZON - 2);
    }

    #[test]
    fn walk_forward_only_uses_the_past() {
        let inp = sample(900); // 2010-01-01 起每天一列，約 2.5 年
        let wf = walk_forward(&inp, 2011);
        let first = wf.iter().position(Option::is_some).unwrap();
        // 2011 年的模型只用 2010 年、而且年初時已知道結果的日子：至少 200 天 → 從 2011-01-01 開始有數字
        assert_eq!(inp.dates[first], NaiveDate::from_ymd_opt(2011, 1, 1).unwrap());
        assert!(wf[..first].iter().all(Option::is_none));
        // 改掉 2012 年以後的資料，不會影響 2011 年的數字
        let mut later = sample(900);
        let cut = later.dates.partition_point(|d| d.year() < 2012);
        for c in later.features.iter_mut() {
            for v in c.iter_mut().skip(cut) {
                *v = Some(0.0);
            }
        }
        let wf2 = walk_forward(&later, 2011);
        assert_eq!(wf[..cut], wf2[..cut]);
        let (u, d) = wf[first].unwrap();
        assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&d));
    }

    #[test]
    fn light_levels_follow_the_preregistered_cuts() {
        // docs/preregistration/future_lights.md：剛好在分界上，正的算比較紅、負的算比較綠
        let cases = [
            (0.40, "深紅"), (0.25, "深紅"), (0.2499, "紅"), (0.15, "紅"), (0.149, "淺紅"), (0.05, "淺紅"), (0.0499, "灰"),
            (0.0, "灰"), (-0.0499, "灰"), (-0.05, "淺綠"), (-0.1499, "淺綠"), (-0.15, "綠"), (-0.2499, "綠"), (-0.25, "深綠"),
            (-0.9, "深綠"),
        ];
        for (e, name) in cases {
            assert_eq!(LIGHTS[light_level(e)], name, "e = {e}");
        }
        // 2026-12-07：漲 59.2%（平常 22.0%）、跌 19.3%（平常 15.9%）→ e = +0.34，深紅
        assert!((market_edge(0.592, 0.193, 0.220, 0.159) - 0.338).abs() < 1e-9);
        assert_eq!(market_light(0.592, 0.193, 0.220, 0.159), "深紅");
        // 跌的機會多出很多 → 綠色系
        assert_eq!(market_light(0.20, 0.40, 0.22, 0.16), "深綠");
    }

    #[test]
    fn history_refits_each_day_with_only_its_past() {
        let inp = sample(400);
        let h = history(&inp, 5);
        assert_eq!(h.len(), 5);
        assert_eq!(h.iter().map(|d| d.date).collect::<Vec<_>>(), (395..400).map(day).collect::<Vec<_>>());
        // 最後一天就是今天的結果；燈號照兩個機會和平常的比例換算
        let today = next5(&inp).unwrap();
        let last = h.last().unwrap();
        assert_eq!((last.up, last.down, last.light.as_str()), (today.up, today.down, today.light.as_str()));
        for (k, d) in h.iter().enumerate() {
            assert_eq!(d.light, market_light(d.up, d.down, d.base_up, d.base_down));
            // 那天自己的收盤和漲跌，不是 5 天後的
            assert_eq!((d.close, d.moved), (Some(inp.close[395 + k]), Some(inp.close[395 + k] / inp.close[394 + k] - 1.0)));
        }
        // 前一天的數字和只給到前一天的資料算的一樣（沒有用到之後的資料）
        let mut part = sample(400);
        part.dates.truncate(399);
        part.close.truncate(399);
        for c in part.features.iter_mut() {
            c.truncate(399);
        }
        assert_eq!(h[3].up, next5(&part).unwrap().up);
    }

    #[test]
    fn ten_day_spec_uses_its_own_horizon_threshold_and_base() {
        let inp = sample(600);
        let t = next_n(&inp, TEN).unwrap();
        assert_eq!((t.horizon, t.threshold), (10, 0.03));
        assert_eq!(t.train_rows, 600 - 10);
        // 燈號、很少見的分位、2008 年的對照只有 5 天有
        assert!(t.light.is_empty() && t.up_top == 1.0 && t.bear_2008 == BearCheck::default());
        // 平常的比例和模型訓練用的相同
        let b = base_rates(&inp, TEN).unwrap();
        assert_eq!((b.horizon, b.days), (10, 590));
        assert!((b.up - t.base_up).abs() < 1e-12 && (b.down - t.base_down).abs() < 1e-12);
        // 5 天的結果不受影響
        let five = next5(&inp).unwrap();
        assert_eq!((five.horizon, five.threshold, five.train_rows), (HORIZON, THRESHOLD, 600 - HORIZON));
        assert!(!five.light.is_empty());
        // 逐年訓練：10 天的版本每天都有平常比例，且和 5 天的機率不同
        let wf = walk_forward_spec(&inp, 2001, TEN);
        assert!(wf.iter().flatten().all(|w| (0.0..=1.0).contains(&w.base_up) && (0.0..=1.0).contains(&w.base_down)));
        assert_eq!(walk_forward(&inp, 2001), walk_forward_spec(&inp, 2001, FIVE).into_iter().map(|w| w.map(|w| (w.up, w.down))).collect::<Vec<_>>());
    }

    #[test]
    fn fit_predict_matches_next5_and_ignores_left_out_days() {
        // 全部已知結果的日子訓練、算最後一天 → 和 next5 相同
        let inp = sample(600);
        let all: Vec<usize> = (0..600).collect();
        let f = fit_predict(&inp, &all, &[599]).unwrap();
        let r = next5(&inp).unwrap();
        assert_eq!(f.chances, vec![Some((r.up_raw, r.down_raw))]);
        assert_eq!((f.base_up, f.base_down, f.train_rows), (r.base_up, r.base_down, r.train_rows));
        // 拿掉的日子，特徵怎麼改都不影響結果
        let train: Vec<usize> = (0..300).chain(400..600).collect();
        let a = fit_predict(&inp, &train, &[599]).unwrap();
        let mut changed = sample(600);
        for c in changed.features.iter_mut() {
            for v in &mut c[300..400] {
                *v = Some(9.0);
            }
        }
        assert_eq!(a, fit_predict(&changed, &train, &[599]).unwrap());
        assert_eq!(a.train_rows, 300 + 200 - HORIZON);
        // 特徵不齊的日子沒有數字；訓練的日子太少是錯誤
        let mut gap = sample(600);
        gap.features[2][10] = None;
        assert_eq!(fit_predict(&gap, &all, &[10, 11]).unwrap().chances[0], None);
        assert!(fit_predict(&inp, &all[..150], &[599]).is_err());
    }

    #[test]
    fn split_scales_down_when_the_two_add_past_one() {
        assert_eq!(split(0.25, 0.15), (0.25, 1.0 - 0.4, 0.15));
        let (u, f, d) = split(0.75, 0.5);
        assert!((u - 0.6).abs() < 1e-12 && f == 0.0 && (d - 0.4).abs() < 1e-12);
    }

    #[test]
    fn outcome_matches_the_label() {
        assert_eq!(outcome(KIND_UP, 100.0, 102.0), Some(true));
        assert_eq!(outcome(KIND_UP, 100.0, 101.9), Some(false));
        assert_eq!(outcome(KIND_DOWN, 100.0, 98.0), Some(true));
        assert_eq!(outcome(KIND_DOWN, 100.0, 98.1), Some(false));
        assert_eq!(outcome("大盤 10 日上漲", 100.0, 110.0), None);
    }

    #[test]
    fn too_little_data_is_an_error() {
        assert!(next5(&sample(100)).is_err());
    }
}

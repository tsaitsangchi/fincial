//! 風險模型推論：讀取 Python 訓練後存在 `risk_models` 的係數，計算每日風險預測。
//!
//! 規格見 `ml/risk_train.py`。每一項：缺值補 impute → 下限 clip_min → log
//! （transform = log）→ 標準化 (x − mean) / scale → 乘 coef。
//! `linear_log`：exp(b + Σ)；`logistic`：1 / (1 + exp(−(b + Σ)))。

use std::collections::HashMap;

use fincial_core::RiskModelRow;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Term {
    pub feature: String,
    pub coef: f64,
    pub impute: f64,
    pub transform: String,
    pub clip_min: Option<f64>,
    pub mean: Option<f64>,
    pub scale: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ModelSpec {
    pub kind: String,
    pub intercept: f64,
    pub terms: Vec<Term>,
    #[serde(default)]
    pub extra: HashMap<String, f64>,
}

impl ModelSpec {
    /// `value(特徵名稱)` 回傳當天的值；缺值或非有限值時改用訓練期的補值。
    pub fn predict(&self, value: impl Fn(&str) -> Option<f64>) -> Result<f64, String> {
        let mut z = self.intercept;
        for t in &self.terms {
            let mut x = value(&t.feature).filter(|v| v.is_finite()).unwrap_or(t.impute);
            if let Some(m) = t.clip_min {
                x = x.max(m);
            }
            match t.transform.as_str() {
                "log" => {
                    if x <= 0.0 {
                        return Err(format!("{} 取 log 前必須為正：{x}", t.feature));
                    }
                    x = x.ln();
                }
                "raw" => {}
                other => return Err(format!("未知的轉換 {other}")),
            }
            if let (Some(mean), Some(scale)) = (t.mean, t.scale) {
                x = (x - mean) / scale;
            }
            z += t.coef * x;
        }
        match self.kind.as_str() {
            "linear_log" => Ok(z.exp()),
            "logistic" => Ok(1.0 / (1.0 + (-z).exp())),
            other => Err(format!("未知的模型種類 {other}")),
        }
    }

    pub fn features(&self) -> impl Iterator<Item = &str> {
        self.terms.iter().map(|t| t.feature.as_str())
    }
}

/// 一個版本的全部風險模型。
#[derive(Debug, Clone)]
pub struct RiskModels {
    pub version: String,
    pub trained_through: chrono::NaiveDate,
    pub market_vol: ModelSpec,
    pub market_p_down: ModelSpec,
    pub market_p_up: ModelSpec,
    pub stock_vol: ModelSpec,
    pub stock_extreme: ModelSpec,
}

impl RiskModels {
    pub fn from_rows(rows: &[RiskModelRow]) -> Result<Self, String> {
        let first = rows.first().ok_or("沒有風險模型，請先執行：fincial train")?;
        let get = |name: &str| -> Result<ModelSpec, String> {
            let row = rows.iter().find(|r| r.name == name).ok_or_else(|| format!("缺少模型 {name}"))?;
            serde_json::from_str(&row.spec).map_err(|e| format!("模型 {name} 格式錯誤：{e}"))
        };
        Ok(Self {
            version: first.model_version.clone(),
            trained_through: rows.iter().map(|r| r.trained_through).min().expect("非空"),
            market_vol: get("market_vol")?,
            market_p_down: get("market_p_down")?,
            market_p_up: get("market_p_up")?,
            stock_vol: get("stock_vol")?,
            stock_extreme: get("stock_extreme")?,
        })
    }
}

/// 大盤風險狀態。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum RiskState {
    Normal,
    Elevated,
    Extreme,
}

impl RiskState {
    pub fn label(self) -> &'static str {
        match self {
            RiskState::Normal => "正常",
            RiskState::Elevated => "偏高",
            RiskState::Extreme => "極端",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MarketRisk {
    pub pred_vol: f64,
    pub past_vol: Option<f64>,
    pub p_down: f64,
    pub p_up: f64,
    /// 維持目標波動所需的持股比例（風險控制用）
    pub exposure: f64,
    pub state: RiskState,
}

impl MarketRisk {
    /// 之後 20 天的波動換成 `vol`（照選擇權價格修正過的），維持目標波動要放多少股票跟著重算
    pub fn with_vol(self, m: &RiskModels, vol: f64) -> Self {
        let extra = |key: &str| m.market_vol.extra.get(key).copied();
        let exposure = extra("target_vol").zip(extra("max_exposure")).map_or(self.exposure, |(target, cap)| (target / vol).min(cap));
        Self { pred_vol: vol, exposure, ..self }
    }
}

/// 依大盤特徵計算風險；`features` 為當天的大盤特徵值。
pub fn market_risk(m: &RiskModels, features: &HashMap<String, f64>) -> Result<MarketRisk, String> {
    let value = |name: &str| features.get(name).copied();
    let pred_vol = m.market_vol.predict(value)?;
    let p_down = m.market_p_down.predict(value)?;
    let p_up = m.market_p_up.predict(value)?;
    let extra = |spec: &ModelSpec, key: &str| spec.extra.get(key).copied().ok_or_else(|| format!("模型缺少參數 {key}"));
    let target = extra(&m.market_vol, "target_vol")?;
    let cap = extra(&m.market_vol, "max_exposure")?;
    let (q70, q90) = (extra(&m.market_p_down, "state_q70")?, extra(&m.market_p_down, "state_q90")?);
    let state = if p_down > q90 {
        RiskState::Extreme
    } else if p_down > q70 {
        RiskState::Elevated
    } else {
        RiskState::Normal
    };
    Ok(MarketRisk { pred_vol, past_vol: value("twii_vol_20"), p_down, p_up, exposure: (target / pred_vol).min(cap), state })
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StockRisk {
    pub stock_id: String,
    pub industry: String,
    pub pred_vol: f64,
    pub p_extreme: f64,
    pub vol_60: Option<f64>,
}

/// 依個股面板某一天的資料計算每檔的風險。`columns` 為面板欄位名稱。
pub fn stock_risk(m: &RiskModels, columns: &[String], rows: &[fincial_core::StockPanelRow]) -> Result<Vec<StockRisk>, String> {
    let index: HashMap<&str, usize> = columns.iter().enumerate().map(|(i, c)| (c.as_str(), i)).collect();
    for f in m.stock_vol.features().chain(m.stock_extreme.features()) {
        if !index.contains_key(f) {
            return Err(format!("個股面板缺少特徵 {f}"));
        }
    }
    rows.iter()
        .map(|r| {
            let value = |name: &str| index.get(name).and_then(|&i| r.values[i]);
            Ok(StockRisk {
                stock_id: r.stock_id.clone(),
                industry: r.industry.clone(),
                pred_vol: m.stock_vol.predict(value)?,
                p_extreme: m.stock_extreme.predict(value)?,
                vol_60: value("vol_60"),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spec(kind: &str) -> ModelSpec {
        serde_json::from_str(&format!(
            r#"{{"kind": "{kind}", "intercept": 0.5, "terms": [
                {{"feature": "a", "coef": 2.0, "impute": 1.0, "transform": "log", "clip_min": 0.0001, "mean": null, "scale": null}},
                {{"feature": "b", "coef": -1.0, "impute": 3.0, "transform": "raw", "clip_min": null, "mean": 1.0, "scale": 2.0}}],
                "extra": {{"k": 1.5}}}}"#
        ))
        .unwrap()
    }

    #[test]
    fn linear_log_and_logistic_match_hand_calculation() {
        let vals = HashMap::from([("a", 4.0), ("b", 5.0)]);
        let z = 0.5 + 2.0 * 4f64.ln() - (5.0 - 1.0) / 2.0;
        let got = spec("linear_log").predict(|k| vals.get(k).copied()).unwrap();
        assert!((got - z.exp()).abs() < 1e-12);
        let got = spec("logistic").predict(|k| vals.get(k).copied()).unwrap();
        assert!((got - 1.0 / (1.0 + (-z).exp())).abs() < 1e-12);
        assert_eq!(spec("logistic").extra["k"], 1.5);
    }

    #[test]
    fn missing_values_use_impute_and_clip() {
        // a 缺值 → 補 1.0（log = 0）；b 為 NaN → 補 3.0 → (3 − 1)/2 = 1
        let z: f64 = 0.5 + 0.0 - 1.0;
        let got = spec("linear_log").predict(|k| if k == "b" { Some(f64::NAN) } else { None }).unwrap();
        assert!((got - z.exp()).abs() < 1e-12);
        // a = 0 → 下限 1e-4 後才取 log
        let got = spec("linear_log").predict(|k| (k == "a").then_some(0.0)).unwrap();
        let z = 0.5 + 2.0 * 1e-4f64.ln() - 1.0;
        assert!((got - z.exp()).abs() < 1e-9);
    }

    #[test]
    fn rejects_unknown_kind() {
        let mut s = spec("linear_log");
        s.kind = "tree".into();
        assert!(s.predict(|_| None).is_err());
    }
}

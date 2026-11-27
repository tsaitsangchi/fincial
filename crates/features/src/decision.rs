//! 決策模型：不預測方向，只用已驗證的風險預測決定「每檔多少、整體風險多大」。
//!
//! 驗證見 `ml/decision_backtest.py`（2015–2022）：
//! - 波動加權（w ∝ 1/預測波動，設單檔上限）比等權重的波動與最大回落都小：通過。
//! - 組合波動預測可用但不夠精準（實際 / 預測的中位數 1.09，25–75% 為 0.87–1.32），
//!   每月調整無法把實際波動鎖定在目標 ±25%：未通過。因此只提供「預估範圍」。

/// 預測波動達到這個水準視為高風險股，單檔上限減半，也不建議放空。
pub const HIGH_RISK_VOL: f64 = 0.80;
/// 單檔權重的絕對上限。
pub const MAX_SINGLE: f64 = 0.15;
/// 回測中「實際 / 預測」組合波動的中位數與 25%、75% 分位（2015–2022）。
pub const VOL_RATIO_MEDIAN: f64 = 1.09;
pub const VOL_RATIO_Q25: f64 = 0.87;
pub const VOL_RATIO_Q75: f64 = 1.32;

/// 單檔上限：min(15%, 2/N)，高風險股減半。
pub fn cap_for(vol: f64, n: usize) -> f64 {
    let base = MAX_SINGLE.min(2.0 / n as f64);
    if vol >= HIGH_RISK_VOL { base / 2.0 } else { base }
}

/// 依預測波動的倒數分配權重，超過上限的部分按比例分給其他股票。
pub fn inverse_vol_weights(vols: &[f64]) -> Vec<f64> {
    let n = vols.len();
    if n == 0 {
        return Vec::new();
    }
    let caps: Vec<f64> = vols.iter().map(|v| cap_for(*v, n)).collect();
    let inv: Vec<f64> = vols.iter().map(|v| 1.0 / v.max(1e-6)).collect();
    let total: f64 = inv.iter().sum();
    let mut w: Vec<f64> = inv.iter().map(|x| x / total).collect();
    // 檔數太少時上限加總不到 100%，無法同時滿足：直接依波動倒數分配
    if !caps_feasible(&caps) {
        return w;
    }
    for _ in 0..50 {
        let over: Vec<bool> = w.iter().zip(&caps).map(|(w, c)| w > c).collect();
        if !over.iter().any(|o| *o) {
            break;
        }
        let excess: f64 = w.iter().zip(&caps).zip(&over).filter(|(_, o)| **o).map(|((w, c), _)| w - c).sum();
        for i in 0..n {
            if over[i] {
                w[i] = caps[i];
            }
        }
        let free: f64 = (0..n).filter(|&i| !over[i] && w[i] < caps[i]).map(|i| w[i]).sum();
        if free <= 0.0 {
            break; // 所有股票都到上限：剩餘部分保留為現金
        }
        for i in 0..n {
            if !over[i] && w[i] < caps[i] {
                w[i] += excess * w[i] / free;
            }
        }
    }
    let sum: f64 = w.iter().sum();
    w.iter().map(|x| x / sum.max(1e-12)).collect()
}

/// 各檔上限加總至少 100% 才能同時滿足。
pub fn caps_feasible(caps: &[f64]) -> bool {
    caps.iter().sum::<f64>() >= 1.0 - 1e-12
}

/// 某組預測波動下，單檔上限是否能同時滿足。
pub fn caps_apply(vols: &[f64]) -> bool {
    caps_feasible(&vols.iter().map(|v| cap_for(*v, vols.len())).collect::<Vec<_>>())
}

/// 單因子模型的組合波動：σ² = (Σ wβ)² σm² + Σ w² max(σi² − βi² σm², 0)。β 缺值時視為 1。
pub fn portfolio_vol(weights: &[f64], vols: &[f64], betas: &[Option<f64>], market_vol: f64) -> f64 {
    let mut beta_sum = 0.0;
    let mut idio = 0.0;
    for ((w, v), b) in weights.iter().zip(vols).zip(betas) {
        let b = b.unwrap_or(1.0);
        beta_sum += w * b;
        idio += w * w * (v * v - b * b * market_vol * market_vol).max(0.0);
    }
    (beta_sum * beta_sum * market_vol * market_vol + idio).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_vol_without_caps() {
        // 20 檔：上限 min(15%, 10%) = 10%；波動 0.2 與 0.4 → 權重比 2:1
        let vols: Vec<f64> = (0..20).map(|i| if i < 10 { 0.2 } else { 0.4 }).collect();
        let w = inverse_vol_weights(&vols);
        assert!((w[0] / w[19] - 2.0).abs() < 1e-12);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    }

    #[test]
    fn caps_and_high_risk_halving() {
        // 4 檔：上限 15% × 3 + 7.5% < 100%，無法滿足 → 純波動倒數分配（比例 9:3:3:1）
        let w = inverse_vol_weights(&[0.1, 0.3, 0.3, 0.9]);
        assert!((w.iter().sum::<f64>() - 1.0).abs() < 1e-12);
        assert!((w[0] / w[3] - 9.0).abs() < 1e-9 && (w[1] / w[3] - 3.0).abs() < 1e-9);
        assert!(!caps_apply(&[0.1, 0.3, 0.3, 0.9]));
        assert_eq!(cap_for(0.9, 4), 0.075);
        assert_eq!(cap_for(0.3, 30), 2.0 / 30.0);
        // 10 檔：一檔極低波動會被壓到上限 15%，多出來的分給其他人
        let mut vols = vec![0.4; 10];
        vols[0] = 0.05;
        let w = inverse_vol_weights(&vols);
        assert!((w[0] - 0.15).abs() < 1e-9, "{}", w[0]);
        assert!((w[1] - 0.85 / 9.0).abs() < 1e-9);
    }

    #[test]
    fn portfolio_vol_formula() {
        // 兩檔各半、β = 1、σm = 0.2、σi = 0.3 → 個別風險 0.3² − 0.2² = 0.05
        let v = portfolio_vol(&[0.5, 0.5], &[0.3, 0.3], &[Some(1.0), None], 0.2);
        let expected = (0.2f64.powi(2) + 2.0 * 0.25 * 0.05).sqrt();
        assert!((v - expected).abs() < 1e-12);
    }
}

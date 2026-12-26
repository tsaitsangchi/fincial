//! 換代（docs/preregistration/stock_think_live.md 的第 3 節）：看證據，不看日曆。
//!
//! 每多一季的新答案就推出一個挑戰者，出生時就固定不動，之後只用它出生以後才知道的答案打分數。

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

use super::formula::z_of;
use super::learn::Mind;

/// 每多幾個對過答案的考試日推出一個挑戰者
pub const EVERY: usize = 12;
/// 挑戰者、現任至少要有幾個新的考試日才比
pub const ENOUGH: usize = 24;
/// 幾個考試日算一組（一個不重疊的 20 天）
const GROUP: usize = 4;
/// 挑戰者比現任好：z 要多少；現任比只用核心 AI 還差：z 要多少
pub const BETTER: f64 = 1.64;
pub const WORSE: f64 = -1.28;
/// 現任做滿幾個考試日就交棒（約一年，考過的節奏）
pub const TERM: usize = 50;

/// 一代：5 組公式和係數，出生以後不再改
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Generation {
    pub number: u32,
    pub born: NaiveDate,
    /// 學到哪一個考試日的答案、一共幾個考試日、想過幾個公式
    pub through: NaiveDate,
    pub days: usize,
    pub tried: usize,
    /// 為什麼推出
    pub why: String,
    pub minds: Vec<Mind>,
    /// 哪一天開始當現任、哪一天退下來、為什麼
    #[serde(default)]
    pub from: Option<NaiveDate>,
    #[serde(default)]
    pub to: Option<NaiveDate>,
    #[serde(default)]
    pub ended: Option<String>,
}

impl Generation {
    /// 現任
    pub fn on_duty(&self) -> bool {
        self.from.is_some() && self.to.is_none()
    }

    /// 還沒當過現任、也還沒淘汰的挑戰者
    pub fn waiting(&self) -> bool {
        self.from.is_none() && self.to.is_none()
    }
}

/// 每 [`GROUP`] 個考試日平均一次（不滿一組的不算），換算成 z
pub fn strength(v: &[f64]) -> f64 {
    let groups: Vec<f64> = v.chunks_exact(GROUP).map(|c| c.iter().sum::<f64>() / GROUP as f64).collect();
    z_of(groups.iter().copied())
}

fn mean(v: &[f64]) -> f64 {
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 一個挑戰者：第幾代、它出生以後每個考試日比現任多多少
pub struct Rival {
    pub number: u32,
    pub gain: Vec<f64>,
}

/// 現任要不要交棒：交給第幾代、為什麼。`gain`：現任出生以後每個考試日比「只用核心 AI」多多少；`rivals` 由舊到新
pub fn hand_over(gain: &[f64], rivals: &[Rival]) -> Option<(u32, String)> {
    let newest = rivals.last()?.number;
    let best = rivals.iter().filter(|r| r.gain.len() >= ENOUGH).map(|r| (strength(&r.gain), r)).filter(|x| x.0 >= BETTER && mean(&x.1.gain) > 0.0).max_by(|a, b| a.0.total_cmp(&b.0));
    if let Some((z, r)) = best {
        return Some((r.number, format!("第 {} 代在 {} 個新的考試日裡比現任好（z {z:.2}，要 {BETTER}）", r.number, r.gain.len())));
    }
    if gain.len() >= ENOUGH && mean(gain) < 0.0 && strength(gain) <= WORSE {
        return Some((newest, format!("現任變差：{} 個新的考試日比只用核心 AI 還差（z {:.2}），換成用最新資料寫的第 {newest} 代", gain.len(), strength(gain))));
    }
    (gain.len() >= TERM).then(|| (newest, format!("現任做滿 {} 個考試日（約一年），交棒給用最新資料寫的第 {newest} 代", gain.len())))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rival(number: u32, n: usize, up: f64) -> Rival {
        Rival { number, gain: (0..n).map(|k| up + 0.002 * (k % 4) as f64 + 0.001 * (k / 4 % 3) as f64).collect() }
    }

    #[test]
    fn nothing_changes_without_evidence() {
        let ok: Vec<f64> = rival(0, 30, 0.01).gain;
        assert_eq!(hand_over(&ok, &[]), None, "沒有挑戰者");
        assert_eq!(hand_over(&ok, &[rival(2, 20, 0.05)]), None, "挑戰者的新答案還不夠多");
        assert_eq!(hand_over(&ok, &[rival(2, 30, -0.05)]), None, "挑戰者比較差");
        assert_eq!(hand_over(&[-0.05; 10], &[rival(2, 8, 0.0)]), None, "現任才 10 天，看不出來");
    }

    #[test]
    fn a_better_rival_a_bad_term_or_a_full_year_hands_over() {
        let ok: Vec<f64> = rival(0, 30, 0.01).gain;
        let (who, why) = hand_over(&ok, &[rival(2, 28, 0.03), rival(3, 24, 0.01), rival(4, 5, 0.0)]).unwrap();
        assert!(who == 2 || who == 3, "{who}");
        assert!(why.contains("比現任好"), "{why}");
        let bad: Vec<f64> = rival(0, 24, -0.03).gain;
        let (who, why) = hand_over(&bad, &[rival(2, 12, 0.0), rival(3, 1, 0.0)]).unwrap();
        assert!(who == 3 && why.contains("變差"), "{who} {why}");
        let (who, why) = hand_over(&rival(0, 50, 0.01).gain, &[rival(5, 9, 0.0)]).unwrap();
        assert!(who == 5 && why.contains("做滿 50"), "{why}");
    }

    #[test]
    fn strength_counts_months_not_days() {
        // 每 4 天一模一樣的重複：看起來 40 天，其實 10 組
        let v: Vec<f64> = (0..40).map(|k| 0.01 * f64::from(k / 4 % 5) - 0.01).collect();
        assert!(strength(&v) > 1.0 && strength(&v) < 3.0, "{}", strength(&v));
        assert_eq!(strength(&[0.1; 3]), 0.0);
    }
}

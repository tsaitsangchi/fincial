//! 要不要放進名單、要不要換回來（docs/preregistration/stock_think_live.md 的第 4 節）：只看上線以後、事先記下來的名次對答案的結果。

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

/// 換上：至少對過幾天、平均不比現在的差
pub const TO_START: usize = 20;
/// 換回來以後要再滿幾天才能再換上
pub const TO_RETURN: usize = 60;
/// 換回來：滿幾天平均差到多少（一個月後上漲比例，看好減不看好的一半）、滿幾天平均小於 0
pub const FAR_WORSE: (usize, f64) = (50, -0.08);
pub const WORSE: usize = 100;

/// 誰決定的
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Who {
    /// 照規則自己決定
    #[default]
    Rule,
    /// 使用者說的
    User,
}

/// 現在名單用哪一種名次
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Use {
    /// 名單用了這一層
    pub on: bool,
    /// 從哪一天開始是這樣；換回來過的話，也從這天重新算
    pub since: NaiveDate,
    /// 換回來過（再換上要比較久）
    #[serde(default)]
    pub returned: bool,
    #[serde(default)]
    pub by: Who,
    /// 使用者說不要用：不會自己換上
    #[serde(default)]
    pub never: bool,
    pub why: String,
}

impl Use {
    /// 一開始：在旁邊一起排
    pub fn beside(day: NaiveDate) -> Self {
        Self { on: false, since: day, returned: false, by: Who::Rule, never: false, why: "先在旁邊每晚一起排、一起記，結果不比原來差再換上".into() }
    }

    /// 還沒換上時要對過幾天
    pub fn needed(&self) -> usize {
        if self.returned { TO_RETURN } else { TO_START }
    }
}

/// 對過答案的日子：每一天「看好減不看好的一半」，新的比現在的多多少（由早到晚）
pub fn next(now: &Use, days: &[(NaiveDate, f64)], today: NaiveDate) -> Option<Use> {
    let v: Vec<f64> = days.iter().filter(|d| d.0 >= now.since).map(|d| d.1).collect();
    let (n, mean) = (v.len(), v.iter().sum::<f64>() / v.len().max(1) as f64);
    let to = |on: bool, returned: bool, why: String| Some(Use { on, since: today, returned, by: Who::Rule, never: false, why });
    if now.on {
        return if n >= FAR_WORSE.0 && mean <= FAR_WORSE.1 || n >= WORSE && mean < 0.0 {
            to(false, true, format!("換上以後對過 {n} 天，平均比原來差 {:.1} 個百分點，換回原來的", -100.0 * mean))
        } else {
            None
        };
    }
    if !now.never && n >= now.needed() && mean >= 0.0 {
        return to(true, now.returned, format!("在旁邊排、對過 {n} 天，平均比原來多 {:.1} 個百分點，換上名單", 100.0 * mean));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u64) -> NaiveDate {
        "2026-12-28".parse::<NaiveDate>().unwrap() + chrono::Days::new(n)
    }

    fn days(from: u64, n: u64, v: f64) -> Vec<(NaiveDate, f64)> {
        (from..from + n).map(|k| (d(k), v)).collect()
    }

    #[test]
    fn it_starts_after_twenty_days_that_are_not_worse() {
        let u = Use::beside(d(0));
        assert_eq!(next(&u, &days(0, 19, 0.05), d(60)), None);
        assert_eq!(next(&u, &days(0, 40, -0.01), d(60)), None, "比較差就繼續在旁邊排");
        let on = next(&u, &days(0, 20, 0.0), d(60)).unwrap();
        assert!(on.on && on.since == d(60) && on.by == Who::Rule, "{on:?}");
        // 換上以前的好成績不能拿來抵換上以後的
        let all = [days(0, 20, 0.5), days(60, 100, -0.01)].concat();
        let off = next(&on, &all, d(300)).unwrap();
        assert!(!off.on && off.returned && off.why.contains("1.0 個百分點"), "{off:?}");
        assert_eq!(next(&off, &[all, days(300, 59, 0.1)].concat(), d(400)), None, "換回來以後要 60 天");
        assert!(next(&off, &days(300, 60, 0.1), d(400)).unwrap().on);
    }

    #[test]
    fn it_goes_back_early_only_when_far_worse() {
        let on = Use { on: true, ..Use::beside(d(0)) };
        assert_eq!(next(&on, &days(0, 49, -0.2), d(90)), None);
        assert!(!next(&on, &days(0, 50, -0.08), d(90)).unwrap().on);
        assert_eq!(next(&on, &days(0, 99, -0.05), d(150)), None);
        assert!(!next(&on, &days(0, 100, -0.001), d(150)).unwrap().on);
        assert_eq!(next(&on, &days(0, 300, 0.0), d(400)), None);
    }

    #[test]
    fn the_user_has_the_last_word_on_starting() {
        let never = Use { never: true, by: Who::User, ..Use::beside(d(0)) };
        assert_eq!(next(&never, &days(0, 90, 0.3), d(100)), None);
        // 使用者說直接換上：換回來的規則照樣有效
        let on = Use { on: true, by: Who::User, ..Use::beside(d(0)) };
        assert!(!next(&on, &days(0, 100, -0.02), d(150)).unwrap().on);
    }
}

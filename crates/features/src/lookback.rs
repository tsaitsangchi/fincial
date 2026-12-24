//! 大盤燈號的過去 60 個交易日：系統的預測和實際比對（使用者 2026-12-22：「過去 30 天是指系統預測與實際比對」；2026-12-24 改成 60 天）。
//!
//! 兩種比法，頁面和 AI 對話都放：
//! - 每天晚上說的燈號講的是之後 5 個交易日，和同樣那 5 天的實際（[`LightDay::ret`]）比，加總在 [`tally`]。頁面每 5 天一欄，
//!   同一欄只講同一段日子（使用者 2026-12-23 問 11/20：當天跌、當晚說深紅、之後 5 天漲，不能排在一起）；
//!   每一天自己的漲跌（[`LightDay::moved`]）只放在它那一天。
//! - 30 個交易日前說的接下來 30 天，和後來實際走的（[`look_back`]）；和未來 30 天是同一種圖。
//!
//! 寫著日期的紅、綠，實際的部分只能是「那一天自己」的漲跌（使用者 2026-12-22：「12/17與12/18實際不是漲的嗎?為什麼是綠燈?」）：
//! 「從某天起算曾經跌超過」這種累計的答案不能塗在某一天上，漲回來的日子還是綠的，會看成那天跌。
//!
//! 只是把說過的和發生的放在一起看，不是檢驗；檢驗在 docs/preregistration/market_3way_5d.md 和 market_light_30d.md。

use chrono::NaiveDate;
use serde::{Deserialize, Serialize};

use crate::ahead::{self, AheadDay, LAST};
use crate::next5::{self, HORIZON, Inputs, KIND_DOWN, KIND_UP, LightDay, outcome};

/// 「差這麼多有多少見」從這一年起算（5 天模型的樣本外機會從這一年開始有）
pub const SINCE: i32 = 2012;

/// 「會不會大動」（[`next5::big_move`]）說的是哪一種：機會比平常多 5 點以上是 1（比平常容易大動）、
/// 少 5 點以上是 −1（比平常平靜）、其他是 0（和平常差不多）。和燈號的淺紅、淺綠同一條線；和頁面的 sizeSays 相同。
/// 使用者 2026-12-23 貼那張比對的卡片說「結果預測差太多」：六段都說會大動、對五段，但卡片只比往哪邊，看不到（market_morning.md）
pub fn size_says(p: f64, base: f64) -> i32 {
    match p - base {
        e if e >= 0.05 => 1,
        e if e <= -0.05 => -1,
        _ => 0,
    }
}

/// 現在的模型在沒看過的年份（逐年重新訓練）：看得準的是會不會大動，往哪邊看不太準。
/// 會不會大動：`data/market_big_5d.json`（2026-12-24 換定義，docs/preregistration/market_big_5d.md）；
/// 往哪邊：`data/market_morning.json`「現在的模型，會不會大動和往哪邊」，2026-12-23（docs/preregistration/market_morning.md）
pub const SIZE_SEEN: [SizeSeen; 2] = [
    SizeSeen { from: 2019, to: Some(2022), big: 0.608, calm: 0.248, up: 0.590, red_up: 0.642, green_down: 0.375, green_days: 16 },
    SizeSeen { from: 2023, to: None, big: 0.744, calm: 0.364, up: 0.669, red_up: 0.712, green_down: 0.500, green_days: 70 },
];

/// [`SIZE_SEEN`] 的一段期間（沒有 `to` 是到現在）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SizeSeen {
    pub from: i32,
    pub to: Option<i32>,
    /// 說比平常容易大動、比平常平靜的日子，真的大動的比例
    pub big: f64,
    pub calm: f64,
    /// 5 天合計真的漲跌超過 2% 的日子裡漲的比例：不看燈號、紅色系的日子
    pub up: f64,
    pub red_up: f64,
    /// 5 天合計真的漲跌超過 2%、當時是綠色系的日子裡跌的比例，和有幾天（很少，所以天數也寫出來）
    #[serde(default)]
    pub green_down: f64,
    #[serde(default)]
    pub green_days: u32,
}

/// 滿 5 天的日子加起來：系統說的機會合計應該有幾天漲、跌超過 2%，實際有幾天。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tally {
    /// 滿 5 天、有答案的天數
    pub days: usize,
    pub said_up: f64,
    pub said_down: f64,
    pub up: usize,
    pub down: usize,
    /// [`SINCE`] 起同樣長的每一段都這樣比一次，共幾段
    pub since: i32,
    pub windows: usize,
    /// 那些段裡，說的和實際差得和這次一樣多或更多的占多少（不管差在哪一邊）；段數是 0 時沒有
    pub rare: Option<f64>,
    /// 紅色系、綠色系的日子（灰燈沒有說哪一邊）
    #[serde(default)]
    pub red: Sided,
    #[serde(default)]
    pub green: Sided,
    /// 說比平常容易大動、比平常平靜的日子（[`size_says`]）
    #[serde(default)]
    pub big: Stirred,
    #[serde(default)]
    pub calm: Stirred,
}

/// 說會大動（或會平靜）的日子，5 天後真的大動的有幾天。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stirred {
    pub days: usize,
    pub moved: usize,
}

/// 同一個色系的日子，5 天後走到哪一邊。
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Sided {
    pub days: usize,
    /// 和燈號同一邊：紅色系後來漲超過 2%、綠色系後來跌超過 2%
    pub same: usize,
    /// 和燈號相反：紅色系後來跌超過 2%、綠色系後來漲超過 2%
    pub against: usize,
}

impl Tally {
    /// 漲減跌的天數，實際比說的多多少（每一天平均）：負的是說得太樂觀，正的是說得太悲觀
    pub fn gap(&self) -> f64 {
        ((self.up as f64 - self.down as f64) - (self.said_up - self.said_down)) / self.days as f64
    }
}

/// 一天的「漲減跌」：實際減掉說的
fn miss(up: f64, down: f64, from: f64, to: f64) -> f64 {
    let hit = |kind: &str| f64::from(u8::from(outcome(kind, from, to).expect("只有這兩種")));
    (hit(KIND_UP) - hit(KIND_DOWN)) - (up - down)
}

/// `days` 裡有答案的日子加起來，並和 [`SINCE`] 起每一段同樣長的時間（逐年重新訓練的樣本外機會）比，看差這麼多有多少見。
/// 都還沒有答案時是 None。
pub fn tally(inp: &Inputs, days: &[LightDay]) -> Option<Tally> {
    let done: Vec<&LightDay> = days.iter().filter(|d| d.ret.is_some()).collect();
    let n = done.len();
    if n == 0 {
        return None;
    }
    let hit = |kind: &str, d: &LightDay| outcome(kind, 1.0, 1.0 + d.ret.expect("有答案")) == Some(true);
    let count = |kind: &str| done.iter().filter(|d| hit(kind, d)).count();
    // 紅色系是 LIGHTS 的前三種、綠色系是後三種
    let sided = |lights: &[&str], same: &str, against: &str| {
        let days: Vec<&&LightDay> = done.iter().filter(|d| lights.contains(&d.light.as_str())).collect();
        Sided { days: days.len(), same: days.iter().filter(|d| hit(same, d)).count(), against: days.iter().filter(|d| hit(against, d)).count() }
    };
    let stirred = |says: i32| {
        let days: Vec<&&LightDay> = done.iter().filter(|d| d.big.is_some_and(|b| size_says(b.p, b.base) == says)).collect();
        Stirred { days: days.len(), moved: days.iter().filter(|d| d.moved_big() == Some(true)).count() }
    };
    let mut t = Tally {
        days: n,
        said_up: done.iter().map(|d| d.up).sum(),
        said_down: done.iter().map(|d| d.down).sum(),
        up: count(KIND_UP),
        down: count(KIND_DOWN),
        since: SINCE,
        windows: 0,
        rare: None,
        red: sided(&next5::LIGHTS[..3], KIND_UP, KIND_DOWN),
        green: sided(&next5::LIGHTS[4..], KIND_DOWN, KIND_UP),
        big: stirred(1),
        calm: stirred(-1),
    };
    let past: Vec<Option<f64>> = next5::walk_forward(inp, SINCE)
        .iter()
        .enumerate()
        .map(|(i, w)| {
            let ((up, down), to) = ((*w)?, inp.close.get(i + HORIZON)?);
            let (up, _, down) = next5::split(up, down);
            Some(miss(up, down, inp.close[i], *to))
        })
        .collect();
    let gaps: Vec<f64> = past.windows(n).filter_map(|w| w.iter().copied().sum::<Option<f64>>()).map(|s| (s / n as f64).abs()).collect();
    t.windows = gaps.len();
    let now = t.gap().abs();
    t.rare = (!gaps.is_empty()).then(|| gaps.iter().filter(|g| **g >= now - 1e-12).count() as f64 / gaps.len() as f64);
    Some(t)
}

/// [`LAST`] 個交易日前說的接下來 30 天，和後來實際走的。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Look {
    /// 說的那一天：第 1–5 天看它的燈號（第 5 天收盤漲、跌超過 2% 的機會）
    pub from: LightDay,
    /// 那天說的第 6–30 天
    pub ahead: Vec<AheadDay>,
    /// 第 1–30 天是哪一天、那天收盤比說的那一天漲跌多少
    pub actual: Vec<Walked>,
    /// 第 6–30 天是那天晚上存下來的（`market_light_log`）；不是的話是只用那天以前的資料重算的
    #[serde(default)]
    pub logged: bool,
}

/// 實際走的一天。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Walked {
    pub date: NaiveDate,
    /// 收盤比說的那一天漲跌多少
    pub ret: f64,
}

/// 站在 [`LAST`] 個交易日前，只用那天以前的資料算接下來 30 天，再配上後來實際的收盤。
pub fn look_back(inp: &Inputs) -> Result<Look, String> {
    let i = inp.dates.len().checked_sub(LAST + 1).ok_or("資料不到 31 天")?;
    let then = inp.until(i);
    let mut from = next5::history(&then, 1).pop().ok_or("那天算不出燈號")?;
    let actual: Vec<Walked> = (i + 1..=i + LAST).map(|j| Walked { date: inp.dates[j], ret: inp.close[j] / inp.close[i] - 1.0 }).collect();
    from.ret = Some(actual[HORIZON - 1].ret);
    Ok(Look { from, ahead: ahead::next30(&then)?, actual, logged: false })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ahead::tests::waves;
    use crate::next5::Big;

    /// 只用那天以前的資料：改掉後來的收盤，說的不變，實際的才變
    #[test]
    fn looking_back_does_not_peek() {
        let inp = waves(900);
        let look = look_back(&inp).unwrap();
        assert_eq!((look.from.date, look.ahead.len(), look.actual.len()), (inp.dates[869], 25, 30));
        assert_eq!(look.actual[29], Walked { date: inp.dates[899], ret: inp.close[899] / inp.close[869] - 1.0 });
        assert_eq!(look.from.ret, Some(look.actual[4].ret));
        assert!(!look.logged);
        let mut other = inp.until(899);
        other.close[870..].iter_mut().for_each(|c| *c *= 1.5);
        let again = look_back(&other).unwrap();
        assert!(again.ahead == look.ahead && again.from.up == look.from.up && again.from.light == look.from.light);
        assert!(again.actual[0].ret > look.actual[0].ret + 0.4);
        assert!(look_back(&inp.until(29)).is_err());
    }

    #[test]
    fn days_are_added_up_and_compared_with_the_past() {
        let inp = waves(1400);
        let days = next5::history(&inp, 30);
        let t = tally(&inp, &days).unwrap();
        let done: Vec<&LightDay> = days.iter().filter(|d| d.ret.is_some()).collect();
        assert_eq!((t.days, done.len()), (25, 25), "最後 5 天還沒有答案");
        assert!((t.said_up - done.iter().map(|d| d.up).sum::<f64>()).abs() < 1e-12);
        assert_eq!(t.up, done.iter().filter(|d| d.ret.unwrap() >= 0.02).count());
        assert_eq!(t.down, done.iter().filter(|d| d.ret.unwrap() <= -0.02).count());
        assert!(t.windows > 300 && (0.0..=1.0).contains(&t.rare.unwrap()));
        // 每個色系：同一邊、相反的天數；三天紅（漲、跌、都沒有）、兩天綠（跌、漲）、一天灰
        let some = |light: &str, ret: f64| LightDay { light: light.into(), ret: Some(ret), ..days[0].clone() };
        let mixed = [some("深紅", 0.03), some("淺紅", -0.03), some("紅", 0.01), some("深綠", -0.02), some("淺綠", 0.05), some("灰", 0.05)];
        let m = tally(&inp, &mixed).unwrap();
        assert_eq!((m.red, m.green), (Sided { days: 3, same: 1, against: 1 }, Sided { days: 2, same: 1, against: 1 }));
        // 會不會大動：說容易大動的三天（漲、跌、都沒有）、說平靜的一天（跌），差不多的不算
        let size = |p: f64, ret: f64, swung: (f64, f64)| LightDay { big: Some(Big { p, base: 0.45, raw: p }), swung: Some(swung), ..some("灰", ret) };
        let s = tally(&inp, &[size(0.8, 0.04, (0.04, 0.0)), size(0.51, -0.02, (0.0, 0.02)), size(0.7, 0.01, (0.02, 0.01)), size(0.3, -0.03, (0.0, 0.03)), size(0.46, 0.05, (0.05, 0.0))]).unwrap();
        assert_eq!((s.big, s.calm), (Stirred { days: 3, moved: 2 }, Stirred { days: 1, moved: 1 }));
        // 合計走回原點，但中間漲過 7%、跌過 6%：算大動（使用者 2026-12-24 說的 12/17–12/23）
        let back = tally(&inp, &[size(0.8, 0.011, (0.072, 0.057))]).unwrap();
        assert_eq!(back.big, Stirred { days: 1, moved: 1 });
        // 以前的檔沒有這幾欄：不算進去
        let old = LightDay { big: None, swung: None, ..some("紅", 0.03) };
        assert_eq!(tally(&inp, &[old]).unwrap().big, Stirred::default());
        // 說的和實際完全相反時差得更多，也就更少見
        let wrong: Vec<LightDay> = days.iter().cloned().map(|d| LightDay { up: d.down, down: d.up, ..d }).collect();
        let w = tally(&inp, &wrong).unwrap();
        assert!(w.gap().abs() > t.gap().abs() && w.rare.unwrap() <= t.rare.unwrap(), "{t:?} {w:?}");
        assert!(tally(&inp, &days[25..]).is_none(), "都還沒有答案");
    }
}

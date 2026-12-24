//! 依流動性選出的股票範圍（每月調整，避免倖存者偏差）。
//!
//! 每個「已結束月份」的最後一個交易日，計算每檔股票過去 `window` 個交易日的
//! 平均成交金額（停牌日以 0 計），取前 `pool` 名作為候選池，適用到下一個月。
//! 只用到調整日當天以前的資料，所以已下市的股票在下市前也會被選入。
//!
//! 候選池之後再檢查資料完整性（[`select`]），完整的依流動性取前 `size` 名。
//!
//! 看好／不看好名單和個股燈號的範圍比較大（2026-12-23 起，docs/preregistration/stock_range_300.md）：
//! 同一天前 [`LIST_SIZE`] 名裡，進過候選池、資料齊全的（[`list_range`]）。風險模型、訓練用的還是上面的候選池。

use std::collections::HashMap;

use chrono::{Datelike, NaiveDate};
use fincial_core::{DailyBar, UniverseMember};

/// 平均成交金額視窗（交易日）。
pub const DEFAULT_WINDOW: usize = 60;
/// 每月最終選出的股票數。
pub const DEFAULT_SIZE: usize = 100;
/// 候選池比最終範圍多留的名額，用來遞補資料不完整的股票。
pub const DEFAULT_POOL: usize = 150;
/// 名單的範圍：每月成交金額前幾名裡挑。
pub const LIST_SIZE: usize = 300;
/// 掛牌至少這麼多個交易日才有資格（250 日特徵需要約一年的歷史）。
pub const MIN_LISTED_DAYS: usize = 250;
/// 調整日前這麼多個交易日內必須有成交，否則視為停牌或已下市。
const RECENT_TRADE_DAYS: usize = 5;

/// 已結束月份的最後一個交易日。`calendar` 的最後一個月視為尚未結束。
pub fn month_end_indices(calendar: &[NaiveDate]) -> Vec<usize> {
    (0..calendar.len().saturating_sub(1))
        .filter(|&i| {
            let (a, b) = (calendar[i], calendar[i + 1]);
            (a.year(), a.month()) != (b.year(), b.month())
        })
        .collect()
}

/// 逐檔累積各調整日的平均成交金額，最後排名。
pub struct UniverseBuilder<'a> {
    calendar: &'a [NaiveDate],
    index: HashMap<NaiveDate, usize>,
    month_ends: Vec<usize>,
    window: usize,
    min_listed: usize,
    /// 每個調整日的（股票, 平均成交金額）
    candidates: Vec<Vec<(String, f64)>>,
}

impl<'a> UniverseBuilder<'a> {
    /// `min_listed`：調整日當天至少已掛牌的交易日數（不小於 `window`）。
    pub fn new(calendar: &'a [NaiveDate], window: usize, min_listed: usize) -> Self {
        let month_ends = month_end_indices(calendar);
        Self {
            calendar,
            index: calendar.iter().enumerate().map(|(i, d)| (*d, i)).collect(),
            candidates: vec![Vec::new(); month_ends.len()],
            month_ends,
            window,
            min_listed: min_listed.max(window),
        }
    }

    /// 加入一檔股票的日 K（依日期遞增）。
    pub fn add_stock(&mut self, stock_id: &str, bars: &[DailyBar]) {
        let n = self.calendar.len();
        let mut turnover = vec![0.0; n];
        let mut traded = vec![false; n];
        let mut first = None;
        for b in bars {
            let Some(&i) = self.index.get(&b.date) else { continue };
            first.get_or_insert(i);
            if !b.is_untraded() {
                turnover[i] = b.turnover.max(0) as f64;
                traded[i] = true;
            }
        }
        let Some(first) = first else { return };

        let mut prefix = vec![0.0; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + turnover[i];
        }
        for (k, &e) in self.month_ends.iter().enumerate() {
            // 必須已掛牌夠久，而且最近幾天有成交
            if e + 1 < self.min_listed || first > e + 1 - self.min_listed {
                continue;
            }
            if !traded[e.saturating_sub(RECENT_TRADE_DAYS - 1)..=e].iter().any(|t| *t) {
                continue;
            }
            let avg = (prefix[e + 1] - prefix[e + 1 - self.window]) / self.window as f64;
            if avg > 0.0 {
                self.candidates[k].push((stock_id.to_string(), avg));
            }
        }
    }

    /// 每個調整日取前 `pool` 名作為候選池（成交金額相同時依代號排序，結果可重現）。
    /// 回傳的候選股都還沒有檢查資料完整性（`complete = false`、`rank = None`）。
    pub fn build(self, pool: usize) -> Vec<UniverseMember> {
        let mut out = Vec::new();
        for (k, mut cands) in self.candidates.into_iter().enumerate() {
            cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            let date = self.calendar[self.month_ends[k]];
            for (i, (stock_id, avg)) in cands.into_iter().take(pool).enumerate() {
                out.push(UniverseMember {
                    rebalance_date: date,
                    stock_id,
                    liquidity_rank: i as u32 + 1,
                    avg_turnover: avg,
                    complete: false,
                    rank: None,
                });
            }
        }
        out
    }
}

/// 最近一期的候選池已經決定過（`stored` 裡有同一個調整日、同樣大小的名單）就沿用，回傳有沒有沿用；
/// 其他月份不動。之後要再用 [`select`] 給名次。
pub fn keep_decided(members: &mut Vec<UniverseMember>, stored: &[UniverseMember], pool: usize) -> bool {
    let Some(latest) = members.iter().map(|m| m.rebalance_date).max() else { return false };
    let decided: Vec<UniverseMember> = stored.iter().filter(|m| m.rebalance_date == latest).cloned().collect();
    if decided.len() != pool {
        return false;
    }
    members.retain(|m| m.rebalance_date != latest);
    members.extend(decided);
    true
}

/// 名單的範圍：`ranked`（每個調整日的前 [`LIST_SIZE`] 名）裡，那個調整日以前（含）進過候選池 `pool` 的。
/// 最近一期已經決定過（`stored` 裡有）就沿用，不因為後來補到的資料在月中換人。
/// `is_complete` 和 [`select`] 的一樣，每次都重看；不齊全的留著（補到資料就算進來），要用的人自己看 `complete`。
/// `rank` 用不到，都是 None
pub fn list_range(
    ranked: Vec<UniverseMember>,
    pool: &[UniverseMember],
    stored: &[UniverseMember],
    is_complete: impl Fn(&str, NaiveDate) -> bool,
) -> Vec<UniverseMember> {
    let mut entry: HashMap<&str, NaiveDate> = HashMap::new();
    for m in pool {
        let e = entry.entry(&m.stock_id).or_insert(m.rebalance_date);
        *e = (*e).min(m.rebalance_date);
    }
    let latest = ranked.iter().map(|m| m.rebalance_date).max();
    let decided: Vec<UniverseMember> = stored.iter().filter(|m| Some(m.rebalance_date) == latest).cloned().collect();
    let mut out = ranked;
    out.retain(|m| (decided.is_empty() || Some(m.rebalance_date) != latest) && entry.get(m.stock_id.as_str()).is_some_and(|e| *e <= m.rebalance_date));
    out.extend(decided);
    out.sort_by(|a, b| a.rebalance_date.cmp(&b.rebalance_date).then(a.liquidity_rank.cmp(&b.liquidity_rank)));
    for m in &mut out {
        (m.complete, m.rank) = (is_complete(&m.stock_id, m.rebalance_date), None);
    }
    out
}

/// 標記資料完整性，並在每個調整日依流動性名次給完整的股票最終名次（前 `size` 名）。
/// `is_complete(股票, 調整日)` 只能使用調整日當天以前的資料。
pub fn select(members: &mut [UniverseMember], size: usize, is_complete: impl Fn(&str, NaiveDate) -> bool) {
    members.sort_by(|a, b| a.rebalance_date.cmp(&b.rebalance_date).then(a.liquidity_rank.cmp(&b.liquidity_rank)));
    let mut current = None;
    let mut taken = 0u32;
    for m in members.iter_mut() {
        if current != Some(m.rebalance_date) {
            current = Some(m.rebalance_date);
            taken = 0;
        }
        m.complete = is_complete(&m.stock_id, m.rebalance_date);
        m.rank = (m.complete && (taken as usize) < size).then(|| {
            taken += 1;
            taken
        });
    }
}

#[cfg(test)]
mod tests {
    use rust_decimal::Decimal;

    use super::*;

    #[test]
    fn this_months_pool_stays_once_decided() {
        let m = |date: &str, id: &str, k: u32| UniverseMember { rebalance_date: d(date), stock_id: id.into(), liquidity_rank: k, avg_turnover: 100.0 / f64::from(k), complete: false, rank: None };
        let stored = [m("2026-10-30", "1", 1), m("2026-10-30", "2", 2), m("2026-11-30", "1", 1), m("2026-11-30", "3", 2)];
        // 後來補到資料：4 應該排進 10 月和 11 月。10 月照新的，11 月（最近一期）沿用決定過的
        let mut now = vec![m("2026-10-30", "1", 1), m("2026-10-30", "4", 2), m("2026-11-30", "1", 1), m("2026-11-30", "4", 2)];
        assert!(keep_decided(&mut now, &stored, 2));
        select(&mut now, 1, |id, _| id != "1");
        let ids: Vec<(&str, Option<u32>)> = now.iter().map(|x| (x.stock_id.as_str(), x.rank)).collect();
        assert_eq!(ids, [("1", None), ("4", Some(1)), ("1", None), ("3", Some(1))], "名次照現在的資料齊不齊重新給");
        // 新的一期還沒決定過，或名單大小改了：照新的算
        let mut next = vec![m("2026-11-30", "4", 1), m("2026-12-31", "5", 1)];
        assert!(!keep_decided(&mut next, &stored, 2));
        assert_eq!(next[0].stock_id, "4", "已經不是最近一期的月份照新的");
        assert!(!keep_decided(&mut now, &stored, 3));
    }

    /// 名單的範圍：進過候選池的才算；最近一期決定過就沿用，只重看資料齊不齊
    #[test]
    fn the_list_range_needs_a_past_in_the_pool() {
        let m = |date: &str, id: &str, k: u32| UniverseMember { rebalance_date: d(date), stock_id: id.into(), liquidity_rank: k, avg_turnover: 100.0 / f64::from(k), complete: false, rank: Some(9) };
        let (oct, nov) = ("2026-10-30", "2026-11-30");
        let ranked = || vec![m(oct, "1", 1), m(oct, "2", 2), m(oct, "3", 3), m(nov, "2", 1), m(nov, "3", 2), m(nov, "1", 3), m(nov, "4", 4)];
        // 候選池是前 1 名：10 月是 1、11 月是 2；2 在 10 月還沒進過，3、4 從來沒有
        let pool = [m(oct, "1", 1), m(nov, "2", 1)];
        let ids = |v: &[UniverseMember]| v.iter().map(|x| (x.rebalance_date.month(), x.stock_id.clone(), x.liquidity_rank, x.complete, x.rank)).collect::<Vec<_>>();
        let a = list_range(ranked(), &pool, &[], |id, _| id == "1");
        assert_eq!(ids(&a), [(10, "1".into(), 1, true, None), (11, "2".into(), 1, false, None), (11, "1".into(), 3, true, None)]);
        // 後來補到資料，1 掉到第 5 名以外、4 進過候選池：10 月照新的，11 月沿用決定過的；資料齊不齊重看
        let later = vec![m(oct, "2", 1), m(nov, "4", 1), m(nov, "2", 2)];
        let b = list_range(later, &[m(oct, "2", 1), m(oct, "4", 9), m(nov, "2", 1)], &a, |id, _| id == "2");
        assert_eq!(ids(&b), [(10, "2".into(), 1, true, None), (11, "2".into(), 1, true, None), (11, "1".into(), 3, false, None)]);
        // 新的一期還沒決定過：照新的算
        let c = list_range(vec![m("2026-12-31", "2", 7)], &pool, &b, |_, _| true);
        assert_eq!(ids(&c), [(12, "2".into(), 7, true, None)]);
    }

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    fn bar(id: &str, date: NaiveDate, turnover: i64) -> DailyBar {
        DailyBar {
            stock_id: id.into(),
            date,
            open: Decimal::TEN,
            high: Decimal::TEN,
            low: Decimal::TEN,
            close: Decimal::TEN,
            volume: if turnover > 0 { 1000 } else { 0 },
            turnover,
            trades: 1,
        }
    }

    /// 2026-09 到 2026-11 的平日
    fn calendar() -> Vec<NaiveDate> {
        let mut out = Vec::new();
        let mut x = d("2026-09-01");
        while x <= d("2026-11-26") {
            if x.weekday().number_from_monday() <= 5 {
                out.push(x);
            }
            x = x.succ_opt().unwrap();
        }
        out
    }

    #[test]
    fn month_ends_exclude_unfinished_month() {
        let cal = calendar();
        let ends: Vec<_> = month_end_indices(&cal).into_iter().map(|i| cal[i]).collect();
        assert_eq!(ends, vec![d("2026-09-30"), d("2026-10-30")]);
    }

    #[test]
    fn ranks_by_average_turnover_point_in_time() {
        let cal = calendar();
        let mut b = UniverseBuilder::new(&cal, 20, 20);
        let all = |id: &str, t: i64| cal.iter().map(|x| bar(id, *x, t)).collect::<Vec<_>>();
        b.add_stock("1111", &all("1111", 100));
        b.add_stock("2222", &all("2222", 300));
        // 10 月才上市：9 月底視窗內未掛牌，不選；10 月底才有資格
        let late: Vec<_> = cal.iter().filter(|x| **x >= d("2026-10-01")).map(|x| bar("3333", *x, 1000)).collect();
        b.add_stock("3333", &late);
        // 9 月中下市：9 月底最近 5 天沒有成交，不選
        let gone: Vec<_> = cal.iter().filter(|x| **x <= d("2026-09-15")).map(|x| bar("4444", *x, 5000)).collect();
        b.add_stock("4444", &gone);

        let u = b.build(2);
        let pick = |date: &str| u.iter().filter(|m| m.rebalance_date == d(date)).map(|m| m.stock_id.as_str()).collect::<Vec<_>>();
        assert_eq!(pick("2026-09-30"), ["2222", "1111"]);
        assert_eq!(pick("2026-10-30"), ["3333", "2222"]);
        assert_eq!((u[0].liquidity_rank, u[0].rank), (1, None));
        assert!((u[0].avg_turnover - 300.0).abs() < 1e-9);
    }

    #[test]
    fn suspended_days_count_as_zero() {
        let cal = calendar();
        let mut b = UniverseBuilder::new(&cal, 20, 20);
        let bars: Vec<_> = cal.iter().enumerate().map(|(i, x)| bar("5555", *x, if i % 2 == 0 { 200 } else { 0 })).collect();
        b.add_stock("5555", &bars);
        let u = b.build(10);
        assert!((u[0].avg_turnover - 100.0).abs() < 1e-9);
    }

    #[test]
    fn min_listed_days_applies() {
        let cal = calendar();
        let mut b = UniverseBuilder::new(&cal, 20, 40);
        // 2026-09-01 起掛牌：9 月底只有 22 個交易日，未滿 40 天
        b.add_stock("1111", &cal.iter().map(|x| bar("1111", *x, 100)).collect::<Vec<_>>());
        let u = b.build(10);
        assert_eq!(u.iter().map(|m| m.rebalance_date).collect::<Vec<_>>(), vec![d("2026-10-30")]);
    }

    #[test]
    fn select_skips_incomplete_and_caps_size() {
        let m = |date: &str, id: &str, lr| UniverseMember {
            rebalance_date: d(date),
            stock_id: id.into(),
            liquidity_rank: lr,
            avg_turnover: 1.0,
            complete: false,
            rank: None,
        };
        let mut u = vec![m("2026-10-30", "A", 1), m("2026-10-30", "B", 2), m("2026-10-30", "C", 3), m("2026-10-30", "D", 4), m("2026-09-30", "B", 1)];
        // B 在 10 月底資料不完整
        select(&mut u, 2, |id, date| !(id == "B" && date == d("2026-10-30")));
        let ranks: Vec<_> = u.iter().map(|x| (x.rebalance_date.to_string(), x.stock_id.as_str(), x.rank)).collect();
        assert_eq!(
            ranks,
            vec![
                ("2026-09-30".into(), "B", Some(1)),
                ("2026-10-30".into(), "A", Some(1)),
                ("2026-10-30".into(), "B", None),
                ("2026-10-30".into(), "C", Some(2)),
                ("2026-10-30".into(), "D", None),
            ]
        );
        assert!(u[3].complete && !u[2].complete);
    }
}

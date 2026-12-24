//! 名單的緩衝（docs/preregistration/stock_list_buffer.md；使用者 2026-12-23「名單加緩衝」）：前 10 名照舊；
//! 以前進過前 10 名、之後每一次排名都還在前 20 名的「續看」，掉出前 20 名（或那天沒有排名）才離開。
//! 不看好那一邊從最後面數，規則一樣。檢驗和每晚的步驟都用這裡的 [`turn`]。
//!
//! 每天的名單不另外存：從資料庫記下來的名次（`stock_rank_log`，只新增、不改寫）由第一天推起（[`history`]），
//! 所以同一天重跑幾次結果都一樣，以後對答案用的也是同一份。

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::Connection;

use super::lists::N;
use super::live::{has_log, LOG, MAX_AGE};

/// 還在前幾名就不用換
pub const KEEP: usize = 20;

/// 一邊的名單：代號 → 哪一天進名單的（中間沒有離開過）
pub type Held = BTreeMap<String, NaiveDate>;

/// 換一天。`held` 是上一次的名單，`order` 是 `day` 那天由這一邊的最前面排起的代號
pub fn turn(held: &Held, order: &[&str], day: NaiveDate) -> Held {
    turn_within(held, order, day, KEEP)
}

/// 同 [`turn`]，還在前 `keep` 名就不用換（檢驗別的設定時用）
pub fn turn_within(held: &Held, order: &[&str], day: NaiveDate, keep: usize) -> Held {
    order
        .iter()
        .take(keep)
        .enumerate()
        .filter_map(|(i, id)| match held.get(*id) {
            Some(since) => Some(((*id).to_string(), *since)),
            None => (i < N).then(|| ((*id).to_string(), day)),
        })
        .collect()
}

/// 已經買的人手上的 [`N`] 檔：掉出前 `keep` 名的賣掉，補排名最前面、還沒有的。`keep` ＝ [`N`] 就是一直抱著當天的前 10 名（檢驗用）
pub fn follow<T: Copy + PartialEq>(held: &[T], order: &[T], keep: usize) -> Vec<T> {
    let near = &order[..keep.min(order.len())];
    let mut v: Vec<T> = held.iter().filter(|h| near.contains(h)).copied().collect();
    for o in order {
        if v.len() == N {
            break;
        }
        if !v.contains(o) {
            v.push(*o);
        }
    }
    v
}

/// 換進來幾檔（檢驗用）
pub fn moved<T: PartialEq>(before: &[T], after: &[T]) -> usize {
    after.iter().filter(|s| !before.contains(s)).count()
}

/// 兩邊的名單：看好、不看好
pub type Sides = [Held; 2];

/// 兩邊一起換一天。`order` 由最看好排到最不看好；`before` 是 None 時從前 10 名、最後 10 名重新開始
pub fn next(before: Option<&Sides>, order: &[&str], day: NaiveDate) -> Sides {
    let none = Held::new();
    let back: Vec<&str> = order.iter().rev().copied().collect();
    let was = |k: usize| before.map_or(&none, |b| &b[k]);
    [turn(was(0), order, day), turn(was(1), &back, day)]
}

/// 記過名次的每一天的名單（`until` 那天以前的；None 是全部）。隔了超過 [`MAX_AGE`] 個交易日沒有排名，就從前 10 名重新開始
/// （檢驗是每 5 個交易日換一次，沒有看過隔更久的）
pub fn history(con: &Connection, until: Option<NaiveDate>) -> Result<Vec<(NaiveDate, Sides)>> {
    history_of(con, LOG, until)
}

/// [`history`]，紀錄表 `table`（[`LOG`] 或以前的名單 [`super::live::SHADOW`]）的
pub fn history_of(con: &Connection, table: &str, until: Option<NaiveDate>) -> Result<Vec<(NaiveDate, Sides)>> {
    if !has_log(con, table)? {
        return Ok(Vec::new());
    }
    let end = until.map_or_else(|| "9999-12-31".to_string(), |d| d.to_string());
    let rows: Vec<(String, String)> = con
        .prepare(&format!("SELECT date, id FROM {table} WHERE date < ?1 ORDER BY date, rank"))?
        .query_map([&end], |r| Ok((r.get(0)?, r.get(1)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut out: Vec<(NaiveDate, Sides)> = Vec::new();
    for day in rows.chunk_by(|a, b| a.0 == b.0) {
        let date: NaiveDate = day[0].0.parse().with_context(|| format!("日期 {}", day[0].0))?;
        let order: Vec<&str> = day.iter().map(|r| r.1.as_str()).collect();
        let near = match out.last() {
            Some(l) if fresh(con, l.0, date)? => Some(&l.1),
            _ => None,
        };
        let sides = next(near, &order, date);
        out.push((date, sides));
    }
    Ok(out)
}

/// `day` 的上一份名單是哪一天的、有哪些；沒有、或隔太久是 None
pub fn before(con: &Connection, day: NaiveDate) -> Result<Option<(NaiveDate, Sides)>> {
    match history(con, Some(day))?.pop() {
        Some(l) if fresh(con, l.0, day)? => Ok(Some(l)),
        _ => Ok(None),
    }
}

/// `a` 到 `b` 沒有超過 [`MAX_AGE`] 個交易日
fn fresh(con: &Connection, a: NaiveDate, b: NaiveDate) -> Result<bool> {
    let n: i64 = con.query_row(
        "SELECT COUNT(*) FROM daily_bars WHERE stock_id = 'TAIEX' AND date > ?1 AND date <= ?2",
        [a.to_string(), b.to_string()],
        |r| r.get(0),
    )?;
    Ok(n as usize <= MAX_AGE)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(n: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(2026, 12, n).unwrap()
    }

    #[test]
    fn stays_until_it_falls_out_of_the_top_twenty() {
        let ids: Vec<String> = (1..=60).map(|i| format!("{i:04}")).collect();
        let mut order: Vec<&str> = ids.iter().map(String::as_str).collect();
        // 第一天：只有前 10 名
        let a = turn(&Held::new(), &order, d(22));
        assert_eq!(a.keys().map(String::as_str).collect::<Vec<_>>(), order[..10]);
        assert!(a.values().all(|s| *s == d(22)));
        // 第 1 名掉到第 20 名：續看；第 2 名掉到第 21 名：離開；新進前 10 名的記今天
        let one = order.remove(0);
        order.insert(19, one);
        let two = order.remove(0);
        order.insert(20, two);
        assert_eq!((order[18], order[20]), ("0001", "0002"), "0002 往後放以後 0001 往前一名");
        let b = turn(&a, &order, d(23));
        assert_eq!(b.get("0001"), Some(&d(22)), "還在前 20 名，進名單的日子不變");
        assert!(!b.contains_key("0002"), "掉出前 20 名就離開");
        assert_eq!((b.get("0011"), b.get("0012")), (Some(&d(23)), Some(&d(23))));
        assert_eq!(b.len(), 11);
        assert!(!b.contains_key("0013"), "第 11～20 名、沒進過名單的不算");
        // 離開以後再回到第 11～20 名不算，要重新進前 10 名
        order.retain(|x| *x != "0002");
        order.insert(14, "0002");
        let c = turn(&b, &order, d(24));
        assert!(!c.contains_key("0002"));
        // 那天沒有排名的離開
        order.retain(|x| *x != "0001");
        assert!(!turn(&c, &order, d(25)).contains_key("0001"));
    }

    #[test]
    fn a_holder_only_sells_what_falls_out() {
        let order: Vec<u32> = (1..=40).collect();
        let a = follow(&[], &order, 20);
        assert_eq!(a, order[..10]);
        // 1 掉到第 20 名、2 掉到第 21 名：只賣 2，補最前面還沒有的
        let mut o: Vec<u32> = order.iter().copied().filter(|x| *x > 2).collect();
        o.insert(19, 1);
        o.insert(20, 2);
        let b = follow(&a, &o, 20);
        assert_eq!(b, [1, 3, 4, 5, 6, 7, 8, 9, 10, 11]);
        assert_eq!((moved(&a, &b), moved(&a, &follow(&a, &o, N)), moved(&a, &follow(&a, &o, 21))), (1, 2, 0));
    }

    /// 每天的名單從記下來的名次推；隔太久沒有排名就重新開始
    #[test]
    fn lists_come_from_the_logged_ranks() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT);").unwrap();
        assert!(history(&con, None).unwrap().is_empty() && before(&con, d(9)).unwrap().is_none(), "還沒有紀錄表");
        con.execute_batch(&super::super::live::log_schema(LOG)).unwrap();
        for k in 1..=28 {
            con.execute("INSERT INTO daily_bars VALUES ('TAIEX', ?1)", [d(k).to_string()]).unwrap();
        }
        let ids: Vec<String> = (1..=60).map(|i| format!("{i:04}")).collect();
        let log = |day: u32, order: &[&str]| {
            for (i, id) in order.iter().enumerate() {
                con.execute("INSERT INTO stock_rank_log VALUES (?1, ?2, ?3, 60, 0, 202607, '')", rusqlite::params![d(day).to_string(), id, i as i64 + 1]).unwrap();
            }
        };
        let first: Vec<&str> = ids.iter().map(String::as_str).collect();
        // 第 2 天：第 1 名掉到第 15 名、最後一名（0060）往前到倒數第 15 名
        let mut second = first.clone();
        let one = second.remove(0);
        second.insert(14, one);
        let last = second.pop().unwrap();
        second.insert(45, last);
        log(1, &first);
        log(2, &second);
        let h = history(&con, None).unwrap();
        assert_eq!(h.iter().map(|x| x.0).collect::<Vec<_>>(), [d(1), d(2)]);
        assert_eq!((h[0].1[0].len(), h[0].1[1].len(), h[1].1[0].len(), h[1].1[1].len()), (10, 10, 11, 11));
        assert_eq!((h[1].1[0].get("0001"), h[1].1[0].get("0011"), h[1].1[1].get("0060")), (Some(&d(1)), Some(&d(2)), Some(&d(1))));
        // `day` 自己那一天的不算（同一天重跑，結果一樣）
        assert_eq!(before(&con, d(2)).unwrap().unwrap(), h[0].clone());
        assert_eq!(before(&con, d(7)).unwrap().unwrap(), h[1].clone(), "隔 5 個交易日還算");
        assert!(before(&con, d(8)).unwrap().is_none(), "隔 6 個交易日：重新開始");
        log(8, &second);
        let h = history(&con, None).unwrap();
        assert!(!h[2].1[0].contains_key("0001") && h[2].1[0].len() == 10 && h[2].1[0].values().all(|s| *s == d(8)));
    }

    /// 前 10 名永遠在名單上，名單最多 20 檔
    #[test]
    fn the_first_ten_are_always_on_the_list() {
        let ids: Vec<String> = (1..=99).map(|i| format!("{i:04}")).collect();
        let mut held = Held::new();
        let mut x = 7u64;
        for day in 1..=28 {
            let mut v: Vec<(u64, &str)> = ids.iter().enumerate().map(|(i, s)| { x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407); ((x >> 60) + i as u64, s.as_str()) }).collect();
            v.sort();
            let order: Vec<&str> = v.into_iter().map(|p| p.1).collect();
            let next = turn(&held, &order, d(day));
            assert!(order[..10].iter().all(|s| next.contains_key(*s)) && next.len() <= KEEP);
            assert!(next.keys().all(|s| order[..KEEP].contains(&s.as_str())));
            assert!(next.iter().filter(|(s, _)| !order[..10].contains(&s.as_str())).all(|(s, since)| held.get(s) == Some(since)), "續看的一定是以前就在名單上的");
            held = next;
        }
    }
}

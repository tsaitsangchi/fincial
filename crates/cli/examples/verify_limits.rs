//! 用本機資料庫的真實日 K 驗證台股規則：
//! 1. 每天的最高、最低價都落在依參考價算出的漲跌停範圍內
//! 2. 開高低收都落在升降單位上
//! 3. 統計觸及漲跌停的天數（規則算錯時，觸及次數會是 0 或出現超出）
//!
//! 用法：cargo run -p fincial-cli --example verify_limits -- 0050 2330

use std::collections::HashMap;

use fincial_core::tw::{SecurityKind, is_valid_price, price_limits, ten_percent_limit_since};
use fincial_storage::{SqliteStorage, Storage};

/// 新上市（櫃）前五個交易日不設漲跌幅。
const NO_LIMIT_FIRST_DAYS: usize = 5;

fn main() -> anyhow::Result<()> {
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db)?;
    let ids: Vec<String> = std::env::args().skip(1).collect();
    anyhow::ensure!(!ids.is_empty(), "請指定股票代號");

    let since = ten_percent_limit_since();
    let mut total_bad = 0;
    for id in &ids {
        let kind = SecurityKind::infer(id);
        let bars = store.daily_bars(id, None, None)?;
        let ex_ref: HashMap<_, _> = store
            .dividend_events(id)?
            .into_iter()
            .map(|e| (e.date, e.reference_price))
            .collect();

        let (mut checked, mut hit_up, mut hit_down) = (0, 0, 0);
        let mut problems = Vec::new();
        let mut prev_close = None;
        for (i, b) in bars.iter().enumerate() {
            if b.is_untraded() {
                continue; // 停牌日沿用前一個有成交日的收盤價當參考價
            }
            let reference = ex_ref.get(&b.date).copied().or(prev_close);
            prev_close = Some(b.close);
            let Some(reference) = reference else { continue };
            if b.date < since || i < NO_LIMIT_FIRST_DAYS {
                continue;
            }
            checked += 1;

            let lim = price_limits(reference, kind, b.date);
            if b.high > lim.up || b.low < lim.down {
                problems.push(format!(
                    "{} 超出漲跌停：參考 {reference} 範圍 {}~{}，實際 低 {} 高 {}",
                    b.date, lim.down, lim.up, b.low, b.high
                ));
            }
            for (name, px) in [("開", b.open), ("高", b.high), ("低", b.low), ("收", b.close)] {
                if !is_valid_price(px, kind) {
                    problems.push(format!("{} {name} {px} 不在升降單位上", b.date));
                }
            }
            hit_up += usize::from(b.high == lim.up);
            hit_down += usize::from(b.low == lim.down);
        }

        println!(
            "{id:<7} {kind:?}: 檢查 {checked} 天，觸及漲停 {hit_up} 天、跌停 {hit_down} 天，異常 {} 筆",
            problems.len()
        );
        for p in problems.iter().take(10) {
            println!("    {p}");
        }
        total_bad += problems.len();
    }
    println!("合計異常 {total_bad} 筆");
    Ok(())
}

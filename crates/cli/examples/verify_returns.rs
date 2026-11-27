//! 驗證還原報酬：2015-06 起台股漲跌幅 ±10%，依參考價算出的單日總報酬不應超過
//! 約 10%（新上市前 5 日不設限）。超出的日子通常代表漏掉某次除權息、分割或減資。
//!
//! 用法：cargo run -p fincial-cli --example verify_returns

use std::collections::BTreeSet;

use fincial_core::tw::ten_percent_limit_since;
use fincial_features::stock::{StockInputs, adjust};
use fincial_storage::{SqliteStorage, StockStorage, Storage};

/// 漲跌停價捨入後可能略超過 10%，留一點餘裕。
const TOLERANCE: f64 = 0.1005;
const NO_LIMIT_FIRST_DAYS: usize = 5;

fn main() -> anyhow::Result<()> {
    let db = std::env::var("FINCIAL_DB").unwrap_or_else(|_| "data/fincial.db".into());
    let store = SqliteStorage::open(&db)?;
    let calendar: Vec<_> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let ids: BTreeSet<String> = store.universe()?.into_iter().filter(|m| m.selected()).map(|m| m.stock_id).collect();
    let since = ten_percent_limit_since();

    let (mut days, mut bad, mut breaks) = (0usize, Vec::new(), 0usize);
    for id in &ids {
        let inp = StockInputs::load(&store, id)?;
        let a = adjust(&calendar, &inp);
        let mut traded = 0;
        breaks += a.discontinuity.iter().filter(|x| **x).count();
        if std::env::var("SHOW_BREAKS").is_ok() {
            let mut prev: Option<f64> = None;
            for (i, c) in a.close.iter().enumerate() {
                if a.discontinuity[i]
                    && let (Some(p), Some(c)) = (prev, c)
                {
                    println!("BREAK {} {id} {:+.4}", calendar[i], c / p - 1.0);
                }
                if c.is_some() { prev = *c; }
            }
        }
        for (i, r) in a.daily_return.iter().enumerate() {
            let Some(r) = r else { continue };
            traded += 1;
            if calendar[i] < since || traded <= NO_LIMIT_FIRST_DAYS {
                continue;
            }
            days += 1;
            if r.abs() > TOLERANCE {
                bad.push((r.abs(), id.clone(), calendar[i], *r));
            }
        }
    }
    bad.sort_by(|a, b| b.0.total_cmp(&a.0));
    println!("標記為價格斷點（報酬視為未知、跨斷點的標籤設為缺值）：{breaks} 天");
    println!("檢查 {} 檔、{days} 個交易日（{since} 起），單日總報酬超過 ±10% 的有 {} 筆", ids.len(), bad.len());
    for (_, id, date, r) in bad.iter().take(15) {
        println!("  {id} {date} {:+.1}%", r * 100.0);
    }
    Ok(())
}

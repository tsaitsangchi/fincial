//! 冒煙測試：對單一股票同步每一種個股序列資料，確認解析與寫入正常。
//!
//! 用法：cargo run -p fincial-cli --example smoke_series -- 2330

use chrono::NaiveDate;
use fincial_data::FinMindClient;
use fincial_data::stock_series;
use fincial_data::sync::{self, StockDataset};
use fincial_storage::{SqliteStorage, StockStorage};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let id = std::env::args().nth(1).unwrap_or_else(|| "2330".into());
    let mut store = SqliteStorage::open("data/fincial.db")?;
    let client = FinMindClient::from_env()?;
    let start = NaiveDate::from_ymd_opt(2005, 1, 1).unwrap();
    let today = chrono::Local::now().date_naive();
    for spec in stock_series::ALL {
        let r = sync::sync_stock_dataset(&client, &mut store, StockDataset::Series(spec), &id, start, today, None).await;
        let stored = store.stock_series(&id, &format!("{}:", spec.prefix))?;
        let series: std::collections::BTreeSet<&str> = stored.iter().map(|p| p.series.as_str()).collect();
        match r {
            Ok(r) => println!(
                "{:<12} 寫入 {:>6}，資料到 {}，共 {} 條序列（例：{}）",
                spec.label,
                r.written,
                r.last_date.map_or("-".into(), |d| d.to_string()),
                series.len(),
                series.iter().take(3).copied().collect::<Vec<_>>().join("、")
            ),
            Err(e) => println!("{:<12} 失敗：{e}", spec.label),
        }
    }
    Ok(())
}

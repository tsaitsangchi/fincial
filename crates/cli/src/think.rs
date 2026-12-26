//! `fincial stock-think`：股市預測每晚自己依最新資料再進化的那一層（crates/app/src/stockthink，
//! docs/preregistration/stock_think_live.md）。每晚的工作在 `fincial stock-rank` 裡一起做，這裡只有第一次開始、看現況、使用者的決定。

use std::path::Path;

use anyhow::{Context, Result};
use chrono::{FixedOffset, NaiveDate, Utc};
use clap::{Subcommand, ValueEnum};
use fincial_app::stockrank::live::{MODEL_FILE, Model, first_look};
use fincial_app::stockthink::night;
use fincial_storage::{SqliteStorage, Storage};
use serde_json::Value;

#[derive(Subcommand)]
pub enum ThinkCommand {
    /// 第一次：補上最近的考試日，重走考過的過程，寫出第一代（約 6 分鐘；原料先用考試程式搬進 stock_think.db）
    Start,
    /// 現在是第幾代、主要在看什麼、比原來準不準
    Show,
    /// 名單要不要用這一層：從下一個交易日的名單開始
    Use {
        #[arg(value_enum)]
        how: How,
        /// 使用者原本怎麼說的（記在決定裡、頁面看得到；不寫就用固定的一句）
        #[arg(long)]
        why: Option<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
pub enum How {
    /// 直接換上（換回來的規則照樣有效）
    On,
    /// 不要用（照樣在旁邊排、照樣記）
    Off,
    /// 照寫好的規則自己決定
    Rule,
}

pub fn run(db: &Path, dir: &Path, cmd: ThinkCommand) -> Result<()> {
    let now = Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區")).format("%Y-%m-%d %H:%M").to_string();
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).max(1);
    match cmd {
        ThinkCommand::Start => {
            let model = Model::load(&dir.join(MODEL_FILE))?;
            let g = night::start(db, dir, &model, &now, threads, &|s: &str| println!("{s}"))?;
            println!("第 {} 代：學到 {} 的答案（{} 個考試日），想過 {} 個公式", g.number, g.through, g.days, g.tried);
            first_look(db, dir, &now, threads)?;
        }
        ThinkCommand::Show => {
            let p = dir.join(night::OUT);
            if !p.exists() {
                first_look(db, dir, &now, threads)?;
            }
            let v: Value = serde_json::from_str(&std::fs::read_to_string(&p).with_context(|| format!("還沒有 {}", p.display()))?)?;
            night::summary(&v).iter().for_each(|l| println!("{l}"));
        }
        ThinkCommand::Use { how, why } => {
            let day: NaiveDate = SqliteStorage::open(db)?.daily_bars("TAIEX", None, None)?.last().context("沒有交易日")?.date;
            let on = match how {
                How::On => Some(true),
                How::Off => Some(false),
                How::Rule => None,
            };
            let u = night::choose(dir, day, on, why.as_deref(), &now)?;
            println!("{}：從下一個交易日（{day} 之後）的名單開始，{}", u.why, if u.on { "加上自己寫的公式" } else { "照原本的核心 AI" });
        }
    }
    Ok(())
}

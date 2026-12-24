//! `fincial model`：股市預測模型檔（GGUF，和 llama.cpp 同一種格式）。內容和檢查在 `fincial_app::modelfile`，用法見 docs/MODEL_FILE.md。

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use chrono::{FixedOffset, Utc};
use clap::Subcommand;
use fincial_app::modelfile::{self, ModelFile};

#[derive(Subcommand)]
pub enum ModelCommand {
    /// 把每晚用的模型包成一個檔（資料庫旁的 fincial-stock.gguf）；和網站上的預測完全一樣才換掉舊的
    Make,
    /// 看一個模型檔裡有什麼（預設：資料庫旁的那一個）
    Show { file: Option<PathBuf> },
    /// 用模型檔預測：只需要這個檔和資料庫裡最新一天的資料
    Run {
        file: Option<PathBuf>,
        /// 印成 JSON（全部的股票、全部的天數）
        #[arg(long)]
        json: bool,
    },
}

fn now() -> String {
    Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區")).format("%Y-%m-%d %H:%M").to_string()
}

pub fn run(db: &Path, dir: &Path, cmd: ModelCommand) -> Result<()> {
    let t0 = Instant::now();
    // 留兩個執行緒給網站和同時在跑的書庫閉環
    let threads = std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).max(1);
    let here = |file: Option<PathBuf>| file.unwrap_or_else(|| dir.join(modelfile::FILE));
    match cmd {
        ModelCommand::Make => {
            let f = modelfile::make(db, dir, &now(), threads)?;
            let mb = std::fs::metadata(here(None))?.len() as f64 / (1024.0 * 1024.0);
            println!("股市預測模型檔：資料到 {}，{} 檔股票、大盤 {} 個天數，{mb:.0} MB；重新讀進來算一次，和網站上的一樣（{:.0} 秒）", f.as_of, f.stocks.len(), f.market.len(), t0.elapsed().as_secs_f64());
        }
        ModelCommand::Show { file } => {
            let path = here(file);
            let c = modelfile::card(&path)?.with_context(|| format!("還沒有模型檔 {}，先執行：fincial model make", path.display()))?;
            println!("{}", serde_json::to_string_pretty(&c)?);
        }
        ModelCommand::Run { file, json } => {
            let f = ModelFile::load(&here(file))?.predict(db, &now(), threads)?;
            if json {
                println!("{}", serde_json::to_string(&f)?);
            } else {
                modelfile::report(&f).iter().for_each(|l| println!("{l}"));
            }
        }
    }
    Ok(())
}

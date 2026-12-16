//! `fincial warrants`：權證組合（ml/warrants.py 的 Rust 版，2026-12-15 起）。抓證交所、櫃買中心的資料（fincial-data 的 twse.rs），
//! 篩選、算機率、記報價和紙上交易（fincial-app 的 warrantjob），寫資料庫旁的 warrants_top.json、warrants_by_stock.json。

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use fincial_app::warrantjob::{self as wj, job};
use fincial_data::twse::{self, Twse};
use serde_json::Value;

struct Net(Twse);

impl job::Source for Net {
    async fn basic(&self, ex: &str) -> Result<Vec<Value>, String> {
        self.0.get_list(if ex == "otc" { twse::BASIC_OTC } else { twse::BASIC_TSE }, 180).await
    }

    async fn mi_index(&self, date: &str, kind: &str, timeout_secs: u64) -> Result<Value, String> {
        self.0.mi_index(date, kind, timeout_secs).await
    }

    async fn tpex_issue(&self) -> Result<Vec<Value>, String> {
        self.0.get_list(twse::TPEX_ISSUE, 180).await
    }

    async fn tpex_daily(&self) -> Result<Vec<Value>, String> {
        self.0.get_list(twse::TPEX_DAILY, 180).await
    }

    async fn tpex_close(&self) -> Result<Vec<Value>, String> {
        self.0.get_list(twse::TPEX_CLOSE, 180).await
    }

    async fn mis(&self, channels: &[String]) -> Result<Vec<Value>, String> {
        self.0.mis(channels).await
    }

    async fn pause(&self, secs: u64) {
        tokio::time::sleep(Duration::from_secs(secs)).await;
    }
}

pub async fn run(db: &Path, cached: bool, relist: bool, dir: Option<PathBuf>, dry_run: bool, any_date: bool) -> Result<()> {
    let t0 = Instant::now();
    let dir = dir.unwrap_or_else(|| db.parent().map_or_else(|| PathBuf::from("."), PathBuf::from));
    let mut say = |s: &str| println!("{s}");
    if cached {
        let mut lines = Vec::new();
        let done = wj::run_cached(db, &dir, &mut lines)?;
        lines.iter().for_each(|l| say(l));
        if done.is_none() {
            bail!("沒有上次的暫存（{}），先跑一次每天的流程", dir.join(wj::CACHE).display());
        }
        say(&format!("已寫入 {}", dir.join(wj::OUT).display()));
    } else {
        let src = Net(Twse::new().map_err(|e| anyhow!(e))?);
        let o = job::Opts { dir, dry_run, any_date, today: crate::taiwan_today() };
        if relist {
            job::run_relist(&src, db, &o, &mut say).await?;
        } else {
            job::run_live(&src, db, &o, &mut say).await?;
        }
    }
    println!("權證組合：{:.0} 秒", t0.elapsed().as_secs_f64());
    Ok(())
}

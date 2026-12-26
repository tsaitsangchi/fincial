//! `fincial warrants`：權證組合（ml/warrants.py 的 Rust 版，2026-12-15 起）。抓證交所、櫃買中心的資料（fincial-data 的 twse.rs），
//! 篩選、算機率、記報價和紙上交易（fincial-app 的 warrantjob），寫資料庫旁的 warrants_top.json、warrants_by_stock.json。

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use fincial_app::warrantjob::{self as wj, job};
use fincial_data::official::{self, Kind, Market};
use fincial_data::twse::{self, Twse};
use serde_json::Value;

struct Net(Twse);

impl job::Source for Net {
    async fn basic(&self, ex: &str) -> Result<Vec<Value>, String> {
        self.0.get_list(if ex == "otc" { twse::BASIC_OTC } else { twse::BASIC_TSE }, 180).await
    }

    async fn mi_index(&self, date: &str, kind: &str, timeout_secs: u64) -> Result<Value, String> {
        // 上市股票、ETF 的收盤價：授權給政府資料開放平臺的表（只有最新一天，不是那一天的不用）
        if kind == "ALLBUT0999" {
            let page = self.0.get_page(official::url(Kind::Price, Market::Twse).expect("有授權的表"), timeout_secs).await?;
            return closes(&page.body, date);
        }
        self.0.mi_index(date, kind, timeout_secs).await
    }

    async fn tpex_issue(&self) -> Result<Vec<Value>, String> {
        self.0.get_list(twse::TPEX_ISSUE, 180).await
    }

    async fn tpex_daily(&self) -> Result<Vec<Value>, String> {
        table(&self.0.get_page(twse::TPEX_WARRANTS, 180).await?.body, &[("資料日期", "Date"), ("代號", "Code"), ("成交量", "TradeVol."), ("收市價", "Close")])
    }

    async fn tpex_close(&self) -> Result<Vec<Value>, String> {
        tokio::time::sleep(Duration::from_secs(3)).await;
        let page = self.0.get_page(official::url(Kind::Price, Market::Tpex).expect("有授權的表"), 180).await?;
        table(&page.body, &[("資料日期", "Date"), ("代號", "SecuritiesCompanyCode"), ("收盤", "Close"), ("最後買價", "LatestBidPrice"), ("最後賣價", "LatesAskPrice")])
    }

    async fn mis(&self, channels: &[String]) -> Result<Vec<Value>, String> {
        self.0.mis(channels).await
    }

    async fn pause(&self, secs: u64) {
        tokio::time::sleep(Duration::from_secs(secs)).await;
    }
}

/// 櫃買中心授權給政府資料開放平臺的表（CSV，當天晚上就有）→ 和它的公開介面一樣的一列一個物件（中文欄位換成公開介面的名字）
fn table(csv: &str, names: &[(&str, &str)]) -> Result<Vec<Value>, String> {
    let rows = fincial_core::csv::rows(csv);
    let head = rows.first().ok_or("網站回了空的內容")?;
    let at = names.iter().map(|(zh, en)| head.iter().position(|h| h.trim() == *zh).map(|i| (i, *en)).ok_or_else(|| format!("欄位變了：找不到「{zh}」"))).collect::<Result<Vec<_>, _>>()?;
    Ok(rows[1..].iter().filter(|r| r.len() == head.len()).map(|r| at.iter().map(|&(i, en)| (en.to_string(), Value::from(r[i].as_str()))).collect()).collect())
}

/// 上市日成交資訊（CSV）→ 和每日收盤行情一樣的表（代號、收盤價）
fn closes(csv: &str, date: &str) -> Result<Value, String> {
    let rows = fincial_core::csv::rows(csv);
    let head = rows.first().ok_or("網站回了空的內容")?;
    let at = |name: &str| head.iter().position(|h| h == name).ok_or_else(|| format!("欄位變了：找不到「{name}」"));
    let (day, code, close) = (at("日期")?, at("證券代號")?, at("收盤價")?);
    let want = wj::official::roc_str(date);
    if rows.get(1).and_then(|r| r.get(day)) != Some(&want) {
        return Err(format!("公開的表不是 {date} 的"));
    }
    let data: Vec<_> = rows[1..].iter().filter(|r| r.len() == head.len()).map(|r| [&r[code], &r[close]]).collect();
    Ok(serde_json::json!({"tables": [{"fields": ["證券代號", "收盤價"], "data": data}]}))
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn otc_tables_keep_the_names_the_rest_expects() {
        let day = "\u{feff}資料日期,代號,名稱,開市價,收市價,成交量,標的代號\r\n\"1151224\",\"72572U\",\"甲\",\"0.20\",\"0.23\",\"730000\",\"6510\"\r\n\"1151224\",\"72692U\",\"乙\",\"\",\"\",\"0\",\"5274\"\r\n";
        let close = "資料日期,代號,名稱,收盤,最後買價,最後賣價\r\n\"1151224\",\"72572U\",\"甲\",\"0.23\",\"0.22\",\"0.24\"\r\n\"1151224\",\"3105\",\"丙\",\"500.0\",\"499.5\",\"500.0\"\r\n";
        let day = table(day, &[("資料日期", "Date"), ("代號", "Code"), ("成交量", "TradeVol."), ("收市價", "Close")]).unwrap();
        let close = table(close, &[("資料日期", "Date"), ("代號", "SecuritiesCompanyCode"), ("收盤", "Close"), ("最後買價", "LatestBidPrice"), ("最後賣價", "LatesAskPrice")]).unwrap();
        let mut lines = Vec::new();
        let (off, quoted) = wj::official::official_close("2026-12-24", &[], Some(&day), &close, &mut lines);
        assert!(quoted && lines.is_empty() && off.len() == 2, "{lines:?}");
        assert_eq!((off["72572U"].bid, off["72572U"].ask, off["72572U"].volume, off["72572U"].close), (Some(0.22), Some(0.24), Some(730.0), Some(0.23)));
        assert_eq!((off["72692U"].bid, off["72692U"].volume, off["72692U"].close), (None, Some(0.0), None));
        assert!(table("<html>維護中</html>", &[("代號", "Code")]).is_err());
    }

    #[test]
    fn listed_closes_come_from_the_open_table_of_that_day() {
        let csv = "日期,證券代號,證券名稱,成交股數,收盤價,漲跌價差\r\n\"1151224\",\"2330\",\"台積電\",\"14879244\",\"2120.00\",\"55.0000\"\r\n\"1151224\",\"0050\",\"元大台灣50\",\"1\",\"\",\"0\"\r\n";
        let v = closes(csv, "2026-12-24").unwrap();
        let got = wj::official::under_close("2026-12-24", Some(&wj::official::tables(&v)), &[], None);
        assert_eq!(got.into_iter().collect::<Vec<_>>(), [("2330".to_string(), 2120.0)], "沒有成交的沒有收盤價");
        assert!(closes(csv, "2026-12-23").unwrap_err().contains("不是 2026-12-23"));
        assert!(closes("<html>", "2026-12-24").is_err());
    }
}

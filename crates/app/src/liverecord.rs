//! 每晚把「無法重做」的實際紀錄另外存一份到 WSL 以外的資料夾（`ml/export_live_record.py` 的 Rust 版，2026-12-17）。
//!
//! 資料庫的完整備份（`fincial backup`）和資料庫放在同一顆 WSL 虛擬硬碟，WSL 壞掉時會一起不見。市場資料可以重新從
//! FinMind 下載，但上線後每天記下的東西無法重做（事後重算等於看過答案），所以另外存一份：預測對帳、燈號、紙上交易、
//! 權證報價與權證紙上交易、實際結果檢討的存檔、風險模型每天的預測（不含可以重算的回測）與模型規格。
//!
//! 設定（不放進 git）：資料庫旁的 `live_backup.json`，例如 `{"dir": "/mnt/c/Users/<帳號>/Documents/fincial-backup", "keep": 7}`。
//! 輸出：`<dir>/fincial_live_record_YYYY-MM-DD.db.gz`（SQLite，gzip 壓縮），保留最近 keep 份；另寫一份 讀我.txt。

use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;
use flate2::{Compression, write::GzEncoder};
use rusqlite::{Connection, OptionalExtension};
use serde_json::Value;

use crate::stockthink::store::DB_FILE;

/// 資料庫旁的設定檔
pub const CONFIG: &str = "live_backup.json";
pub const PREFIX: &str = "fincial_live_record_";
/// （表格, 篩選條件）：只存無法重做的部分
pub const TABLES: [(&str, &str); 18] = [
    ("prediction_log", ""),
    ("light_log", ""),
    ("turn_curve_log", ""),
    ("stock_rank_log", ""),
    ("stock_rank_shadow_log", ""),
    ("stock_rank_think_log", ""),
    ("stock_rank_core_log", ""),
    ("market_light_log", ""),
    ("live_review_snapshots", ""),
    ("paper_strategies", ""),
    ("paper_signals", ""),
    ("paper_lots", ""),
    ("paper_status", ""),
    ("warrant_quotes", ""),
    ("warrant_paper", ""),
    ("warrant_dir_paper", ""),
    ("risk_predictions", "WHERE model_version != 'risk-v1-walkforward'"),
    ("risk_models", ""),
];
/// 讀我.txt（和 Python 版一字不差；{today}、{keep} 會換掉）
const README: &str = "這個資料夾是 fincial 每晚自動存的「實際紀錄」備份（{today} 更新）。\n\n裡面是每天記下、事後無法重做的資料：預測對帳、大盤與個股燈號、每檔接下來 30 天每一天的轉向機會、紙上交易、權證報價與權證紙上交易、\n實際結果檢討的存檔、風險模型每天的預測。市場資料不在這裡（可以重新從 FinMind 下載）。\n\n每個檔案是一天的完整快照（SQLite 資料庫，用 gzip 壓縮），只保留最近 {keep} 份；用最新的一份就好。\n還原：解壓縮後，把裡面的表格放回 fincial 的資料庫（data/fincial.db），需要時請 Claude 協助。\n";

/// 讀我.txt 的內容
pub fn readme(today: NaiveDate, keep: usize) -> String {
    README.replace("{today}", &today.to_string()).replace("{keep}", &keep.to_string())
}

/// 設定：存到哪裡、留幾份
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub dir: PathBuf,
    pub keep: usize,
}

/// 讀設定；沒有設定檔時是 None（略過備份）
pub fn read_config(path: &Path) -> Result<Option<Config>> {
    if !path.exists() {
        return Ok(None);
    }
    let text = fs::read_to_string(path).with_context(|| format!("讀不了 {}", path.display()))?;
    let v: Value = serde_json::from_str(&text).with_context(|| format!("{} 不是 JSON", path.display()))?;
    let dir = v.get("dir").and_then(Value::as_str).with_context(|| format!("{} 少了 dir", path.display()))?;
    let keep = match v.get("keep") {
        None => Some(7),
        Some(Value::Number(n)) => n.as_u64().map(|k| k as usize).or_else(|| n.as_f64().filter(|f| *f >= 0.0).map(|f| f as usize)),
        Some(Value::String(s)) => s.trim().parse().ok(),
        Some(_) => None,
    }
    .with_context(|| format!("{} 的 keep 看不懂", path.display()))?;
    Ok(Some(Config { dir: PathBuf::from(dir), keep }))
}

/// 備份的結果
#[derive(Debug)]
pub struct Report {
    pub out: PathBuf,
    pub bytes: u64,
    /// 刪掉幾份舊的
    pub removed: usize,
    /// 每個表存了幾列（照 TABLES 的順序；資料庫沒有的表不列）
    pub counts: Vec<(String, i64)>,
}

/// 暫存資料夾：用完（或出錯）就刪
struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Result<Self> {
        let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
        let p = std::env::temp_dir().join(format!("fincial-live-record-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&p).with_context(|| format!("建不了暫存資料夾 {}", p.display()))?;
        Ok(TempDir(p))
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// 把 db 裡無法重做的表存成 dest/fincial_live_record_<today>.db.gz，只留最近 keep 份，寫 讀我.txt
pub fn export(db: &Path, dest: &Path, keep: usize, today: NaiveDate) -> Result<Report> {
    fs::create_dir_all(dest).with_context(|| format!("建不了 {}", dest.display()))?;
    let src = db.canonicalize().with_context(|| format!("找不到資料庫 {}", db.display()))?;
    let tmp = TempDir::new()?;
    let file = tmp.0.join("live_record.db");
    let mut counts = Vec::new();
    {
        let con = Connection::open(&file).with_context(|| format!("開不了 {}", file.display()))?;
        con.execute("ATTACH DATABASE ?1 AS src", [format!("file:{}?mode=ro", src.display())]).context("接不上資料庫")?;
        con.execute_batch("BEGIN")?;
        for (table, filter) in TABLES {
            let sql: Option<String> = con
                .query_row("SELECT sql FROM src.sqlite_master WHERE type = 'table' AND name = ?1", [table], |r| r.get(0))
                .optional()?;
            let Some(sql) = sql else { continue };
            con.execute_batch(&sql).with_context(|| format!("建不了表 {table}"))?;
            con.execute(&format!("INSERT INTO main.{table} SELECT * FROM src.{table} {filter}"), []).with_context(|| format!("複製不了 {table}"))?;
            counts.push((table.to_string(), con.query_row(&format!("SELECT COUNT(*) FROM main.{table}"), [], |r| r.get(0))?));
        }
        con.execute_batch("COMMIT")?;
        con.execute_batch("DETACH DATABASE src")?;
        // 核心 AI 自己寫的每一代公式、每一個決定（stock_think.db 裡其他的都能從市場資料重算）
        let think = src.with_file_name(DB_FILE);
        if think.exists() {
            con.execute("ATTACH DATABASE ?1 AS think", [format!("file:{}?mode=ro", think.display())]).context("接不上自己寫公式的資料庫")?;
            for (table, filter) in [("gens", ""), ("decisions", ""), ("nights", ""), ("meta", "WHERE key IN ('uses', 'clues', 'tried', 'learned')")] {
                con.execute_batch(&format!("CREATE TABLE think_{table} AS SELECT * FROM think.{table} {filter}")).with_context(|| format!("複製不了 think_{table}"))?;
                counts.push((format!("think_{table}"), con.query_row(&format!("SELECT COUNT(*) FROM main.think_{table}"), [], |r| r.get(0))?));
            }
            con.execute_batch("DETACH DATABASE think")?;
        }
        con.execute_batch("VACUUM")?;
        let ok: String = con.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if ok != "ok" {
            bail!("匯出的資料庫檢查失敗：{ok}");
        }
    }
    // 先寫到暫存檔再改名：寫到一半斷掉也不會留下壞掉的備份
    let out = dest.join(format!("{PREFIX}{today}.db.gz"));
    let part = dest.join(format!("{PREFIX}{today}.db.gz.part"));
    {
        let mut f = fs::File::open(&file)?;
        let g = fs::File::create(&part).with_context(|| format!("寫不進 {}", part.display()))?;
        let mut enc = GzEncoder::new(g, Compression::new(6));
        io::copy(&mut f, &mut enc)?;
        enc.finish()?.sync_all()?;
    }
    fs::rename(&part, &out).with_context(|| format!("改不了名 {}", out.display()))?;
    // 照檔名（日期）排序，留最後 keep 份；keep 是 0 時和 Python 的 [:-0] 一樣不刪
    let mut old: Vec<PathBuf> = fs::read_dir(dest)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(PREFIX) && n.ends_with(".db.gz")))
        .collect();
    old.sort();
    let n_old = if keep == 0 { 0 } else { old.len().saturating_sub(keep) };
    for p in &old[..n_old] {
        fs::remove_file(p).with_context(|| format!("刪不了 {}", p.display()))?;
    }
    fs::write(dest.join("讀我.txt"), readme(today, keep)).context("寫不進 讀我.txt")?;
    let bytes = fs::metadata(&out)?.len();
    Ok(Report { out, bytes, removed: n_old, counts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Read;

    #[test]
    fn exports_only_live_rows_keeps_the_newest_and_writes_the_readme() {
        let base = std::env::temp_dir().join(format!("fincial-liverecord-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let db = base.join("src.db");
        {
            let c = Connection::open(&db).unwrap();
            c.execute_batch(
                "CREATE TABLE risk_predictions (model_version TEXT, stock_id TEXT, v REAL);
                 INSERT INTO risk_predictions VALUES ('risk-v1', '2330', 0.1), ('risk-v1-walkforward', '2330', 0.2), ('ai-vol-v1', '2317', 0.3);
                 CREATE TABLE light_log (date TEXT, light TEXT);
                 INSERT INTO light_log VALUES ('2026-12-17', '紅');
                 CREATE TABLE daily_bars (stock_id TEXT, close REAL);
                 INSERT INTO daily_bars VALUES ('2330', 1.0);",
            )
            .unwrap();
        }
        // 自己寫公式的資料庫：每一代、每個決定要存；線索的格子、想過的公式能重算，不存
        Connection::open(base.join(DB_FILE))
            .unwrap()
            .execute_batch(
                "CREATE TABLE meta (key TEXT, value TEXT);
                 INSERT INTO meta VALUES ('uses', '[]'), ('scratch', 'x');
                 CREATE TABLE gens (n INTEGER); INSERT INTO gens VALUES (1), (2);
                 CREATE TABLE decisions (d TEXT); CREATE TABLE nights (d TEXT);
                 CREATE TABLE clues (x BLOB); INSERT INTO clues VALUES (x'00');",
            )
            .unwrap();
        let dest = base.join("backup");
        fs::create_dir_all(&dest).unwrap();
        for day in ["2026-12-10", "2026-12-11", "2026-12-12"] {
            fs::write(dest.join(format!("{PREFIX}{day}.db.gz")), b"old").unwrap();
        }
        let today = NaiveDate::from_ymd_opt(2026, 12, 17).unwrap();
        let r = export(&db, &dest, 2, today).unwrap();
        let want = [("light_log", 1), ("risk_predictions", 2), ("think_gens", 2), ("think_decisions", 0), ("think_nights", 0), ("think_meta", 1)];
        assert_eq!(r.counts, want.map(|(t, n)| (t.to_string(), n)));
        assert_eq!(r.removed, 2);
        let mut left: Vec<String> = fs::read_dir(&dest).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        left.sort();
        assert_eq!(left, vec!["fincial_live_record_2026-12-12.db.gz", "fincial_live_record_2026-12-17.db.gz", "讀我.txt"]);
        let readme = fs::read_to_string(dest.join("讀我.txt")).unwrap();
        assert!(readme.contains("（2026-12-17 更新）") && readme.contains("只保留最近 2 份") && readme.ends_with("需要時請 Claude 協助。\n"));
        // 解壓縮回來：回測的那列沒有存，市場資料沒有存
        let mut raw = Vec::new();
        flate2::read::GzDecoder::new(fs::File::open(&r.out).unwrap()).read_to_end(&mut raw).unwrap();
        let back = base.join("back.db");
        fs::write(&back, raw).unwrap();
        let c = Connection::open(&back).unwrap();
        let mv: Vec<String> = c.prepare("SELECT model_version FROM risk_predictions ORDER BY rowid").unwrap().query_map([], |r| r.get(0)).unwrap().map(Result::unwrap).collect();
        assert_eq!(mv, vec!["risk-v1", "ai-vol-v1"]);
        let tables: i64 = c.query_row("SELECT COUNT(*) FROM sqlite_master WHERE name IN ('daily_bars', 'think_clues')", [], |r| r.get(0)).unwrap();
        assert_eq!(tables, 0);
        // 設定檔
        let cfg = base.join(CONFIG);
        assert_eq!(read_config(&cfg).unwrap(), None);
        fs::write(&cfg, r#"{"dir": "/x/y"}"#).unwrap();
        assert_eq!(read_config(&cfg).unwrap(), Some(Config { dir: PathBuf::from("/x/y"), keep: 7 }));
        fs::write(&cfg, r#"{"dir": "/x/y", "keep": 3}"#).unwrap();
        assert_eq!(read_config(&cfg).unwrap().unwrap().keep, 3);
        let _ = fs::remove_dir_all(&base);
    }
}

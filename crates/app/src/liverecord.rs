//! 每晚把「無法重做」的實際紀錄另外存一份到 WSL 以外的資料夾（`ml/export_live_record.py` 的 Rust 版，2026-12-17）。
//!
//! 資料庫的完整備份（`fincial backup`）和資料庫放在同一顆 WSL 虛擬硬碟，WSL 壞掉時會一起不見。市場資料可以重新從
//! FinMind 下載，但上線後每天記下的東西無法重做（事後重算等於看過答案），所以另外存一份：預測對帳、燈號、紙上交易、
//! 權證報價與權證紙上交易、實際結果檢討的存檔、風險模型每天的預測（不含可以重算的回測）與模型規格。
//! 2026-12-26 起多存兩種：考試的帳本、白話題、讀書的核心 AI（[`FILES`]）；官方只公布最新一天、過了就抓不回來的表（一個月一個檔，
//! 只存一份、不刪，見 [`MONTHLY`]）。
//!
//! 設定（不放進 git）：資料庫旁的 `live_backup.json`，例如 `{"dir": "/mnt/c/Users/<帳號>/Documents/fincial-backup", "keep": 7}`。
//! 輸出：`<dir>/fincial_live_record_YYYY-MM-DD.db.gz`（SQLite，gzip 壓縮），保留最近 keep 份；另寫一份 讀我.txt。
//! 這個資料夾如果和 WSL 在同一顆硬碟，只防 WSL 壞掉，不防硬碟壞掉。

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use flate2::{Compression, read::GzDecoder, write::GzEncoder};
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
/// 不在資料庫裡、重做不出來的小檔：考試的帳本、一般人說法的題目、讀書的核心 AI 和它的第二層
pub const FILES: [&str; 4] = ["trials.jsonl", "library_people.json", "library_loop.json", "library_mind/mind.json"];
/// 官方只公布最新一天的表（extra.db）：`<dir>/fincial_one_day_tables_YYYY-MM.db.gz`
pub const MONTHLY: &str = "fincial_one_day_tables_";
const ONE_DAY: [&str; 2] = ["snaps", "holders"];
/// 讀我.txt（{today}、{keep} 會換掉）
const README: &str = "這個資料夾是 fincial 每晚自動存的「實際紀錄」備份（{today} 更新）。\n\n裡面是每天記下、事後無法重做的資料：預測對帳、大盤與個股燈號、每檔接下來 30 天每一天的轉向機會、紙上交易、權證報價與權證紙上交易、\n實際結果檢討的存檔、風險模型每天的預測、考試的帳本、白話題、讀書的核心 AI。市場資料不在這裡（可以重新從 FinMind 下載）。\n\n每個檔案是一天的完整快照（SQLite 資料庫，用 gzip 壓縮），只保留最近 {keep} 份；用最新的一份就好。\nfincial_one_day_tables_年-月.db.gz 是官方只公布最新一天、過了就抓不回來的表，一個月一個檔，不會刪。\n還原：解壓縮後，把裡面的表格放回 fincial 的資料庫（data/fincial.db），需要時請 Claude 協助。\n";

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
    /// 這次寫的「只公布最新一天的表」：哪個月、幾個位元組
    pub months: Vec<(String, u64)>,
}

/// 整個檔壓縮成 `to`（gzip）。先寫暫存檔、讀回來長度和檢查碼都對才改名，寫到一半斷掉不會留下壞掉的備份；回傳壓縮後幾個位元組
pub fn gzip(from: &Path, to: &Path, level: u32) -> Result<u64> {
    let mut part = to.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);
    let work = || -> Result<()> {
        let mut enc = GzEncoder::new(BufWriter::new(File::create(&part).with_context(|| format!("寫不進 {}", part.display()))?), Compression::new(level));
        let size = io::copy(&mut BufReader::with_capacity(1 << 20, File::open(from)?), &mut enc)?;
        enc.finish()?.into_inner().map_err(io::IntoInnerError::into_error)?.sync_all()?;
        let back = io::copy(&mut GzDecoder::new(BufReader::with_capacity(1 << 20, File::open(&part)?)), &mut io::sink()).context("壓縮檔讀不回來")?;
        ensure!(back == size, "壓縮檔讀回來少了：{back} / {size}");
        fs::rename(&part, to).with_context(|| format!("改不了名 {}", to.display()))
    };
    let done = work();
    if done.is_err() {
        let _ = fs::remove_file(&part);
    }
    done?;
    Ok(fs::metadata(to)?.len())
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
        let kept: Vec<(&str, Vec<u8>)> = FILES.iter().filter_map(|n| Some((*n, fs::read(src.with_file_name(n)).ok()?))).collect();
        if !kept.is_empty() {
            con.execute_batch("CREATE TABLE files (name TEXT PRIMARY KEY, body BLOB NOT NULL)")?;
            for (name, body) in &kept {
                con.execute("INSERT INTO files VALUES (?1, ?2)", rusqlite::params![name, body])?;
            }
            counts.push(("files".into(), i64::try_from(kept.len())?));
        }
        con.execute_batch("VACUUM")?;
        let ok: String = con.query_row("PRAGMA integrity_check", [], |r| r.get(0))?;
        if ok != "ok" {
            bail!("匯出的資料庫檢查失敗：{ok}");
        }
    }
    let out = dest.join(format!("{PREFIX}{today}.db.gz"));
    let bytes = gzip(&file, &out, 6)?;
    let months = one_day_tables(&src.with_file_name(crate::extra::DB_FILE), &tmp.0, dest, today)?;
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
    Ok(Report { out, bytes, removed: n_old, counts, months })
}

/// 官方只公布最新一天的表，一個月存一個檔：這個月和上個月的每晚重寫（還會多出幾天），更早的存過就不動
fn one_day_tables(extra: &Path, tmp: &Path, dest: &Path, today: NaiveDate) -> Result<Vec<(String, u64)>> {
    if !extra.exists() {
        return Ok(Vec::new());
    }
    let first = |d: NaiveDate| d.with_day(1).expect("每個月都有 1 號");
    let this = first(today);
    let last = first(this.pred_opt().context("日期")?);
    let con = Connection::open(tmp.join("one_day.db"))?;
    con.execute("ATTACH DATABASE ?1 AS x", [format!("file:{}?mode=ro", extra.display())]).context("接不上只公布最新一天的表")?;
    let have = |t: &str| con.query_row("SELECT COUNT(*) FROM x.sqlite_master WHERE type = 'table' AND name = ?1", [t], |r| r.get::<_, i64>(0)).map(|n| n > 0);
    let mut tables = Vec::new();
    for t in ONE_DAY {
        if have(t)? {
            tables.push(t);
        }
    }
    let mut months: BTreeSet<NaiveDate> = BTreeSet::new();
    for t in &tables {
        for day in con.prepare(&format!("SELECT DISTINCT day FROM x.{t}"))?.query_map([], |r| r.get::<_, i32>(0))? {
            months.extend(NaiveDate::from_num_days_from_ce_opt(day?).map(first));
        }
    }
    let mut out = Vec::new();
    for m in months {
        let name = m.format("%Y-%m").to_string();
        let to = dest.join(format!("{MONTHLY}{name}.db.gz"));
        if to.exists() && m < last {
            continue;
        }
        let (a, b) = (m.num_days_from_ce(), (m + chrono::Months::new(1)).num_days_from_ce());
        let one = tmp.join(format!("{name}.db"));
        {
            let c = Connection::open(&one)?;
            c.execute("ATTACH DATABASE ?1 AS x", [format!("file:{}?mode=ro", extra.display())])?;
            for t in &tables {
                c.execute_batch(&format!("CREATE TABLE {t} AS SELECT * FROM x.{t} WHERE day >= {a} AND day < {b}"))?;
            }
        }
        out.push((name, gzip(&one, &to, 6)?));
        fs::remove_file(&one)?;
    }
    Ok(out)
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
        assert_eq!((r.removed, r.months.len()), (2, 0), "沒有只公布最新一天的表就不寫");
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
        // 不在資料庫裡的小檔也存進去；沒有的不列
        fs::write(base.join("trials.jsonl"), b"{}\n").unwrap();
        fs::create_dir_all(base.join("library_mind")).unwrap();
        fs::write(base.join("library_mind/mind.json"), b"{\"generation\": 1}").unwrap();
        // 只公布最新一天的表：一個月一個檔。更早的月份存過就不動，這個月和上個月的重寫
        let day = |s: &str| s.parse::<NaiveDate>().unwrap().num_days_from_ce();
        let extra = Connection::open(base.join(crate::extra::DB_FILE)).unwrap();
        extra.execute_batch("CREATE TABLE snaps (name TEXT, day INTEGER, body BLOB); CREATE TABLE holders (stock INTEGER, day INTEGER)").unwrap();
        for d in ["2026-10-30", "2026-11-30", "2026-12-01", "2026-12-17"] {
            extra.execute("INSERT INTO snaps VALUES ('甲', ?1, x'01')", [day(d)]).unwrap();
        }
        extra.execute("INSERT INTO holders VALUES (2330, ?1)", [day("2026-12-11")]).unwrap();
        drop(extra);
        let r = export(&db, &dest, 2, today).unwrap();
        assert_eq!(r.counts.last(), Some(&("files".to_string(), 2)));
        assert_eq!(r.months.iter().map(|m| m.0.as_str()).collect::<Vec<_>>(), ["2026-10", "2026-11", "2026-12"]);
        let r = export(&db, &dest, 2, today).unwrap();
        assert_eq!(r.months.iter().map(|m| m.0.as_str()).collect::<Vec<_>>(), ["2026-11", "2026-12"]);
        let open = |name: &str| {
            let mut raw = Vec::new();
            GzDecoder::new(File::open(dest.join(name)).unwrap()).read_to_end(&mut raw).unwrap();
            fs::write(&back, raw).unwrap();
            Connection::open(&back).unwrap()
        };
        drop(c);
        let c = open("fincial_one_day_tables_2026-12.db.gz");
        let n = |sql: &str| c.query_row(sql, [], |r| r.get::<_, i64>(0)).unwrap();
        assert_eq!((n("SELECT COUNT(*) FROM snaps"), n("SELECT COUNT(*) FROM holders")), (2, 1), "只有 12 月的");
        let c = open("fincial_live_record_2026-12-17.db.gz");
        let body: Vec<u8> = c.query_row("SELECT body FROM files WHERE name = 'trials.jsonl'", [], |r| r.get(0)).unwrap();
        assert_eq!(body, b"{}\n");
        assert!(!fs::read_dir(&dest).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "part")), "暫存檔都收掉了");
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

//! 每晚自動讀的「可能讓個股預測更準」的官方資料（2026-12-24 使用者：「預測更準的相關資料也要自動讀」）。
//!
//! 個股期貨（未沖銷、成交、結算價、大額交易人）、注意股、處置股、庫藏股、集保戶股權分散、盤中指數和委託（[`intraday`]），
//! 全部免費公布。抓網頁在 `fincial_data::extra`、認內容在 [`parse`]；這裡存成資料庫旁的 `extra.db`：一檔一天一列、只用數字，16 年約 50 MB。
//!
//! **沒過考試以前不拿來預測**（docs/preregistration/stock_new_data.md）。

pub mod catalog;
pub mod intraday;
pub mod parse;
pub mod snaps;

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use chrono::{Datelike, NaiveDate};
use fincial_storage::{SqliteStorage, Storage};
pub use rusqlite::Connection;
use rusqlite::{OpenFlags, OptionalExtension, params};

pub use parse::{Future, FuturesDay, Large, Notice, Spell};

/// 存在資料庫旁的檔名
pub const DB_FILE: &str = "extra.db";

/// 日子都存成西元 1 年 1 月 1 日起的第幾天
const SCHEMA: &str = "
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS futures (           -- 個股期貨，單位：股（全部月份、標準和小型合計）
    stock INTEGER NOT NULL, day INTEGER NOT NULL,
    oi REAL NOT NULL, vol REAL NOT NULL, near REAL,
    buy5 REAL, sell5 REAL, buy10 REAL, sell10 REAL,      -- 大額交易人：全部
    ibuy5 REAL, isell5 REAL, ibuy10 REAL, isell10 REAL,  -- 其中的特定法人
    PRIMARY KEY (stock, day)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS notices (           -- 注意股
    stock INTEGER NOT NULL, day INTEGER NOT NULL, count INTEGER NOT NULL, up INTEGER NOT NULL, down INTEGER NOT NULL,
    PRIMARY KEY (stock, day)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS spells (            -- 處置（kind 1）、庫藏股（kind 2）：哪天知道、從哪天到哪天
    kind INTEGER NOT NULL, stock INTEGER NOT NULL, known INTEGER NOT NULL, start INTEGER NOT NULL, stop INTEGER NOT NULL, shares REAL NOT NULL,
    PRIMARY KEY (kind, stock, known)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS holders (           -- 集保戶股權分散（每週）：人數，400 張以上、1,000 張以上、10 張以下占幾成
    stock INTEGER NOT NULL, day INTEGER NOT NULL, people INTEGER NOT NULL, big REAL NOT NULL, huge REAL NOT NULL, small REAL NOT NULL,
    PRIMARY KEY (stock, day)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS codes (             -- 期貨代碼前兩碼現在是哪一檔
    code TEXT PRIMARY KEY, stock INTEGER NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS optvol (            -- 臺指選擇權的價格認為之後 5 天、20 天會震多大（年化波動取對數）、20 天的斜度（crate::marketvol）
    date TEXT PRIMARY KEY, iv5 REAL NOT NULL, iv20 REAL NOT NULL, skew REAL NOT NULL
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS done (              -- 每個來源從哪天到哪天都有（中間沒有缺）
    source TEXT PRIMARY KEY, first INTEGER NOT NULL, last INTEGER NOT NULL, read_at TEXT NOT NULL, note TEXT NOT NULL
) WITHOUT ROWID;
";

/// 來源（[`Extra::done`] 的名稱）
pub const FUTURES: &str = "個股期貨";
pub const LARGE: &str = "期貨大額交易人";
pub const NOTICES: [&str; 2] = ["注意股（上市）", "注意股（上櫃）"];
pub const DISPOSITIONS: [&str; 2] = ["處置股（上市）", "處置股（上櫃）"];
pub const BUYBACKS: [&str; 2] = ["庫藏股（上市）", "庫藏股（上櫃）"];
pub const HOLDERS: &str = "集保戶股權分散";

const DISPOSED: i64 = 1;
const BUYING: i64 = 2;

fn day(d: NaiveDate) -> i64 {
    i64::from(d.num_days_from_ce())
}

fn date(n: i64) -> NaiveDate {
    NaiveDate::from_num_days_from_ce_opt(i32::try_from(n).unwrap_or(0)).unwrap_or_default()
}

fn sid(s: &str) -> Result<i64> {
    s.parse().with_context(|| format!("代號不是數字：{s}"))
}

pub fn open(dir: &Path) -> Result<Connection> {
    let con = Connection::open(dir.join(DB_FILE)).context("無法開啟 extra.db")?;
    con.busy_timeout(Duration::from_secs(30))?;
    con.execute_batch(SCHEMA)?;
    con.execute_batch(intraday::SCHEMA)?;
    con.execute_batch(snaps::SCHEMA)?;
    con.execute_batch(catalog::SCHEMA)?;
    Ok(con)
}

/// `since` 以後的交易日（資料庫裡加權指數有的日子），照日期排
pub fn trading_days(db: &Path, since: NaiveDate) -> Result<Vec<NaiveDate>> {
    Ok(SqliteStorage::open(db)?.daily_bars("TAIEX", Some(since), None)?.iter().map(|b| b.date).collect())
}

/// 每一檔股票（含下市）的收盤價：認期貨代碼用。`since` 以後的就好
pub fn closes(db: &Path, since: NaiveDate) -> Result<HashMap<String, HashMap<NaiveDate, f64>>> {
    let store = SqliteStorage::open(db)?;
    let mut ids: Vec<String> = store.securities()?.into_iter().map(|s| s.stock_id).chain(store.delistings()?.into_iter().map(|d| d.stock_id)).filter(|id| parse::stock_id(id).is_some()).collect();
    ids.sort();
    ids.dedup();
    let mut out = HashMap::new();
    for id in ids {
        let c: HashMap<NaiveDate, f64> = store.daily_bars(&id, Some(since), None)?.iter().map(|b| (b.date, fincial_core::decimal::to_f64(b.close))).filter(|x| x.1 > 0.0).collect();
        if !c.is_empty() {
            out.insert(id, c);
        }
    }
    Ok(out)
}

/// 認得的期貨代碼（前兩碼 → 股票）
pub fn codes(con: &Connection) -> Result<HashMap<String, String>> {
    let mut q = con.prepare("SELECT code, stock FROM codes")?;
    Ok(q.query_map([], |r| Ok((r.get(0)?, format!("{:04}", r.get::<_, i64>(1)?))))?.collect::<rusqlite::Result<_>>()?)
}

/// 存期貨和大額交易人；回傳（幾檔、幾列）。大額交易人晚一點才公布時，之後再讀到會補上
pub fn save_futures(con: &mut Connection, futures: &[Future], large: &[Large], close: &HashMap<String, HashMap<NaiveDate, f64>>) -> Result<(usize, usize)> {
    let owners = parse::owners(futures, large, close, &codes(con)?);
    let rows: BTreeMap<(String, NaiveDate), FuturesDay> = parse::by_stock(futures, large, &owners);
    let tx = con.transaction()?;
    {
        let mut q = tx.prepare(
            "INSERT INTO futures VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
             ON CONFLICT (stock, day) DO UPDATE SET oi = excluded.oi, vol = excluded.vol, near = excluded.near,
             buy5 = coalesce(excluded.buy5, buy5), sell5 = coalesce(excluded.sell5, sell5), buy10 = coalesce(excluded.buy10, buy10), sell10 = coalesce(excluded.sell10, sell10),
             ibuy5 = coalesce(excluded.ibuy5, ibuy5), isell5 = coalesce(excluded.isell5, isell5), ibuy10 = coalesce(excluded.ibuy10, ibuy10), isell10 = coalesce(excluded.isell10, isell10)",
        )?;
        for ((id, d), f) in &rows {
            let (a, i) = (f.all.map(|v| v.map(Some)).unwrap_or_default(), f.institution.map(|v| v.map(Some)).unwrap_or_default());
            q.execute(params![sid(id)?, day(*d), f.open_interest, f.volume, f.near, a[0], a[1], a[2], a[3], i[0], i[1], i[2], i[3]])?;
        }
        // 每個代碼最近一季是哪一檔
        let mut last: BTreeMap<&str, (i32, &str)> = BTreeMap::new();
        for ((code, q), id) in &owners {
            let e = last.entry(code).or_insert((*q, id));
            if *q > e.0 {
                *e = (*q, id);
            }
        }
        let mut q = tx.prepare("INSERT OR REPLACE INTO codes VALUES (?1, ?2)")?;
        for (code, (_, id)) in last {
            q.execute(params![code, sid(id)?])?;
        }
    }
    tx.commit()?;
    let stocks: std::collections::BTreeSet<&String> = rows.keys().map(|k| &k.0).collect();
    Ok((stocks.len(), rows.len()))
}

pub fn save_notices(con: &mut Connection, v: &[Notice]) -> Result<()> {
    let tx = con.transaction()?;
    for n in v {
        tx.execute("INSERT OR REPLACE INTO notices VALUES (?1,?2,?3,?4,?5)", params![sid(&n.stock_id)?, day(n.date), n.count, n.up, n.down])?;
    }
    Ok(tx.commit()?)
}

fn save_spells(con: &mut Connection, kind: i64, v: &[Spell]) -> Result<()> {
    let tx = con.transaction()?;
    for s in v {
        tx.execute("INSERT OR REPLACE INTO spells VALUES (?1,?2,?3,?4,?5,?6)", params![kind, sid(&s.stock_id)?, day(s.known), day(s.from), day(s.to), s.shares])?;
    }
    Ok(tx.commit()?)
}

pub fn save_dispositions(con: &mut Connection, v: &[Spell]) -> Result<()> {
    save_spells(con, DISPOSED, v)
}

pub fn save_buybacks(con: &mut Connection, v: &[Spell]) -> Result<()> {
    save_spells(con, BUYING, v)
}

/// 集保的 CSV（資料日期,證券代號,持股分級,人數,股數,占集保庫存數比例%）；回傳（哪一週、幾檔）
pub fn save_holders(con: &mut Connection, csv: &str) -> Result<(NaiveDate, usize)> {
    // 分級：1～15 由少到多（1＝不到 1 張、2＝1～5 張、3＝5～10 張、12＝400～600 張、15＝1,000 張以上），17＝合計
    let mut by: BTreeMap<i64, [f64; 4]> = BTreeMap::new();
    let mut when = None;
    for l in csv.lines().skip(1) {
        let c: Vec<&str> = l.split(',').map(str::trim).collect();
        let (true, Some(id)) = (c.len() >= 6, c.get(1).filter(|s| s.len() == 4 && s.bytes().all(|b| b.is_ascii_digit()))) else { continue };
        let d = NaiveDate::parse_from_str(c[0], "%Y%m%d").with_context(|| format!("看不懂日期：{}", c[0]))?;
        ensure!(when.is_none_or(|w| w == d), "一個檔案裡有兩個日期");
        when = Some(d);
        let (level, people, pct): (u32, f64, f64) = (c[2].parse()?, c[3].parse()?, c[5].parse()?);
        let e = by.entry(id.parse()?).or_default();
        match level {
            17 => e[0] = people,
            12..=15 => {
                e[1] += pct;
                if level == 15 {
                    e[2] = pct;
                }
            }
            1..=3 => e[3] += pct,
            _ => {}
        }
    }
    let d = when.context("集保的檔案裡沒有股票")?;
    ensure!(by.len() >= 1500, "集保的檔案只有 {} 檔，不完整", by.len());
    let tx = con.transaction()?;
    for (id, v) in &by {
        tx.execute("INSERT OR REPLACE INTO holders VALUES (?1,?2,?3,?4,?5,?6)", params![id, day(d), v[0] as i64, v[1], v[2], v[3]])?;
    }
    tx.commit()?;
    Ok((d, by.len()))
}

/// 股權分散一週一次：隔九天以內算接得上（遇到放假會早一兩天公布）
const A_WEEK: i64 = 9;

/// 記下股權分散有哪一段：從最近一週往回數，數到中間缺了一週為止
pub fn mark_weeks(con: &Connection, at: &str, note: &str) -> Result<()> {
    let weeks: Vec<i64> = con.prepare("SELECT DISTINCT day FROM holders ORDER BY day DESC")?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    let last = *weeks.first().context("還沒有股權分散")?;
    let first = weeks.windows(2).take_while(|w| w[0] - w[1] <= A_WEEK).last().map_or(last, |w| w[1]);
    con.execute("INSERT OR REPLACE INTO done VALUES (?1,?2,?3,?4,?5)", params![HOLDERS, first, last, at, note])?;
    Ok(())
}

/// 記下一個來源讀好的一段日子；和已經有的接得上就接起來，接不上（中間有缺）就從這一段重新算
pub fn mark(con: &Connection, source: &str, first: NaiveDate, last: NaiveDate, at: &str, note: &str) -> Result<()> {
    let (mut a, mut b) = (day(first), day(last));
    if let Some((x, y)) = con.query_row("SELECT first, last FROM done WHERE source = ?1", [source], |r| Ok((r.get::<_, i64>(0)?, r.get::<_, i64>(1)?))).optional()?
        && a <= y + 1
        && x <= b + 1
    {
        (a, b) = (a.min(x), b.max(y));
    }
    con.execute("INSERT OR REPLACE INTO done VALUES (?1,?2,?3,?4,?5)", params![source, a, b, at, note])?;
    Ok(())
}

/// 一個來源有哪一段日子
pub fn span(con: &Connection, source: &str) -> Result<Option<(NaiveDate, NaiveDate)>> {
    Ok(con.query_row("SELECT first, last FROM done WHERE source = ?1", [source], |r| Ok((date(r.get(0)?), date(r.get(1)?)))).optional()?)
}

// ---------------------------------------------------------------- 拿來算線索

/// 一檔股票的全部資料
#[derive(Debug, Clone, Default)]
pub struct Extra {
    pub futures: Vec<(NaiveDate, FuturesDay)>,
    /// 期貨行情公布到哪一天（全部股票一起；當天的要隔天早上才公布）
    pub futures_to: Option<NaiveDate>,
    pub notices: Vec<(NaiveDate, u32, bool, bool)>,
    /// 處置、庫藏股：（哪天知道、從哪天、到哪天、股數）
    pub dispositions: Vec<(NaiveDate, NaiveDate, NaiveDate)>,
    pub buybacks: Vec<(NaiveDate, NaiveDate, NaiveDate, f64)>,
}

impl Extra {
    pub fn load(con: &Connection, stock_id: &str) -> Result<Self> {
        let id = sid(stock_id)?;
        let mut out = Self::default();
        let mut q = con.prepare_cached("SELECT day, oi, vol, near, buy5, sell5, buy10, sell10, ibuy5, isell5, ibuy10, isell10 FROM futures WHERE stock = ?1 ORDER BY day")?;
        let four = |r: &rusqlite::Row, i: usize| -> rusqlite::Result<Option<[f64; 4]>> {
            let v: [Option<f64>; 4] = [r.get(i)?, r.get(i + 1)?, r.get(i + 2)?, r.get(i + 3)?];
            Ok(v.iter().all(Option::is_some).then(|| v.map(Option::unwrap_or_default)))
        };
        out.futures = q
            .query_map([id], |r| Ok((date(r.get(0)?), FuturesDay { open_interest: r.get(1)?, volume: r.get(2)?, near: r.get(3)?, all: four(r, 4)?, institution: four(r, 8)? })))?
            .collect::<rusqlite::Result<_>>()?;
        out.futures_to = span(con, FUTURES)?.map(|s| s.1);
        let mut q = con.prepare_cached("SELECT day, count, up, down FROM notices WHERE stock = ?1 ORDER BY day")?;
        out.notices = q.query_map([id], |r| Ok((date(r.get(0)?), r.get(1)?, r.get(2)?, r.get(3)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut q = con.prepare_cached("SELECT kind, known, start, stop, shares FROM spells WHERE stock = ?1 ORDER BY kind, known")?;
        for r in q.query_map([id], |r| Ok((r.get::<_, i64>(0)?, date(r.get(1)?), date(r.get(2)?), date(r.get(3)?), r.get::<_, f64>(4)?)))? {
            let (kind, known, from, to, shares) = r?;
            if kind == DISPOSED {
                out.dispositions.push((known, from, to));
            } else {
                out.buybacks.push((known, from, to, shares));
            }
        }
        Ok(out)
    }

    /// 站在 `end` 收盤時知道的
    pub fn as_of(&self, end: NaiveDate) -> Self {
        Self {
            futures: self.futures.iter().filter(|x| x.0 <= end).cloned().collect(),
            futures_to: self.futures_to.map(|d| d.min(end)),
            notices: self.notices.iter().filter(|x| x.0 <= end).copied().collect(),
            dispositions: self.dispositions.iter().filter(|x| x.0 <= end).copied().collect(),
            buybacks: self.buybacks.iter().filter(|x| x.0 <= end).copied().collect(),
        }
    }
}

/// 只讀
pub fn open_read(dir: &Path) -> Result<Connection> {
    let p = dir.join(DB_FILE);
    if !p.exists() {
        bail!("沒有 {}（先跑 fincial extra）", p.display());
    }
    let con = Connection::open_with_flags(p, OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    con.busy_timeout(Duration::from_secs(10))?;
    Ok(con)
}

/// 現在有個股期貨的股票：代號 → 最近一天的成交量（換算成幾張股票），和那是哪一天。最近一天比 `as_of` 早 10 天以上就當作不知道（空的）；
/// 以前有過、已經下市的期貨不算
pub fn traded_futures(con: &Connection, as_of: NaiveDate) -> Result<(NaiveDate, HashMap<String, f64>)> {
    let day: Option<i32> = con.query_row("SELECT MAX(day) FROM futures WHERE day <= ?1", [as_of.num_days_from_ce()], |r| r.get(0))?;
    let Some(day) = day.filter(|d| as_of.num_days_from_ce() - d < 10) else { return Ok((as_of, HashMap::new())) };
    let mut st = con.prepare("SELECT stock, vol FROM futures WHERE day = ?1")?;
    let of = st.query_map([day], |r| Ok((r.get::<_, i64>(0)?.to_string(), r.get::<_, f64>(1)? / 1000.0)))?.collect::<rusqlite::Result<_>>()?;
    Ok((NaiveDate::from_num_days_from_ce_opt(day).context("日期")?, of))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn only_futures_that_still_trade_count() {
        let dir = folder("traded");
        let con = open(&dir).unwrap();
        for (stock, day, vol) in [(3149, "2016-03-31", 44_000.0), (3529, "2026-12-23", 1_000.0), (3529, "2026-12-24", 831_400.0), (2347, "2026-12-24", 0.0)] {
            con.execute("INSERT INTO futures (stock, day, oi, vol) VALUES (?1, ?2, 0, ?3)", params![stock, d(day).num_days_from_ce(), vol]).unwrap();
        }
        let (day, of) = traded_futures(&con, d("2026-12-28")).unwrap();
        assert_eq!((day, of.len(), of["3529"], of["2347"]), (d("2026-12-24"), 2, 831.4, 0.0), "下市的期貨（3149）不算");
        assert_eq!(traded_futures(&con, d("2026-12-23")).unwrap().1["3529"], 1.0, "只看得到那天以前的");
        assert!(traded_futures(&con, d("2027-02-01")).unwrap().1.is_empty(), "太久沒有更新：當作不知道");
        std::fs::remove_dir_all(dir).unwrap();
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("fincial-extra-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    /// 存進去、讀回來一樣；大額交易人晚到會補上，重讀行情不會把它蓋掉
    #[test]
    fn futures_come_back_and_late_large_traders_fill_in() {
        let dir = folder("futures");
        let mut con = open(&dir).unwrap();
        let days: Vec<NaiveDate> = d("2026-12-01").iter_days().take(8).collect();
        let close: HashMap<String, HashMap<NaiveDate, f64>> = [("1101".to_string(), days.iter().map(|x| (*x, 50.0)).collect())].into();
        let f: Vec<Future> = days.iter().map(|x| Future { date: *x, code: "DDF".into(), month: 202_612, close: None, settle: Some(50.2), volume: 3.0, open_interest: 7.0 }).collect();
        assert_eq!(save_futures(&mut con, &f, &[], &close).unwrap(), (1, 8));
        let l: Vec<Large> = [false, true].map(|i| Large { date: days[2], code: "DD".into(), mini: false, etf: false, institution: i, held: [4.0, 1.0, 5.0, 2.0], open_interest: 7.0 }).into();
        save_futures(&mut con, &f, &l, &close).unwrap();
        save_futures(&mut con, &f, &[], &close).unwrap();
        let x = Extra::load(&open_read(&dir).unwrap(), "1101").unwrap();
        assert_eq!(x.futures.len(), 8);
        assert_eq!((x.futures[2].1.open_interest, x.futures[2].1.near, x.futures[2].1.all), (14_000.0, Some(50.2), Some([8000.0, 2000.0, 10_000.0, 4000.0])));
        assert_eq!((x.futures[1].1.all, x.futures[2].1.institution), (None, Some([8000.0, 2000.0, 10_000.0, 4000.0])));
        assert_eq!(x.as_of(days[3]).futures.len(), 4);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn spells_notices_and_spans() {
        let dir = folder("spells");
        let mut con = open(&dir).unwrap();
        save_notices(&mut con, &[Notice { stock_id: "9909".into(), date: d("2026-12-01"), count: 2, up: true, down: false }]).unwrap();
        let s = Spell { stock_id: "9909".into(), known: d("2026-12-02"), from: d("2026-12-03"), to: d("2026-12-16"), shares: 0.0 };
        save_dispositions(&mut con, std::slice::from_ref(&s)).unwrap();
        save_buybacks(&mut con, &[Spell { shares: 5e6, ..s }]).unwrap();
        let x = Extra::load(&con, "9909").unwrap();
        assert_eq!((x.notices.as_slice(), x.dispositions.len(), x.buybacks[0].3), ([(d("2026-12-01"), 2, true, false)].as_slice(), 1, 5e6));
        assert!(x.as_of(d("2026-12-01")).dispositions.is_empty(), "公布以前不知道");
        mark(&con, HOLDERS, d("2026-01-01"), d("2026-03-31"), "x", "").unwrap();
        mark(&con, HOLDERS, d("2026-04-01"), d("2026-04-30"), "x", "").unwrap();
        assert_eq!(span(&con, HOLDERS).unwrap(), Some((d("2026-01-01"), d("2026-04-30"))), "接得上");
        mark(&con, HOLDERS, d("2026-06-01"), d("2026-06-30"), "x", "").unwrap();
        assert_eq!(span(&con, HOLDERS).unwrap(), Some((d("2026-06-01"), d("2026-06-30"))), "中間缺了一個月，前面的不能當成都有");
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn weekly_holders() {
        let dir = folder("holders");
        let mut con = open(&dir).unwrap();
        assert!(mark_weeks(&con, "", "").is_err(), "一週都還沒有");
        let mut csv = "資料日期,證券代號,持股分級,人數,股數,占集保庫存數比例%\n".to_string();
        for id in 1000..2600 {
            for (level, people, pct) in [(1, 10, 1.0), (3, 5, 2.0), (8, 5, 10.0), (12, 2, 7.0), (15, 1, 80.0), (16, 0, 0.0), (17, 23, 100.0)] {
                csv.push_str(&format!("20261218,{id},{level},{people},1000,{pct:.2}\n"));
            }
        }
        csv.push_str("20261218,000218,17,1,1,100.00\n");
        assert_eq!(save_holders(&mut con, &csv).unwrap(), (d("2026-12-18"), 1600));
        let v: (i64, f64, f64, f64) = con.query_row("SELECT people, big, huge, small FROM holders WHERE stock = 1001", [], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))).unwrap();
        assert_eq!(v, (23, 87.0, 80.0, 3.0));
        assert!(save_holders(&mut con, "x\n20261218,1101,17,1,1,100.00\n").is_err(), "不完整的不收");
        // 補舊的週：中間缺一週就只算缺口以後的，補上了就整段接起來
        let mut have = |w: &str, from: &str| {
            save_holders(&mut con, &csv.replace("20261218", w)).unwrap();
            mark_weeks(&con, "", "").unwrap();
            assert_eq!(span(&con, HOLDERS).unwrap(), Some((d(from), d("2026-12-24"))), "{w}");
        };
        have("20261224", "2026-12-18");
        have("20261204", "2026-12-18");
        have("20261211", "2026-12-04");
        std::fs::remove_dir_all(dir).unwrap();
    }
}

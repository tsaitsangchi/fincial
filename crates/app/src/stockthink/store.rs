//! 每晚接著學要記得的東西，放在 `data/stock_think.db`：每個考試日的原料和答案（約 850 天、500 MB，用到哪天才讀哪天，不佔記憶體）、
//! 想過的公式裡比較好的和它們每一季的成績、每一代的公式和係數、每一個決定。
//!
//! 考試日的原料是那天晚上用當時的資料算的，之後不改寫；答案 20 個交易日後才補上。

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use chrono::{Datelike, NaiveDate};
use rusqlite::{Connection, OptionalExtension, params};
use serde::Serialize;
use serde::de::DeserializeOwned;

use super::evolve::Generation;
use super::formula::Formula;
use super::learn::{Block, Session, Sums, codes, quarter};
use super::table::{Clue, Table};

pub const DB_FILE: &str = "stock_think.db";

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS days (
    date   TEXT PRIMARY KEY,
    sids   TEXT NOT NULL,      -- 名單範圍的股票，逗號隔開
    base   BLOB NOT NULL,      -- 現在核心 AI 的分數（f64）
    m      BLOB NOT NULL,      -- 平常一個月的漲跌幅度（f32）
    state  BLOB NOT NULL,      -- 大盤狀態（3 個 f32）
    cond   INTEGER NOT NULL,   -- 大盤條件（7 個位元）
    rel    BLOB,               -- 答案：20 個交易日後的漲跌 ÷ 平常幅度（f32，沒有是 NaN）
    known  BLOB,               -- 答案哪一天知道的（西元元年起第幾天，i32，沒有是 0）
    done   INTEGER NOT NULL DEFAULT 0,  -- 1 = 答案齊了，算進每個公式的成績
    made   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS clues (
    date TEXT NOT NULL,
    part INTEGER NOT NULL,     -- 第幾批線索（以後有新資料就多一批）
    x    BLOB NOT NULL,        -- 第幾個線索 × 現在、4 週前、13 週前 × 第幾檔（i16，一格 1/8000）
    PRIMARY KEY (date, part)
);
CREATE TABLE IF NOT EXISTS tried (
    mind INTEGER NOT NULL,
    seq  INTEGER NOT NULL,     -- 這一組想到的第幾個
    code TEXT NOT NULL,        -- 公式
    sums BLOB NOT NULL,        -- 每一季的成績合計（f64）
    PRIMARY KEY (mind, seq)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS gens (gen INTEGER PRIMARY KEY, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS decisions (id INTEGER PRIMARY KEY, date TEXT NOT NULL, at TEXT NOT NULL, what TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS nights (date TEXT PRIMARY KEY, body TEXT NOT NULL) WITHOUT ROWID;
";

/// 一個考試日
#[derive(Debug, Clone, PartialEq)]
pub struct Day {
    pub date: NaiveDate,
    pub sids: Vec<String>,
    pub base: Vec<f64>,
    pub m: Vec<f32>,
    pub state: [f32; 3],
    pub block: Block,
    /// 每一檔的答案；還沒有的是 None
    pub answers: Vec<Option<(f32, NaiveDate)>>,
    pub done: bool,
}

impl Day {
    pub fn new(t: Table, cond: [bool; 7]) -> Self {
        let n = t.sids.len();
        Self { date: t.date, base: t.base, m: t.m, state: t.state, block: Block { n, x: t.x, cond }, answers: vec![None; n], sids: t.sids, done: false }
    }

    pub fn session(&self) -> Option<Session> {
        Session::new(self.date, &self.block, &self.base, &self.answers)
    }
}

/// 想過、留下來的一個公式
#[derive(Debug, Clone, PartialEq)]
pub struct Kept {
    pub seq: i64,
    pub f: Formula,
    pub sums: Sums,
}

fn bytes<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}

fn read<T, const N: usize>(b: &[u8], f: impl Fn([u8; N]) -> T) -> Vec<T> {
    b.chunks_exact(N).map(|c| f(c.try_into().expect("N 個位元組"))).collect()
}

pub struct Store(pub Connection);

impl Store {
    /// 開（沒有就建一個空的）
    pub fn open(dir: &Path) -> Result<Self> {
        let p = dir.join(DB_FILE);
        let con = Connection::open(&p).with_context(|| format!("開不了 {}", p.display()))?;
        con.busy_timeout(Duration::from_secs(60))?;
        con.execute_batch(SCHEMA)?;
        Ok(Self(con))
    }

    /// 有了才開
    pub fn existing(dir: &Path) -> Result<Option<Self>> {
        if dir.join(DB_FILE).exists() { Self::open(dir).map(Some) } else { Ok(None) }
    }

    /// `f` 裡寫的要嘛全部記下來、要嘛都沒記（可以一層包一層）
    pub fn whole<T>(&self, f: impl FnOnce() -> Result<T>) -> Result<T> {
        self.0.execute_batch("SAVEPOINT whole")?;
        match f() {
            Ok(v) => {
                self.0.execute_batch("RELEASE whole")?;
                Ok(v)
            }
            Err(e) => {
                self.0.execute_batch("ROLLBACK TO whole; RELEASE whole")?;
                Err(e)
            }
        }
    }

    pub fn set<T: Serialize>(&self, key: &str, v: &T) -> Result<()> {
        self.0.execute("INSERT INTO meta (key, value) VALUES (?1, ?2) ON CONFLICT (key) DO UPDATE SET value = excluded.value", params![key, serde_json::to_string(v)?])?;
        Ok(())
    }

    pub fn get<T: DeserializeOwned>(&self, key: &str) -> Result<Option<T>> {
        let v: Option<String> = self.0.query_row("SELECT value FROM meta WHERE key = ?1", [key], |r| r.get(0)).optional()?;
        v.map(|v| serde_json::from_str(&v).with_context(|| format!("{DB_FILE} 的 {key} 讀不懂"))).transpose()
    }

    /// 可以拿來想的線索（公式裡的第幾個就是這裡的第幾個）
    pub fn clues(&self) -> Result<Vec<Clue>> {
        self.get("clues")?.context("還沒有原料（先跑 fincial stock-think import）")
    }

    /// 每個考試日，由早到晚；`done`：答案齊了沒有
    pub fn dates(&self) -> Result<Vec<(NaiveDate, bool)>> {
        let rows: Vec<(String, bool)> = self.0.prepare("SELECT date, done FROM days ORDER BY date")?.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        rows.into_iter().map(|(d, done)| Ok((d.parse()?, done))).collect()
    }

    /// `at` 那天看得到全部答案的考試日，由早到晚（和 [`Session::seen`] 一樣）
    pub fn seen(&self, at: NaiveDate) -> Result<Vec<NaiveDate>> {
        let rows: Vec<(String, Vec<u8>)> = self.0.prepare("SELECT date, known FROM days WHERE done = 1 ORDER BY date")?.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
        let mut out = Vec::with_capacity(rows.len());
        for (d, known) in rows {
            let date: NaiveDate = d.parse()?;
            let last = read(&known, i32::from_le_bytes).into_iter().max().and_then(NaiveDate::from_num_days_from_ce_opt);
            if quarter(date) + 1 < quarter(at) || last.is_some_and(|k| k < at) {
                out.push(date);
            }
        }
        Ok(out)
    }

    /// 每個考試日的大盤狀態，由早到晚（`until` 以前，不含）
    pub fn states(&self, until: NaiveDate) -> Result<Vec<[f32; 3]>> {
        let rows: Vec<Vec<u8>> = self.0.prepare("SELECT state FROM days WHERE date < ?1 ORDER BY date")?.query_map([until.to_string()], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        rows.into_iter().map(|b| read(&b, f32::from_le_bytes).try_into().ok().context("大盤狀態不是三個數字")).collect()
    }

    /// 存一個考試日；已經有的不改寫，回傳有沒有存
    pub fn put(&self, d: &Day, made: &str) -> Result<bool> {
        let n = d.sids.len();
        ensure!(d.base.len() == n && d.m.len() == n && d.answers.len() == n && d.block.n == n, "{} 的欄數對不起來", d.date);
        let cond = d.block.cond.iter().enumerate().fold(0i64, |a, (k, v)| a | i64::from(*v) << k);
        let (rel, known) = pack_answers(&d.answers);
        self.whole(|| {
            let new = self.0.execute(
                "INSERT OR IGNORE INTO days (date, sids, base, m, state, cond, rel, known, done, made) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10)",
                params![d.date.to_string(), d.sids.join(","), bytes(&d.base, f64::to_le_bytes), bytes(&d.m, f32::to_le_bytes), bytes(&d.state, f32::to_le_bytes), cond, rel, known, d.done, made],
            )?;
            if new > 0 {
                self.0.execute("INSERT OR IGNORE INTO clues (date, part, x) VALUES (?1, 0, ?2)", params![d.date.to_string(), bytes(&d.block.x, i16::to_le_bytes)])?;
            }
            Ok(new > 0)
        })
    }

    pub fn day(&self, date: NaiveDate) -> Result<Option<Day>> {
        type Row = (String, Vec<u8>, Vec<u8>, Vec<u8>, i64, Vec<u8>, Vec<u8>, bool);
        let row: Option<Row> = self
            .0
            .prepare_cached("SELECT sids, base, m, state, cond, rel, known, done FROM days WHERE date = ?1")?
            .query_row([date.to_string()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?, r.get(6)?, r.get(7)?)))
            .optional()?;
        let Some((sids, base, m, state, cond, rel, known, done)) = row else { return Ok(None) };
        let sids: Vec<String> = sids.split(',').map(str::to_string).collect();
        let n = sids.len();
        let mut x = Vec::new();
        let mut st = self.0.prepare_cached("SELECT x FROM clues WHERE date = ?1 ORDER BY part")?;
        let mut rows = st.query([date.to_string()])?;
        while let Some(r) = rows.next()? {
            x.extend(r.get_ref(0)?.as_blob()?.chunks_exact(2).map(|c| i16::from_le_bytes([c[0], c[1]])));
        }
        let (base, m) = (read(&base, f64::from_le_bytes), read(&m, f32::from_le_bytes));
        ensure!(base.len() == n && m.len() == n && x.len() % (3 * n) == 0 && !x.is_empty(), "{date} 的原料不完整");
        Ok(Some(Day {
            date,
            block: Block { n, x, cond: std::array::from_fn(|k| cond >> k & 1 == 1) },
            state: read(&state, f32::from_le_bytes).try_into().ok().context("大盤狀態不是三個數字")?,
            answers: unpack_answers(&rel, &known, n)?,
            sids,
            base,
            m,
            done,
        }))
    }

    /// 補上答案（只補原本沒有的）；`done`：齊了
    pub fn answer(&self, date: NaiveDate, answers: &[Option<(f32, NaiveDate)>], done: bool) -> Result<()> {
        let old = self.day(date)?.with_context(|| format!("沒有 {date}"))?;
        ensure!(old.answers.len() == answers.len(), "{date} 的檔數對不起來");
        let v: Vec<_> = old.answers.iter().zip(answers).map(|(a, b)| a.or(*b)).collect();
        let (rel, known) = pack_answers(&v);
        self.0.execute("UPDATE days SET rel = ?2, known = ?3, done = ?4 WHERE date = ?1", params![date.to_string(), rel, known, done])?;
        Ok(())
    }

    /// 答案齊了的考試日，一天一天交給 `f`（一次只有一天在記憶體裡）
    pub fn each(&self, dates: impl IntoIterator<Item = NaiveDate>, mut f: impl FnMut(Session)) -> Result<()> {
        for d in dates {
            if let Some(s) = self.day(d)?.and_then(|d| d.session()) {
                f(s);
            }
        }
        Ok(())
    }

    /// 某一組留下來的公式，照想到的順序
    pub fn kept(&self, mind: usize) -> Result<Vec<Kept>> {
        let mut st = self.0.prepare("SELECT seq, code, sums FROM tried WHERE mind = ?1 ORDER BY seq")?;
        let rows: Vec<(i64, String, Vec<u8>)> = st.query_map([mind as i64], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?;
        rows.into_iter().map(|(seq, code, sums)| Ok(Kept { seq, f: codes::back(serde_json::from_str(&code)?), sums: read(&sums, f64::from_le_bytes) })).collect()
    }

    /// 換掉某一組留下來的公式
    pub fn keep(&self, mind: usize, v: &[Kept]) -> Result<()> {
        self.whole(|| {
            self.0.execute("DELETE FROM tried WHERE mind = ?1", [mind as i64])?;
            let mut st = self.0.prepare("INSERT INTO tried (mind, seq, code, sums) VALUES (?1, ?2, ?3, ?4)")?;
            for k in v {
                st.execute(params![mind as i64, k.seq, serde_json::to_string(&codes::of(&k.f))?, bytes(&k.sums, f64::to_le_bytes)])?;
            }
            Ok(())
        })
    }

    pub fn gens(&self) -> Result<Vec<Generation>> {
        let rows: Vec<String> = self.0.prepare("SELECT body FROM gens ORDER BY gen")?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
        rows.iter().map(|b| serde_json::from_str(b).context("某一代讀不懂")).collect()
    }

    pub fn save(&self, g: &Generation) -> Result<()> {
        self.0.execute("INSERT INTO gens (gen, body) VALUES (?1, ?2) ON CONFLICT (gen) DO UPDATE SET body = excluded.body", params![g.number, serde_json::to_string(g)?])?;
        Ok(())
    }

    /// 記一個決定（只新增）
    pub fn decide(&self, date: NaiveDate, at: &str, what: &str) -> Result<()> {
        self.0.execute("INSERT INTO decisions (date, at, what) VALUES (?1, ?2, ?3)", params![date.to_string(), at, what])?;
        Ok(())
    }

    /// 最近的決定，新的在前
    pub fn decisions(&self, n: usize) -> Result<Vec<(String, String)>> {
        Ok(self.0.prepare("SELECT date, what FROM decisions ORDER BY id DESC LIMIT ?1")?.query_map([n as i64], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?)
    }

    pub fn night<T: DeserializeOwned>(&self, date: NaiveDate) -> Result<Option<T>> {
        let v: Option<String> = self.0.query_row("SELECT body FROM nights WHERE date = ?1", [date.to_string()], |r| r.get(0)).optional()?;
        v.map(|v| Ok(serde_json::from_str(&v)?)).transpose()
    }

    pub fn save_night<T: Serialize>(&self, date: NaiveDate, v: &T) -> Result<()> {
        self.0.execute("INSERT INTO nights (date, body) VALUES (?1, ?2) ON CONFLICT (date) DO UPDATE SET body = excluded.body", params![date.to_string(), serde_json::to_string(v)?])?;
        Ok(())
    }
}

/// 每一季算過幾天（`done` 的考試日）
pub fn per_quarter(dates: &[(NaiveDate, bool)]) -> Vec<u32> {
    let mut v = Vec::new();
    for (d, _) in dates.iter().filter(|x| x.1) {
        let q = quarter(*d);
        if v.len() <= q {
            v.resize(q + 1, 0);
        }
        v[q] += 1;
    }
    v
}

fn pack_answers(v: &[Option<(f32, NaiveDate)>]) -> (Vec<u8>, Vec<u8>) {
    (bytes(&v.iter().map(|a| a.map_or(f32::NAN, |a| a.0)).collect::<Vec<_>>(), f32::to_le_bytes), bytes(&v.iter().map(|a| a.map_or(0, |a| a.1.num_days_from_ce())).collect::<Vec<_>>(), i32::to_le_bytes))
}

fn unpack_answers(rel: &[u8], known: &[u8], n: usize) -> Result<Vec<Option<(f32, NaiveDate)>>> {
    let (rel, known) = (read(rel, f32::from_le_bytes), read(known, i32::from_le_bytes));
    ensure!(rel.len() == n && known.len() == n, "答案的檔數對不起來");
    let answer = |(r, k): (f32, i32)| if r.is_finite() && k > 0 { NaiveDate::from_num_days_from_ce_opt(k).map(|d| (r, d)) } else { None };
    Ok(rel.into_iter().zip(known).map(answer).collect())
}

#[cfg(test)]
impl Store {
    /// 測試用：放在記憶體裡
    pub(crate) fn memory() -> Self {
        let s = Self(Connection::open_in_memory().unwrap());
        s.0.execute_batch(SCHEMA).unwrap();
        s
    }

    /// 測試用：`at` 那天還看不到的考試日，答案全部倒過來
    pub(crate) fn scramble_after(&mut self, at: NaiveDate) {
        let seen = self.seen(at).unwrap();
        for (d, _) in self.dates().unwrap().into_iter().filter(|d| !seen.contains(&d.0)) {
            let v: Vec<_> = self.day(d).unwrap().unwrap().answers.into_iter().map(|a| a.map(|(r, k)| (-r, k))).collect();
            let (rel, known) = pack_answers(&v);
            self.0.execute("UPDATE days SET rel = ?2, known = ?3 WHERE date = ?1", params![d.to_string(), rel, known]).unwrap();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::learn::tests::{d, made_up};
    use super::super::table::Source;
    use super::*;

    fn day(date: &str, known: &str) -> Day {
        let (block, base, m, answers) = made_up(7, 3, d(date), d(known));
        Day { date: d(date), sids: (0..block.n).map(|k| format!("{}", 1000 + k)).collect(), base, m, state: [0.5, -1.25, 0.0], block, answers, done: false }
    }

    #[test]
    fn a_day_reads_back_the_same_and_is_never_rewritten() {
        let s = Store::memory();
        let mut a = day("2026-11-02", "2026-11-30");
        let full = a.answers.clone();
        a.answers = vec![None; 60];
        assert!(s.put(&a, "晚上").unwrap());
        assert_eq!(s.day(a.date).unwrap().unwrap(), a);
        // 再存一次不會改
        let mut other = a.clone();
        other.base[0] += 1.0;
        assert!(!s.put(&other, "").unwrap());
        assert_eq!(s.day(a.date).unwrap().unwrap().base, a.base);
        // 答案只補沒有的
        let mut some = full.clone();
        some[5] = None;
        s.answer(a.date, &some, false).unwrap();
        let mut late = full.clone();
        late[0] = Some((9.0, d("2026-12-02")));
        s.answer(a.date, &late, true).unwrap();
        let b = s.day(a.date).unwrap().unwrap();
        assert_eq!((b.answers[0], b.answers[5], b.done), (full[0], full[5], true));
        assert_eq!(s.dates().unwrap(), [(a.date, true)]);
        assert_eq!(s.states(d("2026-11-03")).unwrap(), [[0.5, -1.25, 0.0]]);
        assert!(s.states(a.date).unwrap().is_empty() && s.day(d("2026-11-03")).unwrap().is_none());
        let mut n = 0;
        s.each([a.date, d("2026-11-03")], |x| n += x.block.n).unwrap();
        assert_eq!(n, 60);
    }

    #[test]
    fn formulas_and_settings_are_kept() {
        let s = Store::memory();
        assert!(s.clues().is_err() && s.get::<bool>("on").unwrap().is_none());
        s.set("clues", &vec![Clue { name: "甲".into(), from: Source::Books }]).unwrap();
        assert_eq!(s.clues().unwrap()[0].name, "甲");
        let k = |seq: i64| Kept { seq, f: Formula { a: (2, 1), op: 3, b: (300, 5), cond: 6 }, sums: vec![0.1, -0.25, 1e-17] };
        s.keep(2, &[k(4), k(9)]).unwrap();
        s.keep(3, &[k(1)]).unwrap();
        s.keep(2, &[k(9)]).unwrap();
        assert_eq!((s.kept(2).unwrap(), s.kept(3).unwrap().len(), s.kept(0).unwrap().len()), (vec![k(9)], 1, 0));
        // 中途出錯：那一次寫的全部不算
        let failed: Result<()> = s.whole(|| {
            s.keep(2, &[k(5)])?;
            s.set("on", &true)?;
            anyhow::bail!("出錯")
        });
        assert!(failed.is_err() && s.kept(2).unwrap() == [k(9)] && s.get::<bool>("on").unwrap().is_none());
        s.decide(d("2026-12-28"), "22:50", "第 1 代").unwrap();
        s.decide(d("2026-12-29"), "22:50", "沒有換").unwrap();
        assert_eq!(s.decisions(1).unwrap(), [("2026-12-29".to_string(), "沒有換".to_string())]);
    }

    #[test]
    fn days_are_counted_by_quarter() {
        let v = [("2010-02-01", true), ("2010-03-01", true), ("2010-07-01", true), ("2010-07-08", false)].map(|(x, k)| (d(x), k));
        assert_eq!(per_quarter(&v), [2, 0, 1]);
    }
}

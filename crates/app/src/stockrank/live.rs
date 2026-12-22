//! 每晚的名單：核心 AI 把選股範圍的股票由最看好排到最不看好，前 10 檔看好、後 10 檔不看好
//! （docs/preregistration/stock_rank_ai_core.md；2026-12-22 名單的檢驗通過，使用者決定「換成核心 AI」）。
//!
//! - 每年訓練一次（[`train`]）：只用那年 1 月 1 日以前就知道的，配方、亂數、λ 和檢驗時一模一樣，存在資料庫旁的 [`MODEL_FILE`]。
//!   檔案不見、換年份、線索的欄改了就重新訓練（幾分鐘、約 2.5 GB 記憶體）。
//! - 每晚（[`run`]）只算最新一天候選池 150 檔的線索（幾秒鐘、約 300 MB），寫 [`OUT`]，並把每一檔的名次記進資料庫的
//!   `stock_rank_log`（只新增、不改寫；20 個交易日後對答案，見 crate::livereview）。
//! - 名單只說「和同一天其他股票比」：檢驗裡機會的數字沒有通過，所以這裡不寫機會；頁面上的機會和燈號照舊用形狀比對算的。

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use chrono::{Datelike, NaiveDate, NaiveDateTime};
use fincial_features::stock::FEATURE_NAMES;
use fincial_nn::batch::Net;
use fincial_nn::Act;
use fincial_storage::{SqliteStorage, Storage};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::data::{self, par, read_floats, Dataset, Fold, PanelCheck, H, LAST_KNOWN, MIN_LIBRARY, N_SHAPE, WIDTH};
use super::knn::{self, Index, DIM};
use super::lists::{MIN_STOCKS, N};
use super::model::{average, learn, neutralize, score, Ask, Recipe, FINAL_SEEDS, HIDDEN, WD};
use crate::coder::mem_available_mb;
use crate::shape;

/// 今天的排名
pub const OUT: &str = "stock_rank.json";
/// 這一年的模型：網路的權重、近鄰的圖庫
pub const MODEL_FILE: &str = "stock_rank_model.bin";
/// 名單照這個規則挑（warrants_top.json 的 directional.rule、權證紙上交易的 rule）
pub const RULE: &str = "核心 AI";
/// 排名最多可以是幾個交易日以前的（今天的沒算出來時先用上一次的；再舊就換回以前的挑法）
pub const MAX_AGE: usize = 5;
/// 訓練前至少要有這麼多可用記憶體；不夠就等（書庫閉環可能正在同時跑）
const TRAIN_MB: u64 = 3500;
const WAIT: (u32, Duration) = (120, Duration::from_secs(30));

/// 2016 年以前的資料選好、檢驗用的三個配方和 λ（data/stock_rank_ai_core.json 的 frozen）：不再改
const BASE: Recipe =
    Recipe { hidden: 2, tanh: false, lr: 1, epochs: 2, wd: 3, label_r: false, cold: 1, groups: [true, true, true, false, true, true] };
pub const RECIPES: [Recipe; 3] = [BASE, Recipe { epochs: 1, ..BASE }, Recipe { epochs: 3, ..BASE }];
pub const LAMBDA: f64 = 0.5;

/// 檢驗的結果（docs/preregistration/stock_rank_ai_core.md）：一個月後上漲的比例、平均漲跌幅。頁面和 AI 對話都讀這裡寫出去的
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tested {
    pub from: i32,
    pub to: i32,
    /// 幾個日子（每 5 個交易日一天）
    pub days: usize,
    pub all_up: f64,
    pub top_up: f64,
    pub bottom_up: f64,
    pub all_ret: f64,
    pub top_ret: f64,
    pub bottom_ret: f64,
}

pub const TESTED: Tested =
    Tested { from: 2016, to: 2026, days: 530, all_up: 0.525, top_up: 0.591, bottom_up: 0.489, all_ret: 0.0179, top_ret: 0.0251, bottom_ret: 0.0076 };
/// 最近幾年（好處比較小，對照上線以後的結果用這個）
pub const TESTED_RECENT: Tested =
    Tested { from: 2021, to: 2026, days: 285, all_up: 0.511, top_up: 0.563, bottom_up: 0.485, all_ret: 0.0208, top_ret: 0.0240, bottom_ret: 0.0098 };

// ---------------------------------------------------------------- 模型

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Head {
    /// 給哪一年用（只學那年 1 月 1 日以前就知道的）
    pub year: i32,
    pub made: String,
    /// 學了幾個例子（近鄰的圖庫也是這些）、最後一個例子是哪一天
    pub examples: usize,
    pub through: NaiveDate,
    pub recipes: Vec<Recipe>,
    pub seeds: u64,
    pub lambda: f64,
    /// 線索的欄（個股特徵的名稱、總欄數）：改了就要重新訓練
    pub features: Vec<String>,
    pub width: usize,
}

pub struct Model {
    pub head: Head,
    /// 每個配方 `seeds` 個網路（照檢驗時的順序：配方 → 亂數）
    pub nets: Vec<Net>,
    /// 近鄰的圖庫：座標、答案
    pub points: Vec<[f32; DIM]>,
    pub z: Vec<f32>,
}

const MAGIC: &[u8; 8] = b"fcrkmd01";

/// 邊讀邊寫都算一次的檢查碼（FNV-1a）：檔案寫到一半斷掉、壞掉時看得出來
struct Checked<T> {
    inner: T,
    sum: u64,
}

impl<T> Checked<T> {
    fn new(inner: T) -> Self {
        Self { inner, sum: 0xcbf2_9ce4_8422_2325 }
    }

    fn add(&mut self, b: &[u8]) {
        for x in b {
            self.sum = (self.sum ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl<W: Write> Write for Checked<W> {
    fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
        let n = self.inner.write(b)?;
        self.add(&b[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.inner.flush()
    }
}

impl<R: Read> Read for Checked<R> {
    fn read(&mut self, b: &mut [u8]) -> std::io::Result<usize> {
        let n = self.inner.read(b)?;
        self.add(&b[..n]);
        Ok(n)
    }
}

impl Model {
    /// 用整份資料（近鄰分數算好的）訓練 `year` 年的模型
    pub fn learn(data: &Dataset, year: i32, made: String, threads: usize) -> Result<Self> {
        let fold = Fold::new(data, year);
        ensure!(fold.rows.len() >= MIN_LIBRARY, "{year} 年以前的例子只有 {} 個，不夠訓練", fold.rows.len());
        let jobs: Vec<(usize, u64)> = (0..RECIPES.len()).flat_map(|r| (0..FINAL_SEEDS).map(move |k| (r, k))).collect();
        let nets = par(threads, &jobs, || Ok(()), |(), (r, k)| {
            let recipe = &RECIPES[*r];
            Ok(learn(data, &fold, recipe, HIDDEN[recipe.hidden], WD[recipe.wd], *k))
        })?;
        let through = fold.rows.iter().map(|&i| data.days[data.rows[i as usize].day as usize]).max().context("沒有例子")?;
        Ok(Self {
            head: Head {
                year,
                made,
                examples: fold.rows.len(),
                through,
                recipes: RECIPES.to_vec(),
                seeds: FINAL_SEEDS,
                lambda: LAMBDA,
                features: FEATURE_NAMES.iter().map(ToString::to_string).collect(),
                width: WIDTH,
            },
            nets,
            points: fold.rows.iter().map(|&i| knn::point(&data.shape[i as usize * N_SHAPE..][..N_SHAPE])).collect(),
            z: fold.rows.iter().map(|&i| fold.z[i as usize]).collect(),
        })
    }

    /// 可不可以給 `year` 年用：同一年、同樣的配方和線索的欄
    pub fn fits(&self, year: i32) -> bool {
        let h = &self.head;
        h.year == year
            && h.recipes == RECIPES
            && (h.seeds, h.width) == (FINAL_SEEDS, WIDTH)
            && h.lambda == LAMBDA
            && h.features.iter().map(String::as_str).eq(FEATURE_NAMES.iter().copied())
    }

    /// 先寫暫存檔再改名：寫到一半斷掉不會留下壞的
    pub fn save(&self, path: &Path) -> Result<()> {
        let tmp = path.with_extension("bin.part");
        {
            let file = std::fs::File::create(&tmp).with_context(|| format!("寫不進 {}", tmp.display()))?;
            let mut f = Checked::new(std::io::BufWriter::new(file));
            f.write_all(MAGIC)?;
            let head = serde_json::to_vec(&self.head)?;
            f.write_all(&(head.len() as u64).to_le_bytes())?;
            f.write_all(&head)?;
            for v in self.nets.iter().flat_map(|n| n.w.iter().chain(&n.b)).flatten().chain(self.points.iter().flatten()).chain(&self.z) {
                f.write_all(&v.to_le_bytes())?;
            }
            let sum = f.sum;
            f.write_all(&sum.to_le_bytes())?;
            f.flush()?;
            f.inner.get_ref().sync_all()?;
        }
        std::fs::rename(&tmp, path).with_context(|| format!("改不了名 {}", path.display()))
    }

    pub fn load(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path).with_context(|| format!("讀不到 {}", path.display()))?;
        let mut f = Checked::new(std::io::BufReader::with_capacity(1 << 20, file));
        let mut eight = [0u8; 8];
        f.read_exact(&mut eight)?;
        ensure!(&eight == MAGIC, "模型檔的格式不對");
        f.read_exact(&mut eight)?;
        let n = u64::from_le_bytes(eight);
        ensure!(n < 1 << 20, "模型檔的開頭不對");
        let mut head = vec![0u8; n as usize];
        f.read_exact(&mut head)?;
        let head: Head = serde_json::from_slice(&head).context("模型檔的開頭讀不懂")?;
        let mut nets = Vec::new();
        for r in &head.recipes {
            ensure!(r.hidden < HIDDEN.len() && r.wd < WD.len(), "模型檔的配方不對");
            for _ in 0..head.seeds {
                let sizes: Vec<usize> = std::iter::once(r.cols().len()).chain(HIDDEN[r.hidden].iter().copied()).chain([1]).collect();
                let w = sizes.windows(2).map(|s| read_floats(&mut f, s[0] * s[1])).collect::<Result<_>>()?;
                let b = sizes[1..].iter().map(|n| read_floats(&mut f, *n)).collect::<Result<_>>()?;
                nets.push(Net { sizes, act: if r.tanh { Act::Tanh } else { Act::Relu }, w, b });
            }
        }
        let mut points = Vec::with_capacity(head.examples);
        for part in 0..head.examples.div_ceil(4096) {
            let n = 4096.min(head.examples - part * 4096);
            points.extend(read_floats(&mut f, n * DIM)?.chunks_exact(DIM).map(|c| <[f32; DIM]>::try_from(c).expect("DIM 個")));
        }
        let z = read_floats(&mut f, head.examples)?;
        let sum = f.sum;
        f.read_exact(&mut eight)?;
        ensure!(u64::from_le_bytes(eight) == sum && f.read(&mut [0u8; 1])? == 0, "模型檔壞了（檢查碼不對）");
        Ok(Self { head, nets, points, z })
    }

    /// 一天候選池（[`data::one_day`]）每一檔的分數，照 `data.rows` 的順序；越高越看好
    pub fn scores(&self, data: &mut Dataset) -> Vec<f64> {
        let index = Index::new(self.points.iter().enumerate().map(|(i, p)| (i as u32, *p)).collect());
        data.near_of(&index, &self.z);
        drop(index);
        let ask = Ask::new(data, data.days[0].year());
        assert_eq!(ask.rows.len(), data.rows.len(), "只有候選池裡的股票");
        let parts: Vec<Vec<f64>> = self
            .nets
            .iter()
            .enumerate()
            .map(|(i, net)| score(net, &self.head.recipes[i / self.head.seeds as usize], data, &ask))
            .collect();
        let mut out = average(&parts.iter().collect::<Vec<_>>());
        neutralize(data, &ask, &mut out, self.head.lambda);
        out
    }
}

/// 訓練 `year` 年的模型（和檢驗時同樣的步驟）：建整份資料 → 近鄰分數（每年只用以前的）→ 15 個網路
pub fn train(db: &Path, year: i32, made: String, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<Model> {
    let mut data = data::build(db, threads, false, say, &mut PanelCheck::default())?;
    data.set_neighbours(year, threads, &|_: &str| {})?;
    Model::learn(&data, year, made, threads)
}

fn wait_for_memory(say: &(impl Fn(&str) + Sync)) -> Result<()> {
    let (times, gap) = WAIT;
    for i in 0..times {
        let mb = mem_available_mb();
        // 0：這個系統看不出來，直接開始
        if mb == 0 || mb >= TRAIN_MB {
            return Ok(());
        }
        if i == 0 {
            say(&format!("可用記憶體只有 {mb} MB，訓練要 {TRAIN_MB} MB：等其他工作做完"));
        }
        std::thread::sleep(gap);
    }
    bail!("等了 {} 分鐘可用記憶體還是不夠訓練", (gap * times).as_secs() / 60)
}

// ---------------------------------------------------------------- 排名

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ranked {
    pub stock_id: String,
    pub stock_name: String,
    /// 1 = 最看好
    pub rank: usize,
    pub score: f64,
}

/// 選股範圍裡沒有排的
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeftOut {
    pub stock_id: String,
    pub stock_name: String,
    pub why: String,
}

/// [`OUT`] 的內容
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ranking {
    pub as_of: NaiveDate,
    pub made_at: String,
    /// 哪一年的模型、什麼時候訓練的、學了幾個例子
    pub model_year: i32,
    pub model_made: String,
    pub examples: usize,
    /// 候選池幾檔（分數是和它們比出來的）
    pub pool: usize,
    /// 由最看好到最不看好（選股範圍的股票）
    pub stocks: Vec<Ranked>,
    pub left_out: Vec<LeftOut>,
    /// 線索和當天的個股面板核對過幾格、幾格不一樣
    pub checked: usize,
    pub different: usize,
    pub tested: Tested,
    pub tested_recent: Tested,
}

impl Ranking {
    /// 看好的 10 檔（最看好的在前）
    pub fn top(&self) -> &[Ranked] {
        &self.stocks[..N.min(self.stocks.len() / 2)]
    }

    /// 不看好的 10 檔（最不看好的在前）
    pub fn bottom(&self) -> Vec<&Ranked> {
        self.stocks.iter().rev().take(N.min(self.stocks.len() / 2)).collect()
    }

    pub fn read(dir: &Path) -> Result<Option<Self>> {
        let p = dir.join(OUT);
        if !p.exists() {
            return Ok(None);
        }
        let text = std::fs::read_to_string(&p).with_context(|| format!("讀不到 {}", p.display()))?;
        Ok(Some(serde_json::from_str(&text).with_context(|| format!("{} 讀不懂", p.display()))?))
    }

    /// 可不可以給 `day` 用：最多差 [`MAX_AGE`] 個交易日（今天的沒算出來時先用上一次的）
    pub fn usable_on(&self, con: &Connection, day: NaiveDate) -> Result<bool> {
        let (a, b) = (self.as_of.min(day), self.as_of.max(day));
        let n: i64 = con.query_row(
            "SELECT COUNT(*) FROM daily_bars WHERE stock_id = 'TAIEX' AND date > ?1 AND date <= ?2",
            [a.to_string(), b.to_string()],
            |r| r.get(0),
        )?;
        Ok(n as usize <= MAX_AGE && self.stocks.len() >= MIN_STOCKS)
    }

    fn write(&self, dir: &Path) -> Result<()> {
        let p = dir.join(OUT);
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_string_pretty(self)?).with_context(|| format!("寫不進 {}", tmp.display()))?;
        std::fs::rename(&tmp, &p).with_context(|| format!("改不了名 {}", p.display()))
    }
}

/// 分數高的在前；一樣高照股票代號（檢驗時看好名單的規則）。不看好名單一樣高時也照代號，差在小數第十幾位，實際上不會發生
fn order(mut v: Vec<(String, String, f64)>) -> Vec<Ranked> {
    v.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    v.into_iter().enumerate().map(|(i, (stock_id, stock_name, score))| Ranked { stock_id, stock_name, rank: i + 1, score }).collect()
}

/// 用 `model` 排 `day` 那天的選股範圍
pub fn rank(db: &Path, model: &Model, day: NaiveDate, now: &str, threads: usize) -> Result<Ranking> {
    let mut check = PanelCheck::default();
    let mut data = data::one_day(db, threads, Some(day), &LAST_KNOWN, &mut check)?;
    ensure!(data.rows.iter().any(|r| r.panel), "{day} 的個股面板還沒有，排不出來");
    let scores = model.scores(&mut data);
    let con = shape::open(db)?;
    let names = crate::warrantjob::stock_names(&con)?;
    let (mut ranked, mut left_out) = (Vec::new(), Vec::new());
    for (r, s) in data.rows.iter().zip(scores).filter(|(r, _)| r.panel) {
        let sid = data.sids[r.sid as usize].clone();
        let name = names.get(&sid).cloned().unwrap_or_default();
        // 和檢驗時一樣，只排形狀比對也算得出來的（頁面上才有燈號和機會可以對照）
        match shape::stock_frame(&con, &sid, Some(day))? {
            Some(f) if f.dates.last() == Some(&day) => ranked.push((sid, name, s)),
            _ => left_out.push(LeftOut { stock_id: sid, stock_name: name, why: format!("上市不到 {} 個交易日，或那天沒有成交", shape::MIN_BARS) }),
        }
    }
    ensure!(ranked.len() >= MIN_STOCKS, "只有 {} 檔排得出來（至少要 {MIN_STOCKS} 檔）", ranked.len());
    Ok(Ranking {
        as_of: day,
        made_at: now.to_string(),
        model_year: model.head.year,
        model_made: model.head.made.clone(),
        examples: model.head.examples,
        pool: data.rows.len(),
        stocks: order(ranked),
        left_out,
        checked: check.cells,
        different: check.different.len(),
        tested: TESTED,
        tested_recent: TESTED_RECENT,
    })
}

// ---------------------------------------------------------------- 記錄、對答案

pub const LOG_SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS stock_rank_log (
    date  TEXT    NOT NULL,   -- 照哪一天收盤的資料排的
    id    TEXT    NOT NULL,
    rank  INTEGER NOT NULL,   -- 1 = 最看好
    n     INTEGER NOT NULL,   -- 那天排了幾檔
    score REAL    NOT NULL,
    model INTEGER NOT NULL,   -- 哪一年的模型
    made  TEXT    NOT NULL,   -- 什麼時候記的（下一個交易日開盤前才記）
    PRIMARY KEY (date, id)
) WITHOUT ROWID;
";

/// 下一個交易日開盤以後才排出來的不記：那時已經看得到一部分的結果
pub fn in_time(as_of: NaiveDate, now: NaiveDateTime) -> bool {
    as_of.succ_opt().and_then(|d| d.and_hms_opt(9, 0, 0)).is_some_and(|open| now < open)
}

/// 記下每一檔的名次（只新增：那天記過的不改）。回傳新增幾列
pub fn log(con: &Connection, r: &Ranking) -> Result<usize> {
    con.execute_batch(LOG_SCHEMA)?;
    let tx = con.unchecked_transaction()?;
    let had: i64 = tx.query_row("SELECT COUNT(*) FROM stock_rank_log WHERE date = ?1", [r.as_of.to_string()], |x| x.get(0))?;
    if had > 0 {
        return Ok(0);
    }
    {
        let mut st = tx.prepare("INSERT OR IGNORE INTO stock_rank_log (date, id, rank, n, score, model, made) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)")?;
        for s in &r.stocks {
            st.execute(rusqlite::params![r.as_of.to_string(), s.stock_id, s.rank as i64, r.stocks.len() as i64, s.score, r.model_year, r.made_at])?;
        }
    }
    tx.commit()?;
    Ok(r.stocks.len())
}

/// 記過的一天，結果知道以後：全部股票、看好 10 檔、不看好 10 檔一個月後上漲的比例
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub all: f64,
    pub top: f64,
    pub bottom: f64,
}

/// 每個記過的日子和它的結果（還沒到期、或算得出來的不到 [`MIN_STOCKS`] 檔是 None）。
/// 漲跌的算法和檢驗時一樣：那檔股票自己的 [`H`] 個交易日後，還原除權息的收盤價比那天高
pub fn outcomes(con: &Connection) -> Result<BTreeMap<String, Option<Outcome>>> {
    let have: i64 = con.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'stock_rank_log'", [], |r| r.get(0))?;
    if have == 0 {
        return Ok(BTreeMap::new());
    }
    let rows: Vec<(String, String, i64, i64)> = con
        .prepare("SELECT date, id, rank, n FROM stock_rank_log ORDER BY date, rank")?
        .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))?
        .collect::<rusqlite::Result<_>>()?;
    let mut ups: HashMap<(&str, &str), f64> = HashMap::new();
    let mut by_id: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (d, id, _, _) in &rows {
        by_id.entry(id).or_default().push(d);
    }
    for (id, days) in by_id {
        let first: NaiveDate = days[0].parse().with_context(|| format!("日期 {}", days[0]))?;
        let Some(f) = shape::frame_from(con, id, &first.to_string(), None, 1)? else { continue };
        let pos: HashMap<String, usize> = f.dates.iter().enumerate().map(|(i, d)| (d.to_string(), i)).collect();
        for d in days {
            if let Some(&k) = pos.get(d)
                && k + H < f.close.len()
            {
                ups.insert((d, id), f64::from(u8::from(f.close[k + H] > f.close[k])));
            }
        }
    }
    let mut out: BTreeMap<String, Option<Outcome>> = BTreeMap::new();
    for day in rows.chunk_by(|a, b| a.0 == b.0) {
        let share = |keep: &dyn Fn(i64, i64) -> bool| {
            let v: Vec<f64> = day.iter().filter(|r| keep(r.2, r.3)).filter_map(|r| ups.get(&(r.0.as_str(), r.1.as_str())).copied()).collect();
            (v.len(), v.iter().sum::<f64>() / v.len().max(1) as f64)
        };
        let (all, top, bottom) = (share(&|_, _| true), share(&|r, _| r <= N as i64), share(&|r, n| r > n - N as i64));
        // 還有股票沒到期（停牌的例外，最多少一成）就先不算
        let due = all.0 >= MIN_STOCKS && all.0 * 10 >= day.len() * 9 && top.0 > 0 && bottom.0 > 0;
        out.insert(day[0].0.clone(), due.then_some(Outcome { all: all.1, top: top.1, bottom: bottom.1 }));
    }
    Ok(out)
}

// ---------------------------------------------------------------- 每晚的步驟

pub struct Opts {
    /// 寫 [`OUT`]、讀寫 [`MODEL_FILE`] 的資料夾
    pub dir: PathBuf,
    /// 只算、只印，不寫檔也不記資料庫（要訓練時模型還是會存）
    pub dry_run: bool,
    /// 今年的模型已經有了也重新訓練
    pub retrain: bool,
    pub threads: usize,
    /// 現在（台灣時間）
    pub now: NaiveDateTime,
}

/// 每晚更新的一步：需要時先訓練，再排最新一天、寫檔、記錄
pub fn run(db: &Path, o: &Opts, say: &(impl Fn(&str) + Sync)) -> Result<Ranking> {
    let day = {
        let store = SqliteStorage::open(db)?;
        store.daily_bars("TAIEX", None, None)?.last().context("沒有加權指數的日 K")?.date
    };
    let made = o.now.format("%Y-%m-%d %H:%M").to_string();
    let path = o.dir.join(MODEL_FILE);
    let kept = if o.retrain || !path.exists() {
        None
    } else {
        match Model::load(&path) {
            Ok(m) if m.fits(day.year()) => Some(m),
            Ok(m) => {
                say(&format!("現有的模型是 {} 年的（或配方、線索改過），重新訓練 {} 年的", m.head.year, day.year()));
                None
            }
            Err(e) => {
                say(&format!("現有的模型不能用（{e}），重新訓練"));
                None
            }
        }
    };
    let model = match kept {
        Some(m) => m,
        None => {
            let t0 = Instant::now();
            wait_for_memory(say)?;
            let m = train(db, day.year(), made.clone(), o.threads, say)?;
            m.save(&path)?;
            say(&format!(
                "訓練 {} 年的模型：{} 個例子（到 {}）、{} 個網路，{:.0} 秒",
                m.head.year,
                m.head.examples,
                m.head.through,
                m.nets.len(),
                t0.elapsed().as_secs_f64()
            ));
            m
        }
    };
    let r = rank(db, &model, day, &made, o.threads)?;
    if !o.dry_run {
        r.write(&o.dir)?;
        if in_time(r.as_of, o.now) {
            let con = Connection::open(db).with_context(|| format!("開不了 {}", db.display()))?;
            con.busy_timeout(Duration::from_secs(120))?;
            let n = log(&con, &r)?;
            say(&if n > 0 { format!("記下 {n} 檔的名次（{H} 個交易日後對答案）") } else { format!("{} 的名次已經記過，不改", r.as_of) });
        } else {
            say(&format!("{} 的名次不記：下一個交易日已經開盤，看得到一部分的結果了", r.as_of));
        }
    }
    Ok(r)
}

/// 印出來的摘要
pub fn report(r: &Ranking) -> Vec<String> {
    let mut out = vec![format!(
        "核心 AI 的名單（{} 收盤的資料；{} 年的模型，學了 {} 個例子）：候選池 {} 檔、選股範圍排了 {} 檔；和個股面板核對 {} 格，不一樣的 {} 格",
        r.as_of,
        r.model_year,
        r.examples,
        r.pool,
        r.stocks.len(),
        r.checked,
        r.different
    )];
    let line = |s: &Ranked| format!("  {:>3}. {} {}（分數 {:+.2}）", s.rank, s.stock_id, s.stock_name, s.score);
    out.push("看好（和同一天其他股票比，最可能漲的）：".into());
    out.extend(r.top().iter().map(line));
    out.push("不看好（和同一天其他股票比最弱的，不等於會跌）：".into());
    out.extend(r.bottom().into_iter().map(line));
    out.extend(r.left_out.iter().map(|l| format!("  沒有排：{} {}（{}）", l.stock_id, l.stock_name, l.why)));
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::super::data::tests::dataset_with;
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    fn ranking(n: usize) -> Ranking {
        Ranking {
            as_of: d("2026-12-21"),
            made_at: "2026-12-21 23:10".into(),
            model_year: 2026,
            model_made: "2026-12-22 14:00".into(),
            examples: 1,
            pool: 150,
            stocks: order((0..n).map(|i| (format!("{}", 1101 + i), format!("股{i}"), i as f64 / 10.0)).collect()),
            left_out: vec![],
            checked: 1,
            different: 0,
            tested: TESTED,
            tested_recent: TESTED_RECENT,
        }
    }

    #[test]
    fn best_first_worst_last_ties_by_id() {
        let r = order(vec![("3".into(), "c".into(), 1.0), ("2".into(), "b".into(), 1.0), ("1".into(), "a".into(), -2.0), ("4".into(), "d".into(), 5.0)]);
        assert_eq!(r.iter().map(|x| (x.stock_id.as_str(), x.rank)).collect::<Vec<_>>(), [("4", 1), ("2", 2), ("3", 3), ("1", 4)]);
        let r = ranking(99);
        assert_eq!((r.top().len(), r.top()[0].stock_id.as_str(), r.top()[0].rank), (10, "1199", 1));
        assert_eq!((r.bottom().len(), r.bottom()[0].stock_id.as_str(), r.bottom()[9].rank), (10, "1101", 90));
        assert_eq!(ranking(7).top().len() + ranking(7).bottom().len(), 6, "檔數太少時兩邊不重疊");
        let text = report(&r).join("\n");
        assert!(text.contains("  1. 1199 股98") && text.contains(" 99. 1101 股0") && text.contains("不等於會跌"), "{text}");
    }

    #[test]
    fn logged_once_and_only_before_the_next_open() {
        let at = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap();
        assert!(in_time(d("2026-12-21"), at("2026-12-21 23:10")) && in_time(d("2026-12-21"), at("2026-12-22 00:49")));
        assert!(!in_time(d("2026-12-21"), at("2026-12-22 09:00")) && !in_time(d("2026-12-21"), at("2026-12-22 14:00")));
        let con = Connection::open_in_memory().unwrap();
        assert_eq!(log(&con, &ranking(99)).unwrap(), 99);
        let mut other = ranking(80);
        other.stocks.reverse();
        assert_eq!(log(&con, &other).unwrap(), 0, "記過的那天不改");
        let (n, first): (i64, String) = (
            con.query_row("SELECT COUNT(*) FROM stock_rank_log", [], |r| r.get(0)).unwrap(),
            con.query_row("SELECT id FROM stock_rank_log WHERE rank = 1", [], |r| r.get(0)).unwrap(),
        );
        assert_eq!((n, first.as_str()), (99, "1199"));
    }

    pub(crate) fn date(k: i64) -> String {
        (d("2026-11-01") + chrono::Duration::days(k)).to_string()
    }

    /// 60 檔、`n` 天的假資料庫：第 1–10 名都漲、最後 10 名都跌、中間一半漲一半跌；第 1 名除息，沒還原會看成跌。
    /// `logged` 這幾天記了排名
    pub(crate) fn sample(n: i64, logged: &[i64]) -> Connection {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch(
            "CREATE TABLE daily_bars (stock_id TEXT, date TEXT, volume REAL, close REAL);
             CREATE TABLE dividend_events (stock_id TEXT, date TEXT, before_price REAL, reference_price REAL);
             CREATE TABLE corporate_actions (stock_id TEXT, date TEXT, before_price REAL, reference_price REAL);",
        )
        .unwrap();
        assert!(outcomes(&con).unwrap().is_empty(), "還沒有紀錄表");
        for i in 0..60 {
            let id = format!("{}", 1101 + i);
            let up = i < 10 || (i < 50 && i % 2 == 0);
            for k in 0..n {
                let mut close = 100.0 + if up { 1.0 } else { -1.0 } * k as f64;
                if i == 0 && k >= 5 {
                    close -= 50.0;
                }
                con.execute("INSERT INTO daily_bars VALUES (?1, ?2, 1000, ?3)", rusqlite::params![id, date(k), close]).unwrap();
            }
        }
        con.execute("INSERT INTO dividend_events VALUES ('1101', ?1, 104, 54)", [date(5)]).unwrap();
        for &k in logged {
            let stocks = (0..60).map(|i| Ranked { stock_id: format!("{}", 1101 + i), stock_name: String::new(), rank: i + 1, score: -(i as f64) }).collect();
            assert_eq!(log(&con, &Ranking { as_of: date(k).parse().unwrap(), stocks, ..ranking(60) }).unwrap(), 60);
        }
        con
    }

    #[test]
    fn outcomes_need_twenty_trading_days() {
        let con = sample(30, &[0, 9, 10]);
        let got = outcomes(&con).unwrap();
        let want = Outcome { all: 0.5, top: 1.0, bottom: 0.0 };
        assert_eq!((got[&date(0)], got[&date(9)], got[&date(10)]), (Some(want), Some(want), None), "第 10 天的還沒滿 20 個交易日");
        // 除息那檔沒有還原的話是跌的
        con.execute("DELETE FROM dividend_events", []).unwrap();
        assert_eq!(outcomes(&con).unwrap()[&date(0)].unwrap().top, 0.9);
    }

    #[test]
    fn usable_for_a_week() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT)").unwrap();
        for k in 1..=20 {
            con.execute("INSERT INTO daily_bars VALUES ('TAIEX', ?1)", [format!("2026-12-{k:02}")]).unwrap();
        }
        let r = Ranking { as_of: d("2026-12-10"), ..ranking(99) };
        assert!(r.usable_on(&con, d("2026-12-10")).unwrap() && r.usable_on(&con, d("2026-12-15")).unwrap() && r.usable_on(&con, d("2026-12-05")).unwrap());
        assert!(!r.usable_on(&con, d("2026-12-16")).unwrap() && !r.usable_on(&con, d("2026-12-04")).unwrap());
        assert!(!Ranking { stocks: ranking(20).stocks, ..r }.usable_on(&con, d("2026-12-10")).unwrap(), "檔數太少");
    }

    /// 存檔再讀回來，分數一個位元都不差；壞掉的檔看得出來
    #[test]
    fn saved_model_gives_the_same_scores() {
        let mut rng = fincial_nn::Rng::new(4);
        let mut data = dataset_with(200, 60, |day, sid| (0.1, ((day * 7 + sid * 13) % 31) as f32 / 100.0 - 0.15));
        for v in &mut data.x {
            *v = (rng.uniform() * 3.4 - 1.7) as f32;
        }
        for p in data.shape.chunks_exact_mut(N_SHAPE) {
            p.iter_mut().for_each(|v| *v = rng.normal() as f32);
            // 趨勢只有漲、跌兩種
            p[N_SHAPE - 2] = if rng.uniform() < 0.5 { 3.0 } else { -3.0 };
        }
        let m = Model::learn(&data, 2017, "2026-12-22 14:00".into(), 4).unwrap();
        assert_eq!((m.nets.len(), m.points.len(), m.z.len()), (15, m.head.examples, m.head.examples));
        assert!(m.fits(2017) && !m.fits(2018));
        let dir = std::env::temp_dir().join(format!("fincial-rank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(MODEL_FILE);
        m.save(&p).unwrap();
        let back = Model::load(&p).unwrap();
        assert!(back.head == m.head && back.nets == m.nets && back.points == m.points && back.z == m.z);
        // 一天的候選池：把最後一天的列拿出來當新的一天
        let last = data.rows.last().unwrap().day;
        let from = data.rows.partition_point(|r| r.day < last);
        let one = || Dataset {
            days: vec![data.days[last as usize]],
            sids: data.sids.clone(),
            entry: data.entry.clone(),
            rows: data.rows[from..].iter().map(|r| data::Row { day: 0, ..*r }).collect(),
            shape: data.shape[from * N_SHAPE..].to_vec(),
            x: data.x[from * WIDTH..].to_vec(),
        };
        let (a, b) = (m.scores(&mut one()), back.scores(&mut one()));
        assert_eq!(a.len(), 60);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()) && a.iter().any(|x| x.abs() > 0.1));
        let mut bytes = std::fs::read(&p).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 1;
        std::fs::write(&p, &bytes).unwrap();
        assert!(Model::load(&p).err().unwrap().to_string().contains("檢查碼"));
        std::fs::write(&p, &bytes[..mid]).unwrap();
        assert!(Model::load(&p).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! 每晚的名單：核心 AI 把名單範圍的股票由最看好排到最不看好，前 10 檔看好、後 10 檔不看好
//! （docs/preregistration/stock_rank_ai_core.md；2026-12-22 名單的檢驗通過，使用者決定「換成核心 AI」）。
//!
//! - 名單範圍（2026-12-23 起；docs/preregistration/stock_range_300.md，使用者決定「直接換」）：成交金額前 300 名裡、進過候選池、資料齊的，
//!   約 270 檔（[`data::listed_on`]）。模型沒有重新訓練，只是多排一些股票：線索的百分位還是和候選池 150 檔比，
//!   每一票在名單範圍裡互相比，和檢驗時一樣。
//! - 以前的名單（選股範圍約 100 檔裡挑）在旁邊繼續記（[`SHADOW`]）：新的如果實際上比較差，照事先寫好的條件換回來。
//! - 一年訓練兩次（[`train`]，1 月、7 月的第一個交易日）：只用 1 月 1 日、7 月 1 日以前就知道的，15 個小神經網路加上 9 片提升樹
//!   （[`super::forest`]）投票；設定、亂數、比重、λ 和檢驗時一模一樣，存在資料庫旁的 [`MODEL_FILE`]。
//!   檔案不見、換到下一段、線索的欄改了就重新訓練（約 10 分鐘、約 2 GB 記憶體）。
//! - 每晚（[`run`]）只算最新一天的線索（十幾秒、約 400 MB），寫 [`OUT`]，並把每一檔的名次記進資料庫的
//!   `stock_rank_log`（只新增、不改寫；20 個交易日後對答案，見 crate::livereview）。
//! - 每一檔也寫一個月、30 個交易日後比現在高的機會：照名次換算（[`Places`]），個股燈號照它亮，名單和燈號用同一把尺
//!   （docs/preregistration/stock_light_rank.md；使用者 2026-12-22 問「為什麼不看好不是綠燈」，檢驗通過後換上）。
//!   核心 AI 自己猜的機會（和平常比）沒有通過檢驗，這裡只用名次的差別，不猜大盤。
//! - 名單加緩衝（使用者 2026-12-23「名單加緩衝」；docs/preregistration/stock_list_buffer.md，檢驗通過）：前 10 名照舊，
//!   進過名單、還在前 20 名的「續看」（[`super::keep`]），掉出前 20 名才離開。

use std::collections::{BTreeMap, HashMap};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use chrono::{Datelike, NaiveDate, NaiveDateTime};
use fincial_nn::batch::{Net, Table};
use fincial_nn::trees::Forest;
use fincial_nn::Act;
use fincial_core::{RiskPrediction, StockPanelRow};
use fincial_features::risk::{self, RiskModels};
use fincial_features::stock::FEATURE_NAMES;
use fincial_features::universe::LIST_SIZE;
use fincial_storage::{RiskStorage, SqliteStorage, Storage};
use rusqlite::Connection;
use serde::{Deserialize, Serialize};

use super::data::{self, par, read_floats, Dataset, Fold, PanelCheck, H, LAST_KNOWN, MIN_LIBRARY, N_SHAPE, WIDTH};
use super::forest::{grow, half_start, Grown, Ground, FORESTS, TREE_SEEDS, WEIGHT};
use super::keep::{self, KEEP};
use super::knn::{self, Index, DIM};
use super::lists::{MIN_STOCKS, N};
use super::model::{average, learn, neutralize, standardize, Ask, Recipe, FINAL_SEEDS, HIDDEN, WD};
use super::why::Reason;
use crate::coder::mem_available_mb;
use crate::shape;
use crate::stockthink::night::{self, Tonight};

/// 今天的排名
pub const OUT: &str = "stock_rank.json";
/// 這半年的模型：網路的權重、決策樹、近鄰的圖庫
pub const MODEL_FILE: &str = "stock_rank_model.bin";
/// 名單照這個規則挑（warrants_top.json 的 directional.rule、權證紙上交易的 rule）
pub const RULE: &str = "核心 AI";
/// 排名最多可以是幾個交易日以前的（今天的沒算出來時先用上一次的；再舊就換回以前的挑法）
pub const MAX_AGE: usize = 5;
/// 從哪一天起名單改從成交金額前 300 名裡挑
pub const RANGE_FROM: NaiveDate = NaiveDate::from_ymd_opt(2026, 12, 23).expect("日期");
/// 訓練前至少要有這麼多可用記憶體；不夠就等（書庫閉環可能正在同時跑）
const TRAIN_MB: u64 = 3500;
const WAIT: (u32, Duration) = (120, Duration::from_secs(30));

/// 2016 年以前的資料選好、檢驗用的三個配方和 λ（data/stock_rank_ai_core.json 的 frozen）：不再改
const BASE: Recipe =
    Recipe { hidden: 2, tanh: false, lr: 1, epochs: 2, wd: 3, label_r: false, cold: 1, groups: [true, true, true, false, true, true] };
pub const RECIPES: [Recipe; 3] = [BASE, Recipe { epochs: 1, ..BASE }, Recipe { epochs: 3, ..BASE }];
pub const LAMBDA: f64 = 0.5;

/// 檢驗的結果（成交金額前 300 名裡挑，docs/preregistration/stock_range_300.md 的 C，2026-12-23）：一個月後上漲的比例、平均漲跌幅。
/// 頁面和 AI 對話都讀這裡寫出去的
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
    Tested { from: 2016, to: 2026, days: 530, all_up: 0.5162, top_up: 0.6175, bottom_up: 0.4338, all_ret: 0.0140, top_ret: 0.0239, bottom_ret: -0.0067 };
/// 最近幾年（好處比較小，對照上線以後的結果用這個）
pub const TESTED_RECENT: Tested =
    Tested { from: 2021, to: 2026, days: 285, all_up: 0.5010, top_up: 0.6014, bottom_up: 0.4246, all_ret: 0.0146, top_ret: 0.0228, bottom_ret: -0.0084 };

/// 以前的名單（選股範圍約 100 檔裡挑，2026-12-22 為止）同一次檢驗的結果：兩張名單準不準的差別，和實際的比
pub const OLD_TESTED: Tested =
    Tested { from: 2016, to: 2026, days: 530, all_up: 0.5253, top_up: 0.5934, bottom_up: 0.4845, all_ret: 0.0179, top_ret: 0.0271, bottom_ret: 0.0062 };

impl Tested {
    /// 看好和不看好的差的一半：每一邊平均比整體準多少（整體漲得多不多不影響）
    pub fn half(&self) -> f64 {
        (self.top_up - self.bottom_up) / 2.0
    }
}

/// 名單加緩衝的檢驗（docs/preregistration/stock_list_buffer.md；在名單範圍裡重算的，data/stock_list_buffer_wide.json）：
/// 續看的（進過名單、第 11～20 名）一個月後上漲的比例，和掉出前 20 名才換的好處
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct KeepTested {
    pub from: i32,
    pub to: i32,
    pub all_up: f64,
    pub good_up: f64,
    pub bad_up: f64,
    /// 從哪一年起另外看（差距比較接近現在）
    pub recent: i32,
    pub all_up_recent: f64,
    pub good_up_recent: f64,
    pub bad_up_recent: f64,
    /// 照看好、不看好的方向，比同一天全部股票好多少（兩邊平均，`recent` 起）；上線以後的結果和它比
    pub gain_recent: f64,
    /// 換股次數是「一直換成前 10 名」的幾成（每 5 個交易日換一次）
    pub swaps: f64,
    /// 扣掉換股的手續費和稅，一週比「一直換成前 10 名」多賺多少（兩邊平均）
    pub week_gain: f64,
    pub week_gain_recent: f64,
}

pub const KEEP_TESTED: KeepTested = KeepTested {
    from: 2016,
    to: 2026,
    all_up: 0.5162,
    good_up: 0.6067,
    bad_up: 0.4515,
    recent: 2021,
    all_up_recent: 0.5010,
    good_up_recent: 0.5948,
    bad_up_recent: 0.4331,
    gain_recent: 0.0756,
    swaps: 0.60,
    week_gain: 0.0008,
    week_gain_recent: 0.0005,
};

// ---------------------------------------------------------------- 名次 → 一個月後上漲的機會

/// 一天的名次分成幾組
pub const GROUPS_OF_DAY: usize = 20;

/// 名次和「一個月後比現在高的機會」的對照（docs/preregistration/stock_light_rank.md）：
/// 平常，加上排在同樣位置的股票過去比同一天全部股票高（低）多少。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Places {
    /// 過去所有日子、所有股票，一個月後比現在高的比例
    pub usual: f64,
    /// 最前面一組到最後面一組和同一天全部股票的差；排越前面不會越低
    pub diff: [f64; GROUPS_OF_DAY],
}

impl Places {
    /// 從過去的日子學：每天是（那天全部的上漲比例, 每一檔的（位置 0–1、有沒有漲））
    pub fn fit(days: impl Iterator<Item = (f64, Vec<(f64, f64)>)>) -> Self {
        let mut sum = [(0.0, 0.0); GROUPS_OF_DAY];
        let (mut up, mut n) = (0.0, 0.0);
        for (mean, items) in days {
            for (place, y) in items {
                let g = &mut sum[((place * GROUPS_OF_DAY as f64) as usize).min(GROUPS_OF_DAY - 1)];
                *g = (g.0 + y - mean, g.1 + 1.0);
                (up, n) = (up + y, n + 1.0);
            }
        }
        // 保序：由最後面往前，後面的不會比前面的高（(平均, 檔次, 幾組) 一段一段合併）
        let mut blocks: Vec<(f64, f64, usize)> = Vec::new();
        for (s, m) in sum.iter().rev() {
            blocks.push((if *m > 0.0 { s / m } else { 0.0 }, m.max(1e-9), 1));
            while blocks.len() >= 2 && blocks[blocks.len() - 2].0 > blocks[blocks.len() - 1].0 {
                let (v, w, k) = blocks.pop().expect("有");
                let last = blocks.last_mut().expect("有");
                *last = ((last.0 * last.1 + v * w) / (last.1 + w), last.1 + w, last.2 + k);
            }
        }
        let mut diff = [0.0; GROUPS_OF_DAY];
        let flat = blocks.iter().flat_map(|&(v, _, k)| std::iter::repeat_n(v, k));
        for (d, v) in diff.iter_mut().rev().zip(flat) {
            *d = v;
        }
        Self { usual: if n > 0.0 { up / n } else { f64::NAN }, diff }
    }

    /// 排在 `place`（0 最前面、1 最後面）的股票，一個月後比現在高的機會；組和組的中間用直線連
    pub fn chance(&self, place: f64) -> f64 {
        let x = (place * GROUPS_OF_DAY as f64 - 0.5).clamp(0.0, (GROUPS_OF_DAY - 1) as f64);
        let i = (x as usize).min(GROUPS_OF_DAY - 2);
        self.usual + self.diff[i] + (x - i as f64) * (self.diff[i + 1] - self.diff[i])
    }

    /// 一共 `n` 檔、排第 `rank`（1 起）的機會
    pub fn of_rank(&self, rank: usize, n: usize) -> f64 {
        self.chance((rank as f64 - 0.5) / n as f64)
    }
}

/// 上線用的對照表：核心 AI 2016–2026 每半年都只用以前的資料訓練出來的排名（成交金額前 300 名裡），加上後來的漲跌學的
/// （data/stock_light_rank_wide.json、stock_light_rank_wide_30.json 的「上線用」，照 stock_light_rank.md 同一套步驟）。
/// 一個月（20 個交易日）後
pub const UP20: Places = Places {
    usual: 0.5172,
    diff: [
        0.0965, 0.0637, 0.0433, 0.0356, 0.0237, 0.0172, 0.0090, 0.0007, -0.0046, -0.0046, -0.0046, -0.0046, -0.0194, -0.0194,
        -0.0194, -0.0237, -0.0356, -0.0393, -0.0401, -0.0741,
    ],
};
/// 30 個交易日後
pub const UP30: Places = Places {
    usual: 0.5192,
    diff: [
        0.1145, 0.0614, 0.0519, 0.0358, 0.0253, 0.0168, 0.0105, -0.0013, -0.0013, -0.0023, -0.0025, -0.0057, -0.0213, -0.0216,
        -0.0216, -0.0232, -0.0370, -0.0439, -0.0459, -0.0883,
    ],
};

/// 燈號照排名換算以後的檢驗：紅色系、綠色系的股票一個月後比現在高的比例，和同一天全部股票的差（頁面和 AI 對話都讀這裡寫出去的）
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LightTested {
    pub from: i32,
    pub to: i32,
    pub days: usize,
    pub red: f64,
    pub green: f64,
    pub recent: i32,
    pub red_recent: f64,
    pub green_recent: f64,
}

pub const LIGHT_TESTED: LightTested =
    LightTested { from: 2018, to: 2026, days: 432, red: 0.0499, green: -0.0422, recent: 2021, red_recent: 0.0501, green_recent: -0.0443 };

// ---------------------------------------------------------------- 模型

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Head {
    /// 從哪一天開始用（1 月 1 日或 7 月 1 日，[`half_start`]）：只學那天以前就知道的
    pub from: NaiveDate,
    pub made: String,
    /// 學了幾個例子、最後一個例子是哪一天
    pub examples: usize,
    pub through: NaiveDate,
    /// 近鄰的圖庫有幾個例子：和檢驗時一樣一年換一次，是那年 1 月 1 日以前就知道的
    pub library: usize,
    pub recipes: Vec<Recipe>,
    pub seeds: u64,
    pub forests: Vec<Grown>,
    pub tree_seeds: u64,
    /// 森林的比重
    pub weight: f64,
    pub lambda: f64,
    /// 線索的欄（個股特徵的名稱、總欄數）：改了就要重新訓練
    pub features: Vec<String>,
    pub width: usize,
}

pub struct Model {
    pub head: Head,
    /// 每個配方 `seeds` 個網路（照檢驗時的順序：配方 → 亂數）
    pub nets: Vec<Net>,
    /// 每種樹 `tree_seeds` 片森林
    pub forests: Vec<Forest>,
    /// 近鄰的圖庫：座標、答案
    pub points: Vec<[f32; DIM]>,
    pub z: Vec<f32>,
    /// 名次換成一個月、30 個交易日後比現在高的機會（每晚的模型就是 [`UP20`]、[`UP30`]；模型檔裡也有一份）
    pub chances: [Places; 2],
}

const MAGIC: &[u8; 8] = b"fcrkmd02";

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

impl Head {
    /// 可不可以給 `day` 用：同一段、同樣的設定和線索的欄
    pub fn fits(&self, day: NaiveDate) -> bool {
        self.from == half_start(day)
            && self.recipes == RECIPES
            && self.forests == FORESTS
            && (self.seeds, self.tree_seeds, self.width) == (FINAL_SEEDS, TREE_SEEDS, WIDTH)
            && (self.weight, self.lambda) == (WEIGHT, LAMBDA)
            && self.features.iter().map(String::as_str).eq(data::used())
    }

    /// 「2026 年 7 月」
    pub fn since(&self) -> String {
        format!("{} 年 {} 月", self.from.year(), self.from.month())
    }
}

/// 一票：一個網路或一片森林
enum Voter<'a> {
    Net(&'a Net, &'a Recipe),
    Trees(&'a Forest),
}

impl Voter<'_> {
    /// `rows` 每一列的原始分數（`x` 一列 [`WIDTH`] 個線索）
    fn say(&self, x: &[f32], rows: &[u32]) -> Vec<f64> {
        let v = match self {
            Self::Net(net, recipe) => net.predict(Table { x, width: WIDTH, cols: &recipe.cols() }, rows),
            Self::Trees(f) => f.predict(x, WIDTH, rows),
        };
        v.into_iter().map(f64::from).collect()
    }
}

/// 同一種的票：這一種的比重、每一票
pub(super) struct Bench<'a> {
    weight: f64,
    voters: Vec<Voter<'a>>,
}

/// 一種票對一天的看法
pub(super) struct Opinion {
    /// 每一票當天標準化、平均、再標準化以後的分數
    pub score: Vec<f64>,
    /// 每一票：原始分數、一個單位的原始分數等於這一種的分數多少
    pub each: Vec<(Vec<f64>, f64)>,
}

impl Bench<'_> {
    pub(super) fn weight(&self) -> f64 {
        self.weight
    }

    /// `rows` 是同一天的列
    pub(super) fn ask(&self, x: &[f32], rows: &[u32]) -> Opinion {
        let day = 0..rows.len();
        // 標準化，順便回傳除了多少（全部一樣的是 0，和 model::standardize 相同）
        let level = |v: &mut Vec<f64>| {
            let mean = v.iter().sum::<f64>() / v.len() as f64;
            let sd = (v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / v.len() as f64).sqrt();
            standardize(v, std::slice::from_ref(&day));
            if sd > 1e-9 { 1.0 / sd } else { 0.0 }
        };
        let raw: Vec<Vec<f64>> = self.voters.iter().map(|v| v.say(x, rows)).collect();
        let mut same = raw.clone();
        let one: Vec<f64> = same.iter_mut().map(level).collect();
        let mut score = average(&same.iter().collect::<Vec<_>>());
        let all = level(&mut score) / self.voters.len() as f64;
        Opinion { score, each: raw.into_iter().zip(one).map(|(v, k)| (v, k * all)).collect() }
    }

    /// 每一票對別的樣子的原始分數（算原因用）
    pub(super) fn again(&self, x: &[f32], rows: &[u32]) -> impl Iterator<Item = Vec<f64>> {
        self.voters.iter().map(move |v| v.say(x, rows))
    }
}

impl Model {
    /// 用整份資料（近鄰分數算好的）訓練 `from` 起用的模型
    pub fn learn(data: &Dataset, from: NaiveDate, made: String, threads: usize) -> Result<Self> {
        Self::learn_with(data, from, made, threads, &FORESTS)
    }

    /// [`Self::learn`]，樹的設定可以不一樣（測試用小一點的）
    fn learn_with(data: &Dataset, from: NaiveDate, made: String, threads: usize, forests: &[Grown]) -> Result<Self> {
        enum Voted {
            Net(Net),
            Trees(Forest),
        }
        let year = from.year();
        let fold = Fold::before(data, year, from);
        ensure!(fold.rows.len() >= MIN_LIBRARY, "{from} 以前的例子只有 {} 個，不夠訓練", fold.rows.len());
        let ground = Ground::new(data, threads);
        // （森林？、第幾種、第幾個亂數）；久的先做，最後才不會只剩一個執行緒在忙
        let mut jobs: Vec<(bool, usize, u64)> = (0..RECIPES.len()).flat_map(|r| (0..FINAL_SEEDS).map(move |k| (false, r, k))).collect();
        jobs.extend((0..forests.len()).flat_map(|r| (0..TREE_SEEDS).map(move |k| (true, r, k))));
        jobs.sort_by_key(|j| std::cmp::Reverse(if j.0 { 1 + forests[j.1].trees * forests[j.1].depth } else { 0 }));
        let mut done: Vec<((bool, usize, u64), Voted)> = jobs
            .iter()
            .copied()
            .zip(par(threads, &jobs, || Ok(()), |(), (tree, r, k)| {
                Ok(if *tree {
                    Voted::Trees(grow(&ground, &fold, &forests[*r], *k))
                } else {
                    let recipe = &RECIPES[*r];
                    Voted::Net(learn(data, &fold, recipe, HIDDEN[recipe.hidden], WD[recipe.wd], *k))
                })
            })?)
            .collect();
        drop(ground);
        done.sort_by_key(|d| d.0);
        let (mut nets, mut grown) = (Vec::new(), Vec::new());
        for (_, v) in done {
            match v {
                Voted::Net(n) => nets.push(n),
                Voted::Trees(f) => grown.push(f),
            }
        }
        let through = fold.rows.iter().map(|&i| data.days[data.rows[i as usize].day as usize]).max().context("沒有例子")?;
        let examples = fold.rows.len();
        // 近鄰的線索一年換一次圖庫（data::set_neighbours），兩段用同一個
        let library = if from == data::new_year(year) { fold } else { Fold::new(data, year) };
        Ok(Self {
            head: Head {
                from,
                made,
                examples,
                through,
                library: library.rows.len(),
                recipes: RECIPES.to_vec(),
                seeds: FINAL_SEEDS,
                forests: forests.to_vec(),
                tree_seeds: TREE_SEEDS,
                weight: WEIGHT,
                lambda: LAMBDA,
                features: data::used().map(str::to_string).collect(),
                width: WIDTH,
            },
            nets,
            forests: grown,
            points: library.rows.iter().map(|&i| knn::point(&data.shape[i as usize * N_SHAPE..][..N_SHAPE])).collect(),
            z: library.rows.iter().map(|&i| library.z[i as usize]).collect(),
            chances: [UP20, UP30],
        })
    }

    /// 兩種票：神經網路、森林
    pub(super) fn benches(&self) -> [Bench<'_>; 2] {
        let nets = self.nets.iter().enumerate().map(|(i, n)| Voter::Net(n, &self.head.recipes[i / self.head.seeds as usize])).collect();
        let trees = self.forests.iter().map(Voter::Trees).collect();
        [Bench { weight: 1.0 - self.head.weight, voters: nets }, Bench { weight: self.head.weight, voters: trees }]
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
            for v in self.nets.iter().flat_map(|n| n.w.iter().chain(&n.b)).flatten() {
                f.write_all(&v.to_le_bytes())?;
            }
            self.forests.iter().try_for_each(|t| t.write(&mut f))?;
            for v in self.points.iter().flatten().chain(&self.z) {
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
        let mut forests = Vec::new();
        for g in &head.forests {
            for _ in 0..head.tree_seeds {
                forests.push(Forest::read(&mut f, g.trees, g.depth, head.width)?);
            }
        }
        let mut points = Vec::with_capacity(head.library);
        for part in 0..head.library.div_ceil(4096) {
            let n = 4096.min(head.library - part * 4096);
            points.extend(read_floats(&mut f, n * DIM)?.chunks_exact(DIM).map(|c| <[f32; DIM]>::try_from(c).expect("DIM 個")));
        }
        let z = read_floats(&mut f, head.library)?;
        let sum = f.sum;
        f.read_exact(&mut eight)?;
        ensure!(u64::from_le_bytes(eight) == sum && f.read(&mut [0u8; 1])? == 0, "模型檔壞了（檢查碼不對）");
        ensure!(head.width == WIDTH && !nets.is_empty() && !forests.is_empty(), "模型檔的線索欄數不對");
        Ok(Self { head, nets, forests, points, z, chances: [UP20, UP30] })
    }

    /// 補上一天（[`data::one_day`]）每一檔的近鄰線索；[`Self::scores`]、[`Self::explain`] 之前先做
    pub fn look_back(&self, data: &mut Dataset) {
        let index = Index::new(self.points.iter().enumerate().map(|(i, p)| (i as u32, *p)).collect());
        data.near_of(&index, &self.z);
    }

    /// 還沒扣掉平常波動大小的分數（自己寫線索的那一層用，見 crate::stockthink）
    pub fn plain(&self, data: &Dataset, rows: &[u32]) -> Vec<f64> {
        let mut out = vec![0.0; rows.len()];
        for b in self.benches() {
            out.iter_mut().zip(b.ask(&data.x, rows).score).for_each(|(o, s)| *o += b.weight() * s);
        }
        out
    }

    /// `rows`（同一天的列）互相比的分數，照 `rows` 的順序；越高越看好
    pub fn scores(&self, data: &Dataset, rows: &[u32]) -> Vec<f64> {
        let mut out = self.plain(data, rows);
        let ask = Ask { year: data.days[0].year(), rows: rows.to_vec(), days: std::iter::once(0..rows.len()).collect() };
        neutralize(data, &ask, &mut out, self.head.lambda);
        out
    }
}

/// 訓練 `from` 起用的模型（和檢驗時同樣的步驟）：建整份資料 → 近鄰分數（每年只用以前的）→ 15 個網路、9 片森林
pub fn train(db: &Path, from: NaiveDate, made: String, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<Model> {
    let mut check = PanelCheck::default();
    let mut data = data::build(db, threads, false, say, &mut check)?;
    for (what, name, a, b) in &check.telling {
        say(&format!("注意：線索 {name} 的缺值會洩漏未來——{what}的股票缺 {:.0}%，其他的缺 {:.0}%；要先補齊資料或拿掉這個線索", a * 100.0, b * 100.0));
    }
    // 7 月起用的也學那年上半年的例子，所以那一年的近鄰分數也要算
    data.set_neighbours(from.year() + i32::from(from.month() > 1), threads, &|_: &str| {})?;
    Model::learn(&data, from, made, threads)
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
    /// 一個月、30 個交易日後比現在高的機會（照名次換算；2026-12-22 以前的檔沒有）
    #[serde(default)]
    pub up: Option<f64>,
    #[serde(default)]
    pub up30: Option<f64>,
    /// 為什麼排在前面、後面（影響大的在前；見 [`super::why`]）
    #[serde(default)]
    pub reasons: Vec<Reason>,
    /// 在名單上的（前 10 名、最後 10 名，和續看的）：哪一天進名單的，中間沒有離開過。不在名單上的沒有
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub since: Option<NaiveDate>,
}

impl Ranked {
    /// 拉高（`up`）或拉低名次的原因，影響大的在前
    pub fn because(&self, up: bool) -> impl Iterator<Item = &str> {
        self.reasons.iter().filter(move |r| (r.effect > 0.0) == up).map(|r| r.what.as_str())
    }
}

/// 名單範圍裡沒有排的
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LeftOut {
    pub stock_id: String,
    pub stock_name: String,
    pub why: String,
}

/// 上一次在名單上、這次離開的
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Gone {
    pub stock_id: String,
    pub stock_name: String,
    /// 看好那一邊的（false：不看好的）
    pub good: bool,
    pub since: NaiveDate,
    /// 今天第幾名；沒有排的沒有
    pub rank: Option<usize>,
}

/// [`OUT`] 的內容
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Ranking {
    pub as_of: NaiveDate,
    pub made_at: String,
    /// 哪一年的模型、從哪一天開始用的（一年兩段）、什麼時候訓練的、學了幾個例子
    pub model_year: i32,
    #[serde(default)]
    pub model_from: Option<NaiveDate>,
    pub model_made: String,
    pub examples: usize,
    /// 幾檔互相比（分數是和它們比出來的）
    pub pool: usize,
    /// 名單從成交金額前幾名裡挑（2026-12-22 以前的檔沒有：那時從選股範圍約 100 檔裡挑）、從哪一天開始的
    #[serde(default)]
    pub range: Option<usize>,
    #[serde(default)]
    pub range_from: Option<NaiveDate>,
    /// 由最看好到最不看好（名單範圍的股票）
    pub stocks: Vec<Ranked>,
    pub left_out: Vec<LeftOut>,
    /// 線索和當天的個股面板核對過幾格、幾格不一樣
    pub checked: usize,
    pub different: usize,
    /// 平常一檔股票一個月、30 個交易日後比現在高的比例（燈號和它比）
    #[serde(default)]
    pub usual: Option<f64>,
    #[serde(default)]
    pub usual30: Option<f64>,
    pub tested: Tested,
    pub tested_recent: Tested,
    #[serde(default)]
    pub light_tested: Option<LightTested>,
    /// 上一份名單是哪一天的；沒有＝這次從前 10 名重新開始，沒有續看的
    #[serde(default)]
    pub list_before: Option<NaiveDate>,
    /// 這次離開名單的
    #[serde(default)]
    pub gone: Vec<Gone>,
    #[serde(default)]
    pub keep_tested: Option<KeepTested>,
    /// 名單加上了核心 AI 自己寫的公式（crate::stockthink）：第幾代、原本的核心 AI 怎麼排。沒有＝名單就是原本的核心 AI 排的
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<Layered>,
}

/// 見 [`Ranking::layer`]
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Layered {
    pub generation: u32,
    /// 只用原本的核心 AI 時的名次（最看好的在前）
    pub core: Vec<Plain>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Plain {
    pub stock_id: String,
    pub score: f64,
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

    /// 續看的：進過看好（不看好）名單，今天是第 11～20 名（從最後面數）；名次最前面（最後面）的在前
    pub fn kept(&self, good: bool) -> Vec<&Ranked> {
        let n = self.stocks.len();
        let place = |s: &Ranked| if good { s.rank } else { n + 1 - s.rank };
        let mut v: Vec<&Ranked> = self.stocks.iter().filter(|s| s.since.is_some() && (N + 1..=KEEP).contains(&place(s))).collect();
        v.sort_by_key(|s| place(s));
        v
    }

    /// 照上一份名單，標出今天在名單上的和離開的
    fn mark(&mut self, before: Option<(NaiveDate, keep::Sides)>, names: &HashMap<String, String>) {
        let order: Vec<&str> = self.stocks.iter().map(|s| s.stock_id.as_str()).collect();
        let now = keep::next(before.as_ref().map(|b| &b.1), &order, self.as_of);
        self.list_before = before.as_ref().map(|b| b.0);
        self.gone = before
            .iter()
            .flat_map(|(_, was)| was.iter().zip(&now).zip([true, false]))
            .flat_map(|((was, now), good)| was.iter().filter(|(id, _)| !now.contains_key(*id)).map(move |(id, since)| (id, *since, good)))
            .map(|(id, since, good)| Gone {
                stock_id: id.clone(),
                stock_name: names.get(id).cloned().unwrap_or_default(),
                good,
                since,
                rank: order.iter().position(|o| o == id).map(|i| i + 1),
            })
            .collect();
        for s in &mut self.stocks {
            s.since = now.iter().find_map(|h| h.get(&s.stock_id)).copied();
        }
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

/// 分數高的在前；一樣高照股票代號（檢驗時看好名單的規則）。不看好名單一樣高時也照代號，差在小數第十幾位，實際上不會發生。
/// 機會照名次換算（小數四位，和頁面、預測對帳記的一樣）
fn order(mut v: Vec<(String, String, f64, Vec<Reason>)>, [up20, up30]: &[Places; 2]) -> Vec<Ranked> {
    v.sort_by(|a, b| b.2.total_cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let n = v.len();
    let chance = |t: &Places, rank: usize| Some((t.of_rank(rank, n) * 1e4).round() / 1e4);
    v.into_iter()
        .enumerate()
        .map(|(i, (stock_id, stock_name, score, reasons))| {
            let rank = i + 1;
            Ranked { stock_id, stock_name, rank, score, up: chance(up20, rank), up30: chance(up30, rank), reasons, since: None }
        })
        .collect()
}

/// 一晚算出來的
pub struct Night {
    pub list: Ranking,
    /// 以前的名單範圍（選股範圍約 100 檔）的名次：只在旁邊記，見 [`SHADOW`]
    pub old: Vec<Ranked>,
    /// 名單範圍裡、不在選股範圍的：風險模型照每檔自己的線索預測的波動。權證的可行機率用；這些股票沒有檢驗過，只供參考
    pub vol: Vec<RiskPrediction>,
}

/// 名單範圍裡、不在選股範圍的股票，波動記在 risk_predictions 的這個 scope（選股範圍的是 stock，不混在一起）
pub const RANGE_SCOPE: &str = "range";

/// 風險模型照每檔自己的線索（`raw`，照 [`FEATURE_NAMES`]）預測的 20 日波動
fn range_vol(store: &SqliteStorage, day: NaiveDate, raw: &HashMap<String, Vec<f32>>, ids: &[&str]) -> Result<Vec<RiskPrediction>> {
    let models = RiskModels::from_rows(&store.risk_models(None)?).map_err(anyhow::Error::msg)?;
    let columns: Vec<String> = FEATURE_NAMES.iter().map(|c| (*c).to_string()).collect();
    let rows: Vec<StockPanelRow> = ids
        .iter()
        .filter_map(|id| {
            let values = raw.get(*id)?.iter().map(|v| Some(f64::from(*v)).filter(|v| v.is_finite())).collect();
            Some(StockPanelRow { date: day, stock_id: (*id).to_string(), industry: String::new(), values })
        })
        .collect();
    let row = |s: risk::StockRisk| RiskPrediction {
        date: day,
        scope: RANGE_SCOPE.into(),
        id: s.stock_id,
        metric: "pred_vol_20".into(),
        value: s.pred_vol,
        model_version: models.version.clone(),
    };
    Ok(risk::stock_risk(&models, &columns, &rows).map_err(anyhow::Error::msg)?.into_iter().map(row).collect())
}

/// 用 `model` 排 `day` 那天
pub fn rank(db: &Path, model: &Model, day: NaiveDate, now: &str, threads: usize) -> Result<Night> {
    let mut check = PanelCheck::default();
    let mut data = data::one_day(db, threads, Some(day), &LAST_KNOWN, &mut check)?;
    let store = SqliteStorage::open(db)?;
    let range = data::range_on(&store, day)?;
    ensure!(!range.is_empty(), "還沒有名單的範圍，請先執行：fincial universe");
    model.look_back(&mut data);
    let con = shape::open(db)?;
    let names = crate::warrantjob::stock_names(&con)?;
    let name = |sid: &str| names.get(sid).cloned().unwrap_or_default();
    // 和檢驗時一樣，只排形狀比對也算得出來的（頁面上才有線圖和虛線可以對照）
    let mut charted: HashMap<u32, bool> = HashMap::new();
    for r in &data.rows {
        let ok = shape::stock_frame(&con, &data.sids[r.sid as usize], Some(day))?.is_some_and(|f| f.dates.last() == Some(&day));
        charted.insert(r.sid, ok);
    }
    // 分數和 `rows` 全部比，排得出來的才留下
    let list = |rows: &[u32], why: Vec<Vec<Reason>>, keep: &dyn Fn(&data::Row) -> bool| {
        let v = rows.iter().zip(model.scores(&data, rows)).zip(why).map(|((&i, s), why)| (&data.rows[i as usize], s, why));
        let v = v.filter(|(r, _, _)| keep(r) && charted[&r.sid]);
        order(v.map(|(r, s, why)| (data.sids[r.sid as usize].clone(), name(&data.sids[r.sid as usize]), s, why)).collect(), &model.chances)
    };
    let listed: std::collections::HashSet<&str> = range.iter().filter(|m| m.complete).map(|m| m.stock_id.as_str()).collect();
    let rows = data.pick(|r| listed.contains(data.sids[r.sid as usize].as_str()));
    let stocks = list(&rows, model.explain(&data, &rows), &|_| true);
    ensure!(stocks.len() >= MIN_STOCKS, "只有 {} 檔排得出來（至少要 {MIN_STOCKS} 檔）", stocks.len());
    // 少了一成以上就不是檢驗過的那張名單（多半是那天的日 K 還沒到齊）：先用上一次的
    ensure!(stocks.len() * 10 >= listed.len() * 9, "名單範圍 {} 檔裡只有 {} 檔排得出來（{day} 的資料沒有到齊），先用上一次的名單", listed.len(), stocks.len());
    let hot = data.hot_rows();
    let old = list(&hot, vec![vec![]; hot.len()], &|r| r.panel);
    let inside: std::collections::HashSet<&str> = data.rows.iter().filter(|r| r.panel).map(|r| data.sids[r.sid as usize].as_str()).collect();
    let others: Vec<&str> = stocks.iter().map(|s| s.stock_id.as_str()).filter(|s| !inside.contains(s)).collect();
    // 還沒有風險模型時（新裝的系統）先沒有波動，名單照排
    let vol = range_vol(&store, day, &check.raw, &others).unwrap_or_default();
    let ranked: std::collections::HashSet<&str> = stocks.iter().map(|s| s.stock_id.as_str()).collect();
    let left_out = range
        .iter()
        .filter(|m| !ranked.contains(m.stock_id.as_str()))
        .map(|m| {
            let why = match (m.complete, data.rows.iter().any(|r| data.sids[r.sid as usize] == m.stock_id)) {
                (false, _) => "這個月初決定範圍時，資料還不齊".to_string(),
                (true, false) => "那天沒有成交，或歷史不夠長，算不出線索".to_string(),
                (true, true) => format!("上市不到 {} 個交易日，或那天沒有成交", shape::MIN_BARS),
            };
            LeftOut { stock_id: m.stock_id.clone(), stock_name: name(&m.stock_id), why }
        })
        .collect();
    let mut out = Ranking {
        as_of: day,
        made_at: now.to_string(),
        model_year: model.head.from.year(),
        model_from: Some(model.head.from),
        model_made: model.head.made.clone(),
        examples: model.head.examples,
        pool: rows.len(),
        range: Some(LIST_SIZE),
        range_from: Some(RANGE_FROM),
        stocks,
        left_out,
        checked: check.cells,
        different: check.different.len(),
        usual: Some(model.chances[0].usual),
        usual30: Some(model.chances[1].usual),
        tested: TESTED,
        tested_recent: TESTED_RECENT,
        light_tested: Some(LIGHT_TESTED),
        list_before: None,
        gone: vec![],
        keep_tested: Some(KEEP_TESTED),
        layer: None,
    };
    out.mark(keep::before(&con, day)?, &names);
    Ok(Night { list: out, old, vol })
}

// ---------------------------------------------------------------- 記錄、對答案

/// 名單的紀錄。2026-12-22 以前的是以前的名單（選股範圍約 100 檔裡挑）
pub const LOG: &str = "stock_rank_log";
/// 以前的名單，換了以後在旁邊繼續記的（表一樣；頁面不顯示，只給每晚的檢討比）
pub const SHADOW: &str = "stock_rank_shadow_log";

/// 紀錄表 `table`（[`LOG`]、[`SHADOW`]）
pub fn log_schema(table: &str) -> String {
    format!(
        "
CREATE TABLE IF NOT EXISTS {table} (
    date  TEXT    NOT NULL,   -- 照哪一天收盤的資料排的
    id    TEXT    NOT NULL,
    rank  INTEGER NOT NULL,   -- 1 = 最看好
    n     INTEGER NOT NULL,   -- 那天排了幾檔
    score REAL    NOT NULL,
    model INTEGER NOT NULL,   -- 哪一段的模型（202607：2026 年 7 月起用的）
    made  TEXT    NOT NULL,   -- 什麼時候記的（下一個交易日開盤前才記）
    PRIMARY KEY (date, id)
) WITHOUT ROWID;
"
    )
}

/// 有沒有這張紀錄表
pub fn has_log(con: &Connection, table: &str) -> Result<bool> {
    Ok(con.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = ?1", [table], |r| r.get::<_, i64>(0))? > 0)
}

/// 下一個交易日開盤以後才排出來的不記：那時已經看得到一部分的結果。`dir`：放休市日那個檔的資料夾（週五晚上沒跑成、週六補跑，照樣記得到）
pub fn in_time(dir: &Path, as_of: NaiveDate, now: NaiveDateTime) -> bool {
    now < crate::health::next_open(dir, as_of)
}

/// 記下每一檔的名次（只新增：那天記過的不改）。回傳新增幾列
pub fn log(con: &Connection, r: &Ranking) -> Result<usize> {
    log_to(con, LOG, r, &r.stocks)
}

/// 以前的名單 `old` 也記一份。第一次記的時候，先把換之前記過的那幾天搬過來（那時的名單就是它）
pub fn log_shadow(con: &Connection, r: &Ranking, old: &[Ranked]) -> Result<usize> {
    let before = if has_log(con, SHADOW)? { None } else { r.range_from };
    let n = log_to(con, SHADOW, r, old)?;
    if let (Some(from), true) = (before, has_log(con, LOG)?) {
        con.execute(&format!("INSERT OR IGNORE INTO {SHADOW} SELECT * FROM {LOG} WHERE date < ?1"), [from.to_string()])?;
    }
    Ok(n)
}

fn log_to(con: &Connection, table: &str, r: &Ranking, stocks: &[Ranked]) -> Result<usize> {
    con.execute_batch(&log_schema(table))?;
    let tx = con.unchecked_transaction()?;
    let had: i64 = tx.query_row(&format!("SELECT COUNT(*) FROM {table} WHERE date = ?1"), [r.as_of.to_string()], |x| x.get(0))?;
    if had > 0 {
        return Ok(0);
    }
    {
        let model = r.model_from.map_or(r.model_year * 100 + 1, |d| d.year() * 100 + d.month() as i32);
        let mut st =
            tx.prepare(&format!("INSERT OR IGNORE INTO {table} (date, id, rank, n, score, model, made) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)"))?;
        for s in stocks {
            st.execute(rusqlite::params![r.as_of.to_string(), s.stock_id, s.rank as i64, stocks.len() as i64, s.score, model, r.made_at])?;
        }
    }
    tx.commit()?;
    Ok(stocks.len())
}

/// 記過的一天，結果知道以後：全部股票、看好 10 檔、不看好 10 檔一個月後上漲的比例；
/// 續看的照看好、不看好的方向比全部股票好多少（兩邊平均；那天沒有續看的是 None）
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Outcome {
    pub all: f64,
    pub top: f64,
    pub bottom: f64,
    pub kept: Option<f64>,
}

impl Outcome {
    /// 看好和不看好的差的一半（和 [`Tested::half`] 同樣的算法）
    pub fn half(&self) -> f64 {
        (self.top - self.bottom) / 2.0
    }
}

/// `table`（[`LOG`]、[`SHADOW`]）每個記過的日子和它的結果（還沒到期、或算得出來的不到 [`MIN_STOCKS`] 檔是 None）。
/// 漲跌的算法和檢驗時一樣：那檔股票自己的 [`H`] 個交易日後，還原除權息的收盤價比那天高
pub fn outcomes(con: &Connection, table: &str) -> Result<BTreeMap<String, Option<Outcome>>> {
    if !has_log(con, table)? {
        return Ok(BTreeMap::new());
    }
    let rows: Vec<(String, String, i64, i64)> = con
        .prepare(&format!("SELECT date, id, rank, n FROM {table} ORDER BY date, rank"))?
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
    let lists: HashMap<String, keep::Sides> = keep::history_of(con, table, None)?.into_iter().map(|(d, s)| (d.to_string(), s)).collect();
    let mut out: BTreeMap<String, Option<Outcome>> = BTreeMap::new();
    for day in rows.chunk_by(|a, b| a.0 == b.0) {
        let share = |keep: &dyn Fn(&(String, String, i64, i64)) -> bool| {
            let v: Vec<f64> = day.iter().filter(|r| keep(r)).filter_map(|r| ups.get(&(r.0.as_str(), r.1.as_str())).copied()).collect();
            (v.len(), v.iter().sum::<f64>() / v.len().max(1) as f64)
        };
        let is_top = |r: &(String, String, i64, i64)| r.2 <= N as i64;
        let is_bottom = |r: &(String, String, i64, i64)| r.2 > r.3 - N as i64;
        let (all, top, bottom) = (share(&|_| true), share(&is_top), share(&is_bottom));
        let kept: Vec<f64> = lists.get(&day[0].0).map_or(vec![], |[good, bad]| {
            let (g, b) = (share(&|r| good.contains_key(&r.1) && !is_top(r)), share(&|r| bad.contains_key(&r.1) && !is_bottom(r)));
            [(g, 1.0), (b, -1.0)].into_iter().filter(|(s, _)| s.0 > 0).map(|(s, way)| way * (s.1 - all.1)).collect()
        });
        let kept = (!kept.is_empty()).then(|| kept.iter().sum::<f64>() / kept.len() as f64);
        // 還有股票沒到期（停牌的例外，最多少一成）就先不算
        let due = all.0 >= MIN_STOCKS && all.0 * 10 >= day.len() * 9 && top.0 > 0 && bottom.0 > 0;
        out.insert(day[0].0.clone(), due.then_some(Outcome { all: all.1, top: top.1, bottom: bottom.1, kept }));
    }
    Ok(out)
}

/// 拿來比的 ETF：不想挑股票的人，最簡單的做法就是買它放著
pub const ETF: &str = "0050";

/// 一份名單走到哪了：過了幾個交易日（滿一個月就停在那一天），看好、不看好的 10 檔、全部股票、0050 各漲跌多少（從名單那天的收盤算起，還原除權息）
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Soon {
    pub date: NaiveDate,
    pub days: usize,
    pub top: f64,
    pub bottom: f64,
    pub all: f64,
    /// 資料庫裡沒有 0050 時是 None
    pub etf: Option<f64>,
}

/// 每一份名單走到哪了，由早到晚；隔天還沒收盤的不列。不用等一個月就看得到，但滿一個月（[`H`] 天）才算答案
pub fn so_far(con: &Connection, table: &str) -> Result<Vec<Soon>> {
    if !has_log(con, table)? {
        return Ok(Vec::new());
    }
    let days: Vec<NaiveDate> = con
        .prepare(&format!("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' AND date >= (SELECT MIN(date) FROM {table}) ORDER BY date"))?
        .query_map([], |r| r.get::<_, String>(0))?
        .map(|d| Ok(d?.parse()?))
        .collect::<Result<_>>()?;
    let (Some(first), Some(last)) = (days.first(), days.last()) else { return Ok(Vec::new()) };
    let rows: Vec<(NaiveDate, String, usize, usize)> = con
        .prepare(&format!("SELECT date, id, rank, n FROM {table} WHERE date < ?1 ORDER BY date, rank"))?
        .query_map([last.to_string()], |r| Ok((r.get::<_, String>(0)?, r.get(1)?, r.get::<_, i64>(2)? as usize, r.get::<_, i64>(3)? as usize)))?
        .map(|r| r.map_err(anyhow::Error::from).and_then(|(d, id, k, n)| Ok((d.parse()?, id, k, n))))
        .collect::<Result<_>>()?;
    let mut frames: HashMap<&str, Option<shape::Frame>> = HashMap::new();
    for id in rows.iter().map(|r| r.1.as_str()).chain([ETF]) {
        if !frames.contains_key(id) {
            frames.insert(id, shape::frame_from(con, id, &first.to_string(), None, 1)?);
        }
    }
    // 停牌的用之前最後一天的收盤
    let moved = |from: NaiveDate, to: NaiveDate, id: &str| {
        let f = frames[id].as_ref()?;
        let end = f.dates.partition_point(|d| *d <= to).checked_sub(1)?;
        Some(f.close[end] / f.close[f.dates.binary_search(&from).ok()?] - 1.0)
    };
    Ok(rows
        .chunk_by(|a, b| a.0 == b.0)
        .filter_map(|day| {
            let date = day[0].0;
            let at = days.binary_search(&date).ok()?;
            let end = (at + H).min(days.len() - 1);
            let of = |keep: &dyn Fn(usize, usize) -> bool| {
                let v: Vec<f64> = day.iter().filter(|r| keep(r.2, r.3)).filter_map(|r| moved(date, days[end], &r.1)).collect();
                (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64)
            };
            Some(Soon { date, days: end - at, top: of(&|k, _| k <= N)?, bottom: of(&|k, n| k + N > n)?, all: of(&|_, _| true)?, etf: moved(date, days[end], ETF) })
        })
        .collect())
}

/// 以前的名單過了幾天，看好、不看好的平均比全部股票多幾個百分點（2016～2026 年 534 次；`stock_range_300 exits-path`，2026-12-27）
const USUAL_GAP: [(f64, f64, f64); 4] = [(5.0, 0.38, -0.69), (10.0, 0.64, -1.25), (15.0, 0.84, -1.62), (20.0, 0.97, -2.12)];

fn moved_text(x: f64) -> String {
    format!("{} {:.1}%", if x < 0.0 { "跌" } else { "漲" }, x.abs() * 100.0)
}

/// 還沒滿一個月的走到哪了，說成話；一份都沒有是 None
pub fn so_far_text(v: &[Soon]) -> Option<String> {
    let v: Vec<&Soon> = v.iter().filter(|s| s.days < H).collect();
    let last = v.last()?;
    let mean = |f: &dyn Fn(&Soon) -> f64| v.iter().map(|s| f(s)).sum::<f64>() / v.len() as f64;
    let days = mean(&|s| s.days as f64);
    let who = if v.len() == 1 {
        format!("{} 的名單過了 {} 天", crate::plan::md(last.date), last.days)
    } else {
        format!("還沒滿一個月的 {} 份名單，平均過了 {days:.0} 天", v.len())
    };
    let near = USUAL_GAP.iter().min_by(|a, b| (a.0 - days).abs().total_cmp(&(b.0 - days).abs())).expect("有四格");
    let usual = if days < 3.0 {
        "才過幾天，還看不出好壞；滿一個月才算答案。".to_string()
    } else {
        format!("滿一個月才算答案；以前過了 {:.0} 天，看好的平均只比全部多 {:.1} 個百分點、不看好的少 {:.1} 個百分點。", near.0, near.1, -near.2)
    };
    let etf = if v.iter().all(|s| s.etf.is_some()) { format!("，{ETF} {}", moved_text(mean(&|s| s.etf.unwrap_or(0.0)))) } else { String::new() };
    Some(format!("{who}：看好的平均{}、不看好的平均{}，全部股票平均{}{etf}。{usual}", moved_text(mean(&|s| s.top)), moved_text(mean(&|s| s.bottom)), moved_text(mean(&|s| s.all))))
}

/// 滿一個月的，和同一段時間放 0050 比，說成話；一份都沒有是 None
pub fn done_text(v: &[Soon]) -> Option<String> {
    let v: Vec<(&Soon, f64)> = v.iter().filter(|s| s.days >= H).filter_map(|s| Some((s, s.etf?))).collect();
    let n = v.len();
    let mean = |f: &dyn Fn(&(&Soon, f64)) -> f64| v.iter().map(f).sum::<f64>() / n as f64;
    let won = v.iter().filter(|(s, e)| s.top > *e).count();
    (n > 0).then(|| {
        format!(
            "滿一個月的 {n} 份名單：看好的平均{}，同一段時間 {ETF} {}、全部股票平均{}（都還沒扣手續費和稅）。看好的贏過 {ETF} 的有 {won} 份、沒贏的 {} 份。{}",
            moved_text(mean(&|x| x.0.top)), moved_text(mean(&|x| x.1)), moved_text(mean(&|x| x.0.all)), n - won,
            if n < 120 { "一天一份，前後幾天的名單大部分一樣，滿半年再下結論。" } else { "" }
        )
    })
}

// ---------------------------------------------------------------- 每晚的步驟

pub struct Opts {
    /// 寫 [`OUT`]、讀寫 [`MODEL_FILE`] 的資料夾
    pub dir: PathBuf,
    /// 只算、只印，不寫檔也不記資料庫（要訓練時模型還是會存）
    pub dry_run: bool,
    /// 這半年的模型已經有了也重新訓練
    pub retrain: bool,
    pub threads: usize,
    /// 現在（台灣時間）
    pub now: NaiveDateTime,
}

/// 照加了自己寫的公式的分數重排：股票一樣，名次、分數、照名次的機會換掉，原因最前面多一條
fn relisted(core: &Ranking, t: &Tonight, chances: &[Places; 2]) -> Result<Vec<Ranked>> {
    let found: Vec<_> =
        core.stocks.iter().map(|s| Ok((s, t.score.get(&s.stock_id).with_context(|| format!("沒有算到 {}", s.stock_id))?))).collect::<Result<_>>()?;
    // 兩邊各自算的核心 AI 分數要一樣。那一層先標準化才扣掉平常幅度的影響，整張表差一個固定的倍數，所以標準化以後才比
    let (mut a, mut b): (Vec<f64>, Vec<f64>) = found.iter().map(|(s, x)| (s.score, x.1)).unzip();
    [&mut a, &mut b].into_iter().for_each(|v| standardize(v, &[0..found.len()]));
    let off = |k: &usize| (a[*k] - b[*k]).abs();
    if let Some(k) = (0..found.len()).max_by(|x, y| off(x).total_cmp(&off(y))).filter(|k| off(k) >= 1e-6) {
        bail!("{} 只用核心 AI 的分數兩邊不一樣（{} 對 {}）", found[k].0.stock_id, b[k], a[k]);
    }
    let v = found.into_iter().map(|(s, (score, _, why))| (s.stock_id.clone(), s.stock_name.clone(), *score, why.iter().chain(&s.reasons).cloned().collect()));
    Ok(order(v.collect(), chances))
}

/// 自己寫公式那一層出任何錯（包括程式自己的），名單都要照樣出得來
fn caught<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).unwrap_or_else(|p| {
        let why = p.downcast_ref::<String>().map(String::as_str).or_else(|| p.downcast_ref::<&str>().copied());
        bail!("程式出錯：{}", why.unwrap_or("不知道哪裡"))
    })
}

/// 每晚更新的一步：需要時先訓練，再排最新一天、寫檔、記錄；然後自己寫公式的那一層對答案、想新的（[`night`]）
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
            Ok(m) if m.head.fits(day) => Some(m),
            Ok(m) => {
                say(&format!("現有的模型是 {}起用的（或設定、線索改過），重新訓練", m.head.since()));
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
            let m = train(db, half_start(day), made.clone(), o.threads, say)?;
            m.save(&path)?;
            say(&format!(
                "訓練 {}起用的模型：{} 個例子（到 {}）、{} 個網路、{} 片森林，{:.0} 秒",
                m.head.since(),
                m.head.examples,
                m.head.through,
                m.nets.len(),
                m.forests.len(),
                t0.elapsed().as_secs_f64()
            ));
            m
        }
    };
    let Night { list: core, old, vol } = rank(db, &model, day, &made, o.threads)?;
    let layer = caught(|| night::tonight(db, &o.dir, &model, day, &made, o.dry_run, o.threads, say))
        .and_then(|t| t.map(|t| Ok((relisted(&core, &t, &model.chances)?, t))).transpose())
        .unwrap_or_else(|e| {
            wrong(o, day, &e, say);
            None
        });
    drop(model);
    let mut r = core.clone();
    if let Some((stocks, t)) = layer.as_ref().filter(|l| l.1.on) {
        r.layer = Some(Layered { generation: t.generation, core: core.stocks.iter().map(|s| Plain { stock_id: s.stock_id.clone(), score: s.score }).collect() });
        r.stocks.clone_from(stocks);
        let con = shape::open(db)?;
        r.mark(keep::before(&con, day)?, &crate::warrantjob::stock_names(&con)?);
    }
    if !o.dry_run {
        r.write(&o.dir)?;
        SqliteStorage::open(db)?.upsert_risk_predictions(&vol)?;
        if in_time(&o.dir, r.as_of, o.now) {
            let con = Connection::open(db).with_context(|| format!("開不了 {}", db.display()))?;
            con.busy_timeout(Duration::from_secs(120))?;
            let n = log(&con, &r)?;
            say(&if n > 0 { format!("記下 {n} 檔的名次（{H} 個交易日後對答案）") } else { format!("{} 的名次已經記過，不改", r.as_of) });
            let n = log_shadow(&con, &r, &old)?;
            if n > 0 {
                say(&format!("以前的名單（約 100 檔裡挑）也記下 {n} 檔：新的實際上比較差就換回來"));
            }
            if let Some((stocks, t)) = &layer {
                log_to(&con, night::CORE_LOG, &r, &core.stocks)?;
                let n = log_to(&con, night::THINK_LOG, &r, stocks)?;
                if n > 0 {
                    say(&format!("加了自己寫的公式的名次（第 {} 代）和只用核心 AI 的名次各記下 {n} 檔：{H} 個交易日後比誰準", t.generation));
                }
            }
        } else {
            say(&format!("{} 的名次不記：下一個交易日已經開盤，看得到一部分的結果了", r.as_of));
        }
        if let Some((stocks, t)) = &layer {
            let done = caught(|| {
                let l = night::learn(db, &o.dir, t, &made, o.threads, say)?;
                night::page(db, &o.dir, t, &l, stocks, &core.stocks, &made)?;
                Ok(l)
            });
            match done {
                Ok(l) => night::report(&l).iter().for_each(|l| say(l)),
                Err(e) => wrong(o, day, &e, say),
            }
        }
    }
    Ok(r)
}

/// 「自己寫公式」的第一代剛寫好：照最新的資料先排一次，寫出頁面要看的檔。名單和紀錄都不動
pub fn first_look(db: &Path, dir: &Path, now: &str, threads: usize) -> Result<()> {
    let day = SqliteStorage::open(db)?.daily_bars("TAIEX", None, None)?.last().context("沒有加權指數的日 K")?.date;
    let model = Model::load(&dir.join(MODEL_FILE))?;
    let core = rank(db, &model, day, now, threads)?.list;
    let t = night::first_look(db, dir, &model, day, threads)?;
    night::page(db, dir, &t, &night::Learned::default(), &relisted(&core, &t, &model.chances)?, &core.stocks, now)
}

fn wrong(o: &Opts, day: NaiveDate, e: &anyhow::Error, say: &(impl Fn(&str) + Sync)) {
    say(&format!("自己寫公式的那一層今晚出錯，名單不受影響：{e:#}"));
    if !o.dry_run {
        let _ = night::failed(&o.dir, day, &format!("{e:#}"));
    }
}

/// 印出來的摘要
pub fn report(r: &Ranking) -> Vec<String> {
    let mut out = vec![format!(
        "核心 AI 的名單（{} 收盤的資料；{}起用的模型，學了 {} 個例子）：成交金額前 {} 名裡，{} 檔互相比、排了 {} 檔；和個股面板核對 {} 格，不一樣的 {} 格",
        r.as_of,
        r.model_from.map_or_else(|| format!("{} 年", r.model_year), |d| format!("{} 年 {} 月", d.year(), d.month())),
        r.examples,
        r.range.unwrap_or(150),
        r.pool,
        r.stocks.len(),
        r.checked,
        r.different
    )];
    let line = |s: &Ranked| {
        let up = s.up.map_or(String::new(), |u| {
            let u = (u * 100.0).round();
            format!("、一個月後上漲的機會 {u:.0}%、下跌 {:.0}%", 100.0 - u)
        });
        let since = match s.since {
            Some(d) if d == r.as_of && r.list_before.is_some() => "，今天新進".to_string(),
            Some(d) if d < r.as_of => format!("，{} 進名單", d.format("%m-%d")),
            _ => String::new(),
        };
        format!("  {:>3}. {} {}（分數 {:+.2}{up}{since}）", s.rank, s.stock_id, s.stock_name, s.score)
    };
    for (good, title, first) in [
        (true, "看好（和同一天其他股票比，最可能漲的）：", r.top().iter().collect::<Vec<_>>()),
        (false, "不看好（和同一天其他股票比最弱的，不是一定會跌）：", r.bottom()),
    ] {
        out.push(title.into());
        out.extend(first.into_iter().map(line));
        let kept = r.kept(good);
        if !kept.is_empty() {
            out.push(format!("  續看（進過名單、還在{} {KEEP} 名）：", if good { "前" } else { "最後" }));
            out.extend(kept.into_iter().map(line));
        }
        let gone: Vec<String> = r
            .gone
            .iter()
            .filter(|g| g.good == good)
            .map(|g| format!("{} {}（{}）", g.stock_id, g.stock_name, g.rank.map_or("今天沒有排".into(), |k| format!("第 {k} 名"))))
            .collect();
        if !gone.is_empty() {
            out.push(format!("  離開名單：{}", gone.join("、")));
        }
    }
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

    /// `n` 檔的排名：代號 1101 起，數字大的在前
    pub(crate) fn ranking(n: usize) -> Ranking {
        Ranking {
            as_of: d("2026-12-21"),
            made_at: "2026-12-21 23:10".into(),
            model_year: 2026,
            model_from: Some(d("2026-07-01")),
            model_made: "2026-12-22 14:00".into(),
            examples: 1,
            pool: 150,
            range: Some(LIST_SIZE),
            range_from: Some(RANGE_FROM),
            stocks: order((0..n).map(|i| (format!("{}", 1101 + i), format!("股{i}"), i as f64 / 10.0, vec![])).collect(), &[UP20, UP30]),
            left_out: vec![],
            checked: 1,
            different: 0,
            usual: Some(UP20.usual),
            usual30: Some(UP30.usual),
            tested: TESTED,
            tested_recent: TESTED_RECENT,
            light_tested: Some(LIGHT_TESTED),
            list_before: None,
            gone: vec![],
            keep_tested: Some(KEEP_TESTED),
            layer: None,
        }
    }

    /// 加了自己寫的公式：股票一樣，只換名次；下面那一層的分數對不起來就不用
    #[test]
    fn the_layer_only_reorders_the_same_stocks() {
        let core = ranking(40);
        let why = Reason { what: "自己寫的公式（主要看…）".into(), effect: 9.0 };
        let mut t = Tonight::made_up(core.as_of, core.stocks.iter().map(|s| (s.stock_id.clone(), (s.score, s.score, None))).collect());
        assert_eq!(relisted(&core, &t, &[UP20, UP30]).unwrap(), core.stocks, "沒有加分就一模一樣");
        // 那一層的核心分數先標準化過：整張表差一個固定的倍數、平移，還是同一份分數
        let scaled = Tonight::made_up(core.as_of, core.stocks.iter().map(|s| (s.stock_id.clone(), (s.score, 1.05 * s.score - 0.3, None))).collect());
        assert_eq!(relisted(&core, &scaled, &[UP20, UP30]).unwrap(), core.stocks);
        // 最後一名（1101）加了 9 分變第一名
        t.score.insert("1101".into(), (9.0, 0.0, Some(why.clone())));
        let v = relisted(&core, &t, &[UP20, UP30]).unwrap();
        assert_eq!((v[0].stock_id.as_str(), v[0].rank, v[0].up, &v[0].reasons), ("1101", 1, core.stocks[0].up, &vec![why]));
        assert_eq!((v[1].stock_id.as_str(), v.len()), (core.stocks[0].stock_id.as_str(), 40));
        t.score.insert("1102".into(), (0.1, 0.2, None));
        assert!(relisted(&core, &t, &[UP20, UP30]).unwrap_err().to_string().contains("1102"));
        t.score.remove("1102");
        assert!(relisted(&core, &t, &[UP20, UP30]).is_err());
    }

    #[test]
    fn a_crash_in_the_layer_is_only_an_error() {
        let e = caught(|| -> Result<()> { panic!("第 {} 格", 3) }).unwrap_err();
        assert_eq!(e.to_string(), "程式出錯：第 3 格");
        assert_eq!(caught(|| Ok(5)).unwrap(), 5);
        assert_eq!(caught(|| -> Result<()> { bail!("資料沒有到齊") }).unwrap_err().to_string(), "資料沒有到齊");
    }

    /// 名單加緩衝：前 10 名照舊，另外標出續看的、今天新進的、離開的
    #[test]
    fn the_list_keeps_names_until_they_fall_out() {
        let names = HashMap::from([("1199".to_string(), "股98".to_string())]);
        let mut a = ranking(99);
        a.mark(None, &names);
        assert!(a.list_before.is_none() && a.gone.is_empty() && a.kept(true).is_empty() && a.kept(false).is_empty());
        assert!(a.top().iter().all(|s| s.since == Some(a.as_of)) && a.stocks.iter().filter(|s| s.since.is_some()).count() == 20);
        // 隔天：第 1 名（1199）掉到第 30 名、第 2 名（1198）掉到第 15 名、最後一名（1101）往前到倒數第 12 名、倒數第 2 名（1102）沒有排
        let was = keep::next(None, &a.stocks.iter().map(|s| s.stock_id.as_str()).collect::<Vec<_>>(), a.as_of);
        let mut b = ranking(99);
        b.as_of = d("2026-12-22");
        let one = b.stocks.remove(0);
        let two = b.stocks.remove(0);
        b.stocks.insert(13, two);
        b.stocks.insert(29, one);
        let last = b.stocks.pop().unwrap();
        b.stocks.pop().unwrap();
        b.stocks.insert(b.stocks.len() - 11, last);
        for (i, s) in b.stocks.iter_mut().enumerate() {
            s.rank = i + 1;
        }
        b.mark(Some((a.as_of, was)), &names);
        assert_eq!(b.list_before, Some(a.as_of));
        let kept = |good: bool| b.kept(good).iter().map(|s| (s.stock_id.as_str(), s.rank, s.since)).collect::<Vec<_>>();
        assert_eq!(kept(true), [("1198", 14, Some(a.as_of))]);
        assert_eq!(kept(false), [("1101", 87, Some(a.as_of))]);
        assert_eq!(
            b.gone.iter().map(|g| (g.stock_id.as_str(), g.stock_name.as_str(), g.good, g.rank)).collect::<Vec<_>>(),
            [("1199", "股98", true, Some(30)), ("1102", "", false, None)]
        );
        let new: Vec<&str> = b.top().iter().filter(|s| s.since == Some(b.as_of)).map(|s| s.stock_id.as_str()).collect();
        assert_eq!(new, ["1189", "1188"], "補上來的兩檔是今天新進的");
        assert!(b.stocks.iter().filter(|s| s.since.is_some()).all(|s| s.rank <= KEEP || s.rank + KEEP > b.stocks.len()));
        let text = report(&b).join("\n");
        assert!(text.contains("續看（進過名單、還在前 20 名）") && text.contains("離開名單：1199 股98（第 30 名）") && text.contains("今天新進") && text.contains("12-21 進名單"), "{text}");
        // 存檔再讀回來一樣；以前的檔（沒有這幾欄）也讀得到
        let s = serde_json::to_string(&b).unwrap();
        assert_eq!(serde_json::from_str::<Ranking>(&s).unwrap(), b);
        let mut old = serde_json::to_value(&a).unwrap();
        for k in ["list_before", "gone", "keep_tested"] {
            old.as_object_mut().unwrap().remove(k);
        }
        old["stocks"].as_array_mut().unwrap().iter_mut().for_each(|s| drop(s.as_object_mut().unwrap().remove("since")));
        let old: Ranking = serde_json::from_value(old).unwrap();
        assert!(old.keep_tested.is_none() && old.kept(true).is_empty() && old.top().len() == 10);
    }

    /// 名單上的燈號一定是同一邊的顏色（名單範圍約 270 檔）
    #[test]
    fn names_on_the_list_have_the_matching_light() {
        for n in 130..=300 {
            for place in 1..=KEEP {
                let light = |rank: usize| crate::stockturn::probs::stock_light(Some(UP20.of_rank(rank, n)), Some(UP20.usual)).unwrap();
                assert!(["深紅", "紅", "淺紅"].contains(&light(place)), "{n} 檔的第 {place} 名是 {}", light(place));
                assert!(["深綠", "綠", "淺綠"].contains(&light(n + 1 - place)), "{n} 檔的倒數第 {place} 名是 {}", light(n + 1 - place));
            }
        }
    }

    #[test]
    fn best_first_worst_last_ties_by_id() {
        let one = |id: &str, name: &str, s: f64| (id.to_string(), name.to_string(), s, vec![]);
        let r = order(vec![one("3", "c", 1.0), one("2", "b", 1.0), one("1", "a", -2.0), one("4", "d", 5.0)], &[UP20, UP30]);
        assert_eq!(r.iter().map(|x| (x.stock_id.as_str(), x.rank)).collect::<Vec<_>>(), [("4", 1), ("2", 2), ("3", 3), ("1", 4)]);
        let r = ranking(99);
        assert_eq!((r.top().len(), r.top()[0].stock_id.as_str(), r.top()[0].rank), (10, "1199", 1));
        assert_eq!((r.bottom().len(), r.bottom()[0].stock_id.as_str(), r.bottom()[9].rank), (10, "1101", 90));
        assert_eq!(ranking(7).top().len() + ranking(7).bottom().len(), 6, "檔數太少時兩邊不重疊");
        let text = report(&r).join("\n");
        assert!(text.contains("  1. 1199 股98") && text.contains(" 99. 1101 股0") && text.contains("不是一定會跌"), "{text}");
    }

    #[test]
    fn logged_once_and_only_before_the_next_open() {
        let at = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap();
        let early = |day: &str, now: &str| in_time(Path::new("沒有這個資料夾"), d(day), at(now));
        assert!(early("2026-12-21", "2026-12-21 23:10") && early("2026-12-21", "2026-12-22 00:49"));
        assert!(!early("2026-12-21", "2026-12-22 09:00") && !early("2026-12-21", "2026-12-22 14:00"));
        // 週五的名單週六、週日補跑都還來得及，週一開盤就不行
        assert!(early("2026-12-18", "2026-12-20 22:00") && !early("2026-12-18", "2026-12-21 09:00"));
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
        let model: i64 = con.query_row("SELECT DISTINCT model FROM stock_rank_log", [], |r| r.get(0)).unwrap();
        assert_eq!(model, 202_607, "記的是哪一段的模型");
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
        assert!(outcomes(&con, LOG).unwrap().is_empty(), "還沒有紀錄表");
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
            let stocks = (0..60).map(|i| Ranked { up: None, up30: None, stock_id: format!("{}", 1101 + i), stock_name: String::new(), rank: i + 1, score: -(i as f64), reasons: vec![], since: None }).collect();
            assert_eq!(log(&con, &Ranking { as_of: date(k).parse().unwrap(), stocks, ..ranking(60) }).unwrap(), 60);
        }
        con
    }

    #[test]
    fn places_never_go_up_toward_the_back() {
        // 100 檔、40 天：前 20 檔漲、最後 20 檔跌，中間一半一半；第 3 組故意比第 2 組好
        let day = |k: usize| {
            let v: Vec<(f64, f64)> = (0..100)
                .map(|i| {
                    let up = match i {
                        5..10 => !k.is_multiple_of(5),
                        0..20 => !k.is_multiple_of(10),
                        80.. => k.is_multiple_of(5),
                        _ => (i + k).is_multiple_of(2),
                    };
                    ((i as f64 + 0.5) / 100.0, f64::from(u8::from(up)))
                })
                .collect();
            (v.iter().map(|x| x.1).sum::<f64>() / 100.0, v)
        };
        let p = Places::fit((0..40).map(day));
        assert!((p.usual - 0.51).abs() < 0.01, "{}", p.usual);
        assert!(p.diff.windows(2).all(|w| w[0] >= w[1] - 1e-12), "{:?}", p.diff);
        // 前三組一起平均（0.9、0.8、0.9 → 弄平），最後面比平常低很多
        assert!(p.of_rank(1, 100) > 0.84 && p.of_rank(100, 100) < 0.25);
        // 組和組之間是直線、兩端不往外延伸
        assert!((p.chance(0.05) - (p.usual + (p.diff[0] + p.diff[1]) / 2.0)).abs() < 1e-12);
        assert_eq!(p.chance(0.0), p.usual + p.diff[0]);
        assert_eq!(p.chance(1.0), p.usual + p.diff[GROUPS_OF_DAY - 1]);
    }

    #[test]
    fn lists_show_how_far_they_got_before_the_month_is_over() {
        let con = sample(30, &[0, 9, 10, 27, 29]);
        for k in 0..30 {
            con.execute("INSERT INTO daily_bars VALUES ('TAIEX', ?1, 1, 100)", [date(k)]).unwrap();
        }
        let all = so_far(&con, LOG).unwrap();
        // 第 0、9 天的滿一個月了（停在第 20 天），第 29 天的隔天還沒收盤
        assert_eq!(all.iter().map(|s| (s.date.to_string(), s.days, s.etf)).collect::<Vec<_>>(), [(date(0), 20, None), (date(9), 20, None), (date(10), 19, None), (date(27), 2, None)]);
        assert_eq!(done_text(&all), None, "資料庫裡沒有 0050 就不比");
        let v = all[2..].to_vec();
        assert_eq!(so_far_text(&all), so_far_text(&v), "滿一個月的不算在裡面");
        // 不看好的 73 → 71；看好的 9 檔 127 → 129，除過息的那一檔 77 → 79
        assert!((v[1].bottom - (71.0 / 73.0 - 1.0)).abs() < 1e-12);
        assert!((v[1].top - (9.0 * (129.0 / 127.0 - 1.0) + (79.0 / 77.0 - 1.0)) / 10.0).abs() < 1e-12);
        assert!(v[1].bottom < v[1].all && v[1].all < v[1].top);
        let one = so_far_text(&v[1..]).unwrap();
        assert!(one.contains("的名單過了 2 天：看好的平均漲 1.7%、不看好的平均跌 2.7%，全部股票平均跌 ") && one.ends_with("才過幾天，還看不出好壞；滿一個月才算答案。"), "{one}");
        let two = so_far_text(&v).unwrap();
        assert!(two.starts_with("還沒滿一個月的 2 份名單，平均過了 1") && two.ends_with("以前過了 10 天，看好的平均只比全部多 0.6 個百分點、不看好的少 1.2 個百分點。"), "{two}");
        assert_eq!((so_far_text(&[]), so_far_text(&all[..2]), done_text(&[])), (None, None, None));
        // 有 0050 的時候一起比：100 天天漲 1，除過一次息
        for k in 0..30 {
            con.execute("INSERT INTO daily_bars (stock_id, date, volume, close) VALUES ('0050', ?1, 1, ?2)", rusqlite::params![date(k), 100.0 + k as f64]).unwrap();
        }
        let all = so_far(&con, LOG).unwrap();
        assert!((all[0].etf.unwrap() - 0.20).abs() < 1e-12 && (all[3].etf.unwrap() - (129.0 / 127.0 - 1.0)).abs() < 1e-12, "{all:?}");
        assert!(so_far_text(&all[3..]).unwrap().contains("，0050 漲 1.6%。才過幾天"));
        let done = done_text(&all).unwrap();
        assert!(done.starts_with("滿一個月的 2 份名單：看好的平均漲 ") && done.contains("同一段時間 0050 漲 19.2%") && done.contains("份、沒贏的 ") && done.ends_with("滿半年再下結論。"), "{done}");
        // 沒有紀錄表就是空的
        assert!(so_far(&Connection::open_in_memory().unwrap(), LOG).unwrap().is_empty());
    }

    #[test]
    fn outcomes_need_twenty_trading_days() {
        let con = sample(30, &[0, 9, 10]);
        let got = outcomes(&con, LOG).unwrap();
        let want = Outcome { all: 0.5, top: 1.0, bottom: 0.0, kept: None };
        assert_eq!((got[&date(0)], got[&date(9)], got[&date(10)]), (Some(want), Some(want), None), "第 10 天的還沒滿 20 個交易日");
        // 除息那檔沒有還原的話是跌的
        con.execute("DELETE FROM dividend_events", []).unwrap();
        assert_eq!(outcomes(&con, LOG).unwrap()[&date(0)].unwrap().top, 0.9);
        // 第 9 天：第 1 名（漲）換到第 11 名、最後一名（跌）換到倒數第 11 名：續看的，兩邊都比全部股票好 0.5
        let swap = |a: i64, b: i64| {
            for (x, y) in [(a, 999), (b, a), (999, b)] {
                con.execute("UPDATE stock_rank_log SET rank = ?2 WHERE date = ?3 AND rank = ?1", rusqlite::params![x, y, date(9)]).unwrap();
            }
        };
        con.execute("INSERT INTO dividend_events VALUES ('1101', ?1, 104, 54)", [date(5)]).unwrap();
        swap(1, 11);
        swap(60, 50);
        let got = outcomes(&con, LOG).unwrap();
        assert_eq!((got[&date(0)].unwrap().kept, got[&date(9)].unwrap().kept), (None, Some(0.5)));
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
        let mut data = dataset_with(230, 60, |day, sid| (0.1, ((day * 7 + sid * 13) % 31) as f32 / 100.0 - 0.15));
        for v in &mut data.x {
            *v = (rng.uniform() * 3.4 - 1.7) as f32;
        }
        for p in data.shape.chunks_exact_mut(N_SHAPE) {
            p.iter_mut().for_each(|v| *v = rng.normal() as f32);
            // 趨勢只有漲、跌兩種
            p[N_SHAPE - 2] = if rng.uniform() < 0.5 { 3.0 } else { -3.0 };
        }
        // 樹種少一點，測試才快
        let small = [Grown { depth: 2, trees: 10, min_leaf: 200.0, ..FORESTS[0] }, Grown { depth: 3, trees: 10, min_leaf: 200.0, ..FORESTS[1] }];
        let m = Model::learn_with(&data, d("2016-07-01"), "2026-12-22 14:00".into(), 4, &small).unwrap();
        let whole = Fold::new(&data, 2016).rows.len();
        assert_eq!((m.nets.len(), m.forests.len(), m.points.len(), m.z.len()), (15, 6, whole, whole));
        // 7 月起用的多學了上半年的例子，圖庫還是年初的
        assert!(m.head.library == whole && m.head.examples > whole, "{} {whole}", m.head.examples);
        assert!(!m.head.fits(d("2016-08-01")), "樹的設定不一樣");
        let head = Head { forests: FORESTS.to_vec(), ..m.head.clone() };
        assert!(head.fits(d("2016-07-01")) && head.fits(d("2016-12-31")) && !head.fits(d("2017-01-02")) && !head.fits(d("2016-06-30")));
        assert_eq!(head.since(), "2016 年 7 月");
        let dir = std::env::temp_dir().join(format!("fincial-rank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join(MODEL_FILE);
        m.save(&p).unwrap();
        let back = Model::load(&p).unwrap();
        assert!(back.head == m.head && back.nets == m.nets && back.forests == m.forests && back.points == m.points && back.z == m.z);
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
        let scores = |m: &Model| {
            let mut day = one();
            m.look_back(&mut day);
            let rows = day.hot_rows();
            (m.scores(&day, &rows), day, rows)
        };
        let ((a, day, rows), (b, _, _)) = (scores(&m), scores(&back));
        assert_eq!(a.len(), 60);
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()) && a.iter().any(|x| x.abs() > 0.1));
        // 只比一部分的列：分數是那一部分互相比的（平均是 0），多放別的列進來也不影響
        let some: Vec<u32> = rows.iter().copied().step_by(2).collect();
        let half = m.scores(&day, &some);
        assert!(half.len() == 30 && half.iter().sum::<f64>().abs() < 1e-9 && half[1] != a[2]);
        // 原因：每一檔都說得出來，而且拉高、拉低加起來，排在前面的比排在後面的高
        let s = a;
        let why = m.explain(&day, &rows);
        assert!(m.explain(&day, &some).len() == 30);
        assert!(why.len() == 60 && why.iter().all(|w| !w.is_empty() && w.windows(2).all(|x| x[0].effect.abs() >= x[1].effect.abs())));
        let mut v: Vec<(f64, f64)> = s.iter().zip(&why).map(|(s, w)| (*s, w.iter().map(|r| r.effect).sum())).collect();
        v.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mean = |v: &[(f64, f64)]| v.iter().map(|x| x.1).sum::<f64>() / v.len() as f64;
        let (top, bottom) = (mean(&v[..10]), mean(&v[50..]));
        assert!(top > 0.1 && bottom < -0.1 && top - bottom > 0.6, "{top} {bottom}");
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

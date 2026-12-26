//! 例子、線索、答案（docs/preregistration/stock_rank_ai_core.md 的「例子」和「核心 AI 學什麼」）。

use std::collections::{BTreeMap, HashMap, HashSet};
use std::io::{Read, Write};
use std::ops::RangeInclusive;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

use anyhow::{bail, ensure, Context, Result};
use chrono::{Datelike, NaiveDate};
use fincial_core::UniverseMember;
use fincial_features::ops::{self, Col};
use fincial_features::stock::{self, StockInputs, FEATURE_NAMES};
use fincial_storage::{RiskStorage, SqliteStorage, Storage, StockStorage};

use super::knn::{self, Index};
use crate::shape::{self, LOOK, NX};

/// 例子從哪一天開始、每幾個交易日取一天、看之後幾個交易日
pub const START: &str = "2005-01-01";
pub const STEP: usize = 5;
pub const H: usize = 20;
/// 一組至少幾檔才排名次、候選池至少幾檔有數字才算百分位
pub const MIN_GROUP: usize = 20;
/// 這一天起的成交量、法人 2026-12-22 早上才改成官方定稿，個股面板要當晚更新才會用到（和面板核對時分開看）
pub const LIBRARY_CHECK_FROM: &str = "2026-11-26";
/// 近鄰分數看最像的幾個、圖庫至少要幾個例子
pub const NEAR: [usize; 3] = [200, 1000, 3000];
pub const MIN_LIBRARY: usize = 5000;
/// −0.5 到 0.5 的均勻分布換成標準差 1（只是單位，讓神經網路好學）
pub const UNIT: f64 = 3.464_101_615_137_754_6;
/// 產業分類太籠統的不算（和個股面板相同）；同產業至少幾檔
const GENERIC: [&str; 3] = ["電子工業", "Index", "ETF"];
const MIN_PEERS: usize = 3;

/// 不給核心 AI 用的線索：過去的資料只抓了「到最近還熱門」的股票（當沖、借券賣出），或來源沒有留後來下市股票的（公告的現金股利），
/// 所以在過去的年份，「有沒有資料」會洩漏這檔後來還紅不紅（2026-12-23 查出來的，docs/preregistration/stock_range_300.md）。
/// 每一檔都當缺值；要等過去的資料補齊了才能再用
pub const LEAKING: [&str; 4] = ["day_trade_ratio_20", "sbl_ratio", "sbl_chg_20", "cash_div_yield"];

/// 核心 AI 用的個股線索（[`LEAKING`] 以外的）
pub fn used() -> impl Iterator<Item = &'static str> {
    FEATURE_NAMES.iter().copied().filter(|n| !LEAKING.contains(n))
}

/// 當天自己沒有資料就當缺值的欄
const DAY_TRADE: &str = "day_trade_ratio_20";
/// 當沖比例用幾天前的（從最近的找起，找到就用）：檢驗用當天的
pub const SAME_DAY: RangeInclusive<usize> = 0..=0;
/// 每晚上線時：這一檔的當沖已經同步到那天（2026-12-22 起每晚用官方的全市場表格補），就和 [`SAME_DAY`] 一樣；
/// 那晚沒補到的才沿用最近一次有的，最多 7 個交易日前
pub const LAST_KNOWN: RangeInclusive<usize> = 0..=7;
/// 當沖的同步進度（`sync_log` 的資料集名稱）
const DAY_TRADE_DATA: &str = "TaiwanStockDayTrading";

/// 線索的欄：個股面板的特徵、產業相對強弱、形狀、近鄰、大盤狀態
pub const N_STOCK: usize = FEATURE_NAMES.len();
pub const IND: usize = N_STOCK;
pub const SHAPE: usize = IND + 1;
pub const N_SHAPE: usize = NX + 2;
pub const NB: usize = SHAPE + N_SHAPE;
pub const MARKET: usize = NB + NEAR.len();
pub const WIDTH: usize = MARKET + 3;

/// 每一欄的名稱（模型檔裡寫給別的程式看的）
pub fn columns() -> Vec<String> {
    let mut v: Vec<String> = FEATURE_NAMES.iter().map(|n| (*n).to_string()).collect();
    v.push("industry_strength".into());
    v.extend((1..=NX).map(|i| format!("shape_{i}")));
    v.extend(["trend", "confirm_gap"].map(String::from));
    v.extend(NEAR.map(|n| format!("alike_{n}")));
    v.extend(["market_vol_20", "market_ret_60", "market_high_gap"].map(String::from));
    v
}

/// 六組線索
pub const GROUPS: [&str; 6] = ["價格技術", "籌碼", "營收財報", "形狀", "近鄰", "大盤狀態"];

/// 每一欄屬於哪一組
pub fn group_of(col: usize) -> usize {
    const CHIPS: [&str; 22] = [
        "foreign_net_5", "foreign_net_20", "trust_net_5", "trust_net_20", "dealer_net_5", "foreign_streak", "trust_streak", "margin_chg_5",
        "margin_chg_20", "short_chg_20", "short_margin_ratio", "margin_util", "shortable", "foreign_ratio", "foreign_ratio_chg_5",
        "foreign_ratio_chg_20", "foreign_ratio_chg_60", "sbl_ratio", "sbl_chg_20", "lend_fee_20", "day_trade_ratio_20", "dealer_streak",
    ];
    const BOOKS: [&str; 19] = [
        "ep", "is_loss", "bp", "dividend_yield", "rev_yoy", "rev_yoy_3m", "rev_mom", "rev_accel", "rev_days_since", "gross_margin_ttm",
        "op_margin_ttm", "roe_ttm", "roa_ttm", "eps_yoy", "gross_margin_chg_yoy", "debt_ratio", "ocf_to_assets_ttm", "accruals_ttm", "cash_div_yield",
    ];
    match FEATURE_NAMES.get(col) {
        Some(n) if CHIPS.contains(n) => 1,
        Some(n) if BOOKS.contains(n) => 2,
        Some(_) => 0,
        None if col == IND => 0,
        None if col < NB => 3,
        None if col < MARKET => 4,
        None => 5,
    }
}

/// 一個例子：一檔股票的一天
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Row {
    /// 第幾個日子（[`Dataset::days`]）、第幾檔（[`Dataset::sids`]）
    pub day: u32,
    pub sid: u32,
    /// 當時候選池裡的成交金額名次（1 起；0＝不在候選池，也就是冷門）
    pub liq: u16,
    /// 當時在不在選股範圍（個股面板，約 100 檔）
    pub panel: bool,
    /// 結果知道的那一天（還不知道是 None）
    pub known: Option<NaiveDate>,
    /// 平常一個月的漲跌幅度
    pub m: f32,
    /// 20 個交易日後的漲跌（對數；還不知道是 NaN）
    pub ret: f32,
    /// `ret` ÷ `m`
    pub rel: f32,
    /// 隔天開盤到 20 天後開盤的漲跌（對數；沒有是 NaN）
    pub open: f32,
}

impl Row {
    /// 每個位元都一樣（NaN 也算一樣）
    pub fn same(&self, o: &Self) -> bool {
        let bits = |r: &Self| [r.m, r.ret, r.rel, r.open].map(f32::to_bits);
        (self.day, self.sid, self.liq, self.panel, self.known) == (o.day, o.sid, o.liq, o.panel, o.known) && bits(self) == bits(o)
    }

    pub fn hot(&self) -> bool {
        self.liq > 0
    }

    /// 20 個交易日後比今天高（1／0；還不知道是 NaN）
    pub fn up(&self) -> f64 {
        if self.ret.is_nan() { f64::NAN } else { f64::from(u8::from(self.ret > 0.0)) }
    }
}

pub struct Dataset {
    pub days: Vec<NaiveDate>,
    pub sids: Vec<String>,
    /// 每一檔第一次進候選池的調整日
    pub entry: Vec<NaiveDate>,
    /// 照日子、股票排
    pub rows: Vec<Row>,
    /// 線圖形狀、趨勢、離確認價位多遠（沒換成百分位的；找近鄰用），一列 [`N_SHAPE`] 個
    pub shape: Vec<f32>,
    /// 一列 [`WIDTH`] 個線索
    pub x: Vec<f32>,
}

/// 一檔股票的一個例子（還沒和別檔比）
pub struct Raw {
    /// 加權指數日曆的第幾天
    pub cal: usize,
    pub m: f64,
    pub ret: f64,
    pub open: f64,
    pub known: Option<NaiveDate>,
    pub feat: Vec<f32>,
    pub shape: [f32; N_SHAPE],
}

/// 一檔股票在 `grid`（日曆的第幾天）的例子。價格有說不通的跳動（超過漲跌停）的例子不用。
/// `day_trade`：當沖比例用幾天前的（[`SAME_DAY`]、[`LAST_KNOWN`]）。回傳（例子, 不用的有幾個）
pub fn examples_of(
    calendar: &[NaiveDate],
    market: &[Option<f64>],
    inp: &StockInputs,
    frame: &shape::Frame,
    grid: &HashSet<usize>,
    day_trade: &RangeInclusive<usize>,
) -> (Vec<Raw>, usize) {
    let pos: HashMap<NaiveDate, usize> = calendar.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    // 自己的第 k 個交易日 → 日曆的第幾天
    let cal: Vec<Option<usize>> = frame.dates.iter().map(|d| pos.get(d).copied()).collect();
    let ks: Vec<usize> = (LOOK..frame.dates.len()).filter(|&k| cal[k].is_some_and(|c| grid.contains(&c))).collect();
    if ks.is_empty() {
        return (Vec::new(), 0);
    }
    let samples = shape::samples_at(&inp.stock_id, frame, None, ks, |_| true);
    let adj = stock::adjust(calendar, inp);
    let feats = stock::stock_features(calendar, market, inp);
    let open = stock::forward_open_returns(&adj, H);
    // 當沖比例：面板會把中間的缺值補 0，用到了「後來還有資料」；站在當天不知道，所以當天自己沒有資料就是缺值
    let day_trades: HashSet<NaiveDate> = inp.series.iter().filter(|p| p.series == "dt:Volume").map(|p| p.date).collect();
    let mut jumps = vec![0u32; calendar.len() + 1];
    for (i, j) in adj.discontinuity.iter().enumerate() {
        jumps[i + 1] = jumps[i] + u32::from(*j);
    }
    let (mut k, mut dropped) = (0, 0);
    let out = samples
        .into_iter()
        .filter_map(|s| {
            while frame.dates[k] < s.date {
                k += 1;
            }
            let c = cal[k]?;
            let first = frame.dates[k - LOOK];
            let from = calendar.partition_point(|d| *d <= first);
            let end = frame.dates.get(k + H).copied();
            let to = end.map_or(c, |d| calendar.partition_point(|x| *x <= d) - 1);
            if jumps[to + 1] > jumps[from] {
                dropped += 1;
                return None;
            }
            let mut shape = [0.0; N_SHAPE];
            for (o, v) in shape.iter_mut().zip(s.x.iter().chain([&s.trend, &s.gap])) {
                *o = *v as f32;
            }
            Some(Raw {
                cal: c,
                m: s.m,
                ret: end.map_or(f64::NAN, |_| (frame.close[k + H] / frame.close[k]).ln()),
                open: open[c].map_or(f64::NAN, |v| (1.0 + v).ln()),
                known: end,
                feat: feats
                    .iter()
                    .map(|(name, col)| {
                        let v = if *name == DAY_TRADE {
                            let known = day_trade.clone().filter(|b| *b <= c).find(|b| day_trades.contains(&calendar[c - b]));
                            known.and_then(|b| col[c - b])
                        } else {
                            col[c]
                        };
                        v.map_or(f32::NAN, |v| v as f32)
                    })
                    .collect(),
                shape,
            })
        })
        .collect();
    (out, dropped)
}

/// 答案：名次換成 −0.5～0.5（一樣大的取平均名次），再乘 [`UNIT`]
pub fn rank_labels(v: &[f64]) -> Vec<f32> {
    let n = v.len() as f64;
    let mut order: Vec<usize> = (0..v.len()).collect();
    order.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let (mut out, mut lo) = (vec![0.0; v.len()], 0.0);
    for same in order.chunk_by(|&a, &b| v[a] == v[b]) {
        let mid = lo + same.len() as f64 / 2.0;
        for &i in same {
            out[i] = ((mid / n - 0.5) * UNIT) as f32;
        }
        lo += same.len() as f64;
    }
    out
}

/// `v` 在 `pool`（由小到大）裡排在第幾百分位（一樣大的取中間）減 0.5，再乘 [`UNIT`]；缺值是 0
pub fn percentile(pool: &[f32], v: f32) -> f32 {
    if v.is_nan() || pool.len() < MIN_GROUP {
        return 0.0;
    }
    let lo = pool.partition_point(|p| *p < v);
    let hi = pool.partition_point(|p| *p <= v);
    (((lo + hi) as f64 / 2.0 / pool.len() as f64 - 0.5) * UNIT) as f32
}

/// 大盤狀態（固定的換算）：20 天波動、60 天漲跌、離一年高點多遠
pub fn market_state(close: &[f64], i: usize) -> [f32; 3] {
    if i < 250 {
        return [0.0; 3];
    }
    let r: Vec<f64> = (i - 19..=i).map(|k| (close[k] / close[k - 1]).ln()).collect();
    let vol = ops::std(&r) * 252f64.sqrt();
    let high = close[i - 249..=i].iter().copied().fold(f64::MIN, f64::max);
    [((vol / 0.16).ln() / 0.5) as f32, ((close[i] / close[i - 60] - 1.0) / 0.10) as f32, ((close[i] / high - 1.0 + 0.08) / 0.10) as f32]
}

/// `items` 平均分給幾個執行緒，每個執行緒先用 `init` 準備自己的東西；結果照原本的順序
pub fn par<T: Sync, S, R: Send>(threads: usize, items: &[T], init: impl Fn() -> Result<S> + Sync, f: impl Fn(&mut S, &T) -> Result<R> + Sync) -> Result<Vec<R>> {
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<R>>> = items.iter().map(|_| Mutex::new(None)).collect();
    std::thread::scope(|s| {
        let work: Vec<_> = (0..threads.clamp(1, items.len().max(1)))
            .map(|_| {
                s.spawn(|| -> Result<()> {
                    let mut state = init()?;
                    while let Some((i, item)) = Some(next.fetch_add(1, Ordering::Relaxed)).and_then(|i| Some((i, items.get(i)?))) {
                        let r = f(&mut state, item)?;
                        *slots[i].lock().expect("沒有執行緒出錯") = Some(r);
                    }
                    Ok(())
                })
            })
            .collect();
        work.into_iter().try_for_each(|w| w.join().expect("執行緒出錯"))
    })?;
    Ok(slots.into_iter().map(|m| m.into_inner().expect("沒有執行緒出錯").expect("每一個都做完了")).collect())
}

/// 每一檔的產業（和個股面板相同的挑法）
fn industries(store: &SqliteStorage) -> Result<HashMap<String, String>> {
    Ok(store
        .securities()?
        .into_iter()
        .filter_map(|s| {
            let pick = s.industries.iter().find(|i| !GENERIC.contains(&i.as_str())).or(s.industries.first())?.clone();
            Some((s.stock_id, pick))
        })
        .collect())
}

/// 候選池：每個調整日的（股票 → 成交金額名次），適用到下一個調整日（含）
pub struct Pool(BTreeMap<NaiveDate, HashMap<String, u16>>);

impl Pool {
    pub fn new(members: &[UniverseMember]) -> Self {
        let mut out: BTreeMap<NaiveDate, HashMap<String, u16>> = BTreeMap::new();
        for m in members {
            out.entry(m.rebalance_date).or_default().insert(m.stock_id.clone(), m.liquidity_rank as u16);
        }
        Self(out)
    }

    /// `day` 當天適用的名單（前一個調整日決定的）
    pub fn on(&self, day: NaiveDate) -> Option<&HashMap<String, u16>> {
        self.0.range(..day).next_back().map(|x| x.1)
    }
}

/// 和資料庫裡個股面板比對的結果：比了幾格、不一樣的（日期、股票、欄、面板的數字、這裡的數字）
#[derive(Default)]
pub struct PanelCheck {
    pub cells: usize,
    /// 價格有說不通的跳動、沒用的例子
    pub jumps: usize,
    /// 產業相對強弱：同業裡有沒用的例子、沒辦法比的
    pub skipped: usize,
    /// 當沖比例：面板用後來的資料補 0、這裡當缺值的，或面板是缺值、這裡沿用前幾天的
    pub filled_later: usize,
    /// 只建一天時：幾檔的當沖已經同步到那天
    pub day_trade_ready: usize,
    pub different: Vec<(NaiveDate, String, &'static str, f64, f64)>,
    /// 建整份時：「有沒有資料」可能洩漏後來的事的線索（哪一種後來、線索、那群的缺值比例、其他的）
    pub telling: Vec<(&'static str, &'static str, f64, f64)>,
    /// 只建一天時：每一檔原本的線索（換成百分位以前，照 [`FEATURE_NAMES`]；缺值是 NaN）
    pub raw: HashMap<String, Vec<f32>>,
}

/// 要建哪些日子
enum Span {
    /// 從 [`START`] 起每 [`STEP`] 個交易日一天；`latest`：最後一個交易日不在格子上時也加進來
    Grid { latest: bool },
    /// 只有一天（沒給就是最後一個交易日）、只有那天候選池和名單範圍裡的股票
    Day(Option<NaiveDate>),
    /// 這幾天（由早到晚）、只有其中任何一天在候選池裡的，和最後一天名單範圍裡的股票
    Days(Vec<NaiveDate>),
}

/// `day` 那天名單的範圍：成交金額前 300 名裡、進過候選池、資料齊的（`fincial universe` 每月算好存在資料庫；
/// docs/preregistration/stock_range_300.md，使用者 2026-12-23「直接換」）。資料庫還沒有這張表時是空的
pub fn listed_on(store: &SqliteStorage, day: NaiveDate) -> Result<HashSet<String>> {
    Ok(range_on(store, day)?.into_iter().filter(|m| m.complete).map(|m| m.stock_id).collect())
}

/// `day` 那天名單的範圍，資料不齊的也在裡面（要說為什麼沒有排）
pub fn range_on(store: &SqliteStorage, day: NaiveDate) -> Result<Vec<UniverseMember>> {
    let all = store.list_range()?;
    let last = all.iter().map(|m| m.rebalance_date).filter(|d| *d <= day).max();
    Ok(all.into_iter().filter(|m| Some(m.rebalance_date) == last).collect())
}

/// 從資料庫建整份資料（還沒有近鄰分數，之後用 [`Dataset::set_neighbours`]）；順便和資料庫裡的個股面板逐格比（`check`）。
/// `latest`：最後一個交易日不在格子上時也加進來（排在最後面，前面的都不變）
pub fn build(db: &Path, threads: usize, latest: bool, log: &(impl Fn(&str) + Sync), check: &mut PanelCheck) -> Result<Dataset> {
    gather(db, threads, &Span::Grid { latest }, &SAME_DAY, log, check)
}

/// 一天的候選池，加上名單範圍裡、不在候選池的（每晚打分數用；沒給日子就是最後一個交易日）。和 [`build`] 同一套算法：
/// 百分位、同業都只看候選池，所以和整份資料裡那一天的列完全一樣（還沒有近鄰分數，見 [`Dataset::near_of`]）
pub fn one_day(db: &Path, threads: usize, day: Option<NaiveDate>, day_trade: &RangeInclusive<usize>, check: &mut PanelCheck) -> Result<Dataset> {
    gather(db, threads, &Span::Day(day), day_trade, &|_: &str| {}, check)
}

/// 幾天一起建（`days` 由早到晚）：每一天候選池裡的，加上最後一天名單範圍裡的。每一列和 [`build`] 的那一天完全一樣
/// （自己寫線索的那一層要看今天、4 週前、13 週前，見 crate::stockthink）
pub fn some_days(db: &Path, threads: usize, days: &[NaiveDate], day_trade: &RangeInclusive<usize>) -> Result<Dataset> {
    gather(db, threads, &Span::Days(days.to_vec()), day_trade, &|_: &str| {}, &mut PanelCheck::default())
}

fn gather(
    db: &Path,
    threads: usize,
    span: &Span,
    day_trade: &RangeInclusive<usize>,
    log: &(impl Fn(&str) + Sync),
    check: &mut PanelCheck,
) -> Result<Dataset> {
    let store = SqliteStorage::open(db)?;
    let taiex = store.daily_bars("TAIEX", None, None)?;
    let calendar: Vec<NaiveDate> = taiex.iter().map(|b| b.date).collect();
    let close: Vec<f64> = taiex.iter().map(|b| fincial_core::decimal::to_f64(b.close)).collect();
    let market = ops::pct_change(&ops::align_exact(&calendar, &store.series("tri:TAIEX:price", None, None)?), 1);
    ensure!(!calendar.is_empty(), "沒有加權指數的日 K");
    let grid_list: Vec<usize> = match span {
        Span::Grid { latest } => {
            let start: NaiveDate = START.parse()?;
            let first = calendar.partition_point(|d| *d < start);
            let mut v: Vec<usize> = (first..calendar.len()).step_by(STEP).collect();
            if *latest && v.last() != Some(&(calendar.len() - 1)) {
                v.push(calendar.len() - 1);
            }
            v
        }
        Span::Day(None) => vec![calendar.len() - 1],
        Span::Day(Some(d)) => vec![calendar.binary_search(d).ok().with_context(|| format!("{d} 不是交易日"))?],
        Span::Days(v) => {
            ensure!(!v.is_empty() && v.is_sorted(), "日子要由早到晚");
            v.iter().map(|d| calendar.binary_search(d).ok().with_context(|| format!("{d} 不是交易日"))).collect::<Result<_>>()?
        }
    };
    let grid: HashSet<usize> = grid_list.iter().copied().collect();
    let members = store.universe()?;
    let pool = Pool::new(&members);
    // 只建一天（幾天）時，只要那天候選池裡的，和名單範圍裡的
    let only: Option<HashSet<String>> = match span {
        Span::Grid { .. } => None,
        Span::Day(_) | Span::Days(_) => {
            let mut who = listed_on(&store, calendar[grid_list[grid_list.len() - 1]])?;
            for c in &grid_list {
                who.extend(pool.on(calendar[*c]).context("那天還沒有候選池")?.keys().cloned());
            }
            Some(who)
        }
    };
    let mut entry: BTreeMap<String, NaiveDate> = BTreeMap::new();
    for m in &members {
        let e = entry.entry(m.stock_id.clone()).or_insert(m.rebalance_date);
        *e = (*e).min(m.rebalance_date);
    }
    let mut ids: Vec<String> = Vec::new();
    for id in entry.keys().filter(|id| only.as_ref().is_none_or(|p| p.contains(*id))) {
        if store.last_synced("TaiwanStockDividendResult", id)?.is_some() {
            ids.push(id.clone());
        }
    }
    // 只建一天：當沖已經同步到那天的股票
    let mut ready: HashSet<&str> = HashSet::new();
    if only.is_some() {
        for id in &ids {
            if store.last_synced(DAY_TRADE_DATA, id)?.is_some_and(|d| d >= calendar[grid_list[grid_list.len() - 1]]) {
                ready.insert(id);
            }
        }
        check.day_trade_ready = ready.len();
    }
    log(&format!("{} 檔股票、{} 個日子（{}～{}）", ids.len(), grid_list.len(), calendar[grid_list[0]], calendar[grid_list[grid_list.len() - 1]]));

    // 一檔一檔算自己的線索和結果
    let (raws, jumps): (Vec<Vec<Raw>>, Vec<usize>) = par(
        threads,
        &ids,
        || Ok((SqliteStorage::open(db)?, shape::open(db)?)),
        |(store, conn), id| {
            let Some(frame) = shape::frame_from(conn, id, START, None, LOOK + 1)? else { return Ok((Vec::new(), 0)) };
            // 已經同步到那天的，和檢驗時一樣只看當天（那天沒有這一檔就是缺值）
            let day_trade = if *day_trade == LAST_KNOWN && ready.contains(id.as_str()) { &SAME_DAY } else { day_trade };
            Ok(examples_of(&calendar, &market, &StockInputs::load(store, id)?, &frame, &grid, day_trade))
        },
    )?
    .into_iter()
    .unzip();
    check.jumps = jumps.iter().sum();
    let day_of: HashMap<usize, u32> = grid_list.iter().enumerate().map(|(i, c)| (*c, i as u32)).collect();
    let mut order: Vec<(u32, u32, u32)> = Vec::new();
    for (s, v) in raws.iter().enumerate() {
        order.extend(v.iter().enumerate().map(|(k, r)| (day_of[&r.cal], s as u32, k as u32)));
    }
    order.sort_unstable();
    log(&format!("{} 個例子", order.len()));

    let days: Vec<NaiveDate> = grid_list.iter().map(|c| calendar[*c]).collect();
    let mut rows = Vec::with_capacity(order.len());
    let mut shapes = Vec::with_capacity(order.len() * N_SHAPE);
    let mut x = vec![0.0f32; order.len() * WIDTH];
    for (n, &(day, sid, k)) in order.iter().enumerate() {
        let r = &raws[sid as usize][k as usize];
        let liq = pool.on(days[day as usize]).and_then(|p| p.get(&ids[sid as usize])).copied().unwrap_or(0);
        rows.push(Row { day, sid, liq, panel: false, known: r.known, m: r.m as f32, ret: r.ret as f32, rel: (r.ret / r.m) as f32, open: r.open as f32 });
        shapes.extend_from_slice(&r.shape);
        let out = &mut x[n * WIDTH..][..WIDTH];
        out[..N_STOCK].copy_from_slice(&r.feat);
        out[SHAPE..SHAPE + N_SHAPE].copy_from_slice(&r.shape);
        out[MARKET..].copy_from_slice(&market_state(&close, r.cal));
    }
    if only.is_some() {
        check.raw = raws.iter().zip(&ids).filter_map(|(r, id)| Some((id.clone(), r.first()?.feat[..FEATURE_NAMES.len()].to_vec()))).collect();
    }
    drop(raws);
    let mut data = Dataset { days, entry: ids.iter().map(|id| entry[id]).collect(), sids: ids, rows, shape: shapes, x };

    // 當時的選股範圍；順便和每晚算的個股面板逐格比
    let at: HashMap<(NaiveDate, &str), usize> =
        data.rows.iter().enumerate().map(|(i, r)| ((data.days[r.day as usize], data.sids[r.sid as usize].as_str()), i)).collect();
    let names: Vec<&str> = FEATURE_NAMES.iter().copied().chain(["ind_rel_20"]).collect();
    let industry = industries(&store)?;
    let mut inside: Vec<(usize, f64)> = Vec::new();
    // 入選、但沒有例子的（價格有跳動）：那天那個產業的中位數和面板不能比
    let mut missing: HashSet<(NaiveDate, &str)> = HashSet::new();
    let same = |a: f64, b: f64, tol: f64| a.is_nan() == b.is_nan() && (a.is_nan() || (a - b).abs() <= tol * a.abs().max(1e-3));
    let last_day = days_end(&data.days);
    for p in store.stock_panel_columns(&names, data.days[0])?.into_iter().filter(|p| p.date <= last_day) {
        let Some(&i) = at.get(&(p.date, p.stock_id.as_str())) else {
            missing.extend(industry.get(&p.stock_id).map(|n| (p.date, n.as_str())));
            continue;
        };
        inside.push((i, p.values[N_STOCK].unwrap_or(f64::NAN)));
        for (j, name) in FEATURE_NAMES.iter().enumerate() {
            let (a, b) = (p.values[j].unwrap_or(f64::NAN), f64::from(data.x[i * WIDTH + j]));
            if *name == DAY_TRADE && (b.is_nan() && !a.is_nan() || a.is_nan() && !b.is_nan() && *day_trade != SAME_DAY) {
                check.filled_later += 1;
                continue;
            }
            check.cells += 1;
            if !same(a, b, 1e-6) {
                check.different.push((p.date, p.stock_id.clone(), name, a, b));
            }
        }
    }
    drop(at);
    for (i, _) in &inside {
        data.rows[*i].panel = true;
    }
    // 公式和面板一樣（同業只看入選的）
    let ind = industry_relative(&data, &industry, |r| r.panel);
    for (i, a) in inside {
        let b = f64::from(ind[i]);
        let r = &data.rows[i];
        if industry.get(&data.sids[r.sid as usize]).is_some_and(|n| missing.contains(&(data.days[r.day as usize], n.as_str()))) {
            check.skipped += 1;
            continue;
        }
        check.cells += 1;
        if !same(a, b, 1e-5) && (a - b).abs() > 1e-6 {
            check.different.push((data.days[data.rows[i].day as usize], data.sids[data.rows[i].sid as usize].clone(), "ind_rel_20", a, b));
        }
    }
    // 用的是候選池 150 檔的同業（2012 年以前入選的太少）
    for (i, v) in industry_relative(&data, &industry, Row::hot).into_iter().enumerate() {
        data.x[i * WIDTH + IND] = v;
    }
    if only.is_none() {
        // 到最後還在候選池、還在交易（最後 60 個交易日有例子）的股票，和其他的比
        let hot = pool.on(last_day);
        let still_hot: Vec<bool> = data.sids.iter().map(|s| hot.is_some_and(|p| p.contains_key(s))).collect();
        let mut still_here = vec![false; data.sids.len()];
        data.rows.iter().filter(|r| r.day as usize + 60 / STEP >= data.days.len()).for_each(|r| still_here[r.sid as usize] = true);
        let skip: Vec<bool> = data.sids.iter().map(|s| industry.get(s).is_some_and(|n| n.contains(NO_MARGIN))).collect();
        for (what, later) in [("後來還熱門", still_hot), ("後來沒有下市", still_here)] {
            check.telling.extend(telling(&data, &later, &skip).into_iter().map(|(name, a, b)| (what, name, a, b)));
        }
    }
    data.percentiles_from(0, 0..NB);
    data.drop_leaking();
    Ok(data)
}

/// 每個日子的列（連續的一段）
pub fn by_day(rows: &[Row]) -> Vec<std::ops::Range<usize>> {
    let mut out: Vec<std::ops::Range<usize>> = Vec::new();
    for (i, r) in rows.iter().enumerate() {
        match out.last_mut() {
            Some(d) if rows[d.start].day == r.day => d.end = i + 1,
            _ => out.push(i..i + 1),
        }
    }
    out
}

/// 產業相對強弱：20 天漲跌 − 當天同產業（`peer` 的股票，至少 [`MIN_PEERS`] 檔）的中位數；沒有是 NaN
fn industry_relative(data: &Dataset, industry: &HashMap<String, String>, peer: impl Fn(&Row) -> bool) -> Vec<f32> {
    let ret20 = FEATURE_NAMES.iter().position(|n| *n == "ret_20").expect("有 ret_20");
    let name = |i: usize| industry.get(&data.sids[data.rows[i].sid as usize]).map(String::as_str);
    let mut out = vec![f32::NAN; data.rows.len()];
    for d in by_day(&data.rows) {
        let mut peers: HashMap<&str, Vec<f32>> = HashMap::new();
        for i in d.clone().filter(|&i| peer(&data.rows[i])) {
            let v = data.x[i * WIDTH + ret20];
            if let (Some(n), true) = (name(i), v.is_finite()) {
                peers.entry(n).or_default().push(v);
            }
        }
        peers.retain(|_, v| v.len() >= MIN_PEERS);
        let median: HashMap<&str, f32> = peers
            .into_iter()
            .map(|(k, mut v)| {
                v.sort_by(f32::total_cmp);
                let n = v.len();
                (k, if n % 2 == 1 { v[n / 2] } else { (v[n / 2 - 1] + v[n / 2]) / 2.0 })
            })
            .collect();
        for i in d {
            out[i] = name(i).and_then(|n| median.get(n)).map_or(f32::NAN, |m| data.x[i * WIDTH + ret20] - m);
        }
    }
    out
}

/// `year` 年 1 月 1 日
pub fn new_year(year: i32) -> NaiveDate {
    NaiveDate::from_ymd_opt(year, 1, 1).expect("年")
}

/// 預測 `year` 年時可以用的例子和它們的答案
pub struct Fold {
    pub year: i32,
    /// 結果在那年 1 月 1 日以前就知道、股票在那以前就進過候選池的列
    pub rows: Vec<u32>,
    /// 答案（和 [`Dataset::rows`] 一樣長；不能用的是 NaN）：漲跌 ÷ m 的名次、漲跌的名次。
    /// 只在同一天、同一組（熱門／冷門）、這一年用得到的例子裡排，所以不會用到後來才進候選池的股票
    pub z: Vec<f32>,
    pub r: Vec<f32>,
}

impl Fold {
    pub fn new(data: &Dataset, year: i32) -> Self {
        Self::before(data, year, new_year(year))
    }

    /// 只用 `cut` 以前就知道的（一年重新訓練好幾次用；`year` 只決定亂數種子）
    pub fn before(data: &Dataset, year: i32, cut: NaiveDate) -> Self {
        let n = data.rows.len();
        let mut f = Self { year, rows: Vec::new(), z: vec![f32::NAN; n], r: vec![f32::NAN; n] };
        for d in by_day(&data.rows) {
            if data.days[data.rows[d.start].day as usize] >= cut {
                break;
            }
            for hot in [true, false] {
                let who: Vec<usize> = d
                    .clone()
                    .filter(|&i| {
                        let r = &data.rows[i];
                        r.hot() == hot && r.ret.is_finite() && r.known.is_some_and(|k| k < cut) && data.entry[r.sid as usize] < cut
                    })
                    .collect();
                if who.len() < MIN_GROUP {
                    continue;
                }
                let z = rank_labels(&who.iter().map(|&i| f64::from(data.rows[i].rel)).collect::<Vec<_>>());
                let r = rank_labels(&who.iter().map(|&i| f64::from(data.rows[i].ret)).collect::<Vec<_>>());
                for (k, &i) in who.iter().enumerate() {
                    f.z[i] = z[k];
                    f.r[i] = r[k];
                }
                f.rows.extend(who.iter().map(|&i| i as u32));
            }
        }
        f.rows.sort_unstable();
        f
    }
}

/// 最像的 200、1000、3000 個過去例子的答案平均（圖庫不夠大的是 NaN）；`z`：圖庫裡每個編號的答案
fn near_means(index: &Index, z: &[f32], q: &[f32; knn::DIM], buf: &mut Vec<(f32, u32)>) -> [f32; NEAR.len()] {
    let (mut out, mut sum) = ([f32::NAN; NEAR.len()], 0.0f64);
    for (n, (_, id)) in index.nearest(q, NEAR[NEAR.len() - 1], buf).iter().enumerate() {
        sum += f64::from(z[*id as usize]);
        if let Some(k) = NEAR.iter().position(|k| *k == n + 1) {
            out[k] = (sum / (n + 1) as f64) as f32;
        }
    }
    out
}

fn days_end(days: &[NaiveDate]) -> NaiveDate {
    days.last().copied().unwrap_or(NaiveDate::MIN)
}

/// 讀 `len` 個小數（4 個位元組一個）
pub(super) fn read_floats(f: &mut impl Read, len: usize) -> Result<Vec<f32>> {
    let (mut out, mut buf) = (Vec::with_capacity(len), vec![0u8; 1 << 16]);
    while out.len() < len {
        let part = &mut buf[..(4 * (len - out.len())).min(1 << 16)];
        f.read_exact(part)?;
        out.extend(part.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().expect("4 個位元組"))));
    }
    Ok(out)
}

const MAGIC: &[u8; 8] = b"fcrank02";

impl Dataset {
    /// 當時在候選池裡的列
    pub fn hot_rows(&self) -> Vec<u32> {
        self.pick(Row::hot)
    }

    /// 符合條件的列，照順序
    pub fn pick(&self, keep: impl Fn(&Row) -> bool) -> Vec<u32> {
        (0..self.rows.len()).filter(|&i| keep(&self.rows[i])).map(|i| i as u32).collect()
    }

    /// [`LEAKING`] 的欄全部當缺值（0，也就是最中間）
    fn drop_leaking(&mut self) {
        let cols: Vec<usize> = (0..N_STOCK).filter(|c| LEAKING.contains(&FEATURE_NAMES[*c])).collect();
        for r in self.x.chunks_exact_mut(WIDTH) {
            cols.iter().for_each(|c| r[*c] = 0.0);
        }
    }

    /// 第 `first` 列以後（要是某一天的第一列），`cols` 這些欄換成「在當天候選池裡排在第幾百分位」
    fn percentiles_from(&mut self, first: usize, cols: std::ops::Range<usize>) {
        let mut pool: Vec<f32> = Vec::new();
        for d in by_day(&self.rows).into_iter().filter(|d| d.start >= first) {
            for c in cols.clone() {
                pool.clear();
                pool.extend(d.clone().filter(|&i| self.rows[i].hot()).map(|i| self.x[i * WIDTH + c]).filter(|v| !v.is_nan()));
                pool.sort_unstable_by(f32::total_cmp);
                for i in d.clone() {
                    let v = &mut self.x[i * WIDTH + c];
                    *v = percentile(&pool, *v);
                }
            }
        }
    }

    /// 近鄰分數：最像的 200、1000、3000 個過去例子的答案（z）平均；每年只用那年用得到的例子（[`Fold`]）。
    /// `until` 年以後（不含）的不算
    pub fn set_neighbours(&mut self, until: i32, threads: usize, log: &(impl Fn(&str) + Sync)) -> Result<()> {
        self.set_neighbours_from(0, until, threads, log)
    }

    /// [`Self::set_neighbours`]，只算第 `first` 列以後的（要是某一天的第一列；前面的不動）
    pub fn set_neighbours_from(&mut self, first: usize, until: i32, threads: usize, log: &(impl Fn(&str) + Sync)) -> Result<()> {
        for row in self.x[first * WIDTH..].chunks_exact_mut(WIDTH) {
            row[NB..NB + NEAR.len()].fill(f32::NAN);
        }
        let at = |shape: &[f32], i: u32| knn::point(&shape[i as usize * N_SHAPE..][..N_SHAPE]);
        let year_of = |d: &Self, i: usize| d.days[d.rows[i].day as usize].year();
        for year in year_of(self, first)..until.min(year_of(self, self.rows.len() - 1) + 1) {
            let fold = Fold::new(self, year);
            if fold.rows.len() < MIN_LIBRARY {
                continue;
            }
            let index = Index::new(fold.rows.iter().map(|&i| (i, at(&self.shape, i))).collect());
            let ask: Vec<u32> = (first..self.rows.len()).filter(|&i| year_of(self, i) == year).map(|i| i as u32).collect();
            let parts: Vec<&[u32]> = ask.chunks(500).collect();
            let got = par(threads, &parts, || Ok(Vec::new()), |buf, part| {
                Ok(part.iter().map(|&i| near_means(&index, &fold.z, &at(&self.shape, i), buf)).collect::<Vec<_>>())
            })?;
            log(&format!("  {year}：圖庫 {} 個、問 {} 個", index.len(), ask.len()));
            for (i, v) in ask.iter().zip(got.into_iter().flatten()) {
                self.x[*i as usize * WIDTH + NB..][..NEAR.len()].copy_from_slice(&v);
            }
        }
        self.percentiles_from(first, NB..MARKET);
        Ok(())
    }

    /// 近鄰分數：用現成的圖庫（每晚打分數用；`z` 是圖庫裡每個例子的答案）。[`one_day`] 的資料才能這樣算
    pub fn near_of(&mut self, index: &Index, z: &[f32]) {
        let mut buf = Vec::new();
        for (shape, x) in self.shape.chunks_exact(N_SHAPE).zip(self.x.chunks_exact_mut(WIDTH)) {
            x[NB..MARKET].copy_from_slice(&near_means(index, z, &knn::point(shape), &mut buf));
        }
        self.percentiles_from(0, NB..MARKET);
    }

    /// 檢查有沒有偷看用：同一天、同一組裡，把結果（漲跌）隨便換給別檔。之後要重算近鄰分數
    pub fn shuffle_answers(&mut self, seed: u64) {
        let mut rng = fincial_nn::Rng::new(seed);
        for d in by_day(&self.rows) {
            for hot in [true, false] {
                let who: Vec<usize> = d.clone().filter(|&i| self.rows[i].hot() == hot && self.rows[i].ret.is_finite()).collect();
                let mut v: Vec<(f32, f32)> = who.iter().map(|&i| (self.rows[i].ret, self.rows[i].rel)).collect();
                rng.shuffle(&mut v);
                for (i, (ret, rel)) in who.into_iter().zip(v) {
                    (self.rows[i].ret, self.rows[i].rel) = (ret, rel);
                }
            }
        }
    }

    /// 存成一個檔案（建一次要一兩分鐘；之後的步驟都讀同一份）
    pub fn save(&self, path: &Path) -> Result<()> {
        let mut f = std::io::BufWriter::new(std::fs::File::create(path).with_context(|| format!("無法寫入 {}", path.display()))?);
        let date = |d: Option<NaiveDate>| d.map_or(0i32, |d| d.num_days_from_ce());
        f.write_all(MAGIC)?;
        for n in [self.days.len(), self.sids.len(), self.rows.len(), WIDTH] {
            f.write_all(&(n as u64).to_le_bytes())?;
        }
        for d in &self.days {
            f.write_all(&date(Some(*d)).to_le_bytes())?;
        }
        for (s, e) in self.sids.iter().zip(&self.entry) {
            f.write_all(&[s.len() as u8])?;
            f.write_all(s.as_bytes())?;
            f.write_all(&date(Some(*e)).to_le_bytes())?;
        }
        for r in &self.rows {
            for v in [r.day, r.sid, u32::from(r.liq), u32::from(r.panel)] {
                f.write_all(&v.to_le_bytes())?;
            }
            f.write_all(&date(r.known).to_le_bytes())?;
            for v in [r.m, r.ret, r.rel, r.open] {
                f.write_all(&v.to_le_bytes())?;
            }
        }
        for v in self.shape.iter().chain(&self.x) {
            f.write_all(&v.to_le_bytes())?;
        }
        f.flush()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let mut f = std::io::BufReader::with_capacity(1 << 20, std::fs::File::open(path).with_context(|| format!("無法讀取 {}（先建資料）", path.display()))?);
        let mut head = [0u8; 8];
        f.read_exact(&mut head)?;
        ensure!(&head == MAGIC, "資料檔的格式不對");
        let four = |f: &mut dyn Read| -> Result<[u8; 4]> {
            let mut b = [0u8; 4];
            f.read_exact(&mut b)?;
            Ok(b)
        };
        let mut n = [0usize; 4];
        for v in &mut n {
            let mut b = [0u8; 8];
            f.read_exact(&mut b)?;
            *v = u64::from_le_bytes(b) as usize;
        }
        ensure!(n[3] == WIDTH, "資料檔的欄數不對，請重建");
        let date = |b: [u8; 4]| NaiveDate::from_num_days_from_ce_opt(i32::from_le_bytes(b)).filter(|d| d.year() > 1);
        let mut days = Vec::with_capacity(n[0]);
        for _ in 0..n[0] {
            days.push(date(four(&mut f)?).context("日期")?);
        }
        let (mut sids, mut entry) = (Vec::with_capacity(n[1]), Vec::with_capacity(n[1]));
        for _ in 0..n[1] {
            let mut len = [0u8; 1];
            f.read_exact(&mut len)?;
            let mut s = vec![0u8; usize::from(len[0])];
            f.read_exact(&mut s)?;
            sids.push(String::from_utf8(s)?);
            entry.push(date(four(&mut f)?).context("日期")?);
        }
        let mut rows = Vec::with_capacity(n[2]);
        for _ in 0..n[2] {
            let mut u = [0u32; 4];
            for v in &mut u {
                *v = u32::from_le_bytes(four(&mut f)?);
            }
            let known = date(four(&mut f)?);
            let mut v = [0f32; 4];
            for v in &mut v {
                *v = f32::from_le_bytes(four(&mut f)?);
            }
            rows.push(Row { day: u[0], sid: u[1], liq: u[2] as u16, panel: u[3] != 0, known, m: v[0], ret: v[1], rel: v[2], open: v[3] });
        }
        let (shape, x) = (read_floats(&mut f, n[2] * N_SHAPE)?, read_floats(&mut f, n[2] * WIDTH)?);
        if f.read(&mut [0u8; 1])? != 0 {
            bail!("資料檔後面還有東西");
        }
        let mut data = Self { days, sids, entry, rows, shape, x };
        data.drop_leaking();
        Ok(data)
    }
}

/// 一個線索在兩群股票裡缺值的比例差這麼多，就可能洩漏後來的事。2026-12-23 量的（不含金融股）：真的會洩漏的四個，
/// 兩種比法裡大的那個差 46～71 個百分點，其他的最多 25（外資持股比例：2011 年以前，後來下市的多半沒有）
const TELLING: f64 = 0.3;
/// 不拿來比的產業：本來就沒有毛利，缺值是當時就看得到的。後來下市的剛好有好幾家是金融股（新光金、中壽），一起比會誤報
const NO_MARGIN: &str = "金融";

/// 哪些線索「有沒有資料」就看得出這檔後來怎麼了：入選的列（名單從這裡挑），`later`（例如到最後還在候選池、還沒下市）的股票和
/// 同一年其他的股票，缺值的比例差 [`TELLING`] 以上的（線索、`later` 的缺值比例、其他的）。同一年裡比，才不會把「那時候大家都還沒有這種資料」
/// 算進去。`skip` 的股票（[`NO_MARGIN`]）不比；[`LEAKING`] 已經不用，不算
fn telling(data: &Dataset, later: &[bool], skip: &[bool]) -> Vec<(&'static str, f64, f64)> {
    // 年 → `later` 的、其他的：幾列、每個線索缺幾列
    let mut years: BTreeMap<i32, [(f64, Vec<f64>); 2]> = BTreeMap::new();
    for (r, x) in data.rows.iter().zip(data.x.chunks_exact(WIDTH)).filter(|(r, _)| r.panel && !skip[r.sid as usize]) {
        let side = years.entry(data.days[r.day as usize].year()).or_insert_with(|| [0, 1].map(|_| (0.0, vec![0.0; N_STOCK])));
        let (n, missing) = &mut side[usize::from(!later[r.sid as usize])];
        *n += 1.0;
        missing.iter_mut().zip(x).for_each(|(m, v)| *m += f64::from(u8::from(v.is_nan())));
    }
    let both: Vec<_> = years.values().filter(|y| y[0].0 > 0.0 && y[1].0 > 0.0).collect();
    let n: f64 = both.iter().map(|y| y[1].0).sum();
    // 每一年照其他的有幾列加權
    let rate = |c: usize, k: usize| both.iter().map(|y| y[1].0 * y[k].1[c] / y[k].0).sum::<f64>() / n.max(1.0);
    FEATURE_NAMES
        .iter()
        .enumerate()
        .filter(|(_, name)| !LEAKING.contains(name))
        .map(|(c, name)| (*name, rate(c, 0), rate(c, 1)))
        .filter(|(_, a, b)| (a - b).abs() >= TELLING)
        .collect()
}

/// 日曆第 `c` 天的線索用只到那天的資料算（`cut`：只到那天的價格），和用全部資料算的是不是一樣（沒有偷看）：
/// 回傳不一樣的欄；那天沒有例子是 None
pub fn peeks(calendar: &[NaiveDate], market: &[Option<f64>], inp: &StockInputs, full: &shape::Frame, cut: &shape::Frame, c: usize) -> Option<Vec<String>> {
    let grid = HashSet::from([c]);
    let all = examples_of(calendar, market, inp, full, &grid, &SAME_DAY).0;
    let known: Vec<Option<f64>> = market.iter().enumerate().map(|(i, v)| if i <= c { *v } else { None }).collect();
    let past = examples_of(calendar, &known, &inp.as_of(calendar[c]), cut, &grid, &SAME_DAY).0;
    let (a, b) = (all.first()?, past.first()?);
    let names = FEATURE_NAMES.iter().map(ToString::to_string).chain((0..N_SHAPE).map(|i| format!("形狀 {i}"))).chain(["m".to_string()]);
    let va = a.feat.iter().chain(&a.shape).copied().chain([a.m as f32]);
    let vb = b.feat.iter().chain(&b.shape).copied().chain([b.m as f32]);
    Some(names.zip(va.zip(vb)).filter(|(_, (x, y))| x.to_bits() != y.to_bits() && !(x.is_nan() && y.is_nan())).map(|(n, (x, y))| format!("{n}：{x} 對 {y}")).collect())
}

/// 加權指數的日曆和每天的漲跌（[`peeks`] 用）
pub fn calendar(store: &SqliteStorage) -> Result<(Vec<NaiveDate>, Col)> {
    let calendar: Vec<NaiveDate> = store.daily_bars("TAIEX", None, None)?.iter().map(|b| b.date).collect();
    let market = ops::pct_change(&ops::align_exact(&calendar, &store.series("tri:TAIEX:price", None, None)?), 1);
    Ok((calendar, market))
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    #[test]
    fn columns_have_a_group() {
        assert_eq!((N_STOCK, WIDTH, MARKET), (68, 97, 94));
        let mut n = [0; 6];
        for c in 0..WIDTH {
            n[group_of(c)] += 1;
        }
        assert_eq!(n, [29, 21, 19, 22, 3, 3], "價格技術、籌碼、營收財報、形狀、近鄰、大盤狀態");
    }

    #[test]
    fn ranks_and_percentiles() {
        let u = |v: f64| (v * UNIT) as f32;
        assert_eq!(rank_labels(&[3.0, -1.0, 3.0, 9.0]), [u(0.0), u(-0.375), u(0.0), u(0.375)]);
        let pool: Vec<f32> = (0..40).map(|i| (i / 2) as f32).collect();
        assert_eq!(percentile(&pool, -5.0), u(-0.5));
        assert_eq!(percentile(&pool, 99.0), u(0.5));
        assert_eq!(percentile(&pool, 0.0), u(-0.475));
        assert_eq!(percentile(&pool, 9.5), u(0.0));
        assert_eq!(percentile(&pool, f32::NAN), 0.0);
        assert_eq!(percentile(&pool[..10], 3.0), 0.0, "檔數太少不算");
    }

    fn row(day: u32, sid: u32, liq: u16, ret: f32, m: f32) -> Row {
        Row { day, sid, liq, panel: false, known: Some(d("2015-12-31")), m, ret, rel: ret / m, open: f32::NAN }
    }

    /// 日子從 2015-12-01 起，每檔都在 2010 年進過候選池
    fn dataset(rows: Vec<Row>) -> Dataset {
        let (nd, ns) = (rows.iter().map(|r| r.day).max().unwrap() + 1, rows.iter().map(|r| r.sid).max().unwrap() + 1);
        let n = rows.len();
        Dataset {
            days: (0..nd).map(|k| d("2015-12-01") + chrono::Duration::days(i64::from(k))).collect(),
            sids: (0..ns).map(|k| format!("{:04}", 1000 + k)).collect(),
            entry: vec![d("2010-01-29"); ns as usize],
            rows,
            shape: vec![0.0; n * N_SHAPE],
            x: vec![0.0; n * WIDTH],
        }
    }

    /// `nd` 個日子、每天 `ns` 檔熱門股票；`f(日, 股票)` → (m, 漲跌)
    pub fn dataset_with(nd: u32, ns: u32, f: impl Fn(u32, u32) -> (f32, f32)) -> Dataset {
        let rows = (0..nd)
            .flat_map(|day| (0..ns).map(move |sid| (day, sid)))
            .map(|(day, sid)| {
                let (m, ret) = f(day, sid);
                let date = d("2015-12-01") + chrono::Duration::days(i64::from(day));
                Row { known: Some(date + chrono::Duration::days(5)), ..row(day, sid, sid as u16 + 1, ret, m) }
            })
            .collect();
        dataset(rows)
    }

    /// 熱門和冷門分開排：冷門的全部大漲，答案的平均還是 0
    #[test]
    fn a_clue_that_is_only_there_for_survivors_is_flagged() {
        // 40 檔、10 天；前 20 檔後來還在。第 3 個線索只有後來還在的有資料，第 5 個每一檔都有一成缺值
        let mut data = dataset((0..10).flat_map(|day| (0..40).map(move |sid| row(day, sid, sid as u16 + 1, 0.1, 0.2))).collect());
        data.x = vec![1.0; 400 * WIDTH];
        data.rows.iter_mut().for_each(|r| r.panel = true);
        for (i, r) in data.rows.iter().enumerate() {
            if r.sid >= 20 {
                data.x[i * WIDTH + 3] = f32::NAN;
            }
            if r.day == 4 {
                data.x[i * WIDTH + 5] = f32::NAN;
            }
        }
        let later: Vec<bool> = (0..40).map(|s| s < 20).collect();
        let none = [false; 40];
        assert_eq!(telling(&data, &later, &none), [(FEATURE_NAMES[3], 0.0, 1.0)]);
        // 不拿來比的產業：其他的 20 檔裡有 15 檔是，剩下的還是看得出來；全部都是就沒得比
        let skip = |from: u32| (0..40).map(|s| s >= from).collect::<Vec<bool>>();
        assert_eq!(telling(&data, &later, &skip(25)), [(FEATURE_NAMES[3], 0.0, 1.0)]);
        assert!(telling(&data, &later, &skip(20)).is_empty());
        // 沒有入選的不管
        data.rows.iter_mut().filter(|r| r.sid >= 20).for_each(|r| r.panel = false);
        assert!(telling(&data, &later, &none).is_empty());
        data.rows.iter_mut().for_each(|r| r.panel = true);
        // 已經不用的不再提醒
        let c = FEATURE_NAMES.iter().position(|n| *n == LEAKING[0]).unwrap();
        (0..400).filter(|i| i % 40 >= 20).for_each(|i| data.x[i * WIDTH + c] = f32::NAN);
        assert_eq!(telling(&data, &later, &none).len(), 1);
        data.drop_leaking();
        assert!((0..400).all(|i| data.x[i * WIDTH + c] == 0.0));
        assert_eq!(used().count(), N_STOCK - LEAKING.len());
    }

    #[test]
    fn hot_and_cold_are_ranked_apart() {
        let mut rows: Vec<Row> = (0..60).map(|i| row(0, i, if i < 30 { i as u16 + 1 } else { 0 }, if i < 30 { -0.1 + 0.001 * i as f32 } else { 0.5 + 0.001 * i as f32 }, 0.1)).collect();
        rows.extend((0..10).map(|i| row(1, i, 1, 0.1, 0.1)));
        rows[5].ret = f32::NAN;
        rows[5].known = None;
        let f = Fold::new(&dataset(rows), 2016);
        let sum = |v: &[f32]| v.iter().filter(|v| v.is_finite()).map(|v| f64::from(*v)).sum::<f64>();
        assert!(sum(&f.z[..30]).abs() < 1e-5 && sum(&f.z[30..60]).abs() < 1e-5);
        assert!(f.z[29] > 1.5 && f.z[30] < -1.5);
        assert!(f.z[5].is_nan() && !f.rows.contains(&5), "還不知道結果的沒有答案");
        assert!(f.z[60..].iter().all(|v| v.is_nan()) && f.rows.len() == 59, "一組太少檔不排");
        // z 除過平常的漲跌幅：漲得少、但平常不太動的那一檔名次在前面
        let mut rows: Vec<Row> = (0..30).map(|i| row(0, i, 1, 0.001 * i as f32, 0.1)).collect();
        rows[3] = row(0, 3, 1, 0.02, 0.02);
        let f = Fold::new(&dataset(rows), 2016);
        assert!(f.z[3] > f.z[29] && f.r[3] < f.r[29]);
    }

    /// 只用當時已經進過候選池的股票、結果已經知道的例子；後來才進候選池的不影響別檔的名次
    #[test]
    fn a_year_only_uses_what_was_known() {
        // 30 檔熱門、60 檔冷門；冷門的後 30 檔 2016 年才進候選池，而且都大漲
        let rows: Vec<Row> = (0..90).map(|i| row(0, i, u16::from(i < 30), if i < 60 { 0.001 * i as f32 } else { 0.9 }, 0.1)).collect();
        let mut data = dataset(rows);
        for e in &mut data.entry[60..] {
            *e = d("2016-06-30");
        }
        data.rows[7].known = Some(d("2016-01-04"));
        let (a, b) = (Fold::new(&data, 2016), Fold::new(&data, 2017));
        assert_eq!(a.rows, (0..60).filter(|i| *i != 7).collect::<Vec<u32>>(), "第 7 檔的結果 2016 年 1 月才知道");
        assert_eq!(b.rows.len(), 90);
        let last = |f: &Fold| f.z[59];
        assert!(last(&a) > 1.6 && last(&b) < 0.0, "2016 年時它是冷門裡最好的：{} {}", last(&a), last(&b));
        assert_eq!(Fold::new(&data, 2015).rows.len(), 0);
    }

    /// 打亂答案：同一天同一組裡的漲跌還是那一些，只是換了人
    #[test]
    fn shuffled_answers_stay_in_their_group() {
        let mut data = dataset((0..200).map(|i| row(i / 100, i % 100, u16::from(i % 100 < 40), i as f32 / 100.0, 0.1)).collect());
        let set = |data: &Dataset, a: usize, b: usize| {
            let mut v: Vec<u32> = data.rows[a..b].iter().map(|r| r.rel.to_bits()).collect();
            v.sort_unstable();
            v
        };
        let before = [set(&data, 0, 40), set(&data, 40, 100), set(&data, 100, 140), set(&data, 140, 200)];
        let old = data.rows.clone();
        data.shuffle_answers(1);
        assert_eq!([set(&data, 0, 40), set(&data, 40, 100), set(&data, 100, 140), set(&data, 140, 200)], before);
        assert!(data.rows.iter().zip(&old).filter(|(a, b)| a.ret == b.ret).count() < 20);
        assert!(data.rows.iter().all(|r| (r.rel - r.ret / 0.1).abs() < 1e-5), "漲跌和 ÷ m 的一起換");
    }

    #[test]
    fn the_pool_applies_after_the_rebalance_day() {
        let m = |date: &str, id: &str, k: u32| UniverseMember { rebalance_date: d(date), stock_id: id.into(), liquidity_rank: k, avg_turnover: 1.0, complete: true, rank: None };
        let p = Pool::new(&[m("2026-09-30", "A", 1), m("2026-10-30", "B", 2)]);
        assert!(p.on(d("2026-09-30")).is_none(), "調整日當天還是用前一期的");
        assert_eq!(p.on(d("2026-10-01")).unwrap().get("A"), Some(&1));
        assert_eq!(p.on(d("2026-10-30")).unwrap().get("A"), Some(&1));
        assert!(p.on(d("2026-11-02")).unwrap().get("A").is_none());
    }

    /// 近鄰分數只算最後一天，和全部重算一樣；前面的不動
    #[test]
    fn neighbours_of_the_last_day_match_a_full_run() {
        let mut rng = fincial_nn::Rng::new(6);
        let mut data = dataset_with(80, 80, |d, s| (0.1, ((d * 7 + s * 13) % 50) as f32 / 500.0));
        // 前 78 天放在 2015 年底以前，最後兩天在 2016 年
        data.days = (0..80).map(|k| d("2015-10-01") + chrono::Duration::days(k + if k >= 78 { 30 } else { 0 })).collect();
        for r in &mut data.rows {
            r.known = Some(data.days[r.day as usize] + chrono::Duration::days(3));
        }
        for (i, v) in data.shape.iter_mut().enumerate() {
            // 趨勢只有上漲、下跌兩種
            *v = if i % N_SHAPE == NX { 3.0f32.copysign(rng.normal() as f32) } else { rng.normal() as f32 };
        }
        data.set_neighbours(i32::MAX, 2, &|_: &str| {}).unwrap();
        let full = data.x.clone();
        let from = data.rows.iter().position(|r| r.day == 79).unwrap();
        assert!(full[from * WIDTH..].chunks_exact(WIDTH).any(|r| r[NB] != 0.0 && r[NB + 2] != 0.0), "2016 年有圖庫（6,240 個例子）");
        for v in &mut data.x[from * WIDTH..] {
            *v = 9.0;
        }
        data.set_neighbours_from(from, i32::MAX, 2, &|_: &str| {}).unwrap();
        for (a, b) in data.x.chunks_exact(WIDTH).zip(full.chunks_exact(WIDTH)) {
            assert_eq!(a[NB..MARKET], b[NB..MARKET]);
        }
    }

    #[test]
    fn a_saved_dataset_reads_back_the_same() {
        let mut a = dataset(vec![row(0, 0, 3, 0.1, 0.2), row(1, 1, 0, -0.1, 0.3)]);
        a.rows[1].known = None;
        a.rows[1].panel = true;
        for r in &mut a.rows {
            r.open = 0.3;
        }
        a.entry[1] = d("2016-01-29");
        a.x = (0..2 * WIDTH).map(|i| i as f32).collect();
        a.shape = (0..2 * N_SHAPE).map(|i| -(i as f32)).collect();
        let p = std::env::temp_dir().join(format!("fincial_rank_{}.bin", std::process::id()));
        a.save(&p).unwrap();
        let b = Dataset::load(&p).unwrap();
        std::fs::remove_file(&p).unwrap();
        // 以前存的檔裡會偷看的線索，讀進來就拿掉
        assert!(a.x != b.x);
        a.drop_leaking();
        assert!(a.days == b.days && a.sids == b.sids && a.entry == b.entry && a.rows == b.rows && a.shape == b.shape && a.x == b.x);
    }
}

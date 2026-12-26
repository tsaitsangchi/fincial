//! 每晚的一步（docs/preregistration/stock_think_live.md 的第 2 節）：
//! [`tonight`] 用現任的那一代排今天的名次；名單記好以後，[`learn`] 對答案、想新公式、決定要不要換代、要不要放進名單。
//!
//! 今晚的決定從下一個交易日的名單開始算，所以同一天重跑幾次，名單都一樣。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use chrono::NaiveDate;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::build::{self, A_NIGHT};
use super::evolve::{EVERY, Generation, Rival, hand_over, strength};
use super::formula::{CONDS, Formula, OPS, PACK, VIEWS};
use super::judge::{self, TO_START, Use, Who};
use super::learn::{Block, Buf, MANY, MINDS, Mind, conditions, grade, say};
use super::store::{Day, Store};
use super::table::{self, BACK, Clue};
use super::words;
use crate::stockrank::data::{H, STEP, UNIT};
use crate::stockrank::live::{Model, Ranked, outcomes};
use crate::stockrank::model::{rank_corr, standardize};
use crate::stockrank::why::Reason;

pub const OUT: &str = "stock_think.json";
/// 每晚兩種名次都記：加了自己寫的公式的、只用核心 AI 的
pub const THINK_LOG: &str = "stock_rank_think_log";
pub const CORE_LOG: &str = "stock_rank_core_log";
/// 時光機考試 2020 年以後：看好、不看好兩邊平均準多少（docs/preregistration/stock_replay.md 的結果 B）
pub const EXAM_GAIN: f64 = 0.0144;
const USES: &str = "uses";
const LEARNED: &str = "learned";
/// 一晚最多補幾個漏掉的考試日；停牌的股票，答案最多等幾個交易日
const CATCH_UP: usize = 6;
const LATE: usize = 30;
/// 影響比這小的不寫（分數一天的標準差是 1；和 crate::stockrank::why 一樣）
const LEAST: f64 = 0.03;

fn next_day(d: NaiveDate) -> NaiveDate {
    d.succ_opt().expect("日期")
}

/// 今晚給每一檔的分數
#[derive(Debug, Clone)]
pub struct Tonight {
    pub as_of: NaiveDate,
    /// 今天的名單用這一層
    pub on: bool,
    pub generation: u32,
    /// 股票 →（加了公式的分數, 只用核心 AI 的分數, 差在哪裡）
    pub score: HashMap<String, (f64, f64, Option<Reason>)>,
    /// 今天每一檔都沒有資料的線索（當作中間值）
    pub empty: Vec<String>,
    day: Day,
}

#[cfg(test)]
impl Tonight {
    /// 測試用：只有分數
    pub(crate) fn made_up(as_of: NaiveDate, score: HashMap<String, (f64, f64, Option<Reason>)>) -> Self {
        let block = Block { n: 0, x: vec![], cond: [true; 7] };
        let day = Day { date: as_of, sids: vec![], base: vec![], m: vec![], state: [0.0; 3], block, answers: vec![], done: false };
        Self { as_of, on: true, generation: 1, score, empty: vec![], day }
    }
}

fn calendar(con: &Connection) -> Result<Vec<NaiveDate>> {
    let v: Vec<String> = con.prepare("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    v.iter().map(|d| Ok(d.parse()?)).collect()
}

/// `day` 的名單由哪一代排（換代那天的名單還是原來那一代的）
fn on_duty(gens: &[Generation], day: NaiveDate) -> Option<&Generation> {
    gens.iter().find(|g| g.from.is_some_and(|f| f < day) && g.to.is_none_or(|t| t >= day))
}

/// `day` 的名單照哪一個決定（決定那天的名單還是照前一個）
fn used(uses: &[Use], day: NaiveDate) -> Option<&Use> {
    uses.iter().rev().find(|u| u.since < day)
}

/// 補上還沒有的考試日（每 [`STEP`] 個交易日一天）。模型是那天以後才訓練的就不能用（會偷看），跳過
#[allow(clippy::too_many_arguments)]
fn catch_up(store: &Store, db: &Path, model: &Model, clues: &[Clue], calendar: &[NaiveDate], day: NaiveDate, made: &str, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<()> {
    let last = store.dates()?.last().context("還沒有考試日")?.0;
    let mut t = calendar.binary_search(&last).ok().with_context(|| format!("考試日 {last} 不是交易日"))? + STEP;
    for _ in 0..CATCH_UP {
        let Some(d) = calendar.get(t).copied().filter(|d| *d <= day) else { return Ok(()) };
        if model.head.from <= d {
            let table = table::make(db, model, clues, d, d == day, threads)?;
            let cond = conditions(&store.states(d)?, table.state);
            store.put(&Day::new(table, cond), made)?;
            say(&format!("自己寫的公式：記下 {d} 這個考試日的原料"));
        } else {
            say(&format!("自己寫的公式：{d} 用的核心 AI 是那天以後才訓練的，這個考試日不算"));
        }
        t += STEP;
    }
    Ok(())
}

/// 用現任的那一代排 `day`。沒有資料庫（還沒開始）是 None
#[allow(clippy::too_many_arguments)]
pub fn tonight(db: &Path, dir: &Path, model: &Model, day: NaiveDate, made: &str, dry_run: bool, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<Option<Tonight>> {
    let Some(store) = Store::existing(dir)? else { return Ok(None) };
    let (clues, gens) = (store.clues()?, store.gens()?);
    let Some(g) = on_duty(&gens, day) else {
        say("自己寫的公式：第一代從下一個交易日開始排");
        return Ok(None);
    };
    let days = calendar(&crate::shape::open(db)?)?;
    if !dry_run {
        catch_up(&store, db, model, &clues, &days, day, made, threads, say)?;
    }
    ranked(&store, db, model, &clues, g, day, threads).map(Some)
}

/// 第一代剛寫好、下一個交易日才開始排：先照它把 `day` 排一次給頁面看（不記、不算成績）
pub fn first_look(db: &Path, dir: &Path, model: &Model, day: NaiveDate, threads: usize) -> Result<Tonight> {
    let store = Store::existing(dir)?.context("還沒開始")?;
    let (clues, gens) = (store.clues()?, store.gens()?);
    ranked(&store, db, model, &clues, gens.iter().find(|g| g.on_duty()).context("沒有現任")?, day, threads)
}

fn ranked(store: &Store, db: &Path, model: &Model, clues: &[Clue], g: &Generation, day: NaiveDate, threads: usize) -> Result<Tonight> {
    let today = match store.day(day)? {
        Some(d) => d,
        None => {
            let table = table::make(db, model, clues, day, true, threads)?;
            let cond = conditions(&store.states(day)?, table.state);
            Day::new(table, cond)
        }
    };
    let uses: Vec<Use> = store.get(USES)?.unwrap_or_default();
    let (new, core) = (say_day(&today, &g.minds), say_day(&today, &[]));
    let why = reasons(&today, &g.minds, clues, &new, &core);
    let score = today.sids.iter().zip(new.into_iter().zip(core)).zip(why).map(|((id, (a, b)), w)| (id.clone(), (a, b, w))).collect();
    Ok(Tonight { as_of: day, on: used(&uses, day).is_some_and(|u| u.on), generation: g.number, score, empty: empty(&today.block, clues), day: today })
}

fn say_day(d: &Day, minds: &[Mind]) -> Vec<f64> {
    say(&d.block, &d.base, &d.m, minds)
}

fn empty(b: &Block, clues: &[Clue]) -> Vec<String> {
    clues.iter().enumerate().filter(|(c, _)| b.x[c * 3 * b.n..][..b.n].iter().all(|v| *v == 0)).map(|(_, c)| words::plain(c)).collect()
}

/// 每個線索在每一檔加了多少分（公式用到兩個線索的一人一半；幾組平均，換算成標準化以後的分數）
fn credit(d: &Day, minds: &[Mind]) -> HashMap<u16, Vec<f64>> {
    let (n, mut buf) = (d.block.n, Buf::default());
    let mut s = d.base.clone();
    standardize(&mut s, &[0..n]);
    let mut out: HashMap<u16, Vec<f64>> = HashMap::new();
    for mind in minds {
        let mut whole: Vec<f64> = s.iter().map(|v| v * mind.beta[0]).collect();
        let values: Vec<(&Formula, Vec<f64>)> = mind.formulas.iter().zip(&mind.beta[1..]).map(|(f, b)| (f, d.block.value(f, &mut buf).into_iter().map(|v| b * v).collect())).collect();
        values.iter().for_each(|(_, v)| whole.iter_mut().zip(v).for_each(|(a, b)| *a += b));
        let mean = whole.iter().sum::<f64>() / n as f64;
        let size = (whole.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n as f64).sqrt().max(1e-9);
        for (f, v) in values {
            let parts: &[u16] = if f.op == 0 { &[f.a.0] } else { &[f.a.0, f.b.0] };
            for c in parts {
                out.entry(*c).or_insert_with(|| vec![0.0; n]).iter_mut().zip(&v).for_each(|(o, v)| *o += v / size / (parts.len() * minds.len()) as f64);
            }
        }
    }
    out
}

/// 線索今天的值在候選池裡比幾成的股票高（0～1）
fn above(b: &Block, clue: u16, k: usize) -> f64 {
    f64::from(b.x[usize::from(clue) * 3 * b.n + k]) / f64::from(PACK) / UNIT + 0.5
}

/// 每一檔加了公式以後為什麼變高、變低：主要是哪個線索、它在候選池的哪裡
fn reasons(d: &Day, minds: &[Mind], clues: &[Clue], new: &[f64], core: &[f64]) -> Vec<Option<Reason>> {
    let credit = credit(d, minds);
    (0..d.sids.len())
        .map(|k| {
            let effect = new[k] - core[k];
            let lead = credit.iter().map(|(c, v)| (*c, v[k] * effect.signum())).filter(|x| x.1 > 0.0).max_by(|a, b| a.1.total_cmp(&b.1).then(b.0.cmp(&a.0)))?.0;
            let p = above(&d.block, lead, k);
            let (part, way) = if p >= 0.5 { (p, "高") } else { (1.0 - p, "低") };
            (effect.abs() >= LEAST).then(|| Reason {
                what: format!("自己寫的公式（主要看{}，比 {:.0}% 的股票{way}）", words::short(&clues[usize::from(lead)]), (part * 100.0).floor().min(99.0)),
                effect,
            })
        })
        .collect()
}

/// 今晚學了什麼
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Learned {
    /// 對過答案的考試日
    pub answered: Vec<NaiveDate>,
    /// 新想的公式、有幾個進了各組前 400 名
    pub tried: usize,
    pub good: usize,
    /// 今晚做的決定
    pub decided: Vec<String>,
    /// 用到今天為止的答案重寫一代：250 個裡和現任一樣的、排出來的名次和現任的相關
    pub same: usize,
    pub alike: f64,
}

/// 考試日的答案（20 個交易日後的漲跌）：知道的補上，齊了的算進每個公式的成績
fn answer(store: &Store, db: &Path, calendar: &[NaiveDate], day: NaiveDate, threads: usize) -> Result<Vec<NaiveDate>> {
    let t = calendar.binary_search(&day).ok().context("不是交易日")?;
    let mut fresh = Vec::new();
    for (d, _) in store.dates()?.into_iter().filter(|d| !d.1) {
        let Ok(k) = calendar.binary_search(&d) else { continue };
        if k + H > t {
            break;
        }
        let old = store.day(d)?.with_context(|| format!("沒有 {d}"))?;
        let asked: Vec<(NaiveDate, String)> = old.sids.iter().map(|s| (d, s.clone())).collect();
        // 那天以後才知道的不用（重跑以前的日子時）
        let got: Vec<_> = table::answers(db, &asked, threads)?.into_iter().map(|a| a.filter(|a| a.1 <= day)).collect();
        let done = k + LATE <= t || old.answers.iter().zip(&got).all(|(a, b)| a.or(*b).is_some());
        store.answer(d, &got, done)?;
        if done {
            fresh.push(d);
        }
    }
    Ok(fresh)
}

/// 出生以後才知道答案的考試日，每一天的排名相關：只用核心 AI、和每一代的
pub struct Marks {
    days: Vec<(NaiveDate, f64, Vec<Option<f64>>)>,
}

impl Marks {
    fn new(store: &Store, gens: &[&Generation]) -> Result<Self> {
        let done: Vec<NaiveDate> = store.dates()?.into_iter().filter(|d| d.1).map(|d| d.0).collect();
        let seen: Vec<Vec<NaiveDate>> = gens.iter().map(|g| store.seen(g.born)).collect::<Result<_>>()?;
        let mut days = Vec::new();
        for d in done {
            let who: Vec<bool> = seen.iter().map(|s| s.binary_search(&d).is_err()).collect();
            if !who.contains(&true) {
                continue;
            }
            let day = store.day(d)?.with_context(|| format!("沒有 {d}"))?;
            let Some(core) = grade(&say_day(&day, &[]), &day.answers) else { continue };
            let each = gens.iter().zip(who).map(|(g, w)| if w { grade(&say_day(&day, &g.minds), &day.answers) } else { None }).collect();
            days.push((d, core, each));
        }
        Ok(Self { days })
    }

    /// 第 `k` 個比只用核心 AI 多多少
    fn over_core(&self, k: usize) -> Vec<f64> {
        self.days.iter().filter_map(|(_, c, v)| Some(v[k]? - c)).collect()
    }

    /// 第 `a` 個比第 `b` 個多多少（兩個都還沒看過答案的日子）
    fn over(&self, a: usize, b: usize) -> Vec<f64> {
        self.days.iter().filter_map(|(_, _, v)| Some(v[a]? - v[b]?)).collect()
    }
}

/// 推出挑戰者、換代（第 3 節）
fn generations(store: &Store, day: NaiveDate) -> Result<Vec<String>> {
    let (at, mut said, mut gens) = (next_day(day), Vec::new(), store.gens()?);
    let last = gens.last().context("還沒有第一代")?;
    let news = store.seen(at)?.len().saturating_sub(last.days);
    if news >= EVERY {
        let g = build::generation(store, last.number + 1, at, format!("多了 {news} 個考試日的新答案"))?;
        store.save(&g)?;
        said.push(format!("推出第 {} 代當挑戰者：學到 {} 的答案（多了 {news} 個考試日），想過 {} 個公式", g.number, g.through, g.tried));
        gens.push(g);
    }
    let Some(now) = gens.iter().position(Generation::on_duty) else { return Ok(said) };
    let waiting: Vec<usize> = (0..gens.len()).filter(|&k| gens[k].waiting() && gens[k].number > gens[now].number).collect();
    let who: Vec<&Generation> = std::iter::once(now).chain(waiting.iter().copied()).map(|k| &gens[k]).collect();
    let marks = Marks::new(store, &who)?;
    let rivals: Vec<Rival> = waiting.iter().enumerate().map(|(i, &k)| Rival { number: gens[k].number, gain: marks.over(i + 1, 0) }).collect();
    if let Some((number, why)) = hand_over(&marks.over_core(0), &rivals) {
        for g in &mut gens {
            if g.on_duty() {
                (g.to, g.ended) = (Some(day), Some(why.clone()));
            } else if g.number == number {
                g.from = Some(day);
            } else if g.waiting() && g.number < number {
                (g.to, g.ended) = (Some(day), Some(format!("第 {number} 代接手，沒有輪到")));
            } else {
                continue;
            }
            store.save(g)?;
        }
        said.push(format!("換成第 {number} 代：{why}"));
    }
    Ok(said)
}

/// 兩種名單都對過答案的日子：每天「看好減不看好的一半」，新的比原來的多多少
pub fn judged(con: &Connection) -> Result<Vec<(NaiveDate, f64)>> {
    let (new, core) = (outcomes(con, THINK_LOG)?, outcomes(con, CORE_LOG)?);
    new.into_iter().filter_map(|(d, a)| Some((d.parse().ok()?, a?.half() - core.get(&d).copied().flatten()?.half()))).map(Ok).collect()
}

/// 名單記好以後：對答案、想新的、換代、決定要不要放進名單。同一個交易日只做一次
pub fn learn(db: &Path, dir: &Path, t: &Tonight, now: &str, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<Learned> {
    let store = Store::existing(dir)?.context("沒有資料庫")?;
    let day = t.as_of;
    if store.get::<NaiveDate>(LEARNED)?.is_some_and(|d| d >= day) {
        say(&format!("自己寫的公式：{day} 的答案已經學過了"));
        return Ok(store.night(day)?.unwrap_or_default());
    }
    let con = crate::shape::open(db)?;
    let calendar = calendar(&con)?;
    let clues = store.clues()?;
    let days = judged(&con)?;
    let got = store.whole(|| {
        let answered = answer(&store, db, &calendar, day, threads)?;
        build::absorb(&store, &answered)?;
        let (tried, good) = build::think(&store, clues.len(), next_day(day))?;
        let mut decided = generations(&store, day)?;
        let mut uses: Vec<Use> = store.get(USES)?.unwrap_or_default();
        if let Some(u) = uses.last().and_then(|u| judge::next(u, &days, day)) {
            decided.push(u.why.clone());
            uses.push(u);
            store.set(USES, &uses)?;
        }
        for d in &decided {
            store.decide(day, now, d)?;
        }
        // 如果今晚就重寫一代，會不會不一樣
        let next = build::generation(&store, 0, next_day(day), String::new())?;
        let gens = store.gens()?;
        let duty = gens.iter().find(|g| g.on_duty()).context("沒有現任")?;
        let same = duty.minds.iter().zip(&next.minds).map(|(a, b)| a.formulas.iter().filter(|f| b.formulas.contains(f)).count()).sum();
        let out = Learned { answered, tried, good, decided, same, alike: rank_corr(&say_day(&t.day, &next.minds), &say_day(&t.day, &duty.minds)) };
        store.save_night(day, &out)?;
        store.set(LEARNED, &day)?;
        Ok(out)
    })?;
    Ok(got)
}

/// 印出來的（每晚的紀錄）
pub fn report(l: &Learned) -> Vec<String> {
    let days: Vec<String> = l.answered.iter().map(|d| d.format("%m-%d").to_string()).collect();
    let mut v = vec![format!(
        "自己寫的公式：{}；想了 {} 個新的，{} 個進了前 400 名；用最新的答案重寫一代，{} 個裡有 {} 個和現任一樣，排出來的名次 {:.0}% 相同",
        if days.is_empty() { "今晚沒有新的答案".into() } else { format!("對了 {} 的答案", days.join("、")) },
        l.tried,
        l.good,
        MINDS * MANY,
        l.same,
        100.0 * l.alike
    )];
    v.extend(l.decided.iter().map(|d| format!("自己寫的公式：{d}")));
    v
}

/// 第一次：重走考試的過程，寫出第一代（用到最新一天為止的答案），先在旁邊排
pub fn start(db: &Path, dir: &Path, model: &Model, now: &str, threads: usize, say: &(impl Fn(&str) + Sync)) -> Result<Generation> {
    let store = Store::existing(dir)?.context("還沒有原料")?;
    ensure!(store.gens()?.is_empty(), "已經有第一代了");
    let calendar = calendar(&crate::shape::open(db)?)?;
    let day = *calendar.last().context("沒有交易日")?;
    let clues = store.clues()?;
    catch_up(&store, db, model, &clues, &calendar, day, now, threads, say)?;
    answer(&store, db, &calendar, day, threads)?;
    let mut all = Vec::new();
    store.each(store.dates()?.into_iter().filter(|d| d.1).map(|d| d.0), |s| all.push(s))?;
    say(&format!("重走考試的過程：{} 個考試日，每組每季想 5,000 個公式", all.len()));
    let kept = build::retrace(&all, clues.len(), next_day(day), threads)?;
    drop(all);
    store.whole(|| {
        build::start(&store, kept)?;
        let mut g = build::generation(&store, 1, next_day(day), "第一代：考過的做法，用到最新一天為止的答案寫的".into())?;
        g.from = Some(day);
        store.save(&g)?;
        store.set(USES, &vec![Use::beside(day)])?;
        store.set(LEARNED, &day)?;
        store.decide(day, now, &format!("第 1 代上任：學到 {} 的答案，想過 {} 個公式；先在旁邊排，名單照舊", g.through, g.tried))?;
        Ok(g)
    })
}

/// 使用者說的：直接換上、不要用、照規則。從下一個交易日的名單開始
pub fn choose(dir: &Path, day: NaiveDate, on: Option<bool>, words: Option<&str>, now: &str) -> Result<Use> {
    let store = Store::existing(dir)?.context("還沒開始")?;
    let mut uses: Vec<Use> = store.get(USES)?.unwrap_or_default();
    let last = uses.last().cloned().unwrap_or_else(|| Use::beside(day));
    let why = |usual: &str| words.unwrap_or(usual).to_string();
    let u = match on {
        Some(true) => Use { on: true, since: day, by: Who::User, never: false, why: why("使用者說直接換上"), ..last },
        Some(false) => Use { on: false, since: day, by: Who::User, never: true, why: why("使用者說不要用"), ..last },
        None => Use { since: day, by: Who::User, never: false, why: why("使用者說照規則決定"), ..last },
    };
    // 同樣的決定再說一次：不重複記，只把頁面更新
    if uses.last() != Some(&u) {
        uses.push(u.clone());
        store.whole(|| {
            store.set(USES, &uses)?;
            store.decide(day, now, &u.why)
        })?;
    }
    // 頁面馬上看得到（名單從下一個交易日才照新的決定）
    if let Some(mut v) = shown(dir) {
        v["use"] = in_use(&u, &[]);
        v["decisions"] = json!(store.decisions(12)?);
        write(dir, &v)?;
    }
    Ok(u)
}

// ---------------------------------------------------------------- 給頁面、AI 對話看的

/// 公式寫成白話
pub fn describe(f: &Formula, clues: &[Clue]) -> String {
    let part = |p: (u16, u8)| format!("{}{}", words::short(&clues[usize::from(p.0)]), VIEWS[usize::from(p.1)]);
    let body = match f.op {
        0 => part(f.a),
        4 | 5 => format!("{}、{} {}", part(f.a), part(f.b), OPS[usize::from(f.op)]),
        6 => format!("「{}」高的時候才看「{}」", part(f.b), part(f.a)),
        op => format!("{} {} {}", part(f.a), OPS[usize::from(op)], part(f.b)),
    };
    if f.cond == 0 { body } else { format!("{body}（只在{}的時候）", CONDS[usize::from(f.cond)]) }
}

/// 現任主要在看什麼：每個線索占幾成、低的還是高的比較看好
fn found(d: &Day, minds: &[Mind], clues: &[Clue]) -> Vec<Value> {
    let credit = credit(d, minds);
    let size = |v: &[f64]| v.iter().map(|x| x.abs()).sum::<f64>();
    let all: f64 = credit.values().map(|v| size(v)).sum();
    let mut v: Vec<(u16, f64, f64)> = credit
        .iter()
        .map(|(c, v)| {
            let x: Vec<f64> = (0..d.block.n).map(|k| above(&d.block, *c, k)).collect();
            (*c, size(v) / all.max(1e-9), rank_corr(&x, v))
        })
        .collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.iter().take(8).map(|(c, share, lean)| json!({ "clue": words::plain(&clues[usize::from(*c)]), "share": share, "lean": lean })).collect()
}

/// 兩張名單差在哪裡
fn lists(new: &[Ranked], core: &[Ranked]) -> Value {
    use crate::stockrank::lists::N;
    let place: HashMap<&str, usize> = core.iter().map(|r| (r.stock_id.as_str(), r.rank)).collect();
    let n = new.len();
    let row = |r: &Ranked| {
        let was = place.get(r.stock_id.as_str()).copied();
        json!({ "id": r.stock_id, "name": r.stock_name, "rank": r.rank, "core_rank": was, "why": r.reasons.iter().find(|w| w.what.starts_with("自己寫的公式")).map(|w| &w.what) })
    };
    let good: Vec<Value> = new.iter().take(N.min(n / 2)).map(row).collect();
    let bad: Vec<Value> = new.iter().rev().take(N.min(n / 2)).map(row).collect();
    let both = |a: &[Ranked], b: &[Ranked]| a.iter().filter(|x| b.iter().any(|y| y.stock_id == x.stock_id)).count();
    let end = |v: &[Ranked]| v[v.len().saturating_sub(N)..].to_vec();
    json!({ "n": n, "good": good, "bad": bad, "same_good": both(&new[..N.min(n)], &core[..N.min(core.len())]), "same_bad": both(&end(new), &end(core)) })
}

/// 時光機考試的成績（data/stock_replay_think.json；docs/preregistration/stock_replay.md 的結果 B），頁面上照實寫
fn exam() -> Value {
    json!({
        "by_year": [[2013, -0.0040], [2014, 0.0029], [2015, 0.0196], [2016, -0.0075], [2017, 0.0129], [2018, 0.0102], [2019, 0.0205], [2020, 0.0120], [2021, 0.0247], [2022, 0.0340], [2023, 0.0117], [2024, 0.0064], [2025, 0.0143], [2026, -0.0102]],
        "good_up": [0.601, 0.626], "bad_up": [0.428, 0.424], "all_up": 0.508, "days": 334, "from": 2020,
    })
}

/// 名單照哪一個決定、換上以後每天比原來多多少
fn in_use(u: &Use, since: &[f64]) -> Value {
    let gain = (!since.is_empty()).then(|| since.iter().sum::<f64>() / since.len() as f64);
    json!({ "on": u.on, "since": u.since, "by": u.by, "never": u.never, "returned": u.returned, "why": u.why, "judged": since.len(), "gain": gain, "needed": if u.on { 0 } else { u.needed() }, "to_start": TO_START })
}

/// 名單用了自己寫的公式沒有：決定（`use.on`）從下一個交易日晚上才算數，最近一次的名單用了沒有看 `on`
pub fn stage(v: &Value) -> &'static str {
    match (v["use"]["on"] == true, v["on"] == true) {
        (true, true) => "已經加上自己寫的公式",
        (true, false) => "決定加上自己寫的公式，從下一個交易日晚上的名單開始；現在看到的名單還是原本的核心 AI 排的",
        (false, true) => "決定換回原本的核心 AI，從下一個交易日晚上的名單開始",
        (false, false) => "先在旁邊一起排，名單照原本的核心 AI",
    }
}

/// 寫 [`OUT`]。`new`、`core`：兩種名次
pub fn page(db: &Path, dir: &Path, t: &Tonight, l: &Learned, new: &[Ranked], core: &[Ranked], now: &str) -> Result<()> {
    let store = Store::existing(dir)?.context("沒有資料庫")?;
    let (clues, gens) = (store.clues()?, store.gens()?);
    let g = gens.iter().find(|g| g.number == t.generation).context("沒有這一代")?;
    let duty = gens.iter().find(|g| g.on_duty()).context("沒有現任")?;
    let waiting: Vec<&Generation> = gens.iter().filter(|g| g.waiting()).collect();
    let who: Vec<&Generation> = std::iter::once(duty).chain(waiting.iter().copied()).collect();
    let marks = Marks::new(&store, &who)?;
    let mean = |v: &[f64]| (!v.is_empty()).then(|| v.iter().sum::<f64>() / v.len() as f64);
    let one = |g: &Generation, v: Vec<f64>| json!({ "number": g.number, "born": g.born, "through": g.through, "days": g.days, "tried": g.tried, "why": g.why, "from": g.from, "judged": v.len(), "gain": mean(&v), "z": strength(&v) });
    let con = crate::shape::open(db)?;
    let days = judged(&con)?;
    let uses: Vec<Use> = store.get(USES)?.unwrap_or_default();
    let u = uses.last().cloned().unwrap_or_else(|| Use::beside(t.as_of));
    let since: Vec<f64> = days.iter().filter(|d| d.0 >= u.since).map(|d| d.1).collect();
    let logged: Vec<String> = if crate::stockrank::live::has_log(&con, THINK_LOG)? {
        con.prepare(&format!("SELECT DISTINCT date FROM {THINK_LOG} ORDER BY date"))?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?
    } else {
        Vec::new()
    };
    let passed = match logged.first() {
        Some(d) => con.query_row("SELECT COUNT(*) FROM daily_bars WHERE stock_id = 'TAIEX' AND date > ?1", [d], |r| r.get::<_, i64>(0))?,
        None => 0,
    };
    // 係數大的公式（同一組裡的）
    let mut top: Vec<(f64, String)> = g.minds.iter().flat_map(|m| m.formulas.iter().zip(&m.beta[1..]).map(|(f, b)| (*b, describe(f, &clues)))).collect();
    top.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    top.dedup_by(|a, b| a.1 == b.1);
    let v = json!({
        "as_of": t.as_of, "made_at": now, "on": t.on, "clues": clues.len(), "stocks": t.day.sids.len(), "empty": t.empty,
        "views": VIEWS.len(), "back_days": BACK, "a_night": MINDS * A_NIGHT, "groups": MINDS, "each": MANY,
        "tried": build::tried(&store)?.iter().sum::<usize>(), "exam_days": store.dates()?.iter().filter(|d| d.1).count(),
        "generation": one(duty, marks.over_core(0)),
        "rivals": waiting.iter().enumerate().map(|(i, g)| one(g, marks.over(i + 1, 0))).collect::<Vec<_>>(),
        "to_next": EVERY.saturating_sub(store.seen(next_day(t.as_of))?.len().saturating_sub(gens.last().map_or(0, |g| g.days))),
        "tonight": l,
        "found": found(&t.day, &g.minds, &clues),
        "formulas": top.iter().take(6).map(|(b, f)| json!({ "text": f, "weight": b })).collect::<Vec<_>>(),
        "lists": lists(new, core),
        "use": in_use(&u, &since),
        "logged": logged.len(), "first_logged": logged.first(), "answers_in": (H as i64 - passed).max(0),
        "exam": exam(),
        "decisions": store.decisions(12)?,
    });
    write(dir, &v)
}

/// [`OUT`] 的重點，一行一句（`fincial stock-think show`、AI 對話）
pub fn summary(v: &Value) -> Vec<String> {
    let pct = |v: &Value| format!("{:.0}%", 100.0 * v.as_f64().unwrap_or(0.0));
    let (g, u, l) = (&v["generation"], &v["use"], &v["lists"]);
    let mut out = vec![format!(
        "現在是第 {} 代（{} 上任，學到 {} 的答案）：每晚想 {} 個新公式，一共想過 {} 個，用最好的 {} 個",
        g["number"],
        g["from"].as_str().unwrap_or("還沒"),
        g["through"].as_str().unwrap_or_default(),
        v["a_night"],
        v["tried"],
        v["groups"].as_u64().unwrap_or(0) * v["each"].as_u64().unwrap_or(0)
    )];
    out.push(format!(
        "名單：{}（{}）。對過 {} 天的答案{}",
        stage(v),
        u["why"].as_str().unwrap_or_default(),
        u["judged"],
        match u["gain"].as_f64() {
            Some(x) => format!("，平均比原來{} {:.1} 個百分點", if x >= 0.0 { "多" } else { "少" }, 100.0 * x.abs()),
            None => format!("；第一個答案還要等 {} 個交易日", v["answers_in"]),
        }
    ));
    out.push(format!("今天兩張名單：看好 {} 檔一樣、不看好 {} 檔一樣（各 10 檔）", l["same_good"], l["same_bad"]));
    for f in v["found"].as_array().into_iter().flatten().take(4) {
        let lean = f["lean"].as_f64().unwrap_or(0.0);
        let way = if lean.abs() < 0.3 { "高低都有用，看和別的線索怎麼搭" } else if lean < 0.0 { "低的比較看好、高的比較不看好" } else { "高的比較看好、低的比較不看好" };
        out.push(format!("它在看：{}（占 {}；{way}）", f["clue"].as_str().unwrap_or_default(), pct(&f["share"])));
    }
    if let Some(e) = v["error"]["why"].as_str() {
        out.push(format!("{} 那晚出錯：{e}", v["error"]["as_of"].as_str().unwrap_or_default()));
    }
    out
}

/// 現在頁面上的內容
fn shown(dir: &Path) -> Option<Value> {
    serde_json::from_str(&std::fs::read_to_string(dir.join(OUT)).ok()?).ok()
}

fn write(dir: &Path, v: &Value) -> Result<()> {
    let p = dir.join(OUT);
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(v)?).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, &p).with_context(|| format!("改不了名 {}", p.display()))
}

/// 今晚哪裡出錯：留著上一次的內容，加上錯在哪裡（系統健康、頁面會說）
pub fn failed(dir: &Path, day: NaiveDate, why: &str) -> Result<()> {
    let mut v = shown(dir).unwrap_or_else(|| json!({}));
    v["error"] = json!({ "as_of": day, "why": why });
    write(dir, &v)
}

#[cfg(test)]
mod tests {
    use super::super::learn::tests::{d, made_up};
    use super::super::table::Source;
    use super::*;

    fn gen_(number: u32, from: Option<&str>, to: Option<&str>) -> Generation {
        Generation { number, born: d("2026-12-25"), through: d("2026-11-25"), days: 1, tried: 1, why: String::new(), minds: vec![], from: from.map(d), to: to.map(d), ended: None }
    }

    #[test]
    fn a_decision_starts_with_the_next_list() {
        let g = [gen_(1, Some("2026-12-24"), Some("2027-06-01")), gen_(2, Some("2027-06-01"), None), gen_(3, None, None)];
        let who = |day: &str| on_duty(&g, d(day)).map(|g| g.number);
        assert_eq!((who("2026-12-24"), who("2026-12-28"), who("2027-06-01"), who("2027-06-02")), (None, Some(1), Some(1), Some(2)));
        let u = [Use::beside(d("2026-12-24")), Use { on: true, ..Use::beside(d("2027-02-10")) }];
        let on = |day: &str| used(&u, d(day)).map(|u| u.on);
        assert_eq!((on("2026-12-24"), on("2027-02-10"), on("2027-02-11")), (None, Some(false), Some(true)));
    }

    #[test]
    fn it_says_which_clue_moved_a_stock() {
        let (block, base, m, answers) = made_up(3, 2, d("2026-12-28"), d("2027-01-27"));
        let day = Day { date: d("2026-12-28"), sids: (0..60).map(|k| k.to_string()).collect(), base, m, state: [0.0; 3], block, answers, done: false };
        let clues = [Clue { name: "去年下個月的基期".into(), from: Source::Second }, Clue { name: "今天的漲跌".into(), from: Source::Fresh }];
        let f = |c: u16| Formula { a: (c, 0), op: 0, b: (0, 0), cond: 0 };
        let minds = vec![Mind { formulas: vec![f(0), f(1)], beta: vec![1.0, -0.8, 0.05] }; 2];
        let (new, core) = (say_day(&day, &minds), say_day(&day, &[]));
        let v = reasons(&day, &minds, &clues, &new, &core);
        let up = (0..60).max_by(|&a, &b| (new[a] - core[a]).total_cmp(&(new[b] - core[b]))).unwrap();
        let w = v[up].as_ref().unwrap();
        assert!(w.effect > 0.0 && w.what.contains("去年下個月的營收基期") && w.what.contains("的股票低"), "{w:?}");
        let list = found(&day, &minds, &clues);
        assert!(list[0]["clue"].as_str().unwrap().starts_with("去年下個月的營收基期") && list[0]["lean"].as_f64().unwrap() < -0.99, "{list:?}");
        assert!(list[1]["lean"].as_f64().unwrap() > 0.99 && list[0]["share"].as_f64().unwrap() > 0.8);
        assert_eq!(describe(&Formula { a: (0, 4), op: 6, b: (1, 1), cond: 2 }, &clues), "「今天的漲跌（比 4 週前）」高的時候才看「去年下個月的營收基期（只看高的一半）」（只在大盤波動小的時候）");
    }

    /// 使用者說換上：頁面馬上寫出來，也說清楚現在的名單還是原來的
    #[test]
    fn the_page_shows_a_decision_at_once() {
        let dir = std::env::temp_dir().join(format!("fincial-think-use-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        drop(Store::open(&dir).unwrap());
        write(&dir, &json!({ "as_of": "2026-12-24", "on": false, "use": { "on": false }, "clues": 384 })).unwrap();
        for _ in 0..2 {
            choose(&dir, d("2026-12-24"), Some(true), Some("使用者：「自動再修正優化」"), "2026-12-26 13:25").unwrap();
        }
        let v = shown(&dir).unwrap();
        assert_eq!(v["decisions"].as_array().unwrap().len(), 1, "同樣的決定不重複記");
        assert_eq!((v["use"]["on"].as_bool(), v["on"].as_bool(), v["clues"].as_i64()), (Some(true), Some(false), Some(384)));
        assert_eq!(v["decisions"][0][1].as_str(), Some("使用者：「自動再修正優化」"));
        assert!(stage(&v).contains("從下一個交易日晚上的名單開始") && summary(&v)[1].contains("自動再修正優化"), "{:?}", summary(&v));
        choose(&dir, d("2026-12-28"), Some(false), None, "2026-12-28 23:59").unwrap();
        let v = shown(&dir).unwrap();
        assert_eq!((v["use"]["never"].as_bool(), stage(&v)), (Some(true), "先在旁邊一起排，名單照原本的核心 AI"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_error_keeps_what_was_there() {
        let dir = std::env::temp_dir().join(format!("fincial-think-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        write(&dir, &json!({ "as_of": "2026-12-28", "clues": 384 })).unwrap();
        failed(&dir, d("2026-12-29"), "資料沒有到齊").unwrap();
        let v: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(OUT)).unwrap()).unwrap();
        assert_eq!((v["clues"].as_i64(), v["error"]["why"].as_str()), (Some(384), Some("資料沒有到齊")));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! 「今天要做的事」：照核心 AI 的名單，買哪幾檔、各買幾股、約多少錢；手上的哪檔要賣、哪檔留著。權證也一樣。
//!
//! 使用者 2026-12-26：「檢查所有投資建議都需修改為更人性話說明，讓人可以更直接的進行操作」「我說的是股票操作或權証的操作」
//! 「你重新思考如何讓操作股票更簡單」。以前要自己從表格拼出該做什麼；現在只要填打算拿多少錢，就得到一張清單。
//!
//! 這裡不挑股票、不算機會：名單、機會、範圍、權證都照抄每晚算好的，只把檢驗過的做法（docs/preregistration/stock_list_buffer.md：
//! 10 檔平均分、隔天開盤買、掉出前 20 名才換）換算成幾股、幾元。每晚 [`make`] 存成 `plan.json`；
//! 網頁和 AI 對話拿它加上使用者填的 [`Ask`]，用 [`todo`] 算出同一張清單。網頁上做完一件就打勾，買了什麼記在那個瀏覽器裡，
//! 隔天的清單就知道哪檔要賣、哪檔留著。
//! 寫的是「照規則做會是怎樣」，不是買賣建議。使用者填的金額和持股只拿來算，不存、不記錄。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate, NaiveDateTime, NaiveTime};
use fincial_features::decision::equicorr_vol;
use fincial_storage::SqliteStorage;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::health;
use crate::stockrank::{keep, lists::N};
use crate::warrantjob::{H, TAX, bs};

pub const PLAN_FILE: &str = "plan.json";

/// 名單的機會和個股的範圍都是看 20 個交易日（一個月）
const MONTH: usize = 20;
/// 沒有填金額時拿來示範的：買股票、買權證
const SAMPLE: [f64; 2] = [100_000.0, 10_000.0];
/// 常態分布 10%、90% 的位置（個股範圍的上下緣）
const TENTH: f64 = 1.281_551_565_5;
const REVIEW: &str = "核心 AI 看好的 10 檔";
/// 權證說明裡，清單那一行已經寫了的兩項
const WHICH: &str = "買哪一檔";
const NEED: &str = "怎樣才賺";
/// 收盤的時間；每晚的更新大約這時候做完
const CLOSE: NaiveTime = NaiveTime::from_hms_opt(13, 30, 0).unwrap();
const READY: &str = "晚上 11 點半";
/// 一定要一起看的一句
pub const NOTE: &str = "這是照系統的規則算出來的，不是買賣建議；買不買、買多少，由你決定。";

/// 一列說明：（說什麼, 內容）
pub type Row = (String, String);

/// 每晚算好的：名單、每檔的價格和機會、日期
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    /// 哪一天收盤的資料
    pub as_of: NaiveDate,
    /// 照這份名單做是哪一天（下一個開盤日）
    pub day: NaiveDate,
    /// 股票放一個月、權證放三個星期，大約到哪一天
    pub month: NaiveDate,
    pub weeks: NaiveDate,
    /// 想讓賺賠的幅度和平常差不多，股票放幾成（「今日風險」同一個數字）
    pub share: Option<f64>,
    /// 股票平均有多常一起漲跌（估幾檔一起的賺賠）
    pub rho: Option<f64>,
    /// 一共排了幾檔
    pub ranked: usize,
    /// 看好、不看好（最看好、最不看好的在前）和各自續看的；不看好名單以外、買得到認售權證的參考
    pub up: Vec<String>,
    pub up_kept: Vec<String>,
    pub down: Vec<String>,
    pub down_kept: Vec<String>,
    pub puts: Vec<String>,
    /// 平常一檔股票一個月後會漲的機會（%）
    pub usual: Option<u32>,
    /// 有多少把握：以前的成績、上線以後的成績
    pub sure: String,
    /// 買權證有多少把握：只有上線以後的紙上交易（沒有以前的報價可以檢驗）
    #[serde(default)]
    pub legs_sure: String,
    /// 另一種玩法：同一檔股票的認購和認售一起買
    #[serde(default)]
    pub pairs: Vec<Pair>,
    pub stocks: BTreeMap<String, Stock>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stock {
    pub name: String,
    pub price: Option<f64>,
    /// 第幾名（1 是最看好）
    pub rank: Option<usize>,
    /// 一個月後會漲的機會（%）；會跌的是 100 減它
    pub up: Option<u32>,
    /// 一個月後 10 次約 8 次會在這兩個價格之間
    pub low: Option<f64>,
    pub high: Option<f64>,
    /// 一個月內離開看好名單的：哪一天
    pub left: Option<NaiveDate>,
    /// 合用的認購、認售權證；沒有的寫為什麼
    pub call: Option<Leg>,
    pub put: Option<Leg>,
    pub no_call: Option<String>,
    pub no_put: Option<String>,
    /// 照名單怎麼做（一句話）
    pub act: String,
}

/// 一檔合用的權證
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Leg {
    pub code: String,
    pub name: String,
    pub call: bool,
    /// 賣價（買的時候付的，一單位；一張 1,000 單位）
    pub ask: f64,
    pub last_day: NaiveDate,
    /// 放三個星期賣掉：賺錢的機會（%）、平均賺賠（沒有把看好、不看好算進去）
    pub win: Option<u32>,
    pub mean: Option<f64>,
    /// 到時候股價在哪裡剛好不賺不賠
    pub even: Option<f64>,
}

/// 使用者填的
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Ask {
    /// 一共打算拿多少錢（股票加現金；權證是賠光也沒關係的錢）。0 是沒有填
    pub money: f64,
    /// 買幾檔（0 是 10 檔，檢驗過的做法）
    pub count: usize,
    pub way: Way,
    /// 不管風險，全部拿去買
    pub all: bool,
    /// 手上有的股票代號
    pub held: Vec<String>,
    /// 其中照名單買的（網頁打勾時記下來）：掉出前 20 名就賣
    pub listed: Vec<String>,
    /// 手上照名單買的權證
    pub legs: Vec<Own>,
}

/// 手上的一檔權證
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Own {
    pub code: String,
    pub name: String,
    /// 大約哪一天賣
    pub by: NaiveDate,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Way {
    /// 買股票
    #[default]
    Stock,
    /// 買權證，股價漲才賺（認購）
    Call,
    /// 買權證，股價跌才賺（認售）
    Put,
}

/// 今天要做的事
#[derive(Debug, Clone, Serialize)]
pub struct Todo {
    pub as_of: NaiveDate,
    pub day: NaiveDate,
    /// 沒有填金額，用這個金額示範（元）
    pub sample: Option<f64>,
    /// 清單過了日子：先不要照著做
    pub late: Option<String>,
    pub head: String,
    pub sell: Vec<Act>,
    pub buy: Vec<Act>,
    pub keep: Vec<Act>,
    /// 買的這些：漲跌的機會、會賺會賠多少
    pub odds: Option<String>,
    pub risk: Option<String>,
    /// 之後怎麼做
    pub next: String,
    /// 先不要買的（不看好名單）
    pub avoid: Vec<String>,
    /// 為什麼這樣分、跳過哪幾檔
    pub notes: Vec<String>,
    /// 怎麼下單
    pub how: Vec<String>,
    /// 有多少把握
    pub sure: String,
    /// 全部打勾以後說的話
    pub after: String,
    pub note: &'static str,
}

/// 清單上的一件事
#[derive(Debug, Clone, Default, Serialize)]
pub struct Act {
    /// 股票
    pub id: String,
    pub name: String,
    /// 買的是權證時：哪一檔、大約哪一天賣
    pub leg: Option<Own>,
    /// 買 9 股、賣掉、留著、不用動
    pub what: String,
    /// 約多少錢
    pub money: String,
    pub why: String,
    pub more: Vec<Row>,
}

// ---------------------------------------------------------------- 每晚算好

fn num(v: &Value) -> Option<f64> {
    v.as_f64().filter(|x| x.is_finite())
}

/// 機會 → 整數百分比
fn percent(p: f64) -> u32 {
    (p * 100.0).round().clamp(0.0, 100.0) as u32
}

fn ids(v: &Value, side: &str) -> Vec<String> {
    let of = |x: &Value| (x["side"].as_str() == Some(side)).then(|| x["stock_id"].as_str().map(str::to_string)).flatten();
    v.as_array().map(|a| a.iter().filter_map(of).collect()).unwrap_or_default()
}

fn quote(l: &Value, call: bool) -> Option<Leg> {
    Some(Leg {
        code: l["code"].as_str()?.into(),
        name: l["name"].as_str()?.into(),
        call,
        ask: num(&l["ask"]).filter(|a| *a > 0.0)?,
        last_day: l["last_day"].as_str()?.parse().ok()?,
        win: num(&l["p_win"]).map(percent),
        mean: num(&l["mean"]),
        even: None,
    })
}

/// 放 [`H`] 個交易日後，股價在哪裡這檔權證剛好不賺不賠。算法和權證步驟算賺賠的一樣（`warrantjob::score`）：
/// 今天用賣價買、到時候用買價賣、扣 0.1% 交易稅，權證的貴度不變。算不出來是 None
fn break_even(l: &Value, leg: &Leg, spot: f64, as_of: NaiveDate) -> Option<f64> {
    let (k, bid, iv) = (num(&l["strike"])?, num(&l["bid"])?, num(&l["iv_ask"])?);
    let t = (leg.last_day - as_of).num_days() as f64 / 365.0;
    // 每一股的成本；賣價除以它就是一單位換幾股
    let cost = bs::bs(spot, k, t, iv, leg.call);
    let back = bs::implied(bid / leg.ask * cost, spot, k, t, leg.call);
    let left = t - H as f64 / 252.0;
    let gain = |s: f64| bs::bs(s, k, left, back, leg.call) * (1.0 - TAX) - cost;
    Some(bs::brentq(gain, spot * 0.1, spot * 10.0, 1e-9, 1e-12, 200)).filter(|v| v.is_finite())
}

/// 認購、認售各挑好的那一檔：名單上寫的（和權證分頁同一檔），沒有就用每檔可行機率最高的
fn leg_of(d: &Value, id: &str, call: bool, spot: Option<f64>, as_of: NaiveDate) -> Option<Leg> {
    let side = if call { "看多" } else { "看空" };
    let listed = ["top", "kept"].iter().flat_map(|k| d[*k].as_array().into_iter().flatten()).chain(d["reference"][side].as_array().into_iter().flatten());
    let named = listed.filter(|x| x["stock_id"].as_str() == Some(id) && x["side"].as_str() == Some(side) && x["leg"].is_object()).map(|x| {
        // 名單上的賺賠寫在外面一層
        let mut l = x["leg"].clone();
        for k in ["p_win", "mean"] {
            l[k] = x[k].clone();
        }
        l
    });
    let l = named.chain(d["each"][id][if call { "calls" } else { "puts" }].as_array().into_iter().flatten().take(1).cloned()).next()?;
    let leg = quote(&l, call)?;
    let even = spot.and_then(|s| break_even(&l, &leg, s, as_of));
    Some(Leg { even, ..leg })
}

/// 每晚的更新在權證步驟之後叫：讀當晚算好的檔，寫 `plan.json`
pub fn make(store: &SqliteStorage, db: &Path, dir: &Path) -> Result<Plan> {
    let read = |f: &str| -> Result<Value> {
        let p = dir.join(f);
        let t = std::fs::read_to_string(&p).with_context(|| format!("讀不到 {}", p.display()))?;
        serde_json::from_str(&t).with_context(|| format!("{} 看不懂", p.display()))
    };
    let w = read(crate::WARRANTS_FILE)?;
    let as_of: NaiveDate = w["as_of"].as_str().context("權證名單沒有日期")?.parse()?;
    let con = Connection::open_with_flags(db, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY)?;
    let left = left_lately(&keep::history(&con, as_of.succ_opt())?);
    // 這兩個算不出來時只是少一句話
    let share = crate::latest_risk(store).ok().map(|r| r.market.exposure);
    let rho = crate::decision_report(store, 0.15, &[]).ok().map(|r| r.rho);
    let days = |n| health::nth_open(dir, as_of, n);
    let review = read(crate::LIVE_REVIEW_FILE).unwrap_or(Value::Null);
    let first = review["items"].as_array().into_iter().flatten().find(|i| i["name"].as_str().is_some_and(|n| n.starts_with(REVIEW)));
    let first_answer = first.and_then(|i| i["first"].as_str()?.parse().ok()).map(|d| health::nth_open(dir, d, MONTH));
    let sure = sure(&w["directional"], first, first_answer);
    let paper = &w["directional_paper"];
    let first_sale = paper["first_signal"].as_str().and_then(|s| s.parse().ok()).map(|d| health::nth_open(dir, d, 1 + H));
    let legs_sure = legs_sure(paper, first_sale);
    let p = build(&w["directional"], &read(crate::STOCK_TURNING_FILE)?, &read(crate::CHART_COMPARE_FILE)?, as_of, [days(1), days(MONTH), days(1 + H)], &left);
    let p = Plan { share, rho, sure, legs_sure, pairs: pairs(w["top"].as_array().into_iter().flatten()), ..p };
    let out = dir.join(PLAN_FILE);
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(&p)?).and_then(|()| std::fs::rename(&tmp, &out)).with_context(|| format!("寫不了 {}", out.display()))?;
    Ok(p)
}

/// 最近 [`MONTH`] 份名單裡離開看好名單、現在也不在的：哪一天離開的。更早以前離開的不提（機會只說一個月）
fn left_lately(history: &[(NaiveDate, keep::Sides)]) -> BTreeMap<String, NaiveDate> {
    let near = &history[history.len().saturating_sub(MONTH + 1)..];
    let mut out = BTreeMap::new();
    for two in near.windows(2) {
        let [(_, before), (day, after)] = two else { continue };
        out.retain(|id, _| !after[0].contains_key(id));
        out.extend(before[0].keys().filter(|id| !after[0].contains_key(*id)).map(|id| (id.clone(), *day)));
    }
    out
}

/// 名單、每檔的數字（`days`：下一個開盤日、一個月後、從下一個開盤日起三個星期後）
fn build(d: &Value, st: &Value, cc: &Value, as_of: NaiveDate, days: [NaiveDate; 3], left: &BTreeMap<String, NaiveDate>) -> Plan {
    let mut p = Plan {
        as_of,
        day: days[0],
        month: days[1],
        weeks: days[2],
        share: None,
        rho: None,
        ranked: d["rank_n"].as_u64().unwrap_or(0) as usize,
        up: ids(&d["top"], "看多"),
        up_kept: ids(&d["kept"], "看多"),
        down: ids(&d["top"], "看空"),
        down_kept: ids(&d["kept"], "看空"),
        puts: ids(&d["reference"]["看空"], "看空"),
        usual: num(&d["base"]).map(percent),
        sure: String::new(),
        legs_sure: String::new(),
        pairs: Vec::new(),
        stocks: BTreeMap::new(),
    };
    let both = [&st["stocks"], &st["watch"]];
    for x in both.iter().flat_map(|v| v.as_array().into_iter().flatten()) {
        let Some(id) = x["stock_id"].as_str() else { continue };
        let price = num(&x["position"]["latest"]);
        let band = &cc["stocks"][id]["band"];
        let edge = |q: &str| num(&band[q][MONTH]).filter(|_| price.is_some());
        let up = num(&x["prob"]["up"]).filter(|_| x["prob"]["up_label"].as_str() == Some("有歷史驗證")).map(percent);
        let why = |side: &str| {
            let on = |k: &str| d[k].as_array().into_iter().flatten().find(|c| c["stock_id"].as_str() == Some(id) && c["side"].as_str() == Some(side));
            on("top").or_else(|| on("kept")).and_then(|c| c["why"].as_str()).map(str::to_string)
        };
        let s = Stock {
            name: x["name"].as_str().unwrap_or("").into(),
            price,
            rank: d["ranks"][id].as_u64().map(|r| r as usize),
            up,
            low: edge("q10"),
            high: edge("q90"),
            left: left.get(id).copied(),
            call: leg_of(d, id, true, price, as_of),
            put: leg_of(d, id, false, price, as_of),
            no_call: why("看多"),
            no_put: why("看空"),
            act: String::new(),
        };
        p.stocks.insert(id.into(), s);
    }
    // 名單上的股票沒有燈號資料時也要列得出來
    for x in ["top", "kept"].iter().flat_map(|k| d[*k].as_array().into_iter().flatten()) {
        let Some(id) = x["stock_id"].as_str().filter(|id| !p.stocks.contains_key(*id)) else { continue };
        let good = x["side"].as_str() == Some("看多");
        let price = num(&x["spot"]);
        let s = Stock {
            name: x["stock_name"].as_str().unwrap_or("").into(),
            price,
            rank: x["rank"].as_u64().map(|r| r as usize),
            up: num(&x["chance"]).map(|c| percent(if good { c } else { 1.0 - c })),
            call: leg_of(d, id, true, price, as_of),
            put: leg_of(d, id, false, price, as_of),
            no_call: x["why"].as_str().filter(|_| good).map(str::to_string),
            no_put: x["why"].as_str().filter(|_| !good).map(str::to_string),
            ..Stock::default()
        };
        p.stocks.insert(id.into(), s);
    }
    let acts: Vec<(String, String)> = p.stocks.keys().map(|id| (id.clone(), act(&p, id))).collect();
    for (id, a) in acts {
        if let Some(s) = p.stocks.get_mut(&id) {
            s.act = a;
        }
    }
    p
}

/// 這檔在名單的哪裡
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum At {
    Good,
    /// 進過看好名單、還在前 20 名
    GoodKept,
    /// 一個月內離開看好名單
    Left,
    Bad,
    BadKept,
    Middle,
    /// 核心 AI 沒有排
    Unranked,
}

fn at(p: &Plan, id: &str) -> At {
    let on = |v: &[String]| v.iter().any(|x| x == id);
    let s = p.stocks.get(id);
    match () {
        () if on(&p.up) => At::Good,
        () if on(&p.up_kept) => At::GoodKept,
        () if on(&p.down) => At::Bad,
        () if on(&p.down_kept) => At::BadKept,
        () if s.is_some_and(|s| s.left.is_some()) => At::Left,
        () if s.is_some_and(|s| s.rank.is_some()) => At::Middle,
        () => At::Unranked,
    }
}

/// 照名單怎麼做：一句話（個股燈號、我的持股、AI 對話用）
fn act(p: &Plan, id: &str) -> String {
    let s = &p.stocks[id];
    let (n, rank) = (p.ranked, s.rank.unwrap_or(0));
    let last = (n + 1).saturating_sub(rank);
    let day = weekday(p.day);
    match at(p, id) {
        At::Good => format!("在看好名單（第 {rank} 名）。照名單做：{day}開盤買，放一個月左右（到 {}）；掉出前 {} 名才賣。", md(p.month), keep::KEEP),
        At::GoodKept => format!("進過看好名單，現在第 {rank} 名。照名單做：手上有的繼續留著；還沒有的不用追，先看前 {N} 名。"),
        At::Left => format!("{} 離開看好名單（現在第 {rank} 名）。照名單買的，{day}開盤賣；不是照名單買的不用管它。", s.left.map(md).unwrap_or_default()),
        At::Bad => format!("在不看好名單（倒數第 {last} 名）。照名單做：不要買；手上有的先賣掉，或至少不要再加碼。"),
        At::BadKept => format!("進過不看好名單，現在倒數第 {last} 名。照名單做：還是先不要買。"),
        At::Middle => format!("不在名單上（第 {rank} 名，共 {n} 檔）。照名單做：不用買，手上有的也不用動。"),
        At::Unranked => "核心 AI 沒有排這檔，沒有名單可以照。".into(),
    }
}

/// 有多少把握：以前這樣挑的成績（檢驗的數字照抄），和上線以後對過幾次答案
fn sure(d: &Value, review: Option<&Value>, first_answer: Option<NaiveDate>) -> String {
    let t = &d["tested"];
    let one = |up: &str, ret: &str| {
        let (u, r) = (percent(num(&t[up])?), num(&t[ret])?);
        Some(format!("{u}% 會漲、{}% 會跌，平均{}", 100 - u, gain(r)))
    };
    let past = match (one("top_up", "top_ret"), one("bottom_up", "bottom_ret"), one("all_up", "all_ret")) {
        (Some(a), Some(b), Some(c)) => format!(
            "以前（{}–{} 年）照這樣挑，一個月後：看好的 {a}；不看好的 {b}；全部股票 {c}。買賣一次的手續費和稅約 0.6%，還沒有扣。",
            t["from"], t["to"]
        ),
        _ => String::new(),
    };
    let live = match (review.and_then(|r| r["periods"].as_u64()), first_answer) {
        (Some(0), Some(day)) => format!("上線以後還沒有對過答案（第一個在 {} 左右），所以現在不能說它真的會賺。", md(day)),
        (Some(n), _) if n > 0 => {
            format!("上線以後對過 {n} 次答案：{}。", review.and_then(|r| r["compare"].as_str()).unwrap_or("看「實際結果檢討」"))
        }
        _ => String::new(),
    };
    past + &live
}

/// 買權證有多少把握：照名單買的紙上交易（15 個交易日後賣）
fn legs_sure(t: &Value, first_sale: Option<NaiveDate>) -> String {
    let past = "權證沒有以前的報價可以檢驗，只能看上線以後的結果：";
    match (t["settled"].as_u64(), num(&t["win"]), num(&t["mean"])) {
        (Some(n), Some(win), Some(mean)) if n > 0 => {
            let w = percent(win);
            format!("{past}照名單買、已經賣掉的 {n} 檔，{w}% 賺、{}% 賠，平均一次{}（紙上交易）。", 100 - w, gain(mean))
        }
        _ => {
            let when = first_sale.map_or(String::new(), |d| format!("（第一批在 {} 左右）", md(d)));
            format!("{past}照名單買的還沒有一檔到要賣的時候{when}，所以現在不能說買權證會賺。")
        }
    }
}

// ---------------------------------------------------------------- 今天要做的事

impl Plan {
    /// 每晚存好的；還沒有是 None
    pub fn read(dir: &Path) -> Result<Option<Self>> {
        let p = dir.join(PLAN_FILE);
        match std::fs::read(&p) {
            Ok(b) => serde_json::from_slice(&b).map(Some).with_context(|| format!("{} 看不懂", p.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).with_context(|| format!("讀不到 {}", p.display())),
        }
    }

    /// 清單過了日子：開盤買賣的那一天已經收盤，或更早
    pub(crate) fn late(&self, now: NaiveDateTime) -> Option<String> {
        let day = weekday(self.day);
        match now.date() {
            d if d > self.day => Some(format!("這張清單是 {day}用的，已經過了；要等更新以後再照著做（交易日{READY}左右）。")),
            d if d == self.day && now.time() >= CLOSE => Some(format!("{day}已經收盤，這張清單用完了；下一張{READY}左右出來。")),
            _ => None,
        }
    }
}

/// 錢平均分：照順序挑最多 `want` 檔，每檔分到的錢都要買得起一單位。回傳（第幾個, 買幾單位）；
/// 檔數太多就一檔一檔減，直到買得起
fn split(cash: f64, units: &[f64], want: usize) -> Vec<(usize, u64)> {
    for k in (1..=want.min(units.len())).rev() {
        let each = cash / k as f64;
        let can: Vec<usize> = (0..units.len()).filter(|&i| units[i] > 0.0 && units[i] <= each).take(k).collect();
        if can.len() == k {
            return can.into_iter().map(|i| (i, (each / units[i]) as u64)).collect();
        }
    }
    Vec::new()
}

/// 一檔只下一張單：滿 1 張時，零頭不到兩成就不買
fn whole(n: u64) -> u64 {
    let odd = n % 1000;
    if n >= 1000 && odd * 5 < n { n - odd } else { n }
}

/// 幾檔放一個月：10 次約 8 次的賺賠（元）。缺範圍的不算
fn together(p: &Plan, bought: &[(&str, f64)]) -> Option<(f64, f64)> {
    let month = |id: &str| {
        let s = &p.stocks[id];
        Some((s.high? / s.price?).ln() / TENTH)
    };
    let vols: Vec<f64> = bought.iter().map(|(id, _)| month(id)).collect::<Option<_>>()?;
    let total: f64 = bought.iter().map(|b| b.1).sum();
    let weights: Vec<f64> = bought.iter().map(|b| b.1 / total).collect();
    let v = equicorr_vol(&weights, &vols, if vols.len() > 1 { p.rho? } else { 1.0 }) * TENTH;
    Some((total * (1.0 - (-v).exp()), total * (v.exp() - 1.0)))
}

/// 使用者填的 → 今天要做的事。`now` 是現在的時間（台灣）
pub fn todo(p: &Plan, a: &Ask, now: NaiveDateTime) -> Todo {
    let mut t = if a.way == Way::Stock { stocks(p, a) } else { warrants(p, a) };
    // 手上的權證時間到了就賣：不管現在看的是股票還是權證
    let day = p.day;
    for l in &a.legs {
        let line = |what: &str, why: String| Act { name: l.name.clone(), leg: Some(l.clone()), what: what.into(), why, ..Act::default() };
        if l.by <= day {
            t.sell.push(line("賣掉", format!("放滿三個星期了（說好 {} 左右賣），賺賠都賣", md(l.by))));
        } else {
            t.keep.push(line("留著", format!("{} 左右賣", md(l.by))));
        }
    }
    let due = a.legs.iter().filter(|l| l.by <= day).count();
    if due > 0 {
        t.head = format!("{}先賣 {due} 檔到期的權證。{}", weekday(day), t.head);
    }
    t.late = p.late(now);
    t.sure = if a.way == Way::Stock { p.sure.clone() } else { legs_and_stocks(p) };
    t
}

/// 現在的時間（台灣，UTC+8）
pub fn now() -> NaiveDateTime {
    (chrono::Utc::now() + chrono::Duration::hours(8)).naive_utc()
}

/// 一檔股票照名單怎麼做（個股頁、AI 對話用）
#[derive(Debug, Clone, Serialize)]
pub struct View {
    pub id: String,
    pub name: String,
    pub as_of: NaiveDate,
    pub late: Option<String>,
    pub act: String,
    pub stock: Vec<Row>,
    /// 認購、認售：合用的那一檔（一行一件事）；沒有就說為什麼
    pub call: Vec<Row>,
    pub put: Vec<Row>,
}

/// `id` 照名單怎麼做；沒有這檔是 None
pub fn view(p: &Plan, id: &str, now: NaiveDateTime) -> Option<View> {
    let s = p.stocks.get(id)?;
    let rows = |leg: &Option<Leg>, why: &Option<String>, kind: &str| match (leg, why) {
        (Some(l), _) => leg_rows(p, l, s.price),
        (None, Some(w)) => vec![(format!("沒有合用的{kind}權證"), w.clone())],
        (None, None) => Vec::new(),
    };
    Some(View {
        id: id.into(),
        name: s.name.clone(),
        as_of: p.as_of,
        late: p.late(now),
        act: s.act.clone(),
        stock: stock_rows(p, s, Bought::No),
        call: rows(&s.call, &s.no_call, "認購"),
        put: rows(&s.put, &s.no_put, "認售"),
    })
}

/// 名單上的每一檔和合用的權證（操作建議、權證分頁的表）
#[derive(Debug, Clone, Serialize)]
pub struct Board {
    pub as_of: NaiveDate,
    pub day: NaiveDate,
    pub late: Option<String>,
    /// 看了大盤的數字以後怎麼做
    pub market: Vec<String>,
    /// 看好、續看；不看好、續看；不看好名單以外、買得到認售權證的參考
    pub up: Vec<Line>,
    pub up_kept: Vec<Line>,
    pub down: Vec<Line>,
    pub down_kept: Vec<Line>,
    pub puts: Vec<Line>,
    pub pairs: Vec<Pair>,
    pub pairs_head: String,
    pub pairs_how: [&'static str; 3],
}

#[derive(Debug, Clone, Serialize)]
pub struct Line {
    pub id: String,
    pub name: String,
    /// 第 1 名、倒數第 1 名
    pub place: String,
    pub price: Option<f64>,
    /// 一個月後會漲的機會（%）
    pub up: Option<u32>,
    /// 合用的權證一句話：046512 愛普國票66購03，1 張 1,130 元；沒有是 None，原因在 `rows`
    pub leg: Option<String>,
    pub rows: Vec<Row>,
}

/// 第幾名：看好的由前面數，不看好的由後面數；沒有排是空的
pub fn place(p: &Plan, s: &Stock, good: bool) -> String {
    s.rank.map_or(String::new(), |r| if good { format!("第 {r} 名") } else { format!("倒數第 {} 名", (p.ranked + 1).saturating_sub(r)) })
}

/// 名單整張攤開
pub fn board(p: &Plan, now: NaiveDateTime) -> Board {
    let of = |ids: &[String], call: bool| {
        ids.iter()
            .filter_map(|id| {
                let (s, v) = (p.stocks.get(id)?, view(p, id, now)?);
                let leg = if call { &s.call } else { &s.put };
                Some(Line {
                    id: id.clone(),
                    name: s.name.clone(),
                    place: place(p, s, call),
                    price: s.price,
                    up: s.up,
                    leg: leg.as_ref().map(Leg::short),
                    rows: if call { v.call } else { v.put },
                })
            })
            .collect()
    };
    Board {
        as_of: p.as_of,
        day: p.day,
        late: p.late(now),
        market: market(p),
        up: of(&p.up, true),
        up_kept: of(&p.up_kept, true),
        down: of(&p.down, false),
        down_kept: of(&p.down_kept, false),
        puts: of(&p.puts, false),
        pairs: p.pairs.clone(),
        pairs_head: pairs_head(&p.pairs),
        pairs_how: PAIRS,
    }
}

/// 同一檔股票的認購和認售一起買（不猜漲跌）
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Pair {
    pub id: String,
    pub name: String,
    /// 買哪兩檔、各幾張、一共多少錢
    pub buy: String,
    /// 會賺會賠的機會、平均一次賺賠、划得來的機會
    pub odds: String,
    /// 划得來的機會有一半以上
    pub good: bool,
}

/// 權證組合怎麼看
pub const PAIRS: [&str; 3] = [
    "同一檔股票的認購和認售一起買，張數配好：股價小漲小跌時一邊賺一邊賠、差不多抵掉，漲跌夠大才賺。",
    "划得來的機會（可行機率）：平均起來會賺錢的機會，只看權證貴不貴，不猜漲跌；沒有算手續費。",
    "權證沒有以前的報價可以檢驗，這些是用股票過去的漲跌幅度算出來的，只當參考。",
];

/// 權證步驟挑好的組合（`warrants_top.json` 的 top），寫成人話
pub fn pairs<'a>(top: impl IntoIterator<Item = &'a Value>) -> Vec<Pair> {
    let one = |c: &Value| {
        let leg = |i: usize, kind: &str| {
            let l = &c["legs"][i];
            let name = [l["code"].as_str(), l["name"].as_str()].into_iter().flatten().collect::<Vec<_>>().join(" ");
            format!("{kind} {name} {} 張", c["lot_ratio"][i].as_u64().map_or("—".into(), |n| n.to_string()))
        };
        let money = num(&c["cost"]).map_or(String::new(), |v| format!("，一共約 {}", yuan(v)));
        let win = num(&c["p_win"]).map(percent).map(|w| format!("{w}% 會賺、{}% 會賠", 100 - w));
        let mean = num(&c["mean"]).map(|m| format!("平均一次{}", gain(m)));
        let f = num(&c["feasibility"]);
        let odds = [win, mean].into_iter().flatten().collect::<Vec<_>>().join("，");
        Pair {
            id: c["stock_id"].as_str().unwrap_or("").into(),
            name: c["stock_name"].as_str().unwrap_or("").into(),
            buy: format!("{}＋{}{money}", leg(0, "認購"), leg(1, "認售")),
            odds: [Some(odds).filter(|o| !o.is_empty()), f.map(|v| format!("划得來的機會 {}%", percent(v)))].into_iter().flatten().collect::<Vec<_>>().join("；"),
            good: f.is_some_and(|v| v >= 0.5),
        }
    };
    top.into_iter().map(one).collect()
}

/// 權證組合今天能不能買，一句話
pub fn pairs_head(v: &[Pair]) -> String {
    match (v.len(), v.iter().filter(|p| p.good).count()) {
        (0, _) => "今天沒有合用的組合。".into(),
        (n, 0) => format!("不猜漲跌，漲很多或跌很多才賺。今天最好的 {n} 組都划不來，不建議買。"),
        (n, g) if n == g => format!("不猜漲跌，漲很多或跌很多才賺。今天最好的 {n} 組都比較划得來。"),
        (n, g) => format!("不猜漲跌，漲很多或跌很多才賺。今天最好的 {n} 組裡，{g} 組比較划得來，其他不建議。"),
    }
}

impl Act {
    /// 清單上的一行：買 10 股 3189 景碩，約 3,575 元
    pub fn line(&self) -> String {
        let who = match &self.leg {
            Some(l) if self.name.is_empty() || self.name == l.name => format!("{} {}", l.code, l.name),
            Some(l) => format!("{} {}（{} {}）", l.code, l.name, self.id, self.name),
            None => format!("{} {}", self.id, self.name),
        };
        let money = if self.money.is_empty() { String::new() } else { format!("，{}", self.money) };
        format!("{} {}{money}", self.what, who.trim())
    }
}

/// 整張清單印成文字（指令列用）
pub fn report(t: &Todo) -> Vec<String> {
    let mut v = Vec::new();
    v.extend(t.late.iter().map(|l| format!("※ {l}")));
    v.extend(t.sample.map(|m| format!("（沒有填金額，先用 {} 示範）", yuan(m))));
    v.push(t.head.clone());
    for a in t.sell.iter().chain(&t.buy).chain(&t.keep) {
        v.push(format!("  ☐ {}{}", a.line(), if a.why.is_empty() { String::new() } else { format!("：{}", a.why) }));
        v.extend(a.more.iter().map(|(k, w)| format!("      {k}：{w}")));
    }
    v.extend(t.odds.iter().chain(&t.risk).cloned());
    v.push(t.next.clone());
    if !t.avoid.is_empty() {
        v.push(format!("先不要買：{}。", t.avoid.join("、")));
    }
    v.extend(t.notes.iter().chain(&t.how).map(|n| format!("- {n}")));
    v.push(t.sure.clone());
    v.push(t.note.into());
    v
}

/// 一行一檔的名字：3189 景碩
fn called(p: &Plan, id: &str) -> String {
    p.stocks.get(id).map_or_else(|| id.to_string(), |s| format!("{id} {}", s.name))
}

fn blank(p: &Plan) -> Todo {
    Todo {
        as_of: p.as_of,
        day: p.day,
        sample: None,
        late: None,
        head: String::new(),
        sell: Vec::new(),
        buy: Vec::new(),
        keep: Vec::new(),
        odds: None,
        risk: None,
        next: String::new(),
        avoid: Vec::new(),
        notes: Vec::new(),
        how: Vec::new(),
        sure: String::new(),
        after: format!("都做完了。下一張單子 {} {READY}以後出來。", md(p.day)),
        note: NOTE,
    }
}

/// 手上的一檔：賣掉、留著，還是不用動
fn hold(p: &Plan, id: &str, listed: bool) -> (&'static str, String) {
    let Some(s) = p.stocks.get(id) else { return ("不用動", "不在觀察的股票裡，系統沒有這檔的數字".into()) };
    let rank = s.rank.unwrap_or(0);
    let near = keep::KEEP;
    match at(p, id) {
        At::Good => ("留著", format!("還在看好名單（第 {rank} 名）")),
        At::GoodKept => ("留著", format!("還在前 {near} 名（第 {rank} 名），不用換")),
        At::Bad | At::BadKept => ("賣掉", format!("在不看好名單：一個月後 {}。不想賣的話，至少不要再買", chance(s))),
        _ if listed && (1..=near).contains(&rank) => ("留著", format!("還在前 {near} 名（第 {rank} 名），不用換")),
        At::Left | At::Middle if listed => ("賣掉", format!("掉出前 {near} 名了（現在第 {rank} 名，共 {} 檔）", p.ranked)),
        At::Unranked if listed => ("賣掉", "已經不在排名裡".into()),
        At::Unranked => ("不用動", "核心 AI 沒有排這檔，沒有名單可以照".into()),
        At::Left | At::Middle => ("不用動", format!("不在名單上（第 {rank} 名，共 {} 檔）：一個月後 {}", p.ranked, chance(s))),
    }
}

fn clean(v: &[String]) -> BTreeSet<String> {
    v.iter().map(|h| h.trim().to_uppercase()).filter(|h| !h.is_empty()).collect()
}

fn stocks(p: &Plan, a: &Ask) -> Todo {
    let mut t = blank(p);
    let (mut held, listed) = (clean(&a.held), clean(&a.listed));
    held.extend(listed.iter().cloned());
    let want = if a.count == 0 { N } else { a.count.min(N) };
    t.sample = (a.money <= 0.0 && held.is_empty()).then_some(SAMPLE[0]);
    let money = t.sample.unwrap_or(a.money.max(0.0));
    let mut staying = 0;
    for id in &held {
        let (what, why) = hold(p, id, listed.contains(id));
        let s = p.stocks.get(id);
        let line = Act { id: id.clone(), name: s.map(|s| s.name.clone()).unwrap_or_default(), what: what.into(), why, more: s.map(|s| stock_rows(p, s, Bought::Own)).unwrap_or_default(), ..Act::default() };
        staying += usize::from(what == "留著");
        if what == "賣掉" { t.sell.push(line) } else { t.keep.push(line) }
    }

    t.keep.sort_by_key(|k| (k.what != "留著", p.stocks.get(&k.id).and_then(|s| s.rank).unwrap_or(usize::MAX)));

    // 手上一直是 `want` 檔：缺幾檔補幾檔，照名次往下找還沒有的
    let open = want.saturating_sub(staying);
    let new: Vec<(&String, &Stock, f64)> = p.up.iter().filter(|id| !held.contains(*id)).filter_map(|id| Some((id, &p.stocks[id], p.stocks[id].price?))).collect();
    let share = if a.all { 1.0 } else { p.share.unwrap_or(1.0).min(1.0) };
    let mut bought: Vec<(&str, f64)> = Vec::new();
    let line = |id: &str, s: &Stock, what: String, money: String, n: Option<u64>| Act {
        id: id.into(),
        name: s.name.clone(),
        what,
        money,
        more: stock_rows(p, s, n.map_or(Bought::No, Bought::Shares)),
        ..Act::default()
    };
    if money > 0.0 && open > 0 {
        let units: Vec<f64> = new.iter().map(|x| x.2).collect();
        let picked = split(money * share * open as f64 / want as f64, &units, open);
        for &(i, n) in &picked {
            let ((id, s, price), n) = (new[i], whole(n));
            let cost = price * n as f64;
            bought.push((id, cost));
            t.buy.push(line(id, s, format!("買 {}", shares(n)), format!("約 {}", yuan(cost)), Some(n)));
        }
        let last = picked.last().map_or(new.len(), |x| x.0);
        let dear: Vec<String> =
            (0..last).filter(|i| !picked.iter().any(|x| x.0 == *i)).map(|i| format!("{}（1 股 {} 元）", called(p, new[i].0), price_text(new[i].2))).collect();
        if picked.is_empty() && !new.is_empty() {
            t.notes.push("這筆錢連 1 股都買不到：金額多一點，或選「全部拿去買」。".into());
        } else if !dear.is_empty() {
            t.notes.push(format!("分到的錢買不到 1 股，先跳過：{}。", dear.join("、")));
        }
    } else if !t.sell.is_empty() {
        // 沒有填金額：賣幾檔、換幾檔，用賣掉的錢
        for (id, s, price) in new.iter().take(open.min(t.sell.len())) {
            t.buy.push(line(id, s, "用賣掉的錢買".into(), format!("現在 1 股 {} 元", price_text(*price)), None));
        }
    }

    let total: f64 = bought.iter().map(|b| b.1).sum();
    let day = weekday(p.day);
    let rest = money - total;
    t.head = match (t.sell.len(), t.buy.len()) {
        (0, 0) if held.is_empty() => format!("{day}沒有要買的。"),
        (0, 0) => "今天不用動：手上的都留著。".into(),
        (0, b) => {
            let left = if held.is_empty() && rest >= 1000.0 { format!("；其他 {}先留著", yuan(rest)) } else { String::new() };
            format!("{day}開盤買 {b} 檔，一共約 {}{left}。", yuan(total))
        }
        (s, 0) => format!("{day}開盤賣 {s} 檔，其他不用動。"),
        (s, b) => format!("{day}開盤賣 {s} 檔、買 {b} 檔，其他不用動。"),
    };
    if !bought.is_empty() {
        let (who, all) = if bought.len() == 1 { ("這檔".to_string(), "") } else { (format!("這 {} 檔", bought.len()), "都") };
        t.odds = odds(p, bought.iter().map(|b| b.0)).map(|o| format!("{who}{all}是看好的：一個月後 {o}。"));
        t.risk = together(p, &bought).map(|(lose, win)| format!("{who}放一個月，10 次約 8 次會在賠 {}到賺 {}之間（估計）；運氣差的時候會賠更多。", yuan(lose), yuan(win)));
        if share < 0.995 {
            t.notes.push(format!("為什麼不全部買：{}想全部買就選「全部拿去買」。", share_note(share)));
        }
        if staying + bought.len() < N {
            t.notes.push(format!("檢驗過的做法是 {N} 檔平均分；檔數越少，運氣的成分越大。"));
        }
        if total / (bought.len() as f64) < 1000.0 {
            t.notes.push("每檔不到 1,000 元，手續費會吃掉不少（很多券商每一筆有最低收費）：檔數少一點比較划算。".into());
        }
    }
    t.next = format!("每個交易日看一次就好：寫「賣掉」才賣，沒寫就不用動。一檔大約放一個月（到 {} 左右），掉出前 {} 名就會寫「賣掉」。", md(p.month), keep::KEEP);
    t.avoid = p.down.iter().map(|id| called(p, id)).collect();
    t.how = [
        "打開券商的 App，選「買進」，輸入代號和股數。",
        "不到 1 張（1,000 股）的要選「零股」；零股要自己填價格，填現在的賣價就很容易買到。",
        "買到以後在這裡打勾，網頁就會記得你有這檔，之後自動告訴你什麼時候賣。",
    ]
    .map(str::to_string)
    .to_vec();
    t
}

fn warrants(p: &Plan, a: &Ask) -> Todo {
    let mut t = blank(p);
    let call = a.way == Way::Call;
    t.sample = (a.money <= 0.0 && a.legs.is_empty()).then_some(SAMPLE[1]);
    let money = t.sample.unwrap_or(a.money.max(0.0));
    let want = if a.count == 0 { N } else { a.count.min(N) };
    let leg = |id: &String| p.stocks.get(id).and_then(|s| Some((id.clone(), s, if call { s.call.as_ref()? } else { s.put.as_ref()? })));
    let list = if call { &p.up } else { &p.down };
    let mut can: Vec<_> = list.iter().filter_map(leg).collect();
    let none = list.len() - can.len();
    let mut only_reference = false;
    let (side, kind, way) = if call { ("看好", "認購", "上") } else { ("不看好", "認售", "下") };
    if none > 0 && none < list.len() {
        t.notes.push(format!("{side}的 {} 檔裡，{none} 檔今天沒有合用的{kind}權證（快到期、離現在的股價太遠，或沒什麼人買賣）。", list.len()));
    }
    // 不看好名單買不到認售時：名次也在後面、買得到的（使用者 2026-12-24「附上當參考」）
    if !call && can.is_empty() {
        can = p.puts.iter().filter_map(leg).collect();
        only_reference = !can.is_empty();
    }
    let units: Vec<f64> = can.iter().map(|x| x.2.ask * 1000.0).collect();
    // 手上的還沒賣完就先不買新的：這筆錢已經用掉了
    let busy = a.legs.iter().any(|l| l.by > p.day);
    let picked = if busy || money <= 0.0 { Vec::new() } else { split(money, &units, want) };
    if let Some(last) = picked.last() {
        let dear: Vec<String> =
            (0..last.0).filter(|i| !picked.iter().any(|x| x.0 == *i)).map(|i| format!("{}（1 張 {}）", called(p, &can[i].0), yuan(units[i]))).collect();
        if !dear.is_empty() {
            t.notes.push(format!("分到的錢買不到 1 張，先跳過：{}。", dear.join("、")));
        }
    }
    for &(i, n) in &picked {
        let (id, s, l) = &can[i];
        t.buy.push(Act {
            id: id.clone(),
            name: s.name.clone(),
            leg: Some(Own { code: l.code.clone(), name: l.name.clone(), by: p.weeks }),
            what: format!("買 {} 張", commas(n as f64)),
            money: format!("約 {}", yuan(units[i] * n as f64)),
            why: need(l, s.price, p.weeks),
            more: leg_rows(p, l, s.price).into_iter().filter(|(k, _)| k != WHICH && k != NEED).collect(),
        });
    }
    let total: f64 = picked.iter().map(|&(i, n)| units[i] * n as f64).sum();
    let least = units.iter().copied().fold(f64::INFINITY, f64::min);
    t.head = match t.buy.len() {
        0 if busy => "今天不用再買權證，手上的還沒到要賣的時候。".into(),
        0 if least.is_finite() => format!("這筆錢連 1 張都買不到：最便宜的 1 張要 {}。", yuan(least)),
        0 => format!("今天沒有合用的{kind}權證，不用買。"),
        n if only_reference => {
            format!("{side}的 {} 檔今天都買不到合用的{kind}權證。下面 {n} 檔名次也在後面、買得到（一共約 {}），但是這樣換沒有檢驗過，只當參考。", list.len(), yuan(total))
        }
        n => format!("{}買 {n} 檔權證，一共約 {}。", weekday(p.day), yuan(total)),
    };
    let means: Vec<f64> = picked.iter().filter_map(|&(i, _)| can[i].2.mean).collect();
    if !t.buy.is_empty() {
        let more = if call { "漲" } else { "跌" };
        t.odds = odds(p, picked.iter().map(|&(i, _)| can[i].0.as_str())).map(|o| format!("股票本身一個月後 {o}；權證要{more}得夠多才賺。"));
        let mean = means.iter().sum::<f64>() / means.len().max(1) as f64;
        let price = if means.is_empty() { String::new() } else { format!("只看價格的話，平均一次{}；股價真的往{way}走才會賺。", gain(mean)) };
        t.risk = Some(format!("最多就是賠光這 {}。{price}只拿賠光也沒關係的錢來買。", yuan(total)));
    }
    t.next = format!("{} 左右就賣掉，賺賠都賣：權證放越久越不值錢，不要放到最後一天。", md(p.weeks));
    t.how = [
        "第一次買權證，要先在券商簽「風險預告書」。",
        "打開券商的 App，選「買進」，輸入權證的代號（不是股票的代號）和張數，價格填現在的賣價。",
        "買到以後在這裡打勾，時間到了網頁會提醒你賣。",
    ]
    .map(str::to_string)
    .to_vec();
    t
}

// ---------------------------------------------------------------- 句子

/// 「61% 會漲、39% 會跌」
pub fn chance(s: &Stock) -> String {
    s.up.map_or("漲跌的機會沒有算出來".into(), |u| format!("{u}% 會漲、{}% 會跌", 100 - u))
}

/// 幾檔一起說：「60～61% 會漲、39～40% 會跌（平常一檔股票 52%、48%）」
fn odds<'a>(p: &Plan, ids: impl Iterator<Item = &'a str>) -> Option<String> {
    let v: Vec<u32> = ids.filter_map(|id| p.stocks.get(id)?.up).collect();
    let (lo, hi) = (*v.iter().min()?, *v.iter().max()?);
    let span = |a: u32, b: u32| if a == b { format!("{a}%") } else { format!("{a}～{b}%") };
    Some(format!("{} 會漲、{} 會跌{}", span(lo, hi), span(100 - hi, 100 - lo), usual(p)))
}

/// 「（平常一檔股票 52%、48%）」
fn usual(p: &Plan) -> String {
    p.usual.map_or(String::new(), |u| format!("（平常一檔股票 {u}%、{}%）", 100 - u))
}

fn stock_rows(p: &Plan, s: &Stock, bought: Bought) -> Vec<Row> {
    let mut rows = Vec::new();
    if let Some(price) = s.price {
        let lot = if matches!(bought, Bought::Own) { String::new() } else { format!("；1 張 {}，也可以只買零股", yuan(price * 1000.0)) };
        rows.push(("現在的價格".into(), format!("{} 元（{} 收盤）{lot}", price_text(price), md(p.as_of))));
        if let (Some(lo), Some(hi)) = (s.low, s.high) {
            let own = if let Bought::Shares(n) = bought {
                let v = n as f64;
                format!("，這 {}大約賠 {}到賺 {}", shares(n), yuan((price - lo) * v), yuan((hi - price) * v))
            } else {
                String::new()
            };
            let usual = if s.up.is_some() { usual(p) } else { String::new() };
            rows.push(("一個月後".into(), format!("{}{usual}；10 次約 8 次在 {}～{} 元之間{own}", chance(s), rough(lo), rough(hi))));
        }
    }
    rows
}

/// 這檔股票現在是：還沒買、要買幾股、手上有的（不寫 1 張多少錢）
#[derive(Clone, Copy)]
enum Bought {
    No,
    Shares(u64),
    Own,
}

/// 怎樣才賺：到時候股價要在哪裡
fn need(l: &Leg, spot: Option<f64>, day: NaiveDate) -> String {
    let (Some(at), Some(spot)) = (l.even, spot) else { return format!("股價{}才會賺", if l.call { "漲" } else { "跌" }) };
    let gap = at / spot - 1.0;
    let side = if l.call { "以上" } else { "以下" };
    let than = if gap >= 0.0 { "高" } else { "低" };
    format!("{} 時股價要在 {} 元{side}才賺（比現在{than} {:.1}%）", md(day), rough(at), gap.abs() * 100.0)
}

/// 股票放幾成、為什麼（[`Plan::share`]）
pub fn share_note(share: f64) -> String {
    format!("大盤現在震得比平常大，股票只放 {}%，賺賠的幅度才和平常差不多。這只會讓你少賠也少賺，不會變得比較準；", percent(share))
}

/// 看了大盤的數字以後怎麼做（今日風險分頁、AI 對話的大盤回答共用）
pub fn market(p: &Plan) -> Vec<String> {
    let mut v = vec!["不用因為大盤買或賣：往哪邊走看不準，看得比較準的是震得大不大。".to_string()];
    if let Some(s) = p.share {
        v.push(if s < 0.995 { share_note(s).trim_end_matches('；').to_string() + "。" } else { "大盤現在震得沒有比平常大，照平常的放就好。".into() });
    }
    v
}

/// 買權證有多少把握：權證自己的，加上挑股票的
pub fn legs_and_stocks(p: &Plan) -> String {
    if p.legs_sure.is_empty() { p.sure.clone() } else { format!("{}挑股票的成績：{}", p.legs_sure, p.sure) }
}

/// 一檔權證一句話：046512 愛普國票66購03，1 張 1,130 元；1/19 時股價要在 480 元以上才賺（比現在高 13.6%）；35% 會賺、65% 會賠
pub fn leg_line(p: &Plan, l: &Leg, spot: Option<f64>) -> String {
    let odds = l.win.map_or(String::new(), |w| format!("；{w}% 會賺、{}% 會賠", 100 - w));
    format!("{}；{}{odds}", l.short(), need(l, spot, p.weeks))
}

impl Leg {
    /// 046512 愛普國票66購03，1 張 1,130 元
    pub fn short(&self) -> String {
        format!("{} {}，1 張 {}", self.code, self.name, yuan(self.ask * 1000.0))
    }
}

/// 一檔權證：一行一件事（頁面、AI 對話共用）
pub fn leg_rows(p: &Plan, l: &Leg, spot: Option<f64>) -> Vec<Row> {
    let (kind, way) = if l.call { ("認購", "漲") } else { ("認售", "跌") };
    let lot = l.ask * 1000.0;
    let mut rows: Vec<Row> = vec![
        (WHICH.into(), format!("{} {}（{kind}：股價{way}才會賺）", l.code, l.name)),
        ("多少錢".into(), format!("{} 元，1 張 {}（手續費另外算）", l.ask, yuan(lot))),
        ("什麼時候賣".into(), format!("放三個星期，{} 左右就賣；最後一天是 {}，不要放到那天", md(p.weeks), l.last_day.format("%Y/%-m/%-d"))),
        (NEED.into(), need(l, spot, p.weeks)),
    ];
    if let Some(w) = l.win {
        let mean = l.mean.map_or(String::new(), |m| format!("，平均一次{}", gain(m)));
        rows.push(("會賺會賠多少".into(), format!("{w}% 會賺、{}% 會賠{mean}（沒有把看好、不看好算進去）；最多賠光 {}", 100 - w, yuan(lot))));
    }
    rows
}

/// 賺 2.4%、賠 0.7%
pub fn gain(v: f64) -> String {
    format!("{} {:.1}%", if v >= 0.0 { "賺" } else { "賠" }, v.abs() * 100.0)
}

/// 9 股、2 張、3 張又 250 股；10 張以上只算整張
fn shares(n: u64) -> String {
    match (n / 1000, n % 1000) {
        (0, s) => format!("{s} 股"),
        (l, 0) => format!("{l} 張"),
        (l, _) if l >= 10 => format!("{} 張", commas(l as f64)),
        (l, s) => format!("{l} 張又 {s} 股"),
    }
}

fn commas(v: f64) -> String {
    let s = (v.abs().round() as u64).to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// 去掉小數後面多的 0
fn trim(s: String) -> String {
    if s.contains('.') { s.trim_end_matches('0').trim_end_matches('.').into() } else { s }
}

/// 3,803 元、4.2 萬元、1.3 億元
pub fn yuan(v: f64) -> String {
    let v = v.abs();
    match v {
        _ if v >= 99_950_000.0 => format!("{} 億元", (v / 1e7).round() / 10.0),
        _ if v >= 9_999.5 => format!("{} 萬元", (v / 1e3).round() / 10.0),
        _ if v < 100.0 => format!("{} 元", trim(format!("{v:.2}"))),
        _ => format!("{} 元", commas(v)),
    }
}

/// 真的價格：422.5、2,080、19.05
pub fn price_text(v: f64) -> String {
    match v {
        _ if v >= 1000.0 => commas(v),
        _ if v >= 100.0 => trim(format!("{v:.1}")),
        _ => trim(format!("{v:.2}")),
    }
}

/// 估計的價格：不寫太細
fn rough(v: f64) -> String {
    match v {
        _ if v >= 100.0 => commas(v),
        _ if v >= 10.0 => trim(format!("{v:.1}")),
        _ => trim(format!("{v:.2}")),
    }
}

/// 1/25
pub fn md(d: NaiveDate) -> String {
    format!("{}/{}", d.month(), d.day())
}

/// 12/28（一）
pub fn weekday(d: NaiveDate) -> String {
    let w = ["一", "二", "三", "四", "五", "六", "日"][d.weekday().num_days_from_monday() as usize];
    format!("{}（{w}）", md(d))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use serde_json::json;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    fn at_time(s: &str) -> NaiveDateTime {
        NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap()
    }

    /// 2027-03-05（五）收盤：A1～A3 看好、B1、B2 不看好、M1 不在名單上；股價 100、200、3,000、50、60、80。
    /// A1 有認購、B1 沒有認售；M2 是買得到認售的參考
    pub(crate) fn sample() -> Plan {
        let leg = |code: &str, k: f64| json!({"code": code, "name": format!("{code}權證"), "strike": k, "last_day": "2027-09-01", "bid": 1.0, "ask": 1.02, "iv_ask": 0.6});
        let row = |id: &str, side: &str, rank: u32, chance: f64| json!({"stock_id": id, "stock_name": format!("{id}公司"), "side": side, "rank": rank, "chance": chance, "leg": null, "why": "市場上沒有這檔的權證"});
        let mut a1 = row("A1", "看多", 1, 0.61);
        a1["leg"] = leg("C1", 110.0);
        a1["p_win"] = json!(0.36);
        a1["mean"] = json!(-0.04);
        a1["why"] = Value::Null;
        let mut m2 = row("M2", "看空", 35, 0.53);
        m2["leg"] = leg("P2", 75.0);
        m2["p_win"] = json!(0.4);
        m2["mean"] = json!(-0.05);
        let w = json!({
            "rank_n": 40, "base": 0.52,
            "top": [a1, row("A2", "看多", 2, 0.61), row("A3", "看多", 3, 0.6), row("B1", "看空", 40, 0.56), row("B2", "看空", 39, 0.56)],
            "kept": [row("K1", "看多", 12, 0.59)],
            "reference": {"看空": [m2]},
            "each": {}, "ranks": {"A1": 1, "A2": 2, "A3": 3, "K1": 12, "L1": 22, "M1": 25, "M2": 35, "B2": 39, "B1": 40},
            "tested": {"from": 2016, "to": 2026, "top_up": 0.62, "top_ret": 0.024, "bottom_up": 0.43, "bottom_ret": -0.007, "all_up": 0.52, "all_ret": 0.014},
        });
        let st = |id: &str, price: f64, up: f64| json!({"stock_id": id, "name": format!("{id}公司"), "position": {"latest": price}, "prob": {"up": up, "up_label": "有歷史驗證"}});
        let turning = json!({
            "stocks": [st("A1", 100.0, 0.61), st("A2", 200.0, 0.61), st("A3", 3000.0, 0.6), st("K1", 90.0, 0.59), st("L1", 70.0, 0.55),
                st("M1", 80.0, 0.54), st("M2", 80.0, 0.47), st("B2", 60.0, 0.44), st("B1", 50.0, 0.44)],
            "watch": [{"stock_id": "0050", "name": "元大台灣50", "position": {"latest": 180.0}, "prob": {"up": 0.55, "up_label": "僅供參考"}}],
        });
        let band = |p: f64| json!({"band": {"q10": vec![p * 0.8; 31], "q90": vec![p * 1.25; 31]}});
        let charts = json!({"stocks": {"A1": band(100.0), "A2": band(200.0), "A3": band(3000.0), "K1": band(90.0), "B1": band(50.0)}});
        let left = BTreeMap::from([("L1".to_string(), d("2027-03-05"))]);
        let p = build(&w, &turning, &charts, d("2027-03-05"), [d("2027-03-08"), d("2027-04-01"), d("2027-03-26")], &left);
        let sure = sure(&w, Some(&json!({"periods": 0})), Some(d("2027-04-01")));
        Plan { share: Some(0.4), rho: Some(0.5), sure, ..p }
    }

    fn ids(v: &[Act]) -> Vec<(&str, &str)> {
        v.iter().map(|a| (a.id.as_str(), a.what.as_str())).collect()
    }

    #[test]
    fn money_is_split_evenly_and_what_one_share_cannot_buy_is_skipped() {
        assert_eq!(split(900.0, &[100.0, 5000.0, 50.0, 30.0], 3), [(0, 3), (2, 6), (3, 10)]);
        // 分成 3 份買不起第一檔、2 份就可以
        assert_eq!(split(900.0, &[400.0, 100.0], 3), [(0, 1), (1, 4)]);
        assert!(split(10.0, &[400.0, 100.0], 3).is_empty());
        assert!(split(900.0, &[], 3).is_empty());
    }

    #[test]
    fn a_stock_is_one_order() {
        for (n, want, text) in [(999, 999, "999 股"), (1085, 1000, "1 張"), (1900, 1900, "1 張又 900 股"), (12_345, 12_000, "12 張")] {
            assert_eq!(whole(n), want);
            assert_eq!(shares(whole(n)), text);
        }
    }

    #[test]
    fn amounts_read_like_people_say_them() {
        let v = [19.05, 3802.5, 9999.9, 42_250.0, 422_500.0, 12_300_000.0, 99_960_000.0, 150_000_000.0].map(yuan);
        assert_eq!(v, ["19.05 元", "3,803 元", "1 萬元", "4.2 萬元", "42.3 萬元", "1230 萬元", "1 億元", "1.5 億元"]);
        assert_eq!([2080.0, 422.5, 19.05, 72.6].map(price_text), ["2,080", "422.5", "19.05", "72.6"]);
        assert_eq!([1512.4, 438.6, 75.31, 9.876].map(rough), ["1,512", "439", "75.3", "9.88"]);
    }

    #[test]
    fn the_first_list_says_what_to_buy_and_how_much() {
        let p = sample();
        let t = todo(&p, &Ask { money: 100_000.0, ..Ask::default() }, at_time("2027-03-06 10:00"));
        // 4 成 = 40,000 元，3 檔平均分（名單只有 3 檔）
        assert_eq!(ids(&t.buy), [("A1", "買 133 股"), ("A2", "買 66 股"), ("A3", "買 4 股")]);
        assert_eq!(t.head, "3/8（一）開盤買 3 檔，一共約 3.9 萬元；其他 6.2 萬元先留著。");
        assert_eq!(t.odds.as_deref(), Some("這 3 檔都是看好的：一個月後 60～61% 會漲、39～40% 會跌（平常一檔股票 52%、48%）。"));
        assert!(t.risk.as_ref().unwrap().contains("10 次約 8 次會在賠"), "{:?}", t.risk);
        assert!(t.sell.is_empty() && t.keep.is_empty() && t.late.is_none() && t.sample.is_none());
        assert_eq!(t.avoid, ["B1 B1公司", "B2 B2公司"]);
        assert!(t.notes[0].contains("股票只放 40%"), "{:?}", t.notes);
        assert!(t.sure.contains("62% 會漲、38% 會跌，平均賺 2.4%") && t.sure.contains("平均賠 0.7%") && t.sure.contains("第一個在 4/1 左右"), "{}", t.sure);
        // 全部拿去買、只買 2 檔
        let t = todo(&p, &Ask { money: 100_000.0, count: 2, all: true, ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert_eq!(ids(&t.buy), [("A1", "買 500 股"), ("A2", "買 250 股")]);
        assert_eq!(t.head, "3/8（一）開盤買 2 檔，一共約 10 萬元。");
        // 分到的錢不夠買 1 股的跳過，並且說出來
        let t = todo(&p, &Ask { money: 5_000.0, ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert_eq!(ids(&t.buy), [("A1", "買 10 股"), ("A2", "買 5 股")]);
        // 沒有填金額：用示範的金額
        assert_eq!(todo(&p, &Ask::default(), at_time("2027-03-06 10:00")).sample, Some(100_000.0));
    }

    #[test]
    fn later_lists_say_what_to_sell_and_what_to_keep() {
        let p = sample();
        let v = |s: &[&str]| s.iter().map(|x| x.to_string()).collect::<Vec<_>>();
        // A1、K1、L1 是照名單買的；M1、b1、0050、9999 是自己的
        let a = Ask { money: 100_000.0, count: 3, listed: v(&["A1", "K1", "L1"]), held: v(&["M1", " b1 ", "0050", "9999", ""]), ..Ask::default() };
        let t = todo(&p, &a, at_time("2027-03-06 10:00"));
        assert_eq!(ids(&t.sell), [("B1", "賣掉"), ("L1", "賣掉")]);
        assert_eq!(ids(&t.keep), [("A1", "留著"), ("K1", "留著"), ("M1", "不用動"), ("0050", "不用動"), ("9999", "不用動")]);
        assert_eq!(ids(&t.buy), [("A2", "買 66 股")], "3 檔裡少 1 檔，補名次最前面、還沒有的");
        assert_eq!(t.head, "3/8（一）開盤賣 2 檔、買 1 檔，其他不用動。");
        assert_eq!(t.sell[1].why, "掉出前 20 名了（現在第 22 名，共 40 檔）");
        assert_eq!(t.keep[2].why, "不在名單上（第 25 名，共 40 檔）：一個月後 54% 會漲、46% 會跌");
        // 同一檔不是照名單買的，就不叫人賣
        let t = todo(&p, &Ask { held: v(&["L1"]), ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert_eq!((t.sell.len(), t.head.as_str()), (0, "今天不用動：手上的都留著。"));
        // 沒填金額：賣幾檔，用賣掉的錢換幾檔
        let t = todo(&p, &Ask { listed: v(&["L1"]), ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert_eq!(ids(&t.buy), [("A1", "用賣掉的錢買")]);
    }

    #[test]
    fn warrants_say_when_to_sell_and_are_sold_when_due() {
        let p = sample();
        let now = at_time("2027-03-06 10:00");
        let t = todo(&p, &Ask { money: 5_000.0, way: Way::Call, ..Ask::default() }, now);
        assert_eq!((t.buy.len(), t.buy[0].what.as_str(), t.buy[0].money.as_str()), (1, "買 4 張", "約 4,080 元"));
        assert_eq!(t.buy[0].leg, Some(Own { code: "C1".into(), name: "C1權證".into(), by: d("2027-03-26") }));
        assert!(t.buy[0].why.starts_with("3/26 時股價要在 ") && t.buy[0].why.contains("元以上才賺（比現在高 "), "{}", t.buy[0].why);
        assert!(t.risk.as_ref().unwrap().starts_with("最多就是賠光這 4,080 元。"), "{:?}", t.risk);
        // 不看好名單買不到認售：換成參考的，並且說清楚
        let t = todo(&p, &Ask { money: 5_000.0, way: Way::Put, ..Ask::default() }, now);
        assert!(t.head.contains("都買不到合用的認售權證") && t.head.contains("沒有檢驗過"), "{}", t.head);
        assert!(t.buy[0].why.contains("元以下才賺（比現在低 "), "{}", t.buy[0].why);
        // 手上的：還沒到期就留著、不再買；到了就賣，看股票的時候也會提醒
        let own = |by: &str| Own { code: "C1".into(), name: "C1權證".into(), by: d(by) };
        let t = todo(&p, &Ask { money: 5_000.0, way: Way::Call, legs: vec![own("2027-03-20")], ..Ask::default() }, now);
        assert_eq!((t.buy.len(), t.keep[0].why.as_str()), (0, "3/20 左右賣"));
        let t = todo(&p, &Ask { money: 1_000.0, legs: vec![own("2027-03-08")], ..Ask::default() }, now);
        assert_eq!(t.sell[0].line(), "賣掉 C1 C1權證");
        assert!(t.head.starts_with("3/8（一）先賣 1 檔到期的權證。"), "{}", t.head);
    }

    #[test]
    fn an_old_list_is_not_to_be_followed() {
        let p = sample();
        let late = |s: &str| todo(&p, &Ask::default(), at_time(s)).late;
        assert_eq!(late("2027-03-08 13:29"), None);
        assert!(late("2027-03-08 13:30").unwrap().contains("已經收盤"));
        assert!(late("2027-03-09 08:00").unwrap().contains("已經過了"));
    }

    #[test]
    fn each_stock_says_what_the_list_says() {
        let p = sample();
        let act = |id: &str| p.stocks[id].act.clone();
        assert!(act("A1").starts_with("在看好名單（第 1 名）。照名單做：3/8（一）開盤買"), "{}", act("A1"));
        assert!(act("K1").contains("還沒有的不用追"));
        assert!(act("L1").starts_with("3/5 離開看好名單（現在第 22 名）"), "{}", act("L1"));
        assert!(act("M1").contains("手上有的也不用動"));
        assert!(act("B2").starts_with("在不看好名單（倒數第 2 名）"), "{}", act("B2"));
        assert!(act("0050").contains("沒有排這檔"));
        let v = view(&p, "A1", at_time("2027-03-06 10:00")).unwrap();
        assert_eq!(v.stock[0].1, "100 元（3/5 收盤）；1 張 10 萬元，也可以只買零股");
        assert_eq!(v.stock[1].1, "61% 會漲、39% 會跌（平常一檔股票 52%、48%）；10 次約 8 次在 80～125 元之間");
        assert_eq!(v.call.len(), 5);
        assert!(v.put.is_empty());
        assert_eq!(view(&p, "B1", at_time("2027-03-06 10:00")).unwrap().put[0].0, "沒有合用的認售權證");
        // 沒有驗證過的機會不拿來用
        assert_eq!(p.stocks["0050"].up, None);
        assert!(view(&p, "XXXX", at_time("2027-03-06 10:00")).is_none());
    }

    #[test]
    fn the_board_lists_every_stock_with_its_warrant() {
        let b = board(&sample(), at_time("2027-03-06 10:00"));
        assert_eq!(b.up.iter().map(|l| l.id.as_str()).collect::<Vec<_>>(), ["A1", "A2", "A3"]);
        assert_eq!(b.up[0].leg.as_deref(), Some("C1 C1權證，1 張 1,020 元"));
        assert_eq!((b.up[1].leg.as_deref(), b.up[1].rows[0].0.as_str()), (None, "沒有合用的認購權證"));
        assert_eq!((b.up_kept.len(), b.down.len(), b.down_kept.len()), (1, 2, 0));
        assert!(b.puts[0].leg.is_some() && b.puts[0].rows[0].1.contains("股價跌才會賺"));
    }

    #[test]
    fn the_break_even_price_agrees_with_the_chance_to_win() {
        // 和 warrantjob::score::leg_eval 同一套算法：到時候的股價有幾個會賺，就有幾個在打平價的那一邊
        let (spot, k, ratio, as_of, last) = (100.0, 108.0, 0.05, d("2027-03-05"), d("2027-09-01"));
        let t = (last - as_of).num_days() as f64 / 365.0;
        for call in [true, false] {
            let price = |sig: f64| bs::bs(spot, k, t, sig, call) * ratio;
            let (ask, bid) = (price(0.62), price(0.6));
            let l = json!({"code": "C", "name": "C", "strike": k, "last_day": "2027-09-01", "bid": bid, "ask": ask, "iv_ask": 0.62});
            let even = break_even(&l, &quote(&l, call).unwrap(), spot, as_of).unwrap();
            let s1: Vec<f64> = (50..200).map(f64::from).collect();
            let wins = bs::bs_vec(&s1, k, t - H as f64 / 252.0, 0.6, call).iter().filter(|v| **v * (1.0 - TAX) > ask / ratio).count();
            let side = s1.iter().filter(|s| if call { **s > even } else { **s < even }).count();
            assert_eq!(wins, side, "打平價 {even}");
            assert!(if call { even > spot } else { even < spot }, "放三個星期、買賣有價差：股價不動會賠（{even}）");
        }
    }

    #[test]
    fn a_stock_that_left_is_remembered_until_it_comes_back() {
        let day = |n: u64| d("2027-01-04") + chrono::Days::new(n);
        let on = |v: &[&str]| -> keep::Sides { [v.iter().map(|x| (x.to_string(), day(0))).collect(), keep::Held::new()] };
        let h = [(day(0), on(&["A", "B", "C"])), (day(1), on(&["A", "B"])), (day(2), on(&["A"])), (day(3), on(&["A", "B"]))];
        assert_eq!(left_lately(&h), BTreeMap::from([("C".to_string(), day(1))]), "B 回來了、C 沒有");
        assert_eq!(left_lately(&h[..3]), BTreeMap::from([("B".to_string(), day(2)), ("C".to_string(), day(1))]));
        assert!(left_lately(&[]).is_empty());
        // 一個月以前離開的不提
        let long: Vec<_> = (0..40).map(|n| (day(n), on(if n < 5 { &["A", "Z"] } else { &["A"] }))).collect();
        assert!(left_lately(&long).is_empty());
    }
}

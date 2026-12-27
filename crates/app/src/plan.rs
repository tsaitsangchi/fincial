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
use crate::stockrank::{keep, lists::N, live::ETF};
use crate::warrantjob::{H, TAX, bs, estimate::tick};

pub const PLAN_FILE: &str = "plan.json";

/// 名單的機會和個股的範圍都是看 20 個交易日（一個月）
const MONTH: usize = 20;
/// 沒有填金額時拿來示範的：買股票、買權證
const SAMPLE: [f64; 2] = [100_000.0, 10_000.0];
/// 常態分布 10%、90% 的位置（個股範圍的上下緣）
const TENTH: f64 = 1.281_551_565_5;
const REVIEW: &str = "核心 AI 看好的 10 檔";
/// 真的賣價比這裡寫的貴一成以上就先不要買
const DEAR: f64 = 0.1;
/// 權證說明裡，清單那一行已經寫了的兩項
const WHICH: &str = "買哪一檔";
const NEED: &str = "怎樣才賺";
pub(crate) const ELSE: &str = "買不到的話";
/// 收盤的時間；每晚的更新大約這時候做完
const CLOSE: NaiveTime = NaiveTime::from_hms_opt(13, 30, 0).unwrap();
pub(crate) const READY: &str = "晚上 11 點半";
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
    /// 大盤震得比平常大時，股票先放幾成（「今日風險」同一個數字）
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
    /// 上線以後的名單走到哪了，和同一段時間放 0050 比（也接在 `sure` 後面）；還沒有是空的
    #[serde(default)]
    pub versus: String,
    /// 名單下一個交易日晚上要換排名：先說一聲，免得早上照著買、晚上就被叫賣掉幾檔；不換是空的
    #[serde(default)]
    pub swap: String,
    /// 買權證有多少把握：只有上線以後的紙上交易（沒有以前的報價可以檢驗）
    #[serde(default)]
    pub legs_sure: String,
    /// 名單以前放一個月（20 個交易日）平均漲跌多少：看好、不看好
    #[serde(default)]
    pub past: [Option<f64>; 2],
    /// 上市權證的價格是估計的，和真的賣價差多少（一句話）
    #[serde(default)]
    pub legs_price: String,
    /// 另一種玩法：同一檔股票的認購和認售一起買
    #[serde(default)]
    pub pairs: Vec<Pair>,
    pub stocks: BTreeMap<String, Stock>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stock {
    pub name: String,
    /// 產業（去掉「電子工業」這種籠統的）
    #[serde(default)]
    pub industry: Option<String>,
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
    /// 收盤時的賣價（買的時候付的，一單位；一張 1,000 單位）
    pub ask: f64,
    /// 賣價是估的（上市權證，2026-12-28 起；`warrantjob::estimate`）
    #[serde(default)]
    pub est: bool,
    /// 股價每動 1%，權證大約動百分之幾
    #[serde(default)]
    pub lever: Option<f64>,
    pub last_day: NaiveDate,
    /// 放三個星期賣掉：賺錢的機會（%）、平均賺賠（沒有把看好、不看好算進去）
    pub win: Option<u32>,
    pub mean: Option<f64>,
    /// 到時候股價在哪裡剛好不賺不賠
    pub even: Option<f64>,
    /// 下單時買不到的話，改買哪一檔：同一檔股票、同一邊的下一順位。上市權證的價格是估計的，看不出有沒有人在賣，所以要有備選
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<Box<Leg>>,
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
    /// 下單時買不到的權證（代號）：換成下一順位，或清單上的下一檔股票
    pub cant: Vec<String>,
    /// 放進去的錢一半買 0050、買了放著，另一半照名單（使用者 2026-12-27：「加進單子」；預設還是全部照名單）
    pub fund: bool,
    /// 照單子買的各花了多少（代號 → 元；網頁打勾時記下來）：0050 還差多少才到一半、還有沒有錢買
    pub paid: BTreeMap<String, f64>,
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
    /// 照著做以前先看的一句：清單過了日子，或名單馬上要換排名
    pub late: Option<String>,
    pub head: String,
    pub sell: Vec<Act>,
    pub buy: Vec<Act>,
    pub keep: Vec<Act>,
    /// 買的這些：漲跌的機會、會賺會賠多少
    pub odds: Option<String>,
    pub risk: Option<String>,
    /// 錢少的時候：最低手續費一年會吃掉多少
    pub fee: Option<String>,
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
    /// 以前的名單量到的（買股票才有）：做多久才看得出好壞、大跌的時候會怎樣
    pub past: Vec<&'static str>,
    /// 全部打勾以後說的話
    pub after: String,
    /// 使用者說買不到、已經換掉的有幾檔
    pub cant: usize,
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
    /// 同一個數字（元）：網頁打勾時記下來
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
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
        est: l["est"].as_bool().unwrap_or(false),
        lever: None,
        last_day: l["last_day"].as_str()?.parse().ok()?,
        win: num(&l["p_win"]).map(percent),
        mean: num(&l["mean"]),
        even: None,
        next: None,
    })
}

/// 股價每動 1%，權證大約動百分之幾
fn lever(l: &Value, leg: &Leg, spot: f64, as_of: NaiveDate) -> Option<f64> {
    let (k, iv, t) = (num(&l["strike"])?, num(&l["iv_ask"])?, (leg.last_day - as_of).num_days() as f64 / 365.0);
    Some(bs::delta(spot, k, t, iv, leg.call).abs() * spot / bs::bs(spot, k, t, iv, leg.call)).filter(|v| v.is_finite())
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

/// 認購、認售各挑好的那一檔：名單上寫的（和權證分頁同一檔），沒有就用每檔可行機率最高的；再記下一順位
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
    let mut order = named.chain(d["each"][id][if call { "calls" } else { "puts" }].as_array().into_iter().flatten().cloned());
    let full = |l: &Value| {
        let leg = quote(l, call)?;
        let even = spot.and_then(|s| break_even(l, &leg, s, as_of));
        let lever = spot.and_then(|s| lever(l, &leg, s, as_of));
        Some(Leg { even, lever, ..leg })
    };
    let first = full(&order.next()?)?;
    let next = order.filter(|l| l["code"].as_str() != Some(first.code.as_str())).find_map(|l| full(&l)).map(Box::new);
    Some(Leg { next, ..first })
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
    let soon = &review["soon"];
    let versus = soon["done"].as_str().unwrap_or("").to_string() + soon["text"].as_str().filter(|_| !soon["lists"].as_array().is_none_or(Vec::is_empty)).unwrap_or("");
    let sure = sure(&w["directional"], first, first_answer) + &versus;
    let paper = &w["directional_paper"];
    let first_sale = paper["first_signal"].as_str().and_then(|s| s.parse().ok()).map(|d| health::nth_open(dir, d, 1 + H));
    let legs_sure = legs_sure(paper, first_sale);
    let p = build(&w["directional"], &read(crate::STOCK_TURNING_FILE)?, &read(crate::CHART_COMPARE_FILE)?, as_of, [days(1), days(MONTH), days(1 + H)], &left);
    let swap = read(crate::stockthink::night::OUT).map_or_else(|_| String::new(), |v| swap(&v, as_of, days(1)));
    let mut p = Plan { share, rho, sure, versus, swap, legs_sure, legs_price: legs_price(&w["estimate"]), pairs: pairs(w["top"].as_array().into_iter().flatten()), ..p };
    let mut industry = crate::paper::industries(&con).unwrap_or_default();
    p.stocks.iter_mut().for_each(|(id, s)| s.industry = industry.remove(id));
    let out = dir.join(PLAN_FILE);
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(&p)?).and_then(|()| std::fs::rename(&tmp, &out)).with_context(|| format!("寫不了 {}", out.display()))?;
    Ok(p)
}

/// 名單下一個交易日晚上要換排名（`use.on` 是決定，`on` 是最近一次的名單用了沒有）：還沒買的可以等新單子
fn swap(v: &Value, as_of: NaiveDate, day: NaiveDate) -> String {
    let (to, on) = (v["use"]["on"] == true, v["on"] == true);
    let same = v["lists"]["same_good"].as_u64().filter(|_| v["as_of"].as_str() == Some(as_of.to_string().as_str()));
    if to == on || same == Some(N as u64) {
        return String::new();
    }
    let what = if to { "成新排名（核心 AI 加上自己寫的公式）" } else { "回原本的排名（只有核心 AI）" };
    let same = same.map_or(String::new(), |k| format!("，看好的 {N} 檔和這張只有 {k} 檔一樣"));
    format!("{}晚上名單要換{what}{same}。還沒買的，可以等那天晚上的新單子再買，少換幾檔、省手續費；要先買也可以，晚上的單子會寫哪幾檔要換。", weekday(day))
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
        versus: String::new(),
        swap: String::new(),
        legs_sure: String::new(),
        past: [num(&d["tested"]["top_ret"]), num(&d["tested"]["bottom_ret"])],
        legs_price: String::new(),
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
            industry: None,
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

/// 手上已經有這檔的人，照名單怎麼做（一句話，先說動作；AI 對話用）。沒有這檔是 None
pub(crate) fn own(p: &Plan, id: &str) -> Option<String> {
    let s = p.stocks.get(id)?;
    let rank = s.rank.unwrap_or(0);
    let last = (p.ranked + 1).saturating_sub(rank);
    let day = weekday(p.day);
    Some(match at(p, id) {
        At::Good => format!("先留著：在看好名單（第 {rank} 名）。掉出前 {} 名才賣，照名單通常放一個月左右。", keep::KEEP),
        At::GoodKept => format!("先留著：進過看好名單，現在第 {rank} 名。掉出前 {} 名才賣。", keep::KEEP),
        At::Left => format!("照名單買的，{day}開盤賣：{} 離開看好名單（現在第 {rank} 名）。不是照名單買的不用管它。", s.left.map(md).unwrap_or_default()),
        At::Bad => format!("照名單是先賣掉，或至少不要再加碼：在不看好名單（倒數第 {last} 名）。"),
        At::BadKept => format!("先不要再加碼：進過不看好名單，現在倒數第 {last} 名。"),
        At::Middle => format!("不用動：不在名單上（第 {rank} 名，共 {} 檔），名單沒有叫你賣，也沒有叫你買。", p.ranked),
        At::Unranked => s.act.clone(),
    })
}

/// 上線以後還沒有答案時寫的（AI 對話用這一句知道要不要說「還在等答案」）
pub(crate) const WAITING: &str = "上線以後還沒有對過答案";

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
        (Some(0), Some(day)) => format!("{WAITING}（第一個在 {} 左右），所以現在不能說它真的會賺。", md(day)),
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
            let est = t["estimated"].as_u64().filter(|e| *e > 0).map_or(String::new(), |e| format!("，其中 {e} 檔用估計的價格算"));
            format!("{past}照名單買、已經賣掉的 {n} 檔，{w}% 賺、{}% 賠，平均一次{}（紙上交易{est}）。", 100 - w, gain(mean))
        }
        _ => {
            let when = first_sale.map_or(String::new(), |d| format!("（第一批在 {} 左右）", md(d)));
            format!("{past}照名單買的還沒有一檔到要賣的時候{when}，所以現在不能說買權證會賺。")
        }
    }
}

/// 上市權證的價格是估計的：和真的賣價差多少、有多常買得到（`warrants_top.json` 的 `estimate`）。沒有估計價的是空的
fn legs_price(e: &Value) -> String {
    let of = |k: &str| num(&e["exam"][k]).filter(|x| *x > 0.0);
    let (Some(half), Some(most)) = (of("half"), of("most")) else { return String::new() };
    let price = format!(
        "上市權證的價格是用成交均價估計的（代號 0 開頭）。用 2026 年 12 月真的賣價考過：一半差不到 {:.1}%，九成差不到 {:.1}%。",
        half * 100.0,
        most * 100.0
    );
    let buy = of("real").zip(of("next")).map(|(a, b)| {
        let (a, b) = (percent(a), percent(b));
        format!("收盤時 {a}% 買得到、{}% 買不到（沒有人在賣，或貴太多）；買不到就換細節裡的另一檔，兩檔裡有一檔買得到的是 {b}%。", 100 - a)
    });
    price + &buy.unwrap_or_default()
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

    /// 照名單買股票以前先看的一句：清單過了日子，或名單馬上要換排名（權證照日期賣，名單換了不受影響）
    pub(crate) fn first(&self, now: NaiveDateTime) -> Option<String> {
        self.late(now).or_else(|| (!self.swap.is_empty()).then(|| self.swap.clone()))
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
    if vols.is_empty() {
        return None;
    }
    let total: f64 = bought.iter().map(|b| b.1).sum();
    let weights: Vec<f64> = bought.iter().map(|b| b.1 / total).collect();
    let v = equicorr_vol(&weights, &vols, if vols.len() > 1 { p.rho? } else { 1.0 }) * TENTH;
    Some((total * (1.0 - (-v).exp()), total * (v.exp() - 1.0)))
}

/// 照單子做（前 10 名各買一份、掉出前 20 名才賣、賣掉的錢買新的），做多久才看得出好壞：2016–2026 年 534 份名單各當一次起點，
/// 已經扣掉手續費和稅（docs/preregistration/list_vs_0050.md，`stock_range_300 follow`，2026-12-27）
pub const LONG: &str = "做越久越可靠：以前照單子做一個月，100 次有 68 次賺、32 次賠；做三個月 81 次賺，半年 89 次，一年 97 次賺、3 次賠（已經扣掉手續費和稅）。只做一次看不出好壞。";

/// 同一段時間直接買 0050 放著（同一份登記）。不挑股票的人最簡單的做法，一定要拿來比
pub const FUND: &str = "和直接買 0050 放著比：2016～2026 年一年一年看，8 年是照單子賺得多、3 年是 0050 賺得多（2020、2024、2026 年）。最近三年 0050 贏很多：100 萬元照單子做變 151 萬（用 12/28 起的新排名是 178 萬），放 0050 變 285 萬。0050 有六成左右跟著台積電走，而台積電漲成 3.7 倍。";

/// 單子上選「一半放 0050」的：一開始各放一半、之後不重新分（同一份登記）
pub const HALF: &str = "一半放 0050（買了放著）、一半照單子做：以前做一個月，100 次有 66 次賺、34 次賠；做滿一年 93 次賺、7 次賠，平均賺 28%。一年一年看，11 年裡 9 年賺、2 年賠（2018 年賠 0.3%、2022 年賠 1.7%）。最近三年 100 萬元變 218 萬（用新排名是 231 萬），在照單子和放 0050 的中間。都已經扣掉手續費和稅。";
/// 放著不賣的人一定要知道的（0050 每天的收盤，含配息和分割，2008～2026 年；同一份登記）
pub const WORST: &str = "2008 年從最高掉過 52%、2022 年掉過 34%，都過了兩年多才漲回來。所以要用幾年內用不到的錢";
/// 0050 補買：差到那一半的兩成以上才叫人再買一次，不會天天補
const TOP_UP: f64 = 0.2;

/// 照單子做，10 檔裡一個月平均換 11.2 檔（2016–2026 年；同一份登記）：一檔的錢一年大約換這麼多次
const SWAPS_A_YEAR: f64 = 1.12 * 12.0;

/// 一年的手續費和稅大約是本錢的幾成：一檔放 `each` 元、券商一筆最少收 `least` 元
fn yearly_cost(each: f64, least: f64) -> f64 {
    (2.0 * (each * 0.001425).max(least) / each + 0.003) * SWAPS_A_YEAR
}

/// 一檔放的錢太少，最低手續費會吃掉優勢；差不多的時候是 None。`of`：本錢，或照名單的那一半
fn small_note(each: f64, of: &str) -> Option<String> {
    let (dear, cheap) = (yearly_cost(each, 20.0), yearly_cost(each, 1.0));
    (dear > cheap + 0.02).then(|| {
        format!(
            "每檔約 {}：券商一筆最少收 20 元的話，一年的手續費和稅大約是{of}的 {:.0}%；最少收 1 元的大約 {:.0}%。先問你的券商零股最少收多少。",
            yuan(each),
            dear * 100.0,
            cheap * 100.0
        )
    })
}

/// 大盤大跌的時候，照名單買會怎樣（2016–2026 年 522 次名單，扣掉手續費和稅；docs/preregistration/list_sizing.md）
pub const FALL: &str = "碰到大跌一樣會賠：以前全部股票一個月平均跌超過 5% 的時候（100 次裡約 15 次），照名單買 100 次有 84 次賠、16 次賺，平均賠 5.4%；全部股票平均賠 10.6%。";

/// 買的這幾檔擠在同一個產業（3 檔以上、占四成以上）：會一起漲、一起跌
fn crowded(p: &Plan, bought: &[(&str, f64)]) -> Option<String> {
    let mut n: BTreeMap<&str, usize> = BTreeMap::new();
    bought.iter().filter_map(|b| p.stocks.get(b.0)?.industry.as_deref()).for_each(|i| *n.entry(i).or_default() += 1);
    let (name, k) = n.into_iter().max_by_key(|x| x.1).filter(|x| x.1 >= 3 && x.1 * 5 >= bought.len() * 2)?;
    Some(if k == bought.len() { format!("{k} 檔都是{name}，常常一起漲、一起跌。") } else { format!("其中 {k} 檔是{name}，常常一起漲、一起跌。") })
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
    t.late = if a.way == Way::Stock { p.first(now) } else { p.late(now) };
    if a.way == Way::Stock && t.late.as_ref() == Some(&p.swap) && t.buy.first().is_some_and(|b| b.id == ETF) {
        t.late = Some(format!("{}0050 和名單沒有關係，可以先買。", p.swap));
    }
    (t.sure, t.past) = if a.way == Way::Stock { (p.sure.clone(), vec![if a.fund { HALF } else { LONG }, FUND, FALL]) } else { (legs_and_stocks(p), Vec::new()) };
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
        late: if matches!(at(p, id), At::Good | At::GoodKept) { p.first(now) } else { p.late(now) },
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
    "權證沒有以前的報價可以檢驗，這些是用股票過去的漲跌幅度算出來的，上市權證（代號 0 開頭）的價格是估計的，只當參考。",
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
    v.extend(t.odds.iter().chain(&t.risk).cloned().chain(t.fee.iter().map(|f| format!("手續費：{f}"))));
    v.push(t.next.clone());
    if !t.avoid.is_empty() {
        v.push(format!("先不要買：{}。", t.avoid.join("、")));
    }
    v.extend(t.notes.iter().chain(&t.how).map(|n| format!("- {n}")));
    v.push(t.sure.clone());
    v.extend(t.past.iter().map(ToString::to_string));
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
        fee: None,
        next: String::new(),
        avoid: Vec::new(),
        notes: Vec::new(),
        how: Vec::new(),
        sure: String::new(),
        past: Vec::new(),
        after: format!("都做完了。下一張單子 {} {READY}以後出來。", md(p.day)),
        cant: 0,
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

/// 照單子買的 0050：留著。`fund`：現在還選著「一半放 0050」沒有；`known`：知不知道花了多少（打勾記下來的才知道）
fn fund_kept(p: &Plan, fund: bool, known: bool) -> Act {
    let s = p.stocks.get(ETF);
    let (what, why) = match (fund, known) {
        (true, true) => ("留著", "一半放 0050 的那一份：買了放著，不用換"),
        (true, false) => ("留著", "手上已經有 0050：當成這一半買好了，不再叫你買；放著不用換"),
        (false, _) => ("不用動", "現在沒有選「一半放 0050」：這筆錢沒有照名單買，要不要賣由你決定"),
    };
    Act { id: ETF.into(), name: s.map(|s| s.name.clone()).unwrap_or_default(), what: what.into(), why: why.into(), more: s.map(|s| fund_rows(p, s, Bought::Own)).unwrap_or_default(), ..Act::default() }
}

/// 單子上買 0050 的那一行；`more` 是以前買過、這次補買
fn fund_line(p: &Plan, n: u64, cost: f64, more: bool) -> Act {
    let s = &p.stocks[ETF];
    Act {
        id: ETF.into(),
        name: s.name.clone(),
        what: format!("{} {}", if more { "再買" } else { "買" }, shares(n)),
        money: format!("約 {}", yuan(cost)),
        cost: Some(cost),
        why: "一半放 0050：買了放著，不用換".into(),
        more: fund_rows(p, s, Bought::Shares(n)),
        ..Act::default()
    }
}

fn fund_rows(p: &Plan, s: &Stock, bought: Bought) -> Vec<Row> {
    let mut v = stock_rows(p, s, bought);
    for r in &mut v {
        r.1 = r.1.replace(NO_CHANCE, "跟著大盤，會漲還是會跌看不出來");
    }
    v.push(("什麼時候賣".into(), "不用賣，一直放著。領到的配息可以再買回去（以前的成績是這樣算的）".into()));
    v.push(("最慘會怎樣".into(), WORST.into()));
    v
}

/// 一半放 0050：今天要買幾股、約多少錢；不用買是 None。`spent` 是名單那一半（手上的加今天要買的）和 0050 各花了多少，
/// `ours` 是手上有沒有照單子買的 0050，`names` 是手上有沒有照名單買的股票
fn fund_buy(p: &Plan, money: f64, share: f64, spent: [f64; 2], ours: bool, names: bool) -> Option<(u64, f64)> {
    let price = p.stocks.get(ETF)?.price.filter(|v| *v > 0.0)?;
    let [list, have] = spent;
    // 手上有、又不知道花了多少（自己填的代號）：當成已經買好了
    if ours && have <= 0.0 {
        return None;
    }
    // 差多少才到一半；名單用掉比較多的話，只買得起剩下的
    let half = money / 2.0;
    let gap = (half * share - have).min(money * share - list - have);
    // 只差一點就不買（只先放一點點的日子，第一次還是買得到）
    if (ours || names) && gap < half * TOP_UP.min(share) {
        return None;
    }
    let n = whole((gap.max(0.0) / price) as u64);
    (n > 0).then_some((n, n as f64 * price))
}

fn stocks(p: &Plan, a: &Ask) -> Todo {
    let mut t = blank(p);
    let (mut held, listed) = (clean(&a.held), clean(&a.listed));
    held.extend(listed.iter().cloned());
    let want = if a.count == 0 { N } else { a.count.min(N) };
    t.sample = (a.money <= 0.0 && held.is_empty()).then_some(SAMPLE[0]);
    let money = t.sample.unwrap_or(a.money.max(0.0));
    // 照單子買的 0050：不算在名單的 10 檔裡，也不會被叫賣掉
    let ours = held.contains(ETF) && (a.fund || listed.contains(ETF));
    let paid = |id: &str| a.paid.get(id).copied().filter(|v| *v > 0.0);
    let have = paid(ETF).filter(|_| ours).unwrap_or(0.0);
    let share = if a.all { 1.0 } else { p.share.unwrap_or(1.0).min(1.0) };
    // 手上照名單買的有幾檔、花了多少；不知道花多少的（自己填的），照單子分給一檔的錢估
    let (mut staying, mut names) = (0, 0.0);
    for id in &held {
        if ours && id == ETF {
            t.keep.push(fund_kept(p, a.fund, have > 0.0));
            continue;
        }
        let (what, why) = hold(p, id, listed.contains(id));
        let s = p.stocks.get(id);
        let line = Act { id: id.clone(), name: s.map(|s| s.name.clone()).unwrap_or_default(), what: what.into(), why, more: s.map(|s| stock_rows(p, s, Bought::Own)).unwrap_or_default(), ..Act::default() };
        if what == "留著" {
            staying += 1;
            names += paid(id).unwrap_or(money * share / want as f64);
        }
        if what == "賣掉" { t.sell.push(line) } else { t.keep.push(line) }
    }
    t.keep.sort_by_key(|k| (k.what != "留著", p.stocks.get(&k.id).and_then(|s| s.rank).unwrap_or(usize::MAX)));

    // 手上一直是 `want` 檔：缺幾檔補幾檔，照名次往下找還沒有的
    let open = want.saturating_sub(staying);
    let new: Vec<(&String, &Stock, f64)> = p.up.iter().filter(|id| !held.contains(*id)).filter_map(|id| Some((id, &p.stocks[id], p.stocks[id].price?))).collect();
    let mut bought: Vec<(&str, f64)> = Vec::new();
    let line = |id: &str, s: &Stock, what: String, money: String, n: Option<u64>| Act {
        id: id.into(),
        name: s.name.clone(),
        what,
        money,
        more: stock_rows(p, s, n.map_or(Bought::No, Bought::Shares)),
        ..Act::default()
    };
    // 照名單的錢：全部，或一半；沒有選「一半放 0050」、手上卻有照單子買的 0050，那筆錢已經花掉了
    let list = if a.fund { money / 2.0 } else { (money - have).max(0.0) };
    if money > 0.0 && open > 0 {
        let units: Vec<f64> = new.iter().map(|x| x.2).collect();
        let picked = split(list * share * open as f64 / want as f64, &units, open);
        for &(i, n) in &picked {
            let ((id, s, price), n) = (new[i], whole(n));
            let cost = price * n as f64;
            bought.push((id, cost));
            t.buy.push(Act { cost: Some(cost), ..line(id, s, format!("買 {}", shares(n)), format!("約 {}", yuan(cost)), Some(n)) });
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

    let picks = bought.len();
    let on_list: f64 = bought.iter().map(|b| b.1).sum();
    // 0050 那一半今天沒有買的原因：寫在看得到的地方，不然勾了選項單子卻沒有變
    let mut wait = None;
    if a.fund {
        match fund_buy(p, money, share, [names + on_list, have], ours, names > 0.0) {
            Some((n, cost)) => {
                bought.push((ETF, cost));
                t.buy.insert(0, fund_line(p, n, cost, ours));
            }
            None if money <= 0.0 && !ours => wait = Some("沒有填金額，算不出 0050 要買幾股：在上面填一下。".to_string()),
            None if !p.stocks.get(ETF).is_some_and(|s| s.price.is_some()) => wait = Some("今天沒有 0050 的價格，那一半等明天的單子。".into()),
            None if !ours && names > 0.0 => {
                wait = Some(format!("0050 那一半還沒有錢買：手上照名單買的大約用掉 {}了。等單子叫你賣掉幾檔、錢空出來，就會叫你買。", yuan(names)));
            }
            None => {}
        }
    }

    let fund = bought.len() > picks;
    let total: f64 = bought.iter().map(|b| b.1).sum();
    let day = weekday(p.day);
    let rest = money - total;
    let more = if ours { "再買" } else { "買" };
    let sum = if t.buy.len() == 1 { "約" } else { "一共約" };
    let buying = match (fund, t.buy.len() - usize::from(fund)) {
        (false, b) => format!("買 {b} 檔"),
        (true, 0) => format!("{more} 0050"),
        (true, b) if ours => format!("{more} 0050、買 {b} 檔股票"),
        (true, b) => format!("{more} 0050 和 {b} 檔股票"),
    };
    t.head = match (t.sell.len(), t.buy.len()) {
        (0, 0) if held.is_empty() => format!("{day}沒有要買的。"),
        (0, 0) => "今天不用動：手上的都留著。".into(),
        (0, _) => {
            let left = if held.is_empty() && rest >= 1000.0 { format!("；其他 {}先留著", yuan(rest)) } else { String::new() };
            format!("{day}開盤{buying}，{sum} {}{left}。", yuan(total))
        }
        (s, 0) => format!("{day}開盤賣 {s} 檔，其他不用動。"),
        (s, _) => format!("{day}開盤賣 {s} 檔、{buying}，其他不用動。"),
    };
    if !bought.is_empty() {
        let these = match picks {
            0 => String::new(),
            1 => "這檔".to_string(),
            n => format!("這 {n} 檔"),
        };
        // 0050 沒有範圍可以算的那天，只說名單的
        let seen = if fund && p.stocks[ETF].high.is_some() { bought.len() } else { picks };
        let who = match (picks, seen > picks) {
            (0, _) => "0050 ".to_string(),
            (_, true) => format!("0050 和{these}"),
            _ => these.clone(),
        };
        let up = odds(p, bought[..picks].iter().map(|b| b.0)).map(|o| format!("{these}{}是看好的：一個月後 {o}。", if picks > 1 { "都" } else { "" }));
        let flat = fund.then(|| "0050 跟著大盤，會漲還是會跌看不出來。".to_string());
        t.odds = (up.is_some() || flat.is_some()).then(|| up.into_iter().chain(flat).collect());
        t.risk = together(p, &bought[..seen]).map(|(lose, win)| format!("{who}放一個月，10 次約 8 次會在賠 {}到賺 {}之間（估計）；運氣差的時候會賠更多。", yuan(lose), yuan(win)));
        if let (Some(risk), Some(same)) = (t.risk.as_mut(), crowded(p, &bought[..picks])) {
            risk.push_str(&same);
            t.notes.push("為什麼同一個產業買這麼多檔：照名次挑的。以前試過同一個產業最多買 2、3、4 檔，賺賠都差不多，所以不限制。".into());
        }
        if share < 0.995 {
            t.notes.push(format!("為什麼不全部買：{}想全部買就選「全部拿去買」。", share_note(share)));
        }
        if picks > 0 && staying + picks < N {
            t.notes.push(format!("檢驗過的做法是 {N} 檔平均分；檔數越少，運氣的成分越大。"));
        }
        t.fee = (picks > 0).then(|| small_note(on_list / picks as f64, if a.fund { "照名單那一半" } else { "本錢" })).flatten();
    }
    t.next = format!("每個交易日看一次就好：寫「賣掉」才賣，沒寫就不用動。一檔大約放一個月（到 {} 左右），掉出前 {} 名就會寫「賣掉」。", md(p.month), keep::KEEP);
    if a.fund {
        t.next.push_str("0050 買了就放著，不用換。");
        if share < 0.995 {
            t.next.push_str("大盤比較平靜、可以多放的時候，單子會叫你再買，補到一半。");
        }
    }
    if let Some(w) = wait {
        t.next.insert_str(0, &w);
    }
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
    let (side, kind) = if call { ("看好", "認購") } else { ("不看好", "認售") };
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
            (0..last.0).filter(|i| !picked.iter().any(|x| x.0 == *i)).map(|i| format!("{}（1 張{} {}）", called(p, &can[i].0), can[i].2.about(), yuan(units[i]))).collect();
        if !dear.is_empty() {
            t.notes.push(format!("分到的錢買不到 1 張，先跳過：{}。", dear.join("、")));
        }
    }
    // 使用者說買不到的：那一份錢改買下一順位，沒得換就給清單上的下一檔股票。別檔的張數不變（可能已經買了）
    let cant = clean(&a.cant);
    t.cant = can.iter().flat_map(|x| std::iter::once(x.2).chain(x.2.next.as_deref())).filter(|l| cant.contains(&l.code)).count();
    let each = money / picked.len().max(1) as f64;
    let buy = |i: usize| {
        let l = std::iter::once(can[i].2).chain(can[i].2.next.as_deref()).find(|l| !cant.contains(&l.code))?;
        Some((i, l, (each / (l.ask * 1000.0)) as u64)).filter(|x| x.2 > 0)
    };
    let mut buys: Vec<(usize, &Leg, u64)> = picked.iter().filter_map(|x| buy(x.0)).collect();
    let more = (0..can.len()).filter(|i| !picked.iter().any(|x| x.0 == *i)).filter_map(buy);
    buys.extend(more.take(picked.len() - buys.len()).collect::<Vec<_>>());
    buys.sort_by_key(|x| x.0);
    let gone: Vec<String> = picked.iter().filter(|x| buy(x.0).is_none()).map(|x| called(p, &can[x.0].0)).collect();
    if !gone.is_empty() {
        t.notes.push(format!("你說買不到、也沒有別檔可以換的，先跳過：{}。", gone.join("、")));
    }
    for &(i, l, n) in &buys {
        let (id, s, first) = &can[i];
        let mut more: Vec<Row> = leg_rows(p, l, s.price).into_iter().filter(|(k, _)| k != WHICH && k != NEED).collect();
        let swapped = l.code != first.code;
        if swapped || l.next.as_ref().is_some_and(|n| cant.contains(&n.code)) {
            more.iter_mut().filter(|r| r.0 == ELSE).for_each(|r| r.1 = "先不買這檔股票".into());
        }
        if swapped {
            more.insert(0, ("換過了".into(), format!("原本是 {} {}，你說買不到", first.code, first.name)));
        }
        t.buy.push(Act {
            id: id.clone(),
            name: s.name.clone(),
            leg: Some(Own { code: l.code.clone(), name: l.name.clone(), by: p.weeks }),
            what: format!("買 {} 張", commas(n as f64)),
            money: format!("{} {}", if l.est { "估計約" } else { "約" }, yuan(l.ask * 1000.0 * n as f64)),
            why: need(l, s.price, p.weeks),
            more,
            ..Act::default()
        });
    }
    let total: f64 = buys.iter().map(|&(_, l, n)| l.ask * 1000.0 * n as f64).sum();
    let least = (0..units.len()).min_by(|a, b| units[*a].total_cmp(&units[*b]));
    t.head = match (t.buy.len(), least) {
        (0, _) if busy => "今天不用再買權證，手上的還沒到要賣的時候。".into(),
        (0, _) if !picked.is_empty() => format!("你說買不到的都跳過了，今天沒有別的{kind}權證可以買。"),
        (0, Some(i)) => format!("這筆錢連 1 張都買不到：最便宜的 1 張要{} {}。", can[i].2.about(), yuan(units[i])),
        (0, None) => format!("今天沒有合用的{kind}權證，不用買。"),
        (n, _) if only_reference => {
            format!("{side}的 {} 檔今天都買不到合用的{kind}權證。下面 {n} 檔名次也在後面、買得到（一共約 {}），但是這樣換沒有檢驗過，只當參考。", list.len(), yuan(total))
        }
        (n, _) => format!("{}買 {n} 檔權證，一共約 {}。", weekday(p.day), yuan(total)),
    };
    if !p.legs_price.is_empty() && buys.iter().any(|x| x.1.est) {
        t.notes.push(p.legs_price.clone());
    }
    if !t.buy.is_empty() {
        let more = if call { "漲" } else { "跌" };
        t.odds = odds(p, buys.iter().map(|x| can[x.0].0.as_str())).map(|o| format!("股票本身一個月後 {o}；權證要{more}得夠多才賺。"));
        let price = worth(p, call, buys.iter().map(|x| x.1), !only_reference);
        t.risk = Some(format!("最多就是賠光這 {}，只拿賠光也沒關係的錢來買。{price}", yuan(total)));
    }
    t.next = format!("{} 左右就賣掉，賺賠都賣：權證放越久越不值錢，不要放到最後一天。", md(p.weeks));
    t.how = [
        "第一次買權證，要先在券商簽「風險預告書」。",
        "打開券商的 App，選「買進」，輸入權證的代號（不是股票的代號）和張數，價格填 App 上現在的賣價，不是這裡寫的。",
        "App 上沒有賣價，或比「細節」寫的上限貴：不要追，照細節裡「買不到的話」那一行換一檔。",
        "買到以後在這裡打勾，時間到了網頁會提醒你賣。",
    ]
    .map(str::to_string)
    .to_vec();
    t
}

// ---------------------------------------------------------------- 句子

/// 買權證平均起來划不划算：股票平均要漲（跌）多少才打平，名單以前有沒有漲（跌）到那麼多。`listed`：這幾檔就是名單上的。
/// 權證賺賠 ≈ 只看價格的賺賠 ＋ 槓桿 × 股票漲跌（和一筆一筆模擬的差 0.2 個百分點以內；docs/preregistration/warrant_pick.md）。
/// 沒有賺賠或槓桿是空的
pub fn worth<'a>(p: &Plan, call: bool, legs: impl Iterator<Item = &'a Leg>, listed: bool) -> String {
    let v: Vec<(f64, f64)> = legs.filter_map(|l| Some((l.mean?, l.lever.filter(|x| *x > 0.0)?))).collect();
    if v.is_empty() {
        return String::new();
    }
    let avg = |f: &dyn Fn(&(f64, f64)) -> f64| v.iter().map(f).sum::<f64>() / v.len() as f64;
    let (mean, lever) = (avg(&|x| x.0), avg(&|x| x.1));
    let (way, side) = if call { ("漲", "看好") } else { ("跌", "不看好") };
    let head = format!("只看價格，平均一次{}", gain(mean));
    if mean >= 0.0 {
        return head + "。";
    }
    let head = format!("{head}；股票平均要{way} {:.1}% 才打平", -mean / lever * 100.0);
    // 名單放一個月（20 個交易日）的平均，換成放三個星期的
    let Some(moved) = p.past[usize::from(!call)].map(|r| r * H as f64 / 20.0 * if call { 1.0 } else { -1.0 }) else { return head + "。" };
    let past = if moved > 0.0 { format!("平均{}{way} {:.1}%", if call { "" } else { "只" }, moved * 100.0) } else { format!("平均沒有{way}") };
    if !listed {
        return format!("{head}，連{side}的名單以前放同樣久，{past}。");
    }
    let got = mean + lever * moved;
    let end = match got {
        x if x.abs() < 0.005 => "就算和以前一樣準，也大約只是打平".to_string(),
        x if x > 0.0 => format!("和以前一樣準的話，平均賺 {:.1}%", x * 100.0),
        x => format!("就算和以前一樣準，平均還是賠 {:.1}%", -x * 100.0),
    };
    format!("{head}，{side}的名單以前放同樣久{past}：{end}（推算的，還沒有真的成績）。")
}

/// 看好名單上買得到的認購，平均起來划不划算（AI 對話「買股票還是買權證」用）
pub fn calls_worth(p: &Plan) -> String {
    worth(p, true, p.up.iter().filter_map(|id| p.stocks.get(id)?.call.as_ref()), true)
}

/// 「61% 會漲、39% 會跌」
pub fn chance(s: &Stock) -> String {
    s.up.map_or(NO_CHANCE.into(), |u| format!("{u}% 會漲、{}% 會跌", 100 - u))
}
const NO_CHANCE: &str = "漲跌的機會沒有算出來";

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
    format!(
        "大盤現在震得比平常大，股票先放 {}%，賺賠都會小一點。以前（2016–2026 年）照這樣做，平均一個月少賺 0.3%，最慘的時候也只少賠一點點（從高點最多掉 27.5%，全部買掉 28.2%）；",
        percent(share)
    )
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
    /// 046512 愛普國票66購03，1 張約 1,130 元（真的賣價不寫「約」）
    pub fn short(&self) -> String {
        format!("{} {}，1 張{} {}", self.code, self.name, self.about(), yuan(self.ask * 1000.0))
    }

    /// 估計的價格前面寫「約」
    fn about(&self) -> &'static str {
        if self.est { "約" } else { "" }
    }

    /// 下單前要看什麼：這裡的價格不是下單時的價格。真的賣價貴太多的話（估得不準、或開盤跳很多），寫的賺賠機會就不對了
    fn look(&self, as_of: NaiveDate) -> String {
        let here = if self.est { "這裡寫的是估計的".into() } else { format!("這裡寫的是 {} 收盤的", md(as_of)) };
        let side = if self.call { "高" } else { "低" };
        let more = self.lever.map(|v| self.ask * v / 100.0).filter(|m| *m >= 0.005);
        let more = more.map_or(String::new(), |m| format!("；股價比 {} 收盤每{side} 1%，可以多付 {m:.2} 元", md(as_of)));
        format!("看 App 上真的賣價，{here}：{} 元以下才買{more}。買價和賣價都要有，兩個差不到 5%", price_text(self.most()))
    }

    /// 買不到的話怎麼辦
    pub fn other(&self) -> String {
        self.next.as_ref().map_or("今天沒有第二檔合用的，先不買這檔股票".into(), |n| {
            format!("改買 {} {}，{} 元以下才買（1 張{} {}）", n.code, n.name, price_text(n.most()), n.about(), yuan(n.ask * 1000.0))
        })
    }

    /// 最多出到多少：比寫的賣價貴一成以內，照跳動單位
    fn most(&self) -> f64 {
        let most = self.ask * (1.0 + DEAR);
        (most / tick(most) + 1e-9).floor() * tick(most)
    }
}

/// 一檔權證：一行一件事（頁面、AI 對話共用）
pub fn leg_rows(p: &Plan, l: &Leg, spot: Option<f64>) -> Vec<Row> {
    let (kind, way) = if l.call { ("認購", "漲") } else { ("認售", "跌") };
    let lot = l.ask * 1000.0;
    let mut rows: Vec<Row> = vec![
        (WHICH.into(), format!("{} {}（{kind}：股價{way}才會賺）", l.code, l.name)),
        ("多少錢".into(), format!("{0}{1} 元，1 張{2} {3}（手續費另外算）", if l.est { "估計約 " } else { "" }, l.ask, l.about(), yuan(lot))),
        ("下單前".into(), l.look(p.as_of)),
        ("什麼時候賣".into(), format!("放三個星期，{} 左右就賣；最後一天是 {}，不要放到那天", md(p.weeks), l.last_day.format("%Y/%-m/%-d"))),
        (NEED.into(), need(l, spot, p.weeks)),
    ];
    rows.insert(3, (ELSE.into(), l.other()));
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
        let mut p = Plan { share: Some(0.4), rho: Some(0.5), sure, ..p };
        for (id, i) in [("A1", "半導體業"), ("A2", "半導體業"), ("A3", "半導體業"), ("K1", "金融保險")] {
            p.stocks.get_mut(id).unwrap().industry = Some(i.into());
        }
        p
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
    fn small_money_is_told_about_the_lowest_fee() {
        // 1.5 萬元一檔：0.1425% 已經超過 20 元，兩種券商一樣，一年約 7.9%
        assert!((yearly_cost(15_000.0, 20.0) - 0.0786).abs() < 1e-3 && (yearly_cost(15_000.0, 1.0) - yearly_cost(15_000.0, 20.0)).abs() < 1e-12);
        assert_eq!(small_note(15_000.0, "本錢"), None);
        assert_eq!(small_note(12_000.0, "本錢"), None, "差不到 2 個百分點的不說");
        let t = small_note(4_000.0, "本錢").unwrap();
        assert!(t.starts_with("每檔約 4,000 元：") && t.contains("大約是本錢的 17%；最少收 1 元的大約 8%"), "{t}");
        let p = sample();
        let t = todo(&p, &Ask { money: 30_000.0, ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert!(t.fee.as_ref().is_some_and(|f| f.starts_with("每檔約 3,")), "{:?}", t.fee);
        assert!(report(&t).iter().any(|l| l.starts_with("手續費：每檔約")));
        assert_eq!(todo(&p, &Ask { money: 200_000.0, ..Ask::default() }, at_time("2027-03-06 10:00")).fee, None);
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
        // 都是同一個產業的說出來，並且說為什麼不限制
        assert!(t.risk.as_ref().unwrap().ends_with("會賠更多。3 檔都是半導體業，常常一起漲、一起跌。"), "{:?}", t.risk);
        assert!(t.notes[0].starts_with("為什麼同一個產業買這麼多檔") && t.notes[1].contains("股票先放 40%"), "{:?}", t.notes);
        assert!(t.past.len() == 3 && t.past[0].contains("一年 97 次賺、3 次賠") && t.past[1].contains("8 年是照單子賺得多、3 年是 0050 賺得多") && t.past[2].contains("84 次賠、16 次賺"));
        assert!(t.sure.contains("62% 會漲、38% 會跌，平均賺 2.4%") && t.sure.contains("平均賠 0.7%") && t.sure.contains("第一個在 4/1 左右"), "{}", t.sure);
        // 全部拿去買、只買 2 檔
        let t = todo(&p, &Ask { money: 100_000.0, count: 2, all: true, ..Ask::default() }, at_time("2027-03-06 10:00"));
        assert_eq!(ids(&t.buy), [("A1", "買 500 股"), ("A2", "買 250 股")]);
        assert!(!t.risk.as_ref().unwrap().contains("常常一起漲"), "只有 2 檔不說擠在一起");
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
        // 只看價格賠 4%；名單以前一個月漲 2.4% → 三個星期 1.8%，槓桿 3.7 倍 → 一樣準的話會賺
        let risk = t.risk.as_ref().unwrap();
        assert!(risk.starts_with("最多就是賠光這 4,080 元，只拿賠光也沒關係的錢來買。只看價格，平均一次賠 4.0%；股票平均要漲 1.1% 才打平"), "{risk}");
        assert!(risk.contains("看好的名單以前放同樣久平均漲 1.8%：和以前一樣準的話，平均賺 2."), "{risk}");
        assert!(risk.ends_with(&calls_worth(&p)) && !calls_worth(&p).is_empty());
        // 名單以前沒有往那邊走、或看不到以前的成績
        let leg = Leg { lever: Some(2.0), mean: Some(-0.05), ..p.stocks["A1"].call.clone().unwrap() };
        let of = |past: [Option<f64>; 2], call: bool| worth(&Plan { past, ..p.clone() }, call, [&leg].into_iter(), true);
        assert!(of([Some(0.033), None], true).contains("也大約只是打平"), "{}", of([Some(0.033), None], true));
        assert!(of([None, Some(-0.007)], false).contains("平均只跌 0.5%：就算和以前一樣準，平均還是賠 4.0%"), "{}", of([None, Some(-0.007)], false));
        assert!(of([None, Some(0.01)], false).contains("平均沒有跌") && of([None, None], true).ends_with("才打平。"));
        // 不看好名單買不到認售：換成參考的，並且說清楚
        let t = todo(&p, &Ask { money: 5_000.0, way: Way::Put, ..Ask::default() }, now);
        assert!(t.head.contains("都買不到合用的認售權證") && t.head.contains("沒有檢驗過"), "{}", t.head);
        assert!(t.buy[0].why.contains("元以下才賺（比現在低 "), "{}", t.buy[0].why);
        assert!(t.risk.as_ref().unwrap().ends_with("才打平，連不看好的名單以前放同樣久，平均只跌 0.5%。"), "{:?}", t.risk);
        // 手上的：還沒到期就留著、不再買；到了就賣，看股票的時候也會提醒
        let own = |by: &str| Own { code: "C1".into(), name: "C1權證".into(), by: d(by) };
        let t = todo(&p, &Ask { money: 5_000.0, way: Way::Call, legs: vec![own("2027-03-20")], ..Ask::default() }, now);
        assert_eq!((t.buy.len(), t.keep[0].why.as_str()), (0, "3/20 左右賣"));
        let t = todo(&p, &Ask { money: 1_000.0, legs: vec![own("2027-03-08")], ..Ask::default() }, now);
        assert_eq!(t.sell[0].line(), "賣掉 C1 C1權證");
        assert!(t.head.starts_with("3/8（一）先賣 1 檔到期的權證。"), "{}", t.head);
    }

    #[test]
    fn estimated_prices_say_so_everywhere() {
        let now = at_time("2027-03-06 10:00");
        let mut p = sample();
        p.legs_price = legs_price(&json!({"exam": {"half": 0.0091, "most": 0.0332}}));
        let ask = Ask { money: 5_000.0, way: Way::Call, ..Ask::default() };
        assert!(!todo(&p, &ask, now).notes.contains(&p.legs_price), "真的賣價不用說是估計的");
        let leg = p.stocks.get_mut("A1").unwrap().call.as_mut().unwrap();
        leg.est = true;
        let n = leg.lever.unwrap();
        assert!((3.0..9.0).contains(&n), "{n}");
        let t = todo(&p, &ask, now);
        assert_eq!(t.buy[0].money, "估計約 4,080 元");
        assert!(t.notes.iter().any(|x| x.contains("一半差不到 0.9%，九成差不到 3.3%")), "{:?}", t.notes);
        let v = view(&p, "A1", now).unwrap().call;
        assert_eq!(v[1].1, "估計約 1.02 元，1 張約 1,020 元（手續費另外算）");
        assert!(v[2].1.contains("這裡寫的是估計的：1.12 元以下才買；") && v[2].1.contains(&format!("每高 1%，可以多付 {:.2} 元", 1.02 * n / 100.0)), "{}", v[2].1);
        assert_eq!(board(&p, now).up[0].leg.as_deref(), Some("C1 C1權證，1 張約 1,020 元"));
        // 認售反過來
        let put = &view(&p, "M2", now).unwrap().put[2].1;
        assert!(put.contains("收盤每低 1%，可以多付"), "{put}");
        let v = legs_price(&json!({"exam": {"half": 0.01, "most": 0.04, "real": 0.812, "next": 0.888}}));
        assert!(v.ends_with("九成差不到 4.0%。收盤時 81% 買得到、19% 買不到（沒有人在賣，或貴太多）；買不到就換細節裡的另一檔，兩檔裡有一檔買得到的是 89%。"), "{v}");
        // 還沒有估計價的檔案（12/24 以前的）
        assert_eq!((legs_price(&json!({})), legs_price(&Value::Null)), (String::new(), String::new()));
    }

    #[test]
    fn the_second_choice_is_the_next_one_on_the_same_side() {
        let leg = |code: &str| json!({"code": code, "name": format!("{code}權證"), "strike": 110.0, "last_day": "2027-09-01", "bid": 1.0, "ask": 1.02, "iv_ask": 0.6, "p_win": 0.3, "mean": -0.05});
        let w = json!({"top": [{"stock_id": "A1", "side": "看多", "leg": leg("C1"), "p_win": 0.36, "mean": -0.04}],
            "each": {"A1": {"calls": [leg("C1"), leg("C2"), leg("C3")], "puts": [leg("P1")]}, "A2": {"calls": [leg("D1"), leg("D2")], "puts": []}}});
        let of = |id: &str, call: bool| leg_of(&w, id, call, Some(100.0), d("2027-03-05"));
        let a = of("A1", true).unwrap();
        let next = a.next.as_ref().unwrap();
        assert_eq!((a.code.as_str(), a.win, next.code.as_str(), next.win), ("C1", Some(36), "C2", Some(30)));
        assert!(next.next.is_none() && next.even.is_some() && next.lever.is_some());
        assert!(of("A1", false).unwrap().next.is_none(), "只有一檔合用的");
        // 不在名單上的：每檔可行機率最高的兩檔
        let b = of("A2", true).unwrap();
        assert_eq!((b.code.as_str(), b.next.unwrap().code.as_str()), ("D1", "D2"));
        assert!(of("A2", false).is_none());
    }

    #[test]
    fn what_cannot_be_bought_is_swapped_and_the_rest_stay() {
        let now = at_time("2027-03-06 10:00");
        let mut p = sample();
        let c1 = p.stocks["A1"].call.clone().unwrap();
        let leg = |code: &str, ask: f64| Leg { code: code.into(), name: format!("{code}權證"), ask, ..c1.clone() };
        let put = |p: &mut Plan, id: &str, l: Leg| p.stocks.get_mut(id).unwrap().call = Some(l);
        put(&mut p, "A1", Leg { next: Some(Box::new(leg("C9", 0.8))), ..leg("C1", 1.02) });
        put(&mut p, "A2", leg("D1", 1.5));
        put(&mut p, "A3", leg("E1", 1.0));
        let of = |count: usize, cant: &[&str]| {
            let t = todo(&p, &Ask { money: 9_000.0, way: Way::Call, count, cant: cant.iter().map(|c| c.to_string()).collect(), ..Ask::default() }, now);
            let buy: Vec<(String, String)> = t.buy.iter().map(|b| (b.leg.as_ref().unwrap().code.clone(), b.what.clone())).collect();
            (buy, t)
        };
        let list = |x: &[(&str, u32)]| -> Vec<(String, String)> { x.iter().map(|(c, n)| (c.to_string(), format!("買 {n} 張"))).collect() };
        let (buy, t) = of(3, &[]);
        assert_eq!((buy, t.cant), (list(&[("C1", 2), ("D1", 2), ("E1", 3)]), 0));
        let row = |t: &Todo, i: usize, k: &str| t.buy[i].more.iter().find(|r| r.0 == k).map(|r| r.1.clone());
        assert_eq!(row(&t, 0, "買不到的話").as_deref(), Some("改買 C9 C9權證，0.88 元以下才買（1 張 800 元）"));
        assert_eq!(row(&t, 1, "買不到的話").as_deref(), Some("今天沒有第二檔合用的，先不買這檔股票"));
        // 換成下一順位：同一份錢，別檔的張數不變；打勾記的是新的那一檔
        let (buy, t) = of(3, &["c1"]);
        assert_eq!((buy, t.cant), (list(&[("C9", 3), ("D1", 2), ("E1", 3)]), 1));
        assert_eq!((t.buy[0].money.as_str(), row(&t, 0, "換過了").as_deref()), ("約 2,400 元", Some("原本是 C1 C1權證，你說買不到")));
        assert_eq!(row(&t, 0, "買不到的話").as_deref(), Some("先不買這檔股票"));
        assert_eq!(t.head, "3/8（一）買 3 檔權證，一共約 8,400 元。");
        // 沒有下一順位：先跳過；清單上還有別檔股票就換那一檔
        let (buy, t) = of(3, &["D1"]);
        assert_eq!(buy, list(&[("C1", 2), ("E1", 3)]));
        assert!(t.notes.iter().any(|n| n == "你說買不到、也沒有別檔可以換的，先跳過：A2 A2公司。"), "{:?}", t.notes);
        assert_eq!(of(2, &["D1"]).0, list(&[("C1", 4), ("E1", 4)]));
        // 說過買不到的下一順位不再提
        assert_eq!(row(&of(3, &["C9"]).1, 0, "買不到的話").as_deref(), Some("先不買這檔股票"));
        let (buy, t) = of(3, &["C1", "C9", "D1", "E1"]);
        assert!(buy.is_empty() && t.head.starts_with("你說買不到的都跳過了") && t.cant == 4, "{}", t.head);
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
    fn half_of_the_money_can_go_into_the_fund() {
        let mut p = sample();
        (p.stocks.get_mut("0050").unwrap().low, p.stocks.get_mut("0050").unwrap().high) = (Some(150.0), Some(216.0));
        let now = at_time("2027-03-06 10:00");
        let of = |p: &Plan, a: Ask| todo(p, &Ask { money: 100_000.0, ..a }, now);
        let buys = |t: &Todo| t.buy.iter().map(|b| (b.id.clone(), b.what.clone())).collect::<Vec<_>>();
        let list = |v: &[(&str, &str)]| v.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect::<Vec<_>>();
        // 先放四成：2 萬買 0050（180 元），2 萬照名單平均分（100、200、3,000 元）
        let t = of(&p, Ask { fund: true, ..Ask::default() });
        assert_eq!(buys(&t), list(&[("0050", "買 111 股"), ("A1", "買 66 股"), ("A2", "買 33 股"), ("A3", "買 2 股")]));
        assert_eq!(t.head, "3/8（一）開盤買 0050 和 3 檔股票，一共約 3.9 萬元；其他 6.1 萬元先留著。");
        assert_eq!((t.buy[0].cost, t.buy[1].cost), (Some(19_980.0), Some(6_600.0)));
        assert!(t.odds.as_ref().unwrap().starts_with("這 3 檔都是看好的") && t.odds.as_ref().unwrap().ends_with("0050 跟著大盤，會漲還是會跌看不出來。"), "{:?}", t.odds);
        assert!(t.risk.as_ref().unwrap().starts_with("0050 和這 3 檔放一個月，10 次約 8 次會在賠 "), "{:?}", t.risk);
        assert!(t.fee.as_ref().unwrap().contains("大約是照名單那一半的 "), "{:?}", t.fee);
        assert!(t.next.ends_with("0050 買了就放著，不用換。大盤比較平靜、可以多放的時候，單子會叫你再買，補到一半。"), "{}", t.next);
        assert_eq!((t.past[0], todo(&p, &Ask::default(), now).past[0]), (HALF, LONG));
        assert_eq!(t.buy[0].more.last().unwrap().1, WORST);
        assert!(t.buy[0].more.iter().any(|r| r.0 == "一個月後" && r.1.starts_with("跟著大盤，會漲還是會跌看不出來；10 次約 8 次在 ")), "{:?}", t.buy[0].more);
        // 全部拿去買：兩邊各 5 萬
        let all = of(&p, Ask { fund: true, all: true, ..Ask::default() });
        assert_eq!((all.buy[0].what.as_str(), all.head.as_str()), ("買 277 股", "3/8（一）開盤買 0050 和 3 檔股票，一共約 9.8 萬元；其他 1,940 元先留著。"));
        assert!(!all.next.contains("補到一半"));
        // 都買了、打了勾：0050 留著、不算在 10 檔裡，也不會被叫賣掉；大盤一樣震就不用補
        let owned = |ids: &[&str]| ids.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let spent = |v: &[(&str, f64)]| v.iter().map(|(k, c)| (k.to_string(), *c)).collect::<BTreeMap<_, _>>();
        let mine = owned(&["0050", "A1", "A2", "A3"]);
        let have = Ask { fund: true, held: mine.clone(), listed: mine.clone(), paid: spent(&[("0050", 19_980.0), ("A1", 6_600.0), ("A2", 6_600.0), ("A3", 6_000.0)]), ..Ask::default() };
        let t = of(&p, have.clone());
        assert_eq!((t.head.as_str(), t.sell.len(), t.buy.len()), ("今天不用動：手上的都留著。", 0, 0));
        assert_eq!(ids(&t.keep), [("A1", "留著"), ("A2", "留著"), ("A3", "留著"), ("0050", "留著")]);
        // 大盤平靜了：補到一半（5 萬）
        p.share = Some(1.0);
        let t = of(&p, have.clone());
        assert_eq!((t.head.as_str(), buys(&t)), ("3/8（一）開盤再買 0050，約 3 萬元。", list(&[("0050", "再買 166 股")])));
        assert_eq!(t.risk.as_ref().unwrap().split("放一個月").next(), Some("0050 "));
        assert_eq!(t.odds.as_deref(), Some("0050 跟著大盤，會漲還是會跌看不出來。"));
        // 只差一點就不補
        assert!(of(&p, Ask { paid: spent(&[("0050", 41_000.0)]), ..have.clone() }).buy.is_empty());
        // 震得非常大、只先放一成：手上有一檔名單上的，0050 那一半還是買得到
        p.share = Some(0.1);
        let wild = of(&p, Ask { fund: true, held: owned(&["A1"]), listed: owned(&["A1"]), paid: spent(&[("A1", 500.0)]), ..Ask::default() });
        assert_eq!(buys(&wild)[0], ("0050".to_string(), "買 27 股".to_string()));
        // 後來不選了：0050 不叫人賣，那筆錢也不再拿來買股票
        p.share = Some(0.4);
        let off = of(&p, Ask { fund: false, held: owned(&["0050"]), listed: owned(&["0050"]), paid: spent(&[("0050", 20_000.0)]), ..Ask::default() });
        assert_eq!((ids(&off.keep), off.sell.len(), off.buy[0].what.as_str()), (vec![("0050", "不用動")], 0, "買 106 股"));
        // 錢已經全部照名單買了才改選：等錢空出來
        let late = of(&p, Ask { fund: true, held: owned(&["A1", "A2", "A3"]), listed: owned(&["A1", "A2", "A3"]), paid: spent(&[("A1", 13_300.0), ("A2", 13_300.0), ("A3", 13_300.0)]), ..Ask::default() });
        assert!(late.buy.is_empty() && late.next.starts_with("0050 那一半還沒有錢買：手上照名單買的大約用掉 4 萬元了"), "{}", late.next);
        // 以前打的勾沒有記金額：照單子分給一檔的錢估，一樣不會叫人花兩次
        let old = of(&p, Ask { fund: true, count: 3, held: owned(&["A1", "A2", "A3"]), listed: owned(&["A1", "A2", "A3"]), ..Ask::default() });
        assert!(old.buy.is_empty() && old.next.contains("大約用掉 4 萬元了"), "{}", old.next);
        // 名單賣掉兩檔、錢空出來：補 0050，名單的新的一檔也只放一半
        let freed = of(&p, Ask { fund: true, count: 3, held: owned(&["A1"]), listed: owned(&["A1"]), paid: spent(&[("A1", 13_300.0)]), ..Ask::default() });
        assert_eq!(buys(&freed), list(&[("0050", "買 78 股"), ("A2", "買 33 股"), ("A3", "買 2 股")]));
        // 自己填的 0050：當成這一半買好了；沒有填金額：說算不出來
        let typed = of(&p, Ask { fund: true, held: owned(&["0050"]), ..Ask::default() });
        assert!(typed.buy.iter().all(|b| b.id != "0050") && typed.keep[0].why.starts_with("手上已經有 0050"), "{:?}", typed.keep);
        let none = todo(&p, &Ask { fund: true, held: owned(&["A1"]), ..Ask::default() }, now);
        assert!(none.next.starts_with("沒有填金額，算不出 0050 要買幾股"), "{}", none.next);
        // 換排名的前一天：0050 可以先買
        let swap = Plan { swap: "晚上名單要換。".into(), ..sample() };
        assert_eq!(todo(&swap, &Ask { fund: true, ..Ask::default() }, now).late.as_deref(), Some("晚上名單要換。0050 和名單沒有關係，可以先買。"));
        assert_eq!(todo(&swap, &Ask::default(), now).late.as_deref(), Some("晚上名單要換。"));
        // 看權證的時候沒有這個選項
        assert!(todo(&p, &Ask { fund: true, way: Way::Call, money: 100_000.0, ..Ask::default() }, now).buy.iter().all(|b| b.id != "0050"));
    }

    #[test]
    fn a_list_about_to_change_says_so_before_buying() {
        let mut p = sample();
        let v = |to: bool, on: bool, same: u32| json!({"as_of": "2027-03-05", "on": on, "use": {"on": to}, "lists": {"same_good": same}});
        for no in [v(true, true, 4), v(false, false, 4), v(true, false, 10), Value::Null] {
            assert_eq!(swap(&no, p.as_of, p.day), "", "{no}");
        }
        assert!(swap(&v(false, true, 4), p.as_of, p.day).starts_with("3/8（一）晚上名單要換回原本的排名"));
        // 別天的比對不拿來說
        assert!(!swap(&v(true, false, 4), d("2027-03-08"), d("2027-03-09")).contains("檔一樣"));
        p.swap = swap(&v(true, false, 4), p.as_of, p.day);
        let before = at_time("2027-03-06 10:00");
        let said = todo(&p, &Ask::default(), before).late.unwrap();
        assert!(said.starts_with("3/8（一）晚上名單要換成新排名（核心 AI 加上自己寫的公式），看好的 10 檔和這張只有 4 檔一樣。還沒買的，可以等"), "{said}");
        assert_eq!(report(&todo(&p, &Ask::default(), before))[0], format!("※ {said}"));
        // 過了日子的只說過期；權證照日期賣，不受影響；單一檔股票，在看好名單上的才提
        assert!(todo(&p, &Ask::default(), at_time("2027-03-08 13:30")).late.unwrap().contains("已經收盤"));
        assert_eq!(todo(&p, &Ask { way: Way::Call, ..Ask::default() }, before).late, None);
        let of = |id: &str| view(&p, id, before).unwrap().late;
        assert_eq!((of("A1"), of("K1"), of("M1"), of("B1")), (Some(said.clone()), Some(said), None, None));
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
        assert_eq!((v.call.len(), v.call[3].1.as_str()), (7, "今天沒有第二檔合用的，先不買這檔股票"));
        assert_eq!(v.call[1].1, "1.02 元，1 張 1,020 元（手續費另外算）");
        // 1.02 元的一成以上是 1.122：照跳動單位 1.12 元
        assert!(v.call[2].1.starts_with("看 App 上真的賣價，這裡寫的是 3/5 收盤的：1.12 元以下才買；股價比 3/5 收盤每高 1%，可以多付 0.0"), "{}", v.call[2].1);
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

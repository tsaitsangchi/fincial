//! 一致性檢查（`ml/consistency_check.py` 的 Rust 版，2026-12-17；使用者 2026-12-03 要求）：每晚最後確認
//! - 同一件事在不同分頁的數字一樣（不一樣時，說清楚兩個數字各自從哪裡來）
//! - 連動的 ETF（0050、00631L、00632R）彼此合理
//! - 各分頁用的是同一天的資料，預測對帳記下的就是頁面上的數字
//!
//! 只檢查、不改任何數字。結果寫入資料庫旁的 `consistency.json`，「系統健康」顯示；有「不一致」時整塊標紅。
//! 每一項：一致（沒問題）、提醒（說得通，但要知道）、不一致（同一件事兩個數字，或資料出錯）。
//! 和 Python 版寫出的檔除了執行時間（run_at）以外一個位元組都一樣（2026-12-22 加的「每日資料來源」只有這裡有）。

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags};

use crate::bigmove::Side;
use crate::stockrank::keep;
use crate::stockrank::live::{OUT as RANK_FILE, RULE};
use crate::stockturn::airank;
use crate::stockturn::json::{J, py_commas, py_dumps, py_fixed, py_pct, py_round, py_text};
use crate::stockturn::ledger::chart_rows;
use crate::stockturn::probs::{Checks, Item, LIGHTS, MARKET_LINKED, flip, risk_band, stock_light};

/// 資料庫旁的檔名
pub const FILE: &str = "consistency.json";
const ST_FILE: &str = "stock_turning.json";
const CC_FILE: &str = "chart_compare.json";
const PT_FILE: &str = "paper_trading.json";
const W_FILE: &str = "warrants_top.json";
/// 大盤燈號（turning_points）
const TP_FILE: &str = "turning_points.json";
/// 照上線結果自動校正
const CAL_FILE: &str = "live_calibration.json";
/// 每日資料的官方來源這次補了什麼、和 FinMind 抽查的結果（fincial sync universe，2026-12-22 起；Python 版沒有這一項）
pub const OFFICIAL_FILE: &str = "official_sync.json";
/// 大盤之後 5 個交易日的三個機會（fincial market-next5）
const N5_FILE: &str = "market_next5.json";
/// 5 天的兩個機會和「大動」在對帳裡的名稱
const N5_KINDS: [&str; 3] = [fincial_features::next5::KIND_UP, fincial_features::next5::KIND_DOWN, fincial_features::next5::KIND_BIG];
/// 連動的 ETF：代號、標的、1 = 同方向（兩倍槓桿）、−1 = 反方向
const LINKED: [(&str, &str, i32); 2] = [("00631L", "0050", 1), ("00632R", "0050", -1)];
/// 同一個模型的同一個數字：頁面顯示到整數百分比，差半個百分點以內算相同
const SAME: f64 = 0.005;
/// 名單挑法那一項的名稱（核心 AI 和以前的挑法共用）
const LIST_CHECK: &str = "方向型權證和做多、做空名單的挑法";
const OK: &str = "一致";
const NOTE: &str = "提醒";
const BAD: &str = "不一致";
/// 每一項最多列幾個例子
const SHOW: usize = 8;
/// 同一個模型卻不同時可能的原因：有一步用了舊資料；或是 2026-12-02 以前的資料——那時操作建議的股票期貨名單（做多／做空）
/// 只在有股票期貨的股票裡排名後算機率，和全部股票一起排名的差一點（12-03 起統一）
const POOL_WHY: &str = "通常是有一步用了舊資料。2026-12-02 以前的資料，操作建議的做多／做空名單只在有股票期貨的股票裡排名後算，會和其他分頁差一點（12-03 起已統一）。";

fn rank(s: &str) -> u8 {
    match s {
        OK => 0,
        NOTE => 1,
        _ => 2,
    }
}

fn worse<'a>(a: &'a str, b: &'a str) -> &'a str {
    if rank(b) > rank(a) { b } else { a }
}

/// 燈號（2026-12-08 起只說未來的機會）的色系：紅色系 1、綠色系 −1、灰 0
fn light_side(light: Option<&str>) -> Option<i32> {
    match light? {
        "深紅" | "紅" | "淺紅" => Some(1),
        "灰" => Some(0),
        "淺綠" | "綠" | "深綠" => Some(-1),
        _ => None,
    }
}

/// 燈號歷程用的代碼（ml/stock_turning.py 的 LIGHT_CODE）
fn light_code(light: Option<&str>) -> Option<String> {
    let l = light?;
    LIGHTS.iter().position(|x| *x == l).map(|i| (i + 1).to_string())
}

fn code_name(c: char) -> Option<&'static str> {
    c.to_digit(10).and_then(|d| LIGHTS.get((d as usize).checked_sub(1)?).copied())
}

/// Python 的數字（int、float，True 算 1）
fn num(v: &J) -> Option<f64> {
    match v {
        J::Int(i) => Some(*i as f64),
        J::Num(x) => Some(*x),
        J::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

/// 有數字（Python 的 `is not None`；不是數字的當 NaN）
fn val(v: &J) -> Option<f64> {
    if v.is_null() { None } else { Some(num(v).unwrap_or(f64::NAN)) }
}

fn sval(v: &J) -> Option<&str> {
    v.str()
}

fn lname(light: Option<&str>) -> String {
    match light {
        Some(l) if !l.is_empty() => l.to_string(),
        _ => "沒有燈號".into(),
    }
}

fn pc(x: Option<f64>) -> String {
    x.map_or_else(|| "—".to_string(), |v| py_pct(v, 0, false))
}

/// 漲的機會 → 「漲 62%、跌 38%」：兩邊都寫，加起來剛好 100%
fn both(x: Option<f64>) -> String {
    x.map_or_else(|| "—".to_string(), |v| {
        let up = (v * 100.0).round();
        format!("漲 {up:.0}%、跌 {:.0}%", 100.0 - up)
    })
}

fn pcj(v: &J) -> String {
    pc(val(v))
}

fn opposite(a: f64, b: f64) -> bool {
    (a >= 0.55 && b <= 0.45) || (b >= 0.55 && a <= 0.45)
}

/// Python 的 d.get(k, default)
fn get_or(s: &J, k: &str, default: J) -> J {
    if s.has(k) { s.get(k).clone() } else { default }
}

/// x.get("name", "")
fn name_of(x: &J) -> String {
    if x.has("name") { py_text(x.get("name")) } else { String::new() }
}

fn result(name: &str, status: &str, detail: impl Into<String>, examples: Vec<String>) -> J {
    let mut r = J::obj();
    r.set("name", name);
    r.set("status", status);
    r.set("detail", detail.into());
    r.set("examples", examples.iter().take(SHOW).cloned().collect::<Vec<String>>());
    r.set("more", examples.len().saturating_sub(SHOW));
    r
}

fn all_stocks(st: &J) -> Vec<&J> {
    st.get("stocks").arr().iter().chain(st.get("watch").arr()).collect()
}

fn sid_of(x: &J) -> String {
    py_text(x.get("stock_id"))
}

fn joined(v: &[String]) -> String {
    v.join("、")
}

fn or_none(v: &[String]) -> String {
    if v.is_empty() { "沒有".into() } else { joined(v) }
}

// ---------------------------------------------------------------- 各項檢查

fn dates(st: &J, cc: &J, pt: &J, w: &J, risk: &(Option<String>, Option<String>), tpj: &J, n5: &J) -> J {
    let name = "各分頁的資料日期";
    let s = |v: &J| v.truthy().then(|| py_text(v));
    let ds: Vec<(&str, Option<String>)> = vec![
        ("大盤燈號", s(tpj.get("as_of"))),
        ("大盤 5 天機會", s(n5.get("as_of"))),
        ("個股燈號", s(st.get("as_of"))),
        ("線圖比對", s(cc.get("as_of"))),
        ("今日重點與操作建議", s(pt.get("direction").get("date"))),
        ("權證", s(w.get("as_of"))),
        ("權證用的燈號", s(w.get("directional").get("light_as_of"))),
        ("權證用的核心 AI 名單", s(w.get("directional").get("rank_as_of"))),
        ("今日風險（大盤）", risk.0.clone().filter(|v| !v.is_empty())),
        ("今日風險（個股）", risk.1.clone().filter(|v| !v.is_empty())),
    ];
    let have: Vec<(&str, &String)> = ds.iter().filter_map(|(k, v)| v.as_ref().map(|v| (*k, v))).collect();
    let Some(last) = have.iter().map(|x| x.1).max() else {
        return result(name, NOTE, "沒有資料，沒有檢查。", vec![]);
    };
    let old: Vec<String> = have.iter().filter(|(_, v)| *v < last).map(|(k, v)| format!("{k}：{v}")).collect();
    let none: Vec<String> = ds.iter().filter(|(_, v)| v.is_none()).map(|(k, _)| k.to_string()).collect();
    if !old.is_empty() {
        return result(
            name,
            BAD,
            format!("有的分頁還是舊資料（最新是 {last}），同一件事在不同分頁會是不同的數字；通常是那一步失敗了，看下面的步驟表。"),
            old,
        );
    }
    if !none.is_empty() {
        return result(name, NOTE, format!("都是 {last} 的資料；{}沒有資料。", joined(&none)), vec![]);
    }
    result(name, OK, format!("都是 {last} 的資料。"), vec![])
}

/// 今日風險和今日重點、操作建議的大漲／大跌（2026-12-03 起今日風險的大跌也用大跌模型；2026-12-24 起有大漲預警）
fn market(pt: &J, mk: &HashMap<String, Option<f64>>) -> J {
    let name = "大盤兩週後漲超過 3%、大漲預警、大跌預警的機會";
    let d = pt.get("direction");
    let bu = val(d.get("big_up").get("p"));
    let bu_raw = if d.get("big_up").has("p_raw") { val(d.get("big_up").get("p_raw")) } else { bu };
    let up_r = mk.get("p_up3_10").copied().flatten();
    let (mut status, mut ok, mut ex) = (OK, Vec::new(), Vec::new());
    if let (Some(bu), Some(up_r)) = (bu, up_r) {
        if (bu_raw.unwrap_or(f64::NAN) - up_r).abs() > SAME {
            status = BAD;
            ex.push(format!("兩週後漲超過 3%：今日風險 {}、今日重點與操作建議 {}（應該是同一個數字）", pc(Some(up_r)), pc(Some(bu))));
        } else {
            ok.push(format!("兩週後漲超過 3% 都是 {}", pc(Some(bu))));
        }
    }
    for (key, what) in [("big_up5", "大漲預警（兩週後漲超過 5%）"), ("big_down", "大跌預警（兩週後跌超過 5%）")] {
        let p = val(d.get(key).get("p"));
        if p.is_none() {
            status = worse(status, NOTE);
            ex.push(format!("{what}的模型今天沒有資料：各頁都不顯示這一項"));
        } else if key == "big_up5" && bu.zip(p).is_some_and(|(three, five)| five > three + SAME) {
            status = BAD;
            ex.push(format!("漲超過 5% 的機會 {} 比漲超過 3% 的 {} 還高，互相矛盾", pc(p), pc(bu)));
        } else {
            ok.push(format!("{what}各頁都是 {}", pc(p)));
        }
    }
    if ok.is_empty() && ex.is_empty() {
        return result(name, NOTE, "沒有資料，沒有檢查。", vec![]);
    }
    let oks = if ok.is_empty() { String::new() } else { format!("{}。", ok.join("；")) };
    if status == BAD {
        return result(name, BAD, format!("大盤大漲、大跌的數字對不起來。{oks}"), ex);
    }
    if status == NOTE {
        return result(name, NOTE, format!("{oks}缺的見下面。"), ex);
    }
    result(name, OK, format!("今日風險和今日重點相同：{}。", ok.join("；")), vec![])
}

/// 「上漲／下跌的機會」：名單上的股票在個股燈號都有這個數字（沒有時頁面顯示「—」）
fn stock_up(st: &J, pt: &J) -> J {
    let name = "個股上漲、下跌的機會";
    let mut probs: HashMap<String, &J> = HashMap::new();
    for x in all_stocks(st) {
        probs.insert(sid_of(x), x.get("prob"));
    }
    let s = pt.get("direction").get("stocks");
    let mut listed: Vec<String> = Vec::new();
    for side in ["model_long", "model_short", "long", "short"] {
        for it in s.get(side).arr() {
            let sid = sid_of(it);
            if !listed.contains(&sid) {
                listed.push(sid);
            }
        }
    }
    if listed.is_empty() {
        return result(name, NOTE, "名單上沒有股票，沒有檢查。", vec![]);
    }
    let missing: Vec<String> =
        listed.iter().filter(|sid| probs.get(*sid).is_none_or(|p| p.get("up").is_null())).cloned().collect();
    let by = if st.get("light_rule").str() == Some(airank::LIGHT_RULE) { "照核心 AI 的排名" } else { "線圖比對" };
    if !missing.is_empty() {
        return result(
            name,
            NOTE,
            format!(
                "今日重點、操作建議和個股燈號都用同一組上漲、下跌機會（{by}）；名單上 {} 檔在個股燈號沒有這個數字，頁面顯示「—」。",
                missing.len()
            ),
            missing,
        );
    }
    result(name, OK, format!("今日重點、操作建議和個股燈號都用同一組上漲、下跌機會（{by}，有歷史驗證；兩邊加起來 100%）；名單上 {} 檔都有數字。", listed.len()), vec![])
}

/// 「跑贏大盤（加權指數）的機會」：個股燈號、今日重點、操作建議、權證都來自同一個方向模型，應該完全相同
fn stock_beat(st: &J, pt: &J, w: &J) -> J {
    let s = pt.get("direction").get("stocks");
    let rel_full = if s.get("relative_name").truthy() { py_text(s.get("relative_name")) } else { "跑贏大盤".into() };
    let rel = rel_full.split('（').next().unwrap_or("").to_string();
    let name = format!("個股{}的機會", rel.replace("跑贏", "跑贏、跑輸"));
    let (mut beat, mut names): (HashMap<String, Option<f64>>, HashMap<String, String>) = (HashMap::new(), HashMap::new());
    for x in all_stocks(st) {
        beat.insert(sid_of(x), val(x.get("prob").get("beat")));
        names.insert(sid_of(x), name_of(x));
    }
    let flipv = |b: Option<f64>, f: bool| b.map(|b| if f { 1.0 - b } else { b });
    let lookup = |sid: &str| beat.get(sid).copied().flatten();
    let mut pairs: Vec<(String, String, f64, Option<f64>)> = Vec::new();
    for it in s.get("model_all").arr() {
        let sid = sid_of(it);
        pairs.push(("預測對帳（全部股票）".into(), sid.clone(), val(it.get("p")).unwrap_or(f64::NAN), flipv(lookup(&sid), false)));
    }
    let mut sides = vec![("model_long", "今日重點、操作建議（看好）", false), ("model_short", "今日重點、操作建議（不看好，跑輸的機會）", true)];
    if s.get("method").str() == Some("model") {
        sides.push(("long", "操作建議（做多）", false));
        sides.push(("short", "操作建議（做空，跑輸的機會）", true));
    }
    // Python 版先排看好、不看好，股票期貨名單（method = model 時）放後面
    for (side, label, f) in sides {
        for it in s.get(side).arr() {
            let sid = sid_of(it);
            pairs.push((label.into(), sid.clone(), val(it.get("p")).unwrap_or(f64::NAN), flipv(lookup(&sid), f)));
        }
    }
    // 2026-12-04 起方向型權證不用方向模型，沒有 p_dir
    for c in w.get("directional").get("top").arr() {
        if let Some(pd) = val(c.get("p_dir")) {
            let sid = sid_of(c);
            let side = py_text(c.get("side"));
            pairs.push((format!("權證（{side}）"), sid.clone(), pd, flipv(lookup(&sid), side != "看多")));
        }
    }
    let both: Vec<&(String, String, f64, Option<f64>)> = pairs.iter().filter(|x| x.3.is_some()).collect();
    if both.is_empty() {
        return result(&name, NOTE, "沒有可以比較的數字，沒有檢查。", vec![]);
    }
    let bad: Vec<String> = both
        .iter()
        .filter(|(_, _, a, b)| (a - b.unwrap_or(f64::NAN)).abs() > SAME)
        .map(|(wh, sid, a, b)| format!("{sid} {}：{wh} {}、個股燈號換算 {}", names.get(sid).cloned().unwrap_or_default(), pc(Some(*a)), pc(*b)))
        .collect();
    if !bad.is_empty() {
        return result(&name, BAD, format!("同一個方向模型的「{}的機會」在不同分頁不同（{} 個）。{POOL_WHY}", rel.replace("跑贏", "跑贏、跑輸"), bad.len()), bad);
    }
    result(&name, OK, format!("個股燈號、今日重點、操作建議、權證都來自同一個方向模型，{} 個數字都相同。", both.len()), vec![])
}

fn stock_extreme(st: &J, ext: &HashMap<String, Option<f64>>) -> J {
    let name = "個股暴漲暴跌的機會";
    let mut names: HashMap<String, String> = HashMap::new();
    for x in st.get("stocks").arr() {
        names.insert(sid_of(x), name_of(x));
    }
    let pairs: Vec<(String, Option<f64>, Option<f64>)> = st
        .get("stocks")
        .arr()
        .iter()
        .map(|x| (sid_of(x), val(x.get("prob").get("extreme")), ext.get(&sid_of(x)).copied().flatten()))
        .collect();
    let both: Vec<(&String, f64, f64)> = pairs.iter().filter_map(|(s, a, b)| Some((s, (*a)?, (*b)?))).collect();
    let nm = |s: &String| names.get(s).cloned().unwrap_or_default();
    let mut bad: Vec<String> = both
        .iter()
        .filter(|(_, a, b)| (a - b).abs() > SAME)
        .map(|(s, a, b)| format!("{s} {}：個股燈號 {}、今日風險 {}", nm(s), pc(Some(*a)), pc(Some(*b))))
        .collect();
    bad.extend(
        pairs
            .iter()
            .filter(|(_, a, b)| a.is_none() && b.is_some())
            .map(|(s, _, b)| format!("{s} {}：個股燈號沒有數字、今日風險 {}", nm(s), pc(*b))),
    );
    if both.is_empty() && bad.is_empty() {
        return result(name, NOTE, "沒有資料，沒有檢查。", vec![]);
    }
    if !bad.is_empty() {
        return result(name, BAD, "個股燈號和今日風險的「暴漲暴跌的機會」不同；通常是有一步用了舊資料。", bad);
    }
    result(name, OK, format!("個股燈號和今日風險相同（{} 檔）。", both.len()), vec![])
}

/// 當天方向機率（paper_trading.json 的 direction）要記的對帳列 (date, kind, id, horizon, p)（ml/prediction_ledger.py 的 rows_for）
pub fn rows_for(d: &J) -> Vec<(String, String, String, i64, f64)> {
    let mut rows = Vec::new();
    if !d.truthy() {
        return rows;
    }
    let ds = py_text(d.get("date"));
    let f = |v: &J| num(v).unwrap_or(f64::NAN);
    for (h, m) in d.get("market").entries() {
        rows.push((ds.clone(), format!("大盤 {h} 日上漲"), "TAIEX".into(), h.parse().unwrap_or(0), f(m.get("up"))));
    }
    if d.get("big_up").truthy() {
        rows.push((ds.clone(), "大盤 10 日大漲 > 3%".into(), "TAIEX".into(), 10, f(d.get("big_up").get("p"))));
    }
    for (key, side) in [("big_up5", Side::Up), ("big_down", Side::Down)] {
        if d.get(key).truthy() {
            rows.push((ds.clone(), side.kind().into(), "TAIEX".into(), 10, f(d.get(key).get("p"))));
        }
    }
    let st = d.get("stocks");
    let h = if st.get("horizon").truthy() { num(st.get("horizon")).unwrap_or(0.0).trunc() as i64 } else { 0 };
    let rel_name = if st.get("relative_name").truthy() { py_text(st.get("relative_name")) } else { "跑贏大盤".into() };
    // 對帳時依名稱決定比較基準
    let rel = if rel_name.contains("加權指數") { "跑贏加權指數" } else { "跑贏大盤" };
    if h > 0 {
        for side in ["model_long", "model_short"] {
            for it in st.get(side).arr() {
                let p = f(it.get("p"));
                let beat = if side == "model_long" { p } else { 1.0 - p };
                rows.push((ds.clone(), format!("個股{rel}（方向型名單）"), sid_of(it), h, beat));
                // 5／10 日（通過檢驗才有）
                for (hh, _) in st.get("short_base").entries() {
                    let v = it.get(&format!("p{hh}"));
                    if !v.is_null() {
                        let b = if side == "model_long" { f(v) } else { 1.0 - f(v) };
                        rows.push((ds.clone(), format!("個股 {hh} 日跑贏加權指數（方向型名單）"), sid_of(it), hh.parse().unwrap_or(0), b));
                    }
                }
            }
        }
        // 全部股票（約 72 檔）的機率：檢查模型在整個選股範圍是否準，不只名單上的前後 10 檔
        for it in st.get("model_all").arr() {
            rows.push((ds.clone(), format!("個股{rel}（全部股票）"), sid_of(it), h, f(it.get("p"))));
            for (hh, _) in st.get("short_base").entries() {
                let v = it.get(&format!("p{hh}"));
                if !v.is_null() {
                    rows.push((ds.clone(), format!("個股 {hh} 日跑贏加權指數（全部股票）"), sid_of(it), hh.parse().unwrap_or(0), f(v)));
                }
            }
        }
        for side in ["long", "short"] {
            for it in st.get(side).arr() {
                let p = f(it.get("p"));
                let beat = if side == "long" { p } else { 1.0 - p };
                rows.push((ds.clone(), format!("個股{rel}"), sid_of(it), h, beat));
                if !it.get("p_up").is_null() {
                    rows.push((ds.clone(), "個股上漲".into(), sid_of(it), h, f(it.get("p_up"))));
                }
            }
        }
    }
    rows
}

/// 預測對帳（prediction_log）記下的，就是頁面上的數字：個股燈號每檔的轉折、上漲、四種走勢，與今日重點、操作建議的方向機率，
/// 以及大盤卡片的 5 天漲超過 2%、跌超過 2%（Rust 記的）
fn ledger(con: &Connection, st: &J, cc: &J, pt: &J, n5: &J, ck: &Checks) -> Result<J> {
    let name = "預測對帳記下的數字";
    let mut exp: Vec<(String, String, String, f64)> = Vec::new();
    if st.get("as_of").truthy() && cc.get("stocks").truthy() {
        let items: Vec<Item> = st
            .get("stocks")
            .arr()
            .iter()
            .map(|x| Item { j: x.clone(), shape: None, own: Vec::new(), chart_close: None, chart_start: None })
            .collect();
        for r in chart_rows(&py_text(st.get("as_of")), &items, cc.get("stocks"), ck) {
            exp.push((r.date, r.kind, r.id, r.p));
        }
    }
    exp.extend(rows_for(pt.get("direction")).into_iter().map(|(d, k, i, _, p)| (d, k, i, p)));
    if n5.get("as_of").truthy() && !n5.get("up").is_null() && !n5.get("down").is_null() {
        let d = py_text(n5.get("as_of"));
        exp.push((d.clone(), N5_KINDS[0].into(), "TAIEX".into(), num(n5.get("up")).unwrap_or(f64::NAN)));
        exp.push((d.clone(), N5_KINDS[1].into(), "TAIEX".into(), num(n5.get("down")).unwrap_or(f64::NAN)));
        // 2026-12-24 起另外算大動的機會；以前的檔沒有
        if let Some(p) = num(n5.get("big").get("p")) {
            exp.push((d, N5_KINDS[2].into(), "TAIEX".into(), p));
        }
    }
    if exp.is_empty() {
        return Ok(result(name, NOTE, "沒有資料，沒有檢查。", vec![]));
    }
    let mut got: HashMap<(String, String, String), f64> = HashMap::new();
    let days: BTreeSet<&String> = exp.iter().map(|r| &r.0).collect();
    let mut q = con.prepare("SELECT kind, id, p FROM prediction_log WHERE date = ?1")?;
    for d in days {
        for row in q.query_map([d], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)))? {
            let (k, i, p) = row?;
            got.insert((d.clone(), k, i), p);
        }
    }
    let key = |r: &(String, String, String, f64)| (r.0.clone(), r.1.clone(), r.2.clone());
    let missing: Vec<&(String, String, String, f64)> = exp.iter().filter(|r| !got.contains_key(&key(r))).collect();
    let diff: Vec<(&(String, String, String, f64), f64)> = exp
        .iter()
        .filter_map(|r| got.get(&key(r)).map(|p| (r, *p)))
        .filter(|(r, p)| (p - r.3).abs() > 1e-6)
        .collect();
    if !missing.is_empty() || !diff.is_empty() {
        let mut ex: Vec<String> = missing.iter().map(|r| format!("少記：{} {} {}", r.0, r.1, r.2)).collect();
        ex.extend(diff.iter().map(|(r, p)| format!("{} {} {}：頁面 {}、對帳 {}", r.0, r.1, r.2, pc(Some(r.3)), pc(Some(*p)))));
        let mut parts = Vec::new();
        if !missing.is_empty() {
            parts.push(format!("少記了 {} 筆（到期後不會被檢討）", missing.len()));
        }
        if !diff.is_empty() {
            parts.push(format!("{} 筆和頁面上的不同（同一天重跑過時，對帳保留第一次記的數字）", diff.len()));
        }
        return Ok(result(name, BAD, format!("預測對帳{}。", parts.join("、")), ex));
    }
    Ok(result(name, OK, format!("要對帳的 {} 個機會都記下了，數字和頁面的資料相同。", exp.len()), vec![]))
}

/// 照上線結果自動校正：產生頁面機率時用的是當天的結果；預測對帳記下的調整前（p_raw）、調整後（p）差距在規則允許的範圍內。
/// 只看自動校正管的種類（大盤 5 天的 p_raw 是兩邊加起來超過 100% 時縮小之前的數字，不是調整前），
/// 也不看記錯欄位的舊紀錄（[`crate::livecal::wrong_raw`]）
fn calibration(con: &Connection, st: &J, cal: &J) -> Result<J> {
    let name = "照上線結果自動校正";
    if !cal.truthy() {
        return Ok(result(name, NOTE, "還沒有自動校正的結果（等今晚的每日更新），頁面用模型原本的數字。", vec![]));
    }
    let kinds = cal.get("kinds");
    let applied: Vec<String> = cal.get("applied").arr().iter().map(py_text).collect();
    let day = st.get("as_of").truthy().then(|| py_text(st.get("as_of")));
    let (mut status, mut ex) = (OK, Vec::new());
    if let Some(day) = &day
        && cal.get("as_of").str() != Some(day.as_str())
    {
        status = NOTE;
        ex.push(format!(
            "自動校正是 {} 的結果，頁面是 {day} 的資料（自動校正的步驟可能沒跑成，頁面用的是之前的結果）",
            py_text(cal.get("as_of"))
        ));
    }
    let cap = if cal.get("cap_points").truthy() { num(cal.get("cap_points")).unwrap_or(10.0) } else { 10.0 } / 100.0;
    // 同一組會互相影響：轉向的線（第 5、20、30 天內插）、四種走勢（重新加總成 100%）
    let family = |k: &str| -> String {
        if k.contains("確認轉向") {
            "轉向".into()
        } else if k.contains("日走勢") {
            "走勢".into()
        } else {
            k.into()
        }
    };
    let moved: HashSet<String> = applied.iter().map(|k| family(k)).collect();
    let cols: HashSet<String> =
        con.prepare("PRAGMA table_info(prediction_log)")?.query_map([], |r| r.get::<_, String>(1))?.collect::<rusqlite::Result<_>>()?;
    let mut rows: Vec<(String, String, f64, f64)> = Vec::new();
    if let Some(day) = &day
        && cols.contains("p_raw")
    {
        let mut q = con.prepare("SELECT kind, id, p, p_raw FROM prediction_log WHERE date = ?1 AND p_raw IS NOT NULL")?;
        for row in q.query_map([day], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?)))? {
            rows.push(row?);
        }
        rows.retain(|(k, ..)| !kinds.get(k).is_null() && !crate::livecal::wrong_raw(day, k));
    }
    let bad: Vec<String> = rows
        .iter()
        .filter(|(k, _, p, r)| (p - r).abs() > if moved.contains(&family(k)) { cap + SAME } else { 2.0 * SAME })
        .map(|(k, i, p, r)| format!("{k} {i}：調整前 {}、頁面 {}", pc(Some(*r)), pc(Some(*p))))
        .collect();
    if !bad.is_empty() {
        return Ok(result(
            name,
            BAD,
            format!("預測對帳有 {} 個數字調整得比規則允許的多（可能調了兩次，或調到不該調的種類）。", bad.len()),
            bad,
        ));
    }
    let capped: Vec<&String> = applied.iter().filter(|k| kinds.get(k).get("capped").truthy()).collect();
    if !capped.is_empty() {
        status = NOTE;
        for k in capped {
            ex.push(format!(
                "{k}：偏差超過上限，只調到上限（50% 附近 {} 個百分點）；這麼大的偏差比較可能是資料或程式有問題，請看預測對帳",
                py_text(cal.get("cap_points"))
            ));
        }
    }
    let mut msg = if !applied.is_empty() {
        let each: Vec<String> = applied.iter().map(|k| format!("{k}（{}）", py_text(kinds.get(k).get("text")))).collect();
        format!("已調整 {} 種：{}。", applied.len(), each.join("；"))
    } else {
        let acc: Vec<&J> = kinds.entries().iter().map(|(_, v)| v).filter(|v| v.get("status").str() == Some("accumulating")).collect();
        let first = acc.iter().filter(|v| v.get("ready_by").truthy()).map(|v| py_text(v.get("ready_by"))).min();
        let calm = kinds.entries().iter().filter(|(_, v)| matches!(v.get("status").str(), Some("no_bias" | "not_better"))).count();
        format!(
            "還沒有任何一種需要調整：{} 種還在累積資料{}{}，頁面用模型原本的數字。",
            acc.len(),
            first.map_or(String::new(), |f| format!("（最快約 {} 可以判斷）", f.chars().take(7).collect::<String>())),
            if calm > 0 { format!("、{calm} 種沒有明顯偏差") } else { String::new() }
        )
    };
    if !rows.is_empty() {
        msg.push_str(&format!("今天記下 {} 個調整前的數字，都在規則允許的範圍內。", rows.len()));
    }
    Ok(result(name, status, msg, ex))
}

fn warrant_lights(st: &J, w: &J) -> J {
    let name = "權證名單和燈號方向";
    let dd = w.get("directional");
    let top = dd.get("top").arr();
    if top.is_empty() {
        return result(name, NOTE, "今天沒有方向型權證名單，沒有檢查。", vec![]);
    }
    if dd.get("rule").str() == Some(RULE) {
        // 2026-12-22 起名單由核心 AI 挑，燈號也照它的排名亮（同一把尺）：看好的要是紅色系、不看好的要是綠色系。
        // 排名沒有算出來的日子，燈號照線圖比對，和名單是兩把尺，只數一數；上線結果自動校正過時顏色可能移動，只提醒
        let lights: HashMap<String, Option<i32>> = all_stocks(st).into_iter().map(|x| (sid_of(x), light_side(sval(x.get("light"))))).collect();
        if st.get("light_rule").str() == Some(airank::LIGHT_RULE) {
            // 續看的（第 11～20 名）排得出來的檔數少的時候可能是灰的，只要不是反方向的顏色
            let ok = |c: &J| {
                let way = if c.get("side").str() == Some("看多") { 1 } else { -1 };
                let light = lights.get(&sid_of(c)).copied().flatten();
                light == Some(way) || (c.get("kept").truthy() && light == Some(0))
            };
            let wrong: Vec<String> = top
                .iter()
                .chain(dd.get("kept").arr())
                .filter(|c| !ok(c))
                .map(|c| format!("{} {}（{}）", sid_of(c), py_text(c.get("stock_name")), if c.get("side").str() == Some("看多") { "看好" } else { "不看好" }))
                .collect();
            let moved = st.get("stocks").arr().iter().any(|x| !x.get("prob").get("live_raw").get("up_ai").is_null());
            return if wrong.is_empty() {
                result(name, OK, "名單和燈號都照核心 AI 的排名：看好的都是紅色系、不看好的都是綠色系。", vec![])
            } else {
                let why = if moved { "上漲、下跌的機會照上線結果校正過，顏色跟著移動。" } else { "名單和燈號用的可能不是同一天的排名。" };
                result(name, if moved { NOTE } else { BAD }, format!("名單裡有 {} 檔的燈號不是那個方向的顏色：{why}", wrong.len()), wrong)
            };
        }
        let count = |side: &str| {
            let of = |v: i32| top.iter().filter(|c| c.get("side").str() == Some(side) && lights.get(&sid_of(c)).copied().flatten() == Some(v)).count();
            format!("紅色系 {}、灰 {}、綠色系 {}", of(1), of(0), of(-1))
        };
        return result(
            name,
            OK,
            format!(
                "名單由核心 AI 挑，燈號這次照線圖比對（排名沒有接上）：看好的燈號是{}；不看好的是{}。兩邊算法不同，顏色不一樣不算錯。",
                count("看多"),
                count("看空")
            ),
            vec![],
        );
    }
    if !dd.get("light_rule").truthy() {
        return result(name, NOTE, "權證名單這次沒有照燈號篩（當時讀不到個股燈號）。", vec![]);
    }
    if dd.get("light_kind").str() != Some("future") {
        return result(name, NOTE, "權證名單還是 2026-12-08 以前的挑法（照趨勢），等今晚的每日更新，沒有檢查。", vec![]);
    }
    if dd.get("light_as_of") != st.get("as_of") {
        return result(
            name,
            BAD,
            format!("權證用的燈號是 {} 的，個股燈號頁是 {} 的。", py_text(dd.get("light_as_of")), py_text(st.get("as_of"))),
            vec![],
        );
    }
    let mut lights: HashMap<String, &J> = HashMap::new();
    for x in all_stocks(st) {
        lights.insert(sid_of(x), x);
    }
    let mut bad = Vec::new();
    for c in top {
        let light = lights.get(&sid_of(c)).and_then(|x| sval(x.get("light")));
        let side = py_text(c.get("side"));
        if light_side(light) != Some(if side == "看多" { 1 } else { -1 }) {
            bad.push(format!("{} {}：權證{side}、燈號{}", sid_of(c), py_text(&get_or(c, "stock_name", "".into())), lname(light)));
        }
    }
    if !bad.is_empty() {
        return result(name, BAD, "權證名單有和燈號色系不合的股票（看多要紅色系、看空要綠色系，灰的兩邊都不挑）。", bad);
    }
    result(name, OK, format!("權證名單 {} 檔：看多的都是紅色系（深紅、紅、淺紅），看空的都是綠色系（淺綠、綠、深綠）。", top.len()), vec![])
}

/// 核心 AI 的名單（2026-12-22 起）：權證、操作建議用的就是排名檔的前 10 檔和後 10 檔（順序也一樣），
/// 名單上寫的機會就是個股燈號的，記進資料庫的名次和排名檔一樣；
/// 續看的（2026-12-23 起，名單加緩衝）照記下來的名次另外推一次，哪幾檔、哪一天進名單的都要一樣；
/// 不看好名單旁邊的參考（2026-12-24 起，買得到認售權證的）照排名檔、燈號、每檔的認售權證另外找一次
fn rank_list(con: &Connection, st: &J, w: &J, rk: &J) -> Result<J> {
    let name = LIST_CHECK;
    let dd = w.get("directional");
    let day = py_text(rk.get("as_of"));
    if dd.get("rank_as_of") != rk.get("as_of") {
        return Ok(result(
            name,
            BAD,
            format!("權證、操作建議的名單是照 {} 的排名挑的，核心 AI 的排名檔是 {day} 的。", py_text(dd.get("rank_as_of"))),
            vec![],
        ));
    }
    let stocks = rk.get("stocks").arr();
    let ids: Vec<String> = stocks.iter().map(sid_of).collect();
    let n = 10.min(ids.len() / 2);
    let mut bad = Vec::new();
    let score = |x: &J| val(x.get("score")).unwrap_or(f64::NAN);
    if !stocks.windows(2).all(|p| score(&p[0]) >= score(&p[1])) || !stocks.iter().enumerate().all(|(i, x)| val(x.get("rank")) == Some(i as f64 + 1.0)) {
        bad.push("排名檔的名次沒有照分數排".to_string());
    }
    let top = dd.get("top").arr();
    let last: Vec<String> = ids.iter().rev().take(n).cloned().collect();
    for (side, want) in [("看多", ids[..n].to_vec()), ("看空", last)] {
        let got: Vec<String> = top.iter().filter(|c| c.get("side").str() == Some(side)).map(sid_of).collect();
        if got != want {
            bad.push(format!("{side}：權證名單 {}；照排名應該是 {}", or_none(&got), or_none(&want)));
        }
    }
    let kept = dd.get("kept").arr();
    // 2026-12-22 以前的檔沒有續看的
    if rk.has("list_before") {
        let when: chrono::NaiveDate = day.parse().with_context(|| format!("排名檔的日期 {day}"))?;
        let order: Vec<&str> = ids.iter().map(String::as_str).collect();
        let was = keep::before(con, when)?;
        if rk.get("list_before").str() != was.as_ref().map(|w| w.0.to_string()).as_deref() {
            bad.push(format!("排名檔寫上一份名單是 {} 的，照記下來的名次是 {}", py_text(rk.get("list_before")), was.as_ref().map_or("—".into(), |w| w.0.to_string())));
        }
        let sides = keep::next(was.as_ref().map(|w| &w.1), &order, when);
        for (held, side) in sides.iter().zip(["看多", "看空"]) {
            // 前 10 名以外的就是續看的；由這一邊的最前面排起
            let mut want: Vec<(String, String)> =
                order.iter().filter(|id| held.contains_key(**id)).map(|id| ((*id).to_string(), held[*id].to_string())).collect();
            if side == "看空" {
                want.reverse();
            }
            let got: Vec<(String, String)> =
                top.iter().chain(kept).filter(|c| c.get("side").str() == Some(side)).map(|c| (sid_of(c), py_text(c.get("since")))).collect();
            if got != want {
                let text = |v: &[(String, String)]| or_none(&v.iter().map(|(id, d)| format!("{id}（{} 進）", d.get(5..).unwrap_or(d))).collect::<Vec<_>>());
                bad.push(format!("{side}（加上續看的）：權證名單 {}；照記下來的名次應該是 {}", text(&got), text(&want)));
            }
        }
    }
    // 名單上寫的機會就是個股燈號的機會（那邊沒有驗證過的寫沒有）
    let ups: HashMap<String, f64> = all_stocks(st)
        .into_iter()
        .filter(|x| x.get("prob").get("up_label").str() == Some("有歷史驗證"))
        .filter_map(|x| Some((sid_of(x), val(x.get("prob").get("up"))?)))
        .collect();
    let fresh = dd.get("light_as_of") == st.get("as_of");
    let refs = dd.get("reference").get("看空").arr();
    if fresh && dd.get("reference").has("看空") {
        let listed: HashSet<String> = top.iter().chain(kept).map(sid_of).collect();
        let green: HashSet<String> = all_stocks(st).into_iter().filter(|x| light_side(sval(x.get("light"))) == Some(-1)).map(sid_of).collect();
        let puts = |id: &str| val(dd.get("each").get(id).get("n_puts")).unwrap_or(0.0) > 0.0;
        let want: Vec<String> = ids.iter().rev().filter(|id| !listed.contains(*id) && green.contains(*id) && puts(id)).take(10).cloned().collect();
        let got: Vec<String> = refs.iter().map(sid_of).collect();
        if got != want {
            bad.push(format!("認售權證的參考：權證寫 {}；照名次、燈號和認售權證找是 {}", or_none(&got), or_none(&want)));
        }
    }
    for c in top.iter().chain(kept).chain(refs).filter(|_| fresh) {
        let want = ups.get(&sid_of(c)).map(|u| if c.get("side").str() == Some("看多") { *u } else { 1.0 - u });
        let written = val(c.get("chance"));
        if written.is_some() != want.is_some() || written.zip(want).is_some_and(|(a, b)| (a - b).abs() > SAME) {
            bad.push(format!("{} {}：權證寫 {}、個股燈號換算 {}", sid_of(c), py_text(c.get("stock_name")), pc(written), pc(want)));
        }
    }
    // 個股燈號用的名次和機會就是排名檔的（自動校正過的另外記著調整前的）
    let of: HashMap<String, &J> = stocks.iter().map(|x| (sid_of(x), x)).collect();
    for x in st.get("stocks").arr().iter().filter(|x| airank::ranked(x.get("prob"))) {
        let p = x.get("prob");
        let told = val(p.get("live_raw").get("up_ai")).or(val(p.get("up")));
        let (rank, up) = of.get(&sid_of(x)).map_or((None, None), |r| (val(r.get("rank")), val(r.get("up"))));
        if val(p.get("up_rank")) != rank || told.zip(up).is_none_or(|(a, b)| (a - b).abs() > 1e-9) {
            bad.push(format!("{} {}：個股燈號寫第 {} 名、機會 {}，排名檔是第 {} 名、{}", sid_of(x), name_of(x), py_text(p.get("up_rank")), pc(told),
                rank.map_or("—".into(), |r| format!("{r:.0}")), pc(up)));
        }
    }
    if !bad.is_empty() {
        return Ok(result(name, BAD, "權證、操作建議的名單或個股燈號，和核心 AI 的排名對不起來。", bad));
    }
    // 當天先記下的名次（對答案用，不會改）；排名重算過時可能不同，只提醒
    let have: i64 = con.query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'stock_rank_log'", [], |r| r.get(0))?;
    let logged: HashMap<String, i64> = if have == 0 {
        HashMap::new()
    } else {
        con.prepare("SELECT id, rank FROM stock_rank_log WHERE date = ?1")?
            .query_map([&day], |r| Ok((r.get(0)?, r.get(1)?)))?
            .collect::<rusqlite::Result<_>>()?
    };
    let moved: Vec<String> = ids
        .iter()
        .enumerate()
        .filter(|(i, id)| !logged.is_empty() && logged.get(*id) != Some(&(*i as i64 + 1)))
        .map(|(i, id)| format!("{id}：記的是第 {} 名、排名檔第 {} 名", logged.get(id).map_or("—".into(), i64::to_string), i + 1))
        .collect();
    if !moved.is_empty() {
        return Ok(result(name, NOTE, format!("名單和排名檔一樣；但 {day} 的排名後來重算過，和當天先記下的不同（{} 檔）。對答案用先記下的。", moved.len()), moved));
    }
    let different = val(rk.get("different")).unwrap_or(0.0);
    if different > 0.0 {
        return Ok(result(
            name,
            NOTE,
            format!("名單和排名檔一樣；但核心 AI 用的線索有 {different} 格和個股面板不同，通常是面板算好以後資料又更正過，下一次每日更新會重算。"),
            vec![],
        ));
    }
    Ok(result(
        name,
        OK,
        format!(
            "看好、不看好各 {n} 檔就是核心 AI 排名（{day}，{} {} 檔）的前 {n} 名和最後 {n} 名{}{}，機會和個股燈號相同；操作建議的做多、做空直接用這份名單。{}",
            val(rk.get("range")).map_or("選股範圍".into(), |n| format!("成交金額前 {n:.0} 名裡的")),
            ids.len(),
            if kept.is_empty() { String::new() } else { format!("，另外續看 {} 檔（進過名單、還在前 {} 名，照記下來的名次重算一樣）", kept.len(), keep::KEEP) },
            if refs.is_empty() { String::new() } else { format!("，旁邊附上買得到認售權證的參考 {} 檔（照名次另外找一次一樣）", refs.len()) },
            if logged.is_empty() { "這一天的名次沒有記進對帳（下一個交易日開盤後才算的不記）。" } else { "名次已經記下，20 個交易日後對答案。" }
        ),
        vec![],
    ))
}

/// 以前的挑法（2026-12-09 到 12-21 照方向機率；之後只有核心 AI 沒有算出來時才用）：紅色系燈號的股票裡一個月後上漲的機會最高、
/// 綠色系裡下跌的機會最高，各前 10 檔；同分照校正前的原始比例，再照代號。這裡照個股燈號的資料另外排一次，應該完全相同
fn warrant_direction(st: &J, w: &J) -> J {
    let name = LIST_CHECK;
    let dd = w.get("directional");
    if dd.get("rule").str() != Some("方向機率") {
        return result(name, NOTE, "權證資料還是舊的挑法（等今晚的每日更新），沒有檢查。", vec![]);
    }
    if dd.get("light_as_of") != st.get("as_of") {
        return result(
            name,
            BAD,
            format!("權證用的燈號是 {} 的，個股燈號是 {} 的。", py_text(dd.get("light_as_of")), py_text(st.get("as_of"))),
            vec![],
        );
    }
    let mut ups: HashMap<String, (f64, f64)> = HashMap::new();
    let mut side_of: HashMap<String, Option<i32>> = HashMap::new();
    for x in all_stocks(st) {
        let p = x.get("prob");
        if let Some(up) = val(p.get("up"))
            && p.get("up_label").str() == Some("有歷史驗證")
        {
            let raw = val(p.get("up_raw")).unwrap_or(up);
            ups.insert(sid_of(x), (up, raw));
        }
        side_of.insert(sid_of(x), light_side(sval(x.get("light"))));
    }
    let chance = |sid: &str, up: bool, k: usize| -> f64 {
        let v = ups[sid];
        let c = if k == 0 { v.0 } else { v.1 };
        if up { c } else { 1.0 - c }
    };
    let order = |list: &mut Vec<String>, up: bool| {
        list.sort_by(|a, b| {
            let (ra, rb) = (py_round(chance(a, up, 0), 4), py_round(chance(b, up, 0), 4));
            rb.partial_cmp(&ra)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(chance(b, up, 1).partial_cmp(&chance(a, up, 1)).unwrap_or(std::cmp::Ordering::Equal))
                .then(a.cmp(b))
        });
        list.truncate(10);
    };
    let each = dd.get("each");
    let top = dd.get("top").arr();
    let mut bad = Vec::new();
    for (up, side, key) in [(true, "看多", "calls"), (false, "看空", "puts")] {
        let v = if up { 1 } else { -1 };
        let mut want: Vec<String> = each
            .entries()
            .iter()
            .filter(|(sid, e)| e.get(key).truthy() && ups.contains_key(sid) && side_of.get(sid).copied().flatten() == Some(v))
            .map(|(sid, _)| sid.clone())
            .collect();
        order(&mut want, up);
        let got: Vec<String> = top.iter().filter(|c| c.get("side").str() == Some(side)).map(sid_of).collect();
        if got != want {
            bad.push(format!("{side}：權證名單 {}；照方向機率和燈號應該是 {}", or_none(&got), or_none(&want)));
        }
        // 名單上寫的機會就是個股燈號的機會
        for c in top {
            let sid = sid_of(c);
            if c.get("side").str() == Some(side) && ups.contains_key(&sid) {
                let written = val(&get_or(c, "chance", J::Int(-1))).unwrap_or(f64::NAN);
                if (written - chance(&sid, up, 0)).abs() > SAME {
                    bad.push(format!(
                        "{sid} {}：權證寫 {}、個股燈號換算 {}",
                        py_text(&get_or(c, "stock_name", "".into())),
                        pcj(c.get("chance")),
                        pc(Some(chance(&sid, up, 0)))
                    ));
                }
            }
        }
        // 參考（2026-12-15 起）：這一邊的名單是空的才列，灰燈的股票照同樣的排法（不限色系）前 10 檔
        let refs: Vec<String> = dd.get("reference").get(side).arr().iter().map(sid_of).collect();
        let mut want_ref: Vec<String> = Vec::new();
        if want.is_empty() {
            want_ref = each
                .entries()
                .iter()
                .filter(|(sid, e)| e.get(key).truthy() && ups.contains_key(sid) && side_of.get(sid).copied().flatten() == Some(0))
                .map(|(sid, _)| sid.clone())
                .collect();
            order(&mut want_ref, up);
        }
        if refs != want_ref {
            bad.push(format!("{side}的參考（灰燈）：權證寫 {}；應該是 {}", or_none(&refs), or_none(&want_ref)));
        }
    }
    if !bad.is_empty() {
        return result(name, BAD, "方向型權證的股票或機會和照方向機率、燈號重排的不同。", bad);
    }
    let n = top.len();
    let nref: usize = dd.get("reference").entries().iter().map(|(_, v)| v.arr().len()).sum();
    let more = if nref > 0 { format!("一邊是空的，另外列的灰燈參考 {nref} 檔也照同樣的排法重排過，相同。") } else { String::new() };
    result(
        name,
        OK,
        format!(
            "方向型權證 {n} 檔和照一個月的方向機率、燈號重排的完全相同（沒有符合條件權證的股票跳過，權證貴不貴不影響；操作建議的做多、做空直接用這份名單）。{more}"
        ),
        vec![],
    )
}

/// 每檔比較圖上的股票都查得到權證（使用者 2026-12-03 發現奇鋐的權證沒出現）
fn warrant_coverage(st: &J, w: &J) -> J {
    let name = "每檔股票的權證";
    let by = w.get("by_stock");
    if !by.truthy() {
        return result(name, NOTE, "權證資料還沒有每檔股票的清單（要等完整的每日更新跑過一次），沒有檢查。", vec![]);
    }
    let each = w.get("directional").get("each");
    let mut bad = Vec::new();
    for x in all_stocks(st) {
        let sid = sid_of(x);
        if !by.has(&sid) {
            bad.push(format!("{sid} {}：權證資料裡沒有這檔", name_of(x)));
            continue;
        }
        let b = by.get(&sid);
        if b.get("model").truthy() && b.get("counts").get("ok").truthy() && !each.has(&sid) {
            bad.push(format!("{sid} {}：有 {} 檔符合條件，卻沒有前 5 名", name_of(x), py_text(b.get("counts").get("ok"))));
        }
    }
    if !bad.is_empty() {
        return result(name, BAD, "有股票的權證沒有列出來。", bad);
    }
    let stocks = all_stocks(st);
    let n = stocks.len();
    let has: Vec<String> = stocks.iter().map(|x| sid_of(x)).filter(|s| by.get(s).get("total").truthy()).collect();
    let total: i64 = has.iter().map(|s| num(by.get(s).get("total")).unwrap_or(0.0) as i64).sum();
    result(
        name,
        OK,
        format!("比較圖上的 {n} 檔都查得到權證：{} 檔有還在交易的權證（共 {} 檔），{} 檔目前沒有。", has.len(), py_commas(total), n - has.len()),
        vec![],
    )
}

/// 今天要做的事（plan.json）和名單是不是同一份：日期、看好和不看好的 10 檔、買的權證和賣價、每檔的上漲機會
fn todo_list(plan: &J, st: &J, w: &J) -> J {
    let name = "今天要做的事";
    if !plan.truthy() {
        return result(name, NOTE, "還沒有算過（要等完整的每日更新跑過一次），沒有檢查。", vec![]);
    }
    let d = w.get("directional");
    let mut bad = Vec::new();
    if sval(plan.get("as_of")) != sval(w.get("as_of")) {
        bad.push(format!("清單是 {} 的，權證和名單是 {} 的", py_text(plan.get("as_of")), py_text(w.get("as_of"))));
    }
    for (key, from, side, what) in
        [("up", "top", "看多", "看好"), ("down", "top", "看空", "不看好"), ("up_kept", "kept", "看多", "看好續看"), ("down_kept", "kept", "看空", "不看好續看")]
    {
        let a: Vec<String> = plan.get(key).arr().iter().map(py_text).collect();
        let b: Vec<String> = d.get(from).arr().iter().filter(|x| x.get("side").str() == Some(side)).map(sid_of).collect();
        if a != b {
            bad.push(format!("{what}：清單 {}，名單 {}", or_none(&a), or_none(&b)));
        }
    }
    let stocks = plan.get("stocks");
    for x in d.get("top").arr().iter().chain(d.get("kept").arr()) {
        let (sid, call) = (sid_of(x), x.get("side").str() == Some("看多"));
        let leg = |v: &J| (sval(v.get("code")).map(str::to_string), num(v.get("ask")));
        let (a, b) = (leg(stocks.get(&sid).get(if call { "call" } else { "put" })), leg(x.get("leg")));
        if b.0.is_some() && a != b {
            bad.push(format!("{sid} {} 的權證：清單 {:?}，名單 {:?}", name_of(x), a, b));
        }
    }
    let mut n = 0;
    for x in all_stocks(st) {
        let (a, b) = (num(stocks.get(&sid_of(x)).get("up")), num(x.get("prob").get("up")));
        let Some((a, b)) = a.zip(b) else { continue };
        n += 1;
        if (a / 100.0 - b).abs() > SAME + 1e-9 {
            bad.push(format!("{} {} 一個月後上漲的機會：清單 {a}%，燈號 {}", sid_of(x), name_of(x), pc(Some(b))));
        }
    }
    if !bad.is_empty() {
        return result(name, BAD, "清單和名單、燈號不是同一份。", bad);
    }
    result(name, OK, format!("買賣清單和看好、不看好名單、權證分頁是同一份，{n} 檔的上漲機會和燈號一樣。"), vec![])
}

/// e → 燈號的位置（和 Rust 的 next5::light_level、stock_light 相同）
fn level(e: f64) -> usize {
    for (cut, k) in [(0.25, 0), (0.15, 1), (0.05, 2)] {
        if e >= cut {
            return k;
        }
    }
    for (cut, k) in [(-0.05, 3), (-0.15, 4), (-0.25, 5)] {
        if e > cut {
            return k;
        }
    }
    6
}

/// 大盤燈號的未來 30 天（docs/preregistration/market_light_30d.md）和 30 個交易日前說的那一次：每一格的燈號照那一格的機會換算；
/// 第 20 天就是卡片上的一個月內漲、跌超過 8%，兩個數字要相同（那一格的燈號照校正前的數字，所以只比數字）。
/// 過去 60 天的最後一格就是今天的燈號，最近 30 天和 0050 的燈號歷程是同一串；30 個交易日前說的那一次，實際要走到今天
fn ahead_lights(st: &J, tpj: &J, n5: &J, bad: &mut Vec<String>) {
    let want: Vec<i64> = (6..=30).collect();
    for (name, days) in [("未來 30 天", n5.get("ahead").arr()), ("30 天前說的", n5.get("look").get("ahead").arr())] {
        if days.is_empty() {
            continue;
        }
        if days.iter().map(|d| num(d.get("day")).unwrap_or(0.0) as i64).collect::<Vec<_>>() != want {
            bad.push(format!("大盤{name}的燈號不是第 6–30 天各一格"));
            continue;
        }
        for (d, k) in days.iter().zip(&want).filter(|(_, k)| **k != 20) {
            let g = |f: &str| num(d.get(f)).unwrap_or(f64::NAN);
            let e = (g("up") - g("base_up")) - (g("down") - g("base_down"));
            let light = py_text(d.get("light"));
            if LIGHTS[level(e)] != light {
                bad.push(format!("大盤{name}第 {k} 天：機會換算是{}（e = {}），檔案是{light}", LIGHTS[level(e)], py_fixed(e, 3, true)));
            }
        }
    }
    if tpj.get("as_of") == n5.get("as_of")
        && let Some(d) = n5.get("ahead").arr().iter().find(|d| num(d.get("day")) == Some(20.0))
    {
        for (f, w) in [("up", "轉多預警"), ("down", "轉空預警")] {
            let (row, card) = (num(d.get(f)), num(tpj.get("today").get(w)));
            if let (Some(a), Some(b)) = (row, card)
                && (a - b).abs() > SAME
            {
                bad.push(format!("大盤第 20 天的{w}：未來 30 天寫 {}，卡片的一個月是 {}", pc(row), pc(card)));
            }
        }
    }
    let past = n5.get("history").arr();
    if past.last().is_some_and(|d| d.get("light") != n5.get("light")) {
        bad.push("大盤過去這段日子的最後一格不是今天的燈號".into());
    }
    let lh = st.get("light_history");
    // 個股頁的燈號歷程是 30 天，大盤卡片是 60 天：比同樣的那幾天
    let past = &past[past.len().saturating_sub(lh.get("days").arr().len())..];
    let same_days = lh.get("days").arr().iter().eq(past.iter().map(|d| d.get("date")));
    let codes: String = past.iter().map(|d| light_code(sval(d.get("light"))).unwrap_or_else(|| "-".into())).collect();
    if !past.is_empty() && same_days && sval(lh.get("watch").get("0050")).is_some_and(|s| s != codes) {
        bad.push(format!("大盤最近 30 天的燈號（{codes}）和 0050 的燈號歷程（{}）不同", py_text(lh.get("watch").get("0050"))));
    }
    if let Some(last) = n5.get("look").get("actual").arr().last()
        && last.get("date") != n5.get("as_of")
    {
        bad.push(format!("大盤 30 天前說的那一次，實際只走到 {}", py_text(last.get("date"))));
    }
}

/// 大盤過去 60 天的每一格：「大盤當天」就是資料庫裡那天和前一個交易日的收盤比（使用者 2026-12-22 看著格子問
/// 「12/17與12/18實際不是漲的嗎?」，讀的就是那一天自己的漲跌），5 天後的答案也照資料庫核對。舊檔案沒有這些數字時不檢查
fn past_days(con: &Connection, n5: &J, bad: &mut Vec<String>) -> Result<()> {
    let past = n5.get("history").arr();
    if past.iter().all(|d| d.get("moved").is_null()) {
        return Ok(());
    }
    let mut q = con.prepare("SELECT date, close FROM daily_bars WHERE stock_id = 'TAIEX' AND close > 0 AND volume > 0 ORDER BY date DESC LIMIT ?")?;
    let mut bars: Vec<(String, f64)> = q.query_map([past.len() as i64 + 30], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    bars.reverse();
    let change = |a: Option<usize>, b: usize| Some(bars.get(b)?.1 / bars.get(a?)?.1 - 1.0);
    let closes: Vec<f64> = bars.iter().map(|b| b.1).collect();
    for d in past {
        let day = py_text(d.get("date"));
        let Some(i) = bars.iter().position(|b| b.0 == day) else {
            bad.push(format!("大盤過去的日子有 {day}，但資料庫那天沒有收盤"));
            continue;
        };
        for (what, said, real) in [("當天的漲跌", num(d.get("moved")), change(i.checked_sub(1), i)), ("5 個交易日後的漲跌", num(d.get("ret")), change(Some(i), i + 5))] {
            if said.is_some() != real.is_some() || said.zip(real).is_some_and(|(a, b)| (a - b).abs() > 1e-9) {
                bad.push(format!("大盤 {day} {what}：檔案是 {}，照資料庫的收盤是 {}", pc(said), pc(real)));
            }
        }
        // 之後 5 天中間最多漲過、跌過多少（大動用的；以前的檔沒有）
        let real = closes.get(i..=i + 5).map(fincial_features::next5::swings);
        for (k, what) in ["漲", "跌"].iter().enumerate() {
            let said = num(d.get("swung").arr().get(k).unwrap_or(&J::Null));
            let real = real.map(|r| if k == 0 { r.0 } else { r.1 });
            if said.is_some() && said.zip(real).is_none_or(|(a, b)| (a - b).abs() > 1e-9) {
                bad.push(format!("大盤 {day} 之後 5 天中間最多{what}：檔案是 {}，照資料庫的收盤是 {}", pc(said), pc(real)));
            }
        }
    }
    Ok(())
}

/// 燈號只說未來的機會（使用者 2026-12-08 要求）：大盤燈號照 5 天的兩個機會和平常比，個股燈號照一個月後比現在高的機會和平常比
fn future_lights(con: &Connection, st: &J, tpj: &J, n5: &J) -> Result<J> {
    let name = "燈號和機會一致";
    let mut bad = Vec::new();
    let keys = ["up", "down", "base_up", "base_down"];
    let tp_light = sval(tpj.get("light"));
    if n5.get("light").truthy() && keys.iter().all(|k| !n5.get(k).is_null()) {
        let g = |k: &str| num(n5.get(k)).unwrap_or(f64::NAN);
        let e = (g("up") - g("base_up")) - (g("down") - g("base_down"));
        let n5_light = py_text(n5.get("light"));
        if LIGHTS[level(e)] != n5_light {
            bad.push(format!("大盤：5 天的機會換算是{}（e = {}），檔案是{n5_light}", LIGHTS[level(e)], py_fixed(e, 3, true)));
        }
        if tpj.get("light") != n5.get("light") && tpj.get("as_of") == n5.get("as_of") {
            bad.push(format!("大盤燈號卡是{}，5 天的機會是{n5_light}", lname(tp_light)));
        }
        ahead_lights(st, tpj, n5, &mut bad);
        past_days(con, n5, &mut bad)?;
    } else if tpj.get("as_of").truthy() {
        bad.push("大盤沒有燈號（5 天的機會沒有算出來）".into());
    }
    let base = val(st.get("light_base"));
    let mut n = 0;
    for x in all_stocks(st) {
        let p = x.get("prob");
        let want: Option<&str> = if x.get("light_from").str() == Some("TAIEX") {
            let k = num(&get_or(x, "light_k", J::Int(1))).unwrap_or(1.0);
            if k > 0.0 { tp_light } else { tp_light.and_then(flip) }
        } else if x.get("light_from").truthy() {
            // 反向 ETF 照標的反過來（備案）：在「連動的 ETF」檢查
            continue;
        } else if p.get("up_label").str() == Some("有歷史驗證") {
            // 照核心 AI 排名的和照線圖比對的，平常的比例不一樣：每檔寫自己的
            stock_light(val(p.get("up")), val(x.get("light_base")).or(base))
        } else {
            None
        };
        n += 1;
        if sval(x.get("light")) != want || (want.is_none() && !x.get("light").is_null()) {
            bad.push(format!("{} {}：燈號{}，照機會應該是{}", sid_of(x), name_of(x), lname(sval(x.get("light"))), lname(want)));
        }
    }
    if !bad.is_empty() {
        return Ok(result(name, BAD, "燈號和換算用的機會（或過去每天的漲跌）對不上。", bad));
    }
    Ok(result(
        name,
        OK,
        format!(
            "大盤燈號{}和 5 天的機會一致{}；個股和 ETF 共 {n} 檔的燈號都和一個月後上漲、下跌的機會（平常 {}）一致。燈號只說未來的機會，不說過去的走勢。",
            lname(sval(n5.get("light"))),
            if n5.get("ahead").arr().is_empty() { "" } else { "，過去 60 天和未來 30 天的每一格也對得上" },
            both(base)
        ),
        vec![],
    ))
}

/// 燈號歷程（使用者 2026-12-04 要求）：最後一天就是今天的燈號；有每天記錄（light_log）的日子和記錄相同；
/// 標「重算」的日子真的沒有新規則的每天記錄
fn light_history(con: &Connection, st: &J) -> Result<J> {
    let name = "燈號歷程";
    let lh = st.get("light_history");
    let days: Vec<String> = lh.get("days").arr().iter().map(py_text).collect();
    let recon: Vec<bool> = lh.get("recon").arr().iter().map(J::truthy).collect();
    if days.is_empty() {
        return Ok(result(name, NOTE, "還沒有燈號歷程（要等每日更新跑過一次），沒有檢查。", vec![]));
    }
    let last_day = &days[days.len() - 1];
    if st.get("as_of").str() != Some(last_day.as_str()) {
        return Ok(result(name, BAD, format!("燈號歷程到 {last_day}，個股燈號是 {} 的。", py_text(st.get("as_of"))), vec![]));
    }
    let mut seqs: HashMap<String, String> = HashMap::new();
    for (k, v) in lh.get("stocks").entries().iter().chain(lh.get("watch").entries()) {
        seqs.insert(k.clone(), py_text(v));
    }
    let universe: HashSet<String> = st.get("stocks").arr().iter().map(sid_of).collect();
    let mut bad = Vec::new();
    for x in all_stocks(st) {
        let sid = sid_of(x);
        let light = sval(x.get("light"));
        match seqs.get(&sid) {
            None if universe.contains(&sid) => bad.push(format!("{sid} {}：沒有燈號歷程", name_of(x))),
            Some(s) => {
                let lastc = s.chars().last();
                let want = light_code(light).unwrap_or_else(|| "-".into());
                if lastc.map(String::from) != Some(want) {
                    bad.push(format!(
                        "{sid} {}：歷程最後一天是{}，今天是{}",
                        name_of(x),
                        lname(lastc.and_then(code_name)),
                        lname(light)
                    ));
                }
            }
            None => {}
        }
    }
    let marks = vec!["?"; days.len()].join(",");
    let mut log: HashMap<(String, String), String> = HashMap::new();
    let mut q = con.prepare(&format!("SELECT date, id, light FROM light_log WHERE id != 'TAIEX' AND date IN ({marks})"))?;
    for row in q.query_map(rusqlite::params_from_iter(days.iter()), |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))? {
        let (d, i, v) = row?;
        // 2026-12-07 以前的記錄是舊規則的名稱，不比
        if light_code(Some(&v)).is_some() {
            log.insert((d, i), v);
        }
    }
    let mut same = 0i64;
    // 換成照核心 AI 排名的那一天（2026-12-21 的資料）：頁面重算過，當天先記的是以前的算法
    let redone = st.get("light_rule").str() == Some(airank::LIGHT_RULE) && last_day.as_str() < airank::LOGGED_FROM;
    for (sid, s) in lh.get("stocks").entries() {
        let chars: Vec<char> = py_text(s).chars().collect();
        for (k, d) in days.iter().enumerate() {
            let Some(v) = log.get(&(d.clone(), sid.clone())) else { continue };
            if recon.get(k).copied().unwrap_or(false) || (redone && d == last_day) {
                continue;
            }
            let c = chars.get(k).copied();
            if c.map(String::from) != light_code(Some(v)) {
                bad.push(format!("{sid}：{d} 歷程是{}，每天的記錄是{v}", c.and_then(code_name).unwrap_or("沒有")));
            } else {
                same += 1;
            }
        }
    }
    let recon_days: BTreeSet<&String> = days.iter().zip(&recon).filter(|(_, r)| **r).map(|(d, _)| d).collect();
    let fake: BTreeSet<&String> = log.keys().map(|(d, _)| d).filter(|d| recon_days.contains(d)).collect();
    if !fake.is_empty() {
        bad.push(format!("標「重算」的 {} 其實有每天的記錄", fake.iter().map(|d| d.as_str()).collect::<Vec<_>>().join("、")));
    }
    if !bad.is_empty() {
        return Ok(result(name, BAD, "燈號歷程和今天的燈號或每天的記錄不同。", bad));
    }
    Ok(result(
        name,
        OK,
        format!(
            "過去 {} 個交易日（{}～{last_day}）：最後一天和今天的燈號相同；有每天記錄的 {} 個燈號和記錄相同；{} 天是重算的（用當天記錄的機會換算，不寫進每天的記錄）。",
            days.len(),
            days[0],
            py_commas(same),
            recon_days.len()
        ),
        vec![],
    ))
}

/// 接下來 30 天每一天換邊的機會：第 5、20、30 天和頁面上一週、一個月、30 天的機會相同，越後面不會越小
fn turn_curve(st: &J) -> J {
    let name = "接下來 30 天的換邊機會";
    let have: Vec<&J> = st.get("stocks").arr().iter().filter(|x| x.get("prob").get("turn_curve").truthy()).collect();
    if have.is_empty() {
        return result(name, NOTE, "今天沒有接下來 30 天的換邊機會（要等每日更新跑過一次），沒有檢查。", vec![]);
    }
    let mut bad = Vec::new();
    for x in &have {
        let p = x.get("prob");
        let tag = format!("{} {}", sid_of(x), name_of(x));
        let cv: Vec<f64> = p.get("turn_curve").arr().iter().map(|v| num(v).unwrap_or(f64::NAN)).collect();
        if cv.len() != 30 || cv.windows(2).any(|w| w[1] < w[0] - 1e-9) {
            bad.push(format!("{tag}：有 {} 天，或後面的機會比前面小", cv.len()));
            continue;
        }
        for (k, key, nm) in [(5, "turn5", "一週"), (20, "turn", "一個月"), (30, "turn30", "30 天")] {
            if let Some(v) = val(p.get(key))
                && (cv[k - 1] - v).abs() > SAME
            {
                bad.push(format!("{tag}：色塊第 {k} 天 {}，{nm}的機會 {}", pc(Some(cv[k - 1])), pc(Some(v))));
            }
        }
    }
    if !bad.is_empty() {
        return result(name, BAD, "接下來 30 天的色塊和一週、一個月、30 天的機會不同。", bad);
    }
    result(name, OK, format!("{} 檔：色塊的第 5、20、30 天和一週、一個月、30 天的機會相同，越後面不會越小。", have.len()), vec![])
}

/// 到確認轉向的價格還要漲（正）或跌（負）多少
fn need(x: &J) -> Option<f64> {
    let p = x.get("position");
    if p.get("confirm").truthy() && p.get("latest").truthy() {
        Some(num(p.get("confirm"))? / num(p.get("latest"))? - 1.0)
    } else {
        None
    }
}

fn up_down(v: f64) -> &'static str {
    if v > 0.0 { "漲" } else { "跌" }
}

struct Flags {
    worst: &'static str,
    ex: Vec<String>,
}

impl Flags {
    fn flag(&mut self, level: &'static str, text: String) {
        self.worst = worse(self.worst, level);
        self.ex.push(text);
    }
}

/// 沒跟著大盤燈號時（備案）兩檔的燈號、轉向的機會和確認價位。反向 ETF 照標的反過來時三樣都要剛好對上；各自算時只提醒。
/// 回傳這一對是不是照標的反過來
fn light_pair(x: &J, u: &J, sid: &str, base: &str, sign: i32, pair: &str, f: &mut Flags) -> bool {
    let (px, pu) = (x.get("prob"), u.get("prob"));
    let mirrored = sign < 0 && x.get("light_from").str() == Some(base);
    let (sx, su) = (x.get("state"), u.get("state"));
    if sx.truthy() && su.truthy() {
        let (sx, su) = (num(sx).unwrap_or(f64::NAN), num(su).unwrap_or(f64::NAN));
        if (sx > 0.0) != (if sign > 0 { su > 0.0 } else { su < 0.0 }) {
            f.flag(
                if mirrored { BAD } else { NOTE },
                format!(
                    "{pair} 的趨勢{}：{}、{}{}",
                    if sign > 0 { "不同方向" } else { "同方向" },
                    lname(sval(x.get("light"))),
                    lname(sval(u.get("light"))),
                    if mirrored { format!("（{sid} 的燈號應該是 {base} 反過來）") } else { "（各自用自己的價格算多少才算轉向，可能一檔先轉）".into() }
                ),
            );
        }
    }
    let (tx, tu) = (val(px.get("turn")), val(pu.get("turn")));
    if mirrored {
        if let (Some(a), Some(b)) = (tx, tu)
            && (a - b).abs() > SAME
        {
            f.flag(BAD, format!("{pair} 轉向的機會應該相同（{sid} 照 {base} 反過來），頁面是 {}、{}", pc(tx), pc(tu)));
        }
        let (t5x, t5u) = (val(px.get("turn5")), val(pu.get("turn5")));
        if t5x.is_none() != t5u.is_none() || matches!((t5x, t5u), (Some(a), Some(b)) if (a - b).abs() > SAME) {
            f.flag(BAD, format!("{pair} 一週內轉向的機會應該相同（{sid} 照 {base} 反過來），頁面是 {}、{}", pc(t5x), pc(t5u)));
        }
        if let (Some(nx), Some(nu)) = (need(x), need(u))
            && ((1.0 + nx) * (1.0 + nu) - 1.0).abs() > SAME
        {
            f.flag(
                BAD,
                format!(
                    "{pair} 確認轉向的價位對不上：{sid} 要{} {}、{base} 要{} {}（反向應該剛好抵銷）",
                    up_down(nx),
                    py_pct(nx.abs(), 1, false),
                    up_down(nu),
                    py_pct(nu.abs(), 1, false)
                ),
            );
        }
    } else if let (Some(a), Some(b)) = (tx, tu)
        && (a - b).abs() > 0.15
    {
        let how = match (need(x), need(u)) {
            (Some(nx), Some(nu)) => format!(
                "：{sid} 要{}約 {}、{base} 要{}約 {} 才確認轉向",
                up_down(nx),
                py_pct(nx.abs(), 0, false),
                up_down(nu),
                py_pct(nu.abs(), 0, false)
            ),
            _ => String::new(),
        };
        f.flag(
            NOTE,
            format!(
                "{pair} 轉向的機會 {}、{}（ETF 的轉向機會僅供參考）。每天{}方向走，但各自用自己的價格算多少才算轉向{how}，所以會一先一後",
                pc(tx),
                pc(tu),
                if sign > 0 { "同" } else { "反" }
            ),
        );
    }
    mirrored
}

fn linked(st: &J, cc: &J, pt: &J, tpj: &J) -> J {
    let name = "連動的 ETF（0050、00631L、00632R）";
    let mut xs: HashMap<String, &J> = HashMap::new();
    for x in all_stocks(st) {
        xs.insert(sid_of(x), x);
    }
    let charts = cc.get("stocks");
    let mut f = Flags { worst: OK, ex: Vec::new() };
    let (mut checked, mut mirrored_any) = (0, false);
    // 跟著大盤燈號走的 ETF（使用者 2026-12-03 選擇）：燈號、轉向的機會和確認價位都要剛好對上大盤燈號（00632R 反過來）
    let lp = tpj.get("light_position");
    let tp_light = sval(tpj.get("light"));
    let mut followed: Vec<&str> = Vec::new();
    for (sid, k) in MARKET_LINKED {
        let Some(x) = xs.get(sid) else { continue };
        if x.get("light_from").str() != Some("TAIEX") {
            continue;
        }
        checked += 1;
        followed.push(sid);
        let rev = if k < 0 { "反過來的" } else { "" };
        let want = if k > 0 { tp_light } else { tp_light.and_then(flip) };
        let base_state = if tpj.get("base_state").truthy() { num(tpj.get("base_state")).unwrap_or(0.0) } else { 0.0 };
        let want_state = f64::from(if k > 0 { 1 } else { -1 }) * base_state;
        let light = sval(x.get("light"));
        let state_ok = num(x.get("state")).is_some_and(|s| s == want_state);
        if light != want || (want.is_none() && !x.get("light").is_null()) || !state_ok {
            f.flag(
                BAD,
                format!("{sid} 的燈號應該是大盤燈號{rev}{}，頁面是 {}", want.map_or("（大盤燈號沒有資料）".to_string(), String::from), lname(light)),
            );
        }
        let (t, tm) = (val(x.get("prob").get("turn")), val(lp.get("turn")));
        if let (Some(a), Some(b)) = (t, tm)
            && (a - b).abs() > SAME
        {
            f.flag(BAD, format!("{sid} 轉向的機會應該和大盤燈號相同（{}），頁面是 {}", pc(tm), pc(t)));
        }
        let (t5, tm5) = (val(x.get("prob").get("turn5")), val(lp.get("turn5")));
        if let (Some(a), Some(b)) = (t5, tm5)
            && (a - b).abs() > SAME
        {
            f.flag(BAD, format!("{sid} 一週內轉向的機會應該和大盤燈號相同（{}），頁面是 {}", pc(tm5), pc(t5)));
        }
        if let Some(nx) = need(x)
            && lp.get("confirm").truthy()
            && lp.get("latest").truthy()
        {
            let nm = num(lp.get("confirm")).unwrap_or(f64::NAN) / num(lp.get("latest")).unwrap_or(f64::NAN) - 1.0;
            let want_n = (1.0 + nm).powf(f64::from(k)) - 1.0;
            if ((1.0 + nx) / (1.0 + want_n) - 1.0).abs() > SAME {
                f.flag(
                    BAD,
                    format!(
                        "{sid} 確認轉向的價位對不上大盤燈號：加權指數要{} {}，{sid} 應該要{} {}，頁面是{} {}",
                        up_down(nm),
                        py_pct(nm.abs(), 1, false),
                        up_down(want_n),
                        py_pct(want_n.abs(), 1, false),
                        up_down(nx),
                        py_pct(nx.abs(), 1, false)
                    ),
                );
            }
        }
    }
    for (sid, base, sign) in LINKED {
        let (Some(x), Some(u)) = (xs.get(sid), xs.get(base)) else { continue };
        checked += 1;
        let (px, pu) = (x.get("prob"), u.get("prob"));
        let pair = format!("{sid}／{base}");
        if let (Some(ux), Some(uu)) = (val(px.get("up")), val(pu.get("up"))) {
            if sign > 0 && opposite(ux, uu) {
                f.flag(BAD, format!("{pair} 每天同方向走，上漲、下跌的機會卻一個偏漲、一個偏跌：{}、{}", both(Some(ux)), both(Some(uu))));
            } else if sign > 0 && (ux - uu).abs() > 0.10 {
                f.flag(
                    NOTE,
                    format!("{pair} 每天同方向走，上漲、下跌的機會差 {} 個百分點：{}、{}", py_fixed((ux - uu).abs() * 100.0, 0, false), both(Some(ux)), both(Some(uu))),
                );
            } else if sign < 0 {
                let g = charts.get(sid).get("mirror_of").get("gap");
                let gap = if g.truthy() { num(g).unwrap_or(0.0) } else { 0.0 };
                // 沒有數字（NaN）時算 0.01，和 clamp 不一樣
                #[allow(clippy::manual_clamp)]
                let expect = (1.0 - uu - gap).max(0.01).min(0.99);
                if (ux - expect).abs() > 0.02 || (ux > 0.5 && uu > 0.5) {
                    f.flag(
                        BAD,
                        format!("{pair} 每天反方向走，{sid} 上漲、下跌的機會應該約 {}（{base} {} 反過來），頁面是 {}", both(Some(expect)), both(Some(uu)), both(Some(ux))),
                    );
                }
            }
        }
        // 30 天上漲的機會（2026-12-03 起）
        if let (Some(a), Some(b)) = (val(px.get("up30")), val(pu.get("up30"))) {
            if sign > 0 && opposite(a, b) {
                f.flag(BAD, format!("{pair} 每天同方向走，30 天上漲、下跌的機會卻一個偏漲、一個偏跌：{}、{}", both(Some(a)), both(Some(b))));
            } else if sign < 0 && a > 0.5 && b > 0.5 {
                f.flag(BAD, format!("{pair} 每天反方向走，30 天上漲、下跌的機會卻都偏漲：{}、{}", both(Some(a)), both(Some(b))));
            }
        }
        // 兩檔都跟著大盤燈號時，燈號、轉向的機會和確認價位上面已經各自對過大盤燈號
        let (fx, fu) = (followed.contains(&sid), followed.contains(&base));
        if fx != fu {
            f.flag(
                NOTE,
                format!(
                    "{pair} 只有 {} 跟著大盤燈號，{} 沒有（通常是那天沒有價格），兩檔的燈號可能對不上",
                    if fx { sid } else { base },
                    if fx { base } else { sid }
                ),
            );
        } else if !fx {
            mirrored_any = light_pair(x, u, sid, base, sign, &pair, &mut f) || mirrored_any;
        }
        let (sx4, su4) = (charts.get(sid).get("scenarios").arr(), charts.get(base).get("scenarios").arr());
        if sx4.len() == 4 && su4.len() == 4 {
            let reference: Vec<&J> = if sign > 0 { su4.iter().collect() } else { su4.iter().rev().collect() };
            let d = sx4
                .iter()
                .zip(&reference)
                .map(|(a, b)| (num(a.get("p")).unwrap_or(f64::NAN) - num(b.get("p")).unwrap_or(f64::NAN)).abs())
                .fold(f64::NEG_INFINITY, f64::max);
            if sign < 0 && d > SAME {
                f.flag(BAD, format!("{pair} 四種走勢應該是 {base} 反過來，最多差 {} 個百分點", py_fixed(d * 100.0, 0, false)));
            } else if sign > 0 && d > 0.10 {
                f.flag(NOTE, format!("{pair} 四種走勢的機會最多差 {} 個百分點（ETF 的四種走勢僅供參考）", py_fixed(d * 100.0, 0, false)));
            }
        }
    }
    let m = pt.get("direction").get("market").get("20");
    let u0 = xs.get("0050").map(|x| x.get("prob"));
    if let (Some(a), Some(b)) = (val(m.get("up")), u0.and_then(|p| val(p.get("up")))) {
        checked += 1;
        if opposite(a, b) || (a - b).abs() >= 0.15 {
            f.flag(NOTE, format!("大盤一個月後會漲 {}（大盤方向模型）、0050 {}（線圖比對）：0050 跟著大盤走，兩個數字的算法不同", pc(Some(a)), pc(Some(b))));
        }
    }
    if checked == 0 {
        return result(name, NOTE, "沒有資料，沒有檢查。", vec![]);
    }
    if f.worst == OK {
        let how = if followed.len() == MARKET_LINKED.len() {
            "（燈號、確認價位和轉向的機會都跟著大盤燈號，00632R 反過來）"
        } else if mirrored_any {
            "（00632R 的燈號、確認價位和轉向的機會都照 0050 反過來算）"
        } else {
            ""
        };
        return result(name, OK, format!("上漲、下跌的機會（20 天和 30 天）、燈號、四種走勢都合理：00631L 和 0050 同方向，00632R 和 0050 反過來{how}。"), vec![]);
    }
    let detail = if f.worst == NOTE { "連動的 ETF 有數字要注意，見下面。" } else { "連動的 ETF 有互相矛盾的數字。" };
    result(name, f.worst, detail, f.ex)
}

fn ranges(st: &J, cc: &J, pt: &J, w: &J) -> J {
    let name = "機率的範圍";
    let (mut bad, mut n) = (Vec::new(), 0usize);
    let mut chk = |wh: String, v: &J, bad: &mut Vec<String>| {
        if v.is_null() {
            return;
        }
        n += 1;
        match num(v) {
            Some(x) if !x.is_nan() && (0.0..=1.0).contains(&x) => {}
            _ => bad.push(format!("{wh}：{}", py_text(v))),
        }
    };
    for x in all_stocks(st) {
        for k in ["turn", "beat", "up", "extreme", "up_model", "turn_walk", "turn_shape", "turn5", "turn5_walk", "turn5_shape"] {
            chk(format!("個股燈號 {} {k}", sid_of(x)), x.get("prob").get(k), &mut bad);
        }
    }
    for (sid, c) in cc.get("stocks").entries() {
        let scen = c.get("scenarios").arr();
        for sc in scen {
            chk(format!("線圖比對 {sid} {}", py_text(sc.get("name"))), sc.get("p"), &mut bad);
        }
        let ps: Vec<Option<f64>> = scen.iter().map(|sc| num(sc.get("p"))).collect();
        if !ps.is_empty() && ps.iter().all(Option::is_some) {
            let total = ps.iter().fold(0.0, |a, b| a + b.unwrap_or(0.0));
            if (total - 1.0).abs() > 0.01 {
                bad.push(format!("線圖比對 {sid}：四種走勢加起來 {}", py_pct(total, 1, false)));
            }
        }
        let q: Vec<&J> = ["q10", "q25", "q50", "q75", "q90"].iter().map(|k| c.get("band").get(k)).collect();
        if q.iter().all(|v| v.truthy()) {
            let len = q.iter().map(|v| v.arr().len()).min().unwrap_or(0);
            let wrong = (0..len).any(|t| {
                let col: Vec<&J> = q.iter().map(|v| &v.arr()[t]).collect();
                if col.iter().any(|v| v.is_null()) {
                    return false;
                }
                let colf: Vec<f64> = col.iter().map(|v| num(v).unwrap_or(f64::NAN)).collect();
                !colf.windows(2).all(|w| w[0] <= w[1] + 1e-9)
            });
            if wrong {
                bad.push(format!("線圖比對 {sid}：灰色範圍的上下順序錯了"));
            }
        }
        // 虛線（2026-12-15 起照最像的 200 張之後 30 天的走勢畫）：每天上漲虛線不能比下跌虛線低
        let (d25, d75) = (c.get("dash").get("q25"), c.get("dash").get("q75"));
        if d25.truthy() && d75.truthy() {
            let wrong = d25.arr().iter().zip(d75.arr()).any(|(a, b)| match (num(a), num(b)) {
                (Some(a), Some(b)) => a > b + 1e-9,
                _ => false,
            });
            if wrong {
                bad.push(format!("線圖比對 {sid}：虛線的上下順序錯了"));
            }
        }
    }
    let d = pt.get("direction");
    for (h, m) in d.get("market").entries() {
        chk(format!("大盤 {h} 日上漲"), m.get("up"), &mut bad);
    }
    chk("大盤漲超過 3%".into(), d.get("big_up").get("p"), &mut bad);
    chk("大盤大漲".into(), d.get("big_up5").get("p"), &mut bad);
    chk("大盤大跌".into(), d.get("big_down").get("p"), &mut bad);
    for side in ["long", "short", "model_long", "model_short", "model_all"] {
        for it in d.get("stocks").get(side).arr() {
            for k in ["p", "p_up", "p5", "p10"] {
                chk(format!("操作建議 {} {k}", sid_of(it)), it.get(k), &mut bad);
            }
        }
    }
    for c in w.get("directional").get("top").arr() {
        let sid = sid_of(c);
        chk(format!("權證 {sid} 方向"), c.get("p_dir"), &mut bad);
        chk(format!("權證 {sid} 上漲"), c.get("p_up"), &mut bad);
        chk(format!("權證 {sid} 可行機率"), c.get("feasibility"), &mut bad);
        chk(format!("權證 {sid} 賺錢的機會"), c.get("p_win"), &mut bad);
    }
    if n == 0 {
        return result(name, NOTE, "沒有資料，沒有檢查。", vec![]);
    }
    if !bad.is_empty() {
        return result(name, BAD, "有不合理的機率（小於 0%、大於 100%、算不出來，或四種走勢加起來不是 100%）。", bad);
    }
    result(name, OK, format!("{n} 個機率都在 0–100% 之間，每檔的四種走勢加起來都是 100%，灰色範圍上下順序正確。"), vec![])
}

/// 一般股票的灰色範圍 2026-12-15 起用 AI 核心的波動：今天有沒有算出來，畫出來的範圍是不是照資料庫裡 AI 核心的波動畫的
fn ai_band(con: &Connection, st: &J, cc: &J, risk_date: Option<&str>) -> Result<J> {
    let name = "灰色範圍（AI 核心）";
    let mut ai: HashMap<String, Option<f64>> = HashMap::new();
    let mut q = con.prepare(
        "SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'ai_vol_20' AND date = ?1 ORDER BY model_version",
    )?;
    for row in q.query_map([risk_date], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (k, v) = row?;
        ai.insert(k, v);
    }
    let stocks = cc.get("stocks");
    let mut latest: HashMap<String, Option<f64>> = HashMap::new();
    for x in all_stocks(st) {
        latest.insert(sid_of(x), val(x.get("position").get("latest")));
    }
    let pick = |src: &str| -> Vec<String> {
        let mut v: Vec<String> =
            stocks.entries().iter().filter(|(_, c)| c.get("band_source").str() == Some(src)).map(|(s, _)| s.clone()).collect();
        v.sort();
        v
    };
    let (used, fallback) = (pick("AI 核心"), pick("風險模型"));
    let mut bad = Vec::new();
    for sid in &used {
        let v = ai.get(sid).copied().flatten().filter(|v| *v != 0.0);
        let last = latest.get(sid).copied().flatten().filter(|v| *v != 0.0);
        let (Some(v), Some(last)) = (v, last) else {
            bad.push(format!("{sid}：畫了 AI 核心的範圍，但資料庫沒有它今天的波動"));
            continue;
        };
        let want = risk_band(last, v);
        let band = stocks.get(sid).get("band");
        let off = want.entries().iter().any(|(k, wv)| {
            band.get(k).arr().iter().zip(wv.arr()).any(|(a, b)| {
                let b = num(b).unwrap_or(f64::NAN);
                b != 0.0 && !b.is_nan() && (num(a).unwrap_or(f64::NAN) / b - 1.0).abs() > 1e-9
            })
        });
        if off {
            bad.push(format!("{sid}：灰色範圍不是照 AI 核心的波動 {} 畫的", py_pct(v, 1, false)));
        }
    }
    bad.extend(fallback.iter().filter(|s| ai.get(*s).copied().flatten().is_some_and(|v| v != 0.0)).map(|s| format!("{s}：資料庫有 AI 核心今天的波動，灰色範圍卻用了風險模型")));
    if !bad.is_empty() {
        return Ok(result(name, BAD, "畫出來的灰色範圍和資料庫裡 AI 核心的波動對不上。", bad));
    }
    let rd = risk_date.map_or("None".to_string(), String::from);
    if !fallback.is_empty() {
        return Ok(result(
            name,
            NOTE,
            format!("AI 核心今天沒有算出這幾檔（{rd} 有 {} 檔），{} 檔的灰色範圍改用風險模型。", ai.len(), fallback.len()),
            fallback,
        ));
    }
    if used.is_empty() {
        return Ok(result(name, NOTE, "沒有用 AI 核心的灰色範圍，沒有檢查。", vec![]));
    }
    Ok(result(name, OK, format!("{} 檔一般股票的灰色範圍都照 AI 核心的波動畫（{rd}），和資料庫一致。", used.len()), vec![]))
}

/// 每日資料的來源（2026-12-22 起先用證交所、櫃買中心的全市場表格，12-26 起只用授權給政府資料開放平臺的）：有沒有補到最新、
/// 每晚抽 3 檔和 FinMind 比對的結果、沒有授權表格的那幾種傍晚有沒有先拿好。
/// 沒有這個檔（還沒用過官方來源）就沒有這一項
fn official_source(o: &J, as_of: Option<&str>) -> Option<J> {
    let name = "每日資料來源（證交所、櫃買中心）";
    if !o.has("run_at") {
        return None;
    }
    let texts = |v: &J| v.arr().iter().map(py_text).collect::<Vec<_>>();
    let sample = o.get("sample");
    let different = texts(sample.get("different"));
    if !different.is_empty() {
        let why = format!("抽 {} 檔和 FinMind 比對，{} 的資料有 {} 項不一樣（頁面用的是官方的）。", sample.get("stocks").arr().len(), py_text(sample.get("day")), different.len());
        return Some(result(name, BAD, why, different));
    }
    let through = py_text(o.get("through"));
    let notes = texts(o.get("notes"));
    if as_of.is_some_and(|d| d > through.as_str()) {
        return Some(result(name, NOTE, format!("最近一次用官方來源是補到 {through}；之後的每日資料是向 FinMind 逐檔抓的（內容相同，只是比較慢）。"), notes));
    }
    if !notes.is_empty() {
        return Some(result(name, NOTE, "有些資料這次沒有用官方來源，改向 FinMind 逐檔抓（內容相同，只是比較慢）。", notes));
    }
    let checked = match sample.get("same") {
        J::Int(n) => format!("抽 {} 檔和 FinMind 比對，{n} 項都一樣。", sample.get("stocks").arr().len()),
        _ => "這次沒有要補的，所以沒有抽查。".to_string(),
    };
    let early = match o.get("evening").arr().len() {
        0 => String::new(),
        n => format!("，其中 {n} 種傍晚就先拿好了"),
    };
    let what = "日 K、融資融券、本益比，和上櫃的法人、外資持股、借券賣出餘額";
    Some(result(name, OK, format!("{what}用官方授權的全市場表格，補到 {through}；其他的向 FinMind 拿{early}。{checked}"), vec![]))
}

// ---------------------------------------------------------------- 主程式

/// 檢查一次，寫到 out（預設資料庫旁的 consistency.json），回傳寫出的內容
pub fn run(db: &Path, data_dir: &Path, out: &Path) -> Result<J> {
    let r = |f: &str| J::read(&data_dir.join(f));
    let (st, cc, pt, w, tpj, n5, cal) = (r(ST_FILE)?, r(CC_FILE)?, r(PT_FILE)?, r(W_FILE)?, r(TP_FILE)?, r(N5_FILE)?, r(CAL_FILE)?);
    let ck = Checks::read(data_dir)?;
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    // 風險模型的日期（AI 核心的 ai_vol_20、照選擇權價格修正的 opt_vol_20 另外算，不算在內）
    let rdate = |scope: &str| -> Result<Option<String>> {
        Ok(con.query_row("SELECT MAX(date) FROM risk_predictions WHERE scope = ?1 AND metric NOT IN ('ai_vol_20', 'opt_vol_20')", [scope], |r| r.get(0))?)
    };
    let risk = (rdate("market")?, rdate("stock")?);
    // 同一天有幾個模型版本時用最後一個（和個股燈號相同）
    let mut mk: HashMap<String, Option<f64>> = HashMap::new();
    let mut q = con.prepare("SELECT metric, value FROM risk_predictions WHERE scope = 'market' AND date = ?1 ORDER BY model_version")?;
    for row in q.query_map([&risk.0], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (k, v) = row?;
        mk.insert(k, v);
    }
    let mut ext: HashMap<String, Option<f64>> = HashMap::new();
    let mut q = con.prepare(
        "SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'p_extreme_20' AND date = ?1 ORDER BY model_version",
    )?;
    for row in q.query_map([&risk.1], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (k, v) = row?;
        ext.insert(k, v);
    }
    let as_of = [st.get("as_of"), cc.get("as_of"), pt.get("direction").get("date")]
        .into_iter()
        .filter(|v| v.truthy())
        .map(py_text)
        .max();
    let mut checks = vec![
        dates(&st, &cc, &pt, &w, &risk, &tpj, &n5),
        market(&pt, &mk),
        stock_up(&st, &pt),
        stock_beat(&st, &pt, &w),
        stock_extreme(&st, &ext),
        ledger(&con, &st, &cc, &pt, &n5, &ck)?,
        calibration(&con, &st, &cal)?,
        warrant_lights(&st, &w),
        if w.get("directional").get("rule").str() == Some(RULE) { rank_list(&con, &st, &w, &r(RANK_FILE)?)? } else { warrant_direction(&st, &w) },
        warrant_coverage(&st, &w),
        future_lights(&con, &st, &tpj, &n5)?,
        light_history(&con, &st)?,
        turn_curve(&st),
        linked(&st, &cc, &pt, &tpj),
        ranges(&st, &cc, &pt, &w),
        ai_band(&con, &st, &cc, risk.1.as_deref())?,
        todo_list(&r(crate::plan::PLAN_FILE)?, &st, &w),
    ];
    checks.extend(official_source(&r(OFFICIAL_FILE)?, as_of.as_deref()));
    let mut counts = J::obj();
    for k in [OK, NOTE, BAD] {
        counts.set(k, checks.iter().filter(|c| c.get("status").str() == Some(k)).count());
    }
    let mut res = J::obj();
    res.set("as_of", as_of);
    res.set("run_at", chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string());
    res.set("counts", counts);
    res.set("checks", J::Arr(checks));
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, py_dumps(&res, Some(1))).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, out).with_context(|| format!("改不了名 {}", out.display()))?;
    Ok(res)
}

/// 印出來的摘要（和 Python 版一樣）
pub fn report(res: &J) -> Vec<String> {
    let counts: Vec<String> = res.get("counts").entries().iter().map(|(k, v)| format!("{k} {} 項", py_text(v))).collect();
    let mut lines = vec![format!("一致性檢查（{} 的資料）：{}", py_text(res.get("as_of")), counts.join("、"))];
    for c in res.get("checks").arr() {
        lines.push(format!("[{}] {}：{}", py_text(c.get("status")), py_text(c.get("name")), py_text(c.get("detail"))));
        for e in c.get("examples").arr() {
            lines.push(format!("    - {}", py_text(e)));
        }
        if c.get("more").truthy() {
            lines.push(format!("    …還有 {} 個", py_text(c.get("more"))));
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn levels_and_light_codes() {
        assert_eq!(LIGHTS[level(0.25)], "深紅");
        assert_eq!(LIGHTS[level(-0.05)], "淺綠");
        assert_eq!(LIGHTS[level(-0.0499)], "灰");
        assert_eq!(light_code(Some("紅")).as_deref(), Some("2"));
        assert_eq!(code_name('7'), Some("深綠"));
        assert_eq!(code_name('-'), None);
        assert_eq!(light_side(Some("淺紅")), Some(1));
    }

    #[test]
    fn past_and_next_30_days_match_their_chances() {
        let days = |up: f64| -> String {
            let cell = |k: usize| format!(r#"{{"day": {k}, "up": {up}, "down": 0.5, "base_up": 0.1, "base_down": 0.1, "light": "深綠"}}"#);
            (6..=30).map(cell).collect::<Vec<_>>().join(",")
        };
        let next5 = |ahead: &str, last: &str, walked: &str| -> J {
            serde_json::from_str(&format!(
                r#"{{"as_of": "2026-12-21", "light": "灰", "ahead": [{ahead}], "history": [{{"date": "2026-12-18", "light": "紅"}}, {{"date": "2026-12-21", "light": "{last}"}}],
                     "look": {{"ahead": [{ahead}], "actual": [{{"date": "{walked}", "ret": 0.01}}]}}}}"#
            ))
            .unwrap()
        };
        let card: J = serde_json::from_str(r#"{"as_of": "2026-12-21", "today": {"轉多預警": 0.1, "轉空預警": 0.5}}"#).unwrap();
        let st: J = serde_json::from_str(r#"{"light_history": {"days": ["2026-12-18", "2026-12-21"], "watch": {"0050": "24"}}}"#).unwrap();
        let found = |st: &J, n5: &J| {
            let mut bad = Vec::new();
            ahead_lights(st, &card, n5, &mut bad);
            bad
        };
        assert!(found(&st, &next5(&days(0.1), "灰", "2026-12-21")).is_empty(), "{:?}", found(&st, &next5(&days(0.1), "灰", "2026-12-21")));
        // 機會換算出來的燈號不同（第 20 天另外看：和卡片的一個月比）：未來和 30 天前說的各 24 天，加上第 20 天的漲
        let wrong = found(&st, &next5(&days(0.4), "灰", "2026-12-21"));
        assert_eq!((wrong.len(), wrong.iter().filter(|w| w.contains("第 20 天")).count()), (49, 1), "{wrong:?}");
        let other_day = found(&st, &next5(&days(0.1), "紅", "2026-12-18"));
        assert!(other_day.iter().any(|w| w.contains("不是今天的燈號")) && other_day.iter().any(|w| w.contains("0050")) && other_day.iter().any(|w| w.contains("只走到 2026-12-18")));
        assert_eq!(found(&st, &next5("", "灰", "2026-12-21")).len(), 0, "舊的檔案沒有這些欄位時不檢查");
    }

    /// 過去的每一格是那一天自己的漲跌：和資料庫的收盤差一點、少一天都要抓得到
    #[test]
    fn past_cells_are_that_days_own_move() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT, close REAL, volume INTEGER)").unwrap();
        let close = [100.0, 102.0, 101.0, 103.0, 104.0, 100.0, 97.0];
        for (i, c) in close.iter().enumerate() {
            con.execute("INSERT INTO daily_bars VALUES ('TAIEX', ?1, ?2, 1)", (format!("2026-12-{:02}", i + 1), c)).unwrap();
        }
        let day = |i: usize, moved: f64, ret: Option<f64>| {
            let ret = ret.map_or("null".into(), |r| r.to_string());
            format!(r#"{{"date": "2026-12-{:02}", "moved": {moved}, "ret": {ret}}}"#, i + 1)
        };
        let found = |days: &[String]| {
            let mut bad = Vec::new();
            past_days(&con, &serde_json::from_str(&format!(r#"{{"history": [{}]}}"#, days.join(","))).unwrap(), &mut bad).unwrap();
            bad
        };
        // 12-02 漲 2%，5 天後（12-07）跌到 97；12-07 還沒有 5 天後
        let good = [day(1, 102.0 / 100.0 - 1.0, Some(97.0 / 102.0 - 1.0)), day(6, 97.0 / 100.0 - 1.0, None)];
        assert!(found(&good).is_empty(), "{:?}", found(&good));
        // 把 5 天後的漲跌寫成當天的（漲寫成跌），或還沒滿 5 天卻有答案
        let wrong = found(&[day(1, 97.0 / 102.0 - 1.0, Some(97.0 / 102.0 - 1.0)), day(6, 97.0 / 100.0 - 1.0, Some(0.01))]);
        assert!(wrong.len() == 2 && wrong[0].contains("2026-12-02 當天的漲跌") && wrong[1].contains("5 個交易日後"), "{wrong:?}");
        assert!(found(&[day(20, 0.0, None)])[0].contains("沒有收盤"));
        assert!(found(&[r#"{"date": "2026-12-02", "ret": 0.5}"#.into()]).is_empty(), "舊檔案沒有當天的漲跌");
    }

    #[test]
    fn the_official_source_is_reported() {
        let check = |json: &str, as_of: &str| official_source(&serde_json::from_str(json).unwrap(), Some(as_of));
        let status = |c: Option<J>| c.map(|c| (py_text(c.get("status")), py_text(c.get("detail"))));
        assert!(check("{}", "2026-12-22").is_none(), "還沒用過官方來源");
        let good = r#"{"run_at": "2026-12-22 22:31:02", "through": "2026-12-22", "notes": [], "sample": {"day": "2026-12-22", "stocks": ["2330", "2317", "2454"], "same": 21, "different": []}}"#;
        let (s, d) = status(check(good, "2026-12-22")).unwrap();
        assert!(s == OK && d.contains("21 項都一樣"), "{d}");
        assert_eq!(status(check(good, "2026-12-23")).unwrap().0, NOTE, "隔天沒有再用官方來源");
        let slow = good.replace(r#""notes": []"#, r#""notes": ["2026-12-22 融資融券（證交所）：回應 503"]"#);
        assert_eq!(status(check(&slow, "2026-12-22")).unwrap().0, NOTE);
        let early = good.replace(r#""notes": []"#, r#""notes": [], "evening": ["lending", "institutional"]"#);
        assert!(status(check(&early, "2026-12-22")).unwrap().1.contains("其中 2 種傍晚就先拿好了"));
        let wrong = good.replace(r#""different": []"#, r#""different": ["2330 本益比"]"#);
        assert_eq!(status(check(&wrong, "2026-12-22")).unwrap().0, BAD);
        let nothing = r#"{"run_at": "2026-12-22 22:31:02", "through": "2026-12-22", "notes": [], "sample": null}"#;
        assert_eq!(status(check(nothing, "2026-12-22")).unwrap().0, OK);
    }

    /// 核心 AI 的名單：前 10 名、最後 10 名、順序、機會、記下的名次，哪一個對不起來都要抓得到
    #[test]
    fn the_ai_list_is_checked_against_the_ranking() {
        let con = Connection::open_in_memory().unwrap();
        con.execute_batch("CREATE TABLE stock_rank_log (date TEXT, id TEXT, rank INTEGER)").unwrap();
        let parse = |v: serde_json::Value| serde_json::from_str::<J>(&v.to_string()).unwrap();
        let ids: Vec<String> = (0..60).map(|i| format!("{}", 1101 + i)).collect();
        let stocks: Vec<_> = ids.iter().enumerate().map(|(i, id)| serde_json::json!({"stock_id": id, "rank": i + 1, "score": 3.0 - i as f64 / 10.0})).collect();
        let rk = serde_json::json!({"as_of": "2026-12-22", "different": 0, "stocks": stocks});
        // 1101 看好（上漲 60%）、1160 不看好（上漲 58% → 下跌 42%），其他沒有驗證過的機會
        let up = |id: &str, up: f64| serde_json::json!({"stock_id": id, "prob": {"up": up, "up_label": "有歷史驗證"}});
        let st = serde_json::json!({"as_of": "2026-12-22", "stocks": [up("1101", 0.6), up("1160", 0.58)], "watch": []});
        let row = |id: &str, side: &str| {
            serde_json::json!({"stock_id": id, "side": side, "leg": null, "chance": match id { "1101" => Some(0.6), "1160" => Some(0.42), _ => None }})
        };
        let top: Vec<_> = ids[..10].iter().map(|i| row(i, "看多")).chain(ids[50..].iter().rev().map(|i| row(i, "看空"))).collect();
        let w = |top: &[serde_json::Value]| serde_json::json!({"directional": {"rule": RULE, "rank_as_of": "2026-12-22", "light_as_of": "2026-12-22", "top": top}});
        let check = |con: &Connection, w: serde_json::Value, rk: &serde_json::Value| {
            let c = rank_list(con, &parse(st.clone()), &parse(w), &parse(rk.clone())).unwrap();
            (py_text(c.get("status")), py_text(c.get("detail")))
        };
        let (s, d) = check(&con, w(&top), &rk);
        assert!(s == OK && d.contains("沒有記進對帳"), "{s} {d}");
        for (i, id) in ids.iter().enumerate() {
            con.execute("INSERT INTO stock_rank_log VALUES ('2026-12-22', ?1, ?2)", rusqlite::params![id, i as i64 + 1]).unwrap();
        }
        let (s, d) = check(&con, w(&top), &rk);
        assert!(s == OK && d.contains("名次已經記下"), "{s} {d}");
        let mut swapped = top.clone();
        swapped.swap(0, 1);
        assert_eq!(check(&con, w(&swapped), &rk).0, BAD, "順序不同");
        let mut chance = top.clone();
        chance[10]["chance"] = serde_json::json!(0.58);
        assert_eq!(check(&con, w(&chance), &rk).0, BAD, "不看好那邊沒有換成下跌的機會");
        let mut old = w(&top);
        old["directional"]["rank_as_of"] = serde_json::json!("2026-12-21");
        assert_eq!(check(&con, old, &rk).0, BAD, "權證用的是舊的排名");
        con.execute("UPDATE stock_rank_log SET rank = 61 WHERE id = '1105'", []).unwrap();
        assert_eq!(check(&con, w(&top), &rk).0, NOTE, "後來重算過");
        // 名單加緩衝：1101、1102 上一次在名單上，今天第 1、2 名；1111 上一次第 5 名、今天第 11 名（續看）；1112 沒有進過名單
        let before: Vec<&String> = ids[..4].iter().chain([&ids[10]]).chain(&ids[4..10]).chain(&ids[11..]).collect();
        con.execute("DELETE FROM stock_rank_log", []).unwrap();
        for (i, id) in before.iter().enumerate() {
            con.execute("INSERT INTO stock_rank_log VALUES ('2026-12-21', ?1, ?2)", rusqlite::params![id, i as i64 + 1]).unwrap();
        }
        con.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT); INSERT INTO daily_bars VALUES ('TAIEX', '2026-12-21'), ('TAIEX', '2026-12-22')").unwrap();
        let mut rk2 = rk.clone();
        rk2["list_before"] = serde_json::json!("2026-12-21");
        let mut dated = top.clone();
        for c in &mut dated {
            // 1110 上一次是第 11 名，今天新進；其他的都在
            c["since"] = serde_json::json!(if c["stock_id"] == "1110" { "2026-12-22" } else { "2026-12-21" });
        }
        let kept = |id: &str, since: &str| {
            let mut v = w(&dated);
            v["directional"]["kept"] = serde_json::json!([{"stock_id": id, "side": "看多", "leg": null, "chance": null, "since": since}]);
            v
        };
        let (s, d) = check(&con, kept("1111", "2026-12-21"), &rk2);
        assert!(s == OK && d.contains("另外續看 1 檔"), "{s} {d}");
        assert_eq!(check(&con, kept("1112", "2026-12-21"), &rk2).0, BAD, "沒有進過名單的不能續看");
        assert_eq!(check(&con, kept("1111", "2026-12-22"), &rk2).0, BAD, "進名單的日子不對");
        assert_eq!(check(&con, w(&dated), &rk2).0, BAD, "漏了續看的");
        rk2["list_before"] = serde_json::json!(null);
        assert_eq!(check(&con, kept("1111", "2026-12-21"), &rk2).0, BAD, "上一份名單的日子不對");
        // 不看好名單旁邊的參考：1150 灰燈、1149 綠燈但沒有認售權證、1148 和 1146 綠燈又有 → 只能是 1148、1146
        let lit_stock = |id: &str, light: &str, up: f64| serde_json::json!({"stock_id": id, "light": light, "prob": {"up": up, "up_label": "有歷史驗證"}});
        let st3 = serde_json::json!({"as_of": "2026-12-22", "watch": [], "stocks": [up("1101", 0.6), up("1160", 0.58), lit_stock("1150", "灰", 0.5),
            lit_stock("1149", "淺綠", 0.48), lit_stock("1148", "淺綠", 0.47), lit_stock("1146", "綠", 0.49)]});
        let with = |rows: &[(&str, f64)]| {
            let mut v = w(&top);
            v["directional"]["each"] = serde_json::json!({"1150": {"n_puts": 2}, "1149": {"n_puts": 0}, "1148": {"n_puts": 1}, "1146": {"n_puts": 3}, "1160": {"n_puts": 1}});
            v["directional"]["reference"] = serde_json::json!({"看空": rows.iter().map(|(id, p)| serde_json::json!({"stock_id": id, "side": "看空", "chance": p})).collect::<Vec<_>>()});
            let c = rank_list(&con, &parse(st3.clone()), &parse(v), &parse(rk.clone())).unwrap();
            (py_text(c.get("status")), py_text(c.get("detail")))
        };
        con.execute("DELETE FROM stock_rank_log", []).unwrap();
        let (s, d) = with(&[("1148", 1.0 - 0.47), ("1146", 1.0 - 0.49)]);
        assert!(s == OK && d.contains("買得到認售權證的參考 2 檔"), "{s} {d}");
        assert_eq!(with(&[("1146", 1.0 - 0.49), ("1148", 1.0 - 0.47)]).0, BAD, "沒有照名次排");
        assert_eq!(with(&[("1150", 0.5), ("1148", 1.0 - 0.47), ("1146", 1.0 - 0.49)]).0, BAD, "灰燈的不能放");
        assert_eq!(with(&[]).0, BAD, "漏了");
        assert_eq!(with(&[("1148", 0.47), ("1146", 1.0 - 0.49)]).0, BAD, "機會要寫下跌的");
        // 名單不看燈號：紅燈的在不看好名單也不算錯
        let lit = parse(serde_json::json!({"stocks": [{"stock_id": "1160", "light": "紅"}], "watch": []}));
        let c = warrant_lights(&lit, &parse(w(&top)));
        assert!(c.get("status").str() == Some(OK) && py_text(c.get("detail")).contains("不看好的是紅色系 1、灰 0、綠色系 0"), "{}", py_text(c.get("detail")));
    }

    #[test]
    fn ledger_rows_follow_the_direction_file() {
        let d: J = serde_json::from_str(
            r#"{"date": "2026-12-16", "market": {"10": {"up": 0.6}}, "big_up5": {"p": 0.2}, "big_down": {"p": 0.1},
                "stocks": {"horizon": 21, "relative_name": "跑贏加權指數（到下次換股）", "short_base": {"5": 0.5},
                           "model_long": [{"stock_id": "2330", "p": 0.7, "p5": 0.6}], "model_short": [{"stock_id": "2317", "p": 0.4}]}}"#,
        )
        .unwrap();
        let rows = rows_for(&d);
        let kinds: Vec<&str> = rows.iter().map(|r| r.1.as_str()).collect();
        assert_eq!(kinds, ["大盤 10 日上漲", "大盤 10 日大漲 > 5%", "大盤 10 日大跌 < −5%", "個股跑贏加權指數（方向型名單）", "個股 5 日跑贏加權指數（方向型名單）", "個股跑贏加權指數（方向型名單）"]);
        assert!((rows[5].4 - 0.6).abs() < 1e-12, "不看好的記跑贏的機會 = 1 − p");
    }

    #[test]
    fn a_five_percent_rise_is_never_likelier_than_three() {
        let mk = HashMap::from([("p_up3_10".to_string(), Some(0.43))]);
        let say = |up5: f64| {
            let pt: J = serde_json::from_str(&format!(
                r#"{{"direction": {{"big_up": {{"p": 0.43}}, "big_up5": {{"p": {up5}}}, "big_down": {{"p": 0.16}}}}}}"#
            ))
            .unwrap();
            let r = market(&pt, &mk);
            (py_text(r.get("status")), py_text(r.get("detail")))
        };
        let (s, d) = say(0.16);
        assert!(s == OK && d.contains("大漲預警（兩週後漲超過 5%）各頁都是") && d.contains("大跌預警（兩週後跌超過 5%）各頁都是"), "{s} {d}");
        assert_eq!(say(0.5).0, BAD, "漲超過 5% 的一定也漲超過 3%");
        let only: J = serde_json::from_str(r#"{"direction": {"big_up": {"p": 0.43}, "big_down": {"p": 0.16}}}"#).unwrap();
        assert_eq!(py_text(market(&only, &mk).get("status")), NOTE, "少一邊要說");
    }
}

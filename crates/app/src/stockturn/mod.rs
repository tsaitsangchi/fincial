//! 個股轉折（頁面「個股燈號」：每檔的燈號、機會、比較圖、名單、預測對帳）：ml/stock_turning.py 的 Rust 版。
//! 使用者 2026-12-14「把個股轉折改rust」「此系統以rust為主」。分段換：每一段在同一份資料上和 Python 的結果一樣才換
//! （docs/RUST_MIGRATION.md）。
//!
//! - [`frames`]：每檔的指標、轉折、現在的位置、今天的形狀、自己過去最像的兩段。
//! - [`analog`]：形狀比對（最像的 200 個過去例子、灰色範圍、四種走勢、比較圖）。
//! - [`probs`]：每檔的機會（轉折、一週、30 天每一天、上漲）、跟著大盤燈號的 ETF、反向 ETF。
//! - [`pattern`]：價量型態模型（低檔區、高檔區名單與檢驗）、持有期報酬、短期反彈名單。
//! - [`history`]：過去 30 個交易日的燈號與預測與實際對照。
//! - [`ledger`]：預測對帳。
//! - [`pd`]、[`nprng`]、[`json`]：pandas／numpy／scipy 的算法、numpy 的亂數、照順序的 JSON（結果和 Python 相同）。

pub mod airank;
pub mod analog;
pub mod frames;
pub mod history;
pub mod json;
pub mod ledger;
pub mod nprng;
mod nprng_ziggurat;
pub mod pattern;
pub mod pd;
pub mod probs;
pub mod rebound;

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::Connection;

use analog::Library;
use frames::Row;
use json::{jo, J};
use ledger::LedgerRow;
use pattern::Models;
use probs::{Calibration, Checks, Item, INVERSE, LIGHTS, MARKET_LINKED};
use crate::shape;
use crate::stockrank::live::Ranking;

pub const OUT: &str = "stock_turning.json";
pub const CHART_OUT: &str = "chart_compare.json";

/// 選股範圍裡出現過的股票（ml/stock_model.py 的 load_panel：2012-07-01 起的個股面板），照代號排
pub fn panel_ids(conn: &Connection) -> Result<Vec<String>> {
    let ids = conn
        .prepare("SELECT DISTINCT stock_id FROM stock_panel WHERE date >= '2012-07-01' ORDER BY stock_id")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(ids)
}

/// 自選清單（沒有這個資料表就是空的）
pub fn watchlist(conn: &Connection) -> Result<Vec<String>> {
    let has: bool = conn.query_row("SELECT COUNT(*) > 0 FROM sqlite_master WHERE type = 'table' AND name = 'watchlist'", [], |r| r.get(0))?;
    if !has {
        return Ok(Vec::new());
    }
    let ids = conn.prepare("SELECT stock_id FROM watchlist ORDER BY stock_id")?.query_map([], |r| r.get(0))?.collect::<rusqlite::Result<_>>()?;
    Ok(ids)
}

/// 股票名稱（securities）
pub fn names(conn: &Connection) -> Result<HashMap<String, String>> {
    let mut st = conn.prepare("SELECT stock_id, name FROM securities")?;
    let m = st
        .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?
        .collect::<rusqlite::Result<_>>()?;
    Ok(m)
}

/// `out`：寫到這個資料夾（預設資料庫旁）；`dry_run`：不寫資料庫（比對用）
#[derive(Clone, Debug, Default)]
pub struct Opts {
    pub out: Option<PathBuf>,
    pub dry_run: bool,
    /// 今天（決定圖庫要不要重建；預設由呼叫的人給台灣的今天）
    pub today: Option<NaiveDate>,
}

/// 跑完的結果（印出來、比對用）
pub struct Report {
    pub as_of: NaiveDate,
    pub universe: usize,
    pub train: Models,
    pub live: Models,
    pub ledger: Vec<LedgerRow>,
    pub resolved: Vec<ledger::Resolved>,
    pub lights: Vec<(String, String, String, i64)>,
    pub curves: Vec<(String, String, String)>,
    pub lines: Vec<String>,
}

fn new_item(head: J, info: &Item, skip: &[&str]) -> Item {
    let mut j = head;
    for (k, v) in info.j.entries() {
        if !skip.contains(&k.as_str()) {
            j.set(k, v.clone());
        }
    }
    Item { j, ..info.clone() }
}

fn min_max(v: &J) -> J {
    let xs = v.arr();
    let pick = |better: fn(f64, f64) -> bool| -> J {
        let mut best: Option<&J> = None;
        for x in xs {
            if best.is_none_or(|b| better(x.f64().unwrap_or(f64::NAN), b.f64().unwrap_or(f64::NAN))) {
                best = Some(x);
            }
        }
        best.cloned().unwrap_or(J::Null)
    };
    J::Arr(vec![pick(|a, b| a < b), pick(|a, b| a > b)])
}

/// 個股轉折（ml/stock_turning.py 的 main）：寫 stock_turning.json、chart_compare.json，記預測對帳
pub fn run(db: &Path, opts: &Opts) -> Result<Report> {
    let data_dir = db.parent().map_or_else(|| PathBuf::from("."), Path::to_path_buf);
    let out_dir = opts.out.clone().unwrap_or_else(|| data_dir.clone());
    std::fs::create_dir_all(&out_dir)?;
    let today = opts.today.unwrap_or_else(|| chrono::Local::now().date_naive());
    let conn = shape::open(db)?;
    let panel = pattern::Panel::load(&conn)?;
    let names = names(&conn)?;
    let (rows, latest) = frames::frames(db, &panel.ids)?;
    // 核心 AI 排過的（成交金額前 300 名裡，2026-12-23 起）也都有燈號和比較圖；以前沒有進過選股範圍的另外算
    let listed: Vec<String> = Ranking::read(&data_dir)?.filter(|r| r.range.is_some()).map_or(vec![], |r| r.stocks.into_iter().map(|s| s.stock_id).collect());
    let more: Vec<String> = listed.iter().filter(|s| !latest.contains_key(*s)).cloned().collect();
    let (more_rows, latest_more) = frames::frames(db, &more)?;
    let extra: Vec<String> = watchlist(&conn)?.into_iter().filter(|s| !latest.contains_key(s) && !latest_more.contains_key(s)).collect();
    let (_, latest_watch) = frames::frames(db, &extra)?;
    let mut winfo: Vec<(String, Item)> = latest_watch.iter().map(|(s, l)| (s.clone(), Item::from_latest(l))).collect();
    // 0050、00631L、00632R 跟著大盤燈號（00632R 反過來）；沒跟上時反向 ETF 照標的反過來（備案）
    let mk = J::read(&data_dir.join("turning_points.json"))?;
    let mut followed = BTreeSet::new();
    for (sid, k) in MARKET_LINKED {
        if let Some((_, it)) = winfo.iter_mut().find(|(s, _)| s == sid) {
            if probs::follow_market(&conn, sid, it, k, &mk)? {
                followed.insert(sid);
            }
        }
    }
    for (sid, base) in INVERSE {
        let u = winfo
            .iter()
            .find(|(s, _)| s == base)
            .map(|(_, it)| it.j.clone())
            .filter(J::truthy)
            .or_else(|| latest.get(base).map(|l| l.to_j(false)));
        if let (false, Some(u)) = (followed.contains(sid), u.filter(J::truthy)) {
            if let Some((_, it)) = winfo.iter_mut().find(|(s, _)| s == sid) {
                probs::mirror_light(&conn, sid, it, base, &u)?;
            }
        }
    }
    let tro = pattern::taiex_open_tr(&conn)?;
    let allx: Vec<(&String, &Row)> = rows.iter().filter(|(_, r)| r.x.iter().all(|v| !v.is_nan())).map(|(s, r)| (s, r)).collect();
    let labeled: Vec<&Row> = allx.iter().filter(|(_, r)| !r.pos.is_nan()).map(|(_, r)| *r).collect();
    let split = pattern::split();

    // ---------------- 檢驗：2016–2020 訓練，2021 起每月一次
    let train = pattern::fit(&labeled.iter().copied().filter(|r| r.date < split && r.conf.is_some_and(|c| c < split)).collect::<Vec<_>>());
    let test: Vec<(&String, &Row)> = allx.iter().copied().filter(|(_, r)| r.date >= split).collect();
    let ret = pattern::Returns::new(&conn, &panel.ids, &panel.dates)?;
    let mut rng = nprng::Pcg64::new(0);
    let (val, lv, base_beat) = pattern::validate(&train, &test, &panel, &ret, &tro, &mut rng);

    // ---------------- 上線：全部已確認資料重新訓練，產生今天的名單
    let last = allx.iter().map(|(_, r)| r.date).max().context("沒有型態模型的資料")?;
    let live = pattern::fit(&labeled.iter().copied().filter(|r| r.conf.is_some_and(|c| c <= last)).collect::<Vec<_>>());
    let mem = panel.members.get(&last);
    let pt: Vec<(String, f64, f64)> = allx
        .iter()
        .filter(|(s, r)| r.date == last && mem.is_some_and(|m| m.contains(*s)))
        .map(|(s, r)| {
            let (a, b) = live.predict(&r.x);
            ((*s).clone(), a, b)
        })
        .collect();
    let (low, high) = pattern::lists(&pt, &live);
    let name = |s: &str| names.get(s).cloned().unwrap_or_default();
    let pmap: HashMap<&str, (f64, f64)> = pt.iter().map(|(s, a, b)| (s.as_str(), (*a, *b))).collect();
    let item = |s: &String, low: bool| jo! {"stock_id" => s, "name" => name(s), "p" => if low { pmap[s.as_str()].0 } else { pmap[s.as_str()].1 }};
    let empty = Item { j: J::obj(), shape: None, own: Vec::new(), chart_close: None, chart_start: None };
    let mut items: Vec<Item> = pt
        .iter()
        .map(|(s, pl, ph)| {
            let info = latest.get(s).map_or_else(|| empty.clone(), Item::from_latest);
            let mut x = new_item(jo! {"stock_id" => s, "name" => name(s), "p_low" => *pl, "p_high" => *ph}, &info, &[]);
            x.j.set("light", J::Null);
            x
        })
        .collect();
    // 不在選股範圍的：沒有價量型態的低檔區、高檔區（那只在選股範圍檢驗過），其他一樣
    let last_day: HashMap<&str, NaiveDate> = rows.iter().chain(&more_rows).map(|(s, r)| (s.as_str(), r.date)).collect();
    for s in listed.iter().filter(|s| !pmap.contains_key(s.as_str()) && last_day.get(s.as_str()) == Some(&last)) {
        let info = latest.get(s).or_else(|| latest_more.get(s)).map_or_else(|| empty.clone(), Item::from_latest);
        let mut x = new_item(jo! {"stock_id" => s, "name" => name(s), "p_low" => J::Null, "p_high" => J::Null}, &info, &["short"]);
        x.j.set("light", J::Null);
        items.push(x);
    }
    let n_stocks = items.len();
    let shorts: Vec<(String, Vec<(&'static str, f64)>)> =
        pt.iter().filter_map(|(s, _, _)| latest.get(s).map(|l| (s.clone(), l.short.clone()))).collect();
    let rebound = pattern::short_list(&conn, &data_dir, &shorts, &names, last, rebound::Side::Rebound)?;
    let pullback = pattern::short_list(&conn, &data_dir, &shorts, &names, last, rebound::Side::Pullback)?;
    let dm_check = J::read(&data_dir.join("stock_direction_model.json"))?.get("檢驗").clone();
    for (s, info) in &winfo {
        let head = jo! {"stock_id" => s, "name" => name(s), "light" => info.j.get("light")};
        items.push(new_item(head, info, &["short", "light"]));
    }
    let lib = Library::load(db, today)?;
    let ck = Checks::read(&data_dir)?;
    let cal = Calibration::load(&data_dir.join("live_calibration.json"));
    let mut charts = probs::future_probs(&conn, &lib, &ck, &cal, &mut items, &names)?;
    // 核心 AI 排過的股票，上漲的機會照排名（2026-12-22 起；名單和燈號同一把尺）。排名沒有算出來時照舊用線圖比對
    let ai = airank::apply(&conn, &data_dir, last, &cal, &mut items[..n_stocks])?;
    // 燈號：一個月後比現在高的機會和平常比；機會沒有歷史驗證的不給燈號；跟著大盤燈號的 ETF 已經照大盤燈號
    let chart_base = ck.ud.get("平常上漲比例（2016–2020）").clone();
    for x in &mut items {
        if x.j.get("light_from").str() == Some("TAIEX") {
            continue;
        }
        let p = x.j.get("prob");
        let base = if airank::ranked(p) { p.get("up_base").clone() } else { chart_base.clone() };
        let light = if p.get("up_label").str() == Some("有歷史驗證") { probs::stock_light(p.get("up").f64(), base.f64()) } else { None };
        x.j.set("light", light);
        x.j.set("light_base", if light.is_some() { base } else { J::Null });
    }
    let light_base = ai.as_ref().map_or(chart_base, |a| J::Num(a.usual));
    let watch: Vec<Item> = items.split_off(n_stocks);
    let mut stocks = items;
    let order = |x: &Item| x.j.get("light").str().and_then(|l| LIGHTS.iter().position(|k| *k == l)).unwrap_or(LIGHTS.len());
    let up_key = |x: &Item| -x.j.at(&["prob", "up"]).f64().filter(|v| *v != 0.0).unwrap_or(0.0);
    // 機會一樣時照核心 AI 的名次（中間幾組的機會弄平了，名次還是有先後）
    let rank_key = |x: &Item| x.j.at(&["prob", "up_rank"]).f64().unwrap_or(0.0);
    stocks.sort_by(|a, b| {
        order(a)
            .cmp(&order(b))
            .then(up_key(a).partial_cmp(&up_key(b)).unwrap_or(std::cmp::Ordering::Equal))
            .then(rank_key(a).total_cmp(&rank_key(b)))
    });
    let counts = J::Obj(LIGHTS.iter().map(|k| ((*k).to_string(), J::from(stocks.iter().filter(|x| x.j.get("light").str() == Some(k)).count()))).collect());
    for x in &watch {
        if let Some(ch) = charts.get_mut(x.sid()) {
            ch.set("scenario_label", "僅供參考");
        }
    }
    let inside: Vec<&Item> = stocks.iter().filter(|x| pmap.contains_key(x.sid())).collect();
    let breadth = breadth(&conn, &inside, last)?;
    let every: Vec<(&String, &Row)> = allx.iter().copied().chain(more_rows.iter().map(|(s, r)| (s, r))).collect();
    let mut hist = history::light_history(&conn, db, &out_dir, &data_dir, &lib, &every, &stocks, &watch, last)?;
    let shown: Vec<&str> = stocks.iter().chain(&watch).map(Item::sid).collect();
    let moves = history::own_moves(hist.get("days"), &shown, &[&latest, &latest_more, &latest_watch]);
    hist.set("moves", moves);
    let out = jo! {
        "as_of" => last.to_string(), "horizon" => probs::H, "universe" => stocks.len(), "inside" => pt.len(),
        "base" => jo! {"beat" => dm_check.at(&["相對（跑贏大盤）", "訓練期比例"]), "up" => dm_check.at(&["絕對（會漲）", "訓練期比例"])},
        "threshold" => jo! {"低檔" => live.low.q90, "高檔" => live.high.q90},
        "low" => low.iter().map(|s| item(s, true)).collect::<Vec<_>>(), "high" => high.iter().map(|s| item(s, false)).collect::<Vec<_>>(),
        "validation" => val.clone(), "stocks" => J::Arr(stocks.iter().map(|x| x.j.clone()).collect()), "counts" => counts.clone(),
        "light_validation" => lv.clone(), "rebound" => rebound.clone(), "pullback" => pullback.clone(), "light_rule" => if ai.is_some() { airank::LIGHT_RULE } else { "future_up20" }, "light_base" => light_base,
        "light_ai" => ai.as_ref().map(|a| {
            jo! {
                "rank_as_of" => a.as_of.to_string(), "n" => a.n, "from" => airank::LOGGED_FROM,
                "tested" => a.tested.map(|t| {
                    jo! {
                        "from" => i64::from(t.from), "to" => i64::from(t.to), "days" => t.days, "red" => t.red, "green" => t.green,
                        "recent" => i64::from(t.recent), "red_recent" => t.red_recent, "green_recent" => t.green_recent,
                    }
                }),
            }
        }),
        "light_history" => hist, "breadth" => breadth, "watch" => J::Arr(watch.iter().map(|x| x.j.clone()).collect()),
    };
    std::fs::write(out_dir.join(OUT), out.pretty())?;
    let cc = &ck.chart;
    let (r30, sc) = (cc.get("30 日範圍"), cc.get("四種走勢"));
    let sort = J::read(&data_dir.join("chart_sort_compare.json"))?;
    let label = |v: &J| if v.has("判定") { v.get("判定").clone() } else { J::from("僅供參考") };
    let max_gap = sc
        .get("校準（校正後，2021 起）")
        .entries()
        .iter()
        .flat_map(|(_, v)| v.arr().iter().map(|t| (t.arr()[0].f64().unwrap_or(f64::NAN) - t.arr()[1].f64().unwrap_or(f64::NAN)).abs()))
        .fold(None, |m: Option<f64>, v| Some(m.map_or(v, |m| if v > m { v } else { m })));
    let chart_out = jo! {
        "as_of" => last.to_string(), "library" => lib.info(), "range_label" => label(r30), "band_label" => label(&ck.band),
        "band_check" => J::Obj(["10", "20", "30"].iter().map(|d| ((*d).to_string(), ck.band.at(&["各天", d, "涵蓋率（2021 起）"]).clone())).collect()),
        "range_check" => jo! {"coverage" => r30.get("1 涵蓋率（2021 起）"), "calibrated" => r30.get("通過 1"), "better" => r30.get("通過 2"),
                              "p_better" => r30.at(&["2 區間分數（2021 起，兩邊都有的日子）", "P(形狀比對較好)"])},
        "scenario_label" => label(sc),
        "scenario_check" => jo! {"calibrated" => sc.get("校準 ±5 點"), "p_better" => sc.get("P(比平常準)"), "base" => sc.get("平常比例（2016–2020）"),
                                 "max_gap" => max_gap,
                                 "ranges" => J::Obj(sc.get("curves").entries().iter().map(|(k, v)| (k.clone(), min_max(v.get("y")))).collect())},
        "sort_check" => J::Obj(sort.get("結果").entries().iter().map(|(k, v)| (k.clone(), jo! {
            "ex" => v.get("A 前 10 名平均超額"), "hit" => v.get("描述：命中率 A"), "hit_all" => v.get("描述：命中率 全部股票"),
            "p_rand" => v.get("描述：P(A 比隨便挑好)")})).collect()),
        "stocks" => std::mem::take(&mut charts),
    };
    std::fs::write(out_dir.join(CHART_OUT), chart_out.compact())?;
    let charts = chart_out.get("stocks");

    // 預測對帳：成立的名單（機率 = 2021 起的命中率）、短期反彈和漲多拉回名單、頁面上每檔的機會
    let day = last.to_string();
    let mut ledger_rows = Vec::new();
    for (nm, kind, ids, flip) in [("低檔區名單", ledger::KIND_LOW, &low, false), ("高檔區名單", ledger::KIND_HIGH, &high, true)] {
        let v = val.get(nm);
        if v.get("成立").truthy() {
            let hit = v.get("命中率").f64().unwrap_or(f64::NAN);
            for s in ids {
                ledger_rows.push(LedgerRow::new(&day, kind, s, probs::H, if flip { 1.0 - hit } else { hit }, &J::Num(base_beat), &J::Null));
            }
        }
    }
    // 記的都是「跑贏大盤」的機會：拉回的命中率是跑輸，反過來
    for (r, kind, flip) in [(&rebound, ledger::KIND_REBOUND, false), (&pullback, ledger::KIND_PULLBACK, true)] {
        if r.get("adopted").truthy() {
            let of = |k: &str| r.get(k).f64().map_or(f64::NAN, |v| if flip { 1.0 - v } else { v });
            for x in r.get("list").arr() {
                ledger_rows.push(LedgerRow::new(&day, kind, x.get("stock_id").str().unwrap_or(""), 5, of("hit_rate"), &J::Num(of("base")), &J::Null));
            }
        }
    }
    ledger_rows.extend(ledger::chart_rows(&day, &stocks, charts, &ck));
    let lights: Vec<(String, String, String, i64)> = stocks
        .iter()
        .filter_map(|x| {
            let l = x.j.get("light").str()?;
            let st = x.j.get("state").f64().unwrap_or(1.0);
            Some((day.clone(), x.sid().to_string(), l.to_string(), if st > 0.0 { 1 } else { -1 }))
        })
        .collect();
    let curves: Vec<(String, String, String)> = if day.as_str() >= ledger::TURN30_FROM {
        stocks
            .iter()
            .filter(|x| x.j.at(&["prob", "turn_curve"]).truthy())
            .map(|x| (day.clone(), x.sid().to_string(), ledger::curve_text(&x.j.at(&["prob", "turn_curve"]).f64s())))
            .collect()
    } else {
        Vec::new()
    };
    let resolved = if opts.dry_run {
        ledger::resolve_chart(&conn, None)?
    } else {
        let w = Connection::open(db)?;
        w.busy_timeout(std::time::Duration::from_secs(120))?;
        if !ledger_rows.is_empty() {
            ledger::record_rows(&w, &ledger_rows)?;
        }
        let r = ledger::resolve_chart(&w, Some(&w))?;
        ledger::record_lights(&w, &lights)?;
        if !curves.is_empty() {
            ledger::record_curves(&w, &curves)?;
        }
        r
    };
    let mut lines = Vec::new();
    let pct = |v: &J| v.f64().map_or_else(|| "—".to_string(), |x| format!("{:.0}%", x * 100.0));
    let spct = |v: &J| v.f64().map_or_else(|| "—".to_string(), |x| format!("{:+.2}%", x * 100.0));
    lines.push(format!(
        "檢驗 {}～{}，{} 個月；選股範圍跑贏加權指數的平均比例 {}",
        val.get("期間").arr().first().and_then(J::str).unwrap_or(""),
        val.get("期間").arr().get(1).and_then(J::str).unwrap_or(""),
        val.get("月數").f64().unwrap_or(0.0),
        pct(&J::Num(base_beat))
    ));
    for nm in ["低檔區名單", "高檔區名單"] {
        let r = val.get(nm);
        lines.push(format!(
            "  {nm}：{} 筆（每月 {:.1} 檔）、20 日超額 月平均 {}（每筆 {}）、命中 {}、可行機率 {}｜{}",
            r.get("筆數").f64().unwrap_or(0.0),
            r.get("平均每月檔數").f64().unwrap_or(0.0),
            spct(r.get("平均 20 日超額（月平均）")),
            spct(r.get("平均 20 日超額（每筆平均）")),
            pct(r.get("命中率")),
            pct(r.get("可行機率")),
            if r.get("成立").truthy() { "成立" } else { "不成立" }
        ));
    }
    lines.push(format!("今天各燈號股數：{}", counts.compact()));
    let show = |v: &[String], low: bool| v.iter().map(|s| format!("{s} {} {}", name(s), pct(&item(s, low).get("p").clone()))).collect::<Vec<_>>().join("、");
    lines.push(format!("今天（{last}，{} 檔，其中選股範圍 {} 檔）低檔區：{}", stocks.len(), pt.len(), show(&low, true)));
    lines.push(format!("高檔區：{}", show(&high, false)));
    let n_chart = ledger_rows.iter().filter(|r| r.kind == probs::TURN20).count();
    lines.push(format!(
        "預測對帳：{}記錄 {} 筆（其中 {n_chart} 檔的轉折、20 天與 30 天上漲、四種走勢），到期對帳 {} 筆",
        if opts.dry_run { "（試跑，不寫資料庫）" } else { "" },
        ledger_rows.len(),
        resolved.len()
    ));
    Ok(Report { as_of: last, universe: stocks.len(), train, live, ledger: ledger_rows, resolved, lights, curves, lines })
}

/// 所有個股的加權上漲比例（大盤燈號卡片的參考）：權重 = 過去 60 個交易日（不含當天）的平均成交金額
fn breadth(conn: &Connection, stocks: &[&Item], last: NaiveDate) -> Result<J> {
    let from = (last - chrono::Duration::days(150)).to_string();
    let to = last.to_string();
    let mut st = conn.prepare("SELECT turnover FROM daily_bars WHERE stock_id = ? AND date >= ? AND date < ? ORDER BY date")?;
    let (mut w, mut wu, mut up) = (Vec::new(), Vec::new(), Vec::new());
    for x in stocks {
        let u = if x.j.get("state").f64().unwrap_or(1.0) > 0.0 { 1.0 } else { 0.0 };
        up.push(u);
        let v: Vec<f64> = st
            .query_map((x.sid(), &from, &to), |r| r.get::<_, Option<f64>>(0))?
            .map(|r| r.map(|v| v.unwrap_or(f64::NAN)))
            .collect::<rusqlite::Result<_>>()?;
        if v.is_empty() {
            continue;
        }
        let m = pattern::nanmean(&v[v.len().saturating_sub(60)..]);
        if !m.is_nan() {
            w.push(m);
            wu.push(m * u);
        }
    }
    let ws = pd::np_sum(&w);
    Ok(jo! {
        "weighted" => if ws > 0.0 { Some(pd::np_sum(&wu) / ws) } else { None }, "equal" => pd::np_mean(&up),
        "stocks" => up.len(), "up_at" => 0.55, "down_at" => 0.45,
    })
}

//! 換資料來源前的檢查：證交所、櫃買中心的全市場資料，和資料庫裡 FinMind 給的同一天資料逐筆、逐欄比對。
//!
//! 用法：cargo run --release -p fincial-data --example official_check -- <資料庫（用副本）> <官方回應的資料夾>
//! 資料夾底下一天一個資料夾（YYYY-MM-DD），裡面是 tw_price.json、tp_price.json……（檔名見 `file`），缺的跳過。
//! 比的是完全相等（小數也是），不是「差不多」。

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use chrono::NaiveDate;
use fincial_core::{StockSeriesPoint, decimal::to_f64};
use fincial_data::finmind::price_event;
use fincial_data::official::{self, Kind, Market, Row, Table};
use fincial_storage::{SqliteStorage, StockStorage, Storage};

fn file(k: Kind, m: Market) -> String {
    let name = match k {
        Kind::Price => "price",
        Kind::Institutional => "inst",
        Kind::Margin => "margin",
        Kind::Valuation => "per",
        Kind::Shareholding => "qfii",
        Kind::SblBalance => "sbl",
        Kind::DayTrading => "dt",
    };
    format!("{}_{name}.json", if m == Market::Twse { "tw" } else { "tp" })
}

#[derive(Default)]
struct Tally {
    same: usize,
    /// 不一樣的（欄位 → 例子）
    diff: BTreeMap<&'static str, Vec<String>>,
    /// 資料庫有、官方沒有
    only_db: Vec<String>,
    /// 官方有、資料庫沒有（只看那幾天資料庫有同步這一種的股票）
    only_official: usize,
}

impl Tally {
    fn row(&mut self, who: &str, fields: &[(&'static str, f64, f64)]) {
        let mut ok = true;
        for (name, official, db) in fields {
            if official.to_bits() != db.to_bits() && official != db {
                ok = false;
                self.diff.entry(name).or_default().push(format!("{who} 官方 {official}、資料庫 {db}"));
            }
        }
        self.same += usize::from(ok);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [db, dir] = args.as_slice() else { panic!("用法：official_check <資料庫副本> <資料夾>") };
    let dir = Path::new(dir);
    let store = SqliteStorage::open(db).expect("開資料庫");
    let mut days: Vec<NaiveDate> = std::fs::read_dir(dir).expect("資料夾").flatten().filter_map(|e| e.file_name().to_str()?.parse().ok()).collect();
    days.sort();
    let (Some(&lo), Some(&hi)) = (days.first(), days.last()) else { panic!("沒有資料") };
    let mut ids: BTreeSet<String> = store.securities().unwrap().into_iter().map(|s| s.stock_id).collect();
    ids.extend(store.delistings().unwrap().into_iter().map(|d| d.stock_id));

    // 官方：種類 → 日期 → 股票 → 資料
    let mut web: BTreeMap<Kind, BTreeMap<NaiveDate, Table>> = BTreeMap::new();
    let mut fewest: BTreeMap<(Kind, Market), usize> = BTreeMap::new();
    let mut lending = BTreeMap::new();
    let (mut parsed, mut bad) = (0, Vec::new());
    let read = |p: &Path| std::fs::read(p).ok().and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok());
    for &d in &days {
        for k in Kind::ALL {
            let mut both = Vec::new();
            for m in Market::ALL {
                let Some(v) = read(&dir.join(d.to_string()).join(file(k, m))) else { continue };
                match official::parse(k, m, d, &v, &|_| true) {
                    Ok(Some(t)) => {
                        parsed += 1;
                        let n = t.keys().filter(|s| fincial_data::stock::is_common_stock_id(s)).count();
                        let e = fewest.entry((k, m)).or_insert(n);
                        *e = (*e).min(n);
                        both.push(t);
                    }
                    Ok(None) => bad.push(format!("{d} {}：沒有資料", file(k, m))),
                    Err(e) => bad.push(format!("{d} {}：{e}", file(k, m))),
                }
            }
            if both.len() == 2 {
                web.entry(k).or_default().insert(d, both.into_iter().flatten().collect());
            }
        }
        if let Some(v) = read(&dir.join(d.to_string()).join("tw_lend.json")) {
            match official::parse_lending(&v, &|_| true) {
                Ok(l) => {
                    parsed += 1;
                    lending.insert(d, l);
                }
                Err(e) => bad.push(format!("{d} tw_lend.json：{e}")),
            }
        }
    }
    println!("{} 天（{lo}～{hi}），讀懂 {parsed} 份官方回應；讀不懂 {} 份 {:?}", days.len(), bad.len(), bad.iter().take(6).collect::<Vec<_>>());
    println!("每種最少幾檔 4 碼股票：{}", fewest.iter().map(|((k, m), n)| format!("{}{} {n}", m.label(), k.dataset().label())).collect::<Vec<_>>().join("、"));

    let mut tally: BTreeMap<&'static str, Tally> = BTreeMap::new();
    let mut marked: BTreeSet<(String, NaiveDate)> = BTreeSet::new();
    let mut gaps: BTreeSet<(String, NaiveDate)> = BTreeSet::new();
    let mut real: BTreeMap<(String, NaiveDate), String> = BTreeMap::new();
    let mut synced: BTreeMap<String, NaiveDate> = BTreeMap::new();
    let mut extra: Vec<String> = Vec::new();
    let empty = Table::new();
    for id in &ids {
        let at = |k: Kind, d: &NaiveDate| web.get(&k).and_then(|m| m.get(d)).unwrap_or(&empty).get(id.as_str());
        let has = |k: Kind, d: &NaiveDate| web.get(&k).is_some_and(|m| m.contains_key(d));
        // 日 K
        let bars = store.daily_bars(id, lo.checked_sub_days(chrono::Days::new(20)), Some(hi)).unwrap();
        for (i, b) in bars.iter().enumerate().filter(|(_, b)| has(Kind::Price, &b.date)) {
            let t = tally.entry(Kind::Price.dataset().label()).or_default();
            let who = format!("{id} {}", b.date);
            let Some(Row::Price { bar, change }) = at(Kind::Price, &b.date) else {
                t.only_db.push(who);
                continue;
            };
            t.row(&who, &[
                ("開", to_f64(bar.open), to_f64(b.open)),
                ("高", to_f64(bar.high), to_f64(b.high)),
                ("低", to_f64(bar.low), to_f64(b.low)),
                ("收", to_f64(bar.close), to_f64(b.close)),
                ("股數", bar.volume as f64, b.volume as f64),
                ("金額", bar.turnover as f64, b.turnover as f64),
                ("筆數", bar.trades as f64, b.trades as f64),
            ]);
            if change.is_none() {
                marked.insert((id.clone(), b.date));
            } else if i > 0 && price_event(to_f64(bars[i - 1].close), to_f64(bar.close), change.unwrap_or(0.0)) {
                gaps.insert((id.clone(), b.date));
            }
        }
        // 官方有、資料庫沒有的日 K（只看資料庫前後都有的日子：同步過卻少了那天）
        if let (Some(first), Some(last)) = (bars.first(), bars.last()) {
            let have: BTreeSet<NaiveDate> = bars.iter().map(|b| b.date).collect();
            for (d, t) in web.get(&Kind::Price).into_iter().flatten().filter(|(d, _)| **d > first.date && **d < last.date && !have.contains(d)) {
                if let Some(Row::Price { bar, .. }) = t.get(id.as_str()) {
                    extra.push(format!("{id} {d} 收 {} 量 {}", bar.close, bar.volume));
                }
            }
        }
        // 除權息、減資、分割：官方的漲跌欄看不看得出來（前一天和當天都有成交的才算）
        let dates = store.dividend_events(id).unwrap().into_iter().map(|e| (e.date, "除權息".to_string())).chain(store.corporate_actions(id).unwrap().into_iter().map(|a| (a.date, format!("{:?}", a.kind))));
        for (d, kind) in dates.filter(|(d, _)| has(Kind::Price, d)) {
            if bars.iter().position(|b| b.date == d).is_some_and(|i| i > 0 && bars[i].volume > 0 && bars[i - 1].volume > 0) {
                real.insert((id.clone(), d), kind);
            }
        }
        // 除權息同步到哪天（用來分辨「官方有記號、資料庫沒有」是沒同步還是真的多出來）
        if let Some(d) = store.last_synced(fincial_data::finmind::DATASET_DIVIDEND_RESULT, id).unwrap() {
            synced.insert(id.clone(), d);
        }
        // 法人
        let mut by: BTreeMap<NaiveDate, BTreeMap<String, (i64, i64)>> = BTreeMap::new();
        for x in store.stock_institutional(id, Some(lo), Some(hi)).unwrap() {
            by.entry(x.date).or_default().insert(x.investor, (x.buy, x.sell));
        }
        for (d, db) in by.iter().filter(|(d, _)| has(Kind::Institutional, d)) {
            let t = tally.entry(Kind::Institutional.dataset().label()).or_default();
            let who = format!("{id} {d}");
            let Some(Row::Institutional(v)) = at(Kind::Institutional, d) else {
                t.only_db.push(who);
                continue;
            };
            let web: BTreeMap<&str, (i64, i64)> = v.iter().map(|x| (x.investor.as_str(), (x.buy, x.sell))).collect();
            let get = |m: Option<&(i64, i64)>| m.map_or((f64::NAN, f64::NAN), |x| (x.0 as f64, x.1 as f64));
            let mut f = Vec::new();
            for name in ["Foreign_Investor", "Foreign_Dealer_Self", "Investment_Trust", "Dealer_self", "Dealer_Hedging"] {
                let (a, b) = (get(web.get(name)), get(db.get(name)));
                f.push(("買", a.0, b.0));
                f.push(("賣", a.1, b.1));
            }
            t.row(&who, &f);
        }
        let margin = store.stock_margin(id, Some(lo), Some(hi)).unwrap();
        for b in margin.iter().filter(|b| has(Kind::Margin, &b.date)) {
            let t = tally.entry(Kind::Margin.dataset().label()).or_default();
            let who = format!("{id} {}", b.date);
            let Some(Row::Margin(a)) = at(Kind::Margin, &b.date) else {
                t.only_db.push(who);
                continue;
            };
            t.row(&who, &[
                ("資買", a.margin_buy as f64, b.margin_buy as f64),
                ("資賣", a.margin_sell as f64, b.margin_sell as f64),
                ("現償", a.margin_cash_repay as f64, b.margin_cash_repay as f64),
                ("資餘額", a.margin_balance as f64, b.margin_balance as f64),
                ("資限額", a.margin_limit as f64, b.margin_limit as f64),
                ("券買", a.short_buy as f64, b.short_buy as f64),
                ("券賣", a.short_sell as f64, b.short_sell as f64),
                ("券償", a.short_cash_repay as f64, b.short_cash_repay as f64),
                ("券餘額", a.short_balance as f64, b.short_balance as f64),
                ("券限額", a.short_limit as f64, b.short_limit as f64),
                ("互抵", a.offset as f64, b.offset as f64),
            ]);
        }
        let value = store.stock_valuation(id, Some(lo), Some(hi)).unwrap();
        for b in value.iter().filter(|b| has(Kind::Valuation, &b.date)) {
            let t = tally.entry(Kind::Valuation.dataset().label()).or_default();
            let who = format!("{id} {}", b.date);
            let Some(Row::Valuation(a)) = at(Kind::Valuation, &b.date) else {
                t.only_db.push(who);
                continue;
            };
            t.row(&who, &[("本益比", a.per, b.per), ("淨值比", a.pbr, b.pbr), ("殖利率", a.dividend_yield, b.dividend_yield)]);
        }
        let hold = store.stock_shareholding(id, Some(lo), Some(hi)).unwrap();
        for b in hold.iter().filter(|b| has(Kind::Shareholding, &b.date)) {
            let t = tally.entry(Kind::Shareholding.dataset().label()).or_default();
            let who = format!("{id} {}", b.date);
            let Some(Row::Shareholding(a)) = at(Kind::Shareholding, &b.date) else {
                t.only_db.push(who);
                continue;
            };
            t.row(&who, &[
                ("持有股數", a.foreign_shares as f64, b.foreign_shares as f64),
                ("比率", a.foreign_ratio, b.foreign_ratio),
                ("發行股數", a.shares_issued as f64, b.shares_issued as f64),
                ("上限", a.foreign_limit_ratio, b.foreign_limit_ratio),
            ]);
        }
        if value.is_empty() && margin.is_empty() {
            continue; // 沒有同步過明細的股票，不用查序列
        }
        let series = |prefix: &str| {
            let mut by: BTreeMap<NaiveDate, BTreeMap<String, f64>> = BTreeMap::new();
            for p in store.stock_series(id, prefix).unwrap().into_iter().filter(|p| p.date >= lo && p.date <= hi) {
                by.entry(p.date).or_default().insert(p.series, p.value);
            }
            by
        };
        let points = |v: &[StockSeriesPoint]| v.iter().map(|p| (p.series.clone(), p.value)).collect::<BTreeMap<_, _>>();
        let sbl = series("sbl");
        for (d, db) in sbl.iter().filter(|(d, _)| has(Kind::SblBalance, d)) {
            let t = tally.entry("借券賣出餘額").or_default();
            let who = format!("{id} {d}");
            let Some(Row::Series(v)) = at(Kind::SblBalance, d) else {
                t.only_db.push(who);
                continue;
            };
            let web = points(v);
            let f: Vec<(&'static str, f64, f64)> = [("當日賣出", "sbl:SBLShortSalesShortSales"), ("當日還券", "sbl:SBLShortSalesReturns"), ("當日餘額", "sbl:SBLShortSalesCurrentDayBalance"), ("可賣出限額", "sbl:SBLShortSalesQuota")]
                .iter()
                .map(|(n, k)| (*n, web.get(*k).copied().unwrap_or(f64::NAN), db.get(*k).copied().unwrap_or(f64::NAN)))
                .collect();
            t.row(&who, &f);
        }
        let dt = series("dt");
        for (d, db) in dt.iter().filter(|(d, _)| has(Kind::DayTrading, d)) {
            let t = tally.entry("當沖").or_default();
            let who = format!("{id} {d}");
            let Some(Row::Series(v)) = at(Kind::DayTrading, d) else {
                t.only_db.push(who);
                continue;
            };
            let web = points(v);
            let f: Vec<(&'static str, f64, f64)> = [("股數", "dt:Volume"), ("買進金額", "dt:BuyAmount"), ("賣出金額", "dt:SellAmount")]
                .iter()
                .map(|(n, k)| (*n, web.get(*k).copied().unwrap_or(f64::NAN), db.get(*k).copied().unwrap_or(f64::NAN)))
                .collect();
            t.row(&who, &f);
        }
        // 官方有、FinMind 沒有的（只看前後都有當沖資料的日子）
        if let (Some(first), Some(last)) = (dt.keys().next(), dt.keys().last()) {
            let n = web.get(&Kind::DayTrading).into_iter().flatten().filter(|(d, t)| *d > first && *d < last && !dt.contains_key(d) && t.contains_key(id.as_str())).count();
            tally.entry("當沖").or_default().only_official += n;
        }
        let lend = series("lend");
        for (d, all) in &lending {
            let (web, db) = (all.stocks.get(id.as_str()).and_then(|m| m.get(d)), lend.get(d));
            let t = tally.entry("借券成交").or_default();
            let who = format!("{id} {d}");
            match (web, db) {
                (Some(v), Some(db)) => {
                    let web = points(v);
                    let f: Vec<(&'static str, f64, f64)> = [("量", "lend:volume"), ("筆數", "lend:trades"), ("費率", "lend:fee_rate")]
                        .iter()
                        .map(|(n, k)| (*n, web.get(*k).copied().unwrap_or(f64::NAN), db.get(*k).copied().unwrap_or(f64::NAN)))
                        .collect();
                    t.row(&who, &f);
                }
                (None, Some(_)) => t.only_db.push(who),
                // 那天有同步這一檔的其他資料，FinMind 卻沒有借券成交
                (Some(_), None) if sbl.contains_key(d) => t.only_official += 1,
                _ => {}
            }
        }
    }
    for (name, t) in &tally {
        let differ: usize = t.diff.values().map(Vec::len).sum();
        println!("== {name}：完全一樣 {} 筆；有欄位不同 {differ} 處；資料庫有、官方沒有 {}；官方有、資料庫沒有 {}", t.same, t.only_db.len(), t.only_official);
        for (f, v) in &t.diff {
            println!("   {f}：{} 處，例如 {}", v.len(), v.iter().take(4).cloned().collect::<Vec<_>>().join("｜"));
        }
        if !t.only_db.is_empty() {
            println!("   官方沒有的例子：{}", t.only_db.iter().take(8).cloned().collect::<Vec<_>>().join("、"));
        }
    }
    println!("== 日 K：同步過的股票裡，官方有、資料庫少了那天的 {} 筆 {:?}", extra.len(), extra.iter().take(6).collect::<Vec<_>>());
    let mut kinds: BTreeMap<&str, (usize, usize, usize, Vec<String>)> = BTreeMap::new();
    for (k, kind) in &real {
        let e = kinds.entry(kind.as_str()).or_default();
        e.0 += 1;
        if marked.contains(k) {
            e.1 += 1;
        } else if gaps.contains(k) {
            e.2 += 1;
        } else {
            e.3.push(format!("{} {}", k.0, k.1));
        }
    }
    for (kind, (n, m, g, none)) in kinds {
        println!("== {kind}：資料庫記了 {n} 個；官方有不比價的記號 {m} 個、沒有記號但參考價對不上 {g} 個；都看不出來 {none:?}");
    }
    // 除權息之後還有同步過的股票：官方有記號、資料庫卻沒有
    let odd: Vec<String> = marked.iter().chain(&gaps).filter(|k| !real.contains_key(*k) && synced.get(&k.0).is_some_and(|d| *d > k.1)).map(|k| format!("{} {}", k.0, k.1)).collect();
    println!("== 官方有記號、資料庫沒有事件：有同步除權息的股票 {} 個 {:?}；其他 {} 個是沒有同步除權息的股票", odd.len(), odd.iter().take(8).collect::<Vec<_>>(), marked.iter().chain(&gaps).filter(|k| !real.contains_key(*k)).count() - odd.len());
}

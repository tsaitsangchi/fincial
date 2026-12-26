//! 換資料來源前的檢查：證交所、櫃買中心授權給政府資料開放平臺的全市場表格，和資料庫裡同一天的資料逐筆、逐欄比對。
//!
//! 用法：cargo run --release -p fincial-data --example official_check -- <資料庫（用副本）> <存下來的表格的資料夾>
//! 資料夾裡是 tw_price.csv、tp_price.csv……（檔名見 `file`），缺的跳過；上市融資融券的檔名要保留日期（MI_MARGN_ALL_20261224.csv）。
//! 比的是完全相等（小數也是），不是「差不多」。

use std::collections::BTreeMap;
use std::path::Path;

use chrono::NaiveDate;
use fincial_core::{StockInstitutional, StockSeriesPoint};
use fincial_data::official::{self, Kind, Market, Page, Row};
use fincial_data::stock_series::SBL_BALANCE;
use fincial_storage::{SqliteStorage, StockStorage, Storage};

fn file(k: Kind, m: Market) -> String {
    let name = match k {
        Kind::Price => "price",
        Kind::Institutional => "inst",
        Kind::Margin => "margin",
        Kind::Valuation => "per",
        Kind::Shareholding => "qfii",
        Kind::SblBalance => "sbl",
    };
    format!("{}_{name}.csv", if m == Market::Twse { "tw" } else { "tp" })
}

/// 資料庫裡那一檔那一天有的話，和表格的一樣嗎
fn same(store: &SqliteStorage, id: &str, day: NaiveDate, row: &Row) -> Option<bool> {
    let (a, b) = (Some(day), Some(day));
    fn one<T: PartialEq>(db: Vec<T>, web: &T) -> Option<bool> {
        db.first().map(|x| x == web)
    }
    match row {
        Row::Price { bar, .. } => one(store.daily_bars(id, a, b).unwrap(), bar),
        Row::Margin(x) => one(store.stock_margin(id, a, b).unwrap(), x),
        Row::Valuation(x) => one(store.stock_valuation(id, a, b).unwrap(), x),
        Row::Shareholding(x) => one(store.stock_shareholding(id, a, b).unwrap(), x),
        Row::Institutional(v) => {
            let map = |v: &[StockInstitutional]| v.iter().map(|x| (x.investor.clone(), (x.buy, x.sell))).collect::<BTreeMap<_, _>>();
            let db = store.stock_institutional(id, a, b).unwrap();
            (!db.is_empty()).then(|| map(&db) == map(v))
        }
        Row::Series(v) => {
            let map = |v: &[StockSeriesPoint]| v.iter().filter(|p| p.date == day).map(|p| (p.series.clone(), p.value.to_bits())).collect::<BTreeMap<_, _>>();
            let db = map(&store.stock_series(id, SBL_BALANCE.prefix).unwrap());
            (!db.is_empty()).then(|| db == map(v))
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [db, dir] = args.as_slice() else { panic!("用法：official_check <資料庫副本> <資料夾>") };
    let store = SqliteStorage::open(db).expect("開資料庫");
    let files: Vec<String> = std::fs::read_dir(dir).expect("資料夾").flatten().filter_map(|e| e.file_name().into_string().ok()).collect();
    for k in Kind::ALL {
        for m in Market::ALL.into_iter().filter(|m| official::url(k, *m).is_some()) {
            let (want, dated) = (file(k, m), (k, m) == (Kind::Margin, Market::Twse));
            let Some(name) = files.iter().find(|f| **f == want || (dated && f.starts_with("MI_MARGN_"))) else { continue };
            let page = Page { file: name.clone(), body: std::fs::read_to_string(Path::new(dir).join(name)).expect("讀檔") };
            let what = format!("{}{}", m.label(), k.dataset().label());
            match official::parse(k, m, &page, &|_| true) {
                Err(e) => println!("{what}：讀不懂：{e}"),
                Ok((day, t)) => {
                    let got: Vec<(&String, bool)> = t.iter().filter_map(|(id, row)| Some((id, same(&store, id, day, row)?))).collect();
                    let wrong: Vec<&String> = got.iter().filter(|x| !x.1).map(|x| x.0).collect();
                    println!("{what}（{day}）：表格 {} 檔，資料庫也有的 {} 檔，一樣 {}、不一樣 {} {:?}", t.len(), got.len(), got.len() - wrong.len(), wrong.len(), &wrong[..wrong.len().min(10)]);
                }
            }
        }
    }
}

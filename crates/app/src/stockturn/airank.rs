//! 個股「一個月後、30 個交易日後比現在高的機會」照核心 AI 的排名（docs/preregistration/stock_light_rank.md）。
//!
//! 使用者 2026-12-22 問「為什麼不看好不是綠燈?」：名單是核心 AI 排的，燈號只看這檔自己的線圖，兩把尺。
//! 檢驗通過後換成同一把：核心 AI 排過的股票，機會照名次換算（crate::stockrank::live::Places，每晚的 `stock-rank` 先算好），
//! 燈號照它亮，所以看好的是紅色系、不看好的是綠色系。線圖比對的機會留在 `up_chart`、`up30_chart`，照舊記進預測對帳，
//! 以後可以比哪一種準。沒有排的（自選清單、剛上市的）和排名沒有算出來的日子，照舊用線圖比對。

use std::collections::HashMap;
use std::path::Path;

use anyhow::Result;
use chrono::NaiveDate;
use rusqlite::Connection;

use super::json::{jo, J};
use super::probs::{Calibration, Item};
use crate::stockrank::live::{LightTested, Ranked, Ranking};

/// 預測對帳的項目
pub const UP20: &str = "個股 20 日後上漲（核心 AI 的排名，全部股票）";
pub const UP30: &str = "個股 30 日後上漲（核心 AI 的排名，全部股票）";
/// 從這一天的資料開始記（那天以前的機會是後來才算的）
pub const LOGGED_FROM: &str = "2026-12-22";
/// `prob.up_by`：這檔的機會是誰算的
pub const BY: &str = "核心 AI";
/// `light_rule`：燈號的算法
pub const LIGHT_RULE: &str = "ai_rank20";
const VERIFIED: &str = "有歷史驗證";

/// 用了哪一天的排名、平常的比例
pub struct Used {
    pub as_of: NaiveDate,
    pub n: usize,
    pub usual: f64,
    pub tested: Option<LightTested>,
}

/// 排過的股票，把 `prob` 的上漲機會換成照排名的。排名不能用（沒有檔、太舊、以前的格式）時不動，回傳 None
pub fn apply(conn: &Connection, dir: &Path, last: NaiveDate, cal: &Calibration, stocks: &mut [Item]) -> Result<Option<Used>> {
    let Some(r) = Ranking::read(dir)? else { return Ok(None) };
    let (Some(usual), Some(usual30)) = (r.usual, r.usual30) else { return Ok(None) };
    if !r.usable_on(conn, last)? {
        return Ok(None);
    }
    let of: HashMap<&str, &Ranked> = r.stocks.iter().map(|s| (s.stock_id.as_str(), s)).collect();
    for x in stocks {
        let Some(s) = of.get(x.sid()) else { continue };
        let (Some(up), Some(up30)) = (s.up, s.up30) else { continue };
        set(x, cal, s.rank, r.stocks.len(), (up, usual), (up30, usual30));
        // 為什麼排在前面、後面：拉高名次的、拉低名次的，影響大的在前（crate::stockrank::why）
        let because = |up: bool| s.because(up).map(J::from).collect::<Vec<_>>();
        x.j.set("rank_why", jo! {"up" => because(true), "down" => because(false)});
    }
    Ok(Some(Used { as_of: r.as_of, n: r.stocks.len(), usual, tested: r.light_tested }))
}

/// 一檔：線圖比對的搬到 `*_chart*`，換上照排名的；有自動校正的日子，調整前的記在 `live_raw`
fn set(x: &mut Item, cal: &Calibration, rank: usize, n: usize, up: (f64, f64), up30: (f64, f64)) {
    let p = x.prob();
    for (from, to) in [
        ("up", "up_chart"),
        ("up_raw", "up_chart_raw"),
        ("up_label", "up_chart_label"),
        ("up30", "up30_chart"),
        ("up30_raw", "up30_chart_raw"),
        ("up30_label", "up30_chart_label"),
    ] {
        let v = p.get(from).clone();
        p.set(to, v);
    }
    let (a, b) = (cal.adjust(UP20, &J::Num(up.0)), cal.adjust(UP30, &J::Num(up30.0)));
    p.update(jo! {
        "up" => a, "up_raw" => J::Null, "up_label" => VERIFIED, "up_by" => BY, "up_rank" => rank, "up_n" => n, "up_base" => up.1,
        "up30" => b, "up30_raw" => J::Null, "up30_label" => VERIFIED, "up30_base" => up30.1,
    });
    if cal.active() {
        let mut raw = if p.get("live_raw").is_null() { J::obj() } else { p.get("live_raw").clone() };
        raw.set("up_ai", up.0);
        raw.set("up30_ai", up30.0);
        p.set("live_raw", raw);
    }
}

/// 這檔的機會是不是照核心 AI 的排名
pub fn ranked(prob: &J) -> bool {
    prob.get("up_by").str() == Some(BY)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stockturn::probs::stock_light;

    fn item(sid: &str, up: f64) -> Item {
        let j = jo! {"stock_id" => sid, "prob" => jo! {"up" => up, "up_raw" => 0.6, "up_label" => VERIFIED, "up30" => 0.58, "up30_raw" => 0.61, "up30_label" => VERIFIED, "turn" => 0.2}};
        Item { j, shape: None, own: Vec::new(), chart_close: None, chart_start: None }
    }

    #[test]
    fn the_worst_ranked_stock_gets_a_green_light() {
        let conn = Connection::open_in_memory().unwrap();
        conn.execute_batch("CREATE TABLE daily_bars (stock_id TEXT, date TEXT); INSERT INTO daily_bars VALUES ('TAIEX', '2026-12-18'), ('TAIEX', '2026-12-21'), ('TAIEX', '2026-12-22');").unwrap();
        let dir = std::env::temp_dir().join(format!("fincial-airank-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let cal = Calibration::load(&dir.join("沒有.json"));
        let day: NaiveDate = "2026-12-21".parse().unwrap();
        let mut stocks = vec![item("4979", 0.59), item("8110", 0.52), item("9999", 0.55)];
        assert!(apply(&conn, &dir, day, &cal, &mut stocks).unwrap().is_none(), "沒有排名檔：照舊");

        let mut r = crate::stockrank::live::tests::ranking(60);
        r.stocks[0].stock_id = "8110".into();
        r.stocks[59].stock_id = "4979".into();
        let write = |r: &Ranking| std::fs::write(dir.join(crate::stockrank::live::OUT), serde_json::to_string(r).unwrap()).unwrap();
        write(&r);
        let used = apply(&conn, &dir, day, &cal, &mut stocks).unwrap().unwrap();
        assert_eq!((used.n, used.as_of, used.usual), (60, day, r.usual.unwrap()));
        let light = |x: &Item| stock_light(x.j.at(&["prob", "up"]).f64(), Some(used.usual));
        assert_eq!((light(&stocks[0]), light(&stocks[1])), (Some("淺綠"), Some("淺紅")), "最後一名綠、第一名紅（更正後的對照表，兩邊都是淺色的）");
        let p = stocks[0].j.get("prob");
        assert!(ranked(p) && p.get("up_raw").is_null() && p.get("live_raw").is_null());
        assert_eq!((p.get("up_chart").f64(), p.get("up_chart_raw").f64(), p.get("up30_chart").f64()), (Some(0.59), Some(0.6), Some(0.58)));
        assert_eq!((p.get("up_rank").f64(), p.get("up_n").f64(), p.get("turn").f64()), (Some(60.0), Some(60.0), Some(0.2)));
        // 沒有排的照舊
        assert!(!ranked(stocks[2].j.get("prob")) && stocks[2].j.at(&["prob", "up"]).f64() == Some(0.55));

        // 以前的格式（沒有機會）不能用
        r.usual = None;
        write(&r);
        assert!(apply(&conn, &dir, day, &cal, &mut stocks).unwrap().is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

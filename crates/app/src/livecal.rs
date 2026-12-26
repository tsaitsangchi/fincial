//! 上線後自動校正（`ml/live_calibration.py` 的 Rust 版，2026-12-17；規則 docs/preregistration/live_calibration.md，
//! 使用者 2026-12-04 要求「讓系統照上線結果自動校正」）。
//!
//! 每天收盤後、產生頁面機率的步驟之前執行：用到期的預測對帳，看每一種機率上線以來是不是整體偏高或偏低。
//! 三個條件都成立才調整：至少 10 塊到期、區塊重抽的 95% 範圍不含 0、用前 2/3 算出的調整在後 1/3 比較準。
//! 調整 = 在 logit 加一個常數 a（上限 ±0.405，50% 附近最多 ±10 個百分點）。結果寫入資料庫旁的 `live_calibration.json`，
//! 產生頁面機率的步驟讀它（個股拐點燈號的 Rust 版在 `stockturn::probs::Calibration`）。
//!
//! 和 Python 版寫出的檔一個位元組都一樣：numpy 的亂數（`default_rng(crc32(種類))`）、兩兩加總、百分位的內插、
//! Python 的四捨五入（五成雙）和小數寫法都照抄。

use std::path::Path;

use anyhow::{Context, Result};
use chrono::{Days, NaiveDate};
use rusqlite::{Connection, OpenFlags};

use crate::stockturn::json::J;
use crate::stockturn::nprng::Pcg64;
use crate::stockturn::pd::{np_mean, np_median, np_quantile, np_sum};

/// 資料庫旁的檔名
pub const FILE: &str = "live_calibration.json";
pub const RULE: &str = "docs/preregistration/live_calibration.md";
pub const MIN_BLOCKS: usize = 10;
pub const BOOT: usize = 2000;
const EPS: f64 = 1e-4;
/// 台股一年約 245 個交易日（換算「大約哪一天」用）
const DAYS_PER_YEAR: f64 = 245.0;

/// |a| 的上限：50% 附近最多 ±10 個百分點
pub fn cap() -> f64 {
    (0.6f64 / 0.4).ln()
}

/// 校正的種類（預測對帳的 kind）→ 天數；None = 天數每天不同（到下次換股），取已記錄天數的中位數。順序和 Python 版相同
pub const KINDS: [(&str, Option<i64>); 22] = [
    ("個股 5 日內確認轉向（全部股票）", Some(5)),
    ("個股 20 日內確認轉向（全部股票）", Some(20)),
    ("個股 30 日內確認轉向（全部股票）", Some(30)),
    ("個股 20 日後上漲（線圖比對，全部股票）", Some(20)),
    ("個股 30 日後上漲（線圖比對，全部股票）", Some(30)),
    ("個股 30 日走勢：一路漲（線圖比對，全部股票）", Some(30)),
    ("個股 30 日走勢：先漲後跌（線圖比對，全部股票）", Some(30)),
    ("個股 30 日走勢：先跌後漲（線圖比對，全部股票）", Some(30)),
    ("個股 30 日走勢：一路跌（線圖比對，全部股票）", Some(30)),
    ("個股 5 日跑贏加權指數（全部股票）", Some(5)),
    ("個股 10 日跑贏加權指數（全部股票）", Some(10)),
    ("個股跑贏加權指數（全部股票）", None),
    ("個股跑贏大盤（全部股票）", None),
    ("大盤 10 日上漲", Some(10)),
    ("大盤 20 日上漲", Some(20)),
    ("大盤 10 日大漲 > 3%", Some(10)),
    ("大盤 10 日大漲 > 5%", Some(10)),
    ("大盤 10 日大跌 < −5%", Some(10)),
    ("大盤 20 日內漲 ≥ 8%", Some(20)),
    ("大盤 20 日內跌 ≥ 8%", Some(20)),
    ("個股 20 日後上漲（核心 AI 的排名，全部股票）", Some(20)),
    ("個股 30 日後上漲（核心 AI 的排名，全部股票）", Some(30)),
];

/// 這一天以前記的不拿來校正：訓練時把還沒滿 20 天的日子當成沒發生，記下的機會偏低，2026-12-22 修正
/// （docs/preregistration/market_light_30d.md）
const SINCE: [(&str, &str); 2] = [("大盤 20 日內漲 ≥ 8%", "2026-12-22"), ("大盤 20 日內跌 ≥ 8%", "2026-12-22")];

/// 四種走勢在這一天以前的紀錄，「調整前」（p_raw）記錯了欄位：記成比較圖校正之前的比例（2026-12-26 修正）。紀錄不改；
/// 這幾種最快 2028 年初才可能照上線結果調整，所以那時頁面上的數字就是調整前的數字
const SCEN_FIXED: &str = "2026-12-28";

/// 這一筆記下的「調整前」不能用（見 [`SCEN_FIXED`]），要用頁面上的數字
pub fn wrong_raw(date: &str, kind: &str) -> bool {
    date < SCEN_FIXED && kind.starts_with("個股 30 日走勢：")
}

/// 預測對帳的一筆（outcome 是 None：還沒到期）
#[derive(Debug, Clone)]
pub struct Row {
    pub date: String,
    pub kind: String,
    pub horizon: i64,
    pub p_raw: f64,
    pub outcome: Option<f64>,
}

fn logit(p: f64) -> f64 {
    let p = p.clamp(EPS, 1.0 - EPS);
    (p / (1.0 - p)).ln()
}

fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// logit 上加的常數 a（最大概似，牛頓法）：調整後的平均預測 = 實際比例。全部發生或全部沒發生時停在 ±10
pub fn fit_a(z: &[f64], y: &[f64]) -> f64 {
    let mut a = 0.0f64;
    let mut q = vec![0.0; z.len()];
    let mut t = vec![0.0; z.len()];
    for _ in 0..60 {
        for (qi, zi) in q.iter_mut().zip(z) {
            *qi = sigmoid(zi + a);
        }
        for (ti, qi) in t.iter_mut().zip(&q) {
            *ti = qi * (1.0 - qi);
        }
        let h = np_sum(&t);
        if h <= 1e-12 {
            break;
        }
        for ((ti, qi), yi) in t.iter_mut().zip(&q).zip(y) {
            *ti = qi - yi;
        }
        let step = np_sum(&t) / h;
        a = (a - step).clamp(-10.0, 10.0);
        if step.abs() < 1e-10 {
            break;
        }
    }
    a
}

fn brier(p: &[f64], y: &[f64]) -> f64 {
    let sq: Vec<f64> = p.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).collect();
    np_mean(&sq)
}

/// Python 的 f"{x:.0%}"
fn pct0(x: f64) -> String {
    format!("{:.0}%", x * 100.0)
}

/// 一種機率的判斷（`ml/live_calibration.py` 的 judge）。rows：這一種全部的紀錄（照資料庫的順序）；cal：交易日曆（由舊到新）
pub fn judge(kind: &str, rows: &[&Row], cal: &[String], h: Option<i64>, boot: usize, today: NaiveDate) -> J {
    let mut out = J::obj();
    if rows.is_empty() {
        out.set("status", "no_data");
        out.set("applied", false);
        out.set("a", 0.0);
        out.set("a_used", 0.0);
        out.set("text", "還沒有紀錄");
        return out;
    }
    let h = match h {
        Some(h) if h != 0 => h,
        _ => {
            let mut hs: Vec<f64> = rows.iter().map(|r| r.horizon as f64).collect();
            (np_median(&mut hs).round_ties_even() as i64).max(1)
        }
    };
    // 不是交易日時用之前最近的交易日
    let pos = |d: &str| cal.partition_point(|c| c.as_str() <= d) as i64 - 1;
    let first = rows.iter().map(|r| r.date.as_str()).min().expect("有紀錄");
    let p0 = pos(first);
    let d: Vec<&Row> = rows.iter().copied().filter(|r| r.outcome.is_some_and(|o| !o.is_nan())).collect();
    let blk: Vec<i64> = d.iter().map(|r| (pos(&r.date) - p0).div_euclid(h)).collect();
    let mut ub = blk.clone();
    ub.sort_unstable();
    ub.dedup();
    out.set("horizon", h);
    out.set("resolved", d.len());
    out.set("pending", rows.len() - d.len());
    out.set("blocks", ub.len());
    out.set("need_blocks", MIN_BLOCKS);
    out.set("a", 0.0);
    out.set("a_used", 0.0);
    out.set("applied", false);
    let p: Vec<f64> = d.iter().map(|r| r.p_raw).collect();
    let y: Vec<f64> = d.iter().map(|r| r.outcome.expect("到期")).collect();
    let (mean_p, actual) = if d.is_empty() { (f64::NAN, f64::NAN) } else { (np_mean(&p), np_mean(&y)) };
    if !d.is_empty() {
        out.set("mean_p", mean_p);
        out.set("actual", actual);
    }
    if ub.len() < MIN_BLOCKS {
        // 第 10 塊的第一天約在 p0 + 9h，再過 h 個交易日到期（個股多一天：隔天開盤進場）
        let need = (p0 + MIN_BLOCKS as i64 * h + 1 - (cal.len() as i64 - 1)).max(1);
        let days = ((need * 365) as f64 / DAYS_PER_YEAR).round_ties_even() as u64;
        let when = today.checked_add_days(Days::new(days)).unwrap_or(today);
        out.set("status", "accumulating");
        out.set("need_days", need);
        out.set("ready_by", when.to_string());
        out.set("text", format!("還在累積：已到期 {} 段、要 {MIN_BLOCKS} 段（約再 {need} 個交易日，{} 前後）", ub.len(), when.format("%Y-%m")));
        return out;
    }
    let z: Vec<f64> = p.iter().map(|&x| logit(x)).collect();
    let a = fit_a(&z, &y);
    let idx: Vec<Vec<usize>> = ub.iter().map(|b| blk.iter().enumerate().filter(|(_, x)| *x == b).map(|(i, _)| i).collect()).collect();
    let mut crc = flate2::Crc::new();
    crc.update(kind.as_bytes());
    let mut rng = Pcg64::new(u64::from(crc.sum()));
    let mut boots = Vec::with_capacity(boot);
    let (mut zb, mut yb) = (Vec::new(), Vec::new());
    for _ in 0..boot {
        let picks: Vec<usize> = (0..ub.len()).map(|_| rng.below(ub.len() as u64) as usize).collect();
        zb.clear();
        yb.clear();
        for b in picks {
            for &i in &idx[b] {
                zb.push(z[i]);
                yb.push(y[i]);
            }
        }
        boots.push(fit_a(&zb, &yb));
    }
    let lo = np_quantile(&mut boots.clone(), 2.5 / 100.0);
    let hi = np_quantile(&mut boots, 97.5 / 100.0);
    let clear = lo > 0.0 || hi < 0.0;
    let n_tr = ((ub.len() * 2) as f64 / 3.0).ceil() as usize;
    let tr_blocks = &ub[..n_tr.min(ub.len())];
    let tr: Vec<bool> = blk.iter().map(|b| tr_blocks.binary_search(b).is_ok()).collect();
    let pick = |want: bool, v: &[f64]| -> Vec<f64> { v.iter().zip(&tr).filter(|(_, t)| **t == want).map(|(x, _)| *x).collect() };
    let a_tr = fit_a(&pick(true, &z), &pick(true, &y));
    let (z_te, y_te) = (pick(false, &z), pick(false, &y));
    let b_raw = brier(&z_te.iter().map(|&x| sigmoid(x)).collect::<Vec<_>>(), &y_te);
    let b_adj = brier(&z_te.iter().map(|&x| sigmoid(x + a_tr)).collect::<Vec<_>>(), &y_te);
    let better = b_adj < b_raw;
    let applied = clear && better;
    let cap = cap();
    let a_used = if applied { a.clamp(-cap, cap) } else { 0.0 };
    let capped = applied && a.abs() > cap;
    let shift_points = (sigmoid(a_used) - 0.5) * 100.0;
    out.set("a", a);
    out.set("ci", vec![lo, hi]);
    out.set("clear", clear);
    out.set("a_train", a_tr);
    out.set("brier_test_raw", b_raw);
    out.set("brier_test_adj", b_adj);
    out.set("better", better);
    out.set("applied", applied);
    out.set("a_used", a_used);
    out.set("capped", capped);
    out.set("shift_points", shift_points);
    let said = format!("平均說 {}、實際 {}", pct0(mean_p), pct0(actual));
    if applied {
        out.set("status", "applied");
        out.set(
            "text",
            format!(
                "已調整：上線以來整體{}（{said}），50% 附近{}約 {:.0} 個百分點{}",
                if a > 0.0 { "偏低" } else { "偏高" },
                if a > 0.0 { "調高" } else { "調低" },
                shift_points.abs(),
                if capped { "（偏差超過上限，只調到上限，請看這張表）" } else { "" }
            ),
        );
    } else if clear {
        out.set("status", "not_better");
        out.set("text", format!("有偏差（{said}），但用前面的資料調、後面的沒有變準，不調整"));
    } else {
        out.set("status", "no_bias");
        out.set("text", format!("沒有明顯偏差（{said}），不調整"));
    }
    out
}

/// 讀預測對帳（只讀要校正的種類；照主鍵 date、kind、id 排，和 Python 掃整張表的順序相同：這張表沒有 rowid，照主鍵存）
/// 和加權指數的交易日
pub fn load(db: &Path) -> Result<(Vec<Row>, Vec<String>)> {
    let con = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let has: bool = con
        .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'prediction_log'", [], |r| r.get::<_, i64>(0))?
        > 0;
    let mut rows = Vec::new();
    if has {
        let cols: Vec<String> =
            con.prepare("PRAGMA table_info(prediction_log)")?.query_map([], |r| r.get(1))?.collect::<rusqlite::Result<_>>()?;
        let raw = if cols.iter().any(|c| c == "p_raw") { "p_raw" } else { "NULL" };
        let marks = vec!["?"; KINDS.len()].join(",");
        let sql = format!("SELECT date, kind, horizon, p, {raw}, outcome FROM prediction_log WHERE kind IN ({marks}) ORDER BY date, kind, id");
        let mut st = con.prepare(&sql)?;
        let it = st.query_map(rusqlite::params_from_iter(KINDS.iter().map(|(k, _)| *k)), |r| {
            let (date, kind, p, raw): (String, String, f64, Option<f64>) = (r.get(0)?, r.get(1)?, r.get(3)?, r.get(4)?);
            let p_raw = raw.filter(|_| !wrong_raw(&date, &kind)).unwrap_or(p);
            Ok(Row { date, kind, horizon: r.get(2)?, p_raw, outcome: r.get(5)? })
        })?;
        for r in it {
            rows.push(r?);
        }
    }
    let cal: Vec<String> = con
        .prepare("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")?
        .query_map([], |r| r.get(0))?
        .collect::<rusqlite::Result<_>>()?;
    Ok((rows, cal))
}

/// 全部種類的判斷（`ml/live_calibration.py` 的 run）；today 是本機的今天（Python 的 date.today()）
pub fn run(rows: &[Row], cal: &[String], today: NaiveDate) -> J {
    let mut kinds = J::obj();
    let mut applied = Vec::new();
    for (k, h) in KINDS {
        let since = SINCE.iter().find(|s| s.0 == k).map_or("", |s| s.1);
        let g: Vec<&Row> = rows.iter().filter(|r| r.kind == k && r.date.as_str() >= since).collect();
        let v = judge(k, &g, cal, h, BOOT, today);
        if v.get("applied").truthy() {
            applied.push(k.to_string());
        }
        kinds.set(k, v);
    }
    let mut out = J::obj();
    out.set("as_of", cal.last().cloned());
    out.set("run_on", today.to_string());
    out.set("rule", RULE);
    out.set("min_blocks", MIN_BLOCKS);
    out.set("cap_points", ((sigmoid(cap()) - 0.5) * 100.0).round_ties_even() as i64);
    out.set("applied", applied);
    out.set("kinds", kinds);
    out
}

/// 和 Python 的 json.dumps(ensure_ascii=False, indent=1) 一樣：縮排一格、小數照 Python 的 repr（例如 1e-05）
pub fn to_json(v: &J) -> String {
    crate::stockturn::json::py_dumps(v, Some(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 假資料（和 Python 版的 self_test 同樣的設計）：每天 n 檔，同一天的股票一起受影響
    fn fake(rng: &mut Pcg64, cal: &[String], days: usize, n: usize, bias: f64) -> Vec<Row> {
        let mut rows = Vec::new();
        for day in cal.iter().take(days) {
            let common = 0.3 * rng.standard_normal();
            for _ in 0..n {
                let p = 0.1 + 0.8 * rng.next_f64();
                let y = if rng.next_f64() < sigmoid(logit(p) + bias + common) { 1.0 } else { 0.0 };
                rows.push(Row { date: day.clone(), kind: "t".into(), horizon: 5, p_raw: p, outcome: Some(y) });
            }
        }
        rows
    }

    /// 四種走勢的舊紀錄「調整前」記錯了欄位：用頁面上的數字；修正以後記的、其他種類的照用
    #[test]
    fn old_path_rows_use_the_page_number() {
        let dir = std::env::temp_dir().join(format!("fincial-livecal-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("t.db");
        let _ = std::fs::remove_file(&db);
        let path = "個股 30 日走勢：一路漲（線圖比對，全部股票）";
        let c = Connection::open(&db).unwrap();
        c.execute_batch(
            "CREATE TABLE prediction_log (date TEXT, kind TEXT, id TEXT, horizon INTEGER, p REAL, base REAL, outcome REAL, resolved TEXT, p_raw REAL);
             CREATE TABLE daily_bars (stock_id TEXT, date TEXT); INSERT INTO daily_bars VALUES ('TAIEX', '2026-12-24');",
        )
        .unwrap();
        for (day, kind, raw) in [("2026-12-24", path, Some(0.2)), ("2026-12-28", path, Some(0.25)), ("2026-12-29", path, None), ("2026-12-24", "大盤 10 日上漲", Some(0.6))] {
            c.execute("INSERT INTO prediction_log VALUES (?1, ?2, '1', 30, 0.3, NULL, NULL, NULL, ?3)", rusqlite::params![day, kind, raw]).unwrap();
        }
        drop(c);
        let (rows, _) = load(&db).unwrap();
        let of = |day: &str, kind: &str| rows.iter().find(|r| r.date == day && r.kind == kind).unwrap().p_raw;
        assert_eq!([of("2026-12-24", path), of("2026-12-28", path), of("2026-12-29", path), of("2026-12-24", "大盤 10 日上漲")], [0.3, 0.25, 0.3, 0.6]);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn calibrated_kinds_stay_biased_ones_shift_and_big_ones_hit_the_cap() {
        let start = NaiveDate::from_ymd_opt(2027, 1, 1).unwrap();
        let cal: Vec<String> = start.iter_days().filter(|d| chrono::Datelike::weekday(d).number_from_monday() <= 5).take(400).map(|d| d.to_string()).collect();
        let today = NaiveDate::from_ymd_opt(2027, 6, 1).unwrap();
        let mut rng = Pcg64::new(7);
        let run1 = |rows: &[Row], h| {
            let g: Vec<&Row> = rows.iter().collect();
            judge("t", &g, &cal, Some(h), 300, today)
        };
        let ok = run1(&fake(&mut rng, &cal, 100, 60, 0.0), 5);
        let hi = run1(&fake(&mut rng, &cal, 100, 60, -0.4), 5);
        let few = run1(&fake(&mut rng, &cal, 30, 60, -0.4), 5);
        let big = run1(&fake(&mut rng, &cal, 100, 60, -1.5), 5);
        assert!(!ok.get("applied").truthy(), "{}", ok.pretty());
        assert!(hi.get("applied").truthy() && hi.get("a_used").f64().unwrap() < 0.0, "{}", hi.pretty());
        assert_eq!(few.get("status").str(), Some("accumulating"));
        assert!(big.get("capped").truthy() && (big.get("a_used").f64().unwrap() + cap()).abs() < 1e-12, "{}", big.pretty());
        assert!(hi.get("text").str().unwrap().starts_with("已調整：上線以來整體偏高"));
        // 沒有紀錄
        let none = judge("t", &[], &cal, Some(5), 300, today);
        assert_eq!(none.get("status").str(), Some("no_data"));
        // 天數每天不同：取中位數（五成雙）
        let mut rows = fake(&mut rng, &cal, 3, 2, 0.0);
        for (i, r) in rows.iter_mut().enumerate() {
            r.horizon = [10, 11, 12, 13, 14, 15][i];
        }
        let g: Vec<&Row> = rows.iter().collect();
        assert_eq!(judge("t", &g, &cal, None, 10, today).get("horizon"), &J::Int(12), "中位數 12.5 → 12");
    }

    #[test]
    fn json_floats_are_written_like_python() {
        let mut v = J::obj();
        v.set("a", 0.0);
        v.set("b", 1.5e-5);
        v.set("c", vec![0.25, -2.0]);
        v.set("d", 3);
        assert_eq!(to_json(&v), "{\n \"a\": 0.0,\n \"b\": 1.5e-05,\n \"c\": [\n  0.25,\n  -2.0\n ],\n \"d\": 3\n}");
    }
}

//! 大盤之後 5 個交易日：漲 ≥ +2%、盤整、跌 ≤ −2% 的機會（docs/preregistration/market_3way_5d.md，2026-12-08 通過）。
//!
//! 每晚由 `fincial market-next5`（`fincial daily` 的一步）計算：結果寫到資料庫旁的 [`NEXT5_FILE`]，
//! 頁面上的數字記進預測對帳，並對帳 5 個交易日前的預測。模型見 [`fincial_features::next5`]。
//!
//! 大盤燈號的過去 60 天（系統預測和實際比對：`before`、`history`、`tally`；30 個交易日前說的那一次是 `look`，[`fincial_features::lookback`]）和未來 30 天（`ahead`，
//! [`fincial_features::ahead`]，docs/preregistration/market_light_30d.md）也在同一個檔。每晚說的整排存進 `market_light_log`，
//! 30 個交易日後拿出來和實際比。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{NaiveDate, NaiveDateTime};
use fincial_core::decimal;
use fincial_features::ahead::{self, AheadDay};
use fincial_features::lookback::{self, Look};
use fincial_features::next5::{self, Big, FEATURES, HORIZON, Inputs, KIND_BIG, KIND_DOWN, KIND_UP, LightDay, Next5};
use fincial_storage::{LightCell, PredictionRow, SqliteStorage, Storage};

use crate::paper::Cal;
use crate::stockturn::probs::Calibration;

/// 寫在資料庫旁的結果檔
pub const NEXT5_FILE: &str = "market_next5.json";
/// 只說未來機會的燈號從這一天起每天記錄（docs/preregistration/future_lights.md）
const LIGHT_FROM: &str = "2026-12-08";

/// 交易日曆：加權指數有成交量的日子（和研究版 `ml/turning_points.py` 的 load 相同）與收盤。
fn calendar(store: &SqliteStorage) -> Result<(Vec<NaiveDate>, Vec<f64>)> {
    let bars: Vec<_> = store.daily_bars("TAIEX", None, None)?.into_iter().filter(|b| b.volume > 0).collect();
    anyhow::ensure!(!bars.is_empty(), "沒有加權指數資料，請先執行：fincial sync market");
    Ok((bars.iter().map(|b| b.date).collect(), bars.iter().map(|b| decimal::to_f64(b.close)).collect()))
}

/// 用資料庫裡全部的資料算今天的三個機會、燈號、未來 30 個交易日的燈號，和過去 [`next5::HISTORY_DAYS`] 個交易日的預測和實際比對
/// （有當天的記錄就用記錄，沒有的用那天以前的資料重新訓練）。
pub fn compute(store: &SqliteStorage) -> Result<Next5> {
    let inp = inputs(store)?;
    let mut r = next5::next5(&inp).map_err(anyhow::Error::msg)?;
    let mut days = next5::history(&inp, next5::HISTORY_DAYS + 1);
    let today = days.len().saturating_sub(1);
    as_told(store, &mut days[..today])?;
    // 多出來的那一天是第一段的前一晚
    if days.len() > next5::HISTORY_DAYS {
        r.before = Some(days.remove(0));
    }
    r.history = days;
    r.tally = lookback::tally(&inp, &r.history);
    r.look = lookback::look_back(&inp).ok();
    if let Some(look) = &mut r.look {
        look_as_told(store, look)?;
    }
    r.ahead = ahead::next30(&inp).map_err(anyhow::Error::msg)?;
    r.ahead_later = ahead::LATER.to_vec();
    r.size_seen = lookback::SIZE_SEEN.to_vec();
    // 兩週 ±3% 的平常比例（頁面和 AI 對話的「兩週」：漲跌用同一個門檻，跌超過 3% 的模型沒有通過驗證，只給平常的比例）
    r.two_week = next5::base_rates(&inp, next5::TEN);
    Ok(r)
}

/// 過去的日子有當天記下的機會，就換成那時的數字：那天頁面上說的就是這個，之後資料更正也不改。
fn as_told(store: &SqliteStorage, days: &mut [LightDay]) -> Result<()> {
    let told = |kind: &str| -> Result<HashMap<NaiveDate, (f64, f64)>> {
        Ok(store.recorded_predictions(kind, "TAIEX")?.into_iter().filter_map(|(d, p, base)| Some((d, (p, base?)))).collect())
    };
    let (ups, downs, bigs) = (told(KIND_UP)?, told(KIND_DOWN)?, told(KIND_BIG)?);
    let from: NaiveDate = LIGHT_FROM.parse().expect("日期");
    for d in days.iter_mut().filter(|d| d.date >= from) {
        let (Some(&(up, base_up)), Some(&(down, base_down))) = (ups.get(&d.date), downs.get(&d.date)) else { continue };
        let light = next5::market_light(up, down, base_up, base_down).to_string();
        *d = LightDay { up, down, base_up, base_down, light, logged: true, ..d.clone() };
        // 會不會大動 2026-12-24 起才有記錄；更早的日子是重算的
        if let Some(&(p, base)) = bigs.get(&d.date) {
            (d.big, d.big_logged) = (Some(Big { p, base, raw: p }), true);
        }
    }
    Ok(())
}

/// 30 個交易日前那一天真的存過整排燈號（`market_light_log`，2026-12-22 起），就用那時說的；沒有就留著重算的。
fn look_as_told(store: &SqliteStorage, look: &mut Look) -> Result<()> {
    as_told(store, std::slice::from_mut(&mut look.from))?;
    let told: Vec<AheadDay> = store
        .recorded_light_cells(look.from.date)?
        .into_iter()
        .filter(|c| c.day > HORIZON as i64)
        .map(|c| {
            let day = c.day as usize;
            AheadDay { day, threshold: ahead::threshold(day), up: c.up, down: c.down, base_up: c.base_up, base_down: c.base_down, light: c.light }
        })
        .collect();
    if told.iter().map(|d| d.day).eq(ahead::FIRST..=ahead::LAST) {
        look.ahead = told;
        look.logged = true;
    }
    Ok(())
}

/// 寫檔前補上資料夾裡的東西：
/// - 未來 30 個交易日是哪一天（`data/market_holidays.json`；沒有這個檔就不寫日期）。
/// - 第 20 天就是「一個月內漲、跌超過 8%」：上線後的自動校正開始調整那兩個機會時（`data/live_calibration.json`），
///   這裡的數字跟著調，頁面上才會一樣。燈號照原本的數字，和其他燈號相同。
pub fn finish(dir: &Path, r: &mut Next5) {
    if dir.join(crate::calendar::FILE).exists() {
        let cal = Cal::load(dir);
        r.ahead_dates = (1..=ahead::LAST as i64).map(|k| cal.offset(r.as_of, k)).collect();
    }
    let cal = Calibration::load(&dir.join("live_calibration.json"));
    if !cal.active() {
        return;
    }
    let fix = |kind: &str, p: f64| cal.adjust(kind, &p.into()).f64().unwrap_or(p);
    for a in r.ahead.iter_mut().filter(|a| a.day == 20) {
        (a.up, a.down) = (fix(crate::marketturn::KIND_UP, a.up), fix(crate::marketturn::KIND_DN, a.down));
    }
}

/// 模型用的資料：交易日曆、加權指數收盤、15 個特徵（研究程式也用，例如逐年重新訓練的回測）。
pub fn inputs(store: &SqliteStorage) -> Result<Inputs> {
    let (dates, close) = calendar(store)?;
    let pos: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let col: HashMap<&str, usize> = FEATURES.iter().enumerate().map(|(j, f)| (*f, j)).collect();
    let mut features = vec![vec![None; dates.len()]; FEATURES.len()];
    for v in store.feature_values(fincial_features::FEATURE_SET, Some(fincial_features::train::MARKET_START), None)? {
        if let (Some(&i), Some(&j)) = (pos.get(&v.date), col.get(v.name.as_str())) {
            features[j][i] = Some(v.value);
        }
    }
    Ok(Inputs { dates, close, features })
}

/// 頁面上的兩個數字記進預測對帳（盤整由兩者推得，不另外記）。回傳新記的筆數。
pub fn record(store: &mut SqliteStorage, r: &Next5) -> Result<usize> {
    let raw = |page: f64, model: f64| (page != model).then_some(model);
    let row = |kind: &str, p: f64, base: f64, p_raw: Option<f64>| PredictionRow {
        date: r.as_of,
        kind: kind.into(),
        id: "TAIEX".into(),
        horizon: HORIZON as i64,
        p,
        base: Some(base),
        p_raw,
    };
    let mut rows = vec![row(KIND_UP, r.up, r.base_up, raw(r.up, r.up_raw)), row(KIND_DOWN, r.down, r.base_down, raw(r.down, r.down_raw))];
    rows.extend(r.big.map(|b| row(KIND_BIG, b.p, b.base, raw(b.p, b.raw))));
    // 未來 30 天：檢查日的兩個機會（第 20 天由大盤拐點燈號那一步記）
    for a in r.ahead.iter().filter(|a| ahead::LOGGED.contains(&a.day)) {
        for (up, p, base) in [(true, a.up, a.base_up), (false, a.down, a.base_down)] {
            rows.push(PredictionRow { horizon: a.day as i64, ..row(&ahead::kind(a.day, up), p, base, None) });
        }
    }
    Ok(store.record_predictions(&rows)?)
}

/// 存下今天說的整排燈號（第 5 天和第 6–30 天），30 個交易日後和實際比。下一個交易日開盤以後才算的不存：
/// 那時已經看得到一部分的結果。`dir`：放休市日那個檔的資料夾。回傳新存的格數。
pub fn keep(store: &mut SqliteStorage, dir: &Path, r: &Next5, now: NaiveDateTime) -> Result<usize> {
    if r.ahead.is_empty() || !crate::stockrank::live::in_time(dir, r.as_of, now) {
        return Ok(0);
    }
    let first = LightCell { day: HORIZON as i64, up: r.up, down: r.down, base_up: r.base_up, base_down: r.base_down, light: r.light.clone() };
    let rest = r.ahead.iter().map(|a| LightCell { day: a.day as i64, up: a.up, down: a.down, base_up: a.base_up, base_down: a.base_down, light: a.light.clone() });
    let cells: Vec<LightCell> = std::iter::once(first).chain(rest).collect();
    Ok(store.record_light_cells(r.as_of, &now.format("%Y-%m-%d %H:%M:%S").to_string(), &cells)?)
}

/// 到期（那天的收盤已經有了）的預測補上結果。回傳補上的筆數。
pub fn resolve(store: &mut SqliteStorage) -> Result<usize> {
    let (dates, close) = calendar(store)?;
    let pos: HashMap<NaiveDate, usize> = dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
    let mut done = 0;
    for kind in [KIND_UP, KIND_DOWN] {
        for (date, id) in store.open_predictions(kind)? {
            // 預測日不在交易日曆裡（例如那天後來沒有成交量的資料）：留著，不猜
            let Some(&i) = pos.get(&date) else { continue };
            if i + HORIZON >= dates.len() {
                continue;
            }
            let hit = next5::outcome(kind, close[i], close[i + HORIZON]).expect("只有這兩種");
            store.resolve_prediction(date, kind, &id, hit, dates[i + HORIZON])?;
            done += 1;
        }
    }
    // 會不會大動：要看中間每一天的收盤
    for (date, id) in store.open_predictions(KIND_BIG)? {
        let Some(&i) = pos.get(&date).filter(|&&i| i + HORIZON < dates.len()) else { continue };
        store.resolve_prediction(date, KIND_BIG, &id, next5::big_move(&close[i..=i + HORIZON]), dates[i + HORIZON])?;
        done += 1;
    }
    for (day, up) in ahead::LOGGED.into_iter().flat_map(|k| [(k, true), (k, false)]) {
        let kind = ahead::kind(day, up);
        for (date, id) in store.open_predictions(&kind)? {
            let Some((high, low)) = pos.get(&date).and_then(|&i| ahead::touched(&close, i, day)) else { continue };
            store.resolve_prediction(date, &kind, &id, if up { high } else { low }, dates[pos[&date] + day])?;
            done += 1;
        }
    }
    Ok(done)
}

/// 寫結果檔（先寫暫存檔再改名，頁面不會讀到寫一半的檔案）。
pub fn write(dir: &Path, r: &Next5) -> Result<()> {
    let path = dir.join(NEXT5_FILE);
    let tmp = dir.join(format!("{NEXT5_FILE}.tmp"));
    std::fs::write(&tmp, serde_json::to_vec_pretty(r)?).with_context(|| format!("無法寫入 {}", tmp.display()))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("無法寫入 {}", path.display()))
}

/// 讀結果檔；不存在或格式不對時回傳 None。
pub fn read(dir: &Path) -> Option<Next5> {
    serde_json::from_slice(&std::fs::read(dir.join(NEXT5_FILE)).ok()?).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Days;
    use fincial_core::DailyBar;
    use fincial_features::lookback::Walked;
    use serde_json::json;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    fn told(date: &str, up: f64, down: f64) -> LightDay {
        LightDay {
            date: d(date),
            up,
            down,
            base_up: 0.22,
            base_down: 0.16,
            light: next5::market_light(up, down, 0.22, 0.16).into(),
            logged: false,
            ret: Some(-0.03),
            close: Some(38_000.0),
            moved: Some(0.021),
            big: Some(Big { p: up + down, base: 0.45, raw: up + down }),
            big_logged: false,
            swung: Some((0.01, 0.03)),
        }
    }

    fn row(date: &str, kind: &str, horizon: i64, p: f64, base: f64) -> PredictionRow {
        PredictionRow { date: d(date), kind: kind.into(), id: "TAIEX".into(), horizon, p, base: Some(base), p_raw: None }
    }

    fn ahead_days(up: f64, down: f64) -> Vec<AheadDay> {
        (ahead::FIRST..=ahead::LAST)
            .map(|day| AheadDay {
                day,
                threshold: ahead::threshold(day),
                up,
                down,
                base_up: 0.1,
                base_down: 0.1,
                light: next5::market_light(up, down, 0.1, 0.1).into(),
            })
            .collect()
    }

    /// 只有測試用得到的欄位有意思；其他的填 0
    fn result(as_of: &str) -> Next5 {
        let mut r: Next5 = serde_json::from_value(json!({
            "as_of": as_of, "horizon": 5, "threshold": 0.02, "up": 0.38, "flat": 0.26, "down": 0.36, "up_raw": 0.38, "down_raw": 0.36,
            "base_up": 0.22, "base_flat": 0.62, "base_down": 0.16, "up_top": 0.5, "down_top": 0.4, "train_rows": 0,
            "train_from": "2005-01-03", "train_to": "2026-12-14", "carried": [], "light": "灰"
        }))
        .unwrap();
        r.ahead = ahead_days(0.31, 0.51);
        r
    }

    #[test]
    fn past_days_show_what_was_said_that_night() {
        let mut store = SqliteStorage::open_in_memory().unwrap();
        store
            .record_predictions(&[
                row("2026-12-07", KIND_UP, 5, 0.9, 0.22), // 新燈號（12-08）以前的記錄不用
                row("2026-12-07", KIND_DOWN, 5, 0.1, 0.16),
                row("2026-12-10", KIND_UP, 5, 0.60, 0.22),
                row("2026-12-10", KIND_DOWN, 5, 0.20, 0.16),
                row("2026-12-11", KIND_UP, 5, 0.70, 0.22), // 只記到一邊的也不用
                row("2026-12-10", KIND_BIG, 5, 0.85, 0.44),
            ])
            .unwrap();
        let mut days = ["2026-12-07", "2026-12-09", "2026-12-10", "2026-12-11"].map(|x| told(x, 0.3, 0.3));
        as_told(&store, &mut days).unwrap();
        assert_eq!(days.iter().map(|x| x.logged).collect::<Vec<_>>(), [false, false, true, false]);
        assert_eq!((days[2].up, days[2].down, days[2].light.as_str(), days[2].ret), (0.60, 0.20, "深紅", Some(-0.03)), "實際的漲跌不變");
        assert_eq!((days[2].close, days[2].moved), (Some(38_000.0), Some(0.021)));
        assert_eq!(days[0].up, 0.3);
        assert_eq!(days.iter().map(|x| x.big_logged).collect::<Vec<_>>(), [false, false, true, false]);
        assert_eq!((days[2].big.unwrap().p, days[2].big.unwrap().base, days[2].swung), (0.85, 0.44, Some((0.01, 0.03))));
    }

    #[test]
    fn the_whole_row_is_kept_once_and_only_before_the_next_morning() {
        let mut store = SqliteStorage::open_in_memory().unwrap();
        let at = |s: &str| NaiveDateTime::parse_from_str(s, "%Y-%m-%d %H:%M").unwrap();
        let r = result("2026-12-22");
        let none = Path::new("沒有這個資料夾");
        assert_eq!(keep(&mut store, none, &r, at("2026-12-23 09:30")).unwrap(), 0, "隔天開盤以後才算的不存");
        assert_eq!(keep(&mut store, none, &r, at("2026-12-22 23:40")).unwrap(), 26);
        let mut later = result("2026-12-22");
        later.ahead = ahead_days(0.9, 0.0);
        assert_eq!(keep(&mut store, none, &later, at("2026-12-23 01:00")).unwrap(), 0, "只留第一次說的");
        let cells = store.recorded_light_cells(d("2026-12-22")).unwrap();
        assert_eq!((cells[0].day, cells[0].light.as_str(), cells[25].day, cells[25].up), (5, "灰", 30, 0.31));

        // 30 個交易日後：整排都有才用那時說的，缺一格就留著重算的
        let look = |date: &str| Look {
            from: told(date, 0.3, 0.3),
            ahead: ahead_days(0.1, 0.1),
            actual: vec![Walked { date: d("2027-02-10"), ret: 0.0 }],
            logged: false,
        };
        let mut x = look("2026-12-22");
        look_as_told(&store, &mut x).unwrap();
        assert!(x.logged && x.ahead[0].up == 0.31 && x.ahead[24].light == "綠", "{:?}", x.ahead[24]);
        assert_eq!(x.ahead[4].threshold, ahead::threshold(10));
        let part: Vec<LightCell> = cells[..20].to_vec();
        store.record_light_cells(d("2026-12-23"), "2026-12-23 23:00:00", &part).unwrap();
        let mut y = look("2026-12-23");
        look_as_told(&store, &mut y).unwrap();
        assert!(!y.logged && y.ahead[0].up == 0.1);
    }

    #[test]
    fn checked_days_go_to_the_ledger_and_get_their_answers() {
        let dir = std::env::temp_dir().join(format!("fincial-next5-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let db = dir.join("t.db");
        let mut store = SqliteStorage::open(&db).unwrap();
        // 60 個連續的日子：前 20 天 100，之後每天漲 1%（第 k 天為止會不會碰到門檻，看走了幾天）
        let first = d("2026-01-01");
        let bars: Vec<DailyBar> = (0..60u64)
            .map(|i| {
                let c = decimal::from_f64(100.0 * 1.01f64.powi((i as i32 - 20).max(0))).unwrap();
                DailyBar { stock_id: "TAIEX".into(), date: first + Days::new(i), open: c, high: c, low: c, close: c, volume: 1, turnover: 1, trades: 1 }
            })
            .collect();
        store.upsert_daily_bars(&bars).unwrap();
        let mut r = result("2026-01-15"); // 第 14 天：10 天後漲約 4%，30 天後漲約 26%
        r.ahead = ahead_days(0.4, 0.2);
        r.big = Some(Big { p: 0.8, base: 0.45, raw: 0.7 });
        assert_eq!(record(&mut store, &r).unwrap(), 7, "5 天的三個，加上第 10、30 天各兩個");
        assert_eq!(record(&mut store, &r).unwrap(), 0, "同一天只記一次");
        assert_eq!(resolve(&mut store).unwrap(), 7);
        assert!(store.open_predictions(KIND_BIG).unwrap().is_empty());
        for (day, up, want) in [(10, true, false), (10, false, false), (30, true, true), (30, false, false)] {
            let kind = ahead::kind(day, up);
            assert!(store.open_predictions(&kind).unwrap().is_empty(), "{kind} 應該有答案了");
            let con = rusqlite::Connection::open(&db).unwrap();
            let hit: f64 = con.query_row("SELECT outcome FROM prediction_log WHERE kind = ?1", [&kind], |r| r.get(0)).unwrap();
            assert_eq!(hit == 1.0, want, "{kind}");
        }
        // 還沒滿 30 天的先不回答
        let r = result("2026-02-10");
        record(&mut store, &r).unwrap();
        resolve(&mut store).unwrap();
        assert_eq!(store.open_predictions(&ahead::kind(30, true)).unwrap().len(), 1);
        assert!(store.open_predictions(&ahead::kind(10, true)).unwrap().is_empty());
        drop(store);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! 形狀比對的樣本：ml/shape_analog_check.py 的 build() 的 Rust 版。
//!
//! 使用者 2026-12-14：「就將程式改為rust」「此系統以rust為主」「核心AI也以rust為主」。和 Python 逐欄比對
//! （`crates/cli/examples/shape_parity.rs`）一樣之後，頁面的形狀比對、AI 核心的股票檢驗都從這裡拿樣本。
//!
//! 每一檔在個股面板（`stock_panel`，2012-07-01 起）出現過的股票：
//! - 價格（ml/stock_turning_check.py 的 stock_frame）：2015-01-01 起收盤 > 0、成交量 > 0 的日子，至少 750 天。
//!   還原報酬（ml/turning_points.py 的 adj_returns）用全部收盤 > 0 的日子算：收盤 ÷（前一天收盤 × 參考價 ÷ 事件前價格）− 1，
//!   再只取上面那些日子（成交量 0 那天的漲跌不算進去，和 Python 一樣），連乘後 × 100 成還原價格。
//! - sig：還原價格每天的漲跌（簡單報酬）最近 60 天的標準差（ddof 1）；m＝sig × √20。
//! - 轉向規則（ml/turn_probability_check.py 的 track）：門檻＝max(2m, 10%)，還沒有 sig 的日子 10%。
//! - 樣本：第 60 天起每 5 個交易日一天，那天在個股面板裡、sig > 0。

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;
use rusqlite::{Connection, OpenFlags};

/// 價格從哪一天開始、個股面板從哪一天開始、至少幾天
pub const START: &str = "2015-01-01";
pub const PANEL_START: &str = "2012-07-01";
pub const MIN_BARS: usize = 750;
/// 形狀看以前幾個交易日、每幾天一點、每幾個交易日取一個樣本
pub const LOOK: usize = 60;
pub const STEP: usize = 3;
pub const NX: usize = LOOK / STEP;
pub const EVERY: usize = 5;
/// 20 天內轉向、20 天後漲跌；5 天內轉向；第幾天第一次轉向（最多 30 天）；之後幾天的走勢
pub const H: usize = 20;
pub const H5: usize = 5;
pub const T30: usize = 30;
pub const FWD: usize = 30;
/// sig 看幾天
pub const SIG_WIN: usize = 60;
/// 風險模型（20 日波動的樣本外預測）
pub const RISK_MODEL: &str = "risk-v1-walkforward";

/// 一個樣本：一檔股票的一天（還不知道的是 NaN）
#[derive(Debug, Clone, PartialEq)]
pub struct Sample {
    pub date: NaiveDate,
    pub sid: String,
    /// 形狀：第 −60、−57…−3 天的對數價格 − 今天的，÷ m
    pub x: [f64; NX],
    /// 3 × 趨勢（上漲 1、下跌 −1）
    pub trend: f64,
    /// 離確認轉向的價位多遠（對數 ÷ m）
    pub gap: f64,
    /// 之後 20 個交易日內趨勢有沒有改變
    pub y: f64,
    /// 之後 5 個交易日內
    pub y5: f64,
    /// 之後第幾個交易日第一次改變（1–30；31＝30 天內沒有）
    pub t30: f64,
    /// 20 個交易日後比今天高
    pub up20: f64,
    /// 平常一個月的漲跌幅度
    pub m: f64,
    /// 風險模型預測的 20 日波動 ÷ m
    pub v20: f64,
    /// 之後第 1–30 天（對數報酬 ÷ m）
    pub f: [f64; FWD],
    /// 以前第 −60 到 −1 天（對數價格 − 今天的，÷ m）
    pub l: [f64; LOOK],
}

/// 唯讀開啟資料庫
pub fn open(db: &Path) -> Result<Connection> {
    Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX)
        .with_context(|| format!("無法開啟 {}", db.display()))
}

fn day(s: &str) -> Result<NaiveDate> {
    NaiveDate::parse_from_str(s, "%Y-%m-%d").with_context(|| format!("日期格式不對：{s}"))
}

/// 含息、含分割、減資調整的每日報酬（ml/turning_points.py 的 adj_returns）：全部收盤 > 0 的日子（第一天沒有）
pub fn adj_returns(conn: &Connection, sid: &str) -> Result<HashMap<String, f64>> {
    let mut st = conn.prepare_cached("SELECT date, close FROM daily_bars WHERE stock_id = ?1 AND close > 0 ORDER BY date")?;
    let bars: Vec<(String, f64)> = st.query_map([sid], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<rusqlite::Result<_>>()?;
    let mut factor: HashMap<String, f64> = HashMap::new();
    for t in ["dividend_events", "corporate_actions"] {
        let mut st = conn.prepare_cached(&format!("SELECT date, before_price, reference_price FROM {t} WHERE stock_id = ?1"))?;
        let rows = st.query_map([sid], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, f64>(2)?)))?;
        for row in rows {
            let (d, before, reference) = row?;
            if before > 0.0 && reference > 0.0 {
                *factor.entry(d).or_insert(1.0) *= reference / before;
            }
        }
    }
    Ok(bars
        .windows(2)
        .map(|w| {
            let f = factor.get(&w[1].0).copied().unwrap_or(1.0);
            (w[1].0.clone(), w[1].1 / (w[0].1 * f) - 1.0)
        })
        .collect())
}

/// 一檔股票的還原價格（ml/stock_turning_check.py 的 stock_frame）；不到 [`MIN_BARS`] 天是 None
pub struct Frame {
    pub dates: Vec<NaiveDate>,
    /// 還原股價（指數，第一天前 = 100）
    pub close: Vec<f64>,
    /// 成交量（股）
    pub volume: Vec<f64>,
    /// 當天實際的收盤價
    pub raw: Vec<f64>,
}

pub fn stock_frame(conn: &Connection, sid: &str, until: Option<NaiveDate>) -> Result<Option<Frame>> {
    frame_from(conn, sid, START, until, MIN_BARS)
}

/// [`stock_frame`]，自己決定從哪一天開始、至少幾天
pub fn frame_from(conn: &Connection, sid: &str, start: &str, until: Option<NaiveDate>, min_bars: usize) -> Result<Option<Frame>> {
    let end = until.map_or_else(|| "9999-12-31".to_string(), |d| d.to_string());
    let mut st = conn.prepare_cached(
        "SELECT date, volume, close FROM daily_bars WHERE stock_id = ?1 AND date >= ?2 AND date <= ?3 AND close > 0 AND volume > 0 ORDER BY date",
    )?;
    let bars: Vec<(String, f64, f64)> =
        st.query_map([sid, start, end.as_str()], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)))?.collect::<rusqlite::Result<_>>()?;
    let days: Vec<&String> = bars.iter().map(|b| &b.0).collect();
    if days.len() < min_bars {
        return Ok(None);
    }
    let r = adj_returns(conn, sid)?;
    let mut close = Vec::with_capacity(days.len());
    let mut level = 1.0;
    for (i, d) in days.iter().enumerate() {
        let x = 1.0 + r.get(*d).copied().unwrap_or(0.0);
        level = if i == 0 { x } else { level * x };
        close.push(level * 100.0);
    }
    Ok(Some(Frame {
        dates: days.iter().map(|d| day(d)).collect::<Result<_>>()?,
        close,
        volume: bars.iter().map(|b| b.1).collect(),
        raw: bars.iter().map(|b| b.2).collect(),
    }))
}

/// 每天的漲跌（簡單報酬）最近 `w` 天的標準差（ddof 1；不滿 `w` 天是 NaN；和 pandas 的 pct_change().rolling(w).std() 一樣）
pub fn rolling_sig(c: &[f64], w: usize) -> Vec<f64> {
    let r: Vec<f64> = (0..c.len()).map(|k| if k == 0 { f64::NAN } else { c[k] / c[k - 1] - 1.0 }).collect();
    (0..c.len())
        .map(|k| {
            if k < w {
                return f64::NAN;
            }
            let win = &r[k + 1 - w..=k];
            let mean = win.iter().sum::<f64>() / w as f64;
            (win.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (w - 1) as f64).sqrt()
        })
        .collect()
}

/// 轉向的門檻：max(2 × sig × √20, 10%)，沒有 sig 是 10%
pub fn thresholds(sig: &[f64]) -> Vec<f64> {
    sig.iter().map(|&s| if s.is_finite() { (2.0 * s * 20f64.sqrt()).max(0.10) } else { 0.10 }).collect()
}

/// 轉向規則（ml/turn_probability_check.py 的 track）：(趨勢 1／−1, 確認轉向的價位)
pub fn track(c: &[f64], th: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let (mut state, mut confirm) = (Vec::with_capacity(c.len()), Vec::with_capacity(c.len()));
    let (mut up, mut e) = (true, c.first().copied().unwrap_or(f64::NAN));
    for (&v, &t) in c.iter().zip(th) {
        if up {
            if v > e {
                e = v;
            } else if v <= e * (1.0 - t) {
                up = false;
                e = v;
            }
        } else if v < e {
            e = v;
        } else if v >= e * (1.0 + t) {
            up = true;
            e = v;
        }
        state.push(if up { 1.0 } else { -1.0 });
        confirm.push(if up { e * (1.0 - t) } else { e * (1.0 + t) });
    }
    (state, confirm)
}

/// 之後 `h` 個交易日內趨勢有沒有改變（不足 `h` 天是 NaN）
pub fn turned(state: &[f64], h: usize) -> Vec<f64> {
    (0..state.len())
        .map(|k| if k + h < state.len() { f64::from(u8::from(state[k + 1..=k + h].iter().any(|&s| s != state[k]))) } else { f64::NAN })
        .collect()
}

/// 之後第幾個交易日趨勢第一次改變：1–`h`；`h` 天內都沒有是 `h` + 1；還不到 `h` 天、也還沒改變是 NaN
pub fn first_turn(state: &[f64], h: usize) -> Vec<f64> {
    let n = state.len();
    (0..n)
        .map(|k| {
            if k + 1 >= n {
                return f64::NAN;
            }
            let fut = &state[k + 1..(k + 1 + h).min(n)];
            match fut.iter().position(|&s| s != state[k]) {
                Some(i) => (i + 1) as f64,
                None if fut.len() == h => (h + 1) as f64,
                None => f64::NAN,
            }
        })
        .collect()
}

/// 一檔股票的樣本（`vol`：風險模型每天的 20 日波動預測；`member`：那天在不在個股面板）
pub fn samples_of(sid: &str, fr: &Frame, vol: Option<&HashMap<NaiveDate, f64>>, member: impl Fn(NaiveDate) -> bool) -> Vec<Sample> {
    samples_at(sid, fr, vol, (LOOK..fr.close.len()).step_by(EVERY), member)
}

/// [`samples_of`]，自己決定哪幾天（`ks`：這檔股票自己的第幾個交易日，至少 [`LOOK`]）
pub fn samples_at(
    sid: &str,
    fr: &Frame,
    vol: Option<&HashMap<NaiveDate, f64>>,
    ks: impl IntoIterator<Item = usize>,
    member: impl Fn(NaiveDate) -> bool,
) -> Vec<Sample> {
    let c = &fr.close;
    let n = c.len();
    let sig = rolling_sig(c, SIG_WIN);
    let (state, confirm) = track(c, &thresholds(&sig));
    let (y, y5, t30) = (turned(&state, H), turned(&state, H5), first_turn(&state, T30));
    let lc: Vec<f64> = c.iter().map(|v| v.ln()).collect();
    let scale = (20.0f64 / 252.0).sqrt();
    let mut out = Vec::new();
    for k in ks {
        let dt = fr.dates[k];
        if !member(dt) || !sig[k].is_finite() || sig[k] <= 0.0 {
            continue;
        }
        let m = sig[k] * 20f64.sqrt();
        let mut x = [0.0; NX];
        for (i, v) in x.iter_mut().enumerate() {
            *v = (lc[k - LOOK + i * STEP] - lc[k]) / m;
        }
        let mut l = [0.0; LOOK];
        for (j, v) in l.iter_mut().enumerate() {
            *v = (lc[k - LOOK + j] - lc[k]) / m;
        }
        let mut f = [f64::NAN; FWD];
        for (j, v) in f.iter_mut().enumerate() {
            if k + 1 + j < n {
                *v = (c[k + 1 + j] / c[k]).ln() / m;
            }
        }
        let v = vol.and_then(|v| v.get(&dt)).copied().unwrap_or(f64::NAN);
        out.push(Sample {
            date: dt,
            sid: sid.to_string(),
            x,
            trend: 3.0 * state[k],
            gap: (confirm[k] / c[k]).ln() / m,
            y: y[k],
            y5: y5[k],
            t30: t30[k],
            up20: if k + H < n { f64::from(u8::from(c[k + H] / c[k] > 1.0)) } else { f64::NAN },
            m,
            v20: if v.is_finite() { v * scale / m } else { f64::NAN },
            f,
            l,
        });
    }
    out
}

/// 全部樣本（照日期、股票代號排）
pub fn build(db: &Path) -> Result<Vec<Sample>> {
    build_as_of(db, None)
}

/// 只用 `until`（含）以前的價格算的樣本：等於那一天跑 Python 的 build() 會得到的（之後的價格不影響以前的數字）
pub fn build_as_of(db: &Path, until: Option<NaiveDate>) -> Result<Vec<Sample>> {
    let conn = open(db)?;
    let mut member: HashSet<(NaiveDate, String)> = HashSet::new();
    let mut st = conn.prepare("SELECT date, stock_id FROM stock_panel WHERE date >= ?1")?;
    for row in st.query_map([PANEL_START], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?)))? {
        let (d, s) = row?;
        member.insert((day(&d)?, s));
    }
    let mut sids: Vec<String> = member.iter().map(|(_, s)| s.clone()).collect::<HashSet<_>>().into_iter().collect();
    sids.sort();
    let mut vol: HashMap<String, HashMap<NaiveDate, f64>> = HashMap::new();
    let mut st = conn.prepare("SELECT date, id, value FROM risk_predictions WHERE model_version = ?1 AND scope = 'stock' AND metric = 'pred_vol_20'")?;
    for row in st.query_map([RISK_MODEL], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)))? {
        let (d, id, v) = row?;
        vol.entry(id).or_default().insert(day(&d)?, v);
    }
    let mut out = Vec::new();
    for sid in &sids {
        let Some(fr) = stock_frame(&conn, sid, until)? else { continue };
        out.extend(samples_of(sid, &fr, vol.get(sid), |d| member.contains(&(d, sid.clone()))));
    }
    out.sort_by(|a, b| a.date.cmp(&b.date).then_with(|| a.sid.cmp(&b.sid)));
    Ok(out)
}

/// 圖庫檔（資料庫旁；ml/shape_analog.py 讀）：說明（JSON）和數字（每一列一個例子，little-endian f64）
pub const LIB_META: &str = "shape_library.json";
pub const LIB_BIN: &str = "shape_library.bin";
/// 圖庫超過幾天才重建（和以前 Python 的快取一樣）
pub const LIB_MAX_AGE: i64 = 30;

/// 圖庫的欄位
pub fn lib_columns() -> Vec<String> {
    let mut c: Vec<String> = (0..NX).map(|i| format!("x{i}")).collect();
    c.extend(["trend", "gap", "y", "up20", "y5", "t30"].map(String::from));
    c.extend((1..=FWD).map(|j| format!("f{j}")));
    c
}

fn lib_values(s: &Sample) -> impl Iterator<Item = f64> + '_ {
    s.x.iter().copied().chain([s.trend, s.gap, s.y, s.up20, s.y5, s.t30]).chain(s.f.iter().copied())
}

/// 圖庫：20 天的結果（有沒有轉向、有沒有漲）都已知的樣本（和 ml/shape_analog.py 的 library() 一樣）
pub fn library_rows(samples: Vec<Sample>) -> Vec<Sample> {
    samples.into_iter().filter(|s| s.y.is_finite() && s.up20.is_finite()).collect()
}

/// 寫圖庫（先寫數字、再寫說明；都先寫到暫存檔再換名字）。`built`：圖庫的日期（過 [`LIB_MAX_AGE`] 天重建）
pub fn write_library(dir: &Path, built: NaiveDate, rows: &[Sample]) -> Result<()> {
    let cols = lib_columns();
    let mut buf = Vec::with_capacity(rows.len() * cols.len() * 8);
    for r in rows {
        for v in lib_values(r) {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    }
    let meta = serde_json::json!({
        "version": 1,
        "built": built.to_string(),
        "made_by": "fincial shape-library（Rust，crates/app/src/shape.rs）",
        "made_at": chrono::Local::now().format("%F %T").to_string(),
        "rows": rows.len(),
        "cols": cols,
        "sid": rows.iter().map(|r| r.sid.as_str()).collect::<Vec<_>>(),
        "date": rows.iter().map(|r| r.date.to_string()).collect::<Vec<_>>(),
    });
    let put = |name: &str, bytes: &[u8]| -> Result<()> {
        let tmp = dir.join(format!("{name}.tmp"));
        std::fs::write(&tmp, bytes).with_context(|| format!("無法寫入 {}", tmp.display()))?;
        std::fs::rename(&tmp, dir.join(name)).with_context(|| format!("無法換成 {name}"))
    };
    put(LIB_BIN, &buf)?;
    put(LIB_META, serde_json::to_string(&meta)?.as_bytes())
}

/// 圖庫的日期；沒有圖庫或數字檔的大小不對是 None
pub fn library_built(dir: &Path) -> Option<NaiveDate> {
    let meta: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(LIB_META)).ok()?).ok()?;
    let want = meta["rows"].as_u64()? * meta["cols"].as_array()?.len() as u64 * 8;
    (std::fs::metadata(dir.join(LIB_BIN)).ok()?.len() == want).then_some(())?;
    meta["built"].as_str()?.parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library_file_round_trips() {
        let dir = std::env::temp_dir().join(format!("fincial_shape_lib_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut a = Sample { date: NaiveDate::from_ymd_opt(2020, 1, 2).unwrap(), sid: "2330".into(), x: [0.5; NX], trend: 3.0, gap: -1.25, y: 1.0, y5: 0.0, t30: f64::NAN, up20: 1.0, m: 0.1, v20: 1.0, f: [0.25; FWD], l: [0.0; LOOK] };
        a.f[29] = f64::NAN;
        let b = Sample { y: f64::NAN, ..a.clone() };
        let rows = library_rows(vec![a.clone(), b]);
        assert_eq!(rows.len(), 1, "結果還不知道的不放進圖庫");
        write_library(&dir, NaiveDate::from_ymd_opt(2026, 12, 3).unwrap(), &rows).unwrap();
        assert_eq!(library_built(&dir), NaiveDate::from_ymd_opt(2026, 12, 3));
        let bytes = std::fs::read(dir.join(LIB_BIN)).unwrap();
        let vals: Vec<f64> = bytes.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().unwrap())).collect();
        let cols = lib_columns();
        assert_eq!(vals.len(), cols.len());
        let at = |name: &str| vals[cols.iter().position(|c| c == name).unwrap()];
        assert_eq!((at("x0"), at("trend"), at("gap"), at("y"), at("up20"), at("f1")), (0.5, 3.0, -1.25, 1.0, 1.0, 0.25));
        assert!(at("t30").is_nan() && at("f30").is_nan());
        std::fs::write(dir.join(LIB_BIN), &bytes[..8]).unwrap();
        assert_eq!(library_built(&dir), None, "數字檔不完整就當作沒有");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn rolling_sig_matches_a_direct_computation() {
        let c: Vec<f64> = (0..80).map(|i| 100.0 * (1.0 + 0.01 * ((i * 7 % 11) as f64 - 5.0) / 5.0).powi(i % 3 + 1)).collect();
        let s = rolling_sig(&c, 60);
        assert!(s[..60].iter().all(|v| v.is_nan()), "第一個報酬沒有，滿 60 個報酬才有");
        let win: Vec<f64> = (11..=70).map(|k| c[k] / c[k - 1] - 1.0).collect();
        let mean = win.iter().sum::<f64>() / 60.0;
        let want = (win.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / 59.0).sqrt();
        assert!((s[70] - want).abs() < 1e-15);
    }

    #[test]
    fn turn_rule_labels_and_first_turn() {
        // 漲到 120、跌到 120 × 0.9 = 108 轉下跌，再漲過 100 × 1.1 轉上漲
        // （浮點數的 100 × 1.1 是 110.00000000000001：剛好 110 不會轉，和 Python 一樣，所以這裡用 112）
        let c = [100.0, 110.0, 120.0, 115.0, 108.0, 100.0, 105.0, 112.0, 113.0];
        let th = [0.10; 9];
        let (state, confirm) = track(&c, &th);
        assert_eq!(state, vec![1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, 1.0, 1.0]);
        assert!((confirm[3] - 108.0).abs() < 1e-12 && (confirm[5] - 110.0).abs() < 1e-12 && (confirm[8] - 113.0 * 0.9).abs() < 1e-12);
        assert!(!track(&[100.0, 120.0, 108.0, 100.0, 110.0], &[0.10; 5]).0[4].is_sign_positive(), "剛好 110 不轉");
        let t2 = turned(&state, 2);
        assert_eq!(&t2[..7], &[0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0]);
        assert!(t2[7].is_nan() && t2[8].is_nan());
        let ft = first_turn(&state, 3);
        assert_eq!(&ft[..6], &[4.0, 3.0, 2.0, 1.0, 3.0, 2.0]);
        assert_eq!(ft[6], 1.0);
        assert!(ft[7].is_nan() && ft[8].is_nan(), "還不到 3 天、也還沒改變");
        assert_eq!(first_turn(&[1.0, 1.0, 1.0, 1.0], 2)[..2], [3.0, 3.0], "2 天內都沒有改變是 3");
    }

    #[test]
    fn samples_follow_the_python_rules() {
        let n = 140;
        let dates: Vec<NaiveDate> = (0..n).map(|i| NaiveDate::from_ymd_opt(2020, 1, 1).unwrap() + chrono::Duration::days(i as i64)).collect();
        let close: Vec<f64> = (0..n).map(|i| 100.0 * (0.002 * i as f64 + 0.03 * ((i * 13 % 7) as f64 - 3.0) / 3.0).exp()).collect();
        let fr = Frame { dates: dates.clone(), close: close.clone(), volume: vec![1.0; close.len()], raw: close.clone() };
        let skip = dates[65];
        let vol: HashMap<NaiveDate, f64> = [(dates[60], 0.3)].into_iter().collect();
        let got = samples_of("x", &fr, Some(&vol), |d| d != skip);
        let ks: Vec<usize> = got.iter().map(|s| dates.iter().position(|d| *d == s.date).unwrap()).collect();
        assert_eq!(ks, vec![60, 70, 75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135], "每 5 天一個、不在面板的那天跳過");
        let s = &got[0];
        let sig = rolling_sig(&close, 60)[60];
        let m = sig * 20f64.sqrt();
        assert_eq!(s.m, m);
        assert!((s.x[1] - ((close[3] / close[60]).ln() / m)).abs() < 1e-12 && (s.l[59] - (close[59] / close[60]).ln() / m).abs() < 1e-12);
        assert!((s.f[29] - (close[90] / close[60]).ln() / m).abs() < 1e-12);
        assert_eq!(s.up20, f64::from(u8::from(close[80] > close[60])));
        assert!((s.v20 - 0.3 * (20.0f64 / 252.0).sqrt() / m).abs() < 1e-15);
        assert!(got[1].v20.is_nan(), "沒有風險模型的預測");
        let last = got.last().unwrap();
        assert!(last.f[3].is_finite() && last.f[4].is_nan() && last.up20.is_nan(), "第 135 天之後只有 4 天");
    }
}

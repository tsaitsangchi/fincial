//! 形狀比對（ml/shape_analog.py 的 predict／chart／turn_curve／library_info）：用 Rust 建的圖庫
//! （data/shape_library.json／.bin，`fincial shape-library`）找最像的 200 個過去例子，算機會、灰色範圍、四種走勢、比較圖。

use std::collections::HashMap;
use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::NaiveDate;
use serde_json::Value;

use super::frames::{OwnSeg, DIM, GAP_W, HALF, K, SCEN};
use super::json::{jo, J};
use super::pd;
use crate::shape::{self, FWD, NX};

/// 比較圖上畫出的最像例子
const N_SHOW: usize = 8;
/// 灰色範圍（200 種走法）的百分位
const QS: [(f64, &str); 5] = [(0.10, "q10"), (0.25, "q25"), (0.50, "q50"), (0.75, "q75"), (0.90, "q90")];

/// 圖庫（和 Python 讀到的相同：之後 30 天的走勢存成 float32）
pub struct Library {
    /// 每列 22 格：形狀 20 格、趨勢、離確認價位
    pub x: Vec<[f64; DIM]>,
    pub y: Vec<f64>,
    pub up: Vec<f64>,
    pub y5: Vec<f64>,
    pub t30: Vec<f64>,
    /// 第 1–30 天（float32 再換回 float64，和 Python 的 meta["fwd"] 相同）
    pub fwd: Vec<[f64; FWD]>,
    pub sid: Vec<String>,
    pub date: Vec<NaiveDate>,
    /// 乘上權重的形狀（離確認價位那一格 ×GAP_W；找最像的用）
    xw: Vec<[f64; DIM]>,
}

fn weighted(x: &[f64; DIM]) -> [f64; DIM] {
    let mut w = *x;
    w[DIM - 1] *= GAP_W;
    w
}

impl Library {
    /// 讀資料庫旁的圖庫；沒有或超過 30 天時重建（和 Python 的 library() 一樣；每晚的 `fincial shape-library` 會先建好）
    pub fn load(db: &Path, today: NaiveDate) -> Result<Self> {
        let dir = db.parent().map_or_else(|| Path::new(".").to_path_buf(), Path::to_path_buf);
        let fresh = shape::library_built(&dir).is_some_and(|b| (today - b).num_days() <= shape::LIB_MAX_AGE);
        if !fresh {
            eprintln!("形狀比對圖庫沒有或超過 30 天，重建");
            shape::write_library(&dir, today, &shape::library_rows(shape::build(db)?))?;
        }
        Self::read(&dir)
    }

    pub fn read(dir: &Path) -> Result<Self> {
        let meta: Value = serde_json::from_str(&std::fs::read_to_string(dir.join(shape::LIB_META)).context("讀不到圖庫說明")?)?;
        let cols: Vec<String> = serde_json::from_value(meta["cols"].clone())?;
        let n = meta["rows"].as_u64().context("圖庫列數")? as usize;
        let bytes = std::fs::read(dir.join(shape::LIB_BIN)).context("讀不到圖庫")?;
        if bytes.len() != n * cols.len() * 8 {
            bail!("圖庫數字檔的大小不對");
        }
        let at = |name: &str| cols.iter().position(|c| c == name).with_context(|| format!("圖庫少了 {name}"));
        let xi: Vec<usize> =
            (0..NX).map(|i| at(&format!("x{i}"))).chain(["trend", "gap"].map(at)).collect::<Result<_>>()?;
        let fi: Vec<usize> = (1..=FWD).map(|j| at(&format!("f{j}"))).collect::<Result<_>>()?;
        let (iy, iu, i5, it) = (at("y")?, at("up20")?, at("y5")?, at("t30")?);
        let w = cols.len();
        let val = |r: usize, c: usize| f64::from_le_bytes(bytes[(r * w + c) * 8..(r * w + c) * 8 + 8].try_into().expect("8 bytes"));
        let mut lib = Library {
            x: Vec::with_capacity(n),
            y: Vec::with_capacity(n),
            up: Vec::with_capacity(n),
            y5: Vec::with_capacity(n),
            t30: Vec::with_capacity(n),
            fwd: Vec::with_capacity(n),
            sid: serde_json::from_value(meta["sid"].clone())?,
            date: serde_json::from_value::<Vec<String>>(meta["date"].clone())?
                .iter()
                .map(|d| d.parse().context("圖庫日期"))
                .collect::<Result<_>>()?,
            xw: Vec::with_capacity(n),
        };
        for r in 0..n {
            let x: [f64; DIM] = std::array::from_fn(|j| val(r, xi[j]));
            lib.xw.push(weighted(&x));
            lib.x.push(x);
            lib.y.push(val(r, iy));
            lib.up.push(val(r, iu));
            lib.y5.push(val(r, i5));
            lib.t30.push(val(r, it));
            lib.fwd.push(std::array::from_fn(|j| f64::from(val(r, fi[j]) as f32)));
        }
        Ok(lib)
    }

    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    /// 最像的 K 個（由最像到最不像；一樣像的照圖庫的順序）。`rows`：只在這些列裡找（None = 全部）
    pub fn nearest(&self, shape: &[f64; DIM], rows: Option<&[usize]>) -> Vec<usize> {
        let q = weighted(shape);
        let d = |i: usize| -> f64 { self.xw[i].iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum() };
        let mut all: Vec<(f64, usize)> = match rows {
            Some(r) => r.iter().map(|&i| (d(i), i)).collect(),
            None => (0..self.len()).map(|i| (d(i), i)).collect(),
        };
        let k = K.min(all.len());
        if k == 0 {
            return Vec::new();
        }
        let cmp = |a: &(f64, usize), b: &(f64, usize)| pd::cmp_nan_last(a.0, b.0).then(a.1.cmp(&b.1));
        if k < all.len() {
            all.select_nth_unstable_by(k - 1, cmp);
            all.truncate(k);
        }
        all.sort_unstable_by(cmp);
        all.into_iter().map(|x| x.1).collect()
    }

    /// 200 個例子裡 20 個交易日內確認轉向的比例、20 個交易日後上漲的比例（原始比例）
    pub fn shares(&self, near: &[usize]) -> (f64, f64) {
        let y: Vec<f64> = near.iter().map(|&i| self.y[i]).collect();
        let u: Vec<f64> = near.iter().map(|&i| self.up[i]).collect();
        (pd::np_mean(&y), pd::np_mean(&u))
    }

    /// 接下來第 1–30 個交易日以前確認轉向的機會（turn_30.md 的 B）
    pub fn turn_curve(&self, near: &[usize], walk: &[f64]) -> Vec<f64> {
        let mut out = Vec::with_capacity(FWD);
        let mut best = f64::NEG_INFINITY;
        for (j, w) in walk.iter().enumerate() {
            let k = (j + 1) as f64;
            let (mut hit, mut known) = (0u32, 0u32);
            for &i in near {
                let t = self.t30[i];
                if !t.is_nan() || j + 1 <= 20 {
                    known += 1;
                    if t <= k {
                        hit += 1;
                    }
                }
            }
            let share = f64::from(hit) / f64::from(known.max(1));
            let v = (w + share) / 2.0;
            best = if v.is_nan() || best.is_nan() { f64::NAN } else { best.max(v) };
            out.push(best);
        }
        out
    }

    /// 圖庫的大小（頁面說明用）
    pub fn info(&self) -> J {
        let stocks: std::collections::HashSet<&String> = self.sid.iter().collect();
        jo! {"count" => self.len(), "stocks" => stocks.len(),
             "from" => self.date.iter().min().map(|d| d.to_string()), "to" => self.date.iter().max().map(|d| d.to_string())}
    }

    /// 一檔股票的比較圖與模擬走勢（ml/shape_analog.py 的 chart）
    #[allow(clippy::too_many_arguments)]
    pub fn chart(
        &self,
        latest: f64,
        move20: f64,
        close: &[f64],
        start: &str,
        near: &[usize],
        names: &HashMap<String, String>,
        curves: &J,
        sid: &str,
        own: &[OwnSeg],
        shape: &[f64; DIM],
    ) -> J {
        let to_price = |v: &[f64]| -> Vec<f64> { v.iter().map(|t| pd::sig5(latest * (t * move20).exp())).collect() };
        let f: Vec<&[f64; FWD]> = near.iter().map(|&i| &self.fwd[i]).collect();
        let mut band = J::obj();
        for (q, name) in QS {
            let line: Vec<f64> = (0..FWD)
                .map(|j| {
                    let mut col: Vec<f64> = f.iter().map(|r| r[j]).filter(|v| !v.is_nan()).collect();
                    if col.is_empty() { f64::NAN } else { pd::np_quantile(&mut col, q) }
                })
                .collect();
            let mut v = vec![pd::sig5(latest)];
            v.extend(to_price(&line));
            band.set(name, v);
        }
        let full: Vec<usize> = near.iter().copied().filter(|&i| !self.fwd[i].iter().any(|v| v.is_nan())).collect();
        let mut shown = Vec::new();
        let mut seen: Vec<(&str, NaiveDate)> = Vec::new();
        for &i in &full {
            let (s, day) = (self.sid[i].as_str(), self.date[i]);
            if seen.iter().any(|(t, d)| *t == s && (day - *d).num_days().abs() < 30) {
                continue;
            }
            seen.push((s, day));
            let mut back = self.x[i][..NX].to_vec();
            back.push(0.0);
            shown.push(jo! {"stock_id" => s, "name" => names.get(s).cloned().unwrap_or_default(), "date" => day.to_string(),
                            "back" => to_price(&back), "fwd" => to_price(&self.fwd[i])});
            if shown.len() == N_SHOW {
                break;
            }
        }
        let code: Vec<usize> = full
            .iter()
            .map(|&i| {
                let r = &self.fwd[i];
                (if r[HALF - 1] > 0.0 { 0 } else { 2 }) + (if r[FWD - 1] - r[HALF - 1] > 0.0 { 0 } else { 1 })
            })
            .collect();
        let nfull = full.len() as f64;
        let raw: Vec<f64> = (0..4).map(|s| code.iter().filter(|&&c| c == s).count() as f64 / nfull).collect();
        let mut cal = raw.clone();
        if curves.truthy() {
            let c2: Vec<f64> = (0..4).map(|s| pd::np_interp(raw[s], &curves.at(&[SCEN[s], "x"]).f64s(), &curves.at(&[SCEN[s], "y"]).f64s())).collect();
            let sum = pd::np_sum(&c2);
            cal = if sum > 0.0 { c2.iter().map(|v| v / sum).collect() } else { raw.clone() };
        }
        let scenarios: Vec<J> = (0..4)
            .map(|s| {
                let rows: Vec<&[f64; FWD]> = full.iter().zip(&code).filter(|(_, c)| **c == s).map(|(&i, _)| &self.fwd[i]).collect();
                let path = (!rows.is_empty()).then(|| {
                    let med: Vec<f64> = (0..FWD)
                        .map(|j| {
                            let mut col: Vec<f64> = rows.iter().map(|r| r[j]).collect();
                            pd::np_median(&mut col)
                        })
                        .collect();
                    let mut v = vec![pd::sig5(latest)];
                    v.extend(to_price(&med));
                    v
                });
                jo! {"name" => SCEN[s], "p" => cal[s], "p_raw" => raw[s], "n" => rows.len(), "path" => path}
            })
            .collect();
        let lim = near.iter().map(|&i| super::frames::distance(&self.x[i], shape)).fold(f64::NEG_INFINITY, f64::max);
        let lim = if near.is_empty() { None } else { Some(lim) };
        let own_out: Vec<J> = own
            .iter()
            .map(|s| {
                jo! {"date" => s.date.to_string(), "up" => s.up, "ret" => s.ret, "scenario" => s.scenario,
                     "back" => to_price(&s.back), "fwd" => to_price(&s.fwd), "as_close" => lim.map(|l| s.dist <= l)}
            })
            .collect();
        jo! {
            "start" => start, "close" => close.iter().map(|v| pd::sig5(*v)).collect::<Vec<_>>(), "band" => band,
            "matches" => shown, "scenarios" => scenarios, "own" => own_out,
            "own_in_examples" => if sid.is_empty() { 0 } else { near.iter().filter(|&&i| self.sid[i] == sid).count() },
        }
    }
}

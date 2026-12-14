//! 個股未來走勢：一天一天往前推、每天重新比對（docs/preregistration/stock_path_daily.md，2026-12-14 事先設定）。
//!
//! 使用者 2026-12-14 說「未來方向走勢可以每產生下一天走勢後，就再重新以新走勢線圖，再回頭去找最接近的過去走勢，
//! 來產生第二天的走勢」「以此類推到未來的30天的交易日」。
//!
//! - 資料：ml/stock_path_export.py 寫的 CSV（形狀比對的樣本、之後 30 天的走勢、以前 60 天的走勢；都 ÷ m）。
//! - 一天一天往前推（[`simulate`]）：今天的形狀找最像的 [`K`] 個過去例子，抽一個、拿它隔天的漲跌當模擬的下一天，
//!   接上去重算形狀、趨勢、確認價位，再找、再抽……推到第 [`HORIZON`] 天；每個樣本 [`PATHS`] 條。
//! - 對照：灰色範圍（風險模型，[`band`]）、頁面的一個月方向機率（最像的 200 個例子的上漲比例＋保序校準）。

use std::path::Path;

use anyhow::{bail, Context, Result};
use chrono::NaiveDate;

use crate::stockdir_ai::Rng;

/// 形狀看以前幾個交易日、每幾天一點（和 ml/shape_analog_check.py 相同）
pub const LOOK: usize = 60;
pub const STEP: usize = 3;
pub const NX: usize = LOOK / STEP;
/// 比對的座標：20 點形狀、趨勢、離確認價位
pub const DIM: usize = NX + 2;
/// 最像的幾個例子
pub const K: usize = 200;
/// 「離確認價位多遠」的權重（形狀比對第二版）
pub const GAP_W: f64 = 10.0;
/// 推到第幾個交易日
pub const HORIZON: usize = 30;
/// 每個樣本跑幾條
pub const PATHS: usize = 50;
/// 每一檔每幾個樣本取一個
pub const EVERY: usize = 4;
/// 亂數種子（加上樣本的編號）
pub const SEED: u64 = 20_261_214;
/// 圖庫只用每年 1 月 1 日前幾天以前的例子
pub const GAP_DAYS: i64 = 30;
/// 方向看第幾天
pub const DIR_DAY: usize = 20;
/// 標準常態的 75% 分位數（灰色範圍的 25%、75%）
pub const Z75: f64 = 0.674_489_750_196_081_7;
/// 兩條虛線的分位數
pub const QS: [f64; 2] = [0.25, 0.75];

/// 一個樣本：一檔股票的一天
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub date: NaiveDate,
    pub sid: String,
    /// 這一檔今天平常一個月的漲跌幅度（20 日波動）
    pub m: f64,
    /// 3 × 趨勢（上漲 1、下跌 −1）
    pub trend: f64,
    /// 離確認價位多遠（÷ m 的對數）
    pub gap: f64,
    /// 風險模型預測的 20 日波動 ÷ m（沒有是 NaN）
    pub v20: f64,
    /// 20 個交易日後比今天高（1／0；還不知道是 None）
    pub up20: Option<f64>,
    /// 之後第 1–30 天的走勢（÷ m 的對數報酬；還不知道是 NaN）
    pub f: Vec<f64>,
    /// 以前 60 天（第 k−60 到 k−1 天）的走勢（÷ m 的對數；今天是 0）
    pub l: Vec<f64>,
}

impl Row {
    /// 今天比對用的座標（和 ml/shape_analog_check.py 的 weighted() 一樣）
    pub fn point(&self) -> [f64; DIM] {
        let mut p = [0.0; DIM];
        for (i, v) in p.iter_mut().take(NX).enumerate() {
            *v = self.l[i * STEP];
        }
        p[NX] = self.trend;
        p[NX + 1] = self.gap * GAP_W;
        p
    }
}

/// 讀 ml/stock_path_export.py 寫的 CSV
pub fn load(path: &Path) -> Result<Vec<Row>> {
    let text = std::fs::read_to_string(path).with_context(|| format!("無法讀取 {}（先跑 ml/stock_path_export.py）", path.display()))?;
    parse(&text)
}

/// [`load`] 的內容部分（測試用）
pub fn parse(text: &str) -> Result<Vec<Row>> {
    let mut lines = text.lines();
    let head: Vec<&str> = lines.next().context("CSV 是空的")?.split(',').collect();
    let col = |name: &str| head.iter().position(|h| *h == name).with_context(|| format!("CSV 少了 {name} 欄"));
    let (di, si, mi, ti, gi, vi, ui) = (col("date")?, col("sid")?, col("m")?, col("trend")?, col("gap")?, col("v20")?, col("up20")?);
    let fi: Vec<usize> = (1..=HORIZON).map(|j| col(&format!("f{j}"))).collect::<Result<_>>()?;
    let li: Vec<usize> = (0..LOOK).map(|j| col(&format!("L{j}"))).collect::<Result<_>>()?;
    let num = |s: &str| if s.is_empty() { f64::NAN } else { s.parse::<f64>().unwrap_or(f64::NAN) };
    let mut out = Vec::new();
    for (k, line) in lines.enumerate() {
        let c: Vec<&str> = line.split(',').collect();
        if c.len() != head.len() {
            bail!("CSV 第 {} 行的欄數不對", k + 2);
        }
        out.push(Row {
            date: c[di].parse().with_context(|| format!("CSV 第 {} 行的日期", k + 2))?,
            sid: c[si].to_string(),
            m: num(c[mi]),
            trend: num(c[ti]),
            gap: num(c[gi]),
            v20: num(c[vi]),
            up20: Some(num(c[ui])).filter(|v| v.is_finite()),
            f: fi.iter().map(|&i| num(c[i])).collect(),
            l: li.iter().map(|&i| num(c[i])).collect(),
        });
    }
    Ok(out)
}

/// 圖庫：某一天以前、結果已知的例子
pub struct Library {
    /// 每一列 [`DIM`] 個比對座標（攤平）
    x: Vec<f64>,
    /// 隔天的漲跌（÷ 它自己的 m）
    pub next: Vec<f64>,
    /// 之後第 1–30 天（÷ m；NaN＝還不知道），一列 [`HORIZON`] 個
    pub fwd: Vec<f64>,
    /// 20 個交易日後有沒有上漲
    pub up20: Vec<f64>,
}

impl Library {
    /// `before` 以前（不含）、20 天的結果已知、座標都有的例子（和頁面的圖庫相同）
    pub fn build(rows: &[Row], before: NaiveDate) -> Self {
        let mut lib = Library { x: Vec::new(), next: Vec::new(), fwd: Vec::new(), up20: Vec::new() };
        for r in rows.iter().filter(|r| r.date < before) {
            let (Some(up), true) = (r.up20, r.f[0].is_finite()) else { continue };
            let p = r.point();
            if p.iter().any(|v| !v.is_finite()) {
                continue;
            }
            lib.x.extend_from_slice(&p);
            lib.next.push(r.f[0]);
            lib.fwd.extend_from_slice(&r.f);
            lib.up20.push(up);
        }
        lib
    }

    pub fn len(&self) -> usize {
        self.next.len()
    }

    pub fn is_empty(&self) -> bool {
        self.next.is_empty()
    }

    /// 最像的 `k` 個（距離由近到遠；一樣近的照圖庫的順序）。`buf` 是重複用的計算空間
    pub fn nearest(&self, q: &[f64; DIM], k: usize, buf: &mut Vec<(f64, u32)>) -> Vec<u32> {
        buf.clear();
        for (i, row) in self.x.chunks_exact(DIM).enumerate() {
            let d: f64 = row.iter().zip(q).map(|(a, b)| (a - b) * (a - b)).sum();
            buf.push((d, i as u32));
        }
        let k = k.min(buf.len());
        if k == 0 {
            return Vec::new();
        }
        let cmp = |a: &(f64, u32), b: &(f64, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
        if k < buf.len() {
            buf.select_nth_unstable_by(k - 1, cmp);
        }
        let mut top: Vec<(f64, u32)> = buf[..k].to_vec();
        top.sort_unstable_by(cmp);
        top.into_iter().map(|x| x.1).collect()
    }
}

/// 轉向的規則（ml/turn_probability_check.py 的 track()），用 ÷ m 的對數價格算：
/// 上漲趨勢時跌破「最高點 ×（1 − 門檻）」轉成下跌，下跌趨勢時漲過「最低點 ×（1 ＋ 門檻）」轉成上漲
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Trend {
    pub up: bool,
    /// 這一段趨勢的最高點（上漲）或最低點（下跌）
    pub ext: f64,
    /// ln(1 − 門檻) ÷ m（負的）、ln(1 ＋ 門檻) ÷ m
    dn: f64,
    upth: f64,
}

impl Trend {
    /// 今天的狀態：門檻＝max(2m, 10%)；最高（低）點從「離確認價位多遠」倒推
    pub fn start(r: &Row) -> Option<Self> {
        let th = (2.0 * r.m).max(0.10);
        if !(r.m > 0.0) || th >= 1.0 || !r.gap.is_finite() || r.trend == 0.0 {
            return None;
        }
        let (dn, upth) = ((1.0 - th).ln() / r.m, (1.0 + th).ln() / r.m);
        let up = r.trend > 0.0;
        Some(Trend { up, ext: r.gap - if up { dn } else { upth }, dn, upth })
    }

    /// 接上新的一天（÷ m 的對數價格）
    pub fn step(&mut self, v: f64) {
        if self.up {
            if v > self.ext {
                self.ext = v;
            } else if v <= self.ext + self.dn {
                self.up = false;
                self.ext = v;
            }
        } else if v < self.ext {
            self.ext = v;
        } else if v >= self.ext + self.upth {
            self.up = true;
            self.ext = v;
        }
    }

    /// 確認轉向的價位（÷ m 的對數價格）
    pub fn confirm(&self) -> f64 {
        self.ext + if self.up { self.dn } else { self.upth }
    }
}

/// 走勢 `p`（÷ m 的對數價格，最後一個是「今天」）和趨勢狀態的比對座標
pub fn point_of(p: &[f64], tr: &Trend) -> [f64; DIM] {
    let c = p.len() - 1;
    let now = p[c];
    let mut x = [0.0; DIM];
    for (i, v) in x.iter_mut().take(NX).enumerate() {
        *v = p[c - LOOK + i * STEP] - now;
    }
    x[NX] = if tr.up { 3.0 } else { -3.0 };
    x[NX + 1] = (tr.confirm() - now) * GAP_W;
    x
}

/// 一個樣本的模擬：[`PATHS`] 條、每條第 1–[`HORIZON`] 天（÷ m 的對數報酬），和今天最像的 [`K`] 個例子（不重新比對的做法用）
pub struct Sim {
    pub paths: Vec<[f64; HORIZON]>,
    pub first: Vec<u32>,
}

/// 一天一天往前推（事先設定的方法 A）。今天的狀態算不出來（m、門檻、確認價位不合理）是 None
pub fn simulate(row: &Row, lib: &Library, seed: u64, buf: &mut Vec<(f64, u32)>) -> Option<Sim> {
    let start = Trend::start(row)?;
    if row.l.len() != LOOK || row.l.iter().any(|v| !v.is_finite()) || lib.is_empty() {
        return None;
    }
    let first = lib.nearest(&row.point(), K, buf);
    let mut rng = Rng(seed);
    let mut paths = Vec::with_capacity(PATHS);
    for _ in 0..PATHS {
        let mut p: Vec<f64> = Vec::with_capacity(LOOK + 1 + HORIZON);
        p.extend_from_slice(&row.l);
        p.push(0.0);
        let mut tr = start;
        let mut path = [0.0; HORIZON];
        for (t, slot) in path.iter_mut().enumerate() {
            let near = if t == 0 { first.clone() } else { lib.nearest(&point_of(&p, &tr), K, buf) };
            let a = near[rng.below(near.len())] as usize;
            let v = p[p.len() - 1] + lib.next[a];
            p.push(v);
            tr.step(v);
            *slot = v;
        }
        paths.push(path);
    }
    Some(Sim { paths, first })
}

/// 分位數（和 numpy 預設的線性內插一樣）；`v` 不能是空的，會被排序
pub fn quantile(v: &mut [f64], q: f64) -> f64 {
    v.sort_unstable_by(f64::total_cmp);
    let h = q * (v.len() - 1) as f64;
    let lo = h.floor() as usize;
    let hi = (lo + 1).min(v.len() - 1);
    v[lo] + (h - lo as f64) * (v[hi] - v[lo])
}

/// 分位數損失（pinball loss）
pub fn pinball(q: f64, y: f64, f: f64) -> f64 {
    let e = y - f;
    if e >= 0.0 { q * e } else { (q - 1.0) * e }
}

/// 灰色範圍（風險模型）第 `t` 天（1 起）的分位數（÷ m 的對數報酬）：以今天為中心，z × v20 × √(t/20)
pub fn band(v20: f64, t: usize, q: f64) -> f64 {
    let z = if q < 0.5 { -Z75 } else { Z75 };
    z * v20 * (t as f64 / 20.0).sqrt()
}

/// 現在的直線虛線第 `t` 天（1–20）的位置（÷ m 的對數報酬）：頁面的價格軸是直的，
/// 線從今天的價格直線畫到灰色範圍第 20 天的 25%、75%
pub fn line(v20: f64, m: f64, t: usize, q: f64) -> f64 {
    let end = (band(v20, DIR_DAY, q) * m).exp() - 1.0;
    (1.0 + end * t as f64 / DIR_DAY as f64).ln() / m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(date: &str, l: Vec<f64>, trend: f64, gap: f64, m: f64) -> Row {
        Row { date: date.parse().unwrap(), sid: "x".into(), m, trend, gap, v20: 1.0, up20: Some(1.0), f: vec![0.1; HORIZON], l }
    }

    #[test]
    fn csv_reads_every_column() {
        let mut head = vec!["date".to_string(), "sid".into(), "m".into(), "trend".into(), "gap".into(), "v20".into(), "up20".into()];
        head.extend((1..=HORIZON).map(|j| format!("f{j}")));
        head.extend((0..LOOK).map(|j| format!("L{j}")));
        let mut vals = vec!["2020-01-02".to_string(), "2330".into(), "0.08".into(), "3".into(), "-1.5".into(), "".into(), "1".into()];
        vals.extend((1..=HORIZON).map(|j| if j > 25 { String::new() } else { format!("{}", j as f64 / 100.0) }));
        vals.extend((0..LOOK).map(|j| format!("{}", -((LOOK - j) as f64) / 10.0)));
        let rows = parse(&format!("{}\n{}\n", head.join(","), vals.join(","))).unwrap();
        let r = &rows[0];
        assert_eq!((r.sid.as_str(), r.m, r.trend, r.gap, r.up20), ("2330", 0.08, 3.0, -1.5, Some(1.0)));
        assert!(r.v20.is_nan() && r.f[24] == 0.25 && r.f[25].is_nan() && r.l[0] == -6.0 && r.l[59] == -0.1);
        let p = r.point();
        assert_eq!((p[0], p[1], p[NX - 1], p[NX], p[NX + 1]), (-6.0, -5.7, -0.3, 3.0, -15.0));
        assert!(parse("date,sid\n").is_err(), "少欄位");
    }

    /// ml/turn_probability_check.py 的 track()（用價格算），拿來對照
    fn track(c: &[f64], th: f64) -> Vec<(bool, f64)> {
        let (mut up, mut e) = (true, c[0]);
        c.iter()
            .map(|&v| {
                if up {
                    if v > e {
                        e = v;
                    } else if v <= e * (1.0 - th) {
                        up = false;
                        e = v;
                    }
                } else if v < e {
                    e = v;
                } else if v >= e * (1.0 + th) {
                    up = true;
                    e = v;
                }
                (up, if up { e * (1.0 - th) } else { e * (1.0 + th) })
            })
            .collect()
    }

    #[test]
    fn turn_rule_matches_the_price_version() {
        let mut rng = Rng(7);
        let m = 0.09;
        let th = (2.0 * m as f64).max(0.10);
        let mut c = vec![100.0];
        for _ in 0..400 {
            let r = (rng.below(2001) as f64 / 1000.0 - 1.0) * 0.05;
            c.push(c[c.len() - 1] * (1.0 + r));
        }
        let want = track(&c, th);
        // 從第 100 天的狀態接著走，每一天的趨勢、確認價位都和用價格算的一樣
        let k = 100;
        let (up, conf) = want[k];
        let r = row("2020-01-02", vec![0.0; LOOK], if up { 3.0 } else { -3.0 }, (conf / c[k]).ln() / m, m);
        let mut tr = Trend::start(&r).unwrap();
        let mut flips = 0;
        for j in k + 1..c.len() {
            let before = tr.up;
            tr.step((c[j] / c[k]).ln() / m);
            flips += usize::from(tr.up != before);
            assert_eq!(tr.up, want[j].0, "第 {j} 天的趨勢");
            assert!((tr.confirm() - (want[j].1 / c[k]).ln() / m).abs() < 1e-9, "第 {j} 天的確認價位");
        }
        assert!(flips > 2, "測試要真的有轉向：{flips}");
        assert!(Trend::start(&row("2020-01-02", vec![0.0; LOOK], 3.0, -1.0, 0.6)).is_none(), "門檻 ≥ 100% 算不出來");
    }

    #[test]
    fn nearest_matches_a_full_sort_and_breaks_ties_by_order() {
        let mut rng = Rng(3);
        let rows: Vec<Row> = (0..500)
            .map(|i| {
                let l: Vec<f64> = (0..LOOK).map(|_| (rng.below(7) as f64) / 2.0).collect();
                let mut r = row("2019-01-02", l, if i % 2 == 0 { 3.0 } else { -3.0 }, (rng.below(5) as f64) / 4.0, 0.1);
                r.f[0] = i as f64;
                r
            })
            .collect();
        let lib = Library::build(&rows, "2020-01-01".parse().unwrap());
        assert_eq!(lib.len(), 500);
        assert!(Library::build(&rows, "2019-01-02".parse().unwrap()).is_empty(), "當天的不算");
        let mut buf = Vec::new();
        for qi in [0usize, 17, 250] {
            let q = rows[qi].point();
            let got = lib.nearest(&q, 40, &mut buf);
            let mut all: Vec<(f64, u32)> = rows.iter().enumerate().map(|(i, r)| (r.point().iter().zip(&q).map(|(a, b)| (a - b) * (a - b)).sum(), i as u32)).collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            assert_eq!(got, all[..40].iter().map(|x| x.1).collect::<Vec<_>>());
            assert_eq!(got[0], qi as u32, "自己最像");
        }
    }

    #[test]
    fn simulation_rebuilds_the_shape_each_day_and_repeats_exactly() {
        // 圖庫每個例子隔天都漲 0.2（÷ m）：每條走法都是 0.2、0.4…，形狀每天跟著變
        let l: Vec<f64> = (0..LOOK).map(|j| -0.01 * (LOOK - j) as f64).collect();
        let today = row("2021-03-01", l.clone(), 3.0, -2.0, 0.08);
        assert_eq!(point_of(&[l.clone(), vec![0.0]].concat(), &Trend::start(&today).unwrap())[..NX], today.point()[..NX], "今天的形狀和匯出的一樣");
        let gap0 = point_of(&[l.clone(), vec![0.0]].concat(), &Trend::start(&today).unwrap())[NX + 1];
        assert!((gap0 - today.point()[NX + 1]).abs() < 1e-12, "離確認價位多遠也一樣");
        let lib_rows: Vec<Row> = (0..300)
            .map(|i| {
                let mut r = row("2020-01-02", (0..LOOK).map(|j| ((i * 7 + j) % 13) as f64 / 10.0 - 0.6).collect(), 3.0, -1.0, 0.08);
                r.f[0] = 0.2;
                r
            })
            .collect();
        let lib = Library::build(&lib_rows, "2021-01-01".parse().unwrap());
        let mut buf = Vec::new();
        let a = simulate(&today, &lib, 5, &mut buf).unwrap();
        let b = simulate(&today, &lib, 5, &mut buf).unwrap();
        assert_eq!(a.paths, b.paths, "同樣的種子，同樣的走法");
        assert_eq!((a.paths.len(), a.first.len()), (PATHS, K));
        for p in &a.paths {
            for (t, v) in p.iter().enumerate() {
                assert!((v - 0.2 * (t + 1) as f64).abs() < 1e-12);
            }
        }
        // 不同的種子會抽到不同的例子（隔天的漲跌不一樣時，走法就不一樣）
        let mixed: Vec<Row> = lib_rows.iter().enumerate().map(|(i, r)| Row { f: { let mut f = r.f.clone(); f[0] = (i % 9) as f64 / 10.0 - 0.4; f }, ..r.clone() }).collect();
        let lib2 = Library::build(&mixed, "2021-01-01".parse().unwrap());
        let c = simulate(&today, &lib2, 5, &mut buf).unwrap();
        let d = simulate(&today, &lib2, 6, &mut buf).unwrap();
        assert_ne!(c.paths, d.paths);
        assert!(simulate(&row("2021-03-01", l, 0.0, -2.0, 0.08), &lib, 5, &mut buf).is_none(), "沒有趨勢就算不出來");
    }

    #[test]
    fn quantiles_losses_and_band() {
        let mut v = vec![4.0, 1.0, 3.0, 2.0];
        assert_eq!(quantile(&mut v, 0.25), 1.75, "和 numpy 一樣的線性內插");
        assert_eq!(quantile(&mut v, 0.5), 2.5);
        assert_eq!(quantile(&mut [7.0], 0.75), 7.0);
        assert_eq!(pinball(0.25, 1.0, 0.0), 0.25);
        assert_eq!(pinball(0.25, -1.0, 0.0), 0.75);
        assert_eq!(pinball(0.75, 2.0, 1.0), 0.75);
        assert!((band(1.0, 20, 0.75) - Z75).abs() < 1e-15 && (band(2.0, 5, 0.25) + Z75).abs() < 1e-15);
        assert!((line(1.0, 0.1, 20, 0.25) - band(1.0, 20, 0.25)).abs() < 1e-12, "第 20 天就是灰色範圍");
        let half = (1.0 + ((Z75 * 0.1).exp() - 1.0) / 2.0).ln() / 0.1;
        assert!((line(1.0, 0.1, 10, 0.75) - half).abs() < 1e-12, "價格上的一半，不是對數的一半");
        assert!(line(1.0, 0.1, 10, 0.75) > Z75 / 2.0, "價格直線在對數上比較高（指數是凸的）");
    }
}

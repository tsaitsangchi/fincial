//! 短期大跌後的反彈、短期大漲後的拉回（ml/free_turning.py 第 4 項；docs/preregistration/free_turning_v1.md、pullback_5d.md）。
//!
//! 每月重訓一次：5 天跌（漲）超過 2 個合理波動的股票裡，誰之後 5 個交易日比較可能跑贏（跑輸）加權指數。
//! 2016–2020 訓練、2021 起檢驗；上線的模型用 2016 起全部已知結果的日子。結果寫進 free_turning.json，
//! 每晚由 [`super::pattern::short_rebound`] 拿來排今天的名單。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use anyhow::{Context, Result};
use chrono::NaiveDate;

use super::frames;
use super::json::{J, jo};
use super::nprng::Pcg64;
use super::pattern::{Panel, Returns, TOP, split, taiex_open_tr};
use super::pd;
use crate::shape;

pub const FILE: &str = "free_turning.json";
/// 幾天重訓一次
pub const RETRAIN_DAYS: i64 = 30;
/// 大跌、大漲：5 日漲跌超過幾個合理波動
pub const BIG: f64 = 2.0;
/// 之後幾個交易日
const H: usize = 5;
const C: f64 = 0.1;
const COST: f64 = 0.003;
/// ml/free_turning.py 的亂數種子
const SEED: u64 = 20_261_202;
pub const FEATS: [&str; 13] =
    ["z5", "z1", "volreg", "vr5_20", "f_hold", "f_shrinkbreak", "dd60s", "gap20", "m_z5", "m_volreg", "m_hv", "b20", "bnl"];

/// 反彈（大跌之後）或拉回（大漲之後）
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Side {
    Rebound,
    Pullback,
}

impl Side {
    /// 在 free_turning.json 裡的名字、名單的名字、模型紀錄的名字
    pub fn key(self) -> &'static str {
        match self {
            Side::Rebound => "第 4 項",
            Side::Pullback => "漲多拉回",
        }
    }

    pub fn list_key(self) -> &'static str {
        match self {
            Side::Rebound => "短期反彈名單",
            Side::Pullback => "漲多拉回名單",
        }
    }

    pub fn model(self) -> &'static str {
        match self {
            Side::Rebound => "短期反彈模型",
            Side::Pullback => "漲多拉回模型",
        }
    }

    /// 這一天算不算候選
    pub fn is_candidate(self, z5: f64) -> bool {
        match self {
            Side::Rebound => z5 <= -BIG,
            Side::Pullback => z5 >= BIG,
        }
    }

    /// 反彈看跑贏多少、拉回看跑輸多少
    fn sign(self) -> f64 {
        match self {
            Side::Rebound => 1.0,
            Side::Pullback => -1.0,
        }
    }
}

/// 一個候選：哪天、哪一檔、13 個數字、之後 5 日的超額（還不知道是 NaN）
struct Case {
    day: usize,
    stock: usize,
    x: [f64; 13],
    ex: f64,
}

/// 平均、標準差、邏輯迴歸
struct Model {
    mu: Vec<f64>,
    sd: Vec<f64>,
    b: f64,
    w: Vec<f64>,
}

impl Model {
    /// 缺的當作平均
    fn fit(rows: &[&Case], sign: f64) -> Model {
        let cols: Vec<Vec<f64>> = (0..FEATS.len()).map(|j| rows.iter().map(|r| r.x[j]).collect()).collect();
        let (mut mu, mut sd) = (Vec::new(), Vec::new());
        for c in &cols {
            let ok: Vec<f64> = c.iter().copied().filter(|v| !v.is_nan()).collect();
            let m = pd::np_mean(&ok);
            let s = (ok.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / (ok.len() as f64 - 1.0)).sqrt();
            mu.push(m);
            sd.push(if s == 0.0 { 1.0 } else { s });
        }
        let z: Vec<Vec<f64>> = cols.iter().zip(mu.iter().zip(&sd)).map(|(c, (m, s))| c.iter().map(|v| if v.is_nan() { 0.0 } else { (v - m) / s }).collect()).collect();
        let y: Vec<f64> = rows.iter().map(|r| f64::from(u8::from(sign * r.ex > 0.0))).collect();
        let (b, w) = fincial_features::train::logistic_l2(&z, &y, C);
        Model { mu, sd, b, w }
    }

    fn p(&self, x: &[f64; 13]) -> f64 {
        let dot: f64 = x.iter().enumerate().map(|(j, v)| if v.is_nan() { 0.0 } else { (v - self.mu[j]) / self.sd[j] * self.w[j] }).sum();
        1.0 / (1.0 + (-(dot + self.b)).exp())
    }
}

/// 排得對不對（0.5 是亂猜）
pub(crate) fn auc(y: &[bool], p: &[f64]) -> f64 {
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[a].total_cmp(&p[b]));
    let (pos, mut sum, mut i) = (y.iter().filter(|v| **v).count() as f64, 0.0, 0);
    while i < order.len() {
        let mut j = i;
        while j + 1 < order.len() && p[order[j + 1]] == p[order[i]] {
            j += 1;
        }
        let rank = (i + j) as f64 / 2.0 + 1.0;
        sum += rank * order[i..=j].iter().filter(|&&k| y[k]).count() as f64;
        i = j + 1;
    }
    (sum - pos * (pos + 1.0) / 2.0) / (pos * (y.len() as f64 - pos))
}

/// 重抽樣 2,000 次，平均大於 0 的比例（ml/free_turning.py 的 boot_mean）
fn sure(v: &[f64], rng: &mut Pcg64) -> f64 {
    if v.len() < 5 {
        return f64::NAN;
    }
    let mut buf = vec![0.0; v.len()];
    let hit = (0..2000)
        .filter(|_| {
            buf.iter_mut().for_each(|b| *b = v[rng.below(v.len() as u64) as usize]);
            pd::np_mean(&buf) > 0.0
        })
        .count();
    hit as f64 / 2000.0
}

/// 全部的資料：每天的大盤數字、每一檔每天的 8 個數字和之後的超額
struct Data {
    dates: Vec<NaiveDate>,
    ids: Vec<String>,
    /// m_z5、m_volreg、m_hv、b20、bnl
    market: Vec<[f64; 5]>,
    /// （哪天、哪一檔、z5、z1、volreg、vr5_20、f_hold、f_shrinkbreak、dd60s、gap20、之後的超額）
    rows: Vec<(usize, usize, [f64; 8], f64)>,
}

impl Data {
    fn load(db: &Path) -> Result<Data> {
        let conn = shape::open(db)?;
        let panel = Panel::load(&conn)?;
        let ret = Returns::new(&conn, &panel.ids, &panel.dates)?;
        let tro = taiex_open_tr(&conn)?;
        let at: HashMap<NaiveDate, usize> = panel.dates.iter().enumerate().map(|(i, d)| (*d, i)).collect();
        let open: Vec<f64> = panel.dates.iter().map(|d| tro.get(d).copied().unwrap_or(f64::NAN)).collect();
        let n = panel.dates.len();
        let (mut rows, mut above, mut low, mut all) = (Vec::new(), vec![0u32; n], vec![0u32; n], vec![0u32; n]);
        for (s, id) in panel.ids.iter().enumerate() {
            let Some(st) = frames::load_stock(&conn, id)? else { continue };
            let (c, i) = (&st.frame.close, &st.ind);
            let r1 = pd::pct_change(c, 1);
            let col = |k: &str| i.col(k);
            let (z5, sig, volreg, vr, hold, brk, dd, gap, nl) =
                (col("z5"), col("sig"), col("volreg"), col("vr5_20"), col("f_hold"), col("f_shrinkbreak"), col("dd60s"), col("gap20"), col("newlow"));
            for (k, d) in st.frame.dates.iter().enumerate() {
                let Some(&day) = at.get(d) else { continue };
                if !panel.members[d].contains(id) {
                    continue;
                }
                all[day] += 1;
                above[day] += u32::from(gap[k] > 0.0);
                low[day] += u32::from(nl[k] > 0.0);
                if z5[k].abs() >= BIG {
                    let bench = if day + 1 + H < n { open[day + 1 + H] / open[day + 1] - 1.0 } else { f64::NAN };
                    rows.push((day, s, [z5[k], r1[k] / sig[k], volreg[k], vr[k], hold[k], brk[k], dd[k], gap[k]], ret.hold(id, day, H) - bench));
                }
            }
        }
        // 大盤
        let mut st = conn.prepare("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date")?;
        let bars = st
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?, r.get::<_, Option<f64>>(2)?)))?
            .collect::<rusqlite::Result<Vec<_>>>()?;
        let c: Vec<f64> = bars.iter().map(|b| b.1.unwrap_or(f64::NAN)).collect();
        let v: Vec<f64> = bars.iter().map(|b| b.2.unwrap_or(f64::NAN)).collect();
        let (ti, vol20) = (frames::indicators(&c, &v), pd::rolling_std(&pd::pct_change(&c, 1), 20));
        let mut market = vec![[f64::NAN; 5]; n];
        for (k, b) in bars.iter().enumerate() {
            let Some(&day) = b.0.parse().ok().and_then(|d: NaiveDate| at.get(&d)) else { continue };
            market[day][..3].copy_from_slice(&[ti.col("z5")[k], ti.col("volreg")[k], high_vol(&vol20, k)]);
        }
        for day in 0..n {
            if all[day] > 0 {
                market[day][3] = f64::from(above[day]) / f64::from(all[day]);
                market[day][4] = f64::from(low[day]) / f64::from(all[day]);
            }
        }
        rows.sort_by_key(|r| (r.0, r.1));
        Ok(Data { dates: panel.dates, ids: panel.ids, market, rows })
    }

    fn cases(&self, side: Side) -> Vec<Case> {
        let of = |(day, stock, a, ex): &(usize, usize, [f64; 8], f64)| {
            let mut x = [f64::NAN; 13];
            x[..8].copy_from_slice(a);
            x[8..].copy_from_slice(&self.market[*day]);
            Case { day: *day, stock: *stock, x, ex: *ex }
        };
        self.rows.iter().filter(|r| side.is_candidate(r.2[0])).map(of).collect()
    }
}

/// 20 日波動是不是過去五年（至少 250 天）裡最高的兩成
fn high_vol(vol20: &[f64], k: usize) -> f64 {
    let from = (k + 1).saturating_sub(1250);
    let w = &vol20[from..=k];
    if w.iter().filter(|v| !v.is_nan()).count() < 250 {
        return 0.0;
    }
    let below = w[..w.len() - 1].iter().filter(|v| **v < vol20[k]).count();
    f64::from(u8::from(below as f64 / (w.len() - 1) as f64 >= 0.8))
}

/// 一邊：檢驗和上線的模型
fn one(data: &Data, side: Side, rng: &mut Pcg64) -> J {
    let from = frames::train_from();
    let cases = data.cases(side);
    let known: Vec<&Case> = cases.iter().filter(|c| !c.ex.is_nan() && data.dates[c.day] >= from).collect();
    let cut = split() - chrono::TimeDelta::days(10);
    let train: Vec<&Case> = known.iter().copied().filter(|c| data.dates[c.day] < cut).collect();
    let test: Vec<&Case> = known.iter().copied().filter(|c| data.dates[c.day] >= split()).collect();
    let m = Model::fit(&train, side.sign());
    let p: Vec<f64> = test.iter().map(|c| m.p(&c.x)).collect();
    let y: Vec<bool> = test.iter().map(|c| side.sign() * c.ex > 0.0).collect();
    // 有候選的日子裡每 5 天取一天，每次取機會最高的 10 檔
    let mut days: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (k, c) in test.iter().enumerate() {
        days.entry(c.day).or_default().push(k);
    }
    let (mut per, mut others, mut hit, mut n) = (Vec::new(), Vec::new(), 0usize, 0usize);
    for v in days.values().step_by(5) {
        let mut top = v.clone();
        top.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then_with(|| data.ids[test[a].stock].cmp(&data.ids[test[b].stock])));
        top.truncate(TOP);
        let mean = |k: &[usize]| k.iter().map(|&i| side.sign() * test[i].ex).sum::<f64>() / k.len() as f64;
        per.push(mean(&top));
        others.push(mean(v));
        hit += top.iter().filter(|&&i| y[i]).count();
        n += top.len();
    }
    let (mean, feasible) = (pd::np_mean(&per), sure(&per, rng));
    let live = Model::fit(&known, side.sign());
    let base = known.iter().filter(|c| side.sign() * c.ex > 0.0).count() as f64 / known.len() as f64;
    let mut out = jo! {
        "上線模型" => jo! {
            "features" => FEATS.iter().map(|f| J::from(*f)).collect::<Vec<_>>(), "coef" => live.w.clone(), "intercept" => live.b,
            "mean" => live.mu.clone(), "std" => live.sd.clone(), "base" => base,
        },
        "股票日（訓練／檢驗）" => vec![J::from(train.len()), J::from(test.len())],
        "AUC" => auc(&y, &p),
        "採用" => mean > 0.0 && feasible >= 0.8,
    };
    out.set("大跌後 5 日平均超額（全部）", pd::np_mean(&test.iter().map(|c| side.sign() * c.ex).collect::<Vec<_>>()));
    out.set(side.list_key(), jo! {
        "期數" => per.len(), "每期檔數" => n as f64 / per.len() as f64, "平均超額" => mean, "樣本其他平均" => pd::np_mean(&others),
        "命中率" => hit as f64 / n as f64, "可行機率" => feasible, "扣成本 0.3%" => mean - COST,
    });
    out
}

/// 給人看的一行
pub fn line(all: &J, side: Side) -> String {
    let (j, word) = (all.get(side.key()), if side == Side::Rebound { "跑贏" } else { "跑輸" });
    let l = j.get(side.list_key());
    let f = |v: &J| v.f64().unwrap_or(f64::NAN);
    format!(
        "{}：檢驗 {} 期，5 日平均{word}大盤 {:+.2}%（同樣的股票平均 {:+.2}%），{word}的比例 {:.1}%，把握 {:.1}%，AUC {:.3} → {}",
        side.list_key(),
        f(l.get("期數")),
        100.0 * f(l.get("平均超額")),
        100.0 * f(l.get("樣本其他平均")),
        100.0 * f(l.get("命中率")),
        100.0 * f(l.get("可行機率")),
        f(j.get("AUC")),
        if j.get("採用").truthy() { "通過" } else { "沒過" },
    )
}

/// 重訓兩邊，寫進 free_turning.json（別的項目留著）；`if_stale` 而且 30 天內訓練過就跳過
pub fn train(db: &Path, dir: &Path, today: NaiveDate, if_stale: bool) -> Result<Option<J>> {
    let path = dir.join(FILE);
    let mut all = J::read(&path)?;
    if all.is_null() {
        all = J::obj();
    }
    let trained = all.get("trained_on").str().and_then(|d| d.parse::<NaiveDate>().ok());
    if if_stale && trained.is_some_and(|d| (today - d).num_days() < RETRAIN_DAYS) && !all.get(Side::Pullback.key()).is_null() {
        return Ok(None);
    }
    let data = Data::load(db)?;
    for side in [Side::Rebound, Side::Pullback] {
        // 兩邊各自從頭抽，誰先算不影響結果
        let j = one(&data, side, &mut Pcg64::new(SEED));
        crate::bigmove::record_model(dir, side.model(), j.get("採用").truthy(), &[
            ("可行機率", j.at(&[side.list_key(), "可行機率"]).clone()),
            ("平均超額", j.at(&[side.list_key(), "平均超額"]).clone()),
        ], today)?;
        all.set(side.key(), j);
    }
    all.set("trained_on", today.to_string());
    std::fs::write(&path, all.pretty()).context("寫不進 free_turning.json")?;
    Ok(Some(all))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 假資料：候選之後的超額由第一個數字決定（加一點雜訊）；大跌、大漲兩邊剛好相反
    fn data(days: usize) -> Data {
        let start = NaiveDate::from_ymd_opt(2016, 1, 4).unwrap();
        let dates: Vec<NaiveDate> = start.iter_days().filter(|d| chrono::Datelike::weekday(d).number_from_monday() <= 5).take(days).collect();
        let mut rng = Pcg64::new(7);
        let mut rows = Vec::new();
        for day in 0..days {
            for stock in 0..15 {
                let (z, noise) = (2.0 + 2.0 * rng.next_f64(), rng.next_f64() - 0.5);
                let a = [1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 1.0].map(|s: f64| s * rng.next_f64());
                let x = |sign: f64| [sign * z, sign * a[0], a[1], a[2], a[3], a[4], sign * a[5], sign * a[6]];
                let ex = 0.02 * (z - 3.0) + 0.01 * noise;
                rows.push((day, stock, x(-1.0), ex));
                rows.push((day, stock + 15, x(1.0), -ex));
            }
        }
        Data { dates, ids: (0..30).map(|k| format!("{k:04}")).collect(), market: vec![[0.0, 1.0, 0.0, 0.5, 0.1]; days], rows }
    }

    #[test]
    fn both_sides_are_the_same_rule_mirrored() {
        let d = data(1600);
        let [a, b] = [Side::Rebound, Side::Pullback].map(|s| (one(&d, s, &mut Pcg64::new(SEED)), s.list_key()));
        let of = |x: &(J, &str), k: &str| x.0.at(&[x.1, k]).f64().unwrap();
        // 跌越多反彈越多、漲越多拉回越多：兩邊都找得到，而且一樣好
        assert!(a.0.get("採用").truthy() && b.0.get("採用").truthy());
        assert!(of(&a, "平均超額") > of(&a, "樣本其他平均") + 0.005);
        for k in ["平均超額", "樣本其他平均", "命中率"] {
            assert!((of(&a, k) - of(&b, k)).abs() < 1e-9, "{k}：{} {}", of(&a, k), of(&b, k));
        }
        assert!((a.0.get("AUC").f64().unwrap() - b.0.get("AUC").f64().unwrap()).abs() < 1e-9);
    }

    #[test]
    fn auc_counts_ties_as_half() {
        assert_eq!(auc(&[false, true], &[0.1, 0.9]), 1.0);
        assert_eq!(auc(&[true, false], &[0.1, 0.9]), 0.0);
        assert_eq!(auc(&[true, false, true, false], &[0.5; 4]), 0.5);
    }

    #[test]
    fn high_vol_needs_a_year_and_the_top_fifth() {
        let v: Vec<f64> = (0..300).map(f64::from).collect();
        assert_eq!(high_vol(&v, 299), 1.0);
        assert_eq!(high_vol(&v, 100), 0.0, "不到 250 天");
        let down: Vec<f64> = (0..300).rev().map(f64::from).collect();
        assert_eq!(high_vol(&down, 299), 0.0);
    }
}

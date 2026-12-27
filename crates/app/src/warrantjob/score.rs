//! 可行機率（ml/warrants.py 的 score、leg_eval、directional）：
//! - 跨式／勒式：每檔標的找出最好的「認購＋認售」配對（張數比讓 Delta 中性），依可行機率、再依平均報酬排序；
//! - 方向型：核心 AI 看好的 10 檔買認購、不看好的 10 檔買認售（2026-12-22 起）；沒有核心 AI 的排名時照以前的挑法：
//!   紅色系燈號的股票裡一個月後上漲的機會最高的買認購、綠色系燈號的下跌的機會最高的買認售，各前 10 檔。
//!   每檔股票自己的認購、認售前 5 名（each）。
//!
//! 股價分布不押方向（預測波動相近的歷史報酬，平均調成 0）；權證的貴度（隱含波動率）不變；用買價賣、扣交易稅。

use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use anyhow::Result;

use super::blas::{dot_fma, onehot_matmul};
use super::bs::{bs_vec, delta};
use super::dist::{nearest_h, vol_to_expiry, Dist, Dists, LONG_H};
use super::frac::limit_denominator;
use super::{reasons_json, Warrant, FEE, H, OK, REASON_KEYS, TAX, TOP};
use crate::stockrank::keep::KEEP;
use crate::stockrank::live::{Ranked, Ranking, Tested, RULE};
use crate::stockturn::json::{jo, py_round, J};
use crate::stockturn::nprng::Pcg64;
use crate::stockturn::pd::{np_mean, np_median, np_sum};

/// 以前的挑法（2026-12-09 到 12-21）；2026-12-22 起照核心 AI 的排名（[`RULE`]），只有排名太舊或沒有時才用這個
pub const DIR_RULE: &str = "方向機率";
/// 方向機率看幾個交易日後
pub const DIR_HORIZON: i64 = 20;
const BOOT: usize = 1000;

/// numpy 排序的比較（NaN 排最後，−0 和 0 一樣）
fn np_cmp(a: f64, b: f64) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        _ => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
    }
}

/// np.lexsort((-mean, -feas))：可行機率高的在前，一樣時平均報酬高的在前，再一樣時照原本的順序
pub fn lexsort_desc(feas: &[f64], mean: &[f64]) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..feas.len()).collect();
    idx.sort_by(|&a, &b| np_cmp(-feas[a], -feas[b]).then(np_cmp(-mean[a], -mean[b])));
    idx
}

/// np.unique(months, return_inverse=True)：每一筆是第幾個月（排序後），和每個月的 1 ÷ 筆數
fn month_index(months: &[i32]) -> (Vec<usize>, Vec<f64>) {
    let mut um = months.to_vec();
    um.sort_unstable();
    um.dedup();
    let pos: HashMap<i32, usize> = um.iter().enumerate().map(|(i, m)| (*m, i)).collect();
    let mi: Vec<usize> = months.iter().map(|m| pos[m]).collect();
    let mut cnt = vec![0usize; um.len()];
    for &j in &mi {
        cnt[j] += 1;
    }
    (mi, cnt.iter().map(|&c| 1.0 / c as f64).collect())
}

/// rng.multinomial(n, [1/n]*n, size=1000) / n
fn boot_weights(rng: &mut Pcg64, n: usize) -> Vec<Vec<f64>> {
    let p = vec![1.0 / n as f64; n];
    (0..BOOT).map(|_| rng.multinomial(n as i64, &p).into_iter().map(|c| c as f64 / n as f64).collect()).collect()
}

/// 每次 bootstrap 的平均報酬大於 0 的比例
fn feasibility(x: &[f64], w: &[Vec<f64>]) -> f64 {
    w.iter().filter(|wt| dot_fma(x, wt) > 0.0).count() as f64 / w.len() as f64
}

/// 每檔股票、每一邊固定的亂數（np.random.default_rng(zlib.crc32("代號:用途"))）
pub fn side_rng(sid: &str, what: &str) -> Pcg64 {
    let mut c = flate2::Crc::new();
    c.update(format!("{sid}:{what}").as_bytes());
    Pcg64::new(u64::from(c.sum()))
}

/// numpy 的 np.add.reduceat 一段的加總：第一個數加上其餘的兩兩加總
pub fn reduceat_sum(seg: &[f64]) -> f64 {
    match seg {
        [] => 0.0,
        [x] => *x,
        [x, rest @ ..] => *x + np_sum(rest),
    }
}

/// pandas 3 的 groupby().mean()：標籤排好、沒有 NaN 時用 np.add.reduceat（每段第一個數加上其餘的兩兩加總），
/// 否則照列的順序 Kahan 加總、跳過 NaN（pandas/core/groupby/ops.py 的 _reduceat_aggregate 和 Cython 的 group_mean）
pub fn group_mean(vals: &[f64], labels: &[usize], ng: usize) -> Vec<f64> {
    let sorted = labels.windows(2).all(|w| w[0] <= w[1]);
    if sorted && !vals.iter().any(|v| v.is_nan()) {
        let mut out = vec![f64::NAN; ng];
        let mut s = 0;
        while s < labels.len() {
            let mut e = s + 1;
            while e < labels.len() && labels[e] == labels[s] {
                e += 1;
            }
            out[labels[s]] = reduceat_sum(&vals[s..e]) / (e - s) as f64;
            s = e;
        }
        return out;
    }
    let (mut sum, mut comp, mut cnt) = (vec![0.0f64; ng], vec![0.0f64; ng], vec![0usize; ng]);
    for (v, &l) in vals.iter().zip(labels) {
        if v.is_nan() {
            continue;
        }
        cnt[l] += 1;
        let y = v - comp[l];
        let t = sum[l] + y;
        comp[l] = t - sum[l] - y;
        if comp[l].is_nan() {
            comp[l] = 0.0;
        }
        sum[l] = t;
    }
    (0..ng).map(|g| if cnt[g] == 0 { f64::NAN } else { sum[g] / cnt[g] as f64 }).collect()
}

fn t1(r: &Warrant) -> f64 {
    r.t - H as f64 / 252.0
}

/// 每一股的成本與 H 日後的賣出價值（扣交易稅，不計手續費）
fn values(rows: &[&Warrant], s1: &[f64]) -> (Vec<f64>, Vec<Vec<f64>>) {
    let cost = rows.iter().map(|r| r.ask / r.ratio * (1.0 + FEE)).collect();
    let val = rows
        .iter()
        .map(|r| bs_vec(s1, r.k, t1(r), r.iv_bid, r.call).into_iter().map(|v| v * (1.0 - TAX - FEE)).collect())
        .collect();
    (cost, val)
}

/// 一檔標的最好的配對
pub struct Pair<'a> {
    pub sid: String,
    pub call: &'a Warrant,
    pub put: &'a Warrant,
    pub dcall: f64,
    pub dput: f64,
    pub feas: f64,
    pub mean: f64,
    pub p_win: f64,
    pub pairs: usize,
    pub pred_vol: f64,
}

/// 依標的分組（代號排序），組內照原本的順序
pub fn by_stock<'a>(w: &[&'a Warrant]) -> BTreeMap<String, Vec<&'a Warrant>> {
    let mut g: BTreeMap<String, Vec<&Warrant>> = BTreeMap::new();
    for r in w {
        if let Some(s) = &r.stock_id {
            g.entry(s.clone()).or_default().push(*r);
        }
    }
    g
}

/// 跨式／勒式：每檔標的最好的一組（score 的前半）
pub fn pairs<'a>(groups: &BTreeMap<String, Vec<&'a Warrant>>, dists: &Dists, vol: &HashMap<String, f64>) -> Vec<Pair<'a>> {
    let mut rng = Pcg64::new(0);
    let mut best = Vec::new();
    for (sid, g) in groups {
        let calls: Vec<&Warrant> = g.iter().copied().filter(|r| r.call).collect();
        let puts: Vec<&Warrant> = g.iter().copied().filter(|r| !r.call).collect();
        if calls.is_empty() || puts.is_empty() {
            continue;
        }
        let d = &dists.short[sid];
        let s0 = g[0].s;
        let s1: Vec<f64> = d.r.iter().map(|x| s0 * (1.0 + x)).collect();
        let (cc, vc) = values(&calls, &s1);
        let (cp, vp) = values(&puts, &s1);
        let dc: Vec<f64> = calls.iter().map(|r| delta(r.s, r.k, r.t, r.iv_ask, true)).collect();
        let dp: Vec<f64> = puts.iter().map(|r| -delta(r.s, r.k, r.t, r.iv_ask, false)).collect();
        let (mi, gm) = month_index(&d.months);
        let mc = onehot_matmul(&vc, &mi, &gm);
        let mp = onehot_matmul(&vp, &mi, &gm);
        let w = boot_weights(&mut rng, gm.len());
        let (nc, np) = (calls.len(), puts.len());
        let mut feas = Vec::with_capacity(nc * np);
        let mut mean = Vec::with_capacity(nc * np);
        let mut x = vec![0.0f64; gm.len()];
        for a in 0..nc {
            for b in 0..np {
                let den = dp[b] * cc[a] + dc[a] * cp[b];
                for (m, xv) in x.iter_mut().enumerate() {
                    *xv = (dp[b] * mc[a][m] + dc[a] * mp[b][m]) / den - 1.0;
                }
                feas.push(feasibility(&x, &w));
                mean.push(np_mean(&x));
            }
        }
        let k = lexsort_desc(&feas, &mean)[0];
        let (a, b) = (k / np, k % np);
        let den = dp[b] * cc[a] + dc[a] * cp[b];
        let wins = (0..s1.len()).filter(|&r| (dp[b] * vc[a][r] + dc[a] * vp[b][r]) / den - 1.0 > 0.0).count();
        best.push(Pair {
            sid: sid.clone(),
            call: calls[a],
            put: puts[b],
            dcall: dc[a],
            dput: -dp[b],
            feas: feas[k],
            mean: mean[k],
            p_win: wins as f64 / s1.len() as f64,
            pairs: nc * np,
            pred_vol: vol[sid],
        });
    }
    best.sort_by(|x, y| np_cmp(-x.feas, -y.feas).then(np_cmp(-x.mean, -y.mean)));
    best
}

fn ymd(r: &Warrant) -> String {
    r.last_day.format("%Y-%m-%d").to_string()
}

/// 預測波動的排名分組（和「今日風險」頁相同）
pub fn tiers(vol: &[(String, f64)]) -> HashMap<String, &'static str> {
    let mut ranked: Vec<&(String, f64)> = vol.iter().collect();
    ranked.sort_by(|a, b| np_cmp(-a.1, -b.1));
    ranked
        .iter()
        .enumerate()
        .map(|(k, (s, _))| (s.clone(), if k < 10 { "最會漲跌的前 10 檔" } else if k < 30 { "第 11–30 名" } else { "其他" }))
        .collect()
}

/// score 的輸出（as_of … all）
pub struct ScoreCtx<'a> {
    pub dists: &'a Dists,
    pub vol: &'a [(String, f64)],
    pub vol_of: &'a HashMap<String, f64>,
    pub spot: &'a BTreeMap<String, f64>,
    pub names: &'a HashMap<String, String>,
}

pub fn score_json(c: &ScoreCtx, best: &[Pair], candidates: usize, as_of: Option<String>, lines: &mut Vec<String>) -> J {
    let tier = tiers(c.vol);
    let long = |sid: &str| -> &Vec<Dist> { &c.dists.long[sid] };
    let mut groups = Vec::new();
    for name in ["最會漲跌的前 10 檔", "第 11–30 名", "其他"] {
        let xs: Vec<&Pair> = best.iter().filter(|b| tier.get(&b.sid).copied() == Some(name)).collect();
        if xs.is_empty() {
            continue;
        }
        let mut gap: Vec<f64> = xs.iter().map(|b| np_mean(&[b.call.iv_ask, b.put.iv_ask]) - b.pred_vol).collect();
        let mut gap_t: Vec<f64> = xs
            .iter()
            .map(|b| {
                let f = |r: &Warrant| r.iv_ask - vol_to_expiry(long(&b.sid), r.t * 252.0);
                np_mean(&[f(b.call), f(b.put)])
            })
            .collect();
        let share: Vec<f64> = xs.iter().map(|b| if b.feas >= 0.8 { 1.0 } else { 0.0 }).collect();
        groups.push(jo! {
            "group" => name,
            "stocks" => xs.len(),
            "pred_vol" => np_mean(&xs.iter().map(|b| b.pred_vol).collect::<Vec<_>>()),
            "iv_gap" => np_median(&mut gap),
            "iv_gap_expiry" => np_median(&mut gap_t),
            "feasibility" => np_mean(&xs.iter().map(|b| b.feas).collect::<Vec<_>>()),
            "mean" => np_mean(&xs.iter().map(|b| b.mean).collect::<Vec<_>>()),
            "share_80" => np_mean(&share),
        });
    }
    let leg_info = |r: &Warrant, sid: &str| -> J {
        jo! {
            "code" => &r.code, "name" => &r.name, "type" => &r.kind, "strike" => r.k, "ratio" => r.ratio,
            "last_day" => ymd(r), "bid" => r.bid, "ask" => r.ask, "iv_ask" => r.iv_ask, "iv_bid" => r.iv_bid,
            "moneyness" => r.money, "volume" => r.volume, "est" => r.est,
            "vol_to_expiry" => vol_to_expiry(long(sid), r.t * 252.0),
        }
    };
    let item = |b: &Pair| -> J {
        let mut cl = leg_info(b.call, &b.sid);
        let mut pl = leg_info(b.put, &b.sid);
        let (num, den) = limit_denominator((-b.dput * b.put.ratio) / (b.dcall * b.call.ratio), 10)
            .filter(|(n, _)| *n > 0)
            .unwrap_or((1, 1));
        cl.set("delta", b.dcall);
        pl.set("delta", b.dput);
        let side = (num as f64 * 1000.0) * b.call.ratio * b.dcall;
        let net = side + (den as f64 * 1000.0) * b.put.ratio * b.dput;
        let cost = num as f64 * b.call.ask * 1000.0 + den as f64 * b.put.ask * 1000.0;
        jo! {
            "stock_id" => &b.sid,
            "stock_name" => c.names.get(&b.sid).cloned().unwrap_or_default(),
            "spot" => c.spot.get(&b.sid).copied(),
            "pred_vol" => b.pred_vol,
            "tier" => tier.get(&b.sid).copied(),
            "feasibility" => b.feas, "mean" => b.mean, "p_win" => b.p_win, "pairs" => b.pairs,
            "lot_ratio" => J::Arr(vec![J::Int(num as i64), J::Int(den as i64)]),
            "legs" => J::Arr(vec![cl, pl]),
            "lots" => J::Arr(vec![J::Int(num as i64), J::Int(den as i64)]),
            "cost" => cost, "net_delta_shares" => net, "side_delta_shares" => side,
        }
    };
    let pairs: usize = best.iter().map(|b| b.pairs).sum();
    let top: Vec<J> = best.iter().take(TOP).map(item).collect();
    lines.push(format!("候選 {candidates} 檔、{} 檔標的、配對 {pairs} 個；前 {TOP}：", best.len()));
    for (b, j) in best.iter().zip(&top) {
        let legs: Vec<String> = [b.call, b.put]
            .iter()
            .map(|r| format!("{} {}（賣價 {}，隱波 {:.0}%）", r.code, r.name, r.ask, r.iv_ask * 100.0))
            .collect();
        let lr = j.get("lot_ratio").arr();
        lines.push(format!(
            "  可行 {:.0}%｜獲利 {:.0}%｜平均 {:+.1}%｜{} {} 預測波動 {:.0}%（{}）｜{}｜張數比 {}:{}",
            b.feas * 100.0,
            b.p_win * 100.0,
            b.mean * 100.0,
            b.sid,
            c.names.get(&b.sid).map_or("", |s| s.as_str()),
            b.pred_vol * 100.0,
            tier.get(&b.sid).copied().unwrap_or(""),
            legs.join("＋"),
            lr.first().and_then(J::f64).unwrap_or(0.0),
            lr.get(1).and_then(J::f64).unwrap_or(0.0)
        ));
    }
    jo! {
        "as_of" => as_of,
        "horizon" => H,
        "candidates" => candidates,
        "stocks" => best.len(),
        "pairs" => pairs,
        "note" => "權證沒有免費的歷史價格，這頁的機率是模型推算的（上市權證的買價、賣價是估計的）：股價的漲跌用過去「漲跌幅度相近」的股票來模擬（不猜方向），\
                   假設權證的貴度不變；兩邊張數配好、不押方向；機率沒算手續費。",
        "groups" => J::Arr(groups),
        "top" => J::Arr(top),
        "all" => J::Arr(best.iter().map(item).collect()),
    }
}

/// 同一檔標的、同一邊的每檔權證放 H 個交易日後賣掉：可行機率、平均報酬、單次賺錢的機會。
/// Python 版另外抽 9 個格點的「平均超額報酬」，但方向型和每檔的權證都用 0（不押方向），9 個格點的結果完全一樣，所以只算一次
fn leg_eval(legs: &[&Warrant], d: &Dist, mut rng: Pcg64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (mi, gm) = month_index(&d.months);
    let s0 = legs[0].s;
    let s1: Vec<f64> = d.r.iter().map(|x| s0 * (1.0 + x)).collect();
    let pnl0: Vec<Vec<f64>> = legs
        .iter()
        .map(|r| {
            let cost = r.ask / r.ratio;
            bs_vec(&s1, r.k, t1(r), r.iv_bid, r.call).into_iter().map(|v| v * (1.0 - TAX) / cost - 1.0).collect()
        })
        .collect();
    let xs = onehot_matmul(&pnl0, &mi, &gm);
    let w = boot_weights(&mut rng, gm.len());
    let feas = xs.iter().map(|x| feasibility(x, &w)).collect();
    let mean = xs.iter().map(|x| np_mean(x)).collect();
    let pwin = pnl0.iter().map(|p| p.iter().filter(|v| **v > 0.0).count() as f64 / p.len() as f64).collect();
    (feas, mean, pwin)
}

/// 同一檔股票、同一邊的每張權證：（可行機率、平均報酬、單次賺錢的機會）。`drift`：這段時間股價平均漲跌多少（0 = 不押方向）
pub fn rate(legs: &[&Warrant], d: &Dist, sid: &str, drift: f64) -> Vec<(f64, f64, f64)> {
    let d = Dist { r: d.r.iter().map(|x| x + drift).collect(), months: d.months.clone() };
    let (f, m, p) = leg_eval(legs, &d, side_rng(sid, if legs[0].call { "call" } else { "put" }));
    f.into_iter().zip(m).zip(p).map(|((f, m), p)| (f, m, p)).collect()
}

fn brief(r: &Warrant, feas: f64, mean: f64, pwin: f64) -> J {
    jo! {
        "code" => &r.code, "name" => &r.name, "strike" => r.k, "last_day" => ymd(r), "bid" => r.bid, "ask" => r.ask,
        "iv_ask" => r.iv_ask, "moneyness" => r.money, "volume" => r.volume, "est" => r.est,
        "feasibility" => feas, "mean" => mean, "p_win" => pwin,
    }
}

/// stock_turning.json 裡的方向機會和燈號
pub struct Lights {
    /// 平常的比例（light_base，原樣）
    pub base: J,
    /// 代號 →（一個月後上漲的機會, 校正前的原始比例）；只有有歷史驗證的
    pub ups: HashMap<String, (f64, f64)>,
    pub as_of: J,
    /// 代號 → 1 紅色系／−1 綠色系／0 灰
    pub side: HashMap<String, i32>,
    /// 比較圖上的股票（含自選清單的 ETF）
    pub chart: Vec<String>,
}

pub fn read_lights(dir: &Path) -> Result<Lights> {
    let st = J::read(&dir.join("stock_turning.json"))?;
    let mut l = Lights { base: J::Null, ups: HashMap::new(), as_of: J::Null, side: HashMap::new(), chart: Vec::new() };
    if st.is_null() {
        return Ok(l);
    }
    l.base = st.get("light_base").clone();
    l.as_of = st.get("as_of").clone();
    for x in st.get("stocks").arr().iter().chain(st.get("watch").arr()) {
        let Some(sid) = x.get("stock_id").str() else { continue };
        l.chart.push(sid.to_string());
        let p = x.get("prob");
        if let Some(up) = p.get("up").f64()
            && p.get("up_label").str() == Some("有歷史驗證")
        {
            l.ups.insert(sid.to_string(), (up, p.get("up_raw").f64().unwrap_or(up)));
        }
        let s = match x.get("light").str() {
            Some("深紅" | "紅" | "淺紅") => Some(1),
            Some("灰") => Some(0),
            Some("淺綠" | "綠" | "深綠") => Some(-1),
            _ => None,
        };
        if let Some(s) = s {
            l.side.insert(sid.to_string(), s);
        }
    }
    Ok(l)
}

type Side<'a> = (Vec<&'a Warrant>, Vec<f64>, Vec<f64>, Vec<f64>);

/// 這檔股票那一邊為什麼沒有符合條件的權證：市場上有幾檔、各是什麼原因（頁面和 AI 對話直接顯示；
/// 使用者 2026-12-15 問過「為什麼没有對應的認售權証?」，不能只寫沒有）
fn why_none(sid: &str, call: bool, all: &[Warrant]) -> String {
    let kind = if call { "認購" } else { "認售" };
    let mine: Vec<&Warrant> = all.iter().filter(|w| w.call == call && w.stock_id.as_deref() == Some(sid)).collect();
    if mine.is_empty() {
        return format!("市場上沒有這檔的{kind}權證");
    }
    let reasons = reasons_json();
    let why: Vec<String> = REASON_KEYS
        .iter()
        .filter_map(|k| {
            let n = mine.iter().filter(|w| w.reason.as_deref() == Some(*k)).count();
            let text = if *k == OK { "符合條件，但這檔沒有風險模型、算不出可行機率" } else { reasons.get(k).str().unwrap_or(k) };
            (n > 0).then(|| format!("{n} 檔{text}"))
        })
        .collect();
    format!("市場上有 {} 檔{kind}權證，都不能用：{}", mine.len(), why.join("、"))
}

/// 不看好名單旁邊的參考（使用者 2026-12-24「附上當參考」：名單上的股票常常沒有認售權證）：由最後一名往前找，
/// 不在名單、也不是續看的，燈號是綠色系、買得到認售權證的，最多 10 檔。只照名次，不看權證貴不貴；
/// 名單、續看、紙上交易都不變（docs/preregistration/stock_range_300.md）
fn put_reference(r: &Ranking, green: impl Fn(&str) -> bool, has_put: impl Fn(&str) -> bool) -> Vec<&Ranked> {
    let listed: HashSet<&str> =
        r.top().iter().chain(r.bottom()).chain(r.kept(true)).chain(r.kept(false)).map(|s| s.stock_id.as_str()).collect();
    r.stocks.iter().rev().filter(|s| !listed.contains(s.stock_id.as_str()) && green(&s.stock_id) && has_put(&s.stock_id)).take(TOP).collect()
}

/// 核心 AI 名單的一檔（印在每晚的紀錄）
fn rank_line(p: &J) -> String {
    let call = p.get("side").str() == Some("看多");
    let pc = |k: &str| p.get(k).f64().map_or("—".to_string(), |v| format!("{:.0}%", v * 100.0));
    let leg = p.get("leg");
    let warrant = if leg.is_null() {
        format!("沒有符合條件的{}權證（{}）", if call { "認購" } else { "認售" }, p.get("why").str().unwrap_or(""))
    } else {
        format!(
            "{} {}（賣價 {}，成交 {:.0} 張），可行 {}",
            leg.get("code").str().unwrap_or(""),
            leg.get("name").str().unwrap_or(""),
            leg.get("ask").f64().unwrap_or(0.0),
            leg.get("volume").f64().unwrap_or(0.0),
            pc("feasibility")
        )
    };
    let since = p.get("since").str().and_then(|d| d.get(5..)).unwrap_or("");
    format!(
        "  核心 AI｜{}{}｜第 {} 名 {} {}｜一個月往這個方向的機會 {}｜{warrant}",
        if call { "看好" } else { "不看好" },
        if p.get("reference").truthy() {
            "（參考，不在名單上）".into()
        } else if p.get("kept").truthy() {
            format!("（續看，{since} 進名單）")
        } else if p.get("new").truthy() {
            "（今天新進）".into()
        } else {
            String::new()
        },
        p.get("rank").f64().unwrap_or(0.0),
        p.get("stock_id").str().unwrap_or(""),
        p.get("stock_name").str().unwrap_or(""),
        pc("chance"),
    )
}

/// 方向型名單、每檔股票的前 5 名、灰燈的參考（directional）。
/// `ranking`：核心 AI 的排名（使用者 2026-12-22「換成核心 AI」）：看好 10 檔買認購、不看好 10 檔買認售，不看燈號；
/// 沒有符合條件權證的股票也留在名單上（檢驗的就是這 10 檔），寫出為什麼沒有（從全部權證 `all` 查）。沒有排名時照以前的挑法（[`DIR_RULE`]）。
/// 名單加緩衝（使用者 2026-12-23「名單加緩衝」）：進過名單、還在前 20 名的另外放在 `kept`（續看），今天離開的在 `gone`；
/// `top` 還是各 10 檔，權證紙上交易、對答案都照舊只看 `top`；`reference` 的「看空」是不看好名單旁邊的參考（[`put_reference`]）
pub fn directional(
    groups: &BTreeMap<String, Vec<&Warrant>>,
    c: &ScoreCtx,
    lights: &Lights,
    ranking: Option<&Ranking>,
    all: &[Warrant],
    lines: &mut Vec<String>,
) -> J {
    let mut sides_of: BTreeMap<String, HashMap<bool, Side>> = BTreeMap::new();
    let mut each = Vec::new();
    for (sid, g) in groups {
        let Some(d) = c.dists.short.get(sid) else { continue };
        let mut sides = HashMap::new();
        for call in [true, false] {
            let legs: Vec<&Warrant> = g.iter().copied().filter(|r| r.call == call).collect();
            if !legs.is_empty() {
                let (f, m, p) = leg_eval(&legs, d, side_rng(sid, if call { "call" } else { "put" }));
                sides.insert(call, (legs, f, m, p));
            }
        }
        let list = |call: bool| -> J {
            sides.get(&call).map_or(J::Arr(vec![]), |(legs, f, m, p)| {
                J::Arr(lexsort_desc(f, m).into_iter().take(5).map(|k| brief(legs[k], f[k], m[k], p[k])).collect())
            })
        };
        let n = |call: bool| sides.get(&call).map_or(0, |s| s.0.len());
        each.push((
            sid.clone(),
            jo! {
                "pred_vol" => c.vol_of[sid],
                "p_up" => lights.ups.get(sid).map(|u| u.0),
                "calls" => list(true), "puts" => list(false), "n_calls" => n(true), "n_puts" => n(false),
            },
        ));
        sides_of.insert(sid.clone(), sides);
    }
    let agree = |sid: &str, call: bool| lights.side.get(sid).is_some_and(|&s| if call { s > 0 } else { s < 0 });
    let chance = |sid: &str, call: bool, k: usize| {
        let u = lights.ups[sid];
        let v = if k == 0 { u.0 } else { u.1 };
        if call { v } else { 1.0 - v }
    };
    // 一個月往這個方向的機會：個股燈號頁的數字，那邊沒有驗證過的寫沒有
    let maybe = |sid: &str, call: bool, k: usize| lights.ups.contains_key(sid).then(|| chance(sid, call, k));
    let base = lights.base.f64();
    let pick = |sid: &str, call: bool| -> J {
        let (legs, feas, mean, pwin) = &sides_of[sid][&call];
        let k = lexsort_desc(feas, mean)[0];
        let r = legs[k];
        let days = r.t * 252.0;
        let hk = nearest_h(days);
        let h = LONG_H[hk];
        let dl = &c.dists.long[sid][hk];
        let pe: Vec<f64> = dl
            .r
            .iter()
            .map(|x| {
                let st = r.s * (1.0 + x);
                let v = if r.call { st - r.k } else { r.k - st };
                let pay = (if v.is_nan() { v } else { v.max(0.0) }) * (1.0 - TAX);
                pay / (r.ask / r.ratio) - 1.0
            })
            .collect();
        let size = ((h as f64 / 21.0).round_ties_even() as i32).max(1);
        let mmin = dl.months.iter().copied().min().unwrap_or(0);
        let block: Vec<i32> = dl.months.iter().map(|m| (m - mmin).div_euclid(size)).collect();
        let mut ub = block.clone();
        ub.sort_unstable();
        ub.dedup();
        let bpos: HashMap<i32, usize> = ub.iter().enumerate().map(|(i, b)| (*b, i)).collect();
        let bi: Vec<usize> = block.iter().map(|b| bpos[b]).collect();
        let pm = group_mean(&pe, &bi, ub.len());
        let mut rng = side_rng(sid, if call { "expiry-call" } else { "expiry-put" });
        let wl = boot_weights(&mut rng, ub.len());
        let mut pe_sorted = pe.clone();
        let expiry = jo! {
            "days" => days.round_ties_even() as i64,
            "h" => h,
            "blocks" => ub.len(),
            "vol" => vol_to_expiry(&c.dists.long[sid], days),
            "feasibility" => feasibility(&pm, &wl),
            "mean" => np_mean(&pm),
            "median" => np_median(&mut pe_sorted),
            "p_win" => pe.iter().filter(|v| **v > 0.0).count() as f64 / pe.len() as f64,
        };
        jo! {
            "expiry" => expiry,
            "stock_id" => sid,
            "stock_name" => c.names.get(sid).cloned().unwrap_or_default(),
            "side" => if call { "看多" } else { "看空" },
            "chance" => maybe(sid, call, 0),
            "chance_raw" => maybe(sid, call, 1),
            "chance_base" => base.map(|b| if call { b } else { 1.0 - b }),
            "spot" => c.spot.get(sid).copied(),
            "pred_vol" => c.vol_of[sid],
            "feasibility" => feas[k], "mean" => mean[k], "p_win" => pwin[k], "candidates" => legs.len(),
            "leg" => jo! {
                "code" => &r.code, "name" => &r.name, "type" => &r.kind, "strike" => r.k, "ratio" => r.ratio,
                "last_day" => ymd(r), "bid" => r.bid, "ask" => r.ask, "iv_ask" => r.iv_ask,
                "moneyness" => r.money, "volume" => r.volume, "est" => r.est,
            },
        }
    };
    // 核心 AI 的名單
    if let Some(r) = ranking {
        let (mut top, mut kept): (Vec<J>, Vec<J>) = (Vec::new(), Vec::new());
        let mut pools = [0usize; 2];
        for (i, (call, picks)) in [(true, r.top().iter().collect::<Vec<_>>()), (false, r.bottom())].into_iter().enumerate() {
            let first = picks.len();
            for (k, s) in picks.into_iter().chain(r.kept(call)).enumerate() {
                let sid = s.stock_id.as_str();
                let mut item = if sides_of.get(sid).is_some_and(|x| x.contains_key(&call)) {
                    pools[i] += usize::from(k < first);
                    pick(sid, call)
                } else {
                    jo! {
                        "expiry" => J::Null,
                        "stock_id" => sid,
                        "stock_name" => c.names.get(sid).cloned().unwrap_or_else(|| s.stock_name.clone()),
                        "side" => if call { "看多" } else { "看空" },
                        "chance" => maybe(sid, call, 0),
                        "chance_raw" => maybe(sid, call, 1),
                        "chance_base" => base.map(|b| if call { b } else { 1.0 - b }),
                        "spot" => c.spot.get(sid).copied(),
                        "pred_vol" => c.vol_of.get(sid).copied(),
                        "feasibility" => J::Null, "mean" => J::Null, "p_win" => J::Null, "candidates" => 0,
                        "leg" => J::Null,
                        "why" => why_none(sid, call, all),
                    }
                };
                item.set("rank", s.rank);
                item.set("score", s.score);
                // 哪一天進名單的、是不是今天才進的（第一份名單不算新進）
                item.set("since", s.since.map(|d| d.to_string()));
                item.set("new", s.since == Some(r.as_of) && r.list_before.is_some());
                if k >= first {
                    item.set("kept", true);
                }
                lines.push(rank_line(&item));
                if k < first { &mut top } else { &mut kept }.push(item);
            }
        }
        let refs: Vec<J> = put_reference(r, |sid| agree(sid, false), |sid| sides_of.get(sid).is_some_and(|x| x.contains_key(&false)))
            .into_iter()
            .map(|s| {
                let mut item = pick(&s.stock_id, false);
                item.set("rank", s.rank);
                item.set("score", s.score);
                item.set("reference", true);
                lines.push(rank_line(&item));
                item
            })
            .collect();
        let gone: Vec<J> = r
            .gone
            .iter()
            .map(|g| {
                jo! {
                    "stock_id" => &g.stock_id, "stock_name" => &g.stock_name, "side" => if g.good { "看多" } else { "看空" },
                    "since" => g.since.to_string(), "rank" => g.rank,
                }
            })
            .collect();
        let tested = |t: &Tested| {
            jo! {
                "from" => i64::from(t.from), "to" => i64::from(t.to), "days" => t.days, "all_up" => t.all_up, "top_up" => t.top_up,
                "bottom_up" => t.bottom_up, "all_ret" => t.all_ret, "top_ret" => t.top_ret, "bottom_ret" => t.bottom_ret,
            }
        };
        return jo! {
            "rule" => RULE,
            "horizon_days" => DIR_HORIZON,
            "base" => lights.base.clone(),
            "stocks" => sides_of.len(),
            "top" => J::Arr(top),
            "kept" => J::Arr(kept),
            "gone" => J::Arr(gone),
            "keep" => KEEP,
            "list_before" => r.list_before.map(|d| d.to_string()),
            "keep_tested" => r.keep_tested.as_ref().map_or(J::Null, |t| {
                jo! {
                    "from" => i64::from(t.from), "to" => i64::from(t.to), "all_up" => t.all_up, "good_up" => t.good_up, "bad_up" => t.bad_up,
                    "recent" => i64::from(t.recent), "all_up_recent" => t.all_up_recent, "good_up_recent" => t.good_up_recent, "bad_up_recent" => t.bad_up_recent,
                    "swaps" => t.swaps, "week_gain" => t.week_gain, "week_gain_recent" => t.week_gain_recent,
                }
            }),
            "each" => J::Obj(each),
            "reference" => jo! { "看空" => J::Arr(refs) },
            "ties" => J::obj(),
            "calls_pool" => pools[0],
            "puts_pool" => pools[1],
            "light_rule" => false,
            "light_kind" => "future",
            "light_as_of" => lights.as_of.clone(),
            "rank_as_of" => r.as_of.to_string(),
            "rank_n" => r.stocks.len(),
            "rank_pool" => r.pool,
            "model_year" => i64::from(r.model_year),
            // 每一檔排第幾（1 = 最看好）；沒有排的另外寫原因
            "ranks" => J::Obj(r.stocks.iter().map(|s| (s.stock_id.clone(), J::Int(s.rank as i64))).collect()),
            "left_out" => J::Obj(r.left_out.iter().map(|l| (l.stock_id.clone(), J::Str(l.why.clone()))).collect()),
            "tested" => tested(&r.tested),
            "tested_recent" => tested(&r.tested_recent),
            // 名單從成交金額前幾名裡挑、哪一天開始的（2026-12-22 以前沒有：從約 100 檔裡挑）
            "range" => r.range,
            "range_from" => r.range_from.map(|d| d.to_string()),
            "note" => "做法（2026-12-22 起，你決定「換成核心 AI」）：核心 AI 每天把成交金額前 300 名裡、資料齊全的股票互相比（2026-12-23 起，\
                       你決定「直接換」；以前從約 100 檔裡挑），排出誰比較會漲、誰比較弱；最看好的 10 檔買認購、最不看好的 10 檔買認售。一個月的機會和燈號也照這個排名換算：看好的是紅色系、不看好的是綠色系。\
                       看好、不看好是和其他股票比，不看好不是一定會跌。進過名單的，掉出前 20 名（從最後面數也是 20 名）才離開，叫「續看」（2026-12-23 起）。\
                       權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）；\
                       沒有符合條件權證的股票照樣列出來。可行機率不押方向，只看權證本身貴不貴，只供參考；假設權證的貴度不變；機率沒算手續費。",
        };
    }
    let rank = |ids: &mut Vec<&String>, call: bool| {
        ids.sort_by(|a, b| {
            np_cmp(-py_round(chance(a, call, 0), 4), -py_round(chance(b, call, 0), 4))
                .then(np_cmp(-chance(a, call, 1), -chance(b, call, 1)))
                .then(a.cmp(b))
        });
    };
    let mut top: Vec<J> = Vec::new();
    let mut pools = [0usize; 2];
    for (i, call) in [true, false].into_iter().enumerate() {
        let mut ranked: Vec<&String> = sides_of
            .iter()
            .filter(|(sid, s)| s.contains_key(&call) && lights.ups.contains_key(*sid) && agree(sid, call))
            .map(|(sid, _)| sid)
            .collect();
        rank(&mut ranked, call);
        pools[i] = ranked.len();
        top.extend(ranked.iter().take(TOP).map(|sid| pick(sid, call)));
    }
    let mut reference = Vec::new();
    for (i, (call, side)) in [(true, "看多"), (false, "看空")].into_iter().enumerate() {
        if pools[i] > 0 {
            continue;
        }
        let mut gray: Vec<&String> = sides_of
            .iter()
            .filter(|(sid, s)| s.contains_key(&call) && lights.ups.contains_key(*sid) && lights.side.get(*sid) == Some(&0))
            .map(|(sid, _)| sid)
            .collect();
        rank(&mut gray, call);
        let picks: Vec<J> = gray.iter().take(TOP).map(|sid| pick(sid, call)).collect();
        for p in &picks {
            lines.push(format!(
                "  參考（灰燈）｜{side}｜一個月往這個方向的機會 {:.1}%｜可行 {:.0}%｜{} {}｜{} {}（賣價 {}）",
                p.get("chance").f64().unwrap_or(0.0) * 100.0,
                p.get("feasibility").f64().unwrap_or(0.0) * 100.0,
                p.get("stock_id").str().unwrap_or(""),
                p.get("stock_name").str().unwrap_or(""),
                p.at(&["leg", "code"]).str().unwrap_or(""),
                p.at(&["leg", "name"]).str().unwrap_or(""),
                p.at(&["leg", "ask"]).f64().unwrap_or(0.0)
            ));
        }
        reference.push((side.to_string(), J::Arr(picks)));
    }
    for p in &top {
        lines.push(format!(
            "  方向型｜{}｜一個月往這個方向的機會 {:.1}%｜可行 {:.0}%｜獲利 {:.0}%｜平均 {:+.1}%｜{} {}｜{} {}（賣價 {}，隱波 {:.0}%，成交 {:.0} 張）",
            p.get("side").str().unwrap_or(""),
            p.get("chance").f64().unwrap_or(0.0) * 100.0,
            p.get("feasibility").f64().unwrap_or(0.0) * 100.0,
            p.get("p_win").f64().unwrap_or(0.0) * 100.0,
            p.get("mean").f64().unwrap_or(0.0) * 100.0,
            p.get("stock_id").str().unwrap_or(""),
            p.get("stock_name").str().unwrap_or(""),
            p.at(&["leg", "code"]).str().unwrap_or(""),
            p.at(&["leg", "name"]).str().unwrap_or(""),
            p.at(&["leg", "ask"]).f64().unwrap_or(0.0),
            p.at(&["leg", "iv_ask"]).f64().unwrap_or(0.0) * 100.0,
            p.at(&["leg", "volume"]).f64().unwrap_or(0.0)
        ));
    }
    let mut ties = Vec::new();
    for (side, call) in [("看多", true), ("看空", false)] {
        let Some(first) = top.iter().find(|p| p.get("side").str() == Some(side)) else { continue };
        let want = py_round(first.get("chance").f64().unwrap_or(f64::NAN), 4);
        let n = lights.ups.keys().filter(|sid| agree(sid, call) && py_round(chance(sid, call, 0), 4) == want).count();
        ties.push((side.to_string(), J::Int(n as i64)));
    }
    jo! {
        "rule" => DIR_RULE,
        "horizon_days" => DIR_HORIZON,
        "base" => lights.base.clone(),
        "stocks" => sides_of.len(),
        "top" => J::Arr(top),
        "each" => J::Obj(each),
        "reference" => J::Obj(reference),
        "ties" => J::Obj(ties),
        "calls_pool" => pools[0],
        "puts_pool" => pools[1],
        "light_rule" => true,
        "light_kind" => "future",
        "light_as_of" => lights.as_of.clone(),
        "note" => "做法：和操作建議的做多、做空名單同樣的挑法（紅色系燈號的股票裡一個月後上漲的機會最高的買認購，\
                   綠色系燈號的股票裡一個月後下跌的機會最高的買認售，各前 10 檔；灰的兩邊都不挑；沒有符合條件權證的跳過）。\
                   方向機率有歷史驗證，但分辨力很弱；一週的機會 2026-12-09 檢驗沒有通過，所以用一個月的。\
                   權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）；可行機率不押方向，只看權證本身貴不貴，只供參考；\
                   假設權證的貴度不變；機率沒算手續費。",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 核心 AI 的名單：照排名列、沒有符合條件權證的股票也留著；沒有排名時才用以前的挑法
    #[test]
    fn the_ai_list_keeps_stocks_without_warrants() {
        use crate::stockrank::live::{Gone, LeftOut, Ranked, KEEP_TESTED, TESTED, TESTED_RECENT};
        let stocks = (0..60)
            .map(|i| Ranked {
                stock_id: format!("{}", 1101 + i),
                stock_name: format!("股{i}"),
                rank: i + 1,
                score: 3.0 - i as f64 / 10.0,
                up: None,
                up30: None,
                reasons: vec![],
                // 前 10 名：前 3 名 12-18 進的、其他今天新進；第 15 名續看；最後 10 名今天新進；倒數第 12 名續看
                since: match i {
                    0..3 | 14 | 48 => "2026-12-18".parse().ok(),
                    3..10 | 50.. => "2026-12-21".parse().ok(),
                    _ => None,
                },
            })
            .collect();
        let r = Ranking {
            as_of: "2026-12-21".parse().unwrap(),
            made_at: String::new(),
            model_year: 2026,
            model_from: None,
            model_made: String::new(),
            examples: 1,
            pool: 60,
            range: Some(300),
            range_from: "2026-12-23".parse().ok(),
            stocks,
            left_out: vec![LeftOut { stock_id: "7769".into(), stock_name: "新股".into(), why: "上市不到 750 個交易日".into() }],
            checked: 1,
            different: 0,
            usual: None,
            usual30: None,
            tested: TESTED,
            tested_recent: TESTED_RECENT,
            light_tested: None,
            list_before: "2026-12-18".parse().ok(),
            gone: vec![Gone { stock_id: "1130".into(), stock_name: "股29".into(), good: true, since: "2026-12-18".parse().unwrap(), rank: Some(30) }],
            keep_tested: Some(KEEP_TESTED),
            layer: None,
        };
        // 1101 紅、1160（最後一名）也紅：名單不看燈號；1102 沒有驗證過的機會
        let ups = HashMap::from([("1101".to_string(), (0.6, 0.61)), ("1160".to_string(), (0.58, 0.58))]);
        let side = HashMap::from([("1101".to_string(), 1), ("1160".to_string(), 1)]);
        let lights = Lights { base: J::Num(0.54), ups, as_of: J::Str("2026-12-21".into()), side, chart: Vec::new() };
        let dists = Dists { short: HashMap::new(), long: HashMap::new() };
        let (vol_of, spot, names) = (HashMap::from([("1101".to_string(), 0.3)]), BTreeMap::from([("1101".to_string(), 50.0)]), HashMap::new());
        let c = ScoreCtx { dists: &dists, vol: &[], vol_of: &vol_of, spot: &spot, names: &names };
        let mut lines = Vec::new();
        // 1160 有兩檔認售都不能用；1159 只有認購
        let w = |id: &str, call: bool, reason: &str| Warrant { stock_id: Some(id.into()), call, reason: Some(reason.into()), ..Warrant::default() };
        let all = [w("1160", false, "days"), w("1160", false, "money"), w("1160", true, "days"), w("1159", true, "volume")];
        let d = directional(&BTreeMap::new(), &c, &lights, Some(&r), &all, &mut lines);
        assert_eq!((d.get("rule").str(), d.get("rank_n").f64(), d.at(&["left_out", "7769"]).str()), (Some(RULE), Some(60.0), Some("上市不到 750 個交易日")));
        assert_eq!((d.get("range").f64(), d.get("range_from").str()), (Some(300.0), Some("2026-12-23")));
        let top = d.get("top").arr();
        let ids = |s: &str| top.iter().filter(|x| x.get("side").str() == Some(s)).filter_map(|x| x.get("stock_id").str()).collect::<Vec<_>>();
        assert_eq!(ids("看多"), (1101..1111).map(|i| i.to_string()).collect::<Vec<_>>());
        assert_eq!(ids("看空"), (1151..1161).rev().map(|i| i.to_string()).collect::<Vec<_>>(), "最不看好的在前");
        assert_eq!(top.len(), 20, "續看的不放進 top：紙上交易、對答案照舊只看各 10 檔");
        assert!(top.iter().all(|x| x.get("leg").is_null() && !x.has("kept")) && lines.iter().filter(|l| l.contains("沒有符合條件的認售權證")).count() == 11);
        assert_eq!(top.iter().map(|x| x.get("new").truthy()).collect::<Vec<_>>(), [vec![false; 3], vec![true; 17]].concat());
        assert_eq!((top[0].get("since").str(), top[3].get("since").str()), (Some("2026-12-18"), Some("2026-12-21")));
        // 續看的：也列權證（沒有的寫為什麼）、哪一天進名單
        let kept = d.get("kept").arr();
        assert_eq!(
            kept.iter().map(|x| (x.get("stock_id").str().unwrap(), x.get("side").str().unwrap(), x.get("rank").f64().unwrap())).collect::<Vec<_>>(),
            [("1115", "看多", 15.0), ("1149", "看空", 49.0)]
        );
        assert!(kept.iter().all(|x| x.get("since").str() == Some("2026-12-18") && !x.get("new").truthy() && x.get("why").str().is_some()));
        assert!(lines.iter().any(|l| l.contains("看好（續看，12-18 進名單）｜第 15 名 1115")) && lines.iter().any(|l| l.contains("看好（今天新進）｜第 4 名 1104")), "{lines:?}");
        let gone = &d.get("gone").arr()[0];
        assert_eq!((gone.get("stock_id").str(), gone.get("side").str(), gone.get("rank").f64(), d.get("gone").arr().len()), (Some("1130"), Some("看多"), Some(30.0), 1));
        assert_eq!((d.get("keep").f64(), d.get("list_before").str(), d.at(&["keep_tested", "good_up"]).f64()), (Some(20.0), Some("2026-12-18"), Some(KEEP_TESTED.good_up)));
        assert_eq!((top[0].get("chance").f64(), top[0].get("rank").f64(), top[0].get("spot").f64()), (Some(0.6), Some(1.0), Some(50.0)));
        assert!(top[1].get("chance").is_null() && top[1].get("spot").is_null());
        assert_eq!((top[10].get("chance").f64(), top[10].get("rank").f64()), (Some(1.0 - 0.58), Some(60.0)));
        assert_eq!(
            top[10].get("why").str(),
            Some("市場上有 2 檔認售權證，都不能用：1 檔快到期（離最後交易日不到 40 天）、1 檔履約價離現在的股價太遠（超過 25%）")
        );
        assert_eq!((top[11].get("why").str(), top[0].get("why").str()), (Some("市場上沒有這檔的認售權證"), Some("市場上沒有這檔的認購權證")));
        // 不看好名單旁邊的參考：由最後一名往前，跳過名單上的（最後 10 名）和續看的（1149），要綠色系又買得到認售權證；最多 10 檔
        let got = |green: &dyn Fn(&str) -> bool, has_put: &dyn Fn(&str) -> bool| put_reference(&r, green, has_put).iter().map(|s| s.stock_id.clone()).collect::<Vec<_>>();
        assert_eq!(got(&|_| true, &|_| true), ["1150", "1148", "1147", "1146", "1145", "1144", "1143", "1142", "1141", "1140"]);
        assert_eq!(got(&|id| id != "1150", &|id| ["1160", "1150", "1149", "1145", "1120", "1115", "1102"].contains(&id)), ["1145", "1120"], "名單上、續看的、不是綠燈的都不放");
        assert!(got(&|_| false, &|_| true).is_empty());
        assert_eq!((d.get("reference").has("看空"), d.at(&["reference", "看空"]).arr().len()), (true, 0), "沒有認售權證的都不放");
        assert!(rank_line(&jo! {"side" => "看空", "reference" => true, "rank" => 50, "stock_id" => "1150", "stock_name" => "股49"}).contains("不看好（參考，不在名單上）｜第 50 名 1150 股49"));
        let old = directional(&BTreeMap::new(), &c, &lights, None, &all, &mut lines);
        assert_eq!((old.get("rule").str(), old.get("top").arr().len()), (Some(DIR_RULE), 0));
    }

    #[test]
    fn crc_seeds_like_python() {
        // zlib.crc32(b"2330:call") = 1982218243（Python）
        let mut c = flate2::Crc::new();
        c.update(b"2330:call");
        assert_eq!(c.sum(), 1_982_218_243);
    }

    #[test]
    fn kahan_group_mean() {
        let m = group_mean(&[1.0, 2.0, 3.0, f64::NAN, 5.0], &[0, 1, 0, 1, 1], 3);
        assert_eq!(m[0], 2.0);
        assert_eq!(m[1], 3.5);
        assert!(m[2].is_nan());
    }

    #[test]
    fn sorted_groups_use_reduceat_like_pandas() {
        // pandas 3.1.1：pd.Series([1, 1e16, -1e16, 1e16, 1, -1e16]).groupby([0, 0, 0, 1, 1, 1]).mean() = [1/3, 0]
        let m = group_mean(&[1.0, 1e16, -1e16, 1e16, 1.0, -1e16], &[0, 0, 0, 1, 1, 1], 2);
        assert_eq!(m, vec![1.0 / 3.0, 0.0]);
    }

    #[test]
    fn lexsort_keeps_order_on_ties() {
        assert_eq!(lexsort_desc(&[0.5, 0.9, 0.9, 0.1], &[0.0, -0.1, 0.2, 9.0]), vec![2, 1, 0, 3]);
        assert_eq!(lexsort_desc(&[1.0, 1.0], &[0.3, 0.3]), vec![0, 1]);
    }
}

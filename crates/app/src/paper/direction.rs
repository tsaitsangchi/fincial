//! 操作建議頁的方向機率（paper_trade.direction_today、direction_probs；ml/direction_model.py 的預測）。

use std::collections::HashMap;

use anyhow::{Context, Result, bail};
use chrono::NaiveDate;

use super::rules::{C4_WEIGHTS, c1_composite, high_asof};
use super::{Ctx, N_SIDE, STOCK_DIR_TODAY, Table, fill, order, rank_pct, write_text};
use crate::bigmove::Side;
use crate::stockturn::json::{J, jo, py_dumps};
use crate::stockturn::pd::np_interp;
use crate::stockturn::probs::Calibration;

const BEST_MARKET_MODEL: &str = "邏輯迴歸（全部特徵）";
/// 2010 起 10 日大漲 > +3% 的歷史頻率（與 crates/app/src/evaluate.rs 的 UP_BASE 相同）
const BIG_UP_BASE: f64 = 0.215;
/// OpenBLAS 在這個列數以上會分給多個執行緒算（加法順序不同）；名單只有約 100 檔
const GEMV_MAX_ROWS: usize = 2600;

/// numpy 的 M @ c（OpenBLAS 0.3 Haswell dgemv_t，單一範圍）：每列和 c 的內積，照它的加法順序
/// （前面每 4 列一組：4 個 FMA 累加器；剩 2 列：2 個一般累加器；剩 1 列：4 個一般累加器；最後 1–3 個元素另外加）
fn gemv(m: &[Vec<f64>], c: &[f64]) -> Vec<f64> {
    let n = m.len();
    let p = c.len();
    let m3 = p & 3;
    let body = p - m3;
    let n4 = n - n % 4;
    m.iter()
        .enumerate()
        .map(|(j, a)| {
            let v = if body == 0 {
                0.0
            } else if j < n4 {
                let mut acc = [0.0f64; 4];
                for i in (0..body).step_by(4) {
                    for l in 0..4 {
                        acc[l] = a[i + l].mul_add(c[i + l], acc[l]);
                    }
                }
                (acc[0] + acc[2]) + (acc[1] + acc[3])
            } else if n % 4 >= 2 && j < n4 + 2 {
                let mut acc = [0.0f64; 2];
                for i in (0..body).step_by(2) {
                    for l in 0..2 {
                        acc[l] += a[i + l] * c[i + l];
                    }
                }
                acc[0] + acc[1]
            } else {
                let mut acc = [0.0f64; 4];
                for i in (0..body).step_by(4) {
                    for l in 0..4 {
                        acc[l] += a[i + l] * c[i + l];
                    }
                }
                (acc[0] + acc[2]) + (acc[1] + acc[3])
            };
            match m3 {
                0 => v,
                1 => a[body].mul_add(c[body], v),
                2 => v + a[body].mul_add(c[body], a[body + 1] * c[body + 1]),
                _ => v + a[body + 2].mul_add(c[body + 2], a[body].mul_add(c[body], a[body + 1] * c[body + 1])),
            }
        })
        .collect()
}

/// direction_model.ranks：當天樣本內的百分位排名減 0.5，缺值 = 0（每列一檔）
fn dm_ranks(x: &Table, feats: &[String]) -> Vec<Vec<f64>> {
    let n = x.len();
    let cols: Vec<Vec<f64>> = feats
        .iter()
        .map(|f| if x.has(f) { rank_pct(x.col(f)).iter().map(|r| if r.is_nan() { 0.0 } else { r - 0.5 }).collect() } else { vec![0.0; n] })
        .collect();
    (0..n).map(|i| cols.iter().map(|c| c[i]).collect()).collect()
}

/// direction_model.predict（邏輯迴歸、集成，可再帶保序校準）
fn predict(spec: &J, x: &Table) -> Result<Vec<f64>> {
    let n = x.len();
    let raw: Vec<f64> = match spec.get("type").str().unwrap_or("") {
        "ensemble" => {
            let members: Vec<Vec<f64>> = spec.get("members").arr().iter().map(|m| predict(m, x)).collect::<Result<_>>()?;
            if members.is_empty() {
                bail!("集成模型沒有成員");
            }
            (0..n)
                .map(|i| {
                    let mut s = members[0][i];
                    for m in &members[1..] {
                        s += m[i];
                    }
                    s / members.len() as f64
                })
                .collect()
        }
        "logit" => {
            if n > GEMV_MAX_ROWS {
                bail!("個股方向模型一次算 {n} 檔，超過 Rust 版照抄 OpenBLAS 的範圍");
            }
            let feats: Vec<String> = spec.get("features").arr().iter().filter_map(|f| f.str().map(str::to_string)).collect();
            let coef = spec.get("coef").f64s();
            if coef.len() != feats.len() {
                bail!("個股方向模型的係數和特徵數不同");
            }
            let b = spec.get("intercept").f64().context("個股方向模型沒有截距")?;
            gemv(&dm_ranks(x, &feats), &coef).iter().map(|v| 1.0 / (1.0 + (-(v + b)).exp())).collect()
        }
        other => bail!("個股方向模型的種類「{other}」還沒有 Rust 版（改跑 Python 版）"),
    };
    let cal = spec.get("calibration");
    Ok(if cal.truthy() {
        let (xs, ys) = (cal.get("x").f64s(), cal.get("y").f64s());
        raw.iter().map(|p| np_interp(*p, &xs, &ys)).collect()
    } else {
        raw
    })
}

/// live_calibration.beat_kind
fn beat_kind(relative_name: Option<&str>, h: Option<&str>) -> String {
    if let Some(h) = h {
        return format!("個股 {h} 日跑贏加權指數（全部股票）");
    }
    let rel = if relative_name.unwrap_or("").contains("加權指數") { "跑贏加權指數" } else { "跑贏大盤" };
    format!("個股{rel}（全部股票）")
}

fn adjust(cal: &Calibration, kind: &str, p: f64) -> f64 {
    cal.adjust(kind, &J::Num(p)).f64().unwrap_or(p)
}

/// 個股方向模型（frame 內排名後）：p_rel、p_up、p5／p10；照上線結果自動校正過的另存 *_raw
fn direction_probs(cx: &Ctx, frame: &Table, d: NaiveDate, dm: &J, cal: &Calibration) -> Result<Table> {
    let mut y = frame.clone();
    let high = high_asof(cx.revenue_high()?, d, &y.ids);
    y.set("rev_high_12", high);
    let n = y.len();
    if y.has("rev_yoy") && y.has("foreign_ratio_chg_60") {
        let a = fill(&rank_pct(y.col("rev_yoy")), 0.5);
        let b = fill(&rank_pct(y.col("foreign_ratio_chg_60")), 0.5);
        y.set("c4", (0..n).map(|i| 0.5 * a[i] + 0.5 * b[i]).collect());
    }
    let spec = |m: &J| -> J {
        if m.has("type") {
            m.clone()
        } else {
            let mut s = jo! {"type" => "logit", "features" => dm.get("features").clone()};
            for (k, v) in m.entries() {
                s.set(k, v.clone());
            }
            s
        }
    };
    let mut out = Table { ids: y.ids.clone(), ..Default::default() };
    out.set("p_rel", predict(&spec(dm.at(&["上線模型", "relative"])), &y)?);
    out.set("p_up", predict(&spec(dm.at(&["上線模型", "absolute"])), &y)?);
    for (h, m) in dm.get("horizons").entries() {
        out.set(&format!("p{h}"), predict(m, &y)?);
    }
    if cal.active() {
        let rel = out.col("p_rel").to_vec();
        let kind = beat_kind(dm.get("relative_name").str(), None);
        out.set("p_rel_raw", rel.clone());
        out.set("p_rel", rel.iter().map(|v| adjust(cal, &kind, *v)).collect());
        for (h, _) in dm.get("horizons").entries() {
            let v = out.col(&format!("p{h}")).to_vec();
            let kind = beat_kind(None, Some(h));
            out.set(&format!("p{h}_raw"), v.clone());
            out.set(&format!("p{h}"), v.iter().map(|x| adjust(cal, &kind, *x)).collect());
        }
    }
    Ok(out)
}

fn read_if(path: &std::path::Path) -> Result<Option<J>> {
    if path.exists() { Ok(Some(J::read(path)?)) } else { Ok(None) }
}

/// 大跌、大漲預警的模型（[`crate::bigmove`]）今天的機率：特徵取最新的值（缺的用訓練期平均），標準化後邏輯迴歸
fn big_move_p(cx: &Ctx, mdl: &J) -> Result<(String, f64)> {
    let f = crate::dirtoday::load(&cx.conn)?;
    let feats: Vec<&str> = mdl.get("features").arr().iter().filter_map(J::str).collect();
    let (mean, std, coef) = (mdl.get("mean").f64s(), mdl.get("std").f64s(), mdl.get("coef").f64s());
    if feats.len() >= 16 || mean.len() != feats.len() || std.len() != feats.len() || coef.len() != feats.len() {
        // numpy 的一維內積（OpenBLAS ddot）在 16 個以上時改用向量化的加法順序，這裡只照抄 16 個以下的
        bail!("大漲、大跌預警的特徵數 {} 不在照抄的範圍", feats.len());
    }
    let mut dot = 0.0f64;
    for (k, name) in feats.iter().enumerate() {
        let j = f.names.iter().position(|n| n == name).with_context(|| format!("大盤特徵沒有 {name}"))?;
        let last = f.cols[j].iter().rev().find(|v| !v.is_nan()).copied().unwrap_or(f64::NAN);
        let x = if last.is_nan() { mean[k] } else { last };
        let z = (x - mean[k]) / std[k];
        dot += z * coef[k];
    }
    let b = mdl.get("intercept").f64().context("大漲、大跌預警的模型沒有截距")?;
    let p = 1.0 / (1.0 + (-(dot + b)).exp());
    Ok((f.dates.last().cloned().unwrap_or_default(), p))
}

/// 大跌、大漲預警（兩週後跌、漲超過 5%）：檢驗通過的才寫
fn big_move(cx: &Ctx, side: Side, cal: &Calibration) -> Result<Option<J>> {
    let Some(m) = read_if(&cx.dir.join(side.file()))?.filter(|m| m.get("放上頁面").truthy()) else { return Ok(None) };
    let (date, p) = big_move_p(cx, m.get("上線模型"))?;
    let calib = m.get("校準").arr();
    // max(b[0] for b in 校準)；max(校準)[1]（串列逐項比大小：第一項最大的，同的再比第二項）
    let calib_max = calib.iter().filter_map(|b| b.arr().first().and_then(J::f64)).fold(f64::NEG_INFINITY, f64::max);
    let best = calib.iter().max_by(|a, b| {
        let (a, b) = (a.f64s(), b.f64s());
        a.partial_cmp(&b).expect("數字")
    });
    let mut item = jo! {"date" => date, "p" => adjust(cal, side.kind(), p), "base" => m.get(&format!("{}比例", side.word())).clone()};
    if cal.active() {
        item.set("p_raw", p);
    }
    item.set("feasibility", m.at(&["vs 歷史頻率", "可行機率"]).clone());
    item.set("feasibility_alt", m.at(&["vs 固定 5%", "可行機率"]).clone());
    item.set("calib_max", calib_max);
    item.set("calib_max_actual", best.map_or(J::Null, |b| b.arr().get(1).cloned().unwrap_or_default()));
    Ok(Some(item))
}

/// 操作建議頁的方向機率：大盤（最佳模型的上漲機率、大漲、大跌）與個股（C4 前 10／後 10、方向型名單、全部股票）
pub(crate) fn direction_today(cx: &Ctx, sc: &Table, ds: &str, cal: &Calibration) -> Result<J> {
    let dir = cx.dir;
    let mut out = jo! {"date" => ds};
    if let Some(d) = read_if(&dir.join(crate::dirtoday::FILE))? {
        let feas = read_if(&dir.join("feasibility.json"))?.map_or(J::obj(), |f| f.get("market").clone());
        let mut market = J::obj();
        for (h, v) in d.entries() {
            let m = v.get(BEST_MARKET_MODEL);
            if !matches!(m, J::Obj(_)) {
                continue;
            }
            // 依預測進出場（台指期）的歷史可行機率：全期與 2023 起的最小、最大
            let mut fv: Vec<f64> = Vec::new();
            for per in ["合計", "2023 起"] {
                for (k, x) in feas.get(h).get(BEST_MARKET_MODEL).get(per).get("交易").entries() {
                    if k.contains("台指期") {
                        fv.push(x.get("可行機率").f64().context("可行機率")?);
                    }
                }
            }
            let up = m.get("上漲機率").f64().context("上漲機率")?;
            let feasibility = if fv.is_empty() {
                let f = m.get("依預測進出場的可行機率").f64().context("可行機率")?;
                vec![f, f]
            } else {
                vec![fv.iter().copied().fold(f64::INFINITY, f64::min), fv.iter().copied().fold(f64::NEG_INFINITY, f64::max)]
            };
            let mut item = jo! {
                "date" => v.get("資料日期").clone(), "model" => BEST_MARKET_MODEL, "up" => adjust(cal, &format!("大盤 {h} 日上漲"), up),
                "base" => v.get("歷史上漲比例").clone(), "feasibility" => feasibility,
            };
            if cal.active() {
                item.set("up_raw", up);
            }
            market.set(h, item);
        }
        out.set("market", market);
    }
    // 已驗證的大盤 10 日大漲（> +3%）機率：風險模型（每日 risk_predictions）
    let row: Option<(String, f64)> = cx
        .conn
        .query_row(
            "SELECT date, value FROM risk_predictions WHERE scope = 'market' AND metric = 'p_up3_10' \
             AND substr(model_version, 1, 9) = 'risk-v1-2' AND date <= ? ORDER BY date DESC, model_version DESC LIMIT 1",
            [ds],
            |r| Ok((r.get(0)?, r.get(1)?)),
        )
        .map(Some)
        .or_else(|e| if matches!(e, rusqlite::Error::QueryReturnedNoRows) { Ok(None) } else { Err(e) })?;
    if let Some((date, p)) = row {
        let rf = read_if(&dir.join("feasibility_risk.json"))?.unwrap_or_default();
        let f = rf.entries().iter().find(|(k, _)| k.starts_with("大盤 10 日大漲")).map_or(J::Null, |(_, v)| v.get("可行機率").clone());
        let mut item = jo! {"date" => date, "p" => adjust(cal, "大盤 10 日大漲 > 3%", p), "base" => BIG_UP_BASE, "feasibility" => f};
        if cal.active() {
            item.set("p_raw", p);
        }
        out.set("big_up", item);
    }
    // 大漲 > +5%、大跌 < −5%（使用者 2026-12-24：「有大跌預警，就要有大漲預警」）
    for (key, side) in [("big_up5", Side::Up), ("big_down", Side::Down)] {
        if let Some(mut item) = big_move(cx, side, cal)? {
            // 漲超過 5% 一定也漲超過 3%：兩個模型各算各的，大約 2% 的日子會反過來，這時用小的那個
            let up3 = out.get("big_up");
            if let (Side::Up, Some(p), Some(p3)) = (side, item.get("p").f64(), up3.get("p").f64())
                && p > p3
                && up3.get("date").str() == item.get("date").str()
            {
                item.set("p", p3);
            }
            out.set(key, item);
        }
    }
    // 個股：C4 的選股（營收年增＋外資持股變化），機率 = 2015–2022 同名次的歷史命中率（ml/c4_check.py）
    let allowed = cx.allowed_ids(ds)?;
    let pool = match &allowed {
        Some(a) => sc.filter_ids(a),
        None => sc.clone(),
    };
    let Some(c4) = read_if(&dir.join("c4_check.json"))?.filter(|_| pool.len() >= 2 * N_SIDE) else { return Ok(out) };
    let today: NaiveDate = ds.parse()?;
    let rates = c4.get("命中率（2015–2022）").clone();
    let feas = c4.at(&["2015–2022（主要檢驗）", "C4", "可行機率"]).clone();
    let mut lo = feas.clone();
    if let Some(c5) = read_if(&dir.join("c5_check.json"))? {
        let other = c5.at(&["當時名單", "2015–2022（主要檢驗）", "C4", "可行機率"]).clone();
        if other.f64() < feas.f64() {
            lo = other;
        }
    }
    let pred_vol = cx.pred_vol(ds)?;
    let x0 = c1_composite(&pool, &pred_vol, &C4_WEIGHTS);
    let x = x0.take(&order(x0.col("score"), true));
    let k = x.len();
    let longs: Vec<String> = x.ids[k.saturating_sub(N_SIDE)..].iter().rev().cloned().collect();
    let shorts: Vec<String> = x.ids[..N_SIDE.min(k)].to_vec();
    let grp = |r: usize| if r <= 5 { "1-5" } else { "6-10" };
    let side_items = |ids: &[String], side: &str| -> Vec<J> {
        ids.iter().enumerate().map(|(i, s)| jo! {"stock_id" => s.as_str(), "p" => rates.get(side).get(grp(i + 1)).clone()}).collect()
    };
    let mut stocks = jo! {
        "strategy" => "C4", "horizon" => cx.cal.hold_to_next_expiry(today), "feasibility" => vec![lo, feas], "method" => "rank",
        "long" => side_items(&longs, "long"), "short" => side_items(&shorts, "short"),
    };
    let Some(dm) = read_if(&dir.join("stock_direction_model.json"))? else {
        out.set("stocks", stocks);
        return Ok(out);
    };
    // 每檔各自的機率：整個選股範圍一起排名後算（各分頁共用同一個數字）；範圍外的股票才用只在股票期貨裡排名的
    let z = c1_composite(sc, &pred_vol, &C4_WEIGHTS);
    let probs = direction_probs(cx, &z, today, &dm, cal)?;
    let pcx = direction_probs(cx, &x, today, &dm, cal)?;
    let horizons: Vec<String> = dm.get("horizons").entries().iter().map(|(h, _)| h.clone()).collect();
    let mut pc: HashMap<String, HashMap<String, f64>> = HashMap::new();
    for t in [&pcx, &probs] {
        for (i, s) in t.ids.iter().enumerate() {
            let e = pc.entry(s.clone()).or_default();
            for c in ["p_rel".to_string(), "p_up".to_string()].iter().chain(horizons.iter().map(|h| format!("p{h}")).collect::<Vec<_>>().iter()) {
                let v = t.col(c)[i];
                if !v.is_nan() {
                    e.insert(c.clone(), v);
                }
            }
        }
    }
    let chk = dm.get("檢驗");
    stocks.set("relative_name", if dm.has("relative_name") { dm.get("relative_name").clone() } else { J::from("跑贏大盤") });
    stocks.set("short_base", J::Obj(dm.get("horizons").entries().iter().map(|(h, v)| (h.clone(), v.get("base").clone())).collect()));
    stocks.set("base_beat", chk.at(&["相對（跑贏大盤）", "訓練期比例"]).clone());
    stocks.set("base_up", chk.at(&["絕對（會漲）", "訓練期比例"]).clone());
    stocks.set("up_auc", chk.at(&["絕對（會漲）", "AUC"]).clone());
    stocks.set(
        "up_calibration",
        J::Arr(chk.at(&["絕對（會漲）", "校準"]).arr().iter().map(|c| J::Arr(vec![c.get("預測").clone(), c.get("實際").clone()])).collect()),
    );
    let use_model = dm.get("相對機率改用模型").truthy();
    for (side, flip) in [("long", false), ("short", true)] {
        let Some(J::Arr(items)) = stocks.get_mut(side) else { continue };
        for it in items.iter_mut() {
            let sid = it.get("stock_id").str().unwrap_or_default().to_string();
            let v = &pc[&sid];
            it.set("p_up", v["p_up"]);
            for h in &horizons {
                let m = v[&format!("p{h}")];
                it.set(&format!("p{h}"), if flip { 1.0 - m } else { m });
            }
            if use_model {
                let r = v["p_rel"];
                it.set("p", if flip { 1.0 - r } else { r });
            }
        }
    }
    if use_model {
        stocks.set("method", "model");
    }
    // 個股方向型名單：整個選股範圍中跑贏機率最高／最低的 10 檔，附預期超額報酬（2023 起同機率組的平均）
    let bins: Vec<Vec<J>> = chk.at(&["相對（跑贏大盤）", "超額報酬依機率分組"]).arr().iter().map(|b| b.arr().to_vec()).collect();
    let edge = |b: &[J]| b.get(1).and_then(J::f64).unwrap_or(f64::NAN);
    let excess = |p: f64| -> J {
        bins.iter()
            .find(|b| p <= edge(b))
            .map(|b| b[2].clone())
            .unwrap_or_else(|| bins.last().map_or(J::Null, |b| b[2].clone()))
    };
    let excess_se = |p: f64| -> J { bins.iter().find(|b| p <= edge(b) && b.len() > 3).map_or(J::Null, |b| b[3].clone()) };
    let active = cal.active();
    let p_rel = probs.col("p_rel");
    let praw = |i: usize| if active { probs.col("p_rel_raw")[i] } else { p_rel[i] };
    let ord = order(p_rel, true);
    let mk_item = |i: usize, flip: bool| -> J {
        let mut it = jo! {
            "stock_id" => probs.ids[i].as_str(), "p" => if flip { 1.0 - p_rel[i] } else { p_rel[i] }, "p_up" => probs.col("p_up")[i],
            "excess" => excess(praw(i)),
        };
        for h in &horizons {
            let v = probs.col(&format!("p{h}"))[i];
            it.set(&format!("p{h}"), if flip { 1.0 - v } else { v });
        }
        it
    };
    let n = ord.len();
    stocks.set("model_long", ord[n.saturating_sub(N_SIDE)..].iter().rev().map(|&i| mk_item(i, false)).collect::<Vec<_>>());
    stocks.set("model_short", ord[..N_SIDE.min(n)].iter().map(|&i| mk_item(i, true)).collect::<Vec<_>>());
    stocks.set("model_pool", n);
    let all: Vec<J> = ord
        .iter()
        .map(|&i| {
            let mut it = jo! {"stock_id" => probs.ids[i].as_str(), "p" => p_rel[i]};
            for h in &horizons {
                it.set(&format!("p{h}"), probs.col(&format!("p{h}"))[i]);
            }
            if active {
                it.set("p_raw", probs.col("p_rel_raw")[i]);
                for h in &horizons {
                    it.set(&format!("p{h}_raw"), probs.col(&format!("p{h}_raw"))[i]);
                }
            }
            it
        })
        .collect();
    stocks.set("model_all", all);
    // 給權證名單用：整個範圍每檔的機率
    let mut per = J::obj();
    for &i in &ord {
        per.set(
            &probs.ids[i],
            jo! {"p_rel" => p_rel[i], "p_up" => probs.col("p_up")[i], "excess" => excess(praw(i)), "excess_se" => excess_se(praw(i))},
        );
    }
    let today_file = jo! {"date" => ds, "base_beat" => stocks.get("base_beat").clone(), "stocks" => per};
    write_text(&dir.join(STOCK_DIR_TODAY), &py_dumps(&today_file, Some(1)))?;
    out.set("stocks", stocks);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gemv_tail_rules() {
        // 7 列 × 6 個特徵：前 4 列 FMA、接著 2 列兩個累加器、最後 1 列四個累加器，尾巴 2 個元素
        let m: Vec<Vec<f64>> = (0..7).map(|j| (0..6).map(|i| ((j * 6 + i) as f64 * 0.37).sin()).collect()).collect();
        let c: Vec<f64> = (0..6).map(|i| (i as f64 * 0.91).cos()).collect();
        let y = gemv(&m, &c);
        for (j, row) in m.iter().enumerate() {
            let exact: f64 = row.iter().zip(&c).map(|(a, b)| a * b).sum();
            assert!((y[j] - exact).abs() < 1e-12);
        }
    }
}

//! `fincial decide`：決策建議的排版（計算在 `fincial_app::decision`）。

use anyhow::Result;
use fincial_app::decision::{DecisionReport, EtfKind, MIN_RECOMMENDED, RiskSource, VolMethod, decision_report};
use fincial_features::decision::HIGH_RISK_VOL;
use fincial_storage::SqliteStorage;

/// 未指定持股時，示範列出的檔數。
const DEMO_ROWS: usize = 15;

pub fn report(store: &SqliteStorage, target_vol: f64, holdings: &[String], json: bool) -> Result<()> {
    let r = decision_report(store, target_vol, holdings)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        print(&r);
    }
    Ok(())
}

fn print(r: &DecisionReport) {
    let pct = |x: f64| format!("{:.0}%", x * 100.0);
    println!("# 決策建議（大盤資料到 {}，個股資料到 {}，模型 {}）", r.market_date, r.panel_date, r.model_version);
    println!("本工具不預測漲跌；以下只依已驗證的風險預測決定「分散、權重、整體風險」。\n");
    println!("## 1. 大盤：{}（預測未來 20 日波動 {}）", r.market.state.label(), pct(r.market.pred_vol));

    let n = r.positions.len();
    println!("\n## 2. 分散程度：{} 檔", n);
    match &r.breadth_warning {
        Some(w) => {
            println!(
                "- 注意：少於 {MIN_RECOMMENDED} 檔。歷史上隨機持有約 {} 檔一年，比 100 檔等權重少賺超過 10% 的機率 {}、多賺超過 10% {}；完全沒挑到漲最多那一成的機率 {}（跌最多那一成 {}）",
                w.sample_size,
                pct(w.p_lag_10pct),
                pct(w.p_lead_10pct),
                pct(w.p_miss_top10),
                pct(w.p_miss_bottom10)
            );
            println!("- 報酬集中在少數股票（前 20% 貢獻 77% 的正報酬）；挑不出是哪些時，分散或以 ETF 為主較安全");
        }
        None => println!("- 檔數足夠：歷史上持有 {MIN_RECOMMENDED} 檔以上，完全錯過前 10% 大漲股的機率約 2% 以下"),
    }
    if !r.caps_apply {
        println!("- 檔數太少，單檔上限（15%、高風險股減半）無法同時滿足；權重只依波動倒數分配");
    }

    println!("\n## 3. 每檔建議權重（股票部位內；波動越高權重越低，預測波動 ≥ {} 上限減半）", pct(HIGH_RISK_VOL));
    let shown = if r.holdings_given { n } else { DEMO_ROWS.min(n) };
    for p in &r.positions[..shown] {
        let flag = if p.high_risk { "  高風險：不建議放空" } else { "" };
        let est = if p.source == RiskSource::Realized { "（估計）" } else { "" };
        println!(
            "  {:<6} {:<8} 收盤 {:>8}  權重 {:>6.2}%  預測波動 {:>4}{est}  極端漲跌 {:>4}{flag}",
            p.stock_id,
            p.name,
            fmt_close(p.close, r.market_date),
            p.weight * 100.0,
            pct(p.pred_vol),
            p.p_extreme.map_or("-".into(), pct)
        );
    }
    if r.positions.iter().any(|p| p.source == RiskSource::Realized) {
        println!("  （估計）＝不在選股範圍、沒有模型預測：用最近 60 日的實際波動，未經驗證");
    }
    if !r.holdings_given && n > DEMO_ROWS {
        println!("  …（以整個選股範圍 {n} 檔示範；用 --holdings 指定自己的持股）");
    }
    if !r.missing.is_empty() {
        println!("  沒有資料（先 fincial watch add 代號，並同步日 K）：{}", r.missing.join("、"));
    }
    if !r.hedges.is_empty() {
        println!("\n## 反向／槓桿 ETF（不放進權重；本工具不建議避險比例，因為那等於預測方向）");
        for h in &r.hedges {
            let kind = match h.kind {
                EtfKind::Inverse => "反向",
                EtfKind::Leveraged => "槓桿",
            };
            println!(
                "  {:<7} {:<10} {kind}  收盤 {:>8}  近 60 日波動 {:>4}  與股票部位相關 {:>5}  β {:>5}",
                h.stock_id,
                h.name,
                fmt_close(h.close, r.market_date),
                h.vol_60.map_or("-".into(), pct),
                h.corr_to_stocks.map_or("-".into(), |c| format!("{c:+.2}")),
                h.beta_to_stocks.map_or("-".into(), |b| format!("{b:+.2}"))
            );
        }
        println!("  β 的意思：股票部位漲跌 1% 時，它約變動 β%。反向 ETF 的 β 為負，可降低整體波動");
        println!("  注意：反向與槓桿 ETF 每日重設，持有超過一天後報酬會偏離指數倍數，盤勢震盪時偏離更大；較適合短期避險");
        if r.hedges.iter().any(|h| h.vol_60.is_none()) {
            println!("  沒有近期日 K 的請先：fincial watch add 代號（每日排程會同步）");
        }
    }

    println!("\n## 4. 整體風險（目標年化波動 {}）", pct(r.target_vol));
    match r.vol_method {
        VolMethod::Equicorr => println!("- 股票之間的平均相關：{}（20 日 {}、60 日 {}，取較大者）", pct(r.rho), r.rho_20.map_or("-".into(), pct), r.rho_60.map_or("-".into(), pct)),
        VolMethod::SampleCorr => println!("- 有選股範圍以外的持股：組合波動改用持股之間實際的 60 日相關（未經驗證；選股範圍平均相關 {}）", pct(r.rho)),
    }
    if r.vol_method == VolMethod::Equicorr {
        println!(
            "- 這組股票全額持有時，預估年化波動約 {}（回測中實際約為預估的 {}–{} 倍，中位數 {:.2}）",
            pct(r.portfolio_vol),
            r.vol_ratio_q25,
            r.vol_ratio_q75,
            r.vol_ratio_median
        );
    } else {
        println!("- 這組股票全額持有時，預估年化波動約 {}", pct(r.portfolio_vol));
    }
    println!("- 要接近目標波動，股票部位約 {}，其餘為現金（每月調整一次即可）", pct(r.exposure));
    if let Some(rv) = r.realized_vol {
        match r.spike_exposure {
            Some(e) => println!(
                "- ⚠ 這組持股最近 20 日的實際波動是 {}，明顯高於預估的 {}：波動正在急升，預估可能偏低；保守做法是依實際波動，股票部位約 {}",
                pct(rv),
                pct(r.portfolio_vol),
                pct(e)
            ),
            None => println!("- 這組持股最近 20 日的實際波動是 {}，與預估相近", pct(rv)),
        }
    }
    match r.vol_method {
        VolMethod::Equicorr => println!("- 驗證：每月依此調整，實際波動落在目標 ±25% 的年份為 2015–2022 年 7/8、2023–2026 年 3/4；仍不是保證"),
        VolMethod::SampleCorr => println!("- 含選股範圍以外的持股時，這個估計方法未經驗證，只作參考"),
    }
    println!("- 換股原則：權重變動小於 2 個百分點、或持股比例變動小於 10 個百分點時不必調整（成本是確定的）");
}

/// 收盤價（兩位小數）；日期早於報告日期時附上日期，避免誤以為是當天價格。
fn fmt_close(c: Option<fincial_app::LastClose>, as_of: chrono::NaiveDate) -> String {
    match c {
        Some(c) if c.date < as_of => format!("{:.2}（{}）", c.price, c.date.format("%m-%d")),
        Some(c) => format!("{:.2}", c.price),
        None => "-".into(),
    }
}

//! `fincial risk`：每日風險報告的排版（計算在 `fincial_app::risk`）。

use anyhow::Result;
use chrono::NaiveDate;
use fincial_app::risk::{NamedStockRisk, RiskReport, risk_report};
use fincial_storage::SqliteStorage;

const TOP: usize = 10;

pub fn report(store: &mut SqliteStorage, version: Option<&str>, date: Option<NaiveDate>, catch_up: bool, json: bool) -> Result<()> {
    let r = risk_report(store, version, date, catch_up)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        print(&r);
    }
    Ok(())
}

fn print(r: &RiskReport) {
    if let (Some(first), Some(last)) = (r.caught_up.first(), r.caught_up.last()) {
        println!("補上漏掉的 {} 個交易日：{first} ~ {last}", r.caught_up.len());
    }
    let m = &r.market;
    println!("# 風險報告（大盤資料到 {}，個股資料到 {}，模型 {}）", r.market_date, r.panel_date, r.model_version);
    if r.model_is_stale() {
        println!("提示：模型訓練資料只到 {}（{} 天前），建議執行 fincial train 重新訓練", r.trained_through, r.model_age_days());
    }
    let pct = |x: f64| format!("{:.0}%", x * 100.0);
    println!("\n## 大盤：{}", m.state.label());
    println!("- 預測未來 20 日波動率：{}（過去 20 日 {}；平常約 15–20%）", pct(m.pred_vol), m.past_vol.map_or("-".into(), pct));
    println!("- 未來 10 日大漲 > +3% 的機率：{}（歷史平均約 22%）", pct(m.p_up));
    println!("- 未來 10 日大跌 < −5% 的機率：{}（歷史平均約 5%；此項未通過驗證，只作參考）", pct(m.p_down));
    println!("- 維持 15% 波動所需持股比例：{}（風險控制用，回測中不會提高報酬）", pct(m.exposure));

    println!("\n## 個股（選股範圍 {} 檔；極端漲跌 = 未來 20 日超額報酬落在前後 10%，基準 10%）", r.stocks.len());
    let mut sorted: Vec<&NamedStockRisk> = r.stocks.iter().collect();
    sorted.sort_by(|a, b| b.risk.pred_vol.total_cmp(&a.risk.pred_vol));
    let line = |s: &NamedStockRisk| {
        let k = &s.risk;
        println!(
            "  {:<6} {:<8} {:<12} 收盤 {:>8}  預測波動 {:>4}  極端漲跌 {:>4}",
            k.stock_id,
            s.name,
            k.industry,
            fmt_close(s.close, r.market_date),
            pct(k.pred_vol),
            pct(k.p_extreme)
        );
    };
    println!("高風險 {TOP} 檔（容易暴漲暴跌：部位要小、避免放空）：");
    sorted.iter().take(TOP).for_each(|s| line(s));
    println!("低風險 {TOP} 檔：");
    sorted.iter().rev().take(TOP).for_each(|s| line(s));
}

/// 收盤價（兩位小數）；日期早於報告日期時附上日期，避免誤以為是當天價格。
fn fmt_close(c: Option<fincial_app::LastClose>, as_of: chrono::NaiveDate) -> String {
    match c {
        Some(c) if c.date < as_of => format!("{:.2}（{}）", c.price, c.date.format("%m-%d")),
        Some(c) => format!("{:.2}", c.price),
        None => "-".into(),
    }
}

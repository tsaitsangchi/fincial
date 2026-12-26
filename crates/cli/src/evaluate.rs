//! `fincial evaluate`：紙上交易評估的排版（計算在 `fincial_app::evaluate`）。

use std::path::Path;

use anyhow::Result;
use fincial_app::evaluate::{VersionEvaluation, evaluate, save};
use fincial_storage::SqliteStorage;

/// 算好也存起來，網頁打開不用等
pub fn report(store: &SqliteStorage, dir: &Path, json: bool) -> Result<()> {
    let all = evaluate(store)?;
    save(dir, store, &all)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&all)?);
    } else {
        all.iter().for_each(print);
    }
    Ok(())
}

fn print(v: &VersionEvaluation) {
    println!("\n== {}（{} ~ {}）", v.model_version, v.first, v.last);
    if let Some(m) = &v.market {
        println!("  大盤：{} 天，其中波動已實現 {} 天、10 日報酬已實現 {} 天", m.days, m.vol_realized_days, m.tail_realized_days);
        if let Some((model, naive)) = m.vol_rmse {
            println!("    波動 log 誤差：模型 {model:.3}、過去 20 日波動 {naive:.3}");
        }
        if let Some((up, down)) = m.tail_bss {
            println!("    大漲 > +3% 機率 BSS {up:+.3}；大跌 < −5% 機率 BSS {down:+.3}");
        }
    }
    if let Some(s) = &v.stock {
        println!("  個股：{} 筆，其中已實現 {} 筆", s.rows, s.realized_rows);
        if let Some((model, naive)) = s.rank_corr {
            println!("    波動排名相關（每日 Spearman 平均）：模型 {model:+.3}、過去 60 日波動 {naive:+.3}");
            if s.rank_corr_by_year.len() > 1 {
                let years: Vec<String> = s.rank_corr_by_year.iter().map(|(y, a, b)| format!("{y}:{a:+.3}/{b:+.3}")).collect();
                println!("    各年：{}", years.join("  "));
            }
        }
        if let Some(b) = s.extreme_bss {
            println!("    極端漲跌機率 BSS：{b:+.3}");
        }
    }
}

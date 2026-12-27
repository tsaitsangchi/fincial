//! `RiskStorage` 的 SQLite 實作。

use chrono::NaiveDate;
use fincial_core::{RiskModelRow, RiskPrediction, StockPanelRow};
use rusqlite::{OptionalExtension, params, types::ValueRef};

use super::{SqliteStorage, backend, date_str, parse_date};
use crate::{Result, RiskStorage, StorageError};

impl SqliteStorage {
    /// 成績單用到的資料有沒有變：預測記到哪天、最近一個月有幾筆（補跑的看得出來），大盤和個股面板到哪天。
    /// 不數整張表：將近九十萬筆，檔案不在記憶體時要 2 秒
    pub fn evaluation_stamp(&self) -> Vec<String> {
        // 新的資料庫還沒有個股面板：當作空的
        let one = |sql: &str| self.conn.query_row(sql, [], |r| r.get::<_, Option<String>>(0)).ok().flatten().unwrap_or_default();
        vec![
            one("SELECT max(date) FROM risk_predictions"),
            one("SELECT CAST(count(*) AS TEXT) FROM risk_predictions WHERE date >= date((SELECT max(date) FROM risk_predictions), '-31 days')"),
            one("SELECT max(date) FROM daily_bars WHERE stock_id = 'TAIEX'"),
            one("SELECT max(date) FROM stock_panel"),
        ]
    }

    /// 某一天的一個大盤預測：照主鍵直接找。整張表有好幾十萬列，頁面要的一個數字不要用
    /// [`RiskStorage::for_each_risk_prediction`] 掃出來（檔案不在記憶體時要 2 秒）
    pub fn market_prediction(&self, date: NaiveDate, metric: &str, version: &str) -> Result<Option<f64>> {
        self.conn
            .prepare_cached("SELECT value FROM risk_predictions WHERE date = ?1 AND scope = 'market' AND id = 'TAIEX' AND metric = ?2 AND model_version = ?3")
            .and_then(|mut q| q.query_row(params![date_str(date), metric, version], |r| r.get(0)).optional())
            .map_err(backend)
    }
}

impl RiskStorage for SqliteStorage {
    fn risk_models(&self, version: Option<&str>) -> Result<Vec<RiskModelRow>> {
        let version = match version {
            Some(v) => v.to_string(),
            None => {
                let latest: Option<String> = self
                    .conn
                    .query_row(
                        "SELECT model_version FROM risk_models ORDER BY created_at DESC, model_version DESC LIMIT 1",
                        [],
                        |r| r.get(0),
                    )
                    .optional()
                    .map_err(backend)?;
                match latest {
                    Some(v) => v,
                    None => return Ok(Vec::new()),
                }
            }
        };
        let mut stmt = self
            .conn
            .prepare("SELECT model_version, name, trained_through, spec FROM risk_models WHERE model_version = ?1 ORDER BY name")
            .map_err(backend)?;
        let rows = stmt
            .query_map([&version], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?)))
            .map_err(backend)?;
        rows.map(|row| {
            let (model_version, name, trained, spec) = row.map_err(backend)?;
            Ok(RiskModelRow { model_version, name, trained_through: parse_date(&trained)?, spec })
        })
        .collect()
    }

    fn upsert_risk_predictions(&mut self, rows: &[RiskPrediction]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO risk_predictions (date, scope, id, metric, value, model_version)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(backend)?;
            for p in rows {
                stmt.execute(params![date_str(p.date), p.scope, p.id, p.metric, p.value, p.model_version])
                    .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(rows.len())
    }

    fn last_prediction_date(&self, scope: &str, version_prefix: &str) -> Result<Option<NaiveDate>> {
        let d: Option<String> = self
            .conn
            .query_row(
                "SELECT MAX(date) FROM risk_predictions WHERE scope = ?1 AND substr(model_version, 1, length(?2)) = ?2",
                params![scope, version_prefix],
                |r| r.get(0),
            )
            .map_err(backend)?;
        d.map(|s| parse_date(&s)).transpose()
    }

    fn latest_panel_date(&self) -> Result<Option<NaiveDate>> {
        let exists: bool = self
            .conn
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'stock_panel'", [], |r| r.get::<_, i64>(0))
            .map_err(backend)?
            > 0;
        if !exists {
            return Ok(None);
        }
        let d: Option<String> = self.conn.query_row("SELECT MAX(date) FROM stock_panel", [], |r| r.get(0)).map_err(backend)?;
        d.map(|s| parse_date(&s)).transpose()
    }

    fn stock_panel_on(&self, date: NaiveDate) -> Result<(Vec<String>, Vec<StockPanelRow>)> {
        let mut stmt = self.conn.prepare("SELECT * FROM stock_panel WHERE date = ?1 ORDER BY stock_id").map_err(backend)?;
        let names: Vec<String> = stmt.column_names().map(|s| s.to_string()).collect();
        if names.get(..3) != Some(&["date".to_string(), "stock_id".to_string(), "industry".to_string()][..]) {
            return Err(StorageError::Decode(format!("stock_panel 欄位不符預期：{:?}", names.get(..3))));
        }
        let value_names = names[3..].to_vec();
        let n = value_names.len();
        let rows = stmt
            .query_map([date_str(date)], |r| {
                let mut values = Vec::with_capacity(n);
                for i in 0..n {
                    values.push(match r.get_ref(i + 3)? {
                        ValueRef::Real(x) => Some(x),
                        ValueRef::Integer(x) => Some(x as f64),
                        _ => None,
                    });
                }
                Ok((r.get::<_, String>(1)?, r.get::<_, String>(2)?, values))
            })
            .map_err(backend)?;
        let rows = rows
            .map(|row| {
                let (stock_id, industry, values) = row.map_err(backend)?;
                Ok(StockPanelRow { date, stock_id, industry, values })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok((value_names, rows))
    }

    fn replace_risk_models(&mut self, version: &str, rows: &[RiskModelRow]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        tx.execute("DELETE FROM risk_models WHERE model_version = ?1", [version]).map_err(backend)?;
        {
            let mut stmt = tx
                .prepare("INSERT INTO risk_models (model_version, name, trained_through, spec) VALUES (?1, ?2, ?3, ?4)")
                .map_err(backend)?;
            for m in rows {
                if m.model_version != version {
                    return Err(StorageError::Decode(format!("模型 {} 的版本 {} 與 {version} 不符", m.name, m.model_version)));
                }
                stmt.execute(params![version, m.name, date_str(m.trained_through), m.spec]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(rows.len())
    }

    fn risk_prediction_versions(&self) -> Result<Vec<(String, NaiveDate, NaiveDate)>> {
        let mut stmt = self
            .conn
            .prepare("SELECT model_version, MIN(date), MAX(date) FROM risk_predictions GROUP BY model_version ORDER BY model_version")
            .map_err(backend)?;
        let rows = stmt
            .query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?)))
            .map_err(backend)?;
        rows.map(|row| {
            let (v, a, b) = row.map_err(backend)?;
            Ok((v, parse_date(&a)?, parse_date(&b)?))
        })
        .collect()
    }

    fn for_each_risk_prediction(&self, version: &str, scope: &str, f: &mut dyn FnMut(NaiveDate, &str, &str, f64)) -> Result<()> {
        let mut stmt = self
            .conn
            .prepare("SELECT date, id, metric, value FROM risk_predictions WHERE model_version = ?1 AND scope = ?2")
            .map_err(backend)?;
        let mut rows = stmt.query(params![version, scope]).map_err(backend)?;
        while let Some(r) = rows.next().map_err(backend)? {
            let date = parse_date(r.get_ref(0).map_err(backend)?.as_str().map_err(|e| StorageError::Decode(e.to_string()))?)?;
            let id = r.get_ref(1).map_err(backend)?.as_str().map_err(|e| StorageError::Decode(e.to_string()))?;
            let metric = r.get_ref(2).map_err(backend)?.as_str().map_err(|e| StorageError::Decode(e.to_string()))?;
            let value: f64 = r.get(3).map_err(backend)?;
            f(date, id, metric, value);
        }
        Ok(())
    }

    fn stock_panel_columns(&self, columns: &[&str], from: NaiveDate) -> Result<Vec<StockPanelRow>> {
        // 欄位名稱只接受面板中實際存在的欄位（避免把任意字串組進 SQL）
        let existing: Vec<String> = self
            .conn
            .prepare("SELECT name FROM pragma_table_info('stock_panel')")
            .map_err(backend)?
            .query_map([], |r| r.get(0))
            .map_err(backend)?
            .collect::<rusqlite::Result<_>>()
            .map_err(backend)?;
        if existing.is_empty() {
            return Err(StorageError::Decode("沒有個股面板（stock_panel），請先執行 fincial stock-features".into()));
        }
        if let Some(bad) = columns.iter().find(|c| !existing.iter().any(|e| e == *c)) {
            return Err(StorageError::Decode(format!("個股面板沒有欄位 {bad}")));
        }
        let select = columns.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(", ");
        let sql = format!("SELECT date, stock_id, industry{}{select} FROM stock_panel WHERE date >= ?1 ORDER BY date, stock_id", if columns.is_empty() { "" } else { ", " });
        let mut stmt = self.conn.prepare(&sql).map_err(backend)?;
        let n = columns.len();
        let rows = stmt
            .query_map([date_str(from)], |r| {
                let mut values = Vec::with_capacity(n);
                for i in 0..n {
                    values.push(match r.get_ref(i + 3)? {
                        ValueRef::Real(x) => Some(x),
                        ValueRef::Integer(x) => Some(x as f64),
                        _ => None,
                    });
                }
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, values))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (date, stock_id, industry, values) = row.map_err(backend)?;
            Ok(StockPanelRow { date: parse_date(&date)?, stock_id, industry, values })
        })
        .collect()
    }
}

#[cfg(test)]
mod tests {
    use fincial_core::{FeatureSetInfo, RiskModelRow};

    use super::*;
    use crate::StockStorage;

    fn d(s: &str) -> NaiveDate {
        fincial_core::parse_date(s).unwrap()
    }

    #[test]
    fn models_predictions_and_panel_reads() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        assert!(s.risk_models(None).unwrap().is_empty());
        s.conn
            .execute_batch(
                "INSERT INTO risk_models (model_version, name, trained_through, spec, created_at) VALUES
                 ('v1', 'a', '2026-10-30', '{}', '2026-11-01 00:00:00'),
                 ('v2', 'a', '2026-11-26', '{\"x\":1}', '2026-11-27 00:00:00'),
                 ('v2', 'b', '2026-11-26', '{}', '2026-11-27 00:00:00');",
            )
            .unwrap();
        let latest = s.risk_models(None).unwrap();
        assert_eq!(latest.iter().map(|m| m.name.as_str()).collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(latest[0].spec, "{\"x\":1}");
        assert_eq!(s.risk_models(Some("v1")).unwrap()[0].trained_through, d("2026-10-30"));

        let p = RiskPrediction { date: d("2026-11-26"), scope: "stock".into(), id: "2330".into(), metric: "pred_vol_20".into(), value: 0.32, model_version: "v2".into() };
        s.upsert_risk_predictions(&[p.clone(), p]).unwrap();
        let n: i64 = s.conn.query_row("SELECT COUNT(*) FROM risk_predictions", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 1);
        assert_eq!(s.risk_prediction_versions().unwrap(), vec![("v2".to_string(), d("2026-11-26"), d("2026-11-26"))]);
        let mut seen = Vec::new();
        s.for_each_risk_prediction("v2", "stock", &mut |date, id, metric, value| seen.push((date, id.to_string(), metric.to_string(), value))).unwrap();
        assert_eq!(seen, vec![(d("2026-11-26"), "2330".to_string(), "pred_vol_20".to_string(), 0.32)]);
        s.for_each_risk_prediction("v2", "market", &mut |_, _, _, _| panic!("沒有大盤資料")).unwrap();
        let m = |date: &str, metric: &str, version: &str, value: f64| RiskPrediction { date: d(date), scope: "market".into(), id: "TAIEX".into(), metric: metric.into(), value, model_version: version.into() };
        s.upsert_risk_predictions(&[m("2026-11-26", "vol", "v2", 0.2), m("2026-11-26", "vol", "v3", 0.3), m("2026-11-26", "up", "v3", 0.5), m("2026-11-27", "vol", "v3", 0.4)]).unwrap();
        let one = |date: &str, metric: &str, version: &str| s.market_prediction(d(date), metric, version).unwrap();
        assert_eq!((one("2026-11-26", "vol", "v3"), one("2026-11-27", "vol", "v3"), one("2026-11-27", "vol", "v2")), (Some(0.3), Some(0.4), None));

        assert_eq!(s.latest_panel_date().unwrap(), None);
        let info = FeatureSetInfo { name: "stock".into(), version: 1, columns: vec!["vol_20".into(), "shortable".into()], computed_at: None };
        let row = |date: &str, id: &str| StockPanelRow { date: d(date), stock_id: id.into(), industry: "半導體業".into(), values: vec![Some(0.3), None] };
        s.replace_stock_panel(&info, &[row("2026-11-25", "2330"), row("2026-11-26", "2330"), row("2026-11-26", "2317")]).unwrap();
        assert_eq!(s.latest_panel_date().unwrap(), Some(d("2026-11-26")));
        let (cols, rows) = s.stock_panel_on(d("2026-11-26")).unwrap();
        assert_eq!(cols, vec!["vol_20", "shortable"]);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].stock_id, "2317");
        assert_eq!(rows[1].values, vec![Some(0.3), None]);

        let all = s.stock_panel_columns(&["shortable", "vol_20"], d("2026-11-26")).unwrap();
        assert_eq!(all.len(), 2);
        assert_eq!((all[0].stock_id.as_str(), all[0].values.clone()), ("2317", vec![None, Some(0.3)]));
        assert!(s.stock_panel_columns(&["vol_20; DROP TABLE x"], d("2026-11-26")).is_err());

        let m = |name: &str| RiskModelRow { model_version: "v3".into(), name: name.into(), trained_through: d("2026-11-27"), spec: "{}".into() };
        s.replace_risk_models("v3", &[m("a"), m("b")]).unwrap();
        s.replace_risk_models("v3", &[m("a")]).unwrap();
        let v3 = s.risk_models(Some("v3")).unwrap();
        assert_eq!(v3.len(), 1, "同版本重寫時先刪除舊的");
        assert!(s.replace_risk_models("v4", &[m("a")]).is_err(), "版本不符");
    }
}

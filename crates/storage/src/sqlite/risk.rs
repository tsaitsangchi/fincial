//! `RiskStorage` 的 SQLite 實作。

use chrono::NaiveDate;
use fincial_core::{RiskModelRow, RiskPrediction, StockPanelRow};
use rusqlite::{OptionalExtension, params, types::ValueRef};

use super::{SqliteStorage, backend, date_str, parse_date};
use crate::{Result, RiskStorage, StorageError};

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
}

#[cfg(test)]
mod tests {
    use fincial_core::FeatureSetInfo;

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
    }
}

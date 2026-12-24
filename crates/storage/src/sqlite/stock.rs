//! `StockStorage` 的 SQLite 實作。

use chrono::NaiveDate;
use fincial_core::{
    CorporateAction, FeatureSetInfo, CorporateActionKind, MonthlyRevenue, StockInstitutional, StockMargin,
    StockPanelRow, StockSeriesPoint, StockShareholding, StockValuation, UniverseMember, decimal,
};
use rusqlite::{Params, Row, params};

use super::{SqliteStorage, backend, date_str, parse_date, to_decimal};
use crate::{Result, Storage, StockStorage, StorageError};

impl SqliteStorage {
    /// 在同一個交易內，對每個項目執行同一條 SQL。
    fn upsert_each<T>(&mut self, sql: &str, items: &[T], bind: impl Fn(&mut rusqlite::CachedStatement<'_>, &T) -> rusqlite::Result<usize>) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx.prepare_cached(sql).map_err(backend)?;
            for item in items {
                bind(&mut stmt, item).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn query_all<T, R>(
        &self,
        sql: &str,
        params: impl Params,
        read: impl Fn(&Row<'_>) -> rusqlite::Result<R>,
        convert: impl Fn(R) -> Result<T>,
    ) -> Result<Vec<T>> {
        let mut stmt = self.conn.prepare_cached(sql).map_err(backend)?;
        let rows = stmt.query_map(params, read).map_err(backend)?;
        rows.map(|r| convert(r.map_err(backend)?)).collect()
    }
}

/// 日期範圍條件：`?2`、`?3` 為可選的起訖日。
/// 起日寫成 `date >= COALESCE(?2, '')`（日期都不是空值，`''` 比任何日期小，結果和「?2 是空值就不限」相同），
/// 資料庫才能直接跳到起日；寫成 `?2 IS NULL OR …` 會從頭掃。
const RANGE: &str = "stock_id = ?1 AND date >= COALESCE(?2, '') AND (?3 IS NULL OR date <= ?3)";

/// 名單的範圍（`fincial_features::universe::list_range`）。衍生資料，每晚整組重寫；不算在資料庫的版本裡，以前的程式不受影響
const LIST_RANGE: &str = "
CREATE TABLE IF NOT EXISTS list_range (
    rebalance_date TEXT    NOT NULL,
    stock_id       TEXT    NOT NULL,
    liquidity_rank INTEGER NOT NULL,  -- 全市場的成交金額名次
    avg_turnover   REAL    NOT NULL,
    complete       INTEGER NOT NULL,  -- 1 = 調整日當時資料齊全，排得進名單
    PRIMARY KEY (rebalance_date, stock_id)
) STRICT, WITHOUT ROWID;
";

impl SqliteStorage {
    /// 整組取代名單的範圍。
    pub fn replace_list_range(&mut self, members: &[UniverseMember]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        tx.execute_batch(LIST_RANGE).map_err(backend)?;
        tx.execute("DELETE FROM list_range", []).map_err(backend)?;
        {
            let mut st = tx
                .prepare_cached("INSERT INTO list_range (rebalance_date, stock_id, liquidity_rank, avg_turnover, complete) VALUES (?1, ?2, ?3, ?4, ?5)")
                .map_err(backend)?;
            for m in members {
                st.execute(params![date_str(m.rebalance_date), m.stock_id, m.liquidity_rank, m.avg_turnover, m.complete]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(members.len())
    }

    /// 名單的範圍，依調整日、名次排序；還沒算過是空的。
    pub fn list_range(&self) -> Result<Vec<UniverseMember>> {
        let have: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'list_range'", [], |r| r.get(0))
            .map_err(backend)?;
        if have == 0 {
            return Ok(Vec::new());
        }
        self.query_all(
            "SELECT rebalance_date, stock_id, liquidity_rank, avg_turnover, complete FROM list_range ORDER BY rebalance_date, liquidity_rank",
            [],
            |r| Ok((r.get::<_, String>(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            |(date, stock_id, liquidity_rank, avg_turnover, complete)| {
                Ok(UniverseMember { rebalance_date: parse_date(&date)?, stock_id, liquidity_rank, avg_turnover, complete, rank: None })
            },
        )
    }
}

impl StockStorage for SqliteStorage {
    fn upsert_corporate_actions(&mut self, items: &[CorporateAction]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO corporate_actions
             (stock_id, date, kind, before_price, reference_price, note) VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            items,
            |s, a| {
                s.execute(params![
                    a.stock_id,
                    date_str(a.date),
                    a.kind.as_str(),
                    decimal::to_f64(a.before_price),
                    decimal::to_f64(a.reference_price),
                    a.note
                ])
            },
        )
    }

    fn corporate_actions(&self, stock_id: &str) -> Result<Vec<CorporateAction>> {
        self.query_all(
            "SELECT stock_id, date, kind, before_price, reference_price, note
             FROM corporate_actions WHERE stock_id = ?1 ORDER BY date, kind",
            [stock_id],
            |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, String>(5)?,
                ))
            },
            |(stock_id, date, kind, before, reference, note)| {
                Ok(CorporateAction {
                    stock_id,
                    date: parse_date(&date)?,
                    kind: CorporateActionKind::parse(&kind)
                        .ok_or_else(|| StorageError::Decode(format!("未知的公司行動種類 {kind}")))?,
                    before_price: to_decimal(before, "before_price")?,
                    reference_price: to_decimal(reference, "reference_price")?,
                    note,
                })
            },
        )
    }

    fn upsert_stock_institutional(&mut self, items: &[StockInstitutional]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO stock_institutional (stock_id, date, investor, buy, sell)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            items,
            |s, x| s.execute(params![x.stock_id, date_str(x.date), x.investor, x.buy, x.sell]),
        )
    }

    fn stock_institutional(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockInstitutional>> {
        self.query_all(
            &format!(
                "SELECT stock_id, date, investor, buy, sell FROM stock_institutional
                 WHERE {RANGE} ORDER BY date, investor"
            ),
            params![stock_id, from.map(date_str), to.map(date_str)],
            |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
            },
            |(stock_id, date, investor, buy, sell)| {
                Ok(StockInstitutional { stock_id, date: parse_date(&date)?, investor, buy, sell })
            },
        )
    }

    fn upsert_stock_margin(&mut self, items: &[StockMargin]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO stock_margin
             (stock_id, date, margin_buy, margin_sell, margin_cash_repay, margin_balance, margin_limit,
              short_buy, short_sell, short_cash_repay, short_balance, short_limit, offset_qty)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)",
            items,
            |s, m| {
                s.execute(params![
                    m.stock_id,
                    date_str(m.date),
                    m.margin_buy,
                    m.margin_sell,
                    m.margin_cash_repay,
                    m.margin_balance,
                    m.margin_limit,
                    m.short_buy,
                    m.short_sell,
                    m.short_cash_repay,
                    m.short_balance,
                    m.short_limit,
                    m.offset
                ])
            },
        )
    }

    fn stock_margin(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockMargin>> {
        self.query_all(
            &format!(
                "SELECT stock_id, date, margin_buy, margin_sell, margin_cash_repay, margin_balance,
                        margin_limit, short_buy, short_sell, short_cash_repay, short_balance,
                        short_limit, offset_qty
                 FROM stock_margin WHERE {RANGE} ORDER BY date"
            ),
            params![stock_id, from.map(date_str), to.map(date_str)],
            |r| {
                let date: String = r.get(1)?;
                Ok((
                    date,
                    StockMargin {
                        stock_id: r.get(0)?,
                        date: NaiveDate::MIN,
                        margin_buy: r.get(2)?,
                        margin_sell: r.get(3)?,
                        margin_cash_repay: r.get(4)?,
                        margin_balance: r.get(5)?,
                        margin_limit: r.get(6)?,
                        short_buy: r.get(7)?,
                        short_sell: r.get(8)?,
                        short_cash_repay: r.get(9)?,
                        short_balance: r.get(10)?,
                        short_limit: r.get(11)?,
                        offset: r.get(12)?,
                    },
                ))
            },
            |(date, m)| Ok(StockMargin { date: parse_date(&date)?, ..m }),
        )
    }

    fn upsert_stock_valuation(&mut self, items: &[StockValuation]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO stock_valuation (stock_id, date, per, pbr, dividend_yield)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            items,
            |s, v| s.execute(params![v.stock_id, date_str(v.date), v.per, v.pbr, v.dividend_yield]),
        )
    }

    fn stock_valuation(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockValuation>> {
        self.query_all(
            &format!(
                "SELECT stock_id, date, per, pbr, dividend_yield FROM stock_valuation
                 WHERE {RANGE} ORDER BY date"
            ),
            params![stock_id, from.map(date_str), to.map(date_str)],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
            |(stock_id, date, per, pbr, dividend_yield)| {
                Ok(StockValuation { stock_id, date: parse_date(&date)?, per, pbr, dividend_yield })
            },
        )
    }

    fn upsert_monthly_revenue(&mut self, items: &[MonthlyRevenue]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO monthly_revenue (stock_id, year, month, revenue, published)
             VALUES (?1, ?2, ?3, ?4, ?5)",
            items,
            |s, m| s.execute(params![m.stock_id, m.year, m.month, m.revenue, date_str(m.published)]),
        )
    }

    fn monthly_revenue(&self, stock_id: &str) -> Result<Vec<MonthlyRevenue>> {
        self.query_all(
            "SELECT stock_id, year, month, revenue, published FROM monthly_revenue
             WHERE stock_id = ?1 ORDER BY year, month",
            [stock_id],
            |r| Ok((r.get::<_, String>(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get::<_, String>(4)?)),
            |(stock_id, year, month, revenue, published)| {
                Ok(MonthlyRevenue { stock_id, year, month, revenue, published: parse_date(&published)? })
            },
        )
    }

    fn replace_universe(&mut self, members: &[UniverseMember]) -> Result<usize> {
        // 刪除與寫入在同一個交易內，中途失敗不會留下空的選股範圍
        let tx = self.conn.transaction().map_err(backend)?;
        tx.execute("DELETE FROM universe", []).map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT INTO universe
                     (rebalance_date, stock_id, liquidity_rank, avg_turnover, complete, rank)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(backend)?;
            for m in members {
                stmt.execute(params![
                    date_str(m.rebalance_date),
                    m.stock_id,
                    m.liquidity_rank,
                    m.avg_turnover,
                    m.complete,
                    m.rank
                ])
                .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(members.len())
    }

    fn universe(&self) -> Result<Vec<UniverseMember>> {
        self.query_all(
            "SELECT rebalance_date, stock_id, liquidity_rank, avg_turnover, complete, rank
             FROM universe ORDER BY rebalance_date, liquidity_rank",
            [],
            |r| Ok((r.get::<_, String>(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            |(date, stock_id, liquidity_rank, avg_turnover, complete, rank)| {
                Ok(UniverseMember { rebalance_date: parse_date(&date)?, stock_id, liquidity_rank, avg_turnover, complete, rank })
            },
        )
    }

    fn upsert_stock_shareholding(&mut self, items: &[StockShareholding]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO stock_shareholding
             (stock_id, date, foreign_shares, foreign_ratio, shares_issued, foreign_limit_ratio)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            items,
            |s, x| {
                s.execute(params![x.stock_id, date_str(x.date), x.foreign_shares, x.foreign_ratio, x.shares_issued, x.foreign_limit_ratio])
            },
        )
    }

    fn stock_shareholding(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<StockShareholding>> {
        self.query_all(
            &format!(
                "SELECT stock_id, date, foreign_shares, foreign_ratio, shares_issued, foreign_limit_ratio
                 FROM stock_shareholding WHERE {RANGE} ORDER BY date"
            ),
            params![stock_id, from.map(date_str), to.map(date_str)],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get(2)?, r.get(3)?, r.get(4)?, r.get(5)?)),
            |(stock_id, date, foreign_shares, foreign_ratio, shares_issued, foreign_limit_ratio)| {
                Ok(StockShareholding { stock_id, date: parse_date(&date)?, foreign_shares, foreign_ratio, shares_issued, foreign_limit_ratio })
            },
        )
    }

    fn upsert_stock_series(&mut self, items: &[StockSeriesPoint]) -> Result<usize> {
        self.upsert_each(
            "INSERT OR REPLACE INTO stock_series (stock_id, series, date, available, value) VALUES (?1, ?2, ?3, ?4, ?5)",
            items,
            |s, x| s.execute(params![x.stock_id, x.series, date_str(x.date), date_str(x.available), x.value]),
        )
    }

    fn stock_series(&self, stock_id: &str, prefix: &str) -> Result<Vec<StockSeriesPoint>> {
        self.query_all(
            "SELECT stock_id, series, date, available, value FROM stock_series
             WHERE stock_id = ?1 AND substr(series, 1, length(?2)) = ?2 ORDER BY series, date",
            params![stock_id, prefix],
            |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?, r.get::<_, String>(3)?, r.get(4)?)),
            |(stock_id, series, date, available, value)| {
                Ok(StockSeriesPoint { stock_id, series, date: parse_date(&date)?, available: parse_date(&available)?, value })
            },
        )
    }

    fn replace_stock_panel(&mut self, info: &FeatureSetInfo, rows: &[StockPanelRow]) -> Result<usize> {
        let valid = |c: &str| !c.is_empty() && c.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_');
        if let Some(bad) = info.columns.iter().find(|c| !valid(c)) {
            return Err(StorageError::Decode(format!("面板欄位名稱不合法：{bad}")));
        }
        if let Some(r) = rows.iter().find(|r| r.values.len() != info.columns.len()) {
            return Err(StorageError::Decode(format!(
                "{} {} 有 {} 個值，欄位有 {} 個",
                r.stock_id, r.date, r.values.len(), info.columns.len()
            )));
        }
        let cols: Vec<String> = info.columns.iter().map(|c| format!("{c} REAL")).collect();
        let create = format!(
            "CREATE TABLE stock_panel (date TEXT NOT NULL, stock_id TEXT NOT NULL, industry TEXT NOT NULL, {},
             PRIMARY KEY (date, stock_id)) STRICT, WITHOUT ROWID",
            cols.join(", ")
        );
        let placeholders: Vec<String> = (1..=info.columns.len() + 3).map(|i| format!("?{i}")).collect();
        let insert = format!("INSERT INTO stock_panel VALUES ({})", placeholders.join(", "));

        let tx = self.conn.transaction().map_err(backend)?;
        tx.execute_batch("DROP TABLE IF EXISTS stock_panel").map_err(backend)?;
        tx.execute_batch(&create).map_err(backend)?;
        {
            let mut stmt = tx.prepare(&insert).map_err(backend)?;
            for r in rows {
                let mut values: Vec<rusqlite::types::Value> = Vec::with_capacity(r.values.len() + 3);
                values.push(date_str(r.date).into());
                values.push(r.stock_id.clone().into());
                values.push(r.industry.clone().into());
                values.extend(r.values.iter().map(|v| match v {
                    Some(x) if x.is_finite() => rusqlite::types::Value::Real(*x),
                    _ => rusqlite::types::Value::Null,
                }));
                stmt.execute(rusqlite::params_from_iter(values)).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        // 特徵組定義（欄位順序）另外記錄，讀取端據此區分特徵與標籤
        self.replace_feature_set(info, &[])?;
        Ok(rows.len())
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use rust_decimal::Decimal;

    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::from_str(s).unwrap()
    }

    #[test]
    fn corporate_actions_roundtrip() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let a = CorporateAction {
            stock_id: "0050".into(),
            date: d("2025-06-18"),
            kind: CorporateActionKind::Split,
            before_price: Decimal::from_str("188.65").unwrap(),
            reference_price: Decimal::from_str("47.16").unwrap(),
            note: "分割".into(),
        };
        s.upsert_corporate_actions(std::slice::from_ref(&a)).unwrap();
        s.upsert_corporate_actions(std::slice::from_ref(&a)).unwrap();
        assert_eq!(s.corporate_actions("0050").unwrap(), vec![a]);
    }

    #[test]
    fn institutional_margin_valuation_ranges() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let inst = |date: &str, who: &str| StockInstitutional {
            stock_id: "2330".into(),
            date: d(date),
            investor: who.into(),
            buy: 25_236_046,
            sell: 52_207_697,
        };
        s.upsert_stock_institutional(&[inst("2026-11-25", "Foreign_Investor"), inst("2026-11-25", "Investment_Trust"), inst("2026-11-24", "Foreign_Investor")]).unwrap();
        assert_eq!(s.stock_institutional("2330", Some(d("2026-11-25")), None).unwrap().len(), 2);
        assert_eq!(s.stock_institutional("2330", None, None).unwrap()[0].date, d("2026-11-24"));

        let m = StockMargin { stock_id: "2330".into(), date: d("2026-11-25"), margin_balance: 29_305, short_limit: 6_483_092, offset: 3, ..Default::default() };
        s.upsert_stock_margin(std::slice::from_ref(&m)).unwrap();
        assert_eq!(s.stock_margin("2330", None, None).unwrap(), vec![m]);

        let v = StockValuation { stock_id: "2330".into(), date: d("2026-11-25"), per: 21.88, pbr: 7.97, dividend_yield: 1.02 };
        s.upsert_stock_valuation(std::slice::from_ref(&v)).unwrap();
        assert_eq!(s.stock_valuation("2330", None, Some(d("2026-11-25"))).unwrap(), vec![v]);
    }

    #[test]
    fn revenue_and_universe() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let r = |y, m, pub_: &str| MonthlyRevenue { stock_id: "2330".into(), year: y, month: m, revenue: 514_805_337_000, published: d(pub_) };
        s.upsert_monthly_revenue(&[r(2026, 9, "2026-10-08"), r(2026, 8, "2026-09-10")]).unwrap();
        let got = s.monthly_revenue("2330").unwrap();
        assert_eq!((got[0].month, got[1].month), (8, 9));

        let u = |date: &str, id: &str, lr: u32, rank: Option<u32>| UniverseMember {
            rebalance_date: d(date),
            stock_id: id.into(),
            liquidity_rank: lr,
            avg_turnover: 1e9,
            complete: rank.is_some(),
            rank,
        };
        s.replace_universe(&[u("2026-10-30", "2330", 1, Some(1)), u("2026-10-30", "2317", 2, None)]).unwrap();
        assert_eq!(s.universe().unwrap()[1], u("2026-10-30", "2317", 2, None));
        s.replace_universe(&[u("2026-11-26", "2317", 1, Some(1))]).unwrap();
        assert_eq!(s.universe().unwrap(), vec![u("2026-11-26", "2317", 1, Some(1))]);

        // 名單的範圍另外存，整組取代；還沒算過是空的
        assert!(s.list_range().unwrap().is_empty());
        s.replace_list_range(&[u("2026-10-30", "2330", 1, None), u("2026-11-30", "1101", 288, None)]).unwrap();
        assert_eq!(s.list_range().unwrap()[1], u("2026-11-30", "1101", 288, None));
        s.replace_list_range(&[u("2026-11-30", "2330", 1, None)]).unwrap();
        assert_eq!(s.list_range().unwrap(), vec![u("2026-11-30", "2330", 1, None)]);
        assert_eq!(s.universe().unwrap().len(), 1, "候選池不受影響");
    }

    #[test]
    fn stock_panel_is_rebuilt_with_new_columns() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let info = |cols: &[&str]| FeatureSetInfo { name: "stock".into(), version: 1, columns: cols.iter().map(|c| c.to_string()).collect(), computed_at: None };
        let row = |id: &str, v: Vec<Option<f64>>| StockPanelRow { date: d("2026-11-25"), stock_id: id.into(), industry: "半導體業".into(), values: v };
        s.replace_stock_panel(&info(&["ret_5", "fwd_ret_10"]), &[row("2330", vec![Some(0.01), None])]).unwrap();
        s.replace_stock_panel(&info(&["ret_20"]), &[row("2330", vec![Some(0.02)]), row("2317", vec![Some(f64::NAN)])]).unwrap();
        let n: i64 = s.conn.query_row("SELECT COUNT(*) FROM stock_panel WHERE ret_20 IS NULL", [], |r| r.get(0)).unwrap();
        assert_eq!(n, 1, "NaN 存成 NULL");
        assert!(s.conn.prepare("SELECT ret_5 FROM stock_panel").is_err(), "舊欄位已移除");
        assert_eq!(s.feature_set_info("stock").unwrap().unwrap().columns, vec!["ret_20".to_string()]);
        assert!(s.replace_stock_panel(&info(&["Bad-Name"]), &[]).is_err());
        assert!(s.replace_stock_panel(&info(&["a"]), &[row("2330", vec![])]).is_err());
    }

    #[test]
    fn shareholding_roundtrip() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let x = StockShareholding { stock_id: "2330".into(), date: d("2026-11-26"), foreign_shares: 18_000_000_000, foreign_ratio: 69.5, shares_issued: 25_930_000_000, foreign_limit_ratio: 100.0 };
        s.upsert_stock_shareholding(std::slice::from_ref(&x)).unwrap();
        s.upsert_stock_shareholding(std::slice::from_ref(&x)).unwrap();
        assert_eq!(s.stock_shareholding("2330", None, None).unwrap(), vec![x]);
        assert!(s.stock_shareholding("2330", Some(d("2026-11-27")), None).unwrap().is_empty());
    }

    #[test]
    fn stock_series_prefix_query() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let p = |series: &str, date: &str, avail: &str, v: f64| StockSeriesPoint { stock_id: "2330".into(), series: series.into(), date: d(date), available: d(avail), value: v };
        s.upsert_stock_series(&[p("fs:EPS", "2026-06-30", "2026-08-14", 15.0), p("fs:EPS", "2026-03-31", "2026-05-15", 13.9), p("sbl:balance", "2026-11-26", "2026-11-26", 1e6)]).unwrap();
        let fs = s.stock_series("2330", "fs:").unwrap();
        assert_eq!(fs.len(), 2);
        assert_eq!((fs[0].date, fs[0].available), (d("2026-03-31"), d("2026-05-15")));
        assert_eq!(s.stock_series("2330", "sbl:").unwrap().len(), 1);
        assert!(s.stock_series("2317", "fs:").unwrap().is_empty());
    }
}

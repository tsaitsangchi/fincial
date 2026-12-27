use std::path::Path;

use chrono::NaiveDate;
use fincial_core::{
    DailyBar, Delisting, DividendEvent, DividendKind, FeatureSetInfo, FeatureValue, Market,
    Security, SeriesInfo, SeriesPoint,
    decimal,
};
use rusqlite::{Connection, OptionalExtension, Row, params};
use rust_decimal::Decimal;

use crate::{Result, Storage, StorageError, StorageStats};

mod risk;
mod stock;

/// 依序套用的 schema 版本，以 `PRAGMA user_version` 記錄目前版本。
/// 只能在尾端新增，不要修改已發布的項目。
const MIGRATIONS: &[&str] = &[
    // v1：證券基本資料、日 K、除權息、同步紀錄
    r#"
    CREATE TABLE securities (
        stock_id  TEXT PRIMARY KEY,
        name      TEXT NOT NULL,
        market    TEXT NOT NULL,          -- twse / tpex / emerging
        info_date TEXT                    -- YYYY-MM-DD；類股指數等可能沒有
    ) STRICT;

    CREATE TABLE security_industries (
        stock_id TEXT NOT NULL REFERENCES securities(stock_id) ON DELETE CASCADE,
        industry TEXT NOT NULL,
        PRIMARY KEY (stock_id, industry)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE delistings (
        stock_id TEXT NOT NULL,
        date     TEXT NOT NULL,
        name     TEXT NOT NULL,
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;

    -- 原始（未還原）價格；同一檔依日期聚集儲存，範圍查詢最快
    CREATE TABLE daily_bars (
        stock_id TEXT    NOT NULL,
        date     TEXT    NOT NULL,
        open     REAL    NOT NULL,
        high     REAL    NOT NULL,
        low      REAL    NOT NULL,
        close    REAL    NOT NULL,
        volume   INTEGER NOT NULL,        -- 成交股數
        turnover INTEGER NOT NULL,        -- 成交金額（元）
        trades   INTEGER NOT NULL,        -- 成交筆數
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;

    CREATE INDEX daily_bars_by_date ON daily_bars(date);

    CREATE TABLE dividend_events (
        stock_id        TEXT NOT NULL,
        date            TEXT NOT NULL,    -- 除權息交易日
        before_price    REAL NOT NULL,
        reference_price REAL NOT NULL,
        amount          REAL NOT NULL,    -- 權值 + 息值（元／股）
        kind            TEXT NOT NULL,    -- 息 / 權 / 權息
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE sync_log (
        dataset    TEXT NOT NULL,
        key        TEXT NOT NULL,
        last_date  TEXT NOT NULL,         -- 已同步到的最後資料日期
        updated_at TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (dataset, key)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v2：大盤層級的數值時間序列（法人、融資融券、期貨籌碼、美股、匯率、報酬指數）
    r#"
    CREATE TABLE market_series (
        series_id TEXT NOT NULL,          -- 來源:實體:欄位，例如 inst:Foreign_Investor:buy
        date      TEXT NOT NULL,
        value     REAL NOT NULL,
        PRIMARY KEY (series_id, date)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v3：計算好的特徵與標籤（長格式：增減特徵不需要改 schema）
    r#"
    CREATE TABLE feature_sets (
        name        TEXT PRIMARY KEY,     -- 例如 market
        version     INTEGER NOT NULL,     -- 特徵公式版本，公式改變時遞增
        columns     TEXT NOT NULL,        -- 特徵名稱，依原始順序以逗號分隔
        computed_at TEXT NOT NULL DEFAULT (datetime('now'))
    ) STRICT;

    CREATE TABLE feature_values (
        feature_set TEXT NOT NULL REFERENCES feature_sets(name) ON DELETE CASCADE,
        date        TEXT NOT NULL,
        name        TEXT NOT NULL,
        value       REAL NOT NULL,        -- 缺值不存
        PRIMARY KEY (feature_set, date, name)
    ) STRICT, WITHOUT ROWID;

    -- 未來 horizon 個交易日的報酬；最後 horizon 天因為未來未知而沒有資料
    CREATE TABLE labels (
        label_set  TEXT    NOT NULL,
        horizon    INTEGER NOT NULL,
        date       TEXT    NOT NULL,
        fwd_return REAL    NOT NULL,
        PRIMARY KEY (label_set, horizon, date)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v4：個股資料（公司行動、法人、融資融券、估值、月營收）與流動性選股範圍
    r#"
    CREATE TABLE corporate_actions (
        stock_id        TEXT NOT NULL,
        date            TEXT NOT NULL,    -- 恢復交易日
        kind            TEXT NOT NULL,    -- split / capital_reduction
        before_price    REAL NOT NULL,
        reference_price REAL NOT NULL,
        note            TEXT NOT NULL,
        PRIMARY KEY (stock_id, date, kind)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE stock_institutional (
        stock_id TEXT    NOT NULL,
        date     TEXT    NOT NULL,
        investor TEXT    NOT NULL,        -- Foreign_Investor、Investment_Trust…
        buy      INTEGER NOT NULL,        -- 股
        sell     INTEGER NOT NULL,
        PRIMARY KEY (stock_id, date, investor)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE stock_margin (
        stock_id          TEXT    NOT NULL,
        date              TEXT    NOT NULL,
        margin_buy        INTEGER NOT NULL,   -- 張
        margin_sell       INTEGER NOT NULL,
        margin_cash_repay INTEGER NOT NULL,
        margin_balance    INTEGER NOT NULL,
        margin_limit      INTEGER NOT NULL,
        short_buy         INTEGER NOT NULL,
        short_sell        INTEGER NOT NULL,
        short_cash_repay  INTEGER NOT NULL,
        short_balance     INTEGER NOT NULL,
        short_limit       INTEGER NOT NULL,   -- 0 = 當天不能融券
        offset_qty        INTEGER NOT NULL,   -- 資券相抵
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE stock_valuation (
        stock_id       TEXT NOT NULL,
        date           TEXT NOT NULL,
        per            REAL NOT NULL,     -- 0 代表虧損或無意義
        pbr            REAL NOT NULL,
        dividend_yield REAL NOT NULL,     -- %
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;

    CREATE TABLE monthly_revenue (
        stock_id  TEXT    NOT NULL,
        year      INTEGER NOT NULL,
        month     INTEGER NOT NULL,
        revenue   INTEGER NOT NULL,       -- 元
        published TEXT    NOT NULL,       -- 可以開始使用的日期
        PRIMARY KEY (stock_id, year, month)
    ) STRICT, WITHOUT ROWID;

    -- 每月最後一個交易日依平均成交金額排名，適用到下個月（衍生資料，可重算）
    CREATE TABLE universe (
        rebalance_date TEXT    NOT NULL,
        stock_id       TEXT    NOT NULL,
        rank           INTEGER NOT NULL,
        avg_turnover   REAL    NOT NULL,
        PRIMARY KEY (rebalance_date, stock_id)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v5：選股範圍分成候選池與最終名次（衍生資料，直接重建）
    r#"
    DROP TABLE universe;
    CREATE TABLE universe (
        rebalance_date TEXT    NOT NULL,
        stock_id       TEXT    NOT NULL,
        liquidity_rank INTEGER NOT NULL,  -- 候選池中的流動性名次
        avg_turnover   REAL    NOT NULL,
        complete       INTEGER NOT NULL,  -- 1 = 調整日當時資料齊全
        rank           INTEGER,           -- 最終名次；NULL = 未入選
        PRIMARY KEY (rebalance_date, stock_id)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v6：每日風險預測（紙上交易紀錄：之後對照實際結果評估）
    r#"
    CREATE TABLE risk_predictions (
        date          TEXT NOT NULL,      -- 依據的資料日期（t 收盤）
        scope         TEXT NOT NULL,      -- market / stock
        id            TEXT NOT NULL,      -- TAIEX 或股票代號
        metric        TEXT NOT NULL,      -- pred_vol_20、p_extreme_20、p_down_10…
        value         REAL NOT NULL,
        model_version TEXT NOT NULL,
        created_at    TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (date, scope, id, metric, model_version)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v7：風險模型係數（Python 訓練後寫入，Rust 讀取做每日推論）
    r#"
    CREATE TABLE risk_models (
        model_version   TEXT NOT NULL,
        name            TEXT NOT NULL,    -- market_vol、market_p_up、stock_vol…
        trained_through TEXT NOT NULL,    -- 訓練資料的最後日期
        spec            TEXT NOT NULL,    -- JSON：截距、各特徵的轉換與係數
        created_at      TEXT NOT NULL DEFAULT (datetime('now')),
        PRIMARY KEY (model_version, name)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v8：個股外資持股
    r#"
    CREATE TABLE stock_shareholding (
        stock_id            TEXT    NOT NULL,
        date                TEXT    NOT NULL,
        foreign_shares      INTEGER NOT NULL,
        foreign_ratio       REAL    NOT NULL,   -- %
        shares_issued       INTEGER NOT NULL,
        foreign_limit_ratio REAL    NOT NULL,   -- %
        PRIMARY KEY (stock_id, date)
    ) STRICT, WITHOUT ROWID;
    "#,
    // v9：個股一般數值序列（財報、借券、當沖、股利政策…）
    r#"
    CREATE TABLE stock_series (
        stock_id  TEXT NOT NULL,
        series    TEXT NOT NULL,          -- 來源:欄位，例如 fs:EPS
        date      TEXT NOT NULL,          -- 資料所屬日期（季報為季末）
        available TEXT NOT NULL,          -- 可以開始使用的日期
        value     REAL NOT NULL,
        PRIMARY KEY (stock_id, series, date)
    ) STRICT, WITHOUT ROWID;
    "#,
];

pub struct SqliteStorage {
    conn: Connection,
}

/// 一個資料表的概況（[`SqliteStorage::table_overview`]）。
#[derive(Debug, Clone, PartialEq)]
pub struct TableOverview {
    pub name: String,
    pub rows: i64,
    /// 資料日期的範圍（`date` 或 `rebalance_date` 欄位；沒有時為 None）
    pub first: Option<String>,
    pub last: Option<String>,
    /// 不同股票的檔數（有 `stock_id` 欄位時）
    pub stocks: Option<i64>,
}

/// 預測對帳一種預測的概況（[`SqliteStorage::prediction_overview`]）。
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionKind {
    pub kind: String,
    /// 交易日數
    pub horizon: i64,
    pub total: i64,
    /// 已到期（有結果）的筆數
    pub resolved: i64,
    /// 已到期那些的平均機率（頁面上的數字）與實際發生的比例
    pub resolved_p: Option<f64>,
    pub resolved_hit: Option<f64>,
    /// 平常的比例（平均）
    pub base: Option<f64>,
    pub first: String,
    pub last: String,
}

/// 預測對帳的一筆預測（`prediction_log`；表格和 `ml/prediction_ledger.py` 共用）。
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionRow {
    /// 預測日（資料日期）
    pub date: NaiveDate,
    pub kind: String,
    /// 大盤為 TAIEX，個股為代號
    pub id: String,
    /// 交易日數
    pub horizon: i64,
    /// 頁面上的機率
    pub p: f64,
    /// 平常的比例
    pub base: Option<f64>,
    /// 模型原本的數字（和 `p` 相同時為 None）
    pub p_raw: Option<f64>,
}

/// 大盤燈號的一格：某一天收盤後說的第 `day` 個交易日（`market_light_log`）。
#[derive(Debug, Clone, PartialEq)]
pub struct LightCell {
    /// 5 是那天的燈號（第 5 天收盤漲、跌超過 2%），6–30 是到那天為止曾經漲、跌超過門檻
    pub day: i64,
    pub up: f64,
    pub down: f64,
    pub base_up: f64,
    pub base_down: f64,
    pub light: String,
}

/// 個股面板的幾個欄位（[`SqliteStorage::panel_frame`]）。
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PanelFrame {
    pub cols: Vec<String>,
    /// 依日期、代號排序
    pub rows: Vec<PanelRow>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PanelRow {
    pub date: NaiveDate,
    pub stock_id: String,
    /// 和 `cols` 同順序；空值是 NaN
    pub values: Vec<f64>,
}

/// 和 `ml/prediction_ledger.py` 的 SCHEMA 相同。
const PREDICTION_LOG: &str = "CREATE TABLE IF NOT EXISTS prediction_log (
    date     TEXT    NOT NULL,
    kind     TEXT    NOT NULL,
    id       TEXT    NOT NULL,
    horizon  INTEGER NOT NULL,
    p        REAL    NOT NULL,
    base     REAL,
    outcome  REAL,
    resolved TEXT,
    p_raw    REAL,
    PRIMARY KEY (date, kind, id)
) WITHOUT ROWID;";

const MARKET_LIGHT_LOG: &str = "CREATE TABLE IF NOT EXISTS market_light_log (
    date      TEXT    NOT NULL,   -- 照哪一天收盤的資料算的
    day       INTEGER NOT NULL,   -- 第幾個交易日：5 是那天的燈號，6–30 是到那天為止
    up        REAL    NOT NULL,
    down      REAL    NOT NULL,
    base_up   REAL    NOT NULL,
    base_down REAL    NOT NULL,
    light     TEXT    NOT NULL,
    made      TEXT    NOT NULL,   -- 什麼時候記的（下一個交易日開盤前才記）
    PRIMARY KEY (date, day)
) WITHOUT ROWID;";

impl SqliteStorage {
    /// 資料庫檔案所在的資料夾（每晚算好的檔案都放在旁邊）；記憶體裡的資料庫是 None
    pub fn dir(&self) -> Option<std::path::PathBuf> {
        self.conn.path().filter(|p| !p.is_empty()).and_then(|p| Path::new(p).parent()).map(Path::to_path_buf)
    }

    /// 開啟（或建立）資料庫檔案，並套用尚未執行的 migration。
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).map_err(|e| StorageError::Backend(Box::new(e)))?;
        }
        Self::init(Connection::open(path).map_err(backend)?)
    }

    /// 記憶體資料庫，用於測試。
    pub fn open_in_memory() -> Result<Self> {
        Self::init(Connection::open_in_memory().map_err(backend)?)
    }

    fn init(conn: Connection) -> Result<Self> {
        conn.pragma_update(None, "journal_mode", "WAL").map_err(backend)?;
        // 每晚重寫個股面板會把暫存檔（-wal）撐到將近 300 MB，之後一直佔著：寫完縮回 64 MB
        conn.pragma_update(None, "journal_size_limit", 64 << 20).map_err(backend)?;
        conn.pragma_update(None, "foreign_keys", "ON").map_err(backend)?;
        let mut storage = Self { conn };
        storage.migrate()?;
        Ok(storage)
    }

    /// 以 `VACUUM INTO` 把整個資料庫複製到 `path`（目標檔不可已存在）。
    /// 讀取的是單一一致的快照；WAL 模式下不會擋住其他程序同時寫入。
    pub fn backup_to(&self, path: impl AsRef<Path>) -> Result<()> {
        let target = path.as_ref().to_str().ok_or_else(|| StorageError::Decode("備份路徑不是有效的 UTF-8".into()))?;
        self.conn.execute("VACUUM INTO ?1", [target]).map_err(backend)?;
        Ok(())
    }

    /// 以唯讀方式開啟資料庫檔案並執行 `PRAGMA quick_check`；正常時回傳 `"ok"`。
    pub fn quick_check_file(path: impl AsRef<Path>) -> Result<String> {
        let conn = Connection::open_with_flags(path, rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY).map_err(backend)?;
        let rows = conn
            .prepare("PRAGMA quick_check")
            .map_err(backend)?
            .query_map([], |r| r.get::<_, String>(0))
            .map_err(backend)?
            .collect::<rusqlite::Result<Vec<String>>>()
            .map_err(backend)?;
        Ok(rows.join("; "))
    }

    /// 某檔股票在 `on_or_before`（含）以前最後一個有成交的日期與收盤價（未還原）。
    pub fn last_close(&self, stock_id: &str, on_or_before: NaiveDate) -> Result<Option<(NaiveDate, f64)>> {
        self.conn
            .query_row(
                "SELECT date, close FROM daily_bars WHERE stock_id = ?1 AND date <= ?2 ORDER BY date DESC LIMIT 1",
                params![stock_id, on_or_before.format("%Y-%m-%d").to_string()],
                |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?)),
            )
            .optional()
            .map_err(backend)?
            .map(|(d, c)| Ok((NaiveDate::parse_from_str(&d, "%Y-%m-%d").map_err(|e| StorageError::Decode(e.to_string()))?, c)))
            .transpose()
    }

    /// 自選清單（選股範圍以外也要每天同步的股票，例如 0050、00632R）。
    /// 表格在第一次使用時建立，不改變 schema 版本，舊版程式開啟同一個資料庫不受影響。
    fn ensure_watchlist(&self) -> Result<()> {
        self.conn
            .execute_batch(
                "CREATE TABLE IF NOT EXISTS watchlist (
                    stock_id TEXT PRIMARY KEY,
                    added_at TEXT NOT NULL DEFAULT (datetime('now'))
                 ) STRICT, WITHOUT ROWID;",
            )
            .map_err(backend)
    }

    pub fn watchlist(&self) -> Result<Vec<String>> {
        let exists: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM sqlite_master WHERE type = 'table' AND name = 'watchlist'", [], |r| r.get(0))
            .map_err(backend)?;
        if exists == 0 {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare("SELECT stock_id FROM watchlist ORDER BY stock_id").map_err(backend)?;
        let rows = stmt.query_map([], |r| r.get(0)).map_err(backend)?;
        rows.collect::<rusqlite::Result<Vec<String>>>().map_err(backend)
    }

    /// 加入自選清單；回傳實際新增的數量。
    pub fn watch_add(&mut self, ids: &[String]) -> Result<usize> {
        self.ensure_watchlist()?;
        let mut n = 0;
        for id in ids {
            n += self.conn.execute("INSERT OR IGNORE INTO watchlist (stock_id) VALUES (?1)", [id]).map_err(backend)?;
        }
        Ok(n)
    }

    pub fn watch_remove(&mut self, id: &str) -> Result<bool> {
        self.ensure_watchlist()?;
        Ok(self.conn.execute("DELETE FROM watchlist WHERE stock_id = ?1", [id]).map_err(backend)? > 0)
    }

    /// 每個資料表的筆數、資料日期範圍（有 `date` 或 `rebalance_date` 欄位時）與股票檔數（有 `stock_id` 時）。
    /// 大腦「重讀資料」用：大的資料表要掃整個表，全部約 1 分鐘。只讀。
    pub fn table_overview(&self) -> Result<Vec<TableOverview>> {
        let names: Vec<String> = {
            let mut stmt = self
                .conn
                .prepare("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name")
                .map_err(backend)?;
            let rows = stmt.query_map([], |r| r.get(0)).map_err(backend)?;
            rows.collect::<rusqlite::Result<_>>().map_err(backend)?
        };
        let mut out = Vec::with_capacity(names.len());
        for name in names {
            let cols = self.columns(&name)?;
            let q = |sql: String| self.conn.query_row(&sql, [], |r| r.get::<_, Option<String>>(0)).map_err(backend);
            let rows: i64 = self.conn.query_row(&format!("SELECT COUNT(*) FROM \"{name}\""), [], |r| r.get(0)).map_err(backend)?;
            let (first, last) = match ["date", "rebalance_date"].into_iter().find(|c| cols.iter().any(|x| x == c)) {
                Some(c) => (q(format!("SELECT MIN({c}) FROM \"{name}\""))?, q(format!("SELECT MAX({c}) FROM \"{name}\""))?),
                None => (None, None),
            };
            let stocks = if cols.iter().any(|c| c == "stock_id") {
                Some(self.conn.query_row(&format!("SELECT COUNT(DISTINCT stock_id) FROM \"{name}\""), [], |r| r.get(0)).map_err(backend)?)
            } else {
                None
            };
            out.push(TableOverview { name, rows, first, last, stocks });
        }
        Ok(out)
    }

    /// 預測對帳（`prediction_log`，由 ml/prediction_ledger.py 建立）每一種的筆數、已到期筆數、
    /// 到期的平均機率與實際發生的比例。表格不存在時回傳空的。只讀。
    pub fn prediction_overview(&self) -> Result<Vec<PredictionKind>> {
        if self.columns("prediction_log")?.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare(
                "SELECT kind, horizon, COUNT(*), SUM(outcome IS NOT NULL),
                        AVG(CASE WHEN outcome IS NOT NULL THEN p END), AVG(CASE WHEN outcome IS NOT NULL THEN outcome END),
                        AVG(base), MIN(date), MAX(date)
                 FROM prediction_log GROUP BY kind, horizon ORDER BY kind, horizon",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map([], |r| {
                Ok(PredictionKind {
                    kind: r.get(0)?,
                    horizon: r.get(1)?,
                    total: r.get(2)?,
                    resolved: r.get(3)?,
                    resolved_p: r.get(4)?,
                    resolved_hit: r.get(5)?,
                    base: r.get(6)?,
                    first: r.get(7)?,
                    last: r.get(8)?,
                })
            })
            .map_err(backend)?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(backend)
    }

    /// 個股面板（`stock_panel`，由 ml/stock_panel.py 建立；每天、只用當時看得到的資料）`from` 以後的幾個欄位，
    /// 依日期、代號排序；空值是 NaN。欄位名稱要是表格裡有的（防止拼出任意 SQL），沒有的回傳錯誤；沒有表格時回傳空的。
    /// 書庫的規則檢驗用（docs/preregistration/reading_loop.md）。只讀。
    pub fn panel_frame(&self, cols: &[&str], from: NaiveDate) -> Result<PanelFrame> {
        let have = self.columns("stock_panel")?;
        if have.is_empty() {
            return Ok(PanelFrame { cols: cols.iter().map(|c| c.to_string()).collect(), rows: Vec::new() });
        }
        if let Some(bad) = cols.iter().find(|c| !have.iter().any(|h| h == *c)) {
            return Err(StorageError::Decode(format!("stock_panel 沒有欄位 {bad}")));
        }
        let list: Vec<String> = cols.iter().map(|c| format!("\"{c}\"")).collect();
        let sql = format!("SELECT date, stock_id, {} FROM stock_panel WHERE date >= ?1 ORDER BY date, stock_id", list.join(", "));
        let mut stmt = self.conn.prepare(&sql).map_err(backend)?;
        let n = cols.len();
        let rows = stmt
            .query_map(params![from.to_string()], |r| {
                let date: String = r.get(0)?;
                let id: String = r.get(1)?;
                let mut values = Vec::with_capacity(n);
                for i in 0..n {
                    values.push(r.get::<_, Option<f64>>(i + 2)?.unwrap_or(f64::NAN));
                }
                Ok((date, id, values))
            })
            .map_err(backend)?;
        let mut out = Vec::new();
        for row in rows {
            let (date, stock_id, values) = row.map_err(backend)?;
            let date = NaiveDate::parse_from_str(&date[..10.min(date.len())], "%Y-%m-%d")
                .map_err(|e| StorageError::Decode(format!("stock_panel 的日期 {date}：{e}")))?;
            out.push(PanelRow { date, stock_id, values });
        }
        Ok(PanelFrame { cols: cols.iter().map(|c| c.to_string()).collect(), rows: out })
    }

    /// 建立預測對帳表；舊的表（2026-12-04 以前）補上 p_raw 欄。
    fn ensure_prediction_log(&self) -> Result<()> {
        self.conn.execute_batch(PREDICTION_LOG).map_err(backend)?;
        if !self.columns("prediction_log")?.iter().any(|c| c == "p_raw") {
            self.conn.execute_batch("ALTER TABLE prediction_log ADD COLUMN p_raw REAL").map_err(backend)?;
        }
        Ok(())
    }

    /// 記錄預測；同一天、同一種、同一檔已經有記錄就不動（只留第一次，和 Python 的對帳相同）。回傳新記的筆數。
    pub fn record_predictions(&mut self, rows: &[PredictionRow]) -> Result<usize> {
        self.ensure_prediction_log()?;
        let tx = self.conn.transaction().map_err(backend)?;
        let mut added = 0;
        {
            let mut stmt = tx
                .prepare("INSERT OR IGNORE INTO prediction_log (date, kind, id, horizon, p, base, p_raw) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)")
                .map_err(backend)?;
            for r in rows {
                added += stmt.execute(params![date_str(r.date), r.kind, r.id, r.horizon, r.p, r.base, r.p_raw]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(added)
    }

    /// 某一種、某一檔記過的預測：(預測日, 機率, 平常的比例)，依日期排序。表格不存在時回傳空的。
    pub fn recorded_predictions(&self, kind: &str, id: &str) -> Result<Vec<(NaiveDate, f64, Option<f64>)>> {
        if self.columns("prediction_log")?.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self.conn.prepare("SELECT date, p, base FROM prediction_log WHERE kind = ?1 AND id = ?2 ORDER BY date").map_err(backend)?;
        let rows = stmt
            .query_map([kind, id], |r| Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?, r.get::<_, Option<f64>>(2)?)))
            .map_err(backend)?;
        rows.map(|row| {
            let (d, p, base) = row.map_err(backend)?;
            Ok((parse_date(&d)?, p, base))
        })
        .collect()
    }

    /// 存下某一天收盤後說的整排大盤燈號；那天已經存過就不動（只留第一次說的）。回傳新存的格數。
    pub fn record_light_cells(&mut self, date: NaiveDate, made: &str, cells: &[LightCell]) -> Result<usize> {
        self.conn.execute_batch(MARKET_LIGHT_LOG).map_err(backend)?;
        if !self.recorded_light_cells(date)?.is_empty() {
            return Ok(0);
        }
        let tx = self.conn.transaction().map_err(backend)?;
        for c in cells {
            tx.execute(
                "INSERT INTO market_light_log (date, day, up, down, base_up, base_down, light, made) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8)",
                params![date_str(date), c.day, c.up, c.down, c.base_up, c.base_down, c.light, made],
            )
            .map_err(backend)?;
        }
        tx.commit().map_err(backend)?;
        Ok(cells.len())
    }

    /// 某一天收盤後說的整排大盤燈號，依第幾天排序；那天沒有存時回傳空的。
    pub fn recorded_light_cells(&self, date: NaiveDate) -> Result<Vec<LightCell>> {
        if self.columns("market_light_log")?.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare("SELECT day, up, down, base_up, base_down, light FROM market_light_log WHERE date = ?1 ORDER BY day")
            .map_err(backend)?;
        let rows = stmt
            .query_map([date_str(date)], |r| {
                Ok(LightCell { day: r.get(0)?, up: r.get(1)?, down: r.get(2)?, base_up: r.get(3)?, base_down: r.get(4)?, light: r.get(5)? })
            })
            .map_err(backend)?;
        rows.collect::<rusqlite::Result<Vec<_>>>().map_err(backend)
    }

    /// 還沒有結果的預測：(預測日, 代號)，依日期排序。表格不存在時回傳空的。
    pub fn open_predictions(&self, kind: &str) -> Result<Vec<(NaiveDate, String)>> {
        if self.columns("prediction_log")?.is_empty() {
            return Ok(Vec::new());
        }
        let mut stmt = self
            .conn
            .prepare("SELECT date, id FROM prediction_log WHERE kind = ?1 AND outcome IS NULL ORDER BY date, id")
            .map_err(backend)?;
        let rows = stmt.query_map([kind], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))).map_err(backend)?;
        rows.map(|row| {
            let (d, id) = row.map_err(backend)?;
            Ok((parse_date(&d)?, id))
        })
        .collect()
    }

    /// 補上一筆預測的結果（1 = 發生、0 = 沒發生）與對帳日。
    pub fn resolve_prediction(&mut self, date: NaiveDate, kind: &str, id: &str, outcome: bool, resolved: NaiveDate) -> Result<()> {
        self.conn
            .execute(
                "UPDATE prediction_log SET outcome = ?1, resolved = ?2 WHERE date = ?3 AND kind = ?4 AND id = ?5",
                params![f64::from(u8::from(outcome)), date_str(resolved), date_str(date), kind, id],
            )
            .map_err(backend)?;
        Ok(())
    }

    /// 資料表的欄位名稱；表格不存在時回傳空的。
    fn columns(&self, table: &str) -> Result<Vec<String>> {
        let mut stmt = self.conn.prepare("SELECT name FROM pragma_table_info(?1)").map_err(backend)?;
        let rows = stmt.query_map([table], |r| r.get(0)).map_err(backend)?;
        rows.collect::<rusqlite::Result<Vec<String>>>().map_err(backend)
    }

    pub fn schema_version(&self) -> Result<usize> {
        let v: i64 = self
            .conn
            .pragma_query_value(None, "user_version", |r| r.get(0))
            .map_err(backend)?;
        Ok(v as usize)
    }

    fn migrate(&mut self) -> Result<()> {
        let current = self.schema_version()?;
        if current > MIGRATIONS.len() {
            return Err(StorageError::Decode(format!(
                "資料庫版本 {current} 比程式支援的 {} 還新",
                MIGRATIONS.len()
            )));
        }
        for (i, sql) in MIGRATIONS.iter().enumerate().skip(current) {
            let tx = self.conn.transaction().map_err(backend)?;
            tx.execute_batch(sql).map_err(backend)?;
            tx.pragma_update(None, "user_version", (i + 1) as i64).map_err(backend)?;
            tx.commit().map_err(backend)?;
        }
        Ok(())
    }

    fn industries(&self, stock_id: &str) -> Result<Vec<String>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT industry FROM security_industries WHERE stock_id = ?1 ORDER BY industry",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map([stock_id], |r| r.get(0))
            .map_err(backend)?
            .collect::<rusqlite::Result<Vec<String>>>()
            .map_err(backend)?;
        Ok(rows)
    }

    fn count(&self, table: &str) -> Result<u64> {
        let n: i64 = self
            .conn
            .query_row(&format!("SELECT COUNT(*) FROM {table}"), [], |r| r.get(0))
            .map_err(backend)?;
        Ok(n as u64)
    }
}

impl Storage for SqliteStorage {
    fn upsert_securities(&mut self, items: &[Security]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut upsert = tx
                .prepare_cached(
                    "INSERT INTO securities (stock_id, name, market, info_date)
                     VALUES (?1, ?2, ?3, ?4)
                     ON CONFLICT(stock_id) DO UPDATE SET
                        name = excluded.name,
                        market = excluded.market,
                        info_date = excluded.info_date",
                )
                .map_err(backend)?;
            let mut clear = tx
                .prepare_cached("DELETE FROM security_industries WHERE stock_id = ?1")
                .map_err(backend)?;
            let mut add = tx
                .prepare_cached(
                    "INSERT OR IGNORE INTO security_industries (stock_id, industry) VALUES (?1, ?2)",
                )
                .map_err(backend)?;
            for s in items {
                upsert
                    .execute(params![
                        s.stock_id,
                        s.name,
                        s.market.as_str(),
                        s.info_date.map(date_str)
                    ])
                    .map_err(backend)?;
                clear.execute([&s.stock_id]).map_err(backend)?;
                for ind in &s.industries {
                    add.execute(params![s.stock_id, ind]).map_err(backend)?;
                }
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn upsert_delistings(&mut self, items: &[Delisting]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO delistings (stock_id, date, name) VALUES (?1, ?2, ?3)",
                )
                .map_err(backend)?;
            for d in items {
                stmt.execute(params![d.stock_id, date_str(d.date), d.name])
                    .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn upsert_daily_bars(&mut self, items: &[DailyBar]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO daily_bars
                     (stock_id, date, open, high, low, close, volume, turnover, trades)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)",
                )
                .map_err(backend)?;
            for b in items {
                stmt.execute(params![
                    b.stock_id,
                    date_str(b.date),
                    decimal::to_f64(b.open),
                    decimal::to_f64(b.high),
                    decimal::to_f64(b.low),
                    decimal::to_f64(b.close),
                    b.volume,
                    b.turnover,
                    b.trades,
                ])
                .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn upsert_dividend_events(&mut self, items: &[DividendEvent]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO dividend_events
                     (stock_id, date, before_price, reference_price, amount, kind)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
                )
                .map_err(backend)?;
            for d in items {
                stmt.execute(params![
                    d.stock_id,
                    date_str(d.date),
                    decimal::to_f64(d.before_price),
                    decimal::to_f64(d.reference_price),
                    decimal::to_f64(d.amount),
                    d.kind.as_str(),
                ])
                .map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn security(&self, stock_id: &str) -> Result<Option<Security>> {
        let row = self
            .conn
            .query_row(
                "SELECT stock_id, name, market, info_date FROM securities WHERE stock_id = ?1",
                [stock_id],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, Option<String>>(3)?,
                    ))
                },
            )
            .optional()
            .map_err(backend)?;
        match row {
            None => Ok(None),
            Some((id, name, market, info_date)) => Ok(Some(Security {
                industries: self.industries(&id)?,
                stock_id: id,
                name,
                market: Market::from(market.as_str()),
                info_date: info_date.as_deref().map(parse_date).transpose()?,
            })),
        }
    }

    fn securities(&self) -> Result<Vec<Security>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT s.stock_id, s.name, s.market, s.info_date, group_concat(i.industry, char(31))
                 FROM securities s
                 LEFT JOIN security_industries i ON i.stock_id = s.stock_id
                 GROUP BY s.stock_id
                 ORDER BY s.stock_id",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<String>>(3)?,
                    r.get::<_, Option<String>>(4)?,
                ))
            })
            .map_err(backend)?;
        let mut out = Vec::new();
        for row in rows {
            let (stock_id, name, market, info_date, industries) = row.map_err(backend)?;
            let mut industries: Vec<String> = industries
                .map(|s| s.split('\u{1f}').map(str::to_string).collect())
                .unwrap_or_default();
            industries.sort();
            out.push(Security {
                stock_id,
                name,
                market: Market::from(market.as_str()),
                industries,
                info_date: info_date.as_deref().map(parse_date).transpose()?,
            });
        }
        Ok(out)
    }

    fn delistings(&self) -> Result<Vec<Delisting>> {
        let mut stmt = self
            .conn
            .prepare("SELECT stock_id, date, name FROM delistings ORDER BY date, stock_id")
            .map_err(backend)?;
        let rows = stmt
            .query_map([], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, String>(2)?))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (stock_id, date, name) = row.map_err(backend)?;
            Ok(Delisting { stock_id, name, date: parse_date(&date)? })
        })
        .collect()
    }

    fn daily_bars(
        &self,
        stock_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<DailyBar>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT stock_id, date, open, high, low, close, volume, turnover, trades
                 FROM daily_bars
                 WHERE stock_id = ?1
                   AND date >= COALESCE(?2, '')
                   AND (?3 IS NULL OR date <= ?3)
                 ORDER BY date",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map(params![stock_id, from.map(date_str), to.map(date_str)], raw_bar)
            .map_err(backend)?;
        rows.map(|row| {
            let r = row.map_err(backend)?;
            Ok(DailyBar {
                date: parse_date(&r.date)?,
                open: to_decimal(r.open, "open")?,
                high: to_decimal(r.high, "high")?,
                low: to_decimal(r.low, "low")?,
                close: to_decimal(r.close, "close")?,
                stock_id: r.stock_id,
                volume: r.volume,
                turnover: r.turnover,
                trades: r.trades,
            })
        })
        .collect()
    }

    fn dividend_events(&self, stock_id: &str) -> Result<Vec<DividendEvent>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT stock_id, date, before_price, reference_price, amount, kind
                 FROM dividend_events WHERE stock_id = ?1 ORDER BY date",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map([stock_id], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, f64>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, f64>(4)?,
                    r.get::<_, String>(5)?,
                ))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (stock_id, date, before, reference, amount, kind) = row.map_err(backend)?;
            Ok(DividendEvent {
                stock_id,
                date: parse_date(&date)?,
                before_price: to_decimal(before, "before_price")?,
                reference_price: to_decimal(reference, "reference_price")?,
                amount: to_decimal(amount, "amount")?,
                kind: DividendKind::from(kind.as_str()),
            })
        })
        .collect()
    }

    fn upsert_series(&mut self, items: &[SeriesPoint]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT OR REPLACE INTO market_series (series_id, date, value) VALUES (?1, ?2, ?3)",
                )
                .map_err(backend)?;
            for p in items {
                stmt.execute(params![p.series_id, date_str(p.date), p.value]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(items.len())
    }

    fn series(
        &self,
        series_id: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<(NaiveDate, f64)>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT date, value FROM market_series
                 WHERE series_id = ?1
                   AND date >= COALESCE(?2, '')
                   AND (?3 IS NULL OR date <= ?3)
                 ORDER BY date",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map(params![series_id, from.map(date_str), to.map(date_str)], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (date, value) = row.map_err(backend)?;
            Ok((parse_date(&date)?, value))
        })
        .collect()
    }

    fn series_catalog(&self) -> Result<Vec<SeriesInfo>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT series_id, COUNT(*), MIN(date), MAX(date)
                 FROM market_series GROUP BY series_id ORDER BY series_id",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map([], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, i64>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                ))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (series_id, count, first, last) = row.map_err(backend)?;
            Ok(SeriesInfo {
                series_id,
                count: count as u64,
                first: parse_date(&first)?,
                last: parse_date(&last)?,
            })
        })
        .collect()
    }

    fn replace_feature_set(&mut self, info: &FeatureSetInfo, values: &[FeatureValue]) -> Result<usize> {
        if let Some(bad) = info.columns.iter().find(|c| c.contains(',')) {
            return Err(StorageError::Decode(format!("特徵名稱不可含逗號：{bad}")));
        }
        let tx = self.conn.transaction().map_err(backend)?;
        // ON DELETE CASCADE 會一併刪除舊的特徵值
        tx.execute("DELETE FROM feature_sets WHERE name = ?1", [&info.name]).map_err(backend)?;
        tx.execute(
            "INSERT INTO feature_sets (name, version, columns) VALUES (?1, ?2, ?3)",
            params![info.name, info.version, info.columns.join(",")],
        )
        .map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT INTO feature_values (feature_set, date, name, value) VALUES (?1, ?2, ?3, ?4)",
                )
                .map_err(backend)?;
            for v in values {
                stmt.execute(params![info.name, date_str(v.date), v.name, v.value]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(values.len())
    }

    fn feature_set_info(&self, name: &str) -> Result<Option<FeatureSetInfo>> {
        let row = self
            .conn
            .query_row(
                "SELECT name, version, columns, computed_at FROM feature_sets WHERE name = ?1",
                [name],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, u32>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                },
            )
            .optional()
            .map_err(backend)?;
        Ok(row.map(|(name, version, columns, computed_at)| FeatureSetInfo {
            name,
            version,
            columns: columns.split(',').filter(|c| !c.is_empty()).map(str::to_string).collect(),
            computed_at: Some(computed_at),
        }))
    }

    fn feature_values(
        &self,
        name: &str,
        from: Option<NaiveDate>,
        to: Option<NaiveDate>,
    ) -> Result<Vec<FeatureValue>> {
        // 起日用 COALESCE 才能直接跳到那天（說明見 sqlite/stock.rs 的 RANGE）；只查最新一天時從約 30 毫秒變成不到 1 毫秒
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT date, name, value FROM feature_values
                 WHERE feature_set = ?1
                   AND date >= COALESCE(?2, '')
                   AND (?3 IS NULL OR date <= ?3)
                 ORDER BY date, name",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map(params![name, from.map(date_str), to.map(date_str)], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (date, name, value) = row.map_err(backend)?;
            Ok(FeatureValue { date: parse_date(&date)?, name, value })
        })
        .collect()
    }

    fn replace_labels(&mut self, label_set: &str, horizon: u32, values: &[(NaiveDate, f64)]) -> Result<usize> {
        let tx = self.conn.transaction().map_err(backend)?;
        tx.execute(
            "DELETE FROM labels WHERE label_set = ?1 AND horizon = ?2",
            params![label_set, horizon],
        )
        .map_err(backend)?;
        {
            let mut stmt = tx
                .prepare_cached(
                    "INSERT INTO labels (label_set, horizon, date, fwd_return) VALUES (?1, ?2, ?3, ?4)",
                )
                .map_err(backend)?;
            for (date, r) in values {
                stmt.execute(params![label_set, horizon, date_str(*date), r]).map_err(backend)?;
            }
        }
        tx.commit().map_err(backend)?;
        Ok(values.len())
    }

    fn labels(&self, label_set: &str, horizon: u32) -> Result<Vec<(NaiveDate, f64)>> {
        let mut stmt = self
            .conn
            .prepare_cached(
                "SELECT date, fwd_return FROM labels WHERE label_set = ?1 AND horizon = ?2 ORDER BY date",
            )
            .map_err(backend)?;
        let rows = stmt
            .query_map(params![label_set, horizon], |r| {
                Ok((r.get::<_, String>(0)?, r.get::<_, f64>(1)?))
            })
            .map_err(backend)?;
        rows.map(|row| {
            let (date, r) = row.map_err(backend)?;
            Ok((parse_date(&date)?, r))
        })
        .collect()
    }

    fn last_synced(&self, dataset: &str, key: &str) -> Result<Option<NaiveDate>> {
        let date: Option<String> = self
            .conn
            .query_row(
                "SELECT last_date FROM sync_log WHERE dataset = ?1 AND key = ?2",
                [dataset, key],
                |r| r.get(0),
            )
            .optional()
            .map_err(backend)?;
        date.map(|d| parse_date(&d)).transpose()
    }

    fn set_last_synced(&mut self, dataset: &str, key: &str, date: NaiveDate) -> Result<()> {
        self.conn
            .execute(
                "INSERT INTO sync_log (dataset, key, last_date) VALUES (?1, ?2, ?3)
                 ON CONFLICT(dataset, key) DO UPDATE SET
                    last_date = excluded.last_date,
                    updated_at = datetime('now')",
                params![dataset, key, date_str(date)],
            )
            .map_err(backend)?;
        Ok(())
    }

    fn stats(&self) -> Result<StorageStats> {
        Ok(StorageStats {
            securities: self.count("securities")?,
            delistings: self.count("delistings")?,
            daily_bars: self.count("daily_bars")?,
            dividend_events: self.count("dividend_events")?,
            series_points: self.count("market_series")?,
            feature_values: self.count("feature_values")?,
            labels: self.count("labels")?,
        })
    }
}

struct RawBar {
    stock_id: String,
    date: String,
    open: f64,
    high: f64,
    low: f64,
    close: f64,
    volume: i64,
    turnover: i64,
    trades: i64,
}

fn raw_bar(r: &Row<'_>) -> rusqlite::Result<RawBar> {
    Ok(RawBar {
        stock_id: r.get(0)?,
        date: r.get(1)?,
        open: r.get(2)?,
        high: r.get(3)?,
        low: r.get(4)?,
        close: r.get(5)?,
        volume: r.get(6)?,
        turnover: r.get(7)?,
        trades: r.get(8)?,
    })
}

fn backend(e: impl std::error::Error + Send + Sync + 'static) -> StorageError {
    StorageError::Backend(Box::new(e))
}

fn date_str(d: NaiveDate) -> String {
    d.format("%Y-%m-%d").to_string()
}

fn parse_date(s: &str) -> Result<NaiveDate> {
    fincial_core::parse_date(s).map_err(|e| StorageError::Decode(format!("日期 {s:?}：{e}")))
}

fn to_decimal(x: f64, field: &str) -> Result<Decimal> {
    decimal::from_f64(x).ok_or_else(|| StorageError::Decode(format!("{field} 不是有效數值：{x}")))
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use super::*;

    fn d(s: &str) -> NaiveDate {
        NaiveDate::from_str(s).unwrap()
    }

    fn dec(s: &str) -> Decimal {
        Decimal::from_str(s).unwrap()
    }

    #[test]
    fn last_close_on_or_before() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        s.upsert_daily_bars(&[bar("2024-01-02", "48.0"), bar("2024-01-04", "48.5")]).unwrap();
        assert_eq!(s.last_close("0050", d("2024-01-05")).unwrap(), Some((d("2024-01-04"), 48.5)));
        assert_eq!(s.last_close("0050", d("2024-01-03")).unwrap(), Some((d("2024-01-02"), 48.0)));
        assert_eq!(s.last_close("0050", d("2023-12-31")).unwrap(), None);
        assert_eq!(s.last_close("2330", d("2024-01-05")).unwrap(), None);
    }

    #[test]
    fn watchlist_add_list_remove() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        assert!(s.watchlist().unwrap().is_empty(), "沒有表格時回傳空清單");
        assert_eq!(s.watch_add(&["00632R".into(), "0050".into(), "00632R".into()]).unwrap(), 2);
        assert_eq!(s.watchlist().unwrap(), vec!["0050", "00632R"]);
        assert!(s.watch_remove("0050").unwrap());
        assert!(!s.watch_remove("0050").unwrap());
        assert_eq!(s.watchlist().unwrap(), vec!["00632R"]);
        assert_eq!(s.schema_version().unwrap(), MIGRATIONS.len(), "不改變 schema 版本");
    }

    #[test]
    fn backup_copies_data_and_passes_check() {
        let dir = std::env::temp_dir().join(format!("fincial_backup_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let src = dir.join("src.db");
        let dst = dir.join("dst.db");
        let _ = std::fs::remove_file(&dst);
        let mut s = SqliteStorage::open(&src).unwrap();
        s.upsert_daily_bars(&[bar("2024-01-02", "48.0"), bar("2024-01-03", "48.5")]).unwrap();
        s.backup_to(&dst).unwrap();
        assert_eq!(SqliteStorage::quick_check_file(&dst).unwrap(), "ok");
        let copy = SqliteStorage::open(&dst).unwrap();
        assert_eq!(copy.daily_bars("0050", None, None).unwrap().len(), 2);
        assert_eq!(copy.schema_version().unwrap(), MIGRATIONS.len());
        assert!(s.backup_to(&dst).is_err(), "目標檔已存在時不可覆蓋");
        drop((s, copy));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    fn bar(date: &str, close: &str) -> DailyBar {
        DailyBar {
            stock_id: "0050".into(),
            date: d(date),
            open: dec("47.5"),
            high: dec("47.72"),
            low: dec("47.14"),
            close: dec(close),
            volume: 252_639_825,
            turnover: 12_002_805_591,
            trades: 197_610,
        }
    }

    #[test]
    fn migrations_are_idempotent() {
        let dir = std::env::temp_dir().join(format!("fincial-test-{}", std::process::id()));
        let path = dir.join("m.db");
        let _ = std::fs::remove_file(&path);
        let v1 = SqliteStorage::open(&path).unwrap().schema_version().unwrap();
        let v2 = SqliteStorage::open(&path).unwrap().schema_version().unwrap();
        assert_eq!(v1, MIGRATIONS.len());
        assert_eq!(v1, v2);
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn daily_bars_roundtrip_exact_and_upsert() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        s.upsert_daily_bars(&[bar("2025-06-18", "47.57"), bar("2025-06-17", "47.3")])
            .unwrap();
        // 同一主鍵再寫一次：覆蓋，不重複
        s.upsert_daily_bars(&[bar("2025-06-18", "47.58")]).unwrap();

        let bars = s.daily_bars("0050", None, None).unwrap();
        assert_eq!(bars.len(), 2);
        assert_eq!(bars[0].date, d("2025-06-17"), "依日期遞增");
        assert_eq!(bars[0].close, dec("47.3"));
        assert_eq!(bars[1].close, dec("47.58"));
        assert_eq!(bars[1].high, dec("47.72"));
        assert_eq!(bars[1].turnover, 12_002_805_591);

        let ranged = s.daily_bars("0050", Some(d("2025-06-18")), None).unwrap();
        assert_eq!(ranged.len(), 1);
        assert!(s.daily_bars("2330", None, None).unwrap().is_empty());
    }

    #[test]
    fn securities_replace_industries() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let mut tsmc = Security {
            stock_id: "2330".into(),
            name: "台積電".into(),
            market: Market::Twse,
            industries: vec!["半導體業".into(), "電子工業".into()],
            info_date: Some(d("2026-11-26")),
        };
        s.upsert_securities(&[tsmc.clone()]).unwrap();
        assert_eq!(s.security("2330").unwrap(), Some(tsmc.clone()));

        tsmc.industries = vec!["半導體業".into()];
        s.upsert_securities(&[tsmc.clone()]).unwrap();
        assert_eq!(s.securities().unwrap(), vec![tsmc]);
        assert_eq!(s.security("9999").unwrap(), None);
    }

    #[test]
    fn dividends_and_sync_log() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let ev = DividendEvent {
            stock_id: "0050".into(),
            date: d("2024-01-17"),
            before_price: dec("131.65"),
            reference_price: dec("128.65"),
            amount: dec("3"),
            kind: DividendKind::Cash,
        };
        s.upsert_dividend_events(std::slice::from_ref(&ev)).unwrap();
        assert_eq!(s.dividend_events("0050").unwrap(), vec![ev]);

        assert_eq!(s.last_synced("TaiwanStockPrice", "0050").unwrap(), None);
        s.set_last_synced("TaiwanStockPrice", "0050", d("2025-06-17")).unwrap();
        s.set_last_synced("TaiwanStockPrice", "0050", d("2025-06-18")).unwrap();
        assert_eq!(
            s.last_synced("TaiwanStockPrice", "0050").unwrap(),
            Some(d("2025-06-18"))
        );
        assert_eq!(s.stats().unwrap().dividend_events, 1);
    }

    #[test]
    fn market_series_roundtrip_and_catalog() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let p = |id: &str, date: &str, value: f64| SeriesPoint {
            series_id: id.into(),
            date: d(date),
            value,
        };
        s.upsert_series(&[
            p("inst:Foreign_Investor:buy", "2026-11-25", 457_832_326_822.0),
            p("inst:Foreign_Investor:buy", "2026-11-24", 1.5),
            p("us:^GSPC:Close", "2026-11-23", 7237.17),
        ])
        .unwrap();
        // 覆蓋同一天
        s.upsert_series(&[p("inst:Foreign_Investor:buy", "2026-11-24", 2.5)]).unwrap();

        let v = s.series("inst:Foreign_Investor:buy", None, None).unwrap();
        assert_eq!(v, vec![(d("2026-11-24"), 2.5), (d("2026-11-25"), 457_832_326_822.0)]);
        let v = s.series("inst:Foreign_Investor:buy", None, Some(d("2026-11-24"))).unwrap();
        assert_eq!(v.len(), 1);

        let cat = s.series_catalog().unwrap();
        assert_eq!(cat.len(), 2);
        assert_eq!(cat[0].series_id, "inst:Foreign_Investor:buy");
        assert_eq!((cat[0].count, cat[0].first, cat[0].last), (2, d("2026-11-24"), d("2026-11-25")));
        assert_eq!(s.stats().unwrap().series_points, 3);
    }

    #[test]
    fn feature_set_is_replaced_atomically() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        let fv = |date: &str, name: &str, value: f64| FeatureValue { date: d(date), name: name.into(), value };
        let info = |version, cols: &[&str]| FeatureSetInfo {
            name: "market".into(),
            version,
            columns: cols.iter().map(|c| c.to_string()).collect(),
            computed_at: None,
        };

        s.replace_feature_set(
            &info(1, &["b_old", "a"]),
            &[fv("2026-11-24", "a", 1.0), fv("2026-11-24", "b_old", 2.0), fv("2026-11-25", "a", 3.0)],
        )
        .unwrap();
        // 新版本：舊特徵 b_old 必須完全消失
        s.replace_feature_set(&info(2, &["z", "a"]), &[fv("2026-11-25", "a", 4.0), fv("2026-11-25", "z", 5.0)])
            .unwrap();

        let got = s.feature_set_info("market").unwrap().unwrap();
        assert_eq!((got.version, got.columns.clone()), (2, vec!["z".to_string(), "a".to_string()]));
        assert!(got.computed_at.is_some());
        let vals = s.feature_values("market", None, None).unwrap();
        assert_eq!(vals, vec![fv("2026-11-25", "a", 4.0), fv("2026-11-25", "z", 5.0)]);
        assert_eq!(s.feature_values("market", Some(d("2026-11-26")), None).unwrap(), vec![]);
        assert_eq!(s.feature_set_info("other").unwrap(), None);
        assert!(s.replace_feature_set(&info(3, &["x,y"]), &[]).is_err());
    }

    #[test]
    fn predictions_keep_the_first_record_and_resolve() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        assert!(s.open_predictions("k").unwrap().is_empty());
        let row = |p: f64| PredictionRow { date: d("2026-12-07"), kind: "k".into(), id: "TAIEX".into(), horizon: 5, p, base: Some(0.2), p_raw: None };
        assert_eq!(s.record_predictions(&[row(0.6)]).unwrap(), 1);
        assert_eq!(s.record_predictions(&[row(0.7)]).unwrap(), 0);
        assert_eq!(s.open_predictions("k").unwrap(), vec![(d("2026-12-07"), "TAIEX".to_string())]);
        s.resolve_prediction(d("2026-12-07"), "k", "TAIEX", true, d("2026-12-14")).unwrap();
        assert!(s.open_predictions("k").unwrap().is_empty());
        let kinds = s.prediction_overview().unwrap();
        assert_eq!((kinds[0].resolved, kinds[0].resolved_p, kinds[0].resolved_hit), (1, Some(0.6), Some(1.0)));
    }

    #[test]
    fn labels_replace_per_horizon() {
        let mut s = SqliteStorage::open_in_memory().unwrap();
        s.replace_labels("market", 10, &[(d("2026-11-10"), 0.01), (d("2026-11-11"), -0.02)]).unwrap();
        s.replace_labels("market", 5, &[(d("2026-11-10"), 0.03)]).unwrap();
        s.replace_labels("market", 10, &[(d("2026-11-11"), -0.05)]).unwrap();
        assert_eq!(s.labels("market", 10).unwrap(), vec![(d("2026-11-11"), -0.05)]);
        assert_eq!(s.labels("market", 5).unwrap(), vec![(d("2026-11-10"), 0.03)]);
        assert_eq!(s.stats().unwrap().labels, 2);
    }
}

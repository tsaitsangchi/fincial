//! `fincial daily`：每日更新（取代 bash 的 scripts/daily.sh，Windows 也能用）。
//!
//! 同步資料 → 重算特徵 → （必要時）以 Rust 重新訓練 → 風險報告（補上漏掉的交易日）→ 決策建議
//! →（週一）紙上交易評估 → 備份。全部在 Rust 完成；有 Python 時只多做訓練結果的比對。
//!
//! - 每一步以子程序執行本程式的其他指令：某一步失敗（例如額度用完）不會中斷，
//!   用已有的資料繼續產生報告，下次會自動補齊。
//! - 同一時間只會有一個在跑：`<資料目錄>/logs/daily.lock` 檔案鎖（與 `flock` 指令相容），
//!   拿不到時最多等 4 小時。
//! - 紀錄：`<資料目錄>/logs/daily_YYYY-MM-DD.log`；報告：`<資料目錄>/risk_report_YYYY-MM-DD.txt`。

use std::fs::{File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::{Datelike, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage};

/// 模型的訓練資料超過這麼多天就重新訓練。
const RETRAIN_DAYS: i64 = 30;
const LOCK_WAIT: Duration = Duration::from_secs(4 * 3600);

pub struct Options {
    pub db: PathBuf,
    /// 與 scikit-learn 比對訓練結果用的 Python（選用）；沒有時略過比對，其他步驟都不需要 Python。
    pub python: Option<PathBuf>,
    pub holdings: Option<String>,
    pub target_vol: f64,
    pub skip_sync: bool,
    /// 補跑漏掉的這一天：同步只抓到這一天（子程序的環境變數 `FINCIAL_SYNC_UNTIL`，見 fincial_data 的 FinMind 用戶端）
    pub catch_up: Option<chrono::NaiveDate>,
}

struct Log {
    file: File,
    failed: Vec<String>,
    steps: Vec<serde_json::Value>,
    started: String,
    /// 每一步結束後寫入（網頁「每日更新」狀態使用）
    status: PathBuf,
}

impl Log {
    fn save_status(&self, running: bool) {
        let v = serde_json::json!({
            "started": self.started,
            "finished": if running { None } else { Some(now()) },
            "running": running,
            "ok": self.failed.is_empty(),
            "failed": self.failed,
            "steps": self.steps,
        });
        let _ = std::fs::write(&self.status, serde_json::to_vec_pretty(&v).unwrap_or_default());
    }
    fn line(&mut self, msg: &str) {
        println!("{msg}");
        let _ = writeln!(self.file, "{msg}");
    }
    fn handle(&self) -> Result<File> {
        Ok(self.file.try_clone()?)
    }
}

/// 資料庫所在的目錄（紀錄、報告、備份都放在這裡）。
pub fn data_dir(db: &Path) -> PathBuf {
    db.parent().filter(|p| !p.as_os_str().is_empty()).map_or_else(|| PathBuf::from("."), Path::to_path_buf)
}

/// 預設的 Python：專案內的虛擬環境（Linux／macOS 與 Windows 的路徑不同）。
pub fn default_python() -> Option<PathBuf> {
    ["ml/.venv/bin/python", "ml/.venv/Scripts/python.exe"].iter().map(PathBuf::from).find(|p| p.exists())
}

fn acquire_lock(path: &Path, log: &mut Log) -> Result<Option<File>> {
    let file = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
    let start = Instant::now();
    let mut announced = false;
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(Some(file)),
            Err(std::fs::TryLockError::WouldBlock) => {
                if start.elapsed() > LOCK_WAIT {
                    return Ok(None);
                }
                if !announced {
                    log.line("另一個每日更新或一次性流程正在執行，等待中…");
                    announced = true;
                }
                std::thread::sleep(Duration::from_secs(30));
            }
            Err(std::fs::TryLockError::Error(e)) => return Err(e.into()),
        }
    }
}

pub fn run(store: &SqliteStorage, opts: &Options) -> Result<()> {
    let dir = data_dir(&opts.db);
    let logs = dir.join("logs");
    std::fs::create_dir_all(&logs)?;
    let today = crate::taiwan_today();
    let log_path = logs.join(format!("daily_{today}.log"));
    let mut log = Log {
        file: OpenOptions::new().create(true).append(true).open(&log_path)?,
        failed: Vec::new(),
        steps: Vec::new(),
        started: now(),
        status: dir.join(fincial_app::STATUS_FILE),
    };
    log.line(&format!("===== 開始 {}", now()));

    let Some(_lock) = acquire_lock(&logs.join("daily.lock"), &mut log)? else {
        log.line("等了 4 小時仍無法取得鎖，略過");
        return Ok(());
    };

    let exe = std::env::current_exe().context("找不到本程式的路徑")?;
    let db = opts.db.to_string_lossy().into_owned();
    if let Some(e) = opts.catch_up {
        log.line(&format!("--- 補跑：{e} 22:30 的每日更新沒有開始或中途中斷；同步只抓到 {e}（之後的日子留給正常排程）"));
    }
    // 執行本程式的子指令；stdout 寫到 `out`（預設為紀錄檔）
    let fincial = |log: &mut Log, name: &str, args: &[&str], out: Option<&Path>| -> bool {
        let mut cmd = Command::new(&exe);
        cmd.arg("--db").arg(&db).args(args);
        if let Some(e) = opts.catch_up {
            cmd.env(fincial_data::finmind::SYNC_UNTIL_ENV, e.to_string());
        }
        step(log, name, cmd, out)
    };

    if opts.skip_sync {
        log.line("--- 略過同步（--skip-sync）");
    } else {
        fincial(&mut log, "同步大盤", &["sync", "market"], None);
        fincial(&mut log, "同步選股範圍個股", &["sync", "universe", "--current", "--wait"], None);
        if !store.watchlist()?.is_empty() {
            fincial(&mut log, "同步自選清單", &["sync", "watchlist", "--wait"], None);
        }
    }
    fincial(&mut log, "更新選股範圍", &["universe"], None);
    fincial(&mut log, "大盤特徵", &["market-features"], None);
    // 之後 5 個交易日漲、盤整、跌的機會（docs/preregistration/market_3way_5d.md）：寫 market_next5.json、記預測對帳
    fincial(&mut log, "5 天漲跌機會", &["market-next5"], None);
    fincial(&mut log, "個股面板", &["stock-features"], None);

    // 重新訓練：最新模型的訓練資料超過 30 天（或還沒有模型）
    let trained = store.risk_models(None)?.iter().map(|m| m.trained_through).max();
    let stale = trained.is_none_or(|t| (today - t).num_days() > RETRAIN_DAYS);
    if stale {
        log.line(&format!("--- 重新訓練風險模型（上次訓練資料到 {}）", trained.map_or("無".into(), |t| t.to_string())));
        let spec_json = dir.join("rust_train.json");
        let spec_arg = spec_json.to_string_lossy().into_owned();
        // 訓練在 Rust 完成；有 Python 時另外與 scikit-learn 比對（只作檢查，不影響使用的模型）
        if fincial(&mut log, "訓練", &["train", "--out", &spec_arg], None) {
            match &opts.python {
                Some(py) => {
                    let mut cmd = python(py, "ml/train_parity.py", &opts.db);
                    cmd.arg(&spec_json);
                    step(&mut log, "訓練一致性（與 scikit-learn 比對）", cmd, None);
                }
                None => log.line("--- 沒有 Python，略過與 scikit-learn 的比對"),
            }
        }
    }

    let report = dir.join(format!("risk_report_{today}.txt"));
    if fincial(&mut log, "風險報告", &["risk", "--catch-up"], Some(&report)) {
        log.line(&format!("--- 風險報告：{}", report.display()));
    }

    // AI 核心的個股波動（Rust，crates/app/src/stockvol_ai.rs；2026-12-15 檢驗通過、使用者選擇上線）：每次重新訓練、預測最新一天，
    // 寫入 risk_predictions（ai_vol_20）。個股線圖的灰色範圍用它，放在個股拐點燈號之前；失敗時灰色範圍改用風險模型
    fincial(&mut log, "AI 核心的波動", &["ai-vol"], None);

    // 形狀比對的圖庫（Rust，crates/app/src/shape.rs；頁面上個股一個月方向、四種走勢、比較圖用，ml/shape_analog.py 讀）：
    // 超過 30 天才重建，放在個股拐點燈號之前
    fincial(&mut log, "形狀比對圖庫", &["shape-library"], None);

    // 休市日（證交所公布的休市日＋過去實際沒有交易的平日）：換股日、持有天數與健康檢查使用；網路失敗時沿用上次的資料。
    // 2026-12-17 起用 Rust（crates/app/src/calendar.rs，和 ml/market_calendar.py 寫的檔逐位元組比對過，docs/RUST_MIGRATION.md）；
    // Rust 失敗時改跑 Python 版
    if !fincial(&mut log, "更新休市日", &["market-calendar"], None) {
        if let Some(py) = &opts.python {
            step(&mut log, "更新休市日（Python 備案）", python(py, "ml/market_calendar.py", &opts.db), None);
        }
    }

    // 需要 Python 的模型訓練：個股方向、大盤大跌每月重訓，梯度提升樹存成 JSON（「樹存成檔、Rust 算」）。
    // 產生頁面機率的步驟（大盤方向機率、紙上交易）都是 Rust，讀這裡存的模型檔
    if let Some(py) = &opts.python {
        // 個股方向與大盤大跌模型：每 30 天重新訓練（--if-stale：未過期時立即結束），結果記在 data/model_history.json
        let mut cmd = python(py, "ml/stock_direction.py", &opts.db);
        cmd.arg("--if-stale");
        step(&mut log, "個股方向模型（每月重訓）", cmd, None);
        let mut cmd = python(py, "ml/big_down.py", &opts.db);
        cmd.arg("--if-stale");
        step(&mut log, "大盤大跌模型（每月重訓）", cmd, None);
        // 梯度提升樹的訓練照舊用 Python（2026-12-21 使用者決定「樹存成檔、Rust 算」）：大盤方向的 GBDT 每晚重新訓練、
        // 紙上交易的 GBDT 每月一次（這個月的已經有了就立刻結束），存成 JSON 給 Rust 算機率（crates/app/src/gbdt.rs）
        step(&mut log, "樹模型訓練（Python）", python(py, "ml/gbdt_train.py", &opts.db), None);
    }
    // 大盤方向機率（操作建議頁使用；data/direction_today.json）。2026-12-21 起用 Rust（crates/app/src/dirtoday.rs）：
    // GBDT 和 Python 逐位元組相同，邏輯迴歸解到最佳解（Python 的 lbfgs 提早停，差 0.07% 以內）；
    // 樹檔不是今天的或其他失敗時改跑 Python 版
    if !fincial(&mut log, "大盤方向機率", &["direction-today"], None) {
        if let Some(py) = &opts.python {
            step(&mut log, "大盤方向機率（Python 備案）", python(py, "ml/direction_today.py", &opts.db), None);
        }
    }
    // 照上線結果自動校正（docs/preregistration/live_calibration.md）：用到期的預測對帳算每一種機率要不要整體調高或調低，
    // 結果寫入 data/live_calibration.json。放在產生頁面機率的步驟（拐點燈號、紙上交易、個股拐點燈號）之前；
    // 失敗時這些步驟沿用前一次的結果（一致性檢查會提醒）。2026-12-17 起用 Rust（crates/app/src/livecal.rs，
    // 和 ml/live_calibration.py 寫的檔逐位元組比對過）；Rust 失敗時改跑 Python 版
    if !fincial(&mut log, "自動校正（照上線結果）", &["live-calibration"], None) {
        if let Some(py) = &opts.python {
            step(&mut log, "自動校正（Python 備案）", python(py, "ml/live_calibration.py", &opts.db), None);
        }
    }
    // 拐點燈號（價量、乖離、波動三模組與預警；結果寫入 data/turning_points.json，預警機率納入預測對帳）。
    // Rust（crates/app/src/marketturn.rs，2026-12-21 起）；失敗時改跑 Python 的 ml/turning_points.py
    let out = dir.join(format!("turning_points_{today}.txt"));
    if !fincial(&mut log, "拐點燈號", &["turning-points"], Some(&out))
        && let Some(py) = &opts.python
    {
        step(&mut log, "拐點燈號（Python 備案）", python(py, "ml/turning_points.py", &opts.db), Some(&out));
    }
    if let Some(py) = &opts.python {
        // 不花錢轉折五項的模型（短期反彈）：每 30 天重建資料、重新訓練（--if-stale）
        let mut cmd = python(py, "ml/free_turning.py", &opts.db);
        cmd.arg("--if-stale");
        step(&mut log, "短期反彈模型（每月重訓）", cmd, None);
    }
    // 紙上交易（各策略版本的股票期貨名單、評估與汰換、操作建議頁的方向機率、預測對帳、週報）。2026-12-21 起用 Rust
    // （crates/app/src/paper；和 ml/paper_trade.py 在 12-18 與 12-17 月換股日兩個情境的資料庫副本上逐項比對過：
    // 名單、口數、汰換、預測對帳、三個輸出檔和印出的文字都相同，docs/RUST_MIGRATION.md）。樹模型不是這個月的
    // （ml/gbdt_train.py paper 沒跑成）或其他失敗時改跑 Python 版。月換股日要更新股票期貨流動性名單時，
    // Rust 版呼叫 Python 的 ml/stock_futures_check.py（還沒改寫；沒有 Python 時沿用上一份名單）
    let out = dir.join(format!("paper_report_{today}.txt"));
    let py_arg = opts.python.as_ref().and_then(|p| p.to_str()).map(str::to_string);
    let mut args = vec!["paper-trade"];
    if let Some(p) = &py_arg {
        args.extend(["--python", p.as_str()]);
    }
    if !fincial(&mut log, "紙上交易", &args, Some(&out))
        && let Some(py) = &opts.python
    {
        step(&mut log, "紙上交易（Python 備案）", python(py, "ml/paper_trade.py", &opts.db), Some(&out));
    }

    // 個股拐點燈號與名單（Rust，crates/app/src/stockturn；data/stock_turning.json、chart_compare.json、預測對帳）。
    // 放在紙上交易之後：它讀紙上交易剛寫好的當天個股方向機率（data/stock_direction_today.json），否則會用到前一天的。
    // 2026-12-14 起用 Rust（和 ml/stock_turning.py 逐欄比對過，docs/RUST_MIGRATION.md）；Rust 失敗時改跑 Python 版
    let out = dir.join(format!("stock_turning_{today}.txt"));
    if !fincial(&mut log, "個股拐點燈號", &["stock-turning"], Some(&out)) {
        if let Some(py) = &opts.python {
            step(&mut log, "個股拐點燈號（Python 備案）", python(py, "ml/stock_turning.py", &opts.db), Some(&out));
        }
    }

    // 權證組合（權證組合頁籤）：證交所、櫃買中心的權證條件與收盤報價，需要網路（Rust，crates/app/src/warrantjob）。
    // 2026-12-15 起用 Rust（和 ml/warrants.py 用同一份資料、同一天連線抓的資料逐欄比對過，docs/RUST_MIGRATION.md）；
    // Rust 失敗時改跑 Python 版
    let out = dir.join(format!("warrants_{today}.txt"));
    if !fincial(&mut log, "權證組合", &["warrants"], Some(&out)) {
        if let Some(py) = &opts.python {
            step(&mut log, "權證組合（Python 備案）", python(py, "ml/warrants.py", &opts.db), Some(&out));
        }
    }

    // 實際結果檢討（預測對帳、燈號、紙上交易、權證和模型說的比較；docs/preregistration/live_review.md）：
    // 放在最後，才有當天全部的紀錄；正式檢討日的結果存進資料庫。2026-12-17 起用 Rust（crates/app/src/livereview.rs，
    // 和 ml/live_review.py 寫的檔逐位元組比對過）；Rust 失敗時改跑 Python 版
    let out = dir.join(format!("live_review_{today}.txt"));
    if !fincial(&mut log, "實際結果檢討", &["live-review"], Some(&out)) {
        if let Some(py) = &opts.python {
            step(&mut log, "實際結果檢討（Python 備案）", python(py, "ml/live_review.py", &opts.db), Some(&out));
        }
    }
    // 一致性檢查（同一件事在不同分頁的數字、連動的 ETF、資料日期、預測對帳記下的數字；data/consistency.json，
    // 「系統健康」顯示）：放在所有產生頁面數字的步驟之後；只檢查、不改數字。2026-12-17 起用 Rust（crates/app/src/consistency.rs，
    // 和 ml/consistency_check.py 寫出的檔除了執行時間以外一個位元組都一樣）；Rust 失敗時改跑 Python 版
    let out = dir.join(format!("consistency_{today}.txt"));
    if !fincial(&mut log, "一致性檢查", &["consistency-check"], Some(&out)) {
        if let Some(py) = &opts.python {
            step(&mut log, "一致性檢查（Python 備案）", python(py, "ml/consistency_check.py", &opts.db), Some(&out));
        }
    }
    // 每天記下、事後無法重做的實際紀錄，另存一份到 WSL 以外的資料夾（data/live_backup.json 設定；沒設定時略過）。
    // 2026-12-17 起用 Rust（crates/app/src/liverecord.rs，和 ml/export_live_record.py 存的內容逐列比對過）；Rust 失敗時改跑 Python 版
    if !fincial(&mut log, "備份實際紀錄", &["export-live-record"], None) {
        if let Some(py) = &opts.python {
            step(&mut log, "備份實際紀錄（Python 備案）", python(py, "ml/export_live_record.py", &opts.db), None);
        }
    }

    // 書庫的閉環：讀完排隊的書 → 自我測驗 → AI 核心（小神經網路）一代接一代 → 規則先登記再檢驗 → 學換個說法、
    // 重問以前問不到的（docs/LIBRARY.md）；在大腦重讀資料之前，大腦讀到的是這一輪的結果
    fincial(&mut log, "書庫閉環", &["library", "learn"], None);

    // 大腦重讀資料並學習（資料庫每個資料表、每個資料檔、實驗紀錄 → brain.json；「AI 對話」分頁使用）：
    // 放在所有產生頁面資料的步驟之後，學到的是當天最後的狀態
    fincial(&mut log, "大腦重讀資料", &["brain", "learn"], None);

    if let Some(h) = opts.holdings.as_deref().filter(|h| !h.trim().is_empty()) {
        let out = dir.join(format!("decision_{today}.txt"));
        let tv = opts.target_vol.to_string();
        fincial(&mut log, "決策建議", &["decide", "--holdings", h, "--target-vol", &tv], Some(&out));
    }

    if today.weekday() == Weekday::Mon {
        let out = dir.join(format!("risk_evaluation_{today}.txt"));
        fincial(&mut log, "紙上交易評估", &["evaluate"], Some(&out));
    }

    fincial(&mut log, "備份資料庫", &["backup"], None);

    log.save_status(false);
    if log.failed.is_empty() {
        log.line(&format!("===== 結束 {}（全部成功）", now()));
    } else {
        log.line(&format!("===== 結束 {}（失敗：{}）", now(), log.failed.join("、")));
    }
    Ok(())
}

/// 執行一步：stdout 寫到 `out`（或紀錄檔），stderr 寫到紀錄檔；失敗時記下並繼續。
fn step(log: &mut Log, name: &str, cmd: Command, out: Option<&Path>) -> bool {
    let started = now();
    let t0 = Instant::now();
    let ok = run_step(log, name, cmd, out);
    log.steps.push(serde_json::json!({ "name": name, "ok": ok, "started": started, "seconds": t0.elapsed().as_secs_f64().round() }));
    log.save_status(true);
    ok
}

fn run_step(log: &mut Log, name: &str, mut cmd: Command, out: Option<&Path>) -> bool {
    log.line(&format!("--- {name} {}", now()));
    let result = (|| -> Result<bool> {
        let stdout = match out {
            Some(p) => File::create(p)?,
            None => log.handle()?,
        };
        let status = cmd.stdin(Stdio::null()).stdout(stdout).stderr(log.handle()?).status()?;
        Ok(status.success())
    })();
    match result {
        Ok(true) => true,
        Ok(false) => {
            log.line(&format!("!!! {name} 失敗（繼續下一步）"));
            log.failed.push(name.to_string());
            false
        }
        Err(e) => {
            log.line(&format!("!!! {name} 無法執行：{e}（繼續下一步）"));
            log.failed.push(name.to_string());
            false
        }
    }
}

/// Python 子程序：資料庫路徑以 FINCIAL_DB 傳入（ml/ 的程式都讀這個環境變數）。
fn python(py: &Path, script: &str, db: &Path) -> Command {
    let mut cmd = Command::new(py);
    cmd.arg(script).env("FINCIAL_DB", db);
    cmd
}

fn now() -> String {
    chrono::Local::now().format("%F %T").to_string()
}

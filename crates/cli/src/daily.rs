//! `fincial daily`：每日更新（取代 bash 的 scripts/daily.sh，Windows 也能用）。
//!
//! 同步資料 → 重算特徵 → （必要時）以 Rust 重新訓練 → 風險報告（補上漏掉的交易日）→ 決策建議
//! → 紙上交易評估 →（週一）切日期重算（有沒有偷看未來）→ 備份。全部在 Rust 完成，每月重訓的模型也是
//! （2026-12-24 起不再需要 Python）。
//!
//! - 每一步以子程序執行本程式的其他指令：某一步失敗（例如額度用完）不會中斷，
//!   用已有的資料繼續產生報告，下次會自動補齊。
//! - 書庫閉環不讀股市資料的前段和同步同時跑（[`Early`]，2026-12-22）；其他步驟照順序一個接一個。
//! - 同一時間只會有一個在跑：`<資料目錄>/logs/daily.lock` 檔案鎖（與 `flock` 指令相容），
//!   拿不到時最多等 4 小時。
//! - 紀錄：`<資料目錄>/logs/daily_YYYY-MM-DD.log`；報告：`<資料目錄>/risk_report_YYYY-MM-DD.txt`。

use std::fs::{File, OpenOptions};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use chrono::{Datelike, Weekday};
use fincial_storage::{RiskStorage, SqliteStorage};

/// 模型的訓練資料超過這麼多天就重新訓練。
const RETRAIN_DAYS: i64 = 30;
const LOCK_WAIT: Duration = Duration::from_secs(4 * 3600);

pub struct Options {
    pub db: PathBuf,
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
    let command = |args: &[&str]| -> Command {
        let mut cmd = Command::new(&exe);
        cmd.arg("--db").arg(&db).args(args);
        if let Some(e) = opts.catch_up {
            cmd.env(fincial_data::finmind::SYNC_UNTIL_ENV, e.to_string());
        }
        cmd
    };
    // 執行本程式的子指令；stdout 寫到 `out`（預設為紀錄檔）
    let fincial = |log: &mut Log, name: &str, args: &[&str], out: Option<&Path>| -> bool { step(log, name, command(args), out) };

    // 書庫閉環的前段（讀排隊的書、出題考試、AI 核心演化，有跑的晚上約 40 分鐘）只讀書庫的檔案，和同步同時跑；
    // 讀當天股市資料的後段等到原本的位置才做
    let mut learning = None;
    if opts.skip_sync {
        log.line("--- 略過同步（--skip-sync）");
    } else {
        // RSS：教學文章先放進書庫，書庫閉環的前段就讀得到（docs/LIBRARY.md「每晚自動讀的 RSS」）
        fincial(&mut log, "讀 RSS", &["feeds", "read"], None);
        // 維基百科由每小時的排程慢慢讀（scripts/daily.sh），這裡只把新讀到的放進書庫
        fincial(&mut log, "維基百科放進書庫", &["wiki", "books"], None);
        // 讓預測更準的新資料（docs/DATA_SOURCES.md「每晚自動讀的新資料」）：個股期貨、大額交易人、注意股、處置股、集保，
        // 和只公布最新一天的官方表；只讀期交所、證交所、櫃買中心、集保結算所給程式用的公開介面和授權的檔
        fincial(&mut log, "讀個股期貨、注意股、處置股、集保", &["extra", "read"], None);
        learning = Early::start(&mut log, LEARN, command(&["library", "learn", "--hold"]), logs.join("library_learn.part"));
        fincial(&mut log, "同步大盤", &["sync", "market"], None);
        fincial(&mut log, "同步選股範圍個股", &["sync", "universe", "--current", "--wait"], None);
        if !store.watchlist()?.is_empty() {
            fincial(&mut log, "同步自選清單", &["sync", "watchlist", "--wait"], None);
        }
    }
    // 這個月的候選池決定後就不變（2026-12-22：每晚多存全市場日 K，後來補到的資料不讓名單在月中換人）
    let period = |s: &SqliteStorage| s.list_range().ok().and_then(|r| r.last().map(|m| m.rebalance_date));
    let before = period(store);
    fincial(&mut log, "更新選股範圍", &["universe", "--keep-current"], None);
    // 每月換範圍的那一晚（下個月第一個交易日）：範圍以外的股票平常只存日 K，新進來的約 15～25 檔，籌碼、本益比還停在很久以前，
    // 會被當成資料不齊、晚一天才進名單。馬上補齊（只補這幾檔，約 200～300 個請求），再重看一次；範圍決定了就不再變
    if !opts.skip_sync && before.is_some() && period(store) != before {
        fincial(&mut log, "換了新的範圍：補齊新進來的股票", &["sync", "universe", "--current", "--wait"], None);
        fincial(&mut log, "新進來的股票資料齊了沒", &["universe", "--keep-current"], None);
    }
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
        fincial(&mut log, "訓練", &["train", "--out", &spec_arg], None);
    }

    let report = dir.join(format!("risk_report_{today}.txt"));
    if fincial(&mut log, "風險報告", &["risk", "--catch-up"], Some(&report)) {
        log.line(&format!("--- 風險報告：{}", report.display()));
    }

    // AI 核心的個股波動（Rust，crates/app/src/stockvol_ai.rs；2026-12-15 檢驗通過、使用者選擇上線）：每次重新訓練、預測最新一天，
    // 寫入 risk_predictions（ai_vol_20）。個股線圖的灰色範圍用它，放在個股拐點燈號之前；失敗時灰色範圍改用風險模型
    fincial(&mut log, "AI 核心的波動", &["ai-vol"], None);

    // 大盤之後 20 天的漲跌幅度照選擇權價格修正（crates/app/src/marketvol；2026-12-26 考過）：接著風險報告的數字，
    // 放在拐點燈號（轉向的機會用它）之前；失敗或沒有選擇權行情時頁面用風險模型原本的
    fincial(&mut log, "大盤漲跌幅度（照選擇權價格）", &["market-vol"], None);

    // 形狀比對的圖庫（Rust，crates/app/src/shape.rs；頁面上個股一個月方向、四種走勢、比較圖用，ml/shape_analog.py 讀）：
    // 超過 30 天才重建，放在個股拐點燈號之前
    fincial(&mut log, "形狀比對圖庫", &["shape-library"], None);

    // 休市日（證交所公布的休市日＋過去實際沒有交易的平日）：換股日、持有天數與健康檢查使用；網路失敗時沿用上次的資料。
    fincial(&mut log, "更新休市日", &["market-calendar"], None);

    // 大漲、大跌預警（兩週後漲、跌超過 5%）：每 30 天重新訓練，沒過期就立刻結束。2026-12-24 起用 Rust
    // （crates/app/src/bigmove.rs；大跌和 ml/big_down.py 的數字比對過，docs/RUST_MIGRATION.md）
    fincial(&mut log, "大漲、大跌預警（每月重訓）", &["big-move", "--if-stale"], None);

    // 個股方向模型（跑贏加權指數、會漲的機會）：每 30 天重新檢驗、訓練，約 10 秒，結果記在 data/model_history.json。
    // 2026-12-24 起用 Rust（crates/app/src/paper/dirtrain.rs；和 ml/stock_direction.py 的數字比對過，docs/RUST_MIGRATION.md）
    fincial(&mut log, "個股方向模型（每月重訓）", &["stock-direction", "--if-stale"], None);
    // 大盤方向機率（操作建議頁使用；data/direction_today.json；crates/app/src/dirtoday.rs）：兩個邏輯迴歸和梯度提升樹
    // 每晚用全部已知結果的日子重新訓練
    fincial(&mut log, "大盤方向機率", &["direction-today"], None);
    // 照上線結果自動校正（docs/preregistration/live_calibration.md）：用到期的預測對帳算每一種機率要不要整體調高或調低，
    // 結果寫入 data/live_calibration.json。放在產生頁面機率的步驟（拐點燈號、紙上交易、個股拐點燈號）之前；
    // 失敗時這些步驟沿用前一次的結果（一致性檢查會提醒）
    fincial(&mut log, "自動校正（照上線結果）", &["live-calibration"], None);
    // 拐點燈號（價量、乖離、波動三模組與預警；結果寫入 data/turning_points.json，預警機率納入預測對帳）。
    let out = dir.join(format!("turning_points_{today}.txt"));
    fincial(&mut log, "拐點燈號", &["turning-points"], Some(&out));
    // 短期反彈（大跌之後）、漲多拉回（大漲之後）：每 30 天重新檢驗、訓練，約 20 秒。2026-12-24 起用 Rust
    // （crates/app/src/stockturn/rebound.rs；反彈和 ml/free_turning.py 的數字比對過，docs/RUST_MIGRATION.md）
    fincial(&mut log, "短期反彈、漲多拉回（每月重訓）", &["rebound", "--if-stale"], None);
    // 股票期貨流動性名單：每月換股日（到期後第一個交易日）才更新，其他日子立刻結束；讀每晚收好的期交所行情，不用連網
    fincial(&mut log, "股票期貨名單（每月換股日）", &["futures-list"], None);
    // 紙上交易（各策略版本的股票期貨名單、評估與汰換、操作建議頁的方向機率、預測對帳、週報；crates/app/src/paper）。
    // 每月第一次跑的時候重新訓練它的梯度提升樹（約 20 秒、0.3 GB；以前用 Python 要 43 秒、2.6 GB）
    let out = dir.join(format!("paper_report_{today}.txt"));
    fincial(&mut log, "紙上交易", &["paper-trade"], Some(&out));

    // 核心 AI 的排名（Rust，crates/app/src/stockrank/live.rs；2026-12-22 名單的檢驗通過，使用者決定「換成核心 AI」）：
    // 把成交金額前 300 名裡、資料齊全的約 270 檔由最看好排到最不看好（2026-12-23 起，使用者「直接換」，docs/preregistration/stock_range_300.md）。放在個股燈號之前：每檔一個月後上漲的機會和燈號照這個排名（docs/preregistration/stock_light_rank.md，
    // 名單和燈號同一把尺）；權證步驟（操作建議的做多、做空和對應的權證）也用它挑。平常幾秒鐘；1 月、7 月的第一個交易日重新訓練
    // （約 10 分鐘、2 GB，記憶體不夠時會等書庫閉環做完）。失敗時燈號和名單都先用最近 5 個交易日內的排名，再沒有就照以前的算法
    let out = dir.join(format!("stock_rank_{today}.txt"));
    fincial(&mut log, "核心 AI 的名單", &["stock-rank"], Some(&out));
    // 把個股排名和大盤的模型包成一個可以下載的檔（docs/MODEL_FILE.md）。只是複本：做不出來時留著昨天的，不影響任何預測
    fincial(&mut log, "股市預測模型檔", &["model", "make"], None);

    // 個股拐點燈號與名單（Rust，crates/app/src/stockturn；data/stock_turning.json、chart_compare.json、預測對帳）。
    // 放在紙上交易之後：它讀紙上交易剛寫好的當天個股方向機率（data/stock_direction_today.json），否則會用到前一天的。
    let out = dir.join(format!("stock_turning_{today}.txt"));
    fincial(&mut log, "個股拐點燈號", &["stock-turning"], Some(&out));

    // 權證組合（權證組合頁籤）：證交所、櫃買中心的權證條件與收盤報價，需要網路（crates/app/src/warrantjob）
    let out = dir.join(format!("warrants_{today}.txt"));
    fincial(&mut log, "權證組合", &["warrants"], Some(&out));

    // 實際結果檢討（預測對帳、燈號、紙上交易、權證和模型說的比較；docs/preregistration/live_review.md）：
    // 放在最後，才有當天全部的紀錄；正式檢討日的結果存進資料庫
    let out = dir.join(format!("live_review_{today}.txt"));
    fincial(&mut log, "實際結果檢討", &["live-review"], Some(&out));
    // 今天要做的事（買哪幾檔、幾股、多少錢，哪檔賣、哪檔留著；data/plan.json，網頁和 AI 對話用）：
    // 照抄前面算好的名單、機會、權證和實際成績，所以放在它們之後
    let out = dir.join(format!("plan_{today}.txt"));
    fincial(&mut log, "今天要做的事", &["plan"], Some(&out));
    // 一致性檢查（同一件事在不同分頁的數字、連動的 ETF、資料日期、預測對帳記下的數字；data/consistency.json，
    // 「系統健康」顯示）：放在所有產生頁面數字的步驟之後；只檢查、不改數字
    let out = dir.join(format!("consistency_{today}.txt"));
    fincial(&mut log, "一致性檢查", &["consistency-check"], Some(&out));
    // 「風險預測對帳」的成績單：網頁讀存好的，沒有存好的那天第一次打開要等 16 秒，所以每晚都算（2026-12-26 以前只有星期一）
    let out = dir.join(format!("risk_evaluation_{today}.txt"));
    fincial(&mut log, "紙上交易評估", &["evaluate"], Some(&out));
    // 每天記下、事後無法重做的實際紀錄，另存一份到 WSL 以外的資料夾（data/live_backup.json 設定；沒設定時略過）
    fincial(&mut log, "備份實際紀錄", &["export-live-record"], None);

    // 書庫的閉環：讀完排隊的書 → 自我測驗 → AI 核心（小神經網路）一代接一代 → 規則先登記再檢驗 → 學換個說法、
    // 重問以前問不到的（docs/LIBRARY.md）；在大腦重讀資料之前，大腦讀到的是這一輪的結果。
    // 前段在同步的時候就先開始了：這裡等它做完，再讓它做讀當天資料的後段；沒有提早開始的（--skip-sync、啟動失敗）在這裡一次做完
    match learning {
        Some(e) => e.finish(&mut log),
        None => fincial(&mut log, LEARN, &["library", "learn"], None),
    };

    // 大腦重讀資料並學習（資料庫每個資料表、每個資料檔、實驗紀錄 → brain.json；「AI 對話」分頁使用）：
    // 放在所有產生頁面資料的步驟之後，學到的是當天最後的狀態
    fincial(&mut log, "大腦重讀資料", &["brain", "learn"], None);

    if let Some(h) = opts.holdings.as_deref().filter(|h| !h.trim().is_empty()) {
        let out = dir.join(format!("decision_{today}.txt"));
        let tv = opts.target_vol.to_string();
        fincial(&mut log, "決策建議", &["decide", "--holdings", h, "--target-vol", &tv], Some(&out));
    }

    if today.weekday() == Weekday::Mon {
        // 隨機挑過去的日子，拿掉那天以後才知道的資料重算線索：有任何一個數字不一樣就算失敗（crates/app/src/cutoff.rs）
        fincial(&mut log, "沒有偷看未來的檢查（每週）", &["cutoff-check"], None);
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

/// 書庫閉環這一步的名稱
const LEARN: &str = "書庫閉環";
/// 每日更新寫這一行給提早開始的程式：當天的資料都寫好了，可以做後段
const GO: &str = "go";

/// 提早在背景開始的一步（2026-12-22，使用者說「先做同時跑」）。書庫閉環的前段只讀書庫的檔案，不讀股市資料，
/// 所以從同步開始就和其他步驟同時跑（低優先順序，不搶），結果和照順序跑一樣，有跑一圈的晚上不用排在最後面多等。
///
/// - 輸出先寫到自己的檔，做完再接進紀錄檔，不會和別的步驟混在一起。
/// - 做完前段就等著，[`Early::finish`] 送一行 `go` 才做後段。每日更新中途停了（管子斷了、沒有收到 `go`）就不做後段，
///   不會用只更新到一半的資料。
struct Early {
    name: &'static str,
    child: Child,
    out: PathBuf,
    started: String,
    t0: Instant,
}

impl Early {
    /// 在背景開始；開不起來時回傳 `None`，呼叫的人照原本的順序跑
    fn start(log: &mut Log, name: &'static str, mut cmd: Command, out: PathBuf) -> Option<Self> {
        let child = (|| -> Result<Child> {
            let file = File::create(&out)?;
            Ok(cmd.stdin(Stdio::piped()).stdout(file.try_clone()?).stderr(file).spawn()?)
        })();
        match child {
            Ok(child) => {
                log.line(&format!("--- {name}：前段先在背景開始，和同步同時跑 {}", now()));
                Some(Self { name, child, out, started: now(), t0: Instant::now() })
            }
            Err(e) => {
                log.line(&format!("--- {name}：不能提早開始（{e}），照原本的順序在後面跑"));
                None
            }
        }
    }

    /// 當天的資料都寫好了：讓它做後段、等它結束，輸出接進紀錄檔，記成一步
    fn finish(mut self, log: &mut Log) -> bool {
        log.line(&format!("--- {} {}（前段 {} 就開始了，和同步同時跑）", self.name, now(), self.started));
        if let Some(mut pipe) = self.child.stdin.take() {
            let _ = writeln!(pipe, "{GO}"); // 它已經結束（例如失敗）時寫不進去，看下面的結束代碼
        }
        let done = self.child.wait();
        let text = std::fs::read(&self.out).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let _ = log.file.write_all(text.as_bytes());
        let _ = std::fs::remove_file(&self.out);
        let ok = match done {
            Ok(s) if s.success() => true,
            Ok(_) => {
                log.line(&format!("!!! {} 失敗（繼續下一步）", self.name));
                false
            }
            Err(e) => {
                log.line(&format!("!!! {} 等不到結果：{e}（繼續下一步）", self.name));
                false
            }
        };
        if !ok {
            log.failed.push(self.name.to_string());
        }
        // 秒數不算中間等當天資料的時間；沒有做完的話用開始到現在
        let seconds = learn_seconds(&text).unwrap_or_else(|| self.t0.elapsed().as_secs_f64().round());
        log.steps.push(serde_json::json!({ "name": self.name, "ok": ok, "started": self.started, "seconds": seconds, "early": true }));
        log.save_status(true);
        ok
    }
}

/// 提早開始的程式做完前段後在這裡等：收到一行 `go` 回傳 true；管子斷了（每日更新中途停了）回傳 false
pub fn wait_for_go(input: &mut impl BufRead) -> bool {
    let mut line = String::new();
    input.read_line(&mut line).is_ok() && line.trim() == GO
}

/// 書庫閉環做完印的第一行。`waited` 是中間等當天資料的時間（提早開始的才有），不算在秒數裡
pub fn learn_done(total: Duration, memory_gb: Option<f64>, waited: Option<Duration>) -> String {
    let secs = total.saturating_sub(waited.unwrap_or_default()).as_secs_f64();
    let mem = memory_gb.map(|g| format!("，最多用 {g:.1} GB 記憶體")).unwrap_or_default();
    let held = waited.map(|w| format!("；中間等當天的股市資料 {:.0} 秒，不算在內", w.as_secs_f64())).unwrap_or_default();
    format!("{LEARN}完成（{secs:.0} 秒{mem}{held}）：")
}

/// 從 [`learn_done`] 印的那一行讀出秒數
fn learn_seconds(text: &str) -> Option<f64> {
    let rest = text.lines().find_map(|l| l.strip_prefix(&format!("{LEARN}完成（")))?;
    rest.split(" 秒").next()?.parse().ok()
}

fn now() -> String {
    chrono::Local::now().format("%F %T").to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_done_line_gives_back_the_worked_seconds() {
        let line = learn_done(Duration::from_secs(3700), Some(2.25), Some(Duration::from_secs(1300)));
        assert_eq!(line, "書庫閉環完成（2400 秒，最多用 2.2 GB 記憶體；中間等當天的股市資料 1300 秒，不算在內）：");
        assert_eq!(learn_seconds(&format!("前面的字\n{line}\n  自我測驗：…")), Some(2400.0));
        assert_eq!(learn_seconds(&learn_done(Duration::from_secs(21), None, None)), Some(21.0));
        assert_eq!(learn_seconds("Error: 書庫正在忙，請稍後再試"), None);
    }

    #[test]
    fn only_a_go_line_lets_the_second_half_run() {
        assert!(wait_for_go(&mut "go\n".as_bytes()));
        assert!(!wait_for_go(&mut "".as_bytes()), "管子斷了");
        assert!(!wait_for_go(&mut "停\n".as_bytes()));
    }

    #[cfg(unix)]
    fn log_in(dir: &Path) -> Log {
        std::fs::create_dir_all(dir).unwrap();
        Log {
            file: OpenOptions::new().create(true).append(true).open(dir.join("daily.log")).unwrap(),
            failed: Vec::new(),
            steps: Vec::new(),
            started: now(),
            status: dir.join("status.json"),
        }
    }

    #[cfg(unix)]
    fn sh(script: &str) -> Command {
        let mut cmd = Command::new("sh");
        cmd.args(["-c", script]);
        cmd
    }

    /// 前段和別的步驟同時跑；後段等到 go；輸出整段接在自己的標題下面
    #[cfg(unix)]
    #[test]
    fn an_early_step_runs_alongside_and_waits_for_go() {
        let dir = std::env::temp_dir().join(format!("fincial-early-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut log = log_in(&dir);
        let half = dir.join("half");
        let script = format!("touch '{}'; read x; [ \"$x\" = go ] && echo '書庫閉環完成（7 秒）：' && echo '  後段做了'", half.display());
        let e = Early::start(&mut log, LEARN, sh(&script), dir.join("part")).expect("開得起來");
        // 別的步驟看得到前段已經做完：真的是同時跑
        let wait = format!("for i in $(seq 100); do [ -f '{}' ] && echo 同步完成 && exit 0; sleep 0.05; done; exit 1", half.display());
        assert!(step(&mut log, "同步", sh(&wait), None));
        assert!(e.finish(&mut log));
        let text = std::fs::read_to_string(dir.join("daily.log")).unwrap();
        let at = |s: &str| text.find(s).unwrap_or_else(|| panic!("紀錄裡沒有「{s}」：{text}"));
        assert!(at("前段先在背景開始") < at("--- 同步 ") && at("同步完成") < at("就開始了") && at("就開始了") < at("後段做了"));
        assert_eq!(log.steps.iter().map(|s| s["name"].as_str().unwrap()).collect::<Vec<_>>(), ["同步", LEARN]);
        assert_eq!((&log.steps[1]["seconds"], &log.steps[1]["ok"], &log.steps[1]["early"]), (&7.0.into(), &true.into(), &true.into()));
        assert!(log.failed.is_empty() && !dir.join("part").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// 失敗照樣記下、繼續；開不起來就回傳 None；中途停了不做後段
    #[cfg(unix)]
    #[test]
    fn an_early_step_can_fail_or_be_dropped() {
        let dir = std::env::temp_dir().join(format!("fincial-early-fail-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let mut log = log_in(&dir);
        let e = Early::start(&mut log, LEARN, sh("echo 壞了 >&2; exit 3"), dir.join("part")).unwrap();
        assert!(!e.finish(&mut log));
        assert_eq!(log.failed, [LEARN]);
        assert_eq!(log.steps[0]["ok"], false);
        assert!(std::fs::read_to_string(dir.join("daily.log")).unwrap().contains("壞了\n!!! 書庫閉環 失敗"));
        assert!(Early::start(&mut log, LEARN, Command::new(dir.join("沒有這個程式")), dir.join("part")).is_none());
        // 每日更新中途停了：管子斷了，讀到的不是 go
        let seen = dir.join("seen");
        let e = Early::start(&mut log, LEARN, sh(&format!("read x; echo \"[$x]\" > '{}'", seen.display())), dir.join("part")).unwrap();
        drop(e);
        let text = (0..100).find_map(|_| {
            std::thread::sleep(Duration::from_millis(50));
            std::fs::read_to_string(&seen).ok().filter(|t| !t.is_empty())
        });
        assert_eq!(text.as_deref(), Some("[]\n"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

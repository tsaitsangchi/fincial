use std::path::PathBuf;

mod daily;
mod decide;
mod evaluate;
mod extra;
mod feeds;
mod model;
mod wiki;
mod risk;
mod serve;
mod think;
mod stocks;
mod train;
mod warrants;

use anyhow::{Context, Result, bail};
use chrono::{FixedOffset, NaiveDate, Utc};
use clap::{Parser, Subcommand};
use fincial_data::{FinMindClient, SyncReport, market, official, sync};
use fincial_storage::{SqliteStorage, Storage};

/// 台股資料與回測工具
#[derive(Parser)]
#[command(name = "fincial", version)]
struct Cli {
    /// SQLite 資料庫路徑
    #[arg(long, global = true, env = "FINCIAL_DB", default_value = "data/fincial.db")]
    db: PathBuf,

    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// 從 FinMind 同步資料到本機資料庫
    #[command(subcommand)]
    Sync(SyncCommand),
    /// 顯示某檔股票最近的日 K 與除權息紀錄
    Show {
        stock_id: String,
        /// 顯示最近幾個交易日
        #[arg(long, default_value_t = 10)]
        last: usize,
    },
    /// 列出大盤序列的筆數與日期範圍
    Series {
        /// 只顯示 series_id 含有此字串的序列，例如 inst、us:^GSPC
        filter: Option<String>,
    },
    /// 計算大盤特徵與未來 N 日報酬標籤，寫入資料庫（feature_values、labels 資料表）
    MarketFeatures {
        /// 要產生標籤的預測天數（交易日）
        #[arg(long, value_delimiter = ',', default_value = "1,5,10,20,40")]
        horizons: Vec<usize>,
        /// 另外匯出 CSV（以第一個預測天數為標籤），方便用試算表檢視
        #[arg(long)]
        csv: Option<PathBuf>,
    },
    /// 大盤之後 5 個交易日漲 ≥ 2%、盤整、跌 ≤ −2% 的機會（docs/preregistration/market_3way_5d.md）：
    /// 寫到資料庫旁的 market_next5.json、記進預測對帳，並對帳到期的預測
    MarketNext5 {
        /// 只印出結果，不寫檔、不記帳
        #[arg(long)]
        dry_run: bool,
        /// 輸出 JSON
        #[arg(long)]
        json: bool,
    },
    /// 建立每月的選股範圍：依過去成交金額選出候選池，資料完整的取前 N 名
    /// （需要先執行 sync all-prices；明細資料用 sync universe 補齊後再執行一次）
    Universe {
        /// 每月最終選出的股票數
        #[arg(long, default_value_t = fincial_features::universe::DEFAULT_SIZE)]
        size: usize,
        /// 候選池大小（多留的名額用來遞補資料不完整的股票）
        #[arg(long, default_value_t = fincial_features::universe::DEFAULT_POOL)]
        pool: usize,
        /// 平均成交金額的視窗（交易日）
        #[arg(long, default_value_t = fincial_features::universe::DEFAULT_WINDOW)]
        window: usize,
        /// 最近一期的候選池已經決定過就沿用（每晚用：名單不在月中換人）
        #[arg(long)]
        keep_current: bool,
    },
    /// 建立個股面板：選股範圍內每檔、每日的特徵與 10／20／40 日標籤（寫入 stock_panel 資料表）
    StockFeatures,
    /// 形狀比對的圖庫（頁面上個股一個月方向、四種走勢、比較圖用；crates/app/src/shape.rs）：寫到資料庫旁的
    /// shape_library.json／.bin，ml/shape_analog.py 讀。圖庫超過 30 天才重建（和以前 Python 的快取一樣）
    ShapeLibrary {
        /// 不管多新都重建
        #[arg(long)]
        force: bool,
        /// 只用這一天（含）以前的價格（預設全部）；圖庫的日期也記這一天
        #[arg(long)]
        as_of: Option<NaiveDate>,
        /// 「第幾天第一次轉向」用這一天（含）以前的價格（換成 Rust 時重現舊圖庫用；預設同 --as-of）
        #[arg(long)]
        t30_as_of: Option<NaiveDate>,
        /// 圖庫的日期（過 30 天重建；預設同 --as-of，沒有就是今天）
        #[arg(long)]
        built: Option<NaiveDate>,
        /// 寫到這個資料夾（預設：資料庫旁）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 個股轉折（頁面「個股燈號」：每檔的燈號、機會、比較圖、低檔區／高檔區名單、預測對帳；crates/app/src/stockturn）：
    /// 寫資料庫旁的 stock_turning.json、chart_compare.json，記預測對帳。ml/stock_turning.py 的 Rust 版
    StockTurning {
        /// 寫到這個資料夾（預設：資料庫旁）
        #[arg(long)]
        out: Option<PathBuf>,
        /// 不寫資料庫（預測對帳只算不記）
        #[arg(long)]
        dry_run: bool,
    },
    /// 權證組合（頁面的權證：跨式／勒式、方向型名單的權證、每檔股票的全部權證、紙上交易；crates/app/src/warrantjob）：
    /// 抓證交所、櫃買中心的資料，寫資料庫旁的 warrants_top.json、warrants_by_stock.json，記報價和紙上交易。ml/warrants.py 的 Rust 版
    Warrants {
        /// 沿用上次抓的報價重算機率（不連線、不動資料庫）
        #[arg(long, conflicts_with = "relist")]
        cached: bool,
        /// 重新查詢全部權證（重抓基本資料和官方收盤資料；不連即時報價、不動資料庫）
        #[arg(long)]
        relist: bool,
        /// 讀暫存和 stock_turning.json、寫結果的資料夾（預設：資料庫旁）
        #[arg(long)]
        dir: Option<PathBuf>,
        /// 不寫資料庫（報價、紙上交易只算不記）
        #[arg(long)]
        dry_run: bool,
        /// 檢查用：試跑時不管報價日期比資料新（要和 --dry-run、--dir 一起用）
        #[arg(long, hide = true, requires_all = ["dry_run", "dir"])]
        any_date: bool,
    },
    /// AI 核心的個股波動（風險模型加上神經網路的修正；docs/preregistration/stock_vol_ai_core.md 2026-12-15 通過，使用者選擇上線）：
    /// 用最新一天往前 25 個交易日以前的資料重新訓練，預測最新一天每一檔，寫入 risk_predictions（ai-vol-v1／ai_vol_20）。
    /// 個股線圖的灰色範圍用它；當天沒有就用風險模型
    AiVol {
        /// 只算不寫資料庫
        #[arg(long)]
        dry_run: bool,
        /// 資料庫已經有最新一天的也重算
        #[arg(long)]
        force: bool,
    },
    /// 大盤之後 20 個交易日的漲跌幅度：風險模型的數字照選擇權的價格修正（docs/preregistration/market_intraday_vol.md 問題 B，
    /// 2026-12-26 考過），寫 risk_predictions（opt_vol_20）和資料庫旁的 market_vol.json。原本的照樣記；
    /// 滿 120 個有結果的交易日、平均誤差比原本大，就自己換回原本的
    MarketVol {
        /// 只算不寫
        #[arg(long)]
        dry_run: bool,
        /// 核對用：照考試的做法從哪一年走到哪一年，只印平均誤差
        #[arg(long, num_args = 2, value_names = ["從", "到"])]
        walk: Option<Vec<i32>>,
    },
    /// 核心 AI 的名單（docs/preregistration/stock_rank_ai_core.md，2026-12-22 名單的檢驗通過、使用者決定「換成核心 AI」；
    /// 當晚加上提升樹，stock_rank_trees.md）：
    /// 把成交金額前 300 名裡、資料齊全的約 270 檔由最看好排到最不看好（2026-12-23 起，使用者「直接換」，stock_range_300.md；以前從選股範圍約 100 檔裡挑，
    /// 繼續在旁邊記），寫資料庫旁的 stock_rank.json，並記下每一檔的名次（20 個交易日後對答案）。
    /// 一年訓練兩次（1 月、7 月的第一個交易日，或模型檔不見時自動訓練，約 10 分鐘、2 GB 記憶體），平常每晚幾秒鐘
    StockRank {
        /// 讀寫 stock_rank.json 和模型檔的資料夾（預設：資料庫旁）
        #[arg(long)]
        dir: Option<PathBuf>,
        /// 只算、只印，不寫檔也不記資料庫（需要訓練時模型還是會存）
        #[arg(long)]
        dry_run: bool,
        /// 這半年的模型已經有了也重新訓練
        #[arg(long)]
        retrain: bool,
    },
    /// 每日風險報告：讀取 risk_models 的係數計算風險，寫入 risk_predictions
    Risk {
        /// 使用指定的模型版本（預設為最新訓練的版本）
        #[arg(long)]
        model_version: Option<String>,
        /// 指定交易日（預設為最新一天）
        #[arg(long)]
        date: Option<NaiveDate>,
        /// 先補上次預測之後漏掉的交易日（每日排程用）
        #[arg(long)]
        catch_up: bool,
        /// 以 JSON 輸出（給其他程式或 app 使用）
        #[arg(long)]
        json: bool,
    },
    /// 決策建議（不預測方向）：分散程度、每檔權重、整體風險與建議持股比例
    Decide {
        /// 目標年化波動（0.15 = 15%）
        #[arg(long, default_value_t = 0.15)]
        target_vol: f64,
        /// 自己的持股或候選股，逗號分隔（例如 2330,2454,3105）；不指定時以整個選股範圍示範
        #[arg(long, value_delimiter = ',')]
        holdings: Vec<String>,
        /// 以 JSON 輸出（給其他程式或 app 使用）
        #[arg(long)]
        json: bool,
    },
    /// 顯示資料庫各資料表筆數
    Status,
    /// 紙上交易評估：risk_predictions 的預測對照已實現的結果（每個模型版本分開）
    Evaluate {
        /// 以 JSON 輸出
        #[arg(long)]
        json: bool,
    },
    /// 訓練風險模型（大盤波動、極端行情、個股波動、極端漲跌）並寫入 risk_models
    Train {
        /// 只試算、不寫入資料庫
        #[arg(long)]
        dry_run: bool,
        /// 另外寫出模型規格與最新一天的預測（JSON，供 ml/train_parity.py 比對）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 每日更新：同步 → 特徵 → （必要時）重新訓練 → 風險報告 → 決策建議 → 備份（排程用，Windows 也適用）
    Daily {
        /// 對這些持股產生決策建議，逗號分隔
        #[arg(long, env = "FINCIAL_HOLDINGS")]
        holdings: Option<String>,
        /// 決策建議的目標年化波動
        #[arg(long, env = "FINCIAL_TARGET_VOL", default_value_t = 0.15)]
        target_vol: f64,
        /// 不從 FinMind 同步（只用已有資料重算）
        #[arg(long)]
        skip_sync: bool,
        /// 漏跑補跑（排程在開機後與每小時執行）：最近一個平日 22:30 的每日更新沒有開始或中途中斷時才執行，
        /// 而且同步只抓到那一天（不混入之後或盤中的資料）；不需要補跑時立即結束
        #[arg(long)]
        catch_up: bool,
        /// 只檢查是否需要補跑：需要時結束碼為 0，不需要時為 1（scripts/daily.sh 用來決定要不要編譯與執行）
        #[arg(long, requires = "catch_up")]
        check: bool,
    },
    /// 自選清單：選股範圍以外也要每天同步的股票或 ETF（例如 0050、00632R）
    #[command(subcommand)]
    Watch(WatchCommand),
    /// 大腦：重讀所有資料並學習（learn），或問它問題（ask）；用系統自己的數字回答，不用付費 AI
    #[command(subcommand)]
    Brain(BrainCommand),
    /// 書庫：放書進來（add）、讀書和自我改進的閉環（learn）、列出（list）、在書裡找（search）
    #[command(subcommand)]
    Library(LibraryCommand),
    /// RSS：讀公告、新聞、政策和教學文章（read）、列出每個來源讀的情形（list）
    #[command(subcommand)]
    Feeds(FeedsCommand),
    /// 維基百科：把投資、股市預測、AI 的條目讀進書庫（read）、列出讀到哪裡（list）
    #[command(subcommand)]
    Wiki(WikiCommand),
    /// 每晚自動讀可能讓個股預測更準的官方資料（個股期貨、大額交易人、注意股、處置股、集保）
    #[command(subcommand)]
    Extra(extra::ExtraCommand),
    /// 股市預測模型檔：包成一個檔（make）、看裡面有什麼（show）、用它預測（run）
    #[command(subcommand)]
    Model(model::ModelCommand),
    /// 股市預測每晚自己依最新資料再進化的那一層（docs/preregistration/stock_think_live.md）：第一次開始、看現況、要不要放進名單。
    /// 每晚的工作在 `fincial stock-rank` 裡一起做
    #[command(subcommand)]
    StockThink(think::ThinkCommand),
    /// 寫 Rust 程式（本機模型＋沙盒裡編譯）：確認考題（check）、照事先登記考試（bench）、寫一次（write）
    #[command(subcommand)]
    Coder(CoderCommand),
    /// 網頁版（iPhone／任何瀏覽器）：唯讀的今日風險、持股建議、紙上交易評估
    Serve {
        /// 監聽位址；給區域網路上的手機用時設為 0.0.0.0:8787（需要密碼）
        #[arg(long, default_value = "127.0.0.1:8787")]
        bind: String,
        /// 網頁密碼（綁定在本機以外的位址時必填）
        #[arg(long, env = "FINCIAL_WEB_PASSWORD", hide_env_values = true)]
        password: Option<String>,
    },
    /// 台股休市日（證交所公布的開休市日期＋過去實際沒有交易的平日；crates/app/src/calendar.rs）：
    /// 寫資料庫旁的 market_holidays.json，連不上時沿用上次的資料。ml/market_calendar.py 的 Rust 版
    MarketCalendar {
        /// 寫到這個檔（也從這個檔讀上次的資料；預設：資料庫旁的 market_holidays.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 實際結果檢討（docs/preregistration/live_review.md；crates/app/src/livereview.rs）：上線後的實際結果和模型說的比較，
    /// 寫資料庫旁的 live_review.json；正式檢討日的結果存進資料庫。ml/live_review.py 的 Rust 版
    LiveReview {
        /// 寫到這個檔（預設：資料庫旁的 live_review.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 大盤拐點燈號（crates/app/src/marketturn.rs；docs/preregistration/turning_point_light.md）：價量、乖離、波動三模組與預警，
    /// 寫資料庫旁的 turning_points.json，兩個預警機率記進預測對帳、燈號記進 light_log。ml/turning_points.py 的 Rust 版
    TurningPoints {
        /// 寫到這個檔（預設：資料庫旁的 turning_points.json）
        #[arg(long)]
        out: Option<PathBuf>,
        /// 不寫資料庫（只寫檔；比對用）
        #[arg(long)]
        no_record: bool,
    },
    /// 今天的大盤方向機率（10、20 日上漲機率；crates/app/src/dirtoday.rs，ml/direction_today.py 的 Rust 版）：
    /// 寫資料庫旁的 direction_today.json。梯度提升樹每晚重新訓練（Rust），存成 direction_gbdt_10.json、direction_gbdt_20.json
    DirectionToday {
        /// 寫到這個檔（預設：資料庫旁的 direction_today.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 大跌預警、大漲預警（大盤兩週後跌、漲超過 5% 的機會）的模型：檢驗並訓練，寫資料庫旁的 big_down_model.json、big_up_model.json
    BigMove {
        /// 30 天內訓練過的跳過（每日更新用）
        #[arg(long)]
        if_stale: bool,
        /// 只算一邊：down（大跌）或 up（大漲）；預設兩邊都算
        #[arg(long)]
        side: Option<String>,
    },
    /// 個股方向模型（跑贏加權指數、會漲的機會；一個月、5 日、10 日）：檢驗並訓練，寫 stock_direction_model.json
    /// （ml/stock_direction.py 的 Rust 版）
    StockDirection {
        /// 30 天內訓練過的跳過（每日更新用）
        #[arg(long)]
        if_stale: bool,
        /// 結果寫到這個資料夾（預設資料庫旁邊）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 短期反彈（大跌之後）和漲多拉回（大漲之後）的模型：檢驗並訓練，寫資料庫旁的 free_turning.json（ml/free_turning.py 的 Rust 版）
    Rebound {
        /// 30 天內訓練過的跳過（每日更新用）
        #[arg(long)]
        if_stale: bool,
        /// 結果寫到這個資料夾（預設資料庫旁邊）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 紙上交易（crates/app/src/paper）：依各策略版本的規則產生今天的股票期貨名單、評估已完成的部位、自動汰換，
    /// 算操作建議頁的方向機率與預測對帳，寫資料庫旁的 paper_trading.json、stock_direction_today.json 和當週的週報。
    /// ml/paper_trade.py 的 Rust 版（樹模型每月第一次跑的時候重新訓練，也是 Rust）
    PaperTrade {
        /// 只評估：不產生名單、不記錄今天的機率
        #[arg(long)]
        report: bool,
    },
    /// 沒有偷看未來的檢查（crates/app/src/cutoff.rs）：隨機挑過去的日子，拿掉那天以後才知道的資料，重算那天的線索，
    /// 和用全部資料算的逐個比；有任何一個數字不一樣就失敗。寫資料庫旁的 cutoff_check.json
    CutoffCheck {
        /// 大盤挑幾天
        #[arg(long, default_value_t = 60)]
        days: usize,
        /// 個股挑幾個例子（一檔一天算一個）
        #[arg(long, default_value_t = 600)]
        examples: usize,
        /// 同時用幾個執行緒
        #[arg(long, default_value_t = 6)]
        threads: usize,
    },
    /// 股票期貨流動性名單（crates/app/src/paper/futures.rs）：每月換股日算一次哪些股票的期貨成交夠多，寫資料庫旁的
    /// stock_futures_check.json 給紙上交易用；不是換股日就立刻結束。資料是每晚收的期交所行情，不用再抓
    FuturesList {
        /// 不管是不是換股日都算
        #[arg(long)]
        force: bool,
        /// 當作這一天來算（檢查用；沒寫就是今天）
        #[arg(long)]
        as_of: Option<chrono::NaiveDate>,
        /// 看最近幾天（日曆天）
        #[arg(long, default_value_t = fincial_app::paper::futures::LOOK_BACK)]
        days: u64,
        /// 寫到這個檔（預設：資料庫旁的 stock_futures_check.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 今天要做的事（crates/app/src/plan.rs）：照核心 AI 的名單，買哪幾檔、各買幾股；手上的哪檔賣、哪檔留著。
    /// 讀當晚算好的名單、機會、權證，寫資料庫旁的 plan.json（網頁、AI 對話用），再印出來
    Plan {
        /// 不重寫 plan.json，只印出來
        #[arg(long)]
        show: bool,
        /// 打算拿多少錢（元）；沒有給就用示範的金額
        #[arg(long, default_value_t = 0.0)]
        money: f64,
        /// 買幾檔（預設 10 檔）
        #[arg(long, default_value_t = 0)]
        count: usize,
        /// 股票 stock、漲才賺的權證 call、跌才賺的權證 put
        #[arg(long, default_value = "stock")]
        way: String,
        /// 不管風險，全部拿去買
        #[arg(long)]
        all: bool,
        /// 手上有的股票（用逗號分開）
        #[arg(long, value_delimiter = ',')]
        held: Vec<String>,
        /// 其中照名單買的
        #[arg(long, value_delimiter = ',')]
        listed: Vec<String>,
    },
    /// 一致性檢查（crates/app/src/consistency.rs）：同一件事在不同分頁的數字、連動的 ETF、資料日期、預測對帳記下的數字，
    /// 寫資料庫旁的 consistency.json（「系統健康」顯示）；只檢查、不改數字。ml/consistency_check.py 的 Rust 版
    ConsistencyCheck {
        /// 寫到這個檔（預設：資料庫旁的 consistency.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 上線後自動校正（docs/preregistration/live_calibration.md；crates/app/src/livecal.rs）：用到期的預測對帳看每一種機率
    /// 是不是整體偏高或偏低，寫資料庫旁的 live_calibration.json（產生頁面機率的步驟讀）。ml/live_calibration.py 的 Rust 版
    LiveCalibration {
        /// 寫到這個檔（預設：資料庫旁的 live_calibration.json）
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 備份實際紀錄（每天記下、事後無法重做的表；crates/app/src/liverecord.rs）：存一份 gzip 壓縮的 SQLite 到
    /// 資料庫旁 live_backup.json 設定的資料夾（沒有設定時略過）。ml/export_live_record.py 的 Rust 版
    ExportLiveRecord {
        /// 存到這個資料夾（預設照 live_backup.json）
        #[arg(long)]
        dir: Option<PathBuf>,
        /// 保留最近幾份（預設照 live_backup.json，沒寫是 7）
        #[arg(long)]
        keep: Option<usize>,
    },
    /// 備份資料庫：產生一致的快照、檢查完整性，只保留最近幾份（可在同步進行中執行）
    Backup {
        /// 備份目錄（預設為資料庫所在目錄下的 backups；建議放在另一顆硬碟或雲端同步資料夾）
        #[arg(long, env = "FINCIAL_BACKUP_DIR")]
        dir: Option<PathBuf>,
        /// 保留最近幾份
        #[arg(long, default_value_t = 3)]
        keep: usize,
    },
}

#[derive(Subcommand)]
enum BrainCommand {
    /// 重讀資料庫每個資料表、資料目錄裡每個 JSON 檔和實驗紀錄，學到的寫入資料庫旁的 brain.json（約 1 分鐘；每日更新最後會執行）
    Learn,
    /// 問大腦一個問題，例如：fincial brain ask 台積電怎麼樣
    Ask {
        #[arg(required = true)]
        question: Vec<String>,
        /// 上一題講到的股票（問「它」的時候用）
        #[arg(long)]
        stock: Option<String>,
        /// 以 JSON 輸出
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum CoderCommand {
    /// 確認 48 題的測試本身是對的：參考答案要通過、只有骨架的要不通過（不用模型）
    Check,
    /// 照 docs/preregistration/rust_writer.md 考一次（本機模型，要幾個小時）
    Bench {
        /// 這次考試的原因，記在紀錄裡；同一個原因中斷過會接著跑
        #[arg(long)]
        why: String,
        /// 換一個模型考（例如 qwen3:8b；紀錄另外存，不影響大腦上線用的）
        #[arg(long, default_value = fincial_app::coder::MODEL)]
        model: String,
    },
    /// 用上線的配方寫一次（還沒考過用基準配方），例如：fincial coder write 寫一個函式把字串反轉
    Write {
        #[arg(required = true)]
        ask: Vec<String>,
    },
}

#[derive(Subcommand)]
enum FeedsCommand {
    /// 讀一次（每日更新會執行）：新的存進資料庫旁的 feeds.db，教學文章放進書庫
    Read {
        /// 只讀「只留最近半天」的公告和新聞（每小時的排程用；不動書庫）
        #[arg(long)]
        hourly: bool,
    },
    /// 列出每個來源讀的情形
    List,
    /// 從讀過的文章裡找大家推薦的網站，合格的加進每晚讀的清單（每小時的排程會看，一週找一次）
    Scout {
        /// 還沒滿一週也找
        #[arg(long)]
        force: bool,
    },
    /// 不要讀自己找到的某一個網站（給代號；`feeds list` 看得到）
    Drop { key: String },
}

#[derive(Subcommand)]
enum WikiCommand {
    /// 接著上次讀到的地方讀，存進資料庫旁的 wiki.db（每小時的排程會執行）；沒有該讀的就馬上結束。
    /// 每 6.5 秒問一次（維基百科規定一分鐘最多 10 次）
    Read {
        /// 最多讀幾分鐘
        #[arg(long, default_value_t = 8)]
        minutes: u64,
    },
    /// 讀到的條目合成書放進書庫（每日更新會執行）；沒有新的就不動
    Books,
    /// 列出讀到哪裡
    List,
}

#[derive(Subcommand)]
enum LibraryCommand {
    /// 把檔案放進書庫排隊（複製一份，原檔不動），例如：fincial library add 書.pdf
    Add {
        #[arg(required = true)]
        files: Vec<PathBuf>,
    },
    /// 讀完排隊的書，跑一輪閉環：自我測驗、AI 核心（小神經網路）、規則檢驗、換個說法、重問以前問不到的（每日更新會執行）
    Learn {
        /// 這一圈的原因，記在每一輪的紀錄裡（每晚的工作不用給，預設「每晚」）
        #[arg(long, default_value = "每晚")]
        why: String,
        /// 分兩段跑（每日更新用，前段和同步同時跑）：不讀股市資料的部分先做；標準輸入收到一行 go，才做規則檢驗、重問和大腦考題
        #[arg(long, hide = true)]
        hold: bool,
    },
    /// 懂意思：老師（本機的小模型）接著讀還沒讀過的段落，再出幾題白話題，做完就關掉（每晚更新以後執行）
    Mind {
        /// 最多讀幾分鐘
        #[arg(long, default_value_t = 60)]
        minutes: u64,
        /// 最多花幾分鐘出題
        #[arg(long, default_value_t = 10)]
        questions: u64,
        /// 不開盤的日子才讀，一直讀到下一個開盤日之前（每小時的排程用；有開盤、已經在讀、全部讀完都馬上結束）
        #[arg(long)]
        weekend: bool,
    },
    /// 列出書庫
    List,
    /// 在書庫的書裡找，例如：fincial library search 安全邊際
    Search {
        #[arg(required = true)]
        q: Vec<String>,
    },
}

#[derive(Subcommand)]
enum WatchCommand {
    /// 加入自選清單（每日排程會同步它們的日 K 與除權息）
    Add {
        #[arg(required = true)]
        stock_ids: Vec<String>,
    },
    /// 從自選清單移除
    Remove { stock_id: String },
    /// 列出自選清單
    List,
}

#[derive(Subcommand)]
enum SyncCommand {
    /// 證券基本資料與下市名單（全量）
    Securities,
    /// 指定股票的日 K 與除權息結果（增量）
    Stock {
        /// 股票代號，可多個，例如 0050 2330
        #[arg(required = true)]
        stock_ids: Vec<String>,
        /// 第一次同步時的起始日
        #[arg(long, default_value = "1990-01-01")]
        start: NaiveDate,
    },
    /// 判斷大盤多空用的資料：加權與櫃買指數、報酬指數、法人、融資融券、
    /// 台指期籌碼、美股、匯率（增量）
    Market {
        /// 第一次同步時的起始日
        #[arg(long, default_value = "2000-01-01")]
        start: NaiveDate,
    },
    /// 所有上市櫃普通股（含已下市）的日 K，用來建立流動性選股範圍（約 2,800 次請求）
    AllPrices {
        #[arg(long, default_value = stocks::DEFAULT_START)]
        start: NaiveDate,
        /// 額度用完時等待後自動繼續，而不是停止
        #[arg(long)]
        wait: bool,
    },
    /// 台指選擇權與台指期的每日加總（成交量、未平倉量、近月收盤），一次一個月
    Options {
        #[arg(long, default_value = "2005-01-01")]
        start: NaiveDate,
        /// 額度用完時等待後自動繼續
        #[arg(long)]
        wait: bool,
    },
    /// 自選清單（fincial watch add）的日 K、除權息、法人、融資融券、減資（增量）
    Watchlist {
        /// 第一次同步時的起始日
        #[arg(long, default_value = "2010-01-01")]
        start: NaiveDate,
        /// 額度用完時等待後繼續
        #[arg(long)]
        wait: bool,
    },
    /// 候選池股票的除權息、法人、融資融券、本益比、月營收、減資、外資持股，以及全市場分割
    Universe {
        /// 只同步最新一期選股範圍（每日更新用，含日 K）；預設為歷史上曾入選的全部股票
        #[arg(long)]
        current: bool,
        /// 只同步某一種資料：dividend、institutional、margin、valuation、revenue、
        /// capital-reduction、shareholding、price
        #[arg(long)]
        only: Option<String>,
        #[arg(long, default_value = stocks::DEFAULT_START)]
        start: NaiveDate,
        /// 額度用完時等待後自動繼續，而不是停止
        #[arg(long)]
        wait: bool,
        /// 不用證交所、櫃買中心的全市場表格，全部向 FinMind 逐檔抓（2026-12-21 以前的做法）
        #[arg(long)]
        finmind_only: bool,
    },
    /// 傍晚先向 FinMind 拿官方沒有授權全市場表格的每日資料（借券成交、上市的法人／外資持股／借券賣出餘額、當沖），晚上的更新不用等額度。
    /// 每小時的排程叫（scripts/daily.sh）；不是交易日、還沒到時間、都拿完了，馬上結束
    Evening,
}

/// 形狀比對的圖庫（`fincial shape-library`）
fn market_vol(db: &std::path::Path, dry_run: bool, walk: Option<&[i32]>) -> Result<()> {
    use fincial_app::marketvol as mv;
    let dir = db.parent().context("資料庫沒有資料夾")?;
    if let Some(&[from, to]) = walk {
        let (n, old, new) = mv::Book::load(db, dir)?.walk(from, to);
        println!("{from}～{to} 年 {n} 天：平均誤差 原本 {old:.5} → 修正後 {new:.5}（{:+.2}%）", 100.0 * (new / old - 1.0));
        let book = mv::Book::load(db, dir)?;
        for (name, fixed) in [("原本的", false), ("修正後", true)] {
            println!("  {name}範圍：{}", book.seen(from, fixed).text());
        }
        return Ok(());
    }
    let t = mv::run(db, dir, &extra::now().1, dry_run)?;
    let month = |v: f64| 100.0 * v * (mv::DAYS as f64 / mv::YEAR).sqrt();
    println!(
        "大盤之後 {} 個交易日的漲跌幅度（資料到 {}）：原本一個月上下約 {:.1}%，照選擇權價格修正後 {:.1}%（年化 {:.1}% → {:.1}%）",
        mv::DAYS, t.as_of, month(t.old), month(t.new), 100.0 * t.old, 100.0 * t.new
    );
    match t.market {
        Some([a, b]) => println!("  選擇權的價格認為：之後 5 天年化 {:.1}%、20 天年化 {:.1}%{}", 100.0 * a, 100.0 * b, if t.fresh { "" } else { "（沿用前幾天的行情）" }),
        None => println!("  沒有最近幾天的選擇權行情，今天用原本的數字"),
    }
    println!("  修正用 {} 年以前的 {} 天學（到 {}）；上線後對過 {} 天的答案{}", t.year, t.learned, t.through, t.judged.days, if t.on { "" } else { "，比原本差，已換回原本的" });
    println!("  {}", t.seen.text());
    if let (Some([_, price]), Some(p)) = (t.market, t.premium) {
        println!("  {}", p.text(price, if t.on { t.new } else { t.old }));
    }
    Ok(())
}

fn ai_vol(store: &mut SqliteStorage, db: &std::path::Path, dry_run: bool, force: bool) -> Result<()> {
    use fincial_app::stockvol_ai as sv;
    let t0 = std::time::Instant::now();
    let d = sv::load(db)?;
    let Some(last) = d.date.last().copied() else { anyhow::bail!("沒有個股面板") };
    if !force && sv::has_live(db, last)? {
        println!("AI 核心的波動：{last} 已經算過了（--force 重算）");
        return Ok(());
    }
    let live = sv::live(&d).context("最新一天的資料不夠，算不出 AI 核心的波動")?;
    let rows: Vec<fincial_core::RiskPrediction> = live
        .rows
        .iter()
        .map(|(sid, _, v)| fincial_core::RiskPrediction {
            date: live.date,
            scope: "stock".into(),
            id: sid.clone(),
            metric: sv::LIVE_METRIC.into(),
            value: *v,
            model_version: sv::LIVE_VERSION.into(),
        })
        .collect();
    let mut ratio: Vec<f64> = live.rows.iter().map(|(_, r, a)| a / r - 1.0).collect();
    ratio.sort_by(f64::total_cmp);
    let med = ratio.get(ratio.len() / 2).copied().unwrap_or(f64::NAN);
    if !dry_run {
        fincial_storage::RiskStorage::upsert_risk_predictions(store, &rows)?;
    }
    println!(
        "AI 核心的波動：{}，{} 檔（直線訓練 {} 列、神經網路 {} 列），比風險模型同一天重算的寬 {:+.1}%（中位數）；{}{:.0} 秒",
        live.date,
        rows.len(),
        live.n_line,
        live.n_nn,
        med * 100.0,
        if dry_run { "只算不寫；" } else { "" },
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn stock_rank(db: &std::path::Path, dir: Option<PathBuf>, dry_run: bool, retrain: bool) -> Result<()> {
    use fincial_app::stockrank::live;
    let t0 = std::time::Instant::now();
    let o = live::Opts {
        dir: dir.unwrap_or_else(|| daily::data_dir(db)),
        dry_run,
        retrain,
        // 留兩個執行緒給網站和同時在跑的書庫閉環
        threads: std::thread::available_parallelism().map_or(2, |n| n.get().saturating_sub(2)).max(1),
        now: Utc::now().with_timezone(&FixedOffset::east_opt(8 * 3600).expect("固定時區")).naive_local(),
    };
    let r = live::run(db, &o, &|s: &str| println!("{s}"))?;
    live::report(&r).iter().for_each(|l| println!("{l}"));
    println!("核心 AI 的名單：{:.0} 秒", t0.elapsed().as_secs_f64());
    Ok(())
}

fn stock_turning(db: &std::path::Path, out: Option<PathBuf>, dry_run: bool) -> Result<()> {
    use fincial_app::stockturn;
    let t0 = std::time::Instant::now();
    let r = stockturn::run(db, &stockturn::Opts { out, dry_run, today: Some(taiwan_today()) })?;
    for line in &r.lines {
        println!("{line}");
    }
    println!("個股轉折：{}，{} 檔，{:.0} 秒", r.as_of, r.universe, t0.elapsed().as_secs_f64());
    Ok(())
}

fn shape_library(
    db: &std::path::Path,
    force: bool,
    as_of: Option<NaiveDate>,
    t30_as_of: Option<NaiveDate>,
    built: Option<NaiveDate>,
    out: Option<PathBuf>,
) -> Result<()> {
    use fincial_app::shape;
    let dir = out.unwrap_or_else(|| db.parent().map_or_else(|| PathBuf::from("."), PathBuf::from));
    let today = taiwan_today();
    if !force
        && let Some(b) = shape::library_built(&dir)
    {
        let age = (today - b).num_days();
        if age <= shape::LIB_MAX_AGE {
            println!("形狀比對圖庫還新（{b} 建的，{age} 天前），不重建");
            return Ok(());
        }
    }
    let t0 = std::time::Instant::now();
    let mut rows = shape::library_rows(shape::build_as_of(db, as_of)?);
    if let Some(d) = t30_as_of {
        let t30: std::collections::HashMap<(NaiveDate, String), f64> =
            shape::build_as_of(db, Some(d))?.into_iter().map(|s| ((s.date, s.sid), s.t30)).collect();
        for r in &mut rows {
            r.t30 = t30.get(&(r.date, r.sid.clone())).copied().unwrap_or(f64::NAN);
        }
    }
    let built = built.or(as_of).unwrap_or(today);
    shape::write_library(&dir, built, &rows)?;
    let stocks = rows.iter().map(|r| r.sid.as_str()).collect::<std::collections::HashSet<_>>().len();
    let (first, last) = (rows.first().map(|r| r.date), rows.last().map(|r| r.date));
    println!(
        "形狀比對圖庫（Rust）：{} 個例子、{stocks} 檔（{}～{}），圖庫日期 {built}，{:.0} 秒，寫到 {}",
        rows.len(),
        first.map_or("—".into(), |d| d.to_string()),
        last.map_or("—".into(), |d| d.to_string()),
        t0.elapsed().as_secs_f64(),
        dir.display()
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    quiet_when_output_is_cut();
    // 書庫載入、建索引後空出來的記憶體要還給系統（2026-12-16，見 library::tune_memory）
    fincial_app::library::tune_memory();
    let cli = Cli::parse();
    let mut store = SqliteStorage::open(&cli.db)
        .with_context(|| format!("無法開啟資料庫 {}", cli.db.display()))?;

    match cli.command {
        Command::Sync(cmd) => {
            let client = FinMindClient::from_env()?;
            if !client.has_token() {
                eprintln!("提示：未設定 FINMIND_TOKEN，使用免登入額度。");
            }
            match cmd {
                SyncCommand::Securities => {
                    let (n, m) = sync::sync_securities(&client, &mut store).await?;
                    println!("證券基本資料 {n} 檔，下市紀錄 {m} 筆");
                }
                SyncCommand::Stock { stock_ids, start } => {
                    let today = taiwan_today();
                    for id in &stock_ids {
                        let bars =
                            sync::sync_daily_bars(&client, &mut store, id, start, today).await?;
                        print_report("日 K", &bars);
                        let divs =
                            sync::sync_dividend_events(&client, &mut store, id, start, today)
                                .await?;
                        print_report("除權息", &divs);
                    }
                }
                SyncCommand::Market { start } => sync_market(&client, &mut store, start).await?,
                SyncCommand::AllPrices { start, wait } => {
                    stocks::sync_all_prices(&client, &mut store, start, taiwan_today(), wait).await?
                }
                SyncCommand::Evening => {
                    let start = stocks::DEFAULT_START.parse().expect("固定的日期");
                    stocks::sync_evening(&client, &mut store, start, &daily::data_dir(&cli.db)).await?
                }
                SyncCommand::Universe { current, only, start, wait, finmind_only } => {
                    let dir = daily::data_dir(&cli.db);
                    stocks::sync_universe(&client, &mut store, current, only.as_deref(), start, taiwan_today(), wait, !finmind_only, &dir)
                        .await?
                }
                SyncCommand::Watchlist { start, wait } => stocks::sync_watchlist(&client, &mut store, start, taiwan_today(), wait).await?,
                SyncCommand::Options { start, wait } => stocks::sync_options(&client, &mut store, start, taiwan_today(), wait).await?,
            }
        }
        Command::Universe { size, pool, window, keep_current } => stocks::build_universe(&mut store, size, pool, window, keep_current)?,
        Command::StockFeatures => stocks::build_stock_panel(&mut store)?,
        Command::ShapeLibrary { force, as_of, t30_as_of, built, out } => shape_library(&cli.db, force, as_of, t30_as_of, built, out)?,
        Command::StockTurning { out, dry_run } => stock_turning(&cli.db, out, dry_run)?,
        Command::AiVol { dry_run, force } => ai_vol(&mut store, &cli.db, dry_run, force)?,
        Command::MarketVol { dry_run, walk } => market_vol(&cli.db, dry_run, walk.as_deref())?,
        Command::StockRank { dir, dry_run, retrain } => stock_rank(&cli.db, dir, dry_run, retrain)?,
        Command::Warrants { cached, relist, dir, dry_run, any_date } => warrants::run(&cli.db, cached, relist, dir, dry_run, any_date).await?,
        Command::Risk { model_version, date, catch_up, json } => risk::report(&mut store, model_version.as_deref(), date, catch_up, json)?,
        Command::Decide { target_vol, holdings, json } => decide::report(&store, target_vol, &holdings, json)?,
        Command::MarketFeatures { horizons, csv } => market_features(&mut store, &horizons, csv.as_deref())?,
        Command::MarketNext5 { dry_run, json } => market_next5(&mut store, &cli.db, dry_run, json)?,
        Command::Series { filter } => {
            let catalog = store.series_catalog()?;
            let shown: Vec<_> = catalog
                .iter()
                .filter(|s| filter.as_deref().is_none_or(|f| s.series_id.contains(f)))
                .collect();
            for s in &shown {
                println!("{:<62} {:>6} 筆  {} ~ {}", s.series_id, s.count, s.first, s.last);
            }
            println!("共 {} 條序列", shown.len());
        }
        Command::Show { stock_id, last } => show(&store, &stock_id, last)?,
        Command::MarketCalendar { out } => market_calendar(&store, &cli.db, out).await?,
        Command::ExportLiveRecord { dir, keep } => export_live_record(&cli.db, dir, keep)?,
        Command::LiveCalibration { out } => live_calibration(&cli.db, out)?,
        Command::TurningPoints { out, no_record } => {
            let dir = daily::data_dir(&cli.db);
            let out = out.unwrap_or_else(|| dir.join(fincial_app::marketturn::FILE));
            let (_, lines) = fincial_app::marketturn::run(&cli.db, &dir, &out, !no_record)?;
            for line in lines {
                println!("{line}");
            }
        }
        Command::DirectionToday { out } => {
            let dir = daily::data_dir(&cli.db);
            let out = out.unwrap_or_else(|| dir.join(fincial_app::dirtoday::FILE));
            let (_, lines) = fincial_app::dirtoday::run(&cli.db, &dir, &out)?;
            for line in lines {
                println!("{line}");
            }
        }
        Command::BigMove { if_stale, side } => {
            use fincial_app::bigmove::{Side, run};
            let sides: &[Side] = match side.as_deref() {
                None => &[Side::Down, Side::Up],
                Some("down") => &[Side::Down],
                Some("up") => &[Side::Up],
                Some(x) => anyhow::bail!("--side 只能是 down 或 up，不是「{x}」"),
            };
            for line in run(&cli.db, &daily::data_dir(&cli.db), sides, taiwan_today(), if_stale)? {
                println!("{line}");
            }
        }
        Command::StockDirection { if_stale, out } => {
            use fincial_app::paper::dirtrain;
            let dir = daily::data_dir(&cli.db);
            match dirtrain::train(&cli.db, &dir, out.as_deref().unwrap_or(&dir), taiwan_today(), if_stale)? {
                None => println!("個股方向模型在 {} 天內訓練過，略過", dirtrain::RETRAIN_DAYS),
                Some(j) => dirtrain::lines(&j).iter().for_each(|l| println!("{l}")),
            }
        }
        Command::Rebound { if_stale, out } => {
            use fincial_app::stockturn::rebound::{self, Side};
            match rebound::train(&cli.db, &out.unwrap_or_else(|| daily::data_dir(&cli.db)), taiwan_today(), if_stale)? {
                None => println!("短期反彈、漲多拉回的模型在 {} 天內訓練過，略過", rebound::RETRAIN_DAYS),
                Some(all) => [Side::Rebound, Side::Pullback].iter().for_each(|s| println!("{}", rebound::line(&all, *s))),
            }
        }
        Command::CutoffCheck { days, examples, threads } => {
            use fincial_app::cutoff;
            let r = cutoff::run(&cli.db, taiwan_today(), days, examples, threads)?;
            println!("{}", cutoff::say(&r));
            r.examples.iter().for_each(|x| println!("  {x}"));
            std::fs::write(daily::data_dir(&cli.db).join(cutoff::FILE), serde_json::to_vec_pretty(&r)?)?;
            anyhow::ensure!(r.different == 0, "有線索會偷看未來");
        }
        Command::FuturesList { force, as_of, days, out } => extra::futures_list(&daily::data_dir(&cli.db), &cli.db, force, as_of, days, out)?,
        Command::PaperTrade { report } => {
            let dir = daily::data_dir(&cli.db);
            let lines = fincial_app::paper::run(&cli.db, &dir, &fincial_app::paper::Opts { report })?;
            for line in lines {
                println!("{line}");
            }
        }
        Command::Plan { show, money, count, way, all, held, listed } => {
            use fincial_app::plan;
            let dir = daily::data_dir(&cli.db);
            let p = if show {
                plan::Plan::read(&dir)?.with_context(|| format!("還沒有 {}：先執行一次 fincial plan", dir.join(plan::PLAN_FILE).display()))?
            } else {
                plan::make(&SqliteStorage::open(&cli.db)?, &cli.db, &dir)?
            };
            let way = match way.as_str() {
                "stock" => plan::Way::Stock,
                "call" => plan::Way::Call,
                "put" => plan::Way::Put,
                other => bail!("--way 只能是 stock、call、put，不是「{other}」"),
            };
            let ask = plan::Ask { money, count, way, all, held, listed, legs: Vec::new() };
            for line in plan::report(&plan::todo(&p, &ask, plan::now())) {
                println!("{line}");
            }
        }
        Command::ConsistencyCheck { out } => {
            let dir = daily::data_dir(&cli.db);
            let out = out.unwrap_or_else(|| dir.join(fincial_app::consistency::FILE));
            let res = fincial_app::consistency::run(&cli.db, &dir, &out)?;
            for line in fincial_app::consistency::report(&res) {
                println!("{line}");
            }
        }
        Command::LiveReview { out } => {
            let dir = daily::data_dir(&cli.db);
            let out = out.unwrap_or_else(|| dir.join(fincial_app::livereview::FILE));
            let review = fincial_app::livereview::run(&cli.db, &dir, &out)?;
            for line in fincial_app::livereview::report(&review) {
                println!("{line}");
            }
        }
        Command::Backup { dir, keep } => {
            let dir = dir.unwrap_or_else(|| daily::data_dir(&cli.db).join("backups"));
            backup(&store, &daily::data_dir(&cli.db), &dir, keep)?
        }
        Command::Brain(cmd) => brain(&store, &cli.db, cmd)?,
        Command::Library(cmd) => library(&store, &cli.db, cmd)?,
        Command::Feeds(cmd) => {
            let dir = daily::data_dir(&cli.db);
            match cmd {
                FeedsCommand::Read { hourly } => feeds::read(&dir, &cli.db, hourly).await?,
                FeedsCommand::List => feeds::list(&dir, &cli.db)?,
                FeedsCommand::Scout { force } => feeds::find_sites(&dir, force).await?,
                FeedsCommand::Drop { key } => feeds::drop_site(&dir, &key)?,
            }
        }
        Command::Extra(cmd) => extra::run(cmd, &daily::data_dir(&cli.db), &cli.db).await?,
        Command::Wiki(cmd) => {
            let dir = daily::data_dir(&cli.db);
            match cmd {
                WikiCommand::Read { minutes } => wiki::read(&dir, minutes).await?,
                WikiCommand::Books => wiki::books(&dir)?,
                WikiCommand::List => wiki::list(&dir)?,
            }
        }
        Command::Model(cmd) => model::run(&cli.db, &daily::data_dir(&cli.db), cmd)?,
        Command::StockThink(cmd) => think::run(&cli.db, &daily::data_dir(&cli.db), cmd)?,
        Command::Coder(cmd) => coder(&cli.db, cmd)?,
        Command::Watch(cmd) => match cmd {
            WatchCommand::Add { stock_ids } => {
                for id in &stock_ids {
                    if store.security(id)?.is_none() {
                        eprintln!("提示：證券清單裡沒有 {id}，請確認代號（或先執行 fincial sync securities）");
                    }
                }
                let n = store.watch_add(&stock_ids)?;
                println!("新增 {n} 檔；自選清單：{}", store.watchlist()?.join("、"));
                println!("每日排程會同步它們的資料；要立刻同步：fincial sync stock {}", stock_ids.join(" "));
            }
            WatchCommand::Remove { stock_id } => {
                let removed = store.watch_remove(&stock_id)?;
                println!("{}；自選清單：{}", if removed { "已移除" } else { "清單中沒有這檔" }, store.watchlist()?.join("、"));
            }
            WatchCommand::List => {
                let list = store.watchlist()?;
                if list.is_empty() {
                    println!("自選清單是空的（fincial watch add 00632R 加入）");
                }
                for id in list {
                    let name = store.security(&id)?.map(|s| s.name).unwrap_or_default();
                    let last = store.daily_bars(&id, None, None)?.last().map(|b| b.date.to_string()).unwrap_or_else(|| "尚無資料".into());
                    println!("{id:<8} {name:<12} 日 K 到 {last}");
                }
            }
        },
        Command::Serve { bind, password } => serve::run(serve::Config { db: cli.db.clone(), password }, &bind)?,
        Command::Evaluate { json } => evaluate::report(&store, &daily::data_dir(&cli.db), json)?,
        Command::Train { dry_run, out } => train::run(&mut store, dry_run, out.as_deref())?,
        Command::Daily { holdings, target_vol, skip_sync, catch_up, check } => {
            let missed = if catch_up { fincial_app::missed_daily(&daily::data_dir(&cli.db)) } else { None };
            if check {
                std::process::exit(if missed.is_some() { 0 } else { 1 });
            }
            if catch_up && missed.is_none() {
                println!("不需要補跑：最近一次排程的每日更新已經開始過");
                return Ok(());
            }
            let opts = daily::Options { db: cli.db.clone(), holdings, target_vol, skip_sync, catch_up: missed };
            daily::run(&store, &opts)?
        }
        Command::Status => {
            let s = store.stats()?;
            println!("資料庫：{}", cli.db.display());
            println!("  證券基本資料 {:>10}", s.securities);
            println!("  下市紀錄     {:>10}", s.delistings);
            println!("  日 K         {:>10}", s.daily_bars);
            println!("  除權息       {:>10}", s.dividend_events);
            println!("  大盤序列點   {:>10}", s.series_points);
            println!("  特徵值       {:>10}", s.feature_values);
            println!("  標籤         {:>10}", s.labels);
        }
    }
    Ok(())
}

/// 逐一同步大盤資料；單一資料集失敗時繼續處理其他資料集，最後回報失敗清單。
async fn sync_market(
    client: &FinMindClient,
    store: &mut SqliteStorage,
    start: NaiveDate,
) -> Result<()> {
    let today = taiwan_today();
    let mut failed = Vec::new();
    for id in market::MARKET_INDEX_IDS {
        // 最近 30 天成交量 0 的日子重新抓（FinMind 有時晚一點才補上成交量）
        match sync::recheck_zero_volume(store, id, today, 30) {
            Ok(Some(back)) => println!("{id} 指數日 K：{back} 之後有成交量 0 的日子，重新抓"),
            Ok(None) => {}
            Err(e) => eprintln!("{id} 指數日 K 檢查成交量失敗：{e}"),
        }
        match sync::sync_daily_bars(client, store, id, start, today).await {
            Ok(r) => print_report("指數日 K", &r),
            Err(e) => {
                eprintln!("{id} 指數日 K 失敗：{e}");
                failed.push(id.to_string());
            }
        }
    }
    // FinMind 的日 K 沒有成交量的日子（舊的有三個月整個月都沒有）：這個月的用證交所的補，更早的用 FinMind 的盤中累計；沒補到不影響別的，下次再試
    let filled = match official::Official::new() {
        Ok(web) => official::fill_market_volume(&web, client, store, "TAIEX").await.map_err(|e| e.to_string()),
        Err(e) => Err(e),
    };
    match filled {
        Ok((days, notes)) => {
            if let (Some(a), Some(b)) = (days.first(), days.last()) {
                println!("大盤的成交量：補了 {} 天（{a}～{b}）", days.len());
            }
            notes.iter().for_each(|n| eprintln!("大盤的成交量：{n}"));
        }
        Err(e) => eprintln!("大盤的成交量沒補到：{e}"),
    }
    for spec in market::MARKET_SPECS {
        match sync::sync_series(client, store, spec, start, today).await {
            Ok(r) => print_report(spec.dataset, &r),
            Err(e) => {
                eprintln!("{} 失敗：{e}", spec.label());
                failed.push(spec.label());
            }
        }
    }
    for (k, label) in ["台指選擇權加總", "台指期加總", "黃金"].into_iter().enumerate() {
        let from = start.max(OPTIONS_START);
        let result = match k {
            0 => fincial_data::options::sync_option_aggregates(client, store, from, today, |_, _, _| {}).await,
            1 => fincial_data::options::sync_futures_aggregates(client, store, from, today, |_, _, _| {}).await,
            _ => fincial_data::options::sync_gold(client, store, from, today, |_, _, _| {}).await,
        };
        match result {
            Ok(r) => print_report(label, &r),
            Err(e) => {
                eprintln!("{label}失敗：{e}（可用 fincial sync options --wait 補齊）");
                failed.push(label.into());
            }
        }
    }
    anyhow::ensure!(failed.is_empty(), "{} 個資料集同步失敗：{}", failed.len(), failed.join("、"));
    Ok(())
}

fn market_next5(store: &mut SqliteStorage, db: &std::path::Path, dry_run: bool, json: bool) -> Result<()> {
    use fincial_app::next5;
    let mut r = next5::compute(store)?;
    next5::finish(&daily::data_dir(db), &mut r);
    if json {
        println!("{}", serde_json::to_string_pretty(&r)?);
    } else {
        let pct = |v: f64| format!("{:.1}%", v * 100.0);
        println!("大盤之後 {} 個交易日（資料日期 {}）", r.horizon, r.as_of);
        println!("  漲 ≥ +2%：{:>6}（平常 {}）", pct(r.up), pct(r.base_up));
        println!("  盤整    ：{:>6}（平常 {}）", pct(r.flat), pct(r.base_flat));
        println!("  跌 ≤ −2%：{:>6}（平常 {}）", pct(r.down), pct(r.base_down));
        if let Some(b) = r.big {
            println!("  大動    ：{:>6}（平常 {}）：合計漲跌 2% 以上，或中間有一段漲、跌 3% 以上", pct(b.p), pct(b.base));
        }
        if r.up != r.up_raw || r.down != r.down_raw {
            println!("  兩個模型加起來超過 100%，已等比例縮小（原本 漲 {}、跌 {}）", pct(r.up_raw), pct(r.down_raw));
        }
        if !r.carried.is_empty() {
            println!("  今天缺值、沿用最近一天：{}", r.carried.join("、"));
        }
        println!("  訓練 {} 天（{} 到 {}）", r.train_rows, r.train_from, r.train_to);
        let e = fincial_features::next5::market_edge(r.up, r.down, r.base_up, r.base_down);
        println!("  燈號：{}（和平常比 e = {e:+.3}；docs/preregistration/future_lights.md）", r.light);
        let days: Vec<String> = r.history.iter().map(|d| format!("{} {}", d.date.format("%m/%d"), d.light)).collect();
        println!("  過去 {} 個交易日：{}（其中 {} 天是當天的記錄，其他重算）", days.len(), days.join("、"), r.history.iter().filter(|d| d.logged).count());
        if let Some(t) = &r.tally {
            println!(
                "    滿 5 天的 {} 天：漲超過 2% 照說的應該有 {:.1} 天、實際 {} 天；跌超過 2% 應該有 {:.1} 天、實際 {} 天（{} 年起同樣長的 {} 段，差這麼多的占 {}）",
                t.days,
                t.said_up,
                t.up,
                t.said_down,
                t.down,
                t.since,
                t.windows,
                t.rare.map_or("—".into(), pct)
            );
            println!(
                "    會不會大動：說比平常容易大動的 {} 天，真的大動 {} 天；說比平常平靜的 {} 天，真的大動 {} 天",
                t.big.days, t.big.moved, t.calm.days, t.calm.moved
            );
        }
        if let Some(k) = &r.look {
            println!("  30 個交易日前（{}）說的接下來 30 天{}：燈號 {}", k.from.date, if k.logged { "" } else { "（重算）" }, k.from.light);
            for a in k.ahead.iter().filter(|a| fincial_features::ahead::CHECKS.contains(&a.day)) {
                let past = k.actual[..a.day].iter().map(|w| w.ret);
                println!(
                    "    到第 {} 天（{}）{}：說漲超過 {} {}、跌 {}；實際最高 {:+.1}%、最低 {:+.1}%",
                    a.day,
                    k.actual[a.day - 1].date,
                    a.light,
                    pct(a.threshold),
                    pct(a.up),
                    pct(a.down),
                    past.clone().fold(f64::NEG_INFINITY, f64::max) * 100.0,
                    past.fold(f64::INFINITY, f64::min) * 100.0
                );
            }
        }
        let runs: Vec<String> = fincial_features::ahead::runs(&r.light, &r.ahead).iter().map(|(a, b, l)| if a == b { format!("第 {a} 天 {l}") } else { format!("第 {a}–{b} 天 {l}") }).collect();
        println!("  未來 30 個交易日（docs/preregistration/market_light_30d.md）：{}", runs.join("、"));
        for a in r.ahead.iter().filter(|a| fincial_features::ahead::CHECKS.contains(&a.day)) {
            println!(
                "    到第 {} 天{}為止：曾經漲超過 {} {}（平常 {}）、跌超過 {} {}（平常 {}）",
                a.day,
                r.ahead_dates.get(a.day - 1).map_or(String::new(), |d| format!("（{d}）")),
                pct(a.threshold),
                pct(a.up),
                pct(a.base_up),
                pct(a.threshold),
                pct(a.down),
                pct(a.base_down)
            );
        }
        // 每個特徵換成平常的水準時，兩個機會各差多少（影響最大的在前）
        let inp = next5::inputs(store)?;
        let mut ds = fincial_features::next5::drivers(&inp).map_err(anyhow::Error::msg)?;
        ds.sort_by(|a, b| (b.up_pts - b.down_pts).abs().total_cmp(&(a.up_pts - a.down_pts).abs()));
        println!("  影響（這一項換成平常的水準時，漲、跌的機會少多少）：");
        for d in &ds {
            println!("    {:<16} 今天 {:>10.4}（{:+.1} 個標準差）漲 {:+5.1} 點、跌 {:+5.1} 點", d.feature, d.value, d.z, d.up_pts * 100.0, d.down_pts * 100.0);
        }
    }
    if dry_run {
        return Ok(());
    }
    let dir = daily::data_dir(db);
    next5::write(&dir, &r)?;
    let resolved = next5::resolve(store)?;
    let added = next5::record(store, &r)?;
    let kept = next5::keep(store, &dir, &r, chrono::Local::now().naive_local())?;
    eprintln!("已寫入 {}；預測對帳新記 {added} 筆、補上結果 {resolved} 筆；存下整排燈號 {kept} 格", dir.join(next5::NEXT5_FILE).display());
    Ok(())
}

fn market_features(
    store: &mut SqliteStorage,
    horizons: &[usize],
    csv: Option<&std::path::Path>,
) -> Result<()> {
    use fincial_features::{FEATURE_SET, FEATURE_VERSION};
    anyhow::ensure!(!horizons.is_empty() && horizons.iter().all(|h| *h > 0), "預測天數必須大於 0");
    let inputs = fincial_features::MarketInputs::load(store)?;
    anyhow::ensure!(
        !inputs.calendar.is_empty(),
        "沒有加權指數資料，請先執行：fincial sync market"
    );
    if inputs.tsmc.is_empty() {
        eprintln!("提示：沒有 2330 日 K，tsm_adr_premium 會是空值（fincial sync stock 2330）");
    }
    let table = fincial_features::market_features(&inputs, horizons[0]);
    let values = table.to_feature_values();
    store.replace_feature_set(&table.info(FEATURE_SET, FEATURE_VERSION), &values)?;

    // 先把所有標籤寫入資料庫，再印出摘要（輸出被截斷時也不會少寫）
    let mut summary = Vec::new();
    for &h in horizons {
        let labels: Vec<(NaiveDate, f64)> = inputs
            .calendar
            .iter()
            .zip(fincial_features::market_labels(&inputs, h))
            .filter_map(|(d, r)| r.map(|r| (*d, r)))
            .collect();
        store.replace_labels(FEATURE_SET, h as u32, &labels)?;
        let up = labels.iter().filter(|(_, r)| *r > 0.0).count() as f64 / labels.len().max(1) as f64;
        summary.push(format!("  標籤 {h:>2} 日：{} 列，上漲 {:.1}%、下跌 {:.1}%", labels.len(), up * 100.0, (1.0 - up) * 100.0));
    }

    if let Some(out) = csv {
        if let Some(dir) = out.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let file =
            std::fs::File::create(out).with_context(|| format!("無法寫入 {}", out.display()))?;
        table.write_csv(std::io::BufWriter::new(file))?;
        summary.push(format!("另外匯出 CSV：{}（標籤為 {} 日）", out.display(), horizons[0]));
    }

    let s = table.summary();
    let range = |d: Option<NaiveDate>| d.map(|d| d.to_string()).unwrap_or_else(|| "-".into());
    println!(
        "特徵組 {FEATURE_SET} v{FEATURE_VERSION}：{} 個交易日（{} ~ {}）× {} 個特徵，寫入 {} 個值",
        s.rows,
        range(s.first),
        range(s.last),
        s.coverage.len(),
        values.len()
    );
    for line in &summary {
        println!("{line}");
    }

    println!("\n{:<26} {:>10} {:>8} {:>8}", "特徵", "起始日", "有值", "缺漏");
    for c in &s.coverage {
        println!(
            "{:<26} {:>10} {:>8} {:>8}",
            c.name,
            range(c.first),
            c.present,
            c.since_first - c.present
        );
    }
    Ok(())
}

/// 輸出被管線截斷（例如 `| head`）時安靜結束，不印出 panic。所有資料庫寫入都在印出之前完成，提早結束不會留下不完整的資料。
///
/// 不能為了這個把 SIGPIPE 設成「直接結束程式」：網站先掛斷的時候也會收到，整個程式會無聲無息消失（2026-12-26 改掉）。
fn quiet_when_output_is_cut() {
    let usual = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        if info.payload().downcast_ref::<String>().is_some_and(|m| output_was_cut(m)) {
            std::process::exit(141);
        }
        usual(info);
    }));
}

/// `println!` 寫不出去時的訊息
fn output_was_cut(message: &str) -> bool {
    message.starts_with("failed printing to stdout") && message.contains("os error 32")
}

/// 台指選擇權加總的預設起始日。
const OPTIONS_START: NaiveDate = NaiveDate::from_ymd_opt(2005, 1, 1).unwrap();

/// 備份到 `dir/fincial_YYYYMMDD_HHMMSS.db`：先寫成暫存檔、通過 quick_check 才改名，
/// 再刪掉超過 `keep` 份的舊備份（只動本工具產生的檔名）。
/// `fincial brain learn`：重讀所有資料並學習；`fincial brain ask`：問大腦一個問題。
fn brain(store: &SqliteStorage, db: &std::path::Path, cmd: BrainCommand) -> Result<()> {
    let dir = daily::data_dir(db);
    match cmd {
        BrainCommand::Learn => {
            // 實驗紀錄：資料目錄旁的 docs（專案的 data/ → docs/）；找不到時用目前目錄的 docs
            let docs = [dir.parent().map(|p| p.join("docs")), Some(PathBuf::from("docs"))]
                .into_iter()
                .flatten()
                .find(|d| d.join("EXPERIMENTS.md").exists());
            let k = fincial_app::learn(store, &dir, docs.as_deref())?;
            println!("大腦重讀資料完成（{:.0} 秒）：", k.seconds);
            for line in &k.report {
                println!("  {line}");
            }
            if docs.is_none() {
                println!("  （找不到 docs/EXPERIMENTS.md，這次沒有讀實驗紀錄）");
            }
        }
        BrainCommand::Ask { question, stock, json } => {
            let r = fincial_app::Brain::load(&dir).ask(&question.join(" "), &fincial_app::BrainCtx { stock });
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
                return Ok(());
            }
            println!("{}", r.headline);
            for s in &r.sections {
                if !s.title.is_empty() {
                    println!("\n【{}】", s.title);
                }
                for f in &s.facts {
                    let tag = if f.check.is_empty() { String::new() } else { format!("（{}）", f.check) };
                    println!("  {}：{}{tag}", f.label, f.value);
                }
                for l in &s.lines {
                    println!("  {l}");
                }
            }
            if let Some(n) = &r.note {
                println!("\n※ {n}");
            }
            if let Some(d) = &r.as_of {
                println!("\n資料日期：{d}");
            }
            if !r.suggestions.is_empty() {
                println!("可以接著問：{}", r.suggestions.join("、"));
            }
        }
    }
    Ok(())
}

/// 不開盤的日子（`scripts/daily.sh` 每小時叫一次）：老師一直讀到下一個開盤日之前，每兩小時存一次，網站就用得到新讀的。
/// 有開盤、別人正在讀、全部讀完了，都馬上結束、什麼都不印
fn mind_weekend(dir: &std::path::Path) -> Result<()> {
    use fincial_app::{health, library as lib};
    use std::time::{Duration, Instant};
    lib::lower_priority();
    let now = || chrono::Local::now().naive_local();
    while let Some(until) = health::closed_until(dir, now()) {
        let (t, left) = (Instant::now(), (until - now()).to_std().unwrap_or_default());
        // 每次重新載入：這兩小時裡加進來的新書也讀得到
        let books = lib::Library::load(dir).books;
        let (read, text) = lib::mind::night(dir, &books, left.min(Duration::from_secs(2 * 3600)), Duration::ZERO, &lib::now_text(), |_| {})?;
        if read == 0 {
            break;
        }
        println!("{} 懂意思：{text}（{:.0} 分鐘）", lib::now_text(), t.elapsed().as_secs_f64() / 60.0);
    }
    Ok(())
}

/// `fincial library …`：書庫（docs/LIBRARY.md）
fn coder(db: &std::path::Path, cmd: CoderCommand) -> Result<()> {
    use fincial_app::coder;
    let dir = daily::data_dir(db);
    match cmd {
        CoderCommand::Check => {
            let tools = coder::Tools::find()?;
            let t = std::time::Instant::now();
            let bad = coder::check_tasks(&tools)?;
            if !bad.is_empty() {
                for b in &bad {
                    println!("{b}");
                }
                anyhow::bail!("考題有 {} 個問題", bad.len());
            }
            println!("{} 題都對：參考答案都通過、只有骨架（todo!()）的都不通過（{:.0} 秒）", coder::tasks::TASKS.len(), t.elapsed().as_secs_f64());
        }
        CoderCommand::Bench { why, model } => {
            let t = std::time::Instant::now();
            let b = coder::run_bench_with(&dir, &why, &model, |l| println!("{l}"))?;
            println!("考完（{:.0} 分鐘），紀錄在 {}", t.elapsed().as_secs_f64() / 60.0, coder::bench_path_for(&dir, &model).display());
            if let Some((r, rate)) = b.adopted() {
                println!("大腦上線用的：{}；B 半通過 {:.0}%", r.describe(), rate * 100.0);
            }
        }
        CoderCommand::Write { ask } => {
            let ask = ask.join(" ");
            let (model, r, need) = coder::live_model(&dir).map_or((coder::MODEL, coder::RECIPES[0], coder::NEED_MB), |x| (x.0, x.1, x.4));
            let tools = coder::Tools::find()?;
            let mut ollama = coder::Ollama::ensure(need)?;
            let docs = coder::Docs::load(&dir);
            println!("用 {model} 寫");
            let w = coder::write(&tools, &docs, model, &r, &ask, None, std::time::Duration::from_secs(coder::TASK_SECS))?;
            ollama.stop();
            println!("{}；{:.0} 秒、改了 {} 次；{}", r.describe(), w.secs, w.fixes, if w.compiles { "編譯通過（只編譯，沒有執行）" } else { "編譯沒有通過" });
            println!("```rust\n{}\n```", w.code);
            if !w.compiles {
                println!("錯誤：\n{}", w.errors);
            }
            for d in &w.refs {
                println!("參考：《{}》〈{}〉", d.title, d.chapter);
            }
        }
    }
    Ok(())
}

fn library(store: &SqliteStorage, db: &std::path::Path, cmd: LibraryCommand) -> Result<()> {
    use fincial_app::library as lib;
    let dir = daily::data_dir(db);
    match cmd {
        LibraryCommand::Add { files } => {
            std::fs::create_dir_all(lib::incoming_dir(&dir))?;
            for f in files {
                let name = f.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                let tmp = lib::incoming_dir(&dir).join(format!("cli-{}-{}", std::process::id(), Utc::now().timestamp_nanos_opt().unwrap_or(0)));
                if let Err(e) = std::fs::copy(&f, &tmp) {
                    println!("{}：無法複製（{e}）", f.display());
                    continue;
                }
                match lib::add_upload(&dir, &tmp, &name) {
                    Ok(m) => println!("{name}：放進書庫排隊（{}）；執行 fincial library learn 或開著網頁版就會讀", m.id),
                    Err(e) => println!("{name}：{e:#}"),
                }
            }
        }
        LibraryCommand::Learn { why, hold } => {
            let t = std::time::Instant::now();
            let waited = std::cell::Cell::new(std::time::Duration::ZERO);
            let wait = || {
                let w = std::time::Instant::now();
                let go = daily::wait_for_go(&mut std::io::stdin().lock());
                waited.set(w.elapsed());
                go
            };
            if hold {
                // 和每日更新的其他步驟同時跑：讓它們先用 CPU
                lib::lower_priority();
            }
            let lines = lib::learn_held(&dir, store, &why, if hold { Some(&wait) } else { None })?;
            println!("{}", daily::learn_done(t.elapsed(), lib::peak_memory_gb(), hold.then(|| waited.get())));
            for l in lines {
                println!("  {l}");
            }
        }
        LibraryCommand::Mind { weekend: true, .. } => mind_weekend(&dir)?,
        LibraryCommand::Mind { minutes, questions, .. } => {
            lib::lower_priority();
            let t = std::time::Instant::now();
            let books = lib::Library::load(&dir).books;
            let min = |m: u64| std::time::Duration::from_secs(60 * m);
            let (_, text) = lib::mind::night(&dir, &books, min(minutes), min(questions), &lib::now_text(), |s| println!("  {s}"))?;
            println!("懂意思：{text}（{:.0} 分鐘）", t.elapsed().as_secs_f64() / 60.0);
        }
        LibraryCommand::List => {
            let c = lib::load_catalog(&dir);
            if c.books.is_empty() {
                println!("書庫還沒有書：fincial library add 書.pdf，或在網頁版的「讀書」分頁上傳");
            }
            for m in &c.books {
                let t = if m.title.is_empty() { &m.name } else { &m.title };
                println!("{}  {}  {t}（{}；{} 段、{} 個名詞解釋、{} 條規則句）{}", m.id, m.status.name(), m.lang, m.passages, m.definitions, m.rules, if m.error.is_empty() { String::new() } else { format!("：{}", m.error) });
            }
        }
        LibraryCommand::Search { q } => {
            let hits = lib::search(&dir, &q.join(" "), 5);
            if hits.is_empty() {
                println!("書庫裡找不到");
            }
            for h in hits {
                println!("《{}》{}（第 {} 段，問題的詞有 {:.0}% 在這段）\n  {}\n", h.title, h.chapter, h.passage, h.coverage * 100.0, lib::text::clip(&h.text, 160));
            }
        }
    }
    Ok(())
}

fn backup(store: &SqliteStorage, data: &std::path::Path, dir: &std::path::Path, keep: usize) -> Result<()> {
    anyhow::ensure!(keep >= 1, "--keep 至少為 1");
    std::fs::create_dir_all(dir).with_context(|| format!("無法建立備份目錄 {}", dir.display()))?;
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    let name = format!("fincial_{}.db.gz", Utc::now().with_timezone(&tw).format("%Y%m%d_%H%M%S"));
    let tmp = dir.join(format!("{name}.tmp"));
    let target = dir.join(&name);
    let _ = std::fs::remove_file(&tmp); // 上次中斷留下的暫存檔
    let started = std::time::Instant::now();
    store.backup_to(&tmp).context("備份失敗")?;
    let check = SqliteStorage::quick_check_file(&tmp)?;
    if check != "ok" {
        let _ = std::fs::remove_file(&tmp);
        anyhow::bail!("備份檔完整性檢查失敗：{check}");
    }
    // 壓縮起來只剩三成（2026-12-26：3.2 GB → 0.9 GB；原本三份不壓縮占 9.5 GB）
    let whole = std::fs::metadata(&tmp)?.len() as f64 / 1e9;
    let packed = fincial_app::liverecord::gzip(&tmp, &target, 1);
    for end in ["", "-wal", "-shm"] {
        let _ = std::fs::remove_file(format!("{}{end}", tmp.display()));
    }
    let small = packed? as f64 / 1e9;
    println!("已備份到 {}（{whole:.2} GB 壓縮成 {small:.2} GB，{:.0} 秒，完整性檢查 ok）", target.display(), started.elapsed().as_secs_f64());

    // 讀到的 RSS：來源只留最近的內容，丟了就抓不回來（不在主資料庫裡，另外一個小檔）
    let feeds = dir.join(name.replacen("fincial_", "feeds_", 1));
    if fincial_app::feeds::backup(data, &tmp).context("RSS 備份失敗")? {
        let packed = fincial_app::liverecord::gzip(&tmp, &feeds, 6);
        let _ = std::fs::remove_file(&tmp);
        println!("已備份到 {}（{:.1} MB）", feeds.display(), packed? as f64 / 1e6);
    }

    for prefix in ["fincial_", "feeds_"] {
        let mut old: Vec<PathBuf> = std::fs::read_dir(dir)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with(prefix) && (n.ends_with(".db") || n.ends_with(".db.gz"))))
            .collect();
        old.sort(); // 檔名含時間，字典序即時間順序
        let excess = old.len().saturating_sub(keep);
        for p in &old[..excess] {
            std::fs::remove_file(p)?;
            for end in ["-wal", "-shm"] {
                let _ = std::fs::remove_file(format!("{}{end}", p.display()));
            }
            println!("刪除舊備份 {}", p.display());
        }
    }
    Ok(())
}

/// 休市日（ml/market_calendar.py 的 Rust 版）：證交所公布的表＋加權指數沒有日 K 的平日
async fn market_calendar(store: &SqliteStorage, db: &std::path::Path, out: Option<PathBuf>) -> Result<()> {
    use fincial_app::calendar as cal;
    let out = out.unwrap_or_else(|| daily::data_dir(db).join(cal::FILE));
    let prev = cal::read_prev_scheduled(&out)?;
    let today = taiwan_today();
    let twse = fincial_data::twse::Twse::new().map_err(anyhow::Error::msg)?;
    let fetched = twse.holiday_schedule().await.and_then(|v| cal::parse_schedule(&v));
    let traded: std::collections::BTreeSet<String> =
        store.daily_bars("TAIEX", Some(cal::past_from()), None)?.iter().map(|b| b.date.to_string()).collect();
    let b = cal::build(prev, fetched, &traded, today)?;
    println!("{}", b.line);
    cal::write(&out, &b.holidays)?;
    println!("已寫入 {}：過去 {} 天、之後 {} 天；接下來：{}", out.display(), b.past, b.future, b.upcoming.join("、"));
    Ok(())
}

/// 上線後自動校正（ml/live_calibration.py 的 Rust 版）
fn live_calibration(db: &std::path::Path, out: Option<PathBuf>) -> Result<()> {
    use fincial_app::livecal as lc;
    let out = out.unwrap_or_else(|| daily::data_dir(db).join(lc::FILE));
    let (rows, cal) = lc::load(db)?;
    // 和 Python 的 date.today() 一樣用本機的日期
    let res = lc::run(&rows, &cal, chrono::Local::now().date_naive());
    let tmp = out.with_extension("json.tmp");
    std::fs::write(&tmp, lc::to_json(&res)).with_context(|| format!("寫不進 {}", tmp.display()))?;
    std::fs::rename(&tmp, &out).with_context(|| format!("改不了名 {}", out.display()))?;
    let as_of = res.get("as_of").str().unwrap_or("None").to_string();
    println!("自動校正（{as_of} 的資料；規則 {}）：已調整 {} 種", lc::RULE, res.get("applied").arr().len());
    for (k, v) in res.get("kinds").entries() {
        println!("- {k}：{}", v.get("text").str().unwrap_or(""));
    }
    Ok(())
}

/// 備份實際紀錄（ml/export_live_record.py 的 Rust 版）
fn export_live_record(db: &std::path::Path, dir: Option<PathBuf>, keep: Option<usize>) -> Result<()> {
    use fincial_app::liverecord as lr;
    let cfg_path = daily::data_dir(db).join(lr::CONFIG);
    let cfg = lr::read_config(&cfg_path)?;
    let (dest, keep) = match (dir, cfg) {
        (Some(d), c) => (d, keep.or(c.map(|c| c.keep)).unwrap_or(7)),
        (None, Some(c)) => (c.dir, keep.unwrap_or(c.keep)),
        (None, None) => {
            println!("沒有設定備份資料夾（{}），略過", cfg_path.display());
            return Ok(());
        }
    };
    let r = lr::export(db, &dest, keep, taiwan_today())?;
    println!("已備份實際紀錄到 {}（{:.1} MB）；保留最近 {keep} 份，刪除 {} 份舊的", r.out.display(), r.bytes as f64 / 1e6, r.removed);
    let counts: Vec<String> =
        r.counts.iter().map(|(t, n)| format!("{t} {}", fincial_app::warrantjob::commas(usize::try_from(*n).unwrap_or(0)))).collect();
    println!("{}", counts.join("、"));
    if !r.months.is_empty() {
        let m: Vec<String> = r.months.iter().map(|(m, b)| format!("{m} {:.1} MB", *b as f64 / 1e6)).collect();
        println!("官方只公布最新一天的表：{}", m.join("、"));
    }
    Ok(())
}

/// 台灣時間（UTC+8）的今天，避免系統時區造成日期差一天。
fn taiwan_today() -> NaiveDate {
    let tw = FixedOffset::east_opt(8 * 3600).expect("固定時區");
    Utc::now().with_timezone(&tw).date_naive()
}

fn print_report(label: &str, r: &SyncReport) {
    let key = if r.key == "*" { "全市場" } else { r.key.as_str() };
    let last = r.last_date.map(|d| d.to_string()).unwrap_or_else(|| "無資料".into());
    match r.requested {
        None => println!("{key} {label}：已是最新（資料到 {last}）"),
        Some((from, to)) => {
            println!("{key} {label}：{from} ~ {to} 寫入 {} 筆，資料到 {last}", r.written)
        }
    }
}

fn show(store: &SqliteStorage, stock_id: &str, last: usize) -> Result<()> {
    let name = store.security(stock_id)?.map(|s| s.name).unwrap_or_default();
    let bars = store.daily_bars(stock_id, None, None)?;
    if bars.is_empty() {
        println!("{stock_id} 沒有資料，請先執行：fincial sync stock {stock_id}");
        return Ok(());
    }
    println!(
        "{stock_id} {name}  共 {} 個交易日（{} ~ {}）",
        bars.len(),
        bars[0].date,
        bars[bars.len() - 1].date
    );
    println!(
        "{:<10} {:>9} {:>9} {:>9} {:>9} {:>14}",
        "日期", "開", "高", "低", "收", "成交股數"
    );
    for b in &bars[bars.len().saturating_sub(last)..] {
        println!(
            "{:<10} {:>9} {:>9} {:>9} {:>9} {:>14}",
            b.date.to_string(),
            b.open,
            b.high,
            b.low,
            b.close,
            b.volume
        );
    }

    let divs = store.dividend_events(stock_id)?;
    if !divs.is_empty() {
        println!("\n最近除權息：");
        for d in divs.iter().rev().take(5) {
            println!(
                "  {}  {:<4} {:>8} 元  前收 {} → 參考價 {}",
                d.date,
                d.kind.as_str(),
                d.amount,
                d.before_price,
                d.reference_price
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::output_was_cut;

    #[test]
    fn only_a_cut_output_ends_quietly() {
        let e = |n| std::io::Error::from_raw_os_error(n);
        assert!(output_was_cut(&format!("failed printing to stdout: {}", e(32))), "輸出接到 head，head 先結束了");
        assert!(!output_was_cut(&format!("failed printing to stdout: {}", e(28))), "硬碟滿了要說");
        assert!(!output_was_cut(&format!("連不上網站：{}", e(32))));
    }
}

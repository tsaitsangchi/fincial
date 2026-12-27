# 每晚的工作改成 Rust（2026-12-14 起）

使用者 2026-12-14：「用 Rust 重算的 53,242 筆，和原本 Python 算的完全一樣。就將程式改為rust」「此系統以rust為主」「核心AI也以rust為主」。

## 規則

- 一次換一塊。換之前，同一份資料上 Rust 和 Python 的結果要一樣（數字差在 1e-9 以內、空值位置一樣、名單一樣），換了頁面的數字不會變。
- 比對用的 Python 只是拿來對照（一次性的檢查程式放在暫存資料夾，不放進專案）。
- 換好的步驟，Python 版先留著當備案，確定穩定後再拿掉（2026-12-24 全部拿掉了）。
- 新的研究、檢驗一律用 Rust（`crates/cli/examples/`），不再寫 Python 匯出。

## 已經是 Rust 的

| 項目 | 指令／位置 |
|---|---|
| 資料同步、選股範圍、大盤特徵、個股面板 | `fincial sync`、`universe`、`market-features`、`stock-features` |
| 風險模型（訓練、每天的風險報告） | `fincial train`、`risk`（`ml/train_parity.py` 只拿來和 scikit-learn 對照） |
| 大盤 5 天漲跌機會 | `fincial market-next5` |
| AI 核心（小神經網路、自我進化、書庫找段落） | `crates/nn`、`crates/app/src/library/` |
| **形狀比對的圖庫**（2026-12-14 換） | `fincial shape-library`（`crates/app/src/shape.rs`）；`ml/shape_analog.py` 讀 `data/shape_library.json`／`.bin` |
| **個股拐點燈號**（2026-12-14 換） | `fincial stock-turning`（`crates/app/src/stockturn/`）；寫 `data/stock_turning.json`、`chart_compare.json`、預測對帳。燈號和上漲的機會 2026-12-22 起照核心 AI 的排名（`stockturn/airank.rs` 讀 `stock_rank.json`，排在 `fincial stock-rank` 之後）；Python 備案也讀同一個檔，比過 13,624 個值：燈號、機會、名次、理由 99 檔完全相同，不同的 241 個都是邏輯迴歸的機率。Rust 失敗時每晚改跑 `ml/stock_turning.py` |
| **權證組合**（2026-12-15 換） | `fincial warrants`（`crates/app/src/warrantjob/`；抓資料在 `crates/data/src/twse.rs`）：寫 `data/warrants_top.json`、`warrants_by_stock.json`、權證價格和紙上交易。`--cached`（沿用上次抓的資料重算）、`--dry-run`（不寫資料庫）。暫存是 `warrants_candidates.json`、`warrants_official.json`。2026-12-26 起上市權證用估計價（`estimate.rs`；[DATA_SOURCES.md](DATA_SOURCES.md)），30 秒做完；`ml/warrants.py` 停用，只留著當紀錄 |
| **AI 核心的個股波動**（2026-12-15 新增，一開始就是 Rust） | `fincial ai-vol`（`crates/app/src/stockvol_ai.rs`）：寫 risk_predictions 的 `ai_vol_20`；個股線圖的灰色範圍用它（Rust 和 Python 備案都讀它） |
| **核心 AI 的名單**（2026-12-22 新增，一開始就是 Rust） | `fincial stock-rank`（`crates/app/src/stockrank/`、`crates/nn/src/batch.rs`、`trees.rs`；神經網路和提升樹一起投票，1 月、7 月自動重新訓練）：寫 `data/stock_rank.json`，名次記進 `stock_rank_log`；`fincial warrants` 用它挑看好、不看好各 10 檔，加上續看的（`keep.rs`：進過名單、還在前 20 名，2026-12-23 起）。`--dry-run`（不寫入）、`--retrain`（重新訓練這半年的模型） |
| **休市日**（2026-12-17 換） | `fincial market-calendar`（`crates/app/src/calendar.rs`；抓證交所休市日在 `crates/data/src/twse.rs`）：寫 `data/market_holidays.json` |
| **自動校正**（2026-12-17 換） | `fincial live-calibration`（`crates/app/src/livecal.rs`）：寫 `data/live_calibration.json` |
| **實際結果檢討**（2026-12-17 換） | `fincial live-review`（`crates/app/src/livereview.rs`）：寫 `data/live_review.json` |
| **一致性檢查**（2026-12-17 換） | `fincial consistency-check`（`crates/app/src/consistency.rs`）：寫 `data/consistency.json` |
| **備份實際紀錄**（2026-12-17 換） | `fincial export-live-record`（`crates/app/src/liverecord.rs`） |
| **拐點燈號（大盤）**（2026-12-21 換） | `fincial turning-points`（`crates/app/src/marketturn.rs`）：寫 `data/turning_points.json`、兩個預警機率記進預測對帳、燈號記進 light_log |
| **梯度提升樹算機率**（2026-12-21） | `crates/app/src/gbdt.rs`：讀 `ml/gbdt_train.py` 存的樹（JSON），算出的機率和 scikit-learn 逐位元組相同。訓練 2026-12-24 起也是 Rust（`crates/nn/src/hgb.rs`） |
| **大盤方向機率**（2026-12-21 換） | `fincial direction-today`（`crates/app/src/dirtoday.rs`）：寫 `data/direction_today.json` |
| **紙上交易**（2026-12-21 換） | `fincial paper-trade`（`crates/app/src/paper/`）：股票期貨名單（paper_signals／paper_lots）、評估與汰換、操作建議頁的方向機率、預測對帳，寫 `data/paper_trading.json`、`stock_direction_today.json`、`weekly/週報_*.md`。`--report`（只評估） |
| **大漲、大跌預警**（2026-12-24 換，大漲是新的） | `fincial big-move`（`crates/app/src/bigmove.rs`）：寫 `data/big_down_model.json`、`data/big_up_model.json` |
| **短期反彈、漲多拉回**（2026-12-24 換，漲多拉回是新的） | `fincial rebound`（`crates/app/src/stockturn/rebound.rs`）：寫 `data/free_turning.json` |
| **個股方向模型**（2026-12-24 換） | `fincial stock-direction`（`crates/app/src/paper/dirtrain.rs`）：寫 `data/stock_direction_model.json` |
| **股票期貨名單**（2026-12-24 換） | `fincial futures-list`（`crates/app/src/paper/futures.rs`） |
| **有沒有偷看未來**（2026-12-24 新增） | `fincial cutoff-check`（`crates/app/src/cutoff.rs`）：每週一把日期切在過去、只給當時已公布的資料重算，和現在算的比對 |

### 形狀比對的圖庫怎麼換的（2026-12-14，有實測）

- `shape::build` 是 `ml/shape_analog_check.py` 的 `build()` 的 Rust 版：56,941 筆全部對上，形狀等欄位最大差 1.9e-12，
  20 天內轉向、20 天後漲、5 天內轉向、第幾天轉向完全一樣，空值位置一樣（`crates/cli/examples/shape_parity.rs`）。Rust 20 秒、Python 約 85 秒。
- 頁面用的圖庫是 Python 12-03 存的（其實只用到 12-02 的價格；「第幾天轉向」是之後補的，用到 12-03）。
  Rust 用 `--as-of 2026-12-02 --t30-as-of 2026-12-03 --built 2026-12-03` 重建：56,433 個例子全部對上，
  之後 30 天的走勢（float32）1,692,990 格完全一樣，其他欄位一樣。
- 2026 年的 4,492 個查詢，在兩個圖庫上找最像的 200 個：每一個都相同、順序也相同，上漲、轉向的比例差 0。
- 每晚的「形狀比對圖庫」步驟：圖庫超過 30 天才重建（和以前 Python 的快取一樣），下一次大約 2027-01-04。

### 個股拐點燈號怎麼換的（2026-12-14，有實測）

- 分塊寫成 Rust：`frames`（每檔的指標、轉折、位置、形狀、自己最像的兩段）、`analog`（最像的 200 個、灰色範圍、四種走勢、比較圖）、
  `probs`（轉折、一週、30 天每一天、上漲的機會，跟著大盤的 ETF、反向 ETF）、`pattern`（低檔區／高檔區名單與檢驗、持有期報酬、短期反彈名單）、
  `history`（30 天的燈號、預測與實際對照）、`ledger`（預測對帳）。pandas／numpy／scipy 的算法照抄（pairwise 加總、Kahan 平均、
  NaN 排最後、cephes 的常態分配、numpy 的亂數 PCG64、Python 的四捨五入與小數寫法），輸出的欄位順序和 Python 的 dict 一樣。
- 第一塊（每檔的指標、轉折）：616 檔、1,575,908 列，除了 20 日波動（pandas 的 rolling std 最多差 1.1e-14）全部位元相同。
- 整個跑一次（2026-12-11 的資料，都不寫資料庫）：
  - `stock_turning.json`、`chart_compare.json`、`turn_curve_backfill.json`：欄位順序、文字完全一樣；數字只有模型機率差（見下一點）。
  - 預測對帳 892 筆、燈號 99 筆、30 天每一天的機會 99 筆：同樣的列、同樣的順序，數字最多差 1.4e-15，文字完全一樣。
  - 以前已經對過答案的 198 筆，用 Rust 再算一次：0 筆不一樣。
- 邏輯迴歸：Rust 用牛頓法算到最佳解，和 scikit-learn 算到最佳解（newton-cholesky、tol 1e-12）的係數最多差 3.8e-10。
  Python 版用 scikit-learn 預設（lbfgs、tol 1e-4）會提早停，係數最多差 0.016，所以頁面上的低檔區／高檔區機率和檢驗數字會差一點點：
  今天的名單、燈號完全一樣，檢驗的結論一樣（兩份名單都「不成立」），可行機率 16.2%→15.7%、16.8%→17.6%，力旺 44%→45%。
  讓 Python 也算到最佳解再比：三個檔的每一個數字都在 1e-9 以內（最大是模型機率的 8.8e-10）。
- 找到 Python 的一個錯：`ml/shape_analog.py` 的 `chart()` 在迴圈裡蓋掉了 `sid`，`own_in_examples`（200 個例子裡有幾個是這檔自己的）
  數成最後一個例子那檔的。頁面和大腦都沒有用到這個數字；Python 版已經改好，Rust 版是對的。
- 速度：Rust 43–76 秒，Python 309–417 秒。2026-12-14 16:11 在真的資料上跑一次：資料庫筆數沒變（同一天的紀錄已經有了），
  網頁讀到 Rust 寫的檔。

### 權證組合怎麼換的（2026-12-15，有實測）

- `ml/warrants.py`（1,225 行）分塊寫成 Rust：`lists`（權證基本資料、對應標的、條件、每檔的全部權證）、`official`（官方收盤資料、
  上櫃權證的買賣價、即時報價的格式）、`bs`（Black-Scholes、Delta、隱含波動率；scipy 的 brentq 照抄）、`dist`（標的未來的漲跌分布）、
  `score`（跨式／勒式、方向型名單、到期的可行機率）、`paper`（報價紀錄、紙上交易、摘要）、`job`（每天的流程、`--relist`）。
- 同一份資料（12-14 的報價，`--cached`）：`warrants_by_stock.json` 598,982 個值完全一樣（887 個標的、54,370 檔）；
  `warrants_top.json` 15,855 個值裡，文字、整數、可行機率、挑到的權證和順序完全一樣，只有 77 個平均報酬差在最後一兩位（相對差 ≤ 1.9e-15）。
- 同一天連線抓的資料（12-15 收盤後，兩邊都不寫資料庫；試跑時跳過「報價比資料新」的檢查）：抓到、整理好的 54,370 檔權證（報價、
  隱含波動率、原因）0 個不同，官方收盤資料 54,096 檔的值 0 個不同，`warrants_by_stock.json` 0 個不同；`warrants_top.json` 只有 96 個平均報酬
  差在最後一兩位（≤ 3.2e-15）。`--relist` 也一樣。暫存裡的 9,319 個隱含波動率用 Rust 重算：位元完全相同。
- 平均報酬最後一兩位不同的原因：numpy 的矩陣乘法（OpenBLAS）加總的順序，會因為一檔股票有幾檔權證（不是 4 的倍數時剩下的幾檔用別的小程式算）、
  分給幾個 CPU 核心算而不同；Rust 用固定的順序。同一個 Python 換一台 CPU 數不同的電腦，最後一兩位也會變。
- pandas 3 的 `groupby().mean()`：組別已經排好、沒有空值時用 `np.add.reduceat`（每組第一個數加上其餘的兩兩加總），否則照列的順序 Kahan 加總
  （`score::group_mean`）。以後照抄 pandas 的平均時要注意。
- 比對時找到 Python 的一個問題，兩版一起改了（2026-12-15）：每天要報價的權證只加上跨式紙上交易待進場、持有中的，沒有加上方向型的；
  方向型的權證如果不再符合篩選條件就拿不到報價：待進場的會記成無法進場，持有中的到期後會以 0 結算（12-14 有 76 檔方向型待進場或持有中，
  11 檔沒有報價）。改了以後 12-15 多報價 18 檔；頁面的兩個檔完全不變。以前記下的紀錄不改。
- 速度：`--cached` 7 秒（Python 142 秒）、連線 279 秒（Python 459 秒）、`--relist` 14 秒（Python 21 秒）。
- 每晚的「權證組合」步驟 2026-12-15 起跑 `fincial warrants`（2026-12-24 起沒有 Python 備案）。
- 2026-12-26 起價格只用准許程式讀的來源：上櫃是授權的收盤報價，上市的是估計價（[DATA_SOURCES.md](DATA_SOURCES.md)）。
  上面比對過的 `bs`、`dist`、算機率的方法都沒有改；`--relist` 拿掉了（每次都重新查詢全部權證）。

### 休市日、自動校正、實際結果檢討、一致性檢查、備份實際紀錄怎麼換的（2026-12-17，有實測）

- 同一份資料上，Rust 和 Python 寫出的檔逐位元組相同（只有執行時間 `run_at` 不同），印出的文字也一樣。
  - 一致性檢查：真的資料（5,143 位元組，14 一致、1 提醒、1 不一致）之外，另外做了 4 份假資料（很多不一致、空的、兩種跟著大盤的 ETF），也都一樣。
- Rust 讀 JSON 不認得 `NaN`：要讀的檔裡有 `NaN` 時 Rust 那一步會失敗，每晚改跑 Python 備案（紀錄裡寫「（Python 備案）」）。
- 每晚的這五步 2026-12-17 起先跑 Rust，失敗才跑 Python。

### 拐點燈號（大盤）怎麼換的（2026-12-21，有實測）

- 同一份資料（2026-12-18，兩邊都不寫資料庫），`turning_points.json` 約 107 KB：
  - 和邏輯迴歸無關的部分逐位元組相同：指標、10%／20% 轉折、規則 R1–R4v 的狀態和評分（及格率、回測、擇時可行機率）、
    確認價位、轉向的機會、燈號、持有、最近的切換。
  - 邏輯迴歸（和個股拐點燈號一樣，Rust 用牛頓法算到最佳解，scikit-learn 的 lbfgs 會提早停）：今天的 8 個機率最多差 0.0045
    （轉空預警 51.6% → 51.5%、轉多預警 26.1% → 26.6%）；轉多預警的可行機率 95.75% → 95.7%（2,000 次抽樣差 1 次）。
  - 決定都一樣：選 R3 漲跌 10% 轉折、乖離模組不用、歷史結果條件、R5／R6 的評分、燈號灰、趨勢規則藍燈、持有 00632R。
- 速度：Rust 2.4–3.2 秒、最多 19 MB；Python 10.2 秒、最多 305 MB。
- 每晚的「拐點燈號」2026-12-21 起跑 `fincial turning-points`，失敗時改跑 `ml/turning_points.py`（紀錄裡寫「拐點燈號（Python 備案）」）。

### 滾動標準差改成和 pandas 逐位元組一樣（2026-12-21，有實測）

- `stockturn::pd::rolling_std` 原本每個視窗直接算，和 pandas 的 `rolling(w).std()` 最後一位會差一點（上面「個股拐點燈號」寫的 1.1e-14）。
- 改成照 pandas 3.1.1 的原始碼（`pandas/_libs/window/aggregations.pyx` 的 `roll_var`）：無限大先當成空值；Welford 加 Kahan 補償；
  一次更新以後平方和掉到原本的 1e3 × ε 以下就把整個視窗重新加一次；變異數是負的時標準差是 0。
- 和 pandas 逐列比：579 檔的日報酬 × 20、60 日共 4,380,300 列，2,000 組隨機資料（常重複、有空值、大小差很多），全部一樣。
- 影響：大盤拐點燈號的 z20、每天合理的波動變成逐位元組相同；個股拐點燈號和 Python 不同的地方從 1,191 處降到 245 處（剩下的都是邏輯迴歸的機率），
  `chart_compare.json`、`turn_curve_backfill.json` 逐位元組相同。

### 大盤方向機率、紙上交易怎麼換的（2026-12-21，有實測）

- 梯度提升樹：使用者 2026-12-21 選「樹存成檔、Rust 算」。訓練照舊用 scikit-learn（`ml/gbdt_train.py`：大盤方向每晚、紙上交易每月），
  樹存成 JSON（`ml/gbdt_export.py`），`crates/app/src/gbdt.rs` 用樹算機率，和 `predict_proba` 逐位元組相同（`crates/cli/examples/gbdt_parity.rs`）。
- 大盤方向機率：梯度提升樹的機率逐位元組相同；邏輯迴歸 Rust 解到最佳解（scikit-learn 的 lbfgs 會提早停），差 0.07% 以內。
- 紙上交易：兩份資料庫副本上 Rust 和 Python 各跑一次，全部逐位元組相同：
  - 12-18（重新產生當天的名單：B 高波動的 10 檔）：paper_signals 541 列、paper_lots 181 列、paper_status 14 列、
    預測對帳 14,965 列（含 12-10 以後到期的重新對帳）、`paper_trading.json` 56,524 位元組、`stock_direction_today.json`、週報、印出的 17 行。
  - 12-17 月換股日（拿掉 12-18 的資料）：A2、C1、C2（台指期貝他對沖）、C4、C6（產業內排名）、C7、C8（借券）的名單，
    C3／C5 五種資金的整數口數，預測對帳 13,729 列、`paper_trading.json` 53,394 位元組、印出的 28 行，也全部相同。
  - 速度：Rust 4.4–5 秒、最多 100 MB；Python 64–66 秒、最多 2.7 GB。
- 要逐位元組相同，照抄了這些算法（有實測）：
  - Python 3.12 內建 `sum()` 加小數是 Neumaier 補償加總（`sum([0.1, 0.2, 0.3, 1e16, -1e16, 0.7])` = 1.2999999999999998）；
  - pandas：`DataFrame.mean(axis=1)` 照欄位順序一個一個加；`groupby().mean()` 是 Kahan；`rank(pct=True)` 同分取平均名次；
    `qcut` 的切點是 `np.percentile(p, q×100)`（線性內插、重複的切點拿掉）；pandas 3 的 `pct_change()` 不補空值；
  - numpy：`M @ c`（OpenBLAS 0.3 Haswell 的 dgemv_t）每 4 列一組用 FMA，剩下的列和最後 1–3 個元素各有各的加法順序；
    一維內積少於 16 個時是一個一個加（大跌模型 12 個特徵）；`np.exp` 和 Rust 的 `exp` 相同（這台沒有 AVX-512）；
  - 拔靴的亂數照 numpy 的 `default_rng(0)`，各策略照名稱順序共用同一個。
- 兩邊一起改的地方（2026-12-21）：分數同分時的順序。numpy 的 quicksort 遇到同分順序不固定（SIMD 排序網路，3,000 次有 2,950 次和
  傳統的 introsort 不同），Rust 照抄不了；規則本來就沒有規定同分怎麼排，所以 `ml/paper_trade.py` 的挑股、`ml/c6.py` 的營收新高都改成穩定排序
  （同分照代號順序）。`ml/c6.py` 這個修正也讓「同一天公布多個月份取最新月份」一定成立（原本 quicksort 可能把順序打亂）。
- 月換股日要更新股票期貨流動性名單時，Rust 版呼叫 Python 的 `ml/stock_futures_check.py`（還沒改寫；沒有 Python 時沿用上一份名單）。
- 每晚的「大盤方向機率」「紙上交易」2026-12-21 起先跑 Rust，失敗才跑 Python（紀錄裡寫「（Python 備案）」）。
  紙上交易的樹檔不是這個月的時候（`ml/gbdt_train.py paper` 沒跑成）Rust 會停下來，改跑 Python。

### 大跌預警怎麼換的、加上大漲預警（2026-12-24，有實測）

- `fincial big-move`（`crates/app/src/bigmove.rs`）取代 `ml/big_down.py`：同一份算法算兩邊，寫 `data/big_down_model.json`、`data/big_up_model.json`，每 30 天重訓。
- 同一份資料（到 2026-12-23）：期數、大跌次數、訓練期間的比例、校準每一組的實際比例和期數完全一樣。
  Python 用 scikit-learn 預設的設定會提早停，機會差 0.07 個百分點；讓 Python 也算到底以後，67 個數字最多差 1.6e-7。

### 提升樹的訓練、股票期貨名單（2026-12-24 換，有實測）

使用者 2026-12-24：「所有的程式都改rust版並優化」，取代 2026-12-21 的「樹存成檔、Rust 算」。

- `crates/nn/src/hgb.rs` 照 scikit-learn 1.9.1 的直方圖提升樹重寫（分界、抽樣的亂數、小數點進位、平手時選哪一個）。
  和 `ml/gbdt_train.py` 存的樹一個節點一個節點比：1,728、1,696、8,404 個節點全部相同。
  紙上交易每月重訓：Python 43 秒、最多 2.58 GB → Rust 約 20 秒、0.33 GB。
- `fincial futures-list`（`crates/app/src/paper/futures.rs`）取代 `ml/stock_futures_check.py`：同一天的 81 檔全部相同，多抓到 2327。

### 短期反彈，加上另一邊「漲多拉回」（2026-12-24 換，有實測）

- `fincial rebound`（`crates/app/src/stockturn/rebound.rs`）取代 `ml/free_turning.py` 裡每晚還在用的第 4 項；其他項目都是考過沒採用的研究，不再每月重跑。
- 同一份資料（到 2026-12-23）：5,248 筆候選完全相同，5 天漲跌（除以波動）最多差 7e-12；名單 93 期、每期 3.2 檔、命中率 54.3% 相同。
  Python 多 5 筆，都是 7769（2024-11 上市，只有 522 天）：Python 要滿 300 天、Rust 要滿 750 天，和每晚列名單的規定一致，所以照 Rust 的。
- 速度：Python 826 秒（含其他研究項目）→ Rust 22 秒。
- 「漲多拉回」用同一段程式、把漲跌反過來算，考過沒過（[事先登記](preregistration/pullback_5d.md)）。

### 個股方向模型（2026-12-24 換，有實測）

- `fincial stock-direction`（`crates/app/src/paper/dirtrain.rs`）取代 `ml/stock_direction.py`：跑贏加權指數、會漲的機會（到下次換股日），和 5、10 個交易日跑贏的機會。
- 同一份資料：一個月 6,447＋3,134 筆、5 日 39,054 筆、10 日 19,502 筆，筆數和平常的比例完全相同。
  係數和「讓 Python 也算到底」的最多差 3e-6；Python 平常的設定會提早停，係數差到 0.09，但猜的成績一樣（AUC 0.5324 和 0.5321，Brier 都是 0.2471）。
- 每月陪考、每次都輸的五個備選（集成、多空狀態、波動加權、依情境分開、等權重標籤）不再陪考；以前的成績在 Git 紀錄和 `stock_direction_v2.md`、`v3.md`。
- 速度：Rust 10 秒；Python 只做同樣的部分要 80 秒以上。

### 2026-12-26 新加的，一開始就是 Rust

- `fincial market-vol`（`crates/app/src/marketvol`）：照選擇權的價格修正大盤一個月的漲跌幅度。和考試程式同一份程式；
  逐年重算 2019–2022、2023–2026 年，誤差和考試的數字相同（0.1125、0.1372）。
- `fincial stock-think`（`crates/app/src/stockthink`）：核心 AI 每晚自己寫公式、對答案、換代。第一次開始約 7 分鐘、1.1 GB，之後每晚不到 1 分鐘。
  考試的 5 組各 50 個公式，正式的程式重算出來完全相同。
- `fincial futures-list` 改用每晚收好的期交所行情，不再下載；同樣的日子重算，81 檔的 4 種數字完全相同。

## 還是 Python 的每晚步驟

沒有了（2026-12-24）。每晚、每月會跑的程式都是 Rust，`fincial daily` 不再需要 Python，也拿掉了「Rust 失敗時改跑 Python」的備案。

`ml/` 裡剩下的是做完的研究：每一個都事先登記、只考一次，不能重考，所以留著當紀錄，不改寫。

## AI 核心的股票檢驗

- 以後要用的樣本直接從 `fincial_app::shape::build`（或 `build_as_of`）拿，不再用 `ml/stock_dir_export.py`、`ml/stock_path_export.py`。
- 已經跑完、只跑一次的檢驗（個股一個月方向、一天一天往前推）照事先設定用當時的 CSV，不重跑。

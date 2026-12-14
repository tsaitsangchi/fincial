# 每晚的工作改成 Rust（2026-12-14 起）

使用者 2026-12-14：「用 Rust 重算的 53,242 筆，和原本 Python 算的完全一樣。就將程式改為rust」「此系統以rust為主」「核心AI也以rust為主」。

## 規則

- 一次換一塊。換之前，同一份資料上 Rust 和 Python 的結果要一樣（數字差在 1e-9 以內、空值位置一樣、名單一樣），換了頁面的數字不會變。
- 比對用的 Python 只是拿來對照（一次性的檢查程式放在暫存資料夾，不放進專案）。
- 換好的步驟，Python 版先留著當備案（Rust 的結果沒有或太舊時才用，並在每晚的紀錄裡寫出來）；確定穩定後再拿掉。
- 新的研究、檢驗一律用 Rust（`crates/cli/examples/`），不再寫 Python 匯出。

## 已經是 Rust 的

| 項目 | 指令／位置 |
|---|---|
| 資料同步、選股範圍、大盤特徵、個股面板 | `fincial sync`、`universe`、`market-features`、`stock-features` |
| 風險模型（訓練、每天的風險報告） | `fincial train`、`risk`（`ml/train_parity.py` 只拿來和 scikit-learn 對照） |
| 大盤 5 天漲跌機會 | `fincial market-next5` |
| AI 核心（小神經網路、自我進化、書庫找段落） | `crates/nn`、`crates/app/src/library/` |
| **形狀比對的圖庫**（2026-12-14 換） | `fincial shape-library`（`crates/app/src/shape.rs`）；`ml/shape_analog.py` 讀 `data/shape_library.json`／`.bin` |

### 形狀比對的圖庫怎麼換的（2026-12-14，有實測）

- `shape::build` 是 `ml/shape_analog_check.py` 的 `build()` 的 Rust 版：56,941 筆全部對上，形狀等欄位最大差 1.9e-12，
  20 天內轉向、20 天後漲、5 天內轉向、第幾天轉向完全一樣，空值位置一樣（`crates/cli/examples/shape_parity.rs`）。Rust 20 秒、Python 約 85 秒。
- 頁面用的圖庫是 Python 12-03 存的（其實只用到 12-02 的價格；「第幾天轉向」是之後補的，用到 12-03）。
  Rust 用 `--as-of 2026-12-02 --t30-as-of 2026-12-03 --built 2026-12-03` 重建：56,433 個例子全部對上，
  之後 30 天的走勢（float32）1,692,990 格完全一樣，其他欄位一樣。
- 2026 年的 4,492 個查詢，在兩個圖庫上找最像的 200 個：每一個都相同、順序也相同，上漲、轉向的比例差 0。
- 每晚的「形狀比對圖庫」步驟：圖庫超過 30 天才重建（和以前 Python 的快取一樣），下一次大約 2027-01-04。

## 還是 Python 的每晚步驟（建議的順序）

| 步驟 | 程式 | 行數 | 說明 |
|---|---|---|---|
| 個股拐點燈號 | `ml/stock_turning.py` | 983（另用 shape_analog、turning_points、stock_model…） | 頁面上個股的燈號、機會、比較圖、名單、預測對帳。分三塊換：① 找最像的 200 個和機會、比較圖 ② 每檔今天的位置與指標 ③ 舊名單的檢驗、反彈名單、燈號歷程、記帳 |
| 大盤方向機率 | `ml/direction_today.py` | 52 | 小 |
| 休市日 | `ml/market_calendar.py` | 82 | 小（要上網抓證交所休市日） |
| 備份實際紀錄 | `ml/export_live_record.py` | 90 | 小 |
| 自動校正 | `ml/live_calibration.py` | 279 | 好幾個步驟都讀它的結果 |
| 拐點燈號（大盤） | `ml/turning_points.py` | 539 | |
| 實際結果檢討 | `ml/live_review.py` | 332 | |
| 一致性檢查 | `ml/consistency_check.py` | 645 | |
| 紙上交易 | `ml/paper_trade.py` | 832 | |
| 權證組合 | `ml/warrants.py` | 1,095 | 要上網抓證交所、櫃買中心的資料 |
| 每月重訓 | `ml/stock_direction.py`、`ml/big_down.py`、`ml/free_turning.py` | 376、102、422 | 用到 scikit-learn 的邏輯迴歸（Rust 已經有對得上的版本） |

## AI 核心的股票檢驗

- 以後要用的樣本直接從 `fincial_app::shape::build`（或 `build_as_of`）拿，不再用 `ml/stock_dir_export.py`、`ml/stock_path_export.py`。
- 已經跑完、只跑一次的檢驗（個股一個月方向、一天一天往前推）照事先設定用當時的 CSV，不重跑。

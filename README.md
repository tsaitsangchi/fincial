# fincial

台股資料與風險工具（Rust + SQLite）。資料來自 FinMind 免費版。

**本工具不預測漲跌。** 經過多輪事先設定門檻的實驗，大盤方向與個股超額報酬都無法以現有資料穩定預測（扣成本後）。
可以預測、也通過保留期驗證的是**風險**，所以工具只做三件事：

1. **風險報告**：大盤與個股未來 20 日的預測波動、個股極端漲跌機率
2. **決策建議**：分散程度提醒、每檔波動加權權重、組合預估波動與達到目標波動所需的持股比例
3. **紙上交易紀錄**：每天的預測寫入資料庫，之後用實際結果評估

所有實驗與結果見 [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md)。

## 架構

| 套件 | 內容 |
|---|---|
| `crates/core` | 領域型別、台股規則（升降單位、漲跌停、交易成本）、組合 |
| `crates/storage` | SQLite（rusqlite bundled）、migration（`PRAGMA user_version`，目前 v9） |
| `crates/data` | FinMind 客戶端、增量同步（`sync_log`）、額度用完時等待 |
| `crates/features` | 含息還原、大盤特徵、個股面板、財報特徵、技術指標、風險推論、決策模型 |
| `crates/cli` | `fincial` 指令 |
| `ml/` | Python（只用於訓練與實驗）：訓練結果以 JSON 係數寫入 `risk_models`，Rust 讀取推論 |
| `scripts/` | 每日更新與排程 |

設計原則：
- **跨平台**：純 Rust 與 SQLite，日後可包成 Android、Windows、iOS；推論不依賴 Python。
- **不偷看未來**：每個特徵都記錄可取得日期（美股與總體資料延後一日、季報以法定期限 + 1 日），以密集截止日測試與突變測試檢查。
- **選股範圍**：每月依過去 60 日成交金額選 150 檔候選（含已下市股票，避免倖存者偏差），資料完整的取前 100 檔。

## 安裝

```bash
# Rust（stable）
cargo build --release -p fincial-cli

# Python（訓練用）
python3 -m venv ml/.venv
ml/.venv/bin/pip install -r ml/requirements.txt
```

FinMind token 放在環境變數 `FINMIND_TOKEN`（例如寫在 `~/.bashrc`），**不要提交到版本控制**。資料庫預設在 `data/fincial.db`（可用 `--db` 或 `FINCIAL_DB` 指定）。

## 第一次下載資料

免費版每小時 600 次請求，完整下載需要數天；`--wait` 會在額度用完時自動等待後繼續。

```bash
fincial sync securities             # 證券清單與下市名單
fincial sync market --wait          # 指數、法人、融資融券、期貨籌碼、美股、匯率、債券、利率、原油、黃金
fincial sync options --wait         # 台指選擇權、台指期每日加總
fincial sync all-prices --wait      # 全部上市櫃普通股日 K（約 2,800 次）
fincial universe                    # 建立候選池
fincial sync universe --wait        # 候選池的除權息、法人、融資融券、本益比、營收、財報、籌碼等
fincial universe                    # 資料補齊後重建選股範圍
fincial market-features             # 大盤特徵與標籤
fincial stock-features              # 個股面板
ml/.venv/bin/python ml/risk_train.py   # 訓練風險模型，寫入 risk_models
fincial risk                        # 第一次風險報告
```

## 每日使用

```bash
scripts/install_cron.sh             # 安裝排程：平日 22:30 執行 scripts/daily.sh
```

`scripts/daily.sh` 依序：同步大盤 → 同步選股範圍 → 更新選股範圍 → 特徵 → 面板 →（超過 30 天自動重新訓練並檢查 Rust/Python 一致性）→ 風險報告（補上漏掉的交易日）→ 決策建議 →（週一）紙上交易評估 → 備份。

- 同一時間只會跑一個（flock）；某步失敗會繼續，用已有資料產生報告
- 紀錄：`data/logs/daily_YYYY-MM-DD.log`；報告：`data/risk_report_YYYY-MM-DD.txt`
- 設定 `FINCIAL_HOLDINGS="2330,2317,2454"`（逗號分隔，可加 `FINCIAL_TARGET_VOL`，預設 0.15）會對自己的持股產生決策建議，寫入 `data/decision_YYYY-MM-DD.txt`

手動查詢：

```bash
fincial risk                                   # 最新一天的風險報告
fincial risk --date 2026-11-27                 # 指定日期
fincial decide --holdings 2330,2317,2454 --target-vol 0.15
fincial status                                 # 各資料表筆數
fincial show 2330 --last 20                    # 最近 20 日 K 與除權息
```

### 備份

```bash
fincial backup                                 # 寫到 data/backups，保留最近 3 份
fincial backup --dir /mnt/d/fincial-backups --keep 5
```

每日排程最後會自動備份。備份用 `VACUUM INTO` 取一致的快照（同步進行中也可以執行），通過 `quick_check` 才保留。
預設目錄與資料庫在同一顆硬碟，只能防誤刪或檔案損壞；要防硬碟故障，請設定 `FINCIAL_BACKUP_DIR` 到另一顆硬碟或雲端同步資料夾。

## 已驗證與未驗證

| 項目 | 狀態 |
|---|---|
| 大盤 20 日波動預測 | ✅ 優於過去波動（RMSE 0.342 vs 0.401） |
| 個股 20 日波動預測 | ✅ 驗證期 7/8 年、保留期 4/4 年 |
| 個股極端漲跌機率 | ✅ BSS 約 +0.03；**對稱**，高風險股大漲與大跌機率都高 |
| 波動加權 | ✅ 波動與最大回落都比等權重小 |
| 目標波動（平均相關版本） | ✅ 驗證期 7/8 年、保留期 3/4 年落在目標 ±25% |
| 大盤大跌機率 | ⚠ 未通過，只作參考 |
| 大盤方向、個股超額報酬、技術指標、週期、交互特徵 | ❌ 未通過，工具不提供 |

注意：
- 預估波動在波動急升時可能偏低；`decide` 會比較持股近 20 日的實際波動，明顯偏高時提醒。
- 驗證只代表歷史上成立，不是保證。

## 資料表（主要）

| 資料表 | 內容 |
|---|---|
| `securities`、`daily_bars`、`dividend_events`、`corporate_actions` | 證券、日 K、除權息、減資與分割 |
| `market_series` | 大盤與總體序列（`series` 例：`us:^VIX:close`、`fx:USD:spot_sell`） |
| `stock_institutional`、`stock_margin`、`stock_valuation`、`monthly_revenue`、`stock_shareholding` | 個股籌碼、估值、營收、外資持股 |
| `stock_series` | 財報、資產負債、現金流量、股利政策、當沖、借券等長格式資料（含 `available` 可取得日期） |
| `universe` | 每月選股範圍（`liquidity_rank`、`complete`、`rank`） |
| `feature_values`、`labels` | 大盤特徵與未來報酬標籤 |
| `stock_panel` | 個股面板（每檔每日特徵與 1／10／20／40 日標籤） |
| `risk_models` | 訓練好的係數（JSON） |
| `risk_predictions` | 每日風險預測（紙上交易紀錄；`risk-v1-walkforward` 為回測） |
| `sync_log` | 增量同步紀錄 |

## FinMind 免費版的限制

- 漲跌停價、還原股價、持股分級、市值等為付費資料：漲跌停與還原由本工具自行計算。
- 加權指數成交金額有 52 天為 0，視為缺值。
- 法人資料從 2012 年 7 月開始，個股面板從此時起算。

## 跨平台建置

```bash
# Windows（在 Linux／WSL 上交叉編譯）
sudo apt install mingw-w64
rustup target add x86_64-pc-windows-gnu
cargo build --release -p fincial-cli --target x86_64-pc-windows-gnu
# → target/x86_64-pc-windows-gnu/release/fincial.exe
```

已在 Windows 上實際執行並比對：同一份資料庫，`fincial.exe decide` 與 Linux 版輸出完全相同。
資料庫請放在 Windows 本機磁碟（不要透過 `\\wsl$` 網路路徑開啟，WAL 模式在網路檔案系統上不安全）。
Android 需要 Android NDK（`aarch64-linux-android`）；每日排程 `scripts/daily.sh` 是 bash，Windows 上需改用工作排程器。

## 測試

```bash
cargo test --workspace
```

包含台股規則、還原報酬、各特徵不偷看未來（密集截止日）、決策模型等測試。

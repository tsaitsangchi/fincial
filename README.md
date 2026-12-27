# fincial

[![CI](https://github.com/tsaitsangchi/fincial/actions/workflows/ci.yml/badge.svg)](https://github.com/tsaitsangchi/fincial/actions/workflows/ci.yml)

台股資料與風險工具（Rust + SQLite）。資料來自證交所、櫃買中心和 FinMind 免費版（[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)）。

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
| `crates/data` | 證交所與櫃買中心的全市場資料、FinMind 客戶端、增量同步（`sync_log`）、額度用完時等待 |
| `crates/features` | 含息還原、大盤特徵、個股面板、財報特徵、技術指標、風險推論、決策模型 |
| `crates/app` | 應用層：風險報告、決策建議等計算，回傳結構化結果（可序列化成 JSON），給 CLI 與之後的 GUI／手機 app 共用 |
| `ui/` | 共用畫面（HTML／JS）：桌面版與網頁版 |
| `apps/desktop` | 桌面版（Tauri 2）；同一個函式庫也可打包 Android |
| `crates/cli` | `fincial` 指令（只負責排版；`risk`、`decide` 加 `--json` 輸出結構化結果） |
| `ml/` | Python（只用於研究、驗證與一致性比對；日常使用不需要） |
| `scripts/` | 每日更新與排程 |

設計原則：
- **跨平台**：純 Rust 與 SQLite，日後可包成 Android、Windows、iOS；訓練與推論都不依賴 Python。
- **不偷看未來**：每個特徵都記錄可取得日期（美股與總體資料延後一日、季報以法定期限 + 1 日），以密集截止日測試與突變測試檢查。
- **選股範圍**：每月依過去 60 日成交金額選 150 檔候選（含已下市股票，避免倖存者偏差），資料完整的取前 100 檔。
- **名單範圍**（2026-12-23 起）：看好／不看好名單、個股燈號、續看和對應的權證看得更廣——成交金額前 300 名裡，進過候選池、資料完整的（約 270 檔）。
  風險、跑贏大盤、轉向、權證組合這些模型照舊只看選股範圍。
- **不看好名單旁邊的參考**（2026-12-24 起）：名單上的股票常常沒有認售權證，所以另外列最多 10 檔名次也在後面、燈號是綠色系、買得到認售權證的股票。
  只當參考：名單、名次、紙上交易都不變（[規則](docs/preregistration/stock_range_300.md)）。

## 安裝

```bash
# Rust（stable）
cargo build --release -p fincial-cli

# Python（選用：研究、驗證與一致性比對）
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
fincial market-next5                # 大盤之後 5 個交易日漲 ≥ 2%、盤整、跌 ≤ −2% 的機會，和會不會大動
fincial big-move                    # 大漲、大跌預警：大盤兩週後漲、跌超過 5% 的機會
fincial stock-features              # 個股面板
fincial feeds read                  # 讀 RSS、AI 研究、GitHub、Hugging Face（docs/LIBRARY.md「每晚自動讀」）
fincial wiki read --minutes 60      # 讀維基百科的投資、預測、AI 條目；wiki books 放進書庫
fincial extra read                  # 個股期貨、臺指選擇權、注意股、處置股、庫藏股、集保（docs/DATA_SOURCES.md）
fincial extra catalog               # 看官方資料的目錄有沒有新開放的（每週自動看一次，新的表當天就開始收）
fincial extra late                  # 早上收期交所前一個交易日的行情（每小時的排程會跑，收到了就不再連網）
fincial extra market                # 不連網：用收好的期交所行情，把個股期貨、選擇權的數字重算一次
fincial extra holders --from 資料夾 # 補以前的股權分散（每週一檔 holders_日期.csv；官方只給最新一週）
fincial model make                  # 把每晚的模型包成一個檔（docs/MODEL_FILE.md）
fincial train                       # 訓練風險模型，寫入 risk_models
fincial risk                        # 第一次風險報告
fincial market-vol                  # 大盤一個月的漲跌幅度：照選擇權的價格修正（docs/preregistration/market_intraday_vol.md）
fincial stock-think start           # 核心 AI 每晚自己寫公式、自己考、自己換（docs/preregistration/stock_think_live.md）
fincial plan --show --money 100000   # 今天要做的事：拿 10 萬元照名單買哪幾檔、幾股，手上的賣哪檔、留哪檔（網頁最上面的單子、AI 對話同一份）
fincial plan --show --money 100000 --fund   # 同一張單子，一半買 0050 放著、另一半照名單（網頁上是金額旁邊的「一半放 0050」）
```

## 每日使用

```bash
fincial daily                       # 同步 → 特徵 → （必要時）重新訓練 → 風險報告 → 決策建議 → 備份
fincial daily --skip-sync           # 不連網路同步，只用已有資料重算
scripts/install_cron.sh             # Linux／WSL：平日 22:30 執行 scripts/daily.sh（準備環境後呼叫 fincial daily）
```

`fincial daily` 依序：同步大盤 → 同步選股範圍 → 更新選股範圍 → 特徵 → 5 天漲跌機會 → 面板 →（模型超過 30 天時重新訓練）→ 風險報告（補上漏掉的交易日）→ 決策建議 → 紙上交易評估 → 書庫閉環 → 大腦重讀資料 → 備份。
書庫閉環不讀股市資料的前段（讀書、自我測驗、AI 核心演化）從同步開始就在背景同時跑（[docs/LIBRARY.md](docs/LIBRARY.md)）。

- 每一步是獨立的子程序：某步失敗（例如額度用完）會繼續，用已有資料產生報告，下次自動補齊
- 同一時間只會跑一個（`data/logs/daily.lock` 檔案鎖，最多等 4 小時）
- 紀錄：`data/logs/daily_YYYY-MM-DD.log`；報告：`data/risk_report_YYYY-MM-DD.txt`（都放在資料庫所在目錄）
- 環境變數：`FINCIAL_HOLDINGS="2330,2317,2454"`（逗號分隔）會對自己的持股產生決策建議（`data/decision_YYYY-MM-DD.txt`）；`FINCIAL_TARGET_VOL`（預設 0.15）；`FINCIAL_BACKUP_DIR`

Windows 工作排程器（在命令提示字元執行一次；FinMind token 用 `setx FINMIND_TOKEN ...` 設為使用者環境變數）：

```
schtasks /Create /TN fincial-daily /SC WEEKLY /D MON,TUE,WED,THU,FRI /ST 22:30 /TR "C:\fincial\fincial.exe --db C:\fincial\data\fincial.db daily"
```

手動查詢：

```bash
fincial risk                                   # 最新一天的風險報告
fincial risk --date 2026-11-27                 # 指定日期
fincial decide --holdings 2330,2317,2454 --target-vol 0.15
fincial decide --holdings 2330,2454 --json     # JSON 輸出（給其他程式或 app）
fincial watch add 00632R 0050                  # 自選清單：選股範圍以外也要每天同步的股票或 ETF
fincial sync watchlist --wait                  # 立即同步自選清單（日 K、除權息、法人、融資融券、減資）
fincial evaluate                               # 紙上交易評估（每個模型版本：預測 vs 已實現結果）
fincial status                                 # 各資料表筆數
fincial show 2330 --last 20                    # 最近 20 日 K 與除權息
```

### 備份

```bash
fincial backup                                 # 寫到資料庫所在目錄的 backups，保留最近 3 份
fincial backup --dir /mnt/d/fincial-backups --keep 5
```

`fincial daily` 最後會自動備份（預設在資料庫所在目錄的 `backups`）。備份用 `VACUUM INTO` 取一致的快照（同步進行中也可以執行），通過 `quick_check` 才保留，
再壓縮成 `.db.gz`（約剩三成）；還原時先解壓縮：`gunzip -k fincial_….db.gz`。
預設目錄與資料庫在同一顆硬碟，只能防誤刪或檔案損壞；要防硬碟故障，請設定 `FINCIAL_BACKUP_DIR` 到另一顆硬碟或雲端同步資料夾。

### 訓練與一致性

`fincial train` 以 Rust 訓練全部風險模型（最小平方法用 QR 分解、L2 邏輯迴歸用牛頓法），
`ml/train_parity.py` 以 scikit-learn 重新擬合比對：

```bash
fincial train --dry-run --out data/rust_train.json
ml/.venv/bin/python ml/train_parity.py
```

2026-11-30 檢查：最小平方法係數相對誤差約 1e-14；邏輯迴歸與收緊收斂條件的 scikit-learn 相差 < 1e-4。
scikit-learn 預設設定（lbfgs、tol 1e-4）其實沒有收斂（同一目標函數下 Rust 的值較低、梯度約 1e-7），
收斂後的解在驗證期的個股極端漲跌 BSS 為 +0.0395（原本 +0.0393），8/8 年為正。

### 選股範圍以外的持股（ETF、反向 ETF）

- 先加入自選清單（`fincial watch add 0050 00632R`），每日排程會同步它們的日 K。
- 一般股票與 ETF：沒有模型預測，用最近 60 日的實際波動估計（標示「估計」），組合波動改用持股之間實際的 60 日相關；**未經驗證**。
- 反向／槓桿 ETF（代號 00…R／00…L）：不放進權重，另外列出近 60 日波動、與股票部位的相關與 β。本工具不建議避險比例（那等於預測方向）。反向與槓桿 ETF 每日重設，長期持有會偏離指數倍數。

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
| `list_range` | 每月名單範圍：成交金額前 300 名裡進過候選池的（`complete` 是資料齊不齊） |
| `feature_values`、`labels` | 大盤特徵與未來報酬標籤 |
| `stock_panel` | 個股面板（每檔每日特徵與 1／10／20／40 日標籤） |
| `risk_models` | 訓練好的係數（JSON） |
| `risk_predictions` | 每日風險預測（紙上交易紀錄；`risk-v1-walkforward` 為回測） |
| `stock_rank_log` | 核心 AI 每晚的名次（開盤前記下，20 個交易日後對答案；`fincial stock-rank`） |
| `stock_rank_shadow_log` | 同一晚用以前的範圍（約 100 檔）排的名次，不顯示；新名單比較差就照事先寫好的條件換回來 |
| `market_light_log` | 大盤燈號每晚說的整排機會（第 5 天、第 6–30 天；開盤前記下，之後和實際比對；`fincial market-next5`） |
| `sync_log` | 增量同步紀錄（資料集名稱加 `#checked` 的是「一週查一次的資料上次查是哪天」；`TaiwanStockPrice#event` 是日 K 看到除權息、減資的最後一天） |

## FinMind 免費版的限制

- 漲跌停價、還原股價、持股分級、市值等為付費資料：漲跌停與還原由本工具自行計算。
- 加權指數成交金額有 52 天為 0，視為缺值。
- 法人資料從 2012 年 7 月開始，個股面板從此時起算。
- 每小時 600 次請求（空的回答也算；FinMind 的計數大約慢 10 秒，所以一小時內有時會多送幾百次才被擋）。
  一次查全部股票的寫法免費版不能用，每檔每個資料集都要各送一次。
- 每晚同步（2026-12-17 起，使用者同意「很少變的資料改成一週抓一次」）：
  - 每晚都抓：日 K、法人、融資融券、本益比、外資持股、借券成交、借券賣出餘額、當沖。2026-12-22 起這 8 種改從證交所、櫃買中心
    的全市場表格拿（平常一晚 17 個請求），沒拿到的才向 FinMind 逐檔抓（[docs/DATA_SOURCES.md](docs/DATA_SOURCES.md)）。
  - 一週查一次，照股票代號分散到一週的 7 天：除權息結果、減資、月營收、季報三種、股利政策、暫停融券。
    月營收、季報、股利政策、暫停融券原本的「離上次資料太近不查」照舊，過了以後才一週查一次。
  - 除權息、減資那天，FinMind 日 K 的漲跌是 0，「收盤 − 漲跌」和前一天的收盤對不上；日 K 看到就當晚補查除權息結果和減資，
    價格還原不會晚（有實測：台積電 2026-12-10、8299 2026-12-15）。官方的日 K 表直接寫明除權息，更不會漏。
  - 每晚約 1,650 次 → 約 1,200 次，少等一次額度（約 1 小時）。第一次（2026-12-17 晚上）每檔都還沒查過，照舊全部查，
    隔天起才分散。2026-12-22 起每日資料改用官方的，個股部分剩約 170 次
    （副本上實測 143 次、13 秒，加上每晚抽查 21 次），不用等額度。
  - 當天的每日資料晚上 9 點半以後才齊。白天手動同步只會抓到前一天，不會存到還沒定稿的數字。
  - 當沖：2026-12-22 起每晚從官方拿當天的（12-23 起核心 AI 的名單先不用它，過去的資料不齊會偷看未來；副本上實測 148 檔裡 147 檔有當天的；沒有的用 7 個交易日內最新的一筆）。
    當天是初步的數字，3 個交易日後改成定稿。研究用的當沖比例在最後一筆資料以後不補 0。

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
Android（NDK r27c，aarch64、API 24 以上；2026-11-30 已可編譯，SQLite 與 TLS 的 C 程式碼都能以 NDK 編譯，尚未在實機執行）：

```bash
scripts/build_android.sh          # NDK 位置：ANDROID_NDK_HOME（預設 ~/Android/android-ndk-r27c）
```

## 桌面版與網頁版（同一套畫面）

畫面在 `ui/`，桌面版（Tauri）與網頁版（`fincial serve`）共用；計算都呼叫 `crates/app`，與 CLI 相同。
兩者都**只讀取資料、不寫入紙上交易紀錄**（那由 `fincial daily` 負責）。分頁：今日重點、今日風險、我的持股、操作建議、個股燈號、權證、風險預測對帳、AI 對話、讀書。
「今日重點」「操作建議」「權證」最上面是同一張單子「今天要做的事」：填一次金額，就寫買哪幾檔、幾股、哪檔賣、哪檔留著，做完打勾，下一張單子會接著算；權證在券商 App 上買不到，按一下就換成下一順位；想要一半放 0050、另一半照名單，在金額旁邊勾一下（預設是全部照名單）（`crates/app/src/plan.rs`；金額、打勾和手上有什麼只存在瀏覽器裡）。
「AI 對話」是和系統的大腦（Rust，`crates/app/src/brain.rs`）對話：用系統自己的數字回答，不用付費 AI，見 [docs/BRAIN.md](docs/BRAIN.md)。

### 網頁版（電腦瀏覽器、iPhone）

```bash
fincial serve                                   # 只限本機：瀏覽器開 http://localhost:8787
FINCIAL_WEB_PASSWORD='自訂密碼' fincial serve --bind 0.0.0.0:8787   # 讓同一個 Wi-Fi 的手機連線（必須設密碼）
```

自動啟動（WSL／Linux，需啟用 systemd）：

```bash
scripts/install_web_service.sh     # 產生隨機密碼（~/.config/fincial/web.env，權限 600）並安裝 systemd 使用者服務
cat ~/.config/fincial/web.env      # 查看密碼
systemctl --user status fincial-web
```

服務在 WSL 啟動時自動執行、當掉會自動重啟；每日排程編譯新版後會自動重新啟動服務。

iPhone：Safari 開 `http://<電腦的區域網路 IP>:8787`，輸入密碼（使用者名稱隨意），再按「分享 → 加入主畫面」，之後就像 app 一樣全螢幕開啟。

速度：瀏覽器接受時，網頁、程式和資料都用 gzip 壓縮（大約小到三分之一）；網頁檔和每晚更新的資料都有版本標記，沒變就不重傳；開頁時先開始抓資料（`ui/boot.js`），伺服器把每晚的資料檔和風險預測對帳的結果留在記憶體裡。
各分頁共用同一份資料 10 分鐘（重新整理頁面就重抓）；資料和持股都沒變時，切回分頁不重畫。
密碼以 HTTP Basic 傳送，只適合家用網路；**不要把這個埠開放到網際網路**（要在外面看，請用 Tailscale 這類私人網路）。

WSL2 預設是 NAT 網路，手機連不到 WSL 裡的服務。建議改用鏡像網路（Windows 11 22H2 以上），一次設定：
1. 在 Windows 的 `%UserProfile%\.wslconfig` 加入：
   ```
   [wsl2]
   networkingMode=mirrored
   ```
2. 在 PowerShell 執行 `wsl --shutdown`（**會中斷 WSL 內正在執行的下載與排程**，請在沒有工作時做），再重新開啟 WSL。
3. 以系統管理員身分在 PowerShell 允許這個埠：
   ```
   New-NetFirewallHyperVRule -Name fincial-web -DisplayName "fincial web" -Direction Inbound -VMCreatorId '{40E0AC32-46A5-438A-A0B2-2B479E8F2E90}' -Protocol TCP -LocalPorts 8787
   ```

### 桌面版（Tauri）

```bash
scripts/desktop.sh        # WSL／Linux 視窗，直接讀取 data/fincial.db（第一次需安裝系統函式庫，腳本會提示）
```

Windows 原生版：`cd apps/desktop && cargo build --release --target x86_64-pc-windows-gnu`（或從 GitHub Actions 的 `fincial-windows` 下載）。
資料庫位置：環境變數 `FINCIAL_DB`，沒有時從目前目錄與執行檔目錄往上找 `data/fincial.db`，再找 App 資料目錄。
資料庫在 WSL 裡時，Windows 版不要透過 `\\wsl$` 開啟（WAL 模式在網路檔案系統上不安全），請改用網頁版或 WSL 視窗版。
本機以 mingw 交叉編譯桌面版時請用 `--release`（桌面版同時是手機版的函式庫，除錯版匯出的符號超過 Windows DLL 的 65,535 上限；GitHub Actions 用 MSVC 不受影響）。

### 手機 app

- Android：`cd apps/desktop && cargo tauri android build --apk --target aarch64`（需 JDK 17、Android SDK、NDK；2026-11-30 已可打包，未在實機測試）。
- iOS：原生 app 需要 Mac（Xcode）與 Apple 簽章；目前以網頁版加入主畫面替代。

## 測試

GitHub Actions（`.github/workflows/ci.yml`）每次 push 會跑：Linux 測試與 clippy、Windows 原生編譯 CLI 與桌面版（可在 Actions 頁面下載 `fincial-windows`）、Android NDK 編譯檢查。


```bash
cargo test --workspace
```

包含台股規則、還原報酬、各特徵不偷看未來（密集截止日）、決策模型等測試。

#!/usr/bin/env bash
# 每日更新（Linux／WSL 的 cron 入口）：準備環境後執行 `fincial daily`。
#
# 實際步驟都在 Rust（crates/cli/src/daily.rs）：同步 → 特徵 → （必要時）重新訓練 → 風險報告
# （補上漏掉的交易日）→ 決策建議 →（週一）紙上交易評估 → 備份；同一時間只會跑一個（檔案鎖）。
# Windows 請用工作排程器直接執行：fincial.exe daily
#
# 用法：scripts/daily.sh              # 平日 22:30 的排程
#       scripts/daily.sh --catch-up   # 每小時：讀一次公告和新聞的 RSS、早上收期交所前一天的行情、交易日傍晚起先向 FinMind 拿當天的籌碼資料，
#                                     # 再看有沒有漏跑要補（見 scripts/install_cron.sh）：
#                                     # 最近一個平日 22:30 的更新沒有開始或中途中斷時才執行，同步只抓到那一天；
#                                     # 不用補跑時，接著讀維基百科（最多 8 分鐘，沒有該讀的就馬上結束）
#                                     # 每週一次自己找新網站來讀；週末、國定假日再讓老師把還沒讀過的書接著讀完
#
# - 有其他長時間同步（例如首次下載）在跑時先等待（最多 8 小時），避免搶用額度；補跑時不等，下一個小時再檢查
# - FINCIAL_HOLDINGS（例如 2330,2454,2317）、FINCIAL_TARGET_VOL、FINCIAL_BACKUP_DIR 可在環境中設定
# - 紀錄：data/logs/daily_YYYY-MM-DD.log；報告：data/risk_report_YYYY-MM-DD.txt
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
log="data/logs/daily_$(date +%F).log"

args=()
if [[ "${1:-}" == "--catch-up" ]]; then
  [[ -x target/release/fincial ]] || exit 0
  # 公告和新聞的 RSS 只留最近半天，每小時讀一次（讀書頁「每晚自動讀的 RSS」）；連不上也不影響補跑
  timeout 300 target/release/fincial feeds read --hourly > /dev/null 2>&1
  # 期交所當天的期貨、選擇權行情隔天早上約 6:36 才公布，只留一天：早上 7 點以後收一份，收到了就不再連網
  timeout 300 target/release/fincial extra late >> data/logs/extra.log 2>&1
  # 先用現有的程式判斷是否漏跑；不需要就直接結束（不編譯、不重啟網頁）
  if ! target/release/fincial daily --catch-up --check > /dev/null 2>&1; then
    # 官方沒有授權全市場表格的每日資料（借券成交、上市的法人／外資持股／借券賣出餘額、當沖）：交易日 17 點起，FinMind 一公布就先拿好，
    # 晚上的更新不用等額度。不是交易日、還沒到時間、都拿完了，馬上結束（子程序裡才載入 token）
    ( [[ -f ~/.bashrc ]] && source ~/.bashrc; timeout 4200 target/release/fincial sync evening >> data/logs/evening.log 2>&1 )
    timeout 720 target/release/fincial wiki read --minutes 8 > /dev/null 2>&1
    # 每週一次：從讀過的文章裡找大家推薦的網站，合格的加進每晚讀的清單（沒滿一週馬上結束）
    timeout 1200 target/release/fincial feeds scout >> data/logs/scout.log 2>&1
    # 週末、國定假日：老師接著讀還沒讀過的書，讀到下一個交易日的前一晚 12 點（別的時候、已經有人在讀，馬上結束）
    nice -n 15 target/release/fincial library mind --weekend >> data/logs/mind.log 2>&1
    exit 0
  fi
  pgrep -f "fincial sync universe --only" > /dev/null && exit 0
  echo "偵測到漏跑，開始補跑 $(date '+%F %T')" >> "$log"
  args=(--catch-up)
else
  for _ in $(seq 1 96); do
    pgrep -f "fincial sync universe --only" > /dev/null || break
    echo "等待其他同步結束… $(date '+%T')" >> "$log"
    sleep 300
  done
fi

# cron 的環境很精簡：載入 FINMIND_TOKEN（~/.bashrc 第一行）與 cargo 路徑
[[ -f ~/.bashrc ]] && source ~/.bashrc
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
export PATH="$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
# cron 的環境沒有這個設定，下面的 systemctl --user 會連不上，網站就一直用舊的程式（2026-12-24、12-25 兩晚都是）
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
before=$(stat -c %Y target/release/fincial 2>/dev/null || echo 0)
if ! cargo build -q --release -p fincial-cli >> "$log" 2>&1; then
  echo "編譯失敗 $(date '+%F %T')" >> "$log"
  exit 1
fi
# 網頁版服務改用剛編譯的程式：程式有更新時才重啟（沒有安裝服務時略過）
if [[ "$(stat -c %Y target/release/fincial 2>/dev/null || echo 0)" != "$before" ]]; then
  systemctl --user try-restart fincial-web.service 2>/dev/null || true
fi
target/release/fincial daily "${args[@]}" > /dev/null
code=$?
# 更新做完以後，老師接著讀書（懂意思；最多讀 60 分鐘、出題 10 分鐘，做完就關；沒裝老師或沒有該讀的馬上結束）
timeout 5400 nice -n 15 target/release/fincial library mind >> "$log" 2>&1
exit "$code"

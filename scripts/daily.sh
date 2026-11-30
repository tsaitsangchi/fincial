#!/usr/bin/env bash
# 每日更新（Linux／WSL 的 cron 入口）：準備環境後執行 `fincial daily`。
#
# 實際步驟都在 Rust（crates/cli/src/daily.rs）：同步 → 特徵 → （必要時）重新訓練 → 風險報告
# （補上漏掉的交易日）→ 決策建議 →（週一）紙上交易評估 → 備份；同一時間只會跑一個（檔案鎖）。
# Windows 請用工作排程器直接執行：fincial.exe daily
#
# - 有其他長時間同步（例如首次下載）在跑時先等待（最多 8 小時），避免搶用額度
# - FINCIAL_HOLDINGS（例如 2330,2454,2317）、FINCIAL_TARGET_VOL、FINCIAL_BACKUP_DIR 可在環境中設定
# - 紀錄：data/logs/daily_YYYY-MM-DD.log；報告：data/risk_report_YYYY-MM-DD.txt
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs

for _ in $(seq 1 96); do
  pgrep -f "fincial sync universe --only" > /dev/null || break
  echo "等待其他同步結束… $(date '+%T')" >> "data/logs/daily_$(date +%F).log"
  sleep 300
done

# cron 的環境很精簡：載入 FINMIND_TOKEN（~/.bashrc 第一行）與 cargo 路徑
[[ -f ~/.bashrc ]] && source ~/.bashrc
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
export PATH="$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
if ! cargo build -q --release -p fincial-cli >> "data/logs/daily_$(date +%F).log" 2>&1; then
  echo "編譯失敗 $(date '+%F %T')" >> "data/logs/daily_$(date +%F).log"
  exit 1
fi
# 網頁版服務改用剛編譯的程式（沒有安裝服務時略過）
systemctl --user try-restart fincial-web.service 2>/dev/null || true
exec target/release/fincial daily > /dev/null

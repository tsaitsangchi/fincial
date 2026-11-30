#!/usr/bin/env bash
# 重啟電腦或 WSL 後，接續選股範圍候選池（965 檔）的全部明細資料下載，完成後執行一次性的驗證流程。
# 已完成的部分依同步紀錄自動略過，不會重複使用額度。紀錄：data/sync_all_series.log、data/after_download_full.log
# 用法：nohup scripts/resume_download.sh > /dev/null 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
[[ -f ~/.bashrc ]] && source ~/.bashrc >/dev/null 2>&1
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
cd "$(dirname "$0")/.."
cargo build -q --release -p fincial-cli || exit 1
{
  echo "===== 接續下載 $(date '+%F %T')"
  for k in financials balance-sheet cash-flow dividend-policy lending sbl-balance day-trading short-suspension; do
    echo "=== $k ($(date '+%F %T'))"
    target/release/fincial sync universe --only "$k" --wait 2>&1 | grep -vE '寫入 [0-9]+ 筆$'
  done
  echo "全部完成 $(date '+%F %T')"
} >> data/sync_all_series.log 2>&1
target/release/fincial sync watchlist --wait >> data/sync_all_series.log 2>&1
ml/.venv/bin/python ml/stock_futures_check.py > data/stock_futures_check.log 2>&1
scripts/after_download_full.sh >> data/after_download_full.log 2>&1

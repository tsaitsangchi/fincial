#!/usr/bin/env bash
# 等首次 A 類資料下載結束後，執行股票期貨可行性檢查（一次性）。
set -uo pipefail
cd "$(dirname "$0")/.."
source ~/.bashrc 2>/dev/null || true
while pgrep -f "fincial sync universe --only" > /dev/null; do sleep 120; done
echo "下載結束 $(date '+%F %T')，開始股票期貨檢查"
ml/.venv/bin/python ml/stock_futures_check.py
echo "完成 $(date '+%F %T')"

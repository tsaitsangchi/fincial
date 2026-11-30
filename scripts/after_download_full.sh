#!/usr/bin/env bash
# 下載完成後的完整流程（一次性）：等 after_download.sh（股票期貨檢查）結束後，
# 重建個股面板 → 外資持股驗證 → 財報驗證 → 股票期貨第一階段。
# 重建面板時取得與 daily.sh 相同的鎖，避免和每日排程同時寫入。
set -uo pipefail
cd "$(dirname "$0")/.."
PY=ml/.venv/bin/python
while pgrep -f "scripts/after_download.sh" > /dev/null || pgrep -f "fincial sync universe --only" > /dev/null; do sleep 120; done
echo "===== 開始 $(date '+%F %T')"
step() { local name=$1; shift; echo; echo "===== $name $(date '+%T')"; "$@" || echo "!!! $name 失敗"; }
mkdir -p data/logs
step "重建個股面板" flock data/logs/daily.lock target/release/fincial stock-features
step "新資料驗證（含 C. 外資持股）" $PY ml/new_data_validation.py
step "財報與籌碼驗證" $PY ml/fundamentals_validation.py
if [[ -f data/stock_futures_check.json ]]; then
  step "股票期貨第一階段" $PY ml/stock_futures_stage_a.py
else
  echo "!!! 沒有 data/stock_futures_check.json，略過股票期貨第一階段"
fi
echo "===== 全部完成 $(date '+%F %T')"

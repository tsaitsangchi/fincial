#!/usr/bin/env bash
# 每日更新：同步資料 → 重算特徵 → 風險報告（補上漏掉的交易日）→ 決策建議 → 備份。
#
# - 由 cron 每個交易日晚上執行（見 scripts/install_cron.sh），也可以手動執行。
# - 同一時間只會有一個在跑（flock）；有其他長時間同步在跑時先等待（最多 8 小時）。
# - 某個同步步驟失敗（例如額度用完）不會中斷：用已有的資料產生報告，下次會自動補齊。
# - 模型超過 30 天沒有重新訓練時，自動用 Python 重新訓練並檢查 Rust/Python 一致性。
# - 紀錄：data/logs/daily_YYYY-MM-DD.log；報告：data/risk_report_YYYY-MM-DD.txt
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/logs
exec >> "data/logs/daily_$(date +%F).log" 2>&1
echo "===== 開始 $(date '+%F %T')"

exec 9> data/logs/daily.lock
if ! flock -n 9; then
  echo "另一個 daily.sh 正在執行，略過"
  exit 0
fi

# 等其他長時間同步（例如首次下載）結束，避免搶用額度
for _ in $(seq 1 96); do
  pgrep -f "fincial sync universe --only" > /dev/null || break
  echo "等待其他同步結束… $(date '+%T')"
  sleep 300
done

# cron 的環境很精簡：載入 FINMIND_TOKEN（~/.bashrc 第一行）與 cargo 路徑
[[ -f ~/.bashrc ]] && source ~/.bashrc
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
export PATH="$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
cargo build -q --release -p fincial-cli || { echo "編譯失敗"; exit 1; }
FINCIAL=target/release/fincial
PY=ml/.venv/bin/python
DB=data/fincial.db

step() {
  local name=$1; shift
  echo "--- $name $(date '+%T')"
  if ! "$@"; then echo "!!! $name 失敗（繼續下一步）"; fi
}

step "同步大盤" $FINCIAL sync market
step "同步選股範圍個股" $FINCIAL sync universe --current --wait
step "更新選股範圍" $FINCIAL universe
step "大盤特徵" $FINCIAL market-features
step "個股面板" $FINCIAL stock-features

# 每月重新訓練：最新模型的訓練資料超過 30 天（或還沒有模型）
trained=$($PY -c "import sqlite3; r=sqlite3.connect('$DB').execute('SELECT MAX(trained_through) FROM risk_models').fetchone()[0]; print(r or '')")
if [[ -z "$trained" ]] || (( ( $(date +%s) - $(date -d "$trained" +%s) ) / 86400 > 30 )); then
  echo "--- 重新訓練風險模型（上次訓練資料到 ${trained:-無}）"
  step "訓練" $PY ml/risk_train.py
  step "一致性檢查用推論" $FINCIAL risk
  step "Rust/Python 一致性" $PY ml/risk_parity.py
fi

report="data/risk_report_$(date +%F).txt"
if $FINCIAL risk --catch-up > "$report"; then
  echo "--- 風險報告：$report"
else
  echo "!!! 風險報告失敗"
fi

# 決策建議：設定 FINCIAL_HOLDINGS（例如 2330,2454,2317）與 FINCIAL_TARGET_VOL（預設 0.15）
if [[ -n "${FINCIAL_HOLDINGS:-}" ]]; then
  step "決策建議" bash -c "$FINCIAL decide --holdings '$FINCIAL_HOLDINGS' --target-vol '${FINCIAL_TARGET_VOL:-0.15}' > data/decision_$(date +%F).txt"
fi

# 每週一評估紙上交易紀錄
if [[ $(date +%u) == 1 ]]; then
  step "紙上交易評估" bash -c "$PY ml/risk_evaluate.py > data/risk_evaluation_$(date +%F).txt"
fi
# 每日備份（保留最近 3 份；FINCIAL_BACKUP_DIR 可指定另一顆硬碟）
step "備份資料庫" $FINCIAL backup

echo "===== 結束 $(date '+%F %T')"

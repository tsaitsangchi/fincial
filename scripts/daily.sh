#!/usr/bin/env bash
# 每日更新：同步資料 → 重算特徵 → 風險報告（Rust 推論，寫入 risk_predictions）→ 決策建議。
# 模型超過 30 天沒有重新訓練時，自動用 Python 重新訓練並檢查 Rust/Python 一致性。
# 免費版 FinMind 額度下，個股同步約需 1 小時；建議在晚上或隔天早上執行。
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build -q --release -p fincial-cli
FINCIAL=target/release/fincial
PY=ml/.venv/bin/python
DB=data/fincial.db

$FINCIAL sync market
$FINCIAL sync universe --current --wait
$FINCIAL universe
$FINCIAL market-features > /dev/null
$FINCIAL stock-features > /dev/null

# 每月重新訓練：最新模型的訓練資料超過 30 天（或還沒有模型）
trained=$($PY -c "import sqlite3; r=sqlite3.connect('$DB').execute('SELECT MAX(trained_through) FROM risk_models').fetchone()[0]; print(r or '')")
if [[ -z "$trained" ]] || (( ( $(date +%s) - $(date -d "$trained" +%s) ) / 86400 > 30 )); then
  echo "重新訓練風險模型（上次訓練資料到 ${trained:-無}）"
  $PY ml/risk_train.py
  $FINCIAL risk > /dev/null
  $PY ml/risk_parity.py
fi

$FINCIAL risk | tee "data/risk_report_$(date +%F).txt"

# 決策建議：設定 FINCIAL_HOLDINGS（例如 2330,2454,2317）與 FINCIAL_TARGET_VOL（預設 0.15）
if [[ -n "${FINCIAL_HOLDINGS:-}" ]]; then
  $FINCIAL decide --holdings "$FINCIAL_HOLDINGS" --target-vol "${FINCIAL_TARGET_VOL:-0.15}" \
    | tee "data/decision_$(date +%F).txt"
fi

# 每週一評估紙上交易紀錄
if [[ $(date +%u) == 1 ]]; then
  $PY ml/risk_evaluate.py | tee "data/risk_evaluation_$(date +%F).txt"
fi

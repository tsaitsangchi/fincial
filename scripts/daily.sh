#!/usr/bin/env bash
# 每日更新：同步資料 → 重算特徵 → 產生風險報告（寫入 risk_predictions）。
# 免費版 FinMind 額度下，個股同步約需 1 小時；建議在晚上或隔天早上執行。
set -euo pipefail
cd "$(dirname "$0")/.."

cargo build -q --release -p fincial-cli
FINCIAL=target/release/fincial

$FINCIAL sync market
$FINCIAL sync universe --current --wait
$FINCIAL universe
$FINCIAL market-features > /dev/null
$FINCIAL stock-features > /dev/null
ml/.venv/bin/python ml/risk_report.py | tee "data/risk_report_$(date +%F).txt"

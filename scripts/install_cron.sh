#!/usr/bin/env bash
# 安裝每日排程：
# - 週一到週五 22:30 執行 scripts/daily.sh（FinMind 當天的盤後資料通常已更新）
# - 漏跑補跑：開機（WSL 啟動）5 分鐘後、以及每小時 15 分，執行 scripts/daily.sh --catch-up；
#   只有最近一個平日 22:30 的更新沒有開始或中途中斷時才真的執行（同步只抓到那一天），否則立即結束。
#   電腦在 22:30 關機或睡眠時，開機後會補上那一天；連續好幾天沒開，只能補最近一天（之前的無法事後補記）。
# 重複執行會覆蓋舊的 fincial 排程，不影響其他 crontab 項目。
# 移除：crontab -l | grep -v -E 'fincial-(daily|catchup)' | crontab -
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
lines="30 22 * * 1-5 $root/scripts/daily.sh # fincial-daily
@reboot sleep 300 && $root/scripts/daily.sh --catch-up # fincial-catchup
15 * * * * $root/scripts/daily.sh --catch-up # fincial-catchup"
{ crontab -l 2>/dev/null | grep -v -E 'fincial-(daily|catchup)' || true; echo "$lines"; } | crontab -
echo "已安裝排程："
crontab -l | grep -E 'fincial-(daily|catchup)'

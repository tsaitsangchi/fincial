#!/usr/bin/env bash
# 安裝每日排程：週一到週五 22:30 執行 scripts/daily.sh（FinMind 當天的盤後資料通常已更新）。
# 重複執行會覆蓋舊的 fincial 排程，不影響其他 crontab 項目。
# 移除：crontab -l | grep -v 'fincial-daily' | crontab -
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
line="30 22 * * 1-5 $root/scripts/daily.sh # fincial-daily"
{ crontab -l 2>/dev/null | grep -v 'fincial-daily' || true; echo "$line"; } | crontab -
echo "已安裝排程："
crontab -l | grep fincial-daily

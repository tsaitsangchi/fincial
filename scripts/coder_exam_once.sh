#!/usr/bin/env bash
# 一次性：等某一天的每日更新跑完 → 關掉網頁版 → 用 qwen3:8b 考「寫 Rust」→ 不論結果，網頁版都開回來。
#
# 規則照 docs/preregistration/rust_writer.md 的「qwen3:8b」一節：
#   - 考試本身會先看可用記憶體，不到 7,000 MB 就不考（照實記在紀錄裡）；
#   - 同一個原因（--why）中斷過，下次用同一個原因再跑會接著考，不重來。
# 網頁版平常開著時記憶體不夠開 8b，所以考試期間關掉網頁版（使用者 2026-12-16 選「週六清晨跑」）。
#
# 用法：scripts/coder_exam_once.sh <要等的每日更新日期 YYYY-MM-DD> [最晚開始的時間，預設隔天 06:00]
#   排程（一次性，重開機就沒了）：
#   systemd-run --user --on-calendar='2026-12-18 23:00' --unit=fincial-coder-exam \
#     --working-directory="$PWD" "$PWD/scripts/coder_exam_once.sh" 2026-12-18
#   FINCIAL_EXAM_TRY=1：試跑流程，不關網頁版，只跑不用模型的 `fincial coder check`
#
# 紀錄：data/logs/coder_exam_<日期>.log；考試結果：data/coder_bench_qwen3-8b.json
set -uo pipefail
cd "$(dirname "$0")/.."
day="${1:?要給每日更新的日期，例如 2026-12-18}"
latest="${2:-$(date -d "$day +1 day" +%F) 06:00}"
try="${FINCIAL_EXAM_TRY:-0}"
mkdir -p data/logs
log="data/logs/coder_exam_${day}.log"
say() { echo "$(date '+%F %T') $*" >> "$log"; }

# systemd 排程的環境很精簡：補上 Rust 工具鏈的路徑和使用者的 systemd（沙盒的記憶體上限要用）
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
export PATH="$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

daily="data/logs/daily_${day}.log"
stop_at=$(date -d "$latest" +%s)
say "開始$( ((try)) && echo "（試跑）")：等 ${daily} 跑完；最晚 ${latest} 要開始，不然這次不考"
until grep -q "^===== 結束" "$daily" 2>/dev/null && ! pgrep -f "fincial daily" > /dev/null; do
  if (( $(date +%s) >= stop_at )); then
    say "到 ${latest} 每日更新還沒跑完，這次不考（網頁版沒動）"
    exit 0
  fi
  sleep 60
done
say "每日更新跑完了：$(grep "^===== 結束" "$daily" | tail -1)"

had_ollama=0
pgrep -x ollama > /dev/null && had_ollama=1
web=0
(( ! try )) && systemctl --user is-active --quiet fincial-web.service && web=1
finish() {
  trap - EXIT
  # 考試自己開的本機模型會自己關；被中斷時可能留下來，這裡補關（考試前本來就開著的不動）
  if (( ! had_ollama )) && pgrep -x ollama > /dev/null; then
    pkill -x ollama
    say "關掉這次開的本機模型"
  fi
  if (( web )); then
    systemctl --user start fincial-web.service
    say "網頁版開回來了（$(systemctl --user is-active fincial-web.service)）"
  fi
}
trap finish EXIT
trap 'say "被中斷"; exit 143' TERM INT HUP

if (( web )); then
  systemctl --user stop fincial-web.service
  say "關掉網頁版，等 30 秒讓記憶體放出來"
  sleep 30
fi
say "可用記憶體 $(awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo) MB（要 ≥ 7000）"
if (( try )); then
  target/release/fincial coder check >> "$log" 2>&1
else
  # 最多 14 小時（預估 9–10 小時）；超過就停，網頁版照樣開回來，之後用同一個原因再跑會接著考
  timeout --signal=TERM 14h target/release/fincial coder bench --why "qwen3:8b 第一次" --model qwen3:8b >> "$log" 2>&1
fi
say "結束（結束碼 $?）"

#!/usr/bin/env bash
# 一次性：用 qwen3:8b 考「寫 Rust」，不論結果，最後都把動過的東西還原。兩種跑法：
#   - 預設：等某一天的每日更新跑完 → 關掉網頁版 → 考 → 網頁版開回來（使用者 2026-12-16 選「週六清晨跑」）。
#   - FINCIAL_EXAM_KEEP_WEB=1：網頁版不關，等可用記憶體夠了（例如 GitLab 停了）就開始考
#     （使用者 2026-12-16 說「先停 GitLab」；2026-12-17 選「今晚更新後考」，網頁版和 GitLab 都不關）。
#
# 規則照 docs/preregistration/rust_writer.md 的「qwen3:8b」一節：
#   - 考試本身會先看可用記憶體，不到 7,000 MB 就不考（照實記在紀錄裡）；
#   - 同一個原因（--why）中斷過，下次用同一個原因再跑會接著考，不重來；
#   - 同一個原因已經考完，就不再考（再跑會從頭考、蓋掉結果），網頁版也不動。
#
# 用法：scripts/coder_exam_once.sh <日期 YYYY-MM-DD> [最晚開始的時間，預設隔天 06:00]
#   預設跑法：日期是要等的那一天的每日更新。FINCIAL_EXAM_KEEP_WEB=1：日期只用在紀錄檔名。
#   排程（一次性，重開機就沒了）：
#   systemd-run --user --on-calendar='2026-12-18 23:00' --unit=fincial-coder-exam \
#     --working-directory="$PWD" "$PWD/scripts/coder_exam_once.sh" 2026-12-18
#   FINCIAL_EXAM_UNTIL='YYYY-MM-DD HH:MM'：到這個時間還沒考完就先停，之後用同一個原因再跑會接著考
#   FINCIAL_EXAM_TRY=1：試跑流程，不關網頁版，只跑不用模型的 `fincial coder check`
#   FINCIAL_EXAM_NEED_MB：FINCIAL_EXAM_KEEP_WEB=1 時要等到的可用記憶體（預設 7500；試跑時可以調低）
#   FINCIAL_EXAM_KEEP_WEB=1 時，data/logs/coder_exam_<日期>.hold 存在就先不開始（機器上還有別的重工作，
#   會拖慢考試、多出超時；那邊做完把檔案刪掉就開始）
#   FINCIAL_EXAM_AFTER_DAILY=1（配 FINCIAL_EXAM_KEEP_WEB=1）：也要等 data/logs/daily_<日期>.log 跑完
#   （排程在每日更新開始前後都一樣：建置還沒跑完、每日更新還沒開始時，不會先考）
#
# 紀錄：data/logs/coder_exam_<日期>.log；這個程式結束時（不論結果）留下 data/logs/coder_exam_<日期>.done
# 考試結果：data/coder_bench_qwen3-8b.json
set -uo pipefail
cd "$(dirname "$0")/.."
day="${1:?要給日期，例如 2026-12-18}"
latest="${2:-$(date -d "$day +1 day" +%F) 06:00}"
try="${FINCIAL_EXAM_TRY:-0}"
keep_web="${FINCIAL_EXAM_KEEP_WEB:-0}"
after_daily="${FINCIAL_EXAM_AFTER_DAILY:-0}"
until_at="${FINCIAL_EXAM_UNTIL:-}"
why="qwen3:8b 第一次"
mkdir -p data/logs
log="data/logs/coder_exam_${day}.log"
marker="data/logs/coder_exam_${day}.done"
hold="data/logs/coder_exam_${day}.hold"
say() { echo "$(date '+%F %T') $*" >> "$log"; }
mem_mb() { awk '/^MemAvailable/ {print int($2 / 1024)}' /proc/meminfo; }
# 每日更新在跑嗎：只認指令開頭就是 fincial daily 的（別的程式指令裡剛好有這幾個字不算）
nightly_running() { pgrep -f '^([^ ]*/)?fincial daily( |$)' > /dev/null; }
# 同一個原因已經考完了嗎（考完的紀錄有 finished）
finished() {
  python3 - "$why" <<'PY'
import json, sys
try:
    b = json.load(open("data/coder_bench_qwen3-8b.json", encoding="utf-8"))
except Exception:
    sys.exit(1)
sys.exit(0 if b.get("why") == sys.argv[1] and b.get("finished") else 1)
PY
}
trap 'touch "$marker"' EXIT

# systemd 排程的環境很精簡：補上 Rust 工具鏈的路徑和使用者的 systemd（沙盒的記憶體上限要用）
[[ -f ~/.cargo/env ]] && source ~/.cargo/env
export PATH="$HOME/.cargo/bin:/usr/local/bin:/usr/bin:/bin:$PATH"
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=$XDG_RUNTIME_DIR/bus}"

if (( ! try )) && finished; then
  say "「${why}」已經考完了，不再考（網頁版沒動）"
  exit 0
fi
stop_at=$(date -d "$latest" +%s)
daily="data/logs/daily_${day}.log"
daily_done() { grep -q "^===== 結束" "$daily" 2>/dev/null; }
if (( keep_web )); then
  need="${FINCIAL_EXAM_NEED_MB:-7500}"   # 考試自己要 ≥ 7,000 MB；等的時候多留一點
  say "開始$( ((try)) && echo "（試跑）")，網頁版不關：$( ((after_daily)) && echo "等 ${daily} 跑完、")等可用記憶體 ≥ ${need} MB（現在 $(mem_mb) MB）$([[ -e "$hold" ]] && echo "、等 ${hold} 刪掉")；最晚 ${latest} 要開始，不然這次不考"
  until { (( ! after_daily )) || daily_done; } && [[ ! -e "$hold" ]] && (( $(mem_mb) >= need )) && ! nightly_running; do
    if (( $(date +%s) >= stop_at )); then
      say "到 ${latest} 還不能開始（$( ((after_daily)) && ! daily_done && echo "每日更新還沒跑完，")可用記憶體 $(mem_mb) MB$([[ -e "$hold" ]] && echo "，${hold} 還在")），這次不考"
      exit 0
    fi
    sleep 30
  done
  (( after_daily )) && say "每日更新跑完了：$(grep "^===== 結束" "$daily" | tail -1)"
  say "可以開始了：可用記憶體 $(mem_mb) MB"
else
  say "開始$( ((try)) && echo "（試跑）")：等 ${daily} 跑完；最晚 ${latest} 要開始，不然這次不考"
  until daily_done && ! nightly_running; do
    if (( $(date +%s) >= stop_at )); then
      say "到 ${latest} 每日更新還沒跑完，這次不考（網頁版沒動）"
      exit 0
    fi
    sleep 60
  done
  say "每日更新跑完了：$(grep "^===== 結束" "$daily" | tail -1)"
fi

# 最多 14 小時（預估 9–10 小時）；有 FINCIAL_EXAM_UNTIL 就到那時為止
limit=$((14 * 3600))
if [[ -n "$until_at" ]]; then
  left=$(( $(date -d "$until_at" +%s) - $(date +%s) ))
  (( left < limit )) && limit=$left
fi
if (( limit < 600 )); then
  say "離 ${until_at} 不到 10 分鐘，這次不考"
  exit 0
fi

had_ollama=0
pgrep -x ollama > /dev/null && had_ollama=1
web=0
(( ! try && ! keep_web )) && systemctl --user is-active --quiet fincial-web.service && web=1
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
  touch "$marker"
}
trap finish EXIT
trap 'say "被中斷"; exit 143' TERM INT HUP

if (( web )); then
  systemctl --user stop fincial-web.service
  say "關掉網頁版，等 30 秒讓記憶體放出來"
  sleep 30
fi
say "可用記憶體 $(mem_mb) MB（要 ≥ 7000）"
if (( try )); then
  target/release/fincial coder check >> "$log" 2>&1
else
  say "最多考到 $(date -d "@$(( $(date +%s) + limit ))" '+%F %T')（沒考完的話，之後用同一個原因再跑會接著考）"
  timeout --signal=TERM "${limit}s" target/release/fincial coder bench --why "$why" --model qwen3:8b >> "$log" 2>&1
fi
say "結束（結束碼 $?）"
if finished; then
  say "「${why}」考完了"
fi

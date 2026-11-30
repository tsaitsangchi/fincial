#!/usr/bin/env bash
# 安裝並啟動網頁版的 systemd 使用者服務（WSL 啟動時自動執行，當掉會自動重啟）。
# - 第一次執行時產生隨機密碼，存在 ~/.config/fincial/web.env（權限 600）；之後不會覆蓋。
# - 查看密碼：cat ~/.config/fincial/web.env
# - 狀態／紀錄：systemctl --user status fincial-web；journalctl --user -u fincial-web
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
[[ -x target/release/fincial ]] || cargo build --release -p fincial-cli

ENV_DIR=$HOME/.config/fincial
ENV_FILE=$ENV_DIR/web.env
mkdir -p "$ENV_DIR"
chmod 700 "$ENV_DIR"
if [[ ! -f $ENV_FILE ]]; then
  umask 077
  PW=$(python3 -c "import secrets,string;a=string.ascii_lowercase+string.digits;print('-'.join(''.join(secrets.choice(a) for _ in range(4)) for _ in range(3)))")
  printf 'FINCIAL_WEB_PASSWORD=%s\nFINCIAL_DB=%s\n' "$PW" "$ROOT/data/fincial.db" > "$ENV_FILE"
  unset PW
  echo "已產生網頁密碼：cat $ENV_FILE 查看"
fi
chmod 600 "$ENV_FILE"

UNIT_DIR=$HOME/.config/systemd/user
mkdir -p "$UNIT_DIR"
sed "s#%h/project/fincial#$ROOT#" scripts/fincial-web.service > "$UNIT_DIR/fincial-web.service"
systemctl --user daemon-reload
systemctl --user enable --now fincial-web.service
systemctl --user --no-pager status fincial-web.service | head -5

#!/usr/bin/env bash
# 開啟桌面版（WSL／Linux 視窗，直接讀取 data/fincial.db）。
# 第一次需要安裝系統函式庫：
#   sudo apt install -y libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libayatana-appindicator3-dev libxdo-dev
set -euo pipefail
cd "$(dirname "$0")/.."
if ! pkg-config --exists webkit2gtk-4.1; then
  echo "缺少桌面版需要的系統函式庫，請先執行："
  echo "  sudo apt install -y libwebkit2gtk-4.1-dev libgtk-3-dev librsvg2-dev libayatana-appindicator3-dev libxdo-dev"
  exit 1
fi
export FINCIAL_DB="${FINCIAL_DB:-$PWD/data/fincial.db}"
cd apps/desktop
cargo build --release
exec target/release/fincial-desktop

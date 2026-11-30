#!/usr/bin/env bash
# 以 Android NDK 交叉編譯（aarch64、API 24 以上）。
# NDK 位置：ANDROID_NDK_HOME（預設 ~/Android/android-ndk-r27c）。
# 用法：scripts/build_android.sh            # 編譯 fincial 指令
#       scripts/build_android.sh check      # 只檢查能否編譯
set -euo pipefail
cd "$(dirname "$0")/.."
NDK=${ANDROID_NDK_HOME:-$HOME/Android/android-ndk-r27c}
BIN=$NDK/toolchains/llvm/prebuilt/linux-x86_64/bin
[[ -x $BIN/aarch64-linux-android24-clang ]] || { echo "找不到 NDK：$NDK（請設定 ANDROID_NDK_HOME）"; exit 1; }
rustup target list --installed | grep -q aarch64-linux-android || rustup target add aarch64-linux-android
export CC_aarch64_linux_android=$BIN/aarch64-linux-android24-clang
export AR_aarch64_linux_android=$BIN/llvm-ar
export CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER=$BIN/aarch64-linux-android24-clang
if [[ ${1:-} == check ]]; then
  cargo check -p fincial-cli --target aarch64-linux-android
else
  cargo build --release -p fincial-cli --target aarch64-linux-android
  echo "→ target/aarch64-linux-android/release/fincial"
fi

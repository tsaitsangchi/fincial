//! 桌面版的進入點（手機版由 Tauri 直接呼叫 `fincial_desktop_lib::run`）。

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

fn main() {
    fincial_desktop_lib::run()
}

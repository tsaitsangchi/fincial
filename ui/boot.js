"use strict";
// 網頁版：頁面程式（app.js）還在下載、解析時，就先開始抓開頁要用的資料；app.js 的 take() 會接手，每份只用一次。
// 桌面版直接呼叫 Rust，不用先抓。
if (!window.__TAURI__) {
  window.__early = {};
  for (const cmd of ["risk", "advice", "health", "warrants", "turning", "stock_turning", "live_review", "next5"]) {
    window.__early[cmd] = fetch(`api/${cmd}`);
  }
}

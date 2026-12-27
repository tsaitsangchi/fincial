"use strict";

// 診斷：把前端錯誤與頁面載入送到 Rust 端的紀錄（除錯版會印在主控台）
const uiLog = (message) => window.__TAURI__?.core.invoke("ui_log", { message: String(message) }).catch(() => {});
window.addEventListener("error", (e) => uiLog(`error: ${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener("unhandledrejection", (e) => uiLog(`unhandled: ${e.reason}`));
uiLog(`load ${location.href}`);

// 讀伺服器的回應；失敗時丟出伺服器的說明文字
async function readJson(res) {
  const text = await res.text();
  if (!res.ok) throw text || `HTTP ${res.status}`;
  return JSON.parse(text);
}

// 桌面版（Tauri）直接呼叫 Rust；網頁版（fincial serve）改用 HTTP，同一套畫面。
// 網頁版不用參數的資料用 GET：瀏覽器會記住，資料沒變時伺服器只回「沒變」，不重新下載。
// 會改資料的功能（書庫、回饋）帶寫入標頭：別的網站帶不了自訂標頭，伺服器不收沒有標頭的
// 寫程式（coder）也帶：會開本機模型、用很多 CPU，不讓別的網站叫得動
const WRITE_CMDS = new Set(["library_delete", "feeds_drop", "library_requeue", "brain_feedback", "library_fetch", "coder", "code_check"]);
const postHeaders = (cmd) => ({ "Content-Type": "application/json", ...(WRITE_CMDS.has(cmd) ? { "X-Fincial-Write": "1" } : {}) });
const invoke = window.__TAURI__
  ? (cmd, args) => window.__TAURI__.core.invoke(cmd, args)
  : async (cmd, args) => readJson(await (args === undefined
    ? fetch(`api/${cmd}`)
    : fetch(`api/${cmd}`, { method: "POST", headers: postHeaders(cmd), body: JSON.stringify(args) })));

// boot.js 在開頁時先開始抓的資料（只有網頁版）；每份只用一次，之後照常抓
const early = (!window.__TAURI__ && window.__early) || {};
function take(cmd) {
  const res = early[cmd];
  delete early[cmd];
  return res ? res.then(readJson) : invoke(cmd);
}
// 每晚更新一次的大份資料：同一次開頁時各分頁共用，切換分頁不再重新下載（10 分鐘後或重新整理頁面就重抓）。
// 同時要同一份資料只抓一次；抓失敗的不留，下次再試。畫面只讀這些資料、不改動它們。
const SHARED = new Set(["risk", "advice", "live_review", "stock_turning", "chart_compare", "warrants", "turning", "next5", "plan"]);
const SHARED_TTL = 10 * 60 * 1000;
const shared = new Map();
function load(cmd) {
  if (!SHARED.has(cmd)) return take(cmd);
  const hit = shared.get(cmd);
  if (hit && Date.now() - hit.at < SHARED_TTL) return hit.promise;
  const promise = take(cmd);
  shared.set(cmd, { at: Date.now(), promise });
  promise.catch(() => {
    if (shared.get(cmd)?.promise === promise) shared.delete(cmd);
  });
  return promise;
}

// 資料和持股都沒變時，切回分頁不重畫：馬上出現，也保留原本捲動的位置、展開的段落和選的股票。
// changed() 回傳這次的鍵（畫完再 drawn.set 記下）；和上次畫的一樣就回傳 null。
const drawn = new Map();
const holdingsText = () => {
  try {
    return localStorage.getItem(HOLDINGS_KEY) ?? "";
  } catch (_) {
    return "";
  }
};
function changed(tab, inputs) {
  const key = [...inputs, holdingsText()];
  const prev = drawn.get(tab);
  return prev && prev.length === key.length && prev.every((v, i) => v === key[i]) ? null : key;
}

// 很長的清單分批畫：先畫最前面的，其他的等畫面出來後再一批批補上，切換分頁不會卡住。
// 同一個名字重新開始畫（例如資料更新）時，舊的那一輪就停下來。
const drawing = new Map();
function drawInBatches(name, items, put, size = 3) {
  const token = {};
  drawing.set(name, token);
  let i = 0;
  const next = () => {
    if (drawing.get(name) !== token || i >= items.length) return;
    put(items.slice(i, (i += size)));
    setTimeout(next, 0);
  };
  requestAnimationFrame(() => setTimeout(next, 0));
}
// 數字格式化：重複使用同一個格式化器（toLocaleString 每次都重建一個，表格一多就很慢）
const NUM_FORMATS = new Map();
function fmtNum(x, opts) {
  const key = opts ? JSON.stringify(opts) : "";
  let f = NUM_FORMATS.get(key);
  if (!f) NUM_FORMATS.set(key, (f = new Intl.NumberFormat("zh-TW", opts)));
  return f.format(x);
}
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 0) => (x == null || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(digits)}%`);
// 另一邊的機會（漲跌、跑贏跑輸都寫時）：先四捨五入一邊，另一邊是 100 減它，加起來剛好 100%。和大腦的 pct_rest 相同
const pctRest = (x) => (x == null || Number.isNaN(x) ? "—" : `${100 - Number((x * 100).toFixed(0))}%`);
const signedPct = (x) => (x == null || Number.isNaN(x) ? "—" : `${x >= 0 ? "+" : ""}${(x * 100).toFixed(2)}%`);
const num = (x, digits = 3, sign = false) =>
  x == null || Number.isNaN(x) ? "—" : `${sign && x >= 0 ? "+" : ""}${x.toFixed(digits)}`;
const STATE_LABEL = { Normal: "風險正常", Elevated: "風險偏高", Extreme: "風險很高" };
const HOLDINGS_KEY = "fincial.holdings";
const TARGET_KEY = "fincial.target";

let riskReport = null;

function showError(err) {
  const box = $("error");
  box.textContent = String(err);
  box.hidden = false;
}

function clearError() {
  $("error").hidden = true;
}

function cell(text, cls) {
  const td = document.createElement("td");
  if (text instanceof Node) td.append(text);
  else td.textContent = text;
  if (cls) td.className = cls;
  return td;
}

// 收盤價（兩位小數）；日期早於報告日期時附上日期，避免誤以為是當天價格
function closeCell(close, asOf) {
  const td = document.createElement("td");
  td.className = "num";
  if (!close) {
    td.textContent = "—";
    return td;
  }
  td.textContent = fmtNum(close.price, { minimumFractionDigits: 2, maximumFractionDigits: 2 });
  if (asOf && close.date < asOf) {
    const d = document.createElement("span");
    d.className = "hint";
    d.textContent = ` ${close.date.slice(5)}`;
    d.title = `最後收盤日 ${close.date}`;
    td.append(d);
  }
  return td;
}

function stockRow(s) {
  const tr = document.createElement("tr");
  tr.append(cell(s.stock_id), cell(s.name), cell(s.industry, "industry"), closeCell(s.close, riskReport?.market_date),
    cell(monthly(s.pred_vol), "num"), cell(pct(s.p_extreme), "num"));
  return tr;
}

function fillStocks(tbody, list) {
  tbody.replaceChildren(...list.map(stockRow));
}

// 一年的漲跌幅度（年化波動）→ 一個月大約上下幾 %（大約三分之二的時候，一個月的漲跌會在這個範圍內）
// 美股 1900 年以來的檢查（docs/preregistration/dow_crash_check.md，2026-12-15）：只加說明，機率和範圍不改
const US_DOWN_NOTE = "美股 1900 年以來的檢查：像 1987、2020 那樣突然的崩盤，事前不會升高";
// 過去說得最高的那一組，實際發生的有沒有明顯比較少（差 3 個百分點以上）：有的話，今天更高的數字實際上可能沒有那麼高
const moveOver = (b) => b.calib_max != null && b.calib_max_actual != null && b.calib_max - b.calib_max_actual > 0.03;
// 大漲、大跌預警旁邊的小字：兩邊同一種寫法
const moveHint = (b, day, word) => `有歷史驗證（${word}模型）；平常約 ${pct(b.base)}`
  + (b.calib_max != null && b.p > b.calib_max ? `；比過去驗證過的都高，${moveOver(b) ? "實際可能比較低" : "驗證的依據比較少"}` : "")
  + (b.date && b.date !== day ? `（${b.date} 的資料）` : "");
const US_RANGE_NOTE = "美股 1900 年以來用同一種算法檢查，範圍常常偏窄，大跌時更窄";
const monthly = (v) => (v == null || Number.isNaN(v) ? "—" : `${(v * Math.sqrt(20 / 252) * 100).toFixed(0)}%`);
// 比較的白話：正數寫「多 x%」、負數寫「少 x%」
const moreLess = (x, digits = 2) => (x == null || Number.isNaN(x) ? "—" : `${x >= 0 ? "多" : "少"} ${pct(Math.abs(x), digits)}`);
// 價格：1,000 以上取整數，其餘最多兩位小數
const priceFmt = (x) => (x == null ? "—" : x >= 1000 ? fmtNum(Math.round(x))
  : fmtNum(x, { maximumFractionDigits: x >= 100 ? 1 : 2 }));
// 日期：和資料同一年只寫「月/日」，否則加上年份
const dateShort = (d, asOf) => (asOf && d.slice(0, 4) === asOf.slice(0, 4)
  ? `${+d.slice(5, 7)}/${+d.slice(8, 10)}` : `${d.slice(0, 4)}/${+d.slice(5, 7)}/${+d.slice(8, 10)}`);

// 轉折位置的白話句子（大盤與個股共用），例如：
// 「10/6 最高 49,823，跌到 11/20 最低 36,033，跌了 28%；現在 41,540，已從最低點反彈 15%。要漲到 43,240（還差 4%），才算確認轉成上漲的大波段。」
// 有 retPrice（最低點之後的最高收盤，或最高點之後的最低收盤）而且現在離它 1% 以上時，說明現在的價格是從那裡回頭的
// （使用者 2026-12-08 要求），例如「之後反彈到 12/3 的 42,043（從最低點漲了 17%），接著 2 個交易日又跌了 8%，所以現在是 38,886，比最低點高 8%。」
function swingSentence(s, asOf) {
  const d = (x) => dateShort(x, asOf);
  const move = pct(Math.abs(s.extPrice / s.pivotPrice - 1));
  const back = Math.abs(s.latest / s.extPrice - 1);
  const gap = Math.abs(s.confirm / s.latest - 1);
  const need = pct(gap, gap < 0.01 ? 1 : 0); // 不到 1% 時多一位小數，避免顯示成「還差 0%」
  const ret = s.retPrice ? Math.abs(s.latest / s.retPrice - 1) : 0;
  const days = s.retDays ? ` ${s.retDays} 個交易日` : "";
  if (s.fromHigh) {
    const now = ret >= 0.01
      ? `之後反彈到 ${d(s.retDate)} 的 ${priceFmt(s.retPrice)}（從最低點漲了 ${pct(s.retPrice / s.extPrice - 1)}），`
        + `接著${days}又跌了 ${pct(ret)}，所以現在是 ${priceFmt(s.latest)}，${back < 0.005 ? "回到最低點附近" : `比最低點高 ${pct(back)}`}。`
      : `現在 ${priceFmt(s.latest)}，${back < 0.005 ? "就在最低點附近" : `已從最低點反彈 ${pct(back)}`}。`;
    return `${d(s.pivotDate)} 最高 ${priceFmt(s.pivotPrice)}，跌到 ${d(s.extDate)} 最低 ${priceFmt(s.extPrice)}，跌了 ${move}；`
      + now + `要漲到 ${priceFmt(s.confirm)}（還差 ${need}），才算確認轉成上漲的大波段。`;
  }
  const now = ret >= 0.01
    ? `之後拉回到 ${d(s.retDate)} 的 ${priceFmt(s.retPrice)}（從最高點跌了 ${pct(1 - s.retPrice / s.extPrice)}），`
      + `接著${days}又漲了 ${pct(ret)}，所以現在是 ${priceFmt(s.latest)}，${back < 0.005 ? "回到最高點附近" : `比最高點低 ${pct(back)}`}。`
    : `現在 ${priceFmt(s.latest)}，${back < 0.005 ? "就在最高點附近" : `已從最高點拉回 ${pct(back)}`}。`;
  return `${d(s.pivotDate)} 最低 ${priceFmt(s.pivotPrice)}，漲到 ${d(s.extDate)} 最高 ${priceFmt(s.extPrice)}，漲了 ${move}；`
    + now + `要跌到 ${priceFmt(s.confirm)}（還差 ${need}），才算確認轉成下跌的大波段。`;
}

// 各策略的白話說明（完整規則收在卡片下方）
const STRATEGY_PLAIN = {
  A: "用模型分數挑股：分數最高的 10 檔做多、最低的 10 檔做空，每 10 個交易日換一次",
  A2: "同 A，但每個月股票期貨到期後才換股，放到下次到期",
  B: "大盤特別會漲跌的時期，買進最近 5 天跌最多的 10 檔，放 5 天，並用台指期抵銷大盤的漲跌",
  C1: "綜合模型分數、外資持股變化、營收成長等挑股：最好的 10 檔做多、最差的 10 檔做空，每月到期後換股；不碰特別會漲跌的股票",
  C2: "同 C1，另外用台指期把大盤的漲跌抵銷掉",
  C3: "同 C1，但只挑股票期貨成交夠多的股票，用整數口數下單",
  C4: "只看兩件事挑股：營收比去年同期成長多少、外資最近 3 個月加碼多少；最好的 10 檔做多、最差的 10 檔做空，每月到期後換股",
  C5: "同 C4，但用整數口數下單",
  C6: "同 C4，但營收看三個指標，而且和同產業的股票比",
  C7: "同 C4，但營收看三個指標（不分產業）",
  C8: "做多同 C4；做空另外參考借券賣出的多寡和借券費用",
};
const strategyPlain = (s) => STRATEGY_PLAIN[s.strategy] ?? STRATEGY_PLAIN[s.strategy.split("-")[0]] ?? null;

// 快要確認轉向的股票：離「確認轉向的價位」不到 5%，依差距由小到大（只是整理現在的價格，不是預測）
// 一週內最可能確認轉向的股票：「一週內確認轉向的機會」≥ 50%，機會高的在前。使用者 2026-12-03 要求從一個月改成一週，
// 檢驗通過才換（docs/preregistration/turn_week.md：2016 年起，說 50% 以上的平均 62%，實際 61%；2021 年起平均每天約 2 檔）
const TURN_P = 0.5;
function nearTurn(stocks) {
  return (stocks ?? []).filter((x) => x.position && x.prob?.turn5 != null)
    .map((x) => ({ x, gap: Math.abs(x.position.confirm / x.position.latest - 1), p: x.prob.turn5 }))
    .filter((v) => v.p >= TURN_P).sort((a, b) => b.p - a.p);
}
// 機率的格子：沒有的顯示「—」；沒有通過歷史驗證的加註「僅供參考」
const probCell = (p, label) => (p == null ? "—" : `${pct(p)}${label && !label.startsWith("有歷史驗證") ? "（僅供參考）" : ""}`);
// 一個月後上漲／下跌的機會：核心 AI 排過的股票照名次換算（2026-12-22 起，docs/preregistration/stock_light_rank.md；見 aiLight）；
// 沒有排的（自選清單）和排名沒有算出來的日子照過去走勢比對（docs/preregistration/chart_up_down.md）
const upCell = (x) => probCell(x.prob?.up, x.prob?.up_label ?? "有歷史驗證");
const downCell = (x) => (x.prob?.up == null ? "—" : probCell(1 - Number(x.prob.up.toFixed(2)), x.prob?.up_label ?? "有歷史驗證"));
// 一個月跑贏、跑輸加權指數的機會：兩邊都寫（使用者 2026-12-24：「所有的說明都需要有漲跌對照」）
const beatCell = (p) => (p == null ? "—" : `${pct(p)}／${pctRest(p)}`);
const BEAT_TH = "接下來一個月：跑贏／跑輸大盤";
// 名單上寫的是那一邊的機會（做空、不看好是跌、跑輸）：兩邊都寫，前面是漲（跑贏）、後面是跌（跑輸），加起來 100%
const bothSides = (p, down) => (p == null ? "—" : down ? `${pctRest(p)}／${pct(p)}` : `${pct(p)}／${pctRest(p)}`);
// 一個月後上漲／下跌的機會：這檔有自己的數字就用它（和其他分頁一樣），沒有才用名單上寫的那一邊
const monthSides = (x, p, down) => (upChance(x) != null ? bothSides(upChance(x), false) : bothSides(p, down));
const MONTH_TH = "一個月後上漲／下跌的機會";
// 看好、不看好說的是比大盤強、弱，不是一定漲、一定跌
const BEAT_NOTE = "看好是說可能跑贏加權指數，不一定會漲：大盤偏跌時，跑贏的股票也可能下跌；不看好是說可能跑輸加權指數，不一定會跌：大盤偏漲時，跑輸的股票也可能上漲。";
const turnCell = (x) => (x.position && x.prob ? `${comingDir(x.position)} ${probCell(x.prob.turn, x.prob.turn_label)}` : "—");
// 一週內確認轉向的機會（docs/preregistration/turn_week.md；方向和一個月的相同，只寫機會）
const turn5Cell = (x) => (x.position ? probCell(x.prob?.turn5, x.prob?.turn5_label) : "—");
// 核心 AI 的名次，和在不在名單上（使用者 2026-12-24 問「由漲轉跌的為什麼不是做空的標的?」：
// 轉折是「會不會先碰到確認的價位」，名單照名次挑，兩件事放在一起看才不會誤會）
function rankCell(x, w) {
  const [rank, n] = [x.prob?.up_rank, x.prob?.up_n];
  if (rank == null) return "—";
  const d = byAi(w?.directional) ? w.directional : {};
  const on = (xs) => (xs ?? []).find((c) => c.stock_id === x.stock_id);
  const word = (c) => (c.side === "看多" ? "看好" : "不看好");
  const [top, kept] = [on(d.top), on(d.kept)];
  const tag = top ? `${word(top)}名單` : kept ? `${word(kept)}續看` : on(d.reference?.["看空"]) ? "不看好參考" : "";
  const span = el("span", { textContent: `${rank}／${n}` });
  if (tag) span.append(el("span", { className: "since", textContent: tag }));
  return span;
}
const RANK_NOTE = "「核心 AI 名次」：1 是最看好、最後一名是最不看好；做多、做空的名單只看這個名次，不看轉折的機會。";
const nearTarget = (p) => `${p.from_high ? "漲到" : "跌到"} ${priceFmt(p.confirm)} 就確認${p.from_high ? "轉成上漲" : "轉成下跌"}`;

// 接下來可能的轉向，用白話寫清楚：現在是下跌（從高點下來）→ 可能「由跌轉漲」；現在是上漲 → 可能「由漲轉跌」
// 「最近剛轉向」這類已經發生的事不列出來：落後資訊會讓人誤解（使用者要求：系統只講接下來的機率）
const comingDir = (p) => (p.from_high ? "由跌轉漲 ↑" : "由漲轉跌 ↓");
const dirCount = (xs) => {
  const up = xs.filter((p) => p.from_high).length;
  return `由跌轉漲 ${up} 檔、由漲轉跌 ${xs.length - up} 檔`;
};
// 我的持股：「我的持股」分頁輸入的股票（只存在這個瀏覽器），每檔現在的趨勢、接下來一個月的機率、現在的位置
function myHoldingsCard(stl) {
  let held = [];
  try {
    held = parseHoldings(localStorage.getItem(HOLDINGS_KEY) ?? "");
  } catch (_) {
    /* 讀不到時略過 */
  }
  if (!held.length || !stl?.stocks) return null;
  const all = new Map([...(stl.stocks ?? []), ...(stl.watch ?? [])].map((x) => [x.stock_id, x]));
  const rows = held.map((id) => {
    const x = all.get(id);
    if (!x) return [[id], ["—"], ["—"], ["—", "num"], ["—", "num"], ["—", "num"], ["—", "num"], ["不在觀察的股票，也不在自選清單：要先加入自選清單（fincial watch add 代號）才會有資料"]];
    const p = x.position;
    const probs = [[turnCell(x)], [upCell(x), "num"], [downCell(x), "num"], [beatCell(x.prob?.beat), "num"], [probCell(x.prob?.extreme), "num"]];
    if (!p) return [[`${x.stock_id} ${x.name}`], [lightEl(x)], ...probs, ["—"]];
    const where = swingSentence({
      fromHigh: p.from_high, pivotDate: p.pivot_date, pivotPrice: p.pivot_price,
      extDate: p.ext_date, extPrice: p.ext_price, latest: p.latest, confirm: p.confirm,
      retDate: p.ret_date, retPrice: p.ret_price, retDays: p.ret_days,
    }, stl.as_of);
    return [[`${x.stock_id} ${x.name}`], [lightEl(x)], ...probs, [where]];
  });
  return summaryCard(`我的持股（${held.length} 檔，資料到 ${stl.as_of}）`, [
    simpleTable([["股票"], ["接下來：燈號（和平常比）"], ["接下來一個月：轉折（確認轉向）"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], [BEAT_TH, "num"], ["接下來一個月：暴漲暴跌", "num"],
      ["現在：位置與確認價位"]], rows),
    Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "持股是你在「我的持股」分頁輸入的（只存在這個瀏覽器）。" + probNote(stl) + mirrorNote(held.map((id) => all.get(id)))
        + LIGHT_NOTE + "每檔股票要漲跌多少才算轉向，依它最近的漲跌幅度而定（至少 10%）；大盤是加權指數漲跌 10% 就算轉向。"
        + "價格是還原除權息後的價格。這是模型的判斷，不是投資建議。",
    }),
  ]);
}

// 個股燈號對照（觀察的股票＋自選清單）：代號 → 燈號資料；side（看多／看空）有給時，另外標出和模型一不一致
const lightMap = (stl) => new Map([...(stl?.stocks ?? []), ...(stl?.watch ?? [])].map((x) => [x.stock_id, x]));
// 名單由核心 AI 挑（2026-12-22 起，使用者決定「換成核心 AI」；crates/app/src/stockrank/live.rs）：每天把一批股票互相比，
// 由最看好排到最不看好，前 10 名看好、最後 10 名不看好。那天的排名沒有算出來時，權證步驟才用以前的挑法（方向機率）
const AI_RULE = "核心 AI";
const byAi = (d) => d?.rule === AI_RULE;
// 從哪一批股票裡挑（使用者 2026-12-23「直接換」：成交金額前 300 名裡、資料齊全的；docs/preregistration/stock_range_300.md）。
// 以前的檔沒有 range：選股範圍約 100 檔
const rangeText = (d) => (d?.range ? `成交金額前 ${d.range} 名裡的 ${d.rank_n ?? "—"} 檔` : `選股範圍的 ${d?.rank_n ?? "—"} 檔`);
const rangeSince = (d) => (d?.range && d.range_from ? `（${mdDate(d.range_from)} 起，你決定的；以前從約 100 檔裡挑）` : "");
// 個股燈號和名單是同一把尺（使用者 2026-12-22 問「為什麼不看好不是綠燈」）：一個月後上漲的機會照核心 AI 的名次換算，燈號照它亮
// （檢驗通過，docs/preregistration/stock_light_rank.md；crates/app/src/stockturn/airank.rs）
const aiLight = (x) => x?.prob?.up_by === AI_RULE;
const lightByRank = (stl) => stl?.light_rule === "ai_rank20";
// 照名次換算的機會，今天最高和最低的（名次最前面、最後面的股票）
const rankEnds = (stl) => {
  const v = (stl?.stocks ?? []).filter(aiLight).map(upChance).filter((u) => u != null);
  return v.length ? `排最前面的約 ${pct(Math.max(...v))}、最後面的約 ${pct(Math.min(...v))}` : "排越前面越高";
};
// 為什麼排在這裡：核心 AI 看到的線索裡，把這檔的名次往前拉、往後拉的，影響大的在前（使用者 2026-12-22 問「華星光為什麼是不看好」；
// crates/app/src/stockrank/why.rs）。first：先寫哪一邊
function rankWhy(x, first = "up") {
  const w = x?.rank_why;
  const part = { up: w?.up?.length ? `加分：${w.up.join("、")}` : "", down: w?.down?.length ? `扣分：${w.down.join("、")}` : "" };
  return [part[first], part[first === "up" ? "down" : "up"]].filter(Boolean).join("；");
}
const WHY_NOTE = "「加分、扣分」是核心 AI 排名次的時候影響最大的幾個線索（和同一天其他股票比），不是漲跌的原因。";
// 檢驗的結果（權證步驟從核心 AI 的排名檔抄過來）：看好／不看好 10 檔和同一天全部股票，一個月後上漲的比例
function aiTested(d, up) {
  const t = d?.tested, r = d?.tested_recent;
  if (!t) return "";
  const k = up ? "top_up" : "bottom_up";
  const ret = (v) => `${v >= 0 ? "漲" : "跌"} ${pct(Math.abs(v), 1)}`;
  const both = (v) => `${pct(v)} 上漲、${pctRest(v)} 下跌`;
  return `檢驗 ${t.from}–${t.to} 年（有歷史驗證）：${up ? "看好" : "不看好"}的 10 檔一個月後 ${both(t[k])}，同一天全部股票是 ${both(t.all_up)}`
    + (r ? `；${r.from} 年以後是 ${both(r[k])}，全部股票是 ${both(r.all_up)}，差距比較小` : "") + "。"
    + (up ? `看好是比其他股票強，不是一定會漲：檢驗裡這 10 檔一個月後平均${ret(t.top_ret)}（全部股票平均${ret(t.all_ret)}），買認購要股價真的漲才會賺。`
      : `不看好是比其他股票弱，不是一定會跌：檢驗裡這 10 檔一個月後平均${ret(t.bottom_ret)}（全部股票平均${ret(t.all_ret)}），買認售要股價真的跌才會賺。`);
}
// 名單加緩衝（使用者 2026-12-23「名單加緩衝」；docs/preregistration/stock_list_buffer.md，檢驗通過；crates/app/src/stockrank/keep.rs）：
// 看好、不看好每天還是各 10 檔（directional.top）；進過名單、今天是第 11～20 名的「續看」（directional.kept），掉出前 20 名才離開（directional.gone）。
// 以前的檔沒有這幾欄：什麼都不多說
const sideOf = (up) => (up ? "看多" : "看空");
const keptOf = (d, up) => (byAi(d) ? d.kept ?? [] : []).filter((c) => c.side === sideOf(up));
const edgeOf = (up, n) => `${up ? "前" : "最後"} ${n} 名`;
const keptTitle = (n, up, keep) => `續看 ${n} 檔：進過${up ? "看好" : "不看好"}名單，今天不在${edgeOf(up, 10)}，但還在${edgeOf(up, keep ?? 20)}，先不用換`;
// 股票名稱旁邊的小字：今天新進，或哪一天進名單的（續看的才寫）
const listedText = (c) => (c?.kept && c.since ? `${mdDate(c.since)} 進名單` : c?.new ? "今天新進" : "");
function nameCell(name, c) {
  const t = listedText(c);
  if (!t) return name;
  const span = document.createElement("span");
  span.append(document.createTextNode(name), Object.assign(document.createElement("span"), { className: "since", textContent: t }));
  return span;
}
const goneNames = (d, up) => (byAi(d) ? d.gone ?? [] : []).filter((c) => c.side === sideOf(up))
  .map((c) => `${c.stock_id} ${c.stock_name}（${c.rank == null ? "今天沒有排名" : `第 ${c.rank} 名`}）`).join("、");
function goneText(d, up) {
  const names = goneNames(d, up);
  return names ? `今天離開${up ? "看好" : "不看好"}名單（掉出${edgeOf(up, d.keep ?? 20)}）：${names}。` : "";
}
// 續看是什麼、檢驗的結果。up：只說那一邊的；null：兩邊都說
function keepText(d, up = null) {
  const t = byAi(d) ? d.keep_tested : null;
  if (!t) return "";
  const share = (v) => `${pct(v)}／${pctRest(v)}`;
  const one = (u, r = "") => `${up == null ? (u ? "看好的續看" : "不看好的續看") : "續看的"} ${share(t[(u ? "good_up" : "bad_up") + r])}`;
  const both = (r = "") => (up == null ? `${one(true, r)}、${one(false, r)}` : one(up, r));
  const week = (v) => `${(v * 100).toFixed(2)}%`;
  return `進過名單的，掉出${up == null ? "前 20 名（不看好是最後 20 名）" : edgeOf(up, d.keep ?? 20)}才離開，叫「續看」（2026-12-23 起，你要求的）：不用天天跟著換。`
    + `檢驗 ${t.from}–${t.to} 年（有歷史驗證），一個月後上漲／下跌的比例：${both()}，同一天全部股票 ${share(t.all_up)}；${t.recent} 年以後：${both("_recent")}，全部股票 ${share(t.all_up_recent)}。`
    + `扣掉換股的手續費和稅，一週平均比一直換成${up == null ? "前 10 名" : edgeOf(up, 10)}多 ${week(t.week_gain)}（${t.recent} 年以後 ${week(t.week_gain_recent)}）。`;
}
// 名單上沒有符合條件權證的股票，各自是為什麼（權證步驟從全部權證查出來的；使用者 2026-12-15 問過「為什麼没有對應的認售權証?」）
const noLegText = (items) => items.filter((c) => !c.leg).map((c) => `${c.stock_id} ${c.stock_name}${c.why ? `（${c.why}）` : ""}`).join("、");
// 不看好名單上有寫個股期貨時附的一句（和大腦 brain.rs 的 FUTURES_NOTE 相同）
const FUTURES_NOTE = "寫著有個股期貨的只是告訴你有這種商品，不是建議：放空期貨，股價漲多少就賠多少，賠的沒有上限，而且要準備保證金；買權證最多賠掉買權證的錢。";
const futuresNote = (items) => (items.some((c) => !c.leg && c.futures != null) ? FUTURES_NOTE : "");
// 沒有合用的權證時，表格裡寫什麼
const noLegCell = (c) => (c.futures > 0 ? "沒有符合條件的；有個股期貨" : "沒有符合條件的");
// 名單和燈號、旁邊的機會是什麼關係
const aiVsLight = (lights) => ([...(lights?.values() ?? [])].some(aiLight)
  ? "旁邊的機會和燈號也是照這個排名換算的：看好的是紅色系、不看好的是綠色系。"
  : "燈號和旁邊的機會這次照線圖比對（排名沒有接上），和名單是兩種算法，所以顏色可能不同。");
// 方向型權證怎麼挑的白話說明；以前的挑法（2026-12-09 到 12-21 照方向機率）只在核心 AI 沒有算出來時用；
// 更舊的檔案（照虛線、照方向模型挑的）等今晚的每日更新就會換掉，只說一句
function lightAgree(top, lights, d = null) {
  if (byAi(d)) {
    const none = [["看多", "看好"], ["看空", "不看好"]].map(([s, t]) => [t, (d.top ?? []).filter((c) => c.side === s && !c.leg).length]).filter(([, n]) => n);
    return "操作建議的做多、做空就是這份名單的看好、不看好（你要求的，2026-12-04 起）。挑法（2026-12-22 起，你決定的）："
      + `核心 AI 每天把${rangeText(d)}${rangeSince(d)}互相比，由最看好排到最不看好；前 10 名買認購、最後 10 名買認售。`
      + (none.length ? `沒有符合條件權證的股票照樣列出來（今天${none.map(([t, n]) => `${t} ${n} 檔`).join("、")}）。` : "")
      + aiTested(d, true) + aiTested(d, false) + keepText(d) + aiVsLight(lights)
      + "權證貴不貴不影響挑哪幾檔（你要求的：只看方向）；可行機率不押方向，只看權證本身貴不貴，只供參考。";
  }
  if (d?.rule === "方向機率") {
    const n = (s) => (d.top ?? []).filter((c) => c.side === s).length;
    const few = [["看多", "看好"], ["看空", "不看好"]].filter(([s]) => n(s) < 10).map(([s, t]) => (n(s) ? `${t}只有 ${n(s)} 檔` : `${t}沒有`));
    const ties = Object.entries(d.ties ?? {}).filter(([, k]) => k > 1)
      .map(([s, k]) => `${s === "看多" ? "看好" : "不看好"}那邊有 ${k} 檔和第一名的機會一樣`);
    return `操作建議的做多、做空就是這份名單的看好、不看好（你要求的，2026-12-04 起）。挑法（2026-12-09 起）：${SIDE_WORDS.up}的股票裡，`
      + `一個月後上漲的機會最高的買認購；${SIDE_WORDS.down}的股票裡，一個月後下跌的機會最高的買認售；灰的兩邊都不挑；`
      + "各前 10 檔，沒有符合條件權證的股票跳過；權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）"
      + `${few.length ? `（今天${few.join("、")}）` : ""}。`
      + (ties.length ? `${ties.join("、")}（校正後最高就到這裡），一樣的照校正前的原始比例排，這個排法沒有驗證過。` : "")
      + "方向機率有歷史驗證，但分辨力很弱；你要的一週機會檢驗沒有通過，所以用一個月的。可行機率不押方向，只看權證本身貴不貴，只供參考。";
  }
  if (d?.rule) return "這份名單是舊的挑法，等今晚的每日更新就會換成照方向機率挑的。";
  const count = (side) => {
    const xs = top.filter((c) => c.side === side && lights.get(c.stock_id));
    return [xs.filter((c) => LIGHT_SIDE[lights.get(c.stock_id).light] === (side === "看多" ? 1 : -1)).length, xs.length];
  };
  const [ua, un] = count("看多");
  const [da, dn] = count("看空");
  if (!un && !dn) return "";
  return `和個股燈號比：看好的 ${un} 檔中 ${ua} 檔一致、不看好的 ${dn} 檔中 ${da} 檔一致。`
    + "一致不代表比較準；不一致代表兩邊意見不同，可以自己多留意。";
}

// 可行機率低於 50% 的權證加註不建議，避免看起來像推薦。2026-12-07 起只用在不押方向的跨式：
// 方向型名單不看權證貴不貴（使用者要求「不考慮權證偏貴，只要方向對就是好的」）
const lowF = (c) => (c.feasibility != null && c.feasibility < 0.5 ? "（可行機率低，不建議）" : "");
// 方向機率（有歷史驗證）：看好的一個月後比現在高、不看好的比現在低的機會（使用者 2026-12-07：「此系統最重要的是方向機率」）
// 兩邊都寫（上漲／下跌）：名單上有寫就用名單的（c.chance 是名單那一邊的機會），沒有才用個股燈號的
const dirChance = (lights, c, listed = true) => (listed && c.chance != null ? bothSides(c.chance, c.side !== "看多")
  : bothSides(lights.get(c.stock_id)?.prob?.up));

// 燈號（2026-12-08 起只說未來的機會，使用者要求「燈號不要表示過去的狀況，要說明未來發生的可能機率」；
// docs/preregistration/future_lights.md）：七種，由紅到綠。紅色系＝往上的機會比平常高、綠色系＝往下的機會比平常高、
// 灰＝和平常差不多；深淺是差多少。資料裡就是畫面上的名稱。大盤看之後 5 個交易日漲、跌超過 2% 的機會；
// 個股看一個月（20 個交易日）後比現在高的機會（2026-12-22 起照核心 AI 的名次換算，所以是和同一天其他股票比出來的；大盤會不會漲看大盤燈號）；
// 跟著大盤的 ETF 照大盤燈號（00632R 反過來）。這是機會，不是買賣建議。
// 個股一週內確認轉向的機會 50% 以上（有歷史驗證，和今日重點的轉向名單相同）時，改成半紅半綠的轉折燈，加箭頭：↓由上轉下、↑由下轉上
const LIGHTS = ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
const LIGHT_CODE = Object.fromEntries(LIGHTS.map((l, i) => [l, String(i + 1)]));  // 燈號歷程的代號：1 深紅 … 7 深綠
const LIGHT_SIDE = { 深紅: 1, 紅: 1, 淺紅: 1, 灰: 0, 淺綠: -1, 綠: -1, 深綠: -1 };
const SIDE_WORDS = { up: "紅色系燈號（深紅、紅、淺紅：上漲的機會比平常高）", down: "綠色系燈號（淺綠、綠、深綠：下跌的機會比平常高）" };
const LIGHT_DEGREE = { 深紅: "高很多", 紅: "高不少", 淺紅: "高一些", 淺綠: "高一些", 綠: "高不少", 深綠: "高很多" };
const LIGHT_NOTE = "燈號只說接下來的機會（和平常比），不說過去的走勢；這是機會，不是買賣建議。";
const lightName = (l) => l ?? "—";
const TURN_LIGHT_P = 0.5;
function lightTurn(x) {
  const p = x?.prob;
  if (!x || x.light_from || p?.turn5 == null || p.turn5_label !== "有歷史驗證" || p.turn5 < TURN_LIGHT_P) return null;
  return x.state > 0 ? "down" : "up";
}
// arrow = false：只畫接下來一個月的燈號，不換成轉折燈。看好、不看好的名單用（使用者 2026-12-22 問「為什麼不看好卻是由下轉上」）：
// 箭頭說的是「離確認轉向的價位很近」，多半是已經漲、跌了一段，和「接下來看不看好」放在一起會被當成互相矛盾；另外用 arrowNote 說明
function lightOf(x, arrow = true) {
  const t = arrow && lightTurn(x);
  return t === "down" ? "↓由上轉下" : t === "up" ? "↑由下轉上" : lightName(x?.light);
}
// 燈號說的是什麼（滑鼠移上去、大腦和卡片都用同樣的說法）：個股是一個月後比現在高的機會和平常比，ETF 跟著大盤
function lightWhy(x) {
  const l = x?.light;
  if (!l) return "沒有燈號：這檔一個月後比現在高、比現在低的機會都沒有歷史驗證（僅供參考），所以不給燈號。";
  if (x.light_from === "TAIEX") {
    return `${l}：跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}（大盤之後 5 個交易日漲、跌超過 2% 的機會和平常比，有歷史驗證）。這是機會，不是買賣建議。`;
  }
  const up = x.prob?.up, base = x.light_base;
  const lead = LIGHT_SIDE[l] > 0 ? `上漲的機會比平常${LIGHT_DEGREE[l]}` : LIGHT_SIDE[l] < 0 ? `下跌的機會比平常${LIGHT_DEGREE[l]}`
    : "上漲、下跌的機會都和平常差不多";
  const rank = aiLight(x) ? `核心 AI 和同一天其他股票比，這檔排第 ${x.prob.up_rank} 名（共 ${x.prob.up_n} 檔）；過去排在這裡的，` : "";
  return `${l}：${rank}一個月後${lead}——比現在高的機會 ${pct(up)}、比現在低 ${pctRest(up)}${base == null ? "" : `（平常 ${pct(base)}、${pctRest(base)}）`}，有歷史驗證。`
    + (rank && LIGHT_SIDE[l] < 0 ? "綠色系是比其他股票弱，不是一定會跌。" : rank && LIGHT_SIDE[l] > 0 ? "紅色系是比其他股票強，不是一定會漲。" : "") + "這是機會，不是買賣建議。";
}
// 轉折燈：上半淺紅、下半淺綠
function turnDot() {
  const svg = svgEl("svg", { viewBox: "0 0 12 12", "aria-hidden": "true", class: "lt-dot" });
  svg.append(svgEl("path", { d: "M1 6 A5 5 0 0 1 11 6 Z", class: "lh-c lv-3" }), svgEl("path", { d: "M1 6 A5 5 0 0 0 11 6 Z", class: "lh-c lv-5" }));
  return svg;
}
function lightDot(x, arrow = true) {
  if (arrow && lightTurn(x)) return turnDot();
  const svg = svgEl("svg", { viewBox: "0 0 12 12", "aria-hidden": "true", class: "lt-dot" });
  svg.append(svgEl("circle", { cx: 6, cy: 6, r: 5, class: `lh-c lv-${LIGHT_CODE[x?.light] ?? "N"}` }));
  return svg;
}
function lightEl(x, suffix = "", arrow = true) {
  const span = document.createElement("span");
  span.className = "lt";
  if (x?.light) span.append(lightDot(x, arrow));
  span.append(document.createTextNode(`${lightOf(x, arrow)}${suffix}`));
  span.title = (lightTurn(x) ? `${arrowWhy(x)}燈號 ` : "") + lightWhy(x);
  return span;
}
// 轉折燈在說什麼：已經走了一段、快到確認轉向的價位（不是接下來會漲或跌）；和大腦的 arrow_why 相同
function arrowWhy(x) {
  const up = lightTurn(x) === "up";
  const o = x.position ?? {};
  const moved = o.ext_price ? Math.abs(o.latest / o.ext_price - 1) : null, left = o.latest ? Math.abs(o.confirm / o.latest - 1) : null;
  const way = up ? "漲" : "跌";
  return `一週內確認轉${way}的機會 ${pct(x.prob.turn5)}（有歷史驗證）`
    + (moved == null || left == null ? "。" : `：它從 ${mdDate(o.ext_date)} 的${up ? "低" : "高"}點已經${way}了 ${pct(moved)}，再${way} ${pct(left, 1)} 就算確認轉${way}。`)
    + `說的是已經${way}的這一段，不是接下來會繼續${way}。`;
}
function arrowNote(ids, lights) {
  const xs = ids.map((id) => lights?.get(id)).filter((x) => x && lightTurn(x));
  return xs.map((x) => `${x.stock_id} ${x.name}在「個股燈號」分頁是 ${lightOf(x)}：${arrowWhy(x)}`).join("");
}

// 和名單的方向比：看多要紅色系、看空要綠色系；灰的兩邊都不算
function lightText(x, side, arrow = true) {
  if (!x) return "—";
  if (!side) return lightEl(x, "", arrow);
  const s = LIGHT_SIDE[x.light];
  const agree = s == null ? "沒有燈號" : s === 0 ? "灰：和平常差不多" : s === (side === "看多" ? 1 : -1) ? "一致" : "不一致";
  return lightEl(x, `（${agree}）`);
}

// 三個未來機率的白話說明（docs/preregistration/turn_probability.md）
// 表頭只有兩種前綴：「接下來一個月」是預測；「現在」是目前的狀態。已經發生的落後資訊不放（使用者要求）
// 反向 ETF（例如 00632R）：上漲／下跌機會是用標的（0050）的反過來算的（ml/stock_turning.py 的 mirror）。
// 2026-12-03 起自選清單的 ETF 的燈號、確認轉向的價位與轉折機會跟著大盤燈號（light_from = "TAIEX"，follow_market，使用者選擇：
// 各自算時會和大盤燈號互相矛盾）；大盤燈號算不出轉向價位時，反向 ETF 的燈號照標的反過來（light_from = 標的，mirror_light）
const followNote = (xs) => {
  const f = xs.filter((x) => x?.light_from === "TAIEX");
  if (!f.length) return "";
  const inv = f.filter((x) => x.light_k < 0).map((x) => x.stock_id);
  return `${f.map((x) => x.stock_id).join("、")} 的燈號、確認轉向的價位和轉折的機會跟著大盤燈號${inv.length ? `（${inv.join("、")} 反過來）` : ""}：`
    + "加權指數漲（跌）到大盤燈號轉向的價位時，換算成各自的價格；轉折的機會用大盤的（僅供參考）。";
};
const mirrorNote = (xs) => followNote(xs) + xs.filter((x) => x?.prob?.up_from || (x?.light_from && x.light_from !== "TAIEX"))
  .map((x) => {
    const lit = x.light_from && x.light_from !== "TAIEX";
    const base = lit ? x.light_from : x.prob.up_from;
    return `${x.stock_id} 每天和 ${base} 反方向走，它的${lit ? "燈號、確認轉向的價位、轉折和" : ""}上漲／下跌機會`
      + `都是用 ${base} 的反過來算的（僅供參考）。`;
  }).join("");
const HEAD_NOTE = "表頭標「接下來一週」「接下來一個月」的是預測的機率；標「現在」的是目前的趨勢、價格，以及要漲（跌）到多少才算確認轉向，不是預測。";
const CHART_UP_NOTE = "照過去走勢比對：找走勢最像的 200 個過去例子，看一個月後有幾成比當時高，再校正成過去實際發生的比例";
const probNote = (stl) => HEAD_NOTE + "「轉折」（一個月內確認轉向的機會）是兩個方法的平均：用預估的漲跌幅度算股價一個月內碰到確認價位的機會，"
  + "以及找過去離確認價位差不多遠、走勢形狀最像的 200 個例子，看它們一個月內有幾成確認轉向；2016 年起驗證過（說 50% 的，實際 49%）。"
  + "「一週內確認轉向的機會」用同樣兩個方法，只看 5 個交易日；2016 年起驗證過（說 50% 以上的平均 62%，實際 61%）。"
  + "大部分股票離確認價位很遠，一週內的機會接近 0。"
  + "「跑贏／跑輸大盤的機會」來自方向模型，兩個加起來是 100%（準確度不高，但說 60% 的實際約 60%）；「暴漲暴跌機會」來自風險模型（平常約 10%，不代表方向）。"
  + (lightByRank(stl)
    ? `「上漲／下跌」照核心 AI 的名次換算（2026-12-22 起，和燈號、名單同一把尺）：過去排在同樣位置的股票，一個月後有幾成比當時高、幾成比當時低；`
      + `平常一檔股票上漲約 ${pct(stl.light_base)}、下跌約 ${pctRest(stl.light_base)}，上漲的機會${rankEnds(stl)}（有歷史驗證）。自選清單的股票不在排名裡，${CHART_UP_NOTE}。`
    : `「上漲／下跌」${CHART_UP_NOTE}。平常一檔股票約 52%；大多數股票在 52–56% 之間；最高的一組（65%），過去長得像的例子 2021 年起有 68% 真的上漲。`);
const nearNote = (stl) => probNote(stl) + "就算轉向了，也不代表會繼續往那個方向走：剛確認轉向後的一個月，漲跌跟丟銅板差不多。";

// ---------------------------------------------------------------- 今日風險

async function loadRisk() {
  const [r, adv, n5, plan] = await Promise.all([load("risk"), load("advice").catch(() => null), load("next5").catch(() => ({})), load("plan").catch(() => null)]);
  riskReport = r;
  $("meta").textContent = `大盤資料到 ${r.market_date}・個股資料到 ${r.panel_date}`;
  const m = r.market;
  const state = $("state");
  state.textContent = STATE_LABEL[m.state] ?? m.state;
  state.className = `badge ${m.state}`;
  $("m-vol").textContent = monthly(m.pred_vol);
  // 美股 1900 年以來的檢查（docs/preregistration/dow_crash_check.md）：同一種大盤波動算法的範圍偏窄
  // 2026-12-26 起照選擇權的價格修正（docs/preregistration/market_intraday_vol.md 問題 B 考過；r.model_vol 是風險模型原本的數字）。那天沒有行情就是原本的
  $("m-past").textContent = (r.model_vol != null ? `照選擇權的價格修正過（原本的算法說 ${monthly(r.model_vol)}；考試時誤差少 17–24%）；` : "")
    + `最近一個月實際約上下 ${monthly(m.past_vol)}；平常約上下 4–6%；${r.market_seen ?? US_RANGE_NOTE}`;
  // 看完數字以後怎麼做（和 AI 對話同一句；使用者 2026-12-26「讓人可以更直接的進行操作」）
  $("m-act").hidden = !plan?.market?.length;
  $("m-act").textContent = plan?.market?.length ? `所以怎麼做：${plan.market.join("")}` : "";
  // 選擇權的價格認為會震多大、平常報得比實際大還是小（docs/preregistration/options_price.md；和 AI 對話同一句）
  $("m-options").hidden = !r.market_options;
  $("m-options").textContent = r.market_options ? `${r.market_options}。` : "";
  // 兩週後漲超過 3%：和今日重點、操作建議同一個數字（照上線結果自動校正過的話是調整後的）；日期不同或讀不到時用風險模型的紀錄
  const bu = adv?.direction?.big_up;
  $("m-up").textContent = pct(bu?.p != null && bu.date === r.market_date ? bu.p : m.p_up);
  // 大漲預警（兩週後漲超過 5%）：和大跌預警同一種算法的另一個模型（使用者 2026-12-24「有大跌預警，就要有大漲預警」；docs/preregistration/big_up5_model.md）
  const bu5 = adv?.direction?.big_up5;
  $("m-up5").textContent = bu5?.p != null ? pct(bu5.p) : "—";
  $("m-up5-hint").textContent = bu5?.p != null ? moveHint(bu5, r.market_date, "大漲") : "大漲模型今天沒有資料";
  // 大跌預警（兩週後跌超過 5%）：和今日重點、操作建議同一個數字（大跌模型，有歷史驗證）；風險模型自己的大跌機率沒有通過驗證，
  // 只留在紀錄裡（風險預測對帳）。大跌模型沒有資料時才退回風險模型的數字（一致性檢查發現兩個數字，使用者 2026-12-03 決定統一）
  const bd = adv?.direction?.big_down;
  if (bd?.p != null) {
    $("m-down").textContent = pct(bd.p);
    $("m-down-hint").textContent = `${moveHint(bd, r.market_date, "大跌")}；${US_DOWN_NOTE}`;
  } else {
    $("m-down").textContent = pct(m.p_down);
    $("m-down-hint").textContent = "大跌模型今天沒有資料，暫時顯示風險模型的數字（沒有通過驗證，僅供參考）";
  }
  // 兩週後跌超過 3%（和漲超過 3% 同一個門檻）：模型沒有通過檢驗，只寫平常的比例
  $("m-down3-hint").textContent = `${n5?.two_week?.down != null ? `平常約 ${pct(n5.two_week.down)}；` : ""}${TWO_WEEK_DOWN3_WHY}`;
  $("m-exp").textContent = pct(m.exposure);

  const sorted = [...r.stocks].sort((a, b) => b.pred_vol - a.pred_vol);
  fillStocks($("high"), sorted.slice(0, 20));
  fillStocks($("low"), sorted.slice(-20).reverse());
  search();
}

// 查詢個股：多顯示 RSI（描述用）
function searchRow(s) {
  const tr = stockRow(s);
  const rsi = (x) => cell(x == null ? "—" : x.toFixed(0), "num");
  tr.append(rsi(s.rsi?.rsi_6), rsi(s.rsi?.rsi_12));
  return tr;
}

function search() {
  if (!riskReport) return;
  const q = $("search").value.trim();
  const list = q ? riskReport.stocks.filter((s) => s.stock_id.includes(q) || s.name.includes(q)) : [];
  $("found").replaceChildren(...list.slice(0, 20).map(searchRow));
}

// ---------------------------------------------------------------- 我的持股

// 打名稱也可以（台積電 → 2330；「愛普*」不用打星號）：今日風險的股票清單讀到以後才認得
const plainName = (s) => s.replace(/\*$/, "");
function parseHoldings(text) {
  const words = text.split(/[\s,，、]+/).map((s) => s.trim()).filter(Boolean);
  return words.map((w) => riskReport?.stocks.find((s) => plainName(s.name) === plainName(w))?.stock_id ?? w.toUpperCase());
}

function summaryItem(label, value, hint) {
  const div = document.createElement("div");
  const l = document.createElement("span");
  l.className = "label";
  l.textContent = label;
  const v = document.createElement("span");
  v.className = "value";
  v.textContent = value;
  div.append(l, v);
  if (hint) {
    const h = document.createElement("span");
    h.className = "hint";
    h.textContent = hint;
    div.append(h);
  }
  return div;
}

function note(text, info = false) {
  const p = document.createElement("p");
  p.className = info ? "note info" : "note";
  p.textContent = text;
  return p;
}

async function runDecision() {
  clearError();
  const text = $("holdings").value;
  const target = Number($("target").value) / 100;
  try {
    localStorage.setItem(HOLDINGS_KEY, text);
    localStorage.setItem(TARGET_KEY, $("target").value);
  } catch (_) {
    /* 無法儲存時略過 */
  }
  const button = $("calc");
  button.disabled = true;
  button.textContent = "計算中…";
  try {
    loadHoldPlan().catch(showError);
    const r = await invoke("decision", { holdings: parseHoldings(text), targetVol: target });
    renderDecision(r);
  } catch (err) {
    showError(err);
  } finally {
    button.disabled = false;
    button.textContent = "計算";
  }
}

function renderDecision(r) {
  $("decision").hidden = false;
  const n = r.positions.length;
  $("summary").replaceChildren(
    summaryItem("大盤風險", STATE_LABEL[r.market.state] ?? r.market.state, `未來一個月約上下 ${monthly(r.market.pred_vol)}`),
    summaryItem("持股檔數", `${n} 檔`, r.holdings_given ? "" : "沒填股票，用觀察中的股票示範"),
    r.vol_method === "equicorr"
      ? summaryItem("股票之間同漲同跌的程度", pct(r.rho), `最近一個月 ${pct(r.rho_20)}、三個月 ${pct(r.rho_60)}，取較高的`)
      : summaryItem("整體風險的算法", "用最近三個月的實際走勢", "有觀察範圍以外的股票：這個算法還沒驗證過"),
    summaryItem("全部買股票時，一年約上下", pct(r.portfolio_vol),
      r.vol_method === "equicorr" ? `過去實際大多是這個數字的 ${r.vol_ratio_q25}–${r.vol_ratio_q75} 倍` : "僅供參考"),
    summaryItem(`要控制在一年上下 ${pct(r.target_vol)}，股票放`, pct(r.exposure), "其餘放現金，每月調整一次就好"),
  );

  const warnings = [];
  if (r.spike_exposure != null) {
    warnings.push(note(
      `⚠ 這組股票最近一個月實際的漲跌（一年約上下 ${pct(r.realized_vol)}）明顯比預估的 ${pct(r.portfolio_vol)} 大：` +
      `最近變得更會漲跌，預估可能偏低。保守一點的話，股票放 ${pct(r.spike_exposure)}。`));
  } else if (r.realized_vol != null) {
    warnings.push(note(`這組股票最近一個月實際的漲跌（一年約上下 ${pct(r.realized_vol)}）和預估差不多。`, true));
  }
  if (r.breadth_warning) {
    const w = r.breadth_warning;
    warnings.push(note(
      `股票少於 30 檔：過去隨便挑 ${w.sample_size} 檔放一年，和「100 檔平均分散」比，少賺 10% 以上的機會 ${pct(w.p_lag_10pct)}、多賺 10% 以上 ${pct(w.p_lead_10pct)}；` +
      `漲最多的那一成股票完全沒挑到的機會 ${pct(w.p_miss_top10)}（跌最多的那一成完全沒挑到 ${pct(w.p_miss_bottom10)}）。` +
      "賺錢常集中在少數股票，挑不準時，多分散或以 ETF 為主比較安全。"));
  }
  if (!r.caps_apply) {
    warnings.push(note("股票太少，沒辦法同時做到「每檔最多 15%、特別會漲跌的上限再減半」，所以只依「越會漲跌買越少」來分配。", true));
  }
  if (r.vol_method !== "equicorr") {
    warnings.push(note("有觀察範圍以外的股票時，整體風險的算法還沒驗證過，僅供參考。", true));
  }
  warnings.push(note("不用常常調整：某檔比例變動不到 2 個百分點、或股票總比例變動不到 10 個百分點時，不必動（交易成本一定要付，好處卻不一定有）。", true));
  $("warnings").replaceChildren(...warnings);

  const maxW = Math.max(...r.positions.map((p) => p.weight));
  const shown = r.holdings_given ? r.positions : r.positions.slice(0, 15);
  $("positions").replaceChildren(...shown.map((p) => {
    const tr = document.createElement("tr");
    const w = document.createElement("td");
    const wrap = document.createElement("div");
    wrap.className = "weight";
    const bar = document.createElement("div");
    bar.className = "bar";
    bar.style.width = `${Math.max(2, (p.weight / maxW) * 140)}px`;
    const label = document.createElement("span");
    label.textContent = pct(p.weight, 1);
    wrap.append(label, bar);
    w.append(wrap);
    const flag = document.createElement("td");
    if (p.high_risk) {
      const tag = document.createElement("span");
      tag.className = "tag";
      tag.textContent = "很會漲跌：不建議放空";
      flag.append(tag);
    }
    const est = p.source === "realized" ? "（估計）" : "";
    tr.append(cell(p.stock_id), cell(p.name), closeCell(p.close, r.market_date), w, cell(monthly(p.pred_vol) + est, "num"), cell(pct(p.p_extreme), "num"), flag);
    return tr;
  }));
  const hedgeCard = $("hedges-card");
  hedgeCard.hidden = r.hedges.length === 0;
  const sign = (x) => (x == null ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(2)}`);
  $("hedges").replaceChildren(...r.hedges.map((h) => {
    const tr = document.createElement("tr");
    tr.append(cell(h.stock_id), cell(h.name), cell(h.kind === "inverse" ? "反向" : "槓桿"), closeCell(h.close, r.market_date),
      cell(monthly(h.vol_60), "num"), cell(sign(h.corr_to_stocks), "num"), cell(sign(h.beta_to_stocks), "num"));
    return tr;
  }));
  const estimated = r.positions.some((p) => p.source === "realized")
    ? "（估計）＝不在觀察範圍、沒有模型預測，用最近三個月的實際漲跌估計，還沒驗證過。" : "";
  const extra = !r.holdings_given && n > 15 ? `…（用觀察中的 ${n} 檔示範，只列比例最高的 15 檔）` : "";
  const missing = r.missing.length ? `找不到資料（要先加入自選清單並下載股價）：${r.missing.join("、")}` : "";
  $("missing").textContent = [estimated, extra, missing].filter(Boolean).join("　");
}

// ---------------------------------------------------------------- 紙上交易評估

function dl(pairs) {
  const d = document.createElement("dl");
  for (const [k, v] of pairs) {
    const dt = document.createElement("dt");
    dt.textContent = k;
    const dd = document.createElement("dd");
    dd.textContent = v;
    d.append(dt, dd);
  }
  return d;
}

// 模型版本的白話名稱（代號放在標題的提示裡）
const evalName = (id) => {
  const made = /-(\d{4})(\d{2})(\d{2})$/.exec(id)?.slice(1).join("-");
  if (id.endsWith("-walkforward")) return "回頭考試：每一年都只用以前的資料訓練";
  if (id.startsWith("ai-vol")) return "核心 AI 算的個股漲跌幅度";
  return made ? `風險模型（${made} 訓練的）` : "風險模型（最早的一版）";
};

let evalLoaded = false;
async function loadEvaluation() {
  if (evalLoaded) return;
  const list = await invoke("evaluation");
  evalLoaded = true;
  // 有成績的排前面；還不能對答案的收起來
  const done = [], waiting = [];
  for (const v of list) {
    const div = document.createElement("div");
    div.className = "eval";
    const h = document.createElement("h3");
    h.textContent = `${evalName(v.model_version)}（${v.first} ~ ${v.last}）`;
    h.title = v.model_version;
    div.append(h);
    const pairs = [];
    if (v.market) {
      const m = v.market;
      pairs.push(["大盤", `記錄 ${m.days} 天；已能對答案：漲跌幅度 ${m.vol_realized_days} 天、兩週大漲大跌 ${m.tail_realized_days} 天`]);
      if (m.vol_rmse) pairs.push(["漲跌幅度預測的誤差", `模型 ${num(m.vol_rmse[0])}；直接拿最近一個月的漲跌當預測 ${num(m.vol_rmse[1])}（越小越準）`]);
      if (m.tail_bss) pairs.push(["兩週大漲／大跌的機率準不準", `大漲 ${num(m.tail_bss[0], 3, true)}、大跌 ${num(m.tail_bss[1], 3, true)}（大於 0 代表比只看平常的比例準）`]);
    }
    if (v.stock) {
      const s = v.stock;
      pairs.push(["個股", `記錄 ${s.rows.toLocaleString()} 筆；已能對答案 ${s.realized_rows.toLocaleString()} 筆`]);
      if (s.rank_corr) pairs.push(["誰比較會漲跌，排得準不準", `模型 ${num(s.rank_corr[0], 3, true)}；直接拿最近三個月的漲跌排 ${num(s.rank_corr[1], 3, true)}（越接近 1 越準）`]);
      if (s.extreme_bss != null) pairs.push(["暴漲暴跌機會準不準", `${num(s.extreme_bss, 3, true)}（大於 0 代表比只看平常的比例準）`]);
    }
    const scored = pairs.some(([k]) => k !== "大盤" && k !== "個股");
    div.append(dl(pairs));
    (scored ? done : waiting).push(div);
  }
  $("eval-list").replaceChildren(...done, ...(waiting.length
    ? [fold(`還在等答案的紀錄（${waiting.length} 份：大盤要 10 個交易日、個股要 20 個交易日之後，而且答案要夠多）`, ...waiting)] : []));
}

// 核心 AI 每晚自己再進化（crates/app/src/stockthink，docs/preregistration/stock_think_live.md）：
// 昨晚學了什麼、第幾代、主要在看什麼、和原來的名單差在哪裡、比原來準不準
async function loadThink() {
  const v = await invoke("think");
  const card = $("think-card");
  card.hidden = !v?.generation;
  if (card.hidden) return;
  const n = (x) => (x == null ? "—" : Number(x).toLocaleString());
  const [g, u, t, l] = [v.generation, v.use, v.tonight, v.lists];
  $("think-at").textContent = `第 ${g.number} 代・資料到 ${v.as_of}`;
  // 決定從下一個交易日晚上才算數：v.on 是最近一次的名單用了沒有（和 AI 對話的說法一樣）
  $("think-take").textContent = u.on
    ? `${v.on ? "名單已經加上它自己寫的公式" : "從下一個交易日晚上的名單開始，加上它自己寫的公式（現在看到的名單還是原來的）"}。它每晚看最新的資料、想 ${n(v.a_night)} 個新公式、對答案；變差會自己換回原來的。`
    : `它每晚看最新的資料、想 ${n(v.a_night)} 個新公式、對答案。現在先在旁邊一起排名，名單還是原來的；不比原來差才會自己換上。`;
  const points = (x) => `${Math.abs(100 * x).toFixed(1)} 個百分點`;
  const against = (x) => (x == null ? "" : x >= 0 ? `平均比原來準 ${points(x)}` : `平均比原來差 ${points(x)}`);
  const wait = v.answers_in > 0 ? `還沒有答案：第一個還要等 ${v.answers_in} 個交易日` : "還沒有答案";
  const last = !t.tried ? "剛寫好第一代；下一個交易日晚上的更新第一次對答案、想新公式" : [
    t.answered?.length ? `對了 ${t.answered.map((d) => d.slice(5)).join("、")} 的答案` : "沒有新的答案（每 5 個交易日考一天，20 個交易日後知道）",
    `想了 ${n(t.tried)} 個新公式，${n(t.good)} 個進了前 400 名`,
    `用最新的答案重寫一代：${v.groups * v.each} 個公式裡 ${n(t.same)} 個和現在的一樣`,
  ].join("；");
  const swap = (rows, was) => {
    const add = rows.filter((r) => r.core_rank == null || !was(r.core_rank)).map((r) => `${r.name || r.id}（原來第 ${r.core_rank ?? "—"} 名）`);
    return add.length ? `${v.on ? "換進了" : "會換進"}：${add.join("、")}` : "一樣";
  };
  const years = v.exam.by_year;
  const bad = years.filter(([, x]) => x < 0).map(([y]) => y);
  const [gu, bu] = [v.exam.good_up, v.exam.bad_up];
  const box = el("div", { className: "eval" }, dl([
    ["現在用的", `第 ${g.number} 代：學到 ${g.through} 的答案（${n(g.days)} 個考試日），想過 ${n(g.tried)} 個公式，用最好的 ${v.groups * v.each} 個一起打分數`],
    ["最近一晚做了什麼", last],
    [v.on ? "和原來的名單比" : "如果現在就換上", `看好的 10 檔${swap(l.good, (k) => k <= 10)}；不看好的 10 檔${swap(l.bad, (k) => k > l.n - 10)}`],
    ["比原來準不準", u.judged ? `對過 ${u.judged} 天的答案，${against(u.gain)}（看好的上漲比例減不看好的，取一半）` : wait],
    ["什麼時候換上、換回來", u.on
      ? "換上以後照樣兩邊都記：滿 50 天平均差 8 個百分點以上，或滿 100 天平均比原來差，就自己換回來"
      : u.never ? "你說過不要用：照樣在旁邊排、照樣記，不會自己換上" : `對過 ${u.needed} 天的答案、平均不比原來差，就自己換上；換上以後變差會自己換回來`],
    ["什麼時候換下一代", `看答案，不看日曆：有更好的、現在的變差、或做滿一年才換。${v.rivals.length ? `挑戰者 ${v.rivals.length} 個在旁邊比` : "還沒有挑戰者"}；再多 ${v.to_next} 個考試日的新答案就推出下一個`],
    ["回頭考試", `照日期切、不偷看，${v.exam.from} 年以後 ${v.exam.days} 個考試日：看好的 10 檔一個月後上漲 ${pct(gu[0], 1)} → ${pct(gu[1], 1)}、下跌 ${(100 - 100 * gu[0]).toFixed(1)}% → ${(100 - 100 * gu[1]).toFixed(1)}%；不看好的 10 檔下跌 ${(100 - 100 * bu[0]).toFixed(1)}% → ${(100 - 100 * bu[1]).toFixed(1)}%、上漲 ${pct(bu[0], 1)} → ${pct(bu[1], 1)}。${years.length} 年裡 ${years.length - bad.length} 年排得比原來準，${bad.length} 年比較差（${bad.join("、")}）`],
  ]));
  // 主要在看什麼：低的、高的兩邊都說
  const side = (x, low) => (Math.abs(x) < 0.3 ? "要看和什麼搭" : (x < 0) === low ? "比較看好" : "比較不看好");
  const tone = (x, low) => (Math.abs(x) < 0.3 ? "" : (x < 0) === low ? "up" : "down");
  const found = el("table", { className: "stocks think-found" },
    el("thead", {}, el("tr", {}, ...["它自己找到的線索", "占的分量", "低的股票", "高的股票"].map((h, i) => el("th", { textContent: h, className: i === 1 ? "num" : "" })))),
    el("tbody", {}, ...v.found.slice(0, 6).map((f) => el("tr", {}, cell(f.clue), cell(pct(f.share), "num"), cell(side(f.lean, true), tone(f.lean, true)), cell(side(f.lean, false), tone(f.lean, false))))));
  const log = el("details", {}, el("summary", { textContent: "它做過的決定" }), el("ul", {}, ...v.decisions.map(([d, what]) => el("li", { textContent: `${d} ${what}` }))));
  // 其他的模型多久自己更新一次（crates/cli/src/daily.rs）；實際日期看上面「系統健康」
  const renew = el("details", {}, el("summary", { textContent: "每個模型多久用最新資料自己更新一次" }), el("table", { className: "stocks" },
    el("thead", {}, el("tr", {}, el("th", { textContent: "模型" }), el("th", { textContent: "多久" }), el("th", { textContent: "變差怎麼辦" }))),
    el("tbody", {}, ...[
      ["核心 AI 自己寫的公式（這張卡）", "每晚學；換代看答案", "自己換回原來的"],
      ["核心 AI 的個股排名", "一年兩次（1 月、7 月第一個交易日）；試過一年 1、2、4、12 次，差不多", "有寫好的換回規則"],
      ["大盤 5 天漲、跌、大動，大盤 30 天燈號", "每晚用全部已知的答案重算", "準不準每晚對答案"],
      ["大盤一個月的漲跌幅度", "每晚看最新的選擇權價格；每年 1 月用全部已知的答案重新學", "滿 120 天比原本差就自己換回來"],
      ["個股線圖的灰色範圍", "每晚重新訓練", "改用風險模型"],
      ["大漲、大跌預警，個股方向，短期反彈、漲多拉回，風險", "每月重新訓練、重新考試", "沒考過就不用"],
      ["每一種機會的校正", "每晚照上線以後的結果", "沒有證據就不調"],
      ["找書的核心 AI", "平日每晚，有新書或新回饋才跑", "沒有比較好就不換"],
    ].map((r) => el("tr", {}, ...r.map((t) => cell(t)))))));
  const parts = [box, found, log, renew, el("p", { className: "muted small", textContent: "公式只說明它看到什麼，不是漲跌的原因。這是機會，不是買賣建議。" })];
  if (v.error) parts.unshift(el("p", { className: "warn", textContent: `${v.error.as_of} 那晚這一層出錯，名單不受影響：${v.error.why}` }));
  fill($("think-body"), ...parts);
}

// 股市預測模型檔（crates/app/src/modelfile.rs）：裡面有什麼、考試成績、下載
async function loadModel() {
  const m = await invoke("model");
  if (!m) {
    $("model-take").textContent = "還沒有模型檔，今晚更新後就能下載。";
    return;
  }
  const n = (x) => (x == null ? "—" : Number(x).toLocaleString());
  const [t, days] = [m.tested, m.market_days];
  $("model-version").textContent = `${m.version}・資料到 ${m.as_of}`;
  $("model-take").textContent = `個股和大盤的預測模型放在同一個檔裡（${Math.round(m.bytes / 1048576)} MB），每晚更新後重做一次。`;
  const box = el("div", { className: "eval" }, dl([
    ["能預測什麼", `約 270 檔個股由最看好排到最不看好、每檔一個月後上漲、下跌的機會；大盤之後 ${days[0]}～${days.at(-1)} 個交易日大漲、大跌的機會`],
    ["個股的部分", `${m.nets} 個小神經網路加 ${n(m.trees)} 棵決策樹，看 ${m.clues} 個線索；學過 ${n(m.examples)} 個例子（到 ${m.learned_to}），再對照 ${n(m.library)} 個過去的例子`],
    ["大盤的部分", `${days.length} 個天數各一組係數，看 ${m.market_clues} 個線索`],
    ["考試成績", `${t.years[0]}–${t.years[1]} 年（考的時候沒學過）：最看好的 ${t.list} 檔，一個月後 ${pct(t.top_up)} 上漲、${pctRest(t.top_up)} 下跌；全部股票 ${pct(t.all_up)}、${pctRest(t.all_up)}；最不看好的 ${t.list} 檔 ${pct(t.bottom_up)}、${pctRest(t.bottom_up)}`],
    ["怎麼用", "格式和 llama.cpp 的模型檔一樣（GGUF）。llama.cpp、Ollama 只會跑語言模型，所以要用這個系統的程式跑：fincial model run 檔名"],
  ]));
  const note = el("p", { className: "muted small", textContent: "和網站用的是同一個模型，每晚都核對過算出來的一樣；下載下來不會比網站準。預測的是機會，不是買賣建議。" });
  const link = window.__TAURI__
    ? el("button", { type: "button", className: "primary", textContent: "下載模型檔", onclick: async (e) => {
      const btn = e.target;
      btn.disabled = true;
      try {
        const to = await invoke("model_download");
        btn.after(el("p", { className: "muted small", textContent: `已存到 ${to}` }));
      } catch (err) {
        showError(err);
      } finally {
        btn.disabled = false;
      }
    } })
    : el("a", { href: "api/model_file", download: "", className: "primary", textContent: "下載模型檔" });
  fill($("model-body"), box, note, link);
}

// ---------------------------------------------------------------- 操作建議

const money = (x) => (x == null ? "—" : `${fmtNum(Math.round(x))}`);

function pickTable(title, picks, asOf) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = `${title}（${picks.length} 檔）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const withLots = picks.some((p) => p.lots != null);
  head.innerHTML = `<tr><th>代號</th><th>名稱</th><th class="num">收盤價</th><th class="num" title="收盤價 × 2,000 股">1 口合約價值</th>`
    + (withLots ? '<th class="num">口數</th><th class="num">合約價值</th>' : "") + "</tr>";
  const body = document.createElement("tbody");
  body.replaceChildren(...picks.map((p) => {
    const tr = document.createElement("tr");
    tr.append(cell(p.stock_id), cell(p.name), closeCell(p.close, asOf), cell(money(p.lot_value), "num"));
    if (withLots) tr.append(cell(p.lots ?? "—", "num"), cell(money(p.lot_value == null ? null : p.lot_value * (p.lots ?? 0)), "num"));
    return tr;
  }));
  table.append(head, body);
  wrap.append(h, table);
  return wrap;
}

function paperText(r) {
  if (!r) return "還沒有紀錄";
  const done = `完成 ${r["已完成期數"]} 次、持有中 ${r["持有中"]} 次`;
  if (!r["已完成期數"]) return `${done}（還沒有結果）`;
  const feas = r["可行機率"] == null ? "可行機率要滿 10 次才算" : `可行機率 ${pct(r["可行機率"])}`;
  return `${done}；累計 ${pct(r["累計淨報酬"], 2)}、平均每次 ${pct(r["每期平均"], 2)}；${feas}`;
}

function taifexText(x) {
  if (x == null || Math.abs(x) < 0.005) return null;
  return `${x > 0 ? "做多" : "放空"} ${Math.abs(x).toFixed(2)} 倍（股票金額的幾倍）`;
}

// 同條件可行機率（沒有時用歷史可行機率）低於這個值的策略收進頁面最下方；紙上交易仍繼續記錄
const LOW_FEASIBILITY = 0.6;
const feasibilityOf = (s) => s.same_basis_feasibility ?? s.history_feasibility;
const isLow = (s) => s.retired || (feasibilityOf(s) != null && feasibilityOf(s) < LOW_FEASIBILITY);

// 畫面外的卡片先不排版（style.css 的 content-visibility）；跳過去前先把同一頁的卡片排好，才會停在對的位置
function jumpTo(el) {
  if (!el) return;
  for (const c of el.closest(".tab")?.querySelectorAll(".card") ?? []) c.style.contentVisibility = "visible";
  el.scrollIntoView({ behavior: "smooth" });
}

function adviceOverview(list, title) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = title ?? `總覽（${list.length} 個策略）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = '<tr><th>策略</th><th class="num" title="2023 年起、只用有股票期貨的股票、相同的交易成本：各策略可以直接比較">可行機率（同條件比較）</th>'
    + '<th class="num">可行機率（建立前的回測）</th><th class="num" title="從進場那天開盤到最新收盤；只算股價，不含股利和成本">這次到現在</th>'
    + '<th>紙上交易</th><th>狀態</th><th>換股</th></tr>';
  const body = document.createElement("tbody");
  body.replaceChildren(...list.map((s) => {
    const tr = document.createElement("tr");
    const name = document.createElement("td");
    const a = document.createElement("a");
    a.href = `#advice-${s.strategy}`;
    a.textContent = s.strategy;
    a.addEventListener("click", (e) => {
      e.preventDefault();
      jumpTo(document.getElementById(`advice-${s.strategy}`));
    });
    name.append(a);
    const p = s.paper;
    const paper = !p ? "—" : p["可行機率"] != null ? `可行機率 ${pct(p["可行機率"])}`
      : `完成 ${p["已完成期數"]} 次／持有中 ${p["持有中"]} 次`;
    tr.append(name, cell(s.same_basis_feasibility == null ? "—" : pct(s.same_basis_feasibility), "num"),
      cell(s.history_feasibility == null ? "—" : pct(s.history_feasibility), "num"),
      cell(s.open_pnl ? signedPct(s.open_pnl.net) : "還沒進場", "num"), cell(paper),
      cell(s.active ? "持有中" : "等待訊號"), cell(s.exit_date.slice(5)));
    return tr;
  }));
  table.append(head, body);
  card.append(h, table);
  return card;
}

// 上漲／下跌的機會：和個股燈號分頁同一個數字（接下來一個月，有歷史驗證）。名單另外附的方向模型上漲機率
// 幾乎分不出漲跌（AUC 0.51），不再顯示（一致性檢查發現同一檔兩個數字，使用者 2026-12-03 決定統一）
const upDownCell = (lights, sid) => {
  const x = lights?.get(sid);
  return x?.prob?.up == null ? "—" : `${pct(x.prob.up)}／${pctRest(x.prob.up)}${x.prob.up_label && x.prob.up_label !== "有歷史驗證" ? "（僅供參考）" : ""}`;
};

// ---------------------------------------------------------------- 做多、做空名單
// 2026-12-22 起由核心 AI 挑（見 AI_RULE；directionTable 的 ai）。以下是以前的挑法，只在核心 AI 的排名沒有算出來、或權證名單還沒算好時用。
// 2026-12-09 起（使用者要求「改照方向機率」，同一天要求「未來資訊裡面不要包含過去資訊」）：
// 做多＝紅色系燈號的股票裡，一個月後上漲的機會最高的 10 檔；做空＝綠色系燈號的股票裡，一個月後下跌的機會最高的 10 檔；灰的兩邊都不挑。
// 只用有歷史驗證的機會；同分（校正後最高 65%，常常很多檔同分）照校正前的原始比例，再照代號（docs/preregistration/chart_up_down.md 2026-12-09 補充）。
// 方向型權證（ml/warrants.py）用同樣的挑法，另外跳過沒有符合條件權證的股票；使用者 2026-12-04 要求「操作建議的做多與做空
// 應與權證的個股一致」，所以操作建議直接用權證名單（directionCard），directionTop 只在權證名單還沒算好時用。
// 12-04 到 12-08 照虛線（這檔自己過去最像的一段，過去的例子）第 15 天排，小圖畫兩條虛線；虛線檢驗猜不出方向，12-09 起拿掉。
const DIR_N = 10;
const upChance = (x) => (x?.prob?.up_label === "有歷史驗證" ? x.prob.up : null);
const sideChance = (x, up, raw = false) => {
  const u = raw ? (x?.prob?.up_raw ?? upChance(x)) : upChance(x);
  return u == null ? null : up ? u : 1 - u;
};
function directionTop(lights, ids, up) {
  return ids.map((id) => lights.get(id)).filter((x) => x && LIGHT_SIDE[x.light] === (up ? 1 : -1) && upChance(x) != null)
    .map((x) => ({ id: x.stock_id, v: sideChance(x, up), raw: sideChance(x, up, true) }))
    .sort((a, b) => (Math.round(b.v * 1e4) - Math.round(a.v * 1e4)) || (b.raw - a.raw) || a.id.localeCompare(b.id))
    .slice(0, DIR_N);
}

// 上市權證（代號 0 開頭）的買價、賣價 2026-12-28 起是估計的（使用者 12-26「改用估計價」；crates/app/src/warrantjob/estimate.rs）：前面寫「約」
const about = (l, v) => (v == null ? "—" : `${l?.est ? "約 " : ""}${v.toFixed(2)}`);
const askText = (l) => about(l, l?.ask);
// 估計價怎麼來、差多少（warrants_top.json 的 estimate）；12/24 以前的檔沒有，不寫
function estText(w) {
  const e = w?.estimate;
  if (!e?.exam?.most) return "";
  const gap = (x) => `一半差不到 ${pct(x.half, 1)}，九成差不到 ${pct(x.most, 1)}`;
  return "寫「約」的是估計的價格：上市權證（代號 0 開頭）收盤時真的買賣價，沒有免費又允許程式讀的來源，所以用每天公布的成交均價推算。"
    + `用 2026 年 12 月真的賣價考過，${gap(e.exam)}`
    + (e.checked ? `；${mdDate(e.checked.from)} 到 ${mdDate(e.checked.to)} 的估計，和後來公布的成交均價比，${gap(e.checked)}` : "")
    + `。${e.traded_on ? `上市的成交張數要隔天早上才公布，這裡是 ${mdDate(e.traded_on)} 的。` : ""}上櫃權證（代號 7 開頭）是真的收盤價。下單前看券商 App 上真的賣價。`;
}

// src：名單來自權證的方向型名單時是 { pool }（各邊有符合條件權證的檔數），自己排時是 null
// 每檔對應的權證（做多、做空名單和灰燈的參考共用）：items 是權證分頁方向型名單的項目（directional.top、reference）
// side：寫「一個月後上漲／下跌的機會」那一欄（items 的 chance 是哪一邊的機會："看多"、"看空"）；null 不寫
function legTable(items, lights, side = null, withRank = false) {
  // 有名次的（不看好名單旁邊的參考）權證緊接在股票後面：手機上不用往右滑就看得到是哪一檔
  const mix = (chance, leg) => (withRank ? [...leg, ...chance] : [...chance, ...leg]);
  const cols = [...(withRank ? [["名次", "num"]] : []), ["股票"], ...mix(side ? [["燈號"], [MONTH_TH, "num"]] : [], [["權證"]]),
    ["履約價", "num"], ["價內外", "num"], ["到期"], ["買進價", "num"], ["成交（張）", "num"], ["可行機率", "num"]];
  return simpleTable(cols, items.map((w) => {
    const l = w.leg ?? {};
    const x = lights?.get(w.stock_id);
    return [...(withRank ? [[String(w.rank ?? "—"), "num"]] : []), [`${w.stock_id} ${x?.name ?? w.stock_name ?? ""}`],
      ...mix(side ? [[lightText(x, null, false)], [monthSides(x, w.chance, side === "看空"), "num"]] : [],
        [[w.leg ? `${l.code ?? ""} ${l.name ?? ""}` : "沒有符合條件的"]]),
      [w.leg ? priceFmt(l.strike) : "—", "num"], [l.moneyness == null ? "—" : moneyText(l.moneyness), "num"],
      [l.last_day ?? "—"], [askText(l), "num"], [l.volume == null ? "—" : fmtNum(Math.round(l.volume)), "num"],
      [w.feasibility == null ? "—" : pct(w.feasibility), "num"]];
  }));
}

// 不看好名單旁邊的參考（使用者 2026-12-24「附上當參考」；docs/preregistration/stock_range_300.md）：名次也在後面、燈號是綠色系、
// 買得到認售權證的，最多 10 檔（directional.reference 的「看空」，權證步驟挑好的）。只照名次由最後面往前找，不看權證貴不貴；
// 名單、名次、紙上交易都不變。操作建議的做空名單和權證分頁共用。以前的檔沒有這一欄：什麼都不多說
const putRefs = (d) => (byAi(d) ? d.reference?.["看空"] ?? null : null);
function putReference(d, lights, asOf = null, title = "h4") {
  const items = putRefs(d);
  if (!items) return [];
  const el = (tag, textContent, className = "") => Object.assign(document.createElement(tag), { className, textContent });
  if (!items.length) {
    return [el(title, "參考：名次也在後面、買得到認售權證的股票"), el("p", "今天沒有：名單以外、燈號是綠色系的股票，都沒有符合條件的認售權證。", "muted small")];
  }
  const span = (list) => {
    const v = list.map((c) => c.chance).filter((x) => x != null);
    const [lo, hi] = [pct(Math.min(...v)), pct(Math.max(...v))];
    return !v.length ? "—" : lo === hi ? lo : `${lo}–${hi}`;
  };
  return [el(title, `參考：名次也在後面、買得到認售權證的 ${items.length} 檔（不在不看好名單上${asOf ? `；${asOf} 收盤的價格` : ""}）`),
    legTable(items, lights, "看空", true),
    el("p", "名單上的股票常常沒有認售權證，所以另外列這幾檔（2026-12-24 起，你要求的）；名單和名次都沒有變。"
      + "照名次由最後面往前找，燈號要是綠色系、有符合條件的認售權證，最多 10 檔；權證貴不貴不影響。"
      + `一個月後下跌的機會 ${span(items)}，名單上的 10 檔是 ${span(d.top.filter((c) => c.side === "看空"))}${d.base == null ? "" : `，平常約 ${pctRest(d.base)}`}；上漲的機會是 100% 減它。`
      + "機會和燈號有歷史驗證；「只挑買得到認售權證的」沒有另外驗證過，所以只當參考，也不做紙上交易。買認售要股價真的跌才會賺；可行機率只看權證本身貴不貴。不是投資建議。", "muted small")];
}

function directionTable(title, rows, up, lights, beatName, base, src = null, cc = null, uni = null) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  const kind = up ? "認購" : "認售";
  const fam = up ? "紅色系" : "綠色系";
  const same = src ? `和權證的${up ? "看好" : "不看好"}名單相同` : "";
  // 核心 AI 挑的名單：directional 的內容（檢驗的數字、排了幾檔）；以前的挑法是 null
  const ai = src?.ai ?? null;
  if (!rows.length) {
    const pool = src?.pool?.[up ? "看多" : "看空"];
    // 個股（名單範圍的股票）有沒有這一邊的燈號；自選清單的 ETF 跟著大盤燈號（00632R 反過來），不放進名單，另外說
    // （2026-12-15 修正：以前 00632R 是綠的時候，頁面說成「綠色系燈號的股票都沒有符合條件的認售權證」，好像權證不存在；大腦本來就分開說）
    const side = up ? 1 : -1;
    const inUni = (id) => !uni?.size || uni.has(id);
    const sameSide = lights ? [...lights.entries()].filter(([, x]) => LIGHT_SIDE[x.light] === side) : [];
    const etfs = sameSide.filter(([id]) => !inUni(id)).map(([id, x]) => `${id} ${x.name ?? ""}`.trim());
    // 參考（2026-12-15，使用者問「為什麼没有對應的認售權証?請修正」）：這一邊的色系一檔都沒有時，權證步驟另外列灰燈的股票裡
    // 往這個方向的機會最高的 10 檔和它們的權證（directional.reference；不是名單、不做紙上交易）
    const ref = src?.reference?.[up ? "看多" : "看空"] ?? [];
    const dir = up ? "上漲" : "下跌";
    const why = !sameSide.some(([id]) => inUni(id))
      ? `今天沒有：個股沒有一檔是${fam}燈號（每檔一個月後${dir}的機會都沒有比平常高多少），所以沒有${title}的股票`
        + (ref.length ? `；下面另外列出灰燈的股票裡，一個月後${dir}的機會最高的 ${ref.length} 檔和它們的${kind}權證，只供參考。` : `，也就沒有對應的${kind}權證。`)
        + (etfs.length ? `${fam}燈號只有自選清單的 ${etfs.join("、")}（跟著大盤燈號），ETF 不放進名單。` : "")
      : pool === 0 ? `今天沒有：${fam}燈號的股票，${kind}權證都不符合條件（到期太近、履約價離現價太遠、太少人買賣，或買賣價差太大），所以沒有${title}的股票。`
        + (ref.length ? `下面另外列出灰燈的股票裡，一個月後${dir}的機會最高的 ${ref.length} 檔和它們的${kind}權證，只供參考。` : "")
      : `今天沒有符合條件的股票。`;
    h.textContent = same ? `${title}（${same}）` : title;
    wrap.append(h, Object.assign(document.createElement("p"), { className: "muted", textContent: why }));
    if (ref.length) {
      const ch = ref.map((w) => w.chance).filter((v) => v != null);
      const lo = Math.min(...ch), hi = Math.max(...ch);
      const range = !ch.length ? "—" : pct(lo) === pct(hi) ? pct(lo) : `${pct(lo)}–${pct(hi)}`;
      const usual = base == null ? "" : `，平常約 ${up ? pct(base) : pctRest(base)}`;
      wrap.append(Object.assign(document.createElement("h4"), {
        textContent: `參考：灰燈的股票裡，一個月後${dir}的機會最高的 ${ref.length} 檔和它們的${kind}權證（不是${title}名單${src.as_of ? `；${src.as_of} 收盤的價格` : ""}）`,
      }), legTable(ref, lights, up ? "看多" : "看空"), Object.assign(document.createElement("p"), {
        className: "muted small",
        textContent: `這幾檔是灰燈：一個月後${dir}的機會 ${range}${usual}，和平常差不多，沒有驗證過的優勢，所以不放進${title}名單、也不做紙上交易。`
          + `挑法和名單相同（機會一樣時照校正前的原始比例，再照代號），每檔列${kind}權證裡可行機率最高的一檔；可行機率只看權證本身貴不貴，不押方向。不是投資建議。`,
      }));
    }
    return wrap;
  }
  h.textContent = ai ? `${title}（${same}：核心 AI 最${up ? "看好" : "不看好"}的 ${rows.length} 檔）`
    : `${title}（${same ? `${same}：` : ""}${fam}燈號的股票裡，一個月後${up ? "上漲" : "下跌"}的機會最高的 ${rows.length} 檔）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const withDash = !!cc?.stocks;
  head.innerHTML = `<tr>${ai ? `<th class="num" title="核心 AI 把${rangeText(ai)}互相比，第 1 名最看好">名次</th>` : ""}`
    + `<th>代號</th><th>名稱</th>${withDash ? `<th title="${DASH_TH_TIP}">${DASH_TH}</th>` : ""}`
    + `<th class="num" title="方向機率：接下來 20 個交易日後比現在高／比現在低的機會（有歷史驗證）">${MONTH_TH}</th>`
    + (src ? `<th class="num" title="權證分頁方向型名單上這檔的${kind}權證：放 15 個交易日賺錢的可行機率（不押方向，只看權證貴不貴，只供參考）">${kind}權證可行機率</th>` : "")
    + `<th class="num">${beatName}（一個月）</th>`
    + `<th title="燈號：一個月後上漲、下跌的機會和平常比（紅色系是上漲的機會比平常高、綠色系是下跌的機會比平常高）">燈號</th></tr>`;
  const body = document.createElement("tbody");
  // 續看的接在 10 檔後面，另起一段；對應的權證也一起列
  const kept = (ai ? keptOf(ai, up) : []).map((c) => ({ id: c.stock_id, v: c.chance, w: c }));
  const listed = [...rows, ...kept];
  body.replaceChildren(...listed.map((r, k) => {
    const x = lights?.get(r.id);
    const tr = document.createElement("tr");
    const beat = x?.prob?.beat;
    if (ai) tr.append(cell(String(r.w?.rank ?? "—"), "num"));
    tr.append(cell(r.id), cell(nameCell(x?.name ?? r.w?.stock_name ?? "", r.w)));
    if (withDash) tr.append(cell(dashCell(cc, r.id, x)));
    tr.append(cell(monthSides(x, r.v, !up), "num"));
    if (src) tr.append(cell(r.w?.feasibility == null ? "—" : pct(r.w.feasibility), "num"));
    tr.append(cell(beatCell(beat), "num"), cell(lightText(x, ai ? null : up ? "看多" : "看空", !ai)));
    const why = ai ? rankWhy(x, up ? "up" : "down") : "";
    const span = head.rows[0].cells.length;
    return [...(kept.length && k === rows.length ? [partRow(keptTitle(kept.length, up, ai.keep), span)] : []), tr, ...(why ? [whyRow(why, span)] : [])];
  }).flat());
  table.append(head, body);
  wrap.append(h, table);
  const gone = ai ? goneText(ai, up) : "";
  if (gone) wrap.append(Object.assign(document.createElement("p"), { className: "small", textContent: gone }));
  const notes = [];
  if (ai) {
    notes.push(aiTested(ai, up), keepText(ai, up), aiVsLight(lights), rows.some((r) => rankWhy(lights?.get(r.id))) ? WHY_NOTE : "",
      arrowNote(listed.map((r) => r.id), lights));
  }
  const ties = ai ? 0 : rows.filter((r) => r.v != null && Math.round(r.v * 1e4) === Math.round(rows[0].v * 1e4)).length;
  if (ties > 1) {
    notes.push(`${ties === rows.length ? "這幾檔" : `前 ${ties} 檔`}的機會一樣（${pct(rows[0].v)}，校正後最高就到這裡）；`
      + "一樣的照校正前的原始比例排，這個排法能不能分出高低沒有驗證過，把它們當成機會差不多。");
  }
  if (base != null) notes.push(`平常一檔股票一個月後上漲的機會約 ${pct(base)}、下跌約 ${pctRest(base)}。`);
  if (src && !ai && rows.length < DIR_N) {
    notes.push(`名單最多 ${DIR_N} 檔，今天只有 ${rows.length} 檔：${fam}燈號的股票裡，有符合條件${kind}權證的只有這幾檔`
      + `（其他的${kind}權證都到期太近、履約價離現價太遠、太少人買賣，或買賣價差太大）。`);
  }
  if (notes.length) wrap.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: notes.join("") }));
  // 對應的權證（使用者 2026-12-15 要求「操作建議要列出做多與做空對應的權証」）：每檔就是權證分頁方向型名單上的那一檔
  // （這檔同一邊可行機率最高的；權證貴不貴不影響挑哪幾檔股票）
  // 核心 AI 的名單：沒有符合條件權證的股票也列，寫「沒有符合條件的」
  const legs = src ? listed.filter((r) => r.w?.leg || (ai && r.w)) : [];
  const noLeg = legs.filter((r) => !r.w.leg).length;
  if (legs.length) {
    const as = src.as_of ? `（${src.as_of} 收盤的價格）` : "";
    wrap.append(Object.assign(document.createElement("h4"), { textContent: `對應的${kind}權證${as}` }),
      legTable(legs.map((r) => ({ ...r.w, stock_id: r.w.stock_id ?? r.id })), lights),
      Object.assign(document.createElement("p"), {
        className: "muted small",
        textContent: (noLeg ? `${noLeg} 檔沒有符合條件的${kind}權證，照樣留在名單上（名單是挑股票，權證另外看）：${noLegText(legs.map((r) => r.w))}。${futuresNote(legs.map((r) => r.w))}` : "")
          + `每檔列的是同一邊${kind}權證裡可行機率最高的一檔（和權證分頁的方向型名單相同）。買進價是那天收盤的賣價（一單位，一張是 1,000 單位；寫「約」的是估計的）；`
          + `可行機率只看權證本身貴不貴，不押方向，只供參考。每檔可行機率最高的 5 檔在「個股燈號」線圖下方，全部的權證在「權證」分頁的「查權證」。不是投資建議。`,
      }));
  }
  if (ai && !up) wrap.append(...putReference(ai, lights, src.as_of));
  return wrap;
}

// down：這份名單寫的是跑輸的機會（做空、不看好）；欄位兩邊都寫
function probTable(title, label, list, down, withExcess, lights) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = title;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const hasUp = list.some((x) => lights?.get(x.stock_id)?.prob?.up != null);
  const shorts = ["5", "10"].filter((h) => list.some((x) => x[`p${h}`] != null));
  head.innerHTML = `<tr><th>代號</th><th>名稱</th><th class="num">${label}</th>`
    + shorts.map((h) => `<th class="num">${h} 天跑贏／跑輸</th>`).join("")
    + `${hasUp ? `<th class="num">${MONTH_TH}</th>` : ""}`
    + `${withExcess ? "<th class=\"num\" title=\"2023 年起，同樣機率的股票一個月平均比大盤多賺（正）或少賺（負）多少\">預期比大盤（一個月）</th>" : ""}</tr>`;
  const body = document.createElement("tbody");
  body.replaceChildren(...list.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.stock_id), cell(x.name), cell(bothSides(x.p, down), "num"));
    for (const h of shorts) tr.append(cell(bothSides(x[`p${h}`], down), "num"));
    if (hasUp) tr.append(cell(upDownCell(lights, x.stock_id), "num"));
    if (withExcess) tr.append(cell(x.excess == null ? "—" : signedPct(x.excess), "num"));
    return tr;
  }));
  table.append(head, body);
  wrap.append(h, table);
  return wrap;
}

// 預測對帳：頁面上的機率每天存下來，到期後比對實際結果（說 60% 的，實際發生幾成）
function ledgerCard(l) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = `預測對帳（${l.since} 起）`;
  const better = (k) => (k.brier == null || k.brier_base == null ? "—" : k.brier < k.brier_base ? "比較準" : "沒有比較準");
  const cal = l.calibration;
  const rows = l.kinds.map((k) => [
    [k.kind], [String(k.resolved), "num"], [String(k.pending), "num"],
    [k.mean_p == null ? "—" : pct(k.mean_p), "num"], [k.actual == null ? "—" : pct(k.actual), "num"],
    [better(k)],
    [k.bins ? k.bins.map(([p, a]) => `說 ${pct(p)}→實際 ${pct(a)}`).join("、") : "滿 50 筆後顯示"],
    ...(cal ? [[calShort(k.calibration)]] : []),
  ]);
  card.append(h, simpleTable([["預測"], ["已對答案", "num"], ["還沒到期", "num"], ["平均說", "num"], ["實際發生", "num"],
    ["比只看平常的比例準嗎"], ["說幾成、實際幾成（分 5 組）"], ...(cal ? [["自動校正"]] : [])], rows));
  card.append(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "每天收盤後把頁面上的機率記下來，到期後對答案。「說幾成、實際幾成」越接近，代表機率越可信。",
  }));
  if (cal) {
    const done = l.kinds.filter((k) => k.calibration?.applied);
    card.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: `自動校正（你要求的，2026-12-04 起；規則在看到結果前寫好）：某一種上線以來整體偏高或偏低時，`
        + `資料夠多（至少 ${cal.min_blocks ?? 10} 段不重疊的期間）、偏差明確、而且用前面的資料調整後面的真的比較準，`
        + `才把之後的數字整體往實際拉，50% 附近最多調 ${cal.cap_points ?? 10} 個百分點；每天收盤後重算，偏差消失就調回來。`
        + "名單類不另外調，名單上的數字跟著對應的那一種。燈號、預警的規則照原本的數字判斷。"
        + (done.length ? `目前調整過的：${done.map((k) => `${k.kind}（${k.calibration.text.replace(/^已調整：/, "")}）`).join("；")}。`
          : "目前還沒有任何一種調整，頁面用模型原本的數字。"),
    }));
  }
  return card;
}

// 今日重點：照上線結果調整過的機率（沒有調整時只說還在累積）
const calNote = (cal) => (!cal ? "" : cal.applied?.length
  ? `；有 ${cal.applied.length} 種機率照上線結果調整過（${cal.applied.join("、")}；細節在預測對帳）`
  : "；自動校正：資料還在累積，頁面用模型原本的數字");

// 自動校正的狀態（ml/live_calibration.py）：表格裡的短句；名單類沒有這一項
function calShort(c) {
  if (!c) return "名單，不另外調";
  if (c.status === "applied") return `已調${c.shift_points > 0 ? "高" : "低"} ${Math.abs(c.shift_points).toFixed(0)} 點${c.capped ? "（到上限）" : ""}`;
  if (c.status === "accumulating") return `累積中（${c.blocks ?? 0}/${c.need_blocks ?? 10} 段${c.ready_by ? `，約 ${c.ready_by.slice(0, 7)}` : ""}）`;
  if (c.status === "no_bias") return "沒有明顯偏差，不調";
  if (c.status === "not_better") return "有偏差，但調了沒有變準，不調";
  return "還沒有紀錄";
}

function directionCard(d, lights, uni = null, w = null, n5 = null, stl = null, cc = null) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  h.textContent = `漲跌方向的機率（資料到 ${d.date}）`;
  // 每一項都漲、跌兩邊寫（使用者 2026-12-24：「所有的說明都需要有漲跌對照」）：會跌 = 100% − 會漲
  const pairs = Object.entries(d.market).flatMap(([days, m]) => [
    [`大盤 ${days} 個交易日後會漲`, `算不準${m.base == null ? "" : `（平常 ${pct(m.base)}）`}。`],
    [`大盤 ${days} 個交易日後會跌`, `算不準${m.base == null ? "" : `（平常 ${pctRest(m.base)}）`}。${MARKET_WAY_WHY}`]]);
  if (d.big_up) {
    const b = d.big_up;
    const f = b.feasibility == null ? "" : `；可靠度 ${pct(b.feasibility)}（比只看平常的比例準的機率）`;
    pairs.push(["兩週後漲超過 3%", `機會 ${pct(b.p)}（平常 ${pct(b.base)}）${f}`]);
    pairs.push(["兩週後跌超過 3%", `${twoWeekDown3(n5)}。${TWO_WEEK_DOWN3_WHY}`]);
  }
  for (const [key, word] of BIG_MOVES) {
    const b = d[key];
    if (!b) continue;
    const f = b.feasibility == null ? "" : `；可靠度 ${pct(b.feasibility)}（比只看平常的比例準的機率）`;
    const past = `過去說得最高的那一組平均說 ${pct(b.calib_max)}、實際發生 ${pct(b.calib_max_actual)}`;
    const out = b.calib_max != null && b.p > b.calib_max
      ? `。今天的數字比過去驗證過的都高（${past}），${moveOver(b) ? "實際機會可能比較低" : "驗證的依據比較少"}。`
      : moveOver(b) ? `；機率高的時候常常偏高（${past}）` : "";
    pairs.push([`大${word}預警（兩週後${word}超過 5%）`, `機會 ${pct(b.p)}（平常 ${pct(b.base)}）${f}${out}`]);
  }
  // 做多、做空名單（讀得到個股燈號時；讀不到時照舊列策略的名單）：
  // 直接用權證的方向型名單（使用者 2026-12-04 要求「操作建議的做多與做空應與權證（放 15 個交易日）的個股一致」）：
  // 看好（買認購）＝做多、不看好（買認售）＝做空。2026-12-22 起由核心 AI 挑（使用者決定「換成核心 AI」）；
  // 核心 AI 沒有算出來時權證步驟用以前的挑法（方向機率）；權證名單還沒算好時，照以前的挑法自己排（directionTop）
  const lit = lights?.size > 0;
  const ids = lit ? (uni?.size ? [...uni] : [...lights.keys()]) : [];
  const wd = w?.directional;
  const ai = byAi(wd);
  const fromW = lit && (ai || wd?.rule === "方向機率") && Array.isArray(wd.top);
  const wSide = (up) => wd.top.filter((c) => c.side === (up ? "看多" : "看空")).map((c) => ({ id: c.stock_id, v: c.chance, w: c }));
  const longs = !lit ? [] : fromW ? wSide(true) : directionTop(lights, ids, true);
  const shorts = !lit ? [] : fromW ? wSide(false) : directionTop(lights, ids, false);
  const f = d.stock_feasibility;
  const fr = !f ? "—" : f[0] === f[1] ? pct(f[0]) : `${pct(f[0])}–${pct(f[1])}`;
  const strat = d.long.length && d.stock_strategy ? `${d.stock_strategy} 策略原本的做多、做空名單（整組可行機率 ${fr}）在下面的策略卡，紙上交易照舊。` : "";
  const how = `挑法：${SIDE_WORDS.up}的股票裡，一個月後上漲的機會最高的做多；${SIDE_WORDS.down}的股票裡，一個月後下跌的機會最高的做空，`
    + `各前 ${DIR_N} 檔（灰的兩邊都不挑）。機會是一個月（20 個交易日）後比現在高或低的機會，有歷史驗證，但分辨力很弱（大多在 52%–65% 之間）。`
    + "你要的是一週內的紅色系、綠色系；一週的機會 2026-12-09 檢驗沒有通過（沒有比只看平常的比例準），所以用一個月的。";
  if (fromW && ai) {
    const old = wd.rank_as_of && wd.rank_as_of !== w.as_of ? `這次用的是 ${wd.rank_as_of} 的排名（今天的沒有算出來）。` : "";
    pairs.push(["做多、做空名單", `核心 AI 挑的（2026-12-22 起，你決定的）：每天把${rangeText(wd)}${rangeSince(wd)}互相比`
      + `（看股價走勢、營收、外資、融資等線索），由最看好排到最不看好；前 10 名做多、最後 10 名做空`
      + (wd.keep ? `；進過名單的，掉出前 ${wd.keep} 名（做空是最後 ${wd.keep} 名）才離開，不用天天換（續看）` : "") + `。${aiVsLight(lights)}`
      + `和權證（放 ${w.horizon ?? 15} 個交易日）的方向型名單是同一批股票，每檔對應的權證列在名單下面。`
      + old + strat]);
  } else if (fromW) {
    const stale = wd.light_as_of && stl?.as_of && wd.light_as_of !== stl.as_of ? `權證名單是照 ${wd.light_as_of} 的燈號挑的（個股燈號已經是 ${stl.as_of} 的）。` : "";
    pairs.push(["做多、做空名單", `和權證（放 ${w.horizon ?? 15} 個交易日）的方向型名單是同一批股票（你要求的，2026-12-04 起）：`
      + "做多＝看好、買認購的股票，做空＝不看好、買認售的股票；每檔對應的權證列在名單下面。" + how
      + `沒有符合條件權證的股票跳過、往下遞補（權證貴不貴不影響，你要求的，2026-12-07 起：只看方向），`
      + `所以可能不到 ${DIR_N} 檔（今天做多 ${longs.length} 檔、做空 ${shorts.length} 檔）。` + stale + strat]);
  } else if (lit) {
    pairs.push(["做多、做空名單", `權證名單還沒算好，這次照同樣的挑法自己排（沒有看權證），從有燈號的 ${ids.length} 檔股票裡排（不含 ETF）。`
      + how + strat]);
  }
  if (d.long.length) {
    const who = d.stock_strategy ? `${d.stock_strategy} 策略挑出的股票` : "挑出的股票";
    const how = d.stock_method === "model" ? "每檔的機率是個別算的（2023 年起驗證過，誤差在 5 個百分點內）" : "每檔的機率是過去同一名次的命中率";
    if (!lit) pairs.push(["個股名單（到下次換股）", `${who}，和大盤比；整組做多加做空的可行機率 ${fr}。${how}`]);
    if (d.stock_base_beat != null) {
      const nm = d.stock_relative_name?.includes("加權指數") ? "跑贏／跑輸加權指數（含股利）" : "跑贏／跑輸大盤（所有股票平均）";
      const sb = Object.entries(d.stock_short_base ?? {}).map(([h, b]) => `${h} 天 ${bothSides(b)}`).join("、");
      pairs.push(["平常的比例", `平常一檔股票${nm}的機會約 ${bothSides(d.stock_base_beat)}${sb ? `（${sb}）` : ""}。`
        + "名單上的機率大多接近這個平常比例。"]);
    }
    pairs.push(["一個月上漲／下跌", "和個股燈號分頁同一個數字：接下來 20 個交易日比現在高或低的機會，用模型算（有歷史驗證）。"
      + (lights?.size ? "跑贏、跑輸加權指數的機會是方向模型算的一個月機會（和個股燈號分頁相同），方向模型沒有算的股票是「—」。"
        : "期間和名單（到下次換股）不同。") + BEAT_NOTE]);
  }
  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = "模型算出來的機率，不是投資建議。";
  card.append(h, dl(pairs));
  const beat = d.stock_relative_name?.includes("加權指數") ? "跑贏／跑輸加權指數" : "跑贏／跑輸大盤";
  if (lit) {
    const tables = document.createElement("div");
    tables.className = "grid2 one-col";
    const src = fromW ? { pool: { 看多: wd.calls_pool, 看空: wd.puts_pool }, as_of: w.as_of, reference: wd.reference ?? {}, ai: ai ? wd : null } : null;
    const b = fromW ? wd.base ?? stl?.light_base : stl?.light_base;
    tables.append(directionTable("做多", longs, true, lights, beat, b, src, cc, uni), directionTable("做空", shorts, false, lights, beat, b, src, cc, uni));
    card.append(tables);
  } else if (d.long.length) {
    const tables = document.createElement("div");
    tables.className = "grid2";
    tables.append(probTable("做多", `${beat}的機會`, d.long, false, false, lights), probTable("做空", `${beat}的機會`, d.short, true, false, lights));
    card.append(tables);
  }
  if (d.model_long?.length) {
    const h3 = document.createElement("h3");
    // 核心 AI 挑名單以後，這一份標明是另一個模型（看會不會跑贏加權指數，策略和紙上交易照舊用它），免得和上面的做多、做空搞混
    h3.textContent = ai ? `參考：另一個模型（方向模型）挑的，和上面核心 AI 的名單不同——觀察的 ${d.model_pool ?? ""} 檔中，跑贏、跑輸加權指數的機會最高的 10 檔（到下次換股）`
      : `方向型名單：觀察的 ${d.model_pool ?? ""} 檔中，模型最看好／最不看好的 10 檔（到下次換股）`;
    const tables = document.createElement("div");
    tables.className = "grid2";
    tables.append(probTable(ai ? "跑贏的機會最高" : "看好", `${beat}的機會`, d.model_long, false, true, lights),
      probTable(ai ? "跑輸的機會最高" : "不看好", `${beat}的機會`, d.model_short, true, true, lights));
    card.append(h3, tables, Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "不限有股票期貨的股票。「預期比大盤」是 2023 年起同樣機率的股票，一個月平均比大盤多賺（正）或少賺（負）多少（最好的一組 +1.1%、最差的一組 −0.9%）；"
        + "單一檔股票的實際結果，上下差距遠比這個大。",
    }));
  }
  card.append(note);
  return card;
}

// 每次切到這個分頁都重新讀取（紙上交易每天收盤後更新，策略也可能新增）
// 實際結果檢討：上線後的實際結果和模型說的比較（ml/live_review.py；標準在看到結果前寫好：docs/preregistration/live_review.md）
const REVIEW_BAD = new Set(["低於預期", "明顯低於預期"]);

function reviewStatus(i) {
  return i.status.startsWith("累積中") && i.ready_by ? `${i.status}，約 ${i.ready_by} 可判定` : i.status;
}

function reviewCard(r) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = `實際結果檢討（${r.since} 起）`;
  const ms = (r.milestones ?? []).map((m) => `${m.date}（${m.name}${m.done ? `，已存檔${m.flagged?.length ? `；需注意：${m.flagged.join("、")}` : ""}` : ""}）`);
  card.append(h, Object.assign(document.createElement("p"), { className: "small", textContent: `正式檢討：${ms.join("、")}` }));
  const rows = (r.items ?? []).map((i) => [
    [i.name + (i.overdue ? `（到期還沒對答案 ${i.overdue} 筆）` : "")],
    [String(i.periods), "num"],
    [i.compare ?? "—"],
    [i.p_feasible == null ? "—" : pct(i.p_feasible), "num"],
    [reviewStatus(i), REVIEW_BAD.has(i.status) || i.overdue ? "neg" : i.status === "實際確認有效" ? "pos" : ""],
  ]);
  card.append(simpleTable([["項目"], ["已累積（次）", "num"], ["實際結果"], ["實際可行機率", "num"], ["狀態"]], rows));
  const ml = r.market_light ?? {};
  card.append(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: ml.days
      ? `大盤趨勢規則（12-07 以前的大盤燈號：漲跌 10% 轉折；${ml.first} 起）：今天${ml.trend_today ?? ml.light_today}、對應 ${ml.holding_today}；`
        + `記錄 ${ml.days} 天、換了 ${ml.switches} 次；照這個規則 ${signedPct(ml.follow)}、一直抱著 0050 ${signedPct(ml.hold_0050)}。${ml.note}`
        + "2026-12-08 起燈號只說之後 5 天的機會，好壞看「大盤 5 日漲 ≥ 2%」「大盤 5 日跌 ≤ −2%」「大盤 5 日大動」的對帳。"
      : `大盤趨勢規則：${ml.note ?? "還沒有紀錄"}`,
  }));
  const prog = [
    ...(r.paper ?? []).map((p) => [[`紙上交易 ${p.name}${p.retired ? "（已淘汰）" : ""}`], [`${p.periods} 次（持有中 ${p.holding}）`, "num"],
      [p.mean == null ? "—" : signedPct(p.mean), "num"], [p.p_feasible == null ? "—" : pct(p.p_feasible), "num"],
      [p.note ?? (p.ready_by ? `約 ${p.ready_by} 滿 12 次` : "")]]),
    ...(r.warrants ?? []).map((w) => [[w.name], [`${w.settled} 筆（持有中 ${w.holding}、等進場 ${w.pending}${w.estimated ? `；${w.estimated} 筆用到估計的價格` : ""}）`, "num"],
      [w.mean == null ? "—" : `${signedPct(w.mean)}（預估 ${signedPct(w.pred_mean)}）`, "num"], [w.p_feasible == null ? "—" : pct(w.p_feasible), "num"],
      [w.ready_by ? `約 ${w.ready_by} 滿 6 個月` : ""]]),
  ];
  if (prog.length) {
    const box = document.createElement("details");
    box.append(Object.assign(document.createElement("summary"), { textContent: "紙上交易與權證的進度（照原本的規則）" }),
      simpleTable([["項目"], ["已完成", "num"], ["平均每次", "num"], ["可行機率", "num"], ["何時能判斷"]], prog));
    card.append(box);
  }
  card.append(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "時間重疊的預測算同一次；累積 5 次後開始顯示實際可行機率，滿 10 次才下結論。"
      + "實際可行機率的意思：大盤是「比只看平常的比例準」的機會；名單是「看好的那一半真的表現比較好」的機會；個股趨勢（12-07 以前的燈號）是「上漲趨勢的股票之後真的比下跌趨勢的好」的機會。"
      + "判斷標準在看到結果前就寫好了；結果不好時要不要暫停使用，由你決定。這是模型的判斷與機率，不是投資建議。",
  }));
  return card;
}

async function loadAdvice() {
  // 權證：做多、做空名單直接用權證的方向型名單（使用者 2026-12-04 要求「操作建議的做多與做空應與權證的個股一致」）
  // 線圖資料：做多、做空名單的虛線走勢用（2026-12-14 起）；讀不到就不畫那一欄
  const [r, review, stl, w, n5, cc, board] = await Promise.all([load("advice"), load("live_review").catch(() => ({})),
    load("stock_turning").catch(() => ({})), load("warrants").catch(() => ({})), load("next5").catch(() => ({})),
    load("chart_compare").catch(() => ({})), load("plan").catch(() => null)]);
  const key = changed("advice", [r, review, stl, w, n5, cc, board]);
  if (!key) return;
  if (!r.strategies.length) {
    $("advice-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有名單：等今晚的每日更新跑完就會出現。",
    }));
    return;
  }
  const uni = new Set((stl?.stocks ?? []).map((x) => x.stock_id));  // 每天有燈號的股票（不含自選清單的 ETF）
  // 2026-12-26 起（使用者「讓人可以更直接的進行操作」）：最上面是今天要做的事，再來是名單和對應的權證，其他收在下面（內容一樣，沒有少）
  const why = r.direction ? directionCard(r.direction, lightMap(stl), uni, w, n5, stl, cc) : null;
  const past = [r.ledger?.kinds?.length ? ledgerCard(r.ledger) : null, review?.items?.length ? reviewCard(review) : null].filter(Boolean);
  const main = r.strategies.filter((s) => !isLow(s));
  const low = r.strategies.filter(isLow);
  const card = (s) => strategyCard(s, r.as_of);
  const rest = [];
  if (low.length) {
    const box = document.createElement("details");
    box.className = "low-strategies";
    const sum = document.createElement("summary");
    sum.textContent = `收起來的策略（${low.length} 個：可行機率低於 ${pct(LOW_FEASIBILITY)}，或紙上交易已淘汰；仍照常記錄）`;
    const retired = low.filter((s) => s.retired);
    const note = Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: retired.length ? `已淘汰：${retired.map((s) => `${s.strategy}（${s.retired_reason ?? ""}）`).join("、")}`
        : "淘汰規則：紙上交易滿 12 次、可行機率低於 30% 就自動淘汰，回到 50% 以上才恢復。目前沒有策略被淘汰。",
    });
    box.append(sum, note, adviceOverview(low, `收起來的策略（${low.length} 個）`));
    // 收起來的策略打開時才畫（平常不看，省下時間）
    box.addEventListener("toggle", () => {
      if (box.open && !box.dataset.drawn) {
        box.dataset.drawn = "1";
        box.append(...low.map(card));
      }
    });
    rest.push(box);
  }
  // 策略卡片很多：先畫前兩張，其他的在畫面出來後補上
  const cards = document.createElement("div");
  cards.className = "contents";
  cards.append(...main.slice(0, 2).map(card));
  const about = el("p", { className: "muted small", textContent: `資料到 ${r.as_of}。每個策略的規則定好後就不再改：每天收盤後照規則產生名單，假設隔天開盤用股票期貨（每口 2,000 股）買進或放空。`
    + "「建立前的回測」是用過去資料算的，只供參考；要等紙上交易累積 10 次以上的結果才算確認。這不是投資建議。" });
  fill($("advice-list"), board ? boardCard(board, review?.soon) : why,
    board && why ? foldBar("每一檔為什麼看好或不看好、大盤會漲還是會跌", why) : null,
    past.length ? foldBar("以前說的，後來準不準", ...past) : null,
    foldBar(`其他挑股票的方法（${r.strategies.length} 種，只做紙上交易）`, about, adviceOverview(main), cards, ...rest));
  drawInBatches("advice", main.slice(2), (batch) => cards.append(...batch.map(card)));
  drawn.set("advice", key);
}

function strategyCard(s, asOf) {
  const card = document.createElement("div");
  card.className = "card advice";
  card.id = `advice-${s.strategy}`;
  const h = document.createElement("h2");
  h.textContent = `${s.strategy}｜${s.version} `;
  const badge = document.createElement("span");
  badge.className = `badge ${s.active ? "Normal" : "Elevated"}`;
  badge.textContent = s.active ? "持有中" : "已到期，等待下一次訊號";
  h.append(badge);
  if (s.retired) {
    h.append(Object.assign(document.createElement("span"), { className: "badge Extreme", textContent: "已淘汰" }));
  }
  const plain = strategyPlain(s);
  const pairs = [
    ...(plain ? [["做法", plain]] : []),
    ["可行機率（建立前的回測）", s.history_feasibility == null ? "—" : `${pct(s.history_feasibility)}（只供參考，說明在下方「完整規則」）`],
    ["紙上交易", paperText(s.paper)],
    ["這次到現在", s.open_pnl
      ? `合計 ${signedPct(s.open_pnl.net)}（做多的股票平均 ${s.open_pnl.long == null ? "—" : signedPct(s.open_pnl.long)}；`
        + `放空的股票平均 ${s.open_pnl.short == null ? "—" : signedPct(s.open_pnl.short)}`
        + `${s.open_pnl.short > 0 ? "，漲了對放空是虧" : s.open_pnl.short < 0 ? "，跌了對放空是賺" : ""}）；`
        + `${s.open_pnl.entry_date} 開盤進場，到 ${s.open_pnl.as_of} 收盤共 ${s.open_pnl.days} 個交易日；只算股價，不含股利和成本`
      : "還沒進場（下一個交易日開盤進場）"],
    ["名單日期", `${s.signal_date} 收盤後產生，下一個交易日開盤進場`],
    ["預計換股", `${s.exit_date} 開盤（已扣掉國定假日；颱風假等臨時休市會再順延）`],
  ];
  const tx = taifexText(s.taifex);
  if (tx) pairs.push(["用台指期抵銷大盤漲跌", tx]);
  if (s.capital != null) {
    pairs.push(["資金規模", `做多、做空各約 ${money(s.capital)} 元；照口數合計約 ${money(s.notional)} 元（做多 ${s.long.length} 檔、做空 ${s.short.length} 檔）`]);
  } else {
    pairs.push(["每檔各 1 口", `合約價值合計約 ${money(s.notional)} 元`]);
  }
  const tables = document.createElement("div");
  tables.className = "grid2";
  tables.append(pickTable("做多", s.long, asOf));
  if (s.short.length) tables.append(pickTable("做空", s.short, asOf));
  const more = document.createElement("details");
  const sum = document.createElement("summary");
  sum.textContent = "完整規則與回測說明";
  const desc = document.createElement("p");
  desc.className = "muted small";
  desc.textContent = s.description;
  more.append(sum, desc);
  if (s.history_note) more.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: `回測：${s.history_note}` }));
  card.append(h, dl(pairs), tables, more);
  return card;
}

// ---------------------------------------------------------------- 權證

function warrantLegs(legs) {
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = "<tr><th>代號</th><th>名稱</th><th>類型</th><th class=\"num\">履約價</th><th class=\"num\">行使比例</th>"
    + "<th>最後交易日</th><th class=\"num\">買價</th><th class=\"num\">賣價</th>"
    + "<th class=\"num\" title=\"用賣價反推；越高代表權證越貴\">價格裡的漲跌幅度（一年）</th>"
    + "<th class=\"num\">價內外</th><th class=\"num\">成交（張）</th>"
    + "<th class=\"num\" title=\"過去模型預估相近的股票，到這檔權證到期為止實際的漲跌幅度\">到期前模型預估的漲跌幅度（一年）</th></tr>";
  const body = document.createElement("tbody");
  body.replaceChildren(...legs.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.code), cell(x.name), cell(x.type), cell(fmtNum(x.strike), "num"), cell(String(x.ratio), "num"),
      cell(x.last_day), cell(about(x, x.bid), "num"), cell(askText(x), "num"), cell(pct(x.iv_ask), "num"),
      cell(`${x.moneyness >= 0 ? "價內" : "價外"} ${pct(Math.abs(x.moneyness), 1)}`, "num"),
      cell(x.volume == null ? "—" : fmtNum(Math.round(x.volume)), "num"),
      cell(x.vol_to_expiry == null ? "—" : pct(x.vol_to_expiry), "num"));
    return tr;
  }));
  table.append(head, body);
  return table;
}

// 名單上每一檔下面的說明列（為什麼看好、不看好）：跨整張表，文字會換行
function whyRow(text, span) {
  const tr = document.createElement("tr");
  tr.className = "why";
  const td = Object.assign(document.createElement("td"), { colSpan: span });
  td.append(Object.assign(document.createElement("div"), { textContent: text }));
  tr.append(td);
  return tr;
}

// 名單裡另起一段的標題列（續看）
function partRow(text, span) {
  const tr = document.createElement("tr");
  tr.className = "part";
  const td = Object.assign(document.createElement("td"), { colSpan: span });
  td.append(Object.assign(document.createElement("div"), { textContent: text }));
  tr.append(td);
  return tr;
}

// subs：每一列下面的說明（沒有的是空字串）
function simpleTable(headers, rows, subs = null) {
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const tr = document.createElement("tr");
  for (const [text, cls] of headers) {
    const th = document.createElement("th");
    th.textContent = text;
    if (cls) th.className = cls;
    tr.append(th);
  }
  head.append(tr);
  const body = document.createElement("tbody");
  body.replaceChildren(...rows.flatMap((cells, k) => {
    const row = document.createElement("tr");
    row.append(...cells.map(([text, cls]) => cell(text, cls)));
    return subs?.[k] ? [row, whyRow(subs[k], headers.length)] : [row];
  }));
  table.append(head, body);
  return table;
}

// 權證組合的紙上交易：每天的前 10 名，下一個交易日收盤以賣價進場，持有後以買價賣出；比較實際與模型預估
function warrantPaperCard(p, horizon) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = "紙上交易（驗證這一頁的機率）";
  if (!p || p.first_signal == null) {
    card.append(h, Object.assign(document.createElement("p"), { className: "muted", textContent: "還沒有紙上交易紀錄。" }));
    return card;
  }
  const pairs = [
    ["開始日期", `${p.first_signal} 開始；每天記下前 10 名，隔天收盤用賣價買進，放 ${horizon} 個交易日後用收盤的買價賣出（上市權證 2026-12-28 起用估計的價格）`
      + (p.hold_days?.some((d) => d !== horizon) ? `（2026-12-04 起從 ${Math.max(...p.hold_days)} 天改成 ${horizon} 天；之前記下的照 ${Math.max(...p.hold_days)} 天結算）` : "")],
    ["目前", `等進場 ${p.pending} 組、持有中 ${p.holding} 組、已結算 ${p.settled} 組（${p.signal_days} 天的名單${p.estimated ? `，${p.estimated} 組用到估計的價格` : ""}）${p.failed ? `、買不到 ${p.failed} 組` : ""}`],
  ];
  if (p.settled) {
    pairs.push(
      ["平均報酬", `實際 ${signedPct(p.mean)}；模型預估 ${signedPct(p.pred_mean)}`],
      ["賺錢的比例", `實際 ${pct(p.win)}；模型預估 ${pct(p.pred_p_win)}`],
      ["可行機率", p.feasibility == null ? `要滿 6 個月才算（目前 ${p.months} 個月）；模型預估 ${pct(p.pred_feasibility)}` : `${pct(p.feasibility)}（模型預估 ${pct(p.pred_feasibility)}）`],
    );
  } else {
    pairs.push(["結果", `第一批要 ${p.hold_days?.length ? Math.max(...p.hold_days) : horizon} 個交易日後才會結算`]);
  }
  card.append(h, dl(pairs));
  if (p.recent?.length) {
    card.append(simpleTable([["名單日"], ["名次", "num"], ["股票"], ["認購"], ["認售"], ["實際", "num"], ["模型預估", "num"]],
      p.recent.map((x) => [[x.signal_date], [String(x.rank), "num"], [x.stock_id], [x.call_code], [x.put_code],
        [signedPct(x.net), "num"], [signedPct(x.pred_mean), "num"]])));
  }
  return card;
}

// 方向型權證：看好的買認購、不看好的買認售（每檔標的一檔權證）；2026-12-22 起由核心 AI 挑（d.rule === AI_RULE），
// 核心 AI 沒有算出來時照方向機率挑（以前的挑法，d.rule === "方向機率"）
function directionalCard(d, paper, horizon, lights = new Map()) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  const ai = byAi(d);
  const cur = !ai && d.rule === "方向機率";
  h.textContent = `方向型權證：${ai ? "核心 AI 挑的" : "照方向機率挑"}（和操作建議的做多、做空名單相同），看好的買認購、不看好的買認售（各${ai ? " " : "最多 "}10 名；放 ${horizon} 個交易日）`;
  // 續看的接在那一邊的 10 檔後面
  const all = ai ? [true, false].flatMap((up) => [...d.top.filter((c) => c.side === sideOf(up)), ...keptOf(d, up)]) : d.top;
  const rows = all.map((c, k) => [
    [String(ai ? c.rank ?? "—" : k + 1), "num"], [nameCell(`${c.stock_id} ${c.stock_name}`, c)],
    [(c.side === "看多" ? "看好" : c.side === "看空" ? "不看好" : c.side) + (c.kept ? "（續看）" : "")],
    [lightText(lights.get(c.stock_id), ai ? null : c.side, !ai)],
    [dirChance(lights, c, ai || cur), "num"],
    // 核心 AI 的名單：沒有符合條件權證的股票照樣列（c.leg 是 null）
    [c.leg ? `${c.leg.code} ${c.leg.name}` : `沒有符合條件的${c.side === "看多" ? "認購" : "認售"}權證`],
    [askText(c.leg), "num"], [c.leg ? pct(c.leg.iv_ask) : "—", "num"], [c.pred_vol == null ? "—" : pct(c.pred_vol), "num"],
    [c.leg ? fmtNum(Math.round(c.leg.volume)) : "—", "num"],
    [c.feasibility == null ? "—" : pct(c.feasibility), "num"], [c.p_win == null ? "—" : pct(c.p_win), "num"], [c.mean == null ? "—" : signedPct(c.mean), "num"],
    [c.expiry ? String(c.expiry.days) : "—", "num"], [c.expiry ? pct(c.expiry.vol) : "—", "num"],
    [c.expiry ? `${pct(c.expiry.feasibility)}／${signedPct(c.expiry.mean)}／${signedPct(c.expiry.median)}／${pct(c.expiry.p_win)}` : "—", "num"],
  ]);
  card.append(h, simpleTable([[ai ? `名次（共 ${d.rank_n ?? "—"} 檔）` : "#", "num"], ["股票"], ["方向"], ["燈號"],
    [`${MONTH_TH}（有歷史驗證）`, "num"], ["權證"], ["買進價（賣價）", "num"],
    ["價格裡的漲跌幅度（一年）", "num"], ["模型預估的漲跌幅度（一年）", "num"], ["成交（張）", "num"], ["可行機率", "num"],
    ["單次賺錢的機會", "num"], ["平均報酬", "num"], ["離到期還有幾個交易日", "num"], ["到期前預估的漲跌幅度（一年）", "num"],
    ["放到到期：可行機率／平均／中間值／賺錢機會", "num"]], rows));
  const lines = [
    `「可行機率、單次賺錢的機會、平均報酬」是放 ${horizon} 個交易日後賣掉的結果；最後一欄是一直放到到期：大多數時候會虧（賺錢的機會常常只有 2–3 成），`
      + "平均報酬靠少數幾次大動撐起來（認購靠大漲、認售靠大跌），數字很不穩定。",
    "權證價格裡的漲跌幅度比模型預估的大，代表權證偏貴。",
    lightAgree(d.top, lights, d),
    cur ? `今天有符合條件權證的 ${d.stocks} 檔股票中，紅色系燈號、有認購的 ${d.calls_pool} 檔，綠色系燈號、有認售的 ${d.puts_pool} 檔可以排。`
      + (d.calls_pool === 0 ? "今天沒有買得到認購權證的紅色系股票，所以看好那邊是空的。" : "")
      + (d.puts_pool === 0 ? "今天沒有買得到認售權證的綠色系股票，所以不看好那邊是空的。" : "")
      + "認售權證通常比認購貴，所以不看好那邊的可行機率通常比較低。" : "",
    "這些可行機率是推算的數字，紙上交易會驗證。",
    ai ? goneText(d, true) + goneText(d, false) : "",
    ai && all.some((c) => rankWhy(lights.get(c.stock_id))) ? "每檔為什麼看好、不看好，寫在「操作建議」分頁的做多、做空名單上。" : "",
    ai && all.some((c) => !c.leg) ? `沒有符合條件權證的股票照樣留在名單上，原因：${noLegText(all)}。${futuresNote(all)}` : "",
    ai && all.length > d.top.length ? "紙上交易只記前 10 名、最後 10 名，不記續看的。" : "",
    ai && !paper?.first_signal ? "核心 AI 挑的名單，紙上交易從下一次每日更新開始記；檢驗看的是股票，權證賺不賺還沒有結果。" : "",
  ];
  const how = paper?.rule === AI_RULE ? "核心 AI 挑的" : "照方向機率挑";
  if (paper?.first_signal) {
    lines.push(paper.settled
      ? `紙上交易（${paper.first_signal} 起，${how}）：已結算 ${paper.settled} 筆${paper.estimated ? `（${paper.estimated} 筆用到估計的價格）` : ""}，實際平均 ${signedPct(paper.mean)}（模型說 ${signedPct(paper.pred_mean)}）、`
        + `賺錢的比例 ${pct(paper.win)}（模型說 ${pct(paper.pred_p_win)}）、方向猜對 ${pct(paper.dir_ok)}`
      : `紙上交易（${paper.first_signal} 起，${how}）：等進場 ${paper.pending}、持有中 ${paper.holding}，第一批 ${horizon} 個交易日後結算。`);
  }
  // 之前的挑法（照方向機率 12-21 以前、照虛線 12-04 到 12-08、照方向模型 12-03 以前）照舊結算，各自算，不和現在的混在一起
  for (const old of paper?.olds ?? (paper?.old ? [paper.old] : [])) {
    if (!old?.first_signal) continue;
    const span = old.last_signal && old.last_signal !== old.first_signal ? `${old.first_signal} 到 ${old.last_signal}` : `${old.first_signal} 起`;
    lines.push(`之前的名單（${span}，${old.rule ?? "照方向模型挑"}、放 ${old.hold_days} 個交易日）照舊結算，不和現在的混在一起算：`
      + (old.settled ? `已結算 ${old.settled} 筆，實際平均 ${signedPct(old.mean)}（模型說 ${signedPct(old.pred_mean)}）、賺錢的比例 ${pct(old.win)}、方向猜對 ${pct(old.dir_ok)}`
        : `等進場 ${old.pending}、持有中 ${old.holding}`) + "。");
  }
  for (const t of lines.filter(Boolean)) card.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: t }));
  return card;
}

async function loadWarrants() {
  const [r, stl, board] = await Promise.all([load("warrants"), load("stock_turning").catch(() => ({})), load("plan").catch(() => null)]);
  const key = changed("warrants", [r, stl, board]);
  if (!key) return;
  const lights = lightMap(stl);
  // 2026-12-26 起：最上面是今天要做的事，再來是名單上每一檔合用的權證、查一檔股票的權證；算得比較細的收在下面
  const first = [board ? foldBar(`名單上每一檔合用的權證（${mdDate(board.as_of)} 收盤的價格）`, el("div", { className: "card" }, board.late ? note(board.late) : null, legGrid(board), estText(r) ? el("p", { className: "muted small", textContent: estText(r) }) : null)) : null, warrantLookupCard()];
  if (!r.top || !r.top.length) {
    fill($("warrants-list"), ...first, el("p", { className: "muted", textContent: "還沒有權證的資料：等今晚的每日更新跑完就會出現。" }));
    return;
  }
  const one = [], cards = [el("p", { className: "muted small", textContent: `每天收盤後，替每檔股票找出最好的「認購＋認售」組合：兩邊張數配好，小漲小跌時盈虧互抵，不押方向。`
    + `只挑最近一個交易日成交至少 10 張、買賣價差不超過 5% 的權證（上市的看不到收盤的買賣價，改看平常有沒有好好掛價），假設買進後放 ${r.horizon} 個交易日（約三週）。`
    + "可行機率 = 一直這樣做會賺錢的機率；單次賺錢的機會 = 做一次會賺錢的機率。權證沒有免費的歷史價格可以回測，這些數字是用模型推算的。"
    + `價格是 ${r.as_of} 收盤的；比較了 ${r.stocks} 檔股票的 ${fmtNum(r.pairs)} 種組合（權證 ${fmtNum(r.candidates)} 檔）。這不是投資建議。` })];
  if (r.top[0].feasibility < 0.8) {
    cards.push(Object.assign(document.createElement("p"), {
      className: "card muted",
      textContent: `目前沒有可行機率 80% 以上的組合（最高 ${pct(r.top[0].feasibility)}）：權證價格普遍偏貴（價格裡算進去的漲跌幅度比模型預估的大），`
        + "同時買認購和認售，平均是虧的。",
    }));
  }
  if (r.directional?.top?.length) one.push(directionalCard(r.directional, r.directional_paper, r.horizon, lights));
  const refs = putReference(r.directional, lights, null, "h2");
  if (refs.length) {
    const card = Object.assign(document.createElement("div"), { className: "card" });
    card.append(...refs);
    one.push(card);
  }
  cards.push(warrantPaperCard(r.paper, r.horizon));
  if (r.groups?.length) {
    const card = document.createElement("div");
    card.className = "card";
    const h = document.createElement("h2");
    h.textContent = "很會漲跌的股票，是不是比較適合認購和認售一起買？";
    card.append(h, simpleTable(
      [["分組"], ["股票數", "num"], ["模型預估的漲跌幅度（一年）", "num"], ["權證貴多少（價格裡的 − 模型預估）", "num"], ["權證貴多少（對到期前的預估）", "num"],
        ["最好組合的可行機率（平均）", "num"], ["可行機率 80% 以上的比例", "num"], ["平均報酬", "num"]],
      r.groups.map((g) => [[g.group], [String(g.stocks), "num"], [pct(g.pred_vol), "num"], [signedPct(g.iv_gap).replace(/\.\d+%/, "%"), "num"],
        [g.iv_gap_expiry == null ? "—" : signedPct(g.iv_gap_expiry).replace(/\.\d+%/, "%"), "num"],
        [pct(g.feasibility), "num"], [pct(g.share_80), "num"], [signedPct(g.mean), "num"]]),
    ));
    card.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "一起買要賺錢，股價實際的漲跌要比權證價格裡算進去的還大。很會漲跌的股票，權證也賣得比較貴；「貴多少」越小（甚至是負的）才越有利。",
    }));
    cards.push(card);
  }
  cards.push(...r.top.map((c, k) => {
    const card = document.createElement("div");
    card.className = "card advice";
    const h = document.createElement("h2");
    h.textContent = `${k + 1}. ${c.stock_id} ${c.stock_name}｜認購＋認售（${c.lot_ratio[0]} 張配 ${c.lot_ratio[1]} 張）`;
    const pairs = [
      ["可行機率", pct(c.feasibility)],
      ["單次賺錢的機會", pct(c.p_win)],
      [`平均報酬（${r.horizon} 個交易日）`, signedPct(c.mean)],
      ["股票", `收盤 ${fmtNum(c.spot)}；模型預估一年的漲跌幅度 ${pct(c.pred_vol)}（${c.tier}）；比較了 ${c.pairs} 種組合`],
      ["張數", `認購 ${c.lot_ratio[0]} 張配認售 ${c.lot_ratio[1]} 張：股價小漲小跌時兩邊盈虧互抵，不押方向`],
      ["漲跌抵掉以後還剩", c.net_delta_shares == null ? "—"
        : `照建議張數，相當於 ${c.net_delta_shares >= 0 ? "+" : ""}${c.net_delta_shares.toFixed(1)} 股的股票（單邊約 ${c.side_delta_shares.toFixed(1)} 股）`],
      ["最少要買", c.lots
        ? `認購 ${c.lots[0]} 張＋認售 ${c.lots[1]} 張，約 ${money(c.cost)} 元（機率沒算手續費）`
        : "—"],
    ];
    card.append(h, dl(pairs), warrantLegs(c.legs));
    return card;
  }));
  if (r.all?.length > r.top.length) {
    const box = document.createElement("details");
    box.className = "card";
    const sum = document.createElement("summary");
    sum.textContent = `全部 ${r.all.length} 檔股票的最好組合`;
    box.append(sum, simpleTable(
      [["名次", "num"], ["股票"], ["分組"], ["模型預估的漲跌幅度（一年）", "num"], ["可行機率", "num"], ["平均報酬", "num"], ["認購"], ["認售"]],
      r.all.map((c, k) => [[String(k + 1), "num"], [`${c.stock_id} ${c.stock_name}`], [c.tier], [pct(c.pred_vol), "num"],
        [pct(c.feasibility), "num"], [signedPct(c.mean), "num"],
        [`${c.legs[0].code}（${askText(c.legs[0])} 元，價格裡的漲跌幅度 ${pct(c.legs[0].iv_ask)}）`],
        [`${c.legs[1].code}（${askText(c.legs[1])} 元，價格裡的漲跌幅度 ${pct(c.legs[1].iv_ask)}）`]]),
    ));
    cards.push(box);
  }
  cards.push(Object.assign(document.createElement("p"), { className: "muted small", textContent: r.note ?? "" }));
  fill($("warrants-list"), ...first, one.length ? foldBar("名單上每一檔權證的完整數字和紙上交易", ...one) : null,
    foldBar("另一種玩法：同一檔股票同時買認購和認售（不管漲跌，動得夠大才賺）",
      ...(board?.pairs?.length ? [pairCard(board), foldBar("組合的完整數字、算法和紙上交易", ...cards)] : cards)));
  drawn.set("warrants", key);
}

// ---------------------------------------------------------------- 今天要做的事
// 使用者 2026-12-26「你重新思考如何讓操作股票更簡單」：填一次金額，每天只看一張單子，做完就打勾；網頁記得手上有什麼，
// 下一張單子就會說哪檔賣、哪檔留著。買幾股、賣哪檔、每一句話都是 Rust 算的（crates/app/src/plan.rs；AI 對話、指令
// fincial plan 是同一份），這裡只管畫和記。金額、打勾、手上有什麼只存在這個瀏覽器，伺服器算完不留。
// 同一天的單子照「那天開始時手上有的」（held0、listed0、legs0）算，打勾另外記在 done：打了勾單子不會變，也能取消。
// 換了一天、改了金額或手上的股票，就把打過勾的算進手上有的，重新開一張。
const TODO_KEY = "fincial.todo";
const TODO_WAYS = [["stock", "買股票"], ["call", "權證：漲才賺"], ["put", "權證：跌才賺"]];
const TODO_COUNTS = [[0, "10 檔"], [5, "5 檔"], [3, "3 檔"], [1, "1 檔"]];
const todo = { tab: "summary", state: null, data: null, asked: "", at: 0, box: null };

// 「10 萬」「100,000」「３０萬元」→ 元；空白是 0，看不懂是 null
function parseMoney(text) {
  const t = text.normalize("NFKC").replace(/[\s,、元]/g, "");
  if (!t) return 0;
  const m = /^(\d+(?:\.\d+)?)([萬億]?)$/.exec(t);
  return m ? Math.round(Number(m[1]) * ({ 萬: 1e4, 億: 1e8 }[m[2]] ?? 1)) : null;
}
function moneyRead(v) {
  const [n, unit] = v >= 1e8 ? [v / 1e8, "億元"] : v >= 1e4 ? [v / 1e4, "萬元"] : [v, "元"];
  return `${fmtNum(n, { maximumFractionDigits: 2 })} ${unit}`;
}

// open：每一種買法最後一張單子上有哪幾件（換一天時問沒有打勾的做了沒有）；ask：還沒回答的那一次；quiet：說過「都沒有做」，下次打勾以前不再問；
// cant：今天在券商 App 上買不到的權證代號（換一天就清掉）；fund：一半放 0050；paid0：照單子買的股票各花了多少（代號 → 元），
// 0050 那一半才知道還差多少、還有沒有錢買
function todoRead() {
  const blank = { stock: 0, warrant: 0, way: "stock", wayW: "call", count: 0, all: false, fund: false, day: "",
    held0: [], listed0: [], legs0: [], paid0: {}, done: [], open: {}, ask: null, quiet: false, cant: [] };
  try {
    const v = JSON.parse(localStorage.getItem(TODO_KEY) ?? "{}");
    return v && typeof v === "object" ? { ...blank, ...v } : blank;
  } catch (_) {
    return blank;
  }
}
function todoSave() {
  try {
    localStorage.setItem(TODO_KEY, JSON.stringify(todo.state));
  } catch (_) {
    /* 瀏覽器不給存：只記到關掉頁面 */
  }
}
// 手上的股票：和「我的持股」分頁同一份；瀏覽器不給讀是 null
function heldNow() {
  try {
    return [...new Set(parseHoldings(localStorage.getItem(HOLDINGS_KEY) ?? ""))];
  } catch (_) {
    return null;
  }
}
function setHeld(ids) {
  const text = ids.join(", ");
  try {
    localStorage.setItem(HOLDINGS_KEY, text);
  } catch (_) {
    /* 同上 */
  }
  $("holdings").value = text;
  if (todo.held && document.activeElement !== todo.held) todo.held.value = text;
}
// 打了這些勾以後，手上有什麼（listed：照單子買的股票；legs：照單子買的權證，記得哪一天賣）
function todoAfter(s) {
  const held = new Set(s.held0), listed = new Set(s.listed0), legs = new Map(s.legs0.map((l) => [l.code, l])), paid = new Map(Object.entries(s.paid0));
  for (const t of s.done) {
    if (t.leg) {
      t.sell ? legs.delete(t.leg.code) : legs.set(t.leg.code, t.leg);
      continue;
    }
    for (const set of [held, listed]) t.sell ? set.delete(t.id) : set.add(t.id);
    if (t.sell) paid.delete(t.id);
    else if (t.cost) paid.set(t.id, (paid.get(t.id) ?? 0) + t.cost);
  }
  return { held: [...held], listed: [...listed].filter((id) => held.has(id)), legs: [...legs.values()],
    paid: Object.fromEntries([...paid].filter(([id]) => held.has(id))) };
}
// 打過勾的算進手上有的
function todoSnap(s) {
  const a = todoAfter(s), ticked = new Set(s.done.map((t) => t.key));
  for (const k of Object.keys(s.open)) s.open[k] = s.open[k].filter((t) => !ticked.has(t.key));
  Object.assign(s, { held0: a.held, listed0: a.listed, legs0: a.legs, paid0: a.paid, done: [] });
}
const todoWay = () => (todo.tab === "warrants" ? todo.state.wayW : todo.state.way);
// 單子上的一件事；key 是打勾用的名字（買是 +、賣是 -，後面接股票或權證的代號）
const todoWho = (a) => (a.leg ? `${a.leg.code} ${a.leg.name}` : `${a.id} ${a.name}`);
const todoItem = (a, sell, way) => ({ key: `${sell ? "-" : "+"}${a.leg ? a.leg.code : a.id}`, sell, way, id: a.id, leg: a.leg ?? null, cost: a.cost ?? 0, text: `${a.what} ${todoWho(a)}` });

// 別的地方改過手上的股票（「我的持股」分頁）：照新的重新開一張
function todoSync() {
  const s = todo.state, now = heldNow(), a = todoAfter(s);
  if (now && (now.length !== a.held.length || now.some((id) => !a.held.includes(id)))) {
    todoSnap(s);
    s.held0 = now;
    s.listed0 = s.listed0.filter((id) => now.includes(id));
    s.paid0 = Object.fromEntries(Object.entries(s.paid0).filter(([id]) => now.includes(id)));
    todoSave();
  }
  return todoLoad();
}

async function todoLoad() {
  const s = todo.state, way = todoWay();
  // 買了漲的又改看跌的（或反過來）：買的先算進手上有的，同一筆錢才不會花兩次
  if (way !== "stock" && s.done.some((t) => t.leg && !t.sell && t.way !== way)) {
    todoSnap(s);
    todoSave();
  }
  const ask = { money: way === "stock" ? s.stock : s.warrant, count: s.count, way, all: s.all, held: s.held0, listed: s.listed0, legs: s.legs0,
    ...(way === "stock" ? { fund: s.fund, paid: s.paid0 } : { cant: s.cant }) };
  const key = JSON.stringify(ask);
  if (todo.asked === key && Date.now() - todo.at < SHARED_TTL) return todoDraw();
  const turn = (todo.turn = {});
  let r;
  try {
    r = await invoke("todo", { ask });
  } catch (e) {
    if (todo.turn !== turn) return undefined;
    Object.assign(todo, { asked: "", data: null });
    return todoDraw(String(e?.message ?? e));
  }
  if (todo.turn !== turn) return undefined; // 又改了：等新的那一次
  if (r.day !== s.day) {
    // 新的一張：昨天打過勾的算進手上有的；沒有打勾的先問做了沒有（不然會叫人再買一次）
    const ticked = new Set(s.done.map((t) => t.key));
    const left = new Map(Object.values(s.open).flat().filter((t) => !ticked.has(t.key)).map((t) => [t.key, t]));
    if (s.day && left.size && !s.quiet) s.ask = { day: s.day, items: [...left.values()] };
    todoSnap(s);
    Object.assign(s, { open: {}, day: r.day, cant: [] });
    todoSave();
    return todoLoad();
  }
  Object.assign(todo, { data: r, asked: key, at: Date.now() });
  s.open[way] = r.sample ? [] : [...r.sell.map((a) => todoItem(a, true, way)), ...r.buy.map((a) => todoItem(a, false, way))];
  todoSave();
  return todoDraw();
}

// 「細節」：按了才在下面打開
function moreRows(rows, ...extra) {
  if (!rows?.length && !extra.length) return [];
  const box = el("div", { className: "more advice", hidden: true }, rows?.length ? dl(rows) : null, ...extra);
  const b = el("button", { type: "button", className: "more-btn", textContent: "細節" });
  b.setAttribute("aria-expanded", "false");
  b.addEventListener("click", () => {
    box.hidden = !box.hidden;
    b.setAttribute("aria-expanded", String(!box.hidden));
    b.textContent = box.hidden ? "細節" : "收起";
  });
  return [b, box];
}
const sub = (text) => (text ? el("span", { className: "sub", textContent: text }) : null);
const todoWhat = (a, sell) => el("span", { className: "what" }, el("b", { className: sell == null ? "" : sell ? "sell" : "buy", textContent: a.what }), ` ${todoWho(a)}`);

function todoRow(a, sell) {
  const s = todo.state, item = todoItem(a, sell, todoWay());
  const box = el("input", { type: "checkbox", checked: s.done.some((t) => t.key === item.key) });
  const li = el("li", { className: box.checked ? "done" : "" });
  box.addEventListener("change", () => {
    s.done = s.done.filter((t) => t.key !== item.key);
    if (box.checked) {
      s.done.push(item);
      s.quiet = false;
    }
    li.classList.toggle("done", box.checked);
    todoTicked();
  });
  li.append(el("label", {}, box, el("span", {}, todoWhat(a, sell),
    sub([a.leg && a.id ? `${a.id} ${a.name}` : "", a.money].filter(Boolean).join("，")), sub(a.why))),
  ...moreRows(a.more, ...(a.leg && !sell ? [todoCant([...s.cant, a.leg.code], "App 上買不到，換一檔", item.key)] : [])));
  return li;
}
// 在券商 App 上買不到（沒有人在賣、貴太多）：改買下一順位，整張單子重算；別檔的張數不會變
function todoCant(cant, text, key) {
  return el("button", { type: "button", className: "linkish small", textContent: text, onclick: () => {
    const s = todo.state;
    Object.assign(s, { cant, done: s.done.filter((t) => t.key !== key) });
    todoSave();
    todoLoad().catch(showError);
  } });
}
// 打勾以後：記下來、手上的股票跟著變、數一數做完幾件
function todoTicked() {
  todoSave();
  setHeld(todoAfter(todo.state).held);
  todoCount();
}
function todoCount() {
  const { data: r, bar } = todo;
  if (!bar) return;
  const way = todoWay(), done = new Set(todo.state.done.map((t) => t.key));
  const items = [...r.sell.map((a) => todoItem(a, true, way)), ...r.buy.map((a) => todoItem(a, false, way))];
  const n = items.filter((t) => done.has(t.key)).length;
  const all = n === items.length;
  fill(bar, el("span", { textContent: all ? r.after : `做完 ${n}／${items.length} 件` }),
    el("button", { type: "button", className: "linkish small", textContent: all ? "全部取消" : "全部打勾", onclick: () => {
      const keys = new Set(items.map((t) => t.key));
      todo.state.done = [...todo.state.done.filter((t) => !keys.has(t.key)), ...(all ? [] : items)];
      if (!all) todo.state.quiet = false;
      todoTicked();
      todoDraw();
    } }));
}
// 手上的：留著、不用動（要賣的在上面打勾）
function todoKeep(a) {
  const gone = el("button", { type: "button", className: "linkish small", textContent: "手上已經沒有這檔了", onclick: () => {
    const s = todo.state;
    todoSnap(s);
    if (a.leg) s.legs0 = s.legs0.filter((l) => l.code !== a.leg.code);
    else {
      [s.held0, s.listed0] = [s.held0, s.listed0].map((v) => v.filter((id) => id !== a.id));
      delete s.paid0[a.id];
    }
    todoSave();
    setHeld(s.held0);
    todoLoad().catch(showError);
  } });
  return el("li", {}, el("span", {}, todoWhat(a), sub(a.why)), ...moreRows(a.more, gone));
}
// 上一張單子沒有打勾的：做了哪幾件
function todoLeft() {
  const s = todo.state, { day, items } = s.ask, picked = new Set();
  const answer = (xs) => {
    s.done.push(...xs);
    Object.assign(s, { quiet: !xs.length, ask: null });
    todoSnap(s);
    todoSave();
    setHeld(s.held0);
    todoLoad().catch(showError);
  };
  const some = el("button", { type: "button", textContent: "都沒有做", onclick: () => answer(items.filter((t) => picked.has(t.key))) });
  const row = (t) => {
    const box = el("input", { type: "checkbox" });
    box.addEventListener("change", () => {
      box.checked ? picked.add(t.key) : picked.delete(t.key);
      some.textContent = picked.size ? "只做了打勾的" : "都沒有做";
    });
    return el("li", {}, el("label", {}, box, el("span", { textContent: t.text })));
  };
  return el("div", { className: "note info" }, el("p", { textContent: `${mdDate(day)} 的單子有 ${items.length} 件沒有打勾，做了哪幾件？（網頁要知道手上有什麼，才不會叫你再買一次）` }),
    el("ul", { className: "todo-list" }, ...items.map(row)),
    el("div", { className: "today-go" }, el("button", { type: "button", textContent: "全部都做了", onclick: () => answer(items) }), some));
}

function todoDraw(error = "") {
  const { state: s, data: r, out } = todo, stock = todoWay() === "stock";
  todo.bar = null;
  todo.form.hidden = Boolean(error) && !r;
  todo.asof.textContent = r ? `照 ${mdDate(r.as_of)} 收盤的資料算的` : "";
  if (error || !r) return fill(out, el("p", { className: "muted", textContent: error || "計算中…" }));
  const rows = [...r.sell.map((a) => todoRow(a, true)), ...r.buy.map((a) => todoRow(a, false))];
  if (rows.length) todo.bar = el("div", { className: "todo-bar" });
  const facts = [["會漲還是會跌", r.odds], ["會賺會賠多少", r.risk], ["手續費", r.fee], ["之後怎麼做", r.next],
    ["先不要買", r.avoid.length ? `${r.avoid.join("、")}（不看好的；手上有的，單子會寫「賣掉」）` : ""]].filter(([, v]) => v);
  const para = (t) => el("p", { className: "small", textContent: t });
  fill(out, s.ask ? todoLeft() : null, r.late ? note(r.late) : null,
    r.sample ? note(`還沒有填金額，先用 ${moneyRead(r.sample)}示範。`, true) : null,
    el("p", { className: "today-line", textContent: r.head }), todo.bar,
    rows.length ? el("ul", { className: "todo-list" }, ...rows) : null,
    r.cant ? el("p", { className: "muted small" }, `你說買不到的 ${r.cant} 檔換掉了。`, todoCant([], "全部換回原本的")) : null,
    r.keep.length ? el("details", { className: "fold", open: r.keep.length <= 6 }, el("summary", { textContent: `手上的 ${r.keep.length} 檔不用賣` }),
      el("ul", { className: "todo-list" }, ...r.keep.map(todoKeep))) : null,
    el("div", { className: "advice todo-facts" }, dl(facts)),
    r.buy.length || r.sell.length ? fold(stock ? "怎麼下單" : "權證怎麼下單", el("ol", { className: "small" }, ...r.how.map((t) => el("li", { textContent: t })))) : null,
    r.notes.length ? fold("為什麼這樣買", ...r.notes.map(para)) : null,
    fold(r.past.length ? "有多少把握：以前的成績，和放 0050 比" : "有多少把握：以前的成績", para(r.sure), ...r.past.map(para)),
    el("p", { className: "muted small", textContent: `${r.note}金額、打勾、手上有什麼只存在這個瀏覽器（手機和電腦各記各的）。` }));
  todoCount();
  return undefined;
}

// 上面的輸入：金額、買哪一種、幾檔、手上有什麼。force：換了分頁或買法，正在打字的那一格也要換
function todoForm(force = false) {
  const s = todo.state, way = todoWay(), stock = way === "stock", v = stock ? s.stock : s.warrant;
  TODO_WAYS.forEach(([key], k) => {
    todo.ways[k].setAttribute("aria-pressed", String(key === way));
    todo.ways[k].hidden = key === "stock" && todo.tab === "warrants";
  });
  todo.label.textContent = stock ? "一共拿多少錢來做（含已經買的）" : "拿多少錢買權證（賠光也沒關係的錢）";
  todo.money.placeholder = stock ? "例如 100000" : "例如 10000";
  todo.options.textContent = stock ? "其他選項：買幾檔、全部拿去買、手上有什麼" : "其他選項：買幾檔";
  todo.count.options[0].textContent = stock ? "10 檔（檢驗過的做法）" : "最多 10 檔";
  if (force || document.activeElement !== todo.money) todo.money.value = v ? fmtNum(v) : "";
  todo.read.textContent = v ? moneyRead(v) : "";
  todo.count.value = String(s.count);
  todo.all.checked = s.all;
  todo.fund.checked = s.fund;
  if (document.activeElement !== todo.held) todo.held.value = holdingsText();
  for (const x of todo.stockOnly) x.hidden = !stock;
}

function todoCard() {
  if (todo.box) return todo.box;
  const s = (todo.state = todoRead());
  const later = (f) => {
    clearTimeout(todo.timer);
    todo.timer = setTimeout(() => f().catch(showError), 350);
  };
  const edit = (patch) => {
    todoSnap(s);
    Object.assign(s, patch);
    todoSave();
    todoForm();
    later(todoLoad);
  };
  todo.money = el("input", { type: "text", inputMode: "decimal", autocomplete: "off" });
  todo.money.addEventListener("input", () => {
    const v = parseMoney(todo.money.value);
    if (v == null) todo.read.textContent = "看不懂這個金額";
    else edit({ [todoWay() === "stock" ? "stock" : "warrant"]: v });
  });
  todo.money.addEventListener("keydown", (e) => e.key === "Enter" && todo.money.blur());
  todo.money.addEventListener("blur", () => todoForm(true));
  todo.label = el("span");
  todo.read = el("span", { className: "hint" });
  todo.ways = TODO_WAYS.map(([key, text]) => el("button", { type: "button", textContent: text, onclick: () => {
    if (todo.tab === "warrants") s.wayW = key;
    else Object.assign(s, { way: key }, key === "stock" ? {} : { wayW: key });
    todoSave();
    todoForm(true);
    todoLoad().catch(showError);
  } }));
  const ways = el("div", { className: "todo-ways", role: "group" }, ...todo.ways);
  ways.setAttribute("aria-label", "買哪一種");
  todo.count = el("select", { onchange: () => edit({ count: Number(todo.count.value) }) },
    ...TODO_COUNTS.map(([v, t]) => el("option", { value: String(v), textContent: t })));
  todo.all = el("input", { type: "checkbox", onchange: () => edit({ all: todo.all.checked }) });
  todo.fund = el("input", { type: "checkbox", onchange: () => edit({ fund: todo.fund.checked }) });
  const half = el("label", { className: "check" }, todo.fund, "一半放 0050（買了放著），另一半照名單");
  todo.held = el("input", { type: "text", autocomplete: "off", placeholder: "代號或名稱，例如 2330、台積電" });
  todo.held.addEventListener("input", () => later(() => {
    const text = todo.held.value;
    try {
      localStorage.setItem(HOLDINGS_KEY, text);
    } catch (_) {
      /* 同上 */
    }
    $("holdings").value = text;
    return todoSync();
  }));
  const more = [
    el("label", { className: "check" }, todo.all, "全部拿去買（不留現金，賺賠都比較大）"),
    el("label", { className: "grow" }, "我手上有的股票（買的時候打勾就會自動記）", todo.held)];
  todo.stockOnly = [half, ...more];
  todo.asof = el("span", { className: "muted small" });
  todo.options = el("summary");
  todo.form = el("div", {}, ways, el("div", { className: "todo-ask" },
    el("label", {}, todo.label, el("span", { className: "with-unit" }, todo.money, "元", todo.read)), half),
  el("details", { className: "fold" }, todo.options, el("div", { className: "todo-ask" }, el("label", {}, "買幾檔", todo.count), ...more)));
  todo.out = el("div", {}, el("p", { className: "muted", textContent: "計算中…" }));
  todo.box = el("div", { className: "card todo", id: "todo-card" },
    el("div", { className: "row-between" }, el("h2", { textContent: "今天要做的事" }), todo.asof), todo.form, todo.out);
  return todo.box;
}
// 同一張單子跟著分頁走：今日重點、操作建議、權證的最上面
function todoPlace(tab) {
  const slot = document.querySelector(`#tab-${tab} .todo-slot`);
  if (!slot) return;
  const card = todoCard();
  todo.tab = tab;
  if (card.parentNode !== slot) slot.append(card);
  todoForm(true);
  todoSync().catch(showError);
}

// 「我的持股」分頁：手上的每一檔照名單要怎麼做
async function loadHoldPlan() {
  const held = heldNow() ?? [], state = todo.state ?? todoRead(), a = todoAfter(state);
  if (!held.length && !a.legs.length) return fill($("hold-plan"));
  const r = await invoke("todo", { ask: { held, listed: a.listed.filter((id) => held.includes(id)), legs: a.legs, fund: state.fund, paid: a.paid } });
  const row = (x, sell) => el("li", {}, el("span", {}, todoWhat(x, sell), sub(x.why)), ...moreRows(x.more));
  return fill($("hold-plan"), el("div", { className: "card" },
    el("h2", { textContent: `照名單，手上的要怎麼做（${mdDate(r.as_of)} 收盤後算的）` }), r.late ? note(r.late) : null,
    el("ul", { className: "todo-list" }, ...r.sell.map((x) => row(x, true)), ...r.keep.map((x) => row(x))),
    el("p", { className: "muted small", textContent: `賣了就在「今日重點」最上面的單子打勾。${r.note}` })));
}

// 名單攤開：每檔排第幾、現在的價格、一個月後漲跌的機會、合用的權證（按「細節」看怎樣才賺）；整份名單都沒有合用的，只在上面說一次
function boardList(lines, kind) {
  const any = lines.some((l) => l.leg);
  const none = any || !lines.length ? null : el("p", { className: "muted small", textContent: `這 ${lines.length} 檔今天都沒有合用的${kind}權證（按「細節」看原因）。` });
  return [none, el("ul", { className: "todo-list" }, ...lines.map((l) => el("li", {}, el("span", {},
    el("span", { className: "what" }, el("b", { textContent: `${l.id} ${l.name}` }), l.price == null ? "" : ` ${priceFmt(l.price)} 元`),
    sub([l.place, l.up == null ? "" : `一個月後 ${l.up}% 會漲、${100 - l.up}% 會跌`].filter(Boolean).join("；")),
    sub(l.leg ? `${kind}：${l.leg}` : any ? `今天沒有合用的${kind}權證` : "")), ...moreRows(l.rows))))];
}
// 權證分頁：以權證為主，股票寫在下面
function legList(lines) {
  return el("ul", { className: "todo-list" }, ...lines.filter((l) => l.leg).map((l) => el("li", {}, el("span", {},
    el("span", { className: "what" }, el("b", { textContent: l.leg })), sub(`${l.id} ${l.name}${l.up == null ? "" : `：一個月後 ${l.up}% 會漲、${100 - l.up}% 會跌`}`),
    sub(l.rows.find(([k]) => k === "怎樣才賺")?.[1])), ...moreRows(l.rows))));
}
const PUT_REF = "不看好的股票常常買不到認售權證，所以另外列名次也在後面、買得到的；這樣換沒有檢驗過，只當參考。";
// 名單走到哪了：不用等一個月，每晚用收盤價算（只給人看，不拿來下結論、不拿來改模型）；0050 是「不挑股票、買了放著」的對照
function soonPart(soon) {
  if (!soon?.text) return [];
  const one = (v) => [v == null ? "—" : `${v > 0 ? "+" : ""}${(v * 100).toFixed(1)}%`, `num ${v > 0 ? "up" : v < 0 ? "down" : ""}`];
  const each = soon.lists.length ? fold("一份一份看", simpleTable([["名單"], ["過了", "num"], ["看好的", "num"], ["不看好的", "num"], ["全部股票", "num"], ["0050", "num"]],
    soon.lists.map((s) => [[mdDate(s.date)], [`${s.days} 天`, "num"], ...[s.top, s.bottom, s.all, s.etf].map(one)]))) : null;
  each?.classList.add("soon");
  return [soon.done ? el("p", { className: "small" }, el("b", { textContent: "和放 0050 比：" }), soon.done) : null,
    el("p", { className: "small" }, el("b", { textContent: "以前的名單走到哪了：" }), soon.text), each];
}
function boardCard(b, soon) {
  const more = (title, lines, kind, ...kids) => (lines.length ? fold(title, ...kids, boardList(lines, kind)) : null);
  return el("div", { className: "card", id: "advice-board" }, el("h2", { textContent: `名單和對應的權證（${mdDate(b.as_of)} 收盤後算的）` }), b.late ? note(b.late) : null, ...soonPart(soon),
    el("div", { className: "grid2" },
      el("div", {}, el("h3", { textContent: `看好的 ${b.up.length} 檔：要買就從這裡買` }), boardList(b.up, "認購"),
        more(`另外 ${b.up_kept.length} 檔進過名單、還在前 20 名：手上有的先留著，不用再買`, b.up_kept, "認購")),
      el("div", {}, el("h3", { textContent: `不看好的 ${b.down.length} 檔：先不要買，手上有的先賣掉` }), boardList(b.down, "認售"),
        more(`另外 ${b.down_kept.length} 檔進過名單、還在最後 20 名：一樣先不要買`, b.down_kept, "認售"),
        more(`想買認售權證的參考：${b.puts.length} 檔`, b.puts, "認售", el("p", { className: "muted small", textContent: PUT_REF })))));
}
function legGrid(b) {
  const part = (title, lines, ...kids) => {
    const none = lines.filter((l) => !l.leg);
    return el("div", {}, el("h3", { textContent: title }), ...kids, lines.length > none.length ? legList(lines) : null,
      none.length ? el("p", { className: "muted small", textContent: `今天沒有合用的：${none.map((l) => `${l.id} ${l.name}`).join("、")}（原因在「操作建議」分頁，按那一檔的「細節」）。` }) : null);
  };
  return el("div", { className: "grid2 legs" }, part("看好的：買認購，股票漲才賺", b.up),
    el("div", {}, part("不看好的：買認售，股票跌才賺", b.down), b.puts.length ? part("買認售的參考", b.puts, el("p", { className: "muted small", textContent: PUT_REF })) : null));
}
// 另一種玩法：同一檔股票的認購和認售一起買；先說今天能不能買，再列買什麼、多少錢、會賺會賠的機會
function pairCard(b) {
  return el("div", { className: "card" }, el("p", {}, el("b", { textContent: b.pairs_head })),
    el("ul", { className: "todo-list" }, ...b.pairs.map((p) => el("li", {}, el("span", {},
      el("span", { className: "what" }, el("b", { textContent: `${p.id} ${p.name}` }), p.good ? "" : el("span", { className: "muted small", textContent: "　不建議" })), sub(p.buy), sub(p.odds))))),
    ...b.pairs_how.map((t) => el("p", { className: "muted small", textContent: t })));
}
// 收起來的整段（標題像一張卡片，點開才看裡面的卡片）
const foldBar = (title, ...kids) => el("details", { className: "fold-bar" }, el("summary", { textContent: title }), ...kids);

// ---------------------------------------------------------------- 今日重點

// 收起來的細節：標題先說裡面是什麼，點開才看（2026-12-26 起首頁先看重點；內容一個字都沒有少，只是先收著）
// 今日重點的表：手機上標題和第一欄可以換行，重要的欄才不會被切掉
const slim = (table) => { table.classList.add("slim"); return table; };
const fold = (title, ...kids) => el("details", { className: "fold" }, el("summary", { textContent: title }), ...kids);

function summaryCard(title, children, id = "") {
  const card = document.createElement("div");
  card.className = "card";
  if (id) card.id = id;
  const h = document.createElement("h2");
  h.textContent = title;
  card.append(h, ...children);
  return card;
}

// 大盤燈號的重點：往哪邊的機會比平常高（marketLight 和今日重點最上面用同一句）
function marketLead(l, c) {
  const s = LIGHT_SIDE[l];
  return s > 0 ? `往上的機會比平常${LIGHT_DEGREE[l]}` : s < 0 ? `往下的機會比平常${LIGHT_DEGREE[l]}`
    : `${c.base_up == null || c.base_down == null ? "漲跌的機會和平常差不多" : evenText(c.up, c.down, c.base_up, c.base_down)}，方向沒有把握`;
}
// 大盤燈號（2026-12-08 起只說未來的機會；docs/preregistration/future_lights.md）：之後 5 個交易日漲、跌超過 2% 的機會
// 和平常比（有歷史驗證），由 Rust 每晚算（market_next5.json），ml/turning_points.py 照抄。和大腦的大盤回答相同（brain.rs market_light_line）
function marketLight(t, n) {
  const l = t.light;
  if (!l) return "今天沒有燈號：之後 5 個交易日的機會沒有算出來（要等每日更新）。";
  const c = t.light_chances ?? n ?? {};
  const both = (p, b) => (p == null ? "—" : `${pct(p)}${b == null ? "" : `（平常 ${pct(b)}）`}`);
  const lead = marketLead(l, c);
  const when = t.light_as_of && t.light_as_of !== t.as_of ? `（${t.light_as_of} 收盤後的機會）` : "";
  return `${l}：之後 5 個交易日${lead}${when}——漲超過 2% 的機會 ${both(c.up, c.base_up)}、跌超過 2% ${both(c.down, c.base_down)}（有歷史驗證）。`
    + "紅色系是漲的機會比平常多出的比跌的多，綠色系相反，灰是差不多；深淺是差多少。"
    + "燈號說的是第 5 個交易日收盤和今天比的機會，不是說這 5 天每天都漲，也不是說燈號會一直是這個顏色（每晚重算）。"
    + "這是機會，不是買賣建議：照燈號加減碼的做法檢驗過，沒有比一直持有 0050 好。0050、00631L 的燈號跟著它，00632R 反過來。";
}
// 一句話＝方向機率（2026-12-08 使用者「方向機率都不能清楚」）：一個月內 ±8%、5 個交易日後 ±2%，每段漲、跌用同一個門檻
// 和平常比，再說兩段各往哪邊。燈號放在後面的列。和大腦的大盤回答相同（brain.rs direction_headline、tilt）
function tiltText(up, down, bu, bd) {
  const e = (up - bu) - (down - bd);
  return e >= 0.05 ? "漲的機會比平常多出得比較多" : e <= -0.05 ? "跌的機會比平常多出得比較多" : evenText(up, down, bu, bd);
}
// 兩邊多出的差不多時怎麼說：漲、跌一起變高是「會震很大，看不出往哪邊」，不能說成和平常差不多（和大腦的 even 相同）
function evenText(up, down, bu, bd) {
  const a = up - bu, b = down - bd;
  return a >= 0.05 && b >= 0.05 ? "漲、跌的機會都比平常高，兩邊差不多"
    : a <= -0.05 && b <= -0.05 ? "漲、跌的機會都比平常低，兩邊差不多" : "漲跌的機會和平常差不多";
}
// 兩邊的機會一起變高、變低時，先說是什麼意思（和大腦的 so 相同）
function soText(w) {
  return w.startsWith("漲、跌的機會都比平常高") ? `會震得比平常大，往哪邊走看不準（${w}）`
    : w.startsWith("漲、跌的機會都比平常低") ? `會比平常平靜，往哪邊走看不準（${w}）` : w;
}
function directionHeadline(t, n) {
  const parts = [], tilts = [];
  const ok = (k) => Boolean(t.warnings?.[k]?.["通過"]);
  let verified = true;  // 5 個交易日的一定有歷史驗證；一個月的要兩個預警都通過
  const d = t.today?.["轉空預警"], u = t.today?.["轉多預警"], bd = t.bases?.["轉空預警"], bu = t.bases?.["轉多預警"];
  if (d != null && u != null) {
    const usual = bu == null || bd == null ? "" : pct(bu) === pct(bd) ? `（平常都約 ${pct(bu)}）` : `（平常 ${pct(bu)}、${pct(bd)}）`;
    verified = ok("轉空預警（20 日內跌 ≥ 8%）") && ok("轉多預警（20 日內漲 ≥ 8%）");
    parts.push(`一個月內漲超過 8% 的機會 ${pct(u)}、跌超過 8% ${pct(d)}${usual}${verified ? "" : "（僅供參考：沒有通過歷史驗證）"}`);
    if (bu != null && bd != null) tilts.push(["一個月", tiltText(u, d, bu, bd)]);
  }
  if (n?.up != null && n?.down != null) {
    const usual = n.base_up == null || n.base_down == null ? "" : `（平常 ${pct(n.base_up)}、${pct(n.base_down)}）`;
    parts.push(`5 個交易日後漲超過 2% ${pct(n.up)}、跌超過 2% ${pct(n.down)}${usual}`);
    if (n.base_up != null && n.base_down != null) tilts.push(["5 個交易日", tiltText(n.up, n.down, n.base_up, n.base_down)]);
  }
  if (!parts.length) return "—";
  // 先說結論，再給數字
  const lead = !tilts.length ? "" : tilts.every(([, w]) => w === tilts[0][1]) ? `${soText(tilts[0][1])}。`
    : `${tilts.map(([k, w]) => `${k}${w}`).join("，")}（兩段不一樣）。`;
  return `方向機率${verified ? "（有歷史驗證）" : ""}：${lead}${parts.join("；")}。`;
}
// 兩週（10 個交易日）後跌超過 3%：和漲超過 3% 同一個門檻（使用者 2026-12-08「應該都以 3% 來比較」），但模型檢驗沒有通過
// （docs/preregistration/market_3way_10d.md），只寫平常的比例（market_next5.json 的 two_week）。和大腦的方向機率相同
const twoWeekDown3 = (n) => `算不準${n?.two_week?.down == null ? "" : `（平常 ${pct(n.two_week.down)}）`}`;
// 大盤 10、20 個交易日後會漲還是會跌：方向模型的機率比平常的比例更不準（data/feasibility.json：2010 年以來的誤差多 10%、22%），
// 2026-12-26 起不寫成機會；每晚照算，只記在實際紀錄裡對答案。AI 對話 2026-12-08 起就不列
const MARKET_WAY_WHY = "會漲還是會跌，試過的方法都沒有比只看平常的比例準（2010 年起），所以只寫平常的比例。";
const TWO_WEEK_DOWN3_WHY = "模型 2026-12-08 檢驗沒有通過（2023 年起沒有比只看平常的比例準），所以只寫平常的比例。";
// 之後 5 個交易日：漲超過 2%、盤整、跌超過 2% 的機會（有歷史驗證；docs/preregistration/market_3way_5d.md，
// Rust 每晚算的 market_next5.json）。和大腦的 next5_parts 相同：先四捨五入到整數，盤整 = 100 − 漲 − 跌。
// 沒有這份資料時退回平常的上漲比例（ml/turning_points.py 的 next5；測過 7 種方法都沒有比這個比例準）
function next5Line(t, n) {
  if (n?.up != null && n?.down != null) {
    const up = Math.round(n.up * 100), down = Math.round(n.down * 100), flat = Math.max(0, 100 - up - down);
    const base = (b) => (b == null ? "" : `（平常 ${pct(b)}）`);
    const notes = [];
    if (n.up_top != null && n.up > n.up_top) {
      notes.push("漲的機會比 2023 年起 95% 的日子都高，這麼高的數字很少見，驗證的依據比較少。");
      // 像 2008 年那樣的長空頭裡實際怎麼走（docs/preregistration/crisis_check_5d.md；使用者 2026-12-08 同意加上）。和大腦的 bear_line 相同
      const b = n.bear_2008;
      if (b?.days) {
        notes.push(`像 2008 年那樣的長空頭裡，模型說漲的機會 ${pct(n.up_top)} 以上的 ${b.days} 天，`
          + `實際漲超過 2% 只有 ${pct(b.up_days / b.days)}、跌超過 2% 有 ${pct(b.down_days / b.days)}（僅供參考）。`);
      }
    }
    if (n.down_top != null && n.down > n.down_top) notes.push("跌的機會比 2023 年起 95% 的日子都高，這麼高的數字很少見，驗證的依據比較少。");
    if (n.carried?.length) notes.push(`今天有 ${n.carried.length} 項資料還沒更新，用最近一天的值算。`);
    const when = n.as_of && n.as_of !== t.as_of ? `${n.as_of} 收盤後：` : "";
    const s = sizeOf(n);
    return `${when}大動的機會 ${bigPercent(n)}%${base(s.base)}（有歷史驗證）。${BIG_WHAT}`
      + `5 個交易日後漲超過 2% ${up}%${base(n.base_up)}、跌超過 2% ${down}%${base(n.base_down)}、在 ±2% 以內（盤整）${flat}%${base(n.base_flat)}（有歷史驗證）。`
      + "做多看漲的機會，做空看跌的機會，空手看盤整的機會。"
      + notes.join("") + "看得準的是「會不會大動」；往哪邊看不太準，只問 5 天後比今天高還是低，過去只比丟銅板好一點。";
  }
  const o = t.next5;
  if (o?.up_rate == null) return "—";
  return `平常約 ${Math.round(o.up_rate * 10)} 成會漲、${10 - Math.round(o.up_rate * 10)} 成會跌：${String(o.since ?? "").slice(0, 4)} 年起，5 個交易日後比當天高的比例 ${pct(o.up_rate)}、比當天低 ${pctRest(o.up_rate)}（有歷史驗證）。`
    + "2026-12-07 測過 7 種方法（線圖比對、個股燈號的多數和深淺、下跌趨勢的股票多時會不會反彈等），都沒有比這個比例準，"
    + "所以這次會漲還是會跌，看不出和平常有什麼不同。";
}
// 大漲、大跌預警：兩週後漲、跌超過 5%，同一種算法的兩個模型（都有歷史驗證）
const BIG_MOVES = [["big_up5", "漲"], ["big_down", "跌"]];
// 做多／做空（接下來）：有歷史驗證的大跌、大漲機會。2026-12-07 使用者要求，取代「照燈號操作」的過去成績。
// 一個月後漲或跌的方向模型（paper_trading.json 的 direction.market）沒有通過驗證，2026-12-08 起不列：
// 使用者擔心大家照著「做多 8 成」進場而虧損；5 天的漲、盤整、跌機會在上一列。dir 是 paper_trading.json 的 direction
function longShort(t, dir, n) {
  const ok = (k) => Boolean(t.warnings?.[k]?.["通過"]);
  const sure = [], ref = [];
  const dn = t.today?.["轉空預警"], up = t.today?.["轉多預警"];
  if (dn != null && up != null) {
    (ok("轉空預警（20 日內跌 ≥ 8%）") && ok("轉多預警（20 日內漲 ≥ 8%）") ? sure : ref)
      .push(`一個月內漲超過 8% 的機會 ${pct(up)}、跌超過 8% ${pct(dn)}`);
  }
  // 兩週：漲、跌都用 3%（使用者 2026-12-08）；跌超過 3% 算不準，跌超過 5% 是另一個有歷史驗證的模型，叫大跌預警
  // 漲超過 5% 叫大漲預警（使用者 2026-12-24「有大跌預警，就要有大漲預警」）
  const bu = dir?.big_up;
  const big = BIG_MOVES.map(([key, word]) => [dir?.[key], word]).filter(([b]) => b?.p != null)
    .map(([b, word]) => `${word}超過 5%（大${word}預警）${pct(b.p)}${b.base == null ? "" : `，平常 ${pct(b.base)}`}${b.calib_max != null && b.p > b.calib_max ? "（比驗證過的都高）" : ""}`);
  if (big.length) sure.push(`兩週後${big.join("；兩週後")}`);
  if (bu?.p != null) sure.push(`兩週後漲超過 3% ${pct(bu.p)}`);
  const miss = bu?.p != null ? `兩週後跌超過 3%：${twoWeekDown3(n)}，模型沒有通過檢驗。` : "";
  return (sure.length ? `有歷史驗證：${sure.join("；")}。` : "") + miss + (ref.length ? `僅供參考：${ref.join("；")}。` : "") || "—";
}
// 各燈號的股數：一列七種燈號（沒有股票的燈號也列，看得出哪幾種沒有），再加紅色系、綠色系各幾檔、占幾成
// （使用者 2026-12-09 把「綠色系 0%」看成「做空的機會 0%」：寫成「0 檔（0%）」、欄名寫「占全部股票」，說明另外寫今天每檔的機會範圍）
function countsTable(c) {
  const total = Object.values(c ?? {}).reduce((s, x) => s + x, 0) || 1;
  const side = (k) => LIGHTS.filter((l) => LIGHT_SIDE[l] === k).reduce((s, l) => s + (c?.[l] ?? 0), 0);
  const share = (k) => `${side(k)} 檔，占全部的 ${pct(side(k) / total)}`;
  // 兩個合計寫成一句：放在表格裡，手機上會被切掉
  return el("div", {}, simpleTable(LIGHTS.map((l) => [l, "num"]), [LIGHTS.map((l) => [String(c?.[l] ?? 0), "num"])]),
    el("p", { className: "small", textContent: `紅色系（一個月後上漲的機會比平常高）${share(1)}；綠色系（下跌的機會比平常高）${share(-1)}。` }));
}
// 上面各燈號股數的說明。照核心 AI 排名的日子（2026-12-22 起）：燈號是和同一天其他股票比出來的，每天各色的檔數差不多。
// 照線圖比對的日子：51.5% 是校正曲線的最低點（data/chart_up_down_check.json 的「校正後範圍」，固定的）；燈號的 e = 2 ×（機會 − 平常），≤ −0.05 才是綠色系
function countsNote(stl) {
  const base = stl?.light_base;
  const ups = (stl?.stocks ?? []).map(upChance).filter((u) => u != null);
  const lo = ups.length ? Math.min(...ups) : null, hi = ups.length ? Math.max(...ups) : null;
  const green = Object.entries(stl?.counts ?? {}).filter(([l]) => LIGHT_SIDE[l] < 0).reduce((s, [, v]) => s + v, 0);
  const turn = "半紅半綠加箭頭的是轉折燈：一週內確認轉向的機會 50% 以上（有歷史驗證），多半是已經漲、跌了一段，不是說接下來會繼續漲、跌。"
    + "每檔的燈號和現在的位置在「個股燈號」分頁。";
  const shares = "上面的數字是每種燈號有幾檔股票；紅色系、綠色系後面的百分比是占全部股票的幾成，不是機會。";
  const range = lo == null ? "" : `今天 ${ups.length} 檔一個月後上漲的機會在 ${pct(lo)}–${pct(hi)} 之間${base == null ? "" : `（平常 ${pct(base)}）`}，`
    + `也就是下跌的機會在 ${pctRest(hi)}–${pctRest(lo)} 之間${base == null ? "" : `（平常 ${pctRest(base)}）`}。`;
  if (lightByRank(stl)) {
    const t = stl.light_ai?.tested;
    const more = (v) => `${v >= 0 ? "多" : "少"} ${(Math.abs(v) * 100).toFixed(1)} 個百分點`;
    return `個股燈號和看好、不看好的名單是同一把尺（2026-12-22 起）：核心 AI 把 ${stl.light_ai?.n ?? "—"} 檔和同一天其他股票比，排前面的亮紅色系、中間的灰、後面的亮綠色系，`
      + "所以每天各種燈號的檔數都差不多；大盤會漲還是會跌要看大盤燈號。"
      + `顏色照「一個月（20 個交易日）後比現在高」的機會和平常（${pct(base)}）比：高的是紅色系，低的（也就是比現在低的機會比平常 ${pctRest(base)} 高）是綠色系，深淺是差多少。`
      + (t ? `檢驗 ${t.from}–${t.to} 年（有歷史驗證）：亮紅色系的，一個月後上漲的比例比同一天全部股票${more(t.red)}，亮綠色系的${more(t.green)}`
        + `（${t.recent} 年以後是${more(t.red_recent)}、${more(t.green_recent)}）；下跌的比例剛好反過來。`
        + "紅燈是比其他股票強，還是有四成左右會跌，不是一定會漲；綠燈是比其他股票弱，還是有四成多會漲，不是一定會跌。" : "")
      + range + shares + turn + "這是機會，不是買賣建議。";
  }
  const red = Object.entries(stl?.counts ?? {}).filter(([l]) => LIGHT_SIDE[l] > 0).reduce((s, [, v]) => s + v, 0);
  return (red || base == null ? "" : `沒有紅燈，不代表全部看空：灰燈的 ${stl.counts["灰"] ?? 0} 檔是「和平常差不多」。`)
    + (green || base == null ? "" : `沒有綠燈，不代表全部看多：灰燈的 ${stl.counts["灰"] ?? 0} 檔是「和平常差不多」。這次照線圖比對（核心 AI 的排名沒有接上），`
      + `算出來的上漲機會最低只會到 51.5%（平常 ${pct(base, 1)}），還不到亮綠燈的 ${pct(base - 0.025, 1)}；這是算法的限制。`)
    + shares + `燈號是「一個月（20 個交易日）後比現在高」的機會和平常${base == null ? "" : `（${pct(base)}）`}比（有歷史驗證）：`
    + "紅色系是上漲的機會比平常高、綠色系是下跌的機會比平常高、灰差不多，深淺是差多少；這是機會，不是買賣建議。" + range + turn;
}

// 大盤燈號卡（今日重點最上面）。2026-12-09 起（使用者要求「未來資訊裡面不要包含過去資訊」）只放接下來的機會和現在的狀態：
// 拿掉「7 種趨勢判斷方法」「所有個股加權（趨勢）」和「過去的成績」（12-07 以前照趨勢的燈號的成績）；
// 正常的漲跌幅度改用風險模型的預估（有歷史驗證），不再照最近三個月算
function turningCard(t, risk, dir, n5) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  // 標題寫出看多久以後（使用者 2026-12-09 問「深紅是指未來一週是深紅嗎」）：燈號是那天收盤後算的「之後 5 個交易日」的機會，每晚重算
  h.append(document.createTextNode(`大盤燈號（${t.light_as_of ?? t.as_of} 收盤後算，看之後 5 個交易日） `), lightEl({ light: t.light }));
  h.lastChild.title = marketLight(t, n5);
  const chance = (k) => `${pct(t.today[k])}（平常 ${pct(t.bases[k])}）`;
  const high = (k) => t.today[k] >= 2 * t.bases[k];

  // 接下來一個月正常的漲跌幅度：和「今日風險」分頁同一個數字（風險模型，照選擇權的價格修正；有歷史驗證）
  const level = t.swing?.["最新"];
  const mv = risk?.market?.pred_vol;
  const normal = mv == null ? null : `一個月上下約 ${monthly(mv)}`
    + (level ? `（約 ${money(level * mv * Math.sqrt(20 / 252))} 點）` : "")
    + `（風險模型${risk.model_vol != null ? "照選擇權的價格修正" : ""}，有歷史驗證，和「今日風險」分頁相同）。在這個範圍內的漲跌都算正常，不代表轉向；這是幅度，不是方向。`
    + (risk.market_seen ? `過去有多常對：${risk.market_seen}。` : "");
  // 現在的位置
  const sw = t.swing ?? {};
  const lp = t.light_position;
  const prev = sw["上一個 20% 轉折"], ext = sw["之後極值"], rev = sw["反向極值"];
  const where = prev && ext ? swingSentence({
    fromHigh: prev["型別"] === "高點", pivotDate: prev["日期"], pivotPrice: prev["指數"],
    extDate: ext["日期"], extPrice: ext["指數"], latest: sw["最新"], confirm: sw["確認反轉的價位（20%）"],
    retDate: rev?.["日期"], retPrice: rev?.["指數"], retDays: rev?.["之後交易日數"],
  }, t.as_of) : "—";
  // 漲太多或跌太多
  const z = t.z20;
  const stretched = Math.abs(z) < 1 ? "沒有，和最近的平均價格相比還在正常範圍"
    : Math.abs(z) < 2 ? (z > 0 ? "漲得有點多" : "跌得有點多") : (z > 0 ? "漲太多了，追高要小心" : "跌太多了，殺低要小心");
  // 短線
  const shortTerm = `10 天內回檔 3% 以上的機會 ${chance("回檔壓力")}；反彈 3% 以上的機會 ${chance("反彈壓力")}`
    + (high("回檔壓力") && high("反彈壓力") ? "。兩個都高，代表短線容易上下震盪" : "") + "（僅供參考）。";
  const flags = Object.entries(t.flags ?? {}).filter(([, v]) => v).map(([k]) => k);
  const pairs = [
    ["一句話", directionHeadline(t, n5)],
    ["之後 5 個交易日", next5Line(t, n5)],
    ["做多／做空（接下來）", longShort(t, dir, n5)],
    ...(normal ? [["接下來一個月正常的漲跌幅度", normal]] : []),
    ...(risk?.market_options ? [["選擇權現在的價格", `${risk.market_options}。`]] : []),
    ["現在的位置", where + (sw["一個月內確認反轉的機率"] != null && prev
      ? `一個月內確認${prev["型別"] === "高點" ? "轉成上漲" : "轉成下跌"}的機會約 ${pct(sw["一個月內確認反轉的機率"])}`
        + (String(sw["機率的驗證"] ?? "").startsWith("有歷史驗證") ? "（有歷史驗證）。" : "（僅供參考：這個算法用在大盤，過去沒有通過驗證）。")
      : "")],
    ["燈號", marketLight(t, n5)],
    ["漲太多或跌太多了嗎", stretched],
    ...(flags.length ? [["今天的價量型態", flags.join("、")]] : []),
    ["短線（10 天內）", shortTerm],
    ["在這一波的位置", `接近高點的機會 ${chance("會議高檔")}；接近低點的機會 ${chance("會議低檔")}（僅供參考：用來抓轉折時機，過去沒有及格）。`],
  ];
  // 先說結論（一句話、之後 5 個交易日），再放過去和未來 30 天的圖
  const months = marketMonths(n5);
  card.id = "summary-market";
  card.append(h, ...(months ? [dl(pairs.slice(0, 1)), months,
    fold("更多：5 個交易日後漲、跌、盤整各多少機會，做多／做空，現在的位置，燈號怎麼看", dl(pairs.slice(1)))] : [dl(pairs)]));
  return card;
}

// 今日重點最上面（2026-12-26 起）：一眼看完的幾件事，漲、跌（會、不會）兩邊都寫。數字和下面的卡片同一份，要細看再按按鈕
function todayTop(t, n, risk, stl, w) {
  const go = (id, text) => el("button", { type: "button", textContent: text, onclick: () => jumpTo(document.getElementById(id)) });
  const box = [], tiles = [];
  const two = (a, x, b, y) => [el("small", { textContent: a }), `${x} `, el("small", { textContent: b }), y];
  const tile = (label, value, hint) => tiles.push(el("div", {}, el("span", { className: "label", textContent: label }), el("span", { className: "value" }, ...value), el("span", { className: "hint", textContent: hint })));
  const said = n?.up != null && n?.down != null;
  if (t?.light && said) {
    const c = t.light_chances ?? n, size = sizeOf(n);
    const span = n.ahead_dates?.length >= 5 ? `（${mdDate(n.ahead_dates[0])}–${mdDate(n.ahead_dates[4])}）` : "";
    const move = size.says > 0 ? "比平常容易大動" : size.says < 0 ? "比平常平靜" : "會不會大動和平常差不多";
    const side = LIGHT_SIDE[t.light] ? marketLead(t.light, c) : "往漲、往跌看不出哪一邊";
    box.push(el("p", { className: "today-line" }, `大盤之後 5 個交易日${span}：${move}，${side}。`));
    tile("大盤燈號", [lightEl({ light: t.light })], marketLead(t.light, c));
    const big = bigPercent(n);
    tile("5 天內大動", two("會 ", `${big}%`, "不會 ", `${100 - big}%`), size.base == null ? "" : `平常 ${pct(size.base)}、${pctRest(size.base)}`);
    tile("5 天後漲、跌超過 2%", two("漲 ", pct(n.up), "跌 ", pct(n.down)), n.base_up == null ? "" : `平常 ${pct(n.base_up)}、${pct(n.base_down)}`);
  }
  const [up, down] = [t?.today?.["轉多預警"], t?.today?.["轉空預警"]];
  if (up != null && down != null) {
    tile("一個月內漲、跌超過 8%", two("漲 ", pct(up), "跌 ", pct(down)), t.bases ? `平常 ${pct(t.bases["轉多預警"])}、${pct(t.bases["轉空預警"])}` : "");
  }
  const vol = risk?.market?.pred_vol, level = t?.swing?.["最新"];
  if (vol != null) tile("接下來一個月大約上下", [monthly(vol)], `${level ? `約 ${money(level * vol * Math.sqrt(20 / 252))} 點，` : ""}漲、跌都算`);
  if (tiles.length) box.push(el("div", { className: "metrics today" }, ...tiles));

  const facts = [];
  const list = byAi(w?.directional) ? w.directional : null;
  for (const [name, side] of list ? [["看好的前 5 檔", "看多"], ["不看好的前 5 檔", "看空"]] : []) {
    const xs = list.top.filter((c) => c.side === side).slice(0, 5);
    if (!xs.length) continue;
    // 兩邊的機會：名單上寫的是那一邊的，另一邊用 100% 減
    const of = (up) => xs.map((c) => Math.round(((side === "看多") === up ? c.chance : 1 - c.chance) * 100)).filter((v) => !Number.isNaN(v));
    const span = (v) => (Math.min(...v) === Math.max(...v) ? `${v[0]}%` : `${Math.min(...v)}–${Math.max(...v)}%`);
    const chance = xs.every((c) => c.chance != null) ? `（一個月後上漲的機會 ${span(of(true))}、下跌 ${span(of(false))}）` : "";
    facts.push([name, `${xs.map((c) => `${c.stock_id} ${c.stock_name}`).join("、")}${chance}`]);
  }
  const near = nearTurn(stl?.stocks);
  if (near.length) facts.push(["一週內可能轉向", `${dirCount(near.map((v) => v.x.position))}（機會 ${pct(TURN_P)} 以上的；這和看好、不看好是兩件事）`]);
  const blocks = marketBlocks(n), sum = blocksTally(blocks);
  if (sum) facts.push([`過去 ${n.history.length} 天說得準嗎`, `每 5 天一段：${sum}。`]);
  if (facts.length) box.push(el("div", { className: "advice" }, dl(facts)));
  if (box.length) {
    box.push(el("p", { className: "today-go" }, ...[t?.as_of && ["summary-market", "大盤細節、過去 60 天比對"], list && ["summary-lists", "看好、不看好名單"], near.length && ["summary-turn", "可能轉向的股票"]]
      .filter(Boolean).map(([id, text]) => go(id, text))));
  }
  return box;
}

async function loadSummary() {
  const [a, w, tp, stl, rv, n5, risk, board] = await Promise.all([load("advice"), load("warrants").catch(() => ({})), load("turning").catch(() => ({})),
    load("stock_turning").catch(() => ({})), load("live_review").catch(() => ({})), load("next5").catch(() => ({})), load("risk").catch(() => null),
    load("plan").catch(() => null)]);
  const key = changed("summary", [a, w, tp, stl, rv, n5, risk, board]);
  if (!key) return;
  $("summary-asof").textContent = a.as_of ? `資料到 ${a.as_of}${w.as_of ? `；權證價格 ${w.as_of}` : ""}` : "";
  $("summary-top").replaceChildren(...todayTop(tp, n5, risk, stl, w));
  const cards = [];
  const lights = lightMap(stl);
  // 手上的哪檔賣、哪檔留在最上面的單子；這裡是每檔的燈號和機會，要看再打開
  const mine = myHoldingsCard(stl);
  if (mine) cards.push(foldBar("我的持股：每一檔的燈號、漲跌和轉折的機會", mine));
  if (tp?.as_of) cards.push(turningCard(tp, risk, a?.direction, n5));
  if (stl?.counts) {
    const c = stl.counts;
    const total = Object.values(c).reduce((s, x) => s + x, 0);
    cards.push(summaryCard(`個股燈號（${stl.as_of}，${total} 檔）`, [countsTable(c),
      fold("燈號怎麼算、以前多準、今天的機會範圍", el("p", { className: "muted small", textContent: countsNote(stl) }))]));
    const near = nearTurn(stl.stocks);
    if (near.length) {
      cards.push(summaryCard(`一週內可能確認轉向的股票（機會 ${pct(TURN_P)} 以上：可能${dirCount(near.map((v) => v.x.position))}）`, [
        slim(simpleTable([["股票"], ["接下來一週：轉向的機會", "num"], ["核心 AI 名次", "num"], ["現在：價格", "num"], ["現在：要到多少才確認"], ["現在：還差", "num"]],
          near.slice(0, 5).map(({ x, gap }) => [[el("span", { textContent: `${x.stock_id} ${x.name}` }, el("span", { className: "since", textContent: comingDir(x.position) }))],
            [probCell(x.prob.turn5, x.prob.turn5_label), "num"], [rankCell(x, w), "num"], [priceFmt(x.position.latest), "num"], [nearTarget(x.position)], [pct(gap, 1), "num"]]))),
        el("p", { className: "muted small", textContent: `${near.length > 5 ? `只列機會最高的 5 檔，` : ""}完整清單和一個月的機會在「個股燈號」分頁。${RANK_NOTE}` }),
        fold("轉折的機會怎麼算、以前多準", el("p", { className: "muted small", textContent: nearNote(stl) })),
      ], "summary-turn"));
    }
  }
  const d = a.direction;
  if (d) {
    // 漲、跌各一列（使用者 2026-12-24）：會跌 = 100% − 會漲；模型沒有通過檢驗，只寫平常的比例（和下面的兩週後跌超過 3% 相同）
    const rows = Object.entries(d.market).flatMap(([days, m]) => [["會漲", pct], ["會跌", pctRest]].map(([word, f]) => [[`${days} 個交易日後${word}`],
      ["算不準", "num"], [f(m.base), "num"], ["沒有通過檢驗", "num"]]));
    if (d.big_up) {
      rows.push([["兩週後漲超過 3%"], [pct(d.big_up.p), "num"], [pct(d.big_up.base), "num"], [pct(d.big_up.feasibility), "num"]]);
      rows.push([["兩週後跌超過 3%"], ["算不準", "num"], [pct(n5?.two_week?.down), "num"], ["沒有通過檢驗", "num"]]);
    }
    for (const [key, word] of BIG_MOVES) {
      const b = d[key];
      if (!b) continue;
      const out = b.calib_max != null && b.p > b.calib_max ? "（比驗證過的都高）" : "";
      rows.push([[`大${word}預警（兩週後${word}超過 5%）`], [`${pct(b.p)}${out}`, "num"], [pct(b.base), "num"],
        [`${pct(b.feasibility_alt)}–${pct(b.feasibility)}`, "num"]]);
    }
    cards.push(summaryCard("大盤", [slim(simpleTable([["預測"], ["機會", "num"], ["平常", "num"], ["可靠度（可行機率）", "num"]], rows))]));
    if (byAi(w.directional)) {
      // 看好、不看好：核心 AI 的名單（和操作建議、權證同一份）。2026-12-21 以前這張卡片是方向模型挑的（會不會跑贏加權指數），
      // 那份只留在操作建議下面，標明是另一個模型：同一個詞不要有兩份不同的名單
      const five = (side) => w.directional.top.filter((c) => c.side === side).slice(0, 5);
      const list = (side) => simpleTable([["名次", "num"], ["股票"], ["燈號"], [MONTH_TH, "num"]],
        five(side).map((c) => [[String(c.rank ?? "—"), "num"], [nameCell(`${c.stock_id} ${c.stock_name}`, c)],
          [lightText(lights.get(c.stock_id), null, false)], [dirChance(lights, c), "num"]]));
      const grid = document.createElement("div");
      grid.className = "grid2";
      for (const [t, side] of [["最看好的 5 檔", "看多"], ["最不看好的 5 檔", "看空"]]) {
        const box = document.createElement("div");
        box.append(Object.assign(document.createElement("h3"), { textContent: t }), list(side));
        grid.append(box);
      }
      // 名單和上一次比：新進、離開、續看各幾檔（第一份名單沒有得比）；看好的直接說要怎麼做（使用者 2026-12-26「讓人可以更直接的進行操作」）
      const moves = w.directional.list_before ? [true, false].map((up) => {
        const fresh = w.directional.top.filter((c) => c.side === sideOf(up) && c.new).map((c) => `${c.stock_id} ${c.stock_name}`).join("、") || "沒有";
        const kept = keptOf(w.directional, up).map((c) => `${c.stock_id} ${c.stock_name}`).join("、") || "沒有";
        const gone = goneNames(w.directional, up) || "沒有", edge = `${up ? "前" : "最後"} ${w.directional.keep} 名`;
        return up ? `看好的：今天新進 ${fresh}。以前照名單買的，還在${edge}的先留著：${kept}；掉出去的賣掉：${gone}。`
          : `不看好的：今天新進 ${fresh}；還在${edge}的 ${kept}；離開的 ${gone}。`;
      }) : [];
      const why = ["看多", "看空"].flatMap((side) => five(side).map((c) => [c, rankWhy(lights.get(c.stock_id), side === "看多" ? "up" : "down")])).filter(([, t]) => t);
      cards.push(summaryCard(`看好、不看好的股票（核心 AI 挑的；${w.directional.rank_as_of} 收盤的資料，共排 ${w.directional.rank_n} 檔）`, [grid,
        ...moves.map((t) => Object.assign(document.createElement("p"), { className: "small", textContent: t })),
        el("p", { className: "muted small", textContent: arrowNote([...five("看多"), ...five("看空")].map((c) => c.stock_id), lights)
          + "各 10 檔和對應的權證在「操作建議」分頁。" }),
        ...(why.length ? [fold("為什麼排在這裡", ...why.map(([c, t]) => el("p", { className: "muted small" }, el("b", { textContent: `${c.stock_id} ${c.stock_name}　` }), `${t}。`)),
          el("p", { className: "muted small", textContent: WHY_NOTE }))] : []),
        fold("以前多準、怎麼挑的", el("p", { className: "muted small", textContent: aiTested(w.directional, true) + aiTested(w.directional, false) + aiVsLight(lights) }))], "summary-lists"));
    } else if (d.model_long?.length) {
      const tx = d.stock_relative_name?.includes("加權指數");
      const list = (xs, down) => simpleTable([["代號"], ["名稱"], [`跑贏／跑輸${tx ? "加權指數" : "大盤"}的機會`, "num"], [MONTH_TH, "num"]],
        xs.slice(0, 5).map((x) => [[x.stock_id], [x.name], [bothSides(x.p, down), "num"], [upDownCell(lights, x.stock_id), "num"]]));
      const grid = document.createElement("div");
      grid.className = "grid2";
      const col = (t, el) => { const box = document.createElement("div"); box.append(Object.assign(document.createElement("h3"), { textContent: t }), el); return box; };
      grid.append(col("最看好的 5 檔", list(d.model_long, false)), col("最不看好的 5 檔", list(d.model_short, true)));
      cards.push(summaryCard(`個股方向（到下次換股；平常一檔股票跑贏／跑輸${tx ? "加權指數" : "大盤"}的機會約 ${bothSides(d.stock_base_beat)}）`, [grid,
        Object.assign(document.createElement("p"), {
          className: "muted small",
          textContent: BEAT_NOTE
            + "上漲／下跌的機會和個股燈號分頁同一個數字（接下來一個月，有歷史驗證）。",
        })]));
    }
  }
  const strat = (a.strategies ?? []).filter((s) => !isLow(s)).slice(0, 3);
  if (strat.length) {
    cards.push(foldBar("其他挑股票的方法（只做紙上交易）", summaryCard("可行機率最高的策略", [simpleTable([["策略"], ["可行機率", "num"], ["這次到現在", "num"], ["換股日"], ["做多／做空檔數", "num"]],
      strat.map((s) => [[s.strategy], [pct(feasibilityOf(s)), "num"], [s.open_pnl ? signedPct(s.open_pnl.net) : "還沒進場", "num"], [s.exit_date],
        [`${s.long.length}／${s.short.length}`, "num"]]))])));
  }
  const dir = w.directional?.top ?? [];
  if (board?.up?.length || board?.down?.length) {
    // 買哪一檔、多少錢都在最上面的單子；這裡只說買不買得到（使用者 2026-12-26「讓人可以更直接的進行操作」）
    const got = [[board.up, "看好", "認購"], [board.down, "不看好", "認售"]].filter(([xs]) => xs.length).map(([xs, name, kind]) => {
      const n = xs.filter((l) => l.leg).length;
      return n ? `${name}的 ${xs.length} 檔裡，${n} 檔有合用的${kind}權證` : `${name}的 ${xs.length} 檔今天都沒有合用的${kind}權證`;
    }).join("；");
    cards.push(summaryCard("權證", [el("p", { className: "small", textContent: `${got}。要買的話，最上面的單子按「權證：漲才賺」或「權證：跌才賺」，會寫買哪一檔、幾張、什麼時候賣。` }),
      fold("名單上每一檔合用的權證", legGrid(board))]));
  } else if (dir.length || w.top?.length) {
    // 方向型各前 10 名（使用者 2026-12-04 要求，和操作建議的做多、做空名單相同；2026-12-22 起由核心 AI 挑）；跨式前 3 名
    // 跨式（不押方向）可行機率不到 50%（不建議）的不列；方向型 2026-12-07 起不看權證貴不貴（使用者要求「只要方向對就是好的」）
    const nDir = w.directional?.rule ? 10 : 3;
    const ok = (c) => !lowF(c);
    const dirRows = (side, label) => dir.filter((c) => c.side === side).slice(0, nDir).map((c) => [[`方向型・${label}`],
      [`${c.stock_id} ${c.stock_name}`], [lightText(lights.get(c.stock_id), byAi(w.directional) ? null : c.side, !byAi(w.directional))],
      [dirChance(lights, c), "num"], [c.leg ? `${c.leg.code} ${c.leg.name}` : noLegCell(c)],
      [c.feasibility == null ? "—" : pct(c.feasibility), "num"], [c.mean == null ? "—" : signedPct(c.mean), "num"]]);
    const rows = [
      ...dirRows("看多", "看好"),
      ...dirRows("看空", "不看好"),
      ...(w.top ?? []).filter(ok).slice(0, 3).map((c) => [["跨式"], [`${c.stock_id} ${c.stock_name}`], [lightText(lights.get(c.stock_id))], ["—", "num"],
        [c.legs.map((x) => x.code).join("＋")], [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]),
    ];
    const has = (label) => rows.some((r) => r[0][0] === label);
    const noDir = [["方向型・看好", "方向型看好"], ["方向型・不看好", "方向型不看好"]].filter(([l]) => !has(l)).map(([, t]) => t);
    const gone = (noDir.length ? `今天${noDir.join("、")}沒有符合條件的權證。` : "")
      + (has("跨式") ? "" : "今天跨式沒有可行機率 50% 以上的（跨式不押方向，只看貴不貴，不建議的不列）。")
      + (putRefs(w.directional)?.length ? `名次也在後面、買得到認售權證的 ${putRefs(w.directional).length} 檔，另外列在「操作建議」的做空名單下面當參考。` : "");
    // 先說兩邊各有幾檔買得到，表格收起來（和「操作建議」的做多、做空名單同一份）
    const got = [["看多", "看好", "認購"], ["看空", "不看好", "認售"]].map(([side, name, kind]) => [dir.filter((c) => c.side === side), name, kind])
      .filter(([xs]) => xs.length).map(([xs, name, kind]) => `${name}的 ${xs.length} 檔裡，${xs.filter((c) => c.leg).length} 檔有合用的${kind}權證`).join("；");
    cards.push(summaryCard(`權證（放 ${w.horizon ?? 15} 個交易日）`, [
      el("p", { className: "small", textContent: `${got ? `${got}。` : ""}${gone}` }),
      ...(rows.length ? [fold("每一檔對應的權證", simpleTable([["類型"], ["股票"], ["燈號"], [`${MONTH_TH}（有歷史驗證）`, "num"], ["權證"],
        ["可行機率", "num"], ["平均報酬", "num"]], rows),
      el("p", { className: "muted small", textContent: `跨式不列不建議的；方向型只看方向，權證貴不貴不影響。${lightAgree(dir, lights, w.directional)}` }))]
        : [el("p", { className: "muted", textContent: "今天沒有符合條件的權證。" })])]));
  }
  if (rv?.items?.length) {
    const counts = {};
    for (const i of rv.items) counts[i.status] = (counts[i.status] ?? 0) + 1;
    const next = (rv.milestones ?? []).find((m) => !m.done);
    const flagged = rv.items.filter((i) => REVIEW_BAD.has(i.status) || i.overdue).map((i) => i.name);
    cards.push(summaryCard("實際結果檢討", [Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `${rv.since} 起累積：${Object.entries(counts).map(([k, v]) => `${k} ${v} 項`).join("、")}`
        + (next ? `；下次正式檢討 ${next.date}（${next.name}）` : "") + (flagged.length ? `；需注意：${flagged.join("、")}` : "")
        + calNote(a?.ledger?.calibration) + "。詳細在「操作建議」分頁。",
    })]));
  }
  if (!mine && stl?.stocks) {
    cards.push(Object.assign(document.createElement("p"), {
      className: "muted small", textContent: "在「我的持股」分頁輸入股票後，這一頁最上面會顯示每檔的燈號和現在的位置。",
    }));
  }
  $("summary-list").replaceChildren(...cards);
  drawn.set("summary", key);
}

// ---------------------------------------------------------------- 線圖比對與模擬走勢（docs/preregistration/chart_compare.md）
// 這檔股票最近 60 個交易日的線圖、過去最像的 8 張線圖，以及用最像的 200 張線圖之後的走勢，模擬接下來 30 個交易日：
// 灰色色帶：一般股票是風險模型的範圍（以現在價格為中心、上下對稱，有歷史驗證；2026-12-03 起，使用者選擇），
// 自選清單的 ETF 沒有風險模型，是 200 種走法的範圍（僅供參考）。四種走勢（前 15、後 15 個交易日各自漲或跌）各畫一條線，紅色那段是漲、綠色那段是跌
// （台股習慣：上漲紅色、下跌綠色，實線、虛線都一樣；使用者 2026-12-03 要求，顏色在 style.css 的 --rise、--fall）

const SVG_NS = "http://www.w3.org/2000/svg";
const CHART_KEY = "fincial.chart";
const CHART_SORT_KEY = "fincial.chart.sort";
// 比較圖股票清單的排序（使用者要求）；上漲／下跌機會和其他分頁相同（接下來一個月）。
// 2026-12-03 到 12-08 另有「依 15／30 天上漲／下跌幅度（虛線）」：照過去的例子排，檢驗過猜不出方向；
// 12-09 起拿掉（使用者要求未來的資訊不放過去的資訊），換成 30 個交易日後上漲／下跌的機會（有歷史驗證）
const CHART_SORTS = {
  code: "依股票代號", up: "依一個月後上漲的機會（高到低）", down: "依一個月後下跌的機會（高到低）",
  up30: "依 30 天後上漲的機會（高到低）", down30: "依 30 天後下跌的機會（高到低）",
};
// 漲跌幅：小數一位，帶正負號（例如 +3.3%、−0.4%）
const chg1 = (v) => (v == null ? "—" : `${v >= 0 ? "+" : "−"}${(Math.abs(v) * 100).toFixed(1)}%`);
const SCEN_PLAIN = {
  一路漲: "前 15 個交易日漲，後 15 個交易日也漲",
  先漲後跌: "前 15 個交易日漲，後 15 個交易日跌",
  先跌後漲: "前 15 個交易日跌，後 15 個交易日漲",
  一路跌: "前 15 個交易日跌，後 15 個交易日也跌",
};

function svgEl(tag, attrs, text) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs ?? {})) el.setAttribute(k, String(v));
  if (text != null) el.textContent = text;
  return el;
}

// 刻度：涵蓋 [lo, hi]、大約 n 格的整齊數字
function niceTicks(lo, hi, n = 4) {
  const raw = (hi - lo) / n;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) out.push(v);
  return out;
}

// ---------------------------------------------------------------- 虛線走勢（未來的方向；使用者 2026-12-14 要求「股市預測改為使用虛線來表示個股未來的方向走勢」）
// 2026-12-15 起（使用者「改直接拿最像的 200 張之後 30 天的走勢」「虛線也要照最像的走勢畫」）：每檔兩條虛線從今天的價格出發，
// 照最像的 200 張線圖之後 30 個交易日的走勢畫（chart_compare.json 的 dash，每晚的個股轉折算）：
// - 每一天，紅色上漲虛線上面有四分之一的例子、綠色下跌虛線下面有四分之一，中間是一半（每天的 75%、25%）。
//   2021 年起檢驗（docs/preregistration/stock_path_daily.md 的「不重新比對」）：實際 48.8% 落在中間，但沒有比灰色範圍準，位置只當參考。
// - 線的粗細和旁邊的數字是一個月後上漲、下跌的機會（方向機率，有歷史驗證）：機會越高線越粗。
// - 頁面不畫那 200 張過去的線圖本身（12-09 起的要求照舊），只畫它們之後走勢的範圍。
// 12-14 的虛線是直線：畫到第 20 天，終點是風險模型範圍的 75%、25%。
const DASH_DAY = 30;
const DASH_CHECK = "2021 年起檢驗，實際有 48.8% 落在兩條虛線中間（應該是一半），但沒有比灰色範圍準";
// 一般股票的灰色範圍 2026-12-15 起用 AI 核心的波動（風險模型加上神經網路的修正；docs/preregistration/stock_vol_ai_core.md 通過，使用者選擇上線）。
// 深色第 20 天是事先設定的條件；淺色和大跌又大波動的日子是事後看的（crates/cli/examples/stock_vol_ai_today.rs）
const AI_BAND_CHECK = "2021 年起檢驗，比風險模型準（猜的漲跌幅度和實際的差距少 5.6%），第 20 天實際有 49.5% 落在深色範圍內（應該是一半）、"
  + "77% 落在淺色範圍內（應該是八成，和風險模型一樣稍窄）";
const AI_BAND_STRESS = "大跌又大波動的時候範圍常常偏窄：2021 年起像這樣的日子，只有約 43% 落在深色範圍內（事後看的，僅供參考）";
function futureDash(c, x) {
  const d = c?.dash;
  if (!d?.q75?.length || !d?.q25?.length || !c.close?.length) return null;
  const now = c.close[c.close.length - 1];
  const up = x?.prob?.up ?? null;
  const last = Math.min(DASH_DAY, d.q75.length - 1, d.q25.length - 1);
  return {
    now, up, last, upPath: d.q75.slice(0, last + 1), downPath: d.q25.slice(0, last + 1), upAt: d.q75[last], downAt: d.q25[last],
    chanceOk: String(x?.prob?.up_label ?? "有歷史驗證").startsWith("有歷史驗證"),
  };
}
// 機會 → 線的粗細：50% 是 2.6、65% 是 3.8、35% 是 1.4（沒有機會的畫一樣粗）
const dashWidth = (p) => (p == null ? 2 : 1 + 8 * Math.max(0, p - 0.3));
const dashTip = (id, fd) => `${id} 的虛線走勢（接下來 ${fd.last} 個交易日，照最像的 200 張線圖之後的走勢畫）：`
  + `上漲虛線到 ${priceFmt(fd.upAt)}（${chg1(fd.upAt / fd.now - 1)}）、下跌虛線到 ${priceFmt(fd.downAt)}（${chg1(fd.downAt / fd.now - 1)}），`
  + `一半的例子在兩條中間；一個月後漲的機會 ${pct(fd.up)}、跌的機會 ${pctRest(fd.up)}`
  + `${fd.chanceOk ? "（有歷史驗證）" : "（僅供參考）"}，線越粗機會越高。虛線的位置只當參考（${DASH_CHECK}），不是目標價。`;
const SPARK_W = 92, SPARK_H = 32;
// 小圖的上下：±40%（每檔用同一個比例，漲跌幅度大的股票虛線張得比較開；超出的畫在邊上）。
// 2026-12-15 改成 30 天的走勢後，12-14 的資料有 83 檔的上漲虛線超過 +15%，±40% 時全部畫得下
const SPARK_TOP = 0.40;
const DASH_TH = "虛線走勢（30 天）";
const DASH_TH_TIP = "照最像的 200 張線圖之後 30 個交易日的走勢畫：紅色上漲虛線上面、綠色下跌虛線下面各有四分之一的例子，中間是一半；"
  + "線的粗細和數字是一個月後上漲、下跌的機會（有歷史驗證），越粗機會越高。虛線的位置只當參考，不是目標價。";
// 小圖（表格裡一格）：同一份線圖資料裡同一檔只畫一次，之後複製
const dashMemo = new WeakMap();
function dashCell(cc, id, x) {
  let memo = dashMemo.get(cc ?? dashMemo);
  if (!memo) dashMemo.set(cc ?? dashMemo, (memo = new Map()));
  const key = `${id}|${x?.prob?.up ?? ""}`;
  let el = memo.get(key);
  if (!el) memo.set(key, (el = drawDashCell(cc?.stocks?.[id], id, x)));
  return el.cloneNode(true);
}

function drawDashCell(c, id, x) {
  const wrap = document.createElement("span");
  wrap.className = "dash-cell";
  const fd = futureDash(c, x);
  if (!fd) {
    wrap.textContent = "—";
    wrap.title = "不在線圖的範圍，沒有虛線";
    return wrap;
  }
  const tip = dashTip(id, fd);
  const X = (d) => 3 + (d * (SPARK_W - 8)) / fd.last;
  const Y = (r) => SPARK_H / 2 - (Math.max(-SPARK_TOP, Math.min(SPARK_TOP, r)) / SPARK_TOP) * (SPARK_H / 2 - 3);
  const pts = (path) => path.map((v, d) => `${X(d).toFixed(1)},${Y(v / fd.now - 1).toFixed(1)}`).join(" ");
  const svg = svgEl("svg", { class: "dash-spark", viewBox: `0 0 ${SPARK_W} ${SPARK_H}`, width: SPARK_W, height: SPARK_H, role: "img", "aria-label": tip });
  svg.append(svgEl("title", {}, tip),
    svgEl("line", { class: "dash-base", x1: X(0), x2: X(fd.last), y1: Y(0), y2: Y(0) }),
    svgEl("polyline", { class: "dash-up", points: pts(fd.upPath), "stroke-width": dashWidth(fd.up).toFixed(2) }),
    svgEl("polyline", { class: "dash-down", points: pts(fd.downPath), "stroke-width": dashWidth(fd.up == null ? null : 1 - fd.up).toFixed(2) }),
    svgEl("circle", { class: "dash-dot", cx: X(0), cy: Y(0), r: 2 }));
  const val = document.createElement("span");
  val.className = "dash-val";
  const ref = fd.chanceOk ? "" : "*";
  val.append(Object.assign(document.createElement("span"), { className: "up-text", textContent: `漲 ${pct(fd.up)}${ref}` }),
    Object.assign(document.createElement("span"), { className: "down-text", textContent: `跌 ${pctRest(fd.up)}${ref}` }));
  wrap.title = tip;
  wrap.append(svg, val);
  return wrap;
}

// 圖比手機寬：放進自己的捲軸，一打開就停在最右邊（未來那一段），不用先滑
function toFuture(svg) {
  const box = Object.assign(document.createElement("div"), { className: "to-future" });
  box.append(svg);
  new ResizeObserver((_, me) => {
    if (!box.clientWidth) return;
    box.scrollLeft = box.scrollWidth;
    me.disconnect();
  }).observe(box);
  return box;
}

// 橫線（高度 y）旁邊的字放哪裡才不會壓到股價線：從左到右、先線上再線下，第一個離股價線 6 以上的位置；都沒有就用離最遠的。
// xs、ys 是股價線每一點的位置，w 是字大約多寬（字高 12）；回傳字的左邊和上緣
function clearSpot(xs, ys, area, w, y) {
  const room = (x, top) => {
    let least = Infinity;
    for (let i = 1; i < xs.length; i++) {
      if (xs[i] < x - 4 || xs[i - 1] > x + w + 4) continue;
      const hi = Math.min(ys[i - 1], ys[i]), lo = Math.max(ys[i - 1], ys[i]);
      least = Math.min(least, hi > top + 12 ? hi - top - 12 : lo < top ? top - lo : 0);
    }
    return least;
  };
  let best = { x: area.from, top: y - 15, room: -1 };
  for (let x = area.from; x + w <= area.to; x += 6) {
    for (const top of [y - 15, y + 3]) {
      if (top < area.top || top + 12 > area.bottom) continue;
      const spot = { x, top, room: room(x, top) };
      if (spot.room >= 6) return spot;
      if (spot.room > best.room) best = spot;
    }
  }
  return best;
}

function compareSvg(c, id, x) {
  const W = 760, H = 330, L = 58, R = 128, T = 22, B = 30;
  const sx = (d) => L + ((d + 60) / 90) * (W - L - R);
  // 2026-12-09 起（使用者要求「未來資訊裡面不要包含過去資訊」）：圖上只畫現在的位置（最近 60 個交易日、確認轉向的價位）
  // 和接下來的機會、範圍（灰色範圍、虛線走勢）。過去最像的線圖、過去例子的兩條虛線、四種走勢的中間走法（都是過去的例子）不畫。
  // 2026-12-14 起虛線回來，但只畫未來；12-15 起照最像的 200 張之後 30 天的走勢畫（futureDash），粗細是一個月後的機會。
  const ys = [...c.close, ...c.band.q10, ...c.band.q90, ...(c.dash?.q25 ?? []), ...(c.dash?.q75 ?? [])].filter(Number.isFinite);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  const span = hi - lo || hi * 0.1;
  const showConfirm = c.confirm >= lo - 0.25 * span && c.confirm <= hi + 0.25 * span;
  if (showConfirm) { lo = Math.min(lo, c.confirm); hi = Math.max(hi, c.confirm); }
  const pad = 0.05 * (hi - lo);
  lo -= pad; hi += pad;
  const sy = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  const line = (days, vals, cls, extra) => svgEl("polyline", {
    points: vals.map((v, i) => `${sx(days[i]).toFixed(1)},${sy(v).toFixed(1)}`).join(" "), class: cls, ...extra });
  const days = (a, b) => Array.from({ length: b - a + 1 }, (_, i) => a + i);

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img",
    "aria-label": `${id} 最近 60 個交易日的線圖，以及接下來 30 個交易日的範圍和虛線走勢（照最像的 200 張線圖之後的走勢畫，粗細是一個月後上漲、下跌的機會）` });
  svg.append(svgEl("rect", { x: sx(0), y: T, width: sx(30) - sx(0), height: H - T - B, class: "future" }));
  for (const v of niceTicks(lo, hi)) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "grid" }),
      svgEl("text", { x: L - 6, y: sy(v) + 4, "text-anchor": "end", class: "axis" }, priceFmt(v)));
  }
  for (const [d, t] of [[-60, "−60"], [-40, "−40"], [-20, "−20"], [0, "今天"], [15, "+15"], [20, "+20"], [30, "+30"]]) {
    svg.append(svgEl("text", { x: sx(d), y: H - 10, "text-anchor": "middle", class: "axis" }, t));
  }
  svg.append(svgEl("text", { x: W - R + 6, y: H - 10, class: "axis" }, "（交易日）"),
    svgEl("text", { x: (sx(-60) + sx(0)) / 2, y: T - 8, "text-anchor": "middle", class: "axis" }, "最近 60 個交易日"),
    svgEl("text", { x: (sx(0) + sx(30)) / 2, y: T - 8, "text-anchor": "middle", class: "axis" }, "接下來 30 個交易日"),
    svgEl("line", { x1: sx(0), x2: sx(0), y1: T, y2: H - B, class: "mark" }));
  // 接下來的範圍：淺色八成、深色一半
  const area = (a, b, cls) => svgEl("polygon", { class: cls, points: [...days(0, 30).map((d) => [d, c.band[a][d]]),
    ...days(0, 30).reverse().map((d) => [d, c.band[b][d]])].map(([d, v]) => `${sx(d).toFixed(1)},${sy(v).toFixed(1)}`).join(" ") });
  svg.append(area("q90", "q10", "band80"), area("q75", "q25", "band50"));
  if (showConfirm) {
    const text = `確認${c.from_high ? "轉成上漲" : "轉成下跌"} ${priceFmt(c.confirm)}`, y = sy(c.confirm);
    const spot = clearSpot(days(-60, 0).map(sx), c.close.map(sy), { from: L + 4, to: sx(0) - 4, top: T, bottom: H - B }, [...text].length * 8.5 + 12, y);
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: y, y2: y, class: "confirm" }),
      svgEl("text", { x: spot.x, y: spot.top + 11, class: "confirm-label" }, text));
  }
  svg.append(line(days(-60, 0), c.close, "now"));
  // 虛線走勢（2026-12-15 起）：照最像的 200 張之後 30 天的走勢畫，粗細和數字是一個月後上漲、下跌的機會（和其他分頁相同）
  const fd = futureDash(c, x);
  if (fd) {
    const note = fd.chanceOk ? "" : "（僅供參考）";
    const n = fd.last;
    const top = sy(Math.max(c.band.q90[n], fd.upAt)), bottom = sy(Math.min(c.band.q10[n], fd.downAt));
    const y1 = Math.max(T + 12, top - 8), y2 = Math.min(H - B - 6, bottom + 16);
    svg.append(svgEl("title", {}, dashTip(id, fd)),
      line(days(0, n), fd.upPath, "dash-up", { "stroke-width": (1.4 * dashWidth(fd.up)).toFixed(2) }),
      line(days(0, n), fd.downPath, "dash-down", { "stroke-width": (1.4 * dashWidth(fd.up == null ? null : 1 - fd.up)).toFixed(2) }),
      svgEl("circle", { cx: sx(n), cy: sy(fd.upAt), r: 3.2, class: "dash-end up" }),
      svgEl("circle", { cx: sx(n), cy: sy(fd.downAt), r: 3.2, class: "dash-end down" }),
      svgEl("text", { x: sx(n) - 4, y: y1, "text-anchor": "end", class: "branch-label up-text" },
        `上漲虛線 ${priceFmt(fd.upAt)}；一個月後漲的機會 ${pct(fd.up)}${note}`),
      svgEl("text", { x: sx(n) - 4, y: y2, "text-anchor": "end", class: "branch-label down-text" },
        `下跌虛線 ${priceFmt(fd.downAt)}；一個月後跌的機會 ${pctRest(fd.up)}${note}`));
  }
  // 第 30 天範圍的上下緣（八成）寫在右邊
  const labels = [
    { y: sy(c.band.q90[30]), y0: sy(c.band.q90[30]), text: `八成範圍上緣 ${priceFmt(c.band.q90[30])}` },
    { y: sy(c.band.q10[30]), y0: sy(c.band.q10[30]), text: `八成範圍下緣 ${priceFmt(c.band.q10[30])}` },
  ];
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 15);
  const over = labels[labels.length - 1].y - (H - B);
  if (over > 0) for (const l of labels) l.y -= over;
  for (const l of labels) {
    svg.append(svgEl("line", { x1: sx(30) + 2, x2: sx(30) + 8, y1: l.y0, y2: l.y - 4, class: "leader" }),
      svgEl("text", { x: sx(30) + 10, y: l.y, class: "scen-label" }, l.text));
  }
  return svg;
}

// ---------------------------------------------------------------- 燈號歷程（使用者 2026-12-04 要求）
// r.light_history（ml/stock_turning.py 的 light_history）：days 由舊到新，recon 是每一天是不是重算的（ETF 是 watch_recon），
// stocks／watch 每檔一串代號（1 深紅 … 7 深綠、- 沒有資料）：每一天是「那一天說的機會」換成的燈號（2026-12-08 起的規則）；
// trend 是每檔每天的趨勢（U 上漲、D 下跌；預測和實際對照「換邊」用，不是燈號）
const LIGHT_NAME = Object.fromEntries(LIGHTS.map((l, i) => [String(i + 1), l]));
const LIGHT_LEGEND = [["1", "深紅"], ["2", "紅"], ["3", "淺紅：上漲的機會比平常高（越深高越多）"], ["4", "灰：和平常差不多"],
  ["5", "淺綠"], ["6", "綠"], ["7", "深綠：下跌的機會比平常高"]];
const mdDate = (s) => `${Number(s.slice(5, 7))}/${Number(s.slice(8, 10))}`;
const codeSide = (c) => LIGHT_SIDE[LIGHT_NAME[c]] ?? 0;
const LH_W = 10;
const LH_H = 20;
// 重算的日子：用當天記錄的機會（預測對帳）換算，和每晚的算法相同
const LH_CHECK = "用當天記錄的機會換算（個股從 2026-12-02 起有記錄，更早的是空白；跟著大盤的 ETF 用大盤每一天重新訓練的機會）";

// 一格：紅色系畫在上半、綠色系畫在下半、灰畫在中間，不靠顏色也看得出偏哪一邊；重算的空心（畫淡會和淺紅、淺綠分不出來）
const lhCell = (c, i, recon) => {
  const edge = recon ? 1.8 : 1;
  return svgEl("rect", {
    class: `lh-c lv-${c}${recon ? " recon" : ""}`, x: i * LH_W + edge, y: (codeSide(c) > 0 ? 0 : codeSide(c) < 0 ? LH_H / 2 : LH_H / 4) + edge,
    width: LH_W - 2 * edge, height: LH_H / 2 - 2 * edge, rx: 1.5,
  });
};

// 換燈：哪一天、從什麼燈換成什麼燈、那天是不是重算的（沒有資料的日子跳過）
function lightChanges(seq, lh) {
  const out = [];
  let prev = null;
  [...seq].forEach((c, i) => {
    if (c === "-") return;
    if (prev && c !== prev) out.push({ date: lh.days[i], from: prev, to: c, recon: lh.recon[i] });
    prev = c;
  });
  return out;
}

// 色塊：每格一個交易日，由舊到新；開始有每天記錄的那天左邊畫一條虛線；滑過一格會顯示日期和燈號
function lightStrip(seq, lh, big = false, recons = lh.recon) {
  const codes = [...seq];
  const n = codes.length;
  const svg = svgEl("svg", { class: `lh-strip${big ? " big" : ""}`, viewBox: `0 0 ${n * LH_W} ${LH_H}`, role: "img",
    "aria-label": `過去 ${n} 個交易日的燈號，換燈 ${lightChanges(seq, lh).length} 次，最新是${LIGHT_NAME[codes[n - 1]] ?? "沒有資料"}` });
  svg.append(svgEl("line", { class: "lh-mid", x1: 0, x2: n * LH_W, y1: LH_H / 2, y2: LH_H / 2 }));
  const k = recons.indexOf(false);
  if (k > 0) svg.append(svgEl("line", { class: "lh-div", x1: k * LH_W, x2: k * LH_W, y1: 0, y2: LH_H }));
  codes.forEach((c, i) => {
    const g = svgEl("g");
    const recon = recons[i] && c !== "-";
    g.append(svgEl("title", {}, `${mdDate(lh.days[i])} ${LIGHT_NAME[c] ?? "沒有資料"}${recon ? "（重算）" : ""}`),
      svgEl("rect", { class: "lh-hit", x: i * LH_W, y: 0, width: LH_W, height: LH_H }));
    if (c !== "-") g.append(lhCell(c, i, recon));
    svg.append(g);
  });
  return svg;
}

function lightLegend(lh, showRecon = true) {
  const box = document.createElement("div");
  box.className = "lh-legend";
  const item = (c, recon, t) => {
    const sw = svgEl("svg", { class: "lh-sw", viewBox: `0 0 ${LH_W} ${LH_H}`, "aria-hidden": "true" });
    sw.append(svgEl("rect", { class: "lh-frame", x: 0.5, y: 0.5, width: LH_W - 1, height: LH_H - 1, rx: 1.5 }), lhCell(c, 0, recon));
    const s = document.createElement("span");
    s.append(sw, document.createTextNode(t));
    return s;
  };
  for (const [c, t] of LIGHT_LEGEND) box.append(item(c, false, t));
  if (showRecon && lh.recon.some(Boolean)) box.append(item("2", true, `空心：重算的日子（${mdDate(lh.logged_from)} 以前）`));
  return box;
}

// ---------------------------------------------------------------- 大盤燈號：過去 60 天和未來 30 天（使用者 2026-12-22 要求；12-24 過去從 30 天改成 60 天）
// 過去是「系統預測和實際比對」（使用者 2026-12-22），資料是 market_next5.json：
// - history：每一天大盤自己的漲跌 moved、當晚說的燈號（logged：當天的記錄，其他是重算）和之後 5 個交易日實際漲跌多少 ret；tally 是加總；
//   before 是第一天的前一晚說的（第一段講的那 5 天）
// - look：30 個交易日前說的接下來 30 天（from 是那天、ahead 是第 6–30 天），和後來每一天收盤比那天漲跌多少（actual）
// 未來 30 天（docs/preregistration/market_light_30d.md）：ahead 是第 6–30 天，每一格是「到那天為止」的機會；第 1–5 天就是今天的燈號。
// 同一欄只講同一段日子（使用者 2026-12-23：「11/20日實際下跌但系統說深紅燈號，但5天後的答案卻是和燈號同一邊」）：燈號講的是
// 之後 5 天，就畫在那 5 天上，下面是同樣 5 天的實際；不畫在說的那一天，不然上面是當天的漲跌、下面是收盤以後才說的燈號，看起來像同一天。
// 寫著日期的一格，實際的紅、綠只能是那一天自己的漲跌（使用者 2026-12-22：「12/17與12/18實際不是漲的嗎?為什麼是綠燈?」）；
// 「從某天起算曾經跌超過」畫成走勢圖上的一塊區域，不塗在某一天的格子上。和大腦的 month_lights 相同
const AHEAD_CHECKS = [10, 20, 30];
const SIDES = [[1, "紅色系"], [0, "灰"], [-1, "綠色系"]];
const bigMoves = (up, bu, down, bd, th) => `漲超過 ${th} 的機會 ${pct(up)}（平常 ${pct(bu)}）、跌超過 ${th} ${pct(down)}（平常 ${pct(bd)}）`;
const signed = (x) => `${x < 0 ? "−" : "+"}${pct(Math.abs(x), 1)}`;
const upDown = (x) => (Math.abs(x) < 0.0005 ? "平盤" : `${x > 0 ? "漲" : "跌"} ${pct(Math.abs(x), 1)}`);

// 一排 n 格的底：draw(i, g) 在第 i 格裡畫東西
function dayRow(n, draw, tip, label, { h = LH_H, mid = true, divide = 0, cuts = [] } = {}) {
  const w = n * LH_W;
  const svg = svgEl("svg", { class: "lh-strip big", viewBox: `0 0 ${w} ${h}`, role: "img", "aria-label": label });
  if (mid) svg.append(svgEl("line", { class: "lh-mid", x1: 0, x2: w, y1: h / 2, y2: h / 2 }));
  if (divide > 0) svg.append(svgEl("line", { class: "lh-div", x1: divide * LH_W, x2: divide * LH_W, y1: 0, y2: h }));
  for (const c of cuts) svg.append(svgEl("line", { class: "lh-cut", x1: c * LH_W, x2: c * LH_W, y1: 0, y2: h }));
  for (let i = 0; i < n; i++) {
    const g = svgEl("g");
    if (tip) g.append(svgEl("title", {}, tip(i)));
    g.append(svgEl("rect", { class: "lh-hit", x: i * LH_W, y: 0, width: LH_W, height: h }));
    draw(i, g);
    svg.append(g);
  }
  return svg;
}
// 燈號：每格一種燈，checks 是檢驗過的那幾天（加框）
const lightRow = (lights, tip, label, { checks = [], divide = 0 } = {}) => dayRow(lights.length, (i, g) => {
  g.append(lhCell(LIGHT_CODE[lights[i]], i, false));
  if (checks.includes(i + 1)) g.append(svgEl("rect", { class: "lh-chk", x: i * LH_W + 0.5, y: 0.5, width: LH_W - 1, height: LH_H - 1, rx: 1.5 }));
}, tip, label, { divide });
// 當天自己的漲跌：漲往上紅、跌往下綠，越長漲跌越多（full 以上畫到頂：大盤 5%、個股 10%）；平盤是中間一小條灰
const MOVE_H = 32;
const moveRow = (moves, tip, label, full = 0.05, cuts = []) => dayRow(moves.length, (i, g) => {
  const x = moves[i];
  if (x == null) return;
  if (Math.abs(x) < 0.0005) {
    g.append(svgEl("rect", { class: "mv-flat", x: i * LH_W + 1.5, y: MOVE_H / 2 - 1, width: LH_W - 3, height: 2, rx: 1 }));
    return;
  }
  const len = Math.max(1.6, (Math.min(Math.abs(x), full) / full) * (MOVE_H / 2 - 1));
  g.append(svgEl("rect", { class: x >= 0 ? "mv-up" : "mv-down", x: i * LH_W + 1.5, y: x >= 0 ? MOVE_H / 2 - len : MOVE_H / 2, width: LH_W - 3, height: len, rx: 1 }));
}, tip, label, { h: MOVE_H, cuts });

// 燈號講的那幾天，實際走到哪一邊：same 同一邊、against 相反、flat 漲跌不到門檻、none 灰燈沒有說哪一邊、wait 還沒到
function answerOf(d, th = 0.02) {
  if (d.ret == null) return "wait";
  const s = (LIGHT_SIDE[d.light] ?? 0) * d.ret;
  return !LIGHT_SIDE[d.light] ? "none" : s >= th ? "same" : s <= -th ? "against" : "flat";
}
const ANSWER_SIGN = { same: "✓ ", against: "✕ ", flat: "− ", none: "− ", wait: "" };
const ANSWER_SHORT = { same: "✓ 同一邊", against: "✕ 相反", flat: "− 持平", none: "− 灰燈" };

// 會不會大動：機會比平常多 5 點以上＝比平常容易大動（1）、少 5 點以上＝比平常平靜（−1）、
// 其他＝和平常差不多（0，沒有說）。和燈號的淺紅、淺綠同一條線；和 lookback.rs 的 size_says 相同。
// 使用者 2026-12-23 貼這張卡片說「結果預測差太多」：六段都說會大動、對五段，卡片卻只比往哪邊，所以分成兩件事各自比
const sizeSays = (e) => (e >= 0.05 ? 1 : e <= -0.05 ? -1 : 0);
// 大動是什麼（使用者 2026-12-24：「12/17~12/23有漲3%與跌3%應視為有大動」；docs/preregistration/market_big_5d.md）。和大腦的 BIG_WHAT 相同
const BIG_WHAT = "大動是 5 天合起來漲跌超過 2%，或中間有一段漲、跌超過 3%（先漲後跌、最後走回來也算）。";
// 說的會不會大動：機會 p、平常的 base、算哪一種 says。2026-12-24 以前的檔沒有 big，用漲、跌超過 2% 加起來。和大腦的 size_of 相同
function sizeOf(d) {
  const [p, base] = d.big ? [d.big.p, d.big.base] : [d.up + d.down, d.base_up == null || d.base_down == null ? null : d.base_up + d.base_down];
  return { p, base, says: base == null ? 0 : sizeSays(p - base) };
}
// 大動的機會寫成整數百分比。大動包含漲、跌超過 2%：不會比兩邊加起來小
const bigPercent = (n) => Math.max(Math.round(n.up * 100) + Math.round(n.down * 100), Math.round(sizeOf(n).p * 100));
// 後來這 5 天中間最多漲過、跌過多少（各要 3% 以上才算一段）、有沒有大動、要不要把中間那一段寫出來。和大腦的 swung_of、moved_big、mid_text 相同
const swungOf = (d) => (d.swung ?? []).map((v) => (v >= 0.03 ? v : null));
const movedBig = (d, ret) => Math.abs(ret) >= 0.02 || swungOf(d).some((v) => v != null);
const midMoves = (d, ret) => (Math.abs(ret) >= 0.02 ? [] : swungOf(d).map((v, i) => v != null && `${i ? "跌" : "漲"} ${pct(v)}`).filter(Boolean));
function sizeAnswer(says, moved) {
  return `${!says ? "−" : (says > 0) === moved ? "✓" : "✕"} ${moved ? "有大動" : "沒大動"}`;
}
// 沒看過的年份裡，會不會大動、往哪邊各看得多準（size_seen）。和大腦的 size_seen_line 相同
function sizeSeenText(n) {
  const rows = n.size_seen ?? [];
  if (!rows.length) return "";
  const all = (k) => rows.map((r) => pct(r[k])).join("、");
  return `看得準的是會不會大動（有歷史驗證，${rows.map((r) => (r.to ? `${r.from}–${r.to} 年` : `${r.from} 年起`)).join("、")}）：`
    + `說比平常容易大動的日子，後來有 ${all("big")} 真的大動，說比平常平靜的只有 ${all("calm")}。`
    + `往哪邊看不太準：5 天合計真的漲跌超過 2% 的時候，紅色系的日子有 ${all("red_up")} 是漲，不看燈號本來就有 ${all("up")}`
    + (rows.every((r) => r.green_days) ? `；綠色系的日子有 ${all("green_down")} 是跌（只有 ${rows.map((r) => `${r.green_days} 天`).join("、")}），不看燈號本來就有 ${rows.map((r) => pctRest(r.up)).join("、")}` : "")
    + "。";
}

// 系統事先說的和實際比對：一塊 span 個交易日，從最後一天往前一塊接一塊。燈號講的就是這幾天（前一晚說的），ret 是這幾天合起來實際漲跌多少。
// days、moves：由舊到新的每一天和它自己的漲跌；said(i)：第 i 天晚上說的 { date, light, recon, say, ret, size }（−1 是第一天的前一晚），沒有說就是 null；
// size（只有大盤有）：會大動的機會 p、平常的機會 base、算哪一種 says（sizeOf）、是不是當天的記錄 logged；swung 是中間最多漲過、跌過多少；
// th：漲、跌多少才算走到那一邊
function saidBlocks(days, moves, span, said, th) {
  const out = [];
  for (let at = days.length - span; at >= 0; at -= span) {
    const s = said(at - 1);
    if (!s) continue;
    const ret = s.ret ?? moves.slice(at, at + span).reduce((m, x) => m * (1 + (x ?? 0)), 1) - 1;
    out.unshift({ ...s, at, span, from: days[at], to: days[at + span - 1], ret, answer: answerOf({ light: s.light, ret }, th),
      moved: s.size && sizeAnswer(s.size.says, movedBig(s, ret)), mid: midMoves(s, ret) });
  }
  return out;
}
// 一欄一塊：哪幾天、系統前一晚說的、每天實際的漲跌（bars 畫的那一排）、合起來實際的漲跌、同一邊還是相反。和上面每天的格子對齊
function saidRows(grid, n, blocks, who, bars) {
  const row = (draw) => {
    const box = document.createElement("div");
    box.className = "sb-row";
    box.style.gridTemplateColumns = `repeat(${n}, minmax(0, 1fr))`;
    for (const b of blocks) {
      const c = document.createElement("span");
      c.className = "sb";
      c.style.gridColumn = `${b.at + 1} / span ${b.span}`;
      c.title = `${mdDate(b.date)} 晚上說${b.light}${b.recon ? "（重算）" : ""}${b.say ? `：${b.say}` : ""}。${mdDate(b.from)}–${mdDate(b.to)} 實際${upDown(b.ret)}${b.mid.length ? `，中間曾${b.mid.join("、")}` : ""}`;
      c.append(...draw(b));
      box.append(c);
    }
    return box;
  };
  const band = (cls) => Object.assign(document.createElement("i"), { className: cls });
  const small = (text) => Object.assign(document.createElement("small"), { textContent: text });
  const span = blocks[0]?.span;
  const two = blocks.length > 0 && blocks.every((b) => b.size);  // 會不會大動、往哪邊，兩件事分開說、分開比
  if (blocks.length) {
    lhRow(grid, `哪 ${span} 天`, row((b) => [`${mdDate(b.from)}–`, document.createElement("wbr"), mdDate(b.to)]));
    if (two) {
      lhRow(grid, "前一晚說：會大動的機會", row((b) => {
        const bar = band("sz");
        bar.style.setProperty("--p", pct(Math.min(1, b.size.p)));
        return [bar, pct(b.size.p), small(`平常 ${pct(b.size.base)}`)];
      }));
    }
    lhRow(grid, two ? "前一晚說：往哪邊" : "系統前一晚說", row((b) => [band(`lv-${LIGHT_CODE[b.light]}`), b.light, ...(b.recon ? [small("重算")] : [])]));
  }
  lhRow(grid, `實際：${who}每天`, bars(blocks.map((b) => b.at).filter(Boolean)));
  if (blocks.length) {
    lhRow(grid, `實際：${span} 天合計`, row((b) => [band(Math.abs(b.ret) < 0.0005 ? "mv-flat" : b.ret > 0 ? "mv-up" : "mv-down"), upDown(b.ret),
      ...b.mid.map((m) => small(`曾${m}`))]));
    if (two) lhRow(grid, "大動說對了嗎", row((b) => [b.moved]));
    lhRow(grid, two ? "哪邊說對了嗎" : "和系統說的比", row((b) => [ANSWER_SHORT[b.answer]]));
  }
}
// 日期寫在格子下面：第 1 格、之後每 5 格，和最後一格
function dayAxis(dates) {
  const n = dates.length;
  const svg = svgEl("svg", { class: "lh-strip big day-axis", viewBox: `0 0 ${n * LH_W} 10`, "aria-hidden": "true" });
  dates.forEach((d, i) => {
    const last = i === n - 1;
    if (!last && (i % 5 || n - 1 - i < 4)) return;
    svg.append(svgEl("text", { x: i === 0 ? 0 : last ? n * LH_W : i * LH_W + LH_W / 2, y: 8, "text-anchor": i === 0 ? "start" : last ? "end" : "middle" }, mdDate(d)));
  });
  return svg;
}

// 說的那一天（from）之後 30 天的燈號：第 1–5 天是那天的燈號，第 6–30 天是 ahead
const monthLights = (light, ahead) => Array.from({ length: 30 }, (_, i) => ahead.find((x) => x.day === i + 1)?.light ?? light);

function sayTable(head, rows) {
  const t = simpleTable(head, rows);
  t.classList.add("lh-say");
  return t;
}

// 說的和實際差多少（tally）：每天晚上說一次，和大腦的 tally_line 相同
function tallyText(n) {
  const t = n.tally;
  if (!t?.days) return "都還沒滿 5 天，還沒有答案。";
  const gap = (t.up - t.down) - (t.said_up - t.said_down);
  const usual = t.rare == null || t.rare >= 0.5;
  const side = (x, name, same, against) => (x?.days ? `${name} ${x.days} 次：之後 5 天真的${same}超過 2% 的 ${x.same} 次、反而${against}超過 2% 的 ${x.against} 次。` : "");
  const size = (x, name) => (x?.days ? `說${name}的 ${x.days} 次，真的大動 ${x.moved} 次。` : "");
  return `已經有答案的 ${t.days} 次裡，${size(t.big, "比平常容易大動")}${size(t.calm, "比平常平靜")}${side(t.red, "紅色系", "漲", "跌")}${side(t.green, "綠色系", "跌", "漲")}`
    + `照系統說的機會加起來，漲超過 2% 應該約 ${Math.round(t.said_up)} 次、跌超過 2% 約 ${Math.round(t.said_down)} 次；`
    + `實際是 ${t.up} 次和 ${t.down} 次，${usual ? "和說的差不多" : gap < 0 ? "系統說得太樂觀" : "系統說得太悲觀"}。`
    + (t.rare == null ? "" : `${t.since} 年起每 ${t.days} 次都這樣比，差這麼多的占 ${pct(t.rare)}${t.rare < 0.05 ? "，很少見" : ""}。`)
    + (!usual && gap < 0 && t.rare < 0.2 && n.bear_2008?.days ? "大跌的時候，這個模型本來就會高估漲的機會（2008 年那樣的長空頭檢查過，僅供參考）。" : "");
}

// 大漲區、大跌區：從 close 出發，第 k 天漲超過門檻（上面紅的一塊）、跌超過門檻（下面綠的一塊）；門檻越後面越寬。
// 機會寫在區域裡，是到第 30 天為止曾經走進去的機會。walk 是後來實際走的（每天收盤比出發那天漲跌多少），當天漲畫紅、跌畫綠；未來那張圖沒有 walk
function zoneChart({ close, date, ahead, walk = [], dates = [], label }) {
  const W = 360, H = 216, L = 42, R = 8, T = 16, B = 20;
  const last = ahead[ahead.length - 1];
  const th = ahead.map((a) => a.threshold);
  const span = Math.max(...th) + 0.045;
  const top = Math.max(span, ...walk.map((r) => r + 0.035)), bottom = Math.min(-span, ...walk.map((r) => r - 0.035));
  const X = (d) => L + (d / 30) * (W - L - R);
  const Y = (r) => T + ((top - r) / (top - bottom)) * (H - T - B);
  const svg = svgEl("svg", { class: "zone", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": label });
  const at = (d) => fmtNum(Math.round(close * (1 + d)));
  const zone = (s, cls) => {
    const edge = ahead.map((a) => `${X(a.day - (a.day === ahead[0].day ? 1 : 0)).toFixed(1)},${Y(s * a.threshold).toFixed(1)}`);
    const wall = Y(s > 0 ? top : bottom).toFixed(1);
    svg.append(svgEl("polygon", { class: cls, points: [`${X(5)},${wall}`, ...edge, `${X(30)},${wall}`].join(" ") }));
  };
  zone(1, "zn-up");
  zone(-1, "zn-down");
  for (const v of niceTicks(close * (1 + bottom), close * (1 + top), 4)) {
    const y = Y(v / close - 1);
    svg.append(svgEl("line", { class: "zn-grid", x1: L, x2: W - R, y1: y, y2: y }), svgEl("text", { class: "zn-ax", x: L - 4, y: y + 3.5, "text-anchor": "end" }, fmtNum(v)));
  }
  svg.append(svgEl("line", { class: "zn-now", x1: L, x2: W - R, y1: Y(0), y2: Y(0) }));
  // 日期：出發那天和第 10、20、30 天
  for (const d of [0, 10, 20, 30]) {
    const day = d === 0 ? date : dates[d - 1];
    svg.append(svgEl("text", { class: "zn-ax", x: X(d), y: H - 6, "text-anchor": d === 0 ? "start" : d === 30 ? "end" : "middle" }, day ? mdDate(day) : `第 ${d} 天`));
  }
  const say = (s, p, base) => `${s > 0 ? "大漲區" : "大跌區"}（${at(s * last.threshold)} ${s > 0 ? "以上" : "以下"}）：機會 ${pct(p)}，平常 ${pct(base)}`;
  svg.append(svgEl("text", { class: "zn-lab", x: W - R - 4, y: T + 11, "text-anchor": "end" }, say(1, last.up, last.base_up)),
    svgEl("text", { class: "zn-lab", x: W - R - 4, y: H - B - 6, "text-anchor": "end" }, say(-1, last.down, last.base_down)));
  // 實際走的：每一段是那一天自己的漲跌
  let prev = 0;
  walk.forEach((r, i) => {
    const g = svgEl("g");
    g.append(svgEl("title", {}, `${mdDate(dates[i])}：當天${upDown((1 + r) / (1 + prev) - 1)}，比 ${mdDate(date)} ${r < 0 ? "低" : "高"} ${pct(Math.abs(r), 1)}`),
      svgEl("line", { class: r >= prev ? "wk-up" : "wk-down", x1: X(i), y1: Y(prev), x2: X(i + 1), y2: Y(r) }));
    svg.append(g);
    prev = r;
  });
  svg.append(svgEl("circle", { class: "zn-dot", cx: X(0), cy: Y(0), r: 3 }),
    svgEl("text", { class: "zn-lab", x: W - R - 4, y: Y(0) - 5, "text-anchor": "end" }, `${mdDate(date)} 收盤 ${at(0)}`));
  return svg;
}

// 過去這段日子每 5 個交易日一段：系統前一晚說的（會不會大動、往哪邊）和這 5 天實際的
function marketBlocks(n) {
  const past = n?.history ?? [];
  if (!past.length) return [];
  const days = past.map((d) => d.date);
  const before = n.before ?? (n.look?.from && n.look.actual?.[0]?.date === days[0] ? n.look.from : null);
  const told = (i) => {
    const d = i < 0 ? before : past[i];
    return d && { date: d.date, light: d.light, recon: !d.logged, say: bigMoves(d.up, d.base_up, d.down, d.base_down, "2%"), ret: d.ret, swung: d.swung,
      size: { ...sizeOf(d), logged: d.big_logged } };
  };
  return saidBlocks(days, past.map((d) => d.moved), 5, told, 0.02);
}
// 兩件事各說對幾段
function blocksTally(blocks) {
  const sized = blocks.filter((b) => b.size.says), sided = blocks.filter((b) => LIGHT_SIDE[b.light]);
  const ans = (a) => sided.filter((b) => b.answer === a).length;
  return [
    sized.length ? `會不會大動，有說的 ${sized.length} 段對 ${sized.filter((b) => b.moved.startsWith("✓")).length} 段` : "",
    sided.length ? `往哪邊，有說的 ${sided.length} 段，同一邊 ${ans("same")} 段、相反 ${ans("against")} 段、持平 ${ans("flat")} 段` : "",
  ].filter(Boolean).join("；");
}
function marketMonths(n) {
  const past = n?.history ?? [];
  if (!past.length || !n.ahead?.length) return null;
  const p = (cls, text) => Object.assign(document.createElement("p"), { className: cls, textContent: text });
  const rows = () => Object.assign(document.createElement("div"), { className: "lh-rows" });
  const box = document.createElement("div");
  box.className = "lh-block";
  const now = past[past.length - 1];

  // 過去：每 5 個交易日一塊，系統前一晚說的和這 5 天實際的
  const days = past.map((d) => d.date);
  const blocks = marketBlocks(n);
  // 從第 from 天到第 to 天（不含）畫成一張圖
  const strip = (from, to) => {
    const part = past.slice(from, to), on = part.map((d) => d.date), grid = rows();
    saidRows(grid, on.length, blocks.filter((b) => b.at >= from && b.at < to).map((b) => ({ ...b, at: b.at - from })), "大盤", (cuts) => moveRow(part.map((d) => d.moved),
      (i) => `${mdDate(on[i])} 大盤當天${part[i].moved == null ? "沒有資料" : upDown(part[i].moved)}`,
      `${mdDate(on[0])}–${mdDate(on[on.length - 1])} 大盤當天漲的 ${part.filter((d) => d.moved > 0).length} 天、跌的 ${part.filter((d) => d.moved < 0).length} 天`, 0.05, cuts));
    if (!blocks.length) lhRow(grid, "", dayAxis(on));
    return grid;
  };
  // 60 天在電腦上一排放得下（12 段）；手機太窄，分成最近 30 天和再往前 30 天兩張，新的在前
  const HALF = 30;
  const daily = [];
  if (past.length <= HALF) daily.push(strip(0, past.length));
  else {
    const wide = Object.assign(document.createElement("div"), { className: "mm-wide" });
    wide.append(strip(0, past.length));
    const narrow = Object.assign(document.createElement("div"), { className: "mm-narrow" });
    const cut = past.length - HALF;
    narrow.append(p("small lh-sub", `最近 ${HALF} 個交易日（${mdDate(days[cut])}–${mdDate(days[days.length - 1])}）`), strip(cut, past.length),
      p("small lh-sub", `再往前 ${cut} 個交易日（${mdDate(days[0])}–${mdDate(days[cut - 1])}）`), strip(0, cut));
    daily.push(wide, narrow);
  }
  const logged = past.find((d) => d.logged)?.date;
  // 先說結論：兩件事各說對幾段
  const sum = blocksTally(blocks);
  const seen = sizeSeenText(n);
  box.append(p("small lh-title", `過去 ${past.length} 個交易日：系統事先說的，和實際比對`), ...(sum ? [p("small", `每 5 天一段，共 ${blocks.length} 段：${sum}。`)] : []), ...daily,
    p("small", "同一欄講的都是同一段日子：系統在前一晚先說之後 5 天會怎樣，下面是這 5 天實際的漲跌（紅＝漲、綠＝跌，越長越多）。"));
  const how = fold("怎麼算「大動」、以前到底多準", ...(seen ? [p("small", seen)] : []),
    p("small", BIG_WHAT + (blocks.some((b) => b.recon) ? `寫著「重算」的：${logged ? `${mdDate(logged)} 以前` : "那時"}沒有每天的記錄，只用那天以前的資料照同樣的算法算。` : "")
      + (blocks.some((b) => !b.size.logged) ? "會大動的機會 12/24 換了定義、那天起才有每天的記錄，更早的都是重算的。" : "")));
  // 每天晚上都說一次：說的那天、講的是哪 5 天、那 5 天實際怎樣。當天的漲跌不放在旁邊（那是說之前就發生的）
  const cal = [...days, ...(n.ahead_dates ?? [])];
  const dayTable = (list) => {
    const t = simpleTable([["哪天晚上說"], ["講的是哪 5 天"], ["說什麼（漲／跌超過 2% 的機會）"], ["那 5 天實際"]], list.map((i) => {
      const d = past[i], to = cal[i + 5], told = document.createElement("span");
      told.append(lightDot({ light: d.light }), `${d.light} ${pct(d.up)}／${pct(d.down)}`);
      return [[mdDate(d.date)], [to ? `${mdDate(cal[i + 1])}–${mdDate(to)}` : "之後 5 天"], [told],
        [d.ret == null ? "還沒到" : `${ANSWER_SIGN[answerOf(d)]}${upDown(d.ret)}${midMoves(d, d.ret).length ? `（中間曾${midMoves(d, d.ret).join("、")}）` : ""}`]];
    }));
    t.classList.add("lh-days");
    return t;
  };
  const newest = past.map((_, i) => i).reverse();
  const older = document.createElement("details");
  older.append(Object.assign(document.createElement("summary"), { className: "small", textContent: `更早的 ${past.length - 10} 次` }), dayTable(newest.slice(10)));
  box.append(fold(`每天晚上說的，一天一天和實際比（${past.length} 次）`,
    p("small", `其實每天晚上都會說一次，講的都是之後 5 個交易日。${tallyText(n)}次數不多、時間又重疊，不能單靠這段判斷準不準。`),
    dayTable(newest.slice(0, 10)), p("small muted", "✓ 和燈號同一邊，✕ 和燈號相反，− 漲跌不到 2% 或灰燈沒有說哪一邊。"), older));

  // 過去：30 個交易日前說的接下來 30 天，和後來實際走的（和下面的未來 30 天是同一種圖）
  const k = n.look;
  if (k?.actual?.length === 30 && k.ahead?.length) {
    const walk = k.actual.map((w) => w.ret);
    const from = mdDate(k.from.date);
    const upTo = (d, f) => walk.slice(0, d).reduce((m, r, i) => (f(r, walk[m]) ? i : m), 0);
    const lowAt = upTo(30, (a, b) => a < b), highAt = upTo(30, (a, b) => a > b);
    const say = (r, i) => `${mdDate(k.actual[i].date)} 比 ${from} ${r < 0 ? "低" : "高"} ${pct(Math.abs(r), 1)}`;
    const end = walk[29];
    const last = k.ahead[k.ahead.length - 1];
    const moved = (hi, lo, th) => (hi >= th && lo <= -th ? "大漲區、大跌區都進去過" : hi >= th ? "進了大漲區" : lo <= -th ? "進了大跌區" : "兩邊都沒有進去");
    const old = fold(`30 個交易日前（${from}）說的，和後來實際走的：最後${upDown(end)}`);
    if (k.from.close != null) {
      old.append(zoneChart({ close: k.from.close, date: k.from.date, ahead: k.ahead, walk, dates: k.actual.map((w) => w.date),
        label: `${from} 之後 30 個交易日大盤實際走的線：最低 ${say(walk[lowAt], lowAt)}，最高 ${say(walk[highAt], highAt)}，最後${say(end, 29)}` }));
    }
    old.append(p("small", `那天說：30 個交易日裡，曾經${bigMoves(last.up, last.base_up, last.down, last.base_down, pct(last.threshold, 1))}。`
      + `實際：最低是 ${say(walk[lowAt], lowAt)}，最高是 ${say(walk[highAt], highAt)}，最後 ${say(end, 29)}。`),
    p("small muted", "線的顏色是當天的漲跌（紅漲、綠跌）。進過大跌區以後就算漲回來，「曾經跌超過」還是算有發生，所以要看線有沒有進去，不是看最後幾天漲或跌。"));
    const hit = (d, s) => Math.max(...walk.slice(0, d).map((r) => s * r));
    old.append(sayTable([["到哪一天"], ["系統預測"], ["實際"]], [5, ...AHEAD_CHECKS].map((d) => {
      const a = k.ahead.find((x) => x.day === d);
      const day = mdDate(k.actual[d - 1].date);
      return a ? [[`${day}（第 ${d} 天為止）`], [`${a.light}：曾經${bigMoves(a.up, a.base_up, a.down, a.base_down, pct(a.threshold, 1))}`],
        [`最高 ${signed(hit(d, 1))}、最低 ${signed(-hit(d, -1))}（${moved(hit(d, 1), -hit(d, -1), a.threshold)}）`]]
        : [[`${day}（第 ${d} 天收盤）`], [`${k.from.light}：${bigMoves(k.from.up, k.from.base_up, k.from.down, k.from.base_down, "2%")}`],
          [`${upDown(walk[d - 1])}${Math.abs(walk[d - 1]) < 0.02 ? "（沒有超過 2%）" : ""}`]];
    })), p("small muted", (k.logged ? `這是 ${from} 晚上真的說過的。` : `這些機會是只用 ${from} 以前的資料重算的（那時還沒有這個功能；12/22 起每晚存下來，之後就直接拿當天說的來比）。`)
      + "一次的結果只是一個例子。"));
    box.append(old);
  }

  box.append(how);

  // 未來：到那一天為止的機會
  const on = (d) => (n.ahead_dates?.[d - 1] ? mdDate(n.ahead_dates[d - 1]) : null);
  const day = (d) => (on(d) ? `${on(d)}（第 ${d} 天）` : `第 ${d} 天`);
  const next = (i) => n.ahead.find((x) => x.day === i + 1);
  box.append(p("small lh-title mm-next", "接下來 30 個交易日（還沒發生）"));
  if (now.close != null) {
    box.append(zoneChart({ close: now.close, date: now.date, ahead: n.ahead, dates: n.ahead_dates ?? [],
      label: `接下來 30 個交易日的大漲區、大跌區：曾經${bigMoves(n.ahead[n.ahead.length - 1].up, n.ahead[n.ahead.length - 1].base_up, n.ahead[n.ahead.length - 1].down, n.ahead[n.ahead.length - 1].base_down, pct(n.ahead[n.ahead.length - 1].threshold, 1))}` }));
  }
  const fut = rows();
  lhRow(fut, "系統預測", lightRow(monthLights(n.light, n.ahead), (i) => {
    const a = next(i);
    return a ? `${day(i + 1)} ${a.light}：從今天到這天為止，曾經${bigMoves(a.up, a.base_up, a.down, a.base_down, pct(a.threshold, 1))}`
      : `${day(i + 1)} ${n.light}：今天的燈號，第 5 天收盤${bigMoves(n.up, n.base_up, n.down, n.base_down, "2%")}`;
  }, "接下來 30 個交易日的燈號", { checks: AHEAD_CHECKS, divide: 5 }));
  if (n.ahead_dates?.length === 30) lhRow(fut, "", dayAxis(n.ahead_dates));
  else lhAxis(fut, day(1), day(30));
  const lights = n.ahead.map((a) => a.light);
  const count = SIDES.map(([s, name]) => [name, lights.filter((l) => LIGHT_SIDE[l] === s).length]).filter(([, v]) => v).map(([name, v]) => `${name} ${v} 天`).join("、");
  const until = (d, a) => [[a ? `${on(d) ?? ""}（第 ${d} 天為止）` : `${on(d) ?? ""}（第 ${d} 天收盤）`],
    [a ? `${a.light}：曾經${bigMoves(a.up, a.base_up, a.down, a.base_down, pct(a.threshold, 1))}` : `${n.light}：${bigMoves(n.up, n.base_up, n.down, n.base_down, "2%")}`]];
  box.append(fut, p("small", `每一格說的是「從今天到那天為止」大漲、大跌的機會，不是那一天會漲還是跌。第 1–5 天是今天的燈號（${n.light}）；第 6–30 天裡，${count}。`),
    sayTable([["到哪一天"], ["系統預測"]], [until(5), ...AHEAD_CHECKS.map((d) => until(d, n.ahead.find((a) => a.day === d))).filter((_, i) => n.ahead.some((a) => a.day === AHEAD_CHECKS[i]))]));
  // 檢驗時算出綠色系、紅色系的日子，20 個交易日後真的漲了嗎（僅供參考）
  const later = (key, name) => `算出${name}的日子，20 個交易日後收盤比那天高的比例，`
    + n.ahead_later.map((x) => `${x.from}${x.to ? `–${x.to} 年` : " 年起"} ${pct(x[key])}（全部的日子 ${pct(x.all)}）`).join("、");
  const colored = n.ahead_later?.length ? [[-1, "green", "綠色系"], [1, "red", "紅色系"]].filter(([s]) => lights.some((l) => LIGHT_SIDE[l] === s)) : [];
  box.append(fold("這張圖檢驗過什麼", p("small muted", "有歷史驗證：第 10、20、30 天（框起來的）用 2012–2022 年和 2023 年起的資料各檢驗過，中間的日子沒有單獨檢驗，差一級是正常的誤差。"
    + "燈號說的是大漲、大跌的機會比平常高多少，不是一定會漲或跌"
    + (colored.length ? `：${colored.map(([, key, name]) => later(key, name)).join("；")}。` : "。") + "每晚重算。")));
  return box;
}

// ---------------------------------------------------------------- 換邊的機會（docs/preregistration/turn_30.md）
// 預測：到第 k 個交易日為止，上漲／下跌趨勢換過的機會（第 5、10、20、30 天有歷史驗證）；顏色越深越可能已經換了。
// 2026-12-04 到 12-08 另外畫「照虛線走」的例子（過去的走勢），12-09 起拿掉（使用者要求未來的資訊不放過去的資訊）
const CHECK_DAYS = [5, 10, 20, 30];
const otherWay = (up) => (up ? "下跌" : "上漲");
const pAt = (curve, k) => curve?.[k - 1];

function probStrip(curve, tip, label) {
  const n = curve.length;
  const svg = svgEl("svg", { class: "lh-strip big", viewBox: `0 0 ${n * LH_W} ${LH_H}`, role: "img", "aria-label": label });
  curve.forEach((p, i) => {
    const g = svgEl("g");
    g.append(svgEl("title", {}, tip(i, p)), svgEl("rect", { class: "lh-hit", x: i * LH_W, y: 0, width: LH_W, height: LH_H }),
      svgEl("rect", { class: "lh-p", x: i * LH_W + 1, y: 1, width: LH_W - 2, height: LH_H - 2, rx: 1.5, "fill-opacity": (0.06 + 0.94 * p).toFixed(3) }));
    if (CHECK_DAYS.includes(i + 1)) g.append(svgEl("rect", { class: "lh-chk", x: i * LH_W + 0.5, y: 0.5, width: LH_W - 1, height: LH_H - 1, rx: 1.5 }));
    svg.append(g);
  });
  return svg;
}

// 一列：左邊是名稱（可以帶一個小圖示），右邊是色塊
function lhRow(grid, label, strip, icon = null) {
  const lab = document.createElement("span");
  lab.className = "lh-lab";
  if (icon) lab.append(Object.assign(document.createElement("i"), { className: `sw ${icon}` }));
  lab.append(document.createTextNode(label));
  grid.append(lab, strip);
}
function lhAxis(grid, left, right) {
  const axis = document.createElement("div");
  axis.className = "lh-axis";
  axis.append(...[left, right].map((t) => Object.assign(document.createElement("span"), { textContent: t })));
  grid.append(document.createElement("span"), axis);
}
function probLegendItem() {
  const s = document.createElement("span");
  const sw = svgEl("svg", { class: "lh-grad", viewBox: `0 0 ${5 * LH_W} ${LH_H}`, "aria-hidden": "true" });
  [0, 0.25, 0.5, 0.75, 1].forEach((p, i) => sw.append(svgEl("rect", { class: "lh-p", x: i * LH_W + 1, y: 1, width: LH_W - 2, height: LH_H - 2,
    rx: 1.5, "fill-opacity": (0.06 + 0.94 * p).toFixed(3) })));
  s.append(sw, document.createTextNode("換邊的機會：淺 0% → 深 100%"));
  return s;
}
const checkText = (curve) => CHECK_DAYS.map((k) => `第 ${k} 天 ${pct(pAt(curve, k))}`).join("、");
// 從 origin 的趨勢起算，實際第幾個交易日第一次換邊（沒有資料的日子跳過）；沒換是 null。trend 是 lh.trend 的一串 U／D
function firstSwitch(trend, up) {
  const i = [...(trend ?? "")].findIndex((c) => c !== "-" && (c === "U") !== up);
  return i < 0 ? null : i;
}
// 趨勢換了幾次（U／D 一串，沒有資料的日子跳過）
function trendTurns(trend) {
  let prev = null;
  let n = 0;
  for (const c of trend ?? "") {
    if (c === "-") continue;
    if (prev && c !== prev) n += 1;
    prev = c;
  }
  return n;
}

// 每檔線圖下方：過去 30 個交易日的燈號與當時的預測（使用者 2026-12-04 要求保留）、接下來 30 個交易日換邊的機會
function lightHistoryBlock(lh, id, x, ai = null) {
  const seq = lh?.stocks?.[id] ?? lh?.watch?.[id];
  if (!seq) return null;
  const codes = [...seq];
  const known = codes.filter((v) => v !== "-");
  const follow = x?.light_from === "TAIEX";
  const fc = follow ? null : lh.forecast?.stocks?.[id];
  const recons = follow ? (lh.watch_recon ?? lh.recon) : lh.recon;
  const trend = lh.trend?.[id];
  const box = document.createElement("div");
  box.className = "lh-block";
  box.append(Object.assign(document.createElement("p"), {
    className: "small lh-title", textContent: `燈號：過去 ${codes.length} 個交易日每一天說的機會，和接下來 30 個交易日`,
  }));
  const legend = lightLegend(lh, !follow);
  if (!follow) legend.append(probLegendItem());
  box.append(legend);
  // 過去：同一欄只講同一段日子（和大盤的 marketMonths 一樣）。燈號講的那幾天過完了，就和那幾天實際的漲跌上下比：
  // 跟著大盤的 ETF 一塊 5 天；個股一塊 20 天（還沒有滿 20 天的記錄時，先只放每天的漲跌）。換邊機會是 30 個交易日前那天算的，講的就是這 30 天
  box.append(Object.assign(document.createElement("p"), { className: "small lh-sub", textContent: `過去 ${codes.length} 個交易日（已經發生的事）` }));
  const past = document.createElement("div");
  past.className = "lh-rows";
  const moves = lh.moves?.[id];
  const span = follow ? 5 : 20;
  const said = (i) => (i >= 0 && codes[i] !== "-" ? { date: lh.days[i], light: LIGHT_NAME[codes[i]], recon: recons[i] } : null);
  // 大盤燈號講的是漲跌超過 2%，正 2 的 ETF 就是 4%；個股講的是一個月後比現在高還是低
  const blocks = moves ? saidBlocks(lh.days, moves, span, said, follow ? 0.02 * Math.abs(x.light_k ?? 1) : 0.0005) : [];
  if (moves) {
    saidRows(past, codes.length, blocks, "這檔", (cuts) => moveRow(moves, (i) => `${mdDate(lh.days[i])} 這檔當天${moves[i] == null ? "沒有交易" : upDown(moves[i])}`,
      `過去 ${codes.length} 個交易日，這檔每一天的漲跌`, 0.1, cuts));
  }
  const origin = lh.forecast?.origin;
  if (fc?.curve) {
    const up0 = fc.trend > 0;
    lhRow(past, `${mdDate(origin)} 算的換邊機會${lh.forecast.recon ? "（重算）" : ""}`, probStrip(fc.curve,
      (i, p) => `${mdDate(lh.days[i])}（第 ${i + 1} 天）：${mdDate(origin)} 算的「到這天為止換成${otherWay(up0)}趨勢」的機會 ${pct(p)}`,
      `${mdDate(origin)} 算的換邊機會，30 天 ${pct(pAt(fc.curve, 30))}`));
  }
  if (!blocks.length || fc?.curve) lhAxis(past, mdDate(lh.days[0]), mdDate(lh.days[lh.days.length - 1]));
  // 個股第一次能比，是第一個有記錄的晚上再過 20 個交易日
  const start = codes.findIndex((v) => v !== "-");
  const wait = start < 0 ? 0 : start + span - (codes.length - 1);
  box.append(past, Object.assign(document.createElement("p"), { className: "small muted", textContent: [
    moves ? "每天的漲跌：紅＝當天漲、綠＝當天跌，越長越多。" : "",
    blocks.length ? `燈號講的是之後 ${span} 個交易日，所以畫在它講的那幾天上，和同樣那幾天實際的漲跌比。` : "",
    !blocks.length && wait > 0 ? `這檔的燈號從 ${mdDate(lh.days[start])} 起有每天的記錄，講的是一個月（20 個交易日）後，再過 ${wait} 個交易日才有第一個能和實際比的。` : "",
  ].join("") }));

  // 每天晚上說的：講的是那天以後的事，不和當天的漲跌放在一起
  box.append(Object.assign(document.createElement("p"), { className: "small lh-sub",
    textContent: `每天晚上說的燈號：講的是那天以後的${follow ? " 5 個交易日" : "一個月"}，不是那一天` }));
  const nightly = document.createElement("div");
  nightly.className = "lh-rows";
  lhRow(nightly, "哪天晚上說", lightStrip(seq, lh, true, recons));
  lhAxis(nightly, mdDate(lh.days[0]), mdDate(lh.days[lh.days.length - 1]));
  box.append(nightly);
  const ch = lightChanges(seq, { ...lh, recon: recons });
  const turns = trendTurns(trend);
  // 換成照核心 AI 排名的那一天：是換了算法，不是股票變了
  const switched = !follow && ai ? (lh.days[lh.days.length - 1] < ai.from ? lh.days[lh.days.length - 1] : ai.from) : null;
  let text = ch.length
    ? `這 ${codes.length} 個交易日換燈 ${ch.length} 次：`
      + ch.map((v) => `${mdDate(v.date)} ${LIGHT_NAME[v.from]}→${LIGHT_NAME[v.to]}${v.recon ? "（重算）" : v.date === switched ? "（那天起改照核心 AI 的排名算，不是這檔突然變了）" : ""}`).join("、") + "。"
    : known.length ? `這 ${known.length} 個交易日都是${LIGHT_NAME[known[0]]}，沒有換燈。` : "還沒有燈號的記錄。";
  if (!follow && trend) text += turns ? `上漲／下跌趨勢（已經發生的，不是燈號）換了 ${turns} 次。` : "上漲／下跌趨勢（已經發生的，不是燈號）沒有換。";
  if (follow) {
    text += `${id} 跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}，這裡畫的是大盤每一天之後 5 天的機會換成的燈號：`
      + `空心的是用那天以前的資料重新算的（${mdDate(lh.logged_from)} 起有每天的記錄）。ETF 沒有檢驗過換邊的機會，所以不畫預測。`;
  } else {
    if (known.length < codes.length) text += `其中 ${codes.length - known.length} 天沒有資料（空白）。`;
    if (recons.some(Boolean)) {
      text += `空心的是 ${mdDate(lh.logged_from)} 以前的日子：那時還沒有新燈號的每天記錄，${LH_CHECK}。`;
    }
  }
  box.append(Object.assign(document.createElement("p"), { className: "small muted", textContent: text }));
  if (fc?.curve) {
    const up0 = fc.trend > 0;
    const k = firstSwitch(trend, up0);
    box.append(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `預測和實際對照：${mdDate(origin)} 那天${lh.forecast.recon ? "（重算：那時還沒有記錄，用同樣方法、只用當天已經知道的資料）" : ""}算，`
        + `30 個交易日內換成${otherWay(up0)}趨勢的機會 ${pct(pAt(fc.curve, 30))}（${checkText(fc.curve).replace(/、第 30 天 [^、]*$/, "")}）；`
        + (k == null ? "實際 30 個交易日都沒有換。" : `實際第 ${k + 1} 個交易日（${mdDate(lh.days[k])}）就換了。`)
        + "一檔股票一次的結果只是一個例子，準不準要看很多次：2016 年起的檢驗，機會說 59% 的那組實際 59%（有歷史驗證）。",
    }));
  } else if (!follow && origin) {
    box.append(Object.assign(document.createElement("p"), {
      className: "small muted",
      textContent: `${mdDate(origin)} 那天沒有算這檔換邊的機會（不在當時看的股票裡），所以沒有當時的預測可以對照。`,
    }));
  }
  // 接下來：換邊的機會（預測）
  const curve = follow ? null : x?.prob?.turn_curve;
  if (!curve) return box;
  const up = (x?.state ?? 1) > 0;
  box.append(Object.assign(document.createElement("p"), { className: "small lh-sub", textContent: "接下來 30 個交易日（還沒發生）" }));
  const fut = document.createElement("div");
  fut.className = "lh-rows";
  lhRow(fut, "換邊的機會", probStrip(curve,
    (i, p) => `第 ${i + 1} 個交易日：到這天為止換成${otherWay(up)}趨勢的機會 ${pct(p)}${CHECK_DAYS.includes(i + 1) ? "（有歷史驗證）" : ""}`,
    `接下來換邊的機會，30 天 ${pct(pAt(curve, 30))}`));
  lhAxis(fut, "第 1 天", "第 30 個交易日");
  box.append(fut);
  if (curve) {
    box.append(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `預測：到那天為止換成${otherWay(up)}趨勢的機會，${checkText(curve)}`
        + `（${String(x.prob.turn30_label ?? "").startsWith("有歷史驗證") ? "有歷史驗證：檢驗過這四天，中間的日子沒有單獨檢驗" : "僅供參考"}）；`
        + "顏色越深越可能已經換了。第 5、20 天就是上面的一週、一個月的機會。",
    }));
  }
  return box;
}

// 個股燈號頁：每檔過去 30 個交易日的燈號，和 30 個交易日前說的換邊機會對照（預設收起，打開才畫）
function lightHistoryCard(r) {
  const lh = r.light_history;
  if (!lh?.days?.length) return null;
  const seqOf = (x) => lh.stocks?.[x.stock_id] ?? lh.watch?.[x.stock_id];
  const rows = [...r.stocks, ...(r.watch ?? [])].filter((x) => seqOf(x));
  const fcs = lh.forecast?.stocks ?? {};
  const origin = lh.forecast?.origin;
  const box = document.createElement("details");
  box.className = "card lh-card";
  const first = mdDate(lh.days[0]);
  const last = mdDate(lh.days[lh.days.length - 1]);
  box.append(Object.assign(document.createElement("summary"), {
    textContent: `過去 ${lh.days.length} 個交易日每一天的燈號，和當時的預測對照（${first}～${last}）`,
  }));
  let built = false;
  const build = () => {
    if (built || !box.open) return;
    built = true;
    const ch = new Map(rows.map((x) => [x.stock_id, lightChanges(seqOf(x), lh)]));
    const stocks = r.stocks.filter((x) => lh.stocks?.[x.stock_id]);
    const changed = stocks.filter((x) => ch.get(x.stock_id).length).length;
    const turned = stocks.filter((x) => trendTurns(lh.trend?.[x.stock_id])).length;
    box.append(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `這 ${lh.days.length} 個交易日，${stocks.length} 檔裡有 ${changed} 檔換過燈；另外 ${turned} 檔的上漲／下跌趨勢（已經發生的，不是燈號）換過。`,
    }));
    // 預測和實際：30 個交易日前那天說的「30 天內換邊」的機會，和實際有沒有換
    const pairs = stocks.filter((x) => fcs[x.stock_id]?.curve).map((x) => {
      const f = fcs[x.stock_id];
      return { p: pAt(f.curve, 30), hit: firstSwitch(lh.trend?.[x.stock_id], f.trend > 0) != null };
    });
    if (pairs.length) {
      const grp = (ok) => {
        const g = pairs.filter((v) => ok(v.p));
        return `${g.length} 檔換了 ${g.filter((v) => v.hit).length} 檔`;
      };
      const avg = pairs.reduce((a, v) => a + v.p, 0) / pairs.length;
      // 差很多的時候，引用 2016 年起每週全部股票一起比的描述（turn_30.md 結果）
      const gap = pairs.filter((v) => v.hit).length / pairs.length - avg;
      const wk = lh.forecast.weekly;
      const lo = wk?.["多 40 點以上的週，大盤 30 個交易日內最低跌幅"];
      const rare = !wk || Math.abs(gap) < 0.2 ? ""
        : gap > 0
          ? `這段實際比預測多 ${Math.round(gap * 100)} 個百分點，很少見：2016 年起每週把全部股票一起比，多 20 個百分點以上的占 ${pct(wk["實際比預測多 20 點以上"])}，`
            + `多 40 個百分點以上的只有 ${wk["多 40 點以上的週數"]} 週（${pct(wk["實際比預測多 40 點以上"])}），`
            + `都在大盤急跌的時候（${lo ? `30 個交易日內最多跌了 ${pct(-lo[0])}～${pct(-lo[1])}；` : ""}從 ${wk["多 40 點以上的時候"].join("、")}起算的幾週）。`
            + "每檔的機會是一檔一檔算的，大盤急跌、很多股票一起轉向時會說得太低。"
          : `這段實際比預測少 ${Math.round(-gap * 100)} 個百分點：2016 年起每週把全部股票一起比，少 20 個百分點以上的占 ${pct(wk["實際比預測少 20 點以上"])}。`;
      box.append(Object.assign(document.createElement("p"), {
        className: "small",
        textContent: `預測和實際對照：${mdDate(origin)} 那天${lh.forecast.recon ? "（重算）" : ""}算的「30 個交易日內上漲／下跌趨勢會換」，`
          + `${pairs.length} 檔平均 ${pct(avg)}（加起來約 ${Math.round(avg * pairs.length)} 檔）；實際換了 ${pairs.filter((v) => v.hit).length} 檔。`
          + `說 50% 以上的 ${grp((p) => p >= 0.5)}；說不到 20% 的 ${grp((p) => p < 0.2)}。`
          + (stocks.length > pairs.length ? `另外 ${stocks.length - pairs.length} 檔那天沒有預測（不在當時看的股票裡，表上是「—」）。` : "")
          + rare
          + `只看一段時間不算檢驗${rare ? "" : "：同一段時間很多股票會一起漲跌，一起換邊"}；2016 年起的檢驗，機會說 59% 的那組實際 59%（有歷史驗證）。`,
      }));
    }
    box.append(lightLegend(lh), Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "每一格是一個交易日，由舊到新，最右邊是最新的一天；每一格是那一天說的機會換成的燈號："
        + "紅色系畫在上半部、綠色系畫在下半部、灰在中間。"
        + "在電腦上滑過一格會顯示日期和燈號；每檔換燈的日期、當時預測的每一天和接下來 30 天，寫在那一檔線圖的下方。"
        + (lh.recon.some(Boolean)
          ? `空心的是 ${mdDate(lh.logged_from)} 以前的日子：那時還沒有新燈號的每天記錄，${LH_CHECK}；虛線右邊是每天的記錄。` : "")
        + (r.light_ai && lh.days[0] < r.light_ai.from
          ? `${mdDate(r.light_ai.from)} 起個股燈號改照核心 AI 的排名（和名單同一把尺）；以前照線圖比對，那個算法最低只會到灰燈，所以換過去的那一天很多檔會換燈。` : "")
        + "「換邊」說的是上漲／下跌趨勢（已經發生的），不是燈號。這不是投資建議。",
    }));
    const table = document.createElement("table");
    table.className = "stocks lh-table";
    const head = document.createElement("tr");
    for (const [t, cls] of [["代號"], ["名稱"], [`燈號（${first} → ${last}）`], ["換燈幾次", "num"], ["現在"],
      [`${origin ? mdDate(origin) : ""} 說 30 天內換邊`, "num"], ["實際"]]) {
      head.append(Object.assign(document.createElement("th"), { textContent: t, className: cls ?? "" }));
    }
    const thead = document.createElement("thead");
    thead.append(head);
    const body = document.createElement("tbody");
    body.append(...rows.map((x) => {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.className = "lh-cell";
      td.append(lightStrip(seqOf(x), lh, false, lh.watch?.[x.stock_id] && !lh.stocks?.[x.stock_id] ? (lh.watch_recon ?? lh.recon) : lh.recon));
      const f = fcs[x.stock_id];
      const k = f?.curve ? firstSwitch(lh.trend?.[x.stock_id], f.trend > 0) : null;
      tr.append(cell(x.stock_id), cell(x.name), td, cell(String(ch.get(x.stock_id).length), "num lh-n"), cell(lightEl(x)),
        cell(f?.curve ? pct(pAt(f.curve, 30)) : "—", "num lh-p30"),
        cell(!f?.curve ? "—" : k == null ? "沒換" : `換了（${mdDate(lh.days[k])}）`, "lh-act"));
      return tr;
    }));
    table.append(thead, body);
    box.append(table);
  };
  box.addEventListener("toggle", build);
  return box;
}

function chartBody(cc, id, stl) {
  const c = cc.stocks[id];
  const x = lightMap(stl).get(id);
  const now = c.close[c.close.length - 1];
  const sc = c.scenarios.filter((s) => s.p != null);
  const why = rankWhy(x, LIGHT_SIDE[x?.light] < 0 ? "down" : "up");
  // 自選清單的 ETF 有自己的標示（四種走勢只在一般股票上驗證過）
  const verified = String(c.scenario_label ?? cc.scenario_label ?? "").startsWith("有歷史驗證");
  // 灰色範圍是哪一種：AI 核心（一般股票，2026-12-15 起）、風險模型（AI 核心當天沒有算出來時）或 200 種模擬走法（ETF）；各自的檢驗結果
  const aiBand = c.band_source === "AI 核心";
  const riskBand = c.band_source === "風險模型";
  const symBand = aiBand || riskBand;
  const bandVerified = aiBand || String((riskBand ? cc.band_label : cc.range_label) ?? "").startsWith("有歷史驗證");
  const base = cc.scenario_check?.base ?? {};
  const lib = cc.library ?? {};
  // 第一句就說照名單怎麼做（2026-12-26 起；和 AI 對話、今天要做的事同一份）
  const plan = el("div");
  invoke("stock_plan", { id }).then((v) => fill(plan, v.late ? note(v.late) : null, el("p", { className: "today-line", textContent: v.act }))).catch(() => {});
  const out = [plan];
  // 漲跌只寫一個數字：一個月的上漲／下跌機會（和其他分頁、股票清單相同）；四種走勢另外列，不加總
  out.push(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: (x?.prob ? `接下來一個月（20 個交易日）：上漲 ${upCell(x)}、下跌 ${downCell(x)}；`
        + `轉折 ${x.position ? `${comingDir(x.position)} ` : ""}${probCell(x.prob.turn, x.prob.turn_label)}（和其他分頁相同）`
        + `${x.prob.turn5 != null ? `；一週內（5 個交易日）確認轉向的機會 ${probCell(x.prob.turn5, x.prob.turn5_label)}` : ""}`
        + `${x.prob.turn30 != null ? `、30 個交易日內 ${probCell(x.prob.turn30, x.prob.turn30_label)}` : ""}。` : "")
      + (x?.prob?.up30 != null ? `30 個交易日後比現在高／比現在低的機會 ${bothSides(x.prob.up30)}${x.prob.up30_label && x.prob.up30_label !== "有歷史驗證" ? "（僅供參考）" : ""}。` : "")
      + `接下來 30 個交易日的四種走勢：${sc.map((s) => `${s.name} ${pct(s.p)}`).join("、")}`
      + `（${verified ? "有歷史驗證，但每檔差別不大" : "僅供參考"}）。`,
  }));
  // 核心 AI 把這檔排在第幾名、為什麼（2026-12-22 起；上面的上漲、下跌機會和燈號就是照這個名次換算的）
  if (aiLight(x)) {
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `核心 AI 和同一天其他股票比，這檔排第 ${x.prob.up_rank} 名（共 ${x.prob.up_n} 檔，第 1 名最看好）；上漲、下跌的機會和燈號（${x.light ?? "—"}）都照這個名次換算。`,
    }));
    if (why) out.push(fold("為什麼排在這裡", el("p", { className: "muted small", textContent: `${why}。${WHY_NOTE}` })));
  }
  if (c.mirror_of) {
    const m = c.mirror_of;
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `${id} 每天和 ${m.stock_id} ${m.name} 反方向走，一個月後兩檔幾乎不會一起漲（2016 年起約 1%）。`
        + `所以未來的範圍、四種走勢和漲跌的機會，都是用 ${m.stock_id} 的模型反過來算的。`
        + (x?.light_from && x.light_from !== "TAIEX"
          ? `燈號、確認轉向的價位和轉折的機會也照 ${x.light_from} 反過來：${x.light_from} 確認轉向時，${id} 就確認反方向的轉向。` : ""),
    }));
  }
  // 跟著大盤燈號走的 ETF（2026-12-03 起）：確認價位和轉折的機會是大盤燈號換算的，漲跌的機會仍是這檔自己的
  if (x?.light_from === "TAIEX") {
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `${id} 的燈號、確認轉向的價位和轉折的機會跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}：`
        + `加權指數漲（跌）到大盤燈號轉向的價位時，${id} 大約會在這個價格，燈號就跟著轉向；轉折的機會用大盤的（僅供參考）。`
        + (c.mirror_of ? "" : `四種走勢和漲跌的機會仍是用 ${id} 自己的走勢算的。`),
    }));
  }
  out.push(toFuture(compareSvg(c, id, x)));
  out.push(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: `30 個交易日後的價格（${aiBand ? "AI 核心的範圍" : riskBand ? "風險模型的範圍" : "模型的範圍"}，${bandVerified ? "有歷史驗證" : "僅供參考"}）：`
      + `一半的機會在 ${priceFmt(c.band.q25[30])}–${priceFmt(c.band.q75[30])} 之間（深色），`
      + `八成的機會在 ${priceFmt(c.band.q10[30])}–${priceFmt(c.band.q90[30])} 之間（淺色）；現在 ${priceFmt(now)}。`
      + (symBand ? "範圍以現在價格為中心、上下對稱，不猜漲跌；漲跌請看上面的上漲、下跌機會。" : ""),
  }));
  const fd = futureDash(c, x);
  if (fd) {
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `虛線走勢（接下來 ${fd.last} 個交易日，照最像的 200 張線圖之後的走勢畫）：`
        + `紅色上漲虛線到 ${priceFmt(fd.upAt)}（${chg1(fd.upAt / fd.now - 1)}）、綠色下跌虛線到 ${priceFmt(fd.downAt)}（${chg1(fd.downAt / fd.now - 1)}）；`
        + "每一天，上漲虛線上面、下跌虛線下面各有四分之一的例子，中間是一半。"
        + `一個月後漲的機會 ${pct(fd.up)}、跌的機會 ${pctRest(fd.up)}（${fd.chanceOk ? "有歷史驗證" : "僅供參考"}），線越粗機會越高。`
        + `虛線的位置只當參考：${DASH_CHECK}；終點不是目標價。`,
    }));
  }
  const legend = document.createElement("div");
  legend.className = "cc-legend";
  for (const [cls, t] of [["now", "這檔股票最近 60 個交易日"],
    ["dash-up", "上漲虛線：最像的 200 張走得比較好的那一邊，越粗漲的機會越高"], ["dash-down", "下跌虛線：走得比較差的那一邊，越粗跌的機會越高"],
    ["band", `灰色範圍（${aiBand ? "AI 核心" : riskBand ? "風險模型" : "模型"}）：深色是一半的機會，淺色是八成`],
    ...(c.confirm ? [["confirm", "確認轉向的價位"]] : [])]) {
    const item = document.createElement("span");
    item.append(Object.assign(document.createElement("i"), { className: `sw ${cls}` }), document.createTextNode(t));
    legend.append(item);
  }
  out.push(legend);
  // 這一檔過去 30 個交易日的燈號（使用者要求放在線圖下方；已經發生的事）
  const lhb = lightHistoryBlock(stl?.light_history, id, x, stl?.light_ai);
  if (lhb) out.push(lhb);
  out.push(simpleTable([["走勢"], ["怎麼走"], ["接下來 30 個交易日的機率", "num"], ["平常一檔股票", "num"]],
    sc.map((s) => [[s.name], [SCEN_PLAIN[s.name]], [`${pct(s.p)}${verified ? "" : "（僅供參考）"}`, "num"], [pct(base[s.name]), "num"]])));
  const bc = cc.band_check ?? {};
  const scc = cc.scenario_check ?? {};
  out.push(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: `機會怎麼算：模型把這檔股票最近 60 個交易日的走勢，和 ${lib.from ? lib.from.slice(0, 4) : "2012"} 年以來 ${fmtNum(lib.stocks ?? 0)} 檔股票、`
      + `${fmtNum(lib.count ?? 0)} 張過去的線圖比，找最像的 200 張（離確認轉向的價位也要差不多遠），數它們之後漲、跌的比例，再用 2016–2020 年校正成機會。`
      + "頁面只放算出來的機會和範圍，不畫那些過去的走勢（2026-12-09 起，你要求未來的資訊不放過去的資訊）。"
      + `四種走勢的機率${verified ? `有歷史驗證：2021 年起，預測和實際的差距都在 ${Math.ceil((scc.max_gap ?? 0.05) * 100)} 個百分點以內，比只用平常的比例準一點`
        : c.scenario_label ? "只在一般股票上驗證過，這檔僅供參考" : "沒有通過歷史驗證，僅供參考"}`
      + (scc.ranges ? `；但每檔差別不大：${Object.entries(scc.ranges).map(([k, [a, b]]) => `${k} ${pct(a)}–${pct(b)}`).join("、")}。` : "。")
      + "四種走勢是各自校正的，數字偏向平均，不要加起來看漲跌（例如一路漲＋先漲後跌）；漲跌請看一個月的上漲、下跌機會，"
      + "它們對第 15 天比現在高或低也準（2021 年起驗證，差距在 3 個百分點以內）。"
      + (aiBand
        ? "灰色範圍有歷史驗證：用 AI 核心（風險模型加上神經網路的修正）預測這檔接下來的漲跌幅度，以現在價格為中心上下對稱畫出，不猜方向。"
          + `${AI_BAND_CHECK}；${AI_BAND_STRESS}。`
        : riskBand
        ? `灰色範圍${bandVerified ? "有歷史驗證" : "僅供參考"}：用風險模型預測這檔接下來的漲跌幅度，以現在價格為中心上下對稱畫出，不猜方向。`
          + `2021 年起，第 30 天實際有 ${pct(bc["30"]?.["中間一半"])} 落在深色範圍內（應該是 50%）、${pct(bc["30"]?.["八成"])} 落在淺色範圍內（應該是 80%），`
          + "第 10、20 天也差不多；超出範圍時，往上超出的比往下多一點（這幾年股票多半上漲）。"
        : "灰色範圍僅供參考：這檔沒有風險模型，用最像的 200 張之後的漲跌換算的範圍（只在一般股票上檢驗過，大小大致對，但沒有通過分組的檢驗）。"
          // ml/etf_band_check.py（docs/preregistration/chart_compare.md 2026-12-03 補充）：3 檔都沒通過
          + "也試過用大盤的風險模型換算 ETF 的範圍，但範圍太窄：該涵蓋八成的，2021 年起只涵蓋約七成，沒有通過檢驗。")
      + "價格是還原除權息後的價格。這是模型的判斷與機率，不是投資建議。",
  }));
  return out;
}

// 線圖下方：這檔股票的權證（ml/warrants.py；使用者 2026-12-03 要求，同一天要求每檔股票的權證都要查得到）。
// 1. 還在交易的檔數、各種不符合條件的檔數（by_stock）；2. 符合條件的認購、認售各前 5 名（directional.each，算法和「權證組合」分頁的
// 方向型名單相同：今天用賣價買、放 15 個交易日後用買價賣，權證的貴度不變；2026-12-04 起都不猜方向，之前用方向模型）；
// 3. 全部權證的清單（warrant_list，打開才讀，一次一檔）
const moneyText = (m) => (Math.abs(m) < 0.005 ? "價平" : `${m > 0 ? "價內" : "價外"} ${pct(Math.abs(m))}`);
const nf = (n) => fmtNum(Number(n));
const WARRANT_LIQ = ["unknown", "quote", "spread", "volume", "cheap", "unsteady", "iv"]; // 太少人買賣、沒有好好掛價（清單裡分開列）
function warrantCountText(b, reasons) {
  const n = (k) => b.counts?.[k] ?? 0;
  const parts = [[reasons.days ?? "快到期", n("days")], [reasons.money ?? "價內外太多", n("money")],
    ["太少人買賣、沒有好好掛價或估不出價格", WARRANT_LIQ.reduce((s, k) => s + n(k), 0)], ["牛熊證等其他類型", n("kind")], ["資料不完整", n("data")],
    ["剛發行、還沒開始交易", n("listing")]]
    .filter(([, v]) => v > 0).map(([t, v]) => `${t}${t.endsWith("）") ? "" : " "}${nf(v)} 檔`);
  return `還在交易的有 ${nf(b.total)} 檔（認購 ${nf(b.calls)}、認售 ${nf(b.puts)}），符合條件的 ${nf(n("ok"))} 檔`
    + (parts.length ? `；其他的不符合：${parts.join("、")}` : "") + "。";
}

function warrantListBody(r, reasons, preset = "") {
  const small = (t) => Object.assign(document.createElement("p"), { className: "muted small", textContent: t });
  if (!r?.rows) return [small("還沒有權證清單：等今晚的每日更新跑完就會出現。")];
  // 每列：代號、名稱、認購（1）／認售（0）、履約價、最後交易日、價內外、買價、賣價、成交張數、原因、成交價、估計（1：買賣價是估的）
  // （crates/app/src/warrantjob/lists.rs 的 LIST_FIELDS）
  const groups = new Map(Object.keys(reasons).map((k) => [k, []]));
  for (const row of r.rows) {
    if (!groups.has(row[9])) groups.set(row[9], []);
    groups.get(row[9]).push(row);
  }
  const search = Object.assign(document.createElement("input"), { type: "search", placeholder: "搜尋權證代號或名稱，例如 043363", value: preset });
  search.setAttribute("aria-label", "搜尋這檔股票的權證");
  const holder = document.createElement("div");
  const fix = (v, est) => about({ est }, v);
  // 預設打開的一組：符合條件的；名單範圍以外的標的沒有，打開「只列出」的那一組（2026-12-15 起清單有全部標的）
  const first = groups.get("ok")?.length ? "ok" : groups.get("other")?.length ? "other" : null;
  const draw = () => {
    const q = search.value.trim();
    const parts = [];
    for (const [k, rows] of groups) {
      const hit = q ? rows.filter((x) => x[0].includes(q) || x[1].includes(q)) : rows;
      if (!hit.length) continue;
      const g = document.createElement("details");
      g.open = Boolean(q) || k === first;
      g.append(Object.assign(document.createElement("summary"), { textContent: `${reasons[k] ?? k}：${nf(hit.length)} 檔` }),
        simpleTable([["權證"], ["類型"], ["履約價", "num"], ["價內外", "num"], ["最後交易日"], ["買價", "num"], ["賣價", "num"], ["成交價", "num"],
          ["成交（張）", "num"]],
          hit.map((x) => [[`${x[0]} ${x[1]}`], [x[2] ? "認購" : "認售"], [priceFmt(x[3]), "num"], [x[5] == null ? "—" : moneyText(x[5]), "num"],
            [x[4]], [fix(x[6], x[11]), "num"], [fix(x[7], x[11]), "num"], [fix(x[10]), "num"], [x[8] == null ? "—" : nf(x[8]), "num"]])));
      parts.push(g);
    }
    holder.replaceChildren(...(parts.length ? parts
      : [small(`這檔股票還在交易的權證裡找不到「${q}」：可能已經到期、標的不是這檔，或是資料日期之後才上市。`)]));
  };
  search.addEventListener("input", draw);
  draw();
  return [small(`資料日期 ${r.as_of ?? "—"}，來源是證交所、櫃買中心的權證資料。每檔只寫第一個不符合的條件（照分組的順序檢查）。`
    + `上櫃權證（代號 7 開頭）的買價、賣價、成交價、張數是那天收盤的${r.otc_quotes === false ? "，但這次沒有抓到（下一次每日更新會補上）" : ""}；`
    + `上市權證（代號 0 開頭）的買價、賣價是估計的（寫「約」），成交價是一天的平均、和張數一樣是${r.traded_on ? ` ${mdDate(r.traded_on)} ` : "前一個交易日"}的。`
    + "「—」表示沒有人掛單、那天沒有成交，或沒有估（快到期、離現在的股價太遠、標的不在名單範圍的不估）。"), search, holder];
}

// 查權證（使用者 2026-12-15 要求「重新查詢完整的權証資料，好像很多權証都不存在」）：清單從這天起有全部標的
// （上市櫃股票、ETF、臺股指數）的權證；輸入股票代號、名稱或權證代號，列出那個標的全部還在交易的權證（伺服器 warrant_list 找）。
// 只建一次，資料更新重畫分頁時沿用（打到一半的字不會不見）
let warrantLookupEl = null;
function warrantLookupCard() {
  if (warrantLookupEl) return warrantLookupEl;
  const para = (t, cls = "muted small") => Object.assign(document.createElement("p"), { className: cls, textContent: t });
  const card = document.createElement("div");
  card.className = "card";
  const form = document.createElement("form");
  form.className = "hold-form";
  const input = Object.assign(document.createElement("input"), { type: "search", className: "grow", placeholder: "例如 2330、宜鼎、IX0001、043363" });
  input.setAttribute("aria-label", "查權證：股票代號、名稱或權證代號");
  const out = document.createElement("div");
  const run = async (q) => {
    if (!q) return;
    out.replaceChildren(para("查詢中…"));
    try {
      const r = await invoke("warrant_list", { id: q });
      if (!r?.rows) {
        out.replaceChildren(para("還沒有權證清單：等今晚的每日更新跑完就會出現。"));
      } else if (!r.stock_id && r.candidates?.length) {
        const pick = para(`「${q}」對到好幾個標的，選一個：`, "small");
        for (const [id, name] of r.candidates) {
          const b = Object.assign(document.createElement("button"), { type: "button", textContent: `${id} ${name}` });
          b.addEventListener("click", () => {
            input.value = id;
            run(id);
          });
          pick.append(" ", b);
        }
        out.replaceChildren(pick);
      } else if (!r.stock_id) {
        out.replaceChildren(para(`找不到「${q}」：可能代號或名稱打錯、已經到期，或是 ${r.as_of ?? "資料日期"} 之後才發行的權證。`));
      } else {
        const h = Object.assign(document.createElement("h3"), {
          textContent: `${r.stock_id}${r.name ? ` ${r.name}` : ""}：還在交易的權證 ${nf(r.rows.length)} 檔${r.match ? `（${r.match} 是這個標的的權證）` : ""}`,
        });
        out.replaceChildren(h, ...warrantListBody(r, r.reasons ?? {}, r.match ?? ""));
      }
    } catch (err) {
      out.replaceChildren(para(`查不到：${err}`));
    }
  };
  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    run(input.value.trim());
  });
  form.append(input, Object.assign(document.createElement("button"), { type: "submit", className: "primary", textContent: "查詢" }));
  card.append(Object.assign(document.createElement("h2"), { textContent: "查權證：所有還在交易的權證" }),
    para("輸入股票代號或名稱（例如 2330、宜鼎、IX0001 臺股指數），或權證代號（例如 043363），列出那個標的全部還在交易的權證，"
      + "包括剛發行、還沒開始交易的。上櫃的價格是那天收盤的，上市的買賣價是估計的（寫「約」）。系統每天看的股票以外的標的只列出，不算可行機率。"),
    form, out);
  warrantLookupEl = card;
  return card;
}

// 全部權證的清單：打開才向伺服器要這一檔（大型權證股有上千檔）
function warrantList(id, reasons, total) {
  const det = document.createElement("details");
  det.className = "wlist";
  det.append(Object.assign(document.createElement("summary"), { textContent: `全部 ${nf(total)} 檔權證的清單（照原因分組，可以搜尋代號或名稱）` }));
  let loaded = false;
  det.addEventListener("toggle", async () => {
    if (!det.open || loaded) return;
    loaded = true;
    const wait = Object.assign(document.createElement("p"), { className: "muted small", textContent: "讀取中…" });
    det.append(wait);
    try {
      const r = await invoke("warrant_list", { id });
      wait.replaceWith(...warrantListBody(r, { ...reasons, ...(r?.reasons ?? {}) }));
    } catch (err) {
      wait.textContent = `讀不到權證清單：${err}`;
      loaded = false;
    }
  });
  return det;
}

function stockWarrants(wt, id, x) {
  const para = (t, cls = "muted small") => Object.assign(document.createElement("p"), { className: cls, textContent: t });
  const horizon = wt?.horizon ?? 15;
  const b = wt?.by_stock?.[id];
  const name = x?.name ?? b?.name ?? "";
  const out = [Object.assign(document.createElement("h2"), {
    textContent: `${id}${name ? ` ${name}` : ""} 的權證${wt?.as_of ? `（${wt.as_of} 收盤）` : ""}`,
  })];
  const e = wt?.directional?.each?.[id];
  const reasons = wt?.reasons ?? {};
  if (!wt?.by_stock) {
    out.push(para("全部權證的檔數和清單：等今晚的每日更新跑完就會出現。", "small"));
  } else if (!b?.total) {
    out.push(para(`目前沒有以這檔為標的、還在交易的權證（證交所、櫃買中心的資料，${wt.as_of ?? ""}）。`, "small"));
    return out;
  } else {
    out.push(para(warrantCountText(b, reasons), "small"));
  }
  if (e) {
    const table = (legs) => simpleTable([["#", "num"], ["權證"], ["履約價", "num"], ["價內外", "num"], ["到期"], ["買進價", "num"],
      ["價格裡的漲跌幅度", "num"], ["成交（張）", "num"], ["可行機率", "num"], ["單次賺錢的機會", "num"], ["平均報酬", "num"]],
    legs.map((l, k) => [[String(k + 1), "num"], [`${l.code} ${l.name}`], [priceFmt(l.strike), "num"], [moneyText(l.moneyness), "num"],
      [l.last_day], [askText(l), "num"], [pct(l.iv_ask), "num"], [fmtNum(Math.round(l.volume)), "num"],
      [pct(l.feasibility), "num"], [pct(l.p_win), "num"], [signedPct(l.mean), "num"]]));
    for (const [nm, legs, n] of [["認購（股價漲才會賺）", e.calls, e.n_calls], ["認售（股價跌才會賺）", e.puts, e.n_puts]]) {
      out.push(Object.assign(document.createElement("h3"), {
        textContent: `${nm}：符合條件的 ${n} 檔中，可行機率最高的 ${legs.length} 檔（放 ${horizon} 個交易日）`,
      }));
      out.push(legs.length ? table(legs) : para("沒有符合條件的權證。", "small"));
    }
    const side = LIGHT_SIDE[x?.light];
    const base = wt.directional.base_beat;
    const inList = [...(wt.directional.top ?? []), ...(byAi(wt.directional) ? wt.directional.kept ?? [] : [])].find((c) => c.stock_id === id);
    const aiRank = byAi(wt.directional) ? wt.directional.ranks?.[id] : null;
    const view = byAi(wt.directional)
      ? "權證的漲跌只照這檔平常的漲跌幅度推算，不押會漲還是會跌"
        + (aiRank ? `；核心 AI 和同一天其他股票比，這檔排第 ${aiRank} 名（共 ${wt.directional.rank_n} 檔，第 1 名最看好），`
          + (inList ? `在${inList.side === "看多" ? "看好名單上（買認購；也是操作建議的做多）" : "不看好名單上（買認售；也是操作建議的做空）"}`
            + (inList.kept ? `，是續看的（${listedText(inList)}，還在${edgeOf(inList.side === "看多", wt.directional.keep)}，先不用換）` : "") : "不在看好或不看好的名單裡"
            + (putRefs(wt.directional)?.some((c) => c.stock_id === id) ? "，列在不看好名單旁邊的參考裡（燈號是綠色系、買得到認售權證）" : ""))
          : `；核心 AI 沒有排這檔${wt.directional.left_out?.[id] ? `（${wt.directional.left_out[id]}）` : wt.directional.range ? `（不在成交金額前 ${wt.directional.range} 名裡）` : "（不在選股範圍）"}`)
      : wt.directional.rule === "方向機率" || wt.directional.rule === "虛線"
      ? "權證的漲跌只照這檔平常的漲跌幅度推算，不押會漲還是會跌"
        + (e.p_up == null ? "" : `；一個月後比現在高的機會 ${pct(e.p_up)}、比現在低 ${pctRest(e.p_up)}（方向機率，有歷史驗證）`)
        + (inList ? `；這檔在方向型名單上（${inList.side === "看多" ? "看好，買認購；也是操作建議的做多" : "不看好，買認售；也是操作建議的做空"}）` : "")
      : e.side == null
      ? "這檔不在方向模型裡：權證的漲跌只照這檔平常的漲跌幅度推算，不猜會漲還是會跌"
      : `方向模型現在${e.side === "看多" ? "看好" : "不看好"}這檔（一個月跑贏大盤的機會 ${pct(e.side === "看多" ? e.p_dir : 1 - e.p_dir)}、跑輸 ${pctRest(e.side === "看多" ? e.p_dir : 1 - e.p_dir)}`
        + `${base == null ? "" : `，平常 ${pct(base)}、${pctRest(base)}`}；模型猜方向的能力很弱），權證的漲跌是照這個推算的`;
    out.push(para(view + (side == null ? "" : side === 0 ? `；燈號是${lightOf(x)}（和平常差不多）${byAi(wt.directional) ? "" : "，方向型名單兩邊都不挑灰燈"}`
      : `；燈號是${lightOf(x)}（${side > 0 ? "上漲" : "下跌"}的機會比平常高），和燈號同方向的是${side > 0 ? "認購" : "認售"}`) + "。"
      + `模型預估這檔一年的漲跌幅度約 ${pct(e.pred_vol)}：權證價格裡的漲跌幅度比它大，代表偏貴；認售通常比認購貴，可行機率通常比較低。`));
    out.push(para(`可行機率 = 一直這樣買、放 ${horizon} 個交易日後賣掉，長期會賺錢的機率（不押方向，只看權證本身貴不貴，只供參考；權證貴不貴不影響名單，你要求的）。單次賺錢的機會和平均報酬是做一次的結果。`
      + "價格裡的漲跌幅度 = 照權證現在的賣價反推，市場算進去的一年漲跌幅度；買進價是收盤時一單位權證的賣價（元；一張是 1,000 單位）。" + estText(wt)
      + `算法和「權證」分頁收起來的「完整的數字」相同（這檔如果在那份名單上，名單上的權證就是這裡那一邊的第一名）：假設今天用賣價買、${horizon} 個交易日後用買價賣，`
      + "權證的貴度不變，沒算手續費。這些是模型推算的數字，沒有驗證過，僅供參考；不是投資建議。"));
  } else if (b?.total) {
    out.push(para(b.model === false
      ? "這檔沒有風險模型（ETF 沒有），不計算可行機率；符合條件的權證列在下面的清單裡。"
      : "沒有符合條件的權證可以算可行機率。", "small"));
  }
  if (b?.total) out.push(warrantList(id, reasons, b.total));
  return out;
}

function chartCard(cc, stl, wt = null) {
  const ids = Object.keys(cc?.stocks ?? {}).sort();
  if (!ids.length) return null;
  const lights = lightMap(stl);
  let held = [];
  let pick = null;
  let sort = null;
  try {
    held = parseHoldings(localStorage.getItem(HOLDINGS_KEY) ?? "").filter((id) => cc.stocks[id]);
    pick = localStorage.getItem(CHART_KEY);
    sort = localStorage.getItem(CHART_SORT_KEY);
  } catch (_) {
    /* 讀不到時用預設 */
  }
  if (!cc.stocks[pick]) pick = held[0] ?? (cc.stocks["2330"] ? "2330" : ids[0]);
  const card = document.createElement("div");
  card.className = "card cc";
  const head = document.createElement("div");
  head.className = "row-between";
  head.append(Object.assign(document.createElement("h2"), { textContent: `接下來 30 個交易日的機會與範圍（資料到 ${cc.as_of}）` }));
  const sortSel = document.createElement("select");
  sortSel.setAttribute("aria-label", "股票清單的排序");
  for (const [k, t] of Object.entries(CHART_SORTS)) sortSel.append(Object.assign(document.createElement("option"), { value: k, textContent: t }));
  sortSel.value = CHART_SORTS[sort] ? sort : "code";
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", "選擇股票");
  const hint = Object.assign(document.createElement("p"), { className: "muted small" });
  // 依排序方式重排清單（選中的股票不變）；有持股時，持股另成一組放最上面，下面是全部股票
  const fill = () => {
    const by = sortSel.value;
    // 機會只有幾個等級，很多檔一樣：照核心 AI 排名的（2026-12-22 起）一樣時照名次；照線圖比對的照代號，
    // 不用校正前的比例細分，因為驗證時那些差別不成立
    const d30 = by === "up30" || by === "down30";
    const downSide = by === "down" || by === "down30";
    hint.hidden = by === "code";
    hint.textContent = by === "code" ? ""
      : `${d30 ? "30 個交易日" : "一個月（20 個交易日）"}後比現在${downSide ? "低" : "高"}的機會，和其他分頁相同（有歷史驗證）；`
        + `只分幾個等級，很多檔一樣，一樣的照${lightByRank(stl) ? "核心 AI 的名次" : "股票代號"}排。`;
    const p = (id) => {
      const pr = lights.get(id)?.prob;
      const v = d30 ? pr?.up30 : pr?.up;
      return v == null ? null : downSide ? 1 - v : v;
    };
    // 沒有數字的排最後；一樣的照核心 AI 的名次，再照股票代號
    const rk = (id) => (lights.get(id)?.prob?.up_rank ?? 0) * (downSide ? -1 : 1);
    const sorted = (list) => (by === "code" ? [...list]
      : [...list].sort((a, b) => (p(b) ?? -Infinity) - (p(a) ?? -Infinity) || rk(a) - rk(b) || a.localeCompare(b)));
    const opt = (id) => {
      const x = lights.get(id);
      const v = p(id);
      const extra = by === "code" || !x ? ""
        : d30 ? (v == null ? "" : `　30 天後${downSide ? "下跌" : "上漲"} ${pct(v)}`)
        : `　${by === "up" ? `上漲 ${upCell(x)}` : `下跌 ${downCell(x)}`}`;
      return Object.assign(document.createElement("option"), { value: id, textContent: `${id} ${cc.stocks[id].name}${extra}` });
    };
    const group = (label, list) => {
      const g = document.createElement("optgroup");
      g.label = label;
      g.append(...sorted(list).map(opt));
      return g;
    };
    const keep = sel.value || pick;
    sel.replaceChildren(...(held.length ? [group("我的持股", held), group("全部股票", ids)] : sorted(ids).map(opt)));
    sel.value = keep;
  };
  fill();
  sortSel.addEventListener("change", () => {
    fill();
    try {
      localStorage.setItem(CHART_SORT_KEY, sortSel.value);
    } catch (_) {
      /* 記不住排序也沒關係 */
    }
  });
  const controls = document.createElement("div");
  controls.className = "cc-controls";
  controls.append(sortSel, sel);
  head.append(controls);
  const body = document.createElement("div");
  const render = () => {
    body.replaceChildren(...chartBody(cc, sel.value, stl));
    try {
      localStorage.setItem(CHART_KEY, sel.value);
    } catch (_) {
      /* 記不住選擇也沒關係 */
    }
  };
  // 線圖下方另一個區塊：這檔的認購、認售權證各前 5 名，跟著選的股票換
  const wcard = document.createElement("div");
  wcard.className = "card";
  const renderAll = () => {
    render();
    wcard.replaceChildren(...stockWarrants(wt, sel.value, lights.get(sel.value) ?? { name: cc.stocks[sel.value]?.name }));
  };
  sel.addEventListener("change", renderAll);
  renderAll();
  card.append(head, hint, body);
  return [card, wcard];
}

// ---------------------------------------------------------------- 個股拐點燈號

async function loadStockLights() {
  const [r, cc, wt] = await Promise.all([load("stock_turning"), load("chart_compare").catch(() => ({})),
    load("warrants").catch(() => null)]);
  const key = changed("stocklights", [r, cc, wt]);
  if (!key) return;
  if (!r?.stocks?.length) {
    $("stocklights-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有個股燈號：等今晚的每日更新跑完就會出現。",
    }));
    return;
  }
  $("stocklights-asof").textContent = `資料到 ${r.as_of}；共 ${r.universe} 檔`;
  const cards = [];
  // 接下來 30 個交易日的機會與範圍（選一檔股票看）
  const chart = chartCard(cc, r, wt);
  if (chart) cards.push(...chart);
  // 今天各燈號的股數
  const sum = document.createElement("div");
  sum.className = "card";
  sum.append(Object.assign(document.createElement("h2"), { textContent: `今天各燈號的股數（${r.as_of}）` }));
  sum.append(countsTable(r.counts), Object.assign(document.createElement("p"), { className: "muted small", textContent: countsNote(r) }));
  cards.push(sum);
  // 一週內可能確認轉向的股票（使用者 2026-12-03 要求從一個月改成一週；docs/preregistration/turn_week.md）
  const near = nearTurn(r.stocks);
  cards.push(summaryCard(`一週內可能確認轉向的股票（機會 ${pct(TURN_P)} 以上：可能${dirCount(near.map((v) => v.x.position))}）`, [
    near.length
      ? simpleTable([["代號"], ["名稱"], ["接下來：可能的轉向"], ["核心 AI 名次", "num"], ["接下來一週：轉折（確認轉向）", "num"], ["接下來一個月：轉折（確認轉向）", "num"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], [BEAT_TH, "num"], ["接下來：燈號（和平常比）"],
        ["現在：價格"], ["現在：要到多少才確認"], ["現在：還差", "num"]],
        near.map(({ x, gap }) => [[x.stock_id], [x.name], [comingDir(x.position)], [rankCell(x, wt), "num"], [probCell(x.prob.turn5, x.prob.turn5_label), "num"],
          [probCell(x.prob.turn, x.prob.turn_label), "num"], [upCell(x), "num"], [downCell(x), "num"],
          [beatCell(x.prob.beat), "num"],
          [lightEl(x)], [priceFmt(x.position.latest)], [nearTarget(x.position)], [pct(gap, 1), "num"]]))
      : Object.assign(document.createElement("p"), {
        className: "muted",
        textContent: `今天沒有股票一週內確認轉向的機會達到 ${pct(TURN_P)}（2021 年起平均每天約 2 檔，很多天是 0 檔）。每檔一週、一個月的機會在下面的表裡。`,
      }),
    Object.assign(document.createElement("p"), { className: "muted small", textContent: near.length ? RANK_NOTE + nearNote(r) : nearNote(r) }),
  ]));
  // 每檔股票：燈號與現在的位置
  const position = (x) => (x.position ? swingSentence({
    fromHigh: x.position.from_high, pivotDate: x.position.pivot_date, pivotPrice: x.position.pivot_price,
    extDate: x.position.ext_date, extPrice: x.position.ext_price, latest: x.position.latest, confirm: x.position.confirm,
    retDate: x.position.ret_date, retPrice: x.position.ret_price, retDays: x.position.ret_days,
  }, r.as_of) : "—");
  cards.push(summaryCard("每檔股票：上漲、下跌、轉折的機會與現在的位置", [
    simpleTable([["代號"], ["名稱"], ["接下來：燈號（和平常比）"], [`接下來：${DASH_TH}`], ["接下來一個月：轉折（確認轉向）"], ["接下來一週：轉折（確認轉向）", "num"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], [BEAT_TH, "num"], ["現在：位置與確認價位"]],
      r.stocks.map((x) => [[x.stock_id], [x.name], [lightEl(x)], [dashCell(cc, x.stock_id, x)], [turnCell(x)], [turn5Cell(x), "num"], [upCell(x), "num"], [downCell(x), "num"], [beatCell(x.prob?.beat), "num"],
        [position(x)]])),
    Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "價格是還原除權息後的價格（和看盤軟體的「還原股價」一樣），所以過去的最高、最低價可能和當時的報價不同。"
        + "每檔股票要漲跌多少才算轉向，依它平常的漲跌幅度而定（至少 10%）。",
    }),
  ]));
  // 每檔過去 30 個交易日的燈號（使用者 2026-12-04 要求；已經發生的事，預設收起）
  const lhc = lightHistoryCard(r);
  if (lhc) cards.push(lhc);
  // 短期反彈（5 天大跌之後）、漲多拉回（5 天大漲之後）：兩邊同一套規則、同一種寫法
  const shortCard = (rb, up) => {
    if (!rb?.validation) return;
    const vv = rb.validation;
    const [name, moved, win, lose] = up ? ["漲多拉回", "漲", "跑輸", "跑贏"] : ["短期反彈", "跌", "跑贏", "跑輸"];
    const ex = vv["平均超額"];
    const says = `規則：5 天內${moved}超過正常幅度 2 倍的股票裡，挑之後 5 天最可能${win}大盤的 10 檔。2021 年起照這樣挑：之後 5 天平均比大盤${moreLess(up ? -ex : ex)}、`
      + `${win}大盤的比例 ${pct(vv["命中率"])}、${lose} ${pctRest(vv["命中率"])}（平常 ${pct(rb.base)}、${pctRest(rb.base)}），不是運氣的把握 ${pct(vv["可行機率"])}（要 80% 才算通過）；`
      + `扣掉股票期貨的交易成本 0.3% 後剩 ${signedPct(vv["扣成本 0.3%"])}。`;
    const note = (textContent) => Object.assign(document.createElement("p"), { className: "muted small", textContent });
    if (!rb.adopted) {
      cards.push(summaryCard(`${name}名單（看 5 個交易日；考過，沒有通過，不列名單）`, [note(says)]));
      return;
    }
    const cell = (p) => (up ? beatCell(1 - p) : beatCell(p));
    const body = rb.list?.length
      ? simpleTable([["代號"], ["名稱"], [`5 天${moved}了正常幅度的幾倍`, "num"], ["5 天內跑贏／跑輸大盤的機會", "num"]],
        rb.list.map((x) => [[x.stock_id], [x.name], [Math.abs(x.z5).toFixed(1), "num"], [cell(x.p), "num"]]))
      : Object.assign(document.createElement("p"), { className: "muted", textContent: `今天（${rb.as_of}）沒有股票在 5 天內${moved}超過正常幅度的 2 倍。` });
    cards.push(summaryCard(`${name}名單（看 5 個交易日；勉強通過，紙上交易確認中）`, [body, note(says)]));
  };
  shortCard(r.rebound, false);
  shortCard(r.pullback, true);
  // 價量型態挑的名單（沒有用，只供參考）
  const v = r.validation ?? {};
  const listTable = (title, xs, key) => {
    const vv = v[key] ?? {};
    const ex = vv["平均 20 日超額（月平均）"];
    const box = document.createElement("div");
    box.append(Object.assign(document.createElement("h3"), {
      textContent: `${title}（${vv["成立"] ? "有用" : "沒有用"}：2021 年起，之後一個月平均比大盤${ex == null ? "—" : moreLess(ex)}）`,
    }));
    box.append(simpleTable([["代號"], ["名稱"], ["機會", "num"]], xs.map((x) => [[x.stock_id], [x.name], [pct(x.p), "num"]])));
    return box;
  };
  const grid = document.createElement("div");
  grid.className = "grid2";
  grid.append(listTable("可能在低點的股票", r.low ?? [], "低檔區名單"), listTable("可能在高點的股票", r.high ?? [], "高檔區名單"));
  cards.push(summaryCard("價量型態挑的名單（僅供參考）", [grid]));
  // 其他數據
  const stretch = (z) => (Math.abs(z) < 1 ? "正常" : Math.abs(z) < 2 ? (z > 0 ? "有點漲多" : "有點跌多") : (z > 0 ? "漲太多" : "跌太多"));
  const more = document.createElement("details");
  more.className = "card";
  more.append(Object.assign(document.createElement("summary"), { textContent: "其他數據（僅供參考）" }),
    simpleTable([["代號"], ["名稱"], ["在低點附近的機會", "num"], ["在高點附近的機會", "num"], ["今天的價量型態"], ["漲太多或跌太多"], ["要漲跌多少才算轉向", "num"]],
      r.stocks.map((x) => [[x.stock_id], [x.name], [pct(x.p_low), "num"], [pct(x.p_high), "num"], [x.flags?.length ? x.flags.join("、") : "—"],
        [stretch(x.z20)], [pct(x.threshold), "num"]])));
  cards.push(more);
  $("stocklights-list").replaceChildren(...cards);
  drawn.set("stocklights", key);
}

// ---------------------------------------------------------------- 每日更新的健康狀態

async function loadHealth() {
  const h = await take("health");
  const box = $("health");
  const d = h.daily;
  const stale = h.data.filter((x) => x.stale);
  let text = !d ? "每日更新：還沒有紀錄"
    : d.running ? `每日更新進行中（${d.started} 開始，已完成 ${d.steps.length} 步）`
      : `每日更新 ${d.finished}：${d.ok ? "全部成功" : `失敗：${d.failed.join("、")}`}`;
  if (h.missed) text = `漏跑 ${h.missed} 22:30 的每日更新：開機後或下一個整點會自動補跑（只能補最近一天）｜${text}`;
  if (stale.length) text += `｜資料可能過期：${stale.map((x) => `${x.name}（${x.date ?? "無"}）`).join("、")}`;
  const badModels = (h.models ?? []).filter((m) => m.warning);
  if (badModels.length) text += `｜太久沒有重新訓練：${badModels.map((m) => m.name).join("、")}`;
  const dropped = (h.models ?? []).filter((m) => m.just_failed);
  if (dropped.length) text += `｜這次重新評估沒過、先不用：${dropped.map((m) => m.name).join("、")}`;
  const bad = (h.consistency?.checks ?? []).filter((x) => x.status === "不一致");
  if (bad.length) text += `｜數字不一致：${bad.map((x) => x.name).join("、")}`;
  if (h.disk?.low) text += `｜硬碟快滿了：${h.disk.name}只剩 ${h.disk.free_gb} GB，滿了每晚的更新會失敗`;
  $("health-summary").textContent = text;
  box.classList.toggle("warn", h.warning);
  const rows = h.data.map((x) => [[x.name], [x.date ?? "—"], [x.behind == null ? "—" : x.behind === 0 ? "最新" : `落後 ${x.behind} 個交易日`, x.stale ? "neg" : ""]]);
  const detail = [simpleTable([["資料"], ["日期"], [`應該更新到 ${h.expected}`]], rows)];
  if (h.disk) {
    detail.push(simpleTable([["硬碟空間"], ["還剩"], ["夠不夠"]],
      [[[h.disk.name], [`${h.disk.free_gb} GB（一共 ${h.disk.total_gb} GB）`], [h.disk.low ? "快滿了，要清出空間" : "夠用", h.disk.low ? "neg" : ""]]]));
  }
  if (h.consistency?.checks?.length) detail.push(consistencyTable(h.consistency));
  if (h.models?.length) {
    detail.push(simpleTable([["模型（每月重訓）"], ["最近訓練"], ["最近驗證"]],
      h.models.map((m) => [[m.name], [m.trained ?? "—", m.warning ? "neg" : ""],
        [m.passed == null ? "—" : m.passed ? "通過" : "沒通過（頁面不用它）"]])));
  }
  if (d?.steps?.length) {
    detail.push(simpleTable([["步驟"], ["結果"], ["開始"], ["秒數", "num"]],
      d.steps.map((s) => [[s.early ? `${s.name}（和同步同時跑）` : s.name], [s.ok ? "成功" : "失敗", s.ok ? "" : "neg"], [s.started.slice(11)], [String(s.seconds), "num"]])));
  }
  detail.push(Object.assign(document.createElement("p"), {
    className: "muted small", textContent: "預期日期已扣掉國定假日（颱風假等臨時休市事先不知道）；落後 2 個交易日以上標為可能過期。"
      + "22:30 電腦關機或睡眠時，開機後（或每小時檢查時）會自動補跑最近一天，同步只抓到那一天；連續多天沒開，之前的日子無法事後補記。"
      + "紀錄檔：data/logs/daily_日期.log",
  }));
  $("health-detail").replaceChildren(...detail);
  box.hidden = false;
}

// 一致性檢查（ml/consistency_check.py 每晚）：同一件事在不同分頁的數字、連動的 ETF、資料日期、預測對帳記下的數字
function consistencyTable(c) {
  const wrap = document.createElement("div");
  const n = c.counts ?? {};
  const title = document.createElement("p");
  title.className = "cs-title";
  title.textContent = `一致性檢查（${c.as_of ?? "—"} 的資料）：一致 ${n["一致"] ?? 0} 項、提醒 ${n["提醒"] ?? 0} 項、不一致 ${n["不一致"] ?? 0} 項`;
  const table = simpleTable([["檢查"], ["結果"], ["說明"]], []);
  const cls = { "一致": "pos", "提醒": "warn", "不一致": "neg" };
  table.tBodies[0].replaceChildren(...c.checks.map((x) => {
    const d = cell(x.detail);
    if (x.examples?.length) {
      const ul = document.createElement("ul");
      ul.className = "cs-examples";
      ul.replaceChildren(...x.examples.map((e) => Object.assign(document.createElement("li"), { textContent: e })));
      if (x.more) ul.append(Object.assign(document.createElement("li"), { textContent: `…還有 ${x.more} 個` }));
      d.append(ul);
    }
    const tr = document.createElement("tr");
    tr.append(cell(x.name), cell(x.status, cls[x.status] ?? ""), d);
    return tr;
  }));
  table.classList.add("cs");
  wrap.append(title, table, Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "每晚最後檢查：同一件事在不同分頁是不是同一個數字、連動的 ETF 是否合理、各分頁是不是同一天的資料、預測對帳記下的是不是頁面上的數字。"
      + "只檢查、不改數字。「提醒」說得通，但要知道；「不一致」是同一件事有兩個數字或資料出錯，要處理。",
  }));
  return wrap;
}

// ---------------------------------------------------------------- AI 對話（大腦）

// 大腦（crates/app/src/brain.rs）用系統自己的數字回答，不用付費 AI、不編數字。
// 對話只存在這個瀏覽器分頁（sessionStorage）：關掉就清掉；讀寫失敗時照常運作，只是不保留。
// v2（2026-12-08）：燈號改成「未來的機會和平常比」，舊對話裡「紅燈，偏空：目前算下跌趨勢」的說法已經不對，換名字讓舊對話清掉
const CHAT_KEY = "fincial.chat.v2";
const CHAT_MAX = 60;
const chat = { items: [], ctx: {}, started: false, busy: false };

function chatSave() {
  try {
    sessionStorage.setItem(CHAT_KEY, JSON.stringify({ items: chat.items, ctx: chat.ctx }));
  } catch (_) {
    /* 無法保存時只是不保留 */
  }
}

function chatRestore() {
  try {
    const v = JSON.parse(sessionStorage.getItem(CHAT_KEY) ?? "null");
    return v && Array.isArray(v.items) ? v : null;
  } catch (_) {
    return null;
  }
}

// 一則回答：一句話、幾段事實（每個數字標明有沒有歷史驗證）、提醒、資料日期；下面是「有幫助／不是我要的」（書庫的閉環用）
function brainReplyEl(r, q) {
  const box = document.createElement("div");
  box.className = "chat-brain";
  box.append(Object.assign(document.createElement("p"), { className: "chat-head", textContent: r.headline ?? "" }));
  for (const s of r.sections ?? []) {
    const sec = document.createElement("div");
    sec.className = "chat-sec";
    if (s.title) sec.append(Object.assign(document.createElement("h3"), { textContent: s.title }));
    if (s.facts?.length) {
      const dl = document.createElement("dl");
      for (const f of s.facts) {
        const dd = Object.assign(document.createElement("dd"), { textContent: f.value });
        if (f.check) {
          dd.append(" ", Object.assign(document.createElement("span"), {
            className: `vtag ${f.check.startsWith("有歷史驗證") ? "ok" : "ref"}`, textContent: f.check,
          }));
        }
        dl.append(Object.assign(document.createElement("dt"), { textContent: f.label }), dd);
      }
      sec.append(dl);
    }
    for (const l of s.lines ?? []) sec.append(Object.assign(document.createElement("p"), { textContent: l }));
    box.append(sec);
  }
  const foot = [r.note ? `※ ${r.note}` : "", r.as_of ? `資料日期：${r.as_of}` : ""].filter(Boolean).join("　");
  if (foot) box.append(Object.assign(document.createElement("p"), { className: "muted small chat-foot", textContent: foot }));
  if (q) box.append(feedbackEl(r, q));
  return box;
}

// 回饋：記在本機（data/brain_feedback.jsonl）；書庫回答的那幾段，今晚的閉環會加減分、拿來訓練 AI 核心（B 半變差就不採用）
function feedbackEl(r, q) {
  const fb = el("div", { className: "chat-fb" });
  const send = async (vote) => {
    for (const b of fb.querySelectorAll("button")) b.disabled = true;
    try {
      await invoke("brain_feedback", { q, vote, kind: r.kind ?? "", headline: r.headline ?? "", refs: r.refs ?? [] });
      fb.replaceChildren(el("span", { className: "muted small", textContent: vote > 0
        ? "記下來了，謝謝。今晚的閉環會參考。"
        : "記下來了。今晚的閉環會試著改進；換個說法再問一次，大腦也會學那個說法。" }));
    } catch (e) {
      for (const b of fb.querySelectorAll("button")) b.disabled = false;
      fb.append(el("span", { className: "small lib-bad", textContent: `沒記下來：${e?.message ?? e}` }));
    }
  };
  fb.append(
    el("button", { type: "button", className: "chip", textContent: "有幫助", onclick: () => send(1) }),
    el("button", { type: "button", className: "chip", textContent: "不是我要的", onclick: () => send(-1) }),
  );
  return fb;
}

// 大腦寫的程式：編譯結果、程式碼（可以複製）、編譯錯誤、參考的文件段落、考試的通過率
function codeEl(a) {
  const box = el("div", { className: "chat-brain chat-code" });
  const status = a.compiles ? "編譯通過（只編譯，沒有執行）" : "編譯沒有通過";
  box.append(el("p", { className: "chat-head", textContent: `${status}：${Math.round(a.secs ?? 0)} 秒${a.fixes ? `，照錯誤自己改了 ${a.fixes} 次` : ""}` }));
  const copy = el("button", { type: "button", className: "chip", textContent: "複製程式碼" });
  copy.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(a.code ?? "");
      copy.textContent = "複製好了";
    } catch (_) {
      copy.textContent = "這個網址不能自動複製，請自己選取";
    }
  });
  box.append(el("pre", { className: "code-block" }, el("code", { textContent: a.code ?? "" })), copy);
  if (!a.compiles && a.errors) {
    box.append(el("details", {}, el("summary", { className: "small", textContent: "編譯錯誤" }), el("pre", { className: "code-block small", textContent: a.errors })));
  }
  if (a.refs?.length) box.append(el("p", { className: "muted small", textContent: `參考：${a.refs.map((d) => `《${d.title}》〈${d.chapter}〉`).join("、")}` }));
  box.append(el("p", { className: "muted small chat-foot", textContent: `※ ${a.note ?? ""}（${a.recipe ?? ""}）` }));
  return box;
}

// 大腦檢查貼上的 Rust 程式（docs/preregistration/rust_check.md）：量到的（編譯、執行、Clippy、測試資料）標「有實測」，
// 中文說明、語法說明標「說明」
const measured = () => el("span", { className: "vtag ok", textContent: "有實測" });
const explained = () => el("span", { className: "vtag ref", textContent: "說明" });

function copyBtn(text, label = "複製程式碼") {
  const b = el("button", { type: "button", className: "chip", textContent: label });
  b.addEventListener("click", async () => {
    try {
      await navigator.clipboard.writeText(text ?? "");
      b.textContent = "複製好了";
    } catch (_) {
      b.textContent = "這個網址不能自動複製，請自己選取";
    }
  });
  return b;
}

const CHECK_GROUP = { rustc: "編譯器的警告", clippy: "Clippy 的建議", pedantic: "比較嚴格的風格建議" };

// 說明裡 `反引號` 包起來的是程式碼：畫成程式碼的字體
function codeText(t) {
  const parts = String(t ?? "").split("`");
  if (parts.length % 2 === 0) return [String(t ?? "")];
  return parts.map((x, i) => (i % 2 ? el("code", { textContent: x }) : x));
}

function findingEl(f) {
  const name = f.code ? f.code.replace(/^clippy::/, "") : "語法錯誤";
  const where = [f.line ? `第 ${f.line} 行` : "", CHECK_GROUP[f.group] ?? "", f.fixable ? "可以直接套用" : ""].filter(Boolean).join("，");
  const li = el("li", {}, el("code", { textContent: name }), where ? `（${where}）` : "", "：", ...(f.zh ? codeText(f.zh) : [`${f.message}（原文）`]));
  const more = [];
  if (f.rendered) more.push(el("pre", { className: "code-block small", textContent: f.rendered }));
  if (f.doc?.text) more.push(el("p", { className: "small", textContent: `《${f.doc.title}》〈${f.doc.chapter}〉：${f.doc.text}` }));
  if (more.length) li.append(el("details", {}, el("summary", { className: "small", textContent: "編譯器的原文" }), ...more));
  return li;
}

function checkSec(title, tag, ...kids) {
  return el("div", { className: "chat-sec" }, el("h3", {}, title, " ", tag), ...kids);
}

function checkBlockEl(b, i, total) {
  const box = el("div", { className: "chat-sec" });
  box.append(el("p", { className: "chat-head", textContent: `${total > 1 ? `第 ${i + 1} 段：` : ""}${b.verdict ?? ""}（${Math.round(b.secs ?? 0)} 秒）` }));
  if (total > 1) box.append(el("details", {}, el("summary", { className: "small", textContent: "這一段程式" }), el("pre", { className: "code-block small", textContent: b.code ?? "" })));
  // 執行
  const r = b.run;
  if (b.compiled && !b.has_main) box.append(checkSec("執行", measured(), el("p", { textContent: "沒有 main，只編譯、不執行。" })));
  if (r) {
    const kids = [];
    if (r.stdout) kids.push(el("p", { textContent: "印出：" }), el("pre", { className: "code-block", textContent: r.stdout }));
    else kids.push(el("p", { textContent: "沒有印出東西。" }));
    if (r.timed_out) kids.push(el("p", { textContent: "超過 10 秒還沒結束，被停掉了（可能是無窮迴圈）。" }));
    else if (r.panicked || !r.ok) kids.push(el("p", { textContent: r.panicked ? "執行時出錯（panic），訊息：" : `沒有正常結束（結束碼 ${r.status}），訊息：` }), el("pre", { className: "code-block small", textContent: r.stderr ?? "" }));
    box.append(checkSec("執行", measured(), ...kids));
  }
  if (b.tests) {
    const c = b.test_counts;
    const t = c ? (c[1] ? `${c[0] + c[1]} 個測試裡 ${c[1]} 個沒通過` : `${c[0]} 個測試全部通過`) : (b.tests.ok ? "測試通過" : "測試沒有正常跑完");
    box.append(checkSec("測試（#[test]）", measured(), el("p", { textContent: t }), b.tests.ok ? null : el("pre", { className: "code-block small", textContent: b.tests.stdout ?? "" })));
  }
  if (b.errors?.length) box.append(checkSec(`編譯錯誤（${b.errors.length} 個）`, measured(), el("ul", { className: "check-list" }, b.errors.map(findingEl))));
  // 測試資料
  if (r?.ok && r.stdout) {
    const kids = [];
    if (b.weak?.length) {
      for (const w of b.weak) {
        kids.push(el("p", { textContent: `如果 ${w.change}（第 ${w.line} 行），輸出還是一模一樣：這組資料測不出 ${w.target} 有沒有寫對。` }));
        const x = w.better;
        if (x) {
          kids.push(el("p", {}, `第 ${x.line} 行的資料改成 `, el("code", { textContent: x.to }), " 就測得出來。原本的程式印出："),
            el("pre", { className: "code-block small", textContent: x.out_original }),
            el("p", { textContent: `如果 ${w.change}，印出的是：` }),
            el("pre", { className: "code-block small", textContent: x.out_changed }));
        } else {
          kids.push(el("p", { className: "muted small", textContent: "沒有找到測得出的資料（只會在 main 裡第一個整數陣列多加 0、1、−1、3、−5、7 試），要自己換一組。" }));
        }
      }
    } else if (b.mutants) {
      kids.push(el("p", { textContent: `換掉 ${b.mutants} 個地方（回傳 true／false 的函式、filter／retain 的條件），輸出都會變：這組資料測得出來。` }));
    } else {
      kids.push(el("p", { className: "muted small", textContent: "沒有回傳 true／false 的函式，也沒有 filter／retain，這項沒有檢查。" }));
    }
    box.append(checkSec("測試資料測不測得出", measured(), ...kids));
  }
  if (b.warnings?.length) box.append(checkSec(`建議（${b.warnings.length} 個，風格建議，不是錯誤）`, measured(), el("ul", { className: "check-list" }, b.warnings.map(findingEl))));
  if (b.improved) {
    const im = b.improved;
    box.append(checkSec("改好的程式", measured(),
      el("p", { textContent: `套上可以直接套用的建議（${(im.applied ?? []).map((x) => x.replace(/^clippy::/, "")).join("、")}），重新編譯、執行過，${b.has_main ? "輸出和原本一樣" : "能編譯"}：` }),
      el("pre", { className: "code-block" }, el("code", { textContent: im.code ?? "" })), copyBtn(im.code)));
  }
  if (b.notes?.length) box.append(checkSec("提醒", explained(), el("ul", { className: "check-list" }, b.notes.map((t) => el("li", {}, ...codeText(t))))));
  if (b.syntax?.length) box.append(checkSec("用到的寫法（通用的 Rust 規則）", explained(), el("ul", { className: "check-list" }, b.syntax.map((t) => el("li", {}, ...codeText(t))))));
  if (!b.clippy) box.append(el("p", { className: "muted small", textContent: "這台電腦沒有 Clippy，只用編譯器檢查。" }));
  return box;
}

function codeCheckEl(a) {
  const box = el("div", { className: "chat-brain chat-code" });
  const blocks = a.blocks ?? [];
  blocks.forEach((b, i) => box.append(checkBlockEl(b, i, blocks.length)));
  if (a.skipped) box.append(el("p", { className: "muted small", textContent: `另外 ${a.skipped} 段沒有檢查（一次最多 3 段）。` }));
  const e = a.exam;
  const exam = e ? (e.passed ? `考試過關，會檢查 Rust 程式（${e.summary}）` : `還在試：考試的「${(e.failed ?? []).join("、")}」沒過（${e.summary}）`) : "檢查的考試還沒考。";
  box.append(el("p", { className: "muted small chat-foot", textContent: `※ ${a.note ?? ""} ${exam}` }));
  return box;
}

const chatEl = (item) => (item.who === "me"
  ? Object.assign(document.createElement("p"), { className: "chat-me", textContent: item.text })
  : item.who === "code"
    ? codeEl(item.answer ?? {})
    : item.who === "check"
      ? codeCheckEl(item.answer ?? {})
      : brainReplyEl(item.reply ?? {}, item.q));

// 大腦說要檢查貼上的程式：在沙盒裡編譯、執行（網頁版才有；5–30 秒，每秒更新等了多久）
async function checkCode(q) {
  const log = $("chat-log");
  const t0 = Date.now();
  const wait = el("p", { className: "muted small", textContent: "檢查中…（在沙盒裡編譯、執行）" });
  log.append(wait);
  const tick = setInterval(() => {
    wait.textContent = `檢查中…（在沙盒裡編譯、執行；已經 ${Math.round((Date.now() - t0) / 1000)} 秒，大約要 5–30 秒）`;
  }, 1000);
  try {
    const answer = await invoke("code_check", { q });
    const item = { who: "check", answer, q };
    chat.items.push(item);
    wait.replaceWith(chatEl(item));
  } catch (e) {
    const msg = window.__TAURI__ ? "桌面版不能檢查程式（只有網頁版有）" : `檢查不了：${e?.message ?? e}`;
    wait.replaceWith(Object.assign(document.createElement("p"), { className: "error", textContent: msg }));
  } finally {
    clearInterval(tick);
  }
}

// 大腦說要寫程式：接著叫本機模型寫（網頁版才有；大約 1–2 分鐘，每秒更新等了多久）
async function writeCode(q) {
  const log = $("chat-log");
  const t0 = Date.now();
  const wait = el("p", { className: "muted small", textContent: "寫程式中…（電腦裡的本機模型；第一次要先載入模型）" });
  log.append(wait);
  const tick = setInterval(() => {
    wait.textContent = `寫程式中…（電腦裡的本機模型；已經 ${Math.round((Date.now() - t0) / 1000)} 秒，大約要 1–2 分鐘）`;
  }, 1000);
  try {
    const answer = await invoke("coder", { q });
    const item = { who: "code", answer, q };
    chat.items.push(item);
    wait.replaceWith(chatEl(item));
  } catch (e) {
    const msg = window.__TAURI__ ? "桌面版不能寫程式（只有網頁版有）" : `寫不出來：${e?.message ?? e}`;
    wait.replaceWith(Object.assign(document.createElement("p"), { className: "error", textContent: msg }));
  } finally {
    clearInterval(tick);
  }
}

function chatChips(list) {
  $("chat-chips").replaceChildren(...(list ?? []).map((s) => {
    const b = Object.assign(document.createElement("button"), { type: "button", className: "chip", textContent: s });
    b.addEventListener("click", () => askBrain(s));
    return b;
  }));
}

async function askBrain(question) {
  if (chat.busy) return;
  chat.busy = true;
  const text = String(question ?? "").trim();
  const log = $("chat-log");
  let first = null;
  if (text) {
    const item = { who: "me", text };
    chat.items.push(item);
    first = chatEl(item);
    log.append(first);
  }
  const wait = Object.assign(document.createElement("p"), { className: "muted small", textContent: "大腦查資料中…" });
  log.append(wait);
  (first ?? wait).scrollIntoView({ block: "start", behavior: "smooth" });
  try {
    const reply = await invoke("brain", { q: text, ctx: chat.ctx });
    chat.ctx = reply.ctx ?? {};
    const item = { who: "brain", reply, q: text };
    chat.items.push(item);
    wait.replaceWith(chatEl(item));
    chatChips(reply.suggestions);
    if (reply.kind === "code") await writeCode(text);
    if (reply.kind === "code_check") await checkCode(text);
    while (chat.items.length > CHAT_MAX) chat.items.shift();
    chatSave();
  } catch (e) {
    wait.replaceWith(Object.assign(document.createElement("p"), { className: "error", textContent: `大腦沒有回應：${e?.message ?? e}` }));
  } finally {
    chat.busy = false;
  }
}

function sendChat() {
  const input = $("chat-input");
  const v = input.value.trim();
  if (!v || chat.busy) return;
  input.value = "";
  input.style.height = "";
  askBrain(v);
}

// 輸入框跟著內容變高（貼程式時），最高到畫面的四成
function growChatInput() {
  const input = $("chat-input");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight + 2, Math.round(window.innerHeight * 0.4))}px`;
}

// 第一次打開分頁：接回這個分頁之前的對話；沒有的話先請大腦說明能問什麼
function startChat() {
  if (chat.started) return;
  chat.started = true;
  const saved = chatRestore();
  if (saved?.items.length) {
    chat.items = saved.items;
    chat.ctx = saved.ctx ?? {};
    $("chat-log").replaceChildren(...chat.items.map(chatEl));
    chatChips([...chat.items].reverse().find((x) => x.who === "brain")?.reply?.suggestions);
  } else {
    askBrain("");
  }
}

function clearChat() {
  if (chat.busy) return;
  chat.items = [];
  chat.ctx = {};
  try {
    sessionStorage.removeItem(CHAT_KEY);
  } catch (_) {
    /* 無法清除時，畫面照樣清空 */
  }
  $("chat-log").replaceChildren();
  chatChips([]);
  chat.started = false;
  startChat();
}

// ---------------------------------------------------------------- 書庫（crates/app/src/library）

// 建一個元素：屬性用 Object.assign 設（書裡的文字一律放 textContent，不當成 HTML）
function el(tag, props = {}, ...kids) {
  const e = Object.assign(document.createElement(tag), props);
  for (const k of kids.flat()) if (k != null && k !== false && k !== "") e.append(k);
  return e;
}
// 換掉裡面的內容；沒有的（null）不放（直接用 replaceChildren 會把 null 印成字）
const fill = (box, ...kids) => box.replaceChildren(...kids.flat().filter((k) => k != null && k !== false && k !== ""));

// rows：每本書畫好的那一列（id → { sig, node }）；waitShow／doneShow：排隊和讀完記錄先列幾本
const lib = { timer: null, data: null, maxMb: 300, rows: new Map(), waitShow: 50, doneShow: 50 };
const sizeText = (mb) => (mb >= 1024 ? `${Math.round(mb / 1024)} GB` : `${mb} MB`);
const LIB_ST = { 排隊中: "wait", 讀取中: "wait", 已讀: "ok", 讀不到文字: "ref", 失敗: "bad" };
const libPct = (x) => (x == null ? "—" : `${(x * 100).toFixed(1)}%`);
const libTitle = (m) => m.title || m.name || m.id;

async function loadLibrary() {
  const v = await invoke("library");
  lib.data = v;
  lib.maxMb = v.max_mb ?? 300;
  renderLibrary(v);
  clearTimeout(lib.timer);
  // 有書在排隊或讀取中：分頁開著就每 3 秒更新進度
  if ((v.summary?.waiting ?? 0) > 0 && !$("tab-library").hidden) {
    lib.timer = setTimeout(() => loadLibrary().catch(() => {}), 3000);
  }
}

function renderLibrary(v) {
  $("lib-limits").textContent = `一個檔最大 ${sizeText(v.max_mb)}。可以讀：${v.formats}`;
  const missing = (v.tools ?? []).filter((t) => !t.ok).map((t) => t.tool);
  $("lib-tools").hidden = !missing.length;
  $("lib-tools").textContent = missing.length ? `這台電腦沒有 ${missing.join("、")}：需要它們的格式（例如掃描檔 OCR、Word）會讀不到。` : "";
  renderLibBooks(v.books ?? []);
  renderLibLoop(v);
  renderLibRules(v.rules ?? [], v.rule_doc);
}

// ---- 每晚自動讀的 RSS（crates/app/src/feeds.rs）
const RSS_KINDS = ["公告", "新聞", "政策", "文章", "AI 研究"];
const rss = { data: null, kind: "", q: "", show: 12, items: [], stock: null };

async function loadFeeds() {
  rss.data = await invoke("feeds");
  renderFeeds();
  if (rss.q || rss.kind) await findFeeds();
  else {
    rss.items = rss.data.items;
    renderFeedItems();
  }
}

const rssStock = (s) => el("button", { type: "button", className: "chip", textContent: s.label ?? [s.id, s.name].filter(Boolean).join(" "),
  onclick: () => {
    $("rss-q").value = s.id;
    findFeeds().catch(showError);
  } });

// ---- 讀維基百科（crates/app/src/wiki.rs）
async function loadWiki() {
  const { topics, books, at } = await invoke("wiki");
  const sum = (k) => topics.reduce((a, t) => a + t[k], 0);
  const [zh, en, full] = [sum("zh"), sum("en"), sum("zh_full") + sum("en_full")];
  $("wiki-at").textContent = at ? `最近讀到 ${at}` : "";
  $("wiki-take").textContent = !zh && !en
    ? "還沒開始讀。每小時會讀一點：投資、股市預測、AI 的條目。"
    : `讀了 ${(zh + en).toLocaleString()} 個條目（中文 ${zh.toLocaleString()}、英文 ${en.toLocaleString()}）` +
      (full < zh + en ? `，其中 ${full.toLocaleString()} 個讀完全文，其他先讀開頭，每小時接著讀。` : "，全部讀完全文。") +
      (books ? "用別的說法問也找得到，例如問「市盈率」會找到「本益比」。" : "今晚更新後放進書庫。");
  $("wiki-topics").replaceChildren(...(zh || en ? [el("table", {},
    el("thead", {}, el("tr", {}, ...["主題", "中文條目", "英文條目"].map((t, i) => el("th", { textContent: t, className: i ? "num" : "" })))),
    el("tbody", {}, ...topics.map((t) => el("tr", {}, el("td", { textContent: t.name }),
      ...[t.zh, t.en].map((n) => el("td", { className: "num", textContent: n.toLocaleString() }))))))] : []));
}

function renderFeeds() {
  const { sources, stocks } = rss.data;
  const read = sources.filter((s) => s.last);
  const at = read.map((s) => s.last.at).sort().at(-1);
  $("rss-at").textContent = at ? `最近一次 ${at}` : "";
  const n = (k) => sources.filter((s) => s.kind === k).reduce((a, s) => a + s.today, 0);
  const bad = read.filter((s) => s.last.error);
  $("rss-take").textContent = !read.length
    ? "還沒讀過。每晚 22:30 的更新會開始讀，新聞每小時也會讀一次，公告每天早上讀前一天的。"
    : `今天讀到 ${sources.reduce((a, s) => a + s.today, 0)} 則：${RSS_KINDS.map((k) => `${k} ${n(k)}`).join("、")}。`
      + (bad.length ? `有 ${bad.length} 個網站這次沒讀到（${bad.slice(0, 3).map((s) => s.name).join("、")}${bad.length > 3 ? "…" : ""}），下次會再試。` : "");
  const many = stocks.filter((s) => s.notices + s.news > 1).slice(0, 10);
  $("rss-stocks").replaceChildren(...(many.length ? [el("span", { className: "muted small", textContent: "今天讀到最多則的股票：" })] : []),
    ...many.map((s) => rssStock({ id: s.id, label: `${s.id} ${s.name ?? ""} ${[s.notices ? `公告 ${s.notices}` : "", s.news ? `新聞 ${s.news}` : ""].filter(Boolean).join("、")}` })));
  $("rss-kinds").replaceChildren(...["", ...RSS_KINDS].map((k) => {
    const b = el("button", { type: "button", textContent: k || "公告和新聞", onclick: () => {
      rss.kind = k;
      for (const x of $("rss-kinds").children) x.setAttribute("aria-pressed", String(x === b));
      findFeeds().catch(showError);
    } });
    b.setAttribute("aria-pressed", String(k === rss.kind));
    return b;
  }));
  const often = (s) => (s.kind === "公告" ? "每天早上" : s.hourly ? "每小時" : "每晚");
  const state = (s) => (!s.last ? "還沒讀過" : s.last.error ? `${s.last.at} 沒讀到：${s.last.error}` : `${s.last.at}${s.last.gap ? "（中間可能漏了幾則）" : ""}`);
  $("rss-count").textContent = `${sources.length} 個網站讀的情形`;
  // 一種一段，點開才列出來；沒讀到的排前面
  $("rss-sources").replaceChildren(...RSS_KINDS.map((k) => [k, sources.filter((s) => s.kind === k)]).filter(([, v]) => v.length).map(([k, v]) => {
    const failed = v.filter((s) => s.last?.error).length;
    return el("details", { className: "rss-kind" },
      el("summary", { className: "small", textContent: `${k}：${v.length} 個，一共 ${v.reduce((a, s) => a + s.total, 0).toLocaleString()} 則${failed ? `，${failed} 個這次沒讀到` : ""}` }),
      el("div", { className: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ...["網站", "讀什麼", "多久讀一次", "最近一次", "今天讀到", "一共存了"].map((t, i) => el("th", { textContent: t, className: i > 3 ? "num" : "" })))),
        el("tbody", {}, ...[...v].sort((a, b) => !!b.last?.error - !!a.last?.error).map((s) => el("tr", {},
          el("td", {}, el("a", { href: s.url, target: "_blank", rel: "noopener noreferrer", textContent: s.name })),
          el("td", {}, s.found ? `核心 AI 自己找到的：${s.about} ` : s.about, s.found ? el("button", { type: "button", className: "linkish small", textContent: "不要讀", onclick: () => dropFeed(s) }) : ""),
          el("td", { textContent: often(s) }), el("td", { textContent: state(s) }),
          el("td", { className: "num", textContent: s.today }), el("td", { className: "num", textContent: s.total })))))));
  }), feedScout(rss.data.scout), newOfficial(rss.data.official));
}

// 核心 AI 每週自己找新網站來讀（crates/app/src/feeds/scout.rs）
function feedScout(v) {
  if (!v) return "";
  const state = { "讀": "加進來讀", "不讀": "不讀", "再試": "下次再看", "停了": "不再讀了", "使用者不要": "你說不要讀" };
  return el("details", { className: "rss-kind" },
    el("summary", { className: "small", textContent: `核心 AI 自己找的網站：${v.last ? `在讀 ${v.reading} 個，一共看過 ${v.looked} 個（上次找是 ${v.last}）` : "還沒開始找"}` }),
    el("p", { className: "muted small", textContent: `每週找一次：從讀過的文章裡，看哪些網站被好幾個來源推薦（還有 ${v.waiting} 個沒看）。網站說不准程式或 AI 讀的一律不讀；要有 RSS、題目是投資或 AI、讀得到正文才加，一週最多各加 1 個。` }),
    v.rows.length ? el("div", { className: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["網站", "結果", "為什麼", "哪天"].map((t) => el("th", { textContent: t })))),
      el("tbody", {}, ...v.rows.map((r) => el("tr", {}, el("td", { textContent: r.name ? `${r.name}（${r.host}）` : r.host }), el("td", { textContent: state[r.state] ?? r.state }),
        el("td", { textContent: r.why }), el("td", { textContent: r.at })))))) : "");
}

function newOfficial(v) {
  if (!v?.last) return "";
  return el("details", { className: "rss-kind" },
    el("summary", { className: "small", textContent: `官方新開放的資料：${v.new.length ? `這半年多了 ${v.new.length} 種` : "還沒有新的"}（上次看是 ${v.last}）` }),
    el("p", { className: "muted small", textContent: `每週看一次證交所、櫃買中心、期交所和 FinMind 的目錄（一共 ${v.total} 種）。官方的表多半只有最新一天，所以新的表只要是一檔股票一列，當天就開始每晚收一份；累積夠了、考過了，才會拿來預測。` }),
    v.new.length ? el("div", { className: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["資料", "哪裡的", "哪天發現", "怎麼處理"].map((t) => el("th", { textContent: t })))),
      el("tbody", {}, ...v.new.map((r) => el("tr", {}, el("td", { textContent: r.name }), el("td", { textContent: r.site }), el("td", { textContent: r.first }),
        el("td", { textContent: r.kept ? "每晚收一份" : r.site === "FinMind" ? "有歷史，要用時再抓" : "不是一檔股票一列，先記著" })))))) : "");
}

async function dropFeed(s) {
  if (!window.confirm(`不要再讀「${s.name}」？已經收進來的文章會留著，以後也不會自己加回來。`)) return;
  await invoke("feeds_drop", { id: s.key }).catch(showError);
  await loadFeeds().catch(showError);
}

async function findFeeds() {
  rss.q = $("rss-q").value.trim();
  rss.show = 12;
  const v = await invoke("feeds_find", { q: rss.q, kind: rss.kind });
  rss.items = v.items;
  rss.stock = v.stock ?? null;
  renderFeedItems();
}

function renderFeedItems() {
  const box = $("rss-items");
  if (!rss.items.length) {
    const what = rss.stock ? `${rss.stock.id} ${rss.stock.name ?? ""}` : rss.q ? `「${rss.q}」` : "";
    box.replaceChildren(el("p", { className: "muted small", textContent: what ? `還沒讀到${what}的${rss.kind || "公告、新聞或文章"}。` : "還沒有。" }));
    return;
  }
  const rows = rss.items.slice(0, rss.show).map((x) => el("div", { className: "rss-item" },
    x.link ? el("a", { href: x.link, target: "_blank", rel: "noopener noreferrer", textContent: x.title }) : el("strong", { textContent: x.title }),
    el("p", { className: "muted small" }, `${x.at}　${x.source}（${x.kind}）`),
    x.summary ? el("p", { className: "small", textContent: x.summary }) : null,
    x.stocks.length ? el("div", { className: "chips" }, ...x.stocks.slice(0, 8).map(rssStock)) : null));
  const left = rss.items.length - rows.length;
  box.replaceChildren(...rows, left > 0 ? el("button", { type: "button", className: "linkish small", textContent: `再列出 ${Math.min(left, 20)} 則`,
    onclick: () => { rss.show += 20; renderFeedItems(); } }) : "");
}

// 讀取進度（0–100）：排隊中 0、讀完（含讀不到、失敗）100、讀取中照伺服器算的進度
const LIB_DONE = ["已讀", "讀不到文字", "失敗"];
const libProgress = (m) => (LIB_DONE.includes(m.status) ? 100 : m.status === "讀取中" ? Math.max(2, Math.min(99, Math.round((m.progress ?? 0) * 100))) : 0);

function libBar(value, text, kind) {
  return el("div", { className: `lib-prog ${kind}` },
    el("progress", { max: 100, value, ariaLabel: text }),
    el("span", { className: "small", textContent: `${value}%` }),
    el("span", { className: "muted small lib-prog-text", textContent: text }));
}

// 整個書庫的進度：讀完幾本、讀取中、排隊
function libTotal(books) {
  const n = (s) => books.filter((m) => m.status === s).length;
  const pct = Math.floor(books.reduce((a, m) => a + libProgress(m), 0) / books.length);
  const parts = [`讀完 ${n("已讀")}`, n("讀取中") ? `讀取中 ${n("讀取中")}` : "", n("排隊中") ? `排隊 ${n("排隊中")}` : "",
    n("讀不到文字") ? `讀不到文字 ${n("讀不到文字")}` : "", n("失敗") ? `失敗 ${n("失敗")}` : ""].filter(Boolean);
  return el("div", { className: "lib-total" },
    el("strong", { textContent: `全部 ${books.length} 本的讀取進度` }),
    libBar(pct, parts.join("、"), pct >= 100 ? "done" : "run"));
}

// 讀書頁：上面是讀取中和排隊的書（照背景工作讀的順序），讀完的（含讀不到文字、失敗）移到下面的「讀完記錄」，新的在上面
function renderLibBooks(books) {
  const box = $("lib-books");
  if (!books.length) {
    fill(box, el("p", { className: "muted", textContent: "還沒有書。上傳以後會在這裡看到讀取進度。" }));
    renderLibDone(books);
    return;
  }
  // 排隊的順序：伺服器照背景工作讀的順序算好（m.queue＝前面還有幾本排隊的）；舊版沒有就照列表倒過來算
  const ahead = new Map();
  let k = 0;
  for (const m of [...books].reverse()) {
    if (m.status === "排隊中") ahead.set(m.id, m.queue ?? k++);
  }
  const reading = books.filter((m) => m.status === "讀取中");
  const queued = books.filter((m) => m.status === "排隊中").sort((a, b) => ahead.get(a.id) - ahead.get(b.id));
  const shown = queued.slice(0, lib.waitShow);
  const rows = [...reading, ...shown].map((m) => libRow(m, m.status === "排隊中"
    ? `排隊中，前面還有 ${ahead.get(m.id) + (reading.length ? 1 : 0)} 本${m.needs_ocr ? "（掃描檔，等其他書讀完再 OCR）" : ""}`
    : (m.step || "讀取中")));
  const left = queued.length - shown.length;
  fill(box, libTotal(books),
    ...(rows.length ? rows : [el("p", { className: "muted small", textContent: "沒有在讀或排隊的書，全部讀完了。讀完的書在下面的讀完記錄。" })]),
    ...(left > 0 ? [el("button", { type: "button", className: "linkish small", textContent: `再列出 ${Math.min(left, 100)} 本（還有 ${left} 本排隊）`,
      onclick: () => { lib.waitShow += 100; renderLibBooks(lib.data?.books ?? []); } })] : []));
  renderLibDone(books);
}

const libDoneAt = (m) => m.finished_at || m.read_at || m.uploaded_at || "";

// 讀完記錄：讀完、讀不到文字、失敗的書，新的在上面；可以用書名找
function renderLibDone(books) {
  const box = $("lib-done");
  const done = books.filter((m) => LIB_DONE.includes(m.status)).sort((a, b) => libDoneAt(b).localeCompare(libDoneAt(a)));
  const n = (s) => done.filter((m) => m.status === s).length;
  $("lib-done-count").textContent = done.length
    ? [`共 ${done.length} 本`, `讀完 ${n("已讀")}`, n("讀不到文字") ? `讀不到文字 ${n("讀不到文字")}` : "", n("失敗") ? `失敗 ${n("失敗")}` : ""].filter(Boolean).join("、")
    : "";
  const q = $("lib-done-q").value.trim().toLowerCase();
  const hit = q ? done.filter((m) => `${libTitle(m)} ${m.name}`.toLowerCase().includes(q)) : done;
  const shown = hit.slice(0, lib.doneShow);
  const left = hit.length - shown.length;
  fill(box, 
    ...(shown.length ? shown.map((m) => libRow(m, m.status === "已讀" ? "讀完了" : m.status))
      : [el("p", { className: "muted small", textContent: q ? "讀完記錄裡沒有這個書名。" : "還沒有讀完的書。" })]),
    left > 0 ? el("button", { type: "button", className: "linkish small", textContent: `再列出 ${Math.min(left, 100)} 本（還有 ${left} 本）`,
      onclick: () => { lib.doneShow += 100; renderLibDone(lib.data?.books ?? []); } }) : null);
}

// 一本書的一列。這本書的資料沒變就沿用原本那一列：每 3 秒更新進度時，打開的「看內容」不會被收起來
function libRow(m, barText) {
  const sig = JSON.stringify([m.status, m.progress, m.step, barText, m.title, m.name, m.error, m.notes, m.read_at, m.finished_at, m.seconds,
    m.method, m.lang, m.pages, m.chapters, m.passages, m.definitions, m.aliases, m.rules, m.bytes, m.uploaded_at]);
  const old = lib.rows.get(m.id);
  if (old?.sig === sig) return old.node;
  const kind = m.status === "已讀" ? "done" : m.status === "失敗" ? "bad" : m.status === "讀不到文字" ? "ref" : m.status === "讀取中" ? "run" : "wait";
  const st = el("span", { className: `lib-st ${LIB_ST[m.status] ?? "wait"}`, textContent: m.status });
  const facts = m.status === "已讀"
    ? [m.lang, m.method, m.pages ? `${m.pages} 頁` : "", `${m.chapters} 章、${m.passages} 段`, `名詞解釋 ${m.definitions}`, `中外文對照 ${m.aliases}`, `規則句 ${m.rules}`, m.read_at ? `${m.read_at} 讀完（${Math.round(m.seconds)} 秒）` : ""]
    : [m.name !== libTitle(m) ? m.name : "", `${(m.bytes / 1048576).toFixed(1)} MB`, m.pages ? `${m.pages} 頁` : "", `${m.uploaded_at} 上傳`,
      LIB_DONE.includes(m.status) && m.finished_at ? `${m.finished_at} 讀完` : ""];
  const detail = el("div", { className: "lib-detail", hidden: true });
  const actions = el("div", { className: "lib-actions" });
  if (m.status === "已讀") {
    actions.append(el("button", { type: "button", className: "linkish small", textContent: "看內容", onclick: (e) => toggleBook(m.id, detail, e.target) }));
  }
  if (LIB_DONE.includes(m.status)) {
    actions.append(el("button", { type: "button", className: "linkish small", textContent: "重讀", onclick: () => libAction("library_requeue", m) }));
  }
  actions.append(...libFileLinks(m.id, m.ext, detail).filter(Boolean));
  if (m.status !== "讀取中") {
    actions.append(el("button", { type: "button", className: "linkish small", textContent: "拿掉", onclick: () => libAction("library_delete", m) }));
  }
  const node = el("div", { className: "lib-book" },
    el("div", { className: "row-between" }, el("strong", { textContent: libTitle(m) }), st),
    libBar(libProgress(m), barText, kind),
    m.error ? el("p", { className: "small lib-bad", textContent: m.error }) : null,
    el("p", { className: "muted small", textContent: facts.filter(Boolean).join("　") }),
    (m.notes ?? []).length ? el("p", { className: "muted small", textContent: m.notes.join("；") }) : null,
    actions, detail);
  lib.rows.set(m.id, { sig, node });
  return node;
}

async function libAction(cmd, m) {
  const t = libTitle(m);
  const ask = cmd === "library_delete"
    ? `從書庫拿掉《${t}》？檔案會移到 data/library/.trash/（不會直接刪掉），已經登記的規則檢驗照樣保留。`
    : `重讀《${t}》？`;
  if (!confirm(ask)) return;
  try {
    await invoke(cmd, { id: m.id });
  } catch (e) {
    showError(e);
  }
  loadLibrary().catch(showError);
}

async function toggleBook(id, box, btn) {
  if (!box.hidden) {
    box.hidden = true;
    btn.textContent = "看內容";
    return;
  }
  box.hidden = false;
  btn.textContent = "收起來";
  if (box.childElementCount) return;
  box.append(el("p", { className: "muted small", textContent: "載入中…" }));
  try {
    const b = await invoke("library_book", { id });
    const kids = [];
    if (b.highlights?.length) {
      kids.push(el("h3", { textContent: "每章的重點句" }), ...b.highlights.map((h) => el("p", { textContent: h.chapter ? `${h.chapter}：${h.text}` : h.text })));
    }
    if (b.terms?.length) {
      kids.push(el("h3", { textContent: "重點詞（這本書特別常提到的）" }), el("div", { className: "lib-terms" }, ...b.terms.map((t) => el("span", { textContent: t.term }))));
    }
    if (b.definitions?.length) {
      kids.push(el("h3", { textContent: `名詞解釋（${b.definitions.length}）` }), ...b.definitions.slice(0, 30).map((d) => el("p", {}, el("strong", { textContent: d.term }), `：${d.text}`)));
    }
    if (b.aliases?.length) {
      kids.push(el("h3", { textContent: "中外文對照（找段落時一起找）" }), el("p", { className: "small", textContent: b.aliases.slice(0, 60).map(([a, c]) => `${a}＝${c}`).join("　") }));
    }
    if (b.rules?.length) {
      kids.push(el("h3", { textContent: "像選股規則的句子" }), ...b.rules.slice(0, 40).map((r) => el("div", { className: "lib-rule" },
        el("p", { textContent: `「${r.text}」` }),
        el("p", { className: "small", textContent: r.rule ? `→ ${r.rule}` : `→ ${r.note ?? ""}` }),
        r.verdict ? el("p", { className: "small", textContent: r.verdict }) : null)));
    }
    if (b.chapters?.length) {
      kids.push(el("h3", { textContent: `章節（${b.chapters.length}）` }), el("p", { className: "small", textContent: b.chapters.slice(0, 80).join("　") }));
    }
    fill(box, ...(kids.length ? kids : [el("p", { className: "muted small", textContent: "這本書沒有整理出重點。" })]));
  } catch (e) {
    fill(box, el("p", { className: "small lib-bad", textContent: `讀不到：${e?.message ?? e}` }));
  }
}

function renderLibLoop(v) {
  const s = v.summary ?? {};
  const core = (s.core_last ?? [])[0];
  const metric = (label, value, hint) => el("div", {}, el("div", { className: "label", textContent: label }), el("div", { className: "value", textContent: value }), hint ? el("div", { className: "hint", textContent: hint }) : null);
  const last = s.last_round;
  // 考題改過的話（第 18 節，2026-12-23），答對率只能和同一種考題的比
  const exam = last?.exam ?? 0;
  const c0 = v.core ?? {};
  const kids = [el("div", { className: "metrics" },
    metric("讀完的書", `${s.read ?? 0}`, `共 ${s.total ?? 0} 份；排隊或讀取中 ${s.waiting ?? 0}`),
    metric("B 半答對率", last ? libPct(last.after?.b ? last.after.b.hit / Math.max(1, last.after.b.n) : null) : "—", last ? `答案在前 3 段；${last.questions} 題（A、B 各一半）` : "還沒有考過"),
    metric("AI 核心", core?.generation ? `第 ${core.generation} 代` : "還沒上線", core?.generation ? "在用：BM25 找、AI 核心重新排" : "只用 BM25 找段落"),
    metric("規則檢驗", `${s.rules_passed ?? 0} / ${s.rules_tested ?? 0}`, `通過 / 檢驗過；登記 ${s.rules_registered ?? 0} 條`),
  )];
  kids.push(el("p", { className: "muted small", textContent:
    "感知：讀出文字、切章節段落、找重點詞、名詞解釋、中外文對照、規則句。決策：自己出題（A 半挑設定、B 半決定採不採用）；AI 核心每一輪從上一代接著學、上一代答錯的題目加重，B 半贏了 BM25、而且一題一題比統計上站得住地比上一代好（t ≥ 2；題目和上一圈一樣時 t ≥ 3）才換上去；規則先登記再檢驗。行動：採用過關的，大腦用書庫回答；你的回饋和改問的說法變成下一輪的資料。" }));
  const c = v.core ?? {};
  kids.push(el("p", { className: "muted small", textContent:
    `怎麼自我進化（自動的，不用下指令）：每一圈用現在的配方和 ${c.mutants ?? 5} 個改過的配方各學一次，先用 A 半的一部分題目（A2）挑出最好的，再用 B 半決定換不換。哪種改法比較常贏會記下來，下次多試；連續 ${c.stuck_big ?? 3} 圈沒換代，就一次多改 2～3 個地方。` }));
  kids.push(el("p", { className: "muted small", textContent:
    "什麼時候跑：平日和每晚更新一起跑，另外每天凌晨（02:00–05:59）看一次；沒有新書、新回饋，設定也沒換就不跑。到頂以後（連續 5 圈沒換代、B 半答對率 97% 以上）一週最多一次。新書照樣馬上讀、馬上找得到。" }));
  kids.push(el("h3", { textContent: "AI 核心" }), el("p", { className: "small", textContent: `${c.engine ?? ""}；${c.shape ?? ""}。` }));
  if (core?.population?.length) {
    const rows = core.population.map((t) => el("tr", {},
      el("td", {}, ...(t.won ? [el("strong", { textContent: "第一名：" })] : []), t.mutation || "現任的配方"),
      el("td", { textContent: t.grown ? "長大接著學" : t.warm ? "接著學" : "從頭學" }),
      el("td", { textContent: t.a2_mrr == null ? "—" : t.a2_mrr.toFixed(4) }),
      el("td", { textContent: libPct(t.a2) }),
      el("td", { textContent: t.a2_reach == null ? "—" : libPct(t.a2_reach) })));
    kids.push(el("h3", { textContent: `自我進化：這一輪試的 ${core.population.length} 個配方` }),
      el("p", { className: "muted small", textContent: `A2 ${core.a2_n ?? 0} 題挑選：平均倒數名次（答案排第 1 得 1 分、第 2 得 1/2…）高的贏；挑戰者的配方：${core.genome || "—"}` }),
      el("div", { className: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ...["改了什麼", "怎麼學", "A2 平均倒數名次", "A2 答案在前 3 段", "看得到答案"].map((x) => el("th", { textContent: x })))),
        el("tbody", {}, ...rows))));
    // 第 13 節：這一輪的卡點和方向
    if (core.focus) {
      const why = core.focus === "第一步" ? "答案沒找到的比較多，多試改第一步的配方" : "答案找到了但沒排第一的比較多，一般的突變多一點";
      kids.push(el("p", { className: "muted small", textContent:
        `這一輪的卡點（A2，用現任的配方）：答案沒找到 ${libPct(core.miss)}、找到了沒排第一 ${libPct(core.low)} → ${why}。之前連續 ${core.stuck ?? 0} 輪沒換代${core.big ? "，這一輪放大突變（一次改 2～3 個）" : ""}。` }));
    }
  }
  if (core?.reach?.length) {
    const at = [3, 20, 50, 100];
    const rows = core.reach.map((r) => el("tr", {},
      el("td", { textContent: r.kind }), el("td", { className: "num", textContent: `${r.n}` }),
      ...r.at.map((x) => el("td", { className: "num", textContent: libPct(r.n ? x / r.n : null) }))));
    kids.push(el("h3", { textContent: "答案在 BM25 先找的前幾段裡（只記錄）" }),
      el("p", { className: "muted small", textContent: `AI 核心只看得到 BM25 先找出來的段落，答案不在裡面的題目它怎麼排都找不到。現在每題看前 ${c.pool ?? 20} 段${c.near ? `，前 ${c.near} 段補上前後段` : ""}${c.title ? `，章節標題加權 ${c.title}${c.tmatch ? "（看問題的詞對上幾成）" : ""}` : ""}${c.tdef != null ? `，「X 是什麼」的問題標題加權 ${c.tdef}` : ""}${c.tshort != null ? `，短問題標題加權 ${c.tshort}` : ""}（這張表是只用 BM25 的位置）。` }),
      el("div", { className: "table-wrap" }, el("table", {},
        el("thead", {}, el("tr", {}, ...["題型", "題數", ...at.map((k) => `前 ${k} 段`)].map((x, i) => el("th", { className: i ? "num" : "", textContent: x })))),
        el("tbody", {}, ...rows))));
  }
  if ((c.lineage ?? []).length) {
    kids.push(el("h3", { textContent: "家譜（新的在上面）" }), ...c.lineage.map((g) => el("p", { className: "small", textContent:
      `第 ${g.generation} 代${g.parent ? `（從第 ${g.parent} 代來）` : ""}，${g.adopted_at} 上線：${g.mutation || "配方不變，權重接著學"}；B 半答對率${(g.exam ?? 0) === exam ? "" : "（舊考題）"} BM25 ${libPct(g.b_base)}、上一代 ${g.b_champion == null ? "—" : libPct(g.b_champion)}、這一代 ${libPct(g.b_nn)}` })));
  }
  if ((c.elite ?? []).length) {
    kids.push(el("p", { className: "muted small", textContent: `名人堂（最近幾輪 A2 的第一名，拿來和現任的配方交配）：${c.elite.join("；")}` }));
  }
  const tried = (c.ops ?? []).filter((o) => o.tried > 0).sort((a, b) => b.weight - a.weight);
  kids.push(el("p", { className: "muted small", textContent: tried.length
    ? `改法的經驗（贏過現任配方的次數 / 試過的次數）：${tried.map((o) => `${o.name} ${o.wins}/${o.tried}`).join("、")}`
    : "改法的經驗：還沒試過，下一輪開始記。" }));
  if (core) {
    const seen = core.b_champion == null ? "—" : libPct(core.b_champion);
    kids.push(el("p", { className: "small", textContent: core.note ?? "" }));
    if (core.trained) {
      kids.push(el("p", { className: "muted small", textContent:
        `這一輪的挑戰者：${core.warm ? `從第 ${core.parent ?? "?"} 代接著學` : "從頭學"}；A 半 ${core.groups} 題（上一代答錯、加重的 ${core.hard} 題）、回饋 ${core.feedback} 則；損失 ${core.loss_first.toFixed(3)} → ${core.loss_last.toFixed(3)}。B 半答對率：BM25 ${libPct(core.b_base)}、上一代 ${seen}、挑戰者 ${libPct(core.b_nn)}（${core.b_n} 題）。` }));
    }
  }
  const mind = c.mind;
  if (mind?.read) {
    kids.push(el("h3", { textContent: "懂意思" }), el("p", { className: "small", textContent:
      `老師（本機的小模型，只在讀書和有人問問題時開）讀過 ${mind.read.toLocaleString()} 段，` +
      (mind.on ? `第 ${mind.generation} 代上線中：用字不一樣、意思一樣的段落也找得到。` : "還在考試，沒有上線；現在的找法不變。") + (mind.exam ? `${mind.exam}。` : "") + (mind.last ? `最近一次挑戰：${mind.last}。` : "") }));
  }
  const led = c.trials;
  if (led?.total) {
    kids.push(el("h3", { textContent: "試驗帳本" }), el("p", { className: "small", textContent:
      `每一次考試都記，沒過的也記：到現在 ${led.total} 次，過了 ${led.passed} 次（${led.cores.map(([n, a, b]) => `${n} ${a} 次過 ${b} 次`).join("、")}）。` +
      `試越多次，越容易碰巧考好，所以門檻越試越高：找書的核心 AI，下一個挑戰者要贏到 t ≥ ${c.next_t.toFixed(2)} 才換。` }));
    const num = (x) => (x == null ? "—" : x.toFixed(2));
    kids.push(el("details", {}, el("summary", { textContent: `最近 ${led.recent.length} 次` }), el("div", { className: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["時間", "核心", "試什麼", "結果", "t", "門檻"].map((t, i) => el("th", { textContent: t, className: i > 3 ? "num" : "" })))),
      el("tbody", {}, ...led.recent.map((x) => el("tr", {}, el("td", { textContent: x.at }), el("td", { textContent: x.core }), el("td", { textContent: `${x.what}${x.note ? `：${x.note}` : ""}` }),
        el("td", { textContent: x.passed ? "過" : "沒過" }), el("td", { className: "num", textContent: num(x.t) }), el("td", { className: "num", textContent: num(x.bar) }))))))));
  }
  const rounds = v.rounds ?? [];
  if (rounds.length) {
    const rows = rounds.slice(0, 12).map((r) => {
      const co = (r.core ?? [])[0];
      const b = (x) => (x?.b?.n ? libPct(x.b.hit / x.b.n) : "—");
      return el("tr", {}, el("td", { textContent: r.at }), el("td", { textContent: r.trigger }), el("td", { textContent: `${r.questions}${(r.exam ?? 0) === exam ? "" : "（舊考題）"}` }),
        el("td", { textContent: `${b(r.before)} → ${b(r.after)}` }), el("td", { textContent: co ? (co.generation ? `第 ${co.generation} 代（${co.used}）` : "BM25") : "—" }));
    });
    kids.push(el("h3", { textContent: "每一輪" }), el("div", { className: "table-wrap" }, el("table", {},
      el("thead", {}, el("tr", {}, ...["時間", "原因", "題數", "B 半答對率", "AI 核心"].map((t) => el("th", { textContent: t })))),
      el("tbody", {}, ...rows))));
    if (rounds.slice(0, 12).some((r) => (r.exam ?? 0) !== exam)) {
      kids.push(el("p", { className: "muted small", textContent:
        "2026-12-23 起考題改公平：同一句問題只問一次、別的段落也答得對的算對、沒有內容的標題不考。寫「舊考題」的答對率不能和新的直接比。" }));
    }
    kids.push(el("h3", { textContent: "最近一輪做的決定" }), ...(rounds[0].decisions ?? []).map((d) => el("p", { className: "small", textContent: `・${d}` })));
  }
  const checks = [];
  if (s.selftest) checks.push(`大腦固定考題 ${s.selftest.passed}/${s.selftest.total} 題答對種類（${s.selftest.at}）`);
  if (s.recheck) checks.push(`以前問不到的 ${s.recheck.total} 題，現在會 ${s.recheck.answered} 題`);
  checks.push(`學到的換個說法 ${s.rephrases ?? 0} 個；採用的對照詞 ${s.aliases ?? 0} 組、回饋加減分 ${s.boosts ?? 0} 則`);
  kids.push(el("h3", { textContent: "大腦自己檢查（每晚）" }), el("p", { className: "small", textContent: checks.join("；") }));
  kids.push(el("p", { className: "muted small", textContent: `規則和關卡都在跑之前寫好：${v.rule_doc ?? ""}。B 半拿來決定用哪一個，所以不是完全沒看過的成績；真正的檢驗是上線以後「有幫助」的比例（每季看）。` }));
  const box = $("lib-loop");
  box.className = "lib-loop";
  box.replaceChildren(...kids);
}

function renderLibRules(rules, doc) {
  const box = $("lib-rules");
  box.className = "lib-rules";
  if (!rules.length) {
    box.replaceChildren(el("p", { className: "muted", textContent: "還沒有規則。書裡有「本益比低於 15 倍」「跌破季線就賣」這種句子，讀完會先登記，再用台股 2015–2022 的資料檢驗一次（扣手續費和證交稅，和等權重比）。" }));
    return;
  }
  const passed = rules.filter((r) => r.passed === true).length;
  box.replaceChildren(
    el("p", { className: "muted small", textContent: `共登記 ${rules.length} 條、通過歷史檢驗 ${passed} 條。檢驗很多條時，有些會碰巧通過；方法和門檻見 ${doc ?? ""}。` }),
    ...rules.slice(0, 60).map((r) => {
      const w = r.valid;
      const stat = w ? `2015–2022：年化超額 ${(w.annual * 100).toFixed(1)}%、夏普 ${w.sharpe.toFixed(2)}、${w.pos_years}/${w.n_years} 年賺` : "";
      return el("div", { className: "lib-rule" },
        el("p", {}, el("strong", { textContent: r.text })),
        el("p", { className: "small", textContent: r.verdict }),
        stat ? el("p", { className: "muted small", textContent: stat }) : null,
        el("p", { className: "muted small", textContent: (r.sources ?? []).slice(0, 2).map((x) => `《${x.title}》「${x.sentence}」`).join("　") }));
    }));
}

// 搜尋電子書：書名符合的書（每一本，排隊中的也算）、內容提到的書（同時有每個詞的段落）、AI 核心排出最相關的段落。
// 先只找書名（只讀目錄，馬上回來），再找內容（書庫要在記憶體裡；伺服器剛重開時要先載入，一兩分鐘）
const libFind = { v: null, titles: 8, books: 8, seq: 0, busy: null, mode: "web", web: null, webRows: new Map(), webShow: {} };

// 在哪裡找：網路上的免費電子書（預設）或我的書庫。記在這個瀏覽器（記不住也沒關係）
const LIB_FIND_MODES = {
  web: {
    note: "只找可以合法免費下載的書：Project Gutenberg（公共領域）、Open Library／Internet Archive（公共領域的掃描書）、維基文庫（中文古籍）。受版權保護的新書找不到，也不會去找盜版網站。你打的字會送到這幾個網站；按「加入書庫」會下載到這台電腦讓大腦讀。",
    placeholder: "例如：Benjamin Graham、stock operator、論語",
  },
  lib: {
    note: "找書庫裡的書名或書裡的詞。簡體、繁體都找得到；空白分開的幾個詞要同時出現，例如「巴菲特 護城河」。還在排隊、沒讀完的書只找得到書名。",
    placeholder: "例如：巴菲特、量化投資、本益比、margin of safety",
  },
};

function setFindMode(mode, keep) {
  libFind.mode = LIB_FIND_MODES[mode] ? mode : "web";
  $("lib-mode-web").setAttribute("aria-pressed", String(libFind.mode === "web"));
  $("lib-mode-lib").setAttribute("aria-pressed", String(libFind.mode === "lib"));
  $("lib-find-note").textContent = LIB_FIND_MODES[libFind.mode].note;
  $("lib-q").placeholder = LIB_FIND_MODES[libFind.mode].placeholder;
  try {
    localStorage.setItem("fincial.libFindMode", libFind.mode);
  } catch {
    // 記不住就算了
  }
  if (!keep && $("lib-q").value.trim()) libSearch();
}

async function libSearch() {
  const q = $("lib-q").value.trim();
  const seq = ++libFind.seq;
  if (!q) {
    libFindBusy(false);
    libFind.v = null;
    libFind.web = null;
    $("lib-hits").replaceChildren();
    return;
  }
  if (libFind.mode === "web") return webSearch(q, seq);
  libFind.web = null;
  Object.assign(libFind, { v: null, titles: 8, books: 8 });
  libFindBusy(true, "正在找書名…");
  renderLibFind();
  try {
    const t = await invoke("library_search", { q, only: "titles" });
    if (seq !== libFind.seq) return; // 已經改找別的
    libFind.v = { q, titles: t.titles, content: null, hits: null };
    libFindBusy(true, t.loaded === false
      ? `正在把 ${t.read ?? ""} 本書載入記憶體再找內容（伺服器剛重開時要一兩分鐘，之後每次不到 1 秒）。書名的結果先列在下面。`
      : "正在找書裡的內容…");
    renderLibFind();
    const v = await invoke("library_search", { q });
    if (seq !== libFind.seq) return;
    libFind.v = v;
    libFindBusy(false);
    renderLibFind();
  } catch (e) {
    if (seq !== libFind.seq) return;
    libFindBusy(false);
    $("lib-hits").replaceChildren(el("p", { className: "small lib-bad", textContent: `搜尋失敗：${e?.message ?? e}` }));
  }
}

// 網路上的免費電子書：三個網站同時找，哪個先回來先列哪個
const WEB_SOURCES = [
  ["gutenberg", "Project Gutenberg", "公共領域的書，大多是英文，也有中文古籍。這個網站比較慢（10–20 秒）。"],
  ["openlibrary", "Open Library／Internet Archive", "公共領域的掃描書可以下載；其他的要用他們的帳號借閱，只能線上看。"],
  ["wikisource", "維基文庫", "中文古籍和文獻（公共領域或自由授權），下載時轉成 EPUB。法院的判決書、裁定書不列。"],
];

async function webSearch(q, seq) {
  libFind.v = null;
  if (window.__TAURI__) {
    libFindBusy(false);
    $("lib-hits").replaceChildren(el("p", { className: "muted small", textContent: "桌面版還不能找網路上的書，請用網頁版；「我的書庫」可以用。" }));
    return;
  }
  libFind.web = { q, src: Object.fromEntries(WEB_SOURCES.map(([k]) => [k, { state: "busy" }])) };
  libFind.webRows = new Map();
  libFind.webShow = {};
  libFindBusy(true, "正在找 3 個網站（Project Gutenberg 比較慢，大約 15 秒）…");
  renderWebFind();
  await Promise.all(WEB_SOURCES.map(async ([k]) => {
    let r;
    try {
      const v = await invoke("web_books", { q, source: k });
      r = v.error ? { state: "bad", error: v.error } : { state: "ok", books: v.books ?? [], seconds: v.seconds };
    } catch (e) {
      r = { state: "bad", error: `${e?.message ?? e}` };
    }
    if (seq !== libFind.seq) return;
    libFind.web.src[k] = r;
    const left = WEB_SOURCES.filter(([x]) => libFind.web.src[x].state === "busy").map(([, name]) => name);
    libFindBusy(left.length > 0, `還在找：${left.join("、")}`);
    renderWebFind();
  }));
}

function renderWebFind() {
  const w = libFind.web;
  if (!w) return;
  const kids = [libFind.busy?.node ?? null];
  for (const [k, name, about] of WEB_SOURCES) {
    const r = w.src[k];
    const free = r.books?.filter((b) => b.files?.length).length ?? 0;
    kids.push(el("h3", { textContent: r.state === "busy" ? `${name}：搜尋中…`
      : r.state === "bad" ? `${name}：沒有找成`
        : r.books.length ? `${name}：找到 ${r.books.length} 本，可以下載 ${free} 本` : `${name}：沒有找到` }));
    if (r.state === "bad") kids.push(el("p", { className: "small lib-bad", textContent: r.error }));
    if (r.state === "ok" && r.books.length) {
      const n = libFind.webShow[k] ?? 5;
      kids.push(...r.books.slice(0, n).map(webBookRow));
      if (r.books.length > n) {
        kids.push(el("button", { type: "button", className: "linkish small", textContent: `再列出 ${Math.min(r.books.length - n, 10)} 本（還有 ${r.books.length - n} 本）`,
          onclick: () => { libFind.webShow[k] = n + 10; renderWebFind(); } }));
      }
    } else {
      kids.push(el("p", { className: "muted small", textContent: about }));
    }
  }
  $("lib-hits").replaceChildren(...kids);
}

const mbText = (bytes) => `${(bytes / 1048576).toFixed(1)} MB`;

// 網路上的一本：網址、可以直接下載的檔、加入書庫（下載到這台電腦，排隊讓大腦讀）。同一次搜尋裡沿用同一列（加入書庫的進度不會不見）
function webBookRow(b) {
  const key = `${b.source}|${b.url}`;
  const old = libFind.webRows.get(key);
  if (old) return old;
  const meta = [b.authors?.join("、"), b.year, b.lang].filter(Boolean).join(" · ");
  const note = el("p", { className: "muted small" });
  const best = b.files?.[0];
  const add = best ? el("button", { type: "button", className: "linkish small", textContent: "加入書庫（讓大腦讀）", onclick: async (e) => {
    const btn = e.target;
    btn.disabled = true;
    btn.textContent = "下載中…";
    note.textContent = `從 ${new URL(best.url).host} 下載 ${best.kind}${best.bytes ? `（${mbText(best.bytes)}）` : ""}，下載完會排隊等著讀。`;
    try {
      const m = await invoke("library_fetch", { url: best.url, title: b.title, author: b.authors?.[0] ?? "" });
      btn.textContent = "已加入書庫";
      note.textContent = `已加入書庫：${m.name}（${mbText(m.bytes)}），排隊等著讀；讀完以後，大腦回答問題時就會用到。`;
      loadLibrary().catch(() => {});
    } catch (err) {
      btn.disabled = false;
      btn.textContent = "加入書庫（讓大腦讀）";
      note.textContent = `沒有加入：${err?.message ?? err}`;
    }
  } }) : null;
  const node = el("div", { className: "lib-book" },
    el("div", { className: "row-between" }, el("strong", { textContent: b.title }),
      el("span", { className: `lib-st ${best ? "ok" : "wait"}`, textContent: best ? "可以下載" : "只能線上看" })),
    meta ? el("p", { className: "muted small", textContent: meta }) : null,
    el("p", { className: "small", textContent: b.access }),
    el("p", { className: "small lib-weburl" }, "網址：", el("a", { href: b.url, target: "_blank", rel: "noopener noreferrer", textContent: b.url })),
    el("div", { className: "lib-actions" },
      ...(b.files ?? []).map((f) => el("a", { href: f.url, target: "_blank", rel: "noopener noreferrer", className: "small",
        textContent: `下載 ${f.kind}${f.bytes ? `（${mbText(f.bytes)}）` : ""}` })),
      add),
    note);
  libFind.webRows.set(key, node);
  return node;
}

// 搜尋中：按鈕改成「搜尋中…」，結果上面一行轉圈、已經找了幾秒、在做什麼
function libFindBusy(on, note) {
  const btn = $("lib-search");
  btn.textContent = on ? "搜尋中…" : "找";
  btn.classList.toggle("busy", on);
  if (!on) {
    clearInterval(libFind.busy?.tick);
    libFind.busy = null;
    return;
  }
  if (!libFind.busy) {
    const time = el("strong", { textContent: "搜尋中…" });
    const what = el("span", { className: "small" });
    const t0 = Date.now();
    const tick = setInterval(() => { time.textContent = `搜尋中… ${Math.round((Date.now() - t0) / 1000)} 秒`; }, 1000);
    libFind.busy = { tick, what, node: el("div", { className: "lib-busy", role: "status" }, el("span", { className: "spin", ariaHidden: "true" }), time, what) };
  }
  libFind.busy.what.textContent = note ?? "";
}

// 把摘錄裡找到的字標出來：marks＝[第幾個字起, 到第幾個字前]（照 Unicode 字元算）
function marked(text, marks) {
  const chars = Array.from(text ?? "");
  const out = [];
  let at = 0;
  for (const [a, b] of marks ?? []) {
    if (a > at) out.push(chars.slice(at, a).join(""));
    out.push(el("mark", { textContent: chars.slice(a, b).join("") }));
    at = b;
  }
  if (at < chars.length) out.push(chars.slice(at).join(""));
  return out;
}

const libWhere = (p) => [p.chapter, p.page ? `第 ${p.page} 頁` : ""].filter(Boolean).join("，");

function libMore(left, step, onclick) {
  return left > 0 ? el("button", { type: "button", className: "linkish small", textContent: `再列出 ${Math.min(left, step)} 本（還有 ${left} 本）`, onclick }) : null;
}

function renderLibFind() {
  if (libFind.mode === "web" && libFind.web) return renderWebFind();
  const v = libFind.v;
  const busy = libFind.busy?.node ?? null;
  if (!v) {
    fill($("lib-hits"), ...(busy ? [busy] : []));
    return;
  }
  const byId = new Map((lib.data?.books ?? []).map((m) => [m.id, m]));
  const t = v.titles ?? { n: 0, books: [] };
  const pending = !v.content;
  const c = v.content ?? { n_books: 0, n_passages: 0, books: [] };
  const titleRows = t.books.slice(0, libFind.titles).map((m) => libFindTitle(byId.get(m.id) ?? m));
  const bookRows = c.books.slice(0, libFind.books).map((b) => libFindBook(b, !c.partial));
  const head = pending ? "內容提到的書：搜尋中…" : c.n_books
    ? (c.partial ? `沒有一段同時有全部的詞；有部分詞的書：${c.n_books} 本` : `內容提到的書：${c.n_books} 本、共 ${c.n_passages} 段`)
    : "內容提到的書：沒有";
  fill($("lib-hits"), 
    busy,
    el("h3", { textContent: t.n ? `書名符合：${t.n} 本` : "書名符合：沒有" }),
    ...titleRows,
    libMore(t.books.length - titleRows.length, 20, () => { libFind.titles += 20; renderLibFind(); }),
    t.n > t.books.length ? el("p", { className: "muted small", textContent: `書名符合的太多，只列前 ${t.books.length} 本；多打幾個字可以找得更準。` }) : null,
    el("h3", { textContent: head }),
    c.n_books ? el("p", { className: "muted small", textContent: c.partial ? "照有部分詞的段落數排，多的在前。" : "照提到的段落數排，多的在前；每本列最相關的幾段。" }) : null,
    ...bookRows,
    libMore(c.books.length - bookRows.length, 20, () => { libFind.books += 20; renderLibFind(); }),
    c.n_books > c.books.length ? el("p", { className: "muted small", textContent: `只列前 ${c.books.length} 本。` }) : null,
    ...(v.hits?.length ? [el("h3", { textContent: "最相關的段落（AI 核心排的）" }),
      ...v.hits.slice(0, 5).map((h) => el("div", { className: "lib-hit" },
        el("p", {}, el("strong", { textContent: `《${h.title}》` }), libWhere(h)),
        el("p", {}, ...marked(h.text, h.marks)),
        h.url ? el("div", { className: "lib-actions" }, el("a", { href: h.url, target: "_blank", rel: "noopener noreferrer", className: "small", textContent: "看原文" })) : null))] : []));
}

// 書名符合的一本：狀態、讀到哪裡；讀完的可以看內容
function libFindTitle(m) {
  const facts = m.status === "已讀"
    ? [m.lang, m.pages ? `${m.pages} 頁` : "", `${m.chapters} 章、${m.passages} 段`, m.read_at ? `${m.read_at} 讀完` : ""]
    : m.status === "排隊中"
      ? [m.queue != null ? `排隊中，前面還有 ${m.queue} 本` : "排隊中", m.needs_ocr ? "掃描檔，等其他書讀完再 OCR" : "", `${(m.bytes / 1048576).toFixed(1)} MB`]
      : m.status === "讀取中" ? [`讀到 ${libProgress(m)}%`, m.step] : [m.error || m.status];
  const detail = el("div", { className: "lib-detail", hidden: true });
  return el("div", { className: "lib-book" },
    el("div", { className: "row-between" }, el("strong", { textContent: libTitle(m) }),
      el("span", { className: `lib-st ${LIB_ST[m.status] ?? "wait"}`, textContent: m.status })),
    m.name && m.name !== libTitle(m) ? el("p", { className: "muted small", textContent: m.name }) : null,
    el("p", { className: "muted small", textContent: facts.filter(Boolean).join("　") }),
    el("div", { className: "lib-actions" },
      m.status === "已讀" ? el("button", { type: "button", className: "linkish small", textContent: "看內容", onclick: (e) => toggleBook(m.id, detail, e.target) }) : null,
      ...libFileLinks(m.id, m.ext, detail)),
    detail);
}

// 原檔：PDF、圖片可以直接打開；每一本都可以下載；網頁版另外給網址（可以複製到同一個網路的其他裝置，一樣要密碼）
const LIB_INLINE = ["pdf", "png", "jpg", "jpeg", "gif", "webp", "bmp"];
function libFileLinks(id, ext, box) {
  const url = `api/library_file?id=${encodeURIComponent(id)}`;
  if (window.__TAURI__) {
    return [el("button", { type: "button", className: "linkish small", textContent: "下載原檔", onclick: async (e) => {
      const btn = e.target;
      btn.disabled = true;
      btn.textContent = "存檔中…";
      try {
        const to = await invoke("library_download", { id });
        btn.textContent = "已存到下載資料夾";
        box.before(el("p", { className: "muted small", textContent: `已存到 ${to}` }));
      } catch (err) {
        btn.textContent = "下載原檔";
        showError(err);
      } finally {
        btn.disabled = false;
      }
    } })];
  }
  const full = new URL(`${url}&dl=1`, location.href).href;
  let shown = null;
  return [
    LIB_INLINE.includes((ext ?? "").toLowerCase()) ? el("a", { href: url, target: "_blank", rel: "noopener", className: "small", textContent: "打開原檔" }) : null,
    el("a", { href: `${url}&dl=1`, download: "", className: "small", textContent: "下載原檔" }),
    el("button", { type: "button", className: "linkish small", textContent: "網址", onclick: () => {
      if (shown) {
        shown.remove();
        shown = null;
        return;
      }
      shown = el("input", { className: "lib-url", type: "text", readOnly: true, value: full, ariaLabel: "原檔的網址", onfocus: (e) => e.target.select() });
      box.before(shown);
      shown.focus();
    } }),
  ];
}

// 內容提到的一本：幾段提到、最相關的幾段（找到的字標出來）
function libFindBook(b, all) {
  const detail = el("div", { className: "lib-detail", hidden: true });
  const share = b.of ? (b.n / b.of) * 100 : 0;
  return el("div", { className: "lib-book" },
    el("div", { className: "row-between" }, el("strong", { textContent: `《${b.title}》` }),
      el("span", { className: "muted small", textContent: `${b.n} 段` })),
    el("p", { className: "muted small", textContent: `全書 ${b.of} 段，${share < 0.1 ? "不到 0.1" : share.toFixed(1)}% 的段落${all ? "提到" : "有部分詞"}` }),
    ...b.passages.map((p) => el("div", { className: "lib-find-p" },
      libWhere(p) ? el("p", { className: "muted small", textContent: libWhere(p) }) : null,
      el("p", {}, ...marked(p.text, p.marks)))),
    el("div", { className: "lib-actions" },
      el("button", { type: "button", className: "linkish small", textContent: "看內容", onclick: (e) => toggleBook(b.book, detail, e.target) }),
      ...libFileLinks(b.book, b.ext, detail)),
    detail);
}

// 上傳：網頁版用 XMLHttpRequest（看得到上傳進度），桌面版直接送檔案的位元組
function uploadOne(file, onProgress) {
  if (window.__TAURI__) {
    return file.arrayBuffer().then((buf) => window.__TAURI__.core.invoke("library_upload", new Uint8Array(buf), { headers: { "x-name": encodeURIComponent(file.name) } }));
  }
  return new Promise((resolve, reject) => {
    const x = new XMLHttpRequest();
    x.open("POST", `api/library_upload?name=${encodeURIComponent(file.name)}`);
    x.setRequestHeader("X-Fincial-Write", "1");
    x.setRequestHeader("Content-Type", "application/octet-stream");
    x.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100));
    };
    x.onload = () => (x.status === 200 ? resolve(JSON.parse(x.responseText)) : reject(x.responseText || `HTTP ${x.status}`));
    x.onerror = () => reject("連線中斷");
    x.send(file);
  });
}

// 檔名像帳號密碼、金鑰的不送出（和伺服器的 looks_secret 同一份字）
const SECRET_WORDS = ["id_pw", "idpw", "id&pw", "id-pw", "password", "passwd", "密碼", "密码", "帳號", "账号", "credential", "secret", "token", "金鑰", "密钥", "私鑰", "私钥", "api key", "apikey", "api_key", ".env", "id_rsa", ".pem", ".key", "wallet", "助記詞", "助记词", "seed phrase", "mnemonic"];
const looksSecret = (name) => SECRET_WORDS.some((w) => name.toLowerCase().includes(w));

// 上傳前先過濾：隱藏檔、檔名像帳號密碼的、不是文件的都不送出（資料夾裡常有很多別的檔）
function pickDocs(files) {
  const exts = new Set(lib.data?.exts ?? []);
  const keep = [];
  const skip = { secret: 0, other: 0, hidden: 0 };
  for (const f of files) {
    const name = f.name ?? "";
    const ext = name.includes(".") ? name.split(".").pop().toLowerCase() : "";
    if (name.startsWith(".")) skip.hidden += 1;
    else if (looksSecret(name)) skip.secret += 1;
    else if (exts.size && ext && !exts.has(ext)) skip.other += 1;
    else keep.push(f);
  }
  const parts = [];
  if (skip.secret) parts.push(`檔名像帳號密碼 ${skip.secret} 個（為了安全不送出）`);
  if (skip.other) parts.push(`不是文件 ${skip.other} 個`);
  if (skip.hidden) parts.push(`隱藏檔 ${skip.hidden} 個`);
  if (parts.length) $("lib-uploads").prepend(el("p", { className: "muted small", textContent: `略過：${parts.join("、")}。` }));
  return keep;
}

async function uploadFiles(all) {
  if (!lib.data) await loadLibrary().catch(() => {});
  const files = pickDocs(all);
  for (const f of files) {
    const bar = el("progress", { max: 100, value: 0 });
    const msg = el("span", { className: "muted small", textContent: "上傳中…" });
    $("lib-uploads").prepend(el("div", { className: "lib-up" }, el("span", { textContent: f.name }), bar, msg));
    if (f.size > lib.maxMb * 1048576) {
      msg.textContent = `沒有上傳：超過 ${sizeText(lib.maxMb)}`;
      msg.className = "small lib-bad";
      continue;
    }
    try {
      const m = await uploadOne(f, (p) => { bar.value = p; });
      bar.value = 100;
      msg.textContent = `放進書庫了，排隊讀（${m.id}）`;
    } catch (e) {
      msg.textContent = `沒有上傳：${e?.message ?? e}`;
      msg.className = "small lib-bad";
    }
    loadLibrary().catch(() => {});
  }
}

// 拖進來的檔案；拖的是資料夾就走進去拿裡面全部的檔（要在 drop 事件裡馬上取 entry，所以第一段不能等）
async function droppedFiles(dt) {
  const entries = [...(dt?.items ?? [])].map((i) => i.webkitGetAsEntry?.()).filter(Boolean);
  if (!entries.length) return [...(dt?.files ?? [])];
  const out = [];
  const walk = async (entry) => {
    if (entry.isFile) {
      out.push(await new Promise((res, rej) => entry.file(res, rej)));
    } else if (entry.isDirectory) {
      const reader = entry.createReader();
      for (;;) {
        const batch = await new Promise((res, rej) => reader.readEntries(res, rej));
        if (!batch.length) break;
        for (const x of batch) await walk(x);
      }
    }
  };
  for (const x of entries) await walk(x);
  return out;
}

function setupLibrary() {
  const drop = $("lib-drop");
  const input = $("lib-file");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      input.click();
    }
  });
  input.addEventListener("change", () => {
    const files = [...input.files];
    input.value = "";
    if (files.length) uploadFiles(files);
  });
  drop.addEventListener("dragover", (e) => {
    e.preventDefault();
    drop.classList.add("over");
  });
  drop.addEventListener("dragleave", () => drop.classList.remove("over"));
  drop.addEventListener("drop", (e) => {
    e.preventDefault();
    drop.classList.remove("over");
    droppedFiles(e.dataTransfer).then((files) => {
      if (files.length) uploadFiles(files);
    }).catch(showError);
  });
  const dir = $("lib-dir");
  $("lib-dir-btn").addEventListener("click", () => dir.click());
  dir.addEventListener("change", () => {
    const files = [...dir.files];
    dir.value = "";
    if (files.length) uploadFiles(files);
  });
  $("lib-search").addEventListener("click", libSearch);
  $("rss-find").addEventListener("click", () => findFeeds().catch(showError));
  $("rss-q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      findFeeds().catch(showError);
    }
  });
  $("lib-mode-web").addEventListener("click", () => setFindMode("web"));
  $("lib-mode-lib").addEventListener("click", () => setFindMode("lib"));
  let saved = "web";
  try {
    saved = localStorage.getItem("fincial.libFindMode") || "web";
  } catch {
    // 記不住就用預設
  }
  setFindMode(saved, true);
  $("lib-done-q").addEventListener("input", () => {
    lib.doneShow = 50;
    renderLibDone(lib.data?.books ?? []);
  });
  $("lib-q").addEventListener("input", () => {
    if (!$("lib-q").value.trim()) {
      libFind.v = null;
      $("lib-hits").replaceChildren();
    }
  });
  $("lib-q").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      libSearch();
    }
  });
}

// ---------------------------------------------------------------- 分頁

function selectTab(name) {
  for (const b of document.querySelectorAll(".tabs button")) {
    b.setAttribute("aria-selected", String(b.dataset.tab === name));
  }
  for (const s of document.querySelectorAll(".tab")) {
    s.hidden = s.id !== `tab-${name}`;
  }
  todoPlace(name);
  if (name === "holdings") loadHoldPlan().catch(showError);
  if (name === "eval") {
    loadEvaluation().catch(showError);
    loadModel().catch(showError);
    loadThink().catch(showError);
  }
  if (name === "advice") loadAdvice().catch(showError);
  if (name === "warrants") loadWarrants().catch(showError);
  if (name === "summary") loadSummary().catch(showError);
  if (name === "stocklights") loadStockLights().catch(showError);
  if (name === "chat") startChat();
  if (name === "library") {
    loadLibrary().catch(showError);
    loadFeeds().catch(showError);
    loadWiki().catch(showError);
  }
}

window.addEventListener("DOMContentLoaded", () => {
  for (const b of document.querySelectorAll(".tabs button")) {
    b.addEventListener("click", () => selectTab(b.dataset.tab));
  }
  $("search").addEventListener("input", search);
  $("chat-send").addEventListener("click", sendChat);
  $("chat-clear").addEventListener("click", clearChat);
  setupLibrary();
  $("chat-input").addEventListener("keydown", (e) => {
    // 中文輸入法選字時按 Enter 不送出；Shift+Enter 換行（貼程式時用）
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      sendChat();
    }
  });
  $("chat-input").addEventListener("input", growChatInput);
  $("calc").addEventListener("click", runDecision);
  for (const id of ["holdings", "target"]) {
    $(id).addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.isComposing) {
        e.preventDefault();
        runDecision();
      }
    });
  }
  try {
    $("holdings").value = localStorage.getItem(HOLDINGS_KEY) ?? "";
    $("target").value = localStorage.getItem(TARGET_KEY) ?? "15";
  } catch (_) {
    /* 無法讀取時使用預設值 */
  }
  // 網址帶 ?q=2330 時直接查詢（方便加入書籤）
  const q = new URLSearchParams(location.search).get("q");
  if (q) $("search").value = q;
  loadRisk().catch(showError);
  loadHealth().catch(() => {});
  todoPlace("summary");
  // 開頁畫完後，背景先抓線圖資料（操作建議、個股燈號分頁要用），切過去時就不用等
  loadSummary().catch(showError).finally(() => setTimeout(() => load("chart_compare").catch(() => {}), 300));
});

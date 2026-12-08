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
const invoke = window.__TAURI__
  ? (cmd, args) => window.__TAURI__.core.invoke(cmd, args)
  : async (cmd, args) => readJson(await (args === undefined
    ? fetch(`api/${cmd}`)
    : fetch(`api/${cmd}`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(args) })));

// boot.js 在開頁時先開始抓的資料（只有網頁版）；每份只用一次，之後照常抓
const early = (!window.__TAURI__ && window.__early) || {};
function take(cmd) {
  const res = early[cmd];
  delete early[cmd];
  return res ? res.then(readJson) : invoke(cmd);
}
// 每晚更新一次的大份資料：同一次開頁時各分頁共用，切換分頁不再重新下載（10 分鐘後或重新整理頁面就重抓）。
// 同時要同一份資料只抓一次；抓失敗的不留，下次再試。畫面只讀這些資料、不改動它們。
const SHARED = new Set(["risk", "advice", "live_review", "stock_turning", "chart_compare", "warrants", "turning", "next5"]);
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
// 照過去走勢比對的上漲／下跌（docs/preregistration/chart_up_down.md；校正成過去實際發生的比例）
const upCell = (x) => probCell(x.prob?.up, x.prob?.up_label ?? "有歷史驗證");
const downCell = (x) => (x.prob?.up == null ? "—" : probCell(1 - x.prob.up, x.prob?.up_label ?? "有歷史驗證"));
const turnCell = (x) => (x.position && x.prob ? `${comingDir(x.position)} ${probCell(x.prob.turn, x.prob.turn_label)}` : "—");
// 一週內確認轉向的機會（docs/preregistration/turn_week.md；方向和一個月的相同，只寫機會）
const turn5Cell = (x) => (x.position ? probCell(x.prob?.turn5, x.prob?.turn5_label) : "—");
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
    const probs = [[turnCell(x)], [upCell(x), "num"], [downCell(x), "num"], [probCell(x.prob?.beat), "num"], [probCell(x.prob?.extreme), "num"]];
    if (!p) return [[`${x.stock_id} ${x.name}`], [lightEl(x)], ...probs, ["—"]];
    const where = swingSentence({
      fromHigh: p.from_high, pivotDate: p.pivot_date, pivotPrice: p.pivot_price,
      extDate: p.ext_date, extPrice: p.ext_price, latest: p.latest, confirm: p.confirm,
      retDate: p.ret_date, retPrice: p.ret_price, retDays: p.ret_days,
    }, stl.as_of);
    return [[`${x.stock_id} ${x.name}`], [lightEl(x)], ...probs, [where]];
  });
  return summaryCard(`我的持股（${held.length} 檔，資料到 ${stl.as_of}）`, [
    simpleTable([["股票"], ["接下來：燈號（和平常比）"], ["接下來一個月：轉折（確認轉向）"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], ["接下來一個月：跑贏大盤", "num"], ["接下來一個月：暴漲暴跌", "num"],
      ["現在：位置與確認價位"]], rows),
    Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "持股是你在「我的持股」分頁輸入的（只存在這個瀏覽器）。" + PROB_NOTE + mirrorNote(held.map((id) => all.get(id)))
        + LIGHT_NOTE + "每檔股票要漲跌多少才算轉向，依它最近的漲跌幅度而定（至少 10%）；大盤是加權指數漲跌 10% 就算轉向。"
        + "價格是還原除權息後的價格。這是模型的判斷，不是投資建議。",
    }),
  ]);
}

// 個股燈號對照（觀察的股票＋自選清單）：代號 → 燈號資料；side（看多／看空）有給時，另外標出和模型一不一致
const lightMap = (stl) => new Map([...(stl?.stocks ?? []), ...(stl?.watch ?? [])].map((x) => [x.stock_id, x]));
// 方向型權證和燈號一不一致的白話說明；名單已經只列一致的股票時（d.light_rule，2026-12-03 起），改說明這個規則
function lightAgree(top, lights, d = null) {
  // 2026-12-04 起（使用者要求）：照虛線、和燈號一致的前 10 檔；操作建議的做多、做空名單直接用這份（同一天使用者要求兩邊個股一致）
  if (d?.rule === "虛線") {
    const n = (s) => (d.top ?? []).filter((c) => c.side === s).length;
    const few = [["看多", "看好"], ["看空", "不看好"]].filter(([s]) => n(s) < 10).map(([s, t]) => (n(s) ? `${t}只有 ${n(s)} 檔` : `${t}沒有`));
    const days = d.dash_days ?? 15;
    const floor = d.min_feasibility;
    const skipped = floor == null ? "" : [["看多", "看好"], ["看空", "不看好"]].filter(([s]) => d.skipped_low?.[s])
      .map(([s, t]) => `${t}跳過 ${d.skipped_low[s]} 檔不建議的`).join("、");
    return `操作建議的做多、做空就是這份名單的看好、不看好（你要求的，2026-12-04 起）。挑法：${d.light_rule ? `${SIDE_WORDS.up}的股票裡，` : ""}`
      + `上漲虛線第 ${days} 天漲最多的買認購；${d.light_rule ? `${SIDE_WORDS.down}的股票裡，` : ""}下跌虛線第 ${days} 天跌最多的買認售；`
      + (d.light_rule ? "灰燈兩邊都不挑；" : "")
      + `各前 10 檔，沒有符合條件權證的股票跳過${floor == null ? "；權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）" : `，最好的權證可行機率不到 ${pct(floor)}（不建議）的也跳過（你要求的）`}`
      + `${few.length || skipped ? `（今天${[skipped, few.join("、")].filter(Boolean).join("；")}）` : ""}。`
      + (d.light_rule ? "" : "這次讀不到個股燈號，所以沒有篩燈號。")
      + "虛線的方向沒有通過歷史檢驗（照虛線排猜不出之後的漲跌），有歷史驗證的方向機率是「一個月後比現在高／低的機會」；"
      + "可行機率不押方向，只看權證本身貴不貴，只供參考。";
  }
  if (d?.light_rule) {
    const few = [["看多", "看好"], ["看空", "不看好"]].filter(([s]) => (d.top ?? []).filter((c) => c.side === s).length < 5).map(([, t]) => t);
    return `名單只列和個股燈號一致的股票（你要求的規則，2026-12-03 起；紙上交易也照這個名單）：看好的只列${SIDE_WORDS.up}，`
      + `不看好的只列${SIDE_WORDS.down}。`
      + (d.bullish_agree == null ? "" : `今天模型看好的 ${d.bullish} 檔中有 ${d.bullish_agree} 檔一致，不看好的 ${d.bearish} 檔中有 ${d.bearish_agree} 檔一致`)
      + (few.length ? `；${few.join("、")}一致的不到 5 檔，只列一致的。` : "。")
      + "一致不代表比較準：這個規則是讓名單和燈號不互相矛盾。";
  }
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
const dirChance = (lights, c) => {
  const u = lights.get(c.stock_id)?.prob?.up;
  return u == null ? "—" : pct(c.side === "看多" ? u : 1 - u);
};

// 燈號（2026-12-08 起只說未來的機會，使用者要求「燈號不要表示過去的狀況，要說明未來發生的可能機率」；
// docs/preregistration/future_lights.md）：七種，由紅到綠。紅色系＝往上的機會比平常高、綠色系＝往下的機會比平常高、
// 灰＝和平常差不多；深淺是差多少。資料裡就是畫面上的名稱。大盤看之後 5 個交易日漲、跌超過 2% 的機會；
// 個股看一個月（20 個交易日）後比現在高的機會；跟著大盤的 ETF 照大盤燈號（00632R 反過來）。這是機會，不是買賣建議。
// 個股一週內確認轉向的機會 50% 以上（有歷史驗證，和今日重點的轉向名單相同）時，改成半紅半綠的轉折燈，加箭頭：↓由上轉下、↑由下轉上
const LIGHTS = ["深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠"];
const LIGHT_CODE = Object.fromEntries(LIGHTS.map((l, i) => [l, String(i + 1)]));  // 燈號歷程的代號：1 深紅 … 7 深綠
const LIGHT_SIDE = { 深紅: 1, 紅: 1, 淺紅: 1, 灰: 0, 淺綠: -1, 綠: -1, 深綠: -1 };
const SIDE_WORDS = { up: "紅色系燈號（深紅、紅、淺紅：上漲的機會比平常高）", down: "綠色系燈號（淺綠、綠、深綠：上漲的機會比平常低）" };
const LIGHT_DEGREE = { 深紅: "高很多", 紅: "高不少", 淺紅: "高一些", 淺綠: "高一些", 綠: "高不少", 深綠: "高很多" };
const LIGHT_NOTE = "燈號只說接下來的機會（和平常比），不說過去的走勢；這是機會，不是買賣建議。";
const lightName = (l) => l ?? "—";
const TURN_LIGHT_P = 0.5;
function lightTurn(x) {
  const p = x?.prob;
  if (!x || x.light_from || p?.turn5 == null || p.turn5_label !== "有歷史驗證" || p.turn5 < TURN_LIGHT_P) return null;
  return x.state > 0 ? "down" : "up";
}
function lightOf(x) {
  const t = lightTurn(x);
  return t === "down" ? "↓由上轉下" : t === "up" ? "↑由下轉上" : lightName(x?.light);
}
// 燈號說的是什麼（滑鼠移上去、大腦和卡片都用同樣的說法）：個股是一個月後比現在高的機會和平常比，ETF 跟著大盤
function lightWhy(x) {
  const l = x?.light;
  if (!l) return "沒有燈號：這檔一個月後比現在高的機會沒有歷史驗證（僅供參考），所以不給燈號。";
  if (x.light_from === "TAIEX") {
    return `${l}：跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}（大盤之後 5 個交易日漲、跌超過 2% 的機會和平常比，有歷史驗證）。這是機會，不是買賣建議。`;
  }
  const up = x.prob?.up, base = x.light_base;
  const lead = LIGHT_SIDE[l] > 0 ? `上漲的機會比平常${LIGHT_DEGREE[l]}` : LIGHT_SIDE[l] < 0 ? `上漲的機會比平常低（下跌的機會${LIGHT_DEGREE[l]}）`
    : "上漲的機會和平常差不多";
  return `${l}：一個月後${lead}——比現在高的機會 ${pct(up)}${base == null ? "" : `（平常 ${pct(base)}）`}，有歷史驗證。這是機會，不是買賣建議。`;
}
// 轉折燈：上半淺紅、下半淺綠
function turnDot() {
  const svg = svgEl("svg", { viewBox: "0 0 12 12", "aria-hidden": "true", class: "lt-dot" });
  svg.append(svgEl("path", { d: "M1 6 A5 5 0 0 1 11 6 Z", class: "lh-c lv-3" }), svgEl("path", { d: "M1 6 A5 5 0 0 0 11 6 Z", class: "lh-c lv-5" }));
  return svg;
}
function lightDot(x) {
  if (lightTurn(x)) return turnDot();
  const svg = svgEl("svg", { viewBox: "0 0 12 12", "aria-hidden": "true", class: "lt-dot" });
  svg.append(svgEl("circle", { cx: 6, cy: 6, r: 5, class: `lh-c lv-${LIGHT_CODE[x?.light] ?? "N"}` }));
  return svg;
}
function lightEl(x, suffix = "") {
  const span = document.createElement("span");
  span.className = "lt";
  if (x?.light) span.append(lightDot(x));
  span.append(document.createTextNode(`${lightOf(x)}${suffix}`));
  const t = lightTurn(x);
  span.title = (t ? `一週內確認轉${t === "down" ? "跌" : "漲"}的機會 ${pct(x.prob.turn5)}（有歷史驗證）。燈號 ` : "") + lightWhy(x);
  return span;
}

// 和名單的方向比：看多要紅色系、看空要綠色系；灰的兩邊都不算
function lightText(x, side) {
  if (!x) return "—";
  if (!side) return lightEl(x);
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
const PROB_NOTE = HEAD_NOTE + "「轉折」（一個月內確認轉向的機會）是兩個方法的平均：用預估的漲跌幅度算股價一個月內碰到確認價位的機會，"
  + "以及找過去離確認價位差不多遠、走勢形狀最像的 200 個例子，看它們一個月內有幾成確認轉向；2016 年起驗證過（說 50% 的，實際 49%）。"
  + "「一週內確認轉向的機會」用同樣兩個方法，只看 5 個交易日；2016 年起驗證過（說 50% 以上的平均 62%，實際 61%）。"
  + "大部分股票離確認價位很遠，一週內的機會接近 0。"
  + "「跑贏大盤的機會」來自方向模型（準確度不高，但說 60% 的實際約 60%）；「暴漲暴跌機會」來自風險模型（平常約 10%，不代表方向）。"
  + "「上漲／下跌」照過去走勢比對：找走勢最像的 200 個過去例子，看一個月後有幾成比當時高，再校正成過去實際發生的比例。"
  + "平常一檔股票約 52%；大多數股票在 52–56% 之間；最高的一組（65%），過去長得像的例子 2021 年起有 68% 真的上漲。";
const nearNote = () => PROB_NOTE + "就算轉向了，也不代表會繼續往那個方向走：剛確認轉向後的一個月，漲跌跟丟銅板差不多。";

// ---------------------------------------------------------------- 今日風險

async function loadRisk() {
  const [r, adv] = await Promise.all([load("risk"), load("advice").catch(() => null)]);
  riskReport = r;
  $("meta").textContent = `大盤資料到 ${r.market_date}・個股資料到 ${r.panel_date}`;
  const m = r.market;
  const state = $("state");
  state.textContent = STATE_LABEL[m.state] ?? m.state;
  state.className = `badge ${m.state}`;
  $("m-vol").textContent = monthly(m.pred_vol);
  $("m-past").textContent = `最近一個月實際約上下 ${monthly(m.past_vol)}；平常約上下 4–6%`;
  // 大漲超過 3%：和今日重點、操作建議同一個數字（照上線結果自動校正過的話是調整後的）；日期不同或讀不到時用風險模型的紀錄
  const bu = adv?.direction?.big_up;
  $("m-up").textContent = pct(bu?.p != null && bu.date === r.market_date ? bu.p : m.p_up);
  // 大跌超過 5%：和今日重點、操作建議同一個數字（大跌模型，有歷史驗證）；風險模型自己的大跌機率沒有通過驗證，
  // 只留在紀錄裡（風險預測對帳）。大跌模型沒有資料時才退回風險模型的數字（一致性檢查發現兩個數字，使用者 2026-12-03 決定統一）
  const bd = adv?.direction?.big_down;
  if (bd?.p != null) {
    const high = bd.calib_max != null && bd.p > bd.calib_max ? "；比過去驗證過的都高，實際可能比較低" : "";
    $("m-down").textContent = pct(bd.p);
    $("m-down-hint").textContent = `有歷史驗證（大跌模型）；平常約 ${pct(bd.base)}${high}${bd.date && bd.date !== r.market_date ? `（${bd.date} 的資料）` : ""}`;
  } else {
    $("m-down").textContent = pct(m.p_down);
    $("m-down-hint").textContent = "大跌模型今天沒有資料，暫時顯示風險模型的數字（沒有通過驗證，僅供參考）";
  }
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

function parseHoldings(text) {
  return text.split(/[\s,，、]+/).map((s) => s.trim()).filter(Boolean);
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
      `股票少於 30 檔：過去隨便挑 ${w.sample_size} 檔放一年，有 ${pct(w.p_lag_10pct)} 的機會比「100 檔平均分散」少賺 10% 以上，` +
      `${pct(w.p_miss_top10)} 的機會完全沒挑到漲最多的那一成股票。賺錢常集中在少數股票，挑不準時，多分散或以 ETF 為主比較安全。`));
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

let evalLoaded = false;
async function loadEvaluation() {
  if (evalLoaded) return;
  const list = await invoke("evaluation");
  evalLoaded = true;
  $("eval-list").replaceChildren(...list.map((v) => {
    const div = document.createElement("div");
    div.className = "eval";
    const h = document.createElement("h3");
    h.textContent = `${v.model_version}（${v.first} ~ ${v.last}）`;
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
    if (!pairs.some(([k]) => k !== "大盤" && k !== "個股")) pairs.push(["", "還不能對答案（大盤要 10 個交易日、個股要 20 個交易日之後）"]);
    div.append(dl(pairs));
    return div;
  }));
}

// ---------------------------------------------------------------- 操作建議

const money = (x) => (x == null ? "—" : `${fmtNum(Math.round(x))}`);

function pickTable(title, picks, asOf, cc = null) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = `${title}（${picks.length} 檔）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const withLots = picks.some((p) => p.lots != null);
  head.innerHTML = `<tr><th>代號</th><th>名稱</th>${cc ? SPARK_TH : ""}<th class="num">收盤價</th><th class="num" title="收盤價 × 2,000 股">1 口合約價值</th>`
    + (withLots ? '<th class="num">口數</th><th class="num">合約價值</th>' : "") + "</tr>";
  const body = document.createElement("tbody");
  body.replaceChildren(...picks.map((p) => {
    const tr = document.createElement("tr");
    tr.append(cell(p.stock_id), cell(p.name));
    if (cc) tr.append(sparkCell(cc, p.stock_id));
    tr.append(closeCell(p.close, asOf), cell(money(p.lot_value), "num"));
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

// 上漲／下跌的機會：和個股燈號分頁同一個數字（接下來一個月，照過去走勢比對，有歷史驗證）。名單另外附的方向模型上漲機率
// 幾乎分不出漲跌（AUC 0.51），不再顯示（一致性檢查發現同一檔兩個數字，使用者 2026-12-03 決定統一）
const upDownCell = (lights, sid, down) => {
  const x = lights?.get(sid);
  return x?.prob?.up == null ? "—" : down ? downCell(x) : upCell(x);
};

// ---------------------------------------------------------------- 虛線走勢（使用者 2026-12-04 要求：操作建議的做多、看好、做空、不看好都用虛線走勢顯示）
// 每檔自己過去最像現在的兩段，之後 30 個交易日怎麼走，換算成從現在的價格出發（和線圖比對的兩條虛線相同：上漲虛線＝之後漲、下跌虛線＝之後跌）。
// 刻意各挑一段漲、一段跌，只是例子，不是預測；名單怎麼挑、表上的機會都不變。
// 2026-12-07 到 12-07 虛線曾照「股價照這條線走的話每天的趨勢」上色（o.lights）；2026-12-08 起燈號只說未來的機會，
// 趨勢不再當燈號，所以不再給 o.lights：上漲虛線整條紅、下跌虛線整條綠（有 o.lights 的舊資料照舊畫）
const SPARK_W = 120;
const SPARK_H = 34;
const SPARK_MIN = 0.1;  // 每格的上下範圍照那一格兩條線最大的漲跌（至少 ±10%，小漲小跌不會被放大）；兩條線同一個範圍，比大小看數字
const SPARK_NOTE = "虛線走勢：這檔自己過去最像現在的兩段，之後 30 個交易日怎麼走，換算成從現在的價格出發（和線圖比對的兩條虛線相同）："
  + "上漲虛線是之後漲的那段、下跌虛線是之後跌的那段，旁邊的數字是 30 個交易日後的漲跌，上面是上漲虛線、下面是下跌虛線。"
  + "上漲虛線畫紅色、下跌虛線畫綠色（台股習慣）。"
  + "每格的上下範圍照那一格最大的漲跌（至少 ±10%），各檔比大小請看數字。"
  + "兩段是刻意各挑一段漲、一段跌的例子，只是例子，不是預測，也不代表哪一邊機會比較大；機會請看表上的數字。";
const SPARK_TH = `<th title="${SPARK_NOTE}">虛線走勢（30 天，只是例子）</th>`;
// 做多、做空名單照虛線排（使用者 2026-12-04 要求「做多與做空的名單請依個股虛線上漲與下跌top 10來顯示」「虛線15天上漲與下跌」，
// 同一天再要求「改為與燈號一致top 10」）：做多＝紅色系燈號的股票裡，上漲虛線第 15 天漲最多的 10 檔；
// 做空＝綠色系燈號的股票裡，下跌虛線第 15 天跌最多的 10 檔（2026-12-08 起燈號只說未來的機會；灰的兩邊都不挑）。
// 排法和個股燈號分頁的 15 天排序相同（不含 ETF），只是先篩燈號。
// 方向型權證（ml/warrants.py）用同樣的挑法，另外跳過沒有符合條件權證的股票（2026-12-07 起權證貴不貴不影響）；同一天使用者要求「操作建議的做多與做空
// 應與權證的個股一致」，所以操作建議直接用權證名單（directionCard），dashedTop 只在權證名單還沒算好時用
const DASH_DAYS = 15;
const DASH_N = 10;

function ownPaths(cc, id) {
  const c = cc?.stocks?.[id];
  const own = (c?.own ?? []).filter((o) => o.fwd?.length);
  if (!own.length || !c.close?.length) return null;
  const now = c.close[c.close.length - 1];
  return own.map((o) => ({ up: o.up, date: o.date, end: o.fwd[o.fwd.length - 1], rel: o.fwd.map((v) => v / now - 1), lights: o.lights }))
    .sort((a, b) => b.up - a.up);  // 上漲虛線在前
}

// 虛線的名稱（2026-12-07 起照燈號上色，同一條線會換色，不再叫紅色、綠色虛線）
const dashName = (up) => (up ? "上漲虛線" : "下跌虛線");
const flipArrow = (up) => (up ? "↑由下轉上" : "↓由上轉下");
// 今天的趨勢：線圖資料沒有燈號，from_high 是下跌趨勢（等著從低點漲回確認價位），和個股燈號的 state 一致（2026-12-07 核對 102 檔）
const trendNow = (c, x) => (x?.state != null ? x.state > 0 : !c?.from_high);
// 照虛線走的燈號（一天一個 U／D）哪幾天換邊：[{ day, up }]，up 是換成上漲趨勢；up0 是今天的趨勢
function lightFlips(codes, up0) {
  const out = [];
  let prev = up0;
  [...codes].forEach((v, i) => {
    const u = v === "U";
    if (u !== prev) out.push({ day: i + 1, up: u });
    prev = u;
  });
  return out;
}
const flipText = (flips, up0) => (flips.length ? flips.map((f) => `第 ${f.day} 天 ${flipArrow(f.up)}`).join("、")
  : `30 個交易日都還是${up0 ? "上漲" : "下跌"}趨勢`);
// 同一個燈號連續的幾天：[起, 迄, 代號]，畫第「起－1」天到第「迄」天的線段（第 k 天的線段照第 k 天的燈號上色）
function lightRuns(codes) {
  const out = [];
  [...codes].forEach((v, i) => {
    const last = out[out.length - 1];
    if (last && last[2] === v) last[1] = i + 1;
    else out.push([i + 1, i + 1, v]);
  });
  return out;
}
// 轉折燈（和燈號的轉折燈同樣上半淺紅、下半淺綠）；外面一圈底色，壓在線上也看得清楚
function turnMark(cx, cy, r, tip) {
  const g = svgEl("g", { class: "turn-mark" });
  const half = (sweep, cls) => svgEl("path", { class: `lh-c ${cls}`,
    d: `M${(cx - r).toFixed(1)} ${cy.toFixed(1)}A${r} ${r} 0 0 ${sweep} ${(cx + r).toFixed(1)} ${cy.toFixed(1)}Z` });
  if (tip) g.append(svgEl("title", {}, tip));
  g.append(svgEl("circle", { class: "turn-ring", cx: cx.toFixed(1), cy: cy.toFixed(1), r: r + 1.3 }), half(1, "lv-3"), half(0, "lv-5"));
  return g;
}

// mark：在第幾天畫一條直線（做多、做空名單照第 15 天排，畫出來對照）
// 同一份線圖資料裡，同一檔股票的小圖只畫一次，之後直接複製（操作建議約 300 格，只有約 80 檔不同的股票）
const sparkMemo = new WeakMap();
function sparkCell(cc, id, mark = null) {
  let memo = sparkMemo.get(cc);
  if (!memo) sparkMemo.set(cc, (memo = new Map()));
  const key = `${id}|${mark ?? ""}`;
  let td = memo.get(key);
  if (!td) memo.set(key, (td = drawSparkCell(cc, id, mark)));
  return td.cloneNode(true);
}

function drawSparkCell(cc, id, mark) {
  const td = document.createElement("td");
  td.className = "spark-cell";
  const own = ownPaths(cc, id);
  if (!own) {
    td.textContent = "—";
    td.title = "不在線圖比對的範圍，沒有虛線";
    return td;
  }
  const top = Math.max(SPARK_MIN, ...own.flatMap((o) => o.rel.map(Math.abs)));
  const x = (i) => 3 + (i * (SPARK_W - 6)) / 30;
  const y = (r) => SPARK_H / 2 - (r / top) * (SPARK_H / 2 - 2);
  const up0 = trendNow(cc.stocks[id]);
  const tip = `${id} 的虛線走勢（只是例子，不是預測）：`
    + own.map((o) => `照${dashName(o.up)}（自己 ${ymd(o.date)} 那段之後${o.up ? "漲" : "跌"}）走，`
      + (mark ? `第 ${mark} 天 ${chg1(o.rel[mark - 1])}、` : "")
      + `30 個交易日後 ${priceFmt(o.end)}（${chg1(o.rel[o.rel.length - 1])}）`
      + (o.lights ? `，燈號${flipText(lightFlips(o.lights, up0), up0)}` : "")).join("；");
  const svg = svgEl("svg", { class: "spark", viewBox: `0 0 ${SPARK_W} ${SPARK_H}`, width: SPARK_W, height: SPARK_H, role: "img", "aria-label": tip });
  svg.append(svgEl("title", {}, tip), svgEl("line", { class: "spark-base", x1: x(0), x2: x(30), y1: y(0), y2: y(0) }));
  if (mark) svg.append(svgEl("line", { class: "spark-mark", x1: x(mark), x2: x(mark), y1: 1, y2: SPARK_H - 1 }));
  const marks = [];
  for (const o of own) {
    const pts = [0, ...o.rel].map((r, i) => [x(i), y(r)]);
    const path = (a, b, cls) => svgEl("path", { class: `spark-line ${cls}`,
      d: pts.slice(a, b + 1).map(([px, py], i) => `${i ? "L" : "M"}${px.toFixed(1)} ${py.toFixed(1)}`).join("") });
    if (!o.lights) {
      svg.append(path(0, 30, o.up ? "own-up" : "own-down"));
      continue;
    }
    for (const [a, b, v] of lightRuns(o.lights)) svg.append(path(a - 1, b, `t-${v}`));
    for (const f of lightFlips(o.lights, up0)) marks.push(turnMark(...pts[f.day], 3));
  }
  svg.append(...marks, svgEl("circle", { class: "spark-dot", cx: x(0), cy: y(0), r: 2 }));
  const val = document.createElement("span");
  val.className = "spark-val";
  val.append(...own.map((o) => Object.assign(document.createElement("span"), { textContent: chg1(o.rel[o.rel.length - 1]) })));
  td.append(svg, val);
  return td;
}

// 虛線第 DASH_DAYS 天漲（up）或跌最多的前 DASH_N 檔，只取和燈號一致的股票（做多：紅色系；做空：綠色系；灰、沒有燈號的不取；
// 讀不到燈號資料時不篩）。排法和個股燈號分頁的排序相同（ownChg，一樣的照代號）
function dashedTop(cc, ids, up, lights) {
  const agree = (id) => !lights?.size || LIGHT_SIDE[lights.get(id)?.light] === (up ? 1 : -1);
  return ids.filter(agree).map((id) => ({ id, v: ownChg(cc.stocks[id], up, DASH_DAYS) }))
    .filter((r) => r.v != null)
    .sort((a, b) => (up ? b.v - a.v : a.v - b.v) || a.id.localeCompare(b.id))
    .slice(0, DASH_N);
}

// 照虛線排的歷史檢驗（ml/chart_sort_compare.py，2021 年起每天的前 10 名；和個股燈號分頁排序的說明同一份結果）
function dashedCheckText(cc) {
  const side = (up) => {
    const r = cc.sort_check?.[`${DASH_DAYS} 天${up ? "上漲" : "下跌"}`];
    if (!r || r.ex == null || r.hit == null || r.hit_all == null || r.p_rand == null) return null;
    const ex = Math.abs(r.ex) < 0.001 ? "和全部股票平均差不多"
      : `${!up && r.ex > 0 ? "反而" : ""}比全部股票平均${r.ex > 0 ? "多漲" : "少漲"} ${(Math.abs(r.ex) * 100).toFixed(1)}%`;
    const verdict = r.p_rand >= 0.8 ? "比隨便挑好一點" : r.p_rand <= 0.2 ? "比隨便挑還差" : "和隨便挑差不多";
    return { good: r.p_rand >= 0.8,
      text: `${up ? "做多" : "做空"}的 10 檔之後 ${DASH_DAYS} 天${ex}，真的${up ? "漲" : "跌"}的 ${pct(r.hit)}（全部股票 ${pct(r.hit_all)}），${verdict}` };
  };
  const a = side(true);
  const b = side(false);
  if (!a || !b) return "";
  return `檢驗（2021 年起，每天照這個排法挑前 10 名）：${a.text}；${b.text}。`
    + (a.good && b.good ? "" : "所以這兩張名單只是照虛線排的，不能用來找會漲或會跌的股票。");
}

// src：名單來自權證的方向型名單時是 { floor, pool }（可行機率下限、各邊有符合條件權證的檔數），自己照虛線排時是 null
function dashedTable(title, rows, up, cc, lights, other, beatName, src = null) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  const kind = up ? "認購" : "認售";
  const trend = lights?.size ? `${up ? "紅色系" : "綠色系"}燈號的股票裡，` : "";
  const cond = !src ? "" : src.floor == null ? `、有符合條件${kind}權證` : `、${kind}權證可行機率 ${pct(src.floor)} 以上`;
  const same = src ? `和權證的${up ? "看好" : "不看好"}名單相同` : "";
  if (!rows.length) {
    // 沒有股票時說為什麼：這一邊沒有符合條件的權證，或有但都不建議
    const tr = lights?.size ? `${up ? "紅色系" : "綠色系"}燈號` : "";
    const pool = src?.pool?.[up ? "看多" : "看空"];
    const floor = pct(src?.floor ?? 0.5);
    const why = !src ? `今天沒有符合條件的股票${tr && !up ? "：沒有綠色系燈號的股票（沒有一檔一個月後上漲的機會比平常低）" : ""}。`
      : pool === 0 ? `今天沒有：${tr ? `${tr}的股票` : "股票"}都沒有符合條件的${kind}權證，所以沒有${title}的股票。`
        + (tr && !up ? "（今天沒有一檔股票是綠色系：一個月後上漲的機會都沒有比平常低。）" : "")
      : pool == null ? `今天沒有：${kind}權證都沒有可行機率 ${floor} 以上的（不建議，不列），所以沒有${title}的股票。`
      : `今天沒有：${tr ? `${tr}、` : ""}有符合條件${kind}權證的 ${pool} 檔股票，最好的一檔${kind}權證可行機率都不到 ${floor}（不建議，不列），`
        + `所以沒有${title}的股票。`;
    h.textContent = same ? `${title}（${same}）` : title;
    wrap.append(h, Object.assign(document.createElement("p"), { className: "muted", textContent: why }));
    return wrap;
  }
  h.textContent = `${title}（${same ? `${same}：` : ""}${trend}`
    + `${dashName(up)}第 ${DASH_DAYS} 天${up ? "漲" : "跌"}最多${cond}的 ${rows.length} 檔）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = `<tr><th>代號</th><th>名稱</th>${SPARK_TH}<th class="num">${dashName(up)}第 ${DASH_DAYS} 天</th>`
    + `<th class="num" title="方向機率：接下來 20 個交易日比現在${up ? "高" : "低"}的機會（有歷史驗證）">一個月${up ? "上漲" : "下跌"}（方向機率）</th>`
    + (src ? `<th class="num" title="權證分頁方向型名單上這檔的${kind}權證：放 15 個交易日賺錢的可行機率（不押方向，只看權證貴不貴，只供參考）">${kind}權證可行機率</th>` : "")
    + `<th class="num">${beatName}（一個月）</th>`
    + `<th title="一致：做多的是紅色系（深紅、紅、淺紅），做空的是綠色系（淺綠、綠、深綠）">燈號（和平常比）</th></tr>`;
  const body = document.createElement("tbody");
  body.replaceChildren(...rows.map((r) => {
    const x = lights?.get(r.id);
    const tr = document.createElement("tr");
    const nm = cell(cc.stocks[r.id]?.name ?? x?.name ?? "");
    if (other.has(r.id)) {
      nm.append(Object.assign(document.createElement("span"), { className: "muted small", textContent: `（也在${up ? "做空" : "做多"}）` }));
    }
    const beat = x?.prob?.beat;
    tr.append(cell(r.id), nm, sparkCell(cc, r.id, DASH_DAYS), cell(r.v == null ? "—" : chg1(r.v), "num"), cell(upDownCell(lights, r.id, !up), "num"));
    if (src) tr.append(cell(r.w?.feasibility == null ? "—" : pct(r.w.feasibility), "num"));
    tr.append(cell(beat == null ? "—" : pct(up ? beat : 1 - beat), "num"),
      cell(lightText(x, up ? "看多" : "看空")));
    return tr;
  }));
  table.append(head, body);
  wrap.append(h, table);
  // 2026-12-07 起權證貴不貴不影響名單：不到 10 檔只會是有符合條件權證的股票不夠
  if (src && src.floor == null && rows.length < DASH_N) {
    wrap.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: `名單最多 ${DASH_N} 檔，今天只有 ${rows.length} 檔：${lights?.size ? `${up ? "上漲" : "下跌"}趨勢的` : ""}股票裡，`
        + `有符合條件${kind}權證的只有這幾檔（其他的${kind}權證都到期太近、履約價離現價太遠、成交或掛單太少，或買賣價差太大）。`,
    }));
  }
  return wrap;
}

function probTable(title, label, list, upLabel, flipUp, withExcess, shortLabel, lights, cc = null) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = title;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const hasUp = upLabel && list.some((x) => lights?.get(x.stock_id)?.prob?.up != null);
  const shorts = ["5", "10"].filter((h) => list.some((x) => x[`p${h}`] != null));
  head.innerHTML = `<tr><th>代號</th><th>名稱</th>${cc ? SPARK_TH : ""}<th class="num">${label}</th>`
    + shorts.map((h) => `<th class="num">${h} 天${shortLabel ?? ""}</th>`).join("")
    + `${hasUp ? `<th class="num">${upLabel}</th>` : ""}`
    + `${withExcess ? "<th class=\"num\" title=\"2023 年起，同樣機率的股票一個月平均比大盤多賺（正）或少賺（負）多少\">預期比大盤（一個月）</th>" : ""}</tr>`;
  const body = document.createElement("tbody");
  body.replaceChildren(...list.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.stock_id), cell(x.name));
    if (cc) tr.append(sparkCell(cc, x.stock_id));
    tr.append(cell(pct(x.p), "num"));
    for (const h of shorts) tr.append(cell(pct(x[`p${h}`]), "num"));
    if (hasUp) tr.append(cell(upDownCell(lights, x.stock_id, flipUp), "num"));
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

function directionCard(d, lights, cc = null, uni = null, w = null) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  h.textContent = `漲跌方向的機率（資料到 ${d.date}）`;
  const pairs = Object.entries(d.market).map(([days, m]) => {
    // 和平常的比例比：差 3 個百分點以內算差不多（大盤上漲的天數本來就比較多，所以不和 50% 比）
    const gap = m.base == null ? null : Math.round((m.up - m.base) * 100);
    const tilt = gap == null ? "" : Math.abs(gap) < 3 ? "和平常差不多" : `比平常${gap > 0 ? "高" : "低"} ${Math.abs(gap)} 個百分點`;
    const base = m.base == null ? "" : `（平常 ${pct(m.base)}）`;
    const f = m.feasibility;
    const sure = Math.max(...f) < 0.5 ? `照這個機率進出，過去賺錢的可行機率只有 ${pct(f[0])}–${pct(f[1])}，方向沒有把握。`
      : `照這個機率進出的可行機率 ${pct(f[0])}–${pct(f[1])}。`;
    return [`大盤 ${days} 個交易日後會漲`, `機會 ${pct(m.up)}${base}${tilt ? `：${tilt}` : ""}。${sure}`];
  });
  if (d.big_up) {
    const b = d.big_up;
    const f = b.feasibility == null ? "" : `；可靠度 ${pct(b.feasibility)}（比只看平常的比例準的機率）`;
    pairs.push(["兩週內大漲超過 3%", `機會 ${pct(b.p)}（平常 ${pct(b.base)}）${f}`]);
  }
  if (d.big_down) {
    const b = d.big_down;
    const f = b.feasibility == null ? "" : `；可靠度 ${pct(b.feasibility)}（比只看平常的比例準的機率）`
      + (b.feasibility_alt == null ? "" : `，但機率高的時候常常偏高`);
    const out = b.calib_max != null && b.p > b.calib_max
      ? `。今天的數字比過去驗證過的都高（過去最高的一組平均說 ${pct(b.calib_max)}、實際只發生 ${pct(b.calib_max_actual)}），實際機會可能比較低。` : "";
    pairs.push(["兩週內大跌超過 5%", `機會 ${pct(b.p)}（平常 ${pct(b.base)}）${f}${out}`]);
  }
  // 做多、做空名單（讀得到線圖比對的資料時；讀不到時照舊列策略的名單）：
  // 直接用權證的方向型名單（使用者 2026-12-04 要求「操作建議的做多與做空應與權證（放 15 個交易日）的個股一致」）：
  // 看好（買認購）＝做多、不看好（買認售）＝做空（2026-12-07 起權證貴不貴不影響，使用者要求「只要方向對就是好的」）。權證名單還沒算好（或還是舊的挑法）時，照虛線、燈號自己排
  const dashIds = cc ? (uni?.size ? [...uni].filter((id) => cc.stocks[id]) : Object.keys(cc.stocks)) : [];
  const wd = w?.directional;
  const fromW = !!cc && wd?.rule === "虛線" && Array.isArray(wd.top);
  // 虛線第 15 天用權證挑股票時的數字（和權證分頁相同）；權證名單沒有時才用最新的線圖算
  const wSide = (up) => wd.top.filter((c) => c.side === (up ? "看多" : "看空"))
    .map((c) => ({ id: c.stock_id, v: c.dash ?? ownChg(cc.stocks[c.stock_id], up, DASH_DAYS), w: c }));
  const longs = !cc ? [] : fromW ? wSide(true) : dashedTop(cc, dashIds, true, lights);
  const shorts = !cc ? [] : fromW ? wSide(false) : dashedTop(cc, dashIds, false, lights);
  const f = d.stock_feasibility;
  const fr = !f ? "—" : f[0] === f[1] ? pct(f[0]) : `${pct(f[0])}–${pct(f[1])}`;
  const strat = d.long.length && d.stock_strategy ? `${d.stock_strategy} 策略原本的做多、做空名單（整組可行機率 ${fr}）在下面的策略卡，紙上交易照舊。` : "";
  if (fromW) {
    const days = wd.dash_days ?? DASH_DAYS;
    const floor = wd.min_feasibility;
    const lit = !!wd.light_rule;
    const stale = wd.chart_as_of && cc.as_of && wd.chart_as_of !== cc.as_of
      ? `權證名單是照 ${wd.chart_as_of} 的虛線挑的（表上的虛線第 ${days} 天也是那天的，小圖是最新的）。` : "";
    pairs.push(["做多、做空名單", `和權證（放 ${w.horizon ?? 15} 個交易日）的方向型名單是同一批股票（你要求的，2026-12-04 起）：`
      + "做多＝看好、買認購的股票，做空＝不看好、買認售的股票。"
      + `挑法：${lit ? `${SIDE_WORDS.up}的股票裡，` : ""}上漲虛線第 ${days} 天漲最多的做多，`
      + `${lit ? `${SIDE_WORDS.down}的股票裡，` : ""}下跌虛線第 ${days} 天跌最多的做空，各前 ${DASH_N} 檔${lit ? "（灰燈兩邊都不挑）" : ""}；`
      + `沒有符合條件權證${floor == null ? "" : `、或最好的權證可行機率不到 ${pct(floor)}（不建議）`}的股票跳過、往下遞補`
      + `${floor == null ? "（權證貴不貴不影響，你要求的，2026-12-07 起：只看方向）" : ""}，`
      + `所以可能不到 ${DASH_N} 檔（今天做多 ${longs.length} 檔、做空 ${shorts.length} 檔）。`
      + (lit ? "" : "這次讀不到個股燈號，所以沒有篩燈號。") + stale
      + "虛線是這檔自己過去最像、之後漲或跌的那一段，照這檔現在平常的漲跌幅度換算，不是預測。"
      + "加上燈號和權證條件的挑法還沒有檢驗過；下面是只照虛線排（不看燈號）的檢驗結果。" + dashedCheckText(cc) + strat]);
  } else if (cc) {
    const lit = lights?.size > 0;
    pairs.push(["做多、做空名單", `權證名單還沒算好，這次照同樣的挑法自己排（沒有看權證）：做多是${lit ? `${SIDE_WORDS.up}的股票裡，` : ""}上漲虛線第 ${DASH_DAYS} 天漲最多的 ${DASH_N} 檔，`
      + `做空是${lit ? `${SIDE_WORDS.down}的股票裡，` : ""}下跌虛線第 ${DASH_DAYS} 天跌最多的 ${DASH_N} 檔，從選股範圍的 ${dashIds.length} 檔股票裡排`
      + `（排法和個股燈號分頁「依 ${DASH_DAYS} 天上漲／下跌幅度」相同，${lit ? "只是先篩和燈號一致的，" : ""}不含 ETF；權證組合分頁的方向型權證也是這樣挑）。`
      + (lit ? "" : "今天讀不到個股燈號，所以沒有篩燈號。")
      + "虛線是這檔自己過去最像、之後漲或跌的那一段，照這檔現在平常的漲跌幅度換算，不是預測。"
      + (lit ? "加上燈號的排法還沒有檢驗過；下面是只照虛線排（不看燈號）的檢驗結果。" : "") + dashedCheckText(cc) + strat]);
  }
  if (d.long.length) {
    const who = d.stock_strategy ? `${d.stock_strategy} 策略挑出的股票` : "挑出的股票";
    const how = d.stock_method === "model" ? "每檔的機率是個別算的（2023 年起驗證過，誤差在 5 個百分點內）" : "每檔的機率是過去同一名次的命中率";
    if (!cc) pairs.push(["個股名單（到下次換股）", `${who}，和大盤比；整組做多加做空的可行機率 ${fr}。${how}`]);
    if (d.stock_base_beat != null) {
      const nm = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數（含股利）" : "跑贏大盤（所有股票平均）";
      const sb = Object.entries(d.stock_short_base ?? {}).map(([h, b]) => `${h} 天 ${pct(b)}`).join("、");
      pairs.push(["平常的比例", `平常一檔股票${nm}的機會約 ${pct(d.stock_base_beat)}${sb ? `（${sb}）` : ""}。`
        + "名單上的機率大多接近這個平常比例。"]);
    }
    pairs.push(["一個月上漲／下跌", "和個股燈號分頁同一個數字：接下來 20 個交易日比現在高或低的機會，照過去走勢比對（有歷史驗證）。"
      + (cc ? "跑贏、跑輸加權指數的機會是方向模型算的一個月機會（和個股燈號分頁相同），方向模型沒有算的股票是「—」。"
        + "不看好是說可能跑輸加權指數，不一定會跌：大盤偏漲時，跑輸的股票也可能上漲。"
        : "期間和名單（到下次換股）不同。做空、不看好是說可能跑輸加權指數，不一定會跌：大盤偏漲時，跑輸的股票也可能上漲。")]);
  }
  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = "模型算出來的機率，不是投資建議。";
  card.append(h, dl(pairs));
  const win = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數" : "跑贏大盤";
  const lose = win.replace("跑贏", "跑輸");
  if (cc) {
    const inL = new Set(longs.map((r) => r.id));
    const inS = new Set(shorts.map((r) => r.id));
    const tables = document.createElement("div");
    tables.className = "grid2 one-col";  // 加了虛線走勢，兩張並排放不下，改成上下
    const src = fromW ? { floor: wd.min_feasibility, pool: { 看多: wd.calls_pool, 看空: wd.puts_pool } } : null;
    tables.append(dashedTable("做多", longs, true, cc, lights, inS, win, src), dashedTable("做空", shorts, false, cc, lights, inL, lose, src));
    const both = longs.filter((r) => inS.has(r.id)).map((r) => `${r.id} ${cc.stocks[r.id]?.name ?? ""}`);
    card.append(tables, Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: `${SPARK_NOTE}小圖裡的直線是第 ${DASH_DAYS} 天。`
        + (both.length ? `${both.join("、")} 兩邊都排進前 ${DASH_N} 名（表上標「也在做空／也在做多」）：`
          + "這幾檔自己過去之後漲、之後跌的那一段都很大，是漲跌幅度大，不是方向；同一檔不能同時做多和做空。" : ""),
    }));
  } else if (d.long.length) {
    const tables = document.createElement("div");
    tables.className = "grid2";
    tables.append(probTable("做多", `${win}的機會`, d.long, "一個月上漲", false, false, win.replace("跑贏加權指數", "跑贏"), lights),
      probTable("做空", `${lose}的機會`, d.short, "一個月下跌", true, false, lose.replace("跑輸加權指數", "跑輸"), lights));
    card.append(tables);
  }
  if (d.model_long?.length) {
    const h3 = document.createElement("h3");
    h3.textContent = `方向型名單：觀察的 ${d.model_pool ?? ""} 檔中，模型最看好／最不看好的 10 檔（到下次換股）`;
    const tables = document.createElement("div");
    tables.className = cc ? "grid2 one-col" : "grid2";
    const win2 = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數" : "跑贏大盤";
    tables.append(probTable("看好", `${win2}的機會`, d.model_long, "一個月上漲", false, true, "跑贏", lights, cc),
      probTable("不看好", `${win2.replace("跑贏", "跑輸")}的機會`, d.model_short, "一個月下跌", true, true, "跑輸", lights, cc));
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
        + "2026-12-08 起燈號只說之後 5 天的機會，好壞看「大盤 5 日漲 ≥ 2%」「大盤 5 日跌 ≤ −2%」的對帳。"
      : `大盤趨勢規則：${ml.note ?? "還沒有紀錄"}`,
  }));
  const prog = [
    ...(r.paper ?? []).map((p) => [[`紙上交易 ${p.name}${p.retired ? "（已淘汰）" : ""}`], [`${p.periods} 次（持有中 ${p.holding}）`, "num"],
      [p.mean == null ? "—" : signedPct(p.mean), "num"], [p.p_feasible == null ? "—" : pct(p.p_feasible), "num"],
      [p.note ?? (p.ready_by ? `約 ${p.ready_by} 滿 12 次` : "")]]),
    ...(r.warrants ?? []).map((w) => [[w.name], [`${w.settled} 筆（持有中 ${w.holding}、等進場 ${w.pending}）`, "num"],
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
      + "實際可行機率的意思：大盤是「比只看平常的比例準」的機會；名單是「看好的那一半真的表現比較好」的機會；燈號是「上漲趨勢的股票真的比下跌趨勢的好」的機會。"
      + "判斷標準在看到結果前就寫好了；結果不好時要不要暫停使用，由你決定。這是模型的判斷與機率，不是投資建議。",
  }));
  return card;
}

async function loadAdvice() {
  // 權證：做多、做空名單直接用權證的方向型名單（使用者 2026-12-04 要求「操作建議的做多與做空應與權證的個股一致」）
  const [r, review, stl, chartData, w] = await Promise.all([load("advice"), load("live_review").catch(() => ({})),
    load("stock_turning").catch(() => ({})), load("chart_compare").catch(() => ({})), load("warrants").catch(() => ({}))]);
  const key = changed("advice", [r, review, stl, chartData, w]);
  if (!key) return;
  const cc = chartData?.stocks ? chartData : null;  // 虛線走勢用；讀不到就不畫那一欄
  $("advice-asof").textContent = r.as_of ? `資料到 ${r.as_of}` : "";
  if (!r.strategies.length) {
    $("advice-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有名單：等今晚的每日更新跑完就會出現。",
    }));
    return;
  }
  const uni = new Set((stl?.stocks ?? []).map((x) => x.stock_id));  // 選股範圍的股票（不含自選清單的 ETF）
  const top = r.direction ? [directionCard(r.direction, lightMap(stl), cc, uni, w)] : [];
  if (r.ledger?.kinds?.length) top.push(ledgerCard(r.ledger));
  if (review?.items?.length) top.push(reviewCard(review));
  const main = r.strategies.filter((s) => !isLow(s));
  const low = r.strategies.filter(isLow);
  const card = (s) => strategyCard(s, r.as_of, cc);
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
  $("advice-list").replaceChildren(...top, adviceOverview(main), cards, ...rest);
  drawInBatches("advice", main.slice(2), (batch) => cards.append(...batch.map(card)));
  drawn.set("advice", key);
}

function strategyCard(s, asOf, cc = null) {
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
  tables.className = cc ? "grid2 one-col" : "grid2";
  tables.append(pickTable("做多", s.long, asOf, cc));
  if (s.short.length) tables.append(pickTable("做空", s.short, asOf, cc));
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

// ---------------------------------------------------------------- 權證組合

function warrantLegs(legs) {
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = "<tr><th>代號</th><th>名稱</th><th>類型</th><th class=\"num\">履約價</th><th class=\"num\">行使比例</th>"
    + "<th>最後交易日</th><th class=\"num\">買價</th><th class=\"num\">賣價</th>"
    + "<th class=\"num\" title=\"用賣價反推；越高代表權證越貴\">價格裡的漲跌幅度（一年）</th>"
    + "<th class=\"num\">價內外</th><th class=\"num\">當天成交（張）</th><th class=\"num\">掛買／掛賣（張）</th>"
    + "<th class=\"num\" title=\"過去模型預估相近的股票，到這檔權證到期為止實際的漲跌幅度\">到期前模型預估的漲跌幅度（一年）</th></tr>";
  const body = document.createElement("tbody");
  body.replaceChildren(...legs.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.code), cell(x.name), cell(x.type), cell(fmtNum(x.strike), "num"), cell(String(x.ratio), "num"),
      cell(x.last_day), cell(x.bid.toFixed(2), "num"), cell(x.ask.toFixed(2), "num"), cell(pct(x.iv_ask), "num"),
      cell(`${x.moneyness >= 0 ? "價內" : "價外"} ${pct(Math.abs(x.moneyness), 1)}`, "num"),
      cell(x.volume == null ? "—" : fmtNum(Math.round(x.volume)), "num"),
      cell(x.bid_size == null ? "—" : `${Math.round(x.bid_size)}／${Math.round(x.ask_size)}`, "num"),
      cell(x.vol_to_expiry == null ? "—" : pct(x.vol_to_expiry), "num"));
    return tr;
  }));
  table.append(head, body);
  return table;
}

function simpleTable(headers, rows) {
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
  body.replaceChildren(...rows.map((cells) => {
    const row = document.createElement("tr");
    row.append(...cells.map(([text, cls]) => cell(text, cls)));
    return row;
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
    ["開始日期", `${p.first_signal} 開始；每天記下前 10 名，隔天收盤用賣價買進，放 ${horizon} 個交易日後用收盤的買價賣出`
      + (p.hold_days?.some((d) => d !== horizon) ? `（2026-12-04 起從 ${Math.max(...p.hold_days)} 天改成 ${horizon} 天；之前記下的照 ${Math.max(...p.hold_days)} 天結算）` : "")],
    ["目前", `等進場 ${p.pending} 組、持有中 ${p.holding} 組、已結算 ${p.settled} 組（${p.signal_days} 天的名單）${p.failed ? `、買不到 ${p.failed} 組` : ""}`],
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

// 方向型權證：依個股方向模型看多買認購、看空買認售（每檔標的一檔權證）
function directionalCard(d, paper, horizon, lights = new Map()) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  const dashed = d.rule === "虛線";  // 2026-12-04 起照虛線挑（使用者要求）；之前照方向模型
  h.textContent = dashed
    ? `方向型權證：照虛線挑（和操作建議的做多、做空名單相同），看好的買認購、不看好的買認售（各最多 10 名${d.light_rule ? "，只列和燈號一致的" : ""}`
      + `${d.min_feasibility != null ? "，不列不建議的" : ""}；放 ${horizon} 個交易日）`
    : `方向型權證：看好的買認購、不看好的買認售（各前 5 名${d.light_rule ? "，只列和燈號一致的" : ""}；放 ${horizon} 個交易日）`;
  const days = d.dash_days ?? 15;
  const rows = d.top.map((c, k) => [
    [String(k + 1), "num"], [`${c.stock_id} ${c.stock_name}`], [`${c.side === "看多" ? "看好" : c.side === "看空" ? "不看好" : c.side}${dashed ? "" : lowF(c)}`],
    [lightText(lights.get(c.stock_id), c.side)],
    ...(dashed ? [[c.dash == null ? "—" : `${dashName(c.side === "看多")} ${chg1(c.dash)}`, "num"], [dirChance(lights, c), "num"]]
      : [[pct(c.p_dir), "num"], [c.excess == null ? "—" : signedPct(c.excess), "num"]]),
    [`${c.leg.code} ${c.leg.name}`], [c.leg.ask.toFixed(2), "num"], [pct(c.leg.iv_ask), "num"], [pct(c.pred_vol), "num"],
    [fmtNum(Math.round(c.leg.volume)), "num"],
    [c.leg.bid_size == null ? "—" : `${Math.round(c.leg.bid_size)}／${Math.round(c.leg.ask_size)}`, "num"],
    [pct(c.feasibility), "num"], [pct(c.p_win), "num"], [signedPct(c.mean), "num"],
    [c.expiry ? String(c.expiry.days) : "—", "num"], [c.expiry ? pct(c.expiry.vol) : "—", "num"],
    [c.expiry ? `${pct(c.expiry.feasibility)}／${signedPct(c.expiry.mean)}／${signedPct(c.expiry.median)}／${pct(c.expiry.p_win)}` : "—", "num"],
  ]);
  card.append(h, simpleTable([["#", "num"], ["股票"], ["方向"], [dashed ? "燈號" : "燈號（和模型比）"],
    ...(dashed ? [[`虛線第 ${days} 天（只是例子）`, "num"], ["一個月往這個方向的機會（方向機率，有歷史驗證）", "num"]] : [["方向猜對的機會", "num"], ["預期比大盤（一個月）", "num"]]), ["權證"], ["買進價（賣價）", "num"],
    ["價格裡的漲跌幅度（一年）", "num"], ["模型預估的漲跌幅度（一年）", "num"], ["當天成交（張）", "num"], ["掛買／掛賣（張）", "num"], ["可行機率", "num"],
    ["單次賺錢的機會", "num"], ["平均報酬", "num"], ["離到期還有幾個交易日", "num"], ["到期前預估的漲跌幅度（一年）", "num"],
    ["放到到期：可行機率／平均／中間值／賺錢機會", "num"]], rows));
  const lines = [
    `「可行機率、單次賺錢的機會、平均報酬」是放 ${horizon} 個交易日後賣掉的結果；最後一欄是一直放到到期：大多數時候會虧（賺錢的機會常常只有 2–3 成），`
      + "平均報酬靠少數大漲撐起來，數字很不穩定。",
    "權證價格裡的漲跌幅度比模型預估的大，代表權證偏貴。",
    lightAgree(d.top, lights, d),
    dashed
      ? `今天有符合條件權證的 ${d.stocks} 檔股票中，${d.light_rule ? "紅色系燈號、" : ""}有認購的 ${d.calls_pool} 檔，${d.light_rule ? "綠色系燈號、" : ""}有認售的 ${d.puts_pool} 檔可以排。`
        + (d.light_rule && d.puts_pool === 0 ? "今天沒有綠色系的股票（一個月後上漲的機會都沒有比平常低），所以不看好那邊是空的。" : "")
        + "認售權證通常比認購貴，所以不看好那邊的可行機率通常比較低。"
      : d.bullish == null ? "" : `今天有權證的 ${d.stocks} 檔股票中，模型看好 ${d.bullish} 檔、不看好 ${d.bearish} 檔（不猜大盤方向）。`
        + "認售權證通常比認購貴，所以不看好那邊的可行機率通常比較低。",
    d.note ?? "",
    dashed ? "虛線是這檔自己過去最像、之後漲或跌的那一段，照現在平常的漲跌幅度換算，只是例子；這些可行機率是推算的數字，紙上交易會驗證。"
      : "方向猜對的機會 = 看好的股票跑贏大盤、或不看好的股票跑輸大盤的機會；平常約 46%／54%。模型猜方向的能力很弱，這些是推算的數字，紙上交易會驗證。",
  ];
  if (paper?.first_signal) {
    lines.push(paper.settled
      ? `紙上交易（${paper.first_signal} 起）：已結算 ${paper.settled} 筆，實際平均 ${signedPct(paper.mean)}（模型說 ${signedPct(paper.pred_mean)}）、`
        + `賺錢的比例 ${pct(paper.win)}（模型說 ${pct(paper.pred_p_win)}）、方向猜對 ${pct(paper.dir_ok)}`
      : `紙上交易（${paper.first_signal} 起）：等進場 ${paper.pending}、持有中 ${paper.holding}，第一批 ${horizon} 個交易日後結算。`);
  }
  const old = paper?.old;  // 12-03 以前照方向模型挑、放 20 天的：照舊結算，另外算
  if (old?.first_signal) {
    lines.push(`之前的名單（${old.first_signal} 起，${old.rule ?? "照方向模型挑"}、放 ${old.hold_days} 個交易日）照舊結算，不和現在的混在一起算：`
      + (old.settled ? `已結算 ${old.settled} 筆，實際平均 ${signedPct(old.mean)}（模型說 ${signedPct(old.pred_mean)}）、賺錢的比例 ${pct(old.win)}、方向猜對 ${pct(old.dir_ok)}`
        : `等進場 ${old.pending}、持有中 ${old.holding}`) + "。");
  }
  for (const t of lines.filter(Boolean)) card.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: t }));
  return card;
}

async function loadWarrants() {
  const [r, stl] = await Promise.all([load("warrants"), load("stock_turning").catch(() => ({}))]);
  const key = changed("warrants", [r, stl]);
  if (!key) return;
  const lights = lightMap(stl);
  $("warrants-asof").textContent = r.as_of
    ? `報價日期 ${r.as_of}；比較了 ${r.stocks} 檔股票的 ${fmtNum(r.pairs)} 種組合（權證 ${fmtNum(r.candidates)} 檔）；假設買進後放 ${r.horizon} 個交易日`
    : "";
  if (!r.top || !r.top.length) {
    $("warrants-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有權證資料：等今晚的每日更新跑完就會出現。",
    }));
    return;
  }
  const cards = [];
  if (r.top[0].feasibility < 0.8) {
    cards.push(Object.assign(document.createElement("p"), {
      className: "card muted",
      textContent: `目前沒有可行機率 80% 以上的組合（最高 ${pct(r.top[0].feasibility)}）：權證價格普遍偏貴（價格裡算進去的漲跌幅度比模型預估的大），`
        + "同時買認購和認售，平均是虧的。",
    }));
  }
  if (r.directional?.top?.length) cards.push(directionalCard(r.directional, r.directional_paper, r.horizon, lights));
  cards.push(warrantPaperCard(r.paper, r.horizon));
  if (r.groups?.length) {
    const card = document.createElement("div");
    card.className = "card";
    const h = document.createElement("h2");
    h.textContent = "很會漲跌的股票，是不是比較適合跨式？";
    card.append(h, simpleTable(
      [["分組"], ["股票數", "num"], ["模型預估的漲跌幅度（一年）", "num"], ["權證貴多少（價格裡的 − 模型預估）", "num"], ["權證貴多少（對到期前的預估）", "num"],
        ["最好組合的可行機率（平均）", "num"], ["可行機率 80% 以上的比例", "num"], ["平均報酬", "num"]],
      r.groups.map((g) => [[g.group], [String(g.stocks), "num"], [pct(g.pred_vol), "num"], [signedPct(g.iv_gap).replace(/\.\d+%/, "%"), "num"],
        [g.iv_gap_expiry == null ? "—" : signedPct(g.iv_gap_expiry).replace(/\.\d+%/, "%"), "num"],
        [pct(g.feasibility), "num"], [pct(g.share_80), "num"], [signedPct(g.mean), "num"]]),
    ));
    card.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "跨式要賺錢，股價實際的漲跌要比權證價格裡算進去的還大。很會漲跌的股票，權證也賣得比較貴；「貴多少」越小（甚至是負的）才越有利。",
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
      ["還剩多少方向性", c.net_delta_shares == null ? "—"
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
        [`${c.legs[0].code}（${c.legs[0].ask} 元，價格裡的漲跌幅度 ${pct(c.legs[0].iv_ask)}）`],
        [`${c.legs[1].code}（${c.legs[1].ask} 元，價格裡的漲跌幅度 ${pct(c.legs[1].iv_ask)}）`]]),
    ));
    cards.push(box);
  }
  cards.push(Object.assign(document.createElement("p"), { className: "muted small", textContent: r.note ?? "" }));
  $("warrants-list").replaceChildren(...cards);
  drawn.set("warrants", key);
}

// ---------------------------------------------------------------- 今日重點

function summaryCard(title, children) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = title;
  card.append(h, ...children);
  return card;
}

// 大盤燈號（2026-12-08 起只說未來的機會；docs/preregistration/future_lights.md）：之後 5 個交易日漲、跌超過 2% 的機會
// 和平常比（有歷史驗證），由 Rust 每晚算（market_next5.json），ml/turning_points.py 照抄。和大腦的大盤回答相同（brain.rs market_light_line）
function marketLight(t, n) {
  const l = t.light;
  if (!l) return "今天沒有燈號：之後 5 個交易日的機會沒有算出來（要等每日更新）。";
  const c = t.light_chances ?? n ?? {};
  const both = (p, b) => (p == null ? "—" : `${pct(p)}${b == null ? "" : `（平常 ${pct(b)}）`}`);
  const s = LIGHT_SIDE[l];
  const lead = s > 0 ? `往上的機會比平常${LIGHT_DEGREE[l]}` : s < 0 ? `往下的機會比平常${LIGHT_DEGREE[l]}` : "漲跌的機會和平常差不多，方向沒有把握";
  const when = t.light_as_of && t.light_as_of !== t.as_of ? `（${t.light_as_of} 收盤後的機會）` : "";
  return `${l}：之後 5 個交易日${lead}${when}——漲超過 2% 的機會 ${both(c.up, c.base_up)}、跌超過 2% ${both(c.down, c.base_down)}（有歷史驗證）。`
    + "紅色系是漲的機會比平常多出的比跌的多，綠色系相反，灰是差不多；深淺是差多少。"
    + "這是機會，不是買賣建議：照燈號加減碼的做法檢驗過，沒有比一直持有 0050 好。0050、00631L 的燈號跟著它，00632R 反過來。";
}
// 一句話：先講接下來一個月（20 個交易日）大跌、大漲的機會。燈號放在後面的列（也是先講接下來、再講現在這一波），
// 免得「上漲趨勢」被看成「接下來比較會漲」（2026-12-07 使用者要求）。和大腦的大盤回答相同（brain.rs month_ahead）
function monthAhead(t) {
  const d = t.today?.["轉空預警"], u = t.today?.["轉多預警"], bd = t.bases?.["轉空預警"], bu = t.bases?.["轉多預警"];
  if (d == null || u == null) return "—";
  const dHigh = bd != null && d >= 2 * bd, uHigh = bu != null && u >= 2 * bu;
  const tilt = Math.abs(d - u) < 0.05 ? "" : d > u ? "，大跌的機會比較高" : "，大漲的機會比較高";
  const lead = dHigh && uHigh ? `大漲、大跌都比平常容易發生${tilt}`
    : dHigh ? "要小心大跌" : uHigh ? "大漲的機會比平常高" : "大漲、大跌的機會都和平常差不多";
  const usual = bd == null || bu == null ? "" : pct(bd) === pct(bu) ? `，平常都約 ${pct(bd)}` : `，平常分別約 ${pct(bd)}、${pct(bu)}`;
  const ok = (k) => Boolean(t.warnings?.[k]?.["通過"]);
  const check = ok("轉空預警（20 日內跌 ≥ 8%）") && ok("轉多預警（20 日內漲 ≥ 8%）") ? "（有歷史驗證）" : "（僅供參考：沒有通過歷史驗證）";
  return `接下來一個月${lead}：跌超過 8% 的機會 ${pct(d)}、漲超過 8% 的機會 ${pct(u)}${usual}${check}。一個月後是漲還是跌，沒有把握。`;
}
// 之後 5 個交易日：漲超過 2%、盤整、跌超過 2% 的機會（有歷史驗證；docs/preregistration/market_3way_5d.md，
// Rust 每晚算的 market_next5.json）。和大腦的 next5_parts 相同：先四捨五入到整數，盤整 = 100 − 漲 − 跌。
// 沒有這份資料時退回平常的上漲比例（ml/turning_points.py 的 next5；測過 7 種方法都沒有比這個比例準）
function next5Line(t, n) {
  if (n?.up != null && n?.down != null) {
    const up = Math.round(n.up * 100), down = Math.round(n.down * 100), flat = Math.max(0, 100 - up - down);
    const base = (b) => (b == null ? "" : `（平常 ${pct(b)}）`);
    const notes = [];
    if (n.up_top != null && n.up > n.up_top) notes.push("漲的機會比 2023 年起 95% 的日子都高，這麼高的數字很少見，驗證的依據比較少。");
    if (n.down_top != null && n.down > n.down_top) notes.push("跌的機會比 2023 年起 95% 的日子都高，這麼高的數字很少見，驗證的依據比較少。");
    if (n.carried?.length) notes.push(`今天有 ${n.carried.length} 項資料還沒更新，用最近一天的值算。`);
    const when = n.as_of && n.as_of !== t.as_of ? `${n.as_of} 收盤後：` : "";
    return `${when}漲超過 2% 的機會 ${up}%${base(n.base_up)}、在 ±2% 以內（盤整）${flat}%${base(n.base_flat)}、`
      + `跌超過 2% ${down}%${base(n.base_down)}（有歷史驗證）。做多看漲的機會，做空看跌的機會，空手看盤整的機會。`
      + notes.join("") + "這兩個模型最會看的是「會不會大動」；只問 5 天後比今天高還是低，過去只比丟銅板好一點。";
  }
  const o = t.next5;
  if (o?.up_rate == null) return "—";
  return `平常約 ${Math.round(o.up_rate * 10)} 成會漲：${String(o.since ?? "").slice(0, 4)} 年起，5 個交易日後比當天高的比例 ${pct(o.up_rate)}（有歷史驗證）。`
    + "2026-12-07 測過 7 種方法（線圖比對、個股燈號的多數和深淺、下跌趨勢的股票多時會不會反彈等），都沒有比這個比例準，"
    + "所以這次會漲還是會跌，看不出和平常有什麼不同。";
}
// 做多／做空（接下來）：有歷史驗證的大跌、大漲機會。2026-12-07 使用者要求，取代「照燈號操作」的過去成績。
// 一個月後漲或跌的方向模型（paper_trading.json 的 direction.market）沒有通過驗證，2026-12-08 起不列：
// 使用者擔心大家照著「做多 8 成」進場而虧損；5 天的漲、盤整、跌機會在上一列。dir 是 paper_trading.json 的 direction
function longShort(t, dir) {
  const ok = (k) => Boolean(t.warnings?.[k]?.["通過"]);
  const sure = [], ref = [];
  const dn = t.today?.["轉空預警"], up = t.today?.["轉多預警"];
  if (dn != null && up != null) {
    (ok("轉空預警（20 日內跌 ≥ 8%）") && ok("轉多預警（20 日內漲 ≥ 8%）") ? sure : ref)
      .push(`一個月內跌超過 8% 的機會 ${pct(dn)}、漲超過 8% ${pct(up)}`);
  }
  const bd = dir?.big_down, bu = dir?.big_up;
  if (bd?.p != null && bu?.p != null) {
    const out = bd.calib_max != null && bd.p > bd.calib_max ? "（比驗證過的都高）" : "";
    sure.push(`兩週內大跌超過 5% ${pct(bd.p)}${out}、大漲超過 3% ${pct(bu.p)}`);
  }
  return (sure.length ? `有歷史驗證：${sure.join("；")}。` : "") + (ref.length ? `僅供參考：${ref.join("；")}。` : "") || "—";
}
const RULE_PLAIN = {
  R1: "站上 200 日平均價格就算上漲趨勢",
  R2: "站上 120 日平均價格就算上漲趨勢",
  R3: "從最低點反彈超過 10% 就算轉成上漲趨勢，從最高點拉回超過 10% 就算轉成下跌趨勢",
  R4: "看價格和成交量的變化",
  R4v: "看價格和成交量的變化，並扣掉正常的波動",
  R5: "電腦學過去的價量型態",
  R6: "價量、漲多跌多、波動三方面綜合判斷",
};

// 各燈號的股數：一列七種燈號（沒有股票的燈號也列，看得出哪幾種沒有），再加紅色系、綠色系的比例
function countsTable(c) {
  const total = Object.values(c ?? {}).reduce((s, x) => s + x, 0) || 1;
  const side = (k) => LIGHTS.filter((l) => LIGHT_SIDE[l] === k).reduce((s, l) => s + (c?.[l] ?? 0), 0);
  return simpleTable([...LIGHTS.map((l) => [l, "num"]), ["紅色系", "num"], ["綠色系", "num"]],
    [[...LIGHTS.map((l) => [String(c?.[l] ?? 0), "num"]), [pct(side(1) / total), "num"], [pct(side(-1) / total), "num"]]]);
}
function countsNote(stl) {
  const base = stl?.light_base;
  return `燈號是「一個月（20 個交易日）後比現在高」的機會和平常${base == null ? "" : `（${pct(base)}）`}比（有歷史驗證）：`
    + "紅色系比平常高、綠色系比平常低、灰差不多，深淺是差多少；這是機會，不是買賣建議。"
    + "這個機會最低約 52%，比平常低不了多少，所以個股幾乎不會出現綠色系。"
    + "半紅半綠加箭頭的是轉折燈：一週內確認轉向的機會 50% 以上（有歷史驗證）。每檔的燈號和現在的位置在「個股燈號」分頁。";
}

function turningCard(t, breadth, dir, n5) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  h.append(document.createTextNode(`大盤燈號（${t.as_of}） `), lightEl({ light: t.light }));
  h.lastChild.title = marketLight(t, n5);
  const chance = (k) => `${pct(t.today[k])}（平常 ${pct(t.bases[k])}）`;
  const high = (k) => t.today[k] >= 2 * t.bases[k];
  const ruleName = (k) => k.replace(/^R\d+v?\s*/, "");
  const ruleCode = (k) => k.split(" ")[0];

  // 正常的漲跌幅度
  const rm = t.reasonable_move ?? {};
  const level = t.swing?.["最新"];
  const normal = `一天上下約 ${money(rm["1 日"])} 點；一個月上下約 ${money(rm["20 日"])} 點`
    + (level ? `（約 ${pct(rm["20 日"] / level)}）` : "") + "。在這個範圍內的漲跌都算正常，不代表轉向。";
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
  // 各種判斷方法
  const ups = [], downs = [];
  for (const [k, v] of Object.entries(t.rule_states ?? {})) (v > 0 ? ups : downs).push(ruleName(k));
  const rules = `算上漲趨勢 ${ups.length} 種${ups.length ? `（${ups.join("、")}）` : ""}、算下跌趨勢 ${downs.length} 種${downs.length ? `（${downs.join("、")}）` : ""}。`
    + `「現在的位置」用的是「${ruleName(t.rule)}」：${RULE_PLAIN[ruleCode(t.rule)] ?? ""}。趨勢是已經發生的事，不是預測；燈號不看趨勢（2026-12-08 起）。`;
  const flags = Object.entries(t.flags ?? {}).filter(([, v]) => v).map(([k]) => k);
  // 過去的成績（收合的表格用；數字直接取自檢驗結果）
  const key = "2012–2022（主要檢驗）";
  const ev = t.evaluation ?? {};
  const bh = ev["一直持有 0050"]?.[key];
  const pairs = [
    ["一句話", monthAhead(t)],
    ["之後 5 個交易日", next5Line(t, n5)],
    ["做多／做空（接下來）", longShort(t, dir)],
    ["正常的漲跌幅度（照最近三個月算）", normal],
    ["現在的位置", where + (sw["一個月內確認反轉的機率"] != null && prev
      ? `一個月內確認${prev["型別"] === "高點" ? "轉成上漲" : "轉成下跌"}的機會約 ${pct(sw["一個月內確認反轉的機率"])}`
        + (String(sw["機率的驗證"] ?? "").startsWith("有歷史驗證") ? "（有歷史驗證）。" : "（僅供參考：這個算法用在大盤，過去沒有通過驗證）。")
      : "")],
    ["燈號", marketLight(t, n5)],
    ["漲太多或跌太多了嗎", stretched],
    ...(flags.length ? [["今天的價量型態", flags.join("、")]] : []),
    ["短線（10 天內）", shortTerm],
    ["在這一波的位置", `接近高點的機會 ${chance("會議高檔")}；接近低點的機會 ${chance("會議低檔")}（僅供參考：用來抓轉折時機，過去沒有及格）。`],
    ["7 種趨勢判斷方法（已經發生的）", rules],
    ...(breadth?.weighted != null ? [["所有個股加權（參考）", `上漲趨勢的股票按成交金額加權占 ${pct(breadth.weighted)}（每檔相同權重 ${pct(breadth.equal)}，共 ${breadth.stocks} 檔）；`
      + `用「${pct(breadth.up_at)} 以上算大盤上漲趨勢、${pct(breadth.down_at)} 以下算下跌趨勢」來看，現在${breadth.weighted >= breadth.up_at ? "是上漲趨勢" : breadth.weighted <= breadth.down_at ? "是下跌趨勢" : "在中間"}。`
      + "檢驗過（2026-12-02）：用這個比例當大盤燈號，2012–2022 比現在的燈號好一點，2023 年以後稍差，兩個都沒通過你的及格標準，所以只供參考。"]] : []),
  ];
  card.append(h, dl(pairs));
  // 過去的成績
  const box = document.createElement("details");
  box.append(Object.assign(document.createElement("summary"), { textContent: "過去的成績（2012–2022，照你的及格標準）" }));
  const g = (x) => (x?.["及格率"] == null ? "—" : `${pct(x["及格率"])}（共 ${x["段數"]} 段；買點 ${pct(x["進場及格率"])}、賣點 ${pct(x["出場及格率"])}）`);
  const rows = Object.entries(ev).filter(([k]) => k !== "一直持有 0050").map(([k, v]) => {
    const r = v[key];
    return [[ruleName(k) || k], [g(r["及格（20% 波段）"])], [g(r["及格（10% 波段）"])],
      [`${signedPct(r["0050／00632R"]["年化"])}／${pct(r["0050／00632R"]["最大回撤"])}`, "num"],
      [`${signedPct(r["空方空手"]["年化"])}／${pct(r["空方空手"]["最大回撤"])}`, "num"]];
  });
  if (bh) rows.unshift([["一直抱著 0050"], ["—"], ["—"], [`${signedPct(bh["年化"])}／${pct(bh["最大回撤"])}`, "num"], ["—", "num"]]);
  box.append(simpleTable([["判斷方法"], ["及格率（大波段 20%）"], ["及格率（小波段 10%）"], ["多買 0050、空買 00632R：每年平均／最大虧損", "num"],
    ["多買 0050、空時空手：每年平均／最大虧損", "num"]], rows),
  Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "及格 = 上漲時在離谷底 20% 以內買進、在離山頂 20% 以內賣出（下跌時反過來），而且要在下一段結束前出場。"
      + "7 種方法在大波段都沒有及格；不論空時買 00632R 或改成空手，每年平均都比一直抱著 0050 少；空時空手的好處是最大虧損多半比較小。"
      + "比較可靠的是「一個月內漲或跌超過 8%」的機率。這是模型的判斷與機率，不是投資建議。",
  }));
  card.append(box);
  return card;
}

async function loadSummary() {
  const [a, w, tp, stl, rv, n5] = await Promise.all([load("advice"), load("warrants").catch(() => ({})), load("turning").catch(() => ({})),
    load("stock_turning").catch(() => ({})), load("live_review").catch(() => ({})), load("next5").catch(() => ({}))]);
  const key = changed("summary", [a, w, tp, stl, rv, n5]);
  if (!key) return;
  $("summary-asof").textContent = a.as_of ? `資料到 ${a.as_of}${w.as_of ? `；權證報價 ${w.as_of}` : ""}` : "";
  const cards = [];
  const lights = lightMap(stl);
  const mine = myHoldingsCard(stl);
  if (mine) cards.push(mine);
  if (tp?.as_of) cards.push(turningCard(tp, stl?.breadth, a?.direction, n5));
  if (stl?.counts) {
    const c = stl.counts;
    const total = Object.values(c).reduce((s, x) => s + x, 0);
    cards.push(summaryCard(`個股燈號（${stl.as_of}，${total} 檔）`, [countsTable(c), Object.assign(document.createElement("p"), {
      className: "muted small", textContent: countsNote(stl),
    })]));
    const near = nearTurn(stl.stocks);
    if (near.length) {
      cards.push(summaryCard(`一週內可能確認轉向的股票（機會 ${pct(TURN_P)} 以上：可能${dirCount(near.map((v) => v.x.position))}）`, [
        simpleTable([["股票"], ["接下來：可能的轉向"], ["接下來一週：轉折（確認轉向）", "num"], ["接下來一個月：轉折（確認轉向）", "num"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], ["接下來一個月：跑贏大盤", "num"], ["現在：價格"], ["現在：要到多少才確認"],
          ["現在：還差", "num"]],
          near.slice(0, 5).map(({ x, gap }) => [[`${x.stock_id} ${x.name}`], [comingDir(x.position)], [probCell(x.prob.turn5, x.prob.turn5_label), "num"],
            [probCell(x.prob.turn, x.prob.turn_label), "num"],
            [upCell(x), "num"], [downCell(x), "num"], [probCell(x.prob.beat), "num"], [priceFmt(x.position.latest)], [nearTarget(x.position)], [pct(gap, 1), "num"]])),
        Object.assign(document.createElement("p"), {
          className: "muted small",
          textContent: `${near.length > 5 ? `只列機會最高的 5 檔，` : ""}完整清單在「個股燈號」分頁。${nearNote()}`,
        }),
      ]));
    }
  }
  const d = a.direction;
  if (d) {
    const rows = Object.entries(d.market).map(([days, m]) => [[`${days} 個交易日後會漲`], [pct(m.up), "num"], [pct(m.base), "num"],
      [`${pct(m.feasibility[0])}–${pct(m.feasibility[1])}`, "num"]]);
    if (d.big_up) rows.push([["兩週內大漲超過 3%"], [pct(d.big_up.p), "num"], [pct(d.big_up.base), "num"], [pct(d.big_up.feasibility), "num"]]);
    if (d.big_down) {
      const out = d.big_down.calib_max != null && d.big_down.p > d.big_down.calib_max ? "（比驗證過的都高）" : "";
      rows.push([["兩週內大跌超過 5%"], [`${pct(d.big_down.p)}${out}`, "num"], [pct(d.big_down.base), "num"],
        [`${pct(d.big_down.feasibility_alt)}–${pct(d.big_down.feasibility)}`, "num"]]);
    }
    cards.push(summaryCard("大盤", [simpleTable([["預測"], ["機會", "num"], ["平常", "num"], ["可靠度（可行機率）", "num"]], rows)]));
    if (d.model_long?.length) {
      const tx = d.stock_relative_name?.includes("加權指數");
      const list = (xs, flip) => simpleTable([["代號"], ["名稱"], [flip ? (tx ? "跑輸加權指數的機會" : "跑輸大盤的機會") : (tx ? "跑贏加權指數的機會" : "跑贏大盤的機會"), "num"],
        [flip ? "下跌的機會（一個月）" : "上漲的機會（一個月）", "num"]],
        xs.slice(0, 5).map((x) => [[x.stock_id], [x.name], [pct(x.p), "num"], [upDownCell(lights, x.stock_id, flip), "num"]]));
      const grid = document.createElement("div");
      grid.className = "grid2";
      const col = (t, el) => { const box = document.createElement("div"); box.append(Object.assign(document.createElement("h3"), { textContent: t }), el); return box; };
      grid.append(col("最看好的 5 檔", list(d.model_long, false)), col("最不看好的 5 檔", list(d.model_short, true)));
      cards.push(summaryCard(`個股方向（到下次換股；平常一檔股票${tx ? "跑贏加權指數" : "跑贏大盤"}的機會約 ${pct(d.stock_base_beat)}）`, [grid,
        Object.assign(document.createElement("p"), {
          className: "muted small",
          textContent: "「最不看好」是說可能跑輸加權指數，不一定會跌：大盤偏漲時，跑輸的股票也可能上漲。"
            + "上漲／下跌的機會和個股燈號分頁同一個數字（接下來一個月，照過去走勢比對，有歷史驗證）。",
        })]));
    }
  }
  const strat = (a.strategies ?? []).filter((s) => !isLow(s)).slice(0, 3);
  if (strat.length) {
    cards.push(summaryCard("可行機率最高的策略", [simpleTable([["策略"], ["可行機率", "num"], ["這次到現在", "num"], ["換股日"], ["做多／做空檔數", "num"]],
      strat.map((s) => [[s.strategy], [pct(feasibilityOf(s)), "num"], [s.open_pnl ? signedPct(s.open_pnl.net) : "還沒進場", "num"], [s.exit_date],
        [`${s.long.length}／${s.short.length}`, "num"]]))]));
  }
  const dir = w.directional?.top ?? [];
  if (dir.length || w.top?.length) {
    // 方向型各前 10 名（使用者 2026-12-04 要求；照虛線挑，和操作建議的做多、做空名單相同）；跨式前 3 名
    // 跨式（不押方向）可行機率不到 50%（不建議）的不列；方向型 2026-12-07 起不看權證貴不貴（使用者要求「只要方向對就是好的」），附上方向機率
    const nDir = w.directional?.rule === "虛線" ? 10 : 3;
    const ok = (c) => !lowF(c);
    const dashOf = (c) => (c.dash == null ? "—" : `${c.side === "看多" ? "上漲" : "下跌"} ${chg1(c.dash)}`);
    const dirRows = (side, label) => dir.filter((c) => c.side === side).slice(0, nDir).map((c) => [[`方向型・${label}`],
      [`${c.stock_id} ${c.stock_name}`], [lightText(lights.get(c.stock_id), c.side)], [dashOf(c), "num"], [dirChance(lights, c), "num"], [`${c.leg.code} ${c.leg.name}`],
      [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]);
    const rows = [
      ...dirRows("看多", "看好"),
      ...dirRows("看空", "不看好"),
      ...(w.top ?? []).filter(ok).slice(0, 3).map((c) => [["跨式"], [`${c.stock_id} ${c.stock_name}`], [lightText(lights.get(c.stock_id))], ["—", "num"], ["—", "num"],
        [c.legs.map((x) => x.code).join("＋")], [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]),
    ];
    const has = (label) => rows.some((r) => r[0][0] === label);
    const noDir = [["方向型・看好", "方向型看好"], ["方向型・不看好", "方向型不看好"]].filter(([l]) => !has(l)).map(([, t]) => t);
    const gone = (noDir.length ? `今天${noDir.join("、")}沒有符合條件的權證。` : "")
      + (has("跨式") ? "" : "今天跨式沒有可行機率 50% 以上的（跨式不押方向，只看貴不貴，不建議的不列）。");
    cards.push(summaryCard(`權證（放 ${w.horizon ?? 15} 個交易日；跨式不列不建議的；方向型只看方向，權證貴不貴不影響）`, [
      rows.length ? simpleTable([["類型"], ["股票"], ["燈號"], [`虛線第 ${w.directional?.dash_days ?? 15} 天`, "num"], ["方向機率（一個月，有歷史驗證）", "num"], ["權證"],
        ["可行機率", "num"], ["平均報酬", "num"]], rows)
        : Object.assign(document.createElement("p"), { className: "muted", textContent: "今天沒有符合條件的權證。" }),
      Object.assign(document.createElement("p"), { className: "muted small", textContent: gone + lightAgree(dir, lights, w.directional) })]));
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
// 比較圖股票清單的排序（使用者要求）；上漲／下跌機會和其他分頁相同（接下來一個月，照過去走勢比對）。
// 15 天、30 天上漲／下跌幅度：看圖上的虛線（使用者 2026-12-03 說明「是綠色虛線與紅色虛線」；同一天顏色改成台股習慣，
// 2026-12-07 起虛線照燈號上色，改叫上漲虛線、下跌虛線）。上漲看上漲虛線、下跌看下跌虛線（這檔自己過去最像、之後漲／之後跌的那一段），
// 第 15、30 天換算成現在價格的漲跌幅。
// 是過去的例子，不是預測
const CHART_SORTS = {
  code: "依股票代號", up: "依上漲機會（高到低）", down: "依下跌機會（高到低）",
  up15: "依 15 天上漲幅度（上漲虛線）", down15: "依 15 天下跌幅度（下跌虛線）",
  up30: "依 30 天上漲幅度（上漲虛線）", down30: "依 30 天下跌幅度（下跌虛線）",
};
// 漲跌幅：小數一位，帶正負號（例如 +3.3%、−0.4%）
const chg1 = (v) => (v == null ? "—" : `${v >= 0 ? "+" : "−"}${(Math.abs(v) * 100).toFixed(1)}%`);
// 上漲虛線（up = true，之後漲）或下跌虛線（之後跌）第 t 天，換算成現在價格的漲跌幅；和圖上畫的、表格「換算成現在」的算法相同
const ownChg = (c, up, t) => {
  const o = (c?.own ?? []).find((x) => x.up === up);
  const now = c?.close?.[c.close.length - 1];
  return o?.fwd?.[t - 1] != null && now ? o.fwd[t - 1] / now - 1 : null;
};
// 虛線排序的歷史檢驗（ml/chart_sort_compare.py，2021 年起每天的前 10 名）；使用者 2026-12-03 決定維持虛線排序並加註
const sortCheckText = (cc, days, up) => {
  const r = cc.sort_check?.[`${days} 天${up ? "上漲" : "下跌"}`];
  if (!r || r.ex == null || r.hit == null || r.hit_all == null || r.p_rand == null) return "";
  const ex = Math.abs(r.ex) < 0.001 ? "和全部股票平均差不多"
    : `${!up && r.ex > 0 ? "反而" : ""}比全部股票平均${r.ex > 0 ? "多漲" : "少漲"} ${(Math.abs(r.ex) * 100).toFixed(1)}%`;
  const verdict = r.p_rand >= 0.8 ? "比隨便挑好一點"
    : `${r.p_rand <= 0.2 ? "比隨便挑還差" : "和隨便挑差不多"}，不能用來找會${up ? "漲" : "跌"}的股票`;
  return `檢驗（2021 年起）：照這個排序挑前 10 名，之後 ${days} 天${ex}，真的${up ? "漲" : "跌"}的有 ${pct(r.hit)}`
    + `（全部股票 ${pct(r.hit_all)}），${verdict}。`;
};
const SCEN_PLAIN = {
  一路漲: "前 15 個交易日漲，後 15 個交易日也漲",
  先漲後跌: "前 15 個交易日漲，後 15 個交易日跌",
  先跌後漲: "前 15 個交易日跌，後 15 個交易日漲",
  一路跌: "前 15 個交易日跌，後 15 個交易日也跌",
};
const SCEN_DIR = { 一路漲: ["up", "up"], 先漲後跌: ["up", "down"], 先跌後漲: ["down", "up"], 一路跌: ["down", "down"] };
const ymd = (d) => d.replaceAll("-", "/");
const chg = (r) => `${r >= 0 ? "+" : "−"}${pct(Math.abs(r), 1)}`;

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

function compareSvg(c, id, x) {
  const W = 760, H = 330, L = 58, R = 128, T = 22, B = 30;
  const sx = (d) => L + ((d + 60) / 90) * (W - L - R);
  // 價格範圍：現在的線圖、八成範圍、四種走勢、這檔自己過去最像的兩段；最像的例子超出時截掉，不讓少數極端的例子把圖壓扁
  const own = c.own ?? [];
  const ys = [...c.close, ...c.band.q10, ...c.band.q90, ...c.scenarios.flatMap((s) => s.path ?? []),
    ...own.flatMap((o) => [...o.back, ...o.fwd])];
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
    "aria-label": `${id} 最近 60 個交易日的線圖、過去最像的線圖、這檔自己過去最像的兩段，以及接下來 30 個交易日的模擬走勢` });
  const clipId = `cc-clip-${id}`;
  const clip = svgEl("clipPath", { id: clipId });
  clip.append(svgEl("rect", { x: L, y: T, width: W - L - R, height: H - T - B }));
  const defs = svgEl("defs");
  defs.append(clip);
  svg.append(defs, svgEl("rect", { x: sx(0), y: T, width: sx(30) - sx(0), height: H - T - B, class: "future" }));
  for (const v of niceTicks(lo, hi)) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: sy(v), y2: sy(v), class: "grid" }),
      svgEl("text", { x: L - 6, y: sy(v) + 4, "text-anchor": "end", class: "axis" }, priceFmt(v)));
  }
  for (const [d, t] of [[-60, "−60"], [-40, "−40"], [-20, "−20"], [0, "今天"], [15, "+15"], [20, "+20"], [30, "+30"]]) {
    svg.append(svgEl("text", { x: sx(d), y: H - 10, "text-anchor": "middle", class: "axis" }, t));
  }
  svg.append(svgEl("text", { x: W - R + 6, y: H - 10, class: "axis" }, "（交易日）"),
    svgEl("text", { x: (sx(-60) + sx(0)) / 2, y: T - 8, "text-anchor": "middle", class: "axis" }, "最近 60 個交易日"),
    svgEl("text", { x: (sx(0) + sx(15)) / 2, y: T - 8, "text-anchor": "middle", class: "axis" }, "前 15 天"),
    svgEl("text", { x: (sx(15) + sx(30)) / 2, y: T - 8, "text-anchor": "middle", class: "axis" }, "後 15 天"),
    svgEl("line", { x1: sx(0), x2: sx(0), y1: T, y2: H - B, class: "mark" }),
    svgEl("line", { x1: sx(15), x2: sx(15), y1: T, y2: H - B, class: "mark" }));
  // 200 種走法的範圍：淺色八成、深色一半
  const area = (a, b, cls) => svgEl("polygon", { class: cls, points: [...days(0, 30).map((d) => [d, c.band[a][d]]),
    ...days(0, 30).reverse().map((d) => [d, c.band[b][d]])].map(([d, v]) => `${sx(d).toFixed(1)},${sy(v).toFixed(1)}`).join(" ") });
  svg.append(area("q90", "q10", "band80"), area("q75", "q25", "band50"));
  // 過去最像的線圖（換算成這檔股票的價格）
  const g = svgEl("g", { "clip-path": `url(#${clipId})` });
  for (const m of c.matches) {
    const pl = line([...m.back.map((_, j) => -60 + 3 * j), ...days(1, 30)], [...m.back, ...m.fwd], "match");
    pl.append(svgEl("title", {}, `${m.name || m.stock_id} ${m.date}`));
    g.append(pl);
  }
  // 這檔自己過去最像的兩段（上漲虛線＝之後漲、下跌虛線＝之後跌；使用者要求）：只是讓人對照的例子，不是預測，也不參與算機率。
  // 2026-12-07 起照燈號上色（使用者要求「所有的虛線可以用燈號來畫」）：今天以後每一天照「股價照這條線走到這裡時的燈號」
  // （o.lights，ml/stock_turning.py 的 path_trend），紅＝上漲趨勢、綠＝下跌趨勢，換邊的那天畫轉折燈加箭頭；
  // 今天以前是例子自己的過去，畫灰色。燈號跟著大盤的 ETF 沒有 o.lights，照舊整條紅（之後漲）或綠（之後跌）
  const labels = [];
  const flipMarks = [];
  const up0 = trendNow(c, x);
  for (const o of own) {
    const back = o.back.map((_, j) => -60 + 3 * j);
    const pts = [[...back, ...days(1, 30)], [...o.back, ...o.fwd]];
    const flips = o.lights ? lightFlips(o.lights, up0) : [];
    const og = svgEl("g", { class: o.up ? "own-up" : "own-down" });
    og.append(svgEl("title", {}, `${dashName(o.up)}：${id} 自己 ${ymd(o.date)} 那段，之後 30 個交易日實際 ${chg(o.ret)}（${o.scenario}）`
      + (o.lights ? `；照這條線走，燈號${flipText(flips, up0)}（只是例子）` : "")), line(...pts, "hit"));
    if (o.lights) {
      og.append(line(back, o.back, "own-line own-past"));
      for (const [a, b, v] of lightRuns(o.lights)) {
        og.append(line(days(a - 1, b), [a > 1 ? o.fwd[a - 2] : o.back[o.back.length - 1], ...o.fwd.slice(a - 1, b)], `own-line t-${v}`));
      }
      for (const f of flips) {
        flipMarks.push({ cx: sx(f.day), cy: sy(o.fwd[f.day - 1]), up: f.up, text: `第 ${f.day} 天 ${flipArrow(f.up)}`,
          tip: `${dashName(o.up)}第 ${f.day} 天 ${flipArrow(f.up)}：股價照這條虛線走的話，這天${f.up ? "漲過" : "跌破"}確認價位，`
            + `燈號換成${f.up ? "上漲" : "下跌"}趨勢（只是例子，不是預測）` });
      }
    } else {
      og.append(line(...pts, "own-line"));
    }
    g.append(og);
    labels.push({ y: sy(o.fwd[29]), y0: sy(o.fwd[29]), text: `${dashName(o.up)} ${ymd(o.date).slice(0, 7)}`, cls: "own-label" });
  }
  svg.append(g);
  if (showConfirm) {
    svg.append(svgEl("line", { x1: L, x2: W - R, y1: sy(c.confirm), y2: sy(c.confirm), class: "confirm" }),
      svgEl("text", { x: L + 4, y: sy(c.confirm) - 4, class: "confirm-label" }, `確認${c.from_high ? "轉成上漲" : "轉成下跌"} ${priceFmt(c.confirm)}`));
  }
  svg.append(line(days(-60, 0), c.close, "now"));
  // 四種走勢：每種走勢的例子每天取中間值；前 15、後 15 天依那一段漲或跌上色
  for (const s of c.scenarios) {
    if (!s.path) continue;
    const [first, second] = SCEN_DIR[s.name];
    svg.append(line(days(0, 15), s.path.slice(0, 16), first), line(days(15, 30), s.path.slice(15), second));
    labels.push({ y: sy(s.path[30]), y0: sy(s.path[30]), text: `${s.name} 機會 ${pct(s.p)}` });
  }
  // 第 20 天：頁面上的上漲／下跌機會（和其他分頁相同）。不再把四種走勢加起來當「前 15 天漲的機會」：
  // 它們各自校正、偏向平均（台積電 54% vs 上漲 65%，使用者發現）；對齊的兩段式沒通過檢驗，依事先設定改標這裡
  // （docs/preregistration/chart_compare.md 2026-12-03 補充）
  const up = x?.prob?.up;
  // 字佔的範圍（估的：中文一個字寬、英數字六成），轉折燈的字用來避開別的字和燈
  const textW = (s, size) => [...s].reduce((w, ch) => w + (ch.codePointAt(0) > 0x2000 ? size : 0.6 * size), 0);
  const boxOf = (tx, ty, w, anchor) => {
    const x0 = anchor === "end" ? tx - w : anchor === "middle" ? tx - w / 2 : tx;
    return [x0, ty - 10, x0 + w, ty + 3];
  };
  const boxes = flipMarks.map((m) => [m.cx - 8, m.cy - 8, m.cx + 8, m.cy + 8]);
  if (up != null) {
    const note = String(x.prob.up_label ?? "有歷史驗證").startsWith("有歷史驗證") ? "" : "（僅供參考）";
    const top = sy(c.band.q90[20]), bottom = sy(c.band.q10[20]);
    const t1 = `第 20 天漲的機會 ${pct(up)}${note}`, t2 = `跌的機會 ${pct(1 - up)}${note}`;
    const y1 = Math.max(T + 12, top - 8), y2 = Math.min(H - B - 6, bottom + 16);
    boxes.push(boxOf(sx(20) - 4, y1, textW(t1, 12), "end"), boxOf(sx(20) - 4, y2, textW(t2, 12), "end"));
    svg.append(svgEl("line", { x1: sx(20), x2: sx(20), y1: top, y2: bottom, class: "mark" }),
      svgEl("text", { x: sx(20) - 4, y: y1, "text-anchor": "end", class: "branch-label up-text" }, t1),
      svgEl("text", { x: sx(20) - 4, y: y2, "text-anchor": "end", class: "branch-label down-text" }, t2));
  }
  // 轉折燈畫在最上層（四種走勢的實線也不會蓋住），超出圖的範圍就截掉，和虛線一樣
  if (flipMarks.length) {
    const mg = svgEl("g", { "clip-path": `url(#${clipId})` });
    mg.append(...flipMarks.map((m) => turnMark(m.cx, m.cy, 6, m.tip)));
    svg.append(mg);
  }
  // 轉折燈旁邊寫第幾天、往哪邊轉：放在線比較空的那一側（往上轉的線從左下來、往右上去，字放左上或右下；往下轉的相反），
  // 和別的字、別的燈重疊就換一邊，都擠不下只留燈（滑過去看得到）
  for (const m of flipMarks) {
    if (m.cy < T || m.cy > H - B) continue;
    const w = textW(m.text, 11.5);
    const tries = m.up ? [["end", -8, -8], ["start", 8, 17], ["middle", 0, -10], ["middle", 0, 20]]
      : [["end", -8, 17], ["start", 8, -8], ["middle", 0, 20], ["middle", 0, -10]];
    for (const [anchor, dx, dy] of tries) {
      const b = boxOf(m.cx + dx, m.cy + dy, w, anchor);
      if (b[0] < L + 2 || b[2] > sx(30) - 2 || b[1] < T + 2 || b[3] > H - B - 2) continue;
      if (boxes.some((o) => b[0] < o[2] && o[0] < b[2] && b[1] < o[3] && o[1] < b[3])) continue;
      boxes.push(b);
      svg.append(svgEl("text", { x: m.cx + dx, y: m.cy + dy, "text-anchor": anchor, class: "flip-label" }, m.text));
      break;
    }
  }
  labels.sort((a, b) => a.y - b.y);
  for (let i = 1; i < labels.length; i++) labels[i].y = Math.max(labels[i].y, labels[i - 1].y + 15);
  const over = labels.length ? labels[labels.length - 1].y - (H - B) : 0;
  if (over > 0) for (const l of labels) l.y -= over;
  for (const l of labels) {
    svg.append(svgEl("line", { x1: sx(30) + 2, x2: sx(30) + 8, y1: l.y0, y2: l.y - 4, class: "leader" }),
      svgEl("text", { x: sx(30) + 10, y: l.y, class: l.cls ? `scen-label ${l.cls}` : "scen-label" }, l.text));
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

// 一格：紅色系畫在上半、綠色系畫在下半、灰畫在中間，不靠顏色也看得出偏哪一邊；重算的淡色
const lhCell = (c, i, recon) => svgEl("rect", {
  class: `lh-c lv-${c}${recon ? " recon" : ""}`, x: i * LH_W + 1, y: codeSide(c) > 0 ? 1 : codeSide(c) < 0 ? LH_H / 2 + 1 : LH_H / 4 + 1,
  width: LH_W - 2, height: LH_H / 2 - 2, rx: 1.5,
});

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
  if (showRecon && lh.recon.some(Boolean)) box.append(item("2", true, `淡色：重算的日子（${mdDate(lh.logged_from)} 以前）`));
  return box;
}

// ---------------------------------------------------------------- 換邊的機會與虛線的例子（docs/preregistration/turn_30.md）
// 預測：到第 k 個交易日為止，上漲／下跌趨勢換過的機會（第 5、10、20、30 天有歷史驗證）；顏色越深越可能已經換了。
// 虛線的例子：股價照比較圖的上漲、下跌虛線走的話，每天是上漲（U）還是下跌（D）趨勢（使用者 2026-12-04 要求；只是例子，不是預測）；
// 2026-12-07 起比較圖和小圖的虛線也照這個上色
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

// 虛線的例子：一格一天，上漲趨勢畫在上半（紅）、下跌趨勢畫在下半（綠），和虛線同色；外框是虛線，表示只是例子
function trendStrip(codes, tip, label) {
  const n = codes.length;
  const svg = svgEl("svg", { class: "lh-strip big", viewBox: `0 0 ${n * LH_W} ${LH_H}`, role: "img", "aria-label": label });
  svg.append(svgEl("line", { class: "lh-mid", x1: 0, x2: n * LH_W, y1: LH_H / 2, y2: LH_H / 2 }));
  [...codes].forEach((c, i) => {
    const g = svgEl("g");
    g.append(svgEl("title", {}, tip(i, c)), svgEl("rect", { class: "lh-hit", x: i * LH_W, y: 0, width: LH_W, height: LH_H }),
      svgEl("rect", { class: `lh-ex lv-${c === "U" ? "2" : "6"}`, x: i * LH_W + 1.5, y: c === "U" ? 1.5 : LH_H / 2 + 1.5,
        width: LH_W - 3, height: LH_H / 2 - 3, rx: 1 }));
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

// 每檔線圖下方：過去 30 個交易日的實際燈號與當時的預測、接下來 30 個交易日（虛線的例子與換邊的機會）
function lightHistoryBlock(lh, id, x, c) {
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
  // 過去：實際燈號，下面一列是 30 個交易日前那天算的換邊機會
  box.append(Object.assign(document.createElement("p"), { className: "small lh-sub", textContent: `過去 ${codes.length} 個交易日（已經發生的事）` }));
  const past = document.createElement("div");
  past.className = "lh-rows";
  lhRow(past, "當天的燈號", lightStrip(seq, lh, true, recons));
  const origin = lh.forecast?.origin;
  if (fc?.curve) {
    const up0 = fc.trend > 0;
    lhRow(past, `${mdDate(origin)} 算的換邊機會${lh.forecast.recon ? "（重算）" : ""}`, probStrip(fc.curve,
      (i, p) => `${mdDate(lh.days[i])}（第 ${i + 1} 天）：${mdDate(origin)} 算的「到這天為止換成${otherWay(up0)}趨勢」的機會 ${pct(p)}`,
      `${mdDate(origin)} 算的換邊機會，30 天 ${pct(pAt(fc.curve, 30))}`));
  }
  lhAxis(past, mdDate(lh.days[0]), mdDate(lh.days[lh.days.length - 1]));
  box.append(past);
  const ch = lightChanges(seq, { ...lh, recon: recons });
  const turns = trendTurns(trend);
  let text = ch.length
    ? `這 ${codes.length} 個交易日換燈 ${ch.length} 次：`
      + ch.map((v) => `${mdDate(v.date)} ${LIGHT_NAME[v.from]}→${LIGHT_NAME[v.to]}${v.recon ? "（重算）" : ""}`).join("、") + "。"
    : known.length ? `這 ${known.length} 個交易日都是${LIGHT_NAME[known[0]]}，沒有換燈。` : "還沒有燈號的記錄。";
  if (!follow && trend) text += turns ? `上漲／下跌趨勢（已經發生的，不是燈號）換了 ${turns} 次。` : "上漲／下跌趨勢（已經發生的，不是燈號）沒有換。";
  if (follow) {
    text += `${id} 跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}，這裡畫的是大盤每一天之後 5 天的機會換成的燈號：`
      + `淡色是用那天以前的資料重新算的（${mdDate(lh.logged_from)} 起有每天的記錄）。ETF 沒有檢驗過換邊的機會，所以不畫預測和虛線的例子。`;
  } else {
    if (known.length < codes.length) text += `其中 ${codes.length - known.length} 天沒有資料（空白）。`;
    if (recons.some(Boolean)) {
      text += `淡色是 ${mdDate(lh.logged_from)} 以前的日子：那時還沒有新燈號的每天記錄，${LH_CHECK}。`;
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
      textContent: `${mdDate(origin)} 那天這檔不在選股範圍，那時沒有算換邊的機會，所以沒有當時的預測可以對照。`,
    }));
  }
  // 接下來：虛線的例子（使用者要求）與換邊的機會（預測）
  const curve = x?.prob?.turn_curve;
  const own = follow ? [] : (c?.own ?? []).filter((o) => o.lights);  // 2026-12-08 起沒有 o.lights（虛線不再照趨勢上色）
  if (!curve && !own.length) return box;
  const up = (x?.state ?? 1) > 0;
  box.append(Object.assign(document.createElement("p"), { className: "small lh-sub", textContent: "接下來 30 個交易日（還沒發生）" }));
  const fut = document.createElement("div");
  fut.className = "lh-rows";
  for (const o of own) {
    lhRow(fut, `照${dashName(o.up)}走`, trendStrip(o.lights,
      (i, v) => `第 ${i + 1} 個交易日：照${dashName(o.up)}走的話是${v === "U" ? "上漲趨勢（深紅或淺紅）" : "下跌趨勢（深綠或淺綠）"}（只是例子）`,
      `照${dashName(o.up)}走的燈號`), "own-any");
  }
  if (curve) {
    lhRow(fut, "換邊的機會", probStrip(curve,
      (i, p) => `第 ${i + 1} 個交易日：到這天為止換成${otherWay(up)}趨勢的機會 ${pct(p)}${CHECK_DAYS.includes(i + 1) ? "（有歷史驗證）" : ""}`,
      `接下來換邊的機會，30 天 ${pct(pAt(curve, 30))}`));
  }
  lhAxis(fut, "第 1 天", "第 30 個交易日");
  box.append(fut);
  const lines = [];
  for (const o of own) {
    const i = [...o.lights].findIndex((v) => (v === "U") !== up);
    lines.push(`照${dashName(o.up)}（${ymd(o.date)} 那段之後${o.up ? "漲" : "跌"}）走：`
      + (i < 0 ? `30 個交易日都還是${up ? "上漲" : "下跌"}趨勢` : `第 ${i + 1} 個交易日${up ? "跌破" : "漲過"}確認價位，轉成${otherWay(up)}趨勢`));
  }
  if (own.length) {
    box.append(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: lines.join("；") + "。兩條虛線是刻意各挑一段之後漲、之後跌的過去例子，只是例子，不是預測。"
        + "照虛線走的燈號只分上漲（深紅、淺紅）和下跌（深綠、淺綠）趨勢：淺紅、淺綠要看成交量等資料，虛線沒有；"
        + "確認轉向的價位會跟著新高、新低移動，門檻用今天的。",
    }));
  }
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
          + (stocks.length > pairs.length ? `另外 ${stocks.length - pairs.length} 檔那天不在選股範圍、沒有預測（表上是「—」）。` : "")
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
          ? `淡色是 ${mdDate(lh.logged_from)} 以前的日子：那時還沒有新燈號的每天記錄，${LH_CHECK}；虛線右邊是每天的記錄。` : "")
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
  const sc = c.scenarios.filter((s) => s.path);
  const own = c.own ?? [];
  // 自選清單的 ETF 有自己的標示（四種走勢只在一般股票上驗證過）
  const verified = String(c.scenario_label ?? cc.scenario_label ?? "").startsWith("有歷史驗證");
  // 灰色範圍是哪一種：風險模型（一般股票）或 200 種模擬走法（ETF）；各自的檢驗結果
  const riskBand = c.band_source === "風險模型";
  const bandVerified = String((riskBand ? cc.band_label : cc.range_label) ?? "").startsWith("有歷史驗證");
  const base = cc.scenario_check?.base ?? {};
  const lib = cc.library ?? {};
  const out = [];
  // 漲跌只寫一個數字：一個月的上漲／下跌機會（和其他分頁、股票清單相同）；四種走勢另外列，不加總
  out.push(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: (x?.prob ? `接下來一個月（20 個交易日）：上漲 ${upCell(x)}、下跌 ${downCell(x)}；`
        + `轉折 ${x.position ? `${comingDir(x.position)} ` : ""}${probCell(x.prob.turn, x.prob.turn_label)}（和其他分頁相同）`
        + `${x.prob.turn5 != null ? `；一週內（5 個交易日）確認轉向的機會 ${probCell(x.prob.turn5, x.prob.turn5_label)}` : ""}`
        + `${x.prob.turn30 != null ? `、30 個交易日內 ${probCell(x.prob.turn30, x.prob.turn30_label)}` : ""}。` : "")
      + (x?.prob?.up30 != null ? `30 個交易日後比現在高的機會 ${probCell(x.prob.up30, x.prob.up30_label)}。` : "")
      + `接下來 30 個交易日的四種走勢：${sc.map((s) => `${s.name} ${pct(s.p)}`).join("、")}`
      + `（${verified ? "有歷史驗證，但每檔差別不大" : "僅供參考"}）。`,
  }));
  if (c.mirror_of) {
    const m = c.mirror_of;
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `${id} 每天和 ${m.stock_id} ${m.name} 反方向走，一個月後兩檔幾乎不會一起漲（2016 年起約 1%）。`
        + `所以未來走勢的範圍、彩色線、四種走勢和漲跌的機會，都是用 ${m.stock_id} 的模擬反過來算的；灰色細線（過去最像的 8 張線圖）和兩條虛線仍是 ${id} 自己的例子。`
        + (x?.light_from && x.light_from !== "TAIEX"
          ? `燈號、確認轉向的價位和轉折的機會也照 ${x.light_from} 反過來：${x.light_from} 確認轉向時，${id} 就確認反方向的轉向。` : ""),
    }));
  }
  // 跟著大盤燈號走的 ETF（2026-12-03 起）：確認價位的虛線和轉折的機會是大盤燈號換算的，線圖比對仍是這檔自己的
  if (x?.light_from === "TAIEX") {
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      textContent: `${id} 的燈號、確認轉向的價位和轉折的機會跟著大盤燈號${x.light_k < 0 ? "反過來" : ""}：`
        + `加權指數漲（跌）到大盤燈號轉向的價位時，${id} 大約會在這個價格，燈號就跟著轉向；轉折的機會用大盤的（僅供參考）。`
        + (c.mirror_of ? "" : `過去最像的線圖、四種走勢和漲跌的機會仍是用 ${id} 自己的走勢找的例子。`),
    }));
  }
  out.push(compareSvg(c, id, x));
  out.push(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: `30 個交易日後的價格（${riskBand ? "風險模型的範圍" : "200 種模擬走法"}，${bandVerified ? "有歷史驗證" : "僅供參考"}）：`
      + `一半的機會在 ${priceFmt(c.band.q25[30])}–${priceFmt(c.band.q75[30])} 之間（深色），`
      + `八成的機會在 ${priceFmt(c.band.q10[30])}–${priceFmt(c.band.q90[30])} 之間（淺色）；現在 ${priceFmt(now)}。`
      + (riskBand ? "範圍以現在價格為中心、上下對稱，不猜漲跌；漲跌請看上面的上漲機會。" : ""),
  }));
  const legend = document.createElement("div");
  legend.className = "cc-legend";
  const litOwn = own.some((o) => o.lights);
  for (const [cls, t] of [["now", "這檔股票最近 60 個交易日"], ["match", "過去最像的 8 張線圖"], ["band", riskBand ? "灰色範圍（風險模型）：深色是一半的機會，淺色是八成" : "200 種模擬走法：深色是中間一半，淺色是八成"],
    ["up", "那一段漲"], ["down", "那一段跌"],
    // 虛線照燈號上色（2026-12-07 起）；燈號跟著大盤的 ETF 照舊用顏色分上漲、下跌虛線
    ...(litOwn ? [["own-up", "虛線紅色：照這條虛線走是上漲趨勢"], ["own-down", "虛線綠色：下跌趨勢"], ["own-past", "虛線灰色：例子自己的過去"],
      ...(own.some((o) => lightFlips(o.lights ?? "", trendNow(c, x)).length) ? [["turn", "轉折燈：照虛線走、燈號換邊的那天"]] : [])]
      : [...(own.some((o) => o.up) ? [["own-up", "上漲虛線：自己過去最像、之後漲的例子"]] : []),
        ...(own.some((o) => !o.up) ? [["own-down", "下跌虛線：自己過去最像、之後跌的例子"]] : [])]),
    ...(c.confirm ? [["confirm", "確認轉向的價位"]] : [])]) {
    const item = document.createElement("span");
    item.append(cls === "turn" ? turnDot() : Object.assign(document.createElement("i"), { className: `sw ${cls}` }), document.createTextNode(t));
    legend.append(item);
  }
  out.push(legend);
  // 這一檔過去 30 個交易日的燈號（使用者要求放在線圖下方；已經發生的事）
  const lhb = lightHistoryBlock(stl?.light_history, id, x, c);
  if (lhb) out.push(lhb);
  out.push(simpleTable([["走勢"], ["怎麼走"], ["接下來 30 個交易日的機率", "num"], ["平常一檔股票", "num"], ["中間的例子 30 天後", "num"]],
    sc.map((s) => {
      const end = s.path[30];
      return [[s.name], [SCEN_PLAIN[s.name]], [`${pct(s.p)}${verified ? "" : "（僅供參考）"}`, "num"], [pct(base[s.name]), "num"],
        [`${priceFmt(end)}（${end >= now ? "+" : "−"}${pct(Math.abs(end / now - 1))}）`, "num"]];
    })));
  if (own.length) {
    const n = c.own_in_examples;
    out.push(Object.assign(document.createElement("p"), {
      className: "small",
      // 使用者看到「之後跌」的虛線和偏漲的機會方向相反而困惑：寫明是刻意一漲一跌各挑一段
      textContent: `兩條虛線是刻意各挑一段「之後漲」（上漲虛線）、一段「之後跌」（下跌虛線）的例子，都是 ${id} 自己過去最像現在的：`
        + `${own.map((o) => `${ymd(o.date)} 那段之後${o.up ? "漲" : "跌"}`).join("、")}。`
        + "它們讓你看兩種結果的樣子，不是預測，也不代表哪一邊機會比較大；"
        + (c.mirror_of ? `機會是用 ${c.mirror_of.stock_id} 的 200 張反過來算的。`
          : `機會是用全部股票裡最像的 200 張算的${n != null ? `（其中 ${n} 張是 ${id} 自己的過去）` : ""}。`)
        + (litOwn ? "虛線照燈號上色：股價照這條線走的話，紅色那幾天是上漲趨勢、綠色那幾天是下跌趨勢，換邊的那天畫轉折燈加箭頭；"
          + "所以上漲虛線也可能先是綠色（還沒漲過確認價位），下跌虛線也可能先是紅色（還沒跌破）。" : ""),
    }));
    out.push(simpleTable([["虛線"], ["那時候（對應今天）"], ["之後 30 個交易日實際", "num"], ["走勢"], ["換算成現在，30 天後", "num"], ["像的程度"]],
      own.map((o) => {
        const end = o.fwd[29];
        return [[dashName(o.up)], [ymd(o.date)], [chg(o.ret), "num"], [o.scenario],
          [`${priceFmt(end)}（${chg(end / now - 1)}）`, "num"], [o.as_close == null ? "—" : o.as_close ? "很像" : "沒那麼像"]];
      })));
    out.push(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "「很像」是說它和現在的差距，在全部股票裡最像的 200 張的範圍內。"
        + "換算成現在價格的方式和其他線相同（照這檔現在平常的漲跌幅度放大或縮小），所以和當時的實際漲跌不完全一樣。",
    }));
  }
  const bc = cc.band_check ?? {};
  const scc = cc.scenario_check ?? {};
  out.push(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: `最像的 8 張：${c.matches.map((m) => `${m.date.replaceAll("-", "/")} ${m.name || m.stock_id}`).join("、")}。`
      + "這些是過去真的發生的走勢，只是例子，不是預測。",
  }));
  out.push(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: `怎麼模擬：把這檔股票最近 60 個交易日的走勢，和 ${lib.from ? lib.from.slice(0, 4) : "2012"} 年以來 ${fmtNum(lib.stocks ?? 0)} 檔股票、`
      + `${fmtNum(lib.count ?? 0)} 張過去的線圖比，找最像的 200 張（離確認轉向的價位也要差不多遠）。`
      + "它們之後 30 個交易日的走勢，照這檔股票平常的漲跌幅度換算成它的價格，就是 200 種可能的走法。"
      + `四種走勢的機率${verified ? `有歷史驗證：2021 年起，預測和實際的差距都在 ${Math.ceil((scc.max_gap ?? 0.05) * 100)} 個百分點以內，比只用平常的比例準一點`
        : c.scenario_label ? "只在一般股票上驗證過，這檔僅供參考" : "沒有通過歷史驗證，僅供參考"}`
      + (scc.ranges ? `；但每檔差別不大：${Object.entries(scc.ranges).map(([k, [a, b]]) => `${k} ${pct(a)}–${pct(b)}`).join("、")}。` : "。")
      + "四種走勢是各自校正的，數字偏向平均，不要加起來看漲跌（例如一路漲＋先漲後跌）；漲跌請看一個月的上漲機會，"
      + "它對第 15 天比現在高或低也準（2021 年起驗證，差距在 3 個百分點以內）。"
      + (riskBand
        ? `灰色範圍${bandVerified ? "有歷史驗證" : "僅供參考"}：用風險模型預測這檔接下來的漲跌幅度，以現在價格為中心上下對稱畫出，不猜方向。`
          + `2021 年起，第 30 天實際有 ${pct(bc["30"]?.["中間一半"])} 落在深色範圍內（應該是 50%）、${pct(bc["30"]?.["八成"])} 落在淺色範圍內（應該是 80%），`
          + "第 10、20 天也差不多；超出範圍時，往上超出的比往下多一點（這幾年股票多半上漲）。"
        : "灰色範圍僅供參考：這檔沒有風險模型，用 200 種模擬走法的範圍（只在一般股票上檢驗過，大小大致對，但沒有通過分組的檢驗）。"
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
const WARRANT_LIQ = ["quote", "spread", "volume", "depth", "iv"]; // 成交、掛單或報價不夠（清單裡分開列）
function warrantCountText(b, reasons) {
  const n = (k) => b.counts?.[k] ?? 0;
  const parts = [[reasons.days ?? "快到期", n("days")], [reasons.money ?? "價內外太多", n("money")],
    ["成交、掛單太少或沒有報價", WARRANT_LIQ.reduce((s, k) => s + n(k), 0)], ["牛熊證等其他類型", n("kind")], ["資料不完整", n("data")]]
    .filter(([, v]) => v > 0).map(([t, v]) => `${t}${t.endsWith("）") ? "" : " "}${nf(v)} 檔`);
  return `還在交易的有 ${nf(b.total)} 檔（認購 ${nf(b.calls)}、認售 ${nf(b.puts)}），符合條件的 ${nf(n("ok"))} 檔`
    + (parts.length ? `；其他的不符合：${parts.join("、")}` : "") + "。";
}

function warrantListBody(r, reasons) {
  const small = (t) => Object.assign(document.createElement("p"), { className: "muted small", textContent: t });
  if (!r?.rows) return [small("還沒有權證清單：等今晚的每日更新跑完就會出現。")];
  // 每列：代號、名稱、認購（1）／認售（0）、履約價、最後交易日、價內外、買價、賣價、成交張數、原因（ml/warrants.py 的 LIST_FIELDS）
  const groups = new Map(Object.keys(reasons).map((k) => [k, []]));
  for (const row of r.rows) {
    if (!groups.has(row[9])) groups.set(row[9], []);
    groups.get(row[9]).push(row);
  }
  const search = Object.assign(document.createElement("input"), { type: "search", placeholder: "搜尋權證代號或名稱，例如 043363" });
  search.setAttribute("aria-label", "搜尋這檔股票的權證");
  const holder = document.createElement("div");
  const fix = (v) => (v == null ? "—" : v.toFixed(2));
  const draw = () => {
    const q = search.value.trim();
    const parts = [];
    for (const [k, rows] of groups) {
      const hit = q ? rows.filter((x) => x[0].includes(q) || x[1].includes(q)) : rows;
      if (!hit.length) continue;
      const g = document.createElement("details");
      g.open = Boolean(q) || k === "ok";
      g.append(Object.assign(document.createElement("summary"), { textContent: `${reasons[k] ?? k}：${nf(hit.length)} 檔` }),
        simpleTable([["權證"], ["類型"], ["履約價", "num"], ["價內外", "num"], ["最後交易日"], ["買價", "num"], ["賣價", "num"], ["成交（張）", "num"]],
          hit.map((x) => [[`${x[0]} ${x[1]}`], [x[2] ? "認購" : "認售"], [priceFmt(x[3]), "num"], [x[5] == null ? "—" : moneyText(x[5]), "num"],
            [x[4]], [fix(x[6]), "num"], [fix(x[7]), "num"], [x[8] == null ? "—" : nf(x[8]), "num"]])));
      parts.push(g);
    }
    holder.replaceChildren(...(parts.length ? parts
      : [small(`這檔股票還在交易的權證裡找不到「${q}」：可能已經到期、標的不是這檔，或是資料日期之後才上市。`)]));
  };
  search.addEventListener("input", draw);
  draw();
  return [small(`資料日期 ${r.as_of ?? "—"}，來源是證交所、櫃買中心的權證資料，標的照官方的股票代號對。每檔只寫第一個不符合的條件`
    + "（照分組的順序檢查）；買價、賣價、成交只有通過前面條件的才去抓。"), search, holder];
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
    textContent: `${id}${name ? ` ${name}` : ""} 的權證${wt?.as_of ? `（報價日期 ${wt.as_of}）` : ""}`,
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
      [l.last_day], [l.ask.toFixed(2), "num"], [pct(l.iv_ask), "num"], [fmtNum(Math.round(l.volume)), "num"],
      [pct(l.feasibility), "num"], [pct(l.p_win), "num"], [signedPct(l.mean), "num"]]));
    for (const [nm, legs, n] of [["認購（股價漲才會賺）", e.calls, e.n_calls], ["認售（股價跌才會賺）", e.puts, e.n_puts]]) {
      out.push(Object.assign(document.createElement("h3"), {
        textContent: `${nm}：符合條件的 ${n} 檔中，可行機率最高的 ${legs.length} 檔（放 ${horizon} 個交易日）`,
      }));
      out.push(legs.length ? table(legs) : para("沒有符合條件的權證。", "small"));
    }
    const side = LIGHT_SIDE[x?.light];
    const base = wt.directional.base_beat;
    const days = wt.directional.dash_days ?? 15;
    const inList = (wt.directional.top ?? []).find((c) => c.stock_id === id);
    const view = wt.directional.rule === "虛線"
      ? "權證的漲跌只照這檔平常的漲跌幅度推算，不猜會漲還是會跌（虛線檢驗過猜不出方向）"
        + (e.dash_up == null && e.dash_down == null ? ""
          : `；比較圖的上漲虛線第 ${days} 天 ${chg1(e.dash_up)}、下跌虛線 ${chg1(e.dash_down)}（只是例子）`)
        + (inList ? `；這檔在方向型名單上（${inList.side === "看多" ? "看好，買認購；也是操作建議的做多" : "不看好，買認售；也是操作建議的做空"}）` : "")
      : e.side == null
      ? "這檔不在方向模型裡：權證的漲跌只照這檔平常的漲跌幅度推算，不猜會漲還是會跌"
      : `方向模型現在${e.side === "看多" ? "看好" : "不看好"}這檔（一個月跑贏大盤的機會 ${pct(e.side === "看多" ? e.p_dir : 1 - e.p_dir)}`
        + `${base == null ? "" : `，平常 ${pct(base)}`}；模型猜方向的能力很弱），權證的漲跌是照這個推算的`;
    out.push(para(view + (side == null ? "" : side === 0 ? `；燈號是${lightOf(x)}（和平常差不多），方向型名單兩邊都不挑灰燈`
      : `；燈號是${lightOf(x)}（${side > 0 ? "上漲" : "下跌"}的機會比平常高），和燈號同方向的是${side > 0 ? "認購" : "認售"}`) + "。"
      + `模型預估這檔一年的漲跌幅度約 ${pct(e.pred_vol)}：權證價格裡的漲跌幅度比它大，代表偏貴；認售通常比認購貴，可行機率通常比較低。`));
    out.push(para(`可行機率 = 一直這樣買、放 ${horizon} 個交易日後賣掉，長期會賺錢的機率（不押方向，只看權證本身貴不貴，只供參考；權證貴不貴不影響名單，你要求的）。單次賺錢的機會和平均報酬是做一次的結果。`
      + "價格裡的漲跌幅度 = 照權證現在的賣價反推，市場算進去的一年漲跌幅度；買進價是一單位權證的賣價（元；一張是 1,000 單位），成交是報價當天的張數。"
      + `算法和「權證組合」分頁的方向型名單相同（這檔如果在那份名單上，名單上的權證就是這裡那一邊的第一名）：假設今天用賣價買、${horizon} 個交易日後用買價賣，`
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
  head.append(Object.assign(document.createElement("h2"), { textContent: `線圖比對與接下來 30 個交易日的模擬走勢（資料到 ${cc.as_of}）` }));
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
    // 校正後的機會只有幾個等級（很多檔一樣），一樣的照代號排；不用校正前的比例細分，因為驗證時那些差別不成立
    // 15 天、30 天上漲／下跌幅度：[天數, 上漲虛線還是下跌虛線]
    const span = { up15: [15, true], down15: [15, false], up30: [30, true], down30: [30, false] }[by];
    const own = (id) => (span ? ownChg(cc.stocks[id], span[1], span[0]) : null);
    hint.hidden = by === "code";
    hint.textContent = by === "code" ? ""
      : span ? `排在前面的：${dashName(span[1])}第 ${span[0]} 天${span[1] ? "漲" : "跌"}最多的股票。`
        + `${dashName(span[1])}是這檔自己過去最像、之後${span[1] ? "漲" : "跌"}的那一段；是過去真的發生過的例子，不是預測。`
        + "它照這檔現在平常的漲跌幅度放大或縮小（和圖上相同），所以可能比當時實際的漲跌大很多。"
        + (span[0] === 15 ? `這一段是照 30 天後的結果挑的，第 15 天有可能還比現在${span[1] ? "低" : "高"}。` : "")
        + sortCheckText(cc, span[0], span[1])
        + `接下來${span[1] ? "漲" : "跌"}的機會請看「依${span[1] ? "上漲" : "下跌"}機會」排序。`
      : `${by === "up" ? "上漲" : "下跌"}機會和其他分頁相同（接下來一個月，照過去走勢比對）；只分幾個等級，很多檔一樣，一樣的照股票代號排。`;
    const p = (id) => {
      if (span) {
        const v = own(id);
        return v == null ? null : span[1] ? v : -v;
      }
      const v = lights.get(id)?.prob?.up;
      return v == null ? null : by === "down" ? 1 - v : v;
    };
    // 沒有數字的排最後；一樣的照股票代號排
    const sorted = (list) => (by === "code" ? [...list]
      : [...list].sort((a, b) => (p(b) ?? -Infinity) - (p(a) ?? -Infinity) || a.localeCompare(b)));
    const opt = (id) => {
      const x = lights.get(id);
      const extra = by === "code" ? ""
        : span ? `　${span[0]} 天 ${chg1(own(id))}`
        : !x ? "" : `　${by === "up" ? `上漲 ${upCell(x)}` : `下跌 ${downCell(x)}`}`;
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
  const lv = r.light_validation ?? {};
  const cards = [];
  // 線圖比對與接下來 30 個交易日的模擬走勢（選一檔股票看）
  const chart = chartCard(cc, r, wt);
  if (chart) cards.push(...chart);
  // 今天各燈號股數與過去的表現
  const sum = document.createElement("div");
  sum.className = "card";
  sum.append(Object.assign(document.createElement("h2"), { textContent: `今天各燈號的股數（${r.as_of}）` }));
  sum.append(countsTable(r.counts), Object.assign(document.createElement("p"), { className: "muted small", textContent: countsNote(r) }));
  // 12-07 以前的燈號（趨勢）在 2021 年起的表現：留著當參考，燈號已經不看趨勢
  if (lv["多頭比空頭"]) {
    sum.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: `參考（12-07 以前的燈號是看趨勢）：2021 年起，上漲趨勢的股票之後一個月平均比下跌趨勢${moreLess(lv["多頭比空頭"]["平均差"])}`
        + `（可行機率 ${pct(lv["多頭比空頭"]["P(多頭較好)"])}）；2016–2020 年沒有明顯差距。趨勢是已經發生的事，2026-12-08 起燈號不看它。`,
    }));
  }
  cards.push(sum);
  // 一週內可能確認轉向的股票（使用者 2026-12-03 要求從一個月改成一週；docs/preregistration/turn_week.md）
  const near = nearTurn(r.stocks);
  cards.push(summaryCard(`一週內可能確認轉向的股票（機會 ${pct(TURN_P)} 以上：可能${dirCount(near.map((v) => v.x.position))}）`, [
    near.length
      ? simpleTable([["代號"], ["名稱"], ["接下來：可能的轉向"], ["接下來一週：轉折（確認轉向）", "num"], ["接下來一個月：轉折（確認轉向）", "num"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], ["接下來一個月：跑贏大盤", "num"], ["接下來：燈號（和平常比）"],
        ["現在：價格"], ["現在：要到多少才確認"], ["現在：還差", "num"]],
        near.map(({ x, gap }) => [[x.stock_id], [x.name], [comingDir(x.position)], [probCell(x.prob.turn5, x.prob.turn5_label), "num"],
          [probCell(x.prob.turn, x.prob.turn_label), "num"], [upCell(x), "num"], [downCell(x), "num"],
          [probCell(x.prob.beat), "num"],
          [lightEl(x)], [priceFmt(x.position.latest)], [nearTarget(x.position)], [pct(gap, 1), "num"]]))
      : Object.assign(document.createElement("p"), {
        className: "muted",
        textContent: `今天沒有股票一週內確認轉向的機會達到 ${pct(TURN_P)}（2021 年起平均每天約 2 檔，很多天是 0 檔）。每檔一週、一個月的機會在下面的表裡。`,
      }),
    Object.assign(document.createElement("p"), { className: "muted small", textContent: nearNote() }),
  ]));
  // 每檔股票：燈號與現在的位置
  const position = (x) => (x.position ? swingSentence({
    fromHigh: x.position.from_high, pivotDate: x.position.pivot_date, pivotPrice: x.position.pivot_price,
    extDate: x.position.ext_date, extPrice: x.position.ext_price, latest: x.position.latest, confirm: x.position.confirm,
    retDate: x.position.ret_date, retPrice: x.position.ret_price, retDays: x.position.ret_days,
  }, r.as_of) : "—");
  cards.push(summaryCard("每檔股票：上漲、下跌、轉折的機會與現在的位置", [
    simpleTable([["代號"], ["名稱"], ["接下來：燈號（和平常比）"], ["接下來一個月：轉折（確認轉向）"], ["接下來一週：轉折（確認轉向）", "num"], ["接下來一個月：上漲（比現在高）", "num"], ["接下來一個月：下跌（比現在低）", "num"], ["接下來一個月：跑贏大盤", "num"], ["現在：位置與確認價位"]],
      r.stocks.map((x) => [[x.stock_id], [x.name], [lightEl(x)], [turnCell(x)], [turn5Cell(x), "num"], [upCell(x), "num"], [downCell(x), "num"], [probCell(x.prob?.beat), "num"],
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
  // 短期反彈名單（5 天）
  const rb = r.rebound;
  if (rb?.validation) {
    const vv = rb.validation;
    const body = rb.list?.length
      ? simpleTable([["代號"], ["名稱"], ["5 天跌了正常幅度的幾倍", "num"], ["5 天內跑贏大盤的機會", "num"]],
        rb.list.map((x) => [[x.stock_id], [x.name], [Math.abs(x.z5).toFixed(1), "num"], [pct(x.p), "num"]]))
      : Object.assign(document.createElement("p"), { className: "muted", textContent: `今天（${rb.as_of}）沒有股票在 5 天內跌超過正常幅度的 2 倍。` });
    cards.push(summaryCard(`短期反彈名單（看 5 個交易日；${rb.adopted ? "勉強通過，紙上交易確認中" : "沒有通過"}）`, [body,
      Object.assign(document.createElement("p"), {
        className: "muted small",
        textContent: `條件：5 天內跌超過正常幅度的 2 倍。2021 年起：之後 5 天平均比大盤${moreLess(vv["平均超額"])}、跑贏大盤的比例 ${pct(vv["命中率"])}`
          + `（平常 ${pct(rb.base)}）、可行機率 ${pct(vv["可行機率"])}；扣掉股票期貨的交易成本 0.3% 後剩 ${signedPct(vv["扣成本 0.3%"])}。`
          + "模型挑的和「所有短期大跌的股票」差不多，效果主要來自「大跌後短期會反彈」本身。",
      })]));
  }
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
  if (badModels.length) text += `｜模型需要注意：${badModels.map((m) => m.name).join("、")}`;
  const bad = (h.consistency?.checks ?? []).filter((x) => x.status === "不一致");
  if (bad.length) text += `｜數字不一致：${bad.map((x) => x.name).join("、")}`;
  $("health-summary").textContent = text;
  box.classList.toggle("warn", h.warning);
  const rows = h.data.map((x) => [[x.name], [x.date ?? "—"], [x.behind == null ? "—" : x.behind === 0 ? "最新" : `落後 ${x.behind} 個交易日`, x.stale ? "neg" : ""]]);
  const detail = [simpleTable([["資料"], ["日期"], [`應該更新到 ${h.expected}`]], rows)];
  if (h.consistency?.checks?.length) detail.push(consistencyTable(h.consistency));
  if (h.models?.length) {
    detail.push(simpleTable([["模型（每月重訓）"], ["最近訓練"], ["最近驗證"]],
      h.models.map((m) => [[m.name], [m.trained ?? "—", m.warning && m.passed !== false ? "neg" : ""],
        [m.passed == null ? "—" : m.passed ? "通過" : "未通過（頁面改用原本的做法）", m.passed === false ? "neg" : ""]])));
  }
  if (d?.steps?.length) {
    detail.push(simpleTable([["步驟"], ["結果"], ["開始"], ["秒數", "num"]],
      d.steps.map((s) => [[s.name], [s.ok ? "成功" : "失敗", s.ok ? "" : "neg"], [s.started.slice(11)], [String(s.seconds), "num"]])));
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
// 對話只存在這個瀏覽器分頁（sessionStorage）：關掉就清掉；讀寫失敗時照常運作，只是不保留
const CHAT_KEY = "fincial.chat.v1";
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

// 一則回答：一句話、幾段事實（每個數字標明有沒有歷史驗證）、提醒、資料日期
function brainReplyEl(r) {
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
  return box;
}

const chatEl = (item) => (item.who === "me"
  ? Object.assign(document.createElement("p"), { className: "chat-me", textContent: item.text })
  : brainReplyEl(item.reply ?? {}));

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
    const item = { who: "brain", reply };
    chat.items.push(item);
    wait.replaceWith(chatEl(item));
    chatChips(reply.suggestions);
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
  askBrain(v);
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

// ---------------------------------------------------------------- 分頁

function selectTab(name) {
  for (const b of document.querySelectorAll(".tabs button")) {
    b.setAttribute("aria-selected", String(b.dataset.tab === name));
  }
  for (const s of document.querySelectorAll(".tab")) {
    s.hidden = s.id !== `tab-${name}`;
  }
  if (name === "eval") loadEvaluation().catch(showError);
  if (name === "advice") loadAdvice().catch(showError);
  if (name === "warrants") loadWarrants().catch(showError);
  if (name === "summary") loadSummary().catch(showError);
  if (name === "stocklights") loadStockLights().catch(showError);
  if (name === "chat") startChat();
}

window.addEventListener("DOMContentLoaded", () => {
  for (const b of document.querySelectorAll(".tabs button")) {
    b.addEventListener("click", () => selectTab(b.dataset.tab));
  }
  $("search").addEventListener("input", search);
  $("chat-send").addEventListener("click", sendChat);
  $("chat-clear").addEventListener("click", clearChat);
  $("chat-input").addEventListener("keydown", (e) => {
    // 中文輸入法選字時按 Enter 不送出
    if (e.key === "Enter" && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      sendChat();
    }
  });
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
  // 開頁畫完後，背景先抓線圖資料（操作建議、個股燈號分頁要用），切過去時就不用等
  loadSummary().catch(showError).finally(() => setTimeout(() => load("chart_compare").catch(() => {}), 300));
});

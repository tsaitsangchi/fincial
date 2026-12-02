"use strict";

// 診斷：把前端錯誤與頁面載入送到 Rust 端的紀錄（除錯版會印在主控台）
const uiLog = (message) => window.__TAURI__?.core.invoke("ui_log", { message: String(message) }).catch(() => {});
window.addEventListener("error", (e) => uiLog(`error: ${e.message} @ ${e.filename}:${e.lineno}`));
window.addEventListener("unhandledrejection", (e) => uiLog(`unhandled: ${e.reason}`));
uiLog(`load ${location.href}`);

// 桌面版（Tauri）直接呼叫 Rust；網頁版（fincial serve）改用 HTTP，同一套畫面
const invoke = window.__TAURI__
  ? (cmd, args) => window.__TAURI__.core.invoke(cmd, args)
  : async (cmd, args) => {
      const res = await fetch(`api/${cmd}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(args ?? {}),
      });
      const text = await res.text();
      if (!res.ok) throw text || `HTTP ${res.status}`;
      return JSON.parse(text);
    };
const $ = (id) => document.getElementById(id);
const pct = (x, digits = 0) => (x == null || Number.isNaN(x) ? "—" : `${(x * 100).toFixed(digits)}%`);
const signedPct = (x) => (x == null || Number.isNaN(x) ? "—" : `${x >= 0 ? "+" : ""}${(x * 100).toFixed(2)}%`);
const num = (x, digits = 3, sign = false) =>
  x == null || Number.isNaN(x) ? "—" : `${sign && x >= 0 ? "+" : ""}${x.toFixed(digits)}`;
const STATE_LABEL = { Normal: "正常", Elevated: "偏高", Extreme: "極端" };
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
  td.textContent = text;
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
  td.textContent = close.price.toLocaleString("zh-TW", { minimumFractionDigits: 2, maximumFractionDigits: 2 });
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
    cell(pct(s.pred_vol), "num"), cell(pct(s.p_extreme), "num"));
  return tr;
}

function fillStocks(tbody, list) {
  tbody.replaceChildren(...list.map(stockRow));
}

// ---------------------------------------------------------------- 今日風險

async function loadRisk() {
  const r = await invoke("risk");
  riskReport = r;
  $("meta").textContent = `大盤資料到 ${r.market_date}・個股資料到 ${r.panel_date}・模型 ${r.model_version}`;
  const m = r.market;
  const state = $("state");
  state.textContent = STATE_LABEL[m.state] ?? m.state;
  state.className = `badge ${m.state}`;
  $("m-vol").textContent = pct(m.pred_vol);
  $("m-past").textContent = `過去 20 日 ${pct(m.past_vol)}；平常約 15–20%`;
  $("m-up").textContent = pct(m.p_up);
  $("m-down").textContent = pct(m.p_down);
  $("m-exp").textContent = pct(m.exposure);

  const sorted = [...r.stocks].sort((a, b) => b.pred_vol - a.pred_vol);
  fillStocks($("high"), sorted.slice(0, 10));
  fillStocks($("low"), sorted.slice(-10).reverse());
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
    summaryItem("大盤", STATE_LABEL[r.market.state] ?? r.market.state, `預測 20 日波動 ${pct(r.market.pred_vol)}`),
    summaryItem("持股檔數", `${n} 檔`, r.holdings_given ? "" : "以整個選股範圍示範"),
    r.vol_method === "equicorr"
      ? summaryItem("股票間平均相關", pct(r.rho), `20 日 ${pct(r.rho_20)}、60 日 ${pct(r.rho_60)}，取較大者`)
      : summaryItem("組合波動算法", "實際相關", "有選股範圍以外的持股：用持股之間 60 日的實際相關（未經驗證）"),
    summaryItem("全額持有預估波動", pct(r.portfolio_vol),
      r.vol_method === "equicorr" ? `回測中實際約為預估的 ${r.vol_ratio_q25}–${r.vol_ratio_q75} 倍` : "只作參考"),
    summaryItem(`達到 ${pct(r.target_vol)} 的股票部位`, pct(r.exposure), "其餘為現金，每月調整一次即可"),
  );

  const warnings = [];
  if (r.spike_exposure != null) {
    warnings.push(note(
      `⚠ 這組持股最近 20 日的實際波動是 ${pct(r.realized_vol)}，明顯高於預估的 ${pct(r.portfolio_vol)}：` +
      `波動正在急升，預估可能偏低；保守做法是依實際波動，股票部位約 ${pct(r.spike_exposure)}。`));
  } else if (r.realized_vol != null) {
    warnings.push(note(`這組持股最近 20 日的實際波動是 ${pct(r.realized_vol)}，與預估相近。`, true));
  }
  if (r.breadth_warning) {
    const w = r.breadth_warning;
    warnings.push(note(
      `持股少於 30 檔：歷史上隨機持有約 ${w.sample_size} 檔一年，有 ${pct(w.p_lag_10pct)} 的機率落後 100 檔等權重超過 10%，` +
      `${pct(w.p_miss_top10)} 的機率完全錯過前 10% 的大漲股。報酬集中在少數股票，挑不出是哪些時，分散或以 ETF 為主較安全。`));
  }
  if (!r.caps_apply) {
    warnings.push(note("檔數太少，單檔上限（15%、高風險股減半）無法同時滿足；權重只依波動倒數分配。", true));
  }
  if (r.vol_method !== "equicorr") {
    warnings.push(note("含選股範圍以外的持股時，組合波動的估計方法未經驗證，只作參考。", true));
  }
  warnings.push(note("換股原則：權重變動小於 2 個百分點、或持股比例變動小於 10 個百分點時不必調整（成本是確定的）。", true));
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
      tag.textContent = "高風險：不建議放空";
      flag.append(tag);
    }
    const est = p.source === "realized" ? "（估計）" : "";
    tr.append(cell(p.stock_id), cell(p.name), closeCell(p.close, r.market_date), w, cell(pct(p.pred_vol) + est, "num"), cell(pct(p.p_extreme), "num"), flag);
    return tr;
  }));
  const hedgeCard = $("hedges-card");
  hedgeCard.hidden = r.hedges.length === 0;
  const sign = (x) => (x == null ? "—" : `${x >= 0 ? "+" : ""}${x.toFixed(2)}`);
  $("hedges").replaceChildren(...r.hedges.map((h) => {
    const tr = document.createElement("tr");
    tr.append(cell(h.stock_id), cell(h.name), cell(h.kind === "inverse" ? "反向" : "槓桿"), closeCell(h.close, r.market_date),
      cell(pct(h.vol_60), "num"), cell(sign(h.corr_to_stocks), "num"), cell(sign(h.beta_to_stocks), "num"));
    return tr;
  }));
  const estimated = r.positions.some((p) => p.source === "realized")
    ? "（估計）＝不在選股範圍、沒有模型預測：用最近 60 日的實際波動，未經驗證。" : "";
  const extra = !r.holdings_given && n > 15 ? `…（以整個選股範圍 ${n} 檔示範，只列權重最高的 15 檔）` : "";
  const missing = r.missing.length ? `沒有資料（請先加入自選清單並同步日 K）：${r.missing.join("、")}` : "";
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
      pairs.push(["大盤", `${m.days} 天；波動已實現 ${m.vol_realized_days} 天、10 日報酬已實現 ${m.tail_realized_days} 天`]);
      if (m.vol_rmse) pairs.push(["波動 log 誤差", `模型 ${num(m.vol_rmse[0])}、過去 20 日波動 ${num(m.vol_rmse[1])}（越小越好）`]);
      if (m.tail_bss) pairs.push(["極端行情 BSS", `大漲 ${num(m.tail_bss[0], 3, true)}；大跌 ${num(m.tail_bss[1], 3, true)}（> 0 優於歷史頻率）`]);
    }
    if (v.stock) {
      const s = v.stock;
      pairs.push(["個股", `${s.rows.toLocaleString()} 筆；已實現 ${s.realized_rows.toLocaleString()} 筆`]);
      if (s.rank_corr) pairs.push(["波動排名相關", `模型 ${num(s.rank_corr[0], 3, true)}、過去 60 日波動 ${num(s.rank_corr[1], 3, true)}`]);
      if (s.extreme_bss != null) pairs.push(["極端漲跌 BSS", num(s.extreme_bss, 3, true)]);
    }
    if (!pairs.some(([k]) => k !== "大盤" && k !== "個股")) pairs.push(["", "結果尚未實現（大盤 10 日、個股 20 日後才能評估）"]);
    div.append(dl(pairs));
    return div;
  }));
}

// ---------------------------------------------------------------- 操作建議

const money = (x) => (x == null ? "—" : `${Math.round(x).toLocaleString("zh-TW")}`);

function pickTable(title, picks, asOf) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = `${title}（${picks.length} 檔）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const withLots = picks.some((p) => p.lots != null);
  head.innerHTML = '<tr><th>代號</th><th>名稱</th><th class="num">收盤價</th><th class="num" title="收盤價 × 2,000 股">1 口名目</th>'
    + (withLots ? '<th class="num">口數</th><th class="num">名目金額</th>' : "") + "</tr>";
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
  if (!r) return "尚無紀錄";
  const done = `已完成 ${r["已完成期數"]} 期、持有中 ${r["持有中"]} 期`;
  if (!r["已完成期數"]) return `${done}（結果尚未實現）`;
  const feas = r["可行機率"] == null ? "累積不足 10 期" : `可行機率 ${pct(r["可行機率"])}`;
  return `${done}；累計 ${pct(r["累計淨報酬"], 2)}、每期平均 ${pct(r["每期平均"], 2)}；${feas}`;
}

function taifexText(x) {
  if (x == null || Math.abs(x) < 0.005) return null;
  return `${x > 0 ? "做多" : "放空"} ${Math.abs(x).toFixed(2)} 倍（股票部位名目金額的倍數）`;
}

// 同條件可行機率（沒有時用歷史可行機率）低於這個值的策略收進頁面最下方；紙上交易仍繼續記錄
const LOW_FEASIBILITY = 0.6;
const feasibilityOf = (s) => s.same_basis_feasibility ?? s.history_feasibility;
const isLow = (s) => s.retired || (feasibilityOf(s) != null && feasibilityOf(s) < LOW_FEASIBILITY);

function adviceOverview(list, title) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = title ?? `總覽（${list.length} 個策略）`;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = '<tr><th>策略</th><th class="num" title="2023 起、只用有股票期貨的股票、價差 1 跳動；各策略條件相同，可直接比較">同條件可行機率</th>'
    + '<th class="num">歷史可行機率</th><th class="num" title="進場日開盤到最新收盤；價格報酬，不含股利與成本">本期至今</th>'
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
      document.getElementById(`advice-${s.strategy}`)?.scrollIntoView({ behavior: "smooth" });
    });
    name.append(a);
    const p = s.paper;
    const paper = !p ? "—" : p["可行機率"] != null ? `可行 ${pct(p["可行機率"])}`
      : `${p["已完成期數"]} 期完成／${p["持有中"]} 期持有`;
    tr.append(name, cell(s.same_basis_feasibility == null ? "—" : pct(s.same_basis_feasibility), "num"),
      cell(s.history_feasibility == null ? "—" : pct(s.history_feasibility), "num"),
      cell(s.open_pnl ? signedPct(s.open_pnl.net) : "尚未進場", "num"), cell(paper),
      cell(s.active ? "持有中" : "等待訊號"), cell(s.exit_date.slice(5)));
    return tr;
  }));
  table.append(head, body);
  card.append(h, table);
  return card;
}

function probTable(title, label, list, upLabel, flipUp, withExcess, shortLabel) {
  const wrap = document.createElement("div");
  const h = document.createElement("h3");
  h.textContent = title;
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  const hasUp = upLabel && list.some((x) => x.p_up != null);
  const shorts = ["5", "10"].filter((h) => list.some((x) => x[`p${h}`] != null));
  head.innerHTML = `<tr><th>代號</th><th>名稱</th><th class="num">${label}</th>`
    + shorts.map((h) => `<th class="num">${h} 日${shortLabel ?? ""}</th>`).join("")
    + `${hasUp ? `<th class="num">${upLabel}</th>` : ""}`
    + `${withExcess ? "<th class=\"num\" title=\"2023 起同機率組一個月的平均超額報酬（相對大盤）\">預期超額</th>" : ""}</tr>`;
  const body = document.createElement("tbody");
  body.replaceChildren(...list.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.stock_id), cell(x.name), cell(pct(x.p), "num"));
    for (const h of shorts) tr.append(cell(pct(x[`p${h}`]), "num"));
    if (hasUp) tr.append(cell(x.p_up == null ? "—" : pct(flipUp ? 1 - x.p_up : x.p_up), "num"));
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
  const rows = l.kinds.map((k) => [
    [k.kind], [String(k.resolved), "num"], [String(k.pending), "num"],
    [k.mean_p == null ? "—" : pct(k.mean_p), "num"], [k.actual == null ? "—" : pct(k.actual), "num"],
    [k.brier == null ? "—" : k.brier_base == null ? k.brier.toFixed(3) : `${k.brier.toFixed(3)}（平常 ${k.brier_base.toFixed(3)}）`, "num"],
    [k.bins ? k.bins.map(([p, a]) => `${pct(p)}→${pct(a)}`).join("、") : "滿 50 筆後顯示"],
  ]);
  card.append(h, simpleTable([["預測"], ["已對帳", "num"], ["未到期", "num"], ["平均預測", "num"], ["實際發生", "num"],
    ["Brier（越低越準）", "num"], ["分 5 組：預測→實際"]], rows));
  card.append(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "每天收盤後記錄頁面上的機率，到期後以收盤價對答案。Brier 低於「平常」代表比直接用平常的比例準；分組的預測與實際越接近，機率越可信。",
  }));
  return card;
}

function directionCard(d) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  h.textContent = `今日方向機率（資料到 ${d.date}）`;
  const pairs = Object.entries(d.market).map(([days, m]) => {
    // 方向以 50% 為準：≥ 55% 偏多、≤ 45% 偏空、中間中性；另註明與歷史平均的差距
    const tilt = m.up >= 0.55 ? "偏多" : m.up <= 0.45 ? "偏空" : "中性";
    const gap = m.base == null ? "" : Math.round((m.up - m.base) * 100);
    const vs = m.base == null ? "" : gap === 0 ? "，與平常相同" : `，比平常${gap > 0 ? "高" : "低"} ${Math.abs(gap)} 個百分點`;
    const base = m.base == null ? "" : `（歷史平均 ${pct(m.base)}）`;
    return [`大盤 ${days} 日上漲`, `${pct(m.up)}${base}：${tilt}${vs}｜依此進出場的可行機率 ${pct(m.feasibility[0])}–${pct(m.feasibility[1])}`
      + (m.model ? `（${m.model}）` : "")];
  });
  if (d.big_up) {
    const b = d.big_up;
    const f = b.feasibility == null ? "" : `｜預測比歷史頻率準的可行機率 ${pct(b.feasibility)}`;
    pairs.push(["大盤 10 日大漲 > 3%", `${pct(b.p)}（歷史平均 ${pct(b.base)}）${f}`]);
  }
  if (d.big_down) {
    const b = d.big_down;
    const f = b.feasibility == null ? "" : `｜預測比歷史頻率準的可行機率 ${pct(b.feasibility)}`
      + (b.feasibility_alt == null ? "" : `（比固定 5% 準的只有 ${pct(b.feasibility_alt)}；高的預測偏高）`);
    const out = b.calib_max != null && b.p > b.calib_max
      ? `｜超出歷史驗證的範圍（過去最高一組平均預測 ${pct(b.calib_max)}，實際發生 ${pct(b.calib_max_actual)}），實際機率可能較低` : "";
    pairs.push(["大盤 10 日大跌 < −5%", `${pct(b.p)}（2012 起平均 ${pct(b.base)}）${f}${out}`]);
  }
  if (d.long.length) {
    const f = d.stock_feasibility;
    const fr = !f ? "—" : f[0] === f[1] ? pct(f[0]) : `${pct(f[0])}–${pct(f[1])}`;
    const who = d.stock_strategy ? `${d.stock_strategy} 選股，` : "";
    const how = d.stock_method === "model" ? "單檔機率每檔各自計算（2023 起驗證：比同名次命中率準，校準誤差 5 個百分點以內）" : "單檔機率為歷史同名次的命中率";
    pairs.push([`個股 ${d.stock_horizon ?? ""} 日`, `${who}到下次換股，相對大盤；整組多空的可行機率 ${fr}；${how}`]);
    if (d.stock_base_beat != null) {
      const auc = d.stock_up_auc == null ? "" : `（AUC ${d.stock_up_auc.toFixed(2)}，接近 0.5 表示幾乎沒有預測力）`;
      const nm = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數（含息）" : "跑贏大盤（等權重平均）";
      const sb = Object.entries(d.stock_short_base ?? {}).map(([h, b]) => `${h} 日 ${pct(b)}`).join("、");
      pairs.push(["平常的比例", `${nm}約 ${pct(d.stock_base_beat)}${sb ? `（短期：${sb}）` : ""}；上漲約 ${pct(d.stock_base_up)}。`
        + `上漲／下跌機率主要反映這個平常比例${auc}`]);
    }
    if (d.stock_up_calibration?.length) {
      pairs.push(["上漲機率的校準", "2023 起依預測分 5 組（預測 → 實際）："
        + d.stock_up_calibration.map(([p, a]) => `${pct(p)} → ${pct(a)}`).join("、")]);
    }
  }
  const note = document.createElement("p");
  note.className = "muted small";
  note.textContent = "模型算出的機率，不是投資建議。";
  card.append(h, dl(pairs));
  if (d.long.length) {
    const tables = document.createElement("div");
    tables.className = "grid2";
    const win = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數" : "跑贏大盤";
    const lose = win.replace("跑贏", "跑輸");
    tables.append(probTable("做多", `${win}機率`, d.long, "上漲機率", false, false, win.replace("跑贏加權指數", "跑贏")),
      probTable("做空", `${lose}機率`, d.short, "下跌機率", true, false, lose.replace("跑輸加權指數", "跑輸")));
    card.append(tables);
  }
  if (d.model_long?.length) {
    const h3 = document.createElement("h3");
    h3.textContent = `個股方向型名單（整個選股範圍 ${d.model_pool ?? ""} 檔中，模型機率最高／最低的 10 檔；到下次換股）`;
    const tables = document.createElement("div");
    tables.className = "grid2";
    const win2 = d.stock_relative_name?.includes("加權指數") ? "跑贏加權指數" : "跑贏大盤";
    tables.append(probTable("看多", `${win2}機率`, d.model_long, "上漲機率", false, true, "跑贏"),
      probTable("看空", `${win2.replace("跑贏", "跑輸")}機率`, d.model_short, "下跌機率", true, true, "跑輸"));
    card.append(h3, tables, Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "不限股票期貨名單，可用現股或權證操作。預期超額是 2023 起同機率組一個月的平均（最高組 +1.1%、最低組 −0.9%）；單檔的不確定性遠大於這個數字。",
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
    [i.name + (i.overdue ? `（到期未對帳 ${i.overdue} 筆）` : "")],
    [String(i.periods), "num"],
    [i.compare ?? "—"],
    [i.p_feasible == null ? "—" : pct(i.p_feasible), "num"],
    [reviewStatus(i), REVIEW_BAD.has(i.status) || i.overdue ? "neg" : i.status === "實際確認有效" ? "pos" : ""],
  ]);
  card.append(simpleTable([["項目"], ["期數", "num"], ["實際 vs 模型說的"], ["實際可行機率", "num"], ["狀態"]], rows));
  const ml = r.market_light ?? {};
  card.append(Object.assign(document.createElement("p"), {
    className: "small",
    textContent: ml.days
      ? `大盤燈號（${ml.first} 起）：今天${ml.light_today}、持有 ${ml.holding_today}；${ml.days} 天、切換 ${ml.switches} 次，`
        + `依燈號 ${signedPct(ml.follow)}、一直持有 0050 ${signedPct(ml.hold_0050)}。${ml.note}`
      : `大盤燈號：${ml.note ?? "尚無紀錄"}`,
  }));
  const prog = [
    ...(r.paper ?? []).map((p) => [[`紙上交易 ${p.name}${p.retired ? "（已淘汰）" : ""}`], [`${p.periods} 期（持有中 ${p.holding}）`, "num"],
      [p.mean == null ? "—" : signedPct(p.mean), "num"], [p.p_feasible == null ? "—" : pct(p.p_feasible), "num"],
      [p.note ?? (p.ready_by ? `約 ${p.ready_by} 滿 12 期` : "")]]),
    ...(r.warrants ?? []).map((w) => [[w.name], [`${w.settled} 筆（持有中 ${w.holding}、待進場 ${w.pending}）`, "num"],
      [w.mean == null ? "—" : `${signedPct(w.mean)}（預估 ${signedPct(w.pred_mean)}）`, "num"], [w.p_feasible == null ? "—" : pct(w.p_feasible), "num"],
      [w.ready_by ? `約 ${w.ready_by} 滿 6 個月` : ""]]),
  ];
  if (prog.length) {
    const box = document.createElement("details");
    box.append(Object.assign(document.createElement("summary"), { textContent: "紙上交易與權證的進度（沿用原本的規則）" }),
      simpleTable([["項目"], ["已完成", "num"], ["每期平均", "num"], ["可行機率", "num"], ["何時可判斷"]], prog));
    card.append(box);
  }
  card.append(Object.assign(document.createElement("p"), {
    className: "muted small",
    textContent: "持有期間重疊的預測算同一期；滿 5 期顯示實際可行機率，滿 10 期才判定。實際可行機率：大盤機率是「比平常比例準」的機率，"
      + "名單是「機率高的一半比低的一半表現好」的機率，燈號是「多頭比空頭好」的機率。判定標準在看到結果前寫好（docs/preregistration/live_review.md）；"
      + "低於預期時是否暫停使用由你決定。這是模型的判斷與機率，不是投資建議。",
  }));
  return card;
}

async function loadAdvice() {
  const [r, review] = await Promise.all([invoke("advice"), invoke("live_review").catch(() => ({}))]);
  $("advice-asof").textContent = r.as_of ? `資料到 ${r.as_of}` : "";
  if (!r.strategies.length) {
    $("advice-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有紙上交易名單：請先執行 fincial daily（需要 Python 環境）或 ml/paper_trade.py。",
    }));
    return;
  }
  const top = r.direction ? [directionCard(r.direction)] : [];
  if (r.ledger?.kinds?.length) top.push(ledgerCard(r.ledger));
  if (review?.items?.length) top.push(reviewCard(review));
  const main = r.strategies.filter((s) => !isLow(s));
  const low = r.strategies.filter(isLow);
  const card = (s) => strategyCard(s, r.as_of);
  const rest = [];
  if (low.length) {
    const box = document.createElement("details");
    box.className = "low-strategies";
    const sum = document.createElement("summary");
    sum.textContent = `收起的策略（${low.length} 個：同條件可行機率低於 ${pct(LOW_FEASIBILITY)}，或紙上交易已淘汰；照常記錄）`;
    const retired = low.filter((s) => s.retired);
    const note = Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: retired.length ? `已淘汰：${retired.map((s) => `${s.strategy}（${s.retired_reason ?? ""}）`).join("、")}`
        : "汰換規則：紙上交易滿 12 期且可行機率 < 30% 自動淘汰，回到 ≥ 50% 才恢復。目前沒有策略被淘汰。",
    });
    box.append(sum, note, adviceOverview(low, `收起的策略（${low.length} 個）`), ...low.map(card));
    rest.push(box);
  }
  $("advice-list").replaceChildren(...top, adviceOverview(main), ...main.map(card), ...rest);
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
  const pairs = [
    ["歷史可行機率", s.history_feasibility == null ? "—" : `${pct(s.history_feasibility)}（${s.history_note ?? ""}）`],
    ["紙上交易", paperText(s.paper)],
    ["本期至今", s.open_pnl
      ? `淨 ${signedPct(s.open_pnl.net)}（多 ${s.open_pnl.long == null ? "—" : signedPct(s.open_pnl.long)}、空 ${s.open_pnl.short == null ? "—" : signedPct(s.open_pnl.short)}；`
        + `${s.open_pnl.entry_date} 開盤進場到 ${s.open_pnl.as_of} 收盤，${s.open_pnl.days} 個交易日；價格報酬，不含股利與成本）`
      : "尚未進場（下一個交易日開盤進場）"],
    ["名單日期", `${s.signal_date} 收盤後產生，下一個交易日開盤進場`],
    ["預計換股", `${s.exit_date} 開盤（以平日估計，遇假日順延）`],
  ];
  const tx = taifexText(s.taifex);
  if (tx) pairs.push(["台指期對沖", tx]);
  if (s.capital != null) {
    pairs.push(["資金規模", `每邊名目 ${money(s.capital)} 元；依口數合計約 ${money(s.notional)} 元（多 ${s.long.length} 檔、空 ${s.short.length} 檔）`]);
  } else {
    pairs.push(["每檔各 1 口", `名目金額合計約 ${money(s.notional)} 元`]);
  }
  const tables = document.createElement("div");
  tables.className = "grid2";
  tables.append(pickTable("做多", s.long, asOf));
  if (s.short.length) tables.append(pickTable("做空", s.short, asOf));
  const more = document.createElement("details");
  const sum = document.createElement("summary");
  sum.textContent = "規則";
  const desc = document.createElement("p");
  desc.className = "muted small";
  desc.textContent = s.description;
  more.append(sum, desc);
  card.append(h, dl(pairs), tables, more);
  return card;
}

// ---------------------------------------------------------------- 權證組合

function warrantLegs(legs) {
  const table = document.createElement("table");
  table.className = "stocks";
  const head = document.createElement("thead");
  head.innerHTML = "<tr><th>代號</th><th>名稱</th><th>類型</th><th class=\"num\">履約價</th><th class=\"num\">行使比例</th>"
    + "<th>最後交易日</th><th class=\"num\">買價</th><th class=\"num\">賣價</th><th class=\"num\" title=\"依賣價反推\">隱含波動</th>"
    + "<th class=\"num\">價內外</th><th class=\"num\">當天成交（張）</th><th class=\"num\">委買／委賣（張）</th>"
    + "<th class=\"num\" title=\"歷史上預測波動相近的股票，到這檔權證到期為止的實際波動\">到期預測波動</th></tr>";
  const body = document.createElement("tbody");
  body.replaceChildren(...legs.map((x) => {
    const tr = document.createElement("tr");
    tr.append(cell(x.code), cell(x.name), cell(x.type), cell(x.strike.toLocaleString("zh-TW"), "num"), cell(String(x.ratio), "num"),
      cell(x.last_day), cell(x.bid.toFixed(2), "num"), cell(x.ask.toFixed(2), "num"), cell(pct(x.iv_ask), "num"),
      cell(`${x.moneyness >= 0 ? "價內" : "價外"} ${pct(Math.abs(x.moneyness), 1)}`, "num"),
      cell(x.volume == null ? "—" : Math.round(x.volume).toLocaleString("zh-TW"), "num"),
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
    ["開始日期", `${p.first_signal}（每天記錄前 10 名，下一個交易日收盤以賣價進場，持有 ${horizon} 個交易日後以收盤買價賣出）`],
    ["目前", `待進場 ${p.pending} 組、持有中 ${p.holding} 組、已結算 ${p.settled} 組（${p.signal_days} 個名單日）${p.failed ? `、無法進場 ${p.failed} 組` : ""}`],
  ];
  if (p.settled) {
    pairs.push(
      ["平均報酬", `實際 ${signedPct(p.mean)}；模型預估 ${signedPct(p.pred_mean)}`],
      ["獲利比例", `實際 ${pct(p.win)}；模型預估 ${pct(p.pred_p_win)}`],
      ["可行機率", p.feasibility == null ? `累積不足 6 個月（目前 ${p.months} 個月）；模型預估 ${pct(p.pred_feasibility)}` : `${pct(p.feasibility)}（模型預估 ${pct(p.pred_feasibility)}）`],
    );
  } else {
    pairs.push(["結果", `第一批要 ${horizon} 個交易日後才會結算`]);
  }
  card.append(h, dl(pairs));
  if (p.recent?.length) {
    card.append(simpleTable([["名單日"], ["名次", "num"], ["標的"], ["認購"], ["認售"], ["實際", "num"], ["模型預估", "num"]],
      p.recent.map((x) => [[x.signal_date], [String(x.rank), "num"], [x.stock_id], [x.call_code], [x.put_code],
        [signedPct(x.net), "num"], [signedPct(x.pred_mean), "num"]])));
  }
  return card;
}

// 方向型權證：依個股方向模型看多買認購、看空買認售（每檔標的一檔權證）
function directionalCard(d, paper, horizon) {
  const card = document.createElement("div");
  card.className = "card";
  const h = document.createElement("h2");
  h.textContent = `方向型權證（看多、看空各前 5 名；持有 ${horizon} 個交易日）`;
  const rows = d.top.map((c, k) => [
    [String(k + 1), "num"], [`${c.stock_id} ${c.stock_name}`], [c.side],
    [pct(c.p_dir), "num"], [c.excess == null ? "—" : signedPct(c.excess), "num"],
    [`${c.leg.code} ${c.leg.name}`], [c.leg.ask.toFixed(2), "num"], [pct(c.leg.iv_ask), "num"], [pct(c.pred_vol), "num"],
    [Math.round(c.leg.volume).toLocaleString("zh-TW"), "num"],
    [c.leg.bid_size == null ? "—" : `${Math.round(c.leg.bid_size)}／${Math.round(c.leg.ask_size)}`, "num"],
    [pct(c.feasibility), "num"], [pct(c.p_win), "num"], [signedPct(c.mean), "num"],
    [c.expiry ? String(c.expiry.days) : "—", "num"], [c.expiry ? pct(c.expiry.vol) : "—", "num"],
    [c.expiry ? `${pct(c.expiry.feasibility)}／${signedPct(c.expiry.mean)}／${signedPct(c.expiry.median)}／${pct(c.expiry.p_win)}` : "—", "num"],
  ]);
  card.append(h, simpleTable([["#", "num"], ["標的"], ["方向"], ["方向機率", "num"], ["預期超額", "num"], ["權證"], ["賣價", "num"],
    ["隱含波動", "num"], ["預測波動", "num"], ["當天成交（張）", "num"], ["委買／委賣（張）", "num"], ["可行機率", "num"], ["獲利機率", "num"], ["平均報酬", "num"],
    ["到期剩幾個交易日", "num"], ["到期預測波動", "num"], ["持有到到期：可行／平均／中位數／獲利", "num"]], rows));
  const lines = ["前面三欄（可行、獲利、平均）是持有 20 個交易日後賣出；最後一欄是持有到到期：不必假設發行商隱含波動率不變，"
    + "但多數時候會虧（獲利機率常只有 2–3 成），平均報酬靠少數大漲撐起，數字波動很大。", d.bullish == null ? "" : `今天有權證的 ${d.stocks} 檔標的中，模型看多 ${d.bullish} 檔、看空 ${d.bearish} 檔（不押大盤方向）。`
    + "認售權證的隱含波動率普遍比認購高，所以看空那邊的可行機率通常較低。", d.note ?? "", "方向機率 = 跑贏（看多）或跑輸（看空）大盤的機率，平常約 46%／54%；方向預測力弱，這些機率是模型推算，紙上交易會驗證。"];
  if (paper?.first_signal) {
    lines.push(paper.settled
      ? `紙上交易（${paper.first_signal} 起）：已結算 ${paper.settled} 筆，實際平均 ${signedPct(paper.mean)}（模型 ${signedPct(paper.pred_mean)}）、`
        + `賺錢比例 ${pct(paper.win)}（模型 ${pct(paper.pred_p_win)}）、方向猜對 ${pct(paper.dir_ok)}`
      : `紙上交易（${paper.first_signal} 起）：待進場 ${paper.pending}、持有中 ${paper.holding}，第一批 ${horizon} 個交易日後結算。`);
  }
  for (const t of lines) card.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: t }));
  return card;
}

async function loadWarrants() {
  const r = await invoke("warrants");
  $("warrants-asof").textContent = r.as_of
    ? `報價日期 ${r.as_of}；${r.stocks} 檔標的、配對 ${r.pairs.toLocaleString("zh-TW")} 個（候選權證 ${r.candidates.toLocaleString("zh-TW")} 檔）；持有 ${r.horizon} 個交易日`
    : "";
  if (!r.top || !r.top.length) {
    $("warrants-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有權證資料：請先執行 fincial daily 或 ml/warrants.py（需要網路）。",
    }));
    return;
  }
  const cards = [];
  if (r.top[0].feasibility < 0.8) {
    cards.push(Object.assign(document.createElement("p"), {
      className: "card muted",
      textContent: `目前沒有可行機率 ≥ 80% 的組合（最高 ${pct(r.top[0].feasibility)}）：認售權證的隱含波動率普遍比模型預測的波動高，買進跨式平均是虧的。`,
    }));
  }
  if (r.directional?.top?.length) cards.push(directionalCard(r.directional, r.directional_paper, r.horizon));
  cards.push(warrantPaperCard(r.paper, r.horizon));
  if (r.groups?.length) {
    const card = document.createElement("div");
    card.className = "card";
    const h = document.createElement("h2");
    h.textContent = "依預測波動分組（高風險是否比較適合跨式）";
    card.append(h, simpleTable(
      [["分組"], ["標的數", "num"], ["平均預測波動", "num"], ["隱含波動 − 預測波動（中位數）", "num"], ["隱含波動 − 到期預測波動", "num"], ["最佳配對可行機率（平均）", "num"],
        ["可行機率 ≥ 80% 的比例", "num"], ["平均報酬", "num"]],
      r.groups.map((g) => [[g.group], [String(g.stocks), "num"], [pct(g.pred_vol), "num"], [signedPct(g.iv_gap).replace(/\.\d+%/, "%"), "num"],
        [g.iv_gap_expiry == null ? "—" : signedPct(g.iv_gap_expiry).replace(/\.\d+%/, "%"), "num"],
        [pct(g.feasibility), "num"], [pct(g.share_80), "num"], [signedPct(g.mean), "num"]]),
    ));
    card.append(Object.assign(document.createElement("p"), {
      className: "muted small",
      textContent: "跨式賺錢的條件是「實際波動 > 買進時的隱含波動」。高風險個股波動大，但發行商的隱含波動率也高；差距越小（甚至為負）才越有利。",
    }));
    cards.push(card);
  }
  cards.push(...r.top.map((c, k) => {
    const card = document.createElement("div");
    card.className = "card advice";
    const h = document.createElement("h2");
    h.textContent = `${k + 1}. ${c.stock_id} ${c.stock_name}｜認購＋認售（張數比 ${c.lot_ratio[0]}:${c.lot_ratio[1]}）`;
    const pairs = [
      ["可行機率", pct(c.feasibility)],
      ["獲利機率（單次）", pct(c.p_win)],
      [`平均報酬（${r.horizon} 個交易日）`, signedPct(c.mean)],
      ["標的", `收盤 ${c.spot.toLocaleString("zh-TW")}；風險模型預測波動 ${pct(c.pred_vol)}（${c.tier}）；比較了 ${c.pairs} 個配對`],
      ["張數比", `認購 : 認售 = ${c.lot_ratio[0]} : ${c.lot_ratio[1]}（Delta 中性：股價小幅漲跌時兩邊盈虧互抵，不押方向）`],
      ["淨 Delta", c.net_delta_shares == null ? "—"
        : `依建議張數約 ${c.net_delta_shares >= 0 ? "+" : ""}${c.net_delta_shares.toFixed(1)} 股（單邊約 ${c.side_delta_shares.toFixed(1)} 股）`],
      ["最少張數", c.lots
        ? `認購 ${c.lots[0]} 張＋認售 ${c.lots[1]} 張，約 ${money(c.cost)} 元（符合張數比；機率不計手續費）`
        : "—"],
    ];
    card.append(h, dl(pairs), warrantLegs(c.legs));
    return card;
  }));
  if (r.all?.length > r.top.length) {
    const box = document.createElement("details");
    box.className = "card";
    const sum = document.createElement("summary");
    sum.textContent = `全部 ${r.all.length} 檔標的的最佳配對`;
    box.append(sum, simpleTable(
      [["名次", "num"], ["標的"], ["分組"], ["預測波動", "num"], ["可行機率", "num"], ["平均報酬", "num"], ["認購"], ["認售"]],
      r.all.map((c, k) => [[String(k + 1), "num"], [`${c.stock_id} ${c.stock_name}`], [c.tier], [pct(c.pred_vol), "num"],
        [pct(c.feasibility), "num"], [signedPct(c.mean), "num"],
        [`${c.legs[0].code}（${c.legs[0].ask}，隱波 ${pct(c.legs[0].iv_ask)}）`], [`${c.legs[1].code}（${c.legs[1].ask}，隱波 ${pct(c.legs[1].iv_ask)}）`]]),
    ));
    cards.push(box);
  }
  cards.push(Object.assign(document.createElement("p"), { className: "muted small", textContent: r.note ?? "" }));
  $("warrants-list").replaceChildren(...cards);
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

// 大盤燈號：用白話說明今天的判斷，並標出哪些數字有歷史驗證（ml/turning_points.py）
const LIGHT_MEANING = {
  綠燈: "偏多：目前算上漲趨勢",
  黃燈: "偏多，但要小心大跌：目前算上漲趨勢，不過一個月內大跌的機會比平常高很多",
  紅燈: "偏空：目前算下跌趨勢",
  藍燈: "偏空，但可能大漲：目前算下跌趨勢，不過一個月內大漲的機會比平常高很多",
};
const RULE_PLAIN = {
  R1: "站上 200 日平均價格就算多",
  R2: "站上 120 日平均價格就算多",
  R3: "從最低點反彈超過 10% 就算轉多，從最高點拉回超過 10% 就算轉空",
  R4: "看價格和成交量的變化",
  R4v: "看價格和成交量的變化，並扣掉正常的波動",
  R5: "電腦學過去的價量型態",
  R6: "價量、漲多跌多、波動三方面綜合判斷",
};
const mmdd = (d) => `${+d.slice(5, 7)}/${+d.slice(8, 10)}`;

function turningCard(t) {
  const card = document.createElement("div");
  card.className = "card advice";
  const h = document.createElement("h2");
  const cls = { 綠燈: "Normal", 黃燈: "Elevated", 紅燈: "Extreme" }[t.light] ?? "";
  h.append(document.createTextNode(`大盤燈號（${t.as_of}） `),
    Object.assign(document.createElement("span"), { className: `badge ${cls}`, textContent: t.light }));
  const chance = (k) => `${pct(t.today[k])}（平常 ${pct(t.bases[k])}）`;
  const high = (k) => t.today[k] >= 2 * t.bases[k];
  const DN = "轉空預警（20 日內跌 ≥ 8%）", UP = "轉多預警（20 日內漲 ≥ 8%）";
  const verified = (k) => Boolean(t.warnings?.[k]?.["通過"]);
  const ruleName = (k) => k.replace(/^R\d+v?\s*/, "");
  const ruleCode = (k) => k.split(" ")[0];

  // 一句話
  const bothHigh = high("轉空預警") && high("轉多預警") && verified(DN) && verified(UP);
  const summary = `${LIGHT_MEANING[t.light] ?? t.light}。`
    + (bothHigh ? "漲或跌的方向沒有把握；比較有把握的是：接下來一個月大漲、大跌都比平常容易發生。" : "");
  // 接下來一個月
  const month = `從今天起跌超過 8% 的機會 ${chance("轉空預警")}；漲超過 8% 的機會 ${chance("轉多預警")}。`
    + (verified(DN) && verified(UP) ? "這兩個機率有歷史驗證。" : "這兩個機率沒有通過歷史驗證，僅供參考。");
  // 正常的漲跌幅度
  const rm = t.reasonable_move ?? {};
  const level = t.swing?.["最新"];
  const normal = `一天上下約 ${money(rm["1 日"])} 點；一個月上下約 ${money(rm["20 日"])} 點`
    + (level ? `（約 ${pct(rm["20 日"] / level)}）` : "") + "。在這個範圍內的漲跌都算正常，不代表轉向。";
  // 現在的位置
  const sw = t.swing ?? {};
  const prev = sw["上一個 20% 轉折"], ext = sw["之後極值"];
  let where = "—";
  if (prev && ext) {
    const fromHigh = prev["型別"] === "高點";
    const confirm = sw["確認反轉的價位（20%）"];
    where = `${mmdd(prev["日期"])} ${fromHigh ? "最高" : "最低"} ${money(prev["指數"])} → ${mmdd(ext["日期"])} ${fromHigh ? "最低" : "最高"} ${money(ext["指數"])}`
      + `（${fromHigh ? "跌" : "漲"}了 ${pct(Math.abs(ext["指數"] / prev["指數"] - 1))}）；現在 ${money(sw["最新"])}，`
      + `${fromHigh ? "從最低點反彈了" : "從最高點拉回了"} ${pct(Math.abs(sw["最新"] / ext["指數"] - 1))}。`
      + `要${fromHigh ? "漲" : "跌"}到 ${money(confirm)}（還差 ${pct(Math.abs(confirm / sw["最新"] - 1))}）才算確認${fromHigh ? "轉成上漲" : "轉成下跌"}的大波段。`;
  }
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
  const rules = `看漲 ${ups.length} 種${ups.length ? `（${ups.join("、")}）` : ""}、看跌 ${downs.length} 種${downs.length ? `（${downs.join("、")}）` : ""}。`
    + `燈號用的是「${ruleName(t.rule)}」：${RULE_PLAIN[ruleCode(t.rule)] ?? ""}。`;
  const flags = Object.entries(t.flags ?? {}).filter(([, v]) => v).map(([k]) => k);
  // 照燈號操作的過去成績（燈號採用的方法；數字直接取自檢驗結果）
  const key = "2012–2022（主要檢驗）";
  const ev = t.evaluation ?? {};
  const bh = ev["一直持有 0050"]?.[key];
  const mine = ev[t.bias_module ? `${t.rule}＋乖離模組` : t.rule]?.[key];
  const past = mine && bh
    ? `過去（2012–2022）照這個燈號：空時買 00632R 每年平均 ${signedPct(mine["0050／00632R"]["年化"])}、最大虧損 ${pct(mine["0050／00632R"]["最大回撤"])}；`
      + `空時改成空手（不放空）每年 ${signedPct(mine["空方空手"]["年化"])}、最大虧損 ${pct(mine["空方空手"]["最大回撤"])}；`
      + `一直抱著 0050 每年 ${signedPct(bh["年化"])}、最大虧損 ${pct(bh["最大回撤"])}。`
    : "";
  const pairs = [
    ["一句話", summary],
    ["接下來一個月", month],
    ["正常的漲跌幅度", normal],
    ["現在的位置", where],
    ["漲太多或跌太多了嗎", stretched],
    ...(flags.length ? [["今天的價量型態", flags.join("、")]] : []),
    ["短線（10 天內）", shortTerm],
    ["在這一波的位置", `接近高點的機會 ${chance("會議高檔")}；接近低點的機會 ${chance("會議低檔")}（僅供參考：用來抓轉折時機，過去沒有及格）。`],
    ["7 種判斷方法", rules],
    ["照燈號操作（你的設計）", `偏多買 0050、偏空改買 00632R → 現在對應 ${t.holding}。${past}`
      + (t.show_history ? "" : "這套切換沒有通過你的及格標準。")],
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
  const [a, w, tp, stl, rv] = await Promise.all([invoke("advice"), invoke("warrants").catch(() => ({})), invoke("turning").catch(() => ({})),
    invoke("stock_turning").catch(() => ({})), invoke("live_review").catch(() => ({}))]);
  $("summary-asof").textContent = a.as_of ? `資料到 ${a.as_of}${w.as_of ? `；權證報價 ${w.as_of}` : ""}` : "";
  const cards = [];
  if (tp?.light) cards.push(turningCard(tp));
  if (stl?.counts) {
    const c = stl.counts;
    const bull = (c["綠燈"] ?? 0) + (c["黃燈"] ?? 0);
    const total = Object.values(c).reduce((s, x) => s + x, 0);
    cards.push(summaryCard(`個股燈號分布（${stl.as_of}，${total} 檔）`, [
      simpleTable([["綠燈"], ["黃燈"], ["紅燈"], ["藍燈"], ["多頭比例", "num"]],
        [[[String(c["綠燈"] ?? 0)], [String(c["黃燈"] ?? 0)], [String(c["紅燈"] ?? 0)], [String(c["藍燈"] ?? 0)], [pct(bull / total), "num"]]]),
      Object.assign(document.createElement("p"), { className: "muted small", textContent: "每檔的燈號與檢驗在「個股燈號」分頁；個股的多空狀態有資料支持，黃燈、藍燈的轉折提醒沒有。" }),
    ]));
  }
  const d = a.direction;
  if (d) {
    const rows = Object.entries(d.market).map(([days, m]) => [[`大盤 ${days} 日上漲`], [pct(m.up), "num"], [pct(m.base), "num"],
      [`${pct(m.feasibility[0])}–${pct(m.feasibility[1])}`, "num"]]);
    if (d.big_up) rows.push([["大盤 10 日大漲 > 3%"], [pct(d.big_up.p), "num"], [pct(d.big_up.base), "num"], [pct(d.big_up.feasibility), "num"]]);
    if (d.big_down) {
      const out = d.big_down.calib_max != null && d.big_down.p > d.big_down.calib_max ? "（超出驗證範圍）" : "";
      rows.push([["大盤 10 日大跌 < −5%"], [`${pct(d.big_down.p)}${out}`, "num"], [pct(d.big_down.base), "num"],
        [`${pct(d.big_down.feasibility_alt)}–${pct(d.big_down.feasibility)}`, "num"]]);
    }
    cards.push(summaryCard("大盤", [simpleTable([["預測"], ["機率", "num"], ["平常", "num"], ["可行機率", "num"]], rows)]));
    if (d.model_long?.length) {
      const tx = d.stock_relative_name?.includes("加權指數");
      const list = (xs, flip) => simpleTable([["代號"], ["名稱"], [flip ? (tx ? "跑輸加權指數" : "跑輸大盤") : (tx ? "跑贏加權指數" : "跑贏大盤"), "num"],
        [flip ? "下跌" : "上漲", "num"]],
        xs.slice(0, 5).map((x) => [[x.stock_id], [x.name], [pct(x.p), "num"], [x.p_up == null ? "—" : pct(flip ? 1 - x.p_up : x.p_up), "num"]]));
      const grid = document.createElement("div");
      grid.className = "grid2";
      const col = (t, el) => { const box = document.createElement("div"); box.append(Object.assign(document.createElement("h3"), { textContent: t }), el); return box; };
      grid.append(col("看多前 5", list(d.model_long, false)), col("看空前 5", list(d.model_short, true)));
      cards.push(summaryCard(`個股方向（到下次換股；平常${tx ? "跑贏加權指數" : "跑贏大盤"}約 ${pct(d.stock_base_beat)}）`, [grid]));
    }
  }
  const strat = (a.strategies ?? []).filter((s) => !isLow(s)).slice(0, 3);
  if (strat.length) {
    cards.push(summaryCard("可行機率最高的策略", [simpleTable([["策略"], ["同條件可行機率", "num"], ["本期至今", "num"], ["換股日"], ["多／空檔數", "num"]],
      strat.map((s) => [[s.strategy], [pct(feasibilityOf(s)), "num"], [s.open_pnl ? signedPct(s.open_pnl.net) : "尚未進場", "num"], [s.exit_date],
        [`${s.long.length}／${s.short.length}`, "num"]]))]));
  }
  const dir = w.directional?.top ?? [];
  if (dir.length || w.top?.length) {
    const rows = [
      ...dir.filter((c) => c.side === "看多").slice(0, 3).map((c) => [["方向型・看多"], [`${c.stock_id} ${c.stock_name}`], [`${c.leg.code} ${c.leg.name}`],
        [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]),
      ...dir.filter((c) => c.side === "看空").slice(0, 3).map((c) => [["方向型・看空"], [`${c.stock_id} ${c.stock_name}`], [`${c.leg.code} ${c.leg.name}`],
        [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]),
      ...(w.top ?? []).slice(0, 3).map((c) => [["跨式"], [`${c.stock_id} ${c.stock_name}`], [c.legs.map((x) => x.code).join("＋")],
        [pct(c.feasibility), "num"], [signedPct(c.mean), "num"]]),
    ];
    cards.push(summaryCard(`權證（持有 ${w.horizon ?? 20} 個交易日）`, [simpleTable([["類型"], ["標的"], ["權證"], ["可行機率", "num"], ["平均報酬", "num"]], rows)]));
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
        + "。詳細在「操作建議」分頁。",
    })]));
  }
  $("summary-list").replaceChildren(...cards);
}

// ---------------------------------------------------------------- 個股拐點燈號

async function loadStockLights() {
  const r = await invoke("stock_turning");
  if (!r?.stocks?.length) {
    $("stocklights-list").replaceChildren(Object.assign(document.createElement("p"), {
      className: "muted", textContent: "還沒有個股燈號：請先執行 fincial daily 或 ml/stock_turning.py。",
    }));
    return;
  }
  $("stocklights-asof").textContent = `資料到 ${r.as_of}；選股範圍 ${r.universe} 檔`;
  const lv = r.light_validation ?? {};
  const cls = { 綠燈: "Normal", 黃燈: "Elevated", 紅燈: "Extreme", 藍燈: "" };
  const cards = [];
  // 今天各燈號股數與檢驗
  const sum = document.createElement("div");
  sum.className = "card";
  sum.append(Object.assign(document.createElement("h2"), { textContent: "今天各燈號的股數與歷史檢驗（2021 起，之後 20 日相對加權指數）" }));
  const each = lv["各燈號"] ?? {};
  sum.append(simpleTable([["燈號"], ["今天股數", "num"], ["歷史每月平均股數", "num"], ["之後 20 日平均超額", "num"]],
    ["綠燈", "黃燈", "紅燈", "藍燈"].map((k) => [[k], [String(r.counts?.[k] ?? 0), "num"],
      [each[k] ? each[k]["股數（每月平均）"].toFixed(0) : "—", "num"], [each[k] ? signedPct(each[k]["平均 20 日超額（月平均）"]) : "—", "num"]])));
  const lines = [];
  if (lv["多頭比空頭"]) lines.push(`多空狀態有效：多頭（綠＋黃）比空頭（紅＋藍）之後 20 日平均多 ${signedPct(lv["多頭比空頭"]["平均差"])}，可行機率 ${pct(lv["多頭比空頭"]["P(多頭較好)"])}。`);
  if (lv["黃燈比綠燈"]) lines.push(`黃燈的「轉空提醒」${lv["黃燈轉空提醒成立"] ? "成立" : "不成立"}：黃燈比綠燈 ${signedPct(lv["黃燈比綠燈"]["平均差"])}`
    + `（黃燈較差的機率 ${pct(lv["黃燈比綠燈"]["P(黃燈較差)"])}）${lv["黃燈轉空提醒成立"] ? "" : "——接近高檔的強勢股之後通常還是比較強。"}`);
  if (lv["藍燈比紅燈"]) lines.push(`藍燈的「轉多提醒」${lv["藍燈轉多提醒成立"] ? "成立" : "不成立"}：藍燈比紅燈 ${signedPct(lv["藍燈比紅燈"]["平均差"])}`
    + `（藍燈較好的機率 ${pct(lv["藍燈比紅燈"]["P(藍燈較好)"])}）${lv["藍燈轉多提醒成立"] ? "" : "——接近低檔的弱勢股之後通常還是比較弱。"}`);
  for (const t of lines) sum.append(Object.assign(document.createElement("p"), { className: "muted small", textContent: t }));
  cards.push(sum);
  // 名單
  const v = r.validation ?? {};
  const listTable = (title, xs, key) => {
    const vv = v[key] ?? {};
    const box = document.createElement("div");
    box.append(Object.assign(document.createElement("h3"), {
      textContent: `${title}（${vv["成立"] ? "成立" : "未成立"}；2021 起 20 日超額月平均 ${vv["平均 20 日超額（月平均）"] == null ? "—" : signedPct(vv["平均 20 日超額（月平均）"])}）`,
    }));
    box.append(simpleTable([["代號"], ["名稱"], ["機率", "num"]], xs.map((x) => [[x.stock_id], [x.name], [pct(x.p), "num"]])));
    return box;
  };
  const grid = document.createElement("div");
  grid.className = "grid2";
  grid.append(listTable("低檔區名單（轉多候選）", r.low ?? [], "低檔區名單"), listTable("高檔區名單（轉空候選）", r.high ?? [], "高檔區名單"));
  cards.push(summaryCard("型態模型的名單", [grid]));
  // 短期反彈名單（5 日）
  const rb = r.rebound;
  if (rb?.validation) {
    const vv = rb.validation;
    const body = rb.list?.length
      ? simpleTable([["代號"], ["名稱"], ["5 日跌幅（合理波動）", "num"], ["反彈機率", "num"]],
        rb.list.map((x) => [[x.stock_id], [x.name], [x.z5.toFixed(1), "num"], [pct(x.p), "num"]]))
      : Object.assign(document.createElement("p"), { className: "muted", textContent: `今天（${rb.as_of}）沒有 5 日跌幅 ≥ 2 個合理波動的股票。` });
    cards.push(summaryCard(`短期反彈名單（5 日；${rb.adopted ? "勉強通過，紙上交易確認中" : "未通過"}）`, [body,
      Object.assign(document.createElement("p"), {
        className: "muted small",
        textContent: `條件：5 日跌幅 ≥ 2 個 5 日合理波動。2021 起每 5 個交易日的名單：5 日平均超額 ${signedPct(vv["平均超額"])}、命中率 ${pct(vv["命中率"])}、`
          + `可行機率 ${pct(vv["可行機率"])}、扣股票期貨成本 0.3% 後 ${signedPct(vv["扣成本 0.3%"])}；平常股票 5 日跑贏加權指數的比例約 ${pct(rb.base)}。`
          + "模型挑的和全部短期大跌股差不多，效果主要來自「大跌後短期反彈」本身。",
      })]));
  }
  // 每檔股票
  const rows = r.stocks.map((x) => {
    const since = x.since ? `${x.since.type} ${x.since.date}（${signedPct(x.since.change)}）` : "—";
    return [[x.stock_id], [x.name], [x.light, cls[x.light] ? "" : ""], [x.state > 0 ? "多頭" : "空頭"], [since], [pct(x.p_low), "num"], [pct(x.p_high), "num"],
      [x.flags?.length ? x.flags.join("、") : "—"], [`${x.z20 >= 0 ? "+" : ""}${x.z20.toFixed(1)}`, "num"], [pct(x.threshold), "num"]];
  });
  cards.push(summaryCard("每檔股票", [simpleTable([["代號"], ["名稱"], ["燈號"], ["多空"], ["上一個轉折（至今）"], ["低檔機率", "num"], ["高檔機率", "num"],
    ["今天的型態"], ["乖離（合理波動）", "num"], ["轉折門檻", "num"]], rows)]));
  $("stocklights-list").replaceChildren(...cards);
}

// ---------------------------------------------------------------- 每日更新的健康狀態

async function loadHealth() {
  const h = await invoke("health");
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
  $("health-summary").textContent = text;
  box.classList.toggle("warn", h.warning);
  const rows = h.data.map((x) => [[x.name], [x.date ?? "—"], [x.behind == null ? "—" : x.behind === 0 ? "最新" : `落後 ${x.behind} 個平日`, x.stale ? "neg" : ""]]);
  const detail = [simpleTable([["資料"], ["日期"], [`與預期的 ${h.expected} 相比`]], rows)];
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
    className: "muted small", textContent: "預期日期以平日估計（不含國定假日）；落後 2 個平日以上標為可能過期。"
      + "22:30 電腦關機或睡眠時，開機後（或每小時檢查時）會自動補跑最近一天，同步只抓到那一天；連續多天沒開，之前的日子無法事後補記。"
      + "紀錄檔：data/logs/daily_日期.log",
  }));
  $("health-detail").replaceChildren(...detail);
  box.hidden = false;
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
}

window.addEventListener("DOMContentLoaded", () => {
  for (const b of document.querySelectorAll(".tabs button")) {
    b.addEventListener("click", () => selectTab(b.dataset.tab));
  }
  $("search").addEventListener("input", search);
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
  loadSummary().catch(showError);
});

"""Claude 讀型態（K 線圖盲測）：事先設定 docs/preregistration/claude_chart_reading.md。

狀態：未執行（2026-12-02）。submit 會呼叫付費的 Claude API，使用者決定不做需要額外費用的功能，所以不要執行 submit。

  ml/.venv/bin/python ml/claude_chart_test.py prepare    # 抽樣、畫圖、算數字（不呼叫 API）
  ml/.venv/bin/python ml/claude_chart_test.py submit     # 送出批次（需要 anthropic 套件與 ANTHROPIC_API_KEY 環境變數）
  ml/.venv/bin/python ml/claude_chart_test.py collect    # 查詢批次；完成時下載結果
  ml/.venv/bin/python ml/claude_chart_test.py evaluate   # 依事先設定評分

圖：最近 120 個交易日的 K 線（含息與分割調整、紅漲綠跌）、成交量、20 日均線（橘）、60 日均線（藍），沒有任何文字、刻度、日期或代號。
"""

from __future__ import annotations

import base64
import json
import sqlite3
import struct
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")

DIR = Path("data/claude_chart")
PNG = DIR / "png"
SAMPLE = DIR / "sample.json"
OUTCOME = DIR / "outcomes.json"
BATCH = DIR / "batch.json"
RESULTS = DIR / "results.jsonl"
REPORT = DIR / "report.json"
SEED = 20261202
PRE = ("2021-01-01", "2026-05-31")
POST = ("2026-07-01", "2100-01-01")
N_PRE, N_POST = 200, 33
WIN, H = 120, 20
MODEL = "claude-opus-5-5"

SYSTEM = """你是台股的價量型態判讀員。你會看到一張個股的日 K 線圖，判斷它目前在波段的位置、價量階段，以及未來 20 個交易日的方向。

圖的畫法：
- 上方是最近 120 個交易日的 K 線，由左到右是時間先後，最右邊一根是「今天」。紅色 K 棒是收盤高於開盤（上漲），綠色是收盤低於開盤（下跌）；細線是當天最高與最低。
- 橘色線是 20 日均線，藍色線是 60 日均線。
- 下方灰色區塊是每天的成交量（顏色同 K 棒）。
- 價格已經過除權息與分割調整；圖上刻意不標價格、日期、股票代號。請只根據圖形判斷，不要猜這是哪一檔股票或哪一段期間。

判讀的心法：
- 價量辨多空：價漲量增偏多；價跌量增偏空；量增不漲是高檔出貨的警訊。
- 量縮的意義看前後：量縮價跌（量縮但還在創新低）代表承接不足；之後若出現量縮不跌（有賣壓但價格不再破底），才是賣壓漸退。
  只有量縮、前面沒有「量縮價跌 → 量縮不跌」的轉折，可能只是乏人問津，不是落底。
- 乖離：價格離均線太遠時，追價的回檔或反彈壓力較大；但強勢行情可以維持很久，不要只因為離均線遠就判斷反轉。
- 漲跌幅要用這檔股票平常的波動來衡量，同樣的漲跌對波動小的股票意義較大。

輸出欄位：
- zone：目前在這一段波段的位置（低檔、中段、高檔）。
- stage：目前的價量階段（量縮價跌、量縮不跌、價漲量增、價跌量增、量增不漲、其他）。
- turn：未來 20 個交易日（向上轉折、向下轉折、趨勢延續、不確定）。
- p_beat：未來 20 個交易日這檔股票的報酬跑贏加權指數（含息）的機率，0 到 1 之間。平常大約 45% 的股票會跑贏，沒有把握時請接近 0.45。
- reason：理由，60 字以內。"""

SCHEMA = {
    "type": "object",
    "properties": {
        "zone": {"type": "string", "enum": ["低檔", "中段", "高檔"]},
        "stage": {"type": "string", "enum": ["量縮價跌", "量縮不跌", "價漲量增", "價跌量增", "量增不漲", "其他"]},
        "turn": {"type": "string", "enum": ["向上轉折", "向下轉折", "趨勢延續", "不確定"]},
        "p_beat": {"type": "number"},
        "reason": {"type": "string"},
    },
    "required": ["zone", "stage", "turn", "p_beat", "reason"],
    "additionalProperties": False,
}


# ---------------------------------------------------------------- 畫圖（不依賴繪圖套件）

def png_bytes(img: np.ndarray) -> bytes:
    h, w, _ = img.shape
    raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def draw(o, h, l, c, v, ma20, ma60) -> bytes:
    W, Hh = 960, 540
    img = np.full((Hh, W, 3), 255, np.uint8)
    top, pbot, vtop, vbot = 12, 392, 412, 530
    img[400:402, :, :] = 200  # 分隔線
    n = len(c)
    xs = (np.arange(n) + 0.5) * W / n
    lo = np.nanmin(np.concatenate([l, ma20, ma60]))
    hi = np.nanmax(np.concatenate([h, ma20, ma60]))
    pad = (hi - lo) * 0.05 or 1.0
    lo, hi = lo - pad, hi + pad

    def Y(p):
        return pbot - (p - lo) / (hi - lo) * (pbot - top)

    up_c, dn_c = np.array([214, 39, 40], np.uint8), np.array([44, 160, 44], np.uint8)
    vmax = np.nanmax(v) or 1.0
    for i in range(n):
        col = up_c if c[i] >= o[i] else dn_c
        x = int(round(xs[i]))
        y1, y2 = sorted((int(round(Y(h[i]))), int(round(Y(l[i])))))
        img[max(y1, 0):min(y2 + 1, Hh), max(x, 0):min(x + 1, W)] = col
        b1, b2 = sorted((int(round(Y(o[i]))), int(round(Y(c[i])))))
        img[max(b1, 0):min(max(b2, b1 + 1) + 1, Hh), max(x - 2, 0):min(x + 3, W)] = col
        vh = int(round((v[i] / vmax) * (vbot - vtop))) if v[i] == v[i] else 0
        img[vbot - vh:vbot + 1, max(x - 2, 0):min(x + 3, W)] = (col.astype(int) * 0.55 + 255 * 0.45).astype(np.uint8)

    def line(arr, rgb):
        pts = [(xs[i], Y(arr[i])) for i in range(n) if arr[i] == arr[i]]
        for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
            for t in np.linspace(0, 1, int(max(abs(x1 - x0), abs(y1 - y0))) + 2):
                xx, yy = int(round(x0 + t * (x1 - x0))), int(round(y0 + t * (y1 - y0)))
                img[max(yy - 1, 0):min(yy + 1, Hh), max(xx, 0):min(xx + 1, W)] = rgb

    line(ma20, np.array([255, 140, 0], np.uint8))
    line(ma60, np.array([31, 90, 220], np.uint8))
    return png_bytes(img)


# ---------------------------------------------------------------- 準備樣本

def adjusted_ohlcv(con, sid: str) -> pd.DataFrame:
    import turning_points as tp

    b = pd.read_sql("SELECT date, open, high, low, close, volume FROM daily_bars WHERE stock_id = ? AND close > 0 AND volume > 0 ORDER BY date",
                    con, params=(sid,), parse_dates=["date"]).set_index("date").astype(float)
    r = tp.adj_returns(con, sid).reindex(b.index).astype(float).fillna(0.0)
    adj = (1 + r).cumprod()
    f = adj / b["close"]
    for k in ("open", "high", "low", "close"):
        b[k] = b[k] * f
    return b


def prepare() -> None:
    import futures_strategies as fs
    import stock_model as s1
    import stock_turning as st
    import turning_points as tp

    PNG.mkdir(parents=True, exist_ok=True)
    raw, _ = s1.load_panel()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    allx, _ = st.frames(con, sorted(raw["stock_id"].unique()))
    tro = st.taiex_open_tr(con)
    allx = allx.dropna(subset=tp.PATTERN)
    lab = allx[allx["pos"].notna()]
    models = st.fit(lab[(lab.index < st.SPLIT) & (lab["conf"] < st.SPLIT)])
    mk = fs.Market(raw, {})
    dates = [pd.Timestamp(d) for d in mk.dates]
    idx = {d: i for i, d in enumerate(dates)}
    members = {d: set(g["stock_id"]) for d, g in raw.groupby("date")}
    s = pd.Series(dates)
    firsts = s.groupby(s.dt.to_period("M")).min().tolist()
    cand = allx[allx.index.isin(firsts)].copy()
    cand = cand[[sid in members.get(d, set()) for d, sid in zip(cand.index, cand["stock_id"])]]
    cand = cand[[idx[d] + 1 + H < len(dates) for d in cand.index]]
    cand[["p_low", "p_high"]] = st.predict(models, cand)
    rl, rh = cand["p_low"] / models["q90_low"], cand["p_high"] / models["q90_high"]
    cand["stratum"] = np.where((rl >= 1) & (rl >= rh), "低檔層", np.where(rh >= 1, "高檔層", "其他"))
    rng = np.random.default_rng(SEED)
    picks = []
    for period, (lo, hi), n in (("記憶前", PRE, N_PRE), ("記憶後", POST, N_POST)):
        win = cand[(cand.index >= lo) & (cand.index <= hi)]
        for stratum in ("低檔層", "高檔層", "其他"):
            pool = win[win["stratum"] == stratum]
            k = min(n, len(pool))
            take = pool.iloc[np.sort(rng.choice(len(pool), size=k, replace=False))] if k else pool
            for d, r in take.iterrows():
                picks.append({"date": str(d.date()), "stock_id": r["stock_id"], "stratum": stratum, "period": period,
                              "p_low": float(r["p_low"]), "p_high": float(r["p_high"])})
    sample, outcomes, cache = [], {}, {}
    for k, p in enumerate(picks):
        sid, d = p["stock_id"], pd.Timestamp(p["date"])
        if sid not in cache:
            cache[sid] = adjusted_ohlcv(con, sid)
        b = cache[sid]
        if d not in b.index:
            continue
        j = b.index.get_loc(d)
        if j < WIN + 60:
            continue
        w = b.iloc[j - WIN + 1:j + 1]
        ma20 = b["close"].rolling(20).mean().iloc[j - WIN + 1:j + 1].to_numpy()
        ma60 = b["close"].rolling(60).mean().iloc[j - WIN + 1:j + 1].to_numpy()
        base = w["close"].iloc[0]
        norm = lambda a: a / base * 100  # noqa: E731
        png = draw(norm(w["open"].to_numpy()), norm(w["high"].to_numpy()), norm(w["low"].to_numpy()), norm(w["close"].to_numpy()),
                   w["volume"].to_numpy(), norm(ma20), norm(ma60))
        cid = f"s{k:04d}"
        (PNG / f"{cid}.png").write_bytes(png)
        ind = tp.indicators(b.iloc[:j + 1])
        last = ind.iloc[-1]
        numbers = {"乖離（20 日，以合理波動計）": round(float(last["z20"]), 2), "5 日量 ÷ 20 日量": round(float(last["vr5_20"]), 2),
                   "5 日漲跌（以合理波動計）": round(float(last["z5"]), 2), "離 60 日高點（以 20 日合理波動計）": round(float(last["dd60s"]), 2),
                   "離 60 日低點（以 20 日合理波動計）": round(float(last["ru60s"]), 2), "日波動": f"{float(last['sig']):.2%}",
                   "今天的價量型態": [tp.FLAG_NAMES[f] for f in tp.FLAG_NAMES if last[f] > 0] or ["無"]}
        sample.append({**p, "id": cid, "numbers": numbers})
        i = idx[d]
        e0, e1 = dates[i + 1], dates[i + 1 + H]
        bench = float(tro[e1] / tro[e0] - 1) if e0 in tro.index and e1 in tro.index else None
        ret = mk.hold(sid, i, H)
        outcomes[cid] = {"ret": float(ret), "bench": bench, "excess": None if bench is None else float(ret - bench)}
    con.close()
    SAMPLE.write_text(json.dumps(sample, ensure_ascii=False, indent=1))
    OUTCOME.write_text(json.dumps(outcomes, ensure_ascii=False))  # 評分時才讀
    c = pd.DataFrame(sample).groupby(["period", "stratum"]).size()
    print(f"樣本 {len(sample)} 個：\n{c.to_string()}\n圖檔在 {PNG}/；結果（評分用）另存 {OUTCOME}")


# ---------------------------------------------------------------- 送出與收回

def requests() -> list:
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    sample = json.loads(SAMPLE.read_text())
    out = []
    system = [{"type": "text", "text": SYSTEM, "cache_control": {"type": "ephemeral"}}]
    for s_ in sample:
        img = base64.standard_b64encode((PNG / f"{s_['id']}.png").read_bytes()).decode()
        for arm in ("A", "B"):
            text = "請判讀這張圖。"
            if arm == "B":
                text += "\n另外提供今天的數字（以這檔股票自己的合理波動衡量）：\n" + json.dumps(s_["numbers"], ensure_ascii=False)
            out.append(Request(custom_id=f"{arm}-{s_['id']}", params=MessageCreateParamsNonStreaming(
                model=MODEL, max_tokens=2000, system=system,
                output_config={"effort": "low", "format": {"type": "json_schema", "schema": SCHEMA}},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img}},
                    {"type": "text", "text": text}]}])))
    return out


def submit() -> None:
    import anthropic

    if BATCH.exists():
        print(f"已經送出過：{json.loads(BATCH.read_text())['id']}（要重送請先刪除 {BATCH}）")
        return
    reqs = requests()
    batch = anthropic.Anthropic().messages.batches.create(requests=reqs)
    BATCH.write_text(json.dumps({"id": batch.id, "count": len(reqs), "model": MODEL}))
    print(f"已送出批次 {batch.id}：{len(reqs)} 個請求（狀態 {batch.processing_status}）")


def collect() -> bool:
    import anthropic

    client = anthropic.Anthropic()
    bid = json.loads(BATCH.read_text())["id"]
    batch = client.messages.batches.retrieve(bid)
    rc = batch.request_counts
    print(f"批次 {bid}：{batch.processing_status}（處理中 {rc.processing}、成功 {rc.succeeded}、錯誤 {rc.errored}、過期 {rc.expired}）")
    if batch.processing_status != "ended":
        return False
    usage = {"input": 0, "output": 0, "cache_read": 0, "cache_write": 0}
    with RESULTS.open("w") as f:
        for r in client.messages.batches.results(bid):
            row = {"custom_id": r.custom_id, "type": r.result.type}
            if r.result.type == "succeeded":
                msg = r.result.message
                row["stop_reason"] = msg.stop_reason
                text = next((b.text for b in msg.content if b.type == "text"), "")
                try:
                    row["output"] = json.loads(text)
                except json.JSONDecodeError:
                    row["output"] = None
                u = msg.usage
                usage["input"] += u.input_tokens or 0
                usage["output"] += u.output_tokens or 0
                usage["cache_read"] += getattr(u, "cache_read_input_tokens", 0) or 0
                usage["cache_write"] += getattr(u, "cache_creation_input_tokens", 0) or 0
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    # Opus 5.5 批次價格：輸入 $2、輸出 $10、快取讀取 $0.10、快取寫入 $2.5（每百萬 token，標準價的一半）
    cost = (usage["input"] * 2 + usage["output"] * 10 + usage["cache_read"] * 0.10 + usage["cache_write"] * 2.5) / 1e6
    print(f"已下載 {RESULTS}；token：{usage}；約 US${cost:.2f}")
    return True


# ---------------------------------------------------------------- 評分（事先設定）

def boot_diff(a: np.ndarray, b: np.ndarray, n: int = 2000) -> float:
    rng = np.random.default_rng(0)
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n)]
    return float(np.mean(np.array(d) > 0))


def boot_auc(y: np.ndarray, p: np.ndarray, n: int = 1000) -> tuple[float, float]:
    from sklearn.metrics import roc_auc_score

    rng = np.random.default_rng(0)
    auc = roc_auc_score(y, p)
    draws = []
    for _ in range(n):
        k = rng.integers(0, len(y), len(y))
        if len(set(y[k])) == 2:
            draws.append(roc_auc_score(y[k], p[k]))
    return float(auc), float(np.mean(np.array(draws) > 0.5))


def evaluate() -> None:
    sample = {s_["id"]: s_ for s_ in json.loads(SAMPLE.read_text())}
    out = json.loads(OUTCOME.read_text())
    rows = []
    for line in RESULTS.read_text().splitlines():
        r = json.loads(line)
        if r.get("type") != "succeeded" or not r.get("output"):
            continue
        arm, sid = r["custom_id"].split("-", 1)
        o, s_ = r["output"], sample[sid]
        ex = out[sid]["excess"]
        if ex is None:
            continue
        rows.append({"arm": arm, "id": sid, "period": s_["period"], "stratum": s_["stratum"], "zone": o["zone"], "stage": o["stage"],
                     "turn": o["turn"], "p_beat": float(np.clip(o["p_beat"], 0, 1)), "excess": ex, "beat": int(ex > 0)})
    t = pd.DataFrame(rows)
    rep = {"樣本": int(t["id"].nunique()), "回應": int(len(t))}
    for period in ("記憶前", "記憶後"):
        for arm in ("A", "B"):
            g = t[(t["period"] == period) & (t["arm"] == arm)]
            if g.empty:
                continue
            r = {"筆數": int(len(g))}
            lowz = g[g["stratum"] == "低檔層"]
            up, rest = lowz[lowz["turn"] == "向上轉折"], lowz[lowz["turn"] != "向上轉折"]
            r["1 轉多"] = {"低檔層筆數": int(len(lowz)), "說向上轉折": int(len(up)), "其超額": float(up["excess"].mean()) if len(up) else None,
                         "其他超額": float(rest["excess"].mean()) if len(rest) else None,
                         "P(向上轉折較好)": boot_diff(up["excess"].to_numpy(), rest["excess"].to_numpy())}
            highz = g[g["stratum"] == "高檔層"]
            dn, rest2 = highz[highz["turn"] == "向下轉折"], highz[highz["turn"] != "向下轉折"]
            r["2 轉空"] = {"高檔層筆數": int(len(highz)), "說向下轉折": int(len(dn)), "其超額": float(dn["excess"].mean()) if len(dn) else None,
                         "其他超額": float(rest2["excess"].mean()) if len(rest2) else None,
                         "P(向下轉折較差)": boot_diff(rest2["excess"].to_numpy(), dn["excess"].to_numpy())}
            auc, pa = boot_auc(g["beat"].to_numpy(), g["p_beat"].to_numpy())
            r["3 整體方向"] = {"AUC": auc, "P(AUC > 0.5)": pa, "平均 p_beat": float(g["p_beat"].mean()), "實際跑贏": float(g["beat"].mean())}
            r["型態模型對照"] = {"低檔層平均超額": float(lowz["excess"].mean()) if len(lowz) else None,
                           "高檔層平均超額": float(highz["excess"].mean()) if len(highz) else None,
                           "其他平均超額": float(g[g["stratum"] == "其他"]["excess"].mean())}
            r["判讀分布"] = {"zone": g["zone"].value_counts().to_dict(), "turn": g["turn"].value_counts().to_dict(),
                         "stage": g["stage"].value_counts().to_dict()}
            if period == "記憶前":
                r["通過"] = {"1 轉多": bool((r["1 轉多"]["P(向上轉折較好)"] or 0) >= 0.8),
                           "2 轉空": bool((r["2 轉空"]["P(向下轉折較差)"] or 0) >= 0.8),
                           "3 整體方向": bool(auc > 0.5 and pa >= 0.8)}
            rep[f"{period}｜{arm}"] = r
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for k, r in rep.items():
        if not isinstance(r, dict):
            continue
        a, b_, c_ = r["1 轉多"], r["2 轉空"], r["3 整體方向"]
        print(f"== {k}（{r['筆數']} 筆）")
        print(f"  1 轉多：低檔層 {a['低檔層筆數']} 中說向上 {a['說向上轉折']}，超額 {a['其超額']} vs 其他 {a['其他超額']}，P {a['P(向上轉折較好)']}")
        print(f"  2 轉空：高檔層 {b_['高檔層筆數']} 中說向下 {b_['說向下轉折']}，超額 {b_['其超額']} vs 其他 {b_['其他超額']}，P {b_['P(向下轉折較差)']}")
        print(f"  3 方向：AUC {c_['AUC']:.3f}（P {c_['P(AUC > 0.5)']:.0%}），平均 p {c_['平均 p_beat']:.2f}、實際 {c_['實際跑贏']:.2f}")
        if "通過" in r:
            print(f"  通過：{r['通過']}")
    print(f"已寫入 {REPORT}")


if __name__ == "__main__":
    {"prepare": prepare, "submit": submit, "collect": collect, "evaluate": evaluate}[sys.argv[1]]()

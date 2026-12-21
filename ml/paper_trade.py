"""紙上交易：每天依規則產生股票期貨策略的名單，之後自動對照實際結果、更新可行機率。

策略（規則與 ml/futures_strategies.py 相同，不再調整）：
- A：GBDT 分數（平滑 5 日）做多前 10、做空後 10，每 10 個交易日換股（緩衝前 30 名）
- A2：同 A，但每月股票期貨到期日後的第一個交易日換股，持有到下次換股
- C1／C2：Claude 版本（見 STRATEGIES；C2 = C1 ＋ 台指期貝他對沖）
- B：大盤高波動時期（20 日波動 ≥ 前 5 年 80 百分位）買進過去 5 日跌最多 10 檔，持有 5 日，台指期對沖

名單存在資料庫 paper_signals（寫入後不修改），以 t 日收盤後的資料產生，t+1 開盤進場。
評估用個股面板的開盤到開盤報酬，成本用股票期貨（價差 1 跳動、轉倉用價差單）。
可行機率只用紙上交易本身的結果（往後的新資料），不混入回測。

用法：ml/.venv/bin/python ml/paper_trade.py            # 產生今天的名單並評估已完成的部位
      ml/.venv/bin/python ml/paper_trade.py --report   # 只評估
"""

from __future__ import annotations

import argparse
import json
import pickle
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import c6
import direction_model as dmod
import futures_strategies as fs
import gbdt_export as ge
import market_calendar as mc
import market_model as mm
import prediction_ledger as pl
import reversal_high_vol as rv
import stock_model as s1

OUT = Path("data/paper_trading.json")
MODEL = Path("data/paper_gbdt.pkl")
GBDT_JSON = Path("data/paper_gbdt.json")  # 同一個模型存成 JSON，給 Rust 算分數（ml/gbdt_export.py）
HOLD_A = 10
# 策略版本：建立後規則不再修改；要調整就新增版本（C2、C3…），各版本只用建立之後的紙上交易結果評估。
STRATEGIES = {
    "A": ("規則版", "GBDT 分數（平滑 5 日）做多前 10、做空後 10，每 10 個交易日換股，緩衝前 30 名；股票期貨"),
    "A2": ("規則版", "同 A，但每月股票期貨到期日後換股、持有到下次到期（不需轉倉）"),
    "B": ("規則版", "大盤 20 日波動 ≥ 前 5 年 80 百分位時，買進過去 5 日跌最多 10 檔、持有 5 日，台指期對沖"),
    "C1": ("Claude v1（2026-11-30）",
           "股票期貨多空，每月到期後換股（首次建立時立即進場）。分數 = 排名加權：GBDT 分數 50%、外資持股 60 日變化 20%、"
           "外資持股比例 10%、營收年增 10%、應計項目（越低越好）10%；缺值以中間名次計。"
           "預測波動 ≥ 80% 的股票兩邊都不選。做多前 10、做空後 10，緩衝前 30 名。"
           "理由：2026-11-30 可行機率分析中，月換股不需轉倉、可行機率高於 10 日換股；外資持股、營收、應計項目在 10／20／40 日"
           "皆有穩定的可行機率；排除極端波動股以避免空單遇暴漲。設計時已看過 2012–2026 的歷史結果，只能以建立後的紙上交易評估。"),
    "C2": ("Claude v2（2026-12-01）",
           "選股完全同 C1；另用台指期把多空淨貝他調成 0：各股貝他 = 進場日以前 120 個交易日日報酬（截 ±10%、至少 60 天）"
           "對選股範圍等權重平均日報酬迴歸；h = 多方平均貝他 − 空方平均貝他（截在 ±1），放空 h 倍台指期，"
           "對沖損益以選股範圍等權重報酬計、成本 |h| × 0.01%。理由：盲測 2023 起空方每期皆虧，多空差混有大盤曝險，"
           "而大盤方向可行機率僅 0–28%；預期平均報酬不變、波動下降。事先設定：docs/preregistration/c2_beta_hedge.md"),
}
STRATEGIES["C4"] = ("Claude v4（2026-12-01）",
                     "分數 = 營收年增 50% ＋ 外資持股 60 日變化 50%（排名加權，缺值以中間名次計），不用模型分數；"
                     "其餘同 C1：排除預測波動 ≥ 80%、只用股票期貨流動性名單、做多前 10／做空後 10、緩衝前 30 名、等權重、"
                     "每月到期後換股（首次建立時立即進場）。事先設定：docs/preregistration/c4_revenue_foreign.md")
C4_WEIGHTS = {"rev_yoy": 0.5, "foreign_ratio_chg_60": 0.5}
STRATEGIES["C6"] = ("Claude v6（2026-12-01）",
                     "同 C4，但營收分數改為三項排名平均（近 3 個月營收年增、當月營收 ÷ 前 11 個月最高、營收年增加速），"
                     "而且每個特徵都在同產業內排名（不到 5 檔的產業合併）。分數 = 營收分數 50% ＋ 外資持股 60 日變化 50%。"
                     "事先設定：docs/preregistration/c6_revenue_industry.md")
STRATEGIES["C8"] = ("Claude v8（2026-12-01）",
                     "做多同 C4；做空改用 50% ×（C4 分數反向排名）＋ 50% × 借券看空分數（借券賣出餘額比例、借券費率的排名各半），"
                     "取最高的 10 檔。其餘同 C4。2015–2022 事先設定檢驗 98%，P(優於 C4) 63%，未達取代 C4 的門檻。"
                     "事先設定：docs/preregistration/c8_sbl_short.md")
C8_SBL = ("sbl_ratio", "lend_fee_20")
STRATEGIES["C7"] = ("Claude v7（2026-12-01）",
                     "同 C4，但營收分數改為三項排名平均（近 3 個月營收年增、當月營收 ÷ 前 11 個月最高、營收年增加速），"
                     "在整個選股範圍內排名（不做產業中立）。分數 = 營收分數 50% ＋ 外資持股 60 日變化 50%。"
                     "只用紙上交易評估；滿 12 期時可行機率 ≥ 80% 且 P(優於 C4) ≥ 80% 才取代 C4。"
                     "事先設定：docs/preregistration/c7_revenue_refined.md")
# C3（Claude v3）：C1 的分數與排除 ＋ 股票期貨流動性名單 ＋ 整數口數；三個資金規模（每邊名目金額）同時記錄
C3_CAPITALS = {"C3-100": 1e6, "C3-300": 3e6, "C3-1000": 1e7}
C3_BUFFER, C3_MAX_OVER = 30, 1.5
for _k, _cap in C3_CAPITALS.items():
    STRATEGIES[_k] = ("Claude v3（2026-12-01）",
                      f"每邊名目金額 {_cap / 1e4:,.0f} 萬。分數與排除同 C1，只考慮有股票期貨且日均成交 ≥ 5,000 萬的股票；"
                      "每檔目標金額 = 每邊金額 ÷ 10，口數 = 四捨五入(目標 ÷ 每口金額)，口數為 0 或超過目標 1.5 倍時改看下一名；"
                      "從前 30 名依序挑（上一期持股優先保留），湊滿 10 檔或看完 30 名為止；每月到期後換股、不對沖。"
                      "事先設定：docs/preregistration/c3_lots_liquidity.md")
# C5（Claude v5）：C4 的分數 ＋ C3 的整數口數；兩個資金規模
C5_CAPITALS = {"C5-300": 3e6, "C5-1000": 1e7}
for _k, _cap in C5_CAPITALS.items():
    STRATEGIES[_k] = ("Claude v5（2026-12-01）",
                      f"每邊名目金額 {_cap / 1e4:,.0f} 萬。分數與排除同 C4（營收年增＋外資持股 60 日變化），口數與挑選方式同 C3："
                      "每檔目標 = 每邊金額 ÷ 10，口數 = 四捨五入(目標 ÷ 每口金額)，為 0 或超過目標 1.5 倍時改看下一名；"
                      "從前 30 名依序挑（上一期持股優先保留）；每月到期後換股、不對沖。"
                      "事先設定：docs/preregistration/c5_c4_lots.md")
LOT_CAPITALS = {**C3_CAPITALS, **C5_CAPITALS}  # 整數口數的策略：代號 → 每邊名目金額
# 建立前的歷史可行機率（docs/FEASIBILITY.md；股票期貨成本 1 跳動、資金不限）。只供參考，紙上交易結果才是確認。
HISTORY = {
    "A": {"history_feasibility": 0.62, "history_note": "2015 起 289 期，年化 +2.0%"},
    "A2": {"history_feasibility": 0.77, "history_note": "2015 起 289 期，年化 +5.1%"},
    "B": {"history_feasibility": 0.62, "history_note": "2015 起，年化 +1.1%（掛單 89%）"},
    "C1": {"history_feasibility": 0.95, "history_note": "盲測 2023 起 94 期（10 日換股），年化 +21.8%；權重設計時已看過這段資料，偏樂觀"},
    "C2": {"history_feasibility": 0.98, "history_note": "2023 起 94 期描述性檢查，年化 +29.7%；多出的部分主要來自淨多大盤曝險"},
    "C4": {"history_feasibility": 0.97, "history_note": "事先設定的主要檢驗 2015–2022 每月 96 期，只用當時已有股票期貨的股票，年化 +14.2%（用現在名單 98–99%、同期 C1 62%）；2023 起 99%"},
    "C6": {"history_feasibility": 0.89, "history_note": "事先設定的主要檢驗 2015–2022 每月 96 期（當時名單），年化 +8.7%，比 C4 差（P(優於 C4) 16%）；產業中立是拖累的部分"},
    "C8": {"history_feasibility": 0.98, "history_note": "事先設定的主要檢驗 2015–2022 每月 96 期（當時名單），年化 +15.5%；P(優於 C4) 63%；2023 起 100%"},
    "C7": {"history_feasibility": 0.99, "history_note": "看過歷史才定的版本（C6 分解中只改營收的部分）：2015–2022 年化 +16.6%、P(優於 C4) 72%；不算證據，只用紙上交易評估"},
    "C5-300": {"history_feasibility": 0.99, "history_note": "事先設定的主要檢驗 2015–2022 每月 96 期（當時名單），年化 +17.8%；但 2023 起只有 77%（高價股常被跳過）"},
    "C5-1000": {"history_feasibility": 0.97, "history_note": "事先設定的主要檢驗 2015–2022 每月 96 期（當時名單），年化 +13.4%；2023 起 94%、年化 +18.5%"},
    "C3-100": {"history_feasibility": 0.16, "history_note": "2023 起每月 46 期（有股票期貨的股票），年化 −13.6%；常湊不滿 10 檔（舊版模型分數 13%）"},
    "C3-300": {"history_feasibility": 0.95, "history_note": "同上，年化 +19.8%（舊版模型分數 60%）"},
    "C3-1000": {"history_feasibility": 0.98, "history_note": "同上，年化 +25.8%（舊版模型分數 66%）"},
}
C1_WEIGHTS = {"score": 0.5, "foreign_ratio_chg_60": 0.2, "foreign_ratio": 0.1, "rev_yoy": 0.1, "accruals_ttm": -0.1}
HIGH_RISK_VOL = 0.80
BETA_WINDOW, BETA_MIN, RET_CLIP = 120, 60, 0.10

SCHEMA_STRATEGIES = """
CREATE TABLE IF NOT EXISTS paper_strategies (
    strategy    TEXT PRIMARY KEY,
    version     TEXT NOT NULL,
    description TEXT NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
)
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_lots (
    strategy    TEXT NOT NULL,
    signal_date TEXT NOT NULL,
    stock_id    TEXT NOT NULL,
    side        TEXT NOT NULL,
    lots        INTEGER NOT NULL,
    PRIMARY KEY (strategy, signal_date, stock_id, side)
);
CREATE TABLE IF NOT EXISTS paper_signals (
    strategy    TEXT NOT NULL,      -- A／A2／B
    signal_date TEXT NOT NULL,      -- t 日（t+1 開盤進場）
    stock_id    TEXT NOT NULL,
    side        TEXT NOT NULL,      -- long／short
    rank        INTEGER NOT NULL,
    score       REAL,
    ref_price   REAL,               -- t 日收盤（估成本用）
    hold_days   INTEGER NOT NULL,
    created_at  TEXT NOT NULL DEFAULT (datetime('now')),
    PRIMARY KEY (strategy, signal_date, stock_id, side)
)
"""


def connect() -> sqlite3.Connection:
    con = sqlite3.connect(s1.DB, timeout=120)
    con.executescript(SCHEMA)
    con.execute(SCHEMA_STRATEGIES)
    # 只新增、不覆蓋：版本建立後規則不變
    con.executemany("INSERT OR IGNORE INTO paper_strategies (strategy, version, description) VALUES (?, ?, ?)",
                    [(k, v, d) for k, (v, d) in STRATEGIES.items()])
    con.commit()
    return con


def latest_pred_vol(con, date: str) -> dict[str, float]:
    rows = con.execute(
        "SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date = ? "
        "AND substr(model_version, 1, 9) = 'risk-v1-2' ORDER BY model_version", (date,)).fetchall()
    return dict(rows)


# 休市日（data/market_holidays.json，ml/market_calendar.py 每晚更新）：換股日與持有天數扣掉國定假日；沒有檔案時退回平日估計
HOLIDAYS = mc.holidays()


def expiry_day(e: pd.Timestamp) -> pd.Timestamp:
    """實際的到期日：第三個星期三遇到休市時順延到下一個交易日（只影響之後的日期；過去的休市日由實際交易資料推得）。"""
    return pd.Timestamp(np.busday_offset(e.date(), 0, roll="forward", holidays=HOLIDAYS))


def first_after_expiry(today: pd.Timestamp, dates: np.ndarray) -> bool:
    exp = [expiry_day(e) for e in fs.EXPIRIES if expiry_day(e) < today]
    prev_trading = pd.Timestamp(dates[-2]) if len(dates) > 1 else today
    return bool(exp) and prev_trading <= exp[-1] < today


def hold_to_next_expiry(today: pd.Timestamp) -> int:
    nxt = [expiry_day(e) for e in fs.EXPIRIES if expiry_day(e) >= today]
    return int(np.busday_count(today.date(), nxt[0].date(), holidays=HOLIDAYS)) + 1 if nxt else 20


def last_signal(con, strategy: str) -> tuple[str | None, set[str], set[str]]:
    d = con.execute("SELECT MAX(signal_date) FROM paper_signals WHERE strategy = ?", (strategy,)).fetchone()[0]
    if d is None:
        return None, set(), set()
    rows = con.execute("SELECT stock_id, side FROM paper_signals WHERE strategy = ? AND signal_date = ?", (strategy, d)).fetchall()
    return d, {s for s, side in rows if side == "long"}, {s for s, side in rows if side == "short"}


def hedge_ratio(closes: pd.DataFrame, universe: list[str], t: pd.Timestamp, longs: list[str], shorts: list[str]) -> float:
    """C2：多方平均貝他 − 空方平均貝他（只用 t 日以前的資料），截在 ±1。"""
    rets = closes.loc[:t].tail(BETA_WINDOW + 1).pct_change().iloc[1:].clip(-RET_CLIP, RET_CLIP)
    cols = [c for c in universe if c in rets.columns]
    if len(rets) < BETA_MIN or not cols:
        return 0.0
    mkt = rets[cols].mean(axis=1)
    mc = mkt - mkt.mean()

    def beta(ids):
        b = []
        for s in ids:
            if s not in rets.columns:
                continue
            x = rets[s]
            ok = x.notna() & mc.notna()
            if ok.sum() < BETA_MIN:
                continue
            m = mkt[ok] - mkt[ok].mean()
            b.append(float(((x[ok] - x[ok].mean()) * m).sum() / (m * m).sum()))
        return float(np.mean(b)) if b else np.nan

    h = beta(longs) - beta(shorts)
    return 0.0 if np.isnan(h) else float(np.clip(h, -1.0, 1.0))


FUTURES_LISTS = Path("data/paper_futures_lists.json")
LIQUID_MIN_MILLION = 50  # 近月合約日均成交金額（百萬元）


def load_lists() -> dict[str, list[str]]:
    return json.loads(FUTURES_LISTS.read_text())["lists"] if FUTURES_LISTS.exists() else {}


def allowed_ids(ds: str) -> set[str] | None:
    """有股票期貨且日均成交 ≥ 5,000 萬的股票：生效日 ≤ 訊號日的最新一份名單（每月換股日更新）；沒有名單時回傳 None。"""
    lists = load_lists()
    keys = [k for k in lists if k <= ds]
    return set(lists[max(keys)]) if keys else None


def refresh_futures_list(today: pd.Timestamp, dates: np.ndarray) -> str | None:
    """月換股日（到期後第一個交易日）重新檢查流動性，存成以當天為生效日的新名單；失敗時沿用上一份。"""
    import subprocess
    import sys

    ds = str(today.date())
    lists = load_lists()
    if ds in lists or not first_after_expiry(today, dates):
        return None
    r = subprocess.run([sys.executable, str(Path(__file__).with_name("stock_futures_check.py"))], capture_output=True, text=True)
    fresh = fs.CHECK.exists() and json.loads(fs.CHECK.read_text()).get("run_at") == str(pd.Timestamp.now().date())
    if r.returncode != 0 or not fresh:
        tail = (r.stderr or r.stdout).strip().splitlines()[-1:] or ["沒有輸出"]
        return f"股票期貨流動性名單更新失敗，沿用上一份：{tail[0]}"
    rows = json.loads(fs.CHECK.read_text())["rows"]
    ids = sorted(x["stock_id"] for x in rows if (x.get("日均成交金額(百萬)") or 0) >= LIQUID_MIN_MILLION)
    lists[ds] = ids
    FUTURES_LISTS.write_text(json.dumps({"說明": "生效日 → 股票期貨流動性名單（日均成交 ≥ 5,000 萬）；每月換股日更新",
                                         "lists": dict(sorted(lists.items()))}, ensure_ascii=False, indent=1))
    return f"股票期貨流動性名單已更新（生效日 {ds}）：{len(ids)} 檔"


def pick(x: pd.DataFrame, held: set, n: int, buffer: int, ascending: bool) -> pd.DataFrame:
    """同 stock_model.pick（先保留仍在前 `buffer` 名的持股，再依名次補滿 `n` 檔），但同分時照原本的順序（代號順序）。
    2026-12-21 起：numpy 的 quicksort 遇到同分時順序不固定（SIMD 排序網路），Rust 版（crates/app/src/paper）照抄不了，
    兩邊都改成穩定排序；規則本來就沒有規定同分怎麼排。"""
    ordered = x.sort_values("score", ascending=ascending, kind="stable")
    top_buffer = ordered.head(buffer)
    keep = top_buffer[top_buffer["stock_id"].isin(held)]
    fill = ordered[~ordered["stock_id"].isin(keep["stock_id"])].head(n - len(keep))
    return pd.concat([keep, fill]).head(n)


def lot_pick(x: pd.DataFrame, prev: set[str], capital: float, price: dict[str, float], ascending: bool) -> list[tuple[str, int]]:
    """C3：在前 30 名內（上一期持股優先）依序挑出口數合理的股票，回傳 [(股票, 口數)]，最多 10 檔。"""
    cand = x.sort_values("score", ascending=ascending, kind="stable")["stock_id"].head(C3_BUFFER).tolist()
    target = capital / fs.N_SIDE
    out = []
    for s in [c for c in cand if c in prev] + [c for c in cand if c not in prev]:
        p = price.get(s)
        if not p or p <= 0:
            continue
        lot = p * fs.SHARES
        n = int(np.floor(target / lot + 0.5))
        if n == 0 or n * lot > C3_MAX_OVER * target:
            continue
        out.append((s, n))
        if len(out) == fs.N_SIDE:
            break
    return out


def paper_model(data: pd.DataFrame, feats: list[str]):
    """紙上交易的 GBDT（每月重新訓練一次，訓練資料與最後一天間隔 purge 天數）。
    訓練過、或 JSON 還不是這個月的時候，也存成 JSON 給 Rust 算分數（ml/gbdt_export.py；ml/gbdt_train.py paper）。"""
    last_day = data["day"].max()
    key = (str(data["date"].max().to_period("M")), len(feats))
    model = None
    if MODEL.exists():
        k, m = pickle.loads(MODEL.read_bytes())
        if k == key:
            model = m
    cols = [f"r_{f}" for f in feats]
    if model is None:
        from sklearn.ensemble import HistGradientBoostingClassifier

        tr = data[(data["day"] < last_day - s1.PURGE_DAYS)].dropna(subset=["beat"])
        model = HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
                                               l2_regularization=1.0, early_stopping=False, random_state=0).fit(tr[cols], tr["beat"])
        MODEL.write_bytes(pickle.dumps((key, model)))
    if not GBDT_JSON.exists() or json.loads(GBDT_JSON.read_text()).get("key") != list(key):
        ge.save(model, GBDT_JSON, cols, key=list(key))
    return model


def scores_today(raw: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """最近 5 個交易日的 GBDT 分數（模型見 paper_model）。"""
    data = s1.prepare(raw, feats)
    last_day = data["day"].max()
    model = paper_model(data, feats)
    cols = [f"r_{f}" for f in feats]
    recent = data[data["day"] > last_day - 5].copy()
    recent["score"] = model.predict_proba(recent[cols])[:, 1]
    smooth = recent.groupby("stock_id")["score"].mean()
    today = data[data["day"] == last_day][["stock_id"]].copy()
    today["score"] = today["stock_id"].map(smooth)
    last = raw[raw["date"] == raw["date"].max()].set_index("stock_id")
    for f in (*C1_WEIGHTS, "rev_yoy_3m", "rev_accel", "ret_20", "mom_12_1", "vol_60", "sbl_ratio", "lend_fee_20",
              "ret_5", "max_ret_20", "volume_ratio_5_60", "ta_rsi_6", "gap_ma20", "ind_rel_20", "foreign_net_20", "eps_yoy", "gross_margin_chg_yoy"):
        if f != "score" and f in last.columns:
            today[f] = today["stock_id"].map(last[f])
    return today.dropna(subset=["score"])


def c1_composite(sc: pd.DataFrame, con, ds: str, weights: dict[str, float] | None = None) -> pd.DataFrame:
    """C1（或指定權重，例如 C4）的排名加權分數（排除預測波動 ≥ 80%；缺預測值的保留）。"""
    weights = C1_WEIGHTS if weights is None else weights
    x = sc.copy()
    if "gbdt" not in x:
        x["gbdt"] = x["score"]  # GBDT 10 日分數（個股方向集成模型的特徵；下面 score 會被組合分數取代）
    x["pred_vol"] = x["stock_id"].map(latest_pred_vol(con, ds))
    x = x[~(x["pred_vol"] >= HIGH_RISK_VOL)]
    composite = np.zeros(len(x))
    for f, w in weights.items():
        r = x[f].rank(pct=True).fillna(0.5).to_numpy() if f in x else np.full(len(x), 0.5)
        composite += w * (r if w > 0 else (1 - r) * -1)
    x["score"] = composite / sum(abs(w) for w in weights.values())
    return x


def generate(con, raw, feats, dates: np.ndarray, prices: dict, closes: pd.DataFrame) -> list[str]:
    today = pd.Timestamp(dates[-1])
    ds = str(today.date())
    msgs = []
    note = refresh_futures_list(today, dates)  # 只在月換股日執行（--report 不會呼叫 generate）
    if note:
        msgs.append(note)
    allowed = allowed_ids(ds)

    def insert(strategy, side_name, ids, scores, hold):
        con.executemany(
            "INSERT OR IGNORE INTO paper_signals (strategy, signal_date, stock_id, side, rank, score, ref_price, hold_days) VALUES (?,?,?,?,?,?,?,?)",
            [(strategy, ds, s, side_name, k + 1, float(scores.get(s, np.nan)), prices.get((today, s)), hold) for k, s in enumerate(ids)],
        )

    # A／A2
    sc = scores_today(raw, feats)
    if allowed is not None:
        sc = sc[sc["stock_id"].isin(allowed)]
    score_map = dict(zip(sc["stock_id"], sc["score"]))
    idx = {d: i for i, d in enumerate(dates)}
    for strategy in ("A", "A2"):
        last, prev_l, prev_s = last_signal(con, strategy)
        if last == ds:
            continue
        if strategy == "A":
            due = last is None or idx[today] - idx.get(pd.Timestamp(last), -10**9) >= HOLD_A
            hold = HOLD_A
        else:
            due = last is None or first_after_expiry(today, dates)  # 首次立即進場，之後每月到期後換股
            hold = hold_to_next_expiry(today)
        if not due:
            continue
        longs = pick(sc, prev_l, fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
        shorts = pick(sc, prev_s, fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        insert(strategy, "long", longs, score_map, hold)
        insert(strategy, "short", shorts, score_map, hold)
        msgs.append(f"{strategy}：做多 {'、'.join(longs)}｜做空 {'、'.join(shorts)}（持有 {hold} 日）")

    # C1（Claude v1）、C2（C1 選股 ＋ 台指期貝他對沖）
    for strategy in ("C1", "C2", "C4", "C6", "C7", "C8"):
        last, prev_l, prev_s = last_signal(con, strategy)
        if last == ds or not (last is None or first_after_expiry(today, dates)):
            continue
        x = c1_composite(sc, con, ds, C1_WEIGHTS if strategy in ("C1", "C2") else C4_WEIGHTS)
        if strategy in ("C6", "C7"):
            x = x.reset_index(drop=True)
            x["rev_high_12"] = c6.high_asof(c6.revenue_high(con), today, x["stock_id"]).reindex(x["stock_id"]).to_numpy()
            x["score"] = c6.score(x, c6.industries(con) if strategy == "C6" else None, refined=True)
        hold = hold_to_next_expiry(today)
        longs = pick(x, prev_l, fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
        if strategy == "C8":  # 做空：C4 反向 50% ＋ 借券看空 50%（分數越低越先放空，與其他策略一致）
            sbl = sum(0.5 * x[f].rank(pct=True).fillna(0.5) for f in C8_SBL if f in x) if all(f in x for f in C8_SBL) else 0.5
            xs = x.assign(score=-(0.5 * (1 - x["score"].rank(pct=True)) + 0.5 * sbl))
            shorts = pick(xs, prev_s, fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        else:
            shorts = pick(x, prev_s, fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        cmap = dict(zip(x["stock_id"], x["score"]))
        insert(strategy, "long", longs, cmap, hold)
        insert(strategy, "short", shorts, cmap, hold)
        extra = ""
        if strategy == "C2":
            h = hedge_ratio(closes, raw[raw["date"] == today]["stock_id"].tolist(), today, longs, shorts)
            extra = f"，台指期對沖 {-h:+.2f} 倍（多方貝他 − 空方貝他 = {h:+.2f}）"
        msgs.append(f"{strategy}：做多 {'、'.join(longs)}｜做空 {'、'.join(shorts)}（持有 {hold} 日，排除預測波動 ≥ 80%{extra}）")

    # C3／C5：整數口數（C3 用 C1 的分數、C5 用 C4 的分數）；沒有股票期貨名單時不產生
    for strategy, capital in LOT_CAPITALS.items():
        last, prev_l, prev_s = last_signal(con, strategy)
        if last == ds or not (last is None or first_after_expiry(today, dates)):
            continue
        if allowed is None:
            msgs.append(f"{strategy}：還沒有股票期貨流動性名單，暫不產生")
            continue
        x = c1_composite(sc, con, ds, C4_WEIGHTS if strategy in C5_CAPITALS else C1_WEIGHTS)
        price = {s: prices.get((today, s)) for s in x["stock_id"]}
        hold = hold_to_next_expiry(today)
        legs = {"long": lot_pick(x, prev_l, capital, price, ascending=False),
                "short": lot_pick(x, prev_s, capital, price, ascending=True)}
        cmap = dict(zip(x["stock_id"], x["score"]))
        for side_name, picked in legs.items():
            insert(strategy, side_name, [s for s, _ in picked], cmap, hold)
            con.executemany("INSERT OR IGNORE INTO paper_lots (strategy, signal_date, stock_id, side, lots) VALUES (?,?,?,?,?)",
                            [(strategy, ds, s, side_name, n) for s, n in picked])
        used = {k: sum(n * price[s] * fs.SHARES for s, n in v) for k, v in legs.items()}
        msgs.append(f"{strategy}：做多 {len(legs['long'])} 檔（名目 {used['long'] / 1e4:,.0f} 萬）｜做空 {len(legs['short'])} 檔"
                    f"（名目 {used['short'] / 1e4:,.0f} 萬）（持有 {hold} 日）")

    # B
    m, _, _ = mm.load(mm.DB, 1)
    regime = rv.high_vol_regime(m["twii_vol_20"])
    last, _, _ = last_signal(con, "B")
    open_b = last is not None and idx[today] - idx.get(pd.Timestamp(last), -10**9) < rv.HOLD
    if bool(regime.get(today, False)) and not open_b:
        day = raw[raw["date"] == today]
        if allowed is not None:
            day = day[day["stock_id"].isin(allowed)]
        losers = day.dropna(subset=["ret_5"]).nsmallest(rv.TOP_N, "ret_5")
        insert("B", "long", losers["stock_id"].tolist(), dict(zip(losers["stock_id"], losers["ret_5"])), rv.HOLD)
        msgs.append(f"B（高波動）：做多 {'、'.join(losers['stock_id'])}，台指期對沖（持有 {rv.HOLD} 日）")
    elif not bool(regime.get(today, False)):
        msgs.append("B：目前不是高波動時期，不交易")
    con.commit()
    return msgs


RETIRE_MIN_PERIODS, RETIRE_BELOW, RESTORE_AT = 12, 0.30, 0.50  # docs/preregistration/retirement_rule.md


def retirement(con, ev: dict) -> dict:
    """自動汰換：紙上交易滿 12 期且可行機率 < 30% → 已淘汰；之後 ≥ 50% 才恢復（中間維持原狀態）。狀態存在 paper_status。"""
    con.execute("CREATE TABLE IF NOT EXISTS paper_status (strategy TEXT PRIMARY KEY, retired INTEGER NOT NULL, since TEXT NOT NULL)")
    prev = {s: (bool(r), d) for s, r, d in con.execute("SELECT strategy, retired, since FROM paper_status")}
    today = str(pd.Timestamp.today().date())
    out = {}
    for k in STRATEGIES:
        r = ev.get(k, {})
        n, f = r.get("已完成期數", 0), r.get("可行機率")
        retired, since = prev.get(k, (False, today))
        if n >= RETIRE_MIN_PERIODS and f is not None:
            if f < RETIRE_BELOW and not retired:
                retired, since = True, today
            elif f >= RESTORE_AT and retired:
                retired, since = False, today
        con.execute("INSERT OR REPLACE INTO paper_status VALUES (?, ?, ?)", (k, int(retired), since))
        out[k] = {"retired": retired, "since": since,
                  "reason": f"紙上交易 {n} 次、可行機率 {f:.0%}（低於 30% 淘汰，回到 50% 以上才恢復）" if retired and f is not None else None}
    con.commit()
    return out


def evaluate(con, raw, dates: np.ndarray, prices: dict, closes: pd.DataFrame) -> dict:
    sig = pd.read_sql("SELECT * FROM paper_signals", con)
    if sig.empty:
        return {}
    mk = fs.Market(raw, prices)
    idx = {d: i for i, d in enumerate(mk.dates)}
    bench_cache = {}

    def bench(i, t, hold):
        if i not in bench_cache:
            b = [mk.hold(s, i, hold) for s in raw[raw["date"] == t]["stock_id"]]
            bench_cache[i] = float(np.nanmean(b)) if b else 0.0
        return bench_cache[i]

    out = {}
    for strategy, g in sig.groupby("strategy"):
        periods = []
        prev = {"long": set(), "short": set()}
        for d, batch in g.groupby("signal_date"):
            t = pd.Timestamp(d)
            if t not in idx:
                continue
            i, hold = idx[t], int(batch["hold_days"].iloc[0])
            if i + hold >= len(mk.dates):
                periods.append({"date": d, "status": "持有中"})
                continue
            if strategy in LOT_CAPITALS:
                lots = dict(((s, sd), n) for s, sd, n in con.execute(
                    "SELECT stock_id, side, lots FROM paper_lots WHERE strategy = ? AND signal_date = ?", (strategy, d)).fetchall())
                net = 0.0
                for side_name, sign in (("long", 1), ("short", -1)):
                    held = set()
                    for _, row in batch[batch["side"] == side_name].iterrows():
                        n, p = lots.get((row["stock_id"], side_name), 0), row["ref_price"]
                        if not n or not p:
                            continue
                        w = n * p * fs.SHARES / LOT_CAPITALS[strategy]
                        cost = fs.trade_cost(p, 1) if row["stock_id"] not in prev[side_name] else 0.0
                        net += w * (sign * mk.hold(row["stock_id"], i, hold) - cost)
                        held.add(row["stock_id"])
                    prev[side_name] = held
                periods.append({"date": d, "status": "已完成", "net": float(net)})
                continue
            rolls = 0 if strategy in ("A2", "C1", "C2", "C4", "C6", "C7", "C8") else mk.rolls(i, hold)
            net = 0.0
            for side_name, sign in (("long", 1), ("short", -1)):
                ids = batch[batch["side"] == side_name].sort_values("rank")["stock_id"].tolist()
                if not ids:
                    continue
                gr, c, inv, held = fs.side(mk, ids, i, hold, prev[side_name] if strategy != "B" else set(), None, 1, False, rolls)
                prev[side_name] = held
                if np.isnan(gr):
                    continue
                net += sign * gr - c
                if strategy == "B":
                    net -= inv * (bench(i, t, hold) + fs.HEDGE)
            if strategy == "C2":
                L = batch[batch["side"] == "long"]["stock_id"].tolist()
                S = batch[batch["side"] == "short"]["stock_id"].tolist()
                h = hedge_ratio(closes, raw[raw["date"] == t]["stock_id"].tolist(), t, L, S)
                net -= h * bench(i, t, hold) + abs(h) * fs.HEDGE
            periods.append({"date": d, "status": "已完成", "net": float(net)})
        done = np.array([p["net"] for p in periods if p["status"] == "已完成"])
        out[strategy] = {
            "已完成期數": int(len(done)),
            "持有中": int(sum(p["status"] == "持有中" for p in periods)),
            "累計淨報酬": float(np.prod(1 + done) - 1) if len(done) else 0.0,
            "每期平均": float(done.mean()) if len(done) else None,
            "可行機率": fs.boot_p(done) if len(done) >= 10 else None,
            "各期": periods[-24:],
        }
    return out


DIRECTION_FILE = Path("data/direction_today.json")
FEASIBILITY_FILE = Path("data/feasibility.json")
RISK_FEASIBILITY_FILE = Path("data/feasibility_risk.json")
# 大盤方向只顯示回測中最好的模型（2023 起預測準確度優於亂猜的機率約 89%；依預測進出場的可行機率仍只有 15–28%）
BEST_MARKET_MODEL = "邏輯迴歸（全部特徵）"
BIG_UP_BASE = 0.215  # 2010 起 10 日大漲 > +3% 的歷史頻率（與 crates/app/src/evaluate.rs 的 UP_BASE 相同）
C4_CHECK = Path("data/c4_check.json")
C5_CHECK = Path("data/c5_check.json")
DIRECTION_MODEL = Path("data/stock_direction_model.json")
BIG_DOWN_MODEL = Path("data/big_down_model.json")
STOCK_DIR_TODAY = Path("data/stock_direction_today.json")
SAME_BASIS_FILE = Path("data/same_basis.json")


def direction_today(con, raw: pd.DataFrame, sc: pd.DataFrame, ds: str) -> dict:
    """操作建議頁的方向機率：大盤（最佳模型的上漲機率、風險模型的大漲機率）與個股（C4 前 10／後 10，附歷史命中率）。
    照上線結果自動校正（ml/live_calibration.py）：有調整的日子，調整前的數字存在 up_raw／p_raw（預測對帳記成 p_raw）。"""
    import live_calibration as lc
    cal = lc.load()
    out = {"date": ds}
    if DIRECTION_FILE.exists():
        d = json.loads(DIRECTION_FILE.read_text())
        feas = json.loads(FEASIBILITY_FILE.read_text())["market"] if FEASIBILITY_FILE.exists() else {}
        market = {}
        for h, v in d.items():
            m = v.get(BEST_MARKET_MODEL)
            if not isinstance(m, dict):
                continue
            # 依預測進出場（台指期）的歷史可行機率：全期與 2023 起的最小、最大
            fv = [x["可行機率"] for per in ("合計", "2023 起") for k, x in feas.get(h, {}).get(BEST_MARKET_MODEL, {}).get(per, {}).get("交易", {}).items()
                  if "台指期" in k]
            up = float(m["上漲機率"])
            market[h] = {"date": v.get("資料日期"), "model": BEST_MARKET_MODEL, "up": cal.adjust(f"大盤 {h} 日上漲", up), "base": v.get("歷史上漲比例"),
                         "feasibility": [float(min(fv)), float(max(fv))] if fv else [float(m["依預測進出場的可行機率"])] * 2,
                         **({"up_raw": up} if cal.active else {})}
        out["market"] = market
    # 已驗證的大盤 10 日大漲（> +3%）機率：風險模型（每日 risk_predictions）
    row = con.execute("SELECT date, value FROM risk_predictions WHERE scope = 'market' AND metric = 'p_up3_10' "
                      "AND substr(model_version, 1, 9) = 'risk-v1-2' AND date <= ? ORDER BY date DESC, model_version DESC LIMIT 1",
                      (ds,)).fetchone()
    if row:
        rf = json.loads(RISK_FEASIBILITY_FILE.read_text()) if RISK_FEASIBILITY_FILE.exists() else {}
        f = next((v["可行機率"] for k, v in rf.items() if k.startswith("大盤 10 日大漲")), None)
        out["big_up"] = {"date": row[0], "p": cal.adjust("大盤 10 日大漲 > 3%", float(row[1])), "base": BIG_UP_BASE, "feasibility": f,
                         **({"p_raw": float(row[1])} if cal.active else {})}
    # 大跌 < −5%：ml/big_down.py 的模型（事先設定 docs/preregistration/big_down_model.md；檢驗通過才顯示）
    if BIG_DOWN_MODEL.exists():
        bd = json.loads(BIG_DOWN_MODEL.read_text())
        if bd.get("放上頁面"):
            mdl = bd["上線模型"]
            mkt, _, _ = mm.load(mm.DB, 10)
            X = mkt[mdl["features"]].ffill().iloc[-1]
            z = (X.fillna(pd.Series(mdl["mean"], index=mdl["features"])) - np.array(mdl["mean"])) / np.array(mdl["std"])
            p = 1 / (1 + np.exp(-(float(z @ np.array(mdl["coef"])) + mdl["intercept"])))
            out["big_down"] = {"date": str(mkt.index[-1].date()), "p": cal.adjust("大盤 10 日大跌 < −5%", float(p)), "base": bd["大跌比例"],
                               **({"p_raw": float(p)} if cal.active else {}),
                               "feasibility": bd["vs 歷史頻率"]["可行機率"], "feasibility_alt": bd["vs 固定 5%"]["可行機率"],
                               "calib_max": max(b[0] for b in bd["校準"]), "calib_max_actual": max(bd["校準"])[1]}
    # 個股：C4 的選股（營收年增＋外資持股變化），機率 = 2015–2022 同名次的歷史命中率（ml/c4_check.py）
    allowed = allowed_ids(ds)
    pool = sc if allowed is None else sc[sc["stock_id"].isin(allowed)]
    if len(pool) >= 2 * fs.N_SIDE and C4_CHECK.exists():
        c4 = json.loads(C4_CHECK.read_text())
        rates = c4["命中率（2015–2022）"]
        feas = c4["2015–2022（主要檢驗）"]["C4"]["可行機率"]
        lo = feas
        if C5_CHECK.exists():  # 只用當時已有股票期貨的股票（較少倖存者偏差）
            lo = min(feas, json.loads(C5_CHECK.read_text())["當時名單"]["2015–2022（主要檢驗）"]["C4"]["可行機率"])
        x = c1_composite(pool, con, ds, C4_WEIGHTS).sort_values("score", kind="stable")
        grp = lambda r: "1-5" if r <= 5 else "6-10"  # noqa: E731
        longs, shorts = x["stock_id"].tail(fs.N_SIDE)[::-1].tolist(), x["stock_id"].head(fs.N_SIDE).tolist()
        out["stocks"] = {"strategy": "C4", "horizon": hold_to_next_expiry(pd.Timestamp(ds)), "feasibility": [lo, feas], "method": "rank",
                         "long": [{"stock_id": s, "p": rates["long"][grp(r)]} for r, s in enumerate(longs, 1)],
                         "short": [{"stock_id": s, "p": rates["short"][grp(r)]} for r, s in enumerate(shorts, 1)]}
        if DIRECTION_MODEL.exists():
            dm = json.loads(DIRECTION_MODEL.read_text())
            # 每檔各自的機率（ml/stock_direction.py；事先設定 docs/preregistration/stock_direction_model.md）：
            # 整個選股範圍一起排名後算，各分頁共用同一個數字。股票期貨名單（做多／做空）也用這個——2026-12-03 以前
            # 只在股票期貨裡排名，同一檔和其他分頁差一點（一致性檢查發現，使用者決定統一）；範圍外的股票才用只在股票期貨裡排名的
            z = c1_composite(sc, con, ds, C4_WEIGHTS).reset_index(drop=True)
            probs = direction_probs(con, z, ds, dm)
            pc = direction_probs(con, x, ds, dm).set_index("stock_id")
            pc.update(probs.set_index("stock_id"))
            p_rel, p_up = pc["p_rel"].to_dict(), pc["p_up"].to_dict()
            ph = {h: pc[f"p{h}"].to_dict() for h in dm.get("horizons", {})}
            chk = dm["檢驗"]
            out["stocks"]["relative_name"] = dm.get("relative_name", "跑贏大盤")
            out["stocks"]["short_base"] = {h: v["base"] for h, v in dm.get("horizons", {}).items()}
            out["stocks"]["base_beat"] = chk["相對（跑贏大盤）"]["訓練期比例"]
            out["stocks"]["base_up"] = chk["絕對（會漲）"]["訓練期比例"]
            out["stocks"]["up_auc"] = chk["絕對（會漲）"]["AUC"]
            out["stocks"]["up_calibration"] = [[c["預測"], c["實際"]] for c in chk["絕對（會漲）"]["校準"]]
            for side, flip in (("long", False), ("short", True)):
                for it in out["stocks"][side]:
                    it["p_up"] = float(p_up[it["stock_id"]])
                    for h, m in ph.items():  # 5／10 日跑贏（做空那邊為跑輸）
                        it[f"p{h}"] = float(1 - m[it["stock_id"]] if flip else m[it["stock_id"]])
                    if dm.get("相對機率改用模型"):
                        it["p"] = float(1 - p_rel[it["stock_id"]] if flip else p_rel[it["stock_id"]])
            if dm.get("相對機率改用模型"):
                out["stocks"]["method"] = "model"
            # 個股方向型名單：整個選股範圍（不限股票期貨名單）中跑贏大盤機率最高／最低的 10 檔，附預期超額報酬（2023 起同機率組的平均）
            bins = chk["相對（跑贏大盤）"].get("超額報酬依機率分組", [])
            # 分組是照模型原本的機率分的：自動校正過的用調整前的數字查
            excess = lambda p: next((b[2] for b in bins if p <= b[1]), bins[-1][2] if bins else None)  # noqa: E731
            excess_se = lambda p: next((b[3] for b in bins if p <= b[1] and len(b) > 3), None)  # noqa: E731
            praw = lambda r: r.p_rel_raw if cal.active else r.p_rel  # noqa: E731
            probs = probs.sort_values("p_rel", kind="stable")
            mk_item = lambda r, flip: {"stock_id": r.stock_id, "p": float(1 - r.p_rel if flip else r.p_rel), "p_up": float(r.p_up),  # noqa: E731
                                       "excess": excess(praw(r)),
                                       **{f"p{h}": float(1 - getattr(r, f"p{h}") if flip else getattr(r, f"p{h}")) for h in dm.get("horizons", {})}}
            out["stocks"]["model_long"] = [mk_item(r, False) for r in probs.tail(fs.N_SIDE)[::-1].itertuples()]
            out["stocks"]["model_short"] = [mk_item(r, True) for r in probs.head(fs.N_SIDE).itertuples()]
            out["stocks"]["model_pool"] = int(len(probs))
            # 預測對帳用：全部股票的跑贏加權指數機率（不只名單上的前後 10 檔；docs/preregistration/live_review.md 的補充）
            out["stocks"]["model_all"] = [{"stock_id": r.stock_id, "p": float(r.p_rel),
                                           **{f"p{h}": float(getattr(r, f"p{h}")) for h in dm.get("horizons", {})},
                                           **({"p_raw": float(r.p_rel_raw),
                                               **{f"p{h}_raw": float(getattr(r, f"p{h}_raw")) for h in dm.get("horizons", {})}}
                                              if cal.active else {})}
                                          for r in probs.itertuples()]
            # 給 ml/warrants.py 的方向型權證名單用：整個範圍每檔的機率
            STOCK_DIR_TODAY.write_text(json.dumps({"date": ds, "base_beat": out["stocks"]["base_beat"], "stocks": {
                r.stock_id: {"p_rel": float(r.p_rel), "p_up": float(r.p_up), "excess": excess(praw(r)), "excess_se": excess_se(praw(r))}
                for r in probs.itertuples()}},
                ensure_ascii=False, indent=1))
    return out


def direction_probs(con, frame: pd.DataFrame, ds: str, dm: dict) -> pd.DataFrame:
    """個股方向模型（ml/direction_model.py，與訓練相同的算法）：frame 內排名後的
    p_rel（一個月相對機率；集成與校準依檢驗結果）、p_up（上漲機率）、p5／p10（短期相對機率，通過檢驗才有）。"""
    y = frame.reset_index(drop=True).copy()
    y["rev_high_12"] = c6.high_asof(c6.revenue_high(con), pd.Timestamp(ds), y["stock_id"]).reindex(y["stock_id"]).to_numpy()
    y = dmod.add_derived(y)
    spec = lambda m: m if "type" in m else {"type": "logit", "features": dm["features"], **m}  # noqa: E731  舊版設定只有係數
    out = pd.DataFrame({"stock_id": y["stock_id"], "p_rel": dmod.predict(spec(dm["上線模型"]["relative"]), x=y),
                        "p_up": dmod.predict(spec(dm["上線模型"]["absolute"]), x=y)})
    for h, m in dm.get("horizons", {}).items():
        out[f"p{h}"] = dmod.predict(m, x=y)
    # 照上線結果自動校正（ml/live_calibration.py）：跑贏的機會（一個月、5／10 日）；調整前的存在 *_raw（有調整的日子才有）。
    # 上漲機率（p_up）頁面不顯示，不調整
    import live_calibration as lc
    cal = lc.load()
    if cal.active:
        out["p_rel_raw"] = out["p_rel"]
        out["p_rel"] = [cal.adjust(lc.beat_kind(dm.get("relative_name")), v) for v in out["p_rel_raw"]]
        for h in dm.get("horizons", {}):
            out[f"p{h}_raw"] = out[f"p{h}"]
            out[f"p{h}"] = [cal.adjust(lc.beat_kind(None, h), v) for v in out[f"p{h}_raw"]]
    return out


def latest_positions(con, raw: pd.DataFrame, closes: pd.DataFrame) -> dict:
    """各策略最新一次名單（依名次）、預計出場日（約，以平日計）與台指期部位（名目金額倍數，正 = 做多）。"""
    out = {}
    for strategy in STRATEGIES:
        d = con.execute("SELECT MAX(signal_date) FROM paper_signals WHERE strategy = ?", (strategy,)).fetchone()[0]
        if d is None:
            continue
        rows = con.execute("SELECT stock_id, side, hold_days FROM paper_signals WHERE strategy = ? AND signal_date = ? ORDER BY side, rank",
                           (strategy, d)).fetchall()
        L = [s for s, side, _ in rows if side == "long"]
        S = [s for s, side, _ in rows if side == "short"]
        hold = int(rows[0][2])
        # t 日收盤後產生 → t+1 開盤進場 → 持有 hold 個交易日後的開盤出場
        exit_date = str(np.busday_offset(np.datetime64(d), hold + 1, roll="forward", holidays=HOLIDAYS))
        taifex = None
        if strategy == "B":
            taifex = -1.0
        elif strategy == "C2":
            t = pd.Timestamp(d)
            taifex = -hedge_ratio(closes, raw[raw["date"] == t]["stock_id"].tolist(), t, L, S)
        out[strategy] = {"signal_date": d, "hold_days": hold, "exit_date": exit_date, "long": L, "short": S, "taifex": taifex}
        if strategy in LOT_CAPITALS:
            out[strategy]["capital"] = LOT_CAPITALS[strategy]
            out[strategy]["lots"] = {s: n for s, n in con.execute(
                "SELECT stock_id, lots FROM paper_lots WHERE strategy = ? AND signal_date = ?", (strategy, d)).fetchall()}
    return out


def open_pnl(con, raw: pd.DataFrame, dates: np.ndarray, latest: dict) -> None:
    """各策略目前這一期的至今損益（進場日開盤 → 最新收盤），寫進 latest[strategy]["open_pnl"]。

    價格報酬，不含股利與交易成本；B、C2 含台指期對沖（以選股範圍等權重報酬代替台指）。尚未進場時不寫。
    """
    last = pd.Timestamp(dates[-1])
    for strategy, x in latest.items():
        t = pd.Timestamp(x["signal_date"])
        later = dates[dates > np.datetime64(t)]
        if not len(later):
            continue
        entry = pd.Timestamp(later[0])
        uni = raw[raw["date"] == t]["stock_id"].tolist()
        ids = sorted(set(x["long"]) | set(x["short"]) | (set(uni) if x.get("taifex") else set()))
        q = ",".join("?" * len(ids))
        o = dict(con.execute(f"SELECT stock_id, open FROM daily_bars WHERE date = ? AND stock_id IN ({q})", (str(entry.date()), *ids)).fetchall())
        c = dict(con.execute(f"SELECT stock_id, close FROM daily_bars WHERE date = ? AND stock_id IN ({q})", (str(last.date()), *ids)).fetchall())
        ret = {s: c[s] / o[s] - 1 for s in ids if o.get(s) and c.get(s) and o[s] > 0}
        lots, cap = x.get("lots"), x.get("capital")

        def leg(names):
            names = [s for s in names if s in ret]
            if not names:
                return None
            if lots and cap:  # 整數口數：權重 = 口數 × 進場價 × 2,000 ÷ 每邊金額
                return float(sum(lots.get(s, 0) * o[s] * fs.SHARES / cap * ret[s] for s in names))
            return float(np.mean([ret[s] for s in names]))

        L, S = leg(x["long"]), leg(x["short"])
        net = (L or 0.0) - (S or 0.0)
        if x.get("taifex"):
            net += x["taifex"] * float(np.mean([ret[s] for s in uni if s in ret]))
        x["open_pnl"] = {"entry_date": str(entry.date()), "as_of": str(last.date()), "days": int((dates > np.datetime64(t)).sum()),
                         "long": L, "short": S, "net": net}


WEEKLY_DIR = Path("data/weekly")
LOW_FEASIBILITY = 0.6  # 與操作建議頁相同：低於這個值的策略收在最後


def weekly_report(con, as_of: str, meta: dict, latest: dict, ev: dict, direction: dict) -> Path:
    """每週報告（Markdown）：每次執行都覆寫當週的檔案，所以每週最後一個交易日的版本就是該週的完整報告。"""
    d = pd.Timestamp(as_of)
    year, week, _ = d.isocalendar()
    monday = d - pd.Timedelta(days=d.weekday())
    pct = lambda v: "—" if v is None else f"{v:+.2%}"  # noqa: E731
    lines = [f"# 週報 {year} 年第 {week} 週（資料到 {as_of}）", "",
             "模型算出的機率與紙上交易結果，不是投資建議。至今損益為價格報酬，不含股利與交易成本。", ""]
    mk = direction.get("market", {}) if direction else {}
    if mk or (direction or {}).get("big_up"):
        lines += ["## 大盤", ""]
        for h, v in sorted(mk.items(), key=lambda kv: int(kv[0])):
            lines.append(f"- 未來 {h} 日上漲機率 {v['up']:.0%}（可行機率 {v['feasibility'][0]:.0%}–{v['feasibility'][1]:.0%}）")
        bu = direction.get("big_up")
        if bu:
            lines.append(f"- 未來 10 日大漲（> 3%）機率 {bu['p']:.0%}（平常 {bu['base']:.0%}；可行機率 {bu['feasibility']:.0%}）")
        lines.append("")
    feas = lambda k: meta[k].get("same_basis_feasibility", meta[k].get("history_feasibility"))  # noqa: E731
    keys = sorted(latest, key=lambda k: -(feas(k) or 0))
    main = [k for k in keys if (feas(k) or 0) >= LOW_FEASIBILITY and not meta[k].get("retired")]
    lines += ["## 策略（可行機率 ≥ 60%）", "",
              "| 策略 | 同條件可行機率 | 本期至今（多／空／淨） | 進場日 | 預計換股 | 紙上交易 |", "|---|---|---|---|---|---|"]
    for k in main:
        x, op, r = latest[k], latest[k].get("open_pnl"), ev.get(k, {})
        now = "尚未進場" if not op else f"{pct(op['long'])}／{pct(op['short'])}／**{pct(op['net'])}**（{op['days']} 日）"
        paper = f"{r.get('已完成期數', 0)} 期完成，累計 {pct(r.get('累計淨報酬'))}" + (
            f"，可行 {r['可行機率']:.0%}" if r.get("可行機率") is not None else "")
        lines.append(f"| {k} | {feas(k):.0%} | {now} | {op['entry_date'] if op else '—'} | {x['exit_date']} | {paper} |")
    low = [k for k in keys if k not in main]
    if low:
        lines += ["", f"收起的策略（同條件可行機率 < 60% 或紙上交易已淘汰，照常記錄）：{'、'.join(f'{k} {feas(k):.0%}' for k in low)}"]
    new = con.execute("SELECT strategy, MIN(signal_date) FROM paper_signals WHERE signal_date >= ? AND signal_date <= ? GROUP BY strategy",
                      (str(monday.date()), as_of)).fetchall()
    lines += ["", "## 本週新名單", ""]
    lines += [f"- {k}：{dd} 收盤後產生" for k, dd in sorted(new)] or ["- 本週沒有換股"]
    WEEKLY_DIR.mkdir(parents=True, exist_ok=True)
    path = WEEKLY_DIR / f"週報_{year}-W{week:02d}.md"
    path.write_text("\n".join(lines) + "\n")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    raw, feats = s1.load_panel()
    dates = np.array(sorted(raw["date"].unique()))
    con = connect()
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2025-01-01'", con, params=ids)
    px["date"] = pd.to_datetime(px["date"])
    prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))
    closes = px.pivot(index="date", columns="stock_id", values="close").sort_index()
    msgs = [] if args.report else generate(con, raw, feats, dates, prices, closes)
    ev = evaluate(con, raw, dates, prices, closes)
    latest = latest_positions(con, raw, closes)
    open_pnl(con, raw, dates, latest)
    direction = direction_today(con, raw, scores_today(raw, feats), str(pd.Timestamp(dates[-1]).date()))
    # 預測對帳：先補上到期的結果，再記下今天的機率（--report 只對帳不記錄）
    pl.resolve(con, raw)
    if not args.report:
        pl.record(con, direction)
    ledger = pl.summary(con)
    same = json.loads(SAME_BASIS_FILE.read_text())["策略"] if SAME_BASIS_FILE.exists() else {}
    status = retirement(con, ev)
    meta = {k: {"version": v, "description": d, **HISTORY.get(k, {}),
                **({"same_basis_feasibility": same[k]["可行機率"]} if k in same else {}),
                "retired": status[k]["retired"], "retired_reason": status[k]["reason"]} for k, (v, d) in STRATEGIES.items()}
    weekly = weekly_report(con, str(pd.Timestamp(dates[-1]).date()), meta, latest, ev, direction)
    con.close()
    OUT.write_text(json.dumps({"as_of": str(pd.Timestamp(dates[-1]).date()), "today": msgs, "strategies": meta, "direction": direction, "latest": latest,
                               "results": ev, "ledger": ledger}, ensure_ascii=False, indent=1, default=str))
    print(f"# 紙上交易（資料到 {pd.Timestamp(dates[-1]).date()}；股票期貨成本：價差 1 跳動、轉倉價差單）")
    for line in msgs:
        print(f"- {line}")
    for strategy, r in ev.items():
        p = "累積不足 10 期" if r["可行機率"] is None else f"{r['可行機率']:.0%}"
        avg = "-" if r["每期平均"] is None else f"{r['每期平均']:+.2%}"
        print(f"- {strategy}：已完成 {r['已完成期數']} 期、持有中 {r['持有中']} 期，累計 {r['累計淨報酬']:+.2%}，每期平均 {avg}，可行機率 {p}")
    print(f"週報：{weekly}")


if __name__ == "__main__":
    main()

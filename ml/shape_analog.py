"""形狀比對（docs/preregistration/shape_analog.md 第二版通過的候選 B）：把最近 60 個交易日的走勢變成形狀，
在過去的例子裡找「離確認價位差不多遠、形狀最像」的 200 個（離確認價位的權重 ×10），看它們 20 個交易日內確認轉向的比例；
頁面上的「一個月內確認轉向的機會」= 這個比例和「隨機漫步碰到確認價位」的平均。

圖庫（每 5 個交易日一天、結果已知的例子）存在 data/shape_library.pkl，超過 30 天重建一次（約 1 分鐘）。
由 ml/stock_turning.py 每天呼叫；同一組最像的例子也用來畫比較圖與未來 30 個交易日的模擬走勢
（chart()，docs/preregistration/chart_compare.md）。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402

LIB = Path("data/shape_library.pkl")
FEATS = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]
N_SHOW = 8  # 比較圖上畫出的最像例子（docs/preregistration/chart_compare.md）
QS = (0.10, 0.25, 0.50, 0.75, 0.90)
_CACHE: tuple | None = None


def shape_of(c: np.ndarray, sig: float, state: float, confirm: float) -> list[float] | None:
    """今天的形狀（和圖庫相同的算法）：c 是還原價格，confirm 是確認轉向的價位（同單位）。"""
    if len(c) <= sac.LOOK or not np.isfinite(sig) or sig <= 0 or not confirm:
        return None
    m = sig * np.sqrt(20)
    lc = np.log(c)
    k = len(c) - 1
    return list((lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m) + [3.0 * state, float(np.log(confirm / c[k]) / m)]


def library() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """圖庫：形狀、20 個交易日內有沒有確認轉向、20 個交易日後有沒有上漲，
    以及畫比較圖用的資料：哪一檔、哪一天、之後 20 個交易日每天的走勢（÷ 平常的漲跌幅度）。"""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    today = pd.Timestamp.today().normalize()
    if LIB.exists():
        saved = pd.read_pickle(LIB)
        if len(saved) == 5 and saved[4]["fwd"].shape[1] == sac.FWD and (today - saved[0]).days <= 30:
            _CACHE = saved[1:]
            return _CACHE
    df = sac.build()
    known = df[df["y"].notna() & df["up20"].notna()]
    X, y, up = known[FEATS].to_numpy(float), known["y"].to_numpy(float), known["up20"].to_numpy(float)
    # 之後第 1–30 個交易日的走勢；最近的例子第 21–30 天還沒發生，是 NaN
    meta = {"sid": known["sid"].to_numpy(str), "date": known["date"].dt.strftime("%Y-%m-%d").to_numpy(str),
            "fwd": known[[f"f{j}" for j in range(1, sac.FWD + 1)]].to_numpy(np.float32)}
    pd.to_pickle((today, X, y, up, meta), LIB)
    _CACHE = (X, y, up, meta)
    return _CACHE


def predict(shapes: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每個形狀：離確認價位差不多遠、形狀最像的 200 個過去例子裡，
    (20 個交易日內確認轉向的比例, 20 個交易日後上漲的比例——原始比例，要再用 chart_up_down 的曲線校正,
    這 200 個例子在圖庫裡的位置，由最像到最不像)。"""
    X, y, up, _ = library()
    w = np.ones(X.shape[1])
    w[FEATS.index("gap")] = sac.GAP_W  # 和檢驗相同的比對方式（第二版）
    _, ind = NearestNeighbors(n_neighbors=sac.K).fit(X * w).kneighbors(np.asarray(shapes, float) * w)
    return y[ind].mean(axis=1), up[ind].mean(axis=1), ind


def _sig5(v: float) -> float:
    return float(f"{v:.5g}")


def library_info() -> dict:
    """圖庫的大小（頁面說明用）。"""
    _, _, _, meta = library()
    return {"count": int(len(meta["sid"])), "stocks": int(len(set(meta["sid"]))), "from": str(min(meta["date"])), "to": str(max(meta["date"]))}


SCEN = ["一路漲", "先漲後跌", "先跌後漲", "一路跌"]  # 前 15、後 15 個交易日各自的漲跌（ml/chart_compare_check.py）
HALF = 15


def chart(latest: float, move20: float, close: list[float], start: str, nearest: np.ndarray, names: dict,
          curves: dict | None = None) -> dict:
    """一檔股票的比較圖與模擬走勢（docs/preregistration/chart_compare.md）。價格都換算成這檔股票的還原股價：
    過去例子的走勢 ÷ 它當時平常的漲跌幅度 × 這檔股票現在平常的漲跌幅度。
    - close：這檔股票最近 61 個收盤（60 個交易日前到今天）。
    - band：最像的 200 個例子之後第 0–30 個交易日的百分位（200 種可能的走法）。
    - matches：最像的 8 個例子（30 天都已知；同一檔相隔不到 30 天的只取最像的一個），back 是第 −60、−57…−3、0 天，fwd 是第 1–30 天。
    - scenarios：四種走勢各占幾成（原始比例，用 curves 校正後調回 100%），以及每種走勢每天的中間值。"""
    X, _, _, meta = library()

    def to_price(v) -> list[float]:
        return [_sig5(latest * np.exp(float(t) * move20)) for t in v]

    f = meta["fwd"][nearest].astype(float)
    qs = np.nanquantile(f, QS, axis=0)
    band = {f"q{round(q * 100)}": [_sig5(latest)] + to_price(b) for q, b in zip(QS, qs)}
    full = ~np.isnan(f).any(axis=1)
    shown, seen = [], []
    for i in nearest[full]:
        sid, day = str(meta["sid"][i]), pd.Timestamp(meta["date"][i])
        if any(s == sid and abs((day - t).days) < 30 for s, t in seen):
            continue
        seen.append((sid, day))
        shown.append({"stock_id": sid, "name": names.get(sid, ""), "date": str(meta["date"][i]),
                      "back": to_price(list(X[i, :sac.LOOK // sac.STEP]) + [0.0]), "fwd": to_price(meta["fwd"][i])})
        if len(shown) == N_SHOW:
            break
    ff = f[full]
    code = np.where(ff[:, HALF - 1] > 0, 0, 2) + np.where(ff[:, -1] - ff[:, HALF - 1] > 0, 0, 1)
    raw = np.array([(code == s).mean() for s in range(4)])
    cal = raw.copy()
    if curves:
        cal = np.array([np.interp(raw[s], curves[SCEN[s]]["x"], curves[SCEN[s]]["y"]) for s in range(4)])
        cal = cal / cal.sum() if cal.sum() > 0 else raw
    scenarios = [{"name": SCEN[s], "p": float(cal[s]), "p_raw": float(raw[s]), "n": int((code == s).sum()),
                  "path": ([_sig5(latest)] + to_price(np.median(ff[code == s], axis=0))) if (code == s).any() else None}
                 for s in range(4)]
    return {"start": start, "close": [_sig5(v) for v in close], "band": band, "matches": shown, "scenarios": scenarios}

"""形狀比對（docs/preregistration/shape_analog.md 第二版通過的候選 B）：把最近 60 個交易日的走勢變成形狀，
在過去的例子裡找「離確認價位差不多遠、形狀最像」的 200 個（離確認價位的權重 ×10），看它們 20 個交易日內確認轉向的比例；
頁面上的「一個月內確認轉向的機會」= 這個比例和「隨機漫步碰到確認價位」的平均。

圖庫（每 5 個交易日一天、結果已知的例子）存在 data/shape_library.pkl，超過 30 天重建一次（約 1 分鐘）。
由 ml/stock_turning.py 每天呼叫。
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


def shape_of(c: np.ndarray, sig: float, state: float, confirm: float) -> list[float] | None:
    """今天的形狀（和圖庫相同的算法）：c 是還原價格，confirm 是確認轉向的價位（同單位）。"""
    if len(c) <= sac.LOOK or not np.isfinite(sig) or sig <= 0 or not confirm:
        return None
    m = sig * np.sqrt(20)
    lc = np.log(c)
    k = len(c) - 1
    return list((lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m) + [3.0 * state, float(np.log(confirm / c[k]) / m)]


def library() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """圖庫：形狀、20 個交易日內有沒有確認轉向、20 個交易日後有沒有上漲。"""
    today = pd.Timestamp.today().normalize()
    if LIB.exists():
        saved = pd.read_pickle(LIB)
        if len(saved) == 4 and (today - saved[0]).days <= 30:
            return saved[1], saved[2], saved[3]
    df = sac.build()
    known = df[df["y"].notna() & df["up20"].notna()]
    X, y, up = known[FEATS].to_numpy(float), known["y"].to_numpy(float), known["up20"].to_numpy(float)
    pd.to_pickle((today, X, y, up), LIB)
    return X, y, up


def predict(shapes: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """每個形狀：離確認價位差不多遠、形狀最像的 200 個過去例子裡，
    (20 個交易日內確認轉向的比例, 20 個交易日後上漲的比例——原始比例，要再用 chart_up_down 的曲線校正)。"""
    X, y, up = library()
    w = np.ones(X.shape[1])
    w[FEATS.index("gap")] = sac.GAP_W  # 和檢驗相同的比對方式（第二版）
    _, ind = NearestNeighbors(n_neighbors=sac.K).fit(X * w).kneighbors(np.asarray(shapes, float) * w)
    return y[ind].mean(axis=1), up[ind].mean(axis=1)

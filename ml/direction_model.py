"""個股方向模型的共用部分：排名特徵、依設定預測（邏輯迴歸／GBDT／集成）、保序校準。

ml/stock_direction.py（訓練與檢驗）與 ml/paper_trade.py（每天的方向機率）共用，確保兩邊算法相同。
模型設定（spec）是 JSON：
- {"type": "logit", "features": [...], "coef": [...], "intercept": x}
- {"type": "gbdt", "features": [...], "model_file": "data/....pkl"}
- {"type": "ensemble", "members": [spec, ...]}：成員機率的簡單平均
任何一種都可以再帶 "calibration": {"x": [...], "y": [...]}（保序迴歸的節點，線性內插）。
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

C4_PARTS = ("rev_yoy", "foreign_ratio_chg_60")


def add_derived(x: pd.DataFrame) -> pd.DataFrame:
    """衍生特徵：c4 = 營收年增與外資持股 60 日變化排名的平均（C4 的分數）。"""
    x = x.copy()
    if all(f in x for f in C4_PARTS):
        x["c4"] = sum(0.5 * x[f].rank(pct=True).fillna(0.5) for f in C4_PARTS)
    return x


def ranks(x: pd.DataFrame, feats: list[str]) -> np.ndarray:
    """當天樣本內的百分位排名，減 0.5 置中，缺值 = 0。"""
    return np.column_stack([(x[f].rank(pct=True) - 0.5).fillna(0.0).to_numpy() if f in x else np.zeros(len(x)) for f in feats])


@lru_cache(maxsize=8)
def _load(path: str):
    return pickle.loads(Path(path).read_bytes())


def predict_raw(spec: dict, X: dict[str, np.ndarray] | None = None, x: pd.DataFrame | None = None) -> np.ndarray:
    """未校準的機率。X：特徵名稱 → 排名欄（訓練時用）；x：原始欄位（上線時用，內部算排名）。"""
    t = spec["type"]
    if t == "ensemble":
        return np.mean([predict(m, X, x) for m in spec["members"]], axis=0)
    if t == "regime":  # 依市場情境選用（regime：1 = 高波動時期）
        r = X["regime_raw"] if X is not None else x["regime"].to_numpy()
        return np.where(r > 0, predict(spec["high"], X, x), predict(spec["low"], X, x))
    M = np.column_stack([X[f] for f in spec["features"]]) if X is not None else ranks(x, spec["features"])
    if t == "logit":
        return 1 / (1 + np.exp(-(M @ np.array(spec["coef"]) + spec["intercept"])))
    if t == "gbdt":
        model = spec.get("_model") or _load(spec["model_file"])  # 訓練時直接用記憶體中的模型
        return model.predict_proba(M)[:, 1]
    raise ValueError(t)


def calibrate(p: np.ndarray, cal: dict | None) -> np.ndarray:
    return np.interp(p, cal["x"], cal["y"]) if cal else p


def predict(spec: dict, X: dict[str, np.ndarray] | None = None, x: pd.DataFrame | None = None) -> np.ndarray:
    return calibrate(predict_raw(spec, X, x), spec.get("calibration"))

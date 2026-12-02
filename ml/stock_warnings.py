"""個股大漲／大跌預警（事先設定 docs/preregistration/stock_warnings_state.md 第 1 項）。

標籤：未來 20 個交易日內任一天收盤 ≥ +1.5（大漲）或 ≤ −1.5（大跌）個 20 日合理波動。
檢驗：2016–2020 訓練、2021 起檢驗；通過的預警存下上線模型，由 ml/stock_turning.py 每天套用。

用法：ml/.venv/bin/python ml/stock_warnings.py [--if-stale]
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import free_turning as ft  # noqa: E402
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import model_history as mh  # noqa: E402
import stock_model as s1  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/stock_warnings.json")
STOCK_FEATS = tp.PATTERN + tp.VOLM + ["state"]


def features(x: pd.DataFrame, mkt: pd.DataFrame) -> pd.DataFrame:
    R = ft.date_rank(x, ft.FLOWS).add_prefix("rk_")
    return pd.concat([x[STOCK_FEATS], R, mkt.reindex(x["date"]).set_axis(x.index)], axis=1)


def month_boot(diff: pd.Series, dates: pd.Series) -> float:
    return ft.boot_mean(diff.groupby(dates.dt.to_period("M")).mean().to_numpy())


def calib(p: np.ndarray, y: np.ndarray) -> list:
    q = pd.qcut(p, 5, labels=False, duplicates="drop")
    return [[float(p[q == k].mean()), float(y[q == k].mean()), int((q == k).sum())] for k in sorted(set(q))]


def main() -> None:
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    x = ft.build()
    raw, _ = s1.load_panel()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    x = ft.forward(x, np.array(sorted(raw["date"].unique())), con)
    con.close()
    x = x[x["date"] >= ft.TRAIN0].dropna(subset=STOCK_FEATS).reset_index(drop=True)
    mkt = mm.load(mm.DB, 10)[0][tp.WARN_FEATS].ffill()
    F = features(x, mkt)
    rep, specs, probs = {}, {}, {}
    for side, col in (("大漲", "up20"), ("大跌", "dn20")):
        y = x[col]
        tr = (x["date"] < ft.SPLIT - pd.Timedelta(days=30)) & y.notna()
        te = (x["date"] >= ft.SPLIT) & y.notna()
        m = ft.fit_lr(F[tr], y[tr])
        p = ft.pred_lr(m, F[te])
        base = float(y[tr].mean())
        yy = y[te].to_numpy()
        d = pd.Series((base - yy) ** 2 - (p - yy) ** 2, index=x.index[te])
        cal = calib(p, yy)
        from sklearn.metrics import roc_auc_score
        r = {"訓練／檢驗筆數": [int(tr.sum()), int(te.sum())], "平常比例（訓練期）": base, "實際比例（檢驗期）": float(yy.mean()),
             "AUC": float(roc_auc_score(yy, p)), "Brier 模型": float(np.mean((p - yy) ** 2)), "Brier 歷史頻率": float(np.mean((base - yy) ** 2)),
             "P(比歷史頻率準)": month_boot(d, x.loc[te, "date"]), "校準": cal, "校準 ±5 點": all(abs(a - b) <= 0.05 for a, b, _ in cal)}
        r["採用"] = bool(r["P(比歷史頻率準)"] >= 0.8 and r["校準 ±5 點"])
        rep[side] = r
        probs[side] = pd.Series(p, index=x.index[te])
        # 上線模型：全部已知標籤
        mk_ = ft.fit_lr(F[y.notna()], y[y.notna()])
        specs[side] = {"features": list(F.columns), "coef": list(map(float, mk_[0].coef_[0])), "intercept": float(mk_[0].intercept_[0]),
                       "mean": list(map(float, mk_[1])), "std": list(map(float, mk_[2])), "base": float(y[y.notna()].mean())}
    # 轉折線索（次要）
    te = x["date"] >= ft.SPLIT
    t = x.loc[te, ["date", "state", "fex20"]].copy()
    t["p_up"], t["p_dn"] = probs["大漲"].reindex(t.index), probs["大跌"].reindex(t.index)
    t = t.dropna(subset=["fex20", "p_up", "p_dn"])
    clues = {}
    for nm, sub, flag, sign in (("轉多線索（空頭中大漲機率 ≥ 2 倍）", t[t["state"] < 0], "p_up", 1),
                                ("轉空線索（多頭中大跌機率 ≥ 2 倍）", t[t["state"] > 0], "p_dn", -1)):
        b = rep["大漲" if flag == "p_up" else "大跌"]["平常比例（訓練期）"]
        hit = sub[flag] >= 2 * b
        diff = (sub[hit].groupby("date")["fex20"].mean() - sub[~hit].groupby("date")["fex20"].mean()).dropna()
        months = diff.groupby(pd.to_datetime(diff.index).to_period("M")).mean()
        clues[nm] = {"符合的股票日": int(hit.sum()), "其他": int((~hit).sum()), "月平均差": float(months.mean()),
                     "P(方向正確)": ft.boot_mean((sign * months).to_numpy())}
        clues[nm]["成立"] = bool(clues[nm]["P(方向正確)"] >= 0.8)
    rep["轉折線索"] = clues
    out = {"trained_on": str(pd.Timestamp.today().date()), "檢驗": rep, "上線模型": specs}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    mh.record("個股大漲大跌預警", rep["大漲"]["採用"] or rep["大跌"]["採用"],
              {"大漲": rep["大漲"]["P(比歷史頻率準)"], "大跌": rep["大跌"]["P(比歷史頻率準)"]})
    for side in ("大漲", "大跌"):
        r = rep[side]
        print(f"{side}：平常 {r['平常比例（訓練期）']:.1%}／實際 {r['實際比例（檢驗期）']:.1%}，AUC {r['AUC']:.3f}，Brier {r['Brier 模型']:.4f} vs {r['Brier 歷史頻率']:.4f}，"
              f"P {r['P(比歷史頻率準)']:.0%}，校準 {'、'.join(f'{a:.0%}→{b:.0%}' for a, b, _ in r['校準'])}｜{'採用' if r['採用'] else '不採用'}")
    for nm, c in clues.items():
        print(f"{nm}：{c['符合的股票日']:,} vs {c['其他']:,}，月平均差 {c['月平均差']:+.2%}，P {c['P(方向正確)']:.0%}｜{'成立' if c['成立'] else '不成立'}")


if __name__ == "__main__":
    main()

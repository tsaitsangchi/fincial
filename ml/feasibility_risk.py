"""風險模型的「可行機率」：模型比簡單方法好的機率（用 risk-v1-walkforward 的樣本外預測）。

- 大盤 20 日波動：每期（不重疊 20 日）log 誤差平方，模型 vs 過去 20 日波動
- 大盤 10 日大漲／大跌機率：每期（不重疊 10 日）Brier，模型 vs 歷史頻率
- 個股 20 日波動：每期（不重疊 20 日）橫斷面 Spearman，模型 vs 過去 60 日波動
- 個股極端漲跌：每期 Brier，模型 vs 基準 10%
機率以 bootstrap 估計「模型平均較好」的機率。

用法：ml/.venv/bin/python ml/feasibility_risk.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

import market_risk as mr
import stock_model as s1
import stock_risk as sr

RNG = np.random.default_rng(0)
B = 2000
OUT = Path("data/feasibility_risk.json")
VERSION = "risk-v1-walkforward"


def boot(x: np.ndarray) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    draws = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float(x.mean()), float((draws > 0).mean())


def preds(scope: str) -> pd.DataFrame:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    d = pd.read_sql("SELECT date, id, metric, value FROM risk_predictions WHERE model_version = ? AND scope = ?", con, params=(VERSION, scope))
    con.close()
    d["date"] = pd.to_datetime(d["date"])
    return d.pivot_table(index=["date", "id"], columns="metric", values="value").reset_index()


def main() -> None:
    out = {}
    m = preds("market").set_index("date")
    mdf = mr.load()
    m = m.join(mdf[["future_vol", "fwd_10"]], how="inner")
    v = m.dropna(subset=["future_vol", "pred_vol_20", "past_vol_20"]).iloc[::20]
    diff = (np.log(v["past_vol_20"]) - np.log(v["future_vol"])) ** 2 - (np.log(v["pred_vol_20"]) - np.log(v["future_vol"])) ** 2
    out["大盤 20 日波動（模型 vs 過去 20 日波動）"] = dict(zip(("平均改善", "可行機率"), boot(diff.to_numpy())))
    t = m.dropna(subset=["fwd_10"]).iloc[::10]
    for name, col, event, base in (("大漲 > +3%", "p_up3_10", t["fwd_10"] > 0.03, 0.215), ("大跌 < −5%", "p_down5_10", t["fwd_10"] < -0.05, 0.05)):
        y = event.astype(float).to_numpy()
        d = (base - y) ** 2 - (t[col].to_numpy() - y) ** 2
        out[f"大盤 10 日{name}機率（模型 vs 歷史頻率）"] = dict(zip(("平均改善", "可行機率"), boot(d)))

    s = preds("stock").rename(columns={"id": "stock_id"})
    raw, _ = s1.load_panel()
    real = sr.build(raw)[["date", "stock_id", "future_vol", "extreme"]]
    s = s.merge(real, on=["date", "stock_id"], how="inner").dropna(subset=["future_vol"])
    dates = sorted(s["date"].unique())[::20]
    g = s[s["date"].isin(dates)].groupby("date")
    sp = g.apply(lambda x: x["pred_vol_20"].corr(x["future_vol"], method="spearman") - x["vol_60"].corr(x["future_vol"], method="spearman"), include_groups=False)
    out["個股 20 日波動排序（模型 vs 過去 60 日波動）"] = dict(zip(("平均改善", "可行機率"), boot(sp.to_numpy())))
    e = s[s["date"].isin(dates)].dropna(subset=["extreme", "p_extreme_20"])
    be = e.groupby("date").apply(lambda x: ((0.1 - x["extreme"]) ** 2 - (x["p_extreme_20"] - x["extreme"]) ** 2).mean(), include_groups=False)
    out["個股極端漲跌機率（模型 vs 基準 10%）"] = dict(zip(("平均改善", "可行機率"), boot(be.to_numpy())))

    for k, r in out.items():
        print(f"{k}：可行機率 {r['可行機率']:.0%}（平均改善 {r['平均改善']:+.4f}）")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

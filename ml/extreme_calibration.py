"""極端值的處理（事先設定 docs/preregistration/weights_regime_calibration.md 第 5 項）。

大盤的三個機率（10 日大跌 < −5%、20 日內跌 ≥ 8%、20 日內漲 ≥ 8%）：重算逐年 walk-forward 的樣本外預測，
再用逐年擴張的保序校準（y 年以前的樣本外預測擬合，套到 y 年），比較 2016 起校準前後的 Brier。
通過的機率存下校準曲線（全部樣本外預測擬合），供 ml/paper_trade.py 與 ml/turning_points.py 使用。

用法：ml/.venv/bin/python ml/extreme_calibration.py [--if-stale]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, "ml")
import big_down as bd  # noqa: E402
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import model_history as mh  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/extreme_calibration.json")
EVAL_FROM = 2016


def big_down_oos() -> tuple[pd.Series, pd.Series]:
    """與 ml/big_down.py 相同的逐年 walk-forward（樣本外 2012 起）。"""
    d = bd.data()
    lab = d.dropna(subset=["y"])
    preds = []
    for year in range(2012, int(d.index.year.max()) + 1):
        test = d[d.index.year == year]
        train = lab[lab.index < pd.Timestamp(f"{year}-01-01")].iloc[:-bd.H]
        model, mu, sd = bd.fit(train)
        preds.append(pd.Series(bd.predict(model, mu, sd, test), index=test.index))
    return pd.concat(preds).reindex(d.index), d["y"]


def warnings_oos() -> dict:
    tx, _, _ = tp.load()
    c = tx["close"]
    m, _, _ = mm.load(mm.DB, 10)
    W = m.reindex(c.index)[tp.WARN_FEATS]
    y_dn = (tp.fwd_min(c, 20) <= -0.08).where(tp.fwd_min(c, 20).notna())
    y_up = (tp.fwd_max(c, 20) >= 0.08).where(tp.fwd_max(c, 20).notna())
    tp.OOS = 2012
    out = {}
    for name, y in (("20 日內跌 ≥ 8%", y_dn), ("20 日內漲 ≥ 8%", y_up)):
        p, _ = tp.walk_forward(W, y, None, horizon=20)
        out[name] = (p, y)
    return out


def iso_fit(p: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    return IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(p, y)


def expanding(p: pd.Series, y: pd.Series, h: int) -> pd.Series:
    """逐年擴張：y 年的預測用 y 年以前（且標籤已知）的樣本外預測擬合的校準曲線。"""
    ok = p.notna() & y.notna()
    cal = pd.Series(np.nan, index=p.index)
    for year in range(EVAL_FROM, p.index.year.max() + 1):
        cut = pd.Timestamp(f"{year}-01-01")
        prior = p.index[p.index < cut]
        tr = ok & (p.index < cut) & (p.index <= prior[-1 - h])
        te = p.notna() & (p.index >= cut) & (p.index < pd.Timestamp(f"{year + 1}-01-01"))
        if tr.sum() < 200 or te.sum() == 0:
            continue
        cal[te] = iso_fit(p[tr].to_numpy(), y[tr].to_numpy()).predict(p[te].to_numpy())
    return cal


def main() -> None:
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    series = {"10 日大跌 < −5%": (*big_down_oos(), 10)}
    for k, (p, y) in warnings_oos().items():
        series[k] = (p, y, 20)
    rep = {"trained_on": str(pd.Timestamp.today().date())}
    for name, (p, y, h) in series.items():
        cal = expanding(p, y, h)
        t = pd.DataFrame({"p": p, "c": cal, "y": y}).dropna()
        t = t[t.index.year >= EVAL_FROM].iloc[::h]
        d = (t["p"] - t["y"]) ** 2 - (t["c"] - t["y"]) ** 2
        ok = p.notna() & y.notna()
        live = iso_fit(p[ok].to_numpy(), y[ok].to_numpy())
        top = t["p"] >= t["p"].quantile(0.9)
        r = {"期數": int(len(t)), "Brier 校準前": float(((t["p"] - t["y"]) ** 2).mean()), "Brier 校準後": float(((t["c"] - t["y"]) ** 2).mean()),
             "P(校準後較準)": fs.boot_p(d.to_numpy()), "實際比例": float(t["y"].mean()),
             "最高 10% 預測：校準前平均": float(t.loc[top, "p"].mean()), "校準後平均": float(t.loc[top, "c"].mean()), "實際": float(t.loc[top, "y"].mean()),
             "curve": {"x": list(map(float, live.X_thresholds_)), "y": list(map(float, live.y_thresholds_))}}
        r["採用"] = bool(r["P(校準後較準)"] >= 0.7)
        rep[name] = r
        print(f"{name}：{r['期數']} 期，Brier {r['Brier 校準前']:.4f} → {r['Brier 校準後']:.4f}，P {r['P(校準後較準)']:.0%}；"
              f"最高 10% 預測 {r['最高 10% 預測：校準前平均']:.1%} → {r['校準後平均']:.1%}（實際 {r['實際']:.1%}）｜{'採用' if r['採用'] else '不採用'}")
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    mh.record("大盤機率校準", any(v["採用"] for k, v in rep.items() if isinstance(v, dict)),
              {k: v["P(校準後較準)"] for k, v in rep.items() if isinstance(v, dict)})


if __name__ == "__main__":
    main()

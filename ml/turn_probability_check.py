"""未來一個月的轉向與大漲大跌機率：歷史校準檢驗（事先設定 docs/preregistration/turn_probability.md）。

三個機率都用「隨機漫步碰到某個價位」的機率：2 ×（1 − Φ(g ÷ σ)），σ = 風險模型的 20 日漲跌幅度預測（樣本外）換算成 20 天。
1. 一個月內確認轉向（個股：門檻 max(10%, 2 × 20 日合理波動)；大盤：20% 波段）
2. 一個月內大漲超過 10%（任何一天收盤 ≥ +10%）
3. 一個月內大跌超過 10%（任何一天收盤 ≤ −10%）
結果與校準曲線寫入 data/turn_probability_check.json（每日的 ml/stock_turning.py、ml/turning_points.py 讀取）。

用法：ml/.venv/bin/python ml/turn_probability_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/turn_probability_check.json")
H = 20
SCALE = np.sqrt(H / 252)
EVAL_FROM, BASE_FROM, BASE_TO, CAL_TO = "2016-01-01", "2012-01-01", "2015-12-31", "2020-12-31"
NAMES = {"turn": "一個月內確認轉向", "up10": "一個月內大漲超過 10%", "dn10": "一個月內大跌超過 10%"}


def hit_prob(g: np.ndarray, vol: np.ndarray) -> np.ndarray:
    """隨機漫步在 20 個交易日內碰到距離 g（對數）的機率。"""
    s = vol * SCALE
    return np.clip(2 * (1 - norm.cdf(np.abs(g) / s)), 0, 1)


def track(c: np.ndarray, th: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """同 ml/stock_turning.zigzag_var 的轉折規則；另外回傳每天的「確認轉向的價位」。"""
    n = len(c)
    state, confirm = np.empty(n), np.empty(n)
    mode, e = "up", c[0]
    for k in range(n):
        v, t = c[k], th[k]
        if mode == "up":
            if v > e:
                e = v
            elif v <= e * (1 - t):
                mode, e = "down", v
        else:
            if v < e:
                e = v
            elif v >= e * (1 + t):
                mode, e = "up", v
        state[k] = 1 if mode == "up" else -1
        confirm[k] = e * (1 - t) if mode == "up" else e * (1 + t)
    return state, confirm


def outcomes(c: np.ndarray, state: np.ndarray) -> dict[str, np.ndarray]:
    """未來 20 個交易日內：趨勢改變、收盤曾 ≥ +10%、曾 ≤ −10%（不足 20 天的為 NaN）。"""
    n = len(c)
    turn, up, dn = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for k in range(n - H):
        fut = slice(k + 1, k + 1 + H)
        turn[k] = float((state[fut] != state[k]).any())
        up[k] = float(c[fut].max() / c[k] - 1 >= 0.10)
        dn[k] = float(c[fut].min() / c[k] - 1 <= -0.10)
    return {"turn": turn, "up10": up, "dn10": dn}


def calib(p: np.ndarray, y: np.ndarray) -> list:
    q = pd.qcut(p, 5, labels=False, duplicates="drop")
    return [[float(p[q == k].mean()), float(y[q == k].mean()), int((q == k).sum())] for k in sorted(set(q))]


def month_boot(diff: pd.Series) -> float:
    m = diff.groupby(diff.index.to_period("M")).mean().to_numpy()
    rng = np.random.default_rng(20261202)
    return float((np.array([rng.choice(m, len(m)).mean() for _ in range(5000)]) > 0).mean())


def judge(df: pd.DataFrame) -> dict:
    """df：index 為日期，欄位 p（預測）、y（實際）。依事先設定判定。"""
    base = float(df.loc[BASE_FROM:BASE_TO, "y"].mean())
    ev = df.loc[EVAL_FROM:].dropna(subset=["p", "y"])
    p, y = ev["p"].to_numpy(), ev["y"].to_numpy()
    cal = calib(p, y)
    cal_ok = all(abs(a - b) <= 0.05 for a, b, _ in cal)
    diff = pd.Series((base - y) ** 2 - (p - y) ** 2, index=ev.index)
    pb = month_boot(diff)
    r = {"樣本數": int(len(ev)), "平常比例（2012–2015）": base, "實際比例": float(y.mean()), "平均預測": float(p.mean()),
         "校準": cal, "校準 ±5 點": cal_ok, "Brier 模型": float(np.mean((p - y) ** 2)), "Brier 平常": float(np.mean((base - y) ** 2)),
         "P(比平常準)": pb, "curve": None}
    if cal_ok and pb >= 0.8:
        r["判定"] = "有歷史驗證"
        return r
    tr = ev.loc[:CAL_TO]
    te = ev.loc[pd.Timestamp(CAL_TO) + pd.Timedelta(days=1):]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(tr["p"].to_numpy(), tr["y"].to_numpy())
    pc, yt = iso.predict(te["p"].to_numpy()), te["y"].to_numpy()
    cal2 = calib(pc, yt)
    pb2 = month_boot(pd.Series((base - yt) ** 2 - (pc - yt) ** 2, index=te.index))
    r.update({"校準後（2021 起）": cal2, "校準後 ±5 點": all(abs(a - b) <= 0.05 for a, b, _ in cal2), "校準後 P(比平常準)": pb2})
    if r["校準後 ±5 點"] and pb2 >= 0.8:
        full = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)  # 上線用：全部樣本外資料擬合
        r["curve"] = {"x": list(map(float, full.X_thresholds_)), "y": list(map(float, full.y_thresholds_))}
        r["判定"] = "有歷史驗證（已校準）"
    else:
        r["判定"] = "僅供參考"
    return r


def main() -> None:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    vol = pd.read_sql("SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' "
                      "AND metric = 'pred_vol_20'", con, parse_dates=["date"]).pivot(index="date", columns="id", values="value")
    mvol = pd.read_sql("SELECT date, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'market' "
                       "AND metric = 'pred_vol_20'", con, parse_dates=["date"]).set_index("date")["value"]
    raw, _ = s1.load_panel()
    member = set(zip(raw["date"], raw["stock_id"]))
    rows = []
    for sid in sorted(raw["stock_id"].unique()):
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        c = b["close"].to_numpy(float)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state, confirm = track(c, th)
        y = outcomes(c, state)
        v = vol[sid].reindex(b.index).to_numpy() if sid in vol.columns else np.full(len(c), np.nan)
        keep = np.array([(dt, sid) in member for dt in b.index]) & (b.index >= pd.Timestamp(BASE_FROM))
        df = pd.DataFrame({"date": b.index, "turn_p": hit_prob(np.log(confirm / c), v), "up10_p": hit_prob(np.full(len(c), np.log(1.1)), v),
                           "dn10_p": hit_prob(np.full(len(c), np.log(0.9)), v), **{f"{k}_y": y[k] for k in y}})
        rows.append(df[keep])
    con.close()
    allx = pd.concat(rows).set_index("date").sort_index()
    rep = {"run_on": str(pd.Timestamp.today().date()), "stock": {}, "market": {}}
    for k in NAMES:
        rep["stock"][k] = judge(allx.rename(columns={f"{k}_p": "p", f"{k}_y": "y"})[["p", "y"]])
    # 大盤：20% 波段
    tx, _, _ = tp.load()
    c = tx["close"].to_numpy(float)
    state, confirm = track(c, np.full(len(c), 0.20))
    y = outcomes(c, state)
    v = mvol.reindex(tx.index).to_numpy()
    mk = pd.DataFrame({"turn_p": hit_prob(np.log(confirm / c), v), "up10_p": hit_prob(np.full(len(c), np.log(1.1)), v),
                       "dn10_p": hit_prob(np.full(len(c), np.log(0.9)), v), **{f"{k}_y": y[k] for k in y}}, index=tx.index)
    for k in NAMES:
        rep["market"][k] = judge(mk.rename(columns={f"{k}_p": "p", f"{k}_y": "y"})[["p", "y"]])
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for scope, title in (("stock", "個股"), ("market", "大盤")):
        for k, name in NAMES.items():
            r = rep[scope][k]
            cal = "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in r["校準"])
            extra = "" if "校準後（2021 起）" not in r else ("；校準後（2021 起）：" + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in r["校準後（2021 起）"])
                                                             + f"，P {r['校準後 P(比平常準)']:.0%}")
            print(f"{title}・{name}：{r['樣本數']:,} 筆；平常 {r['平常比例（2012–2015）']:.1%}、實際 {r['實際比例']:.1%}、平均預測 {r['平均預測']:.1%}；"
                  f"校準 {cal}；P(比平常準) {r['P(比平常準)']:.0%}{extra}｜{r['判定']}")


if __name__ == "__main__":
    main()

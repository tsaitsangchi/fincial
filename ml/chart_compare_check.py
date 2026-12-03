"""線圖比對的比較圖與模擬走勢（事先設定 docs/preregistration/chart_compare.md，含 30 日的補充）。

比對同形狀比對第二版（ml/shape_analog_check.py）；每一年只用結果在該年 1 月 1 日以前就已知的例子當圖庫
（20 日：該年 1 月 1 日 30 天以前；30 日：50 天以前）。檢驗看 2021 年起：
- 範圍（20、30 日）：涵蓋率中間一半 45–55%、八成 75–85%，依寬度分 5 組也都要在區間內；
  區間分數比風險模型的範圍（常態、以現在價格為中心）好，月份 bootstrap P ≥ 80%。
- 四種走勢（依前 15、後 15 個交易日的漲跌）：原始比例用 2016–2020 的保序校準校正、加起來調回 100%；
  每種走勢分 5 組差距 ≤ 5 個百分點，Brier 相加比 2016–2020 的平常比例低，P ≥ 80%。
結果與上線用的校準曲線寫入 data/chart_compare_check.json（ml/stock_turning.py 每天讀取）。

用法：ml/.venv/bin/python ml/chart_compare_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402
import turn_probability_check as tpc  # noqa: E402

OUT = Path("data/chart_compare_check.json")
TEST_FROM = pd.Timestamp("2021-01-01")
CAL_TO = pd.Timestamp("2020-12-31")
# 範圍：(下緣百分位, 上緣百分位, α, 要求的涵蓋率區間)
BANDS = {"中間一半": ("q25", "q75", 0.5, (0.45, 0.55)), "八成": ("q10", "q90", 0.2, (0.75, 0.85))}
CUT = {20: 30, 30: 50}  # 圖庫只用該年 1 月 1 日幾天以前的例子（結果在年初以前就已知）
HALF = 15
SCEN = ["一路漲", "先漲後跌", "先跌後漲", "一路跌"]  # 前 15 個交易日漲／跌 × 後 15 個交易日漲／跌


def scenario(f15: np.ndarray, f30: np.ndarray) -> np.ndarray:
    """0 一路漲、1 先漲後跌、2 先跌後漲、3 一路跌（那一段結束比開始高才算漲）。"""
    return np.where(f15 > 0, 0, 2) + np.where(f30 - f15 > 0, 0, 1)


def iscore(lo: np.ndarray, hi: np.ndarray, y: np.ndarray, a: float) -> np.ndarray:
    """區間分數：範圍越窄越好，實際落在範圍外要扣分。"""
    return (hi - lo) + (2 / a) * np.clip(lo - y, 0, None) + (2 / a) * np.clip(y - hi, 0, None)


def coverage(p: pd.DataFrame, col: str) -> dict:
    return {name: float(((p[col] >= p[lo]) & (p[col] <= p[hi])).mean()) for name, (lo, hi, _, _) in BANDS.items()}


def binned_iso(raw: np.ndarray, y: np.ndarray) -> IsotonicRegression:
    """依原始比例分 20 組取平均後做保序校準（兩端例子太少時不會跳到 0% 或 100%；同 chart_up_down_check.py）。"""
    g = pd.DataFrame({"raw": raw, "y": y, "b": pd.qcut(raw, 20, labels=False, duplicates="drop")}).groupby("b")
    t = g.agg(raw=("raw", "mean"), y=("y", "mean"), n=("y", "size"))
    return IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(t["raw"], t["y"], sample_weight=t["n"])


def range_check(p: pd.DataFrame, h: int) -> dict:
    col = f"f{h}"
    te, early = p.loc[TEST_FROM:], p.loc[:CAL_TO]
    cov = coverage(te, col)
    width = pd.qcut(te["q75"] - te["q25"], 5, labels=False, duplicates="drop")
    groups = [{"寬度（平常漲跌幅度的倍數）": float((te["q75"] - te["q25"])[width == k].mean()), **coverage(te[width == k], col),
               "筆數": int((width == k).sum())} for k in sorted(set(width))]
    ok1 = all(BANDS[n][3][0] <= v <= BANDS[n][3][1] for g in [cov, *groups] for n, v in g.items() if n in BANDS)
    both = te[te["v20"].notna()]
    m, y = both["m"].to_numpy(), (both[col] * both["m"]).to_numpy()
    s_shape, s_risk, risk_cov = np.zeros(len(both)), np.zeros(len(both)), {}
    for name, (lo, hi, a, _) in BANDS.items():
        half = norm.ppf(1 - a / 2) * (both["v20"] * np.sqrt(h / 20) * both["m"]).to_numpy()
        s_shape += iscore(both[lo].to_numpy() * m, both[hi].to_numpy() * m, y, a)
        s_risk += iscore(-half, half, y, a)
        risk_cov[name] = float(((y >= -half) & (y <= half)).mean())
    pb = tpc.month_boot(pd.Series(s_risk - s_shape, index=both.index))
    return {"樣本數（2021 起）": int(len(te)), "1 涵蓋率（2021 起）": cov, "1 依寬度分 5 組": groups, "通過 1": bool(ok1),
            "2 區間分數（2021 起，兩邊都有的日子）": {"筆數": int(len(both)), "形狀比對": float(s_shape.mean()), "風險模型": float(s_risk.mean()),
                                          "P(形狀比對較好)": pb, "風險模型範圍的涵蓋率": risk_cov},
            "通過 2": bool(pb >= 0.8), "涵蓋率（2016–2020，描述）": coverage(early, col),
            "各年涵蓋率（描述）": {str(yr): coverage(g, col) for yr, g in p.groupby(p.index.year)},
            "判定": "有歷史驗證" if ok1 and pb >= 0.8 else "僅供參考"}


def main() -> None:
    df = sac.build()
    feats = [c for c in df.columns if c.startswith("x")] + ["trend", "gap"]
    rep = {"run_on": str(pd.Timestamp.today().date())}
    for h in (20, 30):
        col, parts = f"f{h}", []
        known = df[col].notna()
        for year in sac.YEARS:
            start = pd.Timestamp(f"{year}-01-01")
            lib = df[(df["date"] < start - pd.Timedelta(days=CUT[h])) & known]
            q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01")) & known]
            if len(lib) < sac.K * 5 or q.empty:
                continue
            _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
            out = pd.DataFrame(np.quantile(lib[col].to_numpy()[ind], [0.10, 0.25, 0.50, 0.75, 0.90], axis=1).T,
                               columns=["q10", "q25", "q50", "q75", "q90"], index=q.index)
            if h == 30:  # 四種走勢的原始比例
                code = scenario(lib[f"f{HALF}"].to_numpy(), lib["f30"].to_numpy())[ind]
                for s in range(4):
                    out[f"raw{s}"] = (code == s).mean(axis=1)
            parts.append(out)
            print(f"{h} 日｜{year}：圖庫 {len(lib):,}，預測 {len(q):,}", flush=True)
        p = df.join(pd.concat(parts), how="inner").set_index("date").sort_index()
        rep[f"{h} 日範圍"] = range_check(p, h)
        if h == 30:
            rep["四種走勢"] = scenario_check(p)
    rep["判定"] = rep["30 日範圍"]["判定"]  # 圖畫到第 30 個交易日，範圍的標示依 30 日的檢驗
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    pct = lambda d: "、".join(f"{k} {v:.0%}" for k, v in d.items() if k in BANDS)  # noqa: E731
    for h in (20, 30):
        r = rep[f"{h} 日範圍"]
        r2 = r["2 區間分數（2021 起，兩邊都有的日子）"]
        print(f"== {h} 日範圍：涵蓋率 {pct(r['1 涵蓋率（2021 起）'])}（2016–2020：{pct(r['涵蓋率（2016–2020，描述）'])}）；"
              + "依寬度：" + "｜".join(pct(g) for g in r["1 依寬度分 5 組"]))
        print(f"   區間分數 {r2['形狀比對']:.4f} vs 風險模型 {r2['風險模型']:.4f}，P {r2['P(形狀比對較好)']:.0%}；"
              f"通過 1：{'是' if r['通過 1'] else '否'}、通過 2：{'是' if r['通過 2'] else '否'} → {r['判定']}")
    s = rep["四種走勢"]
    print("== 四種走勢：平常比例 " + "、".join(f"{k} {v:.0%}" for k, v in s["平常比例（2016–2020）"].items())
          + "；2021 起實際 " + "、".join(f"{k} {v:.0%}" for k, v in s["實際比例（2021 起）"].items()))
    for k in SCEN:
        print(f"   {k}：校正後 " + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in s["校準（校正後，2021 起）"][k])
              + "｜原始 " + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in s["校準（原始，2021 起，描述）"][k]))
    print(f"   Brier 相加 {s['Brier 校正後']:.4f} vs 平常 {s['Brier 平常']:.4f}，P {s['P(比平常準)']:.0%}；"
          f"校準 {'通過' if s['校準 ±5 點'] else '沒通過'} → {s['判定']}；上線曲線範圍：" +
          "、".join(f"{k} {min(v['y']):.0%}–{max(v['y']):.0%}" for k, v in s["curves"].items()))


def scenario_check(p: pd.DataFrame) -> dict:
    p = p.dropna(subset=["f30", f"f{HALF}"])
    actual = scenario(p[f"f{HALF}"].to_numpy(), p["f30"].to_numpy())
    Y = np.stack([(actual == s).astype(float) for s in range(4)], axis=1)
    raw = p[[f"raw{s}" for s in range(4)]].to_numpy()
    tr, te = (p.index <= CAL_TO), (p.index >= TEST_FROM)
    cal = np.stack([binned_iso(raw[tr, s], Y[tr, s]).predict(raw[te, s]) for s in range(4)], axis=1)
    cal = cal / cal.sum(axis=1, keepdims=True)
    base = Y[tr].mean(axis=0)
    yt = Y[te]
    calib = {SCEN[s]: tpc.calib(cal[:, s], yt[:, s]) for s in range(4)}
    calib_raw = {SCEN[s]: tpc.calib(raw[te, s], yt[:, s]) for s in range(4)}
    ok_cal = all(abs(a - b) <= 0.05 for v in calib.values() for a, b, _ in v)
    b_model, b_base = ((cal - yt) ** 2).sum(axis=1), ((base - yt) ** 2).sum(axis=1)
    pb = tpc.month_boot(pd.Series(b_base - b_model, index=p.index[te]))
    # 上線用的曲線：2016 起全部樣本外資料
    curves = {}
    for s in range(4):
        iso = binned_iso(raw[:, s], Y[:, s])
        curves[SCEN[s]] = {"x": list(map(float, iso.X_thresholds_)), "y": list(map(float, iso.y_thresholds_))}
    return {"樣本數（2021 起）": int(te.sum()), "平常比例（2016–2020）": dict(zip(SCEN, map(float, base))),
            "實際比例（2021 起）": dict(zip(SCEN, map(float, yt.mean(axis=0)))), "校準（校正後，2021 起）": calib,
            "校準（原始，2021 起，描述）": calib_raw, "校準 ±5 點": bool(ok_cal), "Brier 校正後": float(b_model.mean()),
            "Brier 平常": float(b_base.mean()), "P(比平常準)": pb, "通過": bool(ok_cal and pb >= 0.8),
            "判定": "有歷史驗證" if ok_cal and pb >= 0.8 else "僅供參考", "curves": curves}


if __name__ == "__main__":
    main()

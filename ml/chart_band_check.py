"""灰色範圍改用風險模型的檢驗（事先設定 docs/preregistration/chart_compare.md 的 2026-12-03 補充「灰色範圍改用風險模型」）。

範圍：以現在價格為中心，第 t 個交易日 = 現在價格 × exp(± z × v × √(t/20))，
v = 風險模型預測的 20 日波動（逐步往前的樣本外預測），中間一半 z = 0.674、八成 z = 1.282。
樣本同 ml/chart_compare_check.py（選股範圍內的股票，每 5 個交易日一筆），看 2021 年起。
通過條件：第 20、30 個交易日整體與依範圍寬度分 5 組、第 10 個交易日整體，涵蓋率中間一半 45–55%、八成 75–85%。
結果寫入 data/chart_band_check.json（ml/stock_turning.py 每天讀取判定）。

用法：ml/.venv/bin/python ml/chart_band_check.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402

OUT = Path("data/chart_band_check.json")
TEST_FROM = pd.Timestamp("2021-01-01")
EARLY = (pd.Timestamp("2016-01-01"), pd.Timestamp("2020-12-31"))
# 範圍：(涵蓋的比例, 要求的涵蓋率區間)
BANDS = {"中間一半": (0.5, (0.45, 0.55)), "八成": (0.8, (0.75, 0.85))}
Z = {k: float(norm.ppf(0.5 + c / 2)) for k, (c, _) in BANDS.items()}  # 0.674、1.282
GATE_GROUPS, GATE_ALL = (20, 30), (10,)  # 整體＋分組都要通過的天數、只看整體的天數
DAYS = (5, 10, 15, 20, 25, 30)  # 其他天數只描述


def cover(f: np.ndarray, s: np.ndarray) -> dict:
    """f：實際的對數漲跌、s：一倍波動（都用「平常漲跌幅度」的倍數）；在範圍內 = |f| ≤ z × s。"""
    return {k: float((np.abs(f) <= Z[k] * s).mean()) for k in BANDS}


def within(c: dict) -> bool:
    return all(BANDS[k][1][0] <= c[k] <= BANDS[k][1][1] for k in BANDS)


def groups(key: pd.Series, f: np.ndarray, s: np.ndarray, label: str) -> list[dict]:
    g = pd.qcut(key, 5, labels=False).to_numpy()
    return [{label: float(key.to_numpy()[g == k].mean()), **cover(f[g == k], s[g == k]), "筆數": int((g == k).sum())} for k in range(5)]


def day(df: pd.DataFrame, t: int) -> dict:
    q = df.dropna(subset=[f"f{t}"])
    te = q[q["date"] >= TEST_FROM]
    early = q[(q["date"] >= EARLY[0]) & (q["date"] <= EARLY[1])]
    sd = lambda x: (x["v20"] * np.sqrt(t / 20)).to_numpy()  # noqa: E731  一倍波動（平常漲跌幅度的倍數）
    f, s = te[f"f{t}"].to_numpy(), sd(te)
    width = te["v20"] * te["m"] * np.sqrt(t / 20)  # 一倍波動佔價格的比例（對數）：圖上看到的寬度
    over = {k: {"超出上緣": float((f > Z[k] * s).mean()), "超出下緣": float((f < -Z[k] * s).mean())} for k in BANDS}
    return {"筆數（2021 起）": int(len(te)), "涵蓋率（2021 起）": cover(f, s),
            "依寬度分 5 組": groups(width, f, s, "一倍波動（佔價格）"),
            "描述：依平常漲跌幅度的倍數分 5 組": groups(te["v20"], f, s, "一倍波動（平常漲跌幅度的倍數）"),
            "描述：超出上緣／下緣（2021 起）": over,
            "描述：2016–2020": cover(early[f"f{t}"].to_numpy(), sd(early)),
            "描述：各年": {str(y): cover(x[f"f{t}"].to_numpy(), sd(x)) for y, x in q.groupby(q["date"].dt.year)}}


def main() -> None:
    df = sac.build()
    df = df[df["v20"].notna() & (df["v20"] > 0)]
    res = {t: day(df, t) for t in DAYS}
    pass1 = all(within(res[t]["涵蓋率（2021 起）"]) and all(within(g) for g in res[t]["依寬度分 5 組"]) for t in GATE_GROUPS)
    pass2 = all(within(res[t]["涵蓋率（2021 起）"]) for t in GATE_ALL)
    rep = {"run_on": str(pd.Timestamp.today().date()),
           "做法": "以現在價格為中心，第 t 個交易日 = 現在價格 × exp(± z × v × √(t/20))，v = 風險模型預測的 20 日波動",
           "z": Z, "各天": {str(t): v for t, v in res.items()},
           "通過 1（第 20、30 天，整體與分組）": bool(pass1), "通過 2（第 10 天，整體）": bool(pass2),
           "判定": "有歷史驗證" if pass1 and pass2 else "僅供參考"}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    fmt = lambda c: "、".join(f"{k} {c[k]:.1%}" for k in BANDS)  # noqa: E731
    for t in DAYS:
        r = res[t]
        gate = "（整體＋分組）" if t in GATE_GROUPS else "（整體）" if t in GATE_ALL else "（描述）"
        print(f"第 {t} 天{gate}：{fmt(r['涵蓋率（2021 起）'])}，{r['筆數（2021 起）']:,} 筆；2016–2020：{fmt(r['描述：2016–2020'])}")
        print("   依寬度：" + "｜".join(fmt(g) for g in r["依寬度分 5 組"]))
        print("   依倍數：" + "｜".join(fmt(g) for g in r["描述：依平常漲跌幅度的倍數分 5 組"]))
        print("   超出：" + "｜".join(f"{k} 上 {v['超出上緣']:.1%}、下 {v['超出下緣']:.1%}" for k, v in r["描述：超出上緣／下緣（2021 起）"].items()))
    print(f"通過 1：{'是' if pass1 else '否'}；通過 2：{'是' if pass2 else '否'} → {rep['判定']}")


if __name__ == "__main__":
    main()

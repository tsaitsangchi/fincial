"""一週內確認轉向（docs/preregistration/turn_week.md）的補充描述：分成「由跌轉漲」和「由漲轉跌」各自準不準。

起因：使用者 2026-12-04 看到清單「可能由跌轉漲 6 檔、由漲轉跌 0 檔」，問要不要再優化、要不要改用虛線判斷方向。
- 清單上的方向不是另外預測的：現在是下跌趨勢的股票，確認轉向只可能是由跌轉漲；上漲趨勢的只可能是由漲轉跌。
- 這裡只描述（不改頁面、不重新判定）：和 ml/turn_week_check.py 完全相同的例子與機率（B：隨機漫步與形狀比對的平均），
  依「當天的趨勢」分兩邊，看各自的校準、機會 ≥ 50% 那組的實際比例，以及清單上兩邊各占多少。

結果寫入 data/turn_week_direction.json。
用法：ml/.venv/bin/python ml/turn_week_direction.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turn_week_check as twc  # noqa: E402

OUT = Path("data/turn_week_direction.json")
SIDES = (("由跌轉漲（現在下跌趨勢）", -1), ("由漲轉跌（現在上漲趨勢）", 1))


def predictions() -> pd.DataFrame:
    """和 turn_week_check.main 相同：逐年往前的形狀比對（S）與隨機漫步（W），B 是兩個的平均。"""
    df = twc.build()
    feats = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]
    preds = []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=30)) & df["y5"].notna() & df["y20"].notna()]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(lib) < sac.K * 5 or q.empty:
            continue
        _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
        preds.append(pd.DataFrame({"s5": lib["y5"].to_numpy()[ind].mean(axis=1)}, index=q.index))
        print(f"{year}：圖庫 {len(lib):,} 個例子，預測 {len(q):,} 個", flush=True)
    p = df.join(pd.concat(preds)).set_index("date").sort_index()
    p["b5"] = (p["w5"] + p["s5"]) / 2
    return p[p[["w5", "s5", "y5"]].notna().all(axis=1)]


def main() -> None:
    p = predictions()
    ev = p[p.index >= pd.Timestamp(tpc.EVAL_FROM)]
    recent = ev[ev.index >= pd.Timestamp("2021-01-01")]
    days = recent.index.nunique()
    rep = {"run_on": str(pd.Timestamp.today().date()), "期間": f"{tpc.EVAL_FROM} 起（每 5 個交易日一天）", "邊": {}}
    for name, sign in SIDES:
        e = ev[np.sign(ev["trend"]) == sign]
        r = recent[np.sign(recent["trend"]) == sign]
        pp, yy = e["b5"].to_numpy(), e["y5"].to_numpy()
        rep["邊"][name] = {
            "例子數": int(len(e)), "實際比例": float(yy.mean()), "平均預測": float(pp.mean()),
            "校準": tpc.calib(pp, yy), "預測 ≥ 50%": twc.list_group(pp, yy),
            "2021 起 預測 ≥ 50%": twc.list_group(r["b5"].to_numpy(), r["y5"].to_numpy()),
            # 每檔每 5 個交易日取一天（各檔錯開），所以每天實際上清單的檔數約是樣本裡的 5 倍
            "2021 起 平均每天上清單（檔）": float((r["b5"] >= twc.LIST_P).sum() * sac.EVERY / days) if days else None,
            "2021 起 這一邊的股票占比": float(len(r) / len(recent)) if len(recent) else None,
        }
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")
    for name, r in rep["邊"].items():
        cal = "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in r["校準"])
        lst, l21 = r["預測 ≥ 50%"], r["2021 起 預測 ≥ 50%"]
        fmt = lambda x: f"{x[0]:.0%}→{x[1]:.0%}（{x[2]:,} 個）" if x[2] else "沒有例子"  # noqa: E731
        print(f"- {name}：{r['例子數']:,} 個例子，實際 {r['實際比例']:.1%}、平均預測 {r['平均預測']:.1%}；校準 {cal}；"
              f"≥ 50% 那組 {fmt(lst)}，2021 起 {fmt(l21)}；2021 起平均每天上清單 {r['2021 起 平均每天上清單（檔）']:.2f} 檔，"
              f"這一邊的股票占 {r['2021 起 這一邊的股票占比']:.0%}")


if __name__ == "__main__":
    main()

"""照過去走勢比對，估計一個月後上漲、下跌的機率（事先設定 docs/preregistration/chart_up_down.md）。

比對同形狀比對第二版（ml/shape_analog_check.py，離確認價位權重 ×10）；原始比例 = 最像的 200 個例子一個月後上漲的比例。
保序校準：2016–2020 的樣本外原始比例 → 實際，套到 2021 起檢驗；上線用 2016 起全部樣本外資料擬合的曲線。
結果與校準曲線寫入 data/chart_up_down_check.json（ml/stock_turning.py 每天使用）。
--h 30：30 個交易日後上漲（同一份事先設定的 2026-12-03 補充），寫入 data/chart_up_down_check_30.json。

用法：ml/.venv/bin/python ml/chart_up_down_check.py [--h 30]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402
import turn_probability_check as tpc  # noqa: E402

HZ = int(sys.argv[sys.argv.index("--h") + 1]) if "--h" in sys.argv else 20  # 幾個交易日後上漲
OUT = Path("data/chart_up_down_check.json") if HZ == 20 else Path(f"data/chart_up_down_check_{HZ}.json")
LAB = f"up{HZ}"
# 圖庫只用預測那一年 1 月 1 日之前這麼多天的例子（結果都已知）：20 個交易日用 30 天，30 個交易日用 45 天
GAP_DAYS = 30 if HZ == 20 else 45
CAL_TO, TEST_FROM = "2020-12-31", "2021-01-01"


def main() -> None:
    df = sac.build()
    if LAB not in df:  # 第 HZ 個交易日的收盤比當時高（f 欄是之後每天的走勢；還沒發生的是 NaN）
        f = df[f"f{HZ}"]
        df[LAB] = np.where(f.notna(), (f > 0).astype(float), np.nan)
    feats = [c for c in df.columns if c.startswith("x")] + ["trend", "gap"]
    preds = []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=GAP_DAYS)) & df[LAB].notna()]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(lib) < sac.K * 5 or q.empty:
            continue
        _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
        preds.append(pd.Series(lib[LAB].to_numpy()[ind].mean(axis=1), index=q.index, name="raw"))
        print(f"{year}：圖庫 {len(lib):,}，預測 {len(q):,}", flush=True)
    p = df.join(pd.concat(preds), how="inner").dropna(subset=[LAB, "raw"]).set_index("date").sort_index()
    tr, te = p.loc[:CAL_TO], p.loc[TEST_FROM:]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(tr["raw"], tr[LAB])
    pc, y = iso.predict(te["raw"]), te[LAB].to_numpy()
    base = float(tr[LAB].mean())
    cal = tpc.calib(pc, y)
    raw_cal = tpc.calib(te["raw"].to_numpy(), y)
    diff = pd.Series((base - y) ** 2 - (pc - y) ** 2, index=te.index)
    pb = tpc.month_boot(diff)
    ok = all(abs(a - b) <= 0.05 for a, b, _ in cal) and pb >= 0.8
    # 上線用的曲線：2016 起全部樣本外資料，依原始比例分 20 組（每組約 2,600 筆）取平均，再做保序；
    # 兩端例子太少時，直接的保序校準會跳到 0% 或 100%（上線前發現，見事先設定的補充）
    bins = pd.qcut(p["raw"], 20, labels=False, duplicates="drop")
    g = p.groupby(bins).agg(raw=("raw", "mean"), up=(LAB, "mean"), n=(LAB, "size"))
    full = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(g["raw"], g["up"], sample_weight=g["n"])
    rep = {"run_on": str(pd.Timestamp.today().date()), "交易日數": HZ, "樣本數（2021 起）": int(len(te)), "平常上漲比例（2016–2020）": base,
           "實際上漲比例（2021 起）": float(y.mean()), "原始比例的校準（2021 起）": raw_cal, "校正後的校準（2021 起）": cal,
           "Brier 校正後": float(np.mean((pc - y) ** 2)), "Brier 平常": float(np.mean((base - y) ** 2)), "P(比平常準)": pb,
           "判定": "有歷史驗證" if ok else "僅供參考", "curve": {"x": list(map(float, full.X_thresholds_)), "y": list(map(float, full.y_thresholds_))},
           "校正後範圍": [float(min(full.y_thresholds_)), float(max(full.y_thresholds_))]}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"2021 起 {len(te):,} 筆；平常上漲 {base:.1%}、實際 {y.mean():.1%}")
    print("原始比例（2021 起）：" + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in raw_cal))
    print("校正後（2021 起）：" + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in cal) + f"；Brier {rep['Brier 校正後']:.4f} vs 平常 {rep['Brier 平常']:.4f}，P {pb:.0%}")
    print(f"判定：{rep['判定']}；上線曲線的範圍 {rep['校正後範圍'][0]:.0%}–{rep['校正後範圍'][1]:.0%}")


if __name__ == "__main__":
    main()

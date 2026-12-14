"""AI 核心挑戰個股一個月方向（docs/preregistration/stock_dir_ai_core.md）用的資料：把形狀比對的樣本和它的樣本外原始比例寫成 CSV，
訓練、比較都在 Rust（crates/app/src/stockdir_ai.rs、crates/cli/examples/stock_dir_ai_core.rs）。

- 樣本和特徵：和形狀比對第二版、ml/chart_up_down_check.py 相同（ml/shape_analog_check.py 的 build()：每 5 個交易日一天、
  最近 60 個交易日的形狀 20 點、趨勢、離確認價位多遠），另外加兩個波動的特徵：logm（這檔平常一個月的漲跌幅度取對數）、
  v20（風險模型預測的波動和它的比例）。
- raw：現在頁面用的方法的樣本外原始比例，算法和 ml/chart_up_down_check.py 完全相同（每年只用那年 1 月 1 日前 30 天以前、
  結果已知的例子，找最像的 200 個，一個月後上漲的比例；2016 年起才有）。
- up20：20 個交易日後的收盤比當時高（1／0；還不知道的是空的）。

用法：FINCIAL_DB=data/fincial.db ml/.venv/bin/python ml/stock_dir_export.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402

OUT = Path("data/stock_dir_samples.csv")
GAP_DAYS = 30  # 和 ml/chart_up_down_check.py 的 20 個交易日相同
LAB = "up20"


def main() -> None:
    df = sac.build()
    feats = [c for c in df.columns if c.startswith("x")] + ["trend", "gap"]
    df["raw"] = np.nan
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=GAP_DAYS)) & df[LAB].notna()]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(lib) < sac.K * 5 or q.empty:
            continue
        _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
        df.loc[q.index, "raw"] = lib[LAB].to_numpy()[ind].mean(axis=1)
        print(f"{year}：圖庫 {len(lib):,}，預測 {len(q):,}", flush=True)
    out = pd.DataFrame({"date": df["date"].dt.strftime("%Y-%m-%d"), "sid": df["sid"]})
    for c in feats:
        out[c] = df[c]
    out["logm"] = np.log(df["m"])
    out["v20"] = df["v20"]
    out["up20"] = df[LAB]
    out["raw"] = df["raw"]
    out.to_csv(OUT, index=False, float_format="%.6g")
    print(f"已寫入 {OUT}：{len(out):,} 筆（{out['date'].min()}～{out['date'].max()}），"
          f"知道結果的 {int(out['up20'].notna().sum()):,} 筆、有原始比例的 {int(out['raw'].notna().sum()):,} 筆")


if __name__ == "__main__":
    main()

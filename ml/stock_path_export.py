"""個股未來走勢一天一天往前推（docs/preregistration/stock_path_daily.md）用的資料：把形狀比對的樣本寫成 CSV，
模擬、比較都在 Rust（crates/app/src/stockpath.rs、crates/cli/examples/stock_path_check.rs）。

- 樣本、特徵、之後 30 天的走勢：和頁面的形狀比對完全一樣（ml/shape_analog_check.py 的 build()）。
- 另外加每個樣本以前 60 個交易日的走勢 L0–L59（第 k−60 到 k−1 天的對數價格 − 今天的對數價格，÷ m），
  一天一天往前推時重算形狀要用。寫出前檢查：每 3 天取一點正好是 build() 的 x0–x19。

用法：FINCIAL_DB=data/fincial.db ml/.venv/bin/python ml/stock_path_export.py
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402

OUT = Path("data/stock_path_samples.csv")


def main() -> None:
    df = sac.build()
    n_x = sac.LOOK // sac.STEP
    path = np.full((len(df), sac.LOOK), np.nan)
    con = sqlite3.connect(f"file:{sac.s1.DB}?mode=ro", uri=True)
    for sid, g in df.groupby("sid"):
        b = sac.stc.stock_frame(con, sid)
        lc = np.log(b["close"].to_numpy(float))
        pos = {d: i for i, d in enumerate(b.index)}
        for i, (dt, m) in zip(g.index, zip(g["date"], g["m"])):
            k = pos[dt]
            path[i] = (lc[k - sac.LOOK:k] - lc[k]) / m
    con.close()
    x = df[[f"x{i}" for i in range(n_x)]].to_numpy(float)
    gap = np.nanmax(np.abs(path[:, ::sac.STEP] - x))
    if not np.isfinite(gap) or gap > 1e-9:
        raise SystemExit(f"每 3 天取一點和 build() 的形狀不一樣（最大差 {gap}）")
    out = pd.DataFrame({"date": df["date"].dt.strftime("%Y-%m-%d"), "sid": df["sid"], "m": df["m"], "trend": df["trend"],
                        "gap": df["gap"], "v20": df["v20"], "up20": df["up20"]})
    for j in range(1, sac.FWD + 1):
        out[f"f{j}"] = df[f"f{j}"]
    for j in range(sac.LOOK):
        out[f"L{j}"] = path[:, j]
    out.to_csv(OUT, index=False, float_format="%.9g")
    print(f"已寫入 {OUT}：{len(out):,} 筆（{out['date'].min()}～{out['date'].max()}），形狀檢查最大差 {gap:.2e}")


if __name__ == "__main__":
    main()

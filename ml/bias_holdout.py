"""大盤 20 日乖離率訊號的保留期檢驗（事先設定，只跑一次）。

來源：ml/cycle_diagnostics 的延伸檢驗（2003–2022）發現「乖離率 > +5% 之後 20 日超額
報酬 +3.96%，t = 3.19，19 次」。由於總共測了約 63 種技術指標組合，這只是假設。

事先設定（執行前固定）
- 事件：加權報酬指數收盤 / 20 日均線 − 1 > +5%；事件間隔 ≥ 20 個交易日（不重疊）。
- 期間：2023-01-01 起，到最後一個有 20 日後報酬的交易日（大盤保留期，從未用於方向檢驗）。
- 比較基準：同期全部交易日的 20 日平均報酬。
- 判定：
  通過             平均超額 > 0 且單尾 t ≥ 1.65
  方向一致但不顯著  平均超額 > 0 且 t < 1.65
  失敗             平均超額 ≤ 0
- 結果寫入 data/bias_holdout.json；檔案存在時拒絕重跑。
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import cycle_diagnostics as cd
import market_model as mm

RESULT = Path("data/bias_holdout.json")
START = "2023-01-01"
THRESHOLD = 0.05
HORIZON = 20
T_CRIT = 1.65


def main() -> None:
    if RESULT.exists():
        raise SystemExit(f"保留期已經檢驗過（{RESULT}），依規則不再重跑：\n{RESULT.read_text()}")

    con = sqlite3.connect(f"file:{mm.DB}?mode=ro", uri=True)
    tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price' ORDER BY date",
                      con, index_col="date", parse_dates=["date"])["value"]
    con.close()
    df = pd.DataFrame({"tri": tri})
    df["bias"] = df["tri"] / df["tri"].rolling(20).mean() - 1
    df["fwd"] = mm.load(mm.DB, HORIZON)[0]["fwd_ret"].reindex(df.index)
    df = df.loc[START:].dropna(subset=["fwd"])

    idx = cd.non_overlapping(df["bias"] > THRESHOLD, HORIZON)
    events = df.iloc[idx]
    base, sd = df["fwd"].mean(), df["fwd"].std()
    n = len(events)
    excess = events["fwd"].mean() - base if n else float("nan")
    t = excess / (sd / np.sqrt(n)) if n > 1 else float("nan")
    verdict = "失敗" if not n or excess <= 0 else "通過" if t >= T_CRIT else "方向一致但不顯著"

    print(f"保留期 {df.index[0].date()} ~ {df.index[-1].date()}（{len(df)} 個交易日）")
    print(f"同期 20 日平均報酬（基準）：{base:+.2%}")
    print(f"事件 {n} 次：")
    for d, r in events.iterrows():
        print(f"  {d.date()}  乖離 {r['bias']:+.1%}  之後 20 日 {r['fwd']:+.2%}（超額 {r['fwd'] - base:+.2%}）")
    print(f"平均超額 {excess:+.2%}，t = {t:+.2f} → {verdict}")

    RESULT.write_text(json.dumps({
        "run_at": datetime.now().isoformat(timespec="seconds"),
        "period": [str(df.index[0].date()), str(df.index[-1].date())],
        "events": [{"date": str(d.date()), "bias": float(r["bias"]), "fwd_20": float(r["fwd"])} for d, r in events.iterrows()],
        "base": float(base), "mean_excess": float(excess) if n else None, "t": float(t) if n > 1 else None,
        "verdict": verdict,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""盲測決策輔助：只讀匿名表格（data/blind/period_XX.txt），依模型分數排序顯示。不讀對照表。
用法：ml/.venv/bin/python ml/blind_view.py 1 8   # 顯示第 1–8 期
"""
import sys
from pathlib import Path

import pandas as pd

a, b = int(sys.argv[1]), int(sys.argv[2])
for k in range(a, b + 1):
    lines = Path(f"data/blind/period_{k:02d}.txt").read_text().splitlines()
    head = lines[0].split("｜", 1)[1]
    rows = [l.split() for l in lines[3:]]
    df = pd.DataFrame(rows, columns=lines[2].split()).replace("-", None)
    for c in df.columns[1:]:
        df[c] = pd.to_numeric(df[c])
    df = df.sort_values("g", ascending=False)
    top, bot = df.head(25), df.tail(25)
    mid = df.iloc[25:-25]
    extra = mid[((mid["f"] >= 90) & (mid["r"] >= 80)) | ((mid["f"] <= 10) & (mid["r"] <= 20))]
    fmt = lambda t: " ".join(f"{r.code}:" + ",".join("-" if pd.isna(r[c]) else str(int(r[c])) for c in "gfrmsvba") for _, r in t.iterrows())
    print(f"P{k:02d} {head}")
    print("  高 g:", fmt(top))
    print("  低 g:", fmt(bot))
    if len(extra):
        print("  中段特殊:", fmt(extra))

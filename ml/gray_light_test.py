"""大盤灰燈（空手）和大跌警戒時減碼的檢驗。

事先設定：docs/preregistration/gray_light.md（2026-12-08，看結果之前寫好）。只跑一次：結果檔已經存在就不跑。
灰燈＝上漲趨勢時大跌警戒亮著（原本的淺紅），或下跌趨勢時大漲警戒亮著（原本的淺綠）；
預警用每年重新訓練的預測（turning_points.walk_forward），趨勢用 R3（漲跌 10% 轉折）。

在專案根目錄執行：ml/.venv/bin/python ml/gray_light_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, "ml")
import market_model as mm  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/gray_light_test.json")
MAIN, CHECK = list(tp.PERIODS)
HOLD = "一直持有 0050"
PRIMARY = ("A1 灰燈空手", "A2 灰燈減半")


def episodes(flag: pd.Series) -> int:
    f = flag.astype(int)
    return int((f.diff().fillna(f.iloc[0]) == 1).sum())


def verdict(res: dict, k: str) -> dict:
    """事先設定的三個條件（最大回撤是負數，越接近 0 越好）。"""
    h, a = res[HOLD], res[k]
    c1 = a[MAIN]["最大回撤"] >= h[MAIN]["最大回撤"] + 0.05
    c2 = (a[MAIN]["Calmar"] or -9) > (h[MAIN]["Calmar"] or -9)
    c3 = a[CHECK]["最大回撤"] >= h[CHECK]["最大回撤"]
    return {"最大虧損小至少 5 點（2012–2022）": bool(c1), "Calmar 比較高（2012–2022）": bool(c2),
            "最大虧損沒有比較大（2023 起）": bool(c3), "通過": bool(c1 and c2 and c3)}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/gray_light.md）")
    tx, r50, r632 = tp.load()
    c = tx["close"]
    m, _, _ = mm.load(mm.DB, 10)
    W = m.reindex(c.index)[tp.WARN_FEATS]
    y_dn = (tp.fwd_min(c, 20) <= -0.08).where(tp.fwd_min(c, 20).notna())
    y_up = (tp.fwd_max(c, 20) >= 0.08).where(tp.fwd_max(c, 20).notna())
    p_dn, b_dn = tp.walk_forward(W, y_dn, None, horizon=20)
    p_up, b_up = tp.walk_forward(W, y_up, None, horizon=20)
    dn = p_dn >= 2 * b_dn  # 沒有預測的日子（NaN）是 False
    up = p_up >= 2 * b_up
    r3 = pd.Series(tp.zigzag_state(c, tp.zigzag(c, 0.10)), index=c.index).astype(float)
    gray = ((r3 == 1) & dn) | ((r3 == -1) & up)
    one = pd.Series(1.0, index=c.index)
    pos = {
        HOLD: one,
        "A1 灰燈空手": one.mask(gray, 0.0),
        "A2 灰燈減半": one.mask(gray, 0.5),
        "R3 0050／00632R": r3,
        "A3 照燈號三選一": r3.mask(gray, 0.0),
        "R3 空方空手": r3.clip(lower=0),
        "A4 照燈號不做空": r3.clip(lower=0).mask(gray, 0.0),
        "A5 大跌警戒空手": one.mask(dn, 0.0),
        "A6 大跌警戒減半": one.mask(dn, 0.5),
    }
    res = {k: {per: tp.backtest(v, r50, r632, lo, hi) for per, (lo, hi) in tp.PERIODS.items()} for k, v in pos.items()}
    stats = {}
    for per, (lo, hi) in tp.PERIODS.items():
        sel = (c.index >= pd.Timestamp(lo)) & (c.index <= pd.Timestamp(hi))
        stats[per] = {"灰燈日子比例": float(gray[sel].mean()), "灰燈段數": episodes(gray[sel]),
                      "大跌警戒日子比例": float(dn[sel].mean()), "上漲趨勢日子比例": float((r3[sel] == 1).mean())}
    out = {
        "rule": "docs/preregistration/gray_light.md", "as_of": str(c.index[-1].date()),
        "主要": {k: verdict(res, k) for k in PRIMARY},
        "結果": res, "灰燈統計": stats,
        "最後一天（每年重新訓練的預測）": {"日期": str(c.index[-1].date()), "灰燈": bool(gray.iloc[-1]), "趨勢": int(r3.iloc[-1]),
                                 "大跌警戒": bool(dn.iloc[-1]), "大漲警戒": bool(up.iloc[-1]),
                                 "大跌機會": float(p_dn.iloc[-1]), "大跌平常": float(b_dn.iloc[-1]),
                                 "大漲機會": float(p_up.iloc[-1]), "大漲平常": float(b_up.iloc[-1])},
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    for per in tp.PERIODS:
        print(f"\n{per}：灰燈 {stats[per]['灰燈日子比例']:.1%} 的日子、{stats[per]['灰燈段數']} 段")
        for k, v in res.items():
            r = v[per]
            cal = "—" if r["Calmar"] is None else f"{r['Calmar']:.2f}"
            print(f"  {k:<14} 年化 {r['年化']:+.1%}  最大回撤 {r['最大回撤']:.1%}  Calmar {cal}  "
                  f"平均部位 {r['平均淨部位']:.2f}  每年切換 {r['每年切換']:.1f}  擇時可行 {r['擇時可行機率']:.0%}")
    print()
    for k, v in out["主要"].items():
        print(k, v)
    print("最後一天", out["最後一天（每年重新訓練的預測）"])


if __name__ == "__main__":
    main()

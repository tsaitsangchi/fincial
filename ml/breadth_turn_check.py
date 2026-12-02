"""用所有個股的轉向（加權）判斷大盤轉向（事先設定 docs/preregistration/breadth_turn_light.md）。

每檔股票的上漲／下跌趨勢同個股燈號（門檻 = max(10%, 2 × 20 日合理波動)）；當天選股範圍內加權上漲比例 B：
B ≥ 55% 轉多方、B ≤ 45% 轉空方。和大盤燈號相同的評分（你的及格標準、0050／00632R、空方空手），和 R3、一直持有 0050 比較。
結果寫入 data/breadth_turn_check.json。

用法：ml/.venv/bin/python ml/breadth_turn_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import stock_turning as st  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/breadth_turn_check.json")
UP, DOWN = 0.55, 0.45
KEY = "2012–2022（主要檢驗）"


def main() -> None:
    tx, r50, r632 = tp.load()
    c = tx["close"]
    pts10, pts20 = tp.zigzag(c, 0.10), tp.zigzag(c, 0.20)
    raw, _ = s1.load_panel()
    member = raw[["date", "stock_id"]].assign(m=1).pivot(index="date", columns="stock_id", values="m").reindex(c.index).notna()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    state, weight = {}, {}
    for sid in member.columns:
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)
        s_, _ = st.zigzag_var(b["close"], th)
        state[sid] = pd.Series(s_, index=b.index)
        to = pd.read_sql("SELECT date, turnover FROM daily_bars WHERE stock_id = ? ORDER BY date", con, params=(sid,),
                         parse_dates=["date"]).set_index("date")["turnover"].astype(float)
        weight[sid] = to.rolling(60, min_periods=20).mean().shift(1)  # 過去 60 個交易日（不含當天）
    con.close()
    S = pd.DataFrame(state).reindex(c.index).ffill(limit=5)
    Wt = pd.DataFrame(weight).reindex(c.index).ffill(limit=5)
    M = member.reindex(columns=S.columns, fill_value=False) & S.notna()
    bull = (S > 0) & M
    breadth = {
        "主要（成交金額加權）": (Wt.where(bull).sum(axis=1) / Wt.where(M).sum(axis=1)),
        "次要（每檔相同權重）": bull.sum(axis=1) / M.sum(axis=1).replace(0, np.nan),
    }
    rules = {"R3 漲跌 10% 轉折（目前燈號）": pd.Series(tp.zigzag_state(c, pts10), index=c.index).astype(float)}
    for name, B in breadth.items():
        b_ = B.fillna(0.5).to_numpy()
        rules[f"R7 個股轉向加權・{name}"] = pd.Series(tp.hold_state(b_ >= UP, b_ <= DOWN), index=c.index).astype(float)

    def evaluate(pos: pd.Series) -> dict:
        r = {}
        for pname, (lo, hi) in tp.PERIODS.items():
            r[pname] = {"及格（20% 波段）": tp.grade(pos, c, tp.legs(pts20, lo, hi)), "及格（10% 波段）": tp.grade(pos, c, tp.legs(pts10, lo, hi)),
                        "0050／00632R": tp.backtest(pos, r50, r632, lo, hi), "空方空手": tp.backtest(pos.clip(lower=0), r50, r632, lo, hi)}
        return r

    bh = {p: tp.backtest(pd.Series(1.0, index=c.index), r50, r632, lo, hi) for p, (lo, hi) in tp.PERIODS.items()}
    ev = {k: evaluate(v) for k, v in rules.items()}
    score = lambda k: (ev[k][KEY]["及格（20% 波段）"]["及格率"] or 0, ev[k][KEY]["0050／00632R"]["Calmar"] or -9)  # noqa: E731
    r3 = next(iter(rules))
    verdict = {}
    for k in list(rules)[1:]:
        fb = ev[k][KEY]["0050／00632R"]
        verdict[k] = {"比 R3 好": bool(score(k) > score(r3)),
                      "可在頁面顯示歷史結果": bool(fb["最大回撤"] >= 0.7 * bh[KEY]["最大回撤"] and fb["擇時可行機率"] >= 0.6)}
    today = {name: float(B.dropna().iloc[-1]) for name, B in breadth.items()}
    out = {"run_on": str(pd.Timestamp.today().date()), "today_breadth": today, "verdict": verdict,
           "evaluation": {"一直持有 0050": bh, **{k: {p: {kk: {x: y for x, y in vv.items() if x != "各段"} for kk, vv in r.items()} for p, r in e.items()}
                                                 for k, e in ev.items()}}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))

    for pname in tp.PERIODS:
        b = bh[pname]
        print(f"== {pname}｜一直持有 0050：每年 {b['年化']:+.1%}、最大虧損 {b['最大回撤']:.0%}")
        for k in rules:
            r = ev[k][pname]
            g20, g10, sw, cash = r["及格（20% 波段）"], r["及格（10% 波段）"], r["0050／00632R"], r["空方空手"]
            pr = lambda g: "—" if g["及格率"] is None else f"{g['及格率']:.0%}（{g['段數']} 段；進 {g['進場及格率']:.0%}、出 {g['出場及格率']:.0%}）"  # noqa: E731
            print(f"  {k}\n    及格 20%：{pr(g20)}｜10%：{pr(g10)}\n    0050／00632R：每年 {sw['年化']:+.1%}、最大虧損 {sw['最大回撤']:.0%}、"
                  f"Calmar {sw['Calmar'] or 0:.2f}、擇時可行 {sw['擇時可行機率']:.0%}、每年切換 {sw['每年切換']:.1f} 次｜空方空手：每年 {cash['年化']:+.1%}、最大虧損 {cash['最大回撤']:.0%}")
    for k, v in verdict.items():
        print(f"判定 {k}：比 R3 好 {'是' if v['比 R3 好'] else '否'}；可顯示歷史結果 {'是' if v['可在頁面顯示歷史結果'] else '否'}")
    print("今天的加權上漲比例：" + "、".join(f"{k} {v:.0%}" for k, v in today.items()))


if __name__ == "__main__":
    main()

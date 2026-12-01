"""C4 歷史檢驗（事先設定 docs/preregistration/c4_revenue_foreign.md 之後才跑）。

主要檢驗 2015–2022（挑選特徵時沒有用到的期間），參考 2023 起；每月到期後換股、只用有股票期貨的股票
（現在掛牌的 380 檔）、價差 1 跳動、等權重。同時列出 C1 作對照。

用法：ml/.venv/bin/python ml/c4_check.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/c4_check.json")
PERIODS = {"2015–2022（主要檢驗）": ("2015-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}


def main() -> None:
    raw, scores, pv = bt.load()
    allowed = set(json.loads(fs.CHECK.read_text())["all_futures"])
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2014-10-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    mk = fs.Market(raw, dict(zip(zip(px["date"], px["stock_id"]), px["close"])))
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by_sc = {d: g.set_index("stock_id")["score"] for d, g in scores.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES
                      if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
    prev = {k: {"long": set(), "short": set()} for k in ("C1", "C4")}
    rows, hits = [], []
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates) or a not in by_raw:
            break
        day = by_raw[a]
        uni = [s for s in day.index if s in allowed]
        x = pd.DataFrame({"stock_id": uni, "score": by_sc.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()})
        for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
            x[f] = day[f].reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)]
        row = {"date": a}
        for k, w in (("C1", pt.C1_WEIGHTS), ("C4", pt.C4_WEIGHTS)):
            y = x[x["score"].notna()] if k == "C1" else x  # C1 需要模型分數；C4 不用
            comp = np.zeros(len(y))
            for f, wt in w.items():
                r = y[f].rank(pct=True).fillna(0.5).to_numpy()
                comp += wt * (r if wt > 0 else (1 - r) * -1)
            y = y.assign(score=comp)
            if len(y) < 2 * fs.N_SIDE:
                row[k] = np.nan
                continue
            L = s1.pick(y, prev[k]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(y, prev[k]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            gl, cl, _, prev[k]["long"] = fs.side(mk, L, i, hold, prev[k]["long"], None, 1, False, 0)
            gs, cs, _, prev[k]["short"] = fs.side(mk, S, i, hold, prev[k]["short"], None, 1, False, 0)
            row[k] = float(gl - cl - gs - cs)
            if k == "C4":
                # 每檔是否跑贏（做多）／跑輸（做空）選股範圍等權重：依分數名次分組，作為操作建議頁的個股機率
                bench = float(np.nanmean([mk.hold(s, i, hold) for s in uni]))
                rank = dict(zip(y.sort_values("score", ascending=False)["stock_id"], range(len(y))))
                for side_name, ids, sign in (("long", L, 1), ("short", S, -1)):
                    order = sorted(ids, key=lambda s: rank[s] if sign > 0 else -rank[s])
                    for r, s in enumerate(order, 1):
                        ex = sign * (mk.hold(s, i, hold) - bench)
                        hits.append({"date": a, "side": side_name, "rank": r, "hit": ex > 0, "excess": ex})
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {}
    for name, (lo, hi) in PERIODS.items():
        s = t[(t["date"] >= lo) & (t["date"] <= hi)]
        res = {}
        print(f"== {name}：{len(s)} 期")
        for k in ("C4", "C1"):
            x = s[k].dropna().to_numpy()
            res[k] = {"期數": int(len(x)), "每期": float(x.mean()), "年化": float(x.mean() * 12), "勝率": float((x > 0).mean()),
                      "可行機率": fs.boot_p(x)}
            print(f"  {k}：每期 {x.mean():+.2%}、年化 {x.mean() * 12:+.1%}、勝率 {(x > 0).mean():.0%}、可行機率 {res[k]['可行機率']:.0%}（{len(x)} 期）")
        d = (s["C4"] - s["C1"]).dropna().to_numpy()
        res["P(C4 優於 C1)"] = fs.boot_p(d)
        print(f"  P(C4 優於 C1)：{res['P(C4 優於 C1)']:.0%}")
        out[name] = res
    h = pd.DataFrame(hits)
    h = h[(h["date"] >= "2015-01-01") & (h["date"] <= "2022-12-31")]
    h["group"] = np.where(h["rank"] <= 5, "1-5", "6-10")
    rates = {side: {g: float(v) for g, v in grp.groupby("group")["hit"].mean().items()} for side, grp in h.groupby("side")}
    out["命中率（2015–2022）"] = rates
    out["單檔平均超額（2015–2022）"] = {side: {"平均": float(g["excess"].mean()), "中位數": float(g["excess"].median())} for side, g in h.groupby("side")}
    print(f"單檔超額（做空為放空的獲利）：{out['單檔平均超額（2015–2022）']}")
    print(f"C4 個股命中率（2015–2022，跑贏／跑輸選股範圍等權重）：{rates}")
    main_ = out["2015–2022（主要檢驗）"]["C4"]
    out["主要檢驗通過"] = bool(main_["可行機率"] >= 0.8 and main_["每期"] > 0)
    print(f"主要檢驗（可行機率 ≥ 80% 且每期 > 0）：{'通過' if out['主要檢驗通過'] else '未通過'}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

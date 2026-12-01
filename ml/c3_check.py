"""C3 描述性回測（事先設定之後才跑，不算獨立證據）：2023 起每月到期後換股，
C1 選股（等權重、可任意分割）對照 C3 整數口數（每邊 100／300／1,000 萬）。
兩種範圍：
- 有股票期貨（現在掛牌的 380 檔，不看流動性）：比較公平的歷史近似
- 紙上交易實際用的固定名單（只檢查了現在選股範圍的 100 檔，2023 年時只涵蓋當時範圍約一半，偏差很大）

用法：ml/.venv/bin/python ml/c3_check.py
"""

import json
import pickle
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

raw, scores, pv = bt.load()
SETS = {"有股票期貨（380 檔）": set(json.loads(fs.CHECK.read_text())["all_futures"]), "紙上交易 2026-11-30 名單": pt.allowed_ids("2026-11-30")}
mk = fs.Market(raw, {})
con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
ids = sorted(raw["stock_id"].unique())
px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2022-12-01'", con, params=ids)
con.close()
px["date"] = pd.to_datetime(px["date"])
mk.prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))
dates = mk.dates
idx = {d: i for i, d in enumerate(dates)}
signals = []
for e in fs.EXPIRIES:
    if e < pd.Timestamp("2023-01-01"):
        continue
    later = dates[dates > e]
    if len(later):
        signals.append(pd.Timestamp(later[0]))
signals = sorted(set(signals))

def run(allowed):
    rows = []
    prev = {k: {"long": set(), "short": set()} for k in ["C1", *pt.C3_CAPITALS]}
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates):
            break
        day = raw[raw["date"] == a].set_index("stock_id")
        universe = [s for s in day.index if s in allowed]
        sc = scores[scores["date"] == a].set_index("stock_id")["score"]
        x = pd.DataFrame({"stock_id": universe, "score": sc.reindex(universe).to_numpy()})
        for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
            x[f] = day[f].reindex(universe).to_numpy()
        x["pred_vol"] = pv[pv["date"] == a].set_index("stock_id")["pred_vol"].reindex(universe).to_numpy()
        x = x[x["score"].notna() & ~(x["pred_vol"] >= pt.HIGH_RISK_VOL)]
        comp = np.zeros(len(x))
        for f, w in pt.C1_WEIGHTS.items():
            r = x[f].rank(pct=True).fillna(0.5).to_numpy()
            comp += w * (r if w > 0 else (1 - r) * -1)
        x["score"] = comp
        row = {"date": str(a.date()), "hold": hold}
        # C1：等權重、可任意分割
        L = s1.pick(x, prev["C1"]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
        S = s1.pick(x, prev["C1"]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        gl, cl, _, prev["C1"]["long"] = fs.side(mk, L, i, hold, prev["C1"]["long"], None, 1, False, 0)
        gs, cs, _, prev["C1"]["short"] = fs.side(mk, S, i, hold, prev["C1"]["short"], None, 1, False, 0)
        row["C1"] = float(gl - cl - gs - cs)
        price = {s: mk.prices.get((a, s)) for s in x["stock_id"]}
        for k, cap in pt.C3_CAPITALS.items():
            net, n_held, expo = 0.0, [], 0.0
            for side_name, sign, asc in (("long", 1, False), ("short", -1, True)):
                picked = pt.lot_pick(x, prev[k][side_name], cap, price, ascending=asc)
                held = set()
                for s, n in picked:
                    w = n * price[s] * fs.SHARES / cap
                    cost = fs.trade_cost(price[s], 1) if s not in prev[k][side_name] else 0.0
                    net += w * (sign * mk.hold(s, i, hold) - cost)
                    expo += sign * w
                    held.add(s)
                prev[k][side_name] = held
                n_held.append(len(picked))
            row[k], row[f"{k}_檔數"], row[f"{k}_淨曝險"] = float(net), n_held, expo
        rows.append(row)

    return pd.DataFrame(rows)


result = {}
for sname, allowed in SETS.items():
    t = run(allowed)
    print(f"== 2023 起每月到期後換股，{len(t)} 期（{sname}；1 跳動）")
    out = {"期數": len(t)}
    for k in ["C1", *pt.C3_CAPITALS]:
        x = t[k].to_numpy()
        out[k] = {"每期": float(x.mean()), "標準差": float(x.std(ddof=1)), "年化": float(x.mean() * 12), "可行機率": fs.boot_p(x)}
        extra = ""
        if k != "C1":
            d = x - t["C1"].to_numpy()
            out[k]["P(優於 C1)"] = fs.boot_p(d)
            nl = np.mean([v[0] for v in t[f"{k}_檔數"]]); ns = np.mean([v[1] for v in t[f"{k}_檔數"]])
            out[k]["平均檔數"] = [float(nl), float(ns)]
            out[k]["平均淨曝險"] = float(t[f"{k}_淨曝險"].mean())
            extra = f"｜平均 多 {nl:.1f}／空 {ns:.1f} 檔、淨曝險 {t[f'{k}_淨曝險'].mean():+.2f}｜P(優於 C1) {out[k]['P(優於 C1)']:.0%}"
        print(f"  {k:<8} 每期 {x.mean():+.2%}  標準差 {x.std(ddof=1):.2%}  年化 {x.mean() * 12:+.1%}  可行機率 {out[k]['可行機率']:.0%}{extra}")
    result[sname] = out
json.dump(result, open("data/c3_check.json", "w"), ensure_ascii=False, indent=1)
print("已寫入 data/c3_check.json")

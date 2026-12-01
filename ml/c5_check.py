"""C5 歷史檢驗（事先設定 docs/preregistration/c5_c4_lots.md 之後才跑），同時重算 C4 的倖存者偏差。

每月到期後換股、價差 1 跳動。兩種股票範圍：
- 當時名單：換股日當時已有股票期貨的股票（data/futures_listing.json；已下市的股票期貨查不到）
- 現在名單：現在掛牌的 380 檔（有倖存者偏差，與 ml/c4_check.py 相同）
主要檢驗 2015–2022（以當時名單為準），參考 2023 起。

用法：ml/.venv/bin/python ml/c5_check.py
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

OUT = Path("data/c5_check.json")
LISTING = Path("data/futures_listing.json")
PERIODS = {"2015–2022（主要檢驗）": ("2015-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}
KEYS = ["C4", *pt.C5_CAPITALS]


def main() -> None:
    raw, scores, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    now = set(json.loads(fs.CHECK.read_text())["all_futures"])
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2014-10-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    mk = fs.Market(raw, dict(zip(zip(px["date"], px["stock_id"]), px["close"])))
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES
                      if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
    universes = {"當時名單": lambda a: {s for s, d in first.items() if d <= a}, "現在名單（380 檔）": lambda a: now}

    out = {"說明": "每期報酬 / 可行機率；當時名單 = 換股日已有股票期貨的股票（已下市的查不到）"}
    for uname, allowed_at in universes.items():
        prev = {k: {"long": set(), "short": set()} for k in KEYS}
        rows = []
        for a, b in zip(signals[:-1], signals[1:]):
            i, hold = idx[a], idx[b] - idx[a]
            if i + 1 + hold >= len(dates) or a not in by_raw:
                break
            day = by_raw[a]
            allowed = allowed_at(a)
            uni = [s for s in day.index if s in allowed]
            x = pd.DataFrame({"stock_id": uni})
            for f in pt.C4_WEIGHTS:
                x[f] = day[f].reindex(uni).to_numpy()
            x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
            x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)]
            row = {"date": a, "範圍檔數": len(x)}
            if len(x) < 2 * fs.N_SIDE:
                rows.append(row)
                continue
            comp = np.zeros(len(x))
            for f, wt in pt.C4_WEIGHTS.items():
                comp += wt * x[f].rank(pct=True).fillna(0.5).to_numpy()
            x = x.assign(score=comp)
            # C4：等權重、可任意分割
            L = s1.pick(x, prev["C4"]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(x, prev["C4"]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            gl, cl, _, prev["C4"]["long"] = fs.side(mk, L, i, hold, prev["C4"]["long"], None, 1, False, 0)
            gs, cs, _, prev["C4"]["short"] = fs.side(mk, S, i, hold, prev["C4"]["short"], None, 1, False, 0)
            row["C4"] = float(gl - cl - gs - cs)
            # C5：整數口數（同 C3 的計算方式）
            price = {s: mk.prices.get((a, s)) for s in x["stock_id"]}
            for k, cap in pt.C5_CAPITALS.items():
                net, n_held = 0.0, []
                for side_name, sign, asc in (("long", 1, False), ("short", -1, True)):
                    picked = pt.lot_pick(x, prev[k][side_name], cap, price, ascending=asc)
                    held = set()
                    for s, n in picked:
                        w = n * price[s] * fs.SHARES / cap
                        cost = fs.trade_cost(price[s], 1) if s not in prev[k][side_name] else 0.0
                        net += w * (sign * mk.hold(s, i, hold) - cost)
                        held.add(s)
                    prev[k][side_name] = held
                    n_held.append(len(picked))
                row[k], row[f"{k}_檔數"] = float(net), n_held
            rows.append(row)
        t = pd.DataFrame(rows)
        res = {}
        for pname, (lo, hi) in PERIODS.items():
            s = t[(t["date"] >= lo) & (t["date"] <= hi)]
            r = {"平均範圍檔數": float(s["範圍檔數"].mean())}
            print(f"== {uname}｜{pname}：{len(s)} 期，平均範圍 {s['範圍檔數'].mean():.0f} 檔")
            for k in KEYS:
                v = s.dropna(subset=[k])
                x = v[k].to_numpy()
                r[k] = {"期數": int(len(x)), "每期": float(x.mean()), "年化": float(x.mean() * 12), "勝率": float((x > 0).mean()),
                        "可行機率": fs.boot_p(x)}
                extra = ""
                if k != "C4":
                    d = (v[k] - v["C4"]).to_numpy()
                    r[k]["P(優於 C4)"] = fs.boot_p(d)
                    nl = np.mean([z[0] for z in v[f"{k}_檔數"]]); ns = np.mean([z[1] for z in v[f"{k}_檔數"]])
                    r[k]["平均檔數"] = [float(nl), float(ns)]
                    extra = f"｜平均 多 {nl:.1f}／空 {ns:.1f} 檔｜P(優於 C4) {r[k]['P(優於 C4)']:.0%}"
                print(f"  {k:<8} 每期 {x.mean():+.2%}  年化 {x.mean() * 12:+.1%}  可行機率 {r[k]['可行機率']:.0%}（{len(x)} 期）{extra}")
            res[pname] = r
        out[uname] = res
    m = out["當時名單"]["2015–2022（主要檢驗）"]["C5-1000"]
    out["主要檢驗通過"] = bool(m["可行機率"] >= 0.8 and m["每期"] > 0)
    print(f"主要檢驗（當時名單、C5-1000 可行機率 ≥ 80% 且每期 > 0）：{'通過' if out['主要檢驗通過'] else '未通過'}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

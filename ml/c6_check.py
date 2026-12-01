"""C6 歷史檢驗（事先設定 docs/preregistration/c6_revenue_industry.md 之後才跑）。

每月到期後換股、價差 1 跳動、等權重；只用換股日當時已有股票期貨的股票（data/futures_listing.json）。
比較 C4、C6（營收細化＋產業中立）、C6a（只改營收）、C6b（只改產業中立）。
主要檢驗 2015–2022，參考 2023 起。

用法：ml/.venv/bin/python ml/c6_check.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import c6  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/c6_check.json")
LISTING = Path("data/futures_listing.json")
PERIODS = {"2015–2022（主要檢驗）": ("2015-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}
FEATS = ("rev_yoy", "rev_yoy_3m", "rev_accel", "foreign_ratio_chg_60")


def main() -> None:
    raw, _, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ind = c6.industries(con)
    high = c6.revenue_high(con)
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
    variants = {"C4": (None, False), "C6": (ind, True), "C6a": (None, True), "C6b": (ind, False)}
    prev = {k: {"long": set(), "short": set()} for k in variants}
    rows, hits, cover = [], [], []
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates) or a not in by_raw:
            break
        day = by_raw[a]
        uni = [s for s in day.index if s in first and first[s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        for f in FEATS:
            x[f] = day[f].reindex(uni).to_numpy()
        x["rev_high_12"] = c6.high_asof(high, a, uni).reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)].reset_index(drop=True)
        if len(x) < 2 * fs.N_SIDE:
            continue
        grp = c6.groups(x, ind)
        cover.append({"date": a, "rev_high_12 有值": float(x["rev_high_12"].notna().mean()), "產業組數": int(grp.nunique()),
                      "小產業比例": float((grp == c6.SMALL).mean())})
        row = {"date": a}
        bench = float(np.nanmean([mk.hold(s, i, hold) for s in x["stock_id"]]))
        for k, (ind_k, refined) in variants.items():
            y = x.assign(score=c6.score(x, ind_k, refined))
            L = s1.pick(y, prev[k]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(y, prev[k]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            gl, cl, _, prev[k]["long"] = fs.side(mk, L, i, hold, prev[k]["long"], None, 1, False, 0)
            gs, cs, _, prev[k]["short"] = fs.side(mk, S, i, hold, prev[k]["short"], None, 1, False, 0)
            row[k] = float(gl - cl - gs - cs)
            if k == "C6":
                rank = dict(zip(y.sort_values("score", ascending=False)["stock_id"], range(len(y))))
                for side_name, picked, sign in (("long", L, 1), ("short", S, -1)):
                    for r, s in enumerate(sorted(picked, key=lambda s: rank[s] if sign > 0 else -rank[s]), 1):
                        ex = sign * (mk.hold(s, i, hold) - bench)
                        hits.append({"date": a, "side": side_name, "rank": r, "hit": ex > 0})
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_pickle("data/c6_check_periods.pkl")  # 每期報酬（ml/futures_basis.py 用來套用期貨與現股的差）
    cv = pd.DataFrame(cover)
    out = {"說明": "每期報酬 / 可行機率；當時已有股票期貨的股票、價差 1 跳動",
           "涵蓋": {"rev_high_12 有值": float(cv["rev_high_12 有值"].mean()), "平均產業組數": float(cv["產業組數"].mean()),
                  "小產業比例": float(cv["小產業比例"].mean())}}
    print(f"涵蓋：{out['涵蓋']}")
    for pname, (lo, hi) in PERIODS.items():
        s = t[(t["date"] >= lo) & (t["date"] <= hi)]
        r = {}
        print(f"== {pname}：{len(s)} 期")
        for k in variants:
            x = s[k].to_numpy()
            r[k] = {"期數": int(len(x)), "每期": float(x.mean()), "年化": float(x.mean() * 12), "勝率": float((x > 0).mean()),
                    "可行機率": fs.boot_p(x)}
            extra = ""
            if k != "C4":
                r[k]["P(優於 C4)"] = fs.boot_p(x - s["C4"].to_numpy())
                extra = f"｜P(優於 C4) {r[k]['P(優於 C4)']:.0%}"
            print(f"  {k:<4} 每期 {x.mean():+.2%}  年化 {x.mean() * 12:+.1%}  勝率 {(x > 0).mean():.0%}  可行機率 {r[k]['可行機率']:.0%}{extra}")
        out[pname] = r
    h = pd.DataFrame(hits)
    h = h[(h["date"] >= "2015-01-01") & (h["date"] <= "2022-12-31")]
    h["group"] = np.where(h["rank"] <= 5, "1-5", "6-10")
    out["C6 命中率（2015–2022）"] = {side: {g: float(v) for g, v in grp.groupby("group")["hit"].mean().items()} for side, grp in h.groupby("side")}
    m = out["2015–2022（主要檢驗）"]["C6"]
    out["加入紙上交易"] = bool(m["可行機率"] >= 0.8 and m["每期"] > 0)
    out["取代 C4"] = bool(out["加入紙上交易"] and m["P(優於 C4)"] >= 0.8)
    print(f"C6 命中率：{out['C6 命中率（2015–2022）']}")
    print(f"加入紙上交易：{'是' if out['加入紙上交易'] else '否'}；取代 C4：{'是' if out['取代 C4'] else '否'}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

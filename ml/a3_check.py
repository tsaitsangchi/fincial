"""A3 歷史檢驗（事先設定 docs/preregistration/a3_gbdt_monthly.md 之後才跑）：GBDT 改成預測 20 個交易日。

產生 20 日分數（walk-forward，快取 data/gbdt_scores_20.pkl），再比較 A2（10 日分數）與 A3（20 日分數）的每月換股多空；
描述：C1 的模型分數換成 20 日分數。
用法：ml/.venv/bin/python ml/a3_check.py
"""

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/a3_check.json")
SCORES20 = Path("data/gbdt_scores_20.pkl")
LISTING = Path("data/futures_listing.json")
PERIODS = {"2015–2022（主要檢驗）": ("2015-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}


def scores20(raw: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    s1.HORIZON, s1.PURGE_DAYS = 20, 25
    data = s1.prepare(raw, feats)
    key = (len(data), str(data["date"].max()), hashlib.sha1(",".join(sorted(feats)).encode()).hexdigest()[:12], 20)
    if SCORES20.exists():
        k, sc = pickle.loads(SCORES20.read_bytes())
        if k == key:
            return sc
    gbdt = next(c for c in s1.candidates() if c.name == "GBDT")
    sc = s1.walk_forward(data, feats, gbdt, range(2015, int(data["date"].dt.year.max()) + 1))
    sc = sc.sort_values(["stock_id", "day"])
    sc["score"] = sc.groupby("stock_id")["score"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    SCORES20.write_bytes(pickle.dumps((key, sc)))
    return sc


def main() -> None:
    raw, sc10, pv = bt.load()  # 10 日分數（目前版本，經過版本檢查）
    _, feats = s1.load_panel()
    sc20 = scores20(raw, feats)
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    mk = fs.Market(raw, {})
    import sqlite3
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2014-10-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    mk.prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))  # 進場價（成本與權重用）
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by10 = {d: g.set_index("stock_id")["score"] for d, g in sc10.groupby("date")}
    by20 = {d: g.set_index("stock_id")["score"] for d, g in sc20.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
    keys = ("A2", "A3", "C1", "C1-20")
    prev = {k: {"long": set(), "short": set()} for k in keys}
    rows = []
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates) or a not in by_raw:
            break
        day = by_raw[a]
        uni = [s for s in day.index if s in first and first[s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        x["s10"] = by10.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x["s20"] = by20.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
            x[f] = day[f].reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[x["s10"].notna() & x["s20"].notna()].reset_index(drop=True)
        if len(x) < 2 * fs.N_SIDE:
            continue
        row = {"date": a, "分數相關": float(x["s10"].rank().corr(x["s20"].rank()))}
        xc = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)].reset_index(drop=True)

        def c1(col):
            comp = np.zeros(len(xc))
            for f, w in pt.C1_WEIGHTS.items():
                r = xc[col if f == "score" else f].rank(pct=True).fillna(0.5).to_numpy()
                comp += w * (r if w > 0 else (1 - r) * -1)
            return xc.assign(score=comp)

        frames = {"A2": x.assign(score=x["s10"]), "A3": x.assign(score=x["s20"]), "C1": c1("s10"), "C1-20": c1("s20")}
        for k, y in frames.items():
            L = s1.pick(y, prev[k]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(y, prev[k]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            gl, cl, _, prev[k]["long"] = fs.side(mk, L, i, hold, prev[k]["long"], None, 1, False, 0)
            gs, cs, _, prev[k]["short"] = fs.side(mk, S, i, hold, prev[k]["short"], None, 1, False, 0)
            row[k] = float(gl - cl - gs - cs)
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {"說明": "每期報酬 / 可行機率；當時已有股票期貨的股票、價差 1 跳動", "10 日與 20 日分數的排名相關": float(t["分數相關"].mean())}
    for pname, (lo, hi) in PERIODS.items():
        s = t[(t["date"] >= lo) & (t["date"] <= hi)]
        r = {}
        print(f"== {pname}：{len(s)} 期")
        for k in keys:
            x = s[k].to_numpy()
            r[k] = {"每期": float(x.mean()), "年化": float(x.mean() * 12), "可行機率": fs.boot_p(x)}
            print(f"  {k:<6} 每期 {x.mean():+.2%}  年化 {x.mean() * 12:+.1%}  可行機率 {r[k]['可行機率']:.0%}")
        r["P(A3 優於 A2)"] = fs.boot_p((s["A3"] - s["A2"]).to_numpy())
        r["P(C1-20 優於 C1)"] = fs.boot_p((s["C1-20"] - s["C1"]).to_numpy())
        print(f"  P(A3 優於 A2) {r['P(A3 優於 A2)']:.0%}；P(C1-20 優於 C1) {r['P(C1-20 優於 C1)']:.0%}")
        out[pname] = r
    m = out["2015–2022（主要檢驗）"]
    out["加入紙上交易"] = bool(m["A3"]["可行機率"] >= 0.8 and m["A3"]["每期"] > 0)
    out["之後改用 20 日分數"] = bool(out["加入紙上交易"] and m["P(A3 優於 A2)"] >= 0.8)
    print(f"分數排名相關 {out['10 日與 20 日分數的排名相關']:.2f}；加入紙上交易：{out['加入紙上交易']}；之後改用 20 日分數：{out['之後改用 20 日分數']}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

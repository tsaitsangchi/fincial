"""C8 歷史檢驗（事先設定 docs/preregistration/c8_sbl_short.md 之後才跑）：C4 的做空改加借券看空分數。

每月到期後換股、價差 1 跳動、等權重；換股日當時已有股票期貨的股票。主要檢驗 2015–2022，參考 2023 起。
用法：ml/.venv/bin/python ml/c8_check.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

import sys

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/c8_check.json")
LISTING = Path("data/futures_listing.json")
SBL = ("sbl_ratio", "lend_fee_20")
PERIODS = {"2015–2022（主要檢驗）": ("2015-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}


def rank(x: pd.DataFrame, f: str) -> pd.Series:
    return x[f].rank(pct=True).fillna(0.5)


def main() -> None:
    raw, _, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    mk = fs.Market(raw, {})
    con_px = __import__("sqlite3").connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2014-10-01'", con_px, params=ids)
    con_px.close()
    px["date"] = pd.to_datetime(px["date"])
    mk.prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
    prev = {k: {"long": set(), "short": set()} for k in ("C4", "C8", "SBL")}
    rows = []
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates) or a not in by_raw:
            break
        day = by_raw[a]
        uni = [s for s in day.index if s in first and first[s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        for f in (*pt.C4_WEIGHTS, *SBL):
            x[f] = day[f].reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)].reset_index(drop=True)
        if len(x) < 2 * fs.N_SIDE:
            continue
        c4 = sum(w * rank(x, f) for f, w in pt.C4_WEIGHTS.items())
        sbl = sum(0.5 * rank(x, f) for f in SBL)
        bench = float(np.nanmean([mk.hold(s, i, hold) for s in x["stock_id"]]))
        row = {"date": a, "SBL 有值比例": float(x[list(SBL)].notna().all(axis=1).mean())}
        # 做多：C4；做空：C4（分數低）／C8（C4 反向 50% ＋ 借券 50%）／只用借券
        long_score = x.assign(score=c4)
        short_scores = {"C4": c4, "C8": -(0.5 * (1 - c4.rank(pct=True)) + 0.5 * sbl), "SBL": -sbl}
        L = None
        for k, ss in short_scores.items():
            if L is None or k != "SBL":
                Lk = s1.pick(long_score, prev[k]["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(x.assign(score=ss), prev[k]["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            gl, cl, _, prev[k]["long"] = fs.side(mk, Lk, i, hold, prev[k]["long"], None, 1, False, 0)
            gs, cs, _, prev[k]["short"] = fs.side(mk, S, i, hold, prev[k]["short"], None, 1, False, 0)
            row[k] = float(gl - cl - gs - cs)
            row[f"{k} 空方超額"] = float(bench - gs)  # 做空那邊相對選股範圍的超額（正 = 空對了）
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {"說明": "每期報酬 / 可行機率；當時已有股票期貨的股票、價差 1 跳動", "借券資料有值比例": float(t["SBL 有值比例"].mean())}
    for pname, (lo, hi) in PERIODS.items():
        s = t[(t["date"] >= lo) & (t["date"] <= hi)]
        r = {}
        print(f"== {pname}：{len(s)} 期")
        for k in ("C4", "C8", "SBL"):
            x = s[k].to_numpy()
            ex = s[f"{k} 空方超額"].to_numpy()
            r[k] = {"每期": float(x.mean()), "年化": float(x.mean() * 12), "可行機率": fs.boot_p(x),
                    "空方超額每期": float(ex.mean()), "空方超額可行機率": fs.boot_p(ex)}
            extra = ""
            if k != "C4":
                r[k]["P(優於 C4)"] = fs.boot_p(x - s["C4"].to_numpy())
                extra = f"｜P(優於 C4) {r[k]['P(優於 C4)']:.0%}"
            print(f"  {k:<4} 每期 {x.mean():+.2%}  可行機率 {r[k]['可行機率']:.0%}｜空方超額 {ex.mean():+.2%}（{r[k]['空方超額可行機率']:.0%}）{extra}")
        out[pname] = r
    m = out["2015–2022（主要檢驗）"]["C8"]
    out["加入紙上交易"] = bool(m["可行機率"] >= 0.8 and m["每期"] > 0)
    out["取代 C4"] = bool(out["加入紙上交易"] and m["P(優於 C4)"] >= 0.8)
    print(f"借券資料有值比例 {out['借券資料有值比例']:.0%}；加入紙上交易：{out['加入紙上交易']}；取代 C4：{out['取代 C4']}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

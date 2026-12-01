"""同條件可行機率：所有紙上交易策略在相同條件下的歷史結果，讓「操作建議」總覽可以直接比較。

條件：2023 年起；只用有股票期貨的股票（現在掛牌的 380 檔，不看流動性，有倖存者偏差）；
股票期貨成本、價差 1 跳動；各策略用紙上交易的換股頻率（A 每 10 日、B 高波動 5 日、其餘每月到期後）；
等權重、可任意分割（C3 例外：整數口數，數字取自 ml/c3_check.py）。
仍然是看過資料之後的結果，不是獨立證據；紙上交易才是確認。

用法：ml/.venv/bin/python ml/same_basis.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import paper_trade as pt  # noqa: E402
import reversal_high_vol as rv  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/same_basis.json")
START = pd.Timestamp("2023-01-01")


def main() -> None:
    raw, feats = s1.load_panel()
    data = s1.prepare(raw, feats)
    scored = fs.load_scores(data, feats)
    allowed = set(json.loads(fs.CHECK.read_text())["all_futures"])
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2022-05-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    mk = fs.Market(raw, dict(zip(zip(px["date"], px["stock_id"]), px["close"])))
    closes = px.pivot(index="date", columns="stock_id", values="close").sort_index()
    regime = rv.high_vol_regime(mm.load(mm.DB, 1)[0]["twii_vol_20"])

    res = {}

    def put(name, t, per_year, note):
        x = t[t["date"] >= START]["net"].to_numpy()
        res[name] = {"期數": int(len(x)), "年化": float(x.mean() * per_year), "可行機率": fs.boot_p(x), "說明": note}

    put("A", fs.strategy_a(mk, scored, allowed, False, None, 1, False), 252 / 10, "每 10 日換股")
    put("A2", fs.strategy_a(mk, scored, allowed, True, None, 1, False), 12, "每月到期後換股")
    b = fs.strategy_b(mk, raw, regime, allowed, None, 1, False)
    bb = b[b["date"] >= START]
    put("B", b, len(bb) / max(1e-9, (bb["date"].max() - bb["date"].min()).days / 365.25), "高波動時期，持有 5 日")

    # C1／C2：每月到期後換股（同紙上交易），C2 另加台指期貝他對沖
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES if e >= START and (dates > e).any()})
    pv = None
    import blind_test as bt
    _, scores, pv = bt.load()
    prev = {"long": set(), "short": set()}
    c1, c2 = [], []
    for a, nxt in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[nxt] - idx[a]
        if i + 1 + hold >= len(dates):
            break
        day = raw[raw["date"] == a].set_index("stock_id")
        uni = [s for s in day.index if s in allowed]
        sc = scores[scores["date"] == a].set_index("stock_id")["score"]
        x = pd.DataFrame({"stock_id": uni, "score": sc.reindex(uni).to_numpy()})
        for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
            x[f] = day[f].reindex(uni).to_numpy()
        x["pred_vol"] = pv[pv["date"] == a].set_index("stock_id")["pred_vol"].reindex(uni).to_numpy()
        x = x[x["score"].notna() & ~(x["pred_vol"] >= pt.HIGH_RISK_VOL)]
        comp = np.zeros(len(x))
        for f, w in pt.C1_WEIGHTS.items():
            r = x[f].rank(pct=True).fillna(0.5).to_numpy()
            comp += w * (r if w > 0 else (1 - r) * -1)
        x["score"] = comp
        L = s1.pick(x, prev["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
        S = s1.pick(x, prev["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        gl, cl, _, prev["long"] = fs.side(mk, L, i, hold, prev["long"], None, 1, False, 0)
        gs, cs, _, prev["short"] = fs.side(mk, S, i, hold, prev["short"], None, 1, False, 0)
        net = gl - cl - gs - cs
        h = pt.hedge_ratio(closes, list(day.index), a, L, S)
        bench = float(np.nanmean([mk.hold(s, i, hold) for s in day.index]))
        c1.append({"date": a, "net": net})
        c2.append({"date": a, "net": net - h * bench - abs(h) * fs.HEDGE})
    put("C1", pd.DataFrame(c1), 12, "每月到期後換股")
    put("C2", pd.DataFrame(c2), 12, "每月到期後換股＋台指期貝他對沖")

    c4 = json.loads(Path("data/c4_check.json").read_text())["2023 起（參考）"]["C4"]
    res["C4"] = {"期數": c4["期數"], "年化": c4["年化"], "可行機率": c4["可行機率"], "說明": "每月到期後換股（營收年增＋外資持股變化）"}

    c6r = json.loads(Path("data/c6_check.json").read_text())["2023 起（參考）"]["C6"]
    res["C6"] = {"期數": c6r["期數"], "年化": c6r["年化"], "可行機率": c6r["可行機率"], "說明": "每月到期後換股（C4 ＋ 營收細化 ＋ 產業中立；當時名單）"}

    c8r = json.loads(Path("data/c8_check.json").read_text())["2023 起（參考）"]["C8"]
    res["C8"] = {"期數": 46, "年化": c8r["年化"], "可行機率": c8r["可行機率"], "說明": "每月到期後換股（C4 ＋ 借券放空；當時名單）"}

    c7r = json.loads(Path("data/c6_check.json").read_text())["2023 起（參考）"]["C6a"]
    res["C7"] = {"期數": c7r["期數"], "年化": c7r["年化"], "可行機率": c7r["可行機率"], "說明": "每月到期後換股（C4 ＋ 營收細化；當時名單）"}

    c5 = json.loads(Path("data/c5_check.json").read_text())["現在名單（380 檔）"]["2023 起（參考）"]
    for k in pt.C5_CAPITALS:
        res[k] = {"期數": c5[k]["期數"], "年化": c5[k]["年化"], "可行機率": c5[k]["可行機率"], "說明": "每月到期後換股、整數口數（C4 選股）"}

    c3 = json.loads(Path("data/c3_check.json").read_text())["有股票期貨（380 檔）"]
    for k in pt.C3_CAPITALS:
        res[k] = {"期數": c3["期數"], "年化": c3[k]["年化"], "可行機率": c3[k]["可行機率"], "說明": "每月到期後換股、整數口數"}

    OUT.write_text(json.dumps({"條件": "2023 起、只用有股票期貨的股票、價差 1 跳動", "策略": res}, ensure_ascii=False, indent=1))
    for k, v in sorted(res.items(), key=lambda kv: -kv[1]["可行機率"]):
        print(f"  {k:<8} 可行機率 {v['可行機率']:.0%}  年化 {v['年化']:+.1%}  {v['期數']} 期  {v['說明']}")
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

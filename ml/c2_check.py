"""C2 描述性回測（事先設定之後才跑）：2023 起 94 期 C1 選股（盲測同一批），有無台指期貝他對沖。"""
import json, sqlite3, sys
sys.path.insert(0, "ml")
import numpy as np, pandas as pd
import blind_test as bt, futures_strategies as fs, stock_model as s1
from paper_trade import hedge_ratio

raw, scores, pv = bt.load()
res = pd.DataFrame(json.loads(open("data/blind_test_result.json").read())["periods"])
mk = fs.Market(raw, {})
con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
ids = sorted(raw["stock_id"].unique())
px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?'*len(ids))}) AND date >= '2022-05-01'", con, params=ids)
con.close(); px["date"] = pd.to_datetime(px["date"])
closes = px.pivot(index="date", columns="stock_id", values="close").sort_index()
idx = {d: i for i, d in enumerate(mk.dates)}
rows = []
for _, row in res.iterrows():
    d = pd.Timestamp(row["date"]); i = idx[d]
    day = raw[raw["date"] == d].set_index("stock_id")
    universe = day.index.tolist()
    sc = scores[scores["date"] == d].set_index("stock_id")["score"]
    x = pd.DataFrame({"score": sc.reindex(universe)})
    for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
        x[f] = day[f].reindex(universe)
    x["pred_vol"] = pv[pv["date"] == d].set_index("stock_id")["pred_vol"].reindex(universe)
    x = x[x["score"].notna() & ~(x["pred_vol"] >= 0.8)]
    comp = sum(w * x[f].rank(pct=True).fillna(0.5) for f, w in {"score": .5, "foreign_ratio_chg_60": .2, "foreign_ratio": .1, "rev_yoy": .1}.items())
    comp = (comp + 0.1 * (1 - x["accruals_ttm"].rank(pct=True).fillna(0.5))).sort_values()
    L, S = comp.index[-10:].tolist(), comp.index[:10].tolist()
    h = hedge_ratio(closes, universe, d, L, S)
    b = float(np.nanmean([mk.hold(s, i, 10) for s in universe]))
    rows.append({"date": d, "C1": row["C1"], "h": h, "bench": b, "C2": row["C1"] - h * b - abs(h) * fs.HEDGE})
t = pd.DataFrame(rows)
for k in ("C1", "C2"):
    x = t[k].to_numpy()
    print(f"{k}: 每期 {x.mean():+.2%}  標準差 {x.std(ddof=1):.2%}  年化 {x.mean()*25.2:+.1%}  可行機率 {fs.boot_p(x):.0%}")
print(f"h 平均 {t.h.mean():+.2f}（範圍 {t.h.min():+.2f}～{t.h.max():+.2f}）；h 與大盤同期報酬相關 {np.corrcoef(t.h, t.bench)[0,1]:+.2f}")
print(f"P(C2 > C1) {fs.boot_p((t.C2 - t.C1).to_numpy()):.0%}；C1 與大盤相關 {np.corrcoef(t.C1, t.bench)[0,1]:+.2f}，C2 與大盤相關 {np.corrcoef(t.C2, t.bench)[0,1]:+.2f}")

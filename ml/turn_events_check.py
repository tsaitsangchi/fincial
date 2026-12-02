"""個股確認轉向之後 20 個交易日的表現（描述性分析：看過資料才看的，不算正式驗證；結果記在 docs/FEASIBILITY.md）。
報酬：t（確認日）收盤後決定、t+1 開盤進、t+21 開盤出（含息還原），減加權指數含息報酬（開盤值）。"""
import sqlite3, sys
import numpy as np, pandas as pd
sys.path.insert(0, "ml")
import stock_model as s1, stock_turning as st, stock_turning_check as stc, turning_points as tp
from returns import Returns

H = 20
raw, _ = s1.load_panel()
dates = np.array(sorted(raw["date"].unique()))
member = set(zip(raw["date"], raw["stock_id"]))
con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'", con).set_index("date")["value"]
px = pd.read_sql("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX'", con).set_index("date")
tro = (tri * px["open"] / px["close"]).dropna(); tro.index = pd.to_datetime(tro.index)
ids = sorted(raw["stock_id"].unique())
rt = Returns(con, ids, dates)
pos = {pd.Timestamp(d): i for i, d in enumerate(dates)}
ev, state_days = [], []
for sid in ids:
    b = stc.stock_frame(con, sid)
    if b is None:
        continue
    c = b["close"]; d = tp.indicators(b)
    th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)
    state, pts = st.zigzag_var(c, th)
    for typ, pd_, pv, cd in pts:
        cd = pd.Timestamp(cd)
        if cd < pd.Timestamp("2016-01-01") or (cd, sid) not in member or cd not in pos:
            continue
        i = pos[cd]
        if i + 1 + H >= len(dates):
            continue
        r = rt.hold(sid, i, H)
        e0, e1 = pd.Timestamp(dates[i + 1]), pd.Timestamp(dates[i + 1 + H])
        if np.isnan(r) or e0 not in tro.index or e1 not in tro.index:
            continue
        ex = r - (tro[e1] / tro[e0] - 1)
        ev.append({"sid": sid, "date": cd, "turn": "轉成上漲" if typ == "L" else "轉成下跌", "ret": r, "excess": ex,
                   "move_at_confirm": float(c[cd] / pv - 1), "th": float(th[cd])})
e = pd.DataFrame(ev)
e["period"] = np.where(e["date"] >= pd.Timestamp("2021-01-01"), "2021 起", "2016–2020")
print(f"確認轉向的事件：{len(e):,} 次（{e['sid'].nunique()} 檔，2016 起，當時在選股範圍內）")
for (per, turn), g in e.groupby(["period", "turn"]):
    sign = 1 if turn == "轉成上漲" else -1
    print(f"  {per} {turn}：{len(g):>4} 次｜之後 20 日比大盤 平均 {g['excess'].mean():+.2%}、中位數 {g['excess'].median():+.2%}｜"
          f"往轉向的方向走（比大盤）的比例 {(sign * g['excess'] > 0).mean():.0%}｜股價本身漲超過 10% 的比例 {(g['ret'] > 0.10).mean():.0%}、"
          f"跌超過 10% 的比例 {(g['ret'] < -0.10).mean():.0%}｜確認時已離轉折點 {g['move_at_confirm'].abs().mean():.0%}")
# 依月份 bootstrap：轉成上漲 − 轉成下跌（2021 起）
t = e[e["period"] == "2021 起"]
m = t.groupby([t["date"].dt.to_period("M"), "turn"])["excess"].mean().unstack().dropna()
diff = (m["轉成上漲"] - m["轉成下跌"]).to_numpy()
rng = np.random.default_rng(1)
boot = np.array([rng.choice(diff, len(diff)).mean() for _ in range(5000)])
print(f"2021 起，每月「轉成上漲」減「轉成下跌」：平均 {diff.mean():+.2%}（{len(diff)} 個月），P(大於 0) {(boot > 0).mean():.0%}")

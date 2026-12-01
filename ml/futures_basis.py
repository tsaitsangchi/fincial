"""股票期貨與現股的報酬差：回測用現股的含息報酬代替期貨報酬，這裡用實際期貨價格檢查是否高估。

做法
1. 重建 C4 的歷史選股（2015 起，每月到期後換股，只用換股日當時已有股票期貨的股票）。
2. 每一筆持有：進場日（換股日的下一個交易日）開盤 → 下次到期日，用該月份的期貨契約（一般交易時段）：
   - 期貨報酬 = 到期日結算價（沒有時用收盤價）÷ 進場日開盤價 − 1
   - 現股報酬 = 同一段期間的含息報酬（開盤進、到期日收盤出；同 ml/returns.py 的還原方式）
   - 差 = 期貨 − 現股。做多時差為正有利，做空時差為正不利。
3. 持有期間有除權息的分開統計：期交所會把既有部位轉成調整契約，標準代號的價格會反映除息，
   但實際持有人透過調整契約拿回股利，所以這些筆只做參考。

用法：
  ml/.venv/bin/python ml/futures_basis.py fetch     # 下載期貨價格（可中斷續跑；需要 FINMIND_TOKEN）
  ml/.venv/bin/python ml/futures_basis.py analyze   # 計算報酬差，寫入 data/futures_basis.json
"""

import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_futures_check as sfc  # noqa: E402
import stock_model as s1  # noqa: E402

LISTING = Path("data/futures_listing.json")
CACHE = Path("data/futures_px.pkl")
OUT = Path("data/futures_basis.json")
PICKS = Path("data/futures_basis_picks.pkl")


def picks() -> pd.DataFrame:
    """C4 的歷史持有：signal、entry、expiry、stock_id、side、prev（上一期已持有）。"""
    if PICKS.exists():
        return pd.read_pickle(PICKS)
    raw, _, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    dates = np.array(sorted(raw["date"].unique()))
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    exp = [e for e in fs.EXPIRIES if e >= pd.Timestamp("2015-01-01")]
    prev = {"long": set(), "short": set()}
    rows = []
    for e0, e1 in zip(exp[:-1], exp[1:]):
        later = dates[dates > e0]
        if len(later) < 2 or e1 > dates[-1]:
            break
        a, entry = pd.Timestamp(later[0]), pd.Timestamp(later[1])
        if a not in by_raw:
            continue
        day = by_raw[a]
        uni = [s for s in day.index if s in first and first[s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        for f in pt.C4_WEIGHTS:
            x[f] = day[f].reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)]
        if len(x) < 2 * fs.N_SIDE:
            continue
        x = x.assign(score=sum(w * x[f].rank(pct=True).fillna(0.5) for f, w in pt.C4_WEIGHTS.items()))
        for side_name, asc in (("long", False), ("short", True)):
            ids = s1.pick(x, prev[side_name], fs.N_SIDE, 30, ascending=asc)["stock_id"].tolist()
            for s in ids:
                rows.append({"signal": a, "entry": entry, "expiry": pd.Timestamp(e1), "stock_id": s, "side": side_name,
                             "prev": s in prev[side_name]})
            prev[side_name] = set(ids)
    t = pd.DataFrame(rows)
    t.to_pickle(PICKS)
    return t


def windows(t: pd.DataFrame) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """每檔股票連續持有的期間合併成一個下載區間。"""
    out = []
    for s, g in t.groupby("stock_id"):
        g = g.sort_values("entry")
        start, end = None, None
        for a, b in zip(g["entry"], g["expiry"]):
            if start is not None and a <= end + pd.Timedelta(days=10):
                end = max(end, b)
                continue
            if start is not None:
                out.append((s, start, end))
            start, end = a, b
        out.append((s, start, end))
    return out


def fetch() -> None:
    t = picks()
    codes = {s: v["code"] for s, v in json.loads(LISTING.read_text()).items()}
    w = [x for x in windows(t) if x[0] in codes]
    cache = pickle.loads(CACHE.read_bytes()) if CACHE.exists() else {}
    todo = [x for x in w if (x[0], str(x[1].date()), str(x[2].date())) not in cache]
    print(f"{t['stock_id'].nunique()} 檔、{len(t)} 筆持有、{len(w)} 個下載區間，尚需 {len(todo)} 個", flush=True)
    keep = ["date", "contract_date", "open", "close", "settlement_price", "volume", "trading_session"]
    for k, (s, a, b) in enumerate(todo, 1):
        rows = sfc.fetch("TaiwanFuturesDaily", data_id=codes[s], start_date=str(a.date()), end_date=str(b.date()))
        df = pd.DataFrame(rows)
        cache[(s, str(a.date()), str(b.date()))] = df[[c for c in keep if c in df]] if len(df) else df
        if k % 25 == 0 or k == len(todo):
            CACHE.write_bytes(pickle.dumps(cache))
            print(f"  [{k}/{len(todo)}] {s} {codes[s]} {a.date()}～{b.date()}：{len(df)} 筆", flush=True)
    print("下載完成")


def stock_window(con, ids, cal) -> dict:
    """含息還原的開盤與收盤（同 ml/returns.py 的因子，不處理價格斷點）。"""
    q = lambda sql: pd.read_sql(sql + f" WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2014-12-01'", con, params=list(ids))  # noqa: E731
    bars = q("SELECT stock_id, date, open, close, volume FROM daily_bars")
    ev = pd.concat([q("SELECT stock_id, date, before_price, reference_price FROM dividend_events"),
                    q("SELECT stock_id, date, before_price, reference_price FROM corporate_actions")])
    for df in (bars, ev):
        df["date"] = pd.to_datetime(df["date"])
    ev = ev[(ev["before_price"] > 0) & (ev["reference_price"] > 0)]
    factor = (ev["reference_price"] / ev["before_price"]).groupby([ev["stock_id"], ev["date"]]).prod().to_dict()
    out = {}
    for s, g in bars[(bars["volume"] > 0) & (bars["close"] > 0)].sort_values("date").groupby("stock_id"):
        tr, pc, o_adj, c_adj = 1.0, None, {}, {}
        for d, o, c in zip(g["date"], g["open"], g["close"]):
            if pc is not None:
                tr *= c / (pc * factor.get((s, d), 1.0))
            o_adj[d], c_adj[d] = o * tr / c, tr
            pc = c
        out[s] = (o_adj, c_adj)
    return out


def analyze() -> None:
    t = picks()
    cache = pickle.loads(CACHE.read_bytes())
    fut = {}
    for (s, _, _), df in cache.items():
        if len(df):
            fut.setdefault(s, []).append(df)
    fut = {s: pd.concat(v).drop_duplicates(["date", "contract_date", "trading_session"]) for s, v in fut.items()}
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    divs = pd.read_sql("SELECT stock_id, date FROM dividend_events", con)
    divs["date"] = pd.to_datetime(divs["date"])
    sw = stock_window(con, sorted(t["stock_id"].unique()), None)
    con.close()
    res = []
    for r in t.itertuples():
        f = fut.get(r.stock_id)
        if f is None:
            continue
        f = f[(f.get("trading_session", "position") == "position") & (f["contract_date"].astype(str) == r.expiry.strftime("%Y%m"))]
        f = f.assign(date=pd.to_datetime(f["date"])).set_index("date")
        if r.entry not in f.index or r.expiry not in f.index:
            continue
        fo = float(f.loc[r.entry, "open"])
        fx = float(f.loc[r.expiry, "settlement_price"]) if f.loc[r.expiry, "settlement_price"] > 0 else float(f.loc[r.expiry, "close"])
        o_adj, c_adj = sw.get(r.stock_id, ({}, {}))
        so, sx = o_adj.get(r.entry), c_adj.get(r.expiry)
        if not fo or fo <= 0 or not fx or fx <= 0 or so is None or sx is None or so <= 0:
            continue
        rf, rs = fx / fo - 1, sx / so - 1
        exdiv = bool(((divs["stock_id"] == r.stock_id) & (divs["date"] > r.entry) & (divs["date"] <= r.expiry)).any())
        res.append({"signal": r.signal, "stock_id": r.stock_id, "side": r.side, "期貨": rf, "現股": rs, "差": rf - rs, "除權息": exdiv,
                    "進場量": float(f.loc[r.entry, "volume"])})
    d = pd.DataFrame(res)
    clean = d[~d["除權息"] & (d["差"].abs() < 0.2)]
    out = {"筆數": int(len(d)), "可比對比例": float(len(d) / len(t)), "除權息筆數": int(d["除權息"].sum())}
    for name, g in (("不含除權息", clean), ("含除權息（參考）", d[d["除權息"]])):
        out[name] = {side: {"筆數": int(len(x)), "平均差": float(x["差"].mean()), "中位數差": float(x["差"].median())}
                     for side, x in g.groupby("side")}
    # 對策略的影響：每期 等權重 (做多平均差 − 做空平均差)
    per = clean.groupby(["signal", "side"])["差"].mean().unstack()
    impact = (per.get("long", 0) - per.get("short", 0)).dropna()
    out["每期影響"] = {"期數": int(len(impact)), "平均": float(impact.mean()), "可行機率（影響 > 0）": fs.boot_p(impact.to_numpy())}
    for y0, y1, name in ((2015, 2022, "2015–2022"), (2023, 2100, "2023 起")):
        x = impact[(impact.index.year >= y0) & (impact.index.year <= y1)]
        out["每期影響"][name] = float(x.mean())
    # 套回 C4（ml/c6_check.py 的每期報酬，當時名單）：每期加上期貨與現股的差；缺的期數以全期平均補
    periods = Path("data/c6_check_periods.pkl")
    if periods.exists():
        t4 = pd.read_pickle(periods)[["date", "C4"]].dropna()
        adj = t4["date"].map(impact).fillna(impact.mean())
        out["C4 套用後"] = {}
        for name, (lo, hi) in {"2015–2022": ("2015-01-01", "2022-12-31"), "2023 起": ("2023-01-01", "2100-01-01")}.items():
            m = (t4["date"] >= lo) & (t4["date"] <= hi)
            a, b = t4.loc[m, "C4"].to_numpy(), (t4.loc[m, "C4"] + adj[m]).to_numpy()
            out["C4 套用後"][name] = {"原本每期": float(a.mean()), "原本可行機率": fs.boot_p(a), "期貨每期": float(b.mean()), "期貨可行機率": fs.boot_p(b)}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    {"fetch": fetch, "analyze": analyze, "picks": lambda: print(len(windows(picks())), "個下載區間")}[sys.argv[1]]()

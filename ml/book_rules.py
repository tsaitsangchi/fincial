"""把書裡的方法變成數字，用台股過去的資料檢驗（事先設定：docs/preregistration/book_rules.md，2026-12-04）。

個股四項（驗證期 2015–2022，門檻同前幾輪：年化淨超額 ≥ +3%、≥ 6/8 年、夏普 ≥ 0.5；2023 年以後只描述）：
  G1 Graham 防禦型 7 條（符合條數前 20%）　G2 Graham 3 年平均盈餘本益比最低 20%
  F1 Fisher 成長（營收 3 年成長、營業利益率、利益率 3 年變化）　T1 海龜第二系統（55 日新高進、20 日新低出）
大盤：Marks 量體溫（過熱 → 20 日內跌 ≥ 8%、過冷 → 20 日內漲 ≥ 8%），2008–2022。
樣本外：借券費率和之後 20 日超額的 IC，2023 年起。
只讀資料庫；結果印出並存 data/book_rules.json。

用法：ml/.venv/bin/python ml/book_rules.py [--self-test]
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import stock_model as s1
import stock_slow as ss
import stock_weighted as s3
import turning_points as tp

OUT = Path("data/book_rules.json")
RULE = "docs/preregistration/book_rules.md"
VALID = ("2015-01-01", "2022-12-31")
LATER = ("2023-01-01", "2026-12-31")
G1_FROM = "2015-04-01"  # 原設定：以為財報從 2005 年起、可湊滿 10 年（實際從 2013 年起，見事先設定的更正）
DIV_FROM = 2004  # 原設定：以為現金除息紀錄從 2003 年下半年起
FS_FROM = 2013  # 更正版：財報實際從 2013 年起才齊
DIV_FROM_FIX = 2005  # 更正版：現金除息紀錄實際從 2005 年起才齊
CASH_KINDS = ("息", "權息", "除息", "除權息")
FIN = ["fs:IncomeAfterTaxes", "fs:Revenue", "fs:OperatingIncome",
       "bs:CurrentAssets", "bs:CurrentLiabilities", "bs:LongtermBorrowings", "bs:BondsPayable"]
TOP = 0.8  # 前 20%
MKT = ("2008-01-01", "2022-12-31")
MKT_SPLIT = "2016-01-01"
MIN_HIST = 500
BLOCK, BOOT, SEED = 60, 2000, 20261204
HOT, COLD = 0.8, 0.2


# ---------------------------------------------------------------- 財報
def qkeys(end: pd.Timestamp, n: int) -> list[pd.Timestamp]:
    """end（季底）往前 n 季的季底，含 end。"""
    p = pd.Period(end, "Q")
    return [(p - k).end_time.normalize() for k in range(n)]


def ttm(q: dict, end: pd.Timestamp | None) -> float:
    if end is None:
        return np.nan
    ks = qkeys(end, 4)
    return float(sum(q[k] for k in ks)) if all(k in q for k in ks) else np.nan


def annual(q: dict, y: int) -> float:
    ks = [pd.Timestamp(f"{y}-{md}") for md in ("03-31", "06-30", "09-30", "12-31")]
    return float(sum(q[k] for k in ks)) if all(k in q for k in ks) else np.nan


class Fin:
    """一檔股票的季資料；seen(name, f)：f 當天已經公布的 {季底: 數值}。"""

    def __init__(self, rows: pd.DataFrame):
        self.t = {k: g.sort_values("date") for k, g in rows.groupby("series")}

    def seen(self, name: str, f: pd.Timestamp) -> dict:
        g = self.t.get(name)
        if g is None:
            return {}
        g = g[g["available"] <= f]
        return dict(zip(g["date"], g["value"]))


def graham(fin: Fin, cash_years: set[int], per: float, pbr: float, f: pd.Timestamp, fixed: bool = False) -> dict:
    """7 條各自是否符合，以及 3 年平均盈餘本益比（pe3）。fixed=True 是更正版（年數改成資料有的期間，門檻不變）。"""
    ni = fin.seen("fs:IncomeAfterTaxes", f)
    last_fy = max((d.year for d in ni if d.month == 12), default=None)
    first = max(FS_FROM, last_fy - 9) if (fixed and last_fy) else (last_fy - 9 if last_fy else 0)
    years = list(range(first, last_fy + 1)) if last_fy else []
    ann = {y: annual(ni, y) for y in years}
    ca, cl = fin.seen("bs:CurrentAssets", f), fin.seen("bs:CurrentLiabilities", f)
    lq = max(set(ca) & set(cl), default=None)
    c2 = False
    if lq is not None and cl[lq] > 0:
        lb, bp = fin.seen("bs:LongtermBorrowings", f), fin.seen("bs:BondsPayable", f)
        ltd = float(np.nan_to_num(lb.get(lq, 0.0))) + float(np.nan_to_num(bp.get(lq, 0.0)))
        c2 = bool(ca[lq] / cl[lq] >= 2 and ltd <= ca[lq] - cl[lq])
    if not fixed:
        c3 = len(years) == 10 and all(np.isfinite(ann[y]) and ann[y] > 0 for y in years)
        c4 = all(y in cash_years for y in range(DIV_FROM, f.year))
        end3 = [ann[y] for y in years[-3:]]
        start3 = [ann[y] for y in years[:3]]
        a_end = float(np.mean(end3)) if len(end3) == 3 and np.all(np.isfinite(end3)) else np.nan
        a_start = float(np.mean(start3)) if len(start3) == 3 and np.all(np.isfinite(start3)) else np.nan
        c5 = bool(np.isfinite(a_end) and np.isfinite(a_start) and a_start > 0 and a_end >= a_start * 4 / 3)
        a_pe = a_end
    else:
        vals = [ann[y] for y in years]
        full = len(vals) > 0 and bool(np.all(np.isfinite(vals)))
        n = len(vals)
        c3 = bool(full and n >= 2 and all(v > 0 for v in vals))
        c4 = all(y in cash_years for y in range(DIV_FROM_FIX, f.year))
        if full and n >= 6:
            a_start, a_end, gap = float(np.mean(vals[:3])), float(np.mean(vals[-3:])), n - 3
        elif full and n >= 2:
            a_start, a_end, gap = vals[0], vals[-1], n - 1
        else:
            a_start, a_end, gap = np.nan, np.nan, 0
        c5 = bool(np.isfinite(a_start) and a_start > 0 and a_end >= a_start * (4 / 3) ** (gap / 7))
        last3 = vals[-3:]
        a_pe = float(np.mean(last3)) if len(last3) >= 1 and np.all(np.isfinite(last3)) else np.nan
    t = ttm(ni, max(ni, default=None))
    ok = per is not None and np.isfinite(per) and per > 0 and np.isfinite(t) and t > 0 and np.isfinite(a_pe) and a_pe > 0
    pe3 = per * t / a_pe if ok else np.nan
    c6 = bool(np.isfinite(pe3) and pe3 <= 15)
    good_pb = pbr is not None and np.isfinite(pbr) and pbr > 0
    c7 = bool(good_pb and (pbr <= 1.5 or (np.isfinite(pe3) and pe3 * pbr <= 22.5)))
    crit = [True, c2, c3, c4, c5, c6, c7]
    return {"count": int(sum(crit)), "all7": all(crit), "pe3": pe3,
            "pe3_pb": pe3 * pbr if (np.isfinite(pe3) and good_pb) else np.nan, **{f"c{i + 1}": c for i, c in enumerate(crit)}}


def fisher(fin: Fin, f: pd.Timestamp) -> dict:
    rev, oi = fin.seen("fs:Revenue", f), fin.seen("fs:OperatingIncome", f)
    last = max(set(rev) & set(oi), default=None)
    if last is None:
        return {"rev_g3": np.nan, "opm": np.nan, "opm_d3": np.nan}
    old = qkeys(last, 13)[-1]
    r_now, r_old = ttm(rev, last), ttm(rev, old)
    o_now, o_old = ttm(oi, last), ttm(oi, old)
    opm = o_now / r_now if np.isfinite(r_now) and r_now > 0 else np.nan
    opm_old = o_old / r_old if np.isfinite(r_old) and r_old > 0 else np.nan
    return {"rev_g3": r_now / r_old - 1 if np.isfinite(r_now) and np.isfinite(r_old) and r_old > 0 else np.nan,
            "opm": opm, "opm_d3": opm - opm_old}


def turtle_state(close: pd.Series) -> pd.Series:
    """海龟第二系統：收盤創 55 日新高進場、收盤跌破 20 日新低出場；回傳每天收盤後是否在場內（1／0）。"""
    entry = close >= close.shift(1).rolling(55).max()
    exit_ = close <= close.shift(1).rolling(20).min()
    s = pd.Series(np.where(entry, 1.0, np.where(exit_, 0.0, np.nan)), index=close.index)
    return s.ffill().fillna(0.0)


# ---------------------------------------------------------------- 個股
def formation_days(raw: pd.DataFrame) -> pd.Series:
    return raw.groupby(raw["date"].dt.to_period("M"))["date"].min().reset_index(drop=True)


def stock_scores(con, raw: pd.DataFrame, days: pd.Series) -> pd.DataFrame:
    """每個換股日、選股範圍內每檔股票的 G1、G2、F1、T1 數字。"""
    uni = raw[raw["date"].isin(set(days))][["date", "stock_id"]]
    ids = sorted(uni["stock_id"].unique())
    q = f"SELECT stock_id, series, date, available, value FROM stock_series WHERE series IN ({','.join('?' * len(FIN))})"
    fin_rows = pd.read_sql(q, con, params=FIN, parse_dates=["date", "available"])
    fin_rows = fin_rows[fin_rows["stock_id"].isin(ids)]
    fins = {sid: Fin(g) for sid, g in fin_rows.groupby("stock_id")}
    dv = pd.read_sql(f"SELECT stock_id, date FROM dividend_events WHERE kind IN ({','.join('?' * len(CASH_KINDS))})",
                     con, params=CASH_KINDS, parse_dates=["date"])
    cash = {sid: g for sid, g in dv.groupby("stock_id")["date"]}
    dl = sorted({str(d.date()) for d in days})
    val = pd.read_sql(f"SELECT stock_id, date, per, pbr FROM stock_valuation WHERE date IN ({','.join('?' * len(dl))})",
                      con, params=dl, parse_dates=["date"]).set_index(["date", "stock_id"])
    states = {}
    for sid in ids:
        r = tp.adj_returns(con, sid)
        if len(r) > 60:
            states[sid] = turtle_state((1 + r).cumprod())
    rows = []
    empty = Fin(pd.DataFrame(columns=["series", "date", "available", "value"]))
    for f, g in uni.groupby("date"):
        for sid in g["stock_id"]:
            fin = fins.get(sid, empty)
            yrs = {d.year for d in cash[sid] if d <= f} if sid in cash else set()
            per, pbr = (val.loc[(f, sid)].tolist() if (f, sid) in val.index else (np.nan, np.nan))
            st = states.get(sid)
            on = float(st.asof(f)) if st is not None and len(st) and st.index[0] <= f else np.nan
            fix = {f"{k}_fix": v for k, v in graham(fin, yrs, per, pbr, f, fixed=True).items()}
            rows.append({"date": f, "stock_id": sid, **graham(fin, yrs, per, pbr, f), **fix, **fisher(fin, f), "turtle": on})
    return pd.DataFrame(rows)


def picks(sc: pd.DataFrame) -> dict[str, pd.Series]:
    """每個規則在每個換股日挑中的股票（True／False），index 對齊 sc。"""
    by = sc.groupby("date")
    top = lambda v: v.rank(pct=True) > TOP  # noqa: E731（缺值排不到）
    g1 = sc["count"] - 1e-3 * by["pe3_pb"].rank(pct=True).fillna(1.0)
    pe3 = sc["pe3"].where(sc["pe3"] > 0)
    g1f = sc["count_fix"] - 1e-3 * by["pe3_pb_fix"].rank(pct=True).fillna(1.0)
    pe3f = sc["pe3_fix"].where(sc["pe3_fix"] > 0)
    fis = sum(by[c].rank(pct=True).fillna(0.5) for c in ("rev_g3", "opm", "opm_d3")) / 3
    return {
        "G1 Graham 7 條（條數前 20%）": g1.groupby(sc["date"]).transform(top),
        "G2 Graham 本益比最低 20%": (-pe3).groupby(sc["date"]).transform(top),
        "F1 Fisher 成長前 20%": fis.groupby(sc["date"]).transform(top),
        "T1 海龟第二系統（在場內）": sc["turtle"] == 1,
        "G1 描述：7 條全部符合": sc["all7"].astype(bool),
        "G1b 更正版：Graham 7 條（條數前 20%）": g1f.groupby(sc["date"]).transform(top),
        "G2b 更正版：本益比最低 20%": (-pe3f).groupby(sc["date"]).transform(top),
        "G1b 描述：7 條全部符合（更正版）": sc["all7_fix"].astype(bool),
    }


def simulate(base: pd.DataFrame, sc: pd.DataFrame, pick: pd.Series, start: str, end: str) -> tuple[dict, dict]:
    r = base[(base["date"] >= start) & (base["date"] <= end)].copy()
    sel = sc.loc[pick.fillna(False).astype(bool), ["date", "stock_id"]].assign(pick=True)
    r = r.merge(sel, on=["date", "stock_id"], how="left")
    r["score"] = np.where(r["pick"].fillna(False).astype(bool), 0.5, -0.5)  # 都沒挑到的月份：同分 → 100 檔等權重
    p = ss.simulate_monthly(r, long_only=True)
    res, per_year = s3.summarize(p, s3.Config(1.0, True))
    n = sel[(sel["date"] >= start) & (sel["date"] <= end)].groupby("date").size()
    res["平均檔數"] = float(n.reindex(sorted(r.loc[r["date"].isin(sc["date"]), "date"].unique()), fill_value=0).mean())
    return res, {int(y): float(v) for y, v in per_year.items()}


# ---------------------------------------------------------------- 大盤
def temperature(con) -> pd.DataFrame:
    tx = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date", con,
                     parse_dates=["date"]).set_index("date")
    mg = pd.read_sql("SELECT stock_id, date, margin_balance FROM stock_margin WHERE margin_balance > 0", con, parse_dates=["date"])
    m = mg.pivot(index="date", columns="stock_id", values="margin_balance").reindex(tx.index)
    margin = m.pct_change(60, fill_method=None).median(axis=1)
    pb = pd.read_sql("SELECT date, pbr FROM stock_valuation WHERE pbr > 0", con, parse_dates=["date"])
    pbr = pb.groupby("date")["pbr"].median().reindex(tx.index)
    comp = pd.DataFrame({
        "漲幅250": tx["close"] / tx["close"].shift(250) - 1,
        "融資60": margin,
        "淨值比": pbr,
        "量能": tx["volume"].rolling(20).mean() / tx["volume"].rolling(250).mean(),
    })
    pct = pd.DataFrame({c: expanding_pct(comp[c]) for c in comp})
    out = pd.DataFrame({"temp": pct.mean(axis=1).where(pct.notna().sum(axis=1) >= 3)})
    out["dn"] = (tp.fwd_min(tx["close"], 20) <= -0.08).where(tp.fwd_min(tx["close"], 20).notna())
    out["up"] = (tp.fwd_max(tx["close"], 20) >= 0.08).where(tp.fwd_max(tx["close"], 20).notna())
    return pd.concat([out, pct], axis=1)


def expanding_pct(x: pd.Series) -> pd.Series:
    """每天和自己過去（含當天）比的百分位；有值的天數滿 MIN_HIST 才算。"""
    v = x.dropna()
    out, seen = [], []
    import bisect
    for val in v.to_numpy():
        bisect.insort(seen, val)
        out.append(bisect.bisect_right(seen, val) / len(seen) if len(seen) >= MIN_HIST else np.nan)
    return pd.Series(out, index=v.index).reindex(x.index)


def boot_ci(flag: np.ndarray, y: np.ndarray, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y)
    nb = int(np.ceil(n / BLOCK))
    diffs = []
    for _ in range(BOOT):
        idx = (rng.integers(0, n - BLOCK + 1, nb)[:, None] + np.arange(BLOCK)).ravel()[:n]
        f, yy = flag[idx], y[idx]
        if f.any() and (~f).any():
            diffs.append(yy[f].mean() - yy[~f].mean())
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def market_test(t: pd.DataFrame) -> dict:
    out = {}
    for name, col, side in (("過熱 → 20 日內跌 ≥ 8%", "dn", "hot"), ("過冷 → 20 日內漲 ≥ 8%", "up", "cold")):
        def stats(d: pd.DataFrame) -> dict:
            d = d.dropna(subset=["temp", col])
            flag = (d["temp"] >= HOT) if side == "hot" else (d["temp"] <= COLD)
            y = d[col].astype(float)
            a, b = y[flag].mean(), y[~flag].mean()
            return {"天數": int(len(d)), "訊號天數": int(flag.sum()), "訊號時": float(a), "其他時候": float(b),
                    "倍數": float(a / b) if b > 0 else np.nan, "flag": flag.to_numpy(), "y": y.to_numpy()}
        whole = t[(t.index >= MKT[0]) & (t.index <= MKT[1])]
        s = stats(whole)
        lo, hi = boot_ci(s.pop("flag"), s.pop("y"), SEED + len(col))
        halves = [stats(whole[whole.index < MKT_SPLIT]), stats(whole[whole.index >= MKT_SPLIT])]
        for h in halves:
            h.pop("flag"), h.pop("y")
        later = stats(t[t.index >= LATER[0]])
        later.pop("flag"), later.pop("y")
        passed = bool(s["倍數"] >= 1.5 and lo > 0 and all(h["訊號時"] > h["其他時候"] for h in halves))
        out[name] = {**s, "差的95%範圍": [lo, hi], "前半": halves[0], "後半": halves[1], "2023以後（描述）": later, "通過": passed}
    return out


# ---------------------------------------------------------------- 借券費率（樣本外）
def lend_test(raw: pd.DataFrame, days: pd.Series) -> dict:
    d = raw[raw["date"].isin(set(days)) & (raw["date"] >= LATER[0])][["date", "stock_id", "lend_fee_20", "excess_20"]]
    d = d.dropna()
    ic = d.groupby("date").apply(lambda g: g["lend_fee_20"].rank().corr(g["excess_20"].rank()) if len(g) > 10 else np.nan).dropna()
    t = float(ic.mean() / (ic.std(ddof=1) / np.sqrt(len(ic))))
    by_year = ic.groupby(ic.index.year).mean()
    hi = d[d.groupby("date")["lend_fee_20"].rank(pct=True) > TOP]
    ex = (hi.groupby("date")["excess_20"].mean() - d.groupby("date")["excess_20"].mean()).dropna()
    passed = bool(ic.mean() < 0 and t <= -2 and (by_year < 0).sum() >= 3)
    return {"月數": int(len(ic)), "平均IC": float(ic.mean()), "t": t, "各年IC": {int(k): float(v) for k, v in by_year.items()},
            "費率最高20%之後20日超額（相對全部）": float(ex.mean()), "期間": [str(ic.index.min().date()), str(ic.index.max().date())],
            "通過": passed}


# ---------------------------------------------------------------- 主程式
def self_test() -> None:
    idx = pd.bdate_range("2020-01-01", periods=200)
    c = pd.Series(np.r_[np.linspace(100, 90, 80), np.linspace(90, 130, 60), np.linspace(130, 100, 60)], index=idx)
    st = turtle_state(c)
    assert st.iloc[:80].sum() == 0, "一路跌不會進場"
    assert st.iloc[139] == 1, "創 55 日新高後在場內"
    assert st.iloc[-1] == 0, "跌破 20 日新低後出場"
    q = {pd.Timestamp(f"{y}-{md}"): 1.0 for y in range(2005, 2016) for md in ("03-31", "06-30", "09-30", "12-31")}
    assert annual(q, 2010) == 4 and ttm(q, pd.Timestamp("2015-12-31")) == 4 and np.isnan(annual(q, 2016))
    rows = [("fs:IncomeAfterTaxes", d, d + pd.Timedelta(days=60), (1 + (d.year - 2005) * 0.1)) for d in q]
    rows += [("bs:CurrentAssets", pd.Timestamp("2015-09-30"), pd.Timestamp("2015-11-15"), 300.0),
             ("bs:CurrentLiabilities", pd.Timestamp("2015-09-30"), pd.Timestamp("2015-11-15"), 100.0)]
    fin = Fin(pd.DataFrame(rows, columns=["series", "date", "available", "value"]))
    g = graham(fin, set(range(2004, 2016)), per=10.0, pbr=1.2, f=pd.Timestamp("2016-04-02"))
    assert g["all7"] and g["count"] == 7, g
    g = graham(fin, set(range(2006, 2016)), per=30.0, pbr=2.0, f=pd.Timestamp("2016-04-02"))
    assert not g["c4"] and not g["c6"] and not g["c7"] and g["count"] == 4, g
    # 更正版：財報只有 2013 年起，原設定第 3、5 條不可能符合，更正版用 2013–2015 三年
    q13 = {d: v for d, v in q.items() if d.year >= 2013}
    rows13 = [("fs:IncomeAfterTaxes", d, d + pd.Timedelta(days=60), (1 + (d.year - 2013) * 0.1)) for d in q13] + rows[-2:]
    fin13 = Fin(pd.DataFrame(rows13, columns=["series", "date", "available", "value"]))
    f = pd.Timestamp("2016-04-02")
    g0 = graham(fin13, set(range(2005, 2016)), per=10.0, pbr=1.2, f=f)
    assert not g0["c3"] and not g0["c4"] and not g0["c5"] and abs(g0["pe3"] - 10.0 * 4.8 / 4.4) < 1e-9, g0
    g = graham(fin13, set(range(2005, 2016)), per=10.0, pbr=1.2, f=f, fixed=True)
    assert g["all7"] and g["count"] == 7, g  # 2015 年 1.2 ≥ 2013 年 1.0 × (4/3)^(2/7) ≈ 1.086
    assert abs(g["pe3"] - 10.0 * 4.8 / 4.4) < 1e-9, g  # 近 4 季 4.8，2013–2015 年平均 (4.0+4.4+4.8)/3 = 4.4
    slow = Fin(pd.DataFrame([("fs:IncomeAfterTaxes", d, d + pd.Timedelta(days=60), 1.0 + (d.year - 2013) * 0.01) for d in q13],
                            columns=["series", "date", "available", "value"]))
    assert not graham(slow, set(range(2005, 2016)), per=10.0, pbr=1.2, f=f, fixed=True)["c5"], "成長太慢不符合第 5 條"
    print("自我檢查通過")


def main() -> None:
    if "--self-test" in sys.argv:
        self_test()
        return
    pd.set_option("display.width", 200)
    raw, feats = s1.load_panel()
    days = formation_days(raw)
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    try:
        sc = stock_scores(con, raw, days)
        temp = temperature(con)
    finally:
        con.close()
    data = s1.prepare(raw, ["ret_5"])
    data["fwd_ret_1"] = raw["fwd_ret_1"].to_numpy()
    base = data[["date", "stock_id", "shortable", *s1.META_COLS, "fwd_ret_1"]]
    out = {"rule": RULE, "run_on": str(pd.Timestamp.today().date()), "stocks": {}}
    print("== 個股（每月做多、等權重，相對 100 檔等權重，已扣成本）")
    for name, pick in picks(sc).items():
        start = G1_FROM if name.startswith("G1") else VALID[0]
        res, years = simulate(base, sc, pick, start, VALID[1])
        later, later_years = simulate(base, sc, pick, LATER[0], LATER[1])
        gate = "描述" not in name
        out["stocks"][name] = {"驗證期": res, "各年": years, "2023以後（描述）": later, "2023以後各年": later_years, "是門檻": gate}
        tag = ("通過" if res["通過"] else "未通過") if gate else "描述"
        print(f"  {name}：淨超額 {res['淨報酬/年']:+.2%}/年、夏普 {res['夏普值']:.2f}、正年數 {res['正年數']}、"
              f"最大回落 {res['最大回落']:+.1%}、平均 {res['平均檔數']:.1f} 檔 → {tag}")
        print("    各年：" + "  ".join(f"{y}:{v:+.1%}" for y, v in years.items()))
        print(f"    2023 以後（描述）：淨超額 {later['淨報酬/年']:+.2%}/年、正年數 {later['正年數']}")
    vp = sc[(sc["date"] >= G1_FROM) & (sc["date"] <= VALID[1])]
    for tag, suf in (("原設定", ""), ("更正版", "_fix")):
        cnt = vp.groupby("date")[f"all7{suf}"].sum()
        shares = {i: float(vp[f"c{i}{suf}"].mean()) for i in range(1, 8)}
        print(f"  {tag}，2015-04～2022：7 條全部符合平均每月 {cnt.mean():.1f} 檔（最少 {cnt.min():.0f}、最多 {cnt.max():.0f}）；"
              + "各條符合的比例 " + "  ".join(f"{i}:{v:.0%}" for i, v in shares.items()))
        out[f"G1_{tag}_驗證期"] = {"每月全部符合檔數": {"平均": float(cnt.mean()), "最少": float(cnt.min()), "最多": float(cnt.max())},
                                  "各條符合比例": shares}
    print("\n== 大盤：Marks 量體溫（2008–2022）")
    out["market"] = market_test(temp)
    for name, r in out["market"].items():
        print(f"  {name}：訊號 {r['訊號天數']}/{r['天數']} 天；訊號時 {r['訊號時']:.1%}、其他 {r['其他時候']:.1%}、倍數 {r['倍數']:.2f}；"
              f"差的 95% 範圍 {r['差的95%範圍'][0]:+.1%}～{r['差的95%範圍'][1]:+.1%}；前半 {r['前半']['訊號時']:.1%} vs {r['前半']['其他時候']:.1%}、"
              f"後半 {r['後半']['訊號時']:.1%} vs {r['後半']['其他時候']:.1%} → {'通過' if r['通過'] else '未通過'}")
        lt = r["2023以後（描述）"]
        print(f"    2023 以後（描述）：訊號 {lt['訊號天數']} 天，訊號時 {lt['訊號時']:.1%}、其他 {lt['其他時候']:.1%}")
    now = temp["temp"].dropna()
    out["market_now"] = {"date": str(now.index[-1].date()), "temp": float(now.iloc[-1])}
    print(f"  最新溫度（{now.index[-1].date()}）：{now.iloc[-1]:.2f}")
    print("\n== 借券費率（樣本外，2023 起）")
    out["lend"] = lend_test(raw, days)
    lt = out["lend"]
    print(f"  {lt['期間'][0]}～{lt['期間'][1]}，{lt['月數']} 個月：平均 IC {lt['平均IC']:+.4f}、t {lt['t']:+.2f}；各年 "
          + "  ".join(f"{y}:{v:+.3f}" for y, v in lt["各年IC"].items())
          + f"；費率最高 20% 之後 20 日超額 {lt['費率最高20%之後20日超額（相對全部）']:+.2%} → {'通過' if lt['通過'] else '未通過'}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"\n結果存在 {OUT}")


if __name__ == "__main__":
    main()

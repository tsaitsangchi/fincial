"""股票期貨策略的完整成本與可行機率：A 選股多空、B 高波動反轉，以及兩者合併。

相對先前的估計，加入：
- **每月轉倉**：持有期間遇到股票期貨到期（每月第三個星期三），持有中的部位要轉到下個月。
  情境「價差單」只付稅費（兩筆交易）；情境「全額」另付一次買賣價差（最保守）。
- **整數口數與資金**：一口 2,000 股；每檔目標金額 = 該邊資金 ÷ 10，口數四捨五入，0 口就買不到（留現金）。
- **A2：每月在到期日後換股**（持有到下次到期），不需要轉倉。
- 成本逐檔依進場價：期交稅 0.002% × 2、手續費每口每邊 50 元、價差 k 個跳動（跳動單位同現股）。

股票期貨名單：若有 data/stock_futures_check.json，只用有期貨且日均成交 ≥ 5,000 萬的股票（現在的名單，套用到過去偏樂觀）；
否則假設選股範圍都有股票期貨。

可行機率 = bootstrap P(每期淨報酬平均 > 0)。資料先前看過，是描述性估計；紙上交易才是乾淨的確認。

用法：ml/.venv/bin/python ml/futures_strategies.py
"""

from __future__ import annotations

import hashlib
import json
import math
import pickle
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import market_model as mm
import reversal_high_vol as rv
import stock_model as s1

RNG = np.random.default_rng(0)
B = 2000
CHECK = Path("data/stock_futures_check.json")
SCORES = Path("data/gbdt_scores_10.pkl")
OUT = Path("data/futures_strategies.json")
SHARES = 2000
TAX = 0.00002
FEE = 50.0
HEDGE = 0.0001
N_SIDE = 10
CAPITALS = {"資金不限（可任意分割）": None, "100 萬": 1e6, "300 萬": 3e6, "500 萬": 5e6, "1,000 萬": 1e7, "3,000 萬": 3e7}


def tick(p: float) -> float:
    return 0.01 if p < 10 else 0.05 if p < 50 else 0.1 if p < 100 else 0.5 if p < 500 else 1.0 if p < 1000 else 5.0


def trade_cost(p: float, ticks: float) -> float:
    """一次來回：兩筆交易的稅費 + k 個跳動的價差。"""
    return 2 * TAX + 2 * FEE / (p * SHARES) + ticks * tick(p) / p


def roll_cost(p: float, ticks: float, full: bool) -> float:
    return 2 * TAX + 2 * FEE / (p * SHARES) + (ticks * tick(p) / p if full else 0.0)


def expiries(start: int, end: int) -> list[pd.Timestamp]:
    out = []
    for y in range(start, end + 1):
        for m in range(1, 13):
            d = date(y, m, 1)
            out.append(pd.Timestamp(d + timedelta(days=(2 - d.weekday()) % 7 + 14)))
    return out


EXPIRIES = expiries(2012, 2027)


def boot_p(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return float("nan")
    draws = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float((draws > 0).mean())


class Market:
    """交易日曆、完整持有期報酬（ml/returns.py：不受是否仍在選股範圍影響）、進場價。"""

    def __init__(self, raw: pd.DataFrame, prices: dict):
        from returns import Returns

        self.dates = np.array(sorted(raw["date"].unique()))
        con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
        try:
            self.returns = Returns(con, sorted(raw["stock_id"].unique()), self.dates)
        finally:
            con.close()
        self.prices = prices

    def hold(self, s: str, i: int, length: int) -> float:
        """選股時不看未來；持有期間停牌或價格斷點而無法計算時視為 0（不排除，避免偷看未來）。"""
        r = self.returns.hold(s, i, length)
        return 0.0 if np.isnan(r) else r

    def rolls(self, i: int, length: int) -> int:
        a, b = self.dates[i + 1], self.dates[min(i + length, len(self.dates) - 1)]
        return sum(1 for e in EXPIRIES if a < e <= b)


def side(mk: Market, picks: list[str], i: int, length: int, prev: set[str], capital: float | None,
         ticks: float, roll_full: bool, rolls: int) -> tuple[float, float, float, set[str]]:
    """回傳 (股價報酬加權和, 成本, 實際投入比例, 持有的股票)。capital=None：等權重、可任意分割。"""
    rows = []
    for s in picks:
        p = mk.prices.get((mk.dates[i], s))
        r = mk.hold(s, i, length)
        if p and p > 0 and not np.isnan(r):
            rows.append((s, p, r))
    if not rows:
        return np.nan, np.nan, 0.0, set()
    if capital is None:
        w = {s: 1 / N_SIDE for s, _, _ in rows}
    else:
        w = {}
        for s, p, _ in rows:
            lots = math.floor(capital / N_SIDE / (p * SHARES) + 0.5)
            if lots > 0:
                w[s] = lots * p * SHARES / capital
    gross = sum(w[s] * r for s, _, r in rows if s in w)
    cost = sum(w[s] * ((trade_cost(p, ticks) if s not in prev else 0.0) + rolls * roll_cost(p, ticks, roll_full)) for s, p, _ in rows if s in w)
    return gross, cost, sum(w.values()), set(w)


def strategy_a(mk: Market, scored: pd.DataFrame, allowed: set[str] | None, monthly: bool, capital, ticks, roll_full) -> pd.DataFrame:
    """A：GBDT 分數平滑 5 日、緩衝前 30 名；做多前 10、做空後 10（期貨可放空，不需可融券）。"""
    sc = scored if allowed is None else scored[scored["stock_id"].isin(allowed)]
    by_date = {d: g for d, g in sc.groupby("date")}
    idx = {d: i for i, d in enumerate(mk.dates)}
    test_dates = [d for d in mk.dates if d in by_date]
    if monthly:
        starts = sorted({next((d for d in test_dates if d > e), None) for e in EXPIRIES} - {None})
    else:
        starts = test_dates[:: s1.HORIZON]
    rows, prev_l, prev_s = [], set(), set()
    half = None if capital is None else capital / 2
    for k, d in enumerate(starts):
        i = idx[d]
        length = (idx[starts[k + 1]] - i) if k + 1 < len(starts) else s1.HORIZON
        if i + length >= len(mk.dates):
            break
        x = by_date[d]
        longs = s1.pick(x[x["entry_blocked_long"] != 1], prev_l, N_SIDE, 30, ascending=False)["stock_id"].tolist()
        shorts = s1.pick(x[x["entry_blocked_short"] != 1], prev_s, N_SIDE, 30, ascending=True)["stock_id"].tolist()
        rolls = 0 if monthly else mk.rolls(i, length)
        gl, cl, _, prev_l = side(mk, longs, i, length, prev_l, half, ticks, roll_full, rolls)
        gs, cs, _, prev_s = side(mk, shorts, i, length, prev_s, half, ticks, roll_full, rolls)
        if np.isnan(gl) or np.isnan(gs):
            continue
        scale = 1.0 if capital is None else 0.5  # 有資金限制時，多空兩邊各用一半資金，報酬以總資金計
        rows.append({"date": d, "net": scale * ((gl - cl) + (-gs - cs)), "length": length})
    return pd.DataFrame(rows)


def strategy_b(mk: Market, raw: pd.DataFrame, regime: pd.Series, allowed: set[str] | None, capital, ticks, roll_full) -> pd.DataFrame:
    """B：高波動時期買進過去 5 日跌最多 10 檔、持有 5 日，以台指期對沖實際持有金額（超額 = 相對選股範圍等權重）。"""
    pool = raw if allowed is None else raw[raw["stock_id"].isin(allowed)]
    by_pool = {d: g for d, g in pool.groupby("date")}
    by_all = {d: g for d, g in raw.groupby("date")}
    reg = regime.reindex(mk.dates).fillna(False).to_numpy()
    out, i = [], 0
    while i + rv.HOLD < len(mk.dates):
        d = mk.dates[i]
        if not reg[i] or d not in by_pool:
            i += 1
            continue
        losers = by_pool[d].dropna(subset=["ret_5"]).query("entry_blocked_long != 1").nsmallest(rv.TOP_N, "ret_5")["stock_id"].tolist()
        g, c, invested, _ = side(mk, losers, i, rv.HOLD, set(), capital, ticks, roll_full, mk.rolls(i, rv.HOLD))
        bench = [mk.hold(s, i, rv.HOLD) for s in by_all[d]["stock_id"]]
        bench = [x for x in bench if not np.isnan(x)]
        if not np.isnan(g) and bench and invested > 0:
            out.append({"date": d, "net": g - c - invested * (np.mean(bench) + HEDGE)})
        i += rv.HOLD
    return pd.DataFrame(out)


def summary(t: pd.DataFrame, per_year: float) -> dict:
    if t.empty:
        return {"期數": 0}
    x = t["net"].to_numpy()
    return {"期數": int(len(x)), "每期淨": float(x.mean()), "年化": float(x.mean() * per_year), "可行機率": boot_p(x)}


def score_key(data: pd.DataFrame, feats: list[str]) -> tuple:
    """分數快取的版本：資料筆數、最後日期、特徵清單。面板重建（特徵改變）時一定會重算。"""
    return (len(data), str(data["date"].max()), hashlib.sha1(",".join(sorted(feats)).encode()).hexdigest()[:12])


def load_scores(data: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    if SCORES.exists():
        key, sc = pickle.loads(SCORES.read_bytes())
        if key == score_key(data, feats):
            return sc
        print(f"模型分數快取版本不符（{key} ≠ {score_key(data, feats)}），重新計算…", flush=True)
    gbdt = next(c for c in s1.candidates() if c.name == "GBDT")
    sc = s1.walk_forward(data, feats, gbdt, range(2015, int(data["date"].dt.year.max()) + 1))
    sc = sc.sort_values(["stock_id", "day"])
    sc["score"] = sc.groupby("stock_id")["score"].transform(lambda s: s.rolling(5, min_periods=1).mean())
    SCORES.write_bytes(pickle.dumps((score_key(data, feats), sc)))
    return sc


def main() -> None:
    raw, feats = s1.load_panel()
    data = s1.prepare(raw, feats)
    scored = load_scores(data, feats)
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2012-06-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))
    mk = Market(raw, prices)
    m, _, _ = mm.load(mm.DB, 1)
    regime = rv.high_vol_regime(m["twii_vol_20"])

    allowed = None
    source = "假設選股範圍都有股票期貨"
    if CHECK.exists():
        rows = json.loads(CHECK.read_text())["rows"]
        allowed = {r["stock_id"] for r in rows if (r.get("日均成交金額(百萬)") or 0) >= 50}
        source = f"只用有期貨且日均成交 ≥ 5,000 萬的 {len(allowed)} 檔（現在的名單）"
    print(f"股票期貨範圍：{source}")

    result = {"範圍": source, "A 每 10 日換股": {}, "A2 每月到期後換股": {}, "B 高波動反轉": {}, "A+B 合併": {}}
    pct = lambda x: f"{x:+.2%}"  # noqa: E731
    for ticks, tl in ((1, "市價（價差 1 跳動）"), (0, "掛單（價差 0）"), (2, "保守（價差 2 跳動）")):
        for roll_full, rl in ((False, "轉倉用價差單"), (True, "轉倉付全額價差")):
            if ticks != 1 and roll_full:
                continue
            for cname, cap in CAPITALS.items():
                if ticks != 1 and cap is not None:
                    continue
                key = f"{tl}｜{rl}｜{cname}"
                a = strategy_a(mk, scored, allowed, False, cap, ticks, roll_full)
                a2 = strategy_a(mk, scored, allowed, True, cap, ticks, roll_full)
                b = strategy_b(mk, raw, regime, allowed, cap, ticks, roll_full)
                result["A 每 10 日換股"][key] = summary(a, 252 / s1.HORIZON)
                result["A2 每月到期後換股"][key] = summary(a2, 12)
                result["B 高波動反轉"][key] = summary(b, len(b) / max(1, (b["date"].max() - b["date"].min()).days / 365.25) if not b.empty else 0)
                # 合併：每月損益（A2 與 B 各用一半資金）
                if not a2.empty and not b.empty:
                    ma = a2.set_index("date")["net"].groupby(pd.Grouper(freq="ME")).sum()
                    mb = b.set_index("date")["net"].groupby(pd.Grouper(freq="ME")).sum()
                    mon = pd.concat([ma, mb], axis=1).fillna(0.0)
                    comb = 0.5 * mon.iloc[:, 0] + 0.5 * mon.iloc[:, 1]
                    result["A+B 合併"][key] = {"月數": int(len(comb)), "年化": float(comb.mean() * 12), "可行機率": boot_p(comb.to_numpy())}
                ra, ra2, rb = result["A 每 10 日換股"][key], result["A2 每月到期後換股"][key], result["B 高波動反轉"][key]
                rc = result["A+B 合併"].get(key, {})
                print(f"{key}\n   A {ra.get('期數')} 期 年化 {pct(ra.get('年化', np.nan))} 可行 {ra.get('可行機率', np.nan):.0%}｜"
                      f"A2 年化 {pct(ra2.get('年化', np.nan))} 可行 {ra2.get('可行機率', np.nan):.0%}｜"
                      f"B 年化 {pct(rb.get('年化', np.nan))} 可行 {rb.get('可行機率', np.nan):.0%}｜"
                      f"A2+B 年化 {pct(rc.get('年化', np.nan))} 可行 {rc.get('可行機率', np.nan):.0%}", flush=True)
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

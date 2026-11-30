"""高波動短線反轉：改用股票期貨執行的實際成本與可行機率（描述性估計）。

與 ml/reversal_high_vol.py 相同的選股與進出場（高波動時期、過去 5 日跌最多 10 檔、持有 5 日），
只把成本換成逐筆、逐檔依股價計算：
- 股票期貨（每口 2,000 股）：期交稅 0.002% × 2、手續費每口每邊 50 元、買賣價差 k 個跳動（跳動單位同現股）
- 現股（對照，同樣加上價差）：手續費 0.1425% × 2（或 2.8 折）＋證交稅 0.3%＋同樣的價差
- 兩者都另加台指期對沖 0.01%
價差情境：0（掛單成交）、1（一般市價：一次來回約一個價差）、2（保守）。

若有 data/stock_futures_check.json（股票期貨流動性檢查），另外只用「有期貨且日均成交 ≥ 5,000 萬」的股票再算一次
（期貨名單是現在的名單，套用到過去有倖存者偏差）。

這是已看過毛報酬之後的成本換算，不是新的獨立檢驗；往後的紙上交易才是乾淨的確認。

用法：ml/.venv/bin/python ml/reversal_futures.py
"""

from __future__ import annotations

import json
import math
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

import market_model as mm
import reversal_high_vol as rv
import stock_model as s1

CHECK = Path("data/stock_futures_check.json")
OUT = Path("data/reversal_futures.json")
SHARES = 2000
FUT_TAX = 0.00002
FUT_FEE = 50.0
HEDGE = 0.0001


def tick(p: float) -> float:
    return 0.01 if p < 10 else 0.05 if p < 50 else 0.1 if p < 100 else 0.5 if p < 500 else 1.0 if p < 1000 else 5.0


def futures_cost(p: float, ticks: float) -> float:
    return 2 * FUT_TAX + 2 * FUT_FEE / (p * SHARES) + ticks * tick(p) / p + HEDGE


def stock_cost(p: float, ticks: float, fee_discount: float) -> float:
    return 0.001425 * fee_discount * 2 + 0.003 + ticks * tick(p) / p + HEDGE


def trades_with_prices(panel: pd.DataFrame, regime: pd.Series, prices: pd.DataFrame, allowed: set[str] | None) -> pd.DataFrame:
    """與 rv.backtest 相同，但記錄每檔的進場價（t 日收盤，用來估成本）；allowed 限定可交易的股票。"""
    if allowed is not None:
        panel = panel[panel["stock_id"].isin(allowed)]
    dates = np.array(sorted(panel["date"].unique()))
    fwd = panel.pivot(index="date", columns="stock_id", values="fwd_ret_1").reindex(dates)
    fwd_np, col = fwd.to_numpy(), {s: j for j, s in enumerate(fwd.columns)}
    by_date = {d: g for d, g in panel.groupby("date")}
    full = {d: g for d, g in panel.groupby("date")}
    reg = regime.reindex(dates).fillna(False).to_numpy()
    out, i = [], 0
    while i + rv.HOLD < len(dates):
        if not reg[i]:
            i += 1
            continue
        day = by_date[dates[i]]
        losers = day.dropna(subset=["ret_5"]).query("entry_blocked_long != 1").nsmallest(rv.TOP_N, "ret_5")
        window = fwd_np[i : i + rv.HOLD]
        picks = []
        for s in losers["stock_id"]:
            r = rv.hold_return(window[:, col[s]])
            p = prices.get((dates[i], s))
            if not np.isnan(r) and p is not None and p > 0:
                picks.append((r, p))
        bench = [rv.hold_return(window[:, col[s]]) for s in full[dates[i]]["stock_id"]]
        bench = [x for x in bench if not np.isnan(x)]
        if len(picks) >= rv.TOP_N // 2 and bench:
            out.append({"date": dates[i], "gross": float(np.mean([r for r, _ in picks]) - np.mean(bench)), "prices": [p for _, p in picks]})
        i += rv.HOLD
    return pd.DataFrame(out)


def feasibility(t: pd.DataFrame, cost_fn) -> dict:
    net = t["gross"] - t["prices"].apply(lambda ps: float(np.mean([cost_fn(p) for p in ps])))
    n, m, sd = len(net), float(net.mean()), float(net.std(ddof=1))
    se = sd / math.sqrt(n)
    avg_cost = float((t["gross"] - net).mean())
    return {"筆數": n, "平均成本": avg_cost, "每筆淨超額": m, "可行機率": float(stats.t.cdf(m / se, n - 1)),
            "區間": [m - 1.96 * se, m + 1.96 * se]}


def main() -> None:
    raw, _ = s1.load_panel()
    panel = raw[["date", "stock_id", "ret_5", "fwd_ret_1", "entry_blocked_long"]].copy()
    m, _, _ = mm.load(mm.DB, 1)
    regime = rv.high_vol_regime(m["twii_vol_20"])
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(panel["stock_id"].unique())
    q = f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2012-06-01'"
    px = pd.read_sql(q, con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))

    universes = {"選股範圍全部（假設都有股票期貨）": None}
    if CHECK.exists():
        rows = json.loads(CHECK.read_text())["rows"]
        universes["只限有期貨且流動性足夠（現在的名單）"] = {r["stock_id"] for r in rows if (r.get("日均成交金額(百萬)") or 0) >= 50}

    result = {}
    for uname, allowed in universes.items():
        t = trades_with_prices(panel, regime, prices, allowed)
        gross = t["gross"]
        print(f"\n== {uname}：{len(t)} 筆（驗證期＋2023 起），每筆毛超額 {gross.mean():+.2%}，"
              f"平均進場價 {np.mean([p for ps in t['prices'] for p in ps]):,.0f} 元")
        res = {}
        for ticks, tlabel in ((0, "掛單（價差 0）"), (1, "市價（價差 1 跳動）"), (2, "保守（價差 2 跳動）")):
            scen = {
                "股票期貨": feasibility(t, lambda p, k=ticks: futures_cost(p, k)),
                "現股（手續費 2.8 折）": feasibility(t, lambda p, k=ticks: stock_cost(p, k, 0.28)),
                "現股（手續費不打折）": feasibility(t, lambda p, k=ticks: stock_cost(p, k, 1.0)),
            }
            res[tlabel] = scen
            print(f"  {tlabel}")
            for k, v in scen.items():
                print(f"    {k:<14}：平均成本 {v['平均成本']:.2%}／次，每筆淨超額 {v['每筆淨超額']:+.2%}，可行機率 {v['可行機率']:.0%}")
        result[uname] = {"筆數": int(len(t)), "毛超額": float(gross.mean()), "情境": res}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=1))
    print(f"\n已寫入 {OUT}")


if __name__ == "__main__":
    main()

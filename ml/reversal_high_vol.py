"""策略搜尋候選 3：高波動時期的短線反轉（規則：docs/preregistration/reversal_high_vol.md）。

規則在執行前固定（commit c4dc465）；本程式只照規則執行，不調整。

- 高波動時期：twii_vol_20 ≥ 前 1,250 個交易日的 80 百分位（至少 250 日歷史）
- 買進選股範圍內 ret_5 最低的 10 檔（t+1 開盤漲停者排除、遞補），t+1 開盤進、持有 5 日、t+6 開盤出，不重疊
- 超額 = 10 檔平均 − 選股範圍等權重；成本 0.585% + 0.01%
- 門檻（2012-07–2022）：≥ 30 筆、平均淨超額 > 0 且 t > 2.4、≥ 60% 年份為正、高波動毛超額 > 非高波動毛超額
- 參考（2023 起）：平均淨超額不可為負

用法
  ml/.venv/bin/python ml/reversal_high_vol.py             # 正式執行
  ml/.venv/bin/python ml/reversal_high_vol.py --selftest  # 合成資料檢查
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HOLD = 5
TOP_N = 10
VOL_WINDOW = 1250
VOL_MIN_HISTORY = 250
VOL_PCT = 0.80
COST = 0.00585 + 0.0001
MIN_DAYS = 3
VALID = (pd.Timestamp("2012-07-01"), pd.Timestamp("2022-12-31"))
REF_START = pd.Timestamp("2023-01-01")
T_GATE = 2.4
MIN_TRADES = 30
YEAR_SHARE = 0.60
OUT = Path("data/reversal_high_vol.json")


def high_vol_regime(vol: pd.Series) -> pd.Series:
    """t 日波動 ≥ 前 1,250 日（不含 t）的 80 百分位；歷史不足 250 日時為 False。"""
    vals = vol.to_numpy()
    out = np.zeros(len(vals), dtype=bool)
    for i in range(len(vals)):
        hist = vals[max(0, i - VOL_WINDOW):i]
        hist = hist[~np.isnan(hist)]
        if len(hist) >= VOL_MIN_HISTORY and not np.isnan(vals[i]):
            out[i] = vals[i] >= np.quantile(hist, VOL_PCT)
    return pd.Series(out, index=vol.index)


def hold_return(window: np.ndarray) -> float:
    """5 日的 1 日報酬連乘；有資料的日子少於 MIN_DAYS 時為缺值。"""
    v = window[~np.isnan(window)]
    return float(np.prod(1 + v) - 1) if len(v) >= MIN_DAYS else np.nan


def backtest(panel: pd.DataFrame, regime: pd.Series, want_regime: bool) -> pd.DataFrame:
    """panel：date, stock_id, ret_5, fwd_ret_1, entry_blocked_long（每列一個選股範圍成員日）。

    want_regime=True 只在高波動日交易；False 只在非高波動日交易（機制檢查用）。
    """
    dates = np.array(sorted(panel["date"].unique()))
    fwd = panel.pivot(index="date", columns="stock_id", values="fwd_ret_1").reindex(dates)
    fwd_np = fwd.to_numpy()
    col = {s: j for j, s in enumerate(fwd.columns)}
    by_date = {d: g for d, g in panel.groupby("date")}
    reg = regime.reindex(dates).fillna(False).to_numpy()
    trades = []
    i = 0
    while i + HOLD < len(dates):
        if reg[i] != want_regime:
            i += 1
            continue
        day = by_date[dates[i]]
        pool = day.dropna(subset=["ret_5"])
        losers = pool[pool["entry_blocked_long"] != 1].nsmallest(TOP_N, "ret_5")
        window = fwd_np[i:i + HOLD]
        picked = [hold_return(window[:, col[s]]) for s in losers["stock_id"]]
        bench = [hold_return(window[:, col[s]]) for s in day["stock_id"]]
        picked = [x for x in picked if not np.isnan(x)]
        bench = [x for x in bench if not np.isnan(x)]
        if len(picked) >= TOP_N // 2 and bench:
            gross = float(np.mean(picked) - np.mean(bench))
            trades.append({"date": dates[i], "n": len(picked), "gross_excess": gross, "net_excess": gross - COST,
                           "picked": float(np.mean(picked)), "bench": float(np.mean(bench))})
        i += HOLD
    return pd.DataFrame(trades)


def stats(t: pd.DataFrame) -> dict:
    if t.empty:
        return {"trades": 0}
    x = t["net_excess"]
    sd = x.std(ddof=1)
    yearly = t.groupby(t["date"].dt.year).agg(n=("net_excess", "size"), net=("net_excess", "sum"))
    counted = yearly[yearly["n"] >= 3]
    return {
        "trades": int(len(t)),
        "mean_net": float(x.mean()),
        "t": float(x.mean() / (sd / math.sqrt(len(x)))) if len(x) > 1 and sd > 0 else float("nan"),
        "mean_gross": float(t["gross_excess"].mean()),
        "median_net": float(x.median()),
        "hit_rate": float((x > 0).mean()),
        "worst": float(x.min()),
        "years_positive": int((counted["net"] > 0).sum()),
        "years_counted": int(len(counted)),
        "yearly": {int(y): {"n": int(r.n), "net": float(r.net)} for y, r in yearly.iterrows()},
    }


def evaluate(panel: pd.DataFrame, vol: pd.Series) -> dict:
    regime = high_vol_regime(vol)
    hi = backtest(panel, regime, True)
    lo = backtest(panel, regime, False)
    in_valid = lambda t: t[(t["date"] >= VALID[0]) & (t["date"] <= VALID[1])] if not t.empty else t  # noqa: E731
    ref = lambda t: t[t["date"] >= REF_START] if not t.empty else t  # noqa: E731
    v, vn, r = stats(in_valid(hi)), stats(in_valid(lo)), stats(ref(hi))
    gates = {
        "trades>=30": v.get("trades", 0) >= MIN_TRADES,
        "mean>0_t>2.4": v.get("trades", 0) > 1 and v["mean_net"] > 0 and v["t"] > T_GATE,
        "years>=60%": v.get("years_counted", 0) > 0 and v["years_positive"] >= math.ceil(YEAR_SHARE * v["years_counted"]),
        "mechanism": v.get("trades", 0) > 0 and vn.get("trades", 0) > 0 and v["mean_gross"] > vn["mean_gross"],
    }
    passed = all(gates.values())
    ref_ok = r.get("trades", 0) == 0 or r["mean_net"] >= 0
    return {"validation": v, "validation_normal_regime": vn, "reference": r, "gates": gates,
            "passed": bool(passed), "reference_not_reversed": bool(ref_ok),
            "regime_share": float(regime.mean())}


def report(res: dict) -> None:
    v, vn, r, g = res["validation"], res["validation_normal_regime"], res["reference"], res["gates"]
    pct = lambda x: f"{x:+.2%}"  # noqa: E731
    print(f"== 驗證期 2012-07–2022（高波動時期占全部交易日 {res['regime_share']:.0%}）")
    print(f"  高波動時期：{v['trades']} 筆；淨超額平均 {pct(v['mean_net'])}（t {v['t']:.2f}）、中位數 {pct(v['median_net'])}、"
          f"勝率 {v['hit_rate']:.0%}、最差 {pct(v['worst'])}、毛超額 {pct(v['mean_gross'])}")
    print(f"  非高波動時期（機制對照）：{vn['trades']} 筆；毛超額 {pct(vn['mean_gross'])}、淨超額 {pct(vn['mean_net'])}")
    print("  各年（筆數、淨超額合計）：" + "  ".join(f"{y}:{d['n']}筆{d['net']:+.1%}" for y, d in v["yearly"].items()))
    for k, ok in g.items():
        print(f"  {'✓' if ok else '✗'} {k}")
    print(f"  結論：{'通過' if res['passed'] else '未通過'}")
    if r.get("trades", 0):
        print(f"\n== 參考期 2023 起（不作門檻）：{r['trades']} 筆；淨超額平均 {pct(r['mean_net'])}（t {r['t']:.2f}）、勝率 {r['hit_rate']:.0%}"
              f"{'' if res['reference_not_reversed'] else '　⚠ 方向反轉'}")


def selftest() -> None:
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2010-01-01", "2024-12-31")
    n, k = len(dates), 60
    vol = pd.Series(np.where((np.arange(n) // 120) % 5 == 4, 0.45, 0.15) * np.exp(rng.normal(0, 0.05, n)), index=dates)
    regime = high_vol_regime(vol).to_numpy()

    def panel(rebound: float) -> pd.DataFrame:
        r = rng.normal(0, 0.02, (n, k))
        ret5 = pd.DataFrame(r).rolling(5).sum().to_numpy()
        # 高波動時，過去 5 日跌越多，之後每日反彈越多（rebound = 0 時沒有反轉）
        fwd = rng.normal(0, 0.02, (n, k))
        for i in range(n - 1):
            if regime[i]:
                fwd[i + 1 : i + 6] -= rebound * np.nan_to_num(ret5[i]) / 5 if i + 6 <= n else 0
        rows = [{"date": dates[i], "stock_id": f"S{j}", "ret_5": ret5[i, j], "fwd_ret_1": fwd[i, j], "entry_blocked_long": 0}
                for i in range(n) for j in range(k)]
        return pd.DataFrame(rows)

    good = evaluate(panel(0.6), vol)
    null = evaluate(panel(0.0), vol)
    print(f"合成（有反轉）：{good['validation']['trades']} 筆、淨超額 {good['validation']['mean_net']:+.2%}（t {good['validation']['t']:.1f}）→ {good['passed']}")
    print(f"合成（無反轉）：{null['validation']['trades']} 筆、淨超額 {null['validation']['mean_net']:+.2%}（t {null['validation']['t']:.1f}）→ {null['passed']}")
    assert good["passed"], "有反轉的合成資料應通過"
    assert not null["passed"], "沒有反轉時扣成本後不應通過"
    # 高波動判斷只用過去：把未來的波動改成極端值，過去的判斷不變
    v2 = vol.copy()
    v2.iloc[-100:] = 10.0
    assert (high_vol_regime(v2).iloc[:-100] == high_vol_regime(vol).iloc[:-100]).all(), "高波動判斷不可偷看未來"
    print("自我檢查通過")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
        return
    import market_model as mm
    import stock_model as s1

    raw, _ = s1.load_panel()
    panel = raw[["date", "stock_id", "ret_5", "fwd_ret_1", "entry_blocked_long"]].copy()
    m, _, _ = mm.load(mm.DB, 1)
    res = evaluate(panel, m["twii_vol_20"])
    report(res)
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str))
    print(f"\n已寫入 {OUT}")


if __name__ == "__main__":
    main()

"""股票期貨多空，第一階段：歷史成本換算（規則見 docs/preregistration/stock_futures_long_short.md）。

規則在 2026-11-30、股票期貨檢查結果出來之前固定；這支程式只照規則執行，不調整。

- 選股範圍：每天的個股面板（前 100 檔）∩ data/stock_futures_check.json 中近月日均成交金額 ≥ 5,000 萬元
- 模型：第一輪 GBDT，第一輪的 37 個特徵，2015–2022 逐年 walk-forward（擴張視窗、purge 15 日）
- 主規則：Construction(5, 30)；每 10 個交易日調整，做多 10 檔、做空 10 檔，等權重；做空不需要可融券
- 成本（每檔、依進場時的價格）：交易稅 0.002% × 2、手續費每口每邊 50 元（每口 2,000 股）、
  滑價每邊 1 個升降單位；持有期間遇到月結算（每月第三個星期三）再加一次完整來回
- 門檻（全部都要）：淨報酬差每年 > +3%、2015–2022 正年數 ≥ 6/8、期貨範圍 Rank IC > 0.02 且 t > 2

用法：ml/.venv/bin/python ml/stock_futures_stage_a.py
"""

from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import stock_model as s1

CHECK = Path("data/stock_futures_check.json")
OUT = Path("data/stock_futures_stage_a.json")
MIN_NOTIONAL_M = 50.0
SHARES = 2000
TAX = 0.00002
FEE = 50.0
VALID = range(2015, 2023)
REPORT_ONLY = range(2023, 2027)
TOP_N = 10
PERIODS_PER_YEAR = 252 / s1.HORIZON

# 第一輪（commit 28e4e93）的特徵，新面板多出來的特徵不使用
ROUND1_FEATURES = [
    "ret_5", "ret_20", "ret_60", "ret_120", "mom_12_1", "gap_ma20", "gap_ma60", "high_250_gap",
    "vol_20", "vol_60", "beta_60", "idio_vol_60", "max_ret_20", "volume_ratio_5_60", "log_turnover_60",
    "foreign_net_5", "foreign_net_20", "trust_net_5", "trust_net_20", "dealer_net_5", "foreign_streak",
    "trust_streak", "margin_chg_5", "margin_chg_20", "short_chg_20", "short_margin_ratio", "margin_util",
    "shortable", "ep", "is_loss", "bp", "dividend_yield", "rev_yoy", "rev_yoy_3m", "rev_mom", "rev_accel",
    "rev_days_since",
]


def tick(price: float) -> float:
    return 0.01 if price < 10 else 0.05 if price < 50 else 0.1 if price < 100 else 0.5 if price < 500 else 1.0 if price < 1000 else 5.0


def round_trip(price: float, slip_ticks_per_side: float) -> float:
    if not np.isfinite(price) or price <= 0:
        return np.nan
    return 2 * TAX + 2 * FEE / (price * SHARES) + 2 * slip_ticks_per_side * tick(price) / price


def third_wednesdays(start: int, end: int) -> list[date]:
    out = []
    for y in range(start, end + 1):
        for m in range(1, 13):
            d = date(y, m, 1)
            d += timedelta(days=(2 - d.weekday()) % 7 + 14)
            out.append(d)
    return out


def liquid_futures() -> set[str]:
    if not CHECK.exists():
        raise SystemExit(f"找不到 {CHECK}，請先執行 ml/stock_futures_check.py")
    rows = json.loads(CHECK.read_text())["rows"]
    return {r["stock_id"] for r in rows if (r.get("日均成交金額(百萬)") or 0) >= MIN_NOTIONAL_M}


def prices(ids: set[str]) -> pd.Series:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    try:
        q = f"SELECT stock_id, date, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= ?"
        df = pd.DataFrame(con.execute(q, [*sorted(ids), s1.START]).fetchall(), columns=["stock_id", "date", "close"])
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"])
    return df.set_index(["date", "stock_id"])["close"]


def portfolio(r: pd.DataFrame, cons: s1.Construction, day_dates: pd.Series, settle: set[date]) -> pd.DataFrame:
    fwd = f"fwd_ret_{s1.HORIZON}"
    if cons.smooth > 1:
        r = r.sort_values(["stock_id", "day"]).copy()
        r["score"] = r.groupby("stock_id")["score"].transform(lambda s: s.rolling(cons.smooth, min_periods=1).mean())
    last_day = int(day_dates.index.max())
    rows, prev_l, prev_s = [], set(), set()
    for d in sorted(r["day"].unique())[:: s1.HORIZON]:
        if d + 1 + s1.HORIZON > last_day:
            break
        x = r[(r["day"] == d) & r[fwd].notna() & r["cost_slip"].notna()]
        longs = s1.pick(x[x["entry_blocked_long"] != 1], prev_l, TOP_N, cons.buffer, ascending=False)
        shorts = s1.pick(x[x["entry_blocked_short"] != 1], prev_s, TOP_N, cons.buffer, ascending=True)
        if len(longs) < TOP_N or len(shorts) < TOP_N:
            continue
        entry, exit_ = day_dates[d + 1].date(), day_dates[d + 1 + s1.HORIZON].date()
        rolls = any(entry < s <= exit_ for s in settle)
        new_l = longs[~longs["stock_id"].isin(prev_l)]
        new_s = shorts[~shorts["stock_id"].isin(prev_s)]
        cost_l = new_l["cost_slip"].sum() / TOP_N + (longs["cost_slip"].mean() if rolls else 0.0)
        cost_s = new_s["cost_slip"].sum() / TOP_N + (shorts["cost_slip"].mean() if rolls else 0.0)
        gross_l, gross_s = longs[fwd].mean(), -shorts[fwd].mean()
        rows.append({"date": x["date"].iloc[0], "gross_spread": gross_l + gross_s,
                     "net_spread": gross_l + gross_s - cost_l - cost_s, "cost": cost_l + cost_s,
                     "turnover": (len(new_l) + len(new_s)) / (2 * TOP_N), "roll": rolls})
        prev_l, prev_s = set(longs["stock_id"]), set(shorts["stock_id"])
    return pd.DataFrame(rows)


def summarize(r: pd.DataFrame, p: pd.DataFrame, years: range) -> dict:
    ic = s1.daily_ic(r[r["date"].dt.year.isin(years)], "score", f"excess_{s1.HORIZON}")
    ic_n = ic.iloc[:: s1.HORIZON]
    p = p[p["date"].dt.year.isin(years)]
    per_year = p.groupby(p["date"].dt.year)["net_spread"].sum()
    return {
        "IC": float(ic.mean()), "IC_t": float(ic_n.mean() / (ic_n.std(ddof=1) / np.sqrt(len(ic_n)))),
        "毛報酬差/年": float(p["gross_spread"].mean() * PERIODS_PER_YEAR),
        "成本/年": float(p["cost"].mean() * PERIODS_PER_YEAR),
        "淨報酬差/年": float(p["net_spread"].mean() * PERIODS_PER_YEAR),
        "淨報酬為正年數": int((per_year > 0).sum()), "年數": int(len(per_year)),
        "換股率": float(p["turnover"].mean()),
        "各年淨報酬差": {int(k): float(v) for k, v in per_year.items()},
    }


def main() -> None:
    liquid = liquid_futures()
    raw, all_feats = s1.load_panel()
    missing = [f for f in ROUND1_FEATURES if f not in all_feats]
    if missing:
        raise SystemExit(f"面板缺少第一輪特徵：{missing}")
    data = s1.prepare(raw, ROUND1_FEATURES)
    day_dates = data.drop_duplicates("day").set_index("day")["date"].sort_index()
    settle = set(third_wednesdays(2012, 2027))
    px = prices(liquid)
    print(f"流動性足夠的股票期貨 {len(liquid)} 檔；面板中屬於期貨範圍的列 {data['stock_id'].isin(liquid).mean():.1%}")

    gbdt = next(c for c in s1.candidates() if c.name == "GBDT")
    years = range(VALID.start, REPORT_ONLY.stop)
    r = s1.walk_forward(data, ROUND1_FEATURES, gbdt, years)  # 模型用全部 100 檔訓練（與第一輪相同）
    r = r[r["stock_id"].isin(liquid)].copy()                   # 只在期貨範圍內選股與評估
    r["price"] = px.reindex(list(zip(r["date"], r["stock_id"]))).to_numpy()

    results = {}
    variants = {
        "主規則：平滑5日／緩衝前30名、滑價每邊1單位": (s1.Construction(5, 30), 1.0),
        "參考：緩衝前10名、滑價每邊1單位": (s1.Construction(1, 10), 1.0),
        "參考：平滑5日／緩衝前30名、滑價來回1單位": (s1.Construction(5, 30), 0.5),
    }
    for name, (cons, slip) in variants.items():
        rr = r.assign(cost_slip=[round_trip(p, slip) for p in r["price"]])
        p = portfolio(rr, cons, day_dates, settle)
        results[name] = {"驗證期 2015–2022": summarize(rr, p, VALID), "參考 2023–2026（不作門檻）": summarize(rr, p, REPORT_ONLY)}

    main_v = results["主規則：平滑5日／緩衝前30名、滑價每邊1單位"]["驗證期 2015–2022"]
    gates = {
        "淨報酬差每年 > +3%": main_v["淨報酬差/年"] > 0.03,
        "正年數 ≥ 6/8": main_v["淨報酬為正年數"] >= 6,
        "IC > 0.02 且 t > 2": main_v["IC"] > 0.02 and main_v["IC_t"] > 2,
    }
    passed = all(gates.values())

    print("\n== 第一階段：歷史成本換算（事先設定的規則）")
    for name, res in results.items():
        print(f"\n{name}")
        for period, s in res.items():
            yrs = "  ".join(f"{y}:{v:+.1%}" for y, v in s["各年淨報酬差"].items())
            print(f"  {period}：IC {s['IC']:.3f}（t {s['IC_t']:.1f}）、毛 {s['毛報酬差/年']:+.1%}、成本 {s['成本/年']:.1%}、"
                  f"淨 {s['淨報酬差/年']:+.1%}/年、正年數 {s['淨報酬為正年數']}/{s['年數']}、換股率 {s['換股率']:.0%}")
            print(f"    各年：{yrs}")
    print("\n門檻（主規則、驗證期）：")
    for k, v in gates.items():
        print(f"  {'✓' if v else '✗'} {k}")
    print(f"結論：{'通過 → 進入第二階段紙上交易（12 個月）' if passed else '未通過 → 停止'}")
    print("提醒：期貨名單是現在的名單，套用到過去有倖存者偏差，結果偏樂觀。")
    OUT.write_text(json.dumps({"run_at": str(date.today()), "liquid_futures": sorted(liquid), "results": results,
                               "gates": gates, "passed": passed}, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

"""每一個特徵的「可行機率」（逐期擴張視窗：方向與門檻只用當時以前的資料決定）。

大盤特徵（10、20 日）：每期（不重疊）依特徵決定「持有／空手」或「做多／做空」（台指期），
  方向 = 過去（間隔 h 日以上）特徵與未來報酬相關的正負號，門檻 = 過去的中位數。
  可行機率 = P(相對一直持有的每期超額 > 0)，bootstrap。
個股特徵（10、20、40 日）：每期依特徵在選股範圍內排序，方向 = 過去（間隔 h 日以上）的平均 Rank IC 正負號；
  做多前 20 檔、做空後 20 檔（等權重），計換股率；可行機率 = P(每期淨報酬 > 0)，在幾種一次來回成本下。
另列 P(樣本外 IC 與事先方向一致)。

特徵很多，「最高的幾個」一定有一部分是運氣：報告會列出期望的誤判數量。

用法：ml/.venv/bin/python ml/feasibility_features.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import market_model as mm
import stock_model as s1

RNG = np.random.default_rng(0)
B = 1000
OUT = Path("data/feasibility_features.json")
FUT_SWITCH = 0.0002
STOCK_COSTS = {"現股 0.585%": 0.00585, "期貨 0.30%": 0.003, "期貨 0.10%": 0.001}
BASKET = 20
MIN_HISTORY_PERIODS = 30


def prob_positive(x: np.ndarray) -> float:
    x = x[~np.isnan(x)]
    if len(x) < 10:
        return float("nan")
    draws = np.array([x[RNG.integers(0, len(x), len(x))].mean() for _ in range(B)])
    return float((draws > 0).mean())


# ---------------------------------------------------------------- 大盤

def market_features() -> dict:
    out = {}
    for h in (10, 20):
        df, feats, _ = mm.load(mm.DB, h)
        df = df[df["fwd_ret"].notna()]
        periods = df.iloc[::h]
        res = {}
        for f in feats:
            x_all = df[f]
            pos_hold, pos_ls, rets = [], [], []
            for t in periods.index:
                past = df[df.index < t].iloc[:-h] if len(df[df.index < t]) > h else df.iloc[0:0]
                past = past[[f, "fwd_ret"]].dropna()
                xt = x_all.get(t)
                if len(past) < MIN_HISTORY_PERIODS * h or xt is None or np.isnan(xt):
                    continue
                sign = np.sign(past[f].corr(past["fwd_ret"]))
                if sign == 0 or np.isnan(sign):
                    continue
                good = sign * (xt - past[f].median()) > 0
                pos_hold.append(1.0 if good else 0.0)
                pos_ls.append(1.0 if good else -1.0)
                rets.append(periods.at[t, "fwd_ret"])
            if len(rets) < 20:
                continue
            r = np.array(rets)
            row = {"期數": len(r)}
            for name, pos in (("持有空手", np.array(pos_hold)), ("多空", np.array(pos_ls))):
                switches = np.abs(np.diff(np.concatenate([[1.0], pos])))
                excess = (pos - 1) * r - switches * FUT_SWITCH
                row[f"{name}年化超額"] = float(excess.mean() * 252 / h)
                row[f"{name}可行機率"] = prob_positive(excess)
            res[f] = row
        out[str(h)] = res
        print(f"大盤 {h} 日：{len(res)} 個特徵完成", flush=True)
    return out


# ---------------------------------------------------------------- 個股

def daily_ic_matrix(raw: pd.DataFrame, feats: list[str], target: str) -> pd.DataFrame:
    """每天每個特徵的 Rank IC（日期 × 特徵）。"""
    d = raw[["date", target, *feats]].dropna(subset=[target])
    ranks = d.groupby("date")[[target, *feats]].rank(pct=True)
    ranks["date"] = d["date"].to_numpy()
    out = {}
    for f in feats:
        sub = ranks[["date", f, target]].dropna()
        g = sub.groupby("date")
        cov = g.apply(lambda x: x[f].corr(x[target]) if len(x) > 10 else np.nan, include_groups=False)
        out[f] = cov
    return pd.DataFrame(out)


def stock_features() -> dict:
    import sqlite3

    from returns import Returns

    raw, feats = s1.load_panel()
    raw = raw[raw["date"] >= "2012-07-01"]
    all_dates = np.array(sorted(raw["date"].unique()))
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    R = Returns(con, sorted(raw["stock_id"].unique()), all_dates)
    con.close()
    pos = {d: i for i, d in enumerate(all_dates)}

    def hold(s, t, h):
        # 選股時不看未來；持有期間停牌或斷點無法計算時視為 0
        r = R.hold(s, pos[t], h)
        return 0.0 if np.isnan(r) else r

    out = {}
    for h in (10, 20, 40):
        target, fwd = f"excess_{h}", f"fwd_ret_{h}"
        ic = daily_ic_matrix(raw, feats, target)
        dates = sorted(raw["date"].unique())
        periods = dates[MIN_HISTORY_PERIODS * h :: h]
        by_date = {d: g for d, g in raw.groupby("date")}
        res = {}
        for f in feats:
            nets = {k: [] for k in STOCK_COSTS}
            longs = {k: [] for k in STOCK_COSTS}
            ic_oos, prev_l, prev_s = [], set(), set()
            for t in periods:
                past_ic = ic.loc[ic.index < t, f].iloc[:-h].dropna()  # 間隔 h 日，避免未實現的標籤
                if len(past_ic) < MIN_HISTORY_PERIODS:
                    continue
                sign = np.sign(past_ic.mean())
                day = by_date[t].dropna(subset=[f])  # 不要求未來報酬已知（那是偷看未來）
                if sign == 0 or len(day) < 2 * BASKET or pos[t] + 1 + h >= len(all_dates):
                    continue
                ordered = day.sort_values(f, ascending=sign < 0)
                L, S = ordered.head(BASKET), ordered.tail(BASKET)
                ls, ss = set(L["stock_id"]), set(S["stock_id"])
                tl = 1.0 if not prev_l else len(ls - prev_l) / BASKET
                ts = 1.0 if not prev_s else len(ss - prev_s) / BASKET
                rl = np.mean([hold(x, t, h) for x in L["stock_id"]])
                rs = np.mean([hold(x, t, h) for x in S["stock_id"]])
                bench = np.mean([hold(x, t, h) for x in day["stock_id"]])
                gross = rl - rs
                long_ex = rl - bench
                for k, c in STOCK_COSTS.items():
                    nets[k].append(gross - (tl + ts) * c)
                    longs[k].append(long_ex - tl * c)
                if t in ic.index and not np.isnan(ic.at[t, f]):
                    ic_oos.append(sign * ic.at[t, f])
                prev_l, prev_s = ls, ss
            if len(ic_oos) < 20:
                continue
            row = {"期數": len(ic_oos), "樣本外IC": float(np.mean(ic_oos)), "P(方向一致)": prob_positive(np.array(ic_oos))}
            for k in STOCK_COSTS:
                row[f"多空{k}每期"] = float(np.mean(nets[k]))
                row[f"多空{k}可行機率"] = prob_positive(np.array(nets[k]))
                row[f"只做多{k}可行機率"] = prob_positive(np.array(longs[k]))
            res[f] = row
        out[str(h)] = res
        print(f"個股 {h} 日：{len(res)} 個特徵完成", flush=True)
    return out


def summarize(res: dict, key: str, label: str) -> None:
    for h, rows in res.items():
        items = sorted(rows.items(), key=lambda kv: -np.nan_to_num(kv[1].get(key, np.nan), nan=-1))
        n = len(items)
        hi = sum(1 for _, r in items if r.get(key, 0) >= 0.9)
        print(f"\n{label} {h} 日（{n} 個特徵；可行機率 ≥ 90% 的有 {hi} 個，若全部無效預期約 {n * 0.1:.0f} 個會因運氣達到 90%）")
        for f, r in items[:8]:
            print(f"  {f:<28} {key} {r[key]:.0%}  " + "  ".join(f"{k} {v:+.3f}" if isinstance(v, float) and abs(v) < 5 and "機率" not in k else "" for k, v in r.items() if k in ("樣本外IC",)))


def main() -> None:
    import sys

    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    m = prev.get("market") if "--stocks-only" in sys.argv and prev.get("market") else market_features()
    s = stock_features()
    OUT.write_text(json.dumps({"market": m, "stocks": s}, ensure_ascii=False, indent=1, default=float))
    summarize(m, "持有空手可行機率", "大盤")
    summarize(s, "多空期貨 0.30%可行機率", "個股")
    print(f"\n已寫入 {OUT}")


if __name__ == "__main__":
    main()

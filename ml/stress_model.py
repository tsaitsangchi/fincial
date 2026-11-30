"""壓力分數模型：市場壓力越大，之後的平均報酬越高（風險溢酬），以「平均報酬」評估。

來源：特徵相關性報告（2006–2022）發現 VIX、波動、跌幅、外資賣超與未來 20 日報酬
同方向的年份多達 14–15/17；之前的方向模型用「會不會漲」（BSS）評估，所以沒有抓到。

事先設定（執行前固定）
- 壓力成分與方向（事先依經濟意義決定，不用資料挑選）：
    vix（+）、twii_vol_60（+）、−twii_drawdown_250（跌越深越大）、
    −foreign_net_20（外資賣越多越大）、opt_pc_volume_20（+，2006 起）
- 每個成分轉成「擴張視窗百分位」：今天的值在過去全部值（含今天、至少 250 天）中的排名；
  壓力分數 = 可用成分的平均（0–1）。只用當天以前的資料。
- 部位：50% + 50% × 壓力分數（50%–100%）；與上次部位相差 ≥ 10 個百分點才調整，
  成本每單位部位變動 0.2%。t 收盤決定，賺 t → t+1 的含息報酬。
- 比較：相同平均部位的固定持股（公平比較）、一直持有 100%。
- 門檻（驗證期 2010–2022）：夏普值 ≥ 固定持股 + 0.1，且年化報酬 ≥ 固定持股。
- 2023 年以後只作參考（大盤保留期已用於乖離率檢驗，不再是乾淨的保留期），
  通過者以 ≥ 3 個月紙上交易確認。

用法：ml/.venv/bin/python ml/stress_model.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import market_model as mm

COMPONENTS = {"vix": +1, "twii_vol_60": +1, "twii_drawdown_250": -1, "foreign_net_20": -1, "opt_pc_volume_20": +1}
MIN_HISTORY = 250
BAND = 0.10
COST = 0.002
VALID = ("2010-01-01", "2022-12-31")


def expanding_percentile(x: pd.Series) -> pd.Series:
    """今天的值在過去全部有效值（含今天）中的百分位；不足 MIN_HISTORY 天為缺值。"""
    vals = x.to_numpy()
    out = np.full(len(vals), np.nan)
    seen: list[float] = []
    import bisect
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        bisect.insort(seen, v)
        if len(seen) >= MIN_HISTORY:
            out[i] = bisect.bisect_right(seen, v) / len(seen)
    return pd.Series(out, index=x.index)


def stress(df: pd.DataFrame) -> pd.Series:
    parts = pd.concat({k: expanding_percentile(sign * df[k]) for k, sign in COMPONENTS.items()}, axis=1)
    return parts.mean(axis=1, skipna=True).where(parts.notna().sum(axis=1) >= 3)


def backtest(ret: pd.Series, target: pd.Series) -> tuple[pd.Series, pd.Series]:
    exposure, held, cost = [], None, []
    for t in target:
        if np.isnan(t):
            t = held if held is not None else 0.75
        if held is None or abs(t - held) >= BAND:
            cost.append(0.0 if held is None else abs(t - held) * COST)
            held = t
        else:
            cost.append(0.0)
        exposure.append(held)
    e = pd.Series(exposure, index=target.index)
    return e * ret - pd.Series(cost, index=target.index), e


def stats(r: pd.Series) -> dict:
    w = (1 + r).cumprod()
    return {"年化報酬": w.iloc[-1] ** (252 / len(r)) - 1, "年化波動": r.std() * np.sqrt(252),
            "夏普值": r.mean() / r.std() * np.sqrt(252), "最大回落": float((w / w.cummax() - 1).min())}


def evaluate(df: pd.DataFrame, s: pd.Series, start: str, end: str, label: str) -> bool:
    ret = df.loc[start:end, "ret_next"].dropna()
    target = (0.5 + 0.5 * s).reindex(ret.index)
    strat, exposure = backtest(ret, target)
    avg = float(exposure.mean())
    const = avg * ret
    table = pd.DataFrame({"壓力分數部位": stats(strat), f"固定 {avg:.0%} 持股": stats(const), "一直持有 100%": stats(ret)}).T
    print(f"\n== {label}（{ret.index[0].date()} ~ {ret.index[-1].date()}，已扣成本）")
    print(table.to_string(formatters={"年化報酬": "{:+.2%}".format, "年化波動": "{:.2%}".format, "夏普值": "{:.2f}".format, "最大回落": "{:+.2%}".format}))
    # 依壓力五分位的未來 20 日平均報酬（不重疊取樣）
    fwd = df.loc[ret.index, "fwd_20"]
    x = pd.DataFrame({"s": s.reindex(ret.index), "fwd": fwd}).dropna().iloc[::20]
    q = pd.qcut(x["s"], 5, labels=["最低", "偏低", "中等", "偏高", "最高"])
    by = x.groupby(q, observed=True)["fwd"].agg(["mean", "median", "size"])
    print("  依壓力五分位的未來 20 日報酬（不重疊）：" + "  ".join(f"{i}：平均 {r['mean']:+.2%}／中位 {r['median']:+.2%}（{int(r['size'])}）" for i, r in by.iterrows()))
    sr, sc = stats(strat), stats(const)
    passed = sr["夏普值"] >= sc["夏普值"] + 0.1 and sr["年化報酬"] >= sc["年化報酬"]
    print(f"  門檻（夏普值 ≥ 固定持股 + 0.1，且年化報酬 ≥ 固定持股）：{'通過' if passed else '未通過'}")
    return passed


def main() -> None:
    pd.set_option("display.width", 200)
    df1, feats, _ = mm.load(mm.DB, 1)
    missing = [k for k in COMPONENTS if k not in feats]
    if missing:
        raise SystemExit(f"缺少特徵 {missing}：請先執行 fincial market-features")
    df = df1[list(COMPONENTS)].copy()
    df["ret_next"] = df1["fwd_ret"]
    df["fwd_20"] = mm.load(mm.DB, 20)[0]["fwd_ret"].reindex(df.index)
    s = stress(df)
    evaluate(df, s, *VALID, "驗證期（門檻依據）")
    evaluate(df, s, "2023-01-01", "2026-12-31", "2023 年以後（只作參考）")
    last = s.dropna().index[-1]
    print(f"\n最新 {last.date()}：壓力分數 {s[last]:.2f} → 建議持股 {0.5 + 0.5 * s[last]:.0%}")


if __name__ == "__main__":
    main()

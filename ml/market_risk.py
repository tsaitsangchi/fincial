"""大盤風險工具：極端行情機率、波動率預測、波動率目標部位。

先前的實驗顯示大盤「方向」預測不到，但「風險」預測得到（波動有聚集現象）。
本工具只做風險：

1. 未來 10 日極端行情機率：P(報酬 < −5%)、P(報酬 > +3%)，用波動相關特徵的邏輯迴歸。
2. 未來 20 日已實現波動率預測：log 波動率的線性迴歸，與「直接用過去 20 日波動率」比較。
3. 波動率目標部位：建議持股比例 = 目標波動 15% ÷ 預測波動率（上限 100%）。
   依據 Moreira & Muir (2017)：波動高時減碼、波動低時加碼，可以在報酬相近下降低風險。

事先設定的驗證（逐年 walk-forward，2010 年起；訓練集與測試期間隔 25 個交易日）
- 波動率預測：測試期 log 波動率的 RMSE 要比「過去 20 日波動率」小。
- 波動率目標：扣除成本（每變動 1 單位部位 0.2%，部位變動小於 10% 不調整）後，
  夏普值比一直持有大盤高，而且最大回落比較小。

用法：ml/.venv/bin/python ml/market_risk.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import market_model as mm

FIRST_TEST_YEAR = 2010
GAP_DAYS = 25
VOL_FEATURES = ["twii_vol_20", "twii_vol_60", "twii_range_20", "vix", "twii_drawdown_250"]
TARGET_VOL = 0.15
MAX_EXPOSURE = 1.0
REBALANCE_BAND = 0.10
COST_PER_UNIT = 0.002  # 0050 等 ETF：手續費 + 0.1% 證交稅的單邊概估
TAILS = {"大跌<-5%": lambda r: r < -0.05, "大漲>+3%": lambda r: r > 0.03}


def load() -> pd.DataFrame:
    df10, feats, _ = mm.load(mm.DB, 10)
    df1, _, _ = mm.load(mm.DB, 1)
    df = df10.rename(columns={"fwd_ret": "fwd_10"}).drop(columns=["y"])
    df["ret_next"] = df1["fwd_ret"]  # t 收盤到 t+1 收盤
    # 未來 20 日已實現波動率（年化）：t+1 … t+20 的日報酬
    future = pd.concat([df["ret_next"].shift(-k) for k in range(20)], axis=1)
    df["future_vol"] = future.std(axis=1, ddof=1) * np.sqrt(252)
    df.loc[future.notna().sum(axis=1) < 20, "future_vol"] = np.nan
    return df


def walk_forward(df: pd.DataFrame, fit_predict) -> pd.Series:
    out = []
    for year in sorted({d.year for d in df.index if d.year >= FIRST_TEST_YEAR}):
        test = df[df.index.year == year]
        start = df.index.get_loc(test.index[0])
        train = df.iloc[: max(0, start - GAP_DAYS)]
        out.append(pd.Series(fit_predict(train, test), index=test.index))
    return pd.concat(out)


def vol_model(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    def x(d):
        return np.column_stack([np.log(d["twii_vol_20"]), np.log(d["twii_vol_60"]), np.log(d["vix"]), d["twii_range_20"]])
    tr = train.dropna(subset=["future_vol", *VOL_FEATURES])
    m = LinearRegression().fit(x(tr), np.log(tr["future_vol"]))
    xt = x(test.fillna(train[VOL_FEATURES].median()))
    return np.exp(m.predict(xt))


def tail_model(event):
    def fit_predict(train, test):
        tr = train.dropna(subset=["fwd_10"])
        y = event(tr["fwd_10"]).astype(float)
        model = mm.logistic(0.1)().fit(tr[VOL_FEATURES], y)
        return model.predict_proba(test[VOL_FEATURES])[:, 1]
    return fit_predict


def vol_target_backtest(df: pd.DataFrame, pred_vol: pd.Series) -> pd.DataFrame:
    """t 收盤依預測波動決定部位，賺 t → t+1 的報酬；部位變動超過 10% 才調整。"""
    rows, exposure = [], 0.0
    for date, v in pred_vol.items():
        r = df.at[date, "ret_next"]
        if np.isnan(r) or np.isnan(v):
            continue
        target = min(MAX_EXPOSURE, TARGET_VOL / v)
        cost = 0.0
        if abs(target - exposure) > REBALANCE_BAND or exposure == 0.0:
            cost = abs(target - exposure) * COST_PER_UNIT
            exposure = target
        rows.append({"date": date, "strategy": exposure * r - cost, "hold": r, "exposure": exposure, "cost": cost})
    return pd.DataFrame(rows).set_index("date")


def stats(r: pd.Series) -> dict:
    wealth = (1 + r).cumprod()
    return {
        "年化報酬": (wealth.iloc[-1] ** (252 / len(r))) - 1,
        "年化波動": r.std() * np.sqrt(252),
        "夏普值": r.mean() / r.std() * np.sqrt(252),
        "最大回落": float((wealth / wealth.cummax() - 1).min()),
    }


def risk_state(p_down: float, history: pd.Series) -> str:
    pct = (history < p_down).mean()
    return "極端" if pct >= 0.9 else "偏高" if pct >= 0.7 else "正常"


def main() -> None:
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")
    df = load()

    # 1. 波動率預測
    pred_vol = walk_forward(df, vol_model)
    ok = df.loc[pred_vol.index, "future_vol"].notna()
    actual = np.log(df.loc[pred_vol.index[ok], "future_vol"])
    rmse_model = np.sqrt(((np.log(pred_vol[ok]) - actual) ** 2).mean())
    rmse_naive = np.sqrt(((np.log(df.loc[pred_vol.index[ok], "twii_vol_20"]) - actual) ** 2).mean())
    print(f"== 未來 20 日波動率預測（{FIRST_TEST_YEAR} 起樣本外）")
    print(f"  log 波動 RMSE：模型 {rmse_model:.3f}，過去 20 日波動 {rmse_naive:.3f} → {'通過' if rmse_model < rmse_naive else '未通過'}")

    # 2. 極端行情機率
    print("\n== 未來 10 日極端行情機率（樣本外 BSS，> 0 代表比歷史頻率準）")
    tails = {}
    for name, event in TAILS.items():
        p = walk_forward(df, tail_model(event))
        y = event(df.loc[p.index, "fwd_10"]).astype(float).where(df.loc[p.index, "fwd_10"].notna())
        m = y.notna()
        base = y[m].expanding().mean().shift(1).fillna(y[m].mean())
        bss = 1 - ((p[m] - y[m]) ** 2).mean() / ((base - y[m]) ** 2).mean()
        yearly = pd.Series({yr: 1 - ((p[m][p[m].index.year == yr] - y[m][y[m].index.year == yr]) ** 2).mean() / ((base[base.index.year == yr] - y[m][y[m].index.year == yr]) ** 2).mean() for yr in sorted(set(p.index.year[m]))})
        tails[name] = p
        print(f"  {name}：BSS {bss:+.3f}，為正年數 {(yearly > 0).sum()}/{len(yearly)}，歷史頻率 {y[m].mean():.1%}")

    # 3. 波動率目標
    bt = vol_target_backtest(df, pred_vol)
    s_strategy, s_hold = stats(bt["strategy"]), stats(bt["hold"])
    passed = s_strategy["夏普值"] > s_hold["夏普值"] and s_strategy["最大回落"] > s_hold["最大回落"]
    print(f"\n== 波動率目標（目標 {TARGET_VOL:.0%}，部位上限 {MAX_EXPOSURE:.0%}，已扣成本）vs 一直持有")
    print(pd.DataFrame({"波動率目標": s_strategy, "一直持有": s_hold}).T.to_string())
    print(f"  平均部位 {bt['exposure'].mean():.0%}，成本合計每年 {bt['cost'].mean() * 252:.2%} → {'通過' if passed else '未通過'}")
    yearly = bt.groupby(bt.index.year)[["strategy", "hold"]].apply(lambda g: (1 + g).prod() - 1)
    print("  各年報酬：")
    print(yearly.T.to_string())

    # 4. 最新一天
    last = df.index[-1]
    latest_vol = float(vol_model(df, df.loc[[last]])[0])
    p_now = {name: float(tail_model(ev)(df, df.loc[[last]])[0]) for name, ev in TAILS.items()}
    state = risk_state(p_now["大跌<-5%"], tails["大跌<-5%"])
    exposure = min(MAX_EXPOSURE, TARGET_VOL / latest_vol)
    print(f"\n== {last.date()} 大盤風險")
    print(f"  預測未來 20 日波動率：{latest_vol:.0%}（過去 20 日 {df.at[last, 'twii_vol_20']:.0%}）")
    for name, p in p_now.items():
        print(f"  未來 10 日{name}的機率：{p:.0%}")
    print(f"  風險狀態：{state}；波動率目標建議持股比例：{exposure:.0%}")


if __name__ == "__main__":
    main()

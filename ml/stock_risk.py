"""個股風險工具：未來 20 日波動率與極端漲跌機率。

先前的實驗顯示個股特徵預測的是「風險」（結果的分散程度），不是平均報酬。
本工具只做風險：
1. 未來 20 日已實現波動率（t+1 開盤起 20 個交易日的日報酬標準差，年化）。
   模型：log 波動率對風險特徵的線性迴歸；與「過去 60 日波動率」比較。
2. 極端漲跌機率：未來 20 日超額報酬的絕對值，落在當天前 10%（基準 10%）。

事先設定的驗證
- 驗證期 2015–2022 逐年 walk-forward；保留期 2023 年以後（第一次用於「波動率」這個目標）。
- 門檻：每日橫斷面 Spearman(預測, 實際波動) 比基準高，驗證期 ≥ 6/8 年、保留期平均也較高；
  極端漲跌機率的 BSS > 0。

用法：ml/.venv/bin/python ml/stock_risk.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

import stock_model as s1

VALID_YEARS = range(2015, 2023)
HOLDOUT_START = 2023
WINDOW = 20
PURGE = 25
EXTREME_QUANTILE = 0.9
# 風險相關的特徵（原始值取 log 或直接使用）
LOG_FEATS = ["vol_20", "vol_60", "idio_vol_60"]
RAW_FEATS = ["max_ret_20", "margin_util", "short_margin_ratio", "log_turnover_60", "beta_60", "is_loss", "high_250_gap"]


def build(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw[["date", "stock_id", "industry", *LOG_FEATS, *RAW_FEATS, "fwd_ret_1", "excess_20"]].copy()
    df["day"] = df["date"].rank(method="dense").astype(int)
    df = df.sort_values(["stock_id", "day"]).reset_index(drop=True)
    # 未來 20 日：同一檔、連續的成員交易日
    g = df.groupby("stock_id")
    window = pd.concat([g["fwd_ret_1"].shift(-k) for k in range(WINDOW)], axis=1)
    span = g["day"].shift(-(WINDOW - 1)) - df["day"]
    df["future_vol"] = window.std(axis=1, ddof=1) * np.sqrt(252)
    df.loc[(window.notna().sum(axis=1) < WINDOW) | (span != WINDOW - 1), "future_vol"] = np.nan
    abs_exc = df["excess_20"].abs()
    cut = abs_exc.groupby(df["date"]).transform(lambda s: s.quantile(EXTREME_QUANTILE))
    df["extreme"] = (abs_exc >= cut).astype(float).where(abs_exc.notna())
    return df


def design(d: pd.DataFrame, medians: pd.Series) -> np.ndarray:
    x = d[LOG_FEATS + RAW_FEATS].fillna(medians)
    cols = [np.log(x[c].clip(lower=1e-4)) for c in LOG_FEATS] + [x[c] for c in RAW_FEATS]
    return np.column_stack(cols)


def fit_predict(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    med = train[LOG_FEATS + RAW_FEATS].median()
    tr = train.dropna(subset=["future_vol"])
    vol = LinearRegression().fit(design(tr, med), np.log(tr["future_vol"]))
    te = train.dropna(subset=["extreme"])
    ext = LogisticRegression(C=0.1, max_iter=2000).fit(design(te, med), te["extreme"])
    x = design(test, med)
    return np.exp(vol.predict(x)), ext.predict_proba(x)[:, 1]


def walk_forward(df: pd.DataFrame, years) -> pd.DataFrame:
    out = []
    for y in years:
        test = df[df["date"].dt.year == y]
        if test.empty:
            continue
        train = df[df["day"] < test["day"].min() - PURGE]
        pv, pe = fit_predict(train, test)
        out.append(test.assign(pred_vol=pv, p_extreme=pe))
    return pd.concat(out)


def spearman_by_date(r: pd.DataFrame, col: str) -> pd.Series:
    x = r.dropna(subset=[col, "future_vol"])
    return x.groupby("date").apply(lambda g: g[col].corr(g["future_vol"], method="spearman"))


def evaluate(r: pd.DataFrame, label: str) -> dict:
    model, naive = spearman_by_date(r, "pred_vol"), spearman_by_date(r, "vol_60")
    by_year = pd.DataFrame({"模型": model, "過去60日波動": naive}).groupby(lambda d: d.year).mean()
    e = r.dropna(subset=["extreme"])
    bss = 1 - ((e["p_extreme"] - e["extreme"]) ** 2).mean() / ((1 - EXTREME_QUANTILE) * EXTREME_QUANTILE)
    print(f"== {label}")
    print(by_year.T.to_string(float_format=lambda v: f"{v:+.3f}"))
    better = int((by_year["模型"] > by_year["過去60日波動"]).sum())
    print(f"  平均 Spearman：模型 {model.mean():+.3f}、基準 {naive.mean():+.3f}；模型較好的年數 {better}/{len(by_year)}")
    print(f"  極端漲跌機率 BSS：{bss:+.3f}（基準頻率 {1 - EXTREME_QUANTILE:.0%}）")
    return {"model": model.mean(), "naive": naive.mean(), "better_years": better, "years": len(by_year), "bss": bss}


def main() -> None:
    raw, _ = s1.load_panel()
    df = build(raw)
    v = evaluate(walk_forward(df, VALID_YEARS), f"驗證期 {VALID_YEARS.start}–{VALID_YEARS.stop - 1}")
    h = evaluate(walk_forward(df, range(HOLDOUT_START, df["date"].dt.year.max() + 1)), f"保留期 {HOLDOUT_START} 起")
    passed = v["better_years"] >= 6 and h["model"] > h["naive"] and v["bss"] > 0 and h["bss"] > 0
    print(f"\n門檻：{'通過' if passed else '未通過'}")

    # 最新一天：用全部資料訓練
    last = df["date"].max()
    today = df[df["date"] == last].copy()
    pv, pe = fit_predict(df[df["day"] < today["day"].min() - PURGE], today)
    today["pred_vol"], today["p_extreme"] = pv, pe
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    names = dict(con.execute("SELECT stock_id, name FROM securities").fetchall())
    con.close()
    today["name"] = today["stock_id"].map(names).fillna("")
    cols = ["stock_id", "name", "industry", "pred_vol", "vol_60", "p_extreme"]
    fmt = {"pred_vol": "{:.0%}".format, "vol_60": "{:.0%}".format, "p_extreme": "{:.0%}".format}
    print(f"\n== {last.date()} 選股範圍 {len(today)} 檔")
    print("高風險（預測波動最高，容易暴漲暴跌：部位要小，避免放空）：")
    print(today.nlargest(10, "pred_vol")[cols].to_string(index=False, formatters=fmt))
    print("\n低風險（預測波動最低）：")
    print(today.nsmallest(10, "pred_vol")[cols].to_string(index=False, formatters=fmt))


if __name__ == "__main__":
    main()

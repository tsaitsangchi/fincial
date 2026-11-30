"""個股波動模型 v2：加入大盤波動狀態，讓預測對「整體波動急升」反應較快。

問題：v1 只用個股自己的波動歷史，2026 年波動急升時預估偏低（例：預估 48%、近 20 日實際 71%），
保留期 2026 年也因此落在目標波動範圍外。

事先設定（執行前固定）
- v2 = v1 的特徵 + log(大盤 20 日波動)、大盤 20/60 日波動比、log(VIX)、|個股 5 日報酬|。
  大盤變數同一天對每檔都一樣：不影響排名，但影響「水準」，而水準決定部位大小。
- 驗證期 2015–2022 逐年 walk-forward（與 v1 相同的訓練方式）。2023 年以後已用過一次，
  不再使用；通過者以紙上交易確認。
- 門檻（三者皆須）：
  1. 全部樣本的 log 波動 RMSE 比 v1 小
  2. 大盤高波動月份（大盤 20 日波動前 20%）的「實際 / 預測」中位數比 v1 更接近 1
  3. 相關性版本的目標波動（max(20, 60 日) 平均相關，目標 15%）落在 ±25% 的年份 ≥ v1

用法：ml/.venv/bin/python ml/stock_risk_v2.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import decision_backtest as db
import market_model as mm
import stock_model as s1
import stock_risk as sr

YEARS = range(2015, 2023)
CANDIDATE_VERSION = "risk-v2-candidate-walkforward"
MARKET = ["twii_vol_20", "twii_vol_ratio", "vix"]


def build() -> pd.DataFrame:
    raw, _ = s1.load_panel()
    df = sr.build(raw)
    df["abs_ret_5"] = raw.set_index(["date", "stock_id"]).loc[list(zip(df["date"], df["stock_id"])), "ret_5"].abs().to_numpy()
    m, _, _ = mm.load(mm.DB, 1)
    df = df.merge(m[MARKET], left_on="date", right_index=True, how="left")
    return df


def design_v2(d: pd.DataFrame, med: pd.Series) -> np.ndarray:
    base = sr.design(d, med[sr.LOG_FEATS + sr.RAW_FEATS])
    x = d[MARKET + ["abs_ret_5"]].fillna(med[MARKET + ["abs_ret_5"]])
    extra = np.column_stack([np.log(x["twii_vol_20"].clip(lower=1e-4)), x["twii_vol_ratio"], np.log(x["vix"].clip(lower=1e-4)), x["abs_ret_5"]])
    return np.column_stack([base, extra])


def walk_forward(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for y in YEARS:
        test = df[df["date"].dt.year == y]
        train = df[df["day"] < test["day"].min() - sr.PURGE].dropna(subset=["future_vol"])
        med = train[sr.LOG_FEATS + sr.RAW_FEATS + MARKET + ["abs_ret_5"]].median()
        v1 = LinearRegression().fit(sr.design(train, med[sr.LOG_FEATS + sr.RAW_FEATS]), np.log(train["future_vol"]))
        v2 = LinearRegression().fit(design_v2(train, med), np.log(train["future_vol"]))
        out.append(test.assign(v1=np.exp(v1.predict(sr.design(test, med[sr.LOG_FEATS + sr.RAW_FEATS]))),
                               v2=np.exp(v2.predict(design_v2(test, med)))))
    return pd.concat(out)


def write_candidate(r: pd.DataFrame) -> None:
    con = sqlite3.connect(s1.DB, timeout=120)
    try:
        con.execute("DELETE FROM risk_predictions WHERE model_version = ?", (CANDIDATE_VERSION,))
        rows = [(d.strftime("%Y-%m-%d"), "stock", sid, "pred_vol_20", float(v), CANDIDATE_VERSION) for d, sid, v in zip(r["date"], r["stock_id"], r["v2"])]
        # 大盤預測沿用 v1 的 walk-forward（v2 只改個股）
        rows += [(d, "market", "TAIEX", "pred_vol_20", v, CANDIDATE_VERSION) for d, v in con.execute(
            "SELECT date, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'market' AND metric = 'pred_vol_20'")]
        con.executemany("INSERT INTO risk_predictions (date, scope, id, metric, value, model_version) VALUES (?, ?, ?, ?, ?, ?)", rows)
        con.commit()
    finally:
        con.close()


def years_in_band(version: str) -> tuple[int, int, str]:
    p, mv = db.load(version)
    _, yearly = db.corr_target_years(p, mv)
    inside = int(((yearly >= db.TARGET * 0.75) & (yearly <= db.TARGET * 1.25)).sum())
    return inside, len(yearly), "  ".join(f"{y}:{v:.1%}" for y, v in yearly.items())


def main() -> None:
    df = build()
    r = walk_forward(df).dropna(subset=["future_vol"])
    log_real = np.log(r["future_vol"])
    rmse = {k: float(np.sqrt(((np.log(r[k]) - log_real) ** 2).mean())) for k in ("v1", "v2")}
    hi = r["twii_vol_20"] >= r.groupby(r["date"].dt.to_period("M"))["twii_vol_20"].transform("first").quantile(0.8)
    ratio = {k: float((r.loc[hi, "future_vol"] / r.loc[hi, k]).median()) for k in ("v1", "v2")}
    print(f"== 個股波動 v1 vs v2（驗證期 {YEARS.start}–{YEARS.stop - 1}，{len(r):,} 筆）")
    print(f"  log 波動 RMSE：v1 {rmse['v1']:.4f}、v2 {rmse['v2']:.4f}")
    print(f"  大盤高波動時（前 20%）實際 / 預測中位數：v1 {ratio['v1']:.3f}、v2 {ratio['v2']:.3f}")

    write_candidate(r)
    b1 = years_in_band("risk-v1-walkforward")
    b2 = years_in_band(CANDIDATE_VERSION)
    print(f"  相關性目標波動落在 ±25% 的年份：v1 {b1[0]}/{b1[1]}（{b1[2]}）")
    print(f"                                   v2 {b2[0]}/{b2[1]}（{b2[2]}）")
    passed = rmse["v2"] < rmse["v1"] and abs(ratio["v2"] - 1) < abs(ratio["v1"] - 1) and b2[0] >= b1[0]
    print(f"  門檻：{'通過' if passed else '未通過'}")


if __name__ == "__main__":
    main()

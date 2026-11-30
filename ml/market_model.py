"""大盤未來 N 日多空機率：walk-forward 評估與最新一天的預測。

輸入：`fincial market-features` 寫入資料庫的特徵與標籤（特徵已確認沒有偷看未來）。

評估方式
- 逐年 walk-forward：預測第 Y 年時，只用 Y 年以前的資料訓練（擴張視窗）。
- Purge：訓練集最後 N 列的標籤會跨進測試期，所以要剔除，避免答案洩漏。
- 基準是「氣候值」：直接用訓練期的上漲比例當作機率（約 61%）。
  Brier skill score (BSS) > 0 才代表模型比「永遠回答歷史上漲比例」更好。

用法：ml/.venv/bin/python ml/market_model.py [--db data/fincial.db] [--horizon 10]
"""

from __future__ import annotations

import os
import argparse
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# 2006-02 起所有核心特徵（櫃買、匯率、ADR 溢價）都有值
START = "2006-02-08"
FIRST_TEST_YEAR = 2010
FUTURES = ["fut_foreign_net_oi", "fut_foreign_net_oi_chg_5"]
TREND = ["twii_gap_ma200", "twii_ret_60"]


class Climatology:
    """永遠回答訓練期的上漲比例。"""

    def fit(self, X, y):
        self.p = float(np.mean(y))
        return self

    def predict_proba(self, X):
        p = np.full(len(X), self.p)
        return np.column_stack([1 - p, p])


def logistic(c: float) -> Callable:
    return lambda: make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=c, max_iter=2000),
    )


def gbdt() -> HistGradientBoostingClassifier:
    # 樣本少（約 580 個獨立的 10 日區間），樹要淺、葉子要大
    return HistGradientBoostingClassifier(
        max_depth=3,
        learning_rate=0.03,
        max_iter=150,
        min_samples_leaf=150,
        l2_regularization=1.0,
        random_state=0,
    )


@dataclass
class Candidate:
    name: str
    features: list[str]
    make: Callable
    first_test_year: int = FIRST_TEST_YEAR


DB = Path(os.environ.get("FINCIAL_DB", "data/fincial.db"))


def load(db: Path = DB, horizon: int = 10, feature_set: str = "market") -> tuple[pd.DataFrame, list[str], int]:
    """從 SQLite 讀取特徵（長格式轉寬表）與 horizon 日標籤。

    回傳的表格：每列一個交易日，欄位為特徵（依 Rust 端的原始順序）、
    `fwd_ret`（未來報酬）與 `y`（上漲為 1）。
    """
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT columns FROM feature_sets WHERE name = ?", (feature_set,)).fetchone()
        if row is None:
            raise SystemExit(f"{db} 沒有特徵組 {feature_set}，請先執行：fincial market-features")
        features = row[0].split(",")
        long = pd.read_sql(
            "SELECT date, name, value FROM feature_values WHERE feature_set = ?", con, params=(feature_set,)
        )
        labels = pd.read_sql(
            "SELECT date, fwd_return FROM labels WHERE label_set = ? AND horizon = ?",
            con,
            params=(feature_set, horizon),
        )
    finally:
        con.close()
    if labels.empty:
        raise SystemExit(f"沒有 {horizon} 日標籤，請執行：fincial market-features --horizons {horizon}")

    df = long.pivot(index="date", columns="name", values="value").reindex(columns=features)
    df.index = pd.to_datetime(df.index)
    fwd = labels.set_index(pd.to_datetime(labels["date"]))["fwd_return"]
    df = df.join(fwd.rename("fwd_ret")).sort_index()
    df["y"] = (df["fwd_ret"] > 0).astype(float).where(df["fwd_ret"].notna())
    return df.loc[START:], features, horizon


def walk_forward(
    df: pd.DataFrame, cand: Candidate, horizon: int, last_test_year: int | None = None
) -> pd.DataFrame:
    """回傳每個測試列的樣本外機率與同期的氣候值。"""
    out = []
    labeled = df["y"].notna()
    years = sorted(
        {
            d.year
            for d in df.index[labeled]
            if d.year >= cand.first_test_year and (last_test_year is None or d.year <= last_test_year)
        }
    )
    for year in years:
        test = df[(df.index.year == year) & labeled]
        start = df.index.get_loc(test.index[0])
        train = df.iloc[: max(0, start - horizon)]  # purge 跨進測試期的標籤
        train = train[train["y"].notna()].dropna(subset=cand.features, how="all")
        if len(train) < 250:
            continue
        # 訓練期完全沒有值的特徵（例如 2018 年以前的期貨籌碼）這一期先不用
        usable = [f for f in cand.features if train[f].notna().any()]
        model = cand.make().fit(train[usable], train["y"])
        out.append(
            pd.DataFrame(
                {
                    "p": model.predict_proba(test[usable])[:, 1],
                    "clim": train["y"].mean(),
                    "y": test["y"],
                    "fwd_ret": test["fwd_ret"],
                },
                index=test.index,
            )
        )
    return pd.concat(out)


def scores(r: pd.DataFrame) -> dict:
    brier = brier_score_loss(r["y"], r["p"])
    brier_clim = brier_score_loss(r["y"], r["clim"])
    return {
        "rows": len(r),
        "brier": brier,
        "bss": 1 - brier / brier_clim,
        "log_loss": log_loss(r["y"], r["p"], labels=[0, 1]),
        "auc": roc_auc_score(r["y"], r["p"]) if r["y"].nunique() > 1 else float("nan"),
        "accuracy": float(((r["p"] > 0.5) == (r["y"] == 1)).mean()),
    }


def yearly_bss(r: pd.DataFrame) -> pd.Series:
    def bss(g):
        return 1 - brier_score_loss(g["y"], g["p"]) / brier_score_loss(g["y"], g["clim"])

    return r.groupby(r.index.year).apply(bss)


def by_confidence(r: pd.DataFrame) -> pd.DataFrame:
    """依預測機率分三組：實際上漲比例與平均報酬是否跟著遞增。"""
    groups = pd.qcut(r["p"], 3, labels=["偏空", "中性", "偏多"])
    return r.groupby(groups, observed=True).agg(
        預測機率=("p", "mean"), 實際上漲=("y", "mean"), 平均報酬=("fwd_ret", "mean"), 列數=("y", "size")
    )


def explain_logistic(model, features: list[str], row: pd.DataFrame, top: int = 6) -> list[tuple[str, float]]:
    """邏輯迴歸各特徵對今天這一列的貢獻（標準化值 × 係數，單位是 log-odds）。"""
    imputer, scaler, lr = model.named_steps.values()
    z = scaler.transform(imputer.transform(row[features]))[0]
    contrib = z * lr.coef_[0]
    order = np.argsort(-np.abs(contrib))[:top]
    return [(features[i], float(contrib[i])) for i in order]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=DB)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--report", type=Path, default=Path("data/market_model_report.json"))
    ap.add_argument("--oos", type=Path, default=Path("data/market_oos_predictions.csv"))
    args = ap.parse_args()

    df, all_features, horizon = load(args.db, args.horizon)
    core = [f for f in all_features if f not in FUTURES]
    candidates = [
        Candidate("氣候值（基準）", core, Climatology),
        Candidate("趨勢邏輯迴歸", TREND, logistic(1.0)),
        Candidate("邏輯迴歸（核心特徵）", core, logistic(0.05)),
        Candidate("GBDT（核心特徵）", core, gbdt),
    ]
    # 期貨籌碼 2018-06 才開始，只能從 2021 年起評估，另外和同期的核心模型比較
    late = [
        Candidate("邏輯迴歸（核心）2021+", core, logistic(0.05), 2021),
        Candidate("邏輯迴歸（核心+期貨）2021+", all_features, logistic(0.05), 2021),
    ]

    pd.set_option("display.width", 160)
    pd.set_option("display.float_format", lambda x: f"{x:.4f}")
    print(f"資料：{df.index[0].date()} ~ {df.index[-1].date()}，預測未來 {horizon} 個交易日；"
          f"樣本外測試 {FIRST_TEST_YEAR} 年起逐年滾動\n")

    results, oos = {}, {}
    for cand in candidates + late:
        r = walk_forward(df, cand, horizon)
        results[cand.name] = scores(r)
        oos[cand.name] = r
    table = pd.DataFrame(results).T[["rows", "brier", "bss", "log_loss", "auc", "accuracy"]]
    print("== 樣本外績效（BSS > 0 才比基準好；AUC 0.5 = 隨機）")
    print(table.to_string())

    best_name = max((c.name for c in candidates[1:]), key=lambda n: results[n]["bss"])
    best = next(c for c in candidates if c.name == best_name)
    r = oos[best_name]
    print(f"\n== 最佳模型：{best_name}")
    yb = yearly_bss(r)
    print("各年 BSS：" + "  ".join(f"{y % 100:02d}:{v:+.2f}" for y, v in yb.items()))
    print(f"BSS 為正的年份：{(yb > 0).sum()}/{len(yb)}")
    print("\n依預測機率分組（樣本外）：")
    print(by_confidence(r).to_string())

    # 最終模型：用全部有標籤的資料訓練，預測最新一天
    train = df[df["y"].notna()]
    latest_date = df.index[-1]
    latest = df.loc[[latest_date]]
    print(f"\n== 最新一天 {latest_date.date()}：未來 {horizon} 個交易日")
    latest_preds = {}
    for cand in candidates:
        model = cand.make().fit(train[cand.features], train["y"])
        p = float(model.predict_proba(latest[cand.features])[0, 1])
        latest_preds[cand.name] = p
        mark = "  ← 最佳" if cand.name == best_name else ""
        print(f"  {cand.name:<20} 多 {p:6.1%} / 空 {1 - p:6.1%}{mark}")
        if cand.name == best_name and hasattr(model, "named_steps"):
            print("    主要影響因素（log-odds，正 = 偏多）：")
            for name, c in explain_logistic(model, cand.features, latest):
                print(f"      {name:<24} {c:+.3f}")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "horizon": horizon,
                "data_range": [str(df.index[0].date()), str(latest_date.date())],
                "first_test_year": FIRST_TEST_YEAR,
                "out_of_sample": results,
                "best_model": best_name,
                "yearly_bss_best": {int(k): float(v) for k, v in yb.items()},
                "latest": {"date": str(latest_date.date()), "p_up": latest_preds},
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    pd.concat({k: v["p"] for k, v in oos.items()}, axis=1).join(r[["y", "fwd_ret"]]).to_csv(args.oos)
    print(f"\n已寫入 {args.report}、{args.oos}")


if __name__ == "__main__":
    main()

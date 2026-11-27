"""大盤方向預測的對照實驗（含保留測試集）。

實驗規則（避免試太多次而「試出」只是運氣好的模型）
1. 驗證期：2010–2022 年逐年 walk-forward。所有想法只在這裡比較。
2. 保留期：2023 年以後。只有在驗證期通過門檻的候選模型，才用 `--holdout` 跑一次。
3. 門檻：驗證期 BSS > 0，且 AUC 的近似 95% 下界 > 0.5。
   相鄰的 N 日標籤會重疊，計算 AUC 誤差時把樣本數除以 N（有效樣本數）。

用法
  ml/.venv/bin/python ml/direction_experiments.py                 # 驗證期
  ml/.venv/bin/python ml/direction_experiments.py --holdout 名稱…   # 保留期（只跑一次）
"""

from __future__ import annotations

import argparse
import warnings
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import market_model as mm

warnings.filterwarnings("ignore", category=RuntimeWarning)

LAST_VALID_YEAR = 2022
HOLDOUT_START = 2023

# 第一輪（R3）就有的核心特徵，作為比較的起點
CORE = [
    "twii_ret_1", "twii_ret_5", "twii_ret_20", "twii_ret_60", "twii_ret_120",
    "twii_gap_ma20", "twii_gap_ma60", "twii_gap_ma200", "twii_drawdown_250",
    "twii_vol_20", "twii_vol_60", "twii_vol_ratio", "twii_range_20", "twii_turnover_ratio",
    "tpex_rel_20", "foreign_net_5", "foreign_net_20", "trust_net_5", "trust_net_20",
    "dealer_net_5", "margin_chg_5", "margin_chg_20", "short_chg_20",
    "spx_ret_1", "spx_ret_5", "sox_ret_1", "sox_ret_5", "sox_ret_20",
    "vix", "vix_chg_5", "tsm_ret_1", "tsm_adr_premium", "usd_twd_chg_20",
]
# 外資資金與匯率（使用者建議）
FX_FLOW = [
    "usd_twd_chg_1", "usd_twd_chg_5", "usd_twd_chg_20", "usd_twd_chg_60",
    "usd_twd_gap_ma60", "usd_twd_vol_20", "usd_jpy_chg_20", "usd_krw_chg_20",
    "usd_cny_chg_20", "foreign_net_5", "foreign_net_20", "foreign_net_60", "foreign_outflow_20",
]
CALENDAR = [f"m_{m}" for m in range(1, 13)] + ["turn_of_month"]
REVERSAL = ["twii_ret_5", "twii_ret_20", "twii_drawdown_250", "twii_gap_ma20",
            "sq_twii_ret_5", "sq_twii_ret_20", "sq_twii_drawdown_250", "sq_twii_gap_ma20"]
OVERNIGHT = ["spx_ret_1", "sox_ret_1", "tsm_ret_1", "tsm_adr_premium", "twii_ret_1"]


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """模型端的前處理：月份 one-hot、月初旗標、平方項（都只由當列特徵決定）。"""
    df = df.copy()
    for m in range(1, 13):
        df[f"m_{m}"] = (df["cal_month"] == m).astype(float)
    df["turn_of_month"] = (df["cal_tdom"] <= 3).astype(float)
    for c in ["twii_ret_5", "twii_ret_20", "twii_drawdown_250", "twii_gap_ma20"]:
        df[f"sq_{c}"] = df[c] ** 2
    return df


def candidates(all_feats: list[str]) -> list[mm.Candidate]:
    uniq = lambda *groups: list(dict.fromkeys(f for g in groups for f in g))
    return [
        mm.Candidate("氣候值（基準）", CORE, mm.Climatology),
        mm.Candidate("LR 核心（R3）", CORE, mm.logistic(0.05)),
        mm.Candidate("LR 外資資金與匯率", FX_FLOW, mm.logistic(0.1)),
        mm.Candidate("LR 核心+外資匯率", uniq(CORE, FX_FLOW), mm.logistic(0.05)),
        mm.Candidate("LR 日曆效應", CALENDAR, mm.logistic(0.1)),
        mm.Candidate("LR 超跌反彈（非線性）", REVERSAL, mm.logistic(0.1)),
        mm.Candidate("LR 全部", uniq(CORE, FX_FLOW, CALENDAR, REVERSAL), mm.logistic(0.01)),
        mm.Candidate("GBDT 全部（含期貨）", uniq(CORE, FX_FLOW, ["cal_month", "cal_tdom"], mm.FUTURES), mm.gbdt),
    ]


def auc_ci(r: pd.DataFrame, horizon: int) -> tuple[float, float]:
    """AUC 與近似 95% 下界（Hanley–McNeil，樣本數以有效樣本數計）。"""
    if r["y"].nunique() < 2:
        return float("nan"), float("nan")
    auc = roc_auc_score(r["y"], r["p"])
    n1 = max(r["y"].sum() / horizon, 1)
    n0 = max((1 - r["y"]).sum() / horizon, 1)
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = np.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0))
    return auc, auc - 1.96 * se


def evaluate(df, cands, horizon, last_year, high_vol_cut=None) -> pd.DataFrame:
    rows = []
    for c in cands:
        r = mm.walk_forward(df, c, horizon, last_test_year=last_year)
        if last_year is None:
            r = r[r.index.year >= HOLDOUT_START]
        s = mm.scores(r)
        auc, lo = auc_ci(r, horizon)
        row = {"模型": c.name, "列數": s["rows"], "BSS": s["bss"], "AUC": auc, "AUC下界": lo,
               "通過": bool(s["bss"] > 0 and lo > 0.5)}
        if high_vol_cut is not None:
            hv = r[df.loc[r.index, "twii_vol_20"] > high_vol_cut]
            row["高波動AUC"] = auc_ci(hv, horizon)[0]
        rows.append(row)
    return pd.DataFrame(rows).set_index("模型")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", nargs="*", help="在保留期評估這些候選模型（名稱與驗證期表格相同）")
    args = ap.parse_args()
    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")

    df, feats, horizon = mm.load(mm.DB, 10)
    df = add_derived(df)
    cands = candidates(feats)

    if args.holdout is not None:
        chosen = [c for c in cands if c.name in args.holdout or c.name == "氣候值（基準）"]
        missing = set(args.holdout) - {c.name for c in chosen}
        if missing:
            raise SystemExit(f"找不到候選模型：{missing}")
        print(f"== 保留期 {HOLDOUT_START} 年起（只評估一次）")
        print(evaluate(df, chosen, horizon, None).to_string())
        return

    cut = df.loc[:f"{LAST_VALID_YEAR}", "twii_vol_20"].quantile(0.8)
    print(f"== 驗證期 {mm.FIRST_TEST_YEAR}–{LAST_VALID_YEAR}，未來 {horizon} 日漲跌"
          f"（高波動 = 20 日波動率 > {cut:.0%}）")
    print(evaluate(df, cands, horizon, LAST_VALID_YEAR, cut).to_string())

    print("\n== 不同預測天數（驗證期）：同一套方法，看問題是不是出在 10 天這個天數")
    rows = []
    for h in (1, 5, 10, 20):
        d, f, hh = mm.load(mm.DB, h)
        d = add_derived(d)
        for c in [
            mm.Candidate("氣候值", CORE, mm.Climatology),
            mm.Candidate("LR 隔夜美股", OVERNIGHT, mm.logistic(0.1)),
            mm.Candidate("LR 核心+外資匯率", list(dict.fromkeys(CORE + FX_FLOW)), mm.logistic(0.05)),
        ]:
            e = evaluate(d, [c], hh, LAST_VALID_YEAR).iloc[0]
            rows.append({"天數": h, "模型": c.name, "基準率": d["y"].mean(), **e[["BSS", "AUC", "AUC下界", "通過"]]})
    print(pd.DataFrame(rows).set_index(["天數", "模型"]).to_string())


if __name__ == "__main__":
    main()

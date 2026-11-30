"""反向 ETF（00632R）情緒對大盤風險的檢驗。

規則（含修訂 1）見 docs/preregistration/inverse_etf_sentiment.md，在看到任何 00632R 資料前固定；
本程式只照規則執行，不調整。

主要檢驗（風險；2015–2022 逐年 walk-forward，間隔 25 個交易日）
1. 大盤 20 日波動：現有 log 波動迴歸 vs 加入 4 個特徵。相對 RMSE 降低 ≥ 2%，且 ≥ 75% 的可評估年份較低。
2. 大盤 10 日大跌（< −5%）：現有邏輯迴歸 vs 加入 4 個特徵。BSS 提高 ≥ +0.01，且 ≥ 62.5% 的可評估年份較高。
次要檢驗（方向）：只用 4 個特徵預測 10／20 日上漲；BSS > 0 且 AUC 95% 下界 > 0.5。
2023–2026 只作參考（不是乾淨的保留期），結果方向不可與驗證期相反。

用法
  ml/.venv/bin/python ml/inverse_etf_sentiment.py             # 正式執行（需要 00632R 的日 K、融資、法人）
  ml/.venv/bin/python ml/inverse_etf_sentiment.py --selftest  # 用合成資料檢查程式（不讀 00632R）
"""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import market_model as mm
import market_risk as mr

ETF = "00632R"
INV = ["inv_turnover_share_20", "inv_turnover_surge", "inv_margin_chg_20", "inv_inst_net_20"]
VALID = range(2015, 2023)
REFERENCE = range(2023, 2027)
GAP = 25
MIN_EVAL_DAYS = 60
VOL_GATE_REL = 0.02
VOL_GATE_SHARE = 0.75
TAIL_GATE_BSS = 0.01
TAIL_GATE_SHARE = 0.625
OUT = Path("data/inverse_etf_sentiment.json")
VOL_TERMS = [("twii_vol_20", True), ("twii_vol_60", True), ("vix", True), ("twii_range_20", False)]


# ---------------------------------------------------------------- 特徵

def rolling_mean(s: pd.Series, n: int) -> pd.Series:
    """視窗內至少 75% 的日子有值才計算（成交金額偶有缺漏）。"""
    return s.rolling(n, min_periods=math.ceil(0.75 * n)).mean()


def compute_features(index: pd.DatetimeIndex, inv: pd.DataFrame, taiex_turnover: pd.Series,
                     margin_lots: pd.Series, inst_net_shares: pd.Series) -> pd.DataFrame:
    """在大盤交易日上計算 4 個特徵。

    inv：00632R 的 close、turnover（新台幣）；margin_lots：已依分割調整的融資餘額（張）；
    inst_net_shares：三大法人合計買賣超（股）。
    """
    inv = inv.reindex(index)
    turnover = inv["turnover"].where(inv["turnover"] > 0)
    taiex = taiex_turnover.reindex(index).where(lambda s: s > 0)
    share = np.log(rolling_mean(turnover, 20) / rolling_mean(taiex, 20))
    out = pd.DataFrame(index=index)
    out["inv_turnover_share_20"] = share - share.rolling(250, min_periods=250).mean()
    out["inv_turnover_surge"] = np.log(rolling_mean(turnover, 5) / rolling_mean(turnover, 60))
    m = margin_lots.reindex(index)
    out["inv_margin_chg_20"] = (m / m.shift(20) - 1).where(m.shift(20) > 0)
    net_amount = inst_net_shares.reindex(index) * inv["close"]
    out["inv_inst_net_20"] = net_amount.rolling(20, min_periods=15).sum() / turnover.rolling(20, min_periods=15).sum()
    return out.replace([np.inf, -np.inf], np.nan)


def load_etf(con: sqlite3.Connection) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    q = lambda sql, *p: pd.read_sql(sql, con, params=p)  # noqa: E731
    inv = q("SELECT date, close, turnover FROM daily_bars WHERE stock_id = ?", ETF)
    if len(inv) < 1000:
        raise SystemExit(f"{ETF} 只有 {len(inv)} 天日 K：請先 fincial watch add {ETF} 並執行 fincial sync watchlist --wait")
    inv["date"] = pd.to_datetime(inv["date"])
    inv = inv.set_index("date").sort_index()
    taiex = q("SELECT date, turnover FROM daily_bars WHERE stock_id = 'TAIEX'")
    taiex = taiex.set_index(pd.to_datetime(taiex["date"]))["turnover"].astype(float)

    margin = q("SELECT date, margin_balance FROM stock_margin WHERE stock_id = ?", ETF)
    inst = q("SELECT date, SUM(buy - sell) AS net FROM stock_institutional WHERE stock_id = ? GROUP BY date", ETF)
    if margin.empty or inst.empty:
        raise SystemExit(f"{ETF} 沒有融資或法人資料：請執行 fincial sync watchlist --wait")
    margin = margin.set_index(pd.to_datetime(margin["date"]))["margin_balance"].astype(float)
    # 分割調整：分割日以前的張數 × 分割前價 ÷ 參考價（00632R 2024-12-11 為 ÷ 7）
    for d, before, ref in con.execute("SELECT date, before_price, reference_price FROM corporate_actions WHERE stock_id = ? AND kind = 'split'", (ETF,)):
        margin[margin.index < pd.Timestamp(d)] *= before / ref
    inst = inst.set_index(pd.to_datetime(inst["date"]))["net"].astype(float)
    return inv, taiex, margin, inst


# ---------------------------------------------------------------- 模型

def vol_design(d: pd.DataFrame, med: pd.Series, extra: list[str]) -> np.ndarray:
    x = d[[f for f, _ in VOL_TERMS] + extra].fillna(med)
    cols = [np.log(x[f]) if log else x[f] for f, log in VOL_TERMS] + [x[f] for f in extra]
    return np.column_stack(cols)


def fit_vol(train: pd.DataFrame, test: pd.DataFrame, extra: list[str]) -> np.ndarray:
    tr = train.dropna(subset=["future_vol", *mr.VOL_FEATURES])
    # 訓練期完全沒有 00632R 特徵時（最早幾年）中位數也是缺值：補 0，成為常數欄、不帶資訊
    med = train[[f for f, _ in VOL_TERMS] + extra].median().fillna(0.0)
    m = LinearRegression().fit(vol_design(tr, med, extra), np.log(tr["future_vol"]))
    return np.exp(m.predict(vol_design(test, med, extra)))


def fit_logit(train: pd.DataFrame, test: pd.DataFrame, features: list[str], label: pd.Series) -> np.ndarray:
    tr = train.loc[label.loc[train.index].notna()]
    y = label.loc[tr.index].astype(float)
    usable = [f for f in features if tr[f].notna().any()]
    if not usable:  # 訓練期完全沒有這些特徵：等於沒有資訊，預測歷史頻率
        return np.full(len(test), y.mean())
    model = mm.logistic(0.1)().fit(tr[usable], y)
    return model.predict_proba(test[usable])[:, 1]


def auc_with_ci(p: np.ndarray, y: np.ndarray, horizon: int) -> tuple[float, float]:
    """AUC 與 95% 下界（Hanley–McNeil，有效樣本數 = n ÷ 天數）。"""
    pos, neg = p[y == 1], p[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    auc = (ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))
    n1, n0 = max(len(pos) / horizon, 1), max(len(neg) / horizon, 1)
    q1, q2 = auc / (2 - auc), 2 * auc**2 / (1 + auc)
    se = math.sqrt((auc * (1 - auc) + (n1 - 1) * (q1 - auc**2) + (n0 - 1) * (q2 - auc**2)) / (n1 * n0))
    return float(auc), float(auc - 1.96 * se)


def evaluate(df: pd.DataFrame, years: range) -> dict:
    """df：大盤資料（mr.load 的欄位 + fwd_20）加上 4 個特徵。回傳各年與合計的比較。"""
    down = (df["fwd_10"] < -0.05).astype(float).where(df["fwd_10"].notna())
    up = {h: (df[f"fwd_{h}"] > 0).astype(float).where(df[f"fwd_{h}"].notna()) for h in (10, 20)}
    rows = []
    for year in years:
        test = df[df.index.year == year]
        if test.empty:
            continue
        start = df.index.get_loc(test.index[0])
        train = df.iloc[: max(0, start - GAP)]
        ok = test[INV].notna().all(axis=1)
        r = pd.DataFrame(index=test.index)
        r["eval"] = ok
        r["vol_base"] = fit_vol(train, test, [])
        r["vol_aug"] = fit_vol(train, test, INV)
        r["down_base"] = fit_logit(train, test, mr.VOL_FEATURES, down)
        r["down_aug"] = fit_logit(train, test, mr.VOL_FEATURES + INV, down)
        r["down_clim"] = down.loc[train.index].mean()
        for h in (10, 20):
            r[f"up{h}"] = fit_logit(train, test, INV, up[h])
            r[f"up{h}_clim"] = up[h].loc[train.index].mean()
        rows.append(r)
    r = pd.concat(rows)
    r = r[r["eval"]]
    r["future_vol"] = df.loc[r.index, "future_vol"]
    r["down"] = down.loc[r.index]
    for h in (10, 20):
        r[f"y_up{h}"] = up[h].loc[r.index]

    def vol_stats(g):
        g = g.dropna(subset=["future_vol"])
        lr = np.log(g["future_vol"])
        return (np.sqrt(((np.log(g["vol_base"]) - lr) ** 2).mean()), np.sqrt(((np.log(g["vol_aug"]) - lr) ** 2).mean()), len(g))

    def tail_stats(g):
        g = g.dropna(subset=["down"])
        clim = ((g["down_clim"] - g["down"]) ** 2).mean()
        return (1 - ((g["down_base"] - g["down"]) ** 2).mean() / clim, 1 - ((g["down_aug"] - g["down"]) ** 2).mean() / clim, len(g))

    yearly = []
    for year, g in r.groupby(r.index.year):
        vb, va, nv = vol_stats(g)
        tb, ta, nt = tail_stats(g)
        yearly.append({"year": int(year), "days": int(len(g)), "vol_rmse_base": vb, "vol_rmse_aug": va,
                       "down_bss_base": tb, "down_bss_aug": ta, "counted": bool(len(g) >= MIN_EVAL_DAYS)})
    vb, va, _ = vol_stats(r)
    tb, ta, _ = tail_stats(r)
    counted = [y for y in yearly if y["counted"]]
    direction = {}
    for h in (10, 20):
        g = r.dropna(subset=[f"y_up{h}"])
        y = g[f"y_up{h}"].to_numpy()
        bss = 1 - ((g[f"up{h}"] - y) ** 2).mean() / ((g[f"up{h}_clim"] - y) ** 2).mean()
        auc, lo = auc_with_ci(g[f"up{h}"].to_numpy(), y, h)
        direction[f"{h}d"] = {"bss": float(bss), "auc": auc, "auc_lower": lo, "pass": bool(bss > 0 and lo > 0.5)}
    return {
        "eval_days": int(len(r)),
        "vol": {"rmse_base": float(vb), "rmse_aug": float(va), "rel_improvement": float(1 - va / vb),
                "years_better": sum(y["vol_rmse_aug"] < y["vol_rmse_base"] for y in counted), "years_counted": len(counted)},
        "down": {"bss_base": float(tb), "bss_aug": float(ta), "bss_gain": float(ta - tb),
                 "years_better": sum(y["down_bss_aug"] > y["down_bss_base"] for y in counted), "years_counted": len(counted)},
        "direction": direction,
        "yearly": yearly,
    }


def gates(v: dict) -> dict:
    k = v["vol"]["years_counted"]
    vol_ok = v["vol"]["rel_improvement"] >= VOL_GATE_REL and v["vol"]["years_better"] >= math.ceil(VOL_GATE_SHARE * k)
    down_ok = v["down"]["bss_gain"] >= TAIL_GATE_BSS and v["down"]["years_better"] >= math.ceil(TAIL_GATE_SHARE * k)
    return {"vol": bool(vol_ok), "down": bool(down_ok), "direction_10d": v["direction"]["10d"]["pass"], "direction_20d": v["direction"]["20d"]["pass"]}


def report(valid: dict, ref: dict) -> dict:
    g = gates(valid)
    pct = lambda x: f"{x:+.1%}"  # noqa: E731
    print(f"== 驗證期 {VALID.start}–{VALID.stop - 1}（可評估 {valid['eval_days']} 天）")
    v, d = valid["vol"], valid["down"]
    print(f"  大盤波動 log RMSE：現有 {v['rmse_base']:.4f}、加入後 {v['rmse_aug']:.4f}（相對改善 {pct(v['rel_improvement'])}；"
          f"較好 {v['years_better']}/{v['years_counted']} 年）→ {'通過' if g['vol'] else '未通過'}")
    print(f"  大跌機率 BSS：現有 {d['bss_base']:+.4f}、加入後 {d['bss_aug']:+.4f}（{d['bss_gain']:+.4f}；"
          f"較好 {d['years_better']}/{d['years_counted']} 年）→ {'通過' if g['down'] else '未通過'}")
    for h, x in valid["direction"].items():
        print(f"  方向 {h}（次要）：BSS {x['bss']:+.4f}、AUC {x['auc']:.3f}（下界 {x['auc_lower']:.3f}）→ {'通過' if x['pass'] else '未通過'}")
    print("  各年（可評估天數｜波動 RMSE 現有→加入｜大跌 BSS 現有→加入）：")
    for y in valid["yearly"]:
        flag = "" if y["counted"] else "（天數不足，不計）"
        print(f"    {y['year']}：{y['days']:>3} 天｜{y['vol_rmse_base']:.3f}→{y['vol_rmse_aug']:.3f}｜{y['down_bss_base']:+.3f}→{y['down_bss_aug']:+.3f}{flag}")
    rv, rd = ref["vol"], ref["down"]
    consistent = {
        "vol": not g["vol"] or rv["rel_improvement"] > 0,
        "down": not g["down"] or rd["bss_gain"] > 0,
    }
    print(f"\n== 參考 {REFERENCE.start}–{REFERENCE.stop - 1}（不作門檻）：波動相對改善 {pct(rv['rel_improvement'])}、大跌 BSS {rd['bss_gain']:+.4f}"
          f"{'' if all(consistent.values()) else '　⚠ 與驗證期方向相反'}")
    adopted = [k for k in ("vol", "down") if g[k] and consistent[k]]
    print(f"\n結論：{'、'.join({'vol': '大盤波動', 'down': '大跌機率'}[k] for k in adopted) + ' 通過 → ≥ 3 個月紙上交易後才用於每日報告' if adopted else '主要檢驗未通過 → 不加入風險模型'}")
    return {"gates": g, "reference_consistent": consistent, "adopted": adopted}


# ---------------------------------------------------------------- 執行

def market_frame() -> pd.DataFrame:
    df = mr.load()
    df20, _, _ = mm.load(mm.DB, 20)
    df["fwd_20"] = df20["fwd_ret"]
    return df


def selftest() -> None:
    """合成資料：其中一個特徵確實帶有未來波動的資訊，另一組完全是雜訊；檢查程式能分辨。"""
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", "2026-11-30")
    n = len(idx)
    regime = np.exp(np.convolve(rng.normal(0, 0.15, n), np.ones(40) / np.sqrt(40), mode="same"))
    # 只有「有資訊」的特徵看得到的未來波動成分（現有特徵完全不知道）
    hidden = np.convolve(rng.normal(0, 0.3, n), np.ones(20) / np.sqrt(20), mode="same")
    base = pd.DataFrame(index=idx)
    base["twii_vol_20"] = 0.18 * regime * np.exp(rng.normal(0, 0.25, n))
    base["twii_vol_60"] = base["twii_vol_20"].rolling(60, min_periods=1).mean()
    base["vix"] = 18 * regime * np.exp(rng.normal(0, 0.2, n))
    base["twii_range_20"] = 0.01 * regime * np.exp(rng.normal(0, 0.3, n))
    base["twii_drawdown_250"] = -0.1 * rng.random(n)
    base["future_vol"] = 0.18 * regime * np.exp(0.5 * hidden + rng.normal(0, 0.15, n))
    for h in (10, 20):
        base[f"fwd_{h}"] = rng.normal(0, 0.05 * regime, n)
    late = idx >= "2015-11-01"  # 00632R 的特徵約從這時才有完整 250 日視窗
    informative = base.copy()
    informative["inv_turnover_share_20"] = np.where(late, hidden + rng.normal(0, 0.1, n), np.nan)
    noise = base.copy()
    for df in (informative, noise):
        for f in INV:
            if f not in df:
                df[f] = np.where(late, rng.normal(0, 1, n), np.nan)
    good = evaluate(informative, VALID)
    bad = evaluate(noise, VALID)
    print(f"合成資料（有資訊）：波動相對改善 {good['vol']['rel_improvement']:+.1%}，較好 {good['vol']['years_better']}/{good['vol']['years_counted']} 年 → {gates(good)['vol']}")
    print(f"合成資料（純雜訊）：波動相對改善 {bad['vol']['rel_improvement']:+.1%}，較好 {bad['vol']['years_better']}/{bad['vol']['years_counted']} 年 → {gates(bad)['vol']}")
    assert gates(good)["vol"], "有資訊的特徵應該通過"
    assert not gates(bad)["vol"], "純雜訊不應該通過"
    assert good["yearly"][0]["year"] == 2015 and not good["yearly"][0]["counted"], "2015 年可評估天數不足，不列入年數"
    # 分割調整與特徵計算
    idx2 = pd.bdate_range("2024-01-01", periods=300)
    inv = pd.DataFrame({"close": 10.0, "turnover": 1e8}, index=idx2)
    f = compute_features(idx2, inv, pd.Series(1e11, index=idx2), pd.Series(1000.0, index=idx2), pd.Series(0.0, index=idx2))
    assert f["inv_margin_chg_20"].dropna().abs().max() == 0 and f["inv_turnover_surge"].dropna().abs().max() < 1e-12
    print("自我檢查通過")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
        return
    con = sqlite3.connect(f"file:{mm.DB}?mode=ro", uri=True)
    try:
        inv, taiex, margin, inst = load_etf(con)
    finally:
        con.close()
    df = market_frame()
    df = df.join(compute_features(df.index, inv, taiex, margin, inst))
    valid = evaluate(df, VALID)
    ref = evaluate(df, REFERENCE)
    result = report(valid, ref)
    OUT.write_text(json.dumps({"validation": valid, "reference": ref, **result}, ensure_ascii=False, indent=1, default=float))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    sys.exit(main())

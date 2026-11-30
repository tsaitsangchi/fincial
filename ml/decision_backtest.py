"""決策模型的驗證：分散程度、波動加權、組合波動目標（期間 2015–2022）。

這個模型不預測方向，只用已驗證的風險預測（risk-v1-walkforward 的樣本外預測）
決定「分散幾檔、每檔多少、總部位多大」。

事先設定
1. 分散程度（描述，無門檻）：每月從選股範圍隨機挑 N 檔等權重持有 12 個月
   （離開選股範圍就隨機補一檔），與 100 檔等權重比較；N ∈ {5, 10, 20, 30, 50}。
2. 權重規則：w ∝ 1 / 預測波動；單檔上限 = min(15%, 2/N)；預測波動 ≥ 80% 的高風險股上限減半。
   門檻：與等權重相比，組合的已實現波動與最大回落都較小（報酬差異如實報告）。
3. 組合波動預測：σ_p² = (Σ wβ)² σ_m² + Σ w² σ_i,idio²，其中 σ_i,idio² = max(σ_i² − β_i² σ_m², 0)。
   總部位 = min(100%, 目標 / σ_p)，目標 15%。每月調整。
   門檻：各年已實現波動落在目標 ±25%（11.25%–18.75%）的年份 ≥ 70%。
   第二個候選（第一版未通過後新增，同樣只跑一次）：以過去 24 個月「實際 / 預測波動」的
   中位數校準預測（只用已實現的月份，至少 12 個月才啟用），門檻相同。
4. 相關性版本（第二輪未通過後新增，事先設定、只跑一次）：
   σ_p² = Σ w_i² σ_i² + ρ̂ Σ_{i≠j} w_i w_j σ_i σ_j，σ_i 為預測波動，ρ̂ 為調整日前的
   100 檔「平均兩兩相關」（由等權重組合變異數反推）。候選：(a) ρ̂ = 60 日；
   (b) ρ̂ = max(20 日, 60 日)。門檻相同（各年實際波動在目標 ±25% 的年份 ≥ 6/8）。

用法：ml/.venv/bin/python ml/decision_backtest.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

import stock_model as s1

YEARS = (2015, 2022)
TARGET = 0.15
HIGH_RISK = 0.80
MAX_SINGLE = 0.15
BREADTH = (5, 10, 20, 30, 50)
DRAWS = 400
RNG = np.random.default_rng(20261127)


def load(version: str = "risk-v1-walkforward") -> tuple[pd.DataFrame, pd.Series]:
    raw, _ = s1.load_panel()
    p = raw[["date", "stock_id", "beta_60", "fwd_ret_1"]].copy()
    p = p[(p["date"].dt.year >= YEARS[0]) & (p["date"].dt.year <= YEARS[1])]
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    pred = pd.read_sql(
        "SELECT date, scope, id, metric, value FROM risk_predictions WHERE model_version = ? "
        "AND metric = 'pred_vol_20'", con, params=(version,), parse_dates=["date"])
    con.close()
    stock_vol = pred[pred["scope"] == "stock"].rename(columns={"id": "stock_id", "value": "pred_vol"})[["date", "stock_id", "pred_vol"]]
    market_vol = pred[pred["scope"] == "market"].set_index("date")["value"]
    p = p.merge(stock_vol, on=["date", "stock_id"], how="left")
    return p.sort_values(["date", "stock_id"]).reset_index(drop=True), market_vol


def month_starts(p: pd.DataFrame) -> list[pd.Timestamp]:
    return sorted(p.groupby(p["date"].dt.to_period("M"))["date"].min())


# ---------------------------------------------------------------- 1. 分散程度

def breadth(p: pd.DataFrame) -> None:  # noqa: C901
    daily = p.pivot_table(index="date", columns="stock_id", values="fwd_ret_1")
    members = p.groupby("date")["stock_id"].apply(set)
    starts = month_starts(p)
    dates = daily.index
    print("== 1. 分散程度：隨機挑 N 檔等權重持有 12 個月，相對 100 檔等權重的超額報酬")
    rows = []
    for n in BREADTH:
        excess, missed = [], []
        for s in starts:
            i0 = dates.get_loc(s)
            if i0 + 250 > len(dates):
                break
            window = daily.iloc[i0 : i0 + 250]
            ew = (1 + window.mean(axis=1, skipna=True)).prod() - 1
            # 12 個月總報酬前 10% 的股票（只算期初就在範圍內的）
            start_ids = list(members[s])
            total = (1 + window[start_ids].fillna(0)).prod() - 1
            winners = set(total.nlargest(max(1, len(total) // 10)).index)
            for _ in range(DRAWS):
                picks = list(RNG.choice(start_ids, size=min(n, len(start_ids)), replace=False))
                port = window[picks]
                # 離開選股範圍（沒有報酬資料）時，該部位視為現金報酬 0，近似「換成其他股票」
                r = (1 + port.mean(axis=1).fillna(0)).prod() - 1
                excess.append(r - ew)
                missed.append(not winners.intersection(picks))
        e = np.array(excess)
        rows.append({"檔數": n, "中位數": np.median(e), "最差10%": np.percentile(e, 10), "最好10%": np.percentile(e, 90),
                     "落後超過10%的機率": (e < -0.10).mean(), "完全錯過前10%大漲股": np.mean(missed)})
    print(pd.DataFrame(rows).set_index("檔數").to_string(float_format=lambda v: f"{v:+.1%}"))


# ---------------------------------------------------------------- 2–3. 權重與組合波動目標

def inverse_vol_weights(vol: pd.Series, n: int) -> pd.Series:
    cap = pd.Series(min(MAX_SINGLE, 2 / n), index=vol.index)
    cap[vol >= HIGH_RISK] /= 2
    w = (1 / vol) / (1 / vol).sum()
    for _ in range(50):  # 超過上限的部分重新分配給其他股票
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap[over]).sum()
        w[over] = cap[over]
        free = ~over & (w < cap)
        w[free] += excess * w[free] / w[free].sum()
    return w / w.sum()


def portfolio_vol(w: pd.Series, vol: pd.Series, beta: pd.Series, mvol: float) -> float:
    b = beta.fillna(1.0)
    idio2 = (vol**2 - (b * mvol) ** 2).clip(lower=0)
    return float(np.sqrt((w * b).sum() ** 2 * mvol**2 + (w**2 * idio2).sum()))


def average_correlation(window: pd.DataFrame) -> float:
    """等相關假設下的平均兩兩相關：由等權重組合變異數與個股變異數反推。"""
    x = window.dropna(axis=1, thresh=int(len(window) * 0.8)).fillna(0.0)
    n = x.shape[1]
    if n < 10 or len(x) < 10:
        return np.nan
    sd = x.std(ddof=1)
    var_ew = x.mean(axis=1).var(ddof=1)
    own = (sd**2).sum() / n**2
    cross = (sd.sum() ** 2 - (sd**2).sum()) / n**2
    return float(np.clip((var_ew - own) / cross, 0.0, 1.0)) if cross > 0 else np.nan


def equicorr_vol(w: pd.Series, vol: pd.Series, rho: float) -> float:
    wv = w * vol
    return float(np.sqrt((wv**2).sum() + rho * (wv.sum() ** 2 - (wv**2).sum())))


def sizing(p: pd.DataFrame, market_vol: pd.Series) -> None:
    starts = month_starts(p)
    dates = sorted(p["date"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    daily = p.pivot_table(index="date", columns="stock_id", values="fwd_ret_1")
    series = {"等權重": [], "波動加權": [], "波動加權＋目標15%": [], "波動加權＋目標15%（校準）": [],
              "相關性 (a) 60日": [], "相關性 (b) max(20,60日)": []}
    calib_corr = {"相關性 (a) 60日": [], "相關性 (b) max(20,60日)": []}
    calib = []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else dates[-1]
        x = p[(p["date"] == s)].dropna(subset=["pred_vol"]).set_index("stock_id")
        if len(x) < 20 or s not in market_vol.index:
            continue
        n = len(x)
        ew = pd.Series(1 / n, index=x.index)
        iv = inverse_vol_weights(x["pred_vol"], n)
        sigma_p = portfolio_vol(iv, x["pred_vol"], x["beta_60"], market_vol[s])
        exposure = min(1.0, TARGET / sigma_p)
        past = [c["real"] / c["pred"] for c in calib[-24:]]  # 只有已實現的月份
        factor = float(np.median(past)) if len(past) >= 12 else 1.0
        exposure_cal = min(1.0, TARGET / (sigma_p * factor))
        past = daily.iloc[max(0, pos[s] - 60) : pos[s]][x.index]  # 只用調整日以前
        rho60, rho20 = average_correlation(past), average_correlation(past.iloc[-20:])
        corr_vols = {"相關性 (a) 60日": equicorr_vol(iv, x["pred_vol"], rho60),
                     "相關性 (b) max(20,60日)": equicorr_vol(iv, x["pred_vol"], np.nanmax([rho20, rho60]))}
        window = daily.iloc[pos[s] : pos[end]][x.index].fillna(0)
        r_ew, r_iv = window @ ew, window @ iv
        series["等權重"].append(r_ew)
        series["波動加權"].append(r_iv)
        series["波動加權＋目標15%"].append(r_iv * exposure)
        series["波動加權＋目標15%（校準）"].append(r_iv * exposure_cal)
        for name, sv in corr_vols.items():
            series[name].append(r_iv * (min(1.0, TARGET / sv) if np.isfinite(sv) and sv > 0 else exposure))
            if len(window) >= 15 and np.isfinite(sv):
                calib_corr[name].append({"pred": sv, "real": r_iv.std() * np.sqrt(252)})
        if len(window) >= 15:
            calib.append({"date": s, "pred": sigma_p, "real": r_iv.std() * np.sqrt(252)})

    def stats(r: pd.Series) -> dict:
        w = (1 + r).cumprod()
        return {"年化報酬": w.iloc[-1] ** (252 / len(r)) - 1, "年化波動": r.std() * np.sqrt(252),
                "夏普值": r.mean() / r.std() * np.sqrt(252), "最大回落": float((w / w.cummax() - 1).min())}

    rs = {k: pd.concat(v) for k, v in series.items()}
    table = pd.DataFrame({k: stats(v) for k, v in rs.items()}).T
    print("\n== 2. 權重規則（100 檔選股範圍，每月調整；未扣成本，三者換股量相近）")
    print(table.to_string(formatters={"年化報酬": "{:+.2%}".format, "年化波動": "{:.2%}".format, "夏普值": "{:.2f}".format, "最大回落": "{:+.2%}".format}))
    ok2 = table.loc["波動加權", "年化波動"] < table.loc["等權重", "年化波動"] and table.loc["波動加權", "最大回落"] > table.loc["等權重", "最大回落"]
    print(f"  門檻（波動與回落都比等權重小）：{'通過' if ok2 else '未通過'}")

    c = pd.DataFrame(calib).set_index("date")
    ratio = c["real"] / c["pred"]
    print("\n== 3. 組合波動預測與目標 15%")
    print(f"  每月：實際 / 預測 波動比的中位數 {ratio.median():.2f}（25–75%：{ratio.quantile(0.25):.2f}–{ratio.quantile(0.75):.2f}），"
          f"預測與實際的相關 {c['pred'].corr(c['real']):+.2f}")
    for name, rows in calib_corr.items():
        cc = pd.DataFrame(rows)
        rr = cc["real"] / cc["pred"]
        print(f"  {name}：實際 / 預測 中位數 {rr.median():.2f}（25–75%：{rr.quantile(0.25):.2f}–{rr.quantile(0.75):.2f}），相關 {cc['pred'].corr(cc['real']):+.2f}")
    for name in ("波動加權＋目標15%", "波動加權＋目標15%（校準）", "相關性 (a) 60日", "相關性 (b) max(20,60日)"):
        target = rs[name]
        by_year = target.groupby(target.index.year).std() * np.sqrt(252)
        inside = ((by_year >= TARGET * 0.75) & (by_year <= TARGET * 1.25))
        print(f"  {name} 各年實際波動：" + "  ".join(f"{y}:{v:.1%}" for y, v in by_year.items()))
        print(f"    落在 {TARGET * 0.75:.2%}–{TARGET * 1.25:.2%} 的年份：{inside.sum()}/{len(inside)} → {'通過' if inside.mean() >= 0.7 else '未通過'}")


def corr_target_years(p: pd.DataFrame, market_vol: pd.Series) -> tuple[pd.Series, pd.Series]:
    """相關性版本 (b)（max(20, 60 日) 平均相關，目標 15%）的日報酬與各年實際波動。"""
    starts = month_starts(p)
    dates = sorted(p["date"].unique())
    pos = {d: i for i, d in enumerate(dates)}
    daily = p.pivot_table(index="date", columns="stock_id", values="fwd_ret_1")
    out = []
    for k, s in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else dates[-1]
        x = p[p["date"] == s].dropna(subset=["pred_vol"]).set_index("stock_id")
        if len(x) < 20 or s not in market_vol.index:
            continue
        iv = inverse_vol_weights(x["pred_vol"], len(x))
        past = daily.iloc[max(0, pos[s] - 60) : pos[s]][x.index]
        rho = np.nanmax([average_correlation(past.iloc[-20:]), average_correlation(past)])
        sv = equicorr_vol(iv, x["pred_vol"], rho)
        exposure = min(1.0, TARGET / sv) if np.isfinite(sv) and sv > 0 else 1.0
        out.append((daily.iloc[pos[s] : pos[end]][x.index].fillna(0) @ iv) * exposure)
    r = pd.concat(out)
    return r, r.groupby(r.index.year).std() * np.sqrt(252)


def main() -> None:
    pd.set_option("display.width", 200)
    p, market_vol = load()
    breadth(p)
    sizing(p, market_vol)


if __name__ == "__main__":
    main()

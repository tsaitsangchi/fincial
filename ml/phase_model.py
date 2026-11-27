"""階段模型：第一性原理 + 八二法則 + 康波週期（以狀態定義階段，不限週期長度）。

階段（康波四階段的類比）：趨勢 = 價格相對 s 日均線，波動 = 20 日（或 60 日）波動相對
過去 250 日中位數。
  繁榮：趨勢上、波動低    復甦：趨勢上、波動高
  衰退：趨勢下、波動低    蕭條：趨勢下、波動高
模型不預設哪個階段會漲：用訓練期估計各階段之後 20 日的平均報酬與上漲機率，
並往整體平均收斂（相當於 50 天的假樣本）。八二法則：只在少數「明顯偏離」的階段行動。

事先設定（執行前固定）
- 大盤候選：M20（20 日尺度）、M60（60 日尺度）、M20×60（多尺度 8 階段）。
  平常持有大盤；當前階段在訓練期的 20 日平均超額報酬 < −1% 時改持現金。
  成本：部位每變動 1 單位 0.2%。逐年 walk-forward 2010–2022，訓練與測試間隔 25 日。
  門檻：夏普值 ≥ 一直持有 + 0.1、年化報酬 ≥ 一直持有 − 1%、最大回落較小（三者皆須）；
        上漲機率的 BSS（與訓練期上漲頻率比較）在 ≥ 8/13 年為正。
- 個股候選 S：個股階段（自身 60 日趨勢 × 20 日波動相對自身 250 日中位數）× 大盤 M60 階段 = 16 格。
  每格以「平均」20 日超額報酬估計（上一輪的教訓：不用排名或中位數）；每月第一個交易日
  做多預期最好的 20% 股票（等權重），與 100 檔等權重比較；成本同個股前幾輪。
  驗證期 2015–2022，門檻：年化淨超額 ≥ +3%、正年數 ≥ 6/8、夏普值 ≥ 0.5。
- 2023 年以後已用於其他檢驗，不作為保留期；通過者以 ≥ 3 個月紙上交易確認。

用法：ml/.venv/bin/python ml/phase_model.py
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

import market_model as mm
import stock_model as s1
import stock_slow as ss
import stock_weighted as s3

HORIZON = 20
SHRINK = 50  # 假樣本天數
CASH_THRESHOLD = -0.01
COST_PER_UNIT = 0.002
MARKET_YEARS = range(2010, 2023)
STOCK_YEARS = range(2015, 2023)
GAP = 25
PHASES = {(True, False): "繁榮", (True, True): "復甦", (False, False): "衰退", (False, True): "蕭條"}


# ---------------------------------------------------------------- 大盤

def market_frame() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{mm.DB}?mode=ro", uri=True)
    tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price' ORDER BY date",
                      con, index_col="date", parse_dates=["date"])["value"]
    con.close()
    df = pd.DataFrame({"tri": tri})
    r = np.log(df["tri"]).diff()
    for w in (20, 60):
        df[f"up_{w}"] = df["tri"] > df["tri"].rolling(w).mean()
        vol = r.rolling(w).std() * np.sqrt(252)
        df[f"hi_{w}"] = vol > vol.rolling(250).median()
    df["fwd"] = mm.load(mm.DB, HORIZON)[0]["fwd_ret"].reindex(df.index)
    df["ret_next"] = mm.load(mm.DB, 1)[0]["fwd_ret"].reindex(df.index)
    df = df.dropna(subset=["ret_next"])
    df["M20"] = [PHASES[(u, h)] for u, h in zip(df["up_20"], df["hi_20"])]
    df["M60"] = [PHASES[(u, h)] for u, h in zip(df["up_60"], df["hi_60"])]
    df["M20×60"] = [f"{'長上' if u60 else '長下'}／{PHASES[(u20, h)]}" for u60, u20, h in zip(df["up_60"], df["up_20"], df["hi_20"])]
    return df.loc["2003-06-01":]  # 250 日中位數需要一年暖身


def phase_stats(train: pd.DataFrame, col: str) -> pd.DataFrame:
    """各階段的收斂後平均超額報酬與上漲機率（只用訓練期）。"""
    t = train.dropna(subset=["fwd"])
    base_mean, base_up = t["fwd"].mean(), (t["fwd"] > 0).mean()
    g = t.groupby(col)["fwd"]
    n = g.size()
    mean = (g.sum() + SHRINK * base_mean) / (n + SHRINK)
    up = ((t["fwd"] > 0).groupby(t[col]).sum() + SHRINK * base_up) / (n + SHRINK)
    return pd.DataFrame({"n": n, "excess": mean - base_mean, "p_up": up, "base_up": base_up})


def market_walk_forward(df: pd.DataFrame, col: str) -> pd.DataFrame:
    out = []
    for y in MARKET_YEARS:
        test = df[df.index.year == y]
        start = df.index.get_loc(test.index[0])
        stats = phase_stats(df.iloc[: max(0, start - GAP)], col)
        s = test[[col, "fwd", "ret_next"]].copy()
        s["excess_hat"] = s[col].map(stats["excess"]).fillna(0.0)
        s["p_up"] = s[col].map(stats["p_up"]).fillna(stats["base_up"].iloc[0])
        s["base_up"] = stats["base_up"].iloc[0]
        out.append(s)
    return pd.concat(out)


def stats_of(r: pd.Series) -> dict:
    w = (1 + r).cumprod()
    return {"年化報酬": w.iloc[-1] ** (252 / len(r)) - 1, "年化波動": r.std() * np.sqrt(252),
            "夏普值": r.mean() / r.std() * np.sqrt(252), "最大回落": float((w / w.cummax() - 1).min())}


def market_candidate(df: pd.DataFrame, col: str) -> tuple[dict, pd.DataFrame]:
    r = market_walk_forward(df, col)
    exposure = (r["excess_hat"] >= CASH_THRESHOLD).astype(float)
    cost = exposure.diff().abs().fillna(1.0) * COST_PER_UNIT
    strat = exposure * r["ret_next"] - cost
    s, h = stats_of(strat), stats_of(r["ret_next"])
    lab = r.dropna(subset=["fwd"])
    y = (lab["fwd"] > 0).astype(float)
    yearly_bss = pd.Series({yr: 1 - ((g["p_up"] - y[g.index]) ** 2).mean() / ((g["base_up"] - y[g.index]) ** 2).mean()
                            for yr, g in lab.groupby(lab.index.year)})
    res = {
        "年化報酬": s["年化報酬"], "持有年化": h["年化報酬"], "夏普值": s["夏普值"], "持有夏普": h["夏普值"],
        "最大回落": s["最大回落"], "持有回落": h["最大回落"], "現金比例": 1 - exposure.mean(),
        "BSS正年數": f"{int((yearly_bss > 0).sum())}/{len(yearly_bss)}",
    }
    res["通過"] = bool(s["夏普值"] >= h["夏普值"] + 0.1 and s["年化報酬"] >= h["年化報酬"] - 0.01
                     and s["最大回落"] > h["最大回落"] and (yearly_bss > 0).sum() >= 8)
    return res, phase_stats(df[df.index.year < 2023], col)


# ---------------------------------------------------------------- 個股

def stock_frame(market: pd.DataFrame) -> pd.DataFrame:
    raw, feats = s1.load_panel()
    d = raw[["date", "stock_id", "shortable", *s1.META_COLS, "gap_ma60", "vol_20", "fwd_ret_1", "excess_20"]].copy()
    d = d.sort_values(["stock_id", "date"])
    med = d.groupby("stock_id")["vol_20"].transform(lambda v: v.rolling(250, min_periods=120).median())
    d["phase"] = [f"{PHASES[(u, h)]}" if pd.notna(m) else None for u, h, m in zip(d["gap_ma60"] > 0, d["vol_20"] > med, med)]
    d["mkt"] = d["date"].map(market["M60"])
    d["cell"] = d["mkt"].astype(str) + "×" + d["phase"].astype(str)
    d.loc[d["phase"].isna() | d["mkt"].isna(), "cell"] = None
    d["day"] = d["date"].rank(method="dense").astype(int)
    return d.sort_values(["date", "stock_id"]).reset_index(drop=True)


def stock_candidate(d: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    out = []
    for y in STOCK_YEARS:
        test = d[d["date"].dt.year == y]
        train = d[(d["day"] < test["day"].min() - GAP) & d["cell"].notna()].dropna(subset=["excess_20"])
        g = train.groupby("cell")["excess_20"]
        cell_mean = (g.sum() + SHRINK * train["excess_20"].mean()) / (g.size() + SHRINK)
        s = test.copy()
        s["score"] = s["cell"].map(cell_mean).fillna(0.0)
        # 每月重新排名時，同分（同一格）以隨機但可重現的方式打散
        s["score"] += np.random.default_rng(y).normal(0, 1e-9, len(s))
        out.append(s)
    r = pd.concat(out)
    # 只做多前 20%：把目標權重設為「分數前 20% 等權重」
    r["score"] = r.groupby("date")["score"].transform(lambda x: (x.rank(pct=True) > 0.8).astype(float) - 0.5)
    p = ss.simulate_monthly(r, long_only=True)
    res, per_year = s3.summarize(p, s3.Config(1.0, True))
    res["通過"] = bool(res["淨報酬/年"] >= 0.03 and (per_year > 0).sum() >= 6 and res["夏普值"] >= 0.5)
    train_all = d[(d["date"].dt.year < 2023) & d["cell"].notna()].dropna(subset=["excess_20"])
    cells = train_all.groupby("cell")["excess_20"].agg(樣本="size", 平均超額="mean", 中位數="median")
    return res, per_year, cells.sort_values("平均超額")


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")
    market = market_frame()

    print("== 大盤階段模型（驗證期 2010–2022，已扣成本）")
    rows, tables = {}, {}
    for col in ("M20", "M60", "M20×60"):
        rows[col], tables[col] = market_candidate(market, col)
    print(pd.DataFrame(rows).T.to_string())
    for col, t in tables.items():
        print(f"\n  {col} 各階段（2003–2022 全期，僅供觀察）：")
        print(t.rename(columns={"n": "天數", "excess": "20日超額", "p_up": "上漲機率"})[["天數", "20日超額", "上漲機率"]].to_string())

    print("\n== 個股階段模型 S（驗證期 2015–2022，只做多前 20%，相對等權重，已扣成本）")
    res, per_year, cells = stock_candidate(stock_frame(market))
    print(pd.Series(res).to_string())
    print("  各年淨超額：" + "  ".join(f"{y}:{v:+.2%}" for y, v in per_year.items()))
    print("\n  16 格（2012–2022 全期，僅供觀察）：")
    print(cells.to_string())


if __name__ == "__main__":
    main()

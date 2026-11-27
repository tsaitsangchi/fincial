"""週期檢驗：固定週期、技術指標訊號、多時間尺度組合（只做診斷，不挑選模型）。

期間：大盤 2003–2022、個股 2012-07–2022（保留 2023 年以後不看）。

1. 固定週期：日報酬的自我相關（1–60 天）與變異數比率 VR(q)。
   若有 q 天的週期，VR(q) 會明顯偏離 1（< 1 代表均值回歸、> 1 代表趨勢延續）。
2. 大盤事件研究：RSI、KD、布林 %B、威廉 %R、MACD 訊號出現後 5/20/40 日的報酬，
   與同期平均比較；事件之間至少間隔 h 天（不重疊），t 值以不重疊樣本計算。
3. 個股橫斷面：每個指標與未來 10/20/40 日超額報酬的 Rank IC，以及十分位的
   「平均」超額報酬（上一輪的教訓：只看排名會被偏態誤導）。
4. 多時間尺度：長週期強勢（RSI40 高）＋短週期超賣（RSI6 低）＝「多頭回檔」。

用法：ml/.venv/bin/python ml/cycle_diagnostics.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import market_model as mm
import stock_model as s1

MARKET_END = "2022-12-31"
STOCK_START, STOCK_END = "2012-07-01", "2022-12-31"
HORIZONS = (5, 20, 40)


# ---------------------------------------------------------------- 1. 固定週期

def acf(x: np.ndarray, lags) -> np.ndarray:
    x = x[~np.isnan(x)]
    x = x - x.mean()
    denom = (x * x).sum()
    return np.array([(x[k:] * x[:-k]).sum() / denom for k in lags])


def variance_ratio(r: np.ndarray, q: int) -> tuple[float, float]:
    """Lo–MacKinlay 變異數比率與同質變異假設下的 z 值。"""
    r = r[~np.isnan(r)]
    t = len(r)
    mu = r.mean()
    var1 = ((r - mu) ** 2).sum() / (t - 1)
    rq = np.convolve(r, np.ones(q), "valid")
    varq = ((rq - q * mu) ** 2).sum() / (len(rq) * q)
    vr = varq / var1
    z = (vr - 1) / np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * t))
    return vr, z


def fixed_cycles(market: pd.DataFrame, stocks: pd.DataFrame) -> None:
    print("== 1. 固定週期檢驗")
    r = market["ret1"].to_numpy()
    lags = range(1, 61)
    a = acf(r, lags)
    band = 2 / np.sqrt(np.isfinite(r).sum())
    sig = [(k, v) for k, v in zip(lags, a) if abs(v) > band]
    print(f"  大盤日報酬自我相關：顯著（|ρ| > {band:.3f}）的落後天數 {len(sig)}/60："
          + "、".join(f"{k}日({v:+.3f})" for k, v in sig[:10]))
    print("  大盤變異數比率：" + "  ".join(f"VR({q})={variance_ratio(r, q)[0]:.2f}(z={variance_ratio(r, q)[1]:+.1f})" for q in (2, 5, 10, 20, 40, 60)))

    # 個股：每檔連續交易日的日報酬，取各檔 VR 的中位數
    vrs = {q: [] for q in (2, 5, 10, 20, 40)}
    for _, g in stocks.groupby("stock_id"):
        x = g.sort_values("day")
        x = x[x["day"].diff().fillna(1) == 1]["fwd_ret_1"].to_numpy()
        if np.isfinite(x).sum() < 500:
            continue
        for q in vrs:
            vrs[q].append(variance_ratio(x, q)[0])
    print(f"  個股變異數比率（{len(vrs[2])} 檔的中位數與 25–75%）："
          + "  ".join(f"VR({q})={np.median(v):.2f}[{np.percentile(v, 25):.2f}–{np.percentile(v, 75):.2f}]" for q, v in vrs.items()))


# ---------------------------------------------------------------- 2. 大盤事件研究

def cross_up(a: pd.Series) -> pd.Series:
    return (a > 0) & (a.shift(1) <= 0)


def market_events(m: pd.DataFrame) -> dict[str, pd.Series]:
    return {
        "RSI6 < 20（超賣）": m["ta_rsi_6"] < 20,
        "RSI6 > 80（超買）": m["ta_rsi_6"] > 80,
        "RSI12 < 30": m["ta_rsi_12"] < 30,
        "RSI12 > 70": m["ta_rsi_12"] > 70,
        "KD 低檔黃金交叉（K<25）": cross_up(m["ta_kd_diff_9"]) & (m["ta_k_9"] < 25),
        "KD 高檔死亡交叉（K>75）": cross_up(-m["ta_kd_diff_9"]) & (m["ta_k_9"] > 75),
        "布林 %B < 0（跌破下軌）": m["ta_boll_b_20"] < 0,
        "布林 %B > 1（突破上軌）": m["ta_boll_b_20"] > 1,
        "威廉 %R < −80": m["ta_willr_14"] < -80,
        "威廉 %R > −20": m["ta_willr_14"] > -20,
        "MACD 柱翻正": cross_up(m["ta_macd_hist"]),
        "MACD 柱翻負": cross_up(-m["ta_macd_hist"]),
        "多頭回檔（RSI40>55 且 RSI6<30）": (m["ta_rsi_40"] > 55) & (m["ta_rsi_6"] < 30),
        "空頭反彈（RSI40<45 且 RSI6>70）": (m["ta_rsi_40"] < 45) & (m["ta_rsi_6"] > 70),
        "KD40 多頭＋KD9 低檔（K40>60 且 K9<25）": (m["ta_k_40"] > 60) & (m["ta_k_9"] < 25),
    }


def non_overlapping(mask: pd.Series, h: int) -> list[int]:
    idx, last = [], -10**9
    for i, flag in enumerate(mask.to_numpy()):
        if flag and i - last >= h:
            idx.append(i)
            last = i
    return idx


def market_event_study(m: pd.DataFrame) -> None:
    print("\n== 2. 大盤事件研究（2003–2022，含息報酬指數；事件間隔 ≥ h 天；|t| > 2 才算顯著）")
    rows = []
    for name, mask in market_events(m).items():
        row = {"訊號": name}
        for h in HORIZONS:
            fwd = m[f"fwd_{h}"]
            base_mean, base_sd = fwd.mean(), fwd.std()
            ev = [i for i in non_overlapping(mask.fillna(False), h) if pd.notna(fwd.iloc[i])]
            vals = fwd.iloc[ev]
            row[f"{h}日次數"] = len(vals)
            row[f"{h}日超額"] = vals.mean() - base_mean if len(vals) else np.nan
            row[f"{h}日t"] = (vals.mean() - base_mean) / (base_sd / np.sqrt(len(vals))) if len(vals) > 1 else np.nan
        rows.append(row)
    t = pd.DataFrame(rows).set_index("訊號")
    fmt = {c: ("{:.0f}".format if "次數" in c else "{:+.2f}".format if c.endswith("t") else "{:+.2%}".format) for c in t.columns}
    print(t.to_string(formatters=fmt))
    print("  基準（全部日子的平均）：" + "、".join(f"{h} 日 {m[f'fwd_{h}'].mean():+.2%}" for h in HORIZONS))


# ---------------------------------------------------------------- 3. 個股橫斷面

def stock_cross_section(stocks: pd.DataFrame, ta: list[str]) -> None:
    print("\n== 3. 個股橫斷面（2012-07–2022，每 5 個交易日取樣）")
    x = stocks[stocks["day"] % 5 == 0].copy()
    rows = []
    for f in ta:
        row = {"指標": f}
        for h in (10, 20, 40):
            tmp = x[["date", f, f"excess_{h}"]].rename(columns={f"excess_{h}": "excess_10"})
            row[f"IC{h}"] = s1.daily_ic(tmp, f, "excess_10").mean()
        # 20 日：十分位的平均超額（指標最高 − 最低）與兩邊的尾巴
        d = x.dropna(subset=[f, "excess_20"]).copy()
        d["dec"] = d.groupby("date")[f].rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
        means = d.groupby("dec")["excess_20"].mean()
        row["高−低平均超額20日"] = means.get(10, np.nan) - means.get(1, np.nan)
        rows.append(row)
    t = pd.DataFrame(rows).set_index("指標")
    print(t.to_string(float_format=lambda v: f"{v:+.4f}"))


def stock_multiscale(stocks: pd.DataFrame) -> None:
    print("\n== 4. 個股多時間尺度（20 日平均超額報酬；每 20 個交易日取樣，不重疊）")
    x = stocks[stocks["day"] % 20 == 0].dropna(subset=["ta_rsi_40", "ta_rsi_6", "excess_20"]).copy()
    long_pct = x.groupby("date")["ta_rsi_40"].rank(pct=True)
    short_pct = x.groupby("date")["ta_rsi_6"].rank(pct=True)
    groups = {
        "長強＋短弱（多頭回檔）": (long_pct > 0.7) & (short_pct < 0.3),
        "長強＋短強（追高）": (long_pct > 0.7) & (short_pct > 0.7),
        "長弱＋短弱（持續弱勢）": (long_pct < 0.3) & (short_pct < 0.3),
        "長弱＋短強（空頭反彈）": (long_pct < 0.3) & (short_pct > 0.7),
    }
    rows = []
    for name, g in groups.items():
        v = x.loc[g, "excess_20"]
        rows.append({"組合": name, "樣本數": len(v), "平均超額": v.mean(), "中位數超額": v.median(),
                     "t值": v.mean() / (v.std() / np.sqrt(len(v))), "跑贏比例": (v > 0).mean()})
    print(pd.DataFrame(rows).set_index("組合").to_string(float_format=lambda v: f"{v:+.4f}"))


def main() -> None:
    pd.set_option("display.width", 240)
    m1, feats, _ = mm.load(mm.DB, 1)
    market = m1[feats].copy()
    market["ret1"] = m1["fwd_ret"]
    for h in HORIZONS:
        mh, _, _ = mm.load(mm.DB, h)
        market[f"fwd_{h}"] = mh["fwd_ret"]
    market = market.loc[:MARKET_END]

    raw, _ = s1.load_panel()
    stocks = raw[(raw["date"] >= STOCK_START) & (raw["date"] <= STOCK_END)].copy()
    stocks["day"] = stocks["date"].rank(method="dense").astype(int)
    ta = [c for c in stocks.columns if c.startswith("ta_")]

    fixed_cycles(market, stocks)
    market_event_study(market)
    stock_cross_section(stocks, ta)
    stock_multiscale(stocks)


if __name__ == "__main__":
    main()

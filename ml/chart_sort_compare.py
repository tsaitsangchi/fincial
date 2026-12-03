"""15、30 天上漲／下跌幅度的排序：綠／紅虛線（A）和換算的中間漲跌幅（B）哪個較佳
（事先設定 docs/preregistration/chart_sort_compare.md）。

2021 年起每 5 個交易日一天；選股範圍內、有風險模型預測的股票。每天每種排序取前 10 名，
看之後第 t 個交易日的實際漲跌幅減當天全部樣本股票的平均（超額），A 減 B 以月份 bootstrap。
A 用和頁面相同的挑法（shape_analog.own_segments，只用當天以前、之後 30 個交易日已知的段落）；
B 的上漲機會逐年往前（圖庫只用那年 1 月 1 日 45 天以前的例子；曲線照上線做法，只用那之前的樣本外原始比例），
波動用風險模型逐步往前的預測。結果寫入 data/chart_sort_compare.json。

用法：ml/.venv/bin/python ml/chart_sort_compare.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog as sa  # noqa: E402
import shape_analog_check as sac  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/chart_sort_compare.json")
TEST_FROM = pd.Timestamp("2021-01-01")
GAP_DAYS = 45  # 圖庫與曲線只用那年 1 月 1 日 45 天以前的例子（30 個交易日的結果都已知）
TOP, MIN_N, EVERY = 10, 30, 5
DAYS = (15, 30)
HZ = {15: 20, 30: 30}  # 中間漲跌幅用哪個天數的上漲機會：15 天用一個月（20 個交易日），30 天用 30 天（和頁面原本相同）


def weights() -> np.ndarray:
    w = np.ones(len(sa.FEATS))
    w[sa.FEATS.index("gap")] = sac.GAP_W
    return w


def fit_curve(raw: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """上線的做法（ml/chart_up_down_check.py）：依原始比例分 20 組取平均，再保序。"""
    p = pd.DataFrame({"raw": raw, "lab": lab})
    bins = pd.qcut(p["raw"], 20, labels=False, duplicates="drop")
    g = p.groupby(bins).agg(raw=("raw", "mean"), up=("lab", "mean"), n=("lab", "size"))
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(g["raw"], g["up"], sample_weight=g["n"])
    return iso.X_thresholds_, iso.y_thresholds_


def libraries(df: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    """逐年的圖庫，以及每個例子的樣本外原始比例（最像的 200 個裡，第 20、30 個交易日上漲的比例）。"""
    w = weights()
    libs, raws = {}, []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=GAP_DAYS)) & df["up20"].notna() & df["up30"].notna()]
        if len(lib) < sac.K * 5:
            continue
        nn = NearestNeighbors(n_neighbors=sac.K).fit(lib[sa.FEATS].to_numpy(float) * w)
        libs[year] = (nn, lib["up20"].to_numpy(float), lib["up30"].to_numpy(float))
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(q):
            _, ind = nn.kneighbors(q[sa.FEATS].to_numpy(float) * w)
            raws.append(pd.DataFrame({"raw20": libs[year][1][ind].mean(axis=1), "raw30": libs[year][2][ind].mean(axis=1)}, index=q.index))
        print(f"{year}：圖庫 {len(lib):,}", flush=True)
    return libs, df.join(pd.concat(raws), how="inner")


def curves(p: pd.DataFrame) -> dict:
    """每個檢驗年份的曲線：只用那年 1 月 1 日 45 天以前的樣本外原始比例。"""
    out = {}
    for year in range(TEST_FROM.year, max(sac.YEARS) + 1):
        q = p[p["date"] < pd.Timestamp(f"{year}-01-01") - pd.Timedelta(days=GAP_DAYS)]
        out[year] = {h: fit_curve(q.dropna(subset=[f"up{h}"])[f"raw{h}"].to_numpy(), q.dropna(subset=[f"up{h}"])[f"up{h}"].to_numpy())
                     for h in (20, 30)}
    return out


def risk_vol() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    v = pd.read_sql("SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' "
                    "AND metric = 'pred_vol_20'", con, parse_dates=["date"]).pivot(index="date", columns="id", values="value")
    con.close()
    return v


def test_rows(vol: pd.DataFrame) -> pd.DataFrame:
    """檢驗的每一天、每一檔：今天的形狀、風險模型的波動、之後第 15、30 天的實際漲跌幅，
    以及綠／紅虛線第 15、30 天換算成當天價格的漲跌幅（和頁面相同：當時的走勢 ÷ 當時平常的漲跌幅度 × 現在的）。"""
    raw, _ = s1.load_panel()
    member = set(zip(raw["date"], raw["stock_id"]))
    dates = pd.DatetimeIndex(sorted(raw["date"].unique()))
    grid = dates[dates >= TEST_FROM][::EVERY]
    gset = set(grid)
    sids = sorted({s for d, s in member if d in gset})
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    rows = []
    for i, sid in enumerate(sids):
        b = stc.stock_frame(con, sid)
        if b is None or sid not in vol.columns:
            continue
        d = tp.indicators(b)
        c = b["close"].to_numpy(float)
        sig = d["sig"].to_numpy(float)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state, confirm = tpc.track(c, th)
        v = vol[sid].reindex(b.index).to_numpy()
        pos = {dt: k for k, dt in enumerate(b.index)}
        for g in grid:
            k = pos.get(g)
            if k is None or (g, sid) not in member or k <= sac.LOOK or not np.isfinite(v[k]) or not (np.isfinite(sig[k]) and sig[k] > 0):
                continue
            shape = sa.shape_of(c[:k + 1], sig[k], state[k], confirm[k])
            if shape is None:
                continue
            m_now = sig[k] * np.sqrt(20)
            row = {"date": g, "sid": sid, "v": float(v[k]), **dict(zip(sa.FEATS, shape))}
            segs = sa.own_segments(c[:k + 1], sig[:k + 1], th[:k + 1], b.index[:k + 1], shape)
            for t in DAYS:
                row[f"ret{t}"] = c[k + t] / c[k] - 1 if k + t < len(c) else np.nan
                for s in segs:  # green／red＝之後漲／之後跌的虛線（寫的時候的顏色；頁面 2026-12-03 起上漲紅、下跌綠）
                    row[f"{'green' if s['up'] else 'red'}{t}"] = float(np.expm1(s["fwd"][t - 1] * m_now))
            rows.append(row)
        if (i + 1) % 25 == 0:
            print(f"  虛線：{i + 1}/{len(sids)} 檔", flush=True)
    con.close()
    return pd.DataFrame(rows)


def add_mid(t: pd.DataFrame, libs: dict, cur: dict) -> pd.DataFrame:
    """B：中間漲跌幅 = exp(Φ⁻¹(p) × v × √(t/252)) − 1，p 用逐年往前的圖庫與曲線。"""
    w = weights()
    t = t.copy()
    for year, idx in t.groupby(t["date"].dt.year).groups.items():
        nn, u20, u30 = libs[year]
        _, ind = nn.kneighbors(t.loc[idx, sa.FEATS].to_numpy(float) * w)
        raw = {20: u20[ind].mean(axis=1), 30: u30[ind].mean(axis=1)}
        v = t.loc[idx, "v"].to_numpy()
        for days in DAYS:
            x, y = cur[year][HZ[days]]
            p = np.interp(raw[HZ[days]], x, y)
            t.loc[idx, f"p{days}"] = p
            t.loc[idx, f"mid{days}"] = np.expm1(norm.ppf(np.clip(p, 0.01, 0.99)) * v * np.sqrt(days / 252))
    return t


def evaluate(t: pd.DataFrame, days: int, up: bool) -> dict:
    a_col, b_col, r_col = f"{'green' if up else 'red'}{days}", f"mid{days}", f"ret{days}"
    q = t.dropna(subset=[r_col, a_col, b_col])
    per = []
    for date, g in q.groupby("date"):
        if len(g) < MIN_N:
            continue
        r = g[r_col].to_numpy()
        ex = r - r.mean()
        sid = g["sid"].to_numpy()
        hit = (r > 0) if up else (r < 0)

        def top(col: str) -> np.ndarray:
            x = g[col].to_numpy()
            return np.lexsort((sid, -x if up else x))[:TOP]  # 上漲排序由高到低、下跌由低到高；一樣的照代號

        ia, ib = top(a_col), top(b_col)
        per.append({"date": date, "n": len(g), "exA": ex[ia].mean(), "exB": ex[ib].mean(), "hitA": hit[ia].mean(), "hitB": hit[ib].mean(),
                    "hit_all": hit.mean(), "icA": spearmanr(g[a_col], r).correlation, "icB": spearmanr(g[b_col], r).correlation})
    d = pd.DataFrame(per).set_index("date")
    sign = 1 if up else -1  # 下跌排序：超額越低越好
    p_a = tpc.month_boot(sign * (d["exA"] - d["exB"]))
    verdict = "A 虛線較佳" if p_a >= 0.8 else "B 中間漲跌幅較佳" if p_a <= 0.2 else "分不出來"
    yearly = {str(y): {"天數": int(len(x)), "A 超額": float(x["exA"].mean()), "B 超額": float(x["exB"].mean())}
              for y, x in d.groupby(d.index.year)}
    return {"天數": int(len(d)), "平均每天檔數": float(d["n"].mean()),
            "A 前 10 名平均超額": float(d["exA"].mean()), "B 前 10 名平均超額": float(d["exB"].mean()),
            "P(A 較佳)": p_a, "判定": verdict,
            "描述：P(A 比隨便挑好)": tpc.month_boot(sign * d["exA"]), "描述：P(B 比隨便挑好)": tpc.month_boot(sign * d["exB"]),
            "描述：命中率 A": float(d["hitA"].mean()), "描述：命中率 B": float(d["hitB"].mean()), "描述：命中率 全部股票": float(d["hit_all"].mean()),
            "描述：等級相關 A": float(d["icA"].mean()), "描述：等級相關 B": float(d["icB"].mean()),
            "描述：各年": yearly}


def main() -> None:
    df = sac.build()
    df["up30"] = np.where(df["f30"].notna(), (df["f30"] > 0).astype(float), np.nan)
    libs, p = libraries(df)
    cur = curves(p)
    t = add_mid(test_rows(risk_vol()), libs, cur)
    res = {f"{days} 天{'上漲' if up else '下跌'}": evaluate(t, days, up) for days in DAYS for up in (True, False)}
    rep = {"run_on": str(pd.Timestamp.today().date()), "樣本筆數": int(len(t)), "前幾名": TOP, "結果": res}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"樣本 {len(t):,} 筆（2021 起每 5 個交易日；檔數 × 天數）")
    for k, r in res.items():
        print(f"- {k}：{r['天數']} 天、平均 {r['平均每天檔數']:.0f} 檔｜前 10 名超額 A 虛線 {r['A 前 10 名平均超額']:+.2%}、"
              f"B 中間漲跌幅 {r['B 前 10 名平均超額']:+.2%}｜P(A 較佳) {r['P(A 較佳)']:.0%} → {r['判定']}")
        print(f"    比隨便挑好：A {r['描述：P(A 比隨便挑好)']:.0%}、B {r['描述：P(B 比隨便挑好)']:.0%}｜命中率 A {r['描述：命中率 A']:.0%}、"
              f"B {r['描述：命中率 B']:.0%}、全部 {r['描述：命中率 全部股票']:.0%}｜等級相關 A {r['描述：等級相關 A']:+.3f}、B {r['描述：等級相關 B']:+.3f}")
        print("    各年 A／B：" + "、".join(f"{y} {v['A 超額']:+.1%}／{v['B 超額']:+.1%}" for y, v in r["描述：各年"].items()))


if __name__ == "__main__":
    main()

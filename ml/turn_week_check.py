"""一週內確認轉向的機率：檢驗（事先設定 docs/preregistration/turn_week.md）。

轉向規則同個股燈號（門檻 max(10%, 2 × 20 日合理波動)），只把時間從 20 個交易日改成 5 個交易日。三個候選：
- W 隨機漫步：5 個交易日內碰到確認價位的機率，σ = 風險模型的 20 日漲跌幅度預測（樣本外）× √(5/252)
- S 形狀比對：和一個月版本相同的形狀與比對（ml/shape_analog_check.py），看最像的 200 個例子 5 個交易日內確認轉向的比例
- B：W 和 S 的平均
條件同 turn_probability.md（5 組校準 ±5 點、P(比 2012–2015 平常比例準) ≥ 80%），另加「預測 ≥ 50%」那組（至少 100 個例子、±5 點）。
採用順序 B → W → S。結果寫入 data/turn_week_check.json。

用法：ml/.venv/bin/python ml/turn_week_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/turn_week_check.json")
H5 = 5
LIST_P, LIST_MIN, TOL = 0.5, 100, 0.05
ORDER = ("B", "W", "S")
NAMES = {"B": "B 隨機漫步與形狀比對的平均", "W": "W 隨機漫步", "S": "S 形狀比對"}


def walk(g: np.ndarray, vol: np.ndarray, h: int) -> np.ndarray:
    """隨機漫步在 h 個交易日內碰到距離 g（對數）的機率；vol 是年化的漲跌幅度。"""
    return np.clip(2 * (1 - norm.cdf(np.abs(g) / (vol * np.sqrt(h / 252)))), 0, 1)


def turned(state: np.ndarray, h: int) -> np.ndarray:
    """之後 h 個交易日內趨勢有沒有改變（不足 h 天的為 NaN）。"""
    n = len(state)
    out = np.full(n, np.nan)
    for k in range(n - h):
        out[k] = float((state[k + 1:k + 1 + h] != state[k]).any())
    return out


def build() -> pd.DataFrame:
    """同 ml/shape_analog_check.build 的取樣與形狀（每檔每 5 個交易日一天、當天在選股範圍裡），
    另外算 5 個交易日的結果與隨機漫步機率；20 個交易日的也保留，用來和一個月版本的結果對照。"""
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    vol = pd.read_sql("SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' "
                      "AND metric = 'pred_vol_20'", con, parse_dates=["date"]).pivot(index="date", columns="id", values="value")
    raw, _ = s1.load_panel()
    member = set(zip(raw["date"], raw["stock_id"]))
    rows = []
    for sid in sorted(raw["stock_id"].unique()):
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        c = b["close"].to_numpy(float)
        sig = d["sig"].to_numpy(float)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state, confirm = tpc.track(c, th)
        y5, y20 = turned(state, H5), turned(state, tpc.H)
        v = vol[sid].reindex(b.index).to_numpy() if sid in vol.columns else np.full(len(c), np.nan)
        g = np.log(confirm / c)
        w5, w20 = walk(g, v, H5), walk(g, v, tpc.H)
        lc = np.log(c)
        for k in np.arange(sac.LOOK, len(c), sac.EVERY):
            dt = b.index[k]
            if (dt, sid) not in member or not np.isfinite(sig[k]) or sig[k] <= 0:
                continue
            m = sig[k] * np.sqrt(20)
            path = (lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m
            rows.append({"date": dt, "sid": sid, **{f"x{i}": path[i] for i in range(len(path))}, "trend": 3.0 * state[k],
                         "gap": g[k] / m, "y5": y5[k], "y20": y20[k], "w5": w5[k], "w20": w20[k]})
    con.close()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def list_group(p: np.ndarray, y: np.ndarray) -> list:
    """清單門檻那組：預測 ≥ 50% 的例子 [平均預測, 實際比例, 例子數]。"""
    m = p >= LIST_P
    n = int(m.sum())
    return [float(p[m].mean()) if n else None, float(y[m].mean()) if n else None, n]


def groups_ok(cal: list, lst: list) -> bool:
    return all(abs(a - b) <= TOL for a, b, _ in cal) and lst[2] >= LIST_MIN and abs(lst[0] - lst[1]) <= TOL


def judge(df: pd.DataFrame) -> dict:
    """同 turn_probability_check.judge，校準多看「預測 ≥ 50%」那組。df：index 為日期，欄位 p、y。"""
    base = float(df.loc[tpc.BASE_FROM:tpc.BASE_TO, "y"].mean())
    ev = df.loc[tpc.EVAL_FROM:].dropna(subset=["p", "y"])
    p, y = ev["p"].to_numpy(), ev["y"].to_numpy()
    cal, lst = tpc.calib(p, y), list_group(p, y)
    pb = tpc.month_boot(pd.Series((base - y) ** 2 - (p - y) ** 2, index=ev.index))
    r = {"樣本數": int(len(ev)), "平常比例（2012–2015）": base, "實際比例": float(y.mean()), "平均預測": float(p.mean()),
         "校準": cal, "預測 ≥ 50%": lst, "校準通過": groups_ok(cal, lst), "Brier 模型": float(np.mean((p - y) ** 2)),
         "Brier 平常": float(np.mean((base - y) ** 2)), "P(比平常準)": pb, "curve": None}
    if r["校準通過"] and pb >= 0.8:
        r["判定"] = "有歷史驗證"
        return r
    tr = ev.loc[:tpc.CAL_TO]
    te = ev.loc[pd.Timestamp(tpc.CAL_TO) + pd.Timedelta(days=1):]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(tr["p"].to_numpy(), tr["y"].to_numpy())
    pc, yt = iso.predict(te["p"].to_numpy()), te["y"].to_numpy()
    cal2, lst2 = tpc.calib(pc, yt), list_group(pc, yt)
    pb2 = tpc.month_boot(pd.Series((base - yt) ** 2 - (pc - yt) ** 2, index=te.index))
    r.update({"校準後（2021 起）": cal2, "校準後 預測 ≥ 50%": lst2, "校準後通過": groups_ok(cal2, lst2), "校準後 P(比平常準)": pb2})
    if r["校準後通過"] and pb2 >= 0.8:
        full = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(p, y)  # 上線用：全部樣本外資料擬合
        r["curve"] = {"x": list(map(float, full.X_thresholds_)), "y": list(map(float, full.y_thresholds_))}
        r["判定"] = "有歷史驗證（已校準）"
    else:
        r["判定"] = "僅供參考"
    return r


def main() -> None:
    df = build()
    feats = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]
    preds = []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=30)) & df["y5"].notna() & df["y20"].notna()]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(lib) < sac.K * 5 or q.empty:
            continue
        _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[feats])).kneighbors(sac.weighted(q[feats]))
        preds.append(pd.DataFrame({"s5": lib["y5"].to_numpy()[ind].mean(axis=1), "s20": lib["y20"].to_numpy()[ind].mean(axis=1)},
                                  index=q.index))
        print(f"{year}：圖庫 {len(lib):,} 個例子，預測 {len(q):,} 個", flush=True)
    p = df.join(pd.concat(preds)).set_index("date").sort_index()
    p["b5"], p["b20"] = (p["w5"] + p["s5"]) / 2, (p["w20"] + p["s20"]) / 2
    common = p[["w5", "s5", "y5"]].notna().all(axis=1)  # 三個候選用同一批例子
    rep = {"run_on": str(pd.Timestamp.today().date()), "候選": {}}
    for key, col in (("B", "b5"), ("W", "w5"), ("S", "s5")):
        rep["候選"][key] = {"名稱": NAMES[key], **judge(pd.DataFrame({"p": p[col].where(common), "y": p["y5"]}))}
    passed = [k for k in ORDER if rep["候選"][k]["判定"] != "僅供參考"]
    rep["採用"] = passed[0] if passed else None
    # 描述：2021 年以後機會 ≥ 50% 的例子；同樣流程重算一個月版本 B（對照 shape_analog.md 第二版 Brier 0.0999）
    ev = p[common & (p.index >= pd.Timestamp("2021-01-01"))]
    desc = {}
    for key, col in (("B", "b5"), ("W", "w5"), ("S", "s5")):
        m = ev[col] >= LIST_P
        desc[key] = {"占比": float(m.mean()), "例子數": int(m.sum()), "實際一週內確認轉向": float(ev.loc[m, "y5"].mean()) if m.any() else None}
    rep["2021 起 機會 ≥ 50%（描述）"] = desc
    m20 = p[p[["b20", "y20"]].notna().all(axis=1) & (p.index >= pd.Timestamp(tpc.EVAL_FROM))]
    rep["一個月版本 B 對照（描述）"] = {"樣本數": int(len(m20)), "Brier": float(((m20["b20"] - m20["y20"]) ** 2).mean()),
                               "校準": tpc.calib(m20["b20"].to_numpy(), m20["y20"].to_numpy())}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"樣本（2016 起，每 5 個交易日）：{rep['候選']['B']['樣本數']:,} 個例子")
    for k in ORDER:
        r = rep["候選"][k]
        cal = "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in r["校準"])
        lst = r["預測 ≥ 50%"]
        lst_t = f"{lst[0]:.0%}→{lst[1]:.0%}（{lst[2]:,} 個）" if lst[2] else "沒有例子"
        extra = ""
        if "校準後（2021 起）" in r:
            cal2 = "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in r["校準後（2021 起）"])
            l2 = r["校準後 預測 ≥ 50%"]
            l2_t = f"{l2[0]:.0%}→{l2[1]:.0%}（{l2[2]:,} 個）" if l2[2] else "沒有例子"
            extra = f"\n    校準後（2021 起）：{cal2}；≥ 50% 那組 {l2_t}；P(比平常準) {r['校準後 P(比平常準)']:.0%}"
        print(f"- {r['名稱']}：平常 {r['平常比例（2012–2015）']:.1%}、實際 {r['實際比例']:.1%}、平均預測 {r['平均預測']:.1%}；"
              f"Brier {r['Brier 模型']:.4f}（平常 {r['Brier 平常']:.4f}）；P(比平常準) {r['P(比平常準)']:.0%}\n"
              f"    校準 {cal}；≥ 50% 那組 {lst_t}{extra}｜{r['判定']}")
    for k in ORDER:
        d = desc[k]
        hit = "—" if d["實際一週內確認轉向"] is None else f"{d['實際一週內確認轉向']:.0%}"
        print(f"  2021 起 {NAMES[k]} ≥ 50%：占 {d['占比']:.1%}（{d['例子數']:,} 個），實際一週內確認轉向 {hit}")
    m = rep["一個月版本 B 對照（描述）"]
    print(f"一個月版本 B 對照：{m['樣本數']:,} 個例子，Brier {m['Brier']:.4f}（shape_analog.md 第二版 0.0999）")
    print(f"採用：{NAMES[rep['採用']] if rep['採用'] else '都沒有通過，清單維持一個月'}")


if __name__ == "__main__":
    main()

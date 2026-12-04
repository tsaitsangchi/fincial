"""把股價走勢變成「形狀」，比對過去，預測一個月內確認轉向的機率（事先設定 docs/preregistration/shape_analog.md）。

形狀：最近 60 個交易日每 3 天一點（20 點），ln(當時 ÷ 今天) ÷ 20 日合理波動；加上現在的趨勢（×3）與離確認價位還差多少（合理波動計）。
逐年：用當年以前（扣最後 30 天）的圖庫，找最像的 200 個例子，它們 20 個交易日內確認轉向的比例 = 機率。
和已驗證的「隨機漫步碰到確認價位」比較（ml/turn_probability_check.py）。結果寫入 data/shape_analog_check.json。

用法：ml/.venv/bin/python ml/shape_analog_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/shape_analog_check.json")
LOOK, STEP, EVERY, K, H = 60, 3, 5, 200, 20
FWD = 30  # 比較圖與模擬走勢畫到第 30 個交易日（docs/preregistration/chart_compare.md 的補充）
GAP_W = 10.0  # 第二版：「離確認價位還差多少」的權重（第一版為 1，見事先設定）
YEARS = range(2016, 2027)
H5 = 5  # 一週內確認轉向（docs/preregistration/turn_week.md）：圖庫另外記每個例子 5 個交易日內有沒有確認轉向
T30 = 30  # 接下來 30 個交易日每一天以前確認轉向的機會（docs/preregistration/turn_30.md）：圖庫記每個例子第幾天第一次確認轉向


def turned(state: np.ndarray, h: int) -> np.ndarray:
    """之後 h 個交易日內趨勢有沒有改變（不足 h 天的為 NaN；和 ml/turn_week_check.py 相同）。"""
    out = np.full(len(state), np.nan)
    for k in range(len(state) - h):
        out[k] = float((state[k + 1:k + 1 + h] != state[k]).any())
    return out


def first_turn(state: np.ndarray, h: int = T30) -> np.ndarray:
    """之後第幾個交易日趨勢第一次改變：1–h；h 天內都沒有改變是 h + 1；還不到 h 天、也還沒改變的是 NaN（還不知道）。"""
    n = len(state)
    out = np.full(n, np.nan)
    for k in range(n - 1):
        fut = state[k + 1:k + 1 + h]
        ch = np.flatnonzero(fut != state[k])
        if len(ch):
            out[k] = ch[0] + 1
        elif len(fut) == h:
            out[k] = h + 1
    return out


def turn_days(sids: np.ndarray, dates: np.ndarray) -> np.ndarray:
    """圖庫裡每個例子（哪一檔、哪一天）之後第幾個交易日第一次確認轉向（first_turn）。
    已經存好的圖庫沒有這一欄時用來補上，其他欄位不變（今天頁面上的其他數字因此不會變）。"""
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    out = np.full(len(sids), np.nan)
    when = pd.to_datetime(pd.Series(dates))
    for sid in np.unique(sids):
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        c = b["close"].to_numpy(float)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state, _ = tpc.track(c, th)
        ft = first_turn(state)
        idx = np.flatnonzero(sids == sid)
        pos = b.index.get_indexer(when.iloc[idx])
        ok = pos >= 0
        out[idx[ok]] = ft[pos[ok]]
    con.close()
    return out


def build() -> pd.DataFrame:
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
        y = tpc.outcomes(c, state)
        y5 = turned(state, H5)
        t30 = first_turn(state)
        v = vol[sid].reindex(b.index).to_numpy() if sid in vol.columns else np.full(len(c), np.nan)
        lc = np.log(c)
        idx = np.arange(LOOK, len(c), EVERY)
        for k in idx:
            dt = b.index[k]
            if (dt, sid) not in member or not np.isfinite(sig[k]) or sig[k] <= 0:
                continue
            m = sig[k] * np.sqrt(20)
            path = (lc[k - LOOK:k:STEP] - lc[k]) / m  # 20 點
            gap = np.log(confirm[k] / c[k]) / m
            fwd = c[k + 1:k + 1 + H]
            # 之後最多 30 個交易日每天的走勢（對數報酬 ÷ 平常的漲跌幅度；比較圖與模擬走勢用，docs/preregistration/chart_compare.md）
            after = {f"f{j + 1}": float(np.log(v_ / c[k]) / m) for j, v_ in enumerate(c[k + 1:k + 1 + FWD])}
            rows.append({"date": dt, "sid": sid, **{f"x{i}": path[i] for i in range(len(path))}, "trend": 3.0 * state[k], "gap": gap,
                         "y": y["turn"][k], "y5": y5[k], "t30": t30[k], "up20": float(fwd[-1] / c[k] > 1) if len(fwd) == H else np.nan,
                         "p_base": tpc.hit_prob(np.array([np.log(confirm[k] / c[k])]), np.array([v[k]]))[0],
                         "m": m, "v20": float(v[k] * np.sqrt(20 / 252) / m) if np.isfinite(v[k]) else np.nan, **after})
    con.close()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def weighted(x: pd.DataFrame) -> np.ndarray:
    """比對用的座標：「離確認價位還差多少」乘上 GAP_W。"""
    x = x.copy()
    x["gap"] = x["gap"] * GAP_W
    return x.to_numpy(float)


def main() -> None:
    df = build()
    feats = [c for c in df.columns if c.startswith("x")] + ["trend", "gap"]
    preds = []
    for year in YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        lib = df[(df["date"] < start - pd.Timedelta(days=30)) & df["y"].notna()]
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if len(lib) < K * 5 or q.empty:
            continue
        nn = NearestNeighbors(n_neighbors=K).fit(weighted(lib[feats]))
        _, ind = nn.kneighbors(weighted(q[feats]))
        ly, lu = lib["y"].to_numpy(), lib["up20"].to_numpy()
        preds.append(pd.DataFrame({"p_shape": ly[ind].mean(axis=1), "up_shape": np.nanmean(lu[ind], axis=1)}, index=q.index))
        print(f"{year}：圖庫 {len(lib):,} 個例子，預測 {len(q):,} 個", flush=True)
    p = df.join(pd.concat(preds), how="inner").dropna(subset=["y", "p_base", "p_shape"])
    p = p.set_index("date")
    p["p_blend"] = (p["p_shape"] + p["p_base"]) / 2
    y = p["y"].to_numpy()
    rep = {"run_on": str(pd.Timestamp.today().date()), "樣本數": int(len(p)), "實際比例": float(y.mean()), "候選": {}}
    base_b = (p["p_base"] - p["y"]) ** 2
    for name, col in (("A 形狀比對", "p_shape"), ("B 形狀比對與已驗證方法的平均", "p_blend"), ("已驗證的方法（比較用）", "p_base")):
        pr = p[col].to_numpy()
        cal = tpc.calib(pr, y)
        diff = base_b - (p[col] - p["y"]) ** 2
        r = {"Brier": float(np.mean((pr - y) ** 2)), "校準": cal, "校準 ±5 點": all(abs(a - b) <= 0.05 for a, b, _ in cal)}
        if col != "p_base":
            r["P(比已驗證的方法準)"] = tpc.month_boot(diff)
            r["2021 起 P(比已驗證的方法準)"] = tpc.month_boot(diff[diff.index >= pd.Timestamp("2021-01-01")])
            r["通過"] = bool(r["P(比已驗證的方法準)"] >= 0.8 and r["校準 ±5 點"])
        rep["候選"][name] = r
    # 描述：形狀比對的「之後 20 天上漲比例」和實際
    u = p.dropna(subset=["up20", "up_shape"])
    q = pd.qcut(u["up_shape"], 5, labels=False, duplicates="drop")
    rep["之後 20 天上漲（描述）"] = [[float(u["up_shape"][q == k].mean()), float(u["up20"][q == k].mean()), int((q == k).sum())] for k in sorted(set(q))]
    passed = [k for k, v in rep["候選"].items() if v.get("通過")]
    rep["採用"] = max(passed, key=lambda k: rep["候選"][k]["P(比已驗證的方法準)"]) if passed else None
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    print(f"樣本 {rep['樣本數']:,}（2016 起，每 5 個交易日），實際確認轉向比例 {rep['實際比例']:.1%}")
    for k, v in rep["候選"].items():
        cal = "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in v["校準"])
        extra = "" if "P(比已驗證的方法準)" not in v else f"｜P(比已驗證的方法準) {v['P(比已驗證的方法準)']:.0%}（2021 起 {v['2021 起 P(比已驗證的方法準)']:.0%}）｜{'通過' if v['通過'] else '沒通過'}"
        print(f"- {k}：Brier {v['Brier']:.4f}；校準 {cal}{extra}")
    print("形狀比對的之後 20 天上漲比例（描述）：" + "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in rep["之後 20 天上漲（描述）"]))
    print(f"採用：{rep['採用'] or '都沒有通過，維持已驗證的方法'}")


if __name__ == "__main__":
    main()

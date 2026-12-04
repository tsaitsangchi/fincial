"""10 與 30 個交易日內確認轉向的機率：檢驗（事先設定 docs/preregistration/turn_30.md）。

方法和條件同一週版本（ml/turn_week_check.py），只把天數換成 10 與 30：
- W 隨機漫步、S 形狀比對（最像的 200 個例子）、B 兩個的平均；條件：5 組校準 ±5 點、預測 ≥ 50% 那組（至少 100 個、±5 點）、
  P(比 2012–2015 平常比例準) ≥ 80%；只有校準沒過時，2016–2020 擬合保序校準、2021 起重新檢查。採用順序 B → W → S。
- 5 與 20 天用同一流程重算 B，對照以前的結果（turn_week.md、shape_analog.md 第二版）。
結果寫入 data/turn_30_check.json。

用法：ml/.venv/bin/python ml/turn_30_check.py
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
import shape_analog_check as sac  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turn_week_check as twc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/turn_30_check.json")
HS = (5, 10, 20, 30)
CHECK = (10, 30)  # 這次判定的天數；5、20 天已有歷史驗證，只重算對照
GAP = {5: 30, 10: 30, 20: 30, 30: 45}  # 圖庫扣掉年初前幾天：h 天的結果要在年初以前就已經知道
FEATS = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]


def build() -> pd.DataFrame:
    """同 ml/turn_week_check.build 的取樣與形狀，算 5、10、20、30 天的結果與隨機漫步機率。"""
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
        ys = {h: twc.turned(state, h) for h in HS}
        v = vol[sid].reindex(b.index).to_numpy() if sid in vol.columns else np.full(len(c), np.nan)
        g = np.log(confirm / c)
        ws = {h: twc.walk(g, v, h) for h in HS}
        lc = np.log(c)
        for k in np.arange(sac.LOOK, len(c), sac.EVERY):
            dt = b.index[k]
            if (dt, sid) not in member or not np.isfinite(sig[k]) or sig[k] <= 0:
                continue
            m = sig[k] * np.sqrt(20)
            path = (lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m
            rows.append({"date": dt, "sid": sid, **{f"x{i}": path[i] for i in range(len(path))}, "trend": 3.0 * state[k],
                         "gap": g[k] / m, **{f"y{h}": ys[h][k] for h in HS}, **{f"w{h}": ws[h][k] for h in HS}})
    con.close()
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def fmt_cal(cal: list) -> str:
    return "、".join(f"{a:.0%}→{b:.0%}" for a, b, _ in cal)


def fmt_list(lst: list) -> str:
    return f"{lst[0]:.0%}→{lst[1]:.0%}（{lst[2]:,} 個）" if lst[2] else "沒有例子"


def weekly(p: pd.DataFrame) -> dict:
    """描述（2026-12-04 看完結果後加的，不判定）：每週把全部股票一起看，30 天的平均機會和實際換邊的比例差多少。
    起因：2026-10-20 起的 30 個交易日大盤急跌，87 檔平均說 23%、實際換了 60 檔；看這種差距以前多常見、都在什麼時候。"""
    m = p[p[["b30", "y30"]].notna().all(axis=1) & (p.index >= pd.Timestamp(tpc.EVAL_FROM))]
    wk = m.groupby(m.index.to_period("W")).agg(n=("y30", "size"), pred=("b30", "mean"), act=("y30", "mean"))
    wk = wk[wk["n"] >= 50]  # 一週至少 50 檔
    gap = wk["act"] - wk["pred"]
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'", con,
                     parse_dates=["date"]).set_index("date")["value"]
    con.close()
    big = [w.start_time for w in wk.index[(gap >= 0.4).to_numpy()]]
    low = []  # 那週起算 30 個交易日內，大盤（含息報酬指數）最低跌了多少
    for t in big:
        w = tx[tx.index >= t].iloc[:31]
        low.append(float(w.min() / w.iloc[0] - 1))
    when: dict[int, set] = {}
    for t in big:
        when.setdefault(t.year, set()).add(t.month)
    return {"週數": int(len(wk)), "實際比預測多 20 點以上": float((gap >= 0.2).mean()),
            "實際比預測多 40 點以上": float((gap >= 0.4).mean()), "多 40 點以上的週數": len(big),
            "多 40 點以上的時候": [f"{y} 年 {min(ms)}–{max(ms)} 月" if len(ms) > 1 else f"{y} 年 {min(ms)} 月" for y, ms in sorted(when.items())],
            "多 40 點以上的週，大盤 30 個交易日內最低跌幅": [max(low), min(low)] if low else None,
            "實際比預測少 20 點以上": float((gap <= -0.2).mean()), "差距範圍": [float(gap.min()), float(gap.max())]}


def main() -> None:
    df = build()
    print(f"例子：{len(df):,} 個（每檔每 5 個交易日一天）", flush=True)
    preds = []
    for year in sac.YEARS:
        start = pd.Timestamp(f"{year}-01-01")
        q = df[(df["date"] >= start) & (df["date"] < pd.Timestamp(f"{year + 1}-01-01"))]
        if q.empty:
            continue
        part = {}
        for h in HS:
            lib = df[(df["date"] < start - pd.Timedelta(days=GAP[h])) & df[f"y{h}"].notna()]
            if len(lib) < sac.K * 5:
                continue
            _, ind = NearestNeighbors(n_neighbors=sac.K).fit(sac.weighted(lib[FEATS])).kneighbors(sac.weighted(q[FEATS]))
            part[f"s{h}"] = lib[f"y{h}"].to_numpy()[ind].mean(axis=1)
        if part:
            preds.append(pd.DataFrame(part, index=q.index))
            print(f"{year}：預測 {len(q):,} 個", flush=True)
    p = df.join(pd.concat(preds)).set_index("date").sort_index()
    for h in HS:
        p[f"b{h}"] = (p[f"w{h}"] + p[f"s{h}"]) / 2
    rep = {"run_on": str(pd.Timestamp.today().date()), "天數": {}}
    for h in CHECK:
        common = p[[f"w{h}", f"s{h}", f"y{h}"]].notna().all(axis=1)  # 三個候選用同一批例子
        cand = {key: {"名稱": twc.NAMES[key], **twc.judge(pd.DataFrame({"p": p[f"{key.lower()}{h}"].where(common), "y": p[f"y{h}"]}))}
                for key in twc.ORDER}
        passed = [k for k in twc.ORDER if cand[k]["判定"] != "僅供參考"]
        ev = p[common & (p.index >= pd.Timestamp("2021-01-01"))]
        desc = {}
        for key in twc.ORDER:
            m = ev[f"{key.lower()}{h}"] >= twc.LIST_P
            desc[key] = {"占比": float(m.mean()), "例子數": int(m.sum()), "實際確認轉向": float(ev.loc[m, f"y{h}"].mean()) if m.any() else None}
        rep["天數"][str(h)] = {"候選": cand, "採用": passed[0] if passed else None, "2021 起 機會 ≥ 50%（描述）": desc}
    # 對照：同一流程重算 5、20 天的 B（turn_week.md：Brier 0.0266；shape_analog.md 第二版：0.0999）
    rep["對照（描述）"] = {}
    for h in (5, 20):
        m = p[p[[f"b{h}", f"y{h}"]].notna().all(axis=1) & (p.index >= pd.Timestamp(tpc.EVAL_FROM))]
        rep["對照（描述）"][str(h)] = {"樣本數": int(len(m)), "Brier": float(((m[f"b{h}"] - m[f"y{h}"]) ** 2).mean()),
                                   "校準": tpc.calib(m[f"b{h}"].to_numpy(), m[f"y{h}"].to_numpy())}
    # 描述：同一個例子的 B 隨天數變大（第 5、10、20、30 天）有沒有倒退（倒退的比例）
    m = p[[f"b{h}" for h in HS]].dropna()
    rep["B 隨天數不倒退的比例（描述）"] = float((np.diff(m.to_numpy(), axis=1) >= -1e-12).all(axis=1).mean())
    rep["每週全部股票一起看 30 天（描述）"] = weekly(p)
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for h in CHECK:
        r = rep["天數"][str(h)]
        print(f"\n== {h} 個交易日內確認轉向 ==")
        for k in twc.ORDER:
            c = r["候選"][k]
            extra = ""
            if "校準後（2021 起）" in c:
                extra = (f"\n    校準後（2021 起）：{fmt_cal(c['校準後（2021 起）'])}；≥ 50% 那組 {fmt_list(c['校準後 預測 ≥ 50%'])}；"
                         f"P(比平常準) {c['校準後 P(比平常準)']:.0%}")
            print(f"- {c['名稱']}：樣本 {c['樣本數']:,}；平常 {c['平常比例（2012–2015）']:.1%}、實際 {c['實際比例']:.1%}、平均預測 {c['平均預測']:.1%}；"
                  f"Brier {c['Brier 模型']:.4f}（平常 {c['Brier 平常']:.4f}）；P(比平常準) {c['P(比平常準)']:.0%}\n"
                  f"    校準 {fmt_cal(c['校準'])}；≥ 50% 那組 {fmt_list(c['預測 ≥ 50%'])}{extra}｜{c['判定']}")
        for k in twc.ORDER:
            d = r["2021 起 機會 ≥ 50%（描述）"][k]
            hit = "—" if d["實際確認轉向"] is None else f"{d['實際確認轉向']:.0%}"
            print(f"  2021 起 {twc.NAMES[k]} ≥ 50%：占 {d['占比']:.1%}（{d['例子數']:,} 個），實際 {hit}")
        print(f"採用：{twc.NAMES[r['採用']] if r['採用'] else '都沒有通過'}")
    for h, ref in ((5, 0.0266), (20, 0.0999)):
        m = rep["對照（描述）"][str(h)]
        print(f"對照 {h} 天 B：{m['樣本數']:,} 個例子，Brier {m['Brier']:.4f}（以前 {ref}）；校準 {fmt_cal(m['校準'])}")
    print(f"B 隨天數不倒退的比例：{rep['B 隨天數不倒退的比例（描述）']:.1%}")
    w = rep["每週全部股票一起看 30 天（描述）"]
    lo = w["多 40 點以上的週，大盤 30 個交易日內最低跌幅"]
    print(f"每週全部股票一起看 30 天：{w['週數']} 週；實際比預測多 20 點以上 {w['實際比預測多 20 點以上']:.1%}、"
          f"多 40 點以上 {w['實際比預測多 40 點以上']:.1%}（{w['多 40 點以上的週數']} 週：{'、'.join(w['多 40 點以上的時候'])}"
          + (f"；大盤 30 個交易日內最低跌了 {-lo[0]:.0%}～{-lo[1]:.0%}" if lo else "") + "）；"
          f"少 20 點以上 {w['實際比預測少 20 點以上']:.1%}；差距 {w['差距範圍'][0]:+.0%}～{w['差距範圍'][1]:+.0%}")


if __name__ == "__main__":
    main()

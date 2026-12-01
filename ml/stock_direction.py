"""個股方向機率模型（事先設定 docs/preregistration/stock_direction_model.md）。

訓練 2015–2022、檢驗 2023 起；再用全部已完成的期間重新訓練，係數寫入 data/stock_direction_model.json，
供 ml/paper_trade.py 的「今日方向機率」使用。

用法：ml/.venv/bin/python ml/stock_direction.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import c6  # noqa: E402
import futures_strategies as fs  # noqa: E402
import paper_trade as pt  # noqa: E402
import model_history as mh  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/stock_direction_model.json")
LISTING = Path("data/futures_listing.json")
C4_CHECK = Path("data/c4_check.json")
RANKED = ["rev_yoy", "rev_yoy_3m", "rev_accel", "rev_high_12", "foreign_ratio_chg_60", "foreign_ratio", "accruals_ttm",
          "ret_20", "mom_12_1", "vol_60", "pred_vol"]
SPLIT = pd.Timestamp("2023-01-01")


def features(x: pd.DataFrame) -> np.ndarray:
    """當天樣本內的百分位排名，減 0.5 置中，缺值 = 0。"""
    return np.column_stack([(x[f].rank(pct=True) - 0.5).fillna(0.0).to_numpy() if f in x else np.zeros(len(x)) for f in RANKED])


def dataset() -> pd.DataFrame:
    raw, _, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    first = {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
             for s, v in listing.items() if v["first_date"]}
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    high = c6.revenue_high(con)
    con.close()
    mk = fs.Market(raw, {})
    dates = mk.dates
    idx = {d: i for i, d in enumerate(dates)}
    by_raw = {d: g.set_index("stock_id") for d, g in raw.groupby("date")}
    by_pv = {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")}
    signals = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
    rows = []
    prev = {"long": set(), "short": set()}
    for a, b in zip(signals[:-1], signals[1:]):
        i, hold = idx[a], idx[b] - idx[a]
        if i + 1 + hold >= len(dates) or a not in by_raw:
            break
        day = by_raw[a]
        uni = [s for s in day.index if s in first and first[s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        for f in RANKED:
            if f in day:
                x[f] = day[f].reindex(uni).to_numpy()
        x["rev_high_12"] = c6.high_asof(high, a, uni).reindex(uni).to_numpy()
        x["pred_vol"] = by_pv.get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)].reset_index(drop=True)
        if len(x) < 2 * fs.N_SIDE:
            continue
        x["ret"] = [mk.hold(s, i, hold) for s in x["stock_id"]]
        x["beat"] = (x["ret"] > x["ret"].mean()).astype(int)
        x["up"] = (x["ret"] > 0).astype(int)
        # C4 的顯示名單（同 paper_trade：做多前 10、做空後 10，緩衝前 30 名）與名次
        x["score"] = sum(w * x[f].rank(pct=True).fillna(0.5) for f, w in pt.C4_WEIGHTS.items())
        L = s1.pick(x, prev["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
        S = s1.pick(x, prev["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
        prev = {"long": set(L), "short": set(S)}
        x["side"], x["rank"] = "", 0
        for side_name, ids in (("long", L), ("short", S)):
            order = x.set_index("stock_id").loc[ids, "score"].sort_values(ascending=(side_name == "short")).index
            for r, s in enumerate(order, 1):
                x.loc[x["stock_id"] == s, ["side", "rank"]] = side_name, r
        X = features(x)
        rows.append(pd.concat([x[["stock_id", "ret", "beat", "up", "side", "rank"]].assign(date=a),
                               pd.DataFrame(X, columns=[f"f_{f}" for f in RANKED])], axis=1))
    return pd.concat(rows, ignore_index=True)


def fit(d: pd.DataFrame, label: str) -> LogisticRegression:
    return LogisticRegression(C=1.0, max_iter=1000).fit(d[[f"f_{f}" for f in RANKED]], d[label])


def calibration(p: np.ndarray, y: np.ndarray, bins: int = 5) -> list[dict]:
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    return [{"組": int(k) + 1, "預測": float(p[q == k].mean()), "實際": float(y[q == k].mean()), "筆數": int((q == k).sum())}
            for k in sorted(set(q))]


def main() -> None:
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    d = dataset()
    tr, te = d[d["date"] < SPLIT], d[d["date"] >= SPLIT]
    cols = [f"f_{f}" for f in RANKED]
    out = {"features": RANKED, "樣本": {"訓練（2015–2022）": int(len(tr)), "檢驗（2023 起）": int(len(te))}}
    res = {}
    for label, name in (("beat", "相對（跑贏大盤）"), ("up", "絕對（會漲）")):
        m = fit(tr, label)
        p = m.predict_proba(te[cols])[:, 1]
        y = te[label].to_numpy()
        from sklearn.metrics import roc_auc_score
        res[name] = {"AUC": float(roc_auc_score(y, p)), "Brier": float(np.mean((p - y) ** 2)),
                     "Brier（固定為訓練期比例）": float(np.mean((tr[label].mean() - y) ** 2)),
                     "實際比例": float(y.mean()), "訓練期比例": float(tr[label].mean()), "校準": calibration(p, y),
                     "係數": dict(zip(RANKED, map(float, m.coef_[0])))}
        if label == "beat":
            # 依模型機率分 5 組的平均超額報酬（2023 起樣本外；權證方向型名單用來調整股價分布的平均）
            # 每組：平均、標準誤（以月份為單位：同月的股票彼此相關）
            ex = (te["ret"] - te.groupby("date")["ret"].transform("mean")).to_numpy()
            edges = np.quantile(p, [0, 0.2, 0.4, 0.6, 0.8, 1])
            bins = []
            for k in range(5):
                sel = (p >= edges[k]) & (p <= edges[k + 1])
                monthly = pd.Series(ex[sel]).groupby(te["date"].to_numpy()[sel]).mean()
                bins.append([float(edges[k]), float(edges[k + 1]), float(ex[sel].mean()), float(monthly.std(ddof=1) / np.sqrt(len(monthly)))])
            res[name]["超額報酬依機率分組"] = bins
            # 條件 1：C4 顯示的 20 檔，模型 vs 名次組命中率
            rates = json.loads(C4_CHECK.read_text())["命中率（2015–2022）"]
            shown = te[te["side"] != ""].copy()
            ps = m.predict_proba(shown[cols])[:, 1]
            shown["p_model"] = np.where(shown["side"] == "long", ps, 1 - ps)
            shown["p_base"] = [rates[s]["1-5" if r <= 5 else "6-10"] for s, r in zip(shown["side"], shown["rank"])]
            shown["hit"] = np.where(shown["side"] == "long", shown["beat"], 1 - shown["beat"])
            b_model = float(np.mean((shown["p_model"] - shown["hit"]) ** 2))
            b_base = float(np.mean((shown["p_base"] - shown["hit"]) ** 2))
            cal = res[name]["校準"]
            ok1, ok2 = b_model < b_base, all(abs(c["預測"] - c["實際"]) <= 0.05 for c in cal)
            res[name]["C4 顯示的 20 檔"] = {"筆數": int(len(shown)), "Brier 模型": b_model, "Brier 名次組命中率": b_base,
                                       "實際命中率": float(shown["hit"].mean()), "模型平均": float(shown["p_model"].mean())}
            res[name]["條件 1（Brier 較低）"], res[name]["條件 2（校準 ±5 點）"] = ok1, ok2
            out["相對機率改用模型"] = bool(ok1 and ok2)
    out["檢驗"] = res
    # 上線用：全部已完成的期間重新訓練
    out["上線模型"] = {}
    for label, name in (("beat", "relative"), ("up", "absolute")):
        m = fit(d, label)
        out["上線模型"][name] = {"coef": list(map(float, m.coef_[0])), "intercept": float(m.intercept_[0])}
    out["訓練期間"] = [str(d["date"].min().date()), str(d["date"].max().date())]
    out["trained_on"] = str(pd.Timestamp.today().date())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    rel = res["相對（跑贏大盤）"]
    mh.record("個股方向模型", out["相對機率改用模型"], {"AUC": rel["AUC"], "Brier": rel["Brier"], "檢驗筆數": int(len(te))})
    for name, r in res.items():
        print(f"== {name}：AUC {r['AUC']:.3f}，Brier {r['Brier']:.4f}（固定比例 {r['Brier（固定為訓練期比例）']:.4f}），"
              f"實際 {r['實際比例']:.1%}／訓練期 {r['訓練期比例']:.1%}")
        for c in r["校準"]:
            print(f"   組 {c['組']}：預測 {c['預測']:.1%}，實際 {c['實際']:.1%}（{c['筆數']} 筆）")
        if "超額報酬依機率分組" in r:
            print("   超額報酬依機率分組：" + "、".join(f"{a:.0%}–{b:.0%} → {e:+.2%}（±{se:.2%}）" for a, b, e, se in r["超額報酬依機率分組"]))
        if "C4 顯示的 20 檔" in r:
            print(f"   C4 顯示的 20 檔：{r['C4 顯示的 20 檔']}；條件 1 {r['條件 1（Brier 較低）']}、條件 2 {r['條件 2（校準 ±5 點）']}")
    print(f"相對機率改用模型：{out['相對機率改用模型']}；已寫入 {OUT}")


if __name__ == "__main__":
    main()

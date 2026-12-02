"""個股方向機率模型（事先設定 docs/preregistration/stock_direction_model.md 與 stock_direction_v3.md）。

一個月（每月換股日）的相對機率：
- v1：邏輯迴歸 11 個排名特徵，標籤「跑贏選股範圍等權重平均」（原本的做法，作為退回的預設）
- v3-1：同一模型，標籤改成「跑贏加權指數」（含息）— 通過條件才採用
- v3-4：三個模型的集成（邏輯迴歸、GBDT、C4＋GBDT 分數）— 通過條件才採用
- v3-3：保序校準 — 每個模型分開判斷
5／10 個交易日的短期模型（v3-2）：通過條件才放上頁面。
「會不會漲」的絕對模型不變。

訓練 2015–2022、檢驗 2023 起；通過的設定再用全部資料重新訓練，寫入 data/stock_direction_model.json（GBDT 存成 pickle），
供 ml/paper_trade.py 使用。每月由 fincial daily 以 --if-stale 重訓、重新檢驗。

用法：ml/.venv/bin/python ml/stock_direction.py [--if-stale]
"""

import json
import pickle
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import blind_test as bt  # noqa: E402
import c6  # noqa: E402
import direction_model as dmod  # noqa: E402
import futures_strategies as fs  # noqa: E402
import model_history as mh  # noqa: E402
import paper_trade as pt  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/stock_direction_model.json")
GBDT_FILE = Path("data/stock_direction_gbdt.pkl")
LISTING = Path("data/futures_listing.json")
C4_CHECK = Path("data/c4_check.json")
RANKED = ["rev_yoy", "rev_yoy_3m", "rev_accel", "rev_high_12", "foreign_ratio_chg_60", "foreign_ratio", "accruals_ttm",
          "ret_20", "mom_12_1", "vol_60", "pred_vol"]
SHORT_EXTRA = ["ret_5", "max_ret_20", "volume_ratio_5_60", "ta_rsi_6", "gap_ma20"]
V2_EXTRA = ["sbl_ratio", "lend_fee_20", "ind_rel_20", "foreign_net_20", "eps_yoy", "gross_margin_chg_yoy"]
PAIR = ["c4", "gbdt"]
STATE = ["state", "dist"]  # 事先設定 stock_warnings_state.md 第 2 項：依合理波動確認的多空狀態、離上一個轉折的距離
ALL = list(dict.fromkeys(RANKED + SHORT_EXTRA + V2_EXTRA + PAIR + STATE))
RAW_COLS = [f for f in ALL if f not in ("rev_high_12", "pred_vol", "c4", "gbdt", *STATE)]
SPLIT = pd.Timestamp("2023-01-01")
CAL_YEARS = range(2018, 2023)
HORIZONS = (5, 10)
GBDT_ARGS = dict(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200, l2_regularization=1.0, random_state=0)
NAMES = {"beat_taiex": "跑贏加權指數", "beat_pool": "跑贏大盤（選股範圍等權重平均）"}


# ---------------------------------------------------------------- 資料

def context() -> dict:
    raw, scores, pv = bt.load()
    listing = json.loads(LISTING.read_text())
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    high = c6.revenue_high(con)
    tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'", con).set_index("date")["value"]
    px = pd.read_sql("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX'", con).set_index("date")
    con.close()
    tro = (tri * px["open"] / px["close"]).dropna()  # 含息報酬指數的「開盤值」：當天沒有除息，用加權指數的開盤／收盤比例換算
    tro.index = pd.to_datetime(tro.index)
    mk = fs.Market(raw, {})
    import free_turning as ft
    pan = ft.build()[["date", "stock_id", "state", "dist", "sig"]]
    st_map = {d: g.set_index("stock_id")[["state", "dist", "sig"]] for d, g in pan.groupby("date")}
    # 市場情境（第 4 項）：加權指數 20 日波動 ≥ 過去 5 年第 80 百分位 = 高波動時期
    con2 = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, close FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date", con2, parse_dates=["date"]).set_index("date")["close"]
    con2.close()
    v20 = tx.pct_change().rolling(20).std()
    regime = (v20.rolling(1250, min_periods=250).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True) >= 0.8).astype(float)
    return {
        "raw": raw, "mk": mk, "high": high, "tro": tro, "st_map": st_map, "regime": regime,
        "first": {s: pd.Timestamp("2000-01-01") if v["first_date"] == "before-2015" else pd.Timestamp(v["first_date"])
                  for s, v in listing.items() if v["first_date"]},
        "by_raw": {d: g.set_index("stock_id") for d, g in raw.groupby("date")},
        "by_pv": {d: g.set_index("stock_id")["pred_vol"] for d, g in pv.groupby("date")},
        "by_sc": {d: g.set_index("stock_id")["score"] for d, g in scores.groupby("date")},
    }


def dataset(ctx: dict, step: int | None = None) -> pd.DataFrame:
    """step=None：每月換股日、持有到下一個換股日（並標出 C4 的顯示名單）；step=h：2015 起每 h 個交易日、持有 h 日。"""
    mk, tro, dates = ctx["mk"], ctx["tro"], ctx["mk"].dates
    idx = {d: i for i, d in enumerate(dates)}
    if step is None:
        sig = sorted({pd.Timestamp(dates[dates > e][0]) for e in fs.EXPIRIES if e >= pd.Timestamp("2015-01-01") and (dates > e).any()})
        anchors = [(a, idx[b] - idx[a]) for a, b in zip(sig[:-1], sig[1:])]
    else:
        anchors = [(pd.Timestamp(a), step) for a in [d for d in dates if pd.Timestamp(d) >= pd.Timestamp("2015-01-01")][::step]]
    rows, prev = [], {"long": set(), "short": set()}
    for a, hold in anchors:
        i = idx[a]
        if i + 1 + hold >= len(dates) or a not in ctx["by_raw"]:
            continue
        day = ctx["by_raw"][a]
        uni = [s for s in day.index if s in ctx["first"] and ctx["first"][s] <= a]
        x = pd.DataFrame({"stock_id": uni})
        for f in RAW_COLS:
            if f in day:
                x[f] = day[f].reindex(uni).to_numpy()
        x["rev_high_12"] = c6.high_asof(ctx["high"], a, uni).reindex(uni).to_numpy()
        x["pred_vol"] = ctx["by_pv"].get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        x["gbdt"] = ctx["by_sc"].get(a, pd.Series(dtype=float)).reindex(uni).to_numpy()
        sm = ctx["st_map"].get(a)
        for f in STATE:
            x[f] = sm[f].reindex(uni).to_numpy() if sm is not None else np.nan
        x["sig_raw"] = sm["sig"].reindex(uni).to_numpy() if sm is not None else np.nan
        x["regime"] = float(ctx["regime"].get(a, 0.0))
        x["hold"] = hold
        x = x[~(x["pred_vol"] >= pt.HIGH_RISK_VOL)].reset_index(drop=True)
        if len(x) < 2 * fs.N_SIDE:
            continue
        x = dmod.add_derived(x)
        x["ret"] = [mk.hold(s, i, hold) for s in x["stock_id"]]
        e0, e1 = pd.Timestamp(dates[i + 1]), pd.Timestamp(dates[i + 1 + hold])
        bench = float(tro[e1] / tro[e0] - 1) if e0 in tro.index and e1 in tro.index else np.nan
        x["bench_pool"], x["bench_taiex"] = float(x["ret"].mean()), bench
        x["beat_pool"] = (x["ret"] > x["bench_pool"]).astype(int)
        x["beat_taiex"] = (x["ret"] > bench).astype(int) if bench == bench else np.nan
        x["up"] = (x["ret"] > 0).astype(int)
        x["side"], x["rank"] = "", 0
        if step is None:  # C4 的顯示名單（同 paper_trade：做多前 10、做空後 10，緩衝前 30 名）與名次
            x["score"] = sum(w * x[f].rank(pct=True).fillna(0.5) for f, w in pt.C4_WEIGHTS.items())
            L = s1.pick(x, prev["long"], fs.N_SIDE, 30, ascending=False)["stock_id"].tolist()
            S = s1.pick(x, prev["short"], fs.N_SIDE, 30, ascending=True)["stock_id"].tolist()
            prev = {"long": set(L), "short": set(S)}
            for side_name, ids in (("long", L), ("short", S)):
                order = x.set_index("stock_id").loc[ids, "score"].sort_values(ascending=(side_name == "short")).index
                for r, s in enumerate(order, 1):
                    x.loc[x["stock_id"] == s, ["side", "rank"]] = side_name, r
        keep = ["stock_id", "ret", "bench_pool", "bench_taiex", "beat_pool", "beat_taiex", "up", "side", "rank", "sig_raw", "regime", "hold"]
        rows.append(pd.concat([x[keep].assign(date=a), pd.DataFrame(dmod.ranks(x, ALL), columns=[f"f_{f}" for f in ALL])], axis=1))
    d = pd.concat(rows, ignore_index=True)
    return d.dropna(subset=["beat_taiex"]).reset_index(drop=True)


# ---------------------------------------------------------------- 模型

def Xof(d: pd.DataFrame) -> dict[str, np.ndarray]:
    X = {f: d[f"f_{f}"].to_numpy() for f in ALL}
    if "regime" in d:
        X["regime_raw"] = d["regime"].to_numpy()
    return X


def logit(feats: list[str], label: str):
    def build(d: pd.DataFrame) -> dict:
        m = LogisticRegression(C=1.0, max_iter=1000).fit(d[[f"f_{f}" for f in feats]].to_numpy(), d[label].to_numpy())
        return {"type": "logit", "features": feats, "coef": list(map(float, m.coef_[0])), "intercept": float(m.intercept_[0])}
    return build


def logit_weighted(feats: list[str], label: str):
    """第 3 項：樣本權重 = min(|超額 ÷ 該股合理波動|, 2)（超額相對同一個比較基準）。"""
    def build(d: pd.DataFrame) -> dict:
        bench = d["bench_taiex"] if label == "beat_taiex" else d["bench_pool"]
        z = ((d["ret"] - bench).abs() / (d["sig_raw"] * np.sqrt(d["hold"]))).clip(upper=2).fillna(1.0)
        m = LogisticRegression(C=1.0, max_iter=1000).fit(d[[f"f_{f}" for f in feats]].to_numpy(), d[label].to_numpy(), sample_weight=z.to_numpy())
        return {"type": "logit", "features": feats, "coef": list(map(float, m.coef_[0])), "intercept": float(m.intercept_[0])}
    return build


def regime_split(feats: list[str], label: str):
    """第 4 項：高波動時期與一般時期各一個邏輯迴歸。"""
    def build(d: pd.DataFrame) -> dict:
        return {"type": "regime", "high": logit(feats, label)(d[d["regime"] > 0]), "low": logit(feats, label)(d[d["regime"] <= 0])}
    return build


def gbdt(feats: list[str], label: str):
    def build(d: pd.DataFrame) -> dict:
        m = HistGradientBoostingClassifier(**GBDT_ARGS).fit(d[[f"f_{f}" for f in feats]].to_numpy(), d[label].to_numpy())
        return {"type": "gbdt", "features": feats, "_model": m}
    return build


def ensemble(label: str):
    members = [logit(RANKED, label), gbdt(RANKED + V2_EXTRA, label), logit(PAIR, label)]
    return lambda d: {"type": "ensemble", "members": [b(d) for b in members]}


def iso(p: np.ndarray, y: np.ndarray) -> dict:
    m = IsotonicRegression(y_min=0.01, y_max=0.99, out_of_bounds="clip").fit(p, y)
    return {"x": list(map(float, m.X_thresholds_)), "y": list(map(float, m.y_thresholds_))}


def oof_calibration(build, d: pd.DataFrame, label: str, years) -> dict:
    """逐年 walk-forward 的樣本外預測 → 保序校準曲線。"""
    ps, ys = [], []
    for y in years:
        tr, te = d[d["date"].dt.year < y], d[d["date"].dt.year == y]
        if tr.empty or te.empty:
            continue
        ps.append(dmod.predict_raw(build(tr), Xof(te)))
        ys.append(te[label].to_numpy())
    return iso(np.concatenate(ps), np.concatenate(ys))


def month_p(diff: np.ndarray, dates: np.ndarray) -> float:
    """以月份分組 bootstrap P(平均 > 0)。"""
    return fs.boot_p(pd.Series(diff).groupby(pd.to_datetime(dates).to_period("M")).mean().to_numpy())


def calib_bins(p: np.ndarray, y: np.ndarray) -> list[dict]:
    q = pd.qcut(p, 5, labels=False, duplicates="drop")
    return [{"組": int(k) + 1, "預測": float(p[q == k].mean()), "實際": float(y[q == k].mean()), "筆數": int((q == k).sum())}
            for k in sorted(set(q))]


def evaluate(build, d: pd.DataFrame, label: str) -> dict:
    """訓練 2015–2022、檢驗 2023 起；決定要不要校準；回傳檢驗結果與 2023 起的機率。"""
    tr, te = d[d["date"] < SPLIT], d[d["date"] >= SPLIT]
    y = te[label].to_numpy().astype(float)
    p_raw = dmod.predict_raw(build(tr), Xof(te))
    cal = oof_calibration(build, tr, label, CAL_YEARS)
    p_cal = dmod.calibrate(p_raw, cal)
    dts = te["date"].to_numpy()
    p_cal_better = month_p((p_raw - y) ** 2 - (p_cal - y) ** 2, dts)
    use_cal = p_cal_better >= 0.7
    p = p_cal if use_cal else p_raw
    base = float(tr[label].mean())
    bins = calib_bins(p, y)
    return {"p": p, "y": y, "dates": dts, "use_cal": bool(use_cal),
            "result": {"AUC": float(roc_auc_score(y, p)), "Brier": float(np.mean((p - y) ** 2)), "Brier 未校準": float(np.mean((p_raw - y) ** 2)),
                       "Brier（固定為訓練期比例）": float(np.mean((base - y) ** 2)), "P(校準較準)": p_cal_better, "採用校準": bool(use_cal),
                       "P(比固定比例準)": month_p((base - y) ** 2 - (p - y) ** 2, dts), "訓練期比例": base, "實際比例": float(y.mean()),
                       "校準": bins, "校準 ±5 點": all(abs(c["預測"] - c["實際"]) <= 0.05 for c in bins), "檢驗筆數": int(len(te))}}


def live(build, d: pd.DataFrame, label: str, use_cal: bool) -> dict:
    """上線模型：全部資料重新訓練；校準曲線用 2018 起逐年的樣本外預測。"""
    spec = build(d)
    if use_cal:
        spec["calibration"] = oof_calibration(build, d, label, range(2018, int(d["date"].dt.year.max()) + 1))
    return spec


def save_gbdt(spec: dict, n: list[int]) -> dict:
    """把規格中的 GBDT 模型存成 pickle（JSON 只放檔名）。"""
    if spec["type"] == "ensemble":
        spec["members"] = [save_gbdt(m, n) for m in spec["members"]]
    elif spec["type"] == "gbdt":
        path = GBDT_FILE.with_name(f"{GBDT_FILE.stem}_{n[0]}.pkl")
        n[0] += 1
        path.write_bytes(pickle.dumps(spec.pop("_model")))
        spec["model_file"] = str(path)
    return spec


# ---------------------------------------------------------------- 主程式

def main() -> None:
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    ctx = context()
    dM = dataset(ctx)
    tr, te = dM[dM["date"] < SPLIT], dM[dM["date"] >= SPLIT]
    out = {"features": RANKED, "樣本": {"訓練（2015–2022）": int(len(tr)), "檢驗（2023 起）": int(len(te))}}
    chk = {}

    # v1（原本的標籤）與 C4 顯示 20 檔的條件（退回時用）
    v1 = evaluate(logit(RANKED, "beat_pool"), dM, "beat_pool")
    rates = json.loads(C4_CHECK.read_text())["命中率（2015–2022）"]
    shown = te[te["side"] != ""].copy()
    sel = (te["side"] != "").to_numpy()
    ps = v1["p"][sel]
    shown["p_model"] = np.where(shown["side"] == "long", ps, 1 - ps)
    shown["p_base"] = [rates[s]["1-5" if r <= 5 else "6-10"] for s, r in zip(shown["side"], shown["rank"])]
    shown["hit"] = np.where(shown["side"] == "long", shown["beat_pool"], 1 - shown["beat_pool"])
    v1_ok = bool(np.mean((shown["p_model"] - shown["hit"]) ** 2) < np.mean((shown["p_base"] - shown["hit"]) ** 2) and v1["result"]["校準 ±5 點"])
    chk["v1 跑贏大盤（等權重）"] = {**v1["result"], "通過（v1 條件）": v1_ok}

    # 1. 跑贏加權指數
    tx = evaluate(logit(RANKED, "beat_taiex"), dM, "beat_taiex")
    tx_ok = bool(tx["result"]["P(比固定比例準)"] >= 0.8 and tx["result"]["校準 ±5 點"])
    chk["1 跑贏加權指數"] = {**tx["result"], "通過": tx_ok}
    label = "beat_taiex" if tx_ok else "beat_pool"
    single = tx if tx_ok else v1

    # 4. 集成
    en = evaluate(ensemble(label), dM, label)
    y = en["y"]
    p_better = month_p((single["p"] - y) ** 2 - (en["p"] - y) ** 2, en["dates"])
    en_ok = bool(p_better >= 0.8 and en["result"]["校準 ±5 點"])
    chk["4 集成"] = {**en["result"], "P(較單一模型準)": p_better, "通過": en_ok}
    chosen, build = (en, ensemble(label)) if en_ok else (single, logit(RANKED, label))
    # 事先設定 stock_warnings_state.md 第 2 項：加入多空狀態與離轉折的距離
    sv = evaluate(logit(RANKED + STATE, label), dM, label)
    p_sv = month_p((chosen["p"] - sv["y"]) ** 2 - (sv["p"] - sv["y"]) ** 2, sv["dates"])
    sv_ok = bool(p_sv >= 0.8 and sv["result"]["校準 ±5 點"])
    chk["多空狀態（一個月）"] = {**sv["result"], "P(較目前模型準)": p_sv, "通過": sv_ok}
    if sv_ok:
        chosen, build = sv, logit(RANKED + STATE, label)
    # 事先設定 weights_regime_calibration.md 第 3、4 項：波動加權、依市場情境分開訓練（都和目前選用的模型比）
    for key, cand in (("波動加權（一個月）", logit_weighted(RANKED, label)), ("依情境分開（一個月）", regime_split(RANKED, label))):
        cv = evaluate(cand, dM, label)
        p_cv = month_p((chosen["p"] - cv["y"]) ** 2 - (cv["p"] - cv["y"]) ** 2, cv["dates"])
        cv_ok = bool(p_cv >= 0.8 and cv["result"]["校準 ±5 點"])
        chk[key] = {**cv["result"], "P(較目前模型準)": p_cv, "通過": cv_ok}
        if cv_ok:
            chosen, build = cv, cand

    out["relative_label"] = label
    out["relative_name"] = NAMES[label]
    out["相對機率改用模型"] = bool(tx_ok or v1_ok)
    # 依機率分 5 組的平均超額報酬（2023 起樣本外；權證方向型名單用來調整股價分布的平均），標準誤以月份為單位
    bench = te["bench_taiex"] if label == "beat_taiex" else te["bench_pool"]
    ex = (te["ret"] - bench).to_numpy()
    p = chosen["p"]
    edges = np.quantile(p, [0, 0.2, 0.4, 0.6, 0.8, 1])
    bins = []
    for k in range(5):
        s_ = (p >= edges[k]) & (p <= edges[k + 1])
        monthly = pd.Series(ex[s_]).groupby(te["date"].to_numpy()[s_]).mean()
        bins.append([float(edges[k]), float(edges[k + 1]), float(ex[s_].mean()), float(monthly.std(ddof=1) / np.sqrt(len(monthly)))])
    rel = {**chosen["result"], "超額報酬依機率分組": bins, "模型": ("集成" if en_ok else "邏輯迴歸") + ("＋多空狀態" if sv_ok else ""),
           "標籤": NAMES[label]}

    # 絕對（會漲）：不變
    ab = evaluate(logit(RANKED, "up"), dM, "up")
    ab["result"]["採用校準"] = False  # 事先設定：絕對模型不變（不校準）
    chk["相對（跑贏大盤）"] = rel  # 頁面讀這個鍵（名稱沿用）
    pa = dmod.predict_raw(logit(RANKED, "up")(tr), Xof(te))
    ya = te["up"].to_numpy()
    chk["絕對（會漲）"] = {"AUC": float(roc_auc_score(ya, pa)), "Brier": float(np.mean((pa - ya) ** 2)), "訓練期比例": float(tr["up"].mean()),
                       "實際比例": float(ya.mean()), "校準": calib_bins(pa, ya)}

    # 2. 5／10 日
    out["horizons"] = {}
    for h in HORIZONS:
        dh = dataset(ctx, h)
        feats_h = RANKED + SHORT_EXTRA
        r = evaluate(logit(feats_h, "beat_taiex"), dh, "beat_taiex")
        ok = bool(r["result"]["P(比固定比例準)"] >= 0.8 and r["result"]["校準 ±5 點"])
        chk[f"2 {h} 日跑贏加權指數"] = {**r["result"], "通過": ok}
        rs = evaluate(logit(feats_h + STATE, "beat_taiex"), dh, "beat_taiex")
        p_hs = month_p((r["p"] - rs["y"]) ** 2 - (rs["p"] - rs["y"]) ** 2, rs["dates"])
        hs_ok = bool(ok and p_hs >= 0.8 and rs["result"]["校準 ±5 點"])
        chk[f"多空狀態（{h} 日）"] = {**rs["result"], "P(較目前模型準)": p_hs, "通過": hs_ok}
        if hs_ok:
            feats_h, r = feats_h + STATE, rs
        if ok:
            spec = live(logit(feats_h, "beat_taiex"), dh, "beat_taiex", r["use_cal"])
            out["horizons"][str(h)] = {**spec, "base": float(dh["beat_taiex"].mean()), "AUC": r["result"]["AUC"]}

    # 上線模型
    rel_spec = save_gbdt(live(build, dM, label, chosen["use_cal"]), [0])
    out["上線模型"] = {"relative": rel_spec, "absolute": logit(RANKED, "up")(dM)}
    out["檢驗"] = chk
    out["訓練期間"] = [str(dM["date"].min().date()), str(dM["date"].max().date())]
    out["trained_on"] = str(pd.Timestamp.today().date())
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    mh.record("個股方向模型", out["相對機率改用模型"], {"標籤": NAMES[label], "模型": rel["模型"], "AUC": rel["AUC"], "Brier": rel["Brier"],
                                               "多空狀態": {k: chk[k]["通過"] for k in chk if k.startswith("多空狀態")},
                                               "短期通過": list(out["horizons"]), "檢驗筆數": int(len(te))})
    for k, r in chk.items():
        flags = "、".join(f"{n} {r[n]}" for n in ("採用校準", "校準 ±5 點", "通過", "通過（v1 條件）") if n in r)
        extra = "".join(f"、{n} {r[n]:.0%}" for n in ("P(比固定比例準)", "P(較單一模型準)", "P(校準較準)") if n in r)
        print(f"== {k}：AUC {r['AUC']:.3f}、Brier {r['Brier']:.4f}{extra}｜{flags}")
        print("   校準：" + "、".join(f"{c['預測']:.0%}→{c['實際']:.0%}" for c in r["校準"]))
    print("   超額報酬依機率分組：" + "、".join(f"{a:.0%}–{b:.0%} → {e:+.2%}（±{se:.2%}）" for a, b, e, se in bins))
    print(f"採用：{NAMES[label]}、{rel['模型']}、校準 {chosen['use_cal']}；短期：{list(out['horizons']) or '無'}；已寫入 {OUT}")


if __name__ == "__main__":
    main()

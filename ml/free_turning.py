"""不花錢提高轉折預測（五項）：事先設定 docs/preregistration/free_turning_v1.md。

  ml/.venv/bin/python ml/free_turning.py      # 建資料、跑五項檢驗，結果寫入 data/free_turning.json

全部只用資料庫裡的免費資料與本機模型。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import model_history as mh  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning as st  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turning_points as tp  # noqa: E402
from returns import Returns  # noqa: E402

OUT = Path("data/free_turning.json")
CACHE = Path("data/free_turning_panel.pkl")
TRAIN0, SPLIT = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-01-01")
RNG = np.random.default_rng(20261202)
FLOWS = ["foreign_net_5", "foreign_net_20", "trust_net_5", "trust_net_20", "foreign_streak", "trust_streak", "margin_chg_5", "margin_chg_20",
         "short_chg_20", "sbl_chg_20", "rev_yoy", "rev_accel", "rev_days_since"]
BREADTH = ["b20", "b60", "b200", "bnl", "bnh", "adv10", "thrust", "bdd"]


# ---------------------------------------------------------------- 資料

def stock_daily(con, sid: str) -> pd.DataFrame | None:
    """2011-06 起的調整後價格與價量指標（MA200 需要暖身）。"""
    b = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = ? AND date >= '2011-06-01' AND close > 0 AND volume > 0 "
                    "ORDER BY date", con, params=(sid,), parse_dates=["date"]).set_index("date")
    if len(b) < 300:
        return None
    r = tp.adj_returns(con, sid).reindex(b.index).astype(float).fillna(0.0)
    b["close"] = ((1 + r).cumprod() * 100).astype(float)
    b["volume"] = b["volume"].astype(float)
    d = tp.indicators(b)
    d["r1"] = b["close"].pct_change()
    d["stock_id"] = sid
    pts = tp.zigzag(b["close"], 0.20)
    lab = tp.swing_labels(b["close"], pts)
    d["pos"], d["conf"] = lab["pos"], lab["conf"]
    # 時機標籤：距離 20% 波段的低點／高點不超過 5 個交易日（標籤在該轉折確認後才知道）
    k = np.arange(len(b))
    near_lo, near_hi = np.zeros(len(b)), np.zeros(len(b))
    conf_lo = pd.Series(pd.NaT, index=b.index)
    conf_hi = pd.Series(pd.NaT, index=b.index)
    for t, dt, _, cdt in pts:
        j = b.index.get_loc(dt)
        m = np.abs(k - j) <= 5
        if t == "L":
            near_lo[m] = 1
            conf_lo[m] = cdt
        else:
            near_hi[m] = 1
            conf_hi[m] = cdt
    d["near_lo"], d["near_hi"] = near_lo, near_hi
    # 多空狀態（依合理波動確認，同個股燈號）與離上一個轉折的距離（以 20 日合理波動計）
    c = b["close"]
    th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)
    state, vpts = st.zigzag_var(c, th)
    d["state"] = state
    last_px = pd.Series(np.nan, index=c.index)
    for _, _, px, cdt in vpts:
        last_px[cdt] = px
    d["dist"] = np.log(c / last_px.ffill()) / (d["sig"] * np.sqrt(20))
    # 大漲／大跌標籤：未來 20 個交易日內任一天收盤 ≥ +1.5 或 ≤ −1.5 個 20 日合理波動
    fmax = pd.concat([c.shift(-k) for k in range(1, 21)], axis=1).max(axis=1, skipna=False)
    fmin = pd.concat([c.shift(-k) for k in range(1, 21)], axis=1).min(axis=1, skipna=False)
    band = 1.5 * d["sig"] * np.sqrt(20)
    d["up20"] = ((fmax / c - 1) >= band).astype(float).where(fmax.notna())
    d["dn20"] = ((fmin / c - 1) <= -band).astype(float).where(fmin.notna())
    # 尚未確認的期間沒有標籤：用該股最後一個轉折的確認日之後即為未知
    last_conf = pts[-1][3] if pts else b.index[0]
    d["lab_known_until"] = last_conf
    d["conf_lo"], d["conf_hi"] = conf_lo, conf_hi
    return d


def build() -> pd.DataFrame:
    if CACHE.exists():
        return pd.read_pickle(CACHE)
    raw, _ = s1.load_panel()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    members = raw[["date", "stock_id", *FLOWS]].copy()
    parts = []
    for sid in sorted(raw["stock_id"].unique()):
        d = stock_daily(con, sid)
        if d is not None:
            parts.append(d.reset_index().rename(columns={"index": "date"}))
    con.close()
    allx = pd.concat(parts, ignore_index=True)
    x = members.merge(allx, on=["date", "stock_id"], how="inner")  # 只留面板成員的日子
    x.to_pickle(CACHE)
    return x


def forward(x: pd.DataFrame, raw_dates: np.ndarray, con, hs=(5, 20)) -> pd.DataFrame:
    """隔天開盤進、h 日後開盤出的含息報酬，與同期加權指數含息報酬。"""
    rt = Returns(con, sorted(x["stock_id"].unique()), raw_dates, start="2012-01-01")
    pos = {pd.Timestamp(d): i for i, d in enumerate(raw_dates)}
    i = x["date"].map(pos).to_numpy()
    j = x["stock_id"].map(rt.col).to_numpy()
    tro = st.taiex_open_tr(con)
    tro_arr = tro.reindex(pd.DatetimeIndex(raw_dates)).to_numpy()
    n = len(raw_dates)
    for h in hs:
        e, xx = i + 1, i + 1 + h
        ok = xx < n
        r = np.full(len(x), np.nan)
        b = np.full(len(x), np.nan)
        a_ = rt.adj_open[e[ok], j[ok]]
        z_ = rt.adj_open[xx[ok], j[ok]]
        brk = rt.disc_cum[xx[ok] + 1, j[ok]] - rt.disc_cum[e[ok] + 1, j[ok]] > 0
        rr = z_ / a_ - 1
        rr[(a_ <= 0) | brk] = np.nan
        r[ok] = rr
        b[ok] = tro_arr[xx[ok]] / tro_arr[e[ok]] - 1
        x[f"fret{h}"], x[f"fex{h}"] = r, r - b  # 名稱不能用 ret5／ret20：那是型態特徵（過去報酬），覆蓋掉會變成偷看未來
    return x


def breadth(x: pd.DataFrame) -> pd.DataFrame:
    g = x.groupby("date")
    br = pd.DataFrame({
        "b20": g["gap20"].apply(lambda s: (s > 0).mean()), "b60": g["gap60"].apply(lambda s: (s > 0).mean()),
        "b200": g["gap200"].apply(lambda s: (s > 0).mean()), "bnl": g["newlow"].mean(), "bnh": g["newhigh"].mean(),
        "adv": g["r1"].apply(lambda s: ((s > 0).sum() - (s < 0).sum()) / max(len(s), 1)), "bdd": g["dd60s"].median()})
    br["adv10"] = br["adv"].rolling(10).mean()
    br["thrust"] = br["b20"] - br["b20"].shift(10)
    return br[BREADTH]


def date_rank(x: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    return x.groupby("date")[cols].rank(pct=True).fillna(0.5) - 0.5


def fit_lr(X: pd.DataFrame, y: pd.Series) -> tuple:
    mu, sd = X.mean(), X.std().replace(0, 1)
    m = LogisticRegression(C=0.1, max_iter=3000).fit(((X - mu) / sd).fillna(0), y.astype(int))
    return m, mu, sd


def pred_lr(model: tuple, X: pd.DataFrame) -> np.ndarray:
    m, mu, sd = model
    return m.predict_proba(((X - mu) / sd).fillna(0))[:, 1]


def boot_mean(v: np.ndarray, n: int = 2000) -> float:
    v = v[~np.isnan(v)]
    if len(v) < 5:
        return float("nan")
    return float(np.mean([RNG.choice(v, len(v)).mean() > 0 for _ in range(n)]))


def boot_auc(y: np.ndarray, p: np.ndarray, groups: np.ndarray, n: int = 500) -> tuple[float, float]:
    """以月份為單位的 bootstrap P(AUC > 0.5)。"""
    auc = roc_auc_score(y, p)
    ug = np.unique(groups)
    by = {g: np.where(groups == g)[0] for g in ug}
    draws = []
    for _ in range(n):
        k = np.concatenate([by[g] for g in RNG.choice(ug, len(ug))])
        if len(set(y[k])) == 2:
            draws.append(roc_auc_score(y[k], p[k]))
    return float(auc), float(np.mean(np.array(draws) > 0.5))


# ---------------------------------------------------------------- 第 1 項與第 5 項（大盤）

def walk_forward_market(X: pd.DataFrame, y: pd.Series, start: int, oos: int, horizon: int = 20) -> tuple[pd.Series, pd.Series]:
    p, base = pd.Series(np.nan, index=X.index), pd.Series(np.nan, index=X.index)
    ok = X.notna().all(axis=1) & y.notna() & (X.index >= pd.Timestamp(f"{start}-01-01"))
    for year in range(oos, X.index.year.max() + 1):
        cut = pd.Timestamp(f"{year}-01-01")
        prior = X.index[X.index < cut]
        tr = ok & (X.index < cut) & (X.index <= prior[-1 - horizon])
        te = (X.index >= cut) & (X.index < pd.Timestamp(f"{year + 1}-01-01")) & X.notna().all(axis=1)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        m = fit_lr(X[tr], y[tr])
        p[te] = pred_lr(m, X[te])
        base[te] = y[tr].mean()
    return p, base


def item1_and_5(br: pd.DataFrame) -> dict:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, close FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date", con, parse_dates=["date"])
    con.close()
    c = tx.set_index("date")["close"]
    m, _, _ = mm.load(mm.DB, 10)
    W = m.reindex(c.index)[tp.WARN_FEATS]
    WB = W.join(br.reindex(c.index))
    y_dn = (tp.fwd_min(c, 20) <= -0.08).where(tp.fwd_min(c, 20).notna())
    y_up = (tp.fwd_max(c, 20) >= 0.08).where(tp.fwd_max(c, 20).notna())
    res, warn = {}, {}
    for name, y in (("轉空預警（20 日內跌 ≥ 8%）", y_dn), ("轉多預警（20 日內漲 ≥ 8%）", y_up)):
        p0, b0 = walk_forward_market(W, y, 2013, 2016)
        p1, b1 = walk_forward_market(WB, y, 2013, 2016)
        t = pd.DataFrame({"p0": p0, "p1": p1, "b": b0, "y": y}).dropna().iloc[::20]
        d = (t["p0"] - t["y"]) ** 2 - (t["p1"] - t["y"]) ** 2
        res[name] = {"期數": int(len(t)), "Brier 原本": float(((t["p0"] - t["y"]) ** 2).mean()), "Brier 加寬度": float(((t["p1"] - t["y"]) ** 2).mean()),
                     "P(加寬度較準)": fs.boot_p(d.to_numpy()), "P(加寬度比歷史頻率準)": fs.boot_p(((t["b"] - t["y"]) ** 2 - (t["p1"] - t["y"]) ** 2).to_numpy())}
        res[name]["採用寬度"] = bool(res[name]["P(加寬度較準)"] >= 0.8)
        warn[name] = (p1 if res[name]["採用寬度"] else p0, b1 if res[name]["採用寬度"] else b0)
    # 第 5 項：R3 ＋ 預警提早出場
    pts10, pts20 = tp.zigzag(c, 0.10), tp.zigzag(c, 0.20)
    r3 = pd.Series(tp.zigzag_state(c, pts10), index=c.index).astype(float)
    (pd_, bd_), (pu_, bu_) = warn.values()
    dn = (pd_ >= 2 * bd_).fillna(False).to_numpy()
    up = (pu_ >= 2 * bu_).fillna(False).to_numpy()
    e = r3.to_numpy().copy()
    e[(r3.to_numpy() > 0) & dn] = 0
    e[(r3.to_numpy() < 0) & up] = 0
    e = pd.Series(e, index=c.index)
    tx_r = tp.load()
    r50, r632 = tx_r[1], tx_r[2]
    tp.OOS = 2016
    out5 = {}
    for nm, s in (("R3", r3), ("R3＋預警提早出場", e)):
        out5[nm] = {"及格（10% 波段，2016 起）": tp.grade(s, c, tp.legs(pts10, "2016-01-01", "2100-01-01"))["及格率"],
                    "及格（20% 波段，2016 起）": tp.grade(s, c, tp.legs(pts20, "2016-01-01", "2100-01-01"))["及格率"],
                    "0050／00632R": tp.backtest(s, r50.reindex(c.index).fillna(0), r632.reindex(c.index).fillna(0), "2016-01-01", "2100-01-01"),
                    "0050／空手": tp.backtest(s.clip(lower=0), r50.reindex(c.index).fillna(0), r632.reindex(c.index).fillna(0), "2016-01-01", "2100-01-01")}
    out5["一直持有 0050"] = tp.backtest(pd.Series(1.0, index=c.index), r50.reindex(c.index).fillna(0), r632.reindex(c.index).fillna(0), "2016-01-01", "2100-01-01")
    a, b = out5["R3"], out5["R3＋預警提早出場"]
    out5["採用"] = bool((b["及格（10% 波段，2016 起）"] or 0) >= (a["及格（10% 波段，2016 起）"] or 0)
                      and (b["0050／00632R"]["Calmar"] or -9) > (a["0050／00632R"]["Calmar"] or -9))
    return {"第 1 項": res, "第 5 項": out5}


# ---------------------------------------------------------------- 第 2–4 項（個股）

def zone_model(x: pd.DataFrame) -> dict:
    lab = x[x["pos"].notna() & (x["date"] >= TRAIN0) & (x["date"] < SPLIT) & (x["conf"] < SPLIT)].dropna(subset=tp.PATTERN)
    out = {}
    for nm, y in (("low", lab["pos"] <= 0.2), ("high", lab["pos"] >= 0.8)):
        m = fit_lr(lab[tp.PATTERN], y)
        out[nm] = m
        out[f"q90_{nm}"] = float(np.quantile(pred_lr(m, lab[tp.PATTERN]), 0.9))
    return out


def lists_eval(t: pd.DataFrame, score: str, ex: str, step: str, top: int = 10) -> dict:
    """每個期間（月或每 5 日）取機率最高的 top 檔，看平均超額。"""
    if step == "M":
        firsts = t.groupby(t["date"].dt.to_period("M"))["date"].transform("min")
        tt = t[t["date"] == firsts]
    else:
        days = np.array(sorted(t["date"].unique()))
        keep = set(days[::5])
        tt = t[t["date"].isin(keep)]
    picks = tt.sort_values(score, ascending=False).groupby("date").head(top)
    per = picks.groupby("date")[ex].mean().dropna()
    allm = tt.groupby("date")[ex].mean().reindex(per.index)
    return {"期數": int(len(per)), "每期檔數": float(picks.groupby("date").size().mean()), "平均超額": float(per.mean()),
            "樣本其他平均": float(allm.mean()), "命中率": float((picks[ex] > 0).mean()), "可行機率": boot_mean(per.to_numpy()),
            "扣成本 0.3%": float(per.mean() - 0.003)}


def item2(x: pd.DataFrame, zm: dict, br: pd.DataFrame) -> dict:
    x = x.copy()
    x["p_low"] = pred_lr(zm["low"], x[tp.PATTERN].fillna(x[tp.PATTERN].median()))
    lowz = x[x["p_low"] >= zm["q90_low"]].copy()
    R = date_rank(x, FLOWS).loc[lowz.index]
    feats = pd.concat([R.add_prefix("rk_"), lowz[["z20", "dd60s", "vr5_20", "f_hold", "f_shrinkbreak"]],
                       br.reindex(lowz["date"])[["b20", "bnl", "thrust", "bdd"]].set_axis(lowz.index)], axis=1)
    y = (lowz["fex20"] > 0).where(lowz["fex20"].notna())
    tr = (lowz["date"] >= TRAIN0) & (lowz["date"] < SPLIT) & y.notna() & (lowz["date"] <= SPLIT - pd.Timedelta(days=35))
    te = (lowz["date"] >= SPLIT) & y.notna()
    m = fit_lr(feats[tr], y[tr])
    p = pred_lr(m, feats[te])
    auc, pa = boot_auc(y[te].astype(int).to_numpy(), p, lowz.loc[te, "date"].dt.to_period("M").astype(str).to_numpy())
    t = lowz.loc[te, ["date", "stock_id", "fex20"]].assign(p=p)
    q = t["p"] >= t.groupby("date")["p"].transform(lambda s: s.quantile(2 / 3))
    diff = (t[q].groupby("date")["fex20"].mean() - t[~q].groupby("date")["fex20"].mean()).dropna()
    lst = lists_eval(t, "p", "fex20", "M")
    out = {"低檔股票日（訓練／檢驗）": [int(tr.sum()), int(te.sum())], "AUC": auc, "P(AUC>0.5)": pa,
           "前三分之一 − 其他（月平均）": float(diff.mean()), "P(前三分之一較好)": boot_mean(diff.to_numpy()), "低檔轉強名單": lst,
           "係數": dict(zip(feats.columns, map(float, m[0].coef_[0])))}
    out["採用"] = bool(lst["平均超額"] > 0 and lst["可行機率"] >= 0.8)
    return out


def signal_grades(x: pd.DataFrame, p_lo: pd.Series, p_hi: pd.Series, q_lo: float, q_hi: float) -> tuple[list, int]:
    """每檔股票：依機率產生多空訊號，用使用者的及格標準評 2021 起的 20% 波段。"""
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    rows, nsw = [], 0
    tp.OOS = SPLIT.year
    for sid, g in x.assign(pl=p_lo, ph=p_hi).groupby("stock_id"):
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        c = b["close"]
        pts = tp.zigzag(c, 0.20)
        legs = tp.legs(pts, str(SPLIT.date()), "2100-01-01")
        if not legs:
            continue
        pl = g.set_index("date")["pl"].reindex(c.index).fillna(0).to_numpy()
        ph = g.set_index("date")["ph"].reindex(c.index).fillna(0).to_numpy()
        s = pd.Series(tp.hold_state((pl >= q_lo) & (pl / q_lo >= ph / q_hi), (ph >= q_hi) & (ph / q_hi > pl / q_lo)), index=c.index)
        nsw += int((s[s.index >= SPLIT].diff().fillna(0) != 0).sum())
        for r in tp.grade(s, c, legs)["各段"]:
            rows.append({"stock_id": sid, "start": r["start"], "pass": r["及格"]})
    con.close()
    return rows, nsw


def item3(x: pd.DataFrame, zm: dict) -> dict:
    xx = x.dropna(subset=tp.PATTERN + tp.VOLM).copy()
    R = date_rank(xx, FLOWS).add_prefix("rk_")
    F = pd.concat([xx[tp.PATTERN + tp.VOLM], R], axis=1)
    out, probs = {}, {}
    for nm, col, cc in (("低點", "near_lo", "conf_lo"), ("高點", "near_hi", "conf_hi")):
        known = xx["date"] <= xx["lab_known_until"]
        tr = known & (xx["date"] >= TRAIN0) & (xx["date"] < SPLIT) & ((xx[cc].isna()) | (xx[cc] < SPLIT))
        tr &= xx["date"] < SPLIT - pd.Timedelta(days=60)  # 標籤要等轉折確認，訓練期最後 60 天不用
        m = fit_lr(F[tr], xx.loc[tr, col])
        p = pd.Series(pred_lr(m, F), index=xx.index)
        q90 = float(p[tr].quantile(0.9))
        te = known & (xx["date"] >= SPLIT)
        auc, pa = boot_auc(xx.loc[te, col].astype(int).to_numpy(), p[te].to_numpy(), xx.loc[te, "date"].dt.to_period("M").astype(str).to_numpy())
        out[f"接近{nm} AUC"] = auc
        out[f"接近{nm} P(AUC>0.5)"] = pa
        probs[nm] = (p, q90)
    # 訊號的及格率：時機模型 vs 原本的位置模型 vs 隨機
    zl = pd.Series(pred_lr(zm["low"], xx[tp.PATTERN]), index=xx.index)
    zh = pd.Series(pred_lr(zm["high"], xx[tp.PATTERN]), index=xx.index)
    g_t, nsw = signal_grades(xx, probs["低點"][0], probs["高點"][0], probs["低點"][1], probs["高點"][1])
    g_z, _ = signal_grades(xx, zl, zh, zm["q90_low"], zm["q90_high"])
    a = pd.DataFrame(g_t).set_index(["stock_id", "start"])["pass"]
    b = pd.DataFrame(g_z).set_index(["stock_id", "start"])["pass"]
    j = a.to_frame("t").join(b.to_frame("z"), how="inner")
    d = (j["t"].astype(float) - j["z"].astype(float)).to_numpy()
    out.update({"波段數": int(len(j)), "及格率 時機模型": float(j["t"].mean()), "及格率 位置模型": float(j["z"].mean()),
                "P(時機模型較好)": boot_mean(d), "時機模型切換次數": nsw})
    out["採用"] = bool(out["及格率 時機模型"] > out["及格率 位置模型"] and out["P(時機模型較好)"] >= 0.8)
    return out


def item4(x: pd.DataFrame, br: pd.DataFrame) -> dict:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date", con,
                     parse_dates=["date"]).set_index("date")
    con.close()
    ti = tp.indicators(tx)
    vol20 = tx["close"].pct_change().rolling(20).std()
    hv = vol20.rolling(1250, min_periods=250).apply(lambda a: (a[:-1] < a[-1]).mean(), raw=True) >= 0.8
    mkt = pd.DataFrame({"m_z5": ti["z5"], "m_volreg": ti["volreg"], "m_hv": hv.astype(float)})
    xx = x.copy()
    xx["z1"] = xx["r1"] / xx["sig"]
    cand = xx[xx["z5"] <= -2].copy()
    F = pd.concat([cand[["z5", "z1", "volreg", "vr5_20", "f_hold", "f_shrinkbreak", "dd60s", "gap20"]],
                   mkt.reindex(cand["date"]).set_axis(cand.index), br.reindex(cand["date"])[["b20", "bnl"]].set_axis(cand.index)], axis=1)
    y = (cand["fex5"] > 0).where(cand["fex5"].notna())
    tr = (cand["date"] >= TRAIN0) & (cand["date"] < SPLIT - pd.Timedelta(days=10)) & y.notna()
    te = (cand["date"] >= SPLIT) & y.notna()
    m = fit_lr(F[tr], y[tr])
    p = pred_lr(m, F[te])
    auc, pa = boot_auc(y[te].astype(int).to_numpy(), p, cand.loc[te, "date"].dt.to_period("W").astype(str).to_numpy())
    t = cand.loc[te, ["date", "stock_id", "fex5"]].assign(p=p)
    lst = lists_eval(t, "p", "fex5", "W")
    # 上線模型：全部已知結果的大跌股票日（2016 起）
    allk = (cand["date"] >= TRAIN0) & y.notna()
    ml_ = fit_lr(F[allk], y[allk])
    live = {"features": list(F.columns), "coef": list(map(float, ml_[0].coef_[0])), "intercept": float(ml_[0].intercept_[0]),
            "mean": list(map(float, ml_[1])), "std": list(map(float, ml_[2])), "base": float(y[allk].mean())}
    out = {"上線模型": live, "短期大跌股票日（訓練／檢驗）": [int(tr.sum()), int(te.sum())], "大跌後 5 日平均超額（全部）": float(t["fex5"].mean()),
           "AUC": auc, "P(AUC>0.5)": pa, "短期反彈名單": lst, "係數": dict(zip(F.columns, map(float, m[0].coef_[0])))}
    out["採用"] = bool(lst["平均超額"] > 0 and lst["可行機率"] >= 0.8)
    return out


def main() -> None:
    import model_history as mh
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    if CACHE.exists() and "--if-stale" in sys.argv:
        CACHE.unlink()  # 每月重建資料
    x = build()
    raw, _ = s1.load_panel()
    raw_dates = np.array(sorted(raw["date"].unique()))
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    x = forward(x, raw_dates, con)
    con.close()
    br = breadth(x)
    print(f"資料：{len(x):,} 個股票日、{x['stock_id'].nunique()} 檔；寬度 {br.index.min().date()}～{br.index.max().date()}", flush=True)
    rep = {}
    rep.update(item1_and_5(br))
    print("第 1 項：" + json.dumps(rep["第 1 項"], ensure_ascii=False), flush=True)
    print("第 5 項：" + json.dumps({k: v for k, v in rep["第 5 項"].items()}, ensure_ascii=False, default=str), flush=True)
    zm = zone_model(x)
    rep["第 2 項"] = item2(x, zm, br)
    print("第 2 項：" + json.dumps({k: v for k, v in rep["第 2 項"].items() if k != "係數"}, ensure_ascii=False), flush=True)
    rep["第 3 項"] = item3(x, zm)
    print("第 3 項：" + json.dumps(rep["第 3 項"], ensure_ascii=False), flush=True)
    rep["第 4 項"] = item4(x, br)
    print("第 4 項：" + json.dumps({k: v for k, v in rep["第 4 項"].items() if k != "係數"}, ensure_ascii=False), flush=True)
    rep["trained_on"] = str(pd.Timestamp.today().date())
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1, default=str))
    mh.record("短期反彈模型", rep["第 4 項"]["採用"], {"可行機率": rep["第 4 項"]["短期反彈名單"]["可行機率"],
                                               "平均超額": rep["第 4 項"]["短期反彈名單"]["平均超額"]})
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

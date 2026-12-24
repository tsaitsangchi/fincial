"""拐點燈號（事先設定 docs/preregistration/turning_point_light.md，含修改 1–3）。

三個模組各自看市場，再一起決定拐點：
- 價量（心法一）：價量結構規則與型態模型，多方 0050、空方 00632R
- 乖離（心法二）：回檔／反彈壓力模型，決定要不要先等再進場
- 波動（心法三）：所有漲跌以當下水位的合理波動衡量

評分：使用者的及格標準（每個波段在谷底往上 20% 以內進場、山頂 80% 以上出場）。
主要檢驗 2012–2022（模型為樣本外），參考 2023 起。結果與今天的燈號寫入 data/turning_points.json。

用法：ml/.venv/bin/python ml/turning_points.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/turning_points.json")
# 大盤燈號：Rust 每晚算的 5 天機會和燈號（fincial market-next5，在這個程式之前跑；docs/preregistration/future_lights.md）
NEXT5_FILE = Path("data/market_next5.json")
# 之後 5 個交易日：平常的上漲比例從這天算起（大盤燈號卡片，使用者 2026-12-07 要求）
NEXT5_FROM = "2010-01-01"
OOS = 2012
PERIODS = {"2012–2022（主要檢驗）": ("2012-01-01", "2022-12-31"), "2023 起（參考）": ("2023-01-01", "2100-01-01")}
COST_UNIT = 0.001  # 部位每變動 1 個單位的成本（0050 → 00632R 為 2 個單位 = 0.2%）
INV_FEE = 0.01  # 00632R 上市前（2014-10）的模擬：0050 每日報酬的反向，每年扣 1%
WARN_FEATS = ["twii_vol_20", "twii_vol_ratio", "twii_drawdown_250", "twii_gap_ma200", "twii_gap_ma60", "twii_ret_20", "foreign_net_20",
              "margin_chg_20", "opt_pc_oi", "opt_pc_volume_5", "fut_basis", "vix", "vix_chg_5", "sox_ret_20", "usd_twd_chg_20"]
PATTERN = ["ret5", "ret20", "ret60", "gap20", "gap60", "gap200", "dd60", "ru60", "pos60", "vr5_20", "vr20_60", "vol20", "nd5",
           "newlow", "newhigh", "dsl20", "dsh20", "f_upvol", "f_hold", "f_downvol", "f_nohigh", "f_shrinkbreak"]
BIAS = ["z20", "z60", "gap20", "gap60", "vr5_20", "vr20_60", "vmom", "ret5", "ret20", "vol20", "f_upvol", "f_nohigh", "f_downvol", "f_hold"]
VOLM = ["z5", "z20m", "dd60s", "ru60s", "volreg", "sig"]
FLAG_NAMES = {"f_upvol": "價漲量增", "f_hold": "量縮不跌（之前有量縮價跌）", "f_downvol": "價跌量增", "f_nohigh": "量增不漲",
              "f_shrinkbreak": "量縮破底", "shrink_fall": "量縮價跌"}


# ---------------------------------------------------------------- 資料與指標

def adj_returns(con, sid: str) -> pd.Series:
    """含息、含分割調整的每日報酬。"""
    b = pd.read_sql("SELECT date, close FROM daily_bars WHERE stock_id = ? AND close > 0 ORDER BY date", con, params=(sid,),
                    parse_dates=["date"]).set_index("date")["close"]
    ev = pd.concat([pd.read_sql(f"SELECT date, before_price, reference_price FROM {t} WHERE stock_id = ?", con, params=(sid,))
                    for t in ("dividend_events", "corporate_actions")])
    ev["date"] = pd.to_datetime(ev["date"])
    ev = ev[(ev["before_price"] > 0) & (ev["reference_price"] > 0)]
    f = (ev["reference_price"] / ev["before_price"]).groupby(ev["date"]).prod()
    return (b / (b.shift(1) * f.reindex(b.index).fillna(1.0)) - 1).dropna()


def load():
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date", con,
                     parse_dates=["date"]).set_index("date")
    r50, r632 = adj_returns(con, "0050"), adj_returns(con, "00632R")
    con.close()
    r50 = r50.reindex(tx.index).fillna(0.0)
    sim = -r50 - INV_FEE / 252
    r632 = r632.reindex(tx.index).where(tx.index >= r632.index.min(), sim).fillna(0.0)
    return tx, r50, r632


def indicators(tx: pd.DataFrame) -> pd.DataFrame:
    c, v = tx["close"], tx["volume"].astype(float)
    d = pd.DataFrame(index=tx.index)
    r1 = c.pct_change()
    sig = r1.rolling(60).std()
    ma = {k: c.rolling(k).mean() for k in (20, 60, 120, 200)}
    slope20 = ma[20] - ma[20].shift(5)
    v5, v20, v60 = v.rolling(5).mean(), v.rolling(20).mean(), v.rolling(60).mean()
    shrink, expand = v5 < 0.8 * v20, v5 > 1.2 * v20
    newlow, newhigh = c < c.shift(1).rolling(20).min(), c > c.shift(1).rolling(20).max()
    min5, minp15 = c.rolling(5).min(), c.shift(5).rolling(15).min()
    max5, maxp15 = c.rolling(5).max(), c.shift(5).rolling(15).max()
    nd5, nu5 = (r1 < 0).astype(float).rolling(5).sum(), (r1 > 0).astype(float).rolling(5).sum()
    shrink_fall = shrink & newlow  # 量縮價跌：量縮而且創 20 日新低
    prior_fall = shrink_fall.astype(float).shift(5).rolling(15).max().fillna(0) > 0  # 之前 6–20 日內出現過
    d["close"], d["ma120"], d["ma200"], d["sig"] = c, ma[120], ma[200], sig
    d["f_upvol"] = (c > ma[20]) & (slope20 > 0) & expand
    d["f_downvol"] = (c < ma[20]) & (slope20 < 0) & expand
    d["f_hold"] = (c < ma[60]) & shrink & (nd5 >= 2) & (min5 > minp15) & prior_fall
    d["f_nohigh"] = (c > ma[60]) & expand & (nu5 >= 2) & (max5 <= maxp15)
    d["f_shrinkbreak"] = (newlow.astype(float).rolling(5).max() > 0) & shrink
    d["shrink_fall"] = shrink_fall
    # 型態（價量）
    d["ret5"], d["ret20"], d["ret60"] = c.pct_change(5), c.pct_change(20), c.pct_change(60)
    d["gap20"], d["gap60"], d["gap200"] = c / ma[20] - 1, c / ma[60] - 1, c / ma[200] - 1
    hi60, lo60 = c.rolling(60).max(), c.rolling(60).min()
    d["dd60"], d["ru60"], d["pos60"] = c / hi60 - 1, c / lo60 - 1, (c - lo60) / (hi60 - lo60)
    d["vr5_20"], d["vr20_60"], d["vmom"] = v5 / v20, v20 / v60, v5 / v5.shift(5)
    d["vol20"], d["nd5"] = r1.rolling(20).std(), nd5
    d["newlow"], d["newhigh"] = newlow.astype(float), newhigh.astype(float)
    d["dsl20"] = c.rolling(20).apply(lambda a: 19 - int(np.argmin(a)), raw=True)
    d["dsh20"] = c.rolling(20).apply(lambda a: 19 - int(np.argmax(a)), raw=True)
    # 乖離（以合理波動標準化）
    d["z20"], d["z60"] = d["gap20"] / (sig * np.sqrt(10)), d["gap60"] / (sig * np.sqrt(30))
    # 波動
    d["z5"], d["z20m"] = d["ret5"] / (sig * np.sqrt(5)), d["ret20"] / (sig * np.sqrt(20))
    d["dd60s"], d["ru60s"] = d["dd60"] / (sig * np.sqrt(20)), d["ru60"] / (sig * np.sqrt(20))
    d["volreg"] = d["vol20"] / sig
    for f in FLAG_NAMES:
        d[f] = d[f].astype(float)
    return d


def zigzag(c: pd.Series, th: float) -> list[tuple]:
    """轉折點 [(型別 H/L, 日期, 收盤, 確認日)]：從低點漲 ≥ th 記低點、從高點跌 ≥ th 記高點。"""
    pts, mode, ext, ext_d = [], "up", c.iloc[0], c.index[0]
    for dt, v in c.items():
        if mode == "up":
            if v > ext:
                ext, ext_d = v, dt
            elif v <= ext * (1 - th):
                pts.append(("H", ext_d, ext, dt))
                mode, ext, ext_d = "down", v, dt
        else:
            if v < ext:
                ext, ext_d = v, dt
            elif v >= ext * (1 + th):
                pts.append(("L", ext_d, ext, dt))
                mode, ext, ext_d = "up", v, dt
    return pts


def swing_labels(c: pd.Series, pts: list[tuple]) -> pd.DataFrame:
    """每天在所屬波段的位置（0 = 波段低點、1 = 高點）與該波段的確認日（訓練時只用已確認的波段）。"""
    pos = pd.Series(np.nan, index=c.index)
    conf = pd.Series(pd.NaT, index=c.index)
    for a, b in zip(pts[:-1], pts[1:]):
        lo, hi = (a[2], b[2]) if a[0] == "L" else (b[2], a[2])
        seg = (c.index >= a[1]) & (c.index <= b[1])
        pos[seg] = (c[seg] - lo) / (hi - lo)
        conf[seg] = b[3]
    return pd.DataFrame({"pos": pos, "conf": conf})


# ---------------------------------------------------------------- 模型（每年 walk-forward）

def walk_forward(X: pd.DataFrame, y: pd.Series, usable_until: pd.Series | None, horizon: int = 0, C: float = 0.1) -> tuple[pd.Series, pd.Series]:
    """OOS 機率（2012 起）與當時的歷史頻率。usable_until：該列標籤在何時之後才知道（波段確認日）；horizon：標籤用到未來幾天。"""
    p = pd.Series(np.nan, index=X.index)
    base = pd.Series(np.nan, index=X.index)
    ok = X.notna().all(axis=1) & y.notna()
    for year in range(OOS, X.index.year.max() + 1):
        cut = pd.Timestamp(f"{year}-01-01")
        tr = ok & (X.index < cut)
        if usable_until is not None:
            tr &= usable_until < cut
        if horizon:
            last = X.index[X.index < cut]
            tr &= X.index <= (last[-1 - horizon] if len(last) > horizon else last[0])
        te = (X.index >= cut) & (X.index < pd.Timestamp(f"{year + 1}-01-01")) & X.notna().all(axis=1)
        if tr.sum() < 200 or te.sum() == 0:
            continue
        mu, sd = X[tr].mean(), X[tr].std().replace(0, 1)
        m = LogisticRegression(C=C, max_iter=2000).fit((X[tr] - mu) / sd, y[tr].astype(int))
        p[te] = m.predict_proba((X[te] - mu) / sd)[:, 1]
        base[te] = y[tr].mean()
    return p, base


def fit_live(X: pd.DataFrame, y: pd.Series, mask: pd.Series, C: float = 0.1) -> dict:
    ok = mask & X.notna().all(axis=1) & y.notna()
    mu, sd = X[ok].mean(), X[ok].std().replace(0, 1)
    m = LogisticRegression(C=C, max_iter=2000).fit((X[ok] - mu) / sd, y[ok].astype(int))
    return {"features": list(X.columns), "coef": list(map(float, m.coef_[0])), "intercept": float(m.intercept_[0]),
            "mean": list(map(float, mu)), "std": list(map(float, sd)), "base": float(y[ok].mean())}


def apply_live(spec: dict, row: pd.Series) -> float:
    z = (row[spec["features"]].astype(float).to_numpy() - np.array(spec["mean"])) / np.array(spec["std"])
    return float(1 / (1 + np.exp(-(z @ np.array(spec["coef"]) + spec["intercept"]))))


# 還沒滿 h 天的是 NaN：還不知道結果，不能當成沒發生拿去訓練（2026-12-22 修正；和 crates/app/src/marketturn.rs 的 fwd_ext 相同）
def fwd_min(c: pd.Series, h: int) -> pd.Series:
    return pd.concat([c.shift(-k) for k in range(1, h + 1)], axis=1).min(axis=1, skipna=False) / c - 1


def fwd_max(c: pd.Series, h: int) -> pd.Series:
    return pd.concat([c.shift(-k) for k in range(1, h + 1)], axis=1).max(axis=1, skipna=False) / c - 1


# ---------------------------------------------------------------- 規則

def hold_state(bull: np.ndarray, bear: np.ndarray, init: int = 1) -> np.ndarray:
    s, cur = np.empty(len(bull)), init
    for i in range(len(bull)):
        if bull[i] and not bear[i]:
            cur = 1
        elif bear[i] and not bull[i]:
            cur = -1
        s[i] = cur
    return s


def zigzag_state(c: pd.Series, pts: list[tuple]) -> np.ndarray:
    s = pd.Series(np.nan, index=c.index)
    s.iloc[0] = 1
    for t, _, _, conf in pts:
        s[conf] = -1 if t == "H" else 1
    return s.ffill().to_numpy()


def bias_module(state: np.ndarray, p_pb: pd.Series, b_pb: pd.Series, p_rb: pd.Series, b_rb: pd.Series, wait: int = 10) -> np.ndarray:
    """乖離模組：確認層轉向時，若追價壓力 ≥ 2 倍歷史頻率，先空手，壓力降下來或等滿 wait 日再進場。"""
    pos, waited = np.empty(len(state)), 0
    cur = state[0]
    pos[0] = cur
    for i in range(1, len(state)):
        want = state[i]
        if want != state[i - 1]:
            waited = 0
        if pos[i - 1] == want:
            pos[i] = want
            continue
        press = p_pb.iloc[i] >= 2 * b_pb.iloc[i] if want == 1 else p_rb.iloc[i] >= 2 * b_rb.iloc[i]
        if press and waited < wait and not np.isnan(p_pb.iloc[i]):
            pos[i], waited = 0, waited + 1
        else:
            pos[i], waited = want, 0
    return pos


# ---------------------------------------------------------------- 評分

def legs(pts: list[tuple], lo: str, hi: str) -> list[tuple]:
    """起點落在期間內的波段 (起點, 終點, 下一個轉折或 None)。"""
    out = []
    for i, (a, b) in enumerate(zip(pts[:-1], pts[1:])):
        if pd.Timestamp(lo) <= a[1] <= pd.Timestamp(hi):
            out.append((a, b, pts[i + 2] if i + 2 < len(pts) else None))
    return out


def grade(pos: pd.Series, c: pd.Series, leg_list: list[tuple]) -> dict:
    """使用者的及格標準：上漲段在低檔 20% 內進場、80% 以上出場；下跌段在高檔 80% 以上轉空、20% 以內回補。"""
    rows = []
    first = pos.index[pos.index >= pd.Timestamp(f"{OOS}-01-01")][0]  # 檢驗從 2012 年第一個交易日開始（之前模型沒有預測）
    for a, b, nxt in leg_list:
        up = a[0] == "L"
        lo, hi = (a[2], b[2]) if up else (b[2], a[2])
        want = 1 if up else -1
        s = pos
        start, end = a[1], b[1]
        if s.get(start, 0) == want:  # 起點前就已經在這一邊：用最近一次轉進來的價位
            prior = s[:start]
            chg = prior[prior != want]
            entry = prior.index[prior.index > chg.index[-1]][0] if len(chg) else prior.index[0]
            entry = max(entry, first)
        else:
            after = s[(s.index > start) & (s.index <= end)]
            hit = after[after == want]
            entry = hit.index[0] if len(hit) else None
        if entry is None:
            rows.append({"start": str(start.date()), "end": str(end.date()), "方向": "上漲" if up else "下跌", "進場位置": None, "出場位置": None,
                         "及格": False})
            continue
        later = s[s.index > entry]
        out_ = later[later != want]
        exit_ = out_.index[0] if len(out_) else None
        if exit_ is not None and nxt is not None and exit_ > nxt[1]:
            exit_late = True  # 沒在下一段結束前出場：整段反向都吃到了，出場不及格
        else:
            exit_late = False
        pe = (c[entry] - lo) / (hi - lo)
        px = (c[exit_] - lo) / (hi - lo) if exit_ is not None else None
        ok_e = pe <= 0.2 if up else pe >= 0.8
        ok_x = px is not None and not exit_late and (px >= 0.8 if up else px <= 0.2)
        rows.append({"start": str(start.date()), "end": str(end.date()), "方向": "上漲" if up else "下跌", "進場日": str(entry.date()),
                     "進場位置": float(pe), "出場日": str(exit_.date()) if exit_ is not None else None,
                     "出場位置": None if px is None else float(px), "進場及格": bool(ok_e), "出場及格": bool(ok_x), "及格": bool(ok_e and ok_x)})
    n = len(rows)
    return {"段數": n, "及格率": float(np.mean([r["及格"] for r in rows])) if n else None,
            "進場及格率": float(np.mean([r.get("進場及格", False) for r in rows])) if n else None,
            "出場及格率": float(np.mean([r.get("出場及格", False) for r in rows])) if n else None, "各段": rows}


def backtest(pos: pd.Series, r50: pd.Series, r632: pd.Series, lo: str, hi: str) -> dict:
    """部位 +1 = 0050、−1 = 00632R、0 = 空手；今天收盤判斷、明天收盤成交。"""
    p = pos.shift(1).fillna(pos.iloc[0])
    ret = np.where(p > 0, r50 * p, np.where(p < 0, r632 * (-p), 0.0))
    cost = pos.diff().abs().shift(1).fillna(0) * COST_UNIT
    net = pd.Series(ret, index=pos.index) - cost
    sel = (net.index >= pd.Timestamp(lo)) & (net.index <= pd.Timestamp(hi))
    net, bh, pp = net[sel], r50[sel], p[sel]
    eq = (1 + net).cumprod()
    yrs = (eq.index[-1] - eq.index[0]).days / 365.25
    ann = float(eq.iloc[-1] ** (1 / yrs) - 1)
    mdd = float((eq / eq.cummax() - 1).min())
    expo = float(pp.mean())
    m = (1 + net).groupby(net.index.to_period("M")).prod() - 1
    mb = (1 + bh).groupby(bh.index.to_period("M")).prod() - 1
    return {"年化": ann, "最大回撤": mdd, "Calmar": ann / abs(mdd) if mdd < 0 else None, "平均淨部位": expo,
            "每年切換": float((pos[sel].diff().fillna(0) != 0).sum() / yrs), "擇時可行機率": fs.boot_p((m - expo * mb).to_numpy())}


# ---------------------------------------------------------------- 主程式

def main() -> None:
    tx, r50, r632 = load()
    c = tx["close"]
    d = indicators(tx)
    pts10, pts20 = zigzag(c, 0.10), zigzag(c, 0.20)
    lab = swing_labels(c, pts10)
    y_low, y_high = (lab["pos"] <= 0.2).where(lab["pos"].notna()), (lab["pos"] >= 0.8).where(lab["pos"].notna())

    # 預警（第 2 層）：市場特徵
    m, _, _ = mm.load(mm.DB, 10)
    W = m.reindex(c.index)[WARN_FEATS]
    y_dn = (fwd_min(c, 20) <= -0.08).where(fwd_min(c, 20).notna())
    y_up = (fwd_max(c, 20) >= 0.08).where(fwd_max(c, 20).notna())
    warn = {}
    for name, y in (("轉空預警（20 日內跌 ≥ 8%）", y_dn), ("轉多預警（20 日內漲 ≥ 8%）", y_up)):
        p, base = walk_forward(W, y, None, horizon=20)
        t = pd.DataFrame({"p": p, "b": base, "y": y}).dropna().iloc[::20]
        diff = (t["b"] - t["y"]) ** 2 - (t["p"] - t["y"]) ** 2
        warn[name] = {"p": p, "base": base, "可行機率": fs.boot_p(diff.to_numpy()), "期數": int(len(t)), "實際比例": float(t["y"].mean())}
        warn[name]["通過"] = bool(warn[name]["可行機率"] >= 0.8)

    # 乖離模組（心法二）：回檔／反彈壓力
    y_pb = (fwd_min(c, 10) <= -0.03).where(fwd_min(c, 10).notna())
    y_rb = (fwd_max(c, 10) >= 0.03).where(fwd_max(c, 10).notna())
    p_pb, b_pb = walk_forward(d[BIAS], y_pb, None, horizon=10)
    p_rb, b_rb = walk_forward(d[BIAS], y_rb, None, horizon=10)

    # 型態模型（R5）與三模組會議（R6）
    feats6 = list(dict.fromkeys(PATTERN + BIAS + VOLM))
    p5l, _ = walk_forward(d[PATTERN], y_low, lab["conf"])
    p5h, _ = walk_forward(d[PATTERN], y_high, lab["conf"])
    p6l, _ = walk_forward(d[feats6], y_low, lab["conf"])
    p6h, _ = walk_forward(d[feats6], y_high, lab["conf"])

    def model_state(pl, ph):
        pl, ph = pl.fillna(0).to_numpy(), ph.fillna(0).to_numpy()
        return hold_state((pl >= 0.5) & (pl > ph), (ph >= 0.5) & (ph > pl))

    z5, dd60s, ru60s = d["z5"].fillna(0).to_numpy(), d["dd60s"].fillna(0).to_numpy(), d["ru60s"].fillna(0).to_numpy()
    f = {k: d[k].fillna(0).to_numpy() > 0 for k in FLAG_NAMES}
    rules = {
        "R1 200 日均線": np.where(c > d["ma200"].fillna(-np.inf), 1, -1),
        "R2 120 日均線": np.where(c > d["ma120"].fillna(-np.inf), 1, -1),
        "R3 漲跌 10% 轉折": zigzag_state(c, pts10),
        "R4 價量結構": hold_state(f["f_upvol"] | f["f_hold"], f["f_downvol"] | f["f_nohigh"]),
        "R4v 價量＋合理波動": hold_state((f["f_upvol"] & (z5 >= 1)) | (f["f_hold"] & (dd60s <= -1)),
                                    (f["f_downvol"] & (z5 <= -1)) | (f["f_nohigh"] & (ru60s >= 1))),
        "R5 價量型態模型": model_state(p5l, p5h),
        "R6 三模組會議": model_state(p6l, p6h),
    }
    rules = {k: pd.Series(v, index=c.index).astype(float) for k, v in rules.items()}
    oos = c.index >= pd.Timestamp(f"{OOS}-01-01")

    def evaluate(pos: pd.Series) -> dict:
        r = {}
        for pname, (lo, hi) in PERIODS.items():
            r[pname] = {"及格（20% 波段）": grade(pos, c, legs(pts20, lo, hi)), "及格（10% 波段）": grade(pos, c, legs(pts10, lo, hi)),
                        "0050／00632R": backtest(pos, r50, r632, lo, hi), "空方空手": backtest(pos.clip(lower=0), r50, r632, lo, hi)}
        return r

    res = {"一直持有 0050": {p: backtest(pd.Series(1.0, index=c.index), r50, r632, lo, hi) for p, (lo, hi) in PERIODS.items()}}
    ev = {k: evaluate(v) for k, v in rules.items()}
    key = "2012–2022（主要檢驗）"
    score = lambda k: (ev[k][key]["及格（20% 波段）"]["及格率"] or 0, ev[k][key]["0050／00632R"]["Calmar"] or -9)  # noqa: E731
    chosen = max(rules, key=score)
    # 乖離模組
    with_bias = pd.Series(bias_module(rules[chosen].to_numpy(), p_pb, b_pb, p_rb, b_rb), index=c.index)
    ev_bias = evaluate(with_bias)
    use_bias = (ev_bias[key]["及格（20% 波段）"]["及格率"] or 0, ev_bias[key]["0050／00632R"]["Calmar"] or -9) > score(chosen)
    final = with_bias if use_bias else rules[chosen]
    ev_final = ev_bias if use_bias else ev[chosen]
    bh = res["一直持有 0050"][key]
    fb = ev_final[key]["0050／00632R"]
    show = bool(fb["最大回撤"] >= 0.7 * bh["最大回撤"] and fb["擇時可行機率"] >= 0.6)

    # 燈號（最後一天）
    warn_ok = {k: v["通過"] for k, v in warn.items()}
    dn_name, up_name = list(warn)
    last = c.index[-1]
    # 上線用：全部資料訓練的模型（預警、乖離、型態、會議），算今天的機率
    live = {}
    fin_conf = lab["conf"].notna() & (lab["conf"] <= last)
    live["轉空預警"] = fit_live(W, y_dn, pd.Series(True, index=c.index))
    live["轉多預警"] = fit_live(W, y_up, pd.Series(True, index=c.index))
    live["回檔壓力"] = fit_live(d[BIAS], y_pb, pd.Series(True, index=c.index))
    live["反彈壓力"] = fit_live(d[BIAS], y_rb, pd.Series(True, index=c.index))
    live["型態低檔"] = fit_live(d[PATTERN], y_low, fin_conf)
    live["型態高檔"] = fit_live(d[PATTERN], y_high, fin_conf)
    live["會議低檔"] = fit_live(d[feats6], y_low, fin_conf)
    live["會議高檔"] = fit_live(d[feats6], y_high, fin_conf)
    roww = W.ffill().iloc[-1]
    rowd = d.ffill().iloc[-1]
    today = {"轉空預警": apply_live(live["轉空預警"], roww), "轉多預警": apply_live(live["轉多預警"], roww),
             "回檔壓力": apply_live(live["回檔壓力"], rowd), "反彈壓力": apply_live(live["反彈壓力"], rowd),
             "型態低檔": apply_live(live["型態低檔"], rowd), "型態高檔": apply_live(live["型態高檔"], rowd),
             "會議低檔": apply_live(live["會議低檔"], rowd), "會議高檔": apply_live(live["會議高檔"], rowd)}
    state_today = int(final.iloc[-1])
    rule_states = {k: int(v.iloc[-1]) for k, v in rules.items()}
    dn = warn_ok[dn_name] and today["轉空預警"] >= 2 * live["轉空預警"]["base"]
    upw = warn_ok[up_name] and today["轉多預警"] >= 2 * live["轉多預警"]["base"]
    base_state = int(rules[chosen].iloc[-1])
    # 原本的燈號（趨勢＋預警）：2026-12-08 起不當燈號顯示，只留給實際結果檢討（照趨勢規則持有）參考
    trend_light = ("綠燈" if not dn else "黃燈") if base_state == 1 else ("紅燈" if not upw else "藍燈")
    # 燈號只說未來的機會（使用者 2026-12-08 要求；docs/preregistration/future_lights.md）：之後 5 個交易日漲、跌超過 2% 的機會
    # 和平常比，由 Rust 算好（market_next5.json），這裡只讀。算不出來時沒有燈號，不退回趨勢的燈號
    n5 = json.loads(NEXT5_FILE.read_text()) if NEXT5_FILE.exists() else {}
    light, light_as_of = n5.get("light") or None, n5.get("as_of")
    # 上線後自動校正（docs/preregistration/live_calibration.md）：燈號的預警門檻照原本的數字判斷（上面的 dn、upw，
    # 規則是用原本的數字驗證的）；頁面和預測對帳的兩個機會用調整後的，調整前的存在 today_raw（有調整的日子才有）
    import live_calibration as lc
    cal = lc.load()
    warn_raw = {k: today[k] for k in ("轉空預警", "轉多預警")}
    today["轉空預警"] = cal.adjust("大盤 20 日內跌 ≥ 8%", today["轉空預警"])
    today["轉多預警"] = cal.adjust("大盤 20 日內漲 ≥ 8%", today["轉多預警"])
    sw = final.diff().fillna(0)
    switches = [{"date": str(dt.date()), "to": int(final[dt]), "close": float(c[dt])} for dt in final.index[sw != 0][-8:]]
    last20 = pts20[-1]
    cur_ext = c[c.index > last20[1]]
    swing = {"上一個 20% 轉折": {"型別": "高點" if last20[0] == "H" else "低點", "日期": str(last20[1].date()), "指數": float(last20[2]),
                                "確認日": str(last20[3].date())},
             "之後極值": {"日期": str((cur_ext.idxmin() if last20[0] == "H" else cur_ext.idxmax()).date()),
                        "指數": float(cur_ext.min() if last20[0] == "H" else cur_ext.max())} if len(cur_ext) else None,
             "最新": float(c.iloc[-1])}
    # 極值之後的反向極值：下跌波段是最低點之後的最高收盤（反彈高點），上漲波段是最高點之後的最低收盤（拉回低點）。
    # 頁面的「現在的位置」用來說明現在的價格是怎麼來的，例如反彈到高點之後又跌回來（使用者 2026-12-08 要求）
    if len(cur_ext):
        ext_i = cur_ext.idxmin() if last20[0] == "H" else cur_ext.idxmax()
        after_ext = cur_ext[cur_ext.index > ext_i]
        if len(after_ext):
            rev_i = after_ext.idxmax() if last20[0] == "H" else after_ext.idxmin()
            swing["反向極值"] = {"日期": str(rev_i.date()), "指數": float(after_ext[rev_i]),
                             "之後交易日數": int((after_ext.index > rev_i).sum())}
    # 未來 20 個交易日內碰到確認價位的機率（docs/preregistration/turn_probability.md；隨機漫步，用風險模型的大盤漲跌幅度預測）
    from scipy.stats import norm
    rc = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    mv = rc.execute("SELECT value FROM risk_predictions WHERE scope = 'market' AND metric = 'pred_vol_20' ORDER BY date DESC, model_version LIMIT 1").fetchone()
    rc.close()

    def hit(confirm: float, h: int = 20) -> float | None:
        """h 個交易日內碰到 confirm 的機會（隨機漫步）。"""
        if not (mv and mv[0]):
            return None
        g = abs(np.log(confirm / float(c.iloc[-1])))
        return float(np.clip(2 * (1 - norm.cdf(g / (mv[0] * np.sqrt(h / 252)))), 0, 1))

    if swing["之後極值"]:
        e = swing["之後極值"]["指數"]
        swing["確認反轉的價位（20%）"] = float(e * 1.2) if last20[0] == "H" else float(e * 0.8)
        chk = Path("data/turn_probability_check.json")
        judged = json.loads(chk.read_text()).get("market", {}).get("turn", {}) if chk.exists() else {}
        if hit(swing["確認反轉的價位（20%）"]) is not None:
            swing["一個月內確認反轉的機率"] = hit(swing["確認反轉的價位（20%）"])
            swing["機率的驗證"] = judged.get("判定", "僅供參考")
    # 燈號（漲跌 10% 轉折）現在的位置、轉向的價位與一個月內轉向的機會（沒有驗證過，僅供參考）。
    # 個股燈號頁的 0050、00631L、00632R 跟著它換算成各自的價格（ml/stock_turning.py；使用者 2026-12-03 選擇）
    light_pos = None
    if chosen == "R3 漲跌 10% 轉折" and pts10:
        lp = pts10[-1]
        after = c[c.index > lp[1]]
        if len(after):
            ext_d = after.idxmin() if lp[0] == "H" else after.idxmax()
            ext_v = float(after[ext_d])
            light_pos = {"from_high": lp[0] == "H", "threshold": 0.10,
                         "pivot_date": str(lp[1].date()), "pivot": float(lp[2]),
                         "confirmed_date": str(lp[3].date()), "confirmed": float(c[lp[3]]),
                         "ext_date": str(ext_d.date()), "ext": ext_v, "latest": float(c.iloc[-1]),
                         "confirm": ext_v * (1.1 if lp[0] == "H" else 0.9)}
            # 極值之後的反向極值（反彈高點或拉回低點），頁面「現在的位置」用（使用者 2026-12-08 要求）
            after_e = after[after.index > ext_d]
            if len(after_e):
                rd = after_e.idxmax() if lp[0] == "H" else after_e.idxmin()
                light_pos.update({"ret_date": str(rd.date()), "ret": float(after_e[rd]), "ret_days": int((after_e.index > rd).sum())})
            # turn5：5 個交易日內（一週；個股燈號頁跟著大盤燈號走的 ETF 用，docs/preregistration/turn_week.md）
            light_pos.update({"turn": hit(light_pos["confirm"]), "turn5": hit(light_pos["confirm"], 5), "turn_label": "僅供參考"})
    flags_today = {FLAG_NAMES[k]: bool(d[k].iloc[-1] > 0) for k in FLAG_NAMES}
    # 之後 5 個交易日比當天高的平常比例。測過 7 種方法都沒有比它準（docs/preregistration/market_direction_5d.md、
    # market_rebound_5d.md），所以卡片只講平常的比例
    ahead5 = c.shift(-5)
    up5 = (ahead5 > c)[(c.index >= NEXT5_FROM) & ahead5.notna()]
    next5 = {"up_rate": float(up5.mean()), "since": str(up5.index[0].date()), "days": int(len(up5))}
    out = {
        "as_of": str(last.date()),
        "light": light, "light_as_of": light_as_of, "light_rule": "future_5d",
        "light_chances": {k: n5[k] for k in ("up", "down", "base_up", "base_down") if k in n5} or None,
        "trend_light": trend_light, "state": state_today, "base_state": base_state, "rule": chosen, "bias_module": bool(use_bias),
        "holding": {1: "0050", -1: "00632R", 0: "空手（乖離模組等待中）"}[state_today],
        "today": today, **({"today_raw": warn_raw} if cal.active else {}),
        "bases": {k: live[k]["base"] for k in live}, "warn_ok": warn_ok, "rule_states": rule_states,
        "flags": flags_today, "z20": float(d["z20"].iloc[-1]), "sig_daily": float(d["sig"].iloc[-1]),
        "reasonable_move": {"1 日": float(d["sig"].iloc[-1] * c.iloc[-1]), "5 日": float(d["sig"].iloc[-1] * np.sqrt(5) * c.iloc[-1]),
                            "20 日": float(d["sig"].iloc[-1] * np.sqrt(20) * c.iloc[-1])},
        "swing": swing, "switches": switches, "light_position": light_pos, "next5": next5,
        "warnings": {k: {kk: v[kk] for kk in ("可行機率", "期數", "實際比例", "通過")} for k, v in warn.items()},
        "evaluation": {"一直持有 0050": res["一直持有 0050"], **{k: ev[k] for k in rules}, f"{chosen}＋乖離模組": ev_bias},
        "show_history": show,
        "turning_points_20": [{"型別": "高點" if t == "H" else "低點", "日期": str(dt.date()), "指數": float(v)} for t, dt, v, _ in pts20[-12:]],
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    # 預測對帳：記錄今天的兩個預警機率（20 個交易日後對答案）
    import prediction_ledger as pl
    wcon = sqlite3.connect(s1.DB, timeout=120)
    raw_of = lambda k: warn_raw[k] if cal.active else None  # noqa: E731  自動校正之前的數字
    pl.record_rows(wcon, [(str(last.date()), "大盤 20 日內跌 ≥ 8%", "TAIEX", 20, today["轉空預警"], live["轉空預警"]["base"], raw_of("轉空預警")),
                          (str(last.date()), "大盤 20 日內漲 ≥ 8%", "TAIEX", 20, today["轉多預警"], live["轉多預警"]["base"], raw_of("轉多預警"))])
    # 實際結果檢討：記下今天的燈號與持有（docs/preregistration/live_review.md）；燈號是別天的（5 天機會那一步失敗）就不記
    if light and light_as_of == str(last.date()):
        pl.record_lights(wcon, [(str(last.date()), "TAIEX", light, state_today, out["holding"])])
    wcon.close()

    # 摘要
    print(f"預警：" + "；".join(f"{k} 可行 {v['可行機率']:.0%}（{v['期數']} 期，實際 {v['實際比例']:.0%}）{'通過' if v['通過'] else '未通過'}"
                                for k, v in warn.items()))
    for pname in PERIODS:
        b = res["一直持有 0050"][pname]
        print(f"== {pname}｜一直持有 0050：年化 {b['年化']:+.1%}、最大回撤 {b['最大回撤']:.0%}")
        for k in [*rules, f"{chosen}＋乖離模組"]:
            r = (ev_bias if k.endswith("乖離模組") else ev[k])[pname]
            g20, g10, bt, bc = r["及格（20% 波段）"], r["及格（10% 波段）"], r["0050／00632R"], r["空方空手"]
            pr = lambda g: "—" if g["及格率"] is None else f"{g['及格率']:.0%}（{g['段數']} 段；進 {g['進場及格率']:.0%}、出 {g['出場及格率']:.0%}）"  # noqa: E731
            print(f"  {k:<16} 及格 20%：{pr(g20)}｜10%：{pr(g10)}｜0050/00632R 年化 {bt['年化']:+.1%}、回撤 {bt['最大回撤']:.0%}、"
                  f"擇時 {bt['擇時可行機率']:.0%}、切換 {bt['每年切換']:.1f}｜空方空手 年化 {bc['年化']:+.1%}、回撤 {bc['最大回撤']:.0%}")
    print(f"選擇：{chosen}；乖離模組：{'採用' if use_bias else '不採用'}；歷史結果條件：{'通過' if show else '未通過'}")
    print(f"今天（{last.date()}）：燈號 {light}（{light_as_of}）｜趨勢規則 {trend_light}｜持有 {out['holding']}｜各規則 {rule_states}｜今日機率 " + "、".join(f"{k} {v:.0%}" for k, v in today.items()))
    print(f"型態旗標：{[k for k, v in flags_today.items() if v]}；z20 {out['z20']:+.2f}；合理波動 1 日 {out['reasonable_move']['1 日']:.0f} 點、"
          f"5 日 {out['reasonable_move']['5 日']:.0f} 點；{swing}")


if __name__ == "__main__":
    main()

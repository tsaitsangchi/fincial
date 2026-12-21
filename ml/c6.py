"""C6 的特徵與分數（事先設定 docs/preregistration/c6_revenue_industry.md）：營收特徵細化 ＋ 產業中立排名。

由 ml/c6_check.py（歷史檢驗）與 ml/paper_trade.py（紙上交易）共用。
"""

import sqlite3

import numpy as np
import pandas as pd

REV_MAX_GAP_DAYS = 75
MIN_GROUP = 5
SMALL = "小產業"
DROP = {"電子工業", "其他", "所有證券", "創新板股票", "創新版股票", "ETF", "上櫃ETF", "上櫃指數股票型基金(ETF)", "ETN",
        "指數投資證券(ETN)", "存託憑證", "受益證券", "Index", "大盤"}
SAME = {"數位雲端類": "數位雲端", "居家生活類": "居家生活", "綠能環保類": "綠能環保", "運動休閒類": "運動休閒",
        "電子通路類": "電子通路業", "其他電子類": "其他電子業", "金融業": "金融保險", "農業科技業": "農業科技",
        "化學生技醫療": "生技醫療業", "觀光事業": "觀光餐旅"}
REVENUE = ("rev_yoy_3m", "rev_high_12", "rev_accel")


def industries(con: sqlite3.Connection) -> dict[str, str]:
    """股票 → 產業（去掉籠統標籤、合併同義標籤；多個產業時取全市場家數最少的）。"""
    d = pd.read_sql("SELECT stock_id, industry FROM security_industries", con)
    d["industry"] = d["industry"].map(lambda s: SAME.get(s, s))
    d = d[~d["industry"].isin(DROP)].drop_duplicates()
    size = d.groupby("industry")["stock_id"].nunique()
    d["n"] = d["industry"].map(size)
    d = d.sort_values(["stock_id", "n", "industry"]).drop_duplicates("stock_id")
    return dict(zip(d["stock_id"], d["industry"]))


def revenue_high(con: sqlite3.Connection) -> pd.DataFrame:
    """每個月營收的 rev_high_12 = 當月營收 ÷ 前 11 個月最大值，附公布日。"""
    r = pd.read_sql("SELECT stock_id, year, month, revenue, published FROM monthly_revenue WHERE revenue > 0", con)
    r["m"] = r["year"] * 12 + r["month"] - 1
    out = []
    for sid, g in r.groupby("stock_id"):
        g = g.set_index("m").sort_index()
        full = g["revenue"].reindex(range(g.index.min(), g.index.max() + 1))
        prior = full.shift(1).rolling(11, min_periods=11).max()
        v = (full / prior).reindex(g.index)
        out.append(pd.DataFrame({"stock_id": sid, "published": pd.to_datetime(g["published"]), "rev_high_12": v.to_numpy()}))
    # 穩定排序（2026-12-21 起）：同一天公布的照原本的順序（同一檔是月份由舊到新），下面的 keep="last" 才一定是最新月份；
    # numpy 的 quicksort 遇到同一天時順序不固定，Rust 版（crates/app/src/paper）照抄不了
    t = pd.concat(out).dropna().sort_values(["published"], kind="stable")
    return t.drop_duplicates(["stock_id", "published"], keep="last")  # 同日公布多個月份時取最後一筆（最新月份）


def high_asof(high: pd.DataFrame, date: pd.Timestamp, ids) -> pd.Series:
    h = high[(high["published"] <= date) & (high["published"] > date - pd.Timedelta(days=REV_MAX_GAP_DAYS))]
    h = h[h["stock_id"].isin(set(ids))].drop_duplicates("stock_id", keep="last")
    return h.set_index("stock_id")["rev_high_12"]


def _rank(x: pd.DataFrame, f: str, group: pd.Series | None) -> np.ndarray:
    v = x[f] if f in x else pd.Series(np.nan, index=x.index)
    r = v.groupby(group).rank(pct=True) if group is not None else v.rank(pct=True)
    return r.fillna(0.5).to_numpy()


def groups(x: pd.DataFrame, ind: dict[str, str]) -> pd.Series:
    g = x["stock_id"].map(ind).fillna("其他")
    n = g.map(g.value_counts())
    return g.where(n >= MIN_GROUP, SMALL)


def score(x: pd.DataFrame, ind: dict[str, str] | None, refined: bool) -> np.ndarray:
    """C6（refined＋ind）、C6a（refined、ind=None）、C6b（只有 ind）的分數。x 需含所需欄位。"""
    g = groups(x, ind) if ind is not None else None
    rev = np.mean([_rank(x, f, g) for f in REVENUE], axis=0) if refined else _rank(x, "rev_yoy", g)
    return 0.5 * rev + 0.5 * _rank(x, "foreign_ratio_chg_60", g)

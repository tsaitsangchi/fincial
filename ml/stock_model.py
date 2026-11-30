"""個股未來 10 日跑贏機率：walk-forward 驗證（含保留期）。

實驗規則（與大盤實驗相同）
1. 驗證期：2015–2022 年逐年 walk-forward（擴張視窗，訓練資料從 2012-07 起）。
2. 保留期：2023 年以後。只有通過門檻的候選模型，才用 `--holdout` 跑一次。
3. 門檻（驗證期）：
   - 每日 Rank IC 平均 > 0.02，且 t 值 > 2（只用不重疊的每 10 個交易日計算 t 值）
   - top 10 做多 − bottom 10 做空，扣除成本後的報酬為正的年份 ≥ 70%
4. Purge：訓練集剔除進場日落在測試期開始前 15 個交易日內的列，避免 10 日標籤跨進測試期。

標籤
- 排名指標用 `excess_10`（10 日超額報酬，t+1 開盤進場）。
- 機率模型的二元標籤為「10 日報酬高於當天中位數」，基準剛好 50%，
  輸出即 P(跑贏)。

用法
  ml/.venv/bin/python ml/stock_model.py                 # 驗證期
  ml/.venv/bin/python ml/stock_model.py --holdout 名稱…  # 保留期（只跑一次）
"""

from __future__ import annotations

import os
import argparse
import pickle
import sqlite3
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

warnings.filterwarnings("ignore", category=RuntimeWarning)

DB = Path(os.environ.get("FINCIAL_DB", "data/fincial.db"))
CACHE = DB.with_name("stock_panel.pkl")  # 與資料庫放在同一個目錄
START = "2012-07-01"
VALID_YEARS = range(2015, 2023)
HOLDOUT_START = 2023
HORIZON = 10
PURGE_DAYS = 15
TOP_N = 10

# 交易成本（每次完整換股的來回成本）
LONG_ROUND_TRIP = 0.001425 * 2 + 0.003  # 手續費兩次 + 證交稅
SHORT_EXTRA = 0.0008 + 0.001  # 融券手續費 0.08% + 約 10 天的借券／利息成本（概估）

LABEL_COLS = [f"{p}_{h}" for h in (1, 10, 20, 40) for p in ("fwd_ret", "excess")]
META_COLS = ["entry_blocked_long", "entry_blocked_short"]

# 事先依文獻與台股經驗設定方向（+1 越大越好、−1 越小越好），在看到驗證結果前就固定。
PRIOR_SIGNS = {
    "mom_12_1": +1,        # 中期動能
    "ret_5": -1,           # 短期反轉
    "trust_net_20": +1,    # 投信買超
    "foreign_net_20": +1,  # 外資買超
    "rev_yoy": +1,         # 營收成長
    "rev_accel": +1,       # 營收加速
    "vol_60": -1,          # 低波動效應
    "max_ret_20": -1,      # 樂透型股票表現較差
    "ep": +1,              # 價值：盈餘殖利率
    "bp": +1,              # 價值：淨值股價比
    "margin_chg_20": -1,   # 融資大增偏負面
}


# ---------------------------------------------------------------- 資料

def load_panel() -> tuple[pd.DataFrame, list[str]]:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        row = con.execute("SELECT columns, version, computed_at FROM feature_sets WHERE name = 'stock'").fetchone()
        if row is None:
            raise SystemExit("沒有個股面板，請先執行：fincial stock-features")
        columns, version, computed_at = row
        key = (version, computed_at)
        if CACHE.exists():
            cached_key, df = pickle.loads(CACHE.read_bytes())
            if cached_key == key:
                return df, feature_names(columns)
        cur = con.execute(f"SELECT * FROM stock_panel WHERE date >= '{START}'")
        names = [d[0] for d in cur.description]
        df = pd.DataFrame(cur.fetchall(), columns=names)
    finally:
        con.close()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["date", "stock_id"]).reset_index(drop=True)
    CACHE.write_bytes(pickle.dumps((key, df)))
    return df, feature_names(columns)


def feature_names(columns: str) -> list[str]:
    return [c for c in columns.split(",") if c not in LABEL_COLS + META_COLS]


def prepare(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    """每天在選股範圍內轉成百分位排名（0–1），缺值補 0.5；建立二元標籤。"""
    out = df[["date", "stock_id", "industry", "shortable", *META_COLS, f"fwd_ret_{HORIZON}", f"excess_{HORIZON}"]].copy()
    ranks = df.groupby("date")[features].rank(pct=True)
    out[[f"r_{f}" for f in features]] = ranks.fillna(0.5).to_numpy()
    fwd = df[f"fwd_ret_{HORIZON}"]
    median = fwd.groupby(df["date"]).transform("median")
    out["beat"] = (fwd > median).astype(float).where(fwd.notna())
    out["day"] = out["date"].rank(method="dense").astype(int)  # 交易日序號
    return out


# ---------------------------------------------------------------- 模型

@dataclass
class Candidate:
    name: str
    # (訓練資料, 測試資料, 特徵) -> 測試資料的分數（越大越看多）
    score: Callable[[pd.DataFrame, pd.DataFrame, list[str]], np.ndarray]
    probabilistic: bool = False
    notes: str = ""


def single(feature: str, sign: int) -> Callable:
    return lambda train, test, feats: sign * test[f"r_{feature}"].to_numpy()


def prior_composite(train, test, feats):
    cols = [(f"r_{f}", s) for f, s in PRIOR_SIGNS.items() if f in feats]
    return sum(s * (test[c].to_numpy() - 0.5) for c, s in cols) / len(cols)


def daily_ic(frame: pd.DataFrame, score_col: str, target: str) -> pd.Series:
    """每天的 Spearman IC（先排名再算相關）。"""
    g = frame.dropna(subset=[score_col, target]).groupby("date")
    rs = g[score_col].rank()
    rt = g[target].rank()
    tmp = pd.DataFrame({"date": frame.loc[rs.index, "date"], "a": rs, "b": rt})
    return tmp.groupby("date").apply(lambda x: x["a"].corr(x["b"]) if len(x) > 5 else np.nan).dropna()


def ic_weighted(train, test, feats):
    """依訓練期每個特徵的平均 IC 加權（符號由資料決定），並往等權重收斂一半。"""
    cols = [f"r_{f}" for f in feats]
    sample = train[train["day"] % 5 == 0]  # 抽樣加速
    ics = np.array([daily_ic(sample, c, f"excess_{HORIZON}").mean() for c in cols])
    ics = np.nan_to_num(ics)
    w = 0.5 * ics / (np.abs(ics).sum() or 1) + 0.5 * np.sign(ics) / len(cols)
    return (test[cols].to_numpy() - 0.5) @ w


def logistic(c: float) -> Callable:
    def score(train, test, feats):
        cols = [f"r_{f}" for f in feats]
        tr = train.dropna(subset=["beat"])
        m = LogisticRegression(C=c, max_iter=1000).fit(tr[cols], tr["beat"])
        return m.predict_proba(test[cols])[:, 1]
    return score


def gbdt(train, test, feats):
    cols = [f"r_{f}" for f in feats]
    tr = train.dropna(subset=["beat"])
    m = HistGradientBoostingClassifier(
        max_depth=4, learning_rate=0.05, max_iter=300, min_samples_leaf=500,
        l2_regularization=1.0, early_stopping=False, random_state=0,
    ).fit(tr[cols], tr["beat"])
    return m.predict_proba(test[cols])[:, 1]


def candidates() -> list[Candidate]:
    return [
        Candidate("動能 12-1", single("mom_12_1", +1)),
        Candidate("短期反轉", single("ret_5", -1)),
        Candidate("投信買超", single("trust_net_20", +1)),
        Candidate("營收年增", single("rev_yoy", +1)),
        Candidate("低波動", single("vol_60", -1)),
        Candidate("先驗方向等權重", prior_composite, notes="方向事先固定"),
        Candidate("IC 加權", ic_weighted),
        Candidate("邏輯迴歸", logistic(0.05), probabilistic=True),
        Candidate("GBDT", gbdt, probabilistic=True),
    ]


# ---------------------------------------------------------------- 評估

def walk_forward(data: pd.DataFrame, feats: list[str], cand: Candidate, years) -> pd.DataFrame:
    out = []
    for y in years:
        test = data[data["date"].dt.year == y]
        if test.empty:
            continue
        first_day = test["day"].min()
        train = data[data["day"] < first_day - PURGE_DAYS]
        scored = test[["date", "day", "stock_id", "shortable", *META_COLS, f"fwd_ret_{HORIZON}", f"excess_{HORIZON}", "beat"]].copy()
        scored["score"] = cand.score(train, test, feats)
        out.append(scored)
    return pd.concat(out)


@dataclass(frozen=True)
class Construction:
    """選股名單的換股規則（不改變模型）。"""
    smooth: int = 1   # 用最近幾個交易日的平均分數排名
    buffer: int = TOP_N  # 已持有的股票只要還在前幾名就續抱

    @property
    def label(self) -> str:
        return f"平滑{self.smooth}日／緩衝前{self.buffer}名"


def pick(x: pd.DataFrame, held: set, n: int, buffer: int, ascending: bool) -> pd.DataFrame:
    """先保留仍在前 `buffer` 名的持股，再依名次補滿 `n` 檔。"""
    ordered = x.sort_values("score", ascending=ascending)
    top_buffer = ordered.head(buffer)
    keep = top_buffer[top_buffer["stock_id"].isin(held)]
    fill = ordered[~ordered["stock_id"].isin(keep["stock_id"])].head(n - len(keep))
    return pd.concat([keep, fill]).head(n)


def portfolio(r: pd.DataFrame, cons: Construction = Construction()) -> pd.DataFrame:
    """每 10 個交易日調整：做多分數最高 10 檔、做空最低 10 檔（可融券），依實際換股比例扣成本。"""
    fwd = f"fwd_ret_{HORIZON}"
    if cons.smooth > 1:
        r = r.sort_values(["stock_id", "day"]).copy()
        r["score"] = r.groupby("stock_id")["score"].transform(lambda s: s.rolling(cons.smooth, min_periods=1).mean())
    days = sorted(r["day"].unique())[::HORIZON]
    rows, prev_long, prev_short = [], set(), set()
    for d in days:
        x = r[(r["day"] == d) & r[fwd].notna()]
        longs = pick(x[x["entry_blocked_long"] != 1], prev_long, TOP_N, cons.buffer, ascending=False)
        shorts = pick(x[(x["entry_blocked_short"] != 1) & (x["shortable"] == 1)], prev_short, TOP_N, cons.buffer, ascending=True)
        if len(longs) < TOP_N or len(shorts) < TOP_N:
            continue
        lset, sset = set(longs["stock_id"]), set(shorts["stock_id"])
        turn_l = 1.0 if not prev_long else len(lset - prev_long) / TOP_N
        turn_s = 1.0 if not prev_short else len(sset - prev_short) / TOP_N
        gross_l, gross_s = longs[fwd].mean(), -shorts[fwd].mean()
        rows.append({
            "date": x["date"].iloc[0],
            "long": gross_l - turn_l * LONG_ROUND_TRIP,
            "short": gross_s - turn_s * (LONG_ROUND_TRIP + SHORT_EXTRA),
            "gross_spread": gross_l + gross_s,
            "turnover": (turn_l + turn_s) / 2,
            "long_hit": (longs[f"excess_{HORIZON}"] > 0).mean(),
            "market": x[fwd].mean(),
        })
        prev_long, prev_short = lset, sset
    p = pd.DataFrame(rows)
    p["net_spread"] = p["long"] + p["short"]
    return p


def evaluate(r: pd.DataFrame, cand: Candidate, cons: Construction = Construction()) -> tuple[dict, pd.Series]:
    ic = daily_ic(r, "score", f"excess_{HORIZON}")
    ic_nonoverlap = ic.iloc[::HORIZON]
    t = ic_nonoverlap.mean() / (ic_nonoverlap.std(ddof=1) / np.sqrt(len(ic_nonoverlap)))
    p = portfolio(r, cons)
    per_year = p.groupby(p["date"].dt.year)["net_spread"].sum()
    periods_per_year = 252 / HORIZON
    res = {
        "IC": ic.mean(),
        "IC_t": t,
        "IC>0比例": (ic > 0).mean(),
        "毛報酬差/年": p["gross_spread"].mean() * periods_per_year,
        "淨報酬差/年": p["net_spread"].mean() * periods_per_year,
        "做多淨超額/年": (p["long"] - p["market"]).mean() * periods_per_year,
        "淨報酬為正年數": f"{(per_year > 0).sum()}/{len(per_year)}",
        "top10命中": p["long_hit"].mean(),
        "換股率": p["turnover"].mean(),
    }
    if cand.probabilistic:
        rr = r.dropna(subset=["beat"])
        brier = ((rr["score"] - rr["beat"]) ** 2).mean()
        res["BSS"] = 1 - brier / 0.25
    res["通過"] = bool(res["IC"] > 0.02 and t > 2 and (per_year > 0).mean() >= 0.7)
    return res, per_year


# 降低換股率的規則：只套用在機器學習模型上，並且只測這 4 組（避免試太多次）
CONSTRUCTIONS = [Construction(1, 10), Construction(5, 10), Construction(1, 30), Construction(5, 30)]
CHOSEN = Construction(5, 30)  # 保留期使用的規則：驗證期決定後固定


def constructions(c: Candidate, holdout: bool) -> list[Construction]:
    if holdout:
        return [CHOSEN]
    return CONSTRUCTIONS if c.probabilistic else [Construction()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", nargs="*", help="在保留期評估這些候選模型（只跑一次）")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")

    raw, feats = load_panel()
    data = prepare(raw, feats)
    cands = candidates()
    holdout = args.holdout is not None
    if holdout:
        cands = [c for c in cands if c.name in args.holdout]
        if len(cands) != len(args.holdout):
            raise SystemExit(f"找不到候選模型：{set(args.holdout) - {c.name for c in cands}}")
        years = range(HOLDOUT_START, data["date"].dt.year.max() + 1)
    else:
        years = VALID_YEARS

    label = "保留期（只評估一次）" if holdout else "驗證期"
    print(f"{label} {years.start}–{years.stop - 1}；{len(feats)} 個特徵；每 {HORIZON} 日換股，做多／做空各 {TOP_N} 檔，已扣成本\n")
    results, yearly = {}, {}
    for c in cands:
        r = walk_forward(data, feats, c, years)
        for cons in constructions(c, holdout):
            key = c.name if cons == Construction() else f"{c.name}｜{cons.label}"
            results[key], yearly[key] = evaluate(r, c, cons)
        print(f"  完成 {c.name}", flush=True)
    print()
    print(pd.DataFrame(results).T.to_string())
    print("\n各年淨報酬差（做多 − 做空，扣成本）：")
    print(pd.DataFrame(yearly).T.to_string())


if __name__ == "__main__":
    main()

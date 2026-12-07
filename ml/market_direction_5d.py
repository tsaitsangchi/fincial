"""大盤接下來 5 個交易日的方向：之前沒用過的資訊能不能比平常的比例準（事先設定 docs/preregistration/market_direction_5d.md）。

候選（都用邏輯迴歸換算成機率，每年只用以前的資料重估；和方向第二輪 ml/direction_experiments.py 相同的評分）：
  B1 現在的燈號（R3 上漲／下跌趨勢）
  C1 加權指數的線圖比對：圖庫裡最像的 200 個個股例子，5 個交易日後上漲的比例
  C2 個股線圖比對的多數：選股範圍每檔股票同樣的比例，最近 5 個交易日平均
  C3 個股燈號的多數：上漲趨勢的股票占幾成（成交金額加權）和 5 天的變化
  C4 C1＋C2＋C3
  C5 個股燈號的分布：深紅、淺紅、深綠、淺綠（綠、黃、紅、藍燈）各占幾成
驗證期 2017–2022（逐年 walk-forward）；保留期 2023 年起只給驗證期通過的候選跑一次。

用法：
  ml/.venv/bin/python ml/market_direction_5d.py                # 算特徵（存檔）並跑驗證期
  ml/.venv/bin/python ml/market_direction_5d.py --holdout C1   # 保留期（只跑一次，只給驗證期通過的）
結果寫入 data/market_direction_5d.json；特徵存在 data/market_direction_5d_features.pkl，保留期沿用同一份。
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import direction_experiments as de  # noqa: E402
import market_model as mm  # noqa: E402
import shape_analog_check as sac  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning as st  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turning_points as tp  # noqa: E402

H = 5
START = pd.Timestamp("2015-05-01")
FIRST_TEST, LAST_VALID, HOLDOUT_START = 2017, 2022, 2023
LAG = pd.Timedelta(days=10)  # 圖庫的例子至少早 10 個日曆天：它們 5 個交易日後的結果那時已經知道
MIN_TRAIN = 2000  # 高低檔模型至少要有這麼多筆已確認的資料才訓練
OUT = Path("data/market_direction_5d.json")
FEAT_FILE = Path("data/market_direction_5d_features.pkl")
SHAPE = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]
LOGIT = mm.logistic(0.1)
CANDS = {
    "B0": ("氣候值（基準）", ["r3"], mm.Climatology),
    "B1": ("現在的燈號（R3）", ["r3"], LOGIT),
    "C1": ("加權指數的線圖比對", ["c1"], LOGIT),
    "C2": ("個股線圖比對的多數", ["c2"], LOGIT),
    "C3": ("個股燈號的多數", ["c3", "c3_chg5"], LOGIT),
    "C4": ("合併 C1＋C2＋C3", ["c1", "c2", "c3", "c3_chg5"], LOGIT),
    "C5": ("個股燈號的分布", ["c5_G", "c5_Y", "c5_R", "c5_B"], LOGIT),
}


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- 特徵


def analog_up5(lib: pd.DataFrame, q: pd.DataFrame) -> pd.Series:
    """每個形狀（q 的一列，有 date）：圖庫裡最像的 200 個例子 5 個交易日後上漲的比例。
    比對方式和頁面相同（離確認價位的權重 ×10）；每個月只用那個月第一天的 10 個日曆天以前的例子。"""
    w = np.ones(len(SHAPE))
    w[SHAPE.index("gap")] = sac.GAP_W
    out = pd.Series(np.nan, index=q.index)
    for per, idx in q.groupby(q["date"].dt.to_period("M")).groups.items():
        pool = lib[(lib["date"] <= per.start_time - LAG) & (lib["known"] < per.start_time) & lib["up5"].notna()]
        if len(pool) < sac.K:
            continue
        nn = NearestNeighbors(n_neighbors=sac.K).fit(pool[SHAPE].to_numpy(float) * w)
        _, ind = nn.kneighbors(q.loc[idx, SHAPE].to_numpy(float) * w)
        out.loc[idx] = pool["up5"].to_numpy()[ind].mean(axis=1)
    return out


def index_shapes(tx: pd.DataFrame) -> pd.DataFrame:
    """加權指數每天的形狀，算法和圖庫相同（確認價位用個股燈號的門檻 max(10%, 2 × 20 日合理波動)）。"""
    c = tx["close"].to_numpy(float)
    d = tp.indicators(tx)
    sig = d["sig"].to_numpy(float)
    th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
    state, confirm = tpc.track(c, th)
    lc = np.log(c)
    rows = []
    for k in range(sac.LOOK, len(c)):
        if tx.index[k] < START or not np.isfinite(sig[k]) or sig[k] <= 0:
            continue
        m = sig[k] * np.sqrt(20)
        path = (lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m
        rows.append({"date": tx.index[k], **{f"x{i}": float(path[i]) for i in range(len(path))},
                     "trend": 3.0 * state[k], "gap": float(np.log(confirm[k] / c[k]) / m)})
    return pd.DataFrame(rows)


def last5_mean(rows: pd.DataFrame, days: pd.DatetimeIndex, need: int = 50) -> pd.Series:
    """每個交易日：最近 5 個交易日的那幾筆（每檔只取最新一筆）的平均；不到 need 檔的日子不算。"""
    ti = days.get_indexer(rows["date"])
    r = rows.assign(ti=ti)[ti >= 0].sort_values("ti")
    t, sid, v = r["ti"].to_numpy(), r["sid"].to_numpy(), r["v"].to_numpy(float)
    out = {}
    for i, d in enumerate(days):
        a, b = np.searchsorted(t, i - 4, "left"), np.searchsorted(t, i, "right")
        if b - a < need:
            continue
        sub = pd.DataFrame({"sid": sid[a:b], "v": v[a:b]}).drop_duplicates("sid", keep="last")["v"].dropna()
        if len(sub) >= need:
            out[d] = float(sub.mean())
    return pd.Series(out, dtype=float)


def breadth(con, raw: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """C3：選股範圍裡上漲趨勢的股票占幾成，成交金額加權（和 ml/breadth_turn_check.py 的主要版本相同）。"""
    member = raw[["date", "stock_id"]].assign(m=1).pivot(index="date", columns="stock_id", values="m").reindex(days).notna()
    state, weight = {}, {}
    for sid in member.columns:
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state[sid] = pd.Series(tpc.track(b["close"].to_numpy(float), th)[0], index=b.index)
        to = pd.read_sql("SELECT date, turnover FROM daily_bars WHERE stock_id = ? ORDER BY date", con, params=(sid,),
                         parse_dates=["date"]).set_index("date")["turnover"].astype(float)
        weight[sid] = to.rolling(60, min_periods=20).mean().shift(1)  # 過去 60 個交易日（不含當天）
    S = pd.DataFrame(state).reindex(days).ffill(limit=5)
    W = pd.DataFrame(weight).reindex(days).ffill(limit=5)
    M = member.reindex(columns=S.columns, fill_value=False) & S.notna()
    return W.where((S > 0) & M).sum(axis=1) / W.where(M).sum(axis=1)


def light_mix(con, raw: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """C5：選股範圍裡四種燈各占幾成（每檔相同權重）。燈號規則和每天的相同（ml/stock_turning.py）：
    趨勢 ＋ 高低檔模型；高低檔模型每個月只用那個月第一天以前已確認的資料訓練。"""
    allx, _ = st.frames(con, sorted(raw["stock_id"].unique()))
    allx = allx.dropna(subset=tp.PATTERN)
    labeled = allx[allx["pos"].notna()]
    parts = []
    for per in sorted(set(allx.index.to_period("M"))):
        tr = labeled[labeled["conf"] < per.start_time]
        if len(tr) < MIN_TRAIN or (tr["pos"] <= 0.2).nunique() < 2 or (tr["pos"] >= 0.8).nunique() < 2:
            continue
        m = st.fit(tr)
        day = allx[(allx.index >= per.start_time) & (allx.index <= per.end_time)]
        pt = st.predict(m, day)
        up = day["state"].to_numpy() > 0
        col = np.where(up, np.where(pt["p_high"].to_numpy() >= m["q90_high"], "Y", "G"),
                       np.where(pt["p_low"].to_numpy() >= m["q90_low"], "B", "R"))
        parts.append(pd.DataFrame({"date": day.index, "stock_id": day["stock_id"].to_numpy(), "col": col}))
        if per.month == 1:
            log(f"  燈號分布：{per.year} 年")
    L = pd.concat(parts)
    L = L.merge(raw[["date", "stock_id"]], on=["date", "stock_id"])  # 只算當天在選股範圍裡的
    share = pd.crosstab(L["date"], L["col"], normalize="index").reindex(columns=list("GYRB"), fill_value=0.0)
    return share.reindex(days).add_prefix("c5_")


def build() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    lab = pd.read_sql("SELECT date, fwd_return FROM labels WHERE label_set = 'market' AND horizon = ?", con, params=(H,),
                      parse_dates=["date"]).set_index("date")["fwd_return"]
    tx, _, _ = tp.load()
    days = tx.index[tx.index >= START]
    df = pd.DataFrame(index=days)
    df["fwd_ret"] = lab.reindex(days)
    df["y"] = (df["fwd_ret"] > 0).astype(float).where(df["fwd_ret"].notna())
    c = tx["close"].to_numpy(float)
    df["r3"] = pd.Series(tpc.track(c, np.full(len(c), 0.10))[0], index=tx.index).reindex(days)  # 大盤燈號的趨勢（R3）

    log("圖庫（全部例子，含結果還不知道的）…")
    lib = sac.build()
    lib["up5"] = (lib["f5"] > 0).astype(float).where(lib["f5"].notna())
    # 結果哪一天才知道（第 5 個交易日的收盤）：農曆年長假時會超過 10 個日曆天，這種例子要等結果知道以後才用
    pos = tx.index.get_indexer(lib["date"])
    ok = (pos >= 0) & (pos + H < len(tx.index))
    lib["known"] = pd.Series(tx.index[np.clip(pos + H, 0, len(tx.index) - 1)], index=lib.index).where(ok)
    log(f"  {len(lib)} 筆，{lib['date'].min().date()}～{lib['date'].max().date()}")
    log("C1 加權指數的線圖比對…")
    q = index_shapes(tx)
    df["c1"] = pd.Series(analog_up5(lib, q).to_numpy(), index=q["date"]).reindex(days)
    log("C2 個股線圖比對的多數…")
    lib["v"] = analog_up5(lib, lib)
    df["c2"] = last5_mean(lib[["date", "sid", "v"]], days).reindex(days)
    raw, _ = s1.load_panel()
    log("C3 個股燈號的多數…")
    b = breadth(con, raw, days)
    df["c3"], df["c3_chg5"] = b, b - b.shift(5)
    log("C5 個股燈號的分布（每個月重新訓練高低檔模型）…")
    df = df.join(light_mix(con, raw, days))
    con.close()
    return df


# ---------------------------------------------------------------- 評分


def evaluate(df: pd.DataFrame, keys: list[str], holdout: bool) -> dict:
    out = {}
    for k in keys:
        name, feats, make = CANDS[k]
        cand = mm.Candidate(name, feats, make, first_test_year=FIRST_TEST)
        r = mm.walk_forward(df, cand, H, last_test_year=None if holdout else LAST_VALID)
        r = r[r.index.year >= HOLDOUT_START] if holdout else r[r.index.year <= LAST_VALID]
        s = mm.scores(r)
        auc, lo = de.auc_ci(r, H)
        ok = bool(s["bss"] > 0 and auc > 0.5) if holdout else bool(s["bss"] > 0 and lo > 0.5)
        out[k] = {"名稱": name, "列數": int(s["rows"]), "年份": sorted({int(y) for y in r.index.year}),
                  "BSS": float(s["bss"]), "AUC": float(auc), "AUC下界": float(lo), "上漲比例": float(r["y"].mean()),
                  "平均機率": float(r["p"].mean()), "逐年BSS": {int(y): float(v) for y, v in mm.yearly_bss(r).items()},
                  "通過": ok}
    return out


def show(res: dict, title: str) -> None:
    log(f"\n== {title}")
    for k, v in res.items():
        yrs = f"{v['年份'][0]}–{v['年份'][-1]}" if v["年份"] else "—"
        log(f"{k} {v['名稱']:<14} 列數 {v['列數']:>5}（{yrs}） BSS {v['BSS']:+.4f}  AUC {v['AUC']:.3f}（下界 {v['AUC下界']:.3f}）"
            f"  平均機率 {v['平均機率']:.1%}／實際上漲 {v['上漲比例']:.1%}  {'通過' if v['通過'] else '沒通過'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", nargs="*", help="保留期（2023 年起）只跑一次，只給驗證期通過的候選")
    args = ap.parse_args()
    saved = json.loads(OUT.read_text()) if OUT.exists() else {}
    if args.holdout is not None:
        if "holdout" in saved:
            raise SystemExit("保留期已經跑過了（只跑一次）。")
        passed = [k for k, v in saved.get("validation", {}).items() if v["通過"] and k != "B0"]
        bad = [k for k in args.holdout if k not in passed]
        if bad or not args.holdout:
            raise SystemExit(f"只有驗證期通過的候選能跑保留期；通過的：{passed or '沒有'}")
        df = pd.read_pickle(FEAT_FILE)
        res = evaluate(df, ["B0", *args.holdout], holdout=True)
        show(res, f"保留期 {HOLDOUT_START} 年起（只評估一次）")
        saved["holdout"] = {"run_on": str(pd.Timestamp.today().date()), "result": res}
        OUT.write_text(json.dumps(saved, ensure_ascii=False, indent=1))
        return
    df = build()
    df.to_pickle(FEAT_FILE)
    res = evaluate(df, list(CANDS), holdout=False)
    show(res, f"驗證期 {FIRST_TEST}–{LAST_VALID}，加權指數 5 個交易日後比今天高的機會")
    last = df.dropna(subset=["c1"]).index.max()
    today = {k: (None if pd.isna(v) else float(v)) for k, v in df.loc[last, ["r3", "c1", "c2", "c3", "c3_chg5", "c5_G", "c5_Y", "c5_R", "c5_B"]].items()}
    log(f"\n最新一天 {last.date()} 的特徵：{today}")
    OUT.write_text(json.dumps({"run_on": str(pd.Timestamp.today().date()), "horizon": H, "validation": res,
                               "latest": {"date": str(last.date()), **today}}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

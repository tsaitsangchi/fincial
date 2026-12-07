"""下跌趨勢的股票很多時，大盤接下來 5 個交易日會不會反彈（事先設定 docs/preregistration/market_rebound_5d.md）。

唯一的特徵：選股範圍裡個股燈號是下跌趨勢的比例（每檔相同權重）。邏輯迴歸每年用以前的資料重估。
這個想法是看了 2015–2022 年才有的，所以只用 2023 年起的資料判定，而且只跑一次（結果檔已有就拒絕再跑）。

用法：ml/.venv/bin/python ml/market_rebound_5d.py
結果寫入 data/market_rebound_5d.json；特徵存在 data/market_rebound_5d_features.pkl。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import direction_experiments as de  # noqa: E402
import market_model as mm  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turn_probability_check as tpc  # noqa: E402
import turning_points as tp  # noqa: E402

H = 5
START = pd.Timestamp("2015-05-01")
HOLDOUT_START, DISCOVERY = 2023, (2017, 2022)
OUT = Path("data/market_rebound_5d.json")
FEAT_FILE = Path("data/market_rebound_5d_features.pkl")
OLD_FEATS = Path("data/market_direction_5d_features.pkl")  # 對照用：market_direction_5d 的深綠＋淺綠比例
CAND = mm.Candidate("下跌趨勢的比例", ["down"], mm.logistic(0.1), first_test_year=HOLDOUT_START)


def log(msg: str) -> None:
    print(msg, flush=True)


def down_share(con, raw: pd.DataFrame, days: pd.DatetimeIndex) -> pd.Series:
    """每天：當天選股範圍裡，個股燈號是下跌趨勢的股票占幾成（每檔相同權重；趨勢和個股燈號相同）。"""
    member = raw[["date", "stock_id"]].assign(m=1).pivot(index="date", columns="stock_id", values="m").reindex(days).notna()
    state = {}
    for sid in member.columns:
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        d = tp.indicators(b)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state[sid] = pd.Series(tpc.track(b["close"].to_numpy(float), th)[0], index=b.index)
    S = pd.DataFrame(state).reindex(days).ffill(limit=5)
    M = member.reindex(columns=S.columns, fill_value=False) & S.notna()
    n = M.sum(axis=1)
    return ((S < 0) & M).sum(axis=1).div(n.where(n > 0))


def build() -> pd.DataFrame:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    lab = pd.read_sql("SELECT date, fwd_return FROM labels WHERE label_set = 'market' AND horizon = ?", con, params=(H,),
                      parse_dates=["date"]).set_index("date")["fwd_return"]
    tx, _, _ = tp.load()
    days = tx.index[tx.index >= START]
    df = pd.DataFrame(index=days)
    df["fwd_ret"] = lab.reindex(days)
    df["y"] = (df["fwd_ret"] > 0).astype(float).where(df["fwd_ret"].notna())
    raw, _ = s1.load_panel()
    log("下跌趨勢的比例（每檔相同權重）…")
    df["down"] = down_share(con, raw, days)
    con.close()
    return df


def coefs(df: pd.DataFrame, years: list[int]) -> dict[int, float]:
    """每個測試年份重現 walk-forward 的訓練，回傳標準化後的係數（> 0 = 下跌趨勢越多越容易漲）。"""
    out = {}
    labeled = df["y"].notna()
    for y in years:
        test = df[(df.index.year == y) & labeled]
        start = df.index.get_loc(test.index[0])
        train = df.iloc[: max(0, start - H)]
        train = train[train["y"].notna()].dropna(subset=CAND.features, how="all")
        m = CAND.make().fit(train[CAND.features], train["y"])
        out[int(y)] = float(m[-1].coef_[0][0])
    return out


def summary(r: pd.DataFrame) -> dict:
    s = mm.scores(r)
    auc, lo = de.auc_ci(r, H)
    yearly_auc = {int(y): float(roc_auc_score(g["y"], g["p"])) for y, g in r.groupby(r.index.year) if g["y"].nunique() > 1}
    return {"列數": int(s["rows"]), "BSS": float(s["bss"]), "AUC": float(auc), "AUC下界": float(lo),
            "平均機率": float(r["p"].mean()), "實際上漲": float(r["y"].mean()),
            "逐年BSS": {int(y): float(v) for y, v in mm.yearly_bss(r).items()}, "逐年AUC": yearly_auc}


def main() -> None:
    if OUT.exists():
        raise SystemExit("已經跑過了（2023 年起的資料只測一次）：見 data/market_rebound_5d.json。")
    if FEAT_FILE.exists():  # 先單獨算好、檢查過特徵（不看結果）時沿用
        df = pd.read_pickle(FEAT_FILE)
    else:
        df = build()
        df.to_pickle(FEAT_FILE)
    # 對照：和 market_direction_5d 的深綠＋淺綠比例（只比特徵本身，不看結果）
    if OLD_FEATS.exists():
        old = pd.read_pickle(OLD_FEATS)
        both = pd.concat([df["down"], old["c5_R"] + old["c5_B"]], axis=1, keys=["new", "old"]).dropna()
        log(f"對照 {len(both)} 天：平均差 {float((both['new'] - both['old']).abs().mean()):.4f}，相關 {float(both.corr().iloc[0, 1]):.3f}")
    last = df["down"].dropna().index.max()
    log(f"最新一天 {last.date()}：下跌趨勢的比例 {df.loc[last, 'down']:.3f}")

    # 發現期 2017–2022（只是對照，不是證據）
    disc = mm.walk_forward(df, mm.Candidate(CAND.name, CAND.features, CAND.make, first_test_year=DISCOVERY[0]), H,
                           last_test_year=DISCOVERY[1])
    # 保留期 2023 年起：判定（只跑這一次）
    r = mm.walk_forward(df, CAND, H)
    r = r[r.index.year >= HOLDOUT_START]
    res = summary(r)
    res["係數"] = coefs(df, sorted({int(y) for y in r.index.year}))
    res["通過"] = bool(res["BSS"] > 0 and res["AUC下界"] > 0.5 and all(v > 0 for v in res["係數"].values()))
    t = df.loc[r.index]
    hi = t["down"] >= 0.6
    res["參考：下跌趨勢 ≥ 60% 的日子"] = {"天數": int(hi.sum()), "5 天後上漲": float(t.loc[hi, "y"].mean()) if hi.any() else None,
                                  "其他日子": float(t.loc[~hi, "y"].mean())}
    # 今天的機會（全部有答案的資料訓練；只有通過時才有意義）
    full = df[df["y"].notna()].dropna(subset=CAND.features)
    m = CAND.make().fit(full[CAND.features], full["y"])
    today = float(m.predict_proba(df.loc[[last], CAND.features])[:, 1][0])
    out = {"run_on": str(pd.Timestamp.today().date()), "horizon": H, "holdout": res, "discovery": summary(disc),
           "latest": {"date": str(last.date()), "down": float(df.loc[last, "down"]), "p_up5": today,
                      "base": float(full["y"].mean())}}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    log(f"\n== 保留期 {HOLDOUT_START} 年起（只評估一次）：{CAND.name}")
    log(f"列數 {res['列數']}  BSS {res['BSS']:+.4f}  AUC {res['AUC']:.3f}（下界 {res['AUC下界']:.3f}）"
        f"  平均機率 {res['平均機率']:.1%}／實際上漲 {res['實際上漲']:.1%}  係數 {res['係數']}  {'通過' if res['通過'] else '沒通過'}")
    log(f"逐年 BSS {res['逐年BSS']}  逐年 AUC {res['逐年AUC']}")
    log(f"參考：{res['參考：下跌趨勢 ≥ 60% 的日子']}")
    d = out["discovery"]
    log(f"發現期 2017–2022（對照）：BSS {d['BSS']:+.4f}  AUC {d['AUC']:.3f}（下界 {d['AUC下界']:.3f}）")
    log(f"今天（{last.date()}）：下跌趨勢 {out['latest']['down']:.1%}，模型的 5 天上漲機會 {today:.1%}（平常 {out['latest']['base']:.1%}）")


if __name__ == "__main__":
    main()

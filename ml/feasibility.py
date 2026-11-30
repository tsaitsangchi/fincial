"""方向預測的「可行機率」：先假設可行，再用資料估計真的可行的機率與需要的條件。

大盤（10 日、20 日；逐年 walk-forward，2010 起）
- 預測本身：P(AUC > 0.5)、P(BSS > 0)
- 交易：依預測「持有或空手」、「做多或做空（期貨）」相對一直持有的超額報酬 > 0 的機率
個股（第一輪 GBDT，10 日；逐年 walk-forward，2015 起）
- 訊號本身：P(IC > 0)
- 交易：多空與只做多的淨報酬 > 0 的機率，隨一次來回成本變化；損益兩平成本

機率以「不重疊的期間」做 bootstrap（每 h 日取一期），避免重疊期間讓機率看起來過高。
驗證期與 2023 年以後分開列，也列合計。這些資料先前都看過，機率是描述性的估計，
往後的紙上交易才是最乾淨的確認。

用法：ml/.venv/bin/python ml/feasibility.py [--skip-stocks]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import market_model as mm
import stock_model as s1

RNG = np.random.default_rng(0)
B = 2000
OUT = Path("data/feasibility.json")
SPLIT = 2023
MARKET_COSTS = {"ETF（0050，手續費打 6 折＋證交稅 0.1%）": 0.00271, "台指期": 0.0002}
STOCK_COSTS = [0.00585, 0.004, 0.003, 0.002, 0.001, 0.0005]


def boot_prob(values: np.ndarray, stat=np.mean, threshold: float = 0.0) -> tuple[float, float, float, float]:
    """(估計值, 2.5%, 97.5%, P(統計量 > 門檻))。"""
    v = np.asarray(values, dtype=float)
    v = v[~np.isnan(v)]
    if len(v) < 5:
        return (float("nan"),) * 4
    draws = np.array([stat(v[RNG.integers(0, len(v), len(v))]) for _ in range(B)])
    return float(stat(v)), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975)), float((draws > threshold).mean())


# ---------------------------------------------------------------- 大盤

def market(h: int) -> dict:
    df, feats, _ = mm.load(mm.DB, h)
    core = [f for f in feats if f not in mm.FUTURES]
    cands = {
        "趨勢邏輯迴歸": mm.Candidate("趨勢", mm.TREND, mm.logistic(1.0)),
        "邏輯迴歸（全部特徵）": mm.Candidate("LR", core, mm.logistic(0.05)),
        "GBDT（全部特徵）": mm.Candidate("GBDT", core, mm.gbdt),
    }
    out = {}
    for name, cand in cands.items():
        r = mm.walk_forward(df, cand, h).dropna(subset=["y"])
        res = {}
        for label, part in (("2010–2022", r[r.index.year < SPLIT]), ("2023 起", r[r.index.year >= SPLIT]), ("合計", r)):
            p = part.iloc[::h]  # 不重疊
            idx = np.arange(len(p))

            def auc(ix):
                y = p["y"].to_numpy()[ix]
                return roc_auc_score(y, p["p"].to_numpy()[ix]) if 0 < y.mean() < 1 else np.nan

            def bss(ix):
                y, q, c = (p[k].to_numpy()[ix] for k in ("y", "p", "clim"))
                return 1 - ((q - y) ** 2).mean() / ((c - y) ** 2).mean()

            stat_of = lambda f: boot_prob(idx, stat=lambda ix: f(ix.astype(int)), threshold=0.5 if f is auc else 0.0)  # noqa: E731
            a, b = stat_of(auc), stat_of(bss)
            # 交易：每期依 p > 氣候值 決定部位；超額 = 策略 − 一直持有
            up = (p["p"] > p["clim"]).astype(float).to_numpy()
            ret = p["fwd_ret"].to_numpy()
            trades = {}
            for kind, pos in (("持有／空手", up), ("做多／做空", 2 * up - 1)):
                switches = np.abs(np.diff(np.concatenate([[1.0], pos])))
                for cname, c in MARKET_COSTS.items():
                    if kind == "做多／做空" and "ETF" in cname:
                        continue  # 做空用期貨
                    excess = (pos - 1) * ret - switches * c
                    m, lo, hi, prob = boot_prob(excess)
                    trades[f"{kind}｜{cname}"] = {"每期超額": m, "區間": [lo, hi], "可行機率": prob, "年化超額": m * 252 / h}
            res[label] = {"期數": int(len(p)), "AUC": a[0], "P(AUC>0.5)": a[3], "BSS": b[0], "P(BSS>0)": b[3], "交易": trades}
        out[name] = res
    return out


# ---------------------------------------------------------------- 個股

def stocks() -> dict:
    raw, feats = s1.load_panel()
    data = s1.prepare(raw, feats)
    gbdt = next(c for c in s1.candidates() if c.name == "GBDT")
    years = range(2015, int(data["date"].dt.year.max()) + 1)
    r = s1.walk_forward(data, feats, gbdt, years)
    out = {}
    ic = s1.daily_ic(r, "score", f"excess_{s1.HORIZON}")
    for cons in (s1.Construction(1, 10), s1.CHOSEN):
        p = s1.portfolio(r, cons)
        # 每期的毛報酬與換股率；淨報酬依成本重算：多空兩邊各一次來回 × 換股率
        long_gross = p["long"] + p["turnover"] * 0  # placeholder（下面重算）
        del long_gross
        res = {}
        for label, mask in (("2015–2022", p["date"].dt.year < SPLIT), ("2023 起", p["date"].dt.year >= SPLIT), ("合計", p["date"].notna())):
            q = p[mask]
            icq = ic[(ic.index.year < SPLIT) if label == "2015–2022" else (ic.index.year >= SPLIT) if label == "2023 起" else ic.index.notna()]
            ic_m, _, _, ic_p = boot_prob(icq.iloc[:: s1.HORIZON].to_numpy())
            gross = q["gross_spread"].to_numpy()
            turn = q["turnover"].to_numpy()
            # 只做多：做多組合毛報酬 − 等權重（portfolio 已扣現股成本，加回後依新成本重算）
            long_gross_excess = (q["long"] + turn * s1.LONG_ROUND_TRIP - q["market"]).to_numpy()
            curve = {}
            for c in STOCK_COSTS:
                ls = gross - 2 * turn * c
                lo_ = long_gross_excess - turn * c
                m1, a1, b1, p1 = boot_prob(ls)
                m2, a2, b2, p2 = boot_prob(lo_)
                curve[f"{c:.2%}"] = {"多空每期": m1, "多空可行機率": p1, "只做多每期超額": m2, "只做多可行機率": p2}
            be_ls = float(np.mean(gross) / (2 * np.mean(turn)))
            be_lo = float(np.mean(long_gross_excess) / np.mean(turn))
            res[label] = {"期數": int(len(q)), "IC": ic_m, "P(IC>0)": ic_p, "換股率": float(np.mean(turn)),
                          "多空毛報酬每期": float(np.mean(gross)), "只做多毛超額每期": float(np.mean(long_gross_excess)),
                          "多空損益兩平成本": be_ls, "只做多損益兩平成本": be_lo, "成本曲線": curve}
        out[cons.label] = res
    return out


def show(market_res: dict, stock_res: dict | None) -> None:
    pct = lambda x: f"{x:+.2%}"  # noqa: E731
    for h, res in market_res.items():
        print(f"\n== 大盤 {h} 日方向（每期不重疊）")
        for name, parts in res.items():
            for label, x in parts.items():
                print(f"  {name}｜{label}（{x['期數']} 期）：AUC {x['AUC']:.3f}、P(AUC>0.5) {x['P(AUC>0.5)']:.0%}；"
                      f"BSS {x['BSS']:+.3f}、P(BSS>0) {x['P(BSS>0)']:.0%}")
                for k, t in x["交易"].items():
                    print(f"      {k}：年化超額 {pct(t['年化超額'])}，可行機率 {t['可行機率']:.0%}")
    if stock_res:
        print("\n== 個股（第一輪 GBDT，10 日，每 10 日換股）")
        for cons, parts in stock_res.items():
            for label, x in parts.items():
                print(f"  {cons}｜{label}（{x['期數']} 期）：IC {x['IC']:.3f}、P(IC>0) {x['P(IC>0)']:.0%}；換股率 {x['換股率']:.0%}；"
                      f"多空毛 {pct(x['多空毛報酬每期'])}／期、只做多毛超額 {pct(x['只做多毛超額每期'])}／期；"
                      f"損益兩平成本：多空 {x['多空損益兩平成本']:.2%}、只做多 {x['只做多損益兩平成本']:.2%}")
                for c, t in x["成本曲線"].items():
                    print(f"      成本 {c}：多空 {pct(t['多空每期'])}（可行 {t['多空可行機率']:.0%}）、只做多 {pct(t['只做多每期超額'])}（可行 {t['只做多可行機率']:.0%}）")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-stocks", action="store_true")
    args = ap.parse_args()
    market_res = {h: market(h) for h in (10, 20)}
    stock_res = None if args.skip_stocks else stocks()
    show(market_res, stock_res)
    OUT.write_text(json.dumps({"market": market_res, "stocks": stock_res}, ensure_ascii=False, indent=1, default=float))
    print(f"\n已寫入 {OUT}")


if __name__ == "__main__":
    main()

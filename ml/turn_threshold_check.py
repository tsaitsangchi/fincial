"""個股轉向門檻設上限（事先設定 docs/preregistration/turn_threshold_cap.md）。

R0：門檻 = max(10%, 2 × 20 日合理波動)（目前）；C20：同上但最多 20%。
1. 上漲／下跌趨勢之後 20 個交易日的報酬差（月平均；2021 起 P ≥ 80%）
2. 剛確認轉成上漲減剛確認轉成下跌之後 20 個交易日的報酬（月平均；2021 起 P ≥ 80%）
報酬：t 收盤後決定、t+1 開盤進、t+21 開盤出（含息還原），減加權指數含息報酬（開盤值）。結果寫入 data/turn_threshold_check.json。

用法：ml/.venv/bin/python ml/turn_threshold_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import stock_turning as st  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turning_points as tp  # noqa: E402
from returns import Returns  # noqa: E402

OUT = Path("data/turn_threshold_check.json")
H = 20
RULES = {"R0 目前（max(10%, 2×合理波動)）": None, "C20 上限 20%": 0.20}
PERIODS = {"2016–2020": ("2016-01-01", "2020-12-31"), "2021 起": ("2021-01-01", "2100-01-01")}


def boot(v: np.ndarray) -> float:
    v = v[~np.isnan(v)]
    rng = np.random.default_rng(20261203)
    return float((np.array([rng.choice(v, len(v)).mean() for _ in range(5000)]) > 0).mean()) if len(v) >= 5 else float("nan")


def main() -> None:
    raw, _ = s1.load_panel()
    dates = np.array(sorted(raw["date"].unique()))
    cal = pd.DatetimeIndex(dates)
    ids = sorted(raw["stock_id"].unique())
    member = raw.assign(m=True).pivot(index="date", columns="stock_id", values="m").reindex(index=cal, columns=ids).fillna(False).astype(bool).to_numpy()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    rt = Returns(con, ids, dates)
    tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'", con).set_index("date")["value"]
    px = pd.read_sql("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX'", con).set_index("date")
    tro = (tri * px["open"] / px["close"]).dropna()
    tro.index = pd.to_datetime(tro.index)
    tro = tro.reindex(cal).to_numpy()
    # 之後 20 個交易日的超額報酬（矩陣：日期 × 股票）
    n = len(cal)
    A, D = rt.adj_open, rt.disc_cum
    ex = np.full(A.shape, np.nan)
    e, x = np.arange(1, n - H), np.arange(1 + H, n)
    r = A[x] / A[e] - 1
    bad = (D[x + 1] - D[e + 1]) > 0
    r[bad] = np.nan
    bench = (tro[x] / tro[e] - 1)[:, None]
    ex[: n - H - 1] = r - bench
    frames = {sid: stc.stock_frame(con, sid) for sid in ids}
    con.close()
    pos = {d: i for i, d in enumerate(cal)}
    rep = {"run_on": str(pd.Timestamp.today().date()), "rules": {}}
    for rname, cap in RULES.items():
        S = np.full(A.shape, np.nan)
        events, moves, flips, years = [], [], 0, 0.0
        for j, sid in enumerate(ids):
            b = frames[sid]
            if b is None:
                continue
            d = tp.indicators(b)
            th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10)
            if cap is not None:
                th = th.clip(upper=cap)
            th = th.fillna(0.10)
            state, pts = st.zigzag_var(b["close"], th)
            s = pd.Series(state, index=b.index).reindex(cal)
            S[:, j] = s.to_numpy()
            for typ, pd_, pv, cd in pts:
                i = pos.get(pd.Timestamp(cd))
                if i is None or not member[i, j] or pd.Timestamp(cd) < pd.Timestamp("2016-01-01"):
                    continue
                events.append({"date": pd.Timestamp(cd), "up": typ == "L", "ex": ex[i, j]})
                moves.append(abs(b["close"].loc[cd] / pv - 1))
            inside = b.index[(b.index >= pd.Timestamp("2016-01-01"))]
            if len(inside) > 250:
                flips += sum(1 for _, _, _, cd in pts if pd.Timestamp(cd) >= pd.Timestamp("2016-01-01"))
                years += len(inside) / 245
        res = {"確認時已離轉折點（平均）": float(np.mean(moves)), "每檔每年轉向次數": flips / years if years else None}
        ev = pd.DataFrame(events)
        for pname, (lo, hi) in PERIODS.items():
            sel = (cal >= pd.Timestamp(lo)) & (cal <= pd.Timestamp(hi))
            bull = np.where(member & (S > 0), ex, np.nan)[sel]
            bear = np.where(member & (S < 0), ex, np.nan)[sel]
            daily = pd.Series(np.nanmean(bull, axis=1) - np.nanmean(bear, axis=1), index=cal[sel])
            mon = daily.groupby(daily.index.to_period("M")).mean().dropna()
            e_ = ev[(ev["date"] >= pd.Timestamp(lo)) & (ev["date"] <= pd.Timestamp(hi))].dropna(subset=["ex"])
            m2 = e_.groupby([e_["date"].dt.to_period("M"), "up"])["ex"].mean().unstack().dropna()
            diff = (m2[True] - m2[False]).to_numpy() if True in m2 and False in m2 else np.array([])
            res[pname] = {"趨勢差（月平均）": float(mon.mean()), "P(上漲趨勢較好)": boot(mon.to_numpy()), "月數": int(len(mon)),
                          "剛轉成上漲之後": float(e_.loc[e_["up"], "ex"].mean()), "剛轉成下跌之後": float(e_.loc[~e_["up"], "ex"].mean()),
                          "轉成上漲之後跑贏大盤的比例": float((e_.loc[e_["up"], "ex"] > 0).mean()),
                          "轉成上漲 − 轉成下跌（月平均）": float(diff.mean()) if len(diff) else None, "P(轉向後有延續)": boot(diff),
                          "轉向次數": int(len(e_))}
        res["通過 1（趨勢差）"] = bool(res["2021 起"]["P(上漲趨勢較好)"] >= 0.8)
        res["通過 2（轉向後有延續）"] = bool(res["2021 起"]["P(轉向後有延續)"] >= 0.8)
        rep["rules"][rname] = res
    c20 = rep["rules"]["C20 上限 20%"]
    rep["判定"] = "改用 C20" if c20["通過 1（趨勢差）"] and c20["通過 2（轉向後有延續）"] else "不改，維持 R0"
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    for rname, res in rep["rules"].items():
        print(f"== {rname}：確認時已離轉折點平均 {res['確認時已離轉折點（平均）']:.0%}、每檔每年轉向 {res['每檔每年轉向次數']:.1f} 次")
        for pname in PERIODS:
            r_ = res[pname]
            print(f"  {pname}：趨勢差 {r_['趨勢差（月平均）']:+.2%}（P {r_['P(上漲趨勢較好)']:.0%}，{r_['月數']} 個月）｜剛轉成上漲之後 {r_['剛轉成上漲之後']:+.2%}"
                  f"（跑贏大盤 {r_['轉成上漲之後跑贏大盤的比例']:.0%}）、剛轉成下跌之後 {r_['剛轉成下跌之後']:+.2%}｜"
                  f"上漲 − 下跌 {r_['轉成上漲 − 轉成下跌（月平均）'] or 0:+.2%}（P {r_['P(轉向後有延續)']:.0%}）｜{r_['轉向次數']} 次轉向")
        print(f"  通過 1：{'是' if res['通過 1（趨勢差）'] else '否'}；通過 2：{'是' if res['通過 2（轉向後有延續）'] else '否'}")
    print("判定：" + rep["判定"])


if __name__ == "__main__":
    main()

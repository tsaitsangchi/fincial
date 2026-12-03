"""自選清單 ETF 的灰色範圍改用大盤的風險模型：檢驗（事先設定 docs/preregistration/chart_compare.md 的 2026-12-03 補充
「自選清單 ETF 的灰色範圍改用大盤的風險模型」）。

範圍：以現在價格為中心，第 t 個交易日 = 現在價格 × exp(± z × v × √(t/252))，中間一半 z = 0.674、八成 z = 1.282。
v = 大盤風險模型預測的 20 日波動（年化）× 比例；比例 = 這檔最近 60 個交易日每天還原漲跌（對數）的標準差 ÷ 加權指數同期間的標準差。
00632R 照 0050 反過來，用 0050 的 v。每 5 個交易日一筆，看第 5–30 個交易日。每檔各自判定，兩項都要：
1. 全部期間（0050 從 2010 年起；00631L、00632R 從上市後第 60 個交易日起），第 10、20、30 天：中間一半 45–55%、八成 75–85%。
2. 2021 年起，第 20、30 天：中間一半 40–60%、八成 70–90%。
結果寫入 data/etf_band_check.json。2026-12-03 的結果：3 檔都沒通過（範圍太窄），頁面維持 200 種模擬走法，沒有接上每日更新。

用法：ml/.venv/bin/python ml/etf_band_check.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/etf_band_check.json")
ETFS = {"0050": None, "00631L": None, "00632R": "0050"}  # 代號 → 照誰反過來（None：用自己的比例）
LIMIT = {"0050": 0.105, "00631L": 0.21, "00632R": 0.105}  # 單日還原漲跌超過這個視為資料錯誤（漲跌停 10%、正 2 是 20%）
RATIO_DAYS, EVERY, FWD = 60, 5, 30
FROM_0050, RECENT = pd.Timestamp("2010-01-01"), pd.Timestamp("2021-01-01")
# 範圍：(涵蓋的比例, 全部期間要求的涵蓋率, 2021 年起要求的涵蓋率)
BANDS = {"中間一半": (0.5, (0.45, 0.55), (0.40, 0.60)), "八成": (0.8, (0.75, 0.85), (0.70, 0.90))}
Z = {k: float(norm.ppf(0.5 + c / 2)) for k, (c, _, _) in BANDS.items()}  # 0.674、1.282
GATE_ALL, GATE_RECENT = (10, 20, 30), (20, 30)
DAYS = (5, 10, 15, 20, 25, 30)  # 其他天數只描述


def returns(con) -> dict[str, pd.Series]:
    """每天的對數漲跌：加權指數（收盤）與 3 檔 ETF（還原，含息、含分割），各自的交易日。"""
    tx = pd.read_sql("SELECT date, close FROM daily_bars WHERE stock_id = 'TAIEX' AND close > 0 ORDER BY date", con,
                     parse_dates=["date"]).set_index("date")["close"]
    return {"TAIEX": np.log(tx.astype(float)).diff().dropna(), **{sid: np.log1p(tp.adj_returns(con, sid).astype(float)) for sid in ETFS}}


def ratio(r: dict[str, pd.Series], sid: str) -> pd.Series:
    """這檔和加權指數最近 60 個交易日每天漲跌的標準差比例（只用當天以前，含當天；兩邊都有的交易日）。"""
    d = pd.concat({"x": r[sid], "m": r["TAIEX"]}, axis=1, sort=True).dropna()
    return d["x"].rolling(RATIO_DAYS).std() / d["m"].rolling(RATIO_DAYS).std()


def cover(f: np.ndarray, s: np.ndarray) -> dict:
    return {k: float((np.abs(f) <= Z[k] * s).mean()) for k in BANDS}


def within(c: dict, which: int) -> bool:
    """which：1 = 全部期間的區間、2 = 2021 年起的區間。"""
    return all(BANDS[k][which][0] <= c[k] <= BANDS[k][which][1] for k in BANDS)


def check(r: dict[str, pd.Series], pv: pd.Series, sid: str) -> dict:
    d = r[sid].dropna()  # 這檔自己的每個交易日（未來的漲跌不受加權指數缺資料影響）
    base = ETFS[sid] or sid
    k_ratio = ratio(r, base).reindex(d.index)
    v = (pv.reindex(d.index) * k_ratio).to_numpy()
    lc = d.cumsum().to_numpy()
    dates = d.index
    bad = np.abs(np.expm1(d.to_numpy())) > LIMIT[sid]  # 單日漲跌（不是對數）超過漲跌停
    ok = np.isfinite(v) & (v > 0)
    ok &= (dates >= FROM_0050) if sid == "0050" else (np.arange(len(d)) >= RATIO_DAYS - 1)  # 上市後第 60 個交易日起
    if not ok.any():
        return {}
    start = int(np.argmax(ok))
    ks = np.array([k for k in range(start, len(d) - FWD, EVERY) if ok[k] and not bad[k + 1:k + 1 + FWD].any()])
    when = dates[ks]
    recent = when >= RECENT
    res = {}
    for t in DAYS:
        f = lc[ks + t] - lc[ks]
        s = v[ks] * np.sqrt(t / 252)
        g = pd.qcut(s, 5, labels=False)
        years = pd.Series(when.year, index=range(len(ks)))
        res[t] = {"涵蓋率（全部期間）": cover(f, s), "涵蓋率（2021 起）": cover(f[recent], s[recent]),
                  "描述：依寬度分 5 組": [{"一倍波動（佔價格）": float(s[g == j].mean()), **cover(f[g == j], s[g == j]),
                                     "筆數": int((g == j).sum())} for j in range(5)],
                  "描述：超出上緣／下緣": {k: {"超出上緣": float((f > Z[k] * s).mean()), "超出下緣": float((f < -Z[k] * s).mean())}
                                    for k in BANDS},
                  "描述：各年": {str(y): {**cover(f[ix], s[ix]), "筆數": int(len(ix))}
                             for y, ix in years.groupby(years).groups.items()}}
    pass1 = all(within(res[t]["涵蓋率（全部期間）"], 1) for t in GATE_ALL)
    pass2 = all(within(res[t]["涵蓋率（2021 起）"], 2) for t in GATE_RECENT)
    kr = k_ratio.to_numpy()[ks]
    return {"期間": [str(when[0].date()), str(when[-1].date())], "筆數": int(len(ks)), "筆數（2021 起）": int(recent.sum()),
            "波動照誰": base, "比例（平均）": float(np.nanmean(kr)), "比例（最近）": float(k_ratio.dropna().iloc[-1]),
            "資料錯誤的日子": [str(x.date()) for x in dates[bad]],
            "各天": {str(t): x for t, x in res.items()},
            "通過 1（全部期間，第 10、20、30 天）": bool(pass1), "通過 2（2021 起，第 20、30 天）": bool(pass2),
            "判定": "有歷史驗證" if pass1 and pass2 else "僅供參考"}


def main() -> None:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    pv = pd.read_sql("SELECT date, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'market' "
                     "AND metric = 'pred_vol_20'", con, parse_dates=["date"]).set_index("date")["value"]
    r = returns(con)
    con.close()
    each = {sid: check(r, pv, sid) for sid in ETFS}
    rep = {"run_on": str(pd.Timestamp.today().date()),
           "做法": "以現在價格為中心，第 t 個交易日 = 現在價格 × exp(± z × v × √(t/252))，v = 大盤風險模型預測的 20 日波動 × "
                   "這檔和加權指數最近 60 個交易日的波動比例；00632R 照 0050 反過來",
           "z": Z, "各檔": each, "判定": {sid: x.get("判定", "僅供參考") for sid, x in each.items()}}
    OUT.write_text(json.dumps(rep, ensure_ascii=False, indent=1))
    fmt = lambda c: "、".join(f"{k} {c[k]:.1%}" for k in BANDS)  # noqa: E731
    for sid, x in each.items():
        if not x:
            print(f"{sid}：沒有資料")
            continue
        print(f"== {sid}（波動照 {x['波動照誰']}，比例平均 {x['比例（平均）']:.2f}、最近 {x['比例（最近）']:.2f}）"
              f"{x['期間'][0]}～{x['期間'][1]}，{x['筆數']} 筆（2021 起 {x['筆數（2021 起）']} 筆）")
        if x["資料錯誤的日子"]:
            print(f"   資料錯誤的日子（樣本不算）：{'、'.join(x['資料錯誤的日子'])}")
        for t in DAYS:
            y = x["各天"][str(t)]
            gate = "（判定）" if t in GATE_ALL else "（描述）"
            print(f"   第 {t} 天{gate}：全部 {fmt(y['涵蓋率（全部期間）'])}｜2021 起 {fmt(y['涵蓋率（2021 起）'])}")
            print("      依寬度：" + "｜".join(fmt(g) for g in y["描述：依寬度分 5 組"]))
            print("      超出：" + "｜".join(f"{k} 上 {v['超出上緣']:.1%}、下 {v['超出下緣']:.1%}"
                                         for k, v in y["描述：超出上緣／下緣"].items()))
        y30 = x["各天"]["30"]["描述：各年"]
        print("   第 30 天各年：" + "｜".join(f"{yr} {c['中間一半']:.0%}/{c['八成']:.0%}" for yr, c in y30.items()))
        print(f"   通過 1：{'是' if x['通過 1（全部期間，第 10、20、30 天）'] else '否'}；"
              f"通過 2：{'是' if x['通過 2（2021 起，第 20、30 天）'] else '否'} → {x['判定']}")


if __name__ == "__main__":
    main()

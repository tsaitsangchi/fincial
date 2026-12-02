"""個股轉折可預測嗎？（描述性檢驗，沿用 ml/turning_points.py 的定義）

- 個股：個股面板曾出現過的股票，含息與分割調整的價格；2016 起評分（之前為暖身）。
- 波段：20% 門檻的高低點（個股的「谷底 → 山頂」）。
- 規則：200 日均線、漲跌 10% 轉折、價量結構（個股自己的成交量）；用使用者的及格標準評分。
- 對照：隨機切換（切換次數與「漲跌 10% 轉折」相同、日期隨機），看規則是否比運氣好。
- 模型：價量型態特徵預測「今天在波段低檔 20% 區／高檔 20% 區」，2016–2020 訓練、2021 起檢驗，報告 AUC。

用法：ml/.venv/bin/python ml/stock_turning_check.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/stock_turning_check.json")
START, EVAL = "2015-01-01", 2016
SPLIT = pd.Timestamp("2021-01-01")
RNG = np.random.default_rng(7)


def stock_frame(con, sid: str) -> pd.DataFrame | None:
    b = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = ? AND date >= ? AND close > 0 AND volume > 0 ORDER BY date",
                    con, params=(sid, START), parse_dates=["date"]).set_index("date")
    if len(b) < 750:
        return None
    r = tp.adj_returns(con, sid).reindex(b.index).astype(float).fillna(0.0)
    b["close"] = ((1 + r).cumprod() * 100).astype(float)  # 調整後價格指數（除權息、分割不會變成假的轉折）
    b["volume"] = b["volume"].astype(float)
    return b


def random_state(index: pd.DatetimeIndex, n_switch: int) -> pd.Series:
    s = np.ones(len(index))
    if n_switch > 0:
        k = np.sort(RNG.choice(np.arange(1, len(index)), size=min(n_switch, len(index) - 1), replace=False))
        cur = RNG.choice([1, -1])
        last = 0
        for j in k:
            s[last:j] = cur
            cur, last = -cur, j
        s[last:] = cur
    return pd.Series(s, index=index)


def main() -> None:
    raw, _ = s1.load_panel()
    ids = sorted(raw["stock_id"].unique())
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tp.OOS = EVAL  # 評分從 2016 年第一個交易日開始
    grades = {k: [] for k in ("R1 200 日均線", "R3 漲跌 10% 轉折", "R4 價量結構", "隨機切換")}
    rows, series = [], {}
    for n, sid in enumerate(ids, 1):
        b = stock_frame(con, sid)
        if b is None:
            continue
        c = b["close"]
        d = tp.indicators(b)
        pts20, pts10 = tp.zigzag(c, 0.20), tp.zigzag(c, 0.10)
        leg_list = tp.legs(pts20, f"{EVAL}-01-01", "2100-01-01")
        if not leg_list:
            continue
        f = {k: d[k].fillna(0).to_numpy() > 0 for k in tp.FLAG_NAMES}
        r3 = pd.Series(tp.zigzag_state(c, pts10), index=c.index)
        rules = {
            "R1 200 日均線": pd.Series(np.where(c > d["ma200"].fillna(-np.inf), 1, -1), index=c.index).astype(float),
            "R3 漲跌 10% 轉折": r3,
            "R4 價量結構": pd.Series(tp.hold_state(f["f_upvol"] | f["f_hold"], f["f_downvol"] | f["f_nohigh"]), index=c.index),
        }
        n_sw = int((r3[r3.index >= f"{EVAL}-01-01"].diff().fillna(0) != 0).sum())
        rules["隨機切換"] = random_state(c.index, n_sw)
        for k, s in rules.items():
            g = tp.grade(s, c, leg_list)
            grades[k].extend(g["各段"])
        # 模型用的樣本：波段位置標籤（只用已確認的波段）
        lab = tp.swing_labels(c, pts20)
        x = d[tp.PATTERN].copy()
        x["pos"], x["conf"], x["stock_id"] = lab["pos"], lab["conf"], sid
        rows.append(x[x.index >= f"{EVAL}-01-01"])
        series[sid] = (c, d[tp.PATTERN], pts20, r3)
        if n % 50 == 0:
            print(f"  {n}/{len(ids)}", flush=True)
    con.close()

    out = {"股票數": len(rows)}
    for k, g in grades.items():
        t = pd.DataFrame(g)
        out[k] = {"段數": int(len(t)), "及格率": float(t["及格"].mean()), "進場及格率": float(t.get("進場及格", pd.Series(False)).fillna(False).mean()),
                  "出場及格率": float(t.get("出場及格", pd.Series(False)).fillna(False).mean()),
                  "上漲段及格率": float(t[t["方向"] == "上漲"]["及格"].mean()), "下跌段及格率": float(t[t["方向"] == "下跌"]["及格"].mean())}
        print(f"{k:<14} {out[k]['段數']:,} 段：及格 {out[k]['及格率']:.1%}（進場 {out[k]['進場及格率']:.0%}、出場 {out[k]['出場及格率']:.0%}；"
              f"上漲段 {out[k]['上漲段及格率']:.1%}、下跌段 {out[k]['下跌段及格率']:.1%}）")

    # 型態模型：預測低檔／高檔區
    X = pd.concat(rows)
    X = X[X["pos"].notna()].dropna(subset=tp.PATTERN)
    tr = X[(X.index < SPLIT) & (X["conf"] < SPLIT)]
    te = X[X.index >= SPLIT]
    mu, sd = tr[tp.PATTERN].mean(), tr[tp.PATTERN].std().replace(0, 1)
    for name, lab in (("低檔 20% 區", lambda z: z["pos"] <= 0.2), ("高檔 20% 區", lambda z: z["pos"] >= 0.8)):
        m = LogisticRegression(C=0.1, max_iter=2000).fit((tr[tp.PATTERN] - mu) / sd, lab(tr))
        p = m.predict_proba((te[tp.PATTERN] - mu) / sd)[:, 1]
        y = lab(te).to_numpy()
        top = p >= np.quantile(p, 0.9)
        out[f"模型：{name}"] = {"AUC": float(roc_auc_score(y, p)), "平常比例": float(y.mean()), "前 10% 機率的實際比例": float(y[top].mean()),
                              "訓練筆數": int(len(tr)), "檢驗筆數": int(len(te))}
        print(f"模型 {name}：AUC {out[f'模型：{name}']['AUC']:.3f}，平常 {y.mean():.0%}，模型最有把握的 10% 實際 {y[top].mean():.0%}")
    # 模型能不能拿來交易：2021 起，低檔機率 ≥ 訓練期第 90 百分位 → 多方、高檔機率 ≥ 第 90 百分位 → 空方，其餘維持；
    # 用使用者的及格標準評分，和同一段期間的「漲跌 10% 轉折」與同樣切換次數的隨機切換比較
    models = {}
    for name, lab in (("low", lambda z: z["pos"] <= 0.2), ("high", lambda z: z["pos"] >= 0.8)):
        m = LogisticRegression(C=0.1, max_iter=2000).fit((tr[tp.PATTERN] - mu) / sd, lab(tr))
        q90 = float(np.quantile(m.predict_proba((tr[tp.PATTERN] - mu) / sd)[:, 1], 0.9))
        models[name] = (m, q90)
    tp.OOS = SPLIT.year
    g2 = {k: [] for k in ("模型訊號", "R3 漲跌 10% 轉折", "隨機切換")}
    for sid, (c, F, pts20, r3) in series.items():
        leg_list = tp.legs(pts20, str(SPLIT.date()), "2100-01-01")
        if not leg_list:
            continue
        ok = F.notna().all(axis=1)
        Z = ((F[ok] - mu) / sd)
        pl = pd.Series(models["low"][0].predict_proba(Z)[:, 1], index=Z.index).reindex(c.index).fillna(0)
        ph = pd.Series(models["high"][0].predict_proba(Z)[:, 1], index=Z.index).reindex(c.index).fillna(0)
        st = pd.Series(tp.hold_state((pl >= models["low"][1]).to_numpy(), (ph >= models["high"][1]).to_numpy()), index=c.index)
        n_sw = int((st[st.index >= SPLIT].diff().fillna(0) != 0).sum())
        for k, s_ in (("模型訊號", st), ("R3 漲跌 10% 轉折", r3), ("隨機切換", random_state(c.index, n_sw))):
            g2[k].extend(tp.grade(s_, c, leg_list)["各段"])
    out["2021 起"] = {}
    for k, g in g2.items():
        t = pd.DataFrame(g)
        out["2021 起"][k] = {"段數": int(len(t)), "及格率": float(t["及格"].mean()),
                            "進場及格率": float(t.get("進場及格", pd.Series(False)).fillna(False).mean()),
                            "出場及格率": float(t.get("出場及格", pd.Series(False)).fillna(False).mean())}
        r = out["2021 起"][k]
        print(f"2021 起 {k:<14} {r['段數']:,} 段：及格 {r['及格率']:.1%}（進場 {r['進場及格率']:.0%}、出場 {r['出場及格率']:.0%}）")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {OUT}")


if __name__ == "__main__":
    main()

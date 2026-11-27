"""每日風險報告：大盤與個股的最新風險預測，寫入 risk_predictions 資料表（紙上交易紀錄）。

只做「已通過驗證」或「有標明限制」的輸出：
- 大盤未來 20 日波動率預測（通過：比過去 20 日波動準）
- 大盤未來 10 日大漲機率（BSS > 0）、大跌機率（未通過，只作參考）
- 波動率目標部位（未通過夏普值門檻：只代表「維持 15% 波動」所需的持股比例，不是賺錢的建議）
- 個股未來 20 日波動率、極端漲跌機率（通過，驗證期與保留期都優於過去 60 日波動）

用法：ml/.venv/bin/python ml/risk_report.py
"""

from __future__ import annotations

import sqlite3

import pandas as pd

import market_risk as mr
import stock_model as s1
import stock_risk as sr

MODEL_VERSION = "risk-v1"


def market_latest() -> tuple[pd.Timestamp, dict]:
    df = mr.load()
    last = df.index[-1]
    row = df.loc[[last]]
    pred_vol = float(mr.vol_model(df, row)[0])
    p_down = float(mr.tail_model(mr.TAILS["大跌<-5%"])(df, row)[0])
    p_up = float(mr.tail_model(mr.TAILS["大漲>+3%"])(df, row)[0])
    history = mr.walk_forward(df, mr.tail_model(mr.TAILS["大跌<-5%"]))
    return last, {
        "pred_vol_20": pred_vol,
        "past_vol_20": float(df.at[last, "twii_vol_20"]),
        "p_down5_10": p_down,
        "p_up3_10": p_up,
        "exposure_vol_target": min(mr.MAX_EXPOSURE, mr.TARGET_VOL / pred_vol),
        "state": mr.risk_state(p_down, history),
    }


def stock_latest() -> tuple[pd.Timestamp, pd.DataFrame]:
    raw, _ = s1.load_panel()
    df = sr.build(raw)
    last = df["date"].max()
    today = df[df["date"] == last].copy()
    pv, pe = sr.fit_predict(df[df["day"] < today["day"].min() - sr.PURGE], today)
    return last, today.assign(pred_vol=pv, p_extreme=pe)


def save(rows: list[tuple]) -> None:
    con = sqlite3.connect(s1.DB)
    try:
        con.executemany(
            "INSERT OR REPLACE INTO risk_predictions (date, scope, id, metric, value, model_version) VALUES (?, ?, ?, ?, ?, ?)",
            rows,
        )
        con.commit()
    finally:
        con.close()


def main() -> None:
    m_date, m = market_latest()
    s_date, stocks = stock_latest()

    rows = [(str(m_date.date()), "market", "TAIEX", k, v, MODEL_VERSION) for k, v in m.items() if k != "state"]
    for _, r in stocks.iterrows():
        for metric, col in (("pred_vol_20", "pred_vol"), ("p_extreme_20", "p_extreme"), ("vol_60", "vol_60")):
            if pd.notna(r[col]):
                rows.append((str(s_date.date()), "stock", r["stock_id"], metric, float(r[col]), MODEL_VERSION))
    save(rows)

    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    names = dict(con.execute("SELECT stock_id, name FROM securities").fetchall())
    con.close()
    stocks["name"] = stocks["stock_id"].map(names).fillna("")

    print(f"# 風險報告（大盤資料到 {m_date.date()}，個股資料到 {s_date.date()}，{MODEL_VERSION}）\n")
    print(f"## 大盤：{m['state']}")
    print(f"- 預測未來 20 日波動率：{m['pred_vol_20']:.0%}（過去 20 日 {m['past_vol_20']:.0%}；平常約 15–20%）")
    print(f"- 未來 10 日大漲 > +3% 的機率：{m['p_up3_10']:.0%}（歷史平均約 22%）")
    print(f"- 未來 10 日大跌 < −5% 的機率：{m['p_down5_10']:.0%}（歷史平均約 5%；此項未通過驗證，只作參考）")
    print(f"- 維持 15% 波動所需持股比例：{m['exposure_vol_target']:.0%}（風險控制用，回測中不會提高報酬）\n")

    fmt = {"pred_vol": "{:.0%}".format, "vol_60": "{:.0%}".format, "p_extreme": "{:.0%}".format}
    cols = ["stock_id", "name", "industry", "pred_vol", "p_extreme"]
    header = {"stock_id": "代號", "name": "名稱", "industry": "產業", "pred_vol": "預測波動", "p_extreme": "極端漲跌機率"}
    print(f"## 個股（選股範圍 {len(stocks)} 檔；極端漲跌 = 未來 20 日超額報酬落在前後 10%，基準 10%）")
    print("高風險 10 檔（容易暴漲暴跌：部位要小、避免放空）：")
    print(stocks.nlargest(10, "pred_vol")[cols].rename(columns=header).to_string(index=False, formatters={header[k]: v for k, v in fmt.items() if k in header}))
    print("\n低風險 10 檔：")
    print(stocks.nsmallest(10, "pred_vol")[cols].rename(columns=header).to_string(index=False, formatters={header[k]: v for k, v in fmt.items() if k in header}))
    print(f"\n已寫入 risk_predictions：{len(rows)} 筆（之後可對照實際結果評估）")


if __name__ == "__main__":
    main()

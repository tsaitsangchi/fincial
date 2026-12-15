"""評估 risk_predictions 裡的預測：對照已實現的結果（紙上交易紀錄）。

日常評估已改用 Rust：`fincial evaluate`（輸出與本程式相同）；本程式保留 `--backfill`（研究用的歷史回補）。

- `--backfill`：用逐年 walk-forward 產生歷史的樣本外預測（大盤 2010 起、個股 2015 起），
  以版本名稱 `risk-v1-walkforward` 寫入，現在就能看到完整的歷史紀錄。
- 評估：每個模型版本分開計算，只用「結果已經實現」的預測（大盤 10 日、個股 20 日後）。
  · 大盤波動：log 波動誤差，與「過去 20 日波動」比較
  · 大盤大漲／大跌機率：BSS（與歷史頻率比較）
  · 個股波動：每日橫斷面 Spearman(預測, 實際)，與「過去 60 日波動」比較
  · 個股極端漲跌機率：BSS（基準 10%）

用法
  ml/.venv/bin/python ml/risk_evaluate.py --backfill   # 回補歷史（只需一次，重跑會覆蓋）
  ml/.venv/bin/python ml/risk_evaluate.py              # 評估所有版本
"""

from __future__ import annotations

import argparse
import sqlite3

import numpy as np
import pandas as pd

import market_risk as mr
import stock_model as s1
import stock_risk as sr

BACKFILL_VERSION = "risk-v1-walkforward"
UP_BASE, DOWN_BASE = 0.215, 0.05  # 歷史頻率（2010 起）


def backfill() -> None:
    mdf = mr.load()
    rows = []
    vol = mr.walk_forward(mdf, mr.vol_model)
    p_down = mr.walk_forward(mdf, mr.tail_model(mr.TAILS["大跌<-5%"]))
    p_up = mr.walk_forward(mdf, mr.tail_model(mr.TAILS["大漲>+3%"]))
    for d in vol.index:
        ds = str(d.date())
        rows += [(ds, "market", "TAIEX", "pred_vol_20", float(vol[d])),
                 (ds, "market", "TAIEX", "p_down5_10", float(p_down[d])),
                 (ds, "market", "TAIEX", "p_up3_10", float(p_up[d]))]
        if pd.notna(mdf.at[d, "twii_vol_20"]):
            rows.append((ds, "market", "TAIEX", "past_vol_20", float(mdf.at[d, "twii_vol_20"])))

    raw, _ = s1.load_panel()
    sdf = sr.build(raw)
    r = sr.walk_forward(sdf, range(2015, sdf["date"].dt.year.max() + 1))
    for metric, col in (("pred_vol_20", "pred_vol"), ("p_extreme_20", "p_extreme"), ("vol_60", "vol_60")):
        x = r.dropna(subset=[col])
        rows += list(zip(x["date"].dt.strftime("%Y-%m-%d"), ["stock"] * len(x), x["stock_id"], [metric] * len(x), x[col].astype(float)))

    con = sqlite3.connect(s1.DB)
    try:
        con.execute("DELETE FROM risk_predictions WHERE model_version = ?", (BACKFILL_VERSION,))
        con.executemany(
            "INSERT INTO risk_predictions (date, scope, id, metric, value, model_version) VALUES (?, ?, ?, ?, ?, ?)",
            [(*row, BACKFILL_VERSION) for row in rows],
        )
        con.commit()
    finally:
        con.close()
    print(f"已回補 {BACKFILL_VERSION}：{len(rows)} 筆")


def bss(p: pd.Series, y: pd.Series, base: float) -> float:
    return 1 - ((p - y) ** 2).mean() / ((base - y) ** 2).mean()


def evaluate() -> None:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    preds = pd.read_sql("SELECT date, scope, id, metric, value, model_version FROM risk_predictions", con)
    con.close()
    if preds.empty:
        raise SystemExit("risk_predictions 沒有資料：先執行 fincial risk 或 --backfill")
    preds["date"] = pd.to_datetime(preds["date"])

    mdf = mr.load()
    raw, _ = s1.load_panel()
    sdf = sr.build(raw)[["date", "stock_id", "future_vol", "extreme"]]

    for version, g in preds.groupby("model_version"):
        print(f"\n== {version}（{g['date'].min().date()} ~ {g['date'].max().date()}）")
        m = g[g["scope"] == "market"].pivot_table(index="date", columns="metric", values="value")
        if not m.empty:
            m = m.join(mdf[["future_vol", "fwd_10"]], how="left")
            done_vol = m.dropna(subset=["future_vol", "pred_vol_20"])
            done_tail = m.dropna(subset=["fwd_10"])
            print(f"  大盤：{len(m)} 天，其中波動已實現 {len(done_vol)} 天、10 日報酬已實現 {len(done_tail)} 天")
            if len(done_vol) >= 20:
                err = np.sqrt(((np.log(done_vol["pred_vol_20"]) - np.log(done_vol["future_vol"])) ** 2).mean())
                naive = done_vol.dropna(subset=["past_vol_20"])
                err_n = np.sqrt(((np.log(naive["past_vol_20"]) - np.log(naive["future_vol"])) ** 2).mean())
                print(f"    波動 log 誤差：模型 {err:.3f}、過去 20 日波動 {err_n:.3f}")
            if len(done_tail) >= 20:
                print(f"    大漲 > +3% 機率 BSS {bss(done_tail['p_up3_10'], (done_tail['fwd_10'] > 0.03).astype(float), UP_BASE):+.3f}；"
                      f"大跌 < −5% 機率 BSS {bss(done_tail['p_down5_10'], (done_tail['fwd_10'] < -0.05).astype(float), DOWN_BASE):+.3f}")

        s = g[g["scope"] == "stock"].pivot_table(index=["date", "id"], columns="metric", values="value").reset_index()
        # AI 核心的波動（ai-vol-v1，2026-12-15 起；和 Rust 的 fincial evaluate 一樣當成波動的預測）只有波動，沒有暴漲暴跌的機會
        s = s.rename(columns={"ai_vol_20": "pred_vol_20"})
        if not s.empty:
            s = s.rename(columns={"id": "stock_id"}).merge(sdf, on=["date", "stock_id"], how="left")
            done = s.dropna(subset=["future_vol"])
            print(f"  個股：{len(s)} 筆，其中已實現 {len(done)} 筆")
            if done["date"].nunique() >= 5:
                corr = done.groupby("date").apply(lambda x: pd.Series({
                    "模型": x["pred_vol_20"].corr(x["future_vol"], method="spearman"),
                    "過去60日波動": x["vol_60"].corr(x["future_vol"], method="spearman") if "vol_60" in x else np.nan,
                }))
                by_year = corr.groupby(corr.index.year).mean()
                print(f"    波動排名相關（每日 Spearman 平均）：模型 {corr['模型'].mean():+.3f}、過去 60 日波動 {corr['過去60日波動'].mean():+.3f}")
                if len(by_year) > 1:
                    print("    各年：" + "  ".join(f"{y}:{a:+.3f}/{b:+.3f}" for y, (a, b) in by_year.iterrows()))
                if "p_extreme_20" in done:
                    e = done.dropna(subset=["extreme", "p_extreme_20"])
                    print(f"    極端漲跌機率 BSS：{bss(e['p_extreme_20'], e['extreme'], 0.1):+.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backfill", action="store_true")
    args = ap.parse_args()
    if args.backfill:
        backfill()
    evaluate()


if __name__ == "__main__":
    main()

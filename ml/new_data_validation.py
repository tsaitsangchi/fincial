"""新資料的驗證：台指選擇權（Put/Call、外資部位）與個股外資持股比例。

事先設定（寫好這支程式時資料還在下載，尚未看過任何結果）

A. 大盤方向（選擇權特徵）：只用 7 個新特徵（opt_*）的邏輯迴歸（C = 0.1），預測未來
   10 日、20 日上漲。驗證期 2010–2022 逐年 walk-forward，訓練與測試間隔 h + 5 日。
   門檻：BSS > 0，且 AUC 的 95% 下界 > 0.5（樣本數以有效樣本數 n / h 計）。
B. 大盤事件（描述，|t| > 2 才算顯著）：Put/Call 未平倉比、外資選擇權偏多程度，
   落在過去 250 日的前 10%／後 10% 之後 20 日的超額報酬。
C. 個股外資持股：
   - 單一因子：foreign_ratio_chg_20、foreign_ratio_chg_60 的 Rank IC 與十分位「平均」超額報酬（描述）。
   - 組合（門檻依據）：每月第一個交易日做多 foreign_ratio_chg_60 最高的 20%（等權重），
     與 100 檔等權重比較，成本同前幾輪；驗證期 2015–2022。
     門檻：年化淨超額 ≥ +3%、正年數 ≥ 6/8、夏普值 ≥ 0.5。
- 大盤與個股的保留期都已用過；通過者以 ≥ 3 個月紙上交易確認。

用法：ml/.venv/bin/python ml/new_data_validation.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import cycle_diagnostics as cd
import direction_experiments as de
import market_model as mm
import stock_model as s1
import stock_slow as ss
import stock_weighted as s3

OPT = ["opt_pc_volume_5", "opt_pc_volume_20", "opt_pc_oi", "opt_pc_oi_chg_5",
       "opt_foreign_net_call_oi", "opt_foreign_net_put_oi", "opt_foreign_bias"]
LAST_VALID = 2022


def market_direction() -> None:
    print("== A. 大盤方向：只用選擇權特徵（驗證期 2010–2022）")
    for h in (10, 20):
        df, feats, _ = mm.load(mm.DB, h)
        missing = [f for f in OPT if f not in feats]
        if missing:
            raise SystemExit(f"大盤特徵缺少 {missing}：請先執行 fincial market-features（v3）")
        first = {f: df[f].first_valid_index() for f in OPT}
        cands = [mm.Candidate("氣候值", OPT, mm.Climatology), mm.Candidate("LR 選擇權特徵", OPT, mm.logistic(0.1))]
        t = de.evaluate(df, cands, h, LAST_VALID)
        t["通過"] = (t["BSS"] > 0) & (t["AUC下界"] > 0.5)
        print(f"  {h} 日：")
        print(t[["列數", "BSS", "AUC", "AUC下界", "通過"]].to_string(float_format=lambda v: f"{v:+.4f}"))
    print("  特徵起始日：" + "、".join(f"{k} {v.date() if v is not None else '無'}" for k, v in first.items()))


def market_events() -> None:
    print("\n== B. 大盤事件（2010–2022，事件間隔 ≥ 20 日）")
    df, _, _ = mm.load(mm.DB, 20)
    df = df.loc["2010-01-01":f"{LAST_VALID}-12-31"]
    fwd = df["fwd_ret"]
    rows = []
    for f in ("opt_pc_oi", "opt_pc_volume_20", "opt_foreign_bias"):
        x = df[f]
        hi = x > x.rolling(250, min_periods=120).quantile(0.9)
        lo = x < x.rolling(250, min_periods=120).quantile(0.1)
        for name, mask in ((f"{f} 前 10%", hi), (f"{f} 後 10%", lo)):
            ev = [i for i in cd.non_overlapping(mask.fillna(False), 20) if pd.notna(fwd.iloc[i])]
            v = fwd.iloc[ev]
            t = (v.mean() - fwd.mean()) / (fwd.std() / np.sqrt(len(v))) if len(v) > 1 else np.nan
            rows.append({"訊號": name, "次數": len(v), "20日超額": v.mean() - fwd.mean(), "t": t})
    print(pd.DataFrame(rows).set_index("訊號").to_string(formatters={"次數": "{:.0f}".format, "20日超額": "{:+.2%}".format, "t": "{:+.2f}".format}))


def stock_foreign() -> None:
    print("\n== C. 個股外資持股（2015–2022）")
    raw, feats = s1.load_panel()
    if "foreign_ratio_chg_60" not in feats:
        raise SystemExit("個股面板沒有外資持股特徵：請先執行 fincial stock-features（v5）")
    x = raw[(raw["date"].dt.year >= 2015) & (raw["date"].dt.year <= LAST_VALID)].copy()
    x["day"] = x["date"].rank(method="dense").astype(int)
    s = x[x["day"] % 5 == 0]
    for f in ("foreign_ratio", "foreign_ratio_chg_20", "foreign_ratio_chg_60"):
        ics = []
        for h in (20, 40):
            tmp = s[["date", f, f"excess_{h}"]].rename(columns={f"excess_{h}": "excess_10"})
            ics.append(s1.daily_ic(tmp, f, "excess_10").mean())
        d = s.dropna(subset=[f, "excess_20"]).copy()
        d["dec"] = d.groupby("date")[f].rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
        m = d.groupby("dec")["excess_20"].mean()
        print(f"  {f:<22} IC20 {ics[0]:+.4f}  IC40 {ics[1]:+.4f}  十分位平均超額（高−低）{m.get(10) - m.get(1):+.2%}")
        coverage = raw[f].notna().mean()
    print(f"  外資持股欄位覆蓋率：{coverage:.0%}")

    data = s1.prepare(raw, feats)
    data["fwd_ret_1"] = raw["fwd_ret_1"].to_numpy()
    r = data[(data["date"].dt.year >= 2015) & (data["date"].dt.year <= LAST_VALID)][["date", "day", "stock_id", "shortable", *s1.META_COLS, "fwd_ret_1"]].copy()
    r["score"] = raw.loc[r.index, "foreign_ratio_chg_60"].to_numpy()
    r["score"] = r.groupby("date")["score"].transform(lambda v: (v.rank(pct=True) > 0.8).astype(float) - 0.5)
    p = ss.simulate_monthly(r, long_only=True)
    res, per_year = s3.summarize(p, s3.Config(1.0, True))
    passed = res["淨報酬/年"] >= 0.03 and (per_year > 0).sum() >= 6 and res["夏普值"] >= 0.5
    print("  組合：每月做多外資持股 60 日增加最多的 20%（相對等權重，已扣成本）")
    print("  " + "  ".join(f"{k} {v:+.2%}" if isinstance(v, float) and k != "夏普值" else f"{k} {v}" for k, v in res.items() if k != "通過"))
    print("  各年：" + "  ".join(f"{y}:{v:+.2%}" for y, v in per_year.items()))
    print(f"  門檻：{'通過' if passed else '未通過'}")


def main() -> None:
    pd.set_option("display.width", 200)
    market_direction()
    market_events()
    stock_foreign()


if __name__ == "__main__":
    main()

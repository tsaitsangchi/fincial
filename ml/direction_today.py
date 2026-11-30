"""今天的大盤方向預測（10 日、20 日上漲機率），附上每個模型的歷史可行機率。

模型用全部已實現的資料訓練（與 walk-forward 相同的模型設定），預測最新一天。
可行機率取自 data/feasibility.json（ml/feasibility.py：依預測進出場，相對一直持有的超額 > 0 的機率）。

用法：ml/.venv/bin/python ml/direction_today.py
"""

from __future__ import annotations

import json
from pathlib import Path

import market_model as mm

FEAS = Path("data/feasibility.json")
OUT = Path("data/direction_today.json")


def main() -> None:
    feas = json.loads(FEAS.read_text())["market"] if FEAS.exists() else {}
    out = {}
    for h in (10, 20):
        df, feats, _ = mm.load(mm.DB, h)
        core = [f for f in feats if f not in mm.FUTURES]
        last = df.index[-1]
        train = df.iloc[:-h].dropna(subset=["y"])
        clim = float(train["y"].mean())
        res = {"資料日期": str(last.date()), "歷史上漲比例": clim}
        for name, cand in (("趨勢邏輯迴歸", mm.Candidate("趨勢", mm.TREND, mm.logistic(1.0))),
                           ("邏輯迴歸（全部特徵）", mm.Candidate("LR", core, mm.logistic(0.05))),
                           ("GBDT（全部特徵）", mm.Candidate("GBDT", core, mm.gbdt))):
            usable = [f for f in cand.features if train[f].notna().any()]
            model = cand.make().fit(train[usable], train["y"])
            p = float(model.predict_proba(df.loc[[last], usable])[0, 1])
            f = feas.get(str(h), {}).get(name, {}).get("合計", {})
            trade = f.get("交易", {}).get("持有／空手｜台指期", {})
            res[name] = {"上漲機率": p, "看法": "偏多" if p > clim else "偏空",
                         "預測準確度 P(AUC>0.5)": f.get("P(AUC>0.5)"), "依預測進出場的可行機率": trade.get("可行機率"),
                         "依預測進出場的年化超額": trade.get("年化超額")}
        out[str(h)] = res
        print(f"\n== 大盤 {h} 日（資料到 {last.date()}；歷史上漲比例 {clim:.0%}）")
        for name in ("趨勢邏輯迴歸", "邏輯迴歸（全部特徵）", "GBDT（全部特徵）"):
            r = res[name]
            fp = r["依預測進出場的可行機率"]
            print(f"  {name}：上漲機率 {r['上漲機率']:.0%}（{r['看法']}）｜歷史上依它進出場的可行機率 "
                  f"{'-' if fp is None else f'{fp:.0%}'}、年化超額 {'-' if r['依預測進出場的年化超額'] is None else format(r['依預測進出場的年化超額'], '+.1%')}")
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()

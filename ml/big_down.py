"""大盤 10 日大跌（< −5%）機率模型（事先設定 docs/preregistration/big_down_model.md）。

walk-forward 檢驗後，用全部資料訓練上線模型，係數寫入 data/big_down_model.json（ml/paper_trade.py 使用）。
用法：ml/.venv/bin/python ml/big_down.py
"""

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import market_model as mm  # noqa: E402
import market_risk as mr  # noqa: E402
import model_history as mh  # noqa: E402
import stock_model as s1  # noqa: E402

OUT = Path("data/big_down_model.json")
FEATS = ["twii_vol_20", "twii_vol_ratio", "twii_drawdown_250", "twii_gap_ma200", "foreign_net_20",
         "opt_pc_oi", "opt_pc_volume_5", "fut_basis", "vix", "vix_chg_5", "sox_ret_20", "usd_twd_chg_20"]
H, C = 10, 0.1


def data() -> pd.DataFrame:
    m, _, _ = mm.load(mm.DB, 10)
    r = mr.load()[["fwd_10"]]
    d = m[FEATS].join(r, how="inner")
    d["y"] = (d["fwd_10"] < -0.05).astype(float).where(d["fwd_10"].notna())
    return d


def fit(train: pd.DataFrame):
    X = train[FEATS].ffill().fillna(train[FEATS].median())
    mu, sd = X.mean(), X.std().replace(0, 1)
    m = LogisticRegression(C=C, max_iter=2000).fit((X - mu) / sd, train["y"])
    return m, mu, sd


def predict(model, mu, sd, X: pd.DataFrame) -> np.ndarray:
    X = X[FEATS].ffill().fillna(mu)
    return model.predict_proba((X - mu) / sd)[:, 1]


def boot(d: np.ndarray) -> float:
    return fs.boot_p(d)


def main() -> None:
    if "--if-stale" in sys.argv and not mh.stale(OUT):
        print(f"{OUT} 在 {mh.RETRAIN_DAYS} 天內訓練過，略過")
        return
    d = data()
    lab = d.dropna(subset=["y"])
    preds = []
    for year in range(2012, int(d.index.year.max()) + 1):
        test = d[d.index.year == year]
        train = lab[lab.index < pd.Timestamp(f"{year}-01-01")].iloc[:-H]  # 扣掉最後 10 天（標籤會用到當年）
        model, mu, sd = fit(train)
        preds.append(pd.DataFrame({"p": predict(model, mu, sd, test), "base": float(train["y"].mean())}, index=test.index))
    p = pd.concat(preds).join(d[["y"]])
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    old = pd.read_sql("SELECT date, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'market' "
                      "AND metric = 'p_down5_10'", con)
    con.close()
    old["date"] = pd.to_datetime(old["date"])
    p = p.join(old.set_index("date")["value"].rename("old"))
    t = p.dropna(subset=["y"]).iloc[::H]
    y = t["y"].to_numpy()
    res = {"期數": int(len(t)), "大跌次數": int(y.sum()), "大跌比例": float(y.mean())}
    for name, ref in (("歷史頻率", t["base"].to_numpy()), ("固定 5%", np.full(len(t), 0.05))):
        diff = (ref - y) ** 2 - (t["p"].to_numpy() - y) ** 2
        res[f"vs {name}"] = {"Brier 模型": float(np.mean((t['p'] - y) ** 2)), "Brier 比較": float(np.mean((ref - y) ** 2)), "可行機率": boot(diff)}
    o = t.dropna(subset=["old"])
    yo = o["y"].to_numpy()
    res["vs 現有風險模型（2015 起）"] = {"期數": int(len(o)), "Brier 模型": float(np.mean((o["p"] - yo) ** 2)),
                                  "Brier 現有": float(np.mean((o["old"] - yo) ** 2)),
                                  "可行機率": boot((o["old"].to_numpy() - yo) ** 2 - (o["p"].to_numpy() - yo) ** 2)}
    q = pd.qcut(t["p"], 5, labels=False, duplicates="drop")
    res["校準"] = [[float(t["p"][q == k].mean()), float(t["y"][q == k].mean()), int((q == k).sum())] for k in sorted(set(q))]
    res["放上頁面"] = bool(res["vs 歷史頻率"]["可行機率"] >= 0.8)
    model, mu, sd = fit(lab.iloc[:-H] if len(lab) > H else lab)
    res["上線模型"] = {"features": FEATS, "coef": list(map(float, model.coef_[0])), "intercept": float(model.intercept_[0]),
                    "mean": list(map(float, mu)), "std": list(map(float, sd)), "base": float(lab["y"].mean())}
    latest = d[FEATS].ffill().iloc[[-1]]  # 與訓練相同：缺值沿用前一天
    res["最新"] = {"date": str(latest.index[0].date()), "p": float(predict(model, mu, sd, latest)[0])}
    res["trained_on"] = str(pd.Timestamp.today().date())
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    mh.record("大盤大跌模型", res["放上頁面"], {"可行機率": res["vs 歷史頻率"]["可行機率"], "期數": res["期數"], "最新": res["最新"]["p"]})
    print(f"樣本外 2012 起：{res['期數']} 期、大跌 {res['大跌次數']} 次（{res['大跌比例']:.1%}）")
    for k in ("vs 歷史頻率", "vs 固定 5%", "vs 現有風險模型（2015 起）"):
        print(f"  {k}：{res[k]}")
    print("  校準（預測→實際，筆數）：" + "、".join(f"{a:.1%}→{b:.1%}（{n}）" for a, b, n in res["校準"]))
    print(f"放上頁面：{res['放上頁面']}；最新 {res['最新']}")


if __name__ == "__main__":
    main()

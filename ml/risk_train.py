"""訓練風險模型並把係數寫入 risk_models（Rust 的 `fincial risk` 讀取係數做每日推論）。

模型規格（JSON）：
  {"kind": "linear_log" | "logistic", "intercept": b,
   "terms": [{"feature", "impute", "transform": "log"|"raw", "clip_min", "mean", "scale", "coef"}],
   "extra": {...}}
每一項的計算順序：缺值補 impute → 下限 clip_min → log（若 transform = log）
→ 標準化 (x − mean) / scale（若有）→ 乘 coef。
linear_log：exp(b + Σ)；logistic：1 / (1 + exp(−(b + Σ)))。

另外輸出 data/risk_reference.json：用 scikit-learn 模型本身算出的最新一天預測，
供 `ml/risk_parity.py` 比對 Rust 的結果是否一致。

用法：ml/.venv/bin/python ml/risk_train.py
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

import market_model as mm
import market_risk as mr
import stock_model as s1
import stock_risk as sr

REFERENCE = Path("data/risk_reference.json")
FAMILY = "risk-v1"


def term(feature, coef, impute, transform="raw", clip_min=None, mean=None, scale=None) -> dict:
    return {"feature": feature, "coef": float(coef), "impute": float(impute), "transform": transform,
            "clip_min": clip_min, "mean": None if mean is None else float(mean), "scale": None if scale is None else float(scale)}


def market_models(df: pd.DataFrame) -> tuple[dict, dict]:
    specs, ref = {}, {}
    last = df.loc[[df.index[-1]]]

    # 波動率：與 market_risk.vol_model 相同
    med = df[mr.VOL_FEATURES].median()
    tr = df.dropna(subset=["future_vol", *mr.VOL_FEATURES])
    x = np.column_stack([np.log(tr["twii_vol_20"]), np.log(tr["twii_vol_60"]), np.log(tr["vix"]), tr["twii_range_20"]])
    m = LinearRegression().fit(x, np.log(tr["future_vol"]))
    names = [("twii_vol_20", "log"), ("twii_vol_60", "log"), ("vix", "log"), ("twii_range_20", "raw")]
    specs["market_vol"] = {
        "kind": "linear_log",
        "intercept": float(m.intercept_),
        "terms": [term(f, c, med[f], t) for (f, t), c in zip(names, m.coef_)],
        "extra": {"target_vol": mr.TARGET_VOL, "max_exposure": mr.MAX_EXPOSURE},
    }
    ref["market_vol"] = float(mr.vol_model(df, last)[0])

    # 極端行情機率：與 market_risk.tail_model 相同（補值 → 標準化 → 邏輯迴歸）
    for key, label in (("market_p_down", "大跌<-5%"), ("market_p_up", "大漲>+3%")):
        trd = df.dropna(subset=["fwd_10"])
        pipe = mm.logistic(0.1)().fit(trd[mr.VOL_FEATURES], mr.TAILS[label](trd["fwd_10"]).astype(float))
        imp, sc, lr = pipe.named_steps.values()
        specs[key] = {
            "kind": "logistic",
            "intercept": float(lr.intercept_[0]),
            "terms": [term(f, c, i, mean=mu, scale=s) for f, c, i, mu, s in zip(mr.VOL_FEATURES, lr.coef_[0], imp.statistics_, sc.mean_, sc.scale_)],
            "extra": {},
        }
        ref[key] = float(pipe.predict_proba(last[mr.VOL_FEATURES])[0, 1])

    # 風險狀態門檻：大跌機率在 walk-forward 歷史中的 70%、90% 分位
    history = mr.walk_forward(df, mr.tail_model(mr.TAILS["大跌<-5%"]))
    specs["market_p_down"]["extra"] = {"state_q70": float(history.quantile(0.7)), "state_q90": float(history.quantile(0.9))}
    return specs, ref


def stock_models(df: pd.DataFrame) -> tuple[dict, dict]:
    last = df["date"].max()
    today = df[df["date"] == last]
    train = df[df["day"] < today["day"].min() - sr.PURGE]
    med = train[sr.LOG_FEATS + sr.RAW_FEATS].median()
    feats = [(f, "log", 1e-4) for f in sr.LOG_FEATS] + [(f, "raw", None) for f in sr.RAW_FEATS]

    tr = train.dropna(subset=["future_vol"])
    vol = LinearRegression().fit(sr.design(tr, med), np.log(tr["future_vol"]))
    te = train.dropna(subset=["extreme"])
    ext = LogisticRegression(C=0.1, max_iter=2000).fit(sr.design(te, med), te["extreme"])

    def spec(kind, intercept, coefs):
        return {"kind": kind, "intercept": float(intercept),
                "terms": [term(f, c, med[f], t, clip) for (f, t, clip), c in zip(feats, coefs)], "extra": {}}

    specs = {"stock_vol": spec("linear_log", vol.intercept_, vol.coef_), "stock_extreme": spec("logistic", ext.intercept_[0], ext.coef_[0])}
    x = sr.design(today, med)
    ref = {
        "date": str(last.date()),
        "stock_vol": dict(zip(today["stock_id"], map(float, np.exp(vol.predict(x))))),
        "stock_extreme": dict(zip(today["stock_id"], map(float, ext.predict_proba(x)[:, 1]))),
    }
    return specs, ref


def main() -> None:
    mdf = mr.load()
    raw, _ = s1.load_panel()
    sdf = sr.build(raw)
    m_specs, m_ref = market_models(mdf)
    s_specs, s_ref = stock_models(sdf)

    trained = {**{k: str(mdf.index[-1].date()) for k in m_specs}, **{k: s_ref["date"] for k in s_specs}}
    version = f"{FAMILY}-{min(trained.values()).replace('-', '')}"
    con = sqlite3.connect(s1.DB)
    try:
        con.execute("DELETE FROM risk_models WHERE model_version = ?", (version,))
        con.executemany(
            "INSERT INTO risk_models (model_version, name, trained_through, spec) VALUES (?, ?, ?, ?)",
            [(version, name, trained[name], json.dumps(spec, ensure_ascii=False)) for name, spec in {**m_specs, **s_specs}.items()],
        )
        con.commit()
    finally:
        con.close()
    REFERENCE.write_text(json.dumps({"model_version": version, "market_date": str(mdf.index[-1].date()), **m_ref, **s_ref}, ensure_ascii=False, indent=1))
    print(f"已寫入 risk_models：{version}，{len(m_specs) + len(s_specs)} 個模型（{', '.join({**m_specs, **s_specs})}）")
    print(f"參考預測：{REFERENCE}（大盤 {mdf.index[-1].date()}、個股 {s_ref['date']} × {len(s_ref['stock_vol'])} 檔）")


if __name__ == "__main__":
    main()

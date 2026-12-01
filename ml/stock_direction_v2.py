"""個股方向模型 v2 檢驗（事先設定 docs/preregistration/stock_direction_v2.md 之後才跑）。

v1 = 邏輯迴歸 11 個特徵；v2a = 邏輯迴歸 17 個特徵；v2b = GBDT 17 個特徵。訓練 2015–2022、檢驗 2023 起，比較每月 Brier。
結果寫入 data/stock_direction_v2.json；通過時由 ml/stock_direction.py 讀取設定改用（只在這裡判定）。
用法：ml/.venv/bin/python ml/stock_direction_v2.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import stock_direction as sd  # noqa: E402

OUT = Path("data/stock_direction_v2.json")
EXTRA = ["sbl_ratio", "lend_fee_20", "ind_rel_20", "foreign_net_20", "eps_yoy", "gross_margin_chg_yoy"]


def main() -> None:
    v1 = list(sd.RANKED)
    sd.RANKED = v1 + EXTRA  # dataset() 依 RANKED 取特徵
    d = sd.dataset()
    tr, te = d[d["date"] < sd.SPLIT], d[d["date"] >= sd.SPLIT]
    c1, c2 = [f"f_{f}" for f in v1], [f"f_{f}" for f in v1 + EXTRA]
    models = {
        "v1": (LogisticRegression(C=1.0, max_iter=1000), c1),
        "v2a": (LogisticRegression(C=1.0, max_iter=1000), c2),
        "v2b": (HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=200, l2_regularization=1.0,
                                               random_state=0), c2),
    }
    y = te["beat"].to_numpy()
    preds, out = {}, {"檢驗筆數": int(len(te)), "月數": int(te["date"].nunique())}
    for k, (m, cols) in models.items():
        m.fit(tr[cols], tr["beat"])
        p = m.predict_proba(te[cols])[:, 1]
        preds[k] = p
        cal = sd.calibration(p, y)
        out[k] = {"AUC": float(roc_auc_score(y, p)), "Brier": float(np.mean((p - y) ** 2)), "校準": cal,
                  "校準 ±5 點": all(abs(c["預測"] - c["實際"]) <= 0.05 for c in cal)}
    months = te["date"].to_numpy()
    for k in ("v2a", "v2b"):
        diff = pd.Series((preds["v1"] - y) ** 2 - (preds[k] - y) ** 2).groupby(months).mean().to_numpy()
        out[k]["P(較 v1 準)"] = fs.boot_p(diff)
        out[k]["通過"] = bool(out[k]["P(較 v1 準)"] >= 0.8 and out[k]["校準 ±5 點"])
    passed = [k for k in ("v2a", "v2b") if out[k]["通過"]]
    out["採用"] = max(passed, key=lambda k: out[k]["P(較 v1 準)"]) if passed else "v1"
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    for k in models:
        r = out[k]
        extra = f"｜P(較 v1 準) {r['P(較 v1 準)']:.0%}" if "P(較 v1 準)" in r else ""
        print(f"{k}：AUC {r['AUC']:.3f}、Brier {r['Brier']:.4f}、校準 ±5 點 {r['校準 ±5 點']}{extra}")
        print("   校準：" + "、".join(f"{c['預測']:.0%}→{c['實際']:.0%}" for c in r["校準"]))
    print(f"採用：{out['採用']}")


if __name__ == "__main__":
    main()

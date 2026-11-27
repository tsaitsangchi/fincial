"""一致性檢查：Rust `fincial risk` 寫入的預測，必須與 Python（scikit-learn）模型本身的預測相同。

先執行 ml/risk_train.py（產生 data/risk_reference.json），再執行 fincial risk，最後執行本程式。
"""

from __future__ import annotations

import json
import sqlite3
import sys

import stock_model as s1
from risk_train import REFERENCE

TOLERANCE = 1e-9  # 相對誤差


def main() -> int:
    ref = json.loads(REFERENCE.read_text())
    version = ref["model_version"]
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    rows = con.execute(
        "SELECT date, scope, id, metric, value FROM risk_predictions WHERE model_version = ?", (version,)
    ).fetchall()
    con.close()
    got = {(scope, id_, metric): (date, value) for date, scope, id_, metric, value in rows}

    checks = [
        (("market", "TAIEX", "pred_vol_20"), ref["market_vol"], ref["market_date"]),
        (("market", "TAIEX", "p_down5_10"), ref["market_p_down"], ref["market_date"]),
        (("market", "TAIEX", "p_up3_10"), ref["market_p_up"], ref["market_date"]),
    ]
    checks += [(("stock", k, "pred_vol_20"), v, ref["date"]) for k, v in ref["stock_vol"].items()]
    checks += [(("stock", k, "p_extreme_20"), v, ref["date"]) for k, v in ref["stock_extreme"].items()]

    worst, missing = 0.0, []
    for key, expected, date in checks:
        if key not in got or got[key][0] != date:
            missing.append(key)
            continue
        worst = max(worst, abs(got[key][1] - expected) / max(abs(expected), 1e-12))
    print(f"模型 {version}：比對 {len(checks)} 個預測，缺少 {len(missing)} 個，最大相對誤差 {worst:.2e}")
    ok = not missing and worst < TOLERANCE
    print("一致" if ok else f"不一致（容許 {TOLERANCE:g}）：{missing[:5]}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""訓練一致性檢查：Rust `fincial train` 的係數與預測，必須與 scikit-learn（ml/risk_train.py 的同一套程式）相同。

先執行：fincial train --dry-run --out data/rust_train.json（或不加 --dry-run 直接寫入），再執行本程式。

容許誤差
- 補值、平均、標準差、最小平方法的係數與預測：相對誤差 < 1e-8（精確解）
- 邏輯迴歸的預測與風險狀態門檻：相對誤差 < 1e-4

邏輯迴歸：scikit-learn 預設的 lbfgs（tol 1e-4）在收斂前就停止（2026-11-30 檢查：同一個目標函數下
Rust 牛頓法的值較低、梯度約 1e-7，scikit-learn 的梯度達 1.8）。所以這裡把 scikit-learn 的收斂條件收緊
（tol 1e-12、max_iter 100000）再比對，確認 Rust 解的是同一個最佳化問題。

用法：ml/.venv/bin/python ml/train_parity.py [data/rust_train.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import warnings

from sklearn.linear_model import LogisticRegression

import market_model as mm
import market_risk as mr
import risk_train as rt
import stock_model as s1
import stock_risk as sr

EXACT = 1e-8
LOGISTIC = 1e-4


class TightLogistic(LogisticRegression):
    """收緊收斂條件的 LogisticRegression（只用於一致性比對）。"""

    def __init__(self, C=1.0, max_iter=100000, tol=1e-12):
        super().__init__(C=C, max_iter=max_iter, tol=tol)


# market_model.logistic 與 risk_train 都在呼叫時才讀取這個名稱
mm.LogisticRegression = TightLogistic
rt.LogisticRegression = TightLogistic


def rel(a: float, b: float) -> float:
    return abs(a - b) / max(abs(b), 1e-12)


def main() -> int:
    warnings.filterwarnings("ignore", message=".*lbfgs failed to converge.*")
    path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/rust_train.json")
    rust = json.loads(path.read_text())
    mdf = mr.load()
    raw, _ = s1.load_panel()
    sdf = sr.build(raw)
    m_specs, m_ref = rt.market_models(mdf)
    s_specs, s_ref = rt.stock_models(sdf)
    py_specs = {**m_specs, **s_specs}
    py_ref = {**m_ref, **s_ref}

    problems = []
    if rust["market_date"] != str(mdf.index[-1].date()) or rust["date"] != s_ref["date"]:
        problems.append(f"資料日期不同：Rust {rust['market_date']}／{rust['date']}，Python {mdf.index[-1].date()}／{s_ref['date']}")

    print(f"{'模型':<14} {'截距':>10} {'係數':>10} {'補值':>10} {'標準化':>10} {'預測':>10}  （最大相對誤差）")
    for name, py in py_specs.items():
        rs = rust["specs"][name]
        tol = LOGISTIC if py["kind"] == "logistic" else EXACT
        feats = [t["feature"] for t in py["terms"]]
        if [t["feature"] for t in rs["terms"]] != feats or rs["kind"] != py["kind"]:
            problems.append(f"{name}：特徵或模型種類不同")
            continue
        e_int = rel(rs["intercept"], py["intercept"])
        e_coef = max(rel(r["coef"], p["coef"]) for r, p in zip(rs["terms"], py["terms"]))
        e_imp = max(rel(r["impute"], p["impute"]) for r, p in zip(rs["terms"], py["terms"]))
        e_std = max([rel(r[k], p[k]) for r, p in zip(rs["terms"], py["terms"]) for k in ("mean", "scale") if p[k] is not None] or [0.0])
        for r, p in zip(rs["terms"], py["terms"]):
            if (r["transform"], r["clip_min"]) != (p["transform"], p["clip_min"]):
                problems.append(f"{name}.{p['feature']}：轉換設定不同")
        if isinstance(py_ref[name], dict):
            e_pred = max(rel(rust["reference"][name][k], v) for k, v in py_ref[name].items())
            if set(rust["reference"][name]) != set(py_ref[name]):
                problems.append(f"{name}：預測的股票清單不同")
        else:
            e_pred = rel(rust["reference"][name], py_ref[name])
        print(f"{name:<14} {e_int:>10.1e} {e_coef:>10.1e} {e_imp:>10.1e} {e_std:>10.1e} {e_pred:>10.1e}")
        if max(e_imp, e_std) > EXACT:
            problems.append(f"{name}：補值或標準化不同（{max(e_imp, e_std):.1e}）")
        if e_pred > tol:
            problems.append(f"{name}：預測差距 {e_pred:.1e} 超過 {tol:g}")
        if py["kind"] != "logistic" and max(e_int, e_coef) > EXACT:
            problems.append(f"{name}：最小平方法係數不同（{max(e_int, e_coef):.1e}）")
        for k, v in py["extra"].items():
            e = rel(rust["specs"][name]["extra"].get(k, float("nan")), v)
            print(f"  {k}: Rust {rust['specs'][name]['extra'].get(k)}  Python {v}  相對誤差 {e:.1e}")
            if not e <= LOGISTIC:
                problems.append(f"{name}.{k} 差距 {e:.1e}")

    print("\n一致" if not problems else "\n不一致：\n  " + "\n  ".join(problems))
    return 0 if not problems else 1


if __name__ == "__main__":
    sys.exit(main())

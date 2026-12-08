"""大盤之後 5 個交易日：漲超過 2%、跌超過 2%、盤整（±2% 以內）的機會。

事先設定：docs/preregistration/market_3way_5d.md（2026-12-08，看結果之前寫好）。只跑一次：結果檔已經存在就不跑。
兩個邏輯迴歸（P(漲)、P(跌)），特徵和 20 日預警相同（turning_points.WARN_FEATS），每年重新訓練（horizon = 5）。
驗證期 2012–2022 兩個模型的可行機率都 ≥ 0.8，才跑一次保留期 2023 起（兩個 BSS 都 > 0 才算通過）。

在專案根目錄執行：ml/.venv/bin/python ml/market_3way_5d.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, "ml")
import market_model as mm  # noqa: E402
import turning_points as tp  # noqa: E402

H, K = 5, 0.02
OUT = Path("data/market_3way_5d.json")
VALID = ("2012-01-01", "2022-12-31")
HOLDOUT = ("2023-01-01", "2100-01-01")


def window(df: pd.DataFrame, lo: str, hi: str) -> pd.DataFrame:
    return df[(df.index >= pd.Timestamp(lo)) & (df.index <= pd.Timestamp(hi))].iloc[::H]


def score(df: pd.DataFrame, lo: str, hi: str) -> dict:
    t = window(df, lo, hi)
    bs_m = float(((t["p"] - t["y"]) ** 2).mean())
    bs_b = float(((t["b"] - t["y"]) ** 2).mean())
    diff = ((t["b"] - t["y"]) ** 2 - (t["p"] - t["y"]) ** 2).to_numpy()
    return {"期數": int(len(t)), "實際比例": float(t["y"].mean()), "平常比例（平均）": float(t["b"].mean()),
            "Brier 模型": bs_m, "Brier 平常": bs_b, "BSS": 1 - bs_m / bs_b, "可行機率": float(tp.fs.boot_p(diff)),
            "模型機率 5%–95%": [float(t["p"].quantile(0.05)), float(t["p"].quantile(0.95))]}


def main() -> None:
    if OUT.exists():
        sys.exit(f"{OUT} 已經存在：這個檢驗只跑一次（docs/preregistration/market_3way_5d.md）")
    tx, _, _ = tp.load()
    c = tx["close"]
    m, _, _ = mm.load(mm.DB, 10)
    W = m.reindex(c.index)[tp.WARN_FEATS]
    r5 = c.shift(-H) / c - 1
    ys = {"漲": (r5 >= K).where(r5.notna()), "跌": (r5 <= -K).where(r5.notna())}
    dfs = {}
    for name, y in ys.items():
        p, b = tp.walk_forward(W, y, None, horizon=H)
        dfs[name] = pd.DataFrame({"p": p, "b": b, "y": y}).dropna()
    valid = {n: score(df, *VALID) for n, df in dfs.items()}
    ok = all(v["可行機率"] >= 0.8 for v in valid.values())

    # 參考（不影響結論）：用 P(漲) − P(跌) 分 5 天後漲或跌
    j = pd.DataFrame({"up": dfs["漲"]["p"], "dn": dfs["跌"]["p"], "y": (r5 > 0).where(r5.notna())}).dropna()
    jv = window(j, *VALID)
    auc = float(roc_auc_score(jv["y"].astype(int), jv["up"] - jv["dn"]))
    flat = window(pd.DataFrame({"y": ((r5.abs() < K)).where(r5.notna())}).dropna(), *VALID)["y"].mean()

    out = {"rule": "docs/preregistration/market_3way_5d.md", "as_of": str(c.index[-1].date()), "門檻": K, "天數": H,
           "驗證 2012–2022": valid, "通過驗證": bool(ok),
           "參考：盤整的實際比例（驗證期）": float(flat),
           "參考：P(漲) − P(跌) 分漲跌的 AUC（驗證期）": auc}
    if ok:
        hold = {n: score(df, *HOLDOUT) for n, df in dfs.items()}
        out["保留 2023 起"] = hold
        out["通過"] = bool(all(v["BSS"] > 0 for v in hold.values()))
    else:
        out["保留 2023 起"] = "沒有通過驗證，沒有跑"
        out["通過"] = False
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))

    for part in ("驗證 2012–2022", "保留 2023 起"):
        v = out[part]
        print(part)
        if isinstance(v, str):
            print(" ", v)
            continue
        for n, s in v.items():
            print(f"  {n}：實際 {s['實際比例']:.1%}、平常 {s['平常比例（平均）']:.1%}、BSS {s['BSS']:+.3f}、"
                  f"可行機率 {s['可行機率']:.0%}、模型 {s['模型機率 5%–95%'][0]:.0%}–{s['模型機率 5%–95%'][1]:.0%}、{s['期數']} 期")
    print(f"參考：盤整的實際比例 {flat:.1%}；P(漲) − P(跌) 分漲跌 AUC {auc:.3f}")
    print("通過" if out["通過"] else "沒有通過")


if __name__ == "__main__":
    main()

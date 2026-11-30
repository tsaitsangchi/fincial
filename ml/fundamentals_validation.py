"""財報、借券、當沖、股利、外資持股特徵的驗證（事先設定；撰寫時 A 類資料仍在下載，未看過結果）。

1. 描述（無門檻）：每個新特徵與未來 20/40 日超額報酬的 Rank IC，以及十分位「平均」超額
   （高 − 低），驗證期 2015–2022。
2. 組合（門檻依據）：每月第一個交易日做多分數最高的 20%（等權重），與 100 檔等權重比較，
   成本同前幾輪。方向事先依文獻決定，不用資料挑選：
   Q 品質＋價值：+gross_margin_ttm、+roe_ttm、+ocf_to_assets_ttm、−accruals_ttm、
                 −debt_ratio、+eps_yoy、+cash_div_yield
   S 放空壓力（低者佳）：−sbl_ratio、−sbl_chg_20、−lend_fee_20、−day_trade_ratio_20
   F 外資增持：+foreign_ratio_chg_60
   分數 = 各成分當天百分位排名（缺值 0.5）的平均。
   門檻：年化淨超額 ≥ +3%、正年數 ≥ 6/8、夏普值 ≥ 0.5。
3. 個股保留期已用過；通過者以 ≥ 3 個月紙上交易確認。

用法：ml/.venv/bin/python ml/fundamentals_validation.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import stock_model as s1
import stock_slow as ss
import stock_weighted as s3

YEARS = (2015, 2022)
NEW = ["gross_margin_ttm", "op_margin_ttm", "roe_ttm", "roa_ttm", "eps_yoy", "gross_margin_chg_yoy", "debt_ratio",
       "ocf_to_assets_ttm", "accruals_ttm", "sbl_ratio", "sbl_chg_20", "lend_fee_20", "day_trade_ratio_20",
       "cash_div_yield", "foreign_ratio", "foreign_ratio_chg_20", "foreign_ratio_chg_60"]
COMPOSITES = {
    "Q 品質＋價值": {"gross_margin_ttm": 1, "roe_ttm": 1, "ocf_to_assets_ttm": 1, "accruals_ttm": -1,
                   "debt_ratio": -1, "eps_yoy": 1, "cash_div_yield": 1},
    "S 放空壓力低": {"sbl_ratio": -1, "sbl_chg_20": -1, "lend_fee_20": -1, "day_trade_ratio_20": -1},
    "F 外資增持": {"foreign_ratio_chg_60": 1},
}


def describe(raw: pd.DataFrame) -> None:
    x = raw[(raw["date"].dt.year >= YEARS[0]) & (raw["date"].dt.year <= YEARS[1])].copy()
    x["day"] = x["date"].rank(method="dense").astype(int)
    s = x[x["day"] % 5 == 0]
    rows = []
    for f in NEW:
        row = {"特徵": f, "覆蓋率": s[f].notna().mean()}
        for h in (20, 40):
            tmp = s[["date", f, f"excess_{h}"]].rename(columns={f"excess_{h}": "excess_10"})
            row[f"IC{h}"] = s1.daily_ic(tmp, f, "excess_10").mean()
        d = s.dropna(subset=[f, "excess_20"]).copy()
        if len(d):
            d["dec"] = d.groupby("date")[f].rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
            m = d.groupby("dec")["excess_20"].mean()
            row["十分位平均超額(高−低)"] = m.get(10, np.nan) - m.get(1, np.nan)
        rows.append(row)
    print("== 1. 單一特徵（2015–2022，描述）")
    print(pd.DataFrame(rows).set_index("特徵").to_string(float_format=lambda v: f"{v:+.4f}"))


def portfolios(raw: pd.DataFrame, feats: list[str]) -> None:
    data = s1.prepare(raw, feats)
    data["fwd_ret_1"] = raw["fwd_ret_1"].to_numpy()
    mask = (data["date"].dt.year >= YEARS[0]) & (data["date"].dt.year <= YEARS[1])
    base = data.loc[mask, ["date", "day", "stock_id", "shortable", *s1.META_COLS, "fwd_ret_1"]]
    print("\n== 2. 組合：每月做多分數最高 20%（相對等權重，已扣成本；門檻：年化 ≥ +3%、≥ 6/8 年、夏普 ≥ 0.5）")
    for name, comp in COMPOSITES.items():
        r = base.copy()
        score = sum(sign * (data.loc[mask, f"r_{f}"] - 0.5) for f, sign in comp.items()) / len(comp)
        r["score"] = score.to_numpy()
        r["score"] = r.groupby("date")["score"].transform(lambda v: (v.rank(pct=True) > 0.8).astype(float) - 0.5)
        p = ss.simulate_monthly(r, long_only=True)
        res, per_year = s3.summarize(p, s3.Config(1.0, True))
        passed = res["淨報酬/年"] >= 0.03 and (per_year > 0).sum() >= 6 and res["夏普值"] >= 0.5
        print(f"  {name}：淨超額 {res['淨報酬/年']:+.2%}/年、夏普 {res['夏普值']:.2f}、正年數 {res['正年數']}、"
              f"最大回落 {res['最大回落']:+.1%} → {'通過' if passed else '未通過'}")
        print("    各年：" + "  ".join(f"{y}:{v:+.1%}" for y, v in per_year.items()))


def main() -> None:
    pd.set_option("display.width", 200)
    raw, feats = s1.load_panel()
    missing = [f for f in NEW if f not in feats]
    if missing:
        raise SystemExit(f"個股面板缺少 {missing}：請先執行 fincial stock-features（v6）")
    describe(raw)
    portfolios(raw, feats)


if __name__ == "__main__":
    main()

"""個股模型第二輪：較長的持有期間與較大的籃子（事先設定，只測這些組合）。

第一輪發現排名訊號存在（IC ≈ 0.058），但每 10 天換股的成本吃掉了報酬。
本輪只改「持有期間」與「籃子大小」，模型（邏輯迴歸、GBDT）與特徵不變。

事先設定（執行前固定，不依結果調整）
- 持有期間 h ∈ {20, 40} 個交易日，每 h 天調整一次；標籤為 h 日報酬是否高於當天中位數。
- 籃子大小 n ∈ {10, 20}；換股緩衝 = 3n（持股仍在前 3n 名就續抱，與第一輪相同比例）。
- Purge：訓練集剔除測試期開始前 h + 5 個交易日內的列。
- 門檻（驗證期 2015–2022）：
  · IC：Rank IC 平均 > 0.02，且不重疊樣本（每 h 天一次）的 t 值 > 2
  · A 做多做空：扣成本後淨報酬差為正的年份 ≥ 6/8
  · B 只做多：做多籃子扣成本後相對選股範圍平均的超額報酬，為正的年份 ≥ 6/8
  通過 IC 門檻，且通過 A 或 B 其中之一，才算通過。
- 保留期只測一個候選：通過者中「該門檻的年化淨報酬」最高的那一個。

用法
  ml/.venv/bin/python ml/stock_round2.py              # 驗證期
  ml/.venv/bin/python ml/stock_round2.py --holdout    # 保留期：只評估驗證期選出的那一個
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

import stock_model as s1

HORIZONS = (20, 40)
BASKETS = (10, 20)
MODELS = {"邏輯迴歸": s1.logistic(0.05), "GBDT": s1.gbdt}
VALID_YEARS = range(2015, 2023)
MIN_POSITIVE_YEARS = 6
CHOICE_FILE = Path("data/stock_round2_choice.json")


@dataclass(frozen=True)
class Config:
    model: str
    horizon: int
    basket: int

    @property
    def name(self) -> str:
        return f"{self.model}｜{self.horizon}日｜{self.basket}檔"


def prepare(raw: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    """特徵排名只算一次；各天數的標籤另外加上。"""
    keep = ["date", "stock_id", "shortable", *s1.META_COLS]
    out = raw[keep].copy()
    out[[f"r_{f}" for f in feats]] = raw.groupby("date")[feats].rank(pct=True).fillna(0.5).to_numpy()
    for h in HORIZONS:
        fwd = raw[f"fwd_ret_{h}"]
        out[f"fwd_{h}"] = fwd
        out[f"excess_{h}"] = raw[f"excess_{h}"]
        out[f"beat_{h}"] = (fwd > fwd.groupby(raw["date"]).transform("median")).astype(float).where(fwd.notna())
    out["day"] = out["date"].rank(method="dense").astype(int)
    return out


def walk_forward(data: pd.DataFrame, feats: list[str], cfg: Config, years) -> pd.DataFrame:
    h = cfg.horizon
    out = []
    for y in years:
        test = data[data["date"].dt.year == y]
        if test.empty:
            continue
        train = data[data["day"] < test["day"].min() - (h + 5)].copy()
        train["beat"] = train[f"beat_{h}"]
        scored = test[["date", "day", "stock_id", "shortable", *s1.META_COLS, f"fwd_{h}", f"excess_{h}"]].copy()
        scored["score"] = MODELS[cfg.model](train, test, feats)
        out.append(scored)
    return pd.concat(out)


def portfolio(r: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    h, n = cfg.horizon, cfg.basket
    fwd = f"fwd_{h}"
    rows, prev_long, prev_short = [], set(), set()
    for d in sorted(r["day"].unique())[::h]:
        x = r[(r["day"] == d) & r[fwd].notna()]
        longs = s1.pick(x[x["entry_blocked_long"] != 1], prev_long, n, 3 * n, ascending=False)
        shorts = s1.pick(x[(x["entry_blocked_short"] != 1) & (x["shortable"] == 1)], prev_short, n, 3 * n, ascending=True)
        if len(longs) < n or len(shorts) < n:
            continue
        lset, sset = set(longs["stock_id"]), set(shorts["stock_id"])
        turn_l = 1.0 if not prev_long else len(lset - prev_long) / n
        turn_s = 1.0 if not prev_short else len(sset - prev_short) / n
        long_net = longs[fwd].mean() - turn_l * s1.LONG_ROUND_TRIP
        short_net = -shorts[fwd].mean() - turn_s * (s1.LONG_ROUND_TRIP + s1.SHORT_EXTRA)
        market = x[fwd].mean()
        rows.append({
            "date": x["date"].iloc[0],
            "spread": long_net + short_net,
            "long_excess": long_net - market,
            "turnover": (turn_l + turn_s) / 2,
            "hit": (longs[f"excess_{h}"] > 0).mean(),
        })
        prev_long, prev_short = lset, sset
    return pd.DataFrame(rows)


def evaluate(r: pd.DataFrame, cfg: Config) -> tuple[dict, pd.DataFrame]:
    h = cfg.horizon
    ic = s1.daily_ic(r, "score", f"excess_{h}")
    sample = ic.iloc[::h]
    t = sample.mean() / (sample.std(ddof=1) / np.sqrt(len(sample)))
    p = portfolio(r, cfg)
    per_year = p.groupby(p["date"].dt.year)[["spread", "long_excess"]].sum()
    k = 252 / h
    ic_ok = bool(ic.mean() > 0.02 and t > 2)
    pos_a, pos_b = int((per_year["spread"] > 0).sum()), int((per_year["long_excess"] > 0).sum())
    res = {
        "IC": ic.mean(),
        "IC_t": t,
        "做多做空淨/年": p["spread"].mean() * k,
        "A正年數": f"{pos_a}/{len(per_year)}",
        "只做多淨超額/年": p["long_excess"].mean() * k,
        "B正年數": f"{pos_b}/{len(per_year)}",
        "命中": p["hit"].mean(),
        "換股率": p["turnover"].mean(),
        "通過A": ic_ok and pos_a >= MIN_POSITIVE_YEARS,
        "通過B": ic_ok and pos_b >= MIN_POSITIVE_YEARS,
    }
    return res, per_year


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--holdout", action="store_true", help="在保留期評估驗證期選出的候選（只跑一次）")
    args = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")

    raw, feats = s1.load_panel()
    data = prepare(raw, feats)

    if args.holdout:
        if not CHOICE_FILE.exists():
            raise SystemExit("驗證期沒有通過的候選，不執行保留期")
        choice = json.loads(CHOICE_FILE.read_text())
        if choice.get("holdout_done"):
            raise SystemExit(f"保留期已經評估過（{choice['config']}），依規則不再重跑")
        cfg = Config(**choice["config"])
        years = range(s1.HOLDOUT_START, data["date"].dt.year.max() + 1)
        res, per_year = evaluate(walk_forward(data, feats, cfg, years), cfg)
        print(f"== 保留期 {years.start}–{years.stop - 1}：{cfg.name}（驗證期依 {choice['gate']} 選出）")
        print(pd.Series(res).to_string())
        print("\n各年：")
        print(per_year.to_string())
        choice["holdout_done"] = True
        choice["holdout_result"] = {k: (v if isinstance(v, (bool, str)) else float(v)) for k, v in res.items()}
        CHOICE_FILE.write_text(json.dumps(choice, ensure_ascii=False, indent=2))
        return

    print(f"驗證期 {VALID_YEARS.start}–{VALID_YEARS.stop - 1}；{len(feats)} 個特徵；緩衝 = 3 × 籃子大小；已扣成本\n")
    configs = [Config(m, h, n) for h in HORIZONS for m in MODELS for n in BASKETS]
    results, yearly = {}, {}
    scored: dict[tuple[str, int], pd.DataFrame] = {}
    for cfg in configs:
        key = (cfg.model, cfg.horizon)
        if key not in scored:  # 同一模型與天數只訓練一次，籃子大小只影響選股
            scored[key] = walk_forward(data, feats, cfg, VALID_YEARS)
        results[cfg.name], yearly[cfg.name] = evaluate(scored[key], cfg)
        print(f"  完成 {cfg.name}", flush=True)

    table = pd.DataFrame(results).T
    print()
    print(table.to_string())
    print("\n各年（A 做多做空淨報酬差／B 只做多淨超額）：")
    print(pd.concat({k: v.T for k, v in yearly.items()}).to_string())

    # 依事先設定的規則選出保留期的唯一候選
    best = None
    for cfg in configs:
        res = results[cfg.name]
        for gate, col in (("A", "做多做空淨/年"), ("B", "只做多淨超額/年")):
            if res[f"通過{gate}"] and (best is None or res[col] > best[2]):
                best = (cfg, gate, res[col])
    if best is None:
        print("\n沒有候選通過門檻：不執行保留期。")
        CHOICE_FILE.unlink(missing_ok=True)
    else:
        cfg, gate, value = best
        CHOICE_FILE.write_text(json.dumps({"config": cfg.__dict__, "gate": gate, "valid_annual": value, "holdout_done": False}, ensure_ascii=False, indent=2))
        print(f"\n通過門檻、選入保留期：{cfg.name}（門檻 {gate}，驗證期年化 {value:+.2%}）。執行 --holdout 評估一次。")


if __name__ == "__main__":
    main()

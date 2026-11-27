"""考慮成本的全市場加權組合（第一性原理設計）。

依據
- 主動管理基本定律：資訊比率 ≈ IC × √(獨立下注次數)。只挑 10 檔會丟掉大部分的
  排名資訊；改成 100 檔全部依分數加權。
- 交易成本下的最佳交易（Gârleanu–Pedersen）：每天只朝目標權重調整一部分（λ），
  而不是一次換到位，用較低的換股率保留大部分的訊號。

事先設定（執行前固定，不依結果調整）
- 訊號：第一輪的 GBDT 分數（10 日標籤），模型與特徵都不變，逐年 walk-forward。
- 目標權重：每天依分數排名，s = 百分位 − 0.5。
  · 做多做空：s > 0 的做多、權重 ∝ s，合計 100%；s < 0 且可融券的做空、權重 ∝ |s|，合計 100%。
  · 只做多：只有做多那一邊（合計 100%），與 100 檔等權重比較。
- 交易：w_t = w_{t−1} + λ (w*_t − w_{t−1})，λ ∈ {0.1, 0.25}；t 收盤決定、t+1 開盤成交。
  開盤鎖漲停不能加碼、鎖跌停不能減碼；離開選股範圍的股票一次全部出清。
- 成本：手續費 0.1425%（不打折）買賣都收、賣出證交稅 0.3%、融券賣出加收 0.08%、
  借券與利息每年 3%（按日計）。手續費 6 折、2.8 折只作參考，不用於門檻。
- 門檻（驗證期 2015–2022，不打折成本）：年化淨報酬 ≥ +3%、正報酬年數 ≥ 6/8、夏普值 ≥ 0.5。
  做多做空看組合本身；只做多看相對等權重的超額報酬。
- 保留期已在第二輪用掉；通過者改用前瞻的紙上交易驗證。

用法：ml/.venv/bin/python ml/stock_weighted.py
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

import stock_model as s1

VALID_YEARS = range(2015, 2023)
LAMBDAS = (0.1, 0.25)
FEE = 0.001425
TAX = 0.003
SHORT_SALE_FEE = 0.0008
BORROW_PER_YEAR = 0.03
GATE_ANNUAL = 0.03
GATE_YEARS = 6
GATE_SHARPE = 0.5


@dataclass(frozen=True)
class Config:
    lam: float
    long_only: bool

    @property
    def name(self) -> str:
        return f"{'只做多' if self.long_only else '做多做空'}｜λ={self.lam}"


def target_weights(day: pd.DataFrame, long_only: bool) -> pd.Series:
    s = day["score"].rank(pct=True) - 0.5
    pos = s.clip(lower=0)
    w = pos / pos.sum() if pos.sum() > 0 else pos * 0
    if not long_only:
        neg = (-s).clip(lower=0) * (day["shortable"] == 1)
        if neg.sum() > 0:
            w = w - neg / neg.sum()
    return pd.Series(w.to_numpy(), index=day["stock_id"].to_numpy())


def simulate(r: pd.DataFrame, cfg: Config, fee_discount: float = 1.0) -> pd.DataFrame:
    """逐日模擬。回傳每日的毛報酬、成本、淨報酬、換股量與等權重基準。"""
    fee = FEE * fee_discount
    held = pd.Series(dtype=float)
    rows = []
    for date, day in r.groupby("date", sort=True):
        day = day.set_index("stock_id", drop=False)
        target = target_weights(day, cfg.long_only)
        names = held.index.union(target.index)
        prev = held.reindex(names, fill_value=0.0)
        tgt = target.reindex(names, fill_value=0.0)
        new = prev + cfg.lam * (tgt - prev)
        # 離開選股範圍：全部出清（之後沒有報酬資料）
        gone = ~names.isin(day.index)
        new[gone] = 0.0
        # 開盤鎖漲停不能買進（加碼多單或回補空單），鎖跌停不能賣出
        inside = names[~gone]
        up = day.loc[inside, "entry_blocked_long"].fillna(0).to_numpy() == 1
        down = day.loc[inside, "entry_blocked_short"].fillna(0).to_numpy() == 1
        d_in = (new[inside] - prev[inside]).to_numpy()
        keep = (up & (d_in > 0)) | (down & (d_in < 0))
        new.loc[inside[keep]] = prev.loc[inside[keep]]

        delta = new - prev
        buys = delta.clip(lower=0).sum()
        sells = (-delta).clip(lower=0)
        # 賣出中變成（或加大）空單的部分另收融券手續費
        short_open = np.minimum(sells, (-new).clip(lower=0)).sum()
        cost = buys * fee + sells.sum() * (fee + TAX) + short_open * SHORT_SALE_FEE
        cost += (-new).clip(lower=0).sum() * BORROW_PER_YEAR / 252

        ret = day["fwd_ret_1"].reindex(new.index).fillna(0.0)
        gross = float((new * ret).sum())
        rows.append({
            "date": date,
            "gross": gross,
            "cost": cost,
            "net": gross - cost,
            "turnover": float(delta.abs().sum() / 2),
            "bench": float(day["fwd_ret_1"].mean()),
        })
        held = new[new.abs() > 1e-9]
    return pd.DataFrame(rows).set_index("date")


def summarize(p: pd.DataFrame, cfg: Config) -> tuple[dict, pd.Series]:
    # 做多做空看組合本身；只做多看相對等權重的超額
    series = p["net"] - p["bench"] if cfg.long_only else p["net"]
    gross = p["gross"] - p["bench"] if cfg.long_only else p["gross"]
    per_year = series.groupby(series.index.year).sum()
    annual = series.mean() * 252
    sharpe = annual / (series.std(ddof=1) * np.sqrt(252))
    wealth = (1 + series).cumprod()
    res = {
        "毛報酬/年": gross.mean() * 252,
        "成本/年": p["cost"].mean() * 252,
        "淨報酬/年": annual,
        "夏普值": sharpe,
        "最大回落": float((wealth / wealth.cummax() - 1).min()),
        "正年數": f"{int((per_year > 0).sum())}/{len(per_year)}",
        "日換股率": p["turnover"].mean(),
    }
    res["通過"] = bool(annual >= GATE_ANNUAL and (per_year > 0).sum() >= GATE_YEARS and sharpe >= GATE_SHARPE)
    return res, per_year


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")
    raw, feats = s1.load_panel()
    if "fwd_ret_1" not in raw.columns:
        raise SystemExit("面板沒有 1 日標籤，請先執行：fincial stock-features（v3）")
    data = s1.prepare(raw, feats)
    data["fwd_ret_1"] = raw["fwd_ret_1"].to_numpy()

    gbdt = next(c for c in s1.candidates() if c.name == "GBDT")
    r = s1.walk_forward(data, feats, gbdt, VALID_YEARS)
    r = r.merge(data[["date", "stock_id", "fwd_ret_1"]], on=["date", "stock_id"], how="left")
    print(f"訊號：第一輪 GBDT（驗證期 {VALID_YEARS.start}–{VALID_YEARS.stop - 1}，{r['date'].nunique()} 個交易日）\n")

    results, yearly, sens = {}, {}, {}
    for long_only in (False, True):
        for lam in LAMBDAS:
            cfg = Config(lam, long_only)
            p = simulate(r, cfg)
            results[cfg.name], yearly[cfg.name] = summarize(p, cfg)
            for disc in (0.6, 0.28):
                pd_ = simulate(r, cfg, fee_discount=disc)
                sens.setdefault(cfg.name, {})[f"手續費{int(disc * 100) / 10:g}折"] = summarize(pd_, cfg)[0]["淨報酬/年"]
            print(f"  完成 {cfg.name}", flush=True)

    print("\n== 不打折成本（門檻依據）")
    print(pd.DataFrame(results).T.to_string())
    print("\n== 各年淨報酬（只做多為相對等權重的超額）")
    print(pd.DataFrame(yearly).T.to_string())
    print("\n== 手續費折扣敏感度（年化淨報酬，僅供參考）")
    table = pd.DataFrame(sens).T
    table.insert(0, "不打折", [results[k]["淨報酬/年"] for k in table.index])
    print(table.to_string())


if __name__ == "__main__":
    main()

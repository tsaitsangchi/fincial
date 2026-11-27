"""慢訊號組合：只用持續時間長的特徵，每月調整一次（第一性原理第二版）。

依據
- 第三輪的診斷：模型分數的 IC 有「5 天內衰退一半的快訊號」與「到 40 天都不衰退的
  慢訊號」。快訊號的報酬抵不過證交稅等結構性成本；慢訊號才能用低換股率取得。

事先設定（執行前固定，不依結果調整）
- 特徵挑選：在每個 walk-forward 的訓練期內，只用訓練期資料計算每個特徵的
  10 日與 40 日 Rank IC，挑出「|IC40| ≥ 0.02 且 |IC40| ≥ |IC10|」的特徵。
  權重 ∝ IC40（方向由資料決定），再往「依方向等權重」收斂一半。
  不使用任何驗證期的 IC（避免拿答案選題目）。
- 分數：Σ 權重 × (當天百分位排名 − 0.5)。
- 換股：每月第一個交易日（選股範圍更新的隔天）調整到目標權重；持有期間權重隨
  漲跌自然變動，不另外調整。
  · 做多做空：分數排名 > 中位數的做多（權重 ∝ 排名 − 0.5，合計 100%），
    < 中位數且可融券的做空（合計 100%）。
  · 只做多：只有做多那一邊，與 100 檔等權重比較超額報酬。
- 成本：與第三輪相同（手續費 0.1425% 不打折、證交稅 0.3%、融券 0.08%、借券每年 3%）。
- 門檻（驗證期 2015–2022，不打折）：年化淨報酬 ≥ +3%、正報酬年數 ≥ 6/8、夏普值 ≥ 0.5。
- Purge：訓練集剔除測試期開始前 45 個交易日內的列（40 日標籤）。
- 保留期已用掉；通過者改用前瞻的紙上交易驗證。

用法：ml/.venv/bin/python ml/stock_slow.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

import stock_model as s1
import stock_weighted as s3

VALID_YEARS = range(2015, 2023)
PURGE_DAYS = 45
MIN_IC40 = 0.02
IC_SAMPLE_EVERY = 5  # 計算訓練期 IC 時每 5 個交易日取一天


def fast_daily_ic(frame: pd.DataFrame, cols: list[str], target: str) -> pd.Series:
    """多個特徵與目標的每日 Spearman IC 平均（向量化）。回傳 index = 特徵。"""
    f = frame.dropna(subset=[target])
    g = f.groupby("date")
    rt = g[target].rank()
    rx = g[cols].rank()
    # 每天去平均後算相關
    rt_c = rt - rt.groupby(f["date"]).transform("mean")
    rx_c = rx - rx.groupby(f["date"]).transform("mean")
    num = (rx_c.mul(rt_c, axis=0)).groupby(f["date"]).sum()
    den = np.sqrt((rx_c**2).groupby(f["date"]).sum().mul((rt_c**2).groupby(f["date"]).sum(), axis=0))
    ic = (num / den).replace([np.inf, -np.inf], np.nan)
    return ic.mean()


def select_slow(train: pd.DataFrame, feats: list[str]) -> tuple[pd.Series, pd.DataFrame]:
    """只用訓練期資料挑慢訊號特徵並給權重。"""
    sample = train[train["day"] % IC_SAMPLE_EVERY == 0]
    cols = [f"r_{f}" for f in feats]
    ic10 = fast_daily_ic(sample, cols, "excess_10")
    ic40 = fast_daily_ic(sample, cols, "excess_40")
    table = pd.DataFrame({"IC10": ic10, "IC40": ic40})
    slow = table[(table["IC40"].abs() >= MIN_IC40) & (table["IC40"].abs() >= table["IC10"].abs())]
    if slow.empty:
        return pd.Series(dtype=float), table
    w = slow["IC40"]
    weights = 0.5 * w / w.abs().sum() + 0.5 * np.sign(w) / len(w)
    return weights, table


def slow_scores(data: pd.DataFrame, feats: list[str], years) -> tuple[pd.DataFrame, dict]:
    out, chosen = [], {}
    for y in years:
        test = data[data["date"].dt.year == y]
        if test.empty:
            continue
        train = data[data["day"] < test["day"].min() - PURGE_DAYS]
        weights, _ = select_slow(train, feats)
        chosen[y] = weights
        scored = test[["date", "day", "stock_id", "shortable", *s1.META_COLS, "fwd_ret_1", "excess_40"]].copy()
        scored["score"] = (test[weights.index].to_numpy() - 0.5) @ weights.to_numpy() if len(weights) else 0.0
        out.append(scored)
    return pd.concat(out), chosen


def simulate_monthly(r: pd.DataFrame, long_only: bool, fee_discount: float = 1.0) -> pd.DataFrame:
    """每月第一個交易日調整到目標權重，期間權重隨漲跌變動（資金以淨值計）。"""
    fee = s3.FEE * fee_discount
    r = r.sort_values(["date", "stock_id"])
    months = r["date"].dt.to_period("M")
    first_days = set(r.groupby(months)["date"].min())
    nav, pos = 1.0, pd.Series(dtype=float)  # pos：各股持有金額（空單為負）
    rows = []
    for date, day in r.groupby("date", sort=True):
        day = day.set_index("stock_id")
        cost = 0.0
        turnover = 0.0
        if date in first_days:
            target = s3.target_weights(day.reset_index(), long_only) * nav
            names = pos.index.union(target.index)
            prev = pos.reindex(names, fill_value=0.0)
            new = target.reindex(names, fill_value=0.0)
            # 開盤鎖漲停不能買、鎖跌停不能賣
            inside = names[names.isin(day.index)]
            up = day.loc[inside, "entry_blocked_long"].fillna(0).to_numpy() == 1
            down = day.loc[inside, "entry_blocked_short"].fillna(0).to_numpy() == 1
            d_in = (new[inside] - prev[inside]).to_numpy()
            keep = (up & (d_in > 0)) | (down & (d_in < 0))
            new.loc[inside[keep]] = prev.loc[inside[keep]]
            delta = new - prev
            sells = (-delta).clip(lower=0)
            short_open = np.minimum(sells, (-new).clip(lower=0)).sum()
            cost = delta.clip(lower=0).sum() * fee + sells.sum() * (fee + s3.TAX) + short_open * s3.SHORT_SALE_FEE
            turnover = delta.abs().sum() / 2 / nav
            pos = new[new.abs() > 1e-12]
        cost += (-pos).clip(lower=0).sum() * s3.BORROW_PER_YEAR / 252
        ret = day["fwd_ret_1"].reindex(pos.index).fillna(0.0)
        pnl = float((pos * ret).sum())
        pos = pos * (1 + ret)  # 權重隨漲跌變動
        net = (pnl - cost) / nav
        rows.append({
            "date": date,
            "gross": pnl / nav,
            "cost": cost / nav,
            "net": net,
            "turnover": turnover,
            "bench": float(day["fwd_ret_1"].mean()),
        })
        nav *= 1 + net
    return pd.DataFrame(rows).set_index("date")


def main() -> None:
    pd.set_option("display.width", 220)
    pd.set_option("display.float_format", lambda x: f"{x:+.4f}")
    raw, feats = s1.load_panel()
    data = s1.prepare(raw, feats)
    for c in ("fwd_ret_1", "excess_10", "excess_40"):
        data[c] = raw[c].to_numpy()

    r, chosen = slow_scores(data, feats, VALID_YEARS)
    print(f"驗證期 {VALID_YEARS.start}–{VALID_YEARS.stop - 1}，每年在訓練期內挑出的慢訊號特徵與權重：")
    weights = pd.DataFrame(chosen).fillna(0.0)
    weights.index = [i.removeprefix("r_") for i in weights.index]
    print(weights.reindex(weights.abs().mean(axis=1).sort_values(ascending=False).index).to_string(float_format=lambda x: f"{x:+.3f}" if x else "   ·  "))

    ic40 = s1.daily_ic(r.rename(columns={"excess_40": "excess_10"}), "score", "excess_10")
    sample = ic40.iloc[::40]
    print(f"\n組合分數的 40 日 IC：{ic40.mean():+.4f}（不重疊樣本 t 值 {sample.mean() / (sample.std(ddof=1) / np.sqrt(len(sample))):+.2f}）\n")

    results, yearly, sens = {}, {}, {}
    for long_only in (False, True):
        cfg = s3.Config(lam=1.0, long_only=long_only)
        name = f"{'只做多' if long_only else '做多做空'}｜每月調整"
        p = simulate_monthly(r, long_only)
        res, per_year = s3.summarize(p, cfg)
        res["日換股率"] = p["turnover"].sum() / len(p)
        res["月換股率"] = p.loc[p["turnover"] > 0, "turnover"].iloc[1:].mean()
        results[name], yearly[name] = res, per_year
        sens[name] = {
            "不打折": res["淨報酬/年"],
            **{f"手續費{int(d * 100) / 10:g}折": s3.summarize(simulate_monthly(r, long_only, d), cfg)[0]["淨報酬/年"] for d in (0.6, 0.28)},
        }

    print("== 不打折成本（門檻依據）")
    print(pd.DataFrame(results).T.to_string())
    print("\n== 各年淨報酬（只做多為相對等權重的超額）")
    print(pd.DataFrame(yearly).T.to_string())
    print("\n== 手續費折扣敏感度（年化淨報酬，僅供參考）")
    print(pd.DataFrame(sens).T.to_string())


if __name__ == "__main__":
    main()

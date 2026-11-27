"""特徵交互作用搜尋：兩兩組合欄位後的正、負相關（發現期 + 確認期）。

事先設定
- 基礎特徵：去除重複（與已保留的特徵排名相關 |ρ| > 0.8 就略過），保留順序依單一特徵
  在「發現期」的 |IC| 由大到小（只用發現期資料決定）。
- 組合：每天把特徵轉成排名百分位 r（0–1），對每一對 (A, B)：
    乘積  (rA − 0.5)(rB − 0.5)：同時偏高／同時偏低為正，一高一低為負
    差值  rA − rB
- 個股：目標 = 未來 20 日超額報酬；發現期 2012-07–2018、確認期 2019–2022（每 5 日取樣）。
  發現：|IC| 前 20 名，且發現期 6 年中 ≥ 5 年同方向。
  確認：同方向、不重疊樣本（每 20 日）t > 2、十分位「平均」超額報酬（高 − 低）同方向。
- 大盤：目標 = 未來 20 日報酬；發現期 2006–2015、確認期 2016–2022。
  發現：|Spearman| 前 10 名且 ≥ 7/10 年同方向；確認：同方向且不重疊 t > 2。
- 隨機基準：全部是雜訊時，20 個候選約有 1 個會碰巧通過確認。

用法：ml/.venv/bin/python ml/interaction_search.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

import market_model as mm
import stock_model as s1
import stock_slow as ss

TOP_STOCK, TOP_MARKET = 20, 10
DEDUP = 0.8
SKIP = {"shortable", "is_loss"}  # 二元欄位


def dedup(ranks: pd.DataFrame, order: list[str]) -> list[str]:
    corr = ranks[order].corr(method="spearman").abs()
    kept: list[str] = []
    for f in order:
        if all(corr.loc[f, k] <= DEDUP for k in kept):
            kept.append(f)
    return kept


def nonoverlap_t(daily: pd.Series, step: int) -> float:
    s = daily.iloc[::step].dropna()
    return s.mean() / (s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 2 else np.nan


def daily_ic_series(frame: pd.DataFrame, col: str, target: str) -> pd.Series:
    x = frame.dropna(subset=[col, target])
    return x.groupby("date").apply(lambda g: g[col].corr(g[target], method="spearman") if len(g) > 10 else np.nan).dropna()


# ---------------------------------------------------------------- 個股

def stock_search() -> None:
    raw, feats = s1.load_panel()
    x = raw[(raw["date"] >= "2012-07-01") & (raw["date"] <= "2022-12-31")].copy()
    x["day"] = x["date"].rank(method="dense").astype(int)
    x = x[x["day"] % 5 == 0].reset_index(drop=True)
    feats = [f for f in feats if f not in SKIP]
    ranks = x.groupby("date")[feats].rank(pct=True)
    base = pd.concat([x[["date", "day", "excess_20"]], ranks], axis=1)
    disc = base[base["date"] <= "2018-12-31"]
    conf = base[base["date"] >= "2019-01-01"]

    single = ss.fast_daily_ic(disc, feats, "excess_20")
    order = list(single.abs().sort_values(ascending=False).index)
    kept = dedup(disc, order)
    print(f"== 個股：{len(feats)} 個特徵去重後保留 {len(kept)} 個；兩兩組合 {len(kept) * (len(kept) - 1) // 2} 對 × 2 種")

    # 發現期：所有組合的 IC 與各年方向
    cand_ic, cand_years = {}, {}
    pairs = list(itertools.combinations(kept, 2))
    for k in range(0, len(pairs), 60):
        cols = {}
        for a, b in pairs[k : k + 60]:
            cols[f"{a} × {b}"] = (disc[a] - 0.5) * (disc[b] - 0.5)
            cols[f"{a} − {b}"] = disc[a] - disc[b]
        block = pd.concat([disc[["date", "excess_20"]], pd.DataFrame(cols, index=disc.index)], axis=1)
        names = list(cols)
        cand_ic.update(ss.fast_daily_ic(block, names, "excess_20").to_dict())
        for yr, g in block.groupby(block["date"].dt.year):
            for n, v in ss.fast_daily_ic(g, names, "excess_20").items():
                cand_years.setdefault(n, []).append(v)
    ic = pd.Series(cand_ic)
    years = pd.Series({n: int((np.sign(v) == np.sign(ic[n])).sum()) for n, v in cand_years.items()})
    pool = ic[years >= 5]
    top = pool.abs().sort_values(ascending=False).head(TOP_STOCK).index
    print(f"  發現期（2012-07–2018）：{len(ic)} 個組合中，{len(pool)} 個 ≥ 5/6 年同方向；|IC| 最大的 {TOP_STOCK} 個進入確認")
    print(f"  對照：單一特徵最強的 |IC| = {single.abs().max():.3f}（{single.abs().idxmax()}）")

    rows = []
    for name in top:
        a, op, b = name.partition(" × ") if " × " in name else name.partition(" − ")
        series = (conf[a] - 0.5) * (conf[b] - 0.5) if op == " × " else conf[a] - conf[b]
        c = pd.DataFrame({"date": conf["date"], "v": series, "excess_20": conf["excess_20"]})
        daily = daily_ic_series(c, "v", "excess_20")
        t = nonoverlap_t(daily, 4)  # 每 5 日取樣 → 每 4 筆 = 20 日
        d = c.dropna().copy()
        d["dec"] = d.groupby("date")["v"].rank(pct=True).mul(10).clip(upper=9.999).astype(int) + 1
        m = d.groupby("dec")["excess_20"].mean()
        spread = m.get(10, np.nan) - m.get(1, np.nan)
        same = np.sign(daily.mean()) == np.sign(ic[name])
        rows.append({"組合": name, "發現期IC": ic[name], "確認期IC": daily.mean(), "確認t": t, "平均超額(高−低)": spread,
                     "通過": bool(same and abs(t) > 2 and np.sign(spread) == np.sign(ic[name]))})
    t = pd.DataFrame(rows).set_index("組合")
    print(t.to_string(float_format=lambda v: f"{v:+.3f}"))
    print(f"  通過確認：{t['通過'].sum()}/{TOP_STOCK}（全部是雜訊時約 1 個）")


# ---------------------------------------------------------------- 大盤

def market_search() -> None:
    df, feats, _ = mm.load(mm.DB, 20)
    d = df.loc["2006-02-08":"2022-12-31"].copy()
    feats = [f for f in feats if d[f].notna().sum() > 2000]
    ranks = d[feats].rank(pct=True)  # 大盤是時間序列：以全期間排名只用於組合，不影響方向判斷
    disc, conf = ranks.loc[:"2015-12-31"], ranks.loc["2016-01-01":]
    y_disc, y_conf = d.loc[disc.index, "fwd_ret"], d.loc[conf.index, "fwd_ret"]
    single = disc.corrwith(y_disc, method="spearman")
    kept = dedup(disc, list(single.abs().sort_values(ascending=False).index))
    pairs = list(itertools.combinations(kept, 2))
    print(f"\n== 大盤：{len(feats)} 個特徵去重後保留 {len(kept)} 個；兩兩組合 {len(pairs)} 對 × 2 種")
    cands = {}
    for a, b in pairs:
        cands[f"{a} × {b}"] = (disc[a] - 0.5) * (disc[b] - 0.5)
        cands[f"{a} − {b}"] = disc[a] - disc[b]
    c = pd.DataFrame(cands)
    ic = c.corrwith(y_disc, method="spearman")
    yearly = c.groupby(c.index.year).apply(lambda g: g.corrwith(y_disc.loc[g.index], method="spearman"))
    same = (np.sign(yearly) == np.sign(ic)).sum()
    pool = ic[same >= 7]
    top = pool.abs().sort_values(ascending=False).head(TOP_MARKET).index
    print(f"  發現期（2006–2015）：{len(ic)} 個中 {len(pool)} 個 ≥ 7/10 年同方向；對照單一特徵最強 |ρ| = {single.abs().max():.3f}（{single.abs().idxmax()}）")
    rows = []
    for name in top:
        a, op, b = name.partition(" × ") if " × " in name else name.partition(" − ")
        v = (conf[a] - 0.5) * (conf[b] - 0.5) if op == " × " else conf[a] - conf[b]
        rho = v.corr(y_conf, method="spearman")
        sub = pd.DataFrame({"v": v, "y": y_conf}).dropna().iloc[::20]
        r = sub["v"].corr(sub["y"], method="spearman")
        t = r * np.sqrt((len(sub) - 2) / max(1e-12, 1 - r * r))
        rows.append({"組合": name, "發現期ρ": ic[name], "確認期ρ": rho, "確認t(不重疊)": t,
                     "通過": bool(np.sign(rho) == np.sign(ic[name]) and np.sign(r) == np.sign(ic[name]) and abs(t) > 2)})
    t = pd.DataFrame(rows).set_index("組合")
    print(t.to_string(float_format=lambda v: f"{v:+.3f}"))
    print(f"  通過確認：{t['通過'].sum()}/{TOP_MARKET}（全部是雜訊時約 0.5 個）")


def main() -> None:
    pd.set_option("display.width", 220)
    stock_search()
    market_search()


if __name__ == "__main__":
    main()

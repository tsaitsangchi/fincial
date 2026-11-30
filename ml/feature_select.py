"""特徵去重：只保留彼此排名相關 |ρ| ≤ 0.8 的特徵（只用訓練期資料決定）。

順序：依訓練期單一特徵 |IC| 由大到小，依序保留與已保留特徵都不高度相關的特徵。
用法（在模型程式中）：
    from feature_select import dedup_features
    kept = dedup_features(train_df, features, target="excess_20")
"""

from __future__ import annotations

import pandas as pd

import stock_slow as ss

THRESHOLD = 0.8


def dedup_features(train: pd.DataFrame, features: list[str], target: str, threshold: float = THRESHOLD) -> list[str]:
    usable = [f for f in features if train[f].notna().mean() > 0.5]
    ranks = train.groupby("date")[usable].rank(pct=True)
    frame = pd.concat([train[["date", target]], ranks], axis=1)
    sample = frame[frame["date"].rank(method="dense") % 5 == 0]
    ic = ss.fast_daily_ic(sample, usable, target).abs().sort_values(ascending=False)
    corr = sample[usable].corr(method="spearman").abs()
    kept: list[str] = []
    for f in ic.index:
        if all(corr.loc[f, k] <= threshold for k in kept):
            kept.append(f)
    return kept


if __name__ == "__main__":
    import stock_model as s1

    raw, feats = s1.load_panel()
    train = raw[(raw["date"] >= "2012-07-01") & (raw["date"] <= "2018-12-31")]
    kept = dedup_features(train, feats, "excess_20")
    print(f"{len(feats)} 個特徵 → 去重後 {len(kept)} 個（訓練期 2012-07–2018）")
    print("移除：" + "、".join(sorted(set(feats) - set(kept))))

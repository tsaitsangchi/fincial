"""梯度提升樹（GBDT）的訓練：訓練照舊用 Python，存成 JSON 給 Rust 算機率（crates/app/src/gbdt.rs）。
2026-12-21 使用者決定「樹存成檔、Rust 算」（docs/RUST_MIGRATION.md）。

- market：大盤方向的 GBDT（10、20 日；設定和 ml/direction_today.py 相同，每晚用全部已實現的資料重新訓練）
  → data/direction_gbdt_10.json、data/direction_gbdt_20.json（記下資料日期，Rust 只用同一天的）
- paper：紙上交易的 GBDT（每月重新訓練一次；ml/paper_trade.py 的 paper_model）→ data/paper_gbdt.json；
  這個月的已經有了就立刻結束（只查資料庫的最新日期，不載入個股面板）

用法：ml/.venv/bin/python ml/gbdt_train.py [market] [paper]（不寫就兩個都做）
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import gbdt_export as ge
import market_model as mm
import stock_model as s1

DATA = Path("data")


def market() -> None:
    for h in (10, 20):
        df, feats, _ = mm.load(mm.DB, h)
        core = [f for f in feats if f not in mm.FUTURES]
        train = df.iloc[:-h].dropna(subset=["y"])
        usable = [f for f in core if train[f].notna().any()]
        model = mm.gbdt().fit(train[usable], train["y"])
        last = str(df.index[-1].date())
        ge.save(model, DATA / f"direction_gbdt_{h}.json", usable, horizon=h, data_date=last, train_rows=len(train))
        print(f"大盤方向 {h} 日 GBDT：資料到 {last}，{len(train)} 天訓練、{len(usable)} 個特徵、{len(model._predictors)} 棵樹")


def paper_key() -> list:
    """紙上交易 GBDT 的 key（資料最新的月份、特徵數），和 paper_trade.scores_today 用的一樣。"""
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    try:
        columns = con.execute("SELECT columns FROM feature_sets WHERE name = 'stock'").fetchone()[0]
        last = con.execute("SELECT MAX(date) FROM stock_panel WHERE date >= ?", (s1.START,)).fetchone()[0]
    finally:
        con.close()
    return [str(last)[:7], len(s1.feature_names(columns))]


def paper() -> None:
    import paper_trade as pt

    key = paper_key()
    if pt.GBDT_JSON.exists() and json.loads(pt.GBDT_JSON.read_text()).get("key") == key:
        print(f"紙上交易 GBDT：{key[0]} 的已經有了（{key[1]} 個特徵）")
        return
    raw, feats = s1.load_panel()
    data = s1.prepare(raw, feats)
    pt.paper_model(data, feats)
    got = json.loads(pt.GBDT_JSON.read_text()).get("key")
    if got != key:
        raise SystemExit(f"紙上交易 GBDT 的 key 不對：{got}，應該是 {key}")
    print(f"紙上交易 GBDT：{key[0]}（{key[1]} 個特徵）已存成 {pt.GBDT_JSON}")


def main() -> None:
    jobs = sys.argv[1:] or ["market", "paper"]
    for job in jobs:
        {"market": market, "paper": paper}[job]()


if __name__ == "__main__":
    main()

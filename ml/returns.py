"""完整的持有期報酬：由全部日 K 重建含息還原開盤價，不受「是否仍在選股範圍」影響。

與 Rust 的 crates/features/src/stock.rs `adjust` 相同的規則：
- 還原因子：除權息與減資／分割日的 參考價 ÷ 事件前價格
- 總報酬指數以收盤價連乘；單日報酬超過漲跌幅（2015-06-01 起 10%，之前 7%，容許 0.05%）且已交易 ≥ 5 日時視為價格斷點
- 含息還原開盤價 = 開盤價 × 總報酬指數 ÷ 收盤價

為什麼需要：個股面板只有「選股範圍成員日」的資料。持有期間股票若離開選股範圍（流動性排名下降），
以面板的 1 日報酬連乘會把報酬截斷；被選中的往往正是大漲大跌、容易離開範圍的股票，所以會低估策略報酬。
反過來，只在「未來報酬已知」的股票中挑選（排除之後停牌、減資者）則是偷看未來，會高估。
這裡選股時不看未來，報酬用完整價格計算；持有期間遇到停牌或價格斷點而無法計算時，視為報酬 0。

用法：from returns import Returns；r = Returns(con, ids, calendar)；r.hold("2330", i, 10)
"""

from __future__ import annotations

import sqlite3

import numpy as np
import pandas as pd

LIMIT_SINCE = pd.Timestamp("2015-06-01")
TOLERANCE = 0.0005
NO_LIMIT_FIRST_DAYS = 5


class Returns:
    def __init__(self, con: sqlite3.Connection, ids: list[str], calendar: np.ndarray, start: str = "2012-01-01"):
        self.calendar = pd.DatetimeIndex(calendar)
        self.col = {s: j for j, s in enumerate(ids)}
        n, k = len(self.calendar), len(ids)
        self.adj_open = np.full((n, k), np.nan)
        disc = np.zeros((n, k), dtype=bool)
        q = lambda sql: pd.read_sql(sql + f" WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= ?", con, params=[*ids, start])  # noqa: E731
        bars = q("SELECT stock_id, date, open, close, volume FROM daily_bars")
        events = pd.concat([q("SELECT stock_id, date, before_price, reference_price FROM dividend_events"),
                            q("SELECT stock_id, date, before_price, reference_price FROM corporate_actions")])
        for df in (bars, events):
            df["date"] = pd.to_datetime(df["date"])
        events = events[(events["before_price"] > 0) & (events["reference_price"] > 0)]
        events["f"] = events["reference_price"] / events["before_price"]
        factor = events.groupby(["stock_id", "date"])["f"].prod().to_dict()
        pos = {d: i for i, d in enumerate(self.calendar)}
        for s, g in bars.groupby("stock_id"):
            j = self.col[s]
            g = g[(g["volume"] > 0) & (g["close"] > 0)].sort_values("date")
            prev_close, tr, traded = None, 1.0, 0
            for d, o, c in zip(g["date"], g["open"], g["close"]):
                if prev_close is not None:
                    ref = prev_close * factor.get((s, d), 1.0)
                    r = c / ref - 1.0
                    limit = (0.10 if d >= LIMIT_SINCE else 0.07) + TOLERANCE
                    if traded >= NO_LIMIT_FIRST_DAYS and abs(r) > limit:
                        if d in pos:
                            disc[pos[d], j] = True
                    else:
                        tr *= 1.0 + r
                if d in pos:
                    self.adj_open[pos[d], j] = o * tr / c
                prev_close, traded = c, traded + 1
        self.disc_cum = np.vstack([np.zeros((1, k), dtype=int), np.cumsum(disc, axis=0)])

    def hold(self, s: str, i: int, h: int) -> float:
        """t = calendar[i] 收盤後決定，t+1 開盤進、t+1+h 開盤出的報酬；無法計算時為 NaN。"""
        j = self.col.get(s)
        e, x = i + 1, i + 1 + h
        if j is None or x >= len(self.calendar):
            return np.nan
        a, b = self.adj_open[e, j], self.adj_open[x, j]
        if np.isnan(a) or np.isnan(b) or a <= 0 or self.disc_cum[x + 1, j] - self.disc_cum[e + 1, j] > 0:
            return np.nan
        return float(b / a - 1.0)

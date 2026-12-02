"""預測對帳：每天把操作建議頁上的機率存進資料庫，到期後自動比對實際結果。

記錄（prediction_log）：大盤 10／20 日上漲、大盤 10 日大漲 > 3%（與大跌 < −5%，若有）、C4 名單個股的跑贏大盤與上漲機率。
結果的定義（收盤對收盤、價格報酬，與各模型的定義略有不同，只用來檢查校準）：
- 大盤 h 日上漲：加權指數 h 個交易日後的收盤 > 當天收盤；大漲／大跌：漲跌幅 > +3% ／ < −5%
- 個股跑贏大盤：h 個交易日的報酬 > 當天選股範圍等權重平均；上漲：報酬 > 0
- 個股跑贏加權指數：個股收盤價報酬（不含息）> 加權指數含息報酬（除息月份對個股略為不利）
由 ml/paper_trade.py 呼叫。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_log (
    date     TEXT    NOT NULL,   -- 預測日（資料日期）
    kind     TEXT    NOT NULL,
    id       TEXT    NOT NULL,   -- 大盤為 TAIEX，個股為代號
    horizon  INTEGER NOT NULL,   -- 交易日數
    p        REAL    NOT NULL,   -- 事件發生的機率
    base     REAL,               -- 平常的比例（比較用）
    outcome  REAL,               -- 1 = 發生、0 = 沒發生；未到期為 NULL
    resolved TEXT,               -- 對帳日
    PRIMARY KEY (date, kind, id)
) WITHOUT ROWID;
"""


def record(con, d: dict) -> int:
    if not d:
        return 0
    ds, rows = d["date"], []
    for h, m in (d.get("market") or {}).items():
        rows.append((ds, f"大盤 {h} 日上漲", "TAIEX", int(h), float(m["up"]), m.get("base")))
    if d.get("big_up"):
        rows.append((ds, "大盤 10 日大漲 > 3%", "TAIEX", 10, float(d["big_up"]["p"]), d["big_up"].get("base")))
    if d.get("big_down"):
        rows.append((ds, "大盤 10 日大跌 < −5%", "TAIEX", 10, float(d["big_down"]["p"]), d["big_down"].get("base")))
    st = d.get("stocks") or {}
    h = int(st.get("horizon") or 0)
    rel = st.get("relative_name") or "跑贏大盤"
    rel = "跑贏加權指數" if "加權指數" in rel else "跑贏大盤"  # 對帳時依名稱決定比較基準
    if h > 0:
        for side in ("model_long", "model_short"):
            for it in st.get(side, []):
                beat = it["p"] if side == "model_long" else 1 - it["p"]
                rows.append((ds, f"個股{rel}（方向型名單）", it["stock_id"], h, float(beat), st.get("base_beat")))
                for hh, base in (st.get("short_base") or {}).items():  # 5／10 日（通過檢驗才有）
                    if it.get(f"p{hh}") is not None:
                        b = it[f"p{hh}"] if side == "model_long" else 1 - it[f"p{hh}"]
                        rows.append((ds, f"個股 {hh} 日跑贏加權指數（方向型名單）", it["stock_id"], int(hh), float(b), base))
    if h > 0:
        for side in ("long", "short"):
            for it in st.get(side, []):
                beat = it["p"] if side == "long" else 1 - it["p"]
                rows.append((ds, f"個股{rel}", it["stock_id"], h, float(beat), st.get("base_beat")))
                if it.get("p_up") is not None:
                    rows.append((ds, "個股上漲", it["stock_id"], h, float(it["p_up"]), st.get("base_up")))
    con.executescript(SCHEMA)
    con.executemany("INSERT OR IGNORE INTO prediction_log (date, kind, id, horizon, p, base) VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def record_rows(con, rows: list[tuple]) -> int:
    """直接記錄 (date, kind, id, horizon, p, base)；例如拐點燈號的預警機率。"""
    con.executescript(SCHEMA)
    con.executemany("INSERT OR IGNORE INTO prediction_log (date, kind, id, horizon, p, base) VALUES (?,?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


LIGHT_SCHEMA = """
CREATE TABLE IF NOT EXISTS light_log (
    date    TEXT    NOT NULL,   -- 資料日期（燈號依這天收盤後的資料）
    id      TEXT    NOT NULL,   -- TAIEX（大盤拐點燈號）或個股代號（個股燈號）
    light   TEXT    NOT NULL,   -- 綠燈／黃燈／紅燈／藍燈
    state   INTEGER NOT NULL,   -- 1 多頭、−1 空頭、0 空手（大盤乖離模組等待中）
    holding TEXT,               -- 大盤：0050／00632R／空手
    PRIMARY KEY (date, id)
) WITHOUT ROWID;
"""


def record_lights(con, rows: list[tuple]) -> int:
    """記錄當天頁面上的燈號 (date, id, light, state, holding)；同一天只留第一次（與預測對帳相同）。
    用於實際結果檢討（ml/live_review.py，docs/preregistration/live_review.md）。"""
    con.executescript(LIGHT_SCHEMA)
    con.executemany("INSERT OR IGNORE INTO light_log (date, id, light, state, holding) VALUES (?,?,?,?,?)", rows)
    con.commit()
    return len(rows)


def resolve(con, raw: pd.DataFrame) -> int:
    """到期的預測補上結果。交易日曆用加權指數的日 K。"""
    con.executescript(SCHEMA)
    open_ = pd.read_sql("SELECT date, kind, id, horizon FROM prediction_log WHERE outcome IS NULL", con)
    if open_.empty:
        return 0
    tx = pd.read_sql("SELECT date, close FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date", con)
    cal = tx["date"].tolist()
    pos = {d: i for i, d in enumerate(cal)}
    tclose = dict(zip(tx["date"], tx["close"]))
    tri = dict(con.execute("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'").fetchall())  # 含息報酬指數
    done = 0
    stock_cache: dict[tuple[str, str], float | None] = {}

    def close(sid, d):
        k = (sid, d)
        if k not in stock_cache:
            r = con.execute("SELECT close FROM daily_bars WHERE stock_id = ? AND date = ?", (sid, d)).fetchone()
            stock_cache[k] = r[0] if r and r[0] else None
        return stock_cache[k]

    pool_mean: dict[tuple[str, int], float] = {}
    for r in open_.itertuples():
        i = pos.get(r.date)
        if i is None or i + r.horizon >= len(cal):
            continue
        end = cal[i + r.horizon]
        if r.id == "TAIEX" and "日內" in r.kind:  # 拐點燈號的預警：期間內任何一天的收盤（路徑）
            path = [tclose[cal[k]] / tclose[r.date] - 1 for k in range(i + 1, i + r.horizon + 1)]
            y = min(path) <= -0.08 if "跌" in r.kind else max(path) >= 0.08
        elif r.id == "TAIEX":
            ret = tclose[end] / tclose[r.date] - 1
            y = ret > (0.03 if "大漲" in r.kind else 0) if "大跌" not in r.kind else ret < -0.05
        else:
            a, b = close(r.id, r.date), close(r.id, end)
            if not a or not b:
                continue
            ret = b / a - 1
            if r.kind == "個股上漲":
                y = ret > 0
            elif "加權指數" in r.kind:
                if r.date not in tri or end not in tri:
                    continue
                y = ret > tri[end] / tri[r.date] - 1
            else:
                key = (r.date, r.horizon)
                if key not in pool_mean:
                    ids = raw[raw["date"] == pd.Timestamp(r.date)]["stock_id"].tolist()
                    rs = [close(s, end) / close(s, r.date) - 1 for s in ids if close(s, r.date) and close(s, end)]
                    pool_mean[key] = float(np.mean(rs)) if rs else np.nan
                if np.isnan(pool_mean[key]):
                    continue
                y = ret > pool_mean[key]
        con.execute("UPDATE prediction_log SET outcome = ?, resolved = ? WHERE date = ? AND kind = ? AND id = ?",
                    (float(y), end, r.date, r.kind, r.id))
        done += 1
    con.commit()
    return done


def summary(con) -> dict:
    """每種預測：已對帳筆數、平均預測、實際比例、Brier（模型 vs 平常比例）、5 組校準（滿 50 筆）。"""
    con.executescript(SCHEMA)
    t = pd.read_sql("SELECT * FROM prediction_log", con)
    if t.empty:
        return {}
    out = {"since": t["date"].min(), "kinds": []}
    for kind, g in t.groupby("kind", sort=False):
        d = g.dropna(subset=["outcome"])
        item = {"kind": kind, "pending": int(g["outcome"].isna().sum()), "resolved": int(len(d))}
        if len(d):
            p, y = d["p"].to_numpy(), d["outcome"].to_numpy()
            item.update({"mean_p": float(p.mean()), "actual": float(y.mean()), "brier": float(np.mean((p - y) ** 2))})
            if d["base"].notna().all():
                item["brier_base"] = float(np.mean((d["base"].to_numpy() - y) ** 2))
            if len(d) >= 50:
                q = pd.qcut(p, 5, labels=False, duplicates="drop")
                item["bins"] = [[float(p[q == k].mean()), float(y[q == k].mean()), int((q == k).sum())] for k in sorted(set(q))]
        out["kinds"].append(item)
    return out

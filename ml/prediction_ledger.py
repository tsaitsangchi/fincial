"""預測對帳：每天把操作建議頁上的機率存進資料庫，到期後自動比對實際結果。

記錄（prediction_log）：大盤 10／20 日上漲、大盤 10 日大漲 > 3%（與大跌 < −5%，若有）、20 日內漲／跌 ≥ 8%、各種個股名單。
結果的定義（與各模型的標籤相同）：
- 大盤 h 日上漲：加權指數 h 個交易日後的收盤 > 當天收盤；大漲／大跌：漲跌幅 > +3% ／ < −5%；20 日內：期間任何一天的收盤
- 個股（2026-12-02 起，任何結果到期前改成與 ml/stock_direction.py 的標籤相同）：t 日收盤後決定、t+1 開盤進、t+1+h 開盤出，
  含息與減資／分割還原（ml/returns.py）；停牌或價格斷點而無法計算時視為報酬 0（與模型相同）。
  - 跑贏加權指數：報酬 > 加權指數含息報酬（開盤值 = 含息報酬指數 × 開盤 ÷ 收盤）
  - 跑贏大盤：報酬 > 當天選股範圍等權重平均；上漲：報酬 > 0
  （原本用不含息的收盤價比含息的加權指數，除息的股票會被算成跑輸，除息旺季會低估命中率。）
由 ml/paper_trade.py 呼叫。
頁面上每檔股票的轉折、上漲（線圖比對）與四種走勢的機會，由 ml/stock_turning.py 記錄並自己對帳（SELF_RESOLVED）。
p 是頁面上的數字；照上線結果自動校正過的種類（ml/live_calibration.py，2026-12-04 的資料起），模型原本的數字另外記在 p_raw
（NULL = 和 p 相同）。自動校正用 p_raw 和結果算。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from returns import Returns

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
    p_raw    REAL,               -- 模型原本的數字（自動校正之前；NULL = 和 p 相同）
    PRIMARY KEY (date, kind, id)
) WITHOUT ROWID;
"""
INSERT = "INSERT OR IGNORE INTO prediction_log (date, kind, id, horizon, p, base, p_raw) VALUES (?,?,?,?,?,?,?)"


def ensure(con) -> None:
    """建表；2026-12-04 以前建的表補上 p_raw 欄。"""
    con.executescript(SCHEMA)
    if "p_raw" not in {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}:
        con.execute("ALTER TABLE prediction_log ADD COLUMN p_raw REAL")


def _pad(rows: list[tuple]) -> list[tuple]:
    """(date, kind, id, horizon, p, base[, p_raw])：沒有 p_raw 的補 NULL。"""
    return [tuple(r) + (None,) * (7 - len(r)) for r in rows]


def record(con, d: dict) -> int:
    rows = rows_for(d)
    if not rows:
        return 0
    ensure(con)
    con.executemany(INSERT, _pad(rows))
    con.commit()
    return len(rows)


def rows_for(d: dict) -> list[tuple]:
    """當天方向機率（data/paper_trading.json 的 direction）要記的列 (date, kind, id, horizon, p, base, p_raw)；
    p_raw 是自動校正之前的數字（沒有校正時 None）。ml/consistency_check.py 也用它確認對帳記的就是頁面上的數字。"""
    if not d:
        return []
    ds, rows = d["date"], []
    for h, m in (d.get("market") or {}).items():
        rows.append((ds, f"大盤 {h} 日上漲", "TAIEX", int(h), float(m["up"]), m.get("base"), m.get("up_raw")))
    if d.get("big_up"):
        rows.append((ds, "大盤 10 日大漲 > 3%", "TAIEX", 10, float(d["big_up"]["p"]), d["big_up"].get("base"), d["big_up"].get("p_raw")))
    if d.get("big_down"):
        rows.append((ds, "大盤 10 日大跌 < −5%", "TAIEX", 10, float(d["big_down"]["p"]), d["big_down"].get("base"),
                     d["big_down"].get("p_raw")))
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
    if h > 0:  # 全部股票（約 72 檔）的機率：檢查模型在整個選股範圍是否準，不只名單上的前後 10 檔
        for it in st.get("model_all", []):
            rows.append((ds, f"個股{rel}（全部股票）", it["stock_id"], h, float(it["p"]), st.get("base_beat"), it.get("p_raw")))
            for hh, base in (st.get("short_base") or {}).items():
                if it.get(f"p{hh}") is not None:
                    rows.append((ds, f"個股 {hh} 日跑贏加權指數（全部股票）", it["stock_id"], int(hh), float(it[f"p{hh}"]), base,
                                 it.get(f"p{hh}_raw")))
    if h > 0:
        for side in ("long", "short"):
            for it in st.get(side, []):
                beat = it["p"] if side == "long" else 1 - it["p"]
                rows.append((ds, f"個股{rel}", it["stock_id"], h, float(beat), st.get("base_beat")))
                if it.get("p_up") is not None:
                    rows.append((ds, "個股上漲", it["stock_id"], h, float(it["p_up"]), st.get("base_up")))
    return rows


def record_rows(con, rows: list[tuple]) -> int:
    """直接記錄 (date, kind, id, horizon, p, base[, p_raw])；例如拐點燈號的預警機率。"""
    ensure(con)
    con.executemany(INSERT, _pad(rows))
    con.commit()
    return len(rows)


LIGHT_SCHEMA = """
CREATE TABLE IF NOT EXISTS light_log (
    date    TEXT    NOT NULL,   -- 資料日期（燈號依這天收盤後的資料）
    id      TEXT    NOT NULL,   -- TAIEX（大盤拐點燈號）或個股代號（個股燈號）
    light   TEXT    NOT NULL,   -- 2026-12-08 起：深紅／紅／淺紅／灰／淺綠／綠／深綠（接下來的機會）；之前：綠燈／黃燈／紅燈／藍燈（趨勢）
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


CURVE_SCHEMA = """
CREATE TABLE IF NOT EXISTS turn_curve_log (
    date    TEXT    NOT NULL,   -- 資料日期（依這天收盤後的資料）
    id      TEXT    NOT NULL,   -- 個股代號
    curve   TEXT    NOT NULL,   -- JSON：接下來第 1–30 個交易日以前確認轉向的機會（docs/preregistration/turn_30.md）
    PRIMARY KEY (date, id)
) WITHOUT ROWID;
"""


def record_curves(con, rows: list[tuple]) -> int:
    """記錄當天頁面上每檔「接下來 30 天每一天的機會」(date, id, curve)；同一天只留第一次。
    30 個交易日後，個股燈號頁的「預測與實際對照」用這份記錄（之前沒有記錄的日子用同樣方法重算，標「重算」）。"""
    con.executescript(CURVE_SCHEMA)
    con.executemany("INSERT OR IGNORE INTO turn_curve_log (date, id, curve) VALUES (?,?,?)", rows)
    con.commit()
    return len(rows)


# 自己對帳的種類：
# - ml/stock_turning.py 的 resolve_chart：轉折、線圖比對的上漲與四種走勢
#   （各股票自己的交易日、收盤對收盤，和各自檢驗的標籤相同；docs/preregistration/live_review.md 2026-12-03 補充）
# - Rust 的 `fincial market-next5`：大盤 5 日漲 ≥ 2%、跌 ≤ −2%（docs/preregistration/market_3way_5d.md），
#   和 10 日內、30 日內曾經漲、跌超過 5.7%、9.8%（docs/preregistration/market_light_30d.md）
SELF_RESOLVED = ("確認轉向", "線圖比對", "5 日漲 ≥ 2%", "5 日跌 ≤ −2%", "大盤 10 日內", "大盤 30 日內", "核心 AI 的排名")


def due_index(kind_id: str, i: int, horizon: int) -> int:
    """對答案需要的最後一個交易日（在交易日曆中的位置）：大盤是 t+h 的收盤；個股是 t+1+h 的開盤。"""
    return i + horizon if kind_id == "TAIEX" else i + 1 + horizon


def resolve(con, raw: pd.DataFrame) -> int:
    """到期的預測補上結果（定義見檔案開頭）。交易日曆用加權指數的日 K。"""
    ensure(con)
    open_ = pd.read_sql("SELECT date, kind, id, horizon FROM prediction_log WHERE outcome IS NULL", con)
    open_ = open_[~open_["kind"].str.contains("|".join(SELF_RESOLVED))]
    if open_.empty:
        return 0
    tx = pd.read_sql("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date", con)
    cal = tx["date"].tolist()
    pos = {d: i for i, d in enumerate(cal)}
    last = len(cal) - 1
    tclose = dict(zip(tx["date"], tx["close"]))
    tri = dict(con.execute("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'").fetchall())  # 含息報酬指數
    # 含息報酬指數的開盤值（與 ml/stock_direction.py 相同：當天沒有除息，用加權指數的開盤／收盤比例換算）
    tro = {d: tri[d] * o / c for d, o, c in zip(tx["date"], tx["open"], tx["close"]) if d in tri and o and c}
    open_["i"] = open_["date"].map(pos)
    open_ = open_.dropna(subset=["i"])
    open_["i"] = open_["i"].astype(int)
    due = open_[[due_index(r.id, r.i, r.horizon) <= last for r in open_.itertuples()]]
    stocks = due[due["id"] != "TAIEX"]
    rt = None
    if len(stocks):
        pool_days = pd.to_datetime(stocks.loc[stocks["kind"].str.contains("跑贏大盤"), "date"].unique())
        ids = set(stocks["id"]) | set(raw.loc[raw["date"].isin(pool_days), "stock_id"])
        start = str((pd.Timestamp(stocks["date"].min()) - pd.Timedelta(days=120)).date())  # 價格斷點的判斷需要事件前幾天的資料
        rt = Returns(con, sorted(ids), pd.to_datetime(cal).to_numpy(), start=start)

    def hold(sid: str, i: int, h: int) -> float:
        r = rt.hold(sid, i, h)
        return 0.0 if np.isnan(r) else r  # 停牌或價格斷點：視為 0（與模型的標籤相同，不排除）

    pool_mean: dict[tuple[str, int], float] = {}
    done = 0
    for r in due.itertuples():
        i = r.i
        end = cal[due_index(r.id, i, r.horizon)]
        if r.id == "TAIEX" and "日內" in r.kind:  # 拐點燈號的預警：期間內任何一天的收盤（路徑）
            path = [tclose[cal[k]] / tclose[r.date] - 1 for k in range(i + 1, i + r.horizon + 1)]
            y = min(path) <= -0.08 if "跌" in r.kind else max(path) >= 0.08
        elif r.id == "TAIEX":
            ret = tclose[end] / tclose[r.date] - 1
            y = ret > (0.03 if "大漲" in r.kind else 0) if "大跌" not in r.kind else ret < -0.05
        else:
            ret = hold(r.id, i, r.horizon)
            if r.kind == "個股上漲":
                y = ret > 0
            elif "加權指數" in r.kind:
                e0 = cal[i + 1]
                if e0 not in tro or end not in tro:
                    continue
                y = ret > tro[end] / tro[e0] - 1
            else:  # 跑贏大盤：選股範圍等權重平均
                key = (r.date, r.horizon)
                if key not in pool_mean:
                    members = raw.loc[raw["date"] == pd.Timestamp(r.date), "stock_id"].tolist()
                    pool_mean[key] = float(np.mean([hold(s, i, r.horizon) for s in members])) if members else np.nan
                if np.isnan(pool_mean[key]):
                    continue
                y = ret > pool_mean[key]
        con.execute("UPDATE prediction_log SET outcome = ?, resolved = ? WHERE date = ? AND kind = ? AND id = ?",
                    (float(y), end, r.date, r.kind, r.id))
        done += 1
    con.commit()
    return done


def summary(con) -> dict:
    """每種預測：已對帳筆數、平均預測、實際比例、Brier（模型 vs 平常比例）、5 組校準（滿 50 筆），
    和自動校正的狀態（ml/live_calibration.py 當天的結果；名單類不另外校正，沒有這一項）。"""
    import live_calibration as lc

    ensure(con)
    t = pd.read_sql("SELECT * FROM prediction_log", con)
    if t.empty:
        return {}
    cal = lc.status()
    ck = cal.get("kinds") or {}
    out = {"since": t["date"].min(), "kinds": [],
           "calibration": {"as_of": cal.get("as_of"), "rule": cal.get("rule"), "min_blocks": cal.get("min_blocks"),
                           "cap_points": cal.get("cap_points"), "applied": cal.get("applied") or []} if cal else None}
    keep = ("status", "text", "applied", "shift_points", "capped", "blocks", "need_blocks", "ready_by")
    for kind, g in t.groupby("kind", sort=False):
        d = g.dropna(subset=["outcome"])
        item = {"kind": kind, "pending": int(g["outcome"].isna().sum()), "resolved": int(len(d))}
        if kind in ck:
            item["calibration"] = {k: ck[kind][k] for k in keep if k in ck[kind]}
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

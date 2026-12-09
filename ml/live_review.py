"""實際結果檢討（事先設定 docs/preregistration/live_review.md）。

每天收盤後，用上線後的實際結果（預測對帳 prediction_log、燈號 light_log、紙上交易、權證）和模型說的比較，
寫入 data/live_review.json（操作建議頁的「實際結果檢討」）。正式檢討日（滿 1、3 個月，之後每 3 個月）
當天或之後第一次執行的結果存進資料庫 live_review_snapshots，之後不再改動。

用法：ml/.venv/bin/python ml/live_review.py
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, "ml")
import market_calendar as mc  # noqa: E402
import prediction_ledger as pl  # noqa: E402
import stock_model as s1  # noqa: E402
from returns import Returns  # noqa: E402

OUT = Path("data/live_review.json")
PAPER_FILE = Path("data/paper_trading.json")
STOCK_TURNING_FILE = Path("data/stock_turning.json")
DOC = "docs/preregistration/live_review.md"
START = "2026-11-30"
MILESTONES = [("滿 1 個月", "2027-01-04"), ("滿 3 個月", "2027-03-02"), ("滿 6 個月", "2027-06-01"),
              ("滿 9 個月", "2027-09-01"), ("滿 12 個月", "2027-12-01")]
MIN_SHOW, MIN_JUDGE = 5, 10  # 滿 5 期顯示實際可行機率；滿 10 期才判定
OVERDUE = 3  # 到期超過幾個交易日還沒對帳就列出
LIGHT_H = 20
B = 10000
SNAP_SCHEMA = """
CREATE TABLE IF NOT EXISTS live_review_snapshots (
    milestone  TEXT PRIMARY KEY,   -- 正式檢討日
    name       TEXT NOT NULL,
    taken_on   TEXT NOT NULL,      -- 實際存檔的日期
    data_as_of TEXT NOT NULL,
    review     TEXT NOT NULL       -- 當時的 data/live_review.json（不含存檔紀錄）
)
"""


def eta(first: str, tdays: float) -> str:
    """從 first 起第 tdays 個交易日的日期（扣掉休市日；颱風假等臨時休市無法預知）。"""
    return str(np.busday_offset(np.datetime64(first), math.ceil(tdays), roll="forward", holidays=mc.holidays()))


def periods(days: list[str], hz: dict[str, int], pos: dict[str, int]) -> list[list[str]]:
    """持有期間重疊的預測日算同一期：從一期的第一天起，持有天數內的預測日都屬於這一期。"""
    out, cur, end = [], [], -1
    for d in days:
        if pos[d] >= end:
            if cur:
                out.append(cur)
            cur, end = [d], pos[d] + hz[d]
        else:
            cur.append(d)
    if cur:
        out.append(cur)
    return out


def judge(x: np.ndarray, e: float) -> dict:
    """以期為單位 bootstrap：實際可行機率 P(平均 > 0)、P(實際平均 ≥ 模型說的)，再依事先設定判定。"""
    n = len(x)
    r = {"periods": int(n), "actual": float(x.mean()) if n else None, "expected": float(e) if n else None,
         "p_feasible": None, "p_vs_expected": None, "status": "累積中"}
    if n < MIN_SHOW:
        return r
    draws = x[np.random.default_rng(20261202).integers(0, n, (B, n))].mean(axis=1)
    r["p_feasible"] = float((draws > 0).mean())
    r["p_vs_expected"] = float((draws >= e).mean())
    if r["p_vs_expected"] < 0.01:
        r["status"] = "明顯低於預期"
    elif n < MIN_JUDGE:
        r["status"] = "累積中（可參考）"
    elif r["p_vs_expected"] < 0.10:
        r["status"] = "低於預期"
    elif r["p_feasible"] >= 0.80:
        r["status"] = "實際確認有效"
    else:
        r["status"] = "符合預期"
    return r


def day_stat(g: pd.DataFrame, typ: str) -> tuple[float, float] | None:
    """當天的結果與模型說的（事先設定的表）。g 只含已對帳的列。"""
    p, y, b = g["p"].to_numpy(float), g["outcome"].to_numpy(float), g["base"].to_numpy(float)
    if typ == "market":
        if np.isnan(b).any():
            return None
        return float(np.mean((b - y) ** 2 - (p - y) ** 2)), float(np.mean((p - b) ** 2))
    if typ == "spread":
        o = np.argsort(p, kind="stable")
        lo, hi = o[: len(o) // 2], o[len(o) // 2:]
        return float(y[hi].mean() - y[lo].mean()), float(p[hi].mean() - p[lo].mean())
    if np.isnan(b).any():
        return None
    s = 1.0 if p.mean() >= b.mean() else -1.0
    return float(s * (y.mean() - b.mean())), float(abs(p.mean() - b.mean()))


def ledger_items(con, cal: list[str], pos: dict[str, int]) -> list[dict]:
    t = pd.read_sql("SELECT * FROM prediction_log", con)
    t = t[t["date"].isin(pos)]
    last = len(cal) - 1
    latest = int(t["date"].map(pos).max()) if len(t) else last
    items = []
    for kind, g in t.groupby("kind", sort=False):
        market = bool((g["id"] == "TAIEX").all())
        per_day = g.groupby("date")
        varies = bool((per_day["p"].nunique() > 1).any() and per_day.size().max() >= 4)
        typ = "market" if market else "spread" if varies else "one"
        hz = per_day["horizon"].max().to_dict()
        days = sorted(hz)
        res = g.dropna(subset=["outcome"])
        stats = {d: s for d, gd in res.groupby("date") if (s := day_stat(gd, typ)) is not None}
        who = "TAIEX" if market else "stock"  # 大盤 t+h 收盤對答案；個股 t+1+h 開盤（prediction_ledger.due_index）
        done = [q for q in periods(days, hz, pos) if pl.due_index(who, pos[q[-1]], hz[q[-1]]) <= last and any(d in stats for d in q)]
        x = np.array([np.mean([stats[d][0] for d in q if d in stats]) for q in done])
        e = float(np.mean([np.mean([stats[d][1] for d in q if d in stats]) for q in done])) if done else 0.0
        due = g["date"].map(pos) + g["horizon"] + (0 if market else 1) + OVERDUE <= last
        overdue = g[g["outcome"].isna() & due]
        item = {"group": "大盤機率" if market else "個股名單", "name": kind, "type": typ, "horizon": int(max(hz.values())),
                "first": days[0], "resolved": int(len(res)), "pending": int(g["outcome"].isna().sum()),
                "overdue": int(len(overdue)), "overdue_examples": [f"{r.date} {r.id}" for r in overdue.head(5).itertuples()],
                **judge(x, e)}
        if len(res):
            mp, ar, mb = float(res["p"].mean()), float(res["outcome"].mean()), float(res["base"].mean())
            item.update({"mean_p": mp, "actual_rate": ar, "base": None if math.isnan(mb) else mb})
            if typ == "market":
                item["compare"] = f"平均說 {mp:.0%}，實際發生 {ar:.0%}" + ("" if math.isnan(mb) else f"（平常 {mb:.0%}）")
            elif typ == "spread" and item["actual"] is not None:
                item["compare"] = (f"看好的一半，實際發生的比例比另一半{'高' if item['actual'] >= 0 else '低'} {abs(item['actual']) * 100:.0f} 個百分點"
                                   f"（模型說高 {item['expected'] * 100:.0f} 個百分點）")
            elif typ == "one" and not math.isnan(mb):
                item["compare"] = f"實際發生 {ar:.0%}（平常 {mb:.0%}，模型說 {mp:.0%}）"
        item["idle_days"] = latest - pos[days[-1]]
        if item["idle_days"] > 5 and item["status"].startswith("累積中"):
            # 名單或模型更換（例如「跑贏大盤」改成「跑贏加權指數」）、或只在特定情況才有的預測（例如高波動時期的反彈名單）
            item["status"] = f"累積中（最近 {item['idle_days']} 個交易日沒有新的預測）"
        elif item["periods"] < MIN_JUDGE:
            # 持有到下次到期的名單（每天的持有天數不同）：第一期到第一個到期日，之後一期約是一個到期週期（21 個交易日）
            # 每天固定天數的機會（轉折、線圖比對；prediction_ledger.SELF_RESOLVED）：一期就是那個天數，例如四種走勢 30 個交易日
            fixed = any(k in kind for k in pl.SELF_RESOLVED)
            length = item["horizon"] if fixed else 21 if g["horizon"].nunique() > 1 or item["horizon"] > 20 else item["horizon"]
            item["ready_by"] = eta(days[0], hz[days[0]] + (MIN_JUDGE - 1) * length + 1)
        items.append(item)
    return items


def stock_light_item(con, cal: list[str], pos: dict[str, int]) -> dict:
    """個股趨勢（2026-12-07 以前的燈號）：上漲趨勢比下跌趨勢之後 20 個交易日的報酬差（含息還原、t+1 開盤進出；基準相同所以相減後抵銷）。
    light_log 的 state 一直是趨勢（1 上漲、−1 下跌）；2026-12-08 起燈號改成只說未來的機會（docs/preregistration/future_lights.md），
    新燈號的好壞看換算用的機會的對帳（個股 20 日後上漲），這一項照原本的方法繼續量趨勢。"""
    expected = None
    if STOCK_TURNING_FILE.exists():
        lv = json.loads(STOCK_TURNING_FILE.read_text()).get("light_validation", {}).get("多頭比空頭", {})
        expected = lv.get("平均差")
    item = {"group": "燈號", "name": "個股趨勢（12-07 以前的燈號）：上漲趨勢比下跌趨勢（之後一個月）", "type": "light", "horizon": LIGHT_H,
            "expected_backtest": expected, **judge(np.array([]), 0.0)}
    lg = pd.read_sql("SELECT date, id, state FROM light_log WHERE id != 'TAIEX'", con)
    lg = lg[lg["date"].isin(pos)]
    if lg.empty:
        item["compare"] = "從下一次每日更新開始記錄"
        return item
    rt = Returns(con, sorted(lg["id"].unique()), pd.to_datetime(cal).to_numpy(), start=str(int(START[:4]) - 1) + "-01-01")
    last = len(cal) - 1
    stats = {}
    for d, g in lg.groupby("date"):
        i = pos[d]
        if i + 1 + LIGHT_H > last:
            continue
        r = np.array([rt.hold(s, i, LIGHT_H) for s in g["id"]])
        bull, bear = r[(g["state"] == 1).to_numpy()], r[(g["state"] == -1).to_numpy()]
        if np.isfinite(bull).any() and np.isfinite(bear).any():
            stats[d] = float(np.nanmean(bull) - np.nanmean(bear))
    days = sorted(lg["date"].unique())
    hz = {d: LIGHT_H for d in days}  # 相隔 20 個交易日的兩天，持有期間只共用一個開盤價，不重疊
    done = [q for q in periods(days, hz, pos) if pos[q[-1]] + LIGHT_H + 1 <= last and any(d in stats for d in q)]
    x = np.array([np.mean([stats[d] for d in q if d in stats]) for q in done])
    e = float(expected) if expected is not None else 0.0
    item.update({"first": days[0], "resolved": len(stats), "pending": len(days) - len(stats), "overdue": 0, **judge(x, e)})
    item["compare"] = (f"上漲趨勢的股票比下跌趨勢的{'多' if item['actual'] >= 0 else '少'}賺 {abs(item['actual']):.2%}（過去平均多 {e:.2%}）"
                       if item["actual"] is not None else f"已記錄 {len(days)} 天，第一批 {LIGHT_H} 個交易日後對答案（過去平均多 {e:.2%}）")
    if item["periods"] < MIN_JUDGE:
        item["ready_by"] = eta(days[0], MIN_JUDGE * LIGHT_H + 1)
    return item


def market_light(con, cal: list[str], pos: dict[str, int]) -> dict:
    """大盤趨勢規則（2026-12-07 以前的大盤燈號，R3 漲跌 10% 轉折）：依規則持有 0050／00632R／空手（t 日收盤後決定、t+1 開盤換），
    和一直持有 0050 比較。只描述。light_log 的 holding 一直是這個規則的持有；燈號 2026-12-08 起改成只說未來 5 天的機會。"""
    lg = pd.read_sql("SELECT date, light, state, holding FROM light_log WHERE id = 'TAIEX' ORDER BY date", con)
    lg = lg[lg["date"].isin(pos)]
    if lg.empty:
        return {"days": 0, "note": "從下一次每日更新開始記錄"}
    rt = Returns(con, ["0050", "00632R"], pd.to_datetime(cal).to_numpy(), start=str(int(START[:4]) - 1) + "-01-01")
    held = dict(zip(lg["date"], lg["holding"]))
    first, last = pos[lg["date"].iloc[0]], len(cal) - 1
    cur, follow, bench, hist = None, [], [], []
    for k in range(first, last - 1):
        cur = held.get(cal[k], cur)  # 沒有記錄的日子（每日更新失敗）沿用前一天的持有
        hist.append(cur)
        b = rt.hold("0050", k, 1)
        f = rt.hold(cur, k, 1) if cur in ("0050", "00632R") else 0.0
        if np.isfinite(b) and np.isfinite(f):
            follow.append(f)
            bench.append(b)
    switches = sum(1 for a, b in zip(hist, hist[1:]) if a != b)
    st_today = int(lg["state"].iloc[-1])
    out = {"days": len(follow), "first": lg["date"].iloc[0], "light_today": lg["light"].iloc[-1], "holding_today": lg["holding"].iloc[-1],
           "trend_today": {1: "上漲趨勢", -1: "下跌趨勢"}.get(st_today, "空手"),
           "switches": switches, "note": "這個規則一年只換幾次，要好幾年才看得出好壞，這裡只記錄。"}
    if follow:
        out.update({"follow": float(np.prod(1 + np.array(follow)) - 1), "hold_0050": float(np.prod(1 + np.array(bench)) - 1)})
    return out


def paper_items(con) -> list[dict]:
    """紙上交易各策略：沿用原規則（滿 12 期、可行機率 < 30% 淘汰），只顯示進度。"""
    if not PAPER_FILE.exists():
        return []
    d = json.loads(PAPER_FILE.read_text())
    first = dict(con.execute("SELECT strategy, MIN(signal_date) FROM paper_signals GROUP BY strategy").fetchall())
    hold = dict(con.execute("SELECT strategy, MAX(hold_days) FROM paper_signals GROUP BY strategy").fetchall())
    out = []
    for k, meta in d.get("strategies", {}).items():
        r = d.get("results", {}).get(k, {})
        n = int(r.get("已完成期數", 0))
        item = {"name": k, "version": meta.get("version"), "periods": n, "holding": int(r.get("持有中", 0)),
                "mean": r.get("每期平均"), "cum": r.get("累計淨報酬"), "p_feasible": r.get("可行機率"),
                "history_feasibility": meta.get("history_feasibility"), "retired": bool(meta.get("retired"))}
        h = hold.get(k)
        if k == "B":
            item["note"] = "只在大盤特別會漲跌的時期才有名單"
        elif n < 12 and k in first and h:
            item["ready_by"] = eta(first[k], 12 * (21 if h >= 12 else h))  # 每月換股的策略一期約 21 個交易日
        out.append(item)
    return out


def warrant_items(con) -> list[dict]:
    """權證組合與方向型權證：沿用原規則（滿 6 個月才算可行機率），顯示實際 vs 預估。"""
    import warrants as wr
    out = []
    d = wr.dir_paper_summary(con)
    # 方向型 2026-12-09 起照方向機率挑、放 15 天；之前的挑法（12-04 到 12-08 照虛線挑、放 15 天，12-03 以前照方向模型挑、放 20 天）
    # 各自另外列（照舊結算，不混在一起）
    when = {"照虛線挑": "12-04 到 12-08 ", "照方向模型挑": "12-03 以前"}
    olds = [(f"方向型權證（{when.get(o['rule'], '')}{o['rule']}、放 {o.get('hold_days', '—')} 天）", o) for o in d.get("olds") or []]
    for name, s in (("權證組合（跨式）", wr.paper_summary(con)), ("方向型權證（照方向機率挑、放 15 天）", {k: v for k, v in d.items() if k != "olds"}),
                    *olds):
        if not s:
            continue
        item = {"name": name, "settled": s.get("settled", 0), "holding": s.get("holding", 0), "pending": s.get("pending", 0),
                "failed": s.get("failed", 0), "mean": s.get("mean"), "pred_mean": s.get("pred_mean"), "win": s.get("win"),
                "pred_p_win": s.get("pred_p_win"), "dir_ok": s.get("dir_ok"), "pred_p_dir": s.get("pred_p_dir"),
                "months": s.get("months", 0), "p_feasible": s.get("feasibility")}
        if s.get("feasibility") is None and s.get("first_signal"):
            item["ready_by"] = str((pd.Timestamp(s["first_signal"]) + pd.DateOffset(months=6)).date())
        out.append(item)
    return out


def milestones(con, review: dict) -> list[dict]:
    """正式檢討日當天（或之後第一次執行）存檔；已存的不再改動。"""
    con.executescript(SNAP_SCHEMA)
    today = str(pd.Timestamp.now(tz="Asia/Taipei").date())
    have = {m: (t, a, json.loads(r)) for m, t, a, r in con.execute("SELECT milestone, taken_on, data_as_of, review FROM live_review_snapshots")}
    out = []
    for name, date in MILESTONES:
        if date not in have and today >= date:
            con.execute("INSERT INTO live_review_snapshots VALUES (?,?,?,?,?)",
                        (date, name, today, review["as_of"], json.dumps(review, ensure_ascii=False, default=str)))
            con.commit()
            have[date] = (today, review["as_of"], review)
        m = {"name": name, "date": date, "done": date in have}
        if date in have:
            snap = have[date][2]
            m.update({"taken_on": have[date][0], "data_as_of": have[date][1],
                      "status_counts": {k: int(v) for k, v in pd.Series([i["status"] for i in snap["items"]]).value_counts().items()},
                      "flagged": [i["name"] for i in snap["items"] if i["status"] in ("低於預期", "明顯低於預期") or i.get("overdue")]})
        out.append(m)
    return out


def main() -> None:
    con = sqlite3.connect(s1.DB, timeout=120)
    con.executescript(pl.SCHEMA)
    con.executescript(pl.LIGHT_SCHEMA)
    cal = [r[0] for r in con.execute("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")]
    pos = {d: i for i, d in enumerate(cal)}
    review = {"as_of": cal[-1], "since": START, "doc": DOC,
              "items": ledger_items(con, cal, pos) + [stock_light_item(con, cal, pos)],
              "market_light": market_light(con, cal, pos), "paper": paper_items(con), "warrants": warrant_items(con)}
    review["milestones"] = milestones(con, review)
    con.close()
    OUT.write_text(json.dumps(review, ensure_ascii=False, indent=1, default=str))

    print(f"# 實際結果檢討（資料到 {review['as_of']}；{START} 起；事先設定 {DOC}）")
    print("正式檢討：" + "、".join(f"{m['date']}（{m['name']}，{'已存檔' if m['done'] else '未到'}）" for m in review["milestones"]))
    for i in review["items"]:
        pf = "—" if i["p_feasible"] is None else f"{i['p_feasible']:.0%}"
        pv = "—" if i["p_vs_expected"] is None else f"{i['p_vs_expected']:.0%}"
        extra = f"｜到期未對帳 {i['overdue']} 筆：{'、'.join(i['overdue_examples'])}" if i.get("overdue") else ""
        print(f"- {i['name']}：{i['periods']} 期（已對帳 {i.get('resolved', 0)}、未到期 {i.get('pending', 0)}）｜{i.get('compare', '—')}｜"
              f"實際可行機率 {pf}、P(實際 ≥ 模型說的) {pv}｜{i['status']}" + (f"，約 {i['ready_by']} 滿 10 期" if i.get("ready_by") else "") + extra)
    ml_ = review["market_light"]
    if ml_.get("days"):
        print(f"- 大盤燈號：{ml_['days']} 天、切換 {ml_['switches']} 次，依燈號 {ml_['follow']:+.2%}、一直持有 0050 {ml_['hold_0050']:+.2%}"
              f"（今天 {ml_['light_today']}、持有 {ml_['holding_today']}）")
    else:
        print(f"- 大盤燈號：{ml_.get('note', '')}")
    for p in review["paper"]:
        f = "—" if p["p_feasible"] is None else f"{p['p_feasible']:.0%}"
        print(f"- 紙上交易 {p['name']}：已完成 {p['periods']} 期、持有中 {p['holding']}，可行機率 {f}"
              + (f"，約 {p['ready_by']} 滿 12 期" if p.get("ready_by") else "") + (f"（{p['note']}）" if p.get("note") else ""))
    for w in review["warrants"]:
        print(f"- {w['name']}：已結算 {w['settled']} 筆、持有中 {w['holding']}、待進場 {w['pending']}"
              + (f"，平均 {w['mean']:+.1%}（預估 {w['pred_mean']:+.1%}）" if w.get("mean") is not None else "")
              + (f"，約 {w['ready_by']} 滿 6 個月" if w.get("ready_by") else ""))


if __name__ == "__main__":
    main()

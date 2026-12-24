"""一致性檢查（使用者要求，2026-12-03）：每晚最後確認
- 同一件事在不同分頁的數字一樣（不一樣時，說清楚兩個數字各自從哪裡來）
- 連動的 ETF（0050、00631L、00632R）彼此合理
- 各分頁用的是同一天的資料，預測對帳記下的就是頁面上的數字

只檢查、不改任何數字。結果寫入 data/consistency.json，「系統健康」顯示；有「不一致」時整塊標紅。
每一項：一致（沒問題）、提醒（說得通，但要知道）、不一致（同一件事兩個數字，或資料出錯）。

用法：ml/.venv/bin/python ml/consistency_check.py
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, "ml")
import prediction_ledger as pl  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning as stt  # noqa: E402

OUT = Path("data/consistency.json")
PT_FILE, W_FILE = Path("data/paper_trading.json"), Path("data/warrants_top.json")
TP_FILE = stt.TURNING  # 大盤燈號（ml/turning_points.py）
CAL_FILE = Path("data/live_calibration.json")  # 照上線結果自動校正（ml/live_calibration.py）
N5_FILE = Path("data/market_next5.json")  # 大盤之後 5 個交易日的三個機會（Rust 的 fincial market-next5）
N5_KINDS = ("大盤 5 日漲 ≥ 2%", "大盤 5 日跌 ≤ −2%")  # 和 crates/features/src/next5.rs 的 KIND_UP、KIND_DOWN 相同
# 連動的 ETF：代號 → (標的, 1 = 同方向（兩倍槓桿）、−1 = 反方向)
LINKED = {"00631L": ("0050", 1), "00632R": ("0050", -1)}
SAME = 0.005  # 同一個模型的同一個數字：頁面顯示到整數百分比，差半個百分點以內算相同
DIFF = 0.05  # 不同算法回答同一個問題：差 5 個百分點以上，就是同一件事兩個數字
OK, NOTE, BAD = "一致", "提醒", "不一致"
RANK = {OK: 0, NOTE: 1, BAD: 2}
# 燈號（2026-12-08 起只說未來的機會，docs/preregistration/future_lights.md）：資料裡就是畫面上的名稱，七種。
# 色系：紅色系 1（往上的機會比平常高）、綠色系 −1、灰 0
LIGHT_SIDE = {"深紅": 1, "紅": 1, "淺紅": 1, "灰": 0, "淺綠": -1, "綠": -1, "深綠": -1}


def lname(light: str | None) -> str:
    return light or "沒有燈號"
SHOW = 8  # 每一項最多列幾個例子
# 同一個模型卻不同時可能的原因：有一步用了舊資料；或是 2026-12-02 以前的資料——那時操作建議的股票期貨名單（做多／做空）
# 只在有股票期貨的股票裡排名後算機率，和全部股票一起排名的差一點（12-03 起統一，ml/paper_trade.py）
POOL_WHY = ("通常是有一步用了舊資料。2026-12-02 以前的資料，操作建議的做多／做空名單只在有股票期貨的股票裡排名後算，"
            "會和其他分頁差一點（12-03 起已統一）。")


def load(p: Path) -> dict:
    return json.loads(p.read_text()) if p.exists() else {}


def result(name: str, status: str, detail: str, examples: list[str] | None = None) -> dict:
    ex = examples or []
    return {"name": name, "status": status, "detail": detail, "examples": ex[:SHOW], "more": max(0, len(ex) - SHOW)}


def pc(x: float | None) -> str:
    return "—" if x is None else f"{x:.0%}"


def opposite(a: float, b: float) -> bool:
    """一個明顯偏漲（≥ 55%）、另一個明顯偏跌（≤ 45%）。"""
    return (a >= 0.55 and b <= 0.45) or (b >= 0.55 and a <= 0.45)


def all_stocks(st: dict) -> list[dict]:
    return st.get("stocks", []) + st.get("watch", [])


def dates(st: dict, cc: dict, pt: dict, w: dict, risk_date: dict, tpj: dict, n5: dict) -> dict:
    name = "各分頁的資料日期"
    ds = {"大盤燈號": tpj.get("as_of"), "大盤 5 天機會": n5.get("as_of"), "個股燈號": st.get("as_of"), "線圖比對": cc.get("as_of"), "今日重點與操作建議": (pt.get("direction") or {}).get("date"),
          "權證": w.get("as_of"), "權證用的燈號": (w.get("directional") or {}).get("light_as_of"),
          "今日風險（大盤）": risk_date.get("market"), "今日風險（個股）": risk_date.get("stock")}
    have = {k: v for k, v in ds.items() if v}
    if not have:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    last = max(have.values())
    old = [f"{k}：{v}" for k, v in have.items() if v < last]
    none = [k for k, v in ds.items() if not v]
    if old:
        return result(name, BAD, f"有的分頁還是舊資料（最新是 {last}），同一件事在不同分頁會是不同的數字；通常是那一步失敗了，看下面的步驟表。", old)
    if none:
        return result(name, NOTE, f"都是 {last} 的資料；{'、'.join(none)}沒有資料。")
    return result(name, OK, f"都是 {last} 的資料。")


def market(pt: dict, mk: dict) -> dict:
    """今日風險和今日重點、操作建議的大漲／大跌。2026-12-03 起今日風險的大跌也用大跌模型（使用者決定統一），
    只有大跌模型沒有資料時，今日風險才退回風險模型的數字（ui/app.js loadRisk）。
    大漲：今日風險也顯示今日重點的數字（照上線結果自動校正過的話是調整後的）；這裡比的是調整前的數字和風險模型的紀錄。"""
    name = "大盤兩週後漲超過 3%、大跌預警的機會"
    d = pt.get("direction") or {}
    bu, bd = (d.get("big_up") or {}).get("p"), (d.get("big_down") or {}).get("p")
    bu_raw = (d.get("big_up") or {}).get("p_raw", bu)
    up_r = mk.get("p_up3_10")
    status, ok, ex = OK, [], []
    if bu is not None and up_r is not None:
        if abs(bu_raw - up_r) > SAME:
            status = BAD
            ex.append(f"兩週後漲超過 3%：今日風險 {pc(up_r)}、今日重點與操作建議 {pc(bu)}（應該是同一個數字）")
        else:
            ok.append(f"兩週後漲超過 3% 都是 {pc(bu)}")
    if bd is not None:
        ok.append(f"大跌預警（兩週後跌超過 5%）都用大跌模型（有歷史驗證），{pc(bd)}")
    else:
        status = max(status, NOTE, key=RANK.get)
        ex.append("大跌模型今天沒有資料：今日風險暫時顯示風險模型的數字（僅供參考），今日重點和操作建議不顯示")
    if not ok and not ex:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    if status == BAD:
        return result(name, BAD, "同一件事在今日風險和今日重點是不同的數字。" + ("；".join(ok) + "。" if ok else ""), ex)
    if status == NOTE:
        return result(name, NOTE, ("；".join(ok) + "。" if ok else "") + "大跌見下面。", ex)
    return result(name, OK, "今日風險和今日重點相同：" + "；".join(ok) + "。")


def stock_up(st: dict, pt: dict) -> dict:
    """「上漲／下跌的機會」：2026-12-03 起今日重點、操作建議的名單也顯示個股燈號的數字（線圖比對，使用者決定統一；
    方向模型的上漲機率只記在預測對帳，不顯示）。這裡確認名單上的股票在個股燈號都有這個數字（沒有時頁面顯示「—」）。"""
    name = "個股上漲的機會"
    probs = {x["stock_id"]: x.get("prob") or {} for x in all_stocks(st)}
    s = (pt.get("direction") or {}).get("stocks") or {}
    listed = list(dict.fromkeys(it["stock_id"] for side in ("model_long", "model_short", "long", "short") for it in s.get(side, [])))
    if not listed:
        return result(name, NOTE, "名單上沒有股票，沒有檢查。")
    missing = [sid for sid in listed if probs.get(sid, {}).get("up") is None]
    by = "照核心 AI 的排名" if st.get("light_rule") == stt.AI_RULE else "線圖比對"
    if missing:
        return result(name, NOTE, f"今日重點、操作建議和個股燈號都用同一個上漲機會（{by}）；名單上 {len(missing)} 檔在個股燈號沒有這個數字，"
                                  "頁面顯示「—」。", missing)
    return result(name, OK, f"今日重點、操作建議和個股燈號都用同一個上漲機會（{by}，有歷史驗證）；名單上 {len(listed)} 檔都有數字。")


def stock_beat(st: dict, pt: dict, w: dict) -> dict:
    """「跑贏大盤（加權指數）的機會」：個股燈號、今日重點、操作建議、權證都來自同一個方向模型，應該完全相同。"""
    s = (pt.get("direction") or {}).get("stocks") or {}
    rel = (s.get("relative_name") or "跑贏大盤").split("（")[0]
    name = f"個股{rel}的機會"
    beat = {x["stock_id"]: (x.get("prob") or {}).get("beat") for x in all_stocks(st)}
    names = {x["stock_id"]: x.get("name", "") for x in all_stocks(st)}
    pairs = []  # (哪裡, 代號, 頁面上的數字, 個股燈號換算後應該是)
    flip = lambda b, f: None if b is None else (1 - b if f else b)  # noqa: E731
    for it in s.get("model_all", []):
        pairs.append(("預測對帳（全部股票）", it["stock_id"], it["p"], flip(beat.get(it["stock_id"]), False)))
    for side, label, f in (("model_long", "今日重點、操作建議（看好）", False), ("model_short", "今日重點、操作建議（不看好，跑輸的機會）", True)):
        pairs += [(label, it["stock_id"], it["p"], flip(beat.get(it["stock_id"]), f)) for it in s.get(side, [])]
    if s.get("method") == "model":  # 股票期貨名單的機率也改用模型時
        for side, label, f in (("long", "操作建議（做多）", False), ("short", "操作建議（做空，跑輸的機會）", True)):
            pairs += [(label, it["stock_id"], it["p"], flip(beat.get(it["stock_id"]), f)) for it in s.get(side, [])]
    for c in (w.get("directional") or {}).get("top", []):  # 2026-12-04 起方向型權證不用方向模型（12-09 起照一個月的方向機率：chance），沒有 p_dir
        if c.get("p_dir") is not None:
            pairs.append((f"權證（{c['side']}）", c["stock_id"], c["p_dir"], flip(beat.get(c["stock_id"]), c["side"] != "看多")))
    both = [x for x in pairs if x[3] is not None]
    if not both:
        return result(name, NOTE, "沒有可以比較的數字，沒有檢查。")
    bad = [f"{sid} {names.get(sid, '')}：{wh} {pc(a)}、個股燈號換算 {pc(b)}" for wh, sid, a, b in both if abs(a - b) > SAME]
    if bad:
        return result(name, BAD, f"同一個方向模型的「{rel}的機會」在不同分頁不同（{len(bad)} 個）。" + POOL_WHY, bad)
    return result(name, OK, f"個股燈號、今日重點、操作建議、權證都來自同一個方向模型，{len(both)} 個數字都相同。")


def stock_extreme(st: dict, ext: dict) -> dict:
    name = "個股暴漲暴跌的機會"
    names = {x["stock_id"]: x.get("name", "") for x in st.get("stocks", [])}
    pairs = [(x["stock_id"], (x.get("prob") or {}).get("extreme"), ext.get(x["stock_id"])) for x in st.get("stocks", [])]
    both = [(s, a, b) for s, a, b in pairs if a is not None and b is not None]
    bad = [f"{s} {names.get(s, '')}：個股燈號 {pc(a)}、今日風險 {pc(b)}" for s, a, b in both if abs(a - b) > SAME]
    bad += [f"{s} {names.get(s, '')}：個股燈號沒有數字、今日風險 {pc(b)}" for s, a, b in pairs if a is None and b is not None]
    if not both and not bad:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    if bad:
        return result(name, BAD, "個股燈號和今日風險的「暴漲暴跌的機會」不同；通常是有一步用了舊資料。", bad)
    return result(name, OK, f"個股燈號和今日風險相同（{len(both)} 檔）。")


def ledger(con, st: dict, cc: dict, pt: dict, n5: dict) -> dict:
    """預測對帳（prediction_log）記下的，就是頁面上的數字：個股燈號每檔的轉折、上漲、四種走勢，與今日重點、操作建議的方向機率，
    以及大盤卡片的 5 天漲超過 2%、跌超過 2%（Rust 記的）。"""
    name = "預測對帳記下的數字"
    exp = []
    if st.get("as_of") and cc.get("stocks"):
        exp += stt.chart_rows(st["as_of"], st.get("stocks", []), cc["stocks"])
    exp += pl.rows_for(pt.get("direction") or {})
    if n5.get("as_of") and n5.get("up") is not None and n5.get("down") is not None:
        exp += [(n5["as_of"], N5_KINDS[0], "TAIEX", 5, n5["up"]), (n5["as_of"], N5_KINDS[1], "TAIEX", 5, n5["down"])]
    if not exp:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    got = {}
    for d in sorted({r[0] for r in exp}):
        got.update({(d, k, i): p for k, i, p in con.execute("SELECT kind, id, p FROM prediction_log WHERE date = ?", (d,))})
    missing = [r for r in exp if (r[0], r[1], r[2]) not in got]
    diff = [(r, got[(r[0], r[1], r[2])]) for r in exp if (r[0], r[1], r[2]) in got and abs(got[(r[0], r[1], r[2])] - r[4]) > 1e-6]
    if missing or diff:
        ex = [f"少記：{r[0]} {r[1]} {r[2]}" for r in missing] + [f"{r[0]} {r[1]} {r[2]}：頁面 {pc(r[4])}、對帳 {pc(p)}" for r, p in diff]
        parts = ([f"少記了 {len(missing)} 筆（到期後不會被檢討）"] if missing else []) + (
            [f"{len(diff)} 筆和頁面上的不同（同一天重跑過時，對帳保留第一次記的數字）"] if diff else [])
        return result(name, BAD, "預測對帳" + "、".join(parts) + "。", ex)
    return result(name, OK, f"要對帳的 {len(exp)} 個機會都記下了，數字和頁面的資料相同。")


def calibration(con, st: dict) -> dict:
    """照上線結果自動校正（docs/preregistration/live_calibration.md）：產生頁面機率時用的是當天的結果；
    預測對帳記下的調整前（p_raw）、調整後（p）差距在規則允許的範圍內（沒有調兩次、沒有調錯種類）。"""
    name = "照上線結果自動校正"
    cal = load(CAL_FILE)
    if not cal:
        return result(name, NOTE, "還沒有自動校正的結果（等今晚的每日更新），頁面用模型原本的數字。")
    kinds, applied = cal.get("kinds") or {}, cal.get("applied") or []
    day, status, ex = st.get("as_of"), OK, []
    if day and cal.get("as_of") != day:
        status = NOTE
        ex.append(f"自動校正是 {cal.get('as_of')} 的結果，頁面是 {day} 的資料（自動校正的步驟可能沒跑成，頁面用的是之前的結果）")
    cap = (cal.get("cap_points") or 10) / 100
    # 同一組會互相影響：轉向的線（第 5、20、30 天內插）、四種走勢（重新加總成 100%）
    family = lambda k: "轉向" if "確認轉向" in k else "走勢" if "日走勢" in k else k  # noqa: E731
    moved = {family(k) for k in applied}
    cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")}
    rows = con.execute("SELECT kind, id, p, p_raw FROM prediction_log WHERE date = ? AND p_raw IS NOT NULL", (day,)).fetchall() \
        if day and "p_raw" in cols else []
    bad = [f"{k} {i}：調整前 {pc(r)}、頁面 {pc(p)}" for k, i, p, r in rows
           if abs(p - r) > (cap + SAME if family(k) in moved else 2 * SAME)]
    if bad:
        return result(name, BAD, f"預測對帳有 {len(bad)} 個數字調整得比規則允許的多（可能調了兩次，或調到不該調的種類）。", bad)
    capped = [k for k in applied if kinds.get(k, {}).get("capped")]
    if capped:
        status = NOTE
        ex += [f"{k}：偏差超過上限，只調到上限（50% 附近 {cal.get('cap_points')} 個百分點）；這麼大的偏差比較可能是資料或程式有問題，請看預測對帳"
               for k in capped]
    if applied:
        msg = f"已調整 {len(applied)} 種：" + "；".join(f"{k}（{kinds[k]['text']}）" for k in applied) + "。"
    else:
        acc = [v for v in kinds.values() if v.get("status") == "accumulating"]
        first = min((v["ready_by"] for v in acc if v.get("ready_by")), default=None)
        calm = sum(v.get("status") in ("no_bias", "not_better") for v in kinds.values())
        msg = (f"還沒有任何一種需要調整：{len(acc)} 種還在累積資料" + (f"（最快約 {first[:7]} 可以判斷）" if first else "")
               + (f"、{calm} 種沒有明顯偏差" if calm else "") + "，頁面用模型原本的數字。")
    if rows:
        msg += f"今天記下 {len(rows)} 個調整前的數字，都在規則允許的範圍內。"
    return result(name, status, msg, ex)


def warrant_lights(st: dict, w: dict) -> dict:
    name = "權證名單和燈號方向"
    dd = w.get("directional") or {}
    top = dd.get("top") or []
    if not top:
        return result(name, NOTE, "今天沒有方向型權證名單，沒有檢查。")
    if not dd.get("light_rule"):
        return result(name, NOTE, "權證名單這次沒有照燈號篩（當時讀不到個股燈號）。")
    if dd.get("light_kind") != "future":
        return result(name, NOTE, "權證名單還是 2026-12-08 以前的挑法（照趨勢），等今晚的每日更新，沒有檢查。")
    if dd.get("light_as_of") != st.get("as_of"):
        return result(name, BAD, f"權證用的燈號是 {dd.get('light_as_of')} 的，個股燈號頁是 {st.get('as_of')} 的。")
    lights = {x["stock_id"]: x for x in all_stocks(st)}
    bad = []
    for c in top:
        x = lights.get(c["stock_id"])
        if LIGHT_SIDE.get((x or {}).get("light")) != (1 if c["side"] == "看多" else -1):
            bad.append(f"{c['stock_id']} {c.get('stock_name', '')}：權證{c['side']}、燈號{lname((x or {}).get('light'))}")
    if bad:
        return result(name, BAD, "權證名單有和燈號色系不合的股票（看多要紅色系、看空要綠色系，灰的兩邊都不挑）。", bad)
    return result(name, OK, f"權證名單 {len(top)} 檔：看多的都是紅色系（深紅、紅、淺紅），看空的都是綠色系（淺綠、綠、深綠）。")


def warrant_direction(st: dict, w: dict) -> dict:
    """方向型權證的挑法（使用者 2026-12-09 要求「改照方向機率」；docs/preregistration/chart_up_down.md 2026-12-09 補充）：
    紅色系燈號的股票裡一個月後上漲的機會最高、綠色系燈號的股票裡下跌的機會最高，各前 10 檔；
    同分照校正前的原始比例，再照代號；沒有符合條件權證的股票跳過。只用有歷史驗證的機會。
    操作建議的做多、做空名單直接用這份（使用者 2026-12-04 要求兩邊個股一致），所以頁面上兩邊一定相同。
    這裡照個股燈號的資料另外排一次，應該完全相同。"""
    name = "方向型權證和做多、做空名單的挑法"
    dd = w.get("directional") or {}
    if dd.get("rule") != "方向機率":
        return result(name, NOTE, "權證資料還是舊的挑法（等今晚的每日更新），沒有檢查。")
    if dd.get("light_as_of") != st.get("as_of"):
        return result(name, BAD, f"權證用的燈號是 {dd.get('light_as_of')} 的，個股燈號是 {st.get('as_of')} 的。")
    ups = {}
    side_of = {}
    for x in all_stocks(st):
        p = x.get("prob") or {}
        if p.get("up") is not None and p.get("up_label") == "有歷史驗證":
            ups[x["stock_id"]] = (p["up"], p["up_raw"] if p.get("up_raw") is not None else p["up"])
        side_of[x["stock_id"]] = LIGHT_SIDE.get(x.get("light"))

    def chance(sid: str, up: bool, k: int = 0) -> float:
        return ups[sid][k] if up else 1 - ups[sid][k]

    each = dd.get("each") or {}
    bad = []
    for up, side, key in ((True, "看多", "calls"), (False, "看空", "puts")):
        v = 1 if up else -1
        ok = [sid for sid, e in each.items() if e.get(key) and sid in ups and side_of.get(sid) == v]
        want = sorted(ok, key=lambda sid: (-round(chance(sid, up), 4), -chance(sid, up, 1), sid))[:10]
        got = [c["stock_id"] for c in dd.get("top") or [] if c["side"] == side]
        if got != want:
            bad.append(f"{side}：權證名單 {'、'.join(got) or '沒有'}；照方向機率和燈號應該是 {'、'.join(want) or '沒有'}")
        for c in dd.get("top") or []:  # 名單上寫的機會就是個股燈號的機會
            if c["side"] == side and c["stock_id"] in ups and abs(c.get("chance", -1) - chance(c["stock_id"], up)) > SAME:
                bad.append(f"{c['stock_id']} {c.get('stock_name', '')}：權證寫 {pc(c.get('chance'))}、個股燈號換算 {pc(chance(c['stock_id'], up))}")
        # 參考（2026-12-15 起）：這一邊的名單是空的才列，灰燈的股票照同樣的排法（不限色系）前 10 檔
        ref = [c["stock_id"] for c in (dd.get("reference") or {}).get(side) or []]
        gray = [sid for sid, e in each.items() if e.get(key) and sid in ups and side_of.get(sid) == 0]
        want_ref = sorted(gray, key=lambda sid: (-round(chance(sid, up), 4), -chance(sid, up, 1), sid))[:10] if not want else []
        if ref != want_ref:
            bad.append(f"{side}的參考（灰燈）：權證寫 {'、'.join(ref) or '沒有'}；應該是 {'、'.join(want_ref) or '沒有'}")
    if bad:
        return result(name, BAD, "方向型權證的股票或機會和照方向機率、燈號重排的不同。", bad)
    n = len(dd.get("top") or [])
    nref = sum(len(v or []) for v in (dd.get("reference") or {}).values())
    more = f"一邊是空的，另外列的灰燈參考 {nref} 檔也照同樣的排法重排過，相同。" if nref else ""
    return result(name, OK, f"方向型權證 {n} 檔和照一個月的方向機率、燈號重排的完全相同（沒有符合條件權證的股票跳過，"
                            f"權證貴不貴不影響；操作建議的做多、做空直接用這份名單）。{more}")


def warrant_coverage(st: dict, w: dict) -> dict:
    """每檔比較圖上的股票都查得到權證（使用者 2026-12-03 發現奇鋐的權證沒出現）：都要在 by_stock 裡；
    選股範圍內、有符合條件權證的，都要有自己的認購、認售前 5 名（directional.each）。"""
    name = "每檔股票的權證"
    by = w.get("by_stock")
    if not by:
        return result(name, NOTE, "權證資料還沒有每檔股票的清單（要等完整的每日更新跑過一次），沒有檢查。")
    each = (w.get("directional") or {}).get("each") or {}
    bad = []
    for x in all_stocks(st):
        sid = x["stock_id"]
        b = by.get(sid)
        if b is None:
            bad.append(f"{sid} {x.get('name', '')}：權證資料裡沒有這檔")
        elif b.get("model") and (b.get("counts") or {}).get("ok") and sid not in each:
            bad.append(f"{sid} {x.get('name', '')}：有 {b['counts']['ok']} 檔符合條件，卻沒有前 5 名")
    if bad:
        return result(name, BAD, "有股票的權證沒有列出來。", bad)
    n = len(all_stocks(st))
    has = [s for s in (x["stock_id"] for x in all_stocks(st)) if by[s].get("total")]
    return result(name, OK, f"比較圖上的 {n} 檔都查得到權證：{len(has)} 檔有還在交易的權證（共 {sum(by[s]['total'] for s in has):,} 檔），"
                            f"{n - len(has)} 檔目前沒有。")


def ahead_lights(st: dict, tpj: dict, n5: dict) -> list[str]:
    """大盤燈號的過去和未來 30 天（docs/preregistration/market_light_30d.md）：每一格的燈號照那一格的機會換算（30 天前說的那一次也是）；
    第 20 天就是卡片上的一個月內漲、跌超過 8%，兩個數字要相同（那一格的燈號照校正前的數字，所以只比數字）；過去 30 天的最後一格就是
    今天的燈號，整排和 0050 的燈號歷程相同；30 天前說的那一次，實際要走到今天。"""
    bad = []
    look = n5.get("look") or {}
    for name, days in (("未來 30 天", n5.get("ahead") or []), ("30 天前說的", look.get("ahead") or [])):
        if not days:
            continue
        if [d.get("day") for d in days] != list(range(6, 31)):
            bad.append(f"大盤{name}的燈號不是第 6–30 天各一格")
            continue
        for d in days:
            if d["day"] == 20:
                continue
            e = (d["up"] - d["base_up"]) - (d["down"] - d["base_down"])
            if stt.LIGHTS[level(e)] != d["light"]:
                bad.append(f"大盤{name}第 {d['day']} 天：機會換算是{stt.LIGHTS[level(e)]}（e = {e:+.3f}），檔案是{d['light']}")
    if tpj.get("as_of") == n5.get("as_of"):
        for d in n5.get("ahead") or []:
            if d.get("day") != 20:
                continue
            for f, w in (("up", "轉多預警"), ("down", "轉空預警")):
                card = (tpj.get("today") or {}).get(w)
                if card is not None and abs(card - d[f]) > SAME:
                    bad.append(f"大盤第 20 天的{w}：未來 30 天寫 {pc(d[f])}，卡片的一個月是 {pc(card)}")
    past = n5.get("history") or []
    if past and past[-1].get("light") != n5.get("light"):
        bad.append("大盤過去 30 天的最後一格不是今天的燈號")
    lh = st.get("light_history") or {}
    row = (lh.get("watch") or {}).get("0050")
    if past and row and (lh.get("days") or []) == [d.get("date") for d in past]:
        codes = "".join(stt.LIGHT_CODE.get(d.get("light"), "-") for d in past)
        if row != codes:
            bad.append(f"大盤過去 30 天的燈號（{codes}）和 0050 的燈號歷程（{row}）不同")
    actual = look.get("actual") or []
    if actual and actual[-1].get("date") != n5.get("as_of"):
        bad.append(f"大盤 30 天前說的那一次，實際只走到 {actual[-1].get('date')}")
    return bad


def future_lights(st: dict, tpj: dict, n5: dict) -> dict:
    """燈號只說未來的機會（使用者 2026-12-08 要求；docs/preregistration/future_lights.md）：大盤燈號照 5 天的兩個機會和平常比，
    個股燈號照一個月後比現在高的機會和平常比（沒有歷史驗證的機會不給燈號）；跟著大盤的 ETF 照大盤（00632R 反過來）。"""
    name = "燈號和機會一致"
    bad = []
    keys = ("up", "down", "base_up", "base_down")
    if n5.get("light") and all(n5.get(k) is not None for k in keys):
        e = (n5["up"] - n5["base_up"]) - (n5["down"] - n5["base_down"])
        if stt.LIGHTS[level(e)] != n5["light"]:
            bad.append(f"大盤：5 天的機會換算是{stt.LIGHTS[level(e)]}（e = {e:+.3f}），檔案是{n5['light']}")
        if tpj.get("light") != n5["light"] and tpj.get("as_of") == n5.get("as_of"):
            bad.append(f"大盤燈號卡是{lname(tpj.get('light'))}，5 天的機會是{n5['light']}")
        bad += ahead_lights(st, tpj, n5)
    elif tpj.get("as_of"):
        bad.append("大盤沒有燈號（5 天的機會沒有算出來）")
    base = st.get("light_base")
    n = 0
    for x in all_stocks(st):
        p = x.get("prob") or {}
        if x.get("light_from") == "TAIEX":
            want = tpj.get("light") if x.get("light_k", 1) > 0 else stt.FLIP.get(tpj.get("light"))
        elif x.get("light_from"):
            continue  # 反向 ETF 照標的反過來（備案）：在「連動的 ETF」檢查
        else:
            # 照核心 AI 排名的和照線圖比對的，平常的比例不一樣：每檔寫自己的
            own = x["light_base"] if x.get("light_base") is not None else base
            want = stt.stock_light(p.get("up"), own) if p.get("up_label") == "有歷史驗證" else None
        n += 1
        if x.get("light") != want:
            bad.append(f"{x['stock_id']} {x.get('name', '')}：燈號{lname(x.get('light'))}，照機會應該是{lname(want)}")
    if bad:
        return result(name, BAD, "燈號和換算用的機會對不上。", bad)
    return result(name, OK, f"大盤燈號{lname(n5.get('light'))}和 5 天的機會一致{'，過去和未來 30 天的每一格也對得上' if n5.get('ahead') else ''}；"
                            f"個股和 ETF 共 {n} 檔的燈號都和一個月後上漲的機會（平常 {pc(base)}）"
                            "一致。燈號只說未來的機會，不說過去的走勢。")


def level(e: float) -> int:
    """e → 燈號的位置（和 Rust 的 next5::light_level、ml/stock_turning.py 的 stock_light 相同）。"""
    for cut, k in ((0.25, 0), (0.15, 1), (0.05, 2)):
        if e >= cut:
            return k
    for cut, k in ((-0.05, 3), (-0.15, 4), (-0.25, 5)):
        if e > cut:
            return k
    return 6


def light_history(con, st: dict) -> dict:
    """燈號歷程（使用者 2026-12-04 要求）：最後一天就是今天的燈號；有每天記錄（light_log，新規則的名稱）的日子和記錄相同；
    標「重算」的日子真的沒有新規則的每天記錄（重算的是用當天記錄的機會換算，不寫進 light_log）。"""
    name = "燈號歷程"
    lh = st.get("light_history") or {}
    days, recon = lh.get("days") or [], lh.get("recon") or []
    if not days:
        return result(name, NOTE, "還沒有燈號歷程（要等每日更新跑過一次），沒有檢查。")
    if days[-1] != st.get("as_of"):
        return result(name, BAD, f"燈號歷程到 {days[-1]}，個股燈號是 {st.get('as_of')} 的。")
    code, back = stt.LIGHT_CODE, {v: k for k, v in stt.LIGHT_CODE.items()}
    seqs = {**(lh.get("stocks") or {}), **(lh.get("watch") or {})}
    universe = {x["stock_id"] for x in st.get("stocks", [])}
    bad = []
    for x in all_stocks(st):
        s = seqs.get(x["stock_id"])
        if s is None and x["stock_id"] in universe:
            bad.append(f"{x['stock_id']} {x.get('name', '')}：沒有燈號歷程")
        elif s is not None and s[-1] != code.get(x.get("light"), "-"):
            bad.append(f"{x['stock_id']} {x.get('name', '')}：歷程最後一天是{lname(back.get(s[-1]))}，今天是{lname(x.get('light'))}")
    q = ",".join("?" * len(days))
    log = {(d, i): v for d, i, v in con.execute(f"SELECT date, id, light FROM light_log WHERE id != 'TAIEX' AND date IN ({q})", days)
           if v in code}  # 2026-12-07 以前的記錄是舊規則的名稱，不比
    same = 0
    # 換成照核心 AI 排名的那一天（2026-12-21 的資料）：頁面重算過，當天先記的是以前的算法
    redone = st.get("light_rule") == stt.AI_RULE and days[-1] < stt.AI_FROM
    for sid, s in (lh.get("stocks") or {}).items():
        for k, d in enumerate(days):
            if recon[k] or (d, sid) not in log or (redone and d == days[-1]):
                continue
            if s[k] != code.get(log[(d, sid)]):
                bad.append(f"{sid}：{d} 歷程是{back.get(s[k], '沒有')}，每天的記錄是{log[(d, sid)]}")
            else:
                same += 1
    recon_days = {d for d, r in zip(days, recon) if r}
    fake = sorted({d for d, _ in log if d in recon_days})
    if fake:
        bad.append(f"標「重算」的 {'、'.join(fake)} 其實有每天的記錄")
    if bad:
        return result(name, BAD, "燈號歷程和今天的燈號或每天的記錄不同。", bad)
    return result(name, OK, f"過去 {len(days)} 個交易日（{days[0]}～{days[-1]}）：最後一天和今天的燈號相同；"
                            f"有每天記錄的 {same:,} 個燈號和記錄相同；{len(recon_days)} 天是重算的（用當天記錄的機會換算，不寫進每天的記錄）。")


def turn_curve(st: dict) -> dict:
    """接下來 30 天每一天換邊的機會（docs/preregistration/turn_30.md）：第 5、20、30 天和頁面上一週、一個月、30 天的機會相同，
    越後面不會越小（線圖下方的色塊和其他地方說的是同一件事）。"""
    name = "接下來 30 天的換邊機會"
    have = [x for x in st.get("stocks", []) if (x.get("prob") or {}).get("turn_curve")]
    if not have:
        return result(name, NOTE, "今天沒有接下來 30 天的換邊機會（要等每日更新跑過一次），沒有檢查。")
    bad = []
    for x in have:
        p, tag = x["prob"], f"{x['stock_id']} {x.get('name', '')}"
        cv = p["turn_curve"]
        if len(cv) != 30 or any(b < a - 1e-9 for a, b in zip(cv, cv[1:])):
            bad.append(f"{tag}：有 {len(cv)} 天，或後面的機會比前面小")
            continue
        for k, key, nm in ((5, "turn5", "一週"), (20, "turn", "一個月"), (30, "turn30", "30 天")):
            if p.get(key) is not None and abs(cv[k - 1] - p[key]) > SAME:
                bad.append(f"{tag}：色塊第 {k} 天 {pc(cv[k - 1])}，{nm}的機會 {pc(p[key])}")
    if bad:
        return result(name, BAD, "接下來 30 天的色塊和一週、一個月、30 天的機會不同。", bad)
    return result(name, OK, f"{len(have)} 檔：色塊的第 5、20、30 天和一週、一個月、30 天的機會相同，越後面不會越小。")


def need(x: dict) -> float | None:
    """到確認轉向的價格還要漲（正）或跌（負）多少。"""
    p = x.get("position") or {}
    return p["confirm"] / p["latest"] - 1 if p.get("confirm") and p.get("latest") else None


def light_pair(x: dict, u: dict, sid: str, base: str, sign: int, pair: str, flag) -> bool:
    """沒跟著大盤燈號時（備案）兩檔的燈號、轉向的機會和確認價位。反向 ETF 照標的反過來時（ml/stock_turning.py 的 mirror_light），
    三樣都要剛好對上；各自算時只提醒。回傳這一對是不是照標的反過來。"""
    px, pu = x.get("prob") or {}, u.get("prob") or {}
    mirrored = sign < 0 and x.get("light_from") == base
    sx, su = x.get("state"), u.get("state")
    if sx and su and (sx > 0) != ((su > 0) if sign > 0 else (su < 0)):
        flag(BAD if mirrored else NOTE, f"{pair} 的趨勢{'不同方向' if sign > 0 else '同方向'}：{lname(x.get('light'))}、{lname(u.get('light'))}"
             + (f"（{sid} 的燈號應該是 {base} 反過來）" if mirrored else "（各自用自己的價格算多少才算轉向，可能一檔先轉）"))
    tx, tu = px.get("turn"), pu.get("turn")
    if mirrored:
        if tx is not None and tu is not None and abs(tx - tu) > SAME:
            flag(BAD, f"{pair} 轉向的機會應該相同（{sid} 照 {base} 反過來），頁面是 {pc(tx)}、{pc(tu)}")
        t5x, t5u = px.get("turn5"), pu.get("turn5")
        if (t5x is None) != (t5u is None) or (t5x is not None and abs(t5x - t5u) > SAME):
            flag(BAD, f"{pair} 一週內轉向的機會應該相同（{sid} 照 {base} 反過來），頁面是 {pc(t5x)}、{pc(t5u)}")
        nx, nu = need(x), need(u)
        if nx is not None and nu is not None and abs((1 + nx) * (1 + nu) - 1) > SAME:
            flag(BAD, f"{pair} 確認轉向的價位對不上：{sid} 要{'漲' if nx > 0 else '跌'} {abs(nx):.1%}、"
                      f"{base} 要{'漲' if nu > 0 else '跌'} {abs(nu):.1%}（反向應該剛好抵銷）")
    elif tx is not None and tu is not None and abs(tx - tu) > 0.15:
        nx, nu = need(x), need(u)
        how = (f"：{sid} 要{'漲' if nx > 0 else '跌'}約 {abs(nx):.0%}、{base} 要{'漲' if nu > 0 else '跌'}約 {abs(nu):.0%} 才確認轉向"
               if nx is not None and nu is not None else "")
        flag(NOTE, f"{pair} 轉向的機會 {pc(tx)}、{pc(tu)}（ETF 的轉向機會僅供參考）。每天{'同' if sign > 0 else '反'}方向走，"
                   f"但各自用自己的價格算多少才算轉向{how}，所以會一先一後")
    return mirrored


def linked(st: dict, cc: dict, pt: dict, tpj: dict) -> dict:
    name = "連動的 ETF（0050、00631L、00632R）"
    xs = {x["stock_id"]: x for x in all_stocks(st)}
    charts = cc.get("stocks") or {}
    worst, ex, checked, mirrored_any = OK, [], 0, False

    def flag(level: str, text: str) -> None:
        nonlocal worst
        worst = max(worst, level, key=RANK.get)
        ex.append(text)

    # 跟著大盤燈號走的 ETF（ml/stock_turning.py 的 follow_market，使用者 2026-12-03 選擇）：
    # 燈號、轉向的機會和確認價位都要剛好對上大盤燈號（00632R 反過來）
    lp, followed = tpj.get("light_position") or {}, []
    for sid, k in stt.MARKET_LINKED.items():
        x = xs.get(sid)
        if not x or x.get("light_from") != "TAIEX":
            continue
        checked += 1
        followed.append(sid)
        rev = "反過來的" if k < 0 else ""
        want = tpj.get("light") if k > 0 else stt.FLIP.get(tpj.get("light"))
        if x.get("light") != want or x.get("state") != (1 if k > 0 else -1) * (tpj.get("base_state") or 0):
            flag(BAD, f"{sid} 的燈號應該是大盤燈號{rev}{want or '（大盤燈號沒有資料）'}，頁面是 {lname(x.get('light'))}")
        t, tm = (x.get("prob") or {}).get("turn"), lp.get("turn")
        if t is not None and tm is not None and abs(t - tm) > SAME:
            flag(BAD, f"{sid} 轉向的機會應該和大盤燈號相同（{pc(tm)}），頁面是 {pc(t)}")
        t5, tm5 = (x.get("prob") or {}).get("turn5"), lp.get("turn5")
        if t5 is not None and tm5 is not None and abs(t5 - tm5) > SAME:
            flag(BAD, f"{sid} 一週內轉向的機會應該和大盤燈號相同（{pc(tm5)}），頁面是 {pc(t5)}")
        nx = need(x)
        if nx is not None and lp.get("confirm") and lp.get("latest"):
            nm = lp["confirm"] / lp["latest"] - 1
            want_n = (1 + nm) ** k - 1
            if abs((1 + nx) / (1 + want_n) - 1) > SAME:
                flag(BAD, f"{sid} 確認轉向的價位對不上大盤燈號：加權指數要{'漲' if nm > 0 else '跌'} {abs(nm):.1%}，"
                          f"{sid} 應該要{'漲' if want_n > 0 else '跌'} {abs(want_n):.1%}，頁面是{'漲' if nx > 0 else '跌'} {abs(nx):.1%}")

    for sid, (base, sign) in LINKED.items():
        x, u = xs.get(sid), xs.get(base)
        if not x or not u:
            continue
        checked += 1
        px, pu = x.get("prob") or {}, u.get("prob") or {}
        pair = f"{sid}／{base}"
        ux, uu = px.get("up"), pu.get("up")
        if ux is not None and uu is not None:
            if sign > 0 and opposite(ux, uu):
                flag(BAD, f"{pair} 每天同方向走，上漲的機會卻一個偏漲、一個偏跌：{pc(ux)}、{pc(uu)}")
            elif sign > 0 and abs(ux - uu) > 0.10:
                flag(NOTE, f"{pair} 每天同方向走，上漲的機會差 {abs(ux - uu) * 100:.0f} 個百分點：{pc(ux)}、{pc(uu)}")
            elif sign < 0:
                gap = (charts.get(sid, {}).get("mirror_of") or {}).get("gap") or 0.0
                expect = min(0.99, max(0.01, 1 - uu - gap))
                if abs(ux - expect) > 0.02 or (ux > 0.5 and uu > 0.5):
                    flag(BAD, f"{pair} 每天反方向走，{sid} 上漲的機會應該約 {pc(expect)}（{base} {pc(uu)} 反過來），頁面是 {pc(ux)}")
        u30x, u30u = px.get("up30"), pu.get("up30")  # 30 天上漲的機會（2026-12-03 起）
        if u30x is not None and u30u is not None:
            if sign > 0 and opposite(u30x, u30u):
                flag(BAD, f"{pair} 每天同方向走，30 天上漲的機會卻一個偏漲、一個偏跌：{pc(u30x)}、{pc(u30u)}")
            elif sign < 0 and u30x > 0.5 and u30u > 0.5:
                flag(BAD, f"{pair} 每天反方向走，30 天上漲的機會卻都偏漲：{pc(u30x)}、{pc(u30u)}")
        # 兩檔都跟著大盤燈號時，燈號、轉向的機會和確認價位上面已經各自對過大盤燈號
        fx, fu = sid in followed, base in followed
        if fx != fu:
            flag(NOTE, f"{pair} 只有 {sid if fx else base} 跟著大盤燈號，{base if fx else sid} 沒有（通常是那天沒有價格），兩檔的燈號可能對不上")
        elif not fx:
            mirrored_any = light_pair(x, u, sid, base, sign, pair, flag) or mirrored_any
        sx4, su4 = (charts.get(sid) or {}).get("scenarios") or [], (charts.get(base) or {}).get("scenarios") or []
        if len(sx4) == 4 and len(su4) == 4:
            ref = su4 if sign > 0 else su4[::-1]
            d = max(abs(a["p"] - b["p"]) for a, b in zip(sx4, ref))
            if sign < 0 and d > SAME:
                flag(BAD, f"{pair} 四種走勢應該是 {base} 反過來，最多差 {d * 100:.0f} 個百分點")
            elif sign > 0 and d > 0.10:
                flag(NOTE, f"{pair} 四種走勢的機會最多差 {d * 100:.0f} 個百分點（ETF 的四種走勢僅供參考）")
    m = ((pt.get("direction") or {}).get("market") or {}).get("20") or {}
    u0 = (xs.get("0050") or {}).get("prob") or {}
    if m.get("up") is not None and u0.get("up") is not None:
        checked += 1
        a, b = m["up"], u0["up"]
        if opposite(a, b) or abs(a - b) >= 0.15:
            flag(NOTE, f"大盤一個月後會漲 {pc(a)}（大盤方向模型）、0050 {pc(b)}（線圖比對）：0050 跟著大盤走，兩個數字的算法不同")
    if not checked:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    if worst == OK:
        how = ("（燈號、確認價位和轉向的機會都跟著大盤燈號，00632R 反過來）" if len(followed) == len(stt.MARKET_LINKED)
               else "（00632R 的燈號、確認價位和轉向的機會都照 0050 反過來算）" if mirrored_any else "")
        return result(name, OK, f"上漲的機會（20 天和 30 天）、燈號、四種走勢都合理：00631L 和 0050 同方向，00632R 和 0050 反過來{how}。")
    return result(name, worst, "連動的 ETF 有數字要注意，見下面。" if worst == NOTE else "連動的 ETF 有互相矛盾的數字。", ex)


def ranges(st: dict, cc: dict, pt: dict, w: dict) -> dict:
    name = "機率的範圍"
    bad, n = [], 0

    def chk(where: str, v) -> None:
        nonlocal n
        if v is None:
            return
        n += 1
        if not isinstance(v, (int, float)) or math.isnan(v) or not 0 <= v <= 1:
            bad.append(f"{where}：{v}")

    for x in all_stocks(st):
        for k in ("turn", "beat", "up", "extreme", "up_model", "turn_walk", "turn_shape", "turn5", "turn5_walk", "turn5_shape"):
            chk(f"個股燈號 {x['stock_id']} {k}", (x.get("prob") or {}).get(k))
    for sid, c in (cc.get("stocks") or {}).items():
        ps = [sc.get("p") for sc in c.get("scenarios") or []]
        for sc in c.get("scenarios") or []:
            chk(f"線圖比對 {sid} {sc.get('name')}", sc.get("p"))
        if ps and all(isinstance(p, (int, float)) for p in ps) and abs(sum(ps) - 1) > 0.01:
            bad.append(f"線圖比對 {sid}：四種走勢加起來 {sum(ps):.1%}")
        q = [(c.get("band") or {}).get(k) for k in ("q10", "q25", "q50", "q75", "q90")]
        if all(q) and any(not all(a <= b + 1e-9 for a, b in zip(col, col[1:])) for col in zip(*q) if None not in col):
            bad.append(f"線圖比對 {sid}：灰色範圍的上下順序錯了")
        # 虛線（2026-12-15 起照最像的 200 張之後 30 天的走勢畫）：每天上漲虛線不能比下跌虛線低
        dq = [(c.get("dash") or {}).get(k) for k in ("q25", "q75")]
        if all(dq) and any(a is not None and b is not None and a > b + 1e-9 for a, b in zip(*dq)):
            bad.append(f"線圖比對 {sid}：虛線的上下順序錯了")
    d = pt.get("direction") or {}
    for h, m in (d.get("market") or {}).items():
        chk(f"大盤 {h} 日上漲", m.get("up"))
    chk("大盤大漲", (d.get("big_up") or {}).get("p"))
    chk("大盤大跌", (d.get("big_down") or {}).get("p"))
    for side in ("long", "short", "model_long", "model_short", "model_all"):
        for it in (d.get("stocks") or {}).get(side, []):
            for k in ("p", "p_up", "p5", "p10"):
                chk(f"操作建議 {it['stock_id']} {k}", it.get(k))
    for c in (w.get("directional") or {}).get("top", []):
        chk(f"權證 {c['stock_id']} 方向", c.get("p_dir"))
        chk(f"權證 {c['stock_id']} 上漲", c.get("p_up"))
        chk(f"權證 {c['stock_id']} 可行機率", c.get("feasibility"))
        chk(f"權證 {c['stock_id']} 賺錢的機會", c.get("p_win"))
    if not n:
        return result(name, NOTE, "沒有資料，沒有檢查。")
    if bad:
        return result(name, BAD, "有不合理的機率（小於 0%、大於 100%、算不出來，或四種走勢加起來不是 100%）。", bad)
    return result(name, OK, f"{n} 個機率都在 0–100% 之間，每檔的四種走勢加起來都是 100%，灰色範圍上下順序正確。")


def ai_band(con: sqlite3.Connection, st: dict, cc: dict, risk_date: str | None) -> dict:
    """一般股票的灰色範圍 2026-12-15 起用 AI 核心的波動（docs/preregistration/stock_vol_ai_core.md）：今天有沒有算出來，
    畫出來的範圍是不是照資料庫裡 AI 核心的波動畫的（和 ml/stock_turning.py 的 risk_band 同樣的算法）。"""
    name = "灰色範圍（AI 核心）"
    ai = dict(con.execute("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'ai_vol_20' AND date = ? "
                          "ORDER BY model_version", (risk_date,)).fetchall())
    stocks = cc.get("stocks") or {}
    latest = {x["stock_id"]: (x.get("position") or {}).get("latest") for x in all_stocks(st)}
    used = sorted(sid for sid, c in stocks.items() if c.get("band_source") == "AI 核心")
    fallback = sorted(sid for sid, c in stocks.items() if c.get("band_source") == "風險模型")
    bad = []
    for sid in used:
        v, last, band = ai.get(sid), latest.get(sid), stocks[sid].get("band") or {}
        if not v or not last:
            bad.append(f"{sid}：畫了 AI 核心的範圍，但資料庫沒有它今天的波動")
            continue
        want = stt.risk_band(last, v)
        if any(abs(a / b - 1) > 1e-9 for k in want for a, b in zip(band.get(k) or [], want[k]) if b):
            bad.append(f"{sid}：灰色範圍不是照 AI 核心的波動 {v:.1%} 畫的")
    bad += [f"{sid}：資料庫有 AI 核心今天的波動，灰色範圍卻用了風險模型" for sid in fallback if ai.get(sid)]
    if bad:
        return result(name, BAD, "畫出來的灰色範圍和資料庫裡 AI 核心的波動對不上。", bad)
    if fallback:
        return result(name, NOTE, f"AI 核心今天沒有算出這幾檔（{risk_date} 有 {len(ai)} 檔），{len(fallback)} 檔的灰色範圍改用風險模型。", fallback)
    if not used:
        return result(name, NOTE, "沒有用 AI 核心的灰色範圍，沒有檢查。")
    return result(name, OK, f"{len(used)} 檔一般股票的灰色範圍都照 AI 核心的波動畫（{risk_date}），和資料庫一致。")


def main() -> None:
    st, cc, pt, w, tpj, n5 = load(stt.OUT), load(stt.CHART_OUT), load(PT_FILE), load(W_FILE), load(TP_FILE), load(N5_FILE)
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    try:
        # 風險模型的日期（AI 核心的 ai_vol_20 另外算，不算在內）
        risk_date = {sc: con.execute("SELECT MAX(date) FROM risk_predictions WHERE scope = ? AND metric != 'ai_vol_20'", (sc,)).fetchone()[0]
                     for sc in ("market", "stock")}
        # 同一天有幾個模型版本時用最後一個（和 ml/stock_turning.py 相同）
        mk = dict(con.execute("SELECT metric, value FROM risk_predictions WHERE scope = 'market' AND date = ? ORDER BY model_version",
                              (risk_date["market"],)).fetchall())
        ext = dict(con.execute("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'p_extreme_20' AND date = ? "
                               "ORDER BY model_version", (risk_date["stock"],)).fetchall())
        checks = [dates(st, cc, pt, w, risk_date, tpj, n5), market(pt, mk), stock_up(st, pt), stock_beat(st, pt, w), stock_extreme(st, ext),
                  ledger(con, st, cc, pt, n5), calibration(con, st), warrant_lights(st, w), warrant_direction(st, w), warrant_coverage(st, w), future_lights(st, tpj, n5), light_history(con, st), turn_curve(st),
                  linked(st, cc, pt, tpj), ranges(st, cc, pt, w), ai_band(con, st, cc, risk_date["stock"])]
    finally:
        con.close()
    counts = {k: sum(c["status"] == k for c in checks) for k in RANK}
    as_of = max(filter(None, [st.get("as_of"), cc.get("as_of"), (pt.get("direction") or {}).get("date")]), default=None)
    OUT.write_text(json.dumps({"as_of": as_of, "run_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "counts": counts,
                               "checks": checks}, ensure_ascii=False, indent=1))
    print(f"一致性檢查（{as_of} 的資料）：" + "、".join(f"{k} {v} 項" for k, v in counts.items()))
    for c in checks:
        print(f"[{c['status']}] {c['name']}：{c['detail']}")
        for e in c["examples"]:
            print(f"    - {e}")
        if c["more"]:
            print(f"    …還有 {c['more']} 個")


if __name__ == "__main__":
    main()

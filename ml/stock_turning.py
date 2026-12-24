"""個股拐點名單（事先設定 docs/preregistration/stock_turning_list.md）。

價量型態模型判斷每檔股票「目前在 20% 波段的低檔區／高檔區」的機率：
- 檢驗：2016–2020 訓練，2021 起每月第一個交易日產生低檔區、高檔區各 10 檔的名單，持有 20 個交易日，和加權指數含息報酬比較。
- 上線：用全部已確認的資料重新訓練，產生今天的名單，寫入 data/stock_turning.json；通過條件的名單納入預測對帳。

用法：ml/.venv/bin/python ml/stock_turning.py

2026-12-14 起每晚用 Rust 版（`fincial stock-turning`，crates/app/src/stockturn；和這個檔逐欄比對過，docs/RUST_MIGRATION.md）。
這個檔留著當備案（Rust 失敗時每晚改跑它），也給其他程式 import（frames、fit、predict、taiex_open_tr、SPLIT 等）。
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import live_calibration as lc  # noqa: E402
import prediction_ledger as pl  # noqa: E402
import stock_model as s1  # noqa: E402
import stock_turning_check as stc  # noqa: E402
import turning_points as tp  # noqa: E402

OUT = Path("data/stock_turning.json")
TRAIN_FROM, SPLIT = pd.Timestamp("2016-01-01"), pd.Timestamp("2021-01-01")
H, TOP, COST = 20, 10, 0.003
KIND_REBOUND = "個股 5 日跑贏加權指數（短期反彈名單）"
FREE = Path("data/free_turning.json")
TURN_CHECK = Path("data/turn_probability_check.json")
# 一週內確認轉向的機會（docs/preregistration/turn_week.md）：檢驗通過、採用 B（5 天的隨機漫步和形狀比對的平均）時才算
WEEK_CHECK = Path("data/turn_week_check.json")
TURN30_CHECK = Path("data/turn_30_check.json")  # 10 與 30 個交易日內確認轉向（docs/preregistration/turn_30.md）
STOCK_DIR_TODAY = Path("data/stock_direction_today.json")
CHART_OUT = Path("data/chart_compare.json")  # 比較圖：現在的線圖和過去最像的線圖（docs/preregistration/chart_compare.md）
CHART_CHECK = Path("data/chart_compare_check.json")
# 灰色範圍改用風險模型的檢驗結果（ml/chart_band_check.py；docs/preregistration/chart_compare.md 2026-12-03 補充）
BAND_CHECK = Path("data/chart_band_check.json")
UD_CHECK = Path("data/chart_up_down_check.json")
# 30 個交易日後上漲的機會（比較圖說明裡顯示、記進預測對帳；docs/preregistration/chart_up_down.md 2026-12-03 補充）
UD30_CHECK = Path("data/chart_up_down_check_30.json")
# 比較圖清單「15、30 天上漲／下跌幅度」排序（綠／紅虛線）的歷史檢驗（docs/preregistration/chart_sort_compare.md）：
# 使用者 2026-12-03 決定維持虛線排序，排序說明加上檢驗結果
SORT_CHECK = Path("data/chart_sort_compare.json")
# 反向 ETF → 標的：上漲機會、四種走勢與比較圖的未來走勢用標的的結果反過來算（見 mirror）；
# 大盤燈號沒有算出轉向價位時，燈號、現在的位置與轉折機會也照標的反過來（見 mirror_light，備案）
INVERSE = {"00632R": "0050"}
# 跟著大盤燈號走的自選清單 ETF → 每天大約是加權指數的幾倍（使用者 2026-12-03 選擇，見 follow_market）
TURNING = Path("data/turning_points.json")  # 大盤燈號（ml/turning_points.py；每晚在這個程式之前跑）
MARKET_LINKED = {"0050": 1, "00631L": 2, "00632R": -1}
# 燈號只說未來的機會（使用者 2026-12-08 要求；docs/preregistration/future_lights.md）：七種，由紅到綠。
# 個股：一個月（20 個交易日）後比現在高的機會（線圖比對，有歷史驗證）和平常比；跟著大盤的 ETF 用大盤燈號，00632R 反過來
LIGHTS = ("深紅", "紅", "淺紅", "灰", "淺綠", "綠", "深綠")
FLIP = dict(zip(LIGHTS, reversed(LIGHTS)))  # 反向 ETF：深紅↔深綠、紅↔綠、淺紅↔淺綠、灰不變
NEXT5 = Path("data/market_next5.json")  # 大盤燈號過去 30 個交易日（Rust 的 market-next5，每一天用那天以前的資料重算）
# 預測對帳：頁面上每檔股票的三種機會（docs/preregistration/live_review.md 2026-12-03 補充），由這個程式自己對帳（resolve_chart）
KIND_TURN = "個股 20 日內確認轉向（全部股票）"
KIND_UP = "個股 20 日後上漲（線圖比對，全部股票）"
KIND_UP30, H30 = "個股 30 日後上漲（線圖比對，全部股票）", 30
# 頁面上的上漲機會 2026-12-22 起照核心 AI 的排名（ai_rank；和 Rust 的 crates/app/src/stockturn/airank.rs 相同），從這一天的資料開始記
AI_RANK, AI_FROM, AI_BY, AI_RULE = Path("data/stock_rank.json"), "2026-12-22", "核心 AI", "ai_rank20"
AI_MAX_AGE, AI_MIN_STOCKS = 5, 50
# 一週內確認轉向：12-02 的機會是 12-03 收盤後才算出來的，不記；從 12-03 的資料開始記（docs/preregistration/turn_week.md）
KIND_TURN5, H5, TURN5_FROM = "個股 5 日內確認轉向（全部股票）", 5, "2026-12-03"
# 接下來 30 個交易日每一天以前確認轉向的機會（docs/preregistration/turn_30.md，第 5、10、20、30 天有歷史驗證）：
# 30 天的機會記進預測對帳，整條（第 1–30 天）記進 turn_curve_log；都從 12-04 的資料開始記。
# 過去 30 天的「預測與實際對照」用 30 個交易日前那天的整條：有記錄用記錄，沒有的用同樣方法重算（存在 CURVE_BACKFILL）
KIND_TURN30, TURN30_FROM = "個股 30 日內確認轉向（全部股票）", "2026-12-04"
CURVE_DAYS = 30
CURVE_BACKFILL = Path("data/turn_curve_backfill.json")
CURVE_RULE = "turn_30.md 的 B：第 k 天 =（k 天的隨機漫步，最像的 200 個例子 k 天內確認轉向的比例）的平均；圖庫只用那天以前 60 天的例子"
SCEN_NAMES = ("一路漲", "先漲後跌", "先跌後漲", "一路跌")  # 同 ml/shape_analog.SCEN
# 燈號歷程（使用者 2026-12-04 要求）：過去 30 個交易日每檔的燈號，代號 1 深紅 … 7 深綠、- 沒有。
# 新規則的每天記錄（light_log）從 2026-12-08 開始；之前的記錄是舊規則的名稱（綠燈、黃燈、紅燈、藍燈），不用
LIGHT_DAYS = 30
LIGHT_CODE = {name: str(i + 1) for i, name in enumerate(LIGHTS)}
SCEN_H, HALF = 30, 15


def kind_scen(name: str) -> str:
    return f"個股 30 日走勢：{name}（線圖比對，全部股票）"


def ai_rank(stocks: list[dict], last) -> dict | None:
    """核心 AI 排過的股票，上漲的機會換成照名次換算的（docs/preregistration/stock_light_rank.md；使用者 2026-12-22 問
    「為什麼不看好不是綠燈」：名單和燈號要用同一把尺）。每檔的機會由 Rust 的 stock-rank 算好寫在 AI_RANK；線圖比對的搬到
    up_chart、up30_chart。排名不能用（沒有檔、超過 5 個交易日、以前的格式）時不動，回傳 None。"""
    r = json.loads(AI_RANK.read_text()) if AI_RANK.exists() else {}
    if r.get("usual") is None or r.get("usual30") is None or len(r.get("stocks") or []) < AI_MIN_STOCKS:
        return None
    a, b = sorted((r["as_of"], str(last.date())))
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    age = con.execute("SELECT COUNT(*) FROM daily_bars WHERE stock_id = 'TAIEX' AND date > ? AND date <= ?", (a, b)).fetchone()[0]
    con.close()
    if age > AI_MAX_AGE:
        return None
    cal = lc.load()
    of = {s["stock_id"]: s for s in r["stocks"]}
    for x in stocks:
        s = of.get(x["stock_id"])
        if s is None or s.get("up") is None or s.get("up30") is None:
            continue
        p = x["prob"]
        for k in ("up", "up30"):
            p.update({f"{k}_chart": p.get(k), f"{k}_chart_raw": p.get(f"{k}_raw"), f"{k}_chart_label": p.get(f"{k}_label")})
        p.update({"up": cal.adjust(lc.AI_UP20, s["up"]), "up_raw": None, "up_label": "有歷史驗證", "up_by": AI_BY, "up_rank": s["rank"],
                  "up_n": len(r["stocks"]), "up_base": r["usual"],
                  "up30": cal.adjust(lc.AI_UP30, s["up30"]), "up30_raw": None, "up30_label": "有歷史驗證", "up30_base": r["usual30"]})
        if cal.active:
            p["live_raw"] = {**(p.get("live_raw") or {}), "up_ai": s["up"], "up30_ai": s["up30"]}
        why = s.get("reasons") or []
        x["rank_why"] = {"up": [w["what"] for w in why if w["effect"] > 0], "down": [w["what"] for w in why if not w["effect"] > 0]}
    return r


def live_calibrate(cal, x: dict, chart: dict | None) -> None:
    """照上線結果自動校正（docs/preregistration/live_calibration.md）：範圍和預測對帳記的相同（chart_rows：有形狀比對、
    不是「僅供參考」的股票）。調整前的數字存在 prob["live_raw"]，四種走勢存在每一種的 p_raw；有調整的日子才有。
    有「接下來 30 天每一天」那條線的股票，一週、一個月、30 天的機會取調整後那條線的那一天（色塊和數字一致）。"""
    p = x["prob"]
    if not cal.active or p.get("turn_shape") is None or p.get("turn_label") == "僅供參考":
        return
    p["live_raw"] = {k: p.get(k) for k in ("turn", "turn5", "turn10", "turn30", "up", "up30")}
    new = cal.curve(p["turn_curve"], {5: lc.TURN5, 20: lc.TURN20, 30: lc.TURN30}) if p.get("turn_curve") else None
    if new:
        p["turn_curve"] = [round(v, 4) for v in new]
        p.update({"turn": new[19], "turn10": new[9], "turn30": new[29]})
        if p.get("turn5") is not None:
            p["turn5"] = new[4]
    else:
        p["turn"] = cal.adjust(lc.TURN20, p["turn"])
        p["turn5"] = cal.adjust(lc.TURN5, p.get("turn5"))
    p["up"] = cal.adjust(lc.UP20, p.get("up"))
    p["up30"] = cal.adjust(lc.UP30, p.get("up30"))
    sc = (chart or {}).get("scenarios") or []
    if sc:
        new = cal.renorm([s["p"] for s in sc], [kind_scen(s["name"]) for s in sc])
        for s, v in zip(sc, new or []):
            s["p_raw"], s["p"] = s["p"], v


def pair_gap(sid: str, base: str, h: int = H) -> float:
    """2016 年起，標的和反向 ETF 在 h 個交易日後「一起跌」的比例減「一起漲」的比例（還原股價）。
    反向 ETF 上漲的機會 = 1 − 標的上漲的機會 − 這個差（每天重新平衡的損耗、費用、和標的的小差異）。"""
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    try:
        fr = {s: stc.stock_frame(con, s) for s in (sid, base)}
    finally:
        con.close()
    if any(f is None for f in fr.values()):
        return 0.0
    w = pd.concat({s: f["close"] for s, f in fr.items()}, axis=1).dropna()
    r = (w.shift(-h) / w - 1).dropna()
    r = r[r.index >= TRAIN_FROM]
    if len(r) < 250:
        return 0.0
    a, b = r[base] > 0, r[sid] > 0
    return float((~a & ~b).mean() - (a & b).mean())


def mirror(x: dict, u: dict, charts: dict, gap: float, gap30: float = 0.0) -> None:
    """反向 ETF x 的上漲機會、四種走勢與比較圖的未來走勢，改用標的 u 的結果反過來算。
    價格：反向 ETF 的走勢 ≈ 標的走勢的倒數（每天 −1 倍；忽略每天重新平衡的小損耗）。過去最像的 8 張線圖仍是 x 自己的。"""
    import shape_analog as sa
    sid, base = x["stock_id"], u["stock_id"]
    x["prob"].update({"up": float(np.clip(1 - u["prob"]["up"] - gap, 0.01, 0.99)), "up_raw": None, "up_label": "僅供參考",
                      "up_from": base})
    u30 = u["prob"].get("up30")
    x["prob"].update({"up30": None if u30 is None else float(np.clip(1 - u30 - gap30, 0.01, 0.99)), "up30_raw": None,
                      "up30_label": "僅供參考"})
    cu, cx = charts[base], charts[sid]
    r0, u0 = cx["close"][-1], cu["close"][-1]

    def flip(v: list[float]) -> list[float]:
        return [sa._sig5(r0 * u0 / t) for t in v]

    cx["band"] = {f"q{100 - int(k[1:])}": flip(v) for k, v in cu["band"].items()}
    cx["band_source"] = cu.get("band_source", "模擬走法")
    cx["dash"] = {f"q{100 - int(k[1:])}": flip(v) for k, v in cu.get("dash", {}).items()}  # 虛線也反過來
    # 標的一路跌 = 反向 ETF 一路漲；標的先跌後漲 = 反向 ETF 先漲後跌（四種走勢的順序剛好倒過來）
    cx["scenarios"] = [{**s, "name": sa.SCEN[j], "path": flip(s["path"]) if s["path"] else None}
                       for j, s in enumerate(reversed(cu["scenarios"]))]
    cx["mirror_of"] = {"stock_id": base, "name": u.get("name", ""), "gap": gap}
    cx["own_in_examples"] = None  # 頁面上的機率改用標的的 200 個例子，這檔自己的例子數不適用（兩條虛線仍是這檔自己的）


def mirror_light(con, sid: str, x: dict, base: str, u: dict) -> None:
    """反向 ETF 的趨勢（燈號）、現在的位置與確認價位，改用標的的反過來（使用者 2026-12-03 選擇）。
    備案：同一天起自選清單的 ETF 改跟著大盤燈號（follow_market），大盤燈號算不出轉向價位時才用這個。
    兩檔每天反方向走，但各自用自己的價格算門檻時會一先一後確認轉向（00632R 要跌約 13%、0050 只要漲約 8%），
    有一段時間兩檔的燈號會互相矛盾。改成：這檔的趨勢 = 標的的相反；轉折點的日期照標的，價格是這檔那天的價格；
    確認價位 = 標的漲（跌）到它的確認價位時，這檔對應的價格（每天 −1 倍，忽略每天重新平衡的小損耗）。
    比較圖的形狀（過去最像的 8 張線圖、兩條虛線）用反過來的趨勢與確認價位重算；轉折機會在 future_probs 改用標的的。"""
    import shape_analog as sa
    pu, b = u.get("position"), stc.stock_frame(con, sid)
    if not pu or b is None:
        return
    c = b["close"]
    raw = con.execute("SELECT close FROM daily_bars WHERE stock_id = ? AND date = ?", (sid, str(c.index[-1].date()))).fetchone()
    if not raw or not raw[0]:
        return
    latest = float(raw[0])
    scale = latest / float(c.iloc[-1])  # 還原股價換算成現在的價格（和 frames 相同）

    def at(day: str) -> float:
        """這檔在那天（或之前最後一個交易日）的價格。"""
        return float(c.loc[:pd.Timestamp(day)].iloc[-1] * scale)

    pos = {"from_high": not pu["from_high"], "pivot_date": pu["pivot_date"], "pivot_price": at(pu["pivot_date"]),
           "confirmed_date": pu["confirmed_date"], "confirmed_price": at(pu["confirmed_date"]),
           "ext_date": pu["ext_date"], "ext_price": at(pu["ext_date"]), "latest": latest,
           "confirm": latest * pu["latest"] / pu["confirm"]}
    if pu.get("ret_date"):  # 標的的反彈高點（拉回低點）那天，這檔的價格
        pos.update({"ret_date": pu["ret_date"], "ret_price": at(pu["ret_date"]), "ret_days": pu["ret_days"]})
    state = -u["state"]
    d = tp.indicators(b)
    th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)
    shape = sa.shape_of(c.to_numpy(float), float(d["sig"].iloc[-1]), float(state), pos["confirm"] / scale)
    x.update({"state": state, "position": pos, "light_from": base, "shape": shape,
              "own": sa.own_segments(c.to_numpy(float), d["sig"].to_numpy(float), th.to_numpy(float), c.index, shape)})
    if u.get("since"):
        s = u["since"]
        x["since"] = {"type": "高點" if s["type"] == "低點" else "低點", "date": s["date"], "confirmed": s["confirmed"],
                      "change": float(c.iloc[-1] / c.loc[:pd.Timestamp(s["date"])].iloc[-1] - 1)}


def follow_market(con, sid: str, x: dict, k: int, mk: dict) -> bool:
    """自選清單的 ETF 跟著大盤燈號走（使用者 2026-12-03 選擇）。以前各自用自己的價格和門檻（至少 10%，依漲跌幅度放大）算，
    會和大盤燈號互相矛盾（12-02：大盤黃燈上漲趨勢，0050、00631L 卻是紅燈）。改成：
    - 趨勢 = 大盤的趨勢；燈號照大盤燈號（2026-12-08 起是之後 5 天的機會），k < 0（00632R）反過來：深紅↔深綠、紅↔綠、淺紅↔淺綠。
    - 轉折點的日期照大盤，價格是這檔那天的價格；確認價位 = 加權指數漲（跌）到燈號轉向的價位時，這檔對應的價格
      （這檔每天約是加權指數的 k 倍：0050 追蹤台灣 50 指數，和加權指數很接近；忽略追蹤差異和每天重新平衡的小損耗）。
    - 轉折機會在 future_probs 改用大盤的。
    - 線圖比對（上漲／下跌機會、四種走勢、過去最像的 8 張線圖、兩條虛線）維持用這檔自己的趨勢與確認價位找例子：
      圖庫裡每個過去的例子都是用各自的門檻算的，換成大盤的趨勢去找會不一致（試跑時 0050 上漲的機會從 65% 變 52%）。
    算不出來（大盤燈號沒有轉向價位、這檔沒有價格）時回傳 False，維持原本的算法。"""
    lp, b = mk.get("light_position"), stc.stock_frame(con, sid)
    if not lp or b is None:
        return False
    c = b["close"]
    raw = con.execute("SELECT close FROM daily_bars WHERE stock_id = ? AND date = ?", (sid, str(c.index[-1].date()))).fetchone()
    if not raw or not raw[0]:
        return False
    latest = float(raw[0])
    scale = latest / float(c.iloc[-1])  # 還原股價換算成現在的價格（和 frames 相同）

    def at(day: str) -> float:
        """這檔在那天（或之前最後一個交易日）的價格。"""
        return float(c.loc[:pd.Timestamp(day)].iloc[-1] * scale)

    from_high = lp["from_high"] if k > 0 else not lp["from_high"]
    pos = {"from_high": from_high, "pivot_date": lp["pivot_date"], "pivot_price": at(lp["pivot_date"]),
           "confirmed_date": lp["confirmed_date"], "confirmed_price": at(lp["confirmed_date"]),
           "ext_date": lp["ext_date"], "ext_price": at(lp["ext_date"]), "latest": latest,
           # 以大盤資料那天這檔的價格為準（兩邊資料日期相同時就是現在的價格）
           "confirm": at(mk["as_of"]) * (lp["confirm"] / lp["latest"]) ** k}
    if lp.get("ret_date"):  # 加權指數的反彈高點（拉回低點）那天，這檔的價格
        pos.update({"ret_date": lp["ret_date"], "ret_price": at(lp["ret_date"]), "ret_days": lp["ret_days"]})
    ml = mk.get("light") if mk.get("light") in FLIP else None  # 大盤燈號算不出來時沒有燈號
    x.update({"state": int(np.sign(k)) * int(mk["base_state"]), "light": (ml if k > 0 else FLIP[ml]) if ml else None,
              "position": pos, "light_from": "TAIEX", "light_k": k, "turn_market": lp.get("turn"),
              "turn5_market": lp.get("turn5"),
              # 要漲跌多少才算轉向（這檔的價格）：加權指數從低點漲 10% 或從高點跌 10%，換算成這檔的漲跌
              "threshold": float(abs((1 + lp["threshold"] * (1 if lp["from_high"] else -1)) ** k - 1)),
              "since": {"type": "高點" if from_high else "低點", "date": lp["pivot_date"], "confirmed": lp["confirmed_date"],
                        "change": float(c.iloc[-1] / c.loc[:pd.Timestamp(lp["pivot_date"])].iloc[-1] - 1)}})
    return True


def risk_band(latest: float, vol: float) -> dict:
    """風險模型的灰色範圍：以現在價格為中心上下對稱（不猜方向），第 t 個交易日（0–30）的百分位 =
    現在價格 × exp(z × 年化波動 × √(t/252))；vol 是風險模型預測的 20 日波動（年化）。和 ml/chart_band_check.py 檢驗的相同。"""
    from scipy.stats import norm
    import shape_analog as sa
    s = vol * np.sqrt(np.arange(SCEN_H + 1) / 252)
    return {f"q{q}": [sa._sig5(latest * np.exp(norm.ppf(q / 100) * v)) for v in s] for q in (10, 25, 50, 75, 90)}


def future_probs(items: list[dict], names: dict | None = None) -> dict:
    """未來一個月的機率（docs/preregistration/turn_probability.md），每檔加上 prob：
    turn = 20 個交易日內確認轉向（隨機漫步碰到確認價位；用風險模型的漲跌幅度預測）、
    turn5 = 5 個交易日內確認轉向（docs/preregistration/turn_week.md）、beat = 跑贏加權指數（個股方向模型）、
    extreme = 暴漲暴跌機會（風險模型）。自選清單的 ETF 沒有風險模型預測，用最近三個月的漲跌幅度估計（僅供參考）。
    回傳每檔的比較圖資料（現在的線圖和過去最像的線圖；docs/preregistration/chart_compare.md）。"""
    from scipy.stats import norm
    check = json.loads(TURN_CHECK.read_text()).get("stock", {}).get("turn", {}) if TURN_CHECK.exists() else {}
    label, curve = check.get("判定", "僅供參考"), check.get("curve")
    rc = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    last, = rc.execute("SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20'").fetchone()
    vol, ext = {}, {}
    for sid, m, v in rc.execute("SELECT id, metric, value FROM risk_predictions WHERE scope = 'stock' AND date = ? "
                                "AND metric IN ('pred_vol_20', 'p_extreme_20') ORDER BY model_version", (last,)):
        (vol if m == "pred_vol_20" else ext)[sid] = v
    # AI 核心的波動（fincial ai-vol 寫的 ai_vol_20；docs/preregistration/stock_vol_ai_core.md，2026-12-15 起灰色範圍用它）：只用和風險模型同一天的
    ai_vol = {sid: v for sid, v in rc.execute("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'ai_vol_20' "
                                              "AND date = ? ORDER BY model_version", (last,)) if v is not None and np.isfinite(v) and v > 0}
    rc.close()
    dirs = json.loads(STOCK_DIR_TODAY.read_text()).get("stocks", {}) if STOCK_DIR_TODAY.exists() else {}
    for x in items:
        sid, p = x["stock_id"], x.get("position")
        v, own = vol.get(sid), False
        if v is None and x.get("move20"):
            v, own = x["move20"] * np.sqrt(252 / 20), True
        turn = walk5 = None
        if p and v:
            g = abs(np.log(p["confirm"] / p["latest"]))
            turn = float(np.clip(2 * (1 - norm.cdf(g / (v * np.sqrt(20 / 252)))), 0, 1))
            walk5 = float(np.clip(2 * (1 - norm.cdf(g / (v * np.sqrt(H5 / 252)))), 0, 1))
            if curve and not own:
                turn = float(np.interp(turn, curve["x"], curve["y"]))
        x["prob"] = {"turn": turn, "turn_label": "僅供參考" if own else label, "turn5_walk": walk5, "beat": dirs.get(sid, {}).get("p_rel"),
                     "up": dirs.get(sid, {}).get("p_up"),
                     "extreme": ext.get(sid), "vol_source": "最近三個月的漲跌" if own else "風險模型"}
    # 形狀比對（docs/preregistration/shape_analog.md 通過的版本 B）：和上面的機率平均
    import shape_analog as sa
    # 照過去走勢比對的上漲／下跌（docs/preregistration/chart_up_down.md）：原始比例用分組平均的曲線校正
    ud = json.loads(UD_CHECK.read_text()) if UD_CHECK.exists() else {}
    curve = ud.get("curve")
    ud30 = json.loads(UD30_CHECK.read_text()) if UD30_CHECK.exists() else {}
    curve30 = ud30.get("curve")
    shaped = [x for x in items if x.get("shape") and x["prob"]["turn"] is not None]
    charts = {}
    cc = json.loads(CHART_CHECK.read_text()) if CHART_CHECK.exists() else {}
    scen_curves = cc.get("四種走勢", {}).get("curves")  # 四種走勢的校正曲線（ml/chart_compare_check.py）
    week = json.loads(WEEK_CHECK.read_text()) if WEEK_CHECK.exists() else {}
    wb = week.get("候選", {}).get("B", {}) if week.get("採用") == "B" else {}
    # 接下來 30 天每一天的機會：5 天（一週）、10 天、30 天都採用 B 才算（20 天就是上面一個月的機會）
    t30c = json.loads(TURN30_CHECK.read_text()).get("天數", {}) if TURN30_CHECK.exists() else {}
    curve_label = (t30c.get("30", {}).get("候選", {}).get("B", {}).get("判定")
                   if wb and all(t30c.get(h, {}).get("採用") == "B" for h in ("10", "30")) else None)
    ks = np.arange(1, CURVE_DAYS + 1)
    cal = lc.load()  # 上線後自動校正（docs/preregistration/live_calibration.md）
    if shaped:
        ps, ups, nearest = sa.predict([x["shape"] for x in shaped])
        y5 = sa.library()[3]["y5"]  # 每個例子 5 個交易日內有沒有確認轉向
        fwd30 = sa.library()[3]["fwd"][:, H30 - 1]  # 每個例子第 30 個交易日的走勢（最近的例子還沒發生，是 NaN）
        for x, q, u, near in zip(shaped, ps, ups, nearest):
            pos = x["position"]
            if x.get("chart_close") and x.get("move20"):
                charts[x["stock_id"]] = {"name": x.get("name", ""), "confirm": pos["confirm"], "from_high": pos["from_high"],
                                         **sa.chart(pos["latest"], x["move20"], x["chart_close"], x["chart_start"], near, names or {},
                                                    scen_curves, sid=x["stock_id"], own=x.get("own"), shape=x["shape"])}
                # 2026-12-08 起虛線不再照「股價照虛線走的話每天的趨勢」上色（那是過去趨勢的規則；燈號只說未來的機會，
                # docs/preregistration/future_lights.md）：上漲虛線整條紅、下跌虛線整條綠
            x["prob"]["turn_walk"], x["prob"]["turn_shape"] = x["prob"]["turn"], float(q)
            x["prob"]["turn"] = float((x["prob"]["turn"] + q) / 2)
            # 一週內確認轉向（turn_week.md 通過的 B）：5 天的隨機漫步和同樣 200 個例子 5 天內確認轉向的比例平均。
            # 沒有形狀的股票不算（只用隨機漫步的 W 會說太高，檢驗沒有直接通過）
            if wb and x["prob"]["turn5_walk"] is not None:
                q5 = float(np.mean(y5[near]))
                t5 = (x["prob"]["turn5_walk"] + q5) / 2
                if wb.get("curve") and x["prob"]["vol_source"] == "風險模型":
                    t5 = float(np.interp(t5, wb["curve"]["x"], wb["curve"]["y"]))
                x["prob"].update({"turn5": float(t5), "turn5_shape": q5,
                                  "turn5_label": wb.get("判定", "僅供參考") if x["prob"]["turn_label"] != "僅供參考" else "僅供參考"})
            # 接下來第 1–30 個交易日以前確認轉向的機會（turn_30.md）：只算用風險模型預測漲跌幅度的股票（和檢驗相同）
            if curve_label and x["prob"]["vol_source"] == "風險模型" and x["prob"]["turn_label"] != "僅供參考":
                g = abs(np.log(pos["confirm"] / pos["latest"]))
                wk = np.clip(2 * (1 - norm.cdf(g / (vol[x["stock_id"]] * np.sqrt(ks / 252)))), 0, 1)
                cur = sa.turn_curve(near, wk)
                x["prob"].update({"turn_curve": [round(float(v), 4) for v in cur], "turn10": float(cur[9]), "turn30": float(cur[29]),
                                  "turn30_label": curve_label})
            x["prob"]["up_model"] = x["prob"]["up"]  # 個股方向模型的上漲機率（參考）
            if curve:
                x["prob"]["up"] = float(np.interp(u, curve["x"], curve["y"]))
                x["prob"]["up_label"] = ud.get("判定", "僅供參考") if x["prob"]["turn_label"] != "僅供參考" else "僅供參考"
                x["prob"]["up_raw"] = float(u)
            # 30 個交易日後上漲：同樣 200 個例子裡第 30 天比當時高的比例（還不知道結果的最近幾個例子不算），用 30 天的曲線校正
            f30 = fwd30[near]
            f30 = f30[~np.isnan(f30)]
            if curve30 and len(f30):
                raw30 = float((f30 > 0).mean())
                x["prob"].update({"up30": float(np.interp(raw30, curve30["x"], curve30["y"])), "up30_raw": raw30,
                                  "up30_label": ud30.get("判定", "僅供參考") if x["prob"]["turn_label"] != "僅供參考" else "僅供參考"})
            live_calibrate(cal, x, charts.get(x["stock_id"]))
    # 灰色範圍：檢驗通過時（ml/chart_band_check.py），用風險模型預測波動的股票改用風險模型的範圍（有歷史驗證）；
    # 自選清單的 ETF 沒有風險模型，維持 200 種模擬走法（僅供參考）。使用者 2026-12-03 選擇，代價是範圍上下對稱、不猜方向
    # 2026-12-15 起一般股票用 AI 核心的波動（風險模型加上神經網路的修正，有歷史驗證）；當天沒有 AI 核心的波動時才用風險模型的
    band_ok = (json.loads(BAND_CHECK.read_text()).get("判定") if BAND_CHECK.exists() else None) == "有歷史驗證"
    for x in shaped:
        sid = x["stock_id"]
        if sid not in charts:
            continue
        stock = x["prob"]["vol_source"] == "風險模型" and bool(vol.get(sid))
        if stock and sid in ai_vol:
            charts[sid]["band"] = risk_band(x["position"]["latest"], ai_vol[sid])
            charts[sid]["band_source"] = "AI 核心"
        elif stock and band_ok:
            charts[sid]["band"] = risk_band(x["position"]["latest"], vol[sid])
            charts[sid]["band_source"] = "風險模型"
        else:
            charts[sid]["band_source"] = "模擬走法"
    # 跟著大盤燈號走的 ETF（follow_market）：轉向就是大盤燈號轉向，機會用大盤的（加權指數一個月內碰到燈號轉向價位的機會，
    # 沒有驗證過，僅供參考）。形狀比對的那一半是用每檔自己的門檻驗證的，不適用，所以不平均（使用者 2026-12-03 選擇）
    for x in items:
        if x.get("light_from") == "TAIEX":
            mt, m5 = x.get("turn_market"), x.get("turn5_market") if wb else None
            x["prob"].update({"turn": mt, "turn_walk": mt, "turn_shape": None, "turn_label": "僅供參考", "turn_from": "TAIEX",
                              "turn5": m5, "turn5_walk": m5, "turn5_shape": None, "turn5_label": "僅供參考"})
    # 反向 ETF（例如 00632R）：每天和標的反方向走，一個月後幾乎不可能和標的一起漲（2016 年起 20 個交易日約 1%）。
    # 上面的機率來自一般股票的線圖經驗（長期多半上漲），不適用，所以改用標的的結果反過來算；沒有標的可以對照的就不顯示。
    # 2026-12-03，使用者發現 0050 與 00632R 漲的機會都超過 50%。
    # 燈號照標的反過來時（mirror_light，備案），轉折也是同一件事（標的確認轉向 = 這檔確認反方向的轉向），機會用標的的。
    # 使用者 2026-12-03 選擇：以前各自算門檻，0050 轉向的機會 49%、00632R 24%，頁面像在說兩件事。
    byid = {x["stock_id"]: x for x in items}
    for x in items:
        sid = x["stock_id"]
        if sid not in INVERSE and not (sid.endswith("R") and "反" in x.get("name", "")):
            continue
        u = byid.get(INVERSE.get(sid, ""))
        if u is not None and x.get("light_from") == u["stock_id"]:
            x["prob"].update({k: u["prob"].get(k) for k in ("turn", "turn_walk", "turn_shape", "turn_label",
                                                             "turn5", "turn5_walk", "turn5_shape", "turn5_label")}, turn_from=u["stock_id"])
        if u is None or u["prob"].get("up_raw") is None or u["stock_id"] not in charts or sid not in charts:
            x["prob"].update({"up": None, "up_raw": None, "up30": None, "up30_raw": None})
            charts.pop(sid, None)
            continue
        mirror(x, u, charts, pair_gap(sid, u["stock_id"]), pair_gap(sid, u["stock_id"], H30))
    # 15、30 天上漲／下跌幅度的排序看比較圖的虛線（ui/app.js ownChg，使用者 2026-12-03 說明；同一天顏色改成台股習慣：上漲紅色、下跌綠色），
    # 原本用上漲機會換算的中間漲跌幅，使用者決定拿掉、不檢驗（docs/preregistration/chart_up_down.md）
    for x in items:
        for k in ("shape", "own", "chart_close", "chart_start", "turn_market", "turn5_market"):  # 只在計算時用，不放進頁面的資料（比較圖另外存）
            x.pop(k, None)
    return charts


def forecast_at(day: pd.Timestamp, ids: list[str]) -> dict:
    """那一天收盤後、只用當天已經知道的資料重算的「接下來第 1–30 個交易日以前確認轉向的機會」（turn_30.md 的 B），
    和當天的上漲／下跌趨勢（1／−1）。算法和每天的相同：確認價位同 frames()，隨機漫步用那天的風險模型漲跌幅度預測，
    形狀比對的圖庫只用那天以前 60 天的例子（30 個交易日的結果那天都已經知道，連假也夠）。"""
    import shape_analog as sa
    from scipy.stats import norm
    from sklearn.neighbors import NearestNeighbors
    X, _, _, meta = sa.library()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    vd, = con.execute("SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date <= ?",
                      (str(day.date()),)).fetchone()
    vol = dict(con.execute("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date = ? "
                           "ORDER BY model_version", (vd,)).fetchall())
    rows = {}
    for sid in ids:
        b = stc.stock_frame(con, sid)
        if b is None or not vol.get(sid):
            continue
        b = b[b.index <= day]
        if len(b) <= sa.sac.LOOK:
            continue
        c, d = b["close"], tp.indicators(b)
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)
        state, pts = zigzag_var(c, th)
        if not pts:
            continue
        after = c[c.index > pts[-1][1]]
        confirm = after.min() * (1 + th.iloc[-1]) if pts[-1][0] == "H" else after.max() * (1 - th.iloc[-1])
        shape = sa.shape_of(c.to_numpy(float), float(d["sig"].iloc[-1]), float(state[-1]), float(confirm))
        if shape is not None:
            rows[sid] = (int(state[-1]), abs(np.log(confirm / c.iloc[-1])), vol[sid], shape)
    con.close()
    if not rows:
        return {}
    ok = np.flatnonzero((pd.to_datetime(pd.Series(meta["date"])) < day - pd.Timedelta(days=60)).to_numpy() & ~np.isnan(meta["t30"]))
    w = np.ones(X.shape[1])
    w[sa.FEATS.index("gap")] = sa.sac.GAP_W
    sids = list(rows)
    _, ind = NearestNeighbors(n_neighbors=sa.sac.K).fit(X[ok] * w).kneighbors(np.asarray([rows[s_][3] for s_ in sids], float) * w)
    ks = np.arange(1, CURVE_DAYS + 1)
    out = {}
    for s_, near in zip(sids, ind):
        st, g, v, _ = rows[s_]
        wk = np.clip(2 * (1 - norm.cdf(g / (v * np.sqrt(ks / 252)))), 0, 1)
        out[s_] = {"trend": st, "curve": [round(float(x), 4) for x in sa.turn_curve(ok[near], wk)]}
    return out


def origin_forecast(origin: pd.Timestamp, ids: list[str]) -> dict:
    """過去 30 天的「預測與實際對照」（使用者 2026-12-04 要求）：30 個交易日前那天（origin）算的接下來 30 天每一天的機會，
    和那天的上漲／下跌趨勢。那天有記錄（turn_curve_log，2026-12-04 的資料起）用記錄、趨勢用 light_log；
    沒有的用 forecast_at 重算（標「重算」），存在 CURVE_BACKFILL（只留最近幾天）。"""
    ostr = str(origin.date())
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    has = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table' AND name IN ('turn_curve_log', 'light_log')")}
    logged = {}
    if {"turn_curve_log", "light_log"} <= has:
        st = dict(con.execute("SELECT id, state FROM light_log WHERE date = ?", (ostr,)).fetchall())
        logged = {i: {"trend": int(st[i]), "curve": json.loads(cv)}
                  for i, cv in con.execute("SELECT id, curve FROM turn_curve_log WHERE date = ?", (ostr,)) if i in st}
    con.close()
    if logged:
        return {"origin": ostr, "recon": False, "stocks": {s_: logged[s_] for s_ in ids if s_ in logged}}
    cache = json.loads(CURVE_BACKFILL.read_text()) if CURVE_BACKFILL.exists() else {}
    if cache.get("rule") != CURVE_RULE:
        cache = {"rule": CURVE_RULE, "days": {}}
    got = cache["days"].get(ostr, {})
    need = [s_ for s_ in ids if s_ not in got]
    if need:
        got.update(forecast_at(origin, need))
        got.update({s_: None for s_ in need if s_ not in got})  # 那天資料不夠，算不出來
        cache["days"][ostr] = dict(sorted(got.items()))
        keep = dict(sorted(cache["days"].items())[-3:])  # 只留最近 3 天（重算很快；之後的日子會有記錄）
        CURVE_BACKFILL.write_text(json.dumps({"rule": CURVE_RULE, "days": keep}, ensure_ascii=False, separators=(",", ":")))
        print(f"  預測與實際對照：重算 {ostr}（{len(need)} 檔）", flush=True)
    return {"origin": ostr, "recon": True, "stocks": {s_: got[s_] for s_ in ids if got.get(s_)}}


def stock_light(up: float | None, base: float | None) -> str | None:
    """個股的燈號（future_lights.md）：e = 2 ×（一個月後比現在高的機會 − 平常的比例），分界和大盤相同。"""
    if up is None or base is None:
        return None
    e = 2 * (up - base)
    cuts = ((0.25, 0), (0.15, 1), (0.05, 2))  # 剛好在分界上：正的算比較紅、負的算比較綠（和 Rust 的 next5::light_level 相同）
    for cut, k in cuts:
        if e >= cut:
            return LIGHTS[k]
    for cut, k in ((-0.05, 3), (-0.15, 4), (-0.25, 5)):
        if e > cut:
            return LIGHTS[k]
    return LIGHTS[6]


def light_history(allx: pd.DataFrame, stocks: list[dict], watch: list[dict], last: pd.Timestamp) -> dict:
    """過去 30 個交易日每檔的燈號（使用者 2026-12-04 要求，個股燈號頁的歷程卡與每檔線圖下方）。燈號只說未來的機會
    （future_lights.md），每一天是「那一天說的機會」換成的燈號：
    - 新規則有每天記錄（light_log，2026-12-08 起）的日子用記錄；今天用剛算好的燈號。
    - 之前的日子用當天記錄的「一個月後比現在高」的機會換算（prediction_log，2026-12-02 起），標重算；更早的沒有資料。
    - 跟著大盤燈號走的 ETF：大盤燈號的記錄，沒有記錄的日子用 market_next5.json 每一天重新訓練的燈號（標重算）；00632R 反過來。
    每檔是一串代號（1 深紅 … 7 深綠、- 沒有），由舊到新；recon 是每一天是不是重算的（ETF 是 watch_recon）；
    trend 是每檔每天的趨勢（U／D，預測和實際對照用）。
    forecast：這 30 天開始前一天（origin）算的接下來 30 天每一天確認轉向的機會（origin_forecast；預測與實際對照）。"""
    window = sorted(d for d in allx.index.unique() if d <= last)[-(LIGHT_DAYS + 1):]
    origin, days = window[0], window[1:]
    dstr = [str(d.date()) for d in days]
    today = str(last.date())
    q = ",".join("?" * len(dstr))
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    log = {} if "light_log" not in tables else {
        (d, i): v for d, i, v in con.execute(f"SELECT date, id, light FROM light_log WHERE date IN ({q})", dstr) if v in LIGHT_CODE}
    told = {} if "prediction_log" not in tables else {
        (d, i): stock_light(p, b) for d, i, p, b in con.execute(
            f"SELECT date, id, p, base FROM prediction_log WHERE kind = ? AND date IN ({q})", [KIND_UP, *dstr])}
    con.close()
    logged = {d for d, i in log if i != "TAIEX"}
    now = {x["stock_id"]: LIGHT_CODE.get(x.get("light"), "-") for x in stocks + watch}

    def code(ds: str, sid: str) -> str:
        if ds == today:
            return now.get(sid, "-")
        if ds in logged:
            return LIGHT_CODE.get(log.get((ds, sid)), "-")
        return LIGHT_CODE.get(told.get((ds, sid)), "-")

    ids = [x["stock_id"] for x in stocks]
    out = {"days": dstr, "recon": [ds != today and ds not in logged for ds in dstr], "logged_from": min(logged | {today}),
           "stocks": {sid: "".join(code(ds, sid) for ds in dstr) for sid in ids}, "watch": {}}
    n5 = json.loads(NEXT5.read_text()) if NEXT5.exists() else {}
    market = {d["date"]: d["light"] for d in n5.get("history", [])}
    for x in watch:  # 跟著大盤燈號走的 ETF：大盤燈號（00632R 反過來）
        if x.get("light_from") != "TAIEX":
            continue
        flip = x.get("light_k", 1) < 0
        seq = []
        for ds in dstr:
            if ds == today:
                seq.append(now.get(x["stock_id"], "-"))
                continue
            v = log.get((ds, "TAIEX")) or market.get(ds)
            seq.append(LIGHT_CODE.get(FLIP.get(v) if flip else v, "-"))
        out["watch"][x["stock_id"]] = "".join(seq)
    out["watch_recon"] = [ds != today and (ds, "TAIEX") not in log for ds in dstr]
    # 每檔每天的趨勢（U 上漲、D 下跌；已經發生的，不是燈號）：預測和實際對照「30 天內換邊」用。和 light_log 的 state 同一個規則
    sub = allx[allx.index.isin(days)]
    tmap = {(str(d.date()), s_): ("U" if v > 0 else "D") for d, s_, v in zip(sub.index, sub["stock_id"], sub["state"]) if pd.notna(v)}
    out["trend"] = {sid: "".join(tmap.get((ds, sid), "-") for ds in dstr) for sid in ids}
    out["forecast"] = origin_forecast(origin, ids)
    if TURN30_CHECK.exists():  # 每週全部股票一起看的描述（turn_30.md）：頁面在預測和實際差很多的時候引用
        out["forecast"]["weekly"] = json.loads(TURN30_CHECK.read_text()).get("每週全部股票一起看 30 天（描述）")
    return out


def chart_rows(day: str, stocks: list[dict], charts: dict) -> list[tuple]:
    """預測對帳的列 (date, kind, id, horizon, p, base, p_raw)：頁面上每檔股票的轉折、上漲與四種走勢的機會
    （docs/preregistration/live_review.md 2026-12-03 補充）。只記選股範圍裡、用風險模型預測漲跌幅度的股票（和檢驗的範圍相同）；
    自選清單的 ETF 只供參考，不記。平常的比例取各自檢驗的基準。"""
    tc = json.loads(TURN_CHECK.read_text()).get("stock", {}).get("turn", {}) if TURN_CHECK.exists() else {}
    wc = (json.loads(WEEK_CHECK.read_text()).get("候選", {}).get("B", {})) if WEEK_CHECK.exists() else {}
    base30 = ((json.loads(TURN30_CHECK.read_text()).get("天數", {}).get("30", {}).get("候選", {}).get("B", {}).get("平常比例（2012–2015）"))
              if TURN30_CHECK.exists() else None)
    ud = json.loads(UD_CHECK.read_text()) if UD_CHECK.exists() else {}
    ud30 = json.loads(UD30_CHECK.read_text()) if UD30_CHECK.exists() else {}
    cc = json.loads(CHART_CHECK.read_text()) if CHART_CHECK.exists() else {}
    sb = cc.get("四種走勢", {}).get("平常比例（2016–2020）", {})
    rows = []
    for x in stocks:
        p = x.get("prob") or {}
        sid = x["stock_id"]
        lr = p.get("live_raw") or {}  # 自動校正之前的數字（有調整的日子才有；預測對帳記成 p_raw）
        by_ai = p.get("up_by") == AI_BY  # 頁面上的機會照核心 AI 的排名；線圖比對的照舊記在下面，以後可以比哪一種準
        if by_ai and day >= AI_FROM:
            rows.append((day, lc.AI_UP20, sid, H, float(p["up"]), p["up_base"], lr.get("up_ai")))
            rows.append((day, lc.AI_UP30, sid, H30, float(p["up30"]), p["up30_base"], lr.get("up30_ai")))
        if p.get("turn_shape") is None or p.get("turn_label") == "僅供參考":
            continue
        rows.append((day, KIND_TURN, sid, H, float(p["turn"]), tc.get("平常比例（2012–2015）"), lr.get("turn")))
        if p.get("turn5") is not None and str(p.get("turn5_label", "")).startswith("有歷史驗證") and day >= TURN5_FROM:
            rows.append((day, KIND_TURN5, sid, H5, float(p["turn5"]), wc.get("平常比例（2012–2015）"), lr.get("turn5")))
        if p.get("turn30") is not None and str(p.get("turn30_label", "")).startswith("有歷史驗證") and day >= TURN30_FROM:
            rows.append((day, KIND_TURN30, sid, CURVE_DAYS, float(p["turn30"]), base30, lr.get("turn30")))
        c = "_chart" if by_ai else ""
        if p.get(f"up{c}_raw") is not None:
            rows.append((day, KIND_UP, sid, H, float(p[f"up{c}"]), ud.get("平常上漲比例（2016–2020）"), lr.get("up")))
        if p.get(f"up30{c}_raw") is not None:  # 30 天上漲（2026-12-03 起）
            rows.append((day, KIND_UP30, sid, H30, float(p[f"up30{c}"]), ud30.get("平常上漲比例（2016–2020）"), lr.get("up30")))
        for s in (charts.get(sid) or {}).get("scenarios", []):
            rows.append((day, kind_scen(s["name"]), sid, SCEN_H, float(s["p"]), sb.get(s["name"]), s.get("p_raw")))
    return rows


def resolve_chart(con) -> int:
    """chart_rows 記下的機會到期後對答案（其他種類由 ml/prediction_ledger.resolve 處理）。和各自檢驗的標籤相同：
    每檔股票自己的交易日（有成交的日子）與還原收盤價；預測日沒有成交時，用之前最後一個有成交的日子（和當天頁面相同）。
    - 轉折：之後 20 個交易日內，燈號的多空曾經改變（門檻 = max(10%, 2 × 20 日合理波動)；ml/turn_probability_check.py）。
      一週內的轉折一樣，只看之後 5 個交易日（ml/turn_week_check.py）；30 天的看之後 30 個交易日（ml/turn_30_check.py）。
    - 上漲：第 20（30 天上漲是第 30）個交易日的收盤 > 當天（ml/chart_up_down_check.py）。
    - 四種走勢：第 15 個交易日的收盤比當天高或低、第 30 個比第 15 個高或低（ml/chart_compare_check.py）。"""
    import turn_probability_check as tpc
    kinds = [KIND_TURN, KIND_TURN5, KIND_TURN30, KIND_UP, KIND_UP30, lc.AI_UP20, lc.AI_UP30, *(kind_scen(n) for n in SCEN_NAMES)]
    q = pd.read_sql(f"SELECT date, kind, id, horizon FROM prediction_log WHERE outcome IS NULL AND kind IN ({','.join('?' * len(kinds))})",
                    con, params=kinds)
    done = 0
    for sid, g in q.groupby("id"):
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        c = b["close"].to_numpy(float)
        th = (2 * tp.indicators(b)["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10).to_numpy()
        state, _ = tpc.track(c, th)
        for r in g.itertuples():
            k = int(b.index.searchsorted(pd.Timestamp(r.date), side="right")) - 1
            if k < 0 or k + r.horizon >= len(c):
                continue  # 還沒到期
            if r.kind in (KIND_TURN, KIND_TURN5, KIND_TURN30):
                y = bool((state[k + 1:k + 1 + r.horizon] != state[k]).any())
            elif r.kind in (KIND_UP, KIND_UP30, lc.AI_UP20, lc.AI_UP30):
                y = bool(c[k + r.horizon] > c[k])
            else:
                first, second = c[k + HALF] > c[k], c[k + SCEN_H] > c[k + HALF]
                y = r.kind == kind_scen(SCEN_NAMES[(0 if first else 2) + (0 if second else 1)])
            con.execute("UPDATE prediction_log SET outcome = ?, resolved = ? WHERE date = ? AND kind = ? AND id = ?",
                        (float(y), str(b.index[k + r.horizon].date()), r.date, r.kind, r.id))
            done += 1
    con.commit()
    return done


KIND_LOW, KIND_HIGH ="個股 20 日跑贏加權指數（拐點低檔名單）", "個股 20 日跑贏加權指數（拐點高檔名單）"


def zigzag_var(c: pd.Series, th: pd.Series) -> tuple[np.ndarray, list[tuple]]:
    """門檻隨時間變動的轉折（心法三：門檻 = 該股的合理波動）。回傳每天的多空狀態與轉折點 [(型別, 日期, 價格, 確認日)]。"""
    state, pts, mode, ext, ext_d = np.empty(len(c)), [], "up", c.iloc[0], c.index[0]
    for k, (dt, v) in enumerate(c.items()):
        t = th.iloc[k]
        if mode == "up":
            if v > ext:
                ext, ext_d = v, dt
            elif v <= ext * (1 - t):
                pts.append(("H", ext_d, ext, dt))
                mode, ext, ext_d = "down", v, dt
        else:
            if v < ext:
                ext, ext_d = v, dt
            elif v >= ext * (1 + t):
                pts.append(("L", ext_d, ext, dt))
                mode, ext, ext_d = "up", v, dt
        state[k] = 1 if mode == "up" else -1
    return state, pts


def frames(con, ids: list[str]) -> tuple[pd.DataFrame, dict]:
    """所有股票的型態特徵、波段位置標籤（2016 起）與燈號的多空狀態；以及每檔最新一天的細節。"""
    rows, latest = [], {}
    for sid in ids:
        b = stc.stock_frame(con, sid)
        if b is None:
            continue
        c = b["close"]
        d = tp.indicators(b)
        lab = tp.swing_labels(c, tp.zigzag(c, 0.20))
        th = (2 * d["sig"] * np.sqrt(20)).clip(lower=0.10).fillna(0.10)  # 轉折門檻 = max(10%, 2 × 20 日合理波動)
        state, pts = zigzag_var(c, th)
        x = d[tp.PATTERN].copy()
        x["pos"], x["conf"], x["stock_id"], x["state"] = lab["pos"], lab["conf"], sid, state
        rows.append(x[x.index >= TRAIN_FROM])
        lastp = pts[-1] if pts else None
        last_row = d.iloc[-1]
        # 頁面上的「現在的位置」：價格換算成還原股價（以最新實際收盤為準），和大盤燈號用同樣的句子
        raw_close = con.execute("SELECT close FROM daily_bars WHERE stock_id = ? AND date = ?",
                                (sid, str(c.index[-1].date()))).fetchone()
        scale = float(raw_close[0]) / float(c.iloc[-1]) if raw_close and raw_close[0] else None
        position = None
        if lastp is not None and scale:
            after = c[c.index > lastp[1]]
            if lastp[0] == "H":  # 下跌波段：之後的最低點；漲回 門檻 才確認轉成上漲
                ext_d, ext_v, confirm = after.idxmin(), after.min(), after.min() * (1 + th.iloc[-1])
            else:  # 上漲波段：之後的最高點；跌回 門檻 才確認轉成下跌
                ext_d, ext_v, confirm = after.idxmax(), after.max(), after.max() * (1 - th.iloc[-1])
            position = {"from_high": lastp[0] == "H", "pivot_date": str(lastp[1].date()), "pivot_price": float(lastp[2] * scale),
                        "confirmed_date": str(lastp[3].date()), "confirmed_price": float(c.loc[lastp[3]] * scale),
                        "ext_date": str(ext_d.date()), "ext_price": float(ext_v * scale), "latest": float(raw_close[0]),
                        "confirm": float(confirm * scale)}
            # 極值之後的反向極值：下跌波段是最低點之後的最高收盤（反彈高點），上漲波段是最高點之後的最低收盤（拉回低點）。
            # 頁面用來說明現在的價格是怎麼來的，例如反彈到高點之後又跌回來（使用者 2026-12-08 要求，和大盤燈號卡相同）
            after_e = after[after.index > ext_d]
            if len(after_e):
                rd = after_e.idxmax() if lastp[0] == "H" else after_e.idxmin()
                position.update({"ret_date": str(rd.date()), "ret_price": float(after_e[rd] * scale),
                                 "ret_days": int((after_e.index > rd).sum())})
        # 今天的走勢形狀（形狀比對用；ml/shape_analog.py，docs/preregistration/shape_analog.md）
        shape, own = None, []
        if position is not None:  # confirm 只在算出現在的位置時才有
            import shape_analog as sa
            shape = sa.shape_of(c.to_numpy(float), float(d["sig"].iloc[-1]), float(state[-1]), float(confirm))
            # 這檔自己過去最像的兩段：之後漲的一段、跌的一段（比較圖的兩條虛線）
            own = sa.own_segments(c.to_numpy(float), d["sig"].to_numpy(float), th.to_numpy(float), c.index, shape)
        # 比較圖用：最近 61 個收盤（60 個交易日前到今天），換算成還原股價（docs/preregistration/chart_compare.md）
        chart_close = [float(v * scale) for v in c.iloc[-61:]] if position is not None and len(c) > 61 else None
        latest[sid] = {"short": {k: float(last_row[k]) for k in ("z5", "volreg", "vr5_20", "f_hold", "f_shrinkbreak", "dd60s", "gap20", "newlow")}
                       | {"z1": float(c.pct_change().iloc[-1] / last_row["sig"]) if last_row["sig"] > 0 else 0.0},
                       "state": int(state[-1]), "threshold": float(th.iloc[-1]), "z20": float(d["z20"].iloc[-1]),
                       "move20": float(d["sig"].iloc[-1] * np.sqrt(20)),
                       "flags": [tp.FLAG_NAMES[k] for k in tp.FLAG_NAMES if d[k].iloc[-1] > 0],
                       "since": None if lastp is None else {"type": "低點" if lastp[0] == "L" else "高點", "date": str(lastp[1].date()),
                                                             "confirmed": str(lastp[3].date()), "change": float(c.iloc[-1] / lastp[2] - 1)},
                       "position": position, "shape": shape, "own": own,
                       "chart_close": chart_close, "chart_start": str(c.index[-61].date()) if chart_close else None}
    return (pd.concat(rows) if rows else pd.DataFrame()), latest


def color(state: float, low: bool, high: bool) -> str:
    """2026-12-07 以前的燈號（趨勢＋高低檔）：只給「趨勢（舊燈號）的檢驗」用，頁面的燈號見 stock_light。"""
    if state > 0:
        return "黃燈" if high else "綠燈"
    return "藍燈" if low else "紅燈"


def fit(tr: pd.DataFrame) -> dict:
    """低檔區、高檔區兩個模型，與訓練期機率的第 90 百分位（名單門檻）。"""
    X = tr[tp.PATTERN]
    mu, sd = X.mean(), X.std().replace(0, 1)
    out = {"mu": mu, "sd": sd}
    for name, y in (("low", tr["pos"] <= 0.2), ("high", tr["pos"] >= 0.8)):
        m = LogisticRegression(C=0.1, max_iter=2000).fit((X - mu) / sd, y)
        out[name] = m
        out[f"q90_{name}"] = float(np.quantile(m.predict_proba((X - mu) / sd)[:, 1], 0.9))
    return out


def predict(models: dict, X: pd.DataFrame) -> pd.DataFrame:
    Z = (X[tp.PATTERN] - models["mu"]) / models["sd"]
    return pd.DataFrame({"p_low": models["low"].predict_proba(Z)[:, 1], "p_high": models["high"].predict_proba(Z)[:, 1]}, index=X.index)


def lists(day: pd.DataFrame, models: dict) -> tuple[list[str], list[str]]:
    """day：當天各股的 p_low／p_high（index 為股票代號）。"""
    low = day[day["p_low"] >= models["q90_low"]].nlargest(TOP, "p_low").index.tolist()
    high = day[day["p_high"] >= models["q90_high"]].nlargest(TOP, "p_high").index.tolist()
    return low, high


def taiex_open_tr(con) -> pd.Series:
    tri = pd.read_sql("SELECT date, value FROM market_series WHERE series_id = 'tri:TAIEX:price'", con).set_index("date")["value"]
    px = pd.read_sql("SELECT date, open, close FROM daily_bars WHERE stock_id = 'TAIEX'", con).set_index("date")
    s = (tri * px["open"] / px["close"]).dropna()
    s.index = pd.to_datetime(s.index)
    return s


def short_rebound(latest: dict, universe, names: dict, last: pd.Timestamp) -> dict:
    """短期反彈名單：今天 5 日跌幅 ≥ 2 個合理波動的股票，用 ml/free_turning.py 存下的模型排序（事先設定 free_turning_v1.md 第 4 項）。"""
    if not FREE.exists():
        return {}
    rep = json.loads(FREE.read_text())["第 4 項"]
    spec = rep.get("上線模型")
    if not spec:
        return {}
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    tx = pd.read_sql("SELECT date, close, volume FROM daily_bars WHERE stock_id = 'TAIEX' AND volume > 0 ORDER BY date", con,
                     parse_dates=["date"]).set_index("date")
    con.close()
    ti = tp.indicators(tx)
    vol20 = tx["close"].pct_change().rolling(20).std()
    hv = float((vol20.iloc[-1250:-1] < vol20.iloc[-1]).mean() >= 0.8)
    today = {s_: latest[s_]["short"] for s_ in universe if s_ in latest and "short" in latest[s_]}
    b20 = float(np.mean([v["gap20"] > 0 for v in today.values()]))
    bnl = float(np.mean([v["newlow"] > 0 for v in today.values()]))
    mkt = {"m_z5": float(ti["z5"].iloc[-1]), "m_volreg": float(ti["volreg"].iloc[-1]), "m_hv": hv, "b20": b20, "bnl": bnl}
    items = []
    for s_, v in today.items():
        if v["z5"] > -2:
            continue
        row = {**v, **mkt}
        z = (np.array([row[f] for f in spec["features"]]) - np.array(spec["mean"])) / np.array(spec["std"])
        p = float(1 / (1 + np.exp(-(np.nan_to_num(z) @ np.array(spec["coef"]) + spec["intercept"]))))
        items.append({"stock_id": s_, "name": names.get(s_, ""), "p": p, "z5": v["z5"]})
    items.sort(key=lambda x: -x["p"])
    lst = rep["短期反彈名單"]
    dm = Path("data/stock_direction_model.json")
    base5 = json.loads(dm.read_text()).get("horizons", {}).get("5", {}).get("base", 0.466) if dm.exists() else 0.466  # 一般股票 5 日跑贏的比例
    return {"as_of": str(last.date()), "candidates": len(items), "list": items[:TOP], "adopted": bool(rep.get("採用")),
            "hit_rate": lst["命中率"], "base": base5, "candidate_base": spec["base"], "validation": {k: lst[k] for k in ("期數", "平均超額", "樣本其他平均", "命中率", "可行機率", "扣成本 0.3%")},
            "all_candidates_excess": rep["大跌後 5 日平均超額（全部）"], "auc": rep["AUC"]}


def main() -> None:
    raw, _ = s1.load_panel()
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    names = dict(con.execute("SELECT stock_id, name FROM securities").fetchall())
    allx, latest = frames(con, sorted(raw["stock_id"].unique()))
    # 自選清單裡不在選股範圍的股票（例如 0050）：只算上漲／下跌趨勢與現在的位置，給「我的持股」卡片用；
    # 不放進型態模型的訓練、名單與預測對帳
    has_watch = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'watchlist'").fetchone()
    extra = [r[0] for r in con.execute("SELECT stock_id FROM watchlist ORDER BY stock_id")] if has_watch else []
    _, latest_watch = frames(con, [x for x in extra if x not in latest])
    # 0050、00631L、00632R 的燈號、位置與確認價位跟著大盤燈號（00632R 反過來；使用者 2026-12-03 選擇）
    mk = json.loads(TURNING.read_text()) if TURNING.exists() else {}
    followed = {sid for sid, k in MARKET_LINKED.items() if sid in latest_watch and follow_market(con, sid, latest_watch[sid], k, mk)}
    for sid, base in INVERSE.items():  # 備案：沒跟著大盤燈號時，反向 ETF 照標的反過來
        u = latest_watch.get(base) or latest.get(base)
        if sid in latest_watch and sid not in followed and u:
            mirror_light(con, sid, latest_watch[sid], base, u)
    tro = taiex_open_tr(con)
    con.close()
    allx = allx.dropna(subset=tp.PATTERN)
    labeled = allx[allx["pos"].notna()]

    # ---------------- 檢驗：2016–2020 訓練，2021 起每月一次
    models = fit(labeled[(labeled.index < SPLIT) & (labeled["conf"] < SPLIT)])
    test = allx[allx.index >= SPLIT].copy()
    test[["p_low", "p_high"]] = predict(models, test)
    mk = fs.Market(raw, {})
    dates = mk.dates
    idx = {pd.Timestamp(d): i for i, d in enumerate(dates)}
    members = {d: set(g["stock_id"]) for d, g in raw.groupby("date")}
    months = sorted({pd.Timestamp(d) for d in dates if pd.Timestamp(d) >= SPLIT})
    firsts = pd.Series(months).groupby(pd.Series(months).dt.to_period("M")).min().tolist()
    rec, lights = [], []
    for a in firsts:
        i = idx[a]
        if i + 1 + H >= len(dates) or a not in members:
            continue
        e0, e1 = pd.Timestamp(dates[i + 1]), pd.Timestamp(dates[i + 1 + H])
        if e0 not in tro.index or e1 not in tro.index:
            continue
        bench = tro[e1] / tro[e0] - 1
        day = test[test.index == a].set_index("stock_id")
        day = day[day.index.isin(members[a])]
        if day.empty:
            continue
        low, high = lists(day[["p_low", "p_high"]], models)
        pool = [mk.hold(s, i, H) for s in members[a]]
        pool_mean = float(np.mean(pool))
        for s_, r_ in day.iterrows():  # 個股燈號：每檔的燈號與之後 20 日的超額
            col = color(r_["state"], r_["p_low"] >= models["q90_low"], r_["p_high"] >= models["q90_high"])
            lights.append({"date": a, "color": col, "excess": mk.hold(s_, i, H) - bench})
        all_ex = [r - bench for r in pool]
        for side, ids in (("low", low), ("high", high)):
            for s in ids:
                r = mk.hold(s, i, H)
                rec.append({"date": a, "side": side, "stock_id": s, "ret": r, "excess": r - bench, "vs_pool": r - pool_mean})
        rec.append({"date": a, "side": "all", "stock_id": "", "ret": np.nan, "excess": float(np.mean(all_ex)),
                    "beat": float(np.mean(np.array(all_ex) > 0))})
    t = pd.DataFrame(rec)
    allm = t[t["side"] == "all"]
    base_beat = float(allm["beat"].mean())
    val = {"期間": [str(t["date"].min().date()), str(t["date"].max().date())], "月數": int(t["date"].nunique()),
           "選股範圍跑贏加權指數的平均比例": base_beat, "門檻": {"低檔": models["q90_low"], "高檔": models["q90_high"]}}
    for side, sign, nm in (("low", 1, "低檔區名單"), ("high", -1, "高檔區名單")):
        g = t[t["side"] == side]
        monthly = g.groupby("date")["excess"].mean()
        p = fs.boot_p(sign * monthly.to_numpy())
        hit = float((g["excess"] > 0).mean()) if side == "low" else float((g["excess"] < 0).mean())
        val[nm] = {"筆數": int(len(g)), "月數": int(len(monthly)), "平均每月檔數": float(g.groupby("date").size().mean()),
                   "平均 20 日超額（月平均）": float(monthly.mean()), "平均 20 日超額（每筆平均）": float(g["excess"].mean()),
                   "相對選股範圍": float(g["vs_pool"].mean()),
                   "扣成本 0.3% 後（月平均）": float(monthly.mean() - COST) if side == "low" else float(-monthly.mean() - COST),
                   "命中率": hit, "可行機率": p, "成立": bool(sign * monthly.mean() > 0 and p >= 0.8)}

    # 個股燈號的檢驗
    L = pd.DataFrame(lights)
    by = L.groupby(["date", "color"])["excess"].mean().unstack()
    lv = {"各燈號": {k: {"股數（每月平均）": float(L[L["color"] == k].groupby("date").size().mean()), "平均 20 日超額（月平均）": float(by[k].mean())}
                   for k in ("綠燈", "黃燈", "紅燈", "藍燈") if k in by}}
    if {"黃燈", "綠燈"} <= set(by):
        dy = (by["黃燈"] - by["綠燈"]).dropna()
        lv["黃燈比綠燈"] = {"月數": int(len(dy)), "平均差": float(dy.mean()), "P(黃燈較差)": fs.boot_p(-dy.to_numpy())}
        lv["黃燈轉空提醒成立"] = bool(lv["黃燈比綠燈"]["P(黃燈較差)"] >= 0.8)
    if {"藍燈", "紅燈"} <= set(by):
        db = (by["藍燈"] - by["紅燈"]).dropna()
        lv["藍燈比紅燈"] = {"月數": int(len(db)), "平均差": float(db.mean()), "P(藍燈較好)": fs.boot_p(db.to_numpy())}
        lv["藍燈轉多提醒成立"] = bool(lv["藍燈比紅燈"]["P(藍燈較好)"] >= 0.8)
    bull = L[L["color"].isin(["綠燈", "黃燈"])].groupby("date")["excess"].mean()
    bear = L[L["color"].isin(["紅燈", "藍燈"])].groupby("date")["excess"].mean()
    dd = (bull - bear).dropna()
    lv["多頭比空頭"] = {"月數": int(len(dd)), "平均差": float(dd.mean()), "P(多頭較好)": fs.boot_p(dd.to_numpy())}

    # ---------------- 上線：全部已確認資料重新訓練，產生今天的名單
    last = allx.index.max()
    live = fit(labeled[labeled["conf"] <= last])
    today = allx[allx.index == last].set_index("stock_id")
    today = today[today.index.isin(members.get(last, set()))]
    pt = predict(live, today)
    low, high = lists(pt, live)
    item = lambda s, k: {"stock_id": s, "name": names.get(s, ""), "p": float(pt.loc[s, k])}  # noqa: E731
    stocks = []
    for s_ in pt.index:
        info = latest.get(s_, {})
        stocks.append({"stock_id": s_, "name": names.get(s_, ""), "p_low": float(pt.loc[s_, "p_low"]),
                       "p_high": float(pt.loc[s_, "p_high"]), **info, "light": None})
    rebound = short_rebound(latest, pt.index, names, last)
    dm_file = Path("data/stock_direction_model.json")
    dm_check = json.loads(dm_file.read_text()).get("檢驗", {}) if dm_file.exists() else {}
    watch = [{"stock_id": s_, "name": names.get(s_, ""), "light": info.get("light"),
              **{k: v for k, v in info.items() if k not in ("short", "light")}} for s_, info in latest_watch.items()]
    charts = future_probs(stocks + watch, names)
    ai = ai_rank(stocks, last)
    # 燈號（使用者 2026-12-08 要求只說未來的機會；docs/preregistration/future_lights.md）：一個月後比現在高的機會和平常比。
    # 機會沒有歷史驗證（僅供參考）的不給燈號；跟著大盤燈號的 ETF 已經照大盤燈號（follow_market）
    light_base = json.loads(UD_CHECK.read_text()).get("平常上漲比例（2016–2020）") if UD_CHECK.exists() else None
    for x in stocks + watch:
        if x.get("light_from") == "TAIEX":
            continue
        p = x.get("prob") or {}
        base = p["up_base"] if p.get("up_by") == AI_BY else light_base
        x["light"] = stock_light(p.get("up"), base) if p.get("up_label") == "有歷史驗證" else None
        x["light_base"] = base if x["light"] else None
    if ai:
        light_base = ai["usual"]
    order = {k: i for i, k in enumerate(LIGHTS)}
    # 機會一樣時照核心 AI 的名次（中間幾組的機會弄平了，名次還是有先後）
    stocks.sort(key=lambda x: (order.get(x["light"], len(LIGHTS)), -((x.get("prob") or {}).get("up") or 0), (x.get("prob") or {}).get("up_rank") or 0))
    counts = {k: sum(x["light"] == k for x in stocks) for k in LIGHTS}
    for x in watch:  # 自選清單的 ETF：四種走勢只在一般股票上驗證過
        if x["stock_id"] in charts:
            charts[x["stock_id"]]["scenario_label"] = "僅供參考"
    # 所有個股的加權上漲比例（大盤燈號卡片的參考；docs/preregistration/breadth_turn_light.md：
    # 2012–2022 比大盤燈號好一點，2023 年後稍差，都沒通過及格標準；使用者 2026-12-02 選擇維持大盤燈號）
    ids_today = [x["stock_id"] for x in stocks]
    rc = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    to = pd.read_sql(f"SELECT stock_id, date, turnover FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids_today))}) "
                     "AND date >= ? AND date < ? ORDER BY date", rc,
                     params=[*ids_today, str((last - pd.Timedelta(days=150)).date()), str(last.date())])
    rc.close()
    wt = to.groupby("stock_id")["turnover"].apply(lambda v: v.astype(float).tail(60).mean())  # 過去 60 個交易日（不含當天）
    up = pd.Series({x["stock_id"]: float(x.get("state", 1) > 0) for x in stocks})
    wt = wt.reindex(up.index).dropna()
    breadth = {"weighted": float((wt * up[wt.index]).sum() / wt.sum()) if wt.sum() > 0 else None, "equal": float(up.mean()),
               "stocks": int(len(up)), "up_at": 0.55, "down_at": 0.45}
    out = {"as_of": str(last.date()), "horizon": H, "universe": int(len(pt)),
           "base": {"低檔區": float((labeled["pos"] <= 0.2).mean()), "高檔區": float((labeled["pos"] >= 0.8).mean())},
           "threshold": {"低檔": live["q90_low"], "高檔": live["q90_high"]},
           "low": [item(s, "p_low") for s in low], "high": [item(s, "p_high") for s in high], "validation": val,
           "stocks": stocks, "counts": counts, "light_validation": lv, "rebound": rebound,
           # 燈號的算法：一個月後比現在高的機會和平常比（平常的比例 light_base；future_lights.md）
           # 2026-12-22 起照核心 AI 的排名（ai_rank20）；排名沒有算出來時照線圖比對（future_up20）
           "light_rule": AI_RULE if ai else "future_up20", "light_base": light_base,
           "light_ai": {"rank_as_of": ai["as_of"], "n": len(ai["stocks"]), "from": AI_FROM, "tested": ai.get("light_tested")} if ai else None,
           # 過去 30 個交易日的燈號（每一天是那天說的機會換成的燈號；歷程卡與每檔線圖下方）
           "light_history": light_history(allx, stocks, watch, last),
           "breadth": breadth,
           # 平常的比例（個股方向模型的訓練期）：跑贏加權指數、一個月後比現在高
           "base": {"beat": dm_check.get("相對（跑贏大盤）", {}).get("訓練期比例"), "up": dm_check.get("絕對（會漲）", {}).get("訓練期比例")},
           "watch": watch}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    import shape_analog as sa
    cc = json.loads(CHART_CHECK.read_text()) if CHART_CHECK.exists() else {}
    bc = json.loads(BAND_CHECK.read_text()) if BAND_CHECK.exists() else {}
    r30, sc = cc.get("30 日範圍", {}), cc.get("四種走勢", {})
    CHART_OUT.write_text(json.dumps({
        "as_of": str(last.date()), "library": sa.library_info(),
        # 範圍（第 30 個交易日）與四種走勢機率的檢驗結果（docs/preregistration/chart_compare.md）
        "range_label": r30.get("判定", "僅供參考"),
        # 風險模型的灰色範圍（一般股票；每檔的 band_source 說是哪一種）：判定與 2021 起第 10、20、30 個交易日的涵蓋率
        "band_label": bc.get("判定", "僅供參考"),
        "band_check": {d: bc.get("各天", {}).get(d, {}).get("涵蓋率（2021 起）") for d in ("10", "20", "30")},
        "range_check": {"coverage": r30.get("1 涵蓋率（2021 起）"), "calibrated": r30.get("通過 1"), "better": r30.get("通過 2"),
                        "p_better": r30.get("2 區間分數（2021 起，兩邊都有的日子）", {}).get("P(形狀比對較好)")},
        "scenario_label": sc.get("判定", "僅供參考"),
        "scenario_check": {"calibrated": sc.get("校準 ±5 點"), "p_better": sc.get("P(比平常準)"), "base": sc.get("平常比例（2016–2020）"),
                           # 校正後預測和實際的最大差距（2021 起）、上線曲線可能給出的機率範圍
                           "max_gap": max((abs(a - b) for v in sc.get("校準（校正後，2021 起）", {}).values() for a, b, _ in v), default=None),
                           "ranges": {k: [min(v["y"]), max(v["y"])] for k, v in sc.get("curves", {}).items()}},
        # 虛線排序的檢驗（2021 起，前 10 名）：比全部股票平均多漲多少、真的漲（下跌排序：真的跌）的比例、全部股票的比例、
        # 比隨便挑好的機會（下跌排序是比平均少漲的機會）
        "sort_check": {k: {"ex": v.get("A 前 10 名平均超額"), "hit": v.get("描述：命中率 A"), "hit_all": v.get("描述：命中率 全部股票"),
                           "p_rand": v.get("描述：P(A 比隨便挑好)")}
                       for k, v in (json.loads(SORT_CHECK.read_text()).get("結果", {}) if SORT_CHECK.exists() else {}).items()},
        "stocks": charts}, ensure_ascii=False, separators=(",", ":")))

    # 預測對帳：成立的名單，機率 = 2021 起的命中率
    rows = []
    if val["低檔區名單"]["成立"]:
        rows += [(str(last.date()), KIND_LOW, s, H, val["低檔區名單"]["命中率"], base_beat) for s in low]
    if val["高檔區名單"]["成立"]:
        rows += [(str(last.date()), KIND_HIGH, s, H, 1 - val["高檔區名單"]["命中率"], base_beat) for s in high]
    if rebound.get("adopted"):  # 短期反彈名單（不花錢五項的第 4 項）：機率 = 2021 起的命中率
        rows += [(str(last.date()), KIND_REBOUND, x["stock_id"], 5, rebound["hit_rate"], rebound["base"]) for x in rebound["list"]]
    rows += chart_rows(str(last.date()), stocks, charts)  # 頁面上每檔股票的轉折、20 天與 30 天上漲、四種走勢的機會
    w = sqlite3.connect(s1.DB, timeout=120)
    if rows:
        pl.record_rows(w, rows)
    resolved = resolve_chart(w)
    # 每天的燈號記錄（docs/preregistration/live_review.md）：燈號是新規則的名稱（2026-12-08 起），state 照舊是趨勢
    # （1 上漲、−1 下跌；實際結果檢討的「趨勢（舊燈號）」和預測與實際對照用），沒有燈號的不記
    pl.record_lights(w, [(str(last.date()), x["stock_id"], x["light"], 1 if x.get("state", 1) > 0 else -1, None)
                         for x in stocks if x.get("light")])
    # 接下來 30 天每一天的機會（整條；之後「預測與實際對照」用，docs/preregistration/turn_30.md），從 12-04 的資料開始記
    if str(last.date()) >= TURN30_FROM:
        pl.record_curves(w, [(str(last.date()), x["stock_id"], json.dumps(x["prob"]["turn_curve"]))
                             for x in stocks if (x.get("prob") or {}).get("turn_curve")])
    w.close()

    print(f"檢驗 {val['期間'][0]}～{val['期間'][1]}，{val['月數']} 個月；選股範圍跑贏加權指數的平均比例 {base_beat:.0%}")
    for nm in ("低檔區名單", "高檔區名單"):
        r = val[nm]
        print(f"  {nm}：{r['筆數']} 筆（每月 {r['平均每月檔數']:.1f} 檔）、20 日超額 月平均 {r['平均 20 日超額（月平均）']:+.2%}"
              f"（每筆 {r['平均 20 日超額（每筆平均）']:+.2%}）、命中 {r['命中率']:.0%}、可行機率 {r['可行機率']:.0%}｜{'成立' if r['成立'] else '不成立'}")
    print("趨勢（舊燈號）的檢驗：" + json.dumps(lv, ensure_ascii=False))
    print("今天各燈號股數：" + json.dumps(counts, ensure_ascii=False))
    print(f"今天（{last.date()}，{len(pt)} 檔）低檔區：" + "、".join(f"{x['stock_id']} {x['name']} {x['p']:.0%}" for x in out["low"]))
    print(f"高檔區：" + "、".join(f"{x['stock_id']} {x['name']} {x['p']:.0%}" for x in out["high"]))
    n_chart = sum(r[1] == KIND_TURN for r in rows)
    print(f"預測對帳：記錄 {len(rows)} 筆（其中 {n_chart} 檔的轉折、20 天與 30 天上漲、四種走勢），到期對帳 {resolved} 筆")


if __name__ == "__main__":
    main()

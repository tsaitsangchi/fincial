"""上線後自動校正（docs/preregistration/live_calibration.md；使用者 2026-12-04 要求「讓系統照上線結果自動校正」）。

每天收盤後、產生頁面機率的步驟之前執行：用到期的預測對帳，看每一種機率上線以來是不是整體偏高或偏低。
三個條件都成立才調整：至少 10 塊到期、區塊重抽的 95% 範圍不含 0、用前 2/3 算出的調整在後 1/3 比較準。
調整 = 在 logit 加一個常數 a（上限 ±0.405，50% 附近最多 ±10 個百分點）。結果寫入 data/live_calibration.json。

產生機率的程式（ml/turning_points.py、ml/paper_trade.py、ml/stock_turning.py）用 load() 讀這份結果再調整；
讀不到或格式不對時一律不調整（頁面維持模型原本的數字）。規則（燈號、預警門檻）照原本的數字判斷。

用法：
  ml/.venv/bin/python ml/live_calibration.py              # 重算並寫入 data/live_calibration.json
  ml/.venv/bin/python ml/live_calibration.py --self-test  # 用假資料檢查算法（不讀資料庫、不寫檔）
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import sys
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DB = Path(os.environ.get("FINCIAL_DB", "data/fincial.db"))
OUT = Path("data/live_calibration.json")
RULE = "docs/preregistration/live_calibration.md"
MIN_BLOCKS = 10
BOOT = 2000
CAP = math.log(0.6 / 0.4)  # |a| 的上限：50% 附近最多 ±10 個百分點
EPS = 1e-4
DAYS_PER_YEAR = 245  # 台股一年約 245 個交易日（換算「大約哪一天」用）

SCEN_NAMES = ("一路漲", "先漲後跌", "先跌後漲", "一路跌")  # 同 ml/stock_turning.py
TURN5, TURN20, TURN30 = "個股 5 日內確認轉向（全部股票）", "個股 20 日內確認轉向（全部股票）", "個股 30 日內確認轉向（全部股票）"
UP20, UP30 = "個股 20 日後上漲（線圖比對，全部股票）", "個股 30 日後上漲（線圖比對，全部股票）"
# 2026-12-22 起頁面上的機會照核心 AI 的排名（docs/preregistration/stock_light_rank.md；和 Rust 的 stockturn/airank.rs 相同）
AI_UP20, AI_UP30 = "個股 20 日後上漲（核心 AI 的排名，全部股票）", "個股 30 日後上漲（核心 AI 的排名，全部股票）"


def scen_kind(name: str) -> str:
    return f"個股 30 日走勢：{name}（線圖比對，全部股票）"


def beat_kind(relative_name: str | None, h: str | int | None = None) -> str:
    """方向模型「跑贏」的種類名稱（和 ml/prediction_ledger.rows_for 相同）：一個月的照 relative_name，5／10 日的一律跑贏加權指數。"""
    if h is not None:
        return f"個股 {h} 日跑贏加權指數（全部股票）"
    rel = "跑贏加權指數" if "加權指數" in (relative_name or "") else "跑贏大盤"
    return f"個股{rel}（全部股票）"


# 校正的種類（預測對帳的 kind）→ 天數；None = 天數每天不同（到下次換股），取已記錄天數的中位數
KINDS: dict[str, int | None] = {
    TURN5: 5, TURN20: 20, TURN30: 30, UP20: 20, UP30: 30,
    **{scen_kind(n): 30 for n in SCEN_NAMES},
    beat_kind(None, 5): 5, beat_kind(None, 10): 10, beat_kind("跑贏加權指數"): None, beat_kind("跑贏大盤"): None,
    "大盤 10 日上漲": 10, "大盤 20 日上漲": 20,
    "大盤 10 日大漲 > 3%": 10, "大盤 10 日大跌 < −5%": 10,
    "大盤 20 日內漲 ≥ 8%": 20, "大盤 20 日內跌 ≥ 8%": 20,
    AI_UP20: 20, AI_UP30: 30,
}

# 這一天以前記的不拿來校正：訓練時把還沒滿 20 天的日子當成沒發生，記下的機會偏低，2026-12-22 修正（docs/preregistration/market_light_30d.md）
SINCE = {"大盤 20 日內漲 ≥ 8%": "2026-12-22", "大盤 20 日內跌 ≥ 8%": "2026-12-22"}


def logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(z, dtype=float)))


def shift(p, a) -> np.ndarray:
    """σ(logit(p) + a)，寫成勝算乘上 e^a：和原式相同，但 0% 和 100% 維持不變（不會被 EPS 截斷推高或拉低）。"""
    p, k = np.asarray(p, dtype=float), np.exp(np.asarray(a, dtype=float))
    return p * k / (p * k + (1 - p))  # 括號：p = 1 時分母剛好是 p·k，結果剛好 100%


def fit_a(z: np.ndarray, y: np.ndarray) -> float:
    """logit 上加的常數 a（最大概似，牛頓法）：調整後的平均預測 = 實際比例。全部發生或全部沒發生時停在 ±10。"""
    a = 0.0
    for _ in range(60):
        q = sigmoid(z + a)
        h = float((q * (1 - q)).sum())
        if h <= 1e-12:
            break
        step = float((q - y).sum()) / h
        a = float(np.clip(a - step, -10, 10))
        if abs(step) < 1e-10:
            break
    return a


def brier(p: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def judge(kind: str, g: pd.DataFrame, cal: np.ndarray, h: int | None, boot: int = BOOT) -> dict:
    """一種機率的判斷。g：這一種全部的紀錄（date、horizon、p_raw、outcome；未到期的 outcome 是 NaN）；cal：交易日曆（由舊到新）。"""
    if g.empty:
        return {"status": "no_data", "applied": False, "a": 0.0, "a_used": 0.0, "text": "還沒有紀錄"}
    h = int(h or max(1, round(float(np.median(g["horizon"])))))
    pos = lambda d: np.searchsorted(cal, np.asarray(d, dtype=str), side="right") - 1  # noqa: E731  不是交易日時用之前最近的交易日
    p0 = int(pos([g["date"].min()])[0])
    d = g.dropna(subset=["outcome"])
    blk = (pos(d["date"]) - p0) // h
    ub = np.unique(blk)
    out = {"horizon": h, "resolved": int(len(d)), "pending": int(len(g) - len(d)), "blocks": int(len(ub)), "need_blocks": MIN_BLOCKS,
           "a": 0.0, "a_used": 0.0, "applied": False}
    if len(d):
        out.update({"mean_p": float(d["p_raw"].mean()), "actual": float(d["outcome"].mean())})
    if len(ub) < MIN_BLOCKS:
        # 第 10 塊的第一天約在 p0 + 9h，再過 h 個交易日到期（個股多一天：隔天開盤進場）
        need = max(1, p0 + MIN_BLOCKS * h + 1 - (len(cal) - 1))
        when = date.today() + timedelta(days=round(need * 365 / DAYS_PER_YEAR))
        out.update({"status": "accumulating", "need_days": int(need), "ready_by": str(when),
                    "text": f"還在累積：已到期 {len(ub)} 段、要 {MIN_BLOCKS} 段（約再 {need} 個交易日，{when:%Y-%m} 前後）"})
        return out
    z, y = logit(d["p_raw"].to_numpy(float)), d["outcome"].to_numpy(float)
    a = fit_a(z, y)
    idx = {b: np.flatnonzero(blk == b) for b in ub}
    rng = np.random.default_rng(zlib.crc32(kind.encode()))
    boots = np.array([fit_a(z[ii], y[ii]) for ii in
                      (np.concatenate([idx[b] for b in rng.choice(ub, size=len(ub), replace=True)]) for _ in range(boot))])
    lo, hi = (float(v) for v in np.percentile(boots, [2.5, 97.5]))
    clear = lo > 0 or hi < 0
    order = np.sort(ub)
    tr = np.isin(blk, order[:math.ceil(len(order) * 2 / 3)])
    a_tr = fit_a(z[tr], y[tr])
    b_raw, b_adj = brier(sigmoid(z[~tr]), y[~tr]), brier(sigmoid(z[~tr] + a_tr), y[~tr])
    better = b_adj < b_raw
    applied = clear and better
    a_used = float(np.clip(a, -CAP, CAP)) if applied else 0.0
    capped = applied and abs(a) > CAP
    out.update({"a": a, "ci": [lo, hi], "clear": clear, "a_train": a_tr, "brier_test_raw": b_raw, "brier_test_adj": b_adj,
                "better": better, "applied": applied, "a_used": a_used, "capped": capped,
                "shift_points": float((sigmoid(a_used) - 0.5) * 100)})
    said = f"平均說 {out['mean_p']:.0%}、實際 {out['actual']:.0%}"
    if applied:
        out["status"] = "applied"
        out["text"] = (f"已調整：上線以來整體{'偏低' if a > 0 else '偏高'}（{said}），50% 附近{'調高' if a > 0 else '調低'}"
                       f"約 {abs(out['shift_points']):.0f} 個百分點" + ("（偏差超過上限，只調到上限，請看這張表）" if capped else ""))
    elif clear:
        out["status"] = "not_better"
        out["text"] = f"有偏差（{said}），但用前面的資料調、後面的沒有變準，不調整"
    else:
        out["status"] = "no_bias"
        out["text"] = f"沒有明顯偏差（{said}），不調整"
    return out


class Calibration:
    """產生機率的程式用：kind → a（只有「已調整」的種類）。沒有任何調整時 active 是 False，所有函式原樣回傳。"""

    def __init__(self, shifts: dict[str, float] | None = None):
        self.shifts = {k: float(v) for k, v in (shifts or {}).items() if v}

    @property
    def active(self) -> bool:
        return bool(self.shifts)

    def a(self, kind: str) -> float:
        return self.shifts.get(kind, 0.0)

    def adjust(self, kind: str, p: float | None) -> float | None:
        a = self.a(kind)
        if p is None or not a:
            return p
        return float(shift(p, a))

    def curve(self, values: list[float], knots: dict[int, str]) -> list[float] | None:
        """「接下來第 1–30 天以前確認轉向」整條：knots 的天數各用自己那一種的 a，第一個之前用第一個的、中間線性內插，
        調完保持越後面不會越小。都沒調整時回傳 None。"""
        a = {d: self.a(k) for d, k in knots.items()}
        if not any(a.values()):
            return None
        ds = sorted(a)
        ak = np.interp(np.arange(1, len(values) + 1), ds, [a[d] for d in ds])
        return [float(v) for v in np.maximum.accumulate(shift(values, ak))]

    def renorm(self, ps: list[float], kinds: list[str]) -> list[float] | None:
        """四種走勢：各自調整後重新加總成 100%。都沒調整時回傳 None。"""
        a = np.array([self.a(k) for k in kinds])
        if not a.any():
            return None
        q = shift(ps, a)
        return [float(v) for v in q / q.sum()]


def load(path: Path = OUT) -> Calibration:
    """讀今天的校正結果；檔案不存在、格式不對時不調整。"""
    try:
        d = json.loads(path.read_text())
        return Calibration({k: v.get("a_used", 0.0) for k, v in (d.get("kinds") or {}).items() if v.get("applied")})
    except Exception as e:  # noqa: BLE001  任何問題都不能讓產生頁面的步驟失敗
        if path.exists():
            print(f"（自動校正的結果讀不到，這次不調整：{e}）", file=sys.stderr)
        return Calibration()


def status(path: Path = OUT) -> dict:
    """頁面用的摘要（ml/prediction_ledger.summary 附在預測對帳裡）。"""
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return {}


def run(con) -> dict:
    has = con.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'prediction_log'").fetchone()
    cols = {r[1] for r in con.execute("PRAGMA table_info(prediction_log)")} if has else set()
    t = pd.DataFrame(columns=["date", "kind", "horizon", "p_raw", "outcome"])
    if has:
        raw = "COALESCE(p_raw, p)" if "p_raw" in cols else "p"
        t = pd.read_sql(f"SELECT date, kind, horizon, {raw} AS p_raw, outcome FROM prediction_log "
                        f"WHERE kind IN ({','.join('?' * len(KINDS))})", con, params=list(KINDS))
    cal = np.array([r[0] for r in con.execute("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' ORDER BY date")], dtype=str)
    kinds = {k: judge(k, t[(t["kind"] == k) & (t["date"] >= SINCE.get(k, ""))], cal, h) for k, h in KINDS.items()}
    return {"as_of": str(cal[-1]) if len(cal) else None, "run_on": str(date.today()), "rule": RULE, "min_blocks": MIN_BLOCKS,
            "cap_points": round(float((sigmoid(CAP) - 0.5) * 100)), "applied": [k for k, v in kinds.items() if v["applied"]],
            "kinds": kinds}


def self_test() -> None:
    """假資料：校準好的不調、偏高的調低、資料不夠的不判斷、偏太多的到上限；線和四種走勢的調法。"""
    rng = np.random.default_rng(7)
    cal = np.array([str(d.date()) for d in pd.bdate_range("2027-01-01", periods=400)], dtype=str)

    def fake(days: int, n: int, bias: float) -> pd.DataFrame:
        rows = []
        for i in range(days):
            p = rng.uniform(0.1, 0.9, n)
            common = rng.normal(0, 0.3)  # 同一天的股票一起受影響
            y = rng.uniform(size=n) < sigmoid(logit(p) + bias + common)
            rows += [(cal[i], 5, pi, float(yi)) for pi, yi in zip(p, y)]
        return pd.DataFrame(rows, columns=["date", "horizon", "p_raw", "outcome"])

    ok = judge("t1", fake(100, 60, 0.0), cal, 5, boot=300)
    hi = judge("t2", fake(100, 60, -0.4), cal, 5, boot=300)
    few = judge("t3", fake(30, 60, -0.4), cal, 5, boot=300)
    big = judge("t4", fake(100, 60, -1.5), cal, 5, boot=300)
    assert not ok["applied"], ok
    assert hi["applied"] and hi["a_used"] < 0, hi
    assert few["status"] == "accumulating" and not few["applied"], few
    assert big["applied"] and big["capped"] and abs(big["a_used"] - (-CAP)) < 1e-12, big
    c = Calibration({TURN5: -0.3, TURN30: 0.2})
    cur = list(np.linspace(0.02, 0.6, 30))
    adj = c.curve(cur, {5: TURN5, 20: TURN20, 30: TURN30})
    assert all(b >= a for a, b in zip(adj, adj[1:])), "越後面不會越小"
    assert abs(adj[4] - c.adjust(TURN5, cur[4])) < 1e-12 and abs(adj[29] - c.adjust(TURN30, cur[29])) < 1e-12
    assert Calibration().curve(cur, {5: TURN5}) is None and Calibration().adjust(TURN5, 0.3) == 0.3
    z = c.curve([0.0] * 10 + [0.01] * 20, {5: TURN5, 20: TURN20, 30: TURN30})
    assert z[:10] == [0.0] * 10 and c.adjust(TURN5, 0.0) == 0.0 and c.adjust(TURN30, 1.0) == 1.0, "0% 和 100% 不動"
    assert abs(c.adjust(TURN5, 0.3) - float(sigmoid(logit(0.3) - 0.3))) < 1e-12, "和原式相同"
    sc = [scen_kind(n) for n in SCEN_NAMES]
    r = Calibration({sc[0]: 0.3}).renorm([0.4, 0.2, 0.2, 0.2], sc)
    assert abs(sum(r) - 1) < 1e-12 and r[0] > 0.4
    print("自我檢查通過：", {k: (v["status"], round(v["a_used"], 3)) for k, v in (("校準好", ok), ("偏高", hi), ("資料不夠", few), ("偏太多", big))})


def main() -> None:
    if "--self-test" in sys.argv:
        self_test()
        return
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    try:
        res = run(con)
    finally:
        con.close()
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1))
    print(f"自動校正（{res['as_of']} 的資料；規則 {RULE}）：已調整 {len(res['applied'])} 種")
    for k, v in res["kinds"].items():
        print(f"- {k}：{v['text']}")


if __name__ == "__main__":
    main()

"""形狀比對（docs/preregistration/shape_analog.md 第二版通過的候選 B）：把最近 60 個交易日的走勢變成形狀，
在過去的例子裡找「離確認價位差不多遠、形狀最像」的 200 個（離確認價位的權重 ×10），看它們 20 個交易日內確認轉向的比例；
頁面上的「一個月內確認轉向的機會」= 這個比例和「隨機漫步碰到確認價位」的平均。
同樣 200 個例子 5 個交易日內確認轉向的比例，和 5 天的隨機漫步平均，就是「一週內確認轉向的機會」（docs/preregistration/turn_week.md）。
接下來 30 個交易日每一天以前確認轉向的機會也一樣（第 k 天：k 天的隨機漫步和這 200 個例子 k 天內確認轉向的比例平均；
docs/preregistration/turn_30.md），圖庫的 t30 記每個例子第幾天第一次確認轉向。

圖庫（每 5 個交易日一天、結果已知的例子）存在 data/shape_library.pkl，超過 30 天重建一次（約 1 分鐘）。
由 ml/stock_turning.py 每天呼叫；同一組最像的例子也用來畫比較圖與未來 30 個交易日的模擬走勢
（chart()，docs/preregistration/chart_compare.md）。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

sys.path.insert(0, "ml")
import shape_analog_check as sac  # noqa: E402

LIB = Path("data/shape_library.pkl")  # 以前 Python 自己建的圖庫（Rust 的圖庫沒有或太舊時才用）
# Rust 建的圖庫（每晚的 fincial shape-library，crates/app/src/shape.rs；使用者 2026-12-14「此系統以rust為主」）
RS_META, RS_BIN = Path("data/shape_library.json"), Path("data/shape_library.bin")
FEATS = [f"x{i}" for i in range(sac.LOOK // sac.STEP)] + ["trend", "gap"]
N_SHOW = 8  # 比較圖上畫出的最像例子（docs/preregistration/chart_compare.md）
QS = (0.10, 0.25, 0.50, 0.75, 0.90)
_CACHE: tuple | None = None


def shape_of(c: np.ndarray, sig: float, state: float, confirm: float) -> list[float] | None:
    """今天的形狀（和圖庫相同的算法）：c 是還原價格，confirm 是確認轉向的價位（同單位）。"""
    if len(c) <= sac.LOOK or not np.isfinite(sig) or sig <= 0 or not confirm:
        return None
    m = sig * np.sqrt(20)
    lc = np.log(c)
    k = len(c) - 1
    return list((lc[k - sac.LOOK:k:sac.STEP] - lc[k]) / m) + [3.0 * state, float(np.log(confirm / c[k]) / m)]


def rust_library(meta_path: Path = RS_META, bin_path: Path = RS_BIN):
    """Rust 建的圖庫：(圖庫日期, X, y, up, meta)，格式和以前存的一樣。沒有、或數字檔的大小不對是 None。"""
    if not (meta_path.exists() and bin_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    cols = meta["cols"]
    a = np.fromfile(bin_path, dtype="<f8")
    if a.size != meta["rows"] * len(cols):
        return None
    a = a.reshape(meta["rows"], len(cols))
    ix = {c: i for i, c in enumerate(cols)}
    m = {"sid": np.array(meta["sid"], dtype=str), "date": np.array(meta["date"], dtype=str),
         "fwd": a[:, [ix[f"f{j}"] for j in range(1, sac.FWD + 1)]].astype(np.float32),
         "y5": a[:, ix["y5"]].copy(), "t30": a[:, ix["t30"]].copy()}
    return pd.Timestamp(meta["built"]), a[:, [ix[f] for f in FEATS]], a[:, ix["y"]].copy(), a[:, ix["up20"]].copy(), m


def library() -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """圖庫：形狀、20 個交易日內有沒有確認轉向、20 個交易日後有沒有上漲，
    以及畫比較圖用的資料：哪一檔、哪一天、之後 20 個交易日每天的走勢（÷ 平常的漲跌幅度）。"""
    global _CACHE
    if _CACHE is not None:
        return _CACHE
    today = pd.Timestamp.today().normalize()
    rs = rust_library()
    if rs is not None and (today - rs[0]).days <= 30:
        _CACHE = rs[1:]
        return _CACHE
    print("形狀比對圖庫：沒有 Rust 建的圖庫（或超過 30 天），改用 Python 建；每晚的 fincial shape-library 要先跑", file=sys.stderr)
    if LIB.exists():
        saved = pd.read_pickle(LIB)
        if len(saved) == 5 and saved[4]["fwd"].shape[1] == sac.FWD and "y5" in saved[4] and (today - saved[0]).days <= 30:
            if "t30" not in saved[4]:  # 舊的圖庫補上「第幾天第一次確認轉向」，其他欄位不變（重建要等 30 天到期）
                saved[4]["t30"] = sac.turn_days(saved[4]["sid"], saved[4]["date"])
                pd.to_pickle(saved, LIB)
            _CACHE = saved[1:]
            return _CACHE
    df = sac.build()
    known = df[df["y"].notna() & df["up20"].notna()]
    X, y, up = known[FEATS].to_numpy(float), known["y"].to_numpy(float), known["up20"].to_numpy(float)
    # 之後第 1–30 個交易日的走勢；最近的例子第 21–30 天還沒發生，是 NaN。
    # y5：5 個交易日內有沒有確認轉向（一週內確認轉向的機會，docs/preregistration/turn_week.md）
    # t30：第幾個交易日第一次確認轉向（1–30，31 = 30 天內沒有，NaN = 還不知道；docs/preregistration/turn_30.md）
    meta = {"sid": known["sid"].to_numpy(str), "date": known["date"].dt.strftime("%Y-%m-%d").to_numpy(str),
            "fwd": known[[f"f{j}" for j in range(1, sac.FWD + 1)]].to_numpy(np.float32), "y5": known["y5"].to_numpy(float),
            "t30": known["t30"].to_numpy(float)}
    pd.to_pickle((today, X, y, up, meta), LIB)
    _CACHE = (X, y, up, meta)
    return _CACHE


def predict(shapes: list[list[float]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每個形狀：離確認價位差不多遠、形狀最像的 200 個過去例子裡，
    (20 個交易日內確認轉向的比例, 20 個交易日後上漲的比例——原始比例，要再用 chart_up_down 的曲線校正,
    這 200 個例子在圖庫裡的位置，由最像到最不像)。"""
    X, y, up, _ = library()
    w = np.ones(X.shape[1])
    w[FEATS.index("gap")] = sac.GAP_W  # 和檢驗相同的比對方式（第二版）
    _, ind = NearestNeighbors(n_neighbors=sac.K).fit(X * w).kneighbors(np.asarray(shapes, float) * w)
    return y[ind].mean(axis=1), up[ind].mean(axis=1), ind


def turn_curve(nearest: np.ndarray, walk: np.ndarray) -> np.ndarray:
    """接下來第 1–30 個交易日以前確認轉向的機會（docs/preregistration/turn_30.md 通過的 B）：
    第 k 天 =（k 天的隨機漫步 walk[k−1]，這 200 個例子 k 天內確認轉向的比例）的平均。
    第 5、20 天和頁面上一週、一個月的機會相同。最近的例子還不知道 20 天以後的結果，只在知道的天數內算；不會比前一天小。"""
    t = library()[3]["t30"][nearest]
    ks = np.arange(1, sac.T30 + 1)
    hit = t[:, None] <= ks[None, :]
    known = ~np.isnan(t)[:, None] | (ks[None, :] <= 20)  # 圖庫的例子 20 天的結果都已經知道
    share = np.where(known, hit, False).sum(axis=0) / np.maximum(known.sum(axis=0), 1)
    return np.maximum.accumulate((np.asarray(walk, float) + share) / 2)


def _sig5(v: float) -> float:
    return float(f"{v:.5g}")


def library_info() -> dict:
    """圖庫的大小（頁面說明用）。"""
    _, _, _, meta = library()
    return {"count": int(len(meta["sid"])), "stocks": int(len(set(meta["sid"]))), "from": str(min(meta["date"])), "to": str(max(meta["date"]))}


SCEN = ["一路漲", "先漲後跌", "先跌後漲", "一路跌"]  # 前 15、後 15 個交易日各自的漲跌（ml/chart_compare_check.py）
HALF = 15
APART = 20  # 自己過去的兩段至少相隔幾個交易日（避免同一段只差一兩天）


def own_segments(c: np.ndarray, sig: np.ndarray, th: np.ndarray, dates, today: list[float] | None) -> list[dict]:
    """這檔股票自己過去最像現在的兩段（比較圖上的兩條虛線，使用者要求；只是例子，不是預測）：
    最像的一段，以及之後結果相反（30 個交易日後漲／跌）、和它相隔至少 APART 個交易日的最像一段。
    比對方式和 predict 相同（形狀、趨勢、離確認價位 ×GAP_W）；只取和現在的 60 個交易日不重疊的段落（之後 30 個交易日都已知）。
    每段：日期、之後漲或跌、當時 30 個交易日的實際漲跌幅、四種走勢中的哪一種、
    走勢（÷ 當時平常的漲跌幅度；back 是第 −60、−57…−3、0 天，fwd 是第 1–30 天）、和現在的差距（越小越像）。"""
    n = len(c)
    ks = np.arange(sac.LOOK, n - sac.LOOK)  # k ≤ n − 1 − 60：不和現在的 60 個交易日重疊
    if today is None or len(ks) == 0:
        return []
    state, confirm = sac.tpc.track(c, th)
    lc = np.log(c)
    m = sig[ks] * np.sqrt(20)
    ok = np.isfinite(m) & (m > 0)
    ks, m = ks[ok], m[ok]
    if len(ks) == 0:
        return []
    off = np.arange(-sac.LOOK, 0, sac.STEP)  # 第 −60、−57…−3 天
    path = (lc[ks[:, None] + off[None, :]] - lc[ks][:, None]) / m[:, None]
    X = np.column_stack([path, 3.0 * state[ks], np.log(confirm[ks] / c[ks]) / m])
    w = np.ones(X.shape[1])
    w[-1] = sac.GAP_W
    dist = np.sqrt((((X - np.asarray(today, float)) * w) ** 2).sum(axis=1))
    up = c[ks + sac.FWD] > c[ks]
    order = np.argsort(dist, kind="stable")
    first = int(order[0])
    second = next((int(i) for i in order if up[i] != up[first] and abs(ks[i] - ks[first]) >= APART), None)
    out = []
    for i in [first] + ([second] if second is not None else []):
        k = int(ks[i])
        f = (lc[k + 1:k + 1 + sac.FWD] - lc[k]) / m[i]
        code = (0 if f[HALF - 1] > 0 else 2) + (0 if f[-1] - f[HALF - 1] > 0 else 1)
        out.append({"date": str(pd.Timestamp(dates[k]).date()), "up": bool(up[i]), "ret": float(c[k + sac.FWD] / c[k] - 1),
                    "scenario": SCEN[code], "back": [float(v) for v in path[i]] + [0.0], "fwd": [float(v) for v in f],
                    "dist": float(dist[i])})
    return sorted(out, key=lambda s: not s["up"])  # 漲的在前


def chart(latest: float, move20: float, close: list[float], start: str, nearest: np.ndarray, names: dict,
          curves: dict | None = None, sid: str | None = None, own: list[dict] | None = None,
          shape: list[float] | None = None) -> dict:
    """一檔股票的比較圖與模擬走勢（docs/preregistration/chart_compare.md）。價格都換算成這檔股票的還原股價：
    過去例子的走勢 ÷ 它當時平常的漲跌幅度 × 這檔股票現在平常的漲跌幅度。
    - close：這檔股票最近 61 個收盤（60 個交易日前到今天）。
    - band：最像的 200 個例子之後第 0–30 個交易日的百分位（200 種可能的走法）。
    - dash：band 的 25%、75% 另存一份，畫虛線用（2026-12-15 起；一般股票的 band 會換成風險模型的範圍，dash 不換）。
    - matches：最像的 8 個例子（30 天都已知；同一檔相隔不到 30 天的只取最像的一個），back 是第 −60、−57…−3、0 天，fwd 是第 1–30 天。
    - scenarios：四種走勢各占幾成（原始比例，用 curves 校正後調回 100%），以及每種走勢每天的中間值。
    - own：這檔股票自己過去最像的兩段（own_segments，之後漲的一段、跌的一段），同樣換算成現在的價格；
      as_close 是這一段和現在的差距有沒有在 200 個例子的範圍內（shape 是今天的形狀，用來算這個範圍；
      圖庫每 5 個交易日才取一天，所以不用「是不是同一天」來判斷），own_in_examples 是 200 個例子裡有幾個是這檔自己的。"""
    X, _, _, meta = library()

    def to_price(v) -> list[float]:
        return [_sig5(latest * np.exp(float(t) * move20)) for t in v]

    f = meta["fwd"][nearest].astype(float)
    qs = np.nanquantile(f, QS, axis=0)
    band = {f"q{round(q * 100)}": [_sig5(latest)] + to_price(b) for q, b in zip(QS, qs)}
    full = ~np.isnan(f).any(axis=1)
    shown, seen = [], []
    for i in nearest[full]:
        # 用 s_，不能用 sid：sid 是這檔股票自己（下面 own_in_examples 要用；2026-12-14 以前這裡蓋掉了 sid，
        # own_in_examples 數成最後一個例子那檔的；頁面和大腦都沒有用到這個數字）
        s_, day = str(meta["sid"][i]), pd.Timestamp(meta["date"][i])
        if any(s == s_ and abs((day - t).days) < 30 for s, t in seen):
            continue
        seen.append((s_, day))
        shown.append({"stock_id": s_, "name": names.get(s_, ""), "date": str(meta["date"][i]),
                      "back": to_price(list(X[i, :sac.LOOK // sac.STEP]) + [0.0]), "fwd": to_price(meta["fwd"][i])})
        if len(shown) == N_SHOW:
            break
    ff = f[full]
    code = np.where(ff[:, HALF - 1] > 0, 0, 2) + np.where(ff[:, -1] - ff[:, HALF - 1] > 0, 0, 1)
    raw = np.array([(code == s).mean() for s in range(4)])
    cal = raw.copy()
    if curves:
        cal = np.array([np.interp(raw[s], curves[SCEN[s]]["x"], curves[SCEN[s]]["y"]) for s in range(4)])
        cal = cal / cal.sum() if cal.sum() > 0 else raw
    scenarios = [{"name": SCEN[s], "p": float(cal[s]), "p_raw": float(raw[s]), "n": int((code == s).sum()),
                  "path": ([_sig5(latest)] + to_price(np.median(ff[code == s], axis=0))) if (code == s).any() else None}
                 for s in range(4)]
    lim = None  # 200 個例子裡最不像的一個和現在的差距（比對方式和 predict 相同）
    if shape is not None and len(nearest):
        w = np.ones(X.shape[1])
        w[FEATS.index("gap")] = sac.GAP_W
        lim = float(np.sqrt((((X[nearest] - np.asarray(shape, float)) * w) ** 2).sum(axis=1)).max())
    own_out = [{"date": s["date"], "up": s["up"], "ret": s["ret"], "scenario": s["scenario"],
                "back": to_price(s["back"]), "fwd": to_price(s["fwd"]),
                "as_close": None if lim is None else bool(s["dist"] <= lim)}
               for s in (own or [])]
    # 虛線（使用者 2026-12-15）：最像的 200 個之後第 0–30 天的 25%、75%（band 之後可能換成風險模型的，這份不換）
    dash = {"q25": band["q25"], "q75": band["q75"]}
    return {"start": start, "close": [_sig5(v) for v in close], "band": band, "dash": dash, "matches": shown, "scenarios": scenarios,
            "own": own_out, "own_in_examples": int((meta["sid"][nearest] == sid).sum()) if sid else 0}

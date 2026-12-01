"""Claude 歷史盲測：在每個歷史時間點只給匿名表格，由 Claude 選出做多／做空，事後才揭曉結果。

為什麼要匿名：Claude 的訓練資料包含真實的市場歷史；看到股票名稱與日期就等於知道答案。
所以每期的表格：股票代號換成隨機編號、不顯示日期、數值一律換成當天的百分位（0–99）。

步驟
  prepare：產生 data/blind/period_XX.txt（給 Claude 看的匿名表格）與 data/blind/secret/（對照表，決策完成前不看）；
           data/blind/manifest.json 記錄每張表格的 SHA-256（先 commit，證明表格在決策前固定）
  record ：讀入 data/blind/decisions.json（Claude 的決策與理由），檢查表格雜湊後存檔
  evaluate：揭曉、以股票期貨成本（價差 1 跳動、每月換股不需轉倉）計算，與 A2（只用模型分數）與 C1 比較

決策點：2023 年第一個交易日起每 10 個交易日（同策略 A），持有 10 個交易日；持有期間遇到期貨到期時加計轉倉成本。

用法：ml/.venv/bin/python ml/blind_test.py prepare|record|evaluate
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import futures_strategies as fs
import market_model as mm
import stock_model as s1

DIR = Path("data/blind")
SECRET = DIR / "secret"
MANIFEST = DIR / "manifest.json"
DECISIONS = DIR / "decisions.json"
RESULT = Path("data/blind_test_result.json")
START = pd.Timestamp("2023-01-01")
N_SIDE = 10
# 給 Claude 看的欄位（代碼 → 來源欄位、說明）
COLUMNS = {
    "g": ("score", "模型分數（GBDT，逐年 walk-forward；越高越看好未來 10 日超額報酬）"),
    "f": ("foreign_ratio_chg_60", "外資持股比例 60 日變化"),
    "r": ("rev_yoy", "月營收年增率"),
    "m": ("mom_12_1", "12-1 個月動能"),
    "s": ("ret_5", "過去 5 日報酬"),
    "v": ("pred_vol", "預測未來 20 日波動（風險模型）"),
    "b": ("bp", "淨值股價比（越高越便宜）"),
    "a": ("accruals_ttm", "應計項目（越高盈餘品質越差）"),
}


HOLD = 10


def decision_dates(dates: np.ndarray) -> list[pd.Timestamp]:
    """2023 年第一個交易日起每 10 個交易日（同策略 A）。"""
    later = [pd.Timestamp(d) for d in dates if d >= START]
    return later[::HOLD]


def load():
    raw, feats = s1.load_panel()
    # 一定經過版本檢查：快取和目前的面板不符時重新計算，避免不同版本的分數混用（2026-12-01 C1 79% vs 98% 的原因）
    scores = fs.load_scores(s1.prepare(raw, feats), feats)
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    pv = pd.read_sql("SELECT date, id AS stock_id, value AS pred_vol FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' "
                     "AND scope = 'stock' AND metric = 'pred_vol_20'", con)
    con.close()
    pv["date"] = pd.to_datetime(pv["date"])
    return raw, scores, pv


def prepare() -> None:
    raw, scores, pv = load()
    dates = np.array(sorted(raw["date"].unique()))
    m, _, _ = mm.load(mm.DB, 1)
    vol_pct = m["twii_vol_20"].rolling(1250, min_periods=250).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    ret20 = m["twii_vol_20"] * 0  # 佔位，下面用指數 20 日報酬
    tri = mm.load(mm.DB, 20)[0]
    ret20 = tri.get("twii_ret_20", ret20)
    ret_pct = ret20.rolling(1250, min_periods=250).apply(lambda x: (x[:-1] < x[-1]).mean(), raw=True)
    DIR.mkdir(parents=True, exist_ok=True)
    SECRET.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261130)
    manifest = {}
    ddates = decision_dates(dates)
    idx = {d: i for i, d in enumerate(dates)}
    for k, d in enumerate(ddates):
        hold = HOLD
        if idx[d] + 1 + hold >= len(dates):
            continue  # 結果尚未實現
        day = raw[raw["date"] == d][["stock_id", *[c for c, _ in COLUMNS.values() if c not in ("score", "pred_vol")]]].copy()
        sc = scores[scores["date"] == d].set_index("stock_id")["score"]
        day["score"] = day["stock_id"].map(sc)
        day["pred_vol"] = day["stock_id"].map(pv[pv["date"] == d].set_index("stock_id")["pred_vol"])
        day = day.dropna(subset=["score"])
        codes = rng.permutation(len(day)) + 100
        day["code"] = [f"S{c}" for c in codes]
        table = pd.DataFrame({"code": day["code"]})
        for short, (col, _) in COLUMNS.items():
            table[short] = (day[col].rank(pct=True) * 99).round().astype("Int64")
        table = table.sort_values("code")
        vp, rp = vol_pct.get(d, np.nan), ret_pct.get(d, np.nan)
        name = f"period_{k + 1:02d}"
        lines = [f"# {name}｜大盤：波動位於過去 5 年的 {vp:.0%} 百分位；20 日報酬位於 {rp:.0%} 百分位｜持有 {hold} 個交易日",
                 "欄位：" + "、".join(f"{s}={desc}" for s, (_, desc) in COLUMNS.items()) + "（皆為當天選股範圍內百分位 0–99，缺值為 -）",
                 "code " + " ".join(COLUMNS)]
        for _, r in table.iterrows():
            lines.append(r["code"] + " " + " ".join("-" if pd.isna(r[c]) else f"{int(r[c]):02d}" for c in COLUMNS))
        text = "\n".join(lines) + "\n"
        (DIR / f"{name}.txt").write_text(text)
        (SECRET / f"{name}.json").write_text(json.dumps({"date": str(d.date()), "hold": int(hold),
                                                         "map": dict(zip(day["code"], day["stock_id"]))}))
        manifest[name] = hashlib.sha256(text.encode()).hexdigest()
    MANIFEST.write_text(json.dumps(manifest, indent=1))
    print(f"已產生 {len(manifest)} 期匿名表格：{DIR}/period_XX.txt；雜湊：{MANIFEST}")


def record() -> None:
    manifest = json.loads(MANIFEST.read_text())
    dec = json.loads(DECISIONS.read_text())
    for name, d in dec.items():
        text = (DIR / f"{name}.txt").read_text()
        assert hashlib.sha256(text.encode()).hexdigest() == manifest[name], f"{name} 表格被改過"
        codes = set(text.split()) & {c for c in text.split() if c.startswith("S")}
        assert len(d["long"]) == N_SIDE and len(d["short"]) == N_SIDE, f"{name} 需各 {N_SIDE} 檔"
        assert set(d["long"]) <= codes and set(d["short"]) <= codes and not set(d["long"]) & set(d["short"]), f"{name} 代號錯誤"
    print(f"決策檢查通過：{len(dec)} 期")


def evaluate() -> None:
    raw, scores, pv = load()
    dec = json.loads(DECISIONS.read_text())
    mk = fs.Market(raw, {})
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    ids = sorted(raw["stock_id"].unique())
    px = pd.read_sql(f"SELECT date, stock_id, close FROM daily_bars WHERE stock_id IN ({','.join('?' * len(ids))}) AND date >= '2022-12-01'", con, params=ids)
    con.close()
    px["date"] = pd.to_datetime(px["date"])
    mk.prices = dict(zip(zip(px["date"], px["stock_id"]), px["close"]))
    idx = {d: i for i, d in enumerate(mk.dates)}
    rows = []
    prev = {k: {"long": set(), "short": set()} for k in ("Claude", "A", "C1")}
    for name in sorted(dec):
        secret = json.loads((SECRET / f"{name}.json").read_text())
        d, hold, cmap = pd.Timestamp(secret["date"]), secret["hold"], secret["map"]
        i = idx[d]
        day = raw[raw["date"] == d].set_index("stock_id")
        sc = scores[scores["date"] == d].set_index("stock_id")["score"]
        universe = [s for s in cmap.values()]
        # A：只用模型分數
        g = sc.reindex(universe).dropna().sort_values()
        picks = {"Claude": ([cmap[c] for c in dec[name]["long"]], [cmap[c] for c in dec[name]["short"]]),
                 "A": (g.index[-N_SIDE:][::-1].tolist(), g.index[:N_SIDE].tolist())}
        # C1：排名加權（與紙上交易 C1 相同的權重，不含波動過濾以外的調整）
        x = pd.DataFrame({"score": sc.reindex(universe)})
        for f in ("foreign_ratio_chg_60", "foreign_ratio", "rev_yoy", "accruals_ttm"):
            x[f] = day[f].reindex(universe) if f in day else np.nan
        x["pred_vol"] = pv[pv["date"] == d].set_index("stock_id")["pred_vol"].reindex(universe)
        x = x[~(x["pred_vol"] >= 0.8)]
        comp = sum(w * (x[f].rank(pct=True).fillna(0.5) if w > 0 else (1 - x[f].rank(pct=True).fillna(0.5))) * (1 if w > 0 else -1) * (1 if w > 0 else -1)
                   for f, w in {"score": 0.5, "foreign_ratio_chg_60": 0.2, "foreign_ratio": 0.1, "rev_yoy": 0.1}.items())
        comp = comp + 0.1 * (1 - x["accruals_ttm"].rank(pct=True).fillna(0.5))
        comp = comp.sort_values()
        picks["C1"] = (comp.index[-N_SIDE:][::-1].tolist(), comp.index[:N_SIDE].tolist())
        row = {"period": name, "date": str(d.date())}
        for k, (L, S) in picks.items():
            rolls = mk.rolls(i, hold)
            gl, cl, _, prev[k]["long"] = fs.side(mk, L, i, hold, prev[k]["long"], None, 1, False, rolls)
            gs, cs, _, prev[k]["short"] = fs.side(mk, S, i, hold, prev[k]["short"], None, 1, False, rolls)
            row[k] = float((gl - cl) + (-gs - cs))
            row[f"{k}_long"] = float(gl - cl)
            row[f"{k}_short"] = float(-gs - cs)
        rows.append(row)
    t = pd.DataFrame(rows)
    out = {"periods": rows}
    print(f"== 盲測結果（{len(t)} 期，每 10 日換股，股票期貨成本：價差 1 跳動、轉倉價差單）")
    for k in ("Claude", "A", "C1"):
        x = t[k].to_numpy()
        out[k] = {"每期平均": float(x.mean()), "年化": float(x.mean() * 252 / HOLD), "勝率": float((x > 0).mean()), "可行機率": fs.boot_p(x),
                  "做多每期": float(t[f"{k}_long"].mean()), "做空每期": float(t[f"{k}_short"].mean())}
        print(f"  {k:<7}：每期 {x.mean():+.2%}（年化 {x.mean() * 252 / HOLD:+.1%}）、勝率 {(x > 0).mean():.0%}、可行機率 {out[k]['可行機率']:.0%}"
              f"｜多方 {t[f'{k}_long'].mean():+.2%}、空方 {t[f'{k}_short'].mean():+.2%}")
    diff = (t["Claude"] - t["A"]).to_numpy()
    out["Claude 優於 A 的機率"] = fs.boot_p(diff)
    print(f"  Claude 比只用模型分數（A）好的機率：{out['Claude 優於 A 的機率']:.0%}（每期差 {diff.mean():+.2%}）")
    RESULT.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    print(f"已寫入 {RESULT}")


if __name__ == "__main__":
    {"prepare": prepare, "record": record, "evaluate": evaluate}[sys.argv[1]]()

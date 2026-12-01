"""股票期貨可行性檢查：選股範圍內有多少股票有期貨、流動性與交易成本。

動機：第一輪個股排名訊號的毛報酬差約每年 +17–20%，但現股的交易成本（手續費 + 0.3%
證交稅）約每年 24%。股票期貨的交易稅只有十萬分之二，而且可以直接放空。

做法（只做描述，不挑選模型）
1. TaiwanFutOptDailyInfo（1 次請求）：找出股票期貨，依名稱對應到股票代號。
2. 最新一期選股範圍內有期貨的股票，各抓最近約一個月的期貨日成交（每檔 1 次請求），
   統計近月合約的日均成交口數、成交金額（每口 2,000 股）、未平倉口數。
3. 一次來回的成本估計：交易稅 0.002% × 2、手續費每口每邊 50 元、滑價 1 個升降單位
   （日資料沒有買賣價差，這是保守的假設）。與現股一次來回 0.585% 比較。
4. 粗估：以第一輪 GBDT 的換股率（做多、做空各約 64% / 10 日），換成期貨後每年的交易成本。

結果寫入 data/stock_futures_check.json；需要 FINMIND_TOKEN 環境變數。
用法：ml/.venv/bin/python ml/stock_futures_check.py
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DB = Path(os.environ.get("FINCIAL_DB", "data/fincial.db"))
OUT = Path("data/stock_futures_check.json")
API = "https://api.finmindtrade.com/api/v4/data"
SHARES_PER_CONTRACT = 2000
TAX = 0.00002
FEE_PER_CONTRACT = 50.0
STOCK_ROUND_TRIP = 0.001425 * 2 + 0.003
ROUND1_TURNOVER = 0.64  # 第一輪 GBDT：每 10 日換掉的比例（做多、做空各一）
PERIODS_PER_YEAR = 252 / 10


def fetch(dataset: str, **params) -> list[dict]:
    token = os.environ.get("FINMIND_TOKEN", "")
    query = urllib.parse.urlencode({"dataset": dataset, **params})
    for attempt in range(30):
        # Python 預設的 User-Agent（Python-urllib）會被擋（HTTP 403），改用一般的用戶端名稱
        headers = {"User-Agent": "fincial/0.1"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(f"{API}?{query}", headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                body = json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 402:
                print("  額度已用完，10 分鐘後重試…", flush=True)
                time.sleep(600)
                continue
            raise
        if body.get("status") == 402:
            print("  額度已用完，10 分鐘後重試…", flush=True)
            time.sleep(600)
            continue
        if body.get("status") != 200:
            raise RuntimeError(f"{dataset}: {body.get('msg')}")
        return body.get("data", [])
    raise RuntimeError("額度一直沒有恢復")


def tick(price: float) -> float:
    return 0.01 if price < 10 else 0.05 if price < 50 else 0.1 if price < 100 else 0.5 if price < 500 else 1.0 if price < 1000 else 5.0


def main() -> None:
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    names = dict(con.execute("SELECT name, stock_id FROM securities").fetchall())
    latest = con.execute("SELECT MAX(rebalance_date) FROM universe").fetchone()[0]
    universe = [r[0] for r in con.execute("SELECT stock_id FROM universe WHERE rebalance_date = ? AND rank IS NOT NULL ORDER BY rank", (latest,))]
    con.close()

    info = fetch("TaiwanFutOptDailyInfo")
    print(f"期貨選擇權總覽 {len(info)} 筆；欄位 {sorted(info[0]) if info else []}")
    futures = {}
    for x in info:
        # 型別欄是資料集名稱（TaiwanFuturesDaily）；標準股票期貨代號為兩個字母 + F（例如 CDF 台積電期貨），
        # 同名的 CD1、CD2 是除權息後的調整契約，「小型」是 100 股的契約，都另計
        code = str(x.get("code", ""))
        if str(x.get("type", "")) != "TaiwanFuturesDaily" or len(code) != 3 or not code.endswith("F"):
            continue
        raw = str(x.get("name", ""))
        if "小型" in raw or not raw.endswith("期貨"):
            continue
        nm = raw.removesuffix("期貨").strip()
        sid = names.get(nm)
        if sid:
            futures[sid] = x["code"]
    all_futures = sorted(futures)  # 所有有標準股票期貨的股票（不限選股範圍）
    in_universe = [s for s in universe if s in futures]
    print(f"可對應到股票的股票期貨 {len(futures)} 檔；最新選股範圍 {len(universe)} 檔中有期貨的 {len(in_universe)} 檔")

    end = date.today()
    start = end - timedelta(days=35)
    rows = []
    for i, sid in enumerate(in_universe, 1):
        data = fetch("TaiwanFuturesDaily", data_id=futures[sid], start_date=str(start), end_date=str(end))
        df = pd.DataFrame(data)
        if df.empty:
            continue
        df = df[(df.get("trading_session", "position") == "position") & df["contract_date"].astype(str).str.fullmatch(r"\d{6}")]
        if df.empty:
            continue
        near = df.loc[df.groupby("date")["contract_date"].transform("min") == df["contract_date"]]
        close = near["close"].replace(0, pd.NA).dropna()
        px = float(close.iloc[-1]) if len(close) else float("nan")
        vol = float(near["volume"].mean())
        notional = vol * px * SHARES_PER_CONTRACT
        round_trip = 2 * TAX + 2 * FEE_PER_CONTRACT / (px * SHARES_PER_CONTRACT) + tick(px) / px
        rows.append({"stock_id": sid, "code": futures[sid], "價格": px, "近月日均口數": vol, "日均成交金額(百萬)": notional / 1e6,
                     "未平倉口數": float(near.groupby("date")["open_interest"].sum().mean()), "一次來回成本": round_trip})
        print(f"  [{i}/{len(in_universe)}] {sid} {futures[sid]}：日均 {vol:,.0f} 口、{notional / 1e6:,.0f} 百萬元、成本 {round_trip:.3%}", flush=True)

    t = pd.DataFrame(rows).sort_values("日均成交金額(百萬)", ascending=False)
    liquid = t[t["日均成交金額(百萬)"] >= 50]
    print(f"\n日均成交金額 ≥ 5,000 萬元的股票期貨：{len(liquid)} 檔（共 {len(t)} 檔有資料）")
    print(f"一次來回成本中位數：期貨 {t['一次來回成本'].median():.3%}（流動性足夠者 {liquid['一次來回成本'].median():.3%}）；現股 {STOCK_ROUND_TRIP:.3%}")
    for label, cost in (("現股", STOCK_ROUND_TRIP), ("股票期貨（中位數）", float(liquid["一次來回成本"].median()) if len(liquid) else float("nan"))):
        yearly = PERIODS_PER_YEAR * 2 * ROUND1_TURNOVER * cost
        print(f"  以第一輪換股率估算，{label}每年交易成本約 {yearly:.1%}（第一輪毛報酬差約 +17.5%/年）")
    OUT.write_text(json.dumps({"run_at": str(date.today()), "universe": len(universe), "with_futures": len(in_universe),
                               "all_futures": all_futures, "rows": t.to_dict(orient="records")}, ensure_ascii=False, indent=1))
    print(f"\n已寫入 {OUT}")
    pd.set_option("display.width", 200)
    print(t.head(25).to_string(index=False, float_format=lambda v: f"{v:,.3f}" if v < 1 else f"{v:,.0f}"))


if __name__ == "__main__":
    main()

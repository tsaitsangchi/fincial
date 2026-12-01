"""各股票期貨開始交易的日期：讓歷史檢驗只用「換股日當時已有股票期貨」的股票，減少倖存者偏差。

做法（免費額度，每檔最多 2 次請求）：
1. TaiwanFutOptDailyInfo 找出標準股票期貨（同 ml/stock_futures_check.py 的對應方式）。
2. 每檔先查 2015-01-01～2015-01-20：有成交資料就記為「2015 前已上市」。
3. 沒有的話查 2015-01-01～今天，取第一個有資料的日期。

限制：TaiwanFutOptDailyInfo 只列出現在仍掛牌的契約，已下市的股票期貨查不到，所以仍有部分倖存者偏差。
結果寫入 data/futures_listing.json：{stock_id: {"code", "first_date"}}；需要 FINMIND_TOKEN 環境變數。
用法：ml/.venv/bin/python ml/futures_listing.py
"""

import json
import sqlite3
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, "ml")
import stock_futures_check as sfc  # noqa: E402

OUT = Path("data/futures_listing.json")
EARLY = "2015-01-01"


def main() -> None:
    con = sqlite3.connect(f"file:{sfc.DB}?mode=ro", uri=True)
    names = dict(con.execute("SELECT name, stock_id FROM securities").fetchall())
    con.close()
    codes = {}
    for x in sfc.fetch("TaiwanFutOptDailyInfo"):
        code, raw = str(x.get("code", "")), str(x.get("name", ""))
        if x.get("type") != "TaiwanFuturesDaily" or len(code) != 3 or not code.endswith("F"):
            continue
        if "小型" in raw or not raw.endswith("期貨"):
            continue
        sid = names.get(raw.removesuffix("期貨").strip())
        if sid:
            codes[sid] = code
    done = json.loads(OUT.read_text()) if OUT.exists() else {}  # 可中斷後續跑
    todo = [s for s in sorted(codes) if s not in done]
    print(f"股票期貨 {len(codes)} 檔，尚需查詢 {len(todo)} 檔", flush=True)
    for k, sid in enumerate(todo, 1):
        code = codes[sid]
        first = None
        if sfc.fetch("TaiwanFuturesDaily", data_id=code, start_date=EARLY, end_date="2015-01-20"):
            first = "before-2015"
        else:
            rows = sfc.fetch("TaiwanFuturesDaily", data_id=code, start_date=EARLY, end_date=str(date.today()))
            ds = sorted(r["date"] for r in rows if r.get("volume", 0) or r.get("close", 0))
            first = ds[0] if ds else None
        done[sid] = {"code": code, "first_date": first}
        print(f"  [{k}/{len(todo)}] {sid} {code}：{first}", flush=True)
        if k % 20 == 0:
            OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1))
    OUT.write_text(json.dumps(done, ensure_ascii=False, indent=1))
    n_early = sum(v["first_date"] == "before-2015" for v in done.values())
    print(f"已寫入 {OUT}：{len(done)} 檔，2015 前已上市 {n_early} 檔")


if __name__ == "__main__":
    main()

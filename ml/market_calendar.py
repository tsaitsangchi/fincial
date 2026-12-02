"""台股休市日：證交所公布的開休市日期（今年與明年）＋ 過去實際沒有交易的平日（含颱風假等臨時休市）。

寫入 data/market_holidays.json，給每日更新的健康檢查、漏跑補跑（Rust）與紙上交易的換股日、持有天數（Python）使用；
沒有這個檔案時，各處退回「平日都是交易日」的估計。

- 證交所：https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?date=YYYY0101&response=json（免費、不需要帳號）
  名稱含「開始交易」「最後交易」的是照常交易的日子；其餘的平日（放假、市場無交易僅辦理結算交割）都算休市。
- 過去：加權指數日 K 從最早一天到最新一天之間，沒有資料的平日（颱風假無法事先知道，只能事後補上）。

用法：ml/.venv/bin/python ml/market_calendar.py
"""

from __future__ import annotations

import json
import sqlite3
import sys
import urllib.request
from pathlib import Path

import pandas as pd

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402

OUT = Path("data/market_holidays.json")
URL = "https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?date={year}0101&response=json"
UA = {"User-Agent": "fincial/0.1"}
PAST_FROM = "2015-01-01"


def holidays() -> list[str]:
    """休市的平日（YYYY-MM-DD）；沒有檔案時回傳空串列（退回平日估計）。給 numpy busday 系列的 holidays 參數用。"""
    if not OUT.exists():
        return []
    return json.loads(OUT.read_text()).get("holidays", [])


def fetch(year: int) -> dict[str, str]:
    req = urllib.request.Request(URL.format(year=year), headers=UA)
    with urllib.request.urlopen(req, timeout=30) as r:
        d = json.loads(r.read().decode("utf-8"))
    if d.get("stat") != "ok":
        raise RuntimeError(f"{year} 年休市日讀取失敗：{d.get('stat')}")
    out = {}
    for row in d.get("data", []):
        day, name = row[0], row[1]
        if pd.Timestamp(day).weekday() >= 5 or "開始交易" in name or "最後交易" in name:
            continue
        out[day] = name
    return out


def main() -> None:
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    scheduled = dict(prev.get("scheduled", {}))
    this_year = pd.Timestamp.now(tz="Asia/Taipei").year
    for year in (this_year, this_year + 1):
        try:
            got = fetch(year)
        except Exception as e:  # noqa: BLE001  網路失敗時沿用上次的資料
            print(f"{year} 年：{e}（沿用上次的資料）")
            continue
        if got and min(got)[:4] == str(year):  # 還沒公布的年份會回傳別年的表，不採用
            scheduled = {k: v for k, v in scheduled.items() if not k.startswith(str(year))} | got
            print(f"{year} 年：{len(got)} 個休市的平日")
        else:
            print(f"{year} 年：證交所還沒公布")
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    traded = {r[0] for r in con.execute("SELECT date FROM daily_bars WHERE stock_id = 'TAIEX' AND date >= ?", (PAST_FROM,))}
    con.close()
    first, last = min(traded), max(traded)
    past = {str(d.date()): "沒有交易" for d in pd.bdate_range(first, last) if str(d.date()) not in traded}
    days = sorted(set(past) | {d for d in scheduled if d > last})
    OUT.write_text(json.dumps({"updated": str(pd.Timestamp.now(tz="Asia/Taipei").date()), "data_through": last,
                               "holidays": days, "scheduled": dict(sorted(scheduled.items()))}, ensure_ascii=False, indent=1))
    upcoming = [f"{d} {scheduled.get(d, '')}" for d in days if d > last][:8]
    print(f"已寫入 {OUT}：過去 {len(past)} 天、之後 {len([d for d in days if d > last])} 天；接下來：" + "、".join(upcoming))


if __name__ == "__main__":
    main()

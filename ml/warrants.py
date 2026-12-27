"""權證組合：每天找出「可行機率」最高的同一標的認購＋認售組合（跨式／勒式），寫入 data/warrants_top.json。

資料（證交所官方，免費）
- 權證條件：證交所 t187ap37_L（上市）與櫃買中心 mopsfin_t187ap37_O（上櫃）權證基本資料：類型、履約價、行使比例、最後交易日、標的
- 報價：mis.twse.com.tw（最佳一檔買價／賣價；每次最多 50 檔，每次間隔 2 秒）
- 清單用的收盤資料：證交所每日收盤行情（上市權證的買賣價、成交、收盤價，和上市股票的收盤價）、櫃買中心權證收盤行情日報表（成交、收盤價）
  與上櫃收盤行情 tpex_mainboard_daily_close_quotes（上櫃權證的最後買價、賣價，和上櫃股票的收盤價；2026-12-15 起，取代一檔一檔查即時報價）

機率怎麼算（權證沒有免費的歷史報價，無法直接回測，所以是模型推算）
- 標的未來 H（15）個交易日的漲跌：歷史上風險模型預測波動與標的目前預測波動相近（±5 個百分點）的所有個股日（2015 起，walk-forward），
  之後 H 個交易日的含息報酬；平均報酬調成 0（不押方向，只看波動）。風險模型的波動預測可行機率 100%（docs/FEASIBILITY.md）。
- 權證價值：Black-Scholes；買在目前賣價，H 個交易日後賣在「依目前買價反推的隱含波動率」算出的價格（發行商隱含波動率不變的假設）。
- 持有天數：2026-12-04 起 15 個交易日（使用者要求，原本 20）；之前記下的紙上交易照各自記下的天數結算。
- 成本：不計手續費；扣賣出交易稅 0.1%，並以賣價買進、買價賣出。
- 獲利機率 = 單次交易賺錢的比例；平均報酬 = 每次的平均；可行機率 = 依月份分組 bootstrap 的 P(平均報酬 > 0)。

篩選：一般型（含掛牌當天就重設履約價的重設型）、標的在選股範圍內、距最後交易日 ≥ 40 天、價內外 ±25% 以內、有買價也有賣價、價差 ≤ 5%、
當天成交 ≥ 10 張、最佳買賣價各掛 ≥ 10 張。
標的：照官方給的股票代號對（上市看證交所每日收盤行情，上櫃看櫃買中心的權證發行資料），沒有代號的才用名稱。
每檔股票（選股範圍內和比較圖上的）還在交易的全部權證、第一個不符合的條件，寫入 data/warrants_by_stock.json（使用者 2026-12-03 要求）。
2026-12-15 起其他標的（上市櫃股票、ETF、臺股指數）的權證也全部列出（使用者要求「重新查詢完整的權証資料，好像很多權証都不存在」）：
只列出、不抓即時報價、不算機率（list_only）；資料日期那天官方收盤資料還沒有的（剛發行、還沒開始交易）標成「還沒開始交易」（mark_listing）。
組合：同一標的的認購＋認售（跨式／勒式，張數比讓 Delta 中性：股價小幅變動時兩邊盈虧互抵）；每檔標的取最好的一組，依可行機率、再依平均報酬排序，取前 10。
方向型（2026-12-09 起，使用者要求「改照方向機率」）：和操作建議的做多、做空名單同樣的挑法——紅色系燈號的股票裡一個月後上漲的機會
最高的買認購、綠色系燈號的股票裡一個月後下跌的機會最高的買認售，各前 10 檔；見 directional()。
2026-12-04 到 12-08 照虛線（這檔自己過去最像的一段）第 15 天排，虛線是過去的例子，檢驗過猜不出方向，所以不再用。

用法：ml/.venv/bin/python ml/warrants.py

2026-12-15 起每晚改跑 Rust 版 `fincial warrants`（crates/app/src/warrantjob；和這個檔用同一份資料、同一天連線抓的資料逐欄比對過，
docs/RUST_MIGRATION.md）；這個檔留作備案（Rust 失敗時每晚改跑它）。改這裡的算法時，Rust 版也要一起改。
"""

from __future__ import annotations

import json
import math
import sqlite3
import sys
import time
import urllib.request
import zlib
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

sys.path.insert(0, "ml")
import futures_strategies as fs  # noqa: E402
import stock_model as s1  # noqa: E402
from returns import Returns  # noqa: E402

OUT = Path("data/warrants_top.json")
# 權證基本資料：上市（證交所）與上櫃（櫃買中心），欄位相同；ex 是即時報價的市場前綴
BASIC = {"tse": "https://openapi.twse.com.tw/v1/opendata/t187ap37_L", "otc": "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap37_O"}
MIS = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp?json=1&delay=0&ex_ch="
UA = {"User-Agent": "fincial/0.1"}
# 持有交易日數：使用者 2026-12-04 要求從 20 改成 15（和方向型名單看的虛線第 15 天相同）。
# 紙上交易每筆記下自己的天數（hold_days），之前用 20 天進場的照 20 天結算
H = 15
R = 0.015
# 不計手續費（使用者決定：方向對比較重要，手續費依券商折扣而定）；仍扣賣出交易稅，並以賣價買進、買價賣出（買賣價差）
FEE, TAX = 0.0, 0.001
MIN_DAYS, MAX_MONEY, MAX_SPREAD = 40, 0.25, 0.05
MIN_VOLUME = 10  # 當天成交張數至少這麼多（排除只有造市報價、交易很少的權證）
MIN_DEPTH = 10  # 最佳買價、最佳賣價各至少掛這麼多張（確保買得到也賣得掉）
VOL_BAND = 0.05
TOP = 10
CACHE = Path("data/warrants_candidates.pkl")
LIST_OUT = Path("data/warrants_by_stock.json")
OFF_CACHE = Path("data/warrants_official.pkl")  # 官方收盤資料＋上櫃權證另外查的報價（--cached、--relist 沿用，不必再連線）
# 權證代號 → 標的股票代號：官方直接給代號（使用者 2026-12-03 要求重新檢查每檔股票的權證）。只用名稱對會漏掉或對錯：
# 同名的新舊代號（億豐 8464／9915）、改名（緯軟→緯致、大宇資→光聚晶電）、全名（勤凱科技）、名稱後的 *（寶雅*）
MI_INDEX = "https://www.twse.com.tw/rwd/zh/afterTrading/MI_INDEX?date={d}&type={t}&response=json"  # 上市權證每日收盤行情：0999 認購、0999P 認售
TPEX_ISSUE = "https://www.tpex.org.tw/openapi/v1/tpex_warrant_issue"  # 上櫃權證發行基本資料
TPEX_DAILY = "https://www.tpex.org.tw/openapi/v1/tpex_warrant_daily_quts"  # 上櫃權證收盤行情日報表（成交量、收盤價；沒有買賣價）
# 上櫃收盤行情（全部上櫃證券，含權證）：上櫃權證的最後買價、賣價，上櫃股票的收盤價（2026-12-15 起）。
# 2026-12-14 的 4,752 檔上櫃權證和即時報價收盤後的報價比：買價 4,023 檔、賣價 3,738 檔都有的全部相同，沒有一檔不同
TPEX_CLOSE = "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_daily_close_quotes"
INDEX_IDS = {"IX0001": "TAIEX"}  # 指數權證的標的代號 → 資料庫裡的代號（臺股指數＝加權指數），算價內外用
# 重設型：備註寫明掛牌（上市、上櫃）當天重設的，上市後就和一般型一樣（最新履約價就是重設後的）；2026-12-02 的 3,998 檔一般型重設型都是
RESET_AT_LISTING = ("掛牌日生效", "上市當日生效", "上櫃當日生效", "上市買賣日生效", "上櫃買賣日生效", "上市日生效", "上櫃日生效")
OK = "ok"
# 每檔權證記第一個不符合的條件（照這個順序檢查）；頁面也照這個順序分組
REASONS = {
    OK: "符合條件",
    "listing": "還沒開始交易（剛發行：資料日期那天的官方收盤資料還沒有它）",
    "kind": "牛熊證等其他類型（有上下限價格，算法不同，不評估）",
    "days": f"快到期（離最後交易日不到 {MIN_DAYS} 天）",
    "data": "資料不完整（沒有股價或履約價）",
    "money": f"價內外超過 {MAX_MONEY:.0%}",
    "quote": "沒有買價或賣價",
    "spread": f"買賣價差超過 {MAX_SPREAD:.0%}",
    "volume": f"當天成交不到 {MIN_VOLUME} 張",
    "depth": f"買價或賣價掛單不到 {MIN_DEPTH} 張",
    "iv": "算不出價格裡的漲跌幅度",
    "other": "標的不在選股範圍（只列出收盤資料，不算可行機率）",
    "late": "重新查詢時才查到的新權證（還沒評估，下一次每日更新才評估）",
}


def roc(s: str) -> pd.Timestamp:
    s = str(s).strip()
    return pd.Timestamp(int(s[:-4]) + 1911, int(s[-4:-2]), int(s[-2:]))


def get_json(url: str, timeout: int = 180):
    for attempt in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:  # noqa: BLE001
            if attempt == 2:
                raise
            time.sleep(5)


def mi_index_tables(data_date: str) -> list[dict]:
    """證交所每日收盤行情裡的權證表（0999 認購、0999P 認售），標的代號和全部上市權證的收盤資料都從這裡來。抓不到的那一類是空的。"""
    out: list[dict] = []
    for t in ("0999", "0999P"):
        try:
            out += get_json(MI_INDEX.format(d=data_date.replace("-", ""), t=t), timeout=60).get("tables", [])
        except Exception as e:  # noqa: BLE001
            print(f"  上市權證的每日收盤行情抓不到（{t}）：{e}；標的代號改用名稱對，這一類的清單沒有收盤資料", flush=True)
        time.sleep(3)
    return out


def underlying_codes(data_date: str, tables: list[dict] | None = None) -> dict[str, str]:
    """權證代號 → 標的代號。上市：證交所每日收盤行情（認購、認售權證）；上櫃：櫃買中心的權證發行基本資料。
    抓不到的部分就是空的，那些權證改用名稱對。"""
    out: dict[str, str] = {}
    for tb in mi_index_tables(data_date) if tables is None else tables:
        f = tb.get("fields") or []
        if "證券代號" in f and "標的代號" in f:
            i, k = f.index("證券代號"), f.index("標的代號")
            out.update({r[i].strip(): r[k].strip() for r in tb.get("data", []) if len(r) > max(i, k)})
    try:
        out.update({x["Code"].strip(): x["UnderlyingStockCode"].strip() for x in get_json(TPEX_ISSUE)})
    except Exception as e:  # noqa: BLE001
        print(f"  上櫃權證的標的代號抓不到：{e}；這部分改用名稱對", flush=True)
    return out


def _price(v) -> float | None:
    """官方表格裡的數字（「1,234.5」）；空的、「--」、0 都當成沒有"""
    try:
        x = float(str(v).replace(",", "").strip())
    except ValueError:
        return None
    return x if x > 0 else None


def roc_str(data_date: str) -> str:
    """2026-12-14 → 1151214（官方資料的民國日期）"""
    return f"{int(data_date[:4]) - 1911}{data_date[5:7]}{data_date[8:10]}"


_TPEX_CLOSE: list | None = None


def tpex_close_rows() -> list[dict]:
    """櫃買中心的上櫃收盤行情（一次抓全部；權證的買賣價、標的的收盤價都用，同一次執行只抓一次）。抓不到時是空的。"""
    global _TPEX_CLOSE
    if _TPEX_CLOSE is None:
        try:
            _TPEX_CLOSE = get_json(TPEX_CLOSE)
        except Exception as e:  # noqa: BLE001
            print(f"  櫃買中心的上櫃收盤行情抓不到：{e}", flush=True)
            _TPEX_CLOSE = []
    return _TPEX_CLOSE


def official_close(data_date: str, tables: list[dict]) -> tuple[dict[str, dict], bool]:
    """每檔權證當天的官方收盤資料（使用者 2026-12-14 要求「權證的資料還是沒有齊全，再重新查詢個股權證資料」）：
    - 上市：證交所每日收盤行情：最後揭示的買價、賣價、掛單張數，成交張數、收盤價，每一檔都有。
    - 上櫃：櫃買中心權證收盤行情日報表：成交張數、收盤價；買價、賣價用上櫃收盤行情（最後買價、賣價，2026-12-15 起；沒有掛單張數）。
    日期不是 data_date 的不用。回傳（每檔的資料, 上櫃權證有沒有買賣價）。2026-12-11 對照即時報價收盤後的報價：上市權證的買價 3,888、賣價 3,793、委買 3,888、委賣 3,793、
    成交 4,872 檔全部相同；上櫃的成交 971 檔全部相同。所以清單裡沒去抓即時報價的權證，用這份補齊。"""
    out: dict[str, dict] = {}
    for tb in tables:
        f = tb.get("fields") or []
        if not all(k in f for k in ("證券代號", "最後揭示買價", "最後揭示賣價", "成交股數")):
            continue
        ix = {k: i for i, k in enumerate(f)}
        get = lambda r, k: r[ix[k]] if k in ix and len(r) > ix[k] else None  # noqa: E731
        for r in tb.get("data", []):
            vol = _price(get(r, "成交股數"))
            out[str(get(r, "證券代號")).strip()] = {
                "bid": _price(get(r, "最後揭示買價")), "ask": _price(get(r, "最後揭示賣價")),
                "bid_size": _price(get(r, "最後揭示買量")), "ask_size": _price(get(r, "最後揭示賣量")),
                "volume": vol / 1000 if vol else 0.0, "close": _price(get(r, "收盤價"))}
    roc_date = roc_str(data_date)
    otc: set[str] = set()
    try:
        for x in get_json(TPEX_DAILY):
            if str(x.get("Date", "")).strip() != roc_date:
                continue
            vol = _price(x.get("TradeVol."))
            code = str(x.get("Code", "")).strip()
            out.setdefault(code, {}).update({"volume": vol / 1000 if vol else 0.0, "close": _price(x.get("Close"))})
            otc.add(code)
        if not otc:
            print(f"  櫃買中心的權證收盤行情不是 {data_date} 的，上櫃權證的清單沒有收盤資料", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"  上櫃權證的收盤行情抓不到：{e}；上櫃權證的清單沒有收盤資料", flush=True)
    n = 0
    for x in tpex_close_rows():
        code = str(x.get("SecuritiesCompanyCode", "")).strip()
        if str(x.get("Date", "")).strip() != roc_date or code not in otc:
            continue
        out[code].update({"bid": _price(x.get("LatestBidPrice")), "ask": _price(x.get("LatesAskPrice", x.get("LatestAskPrice")))})
        n += 1
    if otc and not n:
        print(f"  上櫃收盤行情沒有 {data_date} 的上櫃權證買賣價", flush=True)
    return out, n > 0


def under_close(data_date: str, con) -> dict[str, float]:
    """每個標的那天的收盤價（只給「只列出」的權證算價內外，不影響算機率）：上市股票、ETF 用證交所每日收盤行情（全部，不含權證），
    上櫃股票用櫃買中心的上櫃收盤行情，臺股指數用資料庫的加權指數。日期不是 data_date 的不用；抓不到的那一類是空的（那些權證記「資料不完整」）。"""
    out: dict[str, float] = {}
    try:
        for tb in get_json(MI_INDEX.format(d=data_date.replace("-", ""), t="ALLBUT0999"), timeout=90).get("tables", []):
            f = tb.get("fields") or []
            if "證券代號" in f and "收盤價" in f:
                i, k = f.index("證券代號"), f.index("收盤價")
                out.update({str(r[i]).strip(): p for r in tb.get("data", []) if len(r) > max(i, k) and (p := _price(r[k]))})
    except Exception as e:  # noqa: BLE001
        print(f"  上市股票的每日收盤行情抓不到：{e}；以上市股票為標的、只列出的權證算不出價內外", flush=True)
    time.sleep(3)
    roc_date = roc_str(data_date)
    for x in tpex_close_rows():
        if str(x.get("Date", "")).strip() == roc_date and (p := _price(x.get("Close"))):
            out.setdefault(str(x.get("SecuritiesCompanyCode", "")).strip(), p)
    for code, sid in INDEX_IDS.items():
        row = con.execute("SELECT close FROM daily_bars WHERE stock_id = ? AND date = ?", (sid, data_date)).fetchone()
        if row and row[0]:
            out[code] = float(row[0])
    return out


def list_only(rows: pd.DataFrame, under: dict[str, float], today: pd.Timestamp, rest: str = "other") -> pd.DataFrame:
    """只列出的權證（2026-12-15 起：選股範圍和比較圖以外的標的；使用者要求「重新查詢完整的權証資料」）：不抓即時報價、不算機率。
    每檔記第一個不符合的：類型、快到期、沒有股價或履約價、價內外（用官方收盤價），其他的記 rest（標的不在選股範圍）。
    還沒開始交易的之後由 mark_listing 標出來。"""
    rows = rows.copy()
    rows["in_model"] = False
    rows["S"] = rows["stock_id"].map(under)
    rows["money"] = np.where(rows["call"], rows["S"] / rows["K"] - 1, rows["K"] / rows["S"] - 1)
    bad = [~kind_ok(rows), (rows["last_day"] - today).dt.days < MIN_DAYS,
           rows["S"].isna() | ~rows["K"].gt(0) | ~rows["ratio"].gt(0), rows["money"].abs() > MAX_MONEY]
    rows["reason"] = np.select([b.to_numpy(dtype=bool) for b in bad], ["kind", "days", "data", "money"], default=rest).astype(object)
    return rows


def mark_listing(lst: pd.DataFrame, off: dict[str, dict] | None) -> pd.DataFrame:
    """資料日期那天官方收盤資料裡沒有的權證（剛發行、還沒開始交易；使用者 2026-12-15 說「好像很多權証都不存在」）改記「還沒開始交易」。
    只改不符合條件的（符合條件的都有那天的報價）。某個市場清單裡的權證，官方資料查得到的不到一半（那個市場的官方資料沒抓到）時，那個市場不改。"""
    if not off or "ex" not in lst.columns:
        return lst
    lst = lst.copy()
    found = lst["權證代號"].isin(set(off))
    ok_ex = {ex for ex, g in found.groupby(lst["ex"]) if g.mean() >= 0.5}
    lst.loc[~found & lst["ex"].isin(ok_ex) & (lst["reason"] != OK), "reason"] = "listing"
    return lst


def otc_list_quotes(allw: pd.DataFrame, q: dict, ex_of: dict, quote_date: str, off: dict[str, dict]) -> bool:
    """上櫃權證的官方收盤資料沒有買賣價：清單裡其他還在交易的上櫃權證（沒通過前面條件、還沒查過的，約 4 千檔、2–3 分鐘）也查一次
    即時報價（收盤後是當天最後的報價），只補進 off 的買價、賣價、委買委賣張數；日期不是 quote_date 的不用。只給清單用，不存資料庫。"""
    rest = sorted(c for c in set(allw["權證代號"]) if ex_of.get(c) == "otc" and c not in q)
    try:
        got = quotes(rest, ex_of)
    except Exception as e:  # noqa: BLE001
        print(f"  上櫃權證清單的報價抓不到：{e}；這些權證的清單沒有買賣價", flush=True)
        return False
    n = 0
    for c, v in got.items():
        if v.get("date") != quote_date:
            continue
        add = {k: v[k] for k in ("bid", "ask", "bid_size", "ask_size") if v.get(k) is not None}
        if add:
            off.setdefault(c, {}).update(add)
            n += 1
    print(f"  上櫃權證清單：另外查了 {len(rest):,} 檔的報價，{n:,} 檔有買價或賣價", flush=True)
    return True


def load_official(quote_date: str) -> tuple[dict | None, bool | None]:
    """上次存的官方收盤資料（同一個報價日期才用）"""
    if OFF_CACHE.exists():
        d, off, otc = pd.read_pickle(OFF_CACHE)
        if d == quote_date:
            return off, otc
    return None, None


def fill_official(allw: pd.DataFrame, off: dict[str, dict]) -> pd.DataFrame:
    """全部權證清單用的報價：即時報價沒有的（沒通過前面條件、沒有去抓的）用官方的收盤資料補，再加上收盤價。
    兩邊都有的時候一樣（見 official_close）。只給清單用，不影響算機率。"""
    allw = allw.copy()
    for k in ("bid", "ask", "volume", "bid_size", "ask_size", "close"):
        o = allw["權證代號"].map(lambda c, k=k: off.get(c, {}).get(k))
        allw[k] = allw[k].where(allw[k].notna(), o) if k in allw.columns else o
    return allw


def map_underlying(basic: pd.DataFrame, con, codes: dict[str, str]) -> pd.Series:
    """每檔權證的標的股票代號。先用官方的代號；沒有的（當天才上市、牛熊證等）再用名稱：同一個名稱在代號對照裡
    出現過就用那個代號，否則用股票名稱（名稱後的 * 去掉；同名的新舊代號取最近還有交易的那一檔）。"""
    by_code = basic["權證代號"].map(codes)
    u = basic["標的證券/指數"].astype(str).str.strip()
    seen = pd.DataFrame({"u": u, "c": by_code}).dropna()
    learned = seen.groupby("u")["c"].agg(lambda s: s.value_counts().index[0]) if len(seen) else pd.Series(dtype=object)
    sec = con.execute("SELECT stock_id, name FROM securities WHERE market IN ('twse', 'tpex')").fetchall()
    key = lambda n: n.strip().rstrip("*")  # noqa: E731
    count = pd.Series([key(n) for _, n in sec]).value_counts()
    last = {sid: con.execute("SELECT MAX(date) FROM daily_bars WHERE stock_id = ?", (sid,)).fetchone()[0] or ""
            for sid, n in sec if count[key(n)] > 1}
    names = {}
    for sid, n in sorted(sec, key=lambda r: last.get(r[0], "")):
        names[key(n)] = sid  # 後面的（最近還有交易的）蓋過前面的
    out = by_code.fillna(u.map(learned)).fillna(u.str.rstrip("*").map(names))
    # 還是對不到的（全名，例如博智電子）：名稱開頭是某檔股票的簡稱（至少兩個字），取最長的那個；一樣長的有兩個以上就不對
    by_len = sorted((k for k in names if len(k) >= 2), key=len, reverse=True)

    def prefix(x: str):
        hits = [k for k in by_len if x.startswith(k)]
        return names[hits[0]] if hits and (len(hits) == 1 or len(hits[1]) < len(hits[0])) else None

    miss = out.isna()
    out[miss] = u[miss].map(prefix)
    return out


def kind_ok(b: pd.DataFrame) -> pd.Series:
    """一般型，以及掛牌當天就重設履約價的重設型（備註寫明）。牛熊證（上限型、下限型）不評估：有上下限價格，算法不同。"""
    cat = b["類別"].astype(str).str.strip()
    note = b["備註"].astype(str).str.replace(r"\s", "", regex=True)
    at_listing = note.map(lambda x: any(k in x for k in RESET_AT_LISTING))
    return (cat == "一般型") | (cat.isin(("一般型；重設型-單一單價", "重設型-單一單價")) & at_listing)


def liquidity_reason(x: pd.DataFrame) -> pd.Series:
    """報價和成交的條件，依序檢查、每檔記第一個不符合的：有買價也有賣價、價差 ≤ 5%、當天成交 ≥ 10 張、買賣各掛 ≥ 10 張、
    算得出隱含波動率（價格裡的漲跌幅度）。全部符合的是 OK，和原本一步步篩選留下的相同。"""
    r = pd.Series(OK, index=x.index, dtype=object)
    for k, bad in (("quote", x["bid"].isna() | x["ask"].isna() | ~(x["bid"] > 0)),
                   ("spread", ~((x["ask"] / x["bid"] - 1) <= MAX_SPREAD)),
                   ("volume", x["volume"].fillna(0) < MIN_VOLUME),
                   ("depth", (x["bid_size"].fillna(0) < MIN_DEPTH) | (x["ask_size"].fillna(0) < MIN_DEPTH)),
                   ("iv", x["iv_ask"].isna() | x["iv_bid"].isna())):
        r[(r == OK) & bad] = k
    return r


def bs(S, K, T, s, call):
    if T <= 0 or s <= 0:
        return max(S - K, 0.0) if call else max(K - S, 0.0)
    v = s * math.sqrt(T)
    d1 = (math.log(S / K) + (R + s * s / 2) * T) / v
    d2 = d1 - v
    if call:
        return S * norm.cdf(d1) - K * math.exp(-R * T) * norm.cdf(d2)
    return K * math.exp(-R * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def bs_vec(S: np.ndarray, K: float, T: float, s: float, call: bool) -> np.ndarray:
    if T <= 0 or s <= 0:
        return np.maximum(S - K, 0.0) if call else np.maximum(K - S, 0.0)
    v = s * math.sqrt(T)
    d1 = (np.log(S / K) + (R + s * s / 2) * T) / v
    d2 = d1 - v
    if call:
        return S * norm.cdf(d1) - K * math.exp(-R * T) * norm.cdf(d2)
    return K * math.exp(-R * T) * norm.cdf(-d2) - S * norm.cdf(-d1)


def delta(S, K, T, s, call):
    if T <= 0 or s <= 0:
        return float(S > K) if call else -float(S < K)
    d1 = (math.log(S / K) + (R + s * s / 2) * T) / (s * math.sqrt(T))
    return float(norm.cdf(d1)) if call else float(norm.cdf(d1) - 1)


def implied(price_per_share, S, K, T, call):
    f = lambda s: bs(S, K, T, s, call) - price_per_share  # noqa: E731
    try:
        return brentq(f, 0.01, 6.0) if f(0.01) < 0 < f(6.0) else float("nan")
    except ValueError:
        return float("nan")


def newer_than_data(con, quote_date: str | None) -> str | None:
    """證交所報價的日期（YYYYMMDD）比資料庫的資料日期新時，回傳略過的說明；否則 None。"""
    data_date, = con.execute("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'").fetchone()
    if not quote_date or not data_date:
        return None
    qd = f"{quote_date[:4]}-{quote_date[4:6]}-{quote_date[6:]}"
    if qd <= data_date:
        return None
    return f"報價日期 {qd} 比資料日期 {data_date} 新（盤中、開盤前試撮或漏跑後補跑），略過權證組合與紙上交易，等收盤後的每日更新"


def quotes(codes: list[str], ex: dict[str, str]) -> dict:
    """最佳一檔買價、賣價與最近成交價（證交所即時報價；收盤後為當天最後的報價）。"""
    out = {}
    for k in range(0, len(codes), 50):
        chunk = codes[k:k + 50]
        d = get_json(MIS + "|".join(f"{ex.get(c, 'tse')}_{c}.tw" for c in chunk), timeout=30)
        for x in d.get("msgArray", []):
            first = lambda v: float(v.split("_")[0]) if v and v not in ("-", "") and v.split("_")[0] not in ("", "-") else None  # noqa: E731
            vol = x.get("v")
            out[x["c"]] = {"bid": first(x.get("b")), "ask": first(x.get("a")), "last": first(x.get("z")), "date": x.get("d"), "time": x.get("t"),
                           "volume": float(vol) if vol not in (None, "", "-") else None,
                           "bid_size": first(x.get("g")), "ask_size": first(x.get("f"))}  # 最佳一檔的委買、委賣張數
        time.sleep(2)
        if (k // 50) % 20 == 19:
            print(f"  報價 {k + len(chunk):,}/{len(codes):,}", flush=True)
    return out


def forward_returns(con, today_vol: dict[str, float]) -> dict[str, np.ndarray]:
    """每檔標的：歷史上預測波動相近的個股日，之後 H 日的報酬（去掉平均）與對應月份。"""
    pv = pd.read_sql("SELECT date, id AS stock_id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' "
                     "AND scope = 'stock' AND metric = 'pred_vol_20'", con)
    pv["date"] = pd.to_datetime(pv["date"])
    cal = np.array(sorted(pv["date"].unique()))
    rt = Returns(con, sorted(pv["stock_id"].unique()), cal, start="2014-12-01")
    idx = {d: i for i, d in enumerate(cal)}
    pv["r"] = [rt.hold(s, idx[d], H) for d, s in zip(pv["date"], pv["stock_id"])]
    pv = pv.dropna(subset=["r"])
    out = {}
    for sid, v in today_vol.items():
        g = pv[(pv["value"] - v).abs() <= VOL_BAND]
        r = g["r"].to_numpy()
        # 不押方向：平均報酬調成 0（股價期望值不變），保留漲跌幅度的分布
        out[sid] = (np.maximum(r - r.mean(), -0.99), g["date"].dt.to_period("M").to_numpy())
    return out


LONG_H = (20, 40, 60, 90, 120, 180, 250)  # 持有到到期：交易日數取最接近的一個


def forward_returns_long(con, today_vol: dict[str, float]) -> dict[str, dict[int, tuple]]:
    """每檔標的、每個期間 h：歷史上預測波動相近的個股日之後 h 個交易日的報酬（平均調成 0）與月份。

    長期間的實際波動會回到平均，所以「到期為止的預測波動」直接由這些報酬算出，不用 20 日的預測外推。
    """
    pv = pd.read_sql("SELECT date, id AS stock_id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' "
                     "AND scope = 'stock' AND metric = 'pred_vol_20'", con)
    pv["date"] = pd.to_datetime(pv["date"])
    cal = np.array(sorted(pv["date"].unique()))
    rt = Returns(con, sorted(pv["stock_id"].unique()), cal, start="2014-12-01")
    pos = {d: i for i, d in enumerate(cal)}
    i = pv["date"].map(pos).to_numpy()
    j = pv["stock_id"].map(rt.col).to_numpy()
    n = len(cal)
    rets = {}
    for h in LONG_H:
        e, x = i + 1, i + 1 + h
        ok = x < n
        r = np.full(len(pv), np.nan)
        a = rt.adj_open[e[ok], j[ok]]
        b = rt.adj_open[x[ok], j[ok]]
        brk = rt.disc_cum[x[ok] + 1, j[ok]] - rt.disc_cum[e[ok] + 1, j[ok]] > 0
        rr = b / a - 1
        rr[(a <= 0) | brk] = np.nan
        r[ok] = rr
        rets[h] = r
    months = pv["date"].dt.to_period("M").to_numpy()
    out = {}
    for sid, v in today_vol.items():
        sel = (pv["value"] - v).abs().to_numpy() <= VOL_BAND
        out[sid] = {}
        for h in LONG_H:
            r = rets[h][sel]
            ok = ~np.isnan(r)
            r = r[ok]
            out[sid][h] = (np.maximum(r - r.mean(), -0.99), months[sel][ok])
    return out


def nearest_h(days: float) -> int:
    return min(LONG_H, key=lambda h: abs(h - days))


def vol_to_expiry(dl: dict, days: float) -> float:
    """到期為止的預測波動（年化）：最接近期間的報酬分布的對數標準差。"""
    h = nearest_h(days)
    r = dl[h][0]
    return float(np.std(np.log1p(r)) * np.sqrt(252 / h))


SCHEMA = """
CREATE TABLE IF NOT EXISTS warrant_quotes (
    date     TEXT NOT NULL,   -- 報價日期（收盤）
    code     TEXT NOT NULL,
    stock_id TEXT NOT NULL,
    type     TEXT NOT NULL,   -- 認購 / 認售
    strike   REAL NOT NULL,
    ratio    REAL NOT NULL,   -- 每單位權證對應的股數
    last_day TEXT NOT NULL,   -- 最後交易日
    spot     REAL,
    bid      REAL,
    ask      REAL,
    last     REAL,
    iv_bid   REAL,
    iv_ask   REAL,
    volume   REAL,            -- 當天成交張數
    bid_size REAL,            -- 最佳買價的委買張數
    ask_size REAL,            -- 最佳賣價的委賣張數
    PRIMARY KEY (date, code)
) WITHOUT ROWID;
CREATE TABLE IF NOT EXISTS warrant_paper (
    signal_date   TEXT    NOT NULL,  -- 名單產生日（收盤後）
    rank          INTEGER NOT NULL,
    stock_id      TEXT    NOT NULL,
    call_code     TEXT    NOT NULL,
    put_code      TEXT    NOT NULL,
    call_lots     INTEGER NOT NULL,
    put_lots      INTEGER NOT NULL,
    pred_feasibility REAL,
    pred_mean     REAL,
    pred_p_win    REAL,
    status        TEXT    NOT NULL,  -- 待進場 / 持有中 / 已結算 / 無法進場
    entry_date    TEXT,              -- 下一個交易日收盤，以賣價買進
    call_entry    REAL,
    put_entry     REAL,
    exit_date     TEXT,              -- 持有 H 個交易日後收盤，以買價賣出
    call_exit     REAL,
    put_exit      REAL,
    net           REAL,              -- 扣交易稅（不計手續費）
    PRIMARY KEY (signal_date, rank)
) WITHOUT ROWID;
"""
SETTLE_GRACE = 5  # 到期時沒有買價：最多延後 5 個交易日，之後沒有買價的一邊以 0 計


def add_columns(db) -> None:
    """2026-12-04 起每筆紙上交易記下持有天數（hold_days），方向型另外記挑法（rule）；之前的那些是 20 天、方向模型挑的。"""
    want = {"warrant_paper": [("hold_days", "INTEGER NOT NULL DEFAULT 20")],
            "warrant_dir_paper": [("hold_days", "INTEGER NOT NULL DEFAULT 20"), ("rule", "TEXT NOT NULL DEFAULT '方向模型'")]}
    for table, cols in want.items():
        have = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        for col, decl in cols:
            if have and col not in have:
                db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {decl}")


def save_quotes(db, qd: str, rows: pd.DataFrame) -> int:
    db.executemany("INSERT OR REPLACE INTO warrant_quotes (date, code, stock_id, type, strike, ratio, last_day, spot, bid, ask, last, "
                   "iv_bid, iv_ask, volume, bid_size, ask_size) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                   [(qd, r.權證代號, r.stock_id, r.權證類型, float(r.K), float(r.ratio), str(r.last_day.date()),
                     None if pd.isna(r.S) else float(r.S), r.bid, r.ask, r.last,
                     None if pd.isna(r.iv_bid) else float(r.iv_bid), None if pd.isna(r.iv_ask) else float(r.iv_ask),
                     None if pd.isna(r.volume) else float(r.volume),
                     None if pd.isna(r.bid_size) else float(r.bid_size), None if pd.isna(r.ask_size) else float(r.ask_size))
                    for r in rows.itertuples()])
    return len(rows)


def paper_update(db, qd: str, q: dict, top: list[dict]) -> list[str]:
    """紙上交易：前一天的名單在今天收盤以賣價進場；持有滿 H 個交易日後在收盤以買價賣出；再記下今天的前 10 名。"""
    msgs = []
    cal = [r[0] for r in db.execute("SELECT DISTINCT date FROM warrant_quotes ORDER BY date")]
    pos = {d: i for i, d in enumerate(cal)}
    for sd, rank, cc, pc in db.execute("SELECT signal_date, rank, call_code, put_code FROM warrant_paper WHERE status = '待進場' AND signal_date < ?",
                                       (qd,)).fetchall():
        ca, pa = q.get(cc, {}).get("ask"), q.get(pc, {}).get("ask")
        if ca and pa:
            db.execute("UPDATE warrant_paper SET status = '持有中', entry_date = ?, call_entry = ?, put_entry = ? WHERE signal_date = ? AND rank = ?",
                       (qd, ca, pa, sd, rank))
        else:
            db.execute("UPDATE warrant_paper SET status = '無法進場' WHERE signal_date = ? AND rank = ?", (sd, rank))
    settled = 0
    for sd, rank, cc, pc, cl, pl, ed, ce, pe, hd in db.execute(
            "SELECT signal_date, rank, call_code, put_code, call_lots, put_lots, entry_date, call_entry, put_entry, hold_days FROM warrant_paper "
            "WHERE status = '持有中'").fetchall():
        held = pos.get(qd, len(cal)) - pos.get(ed, len(cal))
        if held < hd:
            continue
        cb, pb = q.get(cc, {}).get("bid"), q.get(pc, {}).get("bid")
        if (cb is None or pb is None) and held < hd + SETTLE_GRACE:
            continue
        cb, pb = cb or 0.0, pb or 0.0
        cost = (cl * ce + pl * pe) * 1000 * (1 + FEE)
        value = (cl * cb + pl * pb) * 1000 * (1 - FEE - TAX)
        db.execute("UPDATE warrant_paper SET status = '已結算', exit_date = ?, call_exit = ?, put_exit = ?, net = ? WHERE signal_date = ? AND rank = ?",
                   (qd, cb, pb, value / cost - 1, sd, rank))
        settled += 1
    db.executemany("INSERT OR IGNORE INTO warrant_paper (signal_date, rank, stock_id, call_code, put_code, call_lots, put_lots, "
                   "pred_feasibility, pred_mean, pred_p_win, hold_days, status) VALUES (?,?,?,?,?,?,?,?,?,?,?, '待進場')",
                   [(qd, k + 1, c["stock_id"], c["legs"][0]["code"], c["legs"][1]["code"], c["lots"][0], c["lots"][1],
                     c["feasibility"], c["mean"], c["p_win"], H) for k, c in enumerate(top)])
    db.commit()
    msgs.append(f"紙上交易：今天結算 {settled} 筆，新增名單 {len(top)} 組（{qd} 收盤後）")
    return msgs


def paper_summary(con) -> dict:
    """權證組合紙上交易的結果：實際 vs 模型預估。可行機率以月份分組 bootstrap，滿 6 個月才計算。"""
    try:
        t = pd.read_sql("SELECT * FROM warrant_paper", con)
    except Exception:  # noqa: BLE001
        return {}
    if t.empty:
        return {}
    done = t[t["status"] == "已結算"]
    out = {"first_signal": t["signal_date"].min(), "pending": int((t["status"] == "待進場").sum()),
           "holding": int((t["status"] == "持有中").sum()), "failed": int((t["status"] == "無法進場").sum()),
           "settled": int(len(done)), "signal_days": int(done["signal_date"].nunique()),
           # 各筆的持有天數（2026-12-04 起 15 天，之前 20 天）
           "hold_days": sorted({int(x) for x in t.get("hold_days", pd.Series([20])).dropna()})}
    if len(done):
        months = pd.to_datetime(done["signal_date"]).dt.to_period("M")
        by_month = done.groupby(months)["net"].mean().to_numpy()
        out.update({"mean": float(done["net"].mean()), "win": float((done["net"] > 0).mean()),
                    "pred_mean": float(done["pred_mean"].mean()), "pred_p_win": float(done["pred_p_win"].mean()),
                    "pred_feasibility": float(done["pred_feasibility"].mean()), "months": int(len(by_month)),
                    "feasibility": fs.boot_p(by_month) if len(by_month) >= 6 else None,
                    "recent": done.sort_values(["exit_date", "rank"]).tail(10)[
                        ["signal_date", "rank", "stock_id", "call_code", "put_code", "net", "pred_mean"]].to_dict(orient="records")})
    return out


STOCK_TURNING = Path("data/stock_turning.json")
DIR_RULE = "方向機率"  # 方向型名單的挑法（2026-12-09 起）；之前是「虛線」（12-04 到 12-08）、「方向模型」（12-03 以前）
DIR_HORIZON = 20  # 方向機率看幾個交易日後（一個月後比現在高的機會；一週的沒有通過驗證，docs/preregistration/chart_up_down.md 2026-12-09 補充）
RULE_NAMES = {"方向機率": "照方向機率挑", "虛線": "照虛線挑", "方向模型": "照方向模型挑"}
# 2026-12-04 到 12-07 方向型名單跳過可行機率不到 50%（不建議）的股票；12-07 起使用者要求「不考慮權證偏貴，只要方向對就是好的」，
# 權證貴不貴不再影響挑哪幾檔（可行機率照樣算、照樣顯示，只供參考）
DIR_SCHEMA = """
CREATE TABLE IF NOT EXISTS warrant_dir_paper (
    signal_date TEXT    NOT NULL,
    rank        INTEGER NOT NULL,
    stock_id    TEXT    NOT NULL,
    code        TEXT    NOT NULL,
    side        TEXT    NOT NULL,   -- 看多（認購）／看空（認售）
    pred_feasibility REAL,
    pred_mean   REAL,
    pred_p_win  REAL,
    pred_p_dir  REAL,               -- 方向對的機率：2026-12-09 起是一個月後往這個方向的機會（之前是跑贏／跑輸大盤；照虛線挑的沒有）
    status      TEXT    NOT NULL,   -- 待進場 / 持有中 / 已結算 / 無法進場
    entry_date  TEXT,
    entry       REAL,               -- 權證賣價
    entry_spot  REAL,
    exit_date   TEXT,
    exit        REAL,               -- 權證買價
    exit_spot   REAL,
    net         REAL,               -- 扣交易稅（不計手續費）
    PRIMARY KEY (signal_date, rank)
) WITHOUT ROWID;
"""


# 燈號的色系（docs/preregistration/future_lights.md，2026-12-08 起燈號只說未來的機會）：
# 紅色系 = 往上的機會比平常高（1）、綠色系 = 往下的機會比平常高（−1）、灰 = 和平常差不多（0）
LIGHT_SIDE = {"深紅": 1, "紅": 1, "淺紅": 1, "灰": 0, "淺綠": -1, "綠": -1, "深綠": -1}


def light_states() -> tuple[str | None, dict[str, int]]:
    """個股燈號的色系（data/stock_turning.json，同一晚個股燈號步驟產生）：代號 → 1 紅色系／−1 綠色系／0 灰；沒有燈號的不列。"""
    if not STOCK_TURNING.exists():
        return None, {}
    st = json.loads(STOCK_TURNING.read_text())
    return st.get("as_of"), {x["stock_id"]: LIGHT_SIDE[x["light"]] for x in st.get("stocks", []) + st.get("watch", [])
                             if x.get("light") in LIGHT_SIDE}


def direction_chances() -> tuple[float | None, dict[str, tuple[float, float]]]:
    """一個月後比現在高的機會（有歷史驗證的才用）和平常的比例（data/stock_turning.json，同一晚個股燈號步驟產生）：
    代號 →（機會, 校正前的原始比例）。原始比例只用來排同分的（校正後很多檔都到最高的 65%），能不能分高低沒有驗證過。"""
    if not STOCK_TURNING.exists():
        return None, {}
    st = json.loads(STOCK_TURNING.read_text())
    ups = {}
    for x in st.get("stocks", []) + st.get("watch", []):
        p = x.get("prob") or {}
        if p.get("up") is not None and p.get("up_label") == "有歷史驗證":
            ups[x["stock_id"]] = (float(p["up"]), float(p["up_raw"]) if p.get("up_raw") is not None else float(p["up"]))
    return st.get("light_base"), ups


def chart_stocks() -> set[str]:
    """個股燈號頁比較圖上的股票（含自選清單的 ETF）：每檔都要查得到權證。"""
    if not STOCK_TURNING.exists():
        return set()
    st = json.loads(STOCK_TURNING.read_text())
    return {x["stock_id"] for x in st.get("stocks", []) + st.get("watch", [])}


def side_rng(sid: str, what: str) -> np.random.Generator:
    """每檔股票、每一邊固定的亂數：結果不受其他股票影響，同樣的資料每次重算都一樣。"""
    return np.random.default_rng(zlib.crc32(f"{sid}:{what}".encode()))


def leg_eval(legs: pd.DataFrame, m: dict, rets: np.ndarray, months, rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """同一檔標的、同一邊的每檔權證放 H 個交易日後賣掉的結果：可行機率、平均報酬、單次賺錢的機會。
    股價分布 = 預測波動相近的歷史報酬（平均調成 0）＋ m 的平均超額報酬（方向型和每檔的權證 2026-12-04 起都用 0，不押方向）；
    用買價賣、權證的貴度（隱含波動率）不變。"""
    cost = (legs["ask"] / legs["ratio"]).to_numpy()
    um, mi = np.unique(months, return_inverse=True)
    G = np.zeros((len(months), len(um)))
    G[np.arange(len(months)), mi] = 1 / np.bincount(mi)[mi]
    # 超額報酬的估計誤差：每次 bootstrap 同時抽月份與「平均超額」（常態、標準誤 se），用 9 個格點近似
    mu, se = (m["excess"] or 0.0), (m.get("excess_se") or 0.0)
    Z = np.linspace(-2, 2, 9)
    Xs, pnl0 = [], None
    for z in Z:
        S1 = legs["S"].iloc[0] * (1 + rets + mu + z * se)
        val = np.vstack([bs_vec(S1, r.K, r.T1, r.iv_bid, r.call) * (1 - TAX) for r in legs.itertuples()])
        pnl_z = val / cost[:, None] - 1
        Xs.append(pnl_z @ G)
        if z == 0:
            pnl0 = pnl_z
    Xs = np.stack(Xs)  # (格點, 權證, 月)
    W = rng.multinomial(len(um), np.full(len(um), 1 / len(um)), size=1000) / len(um)
    g = np.abs(rng.standard_normal(1000)[:, None] - Z[None, :]).argmin(axis=1)  # 每次抽到的格點
    Y = np.einsum("gnm,bm->gnb", Xs, W)
    feas = (Y[g, :, np.arange(1000)] > 0).mean(axis=0)
    return feas, Xs[4].mean(axis=1), (pnl0 > 0).mean(axis=1)


def top_legs(legs: pd.DataFrame, feas: np.ndarray, mean: np.ndarray, pwin: np.ndarray, n: int = 5) -> list[tuple]:
    """可行機率最高的 n 檔（一樣時平均報酬高的在前），和方向型名單挑最好一檔的排法相同。"""
    return [(legs.iloc[k], feas[k], mean[k], pwin[k]) for k in np.lexsort((-mean, -feas))[:n]]


def brief(r, feas: float, mean: float, pwin: float) -> dict:
    return {"code": r.權證代號, "name": r.權證簡稱, "strike": float(r.K), "last_day": str(r.last_day.date()),
            "bid": float(r.bid), "ask": float(r.ask), "iv_ask": float(r.iv_ask), "moneyness": float(r.money),
            "volume": float(r.volume), "feasibility": float(feas), "mean": float(mean), "p_win": float(pwin)}


def directional(w: pd.DataFrame, spot: dict, vol: dict, stock_names: dict) -> dict:
    """方向型名單（2026-12-09 起，使用者要求「改照方向機率」；docs/preregistration/chart_up_down.md 2026-12-09 補充）：
    紅色系燈號（深紅、紅、淺紅：一個月後上漲的機會比平常高）的股票裡，一個月後上漲的機會最高的買認購；
    綠色系燈號（淺綠、綠、深綠：下跌的機會比平常高）的股票裡，一個月後下跌的機會（1 − 上漲）最高的買認售；灰的兩邊都不挑。
    只用有歷史驗證的機會。各取前 10 檔，沒有符合條件權證的股票跳過、往下遞補；一樣時照代號。
    使用者要的是一週內的紅色系、綠色系，但一週的機會檢驗沒有通過（2026-12-09），所以用一個月的。
    每檔取可行機率最高的一檔權證（一樣時平均報酬高的在前）。權證貴不貴不影響挑哪幾檔股票（使用者 2026-12-07 要求「不考慮權證偏貴，
    只要方向對就是好的」），所以一邊不到 10 檔只會是有符合條件權證的股票不夠。
    操作建議的做多、做空名單直接用這份的看好、不看好（使用者 2026-12-04 要求「操作建議的做多與做空應與權證的個股一致」；ui/app.js directionCard）。
    2026-12-04 到 12-08 照虛線（過去的例子）第 15 天排；使用者要求未來的資訊不放過去的資訊，12-09 起不用。

    股價分布照舊不押方向（預測波動相近的歷史報酬，平均調成 0），可行機率只反映權證本身貴不貴（一個月的方向機率分辨力很弱，
    不拿來調權證的報酬）。另外每檔股票（選股範圍內、有符合條件的權證）都算自己的認購、認售前 5 名（each），算法相同；
    名單上的權證就是那檔股票那一邊的第一名。
    """
    flat = {"excess": 0.0, "excess_se": 0.0}
    base, ups = direction_chances()
    light_as_of, lights = light_states()

    def lists(sides: dict) -> dict:
        return {**{name: [brief(r, f, a, b) for r, f, a, b in top_legs(*sides[call])] if call in sides else []
                   for name, call in (("calls", True), ("puts", False))},
                "n_calls": int(len(sides[True][0])) if True in sides else 0,
                "n_puts": int(len(sides[False][0])) if False in sides else 0}

    sides_of, each = {}, {}
    for sid, g in w.groupby("stock_id"):
        if sid not in score.dist:
            continue
        rets, months = score.dist[sid]
        sides = {}
        for call in (True, False):
            legs = g[g["call"] == call]
            if not legs.empty:
                sides[call] = (legs, *leg_eval(legs, flat, rets, months, side_rng(sid, "call" if call else "put")))
        sides_of[sid] = sides
        each[sid] = {"pred_vol": float(vol[sid]), "p_up": ups[sid][0] if sid in ups else None, **lists(sides)}

    def agree(sid: str, call: bool) -> bool:
        s = lights.get(sid)
        return s is not None and (s > 0 if call else s < 0)

    def chance(sid: str, call: bool, k: int = 0) -> float:  # k = 0 校正後的機會、1 校正前的原始比例（只排同分的）
        return ups[sid][k] if call else 1 - ups[sid][k]

    def pick(sid: str, call: bool) -> dict:
        legs, feas, mean, pwin = sides_of[sid][call]
        k = int(np.lexsort((-mean, -feas))[0])
        r = legs.iloc[k]
        # 持有到到期：到期價值 = 行使價值（每股），標的分布取最接近到期天數的期間（不押方向）
        days = r["T"] * 252  # r 是 Series：.T 會變成轉置，要用 ["T"]
        h = nearest_h(days)
        rl, ml = score.dist_long[sid][h]
        ST = r.S * (1 + rl)
        payoff = (np.maximum(ST - r.K, 0) if r.call else np.maximum(r.K - ST, 0)) * (1 - TAX)
        pe = payoff / (r.ask / r.ratio) - 1
        # 持有 h 天的樣本在相鄰月份高度重疊：以約 h 天（h/21 個月）為一個區塊抽樣，避免高估可行機率
        mint = np.array([x.year * 12 + x.month for x in ml])
        block = (mint - mint.min()) // max(1, round(h / 21))
        ub, bi = np.unique(block, return_inverse=True)
        pm = pd.Series(pe).groupby(bi).mean().to_numpy()
        rng = side_rng(sid, "expiry-call" if call else "expiry-put")
        Wl = rng.multinomial(len(ub), np.full(len(ub), 1 / len(ub)), size=1000) / len(ub)
        expiry = {"days": int(round(days)), "h": h, "blocks": int(len(ub)), "vol": vol_to_expiry(score.dist_long[sid], days),
                  "feasibility": float(((Wl @ pm) > 0).mean()), "mean": float(pm.mean()), "median": float(np.median(pe)),
                  "p_win": float((pe > 0).mean())}
        return {"expiry": expiry, "stock_id": sid, "stock_name": stock_names.get(sid, ""), "side": "看多" if call else "看空",
                "chance": chance(sid, call), "chance_raw": chance(sid, call, 1), "chance_base": None if base is None else (base if call else 1 - base),
                "spot": float(spot[sid]), "pred_vol": float(vol[sid]),
                "feasibility": float(feas[k]), "mean": float(mean[k]), "p_win": float(pwin[k]), "candidates": int(len(legs)),
                "leg": {"code": r.權證代號, "name": r.權證簡稱, "type": r.權證類型, "strike": float(r.K), "ratio": float(r.ratio),
                        "last_day": str(r.last_day.date()), "bid": float(r.bid), "ask": float(r.ask), "iv_ask": float(r.iv_ask),
                        "moneyness": float(r.money), "volume": float(r.volume), "bid_size": float(r.bid_size),
                        "ask_size": float(r.ask_size)}}

    top, pools = [], {}
    for call, side in ((True, "看多"), (False, "看空")):
        # 和頁面的 directionTop 相同：同一色系裡，往這個方向的機會由高到低；同分照原始比例，再照代號
        ranked = sorted((sid for sid, sides in sides_of.items() if call in sides and sid in ups and agree(sid, call)),
                        key=lambda sid: (-round(chance(sid, call), 4), -chance(sid, call, 1), sid))
        pools[side] = len(ranked)
        top += [pick(sid, call) for sid in ranked[:TOP]]  # 權證貴不貴不影響（2026-12-07 起）
    # 參考（2026-12-15，使用者問「為什麼没有對應的認售權証?請修正」）：一邊的色系一檔都沒有時（例如沒有綠色系燈號的股票），
    # 另外列灰燈的股票裡往那個方向的機會最高的 10 檔，和它們那一邊可行機率最高的權證（挑法和名單相同，只是不限色系）。
    # 不是名單：灰燈的機會和平常差不多，沒有驗證過的優勢；不放進 top、不做紙上交易，頁面和大腦標「只供參考」
    reference = {}
    for call, side in ((True, "看多"), (False, "看空")):
        if pools[side]:
            continue
        gray = sorted((sid for sid, sides in sides_of.items() if call in sides and sid in ups and lights.get(sid) == 0),
                      key=lambda sid: (-round(chance(sid, call), 4), -chance(sid, call, 1), sid))
        reference[side] = [pick(sid, call) for sid in gray[:TOP]]
        for c in reference[side]:
            print(f"  參考（灰燈）｜{side}｜一個月往這個方向的機會 {c['chance']:.1%}｜可行 {c['feasibility']:.0%}｜"
                  f"{c['stock_id']} {c['stock_name']}｜{c['leg']['code']} {c['leg']['name']}（賣價 {c['leg']['ask']}）")
    for c in top:
        print(f"  方向型｜{c['side']}｜一個月往這個方向的機會 {c['chance']:.1%}｜可行 {c['feasibility']:.0%}｜獲利 {c['p_win']:.0%}｜"
              f"平均 {c['mean']:+.1%}｜{c['stock_id']} {c['stock_name']}｜{c['leg']['code']} {c['leg']['name']}"
              f"（賣價 {c['leg']['ask']}，隱波 {c['leg']['iv_ask']:.0%}，成交 {c['leg']['volume']:.0f} 張）")
    ties = {side: sum(1 for sid in ups if agree(sid, call) and round(chance(sid, call), 4) == round(top_side[0]["chance"], 4))
            for side, call, top_side in (("看多", True, [c for c in top if c["side"] == "看多"]), ("看空", False, [c for c in top if c["side"] == "看空"]))
            if top_side}
    return {"rule": DIR_RULE, "horizon_days": DIR_HORIZON, "base": base, "stocks": len(sides_of), "top": top, "each": each,
            "reference": reference,
            # 和第一名同分的股票有幾檔（校正後最高 65%，常常很多檔同分；同分照原始比例排，沒有驗證過）
            "ties": ties,
            # 候選：紅色系、有符合條件的認購（看多）／綠色系、有符合條件的認售（看空）的股票數
            "calls_pool": pools["看多"], "puts_pool": pools["看空"],
            "light_rule": True, "light_kind": "future", "light_as_of": light_as_of,
            "note": "做法：和操作建議的做多、做空名單同樣的挑法（紅色系燈號的股票裡一個月後上漲的機會最高的買認購，"
                    "綠色系燈號的股票裡一個月後下跌的機會最高的買認售，各前 10 檔；灰的兩邊都不挑；沒有符合條件權證的跳過）。"
                    "方向機率有歷史驗證，但分辨力很弱；一週的機會 2026-12-09 檢驗沒有通過，所以用一個月的。"
                    "權證貴不貴不影響挑哪幾檔（你要求的，2026-12-07 起：只看方向）；可行機率不押方向，只看權證本身貴不貴，只供參考；"
                    "假設權證的貴度不變；機率沒算手續費。"}


def dir_paper_update(db, qd: str, q: dict, spot: dict, top: list[dict]) -> str:
    """方向型名單的紙上交易：下一個交易日收盤以賣價進場，持有 H 個交易日後收盤以買價賣出；同時記錄標的價格，檢查方向是否猜對。
    每筆記下持有天數與挑法（2026-12-09 起照方向機率挑、12-04 到 12-08 照虛線挑，都放 15 天；之前 20 天、照方向模型挑），
    各自照記下的天數結算。pred_p_dir 是一個月往這個方向的機會（照方向機率挑起）。"""
    db.executescript(DIR_SCHEMA)
    add_columns(db)
    cal = [r[0] for r in db.execute("SELECT DISTINCT date FROM warrant_quotes ORDER BY date")]
    pos = {d: i for i, d in enumerate(cal)}
    for sd, rank, code, sid in db.execute("SELECT signal_date, rank, code, stock_id FROM warrant_dir_paper WHERE status = '待進場' AND signal_date < ?",
                                          (qd,)).fetchall():
        a = q.get(code, {}).get("ask")
        if a:
            db.execute("UPDATE warrant_dir_paper SET status = '持有中', entry_date = ?, entry = ?, entry_spot = ? WHERE signal_date = ? AND rank = ?",
                       (qd, a, spot.get(sid), sd, rank))
        else:
            db.execute("UPDATE warrant_dir_paper SET status = '無法進場' WHERE signal_date = ? AND rank = ?", (sd, rank))
    settled = 0
    for sd, rank, code, sid, ed, e, hd in db.execute("SELECT signal_date, rank, code, stock_id, entry_date, entry, hold_days "
                                                     "FROM warrant_dir_paper WHERE status = '持有中'").fetchall():
        held = pos.get(qd, len(cal)) - pos.get(ed, len(cal))
        b = q.get(code, {}).get("bid")
        if held < hd or (b is None and held < hd + SETTLE_GRACE):
            continue
        db.execute("UPDATE warrant_dir_paper SET status = '已結算', exit_date = ?, exit = ?, exit_spot = ?, net = ? WHERE signal_date = ? AND rank = ?",
                   (qd, b or 0.0, spot.get(sid), (b or 0.0) * (1 - TAX) / e - 1, sd, rank))
        settled += 1
    db.executemany("INSERT OR IGNORE INTO warrant_dir_paper (signal_date, rank, stock_id, code, side, pred_feasibility, pred_mean, pred_p_win, "
                   "pred_p_dir, hold_days, rule, status) VALUES (?,?,?,?,?,?,?,?,?,?,?, '待進場')",
                   [(qd, k + 1, c["stock_id"], c["leg"]["code"], c["side"], c["feasibility"], c["mean"], c["p_win"], c.get("chance"), H, DIR_RULE)
                    for k, c in enumerate(top)])
    db.commit()
    return f"方向型紙上交易：今天結算 {settled} 筆，新增名單 {len(top)} 檔"


def _f(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def _dir_stats(t: pd.DataFrame) -> dict:
    done = t[t["status"] == "已結算"].copy()
    out = {"first_signal": t["signal_date"].min(), "last_signal": t["signal_date"].max(), "pending": int((t["status"] == "待進場").sum()),
           "holding": int((t["status"] == "持有中").sum()), "failed": int((t["status"] == "無法進場").sum()), "settled": int(len(done)),
           "hold_days": int(t["hold_days"].max())}
    if len(done):
        move = done["exit_spot"] / done["entry_spot"] - 1
        done["dir_ok"] = np.where(done["side"] == "看多", move > 0, move < 0)
        months = pd.to_datetime(done["signal_date"]).dt.to_period("M")
        by_month = done.groupby(months)["net"].mean().to_numpy()
        out.update({"mean": _f(done["net"].mean()), "win": _f((done["net"] > 0).mean()), "dir_ok": _f(done["dir_ok"].mean()),
                    "pred_mean": _f(done["pred_mean"].mean()), "pred_p_win": _f(done["pred_p_win"].mean()),
                    "pred_p_dir": _f(done["pred_p_dir"].mean()), "months": int(len(by_month)),
                    "feasibility": fs.boot_p(by_month) if len(by_month) >= 6 else None})
    return out


def dir_paper_summary(con) -> dict:
    """方向型名單紙上交易的結果：實際 vs 模型預估，以及方向猜對的比例。
    只算現在的挑法（照方向機率、放 15 天）；之前的挑法（照虛線、照方向模型）各自放在 olds（照舊結算，不混在一起）。"""
    try:
        t = pd.read_sql("SELECT * FROM warrant_dir_paper", con)
    except Exception:  # noqa: BLE001
        return {}
    if t.empty:
        return {}
    if "rule" not in t.columns:  # 還沒跑過 2026-12-04 以後的每日更新
        t = t.assign(rule="方向模型", hold_days=20)
    cur = t[t["rule"] == DIR_RULE]
    out = _dir_stats(cur) if len(cur) else {}
    olds = [{"rule": RULE_NAMES.get(r, r), **_dir_stats(g)} for r, g in t[t["rule"] != DIR_RULE].groupby("rule", sort=False)]
    if olds:
        out["olds"] = sorted(olds, key=lambda o: o["first_signal"], reverse=True)  # 新的在前
    return out


def _num(x, d: int = 2):
    return None if x is None or pd.isna(x) else round(float(x), d)


LIST_FIELDS = ["代號", "名稱", "認購", "履約價", "最後交易日", "價內外", "買價", "賣價", "成交張數", "原因", "收盤價"]


def stock_lists(allw: pd.DataFrame, as_of: str | None, stock_names: dict, otc_quotes: bool | None = None) -> dict:
    """每個標的還在交易的全部權證：檔數和各原因的檔數（放進 warrants_top.json）；逐檔清單另存 LIST_OUT（頁面一次只讀一檔）。
    2026-12-15 起所有標的都有（選股範圍和比較圖以外的只列出）；names 是每個標的的名稱（頁面的「查權證」用代號或名稱找）。"""
    order = {k: i for i, k in enumerate(REASONS)}
    mapped = allw.dropna(subset=["stock_id"])
    labels = mapped.groupby("stock_id")["標的證券/指數"].first().astype(str).str.strip()
    groups = dict(tuple(mapped.groupby("stock_id")))
    counts, rows, names = {}, {}, {}
    for sid in sorted(set(groups) | chart_stocks()):
        g = groups.get(sid, allw.iloc[0:0])
        g = g.iloc[np.lexsort((g["權證代號"].to_numpy(), g["reason"].map(order).to_numpy()))]
        names[sid] = stock_names.get(sid) or labels.get(sid, "")
        counts[sid] = {"name": names[sid], "total": int(len(g)), "calls": int(g["call"].sum()),
                       "puts": int(len(g) - g["call"].sum()), "model": bool(g["in_model"].eq(True).any()),
                       "counts": {k: int(n) for k, n in g["reason"].value_counts().items()}}
        rows[sid] = [[r.權證代號, r.權證簡稱, int(r.call), _num(r.K), str(r.last_day.date()), _num(r.money, 4),
                      _num(r.bid), _num(r.ask), _num(r.volume, 0), r.reason, _num(getattr(r, "close", None))] for r in g.itertuples()]
    # otc_quotes：清單裡的上櫃權證有沒有另外查買賣價（官方收盤資料沒有；沒查的話頁面要說）
    LIST_OUT.write_text(json.dumps({"as_of": as_of, "reasons": REASONS, "fields": LIST_FIELDS, "otc_quotes": otc_quotes, "names": names, "stocks": rows},
                                   ensure_ascii=False, separators=(",", ":")))
    print(f"已寫入 {LIST_OUT}：{len(rows)} 個標的、{sum(len(v) for v in rows.values()):,} 檔權證", flush=True)
    return counts


def finish(con, allw: pd.DataFrame, spot: dict, vol: dict, quote_date, stock_names: dict, off: dict | None = None,
           otc_quotes: bool | None = None) -> dict:
    """算機率（跨式、方向型、每檔股票的前 5 名）只用選股範圍內、符合條件的權證；每檔股票的全部權證和原因另外整理（頁面的權證清單）。"""
    full = "reason" in allw.columns  # 2026-12-03 以前的暫存只有符合條件的權證，沒有全部的清單
    if not full:
        allw = allw.assign(reason=OK, in_model=True)
    w = allw[(allw["reason"] == OK) & allw["in_model"].eq(True)].copy()
    w["T1"] = w["T"] - H / 252  # 賣出時離到期還剩的時間（年）
    out = score(con, w, spot, vol, quote_date, stock_names)
    out["directional"] = directional(w, spot, vol, stock_names)
    out["reasons"] = REASONS
    out["by_stock"] = stock_lists(mark_listing(fill_official(allw, off), off) if off else allw, out["as_of"], stock_names, otc_quotes) if full else None
    return out


def load_basic(con, data_date: str, mi_tables: list[dict]) -> pd.DataFrame:
    """上市、上櫃的權證基本資料，加上標的代號（map_underlying）、認購或認售、最新履約價、行使比例（每一單位權證換幾股）、最後交易日。"""
    basic = pd.concat([pd.DataFrame(get_json(url)).assign(ex=ex) for ex, url in BASIC.items()], ignore_index=True)
    basic["stock_id"] = map_underlying(basic, con, underlying_codes(data_date, mi_tables))
    basic["call"] = basic["權證類型"] == "認購"
    basic["K"] = pd.to_numeric(basic["最新履約價格(元)/履約指數"], errors="coerce")
    basic["ratio"] = pd.to_numeric(basic["最新標的履約配發數量(每仟單位權證)"], errors="coerce") / 1000
    basic["last_day"] = basic["最後交易日"].map(roc)
    return basic


def main() -> None:
    con = sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True)
    # 代號 → 名稱（同名的新舊代號各自保留，例如億豐 8464／9915）
    stock_names = dict(con.execute("SELECT stock_id, name FROM securities WHERE market IN ('twse', 'tpex')").fetchall())
    if "--relist" in sys.argv and CACHE.exists():
        # 重新查詢全部權證（使用者 2026-12-14「再重新查詢個股權證資料」、12-15「再重新查詢完整的權証資料」）：重抓權證基本資料和
        # 那天的官方收盤資料。選股範圍和比較圖上、上次評估過的沿用上次的條件和報價（不改機率），已經不在官方資料的拿掉；
        # 其他標的的、上次還沒有的新權證只列出。不連即時報價、不動紙上交易和資料庫；重寫清單、warrants_top.json 的每檔檔數和暫存
        allw, spot, vol, quote_date = pd.read_pickle(CACHE)
        qd = f"{quote_date[:4]}-{quote_date[4:6]}-{quote_date[6:]}"
        mi = mi_index_tables(qd)
        basic = load_basic(con, qd, mi)
        off, otc = official_close(qd, mi)
        old, old_otc = load_official(quote_date)
        for c, v in (old or {}).items():  # 之前另外查的上櫃權證買賣價（上櫃收盤行情沒有的）留著
            for k in ("bid", "ask", "bid_size", "ask_size"):
                if v.get(k) is not None and off.get(c, {}).get(k) is None:
                    off.setdefault(c, {})[k] = v[k]
        otc = otc or bool(old_otc)
        today = pd.Timestamp(date.today())
        alive = basic[basic["last_day"] >= today]
        known = allw[(allw["in_model"].eq(True) | allw["stock_id"].isin(chart_stocks())) & allw["權證代號"].isin(set(alive["權證代號"]))]
        new = alive[~alive["權證代號"].isin(set(known["權證代號"])) & alive["stock_id"].notna()]
        scope_ids = set(known["stock_id"]) | chart_stocks()
        under = under_close(qd, con)
        late = list_only(new[new["stock_id"].isin(scope_ids)], under, today, rest="late")
        rest = list_only(new[~new["stock_id"].isin(scope_ids)], under, today)
        full = pd.concat([known, late, rest], ignore_index=True)
        pd.to_pickle((quote_date, off, otc), OFF_CACHE)
        pd.to_pickle((full, spot, vol, quote_date), CACHE)
        counts = stock_lists(mark_listing(fill_official(full, off), off), qd, stock_names, otc)
        if OUT.exists():
            out = json.loads(OUT.read_text())
            out["by_stock"] = counts
            OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        print(f"重新查詢 {qd}：選股範圍和比較圖上的 {len(known):,} 檔沿用上次的條件；新查到的 {len(late):,} 檔；"
              f"其他標的的 {len(rest):,} 檔（{rest['stock_id'].nunique()} 個標的）", flush=True)
        return
    if "--cached" in sys.argv and CACHE.exists():  # 重算機率時沿用上次抓的報價（不再連線證交所，也不更新紙上交易）
        allw, spot, vol, quote_date = pd.read_pickle(CACHE)
        paper, dir_summary = paper_summary(con), dir_paper_summary(con)
        out = finish(con, allw, spot, vol, quote_date, stock_names, *load_official(quote_date))
        out["paper"], out["directional_paper"] = paper, dir_summary
        OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
        return
    latest_uni = con.execute("SELECT MAX(rebalance_date) FROM universe").fetchone()[0]
    universe = {r[0] for r in con.execute("SELECT stock_id FROM universe WHERE rebalance_date = ? AND rank IS NOT NULL", (latest_uni,))}
    pred_date, = con.execute("SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20'").fetchone()
    vol = dict(con.execute("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20' AND date = ? "
                           "ORDER BY model_version", (pred_date,)).fetchall())
    data_date, = con.execute("SELECT MAX(date) FROM daily_bars WHERE stock_id = 'TAIEX'").fetchone()

    mi_tables = mi_index_tables(data_date)
    basic = load_basic(con, data_date, mi_tables)
    market = dict(con.execute("SELECT stock_id, market FROM securities").fetchall())
    ex_of = {**dict(zip(basic["權證代號"], basic["ex"])), **{s: "otc" if m == "tpex" else "tse" for s, m in market.items()}}
    db = sqlite3.connect(s1.DB, timeout=120)
    db.executescript(SCHEMA)
    add_columns(db)
    cols = {r[1] for r in db.execute("PRAGMA table_info(warrant_quotes)")}
    for c in ("volume", "bid_size", "ask_size"):
        if c not in cols:
            db.execute(f"ALTER TABLE warrant_quotes ADD COLUMN {c} REAL")
    open_codes = {c for row in db.execute("SELECT call_code, put_code FROM warrant_paper WHERE status IN ('待進場', '持有中')") for c in row}
    # 方向型紙上交易待進場、持有中的也要報價（2026-12-15 起；之前漏了：不再符合篩選的權證拿不到報價，待進場的會記成無法進場，持有中的到期後會以 0 結算）
    if db.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = 'warrant_dir_paper'").fetchone():
        open_codes |= {r[0] for r in db.execute("SELECT code FROM warrant_dir_paper WHERE status IN ('待進場', '持有中')")}
    held = basic[basic["權證代號"].isin(open_codes)].copy()  # 紙上交易持有中的權證：即使不再符合篩選也要報價
    today = pd.Timestamp(date.today())
    model_ids = universe & set(vol)  # 只有這些算機率（要有風險模型的預測波動）
    # 每檔股票還在交易的全部權證（選股範圍內的，和比較圖上的，含自選清單的 ETF）；每檔記第一個不符合的條件（REASONS 的順序）
    alive = basic[basic["last_day"] >= today]
    scope = alive["stock_id"].isin(model_ids | chart_stocks())
    allw = alive[scope].copy()
    # 其他標的的權證（2026-12-15 起，使用者要求「重新查詢完整的權証資料」）：只列出，最後補上收盤資料和條件（list_only）
    others = alive[~scope & alive["stock_id"].notna()].copy()
    allw["in_model"] = allw["stock_id"].isin(model_ids)
    allw["reason"] = None
    allw.loc[~kind_ok(allw), "reason"] = "kind"
    allw.loc[allw["reason"].isna() & ((allw["last_day"] - today).dt.days < MIN_DAYS), "reason"] = "days"
    ids = sorted(allw["stock_id"].unique())
    spot = {x: q for x, q in ((r[0], r[1]) for r in con.execute(
        f"SELECT stock_id, close FROM daily_bars WHERE (stock_id, date) IN (SELECT stock_id, MAX(date) FROM daily_bars "
        f"WHERE stock_id IN ({','.join('?' * len(ids))}) GROUP BY stock_id)", ids))}
    # 標的今天的收盤（即時報價；資料庫要晚上才更新）
    live = quotes([f"{s}" for s in ids], ex_of)
    # 報價日期要和資料日期相同：盤中（或開盤前試撮、漏跑後隔天補跑）的報價比資料新，用了會讓紙上交易以盤中價格進出。
    # 先用標的的報價檢查，不必再抓上千檔權證的報價
    if newer := newer_than_data(con, next((v["date"] for v in live.values() if v.get("date")), None)):
        print(newer)
        return
    for s in ids:
        q = live.get(s, {})
        if q.get("last"):
            spot[s] = q["last"]
        elif q.get("bid") and q.get("ask"):
            spot[s] = (q["bid"] + q["ask"]) / 2
    allw["S"] = allw["stock_id"].map(spot)
    allw["money"] = np.where(allw["call"], allw["S"] / allw["K"] - 1, allw["K"] / allw["S"] - 1)
    allw.loc[allw["reason"].isna() & (allw["S"].isna() | ~allw["K"].gt(0) | ~allw["ratio"].gt(0)), "reason"] = "data"
    allw.loc[allw["reason"].isna() & (allw["money"].abs() > MAX_MONEY), "reason"] = "money"
    w = allw[allw["reason"].isna()]
    print(f"上市＋上櫃權證 {len(basic):,} 檔；標的在選股範圍內或比較圖上、還在交易的 {len(allw):,} 檔；一般型（含掛牌當天重設的重設型）、"
          f"距到期 ≥ {MIN_DAYS} 天、價內外 ±{MAX_MONEY:.0%}：{len(w):,} 檔", flush=True)

    q = quotes(sorted(set(w["權證代號"]) | open_codes), ex_of)
    quote_date = next((v["date"] for v in q.values() if v.get("date")), None)
    if quote_date is None:
        print("沒有取得權證報價，略過")
        return
    qd = f"{quote_date[:4]}-{quote_date[4:6]}-{quote_date[6:]}"
    if newer := newer_than_data(con, quote_date):
        print(newer)
        return
    # 保存當天所有報價過的權證（含紙上交易持有中的），累積自己的歷史資料
    allq = pd.concat([w, held[~held["權證代號"].isin(w["權證代號"])]])
    allq["S"] = allq["stock_id"].map(spot)
    for k in ("bid", "ask", "last", "volume", "bid_size", "ask_size"):
        allq[k] = allq["權證代號"].map(lambda c, k=k: q.get(c, {}).get(k))
    allq["T"] = (allq["last_day"] - today).dt.days / 365
    for side in ("bid", "ask"):
        allq[f"iv_{side}"] = [implied(x / r, S, K, T, c) if x and x > 0 and S and S == S and r > 0 else float("nan")
                              for x, r, S, K, T, c in zip(allq[side], allq["ratio"], allq["S"], allq["K"], allq["T"], allq["call"])]
    n = save_quotes(db, qd, allq.dropna(subset=["stock_id", "K", "ratio"]))
    db.commit()
    print(f"已保存 {qd} 權證報價 {n:,} 筆（warrant_quotes）", flush=True)
    lw = allq[allq["權證代號"].isin(w["權證代號"])].copy()
    lw["reason"] = liquidity_reason(lw)
    allw = pd.concat([allw[allw["reason"].notna()], lw], ignore_index=True)
    print(f"有買賣報價、價差 ≤ {MAX_SPREAD:.0%}、當天成交 ≥ {MIN_VOLUME} 張、買賣各掛 ≥ {MIN_DEPTH} 張："
          f"{int(((allw['reason'] == OK) & allw['in_model'].eq(True)).sum()):,} 檔（選股範圍內，算機率用）", flush=True)
    off, otc = official_close(qd, mi_tables if qd == data_date else mi_index_tables(qd))
    if not otc:  # 上櫃收盤行情沒有買賣價時，照舊另外查即時報價（只查選股範圍和比較圖上的上櫃權證）
        otc = otc_list_quotes(allw, q, ex_of, quote_date, off)
    pd.to_pickle((quote_date, off, otc), OFF_CACHE)
    others = list_only(others, under_close(qd, con), today)
    print(f"其他標的的權證 {len(others):,} 檔（{others['stock_id'].nunique()} 個標的）：只列出收盤資料，不算機率", flush=True)
    allw = pd.concat([allw, others], ignore_index=True)
    pd.to_pickle((allw, spot, vol, quote_date), CACHE)
    out = finish(con, allw, spot, vol, quote_date, stock_names, off, otc)
    for m in paper_update(db, qd, q, out["top"]):
        print(m)
    print(dir_paper_update(db, qd, q, spot, out["directional"].get("top", [])))
    out["paper"] = paper_summary(db)
    out["directional_paper"] = dir_paper_summary(db)
    db.close()
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    print(f"已寫入 {OUT}")


def score(con, w, spot, vol, quote_date, stock_names) -> dict:
    """每檔標的找出最好的「認購＋認售」配對（Delta 中性），依可行機率排序。"""
    dist = forward_returns(con, {s: vol[s] for s in w["stock_id"].unique()})
    con.close()
    score.dist = dist  # 方向型名單沿用同一個報酬分布
    score.dist_long = forward_returns_long(sqlite3.connect(f"file:{s1.DB}?mode=ro", uri=True), {s: vol[s] for s in w["stock_id"].unique()})
    rng = np.random.default_rng(0)
    best = []
    for sid, g in w.groupby("stock_id"):
        calls, puts = g[g["call"]], g[~g["call"]]
        if calls.empty or puts.empty:
            continue
        rets, months = dist[sid]
        S1 = g["S"].iloc[0] * (1 + rets)

        def values(legs):
            # 每一股（標的）的成本與 H 日後的賣出價值（扣交易稅，不計手續費）
            cost = (legs["ask"] / legs["ratio"] * (1 + FEE)).to_numpy()
            val = np.vstack([bs_vec(S1, r.K, r.T1, r.iv_bid, r.call) * (1 - TAX - FEE) for r in legs.itertuples()])
            return cost, val

        cc, vc = values(calls)
        cp, vp = values(puts)
        # Delta 中性：每對應 1 股認購配 Δc／|Δp| 股認售，股價小幅變動時兩邊盈虧互抵（Δ 用買進時的隱含波動率）
        dc = np.array([delta(r.S, r.K, r.T, r.iv_ask, True) for r in calls.itertuples()])
        dp = np.array([-delta(r.S, r.K, r.T, r.iv_ask, False) for r in puts.itertuples()])
        wc, wp = dp[None, :], dc[:, None]  # 認購、認售各對應的股數（比例）
        um, mi = np.unique(months, return_inverse=True)
        G = np.zeros((len(months), len(um)))
        G[np.arange(len(months)), mi] = 1 / np.bincount(mi)[mi]
        mc, mp = vc @ G, vp @ G  # 每月平均價值
        X = ((wc[..., None] * mc[:, None, :] + wp[..., None] * mp[None, :, :])
             / (wc * cc[:, None] + wp * cp[None, :])[..., None] - 1)  # 每個配對、每月平均報酬
        W = rng.multinomial(len(um), np.full(len(um), 1 / len(um)), size=1000) / len(um)
        feas = ((X @ W.T) > 0).mean(axis=-1)
        mean = X.mean(axis=-1)
        k = np.lexsort((-mean.ravel(), -feas.ravel()))[0]
        a, b = np.unravel_index(k, feas.shape)
        pnl = (dp[b] * vc[a] + dc[a] * vp[b]) / (dp[b] * cc[a] + dc[a] * cp[b]) - 1
        best.append({"stock_id": sid, "legs": [calls.iloc[a], puts.iloc[b]], "delta": [float(dc[a]), float(-dp[b])], "feasibility": float(feas[a, b]), "mean": float(mean[a, b]),
                     "p_win": float((pnl > 0).mean()), "pairs": int(feas.size), "pred_vol": float(vol[sid])})
    best.sort(key=lambda x: (-x["feasibility"], -x["mean"]))

    # 依預測波動分組：高風險（預測波動最高的 10 檔，與「今日風險」頁相同）是否比較適合做跨式
    ranked_vol = sorted(vol, key=lambda s: -vol[s])
    tier = {s: ("最會漲跌的前 10 檔" if k < 10 else "第 11–30 名" if k < 30 else "其他") for k, s in enumerate(ranked_vol)}
    groups = []
    for name in ("最會漲跌的前 10 檔", "第 11–30 名", "其他"):
        xs = [b for b in best if tier.get(b["stock_id"]) == name]
        if not xs:
            continue
        gap = [np.mean([x["iv_ask"] for x in b["legs"]]) - b["pred_vol"] for b in xs]
        gap_t = [np.mean([x.iv_ask - vol_to_expiry(score.dist_long[x.stock_id], x["T"] * 252) for x in b["legs"]]) for b in xs]
        groups.append({"group": name, "stocks": len(xs), "pred_vol": float(np.mean([b["pred_vol"] for b in xs])),
                       "iv_gap": float(np.median(gap)), "iv_gap_expiry": float(np.median(gap_t)), "feasibility": float(np.mean([b["feasibility"] for b in xs])),
                       "mean": float(np.mean([b["mean"] for b in xs])), "share_80": float(np.mean([b["feasibility"] >= 0.8 for b in xs]))})

    def leg_info(r):
        return {"code": r.權證代號, "name": r.權證簡稱, "type": r.權證類型, "strike": float(r.K), "ratio": float(r.ratio),
                "last_day": str(r.last_day.date()), "bid": float(r.bid), "ask": float(r.ask),
                "iv_ask": float(r.iv_ask), "iv_bid": float(r.iv_bid), "moneyness": float(r.money),
                "volume": float(r.volume), "bid_size": float(r.bid_size), "ask_size": float(r.ask_size),
                "vol_to_expiry": vol_to_expiry(score.dist_long[r.stock_id], r["T"] * 252)}

    def suggested(legs, n_call, n_put):
        """符合張數比的最少張數與金額（不計手續費）。"""
        lots = [n_call, n_put]  # 最少張數（符合張數比）
        # 淨 Delta：股價漲 1 元時整組價值的變化，以「相當於幾股」表示（單邊的股數一併列出）
        side = lots[0] * 1000 * legs[0]["ratio"] * legs[0]["delta"]
        net = side + lots[1] * 1000 * legs[1]["ratio"] * legs[1]["delta"]
        return {"lots": lots, "cost": float(sum(n * x["ask"] * 1000 for n, x in zip(lots, legs))),
                "net_delta_shares": float(net), "side_delta_shares": float(side)}

    def item(b):
        legs = [leg_info(r) for r in b["legs"]]
        c, p = legs
        # Delta 中性的張數比：認購張數 × 行使比例 × Δc ＝ 認售張數 × 行使比例 × |Δp|（化成 10 以內的整數比）
        from fractions import Fraction
        dcall, dput = b["delta"]
        f = Fraction((-dput * p["ratio"]) / (dcall * c["ratio"])).limit_denominator(10)
        f = f if f > 0 else Fraction(1)
        c["delta"], p["delta"] = dcall, dput
        return {"stock_id": b["stock_id"], "stock_name": stock_names.get(b["stock_id"], ""), "spot": float(spot[b["stock_id"]]),
                "pred_vol": b["pred_vol"], "tier": tier.get(b["stock_id"]), "feasibility": b["feasibility"], "mean": b["mean"],
                "p_win": b["p_win"], "pairs": b["pairs"], "lot_ratio": [f.numerator, f.denominator], "legs": legs,
                **suggested(legs, f.numerator, f.denominator)}

    out = {"as_of": quote_date and f"{quote_date[:4]}-{quote_date[4:6]}-{quote_date[6:]}", "horizon": H,
           "candidates": int(len(w)), "stocks": len(best), "pairs": int(sum(b["pairs"] for b in best)),
           "note": "權證沒有免費的歷史價格，這頁的機率是模型推算的：股價的漲跌用過去「漲跌幅度相近」的股票來模擬（不猜方向），"
                   "假設權證的貴度不變；兩邊張數配好、不押方向；機率沒算手續費。",
           "groups": groups, "top": [item(b) for b in best[:TOP]], "all": [item(b) for b in best]}
    print(f"候選 {len(w):,} 檔、{len(best)} 檔標的、配對 {out['pairs']:,} 個；前 {TOP}：")
    for c in out["top"]:
        legs = "＋".join(f"{x['code']} {x['name']}（賣價 {x['ask']}，隱波 {x['iv_ask']:.0%}）" for x in c["legs"])
        print(f"  可行 {c['feasibility']:.0%}｜獲利 {c['p_win']:.0%}｜平均 {c['mean']:+.1%}｜{c['stock_id']} {c['stock_name']} "
              f"預測波動 {c['pred_vol']:.0%}（{c['tier']}）｜{legs}｜張數比 {c['lot_ratio'][0]}:{c['lot_ratio'][1]}")
    for g in groups:
        print(f"  [{g['group']}] {g['stocks']} 檔，預測波動 {g['pred_vol']:.0%}，隱波−預測波動 中位數 {g['iv_gap']:+.0%}，"
              f"最佳配對可行機率平均 {g['feasibility']:.0%}（≥80% 的比例 {g['share_80']:.0%}），平均報酬 {g['mean']:+.1%}")
    x = next((c for c in out["all"] if c["stock_id"] == "3443"), None)
    if x:
        print(f"  3443 創意：第 {out['all'].index(x) + 1} 名，可行 {x['feasibility']:.0%}、平均 {x['mean']:+.1%}、"
              + "＋".join(f"{l['code']}（{l['ask']}，隱波 {l['iv_ask']:.0%}）" for l in x["legs"]))
    return out

if __name__ == "__main__":
    # 2026-12-26 起停用：價格改用准許程式讀的來源（docs/DATA_SOURCES.md），現在的做法是 `fincial warrants`
    # （上櫃是授權的收盤報價，上市的是估計價；docs/preregistration/warrant_estimate.md）。這個檔只留著當紀錄
    raise SystemExit("已停用：請改用 fincial warrants")

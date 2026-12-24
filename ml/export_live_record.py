"""每晚把「無法重做」的實際紀錄另外存一份到 WSL 以外的資料夾。

資料庫的完整備份（fincial backup）和資料庫放在同一顆 WSL 虛擬硬碟；WSL 壞掉時會一起不見。
市場資料可以重新從 FinMind 下載，但上線後每天記下的東西無法重做（事後重算等於看過答案），所以另外存一份：
預測對帳、燈號、紙上交易、權證報價與權證紙上交易、實際結果檢討的存檔、風險模型每天的預測（不含可以重算的回測）與模型規格。

設定（不放進 git）：data/live_backup.json，例如 {"dir": "/mnt/c/Users/<帳號>/Documents/fincial-backup", "keep": 7}
輸出：<dir>/fincial_live_record_YYYY-MM-DD.db.gz（SQLite，gzip 壓縮），保留最近 keep 份；另寫一份 讀我.txt。

用法：ml/.venv/bin/python ml/export_live_record.py
"""

from __future__ import annotations

import gzip
import json
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, "ml")
import stock_model as s1  # noqa: E402

CONFIG = Path("data/live_backup.json")
PREFIX = "fincial_live_record_"
# (表格, 篩選條件)：只存無法重做的部分
TABLES = [
    ("prediction_log", ""), ("light_log", ""), ("turn_curve_log", ""), ("stock_rank_log", ""), ("market_light_log", ""), ("live_review_snapshots", ""),
    ("paper_strategies", ""), ("paper_signals", ""), ("paper_lots", ""), ("paper_status", ""),
    ("warrant_quotes", ""), ("warrant_paper", ""), ("warrant_dir_paper", ""),
    ("risk_predictions", "WHERE model_version != 'risk-v1-walkforward'"), ("risk_models", ""),
]
README = """這個資料夾是 fincial 每晚自動存的「實際紀錄」備份（{today} 更新）。

裡面是每天記下、事後無法重做的資料：預測對帳、大盤與個股燈號、每檔接下來 30 天每一天的轉向機會、紙上交易、權證報價與權證紙上交易、
實際結果檢討的存檔、風險模型每天的預測。市場資料不在這裡（可以重新從 FinMind 下載）。

每個檔案是一天的完整快照（SQLite 資料庫，用 gzip 壓縮），只保留最近 {keep} 份；用最新的一份就好。
還原：解壓縮後，把裡面的表格放回 fincial 的資料庫（data/fincial.db），需要時請 Claude 協助。
"""


def main() -> None:
    if not CONFIG.exists():
        print(f"沒有設定備份資料夾（{CONFIG}），略過")
        return
    cfg = json.loads(CONFIG.read_text())
    dest, keep = Path(cfg["dir"]), int(cfg.get("keep", 7))
    dest.mkdir(parents=True, exist_ok=True)
    today = str(pd.Timestamp.now(tz="Asia/Taipei").date())
    with tempfile.TemporaryDirectory() as tmp:
        db = Path(tmp) / "live_record.db"
        con = sqlite3.connect(db)
        con.execute(f"ATTACH DATABASE 'file:{Path(s1.DB).resolve()}?mode=ro' AS src")
        counts = {}
        for table, where in TABLES:
            sql = con.execute("SELECT sql FROM src.sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
            if not sql:
                continue
            con.execute(sql[0])
            con.execute(f"INSERT INTO main.{table} SELECT * FROM src.{table} {where}")
            counts[table] = con.execute(f"SELECT COUNT(*) FROM main.{table}").fetchone()[0]
        con.commit()
        con.execute("DETACH DATABASE src")
        con.execute("VACUUM")
        ok = con.execute("PRAGMA integrity_check").fetchone()[0]
        con.close()
        if ok != "ok":
            raise SystemExit(f"匯出的資料庫檢查失敗：{ok}")
        # 先寫到暫存檔再改名：寫到一半斷掉也不會留下壞掉的備份
        out = dest / f"{PREFIX}{today}.db.gz"
        part = dest / f"{out.name}.part"
        with open(db, "rb") as f, gzip.open(part, "wb", compresslevel=6) as g:
            shutil.copyfileobj(f, g)
        part.replace(out)
    old = sorted(dest.glob(f"{PREFIX}*.db.gz"))[:-keep]
    for f in old:
        f.unlink()
    (dest / "讀我.txt").write_text(README.format(today=today, keep=keep), encoding="utf-8")
    size = out.stat().st_size / 1e6
    print(f"已備份實際紀錄到 {out}（{size:.1f} MB）；保留最近 {keep} 份，刪除 {len(old)} 份舊的")
    print("、".join(f"{t} {n:,}" for t, n in counts.items()))


if __name__ == "__main__":
    main()

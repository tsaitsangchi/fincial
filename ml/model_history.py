"""模型重新訓練的紀錄：每次訓練的日期與驗證結果寫入 data/model_history.json（網頁健康檢查讀取）。

各模型的程式用 `stale(path, days)` 判斷要不要重訓（每日排程呼叫時加 --if-stale），訓練完用 `record(...)` 留下紀錄。
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

HISTORY = Path("data/model_history.json")
RETRAIN_DAYS = 30


def stale(path: Path, days: int = RETRAIN_DAYS) -> bool:
    """模型檔不存在、沒有訓練日期，或已超過 days 天 → 需要重訓。"""
    if not path.exists():
        return True
    try:
        trained = json.loads(path.read_text()).get("trained_on")
        return trained is None or (date.today() - date.fromisoformat(trained)).days >= days
    except (ValueError, OSError):
        return True


def record(model: str, passed: bool, metrics: dict) -> None:
    h = json.loads(HISTORY.read_text()) if HISTORY.exists() else {}
    h.setdefault(model, []).append({"date": str(date.today()), "passed": bool(passed), **metrics})
    h[model] = h[model][-24:]  # 保留最近 24 次
    HISTORY.write_text(json.dumps(h, ensure_ascii=False, indent=1))

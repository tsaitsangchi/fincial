"""把一批盲測決策加入 data/blind/decisions.json（已存在的期別不覆蓋）。用法：python ml/blind_add.py < batch.json"""
import json, sys
from pathlib import Path
p = Path("data/blind/decisions.json")
cur = json.loads(p.read_text()) if p.exists() else {}
new = json.load(sys.stdin)
for k, v in new.items():
    if k in cur:
        print(f"{k} 已存在，略過")
        continue
    assert len(v["long"]) == 10 and len(v["short"]) == 10 and not set(v["long"]) & set(v["short"]), k
    cur[k] = v
p.write_text(json.dumps(cur, ensure_ascii=False, indent=1))
print(f"已記錄 {len(cur)} 期")

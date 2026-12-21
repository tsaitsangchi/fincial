"""把 scikit-learn 的梯度提升樹（HistGradientBoostingClassifier）存成 JSON，給 Rust 算機率（crates/app/src/gbdt.rs）。

2026-12-21 使用者決定「樹存成檔、Rust 算」：訓練照舊用 Python，Rust 只用存下的樹算機率。
Rust 算出的機率和 scikit-learn 的 predict_proba 逐位元組相同（docs/RUST_MIGRATION.md）。

格式（一個 JSON 物件）：
- kind：固定 "sklearn-hgb-binary"（二元分類、沒有類別特徵）
- sklearn：訓練時的 scikit-learn 版本
- features：特徵欄名，照模型的順序
- baseline：起始值（log-odds）
- trees：每一棵樹的節點，照 scikit-learn 存的順序；分支 [特徵序號, 門檻, 缺值往左 1／0, 左邊節點, 右邊節點]
  （門檻是無限大時寫 "inf"：只把缺值分到右邊的分支），葉子 [值]
- 其他欄位（例如 key、資料日期）原樣保留，給呼叫的程式判斷是不是最新的

用法：ml/.venv/bin/python ml/gbdt_export.py data/paper_gbdt.pkl data/paper_gbdt.json
（pickle 可以是模型本身，或紙上交易存的 (key, 模型)）
"""

from __future__ import annotations

import json
import math
import pickle
import sys
from pathlib import Path

import sklearn

KIND = "sklearn-hgb-binary"


def _threshold(t: float):
    if math.isnan(t):
        raise ValueError("門檻是 NaN")
    return "inf" if t == math.inf else "-inf" if t == -math.inf else t


def tree_nodes(predictor) -> list[list]:
    out = []
    for n in predictor.nodes:
        if n["is_leaf"]:
            out.append([float(n["value"])])
        elif n["is_categorical"]:
            raise ValueError("有類別特徵的樹還不支援")
        else:
            out.append([int(n["feature_idx"]), _threshold(float(n["num_threshold"])), int(bool(n["missing_go_to_left"])),
                        int(n["left"]), int(n["right"])])
    return out


def to_dict(model, features: list[str] | None = None, **meta) -> dict:
    if model.n_trees_per_iteration_ != 1:
        raise ValueError("只支援二元分類")
    cat = getattr(model, "is_categorical_", None)
    if cat is not None and bool(cat.any()):
        raise ValueError("有類別特徵的模型還不支援")
    if features is None:
        features = [str(f) for f in model.feature_names_in_]
    if len(features) != model.n_features_in_:
        raise ValueError(f"特徵數不對：{len(features)} 個欄名、模型用 {model.n_features_in_} 個")
    return {"kind": KIND, "sklearn": sklearn.__version__, **meta, "features": list(features),
            "baseline": float(model._baseline_prediction.ravel()[0]),
            "trees": [tree_nodes(it[0]) for it in model._predictors]}


def save(model, path: Path, features: list[str] | None = None, **meta) -> None:
    """寫到暫存檔再換名字（寫到一半不會被讀到）。"""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(to_dict(model, features, **meta), ensure_ascii=False, separators=(",", ":")))
    tmp.replace(path)


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    obj = pickle.loads(Path(sys.argv[1]).read_bytes())
    meta = {}
    if isinstance(obj, tuple):  # 紙上交易：(key, 模型)
        key, obj = obj
        meta["key"] = list(key)
    save(obj, Path(sys.argv[2]), **meta)
    print(f"已存：{sys.argv[2]}（{len(obj._predictors)} 棵樹、{obj.n_features_in_} 個特徵）")


if __name__ == "__main__":
    main()

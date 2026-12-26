//! 梯度提升樹：訓練（`fincial_nn::hgb`，和 scikit-learn 1.9 的 HistGradientBoostingClassifier 同一套算法）、
//! 存成 JSON、用存下的樹算機率。2026-12-24 起訓練也用 Rust（使用者：「所有的程式都改rust版並優化」）；
//! 之前是 Python 訓練、存成檔給 Rust 算，檔案格式沒有變。
//!
//! 算機率和 scikit-learn 的 `predict_proba` 逐位元組相同（docs/RUST_MIGRATION.md）：
//! - 分數 = 0 + 起始值，再照樹的順序一棵一棵加上葉子值（`_raw_predict`、`_predict_iterations`）；
//! - 每個分支：缺值（NaN）照節點記的方向走，其餘「值 ≤ 門檻」往左（`_predict_one_from_raw_data`）；
//! - 機率 = 1 / (1 + exp(−分數))（scipy 的 `expit`；和 glibc 的 `exp` 算的逐位元相同，50 萬個值比過）。

use anyhow::{Context, Result, bail};
use fincial_nn::hgb::{self, Node, Params};
use serde_json::{Map, Value, json};
use std::path::Path;

pub const KIND: &str = "sklearn-hgb-binary";

#[derive(Debug, Clone)]
pub struct Gbdt {
    /// 特徵欄名，照模型的順序（`proba` 的輸入照這個順序）
    pub features: Vec<String>,
    pub baseline: f64,
    trees: Vec<Vec<Node>>,
    /// 檔案裡其他的欄位（例如 key、資料日期），給呼叫的程式判斷是不是最新的
    pub info: Map<String, Value>,
}

fn number(v: &Value, what: &str) -> Result<f64> {
    match v {
        Value::String(s) if s == "inf" => Ok(f64::INFINITY),
        Value::String(s) if s == "-inf" => Ok(f64::NEG_INFINITY),
        _ => v.as_f64().with_context(|| format!("{what} 不是數字：{v}")),
    }
}

fn index(v: &Value, what: &str) -> Result<usize> {
    v.as_u64().map(|i| i as usize).with_context(|| format!("{what} 不是序號：{v}"))
}

impl Gbdt {
    pub fn load(path: &Path) -> Result<Gbdt> {
        let text = std::fs::read_to_string(path).with_context(|| format!("讀不到 {}", path.display()))?;
        let v: Value = serde_json::from_str(&text).with_context(|| format!("{} 讀不懂", path.display()))?;
        Gbdt::from_value(v).with_context(|| format!("{} 不是能用的樹模型", path.display()))
    }

    pub fn from_value(v: Value) -> Result<Gbdt> {
        let Value::Object(mut obj) = v else { bail!("不是 JSON 物件") };
        if obj.get("kind").and_then(Value::as_str) != Some(KIND) {
            bail!("kind 不是 {KIND}");
        }
        let features: Vec<String> = obj
            .remove("features")
            .and_then(|f| serde_json::from_value(f).ok())
            .context("沒有特徵欄名")?;
        let baseline = number(obj.get("baseline").context("沒有起始值")?, "起始值")?;
        let Some(Value::Array(raw)) = obj.remove("trees") else { bail!("沒有樹") };
        let mut trees = Vec::with_capacity(raw.len());
        for (t, tree) in raw.iter().enumerate() {
            let nodes = tree.as_array().with_context(|| format!("第 {t} 棵樹不是陣列"))?;
            if nodes.is_empty() {
                bail!("第 {t} 棵樹是空的");
            }
            let mut out = Vec::with_capacity(nodes.len());
            for (i, n) in nodes.iter().enumerate() {
                let a = n.as_array().with_context(|| format!("第 {t} 棵樹第 {i} 個節點不是陣列"))?;
                let node = match a.len() {
                    1 => Node::Leaf(number(&a[0], "葉子值")?),
                    5 => {
                        let (feature, left, right) = (index(&a[0], "特徵")?, index(&a[3], "左邊")?, index(&a[4], "右邊")?);
                        // scikit-learn 照前序存：子節點一定在後面（也保證一定走得到葉子）
                        if feature >= features.len() || left <= i || right <= i || left >= nodes.len() || right >= nodes.len() {
                            bail!("第 {t} 棵樹第 {i} 個節點的序號不對");
                        }
                        let missing_left = match &a[2] {
                            Value::Bool(b) => *b,
                            x => index(x, "缺值方向")? != 0,
                        };
                        let threshold = number(&a[1], "門檻")?;
                        if threshold.is_nan() {
                            bail!("第 {t} 棵樹第 {i} 個節點的門檻是 NaN");
                        }
                        Node::Split { feature, threshold, missing_left, left, right }
                    }
                    _ => bail!("第 {t} 棵樹第 {i} 個節點的長度不對"),
                };
                out.push(node);
            }
            trees.push(out);
        }
        obj.remove("baseline");
        Ok(Gbdt { features, baseline, trees, info: obj })
    }

    /// 訓練：`cols[j]` 是 `features[j]` 的值（缺值是 NaN）、`y` 是 0 或 1；`info` 原樣存進檔案，用來判斷是不是最新的
    pub fn train(features: Vec<String>, cols: &[Vec<f64>], y: &[f64], p: Params, info: Map<String, Value>) -> Gbdt {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().div_ceil(2)).min(8);
        let t = hgb::fit(cols, y, p, threads);
        Gbdt { features, baseline: t.baseline, trees: t.trees, info }
    }

    /// 存成 [`Gbdt::load`] 讀得回來的檔（先寫暫存檔再改名）
    pub fn save(&self, path: &Path) -> Result<()> {
        let num = |v: f64| if v == f64::INFINITY { json!("inf") } else if v == f64::NEG_INFINITY { json!("-inf") } else { json!(v) };
        let trees: Vec<Vec<Value>> = self
            .trees
            .iter()
            .map(|t| {
                t.iter()
                    .map(|n| match *n {
                        Node::Leaf(v) => json!([num(v)]),
                        Node::Split { feature, threshold, missing_left, left, right } => json!([feature, num(threshold), u8::from(missing_left), left, right]),
                    })
                    .collect()
            })
            .collect();
        let mut obj = self.info.clone();
        obj.insert("kind".into(), json!(KIND));
        obj.insert("features".into(), json!(self.features));
        obj.insert("baseline".into(), num(self.baseline));
        obj.insert("trees".into(), json!(trees));
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&Value::Object(obj))?).with_context(|| format!("寫不了 {}", tmp.display()))?;
        Ok(std::fs::rename(&tmp, path)?)
    }

    pub fn n_trees(&self) -> usize {
        self.trees.len()
    }

    /// 分數（log-odds）：`x` 照 `features` 的順序
    pub fn raw(&self, x: &[f64]) -> f64 {
        assert_eq!(x.len(), self.features.len(), "特徵數不對");
        #[allow(clippy::identity_op)]
        let mut s = 0.0 + self.baseline; // np.zeros(...) += baseline
        for t in &self.trees {
            s += leaf(t, x);
        }
        s
    }

    /// 上漲（類別 1）的機率，同 `predict_proba(X)[:, 1]`
    pub fn proba(&self, x: &[f64]) -> f64 {
        expit(self.raw(x))
    }
}

fn leaf(nodes: &[Node], x: &[f64]) -> f64 {
    let mut i = 0;
    loop {
        match nodes[i] {
            Node::Leaf(v) => return v,
            Node::Split { feature, threshold, missing_left, left, right } => {
                let v = x[feature];
                i = if v.is_nan() {
                    if missing_left { left } else { right }
                } else if v <= threshold {
                    left
                } else {
                    right
                };
            }
        }
    }
}

/// scipy.special.expit：1 / (1 + exp(−z))
pub fn expit(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> Gbdt {
        // 兩棵樹：第一棵看特徵 0（門檻 0.5，缺值往右），第二棵看特徵 1（門檻無限大：只有缺值往右）
        let v = serde_json::json!({
            "kind": KIND, "sklearn": "1.9.1", "key": ["2026-12", 2], "features": ["a", "b"], "baseline": -0.25,
            "trees": [
                [[0, 0.5, 0, 1, 2], [0.125], [-0.375]],
                [[1, "inf", 1, 1, 2], [0.0625], [1.0]]
            ]
        });
        Gbdt::from_value(v).unwrap()
    }

    #[test]
    fn follows_thresholds_and_missing_values_like_sklearn() {
        let m = model();
        assert_eq!(m.n_trees(), 2);
        assert_eq!(m.info["key"], serde_json::json!(["2026-12", 2]));
        // 等於門檻往左；大於往右
        assert_eq!(m.raw(&[0.5, 1.0]), -0.25 + 0.125 + 0.0625);
        assert_eq!(m.raw(&[0.5000001, 1.0]), -0.25 - 0.375 + 0.0625);
        // 缺值：第一棵往右（缺值往左 = 0）；第二棵門檻無限大、缺值往左 = 1 → 往左
        assert_eq!(m.raw(&[f64::NAN, f64::NAN]), -0.25 - 0.375 + 0.0625);
        // 無限大的值 ≤ 無限大的門檻 → 往左
        assert_eq!(m.raw(&[0.0, f64::INFINITY]), -0.25 + 0.125 + 0.0625);
        assert_eq!(m.proba(&[0.0, 0.0]), 1.0 / (1.0 + (0.0625f64).exp()));
    }

    #[test]
    fn trains_saves_and_comes_back_the_same() {
        // 第一個線索大於 0 就是 1，缺值的也是 1；第二個是雜訊
        let a: Vec<f64> = (0..600).map(|i| if i % 9 == 0 { f64::NAN } else { f64::from(i % 41) - 20.0 }).collect();
        let b: Vec<f64> = (0..600).map(|i| f64::from(i * 13 % 57)).collect();
        let y: Vec<f64> = a.iter().map(|v| f64::from(u8::from(v.is_nan() || *v > 0.0))).collect();
        let p = Params { max_iter: 25, max_depth: 3, learning_rate: 0.2, min_samples_leaf: 20, l2: 1.0, seed: 0 };
        let info = json!({"key": ["2026-12", 2]}).as_object().unwrap().clone();
        let g = Gbdt::train(vec!["a".into(), "b".into()], &[a, b], &y, p, info);
        let path = std::env::temp_dir().join(format!("fincial-gbdt-{}.json", std::process::id()));
        g.save(&path).unwrap();
        let r = Gbdt::load(&path).unwrap();
        std::fs::remove_file(&path).unwrap();
        assert_eq!((&r.trees, r.baseline, &r.features, &r.info["key"]), (&g.trees, g.baseline, &g.features, &json!(["2026-12", 2])));
        assert!(r.proba(&[5.0, 1.0]) > 0.9 && r.proba(&[-5.0, 1.0]) < 0.1 && r.proba(&[f64::NAN, 1.0]) > 0.9);
    }

    #[test]
    fn rejects_broken_files() {
        let bad = |trees: Value| {
            Gbdt::from_value(serde_json::json!({"kind": KIND, "features": ["a"], "baseline": 0.0, "trees": trees})).is_err()
        };
        assert!(bad(serde_json::json!([[[0, 0.5, 0, 0, 2], [0.1], [0.2]]]))); // 指回自己
        assert!(bad(serde_json::json!([[[1, 0.5, 0, 1, 2], [0.1], [0.2]]]))); // 沒有這個特徵
        assert!(bad(serde_json::json!([[[0, 0.5, 0, 1, 5], [0.1], [0.2]]]))); // 超出範圍
        assert!(bad(serde_json::json!([[]])));
        assert!(!bad(serde_json::json!([[[0.3]]])));
        assert!(Gbdt::from_value(serde_json::json!({"kind": "x", "features": [], "baseline": 0.0, "trees": []})).is_err());
    }
}

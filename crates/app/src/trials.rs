//! 試驗帳本（docs/AI_BUILDS_AI.md、讀書第 20 節）：核心 AI 每考一次試就加一行，只能往後加，沒過的也記。
//!
//! 為什麼要記：同一份考題考越多次，碰巧考過的機會越大。知道一共考過幾次，才知道門檻要多高才算數（[`bar`]）。

use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

pub const FILE: &str = "trials.jsonl";
pub const READING: &str = "讀書";
pub const STOCK: &str = "個股";
pub const MARKET: &str = "大盤";
pub const OPTIONS: &str = "選擇權";

/// 一次考試
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Trial {
    pub at: String,
    /// 哪個核心（讀書、個股、大盤、選擇權……）
    pub core: String,
    /// 哪一種考題（同一種的才一起數，門檻才會跟著變高）
    pub exam: String,
    /// 換代、複查、檢驗、進化
    pub kind: String,
    /// 改了什麼
    pub what: String,
    /// 上考場以前，在開發用的資料上試了幾個
    #[serde(default, skip_serializing_if = "is_zero")]
    pub tried: usize,
    /// 比現在的好多少（考試自己的單位）、t 值、這一次的門檻
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diff: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bar: Option<f64>,
    /// 假考生（答案被調包的）和現在的比，t 是多少：要很差才對
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fake_t: Option<f64>,
    pub passed: bool,
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub note: String,
    /// 帳本開始（2026-12-24）以前的考試，照文件補登
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub late: bool,
}

fn is_zero(n: &usize) -> bool {
    *n == 0
}

/// 加一行（檔案只往後加，不改舊的）
pub fn append(dir: &Path, t: &Trial) -> Result<()> {
    let mut line = serde_json::to_string(t)?;
    line.push('\n');
    let mut f = fs::OpenOptions::new().create(true).append(true).open(dir.join(FILE)).context("打不開試驗帳本")?;
    f.write_all(line.as_bytes()).context("寫不進試驗帳本")
}

/// 讀整本帳（看不懂的行跳過）
pub fn load(dir: &Path) -> Vec<Trial> {
    fs::read_to_string(dir.join(FILE)).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// 這個核心、這一種考題，換代考過幾次了
pub fn count(all: &[Trial], core: &str, exam: &str) -> usize {
    all.iter().filter(|t| t.core == core && t.exam == exam && t.kind == "換代").count()
}

/// 考到第 `n` 次時 t 要多少才算過：全部碰巧過一次的機會仍然不到 2.5%（0.025 ÷ n，常態分布的右邊）
pub fn bar(n: usize) -> f64 {
    upper_normal(0.025 / n.max(1) as f64)
}

/// 右邊只剩 `p` 的地方（0 < p ≤ 0.5）：用二分法找，誤差小於 1e-9
fn upper_normal(p: f64) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 12.0f64);
    for _ in 0..60 {
        let mid = (lo + hi) / 2.0;
        if right_of(mid) > p { lo = mid } else { hi = mid }
    }
    (lo + hi) / 2.0
}

/// 標準常態大於 `x`（x ≥ 0）的機會：小的用級數、大的用連分數
fn right_of(x: f64) -> f64 {
    let density = (-x * x / 2.0).exp() / (2.0 * std::f64::consts::PI).sqrt();
    if x < 3.0 {
        let (mut term, mut sum, mut k) = (x, x, 1.0);
        while term > 1e-17 * sum && k < 200.0 {
            term *= x * x / (2.0 * k + 1.0);
            sum += term;
            k += 1.0;
        }
        0.5 - density * sum
    } else {
        let mut c = x;
        for k in (1..=60).rev() {
            c = x + f64::from(k) / c;
        }
        density / c
    }
}

/// 給頁面看的整理：每個核心考過幾次、過幾次，最近幾次
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Summary {
    pub total: usize,
    pub passed: usize,
    pub cores: Vec<(String, usize, usize)>,
    /// 開發時一共試過幾個配方或線索
    pub tried: usize,
    pub recent: Vec<Trial>,
}

pub fn summary(all: &[Trial], last: usize) -> Summary {
    let mut cores: Vec<(String, usize, usize)> = Vec::new();
    for t in all {
        match cores.iter_mut().find(|c| c.0 == t.core) {
            Some(c) => {
                c.1 += 1;
                c.2 += usize::from(t.passed);
            }
            None => cores.push((t.core.clone(), 1, usize::from(t.passed))),
        }
    }
    Summary {
        total: all.len(),
        passed: all.iter().filter(|t| t.passed).count(),
        cores,
        tried: all.iter().map(|t| t.tried).sum(),
        recent: all.iter().rev().take(last).cloned().collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_rises_with_the_number_of_trials() {
        for (n, want) in [(1, 1.959964), (2, 2.241403), (10, 2.807034), (50, 3.290527), (1000, 4.055627)] {
            assert!((bar(n) - want).abs() < 1e-5, "第 {n} 次：{}", bar(n));
        }
        assert_eq!(bar(0), bar(1));
        assert!((right_of(2.999_999) - right_of(3.0)).abs() < 1e-8, "兩種算法接得起來");
    }

    #[test]
    fn the_ledger_only_grows() {
        let dir = std::env::temp_dir().join(format!("fincial_trials_{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let one = Trial { at: "2026-12-24 13:00".into(), core: READING.into(), exam: "第 18 節".into(), kind: "換代".into(), what: "加寬".into(), t: Some(1.2), bar: Some(bar(1)), ..Default::default() };
        let two = Trial { passed: true, tried: 5, kind: "複查".into(), ..one.clone() };
        append(&dir, &one).unwrap();
        append(&dir, &two).unwrap();
        fs::OpenOptions::new().append(true).open(dir.join(FILE)).unwrap().write_all(b"{oops\n").unwrap();
        append(&dir, &Trial { core: STOCK.into(), ..one.clone() }).unwrap();
        let all = load(&dir);
        assert_eq!(all.len(), 3);
        assert_eq!(&all[..2], &[one, two]);
        assert_eq!(count(&all, READING, "第 18 節"), 1, "複查不算換代");
        assert_eq!(count(&all, READING, "第 9 節"), 0);
        let s = summary(&all, 2);
        assert_eq!((s.total, s.passed, s.tried, s.recent.len()), (3, 1, 5, 2));
        assert_eq!(s.cores, vec![(READING.to_string(), 2, 1), (STOCK.to_string(), 1, 0)]);
        assert_eq!(s.recent[0].core, STOCK, "最新的在前面");
        fs::remove_dir_all(&dir).unwrap();
    }
}

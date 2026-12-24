//! 自我進化：AI 核心的「基因」（網路的形狀和訓練設定）、突變、從經驗學哪種突變比較常贏。
//!
//! 和工作無關：找段落的重新排序、之後的其他工作（例如股市預測，要另外事先登記）都用這一套。
//! 工作自己準備資料、自己訓練和打分數；這裡負責「從現任的配方變出幾個突變、記下哪種突變比較常贏」，
//! 還有讓幾個配方同時訓練的 [`par_map`]。規則：docs/preregistration/reading_loop.md 第 9 節。

use crate::{Act, Dense, Mlp, Rng};

/// 隱藏層每層可以有幾個單元
pub const WIDTHS: [usize; 7] = [4, 6, 8, 12, 16, 24, 32];
/// 學習率
pub const LRS: [f64; 5] = [0.001, 0.003, 0.01, 0.03, 0.1];
/// 訓練輪數
pub const EPOCHS: [usize; 5] = [100, 200, 300, 600, 1000];
/// 權重衰減
pub const WDS: [f64; 5] = [0.0, 1e-5, 1e-4, 1e-3, 1e-2];
/// 錯題的權重
pub const HARDS: [f64; 4] = [1.0, 1.5, 2.0, 3.0];
/// 至少用幾個特徵
pub const MIN_FEATURES: usize = 3;
/// 每題給網路看幾個候選（第 12 節）。只有「排順序」的工作用得到；其他工作把 [`Op::Pool`] 放進不用的改法
pub const POOLS: [usize; 3] = [20, 50, 100];
/// 第一步補上前幾個候選的前一段、後一段（第 13 節「鄰段」）。只有「排順序」的工作用得到
pub const NEARS: [usize; 4] = [0, 5, 10, 20];
/// 章節標題的加權（第 13 節「標題加權」）。只有「排順序」的工作用得到
pub const TITLES: [f64; 4] = [0.0, 0.5, 1.0, 2.0];
/// 章節標題怎麼比對（第 14 節「標題比對」）：0＝標題的 BM25 分數（第 13 節），1＝「覆蓋」：再乘上問題詞對上幾成。
/// 只有「排順序」的工作用得到，而且只在標題加權不是 0 時有差別
pub const TMATCHES: [u8; 2] = [0, 1];
/// 定義題補上幾個「書裡下定義的那一段」（第 17 節「定義段數」；0＝不補）。只有「排順序」的工作用得到
pub const DEFS: [usize; 4] = [0, 10, 30, 100];
/// 定義段的加分：分數加上「這個數字 × 候選裡最高的分數」（第 17 節「定義段加分」；0＝不加）。只有「排順序」的工作用得到
pub const DBOOSTS: [f64; 4] = [0.0, 0.5, 1.0, 2.0];
/// 只改第一步（找候選）的改法（第 13 節；第 14 節加「標題比對」；第 16 節加定義題、短問題的標題加權；第 17 節加定義段數、定義段加分）
pub const FIRST_STAGE: [Op; 8] = [Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort, Op::Defs, Op::DBoost];

/// 問題的問法（第 16 節）：定義題（「X 是什麼」「what is X」）、短問題（詞 ≤ 3 個）、長問題，各用自己的標題加權
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QForm {
    Def,
    Short,
    Long,
}

impl QForm {
    pub fn name(self) -> &'static str {
        match self {
            QForm::Def => "定義題",
            QForm::Short => "短問題",
            QForm::Long => "長問題",
        }
    }
}

/// 一個配方（基因）：網路長什麼樣子、怎麼訓練
#[derive(Debug, Clone, PartialEq)]
pub struct Genome {
    /// 隱藏層每層幾個單元（一層或兩層）
    pub hidden: Vec<usize>,
    /// 隱藏層的轉換：tanh 或 ReLU
    pub act: Act,
    pub lr: f64,
    pub epochs: usize,
    pub wd: f64,
    /// 錯題（現任答錯的題目）的權重
    pub hard: f64,
    /// 用哪些特徵（true＝用）
    pub mask: Vec<bool>,
    /// 從頭訓練時的亂數種子（接著現任的權重訓練時用不到）
    pub seed: u64,
    /// 每題看幾個候選（第 12 節；第 12 節以前的配方沒有記，算 [`POOLS`] 的第一個）。不改網路的形狀
    pub pool: usize,
    /// 前幾個候選補上前一段、後一段（第 13 節；沒有記的算 0）。不改網路的形狀
    pub near: usize,
    /// 章節標題的加權（第 13 節；沒有記的算 0）。不改網路的形狀
    pub title: f64,
    /// 章節標題怎麼比對（第 14 節；沒有記的算 0＝BM25）。不改網路的形狀
    pub tmatch: u8,
    /// 定義題（「X 是什麼」「what is X」）的標題加權（第 16 節；None＝跟著 `title`）。不改網路的形狀
    pub tdef: Option<f64>,
    /// 短問題（不是定義題、詞 ≤ 3 個）的標題加權（第 16 節；None＝跟著 `title`）。不改網路的形狀
    pub tshort: Option<f64>,
    /// 定義題補上幾個定義段（第 17 節；沒有記的算 0）。不改網路的形狀
    pub defs: usize,
    /// 定義段的加分（第 17 節；沒有記的算 0）。不改網路的形狀
    pub dboost: f64,
}

impl Genome {
    /// 一個工作的預設配方：一層隱藏層、全部特徵
    #[allow(clippy::too_many_arguments)]
    pub fn new(n_feat: usize, hidden: usize, act: Act, lr: f64, epochs: usize, wd: f64, hard: f64, seed: u64) -> Self {
        Self { hidden: vec![hidden], act, lr, epochs, wd, hard, mask: vec![true; n_feat], seed, pool: POOLS[0], near: NEARS[0], title: TITLES[0], tmatch: TMATCHES[0], tdef: None, tshort: None, defs: DEFS[0], dboost: DBOOSTS[0] }
    }

    /// 用幾個特徵
    pub fn n_used(&self) -> usize {
        self.mask.iter().filter(|m| **m).count()
    }

    /// 照這個配方的形狀建一個新的網路（輸出一個分數）
    pub fn new_net(&self) -> Mlp {
        let mut sizes = vec![self.n_used()];
        sizes.extend(&self.hidden);
        sizes.push(1);
        let mut acts = vec![self.act; self.hidden.len()];
        acts.push(Act::Linear);
        Mlp::new(&sizes, &acts, self.seed)
    }

    /// 形狀一樣（隱藏層、轉換、特徵都一樣）
    pub fn same_shape(&self, other: &Genome) -> bool {
        self.hidden == other.hidden && self.act == other.act && self.mask == other.mask
    }

    /// 可以從 `other` 的權重接著訓練：形狀一樣，而且初始亂數一樣（換亂數的突變＝從頭訓練，真的去試另一條路；第 10 節）
    pub fn continues(&self, other: &Genome) -> bool {
        self.same_shape(other) && self.seed == other.seed
    }

    /// 這種問法用的標題加權（第 16 節；定義題、短問題沒設定的跟著一般的 `title`）
    pub fn title_for(&self, form: QForm) -> f64 {
        match form {
            QForm::Def => self.tdef.unwrap_or(self.title),
            QForm::Short => self.tshort.unwrap_or(self.title),
            QForm::Long => self.title,
        }
    }

    /// 只留下這個配方用的特徵
    pub fn pick(&self, x: &[f64]) -> Vec<f64> {
        x.iter().zip(&self.mask).filter(|(_, m)| **m).map(|(v, _)| *v).collect()
    }

    /// 存檔用的文字，例如 `hidden=12;act=tanh;lr=0.01;epochs=300;wd=0.0001;hard=2;mask=1111111111;seed=20261209`。
    /// 候選數不是預設的 20 才寫 `;pool=100`，所以第 12 節以前存的配方文字不變，舊的程式也讀得懂；
    /// 鄰段、標題加權（第 13 節）也一樣，不是 0 才寫 `;near=10`、`;title=0.5`；標題比對（第 14 節）是覆蓋才寫 `;tmatch=1`
    pub fn to_text(&self) -> String {
        let hidden: Vec<String> = self.hidden.iter().map(usize::to_string).collect();
        let mask: String = self.mask.iter().map(|m| if *m { '1' } else { '0' }).collect();
        let mut pool = if self.pool == POOLS[0] { String::new() } else { format!(";pool={}", self.pool) };
        if self.near != NEARS[0] {
            pool.push_str(&format!(";near={}", self.near));
        }
        if self.title != TITLES[0] {
            pool.push_str(&format!(";title={}", self.title));
        }
        if self.tmatch != TMATCHES[0] {
            pool.push_str(&format!(";tmatch={}", self.tmatch));
        }
        // 第 16 節：有設定才寫
        if let Some(v) = self.tdef {
            pool.push_str(&format!(";tdef={v}"));
        }
        if let Some(v) = self.tshort {
            pool.push_str(&format!(";tshort={v}"));
        }
        // 第 17 節：不是 0 才寫
        if self.defs != DEFS[0] {
            pool.push_str(&format!(";defs={}", self.defs));
        }
        if self.dboost != DBOOSTS[0] {
            pool.push_str(&format!(";dboost={}", self.dboost));
        }
        format!(
            "hidden={};act={};lr={};epochs={};wd={};hard={};mask={mask};seed={}{pool}",
            hidden.join(","),
            self.act.name(),
            self.lr,
            self.epochs,
            self.wd,
            self.hard,
            self.seed
        )
    }

    /// 讀回 [`Genome::to_text`] 的文字。特徵開關比 `n_feat` 少的（工作後來加了特徵），後面補「不用」；比較多就不收
    pub fn from_text(s: &str, n_feat: usize) -> Option<Self> {
        let mut g =
            Genome { hidden: Vec::new(), act: Act::Tanh, lr: 0.0, epochs: 0, wd: 0.0, hard: 1.0, mask: Vec::new(), seed: 0, pool: POOLS[0], near: NEARS[0], title: TITLES[0], tmatch: TMATCHES[0], tdef: None, tshort: None, defs: DEFS[0], dboost: DBOOSTS[0] };
        for part in s.split(';') {
            let (k, v) = part.split_once('=')?;
            match k {
                "hidden" => g.hidden = v.split(',').map(|x| x.parse().ok()).collect::<Option<Vec<usize>>>()?,
                "act" => g.act = Act::parse(v)?,
                "lr" => g.lr = v.parse().ok()?,
                "epochs" => g.epochs = v.parse().ok()?,
                "wd" => g.wd = v.parse().ok()?,
                "hard" => g.hard = v.parse().ok()?,
                "mask" => g.mask = v.chars().map(|c| c == '1').collect(),
                "seed" => g.seed = v.parse().ok()?,
                "pool" => g.pool = v.parse().ok()?,
                "near" => g.near = v.parse().ok()?,
                "title" => g.title = v.parse().ok()?,
                "tmatch" => g.tmatch = v.parse().ok()?,
                "tdef" => g.tdef = Some(v.parse().ok()?),
                "tshort" => g.tshort = Some(v.parse().ok()?),
                "defs" => g.defs = v.parse().ok()?,
                "dboost" => g.dboost = v.parse().ok()?,
                _ => return None,
            }
        }
        if g.mask.len() < n_feat {
            g.mask.resize(n_feat, false);
        }
        let ok = !g.hidden.is_empty()
            && g.hidden.iter().all(|h| *h > 0)
            && g.mask.len() == n_feat
            && g.n_used() > 0
            && g.epochs > 0
            && g.lr > 0.0
            && POOLS.contains(&g.pool)
            && NEARS.contains(&g.near)
            && TITLES.contains(&g.title)
            && TMATCHES.contains(&g.tmatch)
            && g.tdef.is_none_or(|v| TITLES.contains(&v))
            && g.tshort.is_none_or(|v| TITLES.contains(&v))
            && DEFS.contains(&g.defs)
            && DBOOSTS.contains(&g.dboost);
        ok.then_some(g)
    }

    /// 人話，例如「隱藏層 12（tanh）、學習率 0.01、300 輪、權重衰減 0.0001、錯題 ×2、特徵 10 個」；
    /// 候選數不是預設的 20 才寫（「、候選 100 段」）；鄰段、標題加權不是 0 才寫（第 13 節）；標題比對是覆蓋才寫（第 14 節）
    pub fn describe(&self) -> String {
        let hidden: Vec<String> = self.hidden.iter().map(usize::to_string).collect();
        let mut pool = if self.pool == POOLS[0] { String::new() } else { format!("、候選 {} 段", self.pool) };
        if self.near != NEARS[0] {
            pool.push_str(&format!("、鄰段 {}", self.near));
        }
        if self.title != TITLES[0] {
            pool.push_str(&format!("、標題加權 {}", self.title));
        }
        if self.tmatch != TMATCHES[0] {
            pool.push_str(&format!("、標題比對 {}", tmatch_name(self.tmatch)));
        }
        if let Some(v) = self.tdef {
            pool.push_str(&format!("、定義題標題加權 {v}"));
        }
        if let Some(v) = self.tshort {
            pool.push_str(&format!("、短問題標題加權 {v}"));
        }
        if self.defs != DEFS[0] {
            pool.push_str(&format!("、定義段 {}", self.defs));
        }
        if self.dboost != DBOOSTS[0] {
            pool.push_str(&format!("、定義段加分 {}", self.dboost));
        }
        format!(
            "隱藏層 {}（{}）、學習率 {}、{} 輪、權重衰減 {}、錯題 ×{}、特徵 {} 個{pool}",
            hidden.join("＋"),
            self.act.name(),
            self.lr,
            self.epochs,
            self.wd,
            self.hard,
            self.n_used()
        )
    }

    /// 和 `from` 比，改了哪些基因（人話）；一樣就是空字串
    pub fn diff(&self, from: &Genome) -> String {
        let mut out = Vec::new();
        let hidden = |g: &Genome| g.hidden.iter().map(usize::to_string).collect::<Vec<_>>().join("＋");
        if self.hidden != from.hidden {
            out.push(format!("隱藏層 {} → {}", hidden(from), hidden(self)));
        }
        if self.act != from.act {
            out.push(format!("轉換 {} → {}", from.act.name(), self.act.name()));
        }
        if self.lr != from.lr {
            out.push(format!("學習率 {} → {}", from.lr, self.lr));
        }
        if self.epochs != from.epochs {
            out.push(format!("訓練 {} → {} 輪", from.epochs, self.epochs));
        }
        if self.wd != from.wd {
            out.push(format!("權重衰減 {} → {}", from.wd, self.wd));
        }
        if self.hard != from.hard {
            out.push(format!("錯題權重 {} → {}", from.hard, self.hard));
        }
        if self.mask != from.mask {
            for (i, (a, b)) in from.mask.iter().zip(&self.mask).enumerate() {
                if a != b {
                    out.push(format!("{}第 {} 個特徵", if *b { "加上" } else { "拿掉" }, i + 1));
                }
            }
        }
        if self.pool != from.pool {
            out.push(format!("候選 {} → {} 段", from.pool, self.pool));
        }
        if self.near != from.near {
            out.push(format!("鄰段 {} → {}", from.near, self.near));
        }
        if self.title != from.title {
            out.push(format!("標題加權 {} → {}", from.title, self.title));
        }
        if self.tmatch != from.tmatch {
            out.push(format!("標題比對 {} → {}", tmatch_name(from.tmatch), tmatch_name(self.tmatch)));
        }
        if self.tdef != from.tdef {
            out.push(format!("定義題的標題加權 {} → {}", follow_name(from.tdef), follow_name(self.tdef)));
        }
        if self.tshort != from.tshort {
            out.push(format!("短問題的標題加權 {} → {}", follow_name(from.tshort), follow_name(self.tshort)));
        }
        if self.defs != from.defs {
            out.push(format!("定義段 {} → {}", from.defs, self.defs));
        }
        if self.dboost != from.dboost {
            out.push(format!("定義段加分 {} → {}", from.dboost, self.dboost));
        }
        // 換亂數一定要寫出來：第 10 節起換亂數就是從頭學，不寫的話「學習率 0.01 → 0.003」卻從頭學會看不懂
        if self.seed != from.seed {
            out.push("換一組初始亂數".to_string());
        }
        out.join("；")
    }
}

/// 標題比對的人話（第 14 節）
pub fn tmatch_name(t: u8) -> &'static str {
    if t == 1 { "覆蓋" } else { "BM25" }
}

/// 定義題、短問題的標題加權的人話（第 16 節）：沒設定是「跟著一般的」
pub fn follow_name(v: Option<f64>) -> String {
    v.map_or_else(|| "跟著一般的".to_string(), |x| x.to_string())
}

/// 突變的種類
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Op {
    Width,
    Depth,
    Act,
    Lr,
    Epochs,
    Wd,
    Hard,
    Feature,
    Seed,
    /// 每題看幾個候選（第 12 節）
    Pool,
    /// 前幾個候選補上前一段、後一段（第 13 節）
    Near,
    /// 章節標題的加權（第 13 節）
    Title,
    /// 章節標題怎麼比對（第 14 節）
    TMatch,
    /// 定義題的標題加權（第 16 節）
    TDef,
    /// 短問題的標題加權（第 16 節）
    TShort,
    /// 定義題補上幾個定義段（第 17 節）
    Defs,
    /// 定義段的加分（第 17 節）
    DBoost,
}

pub const OPS: [Op; 17] = [
    Op::Width,
    Op::Depth,
    Op::Act,
    Op::Lr,
    Op::Epochs,
    Op::Wd,
    Op::Hard,
    Op::Feature,
    Op::Seed,
    Op::Pool,
    Op::Near,
    Op::Title,
    Op::TMatch,
    Op::TDef,
    Op::TShort,
    Op::Defs,
    Op::DBoost,
];

impl Op {
    /// 存檔用的代號
    pub fn key(self) -> &'static str {
        match self {
            Op::Width => "width",
            Op::Depth => "depth",
            Op::Act => "act",
            Op::Lr => "lr",
            Op::Epochs => "epochs",
            Op::Wd => "wd",
            Op::Hard => "hard",
            Op::Feature => "feature",
            Op::Seed => "seed",
            Op::Pool => "pool",
            Op::Near => "near",
            Op::Title => "title",
            Op::TMatch => "tmatch",
            Op::TDef => "tdef",
            Op::TShort => "tshort",
            Op::Defs => "defs",
            Op::DBoost => "dboost",
        }
    }

    /// 人話
    pub fn name(self) -> &'static str {
        match self {
            Op::Width => "隱藏層大小",
            Op::Depth => "隱藏層數",
            Op::Act => "轉換",
            Op::Lr => "學習率",
            Op::Epochs => "訓練輪數",
            Op::Wd => "權重衰減",
            Op::Hard => "錯題權重",
            Op::Feature => "特徵",
            Op::Seed => "初始亂數",
            Op::Pool => "候選段落數",
            Op::Near => "鄰段",
            Op::Title => "標題加權",
            Op::TMatch => "標題比對",
            Op::TDef => "定義題的標題加權",
            Op::TShort => "短問題的標題加權",
            Op::Defs => "定義段數",
            Op::DBoost => "定義段加分",
        }
    }

    pub fn from_key(k: &str) -> Option<Op> {
        OPS.into_iter().find(|o| o.key() == k)
    }
}

/// 一種突變的經驗：試過幾次、贏過現任配方幾次
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct OpStats {
    pub tried: u32,
    pub wins: u32,
    /// 另外加的分數（讀書第 20 節：平均進步、新鮮度）；0 就和以前一樣
    pub bonus: f64,
}

impl OpStats {
    /// 被挑中的權重：（贏的次數＋1）÷（試過的次數＋2）＋加分。沒試過是 0.5，越常贏越常被挑
    pub fn weight(self) -> f64 {
        (f64::from(self.wins) + 1.0) / (f64::from(self.tried) + 2.0) + self.bonus
    }

    /// 讀書第 20 節第 5 條：再看平均進步多少（和進步最多的那一種比，`rel` 0–1）和新鮮度（試得少的多試）
    pub fn with_gain(self, rel: f64) -> Self {
        OpStats { bonus: 0.6 * rel.clamp(0.0, 1.0) + 0.3 / (1.0 + f64::from(self.tried)).sqrt(), ..self }
    }
}

/// 數字選項往上或往下移一格（在邊上就往裡面移）
fn step<T: Copy + PartialOrd>(menu: &[T], now: T, rng: &mut Rng, dist: impl Fn(T, T) -> f64) -> T {
    let i = (0..menu.len()).min_by(|a, b| dist(menu[*a], now).total_cmp(&dist(menu[*b], now))).unwrap_or(0);
    let up = rng.uniform() < 0.5;
    let j = if (up && i + 1 < menu.len()) || i == 0 { (i + 1).min(menu.len() - 1) } else { i - 1 };
    menu[j]
}

fn dist_f(a: f64, b: f64) -> f64 {
    ((a.max(1e-12)).ln() - (b.max(1e-12)).ln()).abs() + if (a == 0.0) != (b == 0.0) { 100.0 } else { 0.0 }
}

fn dist_u(a: usize, b: usize) -> f64 {
    (a as f64 - b as f64).abs()
}

/// 改一個基因
pub fn apply(g: &mut Genome, op: Op, rng: &mut Rng) {
    match op {
        Op::Width => {
            let k = (rng.next_u64() % g.hidden.len() as u64) as usize;
            g.hidden[k] = step(&WIDTHS, g.hidden[k], rng, dist_u);
        }
        Op::Depth => {
            if g.hidden.len() >= 2 {
                g.hidden.truncate(1);
            } else {
                let half = (g.hidden[0] / 2).max(WIDTHS[0]);
                let snap = WIDTHS.into_iter().min_by_key(|w| w.abs_diff(half)).unwrap_or(WIDTHS[0]);
                g.hidden.push(snap);
            }
        }
        Op::Act => g.act = if g.act == Act::Tanh { Act::Relu } else { Act::Tanh },
        Op::Lr => g.lr = step(&LRS, g.lr, rng, dist_f),
        Op::Epochs => g.epochs = step(&EPOCHS, g.epochs, rng, dist_u),
        Op::Wd => g.wd = step(&WDS, g.wd, rng, dist_f),
        Op::Hard => g.hard = step(&HARDS, g.hard, rng, dist_f),
        Op::Feature => {
            let n = g.mask.len();
            let mut k = (rng.next_u64() % n as u64) as usize;
            // 特徵至少留 MIN_FEATURES 個：會少於的話改成打開一個沒用的
            if g.mask[k] && g.n_used() <= MIN_FEATURES.min(n) {
                if let Some(off) = (0..n).map(|d| (k + d) % n).find(|i| !g.mask[*i]) {
                    k = off;
                } else {
                    return;
                }
            }
            g.mask[k] = !g.mask[k];
        }
        Op::Seed => g.seed = rng.next_u64() >> 11,
        Op::Pool => g.pool = step(&POOLS, g.pool, rng, dist_u),
        Op::Near => g.near = step(&NEARS, g.near, rng, dist_u),
        Op::Title => g.title = step(&TITLES, g.title, rng, dist_f),
        // 第 14 節：只有兩種，直接換另一種（不抽亂數）
        Op::TMatch => g.tmatch = if g.tmatch == TMATCHES[0] { TMATCHES[1] } else { TMATCHES[0] },
        // 第 16 節：從現在實際用的值（沒設定就是一般的標題加權）往旁邊移一格
        Op::TDef => g.tdef = Some(step(&TITLES, g.tdef.unwrap_or(g.title), rng, dist_f)),
        Op::TShort => g.tshort = Some(step(&TITLES, g.tshort.unwrap_or(g.title), rng, dist_f)),
        // 第 17 節：往旁邊移一格
        Op::Defs => g.defs = step(&DEFS, g.defs, rng, dist_u),
        Op::DBoost => g.dboost = step(&DBOOSTS, g.dboost, rng, dist_f),
    }
}

/// 照權重挑一種突變（`skip` 裡的不挑）
fn pick_op(rng: &mut Rng, stats: &dyn Fn(Op) -> OpStats, skip: &[Op]) -> Op {
    let cands: Vec<(Op, f64)> = OPS.into_iter().filter(|o| !skip.contains(o)).map(|o| (o, stats(o).weight())).collect();
    let total: f64 = cands.iter().map(|c| c.1).sum();
    let mut r = rng.uniform() * total;
    for (o, w) in &cands {
        if r < *w {
            return *o;
        }
        r -= w;
    }
    cands.last().map_or(Op::Seed, |c| c.0)
}

/// 一個突變：改 1 個基因（七成）或 2 個（三成），回傳新的配方和改了哪些
pub fn mutate(base: &Genome, rng: &mut Rng, stats: &dyn Fn(Op) -> OpStats) -> (Genome, Vec<Op>) {
    mutate_without(base, rng, stats, &[])
}

/// 和 [`mutate`] 相同，但 `never` 裡的改法不用（例如某個工作用不到「錯題權重」）。`never` 是空的時和 [`mutate`] 完全一樣
pub fn mutate_without(base: &Genome, rng: &mut Rng, stats: &dyn Fn(Op) -> OpStats, never: &[Op]) -> (Genome, Vec<Op>) {
    mutate_with(base, rng, stats, never, false)
}

/// 和 [`mutate_without`] 相同；`big`（第 13 節「卡住就放大」）時一次改 2 個或 3 個基因（各一半）。
/// `big` 是 false 時和 [`mutate_without`] 完全一樣（亂數的抽法也一樣）
pub fn mutate_with(base: &Genome, rng: &mut Rng, stats: &dyn Fn(Op) -> OpStats, never: &[Op], big: bool) -> (Genome, Vec<Op>) {
    let n = if big {
        if rng.uniform() < 0.5 { 2 } else { 3 }
    } else if rng.uniform() < 0.7 {
        1
    } else {
        2
    };
    let mut g = base.clone();
    let mut ops: Vec<Op> = Vec::new();
    for _ in 0..n {
        let skip: Vec<Op> = ops.iter().chain(never).copied().collect();
        let op = pick_op(rng, stats, &skip);
        apply(&mut g, op, rng);
        ops.push(op);
    }
    (g, ops)
}

/// 從現任的網路 `parent`（配方 `from`）長大成配方 `to` 的網路（第 11 節）。
///
/// 只有「加特徵」「隱藏層加寬」才行（層數、轉換、初始亂數都要一樣，也不能拿掉特徵、變窄）；其他回傳 None，照舊從頭學。
/// 舊的權重照抄；新的輸入欄權重 0；新的神經元進來的權重是亂數（大小和新網路一樣、種子固定），出去的權重 0。
/// 所以長大後的網路，對每一筆資料的輸出都和 `parent` 完全一樣；接著學了才開始不同。
pub fn grow(parent: &Mlp, from: &Genome, to: &Genome) -> Option<Mlp> {
    let same_kind = to.act == from.act && to.seed == from.seed && to.hidden.len() == from.hidden.len() && to.mask.len() == from.mask.len();
    let wider = to.hidden.iter().zip(&from.hidden).all(|(t, f)| t >= f);
    let keeps_features = from.mask.iter().zip(&to.mask).all(|(f, t)| !*f || *t);
    if !same_kind || !wider || !keeps_features || to.same_shape(from) {
        return None;
    }
    // 網路要真的是 `from` 這個形狀
    let fits = parent.n_in() == from.n_used()
        && parent.layers.len() == from.hidden.len() + 1
        && parent.layers.iter().zip(&from.hidden).all(|(l, h)| l.n_out == *h);
    if !fits {
        return None;
    }
    // 新網路每一個輸入，是舊網路的第幾個輸入（None＝新加的特徵）
    let mut in_map: Vec<Option<usize>> = Vec::with_capacity(to.n_used());
    let mut j = 0;
    for (f, t) in from.mask.iter().zip(&to.mask) {
        if *t {
            in_map.push(f.then_some(j));
        }
        if *f {
            j += 1;
        }
    }
    let mut sizes = vec![to.n_used()];
    sizes.extend(&to.hidden);
    sizes.push(parent.n_out());
    let mut rng = Rng::new(to.seed ^ 0x9E37_79B9_7F4A_7C15);
    let mut layers = Vec::with_capacity(parent.layers.len());
    for (li, old) in parent.layers.iter().enumerate() {
        let (n_in, n_out) = (sizes[li], sizes[li + 1]);
        let scale = (2.0 / (n_in + n_out) as f64).sqrt();
        let mut w = vec![0.0; n_in * n_out];
        let mut b = vec![0.0; n_out];
        for o in 0..n_out {
            if o < old.n_out {
                for (i, m) in in_map.iter().enumerate() {
                    if let Some(j) = m {
                        w[o * n_in + i] = old.w[o * old.n_in + j];
                    }
                }
                b[o] = old.b[o];
            } else {
                for v in &mut w[o * n_in..(o + 1) * n_in] {
                    *v = rng.normal() * scale;
                }
            }
        }
        layers.push(Dense { n_in, n_out, w, b, act: old.act });
        in_map = (0..n_out).map(|o| (o < old.n_out).then_some(o)).collect();
    }
    Some(Mlp { layers })
}

/// 交配：每個基因各一半機會選 `a` 或 `b`（隱藏層整組選一邊；特徵開關一個一個選，至少留 [`MIN_FEATURES`] 個；亂數用 `a` 的）
pub fn crossover(a: &Genome, b: &Genome, rng: &mut Rng) -> Genome {
    let mut pick = || rng.uniform() < 0.5;
    let mut g = a.clone();
    if pick() {
        g.hidden = b.hidden.clone();
    }
    if pick() {
        g.act = b.act;
    }
    if pick() {
        g.lr = b.lr;
    }
    if pick() {
        g.epochs = b.epochs;
    }
    if pick() {
        g.wd = b.wd;
    }
    if pick() {
        g.hard = b.hard;
    }
    for i in 0..g.mask.len().min(b.mask.len()) {
        if pick() {
            g.mask[i] = b.mask[i];
        }
    }
    // 第 12 節：放在最後抽，前面基因的抽法和以前一樣
    if pick() {
        g.pool = b.pool;
    }
    // 第 13 節：一樣放在最後
    if pick() {
        g.near = b.near;
    }
    if pick() {
        g.title = b.title;
    }
    // 第 14 節：兩邊不一樣才抽（一樣時不抽，其他工作、其他基因的亂數抽法完全不變）
    if a.tmatch != b.tmatch && pick() {
        g.tmatch = b.tmatch;
    }
    // 第 16 節：一樣放在最後、兩邊不一樣才抽
    if a.tdef != b.tdef && pick() {
        g.tdef = b.tdef;
    }
    if a.tshort != b.tshort && pick() {
        g.tshort = b.tshort;
    }
    // 第 17 節：一樣放在最後、兩邊不一樣才抽
    if a.defs != b.defs && pick() {
        g.defs = b.defs;
    }
    if a.dboost != b.dboost && pick() {
        g.dboost = b.dboost;
    }
    let need = MIN_FEATURES.min(g.mask.len());
    for i in 0..g.mask.len() {
        if g.n_used() >= need {
            break;
        }
        g.mask[i] |= a.mask[i];
    }
    g
}

/// 這一輪要試的一個配方：基因、改了哪些（突變）、是不是交配來的
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub genome: Genome,
    pub ops: Vec<Op>,
    pub cross: bool,
}

/// 這一輪要試的配方（第 9、10 節）：第一個是 `base`（現任的配方，沒有改）；`elite`（名人堂）有配方時，
/// 最多 2 個是 `base` 和名人堂的交配；其餘是突變。總共 `n + 1` 個，都不一樣
pub fn population(base: &Genome, n: usize, seed: u64, stats: &dyn Fn(Op) -> OpStats, elite: &[Genome]) -> Vec<Candidate> {
    population_without(base, n, seed, stats, elite, &[])
}

/// 和 [`population`] 相同，但突變不用 `never` 裡的改法。`never` 是空的時和 [`population`] 完全一樣
pub fn population_without(base: &Genome, n: usize, seed: u64, stats: &dyn Fn(Op) -> OpStats, elite: &[Genome], never: &[Op]) -> Vec<Candidate> {
    population_directed(base, n, seed, stats, elite, never, &Direction::default())
}

/// 這一輪往哪裡試（第 13 節）：`focus` 裡的改法固定出 `n_focus` 個「只改一個基因」的突變；
/// `big`（卡住就放大）時一般突變一次改 2 個或 3 個基因。
/// `force`（第 14 節「一定試一次」）：固定的突變先用這些改法各做一個（照順序、不抽亂數的改法才放這裡），剩下的才照經驗挑
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Direction {
    pub focus: Vec<Op>,
    pub n_focus: usize,
    pub big: bool,
    pub force: Vec<Op>,
    /// 第 16 節「一定試一次」：工作自己組好的配方（和改了哪些），在固定的突變裡最先放（不抽亂數）
    pub extra: Vec<(Genome, Vec<Op>)>,
    /// 第 18 節第 5 條：同一份題目、同一個現任已經試過的配方，不再試（重考的結果一定一樣）；空的時候和以前一樣
    pub tried: Vec<Genome>,
}

/// 和 [`population_without`] 相同，再照 `dir` 決定方向：現任的配方、最多 2 個交配、
/// `dir.n_focus` 個只改 `dir.focus` 其中一個基因的突變（照突變的經驗挑，彼此不一樣），其餘是一般突變。
/// `dir` 是預設值時和 [`population_without`] 完全一樣（亂數的抽法也一樣）
pub fn population_directed(
    base: &Genome,
    n: usize,
    seed: u64,
    stats: &dyn Fn(Op) -> OpStats,
    elite: &[Genome],
    never: &[Op],
    dir: &Direction,
) -> Vec<Candidate> {
    let mut rng = Rng::new(seed);
    let mut out = vec![Candidate { genome: base.clone(), ops: Vec::new(), cross: false }];
    // 這一輪還沒有、以前也沒試過的配方才收
    let fresh = |out: &[Candidate], g: &Genome| out.iter().all(|c| c.genome != *g) && !dir.tried.contains(g);
    let mut mates: Vec<&Genome> = elite.iter().filter(|e| *e != base).collect();
    rng.shuffle(&mut mates);
    for mate in mates.into_iter().take(2.min(n)) {
        for _ in 0..10 {
            let child = crossover(base, mate, &mut rng);
            if fresh(&out, &child) {
                out.push(Candidate { genome: child, ops: Vec::new(), cross: true });
                break;
            }
        }
    }
    // 第 13 節：固定的「只改一個」突變（只在 focus 裡挑）
    let allowed: Vec<Op> = dir.focus.iter().copied().filter(|o| !never.contains(o)).collect();
    if !allowed.is_empty() {
        let skip: Vec<Op> = OPS.into_iter().filter(|o| !allowed.contains(o)).collect();
        let (mut made, mut tries) = (0, 0);
        // 第 16 節：工作組好的配方先放（`extra` 是空的時亂數的抽法和以前一樣）
        for (g, ops) in &dir.extra {
            if made >= dir.n_focus || out.len() >= n + 1 {
                break;
            }
            if g != base && fresh(&out, g) {
                out.push(Candidate { genome: g.clone(), ops: ops.clone(), cross: false });
                made += 1;
            }
        }
        // 第 14 節：一定要試的先做（只放不抽亂數的改法，所以 `force` 是空的時亂數的抽法和以前一樣）
        for &op in dir.force.iter().filter(|o| allowed.contains(o)) {
            if made >= dir.n_focus || out.len() >= n + 1 {
                break;
            }
            let mut g = base.clone();
            apply(&mut g, op, &mut rng);
            if g != *base && fresh(&out, &g) {
                out.push(Candidate { genome: g, ops: vec![op], cross: false });
                made += 1;
            }
        }
        while made < dir.n_focus && out.len() < n + 1 && tries < 50 {
            tries += 1;
            let op = pick_op(&mut rng, stats, &skip);
            let mut g = base.clone();
            apply(&mut g, op, &mut rng);
            if g != *base && fresh(&out, &g) {
                out.push(Candidate { genome: g, ops: vec![op], cross: false });
                made += 1;
            }
        }
    }
    let mut tries = 0;
    while out.len() < n + 1 && tries < 50 * (n + 1) {
        tries += 1;
        let (g, ops) = mutate_with(base, &mut rng, stats, never, dir.big);
        if fresh(&out, &g) {
            out.push(Candidate { genome: g, ops, cross: false });
        }
    }
    out
}

/// 幾個執行緒一起做，結果照原本的順序。每一個各自算，所以結果和一個一個做完全一樣
pub fn par_map<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).clamp(1, 8).min(items.len().max(1));
    if threads <= 1 {
        return items.iter().map(&f).collect();
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let slots: Vec<std::sync::Mutex<Option<R>>> = items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(item) = items.get(k) else { break };
                    let r = f(item);
                    *slots[k].lock().unwrap_or_else(std::sync::PoisonError::into_inner) = Some(r);
                }
            });
        }
    });
    slots.into_iter().map(|m| m.into_inner().unwrap_or_else(std::sync::PoisonError::into_inner).expect("每一個都做完了")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn base() -> Genome {
        Genome::new(10, 12, Act::Tanh, 0.01, 300, 1e-4, 2.0, 20_261_209)
    }

    #[test]
    fn population_without_leaves_out_an_op() {
        let none = |_: Op| OpStats::default();
        for seed in 0..30 {
            assert_eq!(population(&base(), 5, seed, &none, &[]), population_without(&base(), 5, seed, &none, &[], &[]), "沒有拿掉的時候完全一樣");
            let p = population_without(&base(), 5, seed, &none, &[], &[Op::Hard]);
            assert_eq!(p.len(), 6);
            assert!(p.iter().all(|c| !c.ops.contains(&Op::Hard) && c.genome.hard == base().hard), "不改錯題權重：{p:?}");
        }
    }

    #[test]
    fn diff_always_names_a_new_seed() {
        let b = base();
        assert_eq!(Genome { seed: 1, ..b.clone() }.diff(&b), "換一組初始亂數");
        assert_eq!(Genome { lr: 0.003, seed: 1, ..b.clone() }.diff(&b), "學習率 0.01 → 0.003；換一組初始亂數", "和別的改法一起也要寫");
        assert_eq!(Genome { lr: 0.003, ..b.clone() }.diff(&b), "學習率 0.01 → 0.003");
    }

    #[test]
    fn grow_keeps_every_answer_and_only_grows() {
        // 現任：16 個特徵用了 9 個（第 3 個沒用、後 6 個沒用），隱藏層 12；權重、偏差都不是 0
        let from = Genome { mask: (0..16).map(|i| i < 10 && i != 3).collect(), ..Genome::new(16, 12, Act::Tanh, 0.01, 300, 1e-4, 2.0, 7) };
        let mut parent = from.new_net();
        let mut r = Rng::new(3);
        parent.layers.iter_mut().for_each(|l| l.b.iter_mut().for_each(|b| *b = r.normal()));
        let with = |idx: &[usize]| {
            let mut g = from.clone();
            idx.iter().for_each(|i| g.mask[*i] = true);
            g
        };
        let xs: Vec<Vec<f64>> = (0..50).map(|_| (0..16).map(|_| r.normal()).collect()).collect();
        let tos = [with(&[3]), with(&[12, 15]), Genome { hidden: vec![16], ..from.clone() }, Genome { hidden: vec![24], ..with(&[0, 3, 11]) }];
        for to in &tos {
            let child = grow(&parent, &from, to).unwrap_or_else(|| panic!("要能長大：{}", to.describe()));
            assert_eq!(child.n_in(), to.n_used());
            assert_eq!(child.layers[0].n_out, to.hidden[0]);
            for x in &xs {
                assert_eq!(child.forward(&to.pick(x)), parent.forward(&from.pick(x)), "長大後輸出完全一樣：{}", to.describe());
            }
        }
        // 兩層也一樣
        let from2 = Genome { hidden: vec![8, 4], ..from.clone() };
        let mut p2 = from2.new_net();
        p2.layers.iter_mut().for_each(|l| l.b.iter_mut().for_each(|b| *b = r.normal()));
        let to2 = Genome { hidden: vec![12, 6], mask: with(&[13]).mask, ..from2.clone() };
        let c2 = grow(&p2, &from2, &to2).unwrap();
        for x in &xs {
            assert_eq!(c2.forward(&to2.pick(x)), p2.forward(&from2.pick(x)));
        }
        // 不是長大：拿掉特徵、變窄、改層數、改轉換、換亂數、形狀一樣
        let mut fewer = from.clone();
        fewer.mask[0] = false;
        let nots = [
            fewer,
            Genome { hidden: vec![8], ..from.clone() },
            Genome { hidden: vec![12, 6], ..from.clone() },
            Genome { act: Act::Relu, ..with(&[3]) },
            Genome { seed: 8, ..with(&[3]) },
            Genome { lr: 0.1, ..from.clone() },
        ];
        for to in &nots {
            assert!(grow(&parent, &from, to).is_none(), "不該長大：{}", to.describe());
        }
        assert!(grow(&parent, &with(&[3]), &with(&[3, 4])).is_none(), "網路和配方對不起來");
    }

    #[test]
    fn genome_text_round_trip_and_shape() {
        let mut g = base();
        g.hidden = vec![16, 8];
        g.mask[3] = false;
        let back = Genome::from_text(&g.to_text(), 10).unwrap();
        assert_eq!(back, g);
        assert!(Genome::from_text(&g.to_text(), 9).is_none(), "特徵比工作多");
        let wider = Genome::from_text(&g.to_text(), 16).unwrap();
        assert_eq!(wider.mask.len(), 16);
        assert_eq!(wider.n_used(), 9, "後來加的特徵補「不用」");
        assert!(wider.continues(&wider) && !wider.continues(&Genome { seed: 1, ..wider.clone() }), "換亂數就從頭訓練");
        assert!(Genome::from_text("hidden=12;bogus=1", 10).is_none());
        // 第 12 節：候選數是預設的 20 就不寫，舊的文字讀回來是 20；其他值要在選項裡
        assert!(!g.to_text().contains("pool") && Genome::from_text(&base().to_text(), 10).unwrap().pool == 20);
        let wide = Genome { pool: 100, ..g.clone() };
        assert!(wide.to_text().ends_with(";pool=100") && Genome::from_text(&wide.to_text(), 10).as_ref() == Some(&wide));
        assert!(Genome::from_text(&format!("{};pool=30", base().to_text()), 10).is_none(), "候選數不在選項裡");
        assert_eq!(wide.diff(&g), "候選 20 → 100 段");
        assert!(wide.describe().ends_with("、候選 100 段") && !g.describe().contains("候選"));
        assert!(wide.continues(&g) && wide.same_shape(&g), "只改候選數：網路一樣，可以接著學");
        // 第 13 節：鄰段、標題加權是 0 就不寫；其他值要在選項裡；只改這兩個也可以接著學
        assert!(!g.to_text().contains("near") && !g.to_text().contains("title"));
        let first = Genome { near: 10, title: 0.5, ..wide.clone() };
        assert!(first.to_text().ends_with(";pool=100;near=10;title=0.5"), "{}", first.to_text());
        assert_eq!(Genome::from_text(&first.to_text(), 10).as_ref(), Some(&first));
        assert_eq!(Genome::from_text(&format!("{};title=2", base().to_text()), 10).map(|x| x.title), Some(2.0));
        assert!(Genome::from_text(&format!("{};near=7", base().to_text()), 10).is_none(), "鄰段不在選項裡");
        assert!(Genome::from_text(&format!("{};title=0.3", base().to_text()), 10).is_none(), "標題加權不在選項裡");
        assert_eq!(first.diff(&wide), "鄰段 0 → 10；標題加權 0 → 0.5");
        assert!(first.describe().ends_with("、候選 100 段、鄰段 10、標題加權 0.5"), "{}", first.describe());
        assert!(first.continues(&wide), "只改第一步：可以接著學");
        let net = g.new_net();
        assert_eq!(net.n_in(), 9);
        assert_eq!(g.pick(&(0..10).map(f64::from).collect::<Vec<_>>()), vec![0.0, 1.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        assert_eq!(g.diff(&base()), "隱藏層 12 → 16＋8；拿掉第 4 個特徵");
        assert!(base().same_shape(&Genome { lr: 0.1, epochs: 100, ..base() }));
        assert!(!base().same_shape(&g));
    }

    #[test]
    fn mutations_stay_in_range_and_repeat_exactly() {
        let none = |_: Op| OpStats::default();
        let a = population(&base(), 5, 7, &none, &[]);
        let b = population(&base(), 5, 7, &none, &[]);
        assert_eq!(a, b, "同樣的種子，同樣的突變");
        assert_eq!(a.len(), 6);
        assert_eq!(a[0], Candidate { genome: base(), ops: Vec::new(), cross: false }, "第一個是現任的配方");
        for (i, c) in a.iter().enumerate().skip(1) {
            assert!(!c.cross && !c.ops.is_empty() && c.ops.len() <= 2);
            assert!(a[..i].iter().all(|h| h.genome != c.genome), "不重複");
            assert!(!c.genome.diff(&base()).is_empty());
        }
        // 名人堂有配方：最多 2 個交配，其餘突變
        let star = Genome { hidden: vec![24, 12], lr: 0.03, epochs: 600, ..base() };
        let other = Genome { act: Act::Relu, hard: 3.0, ..base() };
        let p = population(&base(), 5, 9, &none, &[star.clone(), other.clone(), base()]);
        assert_eq!(p.len(), 6);
        let crosses: Vec<&Candidate> = p.iter().filter(|c| c.cross).collect();
        assert!(!crosses.is_empty() && crosses.len() <= 2, "{p:?}");
        for c in crosses {
            assert!(c.genome != base() && c.genome.n_used() >= MIN_FEATURES);
            let from_parents = |g: &Genome| [&base(), &star, &other].iter().any(|x| x.hidden == g.hidden) && [&base(), &star, &other].iter().any(|x| x.lr == g.lr);
            assert!(from_parents(&c.genome), "交配的基因都來自父母：{:?}", c.genome);
        }
        // 很多次突變以後，基因都還在選項裡、特徵至少 3 個
        let mut rng = Rng::new(1);
        let mut g = base();
        for _ in 0..2000 {
            g = mutate(&g, &mut rng, &none).0;
            assert!(g.hidden.len() <= 2 && g.hidden.iter().all(|h| WIDTHS.contains(h)), "{g:?}");
            assert!(LRS.contains(&g.lr) && EPOCHS.contains(&g.epochs) && WDS.contains(&g.wd) && HARDS.contains(&g.hard), "{g:?}");
            assert!(POOLS.contains(&g.pool) && NEARS.contains(&g.near) && TITLES.contains(&g.title) && TMATCHES.contains(&g.tmatch), "{g:?}");
            assert!(g.n_used() >= MIN_FEATURES);
            assert_eq!(Genome::from_text(&g.to_text(), 10).as_ref(), Some(&g));
        }
    }

    #[test]
    fn ops_that_win_get_picked_more() {
        let lucky = |o: Op| OpStats { tried: 20, wins: if o == Op::Lr { 18 } else { 0 }, bonus: 0.0 };
        let mut rng = Rng::new(3);
        let n = (0..1000).filter(|_| pick_op(&mut rng, &lucky, &[]) == Op::Lr).count();
        assert!(n > 500, "常贏的突變比較常被挑：{n}/1000");
        assert_eq!(Op::from_key("feature"), Some(Op::Feature));
        assert_eq!(Op::from_key("pool"), Some(Op::Pool));
        assert_eq!(Op::from_key("near"), Some(Op::Near));
        assert_eq!(Op::from_key("title"), Some(Op::Title));
        assert_eq!(Op::from_key("tmatch"), Some(Op::TMatch));
        assert_eq!(OpStats::default().weight(), 0.5);
        // 讀書第 20 節第 5 條：平均進步最多的加 0.6，沒試過的加 0.3，試 8 次剩 0.1
        assert!((OpStats::default().with_gain(1.0).weight() - 1.4).abs() < 1e-12);
        let old = OpStats { tried: 8, wins: 4, bonus: 0.0 };
        assert!((old.with_gain(0.0).weight() - (0.5 + 0.1)).abs() < 1e-12);
    }

    #[test]
    fn directed_populations_focus_and_grow_bolder() {
        let none = |_: Op| OpStats::default();
        let first = Direction { focus: FIRST_STAGE.to_vec(), n_focus: 2, ..Direction::default() };
        for seed in 0..40 {
            // 預設的方向和以前完全一樣
            assert_eq!(population_directed(&base(), 5, seed, &none, &[], &[], &Direction::default()), population(&base(), 5, seed, &none, &[]));
            let p = population_directed(&base(), 5, seed, &none, &[], &[], &first);
            assert_eq!(p.len(), 6);
            let fixed: Vec<&Candidate> = p[1..3].iter().collect();
            for c in &fixed {
                assert_eq!(c.ops.len(), 1, "固定的突變只改一個：{c:?}");
                assert!(FIRST_STAGE.contains(&c.ops[0]), "只改第一步：{c:?}");
                let g = &c.genome;
                let same_rest =
                    Genome { pool: base().pool, near: base().near, title: base().title, tmatch: base().tmatch, tdef: base().tdef, tshort: base().tshort, defs: base().defs, dboost: base().dboost, ..g.clone() }
                        == base();
                assert!(same_rest && g.continues(&base()), "其他基因都沒動、可以接著學：{}", g.describe());
            }
            assert_ne!(fixed[0].genome, fixed[1].genome);
            // 卡住就放大：一般突變改 2～3 個
            let big = population_directed(&base(), 5, seed, &none, &[], &[], &Direction { big: true, ..Direction::default() });
            assert!(big[1..].iter().all(|c| (2..=3).contains(&c.ops.len())), "{big:?}");
            // 不用的改法也不會被固定挑到
            let never = population_directed(&base(), 5, seed, &none, &[], &[Op::Near, Op::Title], &first);
            assert!(never.iter().all(|c| c.genome.near == 0 && c.genome.title == 0.0), "{never:?}");
        }
    }

    /// 第 18 節第 5 條：試過的配方不再試；沒有試過的時候，和以前一模一樣
    #[test]
    fn recipes_already_tried_are_skipped() {
        let b = base();
        let none = |_: Op| OpStats::default();
        let mut mate = b.clone();
        mate.lr = LRS[0];
        mate.hidden = vec![WIDTHS[1]];
        let elite = [mate];
        let dir = |tried: Vec<Genome>| Direction { focus: FIRST_STAGE.to_vec(), n_focus: 2, tried, ..Default::default() };
        let first = population_directed(&b, 5, 7, &none, &elite, &[], &dir(Vec::new()));
        assert_eq!(first.len(), 6);
        // 同樣的亂數再來一次：試過的都不再出現（現任的配方每圈都在，拿來比）
        let tried: Vec<Genome> = first.iter().map(|c| c.genome.clone()).collect();
        let second = population_directed(&b, 5, 7, &none, &elite, &[], &dir(tried.clone()));
        assert_eq!(second.len(), 6);
        assert_eq!(second[0].genome, b, "現任的配方照舊排第一個");
        assert!(second.iter().skip(1).all(|c| !tried.contains(&c.genome)), "試過的不再試");
        // 用不到的「試過」不影響亂數的抽法
        let mut far = b.clone();
        far.seed += 1_000_003;
        assert_eq!(population_directed(&b, 5, 7, &none, &elite, &[], &dir(vec![far])), first);
    }

    #[test]
    fn heading_match_gene_is_quiet_by_default_and_tried_once() {
        // 預設是 BM25：配方文字、人話都和第 13 節一樣；覆蓋才寫
        let titled = Genome { pool: 100, title: 0.5, ..base() };
        assert!(!titled.to_text().contains("tmatch") && !titled.describe().contains("標題比對"));
        let cover = Genome { tmatch: 1, ..titled.clone() };
        assert!(cover.to_text().ends_with(";pool=100;title=0.5;tmatch=1"), "{}", cover.to_text());
        assert_eq!(Genome::from_text(&cover.to_text(), 10).as_ref(), Some(&cover));
        assert!(Genome::from_text(&format!("{};tmatch=2", base().to_text()), 10).is_none(), "標題比對不在選項裡");
        assert!(cover.describe().ends_with("、標題加權 0.5、標題比對 覆蓋"), "{}", cover.describe());
        assert_eq!(cover.diff(&titled), "標題比對 BM25 → 覆蓋");
        assert!(cover.continues(&titled), "只改標題比對：可以接著學");
        // 突變直接換另一種，不抽亂數
        let mut r = Rng::new(5);
        let mut g = titled.clone();
        apply(&mut g, Op::TMatch, &mut r);
        assert_eq!(g, cover);
        assert_eq!(r.next_u64(), Rng::new(5).next_u64(), "沒有抽亂數");
        // 交配：兩邊一樣時不抽（亂數用掉的次數和第 13 節一樣：6 個基因＋10 個特徵＋3 個第一步）
        let mate = Genome { lr: 0.03, ..titled.clone() };
        let mut r1 = Rng::new(9);
        let c1 = crossover(&titled, &mate, &mut r1);
        let mut r0 = Rng::new(9);
        for _ in 0..(6 + 10 + 3) {
            r0.uniform();
        }
        assert_eq!(r1.next_u64(), r0.next_u64(), "一樣時不多抽");
        // 兩邊不一樣：多抽一次，前面的基因抽到的一樣
        let mut r2 = Rng::new(9);
        let c2 = crossover(&titled, &Genome { tmatch: 1, ..mate.clone() }, &mut r2);
        assert_eq!(Genome { tmatch: 0, ..c2.clone() }, c1);
        // 一定試一次：固定的第一步突變第一個就是「只改標題比對」；其他照舊
        let none = |_: Op| OpStats::default();
        let forced = Direction { focus: FIRST_STAGE.to_vec(), n_focus: 2, force: vec![Op::TMatch], ..Direction::default() };
        for seed in 0..20 {
            let p = population_directed(&titled, 5, seed, &none, &[], &[], &forced);
            assert_eq!(p.len(), 6);
            assert_eq!(p[1], Candidate { genome: cover.clone(), ops: vec![Op::TMatch], cross: false }, "{p:?}");
            assert_eq!(p[2].ops.len(), 1);
            assert!(FIRST_STAGE.contains(&p[2].ops[0]) && p[2].genome != cover);
            // 不用這個改法的工作：不會被固定、也不會被抽到
            let never = population_directed(&titled, 5, seed, &none, &[], &[Op::TMatch], &forced);
            assert!(never.iter().all(|c| c.genome.tmatch == 0), "{never:?}");
        }
    }

    #[test]
    fn definition_genes_are_quiet_by_default_and_stay_on_the_menu() {
        // 第 17 節：沒設定時配方文字、人話都和第 16 節一樣
        let g0 = Genome { pool: 100, title: 1.0, tdef: Some(0.5), ..base() };
        assert!(!g0.to_text().contains("defs") && !g0.to_text().contains("dboost") && !g0.describe().contains("定義段"));
        let g = Genome { defs: 30, dboost: 1.0, ..g0.clone() };
        assert!(g.to_text().ends_with(";pool=100;title=1;tdef=0.5;defs=30;dboost=1"), "{}", g.to_text());
        assert_eq!(Genome::from_text(&g.to_text(), 10).as_ref(), Some(&g));
        assert!(Genome::from_text(&format!("{};defs=7", base().to_text()), 10).is_none(), "不在選項裡");
        assert!(Genome::from_text(&format!("{};dboost=0.7", base().to_text()), 10).is_none(), "不在選項裡");
        assert!(g.describe().ends_with("、定義題標題加權 0.5、定義段 30、定義段加分 1"), "{}", g.describe());
        assert_eq!(g.diff(&g0), "定義段 0 → 30；定義段加分 0 → 1");
        assert!(g.continues(&g0), "只改第一步：可以接著學");
        for seed in 0..30 {
            let mut r = Rng::new(seed);
            let mut x = g0.clone();
            apply(&mut x, Op::Defs, &mut r);
            assert_eq!(x.defs, 10, "從 0 只能往上一格");
            apply(&mut x, Op::Defs, &mut r);
            assert!(x.defs == 0 || x.defs == 30, "{x:?}");
            apply(&mut x, Op::DBoost, &mut r);
            assert_eq!(x.dboost, 0.5);
        }
        // 交配：兩邊一樣時不抽；不一樣才多抽，前面的基因抽到的一樣
        let mate = Genome { lr: 0.03, ..g0.clone() };
        let c1 = crossover(&g0, &mate, &mut Rng::new(9));
        let c2 = crossover(&g0, &Genome { defs: 30, dboost: 2.0, ..mate.clone() }, &mut Rng::new(9));
        assert_eq!(Genome { defs: 0, dboost: 0.0, ..c2.clone() }, c1);
        // 排在最後；其他工作不用時挑改法的順序、亂數和以前一樣
        assert_eq!(OPS[15..], [Op::Defs, Op::DBoost]);
        assert_eq!(FIRST_STAGE[6..], [Op::Defs, Op::DBoost]);
        assert_eq!((Op::from_key("defs"), Op::from_key("dboost")), (Some(Op::Defs), Some(Op::DBoost)));
        let none = |_: Op| OpStats::default();
        let old_never = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort];
        let never = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort, Op::Defs, Op::DBoost];
        let first = [Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort];
        for seed in 0..40 {
            let p = population_without(&base(), 5, seed, &none, &[], &never);
            assert!(p.iter().all(|c| c.genome.defs == 0 && c.genome.dboost == 0.0), "{p:?}");
            // 不用這兩個改法的工作（股市的幾個工作）：挑到的配方和加這兩個改法以前一模一樣
            let mut r = Rng::new(seed);
            let skip: Vec<Op> = OPS.into_iter().filter(|o| never.contains(o)).collect();
            let old_skip: Vec<Op> = OPS.into_iter().filter(|o| old_never.contains(o) || first.contains(o) || matches!(o, Op::Defs | Op::DBoost)).collect();
            assert_eq!(skip, old_skip);
            let _ = pick_op(&mut r, &none, &skip);
        }
    }

    #[test]
    fn question_form_title_genes_are_quiet_by_default_and_split_once() {
        // 第 16 節：沒設定時配方文字、人話都和第 15 節一樣，每種問法都用一般的標題加權
        let titled = Genome { pool: 100, title: 0.5, ..base() };
        assert!(!titled.to_text().contains("tdef") && !titled.to_text().contains("tshort") && !titled.describe().contains("問題標題加權"));
        assert!([QForm::Def, QForm::Short, QForm::Long].iter().all(|f| titled.title_for(*f) == 0.5));
        // 拆開：定義題 0.5、短問題 1、長問題用一般的 1
        let split = Genome { title: 1.0, tdef: Some(0.5), tshort: Some(1.0), ..titled.clone() };
        assert!(split.to_text().ends_with(";pool=100;title=1;tdef=0.5;tshort=1"), "{}", split.to_text());
        assert_eq!(Genome::from_text(&split.to_text(), 10).as_ref(), Some(&split));
        assert!(Genome::from_text(&format!("{};tdef=0.7", base().to_text()), 10).is_none(), "不在選項裡");
        assert_eq!((split.title_for(QForm::Def), split.title_for(QForm::Short), split.title_for(QForm::Long)), (0.5, 1.0, 1.0));
        assert!(split.describe().ends_with("、標題加權 1、定義題標題加權 0.5、短問題標題加權 1"), "{}", split.describe());
        assert_eq!(split.diff(&titled), "標題加權 0.5 → 1；定義題的標題加權 跟著一般的 → 0.5；短問題的標題加權 跟著一般的 → 1");
        assert!(split.continues(&titled), "只改第一步：可以接著學");
        assert_eq!(QForm::Def.name(), "定義題");
        // 突變：從現在實際用的值往旁邊移一格
        for seed in 0..30 {
            let mut r = Rng::new(seed);
            let mut g = titled.clone();
            apply(&mut g, Op::TDef, &mut r);
            assert!(g.tdef == Some(0.0) || g.tdef == Some(1.0), "{g:?}");
            assert_eq!((g.title, g.tshort), (0.5, None));
            apply(&mut g, Op::TShort, &mut r);
            assert!(g.tshort == Some(0.0) || g.tshort == Some(1.0), "{g:?}");
        }
        // 交配：兩邊一樣時不抽（其他工作的亂數抽法不變）；不一樣才多抽，前面的基因抽到的一樣
        let mate = Genome { lr: 0.03, ..titled.clone() };
        let mut r1 = Rng::new(9);
        let c1 = crossover(&titled, &mate, &mut r1);
        let mut r0 = Rng::new(9);
        for _ in 0..(6 + 10 + 3) {
            r0.uniform();
        }
        assert_eq!(r1.next_u64(), r0.next_u64(), "一樣時不多抽");
        let mut r2 = Rng::new(9);
        let c2 = crossover(&titled, &Genome { tdef: Some(1.0), tshort: Some(2.0), ..mate.clone() }, &mut r2);
        assert_eq!(Genome { tdef: None, tshort: None, ..c2.clone() }, c1);
        // 新的兩個改法排在最後：其他工作（不用它們）挑改法的順序、亂數和以前一樣
        assert_eq!(OPS[13..15], [Op::TDef, Op::TShort]);
        assert_eq!(FIRST_STAGE[4..6], [Op::TDef, Op::TShort]);
        assert_eq!(Op::from_key("tdef"), Some(Op::TDef));
        assert_eq!(Op::from_key("tshort"), Some(Op::TShort));
        let none = |_: Op| OpStats::default();
        let never = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort];
        for seed in 0..20 {
            let p = population_without(&base(), 5, seed, &none, &[], &never);
            assert!(p.iter().all(|c| c.genome.tdef.is_none() && c.genome.tshort.is_none()), "{p:?}");
        }
        // 一定試一次：工作組好的「拆開」放在固定的突變第一個，第二個照舊只改一個第一步的基因
        let dir = Direction { focus: FIRST_STAGE.to_vec(), n_focus: 2, extra: vec![(split.clone(), vec![Op::TDef, Op::Title])], ..Direction::default() };
        for seed in 0..20 {
            let p = population_directed(&titled, 5, seed, &none, &[], &[], &dir);
            assert_eq!(p.len(), 6);
            assert_eq!(p[1], Candidate { genome: split.clone(), ops: vec![Op::TDef, Op::Title], cross: false }, "{p:?}");
            assert_eq!(p[2].ops.len(), 1);
            assert!(FIRST_STAGE.contains(&p[2].ops[0]) && p[2].genome != split);
        }
    }

    #[test]
    fn par_map_keeps_order() {
        let v: Vec<u64> = (0..100).collect();
        assert_eq!(par_map(&v, |x| x * x), v.iter().map(|x| x * x).collect::<Vec<_>>());
        assert!(par_map(&Vec::<u64>::new(), |x| *x).is_empty());
    }
}

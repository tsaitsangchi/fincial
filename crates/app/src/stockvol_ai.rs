//! AI 核心挑戰個股未來 20 天的漲跌幅度（波動）（docs/preregistration/stock_vol_ai_core.md，2026-12-15 事先設定）。
//!
//! 使用者 2026-12-15 問「核心AI可以做股市預測了嗎?」，聽完回答（方向試過兩次都沒贏，建議改挑戰漲跌幅度）後說「開始事先登記」。
//! 頁面個股線圖的灰色範圍用的是風險模型（`train::stock_models` 的 stock_vol：ln 未來 20 日波動對 10 個線索的直線迴歸）。
//! 這裡的 AI 核心 = 風險模型的預測 + `fincial_nn` 小神經網路的修正（學風險模型在訓練資料上猜錯的部分），看能不能比風險模型準。
//!
//! - 資料：資料庫的個股面板（2012-07-01 起，和風險模型相同），唯讀開啟（[`load`]）。
//! - 每一年只用「那年第一個交易日往前 [`PURGE`] 個交易日」以前的資料（和資料庫裡 `risk-v1-walkforward` 的做法相同，[`folds`]）。
//! - 神經網路的訓練資料每 [`SAMPLE_EVERY`] 個交易日取一天；14 個線索標準化、截到 ±[`Z_CLIP`]；修正的目標除以它的標準差。
//! - 配方由 `fincial_nn::evolve` 只看選配方期每年的樣本外平方誤差找（[`search`]）。

use std::collections::BTreeMap;
use std::ops::RangeInclusive;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::{Datelike, NaiveDate};
use fincial_core::StockPanelRow;
use fincial_features::train;
pub use fincial_nn::evolve::{Genome, Op};
use fincial_nn::evolve::{self, OpStats};
use fincial_nn::{Act, Mlp, TrainConfig};
use rusqlite::types::ValueRef;
use rusqlite::{Connection, OpenFlags};
use serde::Serialize;

/// 14 個線索（AI 核心的輸入順序）：風險模型的 10 個（`train::STOCK_LOG`、`train::STOCK_RAW`），加上面板裡已有的 4 個
pub const FEATURES: [&str; 14] = [
    "vol_20",
    "vol_60",
    "idio_vol_60",
    "max_ret_20",
    "margin_util",
    "short_margin_ratio",
    "log_turnover_60",
    "beta_60",
    "is_loss",
    "high_250_gap",
    "ret_5",
    "ret_20",
    "gap_ma20",
    "volume_ratio_5_60",
];
/// 哪些線索取對數（最小 [`LOG_CLIP`]）：風險模型的 3 個波動，加上成交量比
pub const LOGGED: [bool; 14] = [true, true, true, false, false, false, false, false, false, false, false, false, false, true];
/// 風險模型用前幾個線索
pub const RISK_N: usize = 10;
/// 取對數前的最小值（和 `train.rs` 的 LOG_CLIP 相同）
pub const LOG_CLIP: f64 = 1e-4;
/// 訓練資料的截止：預測那一年第一個交易日往前幾個交易日（和 `train.rs` 的 STOCK_PURGE、ml/stock_risk.py 的 PURGE 相同）
pub const PURGE: i64 = 25;
/// 神經網路的訓練資料：面板交易日序號除以這個數餘 0 的那幾天
pub const SAMPLE_EVERY: i64 = 5;
/// 神經網路至少要有這麼多訓練樣本，那一年才預測
pub const MIN_TRAIN: usize = 1000;
/// 標準化以後截到 ±這個數
pub const Z_CLIP: f64 = 5.0;
/// 每個配方用幾個初始亂數（配方的種子、種子 + 1 …）
pub const SEEDS: u64 = 3;
/// 自我進化幾輪、每輪幾個新配方、名人堂記幾個
pub const ROUNDS: usize = 6;
pub const MUTANTS: usize = 5;
pub const ELITE: usize = 6;
/// 起點配方的種子
pub const START_SEED: u64 = 20_261_215;
/// 這個工作不用的改法：錯題權重（固定 1）、書庫的候選段落、鄰段、標題加權、標題比對
pub const NEVER: [Op; 9] = [Op::Hard, Op::Pool, Op::Near, Op::Title, Op::TMatch, Op::TDef, Op::TShort, Op::Defs, Op::DBoost];
/// 頁面灰色範圍 75% 的那條線（`stockturn::probs` 的 Z）
pub const Z75: f64 = 0.6744897501960817;

/// 上線用的配方：2026-12-15 檢驗通過時自我進化選出的（data/stock_vol_ai_core.json 的 champion_text；docs/preregistration/stock_vol_ai_core.md）
pub const LIVE_RECIPE: &str = "hidden=12;act=relu;lr=0.01;epochs=1000;wd=0.00001;hard=1;mask=11111111111111;seed=20261215";
/// 寫進 risk_predictions 的模型版本和名稱（和風險模型的 pred_vol_20 分開，讀風險模型的地方不受影響）
pub const LIVE_VERSION: &str = "ai-vol-v1";
pub const LIVE_METRIC: &str = "ai_vol_20";

/// 起點配方：隱藏層 12（tanh）、學習率 0.01、300 輪、權重衰減 0.0001、14 個線索全用（和前兩次挑戰相同）
pub fn start_genome() -> Genome {
    Genome::new(FEATURES.len(), 12, Act::Tanh, 0.01, 300, 1e-4, 1.0, START_SEED)
}

/// 面板的資料：每列一檔股票的一天（依日期、代號排）
#[derive(Debug, Clone, Default)]
pub struct Data {
    pub date: Vec<NaiveDate>,
    pub sid: Vec<String>,
    /// 面板交易日序號（2012-07-01 以後第幾個交易日，從 0 起）
    pub day: Vec<i64>,
    /// 14 個線索的原始值（還沒取對數；缺值是 NaN）
    pub raw: Vec<[f64; 14]>,
    /// ln(未來 20 日波動)；還不知道的是 None
    pub y: Vec<Option<f64>>,
    /// ln(1 + fwd_ret_20)；還不知道的是 None
    pub r20: Vec<Option<f64>>,
}

/// 從資料庫讀的欄位：風險模型的欄位（`train::stock_columns()`，`train::stock_outcomes` 照這個順序找），再加上 4 個線索和 fwd_ret_20
pub fn columns() -> Vec<&'static str> {
    let mut c = train::stock_columns();
    c.extend(["ret_5", "ret_20", "gap_ma20", "volume_ratio_5_60", "fwd_ret_20"]);
    c
}

/// 唯讀開啟資料庫，讀 [`train::STOCK_START`] 以後的個股面板（和 `stock_panel_columns` 同樣的轉換：整數當小數，其他是缺值）
pub fn load(db: &Path) -> Result<Data> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let cols = columns();
    let select = cols.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(", ");
    let mut stmt = conn.prepare(&format!("SELECT date, stock_id, {select} FROM stock_panel WHERE date >= ?1 ORDER BY date, stock_id"))?;
    let n = cols.len();
    let start = train::STOCK_START.format("%Y-%m-%d").to_string();
    let rows = stmt
        .query_map([start], |r| {
            let mut values = Vec::with_capacity(n);
            for i in 0..n {
                values.push(match r.get_ref(i + 2)? {
                    ValueRef::Real(x) => Some(x),
                    ValueRef::Integer(x) => Some(x as f64),
                    _ => None,
                });
            }
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, values))
        })?
        .map(|row| {
            let (date, stock_id, values) = row?;
            let date = NaiveDate::parse_from_str(&date, "%Y-%m-%d").with_context(|| format!("日期 {date}"))?;
            Ok(StockPanelRow { date, stock_id, industry: String::new(), values })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(from_rows(&rows))
}

/// 面板列（欄位依 [`columns`]，依日期、代號排）→ [`Data`]。未來 20 日波動用 `train::stock_outcomes`（和風險模型同一個算法）
pub fn from_rows(rows: &[StockPanelRow]) -> Data {
    let cols = columns();
    let idx = |name: &str| cols.iter().position(|c| *c == name).expect("固定欄位");
    let fi: Vec<usize> = FEATURES.iter().map(|f| idx(f)).collect();
    let i20 = idx("fwd_ret_20");
    let out = train::stock_outcomes(rows);
    Data {
        date: rows.iter().map(|r| r.date).collect(),
        sid: rows.iter().map(|r| r.stock_id.clone()).collect(),
        day: out.day.clone(),
        raw: rows
            .iter()
            .map(|r| {
                let mut a = [f64::NAN; 14];
                for (j, &k) in fi.iter().enumerate() {
                    a[j] = r.values[k].filter(|v| v.is_finite()).unwrap_or(f64::NAN);
                }
                a
            })
            .collect(),
        y: out.future_vol.iter().map(|v| v.filter(|v| *v > 0.0).map(f64::ln)).collect(),
        r20: rows.iter().map(|r| r.values[i20].filter(|v| v.is_finite() && *v > -1.0).map(f64::ln_1p)).collect(),
    }
}

/// 一年：直線模型的預測，和神經網路的訓練、預測資料
#[derive(Debug, Clone)]
pub struct Fold {
    pub year: i32,
    /// 預測的樣本（在 [`Data`] 裡的位置）：那一年每一個交易日
    pub test: Vec<usize>,
    /// 風險模型（10 個線索的直線）的截距、係數
    pub risk_coef: (f64, Vec<f64>),
    /// 風險模型、14 個線索的直線模型，對預測樣本的 ln 波動（和 `test` 一一對應）
    pub risk: Vec<f64>,
    pub line14: Vec<f64>,
    /// 神經網路的訓練資料（標準化、截過的 14 個線索）與目標（ln 實際波動 − 風險模型的預測，÷ `r_sd`）
    pub x: Vec<Vec<f64>>,
    pub y: Vec<f64>,
    /// 修正目標的標準差（預測時乘回去）
    pub r_sd: f64,
    /// 預測樣本標準化、截過的 14 個線索（和 `test` 一一對應）
    pub xt: Vec<Vec<f64>>,
    /// 直線模型的訓練筆數
    pub n_line: usize,
}

/// ln 以前補缺值、取對數：和 `train::stock_models` 的 design 相同
fn transform(raw: &[f64; 14], med: &[f64]) -> [f64; 14] {
    let mut t = [0.0; 14];
    for j in 0..14 {
        let v = if raw[j].is_finite() { raw[j] } else { med[j] };
        t[j] = if LOGGED[j] { v.max(LOG_CLIP).ln() } else { v };
    }
    t
}

fn mean_sd(v: impl Iterator<Item = f64> + Clone) -> (f64, f64) {
    let n = v.clone().count();
    if n < 2 {
        return (0.0, 1.0);
    }
    let mean = v.clone().sum::<f64>() / n as f64;
    let var = v.map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64;
    (mean, if var > 0.0 { var.sqrt() } else { 1.0 })
}

fn line(b: f64, w: &[f64], t: &[f64]) -> f64 {
    b + w.iter().zip(t).map(|(a, x)| a * x).sum::<f64>()
}

/// `years` 每一年的 [`Fold`]。直線模型用截止日以前、結果已知的全部樣本；神經網路用其中每 [`SAMPLE_EVERY`] 個交易日的一天
/// （少於 [`MIN_TRAIN`] 個就不預測那一年）
pub fn folds(d: &Data, years: RangeInclusive<i32>) -> Vec<Fold> {
    let mut out = Vec::new();
    for year in years {
        let test: Vec<usize> = (0..d.date.len()).filter(|&i| d.date[i].year() == year).collect();
        let Some(first) = test.iter().map(|&i| d.day[i]).min() else { continue };
        out.extend(build_fold(d, year, test, first - PURGE));
    }
    out
}

/// 最新一天的 [`Fold`]：訓練用「最新一天往前 [`PURGE`] 個交易日」以前的資料（和 `train::stock_models` 每次重新訓練的截止相同），
/// 預測最新一天每一檔。上線用（docs/preregistration/stock_vol_ai_core.md「通過以後」）
pub fn latest_fold(d: &Data) -> Option<Fold> {
    let last = *d.day.iter().max()?;
    let test: Vec<usize> = (0..d.date.len()).filter(|&i| d.day[i] == last).collect();
    let year = d.date[*test.first()?].year();
    build_fold(d, year, test, last - PURGE)
}

/// 一個 [`Fold`]：`cut` 以前（交易日序號 < `cut`）的資料訓練，預測 `test`
fn build_fold(d: &Data, year: i32, test: Vec<usize>, cut: i64) -> Option<Fold> {
    {
        let train_rows: Vec<usize> = (0..d.date.len()).filter(|&i| d.day[i] < cut).collect();
        let med: Vec<f64> = (0..14).map(|j| train::median(train_rows.iter().map(|&i| Some(d.raw[i][j]))).unwrap_or(0.0)).collect();
        let known: Vec<usize> = train_rows.iter().copied().filter(|&i| d.y[i].is_some()).collect();
        if known.len() < FEATURES.len() + 2 {
            return None;
        }
        let tk: Vec<[f64; 14]> = known.iter().map(|&i| transform(&d.raw[i], &med)).collect();
        let yk: Vec<f64> = known.iter().map(|&i| d.y[i].expect("已篩選")).collect();
        let fit = |n: usize| {
            let cols: Vec<Vec<f64>> = (0..n).map(|j| tk.iter().map(|t| t[j]).collect()).collect();
            train::ols(&cols, &yk)
        };
        let (b10, w10) = fit(RISK_N);
        let (b14, w14) = fit(FEATURES.len());

        // 神經網路：每 SAMPLE_EVERY 個交易日一天
        let nn: Vec<usize> = (0..known.len()).filter(|&k| d.day[known[k]].rem_euclid(SAMPLE_EVERY) == 0).collect();
        if nn.len() < MIN_TRAIN {
            return None;
        }
        let stats: Vec<(f64, f64)> = (0..14).map(|j| mean_sd(nn.iter().map(|&k| tk[k][j]))).collect();
        let z = |t: &[f64; 14]| -> Vec<f64> { (0..14).map(|j| ((t[j] - stats[j].0) / stats[j].1).clamp(-Z_CLIP, Z_CLIP)).collect() };
        let resid: Vec<f64> = nn.iter().map(|&k| yk[k] - line(b10, &w10, &tk[k][..RISK_N])).collect();
        let (_, r_sd) = mean_sd(resid.iter().copied());
        let tt: Vec<[f64; 14]> = test.iter().map(|&i| transform(&d.raw[i], &med)).collect();
        Some(Fold {
            year,
            risk: tt.iter().map(|t| line(b10, &w10, &t[..RISK_N])).collect(),
            line14: tt.iter().map(|t| line(b14, &w14, t)).collect(),
            xt: tt.iter().map(z).collect(),
            x: nn.iter().map(|&k| z(&tk[k])).collect(),
            y: resid.iter().map(|r| r / r_sd).collect(),
            r_sd,
            risk_coef: (b10, w10),
            n_line: known.len(),
            test,
        })
    }
}

/// 一個配方：[`SEEDS`] 個初始亂數各訓練一個網路
pub struct Ensemble {
    pub genome: Genome,
    pub nets: Vec<Mlp>,
}

impl Ensemble {
    pub fn fit(x: &[Vec<f64>], y: &[f64], g: &Genome) -> Self {
        let xs: Vec<Vec<f64>> = x.iter().map(|r| g.pick(r)).collect();
        let nets = (0..SEEDS)
            .map(|k| {
                let mut net = Genome { seed: g.seed.wrapping_add(k), ..g.clone() }.new_net();
                fincial_nn::train_regression(&mut net, &xs, y, TrainConfig { epochs: g.epochs, lr: g.lr, wd: g.wd });
                net
            })
            .collect();
        Self { genome: g.clone(), nets }
    }

    /// 和 [`Ensemble::fit`] 一樣，只是 [`SEEDS`] 個網路同時訓練（只訓練一個配方時用；結果和 `fit` 一樣）
    pub fn fit_parallel(x: &[Vec<f64>], y: &[f64], g: &Genome) -> Self {
        let xs: Vec<Vec<f64>> = x.iter().map(|r| g.pick(r)).collect();
        let seeds: Vec<u64> = (0..SEEDS).collect();
        let nets = evolve::par_map(&seeds, |&k| {
            let mut net = Genome { seed: g.seed.wrapping_add(k), ..g.clone() }.new_net();
            fincial_nn::train_regression(&mut net, &xs, y, TrainConfig { epochs: g.epochs, lr: g.lr, wd: g.wd });
            net
        });
        Self { genome: g.clone(), nets }
    }

    /// 修正（標準化以後的單位）：每個網路的輸出取平均
    pub fn predict(&self, row: &[f64]) -> f64 {
        let x = self.genome.pick(row);
        self.nets.iter().map(|n| n.forward(&x)[0]).sum::<f64>() / self.nets.len().max(1) as f64
    }
}

/// AI 核心對一年每個預測樣本的 ln 波動：風險模型的預測 + 修正 × `r_sd`
fn fold_preds(f: &Fold, g: &Genome) -> Vec<f64> {
    let e = Ensemble::fit(&f.x, &f.y, g);
    f.xt.iter().zip(&f.risk).map(|(r, base)| base + f.r_sd * e.predict(r)).collect()
}

/// 一個配方在 `folds` 每個預測樣本的 ln 波動：(樣本的位置, 預測)。每年分開訓練，幾個執行緒一起做，結果和一個一個做一樣
pub fn walk(folds: &[Fold], g: &Genome) -> Vec<(usize, f64)> {
    let ks: Vec<usize> = (0..folds.len()).collect();
    let preds = evolve::par_map(&ks, |&k| fold_preds(&folds[k], g));
    (0..folds.len()).flat_map(|k| folds[k].test.iter().copied().zip(preds[k].iter().copied()).collect::<Vec<_>>()).collect()
}

/// 選配方的成績：結果已知的樣本的平均平方誤差（ln 波動），越低越好
pub fn score(d: &Data, preds: &[(usize, f64)]) -> f64 {
    let v: Vec<f64> = preds.iter().filter_map(|&(i, p)| d.y[i].map(|y| (p - y).powi(2))).collect();
    if v.is_empty() { f64::INFINITY } else { v.iter().sum::<f64>() / v.len() as f64 }
}

/// 自我進化試過的一個配方
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Trial {
    /// 第幾輪（0 是起點配方）
    pub round: usize,
    pub genome: String,
    pub text: String,
    /// 和那一輪的現任差在哪裡
    pub mutation: String,
    pub cross: bool,
    pub ops: Vec<String>,
    /// 一個網路的權重數
    pub weights: usize,
    /// 選配方期的平均平方誤差
    pub score: f64,
    /// 這一輪的第一名而且比現任好，換成現任
    pub won: bool,
}

/// 自我進化的結果
#[derive(Debug, Clone, Serialize)]
pub struct Search {
    #[serde(skip)]
    pub champion: Genome,
    pub champion_text: String,
    pub champion_describe: String,
    pub champion_score: f64,
    pub start_score: f64,
    /// 風險模型在選配方期的平均平方誤差（參考）
    pub risk_score: f64,
    pub trials: Vec<Trial>,
    /// 每種改法：[試過, 贏過那一輪的現任]
    pub ops: BTreeMap<String, [u32; 2]>,
}

/// 自我進化：從 `start` 開始 `rounds` 輪，每輪從現任變出 `mutants` 個新配方（名人堂有配方時最多 2 個交配），
/// 選配方期 `folds` 的 [`score`] 比現任低才換。和 `stockdir_ai::search` 相同的做法，只是成績換成平方誤差
pub fn search(d: &Data, folds: &[Fold], start: Genome, rounds: usize, mutants: usize, log: &mut dyn FnMut(&str)) -> Search {
    let weights = |g: &Genome| g.new_net().n_params();
    let risk_preds: Vec<(usize, f64)> = folds.iter().flat_map(|f| f.test.iter().copied().zip(f.risk.iter().copied()).collect::<Vec<_>>()).collect();
    let risk_score = score(d, &risk_preds);
    let mut champ = start;
    let mut champ_score = score(d, &walk(folds, &champ));
    let start_score = champ_score;
    log(&format!("風險模型：選配方期平方誤差 {risk_score:.5}"));
    log(&format!("起點配方：{}（{} 個權重）；選配方期平方誤差 {champ_score:.5}", champ.describe(), weights(&champ)));
    let mut trials = vec![Trial {
        round: 0,
        genome: champ.describe(),
        text: champ.to_text(),
        mutation: String::new(),
        cross: false,
        ops: Vec::new(),
        weights: weights(&champ),
        score: champ_score,
        won: false,
    }];
    let mut ops: BTreeMap<String, [u32; 2]> = BTreeMap::new();
    let mut elite: Vec<Genome> = Vec::new();
    for round in 1..=rounds {
        let seed = START_SEED.wrapping_add(round as u64 * 1_000_003);
        let stats = |o: Op| {
            let v = ops.get(o.key()).copied().unwrap_or([0, 0]);
            OpStats { tried: v[0], wins: v[1], bonus: 0.0 }
        };
        let pop = evolve::population_without(&champ, mutants, seed, &stats, &elite, &NEVER);
        let cands: Vec<&evolve::Candidate> = pop.iter().skip(1).collect();
        // 每個（新配方, 年）一個工作，幾個執行緒一起做
        let jobs: Vec<(usize, usize)> = (0..cands.len()).flat_map(|c| (0..folds.len()).map(move |k| (c, k))).collect();
        let preds = evolve::par_map(&jobs, |&(c, k)| fold_preds(&folds[k], &cands[c].genome));
        let per_cand: Vec<Vec<(usize, f64)>> = (0..cands.len())
            .map(|c| {
                (0..folds.len())
                    .flat_map(|k| folds[k].test.iter().copied().zip(preds[c * folds.len() + k].iter().copied()).collect::<Vec<_>>())
                    .collect()
            })
            .collect();
        let scores: Vec<f64> = per_cand.iter().map(|p| score(d, p)).collect();
        // 這一輪最好的：成績低、權重少、先出現
        let best = (0..cands.len()).min_by(|&a, &b| {
            scores[a].total_cmp(&scores[b]).then(weights(&cands[a].genome).cmp(&weights(&cands[b].genome))).then(a.cmp(&b))
        });
        for (c, cand) in cands.iter().enumerate() {
            let won = scores[c] < champ_score;
            let keys: Vec<String> = if cand.cross { vec!["cross".to_string()] } else { cand.ops.iter().map(|o| o.key().to_string()).collect() };
            for key in &keys {
                let e = ops.entry(key.clone()).or_insert([0, 0]);
                e[0] += 1;
                e[1] += u32::from(won);
            }
            trials.push(Trial {
                round,
                genome: cand.genome.describe(),
                text: cand.genome.to_text(),
                mutation: if cand.cross { format!("交配：{}", cand.genome.diff(&champ)) } else { cand.genome.diff(&champ) },
                cross: cand.cross,
                ops: keys,
                weights: weights(&cand.genome),
                score: scores[c],
                won: Some(c) == best && won,
            });
        }
        let Some(b) = best else { continue };
        let round_best = if scores[b] < champ_score { cands[b].genome.clone() } else { champ.clone() };
        if !elite.contains(&round_best) {
            elite.push(round_best);
            if elite.len() > ELITE {
                elite.remove(0);
            }
        }
        if scores[b] < champ_score {
            log(&format!("第 {round} 輪：換成 {}（{}）；平方誤差 {champ_score:.5} → {:.5}", cands[b].genome.describe(), cands[b].genome.diff(&champ), scores[b]));
            champ = cands[b].genome.clone();
            champ_score = scores[b];
        } else {
            log(&format!("第 {round} 輪：沒有比現任好的（這一輪最好 {:.5}，現任 {champ_score:.5}）", scores[b]));
        }
    }
    Search {
        champion_text: champ.to_text(),
        champion_describe: champ.describe(),
        champion: champ,
        champion_score: champ_score,
        start_score,
        risk_score,
        trials,
        ops,
    }
}

/// 資料庫裡風險模型逐年的歷史預測（`risk-v1-walkforward` 的 pred_vol_20，年化波動），技術檢查用；唯讀開啟
pub fn db_walkforward(db: &Path) -> Result<std::collections::HashMap<(NaiveDate, String), f64>> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let mut stmt = conn.prepare(
        "SELECT date, id, value FROM risk_predictions WHERE model_version = 'risk-v1-walkforward' AND scope = 'stock' AND metric = 'pred_vol_20'",
    )?;
    let rows = stmt.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?, r.get::<_, f64>(2)?)))?;
    let mut out = std::collections::HashMap::new();
    for row in rows {
        let (d, id, v) = row?;
        out.insert((NaiveDate::parse_from_str(&d, "%Y-%m-%d").with_context(|| format!("日期 {d}"))?, id), v);
    }
    Ok(out)
}

/// 上線：最新一天每一檔的波動（年化）
#[derive(Debug, Clone)]
pub struct Live {
    pub date: NaiveDate,
    /// 直線模型、神經網路的訓練筆數
    pub n_line: usize,
    pub n_nn: usize,
    /// (代號, 風險模型同一天截止重算的波動, AI 核心的波動)
    pub rows: Vec<(String, f64, f64)>,
}

/// 用上線的配方（[`LIVE_RECIPE`]），以最新一天往前 [`PURGE`] 個交易日以前的全部資料訓練，預測最新一天每一檔（每次重新訓練，和檢驗時同樣的做法）
pub fn live(d: &Data) -> Option<Live> {
    let g = Genome::from_text(LIVE_RECIPE, FEATURES.len())?;
    let f = latest_fold(d)?;
    let e = Ensemble::fit_parallel(&f.x, &f.y, &g);
    let rows = f
        .test
        .iter()
        .enumerate()
        .map(|(j, &i)| (d.sid[i].clone(), f.risk[j].exp(), (f.risk[j] + f.r_sd * e.predict(&f.xt[j])).exp()))
        .filter(|(_, _, v)| v.is_finite() && *v > 0.0)
        .collect();
    Some(Live { date: d.date[f.test[0]], n_line: f.n_line, n_nn: f.x.len(), rows })
}

/// 資料庫裡已經有這一天的 AI 核心波動（[`LIVE_METRIC`]）嗎；唯讀開啟
pub fn has_live(db: &Path, date: NaiveDate) -> Result<bool> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let n: i64 = conn.query_row(
        "SELECT COUNT(*) FROM risk_predictions WHERE scope = 'stock' AND metric = ?1 AND date = ?2",
        [LIVE_METRIC, &date.format("%Y-%m-%d").to_string()],
        |r| r.get(0),
    )?;
    Ok(n > 0)
}

/// 頁面現在用的個股波動（和 `stockturn::probs::risk_today` 同樣的查詢：最新一天，模型版本後面的蓋過前面的）；唯讀開啟
pub fn page_vol(db: &Path) -> Result<(Option<NaiveDate>, std::collections::HashMap<String, f64>)> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let last: Option<String> =
        conn.query_row("SELECT MAX(date) FROM risk_predictions WHERE scope = 'stock' AND metric = 'pred_vol_20'", [], |r| r.get(0))?;
    let mut st = conn.prepare("SELECT id, value FROM risk_predictions WHERE scope = 'stock' AND date = ? AND metric = 'pred_vol_20' ORDER BY model_version")?;
    let mut out = std::collections::HashMap::new();
    for row in st.query_map([&last], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<f64>>(1)?)))? {
        let (sid, v) = row?;
        if let Some(v) = v {
            out.insert(sid, v);
        }
    }
    Ok((last.and_then(|d| NaiveDate::parse_from_str(&d, "%Y-%m-%d").ok()), out))
}

/// 股票名稱（securities 表）；唯讀開啟
pub fn stock_names(db: &Path) -> Result<std::collections::HashMap<String, String>> {
    let conn = Connection::open_with_flags(db, OpenFlags::SQLITE_OPEN_READ_ONLY).with_context(|| format!("開不了 {}", db.display()))?;
    let mut st = conn.prepare("SELECT stock_id, name FROM securities")?;
    let rows = st.query_map([], |r| Ok((r.get::<_, String>(0)?, r.get::<_, Option<String>>(1)?.unwrap_or_default())))?;
    Ok(rows.collect::<rusqlite::Result<_>>()?)
}

/// 實際 20 日報酬落在灰色範圍第 20 天 25%–75%（今天 × e^(±Z75 × 波動 × √(20/252))）裡面的比例；`pred` 是 ln 波動
pub fn coverage(pred: &[f64], r20: &[f64]) -> f64 {
    let k = Z75 * (20.0f64 / 252.0).sqrt();
    let inside = pred.iter().zip(r20).filter(|(p, r)| r.abs() <= k * p.exp()).count();
    inside as f64 / pred.len().max(1) as f64
}

/// 和 [`coverage`] 一樣，但範圍是第 20 天 10%–90%（淺色）：今天 × e^(±1.2816 × 波動 × √(20/252))
pub fn coverage80(pred: &[f64], r20: &[f64]) -> f64 {
    let k = 1.2815515655446004 * (20.0f64 / 252.0).sqrt();
    let inside = pred.iter().zip(r20).filter(|(p, r)| r.abs() <= k * p.exp()).count();
    inside as f64 / pred.len().max(1) as f64
}

/// 平均排名（同分取平均）
fn ranks(v: &[f64]) -> Vec<f64> {
    let mut idx: Vec<usize> = (0..v.len()).collect();
    idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
    let mut r = vec![0.0; v.len()];
    let mut i = 0;
    while i < idx.len() {
        let mut j = i;
        while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
            j += 1;
        }
        let avg = (i + j) as f64 / 2.0 + 1.0;
        for &k in &idx[i..=j] {
            r[k] = avg;
        }
        i = j + 1;
    }
    r
}

/// 排名相關（Spearman；同分取平均排名，和 pandas 相同）
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    let (ra, rb) = (ranks(a), ranks(b));
    let n = ra.len() as f64;
    if n < 2.0 {
        return f64::NAN;
    }
    let (ma, mb) = (ra.iter().sum::<f64>() / n, rb.iter().sum::<f64>() / n);
    let cov: f64 = ra.iter().zip(&rb).map(|(x, y)| (x - ma) * (y - mb)).sum();
    let va: f64 = ra.iter().map(|x| (x - ma).powi(2)).sum();
    let vb: f64 = rb.iter().map(|y| (y - mb).powi(2)).sum();
    if va == 0.0 || vb == 0.0 { f64::NAN } else { cov / (va * vb).sqrt() }
}

/// 每天的排名相關取平均（`dates` 依日期排好；一天至少 3 檔才算）
pub fn daily_spearman(dates: &[NaiveDate], pred: &[f64], actual: &[f64]) -> f64 {
    let mut by_day: BTreeMap<NaiveDate, (Vec<f64>, Vec<f64>)> = BTreeMap::new();
    for ((d, p), a) in dates.iter().zip(pred).zip(actual) {
        let e = by_day.entry(*d).or_default();
        e.0.push(*p);
        e.1.push(*a);
    }
    let v: Vec<f64> = by_day.values().filter(|(p, _)| p.len() >= 3).map(|(p, a)| spearman(p, a)).filter(|x| x.is_finite()).collect();
    v.iter().sum::<f64>() / v.len().max(1) as f64
}

/// 依 `key` 的 20%、40%、60%、80% 分位數分 5 組（0–4；等於切點的算在下面那一組）
pub fn quintile_groups(key: &[f64]) -> Vec<usize> {
    let cuts: Vec<f64> = [0.2, 0.4, 0.6, 0.8].iter().map(|q| train::quantile(key, *q)).collect();
    key.iter().map(|v| cuts.iter().filter(|c| v > c).count()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_ten_features_are_the_risk_models() {
        let risk: Vec<&str> = train::STOCK_LOG.iter().chain(train::STOCK_RAW.iter()).copied().collect();
        assert_eq!(&FEATURES[..RISK_N], &risk[..]);
        for (j, f) in FEATURES.iter().enumerate() {
            assert_eq!(LOGGED[j], train::STOCK_LOG.contains(f) || *f == "volume_ratio_5_60", "{f}");
        }
        assert!(columns().starts_with(&train::stock_columns()));
    }

    /// 合成的面板：2 檔、2015-09-01 起連續 160 天；線索、每天的報酬都會變
    fn panel() -> Vec<StockPanelRow> {
        let start = NaiveDate::from_ymd_opt(2015, 9, 1).unwrap();
        let mut rows = Vec::new();
        for t in 0..160i64 {
            for (s, sid) in ["1101", "2330"].iter().enumerate() {
                let f = |k: f64| ((t as f64) * (0.37 + 0.11 * k) + s as f64 * 1.3 + k).sin();
                let cols = columns();
                let mut values = vec![None; cols.len()];
                let set = |values: &mut Vec<Option<f64>>, name: &str, v: Option<f64>| {
                    let i = cols.iter().position(|c| *c == name).unwrap();
                    values[i] = v;
                };
                set(&mut values, "vol_20", Some(0.3 + 0.1 * f(1.0)));
                set(&mut values, "vol_60", Some(0.3 + 0.08 * f(2.0)));
                set(&mut values, "idio_vol_60", if t % 17 == 3 { None } else { Some(0.2 + 0.05 * f(3.0)) });
                set(&mut values, "max_ret_20", Some(0.05 + 0.02 * f(4.0)));
                set(&mut values, "margin_util", Some(0.2 + 0.1 * f(5.0)));
                set(&mut values, "short_margin_ratio", Some(0.1 + 0.05 * f(6.0)));
                set(&mut values, "log_turnover_60", Some(20.0 + f(7.0)));
                set(&mut values, "beta_60", Some(1.0 + 0.3 * f(8.0)));
                set(&mut values, "is_loss", Some(if (t + s as i64) % 7 == 0 { 1.0 } else { 0.0 }));
                set(&mut values, "high_250_gap", Some(-0.1 + 0.05 * f(9.0)));
                set(&mut values, "ret_5", Some(0.02 * f(10.0)));
                set(&mut values, "ret_20", Some(0.05 * f(11.0)));
                set(&mut values, "gap_ma20", Some(0.03 * f(12.0)));
                set(&mut values, "volume_ratio_5_60", Some(1.0 + 0.5 * f(13.0)));
                set(&mut values, "fwd_ret_1", Some(0.02 * f(14.0) * (1.0 + 0.5 * f(1.0))));
                set(&mut values, "excess_20", Some(0.05 * f(15.0)));
                set(&mut values, "fwd_ret_20", Some(0.08 * f(16.0)));
                rows.push(StockPanelRow { date: start + chrono::Duration::days(t), stock_id: sid.to_string(), industry: String::new(), values });
            }
        }
        rows
    }

    /// 風險模型的部分和 `train::stock_models` 算出來的一樣（同樣的截止日：2016 年第一天往前 25 天）
    #[test]
    fn risk_part_equals_the_live_risk_model() {
        let rows = panel();
        let d = from_rows(&rows);
        // 2016 年第一天的序號；stock_models 用「最後一天往前 25 天」當截止，所以只給它到那一天為止的資料
        let first = (0..d.date.len()).filter(|&i| d.date[i].year() == 2016).map(|i| d.day[i]).min().unwrap();
        let upto: Vec<StockPanelRow> = rows.iter().zip(&d.day).filter(|(_, day)| **day <= first).map(|(r, _)| r.clone()).collect();
        let (_, models) = train::stock_models(&upto).unwrap();
        let spec = &models.iter().find(|(n, _)| n == "stock_vol").unwrap().1;
        // 合成資料只有 2 檔，神經網路的訓練樣本不到 MIN_TRAIN；直接算直線的部分
        let train_rows: Vec<usize> = (0..d.date.len()).filter(|&i| d.day[i] < first - PURGE).collect();
        let med: Vec<f64> = (0..14).map(|j| train::median(train_rows.iter().map(|&i| Some(d.raw[i][j]))).unwrap_or(0.0)).collect();
        let known: Vec<usize> = train_rows.iter().copied().filter(|&i| d.y[i].is_some()).collect();
        let tk: Vec<[f64; 14]> = known.iter().map(|&i| transform(&d.raw[i], &med)).collect();
        let cols: Vec<Vec<f64>> = (0..RISK_N).map(|j| tk.iter().map(|t| t[j]).collect()).collect();
        let (b, w) = train::ols(&cols, &known.iter().map(|&i| d.y[i].unwrap()).collect::<Vec<_>>());
        assert!((b - spec.intercept).abs() < 1e-9, "{b} {}", spec.intercept);
        for (j, t) in spec.terms.iter().enumerate() {
            assert_eq!(t.feature, FEATURES[j]);
            assert!((w[j] - t.coef).abs() < 1e-9, "{} {} {}", t.feature, w[j], t.coef);
            assert!((med[j] - t.impute).abs() < 1e-12, "{} 補值", t.feature);
        }
    }

    /// 直接造 Data：ln 波動 = 0.8 × ln(vol_20) + 0.5 × (ret_5 / 0.02)²（彎的），直線學不到後半，神經網路的修正學得到
    fn curved(years: i32) -> Data {
        let mut d = Data::default();
        let mut day = 0i64;
        for y in 0..years {
            for k in 0..250 {
                let date = NaiveDate::from_ymd_opt(2016 + y, 1, 1).unwrap() + chrono::Duration::days(k);
                for s in 0..12 {
                    let f = |m: f64| ((day as f64) * (0.29 + 0.07 * m) + s as f64 * 0.9 + m * 1.7).sin();
                    // 每個線索都會變（固定不變的欄位會讓直線迴歸解不出來）；取對數的都是正的
                    let mut raw = [0.0; 14];
                    for (j, r) in raw.iter_mut().enumerate() {
                        *r = if LOGGED[j] { 0.3 + 0.1 * f(20.0 + j as f64) } else { 0.1 * f(20.0 + j as f64) };
                    }
                    raw[0] = 0.3 + 0.15 * f(1.0);
                    raw[10] = 0.02 * f(3.0);
                    let ln_v = 0.8 * raw[0].ln() + 0.5 * (raw[10] / 0.02).powi(2);
                    d.date.push(date);
                    d.sid.push(format!("{s}"));
                    d.day.push(day);
                    d.raw.push(raw);
                    d.y.push(Some(ln_v));
                    d.r20.push(Some(0.0));
                }
                day += 1;
            }
        }
        d
    }

    #[test]
    fn correction_learns_what_the_line_misses() {
        let d = curved(3);
        let f = folds(&d, 2018..=2018);
        assert_eq!(f.len(), 1);
        let f0 = &f[0];
        // 截止日：2018 年第一天往前 25 天以前
        let first = f0.test.iter().map(|&i| d.day[i]).min().unwrap();
        assert!(f0.n_line == (first - PURGE) as usize * 12, "直線模型的訓練筆數 {}", f0.n_line);
        assert!(f0.x.len() >= MIN_TRAIN && f0.x.iter().flatten().all(|v| v.abs() <= Z_CLIP));
        let g = Genome::new(FEATURES.len(), 8, Act::Tanh, 0.02, 400, 0.0, 1.0, 7);
        let ai = walk(&f, &g);
        let risk: Vec<(usize, f64)> = f0.test.iter().copied().zip(f0.risk.iter().copied()).collect();
        let (s_ai, s_risk) = (score(&d, &ai), score(&d, &risk));
        assert!(s_ai < s_risk / 3.0, "AI 核心 {s_ai}，風險模型 {s_risk}");
        // 同一個配方再跑一次，結果一樣
        assert_eq!(ai, walk(&f, &g));
    }

    #[test]
    fn latest_fold_and_parallel_fit() {
        let d = curved(3);
        let f = latest_fold(&d).unwrap();
        let last = *d.day.iter().max().unwrap();
        assert!(f.test.iter().all(|&i| d.day[i] == last) && f.test.len() == 12);
        assert_eq!(f.n_line, (last - PURGE) as usize * 12, "截止：最新一天往前 25 天以前");
        let g = Genome::new(FEATURES.len(), 4, Act::Relu, 0.02, 30, 0.0, 1.0, 9);
        let (a, b) = (Ensemble::fit(&f.x, &f.y, &g), Ensemble::fit_parallel(&f.x, &f.y, &g));
        assert_eq!(a.nets, b.nets);
    }

    #[test]
    fn live_recipe_is_the_tested_winner() {
        let g = Genome::from_text(LIVE_RECIPE, FEATURES.len()).expect("上線的配方要讀得懂");
        assert_eq!(g.to_text(), LIVE_RECIPE);
        assert_eq!((g.hidden.as_slice(), g.act, g.epochs, g.n_used()), (&[12usize][..], Act::Relu, 1000, 14));
        assert!(LIVE_METRIC != "pred_vol_20", "不能和風險模型的名稱一樣，讀風險模型的地方才不受影響");
    }

    #[test]
    fn coverage_spearman_and_groups() {
        // 波動 0.3 → 第 20 天 75% 那條線 ≈ 0.6745 × 0.3 × √(20/252) ≈ 0.0570
        let p = vec![0.3f64.ln(); 4];
        assert_eq!(coverage(&p, &[0.0, 0.05, -0.056, 0.06]), 0.75);
        assert!((spearman(&[1.0, 2.0, 3.0], &[10.0, 20.0, 30.0]) - 1.0).abs() < 1e-12);
        assert!((spearman(&[1.0, 2.0, 3.0], &[3.0, 2.0, 1.0]) + 1.0).abs() < 1e-12);
        // 同分取平均排名：pandas 的 [1, 1, 2] 對 [1, 2, 3] 是 0.866…
        assert!((spearman(&[1.0, 1.0, 2.0], &[1.0, 2.0, 3.0]) - 0.8660254037844387).abs() < 1e-12);
        let g = quintile_groups(&(0..10).map(f64::from).collect::<Vec<_>>());
        assert_eq!(g, vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4]);
    }
}

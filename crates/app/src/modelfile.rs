//! 股市預測模型檔（使用者 2026-12-24「核心AI可以產生像llama.cpp這樣的模型檔嗎?我想要有一個股市預測模型」）：
//! 把每晚用的兩個模型包成一個檔，搬到別台電腦，有當天的資料就能預測，不用再訓練。內容和用法見 docs/MODEL_FILE.md。
//!
//! - 格式是 GGUF（llama.cpp、Ollama 用的，[`fincial_nn::gguf`]），看模型檔的工具打得開。llama.cpp、Ollama 只會跑語言模型，
//!   這個模型讀的是數字，所以要用這個系統的程式跑（`fincial model run`）。
//! - 裡面有：個股排名（[`crate::stockrank`]：小神經網路、樹林、過去的例子、名次換成機會的表）、
//!   大盤之後 5～30 個交易日的機會（[`fincial_features::ahead::models`]：每一天一組係數）。
//! - 每晚更新時重做一次（[`make`]）：寫好以後重新讀進來、真的用它預測一次，和網站上的名次、機會全部一樣，才換掉舊的。

use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Write};
use std::path::Path;

use anyhow::{bail, ensure, Context, Result};
use chrono::NaiveDate;
use fincial_features::ahead::{self, AheadDay};
use fincial_features::next5::{self, DayModel, Fit, Next5, FEATURES};
use fincial_nn::batch::Net;
use fincial_nn::gguf::{self, Data, Tensor, Value};
use fincial_nn::trees::Forest;
use fincial_nn::Act;
use fincial_storage::SqliteStorage;
use serde::Serialize;
use serde_json::json;

use crate::stockrank::data::{columns, H, WIDTH};
use crate::stockrank::knn::DIM;
use crate::stockrank::lists::N;
use crate::stockrank::live::{self, Head, Model, Places, Ranked, Ranking, GROUPS_OF_DAY};

/// 寫在資料庫旁的模型檔
pub const FILE: &str = "fincial-stock.gguf";
/// 這種模型叫什麼（格式規定只能用小寫英文和數字）
const ARCH: &str = "fincialstock";
const CHECK: &str = "fincialstock.check";
/// 檔案內容的排法；以後改了排法就加 1，舊的程式才不會讀錯
const FORMAT: u32 = 1;
/// 名次換成的機會是幾個交易日後的
const CHANCE_DAYS: [usize; 2] = [H, 30];

/// 模型檔的全部內容
pub struct ModelFile {
    /// 大盤的係數學到哪一天的資料、什麼時候做的
    pub as_of: NaiveDate,
    pub made: String,
    pub stock: Model,
    /// 第 5 天、第 6–30 天
    pub market: Vec<DayModel>,
}

/// 只用模型檔和資料庫裡最新一天的資料算出來的預測
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Forecast {
    pub as_of: NaiveDate,
    /// 第 5 天是「那天收盤漲、跌超過門檻」，第 6–30 天是「到那天為止曾經漲、跌超過門檻」
    pub market: Vec<AheadDay>,
    /// 由最看好到最不看好
    pub stocks: Vec<Ranked>,
}

/// 讀進來的表，用名字拿；大小要和說的一樣
struct Tables(HashMap<String, Tensor<'static>>);

impl Tables {
    fn take(&mut self, name: &str, dims: &[usize]) -> Result<Data<'static>> {
        let t = self.0.remove(name).with_context(|| format!("模型檔少了 {name}"))?;
        ensure!(t.dims.iter().map(|d| *d as usize).eq(dims.iter().copied()), "模型檔的 {name} 大小不對");
        Ok(t.data)
    }

    fn f32s(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f32>> {
        let Data::F32(v) = self.take(name, dims)? else { bail!("模型檔的 {name} 種類不對") };
        Ok(v.into_owned())
    }

    fn f64s(&mut self, name: &str, dims: &[usize]) -> Result<Vec<f64>> {
        let Data::F64(v) = self.take(name, dims)? else { bail!("模型檔的 {name} 種類不對") };
        Ok(v.into_owned())
    }

    fn i16s(&mut self, name: &str, dims: &[usize]) -> Result<Vec<i16>> {
        let Data::I16(v) = self.take(name, dims)? else { bail!("模型檔的 {name} 種類不對") };
        Ok(v.into_owned())
    }
}

fn tensor<'a>(name: String, dims: &[usize], data: Data<'a>) -> Tensor<'a> {
    Tensor { name, dims: dims.iter().map(|d| *d as u64).collect(), data }
}

/// 說明裡的一欄（名稱前面加上 [`ARCH`]）
fn own(name: &str) -> String {
    format!("{ARCH}.{name}")
}

fn texts<S: Into<String>>(v: impl IntoIterator<Item = S>) -> Value {
    Value::List(v.into_iter().map(|s| Value::Text(s.into())).collect())
}

/// 「18M」：全部有幾個數字
fn size_label(n: u64) -> String {
    match n {
        0..1_000 => n.to_string(),
        1_000..1_000_000 => format!("{:.0}K", n as f64 / 1e3),
        _ => format!("{:.0}M", n as f64 / 1e6),
    }
}

impl ModelFile {
    /// 從每晚用的模型拿：個股的在 `dir`，大盤的用資料庫裡的資料照每晚的算法訓練
    pub fn gather(db: &Path, dir: &Path, made: String) -> Result<Self> {
        let stock = Model::load(&dir.join(live::MODEL_FILE))?;
        let inp = crate::next5::inputs(&SqliteStorage::open(db)?)?;
        let market = ahead::models(&inp).map_err(anyhow::Error::msg)?;
        Ok(Self { as_of: *inp.dates.last().context("沒有加權指數的資料")?, made, stock, market })
    }

    fn tensors(&self) -> Vec<Tensor<'_>> {
        let (clues, days) = (FEATURES.len(), self.market.len());
        let table = |f: &dyn Fn(&DayModel) -> &Vec<f64>| Data::F64(self.market.iter().flat_map(|m| f(m).clone()).collect::<Vec<_>>().into());
        let line = |f: &dyn Fn(&DayModel) -> f64| Data::F64(self.market.iter().map(f).collect::<Vec<_>>().into());
        // 漲、跌兩個模型用同樣的日子訓練，平均和標準差相同，只放一份
        let mut out = vec![
            tensor("market.mean".into(), &[clues, days], table(&|m| &m.up.mean)),
            tensor("market.sd".into(), &[clues, days], table(&|m| &m.up.sd)),
        ];
        for (side, fit) in [("up", (|m| &m.up) as fn(&DayModel) -> &Fit), ("down", |m| &m.down)] {
            out.push(tensor(format!("market.{side}.weight"), &[clues, days], table(&|m| &fit(m).coef)));
            out.push(tensor(format!("market.{side}.bias"), &[days], line(&|m| fit(m).intercept)));
            out.push(tensor(format!("market.{side}.usual"), &[days], line(&|m| fit(m).base)));
        }
        let (m, head) = (&self.stock, &self.stock.head);
        for (i, net) in m.nets.iter().enumerate() {
            let cols: Vec<i16> = head.recipes[i / head.seeds as usize].cols().into_iter().map(|c| c as i16).collect();
            out.push(tensor(format!("stock.net.{i}.input"), &[cols.len()], Data::I16(cols.into())));
            for (l, s) in net.sizes.windows(2).enumerate() {
                out.push(tensor(format!("stock.net.{i}.{l}.weight"), &[s[1], s[0]], Data::F32((&net.w[l]).into())));
                out.push(tensor(format!("stock.net.{i}.{l}.bias"), &[s[1]], Data::F32((&net.b[l]).into())));
            }
        }
        for (i, f) in m.forests.iter().enumerate() {
            let (col, cut, leaf) = f.tables();
            let leaves = 1 << f.depth;
            out.push(tensor(format!("stock.forest.{i}.column"), &[leaves - 1, f.len()], Data::I16(col.into())));
            out.push(tensor(format!("stock.forest.{i}.cut"), &[leaves - 1, f.len()], Data::F32(cut.into())));
            out.push(tensor(format!("stock.forest.{i}.leaf"), &[leaves, f.len()], Data::F32(leaf.into())));
        }
        for (days, p) in CHANCE_DAYS.iter().zip(&m.chances) {
            out.push(tensor(format!("stock.chance.{days}"), &[GROUPS_OF_DAY], Data::F64(p.diff.to_vec().into())));
        }
        out.push(tensor("stock.library.point".into(), &[DIM, m.points.len()], Data::F32(m.points.as_flattened().into())));
        out.push(tensor("stock.library.answer".into(), &[m.z.len()], Data::F32((&m.z).into())));
        out
    }

    fn meta(&self, numbers: u64) -> Result<Vec<(String, Value)>> {
        let text = |s: &str| Value::Text(s.into());
        let head = &self.stock.head;
        let mut out = vec![
            ("general.architecture".to_string(), text(ARCH)),
            ("general.type".into(), text("model")),
            ("general.name".into(), text("Fincial 台股預測模型")),
            ("general.basename".into(), text("fincial-stock")),
            ("general.version".into(), Value::Text(head.from.format("v%Y.%-m").to_string())),
            ("general.size_label".into(), Value::Text(size_label(numbers))),
            (
                "general.description".into(),
                text("台股約 270 檔由最看好排到最不看好、每檔一個月後上漲、下跌的機會，和大盤之後 5～30 個交易日大漲、大跌的機會。是機會，不是買賣建議。"),
            ),
            ("general.languages".into(), texts(["zh"])),
            ("general.tags".into(), texts(["taiwan", "stock", "tabular", "ranking"])),
            ("general.alignment".into(), Value::U32(32)),
            (own("format"), Value::U32(FORMAT)),
            (own("data_through"), Value::Text(self.as_of.to_string())),
            (own("made"), Value::Text(self.made.clone())),
            (own("market.clues"), texts(FEATURES)),
            (own("market.days"), Value::List(self.market.iter().map(|m| Value::U32(m.day as u32)).collect())),
            (own("market.moves"), Value::List(self.market.iter().map(|m| Value::F64(m.threshold)).collect())),
            (own("market.examples"), Value::List(self.market.iter().map(|m| Value::U64(m.rows as u64)).collect())),
            (own("market.learned_from"), texts(self.market.iter().map(|m| m.from.to_string()))),
            (own("market.learned_to"), texts(self.market.iter().map(|m| m.to.to_string()))),
            (own("stock.clues"), texts(columns())),
            (own("stock.used_from"), Value::Text(head.from.to_string())),
            (own("stock.examples"), Value::U64(head.examples as u64)),
            (own("stock.learned_to"), Value::Text(head.through.to_string())),
            (own("stock.activation"), text(self.stock.nets.first().context("沒有網路")?.act.name())),
            (own("stock.forest_weight"), Value::F64(head.weight)),
            (own("stock.swing_out"), Value::F64(head.lambda)),
            (own("stock.chance_days"), Value::List(CHANCE_DAYS.map(|d| Value::U32(d as u32)).to_vec())),
            (own("stock.usual"), Value::List(self.stock.chances.iter().map(|p| Value::F64(p.usual)).collect())),
            // 訓練的設定：這個系統讀回來用的（配方、亂數、線索的欄）
            (own("stock.training"), Value::Text(serde_json::to_string(head)?)),
        ];
        let t = live::TESTED;
        out.push((own("tested.years"), Value::List(vec![Value::U32(t.from as u32), Value::U32(t.to as u32)])));
        out.extend([("all_up", t.all_up), ("top_up", t.top_up), ("bottom_up", t.bottom_up)].map(|(k, v)| (own(&format!("tested.{k}")), Value::F64(v))));
        out.push((own("tested.list"), Value::U32(N as u32)));
        Ok(out)
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let tensors = self.tensors();
        let numbers = tensors.iter().map(|t| t.dims.iter().product::<u64>()).sum();
        let mut f = BufWriter::new(std::fs::File::create(path).with_context(|| format!("寫不進 {}", path.display()))?);
        gguf::write(&mut f, &self.meta(numbers)?, &tensors, CHECK)?;
        f.flush()?;
        f.get_ref().sync_all()?;
        Ok(())
    }

    pub fn load(path: &Path) -> Result<Self> {
        let head = opened(path)?;
        let get = |k: &str| head.get(&own(k)).with_context(|| format!("模型檔少了 {k}"));
        let day = |v: &Value| -> Result<NaiveDate> { Ok(v.text().context("不是文字")?.parse()?) };
        let list = |k: &str| get(k)?.list().with_context(|| format!("{k} 不是一串"));
        let format = get("format")?.whole();
        ensure!(format == Some(u64::from(FORMAT)), "這個模型檔的排法是第 {} 版，這個程式只讀得懂第 {FORMAT} 版", format.unwrap_or(0));
        let same = |k: &str, want: &[String]| -> Result<()> {
            ensure!(list(k)?.iter().map(Value::text).eq(want.iter().map(|w| Some(w.as_str()))), "模型檔的線索（{k}）和這個程式算的不一樣，請用同一版的程式");
            Ok(())
        };
        same("market.clues", &FEATURES.map(String::from))?;
        same("stock.clues", &columns())?;

        let file = std::fs::File::open(path)?;
        let (_, tensors) = gguf::read(&mut BufReader::with_capacity(1 << 20, file), CHECK)?;
        let mut t = Tables(tensors.into_iter().map(|t| (t.name.clone(), t)).collect());
        Ok(Self {
            as_of: day(get("data_through")?)?,
            made: get("made")?.text().unwrap_or_default().to_string(),
            market: {
                let days: Vec<usize> = list("market.days")?.iter().filter_map(|v| Some(v.whole()? as usize)).collect();
                let moves: Vec<f64> = list("market.moves")?.iter().filter_map(Value::number).collect();
                let rows: Vec<usize> = list("market.examples")?.iter().filter_map(|v| Some(v.whole()? as usize)).collect();
                let from = list("market.learned_from")?.iter().map(day).collect::<Result<Vec<_>>>()?;
                let to = list("market.learned_to")?.iter().map(day).collect::<Result<Vec<_>>>()?;
                let (c, n) = (FEATURES.len(), days.len());
                ensure!([moves.len(), rows.len(), from.len(), to.len()] == [n; 4], "模型檔的大盤天數對不上");
                let (mean, sd) = (t.f64s("market.mean", &[c, n])?, t.f64s("market.sd", &[c, n])?);
                let mut side = |s: &str| -> Result<Vec<Fit>> {
                    let coef = t.f64s(&format!("market.{s}.weight"), &[c, n])?;
                    let (bias, base) = (t.f64s(&format!("market.{s}.bias"), &[n])?, t.f64s(&format!("market.{s}.usual"), &[n])?);
                    let row = |v: &[f64], i: usize| v[i * c..][..c].to_vec();
                    Ok((0..n).map(|i| Fit { mean: row(&mean, i), sd: row(&sd, i), intercept: bias[i], coef: row(&coef, i), base: base[i] }).collect())
                };
                let (up, down) = (side("up")?, side("down")?);
                up.into_iter()
                    .zip(down)
                    .enumerate()
                    .map(|(i, (up, down))| DayModel { day: days[i], threshold: moves[i], up, down, rows: rows[i], from: from[i], to: to[i] })
                    .collect()
            },
            stock: {
                let h: Head = serde_json::from_str(get("stock.training")?.text().unwrap_or_default()).context("模型檔的訓練設定讀不懂")?;
                ensure!(h.width == WIDTH, "模型檔的線索欄數不對");
                let usual: Vec<f64> = list("stock.usual")?.iter().filter_map(Value::number).collect();
                ensure!(usual.len() == CHANCE_DAYS.len(), "模型檔的平常比例不對");
                stock_from(h, &mut t, &usual)?
            },
        })
    }

    /// 只用這個檔和資料庫裡最新一天的資料預測
    pub fn predict(&self, db: &Path, now: &str, threads: usize) -> Result<Forecast> {
        let inp = crate::next5::inputs(&SqliteStorage::open(db)?)?;
        let day = *inp.dates.last().context("沒有加權指數的資料")?;
        let (row, _) = next5::latest(&inp).map_err(anyhow::Error::msg)?;
        let market = self.market.iter().map(|m| ahead::cell_of(m, &row)).collect();
        let stocks = live::rank(db, &self.stock, day, now, threads)?.list.stocks;
        Ok(Forecast { as_of: day, market, stocks })
    }
}

fn stock_from(head: Head, t: &mut Tables, usual: &[f64]) -> Result<Model> {
    let mut nets = Vec::new();
    for r in &head.recipes {
        for _ in 0..head.seeds {
            let i = nets.len();
            let cols = r.cols();
            let input = t.i16s(&format!("stock.net.{i}.input"), &[cols.len()])?;
            ensure!(input.iter().map(|c| *c as usize).eq(cols.iter().copied()), "第 {i} 個網路看的線索不對");
            let sizes: Vec<usize> = std::iter::once(cols.len()).chain(r.layers()?.iter().copied()).chain([1]).collect();
            let (mut w, mut b) = (Vec::new(), Vec::new());
            for (l, s) in sizes.windows(2).enumerate() {
                w.push(t.f32s(&format!("stock.net.{i}.{l}.weight"), &[s[1], s[0]])?);
                b.push(t.f32s(&format!("stock.net.{i}.{l}.bias"), &[s[1]])?);
            }
            nets.push(Net { sizes, act: if r.tanh { Act::Tanh } else { Act::Relu }, w, b });
        }
    }
    let mut forests = Vec::new();
    for g in &head.forests {
        ensure!((1..=8).contains(&g.depth), "樹的層數不對");
        for _ in 0..head.tree_seeds {
            let (i, leaves) = (forests.len(), 1 << g.depth);
            let col = t.i16s(&format!("stock.forest.{i}.column"), &[leaves - 1, g.trees])?;
            let cut = t.f32s(&format!("stock.forest.{i}.cut"), &[leaves - 1, g.trees])?;
            let leaf = t.f32s(&format!("stock.forest.{i}.leaf"), &[leaves, g.trees])?;
            forests.push(Forest::from_tables(g.depth, head.width, &col, &cut, &leaf).with_context(|| format!("第 {i} 片樹林不對"))?);
        }
    }
    let mut chances = Vec::new();
    for (days, usual) in CHANCE_DAYS.iter().zip(usual) {
        let diff = t.f64s(&format!("stock.chance.{days}"), &[GROUPS_OF_DAY])?;
        chances.push(Places { usual: *usual, diff: diff.try_into().expect("上面檢查過大小") });
    }
    let points = t.f32s("stock.library.point", &[DIM, head.library])?;
    Ok(Model {
        nets,
        forests,
        points: points.chunks_exact(DIM).map(|c| c.try_into().expect("DIM 個")).collect(),
        z: t.f32s("stock.library.answer", &[head.library])?,
        chances: chances.try_into().ok().context("名次換機會的表不對")?,
        head,
    })
}

/// 讀檔案的開頭；不是股市預測模型的（例如語言模型）說出來是什麼
fn opened(path: &Path) -> Result<gguf::Head> {
    let file = std::fs::File::open(path).with_context(|| format!("讀不到 {}", path.display()))?;
    let head = gguf::Head::read(&mut BufReader::new(file)).with_context(|| format!("{} 不是模型檔", path.display()))?;
    match head.get("general.architecture").and_then(Value::text) {
        Some(ARCH) => Ok(head),
        a => bail!("{} 是 {} 的模型，不是這個系統的股市預測模型", path.display(), a.unwrap_or("不知道什麼")),
    }
}

/// 模型檔的預測和網站上的（stock_rank.json、market_next5.json）是不是全部一樣；不一樣就說是哪裡
fn same_as_site(dir: &Path, f: &Forecast) -> Result<()> {
    let site = Ranking::read(dir)?.context("還沒有今天的名單")?;
    ensure!(site.as_of == f.as_of, "名單是 {} 的，資料到 {}", site.as_of, f.as_of);
    ensure!(site.stocks.len() == f.stocks.len(), "名單有 {} 檔，模型檔排出 {} 檔", site.stocks.len(), f.stocks.len());
    // 名單加上了自己寫的公式那一層時，模型檔裡是下面那一層（原本的核心 AI）：和它比
    let core: Vec<(&str, f64)> = match &site.layer {
        Some(l) => l.core.iter().map(|c| (c.stock_id.as_str(), c.score)).collect(),
        None => site.stocks.iter().map(|s| (s.stock_id.as_str(), s.score)).collect(),
    };
    for (((id, score), b), a) in core.into_iter().zip(&f.stocks).zip(&site.stocks) {
        // 檔案裡的小數讀回來可能差最後一位；機會只看名次，兩種排法一樣
        let same = id == b.stock_id && (score - b.score).abs() < 1e-9 && (a.up, a.up30) == (b.up, b.up30);
        ensure!(same, "第 {} 名不一樣：網站 {id}（{score}）、模型檔 {}（{}）", a.rank, b.stock_id, b.score);
    }
    let text = std::fs::read_to_string(dir.join(crate::next5::NEXT5_FILE)).context("還沒有今天的大盤燈號")?;
    let site: Next5 = serde_json::from_str(&text)?;
    ensure!(site.as_of == f.as_of, "大盤燈號是 {} 的，資料到 {}", site.as_of, f.as_of);
    let five = AheadDay {
        day: site.horizon,
        threshold: site.threshold,
        up: site.up,
        down: site.down,
        base_up: site.base_up,
        base_down: site.base_down,
        light: site.light.clone(),
    };
    ensure!(site.ahead.len() + 1 == f.market.len(), "大盤的天數不一樣");
    for (a, b) in std::iter::once(&five).chain(&site.ahead).zip(&f.market) {
        let near = |x: f64, y: f64| (x - y).abs() < 1e-9;
        // 第 20 天在頁面上可能照上線結果校正過（crate::next5::finish），只比燈號和平常的比例
        let chance = a.day == 20 || (near(a.up, b.up) && near(a.down, b.down));
        ensure!(a.day == b.day && a.light == b.light && near(a.base_up, b.base_up) && near(a.base_down, b.base_down) && chance, "大盤第 {} 天不一樣", a.day);
    }
    Ok(())
}

/// 做今天的模型檔：寫好、讀回來、用它預測，和網站上的全部一樣才換掉舊的
pub fn make(db: &Path, dir: &Path, now: &str, threads: usize) -> Result<Forecast> {
    let part = dir.join(format!("{FILE}.part"));
    let made = (|| {
        ModelFile::gather(db, dir, now.to_string())?.save(&part)?;
        let f = ModelFile::load(&part)?.predict(db, now, threads)?;
        same_as_site(dir, &f).context("模型檔算出來的和網站上的不一樣，先留著舊的")?;
        std::fs::rename(&part, dir.join(FILE)).context("換不了模型檔")?;
        Ok(f)
    })();
    if made.is_err() {
        let _ = std::fs::remove_file(&part);
    }
    made
}

/// 模型的名片（頁面、`fincial model show`）：只讀檔案的開頭。還沒有模型檔是 None
pub fn card(path: &Path) -> Result<Option<serde_json::Value>> {
    if !path.exists() {
        return Ok(None);
    }
    let head = opened(path)?;
    let text = |k: &str| head.get(k).and_then(Value::text).unwrap_or_default().to_string();
    let whole = |k: &str| head.get(&own(k)).and_then(Value::whole);
    let number = |k: &str| head.get(&own(k)).and_then(Value::number);
    let count = |want: &dyn Fn(&str) -> bool| head.tensors.iter().filter(|t| want(&t.name)).filter_map(gguf::Info::count).sum::<u64>();
    let parts = |start: &str, end: &str| head.tensors.iter().filter(|t| t.name.starts_with(start) && t.name.ends_with(end)).count();
    let years = head.get(&own("tested.years")).and_then(Value::list).map(|v| v.iter().filter_map(Value::whole).collect::<Vec<_>>());
    let trees: u64 = head.tensors.iter().filter(|t| t.name.ends_with(".leaf")).filter_map(|t| t.dims.get(1)).sum();
    Ok(Some(json!({
        "file": path.file_name().map(|n| n.to_string_lossy()),
        "bytes": std::fs::metadata(path)?.len(),
        "name": text("general.name"),
        "version": text("general.version"),
        "description": text("general.description"),
        "as_of": text(&own("data_through")),
        "made": text(&own("made")),
        "numbers": count(&|_| true),
        "learned": count(&|n| !n.starts_with("stock.library.")),
        "nets": parts("stock.net.", ".input"),
        "forests": parts("stock.forest.", ".leaf"),
        "trees": trees,
        "clues": head.get(&own("stock.clues")).and_then(Value::list).map(<[Value]>::len),
        "library": head.tensors.iter().find(|t| t.name == "stock.library.answer").and_then(gguf::Info::count),
        "examples": whole("stock.examples"),
        "used_from": text(&own("stock.used_from")),
        "learned_to": text(&own("stock.learned_to")),
        "market_days": head.get(&own("market.days")).and_then(Value::list).map(|v| v.iter().filter_map(Value::whole).collect::<Vec<_>>()),
        "market_clues": head.get(&own("market.clues")).and_then(Value::list).map(<[Value]>::len),
        "tested": { "years": years, "list": whole("tested.list"), "all_up": number("tested.all_up"), "top_up": number("tested.top_up"), "bottom_up": number("tested.bottom_up") },
    })))
}

/// 下載時的檔名：fincial-stock-2026-12-23.gguf
pub fn download_name(card: &serde_json::Value) -> String {
    FILE.replace(".gguf", &format!("-{}.gguf", card["as_of"].as_str().unwrap_or_default()))
}

/// `fincial model run` 印的
pub fn report(f: &Forecast) -> Vec<String> {
    let pct = |v: f64| format!("{:.0}%", v * 100.0);
    let chance = |v: Option<f64>| v.map_or("—".into(), pct);
    let mut out = vec![format!("大盤（{} 收盤以後）", f.as_of)];
    for m in f.market.iter().filter(|m| [5, 10, 20, 30].contains(&m.day)) {
        let how = if m.day == next5::HORIZON { "天後" } else { "天內曾經" };
        out.push(format!(
            "  {:>2} {how}漲超過 {:.1}%：{}（平常 {}）；跌超過 {:.1}%：{}（平常 {}）→ {}",
            m.day,
            m.threshold * 100.0,
            pct(m.up),
            pct(m.base_up),
            m.threshold * 100.0,
            pct(m.down),
            pct(m.base_down),
            m.light
        ));
    }
    let n = N.min(f.stocks.len() / 2);
    let line = |s: &Ranked| format!("  {:>3}　{} {}　一個月後上漲／下跌的機會 {}", s.rank, s.stock_id, s.stock_name, chance(s.up));
    out.push(format!("最看好的 {n} 檔（共排 {} 檔）", f.stocks.len()));
    out.extend(f.stocks.iter().take(n).map(line));
    out.push(format!("最不看好的 {n} 檔"));
    out.extend(f.stocks.iter().rev().take(n).map(line));
    out.push("這是機會，不是買賣建議。".into());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stockrank::forest::{Grown, FORESTS, TREE_SEEDS, WEIGHT};
    use crate::stockrank::live::{LAMBDA, RECIPES, UP20, UP30};
    use crate::stockrank::model::FINAL_SEEDS;
    use fincial_features::next5::Inputs;
    use fincial_nn::batch::Table;
    use fincial_nn::trees::{Bins, Config};
    use fincial_nn::Rng;

    fn d(s: &str) -> NaiveDate {
        s.parse().unwrap()
    }

    /// 亂數做的小模型：形狀和真的一樣
    fn toy() -> ModelFile {
        let mut rng = Rng::new(9);
        let n = 600;
        let x: Vec<f32> = (0..n * WIDTH).map(|_| rng.normal() as f32).collect();
        let y: Vec<f32> = (0..n).map(|i| x[i * WIDTH] - x[i * WIDTH + 3]).collect();
        let small = [Grown { depth: 2, trees: 5, min_leaf: 20.0, ..FORESTS[0] }, Grown { depth: 3, trees: 4, min_leaf: 20.0, ..FORESTS[1] }];
        let bins = Bins::new(&x, vec![vec![-1.0, 0.0, 1.0]; WIDTH], 1);
        let rows: Vec<u32> = (0..n as u32).collect();
        let grow = |g: &Grown, seed: u64| {
            let cfg = Config { trees: g.trees, depth: g.depth, lr: g.lr, min_leaf: g.min_leaf, cols: g.cols, rows: 1.0, l2: 1.0, seed };
            Forest::train(&bins, &(0..WIDTH).collect::<Vec<_>>(), &rows, &y, &vec![1.0; n], cfg)
        };
        let net = |i: usize| {
            let r = &RECIPES[i / FINAL_SEEDS as usize];
            Net::new(r.cols().len(), r.layers().unwrap(), Act::Relu, i as u64)
        };
        let stock = Model {
            head: Head {
                from: d("2026-07-01"),
                made: "2026-07-01 23:00".into(),
                examples: 1234,
                through: d("2026-06-01"),
                library: 40,
                recipes: RECIPES.to_vec(),
                seeds: FINAL_SEEDS,
                forests: small.to_vec(),
                tree_seeds: TREE_SEEDS,
                weight: WEIGHT,
                lambda: LAMBDA,
                features: vec!["ret_5".into()],
                width: WIDTH,
            },
            nets: (0..RECIPES.len() * FINAL_SEEDS as usize).map(net).collect(),
            forests: small.iter().flat_map(|g| (0..TREE_SEEDS).map(move |k| (g, k))).map(|(g, k)| grow(g, k)).collect(),
            points: (0..40).map(|_| std::array::from_fn(|_| rng.normal() as f32)).collect(),
            z: (0..40).map(|_| rng.normal() as f32).collect(),
            chances: [UP20, UP30],
        };
        ModelFile { as_of: d("2026-12-23"), made: "2026-12-24 11:00".into(), stock, market: ahead::models(&waves(700)).unwrap() }
    }

    /// 人造的大盤：一段漲、一段跌
    fn waves(n: usize) -> Inputs {
        let mut close = vec![100.0f64];
        let high = |i: usize| (i / 40).is_multiple_of(2);
        for i in 1..n {
            close.push(close[i - 1] * (1.0 + if i % 2 == 0 { 0.004 } else { -0.004 } + if high(i - 1) { 0.012 } else { -0.012 }));
        }
        let noise = |i: usize, j: usize| ((i * 31 + j * 17) % 13) as f64;
        let features = (0..FEATURES.len()).map(|j| (0..n).map(|i| Some(if j == 0 { f64::from(u8::from(high(i))) } else { noise(i, j) })).collect()).collect();
        Inputs { dates: (0..n).map(|i| d("2024-01-01") + chrono::Days::new(i as u64)).collect(), close, features }
    }

    fn folder(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("fincial-modelfile-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn the_file_gives_every_number_back() {
        let dir = folder("same");
        let (m, p) = (toy(), dir.join(FILE));
        m.save(&p).unwrap();
        let back = ModelFile::load(&p).unwrap();
        assert_eq!((back.as_of, &back.made, &back.market), (m.as_of, &m.made, &m.market));
        let (a, b) = (&m.stock, &back.stock);
        assert!(a.head == b.head && a.nets == b.nets && a.points == b.points && a.z == b.z && a.chances == b.chances);
        // 樹沒有留訓練用的格號，所以比分數
        let mut rng = Rng::new(3);
        let x: Vec<f32> = (0..50 * WIDTH).map(|_| rng.normal() as f32).collect();
        let rows: Vec<u32> = (0..50).collect();
        assert!(a.forests.len() == 6 && a.forests.iter().zip(&b.forests).all(|(f, g)| f.predict(&x, WIDTH, &rows) == g.predict(&x, WIDTH, &rows)));
        let cols = RECIPES[0].cols();
        let t = Table { x: &x, width: WIDTH, cols: &cols };
        assert_eq!(a.nets[0].predict(t, &rows), b.nets[0].predict(t, &rows));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn the_card_reads_only_the_start_of_the_file() {
        let dir = folder("card");
        let p = dir.join(FILE);
        assert_eq!(card(&p).unwrap(), None);
        toy().save(&p).unwrap();
        let c = card(&p).unwrap().unwrap();
        assert_eq!((c["version"].as_str(), c["as_of"].as_str(), c["nets"].as_u64(), c["forests"].as_u64()), (Some("v2026.7"), Some("2026-12-23"), Some(15), Some(6)));
        assert_eq!((c["trees"].as_u64(), c["library"].as_u64(), c["examples"].as_u64()), (Some(3 * 5 + 3 * 4), Some(40), Some(1234)));
        assert_eq!(c["market_days"].as_array().map(Vec::len), Some(26));
        assert_eq!(download_name(&c), "fincial-stock-2026-12-23.gguf");
        assert_eq!(c["numbers"].as_u64().unwrap() - c["learned"].as_u64().unwrap(), 40 * (DIM as u64 + 1));
        // 最後面斷掉：名片還看得到，載入會說壞了
        let bytes = std::fs::read(&p).unwrap();
        std::fs::write(&p, &bytes[..bytes.len() - 40]).unwrap();
        assert!(card(&p).is_ok() && ModelFile::load(&p).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn someone_elses_model_is_named_not_loaded() {
        let dir = folder("other");
        let p = dir.join("other.gguf");
        let meta = [("general.architecture".to_string(), Value::Text("qwen2".into()))];
        let t = [tensor("a".into(), &[1], Data::F32(vec![1.0].into()))];
        gguf::write(&mut std::fs::File::create(&p).unwrap(), &meta, &t, "x.check").unwrap();
        for e in [ModelFile::load(&p).err().unwrap(), card(&p).unwrap_err()] {
            assert!(e.to_string().contains("qwen2"), "{e}");
        }
        std::fs::write(&p, "這不是模型檔").unwrap();
        assert!(card(&p).unwrap_err().to_string().contains("不是模型檔"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// 第 5 天的格子和今天的燈號、第 6–30 天的格子和整排燈號，一個位元都不差
    #[test]
    fn the_market_part_says_what_the_page_says() {
        let inp = waves(700);
        let (row, carried) = next5::latest(&inp).unwrap();
        assert!(carried.is_empty());
        let cells: Vec<AheadDay> = ahead::models(&inp).unwrap().iter().map(|m| ahead::cell_of(m, &row)).collect();
        let now = next5::next5(&inp).unwrap();
        assert_eq!((cells[0].up, cells[0].down, cells[0].base_up, cells[0].base_down, &cells[0].light), (now.up, now.down, now.base_up, now.base_down, &now.light));
        assert_eq!(cells[1..], ahead::next30(&inp).unwrap());
    }

    #[test]
    fn sizes_read_like_other_model_files() {
        assert_eq!([size_label(12), size_label(258_000), size_label(18_334_000)], ["12", "258K", "18M"]);
        assert_eq!(columns().len(), WIDTH);
    }
}

//! 第二批 40 個線索（docs/preregistration/stock_range_300.md 的 B3）：買的人賺還是賠、和大盤和同伴比、走勢的樣子、股本股利、
//! 財報和營收再看細、評價和自己比、籌碼再看細、國際連動。每一格只用當天（含）以前的資料。

use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::OnceLock;

use anyhow::Result;
use chrono::{Datelike, Days, Months, NaiveDate};
use fincial_app::stockrank::data::{Dataset, by_day, calendar, par};
use fincial_features::ops::{self, Col, mean, std, sum};
use fincial_features::stock::{self, StockInputs};
use fincial_storage::{SqliteStorage, Storage};

use crate::fresh::{collect, known, over, percentiles, places, share};

pub const GROUPS: [&str; 9] = ["買的人賺還是賠", "和大盤、同伴比", "走勢的樣子", "股本、股利", "財報再看細", "評價和自己比", "營收再看細", "籌碼再看細", "國際連動"];
pub const N: usize = 40;
/// 線索、屬於哪一組
pub const CLUES: [(&str, usize); N] = [
    ("大家的平均成本離現在多遠", 0),
    ("融資的平均成本離現在多遠", 0),
    ("一年的成交有幾成買在比現在高", 0),
    ("扣掉大盤，一年的漲跌", 1),
    ("扣掉大盤，20 天的漲跌", 1),
    ("大盤跌的時候比漲的時候敏感多少", 1),
    ("和大盤同步的程度", 1),
    ("最像的 10 檔 20 天的漲跌", 1),
    ("最像的 10 檔 60 天的漲跌", 1),
    ("20 天比最像的 10 檔多漲多少", 1),
    ("離一年最高那天多久", 2),
    ("離一年最低多遠", 2),
    ("走得平不平順 60 天", 2),
    ("漲的時候量大不大 60 天", 2),
    ("漲跌的慣性 60 天", 2),
    ("波動比一年平均大還是小", 2),
    ("股價高低", 2),
    ("跌最多的一天 20 天", 2),
    ("股本一年增加多少", 3),
    ("離下一次除息幾天", 3),
    ("每股盈餘的意外", 4),
    ("一年多賺多少 ÷ 股價", 4),
    ("營業利益率比去年同季", 4),
    ("盈餘穩不穩", 4),
    ("益本比在自己三年裡的位置", 5),
    ("淨值股價比在自己三年裡的位置", 5),
    ("連續幾個月年增", 6),
    ("一年營收成長", 6),
    ("去年下個月的基期", 6),
    ("外資投信一起買 20 天", 7),
    ("投信 5 天買得比平常多", 7),
    ("外資 5 天買得比平常多", 7),
    ("借券成交占股本 20 天", 7),
    ("融資買進占成交 20 天", 7),
    ("融券幾天才補得完", 7),
    ("資券互抵占成交 20 天", 7),
    ("跟著費半走的程度", 8),
    ("費半 5 天帶動多少", 8),
    ("跟著台幣走的程度", 8),
    ("台幣 20 天帶動多少", 8),
];
/// 要和別檔一起算的三個（從這一欄開始）
const PEERS: usize = 7;
const LIKE: usize = 10;

/// 一年、三年的交易日
const YEAR: usize = 250;
const THREE: usize = 750;
const SHARES_GAP: i64 = 10;
const DAILY_GAP: i64 = 10;
const REVENUE_GAP: i64 = 75;
const QUARTER_GAP: i64 = 200;
/// 一張幾股
const LOT: f64 = 1000.0;

/// 台股以外的：費半、美元兌台幣一天和幾天的變化（對齊台股的日曆；費半只用台股那天以前收盤的）
pub struct Outside {
    sox: [Col; 2],
    usd: [Col; 2],
}

impl Outside {
    pub fn load(store: &SqliteStorage, calendar: &[NaiveDate]) -> Result<Self> {
        Ok(Self::new(calendar, &store.series("us:^SOX:Adj_Close", None, None)?, &store.series("fx:USD:spot_buy", None, None)?))
    }

    pub fn new(calendar: &[NaiveDate], sox: &ops::Points, usd: &ops::Points) -> Self {
        let (sox, usd) = (ops::align_asof(calendar, sox, true, DAILY_GAP), ops::align_asof(calendar, usd, false, DAILY_GAP));
        Self { sox: [ops::pct_change(&sox, 1), ops::pct_change(&sox, 5)], usd: [ops::pct_change(&usd, 1), ops::pct_change(&usd, 20)] }
    }

    pub fn until(&self, t: usize) -> Self {
        let cut = |c: &[Col; 2]| [known(&c[0], t), known(&c[1], t)];
        Self { sox: cut(&self.sox), usd: cut(&self.usd) }
    }
}

/// 往回 `n` 天（含第 `t` 天）兩欄都有數字的日子（第幾天, a, b）；不到 8 成是缺值
fn both(a: &[Option<f64>], b: &[Option<f64>], t: usize, n: usize) -> Option<Vec<(usize, f64, f64)>> {
    let v: Vec<(usize, f64, f64)> = ((t + 1).checked_sub(n)?..=t).filter_map(|k| Some((k, a[k]?, b[k]?))).collect();
    (v.len() * 5 >= n * 4).then_some(v)
}

/// a 對 b 的斜率：b 動 1，a 平均動多少
fn slope(v: &[(usize, f64, f64)]) -> Option<f64> {
    let (_, bb, ab) = squares(v);
    (bb > 0.0).then(|| ab / bb)
}

/// 兩個的相關
fn corr(v: &[(usize, f64, f64)]) -> Option<f64> {
    let (aa, bb, ab) = squares(v);
    (aa > 0.0 && bb > 0.0).then(|| ab / (aa * bb).sqrt())
}

/// 減掉平均以後：a 的平方和、b 的平方和、相乘的和
fn squares(v: &[(usize, f64, f64)]) -> (f64, f64, f64) {
    let n = v.len() as f64;
    let (ma, mb) = (v.iter().map(|x| x.1).sum::<f64>() / n, v.iter().map(|x| x.2).sum::<f64>() / n);
    v.iter().fold((0.0, 0.0, 0.0), |s, x| {
        let (a, b) = (x.1 - ma, x.2 - mb);
        (s.0 + a * a, s.1 + b * b, s.2 + a * b)
    })
}

/// 平均成本：每天有 `part` 的份換成當天的價錢；回傳 ln(現在 ÷ 成本)。往回一年至少 8 成的日子有數字
fn cost(price: &[Option<f64>], part: &[Option<f64>], now: &[Option<f64>]) -> Col {
    let mut have = vec![0usize; part.len() + 1];
    part.iter().enumerate().for_each(|(i, p)| have[i + 1] = have[i] + usize::from(p.is_some()));
    let mut c: Option<f64> = None;
    (0..price.len())
        .map(|t| {
            if let Some(p) = price[t] {
                let s = part[t].map_or(0.0, |s| s.clamp(0.0, 1.0));
                c = Some(c.map_or(p, |c| c + s * (p - c)));
            }
            let from = (t + 1).checked_sub(YEAR)?;
            ((have[t + 1] - have[from]) * 5 >= YEAR * 4).then_some(())?;
            Some((now[t]? / c?).ln()).filter(|x| x.is_finite())
        })
        .collect()
}

/// 今天的數字在自己過去 `n` 天裡排第幾（0～1，一樣大的算一半）；有數字的不到三分之二是缺值
fn place(v: &[Option<f64>], t: usize, n: usize) -> Option<f64> {
    let (from, now) = ((t + 1).checked_sub(n)?, v[t]?);
    let (mut low, mut all) = (0.0, 0usize);
    for x in v[from..=t].iter().flatten() {
        all += 1;
        low += if *x < now { 1.0 } else if *x == now { 0.5 } else { 0.0 };
    }
    (all * 3 >= n * 2).then(|| low / all as f64)
}

/// 一檔股票自己的線索（照 [`CLUES`] 的順序；和同伴比的三欄先空著），和找同伴用的（扣掉大盤的每日漲跌、還原後的價格）。
/// `want`：要哪些日子的（費時的只算這些天）
pub fn columns(calendar: &[NaiveDate], market: &[Option<f64>], out: &Outside, inp: &StockInputs, want: &[bool]) -> (Vec<Col>, [Col; 2]) {
    let n = calendar.len();
    let on = |f: &dyn Fn(usize) -> Option<f64>| -> Col { (0..n).map(|t| want[t].then(|| f(t)).flatten().filter(|v| v.is_finite())).collect() };
    let adj = stock::adjust(calendar, inp);
    let tr = ops::ffill(&adj.total_return);
    let (r, logret) = (&adj.daily_return, ops::log_returns(&tr));
    let volume = ops::zero_fill_after_start(&adj.volume);
    let shares = {
        let v: Vec<(NaiveDate, f64)> = inp.shareholding.iter().filter(|s| s.shares_issued > 0).map(|s| (s.date, s.shares_issued as f64)).collect();
        ops::align_asof(calendar, &v, false, SHARES_GAP)
    };
    let per_share = |c: &Col| ops::zip_with(c, &shares, |v, s| v / s);
    let typical: Col = (0..n).map(|t| Some((adj.adj_high[t]? + adj.adj_low[t]? + adj.total_return[t]?) / 3.0)).collect();
    let margin = |f: fn(&fincial_core::StockMargin) -> f64| ops::align_exact(calendar, &inp.margin.iter().map(|m| (m.date, f(m))).collect::<Vec<_>>());

    // 買的人賺還是賠
    let everyone = cost(&typical, &ops::zip_with(&adj.volume, &shares, |v, s| v / s), &tr);
    let borrowed = cost(&typical, &ops::zip_with(&margin(|m| m.margin_buy as f64), &margin(|m| m.margin_balance as f64), |b, all| b / all), &tr);
    let above = on(&|t| {
        let (now, mut high, mut all, mut days) = (tr[t]?, 0.0, 0.0, 0);
        for k in (t + 1).checked_sub(YEAR)?..=t {
            if let (Some(p), Some(v)) = (typical[k], adj.volume[k]) {
                (all, days) = (all + v, days + 1);
                high += if p > now { v } else { 0.0 };
            }
        }
        (days * 5 >= YEAR * 4 && all > 0.0).then(|| high / all)
    });

    // 扣掉大盤（用一年的敏感度，不扣常數）以後的漲跌 ÷ 自己平常的波動；大盤跌、漲的時候各自的敏感度
    let versus: Vec<[Option<f64>; 3]> = (0..n)
        .map(|t| {
            let Some((v, b)) = want[t].then(|| both(r, market, t, YEAR)).flatten().and_then(|v| slope(&v).map(|b| (v, b))) else { return [None; 3] };
            let left: Vec<(bool, f64)> = v.iter().map(|x| (x.0 + 20 > t, x.1 - b * x.2)).collect();
            let sd = std(&left.iter().map(|x| x.1).collect::<Vec<_>>());
            let of = |late: bool| {
                let e: Vec<f64> = left.iter().filter(|x| x.0 == late).map(|x| x.1).collect();
                (e.len() >= 10).then(|| sum(&e) / (sd * (e.len() as f64).sqrt())).filter(|x| x.is_finite())
            };
            let when = |down: bool| {
                let part: Vec<(usize, f64, f64)> = v.iter().filter(|x| (x.2 < 0.0) == down).copied().collect();
                (part.len() >= 30).then(|| slope(&part)).flatten()
            };
            [of(false), of(true), when(true).zip(when(false)).map(|(d, u)| d - u)]
        })
        .collect();
    let versus = |k: usize| -> Col { versus.iter().map(|v| v[k]).collect() };

    // 走勢的樣子
    let since_high = on(&|t| {
        let from = (t + 1).checked_sub(YEAR)?;
        let mut best = (from, tr[from]?);
        for k in from..=t {
            if tr[k]? >= best.1 {
                best = (k, tr[k]?);
            }
        }
        Some((t - best.0) as f64)
    });
    let from_low = on(&|t| {
        let from = (t + 1).checked_sub(YEAR)?;
        let low = tr[from..=t].iter().map(|v| v.unwrap_or(f64::NAN)).try_fold(f64::MAX, |m, v| (!v.is_nan()).then(|| m.min(v)))?;
        Some(tr[t]? / low - 1.0)
    });
    let yesterday: Col = std::iter::once(None).chain(r.iter().copied()).take(n).collect();

    // 股本、股利
    let ex_days: Vec<NaiveDate> = inp.dividends.iter().filter(|d| d.kind.as_str().contains('息')).map(|d| d.date).collect();
    let next_ex = on(&|t| {
        let day = calendar[t];
        let since = day - Days::new(365);
        ex_days.iter().filter(|d| **d > since && **d <= day).filter_map(|d| Some((d.checked_add_months(Months::new(12))? - day).num_days())).filter(|d| *d >= 0).min().map(|d| d as f64)
    });

    let [surprise, more, op_margin, steady] = quarterly(calendar, inp);
    let close = ops::ffill(&adj.close);
    let value = |f: fn(&fincial_core::StockValuation) -> Option<f64>| ops::align_asof(calendar, &inp.valuation.iter().filter_map(|v| Some((v.date, f(v)?))).collect::<Vec<_>>(), false, DAILY_GAP);
    let (ep, bp) = (value(|v| Some(if v.per > 0.0 { 1.0 / v.per } else { 0.0 })), value(|v| (v.pbr > 0.0).then(|| 1.0 / v.pbr)));
    let [in_a_row, year_growth, base] = revenue(calendar, inp);

    // 籌碼
    let mut flows: BTreeMap<NaiveDate, [f64; 2]> = BTreeMap::new();
    for i in &inp.institutional {
        let e = flows.entry(i.date).or_default();
        match i.investor.as_str() {
            "Foreign_Investor" | "Foreign_Dealer_Self" => e[0] += (i.buy - i.sell) as f64,
            "Investment_Trust" => e[1] += (i.buy - i.sell) as f64,
            _ => {}
        }
    }
    let flow = |k: usize| ops::align_exact(calendar, &flows.iter().map(|(d, v)| (*d, v[k])).collect::<Vec<_>>());
    let (foreign, trust) = (flow(0), flow(1));
    let together = ops::zip_with(&foreign, &trust, |f, t| if f > 0.0 && t > 0.0 { 1.0 } else if f < 0.0 && t < 0.0 { -1.0 } else { 0.0 });
    let speed = |c: &Col| per_share(&ops::zip_with(&over(c, 5, sum), &over(c, 60, sum), |a, b| a - b / 12.0));
    // 沒有借券成交的日子就是 0（來源每一檔都有）
    let lent: Vec<(NaiveDate, f64)> = inp.series.iter().filter(|p| p.series == "lend:volume").map(|p| (p.date, p.value * LOT)).collect();
    let lent: Col = ops::align_exact(calendar, &lent).into_iter().map(|v| Some(v.unwrap_or(0.0))).collect();

    // 國際連動：扣掉大盤以後，跟著費半（前一晚）、美元兌台幣動多少
    let extra = ops::zip_with(r, market, |r, m| r - m);
    let with = |x: &Col| on(&|t| slope(&both(&extra, x, t, YEAR)?));
    let (chips, dollar) = (with(&out.sox[0]), with(&out.usd[0]));

    let empty = || vec![None; n];
    let cols = vec![
        everyone,
        borrowed,
        above,
        versus(0),
        versus(1),
        versus(2),
        on(&|t| corr(&both(r, market, t, 120)?)),
        empty(),
        empty(),
        empty(),
        since_high,
        from_low,
        over(&logret, 60, |v| sum(v) / v.iter().map(|x| x.abs()).sum::<f64>().max(1e-9)),
        on(&|t| corr(&both(r, &adj.volume, t, 60)?)),
        on(&|t| corr(&both(r, &yesterday, t, 60)?)),
        ops::zip_with(&over(&logret, 20, std), &over(&logret, YEAR, std), |a, b| a / b),
        close.clone(),
        over(r, 20, |v| v.iter().copied().fold(f64::MAX, f64::min)),
        ops::pct_change(&shares, YEAR),
        next_ex,
        surprise,
        ops::zip_with(&more, &close, |a, b| a / b),
        op_margin,
        steady,
        on(&|t| place(&ep, t, THREE)),
        on(&|t| place(&bp, t, THREE)),
        in_a_row,
        year_growth,
        base,
        over(&together, 20, mean),
        speed(&trust),
        speed(&foreign),
        per_share(&over(&lent, 20, sum)),
        share(&margin(|m| m.margin_buy as f64 * LOT), &adj.volume, 20),
        ops::zip_with(&margin(|m| m.short_balance as f64 * LOT), &over(&volume, 20, mean), |a, b| a / b),
        share(&margin(|m| m.offset as f64 * LOT), &adj.volume, 20),
        chips.clone(),
        ops::zip_with(&chips, &out.sox[1], |a, b| a * b),
        dollar.clone(),
        ops::zip_with(&dollar, &out.usd[1], |a, b| a * b),
    ];
    (cols, [extra, tr])
}

/// 季報（公布期限過了才能用）：每股盈餘的意外、近四季比一年前多賺多少、營業利益率比去年同季、盈餘穩不穩
fn quarterly(calendar: &[NaiveDate], inp: &StockInputs) -> [Col; 4] {
    type Known = Option<(f64, NaiveDate)>;
    let of = |name: &str| -> BTreeMap<i32, (f64, NaiveDate)> {
        inp.series.iter().filter(|p| p.series == name).map(|p| (p.date.year() * 4 + p.date.month0() as i32 / 3, (p.value, p.available))).collect()
    };
    let (eps, sales, income) = (of("fs:EPS"), of("fs:Revenue"), of("fs:OperatingIncome"));
    // 幾季的數字和其中最晚公布的
    let some = |of: &BTreeMap<i32, (f64, NaiveDate)>, quarters: std::ops::RangeInclusive<i32>| -> Option<(Vec<f64>, NaiveDate)> {
        let v: Vec<(f64, NaiveDate)> = quarters.map(|q| of.get(&q).copied()).collect::<Option<_>>()?;
        let last = v.iter().map(|x| x.1).max()?;
        Some((v.into_iter().map(|x| x.0).collect(), last))
    };
    let col = |f: &dyn Fn(i32) -> Known| -> Col {
        let mut v: Vec<(NaiveDate, i32, f64)> = eps.keys().chain(sales.keys()).collect::<std::collections::BTreeSet<_>>().into_iter().filter_map(|&q| f(q).filter(|x| x.0.is_finite()).map(|(x, d)| (d, q, x))).collect();
        v.sort_by_key(|x| (x.0, x.1));
        let mut last: Vec<(NaiveDate, f64)> = Vec::new();
        for (d, _, x) in v {
            match last.last_mut() {
                Some(l) if l.0 == d => l.1 = x,
                _ => last.push((d, x)),
            }
        }
        ops::align_asof(calendar, &last, false, QUARTER_GAP)
    };
    let margin = |q: i32| -> Known {
        let ((a, da), (b, db)) = (*income.get(&q)?, *sales.get(&q)?);
        (b > 0.0).then(|| (a / b, da.max(db)))
    };
    [
        // 比去年同季多多少，減掉過去八季平均多多少，÷ 那八季的起伏
        col(&|q| {
            let (v, d) = some(&eps, q - 12..=q)?;
            let more: Vec<f64> = (4..13).map(|k| v[k] - v[k - 4]).collect();
            Some(((more[8] - mean(&more[..8])) / std(&more[..8]).max(0.05), d))
        }),
        col(&|q| {
            let (v, d) = some(&eps, q - 7..=q)?;
            Some((sum(&v[4..]) - sum(&v[..4]), d))
        }),
        col(&|q| {
            let ((a, da), (b, db)) = (margin(q)?, margin(q - 4)?);
            Some((a - b, da.max(db)))
        }),
        col(&|q| {
            let (v, d) = some(&eps, q - 7..=q)?;
            Some((mean(&v) / std(&v).max(0.05), d))
        }),
    ]
}

/// 最新一次公布的月營收：連續幾個月年增（年減是負的，最多 24）、近 12 個月比前 12 個月、去年下個月和它前三個月比（基期）
fn revenue(calendar: &[NaiveDate], inp: &StockInputs) -> [Col; 3] {
    let id = |year: i32, month: u32| year * 12 + month as i32;
    let of: HashMap<i32, f64> = inp.revenue.iter().filter(|r| r.revenue > 0).map(|r| (id(r.year, r.month), r.revenue as f64)).collect();
    let yoy = |m: i32| Some(of.get(&m)? / of.get(&(m - 12))? - 1.0);
    let mut out: BTreeMap<NaiveDate, i32> = BTreeMap::new();
    for r in &inp.revenue {
        let e = out.entry(r.published).or_insert(i32::MIN);
        *e = (*e).max(id(r.year, r.month));
    }
    let col = |f: &dyn Fn(i32) -> Option<f64>| {
        let v: Vec<(NaiveDate, f64)> = out.iter().filter_map(|(d, m)| Some((*d, f(*m).filter(|x| x.is_finite())?))).collect();
        ops::align_asof(calendar, &v, false, REVENUE_GAP)
    };
    let total = |from: i32, to: i32| (from..=to).map(|m| of.get(&m).copied()).sum::<Option<f64>>();
    [
        col(&|m| {
            let up = yoy(m)? > 0.0;
            let n = (0..24).take_while(|k| yoy(m - k).is_some_and(|y| (y > 0.0) == up)).count() as f64;
            Some(if up { n } else { -n })
        }),
        col(&|m| Some(total(m - 11, m)? / total(m - 23, m - 12)? - 1.0)),
        col(&|m| Some(of.get(&(m - 11))? / (total(m - 14, m - 12)? / 3.0))),
    ]
}

/// 走勢最像的 10 檔（扣掉大盤的每日漲跌，過去一年的相關；只從當天的候選池裡找，不算自己）：它們 20、60 天漲跌的平均、自己 20 天比它們多漲多少。
/// `daily`：每一檔（扣掉大盤的每日漲跌, 還原後的價格）；回傳每一列的三個數字
pub fn peers(data: &Dataset, at: &[usize], daily: &[[Vec<f32>; 2]], threads: usize) -> Result<Vec<[f32; 3]>> {
    let days = by_day(&data.rows);
    let got = par(threads, &days, || Ok(()), |(), d| {
        let t = at[data.rows[d.start].day as usize];
        let mut out = vec![[f32::NAN; 3]; d.len()];
        let Some(from) = (t + 1).checked_sub(YEAR) else { return Ok(out) };
        // 每一檔這一年的走勢：平均 0、長度 1，沒有的日子當 0；有數字的不到 8 成就不找
        let shape: Vec<Option<Vec<f32>>> = d
            .clone()
            .map(|i| {
                let v = &daily[data.rows[i].sid as usize][0][from..=t];
                let (n, s) = v.iter().filter(|x| !x.is_nan()).fold((0usize, 0.0f64), |a, x| (a.0 + 1, a.1 + f64::from(*x)));
                (n * 5 >= YEAR * 4).then_some(())?;
                let m = s / n as f64;
                let size = v.iter().filter(|x| !x.is_nan()).map(|x| (f64::from(*x) - m).powi(2)).sum::<f64>().sqrt();
                (size > 0.0).then(|| v.iter().map(|x| if x.is_nan() { 0.0 } else { ((f64::from(*x) - m) / size) as f32 }).collect())
            })
            .collect();
        let moved = |i: usize, n: usize| {
            let p = &daily[data.rows[i].sid as usize][1];
            p[t] / p[t - n] - 1.0
        };
        let pool: Vec<(usize, &Vec<f32>, f32, f32)> =
            d.clone().filter(|&i| data.rows[i].hot()).filter_map(|i| Some((i, shape[i - d.start].as_ref()?, moved(i, 20), moved(i, 60)))).filter(|x| x.2.is_finite() && x.3.is_finite()).collect();
        let mut like: Vec<(f32, usize)> = Vec::with_capacity(pool.len());
        for i in d.clone() {
            let Some(me) = &shape[i - d.start] else { continue };
            like.clear();
            like.extend(pool.iter().enumerate().filter(|(_, p)| p.0 != i).map(|(k, p)| (dot(me, p.1), k)));
            if like.len() < LIKE {
                continue;
            }
            like.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let of = |f: fn(&(usize, &Vec<f32>, f32, f32)) -> f32| like[..LIKE].iter().map(|x| f(&pool[x.1])).sum::<f32>() / LIKE as f32;
            let short = of(|p| p.2);
            out[i - d.start] = [short, of(|p| p.3), moved(i, 20) - short];
        }
        Ok(out)
    })?;
    Ok(got.into_iter().flatten().collect())
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut s = [0.0f32; 8];
    let (x, y) = (a.chunks_exact(8), b.chunks_exact(8));
    let rest: f32 = x.remainder().iter().zip(y.remainder()).map(|(a, b)| a * b).sum();
    for (x, y) in x.zip(y) {
        for k in 0..8 {
            s[k] += x[k] * y[k];
        }
    }
    s.iter().sum::<f32>() + rest
}

/// 每一列的 40 個線索，換成在當天候選池裡排第幾百分位（缺值是 NaN）；順便每檔挑兩天檢查有沒有用到之後的資料
pub fn build(db: &Path, data: &Dataset, threads: usize) -> Result<Vec<f32>> {
    let store = SqliteStorage::open(db)?;
    let (calendar, market) = calendar(&store)?;
    let outside = Outside::load(&store, &calendar)?;
    let at = places(data, &calendar)?;
    let mut want = vec![false; calendar.len()];
    at.iter().for_each(|&t| want[t] = true);
    let names: Vec<&str> = CLUES.iter().map(|c| c.0).collect();
    let daily: Vec<OnceLock<[Vec<f32>; 2]>> = (0..data.sids.len()).map(|_| OnceLock::new()).collect();
    let mut x = collect(db, data, threads, &calendar, &names, |s, inp, until| match until {
        None => {
            let (cols, own) = columns(&calendar, &market, &outside, inp, &want);
            let _ = daily[s].set(own.map(|c| c.into_iter().map(|v| v.map_or(f32::NAN, |v| v as f32)).collect()));
            cols
        }
        Some(t) => {
            let only: Vec<bool> = (0..calendar.len()).map(|i| i == t).collect();
            columns(&calendar, &known(&market, t), &outside.until(t), inp, &only).0
        }
    })?;
    let daily: Vec<[Vec<f32>; 2]> = daily.into_iter().map(|d| d.into_inner().expect("每一檔都算過")).collect();
    for (x, p) in x.chunks_exact_mut(N).zip(peers(data, &at, &daily, threads)?) {
        x[PEERS..PEERS + 3].copy_from_slice(&p);
    }
    percentiles(data, N, &mut x);
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fincial_app::stockrank::data::Row;
    use fincial_core::{DailyBar, MonthlyRevenue, StockInstitutional, StockMargin, StockSeriesPoint, StockShareholding, StockValuation};

    fn weekdays(from: NaiveDate, n: usize) -> Vec<NaiveDate> {
        from.iter_days().filter(|d| d.weekday().number_from_monday() <= 5).take(n).collect()
    }

    fn date(y: i32, m: u32, d: u32) -> NaiveDate {
        NaiveDate::from_ymd_opt(y, m, d).unwrap()
    }

    /// 大盤一天漲一天跌（1%、2% 輪流）；這一檔漲的時候跟一倍、跌的時候跟兩倍，再加上費半前一晚的一半，自己每天多漲 0.95%
    fn world() -> (Vec<NaiveDate>, Col, Vec<(NaiveDate, f64)>, Vec<(NaiveDate, f64)>, StockInputs) {
        let cal = weekdays(date(2010, 1, 1), 1320);
        let market: Col = (0..cal.len()).map(|i| Some([0.01, -0.01, 0.02, -0.02][i % 4])).collect();
        let shock = |i: usize| 0.01 * ((i * 7 % 11) as f64 - 5.0) / 5.0;
        let mut level = 100.0;
        let sox: Vec<(NaiveDate, f64)> = cal
            .iter()
            .enumerate()
            .map(|(i, d)| {
                level *= 1.0 + shock(i);
                (*d, level)
            })
            .collect();
        let usd = cal.iter().enumerate().map(|(i, d)| (*d, 30.0 + 0.1 * (i % 5) as f64)).collect();
        let dec = |v: f64| format!("{v:.6}").parse().unwrap();
        let mut close = 100.0f64;
        let bars = cal
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let m = market[i].unwrap();
                close *= 1.0 + m * if m > 0.0 { 1.0 } else { 2.0 } + if i > 0 { 0.5 * shock(i - 1) } else { 0.0 } + 0.0095;
                DailyBar { stock_id: "1234".into(), date: *d, open: dec(close), high: dec(close), low: dec(close), close: dec(close), volume: if m > 0.0 { 3000 } else { 1000 }, turnover: 50_000, trades: 10 }
            })
            .collect();
        let id = || "1234".to_string();
        let shareholding = cal.iter().enumerate().map(|(i, d)| StockShareholding { stock_id: id(), date: *d, foreign_shares: 0, foreign_ratio: 0.0, shares_issued: if i < 1200 { 100_000 } else { 110_000 }, foreign_limit_ratio: 0.0 }).collect();
        let institutional = cal
            .iter()
            .enumerate()
            .flat_map(|(i, d)| [("Foreign_Investor", 300), ("Investment_Trust", if i >= 1315 { 500 } else { 100 })].map(|(who, buy)| StockInstitutional { stock_id: "1234".into(), date: *d, investor: who.into(), buy, sell: 100 }))
            .collect();
        let margin = cal.iter().map(|d| StockMargin { stock_id: id(), date: *d, margin_buy: 1, margin_sell: 1, margin_cash_repay: 0, margin_balance: 100, margin_limit: 1000, short_buy: 0, short_sell: 0, short_cash_repay: 0, short_balance: 4, short_limit: 100, offset: 1 }).collect();
        let valuation = cal.iter().enumerate().map(|(i, d)| StockValuation { stock_id: id(), date: *d, per: 10.0 + (i % 100) as f64, pbr: 1.0, dividend_yield: 0.0 }).collect();
        let revenue = (0..60)
            .map(|k| {
                let (year, month) = (2010 + k / 12, k as u32 % 12 + 1);
                let published = NaiveDate::from_ymd_opt(year + i32::from(month == 12), month % 12 + 1, 10).unwrap();
                // 每年多一成；1 月是平常的一半
                MonthlyRevenue { stock_id: id(), year, month, revenue: (1000.0 * 1.1f64.powi(k / 12) * if month == 1 { 0.5 } else { 1.0 }) as i64, published }
            })
            .collect();
        let mut series: Vec<StockSeriesPoint> = Vec::new();
        for k in 0..19 {
            let (year, q) = (2010 + k / 4, k as u32 % 4);
            let end = [date(year, 3, 31), date(year, 6, 30), date(year, 9, 30), date(year, 12, 31)][q as usize];
            let open = end + Days::new(45);
            // 每年每季多賺 0.1 元，最後一季多 0.5 元；營業利益率一直是 20%，最後一季 25%
            let last = k == 18;
            for (name, v) in [("fs:EPS", 1.0 + 0.1 * f64::from(k / 4) + if last { 0.4 } else { 0.0 }), ("fs:Revenue", 100.0), ("fs:OperatingIncome", if last { 25.0 } else { 20.0 })] {
                series.push(StockSeriesPoint { stock_id: id(), series: name.into(), date: end, available: open, value: v });
            }
        }
        series.extend(cal.iter().step_by(2).map(|d| StockSeriesPoint { stock_id: "1234".into(), series: "lend:volume".into(), date: *d, available: *d, value: 2.0 }));
        let dividends = vec![fincial_core::DividendEvent { stock_id: id(), date: date(2014, 7, 15), before_price: dec(100.0), reference_price: dec(99.0), amount: dec(1.0), kind: fincial_core::DividendKind::Cash }];
        (cal, market, sox, usd, StockInputs { stock_id: id(), bars, shareholding, institutional, margin, valuation, revenue, series, dividends, ..Default::default() })
    }

    #[test]
    fn each_clue_is_what_its_name_says() {
        let (cal, market, sox, usd, inp) = world();
        let t = cal.len() - 1;
        let out = Outside::new(&cal, &sox, &usd);
        let (c, _) = columns(&cal, &market, &out, &inp, &vec![true; cal.len()]);
        assert_eq!((c.len(), CLUES[PEERS].0, CLUES[PEERS + 2].0), (N, "最像的 10 檔 20 天的漲跌", "20 天比最像的 10 檔多漲多少"));
        let v = |name: &str| c[CLUES.iter().position(|x| x.0 == name).unwrap()][t].unwrap_or_else(|| panic!("{name} 是缺值"));
        let near = |name: &str, b: f64, tol: f64| assert!((v(name) - b).abs() < tol, "{name}：{} 對 {b}", v(name));
        // 一路往上漲：成本都比現在低，沒有人套牢，最高就是最近幾天
        assert!(v("大家的平均成本離現在多遠") > 0.0 && v("融資的平均成本離現在多遠") > v("大家的平均成本離現在多遠"), "融資換手比較慢，成本比較舊、比較低");
        assert!(v("一年的成交有幾成買在比現在高") < 0.1 && v("離一年最高那天多久") <= 4.0 && v("離一年最低多遠") > 0.0);
        near("大盤跌的時候比漲的時候敏感多少", 1.0, 0.2);
        assert!(v("和大盤同步的程度") > 0.9 && v("扣掉大盤，一年的漲跌") > 0.0);
        near("漲的時候量大不大 60 天", 0.95, 0.1);
        assert!(v("漲跌的慣性 60 天") < -0.7 && v("走得平不平順 60 天") > 0.0);
        near("波動比一年平均大還是小", 1.0, 0.1);
        near("股本一年增加多少", 0.1, 1e-9);
        // 去年 7 月 15 日除息，今天是 2015-01-22 左右：下一次大約半年後
        near("離下一次除息幾天", (date(2015, 7, 15) - cal[t]).num_days() as f64, 1e-9);
        // 過去八季每季都比去年多 0.1，這一季多 0.5：意外 = 0.4 ÷ 0.05
        near("每股盈餘的意外", 8.0, 1e-6);
        let close = fincial_core::decimal::to_f64(inp.bars[t].close);
        near("一年多賺多少 ÷ 股價", 0.8 / close, 1e-9);
        near("營業利益率比去年同季", 0.05, 1e-9);
        assert!(v("盈餘穩不穩") > 5.0);
        // 本益比 100 天一輪，今天在自己的三年裡是最貴的附近
        assert!((0.0..=1.0).contains(&v("益本比在自己三年裡的位置")));
        near("淨值股價比在自己三年裡的位置", 0.5, 1e-9);
        near("連續幾個月年增", 24.0, 1e-9);
        near("一年營收成長", 0.1, 1e-3);
        // 最新是 12 月（1 月公布）：去年的下個月是 1 月，只有平常的一半（和前三個月比，去年又比前年多一成）
        near("去年下個月的基期", 0.55, 1e-2);
        near("外資投信一起買 20 天", 0.25, 1e-9);
        near("投信 5 天買得比平常多", (5.0 * 400.0 - 5.0 * 400.0 / 12.0) / 110_000.0, 1e-9);
        near("外資 5 天買得比平常多", 0.0, 1e-12);
        near("借券成交占股本 20 天", 10.0 * 2.0 * LOT / 110_000.0, 1e-9);
        near("融資買進占成交 20 天", 1000.0 / 2000.0, 1e-9);
        near("融券幾天才補得完", 4000.0 / 2000.0, 1e-9);
        near("跟著費半走的程度", 0.5, 0.15);
        near("費半 5 天帶動多少", v("跟著費半走的程度") * (sox[t - 1].1 / sox[t - 6].1 - 1.0), 1e-9);
        near("台幣 20 天帶動多少", 0.0, 1e-9);
    }

    #[test]
    fn nothing_from_later_is_used() {
        let (cal, market, sox, usd, inp) = world();
        let out = Outside::new(&cal, &sox, &usd);
        let all = columns(&cal, &market, &out, &inp, &vec![true; cal.len()]).0;
        for t in [400, 900, 1251] {
            let only: Vec<bool> = (0..cal.len()).map(|i| i == t).collect();
            let past = columns(&cal, &known(&market, t), &out.until(t), &inp.as_of(cal[t]), &only).0;
            for c in 0..N {
                assert_eq!(all[c][t], past[c][t], "{} 第 {t} 天", CLUES[c].0);
            }
        }
        // 費半只用台股那天以前收盤的
        assert_eq!(out.sox[0][10], Some(sox[9].1 / sox[8].1 - 1.0));
    }

    #[test]
    fn peers_are_the_ones_that_move_alike() {
        // 24 檔分兩群，各跟著自己的節奏；甲群 20 天漲 10%，乙群跌 10%
        let n = 260;
        let beat = |g: usize, k: usize| if (k * (3 + 2 * g)) % 7 < 3 { 0.01 } else { -0.01 };
        let daily: Vec<[Vec<f32>; 2]> = (0..24)
            .map(|s| {
                let g = s % 2;
                let moves = (0..n).map(|k| (beat(g, k) + 0.0001 * ((s * 31 + k * 17) % 13) as f64) as f32).collect();
                let price = (0..n).map(|k| if k + 20 < n { 100.0 } else if k == n - 1 { if g == 0 { 110.0 + s as f32 } else { 90.0 } } else { 100.0 }).collect();
                [moves, price]
            })
            .collect();
        let row = |s: u32| Row { day: 0, sid: s, liq: u16::from(s < 23), panel: true, known: None, m: 0.1, ret: 0.0, rel: 0.0, open: 0.0 };
        let data = Dataset { days: vec![date(2015, 1, 5)], sids: (0..24).map(|s| s.to_string()).collect(), entry: vec![date(2010, 1, 1); 24], rows: (0..24).map(row).collect(), shape: vec![], x: vec![] };
        let got = peers(&data, &[n - 1], &daily, 2).unwrap();
        // 第 0 檔：甲群其他 11 檔裡最像的 10 檔都漲一成以上；它自己漲得最少
        assert!(got[0][0] > 0.1 && (got[0][0] - got[0][1]).abs() < 1e-6 && got[0][2] < 0.0, "{:?}", got[0]);
        assert!(got[1][0] < 0.05, "乙群的同伴在跌：{:?}", got[1]);
        // 不在候選池的（第 23 檔）自己找得到同伴，但不會是別人的同伴
        assert!(got[23][0] < 0.05);
        // 改掉之後的日子不會變
        let mut later = daily.clone();
        later.iter_mut().for_each(|d| d.iter_mut().for_each(|v| v.push(9.0)));
        assert_eq!(peers(&data, &[n - 1], &later, 1).unwrap(), got);
    }
}

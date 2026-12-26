//! 每一檔為什麼排在前面、後面（使用者 2026-12-22 問「97 4979 華星光 淺紅 為什麼是不看好?」）。
//!
//! 把說同一件事的線索放成一類（[`WORDS`]），看這一類讓分數變多少，兩種算法各一半：
//! ①其他線索照舊，只把這一類換成候選池的中間；②其他線索都放中間，只有這一類照實際的。
//! 只用①的話，兩類說差不多的事時會互相遮住，兩類看起來都不重要。
//!
//! 寫給人看的是那一類裡影響最大的那個線索，和它在候選池裡的位置（「比 88% 的股票低」）。
//! 這是在說「核心 AI 看到什麼」，不是股票漲跌的原因。

use fincial_features::stock::FEATURE_NAMES;
use serde::{Deserialize, Serialize};

use super::data::{rank_labels, Dataset, IND, MARKET, NB, SHAPE, UNIT, WIDTH};
use super::live::Model;

/// 一檔最多寫幾個拉高、幾個拉低；影響比這小的不寫（分數一天的標準差是 1）
pub const MOST: usize = 3;
const LEAST: f64 = 0.03;

const SHORT: usize = 0;
const MONTH: usize = 1;
const LONG: usize = 2;
const SWING: usize = 3;
const VOLUME: usize = 4;
const FOREIGN: usize = 5;
const FUNDS: usize = 6;
const MARGIN: usize = 7;
const BORROW: usize = 8;
const DAY: usize = 9;
const SALES: usize = 10;
const PROFIT: usize = 11;
const CHEAP: usize = 12;
const PEERS: usize = 13;
const ALIKE: usize = 14;
/// 線圖的形狀（只有決策樹在看；一格一格說不出白話，整類一起說）
const LINE: usize = 15;
const THEMES: usize = 16;

/// 個股面板的線索：（名稱、哪一類、白話；後面接「比 N% 的股票高／低」）
const WORDS: [(&str, usize, &str); 68] = [
    ("ret_5", SHORT, "最近一週的漲幅"),
    ("ret_20", MONTH, "最近一個月的漲幅"),
    ("ret_60", LONG, "最近三個月的漲幅"),
    ("ret_120", LONG, "最近半年的漲幅"),
    ("mom_12_1", LONG, "過去一年的漲幅（不算最近一個月）"),
    ("gap_ma20", SHORT, "股價高出 20 日均線的幅度"),
    ("gap_ma60", MONTH, "股價高出 60 日均線的幅度"),
    ("high_250_gap", LONG, "股價接近一年高點的程度"),
    ("vol_20", SWING, "最近一個月的波動"),
    ("vol_60", SWING, "最近三個月的波動"),
    ("beta_60", SWING, "跟著大盤漲跌的幅度"),
    ("idio_vol_60", SWING, "自己的波動（不算大盤的）"),
    ("max_ret_20", SWING, "一個月裡最大的單日漲幅"),
    ("volume_ratio_5_60", VOLUME, "最近一週成交量放大的程度"),
    ("log_turnover_60", VOLUME, "平常的成交金額"),
    ("foreign_net_5", FOREIGN, "外資最近一週的買超"),
    ("foreign_net_20", FOREIGN, "外資最近一個月的買超"),
    ("trust_net_5", FUNDS, "投信最近一週的買超"),
    ("trust_net_20", FUNDS, "投信最近一個月的買超"),
    ("dealer_net_5", FUNDS, "自營商最近一週的買超"),
    ("foreign_streak", FOREIGN, "外資連續買超的天數"),
    ("trust_streak", FUNDS, "投信連續買超的天數"),
    ("margin_chg_5", MARGIN, "融資最近一週的增加"),
    ("margin_chg_20", MARGIN, "融資最近一個月的增加"),
    ("short_chg_20", MARGIN, "融券最近一個月的增加"),
    ("short_margin_ratio", MARGIN, "融券和融資的比（券資比）"),
    ("margin_util", MARGIN, "融資用掉的額度"),
    ("shortable", MARGIN, ""),
    ("ep", CHEAP, "獲利和股價的比（越高越便宜）"),
    ("is_loss", PROFIT, ""),
    ("bp", CHEAP, "淨值和股價的比（越高越便宜）"),
    ("dividend_yield", CHEAP, "殖利率"),
    ("rev_yoy", SALES, "月營收的年增率"),
    ("rev_yoy_3m", SALES, "近三個月營收的年增率"),
    ("rev_mom", SALES, "月營收的月增率"),
    ("rev_accel", SALES, "營收成長加快的程度"),
    ("rev_days_since", SALES, "離上次公布營收的天數"),
    ("foreign_ratio", FOREIGN, "外資持股的比例"),
    ("foreign_ratio_chg_5", FOREIGN, "外資持股最近一週的增加"),
    ("foreign_ratio_chg_20", FOREIGN, "外資持股最近一個月的增加"),
    ("foreign_ratio_chg_60", FOREIGN, "外資持股最近三個月的增加"),
    ("gross_margin_ttm", PROFIT, "毛利率"),
    ("op_margin_ttm", PROFIT, "本業的利潤率"),
    ("roe_ttm", PROFIT, "股東權益報酬率"),
    ("roa_ttm", PROFIT, "資產報酬率"),
    ("eps_yoy", PROFIT, "每股盈餘的年增率"),
    ("gross_margin_chg_yoy", PROFIT, "毛利率比去年增加的幅度"),
    ("debt_ratio", PROFIT, "負債比"),
    ("ocf_to_assets_ttm", PROFIT, "本業收進來的現金"),
    ("accruals_ttm", PROFIT, "獲利裡還沒收到現金的部分"),
    ("sbl_ratio", BORROW, "借券賣出占股本的比例"),
    ("sbl_chg_20", BORROW, "借券賣出最近一個月的增加"),
    ("lend_fee_20", BORROW, "借券的費率"),
    ("day_trade_ratio_20", DAY, "當沖的比例"),
    ("cash_div_yield", CHEAP, "現金股利和股價的比"),
    ("ta_rsi_6", SHORT, "一週內漲得多急（6 日 RSI）"),
    ("ta_rsi_12", SHORT, "兩週內漲得多急（12 日 RSI）"),
    ("ta_rsi_20", MONTH, "一個月內漲得多急（20 日 RSI）"),
    ("ta_rsi_40", MONTH, "兩個月內漲得多急（40 日 RSI）"),
    ("ta_k_9", SHORT, "收盤在最近 9 天高低點之間的位置（K 值）"),
    ("ta_d_9", SHORT, "收盤在最近 9 天高低點之間的位置（D 值）"),
    ("ta_kd_diff_9", SHORT, "短線轉強的程度（9 日 KD）"),
    ("ta_k_40", MONTH, "收盤在最近兩個月高低點之間的位置"),
    ("ta_kd_diff_40", MONTH, "兩個月走勢轉強的程度（40 日 KD）"),
    ("ta_macd_hist", MONTH, "一個月走勢轉強的程度（MACD）"),
    ("ta_boll_b_20", SHORT, "收盤在一個月通常範圍裡的位置"),
    ("ta_boll_b_60", MONTH, "收盤在三個月通常範圍裡的位置"),
    ("ta_willr_14", SHORT, "收盤在最近 14 天高低點之間的位置"),
];
const PEERS_WORD: &str = "比同產業股票強的幅度";
const ALIKE_WORDS: [&str; NB_COLS] = ["過去最像的 200 個例子後來的表現", "過去最像的 1,000 個例子後來的表現", "過去最像的 3,000 個例子後來的表現"];
const NB_COLS: usize = MARKET - NB;
const USUAL_WORD: &str = "平常一個月的漲跌幅度";
const LINE_WORD: &str = "最近的線圖形狀";

/// 核心 AI 每一欄的白話（`name` 是 [`crate::stockthink::table::core_names`] 的名字）；沒有的是 None
pub fn word_of(name: &str) -> Option<&'static str> {
    match name {
        "is_loss" => Some("公司是不是在虧損"),
        "shortable" => Some("能不能融券放空"),
        "產業相對強弱" => Some(PEERS_WORD),
        n if n.starts_with("線圖形狀") => Some(LINE_WORD),
        n if n.starts_with("最像的") => super::data::NEAR.iter().zip(ALIKE_WORDS).find(|(k, _)| n == format!("最像的 {k} 張圖")).map(|x| x.1),
        n => WORDS.iter().find(|w| w.0 == n).map(|w| w.2).filter(|w| !w.is_empty()),
    }
}

/// 一個原因
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Reason {
    pub what: String,
    /// 讓分數高（正）、低（負）多少；分數一天的標準差是 1
    pub effect: f64,
}

/// 看得懂的線索：（欄、哪一類、白話）
fn clues() -> Vec<(usize, usize, &'static str)> {
    let mut v: Vec<(usize, usize, &str)> = FEATURE_NAMES
        .iter()
        .enumerate()
        .map(|(c, name)| {
            let w = WORDS.iter().find(|w| w.0 == *name).unwrap_or_else(|| panic!("線索 {name} 沒有白話說明"));
            (c, w.1, w.2)
        })
        .collect();
    v.push((IND, PEERS, PEERS_WORD));
    v.extend((NB..MARKET).map(|c| (c, ALIKE, ALIKE_WORDS[c - NB])));
    v
}

/// 線索的白話：在候選池裡比幾成的股票高、低（`x` 是換成百分位的線索）
fn say(col: usize, word: &str, x: f32) -> String {
    let above = f64::from(x) / UNIT + 0.5;
    match FEATURE_NAMES.get(col) {
        Some(&"is_loss") => return if above > 0.5 { "公司還在虧損" } else { "公司有賺錢" }.into(),
        Some(&"shortable") => return if above > 0.5 { "可以融券放空" } else { "不能融券放空" }.into(),
        _ => {}
    }
    let (part, way) = if above >= 0.5 { (above, "高") } else { (1.0 - above, "低") };
    format!("{word}比 {:.0}% 的股票{way}", (part * 100.0).floor().min(99.0))
}

/// 影響最大的原因：拉高、拉低各最多 [`MOST`] 類，影響大的在前。
/// `themes[t]` 是一類的影響，`parts` 是每個線索的（哪一類、影響、白話）
fn choose(themes: &[f64; THEMES], parts: &[(usize, f64, String)]) -> Vec<Reason> {
    let mut out: Vec<Reason> = Vec::new();
    for sign in [1.0, -1.0] {
        let mut order: Vec<usize> = (0..THEMES).filter(|&t| themes[t] * sign >= LEAST).collect();
        order.sort_by(|&a, &b| (themes[b] * sign).total_cmp(&(themes[a] * sign)));
        for t in order.into_iter().take(MOST) {
            let lead = parts.iter().filter(|p| p.0 == t && p.1 * sign > 0.0).max_by(|a, b| (a.1 * sign).total_cmp(&(b.1 * sign)));
            if let Some(p) = lead {
                out.push(Reason { what: p.2.clone(), effect: themes[t] });
            }
        }
    }
    out.sort_by(|a, b| b.effect.abs().total_cmp(&a.effect.abs()));
    out
}

impl Model {
    /// `rows`（同一天、互相比的列）每一檔排在前面、後面的原因；要先跑過 [`Model::look_back`]（近鄰的線索那時候才有）
    pub fn explain(&self, data: &Dataset, rows: &[u32]) -> Vec<Vec<Reason>> {
        let n = rows.len();
        let clues = clues();
        // 每一檔的各種樣子：[0] 都在中間（只留大盤狀態）、每一類（拿掉、只放）、每一個線索（拿掉、只放）
        let kinds = 1 + 2 * (THEMES + clues.len());
        let mut x: Vec<f32> = Vec::with_capacity(n * kinds * WIDTH);
        for &r in rows {
            let full = &data.x[r as usize * WIDTH..][..WIDTH];
            let mut none = [0.0f32; WIDTH];
            none[MARKET..].copy_from_slice(&full[MARKET..]);
            x.extend(none);
            let theme = |t: usize| if t == LINE { (SHAPE..NB).collect() } else { clues.iter().filter(|c| c.1 == t).map(|c| c.0).collect::<Vec<_>>() };
            let sets = (0..THEMES).map(theme).chain(clues.iter().map(|c| vec![c.0]));
            for set in sets {
                let (mut without, mut only) = (full.to_vec(), none.to_vec());
                for c in set {
                    (without[c], only[c]) = (none[c], full[c]);
                }
                x.extend(without);
                x.extend(only);
            }
        }
        let every: Vec<u32> = (0..(n * kinds) as u32).collect();
        let mut score = vec![0.0; n];
        let mut effect = vec![vec![0.0; THEMES + clues.len()]; n];
        for bench in self.benches() {
            let now = bench.ask(&data.x, rows);
            score.iter_mut().zip(&now.score).for_each(|(s, v)| *s += bench.weight() * v);
            for ((raw, unit), other) in now.each.iter().zip(bench.again(&x, &every)) {
                let unit = 0.5 * bench.weight() * unit;
                for (r, effect) in effect.iter_mut().enumerate() {
                    let v = &other[r * kinds..][..kinds];
                    for (k, e) in effect.iter_mut().enumerate() {
                        *e += unit * ((raw[r] - v[1 + 2 * k]) + (v[2 + 2 * k] - v[0]));
                    }
                }
            }
        }
        // 最後一步（見 model::neutralize）：平常漲跌大的股票，分數扣掉一部分「因為波動」的
        let t: Vec<f64> = rank_labels(&rows.iter().map(|&i| f64::from(data.rows[i as usize].m)).collect::<Vec<_>>()).into_iter().map(f64::from).collect();
        let (mean, var) = (score.iter().sum::<f64>() / n as f64, t.iter().map(|v| v * v).sum::<f64>());
        let slope = if var > 0.0 { t.iter().zip(&score).map(|(a, s)| a * (s - mean)).sum::<f64>() / var } else { 0.0 };
        (0..n)
            .map(|r| {
                let shift = -self.head.lambda * slope * t[r];
                let mut themes: [f64; THEMES] = std::array::from_fn(|k| effect[r][k]);
                themes[SWING] += shift;
                let mut parts: Vec<(usize, f64, String)> =
                    clues.iter().enumerate().map(|(k, c)| (c.1, effect[r][THEMES + k], say(c.0, c.2, data.x[rows[r] as usize * WIDTH + c.0]))).collect();
                parts.push((SWING, shift, say(WIDTH, USUAL_WORD, t[r] as f32)));
                parts.push((LINE, themes[LINE], LINE_WORD.to_string()));
                choose(&themes, &parts)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_clue_has_plain_words() {
        let c = clues();
        assert_eq!(c.len(), FEATURE_NAMES.len() + 1 + NB_COLS);
        assert!((0..THEMES).all(|t| t == LINE || c.iter().any(|x| x.1 == t)), "每一類都有線索");
        assert!(c.iter().all(|x| !x.2.is_empty() || ["is_loss", "shortable"].contains(&FEATURE_NAMES[x.0])));
    }

    #[test]
    fn words_say_where_the_stock_stands() {
        let col = |name: &str| FEATURE_NAMES.iter().position(|n| *n == name).unwrap();
        let at = |above: f64| ((above - 0.5) * UNIT) as f32;
        assert_eq!(say(col("ret_5"), "最近一週的漲幅", at(0.885)), "最近一週的漲幅比 88% 的股票高");
        assert_eq!(say(col("ret_5"), "最近一週的漲幅", at(0.115)), "最近一週的漲幅比 88% 的股票低");
        // 第一名不說「比 100% 的股票高」
        assert_eq!(say(col("ret_5"), "最近一週的漲幅", at(0.9966)), "最近一週的漲幅比 99% 的股票高");
        assert_eq!(say(col("is_loss"), "", at(0.9)), "公司還在虧損");
        assert_eq!(say(col("is_loss"), "", at(0.4)), "公司有賺錢");
    }

    #[test]
    fn reasons_keep_one_line_per_theme_and_the_biggest_first() {
        let mut themes = [0.0; THEMES];
        (themes[SHORT], themes[FOREIGN], themes[SALES], themes[PROFIT], themes[DAY], themes[CHEAP]) = (-0.5, -0.9, 0.4, -0.2, -0.1, 0.01);
        let p = |t: usize, e: f64, s: &str| (t, e, s.to_string());
        let parts = [
            p(SHORT, -0.3, "短"), p(SHORT, -0.1, "短二"), p(FOREIGN, -0.2, "外資二"), p(FOREIGN, -0.6, "外資"), p(FOREIGN, 0.1, "外資反過來"),
            p(SALES, 0.4, "營收"), p(PROFIT, -0.2, "獲利"), p(DAY, -0.1, "當沖"), p(CHEAP, 0.01, "便宜"),
        ];
        let r = choose(&themes, &parts);
        // 拉低的最多 3 類（當沖排第 4，不寫）；影響太小的（便宜）不寫
        assert_eq!(r.iter().map(|r| r.what.as_str()).collect::<Vec<_>>(), ["外資", "短", "營收", "獲利"]);
        assert_eq!(r[0].effect, -0.9);
    }
}

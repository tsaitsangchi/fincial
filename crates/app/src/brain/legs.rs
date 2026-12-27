//! AI 對話問一檔權證：「047194 可以買嗎」「愛普凱基66購05 買不到」「權證買不到怎麼辦」。
//! 單子上寫的是權證代號，照著下單的人就會這樣問；以前看不懂代號，會去書裡找一段不相干的話（2026-12-26 發現）。

use super::how::{ASK_TODAY, lines};
use super::*;
use crate::plan::{self, Leg, Plan};
use crate::warrants::WarrantList;

/// 想買，可是 App 上買不到
const CANNOT: &[&str] = &["買不到", "買不了", "沒有賣價", "沒賣價", "沒有人賣", "沒人賣", "沒有報價", "沒有掛價"];
pub(super) const ASK_CANNOT: &str = "權證買不到怎麼辦";

/// 問題裡的權證代號：6 個英數字，上市的 03～08 開頭、上櫃的 70～73 開頭（「720000」這種整數比較像金額，要講到權證才算）
fn code_of(q: &str) -> Option<String> {
    let head = |c: &str| ("03"..="08").contains(&&c[..2]) || (("70"..="73").contains(&&c[..2]) && (!c.ends_with("000") || asks_warrant(q)));
    codes(q).into_iter().map(|(_, c)| c).find(|c| c.len() == 6 && head(c))
}

/// 權證名稱的尾巴：「愛普凱基66購05」的「基66購05」（券商、到期年月、購或售、編號）。前面是股票的簡稱，不一定和股票名稱一樣
fn tail_of(q: &str) -> Option<String> {
    let c: Vec<char> = q.chars().collect();
    let two = |v: Option<&[char]>| v.is_some_and(|v| v.iter().all(char::is_ascii_alphanumeric));
    let i = (3..c.len()).find(|&i| matches!(c[i], '購' | '售') && two(c.get(i - 2..i)) && two(c.get(i + 1..i + 3)))?;
    Some(c[i - 3..i + 3].iter().collect())
}

impl Brain {
    /// 一檔權證：在不在今天的單子上、多少錢、買不到的話換哪一檔；不合用的說為什麼、今天合用的是哪一檔。沒有講哪一檔權證是 None
    pub(super) fn one_leg(&self, q: &str) -> Option<BrainReply> {
        let bare: String = q.split_whitespace().collect();
        let (asked, tail) = (code_of(q), tail_of(&bare));
        if asked.is_none() && tail.is_none() {
            return None;
        }
        let list = WarrantList::read(&self.dir.as_ref()?.join(WARRANT_LIST_FILE)).ok()??;
        let v = match (&asked, tail) {
            (Some(c), _) => list.find(c),
            (None, tail) => list.named(&tail?, |n| bare.contains(&normalize(n)))?,
        };
        let as_of = v["as_of"].as_str().unwrap_or("");
        let Some(r) = v["rows"].as_array().and_then(|rows| rows.iter().find(|r| r[0] == v["match"])) else {
            return asked.filter(|c| c.starts_with('0') || asks_warrant(q)).map(|c| no_such_leg(&c, as_of));
        };
        let id = v["stock_id"].as_str()?;
        let (code, name, call) = (r[0].as_str()?, r[1].as_str().unwrap_or(""), r[2].as_i64() == Some(1));
        let under = v["name"].as_str().unwrap_or(id);
        let kind = if call { "認購" } else { "認售" };
        // 單子和權證清單是同一天的才一起看
        let p = self.plan.as_ref().filter(|p| p.as_of.to_string() == as_of);
        let stock = p.and_then(|p| Some((p, p.stocks.get(id)?)));
        let best = stock.and_then(|(_, s)| if call { s.call.as_ref() } else { s.put.as_ref() });
        let second = best.and_then(|b| b.next.as_deref()).filter(|n| n.code == code);
        let mine = best.filter(|b| b.code == code).or(second);

        let (head, body) = match (stock, best, mine) {
            (Some((p, s)), Some(b), Some(m)) => {
                let mut rows = plan::leg_rows(p, m, s.price);
                let other = rows.iter_mut().find(|r| r.0 == plan::ELSE);
                if let (Some(_), Some(other)) = (second, other) {
                    other.1 = format!("先看 {} {} 買不買得到；兩檔都買不到，就先不買這檔股票", b.code, b.name);
                }
                let head = match (has_any(q, CANNOT), second.is_some()) {
                    (true, false) => format!("{code} {name}買不到的話：{}。不要追價。", b.other()),
                    (true, true) => format!("{code} {name}買不到的話：先看 {} {} 買不買得到；兩檔都買不到，就先不買這檔股票。不要追價。", b.code, b.name),
                    (false, true) => format!("{code} {name}是第二順位：先買 {}，買不到才換這一檔。{}", b.short(), on_list(p, id, under, call)),
                    (false, false) => format!("{code} {name}：{}", on_list(p, id, under, call)),
                };
                (head, how::rows("這一檔", &rows))
            }
            _ => {
                let why = r[9].as_str().unwrap_or("");
                let head = match why {
                    "ok" => format!("{code} {name}：可以用，但不是今天機會最高的{kind}權證。"),
                    "other" => format!("{code} {name}：{under}不在系統每天排名的股票裡，沒有算買這檔權證的機會。"),
                    _ => format!("{code} {name}：今天不合用，{}。", v["reasons"][why].as_str().unwrap_or("條件不夠")),
                };
                let today = match (stock, best) {
                    (Some((p, s)), Some(b)) => format!("{under}今天機會最高的{kind}權證：{}。", plan::leg_line(p, b, s.price)),
                    (Some((_, s)), None) => {
                        let why = if call { &s.no_call } else { &s.no_put };
                        why.as_ref().map_or(String::new(), |w| format!("{under}今天沒有合用的{kind}權證：{w}。"))
                    }
                    _ => String::new(),
                };
                (head, listed_row(&v, r).line(today))
            }
        };
        let act = stock.map_or(String::new(), |(_, s)| s.act.clone());
        let mut out = BrainReply::new("stock", head)
            .section(lines("", p.and_then(|p| p.late(plan::now()))))
            .section(body)
            .section(lines(&format!("{under}照名單怎麼做"), [act]))
            .section(lines("有多少把握", p.map(|p| p.legs_sure.clone())))
            .suggest(&[format!("{under}的權證")])
            .suggest(&[ASK_CANNOT, ASK_TODAY]);
        out.ctx.stock = Some(id.to_string());
        out.as_of = Some(as_of.to_string());
        out.note = Some(plan::NOTE.into());
        Some(out)
    }

    /// 「權證買不到怎麼辦」：不要追，換同一檔股票的第二檔。不是問這個，或沒有單子是 None
    pub(super) fn cannot_buy(&self, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref().filter(|_| asks_warrant(q) && has_any(q, CANNOT))?;
        let part = |good: bool, ids: &[String]| {
            let title = if good { "看好的：認購權證" } else { "不看好的：認售權證" };
            let legs = ids.iter().filter_map(|id| p.stocks.get(id)).filter_map(|s| if good { s.call.as_ref() } else { s.put.as_ref() });
            legs.fold(Section::new(title), |s, l: &Leg| s.fact(format!("{} {} 買不到", l.code, l.name), l.other(), ""))
        };
        let side = side_of(q);
        let parts = [(true, "看多", &p.up), (false, "看空", &p.down)].into_iter().filter(|x| side.is_none_or(|s| s == x.1)).map(|(good, _, ids)| part(good, ids));
        let mut r = BrainReply::new("todo", "不要追價：App 上沒有賣價，或比單子寫的上限貴，就換同一檔股票的第二檔；沒有第二檔的，先不買那檔股票。").section(lines("", p.late(plan::now())));
        for s in parts {
            r = r.section(s);
        }
        r = r
            .section(lines("更快的做法", ["「權證」分頁的單子，打開「細節」按「App 上買不到，換一檔」：會換成第二檔，要買幾張也會重算。".to_string()]))
            .section(lines("有多少把握", [p.legs_sure.clone()]))
            .suggest(&["拿 5000 元買權證", ASK_TODAY]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }
}

/// 像權證代號、可是清單裡沒有
fn no_such_leg(code: &str, as_of: &str) -> BrainReply {
    BrainReply::new("unknown", format!("找不到權證 {code}：{as_of} 還在交易的權證裡沒有它。"))
        .section(Section::new("").line("可能已經到期、還沒開始交易，或代號打錯了。想看一檔股票有哪些權證，打股票名稱加「權證」，例如「台積電的權證」。"))
        .suggest(&["台積電的權證", ASK_TODAY])
}

/// 照名單要不要買這檔股票的權證
fn on_list(p: &Plan, id: &str, under: &str, call: bool) -> String {
    let (ids, side, way) = if call { (&p.up, "看好", "漲") } else { (&p.down, "不看好", "跌") };
    match p.stocks.get(id).filter(|_| ids.iter().any(|x| x == id)) {
        Some(s) => format!("在今天的名單上（{under}是{side}的{}）。{}開盤買，{} 左右賣，股價要{way}得夠多才賺。", plan::place(p, s, call), plan::weekday(p.day), plan::md(p.weeks)),
        None => format!("條件合用，可是{under}不在今天{side}的名單上，照名單不用買。"),
    }
}

/// 權證清單裡的一列：代號、名稱、認購（1）／認售（0）、履約價、最後交易日、價內外、買價、賣價、成交張數、原因、成交價、估計
fn listed_row(v: &Value, r: &Value) -> Section {
    let otc = r[0].as_str().is_some_and(|c| c.starts_with('7'));
    let est = num(&r[11]) == Some(1.0);
    let ask = match num(&r[7]) {
        Some(a) => format!("{}，1 張{} {}", ask_words(a, est), if est { "約" } else { "" }, plan::yuan(a * 1000.0)),
        None if otc => "收盤時沒有人掛賣價".into(),
        None => "沒有估（不合用的不估）".into(),
    };
    // 上市權證的成交隔天早上才公布，看的是前一個交易日
    let day = v["traded_on"].as_str().filter(|_| !otc).or(v["as_of"].as_str()).unwrap_or("");
    let day = day.parse().map_or(String::new(), |d: NaiveDate| format!("{} ", plan::md(d)));
    let trades = num(&r[8]).filter(|n| *n > 0.0).map_or(format!("{day}沒有成交"), |n| format!("{day}成交 {n:.0} 張"));
    let last = r[4].as_str().and_then(|d| d.parse().ok()).map_or("—".into(), |d: NaiveDate| d.format("%Y/%-m/%-d").to_string());
    Section::new("這一檔")
        .fact("多少錢", ask, "")
        .fact("有沒有人買賣", trades, "")
        .fact("履約價", num(&r[3]).map_or("—".into(), |k| format!("{} 元", plan::price_text(k))), "")
        .fact("最後一天", last, "")
}

#[cfg(test)]
mod tests {
    use super::super::how::tests::{brain, text};
    use super::*;
    use serde_json::json;

    /// 示範的單子：2330 是看好第 1 名，權證 C1；加上第二順位和整份權證清單
    fn with_list(name: &str) -> (Brain, PathBuf) {
        let mut b = brain();
        let dir = std::env::temp_dir().join(format!("fincial-brain-legs-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let p = b.plan.as_mut().unwrap();
        let leg = p.stocks.get_mut("2330").unwrap().call.as_mut().unwrap();
        (leg.code, leg.name) = ("030001".into(), "台積甲乙66購01".into());
        leg.next = Some(Box::new(Leg { code: "030002".into(), name: "台積甲乙66購02".into(), ..leg.clone() }));
        let row = |code: &str, name: &str, why: &str, ask: Value, est: u8| json!([code, name, 1, 110.0, "2027-08-30", -0.09, null, ask, 25.0, why, null, est]);
        let list = json!({"as_of": "2027-03-05", "traded_on": "2027-03-04", "otc_quotes": true,
            "reasons": {"ok": "符合條件", "volume": "太少人買賣（最近一個交易日不到 10 張）", "other": "標的不在名單範圍"},
            "names": {"2330": "台積電", "2317": "鴻海", "9999": "沒有排的"},
            "stocks": {"2330": [row("030001", "台積甲乙66購01", "ok", json!(1.02), 1), row("030002", "台積甲乙66購02", "ok", json!(1.02), 1),
                    row("030003", "台積甲乙66購03", "ok", json!(0.5), 1), row("70004P", "台積甲乙66購04", "volume", json!(0.8), 0)],
                "9999": [row("030009", "沒有排的甲乙66購09", "other", Value::Null, 0)]}});
        std::fs::write(dir.join(WARRANT_LIST_FILE), list.to_string()).unwrap();
        b.dir = Some(dir.clone());
        (b, dir)
    }

    #[test]
    fn a_warrant_code_is_answered_with_what_to_do() {
        let (b, dir) = with_list("code");
        let of = |q: &str| b.ask(q, &BrainCtx::default());
        // 單子上的那一檔
        let r = of("030001 可以買嗎");
        assert_eq!((r.kind.as_str(), r.ctx.stock.as_deref()), ("stock", Some("2330")));
        assert_eq!(r.headline, "030001 台積甲乙66購01：在今天的名單上（台積電是看好的第 1 名）。3/8（一）開盤買，3/26 左右賣，股價要漲得夠多才賺。");
        let t = text(&r);
        assert!(t.contains("買不到的話：改買 030002 台積甲乙66購02，1.12 元以下才買") && t.contains("台積電照名單怎麼做"), "{t}");
        assert!(r.note.unwrap().contains("不是買賣建議"));
        // 名稱也認得（中間有空格、後面接別的字）；買不到的第一句就說換哪一檔
        assert_eq!(of("台積甲乙66購01").headline, r.headline);
        assert_eq!(of("請問台積 甲乙66購01可以買嗎").headline, r.headline);
        assert!(of("030001 買不到").headline.starts_with("030001 台積甲乙66購01買不到的話：改買 030002 台積甲乙66購02，1.12 元以下才買"), "{}", of("030001 買不到").headline);
        // 第二順位：先看第一檔
        let r = of("030002");
        assert!(r.headline.starts_with("030002 台積甲乙66購02是第二順位：先買 030001 台積甲乙66購01，1 張 1,020 元，買不到才換這一檔。"), "{}", r.headline);
        assert!(text(&r).contains("買不到的話：先看 030001 台積甲乙66購01 買不買得到；兩檔都買不到，就先不買這檔股票"), "{}", text(&r));
        // 其他的：合用但不是機會最高的、不合用的（上櫃的是收盤的賣價）、標的沒有排的
        let t = text(&of("030003 多少錢"));
        assert!(t.starts_with("030003 台積甲乙66購03：可以用，但不是今天機會最高的認購權證。") && t.contains("賣價約 0.50 元（估計的），1 張約 500 元") && t.contains("3/4 成交 25 張"), "{t}");
        assert!(t.contains("台積電今天機會最高的認購權證：030001 台積甲乙66購01"), "{t}");
        let t = text(&of("70004p 怎麼樣"));
        assert!(t.starts_with("70004P 台積甲乙66購04：今天不合用，太少人買賣（最近一個交易日不到 10 張）。") && t.contains("賣價 0.80 元，1 張 800 元") && t.contains("3/5 成交 25 張"), "{t}");
        assert!(of("030009").headline.contains("沒有排的不在系統每天排名的股票裡"));
        // 清單裡沒有的代號：照實說；像金額的整數不當成代號
        assert!(of("030008 可以買嗎").headline.starts_with("找不到權證 030008：2027-03-05 還在交易的權證裡沒有它"));
        assert_eq!(of("我有 720000 怎麼買").kind, "todo");
        // 名單和清單不是同一天：不拿舊的單子回答
        let mut b = b;
        b.plan.as_mut().unwrap().as_of = NaiveDate::from_ymd_opt(2027, 3, 4).unwrap();
        assert!(b.ask("030001", &BrainCtx::default()).headline.contains("可以用，但不是"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn what_to_do_when_warrants_cannot_be_bought() {
        let (b, dir) = with_list("cannot");
        for q in ["權證買不到怎麼辦", "買不到權證", "認購權證沒有賣價"] {
            let r = b.ask(q, &BrainCtx::default());
            assert!(r.headline.starts_with("不要追價"), "{q}：{}", r.headline);
            assert!(text(&r).contains("030001 台積甲乙66購01 買不到：改買 030002 台積甲乙66購02"), "{}", text(&r));
        }
        assert!(!b.ask("台積電的權證", &BrainCtx::default()).headline.starts_with("不要追價"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}

//! AI 對話的「怎麼操作」（使用者 2026-12-26：「讓人可以更直接的進行操作」「重新思考如何讓操作股票更簡單」）：
//! 「今天可以怎麼做」「我有 10 萬元怎麼買」「拿 5000 元買權證」「我有 2330、6187 要賣嗎」。
//! 和網頁用同一份清單（[`crate::plan`]），這裡只看懂問題、把清單寫成回答。

use super::about::FUNDS;
use super::*;
use crate::plan::{self, Act, Ask, Plan, Todo, Way};

/// 問買賣怎麼做
const HOW: &[&str] = &[
    "怎麼操作", "如何操作", "怎樣操作", "怎麼買", "如何買", "怎樣買", "怎麼賣", "如何賣", "買什麼", "買哪", "買幾", "買多少", "賣什麼", "要買", "該買", "可以買", "能買",
    "要賣", "該賣", "要做的事", "買賣清單", "今天的清單",
];
/// 太籠統，要和下面的時間、「我」一起出現才算
const DO: &[&str] = &["怎麼做", "如何做", "做什麼", "怎麼辦"];
const WHEN: &[&str] = &["今天", "明天", "現在", "接下來", "下週", "開盤", "我", "該"];
/// 「可以買嗎」要說得出買的是股票、權證；買別的東西不歸這裡
const STOCKS: &[&str] = &["什麼", "哪", "股票", "個股", "權證", "認購", "認售", "今天", "明天", "現在", "多少", "幾"];
const OTHERS: &[&str] = &["房", "黃金", "比特幣", "加密", "基金", "債", "美股", "外幣", "美金", "日圓", "保險", "ETF", "期貨", "選擇權"];
/// 手上已經有的
const HAVE: &[&str] = &["我有", "手上", "持有", "抱著", "買了", "套牢", "持股"];
/// 問一檔股票要不要買賣（法人買賣超、買權賣權不算）
const TRADE: &[&str] = &["買", "賣", "操作", "進場", "出場", "加碼", "停損", "停利", "留著", "抱", "怎麼做", "怎麼辦"];
const NOT_TRADE: &[&str] = &["買權", "賣權", "買超", "賣超", "買賣超", "外資買", "外資賣", "法人買", "法人賣", "投信買", "投信賣"];

pub(super) const ASK_TODAY: &str = "今天可以怎麼做";
pub(super) const ASK_MONEY: &str = "我有 10 萬元怎麼買";

/// 問這一檔要不要買賣、怎麼做
pub(super) fn asks_trade(q: &str) -> bool {
    has_any(q, TRADE) && !has_any(q, NOT_TRADE)
}

/// 沒有講哪一檔，問今天怎麼做
fn asks_today(q: &str) -> bool {
    if has_any(q, OTHERS) {
        return false;
    }
    let how = has_any(q, HOW) && has_any(q, STOCKS) || has_any(q, &["怎麼操作", "如何操作", "怎樣操作", "要做的事", "買賣清單", "今天的清單"]);
    how || (has_any(q, DO) && has_any(q, WHEN)) || (money_of(q).is_some() && has_any(q, &["買", "投資", "操作", "怎麼", "可以", "權證", "股票"]))
}

/// 中文數字（到千）：十、二十五、三百；看不懂是 None
fn chinese(s: &[char]) -> Option<f64> {
    let (mut total, mut digit) = (0.0, None);
    for c in s {
        if let Some(d) = "零一二三四五六七八九".chars().position(|x| x == *c).or((*c == '兩').then_some(2)) {
            digit = Some(d as f64);
        } else {
            let unit = [('十', 10.0), ('百', 100.0), ('千', 1000.0)].iter().find(|u| u.0 == *c)?.1;
            total += digit.take().unwrap_or(1.0) * unit;
        }
    }
    Some(total + digit.unwrap_or(0.0)).filter(|v| *v > 0.0)
}

/// 問題裡的金額（元）：10 萬、10萬元、5,000 元、三十萬、兩千塊、「我有 100000」。後面接「張、股、檔」的不是錢，「6187 萬潤」也不是
pub(super) fn money_of(q: &str) -> Option<f64> {
    let c: Vec<char> = q.chars().filter(|c| !c.is_whitespace() && *c != ',').collect();
    let number = |c: &char| c.is_ascii_digit() || *c == '.' || "零一二兩三四五六七八九十百千".contains(*c);
    let mut i = 0;
    while i < c.len() {
        if !number(&c[i]) {
            i += 1;
            continue;
        }
        let from = i;
        while i < c.len() && number(&c[i]) {
            i += 1;
        }
        let word: String = c[from..i].iter().collect();
        // 「3千」「2百」：數字後面接中文的單位
        let digits = word.trim_end_matches(['十', '百', '千']);
        let v = match digits.parse::<f64>() {
            Ok(v) => word[digits.len()..].chars().fold(v, |v, u| v * if u == '十' { 10.0 } else if u == '百' { 100.0 } else { 1000.0 }),
            Err(_) => match chinese(&c[from..i]) {
                Some(v) => v,
                None => continue,
            },
        };
        let rest: String = c[i..].iter().collect();
        let big = [("億", 1e8), ("萬", 1e4)].iter().find(|u| rest.starts_with(u.0));
        let after = big.map_or(&rest[..], |u| &rest[u.0.len()..]);
        if ["元", "塊"].iter().any(|u| after.starts_with(u)) {
            return Some(v * big.map_or(1.0, |u| u.1));
        }
        // 沒有寫「元」：要有萬、億，而且後面不是張數，也不是名稱裡的萬（萬潤、萬海、萬國…）；
        // 連萬都沒有的，要是一萬以上的整數，前面還要說是手上的錢（「我有 100000 怎麼買」）
        let named = ["張", "股", "檔", "點", "潤", "海", "國", "泰", "旭", "在", "企", "機", "寶", "洲", "人", "倍", "筆"];
        let before: String = c[..from].iter().collect();
        let mine = || v >= 10_000.0 && word.ends_with("00") && ["有", "拿", "拿出", "用", "花", "錢", "資金", "本金"].iter().any(|w| before.ends_with(w));
        if !named.iter().any(|n| after.starts_with(n)) && (big.is_some() || mine()) {
            return Some(v * big.map_or(1.0, |u| u.1));
        }
    }
    None
}

/// 「買 3 檔」的 3；沒有是 0（10 檔）
fn count_of(q: &str) -> usize {
    let c: Vec<char> = q.chars().filter(|c| !c.is_whitespace()).collect();
    let Some(i) = c.iter().position(|x| *x == '檔') else { return 0 };
    let from = c[..i].iter().rposition(|x| !x.is_ascii_digit() && !"一二兩三四五六七八九十".contains(*x)).map_or(0, |k| k + 1);
    // 「哪一檔」「每一檔」「這一檔」不是在說要買幾檔
    if from > 0 && "哪每這那同某".contains(c[from - 1]) {
        return 0;
    }
    let word: String = c[from..i].iter().collect();
    word.parse::<usize>().ok().or_else(|| chinese(&c[from..i]).map(|v| v as usize)).unwrap_or(0)
}

pub(super) fn lines(title: &str, v: impl IntoIterator<Item = String>) -> Section {
    v.into_iter().filter(|l| !l.is_empty()).fold(Section::new(title), Section::line)
}

pub(super) fn rows(title: impl Into<String>, v: &[plan::Row]) -> Section {
    v.iter().fold(Section::new(title), |s, (k, w)| s.fact(k.clone(), w.clone(), ""))
}

fn leg(s: &plan::Stock, call: bool) -> Option<&plan::Leg> {
    if call { s.call.as_ref() } else { s.put.as_ref() }
}

/// 名單上的一檔一句話：股價、一個月後的機會、合用的權證；`legs` 是問權證時，寫到哪裡才賺
fn one(p: &Plan, s: &plan::Stock, good: bool, legs: bool) -> String {
    let kind = if good { "認購" } else { "認售" };
    match leg(s, good) {
        Some(l) if legs => plan::leg_line(p, l, s.price),
        l => {
            let price = s.price.map_or(String::new(), |v| format!("{} 元；", plan::price_text(v)));
            format!("{price}一個月後 {}；{}", plan::chance(s), l.map_or(format!("沒有合用的{kind}權證"), |l| format!("{kind}權證 {}", l.short())))
        }
    }
}

/// 問題裡說的：多少錢、買幾檔、是不是全部拿去買
fn asked(q: &str) -> Ask {
    Ask { money: money_of(q).unwrap_or(0.0), count: count_of(q), all: has_any(q, &["全部", "ALL IN", "梭哈", "全押"]), ..Ask::default() }
}

impl Brain {
    /// 沒有講哪一檔、問怎麼操作的：今天要做的事。不是問這個，或清單還沒有算過，是 None
    pub(super) fn today(&self, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        if !asks_today(q) {
            return None;
        }
        let way = match (asks_warrant(q), side_of(q)) {
            (false, _) => Way::Stock,
            (true, Some("看空")) => Way::Put,
            (true, _) => Way::Call,
        };
        let t = plan::todo(p, &Ask { way, ..asked(q) }, plan::now());
        Some(self.told(&t, way, false).uses(SLOT_WARRANT, way != Way::Stock))
    }

    /// 「我有 10 萬元，一半放 0050 怎麼買」：單子上選「一半放 0050」的那一張。只是問好不好的不算
    pub(super) fn half(&self, q: &str) -> Option<BrainReply> {
        let how = money_of(q).is_some() || has_any(q, &["怎麼買", "怎麼做", "怎麼分", "怎麼操作", "如何買", "買幾股", "買多少", "多少股", "買什麼", "要做什麼", "買哪"]);
        if !how || has_any(q, &["好嗎", "好不好", "比較好", "可行"]) {
            return None;
        }
        Some(self.told(&plan::todo(self.plan.as_ref()?, &Ask { fund: true, ..asked(q) }, plan::now()), Way::Stock, true))
    }

    fn told(&self, t: &Todo, way: Way, fund: bool) -> BrainReply {
        let part = |title: &str, v: &[Act]| {
            v.iter().fold(Section::new(title), |s, a| {
                let what = Act { money: String::new(), ..a.clone() }.line();
                // 權證：買不到的話改買哪一檔
                let other = a.more.iter().find(|r| r.0 == plan::ELSE && r.1.starts_with("改買")).map_or(String::new(), |r| format!("{}，{}", r.0, r.1));
                let value = [a.money.as_str(), a.why.as_str(), other.as_str()].iter().filter(|x| !x.is_empty()).copied().collect::<Vec<_>>().join("；");
                s.fact(what, value, "")
            })
        };
        let first = t.late.iter().cloned().chain(t.sample.map(|m| format!("沒有說金額，先用 {} 萬元示範。說了就照你的算，例如「{ASK_MONEY}」。", m / 1e4)));
        let avoid = if t.avoid.is_empty() { String::new() } else { format!("先不要買：{}。", t.avoid.join("、")) };
        let mut r = BrainReply::new("todo", t.head.clone())
            .section(lines("", first))
            .section(part("要賣的", &t.sell))
            .section(part("要買的", &t.buy))
            .section(part("手上的", &t.keep))
            .section(lines("會賺會賠多少", t.odds.iter().chain(&t.risk).cloned().chain(t.fee.iter().map(|f| format!("手續費：{f}")))))
            .section(lines("之後怎麼做", [t.next.clone(), avoid]))
            .section(lines("為什麼這樣買", t.notes.iter().cloned()))
            .section(lines("怎麼下單", t.how.iter().filter(|l| !l.contains("打勾") && !l.contains("細節")).cloned()))
            .section(lines("有多少把握", [t.sure.clone(), if fund { plan::HALF.into() } else { String::new() }]))
            .suggest(if fund { &["名單和 0050 哪個好", ASK_MONEY, "0050 現在可以買嗎", "大盤現在怎樣"] } else if way == Way::Stock { &["拿 5000 元買權證", "做多名單", "做空名單", "大盤現在怎樣"] } else { &[legs::ASK_CANNOT, ASK_MONEY, "認購權證", "認售權證"] });
        r.as_of = Some(t.as_of.to_string());
        r.note = Some(format!("{}想讓網頁記得你買了什麼、之後提醒你賣，用「今日重點」最上面的單子打勾。", plan::NOTE));
        r
    }

    /// 核心 AI 沒有排的（ETF、成交金額不夠大的）問要不要買賣：沒有名單可以照，說它是什麼、買以前要知道的。
    /// 有排名的、還沒有單子是 None
    pub(super) fn no_rank(&self, id: &str, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        let s = p.stocks.get(id);
        if s.is_some_and(|s| s.rank.is_some()) || (s.is_none() && self.ids.iter().all(|x| x != id)) {
            return None;
        }
        let name = self.name_of(id);
        let (head, why) = match self.etf(id) {
            Some(what) => (format!("沒有名單可以照：核心 AI 只排個股，不排 ETF。{what}。"), plan::market(p)),
            None => (
                "沒有名單可以照：核心 AI 沒有排這檔（成交金額不夠大、上市不到三年，或資料不齊）。".to_string(),
                vec!["所以會漲還是會跌，系統不知道。手上有的，名單也沒有叫你賣。".to_string(), "想照名單買，看好的 10 檔在「做多名單」。".into()],
            ),
        };
        let mut r = BrainReply::new("stock", format!("{id} {name}：{head}"))
            .section(lines(if self.etf(id).is_some() { "跟著大盤的，要看大盤" } else { "" }, why))
            .section(rows("現在和一個月後", &plan::view(p, id, plan::now()).map_or_else(Vec::new, |v| v.stock)))
            .section(self.numbers(id))
            .suggest(&[ASK_TODAY, "大盤現在怎樣", "做多名單"]);
        if has_any(q, &["定期定額", "存股", "長期", "一直放"]) {
            r = r.suggest(&["定期定額好不好"]);
        }
        if FUNDS.contains(&id) {
            r = r.suggest(&["名單和 0050 哪個好", "一半放 0050 好嗎"]);
        }
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        r.ctx.stock = Some(id.to_string());
        Some(r)
    }

    /// 這檔 ETF 是什麼樣的、買以前要知道的一句話；不是 ETF 是 None
    pub(super) fn etf(&self, id: &str) -> Option<&'static str> {
        let s = self.k.stocks.iter().find(|s| s.id == id && s.industry.as_deref() == Some("ETF"))?;
        let has = |w: &[&str]| w.iter().any(|x| s.name.contains(x));
        Some(if id.ends_with('L') || has(&["正2"]) {
            "它一天的漲跌大約是大盤（或它跟的東西）的 2 倍，漲跌都是；放久了會和 2 倍差很多，不適合一直放著"
        } else if id.ends_with('R') || has(&["反1"]) {
            "大盤（或它跟的東西）跌它才會漲，漲它就跌；放久了會越來越少，不適合一直放著"
        } else if has(&["高股息", "高息"]) {
            "它專挑配息多的股票；配息多不代表賺得多，除息那天價格會先扣掉股息"
        } else if id.ends_with('B') || has(&["債"]) {
            "它買的是債券，不是股票"
        } else if ["0050", "006208", "00692", "00850"].contains(&id) {
            "它一次買幾十家大公司，漲跌和大盤差不多"
        } else {
            "它一次買一籃子股票"
        })
    }

    /// 手上有好幾檔，問要不要賣：每一檔照名單怎麼做
    pub(super) fn holdings(&self, ids: &[String], q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        if !(has_any(q, HAVE) && asks_trade(q)) {
            return None;
        }
        let known: Vec<(&String, &plan::Stock)> = ids.iter().filter_map(|id| Some((id, p.stocks.get(id)?))).collect();
        if known.is_empty() {
            return None;
        }
        let s = known.iter().fold(Section::new("照名單怎麼做"), |s, (id, x)| s.fact(format!("{id} {}", x.name), plan::own(p, id).unwrap_or_else(|| x.act.clone()), ""));
        let mut r = BrainReply::new("todo", format!("你問的 {} 檔，照名單各自怎麼做：", known.len()))
            .section(self.late(p))
            .section(s)
            .section(lines("有多少把握", [p.sure.clone()]))
            .suggest(&[ASK_TODAY, "做多名單", "做空名單"]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    /// 「做多名單」「做空名單」「不看好的認售權證」：名單上每一檔怎麼做，和網頁的單子同一份。
    /// 問權證的寫每檔買哪一檔、多少錢、漲跌到哪裡才賺。單子不是同一天的（那一步失敗）是 None，照原本的寫法回答
    pub(super) fn listed(&self, side: Option<&str>, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref().filter(|p| self.wt["as_of"].as_str() == Some(p.as_of.to_string().as_str()))?;
        let (legs, limit, lights) = (asks_warrant(q), top_n(q).unwrap_or(10), lights_of(q));
        let of = |v: &[String]| -> Vec<(String, &plan::Stock)> {
            v.iter().filter(|id| self.light_ok(id, &lights)).filter_map(|id| Some((id.clone(), p.stocks.get(id)?))).collect()
        };
        let (up, down): (Vec<_>, Vec<_>) = ([&p.up, &p.down].map(|v| of(v).into_iter().take(limit).collect::<Vec<_>>())).into();
        // 不看好名單常常買不到認售：另外列名次也在後面、買得到的當參考（使用者 2026-12-24「附上當參考」）
        let puts: Vec<_> = if side == Some("看空") && (legs || limit >= 10) { of(&p.puts).into_iter().take(limit).collect() } else { Vec::new() };
        let sides = [(true, &up), (false, &down)].into_iter().filter(|(good, _)| side.is_none_or(|s| (s == "看多") == *good));

        let day = plan::weekday(p.day);
        let which = if lights.is_empty() { String::new() } else { format!("（只看{}）", show_all(&lights)) };
        let head = |(good, v): (bool, &Vec<(String, &plan::Stock)>)| {
            let (name, kind, way) = if good { ("看好", "認購", "漲") } else { ("不看好", "認售", "跌") };
            let can = v.iter().filter(|(_, s)| leg(s, good).is_some()).count();
            match (v.len(), legs, good) {
                (0, ..) => format!("{name}名單{which}今天沒有股票"),
                (n, true, false) if can == 0 && !puts.is_empty() => {
                    format!("不看好的 {n} 檔{which}今天都沒有合用的認售權證；另外列 {} 檔買得到的當參考", puts.len())
                }
                (n, true, _) if can == 0 => format!("{name}的 {n} 檔{which}今天都沒有合用的{kind}權證"),
                (n, true, _) => format!("{name}的 {n} 檔{which}裡，{can} 檔有合用的{kind}權證：{day}開盤買，{} 左右賣，要{way}得夠多才賺", plan::md(p.weeks)),
                (n, false, true) => format!("看好的 {n} 檔{which}：要買就從這裡買，{day}開盤買，放一個月左右"),
                (n, false, false) => format!("不看好的 {n} 檔{which}：先不要買；手上有的，照名單是賣掉"),
            }
        };
        let mut r = BrainReply::new("list", format!("{}。", sides.clone().map(head).collect::<Vec<_>>().join("；"))).section(lines("", p.first(plan::now())));
        for (good, v) in sides {
            r = self.side_of_list(r, p, good, v, legs, limit >= 10 && lights.is_empty());
        }
        if !puts.is_empty() {
            let s = puts.iter().fold(Section::new(format!("想靠下跌賺的參考：另外 {} 檔買得到認售權證的", puts.len())), |s, (id, x)| {
                s.fact(format!("{} {id} {}", plan::place(p, x, false), x.name), one(p, x, false, true), "")
            });
            r = r.section(s.line("這幾檔名次也在後面，但不在不看好名單上；換成這幾檔沒有檢驗過，只當參考。"));
        }
        let how = format!("核心 AI 每天把 {} 檔股票互相比，由最看好排到最不看好：前 10 名是看好，最後 10 名是不看好。", p.ranked);
        let other = match side {
            Some("看多") => "不看好的認售權證",
            _ => "看好的認購權證",
        };
        let first = if side == Some("看空") { &down } else { &up };
        let mut r = r
            .section(lines("有多少把握", [if legs { plan::legs_and_stocks(p) } else { p.sure.clone() }]))
            .section(lines("怎麼挑的", [how]))
            .suggest(&[ASK_TODAY])
            .suggest(&first.first().map(|(id, _)| format!("{id} 怎麼樣")).into_iter().collect::<Vec<_>>())
            .suggest(&[other, "核心 AI 的名單是什麼意思"])
            .uses(SLOT_LIGHT, true)
            .uses(SLOT_WARRANT, true)
            .uses(SLOT_DAYS, day_count(q).is_none_or(|n| n == crate::warrantjob::H));
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }

    /// 名單的一邊：每一檔、續看的、今天離開的、沒有合用權證的為什麼
    fn side_of_list(&self, mut r: BrainReply, p: &Plan, good: bool, v: &[(String, &plan::Stock)], legs: bool, whole: bool) -> BrainReply {
        let kind = if good { "認購" } else { "認售" };
        let title = match (good, legs) {
            (true, false) => "看好的：要買就從這裡買",
            (false, false) => "不看好的：先不要買，手上有的照名單是賣掉",
            (true, true) => "股價漲才會賺：買認購",
            (false, true) => "股價跌才會賺：買認售",
        };
        let shown = v.iter().filter(|(_, s)| !legs || leg(s, good).is_some());
        r = r.section(shown.fold(Section::new(title), |sec, (id, s)| sec.fact(format!("{} {id} {}", plan::place(p, s, good), s.name), one(p, s, good, legs), "")));
        if whole && !legs {
            let names = |ids: &[String]| -> String {
                ids.iter().filter_map(|id| p.stocks.get(id).map(|s| format!("{id} {}（{}）", s.name, plan::place(p, s, good)))).collect::<Vec<_>>().join("、")
            };
            let kept = names(if good { &p.up_kept } else { &p.down_kept });
            let gone: Vec<String> = p.stocks.iter().filter(|(_, s)| good && s.left == Some(p.as_of)).map(|(id, _)| id.clone()).collect();
            r = r.section(lines(if good { "以前照名單買的" } else { "" }, [
                if kept.is_empty() { String::new() } else if good { format!("{kept}：還在前 20 名，先留著；還沒買的不用追。") } else { format!("{kept}：進過這份名單，也還先不要買。") },
                if gone.is_empty() { String::new() } else { format!("{}：掉出前 20 名了，{}開盤賣掉。", names(&gone), plan::weekday(p.day)) },
            ]));
        }
        // 沒有合用權證的：原因一樣的寫在一起
        let mut why: Vec<(&str, Vec<String>)> = Vec::new();
        for (id, s) in v.iter().filter(|(_, s)| leg(s, good).is_none()) {
            let w = if good { &s.no_call } else { &s.no_put }.as_deref().unwrap_or("今天的資料裡沒有");
            let name = format!("{id} {}", s.name);
            match why.iter_mut().find(|x| x.0 == w) {
                Some(x) => x.1.push(name),
                None => why.push((w, vec![name])),
            }
        }
        r.section(lines(&format!("為什麼沒有{kind}權證"), why.into_iter().map(|(w, names)| format!("{}：{w}。", names.join("、")))))
    }

    /// 大盤的回答最前面：所以怎麼做
    pub(super) fn market_act(&self) -> Section {
        let Some(p) = &self.plan else { return Section::new("") };
        lines("所以怎麼做", plan::market(p).into_iter().chain([format!("想知道買哪幾檔、賣哪幾檔，問「{ASK_TODAY}」。")]))
    }

    /// 權證組合：同一檔股票的認購和認售一起買、張數配好（不押方向），划得來的機會高的在前
    pub(super) fn pairs(&self, top: &[Value], q: &str) -> BrainReply {
        let lights = lights_of(q);
        let shown = plan::pairs(top.iter().filter(|c| self.light_ok(c["stock_id"].as_str().unwrap_or(""), &lights)).take(top_n(q).unwrap_or(10)));
        let sell = self.plan.as_ref().map_or("放三個星期就賣".into(), |p| format!("放三個星期，{} 左右兩邊一起賣", plan::md(p.weeks)));
        let s = shown.iter().fold(Section::new(format!("認購和認售一起買，{sell}")), |s, p| {
            s.fact(format!("{} {}", p.id, p.name), format!("{}；{}{}", p.buy, p.odds, if p.good { "" } else { "，不建議" }), "")
        });
        let which = if lights.is_empty() { String::new() } else { format!("（只看{}的股票）", show_all(&lights)) };
        let mut r = BrainReply::new("list", format!("權證組合{which}：{}", plan::pairs_head(&shown)))
            .section(s)
            .section(lines("怎麼看", plan::PAIRS.map(str::to_string)))
            .suggest(&["不看好的認售權證", "看好的認購權證", "可行機率是什麼意思"])
            .uses(SLOT_LIGHT, true)
            .uses(SLOT_WARRANT, true)
            .uses(SLOT_DAYS, day_count(q).is_none_or(|n| n == crate::warrantjob::H));
        r.as_of = self.wt["as_of"].as_str().map(str::to_string);
        r.note = Some(plan::NOTE.into());
        r
    }

    fn late(&self, p: &Plan) -> Section {
        lines("", p.late(plan::now()))
    }

    /// 一檔股票照名單怎麼做，放在這檔的回答最前面。`warrants` 是問到權證時：哪一邊的（None 是兩邊）。沒有清單、沒有這檔是空的
    pub(super) fn how_to(&self, id: &str, warrants: Option<Option<&str>>) -> Vec<Section> {
        let Some(v) = self.plan.as_ref().and_then(|p| plan::view(p, id, plan::now())) else { return Vec::new() };
        let late = lines("", v.late.clone());
        match warrants {
            None => {
                let mut s = lines("照名單怎麼做", [v.act]);
                s.facts = rows("", &v.stock).facts;
                vec![late, s]
            }
            Some(side) => {
                let mut out = vec![late];
                if side != Some("看空") {
                    out.push(rows("看漲：買認購", &v.call));
                }
                if side != Some("看多") {
                    out.push(rows("看跌：買認售", &v.put));
                }
                out
            }
        }
    }

    /// 「台積電可以買嗎」「我買了愛普，要賣嗎」：第一句就說照名單怎麼做；手上已經有的，說留著還是賣
    pub(super) fn trade(&self, id: &str, name: &str, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        let v = plan::view(p, id, plan::now())?;
        let cut = has_any(q, &["停損", "停利", "加碼", "攤平"]);
        let mine = cut || has_any(q, HAVE) || has_any(q, &["留著", "抱"]) || (q.contains('賣') && !q.contains('買'));
        let act = if mine { plan::own(p, id) } else { None }.unwrap_or(v.act);
        let mut r = BrainReply::new("stock", format!("{id} {name}：{act}"))
            .section(lines("", v.late.clone()))
            .section(lines("", cut.then(|| "不用另外設停損、停利，也不用加碼攤平：以前試過跌多少就賣、漲多少就賣，都沒有比「掉出前 20 名才賣」好。".to_string())))
            .section(rows("現在和一個月後", &v.stock))
            .section(lines("有多少把握", [p.sure.clone()]))
            .suggest(&[format!("{name}的全部數字"), format!("{name}的權證")])
            .suggest(&[ASK_TODAY, ASK_MONEY]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reads_amounts_but_not_shares_or_names() {
        for (q, want) in [
            ("我有 10 萬元怎麼買", Some(100_000.0)),
            ("10萬可以買什麼", Some(100_000.0)),
            ("拿 5,000 元買權證", Some(5_000.0)),
            ("三十萬怎麼操作", Some(300_000.0)),
            ("兩千塊買權證", Some(2_000.0)),
            ("3千元", Some(3_000.0)),
            ("1.5億", Some(150_000_000.0)),
            ("我有 100000 怎麼買", Some(100_000.0)),
            ("我有 10000 股台積電", None),
            ("成交量 100000 怎麼看", None),
            ("拿 720500 買股票", Some(720_500.0)),
            ("6187 萬潤要賣嗎", None),
            ("成交 2 萬張", None),
            ("2330 要買嗎", None),
            ("前 10 檔", None),
        ] {
            assert_eq!(money_of(&normalize(q)), want, "{q}");
        }
        for (q, want) in [("10 萬買 3 檔", 3), ("買五檔", 5), ("買 10 檔", 10), ("怎麼買", 0), ("這檔怎麼買", 0), ("權證要買哪一檔", 0), ("每一檔買多少", 0)] {
            assert_eq!(count_of(q), want, "{q}");
        }
    }

    #[test]
    fn knows_when_it_is_asked_what_to_do_today() {
        for q in ["今天可以怎麼做", "怎麼操作", "明天要買什麼股票", "我有 10 萬元怎麼買", "現在該怎麼辦", "拿 5000 元買權證", "今天要做的事", "可以買哪幾檔"] {
            assert!(asks_today(&normalize(q)), "{q}");
        }
        for q in ["燈號怎麼做的", "可以買比特幣嗎", "現在可以買房嗎", "做多名單", "大盤會漲嗎", "書裡怎麼說本益比"] {
            assert!(!asks_today(&normalize(q)), "{q}");
        }
        assert!(asks_trade("台積電可以買嗎") && asks_trade("6187 要不要停損"));
        assert!(!asks_trade("台積電外資買超多少") && !asks_trade("2454 賣權") && !asks_trade("台積電會漲嗎"));
    }

    pub(in crate::brain) fn brain() -> Brain {
        let v = || Value::Null;
        let st = json!({"as_of": "2027-03-05", "stocks": [
            {"stock_id": "2330", "name": "台積電", "light": "紅", "prob": {"up": 0.61, "up_label": "有歷史驗證"}, "position": {}},
            {"stock_id": "2317", "name": "鴻海", "light": "綠", "prob": {"up": 0.44, "up_label": "有歷史驗證"}, "position": {}}]});
        let mut b = Brain::from_parts(Knowledge::default(), st, v(), v(), v(), v(), v(), v(), v(), v());
        let mut p = crate::plan::tests::sample();
        // 示範的清單裡，A1 換成台積電（看好第 1 名）、B1 換成鴻海（不看好）
        for (from, to) in [("A1", "2330"), ("B1", "2317")] {
            let s = p.stocks.remove(from).unwrap();
            p.stocks.insert(to.into(), s);
            for v in [&mut p.up, &mut p.down] {
                v.iter_mut().filter(|x| *x == from).for_each(|x| *x = to.into());
            }
        }
        b.plan = Some(p);
        b
    }

    pub(in crate::brain) fn text(r: &BrainReply) -> String {
        let s = r.sections.iter().flat_map(|s| std::iter::once(s.title.clone()).chain(s.facts.iter().map(|f| format!("{}：{}", f.label, f.value))).chain(s.lines.clone()));
        std::iter::once(r.headline.clone()).chain(s).collect::<Vec<_>>().join("\n")
    }

    /// 名單：每一檔一句話、續看的留著、離開的賣掉、沒有權證的說為什麼；問權證時寫漲到多少才賺。沒有同一天的單子時照原本的寫法
    #[test]
    fn lists_say_what_to_do_with_each_stock() {
        let mut b = brain();
        let of = |b: &Brain, q: &str| {
            let r = b.ask(q, &BrainCtx::default());
            assert_eq!(r.kind, "list", "{q}：{}", r.headline);
            text(&r)
        };
        b.wt = json!({"as_of": "2027-03-05", "horizon": 15, "directional": {"rule": RULE, "top": [{"stock_id": "2330", "stock_name": "A1公司", "side": "看多", "rank": 1}]}});
        let t = of(&b, "做多名單");
        for want in [
            "看好的 3 檔：要買就從這裡買，3/8（一）開盤買，放一個月左右。",
            "第 1 名 2330 A1公司：100 元；一個月後 61% 會漲、39% 會跌；認購權證 C1 C1權證，1 張 1,020 元",
            "第 2 名 A2 A2公司：200 元；一個月後 61% 會漲、39% 會跌；沒有合用的認購權證",
            "K1 K1公司（第 12 名）：還在前 20 名，先留著；還沒買的不用追。",
            "L1 L1公司（第 22 名）：掉出前 20 名了，3/8（一）開盤賣掉。",
            "以前（2016–2026 年）照這樣挑",
        ] {
            assert!(t.contains(want), "沒有「{want}」：\n{t}");
        }
        assert!(!t.contains("可行機率") && !t.contains("不看好的 2 檔"), "{t}");
        let t = of(&b, "看好的認購權證");
        assert!(t.starts_with("看好的 3 檔裡，1 檔有合用的認購權證：3/8（一）開盤買，3/26 左右賣，要漲得夠多才賺。"), "{t}");
        assert!(t.contains("第 1 名 2330 A1公司：C1 C1權證，1 張 1,020 元；3/26 時股價要在 ") && t.contains("36% 會賺、64% 會賠") && !t.contains("先留著"), "{t}");
        assert!(t.contains("A2 A2公司、A3 A3公司：市場上沒有這檔的權證。"), "原因一樣的寫在一起：{t}");
        let t = of(&b, "做空名單");
        assert!(t.starts_with("不看好的 2 檔：先不要買；手上有的，照名單是賣掉。") && t.contains("倒數第 1 名 2317 B1公司：50 元；一個月後 44% 會漲、56% 會跌；沒有合用的認售權證"), "{t}");
        assert!(t.contains("想靠下跌賺的參考：另外 1 檔買得到認售權證的") && t.contains("倒數第 6 名 M2 M2公司：P2 P2權證") && t.contains("沒有檢驗過，只當參考"), "{t}");
        assert!(of(&b, "不看好的認售權證").starts_with("不看好的 2 檔今天都沒有合用的認售權證；另外列 1 檔買得到的當參考。"));
        let t = of(&b, "今天的做多做空名單");
        assert!(t.contains("看好的 3 檔：") && t.contains("；不看好的 2 檔：先不要買") && !t.contains("想靠下跌賺的參考"), "{t}");
        assert!(of(&b, "紅燈的做多名單").starts_with("看好的 1 檔（只看紅）："), "{}", of(&b, "紅燈的做多名單"));
        // 名單比單子新（那一步失敗了）：不拿舊的單子回答
        b.wt["as_of"] = json!("2027-03-08");
        assert!(b.listed(Some("看多"), "做多名單").is_none());
    }

    #[test]
    fn answers_with_the_same_list_as_the_page() {
        let b = brain();
        let ask = |q: &str| b.ask(q, &BrainCtx::default());
        let r = ask("我有 10 萬元怎麼買");
        assert_eq!(r.kind, "todo");
        let page = plan::todo(b.plan.as_ref().unwrap(), &Ask { money: 100_000.0, ..Ask::default() }, plan::now());
        assert_eq!(r.headline, page.head);
        let buy = r.sections.iter().find(|s| s.title == "要買的").unwrap();
        assert_eq!((buy.facts[0].label.as_str(), buy.facts[0].value.as_str()), ("買 133 股 2330 A1公司", "約 1.3 萬元"));
        assert_eq!(buy.facts.len(), page.buy.len());
        assert!(r.note.unwrap().contains("不是買賣建議"));
        // 沒有說金額：用示範的，並且說清楚
        assert!(ask("今天可以怎麼做").sections[0].lines.iter().any(|l| l.contains("先用 10 萬元示範")));
        // 權證：漲才賺、跌才賺
        assert!(ask("拿 5000 元買權證").headline.contains("買 1 檔權證"));
        assert!(ask("5000 元買認售權證").headline.contains("認售"));
        // 買不到的話改買哪一檔，和單子的細節同一句；沒有第二檔的不寫
        let fact = |b: &Brain| b.ask("拿 5000 元買權證", &BrainCtx::default()).sections.iter().find(|s| s.title == "要買的").unwrap().facts[0].value.clone();
        assert!(!fact(&b).contains("買不到"), "{}", fact(&b));
        let mut b2 = brain();
        let s = b2.plan.as_mut().unwrap().stocks.values_mut().find(|s| s.call.is_some()).unwrap();
        let next = plan::Leg { code: "C9".into(), name: "C9權證".into(), ..s.call.clone().unwrap() };
        s.call.as_mut().unwrap().next = Some(Box::new(next));
        assert!(fact(&b2).contains("；買不到的話，改買 C9 C9權證，1.12 元以下才買"), "{}", fact(&b2));
        // 一檔股票：要不要買賣，第一句就說怎麼做
        let r = ask("台積電可以買嗎");
        assert!(r.headline.starts_with("2330 台積電：在看好名單（第 1 名）。照名單做："), "{}", r.headline);
        assert_eq!(r.sections.iter().map(|s| s.title.as_str()).collect::<Vec<_>>(), ["現在和一個月後", "有多少把握"]);
        assert_eq!(ask("台積電怎麼樣").sections[0].title, "照名單怎麼做");
        assert!(ask("鴻海要賣嗎").headline.starts_with("2317 鴻海：照名單是先賣掉，或至少不要再加碼：在不看好名單（倒數第 1 名）"), "{}", ask("鴻海要賣嗎").headline);
        assert!(ask("我買了台積電怎麼辦").headline.starts_with("2330 台積電：先留著：在看好名單（第 1 名）。掉出前 20 名才賣"), "{}", ask("我買了台積電怎麼辦").headline);
        assert!(ask("台積電可以買嗎").headline.contains("開盤買，放一個月左右"), "{}", ask("台積電可以買嗎").headline);
        assert!(text(&ask("台積電停損設多少")).contains("不用另外設停損、停利"));
        // 手上好幾檔
        let r = ask("我有台積電和鴻海，要賣嗎");
        assert_eq!((r.kind.as_str(), r.sections.iter().map(|s| s.facts.len()).sum::<usize>()), ("todo", 2));
        // 問別的照舊
        assert_eq!(ask("台積電和鴻海比較").kind, "compare");
        assert!(!ask("台積電怎麼樣").headline.contains("照名單做"));
    }

    #[test]
    fn without_a_list_it_answers_as_before() {
        let mut b = brain();
        b.plan = None;
        assert_ne!(b.ask("我有 10 萬元怎麼買", &BrainCtx::default()).kind, "todo");
        assert_eq!(b.ask("台積電可以買嗎", &BrainCtx::default()).kind, "stock");
    }
}

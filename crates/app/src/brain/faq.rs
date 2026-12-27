//! AI 對話答操作的常見問題（使用者 2026-12-26：「讓人可以更直接的進行操作」「重新思考如何讓操作股票更簡單」）：
//! 「什麼時候賣」「要不要停損」「可以只買一檔嗎」「手續費要多少」……第一句就說怎麼做，再說為什麼。以前會答不會，或去書裡找一段不相干的話。
//!
//! 名單、日期、放幾成來自單子（[`crate::plan`]）。停損、等跌再買、只買幾檔這些數字是 2016–2026 年照名單買的歷史成績，
//! 都扣掉手續費和稅（docs/preregistration/list_exits.md）；沒有一種做法比單子的做法好，所以照單子的規則回答。

use super::how::{ASK_MONEY, ASK_TODAY, lines, money_of, rows};
use super::legs::ASK_CANNOT;
use super::*;
use crate::plan::{self, Ask};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Topic {
    Broker,
    Weekend,
    LimitUp,
    LimitDown,
    CallOrPut,
    LegStuck,
    LegLoss,
    LegLastDay,
    LegSell,
    Market,
    StopLoss,
    TakeProfit,
    Falling,
    WaitForDip,
    OpenOrClose,
    PriceToEnter,
    AllAtOnce,
    Late,
    EachStock,
    HowMany,
    ListChanges,
    Loss,
    Fees,
    Profit,
    Beginner,
    WhenReady,
    SellWhat,
    OddLots,
    Borrow,
    SellWhen,
}

const TRADING: &[&str] = &["買", "賣", "下單", "交易", "開盤", "開市", "操作"];
const LEGS: &[&str] = &["權證", "認購", "認售"];

/// （哪一題、每一組都要有其中一個字、有這些字就不是）。問題先去掉空白；由上往下，第一個合的
const TOPICS: &[(Topic, &[&[&str]], &[&str])] = &[
    (Topic::Broker, &[&["券商", "哪一家App", "哪家App", "什麼App", "哪個App", "哪個APP", "什麼APP"], &["哪一家", "哪家", "哪個", "推薦", "比較好", "怎麼選", "怎麼挑", "什麼APP", "什麼App"]], &["股票", "類股"]),
    (Topic::Weekend, &[&["週末", "星期六", "星期日", "星期天", "禮拜六", "禮拜日", "禮拜天", "假日", "休市"], TRADING], &[]),
    (Topic::LimitUp, &[&["漲停"], &["買"]], &[]),
    (Topic::CallOrPut, &[&["認購"], &["認售"], &["差", "不同", "不一樣", "哪個", "哪一種", "分別", "怎麼分", "意思"]], &[]),
    (Topic::LegStuck, &[LEGS, &["賣不掉", "賣不出", "賣不了", "沒有買價", "沒有人買", "沒人買"]], &[]),
    (Topic::LimitDown, &[&["跌停", "賣不掉", "賣不出"], &["賣"]], &[]),
    (Topic::LegLoss, &[LEGS, &["賠光", "歸零", "最多賠", "賠多少", "會賠", "風險", "血本無歸", "變壁紙"]], &[]),
    (Topic::LegLastDay, &[LEGS, &["到期", "最後一天", "最後交易日", "放到底", "放著不管", "長期"]], &["名單", "檔"]),
    (Topic::LegSell, &[LEGS, &["什麼時候賣", "何時賣", "幾時賣", "放多久", "抱多久", "放幾天", "要賣", "該賣", "怎麼賣", "停損", "停利"]], &["名單", "檔"]),
    (
        Topic::Market,
        &[
            &["大盤", "台股", "行情", "市場", "股市", "加權"],
            &["還要買", "還能買", "還可以買", "要買", "要不要買", "可以買", "適合買", "該買", "要賣", "該賣", "進場", "出場", "怎麼操作", "怎麼做", "怎麼辦"],
        ],
        &["ETF"],
    ),
    (
        Topic::StopLoss,
        &[&["停損", "止損", "攤平", "加碼", "套牢", "虧了", "虧損", "虧錢", "虧很多", "一直跌", "跌了怎麼辦", "跌了要", "跌了就", "跌了還", "跌很多", "賠錢怎麼辦", "賠了怎麼辦", "賠錢要", "賠了要"]],
        &["可以買什麼", "賺"],
    ),
    (Topic::TakeProfit, &[&["停利", "止盈", "漲多了", "漲很多", "漲了要", "漲了就", "賺了要", "賺了就", "先賣一半", "獲利了結", "落袋"]], &[]),
    (Topic::TakeProfit, &[&["賺了", "賺到", "漲了"], &["要賣", "該賣", "賣嗎", "賣掉嗎", "先賣"]], LEGS),
    (Topic::Falling, &[&["放空"]], &["名單", "檔"]),
    (Topic::Falling, &[&["看跌", "看空", "下跌", "會跌", "跌了", "跌的時候"], &["賺", "買什麼", "怎麼買"]], &["名單", "檔", "名", "機會"]),
    (
        Topic::WaitForDip,
        &[&["等跌", "跌一點", "等拉回", "等回檔", "拉回再買", "回檔再買", "便宜一點", "買點", "可以進場", "進場時機", "時候進場", "時候買", "適合進場", "追高", "會不會太晚", "會不會太貴"]],
        &[],
    ),
    (Topic::OpenOrClose, &[&["開盤", "收盤", "幾點", "什麼時間"], &["買", "下單"], &["還是", "幾點", "什麼時間", "比較好"]], &[]),
    (Topic::PriceToEnter, &[&["市價", "限價", "掛多少", "掛什麼價", "用什麼價", "填多少", "填什麼價", "價格怎麼填"]], &[]),
    (Topic::AllAtOnce, &[&["分批", "一次買完", "分次", "分幾次", "慢慢買"]], &[]),
    (Topic::Late, &[&["晚一天", "晚幾天", "忘了買", "忘記買", "沒買到", "錯過", "來不及買", "隔天再買", "昨天沒買"]], LEGS),
    (Topic::EachStock, &[&["一檔", "每檔"], &["買多少", "多少錢", "放多少", "怎麼分", "買幾張", "買幾股"]], LEGS),
    (
        Topic::HowMany,
        &[&["只買一檔", "只買1檔", "買一檔", "只買幾檔", "買幾檔", "10檔都", "10檔全", "都要買嗎", "都要買嘛", "要買10檔", "為什麼10檔", "為什麼是10檔", "集中買", "少買幾檔", "分散風險", "要分散", "怎麼分散", "分散投資"]],
        LEGS,
    ),
    (
        Topic::ListChanges,
        &[&["名單", "單子", "清單"], &["換了", "換嗎", "不見", "變了", "不在", "掉出", "離開", "每天換", "跟著換", "消失", "沒有了"]],
        &["名單上嗎", "在名單嗎"],
    ),
    (Topic::Loss, &[&["最多會賠", "最多賠", "賠多少", "會賠光", "賠光", "風險多大", "風險大嗎", "風險大不大"]], &[]),
    (Topic::Fees, &[&["手續費", "證交稅", "交易稅", "交易成本", "買賣成本", "繳多少稅", "要繳稅", "扣多少稅"]], &[]),
    (Topic::Profit, &[&["會賺嗎", "會賺錢嗎", "會不會賺", "賺多少", "可以賺", "能賺", "穩賺", "一定會漲", "保證會", "真的會賺"]], &[]),
    (Topic::Beginner, &[&["開戶", "證券戶", "入門", "新手", "第一次買", "怎麼開始", "哪裡開始", "哪開始", "不會買", "沒買過", "沒有買過", "剛開始買"]], &[]),
    (Topic::WhenReady, &[&["什麼時候", "幾點", "何時", "多久"], &["更新", "出來", "新的單子", "新單子", "新名單", "新的名單"]], &["重訓", "訓練"]),
    (Topic::SellWhat, &[&["今天要賣", "要賣什麼", "要賣哪", "該賣哪", "今天賣什麼", "該賣什麼", "哪些要賣"]], LEGS),
    (Topic::OddLots, &[&["零股", "不夠買", "買不起", "一張太貴", "錢不夠"]], LEGS),
    (Topic::Borrow, &[&["融資", "借錢", "貸款", "信貸"], &["買", "投資", "操作"]], &["融資買", "買超"]),
    (
        Topic::SellWhen,
        &[&[
            "什麼時候賣", "什麼時候要賣", "什麼時候該賣", "何時賣", "幾時賣", "多久賣", "放多久", "抱多久", "持有多久", "放幾天", "放幾個月", "時候出場", "買了以後", "買了之後", "買完", "長期持有", "長抱",
        ]],
        &[],
    ),
];

fn topic(q: &str) -> Option<Topic> {
    let bare: String = q.split_whitespace().collect();
    // 問名詞的意思歸名詞解釋、書庫；說了金額的歸單子；房子、外幣、期貨不歸這裡
    let t = TOPICS.iter().find(|(_, all, not)| all.iter().all(|any| has_any(&bare, any)) && !has_any(&bare, not))?.0;
    let other = has_any(&bare, &["房", "黃金", "比特幣", "加密", "美股", "外幣", "美金", "日圓", "保險"]);
    (!other && (t == Topic::CallOrPut || !has_any(&bare, MEANING_WORDS)) && (money_of(q).is_none() || t == Topic::Fees)).then_some(t)
}

impl Brain {
    /// 操作的常見問題。不是問這個，或還沒有單子是 None
    pub(super) fn faq(&self, q: &str) -> Option<BrainReply> {
        let p = self.plan.as_ref()?;
        let t = topic(q)?;
        let legs = has_any(q, LEGS);
        let (day, weeks) = (plan::weekday(p.day), plan::md(p.weeks));
        let share = p.share.filter(|s| *s < 0.995).map(|s| (s * 100.0).round());
        let mut table = Section::new("");
        let (head, why): (String, Vec<String>) = match t {
            Topic::SellWhen => (
                "掉出前 20 名才賣，通常放一個月左右。".into(),
                vec![
                    "不用自己算日子：買到以後在「今日重點」的單子上打勾，每個交易日晚上看一次；寫「賣掉」才賣，隔天開盤賣，沒寫就不用動。".into(),
                    "放多久差不多：以前放兩個星期、一個月、兩個月、三個月，扣掉手續費和稅，每個月多賺的沒有明顯的差別。".into(),
                ],
            ),
            Topic::LegSell => (
                format!("放三個星期就賣，賺賠都賣（下一個開盤日買的，{weeks} 左右賣）。"),
                vec![
                    "權證放越久越不值錢：股價沒動，它也會慢慢變便宜，所以不要一直放著等。".into(),
                    "賣的時候，價格填 App 上現在的買價（別人願意出的價錢），就很容易賣掉。".into(),
                    "停損、停利好不好，權證沒有以前的報價可以檢驗，不知道。最多就是賠光買的錢，所以一開始只放賠光也沒關係的錢。".into(),
                ],
            ),
            Topic::StopLoss if legs => return None,
            Topic::StopLoss => (
                "不用停損，也不用加碼攤平：還在前 20 名就留著，掉出前 20 名才賣。".into(),
                vec![
                    "以前試過：跌 7%、10%、15% 或 20% 就賣，平均一次都少賺 0.1～0.3%，沒有一種比不停損好。只有跌 7% 就賣的，最慘的時候賠得少一點（最慘的一成平均賠 11%，不停損賠 13%）。".into(),
                    format!(
                        "跌了不奇怪：照名單買、放一個月，100 檔裡大約 43 檔是賠的。想少賠一點，有用的是一開始少放一點錢{}，不是停損。",
                        share.map_or(String::new(), |s| format!("（現在股票只放 {s}%）"))
                    ),
                ],
            ),
            Topic::TakeProfit => (
                "不用先賣：漲多了，只要還在前 20 名就留著；掉出前 20 名才賣。".into(),
                vec!["以前試過：漲 10%、20% 或 30% 就先賣，平均一次賺的和不先賣差不多，沒有比較好。".into()],
            ),
            Topic::WaitForDip => (
                format!("不用等：照名單是下一個開盤日（{day}）開盤就買。"),
                [
                    "以前試過掛低 3%、等一個星期：10 次只有不到 3 次買得到，平均一次只賺 0.6%（沒買到的算 0）；開盤就買的平均賺 1.8%。錯過的常常就是往上漲的那些。".to_string(),
                    plan::market(p).join(""),
                ]
                .into(),
            ),
            Topic::OpenOrClose => (
                "開盤買、收盤買差不多；單子寫開盤，是因為比較好記。".into(),
                vec![
                    "以前試過：隔天開盤買和隔天收盤買，平均一次都賺 1.8%。".into(),
                    "股市早上 9:00 開盤、下午 1:30 收盤；零股 9:00 可以開始下單，9:10 才開始成交。".into(),
                ],
            ),
            Topic::PriceToEnter => (
                "自己填價格（限價）：買的時候填 App 上現在的賣價，賣的時候填現在的買價，就很容易成交。".into(),
                vec!["零股只能填價格，不能用市價。".into(), "權證一定要填價格，而且不要超過單子寫的上限：用市價可能會買得很貴。".into()],
            ),
            Topic::AllAtOnce => (
                "一次買完就好，不用分批。".into(),
                vec![
                    "以前試過：一半先買、一半晚一個星期再買，平均一次少賺 0.4%，因為晚買的那一半少放了一個星期。".into(),
                    "怕買在高點的話，有用的是少放一點錢（單子已經照大盤震得大不大算好放幾成），不是分批。".into(),
                ],
            ),
            Topic::Late => (
                "可以，晚一天買差不多。先看最新的單子：還在前 10 名才買。".into(),
                vec![
                    "以前試過：準時買平均一次賺 1.8%，晚一天也是 1.8%，晚一個星期 1.6%，沒有明顯的差別。".into(),
                    "單子每個交易日晚上會換新的：原本那檔不在前 10 名了，就改買新的那幾檔。".into(),
                ],
            ),
            Topic::EachStock => {
                let each = 100_000.0 * p.share.unwrap_or(1.0).min(1.0) / 10.0;
                let part = share.map_or("全部拿去買".into(), |s| format!("今天股票放 {s}%，是 {}", plan::yuan(each * 10.0)));
                (
                    "每一檔一樣多錢：打算買股票的錢，分成 10 份。".into(),
                    vec![format!("例如你有 10 萬元：{part}，分成 10 檔，每檔約 {}（買零股）。", plan::yuan(each)), format!("直接問「{ASK_MONEY}」，會算好每一檔買幾股。")],
                )
            }
            Topic::HowMany => {
                table = Section::new("以前照名單買、放一個月（扣掉手續費和稅）");
                for (who, gain, lost, worst) in [("只買第 1 名", 2.6, 42, 11), ("前 3 名", 2.1, 37, 9), ("前 5 名", 1.9, 37, 9), ("10 檔都買", 1.8, 33, 9)] {
                    table = table.fact(who, format!("平均賺 {gain}%；100 次裡 {} 次賺、{lost} 次賠；最慘的一成平均賠 {worst}%", 100 - lost), VERIFIED);
                }
                (
                    "檢驗過的做法是 10 檔一樣多錢。錢少或嫌麻煩，買 3～5 檔也可以，只是賠錢的次數會多一點。".into(),
                    vec!["檔數越少，運氣的成分越大：只買第 1 名平均賺得最多，但賠錢的次數也最多。".into()],
                )
            }
            Topic::ListChanges => {
                let names = |ids: Vec<&String>| ids.into_iter().filter_map(|id| p.stocks.get(id).map(|s| format!("{id} {}", s.name))).collect::<Vec<_>>().join("、");
                let gone = names(p.stocks.iter().filter(|(_, s)| s.left == Some(p.as_of)).map(|(id, _)| id).collect());
                let kept = names(p.up_kept.iter().collect());
                (
                    "不用每天跟著換：買了的，還在前 20 名就留著；掉出前 20 名才賣。".into(),
                    vec![
                        if kept.is_empty() { String::new() } else { format!("掉到第 11～20 名、可以留著的：{kept}。") },
                        if gone.is_empty() { "今天沒有掉出前 20 名的。".into() } else { format!("今天掉出前 20 名的：{gone}；照名單買的，{day}開盤賣。") },
                        "每次都換成最新的 10 檔，多賺的幾乎都會被手續費和稅吃掉（以前試過）。".into(),
                    ],
                )
            }
            Topic::Loss => {
                let t = plan::todo(p, &Ask { money: 100_000.0, ..Ask::default() }, plan::now());
                (
                    "會賠。買股票最多賠光買的錢；照名單 10 檔一起買，以前最慘的一成，一個月平均賠 9%。".into(),
                    vec![
                        t.risk.map_or(String::new(), |r| format!("例如拿 10 萬元照今天的單子買：{} {r}", t.head)),
                        "用融資、借來的錢買，賠的會更多；買權證，最多賠光買權證的錢。".into(),
                    ],
                )
            }
            Topic::LegLoss => ("會，最多賠光買權證的錢，不會再多。".into(), vec!["所以只拿賠光也沒關係的錢來買。".into(), p.legs_sure.clone()]),
            Topic::LegLastDay => (
                "不要放到最後一天：放三個星期就賣。".into(),
                vec![
                    "權證越接近最後一天越不值錢。到了最後一天，認購的股價沒有高過履約價、認售的股價沒有低過履約價，就變成 0 元。".into(),
                    "名單上的權證都挑離最後一天還有 40 天以上的，放三個星期還來得及賣。".into(),
                ],
            ),
            Topic::LegStuck => (
                "看 App 上有沒有買價：有，就填買價賣掉；沒有，就隔天再賣。".into(),
                vec!["股票漲停、跌停，或券商暫時沒有掛價的時候，會沒有買價。".into(), "越接近最後一天越難賣，所以放三個星期就賣，不要放到最後。".into()],
            ),
            Topic::CallOrPut => (
                "認購：股價漲才會賺。認售：股價跌才會賺。".into(),
                vec![
                    "兩種都是花小錢買，最多賠光買的錢；漲跌比股票大很多，而且放越久越不值錢。".into(),
                    "名單上看好的股票看認購，不看好的看認售。".into(),
                ],
            ),
            Topic::Falling => {
                let puts: Vec<_> = p.down.iter().chain(&p.puts).filter_map(|id| Some((id, p.stocks.get(id)?))).filter_map(|(id, s)| Some((id, s, s.put.as_ref()?))).take(5).collect();
                table = rows("買得到認售權證的（名次在最後面的先列）", &puts.iter().map(|(id, s, l)| (format!("{} {id} {}", plan::place(p, s, false), s.name), plan::leg_line(p, l, s.price))).collect::<Vec<_>>());
                (
                    "想靠下跌賺，這裡的做法是買認售權證：股價跌才會賺，最多賠光買的錢。".into(),
                    vec!["放空股票、放空期貨不一樣：股價漲多少就賠多少，賠的沒有上限，還要準備保證金。這個系統沒有放空的單子。".into()],
                )
            }
            Topic::Market => {
                let mut v = plan::market(p);
                (v.remove(0), v.into_iter().chain([format!("要買哪幾檔照名單，問「{ASK_TODAY}」；想看大盤漲跌的機會，問「大盤現在怎樣」。")]).collect())
            }
            Topic::Fees => (
                "股票買賣一次約 0.6%，權證約 0.4%（照牌價算，券商有打折會少一點）。".into(),
                vec![
                    "股票：買、賣的手續費各 0.1425%，賣的時候再加證交稅 0.3%。買 1 萬元、一樣的價錢賣掉，大約付 59 元。".into(),
                    "權證：手續費一樣，賣的時候證交稅 0.1%。買 1 萬元、一樣的價錢賣掉，大約付 39 元。".into(),
                    "每一筆還有最低手續費（看你的券商）：每檔買太少，手續費會吃掉不少。".into(),
                ],
            ),
            Topic::Profit if legs => ("現在不能說買權證會賺。".into(), vec![plan::legs_and_stocks(p)]),
            Topic::Profit => (
                "不保證會賺。以前照名單買、放一個月，100 檔裡大約 57 檔賺、43 檔賠；扣掉手續費和稅，平均一次賺 1.8%。".into(),
                vec![plan::LONG.into(), plan::FUND.into(), p.sure.clone()],
            ),
            Topic::Broker => (
                "這裡沒有比較過券商，選之前先問三件事：手續費打幾折、一次最少收多少、能不能買零股和權證。".into(),
                vec![
                    "公定的手續費最多是成交金額的 0.1425%，買和賣各收一次，多數券商會打折。".into(),
                    "錢不多的時候，「一次最少收多少」比打幾折重要：買 3,000 元的零股，最少收 20 元就是 0.7%，最少收 1 元才划算。".into(),
                    "買賣權證，還要另外簽一張風險預告書，開戶的時候一起問。".into(),
                ],
            ),
            Topic::Beginner => (
                "四步：開證券戶、決定拿多少錢、照單子買、每個交易日晚上看一次要不要賣。".into(),
                vec![
                    "1. 開證券戶：找一家券商，自己在它的 App 或櫃台辦。".into(),
                    "2. 只拿賠了也不影響生活的錢。在「今日重點」最上面填金額，單子會算好買哪幾檔、各幾股。".into(),
                    "3. 開盤日早上在券商的 App 照單子買：不到 1 張的選「零股」，價格填現在的賣價。買到的在單子上打勾。".into(),
                    "4. 之後每個交易日晚上看一次：寫「賣掉」才賣，沒寫就不用動。".into(),
                    "權證比股票難，而且最多會賠光，可以先不看。".into(),
                ],
            ),
            Topic::WhenReady => (
                format!("交易日{}左右更新，隔天開盤以前看就好。", plan::READY),
                vec![format!("現在的單子是 {} 收盤以後算的，{day}用。星期六、星期日和休市的日子沒有新的。", plan::md(p.as_of))],
            ),
            Topic::Weekend => (
                format!("不行，股市星期六、星期日和國定假日不開。這張單子的開盤日是 {day}。"),
                vec!["單子可以先看好；開盤日早上 9:00 開始買賣。".into()],
            ),
            Topic::LimitUp => (
                "不用追：當天晚上看新的單子，還在前 10 名再買。".into(),
                vec!["很少遇到：以前照名單買，開盤就漲停、買不到的，一千次不到一次。".into()],
            ),
            Topic::LimitDown => (
                "先掛著賣；當天賣不掉，隔天開盤繼續賣。".into(),
                vec!["跌停的時候要有人想買才賣得掉，排隊等著賣的人多就輪不到。".into()],
            ),
            Topic::SellWhat => {
                let names = |ids: Vec<&String>| ids.into_iter().filter_map(|id| p.stocks.get(id).map(|s| format!("{id} {}", s.name))).collect::<Vec<_>>().join("、");
                let gone = names(p.stocks.iter().filter(|(_, s)| s.left == Some(p.as_of)).map(|(id, _)| id).collect());
                (
                    "要看你手上有什麼：把代號打給我，例如「我有 2330、6187，要賣嗎」。".into(),
                    vec![
                        if gone.is_empty() { "照名單買的：今天沒有掉出前 20 名的，都先留著。".into() } else { format!("照名單買的：{gone}今天掉出前 20 名，{day}開盤賣；其他先留著。") },
                        format!("手上有不看好名單上的（{}），照名單是先賣掉，或至少不要再買。", names(p.down.iter().collect())),
                    ],
                )
            }
            Topic::OddLots => (
                "可以買零股：不到 1 張（1,000 股）的都算，1 股也能買。".into(),
                vec![
                    "在券商的 App 選「零股」，輸入代號和股數，價格填現在的賣價。9:00 可以開始下單，9:10 才開始成交，到下午 1:30。".into(),
                    format!("直接問「{ASK_MONEY}」，會算好每一檔買幾股。"),
                ],
            ),
            Topic::Borrow => (
                "單子是照自己的錢算的，沒有算借錢的利息，也沒有檢驗過用借的。".into(),
                vec!["照名單買、放一個月，100 檔裡大約 43 檔是賠的。用借的買，賠的時候賠更多，錢和利息還是要還；融資跌太多，還會被券商強制賣掉。".into()],
            ),
        };
        let mut r = BrainReply::new("todo", head).section(lines("", p.late(plan::now()))).section(lines("為什麼", why)).section(table);
        r = r.suggest(if legs { &[ASK_CANNOT, "拿 5000 元買權證"] } else { &[ASK_MONEY, "什麼時候賣", "要不要停損"] }).suggest(&[ASK_TODAY]);
        r.as_of = Some(p.as_of.to_string());
        r.note = Some(plan::NOTE.into());
        Some(r)
    }
}

#[cfg(test)]
mod tests {
    use super::super::how::tests::{brain, text};
    use super::*;

    #[test]
    fn finds_what_is_asked() {
        for (t, qs) in [
            (Topic::Weekend, &["週末可以買嗎", "星期六可以下單嗎"][..]),
            (Topic::LimitUp, &["漲停買不到怎麼辦"]),
            (Topic::LimitDown, &["跌停賣不掉怎麼辦"]),
            (Topic::CallOrPut, &["認購和認售差在哪", "認購跟認售有什麼不同", "認購和認售是什麼意思"]),
            (Topic::LegStuck, &["權證賣不掉怎麼辦"]),
            (Topic::LegLoss, &["權證會賠光嗎", "買權證最多賠多少"]),
            (Topic::LegLastDay, &["權證可以放到到期嗎"]),
            (Topic::LegSell, &["權證什麼時候賣", "權證要停損嗎"]),
            (Topic::Market, &["大盤跌我還要買嗎", "現在大盤適合買股票嗎", "股市大跌怎麼辦"]),
            (Topic::StopLoss, &["要不要停損", "停損點設多少", "買了以後跌了怎麼辦", "跌了要加碼嗎", "套牢了怎麼辦", "停損有用嗎", "虧了 20% 怎麼辦"]),
            (Topic::TakeProfit, &["停利設多少", "漲多了要不要先賣一半", "賺了就要賣嗎", "賺了 30% 要賣嗎"]),
            (Topic::Falling, &["可以放空嗎", "怎麼放空", "看跌要買什麼", "股票跌了可以買什麼賺錢"]),
            (Topic::WaitForDip, &["要不要等跌一點再買", "現在是買點嗎", "現在可以進場嗎", "什麼時候買比較好", "現在買會不會太晚"]),
            (Topic::OpenOrClose, &["開盤買還是收盤買", "幾點買比較好"]),
            (Topic::PriceToEnter, &["用市價還是限價", "要掛多少"]),
            (Topic::AllAtOnce, &["要一次買完還是分批買"]),
            (Topic::Late, &["忘了買怎麼辦", "晚一天買可以嗎"]),
            (Topic::EachStock, &["一檔要買多少錢", "每檔買多少"]),
            (Topic::HowMany, &["要買幾檔比較好", "10 檔都要買嗎", "為什麼要買 10 檔", "名單上的股票可以只買一檔嗎", "要怎麼分散風險"]),
            (Topic::ListChanges, &["名單換了要跟著換嗎", "昨天名單上的今天不見了怎麼辦"]),
            (Topic::Loss, &["最多會賠多少", "會賠多少", "風險大嗎"]),
            (Topic::Fees, &["手續費要多少", "要繳多少稅"]),
            (Topic::Profit, &["照名單買會賺嗎", "照名單買可以賺多少", "買權證會賺嗎"]),
            (Topic::Beginner, &["我是新手怎麼開始", "要怎麼開戶"]),
            (Topic::Broker, &["哪一家券商比較好", "推薦哪個券商"]),
            (Topic::WhenReady, &["資料什麼時候更新", "今天的名單什麼時候出來"]),
            (Topic::SellWhat, &["今天要賣什麼", "要賣哪幾檔"]),
            (Topic::OddLots, &["可以買零股嗎", "零股怎麼買", "錢不夠買一張怎麼辦"]),
            (Topic::Borrow, &["可以借錢買股票嗎"]),
            (Topic::SellWhen, &["什麼時候賣", "買了之後要放多久", "股票要抱多久"]),
        ] {
            for q in qs {
                assert_eq!(topic(&normalize(q)), Some(t), "{q}");
            }
        }
        // 別的問題照舊
        for q in [
            "今天可以怎麼做", "我有 10 萬元怎麼買", "10 萬買 3 檔", "做空名單", "認售權證前 10 名", "15 天下跌前 10 名", "下跌機會最高的股票", "大盤現在怎樣", "大盤會跌嗎", "會大跌嗎", "系統健康嗎", "系統準不準",
            "停損是什麼意思", "權證是什麼", "續看是什麼意思", "可以買比特幣嗎", "權證組合", "綠燈的權證有哪些", "哪些股票會跌", "融資是什麼", "明天要買什麼股票", "權證怎麼買", "看好的認購權證",
        ] {
            assert_eq!(topic(&normalize(q)), None, "{q}");
        }
    }

    #[test]
    fn a_trading_question_needs_a_passage_about_investing() {
        assert!(about_investing("股價跌破月線的時候，投資人常常急著賣。") && about_investing("Buy the stock when the market is calm."));
        assert!(!about_investing("兩個人見面以前先想好要聊什麼，不要急著進場。") && !about_investing("The option key opens the menu."));
    }

    #[test]
    fn every_answer_starts_with_what_to_do() {
        let b = brain();
        let of = |q: &str| b.ask(q, &BrainCtx::default());
        let r = of("要不要停損");
        assert!(r.headline.starts_with("不用停損") && text(&r).contains("掉出前 20 名才賣"), "{}", text(&r));
        assert!(r.note.unwrap().contains("不是買賣建議"));
        assert!(text(&of("權證什麼時候賣")).starts_with("放三個星期就賣，賺賠都賣（下一個開盤日買的，3/26 左右賣）。"), "{}", text(&of("權證什麼時候賣")));
        assert!(text(&of("今天要賣什麼")).contains("L1 L1公司今天掉出前 20 名，3/8（一）開盤賣"), "{}", text(&of("今天要賣什麼")));
        assert!(text(&of("名單換了要跟著換嗎")).contains("可以留著的：K1 K1公司"), "{}", text(&of("名單換了要跟著換嗎")));
        assert!(text(&of("看跌要買什麼")).contains("倒數第 6 名 M2 M2公司：P2 P2權證"), "{}", text(&of("看跌要買什麼")));
        let t = text(&of("可以只買一檔嗎"));
        assert!(t.contains("只買第 1 名：平均賺 2.6%；100 次裡 58 次賺、42 次賠") && t.contains("10 檔都買：平均賺 1.8%；100 次裡 67 次賺、33 次賠"), "{t}");
        assert!(text(&of("一檔要買多少錢")).contains("例如你有 10 萬元："), "{}", text(&of("一檔要買多少錢")));
        assert!(of("週末可以買嗎").headline.contains("這張單子的開盤日是 3/8（一）"));
        // 準不準：第一句就說哪些準、哪些不準
        let t = text(&of("系統準不準"));
        assert!(t.starts_with("挑股票：以前的檢驗比隨便挑準。大盤會漲還是會跌：猜不準。上線以後的成績還在等答案。"), "{t}");
        assert!(t.contains("看好的 62% 會漲") && of("系統準不準").kind == "accuracy", "{t}");
        // 說了是哪一檔的，照那一檔回答；沒有單子的時候不回答
        assert!(of("台積電要停損嗎").headline.starts_with("2330 台積電"));
        let mut b = b;
        b.plan = None;
        assert!(b.faq("要不要停損").is_none());
    }
}

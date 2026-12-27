//! AI 對話答「系統自己」和「這裡沒有的做法」（使用者 2026-12-26「再優化」：拿 121 題一般人會問的來問，這些答不出來、或答得像說明書）：
//! 名單怎麼挑的、今天名單有什麼變化、賺了沒、去年照這樣做會賺多少、紅燈能不能買、ETF、當沖、期貨、存股、除權息、要準備多少錢、
//! 資料從哪裡來、你會不會幫我下單……第一句就回答，後面才說為什麼。
//!
//! 數字都從檔案讀，或照抄檢驗的結果並寫出處；這裡沒有檢驗過的做法，就照實說沒有。

use super::how::{ASK_MONEY, ASK_TODAY, lines};
use super::review::{Which, review};
use super::*;
use crate::plan::{self, Plan};
use chrono::{NaiveDateTime, Timelike};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Say {
    Hello,
    Thanks,
    Order,
    Notify,
    Sources,
    UpTo,
    NoToday,
    Robot,
    HowRanked,
    WhyTop,
    Generation,
    Smarter,
    ListNews,
    Earned,
    Years,
    RedLight,
    GreenLight,
    GrayLight,
    DayTrade,
    Futures,
    Options,
    EveryMonth,
    KeepForever,
    ExDay,
    Share,
    Savings,
    LittleMoney,
    WrongStock,
    Charts,
    LegOrStock,
    PickLeg,
    Review(Which),
}

const LEGS: &[&str] = &["權證", "認購", "認售"];
const DO: &[&str] = &["買", "賣", "怎麼辦", "怎麼做", "進場", "出場"];
const CAN: &[&str] = &["可以", "能", "嗎", "怎麼", "好不好", "玩", "如何", "要不要", "教我"];
const REAL: &[&str] = &["大盤", "台股", "加權", "指數"];
/// 問優點、缺點、計畫的時候，問的是這個系統（「存股的缺點」「當沖有什麼優點」不是）
const US: &[&str] = &["系統", "核心AI", "AI核心", "這個AI", "這個網站", "這個網頁", "預測", "名單", "單子", "模型", "你有什麼", "你的", "你最", "你哪裡", "你還有"];
const NOT_US: &[&str] = &["權證", "認購", "認售", "存股", "當沖", "ETF", "期貨", "選擇權", "定期定額", "基金", "技術分析", "技術指標", "融資", "融券", "書", "公司", "定存", "債"];

/// （哪一題、每一組都要有其中一個字、有這些字就不是）。問題先去掉空白；由上往下，第一個合的
const SAYS: &[(Say, &[&[&str]], &[&str])] = &[
    (Say::Review(Which::Both), &[&["優缺點", "優點和缺點", "優點與缺點", "優點跟缺點", "優點、缺點", "強項和弱項", "好處和壞處", "好處跟壞處"]], NOT_US),
    (Say::Review(Which::Plan), &[&["改善計畫", "改進計畫", "優化計畫", "最佳化計畫", "怎麼改善", "怎麼改進", "如何改善", "如何改進", "要改善", "要改進", "接下來要做什麼", "接下來會做", "下一步要做", "未來的計畫", "之後的計畫", "怎麼變更準", "怎麼變得更準", "怎樣會更準"]], NOT_US),
    (Say::Review(Which::Good), &[&["優點", "強項", "長處", "最準的是", "哪裡最準", "什麼最準", "哪個最準", "最厲害", "最可靠"], US], NOT_US),
    (Say::Review(Which::Weak), &[&["缺點", "弱點", "弱項", "短處", "哪裡不準", "什麼不準", "最不準", "不足的地方", "哪裡不好", "做不到什麼", "做不到的"], US], NOT_US),
    (Say::Review(Which::Works), &[&["可行性", "可行嗎", "可不可行", "行得通", "可行的機會"], &["系統", "名單", "單子", "照做", "這樣做", "這個做法", "買股票", "預測", "核心AI", "AI核心"]], NOT_US),
    (Say::Order, &[&["幫我下單", "幫我買", "幫我賣", "幫忙下單", "替我買", "替我下單", "代我", "自動下單", "自動交易", "自動買賣", "代客操作", "代操", "你會下單", "直接下單"]], &["買什麼", "買哪"]),
    (Say::Notify, &[&["通知我", "提醒我", "推播", "LINE通知", "發通知", "寄信給我", "主動告訴", "會通知", "會提醒"]], &[]),
    (Say::Sources, &[&["資料從哪", "資料來源", "資料是從哪", "資料哪裡來", "資料哪來", "資料怎麼來", "用什麼資料", "哪裡抓的", "哪裡的資料", "資料可靠"]], &[]),
    (Say::UpTo, &[&["資料到哪", "資料到什麼時候", "資料是哪一天", "哪一天的資料", "資料更新到", "更新到哪", "幾號的資料"]], &[]),
    (Say::NoToday, &[&["為什麼", "怎麼", "為何"], &["沒有今天", "還是昨天", "還沒更新", "沒有更新", "沒更新", "不是今天", "舊的資料"]], &[]),
    (Say::Robot, &[&["你"], &["CHATGPT", "GPT", "GEMINI", "CLAUDE", "真人", "機器人", "是AI", "什麼AI", "誰做的", "誰寫的", "誰開發"]], &["書"]),
    (Say::Generation, &[&["第幾代", "幾代", "換代", "哪一代", "第幾版"]], &["股市", "股票", "個股", "選股", "名單", "預測"]),
    (Say::Smarter, &[&["變聰明", "更聰明", "有進步", "進步了", "進步多少", "變準", "更準了", "有變好", "進化了嗎"]], &["變聰明的方法"]),
    (Say::Years, &[&["去年", "前年", "今年", "每年", "每一年", "歷年", "三年", "3年", "這幾年", "近幾年", "20"], &["賺", "表現", "報酬", "績效", "成績", "賠"]], &["會漲", "營收", "獲利", "配息", "元"]),
    (Say::Earned, &[&["紙上交易"]], &[]),
    (Say::Earned, &[&["系統", "名單", "單子", "你"], &["有賺", "賺錢了", "賺了嗎", "賺到", "現在賺", "目前賺", "實際賺", "賺多少", "績效"]], &["去年", "前年", "每年", "歷年", "會賺", "可以賺", "能賺", "以前", "過去"]),
    (Say::ListNews, &[&["名單", "單子", "清單"], &["變化", "新進", "新加入", "新增", "新的有", "多了哪", "少了哪", "換了哪", "離開的", "剔除", "不一樣"]], &["跟著換"]),
    (Say::WhyTop, &[&["為什麼", "為何"], &["前10名", "前十名", "排名前", "看好名單", "這10檔", "這十檔"], &["買", "選", "挑"]], LEGS),
    (Say::HowRanked, &[&["怎麼挑", "怎麼選", "怎麼排", "如何挑", "如何選", "怎麼判斷", "如何判斷", "怎麼決定", "怎麼算出", "怎麼來的", "怎麼產生"], &["名單", "單子", "核心AI", "AI核心", "股票", "看好", "選股", "排名"]], LEGS),
    (Say::GreenLight, &[&["綠燈", "綠色系", "深綠", "淺綠"], DO], &["名單", "檔", "哪些", "大盤", "為什麼", "名", "權證", "認購", "認售"]),
    (Say::RedLight, &[&["紅燈", "紅色系", "深紅", "淺紅"], DO], &["名單", "檔", "哪些", "大盤", "為什麼", "名", "權證", "認購", "認售"]),
    (Say::GrayLight, &[&["灰燈", "灰色的燈", "灰的"], DO], &["名單", "檔", "哪些", "大盤", "為什麼", "名", "權證", "認購", "認售"]),
    (Say::DayTrade, &[&["當沖", "隔日沖", "做短線", "極短線", "玩短線"], CAN], &["當沖比", "當沖率", "資料"]),
    (Say::Futures, &[&["期貨"], &["可以買", "可以玩", "可以做", "怎麼買", "怎麼玩", "怎麼做", "要不要", "玩嗎", "買嗎", "能買", "能玩", "教我", "好不好", "會賺"]], &["放空"]),
    (Say::Options, &[&["選擇權", "台指選"], &["可以買", "可以玩", "可以做", "怎麼買", "怎麼玩", "怎麼做", "要不要", "玩嗎", "買嗎", "能買", "能玩", "教我", "好不好", "會賺"]], &[]),
    (Say::EveryMonth, &[&["定期定額", "定期定股", "每個月買", "每月買", "每個月存", "每月存", "每個月投資", "每月投資", "每個月扣"]], &[]),
    (Say::EveryMonth, &[&["每個月", "每月"], &["元", "塊", "萬"], &["投資", "買", "怎麼"]], &["賺", "營收"]),
    (Say::KeepForever, &[&["存股", "領股息過", "靠股息", "領股利過"]], &[]),
    (Say::ExDay, &[&["除權息", "除息", "除權", "參加配息", "領股息", "領股利"], &["參加", "要不要", "前要", "前賣", "前買", "賣嗎", "買嗎", "可以買", "好嗎", "划算", "賺"]], &[]),
    (Say::Share, &[&["放幾成", "放多少成", "只放", "剩下的錢", "剩下的現金", "剩的錢", "其他的錢", "留多少現金", "現金要留", "留現金", "全部的錢", "所有的錢", "資金配置", "資金怎麼分"]], LEGS),
    (Say::Savings, &[&["退休金", "養老", "生活費", "學費", "房貸", "急用", "救命錢", "孩子的錢", "緊急預備"], &["買", "投資", "股票", "放"]], &[]),
    (Say::LittleMoney, &[&["多少錢才", "準備多少錢", "要多少錢", "多少錢開始", "多少錢可以開始", "最少要多少", "小資", "錢不多", "錢很少", "沒什麼錢", "沒有很多錢", "小額投資"]], LEGS),
    (Say::WrongStock, &[&["買錯", "後悔買", "選錯股"]], &[]),
    (Say::LegOrStock, &[LEGS, &["股票"], &["哪個", "哪一個", "哪一種", "比較好", "還是", "差別", "差在", "不同", "不一樣"]], &["名單"]),
    (Say::PickLeg, &[LEGS, &["怎麼挑", "怎麼選", "如何挑", "如何選", "挑選", "怎麼判斷"]], &["組合", "排名"]),
    (
        Say::Charts,
        &[
            &["RSI", "KD", "MACD", "布林", "K線", "均線", "月線", "季線", "年線", "黃金交叉", "死亡交叉", "技術分析", "技術指標", "線圖", "型態", "跌破", "突破", "威廉指標", "背離"],
            &["買", "賣", "看", "怎麼用", "多少", "教我", "學"],
        ],
        &["有用", "有效", "是什麼", "什麼是", "意思", "書"],
    ),
];

/// 每年年初把錢平均分成 10 份、照單子買賣、年底全部賣掉，和同一段時間直接放 0050（docs/preregistration/list_vs_0050.md，
/// `stock_range_300 follow`，2026-12-27）：（年、照單子幾 %、0050 幾 %），都扣掉手續費和稅。最後一年到 [`LAST_DAY`]
const YEARS: [(i32, f64, f64); 11] = [
    (2016, 32.9, 25.8),
    (2017, 37.4, 18.1),
    (2018, 8.4, -8.9),
    (2019, 52.0, 33.6),
    (2020, 33.4, 42.1),
    (2021, 52.8, 14.1),
    (2022, 15.8, -19.3),
    (2023, 36.0, 21.3),
    (2024, 7.7, 56.9),
    (2025, 40.6, 38.6),
    (2026, -0.6, 31.0),
];
const LAST_DAY: &str = "12/23";

/// 照單子賺得多的有幾年、0050 賺得多的是哪幾年
fn against_fund() -> (usize, String) {
    let lost: Vec<String> = YEARS.iter().filter(|r| r.1 < r.2).map(|r| r.0.to_string()).collect();
    (YEARS.len() - lost.len(), format!("{} 年（{}）", lost.len(), lost.join("、")))
}

/// 跟著大盤的 ETF：不挑股票、買了放著的對照
pub(super) const FUNDS: [&str; 4] = ["0050", "006208", "00692", "00850"];

/// 各放一半的說法，和它的例子
const HALVES: &[&str] = &["一半", "各半", "對半"];
const ASK_HALF: &str = "我有 10 萬元，一半放 0050 怎麼買";

/// 「名單和 0050 哪個好」「買 0050 就好嗎」「系統贏得過大盤嗎」「不想挑股票怎麼辦」：照單子做，和買一檔跟著大盤的 ETF 放著比
fn asks_fund(q: &str) -> bool {
    const NAMES: &[&str] = &["0050", "006208", "台灣50", "台灣五十", "ETF", "市值型"];
    const OURS: &[&str] = &["名單", "單子", "系統", "照做", "照著做", "核心AI", "挑股票", "選股", "自己挑", "自己選"];
    const AGAINST: &[&str] = &["比", "還是", "贏", "輸", "哪個", "哪一個", "哪一種", "選哪", "不如", "打敗", "差多少", "差別", "一半", "各半", "對半"];
    let bare: String = q.split_whitespace().collect::<String>().to_uppercase();
    let has = |w: &[&str]| has_any(&bare, w);
    if has(&["燈", "會漲", "會跌", "權證", "認購", "認售"]) {
        return false;
    }
    let only = has(NAMES) && has(&["就好", "直接買", "不如買", "放著就", "還不如", "輸給", "贏過", "贏得過", "打敗", "一半", "各半", "對半"]);
    // 「買 ETF 好嗎」：沒有說是哪一檔（說了的照那一檔回答）
    let any = has(&["ETF"]) && has(&["好嗎", "好不好", "可以買", "要不要買", "適合買", "該買"]);
    let lazy = has(&["不想挑股", "不想選股", "不會挑股", "不會選股", "懶得挑", "懶得選", "不想自己挑", "不想自己選"]);
    let beat = has(OURS) && has(&["贏過大盤", "贏大盤", "贏得過大盤", "贏得了大盤", "跑贏大盤", "打敗大盤", "輸給大盤", "跑輸大盤", "和大盤比", "跟大盤比", "比大盤好"]);
    (has(NAMES) && has(OURS) && has(AGAINST)) || only || any || lazy || beat
}

/// 整句就是打招呼、道謝
fn polite(q: &str) -> Option<Say> {
    let bare: String = q.chars().filter(|c| c.is_alphanumeric()).collect::<String>().trim_end_matches(['啊', '呀', '喔', '哦', '啦', '了', '你']).to_string();
    match bare.as_str() {
        "" => None,
        "你好" | "您好" | "妳好" | "哈囉" | "嗨" | "HI" | "HELLO" | "早" | "早安" | "午安" | "晚安" | "在嗎" | "你好嗎" | "安安" => Some(Say::Hello),
        "謝謝" | "感謝" | "多謝" | "謝" | "非常感謝" | "辛苦" | "THANKS" | "THANKYOU" | "再見" | "掰掰" | "拜拜" | "好的" | "OK" | "知道" | "我知道" | "收到" => Some(Say::Thanks),
        _ => None,
    }
}

fn say(q: &str) -> Option<Say> {
    let bare: String = q.split_whitespace().collect();
    if let Some(p) = polite(q) {
        return Some(p);
    }
    let fits = |s: Say| match s {
        // 「大盤 2022 年表現」不是名單的成績；「20 天」「前 20 名」不是年份
        Say::Years => !has_any(&bare, REAL) && !asks_warrant(q) && (has_any(&bare, &["去年", "前年", "今年", "每年", "每一年", "歷年", "三年", "3年", "這幾年", "近幾年"]) || year_of(q, 0).is_some()),
        // 「優缺點」「改善計畫」沒有說是誰的：短的當成問這個系統
        Say::Review(Which::Both | Which::Plan) => has_any(&bare, US) || bare.chars().count() <= 9,
        // 「當沖是什麼」「期貨是什麼意思」歸名詞解釋、書庫
        Say::DayTrade | Say::Futures | Say::Options => !has_any(&bare, &["是什麼", "什麼是", "意思"]),
        _ => true,
    };
    SAYS.iter().find(|(s, all, not)| all.iter().all(|any| has_any(&bare, any)) && !has_any(&bare, not) && fits(*s)).map(|x| x.0)
}

/// 問的是哪一年；`this` 是今年
fn year_of(q: &str, this: i32) -> Option<i32> {
    let c: Vec<char> = q.chars().filter(|c| !c.is_whitespace()).collect();
    let named = c.windows(4).enumerate().find_map(|(i, w)| {
        let s: String = w.iter().collect();
        let y = s.parse::<i32>().ok().filter(|y| (1990..2100).contains(y))?;
        let alone = i.checked_sub(1).is_none_or(|k| !c[k].is_ascii_digit()) && c.get(i + 4).is_none_or(|x| !x.is_ascii_digit());
        (alone && (c.get(i + 4) == Some(&'年') || c.len() < 12)).then_some(y)
    });
    named.or_else(|| {
        let bare: String = c.iter().collect();
        [("前年", 2), ("去年", 1), ("今年", 0)].iter().find(|x| this > 0 && bare.contains(x.0)).map(|x| this - x.1)
    })
}

/// 150 萬、4,000
fn many(n: u64) -> String {
    if n >= 10_000 { format!("{} 萬", thousands((n / 10_000) as i64)) } else { thousands(n as i64) }
}

/// 賺 2.8%、賠 1.5%
fn got(v: f64) -> String {
    format!("{} {:.1}%", if v < 0.0 { "賠" } else { "賺" }, v.abs())
}

/// 系統沒有算的東西（問法、叫什麼）：以前問「比特幣會漲嗎」，會拿大盤的機會來回答
const ELSEWHERE: &[(&str, &str)] = &[
    ("黃金", "黃金"), ("白銀", "白銀"), ("比特幣", "比特幣"), ("BTC", "比特幣"), ("以太幣", "以太幣"), ("虛擬貨幣", "虛擬貨幣"), ("加密貨幣", "加密貨幣"),
    ("油價", "油價"), ("原油", "油價"), ("匯率", "匯率"), ("外幣", "匯率"), ("美元", "美元"), ("美金", "美元"), ("日圓", "日圓"), ("日幣", "日圓"), ("歐元", "歐元"), ("人民幣", "人民幣"),
    ("房價", "房價"), ("房市", "房價"), ("房子", "房價"), ("債券", "債券"), ("美債", "債券"), ("利率", "利率"), ("升息", "利率"), ("降息", "利率"),
    ("港股", "港股"), ("陸股", "陸股"), ("日股", "日股"), ("A股", "陸股"),
];

fn elsewhere(q: &str) -> Option<&'static str> {
    let mut bare: String = q.split_whitespace().collect();
    // 字裡面剛好有的，不是在問那個東西
    for w in ["殖利率", "毛利率", "淨利率", "獲利率", "黃金交叉", "黃金分割", "黃金切割", "黃金比例", "今日", "昨日", "當日", "明日", "每日", "近日"] {
        bare = bare.replace(w, "、");
    }
    let moves = ["會漲", "會跌", "漲嗎", "跌嗎", "會升", "會降", "會貶", "升值", "貶值", "走勢", "預測", "明天"];
    let asks = has_any(&bare, &moves) || has_any(&bare, &["可以買", "能買", "要買", "可以投資", "多少", "怎麼買", "買嗎"]);
    // 「利率上升股票會跌嗎」「美元升值對台股的影響」問的是股票；「10 萬台幣可以買什麼」問的是怎麼買
    if !asks || has_any(&bare, &["股票", "台股", "大盤", "股市", "影響", "概念股", "相關", "對", "ETF"]) {
        return None;
    }
    if bare.contains("台幣") && has_any(&bare, &moves) {
        return Some("台幣匯率");
    }
    ELSEWHERE.iter().find(|w| bare.contains(w.0)).map(|w| w.1)
}

/// 問的是哪一天有沒有開盤
fn asks_open(q: &str) -> bool {
    let bare: String = q.split_whitespace().collect();
    let off = has_any(&bare, &["休市", "放假", "連假", "國定假日", "封關"]) && !has_any(&bare, &["買", "賣", "下單"]);
    let open = has_any(&bare, &["有開盤", "會開盤", "有開市", "會開市", "開盤嗎", "開市嗎", "有沒有開", "幾號開盤", "哪天開盤", "哪一天開盤", "什麼時候開盤", "何時開盤", "開到哪", "開到什麼時候", "開到幾號", "休到"]);
    let year = has_any(&bare, &["過年", "春節", "農曆年", "元旦"]) && has_any(&bare, &["開盤", "開市", "開紅盤", "休幾天", "休息", "交易日"]);
    off || open || year
}

/// 公布的休市日，連在一起的（中間只隔週末）算一段：（第一天、最後一天、名稱）
fn closed_days(dir: &Path, from: NaiveDate) -> Vec<(NaiveDate, NaiveDate, String)> {
    let j = read_json(&dir.join(crate::health::HOLIDAYS_FILE)).unwrap_or_default();
    let mut days: Vec<(NaiveDate, String)> = j["scheduled"]
        .as_object()
        .into_iter()
        .flatten()
        .filter_map(|(d, name)| Some((NaiveDate::parse_from_str(d, "%Y-%m-%d").ok()?, name.as_str()?.to_string())))
        .filter(|x| x.0 >= from)
        .collect();
    days.sort();
    let plain = |n: &str| match n {
        n if n.contains("開國紀念日") => "元旦".to_string(),
        n if n.contains("春節") => "過年".into(),
        n if n.contains("兒童節") => "兒童節、清明節".into(),
        n if n.contains("教師節") => "教師節".into(),
        n if n.contains("光復") => "光復節".into(),
        n => n.trim_end_matches('。').to_string(),
    };
    let mut out: Vec<(NaiveDate, NaiveDate, String)> = Vec::new();
    for (d, name) in days {
        let name = plain(&name);
        match out.last_mut() {
            Some(last) if last.1.iter_days().skip(1).take_while(|x| *x < d).all(|x| x.weekday().number_from_monday() > 5) => {
                last.1 = d;
                // 過年前兩天是「無交易，只辦理結算交割」：整段叫過年
                if last.2.contains("無交易") {
                    last.2 = name;
                }
            }
            _ => out.push((d, d, name)),
        }
    }
    out
}

impl Brain {
    /// 問的不是台股：照實說沒有算。問的是台股、或不是在問漲跌和要不要買是 None
    pub(super) fn other_market(&self, q: &str) -> Option<BrainReply> {
        let what = elsewhere(q)?;
        let book = format!("書裡怎麼說{what}");
        Some(
            BrainReply::new("about", format!("沒有算{what}：這個系統只算台灣的股票、ETF、權證和大盤，{what}會怎麼走我不知道。"))
                .suggest(&[&book, "大盤現在怎樣", ASK_TODAY]),
        )
    }

    /// 「明天有開盤嗎」「過年休到什麼時候」「什麼時候休市」
    pub(super) fn open_days(&self, q: &str, now: NaiveDateTime) -> Option<BrainReply> {
        if !asks_open(q) {
            return None;
        }
        let dir = self.dir.as_ref()?;
        let today = now.date();
        let closed = closed_days(dir, today);
        let span = |x: &(NaiveDate, NaiveDate, String)| if x.0 == x.1 { format!("{}{}", plan::weekday(x.0), x.2) } else { format!("{}到 {}{}", plan::weekday(x.0), plan::weekday(x.1), x.2) };
        let next = |d: NaiveDate| crate::health::next_open(dir, d).date();
        let bare: String = q.split_whitespace().collect();
        let asked = month_days(q).first().and_then(|&(m, d)| {
            let this = NaiveDate::from_ymd_opt(today.year(), m, d)?;
            if this < today { NaiveDate::from_ymd_opt(today.year() + 1, m, d) } else { Some(this) }
        });
        let asked = asked.or_else(|| {
            let n = [("大後天", 3), ("後天", 2), ("明天", 1), ("今天", 0)].iter().find(|x| bare.contains(x.0))?.1;
            Some(today + chrono::Duration::days(n))
        });
        let year = closed.iter().find(|x| x.2 == "過年");
        let head = if let Some(d) = asked {
            let day = next(d - chrono::Duration::days(1));
            if day == d { format!("{}有開盤。", plan::weekday(d)) } else { format!("{}不開盤，下一個開盤日是 {}。", plan::weekday(d), plan::weekday(day)) }
        } else if let Some(y) = year.filter(|_| has_any(&bare, &["過年", "春節", "農曆年"])) {
            let before = (1..15).map(|k| y.0 - chrono::Duration::days(k)).find(|d| next(*d - chrono::Duration::days(1)) == *d);
            match before {
                Some(d) => format!("過年前最後一個交易日是 {}，{}開紅盤，中間不開盤。", plan::weekday(d), plan::weekday(next(y.1))),
                None => format!("過年 {}到 {}不開盤，{}開紅盤。", plan::weekday(y.0), plan::weekday(y.1), plan::weekday(next(y.1))),
            }
        } else {
            let first = closed.first().map_or(String::new(), |x| format!("下一次休市是 {}。", span(x)));
            format!("{first}下一個開盤日是 {}。", plan::weekday(next(today - chrono::Duration::days(i64::from(now.hour() < 9)))))
        };
        let list = closed.iter().take(6).fold(Section::new("接下來的休市日（證交所公布的）"), |s, x| {
            let days = if x.0 == x.1 { plan::weekday(x.0) } else { format!("{}到 {}", plan::weekday(x.0), plan::weekday(x.1)) };
            s.fact(days, x.2.clone(), "")
        });
        Some(
            BrainReply::new("about", head)
                .section(lines("", ["星期六、星期日本來就不開盤。颱風天可能臨時休市，要看當天的公布。".to_string()]))
                .section(list)
                .suggest(&[ASK_TODAY, "名單多久更新一次"]),
        )
    }

    /// 系統自己的問題、燈號要不要照著買賣、這裡沒有的做法。不是問這些是 None
    pub(super) fn about(&self, q: &str) -> Option<BrainReply> {
        let s = say(q)?;
        if let Say::Review(w) = s {
            return Some(review(w));
        }
        let p = self.plan.as_ref();
        let (day, ranked) = (p.map_or("下一個開盤日".into(), |p| plan::weekday(p.day)), p.map_or(270, |p| p.ranked));
        let sure = p.map_or(String::new(), |p| p.sure.clone());
        let mut table = Section::new("");
        let mut ask: Vec<&str> = vec![ASK_TODAY];
        let (head, why): (String, Vec<String>) = match s {
            Say::Hello => {
                ask = vec![ASK_TODAY, ASK_MONEY, "大盤現在怎樣", "今天漲最多的股票"];
                ("你好。想知道什麼直接問，例如「今天可以怎麼做」，或打一檔股票的名稱。".into(), Vec::new())
            }
            Say::Thanks => ("不客氣。手上有照名單買的，記得交易日晚上看一次要不要賣。".into(), Vec::new()),
            Say::Order => (
                "不行，我不會下單，也碰不到你的券商帳戶。".into(),
                vec!["我只把要買、要賣的列成單子；你自己在券商的 App 照著下。".into(), format!("問「{ASK_MONEY}」，會算好每一檔買幾股、價格怎麼填。")],
            ),
            Say::Notify => (
                format!("不會主動通知，要自己打開看：交易日{}以後，看「今日重點」最上面的單子。", plan::READY),
                vec!["買到以後在單子上打勾，它就會記得你買了什麼；該賣的時候，那一檔會寫「賣掉」。打勾只記在你用的這台裝置裡。".into()],
            ),
            Say::Sources => {
                ask = vec!["資料到哪一天", "系統健康嗎"];
                table = Section::new("哪些資料")
                    .fact("股價、成交量、外資投信、融資融券、本益比", "證交所、櫃買中心；它們沒有給程式用的，用 FinMind", "")
                    .fact("營收、財報、除權息、美股", "FinMind", "")
                    .fact("期貨、選擇權", "期交所、FinMind", "")
                    .fact("大戶持股", "集保結算所", "")
                    .fact("書和文章", "你上傳的書、免費電子書、維基百科、公開的文章", "")
                    .fact("上市權證的買價、賣價", "估計的（沒有給程式用的免費來源）；下單前看 App 上真的價格", "");
                ("都是公開、免費的資料：證交所、櫃買中心、期交所、集保結算所，加上 FinMind。".into(), Vec::new())
            }
            Say::UpTo => {
                ask = vec!["系統健康嗎", ASK_TODAY];
                let p = p?;
                (format!("到 {}收盤。下一次更新：{day}{}左右。", plan::weekday(p.as_of), plan::READY), vec!["星期六、星期日和休市的日子不開盤，所以沒有新的。".into()])
            }
            Say::NoToday => {
                ask = vec!["系統健康嗎", ASK_TODAY];
                let p = p?;
                (
                    format!("每天的資料要晚上才有：交易日{}左右更新。現在看的是 {}收盤的。", plan::READY, plan::weekday(p.as_of)),
                    vec![format!("星期六、星期日和休市的日子不開盤，不會有新的；下一次更新是 {day} 晚上。"), "過了更新的時間還是舊的，問「系統健康嗎」，會說是哪一步沒有跑完。".into()],
                )
            }
            Say::Robot => {
                ask = vec!["你會回答什麼", ASK_TODAY];
                (
                    "我是這個系統裡的問答程式，不是真人，也不是 ChatGPT：只會台股這幾類問題，不會聊天。".into(),
                    vec!["好處是數字都是系統自己算的、檢驗過的，不會編；不知道的就說不知道。".into(), "全部在你自己的電腦上跑，不用付費的 AI。".into()],
                )
            }
            Say::HowRanked => {
                ask = vec!["做多名單", "做空名單", "照名單買會賺嗎"];
                table = lines("有多少把握", [sure]);
                (
                    format!("核心 AI 每天晚上把 {ranked} 檔股票互相比，排出一個月後誰比較可能漲：前 10 名是看好，最後 10 名是不看好。"),
                    vec![
                        "它看六十幾樣東西：最近漲跌多少、震得大不大、成交量、外資和投信有沒有在買、融資融券、借券、當沖、營收、公司賺不賺錢、股價貴不貴、和同產業比，還有線圖像以前的哪些例子、那些例子後來怎麼走。".into(),
                        "再加上它自己每晚想出來、考過才留下的公式。".into(),
                        "它不看新聞，也不知道為什麼會漲；只是照以前同樣情況的股票後來怎麼走來排。想知道某一檔為什麼看好，直接問那一檔，例如「為什麼看好 2330」。".into(),
                    ],
                )
            }
            Say::WhyTop => {
                ask = vec!["名單是怎麼挑的", "可以只買一檔嗎"];
                ("因為以前檢驗過：排在前 10 名的，一個月後會漲的比較多，平均賺得也比較多。".into(), vec![sure, "10 檔一樣多錢，是因為單一檔常常看錯；一起買，運氣的成分比較小。".into()])
            }
            Say::Generation => return Some(self.generations()),
            Say::Smarter => return self.smarter(),
            Say::ListNews => return self.list_news(p?),
            Say::Earned => return self.earned(p?, q),
            Say::Years => return self.years(p?, q),
            Say::RedLight => {
                ask = vec!["做多名單", ASK_MONEY];
                (
                    "不能只看紅燈就買。要買，照看好名單的前 10 名買。".into(),
                    vec![
                        "紅色系是說：一個月後會漲的機會比平常高一些。紅色系的有幾十檔，檢驗過的買法是只買排名最前面的 10 檔。".into(),
                        "大盤的紅燈說的是接下來 5 個交易日，更不要拿來決定買賣：往哪邊走看不準。".into(),
                    ],
                )
            }
            Say::GreenLight => {
                ask = vec!["做空名單", "今天要賣什麼"];
                (
                    "看它在不在不看好名單（最後 10 名）：在的，照名單是先賣掉；不在的，不用因為綠燈賣，但也先不要買。".into(),
                    vec![
                        "綠色系是說：一個月後會跌的機會比平常高一些，不是一定會跌。".into(),
                        "照名單買的另外看：掉出前 20 名才賣。想知道手上的要不要賣，把代號打給我，例如「我有 2330、6187，要賣嗎」。".into(),
                    ],
                )
            }
            Say::GrayLight => ("不用動：漲、跌的機會和平常差不多，名單沒有叫你買，也沒有叫你賣。".into(), vec!["照名單買的，還在前 20 名就留著。".into()]),
            Say::DayTrade => (
                "這裡沒有當沖的單子：一天會漲還是會跌，和丟銅板差不多，系統猜不準。".into(),
                vec![
                    "當沖買賣一次約 0.44%（手續費買賣各 0.1425%，證交稅 0.15%）。一個月做 20 次，光這些就約 8.7%，要先賺贏它才有剩。".into(),
                    "系統最短只算 5 個交易日後的大盤、一個月後的股票；單子是一個月左右換一次。".into(),
                ],
            ),
            Say::Futures => (
                "這裡沒有期貨的單子。".into(),
                vec![
                    "期貨只放一筆保證金，賺賠卻是照整個合約算：賠的可以比放進去的多，還會被要求補錢。".into(),
                    self.paper_rules().map_or(String::new(), |t| format!("用股票期貨買賣的規則正在紙上試（沒有花真的錢）：{t}")),
                    "想用小錢賺漲跌的，這裡有的是權證：最多賠光買的錢。".into(),
                ],
            ),
            Say::Options => {
                ask = vec!["拿 5000 元買權證", ASK_TODAY];
                (
                    "這裡沒有選擇權的單子：檢驗過，系統算的機會沒有比市場的價格準，照它買沒有好處。".into(),
                    vec!["檢驗用的是 2017～2026 年 588 個到期日，台指選擇權的價格已經很準。".into(), "想用小錢賺漲跌的，這裡有的是權證的單子：股價漲買認購、股價跌買認售，最多賠光買的錢。".into()],
                )
            }
            Say::EveryMonth => {
                ask = vec![ASK_MONEY, "可以買零股嗎", "手續費要多少"];
                (
                    "可以每個月固定買，但這裡沒有檢驗過定期定額，單子也不是這種做法。".into(),
                    vec![
                        "定期定額通常是每個月固定買跟著大盤的 ETF，一直放著；這裡的單子是挑 10 檔股票，一個月左右換一次。".into(),
                        plan::FUND.into(),
                        "想照單子買：先存到幾萬元再一次買 10 檔。一次只有幾千元的話，一檔才幾百元，最低手續費會吃掉不少。".into(),
                    ],
                )
            }
            Say::KeepForever => {
                ask = vec!["殖利率最高的股票", ASK_TODAY];
                (
                    "這裡沒有存股的名單，也沒有檢驗過存股。".into(),
                    vec![
                        "存股是一直放著領股息；這裡的單子看的是一個月後會不會漲，一個月左右換一次。".into(),
                        "想找配息多的，問「殖利率最高的股票」。配息多不代表賺得多：除息那天股價會先扣掉股息，股價跌起來也可能賠得比股息多。".into(),
                    ],
                )
            }
            Say::ExDay => (
                "照單子就好，不用為了除權息特別買或賣。".into(),
                vec![
                    "除息那天，股價會先扣掉股息：100 元的股票配 5 元，那天從 95 元開始算。拿到的 5 元是從股價搬出來的，不是多賺的。".into(),
                    "名單以前的成績已經把股息算進去了。".into(),
                ],
            ),
            Say::Share => {
                let p = p?;
                ask = vec![ASK_MONEY, "大盤現在怎樣"];
                match p.share.filter(|s| *s < 0.995) {
                    Some(s) => {
                        let part = (s * 100.0).round();
                        (
                            format!("照單子：打算投資的錢，現在 {part}% 買股票，剩下的 {}% 先留現金，不用找別的買。", 100.0 - part),
                            vec![
                                format!("{}想全部買，在單子的「其他選項」選「全部拿去買」。", plan::share_note(s)),
                                "每天晚上會重算：大盤震得小一點，單子就會把比例調高，那時候再用留著的現金買。".into(),
                            ],
                        )
                    }
                    None => ("大盤現在震得沒有比平常大，照單子放就好，不用特別留。".into(), vec!["只放賠了也不影響生活的錢。".into()]),
                }
            }
            Say::Savings => {
                ask = vec!["最多會賠多少", ASK_TODAY];
                (
                    "不要。這裡的做法只適合賠了也不影響生活的錢。".into(),
                    vec!["會賠：照名單買、放一個月，100 檔裡大約 43 檔是賠的；最慘的一成，10 檔平均一個月賠 9%。".into(), "上線以後也還沒有對過答案，不能說它真的會賺。".into()],
                )
            }
            Say::LittleMoney => {
                ask = vec!["我有 1 萬元怎麼買", ASK_MONEY, "手續費要多少"];
                (
                    "幾千元就可以開始（買零股），不過有幾萬元，手續費才比較划算。".into(),
                    vec![
                        "手續費照買的錢算 0.1425%，但很多券商一筆最少收 20 元：一檔買不到 1.4 萬元，就會比較貴。零股有的券商最少只收 1 元，先看你的券商怎麼收。".into(),
                        "錢少可以先買 3～5 檔，只是賠錢的次數會多一點；不要為了湊 10 檔去借錢。".into(),
                    ],
                )
            }
            Say::WrongStock => {
                ask = vec!["我有 2330、2317，要賣嗎", "今天要賣什麼"];
                (
                    "把代號打給我，例如「我有 2330，要賣嗎」，先看它現在在名單的哪裡。".into(),
                    vec![
                        "在前 20 名的，留著；在不看好名單（最後 10 名）的，照名單是先賣掉；都不在的，不用急著動。".into(),
                        "買的價錢多少不影響之後會不會漲，不用等漲回來才賣，也不用因為賠了就加碼。".into(),
                    ],
                )
            }
            Say::Charts => {
                ask = vec!["技術指標有用嗎", "名單是怎麼挑的"];
                (
                    "不用看這些來買賣：常用的 15 種訊號（RSI、KD、MACD、布林通道、威廉指標）都檢驗過，沒有一種看得出之後會漲還是會跌。".into(),
                    vec![
                        "K 線：一根是一天的開盤、最高、最低、收盤；紅的是收盤比開盤高，綠的是收盤比開盤低。".into(),
                        "股價在均線上面還是下面、最近漲多少、線圖像以前的哪些例子，核心 AI 排名的時候已經一起算了，不用再自己看一次。".into(),
                    ],
                )
            }
            Say::LegOrStock => {
                ask = vec![ASK_MONEY, "拿 5000 元買權證", "認購和認售差在哪"];
                (
                    "先買股票。挑股票的方法檢驗過；買權證現在還不能說會賺。".into(),
                    vec!["權證便宜，一張幾百到幾千元，漲跌比股票大很多；但是放越久越不值錢，最多會賠光買的錢。股票跌了還可以等，權證有最後一天。".into(), p.map(plan::calls_worth).filter(|w| !w.is_empty()).map_or(String::new(), |w| format!("買看好名單的認購：{w}")), p.map_or(String::new(), |p| p.legs_sure.clone())],
                )
            }
            Say::Review(w) => return Some(review(w)),
            Say::PickLeg => {
                ask = vec!["拿 5000 元買權證", "認購權證", "權證買不到怎麼辦"];
                (
                    "不用自己挑：名單上每一檔股票，單子都已經挑好一檔權證。".into(),
                    vec![
                        "怎麼挑的：離最後一天還有 40 天以上、最近有人在買賣、券商平常有好好掛價（買價、賣價差 5% 以內）、履約價離股價不要太遠（25% 以內），剩下的再挑最可能賺的一檔。".into(),
                        "下單前自己看一件事：App 上的賣價有沒有比單子寫的貴太多，貴太多就換單子寫的下一檔。".into(),
                    ],
                )
            }
        };
        let polite = matches!(s, Say::Hello | Say::Thanks);
        let mut r = BrainReply::new("about", head).section(lines(if polite { "" } else { "為什麼" }, why)).section(table).suggest(&ask);
        // 說到買賣的，最後都附上「這是機會」
        if !matches!(s, Say::Hello | Say::Thanks | Say::Order | Say::Notify | Say::Sources | Say::UpTo | Say::NoToday | Say::Robot) {
            r.as_of = p.map(|p| p.as_of.to_string());
            r.note = Some(plan::NOTE.into());
        }
        Some(r)
    }

    /// 照單子做，和直接買 0050 放著比（docs/preregistration/list_vs_0050.md）。不是問這個是 None
    pub(super) fn versus_fund(&self, q: &str) -> Option<BrainReply> {
        // 「台積電贏得過 0050 嗎」「0056 可以買嗎」問的是那一檔
        let ids = self.find_stocks(q);
        if ids.iter().any(|id| !FUNDS.contains(&id.as_str())) {
            return None;
        }
        if !ids.is_empty() && has_any(q, &["定期定額", "每個月買", "每月買"]) {
            return self.about(q);
        }
        if !asks_fund(q) {
            return None;
        }
        if has_any(q, HALVES) {
            return Some(self.half(q).unwrap_or_else(|| self.half_or_all(q)));
        }
        let (won, lost) = against_fund();
        let (y, list, fund) = YEARS[YEARS.len() - 1];
        let past = Section::new("以前的成績（都扣掉手續費和稅）")
            .fact("一年一年看（2016～2026 年）", format!("照單子賺得多的有 {won} 年；0050 賺得多的有 {lost}"), "")
            .fact(format!("{y} 年（到 {LAST_DAY}）"), format!("照單子{}；0050 {}", got(list), got(fund)), "")
            .fact("隨便哪一天開始，做滿一年", "照單子平均賺 31%（100 次有 97 次賺、3 次賠）；0050 平均賺 25%（82 次賺、18 次賠）。照單子賺得多的 64 次、0050 賺得多的 36 次", "")
            .fact("其中 2024 年以後開始的", "照單子平均賺 31%；0050 平均賺 54%。照單子賺得多的 19 次、0050 賺得多的 81 次", "");
        let r = BrainReply::new("about", "長期看照單子賺得多，但是 2024 年以後直接買 0050 放著賺得比較多。")
            .section(past)
            .section(lines("為什麼", [
                "0050 有六成左右跟著台積電走。2024 年以後台積電漲成 3.7 倍，其他股票平均沒有漲那麼多，挑 10 檔就追不上。".to_string(),
                "台積電沒有特別漲的時候反過來：2021～2023 年開始做的，一年後 100 次有 72 次是照單子賺得多。".into(),
                "12/28 起用的新排名好一點，還是追不上：拿以前的資料算，2024～2026 年 100 萬元照新排名做變 178 萬、照原本的變 151 萬，放 0050 變 285 萬。".into(),
            ]))
            .section(lines("上線以後", self.plan.as_ref().map(|p| p.versus.clone())))
            .section(lines("所以怎麼做", [
                "要買哪一種、還是各買一半，由你決定。想各放一半：在「今天要做的事」的金額旁邊勾「一半放 0050」，以前做一年 100 次有 93 次賺、7 次賠。".to_string(),
                "以前的成績是拿舊資料重算的，沒有真的買過；以後台積電會不會繼續漲得比別人多，這裡沒有算。".into(),
            ]))
            .suggest(&["一半放 0050 好嗎", "每一年照單子做賺多少", "照名單做可行嗎", ASK_TODAY]);
        Some(BrainReply { as_of: self.plan.as_ref().map(|p| p.as_of.to_string()), note: Some(plan::NOTE.into()), ..r })
    }

    /// 「一半放 0050 好嗎」「單子可以一半放 0050 嗎」：三種做法排在一起比，說在哪裡勾（同一份登記）
    fn half_or_all(&self, q: &str) -> BrainReply {
        let past = Section::new("以前的成績：照單子、各放一半、放 0050（都扣掉手續費和稅）")
            .fact("做滿一年，100 次裡", "照單子 97 次賺、3 次賠；各放一半 93 次賺、7 次賠；放 0050 82 次賺、18 次賠", "")
            .fact("做滿一年，平均", "照單子賺 31%；各放一半賺 28%；放 0050 賺 25%", "")
            .fact("只做一個月，100 次裡", "照單子 68 次賺、32 次賠；各放一半 66 次賺、34 次賠；放 0050 63 次賺、37 次賠", "")
            .fact("2024 年起，100 萬元變多少", "照單子 151 萬；各放一半 218 萬；放 0050 285 萬", "")
            .fact("最差的一年（2016～2026 年）", "照單子賠 0.6%（2026 年到 12/23）；各放一半賠 1.7%（2022 年）；放 0050 賠 19.3%（2022 年）", "");
        let same = if q.contains("006208") { "單子上寫的是 0050。006208 跟著同一個指數，漲跌幾乎一樣。" } else { "" };
        let r = BrainReply::new("about", "各放一半，結果會落在照單子和放 0050 的中間：以前做滿一年，100 次有 93 次賺、7 次賠，平均賺 28%。")
            .section(lines("怎麼做", [
                "在「今天要做的事」的金額旁邊勾「一半放 0050」，單子就會寫 0050 買幾股、名單的每一檔買幾股。沒有勾就是全部照名單。".to_string(),
                "0050 那一半買了就放著，單子不會叫你賣；名單那一半和原本一樣，掉出前 20 名才賣。".into(),
                same.into(),
            ]))
            .section(past)
            .section(lines("要注意", [
                "哪一邊以後會比較好，這裡算不出來。各放一半不會是最好的，也不會是最差的。".to_string(),
                format!("0050 也會大跌：{}。", plan::WORST),
                "名單那一半的錢變少，每一檔的最低手續費會比較吃虧，單子會照你填的金額算出來。".into(),
            ]))
            .suggest(&[ASK_HALF, "名單和 0050 哪個好", "每一年照單子做賺多少"]);
        BrainReply { as_of: self.plan.as_ref().map(|p| p.as_of.to_string()), note: Some(plan::NOTE.into()), ..r }
    }

    /// 名單今天多了哪幾檔、少了哪幾檔，買了的人怎麼做
    fn list_news(&self, p: &Plan) -> Option<BrainReply> {
        let d = &self.wt["directional"];
        let of = |key: &str, side: &str, new: bool| -> Vec<String> {
            let v = d[key].as_array().into_iter().flatten().filter(|x| x["side"].as_str() == Some(side) && (!new || x["new"].as_bool() == Some(true)));
            v.filter_map(|x| Some(format!("{} {}", x["stock_id"].as_str()?, x["stock_name"].as_str().unwrap_or("")))).collect()
        };
        d["top"].as_array()?;
        let say = |what: &str, v: &[String]| if v.is_empty() { format!("沒有{what}的") } else { format!("{what} {} 檔（{}）", v.len(), v.join("、")) };
        let (up, down, left, back) = (of("top", "看多", true), of("top", "看空", true), of("gone", "看多", false), of("gone", "看空", false));
        let day = plan::weekday(p.day);
        let head = if up.is_empty() && left.is_empty() { "看好名單今天沒有變。".to_string() } else { format!("看好名單{}，{}。", say("新進", &up), say("離開", &left)) };
        let r = BrainReply::new("about", head)
            .section(lines("所以怎麼做", [
                if left.is_empty() { String::new() } else { format!("手上有照名單買的 {}：{day}開盤賣（掉出前 20 名了）。", left.join("、")) },
                if up.is_empty() { String::new() } else { format!("新進的不用另外加買：要買就照單子，{day}開盤買前 10 名。") },
                "其他買了的不用動。".into(),
            ]))
            .section(lines("不看好名單", [format!("{}，{}。", say("新進", &down), say("離開", &back))]))
            .suggest(&[ASK_TODAY, "名單換了要跟著換嗎", "做多名單"]);
        Some(BrainReply { as_of: Some(p.as_of.to_string()), note: Some(plan::NOTE.into()), ..r })
    }

    /// 股票期貨的規則在紙上試了多久、幾套賺幾套賠（live_review.json）；沒有是 None
    fn paper_rules(&self) -> Option<String> {
        let v = read_json(&self.dir.as_ref()?.join("live_review.json"))?;
        let all: Vec<f64> = v["paper"].as_array()?.iter().filter(|x| x["retired"].as_bool() != Some(true)).filter_map(|x| num(&x["cum"])).collect();
        if all.is_empty() {
            return None;
        }
        let up = all.iter().filter(|c| **c > 0.0).count();
        let since = v["since"].as_str().and_then(|d| NaiveDate::parse_from_str(d, "%Y-%m-%d").ok()).map_or(String::new(), |d| format!("{} 年 {}起，", d.year(), plan::md(d)));
        let first = v["paper"].as_array()?.iter().filter_map(|x| x["ready_by"].as_str()).min().and_then(|d| NaiveDate::parse_from_str(d, "%Y-%m-%d").ok());
        let wait = first.map_or(String::new(), |d| format!("；時間還太短，最早 {} 年 {} 月才看得出好壞", d.year(), d.month()));
        Some(format!("{since}{} 套規則裡 {up} 套目前是賺的、{} 套是賠的{wait}。", all.len(), all.len() - up))
    }

    /// 賺了沒：上線以後的答案到了沒有、以前檢驗的成績、紙上交易現在怎樣
    fn earned(&self, p: &Plan, q: &str) -> Option<BrainReply> {
        let waiting = p.sure.contains(plan::WAITING);
        let paper = q.contains("紙上");
        let head = match (paper, waiting) {
            (true, _) => "紙上交易是照規則假裝買賣、記下賺賠，沒有花真的錢；現在還看不出好壞，時間太短。".to_string(),
            (false, true) => "還不知道：照名單買要放一個月才有答案，上線以後的還沒有到。".to_string(),
            (false, false) => "上線以後的答案已經開始有了，下面是到現在為止的成績。".to_string(),
        };
        let r = BrainReply::new("about", head)
            .section(lines("挑股票的名單", [p.sure.clone()]))
            .section(lines("權證", [p.legs_sure.clone()]))
            .section(lines("股票期貨的規則（紙上交易）", self.paper_rules()))
            .suggest(&["去年照這樣做會賺多少", "系統準不準", ASK_TODAY]);
        Some(BrainReply { as_of: Some(p.as_of.to_string()), note: Some(plan::NOTE.into()), ..r })
    }

    /// 「去年照這樣做會賺多少」「2022 年表現怎樣」：用以前的資料重算、一年一年分開，旁邊放同一段時間的 0050
    fn years(&self, p: &Plan, q: &str) -> Option<BrainReply> {
        let asked = year_of(q, p.as_of.year());
        let (first, last) = (YEARS[0].0, YEARS[YEARS.len() - 1].0);
        let until = |y: i32| if y == last { format!(" {LAST_DAY} ") } else { "年底".to_string() };
        let (won, lost) = against_fund();
        let head = match (asked, asked.and_then(|y| YEARS.iter().find(|r| r.0 == y))) {
            (_, Some((y, list, fund))) => format!("{y} 年年初開始照單子做，到{}{}；同一段時間直接放 0050 {}。", until(*y), got(*list), got(*fund)),
            (Some(y), None) => format!("沒有 {y} 年的成績：檢驗只算了 {first}～{last} 年。"),
            _ if has_any(q, &["三年", "3年", "3 年"]) => {
                let three = &YEARS[YEARS.len() - 3..];
                let grown = |f: fn(&(i32, f64, f64)) -> f64| three.iter().map(|r| 1.0 + f(r) / 100.0).product::<f64>() * 100.0;
                format!("最近三年（{}～{last} 年）照單子做，100 萬元變 {:.0} 萬；同一段時間放 0050 變 {:.0} 萬。", three[0].0, grown(|r| r.1), grown(|r| r.2))
            }
            _ => {
                let up = YEARS.iter().filter(|r| r.1 > 0.0).count();
                format!("{first}～{last} 年照單子做，{up} 年賺、{} 年賠；和直接放 0050 比，{won} 年賺得比較多、{lost}賺得比較少。", YEARS.len() - up)
            }
        };
        let table = YEARS.iter().rev().fold(Section::new("一年一年分開看"), |s, (y, list, fund)| {
            s.fact(format!("{y} 年{}", if *y == last { format!("（到 {LAST_DAY}）") } else { String::new() }), format!("照單子{}；放 0050 {}", got(*list), got(*fund)), "")
        });
        let r = BrainReply::new("about", head)
            .section(lines("怎麼看", [
                "算法：年初把錢平均分成 10 份，照單子買賣，年底全部賣掉；已經扣掉手續費和稅。".to_string(),
                "這是拿以前的資料重算的，沒有真的買過；以後不一定一樣。".into(),
                "中間會賠得更多：2026 年最慘的時候，照單子從最高掉了 33%，0050 掉了 26%。".into(),
            ]))
            .section(table)
            .suggest(&["名單和 0050 哪個好", "最多會賠多少", ASK_TODAY]);
        Some(BrainReply { as_of: Some(p.as_of.to_string()), note: Some(plan::NOTE.into()), ..r })
    }

    /// 核心 AI 現在第幾代、什麼時候換的：挑股票的和找書的分開說
    fn generations(&self) -> BrainReply {
        let Some(dir) = &self.dir else { return self.library_status() };
        let day = |t: &str| NaiveDate::parse_from_str(t.get(..10).unwrap_or(""), "%Y-%m-%d").map_or(String::new(), |d| format!("（{} 年 {} 換的）", d.year(), plan::md(d)));
        let mut facts = Section::new("現在各是第幾代");
        let mut head = Vec::new();
        let t = read_json(&dir.join(crate::stockthink::night::OUT)).unwrap_or_default();
        if let Some(g) = t["generation"]["number"].as_u64() {
            head.push(format!("挑股票的第 {g} 代{}", day(t["generation"]["born"].as_str().unwrap_or(""))));
            facts = facts.fact("挑股票：自己寫公式的那一部分", format!("第 {g} 代{}；一共想過 {}個公式，每晚再想 {} 個", day(t["generation"]["born"].as_str().unwrap_or("")), many(t["tried"].as_u64().unwrap_or(0)), t["a_night"]), "");
        }
        facts = facts.fact("挑股票：主要的模型", "每年 1 月、7 月用最新的資料重新訓練，不算代數", "");
        let last = crate::library::load_state(dir).lineage.last().map(|l| (l.generation, l.adopted_at.clone()));
        if let Some((g, at)) = last {
            head.push(format!("找書的第 {g} 代{}", day(&at)));
            facts = facts.fact("找書：從書裡挑段落", format!("第 {g} 代{}", day(&at)), "");
        }
        let m = read_json(&dir.join("library_mind").join("mind.json")).unwrap_or_default();
        if let Some(g) = m["generation"].as_u64() {
            facts = facts.fact("找書：懂意思（換句話說也找得到）", format!("第 {g} 代{}", day(m["adopted_at"].as_str().unwrap_or(""))), "");
        }
        if head.is_empty() {
            return self.library_status();
        }
        BrainReply::new("library", format!("核心 AI 分兩個：{}。", head.join("，")))
            .section(facts)
            .section(lines("什麼時候換代", [
                "都是自動的：每晚讀最新的資料、練出下一代，和現在的比；用沒看過的題目考，贏了才換，沒贏就留著現在的。".to_string(),
                "所以代數多不等於比較好，看的是有沒有考贏。".into(),
            ]))
            .suggest(&["核心 AI 變聰明了嗎", "股市預測怎麼自己進化", "書庫"])
    }

    /// 變聰明了嗎：兩邊各考過什麼、進步多少
    fn smarter(&self) -> Option<BrainReply> {
        let dir = self.dir.as_ref()?;
        let e = read_json(&dir.join(crate::stockthink::night::OUT)).unwrap_or_default();
        let e = &e["exam"];
        let two = |k: &str| Some((num(&e[k][0])?, num(&e[k][1])?));
        let stock = two("good_up").map(|(a, b)| (pct1(a), pct1(b), pct1(1.0 - a), pct1(1.0 - b)));
        // 「用一般人的說法問投資（191 題）18.3% → 45.0%」
        let m = read_json(&dir.join("library_mind").join("mind.json")).unwrap_or_default();
        let book = m["exam"].as_str().and_then(|t| {
            let part = &t[t.find("問投資")?..];
            let end = part.find('、').unwrap_or(part.len());
            let v: Vec<&str> = part[..end].split_whitespace().filter(|w| w.contains('%')).collect();
            Some((v.iter().find_map(|w| w.rsplit('）').next().filter(|x| x.ends_with('%')))?.to_string(), v.last()?.trim_end_matches('、').to_string()))
        });
        if stock.is_none() && book.is_none() {
            return None;
        }
        let mut head = Vec::new();
        let mut s = Section::new("考了什麼");
        if let Some((a, b, c, d)) = &stock {
            head.push(format!("挑股票，看好的 10 檔一個月後會漲的從 {a} 變成 {b}"));
            s = s.fact("挑股票（加上它自己寫的公式）", format!("看好的 10 檔：會漲 {a} → {b}、會跌 {c} → {d}（{} 年起 {} 個考試日，回頭考、不偷看後來的資料）", e["from"], e["days"]), VERIFIED);
        }
        if let Some((a, b)) = &book {
            head.push(format!("找書，一般人的問法找得到答案的從 {a} 變成 {b}"));
            s = s.fact("找書（用一般人的說法問投資）", format!("答案在前 3 段的：{a} → {b}，用沒看過的題目考"), VERIFIED);
        }
        let wait = self.plan.as_ref().filter(|p| p.sure.contains(plan::WAITING)).map(|_| "這是用以前的資料考的；上線以後真的有沒有比較準，還要等答案。".to_string());
        Some(
            BrainReply::new("about", format!("有進步：{}。", head.join("；")))
                .section(lines("", wait))
                .section(s)
                .section(lines("還不行的", ["大盤會漲還是會跌，還是猜不準；一般人的問法，也還有一半以上找不到書裡的答案。".to_string()]))
                .suggest(&["核心 AI 第幾代", "股市預測怎麼自己進化", "系統準不準"]),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::super::how::tests::{brain, text};
    use super::*;
    use serde_json::json;

    #[test]
    fn compares_the_list_with_simply_holding_0050() {
        for q in ["名單和 0050 哪個好", "照名單買還是買 0050", "買 0050 就好嗎", "直接買 0050 會不會比較好", "系統贏得過大盤嗎", "單子跟 006208 比呢", "自己挑股票還是買 ETF", "名單贏得過 0050 嗎",
            "不想挑股票怎麼辦", "一半買 0050 一半買名單好嗎", "為什麼輸給 0050", "買 ETF 好嗎", "0050 跟名單我該選哪個"] {
            assert!(asks_fund(q), "{q}");
        }
        for q in ["0050 現在可以買嗎", "0050 會漲嗎", "0050 是什麼燈", "哪些股票會跑贏大盤", "0050 和 006208 哪個好", "做多名單", "ETF 是什麼", "0050 的權證還是台積電的權證好"] {
            assert!(!asks_fund(q), "{q}");
        }
        let r = brain().versus_fund("名單和 0050 哪個好").unwrap();
        // 兩邊都說，加起來是 100 次；現在輸的也要在第一句就說
        assert!(r.headline.contains("2024 年以後直接買 0050 放著賺得比較多"), "{}", r.headline);
        let t = text(&r);
        for w in ["有 8 年；0050 賺得多的有 3 年（2020、2024、2026）", "照單子賠 0.6%；0050 賺 31.0%", "97 次賺、3 次賠", "82 次賺、18 次賠", "64 次、0050 賺得多的 36 次", "19 次、0050 賺得多的 81 次", "由你決定"] {
            assert!(t.contains(w), "{w}：{t}");
        }
        assert!(brain().versus_fund("0050 現在可以買嗎").is_none());
        // 說了是哪一檔的，照那一檔回答；定期定額有自己的回答
        let mut b = brain();
        b.ids.insert("0050".into());
        assert_eq!(b.find_stocks("台積電贏得過 0050 嗎"), ["2330", "0050"]);
        assert!(b.versus_fund("台積電贏得過 0050 嗎").is_none(), "還有別檔");
        assert_eq!(b.versus_fund("為什麼輸給 0050").unwrap().headline, r.headline);
        assert!(text(&b.versus_fund("定期定額 0050 好嗎").unwrap()).contains("定期定額通常是"));
        // 「一半放 0050」：問怎麼買就給那一張單子，問好不好給比較、說在哪裡勾
        for q in [ASK_HALF, "一半放 0050 怎麼買", "50 萬 0050 和名單各半", "0050 跟單子對半，要買幾股"] {
            let r = b.versus_fund(q).unwrap_or_else(|| panic!("{q}"));
            assert!(r.kind == "todo" && r.headline.contains("0050"), "{q}：{} {}", r.kind, r.headline);
            assert!(text(&r).contains(plan::HALF), "{q}");
        }
        for q in ["一半放 0050 好嗎", "0050 和名單各買一半，好不好", "我有 10 萬元，一半放 0050 比較好嗎", "單子可以一半放 0050 嗎", "一半放 0050 會賠多少"] {
            let r = b.versus_fund(q).unwrap_or_else(|| panic!("{q}"));
            assert!(r.kind == "about" && r.headline.starts_with("各放一半，結果會落在") && text(&r).contains("勾「一半放 0050」"), "{q}：{}", r.headline);
        }
        assert!(text(&b.versus_fund("一半放 006208 可以嗎").unwrap()).contains("006208 跟著同一個指數"));
        assert!(text(&r).contains("勾「一半放 0050」"), "一般的比較也要說在哪裡勾");
        assert!(b.years(b.plan.as_ref().unwrap(), "這三年賺多少").unwrap().headline.contains("100 萬元變 151 萬；同一段時間放 0050 變 285 萬"), "{}", b.years(b.plan.as_ref().unwrap(), "這三年賺多少").unwrap().headline);
    }

    #[test]
    fn finds_what_is_asked() {
        for (s, qs) in [
            (Say::Hello, &["你好", "哈囉", "嗨！", "早安"][..]),
            (Say::Thanks, &["謝謝", "謝謝你", "感謝！", "好的"]),
            (Say::Order, &["你可以幫我下單嗎", "可以自動交易嗎"]),
            (Say::Notify, &["可以通知我嗎", "會提醒我嗎"]),
            (Say::Sources, &["資料從哪裡來", "你的資料來源是什麼"]),
            (Say::UpTo, &["資料到哪一天", "這是哪一天的資料"]),
            (Say::NoToday, &["為什麼沒有今天的資料", "怎麼還是昨天的"]),
            (Say::Robot, &["你跟 ChatGPT 有什麼不一樣", "你是真人嗎", "你是誰做的"]),
            (Say::HowRanked, &["名單是怎麼挑的", "核心 AI 怎麼判斷股票", "你怎麼選股票的"]),
            (Say::WhyTop, &["為什麼要買排名前 10 名"]),
            (Say::Generation, &["核心 AI 進化到第幾代", "上次換代是什麼時候"]),
            (Say::Smarter, &["核心 AI 變聰明了嗎", "核心 AI 有進步嗎"]),
            (Say::ListNews, &["今天的名單有哪些變化", "今天新進名單的有哪些"]),
            (Say::Earned, &["系統有賺錢嗎", "照名單買現在賺多少", "紙上交易賺多少", "紙上交易是什麼"]),
            (Say::Years, &["去年照這樣做會賺多少", "2022 年表現怎樣", "每年賺多少", "今年賺多少", "每一年照單子做賺多少", "這三年賺多少", "最近三年照單子做的成績"]),
            (Say::RedLight, &["紅燈代表可以買嗎", "深紅可以買嗎"]),
            (Say::GreenLight, &["綠燈要賣嗎", "綠燈怎麼辦"]),
            (Say::GrayLight, &["灰燈要怎麼辦"]),
            (Say::DayTrade, &["當沖可以做嗎", "可以玩短線嗎"]),
            (Say::Futures, &["期貨可以玩嗎"]),
            (Say::Options, &["選擇權怎麼買", "台指選擇權可以買嗎"]),
            (Say::EveryMonth, &["定期定額好不好", "每個月 3000 元怎麼投資"]),
            (Say::KeepForever, &["存股好不好"]),
            (Say::ExDay, &["除權息要不要參加", "除息前要不要賣"]),
            (Say::Share, &["股票要放幾成", "為什麼只放 39%", "剩下的錢要放哪裡"]),
            (Say::Savings, &["退休金可以買股票嗎"]),
            (Say::LittleMoney, &["要準備多少錢才能開始", "小資族怎麼投資"]),
            (Say::WrongStock, &["買錯股票怎麼辦"]),
            (Say::Charts, &["RSI 多少可以買", "KD 黃金交叉可以買嗎", "怎麼看 K 線", "跌破月線要賣嗎"]),
            (Say::LegOrStock, &["權證和股票哪個好"]),
            (Say::PickLeg, &["權證要怎麼挑"]),
            (Say::Review(Which::Both), &["列出所有核心AI與預測股票的所有優缺點", "這個系統的優缺點", "優缺點", "有什麼優缺點"]),
            (Say::Review(Which::Good), &["系統有什麼優點", "你最準的是什麼", "核心 AI 的強項"]),
            (Say::Review(Which::Weak), &["系統有什麼缺點", "你有什麼弱點", "預測哪裡不準"]),
            (Say::Review(Which::Plan), &["改善計畫", "安排所有改善計畫", "核心AI接下來要怎麼改善", "預測怎麼變更準"]),
            (Say::Review(Which::Works), &["照名單做可行嗎", "這樣做的可行性"]),
        ] {
            for q in qs {
                assert_eq!(say(&normalize(q)), Some(s), "{q}");
            }
        }
        // 別的問題照舊
        for q in [
            "今天可以怎麼做", "我有 10 萬元怎麼買", "做多名單", "綠燈的股票有哪些", "有幾檔綠燈", "為什麼都沒有綠燈", "大盤現在怎樣", "2022 年大盤表現怎樣", "技術指標有用嗎", "月線是什麼", "期貨是什麼", "選擇權是什麼意思",
            "核心 AI 的名單", "核心 AI 看好哪幾檔", "股市預測怎麼自己進化", "選股的核心 AI 進化到第幾代", "權證組合", "認售權證前 10 名", "紅色系 15 天上漲前 10 名的權證", "淺紅的股票有哪些", "照名單買會賺嗎", "大盤的紅燈可以買嗎",
            "名單換了要跟著換嗎", "前 20 名的表現", "資料什麼時候更新", "書庫", "AI 核心", "15 天下跌前 10 名", "明天要買什麼股票",
        ] {
            assert_eq!(say(&normalize(q)), None, "{q}");
        }
    }

    #[test]
    fn says_so_when_it_is_not_about_taiwan_stocks() {
        for (q, what) in [
            ("比特幣會漲嗎", "比特幣"), ("黃金現在可以買嗎", "黃金"), ("台幣會升值嗎", "台幣匯率"), ("聯準會會降息嗎", "利率"), ("房貸利率現在多少", "利率"), ("油價明天會漲嗎", "油價"),
            ("美金可以買嗎", "美元"), ("日股會漲嗎", "日股"),
        ] {
            assert_eq!(elsewhere(&normalize(q)), Some(what), "{q}");
        }
        for q in [
            "殖利率多少算高", "毛利率多少才好", "KD 黃金交叉可以買嗎", "今日股價多少", "今日股市走勢", "我有 10 萬台幣可以買什麼", "利率上升股票會跌嗎", "升息對銀行好嗎", "美債 ETF 可以買嗎",
            "大盤會漲嗎", "明天會漲嗎", "黃金是什麼", "通貨膨脹的時候股票會怎樣",
        ] {
            assert_eq!(elsewhere(&normalize(q)), None, "{q}");
        }
        let r = brain().ask("比特幣會漲嗎", &BrainCtx::default());
        assert_eq!((r.kind.as_str(), r.headline.as_str()), ("about", "沒有算比特幣：這個系統只算台灣的股票、ETF、權證和大盤，比特幣會怎麼走我不知道。"));
        assert_eq!(brain().ask("大盤會漲嗎", &BrainCtx::default()).kind, "market");
    }

    #[test]
    fn knows_the_days_without_trading() {
        for q in ["明天有開盤嗎", "什麼時候休市", "過年休到什麼時候", "過年股市開到哪一天", "12/28 有開盤嗎", "元旦有開盤嗎", "什麼時候封關", "今天放假嗎"] {
            assert!(asks_open(&normalize(q)), "{q}");
        }
        for q in ["週末可以下單嗎", "過年前要賣嗎", "連假前要賣嗎", "明天會漲嗎", "開盤買還是收盤買", "過年開始買股票好嗎"] {
            assert!(!asks_open(&normalize(q)), "{q}");
        }
        let dir = std::env::temp_dir().join(format!("fincial-open-days-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let off = |d: &str, n: &str| (d.to_string(), json!(n));
        let days: serde_json::Map<String, Value> = [
            off("2026-12-25", "行憲紀念日"), off("2027-01-01", "中華民國開國紀念日"), off("2027-02-02", "市場無交易，僅辦理結算交割作業。"), off("2027-02-03", "市場無交易，僅辦理結算交割作業。"),
            off("2027-02-04", "農曆除夕及春節"), off("2027-02-05", "農曆除夕及春節"), off("2027-02-08", "農曆除夕及春節"), off("2027-02-09", "農曆除夕及春節"), off("2027-02-10", "農曆除夕及春節"),
        ]
        .into_iter()
        .collect();
        let all: Vec<&String> = days.keys().collect();
        std::fs::write(dir.join(crate::health::HOLIDAYS_FILE), json!({"holidays": all, "scheduled": days}).to_string()).unwrap();
        let mut b = brain();
        b.dir = Some(dir.clone());
        let at = |d: u32, h: u32| NaiveDate::from_ymd_opt(2026, 12, d).unwrap().and_hms_opt(h, 0, 0).unwrap();
        let say = |q: &str, t: NaiveDateTime| b.open_days(&normalize(q), t).unwrap().headline;
        assert_eq!(say("明天有開盤嗎", at(26, 22)), "12/27（日）不開盤，下一個開盤日是 12/28（一）。");
        assert_eq!(say("12/28 有開盤嗎", at(26, 22)), "12/28（一）有開盤。");
        assert_eq!(say("1/1 有開盤嗎", at(26, 22)), "1/1（五）不開盤，下一個開盤日是 1/4（一）。");
        assert_eq!(say("過年股市開到哪一天", at(26, 22)), "過年前最後一個交易日是 2/1（一），2/11（四）開紅盤，中間不開盤。");
        // 還沒開盤的早上，下一個開盤日就是今天；開盤以後是下一天
        assert_eq!(say("什麼時候休市", at(28, 8)), "下一次休市是 1/1（五）元旦。下一個開盤日是 12/28（一）。");
        assert_eq!(say("什麼時候休市", at(28, 10)), "下一次休市是 1/1（五）元旦。下一個開盤日是 12/29（二）。");
        let r = b.open_days(&normalize("什麼時候休市"), at(26, 22)).unwrap();
        let days: Vec<&str> = r.sections[1].facts.iter().map(|f| f.label.as_str()).collect();
        assert_eq!(days, ["1/1（五）", "2/2（二）到 2/10（三）"]);
        assert!(b.open_days(&normalize("大盤現在怎樣"), at(26, 22)).is_none());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn answers_first_and_says_what_was_not_tested() {
        let mut b = brain();
        let of = |b: &Brain, q: &str| b.ask(q, &BrainCtx::default());
        assert!(of(&b, "你好").headline.starts_with("你好。") && of(&b, "謝謝").headline.starts_with("不客氣"));
        assert!(of(&b, "你可以幫我下單嗎").headline.starts_with("不行，我不會下單"));
        assert!(of(&b, "資料到哪一天").headline.starts_with("到 3/5（五）收盤。下一次更新：3/8（一）晚上"), "{}", of(&b, "資料到哪一天").headline);
        assert!(text(&of(&b, "名單是怎麼挑的")).contains("看好的 62% 會漲"), "{}", text(&of(&b, "名單是怎麼挑的")));
        assert!(of(&b, "為什麼只放 40%").headline.contains("現在 40% 買股票，剩下的 60% 先留現金"), "{}", of(&b, "為什麼只放 40%").headline);
        assert!(of(&b, "2022 年表現怎樣").headline == "2022 年年初開始照單子做，到年底賺 15.8%；同一段時間直接放 0050 賠 19.3%。", "{}", of(&b, "2022 年表現怎樣").headline);
        assert_eq!(of(&b, "每一年照單子做賺多少").headline, "2016～2026 年照單子做，10 年賺、1 年賠；和直接放 0050 比，8 年賺得比較多、3 年（2020、2024、2026）賺得比較少。");
        // 去年：2027 年問的是 2026 年
        assert!(of(&b, "去年照這樣做會賺多少").headline.starts_with("2026 年年初開始照單子做，到 12/23 賠 0.6%；同一段時間直接放 0050 賺 31.0%"), "{}", of(&b, "去年照這樣做會賺多少").headline);
        assert!(of(&b, "2008 年照名單買賺多少").headline.contains("沒有 2008 年的成績"));
        assert!(of(&b, "系統有賺錢嗎").headline.starts_with("還不知道"), "{}", of(&b, "系統有賺錢嗎").headline);
        assert!(text(&of(&b, "定期定額好不好")).contains("沒有檢驗過"));
        // 名單的變化：新進的、離開的、買了的人怎麼做
        b.wt = json!({"as_of": "2027-03-05", "directional": {
            "top": [{"stock_id": "2330", "stock_name": "台積電", "side": "看多", "new": true}, {"stock_id": "2317", "stock_name": "鴻海", "side": "看空", "new": false}],
            "gone": [{"stock_id": "L1", "stock_name": "L1公司", "side": "看多"}]}});
        let r = of(&b, "今天的名單有哪些變化");
        assert_eq!(r.headline, "看好名單新進 1 檔（2330 台積電），離開 1 檔（L1 L1公司）。");
        assert!(text(&r).contains("手上有照名單買的 L1 L1公司：3/8（一）開盤賣"), "{}", text(&r));
        assert!(text(&r).contains("沒有新進的，沒有離開的。"));
        // 每一題的第一句都先回答，而且漲跌兩邊都寫
        let light = text(&of(&b, "綠燈要賣嗎"));
        assert!(light.starts_with("看它在不在不看好名單"), "{light}");
    }

    #[test]
    fn the_core_ai_says_its_generation_and_progress() {
        let dir = std::env::temp_dir().join(format!("fincial-about-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("library_mind")).unwrap();
        std::fs::write(dir.join(crate::stockthink::night::OUT), json!({"generation": {"number": 3, "born": "2027-02-01"}, "tried": 1_500_000, "a_night": 400, "exam": {"good_up": [0.601, 0.626], "from": 2020, "days": 334}}).to_string()).unwrap();
        let exam = "用沒看過的問題考，正確的段落排在前 3 名的：用一般人的說法問投資（191 題）18.3% → 45.0%、用一般人的說法問各種書（744 題）20.8% → 35.8%";
        std::fs::write(dir.join("library_mind/mind.json"), json!({"generation": 1, "adopted_at": "2026-12-26 10:16", "exam": exam}).to_string()).unwrap();
        std::fs::write(dir.join("live_review.json"), json!({"since": "2026-12-02", "paper": [{"cum": 0.02}, {"cum": -0.05, "ready_by": "2027-06-02"}, {"cum": -0.01, "retired": true}]}).to_string()).unwrap();
        let mut b = brain();
        b.dir = Some(dir.clone());
        let r = b.ask("核心 AI 進化到第幾代", &BrainCtx::default());
        assert!(r.kind == "library" && r.headline.starts_with("核心 AI 分兩個：挑股票的第 3 代"), "{}", r.headline);
        assert!(text(&r).contains("第 3 代（2027 年 2/1 換的）；一共想過 150 萬個公式"), "{}", text(&r));
        let r = b.ask("核心 AI 變聰明了嗎", &BrainCtx::default());
        assert_eq!(r.headline, "有進步：挑股票，看好的 10 檔一個月後會漲的從 60.1% 變成 62.6%；找書，一般人的問法找得到答案的從 18.3% 變成 45.0%。");
        assert!(text(&b.ask("紙上交易賺多少", &BrainCtx::default())).contains("2 套規則裡 1 套目前是賺的、1 套是賠的；時間還太短，最早 2027 年 6 月才看得出好壞"));
        std::fs::remove_dir_all(dir).unwrap();
    }
}

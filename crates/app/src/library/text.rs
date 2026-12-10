//! 書庫的文字處理（任何語言）：字元正規化、切詞、切句、切段、找章節、判斷語言。
//!
//! - 沒有空格的文字（中文、日文、韓文、泰文等）每兩個字一組；有空格的文字（英文等拼音文字）照單字、轉小寫。
//! - 簡體、日文新字體和常見異體字都換成繁體再比（[`fold`]），所以簡體書、日文書可以用繁體問。

use std::collections::HashMap;
use std::sync::LazyLock;

/// 書裡常見、和繁體不同的字（簡體、日文新字體、異體 → 繁體），每組兩個字；大腦原本的對照
/// （`brain::VARIANT_FROM`／`VARIANT_TO`）也一起用，重複的照大腦的。
const EXTRA_PAIRS: &str = "过過 来來 开開 闭閉 门門 无無 专專 丛叢 丝絲 丢丟 严嚴 丧喪 丰豐 临臨 丽麗 举舉 乌烏 乐樂 乔喬 乡鄉 \
乱亂 争爭 于於 云雲 亚亞 亩畝 亲親 仅僅 从從 仑侖 仓倉 仪儀 众眾 伞傘 伟偉 传傳 伤傷 伦倫 伪偽 体體 余餘 佣傭 侠俠 侣侶 \
侦偵 侧側 侨僑 俭儉 债債 倾傾 偿償 储儲 儿兒 兑兌 党黨 兰蘭 养養 兽獸 冈岡 册冊 写寫 军軍 农農 冯馮 决決 况況 冻凍 净淨 \
凉涼 减減 凑湊 凤鳳 凭憑 凯凱 击擊 划劃 刘劉 刚剛 创創 删刪 刹剎 剂劑 剑劍 剧劇 劝勸 办辦 务務 励勵 劲勁 劳勞 勋勳 匀勻 \
区區 医醫 协協 卢盧 卫衛 却卻 厂廠 厅廳 厉厲 压壓 厌厭 县縣 参參 叙敘 叠疊 叶葉 叹嘆 吓嚇 吕呂 听聽 启啟 吴吳 员員 呜嗚 \
咏詠 响響 哑啞 唤喚 喷噴 团團 园園 围圍 圆圓 圣聖 块塊 坚堅 坛壇 坝壩 坟墳 坠墜 垄壟 垒壘 执執 扩擴 扫掃 扬揚 扰擾 抚撫 \
抛拋 抢搶 护護 担擔 拟擬 拢攏 拥擁 拦攔 拨撥 挂掛 挡擋 挣掙 挤擠 挥揮 捞撈 捡撿 换換 掷擲 揽攬 搁擱 搅攪 携攜 摄攝 摆擺 \
摇搖 摊攤 撑撐 敌敵 敛斂 斋齋 斩斬 断斷 旧舊 旷曠 昼晝 显顯 晋晉 晒曬 晓曉 晕暈 暂暫 杀殺 杂雜 杨楊 杰傑 构構 枪槍 枫楓 \
柜櫃 栈棧 栋棟 栏欄 树樹 桥橋 梦夢 楼樓 欢歡 欧歐 歼殲 残殘 殴毆 毁毀 毕畢 毙斃 气氣 汇匯 汉漢 汤湯 沟溝 沪滬 泪淚 泻瀉 \
泼潑 泽澤 洁潔 洒灑 浆漿 济濟 浑渾 浓濃 涂塗 涛濤 润潤 涤滌 渊淵 渐漸 渔漁 温溫 湿濕 溃潰 滚滾 满滿 滤濾 滥濫 滨濱 滩灘 \
潜潛 澜瀾 灭滅 灵靈 灾災 炉爐 炼煉 烂爛 烛燭 烟煙 烦煩 烧燒 热熱 焕煥 爱愛 爷爺 牵牽 犹猶 狭狹 狮獅 猎獵 猪豬 猫貓 献獻 \
环環 玛瑪 琐瑣 画畫 畅暢 疗療 疯瘋 盖蓋 盐鹽 监監 睁睜 矫矯 矿礦 砖磚 础礎 碍礙 祸禍 离離 称稱 税稅 穷窮 窃竊 窝窩 竞競 \
笼籠 筑築 简簡 签簽 纠糾 纪紀 约約 纯純 纲綱 纳納 纵縱 纷紛 纸紙 纹紋 纺紡 细細 织織 终終 经經 绑綁 绕繞 绘繪 给給 络絡 \
绝絕 继繼 绪緒 续續 维維 绵綿 综綜 缓緩 编編 缘緣 缩縮 缴繳 网網 罗羅 罚罰 罢罷 职職 聪聰 肃肅 肠腸 肤膚 肿腫 胀脹 胁脅 \
胜勝 脉脈 脑腦 脚腳 脱脫 脸臉 舰艦 舱艙 艰艱 艺藝 节節 芦蘆 苍蒼 苹蘋 茎莖 荐薦 荡蕩 荣榮 药藥 获獲 萝蘿 营營 萧蕭 虏虜 \
虑慮 虽雖 蚀蝕 蚁蟻 补補 衬襯 装裝 见見 视視 览覽 觉覺 誉譽 计計 订訂 讨討 让讓 议議 讯訊 记記 讲講 许許 论論 设設 访訪 \
评評 识識 诉訴 诊診 词詞 译譯 诗詩 诚誠 话話 询詢 详詳 语語 误誤 诸諸 课課 调調 谈談 谋謀 谓謂 谢謝 谨謹 谱譜 贝貝 负負 \
贡貢 责責 贤賢 货貨 质質 贪貪 贫貧 贯貫 贴貼 贷貸 费費 贺賀 赋賦 赌賭 赏賞 赖賴 赛賽 赞贊 赠贈 赵趙 跃躍 践踐 车車 轨軌 \
轮輪 软軟 轻輕 载載 较較 辅輔 辆輛 辈輩 辉輝 辞辭 辩辯 迁遷 迈邁 运運 远遠 违違 连連 迟遲 适適 递遞 逻邏 遗遺 邮郵 邻鄰 \
郑鄭 鉴鑑 针針 钟鐘 钢鋼 铁鐵 铜銅 铝鋁 银銀 铺鋪 链鏈 销銷 锁鎖 锅鍋 锋鋒 锦錦 键鍵 镇鎮 镜鏡 闪閃 闯闖 闲閒 闹鬧 闻聞 \
阁閣 阅閱 阔闊 队隊 阳陽 阴陰 阵陣 阶階 陆陸 陈陳 隐隱 难難 雾霧 静靜 韩韓 页頁 顶頂 项項 顺順 须須 顾顧 顿頓 领領 频頻 \
颗顆 额額 颜顏 飞飛 饭飯 饮飲 饰飾 馆館 马馬 驱驅 驶駛 驻駐 驾駕 骂罵 骑騎 骗騙 鱼魚 鲁魯 鲜鮮 鸟鳥 鸡雞 鸣鳴 麦麥 齐齊 \
齿齒 龙龍 龟龜 复復 複復 曆歷 里裡 裏裡 彙匯 穫獲 籤簽 儘盡 尽盡 总總 处處 层層 态態 惯慣 惧懼 导導 带帶 将將 尔爾 琼瓊 \
纽紐 录錄 审審 户戶 赎贖 币幣 杠槓 杆桿 备備 槛檻 \
価價 売賣 経經 済濟 総總 収收 営營 産產 険險 戦戰 歴歷 気氣 実實 関關 発發 変變 図圖 単單 数數 対對 広廣 応應 円圓 銭錢 \
鉄鐵 読讀 検檢 験驗 帰歸 転轉 伝傳 様樣 楽樂 拡擴 圧壓 帯帶 覚覺 観觀 訳譯 豊豐 辺邊 雑雜 頼賴 顕顯 黒黑 両兩 効效 労勞 \
団團 増增 壊壞 奨獎 宝寶 専專 従從 悪惡 払拂 抜拔 拠據 挙舉 歓歡 歩步 毎每 満滿 状狀 穏穩 継繼 続續 縦縱 聴聽 脳腦 芸藝 \
薬藥 覧覽 触觸 譲讓 賛贊 軽輕 遅遲 郷鄉 釈釋 闘鬥 隠隱 駆驅 騒騷 黙默 齢齡 鶏雞";

static FOLD: LazyLock<HashMap<char, char>> = LazyLock::new(|| {
    let mut m: HashMap<char, char> = HashMap::new();
    for pair in EXTRA_PAIRS.split_whitespace() {
        let mut it = pair.chars();
        if let (Some(a), Some(b), None) = (it.next(), it.next(), it.next()) {
            m.insert(a, b);
        }
    }
    for (a, b) in crate::brain::VARIANT_FROM.chars().zip(crate::brain::VARIANT_TO.chars()) {
        m.insert(a, b);
    }
    m
});

/// 只有繁體才用的字（對照表換成的字、本身不是要換的字）：判斷繁體或簡體用
static TRAD: LazyLock<std::collections::HashSet<char>> =
    LazyLock::new(|| FOLD.values().copied().filter(|c| !FOLD.contains_key(c)).collect());

/// 一個字的比對用寫法：全形英數字轉半形、轉小寫、簡體和日文新字體轉繁體。
pub fn fold(c: char) -> char {
    let c = match c {
        '\u{FF01}'..='\u{FF5E}' => char::from_u32(c as u32 - 0xFEE0).unwrap_or(c),
        '\u{3000}' | '\u{00A0}' => ' ',
        _ => c,
    };
    if c.is_ascii() {
        return c.to_ascii_lowercase();
    }
    if let Some(&t) = FOLD.get(&c) {
        return t;
    }
    let mut l = c.to_lowercase();
    match (l.next(), l.next()) {
        (Some(x), None) => x,
        _ => c,
    }
}

pub fn fold_str(s: &str) -> String {
    s.chars().map(fold).collect()
}

/// 字的種類：沒有空格的文字（Dense：中、日、韓、泰…）、拼音文字的字母、數字、其他（標點、空白）。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Han,
    Kana,
    Hangul,
    /// 泰文、寮文、緬甸文、高棉文（字和字之間沒有空格）
    Thai,
    Letter,
    Digit,
    Other,
}

pub fn kind(c: char) -> Kind {
    match c as u32 {
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF | 0x20000..=0x2FA1F => Kind::Han,
        0x3040..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9F => Kind::Kana,
        0xAC00..=0xD7AF | 0x1100..=0x11FF | 0x3130..=0x318F => Kind::Hangul,
        0x0E00..=0x0EFF | 0x1000..=0x109F | 0x1780..=0x17FF => Kind::Thai,
        _ if c.is_ascii_digit() => Kind::Digit,
        _ if c.is_alphabetic() => Kind::Letter,
        _ => Kind::Other,
    }
}

pub fn is_dense(c: char) -> bool {
    matches!(kind(c), Kind::Han | Kind::Kana | Kind::Hangul | Kind::Thai)
}

/// 英文常用虛詞：不當成搜尋的詞
const EN_STOP: &[&str] = &[
    "the", "a", "an", "of", "to", "in", "and", "or", "is", "are", "was", "were", "be", "been", "being", "for", "on", "that", "this", "these",
    "those", "with", "as", "by", "it", "its", "at", "from", "but", "not", "no", "can", "will", "would", "should", "could", "may", "might",
    "must", "have", "has", "had", "do", "does", "did", "so", "if", "then", "than", "there", "their", "they", "them", "he", "she", "his",
    "her", "we", "our", "you", "your", "i", "me", "my", "which", "who", "whom", "what", "when", "where", "why", "how", "all", "any", "each",
    "more", "most", "other", "some", "such", "only", "own", "same", "too", "very", "just", "also", "into", "over", "under", "again", "once",
    "here", "about", "between", "through", "during", "before", "after", "above", "below", "up", "down", "out", "off", "s", "t",
];

pub fn is_en_stop(w: &str) -> bool {
    EN_STOP.contains(&w)
}

/// 英文字的簡單詞幹：去掉所有格和複數的 s。
fn stem(w: &str) -> String {
    let w = w.strip_suffix("'s").unwrap_or(w);
    let n = w.chars().count();
    if n > 4 && w.ends_with("ies") {
        format!("{}y", &w[..w.len() - 3])
    } else if n > 3 && w.ends_with('s') && !w.ends_with("ss") && !w.ends_with("us") && !w.ends_with("is") {
        w[..w.len() - 1].to_string()
    } else {
        w.to_string()
    }
}

/// 切詞（任何語言）：沒有空格的文字每兩個字一組（只有一個字時就是那個字），拼音文字照單字（去掉虛詞、簡單詞幹），數字照整串。
pub fn tokens(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut dense: Vec<char> = Vec::new();
    let mut word = String::new();
    fn flush_dense(dense: &mut Vec<char>, out: &mut Vec<String>) {
        match dense.len() {
            0 => {}
            1 => out.push(dense[0].to_string()),
            _ => out.extend(dense.windows(2).map(|w| w.iter().collect::<String>())),
        }
        dense.clear();
    }
    fn flush_word(word: &mut String, out: &mut Vec<String>) {
        if !word.is_empty() && !is_en_stop(word) {
            out.push(stem(word));
        }
        word.clear();
    }
    for c in text.chars().map(fold) {
        match kind(c) {
            Kind::Han | Kind::Kana | Kind::Hangul | Kind::Thai => {
                flush_word(&mut word, &mut out);
                dense.push(c);
            }
            Kind::Letter | Kind::Digit => {
                flush_dense(&mut dense, &mut out);
                word.push(c);
            }
            Kind::Other if c == '\'' && !word.is_empty() => word.push(c),
            Kind::Other => {
                flush_dense(&mut dense, &mut out);
                flush_word(&mut word, &mut out);
            }
        }
    }
    flush_dense(&mut dense, &mut out);
    flush_word(&mut word, &mut out);
    out
}

/// 英文縮寫：後面的句點不是句子結束
const ABBREV: &[&str] = &["mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e", "no", "fig", "inc", "ltd", "co", "jr", "sr", "u.s", "p", "pp", "vol"];

/// 切句：句號、問號、驚嘆號、分號（全形半形都算）和換行；英文的句點要後面是空白、前面不是縮寫或單一大寫字母。
pub fn sentences(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut i = 0;
    let push = |cur: &mut String, out: &mut Vec<String>| {
        let s = cur.trim();
        if !s.is_empty() {
            out.push(s.to_string());
        }
        cur.clear();
    };
    while i < chars.len() {
        let c = chars[i];
        if c == '\n' || c == '\r' {
            push(&mut cur, &mut out);
            i += 1;
            continue;
        }
        cur.push(c);
        let end = match c {
            '。' | '！' | '？' | '!' | '?' | '；' | ';' | '｡' => true,
            '.' => {
                let next_space = match chars.get(i + 1) {
                    None => true,
                    Some(n) if n.is_whitespace() => true,
                    Some('"' | '”' | '’' | ')') => chars.get(i + 2).is_none_or(|m| m.is_whitespace()),
                    _ => false,
                };
                let word: String = cur[..cur.len() - 1].chars().rev().take_while(|c| c.is_alphanumeric() || *c == '.').collect::<Vec<_>>().into_iter().rev().collect();
                let lower = word.to_lowercase();
                let initial = word.chars().count() == 1 && word.chars().all(|c| c.is_uppercase());
                next_space && !ABBREV.contains(&lower.as_str()) && !initial && !word.chars().all(|c| c.is_ascii_digit()) || (next_space && word.is_empty())
            }
            _ => false,
        };
        i += 1;
        if end {
            while let Some(&n) = chars.get(i) {
                if matches!(n, '」' | '』' | '”' | '"' | '’' | '）' | ')' | '》' | '〉') {
                    cur.push(n);
                    i += 1;
                } else {
                    break;
                }
            }
            push(&mut cur, &mut out);
        }
    }
    push(&mut cur, &mut out);
    out
}

/// 一個段落（還沒切成搜尋用的段）：文字、是不是標題、在第幾頁（1 起；0＝不知道）
#[derive(Debug, Clone, PartialEq)]
pub struct Para {
    pub text: String,
    pub heading: bool,
    pub page: usize,
}

const HEADING_UNITS: &[char] = &['章', '節', '篇', '部', '回', '卷', '講', '課', '集'];
const NUMERAL_CHARS: &str = "一二三四五六七八九十百千零〇兩0123456789０１２３４５６７８９";
const WHOLE_HEADINGS: &[&str] = &[
    "序", "序言", "前言", "導論", "導言", "引言", "結論", "結語", "後記", "附錄", "致謝", "推薦序", "自序", "譯者序", "導讀", "總結", "尾聲", "楔子",
    "はじめに", "おわりに", "まえがき", "あとがき",
];
const EN_HEADINGS: &[&str] =
    &["chapter", "part", "section", "appendix", "introduction", "preface", "prologue", "epilogue", "conclusion", "foreword", "afterword", "lesson"];

/// 章節標題去掉前面的編號，剩下的當問題（第 12 節的標題題）：
/// 「第三章 安全邊際」→「安全邊際」、「12.2 Reading a File」→「Reading a File」、「Chapter 4: Data Types」→「Data Types」、
/// 「IV. 結論」→「結論」、「一、緒論」→「緒論」、「## 3.2 Data Types」→「Data Types」。沒有編號的原樣回傳（去掉前後空白）
pub fn strip_numbering(title: &str) -> String {
    const EN_NUMBERED: &[&str] = &["chapter", "part", "section", "lesson", "appendix", "unit", "volume", "book", "step"];
    let punct = |c: char| c.is_whitespace() || "#、.．:：-—–)）(（[]【】·•*".contains(c);
    // 開頭的數字（12、12.2、3.）：後面要是空白、標點或結尾才算編號（「3D 列印」不是）
    let digits = |s: &str| -> Option<usize> {
        let n: usize = s.chars().take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '．') || ('０'..='９').contains(c)).map(char::len_utf8).sum();
        (n > 0 && s[..n].chars().next().is_some_and(|c| c.is_ascii_digit() || ('０'..='９').contains(&c)) && s[n..].chars().next().is_none_or(punct)).then_some(n)
    };
    // 羅馬數字（IV、iv）：`strict` 時後面要接「.」或「)」（「I am」不是編號）
    let roman = |s: &str, strict: bool| -> Option<usize> {
        let n: usize = s.chars().take_while(|c| "IVXLCDMivxlcdm".contains(*c)).map(char::len_utf8).sum();
        let ok_case = s[..n].chars().all(|c| c.is_ascii_uppercase()) || s[..n].chars().all(|c| c.is_ascii_lowercase());
        let next = s[n..].chars().next();
        let ok_next = if strict { matches!(next, Some('.' | ')' | '）')) } else { next.is_none_or(punct) };
        (n > 0 && n <= 6 && ok_case && ok_next).then_some(n)
    };
    let mut s: &str = title.trim_start_matches(punct);
    for _ in 0..4 {
        let before = s;
        // 第三章、第 12 節
        if let Some(rest) = s.strip_prefix('第') {
            let n: usize = rest.chars().take_while(|c| NUMERAL_CHARS.contains(*c) || *c == ' ').map(char::len_utf8).sum();
            if !rest[..n].trim().is_empty()
                && let Some(u) = rest[n..].chars().next().filter(|c| HEADING_UNITS.contains(c))
            {
                s = &rest[n + u.len_utf8()..];
            }
        }
        // Chapter 4、Part II、Section 3.1
        for w in EN_NUMBERED {
            if s.get(..w.len()).is_some_and(|p| p.eq_ignore_ascii_case(w)) && s[w.len()..].starts_with(char::is_whitespace) {
                let rest = s[w.len()..].trim_start();
                if let Some(n) = digits(rest).or_else(|| roman(rest, false)) {
                    s = &rest[n..];
                }
                break;
            }
        }
        // 12.2、3.、IV.、一、
        if let Some(n) = digits(s).or_else(|| roman(s, true)) {
            s = &s[n..];
        } else {
            let n: usize = s.chars().take_while(|c| "一二三四五六七八九十百".contains(*c)).map(char::len_utf8).sum();
            if n > 0 && matches!(s[n..].chars().next(), Some('、' | '.' | '．')) {
                s = &s[n..];
            }
        }
        s = s.trim_start_matches(punct);
        if s == before {
            break;
        }
    }
    s.trim().to_string()
}

/// 這一行像不像標題（章節名稱）。
pub fn is_heading(line: &str) -> bool {
    let t = line.trim();
    let n = t.chars().count();
    if n == 0 || n > 60 {
        return false;
    }
    let f = fold_str(t);
    // Markdown 的標題：1–6 個 # 後面空一格（「#![allow(unused)]」「#[derive(Debug)]」這類程式碼不是標題，2026-12-10 讀 Rust 的書時發現）
    let hashes = f.chars().take_while(|c| *c == '#').count();
    if hashes > 0 {
        return hashes <= 6 && f[hashes..].starts_with(' ') && !f[hashes..].trim().is_empty();
    }
    if matches!(t.chars().last(), Some('。' | '，' | ',' | '；' | ';' | '：' | ':' | '、')) {
        return false;
    }
    // 第三章、第 12 節、第一部
    if let Some(rest) = f.strip_prefix('第') {
        let rest = rest.trim_start();
        let num: String = rest.chars().take_while(|c| NUMERAL_CHARS.contains(*c) || *c == ' ').collect();
        if !num.trim().is_empty() && rest[num.len()..].chars().next().is_some_and(|c| HEADING_UNITS.contains(&c)) {
            return true;
        }
    }
    // 韓文「제 3 장」
    if let Some(rest) = t.strip_prefix('제') {
        let rest = rest.trim_start();
        let num: String = rest.chars().take_while(|c| c.is_ascii_digit() || *c == ' ').collect();
        if !num.trim().is_empty() && rest[num.len()..].starts_with('장') {
            return true;
        }
    }
    if WHOLE_HEADINGS.contains(&f.as_str()) {
        return true;
    }
    let lower = t.to_lowercase();
    for w in EN_HEADINGS {
        let Some(rest) = lower.strip_prefix(w) else { continue };
        if !(rest.is_empty() || rest.starts_with([' ', ':', '.']) || rest.starts_with(|c: char| c.is_ascii_digit())) {
            continue;
        }
        let rest = rest.trim_start_matches([' ', ':', '.']);
        let numbered = ["chapter", "part", "section", "lesson", "appendix"].contains(w);
        if rest.is_empty() || (numbered && numbered_word(rest)) || (!numbered && (rest.starts_with(['-', '—']) || title_like(t.get(w.len()..).unwrap_or("")))) {
            return true;
        }
    }
    // 「1.2 價值投資」「3 The Market」：短、數字開頭、後面有字
    if n <= 30 && t.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        let head: String = t.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect();
        let rest = t[head.len()..].trim_start();
        let letters = rest.chars().filter(|c| c.is_alphabetic()).count();
        let dense = rest.chars().any(is_dense);
        let shape = if dense { !rest.starts_with(|c: char| MEASURE.contains(c)) } else { title_like(rest) };
        if head.len() <= 6 && !head.ends_with("..") && letters >= 2 && !rest.contains(['。', '，', ',']) && !rest.starts_with(['%', '％']) && shape {
            return true;
        }
    }
    // 「一、價值投資」
    if n <= 25 {
        let head: String = t.chars().take_while(|c| "一二三四五六七八九十".contains(*c)).collect();
        if !head.is_empty() && head.chars().count() <= 3 && t[head.len()..].starts_with(['、', '．', '.']) {
            return true;
        }
    }
    false
}

/// 數字後面接這些字的是數量、日期，不是章節編號（「2015 年」「3 倍」「5 檔」）
const MEASURE: &str = "年月日天週周季倍元塊個檔張次點成萬億兆人家種項分秒號期股支名位歲本篇頁%％";

/// 「Chapter 3」「Part II」「Appendix A」「Part One」：關鍵字後面是編號
fn numbered_word(rest: &str) -> bool {
    let first = rest.split([' ', ':', '.']).next().unwrap_or("");
    let roman = !first.is_empty() && first.chars().all(|c| "ivxlcdm".contains(c)) && first.len() <= 6;
    let words = ["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve", "first", "second", "third", "fourth", "fifth"];
    first.starts_with(|c: char| c.is_ascii_digit()) || roman || (first.len() == 1 && first.chars().all(|c| c.is_ascii_alphabetic())) || words.contains(&first)
}

/// 像英文標題：8 個字以內、第一個字大寫、4 個字母以上的字大多大寫開頭、中間沒有句讀
fn title_like(rest: &str) -> bool {
    let r = rest.trim_start_matches([' ', ':', '.', '-', '—']).trim();
    let words: Vec<&str> = r.split_whitespace().collect();
    if words.is_empty() || words.len() > 8 || r.contains([',', ';']) || !r.starts_with(|c: char| c.is_uppercase() || c.is_ascii_digit()) {
        return false;
    }
    let long: Vec<&&str> = words.iter().filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 4).collect();
    long.is_empty() || long.iter().filter(|w| w.starts_with(char::is_uppercase)).count() * 10 >= long.len() * 6
}

/// 寬度：中日韓的字算 2，其他算 1（判斷 PDF 一行是不是比平常短）
fn width(s: &str) -> usize {
    s.chars().map(|c| if is_dense(c) { 2 } else { 1 }).sum()
}

fn ends_sentence(s: &str) -> bool {
    matches!(s.trim_end().chars().last(), Some('。' | '！' | '？' | '.' | '!' | '?' | '」' | '”' | '"' | '』' | '：' | ':' | ')' | '）'))
}

/// 每一頁（或一份文字）切成段落：空行、縮排開頭的行、標題的前後換段；PDF 折行的接回去
/// （中日韓直接接，英文加空白，行尾連字號去掉）。一行比平常短而且是句子結尾也換段。
/// 一頁有 6 個以上像標題的行、而且占四成以上，當成目錄頁，不當標題。
pub fn paragraphs(pages: &[String]) -> Vec<Para> {
    let mut out = Vec::new();
    for (pi, page) in pages.iter().enumerate() {
        let lines: Vec<&str> = page.lines().collect();
        let nonempty: Vec<&str> = lines.iter().copied().filter(|l| !l.trim().is_empty()).collect();
        let heads = nonempty.iter().filter(|l| is_heading(l)).count();
        let toc = heads >= 6 && heads * 10 >= nonempty.len() * 4;
        let mut widths: Vec<usize> = nonempty.iter().map(|l| width(l.trim())).collect();
        widths.sort_unstable();
        let typical = widths.get(widths.len() * 8 / 10).copied().unwrap_or(0);
        let mut cur = String::new();
        let flush = |cur: &mut String, out: &mut Vec<Para>| {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(Para { text: t.to_string(), heading: false, page: pi + 1 });
            }
            cur.clear();
        };
        for line in &lines {
            let raw = line.trim_end();
            let t = raw.trim();
            if t.is_empty() {
                flush(&mut cur, &mut out);
                continue;
            }
            if !toc && is_heading(t) {
                flush(&mut cur, &mut out);
                out.push(Para { text: t.trim_start_matches('#').trim().to_string(), heading: true, page: pi + 1 });
                continue;
            }
            let indented = raw.starts_with("　") || raw.starts_with("  ") || raw.starts_with('\t');
            if indented {
                flush(&mut cur, &mut out);
            }
            if cur.is_empty() {
                cur.push_str(t);
            } else {
                let last = cur.chars().last().unwrap_or(' ');
                let first = t.chars().next().unwrap_or(' ');
                if is_dense(last) || is_dense(first) {
                    cur.push_str(t);
                } else if last == '-' && first.is_lowercase() && cur.chars().rev().nth(1).is_some_and(char::is_alphabetic) {
                    cur.pop();
                    cur.push_str(t);
                } else {
                    cur.push(' ');
                    cur.push_str(t);
                }
            }
            if typical > 0 && width(t) * 4 < typical * 3 && ends_sentence(t) {
                flush(&mut cur, &mut out);
            }
        }
        flush(&mut cur, &mut out);
    }
    out
}

/// 中日韓（沒有空格）的字占所有字母的比例
pub fn dense_share(text: &str) -> f64 {
    let (mut dense, mut letters) = (0usize, 0usize);
    for c in text.chars().take(200_000) {
        match kind(c) {
            Kind::Han | Kind::Kana | Kind::Hangul | Kind::Thai => {
                dense += 1;
                letters += 1;
            }
            Kind::Letter => letters += 1,
            _ => {}
        }
    }
    if letters == 0 { 0.0 } else { dense as f64 / letters as f64 }
}

/// 判斷語言（看字元）：中文（繁體／簡體）、日文、韓文、泰文等、英文、其他拼音文字；兩種都多時寫「中英混合」。
pub fn language(text: &str) -> String {
    let mut n = HashMap::<&str, usize>::new();
    let (mut simp, mut trad) = (0usize, 0usize);
    let mut en_words = 0usize;
    let mut words = 0usize;
    let mut word = String::new();
    for c in text.chars().take(300_000) {
        let k = kind(c);
        let key = match k {
            Kind::Han => {
                if FOLD.contains_key(&c) {
                    simp += 1;
                } else if TRAD.contains(&c) {
                    trad += 1;
                }
                "han"
            }
            Kind::Kana => "kana",
            Kind::Hangul => "hangul",
            Kind::Thai => "thai",
            Kind::Letter => match c as u32 {
                0x0400..=0x04FF => "cyrillic",
                0x0600..=0x06FF => "arabic",
                0x0590..=0x05FF => "hebrew",
                0x0900..=0x0DFF => "indic",
                0x0370..=0x03FF => "greek",
                _ => "latin",
            },
            _ => "",
        };
        if k == Kind::Letter {
            word.extend(c.to_lowercase());
        } else if !word.is_empty() {
            words += 1;
            if ["the", "and", "of", "to", "is", "in", "that", "for"].contains(&word.as_str()) {
                en_words += 1;
            }
            word.clear();
        }
        if !key.is_empty() {
            *n.entry(key).or_default() += 1;
        }
    }
    let total: usize = n.values().sum();
    if total == 0 {
        return "沒有文字".into();
    }
    let share = |k: &str| n.get(k).copied().unwrap_or(0) as f64 / total as f64;
    let latin_name = if words > 0 && en_words * 100 >= words * 4 { "英文" } else { "拼音文字（非英文）" };
    let han_name = if simp > trad { "中文（簡體）" } else { "中文（繁體）" };
    if share("kana") >= 0.05 {
        return "日文".into();
    }
    if share("hangul") >= 0.2 {
        return "韓文".into();
    }
    if share("thai") >= 0.2 {
        return "泰文等（不用空格的文字）".into();
    }
    let han = share("han");
    let latin = share("latin");
    if han >= 0.2 && latin >= 0.2 {
        return format!("{han_name}、{latin_name}混合");
    }
    if han >= 0.2 {
        return han_name.into();
    }
    for (k, name) in [("cyrillic", "俄文等（西里爾字母）"), ("arabic", "阿拉伯文等"), ("hebrew", "希伯來文"), ("indic", "印度文字"), ("greek", "希臘文")] {
        if share(k) >= 0.3 {
            return name.into();
        }
    }
    latin_name.into()
}

/// 截短：最多 `n` 個字，截掉的加「…」
pub fn clip(s: &str, n: usize) -> String {
    let t = s.trim();
    if t.chars().count() <= n {
        t.to_string()
    } else {
        format!("{}…", t.chars().take(n).collect::<String>())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbering_is_stripped_from_chapter_titles() {
        for (t, want) in [
            ("第三章 安全邊際", "安全邊際"),
            ("第 12 節 風險", "風險"),
            ("12.2 Reading a File", "Reading a File"),
            ("## 3.2 Data Types", "Data Types"),
            ("Chapter 4: Data Types", "Data Types"),
            ("CHAPTER IV THE BEGINNING", "THE BEGINNING"),
            ("Part II Overview", "Overview"),
            ("IV. 結論", "結論"),
            ("一、緒論", "緒論"),
            ("(1) 分散投資", "分散投資"),
            ("342      投資指南", "投資指南"),
            ("3D 列印", "3D 列印"),
            ("I am a title", "I am a title"),
            ("一個人的投資", "一個人的投資"),
            ("Rust 1.0", "Rust 1.0"),
            ("Book Review", "Book Review"),
            ("1984", ""),
        ] {
            assert_eq!(strip_numbering(t), want, "{t}");
        }
    }

    #[test]
    fn code_attributes_are_not_headings() {
        assert!(is_heading("# What Is Ownership?") && is_heading("### 3.2 Data Types"));
        assert!(!is_heading("#![allow(unused)]") && !is_heading("#[derive(Debug)]") && !is_heading("#include <stdio.h>"));
        assert!(!is_heading("####### too deep") && !is_heading("# "));
    }

    #[test]
    fn folds_scripts_to_one_form() {
        assert_eq!(fold_str("股价净值比"), "股價淨值比");
        assert_eq!(fold_str("株価収益率"), "株價收益率");
        assert_eq!(fold_str("ＰＥＲ　Ratio"), "per ratio");
        assert_eq!(fold_str("Économie"), "économie");
    }

    #[test]
    fn tokens_for_any_language() {
        assert_eq!(tokens("本益比低"), vec!["本益", "益比", "比低"]);
        assert_eq!(tokens("The P/E ratios of stocks"), vec!["p", "e", "ratio", "stock"]);
        assert_eq!(tokens("股"), vec!["股"]);
        // 簡體和繁體切出一樣的詞
        assert_eq!(tokens("市净率"), tokens("市淨率"));
        // 韓文、日文、泰文也能切
        assert_eq!(tokens("주식 투자"), vec!["주식", "투자"]);
        assert_eq!(tokens("株式投資"), vec!["株式", "式投", "投資"]);
        assert_eq!(tokens("หุ้น").len(), 3);
        assert_eq!(tokens("Акции растут"), vec!["акции", "растут"]);
    }

    #[test]
    fn sentences_split_in_many_languages() {
        let s = sentences("本益比低於15倍。股價淨值比低於1.5倍！Mr. Graham said P/E below 15 is cheap. It is 3.5 times.");
        assert_eq!(s, vec!["本益比低於15倍。", "股價淨值比低於1.5倍！", "Mr. Graham said P/E below 15 is cheap.", "It is 3.5 times."]);
        assert_eq!(sentences("「好嗎？」他說。"), vec!["「好嗎？」", "他說。"]);
    }

    #[test]
    fn headings() {
        for h in ["第三章 價值投資", "第 12 節", "Chapter 3: The Market", "PART II", "1.2 價值投資", "一、安全邊際", "# 標題", "序", "前言", "제 3 장 투자"] {
            assert!(is_heading(h), "{h}");
        }
        for h in ["Part 2", "Appendix A", "Introduction", "Chapter Three", "3 The Intelligent Investor"] {
            assert!(is_heading(h), "{h}");
        }
        for h in [
            "本益比低於 15 倍的股票，長期報酬比較好。",
            "2015 年營收成長",
            "第三季營收",
            "15% 以上",
            "The market is efficient, they say.",
            "Part of the reason stocks rise is that",
            "3 times the earnings of the",
            "Introduction to the idea that prices",
            "5 檔股票",
        ] {
            assert!(!is_heading(h), "{h}");
        }
    }

    #[test]
    fn paragraphs_join_pdf_lines() {
        let page = "第一章 開始\n價值投資是用低於價值的價格買\n進股票的方法。\n　　第二段開始，這段比較\n長。\nThis is an English para-\ngraph that wraps.\n";
        let p = paragraphs(&[page.to_string()]);
        assert_eq!(p[0], Para { text: "第一章 開始".into(), heading: true, page: 1 });
        assert_eq!(p[1].text, "價值投資是用低於價值的價格買進股票的方法。");
        assert_eq!(p[2].text, "第二段開始，這段比較長。");
        assert_eq!(p[3].text, "This is an English paragraph that wraps.");
        // 目錄頁：很多標題行，不當成章節
        let toc = (1..=8).map(|i| format!("第{i}章 主題{i}")).collect::<Vec<_>>().join("\n");
        assert!(paragraphs(&[toc]).iter().all(|p| !p.heading));
    }

    #[test]
    fn languages() {
        assert_eq!(language("價值投資是用低於價值的價格買進股票的方法"), "中文（繁體）");
        assert_eq!(language("价值投资是用低于价值的价格买进股票的方法"), "中文（簡體）");
        assert_eq!(language("株式投資とは、企業の価値を考えることです"), "日文");
        assert_eq!(language("주식 투자는 기업의 가치를 생각하는 것입니다"), "韓文");
        assert_eq!(language("The value of a stock is the present value of its cash flows and that is all"), "英文");
        assert_eq!(language("Стоимость акции равна приведенной стоимости"), "俄文等（西里爾字母）");
    }
}

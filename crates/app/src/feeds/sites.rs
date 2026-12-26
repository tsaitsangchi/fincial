//! 每晚自動讀的網站清單。使用者 2026-12-24 同意：12 個 RSS、AI 造 AI 的公開資料、GitHub 和 Hugging Face、
//! 其他有 AI 研究資料的網站、全球股票操作的研究網站、公開的教科書。只收公開、不用帳號、不用錢，
//! 而且 robots.txt 沒有說「不准拿來訓練 AI」（ai-train=no）的；讀不到、不收的網站和原因寫在 docs/LIBRARY.md。

use super::{Item, Kind, Source};

/// 每晚讀一次的來源
const fn night(kind: Kind, key: &'static str, name: &'static str, url: &'static str, hosts: &'static [&'static str], about: &'static str) -> Source {
    Source { key, name, url, hosts, kind, hourly: false, about, pages: false, found: false }
}

/// 只留最近半天（公告是一天）的來源：每小時也看一次
const fn hour(kind: Kind, key: &'static str, name: &'static str, url: &'static str, hosts: &'static [&'static str], about: &'static str) -> Source {
    Source { key, name, url, hosts, kind, hourly: true, about, pages: false, found: false }
}

use Kind::{Ai, Article, News, Notice, Policy};

#[rustfmt::skip]
pub const SOURCES: &[Source] = &[
    // ---- 台股的公告、新聞、政策
    hour(Notice, "mops", "上市公司重大訊息", "https://openapi.twse.com.tw/v1/opendata/t187ap04_L", &["openapi.twse.com.tw"], "證交所的公開資料，每天早上給前一天的"),
    hour(Notice, "mopsotc", "上櫃公司重大訊息", "https://www.tpex.org.tw/openapi/v1/mopsfin_t187ap04_O", &["www.tpex.org.tw"], "櫃買中心的公開資料，每天早上給前一天的"),
    hour(News, "yahoo", "Yahoo股市", "https://tw.stock.yahoo.com/rss?category=tw-market", &["tw.stock.yahoo.com"], "台股動態"),
    hour(News, "cna", "中央社", "https://feeds.feedburner.com/rsscna/finance", &["feeds.feedburner.com"], "產經證券"),
    hour(News, "ltn", "自由財經", "https://news.ltn.com.tw/rss/business.xml", &["news.ltn.com.tw"], "財經新聞"),
    night(Policy, "cbc", "中央銀行", "https://www.cbc.gov.tw/tw/rss-302-1.xml", &["www.cbc.gov.tw"], "新聞稿：利率、匯率、貨幣供給"),
    night(Policy, "fsc", "金管會", "https://www.fsc.gov.tw/RSS/Messages?serno=201202290009&language=chinese", &["www.fsc.gov.tw"], "新聞稿：股市規定、融資融券、當沖"),
    // ---- 投資教學、交易和預測的研究
    night(Article, "statementdog", "財報狗", "https://blog.statementdog.com/blog/feed", &["blog.statementdog.com", "statementdog.com"], "台股財務分析教學"),
    night(Article, "stockfeel", "股感", "https://www.stockfeel.com.tw/feed/", &["www.stockfeel.com.tw"], "投資知識、產業、總體經濟"),
    night(Article, "footnotes", "The Footnotes Analyst", "https://www.footnotesanalyst.com/feed/", &["www.footnotesanalyst.com"], "怎麼看財報附註（英文，摘要）"),
    night(Article, "damodaran", "Damodaran 教授", "https://aswathdamodaran.blogspot.com/feeds/posts/default", &["aswathdamodaran.blogspot.com"], "公司估價（英文）"),
    night(Article, "alphaarchitect", "Alpha Architect", "https://alphaarchitect.com/feed/", &["alphaarchitect.com"], "選股因子的研究（英文）"),
    night(Article, "quantpedia", "Quantpedia", "https://quantpedia.com/feed/", &["quantpedia.com"], "交易策略的研究（英文，摘要）"),
    night(Article, "quantinsti", "QuantInsti", "https://blog.quantinsti.com/rss/", &["blog.quantinsti.com"], "用程式和機器學習交易的教學（英文）"),
    night(Article, "robotwealth", "Robot Wealth", "https://robotwealth.com/feed/", &["robotwealth.com"], "量化交易怎麼做、怎麼驗（英文）"),
    night(Article, "portopt", "Portfolio Optimizer", "https://portfoliooptimizer.io/feed.xml", &["portfoliooptimizer.io"], "資產配置、波動預測的算法（英文）"),
    night(Article, "carver", "Rob Carver", "https://qoppac.blogspot.com/feeds/posts/default", &["qoppac.blogspot.com"], "系統化交易的實驗（英文）"),
    night(Article, "moontower", "Moontower", "https://moontowermeta.com/feed/", &["moontowermeta.com"], "選擇權和波動（英文）"),
    night(Article, "hyndman", "Rob Hyndman 教授", "https://robjhyndman.com/hyndsight/index.xml", &["robjhyndman.com"], "預測方法（英文）"),
    night(Article, "nyfed", "紐約聯準銀行", "https://libertystreeteconomics.newyorkfed.org/feed/", &["libertystreeteconomics.newyorkfed.org"], "市場和經濟的研究短文（英文）"),
    night(Article, "feds", "美國聯準會", "https://www.federalreserve.gov/feeds/feds_notes.xml", &["www.federalreserve.gov"], "研究短文（英文）"),
    night(Article, "bis", "國際清算銀行", "https://www.bis.org/doclist/wppubls.rss", &["www.bis.org"], "研究論文（英文，摘要）"),
    night(Article, "ecb", "歐洲央行", "https://www.ecb.europa.eu/rss/wppub.html", &["www.ecb.europa.eu"], "研究論文（英文，摘要）"),
    night(Article, "boe", "英格蘭銀行", "https://bankunderground.co.uk/feed/", &["bankunderground.co.uk"], "研究人員寫的短文（英文）"),
    night(Article, "frbsf", "舊金山聯準銀行", "https://www.frbsf.org/feed/", &["www.frbsf.org"], "經濟短文（英文，只收和市場有關的）"),
    // ---- 全球的股票操作研究
    night(Article, "tej", "TEJ 台灣經濟新報", "https://www.tejwin.com/insight-sitemap1.xml", &["www.tejwin.com"], "用台股資料做的策略研究（中文）"),
    night(Article, "finlab", "FinLab", "https://finlab.finance/sitemap.xml", &["finlab.finance"], "台股量化選股（中文）"),
    night(Article, "quantpass", "量化通", "https://quantpass.org/feed/", &["quantpass.org"], "台灣程式交易教學（中文）"),
    night(Article, "mrmarket", "市場先生", "https://rich01.com/feed/", &["rich01.com"], "投資名詞、市場統計（中文）"),
    night(Article, "aqr", "AQR", "https://www.aqr.com/sitemap.xml", &["www.aqr.com"], "選股因子、趨勢、選擇權的論文（美國，英文摘要）"),
    night(Article, "elmwealth", "Elm Wealth", "https://elmwealth.com/feed/", &["elmwealth.com"], "一次該下注多少（美國，英文）"),
    night(Article, "quantitativo", "Quantitativo", "https://www.quantitativo.com/feed", &["www.quantitativo.com"], "照論文重做選股和反轉策略（英文）"),
    night(Article, "quantseeker", "QuantSeeker", "https://www.quantseeker.com/feed", &["www.quantseeker.com"], "每週最新的投資論文整理（英文）"),
    night(Article, "harbourfront", "Harbourfront", "https://harbourfrontquant.substack.com/feed", &["harbourfrontquant.substack.com"], "波動和選擇權的研究整理（英文）"),
    night(Article, "alvarez", "Alvarez Quant Trading", "https://alvarezquanttrading.com/feed/", &["alvarezquanttrading.com"], "短線規則的檢驗（英文）"),
    night(Article, "quantedges", "Quantifiable Edges", "https://quantifiableedges.com/feed/", &["quantifiableedges.com"], "短線走勢的統計（英文）"),
    night(Article, "cxo", "CXO Advisory", "https://www.cxoadvisory.com/feed/", &["www.cxoadvisory.com"], "檢驗選股、擇時的論文（英文，摘要）"),
    night(Article, "verdad", "Verdad", "https://verdadcap.com/archive?format=rss", &["verdadcap.com"], "便宜股、信用和景氣的研究（英文）"),
    night(Article, "bridgeway", "Bridgeway", "https://www.bridgeway.com/feed/", &["www.bridgeway.com", "bridgeway.com"], "小型股、價值股的研究（英文）"),
    night(Article, "swedroe", "Larry Swedroe", "https://larryswedroe.substack.com/feed", &["larryswedroe.substack.com"], "選股因子的論文整理（英文）"),
    night(Article, "klement", "Klement on Investing", "https://klementoninvesting.substack.com/feed", &["klementoninvesting.substack.com"], "一天一篇研究短評（英國，英文）"),
    night(Article, "cfm", "CFM", "https://www.cfm.com/feed/", &["www.cfm.com"], "量化基金的研究（法國，英文）"),
    night(Article, "capitalmind", "Capitalmind", "https://www.capitalmind.in/feed/", &["www.capitalmind.in", "capitalmind.in"], "外資、動能和選股（印度，英文）"),
    night(Article, "capspectator", "The Capital Spectator", "https://www.capitalspectator.com/feed/", &["www.capitalspectator.com"], "景氣和市場風險（英文）"),
    night(Article, "ofdollars", "Of Dollars And Data", "https://ofdollarsanddata.com/feed/", &["ofdollarsanddata.com"], "用資料看長期投資（英文）"),
    // ---- 全球財金論文（標題和摘要）
    night(Article, "jf", "Journal of Finance", "https://onlinelibrary.wiley.com/feed/15406261/most-recent", &["onlinelibrary.wiley.com"], "財金最重要的期刊之一（英文，摘要）"),
    night(Article, "jfutures", "Journal of Futures Markets", "https://onlinelibrary.wiley.com/feed/10969934/most-recent", &["onlinelibrary.wiley.com"], "期貨和選擇權的期刊（英文，摘要）"),
    night(Article, "nepfor", "NEP 預測", "https://nep.repec.org/rss/nep-for.rss.xml", &["nep.repec.org"], "全球新的工作論文：預測（英文，摘要）"),
    night(Article, "nepfmk", "NEP 金融市場", "https://nep.repec.org/rss/nep-fmk.rss.xml", &["nep.repec.org"], "全球新的工作論文：金融市場（英文，摘要）"),
    night(Article, "neprmg", "NEP 風險管理", "https://nep.repec.org/rss/nep-rmg.rss.xml", &["nep.repec.org"], "全球新的工作論文：風險（英文，摘要）"),
    night(Article, "nepmst", "NEP 市場結構", "https://nep.repec.org/rss/nep-mst.rss.xml", &["nep.repec.org"], "全球新的工作論文：買賣單和成交（英文，摘要）"),
    night(Article, "nepcmp", "NEP 計算經濟", "https://nep.repec.org/rss/nep-cmp.rss.xml", &["nep.repec.org"], "全球新的工作論文：用電腦和 AI 做的（英文，摘要）"),
    // ---- 公開的教科書和教學網站：一晚讀多一點，讀完就停
    night(Article, "chartschool", "ChartSchool", "https://chartschool.stockcharts.com/sitemap-pages.xml", &["chartschool.stockcharts.com"], "技術分析百科：線型、指標（StockCharts，英文）"),
    night(Article, "varsity", "Zerodha Varsity", "https://zerodha.com/varsity/chapter-sitemap.xml", &["zerodha.com"], "股票、技術分析、財報、選擇權教科書（印度，英文）"),
    night(Article, "oic", "選擇權產業協會 OIC", "https://www.optionseducation.org/sitemap.xml", &["www.optionseducation.org"], "選擇權教學（美國，英文）"),
    night(Article, "optionalpha", "Option Alpha", "https://optionalpha.com/sitemap.xml", &["optionalpha.com"], "選擇權教學（英文）"),
    night(Article, "tidyfinance", "Tidy Finance", "https://www.tidy-finance.org/sitemap.xml", &["www.tidy-finance.org"], "用程式做財金研究的教科書（英文）"),
    night(Article, "mlfactor", "Machine Learning for Factor Investing", "https://www.mlfactor.com/", &["www.mlfactor.com"], "機器學習選股的教科書（英文）"),
    night(Article, "fpp", "預測：原理與實務", "https://otexts.com/fpp3/", &["otexts.com"], "預測方法的教科書（英文）"),
    night(Article, "quantecon", "QuantEcon", "https://python.quantecon.org/intro.html", &["python.quantecon.org"], "計量經濟、資產定價的教科書（英文）"),
    // ---- AI 公司和開放模型的團隊
    night(Ai, "anthropic", "Anthropic（Claude）", "https://www.anthropic.com/sitemap.xml", &["www.anthropic.com"], "研究文章（英文）"),
    night(Ai, "anthalign", "Anthropic 對齊研究", "https://alignment.anthropic.com/", &["alignment.anthropic.com"], "怎麼訓練、怎麼檢查 AI（英文）"),
    night(Ai, "circuits", "Transformer Circuits", "https://transformer-circuits.pub/feed.xml", &["transformer-circuits.pub"], "看懂模型裡面怎麼想（Anthropic，英文）"),
    night(Ai, "openai", "OpenAI", "https://openai.com/news/rss.xml", &["openai.com"], "研究文章（英文，只有標題和簡介）"),
    night(Ai, "deepmind", "Google DeepMind", "https://deepmind.google/blog/rss.xml", &["deepmind.google"], "研究文章（英文）"),
    night(Ai, "googleresearch", "Google Research", "https://research.google/blog/rss/", &["research.google"], "研究文章（英文）"),
    night(Ai, "microsoft", "微軟研究院", "https://www.microsoft.com/en-us/research/feed/", &["www.microsoft.com"], "研究文章（英文）"),
    night(Ai, "apple", "Apple 機器學習", "https://machinelearning.apple.com/rss.xml", &["machinelearning.apple.com"], "論文摘要（英文）"),
    night(Ai, "amazon", "Amazon Science", "https://www.amazon.science/index.rss", &["www.amazon.science"], "研究文章（英文）"),
    night(Ai, "metaeng", "Meta 工程", "https://engineering.fb.com/category/ml-applications/feed/", &["engineering.fb.com"], "機器學習怎麼用在大系統（英文）"),
    night(Ai, "nvidia", "NVIDIA 技術文章", "https://developer.nvidia.com/blog/feed/", &["developer.nvidia.com"], "訓練、縮小、加速模型（英文）"),
    night(Ai, "ibm", "IBM 研究院", "https://research.ibm.com/rss", &["research.ibm.com"], "小模型、時間序列（英文）"),
    night(Ai, "salesforce", "Salesforce AI 研究", "https://www.salesforce.com/blog/category/ai-research/feed/", &["www.salesforce.com"], "AI 研究（英文）"),
    night(Ai, "mistral", "Mistral AI", "https://mistral.ai/news/rss", &["mistral.ai"], "開放模型（英文）"),
    night(Ai, "cohere", "Cohere 論文", "https://cohere.com/sitemap.xml", &["cohere.com"], "論文摘要（英文）"),
    night(Ai, "deepseek", "DeepSeek", "https://api-docs.deepseek.com/sitemap.xml", &["api-docs.deepseek.com"], "新模型的說明（英文）"),
    night(Ai, "seed", "字節跳動 Seed", "https://seed.bytedance.com/sitemap.xml", &["seed.bytedance.com"], "模型研究（英文）"),
    night(Ai, "allenai", "艾倫 AI 研究所", "https://allenai.org/rss.xml", &["allenai.org"], "完全公開的模型（英文）"),
    night(Ai, "eleuther", "EleutherAI", "https://blog.eleuther.ai/index.xml", &["blog.eleuther.ai"], "開放模型的研究（英文）"),
    night(Ai, "huggingface", "Hugging Face 文章", "https://huggingface.co/blog/feed.xml", &["huggingface.co"], "開放模型的文章（英文）"),
    night(Ai, "together", "Together AI", "https://www.together.ai/blog/rss.xml", &["www.together.ai"], "訓練和加速開放模型（英文）"),
    night(Ai, "thinking", "Thinking Machines", "https://thinkingmachines.ai/sitemap.xml", &["thinkingmachines.ai"], "訓練方法：大模型教小模型、少量調整（英文）"),
    night(Ai, "prime", "Prime Intellect", "https://www.primeintellect.ai/sitemap.xml", &["www.primeintellect.ai"], "大家一起訓練模型（英文）"),
    night(Ai, "liquid", "Liquid AI", "https://www.liquid.ai/sitemap.xml", &["www.liquid.ai"], "很小、很省的模型（英文）"),
    night(Ai, "adaption", "Adaption", "https://adaptionlabs.ai/sitemap.xml", &["adaptionlabs.ai"], "會自己調整的 AI（英文）"),
    night(Ai, "arcprize", "ARC Prize", "https://arcprize.org/sitemap.xml", &["arcprize.org"], "考 AI 會不會舉一反三（英文）"),
    night(Ai, "nixtla", "Nixtla", "https://www.nixtla.io/sitemap.xml", &["www.nixtla.io"], "時間序列預測（英文）"),
    night(Ai, "goodfire", "Goodfire", "https://www.goodfire.com/sitemap-0.xml", &["www.goodfire.com"], "看懂模型裡面怎麼想（英文）"),
    night(Ai, "vllm", "vLLM", "https://vllm.ai/blog/rss.xml", &["vllm.ai"], "讓模型跑得又快又省（英文）"),
    night(Ai, "pytorch", "PyTorch", "https://pytorch.org/feed/", &["pytorch.org"], "訓練工具（英文）"),
    night(Ai, "sakana", "Sakana AI", "https://sakana.ai/feed.xml", &["sakana.ai"], "AI 造 AI 的研究（英文、日文）"),
    // ---- 大學和研究單位
    night(Ai, "bair", "柏克萊 BAIR", "https://bair.berkeley.edu/blog/feed.xml", &["bair.berkeley.edu"], "AI 研究文章（英文）"),
    night(Ai, "cmuml", "卡內基美隆大學", "https://blog.ml.cmu.edu/feed/", &["blog.ml.cmu.edu"], "機器學習研究（英文）"),
    night(Ai, "crfm", "史丹佛 CRFM", "https://crfm.stanford.edu/feed.xml", &["crfm.stanford.edu"], "怎麼考模型（英文）"),
    night(Ai, "mitnews", "麻省理工學院", "https://news.mit.edu/rss/topic/artificial-intelligence2", &["news.mit.edu"], "AI 研究新聞（英文）"),
    night(Ai, "epoch", "Epoch AI", "https://epoch.ai/atom.xml", &["epoch.ai"], "AI 進步多快、用多少資源（英文）"),
    night(Ai, "metr", "METR", "https://metr.org/feed.xml", &["metr.org"], "AI 能自己做多久的事（英文）"),
    night(Ai, "forecastingri", "預測研究所 FRI", "https://forecastingresearch.substack.com/feed", &["forecastingresearch.substack.com"], "怎麼預測得準、AI 和專家誰準（英文）"),
    night(Ai, "aisi", "英國 AI 安全研究院", "https://www.aisi.gov.uk/sitemap.xml", &["www.aisi.gov.uk"], "怎麼考 AI（英文）"),
    night(Ai, "alignforum", "Alignment Forum", "https://www.alignmentforum.org/feed.xml?view=curated-rss", &["www.alignmentforum.org"], "AI 會不會照人的意思做（英文）"),
    night(Ai, "apollo", "Apollo Research", "https://www.apolloresearch.ai/sitemap.xml", &["www.apolloresearch.ai"], "檢查 AI 有沒有騙人（英文）"),
    night(Ai, "distill", "Distill", "https://distill.pub/rss.xml", &["distill.pub"], "用圖講清楚機器學習（英文，2021 年停刊，舊文章很好）"),
    night(Ai, "ailabs", "台灣人工智慧實驗室", "https://ailabs.tw/feed/", &["ailabs.tw"], "台灣的 AI 研究（中文）"),
    night(Ai, "aiacademy", "台灣人工智慧學校", "https://aiacademy.tw/feed/", &["aiacademy.tw"], "AI 怎麼用在台灣產業（中文）"),
    night(Ai, "divedl", "動手學深度學習", "https://zh.d2l.ai/", &["zh.d2l.ai"], "從頭學做模型的公開教科書（中文）"),
    night(Ai, "interpretable", "Interpretable Machine Learning", "https://christophm.github.io/interpretable-ml-book/", &["christophm.github.io"], "看懂模型為什麼這樣判斷的教科書（英文）"),
    // ---- 論文、期刊
    night(Ai, "arxivai", "arXiv：AI 造 AI", "https://export.arxiv.org/api/query?search_query=all:%22self-improving%22+OR+all:%22recursive+self-improvement%22+OR+all:%22automated+machine+learning%22+OR+all:%22AI+scientist%22+OR+all:%22automated+AI+research%22+OR+all:%22AI+research+agent%22+OR+all:%22AI+research+agents%22+OR+ti:AutoML+OR+ti:distillation&sortBy=submittedDate&sortOrder=descending&max_results=50", &["export.arxiv.org"], "自我改進、自動研究、小模型的新論文（英文，摘要）"),
    night(Ai, "arxivfinance", "arXiv：股票與選擇權", "https://export.arxiv.org/api/query?search_query=%28cat:q-fin.ST+OR+cat:q-fin.TR+OR+cat:q-fin.PM+OR+cat:q-fin.CP+OR+cat:q-fin.PR%29+AND+%28abs:stock+OR+abs:stocks+OR+abs:option+OR+abs:options+OR+abs:volatility+OR+abs:alpha%29&sortBy=submittedDate&sortOrder=descending&max_results=50", &["export.arxiv.org"], "股票、選擇權、波動預測的新論文（英文，摘要）"),
    night(Ai, "hfpapers", "Hugging Face 每日論文", "https://huggingface.co/api/daily_papers?limit=100", &["huggingface.co"], "大家每天挑出來的新論文（英文，摘要；arXiv 已經有的不重複收）"),
    night(Ai, "jmlr", "機器學習期刊 JMLR", "https://www.jmlr.org/jmlr.xml", &["www.jmlr.org"], "論文摘要（英文）"),
    night(Ai, "natmi", "Nature Machine Intelligence", "https://www.nature.com/natmachintell.rss", &["www.nature.com"], "論文摘要（英文）"),
    // ---- 開放的模型和程式
    night(Ai, "hfmodels", "Hugging Face 模型", "https://huggingface.co/api/models?pipeline_tag=time-series-forecasting&sort=trendingScore&direction=-1&limit=40", &["huggingface.co"], "預測數列、表格、比對意思的模型說明（英文；一晚最多 8 個，只讀說明，不下載模型）"),
    night(Ai, "github", "GitHub 專案", "https://api.github.com/search/repositories?q=self-improving+stars:%3E200+archived:false&sort=stars&order=desc&per_page=50", &["api.github.com", "raw.githubusercontent.com"], "自我改進、量化投資、時間序列、選擇權、小模型的專案說明（英文；一晚最多 8 個，只讀說明，不下載程式）"),
    // ---- 研究者寫的
    night(Ai, "lilian", "Lilian Weng", "https://lilianweng.github.io/index.xml", &["lilianweng.github.io"], "把一個題目的論文整理成一篇，例如自我改進（英文）"),
    night(Ai, "karpathy", "Andrej Karpathy", "https://karpathy.github.io/feed.xml", &["karpathy.github.io"], "從零做出模型（英文）"),
    night(Ai, "raschka", "Sebastian Raschka", "https://magazine.sebastianraschka.com/feed", &["magazine.sebastianraschka.com"], "模型的做法一步一步講（英文）"),
    night(Ai, "wolfe", "Cameron Wolfe", "https://cameronrwolfe.substack.com/feed", &["cameronrwolfe.substack.com"], "論文整理（英文）"),
    night(Ai, "dettmers", "Tim Dettmers", "https://timdettmers.com/feed/", &["timdettmers.com"], "把模型縮小的研究（英文）"),
    night(Ai, "maarten", "Maarten Grootendorst", "https://newsletter.maartengrootendorst.com/feed", &["newsletter.maartengrootendorst.com"], "用圖講模型怎麼運作（英文）"),
    night(Ai, "hamel", "Hamel Husain", "https://hamel.dev/index.xml", &["hamel.dev"], "怎麼考自己做的 AI（英文）"),
    night(Ai, "eugeneyan", "Eugene Yan", "https://eugeneyan.com/rss/", &["eugeneyan.com"], "推薦、搜尋、考試的做法（英文）"),
    night(Ai, "answerai", "Answer.AI", "https://www.answer.ai/index.xml", &["www.answer.ai"], "小團隊做的實用研究（英文）"),
    night(Ai, "fastai", "fast.ai", "https://www.fast.ai/index.xml", &["www.fast.ai"], "深度學習教學（英文）"),
    night(Ai, "importai", "Import AI", "https://importai.substack.com/feed", &["importai.substack.com"], "每週 AI 研究整理，常講 AI 造 AI（英文）"),
    night(Ai, "interconnects", "Interconnects", "https://www.interconnects.ai/feed", &["www.interconnects.ai"], "開放模型和訓練方法（英文）"),
    night(Ai, "elvis", "AI 論文週報", "https://nlp.elvissaravia.com/feed", &["nlp.elvissaravia.com"], "每週最重要的論文（英文）"),
    night(Ai, "latentspace", "Latent Space", "https://latent.space/feed", &["latent.space", "www.latent.space"], "AI 工程師的訪談（英文）"),
    night(Ai, "normaltech", "AI as Normal Technology", "https://www.normaltech.ai/feed", &["www.normaltech.ai"], "AI 做得到和做不到的（英文）"),
    // ---- AI 新聞和教學
    night(Ai, "mittr", "麻省理工科技評論", "https://www.technologyreview.com/topic/artificial-intelligence/feed", &["www.technologyreview.com"], "AI 報導（英文）"),
    night(Ai, "infoq", "InfoQ", "https://feed.infoq.com/ai-ml-data-eng/", &["feed.infoq.com", "www.infoq.com"], "AI 系統怎麼做（英文）"),
    night(Ai, "marktechpost", "MarkTechPost", "https://www.marktechpost.com/feed/", &["www.marktechpost.com"], "新論文、新模型的介紹（英文）"),
    night(Ai, "towardsds", "Towards Data Science", "https://towardsdatascience.com/feed/", &["towardsdatascience.com"], "資料科學教學（英文）"),
];

/// 沒有 RSS 的來源：從網站自己列的清單（sitemap）或目錄頁找文章，只收這些開頭的網址
pub const SITEMAPS: &[(&str, &[&str])] = &[
    ("anthropic", &["https://www.anthropic.com/research/", "https://www.anthropic.com/institute/"]),
    ("anthalign", &["https://alignment.anthropic.com/202"]),
    ("cohere", &["https://cohere.com/research/papers/"]),
    ("deepseek", &["https://api-docs.deepseek.com/news/"]),
    ("seed", &["https://seed.bytedance.com/research/", "https://seed.bytedance.com/blog/"]),
    ("thinking", &["https://thinkingmachines.ai/blog/"]),
    ("prime", &["https://www.primeintellect.ai/blog/"]),
    ("liquid", &["https://www.liquid.ai/blog/"]),
    ("adaption", &["https://adaptionlabs.ai/blog/"]),
    ("arcprize", &["https://arcprize.org/blog/"]),
    ("nixtla", &["https://www.nixtla.io/blog/"]),
    ("goodfire", &["https://www.goodfire.com/research/", "https://www.goodfire.com/blog/"]),
    ("aisi", &["https://www.aisi.gov.uk/blog/", "https://www.aisi.gov.uk/research/"]),
    ("apollo", &["https://www.apolloresearch.ai/science/", "https://www.apolloresearch.ai/blog/"]),
    ("tej", &["https://www.tejwin.com/insight/"]),
    ("finlab", &["https://finlab.finance/blog/"]),
    ("aqr", &["https://www.aqr.com/insights/research/", "https://www.aqr.com/insights/perspectives/"]),
    ("chartschool", &["https://chartschool.stockcharts.com/table-of-contents/"]),
    ("varsity", &["https://zerodha.com/varsity/chapter/"]),
    ("oic", &[
        "https://www.optionseducation.org/optionsoverview/", "https://www.optionseducation.org/strategies/", "https://www.optionseducation.org/advancedconcepts/",
        "https://www.optionseducation.org/theoptionseducationcenter/", "https://www.optionseducation.org/referencelibrary/faq/",
        "https://www.optionseducation.org/optionsprofessionals/articles/",
    ]),
    ("optionalpha", &["https://optionalpha.com/lessons/", "https://optionalpha.com/learn/"]),
    ("tidyfinance", &["https://www.tidy-finance.org/chapters/"]),
    ("mlfactor", &["https://www.mlfactor.com/"]),
    ("fpp", &["https://otexts.com/fpp3/"]),
    ("quantecon", &["https://python.quantecon.org/"]),
    ("divedl", &["https://zh.d2l.ai/chapter_"]),
    ("interpretable", &["https://christophm.github.io/interpretable-ml-book/"]),
];

/// RSS 裡只有標題或幾句簡介的來源：再到原網頁讀全文
const FULL_PAGES: &[&str] = &[
    "robotwealth", "feds", "circuits", "deepmind", "googleresearch", "nvidia", "ibm", "mistral", "allenai", "eleuther", "huggingface", "together", "vllm",
    "epoch", "distill", "ailabs", "lilian", "eugeneyan", "fastai", "infoq", "towardsds", "alvarez", "mrmarket", "bridgeway", "cfm", "capitalmind",
];

/// 這個來源的 RSS 沒有全文，要再到原網頁讀
pub fn full_pages(src: &Source) -> bool {
    src.pages || FULL_PAGES.contains(&src.key)
}

/// 要一篇一篇抓網頁的來源，一個來源一晚最多幾篇（剩下的隔天接著讀）
pub const PAGES_A_NIGHT: usize = 8;

/// 教科書：章節固定、讀完就停，一晚讀 40 章
const TEXTBOOKS: &[&str] = &["chartschool", "varsity", "oic", "optionalpha", "tidyfinance", "mlfactor", "fpp", "quantecon", "divedl", "interpretable"];

pub fn pages_a_night(src: &Source) -> usize {
    if TEXTBOOKS.contains(&src.key) { 5 * PAGES_A_NIGHT } else { PAGES_A_NIGHT }
}

/// 清單裡不是文章的網頁：分類、標籤、作者、索引、參考文獻
pub fn not_an_article(url: &str) -> bool {
    const PARTS: &[&str] = &["/category/", "/categories/", "/tag/", "/tags/", "/author/", "/authors/", "/page/"];
    const ENDS: &[&str] = &["/references.html", "/bibliography.html", "/print.html", "/index.html", "/genindex.html", "/search.html", "/status.html", "/zreferences.html", "/colophon.html"];
    let u = url.trim_end_matches('/');
    let chapter = u.ends_with("/index.html") && u.contains("/chapter_");
    PARTS.iter().any(|p| url.contains(p)) || (!chapter && ENDS.iter().any(|e| u.ends_with(e)))
}

/// 什麼題目都寫的來源：只收和 `AI_WORDS` 有關的。沒列在這裡的，內容本來就是研究，全部收
const MIXED: &[&str] = &[
    "openai", "microsoft", "amazon", "metaeng", "nvidia", "ibm", "salesforce", "mistral", "seed", "huggingface", "together", "liquid", "adaption", "vllm", "pytorch",
    "mitnews", "frbsf", "hfpapers", "hfmodels", "github", "eugeneyan", "latentspace", "normaltech", "mittr", "infoq", "marktechpost", "towardsds",
];

/// 和系統的目標有關的題目：AI 自己進步、更小更省、預測。標題、簡介、分類、內文開頭有其中一個就收（英文比小寫）
const AI_WORDS: &[&str] = &[
    "self-improv", "recursive", "automl", "ai research", "research agent", "automated research", "auto-research", "ai scientist", "scientific discovery",
    "evolution", "evolve", "meta-learning", "architecture search", "hyperparameter", "training data", "synthetic data", "reward model", "benchmark",
    "distill", "quantiz", "compress", "embedding", "retriev", "rerank", "small model", "smaller model", "on-device", "memory", "continual learning", "sparse",
    "time series", "time-series", "forecast", "financ", "stock", "trading", "option pricing", "volatility", "calibrat", "進化", "自己改善", "自己進步",
];

/// 這一則和系統的目標有沒有關係
fn on_topic(it: &Item) -> bool {
    let start: String = it.body.chars().take(1500).collect();
    let text = format!("{} {} {} {start}", it.title, it.summary, it.tags.join(" ")).to_lowercase();
    AI_WORDS.iter().any(|w| text.contains(w))
}

/// 是不是在講 AI（至少三個相關的詞）
pub fn about_ai(t: &str) -> bool {
    const WORDS: &[&str] = &[
        "language model", "llm", "neural", "machine learning", "deep learning", "artificial intelligence", "transformer", "reinforcement learning", "fine-tun", "training", "inference",
        "agent", "openai", "anthropic", "claude", "gpt", "benchmark", "dataset", "diffusion", "embedding", " ai ", "人工智慧", "人工智能", "機器學習", "机器学习", "深度學習", "深度学习",
        "語言模型", "语言模型", "神經網路", "神经网络", "大模型", "訓練", "训练", "推理", "智能體", "智能体",
    ];
    let low = t.to_lowercase();
    let mut n = 0;
    WORDS.iter().any(|w| {
        n += low.matches(w).take(3 - n).count();
        n >= 3
    })
}

/// 這一則要不要收。核心 AI 自己找到的網站什麼都可能寫，只收講投資的，或和系統目標有關的 AI 文章
pub fn wanted(src: &Source, it: &Item) -> bool {
    match (src.found, src.kind) {
        (true, Kind::Ai) => on_topic(it),
        (true, _) => crate::library::mind::about_investing(&format!("{} {} {}", it.title, it.summary, it.body.chars().take(3000).collect::<String>())),
        _ => !MIXED.contains(&src.key) || on_topic(it),
    }
}

/// 清單上的每一則都會存：這樣「上次讀到的都不在清單上」才代表中間漏了。一篇一篇讀網頁的、只挑題目的看不出來
pub fn keeps_all(src: &Source) -> bool {
    !src.found && !MIXED.contains(&src.key) && !FULL_PAGES.contains(&src.key) && !SITEMAPS.iter().any(|x| x.0 == src.key)
}

/// 值不值得抓原網頁：簡介夠長（200 個字以上）卻看不出有關的不用抓
pub fn worth_page(src: &Source, it: &Item) -> bool {
    it.body.chars().count().max(it.summary.chars().count()) < 200 || wanted(src, it)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    #[test]
    fn every_list_names_a_source() {
        let keys: HashSet<&str> = SOURCES.iter().map(|s| s.key).collect();
        assert_eq!(keys.len(), SOURCES.len(), "代號不能重複");
        let names: HashSet<&str> = SOURCES.iter().map(|s| s.name).collect();
        assert_eq!(names.len(), SOURCES.len(), "名稱不能重複");
        for k in SITEMAPS.iter().map(|x| x.0).chain(FULL_PAGES.iter().copied()).chain(MIXED.iter().copied()).chain(TEXTBOOKS.iter().copied()) {
            assert!(keys.contains(k), "{k} 不在清單上");
        }
        assert!(SITEMAPS.iter().all(|(k, _)| !FULL_PAGES.contains(k)), "一個來源只能用一種讀法");
        // 要抓的網頁也在允許的網站裡
        for (k, under) in SITEMAPS {
            let s = SOURCES.iter().find(|s| s.key == *k).unwrap();
            assert!(under.iter().all(|u| s.hosts.iter().any(|h| u.starts_with(&format!("https://{h}/")))), "{k}");
        }
    }

    #[test]
    fn mixed_sources_keep_only_the_topics_we_use() {
        let s = |k: &str| SOURCES.iter().find(|s| s.key == k).unwrap();
        let it = |t: &str, b: &str| Item { title: t.into(), body: b.into(), ..Default::default() };
        let party = it("Our new office", "We had a party with cake.");
        assert!(!wanted(s("mitnews"), &party));
        assert!(wanted(s("mitnews"), &it("A smaller model", "Distilling a teacher")));
        assert!(wanted(s("jmlr"), &party) && wanted(s("stockfeel"), &party), "研究和教學的來源全收");
        assert!(worth_page(s("nvidia"), &it("A title only", "")), "只有標題時看不出來，抓網頁再決定");
        assert!(!worth_page(s("nvidia"), &it("Our new office", &"We had a party with cake. ".repeat(20))));
    }
}

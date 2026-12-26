# 「AI 造 AI」讀後：核心 AI 怎麼改

使用者 2026-12-24：「claude 或open ai或其他開放資料，最新的AI造AI的資料都要詳讀，並做為此核心AI進化的依據」
「依AI造AI詳讀後重新修改核心AI」。這一份記：讀了什麼、學到什麼、核心 AI 照著改了哪裡、哪些不學。

一句話：**讓 AI 改 AI 真正有用的，不是試得多，是考題先定死、每次試驗都記帳、試越多門檻越高、換上以後還要再查一次；
要跳一大步，靠的是請更強的模型當老師，或拿到新的資料，不是在同一份舊資料上一直換配方。**

## 讀了什麼（2026 年為主，都是公開免費的）

| 來源 | 重點 |
| --- | --- |
| [Anthropic：When AI Builds Itself](https://www.anthropic.com/institute/recursive-self-improvement) | 人先定目標、分數和對錯的檢查；模型提改法、跑、留下或退回。題目和評分定死時，AI 追回 97% 的差距，人 23%。評分的模型要用已知答案的例子檢查 |
| [Anthropic 工作論文 2026-04](https://www.anthropic.com/research/working-papers/2026-04)、[How AI is changing AI research](https://www.anthropic.com/research/ai-changing-ai-research) | 最後留下的改法只有約 2%；沒過的也要記；留下的過幾週要再考一次 |
| [Anthropic：Contextual Retrieval](https://www.anthropic.com/research/contextual-retrieval) | 每一段先附上「這段在講什麼、在哪一章」再記，找不到的比例少一半；再重新排一次，剩三分之一 |
| [Anthropic：Tools for a golden library](https://www.anthropic.com/research/tools-for-a-golden-library)、[Scaling agents](https://www.anthropic.com/institute/scaling-agents)、[How researchers use Claude](https://www.anthropic.com/research/how-researchers-use-claude) | 先把工具和考題做好，再放手讓 AI 跑 |
| [OpenAI：Staying in the loop](https://openai.com/index/human-oversight-of-ai-research)、[The jagged frontier](https://openai.com/index/research-acceleration-jagged-frontier) | 每個決定都留紀錄、抽查；分數好看不代表真的在乎的事變好 |
| [Google：Sleep framework](https://research.google/blog/the-sleep-framework-a-new-way-for-llms-to-retain-knowledge-in-continual-learning/)、[Retrieve-for-Train](https://research.google/blog/bypassing-inference-bottlenecks-accelerating-complex-ai-search-with-retrieve-for-train/) | 學新的時候要複習舊的；大模型先教，小模型用的時候才省 |
| [BAIR：FantasticML](https://bair.berkeley.edu/blog/2026/12/05/fantasticml/)、[Population serving](https://bair.berkeley.edu/blog/2026/12/21/population-serving/) | 一次只改一處；藏起來的考題；查有沒有走捷徑 |
| [Sakana Code](https://sakana.ai/sakana-code-release/)、[CodeEvolve](https://arxiv.org/abs/2510.14150)、[OpenEvolve](https://huggingface.co/blog/codelion/openevolve) | 小模型多試幾次，花十分之一的錢也追得上；卡住時多試沒試過的 |
| [Frontis-MA1](https://arxiv.org/abs/2607.28568) | 每次試驗寫一張「經驗卡」；挑下一個從哪裡改：成績 1.0＋進步 0.6＋新鮮 0.3；抓鑽漏洞的 |
| [QBX](https://arxiv.org/abs/2612.10760) | 股票：AI 試了 2,086 個線索，開發時的進步到沒看過的股票幾乎歸零；**一個事先定好的新資料線索，贏過兩個 AI 的全部成果** |
| [Agentic Empirical Asset Pricing](https://arxiv.org/abs/2609.00731)、[QuantaAlpha](https://arxiv.org/abs/2602.07085)、[EverMine](https://arxiv.org/abs/2609.33524) | 門檻、合併方法、能試幾次都先定；試越多門檻越高（t 至少 3）；一定附「什麼都不改」的成績；真的進步都很小 |
| [Lilian Weng：Harness Engineering for Self-Improvement](https://lilianweng.github.io/posts/2026-07-04-harness/)（2026-07-04，整理各家的做法，沒有自己的實驗） | 紀錄、分數都存成檔案，讓程式自己查；新的要修好指定的弱點、而且舊的和沒看過的題目都沒退步才收；評分、權限、資料三樣不准它改；太像的候選丟掉 |
| [HyperAgents](https://github.com/facebookresearch/HyperAgents)（[論文](https://arxiv.org/abs/2603.19461)，2026-03 初版、11 月修訂；只讀了摘要和說明） | 連「怎麼改進」這件事也能改；記住每次的成績，這種好處換到別的題目也還在。摘要裡沒有數字 |
| [awesome-rsi](https://github.com/lobehub/awesome-rsi)（論文清單，最新到 2026-12-17；數字是各論文自己說的） | 把三種進步分開算：這一題變好、沒看過的題目也變好、「改進的能力」變好；評分標準只在換期的時候改；**沒有回饋就自己一直改，30 輪以後六個模型全部變差** |

## 照著改了哪裡

| 學到的 | 以前 | 現在 |
| --- | --- | --- |
| 考真正在乎的事 | 考題是書上原句，99% 快滿分，再進化也看不出來 | 多考**白話題**（一般人的問法，現在只答對 1–3 成），不同半的書分開學、分開考（讀書第 19、20 節） |
| 請更強的當老師 | 自己從頭學 | **老師帶學生**：讀過很多書的小模型先把每一段讀懂，留下很小的數字；學生（不到 200 個數字）學怎麼用（第 19 節） |
| 每段附上它在講什麼 | 只看內文 | 老師讀的時候附書名和章節 |
| 每次試驗都記帳 | 只留最近幾圈 | **只能往後加的帳本**（`data/trials.jsonl`）：讀書、個股、大盤、選擇權都記，沒過的也記 |
| 試越多門檻越高 | t ≥ 2；同一份題目 t ≥ 3 | 同一種考題每多考一個挑戰者，門檻就再高一點（第 20 節第 2 條） |
| 抓考題的漏洞 | 沒有 | 每圈放一個**答案被調包的假考生**：它要是沒有考壞，這一圈誰都不換（第 3 條） |
| 換上以後再查一次 | 沒有 | **複查**：留著上一代，用之後才讀進來的書出的新題目再比一次，上一代比較好就換回去（第 4 條） |
| 挑改法：成績、進步、新鮮 | 只看贏的比例 | 贏的比例＋0.6 × 平均進步＋0.3 × 新鮮度（第 5 條） |
| 股票：一個事先定好的新資料線索，勝過一直換配方 | 換過約 580 個配方和線索，都到頂 | 停止在舊資料上換配方；抓新的免費官方資料，**只考一次**，門檻照看過的次數提高（`stock_new_data.md`） |
| 沒有新答案就不要一直改；換的是整套流程，不是一次的成果 | 模型一年重新訓練兩次，公式要靠人想 | **股市預測每晚自己再進化**（[stock_think_live.md](preregistration/stock_think_live.md)）：每晚用最新的資料想 400 個新公式，但**有新的答案才換代**、換上名單；考過的是「自己想、自己挑」這整套流程。評分、日期的切法、門檻它不能改；太像的公式不收 |
| 分段、分組都要變好 | 分兩段時間 | 時間前後兩段、熱門和次熱門股票兩組，都要變好；另外拿「答案調包」的假資料檢查考試程式 |

## 不學的

- 讓 AI 自己改考題、改門檻：考題和門檻只有人（和事先寫好的規則）能改。
- 叫雲端的大模型來改：要花錢。這裡全部在自己的電腦上、免費。
- 自己寫技能、記憶再重複用（EverMine 量過，沒有穩定的好處）。
- 一次跑幾千個候選：同一份資料試越多，越容易挑到碰巧的（QBX）。

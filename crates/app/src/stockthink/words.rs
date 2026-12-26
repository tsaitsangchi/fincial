//! 線索的白話（頁面、AI 對話）：核心 AI 自己寫的公式用到哪些線索，要讓人看得懂。

use super::books::KINDS;
use super::table::{Clue, Source};
use crate::stockrank::why;

/// 財報科目（FinMind 的代碼 → 白話）。`bs:` 資產負債表、`cf:` 現金流量表、`fs:` 損益表
const ITEMS: [(&str, &str); 85] = [
    ("bs:AccountsPayable", "應付帳款"),
    ("bs:AccountsReceivableNet", "應收帳款"),
    ("bs:BillsReceivableNet", "應收票據"),
    ("bs:CapitalStock", "股本"),
    ("bs:CapitalSurplus", "資本公積"),
    ("bs:CashAndCashEquivalents", "手上的現金"),
    ("bs:CurrentAssets", "流動資產（一年內能變現的）"),
    ("bs:CurrentContractLiabilities", "合約負債（先收了客戶的錢）"),
    ("bs:CurrentFinancialAssetsAtFairvalueThroughProfitOrLoss", "短期金融投資"),
    ("bs:CurrentIncomeTaxAssets", "可以退的稅"),
    ("bs:CurrentLiabilities", "流動負債（一年內要還的）"),
    ("bs:CurrentTaxLiabilities", "還沒繳的所得稅"),
    ("bs:DeferredTaxAssets", "以後可以少繳的稅"),
    ("bs:Equity", "淨值"),
    ("bs:EquityAttributableToOwnersOfParent", "母公司股東的淨值"),
    ("bs:FinancialAssetsAtAmortizedCost", "定存和債券"),
    ("bs:FinancialAssetsAtFairvalueThroughOtherComprehensiveIncomeNonCurrent", "長期持有的股票投資"),
    ("bs:IntangibleAssets", "無形資產"),
    ("bs:Inventories", "存貨"),
    ("bs:InvestmentAccountedForUsingEquityMethod", "轉投資"),
    ("bs:LegalReserve", "法定盈餘公積"),
    ("bs:Liabilities", "負債"),
    ("bs:LongtermBorrowings", "長期借款"),
    ("bs:LongtermLiabilitiesCurrentPortion", "一年內到期的長期負債"),
    ("bs:NoncontrollingInterests", "子公司其他股東的淨值"),
    ("bs:NoncurrentAssets", "長期資產"),
    ("bs:NoncurrentLiabilities", "長期負債"),
    ("bs:NumberOfSharesInEntityHeldByEntityAndByItsSubsidiaries", "公司自己持有的股數"),
    ("bs:OrdinaryShare", "普通股股本"),
    ("bs:OtherCurrentAssets", "其他流動資產"),
    ("bs:OtherCurrentLiabilities", "其他流動負債"),
    ("bs:OtherEquityInterest", "其他權益"),
    ("bs:OtherNoncurrentAssets", "其他長期資產"),
    ("bs:OtherNoncurrentLiabilities", "其他長期負債"),
    ("bs:OtherPayables", "其他應付款"),
    ("bs:OtherReceivable", "其他應收款"),
    ("bs:Prepayments", "預付款"),
    ("bs:PropertyPlantAndEquipment", "廠房設備"),
    ("bs:RetainedEarnings", "保留盈餘"),
    ("bs:RightOfUseAsset", "租來的資產"),
    ("bs:ShorttermBorrowings", "短期借款"),
    ("bs:TotalAssets", "總資產"),
    ("bs:TotalLiabilitiesEquity", "負債加淨值"),
    ("bs:UnappropriatedRetainedEarningsAaccumulatedDeficit", "還沒分配的盈餘"),
    ("cf:AccountsPayable", "應付帳款帶來的現金"),
    ("cf:AmortizationExpense", "攤銷費用"),
    ("cf:CashBalancesBeginningOfPeriod", "期初的現金"),
    ("cf:CashBalancesEndOfPeriod", "期末的現金"),
    ("cf:CashBalancesIncrease", "現金增加多少"),
    ("cf:CashFlowsFromOperatingActivities", "本業收進來的現金"),
    ("cf:CashFlowsProvidedFromFinancingActivities", "借錢和增資進來的現金"),
    ("cf:CashProvidedByInvestingActivities", "投資活動進來的現金"),
    ("cf:CashReceivedThroughOperations", "營運產生的現金"),
    ("cf:DecreaseInDepositDeposit", "收回來的保證金"),
    ("cf:DecreaseInShortTermLoans", "短期借款的增減"),
    ("cf:Depreciation", "折舊"),
    ("cf:EffectOfExchangeRateChangesOnCashAndCashEquivalents", "匯率對現金的影響"),
    ("cf:IncomeBeforeIncomeTaxFromContinuingOperations", "繳稅前的獲利（現金流量表）"),
    ("cf:InterestExpense", "利息支出"),
    ("cf:InterestIncome", "利息收入"),
    ("cf:InventoryIncrease", "存貨變動用掉的現金"),
    ("cf:NetCashInflowFromOperatingActivities", "本業的淨現金流入"),
    ("cf:NetIncomeBeforeTax", "繳稅前的淨利（現金流量表）"),
    ("cf:PayTheInterest", "付出去的利息"),
    ("cf:PropertyAndPlantAndEquipment", "買廠房設備花的錢"),
    ("cf:ReceivableIncrease", "應收帳款變動用掉的現金"),
    ("cf:RentalPrincipalRepayments", "付掉的租金"),
    ("cf:RepaymentOfLongTermDebt", "還掉的長期借款"),
    ("cf:TotalIncomeLossItems", "不花現金的損益項目"),
    ("fs:ComprehensiveIncomeAttributableToOwnersOfParent", "母公司股東的綜合損益"),
    ("fs:ComprehensiveIncomeConsolidatedNetIncomeAttributedNonControllingInterest", "子公司其他股東的綜合損益"),
    ("fs:CostOfGoodsSold", "營業成本"),
    ("fs:EquityAttributableToOwnersOfParent", "母公司股東的淨利"),
    ("fs:GrossProfit", "毛利"),
    ("fs:IncomeAfterTaxes", "稅後淨利"),
    ("fs:IncomeFromContinuingOperations", "繼續營業的淨利"),
    ("fs:NoncontrollingInterests", "子公司其他股東的淨利"),
    ("fs:OperatingExpenses", "營業費用"),
    ("fs:OperatingIncome", "本業獲利"),
    ("fs:OtherComprehensiveIncome", "其他綜合損益"),
    ("fs:PreTaxIncome", "繳稅前的淨利"),
    ("fs:Revenue", "營收"),
    ("fs:TAX", "所得稅"),
    ("fs:TotalConsolidatedProfitForThePeriod", "綜合損益"),
    ("fs:TotalNonoperatingIncomeAndExpense", "業外損益"),
];

/// 名字本身不好懂的
const OWN: [(&str, &str); 6] = [
    ("去年下個月的基期", "去年下個月的營收基期（去年下個月的營收，和它前三個月的平均比）"),
    ("特定法人淨部位", "期貨大戶裡法人的淨部位"),
    ("前十大淨部位", "期貨前十大戶的淨部位"),
    ("特定法人淨部位 20 天變化", "期貨大戶裡法人的淨部位 20 天的變化"),
    ("前十大淨部位 20 天變化", "期貨前十大戶的淨部位 20 天的變化"),
    ("營收公布以後比大盤", "營收公布以後比大盤多漲多少"),
];

/// 一個線索的白話
pub fn plain(c: &Clue) -> String {
    match c.from {
        Source::Core => why::word_of(&c.name).map_or_else(|| c.name.clone(), str::to_string),
        Source::Books => KINDS
            .iter()
            .find_map(|k| Some((c.name.strip_suffix(k)?, *k)))
            .and_then(|(item, k)| Some((ITEMS.iter().find(|i| i.0 == item)?.1, k)))
            .map_or_else(|| c.name.clone(), |(item, k)| match k {
                "占資產" => format!("{item}占總資產的比例"),
                "占市值" => format!("{item}和市值的比"),
                _ => format!("{item}比去年同季增加的幅度"),
            }),
        _ => OWN.iter().find(|o| o.0 == c.name).map_or_else(|| c.name.clone(), |o| o.1.to_string()),
    }
}

/// 短的（名字後面的括號不要），寫在公式裡用
pub fn short(c: &Clue) -> String {
    plain(c).split('（').next().unwrap_or_default().to_string()
}

#[cfg(test)]
mod tests {
    use super::super::table::core_names;
    use super::*;
    use crate::stockrank::data::MARKET;

    #[test]
    fn every_clue_has_plain_words() {
        let of = |name: &str, from| plain(&Clue { name: name.into(), from });
        for n in &core_names()[..MARKET] {
            let p = of(n, Source::Core);
            assert!(!p.is_empty() && !p.is_ascii(), "{n} → {p}");
        }
        assert_eq!(of("bs:Inventories比去年同季", Source::Books), "存貨比去年同季增加的幅度");
        assert_eq!(of("fs:TAX占市值", Source::Books), "所得稅和市值的比");
        assert!(of("去年下個月的基期", Source::Second).contains("營收基期"));
        assert_eq!(short(&Clue { name: "去年下個月的基期".into(), from: Source::Second }), "去年下個月的營收基期");
        assert_eq!(of("今天的漲跌", Source::Fresh), "今天的漲跌");
        let mut names: Vec<&str> = ITEMS.iter().map(|i| i.0).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ITEMS.len(), "科目寫了兩次");
    }
}

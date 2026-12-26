//! 公開資料的 CSV：引號裡可以有逗號和換行，兩個引號代表一個。

/// 一列一列的格子（空白列不算；開頭的 BOM 去掉）
pub fn rows(s: &str) -> Vec<Vec<String>> {
    let (mut rows, mut row, mut cell, mut quoted) = (Vec::new(), Vec::new(), String::new(), false);
    let mut it = s.trim_start_matches('\u{feff}').chars().peekable();
    while let Some(c) = it.next() {
        match c {
            '"' if quoted && it.peek() == Some(&'"') => {
                cell.push('"');
                it.next();
            }
            '"' => quoted = !quoted,
            ',' if !quoted => row.push(std::mem::take(&mut cell)),
            '\n' if !quoted => {
                row.push(std::mem::take(&mut cell));
                rows.push(std::mem::take(&mut row));
            }
            '\r' if !quoted => {}
            c => cell.push(c),
        }
    }
    if !cell.is_empty() || !row.is_empty() {
        row.push(cell);
        rows.push(row);
    }
    rows.retain(|r| r.len() > 1 || r.iter().any(|x| !x.trim().is_empty()));
    rows
}

#[cfg(test)]
mod tests {
    #[test]
    fn cells_may_hold_commas_quotes_and_lines() {
        let got = super::rows("\u{feff}名稱,說明\r\n\"甲,乙\",\"第一行\n第二行 \"\"引號\"\"\"\r\n\r\n丙,\n丁,戊");
        assert_eq!(got, [vec!["名稱", "說明"], vec!["甲,乙", "第一行\n第二行 \"引號\""], vec!["丙", ""], vec!["丁", "戊"]]);
        assert!(super::rows("").is_empty() && super::rows("\r\n").is_empty());
    }
}

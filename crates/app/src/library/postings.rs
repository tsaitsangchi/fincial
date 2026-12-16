//! 詞 →（段落或章節的編號, 次數）的表，全部放在幾個大陣列裡（2026-12-15 省記憶體）。
//!
//! 原本是 `HashMap<String, Vec<(u32, u16)>>`：每個詞一個字串、一個小表。全書庫幾百萬個詞（一半只出現在一段），
//! 光是字串、小表本身和配置的零頭，就比真正的段落表還大（2026-12-15 量前 300 本：段落表 232 MB，索引卻佔 750 MB 左右）。
//! 現在詞接成一個大字串、段落表接成兩個大陣列（編號、次數分開放，每筆 6 個位元組），每個詞只多 10 幾個位元組。
//! 查到的內容和順序和原本一模一樣（每個詞的表照加進來的順序，也就是編號由小到大）。

use hashbrown::HashTable;

use super::index::FastHasher;

fn hash_word(t: &str) -> u64 {
    use std::hash::Hasher;
    let mut h = FastHasher::default();
    h.write(t.as_bytes());
    h.finish()
}

/// 第 `i` 個詞在 `words` 裡的位置
fn word_at<'a>(words: &'a str, word_end: &[u32], i: u32) -> &'a str {
    let i = i as usize;
    let a = if i == 0 { 0 } else { word_end[i - 1] as usize };
    &words[a..word_end[i] as usize]
}

/// 一個詞的表：編號由小到大，和次數
#[derive(Debug, Clone, Copy)]
pub struct List<'a> {
    docs: &'a [u32],
    tfs: &'a [u16],
}

impl<'a> List<'a> {
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// （編號, 次數），編號由小到大
    pub fn iter(&self) -> impl Iterator<Item = (u32, u16)> + 'a {
        self.docs.iter().copied().zip(self.tfs.iter().copied())
    }

    /// 編號 `d` 的次數（表裡沒有是 None）
    pub fn tf_of(&self, d: u32) -> Option<u16> {
        self.docs.binary_search(&d).ok().map(|i| self.tfs[i])
    }
}

/// 建好的表（只能查，不能再加）
#[derive(Default)]
pub struct Postings {
    words: String,
    /// 第 i 個詞是 words[word_end[i-1]..word_end[i]]
    word_end: Vec<u32>,
    /// 第 i 個詞的表是 docs[start[i]..start[i+1]]（長度 = 詞數 + 1）
    start: Vec<u32>,
    docs: Vec<u32>,
    tfs: Vec<u16>,
    /// 詞的雜湊 → 第幾個詞
    table: HashTable<u32>,
}

impl std::fmt::Debug for Postings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Postings").field("words", &self.len()).field("entries", &self.entries()).finish_non_exhaustive()
    }
}

impl Postings {
    pub fn get(&self, t: &str) -> Option<List<'_>> {
        let i = *self.table.find(hash_word(t), |&i| word_at(&self.words, &self.word_end, i) == t)? as usize;
        let (a, b) = (self.start[i] as usize, self.start[i + 1] as usize);
        Some(List { docs: &self.docs[a..b], tfs: &self.tfs[a..b] })
    }

    /// 有幾個詞
    pub fn len(&self) -> usize {
        self.word_end.len()
    }

    pub fn is_empty(&self) -> bool {
        self.word_end.is_empty()
    }

    /// 表裡一共幾筆
    pub fn entries(&self) -> usize {
        self.docs.len()
    }

    /// 全部的詞加起來幾個位元組
    pub fn word_bytes(&self) -> usize {
        self.words.len()
    }

    /// 每個詞和它的表（順序是詞第一次加進來的順序）
    pub fn iter(&self) -> impl Iterator<Item = (&str, List<'_>)> {
        (0..self.word_end.len()).map(move |i| {
            let (a, b) = (self.start[i] as usize, self.start[i + 1] as usize);
            (word_at(&self.words, &self.word_end, i as u32), List { docs: &self.docs[a..b], tfs: &self.tfs[a..b] })
        })
    }

    /// 大約佔多少記憶體（位元組）
    pub fn heap_bytes(&self) -> usize {
        self.words.capacity()
            + 4 * (self.word_end.capacity() + self.start.capacity() + self.docs.capacity())
            + 2 * self.tfs.capacity()
            + 5 * self.table.capacity()
    }
}

/// 建表：一筆一筆加（編號要由小到大加：同一個編號的放在一起，編號不能變小），最後 [`PostingsBuilder::finish`]。
/// 建的時候每筆只記「第幾個詞、次數」（6 個位元組）和編號換了的地方，最後一次搬進大陣列：
/// 不用每個詞先開一個小表（那些小表放掉後留下的零碎記憶體還不回作業系統）
#[derive(Default)]
pub struct PostingsBuilder {
    words: String,
    word_end: Vec<u32>,
    table: HashTable<u32>,
    /// 每個詞有幾筆
    df: Vec<u32>,
    /// 照加進來的順序：第幾個詞、次數
    ids: Vec<u32>,
    tfs: Vec<u16>,
    /// 編號換了的地方：（從第幾筆開始, 編號）
    marks: Vec<(usize, u32)>,
}

impl PostingsBuilder {
    pub fn push(&mut self, t: &str, d: u32, tf: u16) {
        let h = hash_word(t);
        let found = self.table.find(h, |&i| word_at(&self.words, &self.word_end, i) == t).copied();
        let i = match found {
            Some(i) => i,
            None => {
                let i = u32::try_from(self.word_end.len()).expect("詞的數目超過 u32");
                self.words.push_str(t);
                self.word_end.push(u32::try_from(self.words.len()).expect("詞加起來超過 4 GB"));
                self.df.push(0);
                let Self { words, word_end, table, .. } = self;
                table.insert_unique(h, i, |&j| hash_word(word_at(words, word_end, j)));
                i
            }
        };
        match self.marks.last() {
            Some(&(_, last)) if last == d => {}
            last => {
                assert!(last.is_none_or(|m| m.1 < d), "編號要由小到大加");
                self.marks.push((self.ids.len(), d));
            }
        }
        self.ids.push(i);
        self.tfs.push(tf);
        self.df[i as usize] += 1;
    }

    /// 收成大陣列
    pub fn finish(self) -> Postings {
        let Self { mut words, mut word_end, mut table, df, ids, tfs: in_tfs, marks } = self;
        let n = ids.len();
        u32::try_from(n).expect("段落表超過 u32 筆");
        let mut start = Vec::with_capacity(df.len() + 1);
        let mut acc = 0u32;
        start.push(0);
        for c in df {
            acc += c;
            start.push(acc);
        }
        let mut cursor: Vec<u32> = start[..start.len() - 1].to_vec();
        let mut docs = vec![0u32; n];
        let mut tfs = vec![0u16; n];
        for (m, &(from, d)) in marks.iter().enumerate() {
            let to = marks.get(m + 1).map_or(n, |x| x.0);
            for k in from..to {
                let c = &mut cursor[ids[k] as usize];
                docs[*c as usize] = d;
                tfs[*c as usize] = in_tfs[k];
                *c += 1;
            }
        }
        drop((ids, in_tfs, marks, cursor));
        words.shrink_to_fit();
        word_end.shrink_to_fit();
        table.shrink_to_fit(|&j| hash_word(word_at(&words, &word_end, j)));
        Postings { words, word_end, start, docs, tfs, table }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    #[test]
    fn same_lists_as_a_plain_map() {
        // 照原本的作法（HashMap<String, Vec>）和新的表各建一次，每個詞查到的完全一樣
        let mut plain: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
        let mut b = PostingsBuilder::default();
        let mut x: u64 = 7;
        let mut next = || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        for d in 0..3000u32 {
            for _ in 0..(next() % 12) {
                let r = next();
                // 詞有中文、英文、空的、很長的；同一段同一個詞只加一次（和建索引一樣）
                let t = match r % 5 {
                    0 => format!("詞{}", r % 50),
                    1 => format!("w{}", r % 3000),
                    2 => String::new(),
                    3 => "x".repeat((r % 40) as usize),
                    _ => format!("{}", r % 7),
                };
                let l = plain.entry(t.clone()).or_default();
                if l.last().map(|e| e.0) == Some(d) {
                    continue;
                }
                let tf = (r % 300) as u16;
                l.push((d, tf));
                b.push(&t, d, tf);
            }
        }
        let p = b.finish();
        assert_eq!(p.len(), plain.len());
        assert_eq!(p.entries(), plain.values().map(Vec::len).sum::<usize>());
        for (t, l) in &plain {
            let got = p.get(t).expect("每個詞都查得到");
            assert_eq!(got.iter().collect::<Vec<_>>(), *l, "{t}");
            assert_eq!(got.len(), l.len());
            for &(d, tf) in l {
                assert_eq!(got.tf_of(d), Some(tf));
            }
            assert_eq!(got.tf_of(u32::MAX), None);
        }
        assert!(p.get("沒有這個詞").is_none());
        assert_eq!(p.iter().count(), plain.len());
        assert!(p.iter().all(|(t, l)| plain[t].len() == l.len()));
    }
}

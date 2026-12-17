//! 詞 →（段落或章節的編號, 次數）的表，全部放在幾個大陣列裡（2026-12-15 省記憶體，2026-12-16 再壓縮）。
//!
//! 原本是 `HashMap<String, Vec<(u32, u16)>>`：每個詞一個字串、一個小表。全書庫幾百萬個詞（一半只出現在一段），
//! 光是字串、小表本身和配置的零頭，就比真正的段落表還大（2026-12-15 量前 300 本：段落表 232 MB，索引卻佔 750 MB 左右）。
//! 2026-12-15 起詞接成一個大字串、段落表接成大陣列，每個詞只多 10 幾個位元組。
//!
//! 2026-12-16 起每個詞的表再壓縮（全書庫 1.5 億筆，原本每筆固定 6 個位元組，約 920 MB）：
//! - 編號由小到大，只記和前一筆差多少（常見的詞差得很少，一個位元組就放得下）；
//! - 次數是 1 的（大部分）不另外記，和「差多少」併成一個數；
//! - 這些數用「每個位元組放 7 位、最高位表示後面還有」的寫法（varint），小的數只佔一個位元組；
//! - 表長的詞，每 64 筆在表頭記一格跳表（前一格最後的編號、從第幾個位元組開始），查「某一段有幾次」不用從頭讀。
//!
//! 查到的內容和順序和原本一模一樣（每個詞的表照加進來的順序，也就是編號由小到大）。
//!
//! 2026-12-17 起載入書庫後，壓縮好的段落表（全書庫約 274 MB）和詞表（詞的字串、每個詞的位置，約 64 MB）
//! 再放到檔案、用到才讀（[`Postings::spill`]，見 [`super::spill`]）；讀到的位元組一模一樣。只有「詞 → 第幾個詞」的雜湊表留在記憶體。
//! 同一天起建好的表也存起來（[`Postings::save_parts`]、[`Postings::open_parts`]，見 [`super::saved`]）：書沒變就直接對應存好的檔，不用重建。

use std::io::{self, Write};
use std::path::Path;

use hashbrown::HashTable;

use super::index::FastHasher;
use super::spill::{self, Blob, Mapped};

/// 跳表每幾筆一格
const BLOCK: usize = 64;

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

/// 表有 `n` 筆時，表頭的跳表佔幾個位元組（每格 8 個：前一格最後的編號、這一格從資料的第幾個位元組開始）
fn skip_bytes(n: usize) -> usize {
    n.div_ceil(BLOCK).saturating_sub(1) * 8
}

/// 一筆要記的數：和前一筆差多少（減 1；第一筆是編號本身）×2，次數是 1 時加 1；次數不是 1 才另外記次數
fn code(prev: u32, d: u32, tf: u16) -> (u64, Option<u16>) {
    let gap = u64::from(d.wrapping_sub(prev).wrapping_sub(1));
    if tf == 1 { (gap << 1 | 1, None) } else { (gap << 1, Some(tf)) }
}

/// `v` 用 varint 寫要幾個位元組
fn varint_len(v: u64) -> usize {
    (64 - (v | 1).leading_zeros() as usize).div_ceil(7)
}

fn put_varint(out: &mut [u8], pos: &mut usize, mut v: u64) {
    loop {
        let b = (v & 0x7f) as u8;
        v >>= 7;
        if v == 0 {
            out[*pos] = b;
            *pos += 1;
            return;
        }
        out[*pos] = b | 0x80;
        *pos += 1;
    }
}

#[inline]
fn get_varint(data: &[u8], pos: &mut usize) -> u64 {
    let mut v = 0u64;
    let mut shift = 0;
    loop {
        let b = data[*pos];
        *pos += 1;
        v |= u64::from(b & 0x7f) << shift;
        if b & 0x80 == 0 {
            return v;
        }
        shift += 7;
    }
}

/// 一個詞的表：編號由小到大，和次數
#[derive(Debug, Clone, Copy)]
pub struct List<'a> {
    /// 跳表＋資料
    bytes: &'a [u8],
    n: usize,
}

impl<'a> List<'a> {
    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// 跳表第 `k` 格（1 起）：前一格最後的編號、這一格從資料的第幾個位元組開始
    fn skip(&self, k: usize) -> (u32, usize) {
        let p = (k - 1) * 8;
        let base = u32::from_le_bytes(self.bytes[p..p + 4].try_into().expect("4 個位元組"));
        let off = u32::from_le_bytes(self.bytes[p + 4..p + 8].try_into().expect("4 個位元組"));
        (base, off as usize)
    }

    fn data(&self) -> &'a [u8] {
        &self.bytes[skip_bytes(self.n)..]
    }

    /// （編號, 次數），編號由小到大
    pub fn iter(&self) -> Iter<'a> {
        Iter { data: self.data(), pos: 0, prev: u32::MAX, left: self.n }
    }

    /// 編號 `d` 的次數（表裡沒有是 None）
    pub fn tf_of(&self, d: u32) -> Option<u16> {
        // 跳表裡「前一格最後的編號 < d」的最後一格；`d` 有的話一定在那一格（沒有這樣的格就是第 0 格）
        let (mut lo, mut hi) = (0usize, self.n.div_ceil(BLOCK).saturating_sub(1));
        while lo < hi {
            let mid = (lo + hi).div_ceil(2);
            if self.skip(mid).0 < d { lo = mid } else { hi = mid - 1 }
        }
        let (prev, pos) = if lo == 0 { (u32::MAX, 0) } else { self.skip(lo) };
        let it = Iter { data: self.data(), pos, prev, left: (self.n - lo * BLOCK).min(BLOCK) };
        for (x, tf) in it {
            if x >= d {
                return (x == d).then_some(tf);
            }
        }
        None
    }
}

/// 一個詞的表一筆一筆讀出來
#[derive(Debug, Clone)]
pub struct Iter<'a> {
    data: &'a [u8],
    pos: usize,
    prev: u32,
    left: usize,
}

impl Iterator for Iter<'_> {
    type Item = (u32, u16);

    #[inline]
    fn next(&mut self) -> Option<(u32, u16)> {
        if self.left == 0 {
            return None;
        }
        self.left -= 1;
        let v = get_varint(self.data, &mut self.pos);
        let d = self.prev.wrapping_add((v >> 1) as u32).wrapping_add(1);
        self.prev = d;
        let tf = if v & 1 == 1 { 1 } else { get_varint(self.data, &mut self.pos) as u16 };
        Some((d, tf))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.left, Some(self.left))
    }
}

impl ExactSizeIterator for Iter<'_> {}

/// 一串 u32：放在記憶體，或放到檔案（每個數 4 個位元組、小端序）
enum U32s {
    Mem(Vec<u32>),
    Map(Mapped),
}

impl Default for U32s {
    fn default() -> Self {
        U32s::Mem(Vec::new())
    }
}

impl U32s {
    #[inline]
    fn get(&self, i: usize) -> u32 {
        match self {
            U32s::Mem(v) => v[i],
            U32s::Map(m) => u32::from_le_bytes(m[4 * i..4 * i + 4].try_into().expect("4 個位元組")),
        }
    }

    fn len(&self) -> usize {
        match self {
            U32s::Mem(v) => v.len(),
            U32s::Map(m) => m.len() / 4,
        }
    }

    fn heap_bytes(&self) -> usize {
        match self {
            U32s::Mem(v) => 4 * v.capacity(),
            U32s::Map(_) => 0,
        }
    }

    /// 寫出去（每個數 4 個位元組、小端序）
    fn write_to(&self, w: &mut dyn Write) -> io::Result<()> {
        match self {
            U32s::Mem(v) => {
                for chunk in v.chunks(1 << 14) {
                    let b: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
                    w.write_all(&b)?;
                }
                Ok(())
            }
            U32s::Map(m) => w.write_all(m),
        }
    }

    /// 放到 `dir` 的檔案：放了回傳幾個位元組（空的、已經放了、放不了是 0）
    fn spill(&mut self, dir: &Path) -> u64 {
        let U32s::Mem(v) = self else { return 0 };
        if v.is_empty() {
            return 0;
        }
        let r = spill::spill_with(dir, |w| self.write_to(w));
        match r {
            Ok(m) => {
                let n = m.len() as u64;
                *self = U32s::Map(m);
                n
            }
            Err(_) => 0,
        }
    }
}

/// 建好的表（只能查，不能再加）
#[derive(Default)]
pub struct Postings {
    /// 全部的詞接起來（UTF-8）
    words: Blob,
    /// 第 i 個詞是 words[word_end[i-1]..word_end[i]]
    word_end: U32s,
    /// 第 i 個詞有 start[i+1] - start[i] 筆（長度 = 詞數 + 1）
    start: U32s,
    /// 第 i 個詞的表（跳表＋資料）是 bytes[at[i]..at[i+1]]（長度 = 詞數 + 1）
    at: U32s,
    /// 全部的表：放在記憶體，或放到檔案（[`Postings::spill`]）
    bytes: Blob,
    /// 詞的雜湊 → 第幾個詞（一直放在記憶體）
    table: HashTable<u32>,
}

impl std::fmt::Debug for Postings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Postings").field("words", &self.len()).field("entries", &self.entries()).finish_non_exhaustive()
    }
}

impl Postings {
    fn list(&self, i: usize) -> List<'_> {
        let (a, b) = (self.at.get(i) as usize, self.at.get(i + 1) as usize);
        List { bytes: &self.bytes[a..b], n: (self.start.get(i + 1) - self.start.get(i)) as usize }
    }

    /// 第 `i` 個詞（UTF-8 位元組）
    #[inline]
    fn word(&self, i: u32) -> &[u8] {
        let i = i as usize;
        let a = if i == 0 { 0 } else { self.word_end.get(i - 1) as usize };
        &self.words[a..self.word_end.get(i) as usize]
    }

    pub fn get(&self, t: &str) -> Option<List<'_>> {
        let i = *self.table.find(hash_word(t), |&i| self.word(i) == t.as_bytes())? as usize;
        Some(self.list(i))
    }

    /// 有幾個詞
    pub fn len(&self) -> usize {
        self.word_end.len()
    }

    pub fn is_empty(&self) -> bool {
        self.word_end.len() == 0
    }

    /// 表裡一共幾筆
    pub fn entries(&self) -> usize {
        match self.start.len() {
            0 => 0,
            n => self.start.get(n - 1) as usize,
        }
    }

    /// 全部的詞加起來幾個位元組
    pub fn word_bytes(&self) -> usize {
        self.words.len()
    }

    /// 全部的表（跳表＋資料）幾個位元組
    pub fn list_bytes(&self) -> usize {
        self.bytes.len()
    }

    /// 每個詞和它的表（順序是詞第一次加進來的順序）
    pub fn iter(&self) -> impl Iterator<Item = (&str, List<'_>)> {
        (0..self.word_end.len()).map(move |i| (std::str::from_utf8(self.word(i as u32)).expect("詞是 UTF-8"), self.list(i)))
    }

    /// 大約佔多少記憶體（位元組；放到檔案的不算）
    pub fn heap_bytes(&self) -> usize {
        self.words.heap_bytes()
            + self.word_end.heap_bytes()
            + self.start.heap_bytes()
            + self.at.heap_bytes()
            + self.bytes.heap_bytes()
            + 5 * self.table.capacity()
    }

    /// 全部的表和詞表放到 `dir` 的檔案、用到才讀（[`Blob::spill`]）；查到的一模一樣。
    /// 回傳放了幾個位元組（放不了的部分是 0，照舊放記憶體）。雜湊表留在記憶體
    pub fn spill(&mut self, dir: &Path) -> u64 {
        self.bytes.spill(dir) + self.words.spill(dir) + self.word_end.spill(dir) + self.start.spill(dir) + self.at.spill(dir)
    }

    /// 表放到檔案了
    pub fn is_spilled(&self) -> bool {
        self.bytes.is_spilled()
    }

    /// 存成 `dir` 裡的 5 個檔：`<name>.words`（詞接起來）、`.word_end`、`.start`、`.at`（每個數 4 個位元組、小端序）、
    /// `.bytes`（全部的表）。每個檔由 `write` 寫（[`super::saved`] 寫進檔案、同步到磁碟）。雜湊表不存，讀回來時重建
    pub(super) fn save_parts(&self, name: &str, write: &mut dyn FnMut(&str, &dyn Fn(&mut dyn Write) -> io::Result<()>) -> io::Result<()>) -> io::Result<()> {
        write(&format!("{name}.words"), &|w| w.write_all(&self.words))?;
        write(&format!("{name}.word_end"), &|w| self.word_end.write_to(w))?;
        write(&format!("{name}.start"), &|w| self.start.write_to(w))?;
        write(&format!("{name}.at"), &|w| self.at.write_to(w))?;
        write(&format!("{name}.bytes"), &|w| w.write_all(&self.bytes))
    }

    /// 讀回 [`Postings::save_parts`] 存的：5 個檔對應進來（用到才讀），雜湊表重建。
    /// 檔案的長度、位置不合（例如只寫了一半）是錯誤，呼叫的人重建就好
    pub(super) fn open_parts(dir: &Path, name: &str) -> io::Result<Postings> {
        let bad = |what: &str| io::Error::new(io::ErrorKind::InvalidData, format!("存好的索引 {name}：{what}"));
        let map = |part: &str| spill::map_path(&dir.join(format!("{name}.{part}")));
        let u32s = |part: &str| -> io::Result<U32s> {
            let m = map(part)?;
            if m.len() % 4 != 0 {
                return Err(bad("長度不是 4 的倍數"));
            }
            Ok(U32s::Map(m))
        };
        let words = Blob::Map(map("words")?);
        let (word_end, start, at) = (u32s("word_end")?, u32s("start")?, u32s("at")?);
        let bytes = Blob::Map(map("bytes")?);
        let n = word_end.len();
        if start.len() != n + 1 || at.len() != n + 1 || start.get(0) != 0 || at.get(0) != 0 || at.get(n) as usize != bytes.len() {
            return Err(bad("表的長度對不上"));
        }
        let mut end = 0u32;
        for i in 0..n {
            let e = word_end.get(i);
            if e < end || start.get(i + 1) < start.get(i) || at.get(i + 1) < at.get(i) {
                return Err(bad("位置不是由小到大"));
            }
            end = e;
        }
        if end as usize != words.len() {
            return Err(bad("詞的長度對不上"));
        }
        let word = |i: usize| -> &[u8] {
            let a = if i == 0 { 0 } else { word_end.get(i - 1) as usize };
            &words[a..word_end.get(i) as usize]
        };
        let mut table: HashTable<u32> = HashTable::with_capacity(n);
        for i in 0..n {
            let w = std::str::from_utf8(word(i)).map_err(|_| bad("詞不是 UTF-8"))?;
            table.insert_unique(hash_word(w), i as u32, |&j| hash_word(std::str::from_utf8(word(j as usize)).unwrap_or_default()));
        }
        Ok(Postings { words, word_end, start, at, bytes, table })
    }
}

/// 建表：一筆一筆加（編號要由小到大加：同一個編號的放在一起，編號不能變小），最後 [`PostingsBuilder::finish`]。
/// 建的時候每筆只記「第幾個詞、次數」（6 個位元組）和編號換了的地方，最後一次壓縮進大陣列：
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

    /// 照加進來的順序：（第幾筆, 編號）
    fn each(marks: &[(usize, u32)], n: usize) -> impl Iterator<Item = (usize, u32)> + '_ {
        marks.iter().enumerate().flat_map(move |(m, &(from, d))| (from..marks.get(m + 1).map_or(n, |x| x.0)).map(move |k| (k, d)))
    }

    /// 壓縮成大陣列：第一趟算每個詞的表要幾個位元組，第二趟寫進去（每個詞的表照加進來的順序，也就是編號由小到大）
    pub fn finish(self) -> Postings {
        let Self { mut words, mut word_end, mut table, df, ids, tfs, marks } = self;
        let n = ids.len();
        u32::try_from(n).expect("段落表超過 u32 筆");
        let w = df.len();
        let mut prev = vec![u32::MAX; w];
        let mut size = vec![0u64; w];
        for (k, d) in Self::each(&marks, n) {
            let i = ids[k] as usize;
            let (v, tf) = code(prev[i], d, tfs[k]);
            size[i] += (varint_len(v) + tf.map_or(0, |t| varint_len(u64::from(t)))) as u64;
            prev[i] = d;
        }
        let mut start = Vec::with_capacity(w + 1);
        let mut at = Vec::with_capacity(w + 1);
        let (mut acc, mut bytes_acc) = (0u32, 0u64);
        start.push(0);
        at.push(0);
        for i in 0..w {
            acc += df[i];
            start.push(acc);
            bytes_acc += skip_bytes(df[i] as usize) as u64 + size[i];
            at.push(u32::try_from(bytes_acc).expect("段落表壓縮後超過 4 GB"));
        }
        drop(size);
        let mut bytes = vec![0u8; bytes_acc as usize];
        // 每個詞下一筆寫到哪裡（從資料開始算）、已經寫了幾筆
        let mut cursor: Vec<u32> = vec![0; w];
        let mut count: Vec<u32> = vec![0; w];
        prev.fill(u32::MAX);
        for (k, d) in Self::each(&marks, n) {
            let i = ids[k] as usize;
            let list = at[i] as usize;
            let data = list + skip_bytes(df[i] as usize);
            let c = count[i] as usize;
            if c > 0 && c % BLOCK == 0 {
                let p = list + (c / BLOCK - 1) * 8;
                bytes[p..p + 4].copy_from_slice(&prev[i].to_le_bytes());
                bytes[p + 4..p + 8].copy_from_slice(&cursor[i].to_le_bytes());
            }
            let (v, tf) = code(prev[i], d, tfs[k]);
            let mut pos = data + cursor[i] as usize;
            put_varint(&mut bytes, &mut pos, v);
            if let Some(t) = tf {
                put_varint(&mut bytes, &mut pos, u64::from(t));
            }
            cursor[i] = u32::try_from(pos - data).expect("一個詞的表超過 4 GB");
            prev[i] = d;
            count[i] += 1;
        }
        assert!((0..w).all(|i| at[i] as usize + skip_bytes(df[i] as usize) + cursor[i] as usize == at[i + 1] as usize), "壓縮後的位置對不上");
        drop((ids, tfs, marks, cursor, count, prev, df));
        words.shrink_to_fit();
        word_end.shrink_to_fit();
        table.shrink_to_fit(|&j| hash_word(word_at(&words, &word_end, j)));
        Postings {
            words: Blob::Mem(words.into_bytes()),
            word_end: U32s::Mem(word_end),
            start: U32s::Mem(start),
            at: U32s::Mem(at),
            bytes: Blob::Mem(bytes),
            table,
        }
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

    #[test]
    fn long_lists_big_gaps_and_counts() {
        // 很長的表（跳表很多格）、編號差很多（varint 要好幾個位元組）、次數 0／1／很大，每個編號都查一次「有幾次」，表裡沒有的編號查不到
        let mut b = PostingsBuilder::default();
        let mut want: HashMap<&str, Vec<(u32, u16)>> = HashMap::new();
        let mut d = 0u32;
        for k in 0..20_000u32 {
            d += 1 + (k % 97) * (k % 5) * 400;
            let tf = match k % 4 {
                0 => 1,
                1 => 0,
                2 => u16::MAX,
                _ => (k % 300) as u16,
            };
            for (t, every) in [("每段", 1), ("隔段", 3), ("少", 997)] {
                if k % every == 0 {
                    b.push(t, d, tf);
                    want.entry(t).or_default().push((d, tf));
                }
            }
        }
        let p = b.finish();
        for (t, l) in &want {
            let got = p.get(t).unwrap();
            assert_eq!(got.len(), l.len());
            assert_eq!(got.iter().collect::<Vec<_>>(), *l, "{t}");
            assert_eq!(got.iter().len(), l.len());
            for (j, &(d, tf)) in l.iter().enumerate() {
                assert_eq!(got.tf_of(d), Some(tf), "{t} {d}");
                // 兩筆之間、第一筆之前的編號都查不到
                if j == 0 {
                    assert_eq!(got.tf_of(d - 1), None);
                } else if l[j - 1].0 + 1 < d {
                    assert_eq!(got.tf_of(d - 1), None);
                }
            }
            assert_eq!(got.tf_of(l.last().unwrap().0 + 1), None);
            assert_eq!(got.tf_of(0), l.first().filter(|x| x.0 == 0).map(|x| x.1));
        }
        // 壓縮後比每筆 6 個位元組小很多（常見的詞差得少、次數多半是 1）
        assert!(p.list_bytes() < p.entries() * 6);
    }

    #[test]
    fn spilled_lists_are_the_same() {
        let mut b = PostingsBuilder::default();
        let mut want: HashMap<String, Vec<(u32, u16)>> = HashMap::new();
        for d in 0..5000u32 {
            for k in 0..(d % 7) {
                let t = format!("詞{}", (d * 31 + k * 17) % 400);
                if want.get(&t).and_then(|l| l.last()).map(|e| e.0) == Some(d) {
                    continue;
                }
                let tf = 1 + ((d + k) % 3) as u16;
                b.push(&t, d, tf);
                want.entry(t).or_default().push((d, tf));
            }
        }
        let mut p = b.finish();
        let heap_before = p.heap_bytes();
        let bytes = p.list_bytes();
        let dir = std::env::temp_dir().join(format!("fincial-postings-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (words, entries, word_bytes) = (p.len(), p.entries(), p.word_bytes());
        let order: Vec<String> = p.iter().map(|(t, _)| t.to_string()).collect();
        let n = p.spill(&dir);
        if cfg!(unix) {
            // 段落表＋詞的字串＋三串位置（每個 4 個位元組）
            assert_eq!(n, (bytes + word_bytes + 4 * (words + 2 * (words + 1))) as u64);
            assert!(p.is_spilled());
            assert!(p.heap_bytes() <= heap_before - bytes - word_bytes);
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0, "檔名都刪掉了");
        } else {
            assert_eq!(n, 0);
            assert!(!p.is_spilled());
        }
        assert_eq!(p.list_bytes(), bytes);
        assert_eq!((p.len(), p.entries(), p.word_bytes()), (words, entries, word_bytes));
        assert_eq!(p.iter().map(|(t, _)| t.to_string()).collect::<Vec<_>>(), order, "詞的順序不變");
        assert!(p.get("沒有這個詞").is_none());
        for (t, l) in &want {
            let got = p.get(t).unwrap();
            assert_eq!(got.iter().collect::<Vec<_>>(), *l, "{t}");
            for &(d, tf) in l {
                assert_eq!(got.tf_of(d), Some(tf));
            }
        }
        assert_eq!(p.spill(&dir), 0, "放過的不再放");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn varint_round_trip() {
        for v in [0u64, 1, 127, 128, 16_383, 16_384, u64::from(u32::MAX), u64::from(u32::MAX) << 1 | 1] {
            let mut buf = [0u8; 10];
            let mut pos = 0;
            put_varint(&mut buf, &mut pos, v);
            assert_eq!(pos, varint_len(v), "{v}");
            let mut r = 0;
            assert_eq!(get_varint(&buf, &mut r), v);
            assert_eq!(r, pos);
        }
        let empty = Postings::default();
        assert_eq!((empty.len(), empty.entries()), (0, 0));
        assert!(empty.get("詞").is_none());
    }
}

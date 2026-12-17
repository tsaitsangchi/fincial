//! 一段的文字，壓縮起來放在記憶體裡（2026-12-16 省記憶體）。
//!
//! 書庫 1,158 本、62 萬段的文字約 734 MB，是網頁版記憶體裡最大的一塊之一。每一段各自用 deflate 壓縮（2026-12-16 全部書量：
//! 734 MB → 466 MB，約剩 64%；一段一段壓，任何一段都能單獨讀出來，不用解開整本書，解開一段約 8.4 微秒）。
//! 壓縮後沒有比較小的（很短的段落）就存原文。
//! 存成 JSON（book.json）時寫的還是原文，檔案格式不變；讀回來的字和原本一模一樣。
//!
//! 2026-12-17 起載入書庫後，全部段落壓縮好的位元組再寫進一個檔案、用到才讀（[`spill_all`]，見 [`super::spill`]），
//! 網頁版記憶體裡不再放這約 466 MB；讀出來的字一模一樣。

use std::borrow::Cow;
use std::fmt;
use std::io;
use std::path::Path;
use std::sync::Arc;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::spill::{self, Mapped};

/// 第一個位元組：後面是原文
const RAW: u8 = 0;
/// 第一個位元組：後面是 deflate 壓縮的原文
const DEFLATE: u8 = 1;
/// 壓縮等級 1（2026-12-16 全部書量：存 466 MB，等級 6 存 446 MB、大約小 4.5%；壓縮 14 秒對 19 秒，載入書比較快）
const LEVEL: u8 = 1;

/// 一段的文字（壓縮放）。用 [`PText::get`] 讀出原文
#[derive(Clone, Default)]
pub struct PText(Repr);

#[derive(Clone)]
enum Repr {
    /// 放在記憶體裡
    Own(Box<[u8]>),
    /// 放到檔案的那一整塊（[`spill_all`]）裡，從第幾個位元組開始、幾個位元組
    Map(Arc<Mapped>, u64, u32),
}

impl Default for Repr {
    fn default() -> Self {
        Repr::Own(Box::default())
    }
}

impl PText {
    pub fn new(s: &str) -> Self {
        if s.is_empty() {
            return Self::default();
        }
        let z = miniz_oxide::deflate::compress_to_vec(s.as_bytes(), LEVEL);
        let (tag, body) = if z.len() < s.len() { (DEFLATE, z.as_slice()) } else { (RAW, s.as_bytes()) };
        let mut v = Vec::with_capacity(1 + body.len());
        v.push(tag);
        v.extend_from_slice(body);
        Self(Repr::Own(v.into_boxed_slice()))
    }

    /// 存著的位元組（第一個位元組是 RAW／DEFLATE，後面是原文或壓縮的原文；空的段落是空的）
    fn stored(&self) -> &[u8] {
        match &self.0 {
            Repr::Own(b) => b,
            Repr::Map(m, off, len) => {
                let a = *off as usize;
                &m[a..a + *len as usize]
            }
        }
    }

    /// 原文
    pub fn get(&self) -> Cow<'_, str> {
        match self.stored().split_first() {
            None => Cow::Borrowed(""),
            Some((&RAW, body)) => Cow::Borrowed(std::str::from_utf8(body).expect("原文是 UTF-8")),
            Some((_, body)) => {
                let v = miniz_oxide::inflate::decompress_to_vec(body).expect("壓縮的文字解得開");
                Cow::Owned(String::from_utf8(v).expect("原文是 UTF-8"))
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.stored().is_empty()
    }

    /// 存著幾個位元組（壓縮後，不含指標）
    pub fn stored_len(&self) -> usize {
        self.stored().len()
    }

    /// 放到檔案了（[`spill_all`]）
    pub fn is_spilled(&self) -> bool {
        matches!(self.0, Repr::Map(..))
    }
}

/// 存著的位元組一樣就是一樣（放在記憶體或放到檔案都一樣）
impl PartialEq for PText {
    fn eq(&self, other: &Self) -> bool {
        self.stored() == other.stored()
    }
}

impl Eq for PText {}

/// 這些段落的文字依序寫進 `dir` 裡的一個檔案，改成從檔案讀（[`spill::spill_with`]）；讀出來的字一模一樣。
/// 回傳寫了幾個位元組；放不了（不是 unix、寫不了檔案）時一段都不改，回傳錯誤
pub fn spill_all(texts: &mut [&mut PText], dir: &Path) -> io::Result<u64> {
    let mut at: Vec<(u64, u32)> = Vec::with_capacity(texts.len());
    let map = spill::spill_with(dir, |w| {
        let mut off = 0u64;
        for t in texts.iter() {
            let b = t.stored();
            w.write_all(b)?;
            at.push((off, u32::try_from(b.len()).map_err(io::Error::other)?));
            off += b.len() as u64;
        }
        Ok(())
    })?;
    let total = map.len() as u64;
    let map = Arc::new(map);
    for (t, (off, len)) in texts.iter_mut().zip(at) {
        **t = PText(Repr::Map(map.clone(), off, len));
    }
    Ok(total)
}

impl From<&str> for PText {
    fn from(s: &str) -> Self {
        Self::new(s)
    }
}

impl From<String> for PText {
    fn from(s: String) -> Self {
        Self::new(&s)
    }
}

impl fmt::Debug for PText {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&*self.get(), f)
    }
}

impl Serialize for PText {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_str(&self.get())
    }
}

impl<'de> Deserialize<'de> for PText {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl Visitor<'_> for V {
            type Value = PText;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("一段文字")
            }
            fn visit_str<E: de::Error>(self, s: &str) -> Result<PText, E> {
                Ok(PText::new(s))
            }
        }
        d.deserialize_str(V)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn same_text_back_and_same_json() {
        let long_zh = "資本市場的價格反映所有公開資訊，".repeat(40);
        let samples = ["", "a", "短", "Rust 的所有權：每個值只有一個擁有者。", long_zh.as_str(), "emoji 😀 與\n換行\t和 \"引號\" \\ 反斜線", &"x".repeat(5000)];
        for s in samples {
            let t = PText::new(s);
            assert_eq!(t.get(), s);
            assert_eq!(t.is_empty(), s.is_empty());
            // 存成 JSON 和原本的 String 一模一樣，讀回來也一樣
            let js = serde_json::to_string(&t).unwrap();
            assert_eq!(js, serde_json::to_string(s).unwrap());
            let back: PText = serde_json::from_str(&js).unwrap();
            assert_eq!(back, t);
            assert_eq!(back.get(), s);
            assert_eq!(format!("{t:?}"), format!("{s:?}"));
        }
        // 長的中文壓縮後小很多；很短的存原文（只多 1 個位元組）
        assert!(PText::new(&long_zh).stored_len() < long_zh.len() / 4);
        assert_eq!(PText::new("短").stored_len(), 1 + "短".len());
        assert!(matches!(PText::new("短").get(), Cow::Borrowed(_)));
    }

    #[test]
    fn spilled_text_reads_the_same() {
        let dir = std::env::temp_dir().join(format!("fincial-ptext-spill-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let long_zh = "本益比是股價除以每股盈餘，".repeat(60);
        let samples: Vec<String> = ["", "a", "短", "Rust 的所有權", long_zh.as_str(), "emoji 😀\n換行", &"y".repeat(9000)]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let mut texts: Vec<PText> = samples.iter().map(|s| PText::new(s)).collect();
        let before = texts.clone();
        let mut refs: Vec<&mut PText> = texts.iter_mut().collect();
        let r = spill_all(&mut refs, &dir);
        if cfg!(unix) {
            let total: usize = before.iter().map(PText::stored_len).sum();
            assert_eq!(r.unwrap(), total as u64);
            assert!(texts.iter().all(PText::is_spilled));
            // 檔名已經刪掉
            assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
        } else {
            assert!(r.is_err());
            assert!(texts.iter().all(|t| !t.is_spilled()));
        }
        for ((t, b), s) in texts.iter().zip(&before).zip(&samples) {
            assert_eq!(t.get(), s.as_str());
            assert_eq!(t, b, "放到檔案前後一樣");
            assert_eq!(t.is_empty(), s.is_empty());
            assert_eq!(t.stored_len(), b.stored_len());
            assert_eq!(serde_json::to_string(t).unwrap(), serde_json::to_string(s).unwrap());
            // 複製的也讀得到（共用同一塊）
            assert_eq!(t.clone().get(), s.as_str());
        }
        // 原文的段落讀出來不用另外配置記憶體
        assert!(matches!(texts[2].get(), Cow::Borrowed(_)));
        drop(before);
        let keep = texts[4].clone();
        drop(texts);
        assert_eq!(keep.get(), long_zh.as_str(), "其他段落放掉以後，留著的那段照樣讀得到");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

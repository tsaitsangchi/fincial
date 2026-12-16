//! 一段的文字，壓縮起來放在記憶體裡（2026-12-16 省記憶體）。
//!
//! 書庫 1,158 本、62 萬段的文字約 734 MB，是網頁版記憶體裡最大的一塊之一。每一段各自用 deflate 壓縮（2026-12-16 全部書量：
//! 734 MB → 466 MB，約剩 64%；一段一段壓，任何一段都能單獨讀出來，不用解開整本書，解開一段約 8.4 微秒）。
//! 壓縮後沒有比較小的（很短的段落）就存原文。
//! 存成 JSON（book.json）時寫的還是原文，檔案格式不變；讀回來的字和原本一模一樣。

use std::borrow::Cow;
use std::fmt;

use serde::de::{self, Visitor};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

/// 第一個位元組：後面是原文
const RAW: u8 = 0;
/// 第一個位元組：後面是 deflate 壓縮的原文
const DEFLATE: u8 = 1;
/// 壓縮等級 1（2026-12-16 全部書量：存 466 MB，等級 6 存 446 MB、大約小 4.5%；壓縮 14 秒對 19 秒，載入書比較快）
const LEVEL: u8 = 1;

/// 一段的文字（壓縮放）。用 [`PText::get`] 讀出原文
#[derive(Clone, Default, PartialEq, Eq)]
pub struct PText(Box<[u8]>);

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
        Self(v.into_boxed_slice())
    }

    /// 原文
    pub fn get(&self) -> Cow<'_, str> {
        match self.0.split_first() {
            None => Cow::Borrowed(""),
            Some((&RAW, body)) => Cow::Borrowed(std::str::from_utf8(body).expect("原文是 UTF-8")),
            Some((_, body)) => {
                let v = miniz_oxide::inflate::decompress_to_vec(body).expect("壓縮的文字解得開");
                Cow::Owned(String::from_utf8(v).expect("原文是 UTF-8"))
            }
        }
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// 放在記憶體裡佔幾個位元組（壓縮後，不含 16 個位元組的指標）
    pub fn stored_len(&self) -> usize {
        self.0.len()
    }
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
}

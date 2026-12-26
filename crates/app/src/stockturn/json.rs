//! 照順序的 JSON：Python 的 dict 會記得放進去的順序，頁面有幾處照這個順序列出（例如四種走勢的範圍），
//! 所以個股轉折寫出的檔案也照 Python 的順序；讀檔時照檔案裡的順序。數字分整數和小數（Python 的 int／float）。
//! `set` 和 Python 的 `d[k] = v` 一樣：已經有的鍵留在原位，新的鍵放最後。

use std::fmt;

use serde::de::{Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde::ser::{Serialize, SerializeMap, SerializeSeq, Serializer};

#[derive(Clone, Debug, Default, PartialEq)]
pub enum J {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

pub static NULL: J = J::Null;

impl J {
    pub fn obj() -> J {
        J::Obj(Vec::new())
    }

    /// d.get(k)（沒有或不是物件時是 null）
    pub fn get(&self, k: &str) -> &J {
        match self {
            J::Obj(m) => m.iter().find(|(a, _)| a == k).map_or(&NULL, |(_, v)| v),
            _ => &NULL,
        }
    }

    /// 一層一層往下找（Python 的 .get(a, {}).get(b, {})…）
    pub fn at(&self, path: &[&str]) -> &J {
        path.iter().fold(self, |v, k| v.get(k))
    }

    pub fn has(&self, k: &str) -> bool {
        matches!(self, J::Obj(m) if m.iter().any(|(a, _)| a == k))
    }

    pub fn get_mut(&mut self, k: &str) -> Option<&mut J> {
        match self {
            J::Obj(m) => m.iter_mut().find(|(a, _)| a == k).map(|(_, v)| v),
            _ => None,
        }
    }

    /// d[k] = v：已經有的鍵留在原位，新的鍵放最後
    pub fn set(&mut self, k: &str, v: impl Into<J>) {
        let v = v.into();
        match self {
            J::Obj(m) => match m.iter_mut().find(|(a, _)| a == k) {
                Some(e) => e.1 = v,
                None => m.push((k.to_string(), v)),
            },
            _ => panic!("不是物件，不能設定 {k}"),
        }
    }

    /// d.update({...})：照順序一個一個 set
    pub fn update(&mut self, other: J) {
        if let J::Obj(m) = other {
            for (k, v) in m {
                self.set(&k, v);
            }
        }
    }

    /// d.pop(k, None)
    pub fn remove(&mut self, k: &str) -> Option<J> {
        match self {
            J::Obj(m) => m.iter().position(|(a, _)| a == k).map(|i| m.remove(i).1),
            _ => None,
        }
    }

    pub fn f64(&self) -> Option<f64> {
        match self {
            J::Int(i) => Some(*i as f64),
            J::Num(x) => Some(*x),
            _ => None,
        }
    }

    pub fn str(&self) -> Option<&str> {
        match self {
            J::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn bool(&self) -> Option<bool> {
        match self {
            J::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn arr(&self) -> &[J] {
        match self {
            J::Arr(v) => v,
            _ => &[],
        }
    }

    pub fn entries(&self) -> &[(String, J)] {
        match self {
            J::Obj(m) => m,
            _ => &[],
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, J::Null)
    }

    /// Python 的真假：None、False、0、空字串、空清單、空 dict 是假（NaN 是真）
    pub fn truthy(&self) -> bool {
        match self {
            J::Null => false,
            J::Bool(b) => *b,
            J::Int(i) => *i != 0,
            J::Num(x) => *x != 0.0,
            J::Str(s) => !s.is_empty(),
            J::Arr(v) => !v.is_empty(),
            J::Obj(m) => !m.is_empty(),
        }
    }

    /// 數字清單（不是數字的當 NaN）
    pub fn f64s(&self) -> Vec<f64> {
        self.arr().iter().map(|v| v.f64().unwrap_or(f64::NAN)).collect()
    }

    /// 讀 JSON 檔（照檔案裡的順序）；沒有檔案時是 null
    pub fn read(path: &std::path::Path) -> anyhow::Result<J> {
        if !path.exists() {
            return Ok(J::Null);
        }
        let text = std::fs::read_to_string(path)?;
        serde_json::from_str(&text).map_err(|e| anyhow::anyhow!("{} 讀不懂：{e}", path.display()))
    }

    /// Python 的 json.dumps(..., indent=1)（數字的寫法可能不同，值相同）
    pub fn pretty(&self) -> String {
        let mut buf = Vec::new();
        let mut ser = serde_json::Serializer::with_formatter(&mut buf, serde_json::ser::PrettyFormatter::with_indent(b" "));
        self.serialize(&mut ser).expect("寫 JSON");
        String::from_utf8(buf).expect("UTF-8")
    }

    pub fn compact(&self) -> String {
        serde_json::to_string(self).expect("寫 JSON")
    }
}

/// 和 Python 的 repr(float) 相同的寫法（例如 0.0、1e-05；記進資料庫的文字和 Python 寫的一樣）
pub fn py_float(x: f64) -> String {
    if x.is_nan() {
        return "NaN".into();
    }
    if x.is_infinite() {
        return if x > 0.0 { "Infinity" } else { "-Infinity" }.into();
    }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0" } else { "0.0" }.into();
    }
    // 最短又能讀回同一個數的位數（和 Python 相同），再照 Python 的規則決定要不要用指數
    let e = format!("{x:e}"); // 例如 1.2345e-5、1e16
    let (mant, exp) = e.split_once('e').expect("指數");
    let exp: i32 = exp.parse().expect("指數");
    let (neg, mant) = mant.strip_prefix('-').map_or((false, mant), |m| (true, m));
    let digits: String = mant.chars().filter(|c| *c != '.').collect();
    let decpt = exp + 1; // 小數點在第幾位之後
    let body = if !(-3..=16).contains(&decpt) {
        let m = if digits.len() > 1 { format!("{}.{}", &digits[..1], &digits[1..]) } else { digits.clone() };
        format!("{m}e{}{:02}", if exp < 0 { '-' } else { '+' }, exp.abs())
    } else if decpt <= 0 {
        format!("0.{}{}", "0".repeat((-decpt) as usize), digits)
    } else if decpt as usize >= digits.len() {
        format!("{}{}.0", digits, "0".repeat(decpt as usize - digits.len()))
    } else {
        format!("{}.{}", &digits[..decpt as usize], &digits[decpt as usize..])
    };
    if neg { format!("-{body}") } else { body }
}

/// Python 的 json.dumps(v, ensure_ascii=False, indent=…)：indent = Some(n) 時換行、每層縮排 n 格（分隔是 "," 和 ": "）；
/// None 時寫成一行（分隔是 ", " 和 ": "）。小數照 Python 的 repr，NaN／無限大寫成 NaN／Infinity（Python 預設 allow_nan=True）
pub fn py_dumps(v: &J, indent: Option<usize>) -> String {
    let mut s = String::new();
    write_py(v, indent, 0, &mut s);
    s
}

fn py_newline(indent: Option<usize>, level: usize, s: &mut String) {
    if let Some(n) = indent {
        s.push('\n');
        s.extend(std::iter::repeat_n(' ', n * level));
    }
}

fn push_json_str(t: &str, s: &mut String) {
    s.push('"');
    for c in t.chars() {
        match c {
            '"' => s.push_str("\\\""),
            '\\' => s.push_str("\\\\"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            '\u{8}' => s.push_str("\\b"),
            '\u{c}' => s.push_str("\\f"),
            c if (c as u32) < 0x20 => s.push_str(&format!("\\u{:04x}", c as u32)),
            c => s.push(c),
        }
    }
    s.push('"');
}

fn write_py(v: &J, indent: Option<usize>, level: usize, s: &mut String) {
    let sep = if indent.is_some() { "," } else { ", " };
    match v {
        J::Null => s.push_str("null"),
        J::Bool(b) => s.push_str(if *b { "true" } else { "false" }),
        J::Int(i) => s.push_str(&i.to_string()),
        J::Num(x) => s.push_str(&py_float(*x)),
        J::Str(t) => push_json_str(t, s),
        J::Arr(a) if a.is_empty() => s.push_str("[]"),
        J::Obj(m) if m.is_empty() => s.push_str("{}"),
        J::Arr(a) => {
            s.push('[');
            for (k, e) in a.iter().enumerate() {
                if k > 0 {
                    s.push_str(sep);
                }
                py_newline(indent, level + 1, s);
                write_py(e, indent, level + 1, s);
            }
            py_newline(indent, level, s);
            s.push(']');
        }
        J::Obj(m) => {
            s.push('{');
            for (k, (key, e)) in m.iter().enumerate() {
                if k > 0 {
                    s.push_str(sep);
                }
                py_newline(indent, level + 1, s);
                push_json_str(key, s);
                s.push_str(": ");
                write_py(e, indent, level + 1, s);
            }
            py_newline(indent, level, s);
            s.push('}');
        }
    }
}

/// Python 的 str(x)（f-string 裡沒有格式時）：None、True、1.0、nan
pub fn py_text(v: &J) -> String {
    match v {
        J::Null => "None".into(),
        J::Bool(b) => if *b { "True" } else { "False" }.into(),
        J::Int(i) => i.to_string(),
        J::Num(x) if x.is_nan() => "nan".into(),
        J::Num(x) if x.is_infinite() => if *x > 0.0 { "inf" } else { "-inf" }.into(),
        J::Num(x) => py_float(*x),
        J::Str(s) => s.clone(),
        other => py_dumps(other, None),
    }
}

/// Python 的 repr(x)（印出 dict、list 時；字串用單引號，含單引號又不含雙引號時用雙引號）
pub fn py_repr(v: &J) -> String {
    match v {
        J::Str(s) => {
            let q = if s.contains('\'') && !s.contains('"') { '"' } else { '\'' };
            let mut out = String::from(q);
            for ch in s.chars() {
                match ch {
                    '\\' => out.push_str("\\\\"),
                    '\n' => out.push_str("\\n"),
                    '\r' => out.push_str("\\r"),
                    '\t' => out.push_str("\\t"),
                    c if c == q => {
                        out.push('\\');
                        out.push(c);
                    }
                    c if (c as u32) < 0x20 || c as u32 == 0x7f => out.push_str(&format!("\\x{:02x}", c as u32)),
                    c => out.push(c),
                }
            }
            out.push(q);
            out
        }
        J::Arr(a) => format!("[{}]", a.iter().map(py_repr).collect::<Vec<_>>().join(", ")),
        J::Obj(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}: {}", py_repr(&J::Str(k.clone())), py_repr(v))).collect::<Vec<_>>().join(", ")),
        other => py_text(other),
    }
}

/// Python 的 f"{x:.{prec}f}"（plus：f"{x:+.{prec}f}"）；Rust 和 Python 一樣照二進位的實際值四捨六入五成雙
pub fn py_fixed(x: f64, prec: usize, plus: bool) -> String {
    if x.is_nan() {
        return format!("{}nan", if plus { "+" } else { "" });
    }
    if x.is_infinite() {
        return format!("{}inf", if x < 0.0 { "-" } else if plus { "+" } else { "" });
    }
    let sign = if plus && !x.is_sign_negative() { "+" } else { "" };
    format!("{sign}{x:.prec$}")
}

/// Python 的 f"{x:.{prec}%}"（先乘 100 再照小數位數四捨五入）
pub fn py_pct(x: f64, prec: usize, plus: bool) -> String {
    format!("{}%", py_fixed(x * 100.0, prec, plus))
}

/// Python 的 f"{n:,}"
pub fn py_commas(n: i64) -> String {
    let s = n.unsigned_abs().to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    if n < 0 { format!("-{out}") } else { out }
}

/// Python 的 round(x, n)：照二進位的實際值四捨六入五成雙
pub fn py_round(x: f64, n: usize) -> f64 {
    if !x.is_finite() {
        return x;
    }
    format!("{x:.n$}").parse().expect("數字")
}

impl From<f64> for J {
    fn from(x: f64) -> J {
        J::Num(x)
    }
}

impl From<i64> for J {
    fn from(x: i64) -> J {
        J::Int(x)
    }
}

impl From<i32> for J {
    fn from(x: i32) -> J {
        J::Int(i64::from(x))
    }
}

impl From<usize> for J {
    fn from(x: usize) -> J {
        J::Int(x as i64)
    }
}

impl From<bool> for J {
    fn from(x: bool) -> J {
        J::Bool(x)
    }
}

impl From<&str> for J {
    fn from(x: &str) -> J {
        J::Str(x.to_string())
    }
}

impl From<String> for J {
    fn from(x: String) -> J {
        J::Str(x)
    }
}

impl From<&String> for J {
    fn from(x: &String) -> J {
        J::Str(x.clone())
    }
}

impl From<&J> for J {
    fn from(x: &J) -> J {
        x.clone()
    }
}

impl From<Vec<J>> for J {
    fn from(x: Vec<J>) -> J {
        J::Arr(x)
    }
}

impl From<Vec<f64>> for J {
    fn from(x: Vec<f64>) -> J {
        J::Arr(x.into_iter().map(J::Num).collect())
    }
}

impl From<&[f64]> for J {
    fn from(x: &[f64]) -> J {
        J::Arr(x.iter().map(|v| J::Num(*v)).collect())
    }
}

impl From<Vec<String>> for J {
    fn from(x: Vec<String>) -> J {
        J::Arr(x.into_iter().map(J::Str).collect())
    }
}

impl<T: Into<J>> From<Option<T>> for J {
    fn from(x: Option<T>) -> J {
        x.map_or(J::Null, Into::into)
    }
}

/// 照順序建一個物件：jo! { "a" => 1.0, "b" => "x" }
macro_rules! jo {
    ($($k:expr => $v:expr),* $(,)?) => {
        $crate::stockturn::json::J::Obj(vec![$((($k).to_string(), $crate::stockturn::json::J::from($v))),*])
    };
}
pub(crate) use jo;

impl Serialize for J {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self {
            J::Null => s.serialize_unit(),
            J::Bool(b) => s.serialize_bool(*b),
            J::Int(i) => s.serialize_i64(*i),
            J::Num(x) => {
                if x.is_finite() { s.serialize_f64(*x) } else { s.serialize_unit() }
            }
            J::Str(t) => s.serialize_str(t),
            J::Arr(v) => {
                let mut q = s.serialize_seq(Some(v.len()))?;
                for e in v {
                    q.serialize_element(e)?;
                }
                q.end()
            }
            J::Obj(m) => {
                let mut q = s.serialize_map(Some(m.len()))?;
                for (k, e) in m {
                    q.serialize_entry(k, e)?;
                }
                q.end()
            }
        }
    }
}

struct JVisitor;

impl<'de> Visitor<'de> for JVisitor {
    type Value = J;

    fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
        f.write_str("JSON")
    }

    fn visit_bool<E>(self, v: bool) -> Result<J, E> {
        Ok(J::Bool(v))
    }

    fn visit_i64<E>(self, v: i64) -> Result<J, E> {
        Ok(J::Int(v))
    }

    fn visit_u64<E>(self, v: u64) -> Result<J, E> {
        Ok(i64::try_from(v).map_or(J::Num(v as f64), J::Int))
    }

    fn visit_f64<E>(self, v: f64) -> Result<J, E> {
        Ok(J::Num(v))
    }

    fn visit_str<E>(self, v: &str) -> Result<J, E> {
        Ok(J::Str(v.to_string()))
    }

    fn visit_string<E>(self, v: String) -> Result<J, E> {
        Ok(J::Str(v))
    }

    fn visit_unit<E>(self) -> Result<J, E> {
        Ok(J::Null)
    }

    fn visit_none<E>(self) -> Result<J, E> {
        Ok(J::Null)
    }

    fn visit_some<D: Deserializer<'de>>(self, d: D) -> Result<J, D::Error> {
        J::deserialize(d)
    }

    fn visit_seq<A: SeqAccess<'de>>(self, mut a: A) -> Result<J, A::Error> {
        let mut v = Vec::new();
        while let Some(e) = a.next_element()? {
            v.push(e);
        }
        Ok(J::Arr(v))
    }

    fn visit_map<A: MapAccess<'de>>(self, mut a: A) -> Result<J, A::Error> {
        let mut m: Vec<(String, J)> = Vec::new();
        while let Some((k, v)) = a.next_entry::<String, J>()? {
            match m.iter_mut().find(|(x, _)| *x == k) {
                Some(e) => e.1 = v, // 重複的鍵：和 Python 一樣留在第一次的位置、用後面的值
                None => m.push((k, v)),
            }
        }
        Ok(J::Obj(m))
    }
}

impl<'de> Deserialize<'de> for J {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<J, D::Error> {
        d.deserialize_any(JVisitor)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_order_like_python_dicts() {
        let mut a: J = serde_json::from_str(r#"{"b": 1, "a": 2.5, "c": [true, null]}"#).unwrap();
        a.set("a", 3);
        a.set("d", "x");
        assert_eq!(a.compact(), r#"{"b":1,"a":3,"c":[true,null],"d":"x"}"#);
        a.remove("b");
        assert_eq!(a.entries()[0].0, "a");
        assert_eq!(a.at(&["c"]).arr().len(), 2);
        assert!(a.at(&["zz", "y"]).is_null());
        assert!(!J::Arr(vec![]).truthy() && J::Num(f64::NAN).truthy());
    }

    #[test]
    fn writes_floats_and_rounds_like_python() {
        // Python：repr(0.0)、repr(1.0)、repr(0.1234)、repr(1e-05)、repr(0.0001)、repr(123456.0)、repr(1e16)、repr(-2.5e-07)
        let got: Vec<String> = [0.0, 1.0, 0.1234, 1e-5, 0.0001, 123456.0, 1e16, -2.5e-7].iter().map(|x| py_float(*x)).collect();
        assert_eq!(got, ["0.0", "1.0", "0.1234", "1e-05", "0.0001", "123456.0", "1e+16", "-2.5e-07"]);
        // Python：round(0.03125, 4) = 0.0312、round(0.09375, 4) = 0.0938、round(0.123456, 4) = 0.1235、round(2.675, 2) = 2.67
        assert_eq!([py_round(0.03125, 4), py_round(0.09375, 4), py_round(0.123456, 4), py_round(2.675, 2)], [0.0312, 0.0938, 0.1235, 2.67]);
    }
}

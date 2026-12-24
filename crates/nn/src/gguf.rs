//! GGUF 第 3 版：llama.cpp、Ollama 用的模型檔格式。一個檔裡有說明（名稱 → 值）和很多張有名字的數字表。
//! 規格：<https://github.com/ggml-org/ggml/blob/master/docs/gguf.md>
//!
//! 只做用得到的：小端序，表是沒有壓縮的 f32、f64、i16。說明的每一種值都讀得懂，所以拿到別人的模型檔（例如語言模型）
//! 也看得出來是什麼。格式本身沒有檢查碼：寫的時候算一個放進說明，讀的時候核對，檔案傳到一半斷掉、壞掉都看得出來。

use std::borrow::Cow;
use std::io::{Error, ErrorKind, Read, Result, Write};

const MAGIC: &[u8; 4] = b"GGUF";
const VERSION: u32 = 3;
/// 每張表從這個數字的倍數開始放
const ALIGN: u64 = 32;
/// 壞掉的檔案不要讓它佔掉整台的記憶體：一段文字最長、最多幾個說明和表、陣列最多幾層
const MAX_TEXT: u64 = 1 << 24;
const MAX_ITEMS: u64 = 1 << 20;
const MAX_NEST: usize = 4;

/// 說明的值（比較小的整數讀進來都放大成 32 位元）
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U32(u32),
    I32(i32),
    U64(u64),
    I64(i64),
    F32(f32),
    F64(f64),
    Bool(bool),
    Text(String),
    /// 裡面每一個都要是同一種
    List(Vec<Value>),
}

impl Value {
    fn kind(&self) -> u32 {
        match self {
            Self::U32(_) => 4,
            Self::I32(_) => 5,
            Self::F32(_) => 6,
            Self::Bool(_) => 7,
            Self::Text(_) => 8,
            Self::List(_) => 9,
            Self::U64(_) => 10,
            Self::I64(_) => 11,
            Self::F64(_) => 12,
        }
    }

    pub fn text(&self) -> Option<&str> {
        if let Self::Text(s) = self { Some(s) } else { None }
    }

    /// 不是負的整數
    pub fn whole(&self) -> Option<u64> {
        match self {
            Self::U32(v) => Some(u64::from(*v)),
            Self::U64(v) => Some(*v),
            _ => None,
        }
    }

    pub fn number(&self) -> Option<f64> {
        if let Self::F64(v) = self { Some(*v) } else { None }
    }

    pub fn list(&self) -> Option<&[Value]> {
        if let Self::List(v) = self { Some(v) } else { None }
    }

    fn write(&self, f: &mut impl Write) -> Result<()> {
        match self {
            Self::U32(v) => f.write_all(&v.to_le_bytes()),
            Self::I32(v) => f.write_all(&v.to_le_bytes()),
            Self::U64(v) => f.write_all(&v.to_le_bytes()),
            Self::I64(v) => f.write_all(&v.to_le_bytes()),
            Self::F32(v) => f.write_all(&v.to_le_bytes()),
            Self::F64(v) => f.write_all(&v.to_le_bytes()),
            Self::Bool(v) => f.write_all(&[u8::from(*v)]),
            Self::Text(s) => write_text(f, s),
            Self::List(v) => {
                let kind = v.first().map_or(8, Value::kind);
                if v.iter().any(|x| x.kind() != kind) {
                    return Err(bad("陣列裡的值要是同一種"));
                }
                f.write_all(&kind.to_le_bytes())?;
                f.write_all(&(v.len() as u64).to_le_bytes())?;
                v.iter().try_for_each(|x| x.write(f))
            }
        }
    }

    fn read(f: &mut impl Read, kind: u32, nest: usize) -> Result<Self> {
        Ok(match kind {
            0 => Self::U32(u32::from(bytes::<1>(f)?[0])),
            1 => Self::I32(i32::from(i8::from_le_bytes(bytes(f)?))),
            2 => Self::U32(u32::from(u16::from_le_bytes(bytes(f)?))),
            3 => Self::I32(i32::from(i16::from_le_bytes(bytes(f)?))),
            4 => Self::U32(u32::from_le_bytes(bytes(f)?)),
            5 => Self::I32(i32::from_le_bytes(bytes(f)?)),
            6 => Self::F32(f32::from_le_bytes(bytes(f)?)),
            7 => Self::Bool(match bytes::<1>(f)?[0] {
                0 => false,
                1 => true,
                _ => return Err(bad("是非只能是 0 或 1")),
            }),
            8 => Self::Text(read_text(f)?),
            9 if nest < MAX_NEST => {
                let (kind, n) = (u32::from_le_bytes(bytes(f)?), u64::from_le_bytes(bytes(f)?));
                // 讀不到就會停，所以不用先相信它說的個數
                let mut v = Vec::new();
                for _ in 0..n {
                    v.push(Self::read(f, kind, nest + 1)?);
                }
                Self::List(v)
            }
            10 => Self::U64(u64::from_le_bytes(bytes(f)?)),
            11 => Self::I64(i64::from_le_bytes(bytes(f)?)),
            12 => Self::F64(f64::from_le_bytes(bytes(f)?)),
            k => return Err(bad(&format!("沒有第 {k} 種值"))),
        })
    }
}

/// 一張表的數字
#[derive(Debug, Clone, PartialEq)]
pub enum Data<'a> {
    F32(Cow<'a, [f32]>),
    F64(Cow<'a, [f64]>),
    I16(Cow<'a, [i16]>),
}

impl Data<'_> {
    fn kind(&self) -> u32 {
        match self {
            Self::F32(_) => 0,
            Self::I16(_) => 25,
            Self::F64(_) => 28,
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::F32(v) => v.len(),
            Self::F64(v) => v.len(),
            Self::I16(v) => v.len(),
        }
    }

    fn write(&self, f: &mut impl Write) -> Result<()> {
        match self {
            Self::F32(v) => v.iter().try_for_each(|x| f.write_all(&x.to_le_bytes())),
            Self::F64(v) => v.iter().try_for_each(|x| f.write_all(&x.to_le_bytes())),
            Self::I16(v) => v.iter().try_for_each(|x| f.write_all(&x.to_le_bytes())),
        }
    }
}

/// 一張有名字的表。`dims` 照這個格式的習慣：第一個是「最靠在一起的」，例如一列 15 個、共 26 列是 `[15, 26]`
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<'a> {
    pub name: String,
    pub dims: Vec<u64>,
    pub data: Data<'a>,
}

/// 一張表的說明（內容還沒讀）
#[derive(Debug, Clone, PartialEq)]
pub struct Info {
    pub name: String,
    pub dims: Vec<u64>,
    /// 數字的種類：0 是 f32、25 是 i16、28 是 f64，其他是壓縮過的
    pub kind: u32,
    /// 從放表的地方算起
    pub offset: u64,
}

impl Info {
    /// 幾個數字；大到不合理的是 None
    pub fn count(&self) -> Option<u64> {
        self.dims.iter().try_fold(1u64, |n, d| n.checked_mul(*d)).filter(|n| *n < 1 << 40)
    }

    fn bytes(&self) -> Option<u64> {
        let one = match self.kind {
            0 => 4,
            25 => 2,
            28 => 8,
            _ => return None,
        };
        Some(self.count()? * one)
    }
}

/// 檔案的開頭：說明和有哪些表。只要看模型是什麼時，不用把整個檔讀進來
#[derive(Debug, Clone, PartialEq)]
pub struct Head {
    pub meta: Vec<(String, Value)>,
    pub tensors: Vec<Info>,
}

fn bad(what: &str) -> Error {
    Error::new(ErrorKind::InvalidData, format!("模型檔不對：{what}"))
}

fn bytes<const N: usize>(f: &mut impl Read) -> Result<[u8; N]> {
    let mut b = [0; N];
    f.read_exact(&mut b)?;
    Ok(b)
}

fn write_text(f: &mut impl Write, s: &str) -> Result<()> {
    f.write_all(&(s.len() as u64).to_le_bytes())?;
    f.write_all(s.as_bytes())
}

fn read_text(f: &mut impl Read) -> Result<String> {
    let n = u64::from_le_bytes(bytes(f)?);
    if n > MAX_TEXT {
        return Err(bad("文字太長"));
    }
    let mut v = Vec::new();
    if f.take(n).read_to_end(&mut v)? as u64 != n {
        return Err(ErrorKind::UnexpectedEof.into());
    }
    String::from_utf8(v).map_err(|_| bad("文字不是 UTF-8"))
}

fn padding(at: u64) -> usize {
    ((ALIGN - at % ALIGN) % ALIGN) as usize
}

/// 經過的都算：第幾個位元組、檢查碼（FNV-1a）
struct Checked<T> {
    inner: T,
    at: u64,
    sum: u64,
}

impl<T> Checked<T> {
    fn new(inner: T) -> Self {
        Self { inner, at: 0, sum: 0xcbf2_9ce4_8422_2325 }
    }

    fn add(&mut self, b: &[u8]) {
        self.at += b.len() as u64;
        for x in b {
            self.sum = (self.sum ^ u64::from(*x)).wrapping_mul(0x0100_0000_01b3);
        }
    }
}

impl<W: Write> Write for Checked<W> {
    fn write(&mut self, b: &[u8]) -> Result<usize> {
        let n = self.inner.write(b)?;
        self.add(&b[..n]);
        Ok(n)
    }

    fn flush(&mut self) -> Result<()> {
        self.inner.flush()
    }
}

impl<R: Read> Read for Checked<R> {
    fn read(&mut self, b: &mut [u8]) -> Result<usize> {
        let n = self.inner.read(b)?;
        self.add(&b[..n]);
        Ok(n)
    }
}

fn write_tensors(f: &mut impl Write, tensors: &[Tensor]) -> Result<u64> {
    let mut f = Checked::new(f);
    for t in tensors {
        t.data.write(&mut f)?;
        let pad = padding(f.at);
        f.write_all(&[0; ALIGN as usize][..pad])?;
    }
    Ok(f.sum)
}

/// 寫一個模型檔。`check` 是放檢查碼的那一欄叫什麼（不用自己放進 `meta`）
pub fn write(f: &mut impl Write, meta: &[(String, Value)], tensors: &[Tensor], check: &str) -> Result<()> {
    for t in tensors {
        let info = Info { name: t.name.clone(), dims: t.dims.clone(), kind: t.data.kind(), offset: 0 };
        if t.name.len() > 64 || t.dims.is_empty() || t.dims.len() > 4 || info.count() != Some(t.data.len() as u64) {
            return Err(bad(&format!("表 {} 的名字或大小", t.name)));
        }
    }
    if let Some((k, _)) = meta.iter().find(|(k, _)| !k.is_ascii() || k.is_empty()) {
        return Err(bad(&format!("說明的名稱只能用英文：{k}")));
    }
    let sum = write_tensors(&mut std::io::sink(), tensors)?;
    let mut f = Checked::new(f);
    f.write_all(MAGIC)?;
    f.write_all(&VERSION.to_le_bytes())?;
    f.write_all(&(tensors.len() as u64).to_le_bytes())?;
    f.write_all(&(meta.len() as u64 + 1).to_le_bytes())?;
    for (k, v) in meta.iter().map(|(k, v)| (k.as_str(), v)).chain([(check, &Value::U64(sum))]) {
        write_text(&mut f, k)?;
        f.write_all(&v.kind().to_le_bytes())?;
        v.write(&mut f)?;
    }
    let mut at = 0u64;
    for t in tensors {
        write_text(&mut f, &t.name)?;
        f.write_all(&(t.dims.len() as u32).to_le_bytes())?;
        t.dims.iter().try_for_each(|d| f.write_all(&d.to_le_bytes()))?;
        f.write_all(&t.data.kind().to_le_bytes())?;
        f.write_all(&at.to_le_bytes())?;
        let info = Info { name: String::new(), dims: t.dims.clone(), kind: t.data.kind(), offset: at };
        let end = at + info.bytes().expect("上面檢查過");
        at = end + padding(end) as u64;
    }
    let pad = padding(f.at);
    f.write_all(&[0; ALIGN as usize][..pad])?;
    write_tensors(&mut f.inner, tensors)?;
    f.flush()
}

impl Head {
    /// 只讀開頭
    pub fn read(f: &mut impl Read) -> Result<Self> {
        if &bytes::<4>(f)? != MAGIC {
            return Err(bad("不是 GGUF"));
        }
        let version = u32::from_le_bytes(bytes(f)?);
        if !(2..=VERSION).contains(&version) {
            return Err(bad(&format!("第 {version} 版的格式，這裡只讀得懂第 2、3 版")));
        }
        let (n_tensors, n_meta) = (u64::from_le_bytes(bytes(f)?), u64::from_le_bytes(bytes(f)?));
        if n_tensors > MAX_ITEMS || n_meta > MAX_ITEMS {
            return Err(bad("說明或表太多"));
        }
        let mut meta = Vec::new();
        for _ in 0..n_meta {
            let key = read_text(f)?;
            let kind = u32::from_le_bytes(bytes(f)?);
            meta.push((key, Value::read(f, kind, 0)?));
        }
        let mut tensors = Vec::new();
        for _ in 0..n_tensors {
            let name = read_text(f)?;
            let n = u32::from_le_bytes(bytes(f)?);
            if n > 8 {
                return Err(bad(&format!("表 {name} 有 {n} 維")));
            }
            let dims = (0..n).map(|_| Ok(u64::from_le_bytes(bytes(f)?))).collect::<Result<_>>()?;
            tensors.push(Info { name, dims, kind: u32::from_le_bytes(bytes(f)?), offset: u64::from_le_bytes(bytes(f)?) });
        }
        Ok(Self { meta, tensors })
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

/// 讀整個模型檔；`check` 那一欄的檢查碼要對得上
pub fn read(f: &mut impl Read, check: &str) -> Result<(Head, Vec<Tensor<'static>>)> {
    let mut f = Checked::new(f);
    let head = Head::read(&mut f)?;
    if head.get("general.alignment").and_then(Value::whole).is_some_and(|a| a != ALIGN) {
        return Err(bad("表的間隔不是 32"));
    }
    let pad = padding(f.at);
    f.read_exact(&mut [0; ALIGN as usize][..pad])?;
    let mut f = Checked::new(f.inner);
    let mut out = Vec::with_capacity(head.tensors.len());
    for t in &head.tensors {
        let len = t.bytes().ok_or_else(|| bad(&format!("表 {} 的種類或大小讀不懂", t.name)))?;
        if t.offset != f.at {
            return Err(bad(&format!("表 {} 的位置", t.name)));
        }
        let mut left = len;
        let mut buf = vec![0u8; 1 << 16];
        // 一次一小段：檔案其實沒有那麼大的話，讀到底就停，不會先要一大塊記憶體
        let mut pull = |take: &mut dyn FnMut(&[u8])| -> Result<()> {
            while left > 0 {
                let n = left.min(buf.len() as u64) as usize;
                f.read_exact(&mut buf[..n])?;
                take(&buf[..n]);
                left -= n as u64;
            }
            Ok(())
        };
        let data = match t.kind {
            0 => {
                let mut v = Vec::new();
                pull(&mut |b| v.extend(b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().expect("4 個")))))?;
                Data::F32(v.into())
            }
            28 => {
                let mut v = Vec::new();
                pull(&mut |b| v.extend(b.chunks_exact(8).map(|c| f64::from_le_bytes(c.try_into().expect("8 個")))))?;
                Data::F64(v.into())
            }
            _ => {
                let mut v = Vec::new();
                pull(&mut |b| v.extend(b.chunks_exact(2).map(|c| i16::from_le_bytes(c.try_into().expect("2 個")))))?;
                Data::I16(v.into())
            }
        };
        let pad = padding(f.at);
        f.read_exact(&mut [0; ALIGN as usize][..pad])?;
        out.push(Tensor { name: t.name.clone(), dims: t.dims.clone(), data });
    }
    if head.get(check).and_then(Value::whole) != Some(f.sum) {
        return Err(bad("檢查碼不對，檔案可能壞了或沒有傳完"));
    }
    if f.read(&mut [0; 1])? != 0 {
        return Err(bad("最後面多了東西"));
    }
    Ok((head, out))
}

#[cfg(test)]
mod tests {
    use super::*;

    const CHECK: &str = "toy.check";

    fn toy() -> (Vec<(String, Value)>, Vec<Tensor<'static>>) {
        let meta = vec![
            ("general.architecture".to_string(), Value::Text("toy".into())),
            ("toy.numbers".to_string(), Value::List(vec![Value::F64(0.5), Value::F64(-1.0)])),
            ("toy.words".to_string(), Value::List(vec![Value::Text("漲".into()), Value::Text("跌".into())])),
            ("toy.on".to_string(), Value::Bool(true)),
            ("toy.empty".to_string(), Value::List(vec![])),
        ];
        let tensors = vec![
            Tensor { name: "a".into(), dims: vec![3, 2], data: Data::F32(vec![1.0, 2.5, -3.0, f32::MIN_POSITIVE, 0.0, 6.0].into()) },
            Tensor { name: "b".into(), dims: vec![5], data: Data::I16(vec![1, -2, 3, i16::MAX, i16::MIN].into()) },
            Tensor { name: "c".into(), dims: vec![1], data: Data::F64(vec![0.1].into()) },
        ];
        (meta, tensors)
    }

    fn written() -> Vec<u8> {
        let (meta, tensors) = toy();
        let mut out = Vec::new();
        write(&mut out, &meta, &tensors, CHECK).unwrap();
        out
    }

    #[test]
    fn what_is_written_reads_back_the_same() {
        let (meta, tensors) = toy();
        let file = written();
        assert_eq!(&file[..8], b"GGUF\x03\x00\x00\x00");
        assert_eq!(file.len() % 32, 0);
        let (head, back) = read(&mut file.as_slice(), CHECK).unwrap();
        assert_eq!(head.meta[..meta.len()], meta);
        assert_eq!(back, tensors);
        assert_eq!(Head::read(&mut file.as_slice()).unwrap(), head);
        // 每張表從 32 的倍數開始
        assert_eq!(head.tensors.iter().map(|t| t.offset).collect::<Vec<_>>(), [0, 32, 64]);
    }

    #[test]
    fn a_broken_file_is_noticed_and_never_panics() {
        let file = written();
        for cut in 0..file.len() {
            assert!(read(&mut &file[..cut], CHECK).is_err(), "少了後面 {} 個位元組", file.len() - cut);
        }
        let start = file.len() - 96;
        for i in 0..file.len() {
            let mut f = file.clone();
            f[i] ^= 0x55;
            let r = read(&mut f.as_slice(), CHECK);
            assert!(i < start || r.is_err(), "第 {i} 個位元組壞了");
        }
        let mut longer = file.clone();
        longer.push(0);
        assert!(read(&mut longer.as_slice(), CHECK).is_err());
    }

    #[test]
    fn a_wrong_shape_or_mixed_list_is_not_written() {
        let t = |dims: Vec<u64>| Tensor { name: "a".into(), dims, data: Data::I16(vec![1, 2].into()) };
        let mut out = Vec::new();
        assert!(write(&mut out, &[], &[t(vec![3])], CHECK).is_err());
        assert!(write(&mut out, &[], &[t(vec![])], CHECK).is_err());
        let mixed = Value::List(vec![Value::U32(1), Value::Bool(true)]);
        assert!(write(&mut out, &[("a".into(), mixed)], &[t(vec![2])], CHECK).is_err());
        assert!(write(&mut out, &[("名稱".into(), Value::U32(1))], &[t(vec![2])], CHECK).is_err());
    }
}

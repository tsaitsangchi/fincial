//! 書庫建好以後就不會再改的大塊資料，放到檔案裡、用到才讀（2026-12-17 省記憶體）。
//!
//! 段落文字（壓縮後約 466 MB）和索引的段落表（約 357 MB）是網頁版記憶體裡最大的兩塊。載入書庫時寫進檔案、
//! 用 mmap 對應進來：讀過的部分放在系統的檔案快取裡，記憶體不夠時系統可以直接收回（再用到時從檔案重讀），
//! 不算程式自己佔著的記憶體。讀到的位元組和放在記憶體裡時一模一樣，所以找到的段落、分數完全一樣。
//!
//! 檔案一對應好就把檔名刪掉：unix 系統上程式照樣讀得到，放掉或程式結束時才真的釋放磁碟空間，不會留下舊檔。
//! 不是 unix（Windows）、寫不了檔案、或環境變數 `FINCIAL_LIBRARY_SPILL=0` 時，照舊放在記憶體裡。

use std::fs::{self, File, OpenOptions};
use std::io::{self, BufWriter, Write};
use std::ops::Deref;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime};

/// 放大塊資料的資料夾（在放書庫的資料夾 data/ 底下）
pub const DIR: &str = "library_spill";

/// 一塊唯讀、對應進記憶體的檔案內容
pub struct Mapped {
    ptr: NonNull<u8>,
    len: usize,
}

// SAFETY: 對應的內容寫完才對應、檔名馬上刪掉，之後沒有人再寫；多個執行緒同時讀是安全的
unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Deref for Mapped {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        // SAFETY: ptr 指向 len 個位元組的唯讀對應，在 Mapped 放掉以前都有效（len 是 0 時是對齊的懸空指標）
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        #[cfg(unix)]
        if self.len > 0 {
            // SAFETY: 這一塊是 map_file 對應的，只在這裡放掉一次
            unsafe { libc::munmap(self.ptr.as_ptr().cast(), self.len) };
        }
    }
}

impl std::fmt::Debug for Mapped {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Mapped({} 位元組)", self.len)
    }
}

#[cfg(unix)]
fn map_file(file: &File, len: usize) -> io::Result<Mapped> {
    use std::os::fd::AsRawFd;
    if len == 0 {
        return Ok(Mapped { ptr: NonNull::dangling(), len: 0 });
    }
    // SAFETY: 唯讀、私有地對應整個檔案；檔案寫完才對應，之後沒有人再寫
    let p = unsafe { libc::mmap(std::ptr::null_mut(), len, libc::PROT_READ, libc::MAP_PRIVATE, file.as_raw_fd(), 0) };
    if p == libc::MAP_FAILED {
        return Err(io::Error::last_os_error());
    }
    let ptr = NonNull::new(p.cast::<u8>()).ok_or_else(|| io::Error::other("mmap 回傳空指標"))?;
    Ok(Mapped { ptr, len })
}

#[cfg(not(unix))]
fn map_file(_: &File, _: usize) -> io::Result<Mapped> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "只有 unix 系統把書庫放到檔案"))
}

/// 載入書庫時要不要放到檔案：unix，而且沒有設 `FINCIAL_LIBRARY_SPILL=0`
pub fn enabled() -> bool {
    cfg!(unix) && std::env::var("FINCIAL_LIBRARY_SPILL").map_or(true, |v| v.trim() != "0")
}

static SEQ: AtomicU64 = AtomicU64::new(0);

/// 對應一個已經寫好、之後不會再改的檔案（存好的索引用，見 [`super::saved`]）。檔名不刪。
/// 對應著的時候檔案不能被改寫（換掉、刪掉沒關係：還在用的對應照樣讀得到）
pub fn map_path(path: &Path) -> io::Result<Mapped> {
    if !cfg!(unix) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "只有 unix 系統把書庫放到檔案"));
    }
    let file = File::open(path)?;
    let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
    map_file(&file, len)
}

/// `write` 寫出的內容放進 `dir` 裡的一個新檔案、對應進記憶體，再刪掉檔名。
/// 不行時（不是 unix、寫不了、對應不了）回傳錯誤，檔案也刪掉
pub fn spill_with(dir: &Path, write: impl FnOnce(&mut dyn Write) -> io::Result<()>) -> io::Result<Mapped> {
    if !cfg!(unix) {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "只有 unix 系統把書庫放到檔案"));
    }
    fs::create_dir_all(dir)?;
    remove_stale(dir);
    let path = dir.join(format!("spill-{}-{}.tmp", std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let file = OpenOptions::new().read(true).write(true).create_new(true).open(&path)?;
    let mapped = (|| {
        let mut w = BufWriter::with_capacity(1 << 20, &file);
        write(&mut w)?;
        w.flush()?;
        drop(w);
        let len = usize::try_from(file.metadata()?.len()).map_err(io::Error::other)?;
        map_file(&file, len)
    })();
    // 對應好了就不需要檔名（unix：還在用的對應照樣讀得到）；失敗時也刪掉
    let _ = fs::remove_file(&path);
    mapped
}

/// 寫到一半程式就結束而留下的檔案（正常時對應好就刪掉了）：超過一小時的刪掉。別的程式正在寫的檔案是新的，不會刪到
fn remove_stale(dir: &Path) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let now = SystemTime::now();
    for e in rd.flatten() {
        let name = e.file_name();
        let Some(n) = name.to_str() else { continue };
        if !(n.starts_with("spill-") && n.ends_with(".tmp")) {
            continue;
        }
        let age = e.metadata().and_then(|m| m.modified()).ok().and_then(|t| now.duration_since(t).ok());
        if age.is_some_and(|a| a > Duration::from_secs(3600)) {
            let _ = fs::remove_file(e.path());
        }
    }
}

/// 一大塊位元組：放在記憶體裡，或放到檔案（[`spill_with`]）。讀的時候都是 `&[u8]`
pub enum Blob {
    Mem(Vec<u8>),
    Map(Mapped),
}

impl Default for Blob {
    fn default() -> Self {
        Blob::Mem(Vec::new())
    }
}

impl Deref for Blob {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Blob::Mem(v) => v,
            Blob::Map(m) => m,
        }
    }
}

impl std::fmt::Debug for Blob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Blob::Mem(v) => write!(f, "Mem({} 位元組)", v.len()),
            Blob::Map(m) => write!(f, "{m:?}"),
        }
    }
}

impl Blob {
    /// 放在記憶體裡佔幾個位元組（放到檔案的算 0）
    pub fn heap_bytes(&self) -> usize {
        match self {
            Blob::Mem(v) => v.capacity(),
            Blob::Map(_) => 0,
        }
    }

    pub fn is_spilled(&self) -> bool {
        matches!(self, Blob::Map(_))
    }

    /// 放到 `dir` 的檔案：放了回傳幾個位元組；空的、已經放了、或放不了時不改，回傳 0
    pub fn spill(&mut self, dir: &Path) -> u64 {
        let Blob::Mem(v) = self else { return 0 };
        if v.is_empty() {
            return 0;
        }
        match spill_with(dir, |w| w.write_all(v)) {
            Ok(m) => {
                let n = m.len() as u64;
                *self = Blob::Map(m);
                n
            }
            Err(_) => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fincial-spill-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        d
    }

    #[test]
    fn same_bytes_back_and_no_file_left() {
        let dir = tmp("bytes");
        let data: Vec<u8> = (0..300_000u32).flat_map(|x| x.to_le_bytes()).collect();
        let mut b = Blob::Mem(data.clone());
        if cfg!(unix) {
            assert_eq!(b.spill(&dir), data.len() as u64);
            assert!(b.is_spilled());
            assert_eq!(&*b, data.as_slice());
            assert_eq!(b.heap_bytes(), 0);
            // 檔名已經刪掉，對應照樣讀得到
            assert_eq!(fs::read_dir(&dir).unwrap().count(), 0);
            // 已經放到檔案的不再放一次
            assert_eq!(b.spill(&dir), 0);
            // 多個執行緒同時讀
            let b = std::sync::Arc::new(b);
            let hs: Vec<_> = (0..4)
                .map(|k| {
                    let b = b.clone();
                    std::thread::spawn(move || b.chunks(4).skip(k).step_by(4).map(|c| u64::from(c[0])).sum::<u64>())
                })
                .collect();
            let total: u64 = hs.into_iter().map(|h| h.join().unwrap()).sum();
            assert_eq!(total, data.chunks(4).map(|c| u64::from(c[0])).sum::<u64>());
        } else {
            assert_eq!(b.spill(&dir), 0);
            assert!(!b.is_spilled());
            assert_eq!(&*b, data.as_slice());
        }
        // 空的不放
        let mut e = Blob::default();
        assert_eq!(e.spill(&dir), 0);
        assert!(e.is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn empty_and_failed_writes_leave_nothing() {
        let dir = tmp("fail");
        if cfg!(unix) {
            let m = spill_with(&dir, |_| Ok(())).unwrap();
            assert!(m.is_empty());
        }
        let r = spill_with(&dir, |w| {
            w.write_all(b"half")?;
            Err(io::Error::other("寫到一半"))
        });
        assert!(r.is_err());
        assert_eq!(fs::read_dir(&dir).map(|d| d.count()).unwrap_or(0), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn old_leftovers_are_removed_new_ones_kept() {
        if !cfg!(unix) {
            return;
        }
        let dir = tmp("stale");
        fs::create_dir_all(&dir).unwrap();
        let old = dir.join("spill-1-0.tmp");
        let new = dir.join("spill-2-0.tmp");
        let other = dir.join("keep.txt");
        for p in [&old, &new, &other] {
            fs::write(p, b"x").unwrap();
        }
        let f = File::options().write(true).open(&old).unwrap();
        f.set_modified(SystemTime::now() - Duration::from_secs(7200)).unwrap();
        drop(f);
        let _m = spill_with(&dir, |w| w.write_all(b"abc")).unwrap();
        assert!(!old.exists(), "超過一小時的剩檔要刪");
        assert!(new.exists(), "新的（可能別的程式正在寫）不刪");
        assert!(other.exists(), "不是剩檔的不動");
        let _ = fs::remove_dir_all(&dir);
    }
}

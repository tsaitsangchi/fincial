//! 讀出文字（任何語言）：純文字（UTF-8、UTF-16、Big5、GB18030、Shift_JIS、EUC-KR…）、PDF（有文字層直接讀，
//! 掃描檔用 OCR）、EPUB、Word（docx）、PowerPoint（pptx）、OpenDocument（odt）、網頁、圖片；
//! 其他 LibreOffice 開得了的格式（doc、rtf、ppt、xls…）先轉成 PDF 再讀。
//!
//! 只用這台電腦已經裝好的程式（pdftotext、pdfinfo、pdftoppm、tesseract、iconv、soffice），不另外下載；
//! 沒有這些程式的電腦（例如手機）會說「這台電腦還不能讀這種檔」。外部程式都不經過 shell，而且有時間上限。

use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::LazyLock;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};

use super::text::{Kind, fold, kind, language};

/// 讀出來的文字：每頁（PDF、投影片）或每個檔案（EPUB 的每一章）一段
#[derive(Debug, Clone, Default)]
pub struct Extracted {
    pub pages: Vec<String>,
    /// 有沒有真正的頁碼（PDF、投影片有；純文字、EPUB 沒有）
    pub paged: bool,
    /// 怎麼讀的（人話）
    pub method: String,
    pub title: Option<String>,
    pub notes: Vec<String>,
}

pub const TEXT_EXT: &[&str] = &["txt", "text", "md", "markdown", "csv", "tsv", "log", "json", "srt", "vtt", "tex"];
pub const HTML_EXT: &[&str] = &["html", "htm", "xhtml", "xht"];
pub const IMAGE_EXT: &[&str] = &["png", "jpg", "jpeg", "tif", "tiff", "bmp", "gif", "webp", "pnm", "pbm", "pgm", "ppm"];
/// 交給 LibreOffice 先轉成 PDF 的格式
pub const OFFICE_EXT: &[&str] = &["doc", "rtf", "wps", "wpd", "ott", "fodt", "sxw", "ppt", "pps", "odp", "xls", "xlsx", "ods", "hwp"];
/// 已知、但這台電腦沒有工具能讀的格式（說清楚原因）
const NOT_YET: &[(&str, &str)] = &[
    ("mobi", "Kindle 的 MOBI 格式"),
    ("azw", "Kindle 的 AZW 格式"),
    ("azw3", "Kindle 的 AZW3 格式"),
    ("djvu", "DjVu 掃描檔"),
    ("cbz", "漫畫壓縮檔"),
    ("chm", "CHM 說明檔"),
];

pub fn supported(ext: &str) -> bool {
    let e = ext.to_ascii_lowercase();
    ["pdf", "epub", "docx", "pptx", "odt"].contains(&e.as_str())
        || TEXT_EXT.contains(&e.as_str())
        || HTML_EXT.contains(&e.as_str())
        || IMAGE_EXT.contains(&e.as_str())
        || OFFICE_EXT.contains(&e.as_str())
}

/// 不能讀的格式的說明；可以讀回傳 None
/// 可以讀的副檔名（頁面先過濾，不是文件的檔不用上傳）
pub fn supported_exts() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = vec!["pdf", "epub", "docx", "pptx", "odt"];
    v.extend(TEXT_EXT.iter().chain(HTML_EXT).chain(IMAGE_EXT).chain(OFFICE_EXT).copied());
    v
}

pub fn unsupported_reason(ext: &str) -> Option<String> {
    let e = ext.to_ascii_lowercase();
    if supported(&e) {
        return None;
    }
    if let Some((_, name)) = NOT_YET.iter().find(|(x, _)| *x == e) {
        return Some(format!("{name}這台電腦還沒有工具能讀（請先轉成 EPUB、PDF 或純文字再上傳）"));
    }
    Some(format!("「.{e}」這種檔還不能讀；可以讀的有 PDF、EPUB、Word、PowerPoint、Excel、OpenDocument、RTF、網頁、純文字和圖片"))
}

// ---------------------------------------------------------------- 外部程式

/// 在 PATH 裡找程式（不執行它）
pub fn find_tool(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

/// 這台電腦有哪些讀檔工具（給頁面顯示）
pub fn tools() -> Vec<(&'static str, bool)> {
    ["pdftotext", "pdftoppm", "tesseract", "iconv", "soffice"].iter().map(|t| (*t, find_tool(t).is_some())).collect()
}

/// 執行外部程式：不經過 shell、可以給輸入、超過時間就停掉。回傳（成功與否, 輸出, 錯誤訊息）。
fn run(cmd: &mut Command, input: Option<Vec<u8>>, timeout: Duration) -> Result<(bool, Vec<u8>, String)> {
    cmd.stdin(if input.is_some() { Stdio::piped() } else { Stdio::null() }).stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd.spawn().map_err(|e| anyhow!("執行 {:?} 失敗：{e}", cmd.get_program()))?;
    let writer = input.map(|data| {
        let mut sin = child.stdin.take().expect("stdin 有接");
        std::thread::spawn(move || {
            let _ = sin.write_all(&data);
        })
    });
    let mut sout = child.stdout.take().expect("stdout 有接");
    let mut serr = child.stderr.take().expect("stderr 有接");
    let out_t = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = sout.read_to_end(&mut v);
        v
    });
    let err_t = std::thread::spawn(move || {
        let mut v = Vec::new();
        let _ = serr.read_to_end(&mut v);
        v
    });
    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait()? {
            break Some(st);
        }
        if start.elapsed() > timeout {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(20));
    };
    if let Some(w) = writer {
        let _ = w.join();
    }
    let out = out_t.join().unwrap_or_default();
    let err = String::from_utf8_lossy(&err_t.join().unwrap_or_default()).chars().take(400).collect::<String>();
    match status {
        Some(st) => Ok((st.success(), out, err)),
        None => bail!("{:?} 超過 {} 秒沒有做完，停掉了", cmd.get_program(), timeout.as_secs()),
    }
}

fn need(tool: &str, what: &str) -> Result<()> {
    if find_tool(tool).is_none() {
        bail!("這台電腦沒有 {tool}，{what}還不能讀");
    }
    Ok(())
}

// ---------------------------------------------------------------- 主程式

/// 讀出一個檔的文字。`work`：可以放暫存檔的資料夾；`progress`：目前在做什麼（人話）。
/// PDF 是掃描檔，這次先不 OCR（`extract` 的 `ocr_now` 是 false）：讀書排隊時先讀可以直接讀的書，掃描檔排到最後一起 OCR
#[derive(Debug)]
pub struct NeedsOcr {
    pub pages: usize,
}

impl std::fmt::Display for NeedsOcr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "掃描檔（{} 頁）要 OCR", self.pages)
    }
}

impl std::error::Error for NeedsOcr {}

/// 讀出文字。`ocr_now` 是 false 時，掃描的 PDF 不 OCR，回傳 [`NeedsOcr`] 錯誤（圖片檔照樣 OCR：只有一頁）
pub fn extract(path: &Path, ext: &str, work: &Path, progress: &(dyn Fn(String, Option<f64>) + Sync), ocr_now: bool) -> Result<Extracted> {
    let e = ext.to_ascii_lowercase();
    if let Some(why) = unsupported_reason(&e) {
        bail!(why);
    }
    std::fs::create_dir_all(work)?;
    match e.as_str() {
        "pdf" => pdf(path, work, progress, ocr_now),
        "epub" => epub(&std::fs::read(path)?),
        "docx" => docx(&std::fs::read(path)?),
        "pptx" => pptx(&std::fs::read(path)?),
        "odt" => odt(&std::fs::read(path)?),
        x if TEXT_EXT.contains(&x) => {
            let (text, enc) = decode_text(&std::fs::read(path)?, None);
            Ok(Extracted { pages: vec![text], paged: false, method: format!("純文字（{enc}）"), ..Default::default() })
        }
        x if HTML_EXT.contains(&x) => {
            let bytes = std::fs::read(path)?;
            let declared = declared_charset(&bytes);
            let (html, enc) = decode_text(&bytes, declared.as_deref());
            let (text, title) = html_to_text(&html);
            Ok(Extracted { pages: vec![text], paged: false, method: format!("網頁（{enc}）"), title, ..Default::default() })
        }
        x if IMAGE_EXT.contains(&x) => {
            need("tesseract", "圖片")?;
            progress("圖片用 OCR 讀字".into(), None);
            let langs = pick_ocr_langs(path)?;
            let text = ocr_image(path, &langs)?;
            Ok(Extracted { pages: vec![text], paged: true, method: format!("圖片 OCR（{}）", ocr_names(&langs)), ..Default::default() })
        }
        _ => {
            need("soffice", "這種 Office 檔")?;
            progress("用 LibreOffice 轉成 PDF".into(), None);
            let pdf_path = office_to_pdf(path, work)?;
            let mut x = pdf(&pdf_path, work, progress, ocr_now)?;
            x.method = format!("LibreOffice 轉成 PDF 後{}", x.method);
            let _ = std::fs::remove_file(&pdf_path);
            Ok(x)
        }
    }
}

// ---------------------------------------------------------------- PDF

fn pdf_info(path: &Path) -> (usize, Option<String>) {
    let Ok((true, out, _)) = run(Command::new("pdfinfo").arg("-enc").arg("UTF-8").arg(path), None, Duration::from_secs(60)) else {
        return (0, None);
    };
    let s = String::from_utf8_lossy(&out);
    let mut pages = 0;
    let mut title = None;
    for line in s.lines() {
        if let Some(v) = line.strip_prefix("Pages:") {
            pages = v.trim().parse().unwrap_or(0);
        } else if let Some(v) = line.strip_prefix("Title:") {
            let v = v.trim();
            if !v.is_empty() && !v.to_lowercase().starts_with("microsoft word") && !v.ends_with(".doc") && !v.ends_with(".docx") {
                title = Some(v.to_string());
            }
        }
    }
    (pages, title)
}

fn pdf(path: &Path, work: &Path, progress: &(dyn Fn(String, Option<f64>) + Sync), ocr_now: bool) -> Result<Extracted> {
    need("pdftotext", "PDF")?;
    progress("讀 PDF 的文字".into(), None);
    let (n_pages, title) = pdf_info(path);
    let (ok, out, err) = run(Command::new("pdftotext").args(["-enc", "UTF-8", "-eol", "unix"]).arg(path).arg("-"), None, Duration::from_secs(1800))?;
    if !ok {
        if err.contains("password") || err.contains("Incorrect") {
            bail!("PDF 有密碼保護，不能讀");
        }
        bail!("PDF 讀不出來（{}）", err.trim());
    }
    let text = String::from_utf8_lossy(&out).into_owned();
    let mut pages: Vec<String> = text.split('\u{000C}').map(str::to_string).collect();
    if pages.last().is_some_and(|p| p.trim().is_empty()) && pages.len() > 1 {
        pages.pop();
    }
    let chars: usize = pages.iter().map(|p| p.chars().filter(|c| !c.is_whitespace()).count()).sum();
    let n = pages.len().max(n_pages).max(1);
    if chars / n >= 50 {
        return Ok(Extracted { pages, paged: true, method: "PDF 文字層".into(), title, notes: Vec::new() });
    }
    // 掃描檔：每頁轉成圖再 OCR（排隊時還有其他書可以直接讀的話，先跳過）
    if !ocr_now {
        return Err(NeedsOcr { pages: n_pages.max(pages.len()) }.into());
    }
    need("pdftoppm", "掃描的 PDF")?;
    need("tesseract", "掃描的 PDF")?;
    let (pages, langs, notes) = ocr_pdf(path, n_pages.max(pages.len()), work, progress)?;
    Ok(Extracted { pages, paged: true, method: format!("PDF 是掃描檔，用 OCR 讀（{}）", ocr_names(&langs)), title, notes })
}

/// 最多 OCR 幾頁：等於不設限，只擋明顯不是書的超大檔（2026-12-09 使用者「檔案太大也讀」，原本只讀前 800 頁）
const OCR_MAX_PAGES: usize = 20_000;

/// 掃描檔的一頁轉成灰階圖。用不壓縮的 PGM：2026-12-09 量過，200 dpi 一頁轉 PNG 要 2.2 秒（壓縮），
/// PGM 只要 0.12 秒，OCR 讀出來的字一樣（534 對 533 字）；暫存檔大一點（約 7 MB），讀完就刪
fn render_page(path: &Path, page: usize, out_prefix: &Path) -> Result<PathBuf> {
    let (ok, _, err) = run(
        background("pdftoppm").args(["-r", "200", "-gray", "-singlefile", "-f", &page.to_string(), "-l", &page.to_string()]).arg(path).arg(out_prefix),
        None,
        Duration::from_secs(120),
    )?;
    let img = out_prefix.with_extension("pgm");
    if !ok || !img.is_file() {
        bail!("第 {page} 頁轉成圖失敗（{}）", err.trim());
    }
    Ok(img)
}

/// 背景讀書用的外部程式放低優先順序（Linux 的 nice）：OCR 用滿核心時，網頁版和每晚的工作照樣順
fn background(program: &str) -> Command {
    static NICE: LazyLock<Option<PathBuf>> = LazyLock::new(|| if cfg!(unix) { find_tool("nice") } else { None });
    match NICE.as_ref() {
        Some(nice) => {
            let mut c = Command::new(nice);
            c.args(["-n", "10", program]);
            c
        }
        None => Command::new(program),
    }
}

/// 同時 OCR 幾頁：留一個核心給網頁版和其他工作，其他都用。原本最多 4 個，12 核心的電腦只用了三分之一。
/// 每個 OCR 程式大約要 300 MB 記憶體（中文模型、2026-12-09 量到約 160 MB），可用記憶體不夠就少開幾個
fn ocr_workers() -> usize {
    let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
    let by_mem = mem_available_mb().map_or(usize::MAX, |mb| usize::try_from(mb / 300).unwrap_or(usize::MAX).max(1));
    cores.saturating_sub(1).clamp(1, 16).min(by_mem)
}

/// 可用記憶體（MB）：Linux、Android 看 /proc/meminfo；其他系統看不出來
fn mem_available_mb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    let line = s.lines().find(|l| l.starts_with("MemAvailable:"))?;
    line.split_whitespace().nth(1)?.parse::<u64>().ok().map(|kb| kb / 1024)
}

fn ocr_image(img: &Path, langs: &str) -> Result<String> {
    let (ok, out, err) = run(
        background("tesseract").arg(img).arg("stdout").args(["-l", langs, "--psm", "3"]).env("OMP_THREAD_LIMIT", "1"),
        None,
        Duration::from_secs(300),
    )?;
    if !ok {
        bail!("OCR 失敗（{}）", err.trim());
    }
    Ok(String::from_utf8_lossy(&out).into_owned())
}

fn ocr_names(langs: &str) -> String {
    langs
        .split('+')
        .map(|l| match l {
            "chi_tra" => "繁體中文",
            "chi_sim" => "簡體中文",
            "eng" => "英文",
            other => other,
        })
        .collect::<Vec<_>>()
        .join("、")
}

/// 這台電腦裝了哪些 OCR 語言（不含 osd）
fn installed_langs() -> HashSet<String> {
    static LANGS: LazyLock<HashSet<String>> = LazyLock::new(|| {
        let Ok((_, out, _)) = run(Command::new("tesseract").arg("--list-langs"), None, Duration::from_secs(30)) else {
            return HashSet::new();
        };
        String::from_utf8_lossy(&out).lines().skip(1).map(|l| l.trim().to_string()).filter(|l| !l.is_empty() && l != "osd").collect()
    });
    LANGS.clone()
}

/// 用一頁試讀決定 OCR 的語言（照 docs/preregistration/reading_loop.md：繁體中文、簡體中文、英文）
fn langs_for(sample: &str) -> &'static str {
    let lang = language(sample);
    if lang.contains("簡體") {
        "chi_sim+eng"
    } else if lang.contains("中文") {
        "chi_tra+eng"
    } else if lang == "英文" || lang.contains("拼音") {
        "eng"
    } else {
        "chi_tra+chi_sim+eng"
    }
}

fn all_langs() -> Result<String> {
    let have = installed_langs();
    let want: Vec<&str> = ["chi_tra", "chi_sim", "eng"].into_iter().filter(|l| have.contains(*l)).collect();
    if want.is_empty() {
        bail!("這台電腦的 OCR 沒有中文或英文的語言檔");
    }
    Ok(want.join("+"))
}

fn usable(langs: &str) -> Result<String> {
    let have = installed_langs();
    let keep: Vec<&str> = langs.split('+').filter(|l| have.contains(*l)).collect();
    if keep.is_empty() { all_langs() } else { Ok(keep.join("+")) }
}

fn pick_ocr_langs(img: &Path) -> Result<String> {
    let all = all_langs()?;
    let sample = ocr_image(img, &all)?;
    usable(langs_for(&sample))
}

fn ocr_pdf(path: &Path, n_pages: usize, work: &Path, progress: &(dyn Fn(String, Option<f64>) + Sync)) -> Result<(Vec<String>, String, Vec<String>)> {
    let n = n_pages.max(1);
    let mut notes = Vec::new();
    let todo = n.min(OCR_MAX_PAGES);
    if n > OCR_MAX_PAGES {
        notes.push(format!("掃描檔有 {n} 頁，先讀前 {OCR_MAX_PAGES} 頁"));
    }
    // 試讀幾頁決定語言：中間、三分之一、三分之二、第一頁，照這個順序挑第一個字夠多的頁。
    // 用全部語言辨識比較慢，幾頁同時讀；重複的頁只讀一次（2026-12-09：原本一頁一頁輪流讀，
    // 頁數少的檔會把同一頁讀好幾次，前面幾頁是空白或圖的書要等好幾倍時間）
    let all = all_langs()?;
    let mut samples: Vec<usize> = Vec::new();
    for p in [n / 2, n / 3, (2 * n) / 3, 1] {
        let p = p.clamp(1, n);
        if !samples.contains(&p) {
            samples.push(p);
        }
    }
    progress(format!("掃描檔：試讀 {} 頁判斷是哪種語言（之後要 OCR {todo} 頁）", samples.len()), Some(0.0));
    let texts: Vec<Result<String>> = std::thread::scope(|s| {
        let handles: Vec<_> = samples
            .iter()
            .map(|&p| {
                let all = all.as_str();
                s.spawn(move || {
                    let img = render_page(path, p, &work.join(format!("sample{p}")))?;
                    let text = ocr_image(&img, all);
                    let _ = std::fs::remove_file(&img);
                    text
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(anyhow!("試讀的頁辨識到一半停了")))).collect()
    });
    let mut langs = None;
    for text in texts {
        let text = text?;
        if text.chars().filter(|c| !c.is_whitespace()).count() >= 80 {
            langs = Some(usable(langs_for(&text))?);
            break;
        }
    }
    // 只用一種中文比較快也比較準；其他語言（日、韓…）的掃描檔要另外裝語言檔，先不下載
    let langs = langs.unwrap_or(all);
    progress(format!("開始 OCR（{}），共 {todo} 頁", ocr_names(&langs)), Some(0.0));
    let workers = ocr_workers();
    let done = AtomicUsize::new(0);
    let next = AtomicUsize::new(1);
    let started = Instant::now();
    let mut pages = vec![String::new(); todo];
    let results: Vec<Vec<(usize, Result<String>)>> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                let (done, next, langs) = (&done, &next, &langs);
                s.spawn(move || {
                    let mut got = Vec::new();
                    loop {
                        let p = next.fetch_add(1, Ordering::SeqCst);
                        if p > todo {
                            break;
                        }
                        let r = render_page(path, p, &work.join(format!("w{w}"))).and_then(|png| {
                            let t = ocr_image(&png, langs);
                            let _ = std::fs::remove_file(&png);
                            t
                        });
                        got.push((p, r));
                        let d = done.fetch_add(1, Ordering::SeqCst) + 1;
                        if d % 4 == 0 || d == todo {
                            let per = started.elapsed().as_secs_f64() / d as f64;
                            let left = ((todo - d) as f64 * per / 60.0).ceil();
                            progress(format!("OCR 第 {d}/{todo} 頁（大約還要 {left} 分鐘）"), Some(d as f64 / todo as f64));
                        }
                    }
                    got
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
    });
    let mut failed = 0;
    for (p, r) in results.into_iter().flatten() {
        match r {
            Ok(t) => pages[p - 1] = t,
            Err(_) => failed += 1,
        }
    }
    if failed > 0 {
        notes.push(format!("{failed} 頁 OCR 失敗，跳過"));
    }
    Ok((pages, langs, notes))
}

fn office_to_pdf(path: &Path, work: &Path) -> Result<PathBuf> {
    let work = std::fs::canonicalize(work)?;
    let profile = work.join("lo-profile");
    let (ok, _, err) = run(
        Command::new("soffice")
            .arg("--headless")
            .arg("--norestore")
            .arg("--nolockcheck")
            .arg(format!("-env:UserInstallation=file://{}", profile.display()))
            .args(["--convert-to", "pdf", "--outdir"])
            .arg(&work)
            .arg(path),
        None,
        // 大的 Office 檔轉 PDF 可能要好幾分鐘（2026-12-09「檔案太大也讀」：5 分鐘改成 30 分鐘）
        Duration::from_secs(1800),
    )?;
    let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("original");
    let out = work.join(format!("{stem}.pdf"));
    if !ok || !out.is_file() {
        bail!("LibreOffice 轉檔失敗（{}）", err.trim());
    }
    let _ = std::fs::remove_dir_all(&profile);
    Ok(out)
}

// ---------------------------------------------------------------- 純文字的編碼

/// 常用的 700 多個漢字（繁體；簡體和日文新字體比對前先換成繁體），用來判斷編碼猜得對不對
const COMMON_HAN: &str = "的一是不了人我在有他這中大來上國個到說們為子和你地出道也時年得就那要下以生會自著去之過家學對可她裡後小麼心多天而能好都然沒日於起還發成事只作當想看文無開手十用主行方又如前所本見經頭面公同三已老從動兩長知民樣現分將外但身些與高意進把法此實回二理美點月明其種聲全工己話兒者向情部正名定女問力機給等幾很業最間新什打便位因重被走電四第門相次東政海口使教西再平真聽世氣信北少關並內加化由卻代軍產入先山五太水萬市眼體別處總才場師書比住員九笑性通目華報立馬命張活難神數件安表原車白應路期叫死常提感金何更反合放做系計或司利受光王果親界及今京務制解各任至清物台象記邊共風戰干接它許八特覺望直服毛林題建南度統色字請交愛讓認算論百吃義科怎元社術結六功指思非流每青管夫連遠資隊跟帶花快條院變聯言權往展該領傳近留紅治決周保達辦運武半候七必城父強步完革深區即求品士轉量空甚眾技輕程告江語英基派滿式李息寫呢識極令黃德收臉錢黨倒未持取設始版雙歷越史商千片容研像找友孩站廣改議形委早房音火際則首單據導影失拿網香似斯專石若兵弟誰校讀志飛觀爭究包組造落視濟喜離雖壞興證價格股票投資企業營收潤率增減漲跌買賣值險酬益析財標淨殖息配債券基貨易銀膨脹景循環趨勢均線略操損獲虧負流損盈餘每股季估測模型統平差檢驗樣假設顯著因素政策央升降匯率外法散籌融借選擇證槓桿保停";

static COMMON: LazyLock<HashSet<char>> = LazyLock::new(|| COMMON_HAN.chars().map(fold).collect());

/// 文字看起來像不像真的文字（0–1）：常用漢字、假名、韓文、英文字母、數字、常見標點算「像」；亂碼、私用區、控制字元扣分。
fn plausibility(s: &str) -> f64 {
    let (mut good, mut total, mut bad) = (0.0, 0usize, 0usize);
    for c in s.chars().take(100_000) {
        if c.is_whitespace() {
            continue;
        }
        total += 1;
        if c == '\u{FFFD}' || (0xE000..=0xF8FF).contains(&(c as u32)) || (c.is_control() && c != '\t') {
            bad += 1;
            continue;
        }
        // 半形片假名（ｱｲｳ）現在幾乎沒有人用：多半是用錯編碼解出來的亂碼（例如把 GB18030 當成 Shift_JIS）
        if (0xFF61..=0xFF9F).contains(&(c as u32)) {
            good += 0.05;
            continue;
        }
        good += match kind(c) {
            Kind::Han => {
                if COMMON.contains(&fold(c)) {
                    1.0
                } else {
                    0.15
                }
            }
            Kind::Kana | Kind::Hangul | Kind::Thai | Kind::Digit => 1.0,
            Kind::Letter if c.is_ascii() => 1.0,
            Kind::Letter => 0.6,
            Kind::Other if c.is_ascii_punctuation() || "，。、！？；：「」『』（）《》〈〉…—·．％".contains(c) => 1.0,
            Kind::Other => 0.2,
        };
    }
    if total == 0 { 0.0 } else { (good - 3.0 * bad as f64) / total as f64 }
}

/// 網頁 `<meta charset=…>` 宣告的編碼
fn declared_charset(bytes: &[u8]) -> Option<String> {
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]).to_lowercase();
    let i = head.find("charset=")?;
    let rest = head[i + 8..].trim_start_matches(['"', '\'']);
    let cs: String = rest.chars().take_while(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_').collect();
    (!cs.is_empty()).then_some(cs)
}

fn utf16(bytes: &[u8], le: bool) -> String {
    let units: Vec<u16> = bytes.chunks_exact(2).map(|c| if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) }).collect();
    String::from_utf16_lossy(&units)
}

fn iconv(bytes: &[u8], from: &str, skip_bad: bool) -> Option<String> {
    let mut cmd = Command::new("iconv");
    cmd.arg("-f").arg(from).arg("-t").arg("UTF-8");
    if skip_bad {
        cmd.arg("-c");
    }
    let (_, out, _) = run(&mut cmd, Some(bytes.to_vec()), Duration::from_secs(120)).ok()?;
    (!out.is_empty()).then(|| String::from_utf8_lossy(&out).into_owned())
}

/// 把位元組轉成文字：先看 BOM、UTF-8、UTF-16，不是的話用 iconv 試常見的編碼，留「最像文字」的那一個。回傳（文字, 編碼名稱）。
pub fn decode_text(bytes: &[u8], declared: Option<&str>) -> (String, String) {
    if let Some(rest) = bytes.strip_prefix(&[0xEF, 0xBB, 0xBF]) {
        return (String::from_utf8_lossy(rest).into_owned(), "UTF-8".into());
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFF, 0xFE]) {
        return (utf16(rest, true), "UTF-16".into());
    }
    if let Some(rest) = bytes.strip_prefix(&[0xFE, 0xFF]) {
        return (utf16(rest, false), "UTF-16".into());
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        return (s.to_string(), "UTF-8".into());
    }
    // 沒有 BOM 的 UTF-16：一半的位元組是 0
    let head = &bytes[..bytes.len().min(8192)];
    let zeros = |parity: usize| head.iter().enumerate().filter(|(i, b)| i % 2 == parity && **b == 0).count();
    if head.len() >= 64 {
        let half = head.len() / 2;
        if zeros(1) * 10 >= half * 3 {
            return (utf16(bytes, true), "UTF-16".into());
        }
        if zeros(0) * 10 >= half * 3 {
            return (utf16(bytes, false), "UTF-16".into());
        }
    }
    if find_tool("iconv").is_none() {
        return (String::from_utf8_lossy(bytes).into_owned(), "不明（這台電腦沒有 iconv，看不懂的字會變成 �）".into());
    }
    let sample = &bytes[..bytes.len().min(256 * 1024)];
    let mut names: Vec<String> = Vec::new();
    if let Some(d) = declared {
        names.push(d.to_uppercase());
    }
    for n in ["BIG5-HKSCS", "GB18030", "SHIFT_JIS", "EUC-JP", "EUC-KR", "WINDOWS-1252"] {
        if !names.iter().any(|x| x == n) {
            names.push(n.into());
        }
    }
    let mut best: Option<(f64, String)> = None;
    for n in &names {
        if let Some(s) = iconv(sample, n, true) {
            let score = plausibility(&s) + if Some(n.as_str()) == declared.map(str::to_uppercase).as_deref() { 0.05 } else { 0.0 };
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((score, n.clone()));
            }
        }
    }
    match best {
        Some((_, enc)) => {
            let text = iconv(bytes, &enc, true).unwrap_or_else(|| String::from_utf8_lossy(bytes).into_owned());
            let name = match enc.as_str() {
                "BIG5-HKSCS" => "Big5".to_string(),
                "WINDOWS-1252" => "西歐 Windows-1252".to_string(),
                other => other.to_string(),
            };
            (text, format!("{name}，已轉成 UTF-8"))
        }
        None => (String::from_utf8_lossy(bytes).into_owned(), "不明".into()),
    }
}

// ---------------------------------------------------------------- XML、網頁

/// 解 XML／HTML 的字元參照（&amp; &#20013; &nbsp;…）
pub fn decode_entities(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    static NAMED: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
        [
            ("amp", "&"), ("lt", "<"), ("gt", ">"), ("quot", "\""), ("apos", "'"), ("nbsp", " "), ("ensp", " "), ("emsp", " "), ("thinsp", " "),
            ("mdash", "—"), ("ndash", "–"), ("hellip", "…"), ("ldquo", "“"), ("rdquo", "”"), ("lsquo", "‘"), ("rsquo", "’"), ("laquo", "«"),
            ("raquo", "»"), ("middot", "·"), ("bull", "•"), ("copy", "©"), ("reg", "®"), ("trade", "™"), ("times", "×"), ("divide", "÷"),
            ("deg", "°"), ("plusmn", "±"), ("yen", "¥"), ("euro", "€"), ("pound", "£"), ("cent", "¢"), ("sect", "§"), ("para", "¶"),
            ("shy", ""), ("zwj", ""), ("zwnj", ""), ("minus", "−"), ("le", "≤"), ("ge", "≥"), ("ne", "≠"), ("asymp", "≈"), ("percnt", "%"),
        ]
        .into_iter()
        .collect()
    });
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let after = &rest[i + 1..];
        let end = after.find(';').filter(|e| *e <= 12);
        let decoded = end.and_then(|e| {
            let name = &after[..e];
            if let Some(num) = name.strip_prefix('#') {
                let v = if let Some(h) = num.strip_prefix(['x', 'X']) { u32::from_str_radix(h, 16).ok() } else { num.parse().ok() };
                v.and_then(char::from_u32).map(|c| (c.to_string(), e))
            } else {
                NAMED.get(name).map(|v| (v.to_string(), e))
            }
        });
        match decoded {
            Some((v, e)) => {
                out.push_str(&v);
                rest = &after[e + 1..];
            }
            None => {
                out.push('&');
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out
}

/// 讀 XML／HTML 時的一個事件
#[derive(Debug, PartialEq)]
enum Ev<'a> {
    /// 開始的標籤：名稱（小寫）、整個標籤的內容、是不是自己就結束（`<br/>`）
    Open(String, &'a str, bool),
    Close(String),
    Text(&'a str),
}

/// 很簡單的標籤走訪（不驗證格式；`<script>`、`<style>` 裡的字跳過）
fn walk<'a>(src: &'a str, mut f: impl FnMut(Ev<'a>)) {
    let mut rest = src;
    while !rest.is_empty() {
        let Some(lt) = rest.find('<') else {
            f(Ev::Text(rest));
            break;
        };
        if lt > 0 {
            f(Ev::Text(&rest[..lt]));
        }
        let tail = &rest[lt..];
        if let Some(c) = tail.strip_prefix("<!--") {
            rest = c.find("-->").map_or("", |e| &c[e + 3..]);
            continue;
        }
        if let Some(c) = tail.strip_prefix("<![CDATA[") {
            let e = c.find("]]>").unwrap_or(c.len());
            f(Ev::Text(&c[..e]));
            rest = c.get(e + 3..).unwrap_or("");
            continue;
        }
        let Some(gt) = tail.find('>') else {
            break;
        };
        let tag = &tail[1..gt];
        rest = &tail[gt + 1..];
        if tag.starts_with(['!', '?']) {
            continue;
        }
        if let Some(name) = tag.strip_prefix('/') {
            f(Ev::Close(name.trim().to_ascii_lowercase()));
            continue;
        }
        let name: String = tag.chars().take_while(|c| !c.is_whitespace() && *c != '/').collect::<String>().to_ascii_lowercase();
        let empty = tag.ends_with('/');
        if name == "script" || name == "style" {
            let close = format!("</{name}");
            let lower = rest.to_ascii_lowercase();
            rest = lower.find(&close).map_or("", |e| {
                let after = &rest[e..];
                after.find('>').map_or("", |g| &after[g + 1..])
            });
            continue;
        }
        f(Ev::Open(name, tag, empty));
    }
}

/// 標籤裡的屬性值（`id="x"`）
fn attr(tag: &str, key: &str) -> Option<String> {
    let bytes = tag.as_bytes();
    let mut from = 0;
    while let Some(i) = tag[from..].find(key) {
        let at = from + i;
        let before_ok = at > 0 && bytes[at - 1].is_ascii_whitespace();
        let after = tag[at + key.len()..].trim_start();
        if before_ok && let Some(v) = after.strip_prefix('=') {
            let v = v.trim_start();
            let q = v.chars().next()?;
            if q == '"' || q == '\'' {
                let inner = &v[1..];
                return inner.find(q).map(|e| decode_entities(&inner[..e]));
            }
            return Some(v.split(|c: char| c.is_whitespace() || c == '>' || c == '/').next().unwrap_or("").to_string());
        }
        from = at + key.len();
    }
    None
}

const BLOCK: &[&str] = &[
    "p", "div", "li", "tr", "blockquote", "section", "article", "header", "footer", "table", "ul", "ol", "dd", "dt", "figcaption", "pre", "aside", "nav", "td",
    "th", "caption", "body", "main", "figure", "hr", "address",
];

/// 把空白整理好：每行裡的連續空白變一個；中日韓字之間的空白拿掉（網頁原始碼的換行）
/// 網頁原始檔裡的換行（只是排版）
const SOFT: char = '\u{1}';

fn tidy(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for line in s.split('\n') {
        let chars: Vec<char> = line.chars().collect();
        let mut buf = String::new();
        let mut i = 0;
        let space = |c: char| c.is_whitespace() || c == SOFT;
        while i < chars.len() {
            if space(chars[i]) {
                let mut j = i;
                while j < chars.len() && space(chars[j]) {
                    j += 1;
                }
                let prev = buf.chars().last();
                let next = chars.get(j).copied();
                let dense = |c: Option<char>| c.is_some_and(super::text::is_dense);
                // 兩個中日韓字之間：排版的換行拿掉，真的空白留一個
                let soft = chars[i..j].contains(&SOFT);
                if !buf.is_empty() && next.is_some() && !(soft && dense(prev) && dense(next)) {
                    buf.push(' ');
                }
                i = j;
            } else {
                buf.push(chars[i]);
                i += 1;
            }
        }
        out.push_str(&buf);
        out.push('\n');
    }
    // 三個以上的換行變兩個（段落之間空一行）
    let mut res = String::with_capacity(out.len());
    let mut nl = 0;
    for c in out.chars() {
        if c == '\n' {
            nl += 1;
            if nl <= 2 {
                res.push(c);
            }
        } else {
            nl = 0;
            res.push(c);
        }
    }
    res.trim().to_string()
}

/// 網頁、EPUB 的 XHTML 轉成文字：段落之間空一行，標題前面加「# 」；回傳（文字, `<title>`）
pub fn html_to_text(html: &str) -> (String, Option<String>) {
    let mut out = String::with_capacity(html.len() / 2);
    let mut title: Option<String> = None;
    let mut in_title = false;
    let mut title_buf = String::new();
    let mut pre = 0usize;
    walk(html, |ev| match ev {
        Ev::Open(name, _, empty) => match name.as_str() {
            "title" if !empty => in_title = true,
            "br" => out.push('\n'),
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => out.push_str("\n\n# "),
            "pre" if !empty => {
                pre += 1;
                out.push_str("\n\n");
            }
            n if BLOCK.contains(&n) => out.push_str("\n\n"),
            "img" => {}
            _ => {}
        },
        Ev::Close(name) => match name.as_str() {
            "title" => {
                in_title = false;
                let t = decode_entities(title_buf.trim());
                if title.is_none() && !t.is_empty() {
                    title = Some(t.split_whitespace().collect::<Vec<_>>().join(" "));
                }
            }
            "h1" | "h2" | "h3" | "h4" | "h5" | "h6" => out.push_str("\n\n"),
            "pre" => {
                pre = pre.saturating_sub(1);
                out.push_str("\n\n");
            }
            n if BLOCK.contains(&n) => out.push_str("\n\n"),
            _ => {}
        },
        Ev::Text(t) => {
            if in_title {
                title_buf.push_str(t);
            } else if pre > 0 {
                out.push_str(&decode_entities(t));
            } else {
                // 原始檔裡的換行（排版用）標成 SOFT：在兩個中日韓字之間會拿掉；真的空白（例如「第一章 開始」）留著
                out.push_str(&decode_entities(&t.replace(['\n', '\r', '\t'], "\u{1}")));
            }
        }
    });
    (tidy(&out), title)
}

// ---------------------------------------------------------------- ZIP（EPUB、docx、pptx、odt）

struct ZipEntry {
    name: String,
    method: u16,
    flags: u16,
    comp_size: usize,
    size: usize,
    offset: usize,
}

fn u16_at(d: &[u8], i: usize) -> Option<u16> {
    d.get(i..i + 2).map(|b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(d: &[u8], i: usize) -> Option<u32> {
    d.get(i..i + 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn zip_entries(d: &[u8]) -> Result<Vec<ZipEntry>> {
    let bad = || anyhow!("檔案不是完整的壓縮檔（可能壞了或只上傳了一部分）");
    let min = d.len().saturating_sub(65_557);
    let eocd = (min..d.len().saturating_sub(21)).rev().find(|&i| d[i..i + 4] == [0x50, 0x4B, 0x05, 0x06]).ok_or_else(bad)?;
    let n = u16_at(d, eocd + 10).ok_or_else(bad)? as usize;
    let cd = u32_at(d, eocd + 16).ok_or_else(bad)?;
    if cd == u32::MAX {
        bail!("壓縮檔格式太新（ZIP64），還不能讀");
    }
    let mut p = cd as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        if u32_at(d, p) != Some(0x0201_4B50) {
            return Err(bad());
        }
        let flags = u16_at(d, p + 8).ok_or_else(bad)?;
        let method = u16_at(d, p + 10).ok_or_else(bad)?;
        let comp = u32_at(d, p + 20).ok_or_else(bad)? as usize;
        let size = u32_at(d, p + 24).ok_or_else(bad)? as usize;
        let nlen = u16_at(d, p + 28).ok_or_else(bad)? as usize;
        let xlen = u16_at(d, p + 30).ok_or_else(bad)? as usize;
        let clen = u16_at(d, p + 32).ok_or_else(bad)? as usize;
        let offset = u32_at(d, p + 42).ok_or_else(bad)? as usize;
        let name = String::from_utf8_lossy(d.get(p + 46..p + 46 + nlen).ok_or_else(bad)?).into_owned();
        out.push(ZipEntry { name, method, flags, comp_size: comp, size, offset });
        p += 46 + nlen + xlen + clen;
    }
    Ok(out)
}

/// 讀出壓縮檔裡的一個檔（最多 `limit` 位元組，防止壓縮炸彈）
fn zip_read(d: &[u8], e: &ZipEntry, limit: usize) -> Result<Vec<u8>> {
    let bad = || anyhow!("壓縮檔裡的「{}」壞了", e.name);
    if e.flags & 1 != 0 {
        bail!("壓縮檔有密碼保護，不能讀");
    }
    if u32_at(d, e.offset) != Some(0x0403_4B50) {
        return Err(bad());
    }
    let nlen = u16_at(d, e.offset + 26).ok_or_else(bad)? as usize;
    let xlen = u16_at(d, e.offset + 28).ok_or_else(bad)? as usize;
    let start = e.offset + 30 + nlen + xlen;
    let raw = d.get(start..start + e.comp_size).ok_or_else(bad)?;
    match e.method {
        0 => Ok(raw[..raw.len().min(limit)].to_vec()),
        8 => {
            let mut out = Vec::with_capacity(e.size.min(limit));
            flate2::read::DeflateDecoder::new(raw).take(limit as u64).read_to_end(&mut out).map_err(|_| bad())?;
            Ok(out)
        }
        m => bail!("壓縮檔用了還不支援的壓縮方式（{m}）"),
    }
}

struct Zip {
    data: Vec<u8>,
    entries: Vec<ZipEntry>,
}

const ZIP_LIMIT: usize = 200 * 1024 * 1024;

impl Zip {
    fn new(data: Vec<u8>) -> Result<Self> {
        let entries = zip_entries(&data)?;
        Ok(Self { data, entries })
    }

    fn find(&self, name: &str) -> Option<&ZipEntry> {
        self.entries.iter().find(|e| e.name == name).or_else(|| self.entries.iter().find(|e| e.name.eq_ignore_ascii_case(name)))
    }

    fn text(&self, name: &str) -> Result<String> {
        let e = self.find(name).ok_or_else(|| anyhow!("壓縮檔裡沒有「{name}」"))?;
        let bytes = zip_read(&self.data, e, ZIP_LIMIT)?;
        Ok(decode_text(&bytes, None).0)
    }
}

/// 「a/b/../c.xhtml」→「a/c.xhtml」，並解 %20 這類編碼
fn join_path(dir: &str, href: &str) -> String {
    let href = href.split('#').next().unwrap_or("");
    let mut bytes = Vec::new();
    let hb = href.as_bytes();
    let mut i = 0;
    while i < hb.len() {
        if hb[i] == b'%'
            && i + 2 < hb.len()
            && let Ok(v) = u8::from_str_radix(std::str::from_utf8(&hb[i + 1..i + 3]).unwrap_or("zz"), 16)
        {
            bytes.push(v);
            i += 3;
            continue;
        }
        bytes.push(hb[i]);
        i += 1;
    }
    let href = String::from_utf8_lossy(&bytes).into_owned();
    let full = if href.starts_with('/') || dir.is_empty() { href.trim_start_matches('/').to_string() } else { format!("{dir}/{href}") };
    let mut parts: Vec<&str> = Vec::new();
    for seg in full.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                parts.pop();
            }
            s => parts.push(s),
        }
    }
    parts.join("/")
}

fn dc_title(xml: &str) -> Option<String> {
    let lower = xml.to_ascii_lowercase();
    let i = lower.find("<dc:title")?;
    let start = i + xml[i..].find('>')? + 1;
    let end = start + lower[start..].find("</dc:title")?;
    let t = decode_entities(xml[start..end].trim());
    (!t.is_empty()).then_some(t)
}

fn epub(data: &[u8]) -> Result<Extracted> {
    let z = Zip::new(data.to_vec())?;
    if let Some(e) = z.find("META-INF/encryption.xml") {
        let x = String::from_utf8_lossy(&zip_read(&z.data, e, 4 * 1024 * 1024)?).to_lowercase();
        if x.contains(".xhtml") || x.contains(".html") || x.contains(".htm\"") {
            bail!("這本 EPUB 有 DRM（版權保護），內文是加密的，不能讀");
        }
    }
    let opf_path = z
        .text("META-INF/container.xml")
        .ok()
        .and_then(|c| {
            let mut found = None;
            walk(&c, |ev| {
                if let Ev::Open(name, tag, _) = ev
                    && name == "rootfile"
                    && found.is_none()
                {
                    found = attr(tag, "full-path");
                }
            });
            found
        })
        .or_else(|| z.entries.iter().find(|e| e.name.to_lowercase().ends_with(".opf")).map(|e| e.name.clone()))
        .ok_or_else(|| anyhow!("EPUB 裡找不到目錄檔（.opf）"))?;
    let opf = z.text(&opf_path)?;
    let dir = opf_path.rsplit_once('/').map_or("", |(d, _)| d).to_string();
    let mut items: HashMap<String, (String, String)> = HashMap::new();
    let mut spine: Vec<String> = Vec::new();
    walk(&opf, |ev| {
        if let Ev::Open(name, tag, _) = ev {
            let local = name.rsplit(':').next().unwrap_or(&name).to_string();
            if local == "item"
                && let (Some(id), Some(href)) = (attr(tag, "id"), attr(tag, "href"))
            {
                items.insert(id, (href, attr(tag, "media-type").unwrap_or_default()));
            } else if local == "itemref"
                && let Some(id) = attr(tag, "idref")
            {
                spine.push(id);
            }
        }
    });
    let mut pages = Vec::new();
    let mut notes = Vec::new();
    for id in &spine {
        let Some((href, media)) = items.get(id) else { continue };
        if !(media.contains("html") || href.ends_with("html") || href.ends_with("htm")) {
            continue;
        }
        let path = join_path(&dir, href);
        match z.text(&path) {
            Ok(x) => {
                let (t, _) = html_to_text(&x);
                if !t.trim().is_empty() {
                    pages.push(t);
                }
            }
            Err(e) => notes.push(format!("{path}：{e}")),
        }
    }
    Ok(Extracted { pages, paged: false, method: "EPUB".into(), title: dc_title(&opf), notes })
}

/// Word 的段落樣式是不是標題（「Heading1」「Title」「標題 1」；中文版 Word 的樣式代號常是「1」「2」）
fn heading_style(v: &str) -> bool {
    let l = v.to_lowercase();
    l.starts_with("heading") || l == "title" || l.starts_with("標題") || (l.len() == 1 && l.chars().all(|c| ('1'..='6').contains(&c)))
}

fn docx(data: &[u8]) -> Result<Extracted> {
    let z = Zip::new(data.to_vec())?;
    let doc = z.text("word/document.xml").map_err(|_| anyhow!("這個 Word 檔裡找不到內文"))?;
    let mut out = String::new();
    let mut para = String::new();
    let mut heading = false;
    let mut in_text = false;
    walk(&doc, |ev| match ev {
        Ev::Open(name, tag, empty) => match name.as_str() {
            "w:p" if !empty => {
                para.clear();
                heading = false;
            }
            "w:pstyle" => heading = attr(tag, "w:val").is_some_and(|v| heading_style(&v)),
            "w:t" if !empty => in_text = true,
            "w:tab" => para.push('\t'),
            "w:br" | "w:cr" => para.push('\n'),
            _ => {}
        },
        Ev::Close(name) => match name.as_str() {
            "w:t" => in_text = false,
            "w:p" => {
                let t = para.trim();
                if !t.is_empty() {
                    if heading {
                        out.push_str("# ");
                    }
                    out.push_str(t);
                    out.push_str("\n\n");
                }
                para.clear();
            }
            _ => {}
        },
        Ev::Text(t) => {
            if in_text {
                para.push_str(&decode_entities(t));
            }
        }
    });
    let title = z.text("docProps/core.xml").ok().and_then(|c| dc_title(&c));
    Ok(Extracted { pages: vec![out], paged: false, method: "Word（docx）".into(), title, notes: Vec::new() })
}

fn pptx(data: &[u8]) -> Result<Extracted> {
    let z = Zip::new(data.to_vec())?;
    let mut slides: Vec<(usize, String)> = z
        .entries
        .iter()
        .filter_map(|e| {
            let n = e.name.strip_prefix("ppt/slides/slide")?.strip_suffix(".xml")?;
            n.parse().ok().map(|k| (k, e.name.clone()))
        })
        .collect();
    slides.sort();
    let mut pages = Vec::new();
    for (_, name) in slides {
        let x = z.text(&name)?;
        let mut out = String::new();
        let mut in_text = false;
        walk(&x, |ev| match ev {
            Ev::Open(n, _, empty) if n == "a:t" && !empty => in_text = true,
            Ev::Open(n, _, _) if n == "a:br" => out.push('\n'),
            Ev::Close(n) if n == "a:t" => in_text = false,
            Ev::Close(n) if n == "a:p" => out.push_str("\n\n"),
            Ev::Text(t) if in_text => out.push_str(&decode_entities(t)),
            _ => {}
        });
        pages.push(out);
    }
    let title = z.text("docProps/core.xml").ok().and_then(|c| dc_title(&c));
    Ok(Extracted { pages, paged: true, method: "PowerPoint（pptx），每張投影片一頁".into(), title, notes: Vec::new() })
}

fn odt(data: &[u8]) -> Result<Extracted> {
    let z = Zip::new(data.to_vec())?;
    let x = z.text("content.xml")?;
    let mut out = String::new();
    let mut depth = 0usize;
    let mut para = String::new();
    let mut heading = false;
    walk(&x, |ev| match ev {
        Ev::Open(n, _, empty) => match n.as_str() {
            "text:p" | "text:h" if !empty => {
                if depth == 0 {
                    para.clear();
                    heading = n == "text:h";
                }
                depth += 1;
            }
            "text:s" => para.push(' '),
            "text:tab" => para.push('\t'),
            "text:line-break" => para.push('\n'),
            _ => {}
        },
        Ev::Close(n) if n == "text:p" || n == "text:h" => {
            depth = depth.saturating_sub(1);
            if depth == 0 {
                let t = para.trim();
                if !t.is_empty() {
                    if heading {
                        out.push_str("# ");
                    }
                    out.push_str(t);
                    out.push_str("\n\n");
                }
            }
        }
        Ev::Text(t) if depth > 0 => para.push_str(&decode_entities(t)),
        _ => {}
    });
    let title = z.text("meta.xml").ok().and_then(|c| dc_title(&c));
    Ok(Extracted { pages: vec![out], paged: false, method: "OpenDocument（odt）".into(), title, notes: Vec::new() })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 自己做一個 zip（每個檔都用 deflate 壓），測試用
    pub(crate) fn make_zip(files: &[(&str, &str)]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, body) in files {
            let mut enc = flate2::write::DeflateEncoder::new(Vec::new(), flate2::Compression::default());
            enc.write_all(body.as_bytes()).unwrap();
            let comp = enc.finish().unwrap();
            let offset = out.len() as u32;
            out.extend_from_slice(&0x0403_4B50u32.to_le_bytes());
            out.extend_from_slice(&[20, 0, 0, 0, 8, 0, 0, 0, 0, 0]);
            out.extend_from_slice(&0u32.to_le_bytes()); // crc（這裡不檢查）
            out.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            out.extend_from_slice(&(body.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&comp);
            central.extend_from_slice(&0x0201_4B50u32.to_le_bytes());
            central.extend_from_slice(&[20, 0, 20, 0, 0, 0, 8, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&(comp.len() as u32).to_le_bytes());
            central.extend_from_slice(&(body.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd = out.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(&0x0605_4B50u32.to_le_bytes());
        out.extend_from_slice(&[0, 0, 0, 0]);
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(files.len() as u16).to_le_bytes());
        out.extend_from_slice(&(central.len() as u32).to_le_bytes());
        out.extend_from_slice(&cd.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn entities_and_html() {
        assert_eq!(decode_entities("A&amp;B &#20013;&#x6587; &nbsp;x &bogus; &"), "A&B 中文  x &bogus; &");
        let (t, title) = html_to_text("<html><head><title>投資 入門</title><style>p{}</style></head><body><h1>第一章</h1><p>價值\n投資是\n方法。</p><script>var a='<p>';</script><p>Second &amp; last</p></body></html>");
        assert_eq!(title.as_deref(), Some("投資 入門"));
        assert_eq!(t, "# 第一章\n\n價值投資是方法。\n\nSecond & last");
    }

    #[test]
    fn epub_docx_pptx_from_zip() {
        let container = r#"<?xml version="1.0"?><container><rootfiles><rootfile full-path="OEBPS/content.opf" media-type="application/oebps-package+xml"/></rootfiles></container>"#;
        let opf = r#"<package><metadata><dc:title>測試書</dc:title></metadata><manifest><item id="c2" href="text/ch%202.xhtml" media-type="application/xhtml+xml"/><item id="c1" href="text/ch1.xhtml" media-type="application/xhtml+xml"/><item id="css" href="s.css" media-type="text/css"/></manifest><spine><itemref idref="c1"/><itemref idref="c2"/></spine></package>"#;
        let z = make_zip(&[
            ("META-INF/container.xml", container),
            ("OEBPS/content.opf", opf),
            ("OEBPS/text/ch1.xhtml", "<html><body><h2>第一章 開始</h2><p>第一章的內文。</p></body></html>"),
            ("OEBPS/text/ch 2.xhtml", "<html><body><p>第二章的內文。</p></body></html>"),
        ]);
        let x = epub(&z).unwrap();
        assert_eq!(x.title.as_deref(), Some("測試書"));
        assert_eq!(x.pages, vec!["# 第一章 開始\n\n第一章的內文。".to_string(), "第二章的內文。".to_string()]);

        let doc = r#"<w:document><w:body><w:p><w:pPr><w:pStyle w:val="Heading1"/></w:pPr><w:r><w:t>第一章</w:t></w:r></w:p><w:p><w:r><w:t xml:space="preserve">本益比 </w:t></w:r><w:r><w:t>&lt;15</w:t></w:r></w:p></w:body></w:document>"#;
        let x = docx(&make_zip(&[("word/document.xml", doc)])).unwrap();
        assert_eq!(x.pages, vec!["# 第一章\n\n本益比 <15\n\n".to_string()]);

        let s1 = r#"<p:sld><a:p><a:r><a:t>Slide one</a:t></a:r></a:p></p:sld>"#;
        let s2 = r#"<p:sld><a:p><a:r><a:t>Slide two</a:t></a:r></a:p></p:sld>"#;
        let x = pptx(&make_zip(&[("ppt/slides/slide10.xml", s2), ("ppt/slides/slide2.xml", s1)])).unwrap();
        assert_eq!(x.pages, vec!["Slide one\n\n".to_string(), "Slide two\n\n".to_string()]);

        let enc = make_zip(&[("META-INF/encryption.xml", "<encryption><CipherReference URI=\"OEBPS/text/ch1.xhtml\"/></encryption>")]);
        assert!(epub(&enc).unwrap_err().to_string().contains("DRM"));
    }

    #[test]
    fn paths() {
        assert_eq!(join_path("OEBPS", "text/ch%202.xhtml#p3"), "OEBPS/text/ch 2.xhtml");
        assert_eq!(join_path("OEBPS/text", "../img/a.png"), "OEBPS/img/a.png");
        assert_eq!(join_path("", "/a.xhtml"), "a.xhtml");
    }

    #[test]
    fn ocr_uses_most_cores_but_keeps_one() {
        let cores = std::thread::available_parallelism().map_or(2, |n| n.get());
        let w = ocr_workers();
        assert!(w >= 1 && w <= cores.max(2) - 1 + usize::from(cores == 1), "{w} / {cores}");
        if let Some(mb) = mem_available_mb() {
            assert!(mb > 0 && w as u64 <= (mb / 300).max(1));
        }
    }

    #[test]
    fn utf16_and_plausibility() {
        // 用錯編碼解出來的半形片假名亂碼，分數要比真的簡體中文低
        assert!(plausibility("ｵﾚﾒｻﾕﾂ ｹﾀﾖｵ ﾊﾐﾓｯﾂﾊﾊﾇｹﾉｼﾛｳﾒﾔﾃｿｹﾉﾊﾕﾒ") < plausibility("第一章 估值 市盈率是股价除以每股收益，用来衡量股票贵不贵。"));
        let s = "價值投資";
        let le: Vec<u8> = [0xFF, 0xFE].into_iter().chain(s.encode_utf16().flat_map(u16::to_le_bytes)).collect();
        assert_eq!(decode_text(&le, None).0, s);
        assert!(plausibility("價值投資是用低於價值的價格買進股票的方法") > plausibility("鍊煤舷鍥鍣鍤鍥鍦鍧鍨"));
    }

    #[test]
    fn unsupported_formats_say_why() {
        assert!(unsupported_reason("mobi").unwrap().contains("Kindle"));
        assert!(unsupported_reason("PDF").is_none());
        assert!(unsupported_reason("exe").is_some());
    }
}

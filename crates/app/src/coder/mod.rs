//! 大腦寫 Rust 程式（docs/preregistration/rust_writer.md）
//!
//! - 寫：本機 Ollama 的模型（電腦裡已經裝好的 qwen2.5:3b，不下載）；溫度 0、固定亂數種子，同一題每次寫得一樣
//! - 找資料：書庫裡講 Rust 語言的 6 本官方文件（[`LANG_BOOKS`]）；錯誤編號查《Error codes index》
//! - 檢查：在沙盒裡編譯——bwrap（沒有網路、看不到家目錄，只有這次的工作資料夾可以寫）、
//!   systemd（記憶體、程序數上限）、timeout（時間上限）
//! - 自己改：編譯沒過，把錯誤給模型看，請它改（[`Recipe::fix`] 次）
//! - 考試（[`run_bench`]）：48 題（[`tasks`]），A 半挑配方、B 半過關卡。只有考試會執行模型寫的程式（跑藏起來的測試），
//!   一定在沙盒裡；大腦回答使用者時只編譯、不執行
//!
//! 只在 Linux 上有（要 bwrap、systemd-run、timeout、rustc、Ollama）；缺東西時 [`Tools::find`] 會說缺什麼。

pub mod check;
pub mod check_cases;
pub mod explain;
pub mod tasks;

use std::collections::BTreeMap;
use std::fs;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::library::{self, Library};
use tasks::{TASKS, Task};

/// 寫程式的模型（已經裝好的；這一輪只用這個）
pub const MODEL: &str = "qwen2.5:3b";
const OLLAMA_ADDR: &str = "127.0.0.1:11434";
/// 開模型前，可用記憶體至少要這麼多（MB）
pub const NEED_MB: u64 = 3500;
/// 大一點的模型（2026-12-15 事先登記：qwen3:8b 另外考一次）和它開之前要的可用記憶體（MB）
pub const BIG_MODEL: &str = "qwen3:8b";
pub const BIG_NEED_MB: u64 = 7000;
const SEED: i64 = 42;
const NUM_CTX: u32 = 4096;
const NUM_PREDICT: u32 = 1024;
const PASSAGE_CHARS: usize = 600;
const ERROR_CHARS: usize = 2000;
const ERRDOC_MAX: usize = 2;
/// 每題每個配方最多幾秒（寫加改）
pub const TASK_SECS: u64 = 300;
const COMPILE_SECS: u64 = 60;
const RUN_SECS: u64 = 10;
const SANDBOX_MEM_MB: u64 = 1500;
const SANDBOX_TASKS: u32 = 64;
/// 考試結果（資料目錄裡）
pub const BENCH_FILE: &str = "coder_bench.json";

/// 講語言本身的 6 本 Rust 官方文件：參考段落只從這幾本找
pub const LANG_BOOKS: [&str; 6] =
    ["The Rust Programming Language", "Rust By Example", "The Rust Reference", "The Rust Style Guide", "The Rust Edition Guide", "The Rustonomicon"];
/// 編譯錯誤的說明（每個錯誤編號一章，標題是「Error code E0382」）
pub const ERROR_BOOK: &str = "Error codes index";

const SYSTEM: &str = "You are a careful Rust programmer. Write correct Rust 2021 code that uses only the standard library. \
Reply with exactly one ```rust code block containing the complete code: every item from the skeleton with each todo!() replaced by a real implementation, \
plus any use lines, fields and helper functions you need. Keep the names, types and signatures from the skeleton exactly. \
Do not write fn main and do not write tests.";
const SYSTEM_FREE: &str = "You are a careful Rust programmer. Write correct Rust 2021 code that uses only the standard library (no external crates). \
Reply with exactly one ```rust code block containing complete code that compiles on its own, including the use lines and helper functions it needs. \
A short fn main that shows how to use it is fine. Do not write tests.";

// ───────────── 配方 ─────────────

/// 一個配方：參考幾段文件、自己改最多幾次、附不附錯誤說明
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Recipe {
    pub id: u8,
    pub ctx: usize,
    pub fix: usize,
    pub errdoc: bool,
}

/// 這一輪試的 6 個配方（事先登記，跑之前定好）；第 1 個是基準（只用模型）
pub const RECIPES: [Recipe; 6] = [
    Recipe { id: 1, ctx: 0, fix: 0, errdoc: false },
    Recipe { id: 2, ctx: 0, fix: 2, errdoc: false },
    Recipe { id: 3, ctx: 0, fix: 2, errdoc: true },
    Recipe { id: 4, ctx: 2, fix: 0, errdoc: false },
    Recipe { id: 5, ctx: 2, fix: 2, errdoc: true },
    Recipe { id: 6, ctx: 4, fix: 3, errdoc: true },
];

pub fn recipe(id: u8) -> Option<Recipe> {
    RECIPES.iter().copied().find(|r| r.id == id)
}

impl Recipe {
    pub fn describe(&self) -> String {
        let ctx = if self.ctx == 0 { "不找文件".to_string() } else { format!("參考 {} 段文件", self.ctx) };
        let fix = if self.fix == 0 { "不自己改".to_string() } else { format!("編譯沒過自己改最多 {} 次", self.fix) };
        let doc = if self.errdoc { "、附錯誤說明" } else { "" };
        format!("配方 {}：{ctx}、{fix}{doc}", self.id)
    }
}

// ───────────── 工具和沙盒 ─────────────

fn which(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| p.is_file())
}

fn home() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// 編譯器和沙盒用的程式
#[derive(Debug, Clone)]
pub struct Tools {
    /// 真正的 rustc（不是 rustup 的轉接程式；沙盒裡看不到 ~/.rustup 的設定）
    pub rustc: PathBuf,
    /// Rust 工具鏈的目錄（唯讀放進沙盒）
    pub sysroot: PathBuf,
    pub bwrap: PathBuf,
    pub systemd_run: PathBuf,
    pub timeout: PathBuf,
}

impl Tools {
    pub fn find() -> Result<Tools> {
        let proxy = std::env::var_os("FINCIAL_RUSTC")
            .map(PathBuf::from)
            .or_else(|| which("rustc"))
            .or_else(|| home().map(|h| h.join(".cargo/bin/rustc")).filter(|p| p.is_file()))
            .ok_or_else(|| anyhow!("找不到 rustc（Rust 編譯器）"))?;
        let out = Command::new(&proxy).args(["--print", "sysroot"]).stdin(Stdio::null()).output().context("執行 rustc --print sysroot")?;
        let sysroot = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        let rustc = sysroot.join("bin/rustc");
        if !out.status.success() || !rustc.is_file() {
            bail!("找不到真正的 rustc（{}）", rustc.display());
        }
        let need = |name: &str, what: &str| which(name).ok_or_else(|| anyhow!("找不到 {name}（{what}）；這個功能只在 Linux 上有"));
        Ok(Tools { rustc, sysroot, bwrap: need("bwrap", "沙盒")?, systemd_run: need("systemd-run", "記憶體上限")?, timeout: need("timeout", "時間上限")? })
    }

    /// 在沙盒裡跑一個程式：沒有網路、看不到家目錄，只看得到 /usr 和 Rust 工具鏈（唯讀），只有 `work`（沙盒裡是 /work）可以寫
    fn sandboxed(&self, work: &Path, secs: u64, args: &[&str]) -> Result<std::process::Output> {
        let tc = self.sysroot.to_string_lossy().into_owned();
        let w = work.to_string_lossy().into_owned();
        let mut c = Command::new(&self.timeout);
        c.args(["--kill-after=2", &secs.to_string()])
            .arg(&self.systemd_run)
            .args(["--user", "--scope", "--quiet", "-p", &format!("MemoryMax={SANDBOX_MEM_MB}M"), "-p", "MemorySwapMax=0", "-p", &format!("TasksMax={SANDBOX_TASKS}")])
            .arg(&self.bwrap)
            .args(["--ro-bind", "/usr", "/usr", "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--symlink", "usr/bin", "/bin"])
            .args(["--ro-bind-try", "/etc/alternatives", "/etc/alternatives", "--ro-bind", &tc, &tc])
            .args(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp", "--bind", &w, "/work", "--chdir", "/work"])
            .args(["--unshare-all", "--die-with-parent", "--new-session", "--clearenv", "--setenv", "PATH", "/usr/bin", "--setenv", "HOME", "/work"])
            .args(args)
            .stdin(Stdio::null());
        c.output().context("啟動沙盒")
    }

    /// 只編譯模型的程式碼（當成 lib，不加測試、不產生執行檔）：自己改的時候用，大腦回答時也用
    pub fn compile_check(&self, code: &str) -> Result<Check> {
        let work = WorkDir::new()?;
        fs::write(work.0.join("lib.rs"), code)?;
        let rustc = self.rustc.to_string_lossy().into_owned();
        let out = self.sandboxed(&work.0, COMPILE_SECS, &[&rustc, "--edition", "2021", "--crate-type", "lib", "--emit=metadata", "-A", "warnings", "-o", "/work/lib.rmeta", "/work/lib.rs"])?;
        let err = String::from_utf8_lossy(&out.stderr).into_owned();
        let ok = out.status.success();
        let errors = if ok {
            String::new()
        } else if err.trim().is_empty() {
            format!("編譯沒有完成（{}，可能超過 {COMPILE_SECS} 秒或記憶體上限）", out.status)
        } else {
            clip(&err, ERROR_CHARS)
        };
        Ok(Check { ok, codes: error_codes(&err), errors })
    }

    /// 考試：模型的程式碼加上藏起來的測試，編譯成測試程式，在沙盒裡跑（只跑藏起來的那些）
    pub fn run_tests(&self, code: &str, tests: &str) -> Result<TestRun> {
        let work = WorkDir::new()?;
        fs::write(work.0.join("lib.rs"), with_tests(code, tests))?;
        let rustc = self.rustc.to_string_lossy().into_owned();
        let out = self.sandboxed(&work.0, COMPILE_SECS, &[&rustc, "--edition", "2021", "--test", "-A", "warnings", "-o", "/work/t", "/work/lib.rs"])?;
        if !out.status.success() {
            return Ok(TestRun { compiled: false, passed: false, n_passed: 0, detail: clip(&String::from_utf8_lossy(&out.stderr), 1500) });
        }
        let run = self.sandboxed(&work.0, RUN_SECS, &["/work/t", "fincial_hidden::", "-q"])?;
        let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
        let n_passed = stdout
            .lines()
            .find_map(|l| l.strip_prefix("test result: ok. ").and_then(|r| r.split_whitespace().next()).and_then(|n| n.parse::<usize>().ok()))
            .unwrap_or(0);
        let passed = run.status.success() && n_passed > 0;
        let detail = if passed { String::new() } else { clip(&format!("{}\n{stdout}\n{}", run.status, String::from_utf8_lossy(&run.stderr)), 1500) };
        Ok(TestRun { compiled: true, passed, n_passed, detail })
    }
}

/// 只編譯的結果
#[derive(Debug, Clone, Default)]
pub struct Check {
    pub ok: bool,
    /// 錯誤訊息（最多 2000 字）
    pub errors: String,
    /// 錯誤編號（E0382…），照出現的順序、不重複
    pub codes: Vec<String>,
}

/// 考試的結果
#[derive(Debug, Clone, Default)]
pub struct TestRun {
    pub compiled: bool,
    pub passed: bool,
    pub n_passed: usize,
    pub detail: String,
}

/// 一次用完就刪掉的工作資料夾（沙盒裡的 /work）
struct WorkDir(PathBuf);

static WORK_N: AtomicU64 = AtomicU64::new(0);

impl WorkDir {
    fn new() -> Result<Self> {
        let p = std::env::temp_dir().join(format!("fincial-coder-{}-{}", std::process::id(), WORK_N.fetch_add(1, Ordering::Relaxed)));
        if p.exists() {
            fs::remove_dir_all(&p)?;
        }
        fs::create_dir_all(&p)?;
        Ok(Self(p))
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// 模型的程式碼加上藏起來的測試（測試模組裡有常用的集合型別和 `close`）
pub fn with_tests(code: &str, tests: &str) -> String {
    format!(
        "{code}\n\n#[cfg(test)]\nmod fincial_hidden {{\n    use super::*;\n    #[allow(unused_imports)]\n    use std::collections::{{BTreeMap, HashMap, HashSet, VecDeque}};\n    #[allow(dead_code)]\n    fn close(a: f64, b: f64) -> bool {{\n        (a - b).abs() < 1e-6\n    }}\n{tests}\n}}\n"
    )
}

/// 錯誤訊息裡的錯誤編號（error[E0382]），照順序、不重複
pub fn error_codes(stderr: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for part in stderr.split("error[").skip(1) {
        let code: String = part.chars().take_while(|c| c.is_ascii_alphanumeric()).collect();
        if code.len() == 5 && code.starts_with('E') && code[1..].chars().all(|c| c.is_ascii_digit()) && !out.contains(&code) {
            out.push(code);
        }
    }
    out
}

/// 最多 `n` 個字（char），多的加「…」
pub fn clip(s: &str, n: usize) -> String {
    let s = s.trim();
    match s.char_indices().nth(n) {
        Some((i, _)) => format!("{}…", &s[..i]),
        None => s.to_string(),
    }
}

/// 從模型的回答拿出程式碼：第一個 ```rust（或 ```rs、沒寫語言的 ```）區塊；都沒有就整段
pub fn extract_code(reply: &str) -> String {
    let mut rest = reply;
    while let Some(i) = rest.find("```") {
        let after = &rest[i + 3..];
        let (lang, body) = after.split_once('\n').unwrap_or((after, ""));
        let end = body.find("```").unwrap_or(body.len());
        let lang = lang.trim().to_ascii_lowercase();
        if lang.is_empty() || lang == "rust" || lang == "rs" {
            return body[..end].trim_end().to_string();
        }
        rest = &body[(end + 3).min(body.len())..];
    }
    reply.trim().to_string()
}

/// 拿掉模型自己寫的 `#[cfg(test)] mod … { … }`（考試只跑藏起來的測試；它自己的測試編譯不過也不該算錯）
pub fn strip_test_modules(code: &str) -> String {
    const MARK: &str = "#[cfg(test)]";
    let mut out = code.to_string();
    let mut from = 0;
    while let Some(rel) = out[from..].find(MARK) {
        let i = from + rel;
        let after = &out[i + MARK.len()..];
        let head = after.trim_start();
        let is_mod = head.starts_with("mod ") || head.starts_with("pub mod ");
        let open = after.find('{');
        let semi = after.find(';');
        let (true, Some(open)) = (is_mod, open) else {
            from = i + MARK.len();
            continue;
        };
        if semi.is_some_and(|s| s < open) {
            from = i + MARK.len();
            continue;
        }
        let mut depth = 0usize;
        let mut end = None;
        for (j, ch) in after[open..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(i + MARK.len() + open + j + 1);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(end) = end else { break };
        out.replace_range(i..end, "");
        from = i;
    }
    out
}

// ───────────── 本機模型（Ollama） ─────────────

fn find_ollama() -> Option<PathBuf> {
    std::env::var_os("FINCIAL_OLLAMA")
        .map(PathBuf::from)
        .filter(|p| p.is_file())
        .or_else(|| which("ollama"))
        .or_else(|| {
            let h = home()?;
            [h.join("ollama/bin/ollama"), h.join(".local/bin/ollama")].into_iter().find(|p| p.is_file())
        })
        .or_else(|| Some(PathBuf::from("/usr/local/bin/ollama")).filter(|p| p.is_file()))
}

/// 可用記憶體（MB，/proc/meminfo 的 MemAvailable；讀不到是 0）
pub fn mem_available_mb() -> u64 {
    fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| s.lines().find_map(|l| l.strip_prefix("MemAvailable:").map(|r| r.trim().trim_end_matches("kB").trim().parse::<u64>().unwrap_or(0))))
        .map_or(0, |kb| kb / 1024)
}

/// 對本機的 Ollama 送一個 HTTP 請求（只連 127.0.0.1，不用外部套件）
fn http(method: &str, path: &str, body: Option<&str>, timeout: Duration) -> Result<String> {
    let addr: SocketAddr = OLLAMA_ADDR.parse()?;
    let mut s = TcpStream::connect_timeout(&addr, Duration::from_secs(3)).context("連不上本機模型（Ollama 沒有開）")?;
    s.set_read_timeout(Some(timeout.max(Duration::from_secs(1))))?;
    s.set_write_timeout(Some(Duration::from_secs(30)))?;
    let body = body.unwrap_or("");
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {OLLAMA_ADDR}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len())?;
    let mut buf = Vec::new();
    s.read_to_end(&mut buf).context("等本機模型回答超過時間")?;
    let split = buf.windows(4).position(|w| w == b"\r\n\r\n").ok_or_else(|| anyhow!("本機模型的回應格式不對"))?;
    let head = String::from_utf8_lossy(&buf[..split]).into_owned();
    let raw = &buf[split + 4..];
    let status: u16 = head.split_whitespace().nth(1).and_then(|x| x.parse().ok()).unwrap_or(0);
    let chunked = head.lines().any(|l| {
        let l = l.to_ascii_lowercase();
        l.starts_with("transfer-encoding:") && l.contains("chunked")
    });
    let bytes = if chunked { dechunk(raw) } else { raw.to_vec() };
    let text = String::from_utf8_lossy(&bytes).into_owned();
    if status != 200 {
        bail!("本機模型回應 {status}：{}", clip(&text, 300));
    }
    Ok(text)
}

/// HTTP 的分段傳送（chunked）接回來
fn dechunk(mut raw: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    while let Some(nl) = raw.windows(2).position(|w| w == b"\r\n") {
        let size_txt = String::from_utf8_lossy(&raw[..nl]);
        let Ok(size) = usize::from_str_radix(size_txt.split(';').next().unwrap_or("").trim(), 16) else { break };
        if size == 0 {
            break;
        }
        let start = nl + 2;
        let end = (start + size).min(raw.len());
        out.extend_from_slice(&raw[start..end]);
        raw = raw.get(end + 2..).unwrap_or(&[]);
    }
    out
}

/// 本機的 Ollama；是這裡開的，用完（drop）就關掉
pub struct Ollama {
    child: Option<Child>,
}

impl Ollama {
    pub fn up() -> bool {
        http("GET", "/api/version", None, Duration::from_secs(3)).is_ok()
    }

    /// 已經開著就直接用；沒開就自己開（可用記憶體要 ≥ `need_mb`），最多等 60 秒
    pub fn ensure(need_mb: u64) -> Result<Ollama> {
        if Self::up() {
            return Ok(Ollama { child: None });
        }
        let bin = find_ollama().ok_or_else(|| anyhow!("找不到本機模型的程式（Ollama）"))?;
        let avail = mem_available_mb();
        if avail < need_mb {
            bail!("可用記憶體只有 {avail} MB，不到 {need_mb} MB，不開本機模型");
        }
        let child = Command::new(bin)
            .arg("serve")
            .env("OLLAMA_HOST", OLLAMA_ADDR)
            .env("OLLAMA_NUM_PARALLEL", "1")
            .env("OLLAMA_MAX_LOADED_MODELS", "1")
            .env("OLLAMA_KEEP_ALIVE", "10m")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .context("開本機模型")?;
        let me = Ollama { child: Some(child) };
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(60) {
            if Self::up() {
                return Ok(me);
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        bail!("本機模型 60 秒內沒有開好")
    }

    /// 是不是這裡開的（關的時候只關自己開的）
    pub fn started_here(&self) -> bool {
        self.child.is_some()
    }

    pub fn pid(&self) -> Option<u32> {
        self.child.as_ref().map(|c| c.id())
    }

    /// 關掉自己開的 Ollama：先請它自己結束（它會一起關掉載入模型的子程式），10 秒沒結束才強制關
    pub fn stop(&mut self) {
        let Some(mut c) = self.child.take() else { return };
        let _ = Command::new("kill").args(["-TERM", &c.id().to_string()]).stdin(Stdio::null()).status();
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(10) {
            if let Ok(Some(_)) = c.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(200));
        }
        let _ = c.kill();
        let _ = c.wait();
    }
}

impl Drop for Ollama {
    fn drop(&mut self) {
        self.stop();
    }
}

/// 模型裝了沒有
pub fn has_model(name: &str) -> Result<bool> {
    let v: Value = serde_json::from_str(&http("GET", "/api/tags", None, Duration::from_secs(10))?)?;
    Ok(v["models"].as_array().is_some_and(|a| a.iter().any(|m| m["name"].as_str() == Some(name))))
}

/// 模型的一次回答
#[derive(Debug, Clone, Default)]
pub struct Reply {
    pub text: String,
    pub prompt_tokens: u64,
    pub out_tokens: u64,
    /// 模型寫這個回答花的秒數（用上次的回答時，照這個算時間）
    pub secs: f64,
}

fn msg(role: &str, content: &str) -> Value {
    json!({"role": role, "content": content})
}

/// 問模型一次（溫度 0、固定種子，同樣的問題每次一樣）
pub fn chat(model: &str, messages: &[Value], timeout: Duration) -> Result<Reply> {
    let mut body = json!({
        "model": model, "messages": messages, "stream": false, "keep_alive": "10m",
        "options": {"temperature": 0.0, "seed": SEED, "num_ctx": NUM_CTX, "num_predict": NUM_PREDICT},
    });
    // qwen3 預設先寫一大段思考（1024 個 token 不夠寫程式）：關掉（docs/preregistration/rust_writer.md「qwen3:8b」第 1 條）
    if model.starts_with("qwen3") {
        body["think"] = json!(false);
    }
    let t0 = Instant::now();
    let v: Value = serde_json::from_str(&http("POST", "/api/chat", Some(&body.to_string()), timeout)?)?;
    Ok(Reply {
        text: v["message"]["content"].as_str().unwrap_or("").to_string(),
        prompt_tokens: v["prompt_eval_count"].as_u64().unwrap_or(0),
        out_tokens: v["eval_count"].as_u64().unwrap_or(0),
        secs: t0.elapsed().as_secs_f64(),
    })
}

/// 語意模型把每段文字換成一串數字（意思像的，數字也像）；`keep`：用完以後模型留在記憶體多久
pub fn embed(model: &str, texts: &[String], keep: &str, threads: usize, timeout: Duration) -> Result<Vec<Vec<f32>>> {
    let body = json!({ "model": model, "input": texts, "keep_alive": keep, "options": { "num_thread": threads } });
    let v: Value = serde_json::from_str(&http("POST", "/api/embed", Some(&body.to_string()), timeout)?)?;
    let rows = v["embeddings"].as_array().ok_or_else(|| anyhow!("語意模型沒有回答：{}", v["error"].as_str().unwrap_or("")))?;
    Ok(rows.iter().map(|r| r.as_array().map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect()).unwrap_or_default()).collect())
}

// ───────────── 參考資料 ─────────────

/// 文件裡的一段
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DocRef {
    pub title: String,
    pub chapter: String,
    pub text: String,
}

/// 只載入 Rust 官方文件的小書庫（找法和書庫一樣：BM25，AI 核心過了關卡就重新排）
pub struct Docs {
    lang: Library,
    errors: Library,
}

impl Docs {
    pub fn load(dir: &Path) -> Docs {
        Docs {
            lang: Library::load_only(dir, |m| LANG_BOOKS.contains(&m.title.as_str())),
            errors: Library::load_only(dir, |m| m.title == ERROR_BOOK),
        }
    }

    /// 載入了哪些書（講語言的、錯誤說明）
    pub fn books(&self) -> (Vec<String>, usize) {
        (self.lang.books.iter().map(|b| b.title.clone()).collect(), self.errors.books.len())
    }

    pub fn passages(&self, q: &str, k: usize) -> Vec<DocRef> {
        if k == 0 {
            return Vec::new();
        }
        library::search_in(&self.lang, q, k).into_iter().map(|h| DocRef { title: h.title, chapter: h.chapter, text: clip(&h.text, PASSAGE_CHARS) }).collect()
    }

    /// 一個錯誤編號的說明（《Error codes index》裡「Error code E0382」那一章的開頭）
    pub fn explain(&self, code: &str) -> Option<DocRef> {
        let want = format!("Error code {code}");
        self.errors.books.iter().find_map(|b| {
            let ci = b.chapters.iter().position(|c| c.title.trim() == want)?;
            let first = b.chapters[ci].first;
            let next = b.chapters.get(ci + 1).map_or(b.passages.len(), |c| c.first).min(b.passages.len());
            let text = b.passages.get(first..next.max(first))?.iter().map(|p| p.text.get()).collect::<Vec<_>>().join("\n");
            (!text.trim().is_empty()).then(|| DocRef { title: b.title.clone(), chapter: want.clone(), text: clip(&text, PASSAGE_CHARS) })
        })
    }
}

fn task_prompt(ask: &str, skeleton: Option<&str>, refs: &[DocRef]) -> String {
    let mut s = format!("任務：{ask}");
    if let Some(sk) = skeleton {
        s += &format!("\n\n骨架（把 todo!() 換成真的程式碼，名稱和型別不要改）：\n```rust\n{sk}\n```");
    }
    if !refs.is_empty() {
        s += "\n\n參考資料（Rust 官方文件，可能有用）：";
        for (i, r) in refs.iter().enumerate() {
            s += &format!("\n[{}]《{}》〈{}〉：{}", i + 1, r.title, r.chapter, r.text);
        }
    }
    s
}

fn fix_prompt(errors: &str, notes: &[DocRef]) -> String {
    let mut s = format!("這段程式碼編譯沒有通過，錯誤如下：\n```\n{errors}\n```");
    if !notes.is_empty() {
        s += "\n\n錯誤編號的說明（Error codes index）：";
        for d in notes {
            s += &format!("\n{}：{}", d.chapter, d.text);
        }
    }
    s += "\n\n請改好，回覆完整的程式碼（一個 ```rust 區塊）。";
    s
}

// ───────────── 寫程式 ─────────────

/// 寫一次的結果
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Written {
    pub code: String,
    /// 只編譯模型的程式碼（不加測試）過了沒有
    pub compiles: bool,
    /// 最後一次編譯的錯誤（過了是空的）
    pub errors: String,
    /// 自己改了幾次
    pub fixes: usize,
    pub secs: f64,
    pub tokens: u64,
    /// 超過時間上限
    pub timed_out: bool,
    /// 參考的文件段落
    pub refs: Vec<DocRef>,
}

/// 同樣的問題（整串訊息一模一樣）只問模型一次：溫度 0 本來就該一樣，這樣也保證一樣，還省時間
/// （配方 1～3 的第一次是同一個問題，配方 4、5 也是）
pub type Memo = std::collections::HashMap<String, Reply>;

fn ask_model(model: &str, messages: &[Value], timeout: Duration, memo: &mut Option<&mut Memo>) -> Result<(Reply, bool)> {
    let key = serde_json::to_string(messages)?;
    if let Some(m) = memo.as_deref()
        && let Some(r) = m.get(&key)
    {
        return Ok((r.clone(), true));
    }
    let r = chat(model, messages, timeout)?;
    if let Some(m) = memo.as_deref_mut() {
        m.insert(key, r.clone());
    }
    Ok((r, false))
}

/// 照配方寫一次：找參考段落 → 模型寫 → 編譯檢查 → 沒過就把錯誤給它看、請它改（最多 `r.fix` 次）
/// `skeleton` 是考試的骨架；大腦回答使用者時沒有骨架。`memo` 有的話，同樣的問題用上次的回答（考試用）。
/// 用上次回答的那幾次不算秒數（`secs` 只算真的等模型和編譯的時間）。
pub fn write(tools: &Tools, docs: &Docs, model: &str, r: &Recipe, ask: &str, skeleton: Option<&str>, budget: Duration) -> Result<Written> {
    write_memo(tools, docs, model, r, ask, skeleton, budget, None)
}

#[allow(clippy::too_many_arguments)]
pub fn write_memo(tools: &Tools, docs: &Docs, model: &str, r: &Recipe, ask: &str, skeleton: Option<&str>, budget: Duration, memo: Option<&mut Memo>) -> Result<Written> {
    let mut memo = memo;
    let t0 = Instant::now();
    // 用上次的回答時，照它當初花的秒數算（時間上限、記錄的秒數都一樣算，配方之間公平）
    let mut reused = 0.0f64;
    let spent = |reused: f64| t0.elapsed() + Duration::from_secs_f64(reused);
    let left = |reused: f64| budget.saturating_sub(spent(reused));
    let query = format!("{ask}\n{}", skeleton.unwrap_or(""));
    let refs = docs.passages(&query, r.ctx);
    let system = if skeleton.is_some() { SYSTEM } else { SYSTEM_FREE };
    let first = task_prompt(ask, skeleton, &refs);
    let mut w = Written { refs, ..Default::default() };
    let (reply, hit) = ask_model(model, &[msg("system", system), msg("user", &first)], left(reused), &mut memo)?;
    if hit {
        reused += reply.secs;
    }
    w.tokens += reply.out_tokens;
    let mut last = reply.text;
    w.code = extract_code(&last);
    let mut check = tools.compile_check(&w.code)?;
    while !check.ok && w.fixes < r.fix {
        if left(reused) < Duration::from_secs(5) {
            w.timed_out = true;
            break;
        }
        let notes: Vec<DocRef> = if r.errdoc { check.codes.iter().take(ERRDOC_MAX).filter_map(|c| docs.explain(c)).collect() } else { Vec::new() };
        // 只給題目、最後一次的程式碼和這次的錯誤（更早的來回放不下）
        let msgs = [msg("system", system), msg("user", &first), msg("assistant", &last), msg("user", &fix_prompt(&check.errors, &notes))];
        let reply = match ask_model(model, &msgs, left(reused), &mut memo) {
            Ok((x, hit)) => {
                if hit {
                    reused += x.secs;
                }
                x
            }
            Err(e) if spent(reused) >= budget => {
                w.timed_out = true;
                w.errors = format!("{e:#}");
                break;
            }
            Err(e) => return Err(e),
        };
        w.tokens += reply.out_tokens;
        last = reply.text;
        w.code = extract_code(&last);
        w.fixes += 1;
        check = tools.compile_check(&w.code)?;
    }
    w.compiles = check.ok;
    if w.errors.is_empty() {
        w.errors = check.errors;
    }
    w.secs = spent(reused).as_secs_f64();
    if w.secs > budget.as_secs_f64() {
        w.timed_out = true;
    }
    Ok(w)
}

// ───────────── 確認考題 ─────────────

/// 確認考題本身是對的：參考答案要通過、只有骨架（todo!()）的要不通過。回傳每題的問題（空的＝都對）
pub fn check_tasks(tools: &Tools) -> Result<Vec<String>> {
    let mut bad = Vec::new();
    for t in TASKS {
        let r = tools.run_tests(t.reference, t.tests)?;
        if !r.passed {
            bad.push(format!("{}：參考答案沒通過\n{}", t.id, r.detail));
        }
        let s = tools.run_tests(t.skeleton, t.tests)?;
        if !s.compiled {
            bad.push(format!("{}：骨架編譯不過（模型看到的骨架要能編譯）\n{}", t.id, s.detail));
        } else if s.passed {
            bad.push(format!("{}：只有 todo!() 的骨架竟然通過", t.id));
        }
    }
    Ok(bad)
}

// ───────────── 考試 ─────────────

/// 一題一個配方的結果
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Row {
    pub recipe: u8,
    pub task: String,
    pub half: u8,
    pub pass: bool,
    /// 只編譯模型的程式碼過了沒有
    pub compiles: bool,
    pub fixes: usize,
    pub secs: f64,
    pub tokens: u64,
    pub timed_out: bool,
    /// 模型沒有回答（例如超過時間）
    #[serde(default)]
    pub error: String,
    /// 沒通過的原因（測試的輸出或編譯錯誤）
    #[serde(default)]
    pub detail: String,
    pub code: String,
}

/// B 半的關卡
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Gate {
    pub champion: u8,
    pub n: usize,
    pub champ_pass: usize,
    pub base_pass: usize,
    /// 逐題比的配對 t（挑戰者就是基準時沒有）
    pub t: Option<f64>,
    pub passed: bool,
    /// 大腦上線用的配方
    pub adopted: u8,
}

/// 考試紀錄（data/coder_bench.json）
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Bench {
    pub why: String,
    pub started: String,
    #[serde(default)]
    pub finished: String,
    pub model: String,
    /// 開始時的可用記憶體（MB）
    pub mem_mb: u64,
    pub rows: Vec<Row>,
    /// A 半挑出來的挑戰者
    #[serde(default)]
    pub pick: Option<u8>,
    #[serde(default)]
    pub gate: Option<Gate>,
    #[serde(default)]
    pub notes: Vec<String>,
}

impl Bench {
    fn row(&self, recipe: u8, task: &str) -> Option<&Row> {
        self.rows.iter().find(|r| r.recipe == recipe && r.task == task)
    }

    /// 一個配方在一半的考題：（通過題數、題數、平均秒數）
    pub fn score(&self, recipe: u8, half: u8) -> (usize, usize, f64) {
        let rows: Vec<&Row> = self.rows.iter().filter(|r| r.recipe == recipe && r.half == half).collect();
        let n = rows.len();
        let secs = if n == 0 { 0.0 } else { rows.iter().map(|r| r.secs).sum::<f64>() / n as f64 };
        (rows.iter().filter(|r| r.pass).count(), n, secs)
    }

    /// 上線的配方和它在 B 半的通過率（考完、有關卡結果才有）
    pub fn adopted(&self) -> Option<(Recipe, f64)> {
        let g = self.gate.as_ref()?;
        let (pass, n, _) = self.score(g.adopted, 1);
        Some((recipe(g.adopted)?, if n == 0 { 0.0 } else { pass as f64 / n as f64 }))
    }
}

pub fn bench_path(dir: &Path) -> PathBuf {
    dir.join(BENCH_FILE)
}

/// 一個模型的考試紀錄放哪裡：上線用的 qwen2.5:3b 是 coder_bench.json，其他模型另外存（例如 coder_bench_qwen3-8b.json），不蓋掉
pub fn bench_path_for(dir: &Path, model: &str) -> PathBuf {
    if model == MODEL { bench_path(dir) } else { dir.join(format!("coder_bench_{}.json", model.replace([':', '/'], "-"))) }
}

pub fn load_bench(dir: &Path) -> Option<Bench> {
    load_bench_for(dir, MODEL)
}

pub fn load_bench_for(dir: &Path, model: &str) -> Option<Bench> {
    serde_json::from_slice(&fs::read(bench_path_for(dir, model)).ok()?).ok()
}

fn save_bench(dir: &Path, b: &Bench) -> Result<()> {
    let p = bench_path_for(dir, if b.model.is_empty() { MODEL } else { &b.model });
    let tmp = p.with_extension("json.tmp");
    fs::write(&tmp, serde_json::to_vec_pretty(b)?)?;
    fs::rename(&tmp, &p)?;
    Ok(())
}

/// 逐題比（通過 1、沒過 0）的配對 t；全部一樣是 0，差都同號又沒有變化時用 ±1e9
pub fn paired_t(a: &[bool], b: &[bool]) -> Option<f64> {
    let n = a.len().min(b.len());
    if n < 2 {
        return None;
    }
    let d: Vec<f64> = a.iter().zip(b).map(|(x, y)| f64::from(u8::from(*x)) - f64::from(u8::from(*y))).collect();
    let m = d.iter().sum::<f64>() / n as f64;
    let var = d.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n - 1) as f64;
    if var == 0.0 {
        return Some(if m > 0.0 { 1e9 } else if m < 0.0 { -1e9 } else { 0.0 });
    }
    Some(m / (var / n as f64).sqrt())
}

fn now() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}

/// 一題一個配方：寫 → 拿掉它自己的測試模組 → 加上藏起來的測試考
fn run_one(tools: &Tools, docs: &Docs, model: &str, r: &Recipe, i: usize, memo: &mut Memo) -> Result<Row> {
    let t: &Task = &TASKS[i];
    let mut row = Row { recipe: r.id, task: t.id.into(), half: tasks::half(i), ..Default::default() };
    match write_memo(tools, docs, model, r, t.ask, Some(t.skeleton), Duration::from_secs(TASK_SECS), Some(memo)) {
        Ok(w) => {
            let run = tools.run_tests(&strip_test_modules(&w.code), t.tests)?;
            row.pass = run.passed && !w.timed_out;
            row.compiles = w.compiles;
            row.fixes = w.fixes;
            row.secs = w.secs;
            row.tokens = w.tokens;
            row.timed_out = w.timed_out;
            row.detail = if run.passed { String::new() } else { run.detail };
            row.code = w.code;
        }
        Err(e) => {
            if !Ollama::up() {
                bail!("本機模型停了，考試中斷：{e:#}");
            }
            row.error = format!("{e:#}");
            row.timed_out = true;
            row.secs = TASK_SECS as f64;
        }
    }
    Ok(row)
}

/// 照事先登記跑一次考試（docs/preregistration/rust_writer.md）：6 個配方考 A 半 → 挑戰者 → B 半和基準比 → 關卡。
/// 同一個 `why` 中斷過的話，接著跑還沒考的（溫度 0、固定種子，重跑結果一樣）。`say` 印進度。
pub fn run_bench(dir: &Path, why: &str, say: impl FnMut(&str)) -> Result<Bench> {
    run_bench_with(dir, why, MODEL, say)
}

/// 和 [`run_bench`] 一樣，換一個模型考（紀錄存 [`bench_path_for`]）。[`BIG_MODEL`] 開之前要 [`BIG_NEED_MB`] 的可用記憶體
pub fn run_bench_with(dir: &Path, why: &str, model: &str, mut say: impl FnMut(&str)) -> Result<Bench> {
    let tools = Tools::find()?;
    let mem = mem_available_mb();
    let need = if model == MODEL { NEED_MB } else { BIG_NEED_MB };
    if !Ollama::up() && mem < need {
        bail!("可用記憶體只有 {mem} MB，不到 {need} MB，不考（docs/preregistration/rust_writer.md）");
    }
    let mut ollama = Ollama::ensure(need)?;
    if !has_model(model)? {
        bail!("本機沒有 {model} 這個模型（不下載）");
    }
    let docs = Docs::load(dir);
    let (lang, n_err) = docs.books();
    say(&format!("參考文件 {} 本（{}）、錯誤說明 {} 本；可用記憶體 {mem} MB；本機模型{}", lang.len(), lang.join("、"), n_err, if ollama.started_here() { "這次開的" } else { "本來就開著" }));
    let mut b = match load_bench_for(dir, model) {
        Some(old) if old.why == why && old.finished.is_empty() && old.model == model => {
            say(&format!("接著跑「{why}」：已經有 {} 筆", old.rows.len()));
            old
        }
        _ => Bench { why: why.into(), started: now(), model: model.into(), mem_mb: mem, ..Default::default() },
    };
    if lang.len() < LANG_BOOKS.len() {
        let note = format!("參考文件只找到 {} 本（應該有 {} 本）", lang.len(), LANG_BOOKS.len());
        if !b.notes.contains(&note) {
            b.notes.push(note);
        }
    }
    let a_idx: Vec<usize> = (0..TASKS.len()).filter(|i| tasks::half(*i) == 0).collect();
    let b_idx: Vec<usize> = (0..TASKS.len()).filter(|i| tasks::half(*i) == 1).collect();
    let mut memo = Memo::new();
    let mut go = |b: &mut Bench, r: &Recipe, idx: &[usize], say: &mut dyn FnMut(&str)| -> Result<()> {
        for &i in idx {
            if b.row(r.id, TASKS[i].id).is_some() {
                continue;
            }
            let row = run_one(&tools, &docs, model, r, i, &mut memo)?;
            say(&format!(
                "{} 配方 {} {}：{}（{}改 {} 次、{:.0} 秒）",
                now(),
                r.id,
                TASKS[i].id,
                if row.pass { "通過" } else if row.compiles { "編譯過、測試沒過" } else { "沒通過" },
                if row.timed_out { "超時、" } else { "" },
                row.fixes,
                row.secs
            ));
            b.rows.push(row);
            save_bench(dir, b)?;
        }
        Ok(())
    };
    for r in &RECIPES {
        go(&mut b, r, &a_idx, &mut say)?;
        let (p, n, s) = b.score(r.id, 0);
        say(&format!("A 半 {}：通過 {p}/{n}，平均 {s:.0} 秒", r.describe()));
    }
    // 挑戰者：A 半通過最多；一樣多選平均秒數少的；再一樣選編號小的
    let pick = RECIPES
        .iter()
        .min_by(|x, y| {
            let (px, _, sx) = b.score(x.id, 0);
            let (py, _, sy) = b.score(y.id, 0);
            py.cmp(&px).then(sx.total_cmp(&sy)).then(x.id.cmp(&y.id))
        })
        .map(|r| r.id)
        .unwrap_or(1);
    b.pick = Some(pick);
    save_bench(dir, &b)?;
    say(&format!("A 半挑出：{}", recipe(pick).map(|r| r.describe()).unwrap_or_default()));
    let base = RECIPES[0];
    let champ = recipe(pick).unwrap_or(base);
    go(&mut b, &champ, &b_idx, &mut say)?;
    if champ.id != base.id {
        go(&mut b, &base, &b_idx, &mut say)?;
    }
    let passes = |id: u8| -> Vec<bool> { b_idx.iter().map(|&i| b.row(id, TASKS[i].id).is_some_and(|r| r.pass)).collect() };
    let (cp, bp) = (passes(champ.id), passes(base.id));
    let (champ_pass, base_pass) = (cp.iter().filter(|x| **x).count(), bp.iter().filter(|x| **x).count());
    let gate = if champ.id == base.id {
        Gate { champion: base.id, n: b_idx.len(), champ_pass, base_pass, t: None, passed: false, adopted: base.id }
    } else {
        let t = paired_t(&cp, &bp);
        let passed = champ_pass > base_pass && t.is_some_and(|t| t >= 2.0);
        Gate { champion: champ.id, n: b_idx.len(), champ_pass, base_pass, t, passed, adopted: if passed { champ.id } else { base.id } }
    };
    say(&format!(
        "B 半：挑戰者（配方 {}）通過 {}/{}、基準 {}/{}，t = {}；{}，大腦用配方 {}",
        gate.champion,
        gate.champ_pass,
        gate.n,
        gate.base_pass,
        gate.n,
        gate.t.map_or("—".to_string(), |t| format!("{t:.2}")),
        if gate.passed { "過關" } else if gate.champion == base.id { "挑戰者就是基準" } else { "沒過關" },
        gate.adopted
    ));
    b.gate = Some(gate);
    b.finished = now();
    save_bench(dir, &b)?;
    ollama.stop();
    Ok(b)
}

// ───────────── 網頁版：大腦回答使用者 ─────────────

/// 網頁版自己開的本機模型和最後一次用的時間；10 分鐘沒用就關掉，把記憶體還回去
static LIVE: Mutex<Option<(Ollama, Instant)>> = Mutex::new(None);
/// 一次只寫一段（CPU 只夠一個模型在寫）
static BUSY: Mutex<()> = Mutex::new(());
/// 只有 Rust 官方文件的小書庫（第一次用才載入）
static DOCS: Mutex<Option<(PathBuf, Arc<Docs>)>> = Mutex::new(None);
const IDLE_STOP: Duration = Duration::from_secs(600);
/// 大腦寫程式的紀錄（資料目錄裡，最多 500 行）
pub const LOG_FILE: &str = "coder_log.jsonl";

/// 大腦寫的程式（網頁版的「寫程式」回答）
#[derive(Debug, Clone, Default, Serialize)]
pub struct Answer {
    pub code: String,
    /// 在沙盒裡編譯過了沒有（只編譯、沒有執行）
    pub compiles: bool,
    pub errors: String,
    pub fixes: usize,
    pub secs: f64,
    pub refs: Vec<DocRef>,
    pub recipe: String,
    /// 考試 B 半的通過率和題數
    pub rate: f64,
    pub n: usize,
    pub note: String,
    /// 這次用的本機模型
    pub model: String,
}

/// 寫程式的功能開了沒有：考完試、有上線的配方才開。回傳（配方、B 半通過率、B 半題數）。
/// 用哪個模型照 [`big_passed`]：8b 過了就是 8b 的紀錄，不然是 3b 的
pub fn status(dir: &Path) -> Option<(Recipe, f64, usize)> {
    if let Some(big) = big_passed(dir) {
        return Some((big.recipe, big.rate, big.n));
    }
    small_status(dir)
}

fn small_status(dir: &Path) -> Option<(Recipe, f64, usize)> {
    let b = load_bench(dir)?;
    let (r, rate) = b.adopted()?;
    Some((r, rate, b.gate.as_ref().map_or(0, |g| g.n)))
}

/// 8b 考過了第 5 條的考試條件（docs/preregistration/rust_writer.md「qwen3:8b」）
#[derive(Debug, Clone, Copy)]
pub struct BigPassed {
    pub recipe: Recipe,
    pub rate: f64,
    pub n: usize,
    /// B 半通過的題數：8b 上線的配方、3b 上線的配方
    pub pass_big: usize,
    pub pass_small: usize,
    /// 逐題比（通過 1、沒過 0）的 t
    pub t: f64,
}

/// 大腦寫程式改用 8b 的考試條件（第 5 條第一點）：8b 考完了、它上線的配方在 B 半通過的題數比 3b 上線的配方多，
/// 而且同一份 B 半一題一題比 t ≥ 2。記憶體的條件（第二點）在開模型的時候看（[`live_model`]）
pub fn big_passed(dir: &Path) -> Option<BigPassed> {
    let small = load_bench(dir)?;
    let big = load_bench_for(dir, BIG_MODEL)?;
    if small.finished.is_empty() || big.finished.is_empty() {
        return None;
    }
    let (gs, gb) = (small.gate.as_ref()?, big.gate.as_ref()?);
    let rows = |b: &Bench, recipe: u8| -> BTreeMap<String, bool> {
        b.rows.iter().filter(|r| r.recipe == recipe && r.half == 1).map(|r| (r.task.clone(), r.pass)).collect()
    };
    let (xs, xb) = (rows(&small, gs.adopted), rows(&big, gb.adopted));
    let tasks: Vec<&String> = xb.keys().filter(|k| xs.contains_key(*k)).collect();
    let b: Vec<bool> = tasks.iter().map(|k| xb[*k]).collect();
    let s: Vec<bool> = tasks.iter().map(|k| xs[*k]).collect();
    let t = paired_t(&b, &s)?;
    let (pass_big, pass_small) = (b.iter().filter(|x| **x).count(), s.iter().filter(|x| **x).count());
    if pass_big <= pass_small || t < 2.0 {
        return None;
    }
    let (recipe, rate) = big.adopted()?;
    Some(BigPassed { recipe, rate, n: gb.n, pass_big, pass_small, t })
}

/// 本機模型現在載入了哪些（名稱、佔的記憶體 MB）；Ollama 沒開是空的
fn loaded_models() -> Vec<(String, u64)> {
    let Ok(t) = http("GET", "/api/ps", None, Duration::from_secs(3)) else { return Vec::new() };
    let Ok(v) = serde_json::from_str::<Value>(&t) else { return Vec::new() };
    v["models"]
        .as_array()
        .map(|a| a.iter().filter_map(|m| Some((m["name"].as_str()?.to_string(), m["size"].as_u64()? / 1_048_576))).collect())
        .unwrap_or_default()
}

/// 這次寫程式用哪個模型：(模型, 配方, B 半通過率, B 半題數, 開模型前要的可用記憶體 MB, 說明)。
/// 8b 過了考試條件、而且開得了（已經載入，或可用記憶體加上現在載入的模型 ≥ [`BIG_NEED_MB`]）就用 8b；
/// 不然照舊用 3b（記憶體不夠時在說明裡寫清楚）
pub fn live_model(dir: &Path) -> Option<(&'static str, Recipe, f64, usize, u64, String)> {
    let small = small_status(dir);
    let Some(big) = big_passed(dir) else {
        let (r, rate, n) = small?;
        return Some((MODEL, r, rate, n, NEED_MB, String::new()));
    };
    let loaded = loaded_models();
    let avail = mem_available_mb();
    let freed: u64 = loaded.iter().map(|x| x.1).sum();
    if loaded.iter().any(|(m, _)| m == BIG_MODEL) || avail + freed >= BIG_NEED_MB {
        return Some((BIG_MODEL, big.recipe, big.rate, big.n, BIG_NEED_MB, String::new()));
    }
    let (r, rate, n) = small?;
    let why = format!("這次可用記憶體只有 {avail} MB，開不了大模型（{BIG_MODEL} 要 {BIG_NEED_MB} MB），改用小模型 {MODEL}。");
    Some((MODEL, r, rate, n, NEED_MB, why))
}

/// 大腦用上線的配方寫一段程式（沒有骨架、沒有測試），在沙盒裡編譯檢查（不執行）
pub fn answer(dir: &Path, q: &str) -> Result<Answer> {
    let q = q.trim();
    if q.is_empty() {
        bail!("要寫什麼？例如「用 Rust 寫一個函式，把字串反轉」");
    }
    let Ok(_busy) = BUSY.try_lock() else {
        bail!("大腦正在寫另一段程式，請等它寫完再問");
    };
    let Some((model, r, rate, n, need_mb, why)) = live_model(dir) else {
        bail!("寫程式的功能考完試才開（事先登記在 docs/preregistration/rust_writer.md）");
    };
    let tools = Tools::find()?;
    {
        let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
        if Ollama::up() {
            if let Some((_, t)) = live.as_mut() {
                *t = Instant::now();
            }
        } else {
            *live = None;
            *live = Some((Ollama::ensure(need_mb)?, Instant::now()));
            start_reaper();
        }
    }
    let docs = docs_for(dir);
    let w = write(&tools, &docs, model, &r, q, None, Duration::from_secs(TASK_SECS));
    if let Some((_, t)) = LIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        *t = Instant::now();
    }
    let w = w?;
    log_answer(dir, q, &w);
    let pct = rate * 100.0;
    let note = if rate < 0.5 {
        format!("{why}用 {model} 寫的，常寫錯，只當參考：考試的 B 半 {n} 題只通過 {pct:.0}%。只在沙盒裡編譯過、沒有執行；用之前請自己看過、測過。")
    } else {
        format!("{why}用 {model} 寫的：考試的 B 半 {n} 題通過 {pct:.0}%。只在沙盒裡編譯過、沒有執行；用之前請自己看過、測過。")
    };
    Ok(Answer { code: w.code, compiles: w.compiles, errors: w.errors, fixes: w.fixes, secs: w.secs, refs: w.refs, recipe: r.describe(), rate, n, note, model: model.into() })
}

fn docs_for(dir: &Path) -> Arc<Docs> {
    let mut g = DOCS.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((d, docs)) = g.as_ref()
        && d == dir
    {
        return docs.clone();
    }
    let docs = Arc::new(Docs::load(dir));
    *g = Some((dir.to_path_buf(), docs.clone()));
    docs
}

/// 每 30 秒看一次：網頁版自己開的本機模型 10 分鐘沒用、也沒有在寫，就關掉
fn start_reaper() {
    static STARTED: Once = Once::new();
    STARTED.call_once(|| {
        std::thread::spawn(|| {
            loop {
                std::thread::sleep(Duration::from_secs(30));
                let mut live = LIVE.lock().unwrap_or_else(|e| e.into_inner());
                if live.as_ref().is_some_and(|(_, t)| t.elapsed() >= IDLE_STOP) && BUSY.try_lock().is_ok() {
                    *live = None;
                }
            }
        });
    });
}

/// 記一行（問題、編譯過沒有、改了幾次、秒數），不記程式碼；最多留 500 行
fn log_answer(dir: &Path, q: &str, w: &Written) {
    let p = dir.join(LOG_FILE);
    let line = json!({"at": now(), "q": clip(q, 200), "compiles": w.compiles, "fixes": w.fixes, "secs": (w.secs * 10.0).round() / 10.0, "chars": w.code.chars().count()}).to_string();
    let mut lines: Vec<String> = fs::read_to_string(&p).unwrap_or_default().lines().map(str::to_string).collect();
    lines.push(line);
    let skip = lines.len().saturating_sub(500);
    let _ = fs::write(&p, lines[skip..].join("\n") + "\n");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writing_is_off_until_the_bench_has_a_result() {
        let dir = std::env::temp_dir().join(format!("fincial-coder-status-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        assert!(status(&dir).is_none(), "沒考過：不開");
        assert!(answer(&dir, "寫一個函式").unwrap_err().to_string().contains("考完試才開"));
        let mut b = Bench { why: "t".into(), ..Default::default() };
        save_bench(&dir, &b).unwrap();
        assert!(status(&dir).is_none(), "還沒考完：不開");
        b.rows = (0..4).map(|i| Row { recipe: 1, task: format!("t{i}"), half: 1, pass: i < 3, ..Default::default() }).collect();
        b.gate = Some(Gate { champion: 1, n: 4, champ_pass: 3, base_pass: 3, t: None, passed: false, adopted: 1 });
        b.finished = "x".into();
        save_bench(&dir, &b).unwrap();
        let (r, rate, n) = status(&dir).unwrap();
        assert_eq!((r.id, rate, n), (1, 0.75, 4));
        // 別的模型（2026-12-15 qwen3:8b）的紀錄另外存：大腦上線用的不變
        let big = Bench { why: "8b".into(), model: BIG_MODEL.into(), gate: Some(Gate { adopted: 6, ..b.gate.clone().unwrap() }), finished: "x".into(), ..b.clone() };
        save_bench(&dir, &big).unwrap();
        assert!(dir.join("coder_bench_qwen3-8b.json").exists());
        assert_eq!(status(&dir).map(|(r, _, _)| r.id), Some(1), "大腦照舊用 3b 的結果");
        assert_eq!(load_bench_for(&dir, BIG_MODEL).map(|x| x.why), Some("8b".to_string()));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn code_is_taken_from_the_first_rust_block() {
        assert_eq!(extract_code("說明\n```rust\nfn a() {}\n```\n還有\n```rust\nfn b() {}\n```"), "fn a() {}");
        assert_eq!(extract_code("```toml\n[x]\n```\n```\nfn c() {}\n```"), "fn c() {}");
        assert_eq!(extract_code("```rs\nfn d() {}"), "fn d() {}", "沒有結尾的 ``` 也拿得到");
        assert_eq!(extract_code("  fn e() {}  "), "fn e() {}");
    }

    #[test]
    fn own_test_modules_are_removed_but_nothing_else() {
        let code = "pub fn a() -> i32 { 1 }\n#[cfg(test)]\nmod tests {\n    use super::*;\n    #[test]\n    fn t() { assert_eq!(a(), 2); { } }\n}\n#[cfg(test)]\nfn helper() {}\npub fn b() {}";
        let s = strip_test_modules(code);
        assert!(!s.contains("mod tests") && !s.contains("assert_eq"), "{s}");
        assert!(s.contains("pub fn a()") && s.contains("fn helper()") && s.contains("pub fn b()"), "{s}");
        assert_eq!(strip_test_modules("#[cfg(test)]\nmod m;\npub fn x() {}"), "#[cfg(test)]\nmod m;\npub fn x() {}");
    }

    #[test]
    fn error_codes_are_listed_once_in_order() {
        let e = "error[E0382]: borrow of moved value\n...\nerror[E0308]: mismatched types\nerror[E0382]: again\nerror: aborting";
        assert_eq!(error_codes(e), vec!["E0382", "E0308"]);
        assert!(error_codes("error: linker `cc` not found").is_empty());
    }

    #[test]
    fn hidden_tests_wrap_the_code() {
        let s = with_tests("pub fn f() {}", "#[test] fn t() { f(); }");
        assert!(s.starts_with("pub fn f() {}") && s.contains("mod fincial_hidden") && s.contains("use super::*;") && s.contains("fn close("));
    }

    #[test]
    fn big_model_only_after_it_beats_the_small_one() {
        let dir = std::env::temp_dir().join(format!("fincial_big_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let bench = |model: &str, passes: &[bool]| Bench {
            why: "t".into(),
            model: model.into(),
            finished: "x".into(),
            rows: passes.iter().enumerate().map(|(i, p)| Row { recipe: 1, task: format!("t{i}"), half: 1, pass: *p, ..Default::default() }).collect(),
            gate: Some(Gate { champion: 1, n: passes.len(), adopted: 1, ..Default::default() }),
            ..Default::default()
        };
        let small: Vec<bool> = (0..24).map(|i| i < 4).collect();
        save_bench(&dir, &bench(MODEL, &small)).unwrap();
        assert!(big_passed(&dir).is_none(), "8b 還沒考");
        // 8b 多過 2 題：t 不到 2，不換
        let close: Vec<bool> = (0..24).map(|i| i < 6).collect();
        save_bench(&dir, &bench(BIG_MODEL, &close)).unwrap();
        assert!(big_passed(&dir).is_none());
        // 8b 多過 11 題、沒有一題比 3b 差：換（2026-12-18 的考試就是這樣：15／24 對 4／24）
        let big: Vec<bool> = (0..24).map(|i| i < 15).collect();
        save_bench(&dir, &bench(BIG_MODEL, &big)).unwrap();
        let b = big_passed(&dir).expect("過了");
        assert_eq!((b.pass_big, b.pass_small, b.n), (15, 4, 24));
        assert!(b.t >= 2.0);
        assert_eq!(status(&dir).map(|x| x.2), Some(24));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn paired_t_and_recipes() {
        let a = [true, true, false, true];
        let b = [false, true, false, false];
        let t = paired_t(&a, &b).unwrap();
        // 差 = [1, 0, 0, 1]：平均 0.5、標準差 0.577、標準誤 0.289 → t = 1.73
        assert!((t - 1.732).abs() < 0.01, "{t}");
        assert_eq!(paired_t(&a, &a), Some(0.0));
        assert_eq!(paired_t(&[true, true], &[false, false]), Some(1e9));
        assert_eq!(paired_t(&[true], &[false]), None);
        assert_eq!(RECIPES.len(), 6);
        assert_eq!(RECIPES[0], Recipe { id: 1, ctx: 0, fix: 0, errdoc: false }, "第 1 個是基準");
        assert_eq!(recipe(6).map(|r| (r.ctx, r.fix, r.errdoc)), Some((4, 3, true)));
        assert!(recipe(6).unwrap().describe().contains("參考 4 段文件"));
    }

    #[test]
    fn chunked_bodies_are_joined_byte_exact() {
        let body = "台積電".as_bytes();
        let mut raw = format!("{:x}\r\n", 4).into_bytes();
        raw.extend_from_slice(&body[..4]);
        raw.extend_from_slice(format!("\r\n{:x}\r\n", body.len() - 4).as_bytes());
        raw.extend_from_slice(&body[4..]);
        raw.extend_from_slice(b"\r\n0\r\n\r\n");
        assert_eq!(dechunk(&raw), body, "切在中文字中間也接得回來");
    }

    #[test]
    fn clip_counts_chars() {
        assert_eq!(clip("台積電", 2), "台積…");
        assert_eq!(clip(" ab ", 5), "ab");
    }
}

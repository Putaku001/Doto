//! Structured technical file logger (`logs/doto_v35.log`).
//!
//! Keeps PowerShell / Windows Terminal clean during live dashboard rendering:
//! detailed diagnostic lines are appended to `logs/doto_v35.log` and only echoed
//! to stderr when `--verbose` is explicitly enabled.

use chrono::Utc;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

static VERBOSE_ENABLED: AtomicBool = AtomicBool::new(false);
static LOG_PATH: OnceLock<Mutex<PathBuf>> = OnceLock::new();
static LOG_WRITE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

pub const DEFAULT_LOG_PATH: &str = "logs/doto_v35.log";

// A UI session owns its own lab journal. Do not redirect the global logger of
// concurrent production jobs, or append any UI diagnostics to their log.
thread_local! {
    static LAB_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) struct LabScope(bool, std::marker::PhantomData<std::rc::Rc<()>>);

pub(crate) fn lab_scope() -> LabScope {
    LabScope(LAB_ONLY.replace(true), std::marker::PhantomData)
}

impl Drop for LabScope {
    fn drop(&mut self) {
        LAB_ONLY.set(self.0);
    }
}

pub fn set_verbose(enabled: bool) {
    VERBOSE_ENABLED.store(enabled, Ordering::SeqCst);
}

pub fn is_verbose() -> bool {
    VERBOSE_ENABLED.load(Ordering::SeqCst)
}

pub fn set_log_path(path: impl AsRef<Path>) {
    let lock = LOG_PATH.get_or_init(|| Mutex::new(PathBuf::from(DEFAULT_LOG_PATH)));
    if let Ok(mut guard) = lock.lock() {
        *guard = path.as_ref().to_path_buf();
    }
}

pub fn current_log_path() -> PathBuf {
    let lock = LOG_PATH.get_or_init(|| Mutex::new(PathBuf::from(DEFAULT_LOG_PATH)));
    lock.lock()
        .map(|g| g.clone())
        .unwrap_or_else(|_| PathBuf::from(DEFAULT_LOG_PATH))
}

pub fn log_info(component: &str, message: &str) {
    write_record("INFO", component, message);
}

pub fn log_warn(component: &str, message: &str) {
    write_record("WARN", component, message);
}

pub fn log_error(component: &str, message: &str) {
    write_record("ERROR", component, message);
}

fn write_record(level: &str, component: &str, message: &str) {
    if LAB_ONLY.get() {
        if is_verbose() {
            eprintln!("[{level}] [{component}] {message}");
        }
        return;
    }
    let path = current_log_path();
    let ts = Utc::now().format("%Y-%m-%dT%H:%M:%S%.3fZ");
    let line = format!("[{ts}] [{level}] [{component}] {message}\n");

    let write_lock = LOG_WRITE_LOCK.get_or_init(|| Mutex::new(()));
    if let Ok(_guard) = write_lock.lock() {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(&path) {
            let _ = file.write_all(line.as_bytes());
        }
    }

    if is_verbose() {
        eprint!("{line}");
    }
}

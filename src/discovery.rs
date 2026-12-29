use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiscoveredModels {
    pub downloads_dir: PathBuf,
    pub main_model: PathBuf,
    pub main_model_bytes: u64,
    pub mmproj_model: PathBuf,
    pub mmproj_bytes: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum YtDlpCommand {
    Binary(PathBuf),
    PythonModule(PathBuf),
}

impl YtDlpCommand {
    pub fn build_command(&self) -> Command {
        match self {
            Self::Binary(path) => Command::new(path),
            Self::PythonModule(py) => {
                let mut cmd = Command::new(py);
                cmd.arg("-m").arg("yt_dlp");
                cmd
            }
        }
    }

    pub fn display_name(&self) -> String {
        match self {
            Self::Binary(p) => p.display().to_string(),
            Self::PythonModule(p) => format!("{} -m yt_dlp", p.display()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct EnvironmentDiscovery {
    pub models: Result<DiscoveredModels, String>,
    pub blender_exe: Option<PathBuf>,
    pub llama_server_exe: Option<PathBuf>,
    pub yt_dlp: Option<YtDlpCommand>,
    pub ffmpeg_exe: Option<PathBuf>,
}

pub fn default_downloads_dir() -> PathBuf {
    if let Some(profile) = env::var_os("USERPROFILE") {
        return PathBuf::from(profile).join("Downloads");
    }
    if let Some(home) = env::var_os("HOME") {
        return PathBuf::from(home).join("Downloads");
    }
    PathBuf::from("Downloads")
}

pub fn discover_models() -> Result<DiscoveredModels, String> {
    let downloads = default_downloads_dir();
    let model_override = env::var_os("DOTO_MODEL_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let mmproj_override = env::var_os("DOTO_MMPROJ_PATH")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    discover_models_in_dir(
        &downloads,
        model_override.as_deref(),
        mmproj_override.as_deref(),
    )
}

pub fn discover_models_in_dir(
    downloads_dir: &Path,
    model_override: Option<&Path>,
    mmproj_override: Option<&Path>,
) -> Result<DiscoveredModels, String> {
    let mut gguf_files: Vec<(PathBuf, String, u64)> = Vec::new();
    if downloads_dir.is_dir() {
        let entries = fs::read_dir(downloads_dir).map_err(|e| {
            format!(
                "No se pudo leer la carpeta de descargas '{}': {e}",
                downloads_dir.display()
            )
        })?;
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let lower = name.to_ascii_lowercase();
            if lower.ends_with(".gguf") {
                let len = entry.metadata().map(|m| m.len()).unwrap_or(0);
                gguf_files.push((path, lower, len));
            }
        }
    }

    let (main_model, main_model_bytes) = if let Some(custom) = model_override {
        if !custom.is_file() {
            return Err(format!(
                "DOTO_MODEL_PATH apunta a un archivo inexistente: '{}'",
                custom.display()
            ));
        }
        let len = fs::metadata(custom).map(|m| m.len()).unwrap_or(0);
        (custom.to_path_buf(), len)
    } else {
        let candidates: Vec<&(PathBuf, String, u64)> = gguf_files
            .iter()
            .filter(|(_, lower, _)| !lower.contains("mmproj"))
            .collect();

        // Prefer Qwen3.5*4B* if present, otherwise largest non-mmproj GGUF.
        let preferred = candidates
            .iter()
            .filter(|(_, lower, _)| {
                (lower.contains("qwen3.5") || lower.contains("qwen3_5") || lower.contains("qwen"))
                    && lower.contains("4b")
            })
            .max_by_key(|(_, _, len)| *len)
            .copied()
            .or_else(|| candidates.iter().max_by_key(|(_, _, len)| *len).copied());

        match preferred {
            Some((path, _, len)) => (path.clone(), *len),
            None => {
                return Err(format!(
                    "No se encontro el modelo principal GGUF en '{}'. Patron buscado: '*Qwen3.5*4B*.gguf' o cualquier '*.gguf' sin 'mmproj' en el nombre (tambien puedes definir DOTO_MODEL_PATH).",
                    downloads_dir.display()
                ));
            }
        }
    };

    let (mmproj_model, mmproj_bytes) = if let Some(custom) = mmproj_override {
        if !custom.is_file() {
            return Err(format!(
                "DOTO_MMPROJ_PATH apunta a un archivo inexistente: '{}'",
                custom.display()
            ));
        }
        let len = fs::metadata(custom).map(|m| m.len()).unwrap_or(0);
        (custom.to_path_buf(), len)
    } else {
        let preferred = gguf_files
            .iter()
            .filter(|(_, lower, _)| lower.contains("mmproj"))
            .max_by_key(|(_, _, len)| *len);

        match preferred {
            Some((path, _, len)) => (path.clone(), *len),
            None => {
                return Err(format!(
                    "No se encontro el proyector de vision GGUF en '{}'. Patron buscado: '*mmproj*.gguf' (~600-700 MB; tambien puedes definir DOTO_MMPROJ_PATH).",
                    downloads_dir.display()
                ));
            }
        }
    };

    Ok(DiscoveredModels {
        downloads_dir: downloads_dir.to_path_buf(),
        main_model,
        main_model_bytes,
        mmproj_model,
        mmproj_bytes,
    })
}

pub fn discover_blender() -> Option<PathBuf> {
    for var in ["BLENDER_PATH", "DOTO_BLENDER_PATH", "DOTO_BLENDER"] {
        if let Some(val) = env::var_os(var) {
            let p = PathBuf::from(val);
            if p.is_file() {
                return Some(p);
            }
        }
    }

    if let Some(from_dotenv) = discover_blender_in_dotenv(Path::new(".env")) {
        return Some(from_dotenv);
    }

    let foundation = Path::new(r"C:\Program Files\Blender Foundation");
    if let Some(found) = discover_blender_in_root(foundation) {
        return Some(found);
    }

    find_in_path("blender.exe").or_else(|| find_in_path("blender"))
}

pub fn discover_blender_in_dotenv(env_file: &Path) -> Option<PathBuf> {
    let raw = fs::read_to_string(env_file).ok()?;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let Some((k, v)) = trimmed.split_once('=') else {
            continue;
        };
        let key = k.trim();
        if matches!(key, "BLENDER_PATH" | "DOTO_BLENDER_PATH" | "DOTO_BLENDER") {
            let cleaned = v.trim().trim_matches('"').trim_matches('\'');
            let p = PathBuf::from(cleaned);
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

pub fn discover_blender_in_root(root: &Path) -> Option<PathBuf> {
    let entries = fs::read_dir(root).ok()?;
    let mut candidates: Vec<(Vec<u32>, String, PathBuf)> = Vec::new();
    for entry in entries.flatten() {
        let dir = entry.path();
        if !dir.is_dir() {
            continue;
        }
        let exe = dir.join("blender.exe");
        if exe.is_file() {
            let folder_name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or_default()
                .to_string();
            let version_key = parse_version_numbers(&folder_name);
            candidates.push((version_key, folder_name, exe));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    candidates.pop().map(|(_, _, path)| path)
}

fn parse_version_numbers(name: &str) -> Vec<u32> {
    let mut nums = Vec::new();
    let mut cur = String::new();
    for ch in name.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            if let Ok(v) = cur.parse::<u32>() {
                nums.push(v);
            }
            cur.clear();
        }
    }
    if !cur.is_empty() {
        if let Ok(v) = cur.parse::<u32>() {
            nums.push(v);
        }
    }
    nums
}

pub fn find_in_path(binary: &str) -> Option<PathBuf> {
    let path_var = env::var_os("PATH")?;
    for dir in env::split_paths(&path_var) {
        let candidate = dir.join(binary);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

pub fn discover_yt_dlp() -> Option<YtDlpCommand> {
    let runtime_bin = PathBuf::from("runtime").join("bin").join("yt-dlp.exe");
    if runtime_bin.is_file() {
        return Some(YtDlpCommand::Binary(runtime_bin));
    }
    if let Some(bin) = find_in_path("yt-dlp.exe").or_else(|| find_in_path("yt-dlp")) {
        return Some(YtDlpCommand::Binary(bin));
    }
    // Check python -m yt_dlp fallback
    for py_name in ["python.exe", "python", "py.exe"] {
        if let Some(py) = find_in_path(py_name) {
            let ok = Command::new(&py)
                .args(["-m", "yt_dlp", "--version"])
                .output()
                .map(|o| o.status.success())
                .unwrap_or(false);
            if ok {
                return Some(YtDlpCommand::PythonModule(py));
            }
        }
    }
    None
}

pub fn discover_environment() -> EnvironmentDiscovery {
    EnvironmentDiscovery {
        models: discover_models(),
        blender_exe: discover_blender(),
        llama_server_exe: find_in_path("llama-server.exe")
            .or_else(|| find_in_path("llama-server")),
        yt_dlp: discover_yt_dlp(),
        ffmpeg_exe: find_in_path("ffmpeg.exe").or_else(|| find_in_path("ffmpeg")),
    }
}

pub fn format_bytes_human(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    let b = bytes as f64;
    if b >= GIB {
        format!("{:.2} GB", b / GIB)
    } else {
        format!("{:.1} MB", b / MIB)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!("doto_disc_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn auto_detects_main_qwen_gguf_and_mmproj() {
        let dir = unique_temp_dir("models");
        let small_other = dir.join("tiny-model.gguf");
        let qwen = dir.join("Qwen3.5-4B-Q4_K_M.gguf");
        let mmproj = dir.join("mmproj-BF16.gguf");
        let bigger_other = dir.join("another-7b.gguf");

        fs::write(&small_other, vec![0u8; 64]).unwrap();
        fs::write(&qwen, vec![0u8; 256]).unwrap();
        fs::write(&bigger_other, vec![0u8; 512]).unwrap();
        fs::write(&mmproj, vec![0u8; 128]).unwrap();

        let found = discover_models_in_dir(&dir, None, None).unwrap();
        assert_eq!(found.main_model, qwen);
        assert_eq!(found.mmproj_model, mmproj);
        assert_eq!(found.main_model_bytes, 256);
        assert_eq!(found.mmproj_bytes, 128);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn falls_back_to_largest_non_mmproj_gguf() {
        let dir = unique_temp_dir("largest");
        let a = dir.join("alpha.gguf");
        let b = dir.join("beta.gguf");
        let mmproj = dir.join("vision-mmproj-f16.gguf");

        fs::write(&a, vec![0u8; 100]).unwrap();
        fs::write(&b, vec![0u8; 500]).unwrap();
        fs::write(&mmproj, vec![0u8; 900]).unwrap();

        let found = discover_models_in_dir(&dir, None, None).unwrap();
        assert_eq!(found.main_model, b);
        assert_eq!(found.mmproj_model, mmproj);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn clear_error_when_mmproj_or_main_missing() {
        let dir = unique_temp_dir("missing");
        let only_main = dir.join("Qwen3.5-4B-Q4_K_M.gguf");
        fs::write(&only_main, vec![0u8; 128]).unwrap();

        let err = discover_models_in_dir(&dir, None, None).unwrap_err();
        assert!(err.contains("*mmproj*.gguf"), "err was: {err}");
        assert!(err.contains(&dir.display().to_string()), "err was: {err}");

        let _ = fs::remove_file(&only_main);
        let err_main = discover_models_in_dir(&dir, None, None).unwrap_err();
        assert!(err_main.contains("Qwen3.5"), "err was: {err_main}");
        assert!(err_main.contains(&dir.display().to_string()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn selects_newest_blender_version_folder() {
        let dir = unique_temp_dir("blender");
        for ver in ["Blender 3.6", "Blender 4.2", "Blender 5.3", "Blender 4.10"] {
            let sub = dir.join(ver);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("blender.exe"), b"fake").unwrap();
        }
        let chosen = discover_blender_in_root(&dir).unwrap();
        assert!(chosen.to_string_lossy().contains("Blender 5.3"));
        let _ = fs::remove_dir_all(&dir);
    }
}

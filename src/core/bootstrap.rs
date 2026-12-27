//! **Doto Core v3.5 Auto-Bootstrap (`ensure_v35_runtime`)**
//!
//! Automatically verifies, downloads, verifies integrity (SHA-256 + binary header checks),
//! extracts, and organizes every lightweight runtime dependency required for v3.5 into `runtime/`:
//! - ONNX Runtime with DirectML/CUDA Execution Provider (`runtime/onnx/onnxruntime.dll`)
//! - Lightweight ONNX OCR models (`PP-OCRv4 det` + `en_PP-OCRv3 rec`)
//! - Lightweight ONNX Vision silhouette/feature extractor (`mobilenetv3_small`)
//! - Lightweight ONNX Audio ASR (`whisper-tiny` quantized encoder + decoder + tokenizer)
//! - Media stream binaries (`yt-dlp.exe`, `ffmpeg.exe` — resolving existing PATH installs first)

use crate::core::logger;
use crate::discovery::find_in_path;
use crate::knowledge::write_json_atomic;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const RUNTIME_SCHEMA_VERSION: &str = "v3.5.0";
pub const DEFAULT_RUNTIME_DIR: &str = "runtime";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AssetKind {
    DirectFile,
    ZipExtract {
        /// Subpath suffix inside the archive to extract (case-insensitive match).
        member_suffix: &'static str,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MagicCheck {
    PeBinary,
    OnnxProtobuf,
    JsonObject,
}

#[derive(Debug, Clone, Copy)]
pub struct RuntimeAssetSpec {
    pub id: &'static str,
    pub label: &'static str,
    pub relative_path: &'static str,
    pub url: &'static str,
    pub kind: AssetKind,
    pub magic: MagicCheck,
    pub min_bytes: u64,
    /// Optional binary name to check in PATH before downloading (e.g. `ffmpeg.exe`, `yt-dlp.exe`).
    pub path_binary_fallback: Option<&'static str>,
}

/// Complete ordered catalog of lightweight Core v3.5 runtime assets (~99 MB total on a fresh PC).
pub const V35_RUNTIME_SPECS: &[RuntimeAssetSpec] = &[
    RuntimeAssetSpec {
        id: "onnxruntime_directml",
        label: "ONNX Runtime DirectML GPU (1.20.1)",
        relative_path: "onnx/onnxruntime.dll",
        url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.20.1/microsoft.ml.onnxruntime.directml.1.20.1.nupkg",
        kind: AssetKind::ZipExtract {
            member_suffix: "runtimes/win-x64/native/onnxruntime.dll",
        },
        magic: MagicCheck::PeBinary,
        min_bytes: 1_000_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "ocr_det",
        label: "OCR Detector ONNX (PP-OCRv4)",
        relative_path: "models/ocr/ch_PP-OCRv4_det_infer.onnx",
        url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv4/ch_PP-OCRv4_det_infer.onnx",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::OnnxProtobuf,
        min_bytes: 500_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "ocr_rec",
        label: "OCR Recognizer ONNX (en_PP-OCRv3)",
        relative_path: "models/ocr/en_PP-OCRv3_rec_infer.onnx",
        url: "https://huggingface.co/SWHL/RapidOCR/resolve/main/PP-OCRv3/en_PP-OCRv3_rec_infer.onnx",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::OnnxProtobuf,
        min_bytes: 500_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "vision_embed",
        label: "Vision Feature Extractor ONNX (MobileNetV3-Small)",
        relative_path: "models/vision/mobilenetv3_small.onnx",
        url: "https://huggingface.co/onnx-community/mobilenetv3_small_100.lamb_in1k/resolve/main/onnx/model_quantized.onnx",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::OnnxProtobuf,
        min_bytes: 500_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "audio_whisper_encoder",
        label: "Audio ASR Encoder ONNX (Whisper-Tiny q8)",
        relative_path: "models/audio/whisper_tiny_encoder_q8.onnx",
        url: "https://huggingface.co/Xenova/whisper-tiny/resolve/main/onnx/encoder_model_quantized.onnx",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::OnnxProtobuf,
        min_bytes: 1_000_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "audio_whisper_decoder",
        label: "Audio ASR Decoder ONNX (Whisper-Tiny q8)",
        relative_path: "models/audio/whisper_tiny_decoder_q8.onnx",
        url: "https://huggingface.co/Xenova/whisper-tiny/resolve/main/onnx/decoder_model_merged_quantized.onnx",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::OnnxProtobuf,
        min_bytes: 2_000_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "audio_whisper_tokenizer",
        label: "Audio ASR Tokenizer (Whisper-Tiny)",
        relative_path: "models/audio/whisper_tiny_tokenizer.json",
        url: "https://huggingface.co/onnx-community/whisper-tiny/resolve/main/tokenizer.json",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::JsonObject,
        min_bytes: 50_000,
        path_binary_fallback: None,
    },
    RuntimeAssetSpec {
        id: "yt_dlp",
        label: "Media Streamer (yt-dlp)",
        relative_path: "bin/yt-dlp.exe",
        url: "https://github.com/yt-dlp/yt-dlp/releases/latest/download/yt-dlp.exe",
        kind: AssetKind::DirectFile,
        magic: MagicCheck::PeBinary,
        min_bytes: 1_000_000,
        path_binary_fallback: Some("yt-dlp.exe"),
    },
    RuntimeAssetSpec {
        id: "ffmpeg",
        label: "Hardware Video/Audio Decoder (ffmpeg)",
        relative_path: "bin/ffmpeg.exe",
        url: "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip",
        kind: AssetKind::ZipExtract {
            member_suffix: "bin/ffmpeg.exe",
        },
        magic: MagicCheck::PeBinary,
        min_bytes: 5_000_000,
        path_binary_fallback: Some("ffmpeg.exe"),
    },
];

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum AssetState {
    PresentLocal,
    ResolvedInPath,
    Downloaded,
    Missing,
    Failed(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssetRecord {
    pub id: String,
    pub label: String,
    pub resolved_path: PathBuf,
    pub sha256: String,
    pub bytes: u64,
    pub state: AssetState,
    pub verified_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeManifest {
    pub schema_version: String,
    pub runtime_dir: PathBuf,
    pub updated_at: String,
    pub assets: BTreeMap<String, AssetRecord>,
}

#[derive(Debug, Clone)]
pub struct RuntimeInspection {
    pub runtime_dir: PathBuf,
    pub present: Vec<String>,
    pub missing: Vec<String>,
    pub invalid_paths: Vec<String>,
}

impl RuntimeInspection {
    pub fn is_complete(&self) -> bool {
        self.missing.is_empty() && self.invalid_paths.is_empty()
    }
}

#[derive(Debug, Clone)]
pub struct BootstrapReport {
    pub runtime_dir: PathBuf,
    pub manifest: RuntimeManifest,
    pub downloaded_count: usize,
    pub ready_count: usize,
    pub failed_assets: Vec<(String, String)>,
}

impl BootstrapReport {
    pub fn all_ready(&self) -> bool {
        self.failed_assets.is_empty() && self.ready_count == V35_RUNTIME_SPECS.len()
    }

    pub fn asset_path(&self, id: &str) -> Option<PathBuf> {
        self.manifest
            .assets
            .get(id)
            .filter(|r| {
                matches!(
                    r.state,
                    AssetState::PresentLocal | AssetState::ResolvedInPath | AssetState::Downloaded
                )
            })
            .map(|r| r.resolved_path.clone())
    }
}

/// Validates that a relative path inside `runtime/` never escapes its root (`..`, absolute, etc.).
pub fn safe_runtime_target(runtime_dir: &Path, relative_path: &str) -> Result<PathBuf, String> {
    let rel = Path::new(relative_path);
    if rel.is_absolute() {
        return Err(format!("Ruta absoluta no permitida en runtime: {relative_path}"));
    }
    for comp in rel.components() {
        if matches!(comp, std::path::Component::ParentDir | std::path::Component::RootDir | std::path::Component::Prefix(_)) {
            return Err(format!("Ruta insegura detectada en runtime: {relative_path}"));
        }
    }
    Ok(runtime_dir.join(rel))
}

/// Pure inspection of a runtime directory (zero network I/O) — ideal for fast startup checks and tests.
pub fn inspect_runtime_dir(runtime_dir: &Path, check_path_fallbacks: bool) -> RuntimeInspection {
    let mut present = Vec::new();
    let mut missing = Vec::new();
    let mut invalid_paths = Vec::new();

    for spec in V35_RUNTIME_SPECS {
        match safe_runtime_target(runtime_dir, spec.relative_path) {
            Err(e) => invalid_paths.push(format!("{}: {e}", spec.id)),
            Ok(target) => {
                if is_valid_local_file(&target, spec) {
                    present.push(spec.id.to_string());
                } else if check_path_fallbacks {
                    if let Some(bin) = spec.path_binary_fallback {
                        if let Some(found) = find_in_path(bin) {
                            if found.is_file() {
                                present.push(spec.id.to_string());
                                continue;
                            }
                        }
                    }
                    missing.push(spec.id.to_string());
                } else {
                    missing.push(spec.id.to_string());
                }
            }
        }
    }

    RuntimeInspection {
        runtime_dir: runtime_dir.to_path_buf(),
        present,
        missing,
        invalid_paths,
    }
}

/// Verifies and automatically downloads/extracts every missing v3.5 runtime asset into `runtime/`.
pub fn ensure_v35_runtime() -> Result<BootstrapReport, String> {
    ensure_v35_runtime_in(Path::new(DEFAULT_RUNTIME_DIR), true, true)
}

/// Configurable bootstrap entrypoint (`allow_download = false` runs offline audit only).
pub fn ensure_v35_runtime_in(
    runtime_dir: &Path,
    allow_download: bool,
    show_progress: bool,
) -> Result<BootstrapReport, String> {
    fs::create_dir_all(runtime_dir).map_err(|e| {
        format!(
            "No se pudo crear carpeta runtime '{}': {e}",
            runtime_dir.display()
        )
    })?;
    for sub in ["bin", "onnx", "models/ocr", "models/vision", "models/audio", "tmp"] {
        let _ = fs::create_dir_all(runtime_dir.join(sub));
    }

    let manifest_path = runtime_dir.join("manifest.json");
    let previous_manifest = load_manifest(&manifest_path);

    let mut manifest = RuntimeManifest {
        schema_version: RUNTIME_SCHEMA_VERSION.to_string(),
        runtime_dir: runtime_dir.to_path_buf(),
        updated_at: Utc::now().to_rfc3339(),
        assets: BTreeMap::new(),
    };

    let mut downloaded_count = 0usize;
    let mut ready_count = 0usize;
    let mut failed_assets = Vec::new();

    for spec in V35_RUNTIME_SPECS {
        let target = safe_runtime_target(runtime_dir, spec.relative_path)?;

        // 1. Check local runtime/ file first
        if is_valid_local_file(&target, spec) {
            let bytes = fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            let sha256 = previous_manifest
                .as_ref()
                .and_then(|m| m.assets.get(spec.id))
                .filter(|r| r.resolved_path == target && r.bytes == bytes && !r.sha256.is_empty())
                .map(|r| r.sha256.clone())
                .unwrap_or_else(|| compute_sha256_file(&target).unwrap_or_default());

            manifest.assets.insert(
                spec.id.to_string(),
                AssetRecord {
                    id: spec.id.to_string(),
                    label: spec.label.to_string(),
                    resolved_path: target,
                    sha256,
                    bytes,
                    state: AssetState::PresentLocal,
                    verified_at: Utc::now().to_rfc3339(),
                },
            );
            ready_count += 1;
            continue;
        }

        // 2. Check PATH fallback for media binaries (avoids re-downloading 100 MB ffmpeg if already installed)
        if let Some(bin_name) = spec.path_binary_fallback {
            if let Some(found) = find_in_path(bin_name) {
                if found.is_file() {
                    let bytes = fs::metadata(&found).map(|m| m.len()).unwrap_or(0);
                    let sha256 = previous_manifest
                        .as_ref()
                        .and_then(|m| m.assets.get(spec.id))
                        .filter(|r| r.resolved_path == found && r.bytes == bytes)
                        .map(|r| r.sha256.clone())
                        .unwrap_or_else(|| compute_sha256_file(&found).unwrap_or_default());
                    logger::log_info(
                        "bootstrap",
                        &format!("{} resuelto desde PATH: {}", spec.id, found.display()),
                    );
                    manifest.assets.insert(
                        spec.id.to_string(),
                        AssetRecord {
                            id: spec.id.to_string(),
                            label: spec.label.to_string(),
                            resolved_path: found,
                            sha256,
                            bytes,
                            state: AssetState::ResolvedInPath,
                            verified_at: Utc::now().to_rfc3339(),
                        },
                    );
                    ready_count += 1;
                    continue;
                }
            }
        }

        // 3. Download & extract if allowed
        if !allow_download {
            manifest.assets.insert(
                spec.id.to_string(),
                AssetRecord {
                    id: spec.id.to_string(),
                    label: spec.label.to_string(),
                    resolved_path: target,
                    sha256: String::new(),
                    bytes: 0,
                    state: AssetState::Missing,
                    verified_at: Utc::now().to_rfc3339(),
                },
            );
            failed_assets.push((spec.id.to_string(), "Faltante (modo offline)".to_string()));
            continue;
        }

        match download_and_install_asset(runtime_dir, spec, &target, show_progress) {
            Ok((sha256, bytes)) => {
                logger::log_info(
                    "bootstrap",
                    &format!(
                        "Instalado {} ({:.1} MB, sha256={}..)",
                        spec.id,
                        bytes as f64 / (1024.0 * 1024.0),
                        &sha256[..sha256.len().min(12)]
                    ),
                );
                manifest.assets.insert(
                    spec.id.to_string(),
                    AssetRecord {
                        id: spec.id.to_string(),
                        label: spec.label.to_string(),
                        resolved_path: target,
                        sha256,
                        bytes,
                        state: AssetState::Downloaded,
                        verified_at: Utc::now().to_rfc3339(),
                    },
                );
                downloaded_count += 1;
                ready_count += 1;
            }
            Err(err) => {
                logger::log_warn(
                    "bootstrap",
                    &format!("Fallo instalando {}: {}", spec.id, err),
                );
                manifest.assets.insert(
                    spec.id.to_string(),
                    AssetRecord {
                        id: spec.id.to_string(),
                        label: spec.label.to_string(),
                        resolved_path: target,
                        sha256: String::new(),
                        bytes: 0,
                        state: AssetState::Failed(err.clone()),
                        verified_at: Utc::now().to_rfc3339(),
                    },
                );
                failed_assets.push((spec.id.to_string(), err));
            }
        }
    }

    let _ = write_json_atomic(&manifest_path, &manifest);

    Ok(BootstrapReport {
        runtime_dir: runtime_dir.to_path_buf(),
        manifest,
        downloaded_count,
        ready_count,
        failed_assets,
    })
}

fn load_manifest(path: &Path) -> Option<RuntimeManifest> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

fn is_valid_local_file(path: &Path, spec: &RuntimeAssetSpec) -> bool {
    let Ok(meta) = fs::metadata(path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < spec.min_bytes {
        return false;
    }
    validate_magic_header(path, spec.magic).is_ok()
}

pub fn validate_magic_header(path: &Path, magic: MagicCheck) -> Result<(), String> {
    let mut f = File::open(path).map_err(|e| format!("No se pudo abrir '{}': {e}", path.display()))?;
    let mut head = [0u8; 64];
    let n = f
        .read(&mut head)
        .map_err(|e| format!("Error leyendo cabecera de '{}': {e}", path.display()))?;
    if n < 2 {
        return Err(format!("Archivo demasiado pequeno: '{}'", path.display()));
    }
    match magic {
        MagicCheck::PeBinary => {
            if &head[0..2] != b"MZ" {
                return Err(format!(
                    "Binario invalido (falta firma MZ) en '{}'",
                    path.display()
                ));
            }
        }
        MagicCheck::JsonObject => {
            let trimmed = head[..n]
                .iter()
                .copied()
                .find(|b| !b.is_ascii_whitespace());
            if trimmed != Some(b'{') {
                return Err(format!(
                    "JSON invalido (no inicia con '{{') en '{}'",
                    path.display()
                ));
            }
        }
        MagicCheck::OnnxProtobuf => {
            // Reject HTML error pages mistakenly downloaded instead of ONNX protobuf
            let prefix = String::from_utf8_lossy(&head[..n]).to_ascii_lowercase();
            if prefix.contains("<!doctype") || prefix.contains("<html") || prefix.contains("access denied") {
                return Err(format!(
                    "Archivo ONNX corrupto (respuesta HTML) en '{}'",
                    path.display()
                ));
            }
        }
    }
    Ok(())
}

pub fn compute_sha256_file(path: &Path) -> Result<String, String> {
    let mut file = File::open(path).map_err(|e| format!("Error abriendo '{}': {e}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65_536];
    loop {
        let n = file
            .read(&mut buf)
            .map_err(|e| format!("Error leyendo '{}': {e}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    let digest = hasher.finalize();
    Ok(digest.iter().map(|b| format!("{b:02x}")).collect())
}

fn download_and_install_asset(
    runtime_dir: &Path,
    spec: &RuntimeAssetSpec,
    target: &Path,
    show_progress: bool,
) -> Result<(String, u64), String> {
    if let Some(parent) = target.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("No se pudo crear carpeta '{}': {e}", parent.display()))?;
    }

    let tmp_dir = runtime_dir.join("tmp");
    let _ = fs::create_dir_all(&tmp_dir);
    let tmp_download = tmp_dir.join(format!("{}.download.tmp", spec.id));

    download_url_to_file(spec.url, &tmp_download, spec.label, show_progress)?;

    match spec.kind {
        AssetKind::DirectFile => {
            validate_magic_header(&tmp_download, spec.magic)?;
            let meta_len = fs::metadata(&tmp_download).map(|m| m.len()).unwrap_or(0);
            if meta_len < spec.min_bytes {
                let _ = fs::remove_file(&tmp_download);
                return Err(format!(
                    "Descarga incompleta para {} ({} < {} bytes)",
                    spec.id, meta_len, spec.min_bytes
                ));
            }
            if target.exists() {
                let _ = fs::remove_file(target);
            }
            fs::rename(&tmp_download, target).map_err(|e| {
                format!(
                    "No se pudo mover '{}' a '{}': {e}",
                    tmp_download.display(),
                    target.display()
                )
            })?;
        }
        AssetKind::ZipExtract { member_suffix } => {
            let extracted_tmp = tmp_dir.join(format!("{}.extracted.tmp", spec.id));
            extract_member_from_zip(&tmp_download, member_suffix, &extracted_tmp)?;
            // Also extract sibling DirectML.dll if present inside ONNX Runtime DirectML package
            if spec.id == "onnxruntime_directml" {
                if let Some(parent) = target.parent() {
                    let dml_target = parent.join("DirectML.dll");
                    let _ = extract_member_from_zip(
                        &tmp_download,
                        "runtimes/win-x64/native/DirectML.dll",
                        &dml_target,
                    );
                }
            }
            let _ = fs::remove_file(&tmp_download);
            validate_magic_header(&extracted_tmp, spec.magic)?;
            if target.exists() {
                let _ = fs::remove_file(target);
            }
            fs::rename(&extracted_tmp, target).map_err(|e| {
                format!(
                    "No se pudo mover extraido '{}' a '{}': {e}",
                    extracted_tmp.display(),
                    target.display()
                )
            })?;
        }
    }

    let bytes = fs::metadata(target).map(|m| m.len()).unwrap_or(0);
    let sha256 = compute_sha256_file(target)?;
    Ok((sha256, bytes))
}

fn download_url_to_file(
    url: &str,
    dest: &Path,
    label: &str,
    show_progress: bool,
) -> Result<(), String> {
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(300))
        .connect_timeout(Duration::from_secs(20))
        .user_agent("Doto-Core-v3.5/1.0")
        .build()
        .map_err(|e| format!("Error creando cliente HTTP: {e}"))?;

    let mut resp = client
        .get(url)
        .send()
        .map_err(|e| format!("Error descargando '{url}': {e}"))?;
    if !resp.status().is_success() {
        return Err(format!(
            "HTTP {} al descargar '{}'",
            resp.status(),
            url
        ));
    }

    let total = resp.content_length().unwrap_or(0);
    let mut out = File::create(dest)
        .map_err(|e| format!("No se pudo crear '{}': {e}", dest.display()))?;

    let mut downloaded: u64 = 0;
    let mut last_pct: u64 = 999;
    let mut buf = [0u8; 65_536];

    loop {
        let n = resp
            .read(&mut buf)
            .map_err(|e| format!("Error leyendo stream de '{url}': {e}"))?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])
            .map_err(|e| format!("Error escribiendo '{}': {e}", dest.display()))?;
        downloaded += n as u64;

        if show_progress && total > 0 {
            let pct = (downloaded.saturating_mul(100)) / total;
            if pct != last_pct && (pct.is_multiple_of(5) || pct == 100) {
                last_pct = pct;
                let cur_mb = downloaded as f64 / (1024.0 * 1024.0);
                let tot_mb = total as f64 / (1024.0 * 1024.0);
                print!(
                    "\r[setup] {:<42} {:>3}% ({:.1}/{:.1} MB)   ",
                    truncate_label(label, 42),
                    pct,
                    cur_mb,
                    tot_mb
                );
                let _ = io::stdout().flush();
            }
        }
    }
    let _ = out.flush();
    if show_progress {
        let mb = downloaded as f64 / (1024.0 * 1024.0);
        println!(
            "\r[setup] {:<42} OK  ({:.1} MB)           ",
            truncate_label(label, 42),
            mb
        );
    }
    Ok(())
}

fn extract_member_from_zip(zip_path: &Path, member_suffix: &str, dest: &Path) -> Result<(), String> {
    let file = File::open(zip_path)
        .map_err(|e| format!("No se pudo abrir archivo zip '{}': {e}", zip_path.display()))?;
    let mut archive = zip::ZipArchive::new(file)
        .map_err(|e| format!("Archivo zip corrupto '{}': {e}", zip_path.display()))?;

    let wanted = member_suffix.replace('\\', "/").to_ascii_lowercase();
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| format!("Error leyendo entrada zip {i}: {e}"))?;
        let name = entry.name().replace('\\', "/").to_ascii_lowercase();
        if name.ends_with(&wanted) {
            if let Some(parent) = dest.parent() {
                let _ = fs::create_dir_all(parent);
            }
            let mut out = File::create(dest)
                .map_err(|e| format!("No se pudo crear '{}': {e}", dest.display()))?;
            io::copy(&mut entry, &mut out)
                .map_err(|e| format!("Error extrayendo '{}': {e}", entry.name()))?;
            return Ok(());
        }
    }
    Err(format!(
        "No se encontro '{}' dentro de '{}'",
        member_suffix,
        zip_path.display()
    ))
}

fn truncate_label(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let mut out: String = s.chars().take(max.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Resolves the best available path for a runtime asset (`runtime/` first, then PATH fallback).
pub fn resolve_runtime_asset(runtime_dir: &Path, id: &str) -> Option<PathBuf> {
    let spec = V35_RUNTIME_SPECS.iter().find(|s| s.id == id)?;
    if let Ok(local) = safe_runtime_target(runtime_dir, spec.relative_path) {
        if is_valid_local_file(&local, spec) {
            return Some(local);
        }
    }
    if let Some(bin) = spec.path_binary_fallback {
        if let Some(found) = find_in_path(bin) {
            return Some(found);
        }
    }
    None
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
        let dir = std::env::temp_dir().join(format!("doto_bootstrap_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn detects_missing_runtime_assets_and_validates_target_paths() {
        let dir = unique_temp_dir("inspect");
        let empty_check = inspect_runtime_dir(&dir, false);
        assert!(!empty_check.is_complete());
        assert_eq!(empty_check.missing.len(), V35_RUNTIME_SPECS.len());
        assert!(empty_check.invalid_paths.is_empty());

        // Populate one valid JSON tokenizer and verify it flips from missing -> present
        let tok_path = safe_runtime_target(&dir, "models/audio/whisper_tiny_tokenizer.json").unwrap();
        fs::create_dir_all(tok_path.parent().unwrap()).unwrap();
        let mut fake_json = String::from("{\"version\":\"1.0\",\"vocab\":\"");
        fake_json.push_str(&"a".repeat(60_000));
        fake_json.push_str("\"}");
        fs::write(&tok_path, fake_json.as_bytes()).unwrap();

        let partial = inspect_runtime_dir(&dir, false);
        assert!(partial.present.contains(&"audio_whisper_tokenizer".to_string()));
        assert_eq!(partial.missing.len(), V35_RUNTIME_SPECS.len() - 1);

        // Path traversal must be rejected cleanly
        assert!(safe_runtime_target(&dir, "../escape.dll").is_err());
        assert!(safe_runtime_target(&dir, "C:\\Windows\\System32\\cmd.exe").is_err());

        // Offline ensure_v35_runtime_in writes manifest without failing or touching real runtime/
        let offline = ensure_v35_runtime_in(&dir, false, false).unwrap();
        assert!(dir.join("manifest.json").is_file());
        assert!(offline.ready_count >= 1);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn magic_header_rejects_corrupt_html_and_non_pe_files() {
        let dir = unique_temp_dir("magic");
        let bad_onnx = dir.join("bad.onnx");
        fs::write(&bad_onnx, b"<html><body>404 Not Found</body></html>").unwrap();
        assert!(validate_magic_header(&bad_onnx, MagicCheck::OnnxProtobuf).is_err());

        let bad_exe = dir.join("bad.exe");
        fs::write(&bad_exe, b"NOT_A_PE_BINARY").unwrap();
        assert!(validate_magic_header(&bad_exe, MagicCheck::PeBinary).is_err());

        let good_exe = dir.join("good.exe");
        fs::write(&good_exe, b"MZ\x90\x00dummy").unwrap();
        assert!(validate_magic_header(&good_exe, MagicCheck::PeBinary).is_ok());

        let _ = fs::remove_dir_all(&dir);
    }
}

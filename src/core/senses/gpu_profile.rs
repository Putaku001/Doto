//! Automatic GPU detection, VRAM budgeting, and shared ONNX Runtime GPU environment.
//!
//! Keeps total VRAM under **2 GB** on RTX 3050 (4–6 GB VRAM) and automatically scales up
//! FPS / capture resolution / ASR profile on larger GPUs (>= 8 GB VRAM, e.g. RTX 2080+).

use crate::core::bootstrap::resolve_runtime_asset;
use crate::core::logger;
use ort::environment::Environment;
use ort::ep;
use serde::{Deserialize, Serialize};
use std::env;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum GpuTier {
    CpuOnly,
    Compact4Gb,
    Mid6Gb,
    High8GbPlus,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
pub enum ExecutionBackend {
    DirectMl,
    Cuda,
    CpuFallback,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuSenseProfile {
    pub gpu_name: String,
    pub total_vram_mb: u64,
    pub free_vram_mb: u64,
    pub tier: GpuTier,
    pub backend: ExecutionBackend,
    pub vram_budget_mb: u64,
    pub sample_fps: f32,
    pub capture_width: u32,
    pub capture_height: u32,
    pub ocr_max_side: u32,
    pub whisper_profile: String,
}

impl GpuSenseProfile {
    /// Builds an auto-scaled sensory profile from raw hardware VRAM telemetry.
    pub fn from_vram(gpu_name: impl Into<String>, total_vram_mb: u64, free_vram_mb: u64) -> Self {
        let name = gpu_name.into();
        let env_budget = env::var("DOTO_MAX_VRAM_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&m| m >= 256);

        let (tier, default_budget, sample_fps, capture_width, capture_height, ocr_max_side, whisper) =
            if total_vram_mb == 0 {
                (GpuTier::CpuOnly, 0, 1.0, 640, 360, 480, "whisper-tiny-q8")
            } else if total_vram_mb <= 4_608 {
                // RTX 3050 Laptop 4 GB -> strictly < 2 GB VRAM so host apps / Blender keep headroom
                (GpuTier::Compact4Gb, 1_800, 2.0, 960, 540, 640, "whisper-tiny-q8")
            } else if total_vram_mb <= 6_656 {
                // RTX 3050 6 GB / RTX 2060 6 GB -> strictly <= 2 GB VRAM
                (GpuTier::Mid6Gb, 1_950, 3.0, 1024, 576, 768, "whisper-tiny-q8")
            } else {
                // RTX 2080 / 3070 / 4070+ (>= 8 GB VRAM) -> auto-scaled higher quality
                (GpuTier::High8GbPlus, 4_096, 5.0, 1280, 720, 960, "whisper-base-q8")
            };

        let backend = if total_vram_mb == 0 {
            ExecutionBackend::CpuFallback
        } else {
            ExecutionBackend::DirectMl
        };

        let vram_budget_mb = match env_budget {
            Some(override_mb) if total_vram_mb > 0 => override_mb.min(total_vram_mb.saturating_sub(256).max(256)),
            _ => default_budget,
        };

        Self {
            gpu_name: name,
            total_vram_mb,
            free_vram_mb,
            tier,
            backend,
            vram_budget_mb,
            sample_fps,
            capture_width,
            capture_height,
            ocr_max_side,
            whisper_profile: whisper.to_string(),
        }
    }

    pub fn summary_line(&self) -> String {
        if self.total_vram_mb == 0 {
            format!(
                "CPU fallback | {:.1} fps | {}x{} | {}",
                self.sample_fps, self.capture_width, self.capture_height, self.whisper_profile
            )
        } else {
            format!(
                "{} ({} MB VRAM, tope {} MB) | {:?} | {:.1} fps | {}x{} | {}",
                self.gpu_name,
                self.total_vram_mb,
                self.vram_budget_mb,
                self.backend,
                self.sample_fps,
                self.capture_width,
                self.capture_height,
                self.whisper_profile
            )
        }
    }
}

/// Detects the active GPU and VRAM on Windows (NVIDIA via `nvidia-smi`, fallback WMI for AMD/Intel).
pub fn detect_gpu_profile() -> GpuSenseProfile {
    if let Some((name, total_mb, free_mb)) = probe_nvidia_smi() {
        let profile = GpuSenseProfile::from_vram(name, total_mb, free_mb);
        logger::log_info("gpu_profile", &format!("Detectada GPU NVIDIA: {}", profile.summary_line()));
        return profile;
    }

    if let Some((name, total_mb)) = probe_windows_wmi_gpu() {
        let profile = GpuSenseProfile::from_vram(name, total_mb, total_mb.saturating_mul(3) / 4);
        logger::log_info("gpu_profile", &format!("Detectada GPU WMI: {}", profile.summary_line()));
        return profile;
    }

    let profile = GpuSenseProfile::from_vram("CPU (sin GPU dedicada)", 0, 0);
    logger::log_warn("gpu_profile", &format!("Usando perfil CPU: {}", profile.summary_line()));
    profile
}

fn probe_nvidia_smi() -> Option<(String, u64, u64)> {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let first_line = text.lines().find(|l| !l.trim().is_empty())?;
    parse_nvidia_smi_csv(first_line)
}

pub fn parse_nvidia_smi_csv(line: &str) -> Option<(String, u64, u64)> {
    let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
    if parts.len() < 3 {
        return None;
    }
    let name = parts[0].to_string();
    let total: u64 = parts[1].parse().ok()?;
    let free: u64 = parts[2].parse().ok()?;
    Some((name, total, free))
}

fn probe_windows_wmi_gpu() -> Option<(String, u64)> {
    #[cfg(windows)]
    {
        let out = Command::new("powershell")
            .args([
                "-NoProfile",
                "-Command",
                "Get-CimInstance Win32_VideoController | Sort-Object AdapterRAM -Descending | Select-Object -First 1 | ForEach-Object { \"$($_.Name)|$([math]::Round($_.AdapterRAM / 1MB))\" }",
            ])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let text = String::from_utf8_lossy(&out.stdout);
        let line = text.lines().find(|l| l.contains('|'))?.trim();
        let (name, mb_str) = line.split_once('|')?;
        let mb: u64 = mb_str.trim().parse().ok()?;
        if mb > 0 {
            return Some((name.trim().to_string(), mb));
        }
    }
    None
}

static SHARED_ORT_ENV: OnceLock<Result<(Environment, ExecutionBackend), String>> = OnceLock::new();

/// Loads `runtime/onnx/onnxruntime.dll` dynamically once and initializes GPU Execution Providers
/// (DirectML first on Windows for broad RTX/AMD/Intel compatibility, plus CUDA fallback, then CPU).
pub fn init_shared_onnx_env(runtime_dir: &Path) -> Result<(Environment, ExecutionBackend), String> {
    SHARED_ORT_ENV
        .get_or_init(|| {
            let Some(dll_path) = resolve_runtime_asset(runtime_dir, "onnxruntime_directml") else {
                return Err(format!(
                    "onnxruntime.dll no encontrado en '{}' (ejecuta --setup).",
                    runtime_dir.display()
                ));
            };

            let abs_dll = std::fs::canonicalize(&dll_path).unwrap_or(dll_path);
            let builder = ort::init_from(&abs_dll)
                .map_err(|e| format!("Error cargando {}: {e}", abs_dll.display()))?;

            // Try DirectML + CUDA first (falls back cleanly to CPU EP inside ORT if provider unavailable)
            let dml = ep::DirectML::default()
                .with_performance_preference(ep::directml::PerformancePreference::HighPerformance)
                .build();
            let cuda = ep::CUDA::default().build();

            let env = builder
                .with_name("doto_v35_senses")
                .with_execution_providers([dml, cuda])
                .build()
                .map_err(|e| format!("Error inicializando ONNX Runtime GPU: {e}"))?;

            logger::log_info(
                "onnx_gpu",
                &format!("ONNX Runtime cargado desde {} (DirectML/CUDA listo)", abs_dll.display()),
            );
            Ok((env, ExecutionBackend::DirectMl))
        })
        .clone()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_profile_caps_rtx_3050_below_2gb_and_scales_up_on_8gb_plus() {
        let rtx3050 = GpuSenseProfile::from_vram("NVIDIA GeForce RTX 3050 Laptop GPU", 4096, 3900);
        assert_eq!(rtx3050.tier, GpuTier::Compact4Gb);
        assert!(rtx3050.vram_budget_mb < 2048);
        assert_eq!(rtx3050.capture_width, 960);

        let rtx2080 = GpuSenseProfile::from_vram("NVIDIA GeForce RTX 2080", 8192, 7600);
        assert_eq!(rtx2080.tier, GpuTier::High8GbPlus);
        assert!(rtx2080.sample_fps > rtx3050.sample_fps);
        assert!(rtx2080.capture_width > rtx3050.capture_width);
        assert_eq!(rtx2080.whisper_profile, "whisper-base-q8");
    }

    #[test]
    fn parses_nvidia_smi_csv_output() {
        let parsed = parse_nvidia_smi_csv("NVIDIA GeForce RTX 3050 Laptop GPU, 4096, 3962").unwrap();
        assert_eq!(parsed.0, "NVIDIA GeForce RTX 3050 Laptop GPU");
        assert_eq!(parsed.1, 4096);
        assert_eq!(parsed.2, 3962);
    }
}

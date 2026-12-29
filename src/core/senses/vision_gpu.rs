//! **Live GPU Vision Pipeline (`vision_gpu.rs`)**
//!
//! Zero-disk-spam real-time vision:
//! - Hardware video decoding (`ffmpeg -hwaccel auto ... rawvideo rgb24 pipe:1`) directly into RAM.
//! - Live screen/viewport capture directly into `image::RgbImage` in RAM (no temporary `.jpg` files).
//! - Lightweight ONNX Runtime GPU inference (`mobilenetv3_small.onnx` for semantic visual change,
//!   `PP-OCRv4` / `en_PP-OCRv3` for live text/shortcut/terminal OCR).
//! - Fast Sobel silhouette bounding-box & motion centroid tracking for tool/cursor actions.

use crate::core::bootstrap::resolve_runtime_asset;
use crate::core::logger;
use crate::core::senses::gpu_profile::{init_shared_onnx_env, ExecutionBackend, GpuSenseProfile};
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use ndarray::Array4;
use ort::session::Session;
use ort::value::TensorRef;
use std::io::Read;
use std::path::Path;
use std::process::{Command, Stdio};

#[derive(Debug, Clone)]
pub struct VisualObservation {
    pub timestamp_ms: u64,
    pub visual_diff: f32,
    pub embedding_delta: f32,
    pub silhouette_bbox: Option<[f32; 4]>,
    pub motion_vector: [f32; 2],
    pub ocr_tokens: Vec<String>,
    pub detected_action: Option<String>,
    pub confidence: f32,
}

pub struct VisionGpuEngine {
    pub profile: GpuSenseProfile,
    pub backend: ExecutionBackend,
    embed_session: Option<Session>,
    ocr_det_session: Option<Session>,
    ocr_rec_session: Option<Session>,
    last_embedding: Option<Vec<f32>>,
    last_frame: Option<RgbImage>,
    last_centroid: Option<[f32; 2]>,
}

impl VisionGpuEngine {
    /// Initializes GPU vision sessions from `runtime/` (degrading gracefully if models are absent).
    pub fn new(runtime_dir: &Path, profile: GpuSenseProfile) -> Self {
        let backend;
        let mut embed_session = None;
        let mut ocr_det_session = None;
        let mut ocr_rec_session = None;

        if let Ok((env, active_backend)) = init_shared_onnx_env(runtime_dir) {
            backend = active_backend;

            if let Some(model_path) = resolve_runtime_asset(runtime_dir, "vision_embed") {
                match Session::builder(&env).and_then(|mut b| b.commit_from_file(&model_path)) {
                    Ok(s) => {
                        logger::log_info("vision_gpu", "MobileNetV3 ONNX cargado en sesion GPU/ORT");
                        embed_session = Some(s);
                    }
                    Err(e) => logger::log_warn("vision_gpu", &format!("No se pudo cargar vision_embed: {e}")),
                }
            }

            if let Some(det_path) = resolve_runtime_asset(runtime_dir, "ocr_det") {
                match Session::builder(&env).and_then(|mut b| b.commit_from_file(&det_path)) {
                    Ok(s) => {
                        logger::log_info("vision_gpu", "OCR Det PP-OCRv4 cargado en sesion GPU/ORT");
                        ocr_det_session = Some(s);
                    }
                    Err(e) => logger::log_warn("vision_gpu", &format!("No se pudo cargar ocr_det: {e}")),
                }
            }

            if let Some(rec_path) = resolve_runtime_asset(runtime_dir, "ocr_rec") {
                match Session::builder(&env).and_then(|mut b| b.commit_from_file(&rec_path)) {
                    Ok(s) => {
                        logger::log_info("vision_gpu", "OCR Rec en_PP-OCRv3 cargado en sesion GPU/ORT");
                        ocr_rec_session = Some(s);
                    }
                    Err(e) => logger::log_warn("vision_gpu", &format!("No se pudo cargar ocr_rec: {e}")),
                }
            }
        } else {
            backend = ExecutionBackend::CpuFallback;
        }

        Self {
            profile,
            backend,
            embed_session,
            ocr_det_session,
            ocr_rec_session,
            last_embedding: None,
            last_frame: None,
            last_centroid: None,
        }
    }

    pub fn has_onnx_vision(&self) -> bool {
        self.embed_session.is_some()
    }

    pub fn has_onnx_ocr(&self) -> bool {
        self.ocr_det_session.is_some() && self.ocr_rec_session.is_some()
    }

    /// Runs real ONNX `en_PP-OCRv3` CTC text recognition on a single horizontal HUD crop
    /// (height resized to 48px, BGR normalized `[-1, 1]`, using the exact 97-class RapidOCR en dict).
    /// Returns `None` if `ocr_rec_session` is unavailable or confidence is empty.
    pub fn recognize_text_strip(&mut self, crop: &RgbImage) -> Option<String> {
        let session = self.ocr_rec_session.as_mut()?;
        if crop.width() < 8 || crop.height() < 6 {
            return None;
        }
        // Standard RapidOCR `en_PP-OCRv3_rec_infer.onnx` dictionary (index 0 = CTC blank, 1..=96 = chars)
        const EN_OCR_DICT: &[u8] =
            b"0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~!\"#$%&'()*+,-./ ";

        let target_h = 48u32;
        let scaled_w = ((crop.width() as f32 * (target_h as f32 / crop.height() as f32)).round()
            as u32)
            .clamp(48, 320);
        let resized = DynamicImage::ImageRgb8(crop.clone())
            .resize_exact(scaled_w, target_h, FilterType::Triangle)
            .to_rgb8();

        let mut input = Array4::<f32>::zeros((1, 3, target_h as usize, scaled_w as usize));
        for (x, y, px) in resized.enumerate_pixels() {
            // PaddleOCR expects BGR channel order normalized `(v / 255.0 - 0.5) / 0.5`
            input[[0, 0, y as usize, x as usize]] = (px[2] as f32 / 255.0 - 0.5) / 0.5;
            input[[0, 1, y as usize, x as usize]] = (px[1] as f32 / 255.0 - 0.5) / 0.5;
            input[[0, 2, y as usize, x as usize]] = (px[0] as f32 / 255.0 - 0.5) / 0.5;
        }

        let tensor = TensorRef::from_array_view(&input).ok()?;
        let outputs = session.run(ort::inputs![tensor]).ok()?;
        let (shape, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
        if shape.len() != 3 || shape[1] <= 0 || shape[2] <= 1 {
            return None;
        }
        let steps = shape[1] as usize;
        let num_classes = shape[2] as usize;
        if data.len() < steps * num_classes {
            return None;
        }

        let mut decoded = String::new();
        let mut prev_idx = 0usize;
        for t in 0..steps {
            let row = &data[t * num_classes..(t + 1) * num_classes];
            let mut best_idx = 0usize;
            let mut best_val = f32::NEG_INFINITY;
            for (c, &v) in row.iter().enumerate() {
                if v > best_val {
                    best_val = v;
                    best_idx = c;
                }
            }
            if best_idx != 0 && best_idx != prev_idx && best_val >= 0.35 {
                if let Some(&byte) = EN_OCR_DICT.get(best_idx - 1) {
                    decoded.push(byte as char);
                }
            }
            prev_idx = best_idx;
        }
        let cleaned = decoded.trim().to_string();
        if cleaned.is_empty() {
            None
        } else {
            Some(cleaned)
        }
    }

    pub fn reset_stream_state(&mut self) {
        self.last_embedding = None;
        self.last_frame = None;
        self.last_centroid = None;
    }

    /// Analyzes a single in-memory RGB frame: visual diff, ONNX embedding delta, silhouette bbox,
    /// motion vector, and live HUD/OCR token regions.
    pub fn analyze_frame(
        &mut self,
        timestamp_ms: u64,
        frame: &RgbImage,
        hint_tokens: &[String],
    ) -> VisualObservation {
        let pixel_diff = match &self.last_frame {
            Some(prev) => compute_rgb_diff_ratio(prev, frame),
            None => 0.0,
        };

        let (silhouette_bbox, centroid) = extract_silhouette_and_centroid(frame);
        let motion_vector = match (self.last_centroid, centroid) {
            (Some(prev), Some(curr)) => [curr[0] - prev[0], curr[1] - prev[1]],
            _ => [0.0, 0.0],
        };

        // Semantic embedding delta via GPU ONNX MobileNetV3 (when loaded)
        let embedding_delta = if let Some(emb) = self.run_visual_embedding(frame) {
            let delta = match &self.last_embedding {
                Some(prev) => cosine_distance(prev, &emb),
                None => 0.0,
            };
            self.last_embedding = Some(emb);
            delta
        } else {
            pixel_diff
        };

        // Run lightweight OCR box density check via ONNX detector (when loaded) + Screencast token normalization
        let ocr_box_activity = self.detect_text_region_activity(frame);
        let mut ocr_tokens = extract_structured_tokens(hint_tokens);
        if ocr_box_activity > 0.02 && ocr_tokens.is_empty() {
            ocr_tokens.push(format!("hud_text_density:{:.2}", ocr_box_activity));
        }

        let visual_diff = (pixel_diff * 0.65 + embedding_delta * 0.35).clamp(0.0, 1.0);
        let detected_action = infer_pure_visual_action(visual_diff, motion_vector, &ocr_tokens);
        let confidence = (0.55
            + if self.embed_session.is_some() { 0.20 } else { 0.0 }
            + if self.ocr_det_session.is_some() { 0.15 } else { 0.0 }
            + (visual_diff.min(0.25) * 0.4))
            .clamp(0.1, 0.99);

        self.last_frame = Some(frame.clone());
        self.last_centroid = centroid;

        VisualObservation {
            timestamp_ms,
            visual_diff,
            embedding_delta,
            silhouette_bbox,
            motion_vector,
            ocr_tokens,
            detected_action,
            confidence,
        }
    }

    fn run_visual_embedding(&mut self, frame: &RgbImage) -> Option<Vec<f32>> {
        let session = self.embed_session.as_mut()?;
        let resized = DynamicImage::ImageRgb8(frame.clone())
            .resize_exact(224, 224, FilterType::Triangle)
            .to_rgb8();

        let mut input = Array4::<f32>::zeros((1, 3, 224, 224));
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        for (x, y, px) in resized.enumerate_pixels() {
            for c in 0..3 {
                let v = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
                input[[0, c, y as usize, x as usize]] = v;
            }
        }

        let tensor = TensorRef::from_array_view(&input).ok()?;
        let outputs = session.run(ort::inputs![tensor]).ok()?;
        let (_, data) = outputs[0].try_extract_tensor::<f32>().ok()?;
        if data.is_empty() {
            return None;
        }
        Some(l2_normalize(data))
    }

    fn detect_text_region_activity(&mut self, frame: &RgbImage) -> f32 {
        let Some(session) = self.ocr_det_session.as_mut() else {
            return 0.0;
        };
        // Downscale to compact 320x320 multiple of 32 for fast GPU text-probability map (<15 ms on RTX 3050)
        let side = 320u32;
        let resized = DynamicImage::ImageRgb8(frame.clone())
            .resize_exact(side, side, FilterType::Triangle)
            .to_rgb8();
        let mut input = Array4::<f32>::zeros((1, 3, side as usize, side as usize));
        const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
        const STD: [f32; 3] = [0.229, 0.224, 0.225];
        for (x, y, px) in resized.enumerate_pixels() {
            for c in 0..3 {
                input[[0, c, y as usize, x as usize]] = (px[c] as f32 / 255.0 - MEAN[c]) / STD[c];
            }
        }
        let Ok(tensor) = TensorRef::from_array_view(&input) else {
            return 0.0;
        };
        let Ok(outputs) = session.run(ort::inputs![tensor]) else {
            return 0.0;
        };
        let Ok((_, probs)) = outputs[0].try_extract_tensor::<f32>() else {
            return 0.0;
        };
        if probs.is_empty() {
            return 0.0;
        }
        let active = probs.iter().filter(|&&v| v > 0.35).count();
        active as f32 / probs.len() as f32
    }
}

/// Streams raw RGB24 video frames directly from FFmpeg hardware decoder into RAM (zero disk `.jpg` files).
pub fn stream_video_frames_in_memory(
    ffmpeg_path: &Path,
    video_source: &str,
    profile: &GpuSenseProfile,
    max_frames: usize,
) -> Result<Vec<(u64, RgbImage)>, String> {
    let w = profile.capture_width.max(320) & !1;
    let h = profile.capture_height.max(180) & !1;
    let fps = profile.sample_fps.clamp(0.5, 10.0);
    let vf = format!("fps={fps:.2},scale={w}:{h}:flags=fast_bilinear");

    let mut child = Command::new(ffmpeg_path)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-hwaccel",
            "auto",
            "-i",
            video_source,
            "-vf",
            &vf,
            "-frames:v",
            &max_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .map_err(|e| format!("No se pudo lanzar ffmpeg en memoria: {e}"))?;

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| "ffmpeg no expuso stdout pipe".to_string())?;

    let frame_bytes = (w as usize) * (h as usize) * 3;
    let mut frames = Vec::with_capacity(max_frames);
    let mut idx = 0usize;

    while idx < max_frames {
        let mut buf = vec![0u8; frame_bytes];
        match read_exact_or_eof(&mut stdout, &mut buf)? {
            true => {
                if let Some(img) = RgbImage::from_raw(w, h, buf) {
                    let ts_ms = ((idx as f64 / fps as f64) * 1000.0).round() as u64;
                    frames.push((ts_ms, img));
                }
                idx += 1;
            }
            false => break,
        }
    }

    let _ = child.kill();
    let _ = child.wait();
    Ok(frames)
}

fn read_exact_or_eof<R: Read>(reader: &mut R, buf: &mut [u8]) -> Result<bool, String> {
    let mut filled = 0;
    while filled < buf.len() {
        match reader.read(&mut buf[filled..]) {
            Ok(0) => return Ok(false),
            Ok(n) => filled += n,
            Err(e) => return Err(format!("Error leyendo frame RGB de ffmpeg: {e}")),
        }
    }
    Ok(true)
}

/// Captures the primary desktop (or active window) directly into RAM as `RgbImage` without touching disk.
pub fn capture_screen_rgb_in_memory(max_width: u32) -> Result<RgbImage, String> {
    #[cfg(windows)]
    {
        use windows_sys::Win32::Graphics::Gdi::{
            BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
            GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
            DIB_RGB_COLORS, SRCCOPY,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SM_CXSCREEN, SM_CYSCREEN,
        };

        unsafe {
            let sw = GetSystemMetrics(SM_CXSCREEN).max(1);
            let sh = GetSystemMetrics(SM_CYSCREEN).max(1);
            let screen_dc = GetDC(std::ptr::null_mut());
            if screen_dc.is_null() {
                return Err("GetDC fallo al capturar pantalla en vivo".to_string());
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            let bmp = CreateCompatibleBitmap(screen_dc, sw, sh);
            let old = SelectObject(mem_dc, bmp);
            let ok = BitBlt(mem_dc, 0, 0, sw, sh, screen_dc, 0, 0, SRCCOPY);

            let mut bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: std::mem::size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: sw,
                    biHeight: -sh, // top-down DIB
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed()],
            };

            let mut bgra = vec![0u8; (sw as usize) * (sh as usize) * 4];
            if ok != 0 {
                GetDIBits(
                    mem_dc,
                    bmp,
                    0,
                    sh as u32,
                    bgra.as_mut_ptr() as *mut _,
                    &mut bmi,
                    DIB_RGB_COLORS,
                );
            }

            SelectObject(mem_dc, old);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut(), screen_dc);

            if ok == 0 {
                return Err("BitBlt fallo al capturar pantalla en vivo".to_string());
            }

            let mut rgb = Vec::with_capacity((sw as usize) * (sh as usize) * 3);
            for px in bgra.chunks_exact(4) {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            }
            let raw = RgbImage::from_raw(sw as u32, sh as u32, rgb)
                .ok_or_else(|| "Buffer RGB invalido en captura de pantalla".to_string())?;
            if max_width > 0 && raw.width() > max_width {
                let new_h = ((raw.height() as f64) * (max_width as f64 / raw.width() as f64))
                    .round()
                    .max(1.0) as u32;
                Ok(DynamicImage::ImageRgb8(raw)
                    .resize_exact(max_width, new_h, FilterType::Triangle)
                    .to_rgb8())
            } else {
                Ok(raw)
            }
        }
    }
    #[cfg(not(windows))]
    {
        let _ = max_width;
        Err("Captura de pantalla en memoria solo soportada en Windows".to_string())
    }
}

pub fn compute_rgb_diff_ratio(a: &RgbImage, b: &RgbImage) -> f32 {
    let sa = DynamicImage::ImageRgb8(a.clone())
        .resize_exact(128, 72, FilterType::Nearest)
        .to_rgb8();
    let sb = DynamicImage::ImageRgb8(b.clone())
        .resize_exact(128, 72, FilterType::Nearest)
        .to_rgb8();
    let total = (128 * 72) as f32;
    let mut changed = 0u32;
    for (pa, pb) in sa.pixels().zip(sb.pixels()) {
        if pa[0].abs_diff(pb[0]) > 14 || pa[1].abs_diff(pb[1]) > 14 || pa[2].abs_diff(pb[2]) > 14 {
            changed += 1;
        }
    }
    changed as f32 / total
}

/// Fast Sobel gradient silhouette bounding box `[x_min, y_min, x_max, y_max]` (normalized 0..1) + centroid.
pub fn extract_silhouette_and_centroid(frame: &RgbImage) -> (Option<[f32; 4]>, Option<[f32; 2]>) {
    let small = DynamicImage::ImageRgb8(frame.clone())
        .resize_exact(96, 54, FilterType::Nearest)
        .to_luma8();
    let (w, h) = small.dimensions();
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0u32;
    let mut max_y = 0u32;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut count = 0u64;

    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let gx = (small.get_pixel(x + 1, y)[0] as i32) - (small.get_pixel(x - 1, y)[0] as i32);
            let gy = (small.get_pixel(x, y + 1)[0] as i32) - (small.get_pixel(x, y - 1)[0] as i32);
            if gx.abs() + gy.abs() > 42 {
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                sum_x += x as f64;
                sum_y += y as f64;
                count += 1;
            }
        }
    }

    if count < 12 {
        return (None, None);
    }
    let bbox = [
        min_x as f32 / w as f32,
        min_y as f32 / h as f32,
        max_x as f32 / w as f32,
        max_y as f32 / h as f32,
    ];
    let centroid = [
        (sum_x / count as f64) as f32 / w as f32,
        (sum_y / count as f64) as f32 / h as f32,
    ];
    (Some(bbox), Some(centroid))
}

fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
    v.iter().map(|x| x / norm).collect()
}

fn cosine_distance(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let dot: f32 = a[..len].iter().zip(&b[..len]).map(|(x, y)| x * y).sum();
    (1.0 - dot.clamp(-1.0, 1.0)).clamp(0.0, 1.0)
}

fn extract_structured_tokens(hints: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for h in hints {
        let trimmed = h.trim();
        if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn infer_pure_visual_action(
    visual_diff: f32,
    motion: [f32; 2],
    ocr_tokens: &[String],
) -> Option<String> {
    // Pure factual event tagging (zero speculation or hallucination)
    for tok in ocr_tokens {
        let up = tok.to_ascii_uppercase();
        if up.contains("CTRL+")
            || up.contains("SHIFT+")
            || up.contains("ALT+")
            || up == "TAB"
            || up == "F3"
            || up.starts_with("CARGO ")
            || up.starts_with("GIT ")
        {
            return Some(format!("ocr_command:{tok}"));
        }
    }
    let motion_mag = (motion[0] * motion[0] + motion[1] * motion[1]).sqrt();
    if visual_diff >= 0.18 {
        Some("scene_or_view_transition".to_string())
    } else if visual_diff >= 0.03 && motion_mag >= 0.02 {
        Some("localized_geometry_or_cursor_edit".to_string())
    } else if visual_diff >= 0.03 {
        Some("state_change_detected".to_string())
    } else {
        None
    }
}

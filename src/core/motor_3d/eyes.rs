//! **Real-Time Viewport Eyes & Computer-Vision Judge (`eyes.rs`)**
//!
//! Captures ONLY Blender's caged 3D viewport directly into RAM via Win32 GDI `BitBlt` (zero disk spam),
//! measures verifiable pixel deltas, and scores the sculpted silhouette deterministically (0% LLM):
//! - `pixel_delta`: fraction of changed pixels inside the pre-stroke mesh region
//! - `viewport_delta_px`: full-resolution global delta retained for diagnostics
//! - `score_against_target`: aligned IoU, bidirectional contour fit and a
//!   two-pixel-tolerant mirror penalty in front view only.
//!
//! The separate single-frame diagnostics (compactness, proportions and optional
//! ONNX embeddings) never grant credit in the guided stroke loop.

use crate::core::mind::normalize_key;
use crate::core::motor_3d::window_cage::{MotorError, ScreenRect, ViewportCage, WindowCage};
use crate::core::senses::vision_gpu::VisionGpuEngine;
use image::imageops::FilterType;
use image::{DynamicImage, RgbImage};
use serde::{Deserialize, Serialize};

pub(super) mod roi;
pub use roi::{
    detect_mesh_region, measure_stroke_delta, MeshRegion, StrokeDelta, MIN_ROI_PIXEL_DELTA,
};

/// Legacy tolerance for whole-viewport comparisons. The stroke judge uses the ROI floor.
pub const MIN_VIEWPORT_PIXEL_DELTA: f32 = 0.0015;

const EVAL_WIDTH: u32 = 160;
const EVAL_HEIGHT: u32 = 120;

/// Abstraction over viewport & HUD frame capture (Win32 GDI `BitBlt` in production; in-memory in tests).
pub trait ViewportCapturer: Send + Sync {
    fn capture_viewport(&self, cage: &WindowCage) -> Result<RgbImage, MotorError>;

    /// Captures an arbitrary screen rectangle strictly inside Blender's `full_app_rect` (used for
    /// top-left mode HUD & left brush toolbar inspection). Default returns `None` for simple mocks.
    fn capture_app_subrect(
        &self,
        _cage: &WindowCage,
        _rect: ScreenRect,
    ) -> Result<Option<RgbImage>, MotorError> {
        Ok(None)
    }

    /// Optional deterministic HUD text observation hook for unit tests (`Win32ViewportCapturer`
    /// ALWAYS returns `None` and inspects real captured GDI frames via ONNX OCR + visual analysis).
    fn inspect_mode_hud_override(&self) -> Option<String> {
        None
    }
}

/// Detected Blender interaction mode from real top-left viewport HUD & toolbar visual inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DetectedBlenderMode {
    SculptMode,
    ObjectMode,
    ArmatureDetected,
    Unknown,
}

impl DetectedBlenderMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SculptMode => "Sculpt Mode",
            Self::ObjectMode => "Object Mode",
            Self::ArmatureDetected => "Armature / Pose Mode",
            Self::Unknown => "Desconocido",
        }
    }
}

/// Auditable top-left viewport HUD inspection result (`Core.3.8.2-lab`).
#[derive(Debug, Clone, PartialEq)]
pub struct ModeHudInspection {
    pub mode: DetectedBlenderMode,
    pub ocr_text: String,
    /// Physical screen `(x, y)` where OCR located the `Object Mode` / `Sculpt Mode` selector button
    /// (falls back to Blender's canonical top-left header position when unavailable).
    pub mode_selector_pos: Option<(i32, i32)>,
    pub sculpt_toolbar_color_ratio: f32,
    pub summary: String,
}

/// Returns `true` ONLY when Blender's window title confirms an unsaved / empty default scene
/// (`(Unsaved)`, `*(Unsaved)`, `Blender 5.3`), NEVER a user-named `.blend` file (`mi_personaje.blend`)!
pub fn is_unsaved_blender_window(window_title: &str) -> bool {
    let lower = window_title.trim().to_ascii_lowercase();
    if lower.contains(".blend") {
        return false;
    }
    lower.contains("(unsaved)")
        || lower.contains("sin guardar")
        || lower == "blender"
        || lower.starts_with("blender ")
}

/// Canonical layout anchor for Blender's top-left `File` menu inside `cage.full_app_rect`.
pub fn default_file_menu_pos(cage: &WindowCage) -> (i32, i32) {
    let app = cage.full_app_rect;
    cage.clamp_app_point(app.left + 56, app.top + 16)
}

/// Canonical layout anchor for Blender's top-left 3D Viewport mode selector (`Object Mode` / `Sculpt Mode`).
pub fn default_mode_selector_pos(cage: &WindowCage) -> (i32, i32) {
    let hud = blender_mode_hud_rect(cage);
    cage.clamp_app_point(hud.left + 84, hud.top + 18)
}

/// Screen position and OCR text returned when locating a Blender UI label.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UiLabelHit {
    pub pos: (i32, i32),
    pub text: String,
}

/// Scans horizontal 28px OCR strips inside `search_rect` using `VisionGpuEngine::recognize_text_strip`
/// to locate the physical screen `(x, y)` center of a UI menu/dropdown label (e.g. `"File"`, `"New"`,
/// `"Sculpting"`, `"Sculpt Mode"`, `"Don't Save"`). Returns `None` if OCR is offline or label not seen.
pub fn locate_ui_label_in_rect<C: ViewportCapturer + ?Sized>(
    capturer: &C,
    cage: &WindowCage,
    search_rect: ScreenRect,
    keywords: &[&str],
    mut vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<Option<UiLabelHit>, MotorError> {
    let Some(img) = capturer.capture_app_subrect(cage, search_rect)? else {
        return Ok(None);
    };
    let Some(v) = vision_gpu.take() else {
        return Ok(None);
    };
    if !v.has_onnx_ocr() || img.height() < 16 || img.width() < 24 {
        return Ok(None);
    }

    let h = img.height();
    let w = img.width();
    let band_h = 28u32.min(h);
    let stride = 16u32;
    let mut y0 = 0u32;
    while y0 < h {
        let actual_y = y0.min(h.saturating_sub(band_h));
        let crop = image::imageops::crop_imm(&img, 0, actual_y, w, band_h).to_image();
        if let Some(txt) = v.recognize_text_strip(&crop) {
            let norm = normalize_key(&txt);
            let compact: String = norm.chars().filter(|c| !c.is_whitespace()).collect();
            let total_norm_chars = norm.chars().count().max(1);
            let mut matched_frac: Option<f32> = None;
            for kw in keywords {
                let k = normalize_key(kw);
                if k.is_empty() {
                    continue;
                }
                if let Some(byte_pos) = norm.find(&k) {
                    let start_ch = norm[..byte_pos].chars().count();
                    let kw_len = k.chars().count().max(1);
                    let center_ch = start_ch as f32 + (kw_len as f32) * 0.5;
                    matched_frac = Some((center_ch / total_norm_chars as f32).clamp(0.12, 0.88));
                    break;
                }
                let kc: String = k.chars().filter(|c| !c.is_whitespace()).collect();
                if let Some(byte_pos) = compact.find(&kc) {
                    let total_c = compact.chars().count().max(1);
                    let start_ch = compact[..byte_pos].chars().count();
                    let kw_len = kc.chars().count().max(1);
                    let center_ch = start_ch as f32 + (kw_len as f32) * 0.5;
                    matched_frac = Some((center_ch / total_c as f32).clamp(0.12, 0.88));
                    break;
                }
            }
            if let Some(frac) = matched_frac {
                let cx = search_rect.left + ((w as f32) * frac).round() as i32;
                let cy = search_rect.top + actual_y as i32 + (band_h as i32 / 2);
                return Ok(Some(UiLabelHit {
                    pos: cage.clamp_app_point(cx, cy),
                    text: txt,
                }));
            }
        }
        if actual_y + band_h >= h {
            break;
        }
        y0 = y0.saturating_add(stride);
    }
    Ok(None)
}

/// Computes the top-left 3D Viewport header & active-object HUD rectangle inside `cage.full_app_rect`
/// (skipping the top ~3% Blender workspace-tab bar so `"Sculpting"` tab text never fools mode detection!).
pub fn blender_mode_hud_rect(cage: &WindowCage) -> ScreenRect {
    let app = cage.full_app_rect;
    let top_skip = ((app.height() as f32) * 0.028).round().clamp(22.0, 48.0) as i32;
    let w = ((app.width() as f32) * 0.26).round().clamp(160.0, 420.0) as i32;
    let h = ((app.height() as f32) * 0.12).round().clamp(72.0, 160.0) as i32;
    let top = (app.top + top_skip).min(app.bottom.saturating_sub(32));
    ScreenRect {
        left: app.left,
        top,
        right: (app.left + w).min(app.right),
        bottom: (top + h).min(app.bottom),
    }
}

/// Computes the left vertical T-panel toolbar strip where Sculpt Mode renders colorful round brush icons
/// vs Object Mode's minimal monochrome icons.
pub fn blender_left_toolbar_rect(cage: &WindowCage) -> ScreenRect {
    let app = cage.full_app_rect;
    let w = ((app.width() as f32) * 0.08).round().max(48.0) as i32;
    let top = app.top + ((app.height() as f32) * 0.12).round() as i32;
    let bottom = (app.top + ((app.height() as f32) * 0.78).round() as i32).min(app.bottom);
    ScreenRect {
        left: app.left,
        top,
        right: (app.left + w).min(app.right),
        bottom: bottom.max(top + 32).min(app.bottom),
    }
}

/// Classifies OCR text observed in Blender's top-left viewport HUD (`Object Mode`, `Armature`, `Sculpt Mode`).
/// Explicitly ignores Blender's top workspace tab `"Sculpting"` so it NEVER falsely confirms `Sculpt Mode`!
/// Handles compact Blender 5.3 OCR strings like `"ObjectModeView"` / `"SculptModevView"` / `"DrawSize"`.
pub fn classify_mode_from_hud_text(raw_text: &str) -> DetectedBlenderMode {
    let norm = normalize_key(raw_text);
    if norm.is_empty() {
        return DetectedBlenderMode::Unknown;
    }
    let compact: String = norm.chars().filter(|c| !c.is_whitespace()).collect();
    if norm.contains("armature")
        || norm.contains("pose mode")
        || norm.contains("pose")
        || compact.contains("armature")
    {
        return DetectedBlenderMode::ArmatureDetected;
    }
    if norm.contains("object mode")
        || compact.contains("objectmode")
        || compact.contains("obiectmode")
        || norm.contains("modo objeto")
        || norm.contains("circle select")
    {
        return DetectedBlenderMode::ObjectMode;
    }
    if norm.contains("sculpt mode")
        || compact.contains("sculptmode")
        || compact.contains("drawsize")
        || norm.contains("modo esculpir")
    {
        return DetectedBlenderMode::SculptMode;
    }
    if norm.contains("object") || compact.contains("object") {
        return DetectedBlenderMode::ObjectMode;
    }
    // Accept bare "sculpt" ONLY when it is NOT merely the "sculpting" workspace tab
    let without_tab = norm.replace("sculpting", "");
    if without_tab.contains("sculpt") || without_tab.contains("esculpir") {
        return DetectedBlenderMode::SculptMode;
    }
    DetectedBlenderMode::Unknown
}

/// Measures fraction of saturated chromatic pixels in Blender's left toolbar strip
/// (Sculpt Mode has 15+ pastel/colored brush icons; Object Mode has monochrome icons).
pub fn measure_toolbar_chromatic_ratio(toolbar_img: &RgbImage) -> f32 {
    let total = (toolbar_img.width() * toolbar_img.height()).max(1) as f32;
    let mut colorful = 0u32;
    for p in toolbar_img.pixels() {
        let max_c = p[0].max(p[1]).max(p[2]);
        let min_c = p[0].min(p[1]).min(p[2]);
        if max_c >= 70 && max_c.saturating_sub(min_c) >= 36 {
            colorful += 1;
        }
    }
    (colorful as f32 / total).clamp(0.0, 1.0)
}

/// Inspects Blender's real top-left viewport HUD & left brush toolbar via GDI capture + ONNX `en_PP-OCRv3`
/// to confirm whether Blender actually entered `Sculpt Mode` (and is NOT stuck in `Object Mode` or `Armature`).
pub fn inspect_blender_mode_hud<C: ViewportCapturer + ?Sized>(
    capturer: &C,
    cage: &WindowCage,
    mut vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<ModeHudInspection, MotorError> {
    // Test hook (Win32ViewportCapturer always returns None)
    if let Some(override_text) = capturer.inspect_mode_hud_override() {
        let mode = classify_mode_from_hud_text(&override_text);
        return Ok(ModeHudInspection {
            mode,
            summary: format!("HUD='{}' -> {}", override_text.trim(), mode.as_str()),
            ocr_text: override_text,
            mode_selector_pos: Some(default_mode_selector_pos(cage)),
            sculpt_toolbar_color_ratio: if mode == DetectedBlenderMode::SculptMode {
                0.08
            } else {
                0.0
            },
        });
    }

    let hud_rect = blender_mode_hud_rect(cage);
    let mut ocr_lines = Vec::new();
    let mut detected_selector_pos: Option<(i32, i32)> = None;
    if let Some(hud_img) = capturer.capture_app_subrect(cage, hud_rect)? {
        if let Some(v) = vision_gpu.take() {
            if v.has_onnx_ocr() && hud_img.height() >= 24 && hud_img.width() >= 40 {
                // Slice top-left HUD into tight single-line overlapping horizontal strips (~32px tall)
                // tailored for single-line CTC recognizer `en_PP-OCRv3` (`Object Mode`/`Sculpt Mode`/`Armature`)
                let h = hud_img.height();
                let w = hud_img.width();
                let band_h = 32u32.min(h);
                let stride = 20u32;
                let mut y0 = 0u32;
                while y0 < h {
                    let actual_y = y0.min(h.saturating_sub(band_h));
                    let crop =
                        image::imageops::crop_imm(&hud_img, 0, actual_y, w, band_h).to_image();
                    if let Some(txt) = v.recognize_text_strip(&crop) {
                        if !txt.is_empty() {
                            if detected_selector_pos.is_none()
                                && matches!(
                                    classify_mode_from_hud_text(&txt),
                                    DetectedBlenderMode::ObjectMode
                                        | DetectedBlenderMode::SculptMode
                                )
                            {
                                let sx = hud_rect.left + 84;
                                let sy = hud_rect.top + actual_y as i32 + (band_h as i32 / 2);
                                detected_selector_pos = Some(cage.clamp_app_point(sx, sy));
                            }
                            if !ocr_lines.contains(&txt) {
                                ocr_lines.push(txt);
                            }
                        }
                    }
                    if actual_y + band_h >= h {
                        break;
                    }
                    y0 = y0.saturating_add(stride);
                }
            }
        }
    }

    let toolbar_rect = blender_left_toolbar_rect(cage);
    let sculpt_toolbar_color_ratio =
        if let Some(tb_img) = capturer.capture_app_subrect(cage, toolbar_rect)? {
            measure_toolbar_chromatic_ratio(&tb_img)
        } else {
            0.0
        };

    let ocr_text = ocr_lines.join(" | ");
    let mode = classify_mode_from_hud_text(&ocr_text);
    let summary = if ocr_text.is_empty() {
        format!(
            "modo={} (toolbar_color={:.1}%)",
            mode.as_str(),
            sculpt_toolbar_color_ratio * 100.0
        )
    } else {
        format!(
            "HUD='{}' -> {} (toolbar_color={:.1}%)",
            ocr_text,
            mode.as_str(),
            sculpt_toolbar_color_ratio * 100.0
        )
    };

    Ok(ModeHudInspection {
        mode,
        ocr_text,
        mode_selector_pos: detected_selector_pos.or_else(|| Some(default_mode_selector_pos(cage))),
        sculpt_toolbar_color_ratio,
        summary,
    })
}

/// Deterministic target silhouette proportions inferred from the natural-language `goal` (0% LLM).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GoalProportions {
    /// Ideal `width / height` ratio of the front silhouette.
    pub target_aspect: f32,
    /// Ideal fraction of viewport height occupied by the subject.
    pub target_height_fill: f32,
    /// Importance weight of bilateral X-symmetry (`0.0..=1.0`).
    pub symmetry_weight: f32,
}

impl GoalProportions {
    pub fn from_goal(goal: &str) -> Self {
        let g = normalize_key(goal);
        if g.contains("busto")
            || g.contains("cabeza")
            || g.contains("rostro")
            || g.contains("craneo")
        {
            Self {
                target_aspect: 0.74,
                target_height_fill: 0.62,
                symmetry_weight: 0.42,
            }
        } else if g.contains("cuerpo") || g.contains("personaje") || g.contains("estatua") {
            Self {
                target_aspect: 0.42,
                target_height_fill: 0.72,
                symmetry_weight: 0.40,
            }
        } else if g.contains("espada") || g.contains("arma") || g.contains("lanza") {
            Self {
                target_aspect: 0.28,
                target_height_fill: 0.70,
                symmetry_weight: 0.35,
            }
        } else {
            // General organic sculptural volume (balanced symmetric silhouette)
            Self {
                target_aspect: 0.85,
                target_height_fill: 0.58,
                symmetry_weight: 0.38,
            }
        }
    }
}

/// Auditable computer-vision evaluation of a single viewport frame (0% LLM, 0% constant scores).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VisualEvaluation {
    pub score: f32,
    pub bilateral_symmetry: f32,
    pub contour_compactness: f32,
    pub proportion_fit: f32,
    pub silhouette_coverage: f32,
    pub onnx_embedding_delta: Option<f32>,
}

/// Outcome of comparing `before_frame` vs `after_frame` across one motor stroke.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StrokeVerdict {
    /// Genuine pixel delta AND strictly improved visual score -> keep stroke & record 1 verified success.
    Accepted {
        pixel_delta: f32,
        before_score: f32,
        after_score: f32,
        score_delta: f32,
    },
    /// `pixel_delta` below threshold (stroke missed mesh or viewport unchanged) -> `score = 0.0`, no success!
    NoEvidence {
        pixel_delta: f32,
        credited_score: f32,
        reason: String,
    },
    /// Real pixel delta occurred, but `after_score <= before_score` -> revert via `Ctrl+Z` (`undo()`), no success!
    RejectedReverted {
        pixel_delta: f32,
        before_score: f32,
        after_score: f32,
        score_delta: f32,
    },
}

/// Computes exact fraction (`0.0..=1.0`) of changed pixels between two viewport frames.
/// Identical frames ALWAYS return strictly `0.0`.
pub fn compute_viewport_pixel_delta(before: &RgbImage, after: &RgbImage) -> f32 {
    measure_stroke_delta(before, after, None).viewport_delta_px
}

/// Evaluates a single Blender viewport frame with verifiable computer-vision geometry metrics:
/// - Background color estimated from the 4px viewport border ring (works for any Blender theme/shading).
/// - Foreground silhouette mask extracted via perceptual RGB distance from background.
/// - Bilateral X-symmetry IoU around silhouette horizontal center.
/// - Contour compactness (`4*pi*A / P^2`) and edge continuity.
/// - Proportion fit against `GoalProportions::from_goal(goal)`.
/// - Optional ONNX MobileNetV3 GPU embedding coherence when `vision_gpu` is loaded.
pub fn evaluate_viewport_frame(
    frame: &RgbImage,
    goal: &str,
    vision_gpu: Option<&mut VisionGpuEngine>,
) -> VisualEvaluation {
    if frame.width() < 8 || frame.height() < 8 {
        return VisualEvaluation {
            score: 0.0,
            bilateral_symmetry: 0.0,
            contour_compactness: 0.0,
            proportion_fit: 0.0,
            silhouette_coverage: 0.0,
            onnx_embedding_delta: None,
        };
    }

    let img = if frame.dimensions() == (EVAL_WIDTH, EVAL_HEIGHT) {
        frame.clone()
    } else {
        DynamicImage::ImageRgb8(frame.clone())
            .resize_exact(EVAL_WIDTH, EVAL_HEIGHT, FilterType::Triangle)
            .to_rgb8()
    };
    let w = img.width() as usize;
    let h = img.height() as usize;

    // 1. Estimate per-row background RGB via 3-row x 6-border-pixel median:
    //    handles BOTH flat Solid & vertical-gradient Blender themes AND ignores 1px red/green
    //    orthographic axis lines (`Numpad 1/3`) crossing the viewport margin!
    let mut row_bg = vec![[0i32; 3]; h];
    let border_xs = [
        0usize,
        1,
        2,
        w.saturating_sub(3),
        w.saturating_sub(2),
        w.saturating_sub(1),
    ];
    let mut rs = Vec::with_capacity(18);
    let mut gs = Vec::with_capacity(18);
    let mut bs = Vec::with_capacity(18);
    for (y, bg_slot) in row_bg.iter_mut().enumerate() {
        rs.clear();
        gs.clear();
        bs.clear();
        let y_lo = y.saturating_sub(1);
        let y_hi = (y + 1).min(h - 1);
        for ry in y_lo..=y_hi {
            for &x in &border_xs {
                if x < w {
                    let p = img.get_pixel(x as u32, ry as u32);
                    rs.push(p[0] as i32);
                    gs.push(p[1] as i32);
                    bs.push(p[2] as i32);
                }
            }
        }
        rs.sort_unstable();
        gs.sort_unstable();
        bs.sort_unstable();
        let mid = rs.len() / 2;
        *bg_slot = [rs[mid], gs[mid], bs[mid]];
    }

    // 2. Extract foreground silhouette mask + bounding box
    let mut mask = vec![false; w * h];
    let mut fg_area = 0usize;
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut sum_x = 0usize;

    for (y, bg) in row_bg.iter().enumerate() {
        for x in 0..w {
            let p = img.get_pixel(x as u32, y as u32);
            let dr = (p[0] as i32 - bg[0]).abs();
            let dg = (p[1] as i32 - bg[1]).abs();
            let db = (p[2] as i32 - bg[2]).abs();
            if dr + dg + db > 28 {
                mask[y * w + x] = true;
                fg_area += 1;
                sum_x += x;
                min_x = min_x.min(x);
                max_x = max_x.max(x);
                min_y = min_y.min(y);
                max_y = max_y.max(y);
            }
        }
    }

    let coverage = fg_area as f32 / (w * h) as f32;
    if fg_area < 24 || coverage < 0.002 || max_x <= min_x || max_y <= min_y {
        return VisualEvaluation {
            score: 0.0,
            bilateral_symmetry: 0.0,
            contour_compactness: 0.0,
            proportion_fit: 0.0,
            silhouette_coverage: coverage,
            onnx_embedding_delta: None,
        };
    }

    // 3. Bilateral X-symmetry IoU reflected around silhouette horizontal centroid
    let cx2 = ((sum_x as f32 / fg_area as f32) * 2.0).round() as isize;
    let mut sym_inter = 0usize;
    let mut sym_union = 0usize;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            let cur = mask[y * w + x];
            let mx = cx2 - x as isize;
            let mirrored = if mx >= 0 && (mx as usize) < w {
                mask[y * w + mx as usize]
            } else {
                false
            };
            if cur && mirrored {
                sym_inter += 1;
            }
            if cur || mirrored {
                sym_union += 1;
            }
        }
    }
    let bilateral_symmetry = if sym_union > 0 {
        (sym_inter as f32 / sym_union as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // 4. Contour compactness & continuity: isoperimetric quotient `4 * pi * A / P^2`
    //    (smooth organic forms score high; jagged fragmented scatter scores low)
    let mut boundary_px = 0usize;
    let mut smooth_boundary_px = 0usize;
    for y in min_y..=max_y {
        for x in min_x..=max_x {
            if !mask[y * w + x] {
                continue;
            }
            let up = y > 0 && mask[(y - 1) * w + x];
            let dn = y + 1 < h && mask[(y + 1) * w + x];
            let lf = x > 0 && mask[y * w + (x - 1)];
            let rt = x + 1 < w && mask[y * w + (x + 1)];
            let n4 = usize::from(up) + usize::from(dn) + usize::from(lf) + usize::from(rt);
            if n4 < 4 {
                boundary_px += 1;
                if n4 >= 2 {
                    smooth_boundary_px += 1;
                }
            }
        }
    }
    let isoperimetric = if boundary_px > 0 {
        let p = boundary_px as f32;
        ((4.0 * std::f32::consts::PI * fg_area as f32) / (p * p)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let contour_continuity = if boundary_px > 0 {
        (smooth_boundary_px as f32 / boundary_px as f32).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let contour_compactness = (isoperimetric * 0.55 + contour_continuity * 0.45).clamp(0.0, 1.0);

    // 5. Goal proportion fit (aspect ratio + height occupancy)
    let target = GoalProportions::from_goal(goal);
    let bw = (max_x - min_x + 1) as f32;
    let bh = (max_y - min_y + 1) as f32;
    let actual_aspect = bw / bh.max(1.0);
    let aspect_err = ((actual_aspect - target.target_aspect).abs() / target.target_aspect.max(0.2))
        .clamp(0.0, 1.0);
    let aspect_score = 1.0 - aspect_err;

    let actual_fill = bh / h as f32;
    let fill_err = ((actual_fill - target.target_height_fill).abs()
        / target.target_height_fill.max(0.2))
    .clamp(0.0, 1.0);
    let fill_score = 1.0 - fill_err;
    let proportion_fit = (aspect_score * 0.65 + fill_score * 0.35).clamp(0.0, 1.0);

    // 6. Optional live GPU ONNX embedding readout (when MobileNetV3 session is active)
    let onnx_embedding_delta = vision_gpu
        .filter(|v| v.has_onnx_vision())
        .map(|v| v.analyze_frame(0, &img, &[]).embedding_delta);

    let w_sym = target.symmetry_weight;
    let w_comp = 0.28;
    let w_prop = (1.0 - w_sym - w_comp).max(0.15);
    let raw_score =
        (bilateral_symmetry * w_sym + contour_compactness * w_comp + proportion_fit * w_prop)
            / (w_sym + w_comp + w_prop);

    VisualEvaluation {
        score: raw_score.clamp(0.0, 1.0),
        bilateral_symmetry,
        contour_compactness,
        proportion_fit,
        silhouette_coverage: coverage,
        onnx_embedding_delta,
    }
}

/// Evaluates whether a sculpt stroke produced genuine measurable improvement:
/// - `pixel_delta < min_pixel_delta` -> strictly `NoEvidence` with `credited_score = 0.0`!
/// - `after_eval.score > before_eval.score` -> `Accepted`!
/// - `after_eval.score <= before_eval.score` -> `RejectedReverted` (caller MUST invoke `undo()`)!
pub fn judge_stroke_frames(
    before: &RgbImage,
    after: &RgbImage,
    goal: &str,
    min_pixel_delta: f32,
    _vision_gpu: Option<&mut VisionGpuEngine>,
) -> StrokeVerdict {
    use super::{score_against_target, Silhouette, ViewportAngle};
    let view = ViewportAngle::Front;
    let target = Silhouette::canonical(goal, view);
    let current = Silhouette::from_viewport(before);
    let region = current.as_ref().and_then(|s| s.region());
    let delta = measure_stroke_delta(before, after, region.as_ref());
    let evaluate = |s: &Silhouette| score_against_target(s, &target, view);
    judge_target_delta(
        min_pixel_delta,
        delta,
        current.as_ref().map(evaluate),
        Silhouette::from_viewport(after).as_ref().map(evaluate),
    )
}

/// The public frame comparison retains its historical 0.35% floor. It has
/// neither a planned stroke scale nor a guaranteed parked cursor.
pub(super) fn judge_target_delta(
    min_pixel_delta: f32,
    delta: StrokeDelta,
    before: Option<super::SilhouetteScore>,
    after: Option<super::SilhouetteScore>,
) -> StrokeVerdict {
    judge_with_threshold(
        min_pixel_delta.max(MIN_ROI_PIXEL_DELTA),
        delta,
        before,
        after,
    )
}

/// Only for the paired, cursor-parked observations of a guided stroke.
/// Choose the phase from the pre-stroke geometry. A macro stroke cannot
/// qualify as refinement just by crossing 0.86 IoU in its final frame,
/// while corroborated silhouette gains (`Δiou >= +0.0005` & `Δcontorno > 0`)
/// are accepted down to `0.14%` in macro (`escala 1.00`) and `0.08%` in fine.
pub(super) fn guided_threshold(
    stroke_scale: f32,
    before: Option<super::SilhouetteScore>,
    after: Option<super::SilhouetteScore>,
) -> f32 {
    const MACRO: f32 = 0.0025;
    const CORROBORATED_MACRO: f32 = 0.0014;
    const FINE: f32 = 0.0012;
    const CORROBORATED_FINE: f32 = 0.0008;
    const FINE_IOU: f32 = 0.86;
    let fine = stroke_scale < 0.75 || before.is_some_and(|a| a.iou >= FINE_IOU);
    let corroborated = before
        .zip(after)
        .is_some_and(|(a, b)| b.iou >= a.iou + 0.0005 && b.contour > a.contour);
    match (fine, corroborated) {
        (true, true) => CORROBORATED_FINE,
        (true, false) => FINE,
        (false, true) => CORROBORATED_MACRO,
        (false, false) => MACRO,
    }
}

pub(super) fn judge_guided_delta(
    stroke_scale: f32,
    delta: StrokeDelta,
    before: Option<super::SilhouetteScore>,
    after: Option<super::SilhouetteScore>,
) -> StrokeVerdict {
    let threshold = guided_threshold(stroke_scale, before, after);
    judge_with_threshold(threshold, delta, before, after)
}

/// Both measurements share the same target, scale convention and view.
fn judge_with_threshold(
    threshold: f32,
    delta: StrokeDelta,
    before: Option<super::SilhouetteScore>,
    after: Option<super::SilhouetteScore>,
) -> StrokeVerdict {
    let pixel_delta = delta.roi_delta_px;
    if !pixel_delta.is_finite() || pixel_delta < threshold || before.is_none() {
        return StrokeVerdict::NoEvidence {
            pixel_delta,
            credited_score: 0.0,
            reason: format!(
                "evidencia insuficiente en ROI ({:.3}%, mínimo {:.3}%), viewport_delta_px={:.3}%",
                pixel_delta * 100.0,
                threshold * 100.0,
                delta.viewport_delta_px * 100.0
            ),
        };
    }

    let before_score = before.map_or(0.0, |m| m.score);
    let after_score = after.map_or(0.0, |m| m.score);
    let score_delta = after_score - before_score;

    if after_score > before_score {
        StrokeVerdict::Accepted {
            pixel_delta,
            before_score,
            after_score,
            score_delta,
        }
    } else {
        StrokeVerdict::RejectedReverted {
            pixel_delta,
            before_score,
            after_score,
            score_delta,
        }
    }
}

#[cfg(test)]
#[path = "guided_threshold_tests.rs"]
mod guided_threshold_tests;

/// Native Windows GDI `BitBlt` capturer reading strictly bounded Blender regions into RAM (0 disk files).
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32ViewportCapturer;

#[cfg(windows)]
impl Win32ViewportCapturer {
    fn capture_rect_gdi(rect: ScreenRect) -> Result<RgbImage, MotorError> {
        use std::mem::size_of;
        use windows_sys::Win32::Foundation::HWND;
        use windows_sys::Win32::Graphics::Gdi::{
            BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
            GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB,
            DIB_RGB_COLORS, SRCCOPY,
        };

        const CAPTUREBLT: u32 = 0x4000_0000;
        crate::hands::win32::ensure_dpi_aware();
        let width = rect.width();
        let height = rect.height();
        if width <= 0 || height <= 0 {
            return Err(MotorError::CaptureFailed(
                "Rectangulo de viewport invalido para captura GDI.".to_string(),
            ));
        }

        // SAFETY: Standard Win32 GDI BitBlt strictly inside `rect`, freeing every GDI handle.
        unsafe {
            let screen_dc = GetDC(std::ptr::null_mut() as HWND);
            if screen_dc.is_null() {
                return Err(MotorError::CaptureFailed(
                    "GetDC(NULL) fallo capturando viewport.".to_string(),
                ));
            }
            let mem_dc = CreateCompatibleDC(screen_dc);
            if mem_dc.is_null() {
                ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);
                return Err(MotorError::CaptureFailed(
                    "CreateCompatibleDC fallo capturando viewport.".to_string(),
                ));
            }
            let bmp = CreateCompatibleBitmap(screen_dc, width, height);
            if bmp.is_null() {
                DeleteDC(mem_dc);
                ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);
                return Err(MotorError::CaptureFailed(
                    "CreateCompatibleBitmap fallo capturando viewport.".to_string(),
                ));
            }
            let old_obj = SelectObject(mem_dc, bmp);

            let blt_ok = BitBlt(
                mem_dc,
                0,
                0,
                width,
                height,
                screen_dc,
                rect.left,
                rect.top,
                SRCCOPY | CAPTUREBLT,
            );

            let mut bmi = BITMAPINFO {
                bmiHeader: BITMAPINFOHEADER {
                    biSize: size_of::<BITMAPINFOHEADER>() as u32,
                    biWidth: width,
                    biHeight: -height,
                    biPlanes: 1,
                    biBitCount: 32,
                    biCompression: BI_RGB,
                    biSizeImage: 0,
                    biXPelsPerMeter: 0,
                    biYPelsPerMeter: 0,
                    biClrUsed: 0,
                    biClrImportant: 0,
                },
                bmiColors: [std::mem::zeroed(); 1],
            };

            let mut bgra = vec![0u8; (width as usize) * (height as usize) * 4];
            let lines = if blt_ok != 0 {
                GetDIBits(
                    mem_dc,
                    bmp,
                    0,
                    height as u32,
                    bgra.as_mut_ptr() as *mut _,
                    &mut bmi,
                    DIB_RGB_COLORS,
                )
            } else {
                0
            };

            SelectObject(mem_dc, old_obj);
            DeleteObject(bmp);
            DeleteDC(mem_dc);
            ReleaseDC(std::ptr::null_mut() as HWND, screen_dc);

            if blt_ok == 0 || lines == 0 {
                return Err(MotorError::CaptureFailed(
                    "BitBlt/GetDIBits no pudo leer el viewport de Blender.".to_string(),
                ));
            }

            let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
            for px in bgra.chunks_exact(4) {
                rgb.push(px[2]);
                rgb.push(px[1]);
                rgb.push(px[0]);
            }

            RgbImage::from_raw(width as u32, height as u32, rgb).ok_or_else(|| {
                MotorError::CaptureFailed("Error construyendo RgbImage del viewport.".to_string())
            })
        }
    }
}

#[cfg(windows)]
impl ViewportCapturer for Win32ViewportCapturer {
    fn capture_viewport(&self, cage: &ViewportCage) -> Result<RgbImage, MotorError> {
        Self::capture_rect_gdi(cage.viewport_rect)
    }

    fn capture_app_subrect(
        &self,
        cage: &WindowCage,
        rect: ScreenRect,
    ) -> Result<Option<RgbImage>, MotorError> {
        let clamped = ScreenRect {
            left: rect
                .left
                .clamp(cage.full_app_rect.left, cage.full_app_rect.right),
            top: rect
                .top
                .clamp(cage.full_app_rect.top, cage.full_app_rect.bottom),
            right: rect
                .right
                .clamp(cage.full_app_rect.left, cage.full_app_rect.right),
            bottom: rect
                .bottom
                .clamp(cage.full_app_rect.top, cage.full_app_rect.bottom),
        };
        if clamped.width() < 16 || clamped.height() < 16 {
            return Ok(None);
        }
        Self::capture_rect_gdi(clamped).map(Some)
    }
}

#[cfg(not(windows))]
impl ViewportCapturer for Win32ViewportCapturer {
    fn capture_viewport(&self, _cage: &ViewportCage) -> Result<RgbImage, MotorError> {
        Err(MotorError::CaptureFailed(
            "Captura GDI del viewport solo disponible en Windows.".to_string(),
        ))
    }
}

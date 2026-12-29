//! Read the active sculpt mesh count from the statistics overlay.
//! An unreadable or contradictory count must never mean "low density".
use super::{MotorError, ScreenRect, UIElement, UIStateSnapshot, ViewportCapturer, WindowCage};
use crate::core::senses::vision_gpu::VisionGpuEngine;
use image::RgbImage;

pub(super) const DENSE_VERTICES: u64 = 10_000;

/// Accept plain integers and consistent groups of three. In particular, a
/// clipped group or a selection ratio is not a safe lower bound for remeshing.
fn count(text: &str) -> Option<u64> {
    let text = text.trim();
    if text.starts_with('0') {
        return None;
    }
    let mut separator = None;
    let mut digits = 0;
    let mut value = 0_u64;
    for ch in text.chars() {
        if matches!(ch, ',' | '.' | ' ' | '\u{a0}' | '\u{202f}') {
            if !(1..=3).contains(&digits) || separator.is_some_and(|s| s != ch || digits != 3) {
                return None;
            }
            separator = Some(ch);
            digits = 0;
        } else {
            value = value
                .checked_mul(10)?
                .checked_add(u64::from(ch.to_digit(10)?))?;
            digits += 1;
        }
    }
    (digits > 0 && (separator.is_none() || digits == 3)).then_some(value)
}

fn suffix(label: &str) -> Option<&str> {
    let label = label.trim();
    let end = label
        .find(|ch: char| !ch.is_alphabetic())
        .unwrap_or(label.len());
    match label[..end].to_lowercase().as_str() {
        "vertices" | "vértices" => {
            let rest = label[end..].trim_start();
            Some(rest.strip_prefix(':').unwrap_or(rest).trim())
        }
        _ => None,
    }
}

/// The OCR engine can split the label and its right-aligned value into
/// separate boxes, and overlapping OCR tiles can repeat a row. Only pair
/// boxes on the same baseline, never the Faces/Edges row immediately below.
fn vertex_row(elements: &[UIElement], app: ScreenRect) -> Option<(&UIElement, Option<u64>)> {
    let mut anchor: Option<&UIElement> = None;
    let mut reading = None;
    let same_row = |a: &UIElement, b: &UIElement| (a.ny - b.ny).abs() * app.height() as f32 <= 6.0;
    for label in elements
        .iter()
        .filter(|e| (0.0..=0.40).contains(&e.nx) && (0.04..=0.50).contains(&e.ny))
    {
        let Some(rest) = suffix(&label.label) else {
            continue;
        };
        if anchor.is_some_and(|other| !same_row(label, other)) {
            return None;
        }
        anchor = Some(label);
        if !rest.is_empty() {
            let value = count(rest)?;
            if reading.replace(value).is_some_and(|old| old != value) {
                return None;
            }
            continue;
        }
        for right in elements {
            let dx = (right.nx - label.nx) * app.width() as f32;
            if !same_row(label, right) || !(12.0..=240.0).contains(&dx) {
                continue;
            }
            if let Some(value) = count(&right.label) {
                if reading.replace(value).is_some_and(|old| old != value) {
                    return None;
                }
            }
        }
    }
    Some((anchor?, reading))
}

/// A tile that drops a leading digit could demote a dense mesh. Require
/// agreement with the full row before allowing a low count. For an isolated
/// single digit absent from the tiles, use two different OCR line heights.
fn confirm_row(
    reading: Option<u64>,
    row: &RgbImage,
    mut recognize: impl FnMut(&RgbImage) -> Option<String>,
) -> Option<u64> {
    let mut read = |image| count(suffix(&recognize(image)?)?);
    let value = read(row)?;
    let other = match reading {
        Some(n) => n,
        None => {
            let inset = row.height() / 12;
            let inner =
                image::imageops::crop_imm(row, 0, inset, row.width(), row.height() - inset * 2);
            read(&inner.to_image())?
        }
    };
    (value == other).then_some(value)
}

pub(super) fn read_vertices<C: ViewportCapturer + ?Sized>(
    capturer: &C,
    cage: &WindowCage,
    state: &UIStateSnapshot,
    vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<Option<u64>, MotorError> {
    let app = cage.full_app_rect;
    let Some((label, reading)) = vertex_row(&state.ocr_elements, app) else {
        return Ok(None);
    };
    if reading.is_some_and(|value| value >= DENSE_VERTICES) {
        return Ok(reading);
    }
    let Some(engine) = vision_gpu.filter(|v| v.has_onnx_ocr()) else {
        return Ok(reading);
    };
    let x = app.left + (label.nx * app.width() as f32).round() as i32;
    let y = (label.ny * app.height() as f32).round() as i32;
    // The offset below the top bar scales with Blender's UI font size.
    let half_height = (y / 20).clamp(8, 30);
    let rect = ScreenRect {
        left: (x - y / 6).max(app.left),
        right: (x + 3 * y / 4).min(app.right),
        top: (app.top + y - half_height).max(app.top),
        bottom: (app.top + y + half_height).min(app.bottom),
    };
    let Some(crop) = capturer.capture_app_subrect(cage, rect)? else {
        return Ok(None);
    };
    if crop.dimensions() != (rect.width() as u32, rect.height() as u32) {
        return Err(MotorError::CaptureFailed(
            "Cambió el tamaño del HUD de estadísticas".into(),
        ));
    }
    Ok(confirm_row(reading, &crop, |img| {
        engine.recognize_text_strip(img)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observed(rows: &[(&str, f32, f32)]) -> Option<u64> {
        let app = ScreenRect {
            left: 0,
            top: 0,
            right: 2000,
            bottom: 1000,
        };
        let elements: Vec<_> = rows
            .iter()
            .map(|&(text, nx, ny)| UIElement {
                label: text.to_owned(),
                nx,
                ny,
            })
            .collect();
        vertex_row(&elements, app)?.1
    }

    #[test]
    fn v395_vertices_hud_accepts_only_unambiguous_counts() {
        for (text, expected) in [
            ("Vertices 8", 8),
            ("Vertices 2,048", 2048),
            ("Vertices 24,578", 24578),
            ("VÉRTICES: 24.578", 24578),
            ("Vertices10000", 10000),
            ("Vertices 1\u{202f}234\u{202f}567", 1234567),
        ] {
            assert_eq!(observed(&[(text, 0.12, 0.14)]), Some(expected), "{text}");
        }
        for text in [
            "Faces 8",
            "Vertices 8/24,578",
            "Vertices 0",
            "Vertices 12,34",
            "Vertices 1.234,567",
            "Vertices 24,57O",
            "Vertices 18446744073709551616",
            "Vertices 8 Faces 6",
            "Active Vertices 8",
        ] {
            assert_eq!(observed(&[(text, 0.12, 0.14)]), None, "{text}");
        }
    }

    #[test]
    fn v395_vertices_ocr_pairs_the_correct_row_and_rejects_conflicts() {
        let mut rows = vec![
            ("Vertices", 0.06, 0.16),
            ("Faces", 0.06, 0.18),
            ("2,048", 0.11, 0.18),
            ("8", 0.02, 0.16),
            ("Vertices 8", 0.85, 0.16),
        ];
        assert_eq!(observed(&rows), None);
        rows.extend([("24,578", 0.11, 0.163), ("24578", 0.11, 0.16)]);
        assert_eq!(observed(&rows), Some(24578));
        rows.push(("8", 0.11, 0.16));
        assert_eq!(observed(&rows), None);
    }

    #[test]
    fn v395_vertices_low_reading_requires_whole_row_agreement() {
        let row = RgbImage::new(250, 28);
        assert_eq!(
            confirm_row(Some(4578), &row, |_| Some("Vertices24,578".into())),
            None
        );
        assert_eq!(
            confirm_row(Some(1490), &row, |_| Some("Vertices1.490".into())),
            Some(1490)
        );
        assert_eq!(
            confirm_row(None, &row, |_| Some("Vertices8".into())),
            Some(8)
        );
        assert_eq!(
            confirm_row(None, &row, |img| {
                Some(
                    if img.height() == 28 {
                        "Vertices8"
                    } else {
                        "Vertices6"
                    }
                    .into(),
                )
            }),
            None
        );
    }
}

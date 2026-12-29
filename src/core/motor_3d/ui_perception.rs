//! UI observations use one full client frame. Geometry is only used for targeting,
//! never as part of a recognized state's identity.

use super::eyes::ViewportCapturer;
#[cfg(test)]
use super::ui_graph::UIMode;
use super::ui_graph::{UIElement, UIStateSnapshot};
use super::ui_regions::{prioritize, toolbar_color_active};
use super::window_cage::{MotorError, WindowCage};
use crate::core::senses::vision_gpu::VisionGpuEngine;
use image::{GrayImage, RgbImage};
#[cfg(test)]
use sha2::{Digest, Sha256};

pub fn observe_ui<C: ViewportCapturer + ?Sized>(
    app_id: &str,
    capturer: &C,
    cage: &WindowCage,
    vision_gpu: Option<&mut VisionGpuEngine>,
) -> Result<UIStateSnapshot, MotorError> {
    observe_after_action(app_id, capturer, cage, vision_gpu, None)
}

pub(super) fn observe_after_action<C: ViewportCapturer + ?Sized>(
    app_id: &str,
    capturer: &C,
    cage: &WindowCage,
    vision_gpu: Option<&mut VisionGpuEngine>,
    menu: Option<(f32, f32)>,
) -> Result<UIStateSnapshot, MotorError> {
    let app_id = app_id.trim().to_ascii_lowercase();
    let rect = cage.full_app_rect;
    if app_id.is_empty() || !rect.is_valid() {
        return Err(MotorError::InvalidConfig(
            "Aplicación o ventana UI inválida".into(),
        ));
    }
    #[cfg(test)]
    if let Some(text) = capturer.inspect_mode_hud_override() {
        let elements = text
            .split('|')
            .map(|part| {
                let (name, nx, ny) = match part.trim().split_once('@') {
                    Some((label, point)) => {
                        let (x, y) = point.split_once(',').expect("fixture x,y");
                        (
                            label.trim(),
                            x.parse().expect("fixture x"),
                            y.parse().expect("fixture y"),
                        )
                    }
                    None => (part.trim(), 0.12, 0.14),
                };
                UIElement {
                    label: name.to_owned(),
                    nx,
                    ny,
                }
            })
            .collect();
        return Ok(UIStateSnapshot::from_ocr(
            app_id,
            elements,
            rect.height() as u32,
            false,
        ));
    }

    let frame = capturer.capture_app_subrect(cage, rect)?.ok_or_else(|| {
        MotorError::CaptureFailed("Falta la captura de la ventana completa".into())
    })?;
    if frame.dimensions() != (rect.width() as u32, rect.height() as u32) {
        return Err(MotorError::CaptureFailed(
            "La ventana cambió durante la captura UI".into(),
        ));
    }
    let gray = image::imageops::grayscale(&frame);
    let pixels = gray.as_raw();
    if pixels.iter().all(|&v| v.abs_diff(pixels[0]) < 4) {
        return Err(MotorError::CaptureFailed("Captura UI sin contraste".into()));
    }
    let elements = match vision_gpu {
        Some(engine) if engine.has_onnx_ocr() => {
            read_elements_in_regions(&frame, &gray, menu, |crop| {
                engine.recognize_text_strip(crop)
            })
        }
        _ => Vec::new(),
    };
    Ok(UIStateSnapshot::from_ocr(
        app_id,
        elements,
        frame.height(),
        toolbar_color_active(&frame),
    ))
}

// Isolate short, high-contrast lines for the existing single-line CTC recognizer.
// Overlapping columns keep labels crossing a tile boundary intact. A straight
// panel divider alone cannot meet the minimum number of edges per scanline.
#[derive(Clone, Copy)]
pub(super) struct TextBox {
    pub(super) x: u32,
    pub(super) y: u32,
    pub(super) w: u32,
    pub(super) h: u32,
}

pub(super) fn text_boxes(img: &GrayImage) -> Vec<TextBox> {
    const TILE: usize = 320;
    let (width, height) = (img.width() as usize, img.height() as usize);
    let rows: Vec<_> = img.as_raw().chunks_exact(width).collect();
    let mut boxes = Vec::new();
    let edge = |row: &[u8], x: usize| row[x].abs_diff(row[x - 1]) >= 40;
    for left in (0..width).step_by(TILE / 2) {
        let right = (left + TILE).min(width);
        let mut first = 0;
        let mut last = 0;
        for y in 0..=height {
            if y < height
                && (left + 1..right)
                    .filter(|&x| edge(rows[y], x))
                    .take(5)
                    .count()
                    >= 5
            {
                if last == 0 {
                    first = y;
                }
                last = y + 1;
                continue;
            }
            if last == 0 || (y < height && y < last + 2) {
                continue;
            }
            let h = last - first;
            if (6..=36).contains(&h) {
                let mut start = 0;
                let mut end = 0;
                for x in left + 1..=right {
                    if x < right && rows[first..last].iter().any(|row| edge(row, x)) {
                        if end == 0 {
                            start = x;
                        }
                        end = x + 1;
                    } else if end > 0 && (x == right || x >= end + (h * 2 / 3).clamp(6, 14)) {
                        let w = end - start;
                        if w >= h
                            && w <= 18 * h
                            && (start > left + 2 || left == 0)
                            && (end + 2 < right || right == width)
                        {
                            let x0 = start.saturating_sub(4);
                            let y0 = first.saturating_sub(3);
                            boxes.push(TextBox {
                                x: x0 as u32,
                                y: y0 as u32,
                                w: ((end + 4).min(width) - x0) as u32,
                                h: ((last + 3).min(height) - y0) as u32,
                            });
                        }
                        end = 0;
                    }
                }
            }
            last = 0;
        }
        if right == width {
            break;
        }
    }
    boxes.sort_unstable_by_key(|b| (b.y, b.x, b.w, b.h));
    boxes.dedup_by_key(|b| (b.x, b.y, b.w, b.h));
    boxes
}

#[cfg(test)]
fn read_elements(
    frame: &RgbImage,
    gray: &GrayImage,
    recognize: impl FnMut(&RgbImage) -> Option<String>,
) -> Vec<UIElement> {
    read_elements_in_regions(frame, gray, None, recognize)
}

fn read_elements_in_regions(
    frame: &RgbImage,
    gray: &GrayImage,
    menu: Option<(f32, f32)>,
    mut recognize: impl FnMut(&RgbImage) -> Option<String>,
) -> Vec<UIElement> {
    let mut elements = Vec::new();
    let mut boxes = text_boxes(gray);
    // A full tile crosses the tool icons and the scene behind the popup.
    // Their edges can join several adjacent menu rows. Segment the selector
    // column independently too. These are search bounds, never click points.
    let (w, h) = gray.dimensions();
    let selector_y = menu.filter(|p| p.1 < 0.20).map(|p| p.1 * h as f32);
    let row = selector_y.unwrap_or((h as f32 / 22.0).clamp(36.0, 96.0));
    let left = ((row * 1.35).round() as u32).min(w);
    let width = ((row * 3.25).round() as u32).min(w - left);
    if width >= 60 {
        let column =
            image::imageops::crop_imm(gray, left, 0, width, h.min((row * 7.0) as u32)).to_image();
        for mut b in text_boxes(&column) {
            b.x += left;
            boxes.push(b);
        }
        boxes.sort_unstable_by_key(|b| (b.x, b.y, b.w, b.h));
        boxes.dedup_by_key(|b| (b.x, b.y, b.w, b.h));
    }
    prioritize(&mut boxes, frame.width(), frame.height(), menu);
    for b in boxes.into_iter().take(80) {
        let crop = image::imageops::crop_imm(frame, b.x, b.y, b.w, b.h).to_image();
        let Some(text) = recognize(&crop) else {
            continue;
        };
        let label = text.trim();
        if label.is_empty() || label.chars().any(char::is_control) {
            continue;
        }
        elements.push(UIElement {
            label: label.to_string(),
            nx: (b.x as f32 + b.w as f32 / 2.0) / frame.width() as f32,
            ny: (b.y as f32 + b.h as f32 / 2.0) / frame.height() as f32,
        });
    }
    elements
}

// Regression fixtures keep the old noisy signature as input and exercise
// the same mode classifier as a real capture.
#[cfg(test)]
fn snapshot(
    app_id: String,
    elements: Vec<UIElement>,
    _visual: u64,
    height: u32,
) -> UIStateSnapshot {
    UIStateSnapshot::from_ocr(app_id, elements, height, false)
}

#[cfg(test)]
fn digest64(bytes: &[u8]) -> u64 {
    let digest = Sha256::digest(bytes);
    let mut prefix = [0; 8];
    prefix.copy_from_slice(&digest[..8]);
    u64::from_be_bytes(prefix)
}

// Historical signature, retained only for the pixel-noise regression test.
// Exclude the viewport body, status bar, changing coordinates and isolated pixels.
#[cfg(test)]
fn visual_signature(gray: &GrayImage) -> u64 {
    let mut signature = Vec::with_capacity(48);
    for y in 0..4 {
        for x in 0..12 {
            let mut samples = [0u8; 25];
            for (i, value) in samples.iter_mut().enumerate() {
                let px = (x * 5 + i as u32 % 5) * gray.width() / 60;
                let py = (y * 5 + i as u32 / 5) * gray.height() / 100;
                *value = gray.get_pixel(px, py)[0];
            }
            samples.sort_unstable();
            signature.push(samples[12] / 16);
        }
    }
    digest64(&signature)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::motor_3d::window_cage::{CageMargins, ScreenRect};
    use image::{Luma, Rgb};

    fn element(label: &str, nx: f32, ny: f32) -> UIElement {
        UIElement {
            label: label.into(),
            nx,
            ny,
        }
    }

    #[test]
    fn sculpt_requires_mode_header_and_not_a_tab_or_open_selector() {
        let tab = element("Sculpting", 0.32, 0.02);
        let object = element("ObjectModeView", 0.12, 0.06);
        let menu_item = element("Sculpt Mode", 0.14, 0.28);
        for elements in [
            vec![tab.clone()],
            vec![menu_item.clone()],
            vec![object.clone(), menu_item.clone()],
            vec![element("Delete Sculpt Mode", 0.12, 0.05)],
        ] {
            let observed = snapshot("blender".into(), elements, 917, 800);
            assert_ne!(observed.detected_mode, UIMode::SculptMode);
        }
        let object_view = snapshot("blender".into(), vec![tab, object], 1, 800);
        assert_eq!(object_view.detected_mode, UIMode::ObjectMode);
        let mode = snapshot(
            "blender".into(),
            vec![element("SculptModevView", 0.12, 0.06)],
            2,
            800,
        );
        assert_eq!(mode.detected_mode, UIMode::SculptMode);
        assert_ne!(object_view.state_id, mode.state_id);
        let resized = snapshot(
            "blender".into(),
            vec![
                element("Sculpt Mode", 0.08, 0.04),
                element("Cube.002", 0.08, 0.08),
            ],
            3,
            900,
        );
        assert_eq!(mode.state_id, resized.state_id);
    }

    #[test]
    fn recognizes_editor_modes_and_ignores_single_pixel_noise() {
        for (text, expected) in [
            ("Image Editor", UIMode::ImageEditor),
            ("UV Editor", UIMode::UvEditor),
            ("Shader Editor", UIMode::ShaderEditor),
            ("Edit Mode", UIMode::EditMode),
        ] {
            let state = snapshot("blender".into(), vec![element(text, 0.08, 0.04)], 0, 900);
            assert_eq!(state.detected_mode, expected);
        }
        let mut frame = GrayImage::from_pixel(480, 240, Luma([30]));
        let signature = visual_signature(&frame);
        frame.put_pixel(0, 0, Luma([255]));
        assert_eq!(visual_signature(&frame), signature);
        for x in 0..240 {
            for y in 0..40 {
                frame.put_pixel(x, y, Luma([80]));
            }
        }
        assert_ne!(visual_signature(&frame), signature);
    }

    #[test]
    fn locates_label_at_measured_normalized_coordinates() {
        let mut frame = RgbImage::from_pixel(1000, 800, Rgb([40; 3]));
        // Test only: high-contrast characters cross the 320 px tile boundary.
        for x in (280..360).step_by(4) {
            for y in 39..51 {
                frame.put_pixel(x, y, Rgb([210; 3]));
            }
        }
        let gray = image::imageops::grayscale(&frame);
        let labels = read_elements(&frame, &gray, |_| Some("Sculpting".into()));
        assert_eq!(labels.len(), 1);
        assert!((labels[0].nx - 0.32).abs() < 0.005);
        assert!((labels[0].ny - 45.0 / 800.0).abs() < 0.005);
    }

    struct BlankCapture;

    impl ViewportCapturer for BlankCapture {
        fn capture_viewport(&self, _: &WindowCage) -> Result<RgbImage, MotorError> {
            panic!("UI must use the entire client area")
        }

        fn capture_app_subrect(
            &self,
            cage: &WindowCage,
            rect: ScreenRect,
        ) -> Result<Option<RgbImage>, MotorError> {
            assert_eq!(rect, cage.full_app_rect);
            Ok(Some(RgbImage::new(
                rect.width() as u32,
                rect.height() as u32,
            )))
        }
    }

    #[test]
    fn blank_capture_cannot_become_a_learned_state() {
        let rect = ScreenRect {
            left: -500,
            top: 20,
            right: 500,
            bottom: 820,
        };
        let cage = WindowCage::from_client_rect(1, "Blender", rect, CageMargins::default())
            .expect("test cage");
        assert!(matches!(
            observe_ui("BLENDER", &BlankCapture, &cage, None),
            Err(MotorError::CaptureFailed(_))
        ));
    }
}

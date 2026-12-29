//! Read the active Sculpt tool header and its Remesh popover. Use the same
//! text segmentation as navigation, with a separate OCR budget for controls.
use super::*;

type Point = (i32, i32);
type Labels = Vec<(String, Point)>;

#[derive(Clone, Copy)]
enum Panel {
    Remesh,
    Voxel(Point),
    Brush,
}

fn unique(mut points: impl Iterator<Item = Point>) -> Option<Point> {
    let p = points.next()?;
    points
        .all(|q| p.0.abs_diff(q.0) <= 6 && p.1.abs_diff(q.1) <= 6)
        .then_some(p)
}

fn metres(label: &str) -> Option<f32> {
    let number = label.strip_suffix('m').unwrap_or(label);
    let Ok(v) = number.replace(',', ".").parse::<f32>() else {
        return None;
    };
    (v.is_finite() && v > 0.0).then_some(v)
}

fn voxel_field(labels: &Labels, anchor: Point) -> Option<(Point, f32)> {
    let (x, y) = unique(
        labels
            .iter()
            .filter(|(text, p)| {
                matches!(text.as_str(), "voxelsize" | "tamañodevóxel")
                    && p.1 > anchor.1
                    && p.1 - anchor.1 < 170
                    && p.0.abs_diff(anchor.0) < 300
            })
            .map(|(_, p)| *p),
    )?;
    let mut values = labels.iter().filter_map(|(s, p)| {
        let dx = p.0 - x;
        if p.1.abs_diff(y) > 7 || !(40..=350).contains(&dx) {
            return None;
        }
        Some((*p, metres(s)?))
    });
    let (pos, value) = values.next()?;
    values
        .all(|(p, v)| p.0.abs_diff(pos.0) <= 6 && v == value)
        .then_some((pos, value))
}

fn brush_radius(labels: &Labels, brush: SculptBrush) -> Option<u32> {
    let name = match brush {
        SculptBrush::Grab => "grab",
        SculptBrush::Clay => "claystrips",
        SculptBrush::Draw => "draw",
        _ => return None,
    };
    labels.iter().find_map(|(key, point)| {
        if key != name {
            return None;
        }
        let row = |p: Point| p.1.abs_diff(point.1) <= 8 && p.0 > point.0;
        let radius = labels.iter().find_map(|(s, p)| {
            if !row(*p) {
                return None;
            }
            let Ok(n) = s.strip_suffix("px")?.parse::<u32>() else {
                return None;
            };
            (1..=5000).contains(&n).then_some(n)
        })?;
        let strength = labels.iter().any(|(s, p)| {
            row(*p)
                && (s.contains('.') || s.contains(','))
                && metres(s).is_some_and(|v| (0.25..=1.0).contains(&v))
        });
        strength.then_some(radius)
    })
}

impl<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'_, B, C> {
    fn panel_labels(
        &self,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
        panel: Panel,
        vision: Option<&mut VisionGpuEngine>,
    ) -> Result<Labels, MotorError> {
        self.verify_ui_geometry(cage, cfg)?;
        let app = cage.full_app_rect;
        let normalize = |s: &str| s.split_whitespace().collect::<String>().to_lowercase();
        let Some(engine) = vision.filter(|v| v.has_onnx_ocr()) else {
            // The in-memory test capturer provides the very same labelled snapshot.
            let state = observe_ui("blender", self.capturer, cage, None)?;
            return Ok(state
                .ocr_elements
                .iter()
                .map(|e| (normalize(&e.label), cage.app_norm_to_screen(e.nx, e.ny)))
                .collect());
        };
        let rect = ScreenRect {
            bottom: match panel {
                Panel::Voxel(p) => (p.1 + 180).min(app.bottom),
                _ => cage.viewport_rect.top.min(app.top + 300),
            },
            ..app
        };
        let frame = self
            .capturer
            .capture_app_subrect(cage, rect)?
            .ok_or_else(|| {
                MotorError::CaptureFailed("No se pudo leer la cabecera de esculpido".into())
            })?;
        if frame.dimensions() != (rect.width() as u32, rect.height() as u32) {
            return Err(MotorError::CaptureFailed(
                "Cambio de tamaño durante la lectura del panel".into(),
            ));
        }
        let mut labels = Vec::new();
        let gray = image::imageops::grayscale(&frame);
        let mut boxes = ui_perception::text_boxes(&gray);
        boxes.retain(|b| {
            let x = (b.x + b.w / 2) as i32;
            let y = (b.y + b.h / 2) as i32;
            match panel {
                Panel::Remesh => x > rect.width() / 3 && x < rect.width() * 9 / 10 && y >= 45,
                Panel::Voxel(p) => (x + app.left).abs_diff(p.0) < 360 && y + app.top > p.1 + 15,
                Panel::Brush => x < 1100.min(rect.width() * 2 / 3) && y >= 42,
            }
        });
        for b in boxes.into_iter().take(48) {
            let strip = image::imageops::crop_imm(&frame, b.x, b.y, b.w, b.h).to_image();
            if let Some(s) = engine.recognize_text_strip(&strip) {
                labels.push((
                    normalize(&s),
                    (
                        app.left + (b.x + b.w / 2) as i32,
                        app.top + (b.y + b.h / 2) as i32,
                    ),
                ));
            }
        }
        self.verify_ui_geometry(cage, cfg)?;
        Ok(labels)
    }

    pub(super) fn verify_brush(
        &self,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
        brush: SculptBrush,
        engine: &mut VisionGpuEngine,
    ) -> Result<Option<u32>, MotorError> {
        let labels = self.panel_labels(cage, cfg, Panel::Brush, Some(engine))?;
        Ok(brush_radius(&labels, brush))
    }

    /// The modal R tool ignores numeric typing in Blender 5.3. Read back the
    /// actual field after editing and return to the viewport before Ctrl+R.
    pub(super) fn prepare_voxel(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
        mut vision: Option<&mut VisionGpuEngine>,
    ) -> Result<(), MotorError> {
        let header = self.panel_labels(cage, cfg, Panel::Remesh, vision.as_deref_mut())?;
        let err = || {
            MotorError::CaptureFailed(
                "No se confirmó Remesh / Voxel Size a 0.04 m. Se omitió Ctrl+R".into(),
            )
        };
        let anchor = unique(
            header
                .iter()
                .filter(|(s, p)| {
                    matches!(s.as_str(), "remesh" | "remeshv")
                        && p.1 < cage.viewport_rect.top
                        && cage.contains_app_point(p.0, p.1)
                })
                .map(|(_, p)| *p),
        )
        .ok_or_else(err)?;
        hands.verify_center(cage)?;
        hands.navigate_control(cage, anchor, None)?;
        let result = (|| {
            let labels =
                self.panel_labels(cage, cfg, Panel::Voxel(anchor), vision.as_deref_mut())?;
            let (field, initial) = voxel_field(&labels, anchor).ok_or_else(err)?;
            hands.verify_position(cage, anchor)?;
            if !(0.035..=0.045).contains(&initial) {
                hands.enter_fine_voxel(cage, field)?;
                let edited = self.panel_labels(cage, cfg, Panel::Voxel(anchor), vision)?;
                hands.verify_position(cage, field)?;
                let (p, value) = voxel_field(&edited, anchor).ok_or_else(err)?;
                if p.0.abs_diff(field.0) > 12
                    || p.1.abs_diff(field.1) > 6
                    || (value - 0.04).abs() > 0.00001
                {
                    return Err(err());
                }
            }
            Ok(())
        })();
        if matches!(result, Err(MotorError::KillSwitchTriggered { .. })) {
            return result;
        }
        hands.send_hotkey(cage, &[MotorKey::Escape])?;
        result?;
        hands.settle_viewport(cage, 180)
    }
}

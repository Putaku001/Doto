//! Measurements use native frame coordinates. Only input dispatch maps them
//! to the caged screen rectangle, which can differ from the captured size.

use super::*;
use crate::core::imaginator::{write_lab_file_atomic, ImaginationError};
use image::{codecs::png::PngEncoder, ExtendedColorType, ImageEncoder, RgbImage};

fn normalized(frame: &RgbImage, (x, y): (u32, u32)) -> (f32, f32) {
    (
        x as f32 / frame.width().saturating_sub(1).max(1) as f32,
        y as f32 / frame.height().saturating_sub(1).max(1) as f32,
    )
}

// The setup probe is independent from the goal-directed practice planner.

pub(super) struct GrabProbe {
    before: RgbImage,
    after: RgbImage,
    mesh: Option<MeshRegion>,
    control_available: bool,
    pub delta: StrokeDelta,
}

impl GrabProbe {
    pub fn refocus_point(&self, cage: &WindowCage) -> Option<(i32, i32)> {
        self.mesh.map(|mesh| {
            let (u, v) = normalized(&self.before, mesh.centroid);
            cage.norm_to_screen(u, v)
        })
    }

    pub fn summary(&self) -> String {
        let center = self.mesh.map_or_else(
            || "no detectado".to_owned(),
            |mesh| format!("({},{})", mesh.centroid.0, mesh.centroid.1),
        );
        format!(
            "viewport_delta_px={:.4}% | roi_delta_px={:.4}% | centroide={center}",
            self.delta.viewport_delta_px * 100.0,
            self.delta.roi_delta_px * 100.0,
        )
    }

    pub fn restored(&self, restored: Option<&RgbImage>) -> bool {
        match restored {
            // Simple capture backends may not have a subrectangle channel.
            None => !self.control_available,
            Some(frame) if frame.dimensions() == self.before.dimensions() => {
                let d = measure_stroke_delta(&self.before, frame, self.mesh.as_ref());
                d.roi_delta_px < MIN_VIEWPORT_PIXEL_DELTA
                    && d.viewport_delta_px < MIN_VIEWPORT_PIXEL_DELTA
            }
            Some(_) => false,
        }
    }

    pub fn write_debug(&self, lab_root: &Path) -> Result<PathBuf, MotorError> {
        if lab_root.file_name() != Some(std::ffi::OsStr::new("knowledge_lab")) {
            return Err(MotorError::LabIsolationViolation(
                "Las capturas de Grab requieren la carpeta knowledge_lab".into(),
            ));
        }
        let dir = lab_root.join("debug");
        let files = [
            (dir.join("grab_before.png"), &self.before),
            (dir.join("grab_after.png"), &self.after),
        ];
        // Reject both paths before publishing either image.
        for (path, _) in &files {
            assert_strict_lab_path(path)
                .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;
        }
        for (path, frame) in files {
            let mut data = Vec::new();
            PngEncoder::new(&mut data)
                .write_image(
                    frame.as_raw(),
                    frame.width(),
                    frame.height(),
                    ExtendedColorType::Rgb8,
                )
                .map_err(|e| MotorError::PersistFailed {
                    path: path.clone(),
                    reason: e.to_string(),
                })?;
            write_lab_file_atomic(&path, &data, false).map_err(|e| match e {
                ImaginationError::LabIsolationViolation { .. } => {
                    MotorError::LabIsolationViolation(e.to_string())
                }
                other => MotorError::PersistFailed {
                    path,
                    reason: other.to_string(),
                },
            })?;
        }
        Ok(dir)
    }
}

impl<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'_, B, C> {
    pub(super) fn capture_parked(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
        after_stroke: bool,
    ) -> Result<RgbImage, MotorError> {
        self.verify_ui_geometry(cage, cfg)?;
        if after_stroke {
            hands.park_after_stroke(cage)?;
        } else {
            hands.park_cursor_for_capture(cage)?;
        }
        let frame = self.capturer.capture_viewport(cage)?;
        self.verify_ui_geometry(cage, cfg)?;
        hands.verify_capture_park(cage)?;
        Ok(frame)
    }

    pub(super) fn parked_control(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
    ) -> Result<Option<RgbImage>, MotorError> {
        self.verify_ui_geometry(cage, cfg)?;
        hands.park_cursor_for_capture(cage)?;
        let frame = self
            .capturer
            .capture_app_subrect(cage, cage.viewport_rect)?;
        self.verify_ui_geometry(cage, cfg)?;
        hands.verify_capture_park(cage)?;
        Ok(frame)
    }

    pub(super) fn probe_grab(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
        first: bool,
    ) -> Result<GrabProbe, MotorError> {
        if first {
            hands.orbit_view(cage, ViewportAngle::Front)?;
        }
        hands.frame_selected(cage)?;
        hands.enlarge_brush(cage)?;
        let initial = self.capture_parked(cage, hands, cfg, false)?;
        if first {
            hands.select_brush(cage, SculptBrush::Grab)?;
        }
        // Keep the brush, its radius and the parking pixel identical across
        // the measurement and the post-undo control. G itself earns no credit.
        let control = self.parked_control(cage, hands, cfg)?;
        let before = control.as_ref().unwrap_or(&initial);
        if initial.dimensions() != before.dimensions() {
            return Err(MotorError::CaptureFailed(
                "Cambió el tamaño del viewport antes de Grab".into(),
            ));
        }
        let mesh = detect_mesh_region(before);
        if let Some(region) = &mesh {
            let [p0, p1, p2] = region.grab_path().map(|p| normalized(before, p));
            self.verify_ui_geometry(cage, cfg)?;
            hands.verify_capture_park(cage)?;
            hands.sculpt_stroke(cage, p0, p1, p2, false)?;
        }
        let after = self.capture_parked(cage, hands, cfg, true)?;
        if before.dimensions() != after.dimensions() {
            return Err(MotorError::CaptureFailed(
                "Cambió el tamaño del viewport durante Grab".into(),
            ));
        }
        let delta = measure_stroke_delta(before, &after, mesh.as_ref());
        hands.verify_capture_park(cage)?;
        Ok(GrabProbe {
            control_available: control.is_some(),
            before: control.unwrap_or(initial),
            after,
            mesh,
            delta,
        })
    }
}

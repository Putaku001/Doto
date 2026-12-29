//! One observation, one proposed correction, one measured outcome.
use super::planner::{self, Guidance, Plan, Targets};
use super::*;
use image::RgbImage;

pub(super) struct GuidedSession<'a> {
    targets: Targets,
    guidance: Guidance,
    last_view: Option<ViewportAngle>,
    vision: Option<&'a mut VisionGpuEngine>,
}

impl<'a> GuidedSession<'a> {
    pub(super) fn exhausted(&self) -> bool {
        self.guidance.exhausted()
    }

    pub(super) fn new(
        targets: Targets,
        vision: Option<&'a mut VisionGpuEngine>,
        goal: &str,
    ) -> Self {
        Self {
            targets,
            guidance: Guidance::new(goal),
            last_view: None,
            vision,
        }
    }
}

/// Select a short continuous segment that really changed, on the new surface.
/// The follow-up expires on the very next observation in the same view.
fn changed_segment(
    plan: Plan,
    before: &RgbImage,
    after: &RgbImage,
    mesh: &Silhouette,
) -> Option<planner::Path> {
    if plan.brush == SculptBrush::Smooth {
        return None;
    }
    let [a, _, b] = plan.path;
    let mut segment = Vec::new();
    for step in 0..=16 {
        let t = step as f32 / 16.0;
        let p = (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t);
        let x = (p.0 * (after.width() - 1) as f32).round() as u32;
        let y = (p.1 * (after.height() - 1) as f32).round() as u32;
        let left = before.get_pixel(x, y);
        let right = after.get_pixel(x, y);
        if mesh.on_mesh(p.0, p.1) && (0..3).any(|c| left[c].abs_diff(right[c]) > 10) {
            segment.push(p);
            if segment.len() == 9 {
                return Some([segment[0], segment[4], segment[8]]);
            }
        } else {
            segment.clear();
        }
    }
    None
}

impl<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'_, B, C> {
    pub(super) fn guided_cycle(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
        session: &mut GuidedSession<'_>,
        cycle: usize,
    ) -> Result<(MotorCycleSummary, Option<planner::Path>), MotorError> {
        let guidance = &mut session.guidance;
        let (view, brush, previous) = guidance.next();
        let target = session.targets.get(view);
        if session.last_view != Some(view) {
            hands.orbit_view(cage, view)?;
            session.last_view = Some(view);
        }
        let mut selected = guidance.enabled(brush);
        if selected {
            hands.select_brush(cage, brush)?;
            if let Some(vision) = session
                .vision
                .as_deref_mut()
                .filter(|_| brush != SculptBrush::Smooth)
            {
                let measured = self.verify_brush(cage, cfg, brush, vision)?;
                hands.verify_center(cage)?;
                if let Some(px) = measured {
                    guidance.observe_radius(px);
                } else {
                    selected = false;
                    guidance.unavailable(brush);
                    let msg = format!(
                        "No se verificó {} con fuerza suficiente. Se excluye de la sesión.",
                        brush.label()
                    );
                    logger::log_warn("motor_3d", &msg);
                    if cfg.live_panel {
                        println!("[3/3] {msg}");
                    }
                }
            }
        }
        let before = self.capture_parked(cage, hands, cfg, false)?;
        let current = Silhouette::from_viewport(&before);
        let region = current.as_ref().and_then(Silhouette::region);
        let evaluate = |s: &Silhouette| score_against_target(s, target, view);
        let before_target = current.as_ref().map(evaluate);
        guidance.observe(
            before_target.map_or(0.0, |score| score.iou),
            cage.viewport_rect.width() as u32,
            cage.viewport_rect.height() as u32,
        );
        let plan = current.as_ref().filter(|_| selected).and_then(|s| {
            let mut choices = planner::corrections(s, target, view, cfg.seed);
            for choice in &mut choices {
                choice.brush = brush;
                *choice = choice.surface_path(s);
            }
            let p = guidance.choose(&choices, view, brush, previous)?;
            if previous.is_some() && !p.path.iter().all(|&(u, v)| s.on_mesh(u, v)) {
                return None;
            }
            Some(p)
        });
        self.verify_ui_geometry(cage, cfg)?;
        hands.verify_capture_park(cage)?;
        let mut carve = false;
        if let Some(p) = plan {
            let steps = guidance.radius_delta(p);
            if steps != 0 {
                hands.adjust_radius(cage, steps)?;
            }
            match brush {
                SculptBrush::Smooth => {
                    hands.smooth_stroke(cage, p.path)?;
                }
                _ => {
                    // Grab encodes the sign in its vector. Draw and Clay use Ctrl.
                    carve = brush != SculptBrush::Grab && p.excess;
                    hands.sculpt_stroke(cage, p.path[0], p.path[1], p.path[2], carve)?;
                }
            }
        }
        let after = self.capture_parked(cage, hands, cfg, true)?;
        if before.dimensions() != after.dimensions() {
            return Err(MotorError::CaptureFailed(
                "Cambió el tamaño del viewport durante el trazo".into(),
            ));
        }
        let delta = measure_stroke_delta(&before, &after, region.as_ref());
        // Strict invariant: `before_target` is ALWAYS measured freshly from `before`
        // (never cached across views/cycles), and identical frames (`after == before`)
        // guarantee identical `after_target == before_target` (`delta_iou == 0.0`).
        let (observed, after_target) = if after == before {
            (current.clone(), before_target)
        } else {
            let obs = Silhouette::from_viewport(&after);
            let score = obs.as_ref().map(evaluate);
            (obs, score)
        };
        let stroke_scale = plan.map_or(0.0, |p| p.stroke_scale);
        let evidence_threshold = eyes::guided_threshold(stroke_scale, before_target, after_target);
        let brush_radius_level = plan.map_or_else(|| guidance.radius_level(), |p| p.radius_steps);
        let verdict = if plan.is_some() {
            eyes::judge_guided_delta(stroke_scale, delta, before_target, after_target)
        } else {
            StrokeVerdict::NoEvidence {
                pixel_delta: delta.roi_delta_px,
                credited_score: 0.0,
                reason: if selected {
                    "No se encontró un error de contorno con un punto de apoyo seguro"
                } else {
                    "No hay pincel verificado disponible"
                }
                .into(),
            }
        };
        self.verify_ui_geometry(cage, cfg)?;
        hands.verify_capture_park(cage)?;
        let accepted = matches!(verdict, StrokeVerdict::Accepted { .. });
        // A missed stroke must not undo the preceding successful operation.
        let undo_invoked = !accepted
            && plan.is_some_and(|p| {
                delta.roi_delta_px > 0.0
                    || current
                        .as_ref()
                        .zip(observed.as_ref())
                        .is_some_and(|(a, b)| a.contour_changed_near(b, p.path))
            });
        if undo_invoked {
            hands.undo(cage)?;
        }
        if let Some(p) = plan {
            let smooth = if accepted && brush == SculptBrush::Grab {
                observed
                    .as_ref()
                    .and_then(|s| changed_segment(p, &before, &after, s))
            } else {
                None
            };
            let score_delta = match verdict {
                StrokeVerdict::Accepted { score_delta, .. }
                | StrokeVerdict::RejectedReverted { score_delta, .. } => score_delta,
                StrokeVerdict::NoEvidence { .. } => 0.0,
            };
            let feedback = guidance.record_outcome(
                view,
                p,
                planner::StrokeOutcome {
                    accepted,
                    smooth,
                    no_evidence: matches!(verdict, StrokeVerdict::NoEvidence { .. }),
                    roi_delta: delta.roi_delta_px,
                    score_delta,
                },
            );
            if feedback.disabled {
                let msg = format!(
                    "Pincel {} deshabilitado en sesión (3 sin evidencia sin éxito real)",
                    brush.label()
                );
                logger::log_warn("motor_3d", &msg);
                if cfg.live_panel {
                    println!("[3/3] {msg}");
                }
            }
            if feedback.recovery_steps > 0 {
                self.verify_ui_geometry(cage, cfg)?;
                hands.adjust_radius(cage, feedback.recovery_steps)?;
                let msg = format!(
                    "Grab | recuperación de radio ] x{} | nivel {:+}",
                    feedback.recovery_steps,
                    guidance.radius_level()
                );
                logger::log_info("motor_3d", &msg);
                if cfg.live_panel {
                    println!("[3/3] {msg}");
                }
            }
        } else {
            guidance.skip(view);
        }
        let summary = MotorCycleSummary {
            cycle,
            view,
            brush,
            carve,
            verdict,
            delta,
            undo_invoked,
            stroke_scale,
            brush_radius_level,
            evidence_threshold,
            zone: plan.map_or("sin trazo", |p| p.zone),
            before_target,
            after_target,
        };
        Ok((summary, plan.map(|p| p.path)))
    }
}

impl MotorCycleSummary {
    pub fn live_line(&self, total: usize) -> String {
        let iou = |s: Option<SilhouetteScore>| {
            s.map_or_else(|| "n/d".to_owned(), |s| format!("{:.4}", s.iou))
        };
        let mut result = match self.verdict {
            StrokeVerdict::Accepted { score_delta, .. } => format!("{score_delta:+.5} OK"),
            StrokeVerdict::RejectedReverted { score_delta, .. } => {
                format!("{score_delta:+.5} UNDO")
            }
            StrokeVerdict::NoEvidence { .. } if self.undo_invoked => "SIN EVIDENCIA / UNDO".into(),
            StrokeVerdict::NoEvidence { .. } => "SIN EVIDENCIA".into(),
        };
        if let Some((a, b)) = self
            .before_target
            .zip(self.after_target)
            .filter(|(a, b)| self.undo_invoked && b.iou > a.iou)
        {
            result.push_str(&format!(
                " | Δiou {:+.5} Δcontorno {:+.5} Δsimetría {:+.5}",
                b.iou - a.iou,
                b.contour - a.contour,
                b.symmetry - a.symmetry
            ));
        }
        if self.stroke_scale > 0.0 {
            result.push_str(&format!(
                " | escala {:.2} | radio {:+} | mínimo {:.3}%",
                self.stroke_scale,
                self.brush_radius_level,
                self.evidence_threshold * 100.0
            ));
        }
        format!("[3/3] ciclo {}/{} | vista: {} | pincel: {} | zona: {} | roi_delta: {:.3}% | iou: {} -> {} | score: {}",
          self.cycle,total,self.view.label(),self.brush.label(),self.zone,self.delta.roi_delta_px*100.,
          iou(self.before_target),iou(self.after_target),result)
    }
}

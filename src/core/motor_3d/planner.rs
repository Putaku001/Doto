//! Closed-loop planning in the centroid-aligned mask. Only the observation
//! owns the inverse transform, so reference coordinates never become clicks.
use super::schedule::ViewSchedule;
use super::target_silhouette::GRID;
use super::{MotorError, MotorPracticeConfig, SculptBrush, Silhouette, ViewportAngle};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

pub(super) struct Targets {
    front: Silhouette,
    profile: Silhouette,
    top: Silhouette,
}

impl Targets {
    pub fn load(cfg: &MotorPracticeConfig) -> Result<Self, MotorError> {
        let load = |path: Option<&std::path::Path>, view| match path {
            Some(path) => Silhouette::from_reference(path),
            None => Ok(Silhouette::canonical(&cfg.goal, view)),
        };
        Ok(Self {
            front: load(cfg.reference.as_deref(), ViewportAngle::Front)?,
            profile: load(cfg.profile_reference.as_deref(), ViewportAngle::Profile)?,
            top: Silhouette::canonical(&cfg.goal, ViewportAngle::Top),
        })
    }

    pub fn get(&self, view: ViewportAngle) -> &Silhouette {
        match view {
            ViewportAngle::Profile => &self.profile,
            ViewportAngle::Top => &self.top,
            _ => &self.front,
        }
    }
}

type Point = (usize, usize);
pub(super) type Path = [(f32, f32); 3];
// A start and end in actual viewport pixels uniquely encode a displacement.
type Attempt = ((u32, u32), (u32, u32), i32);

#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    pub path: Path,
    pub zone: &'static str,
    pub excess: bool,
    pub brush: SculptBrush,
    pub error: usize,
    pub radius_steps: i32,
    pub stroke_scale: f32,
}

impl Plan {
    fn attempt(&self, viewport: (u32, u32)) -> Attempt {
        let pixel = |(u, v): (f32, f32)| {
            (
                (u * viewport.0.saturating_sub(1) as f32).round() as u32,
                (v * viewport.1.saturating_sub(1) as f32).round() as u32,
            )
        };
        (pixel(self.path[0]), pixel(self.path[2]), self.radius_steps)
    }

    fn scaled(mut self, viewport: (u32, u32), gain: f32, angle: f32) -> Self {
        self.stroke_scale = gain;
        let [a, _, b] = self.path;
        let width = viewport.0.saturating_sub(1).max(1) as f32;
        let height = viewport.1.saturating_sub(1).max(1) as f32;
        // Rotate in pixels, otherwise a wide viewport would skew the push.
        let (sin, cos) = angle.to_radians().sin_cos();
        let dx = (b.0 - a.0) * width;
        let dy = (b.1 - a.1) * height;
        let end = (
            (a.0 + (dx * cos - dy * sin) * gain / width).clamp(0.0, 1.0),
            (a.1 + (dy * cos + dx * sin) * gain / height).clamp(0.0, 1.0),
        );
        self.path[1] = ((a.0 + end.0) * 0.5, (a.1 + end.1) * 0.5);
        self.path[2] = end;
        self
    }

    /// Additive brushes need contact throughout their stroke. Extend the
    /// approach back into the mesh, finishing just inside the deficient edge.
    /// A Grab, by contrast, can keep dragging over empty space.
    pub fn surface_path(mut self, current: &Silhouette) -> Self {
        if self.excess || matches!(self.brush, SculptBrush::Grab | SculptBrush::Smooth) {
            return self;
        }
        let [edge, _, goal] = self.path;
        // Keep a volume brush near the actual contour even for a long
        // deficit (e.g. a neck missing from a sphere). Three grid cells
        // plus the original inset still leave a surface contact strip.
        let approach = 3.0 / (self.error as f32).sqrt().max(1.0);
        for i in (1..=3).rev() {
            let offset = approach * (i as f32 / 3.0);
            let start = (
                edge.0 - (goal.0 - edge.0) * offset,
                edge.1 - (goal.1 - edge.1) * offset,
            );
            let middle = ((start.0 + edge.0) * 0.5, (start.1 + edge.1) * 0.5);
            if current.on_mesh(start.0, start.1) && current.on_mesh(middle.0, middle.1) {
                self.path = [start, middle, edge];
                break;
            }
        }
        self
    }
}

fn coords(i: usize) -> Point {
    (i % GRID, i / GRID)
}

fn distance(i: usize, j: usize) -> usize {
    let (x, y) = coords(i);
    let (u, v) = coords(j);
    x.abs_diff(u).pow(2) + y.abs_diff(v).pow(2)
}

// Propagate the nearest occupied pixel in two raster passes. Unlike comparing
// row widths, this finds a missing tip even below the last row of the mesh.
fn nearest(mask: &Silhouette) -> Vec<usize> {
    let mut field: Vec<_> = (0..GRID * GRID)
        .map(|i| {
            let (x, y) = coords(i);
            if mask.contains(x, y) {
                i
            } else {
                usize::MAX
            }
        })
        .collect();
    for reverse in [false, true] {
        for step in 0..field.len() {
            let i = if reverse {
                field.len() - step - 1
            } else {
                step
            };
            if field[i] == i {
                continue;
            }
            let (x, y) = coords(i);
            let mut best = field[i];
            let mut check = |n: usize| {
                let j = field[n];
                if j != usize::MAX && (best == usize::MAX || distance(i, j) < distance(i, best)) {
                    best = j;
                }
            };
            if reverse && x + 1 < GRID {
                check(i + 1);
            }
            if !reverse && x > 0 {
                check(i - 1);
            }
            if (reverse && y + 1 < GRID) || (!reverse && y > 0) {
                let row = if reverse { i + GRID } else { i - GRID };
                check(row);
                if x > 0 {
                    check(row - 1);
                }
                if x + 1 < GRID {
                    check(row + 1);
                }
            }
            field[i] = best;
        }
    }
    field
}

fn is_boundary(mask: &Silhouette, x: usize, y: usize) -> bool {
    x == 0
        || y == 0
        || !mask.contains(x - 1, y)
        || !mask.contains(x + 1, y)
        || !mask.contains(x, y - 1)
        || !mask.contains(x, y + 1)
}

fn zone(view: ViewportAngle, (x, y): Point, top: usize, bottom: usize) -> &'static str {
    let h = (y.saturating_sub(top) * 100) / (bottom - top).max(1);
    if view == ViewportAngle::Top {
        return if h < 35 {
            "frente"
        } else if h > 65 {
            "nuca"
        } else {
            "lateral"
        };
    }
    if h >= 79 && (view == ViewportAngle::Profile || x.abs_diff(GRID / 2) < GRID / 7) {
        if view == ViewportAngle::Profile && x >= GRID / 2 {
            "cuello"
        } else {
            "barbilla"
        }
    } else if h >= 68 {
        "mandíbula"
    } else if h >= 45 {
        "mejilla"
    } else if h >= 30 && x < GRID / 2 && view == ViewportAngle::Profile {
        "frente"
    } else {
        "cráneo"
    }
}

/// One largest signed contour discrepancy per side, zone and direction.
/// A negative error means excess mass. A positive one is a missing region.
pub(super) fn corrections(
    current: &Silhouette,
    target: &Silhouette,
    view: ViewportAngle,
    seed: u64,
) -> Vec<Plan> {
    let mut top = GRID;
    let mut bottom = 0;
    let errors: Vec<i8> = (0..GRID * GRID)
        .map(|i| {
            let (x, y) = coords(i);
            let expected = target.contains(x, y);
            if expected {
                top = top.min(y);
                bottom = bottom.max(y);
            }
            i8::from(expected) - i8::from(current.contains(x, y))
        })
        .collect();
    if top >= bottom || errors.iter().all(|&e| e == 0) {
        return Vec::new();
    }
    let to_target = nearest(target);
    let to_current = nearest(current);
    let mut candidates = BTreeMap::new();
    for (i, sign) in errors.into_iter().enumerate() {
        if sign == 0 {
            continue;
        }
        let (x, y) = coords(i);
        let excess = sign < 0;
        if !is_boundary(if excess { current } else { target }, x, y) {
            continue;
        }
        let (from, to) = if excess {
            (i, to_target[i])
        } else {
            (to_current[i], i)
        };
        if from == usize::MAX || to == usize::MAX {
            continue;
        }
        let error = distance(from, to);
        let zone = zone(view, (x, y), top, bottom);
        let key = (zone, x < GRID / 2, excess);
        let best = candidates.entry(key).or_insert((0, 0, 0));
        if error > best.0 {
            *best = (error, from, to);
        }
    }
    let mut plans = Vec::new();
    for ((zone, _, excess), (error, from, to)) in candidates {
        let (x, y) = coords(from);
        let (u, v) = coords(to);
        // Move the press up to three cells onto the actual surface. For holes or
        // narrow silhouettes back off to the observed foreground pixel.
        let mut start = current.to_frame(x, y);
        for inset in (1..=3).rev() {
            let inside = |p: usize| if p < GRID / 2 { p + inset } else { p - inset };
            let p = current.to_frame(inside(x), inside(y));
            if current.on_mesh(p.0, p.1) {
                start = p;
                break;
            }
        }
        if !current.on_mesh(start.0, start.1) {
            continue;
        }
        let edge = current.to_frame(x, y);
        let goal = current.to_frame(u, v);
        // Bound the pull on a single pass. The next frame determines the residual.
        let gain = (18.0 / (error as f32).sqrt()).min(1.0);
        let end = (
            (start.0 + (goal.0 - edge.0) * gain).clamp(0.0, 1.0),
            (start.1 + (goal.1 - edge.1) * gain).clamp(0.0, 1.0),
        );
        if start == end {
            continue;
        }
        let mid = ((start.0 + end.0) * 0.5, (start.1 + end.1) * 0.5);
        plans.push(Plan {
            path: [start, mid, end],
            zone,
            excess,
            brush: SculptBrush::Grab,
            error,
            radius_steps: 0,
            stroke_scale: 1.0,
        });
    }
    // Use the seed only to break equal-distance ties between opposite sides.
    plans.sort_by_key(|p| {
        (
            std::cmp::Reverse(p.error),
            (p.path[0].0 < 0.5) ^ (seed & 1 != 0),
        )
    });
    plans
}

#[derive(Default)]
struct ZoneHistory {
    failed_attempts_in_zone: usize,
    cooldown: u8,
}

#[derive(Default)]
struct ViewHistory {
    zones: BTreeMap<&'static str, ZoneHistory>,
    failed: BTreeSet<Attempt>,
    preferred: Option<SculptBrush>,
}

/// Minimum IoU at which sculpting transitions from full macro phase (`escala 1.00`,
/// radio `0/+1`) into fine refinement (`escala 0.70`, radio `-2`).
pub(super) const FINE_IOU_THRESHOLD: f32 = 0.86;

/// Minimum `score_delta` required for a secondary brush (`Draw`, `Clay Strips`) to
/// prove genuine utility before accumulating 3 total `SIN EVIDENCIA` cycles.
pub(super) const MEANINGFUL_OK_DELTA: f32 = 0.001;

#[derive(Default)]
pub(super) struct Feedback {
    pub disabled: bool,
    pub recovery_steps: i32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StrokeOutcome {
    pub accepted: bool,
    pub smooth: Option<Path>,
    pub no_evidence: bool,
    pub roi_delta: f32,
    pub score_delta: f32,
}

/// All radius levels are relative to the brush *after* the setup probe.
/// Never infer the number of keys already sent from rounded OCR pixels.
#[derive(Default)]
struct Radius {
    brush_radius_level: i32,
    baseline_px: Option<u32>,
    actual_px: Option<u32>,
    weak_grabs: u8,
    hold_recovery: bool,
}

impl Radius {
    fn target(&self, requested: i32, iou: f32) -> i32 {
        let bound = if iou < 0.86 { 1 } else { 2 };
        let mut level = requested.clamp(-bound, bound);
        if self.hold_recovery {
            level = level.max(self.brush_radius_level.clamp(0, bound));
        }
        // The physical bracket steps don't perfectly invert after rounding.
        // Compensate drift without ever crossing the logical end stops.
        if let Some((base, px)) = self.baseline_px.zip(self.actual_px) {
            let estimated = (px as f32 / base as f32).ln() / 1.1_f32.ln();
            let drift = (self.brush_radius_level as f32 - estimated).round() as i32;
            level = (level + drift.clamp(0, 1)).clamp(-bound, bound);
        }
        level
    }

    fn finish(&mut self, plan: Plan, accepted: bool, roi: f32, iou: f32) -> i32 {
        self.brush_radius_level = plan.radius_steps;
        self.actual_px = None;
        if plan.brush != SculptBrush::Grab {
            return 0;
        }
        // An accepted fine stroke (`0.08%..0.14%`) proved the current radius works;
        // only non-accepted weak strokes (`< 0.15%`) count toward emergency `]` x2 recovery.
        let weak = !accepted && roi.is_finite() && roi < 0.0015;
        if !weak {
            self.hold_recovery = false;
        }
        self.weak_grabs = if weak { self.weak_grabs + 1 } else { 0 };
        if self.weak_grabs < 2 {
            return 0;
        }
        self.weak_grabs = 0;
        self.hold_recovery = true;
        let limit = if iou < 0.86 { 1 } else { 2 };
        let steps = (limit - self.brush_radius_level).clamp(0, 2);
        self.brush_radius_level += steps;
        steps
    }
}

pub(super) struct Guidance {
    histories: [ViewHistory; 3],
    schedule: ViewSchedule,
    smooth: Option<Plan>,
    previous_grab: Option<(ViewportAngle, &'static str)>,
    consecutive_no_evidence_by_brush: HashMap<SculptBrush, usize>,
    total_no_evidence_by_brush: HashMap<SculptBrush, usize>,
    meaningful_ok_by_brush: HashSet<SculptBrush>,
    disabled: HashSet<SculptBrush>,
    viewport: (u32, u32),
    iou: f32,
    radius: Radius,
}

impl Guidance {
    pub fn new(goal: &str) -> Self {
        let mut histories: [ViewHistory; 3] = Default::default();
        histories[1].preferred = Some(SculptBrush::Clay);
        Self {
            histories,
            schedule: ViewSchedule::new(goal),
            smooth: None,
            previous_grab: None,
            consecutive_no_evidence_by_brush: HashMap::new(),
            total_no_evidence_by_brush: HashMap::new(),
            meaningful_ok_by_brush: HashSet::new(),
            disabled: HashSet::new(),
            viewport: (GRID as u32, GRID as u32),
            iou: 0.0,
            radius: Radius::default(),
        }
    }

    pub fn observe(&mut self, iou: f32, width: u32, height: u32) {
        self.viewport = (width, height);
        self.iou = iou;
    }

    pub fn enabled(&self, brush: SculptBrush) -> bool {
        matches!(
            brush,
            SculptBrush::Grab | SculptBrush::Draw | SculptBrush::Clay | SculptBrush::Smooth
        ) && !self.disabled.contains(&brush)
    }

    pub fn exhausted(&self) -> bool {
        ![SculptBrush::Grab, SculptBrush::Draw, SculptBrush::Clay]
            .into_iter()
            .any(|brush| self.enabled(brush))
    }

    pub fn observe_radius(&mut self, px: u32) {
        if px > 0 {
            self.radius.baseline_px.get_or_insert(px);
            self.radius.actual_px = Some(px);
        }
    }

    pub fn unavailable(&mut self, brush: SculptBrush) {
        self.disabled.insert(brush);
    }

    pub fn next(&mut self) -> (ViewportAngle, SculptBrush, Option<Plan>) {
        let view = self.schedule.next();
        if let Some(plan) = self.smooth.take() {
            return (view, SculptBrush::Smooth, Some(plan));
        }
        use SculptBrush::{Clay, Draw, Grab};
        let preferred = self.histories[view_index(view)].preferred.unwrap_or(Grab);
        let brush = [preferred, Grab, Draw, Clay]
            .into_iter()
            .find(|&b| self.enabled(b))
            .unwrap_or(Grab);
        (view, brush, None)
    }

    pub fn choose(
        &self,
        plans: &[Plan],
        view: ViewportAngle,
        brush: SculptBrush,
        previous: Option<Plan>,
    ) -> Option<Plan> {
        if !self.enabled(brush) {
            return None;
        }
        if let Some(mut last) = previous {
            last.radius_steps = self.radius.target(last.radius_steps, self.iou);
            return plans.iter().any(|p| p.zone == last.zone).then_some(last);
        }
        if brush == SculptBrush::Smooth {
            return None;
        }
        // Distinct deterministic escape vectors per failure count: shorten and
        // turn before repeating any physical displacement or dead-ending a zone.
        const ESCAPES: &[(f32, f32)] = &[
            (1.0, 0.0),
            (0.60, 0.0),
            (0.40, 18.0),
            (0.60, -18.0),
            (0.70, 18.0),
            (0.40, -18.0),
            (0.70, -18.0),
            (0.50, 32.0),
            (0.50, -32.0),
            (0.85, 12.0),
            (0.85, -12.0),
            (0.30, 0.0),
        ];
        let history = &self.histories[view_index(view)];
        for &candidate in plans {
            let zone = history.zones.get(candidate.zone);
            if zone.is_some_and(|z| z.cooldown > 0) {
                continue;
            }
            let failures = zone.map_or(0, |z| z.failed_attempts_in_zone);
            let Some(&(gain, angle)) = ESCAPES.get(failures) else {
                continue;
            };
            let gain = if self.iou >= FINE_IOU_THRESHOLD {
                gain * 0.70
            } else {
                gain
            };
            let mut plan = candidate.scaled(self.viewport, gain, angle);
            plan.brush = brush;
            let requested = if self.iou >= FINE_IOU_THRESHOLD {
                -2
            } else if failures > 0 {
                -1
            } else {
                0
            };
            plan.radius_steps = self.radius.target(requested, self.iou);
            let cmd = plan.attempt(self.viewport);
            if cmd.0 != cmd.1 && !history.failed.contains(&cmd) {
                return Some(plan);
            }
        }
        None
    }

    pub fn radius_delta(&self, plan: Plan) -> i32 {
        plan.radius_steps - self.radius.brush_radius_level
    }

    pub fn radius_level(&self) -> i32 {
        self.radius.brush_radius_level
    }

    pub fn skip(&mut self, view: ViewportAngle) {
        self.previous_grab = None;
        self.smooth = None;
        for zone in self.histories[view_index(view)].zones.values_mut() {
            zone.cooldown = zone.cooldown.saturating_sub(1);
        }
    }

    #[cfg(test)]
    pub fn update(
        &mut self,
        view: ViewportAngle,
        plan: Plan,
        accepted: bool,
        smooth: Option<Path>,
        no_evidence: bool,
        roi_delta: f32,
    ) -> Feedback {
        self.record_outcome(
            view,
            plan,
            StrokeOutcome {
                accepted,
                smooth,
                no_evidence,
                roi_delta,
                score_delta: if accepted { MEANINGFUL_OK_DELTA * 2.0 } else { 0.0 },
            },
        )
    }

    pub fn record_outcome(
        &mut self,
        view: ViewportAngle,
        plan: Plan,
        outcome: StrokeOutcome,
    ) -> Feedback {
        let brush = plan.brush;
        let consecutive = self.previous_grab == Some((view, plan.zone));
        self.skip(view);
        let recovery_steps =
            self.radius
                .finish(plan, outcome.accepted, outcome.roi_delta, self.iou);
        // Track both consecutive and session-total `SIN EVIDENCIA` per brush.
        // An occasional `UNDO` MUST NOT indefinitely reset an ineffective secondary
        // brush that has never achieved a real `OK` (`score_delta >= +0.001`).
        if outcome.accepted
            && outcome.score_delta.is_finite()
            && outcome.score_delta >= MEANINGFUL_OK_DELTA
        {
            self.meaningful_ok_by_brush.insert(brush);
        }
        let consec_misses = self
            .consecutive_no_evidence_by_brush
            .entry(brush)
            .or_default();
        let total_misses = self.total_no_evidence_by_brush.entry(brush).or_default();
        if outcome.no_evidence {
            *consec_misses = consec_misses.saturating_add(1);
            *total_misses = total_misses.saturating_add(1);
        } else {
            *consec_misses = 0;
        }
        let never_proved_useful = !self.meaningful_ok_by_brush.contains(&brush);
        let should_disable =
            brush != SculptBrush::Grab && (*consec_misses >= 3 || (never_proved_useful && *total_misses >= 3));
        let disabled = should_disable && self.disabled.insert(brush);
        let history = &mut self.histories[view_index(view)];
        if outcome.accepted {
            *history = ViewHistory::default();
            if brush == SculptBrush::Grab {
                self.previous_grab = Some((view, plan.zone));
                if consecutive && self.schedule.peek() == view && self.enabled(SculptBrush::Smooth)
                {
                    self.smooth = outcome.smooth.map(|path| Plan {
                        path,
                        brush: SculptBrush::Smooth,
                        stroke_scale: 0.40,
                        ..plan
                    });
                }
            }
        } else {
            history.failed.insert(plan.attempt(self.viewport));
            let zone = history.zones.entry(plan.zone).or_default();
            zone.failed_attempts_in_zone += 1;
            if zone.failed_attempts_in_zone >= 3 {
                zone.cooldown = 3;
            }
            history.preferred = Some(
                if brush == SculptBrush::Grab
                    && zone.failed_attempts_in_zone >= 2
                    && !self.radius.hold_recovery
                {
                    SculptBrush::Draw
                } else {
                    SculptBrush::Grab
                },
            );
        }
        Feedback {
            disabled,
            recovery_steps,
        }
    }
}

fn view_index(view: ViewportAngle) -> usize {
    match view {
        ViewportAngle::Profile => 1,
        ViewportAngle::Top => 2,
        _ => 0,
    }
}

#[cfg(test)]
#[path = "adaptive_tests.rs"]
mod tests;

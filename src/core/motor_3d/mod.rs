//! Doto Core.3.9.7-lab. Real desktop observations, safe UI graph navigation
//! and viewport sculpting behind a verified Sculpt Mode + Grab gate.

pub mod ui_graph;
pub mod ui_navigator;
pub mod ui_perception;
mod ui_regions;
pub use ui_graph::{UIAction, UIElement, UIMode, UIStateGraph, UIStateSnapshot};
pub use ui_navigator::{is_action_safe, UINavigator};
pub use ui_perception::observe_ui;
pub mod app_launcher;
mod density;
pub mod eyes;
mod grab;
mod guided;
pub mod hands;
mod planner;
mod schedule;
mod sculpt_controls;
mod symmetry;
pub mod target_silhouette;
pub use target_silhouette::{score_against_target, Silhouette, SilhouetteScore};
pub mod window_cage;

pub use app_launcher::{
    ensure_blender_window_ready, resolve_blender_executable_from, BlenderAppLauncher,
    BlenderReadyResult, RealBlenderLauncher, DEFAULT_BLENDER_LAUNCH_TIMEOUT_SECS,
};
pub use eyes::{
    blender_left_toolbar_rect, blender_mode_hud_rect, classify_mode_from_hud_text,
    compute_viewport_pixel_delta, default_file_menu_pos, default_mode_selector_pos,
    detect_mesh_region, evaluate_viewport_frame, inspect_blender_mode_hud,
    is_unsaved_blender_window, judge_stroke_frames, locate_ui_label_in_rect, measure_stroke_delta,
    DetectedBlenderMode, GoalProportions, MeshRegion, ModeHudInspection, StrokeDelta,
    StrokeVerdict, UiLabelHit, ViewportCapturer, VisualEvaluation, Win32ViewportCapturer,
    MIN_ROI_PIXEL_DELTA, MIN_VIEWPORT_PIXEL_DELTA,
};
pub use hands::{
    quadratic_bezier_clamped_points, MotorBackend, MotorButton, MotorHands, MotorKey,
    PressedInputGuard, SculptBrush, StrokeTelemetry, ViewportAngle, Win32MotorBackend,
};
pub use window_cage::{
    CageMargins, CageZone, KillSwitchReason, MotorError, ScreenRect, TripleKillSwitch,
    ViewportCage, WindowCage,
};

use crate::core::imaginator::{assert_strict_lab_path, replace_lab_snapshot, DEFAULT_LAB_ROOT};
use crate::core::logger;
use crate::core::senses::vision_gpu::VisionGpuEngine;
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

static MOTOR_RECORD_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration for a real 3D viewport motor practice session (`practica 3d`).
#[derive(Debug, Clone)]
pub struct MotorPracticeConfig {
    pub goal: String,
    pub reference: Option<PathBuf>,
    pub profile_reference: Option<PathBuf>,
    pub cycles: usize,
    pub seed: u64,
    pub lab_root: PathBuf,
    pub node_id: String,
    pub margins: CageMargins,
    /// Minimum evidence for the setup Grab probe. Live strokes use their own scale.
    pub min_pixel_delta: f32,
    pub countdown_secs: u64,
    pub live_panel: bool,
    pub stroke_steps: usize,
    pub step_delay_ms: u64,
    /// When `true` and a launcher is attached, launches Blender automatically if closed.
    pub auto_launch_blender: bool,
    /// Maximum seconds to wait for a newly launched Blender window to appear.
    pub launch_timeout_secs: u64,
    /// Enables recovery navigation. The Sculpt Mode and Grab checks are unconditional.
    pub auto_setup_workspace: bool,
    /// Probe attempts, capped at two. Insufficient ROI evidence permits one retry.
    pub max_setup_retries: usize,
}

impl Default for MotorPracticeConfig {
    fn default() -> Self {
        Self {
            goal: "busto organico".to_string(),
            reference: None,
            profile_reference: None,
            cycles: 8,
            seed: 42,
            lab_root: PathBuf::from(DEFAULT_LAB_ROOT),
            node_id: "lab_motor3d".to_string(),
            margins: CageMargins::default(),
            min_pixel_delta: MIN_ROI_PIXEL_DELTA,
            countdown_secs: 3,
            live_panel: true,
            stroke_steps: 16,
            step_delay_ms: 14,
            auto_launch_blender: true,
            launch_timeout_secs: DEFAULT_BLENDER_LAUNCH_TIMEOUT_SECS,
            auto_setup_workspace: true,
            max_setup_retries: 2,
        }
    }
}

/// Explicit UI/OCR strategy taken during `setup_sculpt_workspace` (`Core.3.8.2-lab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceSetupStrategy {
    AlreadySculptMode,
    GraphNavigation,
    FileNewSculpting,
    ModeDropdownSelector,
    F3Fallback,
}

/// Auditable result of autonomous Sculpt Mode preparation (`setup_sculpt_workspace`).
#[derive(Debug, Clone, PartialEq)]
pub struct WorkspaceSetupReport {
    pub attempts: usize,
    pub verified: bool,
    /// Changed fraction in the expanded mesh region, used for the gate.
    pub probe_pixel_delta: f32,
    pub viewport_delta_px: f32,
    pub detected_mode: DetectedBlenderMode,
    pub observed_hud: String,
    pub strategies_attempted: Vec<WorkspaceSetupStrategy>,
    /// Legacy field name. True only after visually confirming the active X toggle.
    pub symmetry_x_requested: bool,
    pub remesh_requested: bool,
    pub vertices_before: Option<u64>,
    pub vertices_after: Option<u64>,
}

/// Strictly 1:1 verified stroke record persisted ONLY inside `knowledge_lab/shards/`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VerifiedMotorStrokeRecord {
    pub record_id: String,
    pub version: String,
    pub goal: String,
    pub node_id: String,
    pub cycle: usize,
    pub view: String,
    pub brush: String,
    pub carve: bool,
    pub p0: [f32; 2],
    pub p1: [f32; 2],
    pub p2: [f32; 2],
    pub pixel_delta: f32,
    pub before_score: f32,
    pub after_score: f32,
    pub score_delta: f32,
    pub recorded_at: String,
}

/// Per-cycle summary emitted for live console rendering and auditable reporting.
#[derive(Debug, Clone, PartialEq)]
pub struct MotorCycleSummary {
    pub cycle: usize,
    pub view: ViewportAngle,
    pub brush: SculptBrush,
    pub carve: bool,
    pub verdict: StrokeVerdict,
    pub delta: StrokeDelta,
    pub stroke_scale: f32,
    pub brush_radius_level: i32,
    pub evidence_threshold: f32,
    pub zone: &'static str,
    pub before_target: Option<SilhouetteScore>,
    pub after_target: Option<SilhouetteScore>,
    pub undo_invoked: bool,
}

/// Complete report returned by [`MotorAdapter3D::run_practice_session`].
#[derive(Debug, Clone)]
pub struct MotorPracticeReport {
    pub goal: String,
    pub window_title: String,
    pub full_app_rect: ScreenRect,
    pub safe_rect: ScreenRect,
    pub blender_auto_launched: bool,
    pub workspace_setup: Option<WorkspaceSetupReport>,
    pub cycles_attempted: usize,
    pub accepted_strokes: usize,
    pub reverted_strokes: usize,
    pub no_evidence_strokes: usize,
    pub best_score: f32,
    pub best_front_score: Option<f32>,
    pub best_profile_score: Option<f32>,
    pub combined_score: f32,
    pub shard_path: PathBuf,
    pub aborted_reason: Option<KillSwitchReason>,
    pub cycle_logs: Vec<MotorCycleSummary>,
}

/// Deterministic autonomous 3D app & motor practice engine (`Core.3.8.0-lab`).
pub struct MotorAdapter3D<'a, B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> {
    backend: &'a B,
    capturer: &'a C,
    kill_switch: &'a TripleKillSwitch,
    launcher: Option<&'a dyn BlenderAppLauncher>,
}

impl<'a, B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'a, B, C> {
    pub fn new(backend: &'a B, capturer: &'a C, kill_switch: &'a TripleKillSwitch) -> Self {
        Self {
            backend,
            capturer,
            kill_switch,
            launcher: None,
        }
    }

    pub fn with_launcher(
        backend: &'a B,
        capturer: &'a C,
        kill_switch: &'a TripleKillSwitch,
        launcher: &'a dyn BlenderAppLauncher,
    ) -> Self {
        Self {
            backend,
            capturer,
            kill_switch,
            launcher: Some(launcher),
        }
    }

    /// Recover through observed UI transitions. Probing is only allowed once
    /// the active mode is confirmed. Navigation never deletes or resets a file.
    pub fn setup_sculpt_workspace(
        &self,
        cage: &WindowCage,
        hands: &MotorHands<'_, B>,
        cfg: &MotorPracticeConfig,
        mut vision_gpu: Option<&mut VisionGpuEngine>,
    ) -> Result<WorkspaceSetupReport, MotorError> {
        let _lab = logger::lab_scope();
        let navigation = if cfg.auto_setup_workspace {
            self.navigate_sculpt(cage, cfg, vision_gpu.as_deref_mut())
        } else {
            self.verify_ui_geometry(cage, cfg)?;
            observe_ui("blender", self.capturer, cage, vision_gpu.as_deref_mut())
                .map(|state| (state, 0))
        };
        let (mut state, steps) = match navigation {
            Ok(result) => result,
            Err(MotorError::CaptureFailed(observed)) => {
                return Err(MotorError::SculptModeNotConfirmed {
                    observed: format!("detected_mode=Unknown | OCR HUD=[] | {observed}"),
                    probe_pixel_delta: 0.0,
                })
            }
            Err(other) => return Err(other),
        };
        let mut delta = 0.0;
        let strategy = if steps == 0 {
            WorkspaceSetupStrategy::AlreadySculptMode
        } else {
            WorkspaceSetupStrategy::GraphNavigation
        };
        if ui_navigator::confirmed_mode(&state, cage) != Some(UIMode::SculptMode) {
            return Err(MotorError::SculptModeNotConfirmed {
                observed: state.hud_summary(),
                probe_pixel_delta: 0.0,
            });
        }
        self.verify_ui_geometry(cage, cfg)?;
        hands.settle_viewport(cage, 250)?;
        let threshold = cfg.min_pixel_delta.max(MIN_ROI_PIXEL_DELTA);
        let limit = cfg.max_setup_retries.clamp(1, 2);
        let mut refocus = None;
        let mut attempt = 0;
        let mut vertices_before = None;
        let mut remesh_requested = false;
        loop {
            attempt += 1;
            // Re-read the selector after redraw. Retry only the probe,
            // never a destructive topology change.
            state = self.require_sculpt_header(cage, cfg, vision_gpu.as_deref_mut(), delta)?;
            if attempt == 1 {
                hands.verify_center(cage)?;
                vertices_before =
                    density::read_vertices(self.capturer, cage, &state, vision_gpu.as_deref_mut())?;
                match vertices_before {
                    Some(n) if n < density::DENSE_VERTICES => {
                        self.prepare_voxel(cage, hands, cfg, vision_gpu.as_deref_mut())?;
                        let fresh = self.require_sculpt_header(
                            cage,
                            cfg,
                            vision_gpu.as_deref_mut(),
                            delta,
                        )?;
                        if density::read_vertices(
                            self.capturer,
                            cage,
                            &fresh,
                            vision_gpu.as_deref_mut(),
                        )? != Some(n)
                        {
                            return Err(MotorError::CaptureFailed(
                                "Cambió la lectura de vértices, se canceló Ctrl+R".into(),
                            ));
                        }
                        hands.verify_center(cage)?;
                        if cfg.live_panel {
                            println!("[2/3] Voxel Remesh fino (Ctrl+R) | Vertices={n}");
                        }
                        hands.voxel_remesh(cage)?;
                        remesh_requested = true;
                    }
                    Some(n) if cfg.live_panel => {
                        println!("[2/3] Malla ya densa (Vertices={n}), omitiendo Voxel Remesh");
                    }
                    None if cfg.live_panel => {
                        println!("[2/3] Vertices ilegibles en el HUD, omitiendo Voxel Remesh")
                    }
                    _ => {}
                }
            } else {
                hands.verify_capture_park(cage)?;
                if let Some(point) = refocus {
                    hands.refocus_at(cage, point)?;
                }
            }
            hands.settle_viewport(cage, 120)?;
            self.verify_ui_geometry(cage, cfg)?;
            let symmetry_x = self.ensure_symmetry_x(cage, hands, cfg)?;
            if cfg.live_panel {
                println!("[2/3] simetria_x={symmetry_x} | verificación visual del header");
            }
            let probe = self.probe_grab(cage, hands, cfg, attempt == 1)?;
            delta = probe.delta.roi_delta_px;
            if cfg.live_panel {
                println!(
                    "[2/3] Grab | intento {attempt}/{limit} | {}",
                    probe.summary()
                );
            }
            if delta < threshold {
                // Never undo an unconfirmed stroke: it might revert a prior edit.
                if attempt < limit {
                    refocus = probe.refocus_point(cage);
                    continue;
                }
                let dir = probe.write_debug(&cfg.lab_root)?;
                return Err(MotorError::SculptModeNotConfirmed {
                    observed: format!(
                        "{} | intento {attempt}/{limit} | {} | umbral ROI={:.3}% | capturas={}",
                        state.hud_summary(),
                        probe.summary(),
                        threshold * 100.0,
                        dir.display()
                    ),
                    probe_pixel_delta: delta,
                });
            }
            let confirmed =
                self.require_sculpt_header(cage, cfg, vision_gpu.as_deref_mut(), delta)?;
            let vertices_after =
                density::read_vertices(self.capturer, cage, &confirmed, vision_gpu)?;
            hands.verify_capture_park(cage)?;
            hands.undo(cage)?;
            let restored = self.parked_control(cage, hands, cfg)?;
            if !probe.restored(restored.as_ref()) {
                return Err(MotorError::SculptModeNotConfirmed {
                    observed: format!(
                        "{} | {} | Ctrl+Z no restauró la referencia visual",
                        confirmed.hud_summary(),
                        probe.summary()
                    ),
                    probe_pixel_delta: delta,
                });
            }
            if cfg.live_panel {
                println!(
                    "[2/3] SculptMode confirmado (Grab roi_delta_px={:.3}%)",
                    delta * 100.0
                );
            }
            return Ok(WorkspaceSetupReport {
                attempts: attempt,
                verified: true,
                probe_pixel_delta: delta,
                viewport_delta_px: probe.delta.viewport_delta_px,
                detected_mode: DetectedBlenderMode::SculptMode,
                observed_hud: confirmed.hud_summary(),
                strategies_attempted: vec![strategy],
                symmetry_x_requested: symmetry_x,
                remesh_requested,
                vertices_before,
                vertices_after,
            });
        }
    }

    fn require_sculpt_header(
        &self,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
        vision: Option<&mut VisionGpuEngine>,
        delta: f32,
    ) -> Result<UIStateSnapshot, MotorError> {
        self.verify_ui_geometry(cage, cfg)?;
        let frame = observe_ui("blender", self.capturer, cage, vision).map_err(|e| match e {
            MotorError::CaptureFailed(reason) => MotorError::SculptModeNotConfirmed {
                observed: format!("detected_mode=Unknown | OCR HUD=[] | {reason}"),
                probe_pixel_delta: delta,
            },
            other => other,
        })?;
        self.verify_ui_geometry(cage, cfg)?;
        if ui_navigator::confirmed_mode(&frame, cage) != Some(UIMode::SculptMode) {
            return Err(MotorError::SculptModeNotConfirmed {
                observed: frame.hud_summary(),
                probe_pixel_delta: delta,
            });
        }
        Ok(frame)
    }

    /// Runs the full autonomous 3-phase visual-motor sculpting practice directly on Blender:
    ///   [1/3] Abriendo/enfocando Blender... (auto-launch if closed + `SW_RESTORE` if minimized + focus)
    ///   [2/3] Navegando UI hacia SculptMode... (observed navigation, visual probe)
    ///   [3/3] Esculpiendo en vivo (ciclo X/N | vista | pincel | delta_px | score | OK/UNDO)
    pub fn run_practice_session(
        &self,
        cfg: &MotorPracticeConfig,
        mut vision_gpu: Option<&mut VisionGpuEngine>,
    ) -> Result<MotorPracticeReport, MotorError> {
        let _lab = logger::lab_scope();
        if cfg.goal.trim().is_empty() {
            return Err(MotorError::InvalidConfig(
                "El objetivo de practica 3d no puede estar vacio.".to_string(),
            ));
        }
        if cfg.cycles == 0 {
            return Err(MotorError::InvalidConfig(
                "El numero de ciclos debe ser >= 1.".to_string(),
            ));
        }

        // Strict `knowledge_lab/` isolation check BEFORE touching Blender or disk
        assert_strict_lab_path(&cfg.lab_root)
            .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;
        let shards_dir = cfg.lab_root.join("shards");
        assert_strict_lab_path(&shards_dir)
            .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;
        let safe_node = sanitize_node_slug(&cfg.node_id);
        let shard_path = shards_dir.join(format!("motor3d_{safe_node}.jsonl"));
        assert_strict_lab_path(&shard_path)
            .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;

        // Decode references once, before opening or changing any Blender scene.
        let targets = planner::Targets::load(cfg)?;
        // Phase [1/3]: Open/restore/focus Blender autonomously (or fail cleanly with 0 events if no launcher)
        if cfg.live_panel {
            println!("[1/3] Abriendo/enfocando Blender...");
        }
        let active_launcher = if cfg.auto_launch_blender {
            self.launcher
        } else {
            None
        };
        let ready = ensure_blender_window_ready(
            self.backend,
            active_launcher,
            self.kill_switch,
            cfg.margins,
            cfg.launch_timeout_secs,
        )?;
        let mut cage = ready.cage;
        let blender_auto_launched = ready.launched_new_process;

        // Countdown before taking live hands control (clean line-by-line output so CMD/PowerShell never merges lines!)
        if cfg.countdown_secs > 0 {
            if cfg.live_panel {
                println!("[1/3] Si la malla tiene menos de 10.000 vértices, Ctrl+R cambiará su topología. Usa una copia.");
            }
            for sec in (1..=cfg.countdown_secs).rev() {
                self.kill_switch.check(self.backend.cursor_pos())?;
                if cfg.live_panel {
                    println!(
                        "Iniciando manos en Blender en {sec}... (mueve el raton a (0,0) o Ctrl+C para parar)"
                    );
                }
                for _ in 0..10 {
                    self.kill_switch.check(self.backend.cursor_pos())?;
                    self.backend.sleep_ms(100);
                }
            }
            // Refresh dual-zone cage AFTER countdown in case user moved, resized, or minimized Blender!
            cage = self.backend.restore_minimized_viewport(cfg.margins)?;
            self.backend.focus_viewport(&cage)?;
        }

        let hands = MotorHands::new(self.backend, self.kill_switch)
            .with_pacing(cfg.stroke_steps, cfg.step_delay_ms);

        let mut accepted_strokes = 0usize;
        let mut reverted_strokes = 0usize;
        let mut no_evidence_strokes = 0usize;
        let mut best_score = 0.0f32;
        let mut best_front_score: Option<f32> = None;
        let mut best_profile_score: Option<f32> = None;
        let mut aborted_reason: Option<KillSwitchReason> = None;
        let mut cycle_logs = Vec::with_capacity(cfg.cycles);
        let mut session_verified_records: Vec<VerifiedMotorStrokeRecord> = Vec::new();

        // Phase [2/3]: Autonomous Sculpt Mode & base mesh workspace preparation (MANDATORY GATE!)
        let workspace_setup = {
            if cfg.live_panel {
                println!("[2/3] Navegando UI hacia SculptMode...");
            }
            match self.setup_sculpt_workspace(&cage, &hands, cfg, vision_gpu.as_deref_mut()) {
                Ok(setup_rep) => Some(setup_rep),
                Err(MotorError::KillSwitchTriggered { reason }) => {
                    return Ok(MotorPracticeReport {
                        goal: cfg.goal.clone(),
                        window_title: cage.window_title,
                        full_app_rect: cage.full_app_rect,
                        safe_rect: cage.viewport_rect,
                        blender_auto_launched,
                        workspace_setup: None,
                        cycles_attempted: 0,
                        accepted_strokes: 0,
                        reverted_strokes: 0,
                        no_evidence_strokes: 0,
                        best_score: 0.0,
                        best_front_score: None,
                        best_profile_score: None,
                        combined_score: 0.0,
                        shard_path,
                        aborted_reason: Some(reason),
                        cycle_logs,
                    });
                }
                Err(other) => return Err(other),
            }
        };

        // Phase [3/3]: Live closed-loop visual-motor sculpting
        let mut session = guided::GuidedSession::new(targets, vision_gpu, &cfg.goal);
        for cycle in 1..=cfg.cycles {
            let (summary, path) = match self.guided_cycle(&cage, &hands, cfg, &mut session, cycle) {
                Ok(outcome) => outcome,
                Err(MotorError::KillSwitchTriggered { reason }) => {
                    aborted_reason = Some(reason);
                    break;
                }
                Err(err) => return Err(err),
            };
            let line = summary.live_line(cfg.cycles);
            match &summary.verdict {
                StrokeVerdict::Accepted {
                    pixel_delta,
                    before_score,
                    after_score,
                    score_delta,
                } => {
                    let [p0, p1, p2] = path.ok_or_else(|| {
                        MotorError::CaptureFailed("Trazo sin silueta verificada".into())
                    })?;
                    accepted_strokes += 1;
                    best_score = best_score.max(*after_score);
                    let seq = MOTOR_RECORD_SEQ.fetch_add(1, Ordering::Relaxed);
                    let rec = VerifiedMotorStrokeRecord {
                        record_id: format!(
                            "m3d_{}_{}_{}_{}",
                            cfg.seed,
                            cycle,
                            seq,
                            Utc::now().timestamp_nanos_opt().unwrap_or(0)
                        ),
                        version: crate::core::DOTO_VERSION.to_string(),
                        goal: cfg.goal.clone(),
                        node_id: cfg.node_id.clone(),
                        cycle,
                        view: summary.view.label().to_string(),
                        brush: summary.brush.label().to_string(),
                        carve: summary.carve,
                        p0: [p0.0, p0.1],
                        p1: [p1.0, p1.1],
                        p2: [p2.0, p2.1],
                        pixel_delta: *pixel_delta,
                        before_score: *before_score,
                        after_score: *after_score,
                        score_delta: *score_delta,
                        recorded_at: Utc::now().to_rfc3339(),
                    };
                    session_verified_records.push(rec);
                    // Persist incrementally into `knowledge_lab/shards/` (strictly 1:1 with accepted strokes)
                    persist_verified_motor_records(&shard_path, &session_verified_records)?;
                    logger::log_info("motor_3d", &line);
                }
                StrokeVerdict::NoEvidence { reason, .. } => {
                    no_evidence_strokes += 1;
                    logger::log_warn("motor_3d", &format!("{line} | {reason}"));
                }
                StrokeVerdict::RejectedReverted { .. } => {
                    reverted_strokes += 1;
                    logger::log_info("motor_3d", &line);
                }
            }
            // Track real observed persistent mesh score per view (never crediting undone regressions).
            let observed_view_score = if matches!(summary.verdict, StrokeVerdict::Accepted { .. }) {
                summary
                    .after_target
                    .or(summary.before_target)
                    .map(|s| s.score)
            } else {
                summary.before_target.map(|s| s.score)
            };
            if let Some(val) = observed_view_score.filter(|v| v.is_finite() && *v > 0.0) {
                match summary.view {
                    ViewportAngle::Front => {
                        best_front_score = Some(best_front_score.map_or(val, |prev| prev.max(val)));
                    }
                    ViewportAngle::Profile => {
                        best_profile_score =
                            Some(best_profile_score.map_or(val, |prev| prev.max(val)));
                    }
                    _ => {}
                }
            }
            if cfg.live_panel {
                println!("{line}");
            }
            cycle_logs.push(summary);
            if session.exhausted() {
                let reason =
                    "Práctica detenida porque no quedan pinceles con respuesta verificable";
                logger::log_warn("motor_3d", reason);
                if cfg.live_panel {
                    println!("[3/3] {reason}");
                }
                break;
            }
        }
        if aborted_reason.is_none() && !cycle_logs.is_empty() {
            let front = self
                .verify_ui_geometry(&cage, cfg)
                .and_then(|()| hands.orbit_view(&cage, ViewportAngle::Front));
            match front {
                Ok(()) => {}
                Err(MotorError::KillSwitchTriggered { reason }) => aborted_reason = Some(reason),
                Err(e) => return Err(e),
            }
        }

        let combined_score = match (best_front_score, best_profile_score) {
            (Some(f), Some(p)) => (f + p) * 0.5,
            (Some(s), None) | (None, Some(s)) => s,
            (None, None) => 0.0,
        };

        Ok(MotorPracticeReport {
            goal: cfg.goal.clone(),
            window_title: cage.window_title,
            full_app_rect: cage.full_app_rect,
            safe_rect: cage.viewport_rect,
            blender_auto_launched,
            workspace_setup,
            cycles_attempted: cycle_logs.len(),
            accepted_strokes,
            reverted_strokes,
            no_evidence_strokes,
            best_score,
            best_front_score,
            best_profile_score,
            combined_score,
            shard_path,
            aborted_reason,
            cycle_logs,
        })
    }
}

/// Formats the clean single-line real-time CMD/PowerShell phase `[3/3]` indicator (zero spam).
pub fn format_live_panel_line(
    cycle: usize,
    total_cycles: usize,
    view: ViewportAngle,
    brush: SculptBrush,
    verdict: &StrokeVerdict,
    undo_invoked: bool,
    kill_tripped: bool,
) -> String {
    let ks_status = if kill_tripped { "DETENIDO" } else { "listo" };
    match verdict {
        StrokeVerdict::Accepted {
            pixel_delta,
            before_score,
            after_score,
            score_delta,
        } => format!(
            "[3/3] Esculpiendo en vivo (ciclo {cycle}/{total_cycles} | vista: {} | pincel: {} | roi_delta_px: {:.3}% | score: {:.2} -> {:.2} (+{:.2} OK) | kill-switch: {ks_status})",
            view.label(),
            brush.label(),
            pixel_delta * 100.0,
            before_score,
            after_score,
            score_delta
        ),
        StrokeVerdict::RejectedReverted {
            pixel_delta,
            before_score,
            after_score,
            score_delta,
        } => format!(
            "[3/3] Esculpiendo en vivo (ciclo {cycle}/{total_cycles} | vista: {} | pincel: {} | roi_delta_px: {:.3}% | score: {:.2} -> {:.2} ({:.2} UNDO) | kill-switch: {ks_status})",
            view.label(),
            brush.label(),
            pixel_delta * 100.0,
            before_score,
            after_score,
            score_delta
        ),
        StrokeVerdict::NoEvidence { pixel_delta, .. } => {
            let tag = if undo_invoked {
                "SIN EVIDENCIA / UNDO"
            } else {
                "SIN EVIDENCIA"
            };
            format!(
                "[3/3] Esculpiendo en vivo (ciclo {cycle}/{total_cycles} | vista: {} | pincel: {} | roi_delta_px: {:.3}% | score: 0.00 ({tag}) | kill-switch: {ks_status})",
                view.label(),
                brush.label(),
                pixel_delta * 100.0
            )
        }
    }
}

/// Normalize shard filenames without changing the recorded training goal.
fn sanitize_node_slug(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c.to_ascii_lowercase()
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "local".to_string()
    } else {
        cleaned
    }
}

/// Appends ONLY newly accepted verified stroke records to `shard_path` strictly inside `knowledge_lab/`,
/// enforcing `assert_strict_lab_path` and atomic `.tmp`/`.bak.tmp` writes with 1:1 deduplication by `record_id`.
fn persist_verified_motor_records(
    shard_path: &Path,
    session_records: &[VerifiedMotorStrokeRecord],
) -> Result<(), MotorError> {
    assert_strict_lab_path(shard_path)
        .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;

    let mut all_records: Vec<VerifiedMotorStrokeRecord> = Vec::new();
    let mut seen_ids = std::collections::BTreeSet::new();

    let mut previous = None;
    if shard_path.is_file() {
        let existing = fs::read_to_string(shard_path).map_err(|e| MotorError::PersistFailed {
            path: shard_path.to_path_buf(),
            reason: format!("no se pudo leer shard motor3d existente: {e}"),
        })?;
        for (idx, line) in existing.lines().enumerate() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let rec: VerifiedMotorStrokeRecord =
                serde_json::from_str(trimmed).map_err(|e| MotorError::PersistFailed {
                    path: shard_path.to_path_buf(),
                    reason: format!(
                        "linea {} corrupta en shard motor3d (abortando para no sobrescribir datos): {e}",
                        idx + 1
                    ),
                })?;
            if seen_ids.insert(rec.record_id.clone()) {
                all_records.push(rec);
            }
        }
        previous = Some(existing);
    }

    for rec in session_records {
        if seen_ids.insert(rec.record_id.clone()) {
            all_records.push(rec.clone());
        }
    }

    let mut buf = String::new();
    for rec in &all_records {
        let line = serde_json::to_string(rec).map_err(|e| MotorError::PersistFailed {
            path: shard_path.to_path_buf(),
            reason: format!("error serializando registro motor3d: {e}"),
        })?;
        buf.push_str(&line);
        buf.push('\n');
    }

    replace_lab_snapshot(
        shard_path,
        buf.as_bytes(),
        previous.as_deref().map(str::as_bytes),
    )
    .map_err(|e| match e {
        crate::core::imaginator::ImaginationError::LabIsolationViolation { .. } => {
            MotorError::LabIsolationViolation(e.to_string())
        }
        other => MotorError::PersistFailed {
            path: shard_path.to_path_buf(),
            reason: other.to_string(),
        },
    })?;

    Ok(())
}

/// Counts valid verified motor stroke records stored in a `knowledge_lab/shards/motor3d_*.jsonl` file.
pub fn load_verified_motor_records(
    shard_path: &Path,
) -> Result<Vec<VerifiedMotorStrokeRecord>, MotorError> {
    if !shard_path.is_file() {
        return Ok(Vec::new());
    }
    let content = fs::read_to_string(shard_path).map_err(|e| MotorError::PersistFailed {
        path: shard_path.to_path_buf(),
        reason: e.to_string(),
    })?;
    let mut out = Vec::new();
    for line in content.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let rec: VerifiedMotorStrokeRecord =
            serde_json::from_str(t).map_err(|e| MotorError::PersistFailed {
                path: shard_path.to_path_buf(),
                reason: format!("linea JSONL corrupta en shard motor3d: {e}"),
            })?;
        out.push(rec);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::{Rgb, RgbImage};
    use std::sync::atomic::AtomicBool;
    use std::sync::{Arc, Mutex};
    use std::time::{SystemTime, UNIX_EPOCH};

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum MockMotorEvent {
        Focus,
        Move(i32, i32),
        MoveZone(CageZone, i32, i32),
        MouseDown(MotorButton),
        MouseUp(MotorButton),
        KeyDown(MotorKey),
        KeyUp(MotorKey),
        TypedChar(char),
    }

    type MoveKillHook = Arc<dyn Fn(&MockMotorBackend) + Send + Sync>;

    struct MockMotorBackend {
        cage: Mutex<Option<WindowCage>>,
        foreground: AtomicBool,
        cursor: Mutex<(i32, i32)>,
        events: Mutex<Vec<MockMotorEvent>>,
        sleeps: Mutex<Vec<u64>>,
        /// Optional hook fired on the N-th `Move` call to simulate mid-stroke/mid-setup kill-switch trigger
        kill_on_move_index: Option<(usize, MoveKillHook)>,
        move_count: Mutex<usize>,
        /// Optional hook fired on the N-th `TypedChar` call to simulate kill-switch mid-F3 typing
        kill_on_char_index: Option<(usize, MoveKillHook)>,
        char_count: Mutex<usize>,
        kill_on_key: Option<(MotorKey, Arc<AtomicBool>)>,
    }

    impl MockMotorBackend {
        fn with_cage(cage: WindowCage) -> Self {
            let center = cage.norm_to_screen(0.5, 0.5);
            Self {
                cage: Mutex::new(Some(cage)),
                foreground: AtomicBool::new(true),
                cursor: Mutex::new(center),
                events: Mutex::new(Vec::new()),
                sleeps: Mutex::new(Vec::new()),
                kill_on_move_index: None,
                move_count: Mutex::new(0),
                kill_on_char_index: None,
                char_count: Mutex::new(0),
                kill_on_key: None,
            }
        }

        fn without_blender() -> Self {
            Self {
                cage: Mutex::new(None),
                foreground: AtomicBool::new(false),
                cursor: Mutex::new((400, 400)),
                events: Mutex::new(Vec::new()),
                sleeps: Mutex::new(Vec::new()),
                kill_on_move_index: None,
                move_count: Mutex::new(0),
                kill_on_char_index: None,
                char_count: Mutex::new(0),
                kill_on_key: None,
            }
        }

        fn events(&self) -> Vec<MockMotorEvent> {
            self.events.lock().unwrap().clone()
        }

        fn sleeps(&self) -> Vec<u64> {
            self.sleeps.lock().unwrap().clone()
        }

        fn typed_string(&self) -> String {
            self.events()
                .into_iter()
                .filter_map(|e| match e {
                    MockMotorEvent::TypedChar(ch) => Some(ch),
                    _ => None,
                })
                .collect()
        }

        fn undo_count(&self) -> usize {
            let evs = self.events();
            evs.windows(2)
                .filter(|w| {
                    w[0] == MockMotorEvent::KeyDown(MotorKey::Ctrl)
                        && w[1] == MockMotorEvent::KeyDown(MotorKey::KeyZ)
                })
                .count()
        }
    }

    impl MotorBackend for MockMotorBackend {
        fn locate_viewport(&self, _margins: CageMargins) -> Result<WindowCage, MotorError> {
            self.cage.lock().unwrap().clone().ok_or_else(|| {
                MotorError::BlenderWindowNotFound(
                    "Blender no esta abierto (simulado en test).".to_string(),
                )
            })
        }

        fn focus_viewport(&self, _cage: &WindowCage) -> Result<(), MotorError> {
            self.events.lock().unwrap().push(MockMotorEvent::Focus);
            Ok(())
        }

        fn is_viewport_foreground(&self, _cage: &WindowCage) -> bool {
            self.foreground.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn cursor_pos(&self) -> Option<(i32, i32)> {
            Some(*self.cursor.lock().unwrap())
        }

        fn move_cursor_in_zone(
            &self,
            cage: &WindowCage,
            zone: CageZone,
            x: i32,
            y: i32,
        ) -> Result<(i32, i32), MotorError> {
            let clamped = cage.clamp_in_zone(zone, x, y);
            *self.cursor.lock().unwrap() = clamped;
            {
                let mut evs = self.events.lock().unwrap();
                evs.push(MockMotorEvent::Move(clamped.0, clamped.1));
                evs.push(MockMotorEvent::MoveZone(zone, clamped.0, clamped.1));
            }

            let mut mc = self.move_count.lock().unwrap();
            *mc += 1;
            let cur_idx = *mc;
            drop(mc);

            if let Some((trigger_idx, ref cb)) = self.kill_on_move_index {
                if cur_idx == trigger_idx {
                    cb(self);
                }
            }
            Ok(clamped)
        }

        fn mouse_down(&self, button: MotorButton) -> Result<(), MotorError> {
            self.events
                .lock()
                .unwrap()
                .push(MockMotorEvent::MouseDown(button));
            Ok(())
        }

        fn mouse_up(&self, button: MotorButton) -> Result<(), MotorError> {
            self.events
                .lock()
                .unwrap()
                .push(MockMotorEvent::MouseUp(button));
            Ok(())
        }

        fn key_down(&self, key: MotorKey) -> Result<(), MotorError> {
            self.events
                .lock()
                .unwrap()
                .push(MockMotorEvent::KeyDown(key));
            if let Some((trigger, flag)) = &self.kill_on_key {
                if key == *trigger {
                    flag.store(true, Ordering::SeqCst);
                }
            }
            Ok(())
        }

        fn key_up(&self, key: MotorKey) -> Result<(), MotorError> {
            self.events.lock().unwrap().push(MockMotorEvent::KeyUp(key));
            Ok(())
        }

        fn type_unicode_char(&self, ch: char) -> Result<(), MotorError> {
            self.events
                .lock()
                .unwrap()
                .push(MockMotorEvent::TypedChar(ch));

            let mut cc = self.char_count.lock().unwrap();
            *cc += 1;
            let cur_idx = *cc;
            drop(cc);

            if let Some((trigger_idx, ref cb)) = self.kill_on_char_index {
                if cur_idx == trigger_idx {
                    cb(self);
                }
            }
            Ok(())
        }

        fn sleep_ms(&self, ms: u64) {
            if ms > 0 {
                self.sleeps.lock().unwrap().push(ms);
            }
        }
    }

    struct SequenceCapturer {
        frames: Vec<RgbImage>,
        cursor: Mutex<usize>,
        hud_sequence: Vec<String>,
        hud_cursor: Mutex<usize>,
    }

    impl SequenceCapturer {
        fn new(frames: Vec<RgbImage>) -> Self {
            Self {
                frames,
                cursor: Mutex::new(0),
                hud_sequence: Vec::new(),
                hud_cursor: Mutex::new(0),
            }
        }

        fn with_hud_texts(mut self, texts: Vec<&str>) -> Self {
            self.hud_sequence = texts.into_iter().map(|s| s.to_string()).collect();
            self
        }
    }

    impl ViewportCapturer for SequenceCapturer {
        fn capture_viewport(&self, _cage: &ViewportCage) -> Result<RgbImage, MotorError> {
            let mut idx = self.cursor.lock().unwrap();
            let f = self
                .frames
                .get(*idx)
                .or_else(|| self.frames.last())
                .cloned()
                .ok_or_else(|| MotorError::CaptureFailed("sin frames en mock".to_string()))?;
            *idx += 1;
            Ok(f)
        }

        fn inspect_mode_hud_override(&self) -> Option<String> {
            if self.hud_sequence.is_empty() {
                return None;
            }
            let mut idx = self.hud_cursor.lock().unwrap();
            let txt = self
                .hud_sequence
                .get(*idx)
                .or_else(|| self.hud_sequence.last())
                .cloned();
            *idx += 1;
            txt
        }
    }

    fn unique_motor_lab_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("doto_motor3d_{tag}_{nanos}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_test_cage() -> ViewportCage {
        ViewportCage::from_client_rect(
            12345,
            "Blender 5.3 - Sculpt",
            ScreenRect {
                left: 100,
                top: 80,
                right: 1700,
                bottom: 980,
            },
            CageMargins::default(),
        )
        .unwrap()
    }

    /// Draws a clean symmetric oval bust silhouette (high score) vs asymmetric noisy blob (low score).
    fn render_silhouette_frame(
        asymmetry_shift: i32,
        scattered_noise: bool,
        height_scale: f32,
    ) -> RgbImage {
        let w = 160u32;
        let h = 120u32;
        let mut img = RgbImage::from_pixel(w, h, Rgb([42, 44, 52]));
        let cx = 80.0f32;
        let cy = 60.0f32;
        let rx = 27.0f32;
        let ry = (37.0f32 * height_scale).clamp(12.0, 52.0);
        for y in 0..h {
            for x in 0..w {
                let mut dx = (x as f32 - cx) / rx;
                let dy = (y as f32 - cy) / ry;
                if asymmetry_shift != 0 && x > 80 {
                    dx = ((x as i32 - 80 - asymmetry_shift) as f32) / (rx * 1.45);
                }
                if dx * dx + dy * dy <= 1.0 {
                    img.put_pixel(x, y, Rgb([195, 198, 206]));
                }
            }
        }
        if scattered_noise {
            // Jagged detached noise fragments that wreck bilateral symmetry AND compactness
            for i in 0..24u32 {
                let nx = 10 + (i * 5) % 45;
                let ny = 12 + (i * 9) % 95;
                for ox in 0..4 {
                    for oy in 0..3 {
                        img.put_pixel(
                            (nx + ox).min(w - 1),
                            (ny + oy).min(h - 1),
                            Rgb([210, 120, 90]),
                        );
                    }
                }
            }
        }
        img
    }

    /// Adversarial Test 2 (Jaula de Viewport):
    /// Injecting negative, off-screen, NaN, and menu-bar coordinates MUST clamp strictly inside `safe_rect`.
    #[test]
    fn adversarial_test_2_viewport_cage_clamps_out_of_bounds_and_menu_coordinates() {
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage.clone());
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let hands = MotorHands::new(&backend, &ks).with_pacing(8, 0);

        // Safe rect MUST strictly exclude top menu bar, left toolbar, right panels, and bottom status bar
        assert!(cage.safe_rect.left > cage.client_screen_rect.left + 80);
        assert!(cage.safe_rect.top > cage.client_screen_rect.top + 80);
        assert!(cage.safe_rect.right < cage.client_screen_rect.right - 200);
        assert!(cage.safe_rect.bottom < cage.client_screen_rect.bottom - 50);

        // 1. Direct out-of-bounds absolute pixel injection (negative, huge, menu bar, title bar)
        let hostile_abs = [
            (-5000, -5000),
            (0, 0),
            (
                cage.client_screen_rect.left + 5,
                cage.client_screen_rect.top + 5,
            ), // menu bar!
            (
                cage.client_screen_rect.right - 5,
                cage.client_screen_rect.top + 10,
            ), // close button X!
            (99999, 99999),
            (i32::MIN, i32::MAX),
        ];
        for (hx, hy) in hostile_abs {
            let clamped = backend.move_cursor_clamped(&cage, hx, hy).unwrap();
            assert!(
                cage.contains_screen_point(clamped.0, clamped.1),
                "Coordenada hostil ({hx},{hy}) escapo de la jaula: {clamped:?} vs {:?}",
                cage.safe_rect
            );
        }

        // 2. Hostile normalized Bézier stroke (negative, > 1.0, NaN, inf)
        let _ = hands
            .sculpt_stroke(
                &cage,
                (-3.5, -2.0),
                (f32::NAN, 12.0),
                (5.0, f32::INFINITY),
                false,
            )
            .unwrap();

        for ev in backend.events() {
            if let MockMotorEvent::Move(mx, my) = ev {
                assert!(
                    cage.contains_screen_point(mx, my),
                    "Movimiento ({mx},{my}) salio de safe_rect {:?}",
                    cage.safe_rect
                );
            }
        }
    }

    /// Adversarial Test 3 (Kill-Switch y limpieza de teclas):
    /// Tripping kill-switch mid-stroke while `Ctrl+LMB` are held MUST abort immediately AND emit
    /// `MouseUp(Left)` + `KeyUp(Ctrl)` so ZERO keys or mouse buttons remain stuck!
    #[test]
    fn adversarial_test_3_kill_switch_mid_stroke_aborts_and_releases_ctrl_and_lmb() {
        let cage = make_test_cage();
        let ctrl_c = Arc::new(AtomicBool::new(false));
        let ks = TripleKillSwitch::new(Arc::clone(&ctrl_c));

        // Scenario A: Corner escape `(2, 3)` mid-stroke during `carve = true` (`Ctrl+LMB`)
        let mut backend_corner = MockMotorBackend::with_cage(cage.clone());
        backend_corner.kill_on_move_index = Some((
            4,
            Arc::new(|b: &MockMotorBackend| {
                // Simulate human flicking mouse to emergency corner (2, 3) mid-stroke!
                *b.cursor.lock().unwrap() = (2, 3);
            }),
        ));
        let hands_a = MotorHands::new(&backend_corner, &ks).with_pacing(16, 0);
        let err_a = hands_a
            .sculpt_stroke(&cage, (0.3, 0.3), (0.5, 0.5), (0.7, 0.7), true)
            .unwrap_err();
        assert!(
            matches!(
                err_a,
                MotorError::KillSwitchTriggered {
                    reason: KillSwitchReason::CornerEscape { .. }
                }
            ),
            "Debio abortar por esquina (0,0), obtuvo: {err_a:?}"
        );
        let evs_a = backend_corner.events();
        assert!(evs_a.contains(&MockMotorEvent::KeyDown(MotorKey::Ctrl)));
        assert!(evs_a.contains(&MockMotorEvent::MouseDown(MotorButton::Left)));
        assert!(
            evs_a.contains(&MockMotorEvent::MouseUp(MotorButton::Left)),
            "LMB quedo pegado tras abortar: {evs_a:?}"
        );
        assert!(
            evs_a.contains(&MockMotorEvent::KeyUp(MotorKey::Ctrl)),
            "Ctrl quedo pegado tras abortar: {evs_a:?}"
        );
        // Verify clean LIFO release at the end (MouseUp before KeyUp)
        let n = evs_a.len();
        assert_eq!(evs_a[n - 2], MockMotorEvent::MouseUp(MotorButton::Left));
        assert_eq!(evs_a[n - 1], MockMotorEvent::KeyUp(MotorKey::Ctrl));

        // Scenario B: Manual user cursor interference (human yanks mouse 180px away mid-stroke)
        let ks_b = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let mut backend_human = MockMotorBackend::with_cage(cage.clone());
        backend_human.kill_on_move_index = Some((
            3,
            Arc::new(|b: &MockMotorBackend| {
                let (x, y) = *b.cursor.lock().unwrap();
                *b.cursor.lock().unwrap() = (x + 180, y + 120);
            }),
        ));
        let hands_b = MotorHands::new(&backend_human, &ks_b).with_pacing(16, 0);
        let err_b = hands_b
            .sculpt_stroke(&cage, (0.3, 0.4), (0.5, 0.5), (0.7, 0.6), true)
            .unwrap_err();
        assert!(matches!(
            err_b,
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::UserInterference { .. }
            }
        ));
        let evs_b = backend_human.events();
        assert_eq!(
            evs_b[evs_b.len() - 2],
            MockMotorEvent::MouseUp(MotorButton::Left)
        );
        assert_eq!(
            evs_b[evs_b.len() - 1],
            MockMotorEvent::KeyUp(MotorKey::Ctrl)
        );
    }

    /// Adversarial Test 4 (Cero progreso falso):
    /// 1. `after_frame == before_frame` (`pixel_delta == 0`) -> `NoEvidence`, `credited_score == 0.0`, 0 accepted.
    /// 2. `score(after) < score(before)` -> invokes `Ctrl+Z` (`undo()`) and records 0 accepted successes!
    #[test]
    fn adversarial_test_4_zero_delta_is_no_evidence_and_regressive_stroke_triggers_undo() {
        let good_frame = render_silhouette_frame(0, false, 1.0);
        let worse_frame = render_silhouette_frame(18, true, 0.55);

        // Direct sanity check on real CV metrics (0% fixed scores!)
        let eval_good = evaluate_viewport_frame(&good_frame, "busto anime", None);
        let eval_worse = evaluate_viewport_frame(&worse_frame, "busto anime", None);
        assert!(
            eval_good.score > eval_worse.score + 0.15,
            "Buen busto ({:.3}) debe superar blob asimetrico ({:.3})",
            eval_good.score,
            eval_worse.score
        );

        // 4A. Identical frames -> pixel_delta == 0.0 -> NoEvidence & credited_score == 0.0
        let v_same = judge_stroke_frames(
            &good_frame,
            &good_frame,
            "busto anime",
            MIN_VIEWPORT_PIXEL_DELTA,
            None,
        );
        match v_same {
            StrokeVerdict::NoEvidence {
                pixel_delta,
                credited_score,
                ..
            } => {
                assert_eq!(pixel_delta, 0.0);
                assert_eq!(credited_score, 0.0);
            }
            other => panic!("Frames identicos deben dar NoEvidence (0.0), obtuvo: {other:?}"),
        }

        // 4B. Full loop with 1 zero-delta cycle + 1 regressive cycle -> MUST undo BOTH & record 0 successes!
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage);
        let capturer = SequenceCapturer::new(vec![
            worse_frame.clone(), // Grab probe before
            good_frame.clone(),  // Grab probe after
            good_frame.clone(),  // cycle 1 before
            good_frame.clone(),  // cycle 1 after (identical -> pixel_delta == 0)
            good_frame.clone(),  // cycle 2 before (high score)
            worse_frame.clone(), // cycle 2 after (lower score -> regressive)
        ])
        .with_hud_texts(vec!["Sculpt Mode"]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);

        let dir = unique_motor_lab_dir("zero_and_regress");
        let lab_root = dir.join("knowledge_lab");
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 2,
            seed: 99,
            lab_root,
            node_id: "test_node".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: false,
            ..MotorPracticeConfig::default()
        };

        let report = adapter.run_practice_session(&cfg, None).unwrap();
        assert_eq!(report.accepted_strokes, 0);
        assert_eq!(report.no_evidence_strokes, 1);
        assert_eq!(report.reverted_strokes, 1);
        assert_eq!(report.best_score, 0.0);
        // Zero-delta stroke MUST NOT send Ctrl+Z (would undo prior accepted stroke in Blender!),
        // while the regressive stroke MUST send exactly 1 Ctrl+Z!
        assert!(!report.cycle_logs[0].undo_invoked);
        assert!(report.cycle_logs[1].undo_invoked);
        assert_eq!(
            backend.undo_count(),
            2,
            "Un Ctrl+Z para la prueba Grab y otro para el trazo regresivo, ninguno en delta=0"
        );
        assert!(
            load_verified_motor_records(&report.shard_path)
                .unwrap()
                .is_empty(),
            "No debe persistir ningun exito cuando todos los trazos fallaron o dieron NoEvidence"
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// Adversarial Test 5 (Blender cerrado):
    /// Without a Blender window detected -> returns `BlenderWindowNotFound` emitting ZERO mouse/key events!
    #[test]
    fn adversarial_test_5_closed_blender_returns_not_found_with_zero_mouse_events() {
        let backend = MockMotorBackend::without_blender();
        let capturer = SequenceCapturer::new(vec![]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);

        let dir = unique_motor_lab_dir("closed_blender");
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 3,
            seed: 7,
            lab_root: dir.join("knowledge_lab"),
            node_id: "test_closed".to_string(),
            countdown_secs: 0,
            live_panel: false,
            ..MotorPracticeConfig::default()
        };

        let err = adapter.run_practice_session(&cfg, None).unwrap_err();
        assert!(
            matches!(err, MotorError::BlenderWindowNotFound(_)),
            "Debio retornar BlenderWindowNotFound, obtuvo: {err:?}"
        );
        assert!(
            backend.events().is_empty(),
            "PROHIBIDO emitir eventos de raton/teclado si Blender esta cerrado: {:?}",
            backend.events()
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// Adversarial Test 6 (Conteo 1:1):
    /// 3 accepted strokes + 2 undone strokes -> persists STRICTLY 3 successes in `knowledge_lab/shards/`,
    /// never 5 or 6, with 0 writes outside `knowledge_lab/`.
    #[test]
    fn adversarial_test_6_three_accepted_and_two_undone_persist_strictly_three_records() {
        let low_frame = render_silhouette_frame(16, true, 0.58);
        let mid_frame = render_silhouette_frame(6, false, 0.85);
        let high_frame = render_silhouette_frame(0, false, 1.0);
        assert!(
            evaluate_viewport_frame(&high_frame, "busto anime", None).score
                > evaluate_viewport_frame(&mid_frame, "busto anime", None).score
        );
        assert!(
            evaluate_viewport_frame(&mid_frame, "busto anime", None).score
                > evaluate_viewport_frame(&low_frame, "busto anime", None).score
        );

        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage);
        // 5 cycles:
        //   1: low -> mid   (ACCEPTED #1)
        //   2: high -> low  (REJECTED -> UNDO #1)
        //   3: mid -> high  (ACCEPTED #2)
        //   4: high -> mid  (REJECTED -> UNDO #2)
        //   5: low -> high  (ACCEPTED #3)
        let capturer = SequenceCapturer::new(vec![
            low_frame.clone(), // mandatory Grab probe
            high_frame.clone(),
            low_frame.clone(),
            mid_frame.clone(),
            high_frame.clone(),
            low_frame.clone(),
            mid_frame.clone(),
            high_frame.clone(),
            high_frame.clone(),
            mid_frame.clone(),
            low_frame.clone(),
            high_frame.clone(),
        ])
        .with_hud_texts(vec!["Sculpt Mode"]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);

        let dir = unique_motor_lab_dir("count_1_to_1");
        let lab_root = dir.join("knowledge_lab");
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 5,
            seed: 42,
            lab_root,
            node_id: "pc_motor_1to1".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: false,
            ..MotorPracticeConfig::default()
        };

        let report = adapter.run_practice_session(&cfg, None).unwrap();
        assert_eq!(report.cycles_attempted, 5);
        assert_eq!(report.accepted_strokes, 3);
        assert_eq!(report.reverted_strokes, 2);
        assert_eq!(report.no_evidence_strokes, 0);
        assert_eq!(backend.undo_count(), 3); // Grab probe plus two regressions

        let persisted = load_verified_motor_records(&report.shard_path).unwrap();
        assert_eq!(
            persisted.len(),
            3,
            "3 trazos aceptados + 2 deshechos deben persistir ESTRICTAMENTE 3 exitos (nunca 5 ni 6), obtuvo {}",
            persisted.len()
        );
        assert!(report
            .shard_path
            .to_string_lossy()
            .contains("knowledge_lab"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn regression_motor3d_audit_fixes_axis_gradient_multimonitor_and_modal_escape() {
        // 1. Multi-monitor negative coordinates must NEVER false-trigger primary-display CornerEscape,
        //    while `(0, 0)` and `(4, 5)` MUST trigger it immediately.
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        assert!(ks.check(Some((-1400, -300))).is_ok());
        assert!(ks.check(Some((-50, 200))).is_ok());
        assert!(matches!(
            ks.check(Some((3, 4))),
            Err(MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::CornerEscape { x: 3, y: 4 }
            })
        ));

        // 2. Vertical gradient Blender theme + bright 1px horizontal red X-axis (`Numpad 1`)
        //    must still extract clean symmetric silhouette with high score.
        let w = 160u32;
        let h = 120u32;
        let mut grad = RgbImage::new(w, h);
        for y in 0..h {
            let bg = (28 + (y * 55 / h)) as u8;
            for x in 0..w {
                grad.put_pixel(x, y, Rgb([bg, bg + 2, bg + 6]));
            }
        }
        // Draw bright 1px red X-axis across full width at y = 60 (Blender Front Ortho)
        for x in 0..w {
            grad.put_pixel(x, 60, Rgb([220, 45, 45]));
        }
        // Draw symmetric oval bust on top of gradient + axis
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f32 - 80.0) / 27.0;
                let dy = (y as f32 - 60.0) / 37.0;
                if dx * dx + dy * dy <= 1.0 {
                    grad.put_pixel(x, y, Rgb([200, 204, 212]));
                }
            }
        }
        let eval = evaluate_viewport_frame(&grad, "busto anime", None);
        assert!(
            eval.bilateral_symmetry > 0.85 && eval.score > 0.72,
            "Fondo degradado + eje X rojo no debe corromper silueta: {eval:?}"
        );

        // 3. Kill-switch firing during modal `SculptBrush::Radius` (`F`) MUST emit Escape so Blender
        //    does not stay stuck in interactive brush-resize mode!
        let cage = make_test_cage();
        let ctrl_c = Arc::new(AtomicBool::new(false));
        let ks_modal = TripleKillSwitch::new(Arc::clone(&ctrl_c));
        let mut backend = MockMotorBackend::with_cage(cage.clone());
        let ctrl_c_clone = Arc::clone(&ctrl_c);
        // Move #1 parks center in select_brush; Move #2 nudges after pressing F -> trip Ctrl+C right before LMB confirm
        backend.kill_on_move_index = Some((
            2,
            Arc::new(move |_| {
                ctrl_c_clone.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        ));
        let hands = MotorHands::new(&backend, &ks_modal).with_pacing(6, 0);
        let err = hands.select_brush(&cage, SculptBrush::Radius).unwrap_err();
        assert!(matches!(
            err,
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::CtrlC
            }
        ));
        let evs = backend.events();
        assert!(
            evs.contains(&MockMotorEvent::KeyDown(MotorKey::Escape))
                && evs.contains(&MockMotorEvent::KeyUp(MotorKey::Escape)),
            "Abortar tras pulsar F debe enviar Escape limpio: {evs:?}"
        );

        // 4. Kill-switch firing right after moving to stroke start MUST abort BEFORE pressing Ctrl/LMB!
        let ks_preclick = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let mut backend_preclick = MockMotorBackend::with_cage(cage.clone());
        backend_preclick.kill_on_move_index = Some((
            1,
            Arc::new(|b: &MockMotorBackend| {
                // Human flicks mouse to corner (1, 1) right after move to start_px, before click!
                *b.cursor.lock().unwrap() = (1, 1);
            }),
        ));
        let hands_pre = MotorHands::new(&backend_preclick, &ks_preclick).with_pacing(6, 0);
        let err_pre = hands_pre
            .sculpt_stroke(&cage, (0.3, 0.4), (0.5, 0.5), (0.7, 0.6), true)
            .unwrap_err();
        assert!(matches!(
            err_pre,
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::CornerEscape { .. }
            }
        ));
        let evs_pre = backend_preclick.events();
        assert!(
            !evs_pre.contains(&MockMotorEvent::KeyDown(MotorKey::Ctrl))
                && !evs_pre.contains(&MockMotorEvent::MouseDown(MotorButton::Left)),
            "No debe pulsar Ctrl ni LMB si el kill-switch salta antes del clic: {evs_pre:?}"
        );
    }

    /// Core.3.8.0-lab Adversarial Test 1 (Lanzador automático de Blender):
    /// Verifies deterministic executable resolution (`.env` `BLENDER_PATH`, highest standard version in
    /// `Blender Foundation`, `PATH`) AND clean non-panicking `BlenderLaunchFailed` error when absent.
    #[test]
    fn adversarial_v380_test_1_blender_launcher_resolves_path_and_handles_missing_binary_cleanly() {
        let dir = unique_motor_lab_dir("v380_launcher");

        // 1A. Missing binary across env / .env / Program Files / PATH -> clean Err(BlenderLaunchFailed) without panic
        let empty_env = dir.join(".env_empty");
        fs::write(&empty_env, "# sin blender\nDOTO_NODE_ID=test\n").unwrap();
        let empty_pf = dir.join("EmptyProgramFiles");
        fs::create_dir_all(&empty_pf).unwrap();
        let err_missing =
            resolve_blender_executable_from(None, Some(&empty_env), Some(&empty_pf), &[])
                .unwrap_err();
        assert!(
            matches!(err_missing, MotorError::BlenderLaunchFailed(_)),
            "Binario ausente debe devolver BlenderLaunchFailed limpio, obtuvo: {err_missing:?}"
        );

        // 1B. Standard `Blender Foundation/Blender X.Y/blender.exe` picks newest version (5.3 > 4.2)
        let pf = dir.join("Blender Foundation");
        let v42 = pf.join("Blender 4.2").join("blender.exe");
        let v53 = pf.join("Blender 5.3").join("blender.exe");
        fs::create_dir_all(v42.parent().unwrap()).unwrap();
        fs::create_dir_all(v53.parent().unwrap()).unwrap();
        fs::write(&v42, b"MZ").unwrap();
        fs::write(&v53, b"MZ").unwrap();
        let resolved_pf =
            resolve_blender_executable_from(None, Some(&empty_env), Some(&pf), &[]).unwrap();
        assert_eq!(resolved_pf, v53);

        // 1C. `.env` `BLENDER_PATH` takes precedence over Program Files
        let custom_exe = dir.join("custom_blender").join("blender.exe");
        fs::create_dir_all(custom_exe.parent().unwrap()).unwrap();
        fs::write(&custom_exe, b"MZ").unwrap();
        let dotenv_file = dir.join(".env");
        fs::write(
            &dotenv_file,
            format!("BLENDER_PATH=\"{}\"\n", custom_exe.display()),
        )
        .unwrap();
        let resolved_env =
            resolve_blender_executable_from(None, Some(&dotenv_file), Some(&pf), &[]).unwrap();
        assert_eq!(resolved_env, custom_exe);

        // 1D. Invalid explicit BLENDER_PATH override returns clear error (no panic)
        let bad_override = dir.join("does_not_exist_blender.exe");
        let err_bad = resolve_blender_executable_from(
            Some(&bad_override),
            Some(&dotenv_file),
            Some(&pf),
            &[],
        )
        .unwrap_err();
        assert!(matches!(err_bad, MotorError::BlenderLaunchFailed(_)));

        let _ = fs::remove_dir_all(&dir);
    }

    /// Core.3.8.0-lab Adversarial Test 2 (Jaula dual `full_app_rect` vs `viewport_rect`):
    /// - `click_at` / `double_click_at` CAN reach Blender's top menus/mode dropdown & right properties
    ///   inside `full_app_rect` (outside `viewport_rect`) while clamping coordinates outside Blender's
    ///   window back into `full_app_rect`.
    /// - `sculpt_stroke` remains strictly clamped inside `viewport_rect` (never touches menus or desktop!).
    #[test]
    fn adversarial_v380_test_2_dual_cage_click_at_full_app_vs_sculpt_stroke_viewport() {
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage.clone());
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let hands = MotorHands::new(&backend, &ks).with_pacing(8, 0);

        // Pick a real Blender top-menu / mode-dropdown pixel inside `full_app_rect` but OUTSIDE `viewport_rect`
        let menu_x = cage.full_app_rect.left + 40;
        let menu_y = cage.full_app_rect.top + 20;
        assert!(cage.contains_app_point(menu_x, menu_y));
        assert!(!cage.contains_screen_point(menu_x, menu_y));

        // 1. `click_at` and `double_click_at` reach that Blender menu exact pixel inside `full_app_rect`
        let clicked = hands.click_at(&cage, menu_x, menu_y).unwrap();
        assert_eq!(clicked, (menu_x, menu_y));
        let dclicked = hands.double_click_at(&cage, menu_x, menu_y).unwrap();
        assert_eq!(dclicked, (menu_x, menu_y));

        // 2. Hostile off-window coordinates (desktop / taskbar / Doto console) passed to `click_at`
        //    MUST clamp strictly inside `full_app_rect` (NEVER escape Blender window!)
        for (hx, hy) in [
            (-5000, -5000),
            (0, 0),
            (99999, 99999),
            (
                cage.full_app_rect.right + 400,
                cage.full_app_rect.bottom + 300,
            ),
        ] {
            let clamped = hands.click_at(&cage, hx, hy).unwrap();
            assert!(
                cage.contains_app_point(clamped.0, clamped.1),
                "click_at({hx},{hy}) escapo de full_app_rect: {clamped:?} vs {:?}",
                cage.full_app_rect
            );
        }

        // 3. `sculpt_stroke` with hostile out-of-bounds normalized coordinates MUST stay strictly inside `viewport_rect`
        let events_before_stroke = backend.events().len();
        let _ = hands
            .sculpt_stroke(&cage, (-2.0, -3.0), (0.5, 5.0), (4.0, f32::NAN), false)
            .unwrap();
        for ev in backend.events().into_iter().skip(events_before_stroke) {
            if let MockMotorEvent::MoveZone(zone, mx, my) = ev {
                assert_eq!(zone, CageZone::Viewport);
                assert!(
                    cage.contains_screen_point(mx, my),
                    "sculpt_stroke escapo de viewport_rect: ({mx},{my}) vs {:?}",
                    cage.viewport_rect
                );
            }
        }
    }

    /// A zero-delta probe forces a new attempt even on a confirmed HUD.
    #[test]
    fn adversarial_v380_test_3_direct_sculpt_retries_zero_probe_without_destructive_setup() {
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage.clone());
        let base_frame = render_silhouette_frame(12, false, 0.85);
        let sculpted_frame = render_silhouette_frame(0, false, 1.0);

        // Attempt 1 probe: identical frames (`pixel_delta == 0` -> forces retry of Sculpt Mode!)
        // Attempt 2 probe: real deformation (`pixel_delta > 0` -> verified & undoes probe stroke!)
        let capturer = SequenceCapturer::new(vec![
            base_frame.clone(),     // attempt 1 probe_before
            base_frame.clone(),     // attempt 1 probe_after (delta == 0 -> retry!)
            base_frame.clone(),     // attempt 2 probe_before
            sculpted_frame.clone(), // attempt 2 probe_after (delta > 0 -> verified!)
        ])
        .with_hud_texts(vec![LOW_395]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let hands = MotorHands::new(&backend, &ks).with_pacing(6, 0);
        let cfg = MotorPracticeConfig {
            lab_root: unique_motor_lab_dir("ui_380").join("knowledge_lab"),
            max_setup_retries: 2,
            stroke_steps: 6,
            step_delay_ms: 0,
            ..MotorPracticeConfig::default()
        };

        let setup_rep = adapter
            .setup_sculpt_workspace(&cage, &hands, &cfg, None)
            .unwrap();
        assert!(setup_rep.verified);
        assert_eq!(setup_rep.attempts, 2);
        assert!(setup_rep.probe_pixel_delta >= cfg.min_pixel_delta);
        assert!(setup_rep.remesh_requested);
        assert!(!setup_rep.symmetry_x_requested);
        assert_eq!(
            setup_rep.strategies_attempted,
            vec![WorkspaceSetupStrategy::AlreadySculptMode]
        );
        let evs = backend.events();
        assert!(evs.contains(&MockMotorEvent::KeyDown(MotorKey::KeyG)));
        assert!(!evs.contains(&MockMotorEvent::KeyDown(MotorKey::KeyX)));
        assert!(!evs.contains(&MockMotorEvent::KeyDown(MotorKey::F3)));
        assert!(backend.typed_string().is_empty());
        // Probe stroke on attempt 2 must be undone cleanly via Ctrl+Z exactly once
        assert_eq!(backend.undo_count(), 1);
    }

    /// Core.3.8.0-lab Adversarial Test 5 (Kill-Switch durante `setup_sculpt_workspace` y `sculpt_stroke`):
    /// Interrupting mid-setup (during `F3` typing AND during modifier hotkey) AND mid-stroke (`Ctrl+LMB`)
    /// MUST abort immediately with ZERO stuck keys/buttons and clean `Escape` closing the `F3` modal!
    #[test]
    fn adversarial_v380_test_5_kill_switch_mid_setup_and_mid_stroke_releases_all_inputs() {
        let cage = make_test_cage();

        // 5A. Interrupt mid-`setup_sculpt_workspace` while typing inside `F3` Operator Search
        let ctrl_c_setup = Arc::new(AtomicBool::new(false));
        let ks_setup = TripleKillSwitch::new(Arc::clone(&ctrl_c_setup));
        let mut backend_setup = MockMotorBackend::with_cage(cage.clone());
        let flag_ref = Arc::clone(&ctrl_c_setup);
        backend_setup.kill_on_char_index = Some((
            4,
            Arc::new(move |_| {
                flag_ref.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        ));
        // F3 remains a separately tested low-level helper, not a navigation action.
        let hands_setup = MotorHands::new(&backend_setup, &ks_setup).with_pacing(6, 0);
        let err_setup = hands_setup
            .invoke_sculpt_f3_operator(&cage, "UV Sphere")
            .unwrap_err();
        assert!(matches!(
            err_setup,
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::CtrlC
            }
        ));
        let evs_setup = backend_setup.events();
        // ModalEscapeGuard MUST have emitted Escape to close the F3 dialog cleanly
        let esc_down = evs_setup
            .iter()
            .filter(|e| **e == MockMotorEvent::KeyDown(MotorKey::Escape))
            .count();
        let esc_up = evs_setup
            .iter()
            .filter(|e| **e == MockMotorEvent::KeyUp(MotorKey::Escape))
            .count();
        assert!(
            esc_down >= 1 && esc_down == esc_up,
            "Escape no equilibrado tras abortar F3: {evs_setup:?}"
        );
        // Every KeyDown / MouseDown MUST have matching KeyUp / MouseUp (zero stuck inputs!)
        let kd = evs_setup
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyDown(_)))
            .count();
        let ku = evs_setup
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyUp(_)))
            .count();
        let md = evs_setup
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseDown(_)))
            .count();
        let mu = evs_setup
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseUp(_)))
            .count();
        assert_eq!(kd, ku, "Teclas colgadas al abortar setup_sculpt_workspace");
        assert_eq!(md, mu, "Botones colgados al abortar setup_sculpt_workspace");

        // 5B. Interrupt mid-`sculpt_stroke` with `carve = true` (`Ctrl+LMB`) via user manual interference
        let ks_stroke = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let mut backend_stroke = MockMotorBackend::with_cage(cage.clone());
        backend_stroke.kill_on_move_index = Some((
            3,
            Arc::new(|b: &MockMotorBackend| {
                let (x, y) = *b.cursor.lock().unwrap();
                *b.cursor.lock().unwrap() = (x + 220, y - 140);
            }),
        ));
        let hands_stroke = MotorHands::new(&backend_stroke, &ks_stroke).with_pacing(12, 0);
        let err_stroke = hands_stroke
            .sculpt_stroke(&cage, (0.3, 0.4), (0.5, 0.5), (0.7, 0.6), true)
            .unwrap_err();
        assert!(matches!(
            err_stroke,
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::UserInterference { .. }
            }
        ));
        let evs_stroke = backend_stroke.events();
        let kd2 = evs_stroke
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyDown(_)))
            .count();
        let ku2 = evs_stroke
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyUp(_)))
            .count();
        let md2 = evs_stroke
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseDown(_)))
            .count();
        let mu2 = evs_stroke
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseUp(_)))
            .count();
        assert_eq!(kd2, ku2, "Teclas colgadas al abortar sculpt_stroke");
        assert_eq!(md2, mu2, "Botones colgados al abortar sculpt_stroke");
        assert_eq!(
            evs_stroke[evs_stroke.len() - 2],
            MockMotorEvent::MouseUp(MotorButton::Left)
        );
        assert_eq!(
            evs_stroke[evs_stroke.len() - 1],
            MockMotorEvent::KeyUp(MotorKey::Ctrl)
        );
    }

    /// Core.3.8.1-lab Adversarial Test 1 (Unicode `type_text` + limpieza F3):
    /// Verifies `invoke_f3_operator("UV Sphere")` waits 300ms after F3, clears stale search with
    /// `Ctrl+A` + `Backspace` + 100ms, emits exact UTF-16 Unicode events (20ms/char, zero VkKeyScanW),
    /// waits 250ms, and sends `Enter`.
    #[test]
    fn adversarial_v381_test_1_unicode_type_text_clears_f3_with_ctrl_a_backspace_and_delays() {
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage.clone());
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let hands = MotorHands::new(&backend, &ks).with_pacing(6, 0);

        hands.invoke_f3_operator(&cage, "UV Sphere").unwrap();

        let evs = backend.events();
        let sleeps = backend.sleeps();

        // Exact Unicode characters emitted (100% locale-immune)
        assert_eq!(backend.typed_string(), "UV Sphere");

        // Strict sequence: F3 -> Ctrl+A -> Backspace -> TypedChar('U') ... -> Enter
        let idx_f3 = evs
            .iter()
            .position(|e| *e == MockMotorEvent::KeyDown(MotorKey::F3))
            .expect("Debe enviar F3");
        let idx_ctrl_a = evs
            .windows(2)
            .position(|w| {
                w[0] == MockMotorEvent::KeyDown(MotorKey::Ctrl)
                    && w[1] == MockMotorEvent::KeyDown(MotorKey::KeyA)
            })
            .expect("Debe limpiar busqueda previa con Ctrl+A");
        let idx_bs = evs
            .iter()
            .position(|e| *e == MockMotorEvent::KeyDown(MotorKey::Backspace))
            .expect("Debe borrar seleccion con Backspace");
        let idx_first_char = evs
            .iter()
            .position(|e| *e == MockMotorEvent::TypedChar('U'))
            .expect("Debe emitir Unicode 'U'");
        let idx_enter = evs
            .iter()
            .position(|e| *e == MockMotorEvent::KeyDown(MotorKey::Enter))
            .expect("Debe confirmar con Enter");

        assert!(
            idx_f3 < idx_ctrl_a
                && idx_ctrl_a < idx_bs
                && idx_bs < idx_first_char
                && idx_first_char < idx_enter
        );
        // Verify required settle delays (300ms after F3, 100ms after Backspace, 20ms per char, 250ms before Enter)
        assert!(
            sleeps.contains(&300),
            "Debe esperar 300ms tras F3: {sleeps:?}"
        );
        assert!(
            sleeps.contains(&100),
            "Debe esperar 100ms tras Ctrl+A+Backspace: {sleeps:?}"
        );
        assert!(
            sleeps.contains(&250),
            "Debe esperar 250ms tras escribir antes de Enter: {sleeps:?}"
        );
        assert!(
            sleeps.iter().filter(|&&d| d == 20).count() >= "UV Sphere".len(),
            "Debe pausar 20ms por caracter Unicode: {sleeps:?}"
        );
    }

    /// Core.3.8.1-lab Adversarial Test 2 (Anti-Armature):
    /// Verifies `setup_sculpt_workspace` NEVER emits `"Add "` or `"Armature"` in F3, requests `"UV Sphere"`
    /// explicitly, and `invoke_sculpt_f3_operator` actively blocks `"Add UV Sphere"` / `"Add Armature"`.
    #[test]
    fn adversarial_v381_test_2_setup_sculpt_workspace_anti_armature_never_sends_add_or_armature() {
        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage.clone());
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let hands = MotorHands::new(&backend, &ks).with_pacing(6, 0);

        // Guardrail MUST reject generic `"Add ..."` and `"Armature"` directly!
        assert!(hands
            .invoke_sculpt_f3_operator(&cage, "Add UV Sphere")
            .is_err());
        assert!(hands
            .invoke_sculpt_f3_operator(&cage, "Add Armature")
            .is_err());
        assert!(hands.invoke_sculpt_f3_operator(&cage, "Armature").is_err());
        assert!(backend.events().is_empty());

        let base_frame = render_silhouette_frame(10, false, 0.85);
        let sculpted_frame = render_silhouette_frame(0, false, 1.0);
        // Keep observing the mode until navigation succeeds without typing commands.
        let capturer =
            SequenceCapturer::new(vec![base_frame, sculpted_frame]).with_hud_texts(vec![
                "Object Mode",
                "Object Mode",
                "Object Mode",
                "Sculpt Mode | Sphere",
            ]);
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let cfg = MotorPracticeConfig {
            lab_root: unique_motor_lab_dir("ui_381").join("knowledge_lab"),
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            ..MotorPracticeConfig::default()
        };

        let rep = adapter
            .setup_sculpt_workspace(&cage, &hands, &cfg, None)
            .unwrap();
        assert!(rep.verified);
        let typed = backend.typed_string();
        let lower = typed.to_ascii_lowercase();
        assert!(typed.is_empty(), "El navegador no debe escribir órdenes F3");
        assert!(
            !lower.contains("add "),
            "PROHIBIDO buscar 'Add ' en F3: '{typed}'"
        );
        assert!(
            !lower.contains("armature"),
            "PROHIBIDO mencionar Armature en F3: '{typed}'"
        );
        // Workspace tab `"Sculpting"` alone must NEVER falsely confirm Sculpt Mode!
        assert_eq!(
            classify_mode_from_hud_text("Layout Modeling Sculpting UV Editing"),
            DetectedBlenderMode::Unknown
        );
        assert_eq!(
            classify_mode_from_hud_text("Sculpting | Object Mode"),
            DetectedBlenderMode::ObjectMode
        );
        assert_eq!(
            classify_mode_from_hud_text("Sculpt Mode | Sphere"),
            DetectedBlenderMode::SculptMode
        );
    }

    /// Core.3.8.1-lab Adversarial Test 3 (Bloqueo obligatorio por Object Mode / Armature / delta 0%):
    /// When HUD stays in `Object Mode` / `Armature` OR the Grab probe produces `delta_px == 0.0%`
    /// (or noisy `0.02% < 0.15%`), `run_practice_session` MUST retry and abort with `SculptModeNotConfirmed`,
    /// executing **0 cycles** of `[3/3]` and persisting 0 records!
    #[test]
    fn adversarial_v381_test_3_object_mode_or_zero_probe_aborts_with_sculpt_mode_not_confirmed_and_zero_cycles(
    ) {
        let dir = unique_motor_lab_dir("v381_object_mode_gate");
        let lab_root = dir.join("knowledge_lab");
        let base_frame = render_silhouette_frame(0, false, 1.0);

        // 3A. HUD reports `Object Mode | Armature.004` across all attempts -> aborts with SculptModeNotConfirmed!
        let cage_a = make_test_cage();
        let backend_a = MockMotorBackend::with_cage(cage_a);
        let capturer_a = SequenceCapturer::new(vec![base_frame.clone(), base_frame.clone()])
            .with_hud_texts(vec![
                "Object Mode | Armature.004",
                "Object Mode | Armature.004",
                "Object Mode | Armature.004",
            ]);
        let ks_a = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter_a = MotorAdapter3D::new(&backend_a, &capturer_a, &ks_a);
        let cfg_a = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 20,
            seed: 42,
            lab_root: lab_root.clone(),
            node_id: "pc_gate_obj".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: true,
            max_setup_retries: 2,
            ..MotorPracticeConfig::default()
        };
        let err_a = adapter_a.run_practice_session(&cfg_a, None).unwrap_err();
        match err_a {
            MotorError::SculptModeNotConfirmed {
                observed,
                probe_pixel_delta,
            } => {
                assert!(
                    observed.to_ascii_lowercase().contains("armature")
                        || observed.to_ascii_lowercase().contains("object"),
                    "Debe reportar lo visto en pantalla: '{observed}'"
                );
                assert_eq!(probe_pixel_delta, 0.0);
            }
            other => panic!("Debio abortar con SculptModeNotConfirmed, obtuvo: {other:?}"),
        }
        // ZERO cycles of `[3/3]` ran -> shard MUST NOT even be created!
        assert!(!lab_root
            .join("shards")
            .join("motor3d_pc_gate_obj.jsonl")
            .exists());

        // 3B. Even if HUD confirms Sculpt Mode, Grab probe returning `pixel_delta == 0.0%` MUST abort with SculptModeNotConfirmed!
        let cage_b = make_test_cage();
        let backend_b = MockMotorBackend::with_cage(cage_b);
        let capturer_b = SequenceCapturer::new(vec![
            base_frame.clone(),
            base_frame.clone(),
            base_frame.clone(),
            base_frame.clone(),
            base_frame.clone(),
            base_frame,
        ])
        .with_hud_texts(vec!["Sculpt Mode"]);
        let ks_b = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter_b = MotorAdapter3D::new(&backend_b, &capturer_b, &ks_b);
        let cfg_b = MotorPracticeConfig {
            node_id: "pc_gate_zero".to_string(),
            ..cfg_a
        };
        let err_b = adapter_b.run_practice_session(&cfg_b, None).unwrap_err();
        assert!(
            matches!(
                err_b,
                MotorError::SculptModeNotConfirmed { probe_pixel_delta, .. } if probe_pixel_delta == 0.0
            ),
            "Delta 0% en prueba Grab debe abortar con SculptModeNotConfirmed: {err_b:?}"
        );
        assert!(!lab_root
            .join("shards")
            .join("motor3d_pc_gate_zero.jsonl")
            .exists());

        let _ = fs::remove_dir_all(&dir);
    }

    /// Core.3.8.1-lab Adversarial Test 4 (Setup verificado -> avanza a `[3/3]` y acepta trazos):
    /// Positive Sculpt Mode HUD + Grab probe `delta_px >= 0.15%` -> advances cleanly to `[3/3]`
    /// and persists strictly the verified strokes in `knowledge_lab/shards/`.
    #[test]
    fn adversarial_v381_test_4_verified_sculpt_mode_advances_to_live_sculpting_and_accepts_strokes()
    {
        let dir = unique_motor_lab_dir("v381_setup_ok");
        let lab_root = dir.join("knowledge_lab");

        let low = render_silhouette_frame(16, true, 0.58);
        let mid = render_silhouette_frame(6, false, 0.85);
        let high = render_silhouette_frame(0, false, 1.0);

        let cage = make_test_cage();
        let backend = MockMotorBackend::with_cage(cage);
        // [setup probe_before, setup probe_after, cycle1 before, cycle1 after, cycle2 before, cycle2 after]
        let capturer = SequenceCapturer::new(vec![
            low.clone(),
            mid.clone(),
            low.clone(),
            mid.clone(),
            mid.clone(),
            high,
        ])
        .with_hud_texts(vec!["Sculpt Mode | Sphere"]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 2,
            seed: 42,
            lab_root,
            node_id: "pc_v381_ok".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: true,
            max_setup_retries: 2,
            ..MotorPracticeConfig::default()
        };

        let report = adapter.run_practice_session(&cfg, None).unwrap();
        let setup = report
            .workspace_setup
            .as_ref()
            .expect("Debe reportar setup");
        assert!(setup.verified);
        assert_eq!(setup.detected_mode, DetectedBlenderMode::SculptMode);
        assert!(setup.probe_pixel_delta >= MIN_VIEWPORT_PIXEL_DELTA);
        assert_eq!(report.cycles_attempted, 2);
        assert_eq!(report.accepted_strokes, 2);
        assert_eq!(
            load_verified_motor_records(&report.shard_path)
                .unwrap()
                .len(),
            2
        );

        let _ = fs::remove_dir_all(&dir);
    }

    /// Core.3.8.1-lab Adversarial Test 5 (Aislamiento `lab` + Kill-Switch):
    /// Confirms zero production writes and balanced input on cancellation
    /// while positioning the cursor to navigate the observed workspace.
    #[test]
    fn adversarial_v381_test_5_lab_isolation_and_kill_switch_releases_all_inputs_on_abort() {
        let dir = unique_motor_lab_dir("v381_iso_ks");
        let prod_knowledge = dir.join("knowledge");
        let lab_root = dir.join("knowledge_lab");
        fs::create_dir_all(&prod_knowledge).unwrap();
        let prod_sentinel = prod_knowledge.join("causal_graph.jsonl");
        fs::write(&prod_sentinel, b"{\"prod\":true}\n").unwrap();
        let prod_before = fs::read(&prod_sentinel).unwrap();

        let cage = make_test_cage();
        let ctrl_c = Arc::new(AtomicBool::new(false));
        let ks = TripleKillSwitch::new(Arc::clone(&ctrl_c));
        let mut backend = MockMotorBackend::with_cage(cage);
        let flag_ref = Arc::clone(&ctrl_c);
        // Trigger Ctrl+C while positioning the mouse to navigate.
        backend.kill_on_move_index = Some((
            1,
            Arc::new(move |_| {
                flag_ref.store(true, std::sync::atomic::Ordering::SeqCst);
            }),
        ));
        let capturer = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Object Mode"]);
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 5,
            seed: 42,
            lab_root: lab_root.clone(),
            node_id: "pc_v381_ks".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: true,
            ..MotorPracticeConfig::default()
        };

        let report = adapter.run_practice_session(&cfg, None).unwrap();
        assert_eq!(report.aborted_reason, Some(KillSwitchReason::CtrlC));
        assert_eq!(report.cycles_attempted, 0);

        // Zero stuck keys/buttons!
        let evs = backend.events();
        let kd = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyDown(_)))
            .count();
        let ku = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyUp(_)))
            .count();
        let md = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseDown(_)))
            .count();
        let mu = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseUp(_)))
            .count();
        assert_eq!(kd, ku, "Teclas colgadas al abortar en v3.8.1");
        assert_eq!(md, mu, "Botones colgados al abortar en v3.8.1");

        // Zero writes to production `knowledge/`!
        assert_eq!(fs::read(&prod_sentinel).unwrap(), prod_before);
        // Hostile lab_root pointing at `knowledge/` MUST be blocked with LabIsolationViolation!
        let hostile = MotorPracticeConfig {
            lab_root: prod_knowledge,
            ..cfg
        };
        let ks2 = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter2 = MotorAdapter3D::new(&backend, &capturer, &ks2);
        assert!(matches!(
            adapter2.run_practice_session(&hostile, None),
            Err(MotorError::LabIsolationViolation(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    /// The unsaved window must be navigated without a scene reset or blind clicks.
    #[test]
    fn adversarial_v382_test_1_unsaved_window_navigates_inside_full_app_rect() {
        let unsaved_cage = WindowCage::from_client_rect(
            1001,
            "* (Unsaved) — Blender 5.3.0",
            ScreenRect {
                left: 100,
                top: 80,
                right: 1700,
                bottom: 980,
            },
            CageMargins::default(),
        )
        .unwrap();
        assert!(is_unsaved_blender_window(&unsaved_cage.window_title));

        let backend = MockMotorBackend::with_cage(unsaved_cage.clone());
        let before_probe = render_silhouette_frame(14, false, 0.80);
        let after_probe = render_silhouette_frame(0, false, 1.0);
        // Observe Object Mode, act on the label, then independently verify the Sculpt HUD.
        let capturer = SequenceCapturer::new(vec![before_probe, after_probe])
            .with_hud_texts(vec!["ObjectModeView", "SculptModevView | DrawSize"]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let hands = MotorHands::new(&backend, &ks).with_pacing(6, 0);
        let cfg = MotorPracticeConfig {
            lab_root: unique_motor_lab_dir("ui_382a").join("knowledge_lab"),
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            ..MotorPracticeConfig::default()
        };

        let rep = adapter
            .setup_sculpt_workspace(&unsaved_cage, &hands, &cfg, None)
            .unwrap();
        assert!(rep.verified);
        assert_eq!(rep.attempts, 1);
        assert_eq!(rep.detected_mode, DetectedBlenderMode::SculptMode);
        assert_eq!(
            rep.strategies_attempted,
            vec![WorkspaceSetupStrategy::GraphNavigation]
        );
        let evs = backend.events();
        let (x, y) = unsaved_cage.app_norm_to_screen(0.12, 0.14);
        assert!(evs.contains(&MockMotorEvent::MoveZone(CageZone::FullApp, x, y)));
        assert!(!evs.contains(&MockMotorEvent::KeyDown(MotorKey::KeyX)));
        // Every single move event MUST stay inside `full_app_rect`!
        for ev in &evs {
            if let MockMotorEvent::Move(mx, my) = *ev {
                assert!(
                    unsaved_cage.contains_app_point(mx, my),
                    "Movimiento ({mx},{my}) salio de full_app_rect {:?}",
                    unsaved_cage.full_app_rect
                );
            }
        }
    }

    /// Core.3.8.2-lab Mandatory Test 2:
    /// On a user-named `.blend` window (`mi_personaje.blend`), `setup_sculpt_workspace` MUST NEVER
    /// invoke `File -> New -> Sculpting` (protecting user work!) and MUST use the `Object Mode -> Sculpt Mode`
    /// dropdown selector instead!
    #[test]
    fn adversarial_v382_test_2_named_user_blend_never_calls_file_new_and_uses_mode_dropdown() {
        let user_cage = WindowCage::from_client_rect(
            2002,
            "mi_personaje.blend — Blender 5.3.0",
            ScreenRect {
                left: 100,
                top: 80,
                right: 1700,
                bottom: 980,
            },
            CageMargins::default(),
        )
        .unwrap();
        assert!(!is_unsaved_blender_window(&user_cage.window_title));

        let backend = MockMotorBackend::with_cage(user_cage.clone());
        let before_probe = render_silhouette_frame(14, false, 0.80);
        let after_probe = render_silhouette_frame(0, false, 1.0);
        // Pre-HUD sees Object Mode -> Mode dropdown clicks OCR `Object Mode` -> post-HUD sees Sculpt Mode!
        let capturer = SequenceCapturer::new(vec![before_probe, after_probe]).with_hud_texts(vec![
            "Object Mode | MiPersonaje",
            "Sculpt Mode | MiPersonaje",
        ]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let hands = MotorHands::new(&backend, &ks).with_pacing(6, 0);
        let cfg = MotorPracticeConfig {
            lab_root: unique_motor_lab_dir("ui_382b").join("knowledge_lab"),
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            ..MotorPracticeConfig::default()
        };

        let rep = adapter
            .setup_sculpt_workspace(&user_cage, &hands, &cfg, None)
            .unwrap();
        assert!(rep.verified);
        assert_eq!(rep.detected_mode, DetectedBlenderMode::SculptMode);
        assert!(
            !rep.strategies_attempted
                .contains(&WorkspaceSetupStrategy::FileNewSculpting),
            "PROHIBIDO invocar File -> New -> Sculpting en mi_personaje.blend: {:?}",
            rep.strategies_attempted
        );
        assert!(
            rep.strategies_attempted
                .contains(&WorkspaceSetupStrategy::GraphNavigation),
            "Debe usar selector Object Mode -> Sculpt Mode en archivo del usuario: {:?}",
            rep.strategies_attempted
        );

        let file_pos = default_file_menu_pos(&user_cage);
        let sel_pos = user_cage.app_norm_to_screen(0.12, 0.14);
        let evs = backend.events();
        assert!(
            !evs.contains(&MockMotorEvent::MoveZone(
                CageZone::FullApp,
                file_pos.0,
                file_pos.1
            )),
            "PROHIBIDO hacer clic en menu File sobre mi_personaje.blend"
        );
        assert!(
            !evs.contains(&MockMotorEvent::KeyDown(MotorKey::KeyX)),
            "PROHIBIDO borrar objetos del usuario en mi_personaje.blend"
        );
        assert!(
            evs.contains(&MockMotorEvent::MoveZone(
                CageZone::FullApp,
                sel_pos.0,
                sel_pos.1
            )),
            "Debe hacer clic en selector Object Mode ({sel_pos:?})"
        );
        assert!(
            !evs.contains(&MockMotorEvent::KeyDown(MotorKey::Enter)),
            "No debe confirmar una selección a ciegas"
        );
    }

    /// When learned navigation and bounded exploration
    /// fail and HUD remains `ObjectModeView`, `run_practice_session` MUST still abort cleanly with
    /// `SculptModeNotConfirmed` and execute **0 cycles** of `[3/3]`!
    #[test]
    fn adversarial_v382_test_3_both_strategies_failing_still_aborts_with_sculpt_mode_not_confirmed_and_zero_cycles(
    ) {
        let dir = unique_motor_lab_dir("v382_both_fail");
        let lab_root = dir.join("knowledge_lab");
        let unsaved_cage = WindowCage::from_client_rect(
            3003,
            "(Unsaved) — Blender 5.3.0",
            ScreenRect {
                left: 100,
                top: 80,
                right: 1700,
                bottom: 980,
            },
            CageMargins::default(),
        )
        .unwrap();
        let backend = MockMotorBackend::with_cage(unsaved_cage);
        let static_frame = render_silhouette_frame(0, false, 1.0);
        // HUD persistently reports `ObjectModeView` even after both UI strategies + retries!
        let capturer =
            SequenceCapturer::new(vec![static_frame]).with_hud_texts(vec!["ObjectModeView"]);
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 15,
            seed: 42,
            lab_root: lab_root.clone(),
            node_id: "pc_v382_fail".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: true,
            max_setup_retries: 2,
            ..MotorPracticeConfig::default()
        };

        let err = adapter.run_practice_session(&cfg, None).unwrap_err();
        match err {
            MotorError::SculptModeNotConfirmed {
                observed,
                probe_pixel_delta,
            } => {
                assert!(
                    observed.to_ascii_lowercase().contains("object"),
                    "Debe reportar Object Mode en pantalla: '{observed}'"
                );
                assert_eq!(probe_pixel_delta, 0.0);
            }
            other => panic!("Debio abortar con SculptModeNotConfirmed, obtuvo: {other:?}"),
        }
        // Strictly ZERO cycles of `[3/3]` executed -> no shard created!
        assert!(!lab_root
            .join("shards")
            .join("motor3d_pc_v382_fail.jsonl")
            .exists());

        let _ = fs::remove_dir_all(&dir);
    }

    /// Core.3.8.2-lab Mandatory Test 4:
    /// Confirms strict `knowledge_lab/` isolation (0 writes in `knowledge/`) AND immediate balanced
    /// key/button release when the corner stop fires during workspace navigation.
    #[test]
    fn adversarial_v382_test_4_lab_isolation_and_kill_switch_during_menu_navigation_releases_all_inputs(
    ) {
        let dir = unique_motor_lab_dir("v382_iso_menu_ks");
        let prod_dir = dir.join("knowledge");
        let lab_root = dir.join("knowledge_lab");
        fs::create_dir_all(&prod_dir).unwrap();
        let prod_file = prod_dir.join("causal_graph.jsonl");
        fs::write(&prod_file, b"{\"prod_guard\":true}\n").unwrap();
        let prod_before = fs::read(&prod_file).unwrap();

        let unsaved_cage = WindowCage::from_client_rect(
            4004,
            "* (Unsaved) — Blender 5.3.0",
            ScreenRect {
                left: 100,
                top: 80,
                right: 1700,
                bottom: 980,
            },
            CageMargins::default(),
        )
        .unwrap();
        let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let mut backend = MockMotorBackend::with_cage(unsaved_cage);
        // Trigger corner escape on Move #3 during recovery.
        backend.kill_on_move_index = Some((
            3,
            Arc::new(|b: &MockMotorBackend| {
                *b.cursor.lock().unwrap() = (2, 2);
            }),
        ));
        let capturer = SequenceCapturer::new(vec![]).with_hud_texts(vec!["ObjectModeView"]);
        let adapter = MotorAdapter3D::new(&backend, &capturer, &ks);
        let cfg = MotorPracticeConfig {
            goal: "busto anime".to_string(),
            cycles: 6,
            seed: 42,
            lab_root: lab_root.clone(),
            node_id: "pc_v382_ks".to_string(),
            countdown_secs: 0,
            live_panel: false,
            stroke_steps: 6,
            step_delay_ms: 0,
            auto_setup_workspace: true,
            ..MotorPracticeConfig::default()
        };

        let report = adapter.run_practice_session(&cfg, None).unwrap();
        assert!(matches!(
            report.aborted_reason,
            Some(KillSwitchReason::CornerEscape { .. })
        ));
        assert_eq!(report.cycles_attempted, 0);

        // ZERO stuck keys or mouse buttons!
        let evs = backend.events();
        let kd = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyDown(_)))
            .count();
        let ku = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::KeyUp(_)))
            .count();
        let md = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseDown(_)))
            .count();
        let mu = evs
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseUp(_)))
            .count();
        assert_eq!(kd, ku, "Teclas colgadas tras kill-switch en menu UI");
        assert_eq!(md, mu, "Botones colgados tras kill-switch en menu UI");

        // ZERO writes in production `knowledge/` + hostile lab_root blocked!
        assert_eq!(fs::read(&prod_file).unwrap(), prod_before);
        let hostile = MotorPracticeConfig {
            lab_root: prod_dir,
            ..cfg
        };
        let ks_clean = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let adapter_hostile = MotorAdapter3D::new(&backend, &capturer, &ks_clean);
        assert!(matches!(
            adapter_hostile.run_practice_session(&hostile, None),
            Err(MotorError::LabIsolationViolation(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
    include!("ui_tests.rs");
    include!("probe_tests.rs");
    include!("roi_tests.rs");
    include!("symmetry_tests.rs");
    include!("guided_tests.rs");
    include!("practice395_tests.rs");
    include!("guards396_tests.rs");
    include!("practice396_tests.rs");
    include!("practice397_tests.rs");
}

/// Dynamic viewport capturer that responds according to the active brush key
/// observed on `MockMotorBackend` (used to verify end-to-end session behavior
/// for `Grab` recovery and global `Draw` disabling across multiple views).
struct BrushAwareCapturer396<'a> {
    backend: &'a MockMotorBackend,
    probe_before: RgbImage,
    probe_after: RgbImage,
    base_mesh: RgbImage,
    regressed_mesh: RgbImage,
    hud: &'static str,
    calls: Mutex<usize>,
    after_is_next: Mutex<bool>,
}

impl<'a> BrushAwareCapturer396<'a> {
    fn new(
        backend: &'a MockMotorBackend,
        base_mesh: RgbImage,
        regressed_mesh: RgbImage,
        hud: &'static str,
    ) -> Self {
        Self {
            backend,
            probe_before: shifted_mesh393(0),
            probe_after: shifted_mesh393(16),
            base_mesh,
            regressed_mesh,
            hud,
            calls: Mutex::new(0),
            after_is_next: Mutex::new(false),
        }
    }

    fn active_brush_key(&self) -> Option<MotorKey> {
        self.backend.events().into_iter().rev().find_map(|ev| match ev {
            MockMotorEvent::KeyDown(k @ (MotorKey::KeyG | MotorKey::KeyV | MotorKey::KeyC)) => {
                Some(k)
            }
            _ => None,
        })
    }
}

impl ViewportCapturer for BrushAwareCapturer396<'_> {
    fn capture_viewport(&self, _cage: &WindowCage) -> Result<RgbImage, MotorError> {
        let mut idx = self.calls.lock().expect("capture calls");
        let call = *idx;
        *idx += 1;
        drop(idx);

        // First two captures belong to the mandatory setup Grab probe.
        if call == 0 {
            return Ok(self.probe_before.clone());
        }
        if call == 1 {
            return Ok(self.probe_after.clone());
        }

        let mut after_flag = self.after_is_next.lock().expect("after flag");
        let is_after = *after_flag;
        *after_flag = !is_after;
        drop(after_flag);

        if !is_after {
            return Ok(self.base_mesh.clone());
        }
        // `Draw` (`KeyV`) returns an unchanged frame -> `SIN EVIDENCIA` (`roi_delta == 0`).
        // `Grab` / `Clay` return a regressed shaded mesh -> measurable `roi_delta`, `UNDO`.
        if self.active_brush_key() == Some(MotorKey::KeyV) {
            Ok(self.base_mesh.clone())
        } else {
            Ok(self.regressed_mesh.clone())
        }
    }

    fn inspect_mode_hud_override(&self) -> Option<String> {
        Some(self.hud.to_owned())
    }
}

/// Core.3.9.6-lab Mandatory Test 2 (Piso de radio del pincel + recuperación `]` x2):
/// 1. Across 10 consecutive failures in fine mode (`iou >= 0.86`), `brush_radius_level`
///    NEVER drops below `-2` and stops emitting `[` (`LeftBracket`) once at `-2`.
/// 2. While `iou < 0.86`, `brush_radius_level` stays strictly inside `-1..=+1`.
/// 3. Upon 2 consecutive `Grab` strokes with `roi_delta_px < 0.15%`, emits real
///    `[RightBracket, RightBracket]` (`]` x2) recovery keys and holds the recovered
///    level without collapsing back to `-2` if the following stroke is still weak.
#[test]
fn adversarial_v396_test_2_radius_floor_and_grab_recovery() -> Result<(), Box<dyn std::error::Error>>
{
    use MockMotorEvent::*;
    use MotorKey::*;

    // Part A: 10 consecutive failures at `iou >= 0.86` across both Front & Profile ->
    // floor `-2` is never breached and `[` is never emitted again once at `-2`.
    let root = unique_motor_lab_dir("radius396");
    let (mut cfg, _) = refine_frames395(&root)?;
    cfg.profile_reference = cfg.reference.clone();
    cfg.cycles = 10;
    let base = sphere394(250, 116, 85);
    let mut shaded = base.clone();
    for pixel in shaded.pixels_mut() {
        if pixel[0] == 192 {
            *pixel = Rgb([152; 3]);
        }
    }
    let mut regressed_frames = vec![shifted_mesh393(0), shifted_mesh393(16)];
    for _ in 0..cfg.cycles {
        regressed_frames.extend([base.clone(), shaded.clone()]);
    }
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture =
        SequenceCapturer::new(regressed_frames).with_hud_texts(vec![DENSE_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert_eq!(report.cycles_attempted, 10);
    assert_eq!(report.accepted_strokes, 0);
    for entry in &report.cycle_logs {
        assert!(
            entry.brush_radius_level >= -2,
            "Ciclo {} violó el piso -2: nivel={}",
            entry.cycle,
            entry.brush_radius_level
        );
        assert!(
            entry.brush_radius_level <= 2,
            "Ciclo {} excedió el techo +2: nivel={}",
            entry.cycle,
            entry.brush_radius_level
        );
    }
    let left_brackets = backend
        .events()
        .into_iter()
        .filter(|e| *e == KeyDown(LeftBracket))
        .count();
    assert_eq!(
        left_brackets, 2,
        "Tras bajar 0 -> -2, jamás debe volver a emitir `[` en 10 fallos seguidos (emitió {left_brackets})"
    );

    // Part B: 2 consecutive `Grab` strokes with `roi_delta < 0.15%` -> emits real `]` x2 recovery!
    let mut weak_cfg = ui_config(&root);
    weak_cfg.goal = "cabeza anime".into();
    weak_cfg.cycles = 4;
    weak_cfg.reference = cfg.reference.clone();
    // Static identical frames yield `roi_delta_px == 0.0% (< 0.15%)` on every cycle.
    let weak_backend = MockMotorBackend::with_cage(make_test_cage());
    let weak_capture =
        SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(16), base.clone()])
            .with_hud_texts(vec![DENSE_395]);
    let weak_stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let weak_report = MotorAdapter3D::new(&weak_backend, &weak_capture, &weak_stop)
        .run_practice_session(&weak_cfg, None)?;
    assert_eq!(weak_report.cycles_attempted, 4);
    // Cycle 1 & 2 run at `-2` with `roi_delta == 0.0%`, triggering `]` x2 -> `0`.
    // Cycle 3 & 4 hold `0` (must NOT plunge back to `-2`!) and trigger `]` x2 -> `+2`.
    assert_eq!(weak_report.cycle_logs[0].brush_radius_level, -2);
    assert_eq!(weak_report.cycle_logs[1].brush_radius_level, -2);
    assert_eq!(weak_report.cycle_logs[2].brush_radius_level, 0);
    assert_eq!(weak_report.cycle_logs[3].brush_radius_level, 0);

    let weak_keys: Vec<_> = weak_backend
        .events()
        .into_iter()
        .filter_map(|e| match e {
            KeyDown(k @ (LeftBracket | RightBracket)) => Some(k),
            _ => None,
        })
        .collect();
    // Setup `enlarge_brush` emits 5 RightBrackets; after that we expect `[` x2 (to -2),
    // then `]` x2 recovery after cycle 2 (to 0), then `]` x2 recovery after cycle 4 (to +2)
    // with ZERO extra `[` oscillation in between!
    assert_eq!(
        &weak_keys[..5],
        &[
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket
        ]
    );
    assert_eq!(
        &weak_keys[5..],
        &[
            LeftBracket,
            LeftBracket,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket
        ]
    );

    // Part C: While `iou < 0.86`, `brush_radius_level` remains bounded in `-1..=+1` across 10 failures.
    let mut mid_guide = planner::Guidance::new("cabeza y mandíbula anime");
    mid_guide.observe(0.81, 500, 240);
    let front_sil = Silhouette::from_viewport(&base).ok_or("sphere")?;
    let front_target = Silhouette::canonical("cabeza y mandíbula anime", ViewportAngle::Front);
    let plans = planner::corrections(&front_sil, &front_target, ViewportAngle::Front, 42);
    for _ in 0..10 {
        let p = mid_guide
            .choose(&plans, ViewportAngle::Front, SculptBrush::Grab, None)
            .ok_or("plan")?;
        assert!(
            (-1..=1).contains(&p.radius_steps),
            "Con iou < 0.86 el radio debe quedarse en -1..=+1, obtuvo {}",
            p.radius_steps
        );
        mid_guide.update(ViewportAngle::Front, p, false, None, false, 0.004);
        assert!((-1..=1).contains(&mid_guide.radius_level()));
    }

    fs::remove_dir_all(root)?;
    Ok(())
}

/// Core.3.9.6-lab Mandatory Test 3 (Deshabilitación global de `Draw` en la sesión):
/// 1. `Draw` failing with `SIN EVIDENCIA` in `Profile`, then `Front`, then `Top`
///    (3 distinct views, with `Grab` running/succeeding in between) reaches global
///    count 3 and permanently disables `Draw` for the rest of the session.
/// 2. A valid `roi_delta` (`no_evidence == false`) resets `Draw`'s streak to 0.
/// 3. End-to-end 24-cycle practice session where `Draw` always returns `SIN EVIDENCIA`
///    uses `Draw` at most 3 times (NEVER 20 times) and concentrates remaining cycles on `Grab`.
#[test]
fn adversarial_v396_test_3_draw_globally_disabled_across_views(
) -> Result<(), Box<dyn std::error::Error>> {
    use SculptBrush::{Draw, Grab};
    use ViewportAngle::{Front, Profile, Top};

    let sphere = sphere394(250, 116, 85);
    let current = Silhouette::from_viewport(&sphere).ok_or("sphere")?;
    let plans_for = |view| {
        let target = Silhouette::canonical("cabeza y mandíbula anime", view);
        planner::corrections(&current, &target, view, 42)
    };
    let profile_plans = plans_for(Profile);
    let front_plans = plans_for(Front);
    let top_plans = plans_for(Top);

    // Part A: Exact 3-view sequence `Profile -> Front -> Top` with `Grab` activity in between.
    let mut guide = planner::Guidance::new("cabeza y mandíbula anime");
    guide.observe(0.81, 500, 240);

    // 1st `Draw` miss in `Profile`
    let d1 = guide
        .choose(&profile_plans, Profile, Draw, None)
        .ok_or("draw profile")?;
    let fb1 = guide.update(Profile, d1, false, None, true, 0.0);
    assert!(!fb1.disabled);
    assert!(guide.enabled(Draw));

    // Interleaved `Grab` success in `Front` MUST NOT reset `Draw`'s global streak!
    let g1 = guide
        .choose(&front_plans, Front, Grab, None)
        .ok_or("grab front")?;
    guide.update(Front, g1, true, None, false, 0.012);
    assert!(guide.enabled(Draw));

    // 2nd `Draw` miss in `Front`
    let d2 = guide
        .choose(&front_plans, Front, Draw, None)
        .ok_or("draw front")?;
    let fb2 = guide.update(Front, d2, false, None, true, 0.0002);
    assert!(!fb2.disabled);
    assert!(guide.enabled(Draw));

    // 3rd `Draw` miss in `Top` -> global streak hits 3 -> permanently disabled!
    let d3 = guide
        .choose(&top_plans, Top, Draw, None)
        .ok_or("draw top")?;
    let fb3 = guide.update(Top, d3, false, None, true, 0.0);
    assert!(
        fb3.disabled,
        "El 3er SIN EVIDENCIA consecutivo de Draw en 3 vistas distintas debe deshabilitarlo"
    );
    assert!(!guide.enabled(Draw));
    assert!(guide.choose(&front_plans, Front, Draw, None).is_none());
    assert!(guide.choose(&profile_plans, Profile, Draw, None).is_none());
    assert!(guide.choose(&top_plans, Top, Draw, None).is_none());

    // Across 24 subsequent cycles (even with `Grab` failing repeatedly), `Draw` is NEVER selected again.
    for _ in 0..24 {
        let (view, brush, prev) = guide.next();
        assert_ne!(
            brush, Draw,
            "Draw no puede volver a seleccionarse una vez deshabilitado en sesión"
        );
        let view_plans = match view {
            Profile => &profile_plans,
            Top => &top_plans,
            _ => &front_plans,
        };
        if let Some(p) = guide.choose(view_plans, view, brush, prev) {
            guide.update(view, p, false, None, false, 0.005);
        } else {
            guide.skip(view);
        }
    }

    // Part B: A genuine `OK` (`score_delta >= +0.001`) on `Draw` proves usefulness
    // and resets its consecutive miss streak so a single later miss does not disable it.
    let mut reset_guide = planner::Guidance::new("cabeza y mandíbula anime");
    reset_guide.observe(0.81, 500, 240);
    for (view, vp) in [(Profile, &profile_plans), (Front, &front_plans)] {
        let p = reset_guide
            .choose(vp, view, Draw, None)
            .ok_or("draw streak")?;
        assert!(!reset_guide.update(view, p, false, None, true, 0.0).disabled);
    }
    let valid_draw = reset_guide
        .choose(&top_plans, Top, Draw, None)
        .ok_or("valid draw")?;
    assert!(
        !reset_guide
            .update(Top, valid_draw, true, None, false, 0.006)
            .disabled
    );
    assert!(reset_guide.enabled(Draw));
    // Requires 3 fresh consecutive misses after achieving a real OK.
    let fresh_front = reset_guide
        .choose(&front_plans, Front, Draw, None)
        .ok_or("fresh draw")?;
    assert!(
        !reset_guide
            .update(Front, fresh_front, false, None, true, 0.0)
            .disabled
    );
    assert!(reset_guide.enabled(Draw));

    // Part C: Full 24-cycle end-to-end `MotorAdapter3D::run_practice_session`:
    // `Grab` returns measurable regressions (`UNDO`, prompting fallback attempts to `Draw`),
    // while `Draw` always returns `SIN EVIDENCIA` (`roi_delta == 0`).
    // `Draw` MUST be capped at <= 3 cycles (never 20!) and disabled for the rest of the session.
    let root = unique_motor_lab_dir("draw_global396");
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 24;
    let mut shaded = sphere.clone();
    for pixel in shaded.pixels_mut() {
        if pixel[0] == 192 {
            *pixel = Rgb([152; 3]);
        }
    }
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture = BrushAwareCapturer396::new(&backend, sphere, shaded, DENSE_395);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert_eq!(report.cycles_attempted, 24);
    let draw_cycles: Vec<_> = report
        .cycle_logs
        .iter()
        .filter(|c| c.brush == Draw)
        .collect();
    assert_eq!(
        draw_cycles.len(),
        3,
        "Draw debe ejecutarse exactamente 3 veces antes de quedar deshabilitado globalmente (obtuvo {})",
        draw_cycles.len()
    );
    assert!(draw_cycles
        .iter()
        .all(|c| matches!(c.verdict, StrokeVerdict::NoEvidence { .. })));
    let last_draw_cycle = draw_cycles.last().map_or(0, |c| c.cycle);
    assert!(
        report
            .cycle_logs
            .iter()
            .filter(|c| c.cycle > last_draw_cycle)
            .all(|c| c.brush == Grab),
        "Tras deshabilitar Draw en el ciclo {last_draw_cycle}, el resto de ciclos deben concentrarse en Grab"
    );
    let draw_key_presses = backend
        .events()
        .into_iter()
        .filter(|e| *e == MockMotorEvent::KeyDown(MotorKey::KeyV))
        .count();
    assert_eq!(draw_key_presses, 3);

    fs::remove_dir_all(root)?;
    Ok(())
}

/// Regression: in long sessions (~30 Front cycles) a zone that fails 5+ times at
/// `iou >= 0.80` must keep proposing distinct escape strokes instead of colliding
/// with `failures == 3` in the tabu set and dead-ending into `zona: sin trazo`.
#[test]
fn regression_v396_zone_escapes_do_not_dead_end_after_five_failures(
) -> Result<(), Box<dyn std::error::Error>> {
    use SculptBrush::Grab;
    use ViewportAngle::Front;

    let sphere = sphere394(250, 116, 85);
    let current = Silhouette::from_viewport(&sphere).ok_or("sphere")?;
    let target = Silhouette::canonical("cabeza y mandíbula anime", Front);
    let plans = planner::corrections(&current, &target, Front, 42);
    let single_zone: Vec<_> = plans
        .iter()
        .copied()
        .filter(|p| p.zone == plans[0].zone)
        .take(1)
        .collect();
    assert_eq!(single_zone.len(), 1);

    let mut guide = planner::Guidance::new("cabeza y mandíbula anime");
    guide.observe(0.81, 500, 240);
    let mut seen_ends = std::collections::BTreeSet::new();
    for attempt in 0..8 {
        let p = guide
            .choose(&single_zone, Front, Grab, None)
            .ok_or_else(|| format!("La zona se quedó sin trazo en el intento {}", attempt + 1))?;
        let end_px = (
            (p.path[2].0 * 499.0).round() as i32,
            (p.path[2].1 * 239.0).round() as i32,
        );
        assert!(
            seen_ends.insert(end_px),
            "Intento {} repitió destino {end_px:?}",
            attempt + 1
        );
        guide.update(Front, p, false, None, false, 0.005);
        // Drain cooldown ticks so the same zone becomes eligible again.
        for _ in 0..3 {
            guide.skip(Front);
        }
    }
    Ok(())
}

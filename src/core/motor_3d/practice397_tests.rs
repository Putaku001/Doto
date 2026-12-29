/// Builds a synthetic frontal bust silhouette with configurable chin extension `chin_px`
/// so we can deterministically produce three distinct frontal IoUs:
/// `front_mesh397(18) > front_mesh397(10) > front_mesh397(2)`.
fn front_mesh397(chin_px: i32) -> RgbImage {
    RgbImage::from_fn(500, 240, |x, y| {
        let dx = x as i32 - 250;
        let dy = y as i32 - 110;
        let r2 = dx * dx + dy * dy;
        let in_sphere = r2 <= 74 * 74;
        let in_chin = chin_px > 0
            && dy >= 58
            && dy <= 74 + chin_px
            && dx.abs() <= ((74 + chin_px - dy) * 34 / (16 + chin_px).max(1)).max(4);
        Rgb([if in_sphere || in_chin { 192 } else { 42 }; 3])
    })
}

/// Core.3.9.7-lab Mandatory Test 1 (Invariante `before` fresco tras cambio en `perfil`):
/// Cycles 1..4 observe a higher-IoU frontal mesh, cycles 5..7 sculpt `perfil` (which
/// alters the 3D mesh's frontal silhouette to a slightly lower IoU), and cycle 8 returns
/// to `frente` with `after_frame == before_frame` (`roi_delta == 0.0%`).
/// `before_target.iou` MUST match the freshly captured altered frame (NEVER the stale
/// cached IoU from cycles 1..4!) and `delta_iou` MUST be strictly `0.0000`.
#[test]
fn adversarial_v397_test_1_fresh_before_frame_after_profile_change(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("fresh_before397");
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 8; // Front x4 -> Profile x3 -> Front x1

    let front_initial = front_mesh397(18);
    let front_after_profile = front_mesh397(6);
    let profile_before = sphere394(250, 116, 80);
    let profile_after = front_mesh397(14);

    let front_target = Silhouette::canonical(&cfg.goal, ViewportAngle::Front);
    let initial_iou = score_against_target(
        &Silhouette::from_viewport(&front_initial).ok_or("front initial")?,
        &front_target,
        ViewportAngle::Front,
    )
    .iou;
    let altered_iou = score_against_target(
        &Silhouette::from_viewport(&front_after_profile).ok_or("front altered")?,
        &front_target,
        ViewportAngle::Front,
    )
    .iou;
    assert!(
        initial_iou > altered_iou + 0.002,
        "Se requiere IoU frontal inicial ({initial_iou:.4}) > alterada ({altered_iou:.4})"
    );

    let mut frames = vec![shifted_mesh393(0), shifted_mesh393(16)];
    // Cycles 1..4 (`Front`): observe `front_initial` (no-op strokes).
    for _ in 0..4 {
        frames.extend([front_initial.clone(), front_initial.clone()]);
    }
    // Cycles 5..7 (`Profile`): mesh sculpted in profile.
    for _ in 0..3 {
        frames.extend([profile_before.clone(), profile_after.clone()]);
    }
    // Cycle 8 (`Front` after profile): fresh `before` is `front_after_profile`, `after == before`!
    frames.extend([front_after_profile.clone(), front_after_profile]);

    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture = SequenceCapturer::new(frames).with_hud_texts(vec![DENSE_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;

    assert_eq!(report.cycles_attempted, 8);
    let c1 = &report.cycle_logs[0];
    let c8 = &report.cycle_logs[7];
    assert_eq!(c1.view, ViewportAngle::Front);
    assert_eq!(c8.view, ViewportAngle::Front);

    let c1_before = c1.before_target.ok_or("c1 before")?;
    let c8_before = c8.before_target.ok_or("c8 before")?;
    let c8_after = c8.after_target.ok_or("c8 after")?;
    assert!((c1_before.iou - initial_iou).abs() < 1e-6);
    assert!(
        (c8_before.iou - altered_iou).abs() < 1e-6,
        "Ciclo 8 debe medir el before_frame fresco ({altered_iou:.4}), jamás cachear ({initial_iou:.4}); obtuvo {:.4}",
        c8_before.iou
    );
    assert_eq!(c8.delta.roi_delta_px, 0.0);
    assert_eq!(
        c8_after.iou, c8_before.iou,
        "Con after == before, delta_iou debe ser estrictamente 0.0000"
    );
    assert_eq!(c8_after.score, c8_before.score);
    assert!(matches!(
        c8.verdict,
        StrokeVerdict::NoEvidence {
            pixel_delta: 0.0,
            credited_score: 0.0,
            ..
        }
    ));
    assert!(!c8.undo_invoked);
    assert!(report.best_front_score.is_some());
    assert!(report.best_profile_score.is_some());
    assert!(report.combined_score > 0.0);

    fs::remove_dir_all(root)?;
    Ok(())
}

/// Core.3.9.7-lab Mandatory Test 2 (Trazo frontal que mejora desde la malla alterada es OK):
/// Even when the post-profile frontal mesh sits below the old pre-profile IoU, a frontal
/// stroke that genuinely improves the CURRENT mesh (`front_lower -> front_improved`)
/// MUST be ACCEPTED (`OK`, `score_delta > 0`) instead of being compared against the stale score.
#[test]
fn adversarial_v397_test_2_front_stroke_improving_from_altered_mesh_is_accepted(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("front_improve397");
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 8; // Front x4 -> Profile x3 -> Front x1

    let front_old_high = front_mesh397(24);
    let front_altered_lower = front_mesh397(4);
    let front_improved_mid = front_mesh397(14);
    let profile_frame = sphere394(250, 116, 80);

    let front_target = Silhouette::canonical(&cfg.goal, ViewportAngle::Front);
    let s_old = score_against_target(
        &Silhouette::from_viewport(&front_old_high).ok_or("old")?,
        &front_target,
        ViewportAngle::Front,
    );
    let s_lower = score_against_target(
        &Silhouette::from_viewport(&front_altered_lower).ok_or("lower")?,
        &front_target,
        ViewportAngle::Front,
    );
    let s_mid = score_against_target(
        &Silhouette::from_viewport(&front_improved_mid).ok_or("mid")?,
        &front_target,
        ViewportAngle::Front,
    );
    assert!(
        s_old.iou > s_mid.iou && s_mid.iou > s_lower.iou + 0.001,
        "Se requiere old ({:.4}) > mid ({:.4}) > lower ({:.4})",
        s_old.iou,
        s_mid.iou,
        s_lower.iou
    );

    let mut frames = vec![shifted_mesh393(0), shifted_mesh393(16)];
    for _ in 0..4 {
        frames.extend([front_old_high.clone(), front_old_high.clone()]);
    }
    for _ in 0..3 {
        frames.extend([profile_frame.clone(), profile_frame.clone()]);
    }
    // Cycle 8 (`Front`): improves from `front_altered_lower` -> `front_improved_mid` (still < `front_old_high`!).
    frames.extend([front_altered_lower, front_improved_mid]);

    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture = SequenceCapturer::new(frames).with_hud_texts(vec![DENSE_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;

    let c8 = &report.cycle_logs[7];
    assert_eq!(c8.view, ViewportAngle::Front);
    let c8_before = c8.before_target.ok_or("c8 before")?;
    let c8_after = c8.after_target.ok_or("c8 after")?;
    assert!((c8_before.iou - s_lower.iou).abs() < 1e-6);
    assert!((c8_after.iou - s_mid.iou).abs() < 1e-6);
    assert!(
        matches!(c8.verdict, StrokeVerdict::Accepted { score_delta, .. } if score_delta > 0.0),
        "El trazo frontal ({:.4} -> {:.4}) debe ser ACEPTADO contra el before fresco, obtuvo {:?}",
        c8_before.iou,
        c8_after.iou,
        c8.verdict
    );
    assert!(!c8.undo_invoked);
    assert_eq!(report.accepted_strokes, 1);

    fs::remove_dir_all(root)?;
    Ok(())
}

/// Core.3.9.7-lab Mandatory Test 3 (Evidencia real en `escala 1.00`):
/// A macro stroke (`stroke_scale = 1.00`, `iou < 0.86`) with `roi_delta = 0.22%`,
/// `Δiou = +0.0014`, `Δcontorno = +0.0045` MUST be ACCEPTED (`OK`), while `roi_delta = 0.05%`
/// remains strictly `SIN EVIDENCIA` (`credited_score = 0.0`).
#[test]
fn adversarial_v397_test_3_macro_scale_100_accepts_corroborated_contour_gain() {
    let mk_delta = |roi: f32| StrokeDelta {
        roi_delta_px: roi,
        viewport_delta_px: roi * 0.25,
    };
    let mk_score = |iou: f32, contour: f32| SilhouetteScore {
        iou,
        contour,
        symmetry: 1.0,
        score: iou + 0.001 * (contour - iou),
    };

    let before = mk_score(0.76, 0.74);
    // Exact scenario from prompt + real log cycles 29, 44, 52 in `escala 1.00`
    for (roi, d_iou, d_contour) in [
        (0.0022, 0.0014, 0.0045),
        (0.00277, 0.00223, 0.00507),
        (0.00257, 0.00067, 0.0),
        (0.00217, 0.00138, 0.00454),
    ] {
        let after = mk_score(before.iou + d_iou, before.contour + d_contour);
        let verdict = eyes::judge_guided_delta(1.00, mk_delta(roi), Some(before), Some(after));
        assert!(
            matches!(verdict, StrokeVerdict::Accepted { score_delta, .. } if score_delta > 0.0),
            "Trazo macro escala 1.00 con roi={:.3}% Δiou=+{d_iou} Δcontorno=+{d_contour} debe ser OK, obtuvo {verdict:?}",
            roi * 100.0
        );
    }

    let strong_gain = mk_score(before.iou + 0.0014, before.contour + 0.0045);
    // `roi_delta = 0.05%` (and anything < 0.08% or < 0.14% in macro) MUST remain `SIN EVIDENCIA`
    for tiny in [0.0, 0.0005, 0.00079, 0.00139, f32::NAN, f32::INFINITY] {
        let verdict =
            eyes::judge_guided_delta(1.00, mk_delta(tiny), Some(before), Some(strong_gain));
        assert!(
            matches!(
                verdict,
                StrokeVerdict::NoEvidence {
                    credited_score: 0.0,
                    ..
                }
            ),
            "Macro con roi={tiny} debe dar SIN EVIDENCIA (0.0), obtuvo {verdict:?}"
        );
    }

    // Without contour corroboration (`Δcontorno == 0.0`), `0.22%` (< 0.25% macro threshold) is rejected
    let no_contour_gain = mk_score(before.iou + 0.0014, before.contour);
    assert!(matches!(
        eyes::judge_guided_delta(1.00, mk_delta(0.0022), Some(before), Some(no_contour_gain)),
        StrokeVerdict::NoEvidence {
            credited_score: 0.0,
            ..
        }
    ));
}

/// Core.3.9.7-lab Mandatory Test 4 (Deshabilitación sin reinicio tramposo):
/// `Draw` executing `[SIN EVIDENCIA, UNDO, SIN EVIDENCIA, SIN EVIDENCIA]` (0 meaningful `OK`s
/// with `delta_score >= +0.001`) MUST be disabled on its 3rd `SIN EVIDENCIA` — an occasional
/// `UNDO` or tiny `< +0.001` acceptance must NEVER reset an ineffective brush indefinitely.
#[test]
fn adversarial_v397_test_4_secondary_brush_disabled_without_undo_reset(
) -> Result<(), Box<dyn std::error::Error>> {
    use planner::StrokeOutcome;
    use SculptBrush::{Clay, Draw, Grab};
    use ViewportAngle::{Front, Profile};

    let sphere = sphere394(250, 116, 85);
    let current = Silhouette::from_viewport(&sphere).ok_or("sphere")?;
    let front_plans = planner::corrections(
        &current,
        &Silhouette::canonical("cabeza y mandíbula anime", Front),
        Front,
        42,
    );
    let profile_plans = planner::corrections(
        &current,
        &Silhouette::canonical("cabeza y mandíbula anime", Profile),
        Profile,
        42,
    );

    // Scenario A: `[SIN EVIDENCIA, UNDO, SIN EVIDENCIA, SIN EVIDENCIA]` -> disabled at 3rd miss!
    let mut guide = planner::Guidance::new("cabeza y mandíbula anime");
    guide.observe(0.81, 500, 240);

    let step = |g: &mut planner::Guidance, view, plans: &[planner::Plan], outcome| -> Result<bool, String> {
        let p = g
            .choose(plans, view, Draw, None)
            .ok_or_else(|| "Draw debía estar disponible".to_string())?;
        Ok(g.record_outcome(view, p, outcome).disabled)
    };

    // 1. SIN EVIDENCIA (total=1)
    assert!(!step(
        &mut guide,
        Front,
        &front_plans,
        StrokeOutcome {
            accepted: false,
            smooth: None,
            no_evidence: true,
            roi_delta: 0.0,
            score_delta: 0.0,
        }
    )?);
    // 2. UNDO (must NOT reset total misses!)
    assert!(!step(
        &mut guide,
        Profile,
        &profile_plans,
        StrokeOutcome {
            accepted: false,
            smooth: None,
            no_evidence: false,
            roi_delta: 0.005,
            score_delta: -0.002,
        }
    )?);
    // 3. SIN EVIDENCIA (total=2)
    assert!(!step(
        &mut guide,
        Front,
        &front_plans,
        StrokeOutcome {
            accepted: false,
            smooth: None,
            no_evidence: true,
            roi_delta: 0.0002,
            score_delta: 0.0,
        }
    )?);
    assert!(guide.enabled(Draw));
    // 4. SIN EVIDENCIA (total=3 with 0 real OKs -> DISABLED!)
    assert!(step(
        &mut guide,
        Profile,
        &profile_plans,
        StrokeOutcome {
            accepted: false,
            smooth: None,
            no_evidence: true,
            roi_delta: 0.0,
            score_delta: 0.0,
        }
    )?);
    assert!(!guide.enabled(Draw));
    assert!(guide.choose(&front_plans, Front, Draw, None).is_none());

    // Scenario B: A tiny OK (`delta_score = +0.0004 < +0.001`) still does NOT exempt `Clay Strips`
    // from disabling on its 3rd total `SIN EVIDENCIA`; `Grab` is NEVER disabled.
    let mut guide_b = planner::Guidance::new("cabeza y mandíbula anime");
    guide_b.observe(0.81, 500, 240);
    for idx in 0..3 {
        let p = guide_b
            .choose(&profile_plans, Profile, Clay, None)
            .ok_or("clay")?;
        if idx == 1 {
            let tiny_ok = guide_b.record_outcome(
                Profile,
                p,
                StrokeOutcome {
                    accepted: true,
                    smooth: None,
                    no_evidence: false,
                    roi_delta: 0.004,
                    score_delta: 0.0004,
                },
            );
            assert!(!tiny_ok.disabled);
        }
        let p2 = guide_b
            .choose(&profile_plans, Profile, Clay, None)
            .ok_or("clay miss")?;
        let fb = guide_b.record_outcome(
            Profile,
            p2,
            StrokeOutcome {
                accepted: false,
                smooth: None,
                no_evidence: true,
                roi_delta: 0.0,
                score_delta: 0.0,
            },
        );
        assert_eq!(fb.disabled, idx == 2);
    }
    assert!(!guide_b.enabled(Clay));
    assert!(guide_b.enabled(Grab));
    Ok(())
}

/// Core.3.9.7-lab Mandatory Test 5 (Fase macro hasta `0.86` + aislamiento `lab` + kill-switch):
/// 1. At `iou = 0.82` (and `0.8599`), `Grab` remains in macro phase (`stroke_scale == 1.00`,
///    `radius_steps == 0` on fresh zone), switching to fine (`0.70`, `-2`) only at `iou >= 0.86`.
/// 2. Production `knowledge/` stays completely untouched (0 writes, hostile `lab_root` blocked)
///    and kill-switch releases every held input cleanly.
#[test]
fn adversarial_v397_test_5_macro_until_086_lab_isolation_and_kill_switch(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    use SculptBrush::Grab;
    use ViewportAngle::Front;

    let sphere = sphere394(250, 116, 85);
    let current = Silhouette::from_viewport(&sphere).ok_or("sphere")?;
    let front_plans = planner::corrections(
        &current,
        &Silhouette::canonical("cabeza y mandíbula anime", Front),
        Front,
        42,
    );

    let mut guide = planner::Guidance::new("cabeza y mandíbula anime");
    for iou in [0.78, 0.82, 0.8599] {
        guide.observe(iou, 500, 240);
        let p = guide
            .choose(&front_plans, Front, Grab, None)
            .ok_or("macro plan")?;
        assert!(
            (p.stroke_scale - 1.0).abs() < 1e-6,
            "Con iou={iou} (< 0.86), Grab debe mantener escala macro 1.00, obtuvo {}",
            p.stroke_scale
        );
        assert_eq!(p.radius_steps, 0);
    }
    guide.observe(0.86, 500, 240);
    let fine = guide
        .choose(&front_plans, Front, Grab, None)
        .ok_or("fine plan")?;
    assert!((fine.stroke_scale - 0.70).abs() < 1e-6);
    assert_eq!(fine.radius_steps, -2);

    // Production `knowledge/` isolation + kill-switch clean key release
    let root = unique_motor_lab_dir("macro086_iso397");
    let prod = root.join("knowledge");
    fs::create_dir_all(&prod)?;
    let sentinel = prod.join("causal_graph.jsonl");
    fs::write(&sentinel, b"{\"prod\":true}\n")?;

    let cage = make_test_cage();
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 2;

    let mut backend = MockMotorBackend::with_cage(cage.clone());
    let flag = Arc::new(AtomicBool::new(false));
    backend.kill_on_key = Some((KeyG, Arc::clone(&flag)));
    let capture =
        SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(16), sphere.clone()])
            .with_hud_texts(vec![DENSE_395]);
    let stop = TripleKillSwitch::new(flag);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let rep = motor.run_practice_session(&cfg, None)?;
    assert_eq!(rep.aborted_reason, Some(KillSwitchReason::CtrlC));

    let evs = backend.events();
    let kd = evs.iter().filter(|e| matches!(e, KeyDown(_))).count();
    let ku = evs.iter().filter(|e| matches!(e, KeyUp(_))).count();
    let md = evs.iter().filter(|e| matches!(e, MouseDown(_))).count();
    let mu = evs.iter().filter(|e| matches!(e, MouseUp(_))).count();
    assert_eq!(kd, ku, "Teclas desbalanceadas tras kill-switch");
    assert_eq!(md, mu, "Botones desbalanceados tras kill-switch");

    // Hostile `lab_root = knowledge/` MUST be rejected before touching disk or Blender
    let mut hostile = cfg;
    hostile.lab_root = prod.clone();
    let clean_stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    assert!(matches!(
        MotorAdapter3D::new(&backend, &capture, &clean_stop).run_practice_session(&hostile, None),
        Err(MotorError::LabIsolationViolation(_))
    ));
    assert_eq!(fs::read(&sentinel)?, b"{\"prod\":true}\n");
    assert_eq!(
        fs::read_dir(&prod)?.collect::<Result<Vec<_>, _>>()?.len(),
        1
    );

    fs::remove_dir_all(root)?;
    Ok(())
}

/// Regression: two consecutive ACCEPTED fine `Grab` strokes in `0.08%..0.14%`
/// (`< 0.15%`) proved the fine radius is working and must NOT falsely trigger
/// emergency `]` x2 brush-enlargement recovery.
#[test]
fn regression_v397_accepted_fine_grab_strokes_do_not_trigger_radius_recovery(
) -> Result<(), Box<dyn std::error::Error>> {
    use planner::StrokeOutcome;
    use SculptBrush::Grab;
    use ViewportAngle::Front;

    let sphere = sphere394(250, 116, 85);
    let current = Silhouette::from_viewport(&sphere).ok_or("sphere")?;
    let plans = planner::corrections(
        &current,
        &Silhouette::canonical("cabeza y mandíbula anime", Front),
        Front,
        42,
    );

    let mut guide = planner::Guidance::new("cabeza y mandíbula anime");
    guide.observe(0.88, 500, 240);
    for roi in [0.0011, 0.0013] {
        let p = guide.choose(&plans, Front, Grab, None).ok_or("fine grab")?;
        assert_eq!(p.radius_steps, -2);
        let fb = guide.record_outcome(
            Front,
            p,
            StrokeOutcome {
                accepted: true,
                smooth: None,
                no_evidence: false,
                roi_delta: roi,
                score_delta: 0.0012,
            },
        );
        assert_eq!(
            fb.recovery_steps, 0,
            "Un trazo fino ACEPTADO (roi={:.2}%) no debe disparar recuperación de radio",
            roi * 100.0
        );
        assert_eq!(guide.radius_level(), -2);
    }
    Ok(())
}

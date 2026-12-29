fn sphere394(cx: i32, cy: i32, radius: i32) -> RgbImage {
    RgbImage::from_fn(500, 240, |x, y| {
        let r2 = (x as i32 - cx).pow(2) + (y as i32 - cy).pow(2);
        Rgb([if r2 <= radius * radius { 192 } else { 42 }; 3])
    })
}

#[test]
fn adversarial_v394_test_3_signed_contour_corrects_chin_and_cheeks() -> Result<(), MotorError> {
    let view = ViewportAngle::Front;
    let target = Silhouette::canonical("cabeza y mandíbula anime", view);
    let current = Silhouette::from_viewport(&sphere394(250, 116, 85)).expect("synthetic sphere");
    let plans = planner::corrections(&current, &target, view, 42);
    let chin = plans
        .iter()
        .find(|p| p.zone == "barbilla" && !p.excess)
        .expect("missing chin");
    assert_eq!(chin.brush, SculptBrush::Grab);
    assert!(chin.path[2].1 > chin.path[0].1);
    assert!(chin.path[0].1 > 0.73);
    let cheeks: Vec<_> = plans
        .iter()
        .filter(|p| p.zone == "mejilla" && p.excess)
        .collect();
    assert_eq!(cheeks.len(), 2);
    for cheek in cheeks {
        assert_eq!(cheek.brush, SculptBrush::Grab);
        let [a, _, b] = cheek.path;
        assert!(current.on_mesh(a.0, a.1));
        assert!((b.0 - 0.5).abs() < (a.0 - 0.5).abs());
    }
    assert!(plans.windows(2).all(|w| w[0].error >= w[1].error));
    assert!(planner::corrections(&current, &current, view, 42).is_empty());
    Ok(())
}

#[test]
fn adversarial_v394_test_5_reobserve_offset_profile_without_idle_smoothing(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    let root = unique_motor_lab_dir("offset394");
    let mut cfg = ui_config(&root);
    // A general model still alternates views on each of these five observations.
    cfg.goal = "figura".into();
    cfg.cycles = 5;
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let centers = [(115, 128), (384, 95), (101, 133), (310, 112), (155, 99)];
    let mut frames = vec![shifted_mesh393(0), shifted_mesh393(22)];
    for (x, y) in centers {
        let frame = sphere394(x, y, 68);
        frames.extend([frame.clone(), frame]);
    }
    let capture = ProbeCapture392 {
        source: SequenceCapturer::new(frames).with_hud_texts(vec![SCULPT_392]),
        backend: &backend,
        cuts: Mutex::new(Vec::new()),
    };
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    let events = backend.events();
    let cuts = capture.cuts.lock().expect("capture intervals");
    assert_eq!(report.no_evidence_strokes, 5);
    assert_eq!(report.cycle_logs[1].view, ViewportAngle::Profile);
    assert_eq!(report.cycle_logs[3].view, ViewportAngle::Top);
    assert!(!events.contains(&KeyDown(MotorKey::KeyS)));
    assert!(!events.contains(&KeyDown(MotorKey::Shift)));
    for (idx, (cx, cy)) in centers.into_iter().enumerate() {
        let segment = &events[cuts[2 + 2 * idx]..cuts[3 + 2 * idx]];
        let down = segment
            .iter()
            .position(|e| *e == MouseDown(MotorButton::Left))
            .ok_or("missing drag")?;
        let (_, x, y) = last_probe_position(&segment[..down]).ok_or("missing press position")?;
        let r = cage.viewport_rect;
        let x = (x - r.left) as f32 / (r.width() - 1) as f32 * 499.0;
        let y = (y - r.top) as f32 / (r.height() - 1) as f32 * 239.0;
        let distance = (x - cx as f32).hypot(y - cy as f32);
        assert!(
            (54.0..69.0).contains(&distance),
            "cycle {idx} distance={distance}"
        );
        assert_ne!(report.cycle_logs[idx].brush, SculptBrush::Smooth);
        assert!(!report.cycle_logs[idx].live_line(5).contains(['\r', '\n']));
    }
    assert_eq!(backend.undo_count(), 1);
    assert!(!report.shard_path.exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v394_subthreshold_contour_change_rolls_back_without_credit(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("soft394");
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 1;
    let mut before = sphere394(250, 116, 68);
    let mut after = before.clone();
    // +4 per channel crosses the foreground threshold but not the ROI filter.
    for y in 182..197 {
        for x in 240..260 {
            before.put_pixel(x, y, Rgb([58; 3]));
            after.put_pixel(x, y, Rgb([62; 3]));
        }
    }
    let a = Silhouette::from_viewport(&before).ok_or("base")?;
    let b = Silhouette::from_viewport(&after).ok_or("soft stroke")?;
    assert!(a.contour_changed_near(&b, [(0.5, 0.76); 3]));
    assert!(!a.contour_changed_near(&b, [(0.5, 0.2); 3]));
    let capture =
        SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(22), before, after])
            .with_hud_texts(vec![SCULPT_392]);
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    let entry = &report.cycle_logs[0];
    assert_eq!(entry.delta.roi_delta_px, 0.0);
    assert_eq!(report.no_evidence_strokes, 1);
    assert!(entry.undo_invoked, "{}", entry.live_line(1));
    assert_eq!(backend.undo_count(), 2);
    assert!(!report.shard_path.exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v394_test_6_zero_regression_isolation_and_shift_release(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    let root = unique_motor_lab_dir("safe394");
    let mut cfg = ui_config(&root);
    cfg.cycles = 2;
    cfg.goal = "cabeza y mandíbula anime".into();
    let good = render_silhouette_frame(0, false, 1.0);
    let bad = render_silhouette_frame(16, true, 0.58);
    let capture = SequenceCapturer::new(vec![
        bad.clone(),
        good.clone(),
        good.clone(),
        good.clone(),
        good,
        bad,
    ])
    .with_hud_texts(vec![SCULPT_392]);
    let cage = make_test_cage();
    let mut backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert!(matches!(
        report.cycle_logs[0].verdict,
        StrokeVerdict::NoEvidence {
            pixel_delta: 0.0,
            credited_score: 0.0,
            ..
        }
    ));
    assert!(
        matches!(report.cycle_logs[1].verdict,StrokeVerdict::RejectedReverted{score_delta,..} if score_delta<0.0)
    );
    assert_eq!(backend.undo_count(), 2);
    assert_eq!(report.accepted_strokes, 0);
    assert!(!cfg.lab_root.join("shards").exists() && !root.join("knowledge").exists());
    let start = *backend.move_count.lock().expect("moves");
    let signal = Arc::new(AtomicBool::new(false));
    let ks = TripleKillSwitch::new(Arc::clone(&signal));
    backend.kill_on_move_index = Some((
        start + 2,
        Arc::new(move |_| signal.store(true, Ordering::SeqCst)),
    ));
    let hands = MotorHands::new(&backend, &ks);
    let interrupted = hands.smooth_stroke(&cage, [(0.41, 0.55), (0.43, 0.55), (0.45, 0.55)]);
    assert!(matches!(
        interrupted,
        Err(MotorError::KillSwitchTriggered {
            reason: KillSwitchReason::CtrlC
        })
    ));
    let events = backend.events();
    assert!(events
        .windows(2)
        .any(|e| e == [KeyDown(MotorKey::Shift), MouseDown(MotorButton::Left)]));
    assert!(events.ends_with(&[MouseUp(MotorButton::Left), KeyUp(MotorKey::Shift)]));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v394_missing_reference_rejects_before_any_input() -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("ref394");
    let mut cfg = ui_config(&root);
    cfg.profile_reference = Some(root.join("missing.png"));
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture = SequenceCapturer::new(vec![]);
    let ks = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let result = MotorAdapter3D::new(&backend, &capture, &ks).run_practice_session(&cfg, None);
    assert!(matches!(result, Err(MotorError::InvalidConfig(_))));
    assert!(backend.events().is_empty());
    assert!(!cfg.lab_root.exists() && !root.join("knowledge").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v394_references_are_view_specific_and_equal_scores_undo(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("distinct394");
    let mut cfg = ui_config(&root);
    let front = sphere394(110, 120, 82);
    let profile = shifted_mesh393(15);
    let a = root.join("front.png");
    let b = root.join("side.png");
    front.save(&a)?;
    profile.save(&b)?;
    cfg.reference = Some(a);
    cfg.profile_reference = Some(b);
    let targets = planner::Targets::load(&cfg)?;
    let frontal = Silhouette::from_viewport(&front).ok_or("front")?;
    let side = Silhouette::from_viewport(&profile).ok_or("side")?;
    for (view, expected, other) in [
        (ViewportAngle::Front, &frontal, &side),
        (ViewportAngle::Profile, &side, &frontal),
    ] {
        let target = targets.get(view);
        assert_eq!(score_against_target(expected, target, view).iou, 1.0);
        assert!(score_against_target(other, target, view).iou < 1.0);
        assert!(planner::corrections(expected, target, view, cfg.seed).is_empty());
    }
    let mut shaded = front.clone();
    for p in shaded.pixels_mut() {
        if p[0] == 192 {
            *p = Rgb([152; 3]);
        }
    }
    let v = judge_stroke_frames(&front, &shaded, "cabeza anime", 0.0, None);
    assert!(matches!(
        v,
        StrokeVerdict::RejectedReverted {
            score_delta: 0.0,
            ..
        }
    ));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v394_clay_fallback_and_one_shot_smooth_only_on_verified_area() {
    use ViewportAngle::*;
    let mut guide = planner::Guidance::new("figura");
    let s = Silhouette::from_viewport(&sphere394(250, 116, 85)).expect("sphere");
    let target = Silhouette::canonical("rostro", Profile);
    let choices = planner::corrections(&s, &target, Profile, 0);
    let clay = guide
        .choose(&choices, Profile, SculptBrush::Clay, None)
        .expect("plan");
    guide.update(Profile, clay, false, Some(clay.path), false, 0.01);
    assert_eq!(guide.next().0, Front);
    assert_eq!(guide.next().1, SculptBrush::Grab);
    let grab = guide
        .choose(&choices, Profile, SculptBrush::Grab, None)
        .expect("fallback");
    guide.update(Profile, grab, false, None, false, 0.01);
    for expected in [Front, Top, Front] {
        assert_eq!(guide.next().0, expected);
    }
    assert_eq!(guide.next().1, SculptBrush::Draw);
    let mut guide = planner::Guidance::new("cabeza");
    assert_eq!(guide.next().0, Front);
    guide.update(Front, clay, true, Some(clay.path), false, 0.01);
    assert_eq!(guide.next().1, SculptBrush::Grab);
    let grab = planner::Plan {
        brush: SculptBrush::Grab,
        ..clay
    };
    guide.update(Front, grab, true, Some(grab.path), false, 0.01);
    assert_eq!(guide.next().1, SculptBrush::Grab);
    guide.update(Front, grab, true, Some(grab.path), false, 0.01);
    let (view, brush, previous) = guide.next();
    assert_eq!((view, brush), (Front, SculptBrush::Smooth));
    assert!(guide.choose(&[], view, brush, previous).is_none());
    let smooth = guide
        .choose(&choices, view, brush, previous)
        .expect("residual");
    assert_eq!(smooth.path, clay.path);
    guide.update(Front, smooth, true, Some(smooth.path), false, 0.01);
    assert_ne!(guide.next().1, SculptBrush::Smooth);
}

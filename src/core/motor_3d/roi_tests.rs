// Adversarial tests share the motor recorder, not Blender or OS input.
fn shifted_mesh393(extra: u32) -> RgbImage {
    let mut frame = RgbImage::from_pixel(500, 240, Rgb([47, 47, 47]));
    for y in 40..=120 {
        for x in 340..=440 {
            frame.put_pixel(x, y, Rgb([180, 180, 180]));
        }
    }
    for y in 70..=90 {
        for x in 340 - extra..340 {
            frame.put_pixel(x, y, Rgb([180, 180, 180]));
        }
    }
    frame
}

fn screen393(cage: &WindowCage, x: u32, y: u32) -> (CageZone, i32, i32) {
    let (px, py) = cage.norm_to_screen(x as f32 / 499.0, y as f32 / 239.0);
    (CageZone::Viewport, px, py)
}

#[test]
fn v393_subthreshold_then_success_rechecks_mesh_and_restores_only_verified_grab(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("retry393");
    let mut cfg = ui_config(&root);
    cfg.cycles = 1;
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let blank = RgbImage::from_pixel(500, 240, Rgb([47; 3]));
    let capture = SequenceCapturer::new(vec![
        shifted_mesh393(0),
        shifted_mesh393(1),
        shifted_mesh393(0),
        shifted_mesh393(20),
        blank,
        shifted_mesh393(0),
    ])
    .with_hud_texts(vec![SCULPT_392]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    let setup = report.workspace_setup.ok_or("missing setup")?;
    assert_eq!(setup.attempts, 2);
    assert!(setup.verified && setup.probe_pixel_delta >= MIN_ROI_PIXEL_DELTA);
    assert_eq!(backend.undo_count(), 1);
    // A missing silhouette on the next cycle cannot trigger a blind stroke
    // or acquire credit, even when the entire object appears in the next frame.
    assert_eq!(report.no_evidence_strokes, 1);
    assert_eq!(report.accepted_strokes, 0);
    assert_eq!(report.cycle_logs[0].delta.roi_delta_px, 0.0);
    assert!(report.cycle_logs[0].delta.viewport_delta_px > 0.0);
    assert_eq!(
        backend
            .events()
            .iter()
            .filter(|e| matches!(e, MockMotorEvent::MouseDown(_)))
            .count(),
        3
    );
    assert!(!cfg.lab_root.join("debug").exists());
    assert!(!cfg.lab_root.join("shards").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v393_failed_debug_write_is_reported_and_unrelated_file_is_preserved(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("io393");
    let cfg = ui_config(&root);
    let path = cfg.lab_root.join("debug");
    fs::create_dir_all(&cfg.lab_root)?;
    fs::write(&path, b"existing file")?;
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let capture = SequenceCapturer::new(vec![shifted_mesh393(0)]).with_hud_texts(vec![SCULPT_392]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let outcome = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None);
    assert!(matches!(outcome, Err(MotorError::PersistFailed { .. })));
    assert_eq!(fs::read(path)?, b"existing file");
    assert!(!cfg.lab_root.join("shards").exists());
    assert!(!root.join("knowledge").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v393_test_1_park_probe_and_live_captures() -> Result<(), Box<dyn std::error::Error>>
{
    let root = unique_motor_lab_dir("parking393");
    let mut cfg = ui_config(&root);
    cfg.cycles = 2;
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = ProbeCapture392 {
        source: SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(20)])
            .with_hud_texts(vec![SCULPT_392]),
        backend: &backend,
        cuts: Mutex::new(Vec::new()),
    };
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert_eq!(report.cycles_attempted, 2);
    assert_eq!(report.no_evidence_strokes, 2);
    assert_eq!(report.accepted_strokes, 0);
    let events = backend.events();
    let cuts = capture.cuts.lock().expect("capture positions");
    assert_eq!(cuts.len(), 6);
    let (x, y) = cage.norm_to_screen(0.04, 0.92);
    assert!(cage.contains_screen_point(x, y));
    for &end in cuts.iter() {
        assert_eq!(
            last_probe_position(&events[..end]),
            Some((CageZone::Viewport, x, y))
        );
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v393_test_2_frame_and_enlarge_before_grab() -> Result<(), Box<dyn std::error::Error>>
{
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("frame393");
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(12)])
        .with_hud_texts(vec![OBJECT_392, LOW_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let hands = MotorHands::new(&backend, &stop);
    let report = motor.setup_sculpt_workspace(&cage, &hands, &ui_config(&root), None)?;
    assert!(report.verified);
    assert_eq!(report.attempts, 1);
    let events = backend.events();
    let keys: Vec<_> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            if let KeyDown(key) = e {
                if *key == Escape {
                    assert!(matches!(
                        last_probe_position(&events[..i]),
                        Some((CageZone::FullApp, _, _))
                    ));
                    return Some(*key);
                }
                assert_viewport_hover(&cage, &events[..i]);
                Some(*key)
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        keys,
        [
            Escape,
            Ctrl,
            KeyR,
            Numpad1,
            NumpadDecimal,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket,
            KeyG,
            Ctrl,
            KeyZ
        ]
    );
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v393_test_4_off_center_grab_starts_on_mesh() -> Result<(), Box<dyn std::error::Error>>
{
    use MockMotorEvent::*;
    let root = unique_motor_lab_dir("offcenter393");
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let base = shifted_mesh393(0);
    let region = detect_mesh_region(&base).ok_or("missing shifted mesh")?;
    assert_eq!(region.centroid, (390, 80));
    assert_eq!(region.bounds, (340, 40, 101, 81));
    let capture =
        SequenceCapturer::new(vec![base, shifted_mesh393(22)]).with_hud_texts(vec![SCULPT_392]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let hands = MotorHands::new(&backend, &stop);
    let report = motor.setup_sculpt_workspace(&cage, &hands, &ui_config(&root), None)?;
    assert!(report.probe_pixel_delta > report.viewport_delta_px);
    let events = backend.events();
    let down = events
        .iter()
        .position(|e| *e == MouseDown(MotorButton::Left))
        .ok_or("missing press")?;
    let up = events
        .iter()
        .position(|e| *e == MouseUp(MotorButton::Left))
        .ok_or("missing release")?;
    let (zone, x, y) = last_probe_position(&events[..down]).ok_or("no start")?;
    assert_eq!(zone, CageZone::Viewport);
    assert!((screen393(&cage, 340, 80).1..=screen393(&cage, 351, 80).1).contains(&x));
    assert_eq!(y, screen393(&cage, 340, 80).2);
    let (_, end_x, _) = last_probe_position(&events[..up]).ok_or("no end")?;
    let distance = (x - end_x) as f32 / (cage.viewport_rect.width() - 1) as f32 * 499.0;
    assert!((21.0..=23.0).contains(&distance));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v393_test_5_two_real_attempts_lab_debug_only(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("debug393");
    let cfg = ui_config(&root);
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let base = shifted_mesh393(0);
    let tiny = shifted_mesh393(1);
    // Nonzero but below 0.35%: the first attempt must actually be retried.
    let capture =
        SequenceCapturer::new(vec![base.clone(), tiny.clone(), tiny.clone(), base.clone()])
            .with_hud_texts(vec![SCULPT_392]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let result = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None);
    let Err(
        err @ MotorError::SculptModeNotConfirmed {
            probe_pixel_delta, ..
        },
    ) = result
    else {
        return Err("expected a closed gate".into());
    };
    assert!(probe_pixel_delta > 0.0 && probe_pixel_delta < MIN_ROI_PIXEL_DELTA);
    for term in [
        "intento 2/2",
        "viewport_delta_px=",
        "roi_delta_px=",
        "centroide=(390,80)",
        "0 ciclos",
    ] {
        assert!(err.to_string().contains(term), "{err}");
    }
    let events = backend.events();
    let presses: Vec<_> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| (*e == MouseDown(MotorButton::Left)).then_some(i))
        .collect();
    assert_eq!(presses.len(), 3);
    assert_eq!(
        last_probe_position(&events[..presses[1]]),
        Some(screen393(&cage, 390, 80))
    );
    assert_eq!(events[presses[1] + 1], MouseUp(MotorButton::Left));
    let retry: Vec<_> = events[presses[1]..presses[2]]
        .iter()
        .filter_map(|event| match event {
            KeyDown(k) => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(
        retry,
        [
            NumpadDecimal,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket,
            RightBracket
        ]
    );
    assert_eq!(*capture.cursor.lock().expect("frames"), 4);
    assert_eq!(backend.undo_count(), 0);
    let debug = cfg.lab_root.join("debug");
    assert_eq!(image::open(debug.join("grab_before.png"))?.to_rgb8(), tiny);
    assert_eq!(image::open(debug.join("grab_after.png"))?.to_rgb8(), base);
    assert!(!cfg.lab_root.join("shards").exists());
    assert!(!root.join("knowledge").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

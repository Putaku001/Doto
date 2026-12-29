// Combine the statistics HUD with the real X detector. Its mock header changes
// from gray to blue only when the motor clicks the correct cell.
struct DenseSculpt396<'a>(SymmetryFrame394<'a>);

impl ViewportCapturer for DenseSculpt396<'_> {
    fn capture_viewport(&self, cage: &WindowCage) -> Result<RgbImage, MotorError> {
        self.0.capture_viewport(cage)
    }

    fn capture_app_subrect(
        &self,
        cage: &WindowCage,
        rect: ScreenRect,
    ) -> Result<Option<RgbImage>, MotorError> {
        self.0.capture_app_subrect(cage, rect)
    }

    fn inspect_mode_hud_override(&self) -> Option<String> {
        self.0.mesh.inspect_mode_hud_override()
    }
}

#[test]
fn adversarial_v396_test_5_dense_quadsphere_verifies_x_and_returns_to_front(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("dense396");
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza y mandíbula anime".into();
    cfg.cycles = 5; // Stop during the profile block to require a final front command.
    for (hud, count) in [(DENSE_395, 24_578), ("Sculpt Mode|Vertices 10.000", 10_000)] {
        let backend = MockMotorBackend::with_cage(make_test_cage());
        let mut frames = vec![shifted_mesh393(0), shifted_mesh393(16)];
        let sphere = sphere394(250, 116, 85);
        let mut shaded = sphere.clone();
        for pixel in shaded.pixels_mut() {
            if pixel[0] == 192 {
                *pixel = Rgb([152; 3]);
            }
        }
        for _ in 0..cfg.cycles {
            frames.extend([sphere.clone(), shaded.clone()]);
        }
        let capture = DenseSculpt396(SymmetryFrame394 {
            mesh: SequenceCapturer::new(frames).with_hud_texts(vec![hud]),
            backend: &backend,
            already_active: false,
            accepts_click: true,
            has_divider: true,
        });
        let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let report =
            MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
        let setup = report.workspace_setup.as_ref().ok_or("missing setup")?;
        assert!(setup.verified && setup.symmetry_x_requested);
        assert!(!setup.remesh_requested);
        assert_eq!(setup.vertices_before, Some(count));
        assert_eq!(setup.vertices_after, Some(count));
        assert_eq!(report.cycles_attempted, cfg.cycles);
        assert_eq!(
            report.cycle_logs.last().map(|e| e.view),
            Some(ViewportAngle::Profile)
        );
        let events = backend.events();
        assert!(!events.contains(&KeyDown(KeyR)));
        assert!(!events.contains(&KeyDown(KeyX)));
        assert_eq!(
            events
                .windows(2)
                .filter(|pair| matches!(
                    pair,
                    [
                        MoveZone(CageZone::FullApp, ..),
                        MouseDown(MotorButton::Left)
                    ]
                ))
                .count(),
            1
        );
        let views: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                KeyDown(key @ (Numpad1 | Numpad3 | Numpad7)) => Some(*key),
                _ => None,
            })
            .collect();
        assert!(views.ends_with(&[Numpad3, Numpad1]));
        assert!(events.ends_with(&[KeyDown(Numpad1), KeyUp(Numpad1)]));
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v396_test_6_zero_roi_rejects_better_fit_and_kill_releases_recovery(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("guard396");
    let production = root.join("knowledge");
    fs::create_dir(&production)?;
    let sentinel = production.join("existing.jsonl");
    fs::write(&sentinel, b"preserve")?;
    let mut cfg = ui_config(&root);
    cfg.goal = "cabeza anime".into();
    cfg.cycles = 1;
    // The extra chin crosses the mask threshold but never exceeds the
    // per-channel pixel threshold. Even a perfect reference fit must fail.
    let mut before = sphere394(250, 116, 68);
    let mut after = before.clone();
    for y in 182..197 {
        for x in 240..260 {
            before.put_pixel(x, y, Rgb([58; 3]));
            after.put_pixel(x, y, Rgb([62; 3]));
        }
    }
    let reference = root.join("target.png");
    after.save(&reference)?;
    cfg.reference = Some(reference);
    let capture =
        SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(22), before, after])
            .with_hud_texts(vec![DENSE_395]);
    let cage = make_test_cage();
    let mut backend = MockMotorBackend::with_cage(cage.clone());
    let flag = Arc::new(AtomicBool::new(false));
    let stop = TripleKillSwitch::new(Arc::clone(&flag));
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let report = motor.run_practice_session(&cfg, None)?;
    let cycle = report.cycle_logs.first().ok_or("missing practice cycle")?;
    let a = cycle.before_target.ok_or("before")?;
    let b = cycle.after_target.ok_or("after")?;
    assert!(a.iou >= 0.8 && a.iou < b.iou && a.score < b.score);
    assert_eq!(b.iou, 1.0);
    assert!(matches!(
        cycle.verdict,
        StrokeVerdict::NoEvidence {
            pixel_delta: 0.0,
            credited_score: 0.0,
            ..
        }
    ));
    assert_eq!((report.accepted_strokes, report.best_score), (0, 0.0));
    assert!(report.shard_path.starts_with(cfg.lab_root.join("shards")));
    assert!(!report.shard_path.exists());
    let prior = backend.events();
    cfg.lab_root = production.clone();
    assert!(matches!(
        motor.run_practice_session(&cfg, None),
        Err(MotorError::LabIsolationViolation(_))
    ));
    assert_eq!(backend.events(), prior);
    // Arm only after setup so the interrupt catches the first recovery key.
    backend.kill_on_key = Some((RightBracket, flag));
    let hands = MotorHands::new(&backend, &stop);
    assert!(matches!(
        hands.adjust_radius(&cage, 2),
        Err(MotorError::KillSwitchTriggered {
            reason: KillSwitchReason::CtrlC
        })
    ));
    let events = backend.events();
    let recovery = &events[prior.len()..];
    assert!(recovery.ends_with(&[KeyDown(RightBracket), KeyUp(RightBracket)]));
    assert_eq!(
        recovery
            .iter()
            .filter(|e| **e == KeyDown(RightBracket))
            .count(),
        1
    );
    assert_eq!(
        fs::read_dir(&production)?
            .collect::<Result<Vec<_>, _>>()?
            .len(),
        1
    );
    assert_eq!(fs::read(sentinel)?, b"preserve");
    fs::remove_dir_all(root)?;
    Ok(())
}

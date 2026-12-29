const DENSE_395: &str = "Sculpt Mode@0.12,0.09|Vertices 24,578@0.10,0.18";
const CUBE_395:&str="Sculpt Mode@0.12,0.09|Vertices 8@0.10,0.18|Remesh@0.74,0.10|Voxel Size@0.66,0.19|0.1 m@0.78,0.19";

#[test]
fn adversarial_v395_test_3_dense_quadsphere_and_fine_cube() -> Result<(), Box<dyn std::error::Error>>
{
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("voxel395");
    let cage = make_test_cage();
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    for (hud, expected, remesh) in [
        (DENSE_395, Some(24_578), false),
        ("Sculpt Mode|Vertices 10.000", Some(10_000), false),
        (SCULPT_392, None, false),
        (CUBE_395, Some(8), true),
    ] {
        let backend = MockMotorBackend::with_cage(cage.clone());
        let observations = if remesh {
            vec![
                hud,
                hud,
                hud,
                hud,
                LOW_395,
                hud,
                "Sculpt Mode|Vertices 15,002",
            ]
        } else {
            vec![hud]
        };
        let capture = SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(16)])
            .with_hud_texts(observations);
        let hands = MotorHands::new(&backend, &stop);
        let motor = MotorAdapter3D::new(&backend, &capture, &stop);
        let report = motor.setup_sculpt_workspace(&cage, &hands, &ui_config(&root), None)?;
        assert_eq!(report.vertices_before, expected);
        assert_eq!(
            report.vertices_after,
            if remesh { Some(15_002) } else { expected }
        );
        assert_eq!(report.remesh_requested, remesh);
        let events = backend.events();
        let keys: Vec<_> = events
            .iter()
            .filter_map(|e| if let KeyDown(k) = e { Some(*k) } else { None })
            .collect();
        assert_eq!(
            keys.windows(2).filter(|p| *p == [Ctrl, KeyR]).count(),
            usize::from(remesh)
        );
        if remesh {
            assert!(keys.starts_with(&[Digit0, Period, Digit0, Digit4, Enter, Escape, Ctrl, KeyR]));
        } else {
            assert!(!keys.contains(&Digit0));
        }
    }
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![CUBE_395]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let hands = MotorHands::new(&backend, &stop);
    assert!(matches!(
        motor.setup_sculpt_workspace(&cage, &hands, &ui_config(&root), None),
        Err(MotorError::CaptureFailed(_))
    ));
    assert!(!backend.events().contains(&KeyDown(KeyR)));
    fs::remove_dir_all(root)?;
    Ok(())
}

fn refine_frames395(
    root: &Path,
) -> Result<(MotorPracticeConfig, SequenceCapturer), Box<dyn std::error::Error>> {
    let mut cfg = ui_config(root);
    cfg.cycles = 2;
    cfg.goal = "cabeza anime".into();
    let front = sphere394(250, 116, 85);
    let mut target = front.clone();
    for x in 233..268 {
        for y in 195..212 {
            target.put_pixel(x, y, Rgb([192; 3]));
        }
    }
    let reference = root.join("refine.png");
    target.save(&reference)?;
    cfg.reference = Some(reference);
    let capture = SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(16), front])
        .with_hud_texts(vec![DENSE_395]);
    Ok((cfg, capture))
}

#[test]
fn adversarial_v395_test_5_multiscale_then_front() -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("refine395");
    let (mut cfg, capture) = refine_frames395(&root)?;
    cfg.cycles = 5;
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert!(report.cycle_logs[0]
        .before_target
        .is_some_and(|s| s.iou >= 0.8));
    assert_eq!(report.cycle_logs[4].view, ViewportAngle::Profile);
    let keys: Vec<_> = backend
        .events()
        .into_iter()
        .filter_map(|e| if let KeyDown(k) = e { Some(k) } else { None })
        .collect();
    assert!(keys.windows(2).any(|k| k == [LeftBracket, LeftBracket]));
    assert_eq!(keys.last(), Some(&Numpad1));
    assert!(keys.contains(&Numpad3));
    assert!(!keys.contains(&KeyI));
    assert_eq!(report.no_evidence_strokes, cfg.cycles);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v395_test_6_lab_zero_credit_and_kill_during_refinement(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("lab395");
    for interrupt in [false, true] {
        let (cfg, capture) = refine_frames395(&root)?;
        let mut backend = MockMotorBackend::with_cage(make_test_cage());
        let signal = Arc::new(AtomicBool::new(false));
        if interrupt {
            backend.kill_on_key = Some((LeftBracket, Arc::clone(&signal)));
        }
        let stop = TripleKillSwitch::new(signal);
        let report =
            MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
        if interrupt {
            assert_eq!(report.aborted_reason, Some(KillSwitchReason::CtrlC));
            assert!(backend
                .events()
                .ends_with(&[KeyDown(LeftBracket), KeyUp(LeftBracket)]));
        } else {
            assert_eq!(report.cycle_logs.len(), 2);
            assert!(report.cycle_logs.iter().all(|e| matches!(
                e.verdict,
                StrokeVerdict::NoEvidence {
                    pixel_delta: 0.0,
                    credited_score: 0.0,
                    ..
                }
            ) && !e.undo_invoked));
        }
        assert_eq!((report.accepted_strokes, report.best_score), (0, 0.0));
        assert!(report.shard_path.starts_with(cfg.lab_root.join("shards")));
        assert!(!report.shard_path.exists());
        assert!(!root.join("knowledge").exists());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

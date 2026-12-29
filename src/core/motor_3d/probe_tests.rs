// These tests use the same input recorder and HUD fixtures as UI navigation.
struct ProbeControl392 {
    primary: SequenceCapturer,
    control: SequenceCapturer,
}

impl ViewportCapturer for ProbeControl392 {
    fn capture_viewport(&self, cage: &WindowCage) -> Result<RgbImage, MotorError> {
        self.primary.capture_viewport(cage)
    }

    fn capture_app_subrect(
        &self,
        cage: &WindowCage,
        rect: ScreenRect,
    ) -> Result<Option<RgbImage>, MotorError> {
        if rect != cage.viewport_rect {
            // This fixture supplies the viewport controls only, no symmetry header.
            return Ok(None);
        }
        self.control.capture_viewport(cage).map(Some)
    }

    fn inspect_mode_hud_override(&self) -> Option<String> {
        self.primary.inspect_mode_hud_override()
    }
}

#[test]
fn v392_brush_overlay_or_failed_undo_cannot_start_cycles() -> Result<(), Box<dyn std::error::Error>>
{
    let root = unique_motor_lab_dir("overlay392");
    let cfg = ui_config(&root);
    let base = render_silhouette_frame(0, false, 1.0);
    let changed = render_silhouette_frame(16, true, 0.58);
    for brush_only in [true, false] {
        let backend = MockMotorBackend::with_cage(unsaved_cube_cage());
        let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let grab = if brush_only {
            changed.clone()
        } else {
            base.clone()
        };
        // If only G changed the frame, the post-G control equals the result.
        // In the other case Ctrl+Z failed and the deformation stayed visible.
        let capture = ProbeControl392 {
            primary: SequenceCapturer::new(vec![base.clone(), changed.clone()])
                .with_hud_texts(vec![SCULPT_392]),
            control: SequenceCapturer::new(vec![grab, changed.clone()]),
        };
        let result =
            MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None);
        let Err(MotorError::SculptModeNotConfirmed {
            observed,
            probe_pixel_delta,
        }) = result
        else {
            return Err("expected rejection of unverified stroke".into());
        };
        if brush_only {
            assert_eq!(probe_pixel_delta, 0.0);
            assert_eq!(backend.undo_count(), 0);
        } else {
            assert!(observed.contains("Ctrl+Z"));
            assert_eq!(backend.undo_count(), 1);
        }
        assert!(!cfg.lab_root.join("shards").exists());
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v392_mode_change_while_hovering_blocks_remesh() -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("hover_lost392");
    let cfg = ui_config(&root);
    let backend = MockMotorBackend::with_cage(unsaved_cube_cage());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![SCULPT_392, OBJECT_392]);
    let result = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None);
    assert!(matches!(
        result,
        Err(MotorError::SculptModeNotConfirmed {
            probe_pixel_delta: 0.0,
            ..
        })
    ));
    assert!(!backend
        .events()
        .iter()
        .any(|e| matches!(e, MockMotorEvent::KeyDown(_) | MockMotorEvent::MouseDown(_))));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v392_all_sculpt_shortcuts_start_from_viewport() -> Result<(), MotorError> {
    use MotorKey::*;
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let hands = MotorHands::new(&backend, &stop);
    for chord in [
        &[KeyG][..],
        &[KeyC],
        &[KeyS],
        &[KeyF],
        &[Shift, KeyF],
        &[Ctrl, KeyR],
        &[Ctrl, KeyZ],
        &[Numpad1],
        &[Numpad3],
        &[Numpad7],
    ] {
        *backend.cursor.lock().expect("test cursor") = cage.app_norm_to_screen(0.55, 0.05);
        let start = backend.events().len();
        hands.send_hotkey(&cage, chord)?;
        let events = backend.events();
        let steps = &events[start..];
        let key = steps
            .iter()
            .position(|e| matches!(e, MockMotorEvent::KeyDown(_)))
            .expect("hotkey");
        assert_viewport_hover(&cage, &steps[..key]);
        assert!(
            steps[..key]
                .iter()
                .filter(|e| matches!(e, MockMotorEvent::MoveZone(CageZone::Viewport, _, _)))
                .count()
                > 1
        );
    }
    Ok(())
}

const OBJECT_392: &str =
    "Layout@0.30,0.05|Modeling@0.41,0.05|Sculpting@0.55,0.05|Object Mode@0.12,0.09";
const SCULPT_392: &str =
    "Layout@0.30,0.05|Modeling@0.41,0.05|Sculpting@0.55,0.05|Sculpt Mode@0.12,0.09";

// The tests expecting Ctrl+R now explicitly present a low vertex count
// and an already fine voxel field, without assuming density from a filename.
const LOW_395: &str = "Sculpt Mode@0.12,0.09|Vertices 2,048@0.09,0.18|Remesh@0.74,0.10|Voxel Size@0.66,0.19|0.04 m@0.78,0.19";

fn unsaved_cube_cage() -> WindowCage {
    let mut cage = make_test_cage();
    cage.window_title = "* (Unsaved) - Blender 5.3.0".into();
    cage
}

fn last_probe_position(events: &[MockMotorEvent]) -> Option<(CageZone, i32, i32)> {
    events.iter().rev().find_map(|e| match e {
        MockMotorEvent::MoveZone(zone, x, y) => Some((*zone, *x, *y)),
        _ => None,
    })
}

fn assert_viewport_hover(cage: &WindowCage, events: &[MockMotorEvent]) {
    let (x, y) = cage.norm_to_screen(0.5, 0.5);
    assert_eq!(
        last_probe_position(events),
        Some((CageZone::Viewport, x, y))
    );
}

#[test]
fn adversarial_v392_test_1_hover_inside_viewport_after_sculpting_tab() -> Result<(), MotorError> {
    use MockMotorEvent::*;
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let hands = MotorHands::new(&backend, &stop);
    let tab = UIAction::ClickElement {
        label: "sculpting".into(),
        rel_x: 0.55,
        rel_y: 0.05,
    };
    send(&hands, &cage, &ui_fixture(OBJECT_392), &tab)?;
    let (tx, ty) = cage.app_norm_to_screen(0.55, 0.05);
    assert!(!cage.contains_screen_point(tx, ty));
    assert_eq!(
        last_probe_position(&backend.events()),
        Some((CageZone::FullApp, tx, ty))
    );
    assert!(backend.events().ends_with(&[MouseUp(MotorButton::Left)]));
    let start = backend.events().len();
    let sleep_start = backend.sleeps().len();
    hands.select_brush(&cage, SculptBrush::Grab)?;
    let events = backend.events();
    let after_tab = &events[start..];
    let first = after_tab
        .iter()
        .position(|e| matches!(e, KeyDown(_)))
        .expect("brush shortcut");
    assert_eq!(after_tab[first], KeyDown(MotorKey::KeyG));
    assert_viewport_hover(&cage, &after_tab[..first]);
    assert!(!after_tab[..first].iter().any(|e| matches!(e, MouseDown(_))));
    assert!(backend.sleeps()[sleep_start..].iter().sum::<u64>() >= 120);
    Ok(())
}

struct ProbeCapture392<'a> {
    source: SequenceCapturer,
    backend: &'a MockMotorBackend,
    // Index of the next input at each frame, independent of motion interpolation.
    cuts: Mutex<Vec<usize>>,
}

impl ViewportCapturer for ProbeCapture392<'_> {
    fn capture_viewport(&self, cage: &WindowCage) -> Result<RgbImage, MotorError> {
        self.cuts
            .lock()
            .expect("probe cuts")
            .push(self.backend.events().len());
        self.source.capture_viewport(cage)
    }

    fn inspect_mode_hud_override(&self) -> Option<String> {
        self.source.inspect_mode_hud_override()
    }
}

#[test]
fn adversarial_v392_test_2_voxel_remesh_before_centered_grab(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("remesh392");
    let cfg = ui_config(&root);
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = ProbeCapture392 {
        source: SequenceCapturer::new(vec![
            render_silhouette_frame(16, true, 0.58),
            render_silhouette_frame(0, false, 1.0),
        ])
        .with_hud_texts(vec![LOW_395]),
        backend: &backend,
        cuts: Mutex::new(Vec::new()),
    };
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let hands = MotorHands::new(&backend, &stop);
    let report = motor.setup_sculpt_workspace(&cage, &hands, &cfg, None)?;
    assert!(report.verified && report.remesh_requested && report.probe_pixel_delta > 0.0);
    let events = backend.events();
    let cuts = capture.cuts.lock().expect("probe frames");
    assert_eq!(cuts.len(), 2);
    let before = &events[..cuts[0]];
    let during = &events[cuts[0]..cuts[1]];
    let after = &events[cuts[1]..];
    let remesh = before
        .windows(2)
        .position(|p| p == [KeyDown(Ctrl), KeyDown(KeyR)])
        .expect("Ctrl+R before first capture");
    assert_viewport_hover(&cage, &before[..remesh]);
    assert!(!before.contains(&KeyDown(KeyG)));
    // One confirmed click on the Remesh popover, none on the mesh.
    let clicks: Vec<_> = before
        .iter()
        .enumerate()
        .filter(|(_, e)| **e == MouseDown(MotorButton::Left))
        .map(|(i, _)| last_probe_position(&before[..i]))
        .collect();
    let (x, y) = cage.app_norm_to_screen(0.74, 0.10);
    assert_eq!(clicks, [Some((CageZone::FullApp, x, y))]);
    let grab = during
        .iter()
        .position(|e| *e == KeyDown(KeyG))
        .expect("Grab after first capture");
    let down = during
        .iter()
        .position(|e| *e == MouseDown(MotorButton::Left))
        .expect("probe press");
    let up = during
        .iter()
        .position(|e| *e == MouseUp(MotorButton::Left))
        .expect("probe release");
    assert!(grab < down && down < up);
    assert_viewport_hover(&cage, &during[..grab]);
    // 3.9.3 targets the silhouette edge after hovering for the shortcut.
    let (start_zone, start_x, start_y) =
        last_probe_position(&during[..down]).expect("stroke start");
    assert_eq!(start_zone, CageZone::Viewport);
    assert!(cage.contains_screen_point(start_x, start_y));
    let (zone, end_x, end_y) = last_probe_position(&during[down..up]).expect("stroke motion");
    assert_eq!(zone, CageZone::Viewport);
    assert!(cage.contains_screen_point(end_x, end_y));
    let frame = &capture.source.frames[0];
    let width = detect_mesh_region(frame).expect("silhouette").bounds.2;
    let screen_width =
        width as f32 * (cage.viewport_rect.width() - 1) as f32 / (frame.width() - 1) as f32;
    let displacement = start_x.abs_diff(end_x) as f32 / screen_width;
    assert!((0.21..=0.23).contains(&displacement));
    let undo = after
        .windows(2)
        .position(|p| p == [KeyDown(Ctrl), KeyDown(KeyZ)])
        .expect("Ctrl+Z after verification");
    assert_viewport_hover(&cage, &after[..undo]);
    assert_eq!(backend.undo_count(), 1);
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v392_test_4_verified_probe_is_undone_before_first_live_cycle(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("live392");
    let mut cfg = ui_config(&root);
    cfg.goal = "busto anime".into();
    cfg.cycles = 2;
    let backend = MockMotorBackend::with_cage(unsaved_cube_cage());
    let low = render_silhouette_frame(16, true, 0.58);
    let mid = render_silhouette_frame(6, false, 0.85);
    let high = render_silhouette_frame(0, false, 1.0);
    let capture =
        SequenceCapturer::new(vec![low.clone(), mid.clone(), low, mid.clone(), mid, high])
            .with_hud_texts(vec![OBJECT_392, LOW_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    let setup = report.workspace_setup.as_ref().expect("setup gate");
    assert_eq!(
        setup.strategies_attempted,
        [WorkspaceSetupStrategy::GraphNavigation]
    );
    assert!(setup.remesh_requested && setup.verified && setup.probe_pixel_delta > 0.0);
    assert_eq!(report.cycles_attempted, cfg.cycles);
    assert_eq!(report.accepted_strokes, cfg.cycles);
    assert_eq!(
        load_verified_motor_records(&report.shard_path)?.len(),
        cfg.cycles
    );
    assert!(!root.join("knowledge").exists());
    let events = backend.events();
    let relevant: Vec<_> = events
        .iter()
        .filter_map(|e| match e {
            KeyDown(key @ (KeyR | KeyG | KeyZ | KeyC)) => Some(*key),
            _ => None,
        })
        .collect();
    assert_eq!(relevant, [KeyR, KeyG, KeyZ, KeyG, KeyG]);
    assert_eq!(backend.undo_count(), 1);
    let graph = UIStateGraph::load(&cfg.lab_root, "blender")?;
    let path = graph
        .find_path("blender::ObjectMode", |m| *m == UIMode::SculptMode)
        .expect("one verified UI step");
    assert!(matches!(path.as_slice(),[UIAction::ClickElement{label,..}] if label=="sculpting"));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v392_test_5_zero_delta_retries_once_and_kill_releases_ctrl(
) -> Result<(), Box<dyn std::error::Error>> {
    use MockMotorEvent::*;
    use MotorKey::*;
    let root = unique_motor_lab_dir("guard392");
    let mut cfg = ui_config(&root);
    cfg.max_setup_retries = 8;
    let cage = unsaved_cube_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = SequenceCapturer::new(vec![render_silhouette_frame(0, false, 1.0)])
        .with_hud_texts(vec![LOW_395]);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let result = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None);
    assert!(
        matches!(result,Err(MotorError::SculptModeNotConfirmed{probe_pixel_delta,..}) if probe_pixel_delta==0.0)
    );
    assert_eq!(*capture.cursor.lock().expect("two frame pairs"), 4);
    assert_eq!(backend.undo_count(), 0);
    let events = backend.events();
    let clicks: Vec<_> = events
        .iter()
        .enumerate()
        .filter_map(|(i, e)| {
            (*e == MouseDown(MotorButton::Left)
                && matches!(
                    last_probe_position(&events[..i]),
                    Some((CageZone::Viewport, _, _))
                ))
            .then_some(i)
        })
        .collect();
    assert_eq!(clicks.len(), 3);
    // The synthetic 160x120 frame's centroid is (80,60), not (79.5,59.5).
    let (x, y) = cage.norm_to_screen(80.0 / 159.0, 60.0 / 119.0);
    assert_eq!(
        last_probe_position(&events[..clicks[1]]),
        Some((CageZone::Viewport, x, y))
    );
    assert_eq!(events[clicks[1] + 1], MouseUp(MotorButton::Left));
    let remesh: Vec<_> = events
        .windows(2)
        .enumerate()
        .filter_map(|(i, p)| (p == [KeyDown(Ctrl), KeyDown(KeyR)]).then_some(i))
        .collect();
    // Retry the Grab probe, never a second destructive remesh.
    assert_eq!(remesh.len(), 1);
    assert!(remesh[0] < clicks[0] && clicks[1] < clicks[2]);
    assert_eq!(events.iter().filter(|e| **e == KeyDown(KeyG)).count(), 1);

    let flag = Arc::new(AtomicBool::new(false));
    let stop = TripleKillSwitch::new(Arc::clone(&flag));
    let mut backend = MockMotorBackend::with_cage(cage);
    backend.kill_on_key = Some((Ctrl, flag));
    let report = MotorAdapter3D::new(&backend, &capture, &stop).run_practice_session(&cfg, None)?;
    assert_eq!(report.aborted_reason, Some(KillSwitchReason::CtrlC));
    assert_eq!((report.cycles_attempted, report.accepted_strokes), (0, 0));
    assert!(backend.events().ends_with(&[KeyDown(Ctrl), KeyUp(Ctrl)]));
    assert!(!cfg.lab_root.join("shards").exists());
    assert!(!root.join("knowledge").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

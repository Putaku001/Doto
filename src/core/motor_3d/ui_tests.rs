// Included inside motor_3d::tests so these tests exercise the existing input mocks.
use super::ui_graph::{UIAction, UIElement, UIMode, UIStateGraph, UIStateSnapshot};
use super::ui_navigator::{is_action_safe, send};
use super::ui_perception::observe_ui;

fn ui_fixture(label: &str) -> UIStateSnapshot {
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![label]);
    observe_ui("blender", &capture, &make_test_cage(), None).unwrap()
}

fn ui_hotkey(keys: &str) -> UIAction {
    UIAction::Hotkey {
        keys: keys.split('+').map(str::to_owned).collect(),
    }
}

fn ui_config(root: &Path) -> MotorPracticeConfig {
    MotorPracticeConfig {
        countdown_secs: 0,
        live_panel: false,
        auto_launch_blender: false,
        lab_root: root.join("knowledge_lab"),
        ..MotorPracticeConfig::default()
    }
}

#[test]
fn adversarial_v390_test_1_blacklist_sends_zero_events() {
    let mut cage = make_test_cage();
    cage.window_title = "personaje.blend - Blender 5.3".into();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let hands = MotorHands::new(&backend, &stop);
    let obs = ui_fixture("Object Mode");
    let reject = |action: UIAction| {
        assert!(!is_action_safe(
            &action,
            &cage.window_title,
            cage.full_app_rect
        ));
        assert!(send(&hands, &cage, &obs, &action).is_err());
    };
    for label in [
        "Quit",
        "EXIT",
        "Close",
        "SalIR",
        "Cerrar",
        "Delete",
        "Eliminar",
        "Remove",
        "Save",
        "Guardar",
        "Overwrite",
        "Format",
        "Reset Factory",
        "New",
    ] {
        reject(UIAction::ClickElement {
            label: label.into(),
            rel_x: 0.5,
            rel_y: 0.5,
        });
    }
    for chord in [
        "Alt+F4",
        "Ctrl+Q",
        "Ctrl+W",
        "Ctrl+S",
        "Ctrl+Shift+S",
        "Del",
    ] {
        reject(ui_hotkey(chord));
    }
    for (rel_x, rel_y) in [
        (0.99, 0.01),
        (0.4, 0.0),
        (-0.1, 0.4),
        (1.1, 0.2),
        (0.6, f32::NAN),
    ] {
        reject(UIAction::ClickElement {
            label: "Sculpting".into(),
            rel_x,
            rel_y,
        });
    }
    assert!(backend.events().is_empty());
}

fn run_learned_route(tag: &str, diversion: bool) -> Vec<MotorKey> {
    let root = unique_motor_lab_dir(tag);
    let cfg = ui_config(&root);
    let image = ui_fixture("Image Editor");
    let object = ui_fixture("Object Mode");
    let sculpt = ui_fixture("Sculpt Mode");
    let mut graph = UIStateGraph::new("blender");
    graph.record_transition(&image, &ui_hotkey("Shift+F5"), &object);
    graph.record_transition(&object, &ui_hotkey("Ctrl+Tab"), &sculpt);
    let edit = ui_fixture("Edit Mode");
    let mut frames = vec!["Image Editor", "Object Mode", "Sculpt Mode"];
    if diversion {
        graph.record_transition(&edit, &ui_hotkey("Tab"), &object);
        // The learned destination is Object Mode. The first actual observation is Image Editor.
        frames.insert(0, "Edit Mode");
    }
    graph.save(&cfg.lab_root).unwrap();
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(frames);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let (end, steps) = motor.navigate_sculpt(&cage, &cfg, None).unwrap();
    assert_eq!(end.detected_mode, UIMode::SculptMode);
    assert_eq!(steps, if diversion { 3 } else { 2 });
    let saved = UIStateGraph::load(&cfg.lab_root, "blender").unwrap();
    assert_eq!(saved.attempts(&image.state_id, &ui_hotkey("Shift+F5")), 2);
    assert_eq!(saved.attempts(&object.state_id, &ui_hotkey("Ctrl+Tab")), 2);
    if diversion {
        assert_eq!(saved.attempts(&edit.state_id, &ui_hotkey("Tab")), 2);
        assert_eq!(saved.edge_count(), 4);
    }
    assert!(!backend
        .events()
        .iter()
        .any(|e| matches!(e, MockMotorEvent::MouseDown(_))));
    fs::remove_dir_all(root).unwrap();
    backend
        .events()
        .into_iter()
        .filter_map(|e| match e {
            MockMotorEvent::KeyDown(k) => Some(k),
            _ => None,
        })
        .collect()
}

#[test]
fn adversarial_v390_test_2_recover_image_editor_to_sculpt_mode() {
    use MotorKey::*;
    assert_eq!(run_learned_route("ui_route", false), [Shift, F5, Ctrl, Tab]);
}

#[test]
fn adversarial_v390_test_3_replan_after_unexpected_image_editor() {
    use MotorKey::*;
    assert_eq!(
        run_learned_route("ui_replan", true),
        [Tab, Shift, F5, Ctrl, Tab]
    );
}

#[test]
fn adversarial_v390_test_4_resize_relocalizes_click_by_ocr_then_relative_position() {
    let small = WindowCage::from_client_rect(
        12345,
        "Blender 5.3",
        ScreenRect {
            left: 0,
            top: 0,
            right: 1000,
            bottom: 800,
        },
        CageMargins::default(),
    )
    .unwrap();
    let large = make_test_cage();
    let action = UIAction::ClickElement {
        label: "Sculpting".into(),
        rel_x: 0.25,
        rel_y: 0.25,
    };
    let mut graph = UIStateGraph::new("blender");
    let object = ui_fixture("Object Mode");
    graph.record_transition(&object, &action, &ui_fixture("Sculpt Mode"));
    let route = graph
        .find_path(&object.state_id, |m| *m == UIMode::SculptMode)
        .unwrap();
    let learned = &route[0];
    assert_eq!(learned.resolve_click(&[], &small), Some((250, 200)));
    assert_eq!(learned.resolve_click(&[], &large), Some((500, 305)));
    let mut visible = [UIElement {
        label: "SCULPTING".into(),
        nx: 0.5,
        ny: 0.5,
    }];
    assert_eq!(learned.resolve_click(&visible, &large), Some((900, 530)));
    visible[0].ny = 0.01;
    assert_eq!(learned.resolve_click(&visible, &large), None);
}

#[test]
fn adversarial_v390_test_5_same_state_penalizes_action_without_false_edge() {
    let root = unique_motor_lab_dir("ui_no_change");
    let cfg = ui_config(&root);
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Image Editor"; 3]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let state = ui_fixture("Image Editor");
    let first = UIStateGraph::new("blender")
        .select_exploration_action(&state, &state.ocr_elements, &cage, None)
        .unwrap();
    motor
        .explore_app_ui("blender", 2, None, &cfg, None)
        .unwrap();
    let graph = UIStateGraph::load(&cfg.lab_root, "blender").unwrap();
    assert_eq!(graph.state_count(), 1);
    assert_eq!(graph.edge_count(), 0);
    assert_eq!(graph.attempts(&state.state_id, &first), 1);
    assert!(graph
        .find_path(&state.state_id, |m| *m == UIMode::SculptMode)
        .is_none());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn adversarial_v390_test_6_lab_only_and_kill_releases_modifier_mid_action() {
    let root = unique_motor_lab_dir("ui_kill");
    let cfg = ui_config(&root);
    let production = root.join("knowledge");
    let mut graph = UIStateGraph::new("blender");
    assert!(graph.save(&production).is_err());
    graph.record_transition(
        &ui_fixture("Image Editor"),
        &ui_hotkey("Shift+F5"),
        &ui_fixture("Object Mode"),
    );
    graph.save(&cfg.lab_root).unwrap();
    let path = cfg.lab_root.join("ui_graphs/blender.json");
    let before = fs::read(&path).unwrap();
    let flag = Arc::new(AtomicBool::new(false));
    let stop = TripleKillSwitch::new(Arc::clone(&flag));
    let mut backend = MockMotorBackend::with_cage(make_test_cage());
    backend.kill_on_key = Some((MotorKey::Shift, flag));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Image Editor", "Object Mode"]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    assert!(matches!(
        motor.explore_app_ui("blender", 2, Some("object_mode"), &cfg, None),
        Err(MotorError::KillSwitchTriggered { .. })
    ));
    let events = backend.events();
    assert!(events.ends_with(&[
        MockMotorEvent::KeyDown(MotorKey::Shift),
        MockMotorEvent::KeyUp(MotorKey::Shift)
    ]));
    assert!(!events.contains(&MockMotorEvent::KeyDown(MotorKey::F5)));
    assert_eq!(fs::read(path).unwrap(), before);
    assert!(!production.exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v390_corner_and_user_motion_stop_exploration_before_press() {
    let root = unique_motor_lab_dir("ui_pointer_stop");
    let cfg = ui_config(&root);
    for corner in [true, false] {
        let mut backend = MockMotorBackend::with_cage(make_test_cage());
        backend.kill_on_move_index = Some((
            1,
            Arc::new(move |b| {
                let mut cursor = b.cursor.lock().unwrap();
                *cursor = if corner {
                    (5, 5)
                } else {
                    (cursor.0 + 200, cursor.1)
                };
            }),
        ));
        let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Object Mode"]);
        let motor = MotorAdapter3D::new(&backend, &capture, &stop);
        let result = motor.explore_app_ui("blender", 1, None, &cfg, None);
        assert!(matches!(
            result,
            Err(MotorError::KillSwitchTriggered { .. })
        ));
        assert!(matches!(
            (corner, stop.last_reason()),
            (true, Some(KillSwitchReason::CornerEscape { .. }))
                | (false, Some(KillSwitchReason::UserInterference { .. }))
        ));
        assert!(!backend
            .events()
            .iter()
            .any(|e| matches!(e, MockMotorEvent::MouseDown(_) | MockMotorEvent::KeyDown(_))));
        assert!(!cfg.lab_root.join("ui_graphs/blender.json").exists());
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v390_disabling_navigation_never_bypasses_the_sculpt_gate() {
    let root = unique_motor_lab_dir("gate_390");
    let mut cfg = ui_config(&root);
    cfg.auto_setup_workspace = false;
    for text in [
        "Object Mode",
        "Sculpt Mode | Cancel",
        "Sculpt Mode | Armature.004",
    ] {
        let backend = MockMotorBackend::with_cage(make_test_cage());
        let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let capturer = SequenceCapturer::new(vec![]).with_hud_texts(vec![text]);
        let motor = MotorAdapter3D::new(&backend, &capturer, &stop);
        assert!(matches!(
            motor.run_practice_session(&cfg, None),
            Err(MotorError::SculptModeNotConfirmed { .. })
        ));
        assert_eq!(backend.events(), vec![MockMotorEvent::Focus]);
        assert!(!cfg.lab_root.join("shards").exists());
    }
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v390_recovery_budget_and_recheck_before_blind_fallback() {
    let root = unique_motor_lab_dir("budget_390");
    let cfg = ui_config(&root);
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capturer = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Object Mode"]);
    let motor = MotorAdapter3D::new(&backend, &capturer, &stop);
    let (end, steps) = motor.navigate_sculpt(&cage, &cfg, None).unwrap();
    assert_eq!(steps, 8);
    assert_eq!(end.detected_mode, UIMode::ObjectMode);
    let history = UIStateGraph::load(&cfg.lab_root, "blender").unwrap();
    assert_eq!(history.edge_count(), 0);
    assert_eq!(history.state_count(), 1);
    let action = UIAction::ClickElement {
        label: "Sculpt Mode".into(),
        rel_x: 0.6,
        rel_y: 0.5,
    };
    let conflict = UIElement {
        label: "Delete".into(),
        nx: 0.6,
        ny: 0.5,
    };
    assert!(action.resolve_click(&[conflict], &cage).is_none());
    assert!(cfg.lab_root.join("logs").is_dir());
    assert!(!root.join("knowledge").exists());
    fs::remove_dir_all(root).unwrap();
}

#[test]
fn v390_cancel_after_sculpt_hud_never_starts_live_cycles() {
    let root = unique_motor_lab_dir("post_probe_390");
    let cfg = ui_config(&root);
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capturer = SequenceCapturer::new(vec![
        render_silhouette_frame(15, false, 0.75),
        render_silhouette_frame(0, false, 1.0),
    ])
    // Initial state, header after hover, then lost mode after the probe.
    .with_hud_texts(vec!["Sculpt Mode", "Sculpt Mode", "Object Mode"]);
    let motor = MotorAdapter3D::new(&backend, &capturer, &stop);
    assert!(
        matches!(motor.run_practice_session(&cfg,None),Err(MotorError::SculptModeNotConfirmed{probe_pixel_delta,..}) if probe_pixel_delta>0.0)
    );
    assert_eq!(backend.undo_count(), 0);
    assert!(!cfg.lab_root.join("shards").exists());
    fs::remove_dir_all(root).unwrap();
}

fn ui_move_targets(backend: &MockMotorBackend) -> Vec<(i32, i32)> {
    backend
        .events()
        .into_iter()
        .filter_map(|e| match e {
            MockMotorEvent::MoveZone(CageZone::FullApp, x, y) => Some((x, y)),
            _ => None,
        })
        .collect()
}

#[test]
fn v391_compact_workspace_tab_needs_fresh_row_evidence() {
    let cage = make_test_cage();
    let tab = UIAction::ClickElement {
        label: "sculpti".into(),
        rel_x: 0.53,
        rel_y: 0.014,
    };
    let elements = [
        UIElement {
            label: "Sculp".into(),
            nx: 0.53,
            ny: 0.014,
        },
        UIElement {
            label: "Modeling".into(),
            nx: 0.44,
            ny: 0.014,
        },
    ];
    assert!(tab.resolve_click(&elements, &cage).is_some());
    assert!(tab.resolve_click(&elements[..1], &cage).is_none());
    assert!(tab.resolve_click(&elements[1..], &cage).is_none());
    for (x, y) in [(0.99, 0.014), (0.53, 0.0), (0.53, 0.006), (0.53, 0.72)] {
        let mut unsafe_point = elements.clone();
        unsafe_point[0].nx = x;
        unsafe_point[0].ny = y;
        unsafe_point[1].ny = y;
        assert!(tab.resolve_click(&unsafe_point, &cage).is_none());
    }
}

#[test]
fn adversarial_v391_test_3_edit_selector_then_sculpt_menu_item(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("dropdown391");
    let cfg = ui_config(&root);
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![
        "edit mode@0.12,0.08",
        "edit mode@0.12,0.08|Object Mode@0.13,0.18|Sculpt Mode@0.13,0.27",
        "Sculpt Mode@0.12,0.08",
    ]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let (end, steps) = motor.navigate_sculpt(&cage, &cfg, None)?;
    assert_eq!((end.detected_mode, steps), (UIMode::SculptMode, 2));
    assert_eq!(ui_move_targets(&backend), [(292, 152), (308, 323)]);
    let graph = UIStateGraph::load(&cfg.lab_root, "blender")?;
    assert_eq!((graph.state_count(), graph.edge_count()), (3, 2));
    let to_menu = graph
        .find_path("blender::EditMode", |m| *m == UIMode::ModeMenuOpen)
        .expect("selector must open a distinct menu");
    let to_sculpt = graph
        .find_path("blender::ModeMenuOpen", |m| *m == UIMode::SculptMode)
        .expect("Sculpt Mode must be selected from the menu");
    assert!(
        matches!(to_menu.as_slice(), [UIAction::ClickElement {label, ..}] if label == "edit mode")
    );
    assert!(
        matches!(to_sculpt.as_slice(), [UIAction::ClickElement {label, ..}] if label == "sculpt mode")
    );
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v391_test_4_half_screen_prioritizes_clipped_sculpt_tab(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("clipped391");
    let cfg = ui_config(&root);
    let cage = WindowCage::from_client_rect(
        1001,
        "Blender 5.3",
        ScreenRect {
            left: 960,
            top: 0,
            right: 1920,
            bottom: 900,
        },
        CageMargins::default(),
    )?;
    let backend = MockMotorBackend::with_cage(cage);
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![
        "Object Mode@0.11,0.08|Layout@0.34,0.05|Sculpti@0.76,0.05",
        "Sculpt Mode@0.11,0.08",
    ]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    motor.explore_app_ui("blender", 1, Some("sculpt_mode"), &cfg, None)?;
    assert_eq!(ui_move_targets(&backend), [(1689, 45)]);
    let graph = UIStateGraph::load(&cfg.lab_root, "blender")?;
    let path = graph
        .find_path("blender::ObjectMode", |m| *m == UIMode::SculptMode)
        .expect("the tab alone must not confirm Sculpt Mode before the click");
    assert!(matches!(path.as_slice(), [UIAction::ClickElement {label, ..}] if label == "sculpti"));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn adversarial_v391_test_5_lab_only_blacklist_and_ctrl_tab_abort(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("guard391");
    let cfg = ui_config(&root);
    let mut cage = make_test_cage();
    cage.window_title = "busto.blend - Blender 5.3".into();
    let flag = Arc::new(AtomicBool::new(false));
    let stop = TripleKillSwitch::new(Arc::clone(&flag));
    let mut backend = MockMotorBackend::with_cage(cage.clone());
    backend.kill_on_key = Some((MotorKey::Ctrl, flag));
    let hands = MotorHands::new(&backend, &stop);
    let object = ui_fixture("Object Mode");
    for label in [
        "Delete Sculpt Mode",
        "Save Sculpti",
        "New Sculpt",
        "Close Sculpting",
    ] {
        let action = UIAction::ClickElement {
            label: label.into(),
            rel_x: 0.35,
            rel_y: 0.08,
        };
        assert!(!is_action_safe(
            &action,
            &cage.window_title,
            cage.full_app_rect
        ));
        assert!(send(&hands, &cage, &object, &action).is_err());
    }
    assert!(backend.events().is_empty());
    let mut graph = UIStateGraph::new("blender");
    graph.record_transition(&object, &ui_hotkey("Ctrl+Tab"), &ui_fixture("Sculpt Mode"));
    assert!(graph.save(&root.join("knowledge")).is_err());
    graph.save(&cfg.lab_root)?;
    let file = cfg.lab_root.join("ui_graphs/blender.json");
    let before = fs::read(&file)?;
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Object Mode", "Sculpt Mode"]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    assert!(matches!(
        motor.explore_app_ui("blender", 2, Some("sculpt_mode"), &cfg, None),
        Err(MotorError::KillSwitchTriggered {
            reason: KillSwitchReason::CtrlC
        })
    ));
    let events = backend.events();
    assert!(events.ends_with(&[
        MockMotorEvent::KeyDown(MotorKey::Ctrl),
        MockMotorEvent::KeyUp(MotorKey::Ctrl)
    ]));
    assert!(!events.contains(&MockMotorEvent::KeyDown(MotorKey::Tab)));
    assert_eq!(fs::read(file)?, before);
    assert!(!root.join("knowledge").exists());
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v391_failed_selector_not_repeated_even_if_all_other_actions_cost_more(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("loop391");
    let cfg = ui_config(&root);
    let edit = ui_fixture("Edit Mode");
    let mut history = UIStateGraph::new("blender");
    for chord in [
        "Esc", "Shift+F5", "Ctrl+Tab", "Tab", "Numpad1", "Numpad3", "Numpad7",
    ] {
        for _ in 0..3 {
            history.record_transition(&edit, &ui_hotkey(chord), &edit);
        }
    }
    history.save(&cfg.lab_root)?;
    let backend = MockMotorBackend::with_cage(make_test_cage());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec!["Edit Mode"; 3]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    motor.explore_app_ui("blender", 2, Some("sculpt_mode"), &cfg, None)?;
    let events = backend.events();
    let presses: Vec<_> = events
        .iter()
        .filter(|e| matches!(e, MockMotorEvent::MouseDown(_) | MockMotorEvent::KeyDown(_)))
        .collect();
    assert!(matches!(
        presses.as_slice(),
        [
            MockMotorEvent::MouseDown(MotorButton::Left),
            MockMotorEvent::KeyDown(_),
            ..
        ]
    ));
    let graph = UIStateGraph::load(&cfg.lab_root, "blender")?;
    assert_eq!((graph.state_count(), graph.edge_count()), (1, 0));
    fs::remove_dir_all(root)?;
    Ok(())
}

#[test]
fn v391_ctrl_tab_reobserves_center_pie_before_confirming_sculpt(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("pie391");
    let cfg = ui_config(&root);
    let mut graph = UIStateGraph::new("blender");
    // A known direct shortcut now opens Blender's pie menu instead.
    graph.record_transition(
        &ui_fixture("Object Mode"),
        &ui_hotkey("Ctrl+Tab"),
        &ui_fixture("Sculpt Mode"),
    );
    graph.save(&cfg.lab_root)?;
    let cage = make_test_cage();
    let backend = MockMotorBackend::with_cage(cage.clone());
    let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
    let capture = SequenceCapturer::new(vec![]).with_hud_texts(vec![
        "Object Mode",
        "Object Mode@0.12,0.08|Edit Mode@0.32,0.52|Sculpt Mode@0.55,0.46",
        "Sculpt Mode@0.12,0.08",
    ]);
    let motor = MotorAdapter3D::new(&backend, &capture, &stop);
    let (end, steps) = motor.navigate_sculpt(&cage, &cfg, None)?;
    assert_eq!((end.detected_mode, steps), (UIMode::SculptMode, 2));
    assert!(backend.events().windows(2).any(|keys| keys
        == [
            MockMotorEvent::KeyDown(MotorKey::Ctrl),
            MockMotorEvent::KeyDown(MotorKey::Tab)
        ]));
    assert_eq!(ui_move_targets(&backend).last(), Some(&(979, 494)));
    let graph = UIStateGraph::load(&cfg.lab_root, "blender")?;
    assert!(graph.contains_state("blender::ModeMenuOpen"));
    fs::remove_dir_all(root)?;
    Ok(())
}

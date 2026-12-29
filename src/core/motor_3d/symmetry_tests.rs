// Synthetic pixels are delivered only through the real header capture path.
// Like Blender, the mock changes X only after a click in its precise cell.
struct SymmetryFrame394<'a> {
    mesh: SequenceCapturer,
    backend: &'a MockMotorBackend,
    already_active: bool,
    accepts_click: bool,
    has_divider: bool,
}

impl ViewportCapturer for SymmetryFrame394<'_> {
    fn capture_viewport(&self, cage: &WindowCage) -> Result<RgbImage, MotorError> {
        self.mesh.capture_viewport(cage)
    }

    fn inspect_mode_hud_override(&self) -> Option<String> {
        Some(SCULPT_392.into())
    }

    fn capture_app_subrect(
        &self,
        cage: &WindowCage,
        rect: ScreenRect,
    ) -> Result<Option<RgbImage>, MotorError> {
        if rect == cage.viewport_rect {
            return Ok(None);
        }
        let mut img = RgbImage::from_pixel(rect.width() as u32, rect.height() as u32, Rgb([54; 3]));
        let (cx, cy) = (img.width() / 2, img.height() / 2);
        let events = self.backend.events();
        let clicked = events.windows(2).any(|pair| {
            pair == [
                MockMotorEvent::MoveZone(
                    CageZone::FullApp,
                    rect.left + cx as i32,
                    rect.top + cy as i32,
                ),
                MockMotorEvent::MouseDown(MotorButton::Left),
            ]
        });
        let active = self.already_active || (self.accepts_click && clicked);
        let ink = Rgb([234; 3]);
        let blue = Rgb([71, 114, 179]);
        for y in cy - 9..=cy + 9 {
            for x in cx - 9..=cx + 9 {
                img.put_pixel(x, y, if active { blue } else { Rgb([85; 3]) });
                // Active Y next to X is never evidence of active X.
                img.put_pixel(x + 20, y, blue);
            }
            if self.has_divider && y % 4 != 0 {
                img.put_pixel(cx - 22, y, ink);
            }
        }
        for n in 0..=8 {
            let y = cy - 4 + n;
            img.put_pixel(cx - 4 + n, y, ink);
            img.put_pixel(cx + 4 - n, y, ink);
            img.put_pixel(cx + 20 - 4 + n.min(4), y, ink);
            img.put_pixel(cx + 20 + 4 - n.min(4), y, ink);
            img.put_pixel(cx + 40 + 4 - n, y, ink);
            img.put_pixel(cx + 40 - 4 + n, cy - 4, ink);
            img.put_pixel(cx + 40 - 4 + n, cy + 4, ink);
        }
        Ok(Some(img))
    }
}

#[test]
fn adversarial_v394_test_4_symmetry_requires_a_verified_blue_x(
) -> Result<(), Box<dyn std::error::Error>> {
    let root = unique_motor_lab_dir("symmetry394");
    let cfg = ui_config(&root);
    let cage = unsaved_cube_cage();
    for (already_active, accepts_click, has_divider, expected, clicks) in [
        (false, true, true, true, 1),
        (false, false, true, false, 1),
        (true, true, true, true, 0),
        (false, true, false, false, 0),
    ] {
        let backend = MockMotorBackend::with_cage(cage.clone());
        let stop = TripleKillSwitch::new(Arc::new(AtomicBool::new(false)));
        let hands = MotorHands::new(&backend, &stop);
        let capture = SymmetryFrame394 {
            mesh: SequenceCapturer::new(vec![shifted_mesh393(0), shifted_mesh393(20)]),
            backend: &backend,
            already_active,
            accepts_click,
            has_divider,
        };
        let setup = MotorAdapter3D::new(&backend, &capture, &stop)
            .setup_sculpt_workspace(&cage, &hands, &cfg, None)?;
        assert_eq!(setup.symmetry_x_requested, expected);
        let events = backend.events();
        assert_eq!(
            events
                .windows(2)
                .filter(|pair| matches!(
                    pair,
                    [
                        MockMotorEvent::MoveZone(CageZone::FullApp, ..),
                        MockMotorEvent::MouseDown(MotorButton::Left)
                    ]
                ))
                .count(),
            clicks
        );
        assert!(!events.contains(&MockMotorEvent::KeyDown(MotorKey::KeyX)));
    }
    fs::remove_dir_all(root)?;
    Ok(())
}

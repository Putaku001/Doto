//! **Real 3D Motor Hands (`hands.rs`)**
//!
//! Smooth human-like motor primitives over Blender's 3D viewport using Win32 `SendInput`:
//! - Quadratic Bézier interpolated `sculpt_stroke(p0, p1, p2, carve)` (LMB or `Ctrl+LMB`)
//! - Blender 5.3 sculpt brushes and temporary, guarded Shift+LMB smoothing
//! - Orthographic view & controlled middle-mouse orbit (`Numpad 1/3/7`, MMB drag)
//! - Real `Ctrl+Z` `undo()` with frame-settle pause
//! - Strict `Drop` RAII guard (`PressedInputGuard`) guaranteeing ZERO stuck keys/mouse buttons
//!   even if the kill-switch fires mid-stroke!

use crate::core::motor_3d::window_cage::{
    CageMargins, CageZone, KillSwitchReason, MotorError, TripleKillSwitch, ViewportCage, WindowCage,
};
use serde::{Deserialize, Serialize};

/// Virtual key subset used by Blender Sculpt Mode & full UI navigation (`Core.3.8.2-lab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorKey {
    Ctrl,
    Shift,
    Alt,
    Tab,
    F3,
    F5,
    KeyA,
    KeyC,
    KeyD,
    KeyF,
    KeyG,
    KeyI,
    KeyQ,
    KeyR,
    KeyS,
    KeyV,
    KeyX,
    KeyZ,
    Numpad1,
    Numpad3,
    Numpad7,
    Up,
    Down,
    Left,
    Right,
    Escape,
    Enter,
    Space,
    Backspace,
    NumpadDecimal,
    LeftBracket,
    RightBracket,
    Digit0,
    Digit4,
    Period,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MotorButton {
    Left,
    Middle,
    Right,
}

/// Real Sculpt Mode brush / parameter hotkey actions in Blender.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SculptBrush {
    Grab,
    Smooth,
    Clay,
    Draw,
    Inflate,
    Crease,
    Radius,
    Strength,
}

impl SculptBrush {
    pub fn label(self) -> &'static str {
        match self {
            Self::Grab => "Grab",
            Self::Smooth => "Smooth",
            Self::Clay => "Clay Strips",
            Self::Draw => "Draw",
            Self::Inflate => "Inflate",
            Self::Crease => "Crease Polish",
            Self::Radius => "Radio",
            Self::Strength => "Fuerza",
        }
    }
}

/// Viewport orientation primitives.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ViewportAngle {
    Front,
    Profile,
    Top,
    OrbitDrag { dx_norm: f32, dy_norm: f32 },
}

impl ViewportAngle {
    pub fn label(self) -> &'static str {
        match self {
            Self::Front => "frente",
            Self::Profile => "perfil",
            Self::Top => "superior",
            Self::OrbitDrag { .. } => "orbita",
        }
    }
}

/// Recorded metrics for a single executed sculpt stroke.
#[derive(Debug, Clone, PartialEq)]
pub struct StrokeTelemetry {
    pub points_executed: usize,
    pub carve: bool,
    pub start_px: (i32, i32),
    pub end_px: (i32, i32),
}

/// Hardware/OS abstraction boundary so production uses real Win32 `SendInput`
/// while unit/integration tests use a deterministic in-memory backend (zero real cursor movement!).
pub trait MotorBackend: Send + Sync {
    fn locate_viewport(&self, margins: CageMargins) -> Result<WindowCage, MotorError>;
    fn restore_minimized_viewport(&self, margins: CageMargins) -> Result<WindowCage, MotorError> {
        self.locate_viewport(margins)
    }
    fn focus_viewport(&self, cage: &WindowCage) -> Result<(), MotorError>;
    fn is_viewport_foreground(&self, cage: &WindowCage) -> bool;
    /// Native backends can reject covered points and physical modifiers held
    /// by the user before injecting a navigation chord or a click.
    fn check_ui_target(&self, cage: &WindowCage, point: (i32, i32)) -> bool {
        cage.contains_app_point(point.0, point.1) && self.is_viewport_foreground(cage)
    }
    fn cursor_pos(&self) -> Option<(i32, i32)>;
    fn move_cursor_in_zone(
        &self,
        cage: &WindowCage,
        zone: CageZone,
        x: i32,
        y: i32,
    ) -> Result<(i32, i32), MotorError>;
    fn move_cursor_clamped(
        &self,
        cage: &WindowCage,
        x: i32,
        y: i32,
    ) -> Result<(i32, i32), MotorError> {
        self.move_cursor_in_zone(cage, CageZone::Viewport, x, y)
    }
    fn mouse_down(&self, button: MotorButton) -> Result<(), MotorError>;
    fn mouse_up(&self, button: MotorButton) -> Result<(), MotorError>;
    fn key_down(&self, key: MotorKey) -> Result<(), MotorError>;
    fn key_up(&self, key: MotorKey) -> Result<(), MotorError>;
    fn type_unicode_char(&self, ch: char) -> Result<(), MotorError>;
    fn sleep_ms(&self, ms: u64);
}

/// RAII safety guard tracking all currently held keys & mouse buttons.
/// On `Drop` (including early kill-switch abort or panic), releases EVERY held button and key
/// in strict reverse order so `Ctrl`, `Shift`, or `LMB` can NEVER remain stuck!
pub struct PressedInputGuard<'a, B: MotorBackend + ?Sized> {
    backend: &'a B,
    held_buttons: Vec<MotorButton>,
    held_keys: Vec<MotorKey>,
}

impl<'a, B: MotorBackend + ?Sized> PressedInputGuard<'a, B> {
    pub fn new(backend: &'a B) -> Self {
        Self {
            backend,
            held_buttons: Vec::new(),
            held_keys: Vec::new(),
        }
    }

    pub fn press_key(&mut self, key: MotorKey) -> Result<(), MotorError> {
        self.backend.key_down(key)?;
        self.held_keys.push(key);
        Ok(())
    }

    pub fn press_button(&mut self, button: MotorButton) -> Result<(), MotorError> {
        self.backend.mouse_down(button)?;
        self.held_buttons.push(button);
        Ok(())
    }

    /// Explicitly releases all held inputs (buttons first, then keys LIFO), returning the first error if any.
    pub fn release_all(&mut self) -> Result<(), MotorError> {
        let mut first_err = None;
        while let Some(btn) = self.held_buttons.pop() {
            if let Err(e) = self.backend.mouse_up(btn) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        while let Some(key) = self.held_keys.pop() {
            if let Err(e) = self.backend.key_up(key) {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
        }
        match first_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl<B: MotorBackend + ?Sized> Drop for PressedInputGuard<'_, B> {
    fn drop(&mut self) {
        // Emergency cleanup guarantee: never leave any mouse button or modifier key stuck!
        if let Err(err) = self.release_all() {
            eprintln!("Error liberando entradas de emergencia: {err}");
        }
    }
}

/// Evaluates a smooth quadratic Bézier curve `B(t) = (1-t)^2 P0 + 2(1-t)t P1 + t^2 P2`
/// clamped strictly inside `cage.safe_rect` at every step.
pub fn quadratic_bezier_clamped_points(
    cage: &ViewportCage,
    p0: (f32, f32),
    p1: (f32, f32),
    p2: (f32, f32),
    steps: usize,
) -> Vec<(i32, i32)> {
    let steps = steps.clamp(4, 48);
    let s0 = cage.norm_to_screen(p0.0, p0.1);
    let s1 = cage.norm_to_screen(p1.0, p1.1);
    let s2 = cage.norm_to_screen(p2.0, p2.1);

    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f32 / steps as f32;
        let omt = 1.0 - t;
        let fx = omt * omt * (s0.0 as f32) + 2.0 * omt * t * (s1.0 as f32) + t * t * (s2.0 as f32);
        let fy = omt * omt * (s0.1 as f32) + 2.0 * omt * t * (s1.1 as f32) + t * t * (s2.1 as f32);
        pts.push(cage.clamp_point(fx.round() as i32, fy.round() as i32));
    }
    pts
}

/// RAII guard clearing `TripleKillSwitch::expected_cursor` on any exit path (normal or early abort).
struct ExpectedCursorGuard<'a>(&'a TripleKillSwitch);
impl Drop for ExpectedCursorGuard<'_> {
    fn drop(&mut self) {
        self.0.set_expected_cursor(None);
    }
}

/// RAII guard ensuring Blender's modal brush-resize (`F` / `Shift+F`) is ALWAYS cancelled with `Escape`
/// on any early error/abort path unless explicitly disarmed after `LMB` confirmation.
struct ModalEscapeGuard<'a, B: MotorBackend + ?Sized> {
    backend: &'a B,
    armed: bool,
}

impl<'a, B: MotorBackend + ?Sized> ModalEscapeGuard<'a, B> {
    fn arm(backend: &'a B) -> Self {
        Self {
            backend,
            armed: true,
        }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl<B: MotorBackend + ?Sized> Drop for ModalEscapeGuard<'_, B> {
    fn drop(&mut self) {
        if self.armed {
            let mut g = PressedInputGuard::new(self.backend);
            if g.press_key(MotorKey::Escape).is_ok() {
                self.backend.sleep_ms(16);
            }
            if let Err(err) = g.release_all() {
                eprintln!("Error al cancelar el operador: {err}");
            }
        }
    }
}

/// High-level safe motor controller driving Blender's real viewport through `MotorBackend`.
pub struct MotorHands<'a, B: MotorBackend + ?Sized> {
    backend: &'a B,
    kill_switch: &'a TripleKillSwitch,
    stroke_steps: usize,
    step_delay_ms: u64,
}

impl<'a, B: MotorBackend + ?Sized> MotorHands<'a, B> {
    pub fn new(backend: &'a B, kill_switch: &'a TripleKillSwitch) -> Self {
        Self {
            backend,
            kill_switch,
            stroke_steps: 16,
            step_delay_ms: 14,
        }
    }

    pub fn with_pacing(mut self, stroke_steps: usize, step_delay_ms: u64) -> Self {
        self.stroke_steps = stroke_steps.clamp(4, 48);
        self.step_delay_ms = step_delay_ms;
        self
    }

    fn check_ready(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        let position = self.backend.cursor_pos();
        self.kill_switch.check(position)?;
        if position.is_none() || !self.backend.is_viewport_foreground(cage) {
            self.kill_switch.trip_with(KillSwitchReason::FocusLost);
            return Err(MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::FocusLost,
            });
        }
        Ok(())
    }

    /// A user-held modifier can turn a brush shortcut into a file command.
    /// Check only before the first press, while Doto holds no inputs.
    fn check_parked(&self, cage: &ViewportCage, target: (i32, i32)) -> Result<(), MotorError> {
        self.check_ready(cage)?;
        if self.backend.cursor_pos() != Some(target) || !self.backend.check_ui_target(cage, target)
        {
            self.kill_switch.trip_with(KillSwitchReason::FocusLost);
            return Err(MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::FocusLost,
            });
        }
        Ok(())
    }

    // Blender dispatches sculpt hotkeys to the editor under the pointer.
    // Poll during waits so focus loss, a corner stop or a manual move cancels
    // even a long remesh. No button or modifier is held while settling.
    fn wait_parked(
        &self,
        cage: &ViewportCage,
        point: (i32, i32),
        mut ms: u64,
    ) -> Result<(), MotorError> {
        self.check_parked(cage, point)?;
        while ms > 0 {
            let step = ms.min(10);
            self.backend.sleep_ms(step);
            ms -= step;
            self.check_parked(cage, point)?;
        }
        Ok(())
    }

    fn wait_centered(&self, cage: &ViewportCage, ms: u64) -> Result<(), MotorError> {
        self.wait_parked(cage, cage.norm_to_screen(0.5, 0.5), ms)
    }

    fn hover_center(&self, cage: &ViewportCage, settle_ms: u64) -> Result<(i32, i32), MotorError> {
        let center = cage.norm_to_screen(0.5, 0.5);
        self.hover_viewport(cage, center, settle_ms)?;
        Ok(center)
    }

    /// The caller owns the expected cursor guard through the following input.
    fn hover_viewport(
        &self,
        cage: &ViewportCage,
        point: (i32, i32),
        settle_ms: u64,
    ) -> Result<(), MotorError> {
        self.check_ready(cage)?;
        if !cage.contains_screen_point(point.0, point.1) {
            return Err(MotorError::InvalidConfig(
                "Punto de destino fuera del viewport.".into(),
            ));
        }
        let (x, y) = self.backend.cursor_pos().ok_or_else(|| {
            MotorError::InputFailed("No se pudo leer el cursor del viewport".into())
        })?;
        let start = cage.clamp_point(x, y);
        let steps = if start == point { 1 } else { 8 };
        for i in 1..=steps {
            self.check_ready(cage)?;
            let t = f64::from(i) / f64::from(steps);
            let blend = t * t * (3.0 - 2.0 * t);
            let interp = |a: i32, b: i32| {
                (f64::from(a) * (1.0 - blend) + f64::from(b) * blend).round() as i32
            };
            let target = (interp(start.0, point.0), interp(start.1, point.1));
            if !self.backend.check_ui_target(cage, target) {
                self.kill_switch.trip_with(KillSwitchReason::FocusLost);
                return Err(MotorError::KillSwitchTriggered {
                    reason: KillSwitchReason::FocusLost,
                });
            }
            let pos = self.backend.move_cursor_clamped(cage, target.0, target.1)?;
            self.kill_switch.set_expected_cursor(Some(pos));
            if i < steps {
                self.backend.sleep_ms(8);
                self.check_parked(cage, target)?;
            }
        }
        self.wait_parked(cage, point, settle_ms)
    }

    pub(super) fn settle_viewport(&self, cage: &ViewportCage, ms: u64) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.hover_center(cage, ms)?;
        Ok(())
    }

    /// A capture or OCR pass may take much longer than a mouse step. Check
    /// the expected position again before moving or issuing the next input.
    pub(super) fn verify_center(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.verify_position(cage, cage.norm_to_screen(0.5, 0.5))
    }

    pub(super) fn verify_position(
        &self,
        cage: &ViewportCage,
        point: (i32, i32),
    ) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.kill_switch.set_expected_cursor(Some(point));
        self.check_parked(cage, point)
    }

    fn capture_point(cage: &ViewportCage) -> (i32, i32) {
        cage.norm_to_screen(0.04, 0.92)
    }

    /// Keep the brush ring at the same peripheral pixel in both frames.
    pub(super) fn park_cursor_for_capture(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.park_capture_point(cage, 120)
    }

    /// Allow the sculpted surface to redraw before measuring a stroke.
    pub(super) fn park_after_stroke(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.park_capture_point(cage, 250)
    }

    fn park_capture_point(&self, cage: &ViewportCage, ms: u64) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.hover_viewport(cage, Self::capture_point(cage), ms)
    }

    pub(super) fn verify_capture_park(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.verify_position(cage, Self::capture_point(cage))
    }

    pub(super) fn refocus_at(
        &self,
        cage: &ViewportCage,
        point: (i32, i32),
    ) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.hover_viewport(cage, point, 120)?;
        let mut guard = PressedInputGuard::new(self.backend);
        guard.press_button(MotorButton::Left)?;
        self.backend.sleep_ms(16);
        guard.release_all()?;
        self.wait_parked(cage, point, 40)
    }

    /// Executes a smooth Bézier sculpt stroke strictly inside `cage.safe_rect`:
    /// - `carve == false`: Left Mouse Button drag (add/pull clay)
    /// - `carve == true`: `Ctrl + Left Mouse Button` drag (carve/indent)
    /// - Guaranteed Drop release of `Left` and `Ctrl` if kill-switch fires at any step!
    pub fn sculpt_stroke(
        &self,
        cage: &ViewportCage,
        p0: (f32, f32),
        p1: (f32, f32),
        p2: (f32, f32),
        carve: bool,
    ) -> Result<StrokeTelemetry, MotorError> {
        self.stroke_with_modifier(cage, [p0, p1, p2], carve.then_some(MotorKey::Ctrl))
    }

    pub(super) fn smooth_stroke(
        &self,
        cage: &ViewportCage,
        path: [(f32, f32); 3],
    ) -> Result<StrokeTelemetry, MotorError> {
        self.stroke_with_modifier(cage, path, Some(MotorKey::Shift))
    }

    fn stroke_with_modifier(
        &self,
        cage: &ViewportCage,
        [p0, p1, p2]: [(f32, f32); 3],
        modifier: Option<MotorKey>,
    ) -> Result<StrokeTelemetry, MotorError> {
        self.check_ready(cage)?;
        let points = quadratic_bezier_clamped_points(cage, p0, p1, p2, self.stroke_steps);
        let start_px = points[0];

        // Position cursor at clamped stroke start before pressing button
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let actual_start = self
            .backend
            .move_cursor_clamped(cage, start_px.0, start_px.1)?;
        self.kill_switch.set_expected_cursor(Some(actual_start));
        self.backend.sleep_ms(22);
        // Re-verify kill-switch & focus AFTER sleep and BEFORE touching Ctrl/LMB!
        self.check_parked(cage, actual_start)?;

        let mut guard = PressedInputGuard::new(self.backend);
        if let Some(key) = modifier {
            guard.press_key(key)?;
            self.backend.sleep_ms(16);
            self.check_ready(cage)?;
        }
        guard.press_button(MotorButton::Left)?;
        self.backend.sleep_ms(18);

        let mut executed = 1usize;
        let mut last_px = actual_start;

        for &(tx, ty) in points.iter().skip(1) {
            // Check kill-switch BEFORE every single step; early return invokes `guard.drop()` -> MouseUp + KeyUp!
            self.check_ready(cage)?;
            let clamped = self.backend.move_cursor_clamped(cage, tx, ty)?;
            self.kill_switch.set_expected_cursor(Some(clamped));
            last_px = clamped;
            executed += 1;
            self.backend.sleep_ms(self.step_delay_ms);
        }

        guard.release_all()?;
        self.backend.sleep_ms(35);

        Ok(StrokeTelemetry {
            points_executed: executed,
            carve: modifier == Some(MotorKey::Ctrl),
            start_px: actual_start,
            end_px: last_px,
        })
    }

    /// Selects a real Blender Sculpt Mode brush or triggers interactive radius/strength hotkey.
    pub fn select_brush(&self, cage: &ViewportCage, brush: SculptBrush) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let parked = self.hover_center(cage, 120)?;

        let mut guard = PressedInputGuard::new(self.backend);
        match brush {
            // S would replace the active brush. Smoothing is always scoped to
            // the lifetime of a single Shift + LMB stroke instead.
            SculptBrush::Smooth => return self.check_parked(cage, parked),
            SculptBrush::Grab
            | SculptBrush::Clay
            | SculptBrush::Draw
            | SculptBrush::Inflate
            | SculptBrush::Crease => {
                if brush == SculptBrush::Crease {
                    guard.press_key(MotorKey::Shift)?;
                    self.backend.sleep_ms(16);
                    self.check_ready(cage)?;
                }
                let key = match brush {
                    SculptBrush::Grab => MotorKey::KeyG,
                    SculptBrush::Inflate => MotorKey::KeyI,
                    SculptBrush::Draw => MotorKey::KeyV,
                    _ => MotorKey::KeyC,
                };
                guard.press_key(key)?;
                self.backend.sleep_ms(28);
            }
            SculptBrush::Radius => {
                guard.press_key(MotorKey::KeyF)?;
                self.backend.sleep_ms(28);
                guard.release_all()?;
                let mut modal_guard = ModalEscapeGuard::arm(self.backend);
                self.check_ready(cage)?;
                // Subtle clamped horizontal nudge + LMB confirm inside viewport
                let nudged = self
                    .backend
                    .move_cursor_clamped(cage, parked.0 + 6, parked.1)?;
                self.kill_switch.set_expected_cursor(Some(nudged));
                self.backend.sleep_ms(20);
                self.check_ready(cage)?;
                guard.press_button(MotorButton::Left)?;
                modal_guard.disarm();
                self.backend.sleep_ms(20);
            }
            SculptBrush::Strength => {
                guard.press_key(MotorKey::Shift)?;
                self.check_ready(cage)?;
                guard.press_key(MotorKey::KeyF)?;
                self.backend.sleep_ms(28);
                guard.release_all()?;
                let mut modal_guard = ModalEscapeGuard::arm(self.backend);
                self.check_ready(cage)?;
                let nudged = self
                    .backend
                    .move_cursor_clamped(cage, parked.0 + 4, parked.1)?;
                self.kill_switch.set_expected_cursor(Some(nudged));
                self.backend.sleep_ms(20);
                self.check_ready(cage)?;
                guard.press_button(MotorButton::Left)?;
                modal_guard.disarm();
                self.backend.sleep_ms(20);
            }
        }
        guard.release_all()?;
        if matches!(
            brush,
            SculptBrush::Grab
                | SculptBrush::Clay
                | SculptBrush::Draw
                | SculptBrush::Inflate
                | SculptBrush::Crease
        ) {
            self.wait_centered(cage, 150)
        } else {
            self.backend.sleep_ms(40);
            self.check_ready(cage)
        }
    }

    /// Centers the pointer for callers positioning a shortcut or a tool.
    pub fn park_cursor_center(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.settle_viewport(cage, 20)
    }

    /// Switches viewport to a real orthographic angle (`Numpad 1/3/7`) or performs a controlled
    /// middle-mouse-button orbit drag strictly inside `cage.safe_rect`.
    pub fn orbit_view(&self, cage: &ViewportCage, view: ViewportAngle) -> Result<(), MotorError> {
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.hover_center(cage, 120)?;

        match view {
            ViewportAngle::Front => {
                let mut guard = PressedInputGuard::new(self.backend);
                guard.press_key(MotorKey::Numpad1)?;
                self.backend.sleep_ms(30);
                guard.release_all()?;
            }
            ViewportAngle::Profile => {
                let mut guard = PressedInputGuard::new(self.backend);
                guard.press_key(MotorKey::Numpad3)?;
                self.backend.sleep_ms(30);
                guard.release_all()?;
            }
            ViewportAngle::Top => {
                let mut guard = PressedInputGuard::new(self.backend);
                guard.press_key(MotorKey::Numpad7)?;
                self.backend.sleep_ms(30);
                guard.release_all()?;
            }
            ViewportAngle::OrbitDrag { dx_norm, dy_norm } => {
                let p0 = (0.5, 0.5);
                let p2 = (
                    (0.5 + dx_norm.clamp(-0.30, 0.30)).clamp(0.15, 0.85),
                    (0.5 + dy_norm.clamp(-0.30, 0.30)).clamp(0.15, 0.85),
                );
                let p1 = ((p0.0 + p2.0) * 0.5, (p0.1 + p2.1) * 0.5);
                let pts = quadratic_bezier_clamped_points(cage, p0, p1, p2, 10);
                let mut guard = PressedInputGuard::new(self.backend);
                guard.press_button(MotorButton::Middle)?;
                self.backend.sleep_ms(18);
                for &(tx, ty) in pts.iter().skip(1) {
                    self.check_ready(cage)?;
                    let clamped = self.backend.move_cursor_clamped(cage, tx, ty)?;
                    self.kill_switch.set_expected_cursor(Some(clamped));
                    self.backend.sleep_ms(self.step_delay_ms);
                }
                guard.release_all()?;
            }
        }
        // Wait >200ms so Blender's default Smooth View (200ms) camera animation settles completely
        // before capturing `before_frame` (prevents false pixel deltas from mid-rotation frames!).
        for _ in 0..26 {
            self.backend.sleep_ms(10);
            self.check_ready(cage)?;
        }
        Ok(())
    }

    /// Sends real `Ctrl+Z` to undo an ineffective or regressive sculpt stroke and waits for viewport settle.
    pub fn undo(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.send_hotkey(cage, &[MotorKey::Ctrl, MotorKey::KeyZ])
    }

    pub(super) fn voxel_remesh(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.send_hotkey(cage, &[MotorKey::Ctrl, MotorKey::KeyR])
    }

    pub(super) fn frame_selected(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.send_hotkey(cage, &[MotorKey::NumpadDecimal])
    }

    /// Keep one continuous hover while growing the brush. Recheck the
    /// pointer, focus, modifiers and kill switch between every two presses.
    pub(super) fn enlarge_brush(&self, cage: &ViewportCage) -> Result<(), MotorError> {
        self.adjust_radius(cage, 5)
    }

    pub(super) fn adjust_radius(&self, cage: &ViewportCage, steps: i32) -> Result<(), MotorError> {
        if !(-6..=6).contains(&steps) {
            return Err(MotorError::InvalidConfig(
                "Ajuste de radio fuera de escala".into(),
            ));
        }
        let key = if steps < 0 {
            MotorKey::LeftBracket
        } else {
            MotorKey::RightBracket
        };
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        self.hover_center(cage, 120)?;
        let mut guard = PressedInputGuard::new(self.backend);
        for _ in 0..steps.unsigned_abs() {
            guard.press_key(key)?;
            self.backend.sleep_ms(16);
            guard.release_all()?;
            self.wait_centered(cage, 40)?;
        }
        Ok(())
    }

    /// Only invoked on a localized Voxel Size field. A click on the numeric
    /// text selects it. Real key events work in Blender's numeric editor.
    pub(super) fn enter_fine_voxel(
        &self,
        cage: &ViewportCage,
        field: (i32, i32),
    ) -> Result<(), MotorError> {
        use MotorKey::*;
        self.navigate_control(cage, field, None)?;
        let _cursor = ExpectedCursorGuard(self.kill_switch);
        self.kill_switch.set_expected_cursor(Some(field));
        for key in [Digit0, Period, Digit0, Digit4, Enter] {
            self.check_parked(cage, field)?;
            self.send_hotkey(cage, &[key])?;
        }
        self.wait_parked(cage, field, 180)
    }

    /// Moves the cursor smoothly to `(x, y)` strictly inside `cage.full_app_rect` without clicking
    /// (used to hover submenus like `File -> New` so Blender opens the submenu cleanly).
    pub fn hover_at(&self, cage: &WindowCage, x: i32, y: i32) -> Result<(i32, i32), MotorError> {
        self.check_ready(cage)?;
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let target = self
            .backend
            .move_cursor_in_zone(cage, CageZone::FullApp, x, y)?;
        self.kill_switch.set_expected_cursor(Some(target));
        self.backend.sleep_ms(35);
        self.check_ready(cage)?;
        Ok(target)
    }

    /// Clicks an absolute screen coordinate strictly clamped inside `cage.full_app_rect`
    /// (allows menus, mode dropdown, toolbar, Properties/Remesh panels; NEVER escapes Blender window!).
    pub fn click_at(&self, cage: &WindowCage, x: i32, y: i32) -> Result<(i32, i32), MotorError> {
        self.check_ready(cage)?;
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let target = self
            .backend
            .move_cursor_in_zone(cage, CageZone::FullApp, x, y)?;
        self.kill_switch.set_expected_cursor(Some(target));
        self.backend.sleep_ms(18);
        self.check_ready(cage)?;

        let mut guard = PressedInputGuard::new(self.backend);
        guard.press_button(MotorButton::Left)?;
        self.backend.sleep_ms(24);
        guard.release_all()?;
        self.backend.sleep_ms(35);
        Ok(target)
    }

    /// Double-clicks an absolute screen coordinate strictly clamped inside `cage.full_app_rect`.
    pub fn double_click_at(
        &self,
        cage: &WindowCage,
        x: i32,
        y: i32,
    ) -> Result<(i32, i32), MotorError> {
        self.check_ready(cage)?;
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let target = self
            .backend
            .move_cursor_in_zone(cage, CageZone::FullApp, x, y)?;
        self.kill_switch.set_expected_cursor(Some(target));
        self.backend.sleep_ms(18);

        for pulse in 0..2 {
            self.check_ready(cage)?;
            let mut guard = PressedInputGuard::new(self.backend);
            guard.press_button(MotorButton::Left)?;
            self.backend.sleep_ms(22);
            guard.release_all()?;
            if pulse == 0 {
                self.backend.sleep_ms(55);
            }
        }
        self.backend.sleep_ms(40);
        Ok(target)
    }

    /// Sends a single key or modifier+key chord (`Esc`, `Tab`, `Ctrl+Tab`, `Alt+Q`, `Ctrl+R`, `F3`, etc.)
    /// with guaranteed Blender foreground focus check and RAII LIFO key release on any abort.
    pub fn send_hotkey(&self, cage: &WindowCage, keys: &[MotorKey]) -> Result<(), MotorError> {
        if keys.is_empty() {
            return Err(MotorError::InvalidConfig(
                "send_hotkey requiere al menos una tecla.".to_string(),
            ));
        }
        use MotorKey::*;
        let settle = match keys {
            [Ctrl, KeyR] => Some(500),
            [Ctrl, KeyZ] | [NumpadDecimal] => Some(250),
            [LeftBracket | RightBracket] => Some(40),
            [KeyG | KeyI | KeyV] | [Shift, KeyC] => Some(150),
            [KeyC | KeyS | KeyF | Numpad1 | Numpad3 | Numpad7] | [Shift, KeyF] => Some(45),
            _ => None,
        };
        let _cursor_guard = settle.map(|_| ExpectedCursorGuard(self.kill_switch));
        if settle.is_some() {
            self.hover_center(cage, 120)?;
        } else {
            self.check_ready(cage)?;
        }
        let mut guard = PressedInputGuard::new(self.backend);
        for (idx, &k) in keys.iter().enumerate() {
            if idx > 0 {
                self.backend.sleep_ms(14);
                self.check_ready(cage)?;
            }
            guard.press_key(k)?;
        }
        self.backend.sleep_ms(32);
        guard.release_all()?;
        if let Some(ms) = settle {
            return self.wait_centered(cage, ms);
        }
        self.backend.sleep_ms(45);
        Ok(())
    }

    /// Executes one prevalidated UI step. Check focus, interference and the
    /// physical window under the pointer before pressing anything.
    pub(super) fn navigate_control(
        &self,
        cage: &WindowCage,
        target: (i32, i32),
        keys: Option<&[MotorKey]>,
    ) -> Result<(), MotorError> {
        self.check_ready(cage)?;
        // The navigator may also issue a view shortcut during recovery.
        if let Some(chord @ [MotorKey::Numpad1 | MotorKey::Numpad3 | MotorKey::Numpad7]) = keys {
            self.send_hotkey(cage, chord)?;
            return self.wait_centered(cage, 250);
        }
        let _cursor_guard = ExpectedCursorGuard(self.kill_switch);
        let blocked = || {
            self.kill_switch.trip_with(KillSwitchReason::FocusLost);
            MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::FocusLost,
            }
        };
        if !self.backend.check_ui_target(cage, target) {
            return Err(blocked());
        }
        let actual =
            self.backend
                .move_cursor_in_zone(cage, CageZone::FullApp, target.0, target.1)?;
        if target != actual {
            return Err(blocked());
        }
        self.kill_switch.set_expected_cursor(Some(actual));
        let poll = |ms| {
            self.backend.sleep_ms(ms);
            self.check_ready(cage)?;
            if self.backend.cursor_pos() != Some(actual) {
                return Err(blocked());
            }
            Ok(())
        };
        poll(16)?;
        self.check_parked(cage, actual)?;
        let mut guard = PressedInputGuard::new(self.backend);
        if let Some(keys) = keys {
            for &key in keys {
                guard.press_key(key)?;
                poll(12)?;
            }
        } else {
            guard.press_button(MotorButton::Left)?;
            poll(16)?;
        }
        guard.release_all()?;
        // A single 250 ms settling period, interruptible every 10 ms.
        for _ in 0..25 {
            poll(10)?;
        }
        Ok(())
    }

    /// Types plain Unicode text into Blender's focused UI input (such as the `F3` Operator Search box)
    /// using native `KEYEVENTF_UNICODE` (100% immune to Japanese / non-US Windows keyboard locales),
    /// polling the triple kill-switch & Blender focus BEFORE every single character with 20 ms pacing.
    pub fn type_text(&self, cage: &WindowCage, text: &str) -> Result<usize, MotorError> {
        let mut typed = 0usize;
        for ch in text.chars() {
            if ch.is_control() {
                continue;
            }
            self.check_ready(cage)?;
            self.backend.type_unicode_char(ch)?;
            typed += 1;
            self.backend.sleep_ms(20);
        }
        Ok(typed)
    }

    /// Executes a Blender operator via `F3` Operator Search (`Core.3.8.1-lab`, locale-immune):
    /// 1. Parks cursor inside viewport center and sends `F3`.
    /// 2. Waits `300 ms` so Blender's F3 search popup opens and acquires keyboard focus.
    /// 3. Clears any previously remembered search text via `Ctrl+A` -> `Backspace` -> `100 ms`.
    /// 4. Types exact UTF-16 Unicode text (`KEYEVENTF_UNICODE`, 20 ms/char), waits `250 ms` to filter.
    /// 5. Sends `Enter` and waits `300 ms` for execution (`ModalEscapeGuard` closes F3 on any abort!).
    pub fn invoke_f3_operator(
        &self,
        cage: &WindowCage,
        operator_query: &str,
    ) -> Result<(), MotorError> {
        let query = operator_query.trim();
        if query.is_empty() {
            return Err(MotorError::InvalidConfig(
                "invoke_f3_operator requiere un nombre de operador no vacio.".to_string(),
            ));
        }
        self.park_cursor_center(cage)?;
        self.send_hotkey(cage, &[MotorKey::F3])?;
        self.backend.sleep_ms(300);

        let mut modal_guard = ModalEscapeGuard::arm(self.backend);
        self.check_ready(cage)?;
        // Clear any stale previous F3 query Blender remembered from earlier runs
        self.send_hotkey(cage, &[MotorKey::Ctrl, MotorKey::KeyA])?;
        self.send_hotkey(cage, &[MotorKey::Backspace])?;
        self.backend.sleep_ms(100);

        self.check_ready(cage)?;
        self.type_text(cage, query)?;
        self.backend.sleep_ms(250);
        self.check_ready(cage)?;
        self.send_hotkey(cage, &[MotorKey::Enter])?;
        modal_guard.disarm();
        self.backend.sleep_ms(300);
        Ok(())
    }

    /// Hardened F3 launcher for `setup_sculpt_workspace` (`Core.3.8.1-lab` Anti-Armature Guardrail):
    /// STRICTLY forbids generic `"Add ..."` searches (which match `Add Armature` first in Blender 5.3!)
    /// and any `"Armature"` query. Only explicit mesh/sculpt operators (e.g. `"UV Sphere"`,
    /// `"Sculpt Mode"`, `"Voxel Remesh"`, `"Symmetrize"`, `"Frame Selected"`) are permitted.
    pub fn invoke_sculpt_f3_operator(
        &self,
        cage: &WindowCage,
        operator_query: &str,
    ) -> Result<(), MotorError> {
        let trimmed = operator_query.trim();
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("add ") || lower == "add" || lower.contains("armature") {
            return Err(MotorError::InvalidConfig(format!(
                "Guardrail anti-Armature: prohibido buscar '{trimmed}' en F3 (usa 'UV Sphere' en lugar de 'Add ...')."
            )));
        }
        self.invoke_f3_operator(cage, trimmed)
    }
}

/// Real Windows Win32 `SendInput` motor backend (`Core.3.8.2-lab`).
#[derive(Debug, Default, Clone, Copy)]
pub struct Win32MotorBackend;

#[cfg(windows)]
impl Win32MotorBackend {
    fn vk_of(key: MotorKey) -> (u16, u32) {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            KEYEVENTF_EXTENDEDKEY, VK_0, VK_4, VK_A, VK_BACK, VK_C, VK_CONTROL, VK_D, VK_DECIMAL,
            VK_DOWN, VK_ESCAPE, VK_F, VK_F3, VK_G, VK_LEFT, VK_MENU, VK_NUMPAD1, VK_NUMPAD3,
            VK_NUMPAD7, VK_OEM_4, VK_OEM_6, VK_OEM_PERIOD, VK_Q, VK_R, VK_RETURN, VK_RIGHT, VK_S,
            VK_SHIFT, VK_SPACE, VK_TAB, VK_UP, VK_X, VK_Z,
        };
        match key {
            MotorKey::Ctrl => (VK_CONTROL, 0),
            MotorKey::Shift => (VK_SHIFT, 0),
            MotorKey::Alt => (VK_MENU, 0),
            MotorKey::Tab => (VK_TAB, 0),
            MotorKey::F3 => (VK_F3, 0),
            MotorKey::F5 => (windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_F5, 0),
            MotorKey::KeyA => (VK_A, 0),
            MotorKey::KeyC => (VK_C, 0),
            MotorKey::KeyD => (VK_D, 0),
            MotorKey::KeyF => (VK_F, 0),
            MotorKey::KeyG => (VK_G, 0),
            MotorKey::KeyI => (windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_I, 0),
            MotorKey::KeyQ => (VK_Q, 0),
            MotorKey::KeyR => (VK_R, 0),
            MotorKey::KeyS => (VK_S, 0),
            MotorKey::KeyV => (windows_sys::Win32::UI::Input::KeyboardAndMouse::VK_V, 0),
            MotorKey::KeyX => (VK_X, 0),
            MotorKey::KeyZ => (VK_Z, 0),
            MotorKey::Numpad1 => (VK_NUMPAD1, 0),
            MotorKey::Numpad3 => (VK_NUMPAD3, 0),
            MotorKey::Numpad7 => (VK_NUMPAD7, 0),
            MotorKey::NumpadDecimal => (VK_DECIMAL, 0),
            MotorKey::LeftBracket => (VK_OEM_4, 0),
            MotorKey::RightBracket => (VK_OEM_6, 0),
            MotorKey::Digit0 => (VK_0, 0),
            MotorKey::Digit4 => (VK_4, 0),
            MotorKey::Period => (VK_OEM_PERIOD, 0),
            MotorKey::Up => (VK_UP, KEYEVENTF_EXTENDEDKEY),
            MotorKey::Down => (VK_DOWN, KEYEVENTF_EXTENDEDKEY),
            MotorKey::Left => (VK_LEFT, KEYEVENTF_EXTENDEDKEY),
            MotorKey::Right => (VK_RIGHT, KEYEVENTF_EXTENDEDKEY),
            MotorKey::Escape => (VK_ESCAPE, 0),
            MotorKey::Enter => (VK_RETURN, 0),
            MotorKey::Space => (VK_SPACE, 0),
            MotorKey::Backspace => (VK_BACK, 0),
        }
    }

    fn send_single(
        input: windows_sys::Win32::UI::Input::KeyboardAndMouse::INPUT,
    ) -> Result<(), MotorError> {
        use std::mem::size_of;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{SendInput, INPUT};
        // SAFETY: Valid single INPUT struct pointer and exact struct size.
        let sent = unsafe { SendInput(1, &input, size_of::<INPUT>() as i32) };
        if sent != 1 {
            return Err(MotorError::InputFailed(
                "SendInput retorno 0 eventos enviados (posible UIPI o sesion bloqueada)."
                    .to_string(),
            ));
        }
        Ok(())
    }
}

#[cfg(windows)]
impl MotorBackend for Win32MotorBackend {
    fn locate_viewport(&self, margins: CageMargins) -> Result<WindowCage, MotorError> {
        crate::core::motor_3d::window_cage::win32_cage::locate_blender_viewport(margins)
    }

    fn check_ui_target(&self, cage: &WindowCage, point: (i32, i32)) -> bool {
        use windows_sys::Win32::Foundation::POINT;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            GetAsyncKeyState, VK_CONTROL, VK_LBUTTON, VK_LWIN, VK_MBUTTON, VK_MENU, VK_RBUTTON,
            VK_RWIN, VK_SHIFT,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{GetAncestor, WindowFromPoint, GA_ROOT};
        if !cage.contains_app_point(point.0, point.1) || !self.is_viewport_foreground(cage) {
            return false;
        }
        // SAFETY: queries use the current desktop, valid VK constants and a
        // screen point. No pointers are dereferenced or retained by Rust.
        unsafe {
            let hwnd = WindowFromPoint(POINT {
                x: point.0,
                y: point.1,
            });
            !hwnd.is_null()
                && GetAncestor(hwnd, GA_ROOT) as isize == cage.hwnd
                && [
                    VK_CONTROL, VK_SHIFT, VK_MENU, VK_LWIN, VK_RWIN, VK_LBUTTON, VK_RBUTTON,
                    VK_MBUTTON,
                ]
                .into_iter()
                .all(|key| GetAsyncKeyState(i32::from(key)) >= 0)
        }
    }

    fn restore_minimized_viewport(&self, margins: CageMargins) -> Result<WindowCage, MotorError> {
        crate::core::motor_3d::window_cage::win32_cage::restore_and_locate_blender_viewport(margins)
    }

    fn focus_viewport(&self, cage: &WindowCage) -> Result<(), MotorError> {
        crate::core::motor_3d::window_cage::win32_cage::focus_hwnd(cage.hwnd)
    }

    fn is_viewport_foreground(&self, cage: &WindowCage) -> bool {
        crate::core::motor_3d::window_cage::win32_cage::is_hwnd_foreground(cage.hwnd)
    }

    fn cursor_pos(&self) -> Option<(i32, i32)> {
        crate::core::motor_3d::window_cage::win32_cage::get_cursor_pos_physical()
    }

    fn move_cursor_in_zone(
        &self,
        cage: &WindowCage,
        zone: CageZone,
        x: i32,
        y: i32,
    ) -> Result<(i32, i32), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_MOVE,
            MOUSEEVENTF_VIRTUALDESK, MOUSEINPUT,
        };
        use windows_sys::Win32::UI::WindowsAndMessaging::{
            GetSystemMetrics, SetCursorPos, SM_CXVIRTUALSCREEN, SM_CYVIRTUALSCREEN,
            SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN,
        };

        // HARD DUAL-CAGE GUARANTEE: clamp strictly inside requested Blender zone BEFORE touching Win32!
        crate::hands::win32::ensure_dpi_aware();
        let (cx, cy) = cage.clamp_in_zone(zone, x, y);

        // SAFETY: Querying virtual desktop bounds and sending clamped absolute coordinates.
        unsafe {
            let vx = GetSystemMetrics(SM_XVIRTUALSCREEN);
            let vy = GetSystemMetrics(SM_YVIRTUALSCREEN);
            let vw = GetSystemMetrics(SM_CXVIRTUALSCREEN).max(1);
            let vh = GetSystemMetrics(SM_CYVIRTUALSCREEN).max(1);

            let abs_x = (((cx - vx) as f64 * 65535.0) / (vw - 1).max(1) as f64)
                .round()
                .clamp(0.0, 65535.0) as i32;
            let abs_y = (((cy - vy) as f64 * 65535.0) / (vh - 1).max(1) as f64)
                .round()
                .clamp(0.0, 65535.0) as i32;

            let input = INPUT {
                r#type: INPUT_MOUSE,
                Anonymous: INPUT_0 {
                    mi: MOUSEINPUT {
                        dx: abs_x,
                        dy: abs_y,
                        mouseData: 0,
                        dwFlags: MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            };
            Self::send_single(input)?;
            if SetCursorPos(cx, cy) == 0 {
                return Err(MotorError::InputFailed(format!(
                    "SetCursorPos: {}",
                    std::io::Error::last_os_error()
                )));
            }
        }
        Ok((cx, cy))
    }

    fn mouse_down(&self, button: MotorButton) -> Result<(), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_MIDDLEDOWN,
            MOUSEEVENTF_RIGHTDOWN, MOUSEINPUT,
        };
        let flag = match button {
            MotorButton::Left => MOUSEEVENTF_LEFTDOWN,
            MotorButton::Middle => MOUSEEVENTF_MIDDLEDOWN,
            MotorButton::Right => MOUSEEVENTF_RIGHTDOWN,
        };
        Self::send_single(INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: 0,
                    dwFlags: flag,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        })
    }

    fn mouse_up(&self, button: MotorButton) -> Result<(), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_MOUSE, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEUP,
            MOUSEEVENTF_RIGHTUP, MOUSEINPUT,
        };
        let flag = match button {
            MotorButton::Left => MOUSEEVENTF_LEFTUP,
            MotorButton::Middle => MOUSEEVENTF_MIDDLEUP,
            MotorButton::Right => MOUSEEVENTF_RIGHTUP,
        };
        Self::send_single(INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx: 0,
                    dy: 0,
                    mouseData: 0,
                    dwFlags: flag,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        })
    }

    fn key_down(&self, key: MotorKey) -> Result<(), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            MapVirtualKeyW, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, MAPVK_VK_TO_VSC,
        };
        let (vk, ext_flag) = Self::vk_of(key);
        // SAFETY: Pure virtual-key to hardware scan-code lookup.
        let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16;
        Self::send_single(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: ext_flag,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        })
    }

    fn key_up(&self, key: MotorKey) -> Result<(), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            MapVirtualKeyW, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP,
            MAPVK_VK_TO_VSC,
        };
        let (vk, ext_flag) = Self::vk_of(key);
        // SAFETY: Pure virtual-key to hardware scan-code lookup.
        let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16;
        Self::send_single(INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: ext_flag | KEYEVENTF_KEYUP,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        })
    }

    fn type_unicode_char(&self, ch: char) -> Result<(), MotorError> {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE,
        };
        let mut units = [0u16; 2];
        for code in ch.encode_utf16(&mut units).iter().copied() {
            Self::send_single(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code,
                        dwFlags: KEYEVENTF_UNICODE,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            })?;
            Self::send_single(INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: 0,
                        wScan: code,
                        dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            })?;
        }
        Ok(())
    }

    fn sleep_ms(&self, ms: u64) {
        if ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}

#[cfg(not(windows))]
impl MotorBackend for Win32MotorBackend {
    fn locate_viewport(&self, _margins: CageMargins) -> Result<WindowCage, MotorError> {
        Err(MotorError::BlenderWindowNotFound(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn focus_viewport(&self, _cage: &WindowCage) -> Result<(), MotorError> {
        Err(MotorError::BlenderWindowNotFound(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn is_viewport_foreground(&self, _cage: &WindowCage) -> bool {
        false
    }
    fn cursor_pos(&self) -> Option<(i32, i32)> {
        None
    }
    fn move_cursor_in_zone(
        &self,
        _cage: &WindowCage,
        _zone: CageZone,
        _x: i32,
        _y: i32,
    ) -> Result<(i32, i32), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn mouse_down(&self, _button: MotorButton) -> Result<(), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn mouse_up(&self, _button: MotorButton) -> Result<(), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn key_down(&self, _key: MotorKey) -> Result<(), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn key_up(&self, _key: MotorKey) -> Result<(), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn type_unicode_char(&self, _ch: char) -> Result<(), MotorError> {
        Err(MotorError::InputFailed(
            "Win32MotorBackend solo disponible en Windows.".to_string(),
        ))
    }
    fn sleep_ms(&self, ms: u64) {
        if ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(ms));
        }
    }
}

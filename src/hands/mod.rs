pub mod bridge;
pub mod shortcuts;
pub mod win32;

use crate::brain::guardrail::check_no_python;
use serde::{Deserialize, Serialize};
use shortcuts::is_blacklisted_hotkey;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use win32::{WinMouseButton, WindowRect};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

impl From<MouseButton> for WinMouseButton {
    fn from(value: MouseButton) -> Self {
        match value {
            MouseButton::Left => WinMouseButton::Left,
            MouseButton::Right => WinMouseButton::Right,
            MouseButton::Middle => WinMouseButton::Middle,
        }
    }
}

/// Safe, declarative Blender GUI action — ZERO Python scripts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum GuiAction {
    FocusBlender,
    F3Command {
        operator: String,
    },
    Hotkey {
        keys: String,
    },
    ClickRel {
        x: f32,
        y: f32,
        #[serde(default = "default_left_button")]
        button: MouseButton,
    },
    DragRel {
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        #[serde(default = "default_left_button")]
        button: MouseButton,
        #[serde(default = "default_drag_ms")]
        duration_ms: u64,
    },
    ScrollRel {
        x: f32,
        y: f32,
        delta: i32,
    },
    TypeText {
        text: String,
    },
    WaitMs {
        ms: u64,
    },
    ResetPracticeScene,
}

fn default_left_button() -> MouseButton {
    MouseButton::Left
}

fn default_drag_ms() -> u64 {
    280
}

#[derive(Debug, Clone)]
pub struct KillSwitch {
    stopped: Arc<AtomicBool>,
    poll_cursor_corner: bool,
}

impl KillSwitch {
    pub fn new(stopped: Arc<AtomicBool>) -> Self {
        Self {
            stopped,
            poll_cursor_corner: true,
        }
    }

    #[cfg(test)]
    pub fn new_without_cursor(stopped: Arc<AtomicBool>) -> Self {
        Self {
            stopped,
            poll_cursor_corner: false,
        }
    }

    pub fn trigger(&self) {
        self.stopped.store(true, Ordering::SeqCst);
    }

    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stopped)
    }

    pub fn reset(&self) {
        self.stopped.store(false, Ordering::SeqCst);
    }

    pub fn is_triggered(&self) -> bool {
        if self.stopped.load(Ordering::SeqCst) {
            return true;
        }
        // Fail-safe corner (0, 0): moving cursor to top-left immediately halts Hands
        if self.poll_cursor_corner {
            if let Some((x, y)) = win32::get_cursor_pos() {
                if x <= 2 && y <= 2 {
                    self.stopped.store(true, Ordering::SeqCst);
                    return true;
                }
            }
        }
        false
    }

    pub fn check(&self) -> Result<(), String> {
        if self.is_triggered() {
            Err(
                "Kill-switch de seguridad activado (Ctrl+C o cursor en esquina (0,0)). Manos detenidas."
                    .to_string(),
            )
        } else {
            Ok(())
        }
    }
}

#[derive(Debug, Clone)]
pub struct Hands {
    kill_switch: KillSwitch,
}

impl Hands {
    pub fn new(kill_switch: KillSwitch) -> Self {
        Self { kill_switch }
    }

    pub fn kill_switch(&self) -> &KillSwitch {
        &self.kill_switch
    }

    pub fn is_blender_running(&self) -> bool {
        win32::find_blender_window().is_some()
    }

    pub fn blender_window_title(&self) -> Option<String> {
        win32::find_blender_window().map(|(_, title)| title)
    }

    /// Brings Blender to foreground and maximizes it.
    pub fn focus_blender(&self) -> Result<WindowRect, String> {
        self.kill_switch.check()?;
        win32::focus_blender_window()
    }

    /// Strict safety gate: NEVER sends keyboard or mouse input unless Blender is the active foreground window
    /// AND the safety kill-switch is clear.
    fn ensure_blender_focused(&self) -> Result<WindowRect, String> {
        self.kill_switch.check()?;
        if !win32::is_blender_foreground() {
            return Err(
                "Seguridad de Manos: Blender NO es la ventana activa. Se bloqueo el envio de teclado/mouse."
                    .to_string(),
            );
        }
        win32::find_blender_window()
            .map(|(rect, _)| rect)
            .ok_or_else(|| "No se encontro el rectangulo de la ventana de Blender.".to_string())
    }

    /// Executes a verified, non-blacklisted Blender hotkey.
    pub fn hotkey(&self, keys: &str) -> Result<(), String> {
        if is_blacklisted_hotkey(keys) {
            return Err(format!(
                "Atajo bloqueado por lista negra de seguridad de Blender 5.3: '{keys}'"
            ));
        }
        let _ = self.ensure_blender_focused()?;
        win32::send_hotkey(keys)?;
        self.wait_ms(90)
    }

    /// Atomic `F3` Operator Search command in Blender 5.3:
    /// presses `F3`, clears prior search text, waits 250ms, types the exact Blender 5.3 menu/operator query,
    /// waits 200ms, and presses `Enter`.
    pub fn f3_command(&self, operator: &str) -> Result<(), String> {
        let op = canonical_blender53_f3_query(operator.trim());
        if op.is_empty() {
            return Err("f3_command recibio un operador vacio.".to_string());
        }
        check_no_python(op).map_err(|v| format!("f3_command bloqueado por guardrail: {v}"))?;
        let lower = op.to_ascii_lowercase();
        if lower.contains("python") || lower.contains("quit") || lower.contains("render") {
            return Err(format!(
                "f3_command bloqueado por seguridad de operador: '{op}'"
            ));
        }

        let _ = self.ensure_blender_focused()?;
        // Clear any stray menu before opening Operator Search
        win32::send_hotkey("Escape")?;
        self.wait_ms(80)?;
        win32::send_hotkey("F3")?;
        self.wait_ms(250)?;
        let _ = self.ensure_blender_focused()?;
        // Clear any pre-filled previous F3 search query cleanly before typing
        win32::send_hotkey("Backspace")?;
        self.wait_ms(60)?;
        win32::send_unicode_text(op)?;
        self.wait_ms(220)?;
        let _ = self.ensure_blender_focused()?;
        win32::send_hotkey("Enter")?;
        self.wait_ms(260)
    }

    pub fn click_rel(&self, rel_x: f32, rel_y: f32, button: MouseButton) -> Result<(), String> {
        let rect = self.ensure_blender_focused()?;
        let (x, y) = rect.rel_to_screen(rel_x, rel_y);
        win32::click_at(x, y, button.into())?;
        self.wait_ms(80)
    }

    pub fn drag_rel(
        &self,
        x1: f32,
        y1: f32,
        x2: f32,
        y2: f32,
        button: MouseButton,
        duration_ms: u64,
    ) -> Result<(), String> {
        let rect = self.ensure_blender_focused()?;
        let (sx1, sy1) = rect.rel_to_screen(x1, y1);
        let (sx2, sy2) = rect.rel_to_screen(x2, y2);
        win32::drag_between(sx1, sy1, sx2, sy2, button.into(), duration_ms, || {
            self.kill_switch.check()?;
            if !win32::is_blender_foreground() {
                return Err(
                    "Blender perdio foco durante arrastre; arrastre cancelado por seguridad."
                        .to_string(),
                );
            }
            Ok(())
        })?;
        self.wait_ms(90)
    }

    pub fn scroll_rel(&self, rel_x: f32, rel_y: f32, delta: i32) -> Result<(), String> {
        let rect = self.ensure_blender_focused()?;
        let (x, y) = rect.rel_to_screen(rel_x, rel_y);
        win32::scroll_at(x, y, delta)?;
        self.wait_ms(70)
    }

    pub fn type_text(&self, text: &str) -> Result<(), String> {
        let _ = self.ensure_blender_focused()?;
        win32::send_unicode_text(text)?;
        self.wait_ms(80)
    }

    /// Interruptible sleep that checks the kill-switch every 50 ms.
    pub fn wait_ms(&self, ms: u64) -> Result<(), String> {
        let mut remaining = ms;
        while remaining > 0 {
            self.kill_switch.check()?;
            let slice = remaining.min(50);
            thread::sleep(Duration::from_millis(slice));
            remaining -= slice;
        }
        Ok(())
    }

    /// Resets Blender's active viewport into a clean Object Mode scene with a fresh Cube
    /// using ONLY real GUI shortcuts (no Python). Trusted internal primitive — never called via LLM hotkeys.
    pub fn reset_practice_scene(&self) -> Result<(), String> {
        self.focus_blender()?;
        // Dismiss splash screen or popups by clicking safe viewport area
        self.click_rel(0.39, 0.44, MouseButton::Left)?;
        self.hotkey("Escape")?;
        self.wait_ms(120)?;

        // File -> New -> General via internal Win32 Ctrl+N -> Enter -> 'D' (Don't Save if dirty dialog opens)
        let _ = self.ensure_blender_focused()?;
        win32::send_hotkey("Ctrl+N")?;
        self.wait_ms(320)?;
        let _ = self.ensure_blender_focused()?;
        win32::send_hotkey("Enter")?;
        self.wait_ms(350)?;
        // If "Save changes?" modal appeared, press D (Don't Save); otherwise D does nothing in Object Mode
        let _ = win32::send_hotkey("D");
        self.wait_ms(450)?;

        // Re-click center viewport to guarantee 3D viewport focus and frame the object
        self.focus_blender()?;
        self.click_rel(0.39, 0.44, MouseButton::Left)?;
        self.wait_ms(120)?;
        Ok(())
    }

    pub fn execute_action(&self, action: &GuiAction) -> Result<(), String> {
        match action {
            GuiAction::FocusBlender => {
                self.focus_blender()?;
                Ok(())
            }
            GuiAction::F3Command { operator } => self.f3_command(operator),
            GuiAction::Hotkey { keys } => self.hotkey(keys),
            GuiAction::ClickRel { x, y, button } => self.click_rel(*x, *y, *button),
            GuiAction::DragRel {
                x1,
                y1,
                x2,
                y2,
                button,
                duration_ms,
            } => self.drag_rel(*x1, *y1, *x2, *y2, *button, *duration_ms),
            GuiAction::ScrollRel { x, y, delta } => self.scroll_rel(*x, *y, *delta),
            GuiAction::TypeText { text } => self.type_text(text),
            GuiAction::WaitMs { ms } => self.wait_ms(*ms),
            GuiAction::ResetPracticeScene => self.reset_practice_scene(),
        }
    }

    pub fn execute_sequence(&self, actions: &[GuiAction]) -> Result<(), String> {
        for action in actions {
            self.kill_switch.check()?;
            self.execute_action(action)?;
        }
        Ok(())
    }
}

/// Maps friendly English operator names (like `"Add UV Sphere"`, `"Add Bezier"`) to exact
/// Blender 5.3 `F3` Menu Search strings so the top match is always the intended primitive/operator.
pub fn canonical_blender53_f3_query(raw: &str) -> &str {
    match raw.trim().to_ascii_lowercase().as_str() {
        "add uv sphere" | "uv sphere" => "Mesh UV Sphere",
        "add bezier" | "bezier" | "bezier curve" => "Curve Bezier",
        "add cylinder" | "cylinder" => "Mesh Cylinder",
        "add cone" | "cone" => "Mesh Cone",
        "add cube" | "cube" => "Mesh Cube",
        "add plane" | "plane" => "Mesh Plane",
        "add ico sphere" | "ico sphere" => "Mesh Ico Sphere",
        "add torus" | "torus" => "Mesh Torus",
        "add single bone" | "add armature" => "Add Armature",
        _ => raw.trim(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalized_coordinates_clamp_inside_window_rect() {
        let rect = WindowRect {
            hwnd: 1,
            left: 100,
            top: 50,
            right: 1100,
            bottom: 650,
        };
        assert_eq!(rect.rel_to_screen(0.5, 0.5), (600, 350));
        assert_eq!(rect.rel_to_screen(-0.2, 1.5), (100, 650));
    }

    #[test]
    fn kill_switch_blocks_execution_when_triggered() {
        let flag = Arc::new(AtomicBool::new(false));
        let ks = KillSwitch::new(flag);
        assert!(ks.check().is_ok());
        ks.trigger();
        assert!(ks.check().is_err());
    }
}

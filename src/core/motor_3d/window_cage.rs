//! **Viewport Cage & Triple Kill-Switch (`window_cage.rs`)**
//!
//! Guarantees that real Win32 mouse/keyboard motor actions can NEVER escape Blender's 3D viewport
//! and abort immediately on:
//! 1. `Ctrl+C` in the console or while Blender has keyboard focus
//! 2. Top-left safety corner (`x <= 5 && y <= 5`)
//! 3. Manual user cursor interference (unexpected displacement away from planned trajectory)
//! 4. Loss of Blender foreground focus.

use std::fmt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Specific cause that triggered the triple safety kill-switch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KillSwitchReason {
    CtrlC,
    CornerEscape {
        x: i32,
        y: i32,
    },
    UserInterference {
        expected: (i32, i32),
        actual: (i32, i32),
        deviation_px: i32,
    },
    FocusLost,
}

impl fmt::Display for KillSwitchReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::CtrlC => write!(f, "Ctrl+C recibido en consola"),
            Self::CornerEscape { x, y } => {
                write!(f, "cursor en esquina de emergencia ({x}, {y}) <= (5, 5)")
            }
            Self::UserInterference {
                expected,
                actual,
                deviation_px,
            } => write!(
                f,
                "interferencia manual del usuario detectada (esperado={expected:?}, actual={actual:?}, desvio={deviation_px}px)"
            ),
            Self::FocusLost => write!(f, "Blender perdio el foco de ventana"),
        }
    }
}

/// Structured errors for `MotorAdapter3D` (`Core.3.8.2-lab`).
#[derive(Debug, Clone, PartialEq)]
pub enum MotorError {
    /// Blender is not running, has no visible window, or is minimized.
    BlenderWindowNotFound(String),
    /// Automatic Blender discovery/launch failed or timed out.
    BlenderLaunchFailed(String),
    /// Workspace setup could NOT verify Sculpt Mode with real geometry deformation (`Core.3.8.1-lab`).
    SculptModeNotConfirmed {
        observed: String,
        probe_pixel_delta: f32,
    },
    /// Triple kill-switch tripped; hands halted and all held inputs released.
    KillSwitchTriggered { reason: KillSwitchReason },
    /// Win32 input injection failed.
    InputFailed(String),
    /// Viewport frame capture failed.
    CaptureFailed(String),
    /// Attempted write outside strict `knowledge_lab/` boundary.
    LabIsolationViolation(String),
    /// Failed persisting lab shard/record.
    PersistFailed { path: PathBuf, reason: String },
    /// Invalid configuration or geometry bounds.
    InvalidConfig(String),
}

impl fmt::Display for MotorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BlenderWindowNotFound(msg) => write!(f, "BlenderWindowNotFound: {msg}"),
            Self::BlenderLaunchFailed(msg) => write!(f, "BlenderLaunchFailed: {msg}"),
            Self::SculptModeNotConfirmed {
                observed,
                probe_pixel_delta,
            } => write!(
                f,
                "SculptModeNotConfirmed: no se pudo confirmar Sculpt Mode en Blender antes de esculpir (visto en pantalla: '{observed}', prueba Grab delta_px={:.2}%). Abortando con 0 ciclos ejecutados.",
                probe_pixel_delta * 100.0
            ),
            Self::KillSwitchTriggered { reason } => {
                write!(f, "KillSwitchTriggered: {reason}")
            }
            Self::InputFailed(msg) => write!(f, "InputFailed: {msg}"),
            Self::CaptureFailed(msg) => write!(f, "CaptureFailed: {msg}"),
            Self::LabIsolationViolation(msg) => write!(f, "LabIsolationViolation: {msg}"),
            Self::PersistFailed { path, reason } => {
                write!(
                    f,
                    "PersistFailed: error guardando '{}' -> {reason}",
                    path.display()
                )
            }
            Self::InvalidConfig(msg) => write!(f, "InvalidConfig: {msg}"),
        }
    }
}

impl std::error::Error for MotorError {}

impl From<MotorError> for String {
    fn from(err: MotorError) -> Self {
        err.to_string()
    }
}

/// Axis-aligned pixel rectangle in physical screen coordinates (`[left, right) x [top, bottom)`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScreenRect {
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl ScreenRect {
    pub fn width(&self) -> i32 {
        (self.right - self.left).max(0)
    }

    pub fn height(&self) -> i32 {
        (self.bottom - self.top).max(0)
    }

    pub fn is_valid(&self) -> bool {
        self.width() >= 64 && self.height() >= 64
    }

    pub fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }

    pub fn clamp_point(&self, x: i32, y: i32) -> (i32, i32) {
        let max_x = (self.right - 1).max(self.left);
        let max_y = (self.bottom - 1).max(self.top);
        (x.clamp(self.left, max_x), y.clamp(self.top, max_y))
    }
}

/// Configurable internal margins excluding Blender's title bar, top menus, left toolbar,
/// right properties/outliner panels, and bottom status bar.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CageMargins {
    pub left_ratio: f32,
    pub right_ratio: f32,
    pub top_ratio: f32,
    pub bottom_ratio: f32,
    pub min_px_inset: i32,
}

impl Default for CageMargins {
    fn default() -> Self {
        Self {
            left_ratio: 0.08,
            right_ratio: 0.24,
            top_ratio: 0.14,
            bottom_ratio: 0.10,
            min_px_inset: 12,
        }
    }
}

/// Safe target zone inside Blender's window (`Core.3.8.0-lab`):
/// - `FullApp`: entire Blender client window (`full_app_rect`) for menus, mode selector, toolbar & properties.
/// - `Viewport`: inner 3D sculpting canvas (`viewport_rect`) for sculpt strokes and visual capture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CageZone {
    FullApp,
    Viewport,
}

/// Dual-zone pixel cage bounding every mouse move, click, and drag strictly inside Blender:
/// - `full_app_rect`: entire Blender client window (NEVER escapes onto desktop, taskbar, or Doto console).
/// - `viewport_rect`: inner 3D canvas for sculpt strokes and GDI visual capture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WindowCage {
    pub hwnd: isize,
    pub window_title: String,
    pub full_app_rect: ScreenRect,
    pub viewport_rect: ScreenRect,
    /// Legacy alias kept strictly equal to `full_app_rect`.
    pub client_screen_rect: ScreenRect,
    /// Legacy alias kept strictly equal to `viewport_rect`.
    pub safe_rect: ScreenRect,
}

/// Backward-compatible alias for [`WindowCage`].
pub type ViewportCage = WindowCage;

impl WindowCage {
    pub fn from_client_rect(
        hwnd: isize,
        window_title: impl Into<String>,
        client_screen_rect: ScreenRect,
        margins: CageMargins,
    ) -> Result<Self, MotorError> {
        let cw = client_screen_rect.width();
        let ch = client_screen_rect.height();
        if cw < 160 || ch < 120 {
            return Err(MotorError::BlenderWindowNotFound(format!(
                "Ventana de Blender demasiado pequena o minimizada ({cw}x{ch}px)."
            )));
        }

        let inset_l = ((cw as f32) * margins.left_ratio.clamp(0.0, 0.40)).round() as i32;
        let inset_r = ((cw as f32) * margins.right_ratio.clamp(0.0, 0.45)).round() as i32;
        let inset_t = ((ch as f32) * margins.top_ratio.clamp(0.0, 0.40)).round() as i32;
        let inset_b = ((ch as f32) * margins.bottom_ratio.clamp(0.0, 0.40)).round() as i32;

        let min_in = margins.min_px_inset.max(0);
        let left = client_screen_rect.left + inset_l.max(min_in);
        let right = client_screen_rect.right - inset_r.max(min_in);
        let top = client_screen_rect.top + inset_t.max(min_in);
        let bottom = client_screen_rect.bottom - inset_b.max(min_in);

        let safe_rect = ScreenRect {
            left,
            top,
            right,
            bottom,
        };
        if !safe_rect.is_valid() {
            return Err(MotorError::InvalidConfig(format!(
                "Margenes de jaula invalidos para cliente {cw}x{ch} -> safe={}x{}",
                safe_rect.width(),
                safe_rect.height()
            )));
        }

        Ok(Self {
            hwnd,
            window_title: window_title.into(),
            full_app_rect: client_screen_rect,
            viewport_rect: safe_rect,
            client_screen_rect,
            safe_rect,
        })
    }

    /// Clamps any absolute screen coordinate strictly inside `viewport_rect` (NEVER escapes to menus/OS).
    pub fn clamp_point(&self, x: i32, y: i32) -> (i32, i32) {
        self.viewport_rect.clamp_point(x, y)
    }

    /// Clamps any absolute screen coordinate strictly inside `full_app_rect` (allows menus/panels, NEVER leaves Blender).
    pub fn clamp_app_point(&self, x: i32, y: i32) -> (i32, i32) {
        self.full_app_rect.clamp_point(x, y)
    }

    /// Clamps an absolute coordinate to the requested safe zone (`FullApp` vs `Viewport`).
    pub fn clamp_in_zone(&self, zone: CageZone, x: i32, y: i32) -> (i32, i32) {
        match zone {
            CageZone::FullApp => self.clamp_app_point(x, y),
            CageZone::Viewport => self.clamp_point(x, y),
        }
    }

    /// Maps normalized viewport coordinates `(u, v)` to strictly clamped physical pixels inside `viewport_rect`.
    /// Even `NaN`, `-inf`, `-10.0`, or `99.0` are safely clamped inside `viewport_rect`.
    pub fn norm_to_screen(&self, u: f32, v: f32) -> (i32, i32) {
        let nu = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let nv = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let max_w = (self.viewport_rect.width() - 1).max(0) as f32;
        let max_h = (self.viewport_rect.height() - 1).max(0) as f32;
        let x = self.viewport_rect.left + (max_w * nu).round() as i32;
        let y = self.viewport_rect.top + (max_h * nv).round() as i32;
        self.clamp_point(x, y)
    }

    /// Maps normalized full-application coordinates `(u, v)` to strictly clamped pixels inside `full_app_rect`.
    pub fn app_norm_to_screen(&self, u: f32, v: f32) -> (i32, i32) {
        let nu = if u.is_finite() {
            u.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let nv = if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let max_w = (self.full_app_rect.width() - 1).max(0) as f32;
        let max_h = (self.full_app_rect.height() - 1).max(0) as f32;
        let x = self.full_app_rect.left + (max_w * nu).round() as i32;
        let y = self.full_app_rect.top + (max_h * nv).round() as i32;
        self.clamp_app_point(x, y)
    }

    pub fn contains_screen_point(&self, x: i32, y: i32) -> bool {
        self.viewport_rect.contains(x, y)
    }

    pub fn contains_app_point(&self, x: i32, y: i32) -> bool {
        self.full_app_rect.contains(x, y)
    }
}

/// Triple safety kill-switch for real mouse/keyboard motor control:
/// 1. `Ctrl+C` (`ctrl_c_flag`)
/// 2. Top-left emergency corner (`x <= 5 && y <= 5`)
/// 3. Manual user cursor interference (actual cursor diverged > `interference_threshold_px` from expected).
#[derive(Debug, Clone)]
pub struct TripleKillSwitch {
    ctrl_c_flag: Arc<AtomicBool>,
    tripped: Arc<AtomicBool>,
    reason: Arc<Mutex<Option<KillSwitchReason>>>,
    expected_cursor: Arc<Mutex<Option<(i32, i32)>>>,
    corner_threshold_px: i32,
    interference_threshold_px: i32,
}

impl TripleKillSwitch {
    pub fn new(ctrl_c_flag: Arc<AtomicBool>) -> Self {
        Self {
            ctrl_c_flag,
            tripped: Arc::new(AtomicBool::new(false)),
            reason: Arc::new(Mutex::new(None)),
            expected_cursor: Arc::new(Mutex::new(None)),
            corner_threshold_px: 5,
            interference_threshold_px: 45,
        }
    }

    pub fn with_thresholds(mut self, corner_px: i32, interference_px: i32) -> Self {
        self.corner_threshold_px = corner_px.max(1);
        self.interference_threshold_px = interference_px.max(8);
        self
    }

    pub fn reset_trip(&self) {
        self.tripped.store(false, Ordering::SeqCst);
        let mut r = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        *r = None;
        let mut e = self
            .expected_cursor
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        *e = None;
    }

    pub fn trigger_ctrl_c(&self) {
        self.ctrl_c_flag.store(true, Ordering::SeqCst);
        self.trip_with(KillSwitchReason::CtrlC);
    }

    pub fn trip_with(&self, cause: KillSwitchReason) {
        self.tripped.store(true, Ordering::SeqCst);
        let mut r = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if r.is_none() {
            *r = Some(cause);
        }
    }

    pub fn is_tripped(&self) -> bool {
        self.ctrl_c_flag.load(Ordering::SeqCst) || self.tripped.load(Ordering::SeqCst)
    }

    pub fn last_reason(&self) -> Option<KillSwitchReason> {
        let r = self.reason.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(ref c) = *r {
            return Some(c.clone());
        }
        if self.ctrl_c_flag.load(Ordering::SeqCst) {
            Some(KillSwitchReason::CtrlC)
        } else {
            None
        }
    }

    pub fn set_expected_cursor(&self, pt: Option<(i32, i32)>) {
        let mut e = self
            .expected_cursor
            .lock()
            .unwrap_or_else(|err| err.into_inner());
        *e = pt;
    }

    /// Evaluates all 3 kill-switch triggers synchronously before every motor micro-step.
    pub fn check(&self, current_cursor: Option<(i32, i32)>) -> Result<(), MotorError> {
        // A console control handler alone misses Ctrl+C when the foreground
        // window belongs to Blender. Latch the chord for subsequent checks.
        #[cfg(all(windows, not(test)))]
        if win32_cage::ctrl_c_held() {
            self.trigger_ctrl_c();
        }
        if self.ctrl_c_flag.load(Ordering::SeqCst) {
            self.trip_with(KillSwitchReason::CtrlC);
            return Err(MotorError::KillSwitchTriggered {
                reason: KillSwitchReason::CtrlC,
            });
        }
        if self.tripped.load(Ordering::SeqCst) {
            let reason = self.last_reason().unwrap_or(KillSwitchReason::CtrlC);
            return Err(MotorError::KillSwitchTriggered { reason });
        }

        if let Some((ax, ay)) = current_cursor {
            // 2. Top-left emergency corner `(x <= 5 && y <= 5)` on primary display
            //    (bounded at >= -10 so negative multi-monitor coords never false-trigger)
            if (-10..=self.corner_threshold_px).contains(&ax)
                && (-10..=self.corner_threshold_px).contains(&ay)
            {
                let reason = KillSwitchReason::CornerEscape { x: ax, y: ay };
                self.trip_with(reason.clone());
                return Err(MotorError::KillSwitchTriggered { reason });
            }

            // 3. Manual user interference (human moved cursor significantly off expected path)
            let expected = *self
                .expected_cursor
                .lock()
                .unwrap_or_else(|err| err.into_inner());
            if let Some((ex, ey)) = expected {
                let dx = ax.abs_diff(ex);
                let dy = ay.abs_diff(ey);
                let dist = ((dx as f64).hypot(dy as f64)).round() as i32;
                if dist > self.interference_threshold_px {
                    let reason = KillSwitchReason::UserInterference {
                        expected: (ex, ey),
                        actual: (ax, ay),
                        deviation_px: dist,
                    };
                    self.trip_with(reason.clone());
                    return Err(MotorError::KillSwitchTriggered { reason });
                }
            }
        }

        Ok(())
    }
}

#[cfg(windows)]
pub mod win32_cage {
    use super::{CageMargins, MotorError, ScreenRect, ViewportCage};
    use crate::hands::win32::ensure_dpi_aware;
    use std::ffi::OsString;
    use std::os::windows::ffi::OsStringExt;
    use std::path::Path;
    use std::thread;
    use std::time::Duration;
    use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, POINT, RECT};
    use windows_sys::Win32::Graphics::Gdi::ClientToScreen;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, EnumWindows, GetClientRect, GetCursorPos, GetForegroundWindow,
        GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindow,
        IsWindowVisible, SetForegroundWindow, ShowWindow, SW_RESTORE,
    };

    #[cfg(not(test))]
    pub(super) fn ctrl_c_held() -> bool {
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{GetAsyncKeyState, VK_C, VK_CONTROL};
        // SAFETY: the queries take valid virtual key codes, with no pointers.
        unsafe {
            GetAsyncKeyState(i32::from(VK_CONTROL)) < 0 && GetAsyncKeyState(i32::from(VK_C)) < 0
        }
    }

    struct BlenderWindowSearch {
        found_minimized_hwnd: Option<isize>,
        best: Option<(i64, isize, String, ScreenRect)>,
    }

    /// Confirms the window genuinely belongs to `blender.exe` (NEVER a browser tab, terminal,
    /// or text editor whose window title happens to mention "Blender").
    fn is_blender_exe_process(hwnd: HWND) -> bool {
        let mut pid: u32 = 0;
        // SAFETY: Valid HWND and mutable u32 pointer.
        unsafe {
            GetWindowThreadProcessId(hwnd, &mut pid);
        }
        if pid == 0 {
            return false;
        }
        // SAFETY: Opens limited query handle and closes it unconditionally before returning.
        unsafe {
            let handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
            if handle.is_null() {
                return false;
            }
            let mut buf = [0u16; 1024];
            let mut size = buf.len() as u32;
            let ok = QueryFullProcessImageNameW(handle, 0, buf.as_mut_ptr(), &mut size);
            CloseHandle(handle);
            if ok == 0 || size == 0 {
                return false;
            }
            let os = OsString::from_wide(&buf[..size as usize]);
            Path::new(&os)
                .file_name()
                .and_then(|s| s.to_str())
                .map(|n| n.eq_ignore_ascii_case("blender.exe"))
                .unwrap_or(false)
        }
    }

    fn read_window_title(hwnd: HWND) -> String {
        // SAFETY: Valid HWND passed by Win32 EnumWindows.
        unsafe {
            let len = GetWindowTextLengthW(hwnd);
            if len <= 0 {
                return String::new();
            }
            let mut buf = vec![0u16; (len + 1) as usize];
            let read = GetWindowTextW(hwnd, buf.as_mut_ptr(), buf.len() as i32);
            if read <= 0 {
                return String::new();
            }
            String::from_utf16_lossy(&buf[..read as usize])
        }
    }

    fn query_client_screen_rect(hwnd: HWND) -> Option<ScreenRect> {
        let mut cr = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        // SAFETY: Valid HWND and mutable Win32 RECT/POINT structs.
        unsafe {
            if GetClientRect(hwnd, &mut cr) == 0 {
                return None;
            }
            let mut tl = POINT {
                x: cr.left,
                y: cr.top,
            };
            let mut br = POINT {
                x: cr.right,
                y: cr.bottom,
            };
            if ClientToScreen(hwnd, &mut tl) == 0 || ClientToScreen(hwnd, &mut br) == 0 {
                return None;
            }
            Some(ScreenRect {
                left: tl.x,
                top: tl.y,
                right: br.x,
                bottom: br.y,
            })
        }
    }

    unsafe extern "system" fn enum_blender_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to `BlenderWindowSearch` on caller stack for the call duration.
        let state = unsafe { &mut *(lparam as *mut BlenderWindowSearch) };
        if unsafe { IsWindowVisible(hwnd) } == 0 {
            return 1;
        }
        let title = read_window_title(hwnd);
        if !title.to_ascii_lowercase().contains("blender") || !is_blender_exe_process(hwnd) {
            return 1;
        }
        // Track minimized Blender windows so `restore_and_locate_blender_viewport` can restore them via SW_RESTORE
        if unsafe { IsIconic(hwnd) } != 0 {
            if state.found_minimized_hwnd.is_none() {
                state.found_minimized_hwnd = Some(hwnd as isize);
            }
            return 1;
        }
        let Some(client_rect) = query_client_screen_rect(hwnd) else {
            return 1;
        };
        let area = (client_rect.width() as i64) * (client_rect.height() as i64);
        if client_rect.width() < 200 || client_rect.height() < 150 {
            return 1;
        }
        let replace = match &state.best {
            None => true,
            Some((best_area, _, _, _)) => area > *best_area,
        };
        if replace {
            state.best = Some((area, hwnd as isize, title, client_rect));
        }
        1
    }

    /// Locates the active, non-minimized Blender window via `EnumWindows` + `GetWindowTextW`
    /// + `GetClientRect` + `ClientToScreen` and computes its strict dual-zone cage.
    pub fn locate_blender_viewport(margins: CageMargins) -> Result<ViewportCage, MotorError> {
        ensure_dpi_aware();
        let mut search = BlenderWindowSearch {
            found_minimized_hwnd: None,
            best: None,
        };
        // SAFETY: Valid WNDENUMPROC and stack pointer to `BlenderWindowSearch`.
        unsafe {
            EnumWindows(
                Some(enum_blender_proc),
                (&mut search as *mut BlenderWindowSearch) as LPARAM,
            );
        }
        if let Some((_, hwnd, title, client_rect)) = search.best {
            ViewportCage::from_client_rect(hwnd, title, client_rect, margins)
        } else if search.found_minimized_hwnd.is_some() {
            Err(MotorError::BlenderWindowNotFound(
                "Blender esta minimizado. Restaura la ventana de Blender antes de iniciar las manos."
                    .to_string(),
            ))
        } else {
            Err(MotorError::BlenderWindowNotFound(
                "No se encontro ninguna ventana activa con 'Blender' en el titulo. Abre Blender primero."
                    .to_string(),
            ))
        }
    }

    /// Locates Blender's window, automatically restoring it via `ShowWindow(SW_RESTORE)` if minimized,
    /// then re-querying its restored physical `full_app_rect` and `viewport_rect`.
    pub fn restore_and_locate_blender_viewport(
        margins: CageMargins,
    ) -> Result<ViewportCage, MotorError> {
        ensure_dpi_aware();
        let mut search = BlenderWindowSearch {
            found_minimized_hwnd: None,
            best: None,
        };
        // SAFETY: Valid WNDENUMPROC and stack pointer to `BlenderWindowSearch`.
        unsafe {
            EnumWindows(
                Some(enum_blender_proc),
                (&mut search as *mut BlenderWindowSearch) as LPARAM,
            );
        }
        if let Some((_, hwnd, title, client_rect)) = search.best {
            return ViewportCage::from_client_rect(hwnd, title, client_rect, margins);
        }
        if let Some(min_hwnd) = search.found_minimized_hwnd {
            // SAFETY: Valid minimized Blender HWND discovered by `EnumWindows`.
            unsafe {
                if IsWindow(min_hwnd as HWND) != 0 {
                    ShowWindow(min_hwnd as HWND, SW_RESTORE);
                }
            }
            thread::sleep(Duration::from_millis(280));
            return locate_blender_viewport(margins);
        }
        Err(MotorError::BlenderWindowNotFound(
            "No se encontro ninguna ventana activa con 'Blender' en el titulo.".to_string(),
        ))
    }

    fn tap_alt_foreground_unlock() {
        use std::mem::size_of;
        use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
            SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, KEYBDINPUT, KEYEVENTF_KEYUP, VK_MENU,
        };
        let inputs = [
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        wScan: 0,
                        dwFlags: 0,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
            INPUT {
                r#type: INPUT_KEYBOARD,
                Anonymous: INPUT_0 {
                    ki: KEYBDINPUT {
                        wVk: VK_MENU,
                        wScan: 0,
                        dwFlags: KEYEVENTF_KEYUP,
                        time: 0,
                        dwExtraInfo: 0,
                    },
                },
            },
        ];
        // SAFETY: Valid 2-element INPUT array on stack for Windows foreground-lock release.
        unsafe {
            SendInput(2, inputs.as_ptr(), size_of::<INPUT>() as i32);
        }
    }

    pub fn focus_hwnd(hwnd_raw: isize) -> Result<(), MotorError> {
        let hwnd = hwnd_raw as HWND;
        for attempt in 0..4 {
            // SAFETY: Valid Blender HWND returned by `locate_blender_viewport`.
            unsafe {
                if IsWindow(hwnd) == 0 || IsWindowVisible(hwnd) == 0 {
                    return Err(MotorError::BlenderWindowNotFound(
                        "La ventana de Blender se cerro u oculto; abortando foco sin enviar teclas."
                            .to_string(),
                    ));
                }
                if IsIconic(hwnd) != 0 {
                    return Err(MotorError::BlenderWindowNotFound(
                        "Blender fue minimizado; abortando foco sin mover el raton.".to_string(),
                    ));
                }
                if attempt > 0 {
                    tap_alt_foreground_unlock();
                    thread::sleep(Duration::from_millis(35));
                }
                BringWindowToTop(hwnd);
                SetForegroundWindow(hwnd);
            }
            thread::sleep(Duration::from_millis(120));
            if is_hwnd_foreground(hwnd_raw) {
                return Ok(());
            }
        }
        Err(MotorError::BlenderWindowNotFound(
            "Blender no pudo recibir el foco activo (haz clic en la ventana de Blender)."
                .to_string(),
        ))
    }

    pub fn is_hwnd_foreground(hwnd_raw: isize) -> bool {
        // SAFETY: `GetForegroundWindow` takes no pointers.
        let fg = unsafe { GetForegroundWindow() };
        !fg.is_null() && (fg as isize) == hwnd_raw
    }

    pub fn get_cursor_pos_physical() -> Option<(i32, i32)> {
        ensure_dpi_aware();
        let mut pt = POINT { x: 0, y: 0 };
        // SAFETY: Valid mutable POINT pointer.
        if unsafe { GetCursorPos(&mut pt) } != 0 {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }
}

#[cfg(not(windows))]
pub mod win32_cage {
    use super::{CageMargins, MotorError, ViewportCage};

    pub fn locate_blender_viewport(_margins: CageMargins) -> Result<ViewportCage, MotorError> {
        Err(MotorError::BlenderWindowNotFound(
            "Control motor Win32 solo disponible en Windows.".to_string(),
        ))
    }

    pub fn restore_and_locate_blender_viewport(
        _margins: CageMargins,
    ) -> Result<ViewportCage, MotorError> {
        Err(MotorError::BlenderWindowNotFound(
            "Control motor Win32 solo disponible en Windows.".to_string(),
        ))
    }

    pub fn focus_hwnd(_hwnd_raw: isize) -> Result<(), MotorError> {
        Err(MotorError::BlenderWindowNotFound(
            "Control motor Win32 solo disponible en Windows.".to_string(),
        ))
    }

    pub fn is_hwnd_foreground(_hwnd_raw: isize) -> bool {
        false
    }

    pub fn get_cursor_pos_physical() -> Option<(i32, i32)> {
        None
    }
}

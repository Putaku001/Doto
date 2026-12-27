#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WindowRect {
    pub hwnd: isize,
    pub left: i32,
    pub top: i32,
    pub right: i32,
    pub bottom: i32,
}

impl WindowRect {
    pub fn width(&self) -> i32 {
        (self.right - self.left).max(0)
    }

    pub fn height(&self) -> i32 {
        (self.bottom - self.top).max(0)
    }

    /// Maps normalized `(0.0..=1.0, 0.0..=1.0)` relative coordinates to screen pixels.
    pub fn rel_to_screen(&self, rel_x: f32, rel_y: f32) -> (i32, i32) {
        let rx = rel_x.clamp(0.0, 1.0);
        let ry = rel_y.clamp(0.0, 1.0);
        let x = self.left + (self.width() as f32 * rx).round() as i32;
        let y = self.top + (self.height() as f32 * ry).round() as i32;
        (x, y)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WinMouseButton {
    Left,
    Right,
    Middle,
}

#[cfg(windows)]
mod imp {
    use super::{WinMouseButton, WindowRect};
    use std::ffi::OsString;
    use std::mem::size_of;
    use std::os::windows::ffi::OsStringExt;
    use std::path::Path;
    use std::sync::Once;
    use std::thread;
    use std::time::Duration;
    use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, LPARAM, POINT, RECT};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, QueryFullProcessImageNameW, PROCESS_QUERY_LIMITED_INFORMATION,
    };
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        MapVirtualKeyW, SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT,
        KEYEVENTF_EXTENDEDKEY, KEYEVENTF_KEYUP, KEYEVENTF_UNICODE, MAPVK_VK_TO_VSC,
        MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP,
        MOUSEEVENTF_MOVE, MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP, MOUSEEVENTF_WHEEL,
        MOUSEINPUT, VK_A, VK_ADD, VK_B, VK_BACK, VK_C, VK_CONTROL, VK_D, VK_DECIMAL, VK_DELETE,
        VK_DOWN, VK_E,
        VK_END, VK_ESCAPE, VK_F, VK_F1, VK_F10, VK_F11, VK_F12, VK_F2, VK_F3, VK_F4, VK_F5, VK_F6,
        VK_F7, VK_F8, VK_F9, VK_G, VK_H, VK_HOME, VK_I, VK_J, VK_K, VK_L, VK_LEFT, VK_M, VK_MENU,
        VK_N, VK_NUMPAD0, VK_NUMPAD1, VK_NUMPAD2, VK_NUMPAD3, VK_NUMPAD4, VK_NUMPAD5, VK_NUMPAD6,
        VK_NUMPAD7, VK_NUMPAD8, VK_NUMPAD9, VK_O, VK_OEM_MINUS, VK_OEM_PERIOD, VK_OEM_PLUS, VK_P,
        VK_Q, VK_R, VK_RETURN, VK_RIGHT, VK_S, VK_SHIFT, VK_SPACE, VK_SUBTRACT, VK_T, VK_TAB, VK_U,
        VK_UP, VK_V, VK_W, VK_X, VK_Y, VK_Z,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, EnumWindows, GetCursorPos, GetForegroundWindow, GetWindowRect,
        GetWindowTextLengthW, GetWindowTextW, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        SetCursorPos, SetForegroundWindow, SetProcessDPIAware, ShowWindow, SW_MAXIMIZE, SW_RESTORE,
        SW_SHOW,
    };

    static DPI_INIT: Once = Once::new();

    /// Ensures `GetWindowRect`, `SetCursorPos`, `GetCursorPos` and `BitBlt` all share physical
    /// pixel coordinates on Windows 11 high-DPI displays (125%/150% scaling).
    pub fn ensure_dpi_aware() {
        DPI_INIT.call_once(|| {
            // SAFETY: Process-wide DPI awareness toggle with no pointer arguments.
            unsafe {
                SetProcessDPIAware();
            }
        });
    }

    struct EnumState {
        best: Option<(i64, WindowRect, String)>,
    }

    fn is_blender_process(hwnd: HWND) -> bool {
        let mut pid: u32 = 0;
        // SAFETY: `hwnd` is a valid window handle and `pid` is a valid mutable u32 pointer.
        unsafe {
            GetWindowThreadProcessId(hwnd, &mut pid);
        }
        if pid == 0 {
            return false;
        }
        // SAFETY: Querying process image path with limited rights and closing the handle immediately.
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
                .map(|name| name.eq_ignore_ascii_case("blender.exe"))
                .unwrap_or(false)
        }
    }

    fn window_title(hwnd: HWND) -> String {
        // SAFETY: Standard Win32 title query on a valid window handle.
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

    unsafe extern "system" fn enum_windows_proc(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` points to `EnumState` allocated on the caller's stack for the duration of `EnumWindows`.
        let state = unsafe { &mut *(lparam as *mut EnumState) };
        let visible = unsafe { IsWindowVisible(hwnd) };
        if visible == 0 {
            return 1;
        }
        if !is_blender_process(hwnd) {
            return 1;
        }
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        };
        if unsafe { GetWindowRect(hwnd, &mut rect) } == 0 {
            return 1;
        }
        let w = (rect.right - rect.left).max(0) as i64;
        let h = (rect.bottom - rect.top).max(0) as i64;
        if w < 200 || h < 150 {
            return 1;
        }
        let area = w * h;
        let title = window_title(hwnd);
        let replace = match &state.best {
            None => true,
            Some((best_area, _, _)) => area > *best_area,
        };
        if replace {
            state.best = Some((
                area,
                WindowRect {
                    hwnd: hwnd as isize,
                    left: rect.left,
                    top: rect.top,
                    right: rect.right,
                    bottom: rect.bottom,
                },
                title,
            ));
        }
        1
    }

    pub fn find_blender_window() -> Option<(WindowRect, String)> {
        ensure_dpi_aware();
        let mut state = EnumState { best: None };
        // SAFETY: Callback signature matches Win32 `WNDENUMPROC` and pointer remains valid during call.
        unsafe {
            EnumWindows(
                Some(enum_windows_proc),
                (&mut state as *mut EnumState) as LPARAM,
            );
        }
        state.best.map(|(_, rect, title)| (rect, title))
    }

    pub fn is_blender_foreground() -> bool {
        // SAFETY: `GetForegroundWindow` takes no pointers and returns null or current foreground HWND.
        let fg = unsafe { GetForegroundWindow() };
        if fg.is_null() {
            return false;
        }
        is_blender_process(fg)
    }

    pub fn focus_blender_window() -> Result<WindowRect, String> {
        let (initial_rect, _) = find_blender_window().ok_or_else(|| {
            "No se encontro ninguna ventana abierta de Blender (blender.exe). Abre Blender primero."
                .to_string()
        })?;
        let hwnd = initial_rect.hwnd as HWND;

        for attempt in 0..4 {
            // SAFETY: Valid Blender HWND obtained from `EnumWindows`.
            unsafe {
                if IsIconic(hwnd) != 0 {
                    ShowWindow(hwnd, SW_RESTORE);
                    thread::sleep(Duration::from_millis(120));
                }
                ShowWindow(hwnd, SW_SHOW);
                if attempt == 0 {
                    ShowWindow(hwnd, SW_MAXIMIZE);
                }
                BringWindowToTop(hwnd);
                SetForegroundWindow(hwnd);
            }
            thread::sleep(Duration::from_millis(140));
            if is_blender_foreground() {
                let mut rect = RECT {
                    left: 0,
                    top: 0,
                    right: 0,
                    bottom: 0,
                };
                // SAFETY: `rect` is a valid mutable Win32 RECT.
                unsafe {
                    GetWindowRect(hwnd, &mut rect);
                }
                return Ok(WindowRect {
                    hwnd: initial_rect.hwnd,
                    left: rect.left,
                    top: rect.top,
                    right: rect.right,
                    bottom: rect.bottom,
                });
            }
            // Brief Alt tap helps Windows release foreground lock if another window held focus
            let _ = tap_alt_unlock();
        }

        Err(
            "No se pudo llevar la ventana de Blender al frente (focus_blender fallo por seguridad)."
                .to_string(),
        )
    }

    fn tap_alt_unlock() -> Result<(), String> {
        let inputs = [
            key_input(VK_MENU, false, false),
            key_input(VK_MENU, true, false),
        ];
        send_inputs(&inputs)
    }

    pub fn get_cursor_pos() -> Option<(i32, i32)> {
        let mut pt = POINT { x: 0, y: 0 };
        // SAFETY: `pt` is a valid mutable Win32 POINT.
        let ok = unsafe { GetCursorPos(&mut pt) };
        if ok != 0 {
            Some((pt.x, pt.y))
        } else {
            None
        }
    }

    fn send_inputs(inputs: &[INPUT]) -> Result<(), String> {
        if inputs.is_empty() {
            return Ok(());
        }
        // SAFETY: `inputs` slice pointer and element count are valid for Win32 `SendInput`.
        let sent = unsafe {
            SendInput(
                inputs.len() as u32,
                inputs.as_ptr(),
                size_of::<INPUT>() as i32,
            )
        };
        if sent as usize != inputs.len() {
            return Err(format!(
                "SendInput envio {sent} de {} eventos (posible bloqueo de privilegios/UIPI).",
                inputs.len()
            ));
        }
        Ok(())
    }

    fn key_input(vk: u16, key_up: bool, extended: bool) -> INPUT {
        // SAFETY: `MapVirtualKeyW` maps a virtual key code to a scan code without pointer deref.
        let scan = unsafe { MapVirtualKeyW(vk as u32, MAPVK_VK_TO_VSC) } as u16;
        let mut flags = 0u32;
        if key_up {
            flags |= KEYEVENTF_KEYUP;
        }
        if extended {
            flags |= KEYEVENTF_EXTENDEDKEY;
        }
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: scan,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn parse_vk(token: &str) -> Result<(u16, bool), String> {
        let t = token.trim().to_ascii_lowercase();
        match t.as_str() {
            "ctrl" | "control" => Ok((VK_CONTROL, false)),
            "shift" => Ok((VK_SHIFT, false)),
            "alt" | "menu" => Ok((VK_MENU, false)),
            "tab" => Ok((VK_TAB, false)),
            "enter" | "return" => Ok((VK_RETURN, false)),
            "esc" | "escape" => Ok((VK_ESCAPE, false)),
            "space" | "espacio" => Ok((VK_SPACE, false)),
            "backspace" | "back" => Ok((VK_BACK, false)),
            "del" | "delete" | "supr" => Ok((VK_DELETE, true)),
            "home" | "inicio" => Ok((VK_HOME, true)),
            "end" | "fin" => Ok((VK_END, true)),
            "up" | "arriba" => Ok((VK_UP, true)),
            "down" | "abajo" => Ok((VK_DOWN, true)),
            "left" | "izquierda" => Ok((VK_LEFT, true)),
            "right" | "derecha" => Ok((VK_RIGHT, true)),
            "numpad0" | "num0" => Ok((VK_NUMPAD0, false)),
            "numpad1" | "num1" => Ok((VK_NUMPAD1, false)),
            "numpad2" | "num2" => Ok((VK_NUMPAD2, false)),
            "numpad3" | "num3" => Ok((VK_NUMPAD3, false)),
            "numpad4" | "num4" => Ok((VK_NUMPAD4, false)),
            "numpad5" | "num5" => Ok((VK_NUMPAD5, false)),
            "numpad6" | "num6" => Ok((VK_NUMPAD6, false)),
            "numpad7" | "num7" => Ok((VK_NUMPAD7, false)),
            "numpad8" | "num8" => Ok((VK_NUMPAD8, false)),
            "numpad9" | "num9" => Ok((VK_NUMPAD9, false)),
            "numpad." | "numpadperiod" | "num." => Ok((VK_DECIMAL, false)),
            "numpad+" | "add" => Ok((VK_ADD, false)),
            "numpad-" | "subtract" => Ok((VK_SUBTRACT, false)),
            "+" | "plus" => Ok((VK_OEM_PLUS, false)),
            "-" | "minus" => Ok((VK_OEM_MINUS, false)),
            "." | "period" => Ok((VK_OEM_PERIOD, false)),
            "f1" => Ok((VK_F1, false)),
            "f2" => Ok((VK_F2, false)),
            "f3" => Ok((VK_F3, false)),
            "f4" => Ok((VK_F4, false)),
            "f5" => Ok((VK_F5, false)),
            "f6" => Ok((VK_F6, false)),
            "f7" => Ok((VK_F7, false)),
            "f8" => Ok((VK_F8, false)),
            "f9" => Ok((VK_F9, false)),
            "f10" => Ok((VK_F10, false)),
            "f11" => Ok((VK_F11, false)),
            "f12" => Ok((VK_F12, false)),
            "0" => Ok((0x30, false)),
            "1" => Ok((0x31, false)),
            "2" => Ok((0x32, false)),
            "3" => Ok((0x33, false)),
            "4" => Ok((0x34, false)),
            "5" => Ok((0x35, false)),
            "6" => Ok((0x36, false)),
            "7" => Ok((0x37, false)),
            "8" => Ok((0x38, false)),
            "9" => Ok((0x39, false)),
            "a" => Ok((VK_A, false)),
            "b" => Ok((VK_B, false)),
            "c" => Ok((VK_C, false)),
            "d" => Ok((VK_D, false)),
            "e" => Ok((VK_E, false)),
            "f" => Ok((VK_F, false)),
            "g" => Ok((VK_G, false)),
            "h" => Ok((VK_H, false)),
            "i" => Ok((VK_I, false)),
            "j" => Ok((VK_J, false)),
            "k" => Ok((VK_K, false)),
            "l" => Ok((VK_L, false)),
            "m" => Ok((VK_M, false)),
            "n" => Ok((VK_N, false)),
            "o" => Ok((VK_O, false)),
            "p" => Ok((VK_P, false)),
            "q" => Ok((VK_Q, false)),
            "r" => Ok((VK_R, false)),
            "s" => Ok((VK_S, false)),
            "t" => Ok((VK_T, false)),
            "u" => Ok((VK_U, false)),
            "v" => Ok((VK_V, false)),
            "w" => Ok((VK_W, false)),
            "x" => Ok((VK_X, false)),
            "y" => Ok((VK_Y, false)),
            "z" => Ok((VK_Z, false)),
            _ => Err(format!("Tecla desconocida en hotkey: '{token}'")),
        }
    }

    pub fn send_hotkey(combo: &str) -> Result<(), String> {
        let parts: Vec<&str> = combo
            .split('+')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if parts.is_empty() {
            return Err("Hotkey vacio".to_string());
        }
        let mut keys = Vec::with_capacity(parts.len());
        for part in parts {
            keys.push(parse_vk(part)?);
        }

        // Press all keys in order
        let mut down_inputs = Vec::with_capacity(keys.len());
        for &(vk, ext) in &keys {
            down_inputs.push(key_input(vk, false, ext));
        }
        send_inputs(&down_inputs)?;
        thread::sleep(Duration::from_millis(35));

        // Release in reverse order
        let mut up_inputs = Vec::with_capacity(keys.len());
        for &(vk, ext) in keys.iter().rev() {
            up_inputs.push(key_input(vk, true, ext));
        }
        send_inputs(&up_inputs)?;
        Ok(())
    }

    /// Maps an ASCII character to `(virtual_key, needs_shift)` so Blender's Win32 GHOST
    /// input handler receives genuine hardware `WM_KEYDOWN` + scan codes (Blender ignores
    /// `KEYEVENTF_UNICODE` events that have `wVk == 0`).
    fn ascii_to_vk(ch: char) -> Option<(u16, bool)> {
        match ch {
            'a'..='z' => Some((VK_A + (ch as u16 - 'a' as u16), false)),
            'A'..='Z' => Some((VK_A + (ch as u16 - 'A' as u16), true)),
            '0'..='9' => Some((0x30 + (ch as u16 - '0' as u16), false)),
            ' ' => Some((VK_SPACE, false)),
            '.' => Some((VK_OEM_PERIOD, false)),
            '-' => Some((VK_OEM_MINUS, false)),
            '+' => Some((VK_ADD, false)),
            _ => None,
        }
    }

    pub fn send_unicode_text(text: &str) -> Result<(), String> {
        for ch in text.chars() {
            if let Some((vk, shift)) = ascii_to_vk(ch) {
                if shift {
                    send_inputs(&[
                        key_input(VK_SHIFT, false, false),
                        key_input(vk, false, false),
                    ])?;
                    thread::sleep(Duration::from_millis(18));
                    send_inputs(&[
                        key_input(vk, true, false),
                        key_input(VK_SHIFT, true, false),
                    ])?;
                } else {
                    send_inputs(&[key_input(vk, false, false)])?;
                    thread::sleep(Duration::from_millis(16));
                    send_inputs(&[key_input(vk, true, false)])?;
                }
                thread::sleep(Duration::from_millis(16));
                continue;
            }

            // Fallback for non-ASCII characters
            let mut buf = [0u16; 2];
            for unit in ch.encode_utf16(&mut buf).iter().copied() {
                let down = INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: 0,
                            wScan: unit,
                            dwFlags: KEYEVENTF_UNICODE,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                };
                let up = INPUT {
                    r#type: INPUT_KEYBOARD,
                    Anonymous: INPUT_0 {
                        ki: KEYBDINPUT {
                            wVk: 0,
                            wScan: unit,
                            dwFlags: KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                            time: 0,
                            dwExtraInfo: 0,
                        },
                    },
                };
                send_inputs(&[down, up])?;
                thread::sleep(Duration::from_millis(14));
            }
        }
        Ok(())
    }

    fn mouse_button_flags(button: WinMouseButton) -> (u32, u32) {
        match button {
            WinMouseButton::Left => (MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP),
            WinMouseButton::Right => (MOUSEEVENTF_RIGHTDOWN, MOUSEEVENTF_RIGHTUP),
            WinMouseButton::Middle => (MOUSEEVENTF_MIDDLEDOWN, MOUSEEVENTF_MIDDLEUP),
        }
    }

    fn mouse_event(flags: u32, dx: i32, dy: i32, mouse_data: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    mouseData: mouse_data,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    pub fn move_cursor(x: i32, y: i32) {
        // SAFETY: `SetCursorPos` takes integer pixel coordinates.
        unsafe {
            SetCursorPos(x, y);
        }
    }

    pub fn click_at(x: i32, y: i32, button: WinMouseButton) -> Result<(), String> {
        move_cursor(x, y);
        thread::sleep(Duration::from_millis(25));
        let (down_flag, up_flag) = mouse_button_flags(button);
        send_inputs(&[mouse_event(down_flag, 0, 0, 0)])?;
        thread::sleep(Duration::from_millis(30));
        send_inputs(&[mouse_event(up_flag, 0, 0, 0)])?;
        Ok(())
    }

    pub fn drag_between(
        x1: i32,
        y1: i32,
        x2: i32,
        y2: i32,
        button: WinMouseButton,
        duration_ms: u64,
        check_abort: impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        move_cursor(x1, y1);
        thread::sleep(Duration::from_millis(30));
        let (down_flag, up_flag) = mouse_button_flags(button);
        send_inputs(&[mouse_event(down_flag, 0, 0, 0)])?;

        let steps = ((duration_ms / 16).clamp(8, 40)) as i32;
        let step_sleep = Duration::from_millis((duration_ms / steps as u64).max(8));
        let mut prev_x = x1;
        let mut prev_y = y1;

        let mut aborted: Result<(), String> = Ok(());
        for i in 1..=steps {
            if let Err(e) = check_abort() {
                aborted = Err(e);
                break;
            }
            let t = i as f32 / steps as f32;
            let nx = x1 + ((x2 - x1) as f32 * t).round() as i32;
            let ny = y1 + ((y2 - y1) as f32 * t).round() as i32;
            let dx = nx - prev_x;
            let dy = ny - prev_y;
            if dx != 0 || dy != 0 {
                let _ = send_inputs(&[mouse_event(MOUSEEVENTF_MOVE, dx, dy, 0)]);
                move_cursor(nx, ny);
                prev_x = nx;
                prev_y = ny;
            }
            thread::sleep(step_sleep);
        }

        // Always release mouse button cleanly even if aborted!
        let _ = send_inputs(&[mouse_event(up_flag, 0, 0, 0)]);
        aborted
    }

    pub fn scroll_at(x: i32, y: i32, delta_notches: i32) -> Result<(), String> {
        move_cursor(x, y);
        thread::sleep(Duration::from_millis(20));
        let wheel_delta = (delta_notches * 120) as u32;
        send_inputs(&[mouse_event(MOUSEEVENTF_WHEEL, 0, 0, wheel_delta)])
    }
}

#[cfg(not(windows))]
mod imp {
    use super::{WinMouseButton, WindowRect};

    pub fn ensure_dpi_aware() {}
    pub fn find_blender_window() -> Option<(WindowRect, String)> {
        None
    }
    pub fn is_blender_foreground() -> bool {
        false
    }
    pub fn focus_blender_window() -> Result<WindowRect, String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
    pub fn get_cursor_pos() -> Option<(i32, i32)> {
        None
    }
    pub fn send_hotkey(_combo: &str) -> Result<(), String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
    pub fn send_unicode_text(_text: &str) -> Result<(), String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
    pub fn click_at(_x: i32, _y: i32, _button: WinMouseButton) -> Result<(), String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
    pub fn drag_between(
        _x1: i32,
        _y1: i32,
        _x2: i32,
        _y2: i32,
        _button: WinMouseButton,
        _duration_ms: u64,
        _check_abort: impl Fn() -> Result<(), String>,
    ) -> Result<(), String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
    pub fn scroll_at(_x: i32, _y: i32, _delta_notches: i32) -> Result<(), String> {
        Err("Control Win32 solo disponible en Windows.".to_string())
    }
}

pub use imp::*;

//! **Automatic Blender Application Launcher (`app_launcher.rs`) — `Core.3.8.0-lab`**
//!
//! Locates Blender (`BLENDER_PATH` in env / `.env`, standard `C:\Program Files\Blender Foundation\Blender *\blender.exe`,
//! or `PATH`), spawns it in an independent non-blocking process when closed, waits cleanly with kill-switch polling
//! (up to 20s default), restores minimized windows (`ShowWindow(SW_RESTORE)`), and focuses Blender before any input.

use crate::core::logger;
use crate::core::motor_3d::hands::MotorBackend;
use crate::core::motor_3d::window_cage::{CageMargins, MotorError, TripleKillSwitch, WindowCage};
use crate::discovery::{discover_blender_in_dotenv, discover_blender_in_root};
use std::env;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Default timeout waiting for a freshly launched Blender GUI window to appear.
pub const DEFAULT_BLENDER_LAUNCH_TIMEOUT_SECS: u64 = 20;

/// Abstraction over discovering and spawning Blender so production spawns the real GUI binary
/// while unit tests verify path resolution, missing-binary errors, and timeout behavior safely.
pub trait BlenderAppLauncher: Send + Sync {
    fn resolve_executable(&self) -> Result<PathBuf, MotorError>;
    fn spawn_detached(&self, exe: &Path) -> Result<(), MotorError>;
}

/// Real OS launcher using `BLENDER_PATH` (env + `.env`), standard Windows install directories, and `PATH`.
#[derive(Debug, Clone)]
pub struct RealBlenderLauncher {
    pub dotenv_path: PathBuf,
    pub program_files_root: PathBuf,
}

impl Default for RealBlenderLauncher {
    fn default() -> Self {
        Self {
            dotenv_path: PathBuf::from(".env"),
            program_files_root: PathBuf::from(r"C:\Program Files\Blender Foundation"),
        }
    }
}

/// Pure, deterministic Blender executable resolver testable without mutating process env or spawning apps.
/// Search priority:
/// 1. Explicit env override (`BLENDER_PATH` / `DOTO_BLENDER_PATH` / `DOTO_BLENDER`)
/// 2. `.env` file (`BLENDER_PATH` / `DOTO_BLENDER_PATH` / `DOTO_BLENDER`)
/// 3. Standard install directory (`C:\Program Files\Blender Foundation\Blender *\blender.exe`, newest version first)
/// 4. Directories listed in `PATH` (`blender.exe` / `blender`)
pub fn resolve_blender_executable_from(
    env_override: Option<&Path>,
    dotenv_path: Option<&Path>,
    program_files_root: Option<&Path>,
    path_dirs: &[PathBuf],
) -> Result<PathBuf, MotorError> {
    if let Some(p) = env_override {
        if p.is_file() {
            return Ok(p.to_path_buf());
        }
        return Err(MotorError::BlenderLaunchFailed(format!(
            "BLENDER_PATH apunta a un binario inexistente: '{}'. Corrige BLENDER_PATH en .env o instala Blender.",
            p.display()
        )));
    }

    if let Some(env_file) = dotenv_path {
        if let Some(found) = discover_blender_in_dotenv(env_file) {
            return Ok(found);
        }
    }

    if let Some(root) = program_files_root {
        if let Some(found) = discover_blender_in_root(root) {
            return Ok(found);
        }
    }

    for dir in path_dirs {
        for name in ["blender.exe", "blender"] {
            let candidate = dir.join(name);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
    }

    Err(MotorError::BlenderLaunchFailed(
        "No se encontro ningun ejecutable de Blender (buscado en BLENDER_PATH/.env, 'C:\\Program Files\\Blender Foundation\\Blender *\\blender.exe' y PATH). Instala Blender o configura BLENDER_PATH en .env."
            .to_string(),
    ))
}

fn current_env_blender_override() -> Option<PathBuf> {
    for var in ["BLENDER_PATH", "DOTO_BLENDER_PATH", "DOTO_BLENDER"] {
        if let Some(val) = env::var_os(var) {
            let trimmed = val.to_string_lossy().trim().to_string();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
    }
    None
}

fn current_path_dirs() -> Vec<PathBuf> {
    env::var_os("PATH")
        .map(|p| env::split_paths(&p).collect())
        .unwrap_or_default()
}

impl BlenderAppLauncher for RealBlenderLauncher {
    fn resolve_executable(&self) -> Result<PathBuf, MotorError> {
        let env_override = current_env_blender_override();
        let path_dirs = current_path_dirs();
        resolve_blender_executable_from(
            env_override.as_deref(),
            Some(self.dotenv_path.as_path()),
            Some(self.program_files_root.as_path()),
            &path_dirs,
        )
    }

    fn spawn_detached(&self, exe: &Path) -> Result<(), MotorError> {
        if !exe.is_file() {
            return Err(MotorError::BlenderLaunchFailed(format!(
                "Ejecutable de Blender no encontrado: '{}'",
                exe.display()
            )));
        }

        let mut cmd = Command::new(exe);
        cmd.stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());

        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            // CREATE_NEW_PROCESS_GROUP (0x0000_0200): independent process that does NOT block Doto's
            // console and does NOT receive Doto's Ctrl+C signal while rendering a normal visible GUI.
            const CREATE_NEW_PROCESS_GROUP: u32 = 0x0000_0200;
            cmd.creation_flags(CREATE_NEW_PROCESS_GROUP);
        }

        cmd.spawn().map_err(|e| {
            MotorError::BlenderLaunchFailed(format!(
                "Fallo al lanzar Blender ('{}'): {e}",
                exe.display()
            ))
        })?;
        Ok(())
    }
}

/// Outcome of ensuring Blender is open, restored, and focused before motor control begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BlenderReadyResult {
    pub cage: WindowCage,
    pub launched_new_process: bool,
    pub executable_used: Option<PathBuf>,
}

/// Ensures Blender is open, restored from minimized state if needed (`SW_RESTORE`), and focused:
/// - If Blender is already running (visible or minimized), restores & focuses it without spawning a second copy.
/// - If Blender is NOT running and `launcher` is `Some(...)`, resolves the real executable, spawns it detached,
///   and polls up to `timeout_secs` (checking kill-switch every 250ms) until Blender's main window is ready.
/// - If `launcher` is `None` and Blender is closed, returns `BlenderWindowNotFound` with ZERO mouse/key events.
pub fn ensure_blender_window_ready<B: MotorBackend + ?Sized>(
    backend: &B,
    launcher: Option<&dyn BlenderAppLauncher>,
    kill_switch: &TripleKillSwitch,
    margins: CageMargins,
    timeout_secs: u64,
) -> Result<BlenderReadyResult, MotorError> {
    kill_switch.check(backend.cursor_pos())?;

    // 1. Check if Blender is already open (auto-restoring via SW_RESTORE if minimized)
    match backend.restore_minimized_viewport(margins) {
        Ok(cage) => {
            logger::log_info(
                "motor_3d",
                &format!(
                    "Blender ya abierto: '{}' (app={}x{}, viewport={}x{})",
                    cage.window_title,
                    cage.full_app_rect.width(),
                    cage.full_app_rect.height(),
                    cage.viewport_rect.width(),
                    cage.viewport_rect.height()
                ),
            );
            backend.focus_viewport(&cage)?;
            Ok(BlenderReadyResult {
                cage,
                launched_new_process: false,
                executable_used: None,
            })
        }
        Err(MotorError::BlenderWindowNotFound(first_err)) => {
            let Some(app_launcher) = launcher else {
                return Err(MotorError::BlenderWindowNotFound(first_err));
            };

            // 2. Blender not open -> resolve binary and spawn independently
            let exe = app_launcher.resolve_executable()?;
            logger::log_info(
                "motor_3d",
                &format!(
                    "Blender cerrado -> lanzando automaticamente '{}'",
                    exe.display()
                ),
            );
            app_launcher.spawn_detached(&exe)?;

            // 3. Poll until Blender's main window appears (checking kill-switch on every tick)
            let poll_ms = 250u64;
            let max_ticks = ((timeout_secs.max(1) * 1000) / poll_ms).max(1);
            for _ in 0..max_ticks {
                kill_switch.check(backend.cursor_pos())?;
                backend.sleep_ms(poll_ms);
                kill_switch.check(backend.cursor_pos())?;

                match backend.restore_minimized_viewport(margins) {
                    Ok(_) => {
                        // Let Blender finish painting splash/viewport while polling kill-switch every 100ms
                        for _ in 0..6 {
                            kill_switch.check(backend.cursor_pos())?;
                            backend.sleep_ms(100);
                        }
                        kill_switch.check(backend.cursor_pos())?;
                        let settled_cage = match backend.restore_minimized_viewport(margins) {
                            Ok(c) => c,
                            Err(MotorError::BlenderWindowNotFound(_)) => continue,
                            Err(other) => return Err(other),
                        };
                        backend.focus_viewport(&settled_cage)?;
                        logger::log_info(
                            "motor_3d",
                            &format!(
                                "Blender listo tras arranque automatico: '{}'",
                                settled_cage.window_title
                            ),
                        );
                        return Ok(BlenderReadyResult {
                            cage: settled_cage,
                            launched_new_process: true,
                            executable_used: Some(exe),
                        });
                    }
                    Err(MotorError::BlenderWindowNotFound(_)) => {}
                    Err(other) => return Err(other),
                }
            }

            Err(MotorError::BlenderLaunchFailed(format!(
                "Se lanzo Blender ('{}'), pero su ventana principal no aparecio tras {}s.",
                exe.display(),
                timeout_secs.max(1)
            )))
        }
        Err(other) => Err(other),
    }
}

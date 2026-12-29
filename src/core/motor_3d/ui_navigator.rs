//! Navigation is a closed loop. The graph proposes a single step, never a
//! sequence of unchecked inputs. Only a new screen observation can confirm it.
use super::ui_graph::{
    canonical_label, UIAction, UIElement, UIMode, UIStateGraph, UIStateSnapshot,
};
use super::ui_perception::{observe_after_action, observe_ui};
use super::{
    ensure_blender_window_ready, MotorAdapter3D, MotorBackend, MotorError, MotorHands, MotorKey,
    MotorPracticeConfig, ScreenRect, ViewportCapturer, WindowCage,
};
use crate::core::imaginator::{assert_strict_lab_path, replace_lab_snapshot};
use crate::core::mind::normalize_key;
use crate::core::senses::vision_gpu::VisionGpuEngine;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

pub const TITLE_GUARD_PX: i32 = 32;
const MICRO_STEPS: usize = 8;

fn normal(label: &str) -> String {
    normalize_key(canonical_label(label))
}

// Only explicit navigation controls can become learned mouse targets.
// Free-form OCR text, file names and arbitrary menu entries stay off disk.
pub(super) fn is_navigation_label(label: &str) -> bool {
    matches!(
        normal(label).as_str(),
        "sculpting"
            | "sculpti"
            | "sculpt"
            | "sculpt mode"
            | "object mode"
            | "edit mode"
            | "layout"
            | "modeling"
            | "modelling"
            | "uv editing"
            | "uv editor"
            | "3d viewport"
            | "image editor"
            | "shader editor"
            | "shading"
            | "texture paint"
            | "modo objeto"
            | "modo edicion"
            | "modo esculpir"
            | "modo escultura"
            | "esculpido"
            | "escultura"
            | "esculpir"
            | "modelado"
            | "vista 3d"
            | "editor de imagenes"
            | "editor de sombreado"
            | "edicion uv"
            | "sombreado"
    )
}

fn dangerous(label: &str, title: &str) -> bool {
    let compact: String = normalize_key(label)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    [
        "quit",
        "exit",
        "close",
        "salir",
        "cerrar",
        "delete",
        "eliminar",
        "remove",
        "save",
        "guardar",
        "overwrite",
        "sobrescribir",
        "format",
        "resetfactory",
        "factoryreset",
        "borrar",
        "quitar",
        "descartar",
        "discard",
        "restablecer",
    ]
    .iter()
    .any(|bad| compact.contains(bad))
        || ((compact.contains("new") || compact.contains("nuevo"))
            && (!normal(title).contains("unsaved") || normal(title).contains(".blend")))
}

pub(super) fn chord(keys: &[String]) -> Option<&'static [MotorKey]> {
    use MotorKey::*;
    if keys
        .iter()
        .any(|s| s.is_empty() || s.contains('+') || s.trim() != s)
    {
        return None;
    }
    Some(match keys.join("+").to_ascii_lowercase().as_str() {
        "esc" | "escape" => &[Escape],
        "tab" => &[Tab],
        "ctrl+tab" => &[Ctrl, Tab],
        "shift+f5" => &[Shift, F5],
        "numpad1" => &[Numpad1],
        "numpad3" => &[Numpad3],
        "numpad7" => &[Numpad7],
        "left" => &[Left],
        "right" => &[Right],
        "up" => &[Up],
        "down" => &[Down],
        "enter" => &[Enter],
        _ => return None,
    })
}

fn point(rect: ScreenRect, nx: f32, ny: f32) -> Option<(i32, i32)> {
    if !rect.is_valid() || !(0.0..=1.0).contains(&nx) || !(0.0..=1.0).contains(&ny) {
        return None;
    }
    let x = rect.left + ((rect.width() - 1) as f32 * nx).round() as i32;
    let y = rect.top + ((rect.height() - 1) as f32 * ny).round() as i32;
    Some((x, y))
}

fn sculpt_tab(label: &str) -> bool {
    matches!(normal(label).as_str(), "sculpti" | "sculpting" | "sculpt")
}

// GetClientRect excludes the native caption. Blender can place its workspace
// strip inside the extra 32 px buffer, at y=12 on a compact layout. In this
// strip only a freshly identified tab in a verified workspace row may be used.
fn workspace_row(visible: &[UIElement], x: f32, y: f32, rect: ScreenRect) -> bool {
    visible.iter().any(|e| {
        matches!(
            normal(&e.label).as_str(),
            "layout" | "modeling" | "modelling"
        ) && e.nx < x
            && (e.ny - y).abs() * rect.height() as f32 <= 6.0
    })
}

pub fn is_action_safe(action: &UIAction, window_title: &str, full_app_rect: ScreenRect) -> bool {
    if !full_app_rect.is_valid() {
        return false;
    }
    match action {
        UIAction::ClickElement {
            label,
            rel_x,
            rel_y,
        } => {
            if dangerous(label, window_title) || !is_navigation_label(label) {
                return false;
            }
            point(full_app_rect, *rel_x, *rel_y).is_some_and(|(x, y)| {
                let top = y - full_app_rect.top;
                full_app_rect.contains(x, y)
                    && (top >= TITLE_GUARD_PX || (top >= 10 && *rel_x >= 0.25 && sculpt_tab(label)))
                    && !(top < 72 && full_app_rect.right - x <= 160)
            })
        }
        UIAction::Hotkey { keys } => chord(keys).is_some(),
    }
}

fn click(e: &UIElement) -> UIAction {
    UIAction::ClickElement {
        label: normal(&e.label),
        rel_x: e.nx,
        rel_y: e.ny,
    }
}
fn hotkey(keys: &str) -> UIAction {
    UIAction::Hotkey {
        keys: keys.split('+').map(String::from).collect(),
    }
}

impl UIAction {
    fn menu_hint(&self) -> Option<(f32, f32)> {
        match self {
            Self::ClickElement {
                label,
                rel_x,
                rel_y,
            } if matches!(normal(label).as_str(), "object mode" | "edit mode") => {
                Some((*rel_x, *rel_y))
            }
            Self::Hotkey { keys } if chord(keys) == Some(&[MotorKey::Ctrl, MotorKey::Tab][..]) => {
                Some((0.5, 0.5))
            }
            _ => None,
        }
    }

    /// Resolve from current OCR first. A stale coordinate must never override
    /// a visible control, even if the new control is in the exclusion zone.
    pub fn resolve_click(&self, visible: &[UIElement], cage: &WindowCage) -> Option<(i32, i32)> {
        let Self::ClickElement {
            label,
            rel_x,
            rel_y,
        } = self
        else {
            return None;
        };
        let rect = cage.full_app_rect;
        if !is_navigation_label(label) || dangerous(label, &cage.window_title) {
            return None;
        }
        let nearest = visible
            .iter()
            .filter(|e| normal(&e.label) == normal(label))
            .min_by(|a, b| {
                let dist = |e: &UIElement| (e.nx - rel_x).hypot(e.ny - rel_y);
                dist(a).total_cmp(&dist(b))
            });
        let (nx, ny) = nearest.map_or((*rel_x, *rel_y), |e| (e.nx, e.ny));
        let target = Self::ClickElement {
            label: label.clone(),
            rel_x: nx,
            rel_y: ny,
        };
        if !is_action_safe(&target, &cage.window_title, rect) {
            return None;
        }
        let (x, y) = point(rect, nx, ny)?;
        if y - rect.top < TITLE_GUARD_PX
            && (nearest.is_none() || !workspace_row(visible, nx, ny, rect))
        {
            return None;
        }
        if normal(label) == "sculpti" && (nearest.is_none() || ny > 0.16) {
            return None;
        }
        for e in visible {
            let Some((ox, oy)) = point(rect, e.nx, e.ny) else {
                continue;
            };
            if (ox - x).abs() <= 64
                && (oy - y).abs() <= 16
                && (dangerous(&e.label, &cage.window_title)
                    || (nearest.is_none()
                        && !e.label.trim().is_empty()
                        && !normal(label).starts_with(&normal(&e.label))))
            {
                return None;
            }
        }
        Some((x, y))
    }

    fn description(&self) -> String {
        match self {
            Self::ClickElement { label, .. } => format!("ClickElement({label})"),
            Self::Hotkey { keys } => format!("Hotkey({})", keys.join("+")),
        }
    }
}

fn target_rank(label: &str, goal: Option<&str>) -> u8 {
    let title = normal(label);
    let compact = title.replace(' ', "");
    if goal.is_some_and(|g| normal(g).replace([' ', '_', '-'], "") == compact) {
        return 0;
    }
    match title.as_str() {
        "sculpt mode" | "modo esculpir" | "modo escultura" => 0,
        "sculpt" | "sculpti" | "sculpting" => 1,
        "object mode" | "modo objeto" | "edit mode" | "modo edicion" | "3d viewport"
        | "vista 3d" => 2,
        _ => 6,
    }
}

fn is_dialog(snapshot: &UIStateSnapshot, title: &str) -> bool {
    dangerous(title, "") && !normal(title).contains("unsaved") && !normal(title).contains(".blend")
        || snapshot.ocr_elements.iter().any(|e| {
            let label = normal(&e.label);
            matches!(
                label.as_str(),
                "cancel"
                    | "cancelar"
                    | "don't save"
                    | "no guardar"
                    | "overwrite"
                    | "sobrescribir"
                    | "discard"
                    | "descartar"
            ) || (dangerous(&label, title)
                && e.ny > 0.20
                && e.ny < 0.85
                && e.nx > 0.18
                && e.nx < 0.82)
        })
}

pub(super) fn confirmed_mode(snapshot: &UIStateSnapshot, cage: &WindowCage) -> Option<UIMode> {
    if is_dialog(snapshot, &cage.window_title)
        || snapshot.ocr_elements.iter().any(|e| {
            e.nx < 0.46
                && e.ny < 0.20
                && ["armature", "pose mode", "modo pose"]
                    .iter()
                    .any(|s| normal(&e.label).contains(s))
        })
    {
        None
    } else {
        Some(snapshot.detected_mode)
    }
}

impl UIStateGraph {
    /// Prioritize untried controls, with deterministic tie-breaking for replays.
    pub fn select_exploration_action(
        &self,
        current: &UIStateSnapshot,
        visible: &[UIElement],
        cage: &WindowCage,
        goal: Option<&str>,
    ) -> Option<UIAction> {
        self.select_unblocked(current, visible, cage, goal, |_| true)
    }

    fn select_unblocked(
        &self,
        current: &UIStateSnapshot,
        visible: &[UIElement],
        cage: &WindowCage,
        goal: Option<&str>,
        allowed: impl Fn(&UIAction) -> bool,
    ) -> Option<UIAction> {
        if is_dialog(current, &cage.window_title) {
            return Some(hotkey("Esc"));
        }
        let sculpt = goal.is_none_or(|g| UIMode::SculptMode.matches_goal(g))
            && current.detected_mode != UIMode::SculptMode;
        let menu = current.detected_mode == UIMode::ModeMenuOpen;
        let mut choices = Vec::new();
        for element in visible {
            if !is_navigation_label(&element.label) {
                continue;
            }
            if menu && sculpt_tab(&element.label) && element.ny <= 0.08 {
                continue;
            }
            let action = click(element);
            if !allowed(&action) || action.resolve_click(visible, cage).is_none() {
                continue;
            }
            let priority = target_rank(&element.label, goal);
            if sculpt && menu && priority > 1 {
                // Do not toggle the selector or switch to an unrelated mode
                // when the menu is open. Esc is safe if the target is unreadable.
                continue;
            }
            choices.push((priority, action));
        }
        let editor = matches!(
            current.detected_mode,
            UIMode::ImageEditor | UIMode::UvEditor | UIMode::ShaderEditor
        );
        for (priority, key) in [
            (if editor { 0 } else { 4 }, "Shift+F5"),
            (if menu { 0 } else { 5 }, "Esc"),
            (if sculpt { 3 } else { 5 }, "Ctrl+Tab"),
            (7, "Tab"),
            (8, "Numpad1"),
            (9, "Numpad3"),
            (10, "Numpad7"),
        ] {
            // Enter/arrow keys may accept a dialog or activate a destructive menu.
            // They are never proposed as blind exploration actions.
            let action = hotkey(key);
            if menu && sculpt && key != "Esc" {
                continue;
            }
            if allowed(&action) && is_action_safe(&action, &cage.window_title, cage.full_app_rect) {
                choices.push((priority, action));
            }
        }
        choices
            .into_iter()
            .min_by_key(|(priority, a)| {
                let direct = sculpt && *priority <= 1 && matches!(a, UIAction::ClickElement { .. });
                (
                    !direct,
                    if direct { *priority } else { 0 },
                    self.attempts(&current.state_id, a),
                    *priority,
                    a.key(),
                )
            })
            .map(|(_, a)| a)
    }
}

fn checked_target(
    action: &UIAction,
    snapshot: &UIStateSnapshot,
    cage: &WindowCage,
) -> Option<UIAction> {
    if is_dialog(snapshot, &cage.window_title) && action != &hotkey("Esc") {
        return None;
    }
    match action {
        UIAction::ClickElement { label, .. } => {
            if (snapshot.detected_mode == UIMode::ModeMenuOpen
                || matches!(normal(label).as_str(), "sculpt" | "sculpti" | "sculpt mode"))
                && !snapshot
                    .ocr_elements
                    .iter()
                    .any(|e| normal(&e.label) == normal(label))
            {
                return None;
            }
            let (x, y) = action.resolve_click(&snapshot.ocr_elements, cage)?;
            // Even a stored route is untrusted. Blindly replaying a coordinate
            // on a completely unreadable window is not evidence of a target.
            if snapshot.ocr_elements.is_empty() {
                return None;
            }
            let r = cage.full_app_rect;
            Some(UIAction::ClickElement {
                label: normal(label),
                rel_x: (x - r.left) as f32 / (r.width() - 1) as f32,
                rel_y: (y - r.top) as f32 / (r.height() - 1) as f32,
            })
        }
        UIAction::Hotkey { keys } => {
            let mapped = chord(keys)?;
            // A stored Enter without an identified focused navigation item
            // could confirm an unrelated file prompt. We cannot prove that focus.
            if mapped == [MotorKey::Enter] {
                return None;
            }
            Some(action.clone())
        }
    }
}

pub(super) fn send<B: MotorBackend + ?Sized>(
    hands: &MotorHands<'_, B>,
    cage: &WindowCage,
    obs: &UIStateSnapshot,
    action: &UIAction,
) -> Result<UIAction, MotorError> {
    let unsafe_action =
        || MotorError::InvalidConfig("Acción de interfaz bloqueada por seguridad".into());
    let resolved = checked_target(action, obs, cage).ok_or_else(unsafe_action)?;
    if !is_action_safe(&resolved, &cage.window_title, cage.full_app_rect) {
        return Err(unsafe_action());
    }
    let (target, keys) = match &resolved {
        UIAction::ClickElement { rel_x, rel_y, .. } => (
            point(cage.full_app_rect, *rel_x, *rel_y).ok_or_else(unsafe_action)?,
            None,
        ),
        UIAction::Hotkey { keys } => (
            cage.norm_to_screen(0.5, 0.5),
            Some(chord(keys).ok_or_else(unsafe_action)?),
        ),
    };
    if !cage.contains_app_point(target.0, target.1)
        || (keys.is_some() && target.1 - cage.full_app_rect.top < TITLE_GUARD_PX)
    {
        return Err(unsafe_action());
    }
    hands.navigate_control(cage, target, keys)?;
    Ok(resolved)
}

#[derive(Clone, Copy)]
enum Task<'a> {
    Explore {
        cycles: usize,
        goal: Option<&'a str>,
    },
    Sculpt,
}

pub struct UINavigator {
    graph: UIStateGraph,
    root: PathBuf,
    app: String,
}

struct CursorWatch<'a>(&'a super::TripleKillSwitch);
impl Drop for CursorWatch<'_> {
    fn drop(&mut self) {
        self.0.set_expected_cursor(None);
    }
}

impl UINavigator {
    pub fn load(lab_root: &Path, app: &str) -> Result<Self, MotorError> {
        let app = normal(app);
        let graph = UIStateGraph::load(lab_root, &app)?;
        Ok(Self {
            graph,
            root: lab_root.to_owned(),
            app,
        })
    }

    // Each run owns an immutable journal. It contains only normalized
    // navigation controls, never screenshots, titles or free-form OCR.
    fn journal(&self, lines: &str) -> Result<(), MotorError> {
        if lines.is_empty() {
            return Ok(());
        }
        let seq = super::MOTOR_RECORD_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let name = format!(
            "ui_{}_{}_{}_{}.log",
            self.app,
            std::process::id(),
            chrono::Utc::now().format("%Y%m%dT%H%M%S%f"),
            seq
        );
        let path = self.root.join("logs").join(name);
        assert_strict_lab_path(&path)
            .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;
        replace_lab_snapshot(&path, lines.as_bytes(), None).map_err(|e| {
            MotorError::PersistFailed {
                path,
                reason: e.to_string(),
            }
        })?;
        Ok(())
    }

    fn run<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized>(
        &mut self,
        motor: &MotorAdapter3D<'_, B, C>,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
        mut vision: Option<&mut VisionGpuEngine>,
        task: Task<'_>,
    ) -> Result<(UIStateSnapshot, usize), MotorError> {
        let _scope = crate::core::logger::lab_scope();
        let (limit, goal, setup) = match task {
            Task::Explore { cycles, goal } => (cycles, goal, false),
            Task::Sculpt => (
                self.graph
                    .state_count()
                    .saturating_mul(2)
                    .saturating_add(MICRO_STEPS),
                Some("sculpt_mode"),
                true,
            ),
        };
        let hands = MotorHands::new(motor.backend, motor.kill_switch);
        let _watch = CursorWatch(motor.kill_switch);
        motor.check_ui_focus(cage)?;
        motor
            .kill_switch
            .set_expected_cursor(motor.backend.cursor_pos());
        let mut frame = cage.clone();
        let mut current = observe_ui(&self.app, motor.capturer, &frame, vision.as_deref_mut())?;
        let mut journal = String::new();
        let mut steps = 0;
        let mut unexplored = 0;
        let mut failed = BTreeSet::new();
        let mut last_click = None;
        let mut route_start = current.state_id.clone();
        let mut route_steps = 0;
        let mut route_attempts = BTreeSet::new();
        for cycle in 1..=limit {
            motor.check_ui_focus(&frame)?;
            if setup && confirmed_mode(&current, &frame) == Some(UIMode::SculptMode) {
                break;
            }
            let refreshed = motor.refresh_ui_cage(&frame, cfg)?;
            if refreshed.full_app_rect != frame.full_app_rect {
                frame = refreshed;
                current = observe_ui(&self.app, motor.capturer, &frame, vision.as_deref_mut())?;
                motor.check_ui_focus(&frame)?;
                if setup && confirmed_mode(&current, &frame) == Some(UIMode::SculptMode) {
                    break;
                }
            } else {
                frame = refreshed;
            }
            let returning = goal.is_some_and(|g| {
                confirmed_mode(&current, &frame).is_some_and(|m| m.matches_goal(g))
            });
            let route = goal.filter(|_| !returning).and_then(|g| {
                self.graph
                    .find_path(&current.state_id, |m| m.matches_goal(g))
            });
            // History may prefer an old route or a button which has already
            // failed here. Fresh OCR wins when the goal itself is visible.
            let allowed = |a: &UIAction| {
                !matches!(a, UIAction::ClickElement { .. })
                    || (last_click.as_ref() != Some(&a.key())
                        && !failed.contains(&(current.state_id.clone(), a.key())))
            };
            let desired = goal.filter(|_| !returning);
            let proposal = self.graph.select_unblocked(
                &current,
                &current.ocr_elements,
                &frame,
                desired,
                allowed,
            );
            let direct = matches!(&proposal, Some(UIAction::ClickElement {label, ..})
                if desired.is_none_or(|g| UIMode::SculptMode.matches_goal(g))
                && current.detected_mode != UIMode::SculptMode && target_rank(label, desired) <= 1);
            let learned = route
                .as_ref()
                .and_then(|r| r.first())
                .filter(|a| allowed(a))
                .filter(|a| !failed.contains(&(current.state_id.clone(), a.key())))
                .filter(|a| !direct || proposal.as_ref().is_some_and(|p| p.key() == a.key()))
                .filter(|a| checked_target(a, &current, &frame).is_some())
                .filter(|a| route_attempts.insert((current.state_id.clone(), a.key())))
                .cloned();
            let plan = if let Some(next) = learned {
                if cfg.live_panel && setup {
                    println!("[2/3] Navegando UI (estado actual: {} -> ruta aprendida {} pasos -> SculptMode)",current.detected_mode.label(),route.as_ref().map_or(0,Vec::len));
                }
                next
            } else {
                if setup && unexplored >= MICRO_STEPS {
                    break;
                }
                unexplored += 1;
                let Some(a) = proposal else {
                    break;
                };
                a
            };
            if is_dialog(&current, &frame.window_title)
                && failed.contains(&(current.state_id.clone(), plan.key()))
            {
                break;
            }
            // Abort a stale frame rather than clicking a newly moved window.
            motor.verify_ui_geometry(&frame, cfg)?;
            let action = send(&hands, &frame, &current, &plan)?;
            last_click = matches!(action, UIAction::ClickElement { .. }).then(|| action.key());
            steps += 1;
            motor
                .kill_switch
                .set_expected_cursor(motor.backend.cursor_pos());
            motor.verify_ui_geometry(&frame, cfg)?;
            let after = observe_after_action(
                &self.app,
                motor.capturer,
                &frame,
                vision.as_deref_mut(),
                action.menu_hint(),
            )?;
            motor.verify_ui_geometry(&frame, cfg)?;
            let different = after.state_id != current.state_id;
            let status = if !different {
                failed.insert((current.state_id.clone(), action.key()));
                "SIN CAMBIO"
            } else if !self.graph.contains_state(&after.state_id) {
                "NUEVO ESTADO"
            } else {
                "TRANSICION OK"
            };
            self.graph.record_transition(&current, &action, &after);
            self.graph.save(&self.root)?;
            let prefix = if setup {
                "[2/3] Navegando UI".to_owned()
            } else {
                format!("[UI ciclo {cycle}/{limit}]")
            };
            let line = format!(
                "{prefix} estado: {} -> accion: {} -> nuevo: {} ({status} | estados={} aristas={})",
                current.detected_mode.label(),
                action.description(),
                after.detected_mode.label(),
                self.graph.state_count(),
                self.graph.edge_count()
            );
            if cfg.live_panel {
                println!("{line}");
            }
            journal.push_str(&line);
            journal.push('\n');
            if different {
                route_steps += 1;
            }
            if goal
                .is_some_and(|g| confirmed_mode(&after, &frame).is_some_and(|m| m.matches_goal(g)))
            {
                if !returning && route_steps > 0 {
                    let line=format!("{prefix} Ruta confirmada desde {route_start} hasta {} en {route_steps} pasos",after.detected_mode.label());
                    if cfg.live_panel {
                        println!("{line}");
                    }
                    journal.push_str(&line);
                    journal.push('\n');
                }
                route_steps = 0;
                route_attempts.clear();
                failed.clear();
            } else if returning {
                route_start = after.state_id.clone();
                route_steps = 0;
            }
            current = after;
        }
        self.journal(&journal)?;
        Ok((current, steps))
    }
}

impl<B: MotorBackend + ?Sized, C: ViewportCapturer + ?Sized> MotorAdapter3D<'_, B, C> {
    fn check_ui_focus(&self, cage: &WindowCage) -> Result<(), MotorError> {
        let cursor = self.backend.cursor_pos();
        self.kill_switch.check(cursor)?;
        if cursor.is_none() || !self.backend.is_viewport_foreground(cage) {
            self.kill_switch
                .trip_with(super::KillSwitchReason::FocusLost);
            return Err(MotorError::KillSwitchTriggered {
                reason: super::KillSwitchReason::FocusLost,
            });
        }
        Ok(())
    }

    fn refresh_ui_cage(
        &self,
        original: &WindowCage,
        cfg: &MotorPracticeConfig,
    ) -> Result<WindowCage, MotorError> {
        self.check_ui_focus(original)?;
        let fresh = self.backend.locate_viewport(cfg.margins)?;
        if fresh.hwnd != original.hwnd {
            self.kill_switch
                .trip_with(super::KillSwitchReason::FocusLost);
            return Err(MotorError::KillSwitchTriggered {
                reason: super::KillSwitchReason::FocusLost,
            });
        }
        Ok(fresh)
    }

    pub(super) fn verify_ui_geometry(
        &self,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
    ) -> Result<(), MotorError> {
        let fresh = self.refresh_ui_cage(cage, cfg)?;
        if fresh.full_app_rect != cage.full_app_rect {
            return Err(MotorError::CaptureFailed(
                "La ventana cambió durante la acción de interfaz".into(),
            ));
        }
        Ok(())
    }

    pub fn explore_app_ui(
        &self,
        app_id: &str,
        cycles: usize,
        goal: Option<&str>,
        cfg: &MotorPracticeConfig,
        vision_gpu: Option<&mut VisionGpuEngine>,
    ) -> Result<(), MotorError> {
        let _scope = crate::core::logger::lab_scope();
        if normal(app_id) != "blender" || cycles == 0 {
            return Err(MotorError::InvalidConfig(
                "Se requiere Blender y al menos un ciclo UI".into(),
            ));
        }
        if goal.is_some_and(|g| {
            ![
                UIMode::ImageEditor,
                UIMode::UvEditor,
                UIMode::ObjectMode,
                UIMode::EditMode,
                UIMode::ShaderEditor,
                UIMode::SculptMode,
            ]
            .iter()
            .any(|m| m.matches_goal(g))
        }) {
            return Err(MotorError::InvalidConfig("Objetivo UI desconocido".into()));
        }
        let mut nav = UINavigator::load(&cfg.lab_root, app_id)?;
        let launcher = if cfg.auto_launch_blender {
            self.launcher
        } else {
            None
        };
        let ready = ensure_blender_window_ready(
            self.backend,
            launcher,
            self.kill_switch,
            cfg.margins,
            cfg.launch_timeout_secs,
        )?;
        for sec in (1..=cfg.countdown_secs).rev() {
            if cfg.live_panel {
                println!(
                    "Explorando en {sec} s. Ctrl+C o esquina superior izquierda para detener."
                );
            }
            for _ in 0..20 {
                self.check_ui_focus(&ready.cage)?;
                self.backend.sleep_ms(50);
            }
        }
        let cage = self.refresh_ui_cage(&ready.cage, cfg)?;
        nav.run(self, &cage, cfg, vision_gpu, Task::Explore { cycles, goal })?;
        Ok(())
    }

    pub(super) fn navigate_sculpt(
        &self,
        cage: &WindowCage,
        cfg: &MotorPracticeConfig,
        vision: Option<&mut VisionGpuEngine>,
    ) -> Result<(UIStateSnapshot, usize), MotorError> {
        let mut nav = UINavigator::load(&cfg.lab_root, "blender")?;
        nav.run(self, cage, cfg, vision, Task::Sculpt)
    }
}

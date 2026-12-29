//! Observed UI states and directed, reliability-weighted navigation routes.
//! A failed attempt belongs to its action, never to a fictitious self-edge.

use super::ui_navigator::is_navigation_label;
use super::window_cage::MotorError;
use crate::core::imaginator::{assert_strict_lab_path, replace_lab_snapshot, ImaginationError};
use crate::core::mind::normalize_key;
use serde::{Deserialize, Serialize};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum UIMode {
    SculptMode,
    ObjectMode,
    EditMode,
    ImageEditor,
    UvEditor,
    ShaderEditor,
    ModeMenuOpen,
    Unknown(u64),
}

impl UIMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::SculptMode => "SculptMode",
            Self::ObjectMode => "ObjectMode",
            Self::EditMode => "EditMode",
            Self::ImageEditor => "ImageEditor",
            Self::UvEditor => "UvEditor",
            Self::ShaderEditor => "ShaderEditor",
            Self::ModeMenuOpen => "ModeMenuOpen",
            Self::Unknown(_) => "Unknown",
        }
    }

    pub fn matches_goal(&self, goal: &str) -> bool {
        let compact = normalize_key(goal).replace([' ', '-', '_'], "");
        self.label().eq_ignore_ascii_case(&compact)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UIElement {
    pub label: String,
    pub nx: f32,
    pub ny: f32,
}

impl UIElement {
    fn in_viewport_header(&self) -> bool {
        (0.04..=0.14).contains(&self.ny)
    }

    fn in_mode_selector(&self) -> bool {
        self.in_viewport_header() && (0.0..=0.45).contains(&self.nx)
    }

    fn on_workspace_row(&self, elements: &[Self], height: u32) -> bool {
        elements.iter().any(|other| {
            (other.ny - self.ny).abs() * height as f32 <= 6.0
                && matches!(
                    normalize_key(&other.label).as_str(),
                    "layout" | "modeling" | "modelling" | "shading"
                )
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct UIStateSnapshot {
    pub app_id: String,
    pub ocr_elements: Vec<UIElement>,
    pub detected_mode: UIMode,
    pub state_id: String,
}

// Navigation and classification must agree, including on OCR punctuation.
// Only accept a whole label, never the safe part of an unsafe command.
pub(super) fn canonical_label(text: &str) -> &str {
    let key: String = normalize_key(text)
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect();
    match key.as_str() {
        "objectmode" | "objectmodev" | "objectmodeview" | "obiectmode" | "obiectmodev"
        | "obiectmodeview" | "modoobjeto" => "Object Mode",
        "sculptmode" | "sculptmodev" | "sculptmodevview" | "sculptmodeview" | "modoesculpir"
        | "modoescultura" => "Sculpt Mode",
        "editmode" | "editmodev" | "editmodeview" | "modoedicion" => "Edit Mode",
        "posemode" | "modopose" => "Pose Mode",
        "vertexpaint" => "Vertex Paint",
        "weightpaint" => "Weight Paint",
        "texturepaint" => "Texture Paint",
        "sculpt" | "esculpir" => "Sculpt",
        "sculp" | "sculpti" | "sculptin" => "Sculpti",
        "sculpting" | "escultura" | "esculpido" => "Sculpting",
        "imageeditor" | "editordeimagenes" => "Image Editor",
        "uveditor" | "editoruv" => "UV Editor",
        "shadereditor" | "editordesombreado" => "Shader Editor",
        "3dviewport" | "vista3d" => "3D Viewport",
        "uv" => "UV",
        "vertex" | "vertice" => "Vertex",
        "edge" | "arista" => "Edge",
        "face" | "cara" => "Face",
        "view" => "View",
        "image" => "Image",
        "add" => "Add",
        "node" => "Node",
        _ => text.trim(),
    }
}

impl UIStateSnapshot {
    pub(super) fn from_ocr(
        app_id: String,
        ocr_elements: Vec<UIElement>,
        height: u32,
        toolbar_color: bool,
    ) -> Self {
        let mut seen = BTreeSet::new();
        let mut header = BTreeSet::new();
        let mut selector = BTreeSet::new();
        let mut paint_option = false;
        for e in &ocr_elements {
            // Keep the workspace strip in ocr_elements for navigation, but it
            // cannot establish a mode or count as an entry in the mode menu.
            if !(0.0..=1.0).contains(&e.nx) || !(0.04..=1.0).contains(&e.ny) {
                continue;
            }
            let label = canonical_label(&e.label);
            if matches!(label, "Sculpting" | "Sculpti")
                || (matches!(label, "Texture Paint" | "Sculpt")
                    && e.on_workspace_row(&ocr_elements, height))
            {
                continue;
            }
            seen.insert(label);
            paint_option |= matches!(label, "Vertex Paint" | "Weight Paint" | "Texture Paint")
                && e.ny > 0.08
                && e.nx < 0.8;
            if !e.in_viewport_header() {
                continue;
            }
            header.insert(label);
            if !e.in_mode_selector() || e.ny * (height as f32) < 18.0 {
                continue;
            }
            // A bare Sculpt to the right of View is a menu, not the selector.
            if label == "Sculpt"
                && ocr_elements.iter().any(|other| {
                    other.nx < e.nx
                        && (other.ny - e.ny).abs() * height as f32 <= 6.0
                        && canonical_label(&other.label) == "View"
                })
            {
                continue;
            }
            selector.insert(label);
        }
        let active_sculpt = selector.contains("Sculpt Mode")
            || (selector.contains("Sculpt")
                && toolbar_color
                && !header.contains("Vertex")
                && !header.contains("Pose Mode"));
        let choices = ["Object Mode", "Edit Mode", "Sculpt Mode", "Pose Mode"]
            .iter()
            .filter(|s| seen.contains(**s))
            .count();
        // If only one mode survived OCR in an open popup, nearby paint modes
        // still distinguish its entries from an active mode in the header.
        let detected_mode = if choices >= 2
            || (seen.contains("Sculpt Mode") && !active_sculpt)
            || (paint_option && (choices > 0 || seen.contains("Sculpt")))
        {
            UIMode::ModeMenuOpen
        } else if active_sculpt && !seen.contains("Object Mode") && !seen.contains("Edit Mode") {
            UIMode::SculptMode
        } else if selector.contains("Edit Mode")
            || ["Vertex", "Edge", "Face"]
                .iter()
                .all(|s| header.contains(*s))
        {
            UIMode::EditMode
        } else if selector.contains("Object Mode") {
            UIMode::ObjectMode
        } else if seen.contains("UV Editor") || seen.contains("UV") {
            UIMode::UvEditor
        } else if seen.contains("Shader Editor")
            || (header.contains("Node") && header.contains("Add"))
        {
            UIMode::ShaderEditor
        } else if seen.contains("Image Editor")
            || (header.contains("Image") && header.contains("View"))
        {
            UIMode::ImageEditor
        } else {
            // Keep the legacy enum shape for JSON compatibility. Unknown is one
            // state per app, independent of OCR noise, coordinates and pixels.
            UIMode::Unknown(0)
        };
        // ModeMenuOpen already encodes the menu flag and is never SculptMode.
        let state_id = format!("{app_id}::{}", detected_mode.label());
        Self {
            app_id,
            ocr_elements,
            detected_mode,
            state_id,
        }
    }

    pub(super) fn hud_summary(&self) -> String {
        let mut hud: Vec<_> = self.ocr_elements.iter().filter(|e| e.ny <= 0.20).collect();
        hud.sort_by(|a, b| {
            let rank = |e: &UIElement| {
                let mode = e.in_mode_selector()
                    && matches!(
                        canonical_label(&e.label),
                        "Object Mode" | "Edit Mode" | "Sculpt Mode" | "Pose Mode"
                    );
                (
                    !mode,
                    !e.in_viewport_header(),
                    !is_navigation_label(&e.label),
                    e.nx > 0.50,
                )
            };
            rank(a)
                .cmp(&rank(b))
                .then(a.ny.total_cmp(&b.ny))
                .then(a.nx.total_cmp(&b.nx))
        });
        let mut tokens = Vec::new();
        for e in hud {
            let token: String = e
                .label
                .trim()
                .chars()
                .filter(|c| !c.is_control())
                .take(48)
                .collect();
            if !token.is_empty() && !tokens.contains(&token) {
                tokens.push(token);
                if tokens.len() == 5 {
                    break;
                }
            }
        }
        format!(
            "detected_mode={} | OCR HUD=[{}]",
            self.detected_mode.label(),
            tokens.join(" | ")
        )
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum UIAction {
    ClickElement {
        label: String,
        rel_x: f32,
        rel_y: f32,
    },
    Hotkey {
        keys: Vec<String>,
    },
}

impl UIAction {
    /// Movement of an OCR label after resizing must not reset its history.
    pub fn key(&self) -> String {
        match self {
            Self::ClickElement { label, .. } => format!("click:{}", normalize_key(label)),
            Self::Hotkey { keys } => format!("key:{}", normalize_key(&keys.join("+"))),
        }
    }

    fn valid(&self) -> bool {
        match self {
            Self::ClickElement {
                label,
                rel_x,
                rel_y,
            } => {
                is_navigation_label(label)
                    && (0.0..=1.0).contains(rel_x)
                    && (0.0..=1.0).contains(rel_y)
            }
            Self::Hotkey { keys } => super::ui_navigator::chord(keys).is_some(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Transition {
    to_state: String,
    successes: u64,
    success_rate: f64,
    last_seen: i64,
}

/// A shortcut may land in different editors. Each observed destination has
/// its own numerator, with all attempts from this state as the denominator.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ActionHistory {
    action: UIAction,
    attempts: u64,
    last_seen: i64,
    transitions: Vec<Transition>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct StateNode {
    mode: UIMode,
    visits: u64,
    ocr_frequencies: BTreeMap<String, u64>,
    actions: BTreeMap<String, ActionHistory>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UIStateGraph {
    app_id: String,
    states: BTreeMap<String, StateNode>,
    /// Exact bytes read from disk for compare-and-swap under the lab writer lock.
    #[serde(skip)]
    previous: Option<Vec<u8>>,
    #[serde(skip)]
    last_state: Option<String>,
}

impl UIStateGraph {
    pub fn new(app_id: &str) -> Self {
        Self {
            app_id: normalize_key(app_id),
            states: BTreeMap::new(),
            previous: None,
            last_state: None,
        }
    }

    pub fn contains_state(&self, state: &str) -> bool {
        self.states.contains_key(state)
    }

    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    pub fn edge_count(&self) -> usize {
        self.states
            .values()
            .flat_map(|n| n.actions.values())
            .map(|a| a.transitions.len())
            .sum()
    }

    pub fn attempts(&self, state: &str, action: &UIAction) -> u64 {
        self.states
            .get(state)
            .and_then(|n| n.actions.get(&action.key()))
            .map_or(0, |a| a.attempts)
    }

    fn visit(&mut self, obs: &UIStateSnapshot) {
        let node = self
            .states
            .entry(obs.state_id.clone())
            .or_insert_with(|| StateNode {
                mode: obs.detected_mode,
                visits: 0,
                ocr_frequencies: BTreeMap::new(),
                actions: BTreeMap::new(),
            });
        node.visits = node.visits.saturating_add(1);
        // Count a label once per observation even when OCR strips overlap.
        let labels: BTreeSet<_> = obs
            .ocr_elements
            .iter()
            .map(|e| normalize_key(canonical_label(&e.label)))
            .filter(|label| label.len() <= 128 && is_navigation_label(label))
            .collect();
        for label in labels {
            let count = node.ocr_frequencies.entry(label).or_default();
            *count = count.saturating_add(1);
        }
    }

    pub fn record_transition(
        &mut self,
        before: &UIStateSnapshot,
        action: &UIAction,
        after: &UIStateSnapshot,
    ) {
        if !action.valid()
            || [before, after].iter().any(|obs| {
                obs.app_id != self.app_id
                    || obs.state_id.is_empty()
                    || self
                        .states
                        .get(&obs.state_id)
                        .is_some_and(|node| node.mode != obs.detected_mode)
            })
            || (before.state_id == after.state_id && before.detected_mode != after.detected_mode)
        {
            return;
        }
        if self.last_state.as_ref() != Some(&before.state_id) {
            self.visit(before);
        }
        self.visit(after);
        self.last_state = Some(after.state_id.clone());
        let Some(node) = self.states.get_mut(&before.state_id) else {
            return;
        };
        let now = chrono::Utc::now().timestamp_millis();
        let history = node
            .actions
            .entry(action.key())
            .or_insert_with(|| ActionHistory {
                action: action.clone(),
                attempts: 0,
                last_seen: now,
                transitions: Vec::new(),
            });
        history.attempts = history.attempts.saturating_add(1);
        history.last_seen = now;
        if before.state_id != after.state_id {
            history.action = action.clone();
            if let Some(edge) = history
                .transitions
                .iter_mut()
                .find(|t| t.to_state == after.state_id)
            {
                edge.successes = edge.successes.saturating_add(1);
                edge.last_seen = now;
            } else {
                history.transitions.push(Transition {
                    to_state: after.state_id.clone(),
                    successes: 1,
                    success_rate: 0.0,
                    last_seen: now,
                });
            }
        }
        for edge in &mut history.transitions {
            edge.success_rate = edge.successes as f64 / history.attempts as f64;
        }
    }

    /// Dijkstra minimizes expected attempts (1 / success_rate per step).
    /// Fixed-point costs keep the queue totally ordered, then prefer fewer steps.
    pub fn find_path(
        &self,
        current_state: &str,
        goal: impl Fn(&UIMode) -> bool,
    ) -> Option<Vec<UIAction>> {
        let start = self.states.get_key_value(current_state)?.0.as_str();
        let mut best = BTreeMap::from([(start, (0_u128, 0_usize))]);
        let mut queue = BinaryHeap::from([Reverse((0_u128, 0_usize, start))]);
        let mut previous: BTreeMap<&str, (&str, &UIAction)> = BTreeMap::new();
        while let Some(Reverse((cost, steps, state))) = queue.pop() {
            if best.get(state) != Some(&(cost, steps)) {
                continue;
            }
            let node = self.states.get(state)?;
            if goal(&node.mode) {
                let mut route = Vec::with_capacity(steps);
                let mut cursor = state;
                while cursor != start {
                    let &(from, action) = previous.get(cursor)?;
                    route.push(action.clone());
                    cursor = from;
                }
                route.reverse();
                return Some(route);
            }
            for history in node.actions.values() {
                for edge in &history.transitions {
                    if edge.successes == 0 || edge.successes > history.attempts {
                        continue;
                    }
                    let weight = (u128::from(history.attempts) << 32) / u128::from(edge.successes);
                    let next = (cost.saturating_add(weight), steps + 1);
                    let dest = edge.to_state.as_str();
                    if best.get(dest).is_none_or(|&old| next < old) {
                        best.insert(dest, next);
                        previous.insert(dest, (state, &history.action));
                        queue.push(Reverse((next.0, next.1, dest)));
                    }
                }
            }
        }
        None
    }

    fn path(root: &Path, app: &str) -> Result<PathBuf, MotorError> {
        if root.file_name() != Some("knowledge_lab".as_ref())
            || root.components().any(|c| c == Component::ParentDir)
            || app.is_empty()
            || app.len() > 64
            || !app
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_'))
            || matches!(app, "aux" | "con" | "nul" | "prn")
            || (app.len() == 4
                && (app.starts_with("com") || app.starts_with("lpt"))
                && app.as_bytes()[3].is_ascii_digit())
        {
            return Err(MotorError::LabIsolationViolation(
                "Ruta o identificador de aplicación inválido".into(),
            ));
        }
        let path = root.join("ui_graphs").join(format!("{app}.json"));
        assert_strict_lab_path(&path)
            .map_err(|e| MotorError::LabIsolationViolation(e.to_string()))?;
        Ok(path)
    }

    fn consistent(&self) -> bool {
        self.states.iter().all(|(id, node)| {
            !id.is_empty()
                && node.visits != 0
                && node.actions.iter().all(|(key, history)| {
                    let mut destinations = BTreeSet::new();
                    let mut total = 0_u128;
                    key == &history.action.key()
                        && history.action.valid()
                        && history.attempts > 0
                        && history.transitions.iter().all(|t| {
                            total += u128::from(t.successes);
                            t.to_state != *id
                                && self.contains_state(&t.to_state)
                                && destinations.insert(&t.to_state)
                                && t.successes > 0
                                && total <= u128::from(history.attempts)
                                && (t.success_rate - t.successes as f64 / history.attempts as f64)
                                    .abs()
                                    <= f64::EPSILON
                        })
                })
        })
    }

    /// Read 3.9.0 keys without treating pixel noise as a route. The original
    /// bytes remain the compare-and-swap guard until the next observed action.
    fn coalesce_legacy_states(&mut self) -> Result<(), &'static str> {
        let prefix = format!("{}-", self.app_id);
        let ids: BTreeMap<_, _> = self
            .states
            .iter()
            .filter(|(id, _)| {
                id.strip_prefix(&prefix).is_some_and(|hash| {
                    hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
                })
            })
            .map(|(id, node)| {
                (
                    id.clone(),
                    format!("{}::{}", self.app_id, node.mode.label()),
                )
            })
            .collect();
        if ids.is_empty() {
            return Ok(());
        }
        for (id, node) in std::mem::take(&mut self.states) {
            let target = ids.get(&id).unwrap_or(&id);
            let mode = match node.mode {
                UIMode::Unknown(_) => UIMode::Unknown(0),
                other => other,
            };
            let merged = self
                .states
                .entry(target.clone())
                .or_insert_with(|| StateNode {
                    mode,
                    visits: 0,
                    ocr_frequencies: BTreeMap::new(),
                    actions: BTreeMap::new(),
                });
            if merged.mode != mode {
                return Err("Modos incompatibles en el grafo UI");
            }
            merged.visits = merged.visits.saturating_add(node.visits);
            for (label, count) in node.ocr_frequencies {
                let total = merged.ocr_frequencies.entry(label).or_default();
                *total = total.saturating_add(count);
            }
            for (key, history) in node.actions {
                let entry = merged.actions.entry(key).or_insert_with(|| ActionHistory {
                    action: history.action.clone(),
                    attempts: 0,
                    last_seen: history.last_seen,
                    transitions: Vec::new(),
                });
                entry.attempts = entry
                    .attempts
                    .checked_add(history.attempts)
                    .ok_or("Demasiados intentos UI")?;
                if history.last_seen > entry.last_seen {
                    entry.action = history.action;
                    entry.last_seen = history.last_seen;
                }
                for mut edge in history.transitions {
                    if let Some(mapped) = ids.get(&edge.to_state) {
                        edge.to_state.clone_from(mapped);
                    }
                    if edge.to_state == *target {
                        continue; // the attempt counts, this is no longer a transition
                    }
                    if let Some(existing) = entry
                        .transitions
                        .iter_mut()
                        .find(|t| t.to_state == edge.to_state)
                    {
                        existing.successes += edge.successes;
                        existing.last_seen = existing.last_seen.max(edge.last_seen);
                    } else {
                        entry.transitions.push(edge);
                    }
                }
                for edge in &mut entry.transitions {
                    edge.success_rate = edge.successes as f64 / entry.attempts as f64;
                }
            }
        }
        Ok(())
    }

    pub fn load(lab_root: &Path, app_id: &str) -> Result<Self, MotorError> {
        let app = normalize_key(app_id);
        let path = Self::path(lab_root, &app)?;
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Self::new(&app)),
            Err(err) => return Err(persist_error(&path, err)),
        };
        let mut graph: Self =
            serde_json::from_slice(&bytes).map_err(|e| persist_error(&path, e))?;
        if graph.app_id != app || !graph.consistent() {
            return Err(persist_error(
                &path,
                "Grafo UI incoherente o de otra aplicación",
            ));
        }
        graph
            .coalesce_legacy_states()
            .map_err(|e| persist_error(&path, e))?;
        graph.previous = Some(bytes);
        Ok(graph)
    }

    pub fn save(&mut self, lab_root: &Path) -> Result<(), MotorError> {
        let path = Self::path(lab_root, &self.app_id)?;
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| persist_error(&path, e))?;
        replace_lab_snapshot(&path, &bytes, self.previous.as_deref()).map_err(|err| match err {
            ImaginationError::LabIsolationViolation { .. } => {
                MotorError::LabIsolationViolation(err.to_string())
            }
            other => persist_error(&path, other),
        })?;
        self.previous = Some(bytes);
        Ok(())
    }
}

fn persist_error(path: &Path, err: impl std::fmt::Display) -> MotorError {
    MotorError::PersistFailed {
        path: path.to_owned(),
        reason: err.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(mode: UIMode) -> UIStateSnapshot {
        UIStateSnapshot {
            app_id: "blender".into(),
            ocr_elements: vec![UIElement {
                label: "privado.blend".into(),
                nx: 0.4,
                ny: 0.7,
            }],
            detected_mode: mode,
            state_id: mode.label().into(),
        }
    }

    fn hotkey(keys: &[&str]) -> UIAction {
        UIAction::Hotkey {
            keys: keys.iter().map(|s| (*s).into()).collect(),
        }
    }

    fn observation(labels: &[&str], color: bool) -> UIStateSnapshot {
        let elements = labels
            .iter()
            .enumerate()
            .map(|(index, text)| UIElement {
                label: text.to_string(),
                nx: 0.11561071 + index as f32 * 0.12,
                ny: 0.04424277,
            })
            .collect();
        UIStateSnapshot::from_ocr("blender".into(), elements, 883, color)
    }

    #[test]
    fn adversarial_v392_test_3_workspace_tabs_cannot_confirm_sculpt_mode() {
        let tabs: Vec<_> = ["TexturePaint", "Shading", "Layout", "Modeling", "Sculpting"]
            .into_iter()
            .enumerate()
            .map(|(index, label)| UIElement {
                label: label.into(),
                nx: 0.12 + index as f32 * 0.08,
                ny: 12.0 / 880.0,
            })
            .collect();
        let tabs_only = UIStateSnapshot::from_ocr("blender".into(), tabs.clone(), 880, true);
        assert_eq!(tabs_only.detected_mode, UIMode::Unknown(0));
        assert_eq!(tabs_only.ocr_elements, tabs);
        for (selector, expected) in [
            ("Object Mode", UIMode::ObjectMode),
            ("EditModev", UIMode::EditMode),
            ("Sculpt Mode", UIMode::SculptMode),
        ] {
            for ny in [0.04, 38.0 / 880.0, 78.0 / 880.0, 0.14] {
                let mut elements = tabs.clone();
                elements.push(UIElement {
                    label: selector.into(),
                    nx: 0.12,
                    ny,
                });
                let frame = UIStateSnapshot::from_ocr("blender".into(), elements, 880, true);
                assert_eq!(frame.detected_mode, expected);
                assert!(frame
                    .hud_summary()
                    .contains(&format!("OCR HUD=[{selector} |")));
            }
        }
    }

    #[test]
    fn v392_clipped_workspace_or_sculpt_menu_is_not_the_active_selector() {
        for row in [["Layout", "Sculpt"], ["View", "Sculpt"]] {
            assert_ne!(observation(&row, true).detected_mode, UIMode::SculptMode);
        }
        for ny in [0.03, 0.16] {
            let mut element = observation(&["Sculpt Mode"], true).ocr_elements;
            element[0].ny = ny;
            let frame = UIStateSnapshot::from_ocr("blender".into(), element, 880, true);
            assert_ne!(frame.detected_mode, UIMode::SculptMode);
        }
    }

    #[test]
    fn adversarial_v391_test_1_normalized_mode_matches_real_half_screen_selector() {
        for (raw, expected) in [
            ("object mode", UIMode::ObjectMode),
            ("oBiecT.. MoDe >", UIMode::ObjectMode),
            ("OBJECT-mode", UIMode::ObjectMode),
            ("edit mode", UIMode::EditMode),
            ("EdiT_Mode!", UIMode::EditMode),
            ("editmode", UIMode::EditMode),
            ("EditModev", UIMode::EditMode),
            ("ObjectMode]", UIMode::ObjectMode),
            ("SculptModev]", UIMode::SculptMode),
            ("Sculpt.mode", UIMode::SculptMode),
            ("iMage_editor", UIMode::ImageEditor),
            ("uV", UIMode::UvEditor),
            ("Shader-Editor", UIMode::ShaderEditor),
        ] {
            let snap = observation(&[raw, "Layout", "Modeling", "Cube.002"], false);
            assert_eq!(snap.detected_mode, expected, "{raw}");
            assert_eq!(snap.state_id, format!("blender::{}", expected.label()));
        }
        assert_eq!(
            observation(&["Vertex", "EDGE", "Face"], false).detected_mode,
            UIMode::EditMode
        );
        assert_eq!(
            observation(&["Sculpt"], true).detected_mode,
            UIMode::SculptMode
        );
        assert_ne!(
            observation(&["Sculpt"], false).detected_mode,
            UIMode::SculptMode
        );
        assert_ne!(
            observation(&["Sculpti..."], true).detected_mode,
            UIMode::SculptMode
        );
        assert_eq!(
            observation(&["object mode", "edit mode", "sculpt_mode"], true).detected_mode,
            UIMode::ModeMenuOpen
        );
    }

    #[test]
    fn adversarial_v391_test_2_five_noisy_edit_frames_form_a_single_node() {
        let mut graph = UIStateGraph::new("blender");
        let frames = ["Cube.001", "junk", "3dviewport", "Blender 5.3", "UV"].map(|noise| {
            let frame = observation(&["EdIt Mode", noise], false);
            assert_eq!(frame.state_id, "blender::EditMode");
            frame
        });
        for pair in frames.windows(2) {
            graph.record_transition(&pair[0], &hotkey(&["Esc"]), &pair[1]);
        }
        assert_eq!((graph.state_count(), graph.edge_count()), (1, 0));
        assert_eq!(graph.states["blender::EditMode"].visits, 5);
        for noise in ["#3", "Cube.04", "Frame 7", "???", "52px"] {
            assert_eq!(observation(&[noise], false).state_id, "blender::Unknown");
        }
    }

    #[test]
    fn v391_popup_paint_items_prevent_a_false_sculpt_confirmation() {
        let mut labels = observation(&["SculptMode", "Weight Paint"], false).ocr_elements;
        labels[0].ny = 0.12;
        labels[1].ny = 0.17;
        let scene = UIStateSnapshot::from_ocr("blender".into(), labels, 880, false);
        assert_eq!(scene.detected_mode, UIMode::ModeMenuOpen);
    }

    #[test]
    fn v391_abort_diagnostic_uses_five_actual_ocr_labels() {
        let frame = observation(
            &[
                "oBiect Mode!",
                "Layout",
                "Modeling",
                "View",
                "Select",
                "Extra",
            ],
            false,
        );
        let diagnostic = frame.hud_summary();
        assert!(diagnostic.contains("detected_mode=ObjectMode"));
        assert!(diagnostic.contains("oBiect Mode! | Layout | Modeling | View | Select"));
        assert!(!diagnostic.contains("Extra"));
    }

    #[test]
    fn v391_old_unknown_hashes_merge_without_inventing_success() -> Result<(), &'static str> {
        let mut graph = UIStateGraph::new("blender");
        let mut a = snapshot(UIMode::Unknown(21));
        let mut b = snapshot(UIMode::Unknown(54));
        let mut c = snapshot(UIMode::ObjectMode);
        a.state_id = "blender-0000000000000001".into();
        b.state_id = "blender-0000000000000002".into();
        c.state_id = "blender-0000000000000003".into();
        let esc = hotkey(&["Esc"]);
        graph.record_transition(&a, &esc, &b);
        graph.record_transition(&b, &esc, &c);
        graph.record_transition(&a, &esc, &c);
        graph.coalesce_legacy_states()?;
        assert!(graph.consistent());
        assert_eq!((graph.state_count(), graph.edge_count()), (2, 1));
        assert_eq!(graph.attempts("blender::Unknown", &esc), 3);
        assert_eq!(
            graph.states["blender::Unknown"].actions[&esc.key()].transitions[0].success_rate,
            2.0 / 3.0
        );
        Ok(())
    }

    #[test]
    fn no_change_is_an_attempt_and_not_a_transition() {
        let mut graph = UIStateGraph::new("blender");
        let state = snapshot(UIMode::ImageEditor);
        let esc = hotkey(&["Esc"]);
        graph.record_transition(&state, &esc, &state);
        assert_eq!(graph.attempts(&state.state_id, &esc), 1);
        assert_eq!(graph.edge_count(), 0);
        assert!(graph
            .find_path(&state.state_id, |m| m.matches_goal("sculpt_mode"))
            .is_none());
    }

    #[test]
    fn reliable_two_step_path_beats_unreliable_shortcut() {
        let mut graph = UIStateGraph::new("blender");
        let image = snapshot(UIMode::ImageEditor);
        let object = snapshot(UIMode::ObjectMode);
        let sculpt = snapshot(UIMode::SculptMode);
        let to_object = hotkey(&["Shift", "F5"]);
        let to_sculpt = hotkey(&["Ctrl", "Tab"]);
        let shortcut = hotkey(&["Tab"]);
        graph.record_transition(&image, &to_object, &object);
        graph.record_transition(&object, &to_sculpt, &sculpt);
        graph.record_transition(&image, &shortcut, &sculpt);
        let plan =
            |g: &UIStateGraph| g.find_path(&image.state_id, |m| m.matches_goal("sculpt_mode"));
        assert_eq!(plan(&graph), Some(vec![shortcut.clone()]));
        for _ in 0..3 {
            graph.record_transition(&image, &shortcut, &image);
        }
        assert_eq!(plan(&graph), Some(vec![to_object, to_sculpt]));
        assert_eq!(graph.edge_count(), 3);
    }

    #[test]
    fn lab_graph_reloads_without_clobbering_concurrent_or_corrupt_data() {
        let temp = std::env::temp_dir().join(format!(
            "doto_ui_graph_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let root = temp.join("knowledge_lab");
        let prod = temp.join("knowledge");
        let path = root.join("ui_graphs/blender.json");
        let mut graph = UIStateGraph::load(&root, "blender").unwrap();
        let mut stale = graph.clone();
        assert!(graph.save(&prod).is_err());
        assert!(UIStateGraph::load(&root, "../../knowledge/attack").is_err());
        assert!(UIStateGraph::load(&temp, "blender").is_err());
        assert!(!prod.exists());
        let image = snapshot(UIMode::ImageEditor);
        let object = snapshot(UIMode::ObjectMode);
        let action = hotkey(&["Shift", "F5"]);
        graph.record_transition(&image, &action, &object);
        graph.save(&root).unwrap();
        assert!(!fs::read_to_string(&path).unwrap().contains("privado.blend"));
        assert!(stale.save(&root).is_err());
        let mut reloaded = UIStateGraph::load(&root, "blender").unwrap();
        assert_eq!(
            reloaded.find_path(&image.state_id, |m| *m == UIMode::ObjectMode),
            Some(vec![action.clone()])
        );
        reloaded.record_transition(&image, &action, &image);
        reloaded.save(&root).unwrap();
        assert!(graph.save(&root).is_err());
        assert_eq!(
            UIStateGraph::load(&root, "blender")
                .unwrap()
                .attempts(&image.state_id, &action),
            2
        );
        fs::write(&path, b"{").unwrap();
        assert!(UIStateGraph::load(&root, "blender").is_err());
        assert!(reloaded.save(&root).is_err());
        assert_eq!(fs::read(&path).unwrap(), b"{");
        assert!(!prod.exists());
        fs::remove_dir_all(temp).unwrap();
    }
}

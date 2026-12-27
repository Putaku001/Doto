use crate::brain::guardrail::check_no_python;
use crate::brain::planner::normalize_spanish;
use crate::hands::{GuiAction, MouseButton};
use crate::knowledge::GuiWorkflowStep;

/// Verified Blender 5.3 manual GUI cheat-sheet injected into Brain prompts so the 4B model
/// stops hallucinating dangerous or non-existent shortcuts.
pub const BLENDER_53_CHEATSHEET: &str = "\
ATAJOS VERIFICADOS DE BLENDER 5.3 (USA SOLO ESTOS O F3):\n\
- Modos: Tab (Object/Edit Mode); 1=Vertices, 2=Aristas, 3=Caras (en Edit Mode).\n\
- Transformacion precisa: G (Mover), R (Rotar), S (Escalar) + eje X/Y/Z + numero + Enter.\n\
- Modelado Edit Mode: E (Extruir)+eje+numero+Enter, Ctrl+R (Loop Cut), Ctrl+B (Bevel), I (Inset), K (Knife), M (Merge), F (Fill), O (Proportional Editing), Shift+D (Duplicar), X (Borrar), Shift+S (3D Cursor pie).\n\
- Curvas Bezier: Ctrl+T (Tilt/Inclinacion), Alt+S (Radius/Grosor por punto).\n\
- Camara/Vistas: Numpad1 (Frontal), Numpad3 (Perfil), Numpad7 (Superior), Numpad. (Encuadrar), Z (Shading pie).\n\
- Preferir F3 (Operator Search) en ingles para anadir primitivos, curvas, modificadores o cambiar de modo: \"Add UV Sphere\", \"Add Bezier\", \"Add Cylinder\", \"Add Cone\", \"Add Cube\", \"Add Single Bone\", \"Subdivide\", \"Shade Smooth\", \"Convert to Mesh\", \"Edit Mode\", \"Sculpt Mode\", \"Object Mode\", \"Weight Paint\", \"Voxel Remesh\".\n\
- PROHIBIDO ABSOLUTAMENTE: Ctrl+N, Ctrl+O, Ctrl+Q, Ctrl+W, Alt+F4, Shift+F4, F12, Shift+F12.";

/// Normalizes a hotkey combination string to a canonical lowercase form with sorted modifiers.
/// Example: `"shift + ctrl + f4"` -> `"ctrl+shift+f4"`.
pub fn normalize_hotkey(combo: &str) -> String {
    let mut mods: Vec<&str> = Vec::new();
    let mut keys: Vec<String> = Vec::new();

    for raw in combo.split('+') {
        let tok = raw.trim().to_ascii_lowercase().replace(' ', "");
        if tok.is_empty() {
            continue;
        }
        match tok.as_str() {
            "ctrl" | "control" => {
                if !mods.contains(&"ctrl") {
                    mods.push("ctrl");
                }
            }
            "shift" => {
                if !mods.contains(&"shift") {
                    mods.push("shift");
                }
            }
            "alt" | "menu" => {
                if !mods.contains(&"alt") {
                    mods.push("alt");
                }
            }
            other => keys.push(other.to_string()),
        }
    }

    mods.sort_unstable();
    let mut all: Vec<String> = mods.into_iter().map(ToString::to_string).collect();
    all.extend(keys);
    all.join("+")
}

/// Strict blacklist of dangerous or disruptive Blender/Windows hotkeys that must ALWAYS be blocked:
/// - `Ctrl+N` (resets scene / opens unsaved prompt)
/// - `Ctrl+O` (file browser dialog)
/// - `Ctrl+Q` / `Ctrl+W` / `Alt+F4` (closes Blender)
/// - `Shift+F4` (opens Python Console!)
/// - `F12` / `Shift+F12` (triggers full blocking render window)
pub fn is_blacklisted_hotkey(combo: &str) -> bool {
    let norm = normalize_hotkey(combo);
    if norm.is_empty() {
        return true;
    }
    matches!(
        norm.as_str(),
        "ctrl+n"
            | "ctrl+o"
            | "ctrl+q"
            | "ctrl+w"
            | "alt+f4"
            | "shift+f4"
            | "f12"
            | "shift+f12"
            | "ctrl+f12"
            | "ctrl+shift+s"
    )
}

/// Checks whether a hotkey is safe to run as an LLM retry/adjustment shortcut:
/// rejects blacklisted keys AND strictly forbids isolated `"F3"` (which opens a hanging menu!).
pub fn is_safe_retry_hotkey(combo: &str) -> bool {
    let norm = normalize_hotkey(combo);
    if norm == "f3" || norm.ends_with("+f3") {
        return false;
    }
    is_safe_blender_hotkey(combo)
}

/// Checks whether a hotkey is safe and parseable for Blender 5.3 Win32 execution.
pub fn is_safe_blender_hotkey(combo: &str) -> bool {
    let trimmed = combo.trim();
    if trimmed.is_empty() || trimmed.len() > 28 {
        return false;
    }
    if is_blacklisted_hotkey(trimmed) {
        return false;
    }
    let parts: Vec<&str> = trimmed
        .split('+')
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.is_empty() || parts.len() > 3 {
        return false;
    }
    parts.iter().all(|p| is_known_key_token(p))
}

fn is_known_key_token(token: &str) -> bool {
    let t = token.trim().to_ascii_lowercase().replace(' ', "");
    matches!(
        t.as_str(),
        "ctrl"
            | "control"
            | "shift"
            | "alt"
            | "tab"
            | "enter"
            | "return"
            | "esc"
            | "escape"
            | "space"
            | "backspace"
            | "del"
            | "delete"
            | "home"
            | "end"
            | "up"
            | "down"
            | "left"
            | "right"
            | "numpad0"
            | "numpad1"
            | "numpad2"
            | "numpad3"
            | "numpad4"
            | "numpad5"
            | "numpad6"
            | "numpad7"
            | "numpad8"
            | "numpad9"
            | "numpad."
            | "numpadperiod"
            | "numpad+"
            | "numpad-"
            | "period"
            | "."
            | "+"
            | "-"
            | "f1"
            | "f2"
            | "f3"
            | "f5"
            | "f6"
            | "f7"
            | "f8"
            | "f9"
            | "0"
            | "1"
            | "2"
            | "3"
            | "4"
            | "5"
            | "6"
            | "7"
            | "8"
            | "9"
            | "a"
            | "b"
            | "c"
            | "d"
            | "e"
            | "f"
            | "g"
            | "h"
            | "i"
            | "j"
            | "k"
            | "l"
            | "m"
            | "n"
            | "o"
            | "p"
            | "q"
            | "r"
            | "s"
            | "t"
            | "u"
            | "v"
            | "w"
            | "x"
            | "y"
            | "z"
    )
}

/// Validates and filters a sequence of `GuiAction`, stripping any blacklisted hotkey or Python text.
pub fn filter_safe_actions(actions: Vec<GuiAction>) -> Vec<GuiAction> {
    actions
        .into_iter()
        .filter(|act| match act {
            GuiAction::Hotkey { keys } => is_safe_blender_hotkey(keys),
            GuiAction::F3Command { operator } => {
                let trimmed = operator.trim();
                !trimmed.is_empty()
                    && trimmed.len() <= 64
                    && check_no_python(trimmed).is_ok()
                    && !trimmed.to_ascii_lowercase().contains("python")
                    && !trimmed.to_ascii_lowercase().contains("quit")
                    && !trimmed.to_ascii_lowercase().contains("render")
            }
            GuiAction::TypeText { text } => check_no_python(text).is_ok(),
            _ => true,
        })
        .collect()
}

/// Mandatory `executable_actions` compiler:
/// If a KnowledgeCard has empty or invalid `executable_actions`, compiles a concrete, topic-and-workflow
/// aligned sequence of 4..=12 real Blender 5.3 GUI actions (`F3Command`, numeric transforms, real viewport drags)
/// that produce measurable geometry/shading changes — NEVER a generic `Tab + Numpad1` no-op macro.
pub fn compile_executable_actions(
    topic_id: &str,
    subtopic: &str,
    workflow: &[GuiWorkflowStep],
    practice_goal: &str,
) -> Vec<GuiAction> {
    let existing: Vec<GuiAction> = workflow
        .iter()
        .flat_map(|s| s.executable_actions.clone())
        .collect();
    let safe_existing = filter_safe_actions(existing);
    if safe_existing.len() >= 3 {
        return safe_existing;
    }

    let mut context_parts = vec![
        topic_id.to_string(),
        subtopic.to_string(),
        practice_goal.to_string(),
    ];
    for step in workflow {
        context_parts.push(step.blender_mode.clone());
        context_parts.push(step.action_description.clone());
        context_parts.extend(step.shortcuts.clone());
    }
    let probe = normalize_spanish(&context_parts.join(" "));

    let compiled = if is_curve_hair_task(&probe, topic_id) {
        compile_curve_hair_sequence(&probe)
    } else if is_sculpt_task(&probe, topic_id) {
        compile_sculpt_sequence(&probe)
    } else if is_shader_toon_task(&probe, topic_id) {
        compile_toon_shader_sequence(&probe)
    } else if is_rigging_task(&probe, topic_id) {
        compile_rigging_sequence(&probe)
    } else if probe.contains("bevel") || probe.contains("bisel") {
        compile_bevel_sequence()
    } else if probe.contains("inset") {
        compile_inset_extrude_sequence()
    } else if probe.contains("proporcional") || probe.contains("proportional") {
        compile_proportional_editing_sequence()
    } else if probe.contains("esfera") || probe.contains("sphere") || probe.contains("rostro") || probe.contains("cabeza") || probe.contains("facial") {
        compile_face_topology_sphere_sequence()
    } else {
        compile_mesh_extrude_loop_sequence()
    };

    filter_safe_actions(compiled)
}

fn is_curve_hair_task(probe: &str, topic_id: &str) -> bool {
    let t = normalize_spanish(topic_id);
    t.contains("curva")
        || t.contains("cabello")
        || probe.contains("bezier")
        || probe.contains("cabello")
        || probe.contains("mechon")
        || probe.contains("taper")
        || probe.contains("tilt")
}

fn is_sculpt_task(probe: &str, topic_id: &str) -> bool {
    let t = normalize_spanish(topic_id);
    t.contains("sculpt")
        || t.contains("anatomia")
        || probe.contains("sculpt mode")
        || probe.contains("clay strips")
        || probe.contains("voxel remesh")
        || probe.contains("brocha grab")
}

fn is_shader_toon_task(probe: &str, topic_id: &str) -> bool {
    let t = normalize_spanish(topic_id);
    t.contains("shader")
        || t.contains("toon")
        || probe.contains("toon shader")
        || probe.contains("colorramp")
        || probe.contains("cel shading")
        || probe.contains("inverted hull")
        || probe.contains("solidify")
}

fn is_rigging_task(probe: &str, topic_id: &str) -> bool {
    let t = normalize_spanish(topic_id);
    t.contains("rig")
        || t.contains("expresion")
        || probe.contains("armature")
        || probe.contains("shape key")
        || probe.contains("weight paint")
        || probe.contains("hueso")
}

fn viewport_focus_prefix() -> Vec<GuiAction> {
    vec![
        GuiAction::FocusBlender,
        GuiAction::ClickRel {
            x: 0.39,
            y: 0.44,
            button: MouseButton::Left,
        },
    ]
}

fn compile_curve_hair_sequence(probe: &str) -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        // Remove cube and add a real Bezier Curve via F3
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Add Bezier".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "2.4".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
        // Extrude strand upward and sideways with explicit numeric offsets
        GuiAction::Hotkey {
            keys: "E".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.6".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "G".to_string(),
        },
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::TypeText {
            text: "0.9".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
    ]);
    if probe.contains("tilt") || probe.contains("inclinacion") {
        seq.extend([
            GuiAction::Hotkey {
                keys: "Ctrl+T".to_string(),
            },
            GuiAction::TypeText {
                text: "40".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Enter".to_string(),
            },
        ]);
    } else {
        seq.extend([
            GuiAction::Hotkey {
                keys: "Alt+S".to_string(),
            },
            GuiAction::TypeText {
                text: "2.2".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Enter".to_string(),
            },
        ]);
    }
    seq.push(GuiAction::Hotkey {
        keys: "Numpad.".to_string(),
    });
    seq.push(GuiAction::WaitMs { ms: 220 });
    seq
}

fn compile_sculpt_sequence(probe: &str) -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        // Replace default cube with a UV Sphere so Sculpt strokes produce strong organic silhouettes
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Add UV Sphere".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "1.9".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::Hotkey {
            keys: "A".to_string(),
        },
        GuiAction::F3Command {
            operator: "Subdivide".to_string(),
        },
        GuiAction::F3Command {
            operator: "Sculpt Mode".to_string(),
        },
        GuiAction::WaitMs { ms: 260 },
        // Broad sculpting strokes across the sphere center
        GuiAction::DragRel {
            x1: 0.37,
            y1: 0.45,
            x2: 0.52,
            y2: 0.28,
            button: MouseButton::Left,
            duration_ms: 420,
        },
        GuiAction::DragRel {
            x1: 0.42,
            y1: 0.48,
            x2: 0.26,
            y2: 0.34,
            button: MouseButton::Left,
            duration_ms: 420,
        },
    ]);
    if probe.contains("remesh") {
        seq.push(GuiAction::F3Command {
            operator: "Voxel Remesh".to_string(),
        });
    }
    seq.push(GuiAction::WaitMs { ms: 220 });
    seq
}

fn compile_toon_shader_sequence(_probe: &str) -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        // Replace cube with smooth-shaded UV Sphere + switch to Material Preview + frame
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Add UV Sphere".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "2.1".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Shade Smooth".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Numpad.".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::WaitMs { ms: 240 },
        GuiAction::Hotkey {
            keys: "2".to_string(),
        },
        GuiAction::WaitMs { ms: 450 },
    ]);
    seq
}

fn compile_rigging_sequence(_probe: &str) -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Add Single Bone".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "1.8".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
        GuiAction::Hotkey {
            keys: "E".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.6".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "E".to_string(),
        },
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::TypeText {
            text: "1.1".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Numpad.".to_string(),
        },
        GuiAction::WaitMs { ms: 220 },
    ]);
    seq
}

fn compile_bevel_sequence() -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::Hotkey {
            keys: "A".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Ctrl+B".to_string(),
        },
        GuiAction::TypeText {
            text: "0.35".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.6".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
    ]);
    seq
}

fn compile_inset_extrude_sequence() -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::Hotkey {
            keys: "3".to_string(),
        },
        GuiAction::Hotkey {
            keys: "A".to_string(),
        },
        GuiAction::Hotkey {
            keys: "I".to_string(),
        },
        GuiAction::TypeText {
            text: "0.25".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "E".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.3".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
    ]);
    seq
}

fn compile_proportional_editing_sequence() -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::Hotkey {
            keys: "A".to_string(),
        },
        GuiAction::F3Command {
            operator: "Subdivide".to_string(),
        },
        GuiAction::F3Command {
            operator: "Subdivide".to_string(),
        },
        GuiAction::Hotkey {
            keys: "O".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.75".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "G".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "0.6".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
    ]);
    seq
}

fn compile_face_topology_sphere_sequence() -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        // Replace cube with an anime-head proportion UV Sphere and deform chin/jaw in Edit Mode
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::F3Command {
            operator: "Add UV Sphere".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "1.8".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.2".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::F3Command {
            operator: "Subdivide".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Numpad.".to_string(),
        },
        GuiAction::WaitMs { ms: 220 },
    ]);
    seq
}

fn compile_mesh_extrude_loop_sequence() -> Vec<GuiAction> {
    let mut seq = viewport_focus_prefix();
    seq.extend([
        GuiAction::Hotkey {
            keys: "Tab".to_string(),
        },
        GuiAction::WaitMs { ms: 200 },
        GuiAction::Hotkey {
            keys: "A".to_string(),
        },
        GuiAction::F3Command {
            operator: "Subdivide".to_string(),
        },
        GuiAction::Hotkey {
            keys: "E".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Z".to_string(),
        },
        GuiAction::TypeText {
            text: "1.45".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "S".to_string(),
        },
        GuiAction::TypeText {
            text: "0.62".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::Hotkey {
            keys: "G".to_string(),
        },
        GuiAction::Hotkey {
            keys: "X".to_string(),
        },
        GuiAction::TypeText {
            text: "0.45".to_string(),
        },
        GuiAction::Hotkey {
            keys: "Enter".to_string(),
        },
        GuiAction::WaitMs { ms: 220 },
    ]);
    seq
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn blocks_all_blacklisted_hotkeys_and_allows_safe_ones() {
        for bad in [
            "Ctrl+N",
            "ctrl+n",
            "Ctrl+O",
            "Ctrl+Q",
            "Ctrl+W",
            "Alt+F4",
            "Shift+F4",
            "F4+Shift",
            "F12",
            "Shift+F12",
        ] {
            assert!(
                is_blacklisted_hotkey(bad),
                "Expected '{bad}' to be blacklisted"
            );
            assert!(
                !is_safe_blender_hotkey(bad),
                "Expected '{bad}' to be rejected"
            );
        }

        for good in [
            "Tab",
            "Ctrl+R",
            "Ctrl+B",
            "Ctrl+T",
            "Alt+S",
            "Shift+S",
            "Numpad1",
            "Numpad.",
            "F3",
        ] {
            assert!(
                is_safe_blender_hotkey(good),
                "Expected '{good}' to be allowed"
            );
        }
        // Loose F3 must be strictly blocked in retry/adjustment hotkeys
        assert!(!is_safe_retry_hotkey("F3"));
        assert!(!is_safe_retry_hotkey("f3"));
        assert!(is_safe_retry_hotkey("Tab"));
    }

    #[test]
    fn compiler_generates_f3_command_and_numeric_transforms_when_card_empty() {
        let actions = compile_executable_actions(
            "cabello_curvas",
            "curva bezier para mechon anime",
            &[],
            "Crear un mechon curvo en viewport",
        );
        assert!(actions.len() >= 6);
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, GuiAction::F3Command { operator } if operator == "Add Bezier")),
            "Expected F3Command Add Bezier, got: {actions:?}"
        );
        // Ensure zero blacklisted hotkeys slip through
        for act in &actions {
            if let GuiAction::Hotkey { keys } = act {
                assert!(!is_blacklisted_hotkey(keys));
            }
        }
    }

    #[test]
    fn filter_safe_actions_strips_blacklisted_hotkeys_and_python_f3() {
        let dirty = vec![
            GuiAction::Hotkey {
                keys: "Ctrl+N".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Shift+F4".to_string(),
            },
            GuiAction::Hotkey {
                keys: "F12".to_string(),
            },
            GuiAction::F3Command {
                operator: "Add UV Sphere".to_string(),
            },
            GuiAction::F3Command {
                operator: "import bpy".to_string(),
            },
            GuiAction::Hotkey {
                keys: "Tab".to_string(),
            },
        ];
        let clean = filter_safe_actions(dirty);
        assert_eq!(clean.len(), 2);
        assert!(matches!(
            &clean[0],
            GuiAction::F3Command { operator } if operator == "Add UV Sphere"
        ));
        assert!(matches!(&clean[1], GuiAction::Hotkey { keys } if keys == "Tab"));
    }
}

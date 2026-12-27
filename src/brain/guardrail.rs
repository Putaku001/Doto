use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardrailViolation {
    pub pattern: String,
    pub snippet: String,
}

impl std::fmt::Display for GuardrailViolation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Codigo Python prohibido detectado ('{}') cerca de: {}",
            self.pattern, self.snippet
        )
    }
}

/// Checks whether a text fragment violates Doto's unbreakable guardrail:
/// ZERO Python code (`bpy`, `bmesh`, `import `, `def `, headless `--python`, etc.).
pub fn check_no_python(text: &str) -> Result<(), GuardrailViolation> {
    let lower = text.to_ascii_lowercase();

    // 1. Direct forbidden substrings (case-insensitive)
    for forbidden in [
        "```python",
        "```py\n",
        "```py\r",
        "bpy.",
        "bmesh.",
        "mathutils.",
        "import bpy",
        "import bmesh",
        "import mathutils",
        "from bpy ",
        "from bmesh ",
        "from mathutils ",
        ".ops.mesh.",
        ".ops.object.",
        ".modifiers.new(",
        ".node_tree.nodes.new(",
        "--python",
        "exec(",
        "eval(",
    ] {
        if let Some(idx) = lower.find(forbidden) {
            return Err(GuardrailViolation {
                pattern: forbidden.to_string(),
                snippet: excerpt(text, idx),
            });
        }
    }

    // 2. Standalone word tokens: `bpy`, `bmesh`, `mathutils`
    for token in ["bpy", "bmesh", "mathutils"] {
        if let Some(idx) = find_word_boundary(&lower, token) {
            return Err(GuardrailViolation {
                pattern: token.to_string(),
                snippet: excerpt(text, idx),
            });
        }
    }

    // 3. Python `import <module>` statements (lowercase `import ` followed by valid Python identifier)
    if let Some(idx) = find_python_import(text) {
        return Err(GuardrailViolation {
            pattern: "import ".to_string(),
            snippet: excerpt(text, idx),
        });
    }

    // 4. Python function definitions `def name(`
    if let Some(idx) = find_python_def(text) {
        return Err(GuardrailViolation {
            pattern: "def (...)".to_string(),
            snippet: excerpt(text, idx),
        });
    }

    Ok(())
}

/// Recursively verifies every string inside a parsed JSON value has zero Python code.
pub fn check_json_no_python(value: &Value) -> Result<(), GuardrailViolation> {
    match value {
        Value::String(s) => check_no_python(s),
        Value::Array(items) => {
            for item in items {
                check_json_no_python(item)?;
            }
            Ok(())
        }
        Value::Object(map) => {
            for (k, v) in map {
                check_no_python(k)?;
                check_json_no_python(v)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn find_word_boundary(haystack: &str, needle: &str) -> Option<usize> {
    let bytes = haystack.as_bytes();
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + needle.len();
        let left_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
        let right_ok = end == bytes.len() || !is_ident_char(bytes[end]);
        if left_ok && right_ok {
            return Some(idx);
        }
        start = idx + 1;
    }
    None
}

fn find_python_import(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(rel) = text[start..].find("import ") {
        let idx = start + rel;
        let left_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
        if left_ok {
            let after = &text[idx + "import ".len()..];
            let trimmed = after.trim_start();
            let ident_len = trimmed
                .bytes()
                .take_while(|&b| is_ident_char(b) || b == b'.')
                .count();
            if ident_len > 0 {
                let ident = &trimmed[..ident_len];
                // Allow harmless English menu references like "File > Import" (capitalized won't hit here)
                // Reject any lowercase `import <ident>` except if immediately followed by `>` (UI menu breadcrumb)
                let rest = trimmed[ident_len..].trim_start();
                if !rest.starts_with('>') && !ident.starts_with('.') {
                    return Some(idx);
                }
            }
        }
        start = idx + 1;
    }
    None
}

fn find_python_def(text: &str) -> Option<usize> {
    let bytes = text.as_bytes();
    let mut start = 0;
    while let Some(rel) = text[start..].find("def ") {
        let idx = start + rel;
        let left_ok = idx == 0 || !is_ident_char(bytes[idx - 1]);
        if left_ok {
            let after = text[idx + 4..].trim_start();
            let ident_len = after.bytes().take_while(|&b| is_ident_char(b)).count();
            if ident_len > 0 && after[ident_len..].trim_start().starts_with('(') {
                return Some(idx);
            }
        }
        start = idx + 1;
    }
    None
}

fn excerpt(text: &str, byte_idx: usize) -> String {
    let mut start = byte_idx.saturating_sub(24);
    while start > 0 && !text.is_char_boundary(start) {
        start -= 1;
    }
    let mut end = (byte_idx + 48).min(text.len());
    while end < text.len() && !text.is_char_boundary(end) {
        end += 1;
    }
    text[start..end].replace('\n', " ").trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_bpy_bmesh_and_python_imports() {
        assert!(check_no_python("import bpy\nbpy.ops.mesh.primitive_cube_add()").is_err());
        assert!(check_no_python("Usa bmesh para subdividir la cara").is_err());
        assert!(check_no_python("import math\nx = math.pi").is_err());
        assert!(check_no_python("def crear_cubo():\n    pass").is_err());
        assert!(check_no_python("```python\nprint('hola')\n```").is_err());
        assert!(check_no_python("Ejecuta blender --background --python script.py").is_err());
    }

    #[test]
    fn allows_clean_manual_blender_gui_instructions() {
        let valid = "En Edit Mode pulsa Ctrl+R para insertar un edge loop, luego E y Z para extruir en vertical. Puedes importar una imagen de referencia desde Shift+A > Image > Reference.";
        assert!(check_no_python(valid).is_ok());

        let valid_json = json!({
            "conceptual_reasoning": "Los edge loops concentricos mantienen la deformacion limpia.",
            "gui_workflow": [
                {
                    "blender_mode": "Edit Mode",
                    "action_description": "Pulsa Tab, selecciona caras con 3, extruye con E y escala con S.",
                    "shortcuts": ["Tab", "Ctrl+R", "E", "S"]
                }
            ]
        });
        assert!(check_json_no_python(&valid_json).is_ok());
    }

    #[test]
    fn rejects_python_nested_inside_json() {
        let bad = json!({
            "gui_workflow": [
                {
                    "action_description": "Ejecuta bpy.ops.object.modifier_add(type='MIRROR')"
                }
            ]
        });
        assert!(check_json_no_python(&bad).is_err());
    }
}

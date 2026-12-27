use serde::de::{DeserializeOwned, Deserializer};
use serde::Deserialize;
use serde_json::Value;

/// Recursively walks a raw `serde_json::Value` from an LLM and unwraps any string field
/// that actually contains a serialized JSON array (`"[...]"`) or JSON object (`"{...}"`).
pub fn sanitize_llm_json_value(value: Value) -> Value {
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if (trimmed.starts_with('[') && trimmed.ends_with(']'))
                || (trimmed.starts_with('{') && trimmed.ends_with('}'))
            {
                if let Ok(parsed) = serde_json::from_str::<Value>(trimmed) {
                    if matches!(parsed, Value::Array(_) | Value::Object(_)) {
                        return sanitize_llm_json_value(parsed);
                    }
                }
            }
            Value::String(s)
        }
        Value::Array(items) => {
            Value::Array(items.into_iter().map(sanitize_llm_json_value).collect())
        }
        Value::Object(map) => {
            let cleaned = map
                .into_iter()
                .map(|(k, v)| (k, sanitize_llm_json_value(v)))
                .collect();
            Value::Object(cleaned)
        }
        other => other,
    }
}

/// Custom `serde` deserializer for `Vec<String>` fields in LLM responses.
/// Tolerates:
/// - Normal JSON arrays: `["a", "b"]` (including numbers/bools converted to string)
/// - Stringified JSON arrays: `"[\"Tab\",\"Ctrl+Alt+Z\"]"`
/// - Nested stringified JSON arrays inside arrays
/// - Single non-empty strings wrapped as `vec![s]`
/// - `null` or empty strings -> `vec![]`
pub fn deserialize_string_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(extract_strings_from_value(val, false))
}

/// Variant of `deserialize_string_or_vec` for hotkey/control lists that additionally splits
/// comma/semicolon-separated shortcut strings like `"Tab, Ctrl+R, E"` when not a JSON array.
pub fn deserialize_hotkeys_or_vec<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(extract_strings_from_value(val, true))
}

fn extract_strings_from_value(val: Option<Value>, split_short_csv: bool) -> Vec<String> {
    let Some(v) = val else {
        return Vec::new();
    };
    let mut out = Vec::new();
    collect_strings(v, split_short_csv, &mut out);
    out
}

/// Detects truncated/leaked JSON syntax markers accidentally emitted inside a string element.
pub fn is_corrupted_json_fragment(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    for marker in [
        "]},",
        "]}, {",
        "]},{",
        "[{\"",
        "{\"",
        "common_mistakes_and_fixes",
        "retry_hotkeys:",
        "retry_hotkeys\"",
        "gui_workflow\":",
        "discovered_subtopics\":",
        "conceptual_reasoning\":",
        "visual_checks\":",
        "practice_summary\":",
        "suggested_manual_fix\":",
    ] {
        if lower.contains(marker) {
            return true;
        }
    }
    false
}

/// Cleans a text item by trimming leaked JSON tail artifacts (e.g. `"Propiedades Curve]},{"` -> `"Propiedades Curve"`)
/// or returning `None` if the item is pure leaked JSON syntax (e.g. `"common_mistakes_and_fixes [{"` or `"]}, {"`).
pub fn clean_corrupted_text_item(raw: &str) -> Option<String> {
    let mut s = raw.trim().to_string();
    if s.is_empty() {
        return None;
    }

    // Cut off any leaked JSON tail starting at the earliest structural marker
    let lower = s.to_ascii_lowercase();
    let tail_markers = [
        "]},{",
        "]}, {",
        "]},",
        "[{\"",
        "\"common_mistakes_and_fixes",
        "common_mistakes_and_fixes",
        "\"retry_hotkeys",
        "retry_hotkeys:",
        "\"gui_workflow",
        "\"discovered_subtopics",
        "\"visual_checks",
        "\"conceptual_reasoning",
    ];
    let mut earliest: Option<usize> = None;
    for marker in tail_markers {
        if let Some(pos) = lower.find(marker) {
            earliest = Some(match earliest {
                Some(cur) => cur.min(pos),
                None => pos,
            });
        }
    }
    if let Some(cut) = earliest {
        s.truncate(cut);
    }

    let cleaned = s
        .trim()
        .trim_matches(|c| matches!(c, '"' | '[' | ']' | '{' | '}' | ',' | ':'))
        .trim()
        .to_string();

    if cleaned.is_empty() || is_corrupted_json_fragment(&cleaned) {
        None
    } else {
        Some(cleaned)
    }
}

fn collect_strings(value: Value, split_short_csv: bool, out: &mut Vec<String>) {
    match value {
        Value::Null => {}
        Value::Array(items) => {
            for item in items {
                collect_strings(item, split_short_csv, out);
            }
        }
        Value::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty()
                || trimmed.eq_ignore_ascii_case("null")
                || trimmed.eq_ignore_ascii_case("none")
            {
                return;
            }
            if trimmed.starts_with('[') {
                if let Ok(parsed_vec) = serde_json::from_str::<Vec<String>>(trimmed) {
                    for entry in parsed_vec {
                        if let Some(clean) = clean_corrupted_text_item(&entry) {
                            out.push(clean);
                        }
                    }
                    return;
                }
                if let Ok(Value::Array(parsed_vals)) = serde_json::from_str::<Value>(trimmed) {
                    for item in parsed_vals {
                        collect_strings(item, split_short_csv, out);
                    }
                    return;
                }
            }
            let Some(sanitized) = clean_corrupted_text_item(trimmed) else {
                return;
            };
            if split_short_csv && (sanitized.contains(',') || sanitized.contains(';')) {
                let parts: Vec<&str> = sanitized
                    .split([',', ';'])
                    .map(str::trim)
                    .filter(|p| !p.is_empty())
                    .collect();
                if parts.len() > 1 && parts.iter().all(|p| p.chars().count() <= 28) {
                    for p in parts {
                        if let Some(clean) = clean_corrupted_text_item(p) {
                            out.push(clean);
                        }
                    }
                    return;
                }
            }
            out.push(sanitized);
        }
        Value::Number(n) => out.push(n.to_string()),
        Value::Bool(b) => out.push(b.to_string()),
        Value::Object(_) => {}
    }
}

/// Custom `serde` deserializer for `Vec<T>` struct sequences (e.g. `gui_workflow`, `topics`, `common_mistakes_and_fixes`).
/// Tolerates:
/// - Normal JSON arrays `[ { ... }, ... ]`
/// - Stringified JSON arrays `"[{...}]"`
/// - Single object `{ ... }` wrapped as a 1-element `Vec<T>`
/// - `null` or empty string -> `vec![]`
/// - Skips individual malformed array elements instead of failing the entire response.
pub fn deserialize_tolerant_struct_vec<'de, D, T>(deserializer: D) -> Result<Vec<T>, D::Error>
where
    D: Deserializer<'de>,
    T: DeserializeOwned,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    let Some(raw) = val else {
        return Ok(Vec::new());
    };
    let unwrapped = sanitize_llm_json_value(raw);
    match unwrapped {
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                if let Ok(parsed) = serde_json::from_value::<T>(item) {
                    out.push(parsed);
                }
            }
            Ok(out)
        }
        obj @ Value::Object(_) => Ok(serde_json::from_value::<T>(obj).into_iter().collect()),
        _ => Ok(Vec::new()),
    }
}

/// Tolerant string deserializer that converts `null` -> `""` and strips leaked JSON fragments.
pub fn deserialize_tolerant_string<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => clean_corrupted_text_item(&s).unwrap_or_default(),
        Some(Value::Number(n)) => n.to_string(),
        Some(Value::Bool(b)) => b.to_string(),
        Some(Value::Array(items)) => {
            let mut parts = Vec::new();
            for item in items {
                collect_strings(item, false, &mut parts);
            }
            parts.join("; ")
        }
        Some(Value::Object(map)) => serde_json::to_string(&map).unwrap_or_default(),
    })
}

/// Tolerant `Option<String>` deserializer that treats `null`, `""`, `"null"` as `None`.
pub fn deserialize_tolerant_opt_string<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let s = deserialize_tolerant_string(deserializer)?;
    let trimmed = s.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("null") {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

/// Tolerant `f32` deserializer that accepts numeric JSON values or stringified numbers like `"0.82"`.
pub fn deserialize_tolerant_f32<'de, D>(deserializer: D) -> Result<f32, D::Error>
where
    D: Deserializer<'de>,
{
    let val = Option::<Value>::deserialize(deserializer)?;
    Ok(match val {
        Some(Value::Number(n)) => n.as_f64().unwrap_or(0.0) as f32,
        Some(Value::String(s)) => s.trim().replace(',', ".").parse::<f32>().unwrap_or(0.0),
        _ => 0.0,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[derive(Debug, Deserialize, PartialEq)]
    struct SampleHotkeys {
        #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
        retry_hotkeys: Vec<String>,
        #[serde(default, deserialize_with = "deserialize_string_or_vec")]
        visual_checks: Vec<String>,
        #[serde(default, deserialize_with = "deserialize_tolerant_f32")]
        score: f32,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct MiniStep {
        #[serde(default, deserialize_with = "deserialize_tolerant_string")]
        blender_mode: String,
        #[serde(default, deserialize_with = "deserialize_hotkeys_or_vec")]
        shortcuts: Vec<String>,
    }

    #[derive(Debug, Deserialize, PartialEq)]
    struct MiniCard {
        #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
        gui_workflow: Vec<MiniStep>,
    }

    #[test]
    fn deserializes_exact_stringified_array_tab_ctrl_alt_z() {
        let payload = json!({
            "retry_hotkeys": "[\"Tab\",\"Ctrl+Alt+Z\"]",
            "visual_checks": "[\"Verificar silueta\", \"Sin huecos\"]",
            "score": "0.84"
        });
        let parsed: SampleHotkeys = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.retry_hotkeys, vec!["Tab", "Ctrl+Alt+Z"]);
        assert_eq!(parsed.visual_checks, vec!["Verificar silueta", "Sin huecos"]);
        assert!((parsed.score - 0.84).abs() < 1e-5);
    }

    #[test]
    fn deserializes_normal_sequence_single_string_and_csv() {
        let normal: SampleHotkeys = serde_json::from_value(json!({
            "retry_hotkeys": ["Tab", "E", "Z"],
            "visual_checks": "Comprobar borde limpio en Edit Mode"
        }))
        .unwrap();
        assert_eq!(normal.retry_hotkeys, vec!["Tab", "E", "Z"]);
        assert_eq!(
            normal.visual_checks,
            vec!["Comprobar borde limpio en Edit Mode"]
        );

        let csv: SampleHotkeys = serde_json::from_value(json!({
            "retry_hotkeys": "Tab, Ctrl+R, E",
            "visual_checks": null
        }))
        .unwrap();
        assert_eq!(csv.retry_hotkeys, vec!["Tab", "Ctrl+R", "E"]);
        assert!(csv.visual_checks.is_empty());
    }

    #[test]
    fn raw_value_sanitizer_unwraps_nested_stringified_arrays_and_objects() {
        let raw = json!({
            "gui_workflow": "[{\"blender_mode\":\"Edit Mode\",\"shortcuts\":\"[\\\"Tab\\\",\\\"Ctrl+Alt+Z\\\"]\"}]"
        });
        let sanitized = sanitize_llm_json_value(raw);
        assert!(sanitized["gui_workflow"].is_array());
        assert!(sanitized["gui_workflow"][0]["shortcuts"].is_array());

        let card: MiniCard = serde_json::from_value(sanitized).unwrap();
        assert_eq!(card.gui_workflow.len(), 1);
        assert_eq!(card.gui_workflow[0].blender_mode, "Edit Mode");
        assert_eq!(
            card.gui_workflow[0].shortcuts,
            vec!["Tab", "Ctrl+Alt+Z"]
        );
    }

    #[test]
    fn sanitizer_removes_corrupted_json_fragments_from_arrays() {
        let payload = json!({
            "retry_hotkeys": ["Tab", "retry_hotkeys:[", "E"],
            "visual_checks": [
                "common_mistakes_and_fixes [{",
                "]}, {",
                "Propiedades Geometry > Bevel Object]},{",
                "Malla limpia en viewport"
            ]
        });
        let parsed: SampleHotkeys = serde_json::from_value(payload).unwrap();
        assert_eq!(parsed.retry_hotkeys, vec!["Tab", "E"]);
        assert_eq!(
            parsed.visual_checks,
            vec![
                "Propiedades Geometry > Bevel Object",
                "Malla limpia en viewport"
            ]
        );
    }
}

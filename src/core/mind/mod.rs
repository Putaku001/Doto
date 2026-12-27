//! **Deterministic Rust Mind (`src/core/mind/`)**
//!
//! Domain-agnostic topic decomposition, causal hypothesis evaluation, and practice routing
//! with 0% LLM / black-box dependency.

pub mod causal_graph;

pub use causal_graph::{
    normalize_key, CausalGraph, ConceptNode, MasteryTrend, PracticeUpdate, ShardMergeReport,
    SubtopicProgress, TopicProgress,
};

/// Deterministically decomposes ANY natural-language learning goal (Art, Code, Hardware,
/// Anatomy, Math, etc.) into structured `(topic_name, subtopics)` without calling any LLM.
pub fn decompose_topic_deterministically(raw_goal: &str) -> (String, Vec<String>) {
    let cleaned = strip_learning_prefix(raw_goal);
    let key = normalize_key(&cleaned);

    // Well-structured starter subtopic maps for common domains (extensible dynamically during study)
    if key.contains("hardware") || key.contains("pc") || key.contains("computadora") {
        return (
            if cleaned.is_empty() {
                "hardware de pc".to_string()
            } else {
                cleaned
            },
            vec![
                "procesador".to_string(),
                "gpu".to_string(),
                "memoria ram".to_string(),
                "almacenamiento y placa base".to_string(),
            ],
        );
    }
    if key.contains("anatomia") || key.contains("cuerpo humano") || key.contains("rostro") {
        return (
            cleaned,
            vec![
                "proporciones y canon".to_string(),
                "craneo y rostro".to_string(),
                "torso y espalda".to_string(),
                "extremidades manos y pies".to_string(),
            ],
        );
    }
    if key.contains("blender") || key.contains("modelado 3d") || key.contains("escultura") {
        return (
            cleaned,
            vec![
                "topologia y edge loops".to_string(),
                "curvas y cabello".to_string(),
                "escultura y anatomia".to_string(),
                "materiales pbr y toon".to_string(),
            ],
        );
    }
    if key.contains("rust") || key.contains("programacion") || key.contains("codigo") || key.contains("code") {
        return (
            cleaned,
            vec![
                "ownership y borrowing".to_string(),
                "tipos traits y errores".to_string(),
                "concurrencia y rendimiento".to_string(),
                "pruebas y arquitectura".to_string(),
            ],
        );
    }
    if key.contains("redes") || key.contains("linux") || key.contains("sistemas") {
        return (
            cleaned,
            vec![
                "arquitectura y procesos".to_string(),
                "red y protocolos".to_string(),
                "diagnostico y seguridad".to_string(),
            ],
        );
    }

    // Completely general fallback for ANY unknown domain: split explicit clauses or synthesize 3 core pillars
    let topic_label = if cleaned.is_empty() {
        "aprendizaje general".to_string()
    } else {
        cleaned
    };
    let explicit: Vec<String> = topic_label
        .split([',', ';'])
        .map(|s| s.trim().to_string())
        .filter(|s| s.len() >= 3)
        .collect();
    if explicit.len() >= 2 {
        return (topic_label, explicit.into_iter().take(6).collect());
    }

    let base = topic_label.clone();
    (
        topic_label,
        vec![
            format!("fundamentos de {base}"),
            format!("practica guiada de {base}"),
            format!("diagnostico y fallos en {base}"),
        ],
    )
}

fn strip_learning_prefix(input: &str) -> String {
    let trimmed = input.trim();
    let lower = normalize_key(trimmed);
    for prefix in [
        "aprende sobre ",
        "aprende a ",
        "aprende ",
        "estudia sobre ",
        "estudia ",
        "investiga sobre ",
        "investiga ",
        "learn ",
        "study ",
    ] {
        if lower.starts_with(prefix) {
            // Slice safely by character count
            let skip_chars = prefix.chars().count();
            let rest: String = trimmed.chars().skip(skip_chars).collect();
            let cut = rest
                .split(" desde ")
                .next()
                .unwrap_or(&rest)
                .trim()
                .trim_matches(|c: char| c == '.' || c == ',' || c == ':')
                .to_string();
            if !cut.is_empty() {
                return cut;
            }
        }
    }
    trimmed.to_string()
}

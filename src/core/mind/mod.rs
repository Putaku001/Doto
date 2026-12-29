//! **Deterministic Rust Mind (`src/core/mind/`)**
//!
//! Domain-agnostic topic decomposition, causal hypothesis evaluation, and practice routing
//! with 0% LLM / black-box dependency.

pub mod causal_graph;

pub use causal_graph::{
    normalize_key, CausalGraph, ConceptNode, MasteryTrend, PracticeUpdate, ShardMergeReport,
    SubtopicProgress, TopicProgress,
};

/// Whole-word / phrase boundary matcher on normalized lowercase alphanumeric tokens.
/// Prevents substring collisions like `"ropa"` inside `"europa"` or `"capa"` inside `"capacidad"`.
pub fn contains_word_or_phrase(normalized_text: &str, needle: &str) -> bool {
    let text_tokens: Vec<&str> = normalized_text
        .split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
        .filter(|t| !t.is_empty())
        .collect();
    let needle_tokens: Vec<&str> = needle
        .split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
        .filter(|t| !t.is_empty())
        .collect();
    if needle_tokens.is_empty() || needle_tokens.len() > text_tokens.len() {
        return false;
    }
    if needle_tokens.len() == 1 {
        let target = needle_tokens[0];
        return text_tokens.contains(&target);
    }
    text_tokens
        .windows(needle_tokens.len())
        .any(|win| win == needle_tokens.as_slice())
}

fn any_word_or_phrase(normalized_text: &str, needles: &[&str]) -> bool {
    needles
        .iter()
        .any(|kw| contains_word_or_phrase(normalized_text, kw))
}

/// Deterministically decomposes ANY natural-language learning goal (Art, Code, Hardware,
/// Anatomy, Math, History, etc.) into structured `(topic_name, subtopics)` without calling any LLM.
pub fn decompose_topic_deterministically(raw_goal: &str) -> (String, Vec<String>) {
    let cleaned = strip_learning_prefix(raw_goal);
    let key = normalize_key(&cleaned);

    // Networking & systems MUST be checked BEFORE generic 3D/Blender so `"topologia de redes"`
    // is NEVER confused with 3D mesh topology!
    if any_word_or_phrase(
        &key,
        &[
            "redes",
            "red de computadoras",
            "network",
            "networking",
            "tcp",
            "udp",
            "routing",
            "enrutamiento",
            "protocolo",
            "protocolos",
            "linux",
            "sistemas",
            "sistemas operativos",
        ],
    ) {
        return (
            cleaned,
            vec![
                "arquitectura y topologias de red".to_string(),
                "protocolos tcp/ip y enrutamiento".to_string(),
                "diagnostico y seguridad de red".to_string(),
            ],
        );
    }

    // Humanities, history, geography, sciences & general non-3D topics MUST NOT be captured
    // by 3D/garment heuristics (e.g. `"historia de europa"` MUST NEVER trigger `"ropa"`!).
    let is_explicit_3d = any_word_or_phrase(&key, &["blender", "3d", "modelado 3d"]);
    if !is_explicit_3d
        && any_word_or_phrase(
            &key,
            &[
                "historia",
                "edad media",
                "renacimiento",
                "guerra",
                "imperio",
                "civilizacion",
                "cultura",
                "geografia",
                "europa",
                "america",
                "asia",
                "africa",
                "literatura",
                "filosofia",
                "economia",
                "finanzas",
                "derecho",
                "politica",
                "biologia",
                "quimica",
                "fisica",
                "astronomia",
                "medicina",
                "salud",
                "nutricion",
                "cocina",
                "gastronomia",
                "deporte",
                "futbol",
                "ajedrez",
                "teatro",
                "cine",
                "moda",
                "musica",
                "psicologia",
                "sociologia",
                "matematicas",
                "matematica",
                "algebra",
                "calculo",
                "opengl",
                "webgl",
                "vulkan",
                "directx",
                "glsl",
                "hlsl",
                "unity",
                "unreal",
                "godot",
                "css",
                "html",
            ],
        )
    {
        let base = cleaned.clone();
        return (
            cleaned,
            vec![
                format!("fundamentos de {base}"),
                format!("practica guiada de {base}"),
                format!("diagnostico y fallos en {base}"),
            ],
        );
    }

    // Well-structured starter subtopic maps for common domains (extensible dynamically during study)
    if any_word_or_phrase(&key, &["hardware", "pc", "computadora", "computadoras"]) {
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

    // Explicit 3D garment / clothing routing using strict whole-word boundaries
    // (checked BEFORE generic Blender so `aprende falda en Blender` stays focused on garments
    // while `"europa"` NEVER matches `"ropa"`!)
    let is_garment_goal = any_word_or_phrase(
        &key,
        &[
            "falda",
            "faldas",
            "skirt",
            "skirts",
            "camiseta",
            "camisetas",
            "pantalon",
            "pantalones",
            "vestido",
            "vestidos",
            "capa",
            "capas",
            "ropa",
            "armadura",
            "armaduras",
            "vestuario",
            "prenda",
            "prendas",
            "garment",
            "garments",
        ],
    );
    if is_garment_goal {
        if any_word_or_phrase(&key, &["falda", "faldas", "skirt", "skirts"]) {
            return (
                cleaned,
                vec![
                    "falda plisada y patron base".to_string(),
                    "pliegues y caida de falda".to_string(),
                    "ajuste y grosor de prenda".to_string(),
                ],
            );
        }
        return (
            cleaned,
            vec![
                "prenda principal y patron base".to_string(),
                "falda plisada y vuelo".to_string(),
                "capa y acabados de vestuario".to_string(),
            ],
        );
    }
    if any_word_or_phrase(&key, &["anatomia", "cuerpo humano", "rostro", "craneo"]) {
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
    if any_word_or_phrase(&key, &["blender", "modelado 3d", "escultura", "sculpt"]) {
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
    if any_word_or_phrase(&key, &["rust", "programacion", "codigo", "code"]) {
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

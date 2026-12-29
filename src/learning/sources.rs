use crate::brain::planner::normalize_spanish;
use crate::brain::ImageInput;
use crate::core::logger;
use crate::discovery::{discover_yt_dlp, YtDlpCommand};
use crate::eyes::capture::encode_image_to_frame;
use crate::hands::KillSwitch;
use crate::knowledge::KnowledgeStore;
use rand::Rng;
use reqwest::blocking::{Client, Response};
use reqwest::header::{HeaderMap, HeaderValue, ACCEPT, ACCEPT_LANGUAGE};
use scraper::{Html, Selector};
use serde_json::Value;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::Duration;
use url::Url;

/// Single authoritative minimum byte/character length for accepted web source text,
/// shared uniformly across web fallback providers (`sources.rs`) and causal observation (`engine_v35.rs`).
pub const MIN_WEB_CONTENT_BYTES: usize = 120;

#[derive(Debug, Clone)]
pub struct StudyMaterial {
    pub source_id: String,
    pub url_or_path: String,
    pub title: String,
    pub kind: String, // "web", "article", "video", "inbox"
    pub text: String,
    pub images: Vec<ImageInput>,
}

/// Normalizes, deduplicates, strips filler stopwords, and trims a web search query
/// strictly to `<= max_words` (hard ceiling 7 keywords) so search engines and open APIs
/// receive crisp, high-signal queries instead of bloated repeated strings.
pub fn normalize_and_trim_search_query(topic: &str, subtopic: &str, max_words: usize) -> String {
    const STOPWORDS: &[&str] = &[
        "de", "del", "la", "el", "los", "las", "y", "e", "o", "u", "en", "para", "por", "con",
        "sin", "un", "una", "unos", "unas", "al", "lo", "se", "su", "sus", "que", "como", "sobre",
        "the", "and", "of", "for", "to", "in", "on", "with", "from", "by", "a", "an", "is", "are",
        "technical", "documentation", "docs", "aprende", "estudia", "estudio", "aprender",
    ];
    const PRIMARY_TOOLS: &[&str] = &[
        "blender", "rust", "python", "godot", "cargo", "unreal", "unity", "hardware", "gpu", "cpu",
    ];
    const SECONDARY_ANCHORS: &[&str] = &[
        "anime", "anatomia", "anatomy", "shader", "toon", "pbr", "sculpt", "rigging",
    ];

    let cap = max_words.clamp(1, 7);
    let tokenize = |raw: &str| -> Vec<String> {
        normalize_spanish(raw)
            .split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
            .map(str::trim)
            .filter(|w| !w.is_empty() && (w.len() >= 2 || *w == "c"))
            .filter(|w| !STOPWORDS.contains(w))
            .map(str::to_string)
            .collect()
    };

    let topic_tokens = tokenize(topic);
    let sub_tokens = tokenize(subtopic);

    let mut out: Vec<String> = Vec::with_capacity(cap);
    let mut seen: HashSet<String> = HashSet::new();
    let mut push_unique = |tok: &str| -> usize {
        if out.len() >= cap {
            return out.len();
        }
        let key = tok.to_ascii_lowercase();
        if seen.insert(key) {
            out.push(tok.to_string());
        }
        out.len()
    };

    // 1A. Prioritize primary tool/platform anchor FIRST (e.g. "blender", "rust", "gpu")
    for t in topic_tokens.iter().chain(sub_tokens.iter()) {
        if PRIMARY_TOOLS.contains(&t.as_str()) && push_unique(t) >= 2 {
            break;
        }
    }
    // 1B. Add up to 1 secondary domain anchor (e.g. "anime", "anatomia") if room remains
    for t in &topic_tokens {
        if SECONDARY_ANCHORS.contains(&t.as_str()) {
            let _ = push_unique(t);
            break;
        }
    }
    // 2. Include core subtopic keywords next (most specific)
    for s in &sub_tokens {
        let _ = push_unique(s);
    }
    // 3. Fill remaining slots up to `cap` with unique topic tokens
    for t in &topic_tokens {
        let _ = push_unique(t);
    }

    out.join(" ")
}

/// Formats exact reqwest HTTP failure diagnostics (`is_timeout`, `is_connect`, `status`)
/// for clean troubleshooting in `logs/doto_v35.log`.
pub fn describe_reqwest_error(err: &reqwest::Error) -> String {
    format!(
        "is_timeout={} is_connect={} is_request={} status={:?} detail={}",
        err.is_timeout(),
        err.is_connect(),
        err.is_request(),
        err.status().map(|s| s.as_u16()),
        err
    )
}

pub type WebSourceProvider<'a> = &'a dyn Fn(&str) -> Result<StudyMaterial, String>;

fn domain_token_matches(hay_tok: &str, needle: &str) -> bool {
    if hay_tok == needle {
        return true;
    }
    // Allow cross-language technical cognates (`proporciones` <-> `proportional`, `anatomia` <-> `anatomy`)
    // ONLY on long roots (>= 6 chars with shared 5-char stem), NEVER short substring collisions (`ropa` in `europa`)!
    if needle.len() >= 6 && hay_tok.len() >= 6 {
        let n_stem: String = needle.chars().take(5).collect();
        let h_stem: String = hay_tok.chars().take(5).collect();
        if n_stem == h_stem {
            return true;
        }
    }
    false
}

fn count_web_domain_overlap_stats(text: &str, topic: &str, subtopic: &str) -> (usize, usize, usize) {
    const STOPWORDS: &[&str] = &[
        "de", "del", "la", "el", "los", "las", "y", "en", "para", "por", "con", "sin", "un", "una",
        "sobre", "como", "the", "and", "of", "for", "to", "in", "on", "with", "from", "by",
        "aprende", "estudia", "fundamentos", "practica", "guiada", "diagnostico", "fallos",
    ];
    let hay_norm = normalize_spanish(text);
    let hay_tokens: Vec<&str> = hay_norm
        .split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
        .filter(|t| t.len() >= 3)
        .collect();
    let mut seen = HashSet::new();
    let mut distinct_hits = 0usize;
    let mut total_occurrences = 0usize;
    for part in [topic, subtopic] {
        for raw_w in
            normalize_spanish(part).split(|c: char| !c.is_alphanumeric() && c != '+' && c != '#')
        {
            if raw_w.len() >= 3 && !STOPWORDS.contains(&raw_w) && seen.insert(raw_w.to_string()) {
                let occ = hay_tokens
                    .iter()
                    .filter(|t| domain_token_matches(t, raw_w))
                    .count();
                if occ > 0 {
                    distinct_hits += 1;
                    total_occurrences = total_occurrences.saturating_add(occ);
                }
            }
        }
    }
    (distinct_hits, total_occurrences, seen.len())
}

/// Counts meaningful non-stopword whole-token domain hits inside `text` for `(topic, subtopic)`.
pub fn count_web_domain_overlap(text: &str, topic: &str, subtopic: &str) -> usize {
    count_web_domain_overlap_stats(text, topic, subtopic).0
}

fn strip_leading_title_echo<'a>(body: &'a str, title: &str) -> &'a str {
    let b = body.trim();
    let t = title.trim();
    if t.is_empty() {
        return b;
    }
    let t_norm = normalize_spanish(t);
    if t_norm.is_empty() {
        return b;
    }
    if let Some((first_line, rest)) = b.split_once('\n') {
        if normalize_spanish(first_line) == t_norm {
            return rest.trim();
        }
    }
    let b_norm = normalize_spanish(b);
    if b_norm.starts_with(&t_norm) && b.len() >= t.len() && b.is_char_boundary(t.len()) {
        return b[t.len()..]
            .trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '-' || c == '|');
    }
    b
}

/// Unified relevance + length validator executed INSIDE the web fallback provider loop.
/// Validates STRICTLY the page BODY (never letting a keyword match in `mat.title` alone or a
/// leading title echo approve an irrelevant page!), rejects `< MIN_WEB_CONTENT_BYTES` (120 bytes),
/// and rejects boilerplate/cookie pages so fallback advances cleanly to the next provider.
pub fn is_web_material_relevant_for_topic(mat: &StudyMaterial, topic: &str, subtopic: &str) -> bool {
    let body = strip_leading_title_echo(&mat.text, &mat.title);
    if body.len() < MIN_WEB_CONTENT_BYTES {
        return false;
    }
    let term_count = body
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()))
        .filter(|w| w.len() >= 4)
        .take(3)
        .count();
    if term_count < 2 {
        return false;
    }
    // Evaluate domain overlap STRICTLY against the body — NEVER merge `mat.title`!
    let (body_hits, total_occ, query_term_count) =
        count_web_domain_overlap_stats(body, topic, subtopic);
    if body_hits == 0 {
        return false;
    }
    // Reject English/Spanish boilerplate/cookie/login pages unless body deeply matches domain
    let body_lower = normalize_spanish(body);
    let boilerplate_signals = [
        "accept all cookies",
        "aceptar todas las cookies",
        "privacy policy",
        "politica de privacidad",
        "terms of service",
        "terminos de servicio",
        "newsletter signup",
        "suscribete al boletin",
        "enable javascript",
        "page not found",
        "pagina no encontrada",
        "cookie banner",
        "aviso legal",
        "mapa del sitio",
        "iniciar sesion",
        "sign in",
    ]
    .iter()
    .filter(|m| body_lower.contains(**m))
    .count();
    if boilerplate_signals >= 2 && body_hits < 2 {
        return false;
    }
    // For multi-term queries, a single incidental mention (e.g. a smoothie recipe mentioning
    // "blender" once while titled "Falda en Blender") MUST NOT stop the fallback!
    if query_term_count >= 2 && body_hits < 2 {
        return total_occ >= 3 && boilerplate_signals == 0;
    }
    true
}

/// Pure generic fallback orchestrator: tries real web source providers in order, validating BOTH
/// `MIN_WEB_CONTENT_BYTES` (120) AND domain relevance INSIDE the loop so an irrelevant 212-byte
/// page is rejected immediately and fallback continues to the next provider.
pub fn discover_with_fallback_providers<F>(
    trimmed_query: &str,
    providers: &[(&str, F)],
) -> Result<StudyMaterial, String>
where
    F: Fn(&str) -> Result<StudyMaterial, String>,
{
    discover_with_fallback_providers_checked(trimmed_query, trimmed_query, "", providers)
}

/// Topic/subtopic-aware fallback orchestrator validating size (`>= 120`) AND relevance before stopping.
pub fn discover_with_fallback_providers_checked<F>(
    trimmed_query: &str,
    topic: &str,
    subtopic: &str,
    providers: &[(&str, F)],
) -> Result<StudyMaterial, String>
where
    F: Fn(&str) -> Result<StudyMaterial, String>,
{
    let mut errors = Vec::new();
    for (name, provider) in providers {
        match provider(trimmed_query) {
            Ok(mat) if is_web_material_relevant_for_topic(&mat, topic, subtopic) => return Ok(mat),
            Ok(mat) => {
                let len = mat.text.trim().len();
                let body = strip_leading_title_echo(&mat.text, &mat.title);
                let hits = count_web_domain_overlap(body, topic, subtopic);
                let msg = if len < MIN_WEB_CONTENT_BYTES {
                    format!("{name}: contenido insuficiente ({len} < {MIN_WEB_CONTENT_BYTES} bytes)")
                } else {
                    format!("{name}: pagina irrelevante ({len} bytes, {hits} coincidencia(s) validas con '{topic}/{subtopic}') -> descartada")
                };
                logger::log_warn("sources", &msg);
                errors.push(msg);
            }
            Err(err) => {
                let msg = format!("{name}: {err}");
                logger::log_warn("sources", &msg);
                errors.push(msg);
            }
        }
    }
    Err(format!(
        "Todas las fuentes reales fallaron o fueron irrelevantes para '{trimmed_query}' ({})",
        errors.join(" | ")
    ))
}

/// Pure parser for MediaWiki `action=query&list=search&format=json` responses.
pub fn parse_wikipedia_search_page_ids(body: &str) -> Vec<(u64, String)> {
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return Vec::new();
    };
    v["query"]["search"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|item| {
                    let id = item["pageid"].as_u64()?;
                    let title = item["title"].as_str()?.trim().to_string();
                    Some((id, title))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Pure parser for MediaWiki `action=query&prop=extracts&explaintext=1&format=json` responses.
pub fn parse_wikipedia_extract_json(body: &str, lang: &str) -> Option<StudyMaterial> {
    let v = serde_json::from_str::<Value>(body).ok()?;
    let pages = v["query"]["pages"].as_object()?;
    for (pid, page) in pages {
        let title = page["title"].as_str().unwrap_or("").trim();
        let extract = page["extract"].as_str().unwrap_or("").trim();
        if !title.is_empty() && extract.len() >= MIN_WEB_CONTENT_BYTES {
            let url = format!("https://{lang}.wikipedia.org/?curid={pid}");
            return Some(StudyMaterial {
                source_id: format!("wiki:{lang}:{pid}"),
                url_or_path: url,
                title: title.to_string(),
                kind: "wikipedia_api".to_string(),
                text: truncate_chars(extract, 4200),
                images: vec![],
            });
        }
    }
    None
}

/// Pure parser for DuckDuckGo Instant Answer JSON (`api.duckduckgo.com/?format=json`).
pub fn parse_ddg_instant_json(body: &str, query: &str) -> Option<StudyMaterial> {
    let v = serde_json::from_str::<Value>(body).ok()?;
    let mut chunks = Vec::new();
    if let Some(abs) = v["AbstractText"].as_str() {
        let trimmed = abs.trim();
        if !trimmed.is_empty() {
            chunks.push(trimmed.to_string());
        }
    }
    if let Some(related) = v["RelatedTopics"].as_array() {
        for item in related.iter().take(6) {
            if let Some(txt) = item["Text"].as_str() {
                let t = txt.trim();
                if !t.is_empty() {
                    chunks.push(t.to_string());
                }
            } else if let Some(sub) = item["Topics"].as_array() {
                for nested in sub.iter().take(3) {
                    if let Some(txt) = nested["Text"].as_str() {
                        let t = txt.trim();
                        if !t.is_empty() {
                            chunks.push(t.to_string());
                        }
                    }
                }
            }
        }
    }
    let joined = chunks.join(" ");
    if joined.len() < MIN_WEB_CONTENT_BYTES {
        return None;
    }
    let title = v["Heading"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(query)
        .to_string();
    let url = v["AbstractURL"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("https://api.duckduckgo.com/")
        .to_string();
    Some(StudyMaterial {
        source_id: format!("ddg_ia:{}", canonical_source_key(&title)),
        url_or_path: url,
        title,
        kind: "ddg_instant_api".to_string(),
        text: truncate_chars(&joined, 3800),
        images: vec![],
    })
}

/// Selects official documentation URLs matching a topic/subtopic (real HTTP GET, never hardcoded text).
fn official_doc_urls_for(topic: &str, subtopic: &str) -> Vec<&'static str> {
    let combined = format!("{} {}", normalize_spanish(topic), normalize_spanish(subtopic));
    if combined.contains("rust") || combined.contains("cargo") || combined.contains("concurrencia") {
        if combined.contains("concurrencia") || combined.contains("hilo") || combined.contains("thread") {
            return vec![
                "https://doc.rust-lang.org/book/ch16-00-concurrency.html",
                "https://doc.rust-lang.org/book/ch16-01-threads.html",
            ];
        }
        return vec![
            "https://doc.rust-lang.org/book/ch04-01-what-is-ownership.html",
            "https://doc.rust-lang.org/book/ch10-02-traits.html",
        ];
    }
    if combined.contains("blender")
        || combined.contains("anatomia")
        || combined.contains("escultura")
        || combined.contains("modelado")
        || combined.contains("topologia")
        || combined.contains("proporcion")
        || combined.contains("craneo")
        || combined.contains("rostro")
        || combined.contains("cabello")
        || combined.contains("shader")
    {
        if combined.contains("cabello") || combined.contains("curva") || combined.contains("bezier") {
            return vec![
                "https://docs.blender.org/manual/en/latest/modeling/curves/introduction.html",
                "https://docs.blender.org/manual/en/latest/modeling/curves/properties/geometry.html",
            ];
        }
        if combined.contains("shader") || combined.contains("toon") || combined.contains("material") {
            return vec![
                "https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html",
                "https://docs.blender.org/manual/en/latest/render/shader_nodes/converter/color_ramp.html",
            ];
        }
        if combined.contains("sculpt")
            || combined.contains("anatomia")
            || combined.contains("craneo")
            || combined.contains("rostro")
            || combined.contains("proporcion")
            || combined.contains("canon")
            || combined.contains("torso")
            || combined.contains("extremidad")
        {
            return vec![
                "https://docs.blender.org/manual/en/latest/sculpt_paint/sculpting/introduction.html",
                "https://docs.blender.org/manual/en/latest/modeling/meshes/editing/mesh/transform/proportional_edit.html",
            ];
        }
        return vec![
            "https://docs.blender.org/manual/en/latest/modeling/meshes/introduction.html",
            "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/subdivision_surface.html",
        ];
    }
    Vec::new()
}

/// Rewrites a Spanish/mixed topic + subtopic into a crisp 3-5 word English search query
/// that ALWAYS includes `"blender"` so YouTube and web searches return clean Blender 4/5 tutorials.
pub fn rewrite_query_to_english(topic_id: &str, subtopic: &str) -> String {
    let norm_topic = normalize_spanish(topic_id);
    let norm_sub = normalize_spanish(subtopic);
    let combined = format!("{norm_topic} {norm_sub}");

    let mut keywords: Vec<&'static str> = vec!["blender"];

    // Add domain anchor from topic
    if norm_topic.contains("cabello") || norm_topic.contains("curva") {
        keywords.push("anime");
        keywords.push("hair");
        keywords.push("bezier");
    } else if norm_topic.contains("facial") || norm_topic.contains("frieren") || norm_topic.contains("rostro") {
        keywords.push("anime");
        keywords.push("face");
        keywords.push("topology");
    } else if norm_topic.contains("sculpt") || norm_topic.contains("anatomia") {
        keywords.push("sculpt");
        keywords.push("character");
    } else if norm_topic.contains("shader") || norm_topic.contains("toon") {
        keywords.push("anime");
        keywords.push("cel");
        keywords.push("shader");
    } else if norm_topic.contains("rig") || norm_topic.contains("expresion") {
        keywords.push("rigging");
        keywords.push("armature");
    } else {
        keywords.push("mesh");
        keywords.push("modeling");
    }

    // Translate specific Spanish/technical subtopic tokens to concise English keywords
    let dictionary: &[(&str, &str)] = &[
        ("colorramp", "colorramp"),
        ("shader to rgb", "shader"),
        ("solidify", "outline"),
        ("contorno", "outline"),
        ("normales", "normals"),
        ("data transfer", "normals"),
        ("bevel", "bevel"),
        ("bisel", "bevel"),
        ("taper", "curve"),
        ("tilt", "tilt"),
        ("inclinacion", "tilt"),
        ("grosor", "radius"),
        ("radio", "radius"),
        ("mechon", "strands"),
        ("flequillo", "bangs"),
        ("coleta", "twintails"),
        ("oreja", "ears"),
        ("ojo", "eyes"),
        ("boca", "mouth"),
        ("nariz", "nose"),
        ("extrusion", "extrude"),
        ("extruir", "extrude"),
        ("merge", "merge"),
        ("soldar", "merge"),
        ("proporcional", "proportional"),
        ("edge loop", "loops"),
        ("loop", "loops"),
        ("pole", "topology"),
        ("mirror", "mirror"),
        ("simetria", "symmetry"),
        ("subdiv", "subdivide"),
        ("grab", "grab"),
        ("clay", "clay"),
        ("smooth", "smooth"),
        ("crease", "crease"),
        ("remesh", "remesh"),
        ("weight", "weight"),
        ("peso", "weight"),
        ("shape key", "shapekeys"),
        ("expresion", "shapekeys"),
        ("hueso", "bones"),
        ("curva", "curve"),
        ("bezier", "bezier"),
        ("vertice", "vertices"),
        ("topologia", "topology"),
    ];

    for &(needle, en_word) in dictionary {
        if combined.contains(needle) && !keywords.contains(&en_word) {
            keywords.push(en_word);
            if keywords.len() >= 5 {
                break;
            }
        }
    }

    // Clamp strictly to 3..=5 short English keywords
    if keywords.len() < 3 {
        keywords.push("tutorial");
    }
    keywords.truncate(5);
    keywords.join(" ")
}

/// Strict relevance filter evaluated BEFORE studying any YouTube video or web article.
/// - Title or body text MUST explicitly mention `blender`.
/// - Rejects obsolete Blender versions (`2.7x`, `2.8x`), competing 3D/render apps, podcasts, and unrelated science/2D videos.
/// - Enforces domain isolation (forbids animation/Graph Editor/Keyframes inside hair/topology/sculpt/shader topics).
pub fn is_source_relevant(
    topic_id: &str,
    title: &str,
    body_text: Option<&str>,
) -> Result<(), String> {
    let title_norm = normalize_spanish(title);
    let combined = match body_text {
        Some(body) if !body.trim().is_empty() => {
            format!("{title_norm} {}", normalize_spanish(body))
        }
        _ => title_norm.clone(),
    };

    // 1. Must mention Blender
    if !combined.contains("blender") {
        return Err(format!("Fuente irrelevante (no menciona Blender): '{title}'"));
    }

    // 2. Reject competing software, obsolete Blender 2.7/2.8, podcasts, and junk videos
    let forbidden_apps_and_junk = [
        "d5 render",
        "nomad sculpt",
        "zbrush",
        "autodesk maya",
        " maya ",
        "cinema 4d",
        "c4d",
        "unreal engine",
        "unreal",
        "unity",
        "fusion 360",
        "podcast",
        "khan academy",
        "pixar in a box",
        "collective intelligence",
        "michael levin",
        "joscha bach",
        "how to draw",
        "using ai",
        "ondas de choque",
        "blender hoy live",
        "plataforma de extensiones",
    ];
    for bad in forbidden_apps_and_junk {
        if title_norm.contains(bad) {
            return Err(format!(
                "Fuente bloqueada por filtro de relevancia ('{bad}'): '{title}'"
            ));
        }
    }
    // Check standalone word "maya" at edges too
    if has_word_token(&title_norm, "maya") {
        return Err(format!("Fuente bloqueada (Maya): '{title}'"));
    }

    // Reject obsolete Blender 2.7x / 2.8x versions
    for obsolete in ["2.7", "2.78", "2.79", "2.8", "2.80", "2.81", "2.82", "2.83"] {
        if has_version_token(&title_norm, obsolete) {
            return Err(format!(
                "Version obsoleta de Blender ('{obsolete}') rechazada: '{title}'"
            ));
        }
    }

    // 3. Domain isolation by topic area
    let t = normalize_spanish(topic_id);
    let is_modeling_or_hair = t.contains("cabello")
        || t.contains("curva")
        || t.contains("topologia")
        || t.contains("vertice")
        || t.contains("sculpt")
        || t.contains("anatomia")
        || t.contains("frieren");

    if is_modeling_or_hair {
        for off_domain in [
            "graph editor",
            "keyframe",
            "fotogramas clave",
            "dope sheet",
            "nla editor",
            "video editing",
            "sequencer",
            "animation curves",
            "curvas de animacion",
            "denoising",
            "optix",
            "oidn",
            "cycles denoiser",
            "import stl",
            "tilt shift",
            "tilt-shift",
            "miniature effect",
            "depth of field",
            "aperture",
            "camera lens",
            "bokeh",
            "macro photography",
            "dslr",
        ] {
            if title_norm.contains(off_domain) {
                return Err(format!(
                    "Fuente fuera de dominio para '{topic_id}' ('{off_domain}'): '{title}'"
                ));
            }
        }
    }

    if (t.contains("cabello") || t.contains("curva"))
        && (title_norm.contains("animation") || title_norm.contains("animacion"))
        && !title_norm.contains("hair")
        && !title_norm.contains("cabello")
    {
        return Err(format!(
            "Video de animacion ajeno a curvas de cabello: '{title}'"
        ));
    }

    if t.contains("shader") || t.contains("toon") {
        for off_shader in [
            "denoising",
            "optix",
            "oidn",
            "layers, scenes, environments",
            "keyframe",
            "graph editor",
            "dope sheet",
        ] {
            if title_norm.contains(off_shader) {
                return Err(format!(
                    "Fuente fuera de dominio para toon_shader_ui ('{off_shader}'): '{title}'"
                ));
            }
        }
    }

    Ok(())
}

/// Validates whether a newly discovered subtopic belongs to its topic domain before enqueueing.
pub fn is_subtopic_relevant(topic_id: &str, subtopic: &str) -> bool {
    let s = normalize_spanish(subtopic);
    if s.len() < 4 || s.len() > 80 {
        return false;
    }

    // Reject obvious cross-app / junk / animation pollution
    for bad in [
        "d5 render",
        "nomad",
        "zbrush",
        "maya",
        "cinema 4d",
        "unreal",
        "unity",
        "fusion 360",
        "podcast",
        "khan academy",
        "collective intelligence",
        "michael levin",
        "blender 2.7",
        "blender 2.8",
        "denoising",
        "optix",
        "oidn",
        "stl",
        "ondas de choque",
        "common_mistakes",
        "retry_hotkeys",
    ] {
        if s.contains(bad) {
            return false;
        }
    }

    let t = normalize_spanish(topic_id);
    if t.contains("cabello") || t.contains("curva") || t.contains("topologia") || t.contains("vertice") || t.contains("sculpt") {
        for off in [
            "graph editor",
            "keyframe",
            "fotograma clave",
            "dope sheet",
            "nla",
            "compositing",
            "sequencer",
            "tilt shift",
            "tilt-shift",
            "miniature effect",
            "depth of field",
            "aperture",
            "camera lens",
            "python",
            "bpy",
            "bmesh",
        ] {
            if s.contains(off) {
                return false;
            }
        }
    }
    true
}

fn has_word_token(haystack: &str, word: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut pos = 0;
    while let Some(rel) = haystack[pos..].find(word) {
        let idx = pos + rel;
        let end = idx + word.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

fn has_version_token(haystack: &str, ver: &str) -> bool {
    let bytes = haystack.as_bytes();
    let mut pos = 0;
    while let Some(rel) = haystack[pos..].find(ver) {
        let idx = pos + rel;
        let end = idx + ver.len();
        let left_ok = idx == 0 || !bytes[idx - 1].is_ascii_digit();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_digit();
        if left_ok && right_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

#[derive(Debug, Clone)]
pub struct ResearchFetcher {
    client: Client,
    yt_dlp: Option<YtDlpCommand>,
    inbox_dir: PathBuf,
}

impl ResearchFetcher {
    pub fn new() -> Result<Self, String> {
        let mut headers = HeaderMap::new();
        headers.insert(
            ACCEPT_LANGUAGE,
            HeaderValue::from_static("es-ES,es;q=0.9,en-US;q=0.8,en;q=0.7"),
        );
        headers.insert(
            ACCEPT,
            HeaderValue::from_static(
                "text/html,application/xhtml+xml,application/json;q=0.9,*/*;q=0.8",
            ),
        );

        let client = Client::builder()
            .timeout(Duration::from_secs(9))
            .connect_timeout(Duration::from_secs(8))
            .default_headers(headers)
            .redirect(reqwest::redirect::Policy::limited(5))
            .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.0.0.0 Safari/537.36")
            .build()
            .map_err(|e| format!("Error creando cliente HTTP de investigacion: {e}"))?;

        Ok(Self {
            client,
            yt_dlp: discover_yt_dlp(),
            inbox_dir: PathBuf::from("study_inbox"),
        })
    }

    pub fn has_yt_dlp(&self) -> bool {
        self.yt_dlp.is_some()
    }

    /// Sends a GET request with short exponential backoff on transient 429 / 5xx / connect / timeout errors
    /// and returns exact diagnostic details on failure.
    fn send_get_with_backoff(
        &self,
        url: &str,
        query_params: &[(&str, &str)],
        max_attempts: usize,
    ) -> Result<Response, String> {
        let attempts = max_attempts.max(1);
        let mut last_err = String::new();
        for attempt in 0..attempts {
            let mut req = self.client.get(url);
            if !query_params.is_empty() {
                req = req.query(query_params);
            }
            match req.send() {
                Ok(resp) => {
                    let status = resp.status();
                    if status.is_success() {
                        return Ok(resp);
                    }
                    last_err = format!("HTTP {} en '{url}'", status.as_u16());
                    let retryable = status.as_u16() == 429 || status.is_server_error();
                    if retryable && attempt + 1 < attempts {
                        let backoff_ms = 300u64 * (1u64 << attempt);
                        thread::sleep(Duration::from_millis(backoff_ms));
                        continue;
                    }
                    return Err(last_err);
                }
                Err(err) => {
                    last_err = format!("HTTP fallo en '{url}' ({})", describe_reqwest_error(&err));
                    let retryable = err.is_timeout() || err.is_connect();
                    if retryable && attempt + 1 < attempts {
                        let backoff_ms = 300u64 * (1u64 << attempt);
                        thread::sleep(Duration::from_millis(backoff_ms));
                        continue;
                    }
                    return Err(last_err);
                }
            }
        }
        Err(last_err)
    }

    /// Domain-agnostic web discovery with query trimming (<=6 unique words) and real open API fallbacks:
    /// 1. DuckDuckGo HTML
    /// 2. Wikipedia Open Search API (`es.wikipedia.org` + `en.wikipedia.org`)
    /// 3. DuckDuckGo Instant Answer JSON API (`api.duckduckgo.com`)
    /// 4. Official Domain Docs (`docs.blender.org` / `doc.rust-lang.org`)
    pub fn discover_general_page(&self, query: &str) -> Result<StudyMaterial, String> {
        self.discover_general_page_for(query, "")
    }

    pub fn discover_general_page_for(
        &self,
        topic: &str,
        subtopic: &str,
    ) -> Result<StudyMaterial, String> {
        let trimmed = normalize_and_trim_search_query(topic, subtopic, 6);
        if trimmed.is_empty() {
            return Err("Query de busqueda vacia tras normalizacion".to_string());
        }

        let ddg_html = |q: &str| -> Result<StudyMaterial, String> {
            let urls = self.search_duckduckgo(q)?;
            let mut last_err = format!("Sin resultados web DDG HTML para '{q}'");
            for url in urls.into_iter().take(3) {
                if !self.verify_url_reachable(&url) {
                    continue;
                }
                match self.download_and_parse_page(&url, "web", false) {
                    Ok(mat) if is_web_material_relevant_for_topic(&mat, topic, subtopic) => {
                        return Ok(mat);
                    }
                    Ok(mat) => {
                        last_err = format!(
                            "Pagina descartada ({} bytes, sin relevancia para '{topic}/{subtopic}') en '{url}'",
                            mat.text.trim().len()
                        );
                    }
                    Err(e) => last_err = e,
                }
            }
            Err(last_err)
        };
        let wiki_api = |q: &str| -> Result<StudyMaterial, String> {
            self.search_wikipedia_api(q, topic, subtopic)
        };
        let ddg_ia =
            |q: &str| -> Result<StudyMaterial, String> { self.search_duckduckgo_instant_api(q) };
        let official_docs = |_q: &str| -> Result<StudyMaterial, String> {
            self.fetch_official_domain_docs(topic, subtopic)
        };

        let providers: [(&str, WebSourceProvider<'_>); 4] = [
            ("duckduckgo_html", &ddg_html),
            ("wikipedia_api", &wiki_api),
            ("ddg_instant_api", &ddg_ia),
            ("official_docs", &official_docs),
        ];
        discover_with_fallback_providers_checked(&trimmed, topic, subtopic, &providers)
    }

    fn search_wikipedia_api(
        &self,
        query: &str,
        topic: &str,
        subtopic: &str,
    ) -> Result<StudyMaterial, String> {
        let mut last_err = format!("Wikipedia sin resultados para '{query}'");
        // Try Spanish first, then English (or shorter 3-word sub-query if needed)
        let short_q: String = query.split_whitespace().take(3).collect::<Vec<_>>().join(" ");
        let attempts = [("es", query), ("en", query), ("es", short_q.as_str()), ("en", short_q.as_str())];
        let mut tried = HashSet::new();

        for (lang, q) in attempts {
            if q.is_empty() || !tried.insert((lang, q.to_string())) {
                continue;
            }
            let api_url = format!("https://{lang}.wikipedia.org/w/api.php");
            let resp = match self.send_get_with_backoff(
                &api_url,
                &[
                    ("action", "query"),
                    ("list", "search"),
                    ("srsearch", q),
                    ("srlimit", "3"),
                    ("utf8", "1"),
                    ("format", "json"),
                ],
                2,
            ) {
                Ok(r) => r,
                Err(e) => {
                    last_err = e;
                    continue;
                }
            };
            let body = match resp.text() {
                Ok(b) => b,
                Err(e) => {
                    last_err = format!("Error leyendo JSON Wikipedia ({lang}): {e}");
                    continue;
                }
            };
            let hits = parse_wikipedia_search_page_ids(&body);
            for (page_id, _title) in hits.into_iter().take(2) {
                let pid_str = page_id.to_string();
                let ext_resp = match self.send_get_with_backoff(
                    &api_url,
                    &[
                        ("action", "query"),
                        ("prop", "extracts"),
                        ("exintro", "1"),
                        ("explaintext", "1"),
                        ("pageids", &pid_str),
                        ("format", "json"),
                    ],
                    2,
                ) {
                    Ok(r) => r,
                    Err(e) => {
                        last_err = e;
                        continue;
                    }
                };
                if let Ok(ext_body) = ext_resp.text() {
                    if let Some(mat) = parse_wikipedia_extract_json(&ext_body, lang) {
                        if is_web_material_relevant_for_topic(&mat, topic, subtopic) {
                            return Ok(mat);
                        }
                        last_err = format!(
                            "Extracto Wikipedia irrelevante para '{topic}/{subtopic}' ({})",
                            mat.title
                        );
                    }
                }
            }
        }
        Err(last_err)
    }

    fn search_duckduckgo_instant_api(&self, query: &str) -> Result<StudyMaterial, String> {
        let resp = self.send_get_with_backoff(
            "https://api.duckduckgo.com/",
            &[
                ("q", query),
                ("format", "json"),
                ("no_html", "1"),
                ("skip_disambig", "1"),
            ],
            2,
        )?;
        let body = resp
            .text()
            .map_err(|e| format!("Error leyendo JSON DuckDuckGo Instant Answer: {e}"))?;
        parse_ddg_instant_json(&body, query)
            .ok_or_else(|| format!("DuckDuckGo Instant Answer vacio para '{query}'"))
    }

    fn fetch_official_domain_docs(&self, topic: &str, subtopic: &str) -> Result<StudyMaterial, String> {
        let urls = official_doc_urls_for(topic, subtopic);
        if urls.is_empty() {
            return Err(format!(
                "Sin URL oficial directa configurada para '{topic}/{subtopic}'"
            ));
        }
        let mut last_err = "Sin respuesta de documentacion oficial".to_string();
        for url in urls {
            match self.download_and_parse_page(url, "official_doc", false) {
                Ok(mat) if is_web_material_relevant_for_topic(&mat, topic, subtopic) => {
                    return Ok(mat);
                }
                Ok(mat) => {
                    last_err = format!(
                        "Documentacion oficial descartada ({} bytes, sin relevancia) en '{url}'",
                        mat.text.trim().len()
                    );
                }
                Err(e) => last_err = e,
            }
        }
        Err(last_err)
    }

    /// Channel 3: Scans local `study_inbox/` for unseen reference images or HTML/MD/TXT articles.
    pub fn fetch_next_inbox(&self, store: &KnowledgeStore) -> Option<StudyMaterial> {
        let entries = fs::read_dir(&self.inbox_dir).ok()?;
        let mut files: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        files.sort();

        for path in files {
            let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            if name.eq_ignore_ascii_case("README.txt") || name.starts_with('.') {
                continue;
            }
            let source_id = format!("inbox:{}", name.to_ascii_lowercase());
            if store.is_source_seen(&source_id) {
                continue;
            }

            let ext = path
                .extension()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();

            match ext.as_str() {
                "png" | "jpg" | "jpeg" | "webp" | "bmp" => {
                    if let Ok(img) = image::open(&path) {
                        if let Ok(frame) = encode_image_to_frame(img, 1024, name, None) {
                            return Some(StudyMaterial {
                                source_id,
                                url_or_path: path.display().to_string(),
                                title: format!("Referencia local: {name}"),
                                kind: "inbox".to_string(),
                                text: format!(
                                    "Imagen de referencia local '{}' ubicada en study_inbox/. Analiza la topologia, silueta, flujo de aristas, nodos o interfaz de Blender visible en la imagen y traduce lo observado a pasos manuales de Blender GUI.",
                                    name
                                ),
                                images: vec![ImageInput::jpeg(frame.base64_jpeg, name)],
                            });
                        }
                    }
                }
                "html" | "htm" => {
                    if let Ok(raw) = fs::read_to_string(&path) {
                        let (title, text, _) = extract_html_content(&raw, None);
                        return Some(StudyMaterial {
                            source_id,
                            url_or_path: path.display().to_string(),
                            title: if title.is_empty() {
                                name.to_string()
                            } else {
                                title
                            },
                            kind: "inbox".to_string(),
                            text: truncate_chars(&text, 4500),
                            images: vec![],
                        });
                    }
                }
                "md" | "txt" => {
                    if let Ok(raw) = fs::read_to_string(&path) {
                        return Some(StudyMaterial {
                            source_id,
                            url_or_path: path.display().to_string(),
                            title: name.to_string(),
                            kind: "inbox".to_string(),
                            text: truncate_chars(&raw, 4500),
                            images: vec![],
                        });
                    }
                }
                _ => continue,
            }
        }
        None
    }

    /// Channel 1: Studies unseen official Blender docs, articles, and web pages + downloads relevant technical diagrams.
    /// Uses short English queries, verifies URLs before studying, and applies strict Blender relevance filtering.
    pub fn fetch_web_or_article(
        &self,
        topic_id: &str,
        seed_urls: &[String],
        search_queries: &[String],
        subtopic: &str,
        fetch_images: bool,
        store: &mut KnowledgeStore,
    ) -> Result<StudyMaterial, String> {
        let mut candidate_urls: Vec<(String, String)> = Vec::new();
        let mut dedup = HashSet::new();

        // 1. Authoritative seed URLs first (docs.blender.org, etc.)
        for url in seed_urls {
            let sid = format!("web:{}", canonical_source_key(url));
            if !store.is_source_seen(&sid) && dedup.insert(url.clone()) {
                candidate_urls.push((url.clone(), "article".to_string()));
            }
        }

        // 2. Real web discovery via short English queries (docs.blender.org + general Blender tutorials)
        let en_query = rewrite_query_to_english(topic_id, subtopic);
        let mut queries = vec![
            format!("site:docs.blender.org/manual/en/latest/ {en_query}"),
            format!("{en_query} tutorial"),
        ];
        for q in search_queries.iter().take(1) {
            if !q.trim().is_empty() {
                queries.push(q.clone());
            }
        }

        for q in queries.iter().take(3) {
            if candidate_urls.len() >= 8 {
                break;
            }
            if let Ok(found) = self.search_duckduckgo(q) {
                for url in found {
                    let sid = format!("web:{}", canonical_source_key(&url));
                    if !store.is_source_seen(&sid) && dedup.insert(url.clone()) {
                        let kind = if url.contains("docs.blender.org") {
                            "article"
                        } else {
                            "web"
                        };
                        candidate_urls.push((url, kind.to_string()));
                    }
                }
            }
        }

        let mut last_err = "No se encontraron URLs nuevas disponibles para estudiar.".to_string();
        for (url, kind) in candidate_urls.into_iter().take(8) {
            // Quick HEAD/GET check to skip 404 pages cleanly and remember them so we don't retry broken links
            if !self.verify_url_reachable(&url) {
                let sid = format!("web:{}", canonical_source_key(&url));
                store.mark_source_seen(&sid, &url, topic_id, "broken_404");
                last_err = format!("URL no disponible (404/error): '{url}'");
                continue;
            }

            match self.download_and_parse_page(&url, &kind, fetch_images) {
                Ok(mat) if mat.text.len() >= 180 => {
                    if let Err(reason) = is_source_relevant(topic_id, &mat.title, Some(&mat.text)) {
                        store.mark_source_seen(&mat.source_id, &url, topic_id, "filtered_out");
                        last_err = reason;
                        continue;
                    }
                    return Ok(mat);
                }
                Ok(_) => {
                    last_err = format!("Pagina '{url}' contenia muy poco texto util.");
                }
                Err(e) => {
                    if e.contains("HTTP 404") {
                        let sid = format!("web:{}", canonical_source_key(&url));
                        store.mark_source_seen(&sid, &url, topic_id, "broken_404");
                    }
                    last_err = e;
                }
            }
        }

        Err(last_err)
    }

    fn verify_url_reachable(&self, url: &str) -> bool {
        match self
            .client
            .head(url)
            .timeout(Duration::from_secs(7))
            .send()
        {
            Ok(resp) if resp.status().is_success() => true,
            // Some servers reject HEAD with 403/405 even when GET succeeds
            Ok(resp) if resp.status().as_u16() == 405 || resp.status().as_u16() == 403 => true,
            Ok(_) => false,
            Err(_) => false,
        }
    }

    fn search_duckduckgo(&self, query: &str) -> Result<Vec<String>, String> {
        let trimmed = normalize_and_trim_search_query(query, "", 7);
        let q = if trimmed.is_empty() { query } else { &trimmed };
        let resp = self
            .send_get_with_backoff("https://html.duckduckgo.com/html/", &[("q", q)], 2)
            .map_err(|e| format!("Error buscando en DuckDuckGo HTML '{q}': {e}"))?;
        let body = resp
            .text()
            .map_err(|e| format!("Error leyendo resultados web: {e}"))?;
        let doc = Html::parse_document(&body);
        let sel = Selector::parse("a.result__a").map_err(|e| format!("Selector error: {e:?}"))?;

        let mut urls = Vec::new();
        for el in doc.select(&sel) {
            let Some(href) = el.value().attr("href") else {
                continue;
            };
            if let Some(clean_url) = unwrap_ddg_redirect(href) {
                let lower = clean_url.to_ascii_lowercase();
                if lower.contains("youtube.com")
                    || lower.contains("youtu.be")
                    || lower.ends_with(".pdf")
                    || lower.ends_with(".zip")
                {
                    continue;
                }
                urls.push(clean_url);
                if urls.len() >= 6 {
                    break;
                }
            }
        }
        Ok(urls)
    }

    fn download_and_parse_page(
        &self,
        url: &str,
        kind: &str,
        fetch_images: bool,
    ) -> Result<StudyMaterial, String> {
        let resp = self
            .client
            .get(url)
            .send()
            .map_err(|e| format!("No se pudo descargar '{url}': {e}"))?;
        if !resp.status().is_success() {
            return Err(format!("HTTP {} al leer '{url}'", resp.status()));
        }
        let content_type = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_ascii_lowercase();
        if !content_type.is_empty()
            && !content_type.contains("text/")
            && !content_type.contains("html")
        {
            return Err(format!(
                "Tipo de contenido no textual en '{url}': {content_type}"
            ));
        }

        let html = resp
            .text()
            .map_err(|e| format!("Error leyendo HTML de '{url}': {e}"))?;
        let base_url = Url::parse(url).ok();
        let (title, text, img_urls) = extract_html_content(&html, base_url.as_ref());

        let mut images = Vec::new();
        if fetch_images {
            for img_url in img_urls.into_iter().take(6) {
                if images.len() >= 2 {
                    break;
                }
                if let Some(img_input) = self.download_technical_image(&img_url, None) {
                    images.push(img_input);
                }
            }
        }

        Ok(StudyMaterial {
            source_id: format!("web:{}", canonical_source_key(url)),
            url_or_path: url.to_string(),
            title: if title.is_empty() {
                url.to_string()
            } else {
                title
            },
            kind: kind.to_string(),
            text: truncate_chars(&text, 4400),
            images,
        })
    }

    pub fn download_technical_image(
        &self,
        img_url: &str,
        save_path: Option<PathBuf>,
    ) -> Option<ImageInput> {
        let resp = self
            .client
            .get(img_url)
            .timeout(Duration::from_secs(12))
            .send()
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let bytes = resp.bytes().ok()?;
        if bytes.len() < 4_000 || bytes.len() > 8_000_000 {
            return None;
        }
        let img = image::load_from_memory(&bytes).ok()?;
        if img.width() < 160 || img.height() < 100 {
            return None;
        }
        let label = img_url.rsplit('/').next().unwrap_or("diagrama");
        let frame = encode_image_to_frame(img, 896, label, save_path).ok()?;
        Some(ImageInput::jpeg(frame.base64_jpeg, label))
    }

    /// Loads visual character references from `study_inbox/` first; if fewer than 2 exist,
    /// searches the web for turnaround / reference sheet images and saves 2-3 images to `refs_dir`.
    pub fn fetch_character_references(
        &self,
        character_name: &str,
        refs_dir: &Path,
    ) -> Vec<(PathBuf, ImageInput)> {
        let _ = fs::create_dir_all(refs_dir);
        let mut results: Vec<(PathBuf, ImageInput)> = Vec::new();
        let char_norm = normalize_spanish(character_name);

        // 1. Check local study_inbox/ first
        if let Ok(entries) = fs::read_dir(&self.inbox_dir) {
            let mut files: Vec<PathBuf> = entries
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.is_file())
                .collect();
            files.sort();
            for path in files {
                let ext = path
                    .extension()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !matches!(ext.as_str(), "png" | "jpg" | "jpeg" | "webp" | "bmp") {
                    continue;
                }
                let fname = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("ref.jpg");
                let fname_norm = normalize_spanish(fname);
                // Prioritize images naming the character, or any inbox image if few
                if fname_norm.contains(&char_norm) || results.is_empty() {
                    if let Ok(img) = image::open(&path) {
                        let dest = refs_dir.join(format!("inbox_{}.jpg", results.len() + 1));
                        if let Ok(frame) =
                            encode_image_to_frame(img, 896, fname, Some(dest.clone()))
                        {
                            results.push((dest, ImageInput::jpeg(frame.base64_jpeg, fname)));
                            if results.len() >= 3 {
                                return results;
                            }
                        }
                    }
                }
            }
        }

        if results.len() >= 2 {
            return results;
        }

        // 2. Search web pages for character turnaround reference sheet images
        let queries = [
            format!("{character_name} anime character turnaround reference sheet"),
            format!("{character_name} anime character design front back"),
        ];
        let mut seen_imgs = HashSet::new();

        for q in queries {
            if results.len() >= 3 {
                break;
            }
            // Try Wikimedia / fandom / anime reference pages returned by DuckDuckGo
            if let Ok(urls) = self.search_duckduckgo(&q) {
                for page_url in urls.into_iter().take(5) {
                    if results.len() >= 3 {
                        break;
                    }
                    let Ok(resp) = self.client.get(&page_url).timeout(Duration::from_secs(12)).send() else {
                        continue;
                    };
                    if !resp.status().is_success() {
                        continue;
                    }
                    let Ok(html) = resp.text() else {
                        continue;
                    };
                    let base = Url::parse(&page_url).ok();
                    let (_, _, img_urls) = extract_html_content(&html, base.as_ref());
                    for img_url in img_urls.into_iter().take(6) {
                        if results.len() >= 3 {
                            break;
                        }
                        if !seen_imgs.insert(img_url.clone()) {
                            continue;
                        }
                        let dest = refs_dir.join(format!("ref_{}.jpg", results.len() + 1));
                        if let Some(img_in) =
                            self.download_technical_image(&img_url, Some(dest.clone()))
                        {
                            results.push((dest, img_in));
                        }
                    }
                }
            }
        }

        // 3. Fallback: try YouTube thumbnail of a Blender modeling reference/timelapse of the character
        if results.is_empty() {
            if let Some(ref ytdlp) = self.yt_dlp {
                let q = format!("blender {character_name} 3d character modeling");
                if let Ok(out) = ytdlp
                    .build_command()
                    .args([
                        "--flat-playlist",
                        "--dump-json",
                        "--no-warnings",
                        &format!("ytsearch3:{q}"),
                    ])
                    .output()
                {
                    let stdout = String::from_utf8_lossy(&out.stdout);
                    for line in stdout.lines() {
                        if results.len() >= 2 {
                            break;
                        }
                        if let Ok(v) = serde_json::from_str::<Value>(line) {
                            if let Some(id) = v.get("id").and_then(Value::as_str) {
                                let thumb = format!("https://i.ytimg.com/vi/{id}/hqdefault.jpg");
                                let dest = refs_dir.join(format!("ref_yt_{}.jpg", results.len() + 1));
                                if let Some(img_in) =
                                    self.download_technical_image(&thumb, Some(dest.clone()))
                                {
                                    results.push((dest, img_in));
                                }
                            }
                        }
                    }
                }
            }
        }

        results
    }

    /// Channel 2: Studies YouTube tutorials using short English queries, strict relevance filtering,
    /// `yt-dlp --skip-download --write-sub --write-auto-sub` + thumbnail/keyframes and 4-9s jitter.
    pub fn fetch_youtube_video(
        &self,
        topic_id: &str,
        _video_queries: &[String],
        subtopic: &str,
        store: &mut KnowledgeStore,
        kill_switch: &KillSwitch,
    ) -> Result<StudyMaterial, String> {
        let Some(ref ytdlp) = self.yt_dlp else {
            return Err(
                "yt-dlp no esta disponible en PATH ni como modulo Python (python -m yt_dlp)."
                    .to_string(),
            );
        };

        // Anti-block jitter (4-9s) interruptible by kill-switch
        let fast_jitter = env::var("DOTO_FAST_JITTER")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let jitter_ms = if fast_jitter {
            500u64
        } else {
            rand::thread_rng().gen_range(4000..=9000)
        };
        sleep_interruptible(jitter_ms, kill_switch)?;

        // Always use short, clean English query with explicit "blender"
        let query = rewrite_query_to_english(topic_id, subtopic);

        // 1. Search up to 8 candidate videos so filtering out junk still leaves quality Blender 4/5 tutorials
        let search_out = ytdlp
            .build_command()
            .args([
                "--flat-playlist",
                "--dump-json",
                "--no-warnings",
                &format!("ytsearch8:{query}"),
            ])
            .output()
            .map_err(|e| format!("Error ejecutando yt-dlp ({}): {e}", ytdlp.display_name()))?;

        if !search_out.status.success() {
            let stderr = String::from_utf8_lossy(&search_out.stderr);
            return Err(format!(
                "yt-dlp fallo buscando videos: {}",
                truncate_chars(&stderr, 200)
            ));
        }

        let stdout = String::from_utf8_lossy(&search_out.stdout);
        let mut chosen: Option<(String, String)> = None;
        for line in stdout.lines() {
            let Ok(v) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let Some(id) = v.get("id").and_then(Value::as_str) else {
                continue;
            };
            let source_id = format!("yt:{id}");
            if store.is_source_seen(&source_id) {
                continue;
            }
            let title = v
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or(id)
                .to_string();

            // Strict relevance check BEFORE downloading anything
            if is_source_relevant(topic_id, &title, None).is_err() {
                store.mark_source_seen(
                    &source_id,
                    &format!("https://www.youtube.com/watch?v={id}"),
                    topic_id,
                    "filtered_out",
                );
                continue;
            }

            chosen = Some((id.to_string(), title));
            break;
        }

        let Some((video_id, video_title)) = chosen else {
            return Err(format!(
                "No se encontraron videos relevantes de Blender 4/5 para '{query}'."
            ));
        };

        let video_url = format!("https://www.youtube.com/watch?v={video_id}");
        let temp_dir = env::temp_dir().join(format!(
            "doto_yt_{}_{}",
            video_id,
            chrono::Utc::now().timestamp_millis()
        ));
        let _ = fs::create_dir_all(&temp_dir);

        // 2. Download subtitles + thumbnail ONLY (--skip-download!)
        let out_template = temp_dir.join("%(id)s.%(ext)s");
        let sub_status = ytdlp
            .build_command()
            .args([
                "--skip-download",
                "--write-sub",
                "--write-auto-sub",
                "--sub-lang",
                "en,es,en-US,es-419",
                "--sub-format",
                "vtt/srt/best",
                "--write-thumbnail",
                "--no-playlist",
                "--no-warnings",
                "-o",
                &out_template.to_string_lossy(),
                &video_url,
            ])
            .output();

        let mut transcript = String::new();
        let mut images = Vec::new();

        if let Ok(out) = sub_status {
            let _ = out.status;
            if let Ok(entries) = fs::read_dir(&temp_dir) {
                let mut paths: Vec<PathBuf> = entries.flatten().map(|e| e.path()).collect();
                paths.sort();

                for p in &paths {
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if (ext == "vtt" || ext == "srt") && transcript.is_empty() {
                        if let Ok(raw) = fs::read_to_string(p) {
                            transcript = clean_subtitles(&raw);
                        }
                    }
                }

                for p in &paths {
                    let ext = p
                        .extension()
                        .and_then(|s| s.to_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if matches!(ext.as_str(), "jpg" | "jpeg" | "png" | "webp") {
                        if let Ok(img) = image::open(p) {
                            if let Ok(frame) =
                                encode_image_to_frame(img, 896, "miniatura_video", None)
                            {
                                images.push(ImageInput::jpeg(
                                    frame.base64_jpeg,
                                    format!("miniatura_{video_id}"),
                                ));
                                break;
                            }
                        }
                    }
                }
            }
        }
        let _ = fs::remove_dir_all(&temp_dir);

        // Fetch up to 2 lightweight YouTube keyframes without downloading the video
        for frame_idx in [1u8, 2u8] {
            if images.len() >= 3 {
                break;
            }
            let kf_url = format!("https://i.ytimg.com/vi/{video_id}/{frame_idx}.jpg");
            if let Some(img_in) = self.download_technical_image(&kf_url, None) {
                images.push(img_in);
            }
        }

        if transcript.is_empty() && images.is_empty() {
            return Err(format!(
                "El video '{video_title}' ({video_id}) no tenia subtitulos ni fotogramas accesibles."
            ));
        }

        let body_text = if transcript.is_empty() {
            format!(
                "Video tutorial de Blender en YouTube: \"{video_title}\" ({video_url}). Sin subtitulos disponibles; analiza los fotogramas clave adjuntos."
            )
        } else {
            format!(
                "Video tutorial de Blender en YouTube: \"{video_title}\" ({video_url}).\nSubtitulos extraidos:\n{}",
                truncate_chars(&transcript, 4000)
            )
        };

        Ok(StudyMaterial {
            source_id: format!("yt:{video_id}"),
            url_or_path: video_url,
            title: video_title,
            kind: "video".to_string(),
            text: body_text,
            images,
        })
    }
}

fn sleep_interruptible(ms: u64, kill_switch: &KillSwitch) -> Result<(), String> {
    let mut rem = ms;
    while rem > 0 {
        kill_switch.check()?;
        let step = rem.min(100);
        std::thread::sleep(Duration::from_millis(step));
        rem -= step;
    }
    Ok(())
}

pub fn unwrap_ddg_redirect(href: &str) -> Option<String> {
    if href.starts_with("http://") || href.starts_with("https://") {
        if let Ok(parsed) = Url::parse(href) {
            if let Some((_, target)) = parsed.query_pairs().find(|(k, _)| k == "uddg") {
                return Some(target.into_owned());
            }
        }
        return Some(href.to_string());
    }
    if href.starts_with("//") {
        return unwrap_ddg_redirect(&format!("https:{href}"));
    }
    None
}

pub fn extract_html_content(html: &str, base_url: Option<&Url>) -> (String, String, Vec<String>) {
    let doc = Html::parse_document(html);

    let title = Selector::parse("title")
        .ok()
        .and_then(|sel| doc.select(&sel).next())
        .map(|el| el.text().collect::<Vec<_>>().join(" ").trim().to_string())
        .unwrap_or_default();

    let container_selectors = [
        "div[role='main']",
        "main",
        "article",
        "div.document",
        "body",
    ];

    let mut text_parts = Vec::new();
    let mut image_urls = Vec::new();
    let mut seen_imgs = HashSet::new();

    let block_sel = Selector::parse("h1, h2, h3, h4, p, li, dt, dd").ok();
    let img_sel = Selector::parse("img").ok();

    for csel_str in container_selectors {
        let Ok(csel) = Selector::parse(csel_str) else {
            continue;
        };
        if let Some(container) = doc.select(&csel).next() {
            if let Some(ref bsel) = block_sel {
                for el in container.select(bsel) {
                    let chunk: String = el
                        .text()
                        .collect::<Vec<_>>()
                        .join(" ")
                        .split_whitespace()
                        .collect::<Vec<_>>()
                        .join(" ");
                    if chunk.len() >= 18 {
                        text_parts.push(chunk);
                    }
                }
            }
            if let Some(ref isel) = img_sel {
                for img in container.select(isel) {
                    let src = img
                        .value()
                        .attr("src")
                        .or_else(|| img.value().attr("data-src"));
                    if let Some(raw_src) = src {
                        let lower = raw_src.to_ascii_lowercase();
                        if lower.starts_with("data:")
                            || lower.ends_with(".svg")
                            || lower.ends_with(".ico")
                            || lower.ends_with(".gif")
                            || lower.contains("logo")
                            || lower.contains("avatar")
                            || lower.contains("icon")
                        {
                            continue;
                        }
                        let resolved = match base_url {
                            Some(base) => base.join(raw_src).ok().map(|u| u.to_string()),
                            None if raw_src.starts_with("http") => Some(raw_src.to_string()),
                            None => None,
                        };
                        if let Some(u) = resolved {
                            if seen_imgs.insert(u.clone()) {
                                image_urls.push(u);
                            }
                        }
                    }
                }
            }
            if !text_parts.is_empty() {
                break;
            }
        }
    }

    (title, text_parts.join("\n"), image_urls)
}

/// Cleans `.vtt` or `.srt` subtitle files into deduplicated plain readable text.
pub fn clean_subtitles(raw: &str) -> String {
    let mut lines = Vec::new();
    let mut last_line = String::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("WEBVTT")
            || trimmed.starts_with("Kind:")
            || trimmed.starts_with("Language:")
            || trimmed.starts_with("NOTE")
            || trimmed.contains("-->")
            || trimmed.chars().all(|c| c.is_ascii_digit())
        {
            continue;
        }
        let stripped = strip_angle_tags(trimmed)
            .replace("&nbsp;", " ")
            .replace("&amp;", "&")
            .replace("&#39;", "'")
            .replace("&quot;", "\"");
        let normalized: String = stripped.split_whitespace().collect::<Vec<_>>().join(" ");
        if normalized.len() < 3 || normalized == last_line {
            continue;
        }
        last_line = normalized.clone();
        lines.push(normalized);
    }
    lines.join(" ")
}

fn strip_angle_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}

fn canonical_source_key(url: &str) -> String {
    url.trim().trim_end_matches('/').to_ascii_lowercase()
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if text.chars().count() <= max_chars {
        text.to_string()
    } else {
        text.chars().take(max_chars).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewrites_spanish_subtopics_to_short_english_blender_queries() {
        let q1 = rewrite_query_to_english("cabello_curvas", "perfil bevel y tilt para mechones");
        assert!(q1.starts_with("blender "));
        assert!(q1.split_whitespace().count() <= 5);
        assert!(q1.contains("hair") && q1.contains("bezier"));

        let q2 = rewrite_query_to_english("toon_shader_ui", "colorramp constante y contorno");
        assert!(q2.contains("blender") && q2.contains("shader") && q2.contains("colorramp"));
        assert!(q2.split_whitespace().count() <= 5);
    }

    #[test]
    fn youtube_relevance_filter_accepts_blender_4_5_and_rejects_junk() {
        assert!(is_source_relevant(
            "cabello_curvas",
            "Blender 5.0 Anime Hair Curves Bezier Bevel Tutorial",
            None
        )
        .is_ok());
        assert!(is_source_relevant(
            "toon_shader_ui",
            "Blender 4.3 Anime Toon Shader EEVEE ColorRamp Guide",
            None
        )
        .is_ok());

        for junk in [
            "If You Don't Learn D5 Render With This Video, I'll Give You Your Time Back",
            "Turn Your Photo into a 3D Statue - Full Nomad Sculpt Course in One Video",
            "05.1 Tutorial de modelado con Blender 2.7x. Biseles. Opciones",
            "Michael Levin x Joscha Bach: Collective Intelligence",
            "3. Bezier Curves | Pixar in a Box | Khan Academy",
            "What are animation curves? | Graph Editor in Blender",
            "Denoising in Blender 2.81 - Intel ML vs Cycles",
            "Import and Edit STL Files in Fusion 360",
            "Blender Tilt Shift Miniature Effect Camera Lens Tutorial",
            "Depth of Field and Aperture in Blender Camera",
        ] {
            assert!(
                is_source_relevant("cabello_curvas", junk, None).is_err(),
                "Expected junk source to be rejected: '{junk}'"
            );
        }
    }

    #[test]
    fn cleans_vtt_subtitles_and_deduplicates_rolling_lines() {
        let vtt = "WEBVTT\nKind: captions\n\n00:00:01.000 --> 00:00:03.000\n<c>Press Ctrl+R</c> to add an edge loop\n\n00:00:03.000 --> 00:00:05.000\nPress Ctrl+R to add an edge loop\nThen press E to extrude";
        let cleaned = clean_subtitles(vtt);
        assert_eq!(
            cleaned,
            "Press Ctrl+R to add an edge loop Then press E to extrude"
        );
    }

    #[test]
    fn extracts_html_text_and_resolves_technical_images() {
        let html = "<html><head><title>Blender Extrude</title></head><body><main><h1>Extrude Region</h1><p>Use E in Edit Mode to extrude selected vertices cleanly along normals.</p><img src=\"_images/extrude.png\"/><img src=\"logo.svg\"/></main></body></html>";
        let base = Url::parse("https://docs.blender.org/manual/en/latest/modeling/extrude.html").unwrap();
        let (title, text, imgs) = extract_html_content(html, Some(&base));
        assert_eq!(title, "Blender Extrude");
        assert!(text.contains("Edit Mode"));
        assert_eq!(
            imgs,
            vec!["https://docs.blender.org/manual/en/latest/modeling/_images/extrude.png"]
        );
    }

    #[test]
    fn regression_v364_query_normalizes_to_max_7_unique_tokens_and_uses_real_fallback_without_simulation() {
        // 1. Exact bloated/repeated query from logs/doto_v35.log -> <= 7 unique non-stopword tokens
        let q = normalize_and_trim_search_query(
            "anatomia 3d proporciones cuerpo anime estilizado blender",
            "proporciones y canon technical documentation proporciones",
            6,
        );
        let words: Vec<&str> = q.split_whitespace().collect();
        assert!(
            words.len() >= 4 && words.len() <= 7,
            "La query debe tener <= 7 tokens utiles, obtuvo {} ('{q}')",
            words.len()
        );
        let unique: HashSet<String> = words.iter().map(|w| w.to_ascii_lowercase()).collect();
        assert_eq!(
            unique.len(),
            words.len(),
            "No debe haber palabras duplicadas en '{q}'"
        );
        assert!(q.contains("blender"));
        assert!(q.contains("proporciones"));
        assert!(q.contains("canon"));
        assert!(!q.contains("documentation"));

        // 2. When DuckDuckGo fails with network timeout, fallback chain invokes Wikipedia API parser
        let ddg_fail = |_q: &str| -> Result<StudyMaterial, String> {
            Err("HTTP fallo (is_timeout=true is_connect=true status=None)".to_string())
        };
        let wiki_real_json_parser = |_q: &str| -> Result<StudyMaterial, String> {
            let api_json = r#"{"query":{"pages":{"12345":{"title":"Canon de proporciones humanas","extract":"El canon artistico de proporciones humanas establece la relacion entre la altura de la cabeza y el cuerpo completo (entre 6 y 8 cabezas segun estilo realista o anime estilizado) para escultura y modelado 3D."}}}}"#;
            parse_wikipedia_extract_json(api_json, "es")
                .ok_or_else(|| "extracto vacio".to_string())
        };
        let providers: [(&str, WebSourceProvider<'_>); 2] = [
            ("duckduckgo_html", &ddg_fail),
            ("wikipedia_api", &wiki_real_json_parser),
        ];
        let mat = discover_with_fallback_providers(&q, &providers)
            .expect("Debe caer al proveedor de respaldo real (Wikipedia API) ante fallo de DDG");
        assert_eq!(mat.kind, "wikipedia_api");
        assert!(mat.text.contains("proporciones humanas"));

        // 3. If ALL real providers fail -> MUST return Err (ZERO simulated/fabricated data!)
        let wiki_fail = |_q: &str| -> Result<StudyMaterial, String> {
            Err("HTTP 503 Service Unavailable".to_string())
        };
        let all_fail: [(&str, WebSourceProvider<'_>); 2] = [
            ("duckduckgo_html", &ddg_fail),
            ("wikipedia_api", &wiki_fail),
        ];
        let err = discover_with_fallback_providers(&q, &all_fail)
            .expect_err("Si todas las fuentes reales fallan, nunca debe inventar datos simulados");
        assert!(err.contains("is_timeout=true"));
        assert!(err.contains("503"));
    }

    #[test]
    fn regression_v365_web_response_99_bytes_below_120_continues_to_next_fallback_provider() {
        assert_eq!(MIN_WEB_CONTENT_BYTES, 120);

        // Provider 1 returns exactly 99 bytes (< MIN_WEB_CONTENT_BYTES = 120) -> MUST NOT stop fallback!
        let short_99_bytes = "A".repeat(99);
        assert_eq!(short_99_bytes.len(), 99);
        let provider_short = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "ddg:short".into(),
                url_or_path: "https://example.test/short".into(),
                title: "Short snippet".into(),
                kind: "duckduckgo_html".into(),
                text: short_99_bytes.clone(),
                images: vec![],
            })
        };

        // Provider 2 returns valid >= 120 bytes technical content -> MUST be reached and returned!
        let valid_text = "Blender proportional anatomy and edge loop topology rely on clean quad flow around cranial landmarks, brow ridges, jaw curves, and joint deformations for reliable rigging.";
        assert!(valid_text.len() >= MIN_WEB_CONTENT_BYTES);
        let provider_full = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "wiki:es:999".into(),
                url_or_path: "https://es.wikipedia.org/?curid=999".into(),
                title: "Proporciones y topologia".into(),
                kind: "wikipedia_api".into(),
                text: valid_text.to_string(),
                images: vec![],
            })
        };

        let providers: [(&str, WebSourceProvider<'_>); 2] = [
            ("short_99_provider", &provider_short),
            ("full_fallback_provider", &provider_full),
        ];

        let chosen = discover_with_fallback_providers("blender proporciones anatomia", &providers)
            .expect("Debe rechazar respuesta de 99 bytes (< 120) y pasar al siguiente proveedor");
        assert_eq!(chosen.kind, "wikipedia_api");
        assert!(chosen.text.len() >= MIN_WEB_CONTENT_BYTES);
    }

    #[test]
    fn regression_v366_irrelevant_212_byte_page_is_discarded_inside_fallback_and_advances_to_provider_2() {
        // Provider 1 returns a 212-byte irrelevant cookie/navigation boilerplate page (>= 120 bytes, 0 domain hits)
        let irrelevant_212 = "Accept all cookies to browse our weather forecast, kitchen recipes, soccer scores, travel deals, cinema tickets, sign in, privacy policy, terms of service, newsletter signup, contact us, sitemap, copyright notice";
        assert_eq!(irrelevant_212.len(), 212);
        let provider_irrelevant = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "ddg:irrelevant_212".into(),
                url_or_path: "https://example.test/cookies".into(),
                title: "Welcome Cookie Banner".into(),
                kind: "duckduckgo_html".into(),
                text: irrelevant_212.to_string(),
                images: vec![],
            })
        };

        // Provider 2 returns relevant content matching the requested topic/subtopic
        let relevant_text = "In Blender 3D character clothing modeling, a pleated skirt (falda plisada) is extracted from the hips_pelvis vertex group with clean boundary smoothing, Solidify thickness, and Subdivision Surface finishing.";
        let provider_relevant = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "wiki:blender_skirt".into(),
                url_or_path: "https://docs.blender.org/manual/en/latest/modeling/meshes/index.html".into(),
                title: "Blender Pleated Skirt Modeling".into(),
                kind: "official_docs".into(),
                text: relevant_text.to_string(),
                images: vec![],
            })
        };

        let providers: [(&str, WebSourceProvider<'_>); 2] = [
            ("irrelevant_212_provider", &provider_irrelevant),
            ("relevant_fallback_provider", &provider_relevant),
        ];

        let chosen = discover_with_fallback_providers_checked(
            "blender falda plisada",
            "falda en blender",
            "falda plisada",
            &providers,
        )
        .expect("Debe descartar la pagina irrelevante de 212 bytes y avanzar al proveedor 2");
        assert_eq!(chosen.kind, "official_docs");
        assert!(chosen.text.contains("falda plisada"));
    }

    #[test]
    fn regression_v366_irrelevant_page_with_matching_title_does_not_stop_fallback() {
        // Provider 1 has the EXACT searched keywords in `title` (and even an echoed title line),
        // while the actual page body is 100% irrelevant boilerplate -> MUST NOT stop fallback!
        let irrelevant_body = "Accept all cookies to browse our weather forecast, kitchen recipes, soccer scores, travel deals, cinema tickets, sign in, privacy policy, terms of service, newsletter signup, contact us, sitemap";
        let provider_title_bait = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "ddg:title_bait".into(),
                url_or_path: "https://example.test/title-bait".into(),
                title: "Historia de Europa".into(),
                kind: "duckduckgo_html".into(),
                text: irrelevant_body.to_string(),
                images: vec![],
            })
        };

        let provider_title_echo_bait = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "ddg:title_echo".into(),
                url_or_path: "https://example.test/title-echo".into(),
                title: "Historia de Europa".into(),
                kind: "duckduckgo_html".into(),
                text: format!("Historia de Europa\n{irrelevant_body}"),
                images: vec![],
            })
        };

        let relevant_body = "La historia de Europa abarca desde la antiguedad clasica grecorromana y la Edad Media feudal hasta el Renacimiento, la Ilustracion y la integracion europea contemporanea.";
        let provider_real = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "wiki:es:europa".into(),
                url_or_path: "https://es.wikipedia.org/wiki/Historia_de_Europa".into(),
                title: "Historia de Europa".into(),
                kind: "wikipedia_api".into(),
                text: relevant_body.to_string(),
                images: vec![],
            })
        };

        let providers: [(&str, WebSourceProvider<'_>); 3] = [
            ("title_bait_provider", &provider_title_bait),
            ("title_echo_provider", &provider_title_echo_bait),
            ("wikipedia_provider", &provider_real),
        ];

        let chosen = discover_with_fallback_providers_checked(
            "historia europa",
            "historia de Europa",
            "fundamentos de historia de Europa",
            &providers,
        )
        .expect("Debe descartar paginas irrelevantes aunque el titulo contenga la palabra buscada");
        assert_eq!(chosen.kind, "wikipedia_api");
        assert!(chosen.text.contains("antiguedad"));
    }

    #[test]
    fn regression_audit_title_plus_single_generic_word_smoothie_page_advances_fallback() {
        // Provider 1 has the exact searched title AND incidentally mentions "blender" once in a smoothie recipe
        let smoothie_body = "Use your kitchen blender to make strawberry smoothies, banana milkshakes, iced coffee, vegetable soups, and daily breakfast drinks at home with stainless steel blades.";
        let provider_smoothie = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "ddg:smoothie".into(),
                url_or_path: "https://example.test/smoothie".into(),
                title: "Falda en Blender".into(),
                kind: "duckduckgo_html".into(),
                text: smoothie_body.to_string(),
                images: vec![],
            })
        };

        let real_skirt_body = "In Blender 3D garment modeling, a pleated skirt (falda plisada) uses Shrinkwrap over the hips_pelvis mesh, clean boundary smoothing, and Solidify thickness.";
        let provider_real = |_q: &str| -> Result<StudyMaterial, String> {
            Ok(StudyMaterial {
                source_id: "docs:skirt".into(),
                url_or_path: "https://docs.blender.org/manual/modeling/garments".into(),
                title: "Blender Garments".into(),
                kind: "official_docs".into(),
                text: real_skirt_body.to_string(),
                images: vec![],
            })
        };

        let providers: [(&str, WebSourceProvider<'_>); 2] = [
            ("smoothie_bait", &provider_smoothie),
            ("real_docs", &provider_real),
        ];

        let chosen = discover_with_fallback_providers_checked(
            "blender falda plisada",
            "falda en Blender",
            "falda plisada",
            &providers,
        )
        .expect("Receta de licuadora con titulo coincidente debe descartarse y avanzar al proveedor 2");
        assert_eq!(chosen.kind, "official_docs");
        assert!(chosen.text.contains("falda plisada"));
    }
}

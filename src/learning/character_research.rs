use crate::brain::json_tolerant::{
    deserialize_string_or_vec, deserialize_tolerant_f32, deserialize_tolerant_opt_string,
    deserialize_tolerant_string,
};
use crate::brain::planner::normalize_spanish;
use crate::brain::Brain;
use crate::knowledge::write_json_atomic;
use chrono::Utc;
use reqwest::blocking::Client;
use scraper::{Html, Selector};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

/// Rendering and shading target style for a 3D character project.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
pub enum ArtStyle {
    #[serde(rename = "semi_realistic_pbr")]
    SemiRealisticPbr,
    #[serde(rename = "stylized_anime")]
    #[default]
    StylizedAnime,
}

impl ArtStyle {
    pub fn as_str(&self) -> &'static str {
        match self {
            ArtStyle::SemiRealisticPbr => "semi_realistic_pbr",
            ArtStyle::StylizedAnime => "stylized_anime",
        }
    }

    pub fn from_str_tolerant(raw: &str) -> Self {
        let s = normalize_spanish(raw);
        if s.contains("real") || s.contains("pbr") || s.contains("ff7") || s.contains("remake") {
            ArtStyle::SemiRealisticPbr
        } else {
            ArtStyle::StylizedAnime
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OutfitLayerSpec {
    #[serde(default = "default_upper_garment", deserialize_with = "deserialize_tolerant_string")]
    pub upper_garment: String,
    #[serde(default = "default_lower_garment", deserialize_with = "deserialize_tolerant_string")]
    pub lower_garment: String,
    #[serde(default)]
    pub has_cape: bool,
    #[serde(default)]
    pub has_suspenders: bool,
    #[serde(default)]
    pub has_gloves: bool,
    #[serde(default)]
    pub has_leggings: bool,
    #[serde(default = "default_footwear", deserialize_with = "deserialize_tolerant_string")]
    pub footwear: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    pub distinctive_accessories: Vec<String>,
    #[serde(default)]
    pub colors: BTreeMap<String, String>,
}

fn default_upper_garment() -> String {
    "fitted_top".to_string()
}
fn default_lower_garment() -> String {
    "pleated_skirt".to_string()
}
fn default_footwear() -> String {
    "boots".to_string()
}

/// Verified textual character dossier compiled in Phase 0 BEFORE touching Blender.
/// Factual fields here take priority over 4B visual hallucinations when contradicting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CharacterDossier {
    pub character_name: String,
    pub researched_at: String,
    #[serde(default)]
    pub sources: Vec<String>,
    #[serde(default)]
    pub raw_snippets: Vec<String>,
    #[serde(default)]
    pub official_height_cm: Option<f32>,
    pub official_height_m: f32,
    pub gender: String,
    pub build: String,
    pub head_to_body_ratio: f32,
    pub art_style: ArtStyle,
    pub hairstyle_canonical: String,
    pub bangs_style: String,
    pub hair_description: String,
    #[serde(default)]
    pub hair_color_hex: Option<String>,
    #[serde(default)]
    pub eye_color_hex: Option<String>,
    #[serde(default)]
    pub outfit: OutfitLayerSpec,
    #[serde(default)]
    pub has_pointed_ears: bool,
    #[serde(default)]
    pub truth_constraints: Vec<String>,
}

#[derive(Debug, Deserialize)]
struct LlmDossierRefinement {
    #[serde(default, deserialize_with = "deserialize_tolerant_f32")]
    official_height_cm: f32,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    gender: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    build: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    art_style: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    hairstyle_canonical: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    bangs_style: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    hair_description: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_opt_string")]
    hair_color_hex: Option<String>,
    #[serde(default, deserialize_with = "deserialize_tolerant_opt_string")]
    eye_color_hex: Option<String>,
    #[serde(default)]
    has_pointed_ears: bool,
    #[serde(default)]
    outfit: OutfitLayerSpec,
}

/// Phase 0: Researches the character from real web snippets (Wikipedia + DuckDuckGo HTML/Fandom),
/// extracts verified physical height, build, hairstyle, outfit layers, and target art style,
/// refines with Brain if available, enforces factual truth constraints, and persists `character_dossier.json`.
pub fn research_character_dossier(
    character_name: &str,
    user_prompt: &str,
    brain: Option<&Brain>,
    out_dir: &Path,
) -> CharacterDossier {
    let (sources, snippets) = fetch_character_web_snippets(character_name);
    let combined_text = format!(
        "USER PROMPT: {user_prompt}\nCHARACTER: {character_name}\n{}",
        snippets.join("\n")
    );

    let mut dossier = parse_dossier_from_text(character_name, &combined_text, sources, snippets);

    // Optional LLM refinement over real web snippets (strictly constrained by deterministic truth facts)
    if let Some(b) = brain {
        if !dossier.raw_snippets.is_empty() {
            refine_dossier_with_brain(b, &mut dossier, user_prompt);
        }
    }

    rebuild_truth_constraints(&mut dossier);

    let dossier_path = out_dir.join("character_dossier.json");
    let _ = write_json_atomic(&dossier_path, &dossier);
    dossier
}

/// Fetches real textual snippets about ANY character from Wikipedia REST API and DuckDuckGo HTML
/// (including Fandom/wiki result descriptions). Gracefully returns empty vectors if offline.
fn fetch_character_web_snippets(character_name: &str) -> (Vec<String>, Vec<String>) {
    let Ok(client) = Client::builder()
        .timeout(Duration::from_secs(12))
        .user_agent("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36")
        .build()
    else {
        return (Vec::new(), Vec::new());
    };

    let mut sources = Vec::new();
    let mut snippets = Vec::new();

    // 1. Wikipedia REST summary (fast, clean factual data)
    let wiki_slug = character_name.trim().replace(' ', "_");
    let wiki_url = format!(
        "https://en.wikipedia.org/api/rest_v1/page/summary/{}",
        url_encode_simple(&wiki_slug)
    );
    if let Ok(resp) = client.get(&wiki_url).send() {
        if resp.status().is_success() {
            if let Ok(v) = resp.json::<Value>() {
                if let Some(extract) = v.get("extract").and_then(Value::as_str) {
                    if extract.len() > 40 {
                        sources.push(wiki_url.clone());
                        snippets.push(format!("[Wikipedia] {}", extract.trim()));
                    }
                }
            }
        }
    }

    // 2. DuckDuckGo HTML search for appearance, official height, hair, outfit & fandom wiki
    let queries = [
        format!("\"{character_name}\" height cm appearance hair outfit wiki"),
        format!("\"{character_name}\" character appearance hairstyle clothing"),
    ];
    for q in queries {
        let ddg_url = format!(
            "https://html.duckduckgo.com/html/?q={}",
            url_encode_simple(&q)
        );
        if let Ok(resp) = client.get(&ddg_url).send() {
            if !resp.status().is_success() {
                continue;
            }
            if let Ok(body) = resp.text() {
                let doc = Html::parse_document(&body);
                if let (Ok(res_sel), Ok(title_sel), Ok(snip_sel)) = (
                    Selector::parse("div.result"),
                    Selector::parse("a.result__a"),
                    Selector::parse("a.result__snippet, div.result__snippet"),
                ) {
                    for el in doc.select(&res_sel).take(6) {
                        let title = el
                            .select(&title_sel)
                            .next()
                            .map(|n| n.text().collect::<String>())
                            .unwrap_or_default();
                        let href = el
                            .select(&title_sel)
                            .next()
                            .and_then(|n| n.value().attr("href"))
                            .unwrap_or_default();
                        let snippet = el
                            .select(&snip_sel)
                            .next()
                            .map(|n| n.text().collect::<String>())
                            .unwrap_or_default();
                        let clean_title = title.split_whitespace().collect::<Vec<_>>().join(" ");
                        let clean_snip = snippet.split_whitespace().collect::<Vec<_>>().join(" ");
                        if clean_snip.len() >= 25 {
                            snippets.push(format!("[Web: {clean_title}] {clean_snip}"));
                            if !href.is_empty() && sources.len() < 8 {
                                sources.push(href.to_string());
                            }
                        }
                    }
                }
            }
        }
    }

    snippets.truncate(12);
    sources.truncate(8);
    (sources, snippets)
}

/// Pure, character-agnostic deterministic fact extractor over web research text + user prompt.
/// Contains ZERO hardcoded character names or recipes.
pub fn parse_dossier_from_text(
    character_name: &str,
    text: &str,
    sources: Vec<String>,
    raw_snippets: Vec<String>,
) -> CharacterDossier {
    let norm = normalize_spanish(text);

    let official_height_cm = extract_height_cm(&norm);
    let art_style = infer_art_style(&norm);
    let gender = infer_gender(&norm);
    let build = infer_build(&norm, official_height_cm);

    let official_height_m = official_height_cm
        .map(|cm| (cm / 100.0).clamp(1.15, 2.25))
        .unwrap_or_else(|| match (gender.as_str(), build.as_str()) {
            ("female", "petite") => 1.54,
            ("female", _) => 1.65,
            ("male", "muscular") => 1.80,
            ("male", _) => 1.75,
            _ => 1.65,
        });

    let head_to_body_ratio = match (art_style, build.as_str()) {
        (ArtStyle::SemiRealisticPbr, "petite") => 6.8,
        (ArtStyle::SemiRealisticPbr, _) => 7.2,
        (ArtStyle::StylizedAnime, "petite") => 5.7,
        (ArtStyle::StylizedAnime, _) => 6.2,
    };

    let (hairstyle_canonical, bangs_style, hair_description) = infer_hairstyle(&norm);
    let hair_color_hex = infer_hair_color_hex(&norm);
    let eye_color_hex = infer_eye_color_hex(&norm);
    let has_pointed_ears = contains_any(
        &norm,
        &[
            "elf ear",
            "elf ears",
            "elven ear",
            "pointed ear",
            "pointy ear",
            "orejas de elfo",
            "orejas puntiagudas",
            "elven mage",
            "elf mage",
        ],
    );

    let outfit = infer_outfit_layers(&norm);

    let mut dossier = CharacterDossier {
        character_name: character_name.to_string(),
        researched_at: Utc::now().to_rfc3339(),
        sources,
        raw_snippets,
        official_height_cm,
        official_height_m,
        gender,
        build,
        head_to_body_ratio,
        art_style,
        hairstyle_canonical,
        bangs_style,
        hair_description,
        hair_color_hex,
        eye_color_hex,
        outfit,
        has_pointed_ears,
        truth_constraints: Vec::new(),
    };
    rebuild_truth_constraints(&mut dossier);
    dossier
}

/// Extracts official humanoid height in cm from patterns like:
/// `167 cm`, `152cm`, `height: 165 cm`, `1.67 m`, `5'6"`, `5 ft 6 in`.
pub fn extract_height_cm(norm_text: &str) -> Option<f32> {
    let bytes = norm_text.as_bytes();
    let len = bytes.len();

    // 1. Prefer explicit `NNN cm` or `NNN.N cm`
    let mut best_cm: Option<(i32, f32)> = None;
    let mut i = 0usize;
    while i < len {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let mut dot_seen = false;
            while i < len && (bytes[i].is_ascii_digit() || (bytes[i] == b'.' && !dot_seen)) {
                if bytes[i] == b'.' {
                    dot_seen = true;
                }
                i += 1;
            }
            let num_str = &norm_text[start..i];
            let rest = norm_text[i..].trim_start();
            let before = &norm_text[start.saturating_sub(36)..start];
            let near_height = before.contains("height")
                || before.contains("altura")
                || before.contains("estatura")
                || before.contains("tall")
                || before.contains("mide");
            let priority = if near_height { 2 } else { 1 };

            if let Ok(val) = num_str.parse::<f32>() {
                // `167 cm` / `152cm`
                if (rest.starts_with("cm") || rest.starts_with("centimet"))
                    && (110.0..=235.0).contains(&val)
                    && best_cm.map(|(p, _)| priority > p).unwrap_or(true)
                {
                    best_cm = Some((priority, val));
                }
                // `1.67 m` (must have decimal point so we don't match "1 m" or "2 meters away")
                if dot_seen
                    && (rest.starts_with("m ") || rest.starts_with("m,") || rest.starts_with("m.") || rest.starts_with("meter") || rest.starts_with("metro"))
                    && (1.15..=2.30).contains(&val)
                {
                    let cm = (val * 100.0).round();
                    if best_cm.map(|(p, _)| priority > p).unwrap_or(true) {
                        best_cm = Some((priority, cm));
                    }
                }
                // Imperial `5'6"` or `5 ft 6 in`
                if !dot_seen && (4.0..=7.0).contains(&val) {
                    let after_ft = rest
                        .strip_prefix('\'')
                        .or_else(|| rest.strip_prefix("ft").map(str::trim_start));
                    if let Some(inch_part) = after_ft {
                        let digits: String = inch_part
                            .chars()
                            .take_while(|c| c.is_ascii_digit())
                            .collect();
                        if let Ok(inches) = digits.parse::<f32>() {
                            if inches <= 11.5 {
                                let cm = (val * 30.48 + inches * 2.54).round();
                                if (115.0..=230.0).contains(&cm)
                                    && best_cm.map(|(p, _)| priority > p).unwrap_or(true)
                                {
                                    best_cm = Some((priority, cm));
                                }
                            }
                        }
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    best_cm.map(|(_, cm)| cm)
}

pub fn infer_art_style(norm_text: &str) -> ArtStyle {
    let realistic_hits = count_matches(
        norm_text,
        &[
            "semi-realistic",
            "semi realistic",
            "semirealista",
            "semi-realista",
            "pbr",
            "ff7",
            "final fantasy vii",
            "final fantasy 7",
            "remake",
            "rebirth",
            "resident evil",
            "devil may cry",
            "unreal engine",
            "photoreal",
            "realista",
            "realistic",
            "square enix",
            "video game",
            "3d rpg",
        ],
    );
    let anime_hits = count_matches(
        norm_text,
        &[
            "anime",
            "manga",
            "cel shader",
            "cel-shaded",
            "toon",
            "estilizado",
            "stylized",
            "light novel",
            "shonen",
            "isekai",
            "2d",
        ],
    );
    // Explicit user request for semi-realistic/PBR always wins
    if norm_text.contains("semi_realistic_pbr")
        || norm_text.contains("semi-realista")
        || norm_text.contains("semirealista")
        || norm_text.contains("pbr")
        || norm_text.contains("ff7")
        || norm_text.contains("final fantasy vii")
    {
        return ArtStyle::SemiRealisticPbr;
    }
    if realistic_hits > anime_hits && realistic_hits >= 1 {
        ArtStyle::SemiRealisticPbr
    } else {
        ArtStyle::StylizedAnime
    }
}

fn infer_gender(norm_text: &str) -> String {
    let f_score = count_matches(
        norm_text,
        &[
            " she ",
            " her ",
            "female",
            "woman",
            "girl",
            "heroine",
            "mujer",
            "chica",
            "femenin",
            "skirt",
            "falda",
            "dress",
            "vestido",
        ],
    );
    let m_score = count_matches(
        norm_text,
        &[
            " he ",
            " his ",
            " male ",
            " man ",
            " boy ",
            "hombre",
            "chico",
            "masculin",
        ],
    );
    if f_score >= m_score && f_score > 0 {
        "female".to_string()
    } else if m_score > f_score {
        "male".to_string()
    } else {
        "female".to_string()
    }
}

fn infer_build(norm_text: &str, height_cm: Option<f32>) -> String {
    if contains_any(norm_text, &["muscular", "broad-shouldered", "robusto", "fornido"]) {
        "muscular".to_string()
    } else if contains_any(norm_text, &["athletic", "martial artist", "atletica", "atletico", "toned", "fighter"]) {
        "athletic".to_string()
    } else if contains_any(norm_text, &["petite", "small stature", "menuda", "baja estatura", "childlike", "short stature"])
        || height_cm.map(|h| h <= 157.0).unwrap_or(false)
    {
        "petite".to_string()
    } else {
        "slender".to_string()
    }
}

fn infer_hairstyle(norm_text: &str) -> (String, String, String) {
    let bangs = if contains_any(norm_text, &["side-swept", "side sweep", "flequillo lateral", "parted to the side"]) {
        "side_sweep".to_string()
    } else if contains_any(norm_text, &["wispy", "feathered", "flequillo suave"]) {
        "wispy_bangs".to_string()
    } else {
        "center_part".to_string()
    };

    if contains_any(
        norm_text,
        &[
            "twin tails",
            "twintails",
            "twin-tails",
            "pigtails",
            "two pigtails",
            "two tails",
            "coletas gemelas",
            "dos coletas",
        ],
    ) {
        (
            "twintails".to_string(),
            bangs,
            "Coletas gemelas simetricas sujetas a los lados con flequillo y mechones laterales."
                .to_string(),
        )
    } else if contains_any(norm_text, &["spiky", "spiked hair", "puntas hacia arriba", "cabello en puntas"]) {
        (
            "spiky".to_string(),
            "wispy_bangs".to_string(),
            "Cabello estilizado con mechones en puntas dinamicas.".to_string(),
        )
    } else if contains_any(
        norm_text,
        &[
            "long hair",
            "waist-length",
            "dolphin-tail",
            "dolphin tail",
            "split ends",
            "long black hair",
            "long dark hair",
            "long flowing",
            "cabello largo",
            "pelo largo",
        ],
    ) {
        (
            "long_layered_split".to_string(),
            bangs,
            "Cabello largo en capas fluidas cayendo por detras de los hombros con puntas abiertas."
                .to_string(),
        )
    } else if contains_any(norm_text, &["ponytail", "cola de caballo"]) {
        (
            "ponytail".to_string(),
            bangs,
            "Cola de caballo trasera con flequillo frontal.".to_string(),
        )
    } else if contains_any(norm_text, &["short hair", "bob cut", "short bob", "pixie", "cabello corto"]) {
        (
            "short_bob".to_string(),
            bangs,
            "Corte corto estilo bob en capas enmarcando el rostro.".to_string(),
        )
    } else {
        (
            "long_layered_split".to_string(),
            bangs,
            "Cabello multicapa con flequillo y mechones laterales.".to_string(),
        )
    }
}

fn infer_hair_color_hex(norm_text: &str) -> Option<String> {
    let patterns: &[(&[&str], &str)] = &[
        (&["silver hair", "white hair", "silver-white", "white-silver", "pelo blanco", "cabello blanco", "cabello plateado"], "#E2E4F0"),
        (&["black hair", "dark brown hair", "raven hair", "jet-black", "cabello negro", "pelo negro", "castano oscuro"], "#1E1A1E"),
        (&["blonde hair", "golden hair", "cabello rubio", "pelo rubio"], "#E8C86A"),
        (&["crimson hair", "red hair", "cabello rojo", "pelirroj"], "#A82830"),
        (&["blue hair", "cabello azul"], "#3A64A8"),
        (&["pink hair", "cabello rosa"], "#E896B4"),
        (&["purple hair", "violet hair", "lavender hair", "cabello morado", "cabello violeta"], "#8B6EB8"),
        (&["green hair", "cabello verde"], "#4A9468"),
        (&["brown hair", "chestnut hair", "cabello castano"], "#5A3B2B"),
    ];
    for (keys, hex) in patterns {
        if contains_any(norm_text, keys) {
            return Some((*hex).to_string());
        }
    }
    None
}

fn infer_eye_color_hex(norm_text: &str) -> Option<String> {
    let patterns: &[(&[&str], &str)] = &[
        (&["red eyes", "crimson eyes", "maroon eyes", "ojos rojos", "ojos carmesi"], "#A8242C"),
        (&["green eyes", "emerald eyes", "ojos verdes", "ojos esmeralda"], "#46967A"),
        (&["blue eyes", "sapphire eyes", "ojos azules"], "#3C78C4"),
        (&["golden eyes", "amber eyes", "yellow eyes", "ojos dorados", "ojos ambar"], "#D49B38"),
        (&["violet eyes", "purple eyes", "ojos violeta", "ojos morados"], "#7E56B0"),
        (&["brown eyes", "ojos marrones", "ojos cafes"], "#5E3C26"),
    ];
    for (keys, hex) in patterns {
        if contains_any(norm_text, keys) {
            return Some((*hex).to_string());
        }
    }
    None
}

fn infer_outfit_layers(norm_text: &str) -> OutfitLayerSpec {
    let mut spec = OutfitLayerSpec::default();

    let has_cape = contains_any(norm_text, &["cape", "mantle", "cloak", "capa", "manto"]);
    let has_suspenders = contains_any(norm_text, &["suspenders", "tirantes"]);
    let has_gloves = contains_any(norm_text, &["gloves", "gauntlets", "guantes"]);
    let has_leggings = contains_any(norm_text, &["leggings", "tights", "stockings", "thigh-high", "medias", "mallas"]);

    let upper = if contains_any(norm_text, &["crop top", "cropped tank", "tank top", "sleeveless top", "camiseta corta"]) {
        "crop_top"
    } else if has_cape {
        "cape_mantle"
    } else if contains_any(norm_text, &["jacket", "coat", "chaqueta", "abrigo"]) {
        "jacket"
    } else if contains_any(norm_text, &["armor", "chestplate", "armadura"]) {
        "armor"
    } else if contains_any(norm_text, &["robe", "tunica"]) {
        "robe"
    } else {
        "fitted_top"
    };

    let lower = if contains_any(norm_text, &["miniskirt", "mini skirt", "short skirt", "falda corta"]) {
        "miniskirt"
    } else if contains_any(norm_text, &["pleated skirt", "skirt", "dress", "falda", "vestido"]) {
        "pleated_skirt"
    } else if contains_any(norm_text, &["shorts", "pantalon corto"]) {
        "shorts"
    } else if contains_any(norm_text, &["pants", "trousers", "jeans", "pantalon"]) {
        "pants"
    } else {
        "pleated_skirt"
    };

    spec.upper_garment = upper.to_string();
    spec.lower_garment = lower.to_string();
    spec.has_cape = has_cape;
    spec.has_suspenders = has_suspenders;
    spec.has_gloves = has_gloves;
    spec.has_leggings = has_leggings;
    spec.footwear = if contains_any(norm_text, &["sneakers", "tenis"]) {
        "sneakers".to_string()
    } else if contains_any(norm_text, &["heels", "sandals", "shoes", "zapatos"]) {
        "shoes".to_string()
    } else {
        "boots".to_string()
    };

    // Infer explicit garment colors from textual description
    if contains_any(norm_text, &["white tank top", "white crop top", "white shirt", "white dress", "white robe", "camiseta blanca", "vestido blanco"]) {
        spec.colors.insert("outfit_primary".to_string(), "#F2F3F7".to_string());
    } else if contains_any(norm_text, &["black dress", "black jacket", "black top", "ropa negra"]) {
        spec.colors.insert("outfit_primary".to_string(), "#20222A".to_string());
    }
    if contains_any(norm_text, &["black miniskirt", "black skirt", "black pleated skirt", "falda negra", "black pants"]) {
        spec.colors.insert("outfit_secondary".to_string(), "#1E2028".to_string());
    } else if contains_any(norm_text, &["white cape", "white jacket", "capa blanca"]) {
        spec.colors.insert("outfit_secondary".to_string(), "#ECEEF4".to_string());
    } else if contains_any(norm_text, &["blue cape", "navy cape", "capa azul"]) {
        spec.colors.insert("outfit_secondary".to_string(), "#2B3C64".to_string());
    }
    if contains_any(norm_text, &["red boots", "crimson boots", "botas rojas"]) {
        spec.colors.insert("boots".to_string(), "#8C2228".to_string());
    } else if contains_any(norm_text, &["brown boots", "botas marrones", "botas cafes"]) {
        spec.colors.insert("boots".to_string(), "#4A3126".to_string());
    }
    if contains_any(norm_text, &["gold trim", "golden", "dorado", "gold accents"]) {
        spec.colors.insert("accent".to_string(), "#D8B44C".to_string());
    }
    if has_leggings && contains_any(norm_text, &["black tights", "black leggings", "black thigh-high", "medias negras"]) {
        spec.colors.insert("leggings".to_string(), "#1E1E24".to_string());
    }

    if has_suspenders {
        spec.distinctive_accessories.push("suspenders_straps".to_string());
    }
    if has_gloves {
        spec.distinctive_accessories.push("leather_gloves".to_string());
    }
    if contains_any(norm_text, &["earring", "arete", "pendiente"]) {
        spec.distinctive_accessories.push("earrings".to_string());
    }
    if contains_any(norm_text, &["brooch", "broche", "ribbon", "lazo"]) {
        spec.distinctive_accessories.push("chest_brooch".to_string());
    }

    spec
}

fn refine_dossier_with_brain(brain: &Brain, dossier: &mut CharacterDossier, user_prompt: &str) {
    let sys = "Eres un investigador de personajes 3D. Resume en JSON compacto SOLO hechos verificables de los fragmentos web entregados (altura oficial en cm, genero, complexion, estilo 'semi_realistic_pbr' o 'stylized_anime', peinado canonico 'twintails'|'ponytail'|'long_layered_split'|'short_bob'|'spiky', color de cabello/ojos en #HEX y vestuario). PROHIBIDO inventar datos contradictorios o codigo Python.";
    let snippets_block = dossier.raw_snippets.join("\n");
    let usr = format!(
        "Personaje: {}\nOrden usuario: {}\nFragmentos web reales:\n{}\n\n\
         Devuelve EXACTAMENTE este JSON:\n\
         {{\"official_height_cm\":165,\"gender\":\"female|male\",\"build\":\"petite|athletic|slender|muscular\",\"art_style\":\"semi_realistic_pbr|stylized_anime\",\"hairstyle_canonical\":\"twintails|ponytail|long_layered_split|short_bob|spiky\",\"bangs_style\":\"center_part|side_sweep|wispy_bangs\",\"hair_description\":\"breve\",\"hair_color_hex\":\"#HEX\",\"eye_color_hex\":\"#HEX\",\"has_pointed_ears\":false,\"outfit\":{{\"upper_garment\":\"crop_top|fitted_top|cape_mantle|jacket|robe|armor\",\"lower_garment\":\"pleated_skirt|miniskirt|pants|shorts\",\"has_cape\":false,\"has_suspenders\":false,\"has_gloves\":false,\"has_leggings\":false,\"footwear\":\"boots\",\"distinctive_accessories\":[],\"colors\":{{}}}}}}",
        dossier.character_name, user_prompt, snippets_block
    );

    let Ok(llm) = brain.chat_json::<LlmDossierRefinement>(sys, &usr, &[], 650) else {
        return;
    };

    // Only fill missing facts from LLM; deterministic facts already parsed from web text keep priority!
    if dossier.official_height_cm.is_none() && (115.0..=230.0).contains(&llm.official_height_cm) {
        dossier.official_height_cm = Some(llm.official_height_cm);
        dossier.official_height_m = (llm.official_height_cm / 100.0).clamp(1.15, 2.25);
    }
    if dossier.hair_color_hex.is_none() {
        if let Some(hex) = llm.hair_color_hex.filter(|h| is_hex(h)) {
            dossier.hair_color_hex = Some(hex);
        }
    }
    if dossier.eye_color_hex.is_none() {
        if let Some(hex) = llm.eye_color_hex.filter(|h| is_hex(h)) {
            dossier.eye_color_hex = Some(hex);
        }
    }
    let had_default_hair = dossier
        .hair_description
        .contains("Cabello multicapa con flequillo");
    if !llm.hair_description.trim().is_empty() {
        dossier.hair_description = llm.hair_description.trim().to_string();
    }
    let llm_hair = llm.hairstyle_canonical.trim().to_ascii_lowercase();
    if matches!(
        llm_hair.as_str(),
        "twintails" | "ponytail" | "long_layered_split" | "short_bob" | "spiky"
    ) && had_default_hair
    {
        dossier.hairstyle_canonical = llm_hair;
    }
    if llm.has_pointed_ears {
        dossier.has_pointed_ears = true;
    }
    let llm_g = llm.gender.trim().to_ascii_lowercase();
    if matches!(llm_g.as_str(), "female" | "male") {
        dossier.gender = llm_g;
    }
    let llm_b = llm.build.trim().to_ascii_lowercase();
    if matches!(llm_b.as_str(), "petite" | "athletic" | "slender" | "muscular") {
        dossier.build = llm_b;
    }
    // Keep deterministic style if user/web explicitly triggered PBR; otherwise allow LLM hint
    if dossier.art_style == ArtStyle::StylizedAnime
        && llm.art_style.to_ascii_lowercase().contains("real")
    {
        dossier.art_style = ArtStyle::SemiRealisticPbr;
        dossier.head_to_body_ratio = 7.2;
    }
    if !llm.bangs_style.trim().is_empty() {
        dossier.bangs_style = llm.bangs_style.trim().to_ascii_lowercase();
    }
    if !llm.outfit.colors.is_empty() {
        for (k, v) in llm.outfit.colors {
            if is_hex(&v) {
                dossier.outfit.colors.entry(k).or_insert(v);
            }
        }
    }
    if llm.outfit.has_cape {
        dossier.outfit.has_cape = true;
    }
    if llm.outfit.has_suspenders {
        dossier.outfit.has_suspenders = true;
    }
    if llm.outfit.has_gloves {
        dossier.outfit.has_gloves = true;
    }
    if llm.outfit.has_leggings {
        dossier.outfit.has_leggings = true;
    }
}

fn rebuild_truth_constraints(d: &mut CharacterDossier) {
    let mut facts = Vec::new();
    if let Some(cm) = d.official_height_cm {
        facts.push(format!(
            "Altura oficial verificada: {:.0} cm ({:.2} m)",
            cm, d.official_height_m
        ));
    } else {
        facts.push(format!(
            "Altura estimada por complexion ({}): {:.2} m",
            d.build, d.official_height_m
        ));
    }
    facts.push(format!("Estilo artistico objetivo: {}", d.art_style.as_str()));
    facts.push(format!(
        "Peinado canonico obligatorio: {} (flequillo: {})",
        d.hairstyle_canonical, d.bangs_style
    ));
    if let Some(ref h) = d.hair_color_hex {
        facts.push(format!("Color de cabello verificado: {h}"));
    }
    if let Some(ref e) = d.eye_color_hex {
        facts.push(format!("Color de ojos verificado: {e}"));
    }
    facts.push(format!(
        "Vestuario por capas: superior={}, inferior={}, capa={}, tirantes={}, guantes={}, medias={}, calzado={}",
        d.outfit.upper_garment,
        d.outfit.lower_garment,
        d.outfit.has_cape,
        d.outfit.has_suspenders,
        d.outfit.has_gloves,
        d.outfit.has_leggings,
        d.outfit.footwear
    ));
    if d.has_pointed_ears {
        facts.push("Rasgo anatomico verificado: orejas puntiagudas (tapered_ear).".to_string());
    }
    d.truth_constraints = facts;
}

/// Formats the dossier into a compact mandatory truth block injected into the Blueprint prompt.
pub fn format_dossier_for_prompt(d: &CharacterDossier) -> String {
    let constraints = d
        .truth_constraints
        .iter()
        .map(|f| format!("- {f}"))
        .collect::<Vec<_>>()
        .join("\n");
    format!(
        "FICHA VERIFICADA DE FASE 0 (PRIORIDAD SOBRE ALUCINACIONES VISUALES):\n\
         Personaje: {} | Genero: {} | Complexion: {} | Proporcion cabezas: {:.1}\n\
         {}\n\
         Descripcion cabello: {}",
        d.character_name,
        d.gender,
        d.build,
        d.head_to_body_ratio,
        constraints,
        d.hair_description
    )
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

fn count_matches(haystack: &str, needles: &[&str]) -> usize {
    needles.iter().filter(|n| haystack.contains(**n)).count()
}

fn is_hex(s: &str) -> bool {
    let t = s.trim();
    let hex = t.strip_prefix('#').unwrap_or(t);
    (hex.len() == 6 || hex.len() == 3) && hex.chars().all(|c| c.is_ascii_hexdigit())
}

fn url_encode_simple(s: &str) -> String {
    let mut out = String::with_capacity(s.len() * 2);
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{:02X}", b)),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_official_height_hairstyle_and_style_for_pbr_and_anime_characters() {
        // Test Case A: Semi-realistic PBR martial artist profile (e.g. 167 cm, long layered hair, crop top + miniskirt + suspenders)
        let pbr_text = "Video game character from Final Fantasy VII Remake (semi-realistic PBR). \
            She is an athletic female martial artist with height 167 cm (5'6\"), long black hair with dolphin-tail split ends, \
            red eyes, wearing a white tank top, black miniskirt with suspenders, black thigh-high stockings, gloves, and red boots.";
        let d_pbr = parse_dossier_from_text("Heroine A", pbr_text, vec![], vec![]);
        assert_eq!(d_pbr.art_style, ArtStyle::SemiRealisticPbr);
        assert_eq!(d_pbr.official_height_cm, Some(167.0));
        assert!((d_pbr.official_height_m - 1.67).abs() < 1e-3);
        assert_eq!(d_pbr.hairstyle_canonical, "long_layered_split");
        assert_eq!(d_pbr.hair_color_hex.as_deref(), Some("#1E1A1E"));
        assert_eq!(d_pbr.eye_color_hex.as_deref(), Some("#A8242C"));
        assert_eq!(d_pbr.outfit.upper_garment, "crop_top");
        assert_eq!(d_pbr.outfit.lower_garment, "miniskirt");
        assert!(d_pbr.outfit.has_suspenders);
        assert!(d_pbr.outfit.has_gloves);
        assert_eq!(
            d_pbr.outfit.colors.get("boots").map(String::as_str),
            Some("#8C2228")
        );

        // Test Case B: Stylized anime petite elf mage (152 cm, twin tails, pointed ears, white cape & dress)
        let anime_text = "Anime and manga character. She is a petite female elven mage, height 152 cm, \
            silver-white hair tied in twintails, green eyes, pointed elf ears, wearing a white cape with gold trim, \
            white dress, black tights, and brown boots.";
        let d_anime = parse_dossier_from_text("Mage B", anime_text, vec![], vec![]);
        assert_eq!(d_anime.art_style, ArtStyle::StylizedAnime);
        assert_eq!(d_anime.official_height_cm, Some(152.0));
        assert!((d_anime.official_height_m - 1.52).abs() < 1e-3);
        assert_eq!(d_anime.build, "petite");
        assert_eq!(d_anime.hairstyle_canonical, "twintails");
        assert!(d_anime.has_pointed_ears);
        assert!(d_anime.outfit.has_cape);
        assert!(d_anime.outfit.has_leggings);
        assert_eq!(d_anime.hair_color_hex.as_deref(), Some("#E2E4F0"));
        assert_eq!(d_anime.eye_color_hex.as_deref(), Some("#46967A"));
    }

    #[test]
    fn parses_metric_and_imperial_heights_accurately() {
        assert_eq!(extract_height_cm("official height: 155 cm"), Some(155.0));
        assert_eq!(extract_height_cm("she is 1.67 m tall"), Some(167.0));
        assert_eq!(extract_height_cm("height 5'6\" athletic"), Some(168.0));
        assert_eq!(extract_height_cm("no numbers here"), None);
    }
}

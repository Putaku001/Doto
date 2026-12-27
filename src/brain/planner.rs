use crate::brain::json_tolerant::{
    deserialize_string_or_vec, deserialize_tolerant_string, deserialize_tolerant_struct_vec,
};
use crate::brain::Brain;
use crate::hands::shortcuts::BLENDER_53_CHEATSHEET;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SourceSelection {
    pub web: bool,
    pub articles: bool,
    pub videos: bool,
    pub images: bool,
    pub inbox: bool,
}

impl Default for SourceSelection {
    fn default() -> Self {
        Self {
            web: true,
            articles: true,
            videos: true,
            images: true,
            inbox: true,
        }
    }
}

impl SourceSelection {
    pub fn summary_es(&self) -> String {
        let mut parts = Vec::new();
        if self.web {
            parts.push("paginas web");
        }
        if self.articles {
            parts.push("articulos");
        }
        if self.videos {
            parts.push("videos");
        }
        if self.images {
            parts.push("imagenes");
        }
        if self.inbox {
            parts.push("study_inbox");
        }
        if parts.is_empty() {
            "ninguna".to_string()
        } else {
            parts.join(", ")
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CurriculumTopic {
    pub id: String,
    pub name: String,
    pub description: String,
    #[serde(default)]
    pub seed_subtopics: Vec<String>,
    #[serde(default)]
    pub seed_urls: Vec<String>,
    #[serde(default)]
    pub search_queries: Vec<String>,
    #[serde(default)]
    pub video_queries: Vec<String>,
    #[serde(default)]
    pub practice_goal: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Curriculum {
    #[serde(default = "default_version")]
    pub version: String,
    #[serde(default)]
    pub description: String,
    pub topics: Vec<CurriculumTopic>,
}

fn default_version() -> String {
    "1.0".to_string()
}

impl Curriculum {
    pub fn load_from_file(path: &Path) -> Result<Self, String> {
        let raw = fs::read_to_string(path)
            .map_err(|e| format!("No se pudo leer curriculo '{}': {e}", path.display()))?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("JSON invalido en '{}': {e}", path.display()))
    }

    pub fn load_or_default(path: &Path) -> Self {
        Self::load_from_file(path).unwrap_or_else(|_| Self::builtin_default())
    }

    pub fn builtin_default() -> Self {
        Self {
            version: "1.0".to_string(),
            description: "Curriculo base de Doto para Blender GUI".to_string(),
            topics: vec![
                CurriculumTopic {
                    id: "vertices".to_string(),
                    name: "Vertices y Topologia Base".to_string(),
                    description: "Seleccion, extrusion, merge, edicion proporcional, edge loops y poles.".to_string(),
                    seed_subtopics: vec![
                        "seleccion de vertices y aristas".to_string(),
                        "extrusion y bevel manual".to_string(),
                        "merge y edicion proporcional".to_string(),
                        "edge loops y poles".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/modeling/meshes/editing/mesh/extrude.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/modeling/meshes/tools/loop.html".to_string(),
                    ],
                    search_queries: vec!["blender edit mode vertices extrude edge loops poles tutorial".to_string()],
                    video_queries: vec!["blender edit mode vertices extrude loop cut tutorial".to_string()],
                    practice_goal: "Insertar un loop cut con Ctrl+R y extruir una cara en Edit Mode.".to_string(),
                },
                CurriculumTopic {
                    id: "topologia_facial".to_string(),
                    name: "Topologia Facial".to_string(),
                    description: "Edge loops de ojos, nariz, boca, mejillas y proporciones anime.".to_string(),
                    seed_subtopics: vec![
                        "edge loops de ojos y boca".to_string(),
                        "puente nasal y mejillas".to_string(),
                        "proporciones faciales anime".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/mirror.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/modeling/meshes/editing/mesh/knife_topology_tool.html".to_string(),
                    ],
                    search_queries: vec!["blender anime face topology loops".to_string()],
                    video_queries: vec!["blender anime face topology modeling".to_string()],
                    practice_goal: "Preparar malla simetrica y practicar cortes de topologia en Edit Mode.".to_string(),
                },
                CurriculumTopic {
                    id: "curvas_y_cabello".to_string(),
                    name: "Curvas y Cabello".to_string(),
                    description: "Bezier/Path, Bevel/Taper profile y mechones en cinta en viewport.".to_string(),
                    seed_subtopics: vec![
                        "curvas Bezier y Path".to_string(),
                        "Bevel y Taper profile".to_string(),
                        "mechones anime con Alt+S y Ctrl+T".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/modeling/curves/properties/geometry.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/modeling/curves/editing/curve.html".to_string(),
                    ],
                    search_queries: vec!["blender anime hair bezier curve".to_string()],
                    video_queries: vec!["blender stylized anime hair curves".to_string()],
                    practice_goal: "Anadir una curva Bezier con F3 Add Bezier y dar forma a un mechon en viewport.".to_string(),
                },
                CurriculumTopic {
                    id: "sculpt_y_anatomia".to_string(),
                    name: "Sculpt y Anatomia".to_string(),
                    description: "Brochas Grab, Clay Strips, Smooth, Crease y bloqueo anatomico.".to_string(),
                    seed_subtopics: vec![
                        "brocha Grab para silueta".to_string(),
                        "Clay Strips y Smooth".to_string(),
                        "Crease y Voxel Remesh".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/sculpt_paint/sculpting/index.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/sculpt_paint/sculpting/brushes/grab.html".to_string(),
                    ],
                    search_queries: vec!["blender sculpt mode grab clay anatomy".to_string()],
                    video_queries: vec!["blender sculpt character anatomy blockout".to_string()],
                    practice_goal: "Subdividir UV Sphere y deformar volumen en Sculpt Mode usando Grab.".to_string(),
                },
                CurriculumTopic {
                    id: "toon_shader_ui".to_string(),
                    name: "Toon Shader en UI".to_string(),
                    description: "Shader Editor manual, ColorRamp constante, normales editadas y Solidify inverted hull.".to_string(),
                    seed_subtopics: vec![
                        "Shader Editor y ColorRamp Constant".to_string(),
                        "normales editadas con Data Transfer".to_string(),
                        "Solidify inverted hull".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/render/shader_nodes/shader/principled.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/interface/controls/templates/color_ramp.html".to_string(),
                        "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/solidify.html".to_string(),
                    ],
                    search_queries: vec!["blender anime cel shader colorramp".to_string()],
                    video_queries: vec!["blender anime toon shader eevee".to_string()],
                    practice_goal: "Anadir UV Sphere, aplicar Shade Smooth con F3 y cambiar viewport a Material Preview.".to_string(),
                },
                CurriculumTopic {
                    id: "rigging_y_expresiones".to_string(),
                    name: "Rigging y Expresiones".to_string(),
                    description: "Armature manual, Weight Paint y Shape Keys desde el panel Data.".to_string(),
                    seed_subtopics: vec![
                        "Armature y extrusion de huesos".to_string(),
                        "Weight Paint en articulaciones".to_string(),
                        "Shape Keys para expresiones faciales".to_string(),
                    ],
                    seed_urls: vec![
                        "https://docs.blender.org/manual/en/latest/animation/shape_keys/introduction.html".to_string(),
                    ],
                    search_queries: vec!["blender manual rigging armature weight paint shape keys".to_string()],
                    video_queries: vec!["blender rigging armature weight paint shape keys tutorial".to_string()],
                    practice_goal: "Crear una Armature en viewport y extruir un hueso hijo en Edit Mode.".to_string(),
                },
            ],
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlannedTopic {
    pub id: String,
    pub name: String,
    pub description: String,
    pub subtopics: Vec<String>,
    pub search_queries: Vec<String>,
    pub video_queries: Vec<String>,
    pub seed_urls: Vec<String>,
    pub practice_goal: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FinalExamRequest {
    pub character_name: String,
    pub character_slug: String,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StudyPlan {
    pub goal: String,
    pub level: String,
    pub sources: SourceSelection,
    pub topics: Vec<PlannedTopic>,
    #[serde(default)]
    pub final_exam: Option<FinalExamRequest>,
}

/// Detects whether a natural-language directive requests sculpting/modeling a 3D character
/// (e.g. `"modela a frieren"`, `"crea a goku"`, `"modela a 2b"`, `"prueba final ... Frieren"`).
pub fn detect_final_exam_request(goal: &str) -> Option<FinalExamRequest> {
    let norm = normalize_spanish(goal);
    let has_exam_trigger = contains_any(
        &norm,
        &[
            "prueba final",
            "proyecto final",
            "examen final",
            "modela un personaje",
            "modela a ",
            "modelar a ",
            "crea un personaje",
            "crea a ",
            "crear a ",
            "esculpe a ",
        ],
    );
    if !has_exam_trigger {
        return None;
    }

    let character_name = extract_character_name(goal).unwrap_or_else(|| "Personaje 3D".to_string());
    let character_slug = slugify(&character_name);
    let slug = if character_slug.is_empty() {
        "personaje".to_string()
    } else {
        character_slug
    };

    Some(FinalExamRequest {
        character_name,
        character_slug: slug,
        prompt: goal.trim().to_string(),
    })
}

/// Checks if the user issued a direct sculpting command like `"modela a frieren"` or `"crea a 2b"`
/// (without an initial `"aprende ..."` prefix).
pub fn is_direct_sculpt_command(line: &str) -> bool {
    let norm = normalize_spanish(line.trim());
    norm.starts_with("modela ")
        || norm.starts_with("crea ")
        || norm.starts_with("esculpe ")
}

fn extract_character_name(goal: &str) -> Option<String> {
    let tokens: Vec<&str> = goal
        .split_whitespace()
        .map(|t| t.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\''))
        .filter(|t| !t.is_empty())
        .collect();

    let stop_words = [
        "blender", "3d", "completo", "completa", "en", "con", "usando", "solo", "la", "el", "los",
        "las", "un", "una", "y", "para", "evaluar", "tus", "limites", "fallos", "personaje",
        "modelo", "interfaz", "grafica", "paginas", "web", "videos", "articulos", "referencias",
        "visuales", "prueba", "final", "desde", "proyecto",
    ];

    // 1. Direct pattern: "modela a <name>" / "crea a <name>" / "de <Name>"
    for (i, tok) in tokens.iter().enumerate() {
        let lower = normalize_spanish(tok);
        if matches!(lower.as_str(), "a" | "de") {
            let prev = i
                .checked_sub(1)
                .and_then(|p| tokens.get(p))
                .map(|s| normalize_spanish(s))
                .unwrap_or_default();
            let strong_trigger = matches!(
                prev.as_str(),
                "modela" | "modelar" | "crea" | "crear" | "esculpe" | "personaje" | "3d" | "visuales" | "referencias"
            );
            if let Some(next) = tokens.get(i + 1) {
                let next_norm = normalize_spanish(next);
                let starts_upper = next.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
                if (strong_trigger || starts_upper) && !stop_words.contains(&next_norm.as_str()) {
                    let mut name = capitalize_token(next);
                    if let Some(next2) = tokens.get(i + 2) {
                        let n2_norm = normalize_spanish(next2);
                        let n2_upper = next2
                            .chars()
                            .next()
                            .map(|c| c.is_uppercase())
                            .unwrap_or(false);
                        if n2_upper && !stop_words.contains(&n2_norm.as_str()) {
                            name.push(' ');
                            name.push_str(next2);
                        }
                    }
                    return Some(name);
                }
            }
        }
    }
    None
}

fn capitalize_token(tok: &str) -> String {
    let mut chars = tok.chars();
    match chars.next() {
        Some(first) if first.is_alphabetic() => format!("{}{}", first.to_uppercase(), chars.as_str()),
        _ => tok.to_string(),
    }
}

#[derive(Debug, Deserialize)]
struct LlmPlanResponse {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    level: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_struct_vec")]
    topics: Vec<LlmPlannedTopic>,
}

#[derive(Debug, Deserialize)]
struct LlmPlannedTopic {
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    id: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    name: String,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    description: String,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    subtopics: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    search_queries: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_string_or_vec")]
    video_queries: Vec<String>,
    #[serde(default, deserialize_with = "deserialize_tolerant_string")]
    practice_goal: String,
}

/// Deterministic Spanish natural-language parser for requested sources and rigor level.
pub fn parse_goal_heuristics(goal: &str) -> (SourceSelection, String) {
    let norm = normalize_spanish(goal);

    let mentions_web = contains_any(
        &norm,
        &[
            "pagina web",
            "paginas web",
            "web",
            "internet",
            "documentacion",
            "docs",
            "manual",
            "foros",
        ],
    );
    let mentions_articles = contains_any(
        &norm,
        &["articulo", "articulos", "guia", "guias", "blog", "tutoriales"],
    );
    let mentions_videos = contains_any(&norm, &["video", "videos", "youtube", "yt"]);
    let mentions_images = contains_any(
        &norm,
        &["imagen", "imagenes", "diagrama", "diagramas", "referencia", "referencias", "fotos"],
    );
    let mentions_inbox = contains_any(&norm, &["inbox", "study_inbox", "carpeta local", "locales"]);

    let any_explicit =
        mentions_web || mentions_articles || mentions_videos || mentions_images || mentions_inbox;

    let sources = if any_explicit {
        SourceSelection {
            web: mentions_web || mentions_articles,
            articles: mentions_articles || mentions_web,
            videos: mentions_videos,
            // Web pages and articles also contain technical diagrams we analyze visually
            images: mentions_images || mentions_web || mentions_articles,
            inbox: mentions_inbox,
        }
    } else {
        SourceSelection::default()
    };

    let level = if contains_any(&norm, &["profesional", "produccion", "estudio", "maestro", "experto"]) {
        "profesional".to_string()
    } else if contains_any(&norm, &["avanzado", "complejo", "anime completo"]) {
        "avanzado".to_string()
    } else if contains_any(&norm, &["basico", "principiante", "desde cero", "fundamentos"]) {
        "principiante".to_string()
    } else {
        "intermedio-avanzado".to_string()
    };

    (sources, level)
}

/// Converts a free-form natural language instruction into a structured progressive StudyPlan.
/// Uses the multimodal Brain when available, with deterministic curriculum fallback and enrichment.
pub fn plan_from_goal(
    brain: Option<&Brain>,
    goal: &str,
    base_curriculum: &Curriculum,
) -> StudyPlan {
    let (sources, detected_level) = parse_goal_heuristics(goal);
    let final_exam = detect_final_exam_request(goal);

    let fallback_topics = select_relevant_curriculum_topics(goal, base_curriculum);

    let Some(brain) = brain else {
        return StudyPlan {
            goal: goal.trim().to_string(),
            level: detected_level,
            sources,
            topics: fallback_topics,
            final_exam,
        };
    };

    let base_summary: Vec<String> = base_curriculum
        .topics
        .iter()
        .map(|t| format!("- {} ({}): {}", t.id, t.name, t.description))
        .collect();

    let system_prompt = format!(
        "Eres el planificador curricular de Doto, un agente autonomo que aprende Blender 5.3 usando unicamente la interfaz grafica real (teclado, atajos, mouse) y vision del viewport. Responde SIEMPRE unicamente con JSON compacto valido.\n{BLENDER_53_CHEATSHEET}"
    );

    let user_prompt = format!(
        "Objetivo del usuario: \"{}\"\n\
         Nivel detectado: {}\n\
         Fuentes habilitadas: {}\n\
         Temas base de referencia:\n{}\n\n\
         Genera un temario progresivo BREVE y COMPACTO (sin espacios extra) de 4 a 6 temas ordenados de lo fundamental a lo avanzado usando SOLO la interfaz grafica de Blender.\n\
         Devuelve EXACTAMENTE este JSON compacto:\n\
         {{\"level\":\"profesional\",\"topics\":[{{\"id\":\"snake_case\",\"name\":\"Nombre corto\",\"description\":\"max 10 palabras\",\"subtopics\":[\"s1\",\"s2\",\"s3\"],\"search_queries\":[\"1 consulta corta Blender\"],\"video_queries\":[\"1 consulta corta YouTube Blender\"],\"practice_goal\":\"max 10 palabras en viewport\"}}]}}",
        goal.trim(),
        detected_level,
        sources.summary_es(),
        base_summary.join("\n")
    );

    match brain.chat_json::<LlmPlanResponse>(&system_prompt, &user_prompt, &[], 1600) {
        Ok(resp) if !resp.topics.is_empty() => {
            let mut merged_topics = Vec::new();
            let mut seen_ids = HashSet::new();

            for (idx, item) in resp.topics.into_iter().enumerate() {
                let raw_id = if item.id.trim().is_empty() {
                    slugify(&item.name)
                } else {
                    slugify(&item.id)
                };
                let id = if raw_id.is_empty() {
                    format!("tema_{}", idx + 1)
                } else {
                    raw_id
                };
                if !seen_ids.insert(id.clone()) {
                    continue;
                }

                // Match against base curriculum to inherit authoritative Blender docs seed URLs
                let matched_base = find_matching_base_topic(&id, &item.name, base_curriculum);

                let mut subtopics: Vec<String> = item
                    .subtopics
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if subtopics.is_empty() {
                    if let Some(base) = matched_base {
                        subtopics = base.seed_subtopics.clone();
                    } else {
                        subtopics = vec![
                            format!("fundamentos manuales de {}", item.name),
                            format!("flujo de trabajo y atajos de {}", item.name),
                            format!("validacion visual de {}", item.name),
                        ];
                    }
                }

                let mut search_queries: Vec<String> = item
                    .search_queries
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if search_queries.is_empty() {
                    search_queries.push(format!("blender {} manual workflow tutorial", item.name));
                }

                let mut video_queries: Vec<String> = item
                    .video_queries
                    .into_iter()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect();
                if video_queries.is_empty() {
                    video_queries.push(format!("blender {} tutorial", item.name));
                }

                let seed_urls = matched_base
                    .map(|b| b.seed_urls.clone())
                    .unwrap_or_else(|| {
                        vec![
                            "https://docs.blender.org/manual/en/latest/modeling/meshes/introduction.html"
                                .to_string(),
                        ]
                    });

                let practice_goal = if item.practice_goal.trim().is_empty() {
                    matched_base
                        .map(|b| b.practice_goal.clone())
                        .unwrap_or_else(|| {
                            format!(
                                "Ejecutar pasos manuales clave de {} en el viewport de Blender y validar visualmente.",
                                item.name
                            )
                        })
                } else {
                    item.practice_goal.trim().to_string()
                };

                merged_topics.push(PlannedTopic {
                    id,
                    name: if item.name.trim().is_empty() {
                        format!("Tema {}", idx + 1)
                    } else {
                        item.name.trim().to_string()
                    },
                    description: if item.description.trim().is_empty() {
                        format!("Dominio practico en Blender GUI de {}", goal.trim())
                    } else {
                        item.description.trim().to_string()
                    },
                    subtopics,
                    search_queries,
                    video_queries,
                    seed_urls,
                    practice_goal,
                });
            }

            if merged_topics.is_empty() {
                merged_topics = fallback_topics;
            }

            let level = if resp.level.trim().is_empty() {
                detected_level
            } else {
                resp.level.trim().to_string()
            };

            StudyPlan {
                goal: goal.trim().to_string(),
                level,
                sources,
                topics: merged_topics,
                final_exam,
            }
        }
        _ => StudyPlan {
            goal: goal.trim().to_string(),
            level: detected_level,
            sources,
            topics: fallback_topics,
            final_exam,
        },
    }
}

pub fn curriculum_to_plan(curriculum: &Curriculum, goal: &str) -> StudyPlan {
    StudyPlan {
        goal: goal.to_string(),
        level: "profesional".to_string(),
        sources: SourceSelection::default(),
        topics: curriculum.topics.iter().map(topic_to_planned).collect(),
        final_exam: detect_final_exam_request(goal),
    }
}

fn topic_to_planned(t: &CurriculumTopic) -> PlannedTopic {
    PlannedTopic {
        id: t.id.clone(),
        name: t.name.clone(),
        description: t.description.clone(),
        subtopics: t.seed_subtopics.clone(),
        search_queries: t.search_queries.clone(),
        video_queries: t.video_queries.clone(),
        seed_urls: t.seed_urls.clone(),
        practice_goal: t.practice_goal.clone(),
    }
}

fn select_relevant_curriculum_topics(goal: &str, curriculum: &Curriculum) -> Vec<PlannedTopic> {
    let norm = normalize_spanish(goal);

    // If user asks broadly for Blender / profesional / personajes / todo, include full progressive curriculum
    if contains_any(
        &norm,
        &[
            "blender profesional",
            "todo blender",
            "desde cero",
            "personaje",
            "personajes",
            "completo",
        ],
    ) {
        return curriculum.topics.iter().map(topic_to_planned).collect();
    }

    let mut matched = Vec::new();
    for topic in &curriculum.topics {
        let relevant = match topic.id.as_str() {
            "vertices" => contains_any(&norm, &["vertice", "malla", "mesh", "extrusion", "loop", "base", "modelar", "topologia"]),
            "topologia_facial" => contains_any(&norm, &["rostro", "rostros", "cara", "facial", "cabeza", "anime", "ojos", "boca", "topologia"]),
            "curvas_y_cabello" => contains_any(&norm, &["cabello", "pelo", "hair", "curva", "curvas", "bezier", "mechon"]),
            "sculpt_y_anatomia" => contains_any(&norm, &["sculpt", "esculp", "anatomia", "cuerpo", "brocha"]),
            "toon_shader_ui" => contains_any(&norm, &["shader", "toon", "cel", "material", "sombreado", "normales", "outline", "contorno"]),
            "rigging_y_expresiones" => contains_any(&norm, &["rig", "armature", "hueso", "peso", "weight", "expresion", "shape key"]),
            _ => false,
        };
        if relevant {
            matched.push(topic_to_planned(topic));
        }
    }

    if matched.is_empty() {
        curriculum.topics.iter().map(topic_to_planned).collect()
    } else {
        matched
    }
}

fn find_matching_base_topic<'a>(
    id: &str,
    name: &str,
    base: &'a Curriculum,
) -> Option<&'a CurriculumTopic> {
    let probe = normalize_spanish(&format!("{id} {name}"));
    for t in &base.topics {
        if t.id == id {
            return Some(t);
        }
    }
    for t in &base.topics {
        let hit = match t.id.as_str() {
            "vertices" => contains_any(&probe, &["vertice", "mesh", "malla", "edit", "loop", "topologia base", "fundamento"]),
            "topologia_facial" => contains_any(&probe, &["facial", "rostro", "cara", "cabeza", "ojos"]),
            "curvas_y_cabello" => contains_any(&probe, &["curva", "cabello", "pelo", "hair", "bezier"]),
            "sculpt_y_anatomia" => contains_any(&probe, &["sculpt", "esculp", "anatomia"]),
            "toon_shader_ui" => contains_any(&probe, &["shader", "toon", "material", "sombread", "lineart", "iluminacion"]),
            "rigging_y_expresiones" => contains_any(&probe, &["rig", "armature", "expresion", "shape", "weight", "animacion"]),
            _ => false,
        };
        if hit {
            return Some(t);
        }
    }
    None
}

pub fn normalize_spanish(input: &str) -> String {
    input
        .to_lowercase()
        .replace(['á', 'à', 'ä', 'â'], "a")
        .replace(['é', 'è', 'ë', 'ê'], "e")
        .replace(['í', 'ì', 'ï', 'î'], "i")
        .replace(['ó', 'ò', 'ö', 'ô'], "o")
        .replace(['ú', 'ù', 'ü', 'û'], "u")
        .replace('ñ', "n")
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|n| haystack.contains(n))
}

pub fn slugify(input: &str) -> String {
    let norm = normalize_spanish(input);
    let mut out = String::new();
    let mut prev_underscore = false;
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch);
            prev_underscore = false;
        } else if !prev_underscore && !out.is_empty() {
            out.push('_');
            prev_underscore = true;
        }
    }
    out.trim_matches('_').to_string()
}

/// Checks if a user CLI line is a natural-language learning directive.
pub fn is_natural_learning_goal(line: &str) -> bool {
    let norm = normalize_spanish(line.trim());
    norm.starts_with("aprende ")
        || norm.starts_with("estudia ")
        || norm.starts_with("investiga ")
        || norm.starts_with("domina ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_spanish_goal_sources_and_professional_level() {
        let (sources, level) = parse_goal_heuristics(
            "aprende blender profesional desde paginas web, videos y articulos",
        );
        assert_eq!(level, "profesional");
        assert!(sources.web);
        assert!(sources.articles);
        assert!(sources.videos);
        assert!(sources.images);
        assert!(!sources.inbox);

        let (default_sources, _) = parse_goal_heuristics("aprende blender desde cero");
        assert!(default_sources.web && default_sources.videos && default_sources.inbox);

        let (inbox_sources, _) = parse_goal_heuristics("estudia topologia desde inbox e imagenes");
        assert!(inbox_sources.inbox && inbox_sources.images && !inbox_sources.videos);
    }

    #[test]
    fn parses_videos_only_goal_without_web() {
        let (sources, _) = parse_goal_heuristics("estudia cabello anime solo desde videos");
        assert!(sources.videos);
        assert!(!sources.web);
        assert!(!sources.articles);
    }

    #[test]
    fn offline_planner_focuses_on_anime_faces_when_requested() {
        let curriculum = Curriculum::builtin_default();
        let plan = plan_from_goal(
            None,
            "aprende a modelar rostros anime desde videos y articulos",
            &curriculum,
        );
        assert!(plan.sources.videos);
        assert!(plan.sources.articles);
        assert!(plan.topics.iter().any(|t| t.id == "topologia_facial"));
        assert!(!plan.topics.iter().any(|t| t.id == "rigging_y_expresiones"));
    }

    #[test]
    fn detects_natural_language_learning_commands() {
        assert!(is_natural_learning_goal(
            "aprende blender profesional desde paginas web, videos y articulos"
        ));
        assert!(is_natural_learning_goal("estudia topologia facial"));
        assert!(is_natural_learning_goal("investiga toon shader en blender"));
        assert!(!is_natural_learning_goal("aprender"));
        assert!(!is_natural_learning_goal("estado"));
    }

    #[test]
    fn detects_frieren_final_exam_from_natural_language_prompt() {
        let prompt = "aprende blender profesional desde paginas web, videos y articulos, y como prueba final busca referencias visuales de Frieren y modela un personaje 3D de Frieren completo en Blender usando solo la interfaz grafica para evaluar tus limites y fallos";
        let exam = detect_final_exam_request(prompt).expect("Debe detectar prueba final");
        assert_eq!(exam.character_name, "Frieren");
        assert_eq!(exam.character_slug, "frieren");

        let curriculum = Curriculum::builtin_default();
        let plan = plan_from_goal(None, prompt, &curriculum);
        assert!(plan.final_exam.is_some());
        assert_eq!(plan.final_exam.unwrap().character_slug, "frieren");

        let goku = detect_final_exam_request("crea a goku").unwrap();
        assert_eq!(goku.character_name, "Goku");
        let two_b = detect_final_exam_request("modela a 2B").unwrap();
        assert_eq!(two_b.character_name, "2B");
        assert!(is_direct_sculpt_command("modela a frieren"));
        assert!(is_direct_sculpt_command("crea a goku"));

        assert!(detect_final_exam_request("aprende blender profesional desde videos").is_none());
    }
}

use crate::brain::planner::normalize_spanish;
use crate::brain::Brain;
use crate::eyes::{
    build_comparison_collage, build_head_zoom_collage, enforce_binary_verdict_invariant,
    BinaryVerdict, Eyes, PhaseBinaryCritique,
};
use crate::hands::bridge::{
    evaluate_production_readiness, find_floating_objects, BlenderBridge, BridgeToolCall,
};
use crate::hands::KillSwitch;
use crate::knowledge::KnowledgeStore;
use crate::learning::sources::ResearchFetcher;
use crate::v_art::error_memory::ArtErrorMemory;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::env;
use std::fs;
use std::io::{self, Write};
use std::path::PathBuf;
use std::time::Instant;

/// Minimum approval quality score required for a training module to be considered mastered.
pub const TRAINING_MASTERY_THRESHOLD: f32 = 0.70;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum TrainingModule {
    Anatomy,
    Face,
    Hair,
    Garments,
    Topology,
}

impl TrainingModule {
    pub fn as_str(&self) -> &'static str {
        match self {
            TrainingModule::Anatomy => "anatomy",
            TrainingModule::Face => "face",
            TrainingModule::Hair => "hair",
            TrainingModule::Garments => "garments",
            TrainingModule::Topology => "topology",
        }
    }

    pub fn knowledge_topic_id(&self) -> &'static str {
        match self {
            TrainingModule::Anatomy => "sculpt_y_anatomia",
            TrainingModule::Face => "topologia_facial",
            TrainingModule::Hair => "curvas_y_cabello",
            TrainingModule::Garments => "vertices",
            TrainingModule::Topology => "vertices",
        }
    }

    pub fn parse_modules(raw: &str) -> Result<Vec<Self>, String> {
        let norm = normalize_spanish(raw);
        let tok = norm.trim();
        if tok == "all" || tok == "todo" || tok == "completo" {
            return Ok(vec![
                TrainingModule::Anatomy,
                TrainingModule::Face,
                TrainingModule::Hair,
                TrainingModule::Garments,
                TrainingModule::Topology,
            ]);
        }
        let mut out = Vec::new();
        for part in tok.split([',', ' ']).filter(|s| !s.is_empty()) {
            let m = match part {
                "anatomy" | "anatomia" | "body" | "cuerpo" => TrainingModule::Anatomy,
                "face" | "rostro" | "cara" | "head" | "cabeza" => TrainingModule::Face,
                "hair" | "cabello" | "pelo" => TrainingModule::Hair,
                "garments" | "ropa" | "vestuario" | "cloth" | "tela" => TrainingModule::Garments,
                "topology" | "topologia" | "manifold" | "remesh" => TrainingModule::Topology,
                _ => {
                    return Err(format!(
                        "Modulo de entrenamiento desconocido '{}'. Modulos validos: anatomy, face, hair, garments, topology, all.",
                        part
                    ));
                }
            };
            if !out.contains(&m) {
                out.push(m);
            }
        }
        if out.is_empty() {
            return Err(
                "Uso: train art <anatomy|face|hair|garments|topology|all>".to_string(),
            );
        }
        Ok(out)
    }

    fn technical_research_spec(&self) -> (&'static str, &'static str, &'static str) {
        match self {
            TrainingModule::Anatomy => (
                "human anime body proportions shoulders hands feet",
                "https://docs.blender.org/manual/en/latest/sculpt_paint/sculpting/index.html",
                "blender character anatomy proportions sculpting",
            ),
            TrainingModule::Face => (
                "facial anatomy eye sockets eyelids nose lips",
                "https://docs.blender.org/manual/en/latest/modeling/meshes/editing/mesh/transform/proportional_edit.html",
                "blender facial anatomy topology eyes nose lips",
            ),
            TrainingModule::Hair => (
                "layered 3d hair curves ribbon taper natural roughness",
                "https://docs.blender.org/manual/en/latest/modeling/curves/properties/geometry.html",
                "blender layered hair curves bevel taper",
            ),
            TrainingModule::Garments => (
                "fitted 3d garments shrinkwrap solidify clean hems",
                "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/solidify.html",
                "blender fitted clothing shrinkwrap solidify clean edges",
            ),
            TrainingModule::Topology => (
                "clean manifold mesh voxel remesh normals edge loops",
                "https://docs.blender.org/manual/en/latest/modeling/modifiers/generate/remesh.html",
                "blender manifold topology voxel remesh normals",
            ),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingSessionReport {
    pub module: TrainingModule,
    pub passed_threshold: bool,
    pub rounds_run: usize,
    pub best_score: f32,
    pub floating_count: usize,
    pub non_manifold_edges: usize,
    pub total_triangles: usize,
    pub lessons_recorded: usize,
    pub elapsed_secs: f32,
    pub capture_path: Option<String>,
}

fn max_train_rounds() -> usize {
    env::var("DOTO_TRAIN_MAX_ROUNDS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map(|n| n.clamp(1, 5))
        .unwrap_or(3)
}

/// Runs an isolated progressive `V.Art` anatomical/technical training drill in Blender via IPC:
/// 1. Injects past lessons from `knowledge/art_error_memory.json`.
/// 2. Studies 1 real technical reference page (when online).
/// 3. Builds & refines the focused module drill in Blender with `SI / NO` evaluation up to threshold.
/// 4. Persists `verified_recipe` into `doto_knowledge.json` and any `NO -> SI / +0.15` fix into `art_error_memory.json`.
#[allow(clippy::too_many_arguments)]
pub fn run_art_training_module(
    module: TrainingModule,
    brain: Option<&Brain>,
    eyes: &Eyes,
    bridge: &BlenderBridge,
    kill_switch: &KillSwitch,
    store: &mut KnowledgeStore,
    error_mem: &mut ArtErrorMemory,
    fetcher: &ResearchFetcher,
    allow_web_study: bool,
) -> Result<TrainingSessionReport, String> {
    let started = Instant::now();
    let health = bridge.ping();
    if !health.online {
        return Err(format!(
            "Puente IPC no responde en {}. Abre Blender con --python bridge\\doto_bridge.py para entrenar V.Art.",
            bridge.endpoint()
        ));
    }

    let phase_key = format!("train_{}", module.as_str());
    let cap_dir = PathBuf::from("logs")
        .join("captures")
        .join(format!("train_{}", module.as_str()));
    let _ = fs::create_dir_all(&cap_dir);

    println!();
    println!("==================================================================");
    println!(
        "  DOTO V.Art.3.2.1 ENTRENAMIENTO AISLADO — Modulo: {}",
        module.as_str().to_uppercase()
    );
    println!("==================================================================");

    // 1. Load past verified error->fix memory for this module
    let past_lessons = error_mem.format_lessons_for_prompt(Some(&phase_key), None, 4);
    if !past_lessons.is_empty() {
        println!(
            "doto> [train:{}] cargadas {} leccion(es) previas desde art_error_memory.json",
            module.as_str(),
            error_mem.relevant_lessons(Some(&phase_key), None, 4).len()
        );
    }

    // 2. Study 1 real technical source before practicing
    let (subtopic, seed_url, query) = module.technical_research_spec();
    if allow_web_study && !kill_switch.is_triggered() {
        println!(
            "doto> [train:{}] estudiando referencia tecnica real: '{subtopic}'...",
            module.as_str()
        );
        if let Ok(mat) = fetcher.fetch_web_or_article(
            module.knowledge_topic_id(),
            &[seed_url.to_string()],
            &[query.to_string()],
            subtopic,
            false,
            store,
        ) {
            println!(
                "doto> [train:{}] fuente tecnica absorbida: {}",
                module.as_str(),
                mat.title
            );
        }
    }

    // 3. Progressive practice loop until SI >= TRAINING_MASTERY_THRESHOLD or max rounds
    let max_rounds = max_train_rounds();
    let mut drill_params = initial_drill_params(module);
    let mut best_score = 0.0f32;
    let mut passed_threshold = false;
    let mut rounds_run = 0usize;
    let mut lessons_recorded = 0usize;
    let mut last_capture: Option<String> = None;
    let mut last_floating = 0usize;
    let mut last_non_manifold = 0usize;
    let mut last_tris = 0usize;
    let mut prev_fail: Option<(Value, f32, String)> = None;

    for round in 1..=max_rounds {
        if kill_switch.is_triggered() {
            break;
        }
        rounds_run = round;
        bridge.reset_scene()?;
        bridge.setup_studio_presentation("semi_realistic_pbr")?;

        let calls = build_module_drill_calls(module, &drill_params);
        for c in &calls {
            bridge.execute_tool_call(c)?;
        }

        let state = bridge.get_scene_state()?;
        let floating = find_floating_objects(&state, 0.06);
        let readiness = evaluate_production_readiness(&state.technical_metrics, &floating, 1.67);
        last_floating = floating.len();
        last_non_manifold = readiness.non_manifold_edges_count;
        last_tris = readiness.total_triangles;

        let use_head_view = matches!(module, TrainingModule::Face | TrainingModule::Hair);
        let view_name = if use_head_view {
            "head_closeup"
        } else {
            "three_quarter"
        };
        let cap_path = cap_dir.join(format!("r{round}_{view_name}.jpg"));
        let cap_frame =
            bridge.capture_viewport_to_file(&cap_path, view_name, None, "MATERIAL", true, 512, 512)?;
        last_capture = Some(cap_path.display().to_string());

        let critique = if let Some(b) = brain.filter(|b| b.health().online) {
            let collage = if use_head_view {
                build_head_zoom_collage(None, &cap_frame, Some(cap_dir.join(format!("r{round}_collage.jpg"))))?
            } else {
                let front_p = cap_dir.join(format!("r{round}_front.jpg"));
                let front_f = bridge.capture_viewport_to_file(&front_p, "front", None, "MATERIAL", true, 512, 512)?;
                build_comparison_collage(None, &front_f, &cap_frame, Some(cap_dir.join(format!("r{round}_collage.jpg"))))?
            };
            let phase_num = match module {
                TrainingModule::Anatomy | TrainingModule::Face => 1,
                TrainingModule::Hair => 2,
                TrainingModule::Garments | TrainingModule::Topology => 3,
            };
            let context = format!(
                "{}\n{}",
                drill_params,
                if past_lessons.is_empty() { "" } else { &past_lessons }
            );
            eyes.evaluate_phase_collage(
                b,
                &format!("Entrenamiento {}", module.as_str()),
                phase_num,
                &format!("Practica aislada: {}", module.as_str()),
                &collage,
                &context,
                &floating,
            )
        } else {
            // Deterministic objective geometry & connectivity evaluation (used in offline/smoke mode)
            let ok_geo = floating.is_empty()
                && readiness.flipped_normals_count == 0
                && readiness.total_triangles > 2_000
                && readiness.height_error_cm <= 8.0;
            let score = if ok_geo { 0.78 } else { 0.42 };
            PhaseBinaryCritique {
                verdict: if ok_geo {
                    BinaryVerdict::Si
                } else {
                    BinaryVerdict::No
                },
                quality_score: enforce_binary_verdict_invariant(
                    if ok_geo {
                        BinaryVerdict::Si
                    } else {
                        BinaryVerdict::No
                    },
                    score,
                ),
                confidence: 0.90,
                reasoning: if ok_geo {
                    format!(
                        "Practica '{}' limpia: {} tris, 0 flotantes, 0 normales invertidas.",
                        module.as_str(),
                        readiness.total_triangles
                    )
                } else {
                    format!(
                        "Defecto geometrico en '{}': flotantes={}, normales_inv={}.",
                        module.as_str(),
                        floating.len(),
                        readiness.flipped_normals_count
                    )
                },
                param_adjustments: json!({}),
            }
        };

        if critique.quality_score > best_score {
            best_score = critique.quality_score;
        }

        // Record verified failure -> fix lesson into knowledge/art_error_memory.json!
        if let Some((before_p, before_score, symptom)) = prev_fail.take() {
            if let Ok(Some(_)) = error_mem.record_if_improved(
                &phase_key,
                "semi_realistic_pbr",
                &symptom,
                &before_p,
                &drill_params,
                BinaryVerdict::No,
                before_score,
                critique.verdict,
                critique.quality_score,
            ) {
                lessons_recorded += 1;
                println!(
                    "doto> [art_error_memory] correccion verificada guardada ({:.2} -> {:.2})",
                    before_score, critique.quality_score
                );
            }
        }

        println!(
            "doto> [train:{} ronda {round}/{max_rounds}] -> {} (calidad {:.2}) | {} tris | {} flotantes | {}",
            module.as_str(),
            if critique.verdict == BinaryVerdict::Si { "SI" } else { "NO" },
            critique.quality_score,
            last_tris,
            last_floating,
            critique.reasoning
        );
        let _ = io::stdout().flush();

        if critique.verdict == BinaryVerdict::Si && critique.quality_score >= TRAINING_MASTERY_THRESHOLD {
            passed_threshold = true;
            let _ = store.record_project_lesson(
                module.knowledge_topic_id(),
                &format!("train_{}", module.as_str()),
                &critique.reasoning,
                calls,
            );
            break;
        }

        // Prepare refined parameters for next round
        prev_fail = Some((
            drill_params.clone(),
            critique.quality_score,
            critique.reasoning.clone(),
        ));
        refine_drill_params(module, &mut drill_params, &critique.param_adjustments);
    }

    Ok(TrainingSessionReport {
        module,
        passed_threshold,
        rounds_run,
        best_score,
        floating_count: last_floating,
        non_manifold_edges: last_non_manifold,
        total_triangles: last_tris,
        lessons_recorded,
        elapsed_secs: started.elapsed().as_secs_f32(),
        capture_path: last_capture,
    })
}

fn initial_drill_params(module: TrainingModule) -> Value {
    match module {
        TrainingModule::Anatomy => json!({
            "total_height": 1.67,
            "head_to_body_ratio": 7.2,
            "shoulder_width": 1.56,
            "waist_ratio": 0.63,
            "hip_ratio": 0.98
        }),
        TrainingModule::Face => json!({
            "total_height": 1.67,
            "head_to_body_ratio": 7.2,
            "chin_sharpness": 0.34,
            "jaw_width": 0.94,
            "eye_color": "#4E8E7C"
        }),
        TrainingModule::Hair => json!({
            "main_style": "long_layered_split",
            "bangs_style": "center_part",
            "bangs_count": 11,
            "strand_count": 22,
            "length": 4.2,
            "volume": 1.0,
            "hair_roughness": 0.54
        }),
        TrainingModule::Garments => json!({
            "garment_type": "crop_top",
            "lower_type": "miniskirt",
            "flare": 0.54,
            "offset": 0.007,
            "thickness": 0.008
        }),
        TrainingModule::Topology => json!({
            "total_height": 1.67,
            "head_to_body_ratio": 7.2,
            "jaw_width": 0.92
        }),
    }
}

fn refine_drill_params(module: TrainingModule, params: &mut Value, adj: &Value) {
    if let (Some(dst), Some(src)) = (params.as_object_mut(), adj.as_object()) {
        for (k, v) in src {
            dst.insert(k.clone(), v.clone());
        }
        if src.is_empty() {
            match module {
                TrainingModule::Anatomy => {
                    dst.insert("waist_ratio".into(), json!(0.61));
                    dst.insert("shoulder_width".into(), json!(1.54));
                }
                TrainingModule::Face => {
                    dst.insert("jaw_width".into(), json!(0.96));
                    dst.insert("chin_sharpness".into(), json!(0.30));
                }
                TrainingModule::Hair => {
                    dst.insert("strand_count".into(), json!(24));
                    dst.insert("volume".into(), json!(1.08));
                }
                TrainingModule::Garments => {
                    dst.insert("flare".into(), json!(0.60));
                    dst.insert("thickness".into(), json!(0.009));
                }
                TrainingModule::Topology => {
                    dst.insert("jaw_width".into(), json!(0.94));
                }
            }
        }
    }
}

fn build_module_drill_calls(module: TrainingModule, p: &Value) -> Vec<BridgeToolCall> {
    let mut calls = vec![BridgeToolCall {
        method: "load_or_build_anatomical_base".into(),
        params: json!({
            "gender": "female",
            "style": "semi_realistic_pbr",
            "total_height": p.get("total_height").and_then(Value::as_f64).unwrap_or(1.67),
            "eye_color": p.get("eye_color").and_then(Value::as_str).unwrap_or("#4E8E7C"),
            "expression": "calm",
            "proportions": {
                "head_to_body_ratio": p.get("head_to_body_ratio").and_then(Value::as_f64).unwrap_or(7.2),
                "chin_sharpness": p.get("chin_sharpness").and_then(Value::as_f64).unwrap_or(0.34),
                "jaw_width": p.get("jaw_width").and_then(Value::as_f64).unwrap_or(0.94),
                "shoulder_width": p.get("shoulder_width").and_then(Value::as_f64).unwrap_or(1.56),
                "waist_ratio": p.get("waist_ratio").and_then(Value::as_f64).unwrap_or(0.63),
                "hip_ratio": p.get("hip_ratio").and_then(Value::as_f64).unwrap_or(0.98)
            }
        }),
    }];

    match module {
        TrainingModule::Hair => {
            calls.push(BridgeToolCall {
                method: "create_layered_hair".into(),
                params: json!({
                    "main_style": p.get("main_style").and_then(Value::as_str).unwrap_or("long_layered_split"),
                    "bangs_style": p.get("bangs_style").and_then(Value::as_str).unwrap_or("center_part"),
                    "bangs_count": p.get("bangs_count").and_then(Value::as_u64).unwrap_or(11),
                    "strand_count": p.get("strand_count").and_then(Value::as_u64).unwrap_or(22),
                    "length": p.get("length").and_then(Value::as_f64).unwrap_or(4.2),
                    "volume": p.get("volume").and_then(Value::as_f64).unwrap_or(1.0)
                }),
            });
        }
        TrainingModule::Garments => {
            calls.push(BridgeToolCall {
                method: "create_fitted_garment".into(),
                params: json!({
                    "name": "train_top",
                    "garment_type": p.get("garment_type").and_then(Value::as_str).unwrap_or("crop_top"),
                    "offset": p.get("offset").and_then(Value::as_f64).unwrap_or(0.007),
                    "thickness": p.get("thickness").and_then(Value::as_f64).unwrap_or(0.008),
                    "material_group": "outfit_primary"
                }),
            });
            calls.push(BridgeToolCall {
                method: "create_fitted_garment".into(),
                params: json!({
                    "name": "train_skirt",
                    "garment_type": p.get("lower_type").and_then(Value::as_str).unwrap_or("miniskirt"),
                    "flare": p.get("flare").and_then(Value::as_f64).unwrap_or(0.54),
                    "pleat_count": 16,
                    "material_group": "outfit_secondary"
                }),
            });
            calls.push(BridgeToolCall {
                method: "create_fitted_garment".into(),
                params: json!({
                    "name": "train_boots",
                    "garment_type": "boots",
                    "material_group": "boots"
                }),
            });
        }
        TrainingModule::Anatomy | TrainingModule::Face | TrainingModule::Topology => {}
    }

    calls.push(BridgeToolCall {
        method: "apply_style_materials".into(),
        params: json!({
            "style": "semi_realistic_pbr",
            "palette": {
                "skin": "#F0CCB9",
                "hair": "#241E22",
                "eyes": "#4E8E7C",
                "outfit_primary": "#EFF1F5",
                "outfit_secondary": "#20232C",
                "boots": "#6B2628"
            }
        }),
    });

    calls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_single_and_chained_art_training_modules() {
        assert_eq!(
            TrainingModule::parse_modules("anatomy").unwrap(),
            vec![TrainingModule::Anatomy]
        );
        assert_eq!(
            TrainingModule::parse_modules("face hair garments").unwrap(),
            vec![
                TrainingModule::Face,
                TrainingModule::Hair,
                TrainingModule::Garments
            ]
        );
        assert_eq!(TrainingModule::parse_modules("all").unwrap().len(), 5);
        assert!(TrainingModule::parse_modules("unknown_xyz").is_err());
    }
}

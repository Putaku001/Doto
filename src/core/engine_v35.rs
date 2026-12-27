//! **Doto Core v3.5.1 Unified Engine (`engine_v35.rs`)**
//!
//! Domain-agnostic autonomous learning & verification engine with **ZERO LLM dependency**:
//!   Strict 3-Step Boot Hydration (`hydrate_on_boot`) -> `hydrated = true`
//!   -> Real Live GPU Senses (`vision_gpu` + `audio_gpu`) / Real Sources (ZERO simulated fallbacks)
//!   -> Deterministic Rust Causal Mind (`CausalGraph`)
//!   -> Real Practice Verification (`ToolAdapter` / real sensory or environment checks only)
//!   -> In-place Live Console Dashboard (zero spam, logs -> `logs/doto_v35.log`)
//!   -> Guarded Multi-Node Google Drive Shard Sync (`shards/<DOTO_NODE_ID>.jsonl`).

use crate::cli::dashboard::{DashboardSnapshot, LiveDashboard};
use crate::core::bootstrap::{ensure_v35_runtime, inspect_runtime_dir, DEFAULT_RUNTIME_DIR};
use crate::core::cloud_drive::{DriveConfig, DriveSyncClient, SyncMode};
use crate::core::logger;
use crate::core::mind::causal_graph::{
    count_jsonl_records_on_disk, DEFAULT_CAUSAL_GRAPH_PATH,
};
use crate::core::mind::{
    decompose_topic_deterministically, normalize_key, CausalGraph, ConceptNode, MasteryTrend,
};
use crate::core::senses::gpu_profile::detect_gpu_profile;
use crate::core::senses::{LiveSenses, SensoryEvent};
use crate::core::{ToolAdapter, CORE_VERSION};
use crate::hands::KillSwitch;
use crate::learning::sources::ResearchFetcher;
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone)]
pub struct V35LearnOptions {
    pub max_cycles: usize,
    pub target_mastery_pct: f32,
    pub study_only: bool,
    pub sync_every_cycles: usize,
    pub primary_graph_path: PathBuf,
}

impl Default for V35LearnOptions {
    fn default() -> Self {
        Self {
            max_cycles: 8,
            target_mastery_pct: 85.0,
            study_only: false,
            sync_every_cycles: 3,
            primary_graph_path: PathBuf::from(DEFAULT_CAUSAL_GRAPH_PATH),
        }
    }
}

/// Honest 3-state empirical verification result for normal execution mode.
/// Only `Verified` may raise `mastery_score`; `NoEvidence` strictly adds `0.0` progress.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// Real objective verification succeeded via GPU senses, active `ToolAdapter`, or host probe.
    Verified { evidence: String },
    /// Real verification executed and failed / contradicted the hypothesis (penalizes mastery).
    Failed { evidence: String, correction: String },
    /// Source failed, returned empty, or produced no verifiable evidence -> progress increment = 0.
    NoEvidence { reason: String },
}

/// Runs the domain-agnostic Core v3.5.1 closed causal learning loop for ANY topic (`Art`, `Code`,
/// `Hardware`, `Anatomy`, etc.) with 0% LLM usage, strict hydration, and zero simulated fallbacks.
pub fn run_causal_learning_session(
    goal: &str,
    senses: &mut LiveSenses,
    graph: &mut CausalGraph,
    drive: &DriveSyncClient,
    adapter: Option<&dyn ToolAdapter>,
    kill_switch: &KillSwitch,
    opts: &V35LearnOptions,
) -> Result<(), String> {
    let (topic, subtopics) = decompose_topic_deterministically(goal);
    let node_id = drive.config.node_id.clone();

    logger::log_info(
        "engine_v35",
        &format!(
            "Iniciando sesion causal {CORE_VERSION} | tema='{}' | subtemas={:?} | nodo='{}'",
            topic, subtopics, node_id
        ),
    );

    // Strict Boot Hydration Gate: hydrate local + remote additively BEFORE any write/push
    let initial_sync = if !graph.is_hydrated() {
        drive.hydrate_on_boot(graph, &opts.primary_graph_path)?
    } else {
        drive.sync_bidirectional_with_primary(graph, Some(&opts.primary_graph_path))?
    };
    let mut drive_badge = format_drive_badge(&initial_sync.mode, &node_id);
    let gpu_badge = format!(
        "{} (<{}MB)",
        short_gpu_name(&senses.profile.gpu_name),
        senses.profile.vram_budget_mb
    );

    // Ensure every subtopic starts at honest 0% (`mastery_score = 0.0`) until genuinely verified
    for sub in &subtopics {
        let already = graph.nodes.values().any(|n| {
            normalize_key(&n.topic) == normalize_key(&topic)
                && normalize_key(&n.subtopic) == normalize_key(sub)
        });
        if !already {
            graph.upsert_concept(ConceptNode::new_hypothesis(
                &topic,
                sub,
                format!("estado_inicial::{sub}"),
                vec![format!("investigar y verificar {sub}")],
                format!("evidencia medible de dominio en {sub}"),
                "seed://causal_init",
                &node_id,
            ));
        }
    }

    let fetcher = ResearchFetcher::new().ok();
    let mut dashboard = LiveDashboard::new();
    let mut cycle = 0usize;

    let draw_now = |dash: &mut LiveDashboard,
                    g: &CausalGraph,
                    cyc: usize,
                    note: &str,
                    d_badge: &str| {
        let snap = DashboardSnapshot {
            progress: g.topic_progress(&topic),
            gpu_badge: gpu_badge.clone(),
            drive_badge: d_badge.to_string(),
            status_note: note.to_string(),
            active_cycle: cyc,
            concepts_total: g.len(),
        };
        dash.draw(&snap);
    };

    draw_now(
        &mut dashboard,
        graph,
        0,
        "observando fuentes reales y sentidos en vivo...",
        &drive_badge,
    );

    while cycle < opts.max_cycles {
        if kill_switch.is_triggered() {
            logger::log_warn("engine_v35", "Kill-switch activado; guardando shard y saliendo.");
            break;
        }

        let current_overall = graph.topic_mastery_pct(&topic);
        if cycle > 0 && current_overall >= opts.target_mastery_pct {
            draw_now(
                &mut dashboard,
                graph,
                cycle,
                "meta de dominio alcanzada",
                &drive_badge,
            );
            break;
        }

        cycle += 1;
        let subtopic = graph
            .select_next_concept_for_practice(&topic)
            .map(|c| c.subtopic.clone())
            .unwrap_or_else(|| subtopics[(cycle - 1) % subtopics.len()].clone());

        draw_now(
            &mut dashboard,
            graph,
            cycle,
            &format!("estudiando '{subtopic}' (fuentes reales + sentidos GPU)..."),
            &drive_badge,
        );

        // 1. Observe STRICTLY real signals (ZERO synthetic VTT, ZERO fake SensoryEvent fallbacks)
        let events = observe_real_subtopic_signals(&topic, &subtopic, fetcher.as_ref());
        let extracted = if events.is_empty() {
            Vec::new()
        } else {
            graph.extract_hypotheses_from_events(
                &topic,
                &subtopic,
                &format!("real://{topic}/{subtopic}"),
                &node_id,
                &events,
            )
        };
        logger::log_info(
            "engine_v35",
            &format!(
                "Ciclo {cycle}: subtema='{subtopic}' | {} eventos reales -> {} hipotesis",
                events.len(),
                extracted.len()
            ),
        );

        // 2. Practice & empirically measure outcome (ONLY real senses / ToolAdapter / host probe)
        let target_concept_id = extracted.first().cloned().or_else(|| {
            graph
                .select_next_concept_for_practice(&topic)
                .map(|c| c.id.clone())
        });

        if let Some(cid) = target_concept_id {
            draw_now(
                &mut dashboard,
                graph,
                cycle,
                &format!("verificando evidencia real de '{subtopic}'..."),
                &drive_badge,
            );

            let outcome = verify_causal_hypothesis_real(
                &topic,
                &subtopic,
                &events,
                adapter,
                opts.study_only,
            );

            match outcome {
                VerificationOutcome::Verified { evidence } => {
                    if let Ok(upd) = graph.record_practice_outcome(&cid, true, evidence.clone(), None)
                    {
                        logger::log_info(
                            "engine_v35",
                            &format!(
                                "Verificado '{subtopic}': {:.0}% -> {:.0}% ({}) | {evidence}",
                                upd.before_score * 100.0,
                                upd.after_score * 100.0,
                                upd.trend.symbol()
                            ),
                        );
                        draw_now(
                            &mut dashboard,
                            graph,
                            cycle,
                            &format!("verificado '{subtopic}' -> subida real"),
                            &drive_badge,
                        );
                    }
                }
                VerificationOutcome::Failed {
                    evidence,
                    correction,
                } => {
                    if let Ok(upd) = graph.record_practice_outcome(
                        &cid,
                        false,
                        evidence.clone(),
                        Some(&correction),
                    ) {
                        logger::log_warn(
                            "engine_v35",
                            &format!(
                                "Fallo real en '{subtopic}': {:.0}% -> {:.0}% ({}) | {evidence} | {correction}",
                                upd.before_score * 100.0,
                                upd.after_score * 100.0,
                                upd.trend.symbol()
                            ),
                        );
                        draw_now(
                            &mut dashboard,
                            graph,
                            cycle,
                            &format!("fallo en '{subtopic}' -> re-estudio causal"),
                            &drive_badge,
                        );
                    }
                }
                VerificationOutcome::NoEvidence { reason } => {
                    // STRICT v3.5.1 RULE: zero verified evidence => increment MUST remain 0.0!
                    logger::log_warn(
                        "engine_v35",
                        &format!(
                            "Sin evidencia verificable para '{subtopic}' (incremento = 0%): {reason}"
                        ),
                    );
                    draw_now(
                        &mut dashboard,
                        graph,
                        cycle,
                        &format!("sin evidencia verificable en '{subtopic}' (+0%)"),
                        &drive_badge,
                    );
                }
            }
        }

        // 3. Guarded periodic shard persist & Drive sync (only after hydration)
        if graph.is_hydrated()
            && (cycle.is_multiple_of(opts.sync_every_cycles.max(1)) || cycle == opts.max_cycles)
        {
            if let Ok(sync_res) =
                drive.sync_bidirectional_with_primary(graph, Some(&opts.primary_graph_path))
            {
                drive_badge = format_drive_badge(&sync_res.mode, &node_id);
                logger::log_info("cloud_drive", &sync_res.note);
            }
        }
    }

    // Final guarded persist (preserves prior disk/Drive state via No-Clobber Guard)
    if graph.is_hydrated() {
        if let Ok(sync_res) =
            drive.sync_bidirectional_with_primary(graph, Some(&opts.primary_graph_path))
        {
            drive_badge = format_drive_badge(&sync_res.mode, &node_id);
            draw_now(
                &mut dashboard,
                graph,
                cycle,
                &format!("sesion completada | {}", sync_res.note),
                &drive_badge,
            );
        }
    }
    dashboard.finish();
    Ok(())
}

/// Real v3.5.1 end-to-end smoke test (`--smoke-v35`):
/// All synthetic frames & simulated mastery transitions are strictly confined to this function.
/// Uses an isolated temporary shard workspace so running `--smoke-v35` NEVER pollutes or
/// overwrites real `knowledge/` or remote Drive shards.
pub fn run_v35_smoke_test() -> Result<(), String> {
    println!("============================================================");
    println!("  DOTO {CORE_VERSION} SMOKE TEST (0% LLM | GPU Senses | Causal)");
    println!("============================================================");

    // 1. Auto-bootstrap runtime/
    println!("[1/5] Verificando / descargando runtime v3.5 (ensure_v35_runtime)...");
    let report = ensure_v35_runtime()?;
    println!(
        "      Runtime listo: {}/{} activos (descargados ahora: {}, fallidos: {})",
        report.ready_count,
        crate::core::bootstrap::V35_RUNTIME_SPECS.len(),
        report.downloaded_count,
        report.failed_assets.len()
    );
    for (id, err) in &report.failed_assets {
        println!("      [AVISO] {id}: {err}");
    }
    let insp = inspect_runtime_dir(Path::new(DEFAULT_RUNTIME_DIR), true);
    logger::log_info(
        "smoke_v35",
        &format!(
            "Runtime inspection: present={} missing={}",
            insp.present.len(),
            insp.missing.len()
        ),
    );

    // 2. GPU Profile + Live ONNX Senses (synthetic frame pair isolated strictly to --smoke-v35)
    println!("[2/5] Perfilando GPU y cargando Sentidos en Vivo (ONNX DirectML/CUDA)...");
    let mut senses = LiveSenses::initialize(DEFAULT_RUNTIME_DIR);
    println!("      GPU   : {}", senses.profile.summary_line());
    println!(
        "      ONNX  : vision_embed={} | ocr={} | whisper_asr={}",
        senses.vision.has_onnx_vision(),
        senses.vision.has_onnx_ocr(),
        senses.audio.is_onnx_ready()
    );

    let frame_a = RgbImage::from_pixel(320, 180, Rgb([28, 30, 38]));
    let mut frame_b = frame_a.clone();
    for y in 40..140 {
        for x in 90..230 {
            frame_b.put_pixel(x, y, Rgb([220, 165, 65]));
        }
    }
    let measured = senses.measure_frame_pair(&frame_a, &frame_b, &["Ctrl+R".to_string()]);
    println!(
        "      Senses: visual_diff={:.2}% | action={:?} | conf={:.2} (0 archivos .jpg en disco)",
        measured.visual_diff * 100.0,
        measured.detected_action,
        measured.confidence
    );
    if measured.visual_diff < 0.05 {
        return Err(format!(
            "Smoke v3.5: detector visual no detecto cambio real ({:.3})",
            measured.visual_diff
        ));
    }

    // 3. Synthetic Causal Mind + Live Animated Dashboard Demo (strictly inside --smoke-v35!)
    println!("[3/5] Demostracion en vivo de Mente Causal + Dashboard (aislada a --smoke-v35):");
    println!();
    let real_drive = DriveSyncClient::from_default_env()?;
    let node_id = real_drive.config.node_id.clone();

    let mut graph = CausalGraph::new();
    graph.mark_hydrated();

    let cpu_id = graph.upsert_concept(ConceptNode::new_hypothesis(
        "hardware de pc",
        "procesador",
        "arquitectura_ipc_cache",
        vec!["medir latencia L3 e IPC".into()],
        "validar rendimiento monohilo y multihilo",
        "smoke://hardware/cpu",
        &node_id,
    ));
    let gpu_id = graph.upsert_concept(ConceptNode::new_hypothesis(
        "hardware de pc",
        "gpu",
        "presupuesto_vram_directml",
        vec!["medir VRAM <= 1800 MB en RTX 3050".into()],
        "inferencia estable sin OOM",
        "smoke://hardware/gpu",
        &node_id,
    ));

    let gpu_badge = format!(
        "{} (<{}MB)",
        short_gpu_name(&senses.profile.gpu_name),
        senses.profile.vram_budget_mb
    );
    let drive_badge = format!("Shard: {}.jsonl", node_id);
    let mut dash = LiveDashboard::new();

    // Frame 1: Honest 0% baseline before verification
    dash.draw(&DashboardSnapshot {
        progress: graph.topic_progress("hardware de pc"),
        gpu_badge: gpu_badge.clone(),
        drive_badge: drive_badge.clone(),
        status_note: "baseline 0% antes de verificacion...".to_string(),
        active_cycle: 1,
        concepts_total: graph.len(),
    });
    thread::sleep(Duration::from_millis(240));

    // Frame 2: GPU succeeds twice (↑), CPU succeeds once (↑)
    let _ = graph.record_practice_outcome(&gpu_id, true, "DirectML activo < 2 GB VRAM", None);
    let _ = graph.record_practice_outcome(&gpu_id, true, "pipeline vision+audio estable", None);
    let _ = graph.record_practice_outcome(&cpu_id, true, "nucleos fisicos detectados", None);
    dash.draw(&DashboardSnapshot {
        progress: graph.topic_progress("hardware de pc"),
        gpu_badge: gpu_badge.clone(),
        drive_badge: drive_badge.clone(),
        status_note: "gpu validada ↑ | probando hipotesis procesador...".to_string(),
        active_cycle: 2,
        concepts_total: graph.len(),
    });
    thread::sleep(Duration::from_millis(240));

    // Frame 3: CPU fails verification -> drops visibly (↓) and global average recalculates
    let cpu_fail = graph.record_practice_outcome(
        &cpu_id,
        false,
        "desajuste SMT vs nucleos fisicos",
        Some("re-estudiar hilos logicos y cache L3"),
    )?;
    if cpu_fail.trend != MasteryTrend::Down {
        return Err("Smoke v3.5: fallo de practica no redujo mastery_score".to_string());
    }
    dash.draw(&DashboardSnapshot {
        progress: graph.topic_progress("hardware de pc"),
        gpu_badge: gpu_badge.clone(),
        drive_badge: drive_badge.clone(),
        status_note: "procesador bajo ↓ -> re-estudio focalizado | gpu ↑".to_string(),
        active_cycle: 3,
        concepts_total: graph.len(),
    });
    thread::sleep(Duration::from_millis(240));
    dash.finish();

    // 4. Isolated atomic shard write + .bak + No-Clobber Guard + non-destructive Drive status check
    println!("[4/5] Verificando escritura atomica (.tmp + .bak), No-Clobber Guard y Drive...");
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let smoke_dir = std::env::temp_dir().join(format!("doto_smoke_v351_{nanos}"));
    let smoke_shards = smoke_dir.join("shards");
    let smoke_primary = smoke_dir.join("causal_graph.jsonl");
    let smoke_cfg = DriveConfig {
        client_id: String::new(),
        client_secret: String::new(),
        folder_id: String::new(),
        node_id: node_id.clone(),
        token_path: smoke_dir.join("drive_token.json"),
        local_shards_dir: smoke_shards.clone(),
    };
    let smoke_drive = DriveSyncClient::new(smoke_cfg)?;
    let smoke_sync = smoke_drive.sync_bidirectional_with_primary(&mut graph, Some(&smoke_primary))?;

    // Verify No-Clobber Guard refuses overwriting populated shard with empty graph
    let empty_graph = CausalGraph::new();
    let clobber_blocked = empty_graph
        .save_jsonl_atomic(&smoke_sync.local_shard_path, Some(&node_id))
        .is_err();
    if !clobber_blocked || count_jsonl_records_on_disk(&smoke_sync.local_shard_path) != 2 {
        let _ = fs::remove_dir_all(&smoke_dir);
        return Err("Smoke v3.5.1: fallo verificacion de No-Clobber Guard".to_string());
    }

    // Verify strict boot hydration preserves existing nodes on restart
    let mut rebooted = CausalGraph::new();
    let _ = smoke_drive.hydrate_on_boot(&mut rebooted, &smoke_primary)?;
    if !rebooted.is_hydrated() || rebooted.len() != 2 {
        let _ = fs::remove_dir_all(&smoke_dir);
        return Err("Smoke v3.5.1: fallo hidratacion segura al reiniciar".to_string());
    }
    let _ = fs::remove_dir_all(&smoke_dir);

    // Non-destructive read-only Drive status check against real `.env` (never uploads smoke data!)
    let mut real_check_graph = CausalGraph::new();
    let real_boot = real_drive.hydrate_on_boot(&mut real_check_graph, Path::new(DEFAULT_CAUSAL_GRAPH_PATH))?;
    println!(
        "      Guard : No-Clobber OK | Boot Hydration OK (2/2 preservados en reinicio aislado)"
    );
    println!(
        "      Drive : nodo='{}' | modo={:?} | {} (nodos reales preservados: {})",
        real_boot.node_id,
        real_boot.mode,
        real_boot.note,
        real_check_graph.len()
    );

    // 5. Final summary
    let prog = graph.topic_progress("hardware de pc");
    println!(
        "[5/5] SMOKE {CORE_VERSION} OK | tema='{}' ({:.1}%) | nodos demo={} | 0 LLMs | logs -> logs/doto_v35.log",
        prog.topic,
        prog.overall_pct,
        graph.len()
    );
    Ok(())
}

/// Strictly real observation collector for normal execution mode.
/// NEVER fabricates synthetic captions, NEVER invents fake `visual_diff`, and NEVER creates
/// placeholder fallback events when sources fail or return empty.
pub fn observe_real_subtopic_signals(
    topic: &str,
    subtopic: &str,
    fetcher: Option<&ResearchFetcher>,
) -> Vec<SensoryEvent> {
    let mut events = Vec::new();

    let Some(f) = fetcher else {
        logger::log_warn(
            "engine_v35",
            &format!("ResearchFetcher no disponible para '{topic}/{subtopic}' -> 0 eventos reales"),
        );
        return events;
    };

    let query = format!("{topic} {subtopic} technical documentation");
    match f.discover_general_page(&query) {
        Ok(mat) => {
            let tokens = extract_top_technical_terms(&mat.text, 6);
            let relevant_hits = count_domain_term_overlap(&mat.text, topic, subtopic);
            if mat.text.len() >= 200 && tokens.len() >= 2 && relevant_hits >= 1 {
                events.push(SensoryEvent {
                    timestamp_ms: 0,
                    // Honest visual_diff = 0.0 because a text web fetch is NOT a visual frame delta
                    visual_diff: 0.0,
                    silhouette_bbox: None,
                    motion_vector: [0.0, 0.0],
                    ocr_tokens: tokens,
                    detected_action: Some(format!("web_source:{}", mat.url_or_path)),
                    audio_phrase: Some(mat.text.chars().take(160).collect::<String>()),
                    // Honest unverified source confidence (requires real sensory or env verification to raise mastery)
                    confidence: 0.60,
                });
            } else {
                logger::log_warn(
                    "engine_v35",
                    &format!(
                        "Fuente web insuficiente/irrelevante para '{subtopic}' (len={}, hits={}) -> descartada",
                        mat.text.len(),
                        relevant_hits
                    ),
                );
            }
        }
        Err(err) => {
            logger::log_warn(
                "engine_v35",
                &format!("Fallo fuente web para '{topic}/{subtopic}': {err} -> 0 eventos reales"),
            );
        }
    }

    events
}

/// Snapshot of verifiable geometry/state metrics from a Blender scene (`get_scene_state`).
#[derive(Debug, Clone, PartialEq)]
pub struct BlenderObjectFingerprint {
    pub name: String,
    pub obj_type: String,
    pub verts: u64,
    pub faces: u64,
    pub sculpt_ops: u64,
    pub edit_ops: u64,
    pub modifiers: Vec<String>,
    pub materials: Vec<String>,
    pub location: [i64; 3],
    pub dimensions: [i64; 3],
}

#[derive(Debug, Clone, PartialEq)]
pub struct BlenderSceneFingerprint {
    pub objects: BTreeMap<String, BlenderObjectFingerprint>,
    pub total_vertices: u64,
    pub total_triangles: u64,
}

impl BlenderSceneFingerprint {
    pub fn from_scene_state(state: &Value) -> Self {
        let mut objects = BTreeMap::new();
        let mut total_vertices = state["total_vertices"].as_u64().unwrap_or(0);
        let total_triangles = state["total_triangles"].as_u64().unwrap_or(0);

        if let Some(arr) = state["objects"].as_array() {
            let mut sum_v = 0u64;
            for obj in arr {
                let Some(name) = obj["name"].as_str() else {
                    continue;
                };
                let obj_type = obj["type"]
                    .as_str()
                    .unwrap_or("MESH")
                    .to_ascii_uppercase();
                let verts = obj["verts"]
                    .as_u64()
                    .or_else(|| obj["vertices"].as_u64())
                    .unwrap_or(0);
                let faces = obj["faces"]
                    .as_u64()
                    .or_else(|| obj["polygons"].as_u64())
                    .unwrap_or(0);
                let sculpt_ops = obj["sculpt_ops"].as_u64().unwrap_or(0);
                let edit_ops = obj["edit_ops"].as_u64().unwrap_or(0);
                sum_v = sum_v.saturating_add(verts);
                let mut modifiers: Vec<String> = obj["modifiers"]
                    .as_array()
                    .map(|m| {
                        m.iter()
                            .filter_map(|v| {
                                v.as_str()
                                    .or_else(|| v["type"].as_str())
                                    .or_else(|| v["name"].as_str())
                                    .map(str::to_string)
                            })
                            .collect()
                    })
                    .unwrap_or_default();
                modifiers.sort();
                let mut materials: Vec<String> = obj["materials"]
                    .as_array()
                    .map(|m| {
                        m.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                materials.sort();

                let location = quantize_vec3(&obj["location"]);
                let dimensions = quantize_vec3(&obj["dimensions"]);

                objects.insert(
                    name.to_string(),
                    BlenderObjectFingerprint {
                        name: name.to_string(),
                        obj_type,
                        verts,
                        faces,
                        sculpt_ops,
                        edit_ops,
                        modifiers,
                        materials,
                        location,
                        dimensions,
                    },
                );
            }
            if total_vertices == 0 {
                total_vertices = sum_v;
            }
        }

        Self {
            objects,
            total_vertices,
            total_triangles,
        }
    }

    /// Returns `true` when the scene contains NO real authored geometry — i.e. empty,
    /// only cameras/lights, or solely the untouched Blender default `Cube`.
    pub fn is_only_default_unmodified_scene(&self) -> bool {
        let non_rig_geo: Vec<&BlenderObjectFingerprint> = self
            .objects
            .values()
            .filter(|o| !matches!(o.obj_type.as_str(), "CAMERA" | "LIGHT" | "EMPTY"))
            .collect();
        if non_rig_geo.is_empty() {
            return true;
        }
        non_rig_geo.len() == 1 && is_untouched_default_cube(non_rig_geo[0])
    }
}

fn quantize_vec3(val: &Value) -> [i64; 3] {
    let mut out = [0i64; 3];
    if let Some(arr) = val.as_array() {
        for (i, v) in arr.iter().take(3).enumerate() {
            if let Some(f) = v.as_f64() {
                out[i] = (f * 1000.0).round() as i64;
            }
        }
    }
    out
}

fn is_untouched_default_cube(obj: &BlenderObjectFingerprint) -> bool {
    let is_cube_name = obj.name.eq_ignore_ascii_case("Cube");
    let default_topo = (obj.verts == 8 || obj.verts == 0) && (obj.faces == 6 || obj.faces == 0);
    let no_mods_or_custom_mats = obj.modifiers.is_empty()
        && (obj.materials.is_empty()
            || (obj.materials.len() == 1 && obj.materials[0].eq_ignore_ascii_case("Material")));
    let default_loc = obj.location == [0, 0, 0];
    let default_dim = obj.dimensions == [2000, 2000, 2000] || obj.dimensions == [0, 0, 0];
    is_cube_name && default_topo && no_mods_or_custom_mats && default_loc && default_dim
}

/// Identifies anatomical / sculpting subtopics that strictly reject unedited generic primitives.
pub fn is_anatomical_subtopic(subtopic: &str) -> bool {
    let s = normalize_key(subtopic);
    [
        "craneo",
        "rostro",
        "cara",
        "facial",
        "cabeza",
        "anatomia",
        "proporcion",
        "canon",
        "torso",
        "espalda",
        "mano",
        "dedo",
        "pie",
        "extremidad",
        "cuerpo",
        "ojo",
        "nariz",
        "boca",
        "oreja",
        "escultura",
    ]
    .iter()
    .any(|kw| s.contains(kw))
}

/// Detects generic unedited primitives (`Cube`, `Sphere`, `UVSphere`, `Icosphere`, `Cylinder`, `Plane`, etc.)
/// that carry zero real sculpting or topology-editing work.
pub fn is_generic_unedited_primitive(obj: &BlenderObjectFingerprint) -> bool {
    if obj.sculpt_ops > 0 || obj.edit_ops > 0 {
        return false;
    }
    let lower = normalize_key(&obj.name);
    let base_name = lower.split('.').next().unwrap_or(&lower);
    let has_primitive_name = matches!(
        base_name,
        "cube"
            | "sphere"
            | "uvsphere"
            | "uv_sphere"
            | "uv sphere"
            | "icosphere"
            | "ico_sphere"
            | "ico sphere"
            | "cylinder"
            | "cone"
            | "plane"
            | "torus"
            | "circle"
            | "grid"
            | "doto_practice_study_mesh"
    ) || lower.contains("uv_sphere")
        || lower.contains("uvsphere")
        || lower.contains("icosphere")
        || lower.starts_with("sphere");

    let has_sculpt_or_deform_mod = obj.modifiers.iter().any(|m| {
        let up = m.to_ascii_uppercase();
        up.contains("MIRROR")
            || up.contains("MULTIRES")
            || up.contains("REMESH")
            || up.contains("SHRINKWRAP")
            || up.contains("LATTICE")
            || up.contains("SOLIDIFY")
            || up.contains("SKIN")
            || up.contains("ARMATURE")
    });

    if has_primitive_name && !has_sculpt_or_deform_mod {
        return true;
    }
    // Single raw primitive mesh with low vertex density and no deformation/sculpting modifiers
    obj.obj_type == "MESH" && obj.verts <= 512 && !has_sculpt_or_deform_mod
}

/// Strict v3.5.3 Blender practice verifier:
/// NEVER approves on static scene presence (default `Cube`) OR generic unedited primitives
/// (`UV Sphere`, `Icosphere`, `Cylinder`, `Plane`, etc.). Requires ALL THREE:
/// 1. `before_state` captured before executing any action,
/// 2. `action_executed == true` (a real practice operation actually ran),
/// 3. Non-zero verifiable delta matching domain criteria (for anatomical subtopics such as
///    `cráneo y rostro`: multiple distinct anatomical sub-structures OR real sculpted/edited
///    topology beyond a base primitive).
pub fn verify_blender_practice_delta(
    before_state: &Value,
    after_state: &Value,
    action_executed: bool,
    subtopic: &str,
) -> VerificationOutcome {
    if !action_executed {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "Blender sin accion de practica ejecutada para '{subtopic}' (presencia estatica/cubo por defecto no cuenta)"
            ),
        };
    }

    let before_fp = BlenderSceneFingerprint::from_scene_state(before_state);
    let after_fp = BlenderSceneFingerprint::from_scene_state(after_state);

    if after_fp.is_only_default_unmodified_scene() {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "escena Blender sigue conteniendo solo el cubo por defecto intacto tras '{subtopic}' (+0%)"
            ),
        };
    }

    if before_fp == after_fp {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "delta de escena nulo tras accion en Blender para '{subtopic}' (after_state == before_state -> +0%)"
            ),
        };
    }

    let added_objects: Vec<&BlenderObjectFingerprint> = after_fp
        .objects
        .iter()
        .filter(|(k, _)| !before_fp.objects.contains_key(*k))
        .map(|(_, v)| v)
        .filter(|o| !matches!(o.obj_type.as_str(), "CAMERA" | "LIGHT" | "EMPTY"))
        .collect();
    let modified_objects: Vec<&BlenderObjectFingerprint> = after_fp
        .objects
        .iter()
        .filter(|(k, v)| before_fp.objects.get(*k).map(|prev| prev != *v).unwrap_or(false))
        .map(|(_, v)| v)
        .filter(|o| !matches!(o.obj_type.as_str(), "CAMERA" | "LIGHT" | "EMPTY"))
        .collect();

    let changed_objects: Vec<&BlenderObjectFingerprint> = added_objects
        .iter()
        .chain(modified_objects.iter())
        .copied()
        .collect();

    if changed_objects.is_empty()
        && after_fp.total_vertices == before_fp.total_vertices
        && after_fp.total_triangles == before_fp.total_triangles
    {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "sin cambios verificables de geometria, modificadores ni materiales en Blender para '{subtopic}'"
            ),
        };
    }

    // Reject single generic unedited primitives (`UV Sphere`, `Icosphere`, `Cube`, `Cylinder`, `Plane`)
    let non_primitive_changed: Vec<&BlenderObjectFingerprint> = changed_objects
        .iter()
        .copied()
        .filter(|o| !is_generic_unedited_primitive(o))
        .collect();

    if !changed_objects.is_empty() && non_primitive_changed.is_empty() {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "primitiva generica sin esculpido ni edicion topologica real rechazada para '{subtopic}' (+0%)"
            ),
        };
    }

    // Strict anatomical criteria for `craneo y rostro` / anatomical subtopics
    if is_anatomical_subtopic(subtopic) {
        let distinct_substructures = non_primitive_changed.len();
        let has_sculpted_topology = non_primitive_changed.iter().any(|o| {
            o.sculpt_ops >= 2
                || o.edit_ops >= 2
                || (o.verts >= 800 && !o.modifiers.is_empty())
        });
        if distinct_substructures < 2 && !has_sculpted_topology {
            return VerificationOutcome::NoEvidence {
                reason: format!(
                    "evidencia anatomica insuficiente para '{subtopic}': requiere >=2 sub-estructuras diferenciadas o esculpido/edicion topologica real (+0%)"
                ),
            };
        }
    }

    VerificationOutcome::Verified {
        evidence: format!(
            "Blender delta real verificado en '{subtopic}': +{} objetos, {} modificados ({} no-primitivas), verts {} -> {}, tris {} -> {}",
            added_objects.len(),
            modified_objects.len(),
            non_primitive_changed.len(),
            before_fp.total_vertices,
            after_fp.total_vertices,
            before_fp.total_triangles,
            after_fp.total_triangles
        ),
    }
}

/// Identifies passive version/help/diagnostic shell commands that are ONLY healthchecks
/// and MUST NEVER accredit programming mastery (`0.0%`).
pub fn is_passive_diagnostic_command(cmd: &str) -> bool {
    let norm = normalize_key(cmd);
    if norm.is_empty() {
        return true;
    }
    let tokens: Vec<&str> = norm.split_whitespace().collect();
    if tokens.is_empty() {
        return true;
    }
    if tokens.iter().any(|t| {
        matches!(
            *t,
            "--version" | "-v" | "--help" | "-h" | "help" | "version"
        )
    }) {
        return true;
    }
    matches!(
        tokens[0],
        "which" | "where" | "echo" | "pwd" | "ls" | "dir" | "whoami" | "uname" | "env" | "printenv"
    )
}

/// Auditable record of a real programming practice execution (`V.Pro` / Rust / Code).
#[derive(Debug, Clone)]
pub struct CodePracticeAttempt {
    pub command_executed: String,
    pub modified_source_files: Vec<String>,
    pub source_snippet: String,
    pub compile_ok: bool,
    pub test_or_run_ok: bool,
    pub verified_output: String,
}

/// Strict v3.5.3 programming practice verifier:
/// 1. Rejects passive/version commands (`cargo --version`, `rustc --version`, `--help`, `echo`, etc.) -> `NoEvidence` (0%).
/// 2. Requires modified/generated source code containing primitives relevant to `subtopic`
///    (e.g. `std::thread`, `Arc`, `Mutex`, `mpsc`, `tokio`, `Atomic` for Rust concurrency).
/// 3. Requires real compilation + test/binary execution (`cargo test` / `cargo run`) with verified output.
pub fn verify_code_practice_real(
    subtopic: &str,
    attempt: &CodePracticeAttempt,
) -> VerificationOutcome {
    if is_passive_diagnostic_command(&attempt.command_executed) {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "comando pasivo/diagnostico '{}' no acredita dominio en '{}' (solo healthcheck -> +0%)",
                attempt.command_executed.trim(),
                subtopic
            ),
        };
    }

    if attempt.modified_source_files.is_empty() || attempt.source_snippet.trim().is_empty() {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "sin generacion ni modificacion real de codigo fuente para '{subtopic}' (+0%)"
            ),
        };
    }

    if !code_matches_subtopic_primitives(subtopic, &attempt.source_snippet) {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "codigo fuente no utiliza primitivas tecnicas relevantes para '{subtopic}' (+0%)"
            ),
        };
    }

    let cmd_norm = normalize_key(&attempt.command_executed);
    let is_real_build_or_test = cmd_norm.contains("cargo test")
        || cmd_norm.contains("cargo run")
        || cmd_norm.contains("rustc ")
        || cmd_norm.contains("pytest")
        || cmd_norm.contains("go test")
        || cmd_norm.contains("npm test");
    if !is_real_build_or_test {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "comando '{}' no ejecuta compilacion/pruebas reales para '{subtopic}' (+0%)",
                attempt.command_executed.trim()
            ),
        };
    }

    if !attempt.compile_ok || !attempt.test_or_run_ok {
        return VerificationOutcome::Failed {
            evidence: format!(
                "compilacion/ejecucion fallida en '{subtopic}' (compile_ok={}, test_or_run_ok={})",
                attempt.compile_ok, attempt.test_or_run_ok
            ),
            correction: format!(
                "corregir errores de compilacion/pruebas en {:?} y re-ejecutar '{}'",
                attempt.modified_source_files, attempt.command_executed
            ),
        };
    }

    if attempt.verified_output.trim().is_empty() {
        return VerificationOutcome::NoEvidence {
            reason: format!("sin salida verificada de ejecucion para '{subtopic}' (+0%)"),
        };
    }

    VerificationOutcome::Verified {
        evidence: format!(
            "codigo real verificado en '{subtopic}' ({} archivo(s), '{}', salida OK)",
            attempt.modified_source_files.len(),
            attempt.command_executed.trim()
        ),
    }
}

fn code_matches_subtopic_primitives(subtopic: &str, snippet: &str) -> bool {
    let sub = normalize_key(subtopic);
    if sub.contains("concurrencia")
        || sub.contains("hilo")
        || sub.contains("thread")
        || sub.contains("async")
        || sub.contains("paralel")
    {
        return [
            "std::thread",
            "thread::spawn",
            "Arc::",
            "Arc<",
            "Mutex::",
            "Mutex<",
            "RwLock",
            "mpsc",
            "tokio::",
            "async fn",
            "Atomic",
            "JoinHandle",
        ]
        .iter()
        .any(|p| snippet.contains(p));
    }
    if sub.contains("ownership") || sub.contains("borrowing") || sub.contains("lifetime") {
        return ["&mut ", "'a", "Box<", "Rc<", "impl Drop", "move |"]
            .iter()
            .any(|p| snippet.contains(p));
    }
    if sub.contains("trait") || sub.contains("error") || sub.contains("tipo") {
        return ["trait ", "impl ", "Result<", "enum ", "Error"]
            .iter()
            .any(|p| snippet.contains(p));
    }
    if sub.contains("prueba") || sub.contains("test") {
        return snippet.contains("#[test]") || snippet.contains("assert");
    }
    ["fn ", "struct ", "impl ", "class ", "def ", "function "]
        .iter()
        .any(|p| snippet.contains(p))
}

/// Strictly real verification gate for normal mode (`aprende <tema>`):
/// - If sources failed / returned empty / lack real sensory or environment proof -> `NoEvidence` (+0% progress).
/// - For Blender / 3D domains: requires `before_state` -> real practice action (`action_executed == true`)
///   -> verifiable `after_state != before_state` delta (NEVER approves on static default `Cube`!).
/// - Raises progress ONLY when verified by:
///   1. Real Blender before->action->after geometric delta, OR
///   2. Genuine GPU sensory measurement (`visual_diff >= 0.04` with `confidence >= 0.72` and non-placeholder tokens), OR
///   3. A real host environment verification probe corroborated by non-empty real source material.
pub fn verify_causal_hypothesis_real(
    topic: &str,
    subtopic: &str,
    events: &[SensoryEvent],
    adapter: Option<&dyn ToolAdapter>,
    study_only: bool,
) -> VerificationOutcome {
    // 1. Real external ToolAdapter verification (V.Art Blender requires before -> action -> after delta!)
    if !study_only {
        if let Some(tool) = adapter {
            let t_norm = normalize_key(topic);
            let is_art = t_norm.contains("blender")
                || t_norm.contains("anatomia")
                || t_norm.contains("modelado")
                || t_norm.contains("escultura")
                || t_norm.contains("3d");
            if is_art && tool.is_online() {
                let before_state = match tool.invoke("get_scene_state", json!({})) {
                    Ok(st) => st,
                    Err(e) => {
                        return VerificationOutcome::NoEvidence {
                            reason: format!(
                                "ToolAdapter '{}' no pudo leer estado inicial: {e}",
                                tool.adapter_name()
                            ),
                        };
                    }
                };

                // Only execute a real Blender practice operation if we actually observed real actionable
                // material/commands; NEVER approve passively on existing default Cube!
                let practice_op = select_real_blender_practice_op(subtopic, events);
                let Some((method, params)) = practice_op else {
                    return verify_blender_practice_delta(&before_state, &before_state, false, subtopic);
                };

                if let Err(e) = tool.invoke(method, params) {
                    return VerificationOutcome::NoEvidence {
                        reason: format!(
                            "Accion de practica '{method}' fallo en Blender: {e} (incremento = 0%)"
                        ),
                    };
                }

                let after_state = match tool.invoke("get_scene_state", json!({})) {
                    Ok(st) => st,
                    Err(e) => {
                        return VerificationOutcome::NoEvidence {
                            reason: format!(
                                "ToolAdapter '{}' no pudo leer estado posterior: {e}",
                                tool.adapter_name()
                            ),
                        };
                    }
                };

                return verify_blender_practice_delta(&before_state, &after_state, true, subtopic);
            }
        }
    }

    // 2. If NO real sensory or source events were collected -> strictly NoEvidence (0% increase!)
    if events.is_empty() {
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "fuente vacia o fallida para '{subtopic}' (0 eventos reales capturados)"
            ),
        };
    }

    // 3. Genuine GPU sensory verification (real visual change >= 4% + real confidence >= 0.72, excluding placeholders)
    let real_sensory_hits = events
        .iter()
        .filter(|e| {
            let has_real_tokens = e
                .ocr_tokens
                .iter()
                .any(|t| !t.starts_with("hud_text_density:"));
            e.visual_diff >= 0.04 && e.confidence >= 0.72 && (has_real_tokens || e.silhouette_bbox.is_some())
        })
        .count();

    if real_sensory_hits > 0 {
        return VerificationOutcome::Verified {
            evidence: format!(
                "sentidos GPU verificaron {real_sensory_hits} cambio(s) visual(es) real(es) en '{subtopic}'"
            ),
        };
    }

    // 4. Programming / hardware telemetry boundary (v3.5.4):
    // Passive hardware/OS telemetry (CPU thread count, RAM, GPU model, OS version, env vars)
    // is strictly ENVIRONMENT CONTEXT ONLY — NEVER learning verification (`Verified`).
    // Programming topics (`rust`, `concurrencia`, `codigo`, etc.) can ONLY gain mastery via
    // `verify_code_practice_real` (modified source code + compilation + verified test/run execution).
    if is_programming_topic(topic, subtopic) {
        let env_ctx = collect_environment_context();
        logger::log_info(
            "engine_v35",
            &format!(
                "Contexto de entorno (no suma progreso en programacion '{}'): {env_ctx}",
                subtopic
            ),
        );
        return VerificationOutcome::NoEvidence {
            reason: format!(
                "tema de programacion '{}' requiere codigo modificado + compilacion/pruebas reales (telemetria de hardware/hilos es solo contexto -> +0%)",
                subtopic
            ),
        };
    }

    // 5. Source text or passive telemetry alone without real sensory/practice verification MUST NOT inflate mastery!
    VerificationOutcome::NoEvidence {
        reason: format!(
            "sin comprobacion sensorial GPU ni practica real verificable para '{subtopic}' ({} fuentes textuales sin practicar -> +0%)",
            events.len()
        ),
    }
}

/// Identifies programming / software engineering topics and subtopics where mastery
/// MUST ONLY be accredited by real source modification + compilation + test/run verification.
pub fn is_programming_topic(topic: &str, subtopic: &str) -> bool {
    let combined = format!("{} {}", normalize_key(topic), normalize_key(subtopic));
    [
        "rust",
        "cargo",
        "rustc",
        "programacion",
        "codigo",
        "code",
        "concurrencia",
        "ownership",
        "borrowing",
        "lifetime",
        "trait",
        "compilador",
        "algoritmo",
        "python",
        "javascript",
        "typescript",
        "golang",
        "java",
        "c++",
        "software",
        "tokio",
        "mutex",
        "async",
    ]
    .iter()
    .any(|kw| combined.contains(kw))
}

/// Pure read-only hardware/host telemetry context (for diagnostics/logging ONLY — NEVER accredited as mastery!).
pub fn collect_environment_context() -> String {
    let profile = detect_gpu_profile();
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    format!(
        "cpu_threads={threads} | gpu={} ({} MB VRAM)",
        profile.gpu_name, profile.total_vram_mb
    )
}

/// Selects a concrete real Blender IPC practice operation ONLY when real non-empty study events
/// were observed for this subtopic; returns `None` if no real study input is present (so no fake
/// action is fabricated and Blender static state never inflates mastery).
fn select_real_blender_practice_op(
    subtopic: &str,
    events: &[SensoryEvent],
) -> Option<(&'static str, Value)> {
    if events.is_empty() {
        return None;
    }
    let has_real_source_or_sense = events.iter().any(|e| {
        !e.ocr_tokens.is_empty() || e.visual_diff >= 0.04 || e.audio_phrase.is_some()
    });
    if !has_real_source_or_sense {
        return None;
    }

    let sub = normalize_key(subtopic);
    if sub.contains("cabello") || sub.contains("curva") || sub.contains("bezier") {
        Some((
            "create_hair_strand",
            json!({
                "name": "doto_practice_strand",
                "points": [[0.0, 0.0, 1.5, 0.08, 0.0], [0.12, 0.05, 1.2, 0.05, 10.0], [0.16, 0.08, 0.85, 0.015, 0.0]],
                "bevel_depth": 0.05
            }),
        ))
    } else if sub.contains("shader") || sub.contains("material") || sub.contains("toon") {
        Some((
            "create_toon_material",
            json!({
                "name": "doto_practice_toon",
                "base_hex": "#8A9CE0",
                "shadow_hex": "#4B568A"
            }),
        ))
    } else {
        // NEVER insert a generic UV Sphere primitive to cheat anatomical/topology subtopics!
        None
    }
}

fn count_domain_term_overlap(text: &str, topic: &str, subtopic: &str) -> usize {
    let hay = normalize_key(text);
    let mut hits = 0usize;
    for part in [topic, subtopic] {
        for word in normalize_key(part).split_whitespace() {
            if word.len() >= 3 && hay.contains(word) {
                hits += 1;
            }
        }
    }
    hits
}

fn extract_top_technical_terms(text: &str, max_terms: usize) -> Vec<String> {
    let mut out = Vec::new();
    for raw in text.split_whitespace() {
        let clean =
            raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '_' && c != '+');
        if clean.len() >= 5
            && clean.len() <= 24
            && !out.iter().any(|x: &String| x.eq_ignore_ascii_case(clean))
        {
            out.push(clean.to_string());
        }
        if out.len() >= max_terms {
            break;
        }
    }
    out
}

fn short_gpu_name(name: &str) -> String {
    name.replace("NVIDIA GeForce ", "")
        .replace("Laptop GPU", "")
        .trim()
        .to_string()
}

fn format_drive_badge(mode: &SyncMode, node_id: &str) -> String {
    match mode {
        SyncMode::DriveSynced => format!("Drive OK ({node_id})"),
        SyncMode::DriveNeedsLogin => format!("Drive: falta login ({node_id})"),
        SyncMode::LocalCorrupted => format!("Local CORRUPTO ({node_id})"),
        SyncMode::BootSyncIncomplete => format!("Drive 503/solo-lectura ({node_id})"),
        SyncMode::RemoteCorrupted => format!("Drive CORRUPTO ({node_id})"),
        SyncMode::PartialSync => format!("Drive parcial ({node_id})"),
        SyncMode::SyncError => format!("Drive error ({node_id})"),
        SyncMode::DriveOfflineFallback => format!("Drive offline -> local ({node_id})"),
        SyncMode::LocalOnly => format!("Local shard ({node_id})"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_mode_leaves_progress_at_zero_when_sources_fail_or_have_no_real_evidence() {
        // 1. Offline / missing fetcher returns strictly 0 events (NO synthetic VTT, NO fake fallbacks)
        let empty_events = observe_real_subtopic_signals("fisica cuantica", "entrelazamiento", None);
        assert!(
            empty_events.is_empty(),
            "Modo normal nunca debe fabricar eventos simulados cuando falla la fuente"
        );

        // 2. Verification with empty events MUST return NoEvidence (never Verified!)
        let outcome_empty = verify_causal_hypothesis_real(
            "fisica cuantica",
            "entrelazamiento",
            &empty_events,
            None,
            false,
        );
        assert!(matches!(outcome_empty, VerificationOutcome::NoEvidence { .. }));

        // 3. Raw web-only event with visual_diff=0.0 in study_only mode MUST NOT inflate mastery
        let unverified_text_event = vec![SensoryEvent {
            timestamp_ms: 0,
            visual_diff: 0.0,
            silhouette_bbox: None,
            motion_vector: [0.0, 0.0],
            ocr_tokens: vec!["entrelazamiento".into(), "qubit".into()],
            detected_action: Some("web_source:https://example.test".into()),
            audio_phrase: Some("Texto descargado sin verificacion practica".into()),
            confidence: 0.60,
        }];
        let outcome_text_only = verify_causal_hypothesis_real(
            "fisica cuantica",
            "entrelazamiento",
            &unverified_text_event,
            None,
            true,
        );
        assert!(matches!(outcome_text_only, VerificationOutcome::NoEvidence { .. }));

        // 4. Placeholder `hud_text_density` without real visual_diff MUST NOT inflate mastery
        let placeholder_only = vec![SensoryEvent {
            timestamp_ms: 1000,
            visual_diff: 0.01,
            silhouette_bbox: None,
            motion_vector: [0.0, 0.0],
            ocr_tokens: vec!["hud_text_density:0.12".into()],
            detected_action: None,
            audio_phrase: None,
            confidence: 0.90,
        }];
        let outcome_placeholder = verify_causal_hypothesis_real(
            "anatomia humana",
            "craneo",
            &placeholder_only,
            None,
            true,
        );
        assert!(matches!(outcome_placeholder, VerificationOutcome::NoEvidence { .. }));

        // 5. Real GPU sensory measurement (visual_diff >= 0.04, real confidence >= 0.72, real token) DOES verify!
        let real_sensory = vec![SensoryEvent {
            timestamp_ms: 2000,
            visual_diff: 0.14,
            silhouette_bbox: Some([0.2, 0.2, 0.8, 0.8]),
            motion_vector: [0.05, -0.02],
            ocr_tokens: vec!["Ctrl+R".into()],
            detected_action: Some("ocr_command:Ctrl+R".into()),
            audio_phrase: None,
            confidence: 0.88,
        }];
        let outcome_real = verify_causal_hypothesis_real(
            "blender",
            "topologia",
            &real_sensory,
            None,
            true,
        );
        assert!(matches!(outcome_real, VerificationOutcome::Verified { .. }));

        // 6. CausalGraph starts at 0.0% and stays strictly 0.0% when verification yields NoEvidence
        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "fisica cuantica",
            "entrelazamiento",
            "estado_inicial",
            vec!["verificar".into()],
            "evidencia real",
            "seed://init",
            "pc_test",
        ));
        assert_eq!(graph.topic_mastery_pct("fisica cuantica"), 0.0);
        assert_eq!(
            graph.subtopic_mastery_pct("fisica cuantica", "entrelazamiento"),
            0.0
        );
    }

    struct StaticDefaultCubeBlenderMock {
        scene: Value,
    }

    impl ToolAdapter for StaticDefaultCubeBlenderMock {
        fn adapter_name(&self) -> &'static str {
            "BlenderBridgeMock"
        }
        fn endpoint(&self) -> &str {
            "127.0.0.1:8765"
        }
        fn is_online(&self) -> bool {
            true
        }
        fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
            if method == "get_scene_state" {
                Ok(self.scene.clone())
            } else {
                Ok(json!({"status": "noop"}))
            }
        }
    }

    #[test]
    fn blender_default_cube_without_action_leaves_progress_strictly_at_zero() {
        let default_scene = json!({
            "objects": [
                {
                    "name": "Cube",
                    "type": "MESH",
                    "verts": 8,
                    "faces": 6,
                    "modifiers": [],
                    "materials": ["Material"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [2.0, 2.0, 2.0]
                },
                { "name": "Camera", "type": "CAMERA", "verts": 0, "faces": 0 },
                { "name": "Light", "type": "LIGHT", "verts": 0, "faces": 0 }
            ],
            "total_vertices": 8,
            "total_triangles": 12
        });

        let mock_blender = StaticDefaultCubeBlenderMock {
            scene: default_scene.clone(),
        };

        // 1. Online Blender with default Cube and NO executed practice action -> MUST be NoEvidence (+0%)
        let outcome_no_action = verify_causal_hypothesis_real(
            "blender",
            "topologia y edge loops",
            &[],
            Some(&mock_blender),
            false,
        );
        assert!(
            matches!(outcome_no_action, VerificationOutcome::NoEvidence { .. }),
            "El cubo por defecto sin accion nunca debe aprobar: {outcome_no_action:?}"
        );

        // 2. Even if an action claims to have executed, zero delta / untouched Cube MUST stay NoEvidence
        let outcome_zero_delta = verify_blender_practice_delta(
            &default_scene,
            &default_scene,
            true,
            "topologia y edge loops",
        );
        assert!(matches!(outcome_zero_delta, VerificationOutcome::NoEvidence { .. }));

        // 3. Verify CausalGraph remains strictly 0.0% (never jumps to 28.33%)
        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "blender",
            "topologia y edge loops",
            "estado_inicial",
            vec!["practicar topologia".into()],
            "geometria modificada real",
            "seed://init",
            "pc_art",
        ));
        assert_eq!(graph.topic_mastery_pct("blender"), 0.0);

        // 4. Positive control: executed action producing REAL edited topology delta DOES verify
        let modified_scene = json!({
            "objects": [
                {
                    "name": "Cube",
                    "type": "MESH",
                    "verts": 8,
                    "faces": 6,
                    "modifiers": [],
                    "materials": ["Material"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [2.0, 2.0, 2.0]
                },
                {
                    "name": "face_topology_loop_mesh",
                    "type": "MESH",
                    "verts": 640,
                    "faces": 620,
                    "edit_ops": 3,
                    "modifiers": ["MIRROR", "SUBSURF"],
                    "materials": [],
                    "location": [0.0, 0.0, 1.2],
                    "dimensions": [0.44, 0.48, 0.56]
                }
            ],
            "total_vertices": 648,
            "total_triangles": 1252
        });
        let outcome_real_delta = verify_blender_practice_delta(
            &default_scene,
            &modified_scene,
            true,
            "topologia y edge loops",
        );
        assert!(matches!(outcome_real_delta, VerificationOutcome::Verified { .. }));
    }

    #[test]
    fn cargo_version_passive_command_gives_zero_progress_on_rust_concurrency() {
        // 1. Direct passive command check via verify_code_practice_real -> MUST be NoEvidence (+0%)
        let passive = CodePracticeAttempt {
            command_executed: "cargo --version".to_string(),
            modified_source_files: vec![],
            source_snippet: String::new(),
            compile_ok: true,
            test_or_run_ok: true,
            verified_output: "cargo 1.95.0".to_string(),
        };
        assert!(is_passive_diagnostic_command("cargo --version"));
        assert!(is_passive_diagnostic_command("rustc --version"));
        assert!(is_passive_diagnostic_command("cargo --help"));
        assert!(matches!(
            verify_code_practice_real("concurrencia de Rust", &passive),
            VerificationOutcome::NoEvidence { .. }
        ));

        // 2. End-to-end verify_causal_hypothesis_real on "concurrencia de Rust" with only web events -> MUST be NoEvidence (0%)
        let web_only = vec![SensoryEvent {
            timestamp_ms: 0,
            visual_diff: 0.0,
            silhouette_bbox: None,
            motion_vector: [0.0, 0.0],
            ocr_tokens: vec!["Mutex".into(), "Arc".into(), "thread".into()],
            detected_action: Some("web_source:https://doc.rust-lang.org/book/ch16-00-concurrency.html".into()),
            audio_phrase: Some("Fearless concurrency in Rust".into()),
            confidence: 0.60,
        }];
        let outcome = verify_causal_hypothesis_real(
            "rust",
            "concurrencia de Rust",
            &web_only,
            None,
            false,
        );
        assert!(
            matches!(outcome, VerificationOutcome::NoEvidence { .. }),
            "cargo --version nunca debe acreditar concurrencia de Rust: {outcome:?}"
        );

        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "rust",
            "concurrencia de Rust",
            "estado_inicial",
            vec!["cargo --version".into()],
            "concurrencia verificada",
            "seed://init",
            "pc_code",
        ));
        assert_eq!(graph.subtopic_mastery_pct("rust", "concurrencia de Rust"), 0.0);

        // 3. Positive control: real Rust concurrency code + `cargo test` passing DOES verify!
        let real_attempt = CodePracticeAttempt {
            command_executed: "cargo test concurrency_counter".to_string(),
            modified_source_files: vec!["src/concurrency_lab.rs".to_string()],
            source_snippet: "use std::sync::{Arc, Mutex}; use std::thread; fn run() { let c = Arc::new(Mutex::new(0)); let h = thread::spawn(move || { *c.lock().unwrap() += 1; }); h.join().unwrap(); }".to_string(),
            compile_ok: true,
            test_or_run_ok: true,
            verified_output: "test concurrency_counter ... ok".to_string(),
        };
        assert!(matches!(
            verify_code_practice_real("concurrencia de Rust", &real_attempt),
            VerificationOutcome::Verified { .. }
        ));
    }

    #[test]
    fn generic_uv_sphere_in_blender_gives_zero_progress_for_craneo_y_rostro() {
        let empty_before = json!({
            "objects": [
                { "name": "Camera", "type": "CAMERA", "verts": 0, "faces": 0 },
                { "name": "Light", "type": "LIGHT", "verts": 0, "faces": 0 }
            ],
            "total_vertices": 0,
            "total_triangles": 0
        });

        // Adding a single generic UV Sphere (or Icosphere) MUST NOT accredit "craneo y rostro"!
        let after_uv_sphere = json!({
            "objects": [
                { "name": "Camera", "type": "CAMERA", "verts": 0, "faces": 0 },
                { "name": "Light", "type": "LIGHT", "verts": 0, "faces": 0 },
                {
                    "name": "Sphere",
                    "type": "MESH",
                    "verts": 482,
                    "faces": 512,
                    "modifiers": [],
                    "materials": [],
                    "location": [0.0, 0.0, 1.5],
                    "dimensions": [0.24, 0.24, 0.24]
                }
            ],
            "total_vertices": 482,
            "total_triangles": 960
        });

        let res_sphere = verify_blender_practice_delta(
            &empty_before,
            &after_uv_sphere,
            true,
            "cráneo y rostro",
        );
        assert!(
            matches!(res_sphere, VerificationOutcome::NoEvidence { .. }),
            "Una esfera generica nunca debe acreditar 'craneo y rostro': {res_sphere:?}"
        );

        let after_icosphere = json!({
            "objects": [
                {
                    "name": "Icosphere",
                    "type": "MESH",
                    "verts": 162,
                    "faces": 320,
                    "modifiers": ["SUBSURF"],
                    "materials": [],
                    "location": [0.0, 0.0, 1.5],
                    "dimensions": [0.22, 0.22, 0.22]
                }
            ],
            "total_vertices": 162,
            "total_triangles": 320
        });
        assert!(matches!(
            verify_blender_practice_delta(&empty_before, &after_icosphere, true, "cráneo y rostro"),
            VerificationOutcome::NoEvidence { .. }
        ));

        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "anatomia humana",
            "cráneo y rostro",
            "bloqueo_facial",
            vec!["Add UV Sphere".into()],
            "craneo esculpido",
            "seed://init",
            "pc_art",
        ));
        assert_eq!(graph.subtopic_mastery_pct("anatomia humana", "cráneo y rostro"), 0.0);

        // Positive control: distinct anatomical sculpted sub-structures (cranium + jaw/face + eyes) DO verify!
        let after_real_anatomy = json!({
            "objects": [
                {
                    "name": "sculpted_cranium_jaw",
                    "type": "MESH",
                    "verts": 2400,
                    "faces": 2380,
                    "sculpt_ops": 5,
                    "modifiers": ["MIRROR", "SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 1.55],
                    "dimensions": [0.16, 0.20, 0.23]
                },
                {
                    "name": "eye_socket_eyeballs",
                    "type": "MESH",
                    "verts": 640,
                    "faces": 600,
                    "edit_ops": 2,
                    "modifiers": ["MIRROR"],
                    "materials": ["EyeIris"],
                    "location": [0.0, -0.09, 1.56],
                    "dimensions": [0.10, 0.03, 0.03]
                }
            ],
            "total_vertices": 3040,
            "total_triangles": 5960
        });
        assert!(matches!(
            verify_blender_practice_delta(&empty_before, &after_real_anatomy, true, "cráneo y rostro"),
            VerificationOutcome::Verified { .. }
        ));
    }

    #[test]
    fn cpu_thread_telemetry_gives_zero_progress_on_rust_concurrency_en_cpu() {
        let topic = "rust y concurrencia en cpu";
        let subtopic = "concurrencia en cpu";
        assert!(is_programming_topic(topic, subtopic));

        // Even with non-empty web/telemetry events mentioning 16 CPU threads and study_only=false,
        // hardware telemetry MUST NEVER accredit Rust programming mastery!
        let telemetry_events = vec![SensoryEvent {
            timestamp_ms: 0,
            visual_diff: 0.0,
            silhouette_bbox: None,
            motion_vector: [0.0, 0.0],
            ocr_tokens: vec!["16".into(), "threads".into(), "cpu".into(), "rust".into()],
            detected_action: Some("web_source:https://doc.rust-lang.org/book/ch16-01-threads.html".into()),
            audio_phrase: Some("Detected 16 logical CPU threads on host processor".into()),
            confidence: 0.60,
        }];

        let outcome = verify_causal_hypothesis_real(
            topic,
            subtopic,
            &telemetry_events,
            None,
            false,
        );
        assert!(
            matches!(outcome, VerificationOutcome::NoEvidence { .. }),
            "Telemetria de 16 hilos de CPU nunca debe acreditar progreso en Rust: {outcome:?}"
        );

        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            topic,
            subtopic,
            "estado_inicial",
            vec!["detectar 16 hilos CPU".into()],
            "concurrencia en Rust verificada",
            "seed://init",
            "pc_code",
        ));
        assert_eq!(graph.topic_mastery_pct(topic), 0.0);
        assert_eq!(graph.subtopic_mastery_pct(topic, subtopic), 0.0);
    }
}

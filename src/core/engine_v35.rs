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
    contains_word_or_phrase, decompose_topic_deterministically, normalize_key, CausalGraph,
    ConceptNode, MasteryTrend,
};
use crate::core::senses::gpu_profile::detect_gpu_profile;
use crate::core::senses::{LiveSenses, SensoryEvent};
use crate::core::{ToolAdapter, CORE_VERSION};
use crate::discovery::discover_blender;
use crate::hands::KillSwitch;
use crate::learning::sources::{
    count_web_domain_overlap, is_web_material_relevant_for_topic, normalize_and_trim_search_query,
    ResearchFetcher,
};
use image::{Rgb, RgbImage};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

static WARNED_NO_BLENDER_ONCE: AtomicBool = AtomicBool::new(false);
static SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone)]
pub struct V35LearnOptions {
    pub max_cycles: usize,
    pub target_mastery_pct: f32,
    pub study_only: bool,
    pub sync_every_cycles: usize,
    pub primary_graph_path: PathBuf,
    /// When `true` (e.g. deterministic offline integration tests), skips live HTTP web fetches
    /// while executing the full causal learning, practice, and persistence loop.
    pub offline_no_web_fetch: bool,
}

impl Default for V35LearnOptions {
    fn default() -> Self {
        Self {
            max_cycles: 8,
            target_mastery_pct: 85.0,
            study_only: false,
            sync_every_cycles: 3,
            primary_graph_path: PathBuf::from(DEFAULT_CAUSAL_GRAPH_PATH),
            offline_no_web_fetch: false,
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

/// Anti-stagnation subtopic scheduler (`Core.3.6.5-lab`):
/// - Picks the subtopic with lowest real `subtopic_mastery_pct` (tie-breaking by fewest visits).
/// - Hard rule: NEVER selects the same subtopic more than 2 consecutive cycles whenever another
///   subtopic exists in the topic with lower or incomplete mastery.
#[derive(Debug, Default, Clone)]
pub struct SubtopicRotationScheduler {
    last_subtopic: Option<String>,
    consecutive_count: usize,
    visits: BTreeMap<String, usize>,
}

impl SubtopicRotationScheduler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn select_next_subtopic(
        &mut self,
        graph: &CausalGraph,
        topic: &str,
        subtopics: &[String],
        target_mastery_pct: f32,
    ) -> String {
        let mut pool: Vec<String> = subtopics.to_vec();
        for existing in graph.topic_progress(topic).subtopics {
            if !pool
                .iter()
                .any(|s| normalize_key(s) == normalize_key(&existing.subtopic))
            {
                pool.push(existing.subtopic);
            }
        }
        if pool.is_empty() {
            return topic.to_string();
        }

        let blocked_key = if self.consecutive_count >= 2 {
            self.last_subtopic.as_deref().map(normalize_key)
        } else {
            None
        };

        let has_other_candidate = blocked_key.as_ref().is_some_and(|bk| {
            let last_pct = self
                .last_subtopic
                .as_deref()
                .map(|s| graph.subtopic_mastery_pct(topic, s))
                .unwrap_or(0.0);
            pool.iter().any(|cand| {
                let ck = normalize_key(cand);
                if ck == *bk {
                    return false;
                }
                let cpct = graph.subtopic_mastery_pct(topic, cand);
                cpct < target_mastery_pct || cpct <= last_pct
            })
        });

        let chosen = pool
            .iter()
            .enumerate()
            .filter(|(_, cand)| {
                if has_other_candidate {
                    blocked_key.as_deref() != Some(normalize_key(cand).as_str())
                } else {
                    true
                }
            })
            .min_by(|(idx_a, a), (idx_b, b)| {
                let pct_a = (graph.subtopic_mastery_pct(topic, a) * 10.0).round() as i64;
                let pct_b = (graph.subtopic_mastery_pct(topic, b) * 10.0).round() as i64;
                let vis_a = *self.visits.get(&normalize_key(a)).unwrap_or(&0);
                let vis_b = *self.visits.get(&normalize_key(b)).unwrap_or(&0);
                pct_a
                    .cmp(&pct_b)
                    .then_with(|| vis_a.cmp(&vis_b))
                    .then_with(|| idx_a.cmp(idx_b))
            })
            .map(|(_, s)| s.clone())
            .unwrap_or_else(|| pool[0].clone());

        let chosen_key = normalize_key(&chosen);
        if self.last_subtopic.as_deref().map(normalize_key).as_deref() == Some(chosen_key.as_str())
        {
            self.consecutive_count += 1;
        } else {
            self.last_subtopic = Some(chosen.clone());
            self.consecutive_count = 1;
        }
        *self.visits.entry(chosen_key).or_insert(0) += 1;
        chosen
    }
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

    let fetcher = if opts.offline_no_web_fetch {
        None
    } else {
        ResearchFetcher::new().ok()
    };
    let mut dashboard = LiveDashboard::new();
    let mut scheduler = SubtopicRotationScheduler::new();
    let session_seq = SESSION_SEQ.fetch_add(1, Ordering::Relaxed);
    let session_nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let session_id = format!("s{session_seq}_{session_nanos}");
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
        let subtopic =
            scheduler.select_next_subtopic(graph, &topic, &subtopics, opts.target_mastery_pct);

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

        // 2. Practice & empirically measure outcome (strictly for the chosen `subtopic`)
        let target_concept_id = graph
            .select_concept_for_subtopic(&topic, &subtopic)
            .map(|c| c.id.clone())
            .or_else(|| extracted.first().cloned());

        if let Some(cid) = target_concept_id {
            draw_now(
                &mut dashboard,
                graph,
                cycle,
                &format!("verificando evidencia real de '{subtopic}'..."),
                &drive_badge,
            );

            let practice_runtime = BlenderPracticeRuntime {
                allow_hypothesis_practice: true,
                allow_headless_blender: true,
                headless_blender_override: None,
                bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
            };
            let outcome = verify_causal_hypothesis_real_with_runtime(
                &topic,
                &subtopic,
                &events,
                adapter,
                opts.study_only,
                &practice_runtime,
            );

            let practice_id = format!(
                "session:{session_id}:{}::{}:cycle:{cycle}",
                normalize_key(&topic),
                normalize_key(&subtopic)
            );
            match outcome {
                VerificationOutcome::Verified { evidence } => {
                    if let Ok(upd) = graph.record_practice_outcome_for_node(
                        &practice_id,
                        &cid,
                        Some(&node_id),
                        true,
                        evidence.clone(),
                        None,
                    ) {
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
                    if let Ok(upd) = graph.record_practice_outcome_for_node(
                        &practice_id,
                        &cid,
                        Some(&node_id),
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

    let query = normalize_and_trim_search_query(topic, subtopic, 6);
    match f.discover_general_page_for(topic, subtopic) {
        Ok(mat) => {
            let tokens = extract_top_technical_terms(&mat.text, 6);
            let relevant_hits = count_web_domain_overlap(&mat.text, topic, subtopic);
            if is_web_material_relevant_for_topic(&mat, topic, subtopic) && tokens.len() >= 2 {
                logger::log_info(
                    "engine_v35",
                    &format!(
                        "Fuente real '{}' ('{}') para '{subtopic}' (query='{}', len={}, hits={})",
                        mat.kind,
                        mat.url_or_path,
                        query,
                        mat.text.len(),
                        relevant_hits
                    ),
                );
                events.push(SensoryEvent {
                    timestamp_ms: 0,
                    // Honest visual_diff = 0.0 because a text web fetch is NOT a visual frame delta
                    visual_diff: 0.0,
                    silhouette_bbox: None,
                    motion_vector: [0.0, 0.0],
                    ocr_tokens: tokens,
                    detected_action: Some(format!("{}:{}", mat.kind, mat.url_or_path)),
                    audio_phrase: Some(mat.text.chars().take(160).collect::<String>()),
                    // Honest unverified source confidence (requires real sensory or env verification to raise mastery)
                    confidence: 0.60,
                });
            } else {
                logger::log_warn(
                    "engine_v35",
                    &format!(
                        "Fuente web insuficiente/irrelevante para '{subtopic}' (query='{query}', len={}, hits={}) -> descartada",
                        mat.text.len(),
                        relevant_hits
                    ),
                );
            }
        }
        Err(err) => {
            logger::log_warn(
                "engine_v35",
                &format!(
                    "Fallo fuente web para '{topic}/{subtopic}' (query='{query}'): {err} -> 0 eventos reales"
                ),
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
    pub deform_ops: u64,
    /// Actual count of vertices displaced > 1e-6 by edit/sculpt ops (reported by doto_bridge.py).
    pub deformed_verts: Option<u64>,
    /// Maximum vertex displacement in Blender units reported by doto_bridge.py.
    pub max_deform_disp: Option<f64>,
    pub topology_ops: u64,
    pub base_template: bool,
    pub is_hair: bool,
    pub garment_type: String,
    pub has_custom_shader: Option<bool>,
    pub shader_nodes: Vec<String>,
    pub modifiers: Vec<String>,
    pub materials: Vec<String>,
    pub location: [i64; 3],
    pub dimensions: [i64; 3],
    pub bbox_min: [i64; 3],
    pub bbox_max: [i64; 3],
}

impl BlenderObjectFingerprint {
    /// Canonical name stripped of the `DotoSandbox_` scene-isolation prefix.
    pub fn canonical_name(&self) -> &str {
        self.name
            .strip_prefix("DotoSandbox_")
            .unwrap_or(&self.name)
    }

    /// True ONLY when physical geometry, topology, bounding box, transform, modifiers, materials,
    /// or shader node trees actually changed — strictly IGNORES metadata counters (`sculpt_ops`,
    /// `edit_ops`, `deform_ops`, `topology_ops`, `sculpt_strokes`).
    pub fn has_real_geometric_delta(&self, prev: &Self) -> bool {
        self.obj_type != prev.obj_type
            || self.verts != prev.verts
            || self.faces != prev.faces
            || self.modifiers != prev.modifiers
            || self.materials != prev.materials
            || self.shader_nodes != prev.shader_nodes
            || self.has_custom_shader != prev.has_custom_shader
            || self.location != prev.location
            || self.dimensions != prev.dimensions
            || self.bbox_min != prev.bbox_min
            || self.bbox_max != prev.bbox_max
    }

    /// True if this object is purely an unmodified procedural anatomical base template
    /// (from `load_or_build_anatomical_base`) with NO real vertex displacement,
    /// NO topology edits, NO hair generation, NO garment extraction, and NO custom shader build.
    pub fn is_unmodified_base_template(&self) -> bool {
        // Explicit zero vertex displacement from bridge (e.g. a no-op [0,0,0] transform!)
        // cancels out raw `edit_ops`/`deform_ops` counters when topology did not change.
        let confirmed_zero_vertex_move = self.deformed_verts == Some(0)
            || self.max_deform_disp.is_some_and(|d| d <= 1e-6);
        let has_real_deform_work = if confirmed_zero_vertex_move {
            false
        } else {
            self.edit_ops > 0 || self.deform_ops > 0
        };
        let has_post_base_work = has_real_deform_work
            || self.topology_ops > 0
            || self.is_hair
            || !self.garment_type.is_empty()
            || self.has_custom_shader == Some(true);
        if has_post_base_work {
            return false;
        }
        if self.base_template {
            return true;
        }
        is_base_body_template_name(self.canonical_name()) && self.sculpt_ops <= 4
    }
}

fn is_base_body_template_name(name: &str) -> bool {
    let lower = normalize_key(name);
    let base = lower.split('.').next().unwrap_or(&lower);
    base == "body_mesh"
        || base == "body_head"
        || base == "body_ears"
        || base == "face_lips"
        || base == "face_nose"
        || base.starts_with("face_eyeball")
        || base.starts_with("face_iris")
        || base.starts_with("face_eyelid")
        || base.starts_with("face_lash")
        || base.starts_with("face_brow")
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
        let mut total_vertices = state["total_vertices"]
            .as_u64()
            .or_else(|| state["technical_metrics"]["total_vertices"].as_u64())
            .unwrap_or(0);
        let total_triangles = state["total_triangles"]
            .as_u64()
            .or_else(|| state["technical_metrics"]["total_triangles"].as_u64())
            .unwrap_or(0);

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
                let sculpt_ops = obj["sculpt_ops"]
                    .as_u64()
                    .or_else(|| obj["sculpt_strokes"].as_u64())
                    .unwrap_or(0);
                let edit_ops = obj["edit_ops"].as_u64().unwrap_or(0);
                let deform_ops = obj["deform_ops"].as_u64().unwrap_or(0);
                let deformed_verts = obj.get("deformed_verts").and_then(Value::as_u64);
                let max_deform_disp = obj.get("max_deform_disp").and_then(Value::as_f64);
                let topology_ops = obj["topology_ops"].as_u64().unwrap_or(0);
                let base_template = obj["base_template"].as_bool().unwrap_or(false);
                let is_hair = obj["is_hair"].as_bool().unwrap_or(false);
                let garment_type = obj["garment_type"]
                    .as_str()
                    .unwrap_or("")
                    .trim()
                    .to_string();
                let has_custom_shader = obj.get("has_custom_shader").and_then(Value::as_bool);
                let mut shader_nodes: Vec<String> = obj["shader_nodes"]
                    .as_array()
                    .map(|sn| {
                        sn.iter()
                            .filter_map(|v| v.as_str().map(str::to_string))
                            .collect()
                    })
                    .unwrap_or_default();
                shader_nodes.sort();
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
                let bbox_min = quantize_vec3(&obj["bbox_min"]);
                let bbox_max = quantize_vec3(&obj["bbox_max"]);

                objects.insert(
                    name.to_string(),
                    BlenderObjectFingerprint {
                        name: name.to_string(),
                        obj_type,
                        verts,
                        faces,
                        sculpt_ops,
                        edit_ops,
                        deform_ops,
                        deformed_verts,
                        max_deform_disp,
                        topology_ops,
                        base_template,
                        is_hair,
                        garment_type,
                        has_custom_shader,
                        shader_nodes,
                        modifiers,
                        materials,
                        location,
                        dimensions,
                        bbox_min,
                        bbox_max,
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
/// Uses whole-word matching to prevent substring collisions (`"cara"` in `"caracteristicas"`, `"pie"` in `"pieza"`).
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
        "proporciones",
        "canon",
        "torso",
        "espalda",
        "mano",
        "manos",
        "dedo",
        "dedos",
        "pie",
        "pies",
        "extremidad",
        "extremidades",
        "cuerpo",
        "ojo",
        "ojos",
        "nariz",
        "boca",
        "oreja",
        "orejas",
        "escultura",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&s, kw))
}

/// Detects generic unedited primitives (`Cube`, `Sphere`, `UVSphere`, `Icosphere`, `Cylinder`, `Plane`, etc.)
/// that carry zero real sculpting or topology-editing work.
/// Core.3.6.5-lab: metadata counters (`sculpt_ops`/`edit_ops`) alone NEVER exempt a generic primitive
/// unless real geometry density or deform/sculpt modifiers back it up.
pub fn is_generic_unedited_primitive(obj: &BlenderObjectFingerprint) -> bool {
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
            || up.contains("SUBSURF")
    });

    if has_primitive_name {
        // Generic primitive names require real high-density topology (> 512 verts) AND modifiers to be considered edited
        let has_real_sculpted_mesh = obj.verts > 512 && has_sculpt_or_deform_mod;
        return !has_real_sculpted_mesh;
    }

    // Named anatomical/authored meshes: allow if high-density OR backed by real modifiers (or curve geometry)
    if obj.obj_type == "CURVE" {
        return false;
    }
    obj.obj_type == "MESH" && obj.verts <= 512 && !has_sculpt_or_deform_mod
}

/// Strict v3.6.5 Blender practice verifier (backward-compatible wrapper assuming all operations succeeded).
pub fn verify_blender_practice_delta(
    before_state: &Value,
    after_state: &Value,
    action_executed: bool,
    subtopic: &str,
) -> VerificationOutcome {
    verify_blender_practice_delta_checked(
        before_state,
        after_state,
        action_executed,
        true,
        None,
        subtopic,
    )
}

/// Discipline classification for strict per-subtopic Blender evidence gating (`Core.3.6.6-lab`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BlenderDiscipline {
    Hair,
    Topology,
    Shaders,
    Garment,
    Anatomy,
    General3d,
}

fn classify_blender_discipline(subtopic: &str) -> BlenderDiscipline {
    let s = normalize_key(subtopic);
    if [
        "cabello", "pelo", "hair", "mechon", "mechones", "curva", "curvas", "bezier",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&s, kw))
    {
        return BlenderDiscipline::Hair;
    }
    if [
        "topologia",
        "edge",
        "edges",
        "loop",
        "loops",
        "retopo",
        "retopologia",
        "quad",
        "quads",
        "subdiv",
        "subdivision",
        "remesh",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&s, kw))
    {
        return BlenderDiscipline::Topology;
    }
    if [
        "shader",
        "shaders",
        "material",
        "materiales",
        "toon",
        "cel",
        "pbr",
        "textura",
        "texturas",
        "iluminacion",
        "nodo",
        "nodos",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&s, kw))
    {
        return BlenderDiscipline::Shaders;
    }
    if [
        "ropa",
        "vestuario",
        "prenda",
        "prendas",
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
        "armadura",
        "armaduras",
        "garment",
        "garments",
        "pliegue",
        "pliegues",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&s, kw))
    {
        return BlenderDiscipline::Garment;
    }
    if is_anatomical_subtopic(subtopic) {
        return BlenderDiscipline::Anatomy;
    }
    BlenderDiscipline::General3d
}

fn is_dedicated_hair_object(obj: &BlenderObjectFingerprint) -> bool {
    if obj.is_unmodified_base_template() {
        return false;
    }
    if obj.is_hair || obj.obj_type == "CURVE" {
        return true;
    }
    let cname = normalize_key(obj.canonical_name());
    ["hair", "cabello", "pelo", "bangs", "mechon", "strand", "twintail", "ponytail"]
        .iter()
        .any(|kw| cname.contains(kw))
}

fn is_dedicated_garment_object(obj: &BlenderObjectFingerprint) -> bool {
    if obj.is_unmodified_base_template() {
        return false;
    }
    if !obj.garment_type.is_empty() {
        return true;
    }
    let cname = normalize_key(obj.canonical_name());
    ["garment", "skirt", "falda", "shirt", "camiseta", "pants", "pantalon", "cape", "capa", "boot", "armor", "glove", "vestido"]
        .iter()
        .any(|kw| cname.contains(kw))
}

fn has_real_shader_evidence(obj: &BlenderObjectFingerprint) -> bool {
    if let Some(flag) = obj.has_custom_shader {
        return flag;
    }
    let has_non_default_mat = obj.materials.iter().any(|m| {
        let clean = m.strip_prefix("DotoSandbox_").unwrap_or(m);
        let lo = clean.to_ascii_lowercase();
        !lo.is_empty() && lo != "material" && lo != "default" && lo != "dots"
    });
    if !has_non_default_mat {
        return false;
    }
    let has_node = obj.shader_nodes.iter().any(|n| {
        n.contains("ShaderNodeBsdfPrincipled")
            || n.contains("ShaderNodeShaderToRGB")
            || n.contains("ShaderNodeValToRGB")
            || n.contains("ShaderNodeBsdfDiffuse")
            || n.contains("ShaderNodeMixShader")
            || n.contains("ShaderNodeEmission")
            || n.contains("ShaderNodeBsdfGlossy")
            || n.starts_with("ShaderNodeTex")
    });
    if has_node {
        return true;
    }
    obj.materials.iter().any(|m| {
        let clean = m.strip_prefix("DotoSandbox_").unwrap_or(m);
        let lo = clean.to_ascii_lowercase();
        lo.starts_with("dotopbr_")
            || lo.starts_with("dototoon_")
            || lo.contains("toon")
            || lo.contains("shader")
            || lo.contains("cel")
            || lo.contains("pbr")
    })
}

fn has_real_topology_evidence(
    obj: &BlenderObjectFingerprint,
    before_fp: &BlenderSceneFingerprint,
) -> bool {
    if obj.is_unmodified_base_template() {
        return false;
    }
    if obj.topology_ops > 0 {
        return true;
    }
    if let Some(prev) = before_fp.objects.get(&obj.name) {
        if obj.verts > prev.verts && obj.faces > prev.faces {
            return true;
        }
    }
    let has_topo_mod = obj.modifiers.iter().any(|m| {
        let up = m.to_ascii_uppercase();
        up.contains("SUBSURF")
            || up.contains("MIRROR")
            || up.contains("REMESH")
            || up.contains("BEVEL")
            || up.contains("MULTIRES")
    });
    !obj.base_template
        && !is_base_body_template_name(obj.canonical_name())
        && obj.edit_ops > 0
        && has_topo_mod
}

/// Strict v3.6.6-lab discipline-specific Blender evidence gate:
/// Creating ONLY the generic anatomical base body (`load_or_build_anatomical_base`) MUST NEVER
/// accredit specialized disciplines (`cabello`, `topologia`, `anatomia`, `shaders`, `ropa/falda`).
fn check_discipline_specific_evidence(
    discipline: BlenderDiscipline,
    subtopic: &str,
    changed_objects: &[&BlenderObjectFingerprint],
    non_primitive_changed: &[&BlenderObjectFingerprint],
    before_fp: &BlenderSceneFingerprint,
) -> Option<String> {
    match discipline {
        BlenderDiscipline::Hair => {
            if !non_primitive_changed.iter().any(|o| is_dedicated_hair_object(o)) {
                return Some(format!(
                    "evidencia de cabello ausente para '{subtopic}': requiere curvas Bezier/mechones o mallas dedicadas de cabello (cuerpo base solo -> +0%)"
                ));
            }
        }
        BlenderDiscipline::Topology => {
            if !non_primitive_changed
                .iter()
                .any(|o| has_real_topology_evidence(o, before_fp))
            {
                return Some(format!(
                    "evidencia topologica ausente para '{subtopic}': requiere operaciones topologicas verificables (loop_cut/subdivision/remesh con incremento de quads, no solo cuerpo base -> +0%)"
                ));
            }
        }
        BlenderDiscipline::Shaders => {
            if !changed_objects.iter().any(|o| has_real_shader_evidence(o)) {
                return Some(format!(
                    "evidencia de shaders/materiales ausente para '{subtopic}': requiere creacion/modificacion real de nodos de shader (node_tree/Principled/Toon distinto del material por defecto, no solo cuerpo base -> +0%)"
                ));
            }
        }
        BlenderDiscipline::Garment => {
            if !non_primitive_changed
                .iter()
                .any(|o| is_dedicated_garment_object(o))
            {
                return Some(format!(
                    "evidencia de prenda/vestuario ausente para '{subtopic}': requiere geometria de prenda real (create_fitted_garment, no solo cuerpo base -> +0%)"
                ));
            }
        }
        BlenderDiscipline::Anatomy => {
            // Base body alone without post-base sculpting/deforming or bespoke anatomical substructures -> NoEvidence!
            let post_base_anatomy: Vec<&&BlenderObjectFingerprint> = non_primitive_changed
                .iter()
                .filter(|o| !o.is_unmodified_base_template())
                .collect();
            if post_base_anatomy.is_empty() {
                return Some(format!(
                    "evidencia anatomica especializada ausente para '{subtopic}': cuerpo base sin deformacion ni esculpido anatomico diferenciado no acredita progreso (+0%)"
                ));
            }
            let distinct_substructures = non_primitive_changed.len();
            let has_real_dense_topology = post_base_anatomy
                .iter()
                .any(|o| o.verts >= 800 && !o.modifiers.is_empty());
            if distinct_substructures < 2 && !has_real_dense_topology {
                return Some(format!(
                    "evidencia anatomica insuficiente para '{subtopic}': requiere >=2 sub-estructuras reales diferenciadas o topologia densa modificada (+0%)"
                ));
            }
        }
        BlenderDiscipline::General3d => {}
    }
    None
}

/// Full Core.3.6.6-lab Blender practice verifier:
/// 1. If ANY modeling operation in the sequence failed (`all_operations_succeeded == false`) ->
///    immediately returns `VerificationOutcome::Failed` (NEVER `Verified`!).
/// 2. Metadata/counter-only changes (`sculpt_ops`, `sculpt_strokes`, `edit_ops`) without real
///    geometry/topology/bbox/modifier/material/shader delta -> strictly `VerificationOutcome::NoEvidence` (`0%`).
/// 3. Untouched default Cube or generic unedited primitive -> strictly `VerificationOutcome::NoEvidence` (`0%`).
/// 4. Discipline-specific evidence gate (`cabello`, `topologia`, `anatomia`, `shaders`, `vestuario`):
///    generating ONLY the anatomical base body without discipline-specific geometry/nodes -> `NoEvidence` (`0%`).
pub fn verify_blender_practice_delta_checked(
    before_state: &Value,
    after_state: &Value,
    action_executed: bool,
    all_operations_succeeded: bool,
    failed_op_detail: Option<&str>,
    subtopic: &str,
) -> VerificationOutcome {
    if !all_operations_succeeded {
        let detail = failed_op_detail.unwrap_or("operacion de modelado fallo en Blender");
        return VerificationOutcome::Failed {
            evidence: format!(
                "operacion de practica fallida en Blender para '{subtopic}': {detail}"
            ),
            correction: format!(
                "corregir parametros/precondiciones de la operacion fallida en '{subtopic}' antes de re-intentar"
            ),
        };
    }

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

    let added_objects: Vec<&BlenderObjectFingerprint> = after_fp
        .objects
        .iter()
        .filter(|(k, _)| !before_fp.objects.contains_key(*k))
        .map(|(_, v)| v)
        .filter(|o| !matches!(o.obj_type.as_str(), "CAMERA" | "LIGHT" | "EMPTY"))
        .collect();
    // STRICT Core.3.6.5+/3.6.6-lab: compare ONLY physical geometry/bbox/modifiers/materials/shaders (NEVER counters!)
    let modified_objects: Vec<&BlenderObjectFingerprint> = after_fp
        .objects
        .iter()
        .filter(|(k, v)| {
            before_fp
                .objects
                .get(*k)
                .map(|prev| v.has_real_geometric_delta(prev))
                .unwrap_or(false)
        })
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
                "sin cambios reales de geometria/topologia/bbox en Blender para '{subtopic}' (contadores de metadatos por si solos no cuentan -> +0%)"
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

    // Strict v3.6.6-lab discipline-specific gate (base body alone MUST return NoEvidence!)
    let discipline = classify_blender_discipline(subtopic);
    if let Some(rejection_reason) = check_discipline_specific_evidence(
        discipline,
        subtopic,
        &changed_objects,
        &non_primitive_changed,
        &before_fp,
    ) {
        return VerificationOutcome::NoEvidence {
            reason: rejection_reason,
        };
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

/// Configuration controlling real Blender practice execution (Live IPC + real Headless `--background`).
#[derive(Debug, Clone)]
pub struct BlenderPracticeRuntime {
    /// When `true`, allows practicing a subtopic already tracked in the causal graph even if web
    /// sources failed during the current cycle (still requires a genuine geometric Blender delta!).
    pub allow_hypothesis_practice: bool,
    /// When `true` and Live IPC is offline, runs real `blender --background --python bridge/doto_bridge.py`
    /// if a real Blender executable is found via `BLENDER_PATH`, standard Windows folders, or `PATH`.
    pub allow_headless_blender: bool,
    /// Optional explicit Blender binary override (useful for deterministic testing).
    pub headless_blender_override: Option<PathBuf>,
    /// Path to `bridge/doto_bridge.py` used for real headless execution.
    pub bridge_script_path: PathBuf,
}

impl Default for BlenderPracticeRuntime {
    fn default() -> Self {
        Self {
            allow_hypothesis_practice: true,
            allow_headless_blender: true,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        }
    }
}

/// Identifies domains that strictly do NOT belong to Blender / 3D character art
/// (networking, protocols, systems, programming, hardware, history, humanities, math, sciences).
/// Uses whole-word / phrase boundary matching so `"ropa"` NEVER matches inside `"europa"`.
pub fn is_non_3d_domain(topic: &str, subtopic: &str) -> bool {
    if is_programming_topic(topic, subtopic) {
        return true;
    }
    let combined = format!("{} {}", normalize_key(topic), normalize_key(subtopic));
    let non_3d_terms = [
        "redes",
        "red",
        "red de computadoras",
        "networking",
        "network",
        "enrutamiento",
        "routing",
        "protocolo",
        "protocolos",
        "firewall",
        "socket",
        "sockets",
        "switch",
        "router",
        "subred",
        "subnet",
        "ethernet",
        "wifi",
        "linux",
        "sistemas operativos",
        "servidor",
        "docker",
        "kubernetes",
        "tcp",
        "udp",
        "ip",
        "ipv4",
        "ipv6",
        "osi",
        "vlan",
        "dns",
        "dhcp",
        "http",
        "https",
        "bgp",
        "ospf",
        "lan",
        "wan",
        "nat",
        "vpn",
        "hardware",
        "procesador",
        "ram",
        "motherboard",
        "placa base",
        "base de datos",
        "sql",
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
        "derecho",
        "politica",
        "sociologia",
        "psicologia",
        "biologia",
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
        "astronomia",
        "algebra",
        "calculo",
        "matematica",
        "matematicas",
        "fisica",
        "quimica",
        "economia",
        "finanzas",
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
    ];
    non_3d_terms
        .iter()
        .any(|kw| contains_word_or_phrase(&combined, kw))
}

pub fn is_blender_or_3d_topic(topic: &str, subtopic: &str) -> bool {
    let combined = format!("{} {}", normalize_key(topic), normalize_key(subtopic));
    let explicit_blender_or_3d = contains_word_or_phrase(&combined, "blender")
        || contains_word_or_phrase(&combined, "3d");

    // Strictly reject non-3D domains (e.g. `topologia de redes`, `historia de europa`, `rust`)
    // unless explicitly requesting Blender/3D.
    if is_non_3d_domain(topic, subtopic) && !explicit_blender_or_3d {
        return false;
    }

    let explicit_3d_core = [
        "blender",
        "3d",
        "modelado",
        "escultura",
        "sculpt",
        "rigging",
        "toon",
        "cel shading",
        "edge loop",
        "edge loops",
        "retopo",
        "retopologia",
        "subsurf",
        "bmesh",
        "malla",
        "mallas",
        "mesh",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&combined, kw));
    if explicit_3d_core {
        return true;
    }

    // Character art / anatomy / garments using strict whole-word boundaries (NEVER `"ropa"` in `"europa"`!)
    let art_3d_markers = [
        "anatomia",
        "craneo",
        "rostro",
        "cabello",
        "vestuario",
        "falda",
        "faldas",
        "prenda",
        "prendas",
        "garment",
        "garments",
        "ropa",
        "shader",
        "shaders",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&combined, kw));
    if art_3d_markers {
        return true;
    }

    // Ambiguous terms (`topologia`, `proporcion`) NEVER trigger Blender without explicit 3D context!
    false
}

/// Strictly real verification gate for normal mode (`aprende <tema>`):
/// - Preserves backward-compatible signature while delegating to [`verify_causal_hypothesis_real_with_runtime`].
pub fn verify_causal_hypothesis_real(
    topic: &str,
    subtopic: &str,
    events: &[SensoryEvent],
    adapter: Option<&dyn ToolAdapter>,
    study_only: bool,
) -> VerificationOutcome {
    let runtime = BlenderPracticeRuntime {
        allow_hypothesis_practice: !events.is_empty(),
        allow_headless_blender: false,
        headless_blender_override: None,
        bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
    };
    verify_causal_hypothesis_real_with_runtime(
        topic,
        subtopic,
        events,
        adapter,
        study_only,
        &runtime,
    )
}

/// Execution mode controlling scene isolation in Blender (`Core.3.6.5-lab`):
/// - `LiveIpcSandbox`: NEVER invokes destructive `reset_scene` on the user's open scene; uses
///   an isolated `Doto_Practice_Sandbox` scene and restores the user's active scene afterward.
/// - `HeadlessEphemeral`: permitted to use `reset_scene` ONLY inside disposable `--background` instances.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BlenderExecutionMode {
    LiveIpcSandbox,
    HeadlessEphemeral,
}

/// Full Core.3.6.5-lab verification gate supporting:
/// 1. Real Blender Live IPC (`blender_live_ipc`) inside an isolated `Doto_Practice_Sandbox` scene
///    (NEVER calls `reset_scene` on the user's scene, and fails immediately on any operation error!).
/// 2. Real Headless Blender (`blender --background --factory-startup --python bridge/doto_bridge.py`)
///    when Live IPC is offline and a real Blender executable exists (`BLENDER_PATH` / standard paths / `PATH`).
/// 3. Strict `VerificationOutcome::NoEvidence` (`0.0%`) when neither IPC nor Blender binary exists
///    (with a single clear non-spammy notice), or whenever geometry is only default Cube / generic primitive / counter-only.
pub fn verify_causal_hypothesis_real_with_runtime(
    topic: &str,
    subtopic: &str,
    events: &[SensoryEvent],
    adapter: Option<&dyn ToolAdapter>,
    study_only: bool,
    runtime: &BlenderPracticeRuntime,
) -> VerificationOutcome {
    // 1. Real external Blender practice verification (Live IPC sandbox first, then ephemeral Headless Blender)
    if !study_only && is_blender_or_3d_topic(topic, subtopic) {
        let can_practice = runtime.allow_hypothesis_practice || !events.is_empty();

        // 1A. Live Interactive Blender IPC (`127.0.0.1:8765`) — STRICTLY NON-DESTRUCTIVE SANDBOX
        if let Some(tool) = adapter.filter(|t| t.is_online()) {
            let ops = build_blender_practice_sequence_for_mode(
                topic,
                subtopic,
                BlenderExecutionMode::LiveIpcSandbox,
            );
            if !can_practice || ops.is_empty() {
                let before_state = tool.invoke("get_scene_state", json!({})).unwrap_or_else(|_| json!({}));
                return verify_blender_practice_delta(&before_state, &before_state, false, subtopic);
            }

            // Enter dedicated isolated practice scene BEFORE capturing before_state (NEVER touches user scene!)
            let sandbox_enter = tool.invoke(
                "enter_practice_sandbox",
                json!({ "scene_name": "Doto_Practice_Sandbox", "add_sun_light": true }),
            );
            if let Err(e) = sandbox_enter {
                return VerificationOutcome::Failed {
                    evidence: format!(
                        "No se pudo abrir escena sandbox aislada en Blender IPC para '{subtopic}': {e}"
                    ),
                    correction: "verificar que bridge/doto_bridge.py este actualizado con enter_practice_sandbox"
                        .to_string(),
                };
            }

            let before_state = match tool.invoke("get_scene_state", json!({})) {
                Ok(st) => st,
                Err(e) => {
                    let _ = tool.invoke("exit_practice_sandbox", json!({}));
                    return VerificationOutcome::NoEvidence {
                        reason: format!(
                            "ToolAdapter '{}' no pudo leer estado inicial del sandbox: {e}",
                            tool.adapter_name()
                        ),
                    };
                }
            };

            let mut executed = 0usize;
            for (method, params) in &ops {
                // Hard guardrail: NEVER invoke `reset_scene` on live IPC!
                if *method == "reset_scene" {
                    let _ = tool.invoke("exit_practice_sandbox", json!({}));
                    return VerificationOutcome::Failed {
                        evidence: "Bloqueado reset_scene destructivo en modo live IPC".to_string(),
                        correction: "usar exclusivamente Doto_Practice_Sandbox en modo live IPC"
                            .to_string(),
                    };
                }
                match tool.invoke(method, params.clone()) {
                    Ok(resp) => {
                        let explicit_false = resp.get("ok").and_then(Value::as_bool) == Some(false);
                        let explicit_err = resp.get("error").and_then(Value::as_str);
                        if explicit_false || explicit_err.is_some() {
                            let detail = explicit_err.unwrap_or("respuesta ok=false en Blender IPC");
                            let _ = tool.invoke("exit_practice_sandbox", json!({}));
                            return verify_blender_practice_delta_checked(
                                &before_state,
                                &before_state,
                                executed > 0,
                                false,
                                Some(&format!("{method}: {detail}")),
                                subtopic,
                            );
                        }
                        executed += 1;
                    }
                    Err(e) => {
                        let _ = tool.invoke("exit_practice_sandbox", json!({}));
                        return verify_blender_practice_delta_checked(
                            &before_state,
                            &before_state,
                            executed > 0,
                            false,
                            Some(&format!("{method}: {e}")),
                            subtopic,
                        );
                    }
                }
            }

            let after_state = match tool.invoke("get_scene_state", json!({})) {
                Ok(st) => st,
                Err(e) => {
                    let _ = tool.invoke("exit_practice_sandbox", json!({}));
                    return VerificationOutcome::NoEvidence {
                        reason: format!(
                            "ToolAdapter '{}' no pudo leer estado posterior del sandbox: {e}",
                            tool.adapter_name()
                        ),
                    };
                }
            };

            let _ = tool.invoke("exit_practice_sandbox", json!({}));
            return verify_blender_practice_delta_checked(
                &before_state,
                &after_state,
                executed > 0,
                true,
                None,
                subtopic,
            );
        }

        // 1B. Real Ephemeral Headless Blender fallback (`blender --background --python bridge/doto_bridge.py`)
        let ops = build_blender_practice_sequence_for_mode(
            topic,
            subtopic,
            BlenderExecutionMode::HeadlessEphemeral,
        );
        if can_practice && !ops.is_empty() {
            let blender_exe = if let Some(ref custom) = runtime.headless_blender_override {
                if custom.is_file() {
                    Some(custom.clone())
                } else {
                    None
                }
            } else if runtime.allow_headless_blender {
                discover_blender()
            } else {
                None
            };

            if let Some(exe) = blender_exe {
                if runtime.bridge_script_path.is_file() {
                    match run_headless_blender_practice(&exe, &runtime.bridge_script_path, &ops) {
                        Ok(res) => {
                            return verify_blender_practice_delta_checked(
                                &res.before_state,
                                &res.after_state,
                                res.actions_executed > 0,
                                res.all_operations_succeeded,
                                res.failed_detail.as_deref(),
                                subtopic,
                            );
                        }
                        Err(err) => {
                            logger::log_warn(
                                "engine_v35",
                                &format!("Blender headless fallo en '{subtopic}': {err}"),
                            );
                            return VerificationOutcome::Failed {
                                evidence: format!(
                                    "Blender headless fallo al ejecutar practica en '{subtopic}': {err}"
                                ),
                                correction: format!(
                                    "revisar instalacion/bridge de Blender headless para '{subtopic}'"
                                ),
                            };
                        }
                    }
                }
            } else {
                emit_no_blender_notice_once();
                return VerificationOutcome::NoEvidence {
                    reason: format!(
                        "Blender IPC offline y sin ejecutable de Blender disponible para '{subtopic}' (define BLENDER_PATH o abre Blender con doto_start.ps1 -> +0%)"
                    ),
                };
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
/// Uses whole-word boundaries so `"portrait"` (`trait`), `"crustaceo"` (`rust`), `"encargo"` (`cargo`),
/// or `"decoder"` (`code`) NEVER false-match programming!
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
        "lifetimes",
        "trait",
        "traits",
        "compilador",
        "compiladores",
        "algoritmo",
        "algoritmos",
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
    .any(|kw| contains_word_or_phrase(&combined, kw))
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

fn emit_no_blender_notice_once() {
    if !WARNED_NO_BLENDER_ONCE.swap(true, Ordering::SeqCst) {
        let msg = "AVISO: Blender IPC esta offline y no se encontro un binario de Blender en BLENDER_PATH/PATH. Para practicar 3D real, inicia con doto_start.ps1 o configura BLENDER_PATH en .env.";
        logger::log_warn("engine_v35", msg);
        eprintln!("[blender] {msg}");
    }
}

/// Default safe practice sequence builder (defaults to non-destructive `LiveIpcSandbox` — NEVER emits `reset_scene`!).
pub fn build_blender_practice_sequence(topic: &str, subtopic: &str) -> Vec<(&'static str, Value)> {
    build_blender_practice_sequence_for_mode(topic, subtopic, BlenderExecutionMode::LiveIpcSandbox)
}

/// Builds a genuine, structured multi-step Blender modeling practice sequence tailored to `subtopic`
/// and execution mode (`LiveIpcSandbox` vs `HeadlessEphemeral`):
/// - `LiveIpcSandbox`: NEVER emits `reset_scene` (runs inside isolated `Doto_Practice_Sandbox` scene).
/// - `HeadlessEphemeral`: may emit `reset_scene` ONLY inside disposable `--background` instances.
/// - Distinct sequences for `topologia` (loop_cut + SUBSURF quad subdivision) vs `proporciones`
///   (canon scaling & bounding-box proportion checks) vs `ropa`/`falda` (strict bridge JSON contract
///   `garment_type`, `vertex_groups`, `length_rel`).
pub fn build_blender_practice_sequence_for_mode(
    topic: &str,
    subtopic: &str,
    mode: BlenderExecutionMode,
) -> Vec<(&'static str, Value)> {
    let combined = format!("{} {}", normalize_key(topic), normalize_key(subtopic));
    let sub = normalize_key(subtopic);
    let style =
        if combined.contains("anime") || combined.contains("estilizado") || combined.contains("toon")
        {
            "stylized_anime"
        } else {
            "semi_realistic_pbr"
        };
    let base_height = if style == "stylized_anime" { 1.60 } else { 1.68 };
    let base_params = json!({
        "style": style,
        "gender": "female",
        "total_height": base_height,
        "head_to_body_ratio": if style == "stylized_anime" { 6.3 } else { 7.2 },
        "chin_sharpness": if style == "stylized_anime" { 0.62 } else { 0.35 },
        "jaw_width": 0.92,
        "shoulder_width": 0.96,
        "waist_ratio": 0.72,
        "hip_ratio": 1.02
    });

    let mut ops: Vec<(&'static str, Value)> = Vec::new();
    if mode == BlenderExecutionMode::HeadlessEphemeral {
        ops.push((
            "reset_scene",
            json!({ "keep_lights_cam": true, "add_sun_light": true }),
        ));
    }
    ops.push(("load_or_build_anatomical_base", base_params));

    let garment_keywords = [
        "ropa",
        "vestuario",
        "prenda",
        "prendas",
        "falda",
        "faldas",
        "skirt",
        "skirts",
        "camiseta",
        "camisetas",
        "shirt",
        "pantalon",
        "pantalones",
        "pants",
        "vestido",
        "vestidos",
        "dress",
        "capa",
        "capas",
        "cape",
        "armadura",
        "armaduras",
        "armor",
        "garment",
        "garments",
        "pliegue",
        "pliegues",
    ];
    let sub_is_garment = garment_keywords
        .iter()
        .any(|kw| contains_word_or_phrase(&sub, kw));
    let topic_is_garment = garment_keywords
        .iter()
        .any(|kw| contains_word_or_phrase(&combined, kw));
    let sub_is_shader = [
        "shader",
        "shaders",
        "material",
        "materiales",
        "toon",
        "cel",
        "pbr",
        "iluminacion",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&sub, kw));
    let sub_is_topology = [
        "topologia",
        "edge",
        "edges",
        "loop",
        "loops",
        "retopo",
        "retopologia",
        "quad",
        "quads",
        "subdiv",
        "subdivision",
    ]
    .iter()
    .any(|kw| contains_word_or_phrase(&sub, kw));
    let sub_is_other_explicit_discipline = sub_is_shader
        || sub_is_topology
        || [
            "craneo",
            "rostro",
            "cara",
            "cabeza",
            "facial",
            "torso",
            "espalda",
            "hombro",
            "hombros",
            "cintura",
            "extremidad",
            "extremidades",
            "mano",
            "manos",
            "brazo",
            "brazos",
            "pierna",
            "piernas",
            "pie",
            "pies",
        ]
        .iter()
        .any(|kw| contains_word_or_phrase(&sub, kw));
    let is_garment_goal = sub_is_garment || (topic_is_garment && !sub_is_other_explicit_discipline);

    if ["cabello", "pelo", "curva", "curvas", "bezier"]
        .iter()
        .any(|kw| contains_word_or_phrase(&sub, kw))
    {
        ops.push((
            "create_layered_hair",
            json!({
                "main_style": "long_layered_split",
                "strand_count": 14,
                "length": 0.52,
                "bangs_style": "center_part",
                "volume": 1.0
            }),
        ));
    } else if is_garment_goal {
        // Strict bridge contract: `garment_type`, `vertex_groups`, `length_rel`
        if contains_word_or_phrase(&combined, "falda")
            || contains_word_or_phrase(&combined, "faldas")
            || contains_word_or_phrase(&combined, "skirt")
            || contains_word_or_phrase(&sub, "pliegue")
            || contains_word_or_phrase(&sub, "pliegues")
        {
            let (flare, pleats, len_rel, thick) = if contains_word_or_phrase(&sub, "pliegue")
                || contains_word_or_phrase(&sub, "pliegues")
                || contains_word_or_phrase(&sub, "caida")
            {
                (0.58, 20, 0.56, 0.008)
            } else if contains_word_or_phrase(&sub, "ajuste")
                || contains_word_or_phrase(&sub, "grosor")
            {
                (0.42, 16, 0.48, 0.011)
            } else {
                (0.45, 16, 0.52, 0.008)
            };
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_skirt_garment",
                    "garment_type": "pleated_skirt",
                    "vertex_groups": ["hips_pelvis"],
                    "length_rel": len_rel,
                    "flare": flare,
                    "pleat_count": pleats,
                    "thickness": thick
                }),
            ));
        } else if contains_word_or_phrase(&combined, "pantalon")
            || contains_word_or_phrase(&combined, "pantalones")
            || contains_word_or_phrase(&combined, "pants")
        {
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_pants_garment",
                    "garment_type": "pants",
                    "vertex_groups": ["hips_pelvis", "thighs", "calves"],
                    "length_rel": 0.85,
                    "thickness": 0.008
                }),
            ));
        } else if contains_word_or_phrase(&combined, "capa")
            || contains_word_or_phrase(&combined, "capas")
            || contains_word_or_phrase(&combined, "cape")
        {
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_cape_garment",
                    "garment_type": "cape_mantle",
                    "vertex_groups": ["torso_upper"],
                    "length_rel": 0.65,
                    "flare": 0.55,
                    "thickness": 0.009
                }),
            ));
        } else if contains_word_or_phrase(&combined, "armadura")
            || contains_word_or_phrase(&combined, "armaduras")
            || contains_word_or_phrase(&combined, "armor")
        {
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_armor_garment",
                    "garment_type": "armor",
                    "vertex_groups": ["torso_upper"],
                    "length_rel": 0.50,
                    "thickness": 0.012
                }),
            ));
        } else if contains_word_or_phrase(&combined, "camiseta")
            || contains_word_or_phrase(&combined, "camisetas")
            || contains_word_or_phrase(&combined, "shirt")
        {
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_top_garment",
                    "garment_type": "fitted_top",
                    "vertex_groups": ["torso_upper"],
                    "length_rel": 0.48,
                    "thickness": 0.008
                }),
            ));
        } else {
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_top_garment",
                    "garment_type": "fitted_top",
                    "vertex_groups": ["torso_upper"],
                    "length_rel": 0.48,
                    "thickness": 0.008
                }),
            ));
            ops.push((
                "create_fitted_garment",
                json!({
                    "name": "practice_skirt_garment",
                    "garment_type": "pleated_skirt",
                    "vertex_groups": ["hips_pelvis"],
                    "length_rel": 0.52,
                    "flare": 0.45,
                    "thickness": 0.008
                }),
            ));
        }
    } else if sub_is_shader {
        ops.push((
            "apply_style_materials",
            json!({
                "style": style,
                "palette": {
                    "skin": "#F2CFC0",
                    "hair": "#C8D0E4",
                    "eyes": "#5B9A72",
                    "outfit_primary": "#E8EBF2",
                    "accent": "#D4AE52"
                }
            }),
        ));
        ops.push(("setup_studio_presentation", json!({ "style": style })));
    } else if sub_is_topology {
        // Dedicated TOPOLOGY practice: real edge-loop cuts + quad subdivision modifier applied
        ops.push((
            "edit_mesh_region",
            json!({
                "name": "body_head",
                "operation": "loop_cut",
                "zone": "cheeks",
                "cuts": 2,
                "falloff": 0.30
            }),
        ));
        ops.push((
            "add_modifier",
            json!({
                "name": "body_mesh",
                "modifier_type": "SUBSURF",
                "modifier_name": "TopologySubsurf",
                "levels": 1,
                "render_levels": 2
            }),
        ));
        ops.push((
            "apply_modifier",
            json!({
                "name": "body_mesh",
                "modifier_name": "TopologySubsurf"
            }),
        ));
    } else if sub.contains("craneo")
        || sub.contains("rostro")
        || sub.contains("cara")
        || sub.contains("cabeza")
        || sub.contains("facial")
    {
        ops.push((
            "sculpt_deform",
            json!({
                "name": "body_head",
                "zone": "cheeks",
                "brush": "scale",
                "value": [1.03, 0.98, 1.0],
                "falloff": 0.26
            }),
        ));
        ops.push((
            "sculpt_deform",
            json!({
                "name": "body_head",
                "zone": "chin",
                "brush": "grab",
                "value": [0.0, -0.004, -0.003],
                "falloff": 0.22
            }),
        ));
    } else if sub.contains("torso")
        || sub.contains("espalda")
        || sub.contains("hombro")
        || sub.contains("cintura")
    {
        ops.push((
            "edit_mesh_region",
            json!({
                "name": "body_mesh",
                "operation": "scale",
                "z_min": 0.56,
                "z_max": 0.80,
                "value": [1.03, 1.02, 1.0],
                "falloff": 0.16
            }),
        ));
        ops.push((
            "sculpt_deform",
            json!({
                "name": "body_mesh",
                "brush": "pinch",
                "z_min": 0.55,
                "z_max": 0.63,
                "strength": 0.12,
                "falloff": 0.12
            }),
        ));
    } else if sub.contains("extremidad")
        || sub.contains("mano")
        || sub.contains("brazo")
        || sub.contains("pierna")
        || sub.contains("pie")
    {
        ops.push((
            "edit_mesh_region",
            json!({
                "name": "body_mesh",
                "operation": "scale",
                "z_min": 0.05,
                "z_max": 0.45,
                "value": [0.98, 1.02, 1.0],
                "falloff": 0.16
            }),
        ));
        ops.push((
            "sculpt_deform",
            json!({
                "name": "body_mesh",
                "brush": "scale",
                "x_abs_min": 0.45,
                "x_abs_max": 1.0,
                "z_min": 0.48,
                "z_max": 0.78,
                "value": [0.97, 0.97, 1.01],
                "falloff": 0.14
            }),
        ));
    } else {
        // Dedicated PROPORTIONS & CANON practice: calibrate shoulder/torso & leg height-to-width canon
        ops.push((
            "edit_mesh_region",
            json!({
                "name": "body_mesh",
                "operation": "scale",
                "z_min": 0.56,
                "z_max": 0.84,
                "value": [1.05, 1.01, 1.0],
                "falloff": 0.18
            }),
        ));
        ops.push((
            "edit_mesh_region",
            json!({
                "name": "body_mesh",
                "operation": "scale",
                "z_min": 0.04,
                "z_max": 0.48,
                "value": [0.96, 0.98, 1.03],
                "falloff": 0.16
            }),
        ));
    }

    ops
}

#[derive(Debug, Clone)]
pub struct HeadlessPracticeOutput {
    pub before_state: Value,
    pub after_state: Value,
    pub actions_executed: usize,
    pub all_operations_succeeded: bool,
    pub failed_detail: Option<String>,
}

/// Runs a real Blender headless session (`blender --background --factory-startup --python bridge/doto_bridge.py`)
/// executing `commands` and returning real `(before_state, after_state)` plus strict operation success status.
pub fn run_headless_blender_practice(
    blender_exe: &Path,
    bridge_script: &Path,
    commands: &[(&str, Value)],
) -> Result<HeadlessPracticeOutput, String> {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_dir = std::env::temp_dir().join(format!("doto_headless_blender_{nanos}"));
    fs::create_dir_all(&tmp_dir)
        .map_err(|e| format!("No se pudo crear temp dir para Blender headless: {e}"))?;
    let batch_in = tmp_dir.join("batch_in.json");
    let batch_out = tmp_dir.join("batch_out.json");

    let cmd_list: Vec<Value> = commands
        .iter()
        .map(|(m, p)| json!({ "method": m, "params": p }))
        .collect();
    let spec = json!({
        "output_json": batch_out.to_string_lossy(),
        "commands": cmd_list,
    });
    fs::write(
        &batch_in,
        serde_json::to_string_pretty(&spec).map_err(|e| e.to_string())?,
    )
    .map_err(|e| format!("Error escribiendo batch_in.json: {e}"))?;

    let output = Command::new(blender_exe)
        .args([
            "--background",
            "--factory-startup",
            "--python",
            &bridge_script.to_string_lossy(),
        ])
        .env("DOTO_HEADLESS_BATCH_JSON", &batch_in)
        .output()
        .map_err(|e| {
            let _ = fs::remove_dir_all(&tmp_dir);
            format!(
                "Error ejecutando Blender headless '{}': {e}",
                blender_exe.display()
            )
        })?;

    let raw_result = fs::read_to_string(&batch_out).ok();
    let _ = fs::remove_dir_all(&tmp_dir);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let tail: String = stderr
            .chars()
            .rev()
            .take(240)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        return Err(format!(
            "Blender headless devolvio codigo {:?}: {}",
            output.status.code(),
            tail.trim()
        ));
    }

    let raw = raw_result.ok_or_else(|| {
        "Blender headless termino sin escribir batch_out.json de metricas".to_string()
    })?;
    let parsed: Value = serde_json::from_str(&raw)
        .map_err(|e| format!("JSON invalido desde Blender headless: {e}"))?;
    let actions_executed = parsed["actions_executed"].as_u64().unwrap_or(0) as usize;
    let errors: Vec<String> = parsed["errors"]
        .as_array()
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let batch_ok = parsed["ok"].as_bool().unwrap_or(false);
    let all_ok = batch_ok && errors.is_empty() && actions_executed == commands.len();
    let failed_detail = if !all_ok {
        Some(if !errors.is_empty() {
            errors.join(" | ")
        } else {
            format!(
                "ejecutadas {}/{} operaciones (ok={batch_ok})",
                actions_executed,
                commands.len()
            )
        })
    } else {
        None
    };

    Ok(HeadlessPracticeOutput {
        before_state: parsed["before_state"].clone(),
        after_state: parsed["after_state"].clone(),
        actions_executed,
        all_operations_succeeded: all_ok,
        failed_detail,
    })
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

    struct StatefulMultiStructureBlenderMock {
        executed: std::sync::Mutex<Vec<String>>,
        after_scene: Value,
        before_scene: Value,
    }

        impl ToolAdapter for StatefulMultiStructureBlenderMock {
            fn adapter_name(&self) -> &'static str {
                "blender_live_ipc_mock"
            }
            fn endpoint(&self) -> &str {
                "127.0.0.1:8765"
            }
            fn is_online(&self) -> bool {
                true
            }
            fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
                let mut log = self.executed.lock().unwrap();
                if method == "get_scene_state" {
                    let has_modeled = log.iter().any(|m| m == "load_or_build_anatomical_base");
                    if !has_modeled {
                        return Ok(self.before_scene.clone());
                    }
                    return Ok(self.after_scene.clone());
                }
                log.push(method.to_string());
                Ok(json!({ "ok": true, "method": method }))
            }
        }

    #[test]
    fn regression_v364_blender_real_multi_structure_practice_raises_mastery_while_cube_and_sphere_stay_zero() {
        let default_cube_scene = json!({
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
                }
            ],
            "total_vertices": 8,
            "total_triangles": 12
        });

        let sculpted_anime_proportions_scene = json!({
            "objects": [
                {
                    "name": "body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "sculpt_ops": 3,
                    "edit_ops": 1,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.44, 0.24, 1.42]
                },
                {
                    "name": "body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 5,
                    "edit_ops": 1,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22]
                },
                {
                    "name": "face_lips",
                    "type": "MESH",
                    "verts": 180,
                    "faces": 176,
                    "sculpt_ops": 1,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Lips"],
                    "location": [0.0, -0.09, 1.44],
                    "dimensions": [0.05, 0.02, 0.02]
                }
            ],
            "technical_metrics": {
                "total_vertices": 8010,
                "total_triangles": 16004
            }
        });

        // 1. Even if web sources returned 0 events (`events = []`), an existing hypothesis in the graph
        //    executes real structured Blender practice -> `before_state != after_state` -> mastery > 0%!
        let mock_real = StatefulMultiStructureBlenderMock {
            executed: std::sync::Mutex::new(Vec::new()),
            before_scene: default_cube_scene.clone(),
            after_scene: sculpted_anime_proportions_scene,
        };
        let rt = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };
        let outcome = verify_causal_hypothesis_real_with_runtime(
            "anatomia 3d proporciones cuerpo anime estilizado blender",
            "proporciones y canon",
            &[],
            Some(&mock_real),
            false,
            &rt,
        );
        assert!(
            matches!(outcome, VerificationOutcome::Verified { .. }),
            "Practica real multi-estructura en Blender debe verificar: {outcome:?}"
        );
        let ran_ops = mock_real.executed.lock().unwrap().clone();
        assert!(
            ran_ops.iter().any(|m| m == "load_or_build_anatomical_base"),
            "Debe ejecutar secuencia real de modelado anatomico, ejecuto: {ran_ops:?}"
        );

        let mut graph = CausalGraph::new();
        let cid = graph.upsert_concept(ConceptNode::new_hypothesis(
            "anatomia 3d anime",
            "proporciones y canon",
            "estado_inicial",
            vec!["practicar proporciones".into()],
            "delta real",
            "seed://init",
            "pc_art",
        ));
        if let VerificationOutcome::Verified { evidence } = outcome {
            let _ = graph.record_practice_outcome(&cid, true, evidence, None);
        }
        assert!(
            graph.subtopic_mastery_pct("anatomia 3d anime", "proporciones y canon") > 0.0,
            "mastery_score debe subir > 0% tras delta real verificado"
        );

        // 2. Default Cube unchanged -> STILL strictly 0.0%
        let cube_only = StaticDefaultCubeBlenderMock {
            scene: default_cube_scene.clone(),
        };
        let cube_res = verify_causal_hypothesis_real_with_runtime(
            "anatomia 3d anime",
            "proporciones y canon",
            &[],
            Some(&cube_only),
            false,
            &rt,
        );
        assert!(matches!(cube_res, VerificationOutcome::NoEvidence { .. }));

        // 3. Solitary generic UV Sphere -> STILL strictly 0.0%
        let generic_sphere_scene = json!({
            "objects": [
                {
                    "name": "UVSphere",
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
        let sphere_res = verify_blender_practice_delta(
            &default_cube_scene,
            &generic_sphere_scene,
            true,
            "cráneo y rostro",
        );
        assert!(matches!(sphere_res, VerificationOutcome::NoEvidence { .. }));
    }

    #[test]
    fn regression_v364_no_ipc_and_no_blender_binary_returns_no_evidence_zero_progress() {
        // Neither Live IPC (`adapter = None`) NOR any Blender executable (`allow_headless_blender = false`,
        // override pointing to nonexistent binary) -> strictly `NoEvidence` and `0.0%` mastery!
        let rt_absent = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: Some(PathBuf::from("nonexistent_blender_binary_364.exe")),
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };

        let outcome = verify_causal_hypothesis_real_with_runtime(
            "anatomia 3d proporciones cuerpo anime estilizado blender",
            "proporciones y canon",
            &[],
            None,
            false,
            &rt_absent,
        );
        assert!(
            matches!(outcome, VerificationOutcome::NoEvidence { .. }),
            "Sin IPC y sin ejecutable de Blender debe devolver NoEvidence (+0%), obtuvo: {outcome:?}"
        );

        let mut graph = CausalGraph::new();
        graph.upsert_concept(ConceptNode::new_hypothesis(
            "anatomia 3d",
            "proporciones y canon",
            "estado_inicial",
            vec!["practicar".into()],
            "evidencia real",
            "seed://init",
            "pc_art",
        ));
        assert_eq!(graph.subtopic_mastery_pct("anatomia 3d", "proporciones y canon"), 0.0);
    }

    struct FailingOpBlenderMock {
        fail_method: &'static str,
        executed: std::sync::Mutex<Vec<String>>,
        before_scene: Value,
        after_scene: Value,
    }

    impl ToolAdapter for FailingOpBlenderMock {
        fn adapter_name(&self) -> &'static str {
            "failing_op_ipc_mock"
        }
        fn endpoint(&self) -> &str {
            "127.0.0.1:8765"
        }
        fn is_online(&self) -> bool {
            true
        }
        fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
            let mut log = self.executed.lock().unwrap();
            if method == "get_scene_state" {
                let has_modeled = log.iter().any(|m| m == "load_or_build_anatomical_base");
                return Ok(if has_modeled {
                    self.after_scene.clone()
                } else {
                    self.before_scene.clone()
                });
            }
            log.push(method.to_string());
            if method == self.fail_method {
                return Ok(json!({ "ok": false, "error": "ValueError: operacion fallida intencionalmente" }));
            }
            Ok(json!({ "ok": true, "method": method }))
        }
    }

    #[test]
    fn regression_v365_live_ipc_practice_uses_sandbox_and_never_calls_reset_scene() {
        let user_scene = json!({
            "objects": [
                {
                    "name": "User_Character_Project",
                    "type": "MESH",
                    "verts": 12000,
                    "faces": 11900,
                    "modifiers": ["SUBSURF"],
                    "materials": ["UserMat"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.5, 0.3, 1.7]
                }
            ],
            "total_vertices": 12000,
            "total_triangles": 23800
        });
        let sandbox_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6400,
                    "faces": 6390,
                    "edit_ops": 2,
                    "deform_ops": 2,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.46, 0.24, 1.44]
                },
                {
                    "name": "DotoSandbox_body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22]
                }
            ],
            "total_vertices": 7810,
            "total_triangles": 15596
        });

        let mock = StatefulMultiStructureBlenderMock {
            executed: std::sync::Mutex::new(Vec::new()),
            before_scene: user_scene,
            after_scene: sandbox_after,
        };
        let rt = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };
        let outcome = verify_causal_hypothesis_real_with_runtime(
            "blender anatomia",
            "proporciones y canon",
            &[],
            Some(&mock),
            false,
            &rt,
        );
        assert!(matches!(outcome, VerificationOutcome::Verified { .. }));

        let calls = mock.executed.lock().unwrap().clone();
        assert!(
            !calls.iter().any(|c| c == "reset_scene"),
            "PROHIBIDO invocar reset_scene en modo live IPC (llamadas: {calls:?})"
        );
        assert_eq!(
            calls.first().map(String::as_str),
            Some("enter_practice_sandbox"),
            "Live IPC debe abrir primero Doto_Practice_Sandbox (llamadas: {calls:?})"
        );
        assert_eq!(
            calls.last().map(String::as_str),
            Some("exit_practice_sandbox"),
            "Live IPC debe restaurar la escena del usuario al terminar (llamadas: {calls:?})"
        );

        // Headless ephemeral mode IS still allowed to reset its disposable scene
        let headless_ops = build_blender_practice_sequence_for_mode(
            "blender anatomia",
            "proporciones y canon",
            BlenderExecutionMode::HeadlessEphemeral,
        );
        assert_eq!(headless_ops[0].0, "reset_scene");
    }

    #[test]
    fn regression_v365_sculpt_counter_only_is_no_evidence_and_failed_op_is_failed() {
        // 1. Changing ONLY `sculpt_ops` / `sculpt_strokes` / `edit_ops` with identical geometry -> strictly `NoEvidence` (0%)!
        let before_mesh = json!({
            "objects": [
                {
                    "name": "body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 0,
                    "sculpt_strokes": 0,
                    "edit_ops": 0,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22],
                    "bbox_min": [-0.08, -0.095, 1.37],
                    "bbox_max": [0.08, 0.095, 1.59]
                }
            ],
            "total_vertices": 1410,
            "total_triangles": 2816
        });
        let after_counter_only = json!({
            "objects": [
                {
                    "name": "body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 9,
                    "sculpt_strokes": 14,
                    "edit_ops": 4,
                    "modifiers": ["SUBSURF"],
                    "materials": ["Skin"],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22],
                    "bbox_min": [-0.08, -0.095, 1.37],
                    "bbox_max": [0.08, 0.095, 1.59]
                }
            ],
            "total_vertices": 1410,
            "total_triangles": 2816
        });
        let counter_res = verify_blender_practice_delta(
            &before_mesh,
            &after_counter_only,
            true,
            "cráneo y rostro",
        );
        assert!(
            matches!(counter_res, VerificationOutcome::NoEvidence { .. }),
            "Un cambio exclusivo en contadores de esculpido debe ser NoEvidence (+0%), obtuvo: {counter_res:?}"
        );

        // 2. If ANY modeling operation fails (even after earlier ops created geometry) -> MUST return `Failed`, NEVER `Verified`!
        let failing_mock = FailingOpBlenderMock {
            fail_method: "edit_mesh_region",
            executed: std::sync::Mutex::new(Vec::new()),
            before_scene: before_mesh,
            after_scene: after_counter_only,
        };
        let rt = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };
        let fail_res = verify_causal_hypothesis_real_with_runtime(
            "blender anatomia",
            "proporciones y canon",
            &[],
            Some(&failing_mock),
            false,
            &rt,
        );
        assert!(
            matches!(fail_res, VerificationOutcome::Failed { .. }),
            "Una operacion de modelado fallida debe devolver Failed (nunca Verified), obtuvo: {fail_res:?}"
        );
        let calls = failing_mock.executed.lock().unwrap().clone();
        assert_eq!(
            calls.last().map(String::as_str),
            Some("exit_practice_sandbox"),
            "Aun ante fallo de operacion debe salir del sandbox limpiamente"
        );
    }

    #[test]
    fn regression_v365_six_cycles_sync_parent_mastery_and_rotate_without_topology_stall() {
        let topic = "modelado 3d";
        let subtopics = vec![
            "topologia".to_string(),
            "proporciones".to_string(),
            "iluminacion".to_string(),
        ];

        let mut graph = CausalGraph::new();
        for sub in &subtopics {
            graph.upsert_concept(ConceptNode::new_hypothesis(
                topic,
                sub,
                format!("estado_inicial::{sub}"),
                vec![format!("practicar {sub}")],
                "delta real",
                "seed://causal_init",
                "pc_art",
            ));
        }

        // Simulate a child hypothesis extracted inside `topologia` reaching high mastery (~89%)
        let hyp_id = graph.upsert_concept(ConceptNode::new_hypothesis(
            topic,
            "topologia",
            "web_source::quad_flow",
            vec!["loop_cut".into()],
            "quads limpios",
            "real://modelado/topologia",
            "pc_art",
        ));
        for _ in 0..5 {
            graph
                .record_practice_outcome(&hyp_id, true, "loop_cut + subsurf real", None)
                .unwrap();
        }
        let hyp_pct = graph.nodes.get(&hyp_id).unwrap().mastery_score * 100.0;
        assert!(hyp_pct > 70.0);

        // Parent seed concept for `topologia` MUST have synchronized (NEVER stuck at 0%!)
        let parent_seed = graph
            .nodes
            .values()
            .find(|n| n.precondition == "estado_inicial::topologia")
            .unwrap();
        assert!(
            (parent_seed.mastery_score * 100.0 - hyp_pct).abs() < 0.2,
            "El concepto padre de topologia no debe quedarse en 0% (padre={:.2}%, hipotesis={:.2}%)",
            parent_seed.mastery_score * 100.0,
            hyp_pct
        );

        // Run 6 cycles with SubtopicRotationScheduler: MUST rotate across all subtopics and NEVER pick any >2x in a row
        let mut scheduler = SubtopicRotationScheduler::new();
        let mut chosen_seq = Vec::new();
        for _ in 0..6 {
            let sub = scheduler.select_next_subtopic(&graph, topic, &subtopics, 85.0);
            chosen_seq.push(sub.clone());
            // Record a verified outcome on that subtopic to mimic live progression
            if let Some(cid) = graph
                .select_concept_for_subtopic(topic, &sub)
                .map(|c| c.id.clone())
            {
                let _ = graph.record_practice_outcome(&cid, true, "practica real", None);
            }
        }

        assert!(
            chosen_seq.iter().any(|s| s == "proporciones")
                && chosen_seq.iter().any(|s| s == "iluminacion"),
            "Debe rotar a otros subtemas con menor dominio en 6 ciclos: {chosen_seq:?}"
        );
        // Verify zero streaks of 3 consecutive identical subtopics
        for win in chosen_seq.windows(3) {
            assert!(
                !(win[0] == win[1] && win[1] == win[2]),
                "No debe repetir el mismo subtema 3 ciclos seguidos: {chosen_seq:?}"
            );
        }
    }

    #[test]
    fn regression_v365_topology_and_proportions_produce_distinct_commands_and_states() {
        let topo_ops = build_blender_practice_sequence_for_mode(
            "blender anatomia",
            "topologia",
            BlenderExecutionMode::LiveIpcSandbox,
        );
        let prop_ops = build_blender_practice_sequence_for_mode(
            "blender anatomia",
            "proporciones",
            BlenderExecutionMode::LiveIpcSandbox,
        );

        assert_ne!(
            topo_ops, prop_ops,
            "topologia y proporciones nunca deben emitir la misma secuencia de ordenes"
        );

        // Topology MUST invoke real topological subdivision (`loop_cut` + `SUBSURF` + `apply_modifier`)
        assert!(topo_ops.iter().any(|(m, p)| *m == "edit_mesh_region"
            && p.get("operation").and_then(Value::as_str) == Some("loop_cut")));
        assert!(topo_ops.iter().any(|(m, p)| *m == "add_modifier"
            && p.get("modifier_type").and_then(Value::as_str) == Some("SUBSURF")));
        assert!(topo_ops.iter().any(|(m, _)| *m == "apply_modifier"));

        // Proportions MUST invoke proportional anatomical scaling (torso + limb canon) without `loop_cut`
        assert!(!prop_ops
            .iter()
            .any(|(_, p)| p.get("operation").and_then(Value::as_str) == Some("loop_cut")));
        let scale_ops = prop_ops
            .iter()
            .filter(|(m, p)| {
                *m == "edit_mesh_region"
                    && p.get("operation").and_then(Value::as_str) == Some("scale")
            })
            .count();
        assert!(
            scale_ops >= 2,
            "proporciones debe ajustar al menos 2 regiones de canon anatomico (obtuvo {scale_ops})"
        );
    }

    #[test]
    fn regression_v365_skirt_garment_payload_uses_exact_bridge_contract() {
        let ops = build_blender_practice_sequence_for_mode(
            "blender vestuario",
            "falda plisada",
            BlenderExecutionMode::LiveIpcSandbox,
        );
        let skirt_call = ops
            .iter()
            .find(|(m, _)| *m == "create_fitted_garment")
            .expect("Debe incluir llamada create_fitted_garment para falda");
        let params = &skirt_call.1;

        assert_eq!(
            params.get("garment_type").and_then(Value::as_str),
            Some("pleated_skirt"),
            "Debe serializar exactamente garment_type='pleated_skirt': {params}"
        );
        assert_eq!(
            params.get("vertex_groups"),
            Some(&json!(["hips_pelvis"])),
            "Debe serializar exactamente vertex_groups=['hips_pelvis']: {params}"
        );
        assert!(
            params
                .get("length_rel")
                .and_then(Value::as_f64)
                .is_some_and(|v| (0.15..=1.0).contains(&v)),
            "Debe serializar exactamente length_rel en [0.15, 1.0]: {params}"
        );
        // Must NOT use legacy mismatched keys `kind`, `regions`, or `length`
        assert!(params.get("kind").is_none());
        assert!(params.get("regions").is_none());
        assert!(params.get("length").is_none());
    }

    #[test]
    fn regression_v366_base_body_alone_gives_zero_no_evidence_for_hair_topology_anatomy_and_shaders() {
        let empty_sandbox_before = json!({
            "objects": [
                { "name": "DotoSandbox_Sun", "type": "LIGHT", "verts": 0, "faces": 0 }
            ],
            "total_vertices": 0,
            "total_triangles": 0
        });

        // Exact snapshot produced by running ONLY `load_or_build_anatomical_base` (no hair, no topo ops, no sculpt deform, no shader nodes)
        let base_body_only_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "sculpt_ops": 3,
                    "edit_ops": 0,
                    "deform_ops": 0,
                    "topology_ops": 0,
                    "base_template": true,
                    "is_hair": false,
                    "garment_type": "",
                    "has_custom_shader": false,
                    "shader_nodes": [],
                    "modifiers": [],
                    "materials": [],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.44, 0.24, 1.42]
                },
                {
                    "name": "DotoSandbox_body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 4,
                    "edit_ops": 0,
                    "deform_ops": 0,
                    "topology_ops": 0,
                    "base_template": true,
                    "is_hair": false,
                    "garment_type": "",
                    "has_custom_shader": false,
                    "shader_nodes": [],
                    "modifiers": ["Subsurf"],
                    "materials": [],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22]
                }
            ],
            "total_vertices": 7830,
            "total_triangles": 15652
        });

        // ALL 4 specialized disciplines MUST reject base body alone -> strictly `NoEvidence` (+0%)!
        for subtopic in ["cabello", "topología", "anatomía", "shaders y materiales"] {
            let res = verify_blender_practice_delta(
                &empty_sandbox_before,
                &base_body_only_after,
                true,
                subtopic,
            );
            assert!(
                matches!(res, VerificationOutcome::NoEvidence { .. }),
                "Cuerpo base solo NUNCA debe aprobar '{subtopic}', obtuvo: {res:?}"
            );
        }

        // Positive controls: genuine discipline-specific evidence DOES verify for each of the 4!
        let hair_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_hair_strand_01",
                    "type": "CURVE",
                    "verts": 0,
                    "faces": 0,
                    "is_hair": true,
                    "base_template": false,
                    "modifiers": [],
                    "materials": [],
                    "location": [0.0, 0.0, 1.52],
                    "dimensions": [0.22, 0.18, 0.45]
                }
            ],
            "total_vertices": 240,
            "total_triangles": 480
        });
        assert!(matches!(
            verify_blender_practice_delta(&empty_sandbox_before, &hair_after, true, "cabello"),
            VerificationOutcome::Verified { .. }
        ));

        let topo_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 25680,
                    "faces": 25672,
                    "edit_ops": 1,
                    "deform_ops": 1,
                    "topology_ops": 3,
                    "base_template": true,
                    "modifiers": ["TopologySubsurf"],
                    "materials": [],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.44, 0.24, 1.42]
                }
            ],
            "total_vertices": 25680,
            "total_triangles": 51344
        });
        assert!(matches!(
            verify_blender_practice_delta(&empty_sandbox_before, &topo_after, true, "topología"),
            VerificationOutcome::Verified { .. }
        ));

        let shader_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "base_template": true,
                    "has_custom_shader": true,
                    "shader_nodes": ["ShaderNodeBsdfDiffuse", "ShaderNodeOutputMaterial", "ShaderNodeShaderToRGB", "ShaderNodeValToRGB"],
                    "modifiers": [],
                    "materials": ["DotoSandbox_DotoToon_skin"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.44, 0.24, 1.42]
                }
            ],
            "total_vertices": 6420,
            "total_triangles": 12836
        });
        assert!(matches!(
            verify_blender_practice_delta(
                &empty_sandbox_before,
                &shader_after,
                true,
                "shaders y materiales"
            ),
            VerificationOutcome::Verified { .. }
        ));
    }

    #[test]
    fn regression_v366_topologia_de_redes_never_invokes_blender_and_gives_zero_3d_progress() {
        let (topic, subtopics) = decompose_topic_deterministically("aprende topología de redes");
        assert!(
            subtopics.iter().all(|s| !normalize_key(s).contains("escultura")
                && !normalize_key(s).contains("cabello")
                && !normalize_key(s).contains("anatomia")),
            "aprende topologia de redes no debe descomponerse en subtemas 3D: {subtopics:?}"
        );

        let calls = std::sync::Mutex::new(Vec::<String>::new());
        struct SpyBlenderAdapter<'a> {
            calls: &'a std::sync::Mutex<Vec<String>>,
        }
        impl<'a> ToolAdapter for SpyBlenderAdapter<'a> {
            fn adapter_name(&self) -> &'static str {
                "spy_blender_ipc"
            }
            fn endpoint(&self) -> &str {
                "127.0.0.1:8765"
            }
            fn is_online(&self) -> bool {
                true
            }
            fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
                self.calls.lock().unwrap().push(method.to_string());
                Ok(json!({ "ok": true }))
            }
        }

        let spy = SpyBlenderAdapter { calls: &calls };
        let rt = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };

        for sub in &subtopics {
            assert!(
                !is_blender_or_3d_topic(&topic, sub),
                "is_blender_or_3d_topic devolvio true indebidamente para ('{topic}', '{sub}')"
            );
            let outcome = verify_causal_hypothesis_real_with_runtime(
                &topic,
                sub,
                &[],
                Some(&spy),
                false,
                &rt,
            );
            assert!(
                matches!(outcome, VerificationOutcome::NoEvidence { .. }),
                "Sin evidencia real de redes debe devolver NoEvidence (+0%), obtuvo: {outcome:?}"
            );
        }

        assert!(
            calls.lock().unwrap().is_empty(),
            "PROHIBIDO invocar Blender para 'aprende topologia de redes' (llamadas: {:?})",
            calls.lock().unwrap()
        );
    }

    #[test]
    fn regression_v366_aprende_falda_en_blender_routes_and_executes_skirt_garment_practice() {
        let (topic, subtopics) = decompose_topic_deterministically("aprende falda en Blender");
        assert!(
            subtopics.iter().any(|s| normalize_key(s).contains("falda")),
            "aprende falda en Blender debe preservar subtemas de falda/prenda (obtuvo: {subtopics:?})"
        );
        assert!(
            !subtopics.iter().any(|s| normalize_key(s).contains("cabello")),
            "aprende falda en Blender no debe caer en subtemas genericos de cabello ({subtopics:?})"
        );

        // Every decomposed subtopic MUST route to Blender garment practice with `pleated_skirt` contract
        for sub in &subtopics {
            assert!(is_blender_or_3d_topic(&topic, sub));
            let ops = build_blender_practice_sequence_for_mode(
                &topic,
                sub,
                BlenderExecutionMode::LiveIpcSandbox,
            );
            assert!(
                !ops.iter().any(|(m, _)| *m == "reset_scene"),
                "Modo live nunca debe emitir reset_scene"
            );
            let garment_op = ops
                .iter()
                .find(|(m, _)| *m == "create_fitted_garment")
                .unwrap_or_else(|| {
                    panic!(
                        "Subtema '{sub}' de 'aprende falda en Blender' debe ejecutar create_fitted_garment (ops: {ops:?})"
                    )
                });
            assert_eq!(
                garment_op.1.get("garment_type").and_then(Value::as_str),
                Some("pleated_skirt")
            );
            assert_eq!(
                garment_op.1.get("vertex_groups"),
                Some(&json!(["hips_pelvis"]))
            );
            assert!(garment_op.1.get("length_rel").and_then(Value::as_f64).is_some());
        }
    }

    #[test]
    fn regression_v366_zero_displacement_transform_rejected_for_anatomy_cranium_and_proportions() {
        let empty_before = json!({
            "objects": [
                { "name": "DotoSandbox_Sun", "type": "LIGHT", "verts": 0, "faces": 0 }
            ],
            "total_vertices": 0,
            "total_triangles": 0
        });

        // Snapshot simulating a [0, 0, 0] transform that moved 0 vertices (deformed_verts=0, max_deform_disp=0.0)
        // even if someone sets edit_ops/deform_ops counters -> MUST return NoEvidence (+0%)!
        let zero_move_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "sculpt_ops": 3,
                    "edit_ops": 1,
                    "deform_ops": 1,
                    "deformed_verts": 0,
                    "max_deform_disp": 0.0,
                    "topology_ops": 0,
                    "base_template": true,
                    "is_hair": false,
                    "garment_type": "",
                    "has_custom_shader": false,
                    "shader_nodes": [],
                    "modifiers": [],
                    "materials": [],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.44, 0.24, 1.42]
                },
                {
                    "name": "DotoSandbox_body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 4,
                    "edit_ops": 1,
                    "deform_ops": 1,
                    "deformed_verts": 0,
                    "max_deform_disp": 0.0,
                    "topology_ops": 0,
                    "base_template": true,
                    "is_hair": false,
                    "garment_type": "",
                    "has_custom_shader": false,
                    "shader_nodes": [],
                    "modifiers": ["Subsurf"],
                    "materials": [],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22]
                }
            ],
            "total_vertices": 7830,
            "total_triangles": 15652
        });

        for subtopic in ["anatomía", "cráneo y rostro", "proporciones y canon"] {
            let res = verify_blender_practice_delta(
                &empty_before,
                &zero_move_after,
                true,
                subtopic,
            );
            assert!(
                matches!(res, VerificationOutcome::NoEvidence { .. }),
                "Transformacion [0,0,0] sin mover vertices NUNCA debe aprobar '{subtopic}', obtuvo: {res:?}"
            );
        }

        // Positive control: actual vertex movement (deformed_verts > 0, max_deform_disp > 1e-6) DOES verify!
        let real_move_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "sculpt_ops": 3,
                    "edit_ops": 1,
                    "deform_ops": 1,
                    "deformed_verts": 412,
                    "max_deform_disp": 0.0124,
                    "topology_ops": 0,
                    "base_template": true,
                    "modifiers": ["Subsurf"],
                    "materials": [],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.46, 0.24, 1.44]
                },
                {
                    "name": "DotoSandbox_body_head",
                    "type": "MESH",
                    "verts": 1410,
                    "faces": 1408,
                    "sculpt_ops": 5,
                    "edit_ops": 1,
                    "deform_ops": 1,
                    "deformed_verts": 185,
                    "max_deform_disp": 0.0052,
                    "topology_ops": 0,
                    "base_template": true,
                    "modifiers": ["Subsurf"],
                    "materials": [],
                    "location": [0.0, 0.0, 1.48],
                    "dimensions": [0.16, 0.19, 0.22]
                }
            ],
            "total_vertices": 7830,
            "total_triangles": 15652
        });
        for subtopic in ["anatomía", "cráneo y rostro", "proporciones y canon"] {
            let res = verify_blender_practice_delta(
                &empty_before,
                &real_move_after,
                true,
                subtopic,
            );
            assert!(
                matches!(res, VerificationOutcome::Verified { .. }),
                "Deformacion real de vertices debe aprobar '{subtopic}', obtuvo: {res:?}"
            );
        }
    }

    #[test]
    fn regression_v366_two_consecutive_sessions_of_three_practices_count_six_of_six() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("doto_consec_sessions_{nanos}"));
        fs::create_dir_all(&tmp_dir).unwrap();

        let drive_cfg = DriveConfig {
            client_id: String::new(),
            client_secret: String::new(),
            folder_id: String::new(),
            node_id: "pc_consec_test".to_string(),
            token_path: tmp_dir.join("token.json"),
            local_shards_dir: tmp_dir.join("shards"),
        };
        let drive = DriveSyncClient::new(drive_cfg).unwrap();

        let empty_before = json!({
            "objects": [{ "name": "DotoSandbox_Sun", "type": "LIGHT", "verts": 0, "faces": 0 }],
            "total_vertices": 0,
            "total_triangles": 0
        });
        let real_after = json!({
            "objects": [
                {
                    "name": "DotoSandbox_body_mesh",
                    "type": "MESH",
                    "verts": 6420,
                    "faces": 6418,
                    "edit_ops": 2,
                    "deform_ops": 2,
                    "deformed_verts": 350,
                    "max_deform_disp": 0.014,
                    "topology_ops": 2,
                    "base_template": true,
                    "garment_type": "",
                    "has_custom_shader": true,
                    "shader_nodes": ["ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial"],
                    "modifiers": ["SUBSURF"],
                    "materials": ["DotoSandbox_DotoPBR_skin"],
                    "location": [0.0, 0.0, 0.0],
                    "dimensions": [0.45, 0.24, 1.44]
                },
                {
                    "name": "DotoSandbox_practice_skirt_garment",
                    "type": "MESH",
                    "verts": 820,
                    "faces": 800,
                    "base_template": false,
                    "garment_type": "pleated_skirt",
                    "modifiers": ["SOLIDIFY", "SUBSURF"],
                    "materials": ["DotoSandbox_DotoPBR_outfit"],
                    "location": [0.0, 0.0, 0.88],
                    "dimensions": [0.36, 0.34, 0.42]
                }
            ],
            "total_vertices": 7240,
            "total_triangles": 14436
        });

        struct PerSandboxBlenderMock {
            modeled_in_sandbox: std::sync::Mutex<bool>,
            before_scene: Value,
            after_scene: Value,
        }
        impl ToolAdapter for PerSandboxBlenderMock {
            fn adapter_name(&self) -> &'static str {
                "per_sandbox_blender_mock"
            }
            fn endpoint(&self) -> &str {
                "127.0.0.1:8765"
            }
            fn is_online(&self) -> bool {
                true
            }
            fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
                let mut modeled = self.modeled_in_sandbox.lock().unwrap();
                match method {
                    "enter_practice_sandbox" | "exit_practice_sandbox" => {
                        *modeled = false;
                        Ok(json!({ "ok": true }))
                    }
                    "get_scene_state" => Ok(if *modeled {
                        self.after_scene.clone()
                    } else {
                        self.before_scene.clone()
                    }),
                    "load_or_build_anatomical_base" => {
                        *modeled = true;
                        Ok(json!({ "ok": true }))
                    }
                    _ => Ok(json!({ "ok": true, "method": method })),
                }
            }
        }

        let mock = PerSandboxBlenderMock {
            modeled_in_sandbox: std::sync::Mutex::new(false),
            before_scene: empty_before,
            after_scene: real_after,
        };
        let mut senses = LiveSenses::initialize(DEFAULT_RUNTIME_DIR);
        let mut graph = CausalGraph::new();
        let kill = KillSwitch::new(std::sync::Arc::new(AtomicBool::new(false)));
        let opts = V35LearnOptions {
            max_cycles: 3,
            target_mastery_pct: 100.0,
            study_only: false,
            sync_every_cycles: 3,
            primary_graph_path: tmp_dir.join("causal_graph.jsonl"),
            offline_no_web_fetch: true,
        };

        // Session 1: 3 successful practices
        run_causal_learning_session(
            "aprende falda en Blender",
            &mut senses,
            &mut graph,
            &drive,
            Some(&mock),
            &kill,
            &opts,
        )
        .unwrap();
        let after_s1: u32 = graph
            .topic_progress("falda en Blender")
            .subtopics
            .iter()
            .map(|s| s.successes)
            .sum();
        assert_eq!(after_s1, 3, "Sesion 1 debe contabilizar exactamente 3 exitos");

        // Session 2 on the SAME graph: 3 MORE successful practices -> MUST total 6 of 6 (NOT 3!)
        run_causal_learning_session(
            "aprende falda en Blender",
            &mut senses,
            &mut graph,
            &drive,
            Some(&mock),
            &kill,
            &opts,
        )
        .unwrap();
        let after_s2: u32 = graph
            .topic_progress("falda en Blender")
            .subtopics
            .iter()
            .map(|s| s.successes)
            .sum();
        assert_eq!(
            after_s2, 6,
            "Dos sesiones consecutivas de 3 practicas sobre el mismo grafo deben sumar 6 de 6 (obtuvo {after_s2})"
        );

        let _ = fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn regression_v366_historia_de_europa_never_matches_ropa_or_invokes_blender() {
        let (topic, subtopics) = decompose_topic_deterministically("aprende historia de Europa");
        assert!(
            subtopics.iter().all(|s| !normalize_key(s).contains("falda")
                && !normalize_key(s).contains("prenda")
                && !normalize_key(s).contains("vestuario")),
            "'aprende historia de Europa' NUNCA debe detectar 'ropa' ni crear subtemas de vestuario: {subtopics:?}"
        );

        let calls = std::sync::Mutex::new(Vec::<String>::new());
        struct SpyBlender<'a> {
            calls: &'a std::sync::Mutex<Vec<String>>,
        }
        impl<'a> ToolAdapter for SpyBlender<'a> {
            fn adapter_name(&self) -> &'static str {
                "spy_blender_history"
            }
            fn endpoint(&self) -> &str {
                "127.0.0.1:8765"
            }
            fn is_online(&self) -> bool {
                true
            }
            fn invoke(&self, method: &str, _params: Value) -> Result<Value, String> {
                self.calls.lock().unwrap().push(method.to_string());
                Ok(json!({ "ok": true }))
            }
        }

        let spy = SpyBlender { calls: &calls };
        let rt = BlenderPracticeRuntime {
            allow_hypothesis_practice: true,
            allow_headless_blender: false,
            headless_blender_override: None,
            bridge_script_path: PathBuf::from("bridge/doto_bridge.py"),
        };

        for sub in &subtopics {
            assert!(
                is_non_3d_domain(&topic, sub),
                "historia de Europa debe reconocerse como dominio no-3D"
            );
            assert!(
                !is_blender_or_3d_topic(&topic, sub),
                "historia de Europa NUNCA debe enrutar a Blender para subtema '{sub}'"
            );
            let outcome = verify_causal_hypothesis_real_with_runtime(
                &topic,
                sub,
                &[],
                Some(&spy),
                false,
                &rt,
            );
            assert!(
                matches!(outcome, VerificationOutcome::NoEvidence { .. }),
                "historia de Europa sin evidencia real debe quedar en NoEvidence (+0%), obtuvo: {outcome:?}"
            );
        }

        assert!(
            calls.lock().unwrap().is_empty(),
            "PROHIBIDO invocar Blender para 'aprende historia de Europa' (llamadas: {:?})",
            calls.lock().unwrap()
        );
    }

    #[test]
    fn regression_audit_word_boundary_prevents_portrait_crustaceo_and_glsl_misclassification() {
        // Substring collisions that used to misclassify programming / 3D domains:
        assert!(!is_programming_topic("portrait anatomia", "rostro"));
        assert!(is_blender_or_3d_topic("portrait anatomia", "rostro"));

        assert!(!is_programming_topic("biologia de crustaceos", "anatomia marina"));
        assert!(!is_blender_or_3d_topic("biologia de crustaceos", "anatomia marina"));

        assert!(!is_programming_topic("encargo de escultura", "craneo"));
        assert!(is_blender_or_3d_topic("encargo de escultura", "craneo"));

        // Non-Blender shader APIs (GLSL/OpenGL/Unity) MUST NOT fire Blender!
        assert!(!is_blender_or_3d_topic("shaders glsl en opengl", "fragment shader"));
        assert!(!is_blender_or_3d_topic("ropa en la edad media", "historia medieval"));

        // Explicit programming terms STILL match cleanly
        assert!(is_programming_topic("rust traits", "tipos traits y errores"));
        assert!(is_programming_topic("rust y concurrencia en cpu", "concurrencia en cpu"));

        // Default Blender "Material" carrying built-in Principled BSDF with has_custom_shader=false
        // MUST NOT falsely approve `shaders y materiales`!
        let empty_before = json!({ "objects": [], "total_vertices": 0, "total_triangles": 0 });
        let default_mat_only = json!({
            "objects": [{
                "name": "DotoSandbox_body_mesh",
                "type": "MESH",
                "verts": 6420,
                "faces": 6418,
                "base_template": true,
                "has_custom_shader": false,
                "shader_nodes": ["ShaderNodeBsdfPrincipled", "ShaderNodeOutputMaterial"],
                "materials": ["Material"],
                "modifiers": [],
                "location": [0.0, 0.0, 0.0],
                "dimensions": [0.44, 0.24, 1.42]
            }],
            "total_vertices": 6420,
            "total_triangles": 12836
        });
        assert!(matches!(
            verify_blender_practice_delta(
                &empty_before,
                &default_mat_only,
                true,
                "shaders y materiales"
            ),
            VerificationOutcome::NoEvidence { .. }
        ));
    }
}

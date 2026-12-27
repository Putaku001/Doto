pub mod dashboard;

use crate::brain::planner::{
    detect_final_exam_request, is_direct_sculpt_command, is_natural_learning_goal,
    normalize_spanish, slugify, Curriculum, FinalExamRequest,
};
use crate::brain::Brain;
use crate::core::bootstrap::{
    ensure_v35_runtime, inspect_runtime_dir, DEFAULT_RUNTIME_DIR, V35_RUNTIME_SPECS,
};
use crate::core::cloud_drive::DriveSyncClient;
use crate::core::engine_v35::{run_causal_learning_session, run_v35_smoke_test, V35LearnOptions};
use crate::core::logger;
use crate::core::mind::causal_graph::DEFAULT_CAUSAL_GRAPH_PATH;
use crate::core::mind::CausalGraph;
use crate::core::senses::LiveSenses;
use crate::core::{registered_branches_summary, ToolAdapter, CORE_VERSION};
use crate::eyes::capture::pixel_change_ratio;
use crate::eyes::Eyes;
use crate::hands::bridge::BlenderBridge;
use crate::hands::{GuiAction, Hands, KillSwitch, MouseButton};
use crate::knowledge::cleaner::cleanup_knowledge_v1_to_v2;
use crate::knowledge::KnowledgeStore;
use crate::learning::engine::LearningEngine;
use crate::learning::sculptor;
use crate::v_art::error_memory::ArtErrorMemory;
use crate::v_art::multi_ref::extract_multi_ref_from_command;
use crate::v_art::trainer::TrainingModule;
use std::env;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

const HELP_TEXT: &str = r#"Comandos de Doto Core.3.5.4 (0% LLM | Sentidos GPU | Mente Causal Rust | Drive Multi-Nodo):

  Aprendizaje Causal Universal (cualquier tema: Hardware, Code, Anatomia, Arte, etc.):
    aprende hardware de pc
    aprende anatomia humana
    aprende rust y concurrencia
    aprende blender profesional --ciclos 6
    aprender                     Estudia el tema por defecto con dashboard en vivo (sin spam)

  Sincronizacion Multi-Nodo (Google Drive via .env -> shards/<DOTO_NODE_ID>.jsonl):
    drive status                 Muestra estado de nodo, shards fusionados y conexion Drive
    drive login                  Autoriza OAuth 2.0 en navegador una sola vez (runtime/drive_token.json)
    sync                         Guarda tu shard y fusiona los shards de todas las PCs

  Auto-Bootstrap de Runtime GPU (ONNX DirectML/CUDA + OCR + Whisper-Tiny + yt-dlp + ffmpeg):
    setup                        Verifica y descarga/repara automaticamente archivos faltantes en runtime/

  Rama V.Art.3.2.1 (Modelado 3D y Entrenamiento Anatomico):
    train art anatomy|face|hair|garments|topology|all
    modela a <personaje> [ref_map: anatomy=1.png, face=2.png, ...]

  Inspeccion y control:
    estado / grafo               Muestra el Grafo Causal auditable (% por tema/subtema y tasa de acierto)
    limpiar                      Depura entradas basura historicas de doto_knowledge.json
    ayuda                        Muestra esta ayuda
    salir                        Sincroniza shard local, guarda memoria y cierra limpiamente

  Flags de linea de comandos:
    --setup                      Descarga/verifica runtime/ y sale
    --smoke-v35                  Smoke test v3.5 (0% LLM, GPU, runtime, dashboard en vivo, shard sync)
    --verbose                    Muestra logs tecnicos en consola ademas de logs/doto_v35.log
    --solo-estudio               Ejecuta aprendizaje causal sin tocar herramientas externas
    --ciclos N                   Limita los ciclos de la sesion actual
    --once "<comando>"           Ejecuta un comando directo y sale
"#;

#[derive(Debug, Default)]
struct CliArgs {
    once_command: Option<String>,
    study_only: bool,
    max_cycles: Option<usize>,
    setup_only: bool,
    verbose: bool,
    smoke_v35: bool,
    smoke_f3: bool,
    smoke_bridge: bool,
    smoke_v31: bool,
    smoke_v32: bool,
    smoke_v321: bool,
}

fn parse_cli_args() -> CliArgs {
    let mut out = CliArgs::default();
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--solo-estudio" | "--study-only" => out.study_only = true,
            "--setup" => out.setup_only = true,
            "--verbose" | "-v" => out.verbose = true,
            "--smoke-v35" => out.smoke_v35 = true,
            "--smoke-f3" => out.smoke_f3 = true,
            "--smoke-bridge" => out.smoke_bridge = true,
            "--smoke-v31" => out.smoke_v31 = true,
            "--smoke-v32" => out.smoke_v32 = true,
            "--smoke-v321" => out.smoke_v321 = true,
            "--max-cycles" | "--ciclos" => {
                if let Some(val) = args.next() {
                    if let Ok(n) = val.parse::<usize>() {
                        out.max_cycles = Some(n);
                    }
                }
            }
            "--once" | "-c" => {
                if let Some(cmd) = args.next() {
                    out.once_command = Some(cmd);
                }
            }
            _ => {}
        }
    }
    if out.max_cycles.is_none() {
        if let Ok(raw) = env::var("DOTO_MAX_CYCLES") {
            if let Ok(n) = raw.trim().parse::<usize>() {
                if n > 0 {
                    out.max_cycles = Some(n);
                }
            }
        }
    }
    out
}

pub fn run() -> Result<(), String> {
    let cli_args = parse_cli_args();
    logger::set_verbose(cli_args.verbose);

    // Shared flags for Ctrl+C safety kill-switch
    let stop_flag = Arc::new(AtomicBool::new(false));
    let in_active_loop = Arc::new(AtomicBool::new(false));
    {
        let stop_ref = Arc::clone(&stop_flag);
        let loop_ref = Arc::clone(&in_active_loop);
        let _ = ctrlc::set_handler(move || {
            stop_ref.store(true, Ordering::SeqCst);
            if !loop_ref.load(Ordering::SeqCst) {
                println!("\nSaliendo de Doto limpiamente...");
                std::process::exit(0);
            } else {
                println!("\n[Ctrl+C] Kill-switch activado: guardando shard causal y saliendo...");
            }
        });
    }

    if cli_args.setup_only {
        return run_setup_command();
    }

    if cli_args.smoke_v35 {
        return run_v35_smoke_test();
    }

    let kill_switch = KillSwitch::new(Arc::clone(&stop_flag));
    let eyes = Eyes::default();
    let hands = Hands::new(kill_switch.clone());
    let bridge = BlenderBridge::from_env(kill_switch.clone());

    if cli_args.smoke_v321 {
        return sculptor::run_v321_smoke_test(&eyes, &bridge, &kill_switch).map(|_| ());
    }
    if cli_args.smoke_v32 {
        return sculptor::run_v32_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if cli_args.smoke_v31 {
        return sculptor::run_v31_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if cli_args.smoke_bridge {
        return sculptor::run_bridge_smoke_test(&eyes, &bridge).map(|_| ());
    }
    if cli_args.smoke_f3 {
        return run_blender_f3_smoke_test(&eyes, &hands);
    }

    // Core v3.5 Auto-Bootstrap: ensure lightweight GPU runtime/ assets are present (ZERO llama-server!)
    let runtime_check = inspect_runtime_dir(Path::new(DEFAULT_RUNTIME_DIR), true);
    if !runtime_check.is_complete() {
        logger::log_info(
            "cli",
            &format!(
                "Faltan {} activos en runtime/ -> ejecutando auto-bootstrap v3.5",
                runtime_check.missing.len()
            ),
        );
        println!(
            "[bootstrap] Faltan {} activos ligeros en runtime/ -> descargando automaticamente...",
            runtime_check.missing.len()
        );
        if let Err(e) = ensure_v35_runtime() {
            logger::log_warn("cli", &format!("Auto-bootstrap parcial: {e}"));
        }
    }

    let mut senses = LiveSenses::initialize(DEFAULT_RUNTIME_DIR);
    let drive = DriveSyncClient::from_default_env()?;
    let primary_graph_path = PathBuf::from(DEFAULT_CAUSAL_GRAPH_PATH);
    let mut causal_graph = CausalGraph::new();
    // Strict v3.5.1 Boot Sequence: load local -> merge remote Drive -> mark hydrated=true
    let initial_sync = drive.hydrate_on_boot(&mut causal_graph, &primary_graph_path)?;

    let mut store = KnowledgeStore::open_default()?;
    let curriculum = Curriculum::load_or_default(Path::new("config/curriculum.json"));
    // Optional legacy Brain struct instantiated lazily without ever requiring llama-server online
    let legacy_brain = Brain::from_env()?;

    print_startup_banner(
        &senses,
        &drive,
        &initial_sync,
        &causal_graph,
        &eyes,
        &bridge,
        &store,
    );

    if let Some(cmd) = cli_args.once_command {
        handle_line(
            &cmd,
            &mut senses,
            &mut causal_graph,
            &drive,
            &legacy_brain,
            &eyes,
            &hands,
            &bridge,
            &mut store,
            &curriculum,
            cli_args.study_only,
            cli_args.max_cycles,
            &in_active_loop,
            &kill_switch,
        )?;
        return Ok(());
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        print!("doto> ");
        let _ = io::stdout().flush();

        line.clear();
        let read_bytes = reader
            .read_line(&mut line)
            .map_err(|e| format!("Error leyendo entrada de consola: {e}"))?;
        if read_bytes == 0 {
            break;
        }

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }

        let lower = normalize_spanish(trimmed);
        if matches!(lower.as_str(), "salir" | "exit" | "quit") {
            if causal_graph.is_hydrated() && !causal_graph.is_empty() {
                let _ = drive.sync_bidirectional_with_primary(
                    &mut causal_graph,
                    Some(&primary_graph_path),
                );
            }
            let _ = store.save_atomic();
            println!(
                "Shard causal guardado en {} ({} nodos). Hasta pronto.",
                drive.config.own_local_shard_path().display(),
                causal_graph.len()
            );
            break;
        }

        kill_switch.reset();

        if let Err(err) = handle_line(
            trimmed,
            &mut senses,
            &mut causal_graph,
            &drive,
            &legacy_brain,
            &eyes,
            &hands,
            &bridge,
            &mut store,
            &curriculum,
            cli_args.study_only,
            cli_args.max_cycles,
            &in_active_loop,
            &kill_switch,
        ) {
            eprintln!("Error: {err}");
        }
    }

    Ok(())
}

fn run_setup_command() -> Result<(), String> {
    println!("============================================================");
    println!("  DOTO CORE v3.5 AUTO-BOOTSTRAP (runtime/)");
    println!("============================================================");
    let report = ensure_v35_runtime()?;
    println!(
        "Runtime v3.5: {}/{} activos listos (descargados: {}, fallidos: {})",
        report.ready_count,
        V35_RUNTIME_SPECS.len(),
        report.downloaded_count,
        report.failed_assets.len()
    );
    for (id, rec) in &report.manifest.assets {
        println!(
            "  - {:<24} [{:?}] -> {}",
            id,
            rec.state,
            rec.resolved_path.display()
        );
    }
    if !report.failed_assets.is_empty() {
        return Err(format!(
            "No se pudieron instalar {} activos (revisa conexion a internet).",
            report.failed_assets.len()
        ));
    }
    Ok(())
}

fn print_startup_banner(
    senses: &LiveSenses,
    drive: &DriveSyncClient,
    sync: &crate::core::cloud_drive::DriveSyncSummary,
    graph: &CausalGraph,
    eyes: &Eyes,
    bridge: &BlenderBridge,
    store: &KnowledgeStore,
) {
    let insp = inspect_runtime_dir(Path::new(DEFAULT_RUNTIME_DIR), true);
    let err_mem_count = ArtErrorMemory::open_default()
        .map(|m| m.doc.lessons.len())
        .unwrap_or(0);

    println!("==================================================================");
    println!("  DOTO {CORE_VERSION} - 0% LLM | Sentidos GPU | Mente Causal Rust");
    println!("  Ramas    : {}", registered_branches_summary().join(" | "));
    println!("  Sentidos : {}", senses.profile.summary_line());
    println!(
        "  ONNX GPU : vision={} | ocr={} | whisper={} | runtime {}/{}",
        if senses.vision.has_onnx_vision() { "OK" } else { "CPU" },
        if senses.vision.has_onnx_ocr() { "OK" } else { "base" },
        if senses.audio.is_onnx_ready() { "OK" } else { "base" },
        insp.present.len(),
        V35_RUNTIME_SPECS.len()
    );
    println!(
        "  Drive    : {} (nodo='{}', shards={}, nodos causales={})",
        sync.note,
        drive.config.node_id,
        sync.merged_shards,
        graph.len()
    );
    if eyes.is_blender_visible() && bridge.is_online() {
        println!("  V.Art    : Blender IPC ACTIVO en {} | memoria fallos: {}", bridge.endpoint(), err_mem_count);
    } else {
        println!(
            "  V.Art    : Blender opcional (offline) | fichas historicas: {} | fallos: {}",
            store.doc.topics.len(),
            err_mem_count
        );
    }
    println!("  Logs     : logs/doto_v35.log (pantalla limpia sin spam)");
    println!("==================================================================");
    println!("Escribe un tema (ej: \"aprende hardware de pc\", \"aprende anatomia humana\", \"aprende rust\")");
    println!("o escribe \"ayuda\" para ver todos los comandos.");
    println!();
}

#[allow(clippy::too_many_arguments)]
fn handle_line(
    line: &str,
    senses: &mut LiveSenses,
    causal_graph: &mut CausalGraph,
    drive: &DriveSyncClient,
    legacy_brain: &Brain,
    eyes: &Eyes,
    hands: &Hands,
    bridge: &BlenderBridge,
    store: &mut KnowledgeStore,
    _curriculum: &Curriculum,
    default_study_only: bool,
    default_max_cycles: Option<usize>,
    in_active_loop: &Arc<AtomicBool>,
    kill_switch: &KillSwitch,
) -> Result<(), String> {
    let (without_refs, multi_ref_manifest) = extract_multi_ref_from_command(line)?;
    let (cleaned_cmd, inline_study_only, inline_max_cycles) = strip_inline_flags(&without_refs);
    let study_only = default_study_only || inline_study_only;
    let max_cycles = inline_max_cycles.or(default_max_cycles);
    let norm = normalize_spanish(&cleaned_cmd);

    if norm == "ayuda" || norm == "help" {
        println!("{HELP_TEXT}");
        return Ok(());
    }

    if norm == "setup" || norm == "bootstrap" {
        return run_setup_command();
    }

    if norm == "drive login" || norm == "login drive" {
        let _tok = drive.interactive_oauth_login()?;
        let sync = drive.reconnect_after_login(causal_graph, Path::new(DEFAULT_CAUSAL_GRAPH_PATH))?;
        println!("Google Drive reconexion ({:?}): {}", sync.mode, sync.note);
        return Ok(());
    }

    if norm == "drive status" || norm == "drive sync" || norm == "sync" {
        let sync = drive.sync_bidirectional_with_primary(
            causal_graph,
            Some(Path::new(DEFAULT_CAUSAL_GRAPH_PATH)),
        )?;
        println!(
            "Multi-Nodo [{}]: {:?} | shard: {} | shards fusionados: {} | nodos causales: {}",
            sync.node_id,
            sync.mode,
            sync.local_shard_path.display(),
            sync.merged_shards,
            causal_graph.len()
        );
        println!("Detalle: {}", sync.note);
        return Ok(());
    }

    if norm == "estado" || norm == "status" || norm == "grafo" {
        print_causal_status(causal_graph, drive, store);
        return Ok(());
    }

    if norm == "limpiar" || norm == "clean" {
        let v1_backup = PathBuf::from("knowledge").join("doto_knowledge.v1_backup.json");
        let rep = cleanup_knowledge_v1_to_v2(store, &v1_backup)?;
        println!(
            "Limpieza completada (respaldo: {}): -{} fichas basura, -{} fuentes, -{} subtemas, {} strings saneados.",
            v1_backup.display(),
            rep.removed_cards,
            rep.removed_sources,
            rep.removed_subtopics,
            rep.cleaned_strings,
        );
        return Ok(());
    }

    // Isolated progressive anatomical training (V.Art — works 100% without llama-server!)
    if let Some(rest) = norm
        .strip_prefix("train art ")
        .or_else(|| norm.strip_prefix("entrenar arte "))
        .or_else(|| norm.strip_prefix("entrenar art "))
    {
        let modules = TrainingModule::parse_modules(rest)?;
        in_active_loop.store(true, Ordering::SeqCst);
        let mut engine = LearningEngine::new(legacy_brain, eyes, hands, bridge, store)?;
        for m in modules {
            if let Err(e) = engine.run_art_training_now(m) {
                in_active_loop.store(false, Ordering::SeqCst);
                return Err(e);
            }
        }
        in_active_loop.store(false, Ordering::SeqCst);
        return Ok(());
    }

    // Direct 3D character modeling (V.Art)
    if let Some(req) = parse_direct_sculpt_or_prueba(&cleaned_cmd, &norm) {
        in_active_loop.store(true, Ordering::SeqCst);
        let mut engine = LearningEngine::new(legacy_brain, eyes, hands, bridge, store)?;
        let res = engine
            .run_final_exam_with_refs(&req, multi_ref_manifest.as_ref())
            .map(|_| ());
        in_active_loop.store(false, Ordering::SeqCst);
        return res;
    }

    // Domain-agnostic Core v3.5 Causal Learning (0% LLM, Live GPU Senses + Dashboard + Drive Sync)
    if norm == "aprender" || is_natural_learning_goal(&cleaned_cmd) {
        let goal = if norm == "aprender" {
            "aprende hardware de pc".to_string()
        } else {
            cleaned_cmd.clone()
        };
        let opts = V35LearnOptions {
            max_cycles: max_cycles.unwrap_or(6),
            study_only,
            ..V35LearnOptions::default()
        };
        let adapter: Option<&dyn ToolAdapter> = if bridge.is_online() {
            Some(bridge)
        } else {
            None
        };
        in_active_loop.store(true, Ordering::SeqCst);
        let res = run_causal_learning_session(
            &goal,
            senses,
            causal_graph,
            drive,
            adapter,
            kill_switch,
            &opts,
        );
        in_active_loop.store(false, Ordering::SeqCst);
        return res;
    }

    println!(
        "Orden no reconocida: '{}'. Prueba 'aprende hardware de pc', 'aprende anatomia humana', 'sync', 'grafo' o 'ayuda'.",
        cleaned_cmd
    );
    Ok(())
}

fn parse_direct_sculpt_or_prueba(cleaned_cmd: &str, norm: &str) -> Option<FinalExamRequest> {
    if let Some(rest) = norm.strip_prefix("prueba ") {
        let raw_name = cleaned_cmd
            .split_once(' ')
            .map(|(_, r)| r.trim())
            .unwrap_or(rest.trim());
        let character_name = if raw_name.is_empty() {
            "Personaje 3D".to_string()
        } else {
            let mut chars = raw_name.chars();
            match chars.next() {
                Some(first) if first.is_alphabetic() => {
                    format!("{}{}", first.to_uppercase(), chars.as_str())
                }
                _ => raw_name.to_string(),
            }
        };
        return Some(FinalExamRequest {
            character_slug: slugify(&character_name),
            character_name,
            prompt: cleaned_cmd.to_string(),
        });
    }
    if is_direct_sculpt_command(cleaned_cmd) {
        return detect_final_exam_request(cleaned_cmd);
    }
    None
}

fn strip_inline_flags(input: &str) -> (String, bool, Option<usize>) {
    let mut study_only = false;
    let mut max_cycles = None;
    let mut kept = Vec::new();
    let mut tokens = input.split_whitespace().peekable();

    while let Some(tok) = tokens.next() {
        match tok {
            "--solo-estudio" | "--study-only" => study_only = true,
            "--ciclos" | "--max-cycles" => {
                if let Some(num) = tokens.next() {
                    if let Ok(n) = num.parse::<usize>() {
                        max_cycles = Some(n);
                    }
                }
            }
            other => kept.push(other),
        }
    }
    (kept.join(" "), study_only, max_cycles)
}

fn print_causal_status(graph: &CausalGraph, drive: &DriveSyncClient, store: &KnowledgeStore) {
    println!();
    println!("============= GRAFO CAUSAL AUDITABLE DOTO v3.5 =============");
    println!(
        "Nodo local    : {} -> {}",
        drive.config.node_id,
        drive.config.own_local_shard_path().display()
    );
    println!("Conceptos     : {} nodos causales verificables (JSONL)", graph.len());
    let topics = graph.topics();
    if topics.is_empty() {
        println!("Sin conceptos aun. Prueba: aprende hardware de pc");
    } else {
        for topic in topics {
            let prog = graph.topic_progress(&topic);
            println!(
                "\n  [{}] {:.1}% {}",
                prog.topic,
                prog.overall_pct,
                prog.trend.symbol()
            );
            for sub in &prog.subtopics {
                println!(
                    "    - {:<24} {:>5.1}% {} | nodos: {} | aciertos: {} | fallos: {}",
                    sub.subtopic,
                    sub.mastery_pct,
                    sub.trend.symbol(),
                    sub.concept_count,
                    sub.successes,
                    sub.failures
                );
            }
        }
    }
    if !store.doc.topics.is_empty() {
        println!(
            "\nMemoria V.Art : {} temas ({:.1}% global) en {}",
            store.doc.topics.len(),
            store.doc.overall_mastery_pct,
            store.knowledge_path().display()
        );
    }
    println!("============================================================");
    println!();
}

/// Fast live Blender 5.3 smoke test verifying `F3` Operator Search.
fn run_blender_f3_smoke_test(eyes: &Eyes, hands: &Hands) -> Result<(), String> {
    if !hands.is_blender_running() {
        return Err("Blender no esta abierto para el smoke test F3.".to_string());
    }
    hands.reset_practice_scene()?;
    let before = eyes.capture_viewport("smoke_f3_before")?;
    let actions = vec![
        GuiAction::FocusBlender,
        GuiAction::ClickRel {
            x: 0.39,
            y: 0.44,
            button: MouseButton::Left,
        },
        GuiAction::Hotkey { keys: "X".into() },
        GuiAction::Hotkey {
            keys: "Enter".into(),
        },
        GuiAction::F3Command {
            operator: "Add UV Sphere".into(),
        },
        GuiAction::Hotkey { keys: "S".into() },
        GuiAction::TypeText { text: "1.6".into() },
        GuiAction::Hotkey {
            keys: "Enter".into(),
        },
        GuiAction::WaitMs { ms: 260 },
    ];
    hands.execute_sequence(&actions)?;
    let after = eyes.capture_viewport("smoke_f3_after")?;
    let diff = pixel_change_ratio(&before, &after);
    if diff < 0.03 {
        return Err(format!(
            "Smoke test F3 fallo: cambio visual insuficiente ({:.2}% < 3.0%)",
            diff * 100.0
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strips_inline_study_and_cycle_flags() {
        let (clean, solo, cycles) = strip_inline_flags(
            "aprende hardware de pc --solo-estudio --ciclos 4",
        );
        assert_eq!(clean, "aprende hardware de pc");
        assert!(solo);
        assert_eq!(cycles, Some(4));
    }
}
